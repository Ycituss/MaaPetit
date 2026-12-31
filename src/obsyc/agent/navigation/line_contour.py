"""2D white-line Pure Pursuit continuous navigator for 《星布谷地》(Petit Planet).

Replaces discrete orthogonal stop-and-go steps on routes where the white line curves,
zigzags in staircases along a shoreline, or spans long straightaways suitable for
continuous walking and automatic `Shift` sprinting:

1. Segments the 耕种土路 + 绿茵场 white ribbon (`detect_route_line`), masks HUD corners
   and the player's own sprite/outfit (`build_player_sprite_mask`), and runs a fast
   quarter-resolution geodesic BFS strictly forward along the connected white ribbon
   (blocking the rear tail behind the player's feet so it never backtracks).
2. Samples a near lookahead point (~185 px) for continuous Pure Pursuit steering and a
   far preview point (~285 px) to anticipate staircases, 90° corners, and dead ends.
3. Steers smoothly while keeping `W` held down (automatically gliding diagonally across
   staircases in a single arc), enables `Shift` sprint on verified straight stretches,
   brakes before bends/fish/dead ends, and executes a smooth closed-loop 180° turnaround
   at open route ends.

Registration-free module safe to import from actions and unit tests.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import heapq
import math

import cv2
import numpy as np
import numpy.typing as npt

from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.line_route import pitch_to_top_down
from obsyc.agent.tree_chopping.line import detect_route_line
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY, build_player_sprite_mask

DEFAULT_LOOKAHEAD_PX: float = 185.0
DEFAULT_PREVIEW_PX: float = 285.0
DEFAULT_FAR_PREVIEW_PX: float = 355.0
_DOWNSCALE: int = 4
_FORESHORTENING_Y: float = 0.75
_REAR_DEAD_END_MIN_PX: int = 900
_MIN_FORWARD_REACH_PX: float = 52.0
_MAX_ATTACH_DIST_PX: float = 380.0
_PIVOT_BEARING_DEG: float = 58.0
_PIVOT_GAIN_PX_PER_DEG: float = 5.0
_PIVOT_MAX_DX: int = 300
_PIVOT_MIN_DX: int = 40
_STEER_DEADBAND_DEG: float = 4.5
_TURNAROUND_STEP_DX: int = 180
_TURNAROUND_MIN_DX: int = 900
_TURNAROUND_MAX_DX: int = 3800
_TURNAROUND_LOCK_BEARING_DEG: float = 24.0
_TURNAROUND_LOCK_REACH_PX: float = 135.0
_ENDS_AHEAD_MAX_JUMP_DIST_PX: float = 130.0
# Untrusted zone around the character (1280x720 px offsets from the player tile center), down to the
# feet row. Hats, hair, wings, held items and shoes stick out of the tight sprite rectangle and the CV
# line detector reads them as pale ribbon (issues #554, #598, #619: x -62..+59, up to 163 px above the
# tile center in the reported screenshots). The sprite rectangle also cuts a line that runs beside the
# body into a short fragment ending at the feet. Ribbon in here is never a target.
_OUTFIT_ZONE_HALF_W_PX: float = 66.0
_OUTFIT_ZONE_TOP_PX: float = 168.0
# A forward component within this many quarter-res cells of the zone is the line passing the player.
_OUTFIT_ZONE_ATTACH_CELLS: int = 6
# Such a component must reach this far past the side of the zone, or past its top, to count as the
# route rather than an outfit part poking out of it. Past the top it is the old dead-end reach: a route
# ending closer than that straight ahead was already a dead end.
_OUTFIT_ZONE_MIN_SIDE_EXTENT_PX: float = 16.0
_OUTFIT_ZONE_MIN_TOP_EXTENT_PX: float = 52.0
_OUTFIT_ZONE_MIN_SPAN_PX: float = 24.0
# A line passing the player that reaches less far than this from the anchor ends here.
_MIN_THROUGH_PLAYER_REACH_PX: float = 110.0
# The first stretch past the zone gives the player's lateral offset only when it is this elongated.
_LATERAL_FIT_MIN_ELONGATION: float = 6.0
# A frontier farther round than this lies behind the player, on the leg already walked.
_MAX_FRONTIER_BEARING_DEG: float = 100.0
# A side arm level with the feet runs at least this far sideways; less is a staircase step just walked.
_SIDE_ARM_MIN_RUN_PX: float = 100.0
_SIDE_PREF_MIN_BEARING_DEG: float = 42.0
_SIDE_PREF_PENALTY_DEG: float = 38.0
# A sharp corner ahead: both look-ahead points lie on the next leg, at least this far apart across the screen,
# and that leg slopes at most this much on screen (turns of ~60-120 deg).
_CORNER_MIN_RUN_PX: float = 60.0
_CORNER_MAX_SLOPE: float = 0.45
_CORNER_FAR_CONFIRM_REACH_PX: float = 325.0
# Alternating staircase (repeated 90-deg steps forming a diagonal shoreline): sampled evenly past the entry
# point in ground-plane coordinates; stays inside a narrow corridor while its local tangent flips left & right.
_STAIRCASE_SAMPLE_STEP_PX: float = 36.0
_STAIRCASE_SAMPLE_SPAN_PX: float = 360.0
_STAIRCASE_MIN_REACH_PX: float = 265.0
_STAIRCASE_MIN_CHORD_PX: float = 175.0
_STAIRCASE_MAX_CORRIDOR_DEV_PX: float = 60.0
_STAIRCASE_MAX_FWD_DEV_PX: float = 56.0
_STAIRCASE_MIN_SIDE_SWING_PX: float = 10.0
_STAIRCASE_MIN_TURN_FLIP_DEG: float = 18.0
_STAIRCASE_MAX_CORRIDOR_BEARING_DEG: float = 65.0
_STAIRCASE_REF_LOOKAHEAD_PX: float = 230.0


@dataclass(frozen=True)
class LineContour2DPlan:
    """Single-frame 2D geodesic Pure Pursuit plan along the white route line."""

    found: bool
    at_dead_end: bool
    bearing_deg: float = 0.0
    preview_bearing_deg: float = 0.0
    seed_xy: tuple[float, float] = (0.0, 0.0)
    target_xy: tuple[float, float] = (0.0, 0.0)
    preview_xy: tuple[float, float] = (0.0, 0.0)
    dist_to_line_px: float = 0.0
    reach_px: float = 0.0
    rear_px: int = 0
    mask_px: int = 0
    far_preview_xy: tuple[float, float] = (0.0, 0.0)
    corridor_bearing_deg: float | None = None
    staircase_like: bool = False
    line_heading_deg: float | None = None
    signed_lateral_px: float = 0.0
    # Side of the walking heading the pond lies on (-1 left, +1 right, 0 unknown). Filled by callers with water masks.
    water_side: int = 0
    # True when pond water lies directly ahead of the player's forward walking corridor.
    water_ahead: bool = False
    video_lane: tuple[tuple[float, float], ...] = field(default=(), compare=False, repr=False)


def _mask_hud_and_player(mask: Frame) -> Frame:
    h, w = mask.shape[:2]
    clean = mask.copy()
    clean[0 : int(round(h * 115.0 / 720.0)), 0 : int(round(w * 190.0 / 1280.0))] = 0
    clean[0 : int(round(h * 110.0 / 720.0)), int(round(w * 0.58)) : w] = 0
    clean[int(round(h * 0.72)) : h, int(round(w * 0.86)) : w] = 0
    clean[int(round(h * 0.85)) : h, 0 : int(round(w * 0.17))] = 0
    clean[build_player_sprite_mask(h, w) > 0] = 0
    return clean


def _geodesic_bfs(comp_mask: npt.NDArray[np.bool_], sx: int, sy: int) -> tuple[npt.NDArray[np.float32], float]:
    sh, sw = comp_mask.shape
    dist_map = np.full((sh, sw), -1.0, dtype=np.float32)
    dist_map[sy, sx] = 0.0
    queue: deque[tuple[int, int]] = deque([(sx, sy)])
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    max_d = 0.0
    while queue:
        cx, cy = queue.popleft()
        cd = float(dist_map[cy, cx])
        if cd > max_d:
            max_d = cd
        for dx, dy, wgt in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < sw and 0 <= ny < sh and comp_mask[ny, nx]:
                nd = cd + wgt
                prev = float(dist_map[ny, nx])
                if prev < 0.0 or nd < prev:
                    dist_map[ny, nx] = nd
                    queue.append((nx, ny))
    return dist_map, max_d


def _geodesic_multi_source(
    walkable: npt.NDArray[np.bool_], sources: list[tuple[int, int, float]]
) -> npt.NDArray[np.float32]:
    """Geodesic distance over `walkable` cells from several walkable seeds, each starting at its own cost.

    Unreached cells are `-1`. Runs on plain lists cropped to the walkable bounding box: per-cell numpy
    scalar access would make this the slowest step of the planner.
    """
    sh, sw = walkable.shape
    dist_map = np.full((sh, sw), -1.0, dtype=np.float32)
    ys, xs = np.nonzero(walkable)
    if ys.size == 0:
        return dist_map
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    walk = walkable[y0:y1, x0:x1].ravel().tolist()
    dist = [-1.0] * (bw * bh)
    best = [math.inf] * (bw * bh)
    heap: list[tuple[float, int]] = []
    for sx, sy, cost in sources:
        if not (x0 <= sx < x1 and y0 <= sy < y1):
            continue
        i = (sy - y0) * bw + (sx - x0)
        if walk[i] and cost < best[i]:
            best[i] = float(cost)
            heap.append((float(cost), i))
    heapq.heapify(heap)
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    while heap:
        cd, i = heapq.heappop(heap)
        if dist[i] >= 0.0:
            continue
        dist[i] = cd
        cy, cx = divmod(i, bw)
        for dx, dy, wgt in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < bw and 0 <= ny < bh:
                j = ny * bw + nx
                if walk[j] and dist[j] < 0.0:
                    nd = cd + wgt
                    if nd < best[j]:
                        best[j] = nd
                        heapq.heappush(heap, (nd, j))
    dist_map[y0:y1, x0:x1] = np.asarray(dist, dtype=np.float32).reshape(bh, bw)
    return dist_map


def _ground_bearing_deg(tx: float, ty: float, player_xy: tuple[float, float]) -> float:
    """Ground-plane bearing of screen point `(tx, ty)`: 0 straight ahead, ±90 level with the feet, beyond is behind."""
    px, py = player_xy
    return math.degrees(math.atan2(tx - px, (py - ty) / _FORESHORTENING_Y))


@dataclass(frozen=True)
class _Frontier:
    x: float
    y: float
    bearing: float
    score: float


def _frontier_points(
    dist_map: npt.NDArray[np.float32],
    region: npt.NDArray[np.bool_],
    arc_cells: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
    preferred_side_sign: int = 0,
) -> list[_Frontier]:
    """Frontier clusters of `region` at geodesic distance `arc_cells` (or its far end), scored for selection.

    Clusters behind the player (the leg already walked) are dropped. Split wavefronts such as T-junctions
    yield one cluster per arm, so a straight-ahead arm is never averaged with an opposite one.
    """
    reached = region & (dist_map >= 0.0)
    if not np.any(reached):
        return []
    max_d = float(dist_map[reached].max())
    target = min(max_d, max(0.0, arc_cells))
    band = reached & (dist_map >= target - 2.5) & (dist_map <= target + 2.5)
    if not np.any(band):
        band = reached & (dist_map >= max_d - 1.5)
    # Each sampled wavefront covers only a small fraction of the image.
    pixels = band.astype(np.uint8)
    x0, y0, width, height = cv2.boundingRect(pixels)
    n_lbl, _, _, centroids = cv2.connectedComponentsWithStats(
        pixels[y0 : y0 + height, x0 : x0 + width], connectivity=8
    )
    out: list[_Frontier] = []
    for lbl in range(1, n_lbl):
        tx = (float(centroids[lbl][0]) + x0) * scale
        ty = (float(centroids[lbl][1]) + y0) * scale
        bearing = _ground_bearing_deg(tx, ty, player_xy)
        if abs(bearing) > _MAX_FRONTIER_BEARING_DEG:
            continue
        score = abs(bearing)
        if (
            preferred_side_sign != 0
            and bearing * preferred_side_sign < 0.0
            and abs(bearing) >= _SIDE_PREF_MIN_BEARING_DEG
        ):
            score += _SIDE_PREF_PENALTY_DEG
        out.append(_Frontier(tx, ty, bearing, score))
    return out


def _best_frontier(points: list[_Frontier]) -> _Frontier | None:
    return min(points, key=lambda f: f.score) if points else None


@dataclass(frozen=True)
class _Trace:
    near: _Frontier
    far: _Frontier
    seed_xy: tuple[float, float]
    dist_to_line: float
    reach_px: float
    dead_end: bool
    far_preview_xy: tuple[float, float] = (0.0, 0.0)
    corridor_bearing_deg: float | None = None
    staircase_like: bool = False
    line_heading_deg: float | None = None
    signed_lateral_px: float = 0.0


@dataclass(frozen=True)
class _CorridorGeometry:
    far_preview_xy: tuple[float, float] = (0.0, 0.0)
    corridor_bearing_deg: float | None = None
    staircase_like: bool = False
    line_heading_deg: float | None = None
    signed_lateral_px: float = 0.0


def _wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _fit_ground_axis(points_g: npt.NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Return `(mean_x, mean_y, ux, uy)` for the principal axis directed from `points_g[0]` toward `points_g[-1]`."""
    mx = float(points_g[:, 0].mean())
    my = float(points_g[:, 1].mean())
    centered = points_g - np.array([mx, my], dtype=np.float64)
    _evals, evecs = np.linalg.eigh(centered.T @ centered)
    ux, uy = float(evecs[0, 1]), float(evecs[1, 1])
    dx_tot = float(points_g[-1, 0] - points_g[0, 0])
    dy_tot = float(points_g[-1, 1] - points_g[0, 1])
    if ux * dx_tot + uy * dy_tot < 0.0:
        ux, uy = -ux, -uy
    return (mx, my, ux, uy)


def _fit_straight_prefix(
    pts_fwd: npt.NDArray[np.float64],
) -> tuple[float, float] | None:
    """Fit a straight forward leg from the nearest spine points, returning `(heading_deg, signed_lateral_px)`."""
    n = int(pts_fwd.shape[0])
    if n < 3:
        return None
    for count in range(min(n, 6), 2, -1):
        sub = pts_fwd[:count]
        chord = float(math.hypot(sub[-1, 0] - sub[0, 0], sub[-1, 1] - sub[0, 1]))
        if chord < 90.0:
            continue
        mx, my, ux, uy = _fit_ground_axis(sub)
        proj = sub[:, 0] * ux + sub[:, 1] * uy
        if float(proj[-1] - proj[0]) < 0.90 * chord or float(np.min(np.diff(proj))) < -12.0:
            continue
        perp = (sub[:, 0] - mx) * uy - (sub[:, 1] - my) * ux
        if float(np.max(np.abs(perp))) > 18.0:
            continue
        heading = math.degrees(math.atan2(ux, uy))
        if abs(heading) > 75.0:
            continue
        # Signed lateral offset of the white line relative to the player (negative = line on left -> press A).
        signed_lat = mx * uy - my * ux
        # An angled line whose extrapolated axis passes >95 px from the player is the next leg beyond
        # an upcoming corner, not the straight leg currently beneath the character.
        if abs(signed_lat) > 165.0 or (abs(heading) > 22.0 and abs(signed_lat) > 95.0):
            continue
        return (heading, signed_lat)
    return None


def _analyze_corridor_profile(
    dist_map: npt.NDArray[np.float32],
    region: npt.NDArray[np.bool_],
    *,
    arc_offset_px: float,
    reach_px: float,
    min_d_cells: float,
    max_d_cells: float,
    player_xy: tuple[float, float],
    scale: int,
    preferred_side_sign: int = 0,
) -> _CorridorGeometry:
    """Sample the forward geodesic spine to extract decoupled line heading, lateral offset, and staircase state."""
    far_preview_xy: tuple[float, float] = (0.0, 0.0)
    if reach_px >= _CORNER_FAR_CONFIRM_REACH_PX:
        far_cells = max(48.0, DEFAULT_FAR_PREVIEW_PX - arc_offset_px) / scale
        far_pt = _best_frontier(
            _frontier_points(
                dist_map,
                region,
                far_cells,
                player_xy=player_xy,
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
        )
        if far_pt is not None:
            far_preview_xy = (far_pt.x, far_pt.y)

    px, py = player_xy
    start_arc_px = max(20.0, min_d_cells * scale + 8.0)
    end_arc_px = min(max_d_cells * scale, start_arc_px + _STAIRCASE_SAMPLE_SPAN_PX)
    if end_arc_px - start_arc_px < 90.0:
        return _CorridorGeometry(far_preview_xy=far_preview_xy)
    spine: list[tuple[float, float]] = []
    arc_px = start_arc_px
    while arc_px <= end_arc_px + 6.0 and len(spine) < 12:
        pt = _best_frontier(
            _frontier_points(
                dist_map,
                region,
                min(max_d_cells, arc_px / scale),
                player_xy=player_xy,
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
        )
        arc_px += _STAIRCASE_SAMPLE_STEP_PX
        if pt is None:
            continue
        gx = pt.x - px
        gy = (py - pt.y) / _FORESHORTENING_Y
        if spine and math.hypot(gx - spine[-1][0], gy - spine[-1][1]) < 18.0:
            continue
        spine.append((gx, gy))

    if len(spine) < 3:
        return _CorridorGeometry(far_preview_xy=far_preview_xy)

    pts_fwd = np.asarray(spine, dtype=np.float64)
    straight_fit = _fit_straight_prefix(pts_fwd)
    straight_heading = straight_fit[0] if straight_fit is not None else None
    straight_lat = straight_fit[1] if straight_fit is not None else 0.0

    if reach_px < _STAIRCASE_MIN_REACH_PX or len(spine) < 5:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    chord_len = float(math.hypot(pts_fwd[-1, 0] - pts_fwd[0, 0], pts_fwd[-1, 1] - pts_fwd[0, 1]))
    if chord_len < _STAIRCASE_MIN_CHORD_PX:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    mx, my, ux, uy = _fit_ground_axis(pts_fwd)
    axis_bearing = math.degrees(math.atan2(ux, uy))
    signed_axis_lat = mx * uy - my * ux
    if abs(axis_bearing) > _STAIRCASE_MAX_CORRIDOR_BEARING_DEG + 3.0 or abs(signed_axis_lat) > 165.0:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    proj = pts_fwd[:, 0] * ux + pts_fwd[:, 1] * uy
    if float(proj[-1] - proj[0]) < 0.85 * chord_len or float(np.min(np.diff(proj))) < -20.0:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    perp_fwd = (pts_fwd[:, 0] - mx) * uy - (pts_fwd[:, 1] - my) * ux
    fwd_max_dev = float(np.max(np.abs(perp_fwd)))
    if fwd_max_dev > _STAIRCASE_MAX_FWD_DEV_PX:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    # When still walking along a straight leg approaching a distant angled staircase, require the player
    # to reach the entrance corridor before rotating diagonally. Once already beside/at the staircase
    # (near spine starts close to player and no straight forward prefix under the player), keep
    # staircase_like active even under bank-side lateral offset so A/D can recenter without mode flicker.
    approaching_from_straight = (
        straight_heading is not None
        and abs(straight_heading) <= 18.0
        and abs(straight_lat) <= 55.0
    ) or float(pts_fwd[0, 1]) > 170.0
    if approaching_from_straight and (abs(axis_bearing) > 22.0 or abs(signed_axis_lat) > 65.0):
        pts_all = np.vstack([np.array([[0.0, 0.0]], dtype=np.float64), pts_fwd])
        ax_mx, ax_my, ax_ux, ax_uy = _fit_ground_axis(pts_all)
        perp_all = (pts_all[:, 0] - ax_mx) * ax_uy - (pts_all[:, 1] - ax_my) * ax_ux
        if (
            float(np.max(np.abs(perp_all))) > _STAIRCASE_MAX_CORRIDOR_DEV_PX
            or abs(signed_axis_lat) > 75.0
        ):
            return _CorridorGeometry(
                far_preview_xy=far_preview_xy,
                line_heading_deg=straight_heading,
                signed_lateral_px=straight_lat,
            )

    # Require genuine alternating left/right zig-zag steps (distinguishes staircase from both
    # straightaways and single-direction L-corners / smooth arcs).
    if float(np.max(perp_fwd)) < _STAIRCASE_MIN_SIDE_SWING_PX or float(np.min(perp_fwd)) > -_STAIRCASE_MIN_SIDE_SWING_PX:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )
    seg_vecs = np.diff(pts_fwd, axis=0)
    seg_angles = [math.degrees(math.atan2(float(v[0]), float(v[1]))) for v in seg_vecs]
    turn_deltas = [_wrap_deg(seg_angles[i + 1] - seg_angles[i]) for i in range(len(seg_angles) - 1)]
    if not turn_deltas or max(turn_deltas) < _STAIRCASE_MIN_TURN_FLIP_DEG or min(turn_deltas) > -_STAIRCASE_MIN_TURN_FLIP_DEG:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )

    if abs(axis_bearing) > _STAIRCASE_MAX_CORRIDOR_BEARING_DEG:
        return _CorridorGeometry(
            far_preview_xy=far_preview_xy,
            line_heading_deg=straight_heading,
            signed_lateral_px=straight_lat,
        )
    return _CorridorGeometry(
        far_preview_xy=far_preview_xy,
        corridor_bearing_deg=axis_bearing,
        staircase_like=True,
        line_heading_deg=axis_bearing,
        signed_lateral_px=signed_axis_lat,
    )


def _lateral_offset_px(
    dist_map: npt.NDArray[np.float32],
    region: npt.NDArray[np.bool_],
    min_d: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
) -> float:
    """How far the player stands off a line that passes through the zone.

    A straight first stretch past the zone is extended back to the player (ground-plane perpendicular
    distance). A bent one (corner, staircase) falls back to the old seed rule at its entry point.
    """
    ys, xs = np.where(region & (dist_map >= 0.0) & (dist_map <= min_d + 12.0))
    px, py = player_xy
    entry = int(np.argmin(dist_map[ys, xs]))
    ex, ey = float(xs[entry] * scale), float(ys[entry] * scale)
    fallback = abs(ex - px) if (ey <= py - 40.0 and abs(ex - px) <= 95.0) else math.hypot(
        ex - px, max(0.0, ey - (py - 80.0))
    )
    if xs.size < 6:
        return fallback
    gx = (xs.astype(np.float64) + 0.5) * scale
    gy = (ys.astype(np.float64) + 0.5) * scale / _FORESHORTENING_Y
    cx, cy = float(gx.mean()), float(gy.mean())
    evals, evecs = np.linalg.eigh(np.cov(np.stack([gx - cx, gy - cy])))
    if evals[1] < _LATERAL_FIT_MIN_ELONGATION * max(float(evals[0]), 1.0):
        return fallback
    vx, vy = float(evecs[0, 1]), float(evecs[1, 1])
    return abs((px - cx) * vy - (py / _FORESHORTENING_Y - cy) * vx)


def _check_overshot_side_arm(
    ribbon: Frame,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
    include_feet_row: bool = False,
) -> LineContour2DPlan | None:
    """Detect a horizontal 90° bend just behind (or beside) the player's feet after a slight overshoot."""
    sh, sw = ribbon.shape[:2]
    y0 = max(0, py_s - 10) if include_feet_row else min(sh, py_s + 3)
    y1 = min(sh, py_s + 26)
    if y1 <= y0:
        return None
    left_arm = ribbon[y0:y1, max(0, px_s - 65) : max(0, px_s - 22)]
    right_arm = ribbon[y0:y1, min(sw, px_s + 22) : min(sw, px_s + 65)]

    def _arm_px(arm: Frame) -> int:
        # An arm runs sideways across the box; a short piece of the zigzag already walked (a staircase
        # step behind the feet) only clips a corner of it and must not turn the player back onto it.
        cols = np.flatnonzero(np.any(arm > 0, axis=0))
        if cols.size == 0 or (int(cols[-1]) - int(cols[0]) + 1) * scale < _SIDE_ARM_MIN_RUN_PX:
            return 0
        return int(np.count_nonzero(arm)) * (scale * scale)

    left_px = _arm_px(left_arm)
    right_px = _arm_px(right_arm)
    if max(left_px, right_px) < 420:
        return None
    if preferred_side_sign < 0 and left_px >= 420:
        sign = -1.0
    elif preferred_side_sign > 0 and right_px >= 420:
        sign = 1.0
    else:
        sign = -1.0 if left_px >= right_px else 1.0
    px, py = player_xy
    tx = px + sign * 180.0
    return LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=sign * 92.0,
        preview_bearing_deg=sign * 92.0,
        seed_xy=(px + sign * 95.0, py + 24.0),
        target_xy=(tx, py + 12.0),
        preview_xy=(tx, py + 12.0),
        dist_to_line_px=95.0,
        reach_px=180.0,
        rear_px=rear_px,
        mask_px=mask_px,
    )


def _check_offtrack_reacquire(
    ribbon: Frame,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
) -> LineContour2DPlan | None:
    """Recover when the player overshot a corner onto grass and the entire ribbon sits behind/off-axis.

    Distinguishes a genuine straight dead-end (narrow vertical tail directly under feet, `dmin < 62 px`,
    horizontal width `< 140 px`) from an off-track / corner overshoot (`dmin >= 62 px` or wide lateral
    bend `bw >= 180 px` within `280 px` of feet).
    """
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ribbon, connectivity=8)
    best_cand: tuple[float, float, float, float, float, float] | None = None
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw_px = float(stats[lbl, cv2.CC_STAT_WIDTH]) * scale
        bh_px = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * scale
        span_px = math.hypot(bw_px, bh_px)
        if area < 18 or span_px < 100.0:
            continue
        ys, xs = np.where(labels == lbl)
        dists = np.hypot((xs - px_s) * scale, (ys - py_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > 280.0:
            continue
        # Reject a narrow vertical rear tail or brief forward blink on-track — only reacquire when
        # genuinely off-track onto grass with a clear lateral/corner track span in view.
        if dmin < 85.0 or bw_px < 180.0:
            continue
        # Pick the arm direction extending further sideways from the nearest point so the camera turns
        # cleanly toward the continuing corner leg rather than oscillating.
        sx_px = float(xs[idx]) * scale
        sy_px = float(ys[idx]) * scale
        left_count = int(np.count_nonzero(xs < px_s - 4))
        right_count = int(np.count_nonzero(xs > px_s + 4))
        if preferred_side_sign < 0 and left_count >= 6:
            sign = -1.0
        elif preferred_side_sign > 0 and right_count >= 6:
            sign = 1.0
        elif abs(right_count - left_count) >= 4:
            sign = 1.0 if right_count > left_count else -1.0
        else:
            sign = 1.0 if sx_px >= player_xy[0] else -1.0
        if best_cand is None or dmin < best_cand[0]:
            best_cand = (dmin, sx_px, sy_px, sign, span_px, bw_px)

    if best_cand is None:
        return None
    dmin, sx_px, sy_px, sign, span_px, _ = best_cand
    px, py = player_xy
    # Pivot strongly toward the continuing track arm so subsequent frames re-center the line ahead.
    bearing = sign * 95.0
    tx = px + sign * 180.0
    return LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=bearing,
        preview_bearing_deg=bearing,
        seed_xy=(sx_px, sy_px),
        target_xy=(tx, sy_px),
        preview_xy=(tx, sy_px),
        dist_to_line_px=dmin,
        reach_px=min(span_px, 200.0),
        rear_px=rear_px,
        mask_px=mask_px,
    )


def plan_white_line_contour_2d(
    frame: Frame,
    *,
    lookahead_px: float = DEFAULT_LOOKAHEAD_PX,
    preview_px: float = DEFAULT_PREVIEW_PX,
    player_xy: tuple[float, float] | None = None,
    line_mask: Frame | None = None,
    seg_white_line_mask: Frame | None = None,
    preferred_side_sign: int = 0,
    fuse_cv_white_line: bool = False,
) -> LineContour2DPlan:
    """Compute a 2D Pure Pursuit steering plan from the white-line ribbon in `frame`."""
    if frame.ndim < 2 or frame.size == 0:
        return LineContour2DPlan(found=False, at_dead_end=False)
    h, w = frame.shape[:2]
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )

    if line_mask is not None:
        raw_mask = line_mask
    elif seg_white_line_mask is not None and seg_white_line_mask.shape[:2] == (h, w):
        raw_mask = (
            cv2.bitwise_or(detect_route_line(frame), seg_white_line_mask)
            if fuse_cv_white_line
            else seg_white_line_mask
        )
    else:
        raw_mask = detect_route_line(frame)
    clean = _mask_hud_and_player(raw_mask)
    mask_px = int(np.count_nonzero(clean))
    if mask_px < 120:
        return LineContour2DPlan(found=False, at_dead_end=False, mask_px=mask_px)

    scale = _DOWNSCALE
    sh, sw = max(1, h // scale), max(1, w // scale)
    small = (cv2.resize(clean, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ribbon = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k5)

    px_s = int(round(px / scale))
    py_s = int(round(py / scale))
    rear_y = min(sh, py_s + 6)  # ~24 px behind player feet

    rear_strip = ribbon[min(sh, py_s + 4) : min(sh, py_s + 60), max(0, px_s - 50) : min(sw, px_s + 50)]
    rear_px = int(np.count_nonzero(rear_strip)) * (scale * scale)

    oz_x0 = max(0, int(math.floor((px - _OUTFIT_ZONE_HALF_W_PX) / scale)))
    oz_x1 = min(sw, int(math.ceil((px + _OUTFIT_ZONE_HALF_W_PX) / scale)))
    oz_y0 = max(0, int(math.floor((py - _OUTFIT_ZONE_TOP_PX) / scale)))
    oz_y1 = rear_y
    trusted = ribbon.copy()
    trusted[oz_y0:oz_y1, oz_x0:oz_x1] = 0

    fwd = trusted.copy()
    fwd[rear_y:, :] = 0
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fwd, connectivity=8)

    attach = _OUTFIT_ZONE_ATTACH_CELLS
    ring = np.zeros((sh, sw), dtype=bool)
    ring[max(0, oz_y0 - attach) : oz_y1, max(0, oz_x0 - attach) : min(sw, oz_x1 + attach)] = True
    ring[oz_y0:oz_y1, oz_x0:oz_x1] = False

    attached: list[int] = []
    # The line ahead ends just past the top of the zone: a dead end even right at the start of a route.
    ends_ahead = False
    best_comp: int | None = None
    best_score = 1e9
    best_seed: tuple[int, int] | None = None
    best_seed_dist = 1e9
    anchor_y_s = py_s - 6
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = math.hypot(bw, bh) * scale
        if area < 4 or span < _OUTFIT_ZONE_MIN_SPAN_PX:
            continue
        ys, xs = np.where(labels == lbl)
        if np.any(ring[ys, xs]):
            # The line passes through the player: keep it unless it barely sticks out (an outfit part).
            side_px = float(np.max(np.maximum(np.maximum(oz_x0 - xs, xs - (oz_x1 - 1)), 0))) * scale
            top_px = float(np.max(np.maximum(oz_y0 - ys, 0))) * scale
            if side_px >= _OUTFIT_ZONE_MIN_SIDE_EXTENT_PX or top_px >= _OUTFIT_ZONE_MIN_TOP_EXTENT_PX:
                attached.append(lbl)
            elif top_px >= _OUTFIT_ZONE_MIN_SIDE_EXTENT_PX:
                ends_ahead = True
            continue
        if area < 8 or span < 44.0:
            continue
        dists = np.hypot((xs - px_s) * scale, (ys - anchor_y_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > _MAX_ATTACH_DIST_PX:
            continue
        score = dmin + (120.0 if span < 100.0 else 0.0)
        if preferred_side_sign != 0:
            seed_dx = (float(xs[idx]) - px_s) * scale
            seed_y = float(ys[idx]) * scale
            comp_dx = (float(np.mean(xs)) - px_s) * scale
            # Only penalize clearly opposite-side arms; never penalize a forward leg nearly dead ahead.
            if (
                seed_dx * preferred_side_sign < -45.0
                and comp_dx * preferred_side_sign < -60.0
                and (seed_y >= py - 120.0 or abs(seed_dx) >= 95.0)
            ):
                score += 65.0
        if score < best_score:
            best_score = score
            best_comp = lbl
            best_seed = (int(xs[idx]), int(ys[idx]))
            best_seed_dist = dmin

    traced: _Trace | None = None
    if attached:
        # Line passing through the player: seed it all around the zone at the straight-line cost from the
        # anchor, so the pieces the zone cuts it into join up and the arm most straight ahead wins.
        walk_cells = np.isin(labels, attached)
        src_y, src_x = np.where(walk_cells & ring)
        src_cost = np.hypot(src_x - px_s, src_y - anchor_y_s)
        dist_map = _geodesic_multi_source(
            walk_cells, [(int(x), int(y), float(c)) for x, y, c in zip(src_x, src_y, src_cost)]
        )
        near_pts: list[_Frontier] = []
        regions: list[npt.NDArray[np.bool_]] = []
        for lbl in attached:
            region = labels == lbl
            pts = _frontier_points(
                dist_map,
                region,
                float(lookahead_px) / scale,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
            near_pts.extend(pts)
            regions.extend([region] * len(pts))
        if near_pts:
            pick = min(range(len(near_pts)), key=lambda i: near_pts[i].score)
            near = near_pts[pick]
            region = regions[pick]
            far = _best_frontier(
                _frontier_points(
                    dist_map,
                    region,
                    float(preview_px) / scale,
                    player_xy=(px, py),
                    scale=scale,
                    preferred_side_sign=preferred_side_sign,
                )
            )
            d_reg = np.where(region & (dist_map >= 0.0), dist_map, np.inf)
            entry = np.unravel_index(int(np.argmin(d_reg)), d_reg.shape)
            min_d = float(d_reg[entry])
            max_d = float(dist_map[region].max())
            reach_px = max_d * scale
            geom = _analyze_corridor_profile(
                dist_map,
                region,
                arc_offset_px=0.0,
                reach_px=reach_px,
                min_d_cells=min_d,
                max_d_cells=max_d,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
            traced = _Trace(
                near=near,
                far=near if far is None else far,
                seed_xy=(float(entry[1] * scale), float(entry[0] * scale)),
                dist_to_line=_lateral_offset_px(dist_map, region, min_d, player_xy=(px, py), scale=scale),
                reach_px=reach_px,
                # The zone hides the line's first stretch, so measure what is left from the player.
                dead_end=reach_px < _MIN_THROUGH_PLAYER_REACH_PX,
                far_preview_xy=geom.far_preview_xy,
                corridor_bearing_deg=geom.corridor_bearing_deg,
                staircase_like=geom.staircase_like,
                line_heading_deg=geom.line_heading_deg,
                signed_lateral_px=geom.signed_lateral_px,
            )

    if traced is None and ends_ahead and rear_px >= _REAR_DEAD_END_MIN_PX:
        # The line runs on straight ahead and ends here: do not let a distant parallel line across a narrow
        # pond or U-bend hijack the planner into a left-right ping-pong loop. Only allow a nearby continuation
        # (<= _ENDS_AHEAD_MAX_JUMP_DIST_PX) such as a small shadow gap on the same leg.
        if best_comp is None or best_seed_dist > _ENDS_AHEAD_MAX_JUMP_DIST_PX:
            return LineContour2DPlan(found=False, at_dead_end=True, rear_px=rear_px, mask_px=mask_px)

    if traced is None and best_comp is not None and best_seed is not None:
        comp_mask = labels == best_comp
        sx, sy = best_seed
        dist_map, max_d_cells = _geodesic_bfs(comp_mask, sx, sy)
        seed_x = float(sx * scale)
        seed_y = float(sy * scale)
        # Discount vertical torso-occlusion gap when the line runs straight through the player.
        torso_inline = seed_y <= py - 40.0 and abs(seed_x - px) <= 95.0
        gap_credit = min(best_seed_dist, 140.0 if torso_inline else 90.0)
        near_cells = max(28.0, float(lookahead_px) - gap_credit) / scale
        far_cells = max(48.0, float(preview_px) - gap_credit) / scale
        near_d = _best_frontier(
            _frontier_points(
                dist_map,
                comp_mask,
                near_cells,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
        )
        if near_d is not None:
            far_d = _best_frontier(
                _frontier_points(
                    dist_map,
                    comp_mask,
                    far_cells,
                    player_xy=(px, py),
                    scale=scale,
                    preferred_side_sign=preferred_side_sign,
                )
            )
            raw = max_d_cells * scale
            reach_px = raw + (gap_credit if raw >= 40.0 else 0.0)
            geom = _analyze_corridor_profile(
                dist_map,
                comp_mask,
                arc_offset_px=gap_credit,
                reach_px=reach_px,
                min_d_cells=0.0,
                max_d_cells=max_d_cells,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
            traced = _Trace(
                near=near_d,
                far=near_d if far_d is None else far_d,
                seed_xy=(seed_x, seed_y),
                dist_to_line=(
                    abs(seed_x - px)
                    if torso_inline
                    else math.hypot(seed_x - px, max(0.0, seed_y - (py - 80.0)))
                ),
                # Total forward reach from the player's feet (counting the player-body occluded straight span).
                reach_px=reach_px,
                dead_end=raw < _MIN_FORWARD_REACH_PX,
                far_preview_xy=geom.far_preview_xy,
                corridor_bearing_deg=geom.corridor_bearing_deg,
                staircase_like=geom.staircase_like,
                line_heading_deg=geom.line_heading_deg,
                signed_lateral_px=geom.signed_lateral_px,
            )

    if traced is None and ends_ahead and rear_px >= _REAR_DEAD_END_MIN_PX:
        # The line runs on straight ahead and ends there: the character is on the route, not past a corner, so a
        # leg crossing just behind is the one it came along (walking on along a short last leg after a corner).
        # With no line under the feet the stub may be something pale (an outfit part): look beside and behind first.
        return LineContour2DPlan(found=False, at_dead_end=True, rear_px=rear_px, mask_px=mask_px)
    if traced is None:
        overshot = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if overshot is not None:
            return overshot
        reacquire = _check_offtrack_reacquire(
            trusted,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if reacquire is not None:
            return reacquire
        return LineContour2DPlan(
            found=False,
            at_dead_end=(rear_px >= _REAR_DEAD_END_MIN_PX or ends_ahead),
            rear_px=rear_px,
            mask_px=mask_px,
        )

    at_dead_end = traced.dead_end and rear_px >= _REAR_DEAD_END_MIN_PX
    if at_dead_end:
        # Even when a tiny (<52 px) corner stub remains ahead of the feet (e.g. after returning from
        # shore-approach fishing right at a 90° bend), check for a continuing lateral side arm before
        # declaring a dead-end and triggering a false 180° turnaround.
        side_arm = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
            include_feet_row=True,
        )
        if side_arm is not None:
            return side_arm
    return LineContour2DPlan(
        found=True,
        at_dead_end=at_dead_end,
        bearing_deg=traced.near.bearing,
        preview_bearing_deg=traced.far.bearing,
        seed_xy=traced.seed_xy,
        target_xy=(traced.near.x, traced.near.y),
        preview_xy=(traced.far.x, traced.far.y),
        dist_to_line_px=traced.dist_to_line,
        reach_px=traced.reach_px,
        rear_px=rear_px,
        mask_px=mask_px,
        far_preview_xy=traced.far_preview_xy,
        corridor_bearing_deg=traced.corridor_bearing_deg,
        staircase_like=traced.staircase_like,
        line_heading_deg=traced.line_heading_deg,
        signed_lateral_px=traced.signed_lateral_px,
    )


def white_line_pivot_dx(bearing_deg: float) -> int:
    """Camera `dx` for one turn-in-place step toward `bearing_deg`.

    Stays below one full correction per step for any likely mouse sensitivity (8-22 px/deg), so a camera
    that is still settling when the next frame is grabbed does not make it overshoot.
    """
    b = float(bearing_deg)
    dx = int(max(-_PIVOT_MAX_DX, min(_PIVOT_MAX_DX, round(b * _PIVOT_GAIN_PX_PER_DEG))))
    if 0 < abs(dx) < _PIVOT_MIN_DX:
        dx = _PIVOT_MIN_DX if dx > 0 else -_PIVOT_MIN_DX
    return dx


def white_line_steer_step(bearing_deg: float, last_bearing_deg: float, *, scale: float = 1.0) -> tuple[bool, int]:
    """Pure Pursuit yaw steering law for white-line patrol: returns `(need_pivot, dx)`.

    `scale` multiplies the walking gains, for a camera that needs more `dx` per degree than the most sensitive one.
    """
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    if abs(b) > _PIVOT_BEARING_DEG:
        return (True, white_line_pivot_dx(b))
    if abs(b) <= _STEER_DEADBAND_DEG:
        return (False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain, cap = 2.0, 150
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain, cap = 3.5, 195
    else:
        gain, cap = 2.5, 150
    s = max(1.0, float(scale))
    dx = int(max(-cap * s, min(cap * s, round(b * gain * s))))
    return (False, dx if abs(dx) >= 12 else 0)


def white_line_rejoin_offset_px(plan: LineContour2DPlan) -> float | None:
    """Signed lateral trim for a forward diagonal step, only on a visible, roughly parallel route.

    A bank-side player can be outside the staircase fit. Use the chord over both previews
    so that a single zig-zag does not steer the camera or determine the side of the route.
    """
    if not plan.found or plan.at_dead_end or white_line_corner_leg_slope(plan) is not None:
        return None
    px, py = PLAYER_TILE_CENTER_XY
    tx, ty = plan.target_xy
    qx, qy = plan.preview_xy
    fx, fy = plan.far_preview_xy
    if (fx, fy) == (0.0, 0.0):
        fx, fy = qx, qy
    # A diagonal can close at most one lateral pixel per forward ground pixel.
    # Require the near point ahead of that step and the rest of the route still advancing.
    if not (py > ty > qy >= fy) or plan.reach_px < DEFAULT_PREVIEW_PX:
        return None
    offsets = (tx - px, qx - px, fx - px)
    if min(offsets) <= 0.0 <= max(offsets):
        return None
    offset = sum(offsets) / len(offsets)
    if max(abs(offset), plan.dist_to_line_px) > min(DEFAULT_LOOKAHEAD_PX / math.sqrt(2), (py - ty) / _FORESHORTENING_Y):
        return None
    if abs(fx - tx) > (ty - fy) / _FORESHORTENING_Y:
        return None
    return offset


def white_line_corner_leg_slope(plan: LineContour2DPlan, player_xy: tuple[float, float] | None = None) -> float | None:
    """Screen slope (dy/dx) of the leg past a sharp corner ahead, or `None` if none is ahead.

    A sharp corner is ahead once both look-ahead points are on the next leg and it runs across the screen: the
    slope is that of the line through them. Confirmed alternating staircases glide diagonally past individual steps.
    """
    if not plan.found or plan.at_dead_end or plan.staircase_like:
        return None
    px = float(PLAYER_TILE_CENTER_XY[0]) if player_xy is None else float(player_xy[0])
    tx, ty = plan.target_xy
    qx, qy = plan.preview_xy
    run = qx - tx
    # The far point lies farther out along the leg, on the side the near one is on (or the near one straight ahead).
    if abs(run) < _CORNER_MIN_RUN_PX or (tx - px) * run < 0.0:
        return None
    slope = (qy - ty) / run
    # A farther point may already lie on the *following* leg of a real Z-bend.
    # Only a confirmed alternating corridor can override the local corner.
    return None if abs(slope) > _CORNER_MAX_SLOPE else slope


def white_line_corner_ahead_px(
    plan: LineContour2DPlan, player_xy: tuple[float, float] | None = None, *, leg_slope: float | None = None
) -> float | None:
    """Screen px the character still has to walk straight on to reach a sharp corner, or `None` if none is ahead.

    The corner is where the line straight ahead of the feet meets the next leg (`white_line_corner_leg_slope`),
    taken through the near point at `leg_slope` instead when given (a slope read over several frames). Negative
    once the character has walked past it.
    """
    slope = white_line_corner_leg_slope(plan, player_xy)
    if slope is None:
        return None
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )
    tx, ty = plan.target_xy
    return py - (ty + (px - tx) * (slope if leg_slope is None else leg_slope))


def white_line_corner_turn_deg(
    plan: LineContour2DPlan,
    player_xy: tuple[float, float] | None = None,
    *,
    leg_slope: float | None = None,
) -> float | None:
    """Ground-plane camera turn angle (deg, e.g. ±90°) to align parallel with the leg past a sharp corner."""
    slope = white_line_corner_leg_slope(plan, player_xy)
    if slope is None:
        return None
    eff_slope = slope if leg_slope is None else float(leg_slope)
    run = plan.preview_xy[0] - plan.target_xy[0]
    sign = 1.0 if run >= 0.0 else -1.0
    # Screen vector `(sign, sign * eff_slope)` -> ground vector `(sign, -sign * eff_slope / _FORESHORTENING_Y)`.
    return math.degrees(math.atan2(sign, -sign * eff_slope / _FORESHORTENING_Y))


def should_white_line_sprint(
    *,
    walking: bool,
    plan: LineContour2DPlan | None,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_ticks: int = 3,
) -> bool:
    """Decide whether white-line patrol should hold Shift sprint (auto-brakes on bends/fish/ends)."""
    if (
        (not walking)
        or plan is None
        or (not plan.found)
        or plan.at_dead_end
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    if plan.staircase_like and (plan.line_heading_deg is not None or plan.corridor_bearing_deg is not None):
        eff_heading = (
            float(plan.line_heading_deg)
            if plan.line_heading_deg is not None
            else float(plan.corridor_bearing_deg or 0.0)
        )
        min_reach = 240.0 if currently_sprinting else 285.0
        if float(plan.reach_px) < min_reach:
            return False
        max_dist = 95.0 if currently_sprinting else 65.0
        if float(plan.dist_to_line_px) > max_dist or abs(float(plan.signed_lateral_px)) > max_dist:
            return False
        max_corridor = 13.0 if currently_sprinting else 9.0
        if abs(eff_heading) > max_corridor:
            return False
        if (not currently_sprinting) and int(straight_ticks) < 3:
            return False
        return True
    min_reach = 195.0 if currently_sprinting else 235.0
    if float(plan.reach_px) < min_reach:
        return False
    max_dist = 110.0 if currently_sprinting else 75.0
    if float(plan.dist_to_line_px) > max_dist:
        return False
    if plan.line_heading_deg is not None:
        max_lat = 70.0 if currently_sprinting else 55.0
        if abs(float(plan.signed_lateral_px)) > max_lat:
            return False
        max_heading = 14.0 if currently_sprinting else 10.0
        if abs(float(plan.line_heading_deg)) > max_heading:
            return False
        if abs(float(plan.preview_bearing_deg) - float(plan.bearing_deg)) > (20.0 if currently_sprinting else 16.0):
            return False
        if (not currently_sprinting) and int(straight_ticks) < 3:
            return False
        return True
    max_bearing = 15.0 if currently_sprinting else 10.0
    max_preview = 22.0 if currently_sprinting else 16.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    if (not currently_sprinting) and int(straight_ticks) < 3:
        return False
    return True


def smooth_white_line_turnaround(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    plan_fn: Callable[[Frame], LineContour2DPlan] = plan_white_line_contour_2d,
    camera_move_fn: Callable[..., object] | None = None,
    turn_sign: int = 1,
    px_per_deg: float | None = None,
    restore_pitch: bool = True,
) -> bool:
    """Smoothly rotate ~180° until the reverse white line locks straight ahead.

    `restore_pitch=False`: leave the camera pitch alone (a route walked with a low camera).
    """
    move_fn = _nav_ctrl.relative_camera if camera_move_fn is None else camera_move_fn
    sign = 1 if turn_sign >= 0 else -1
    if px_per_deg is not None and float(px_per_deg) > 0.0:
        ppd = float(px_per_deg)
        step_abs = max(80, min(260, int(round(18.0 * ppd))))
        min_dx = max(240, int(round(135.0 * ppd)))
        max_dx = max(min_dx + step_abs * 2, int(round(260.0 * ppd)))
    else:
        step_abs = _TURNAROUND_STEP_DX
        min_dx = _TURNAROUND_MIN_DX
        max_dx = _TURNAROUND_MAX_DX
    total_dx = 0
    adapter.check()
    while total_dx < max_dx and not runtime.stopped:
        step_dx = sign * step_abs
        move_fn(runtime.controller, step_dx, 0)
        total_dx += abs(step_dx)
        runtime.sleep(0.055)
        if total_dx < min_dx:
            continue
        frame = runtime.capture()
        if frame is None:
            continue
        plan = plan_fn(frame)
        if (
            plan.found
            and not plan.at_dead_end
            and plan.reach_px >= _TURNAROUND_LOCK_REACH_PX
            and abs(plan.bearing_deg) <= _TURNAROUND_LOCK_BEARING_DEG
        ):
            if restore_pitch:
                pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=move_fn)
            return True
    if restore_pitch:
        pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=move_fn)
    return not runtime.stopped
