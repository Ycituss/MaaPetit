"""Inland lake fish detection, land-barrier filtering, and bobber localization helpers for 《星布谷地》(Petit Planet).

Combines the bundled YOLOv8n fish shadow detector (`FishDetectorAI`, `resource/model/fish/fish_det.onnx`)
with the lightweight 3-class inland semantic segmenter (`InlandSegmenterAI`,
`resource/model/inland/inland_seg.onnx`, outputting `land / white_line / inland_water`) while masking out
HUD overlays, the player sprite/nickname strip, and the white-line soil road directly beneath the player.
Also provides ray-based grass land-bridge / peninsula barrier rejection, asymmetric cast-ready gating
(tight upper window for sunken ponds, wide lower window leveraging downward camera pan), and real
red-and-white floating bobber detection inside the inland water mask.

Registration-free module safe to import from actions and unit tests.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.adaptive_flick import bank_offset
from obsyc.agent.coastal_ai import get_fish_detector
from obsyc.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    FishShadow,
    _fish_hud_mask,
    _has_nearby_bullseye_beacon,
    select_fish_shadows,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegmenterAI, get_inland_segmenter
from obsyc.agent.tree_chopping.line import detect_route_line
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY, build_player_sprite_mask

INLAND_FISH_MIN_Y: float = 115.0
INLAND_FISH_MAX_DIST_PX: float = 560.0
INLAND_READY_MIN_Y: float = 255.0
INLAND_READY_MAX_DIST_PX: float = 355.0
INLAND_SIDE_READY_MIN_Y: float = 275.0
INLAND_SIDE_READY_MAX_DIST_PX: float = 395.0
INLAND_LOWER_READY_MIN_Y: float = 430.0
INLAND_LOWER_READY_MAX_DIST_PX: float = 520.0
INLAND_CORNER_TURN_MIN_DEG: float = 22.0
INLAND_CORNER_READY_MIN_Y: float = 175.0
INLAND_CORNER_READY_MAX_DIST_PX: float = 465.0
INLAND_CORNER_READY_MIN_SIDE_PX: float = 90.0
INLAND_AT_SHORE_READY_MIN_Y: float = 200.0
INLAND_AT_SHORE_READY_MAX_DIST_PX: float = 335.0
INLAND_REACH_MARGIN_DIST_PX: float = 40.0
INLAND_REACH_MARGIN_Y_PX: float = 25.0
INLAND_REACH_MARGIN_SIDE_PX: float = 20.0
INLAND_REACH_WATER_RADIUS_PX: float = 36.0
INLAND_BOTTOM_FIRST_Y_WEIGHT: float = 1.5

INLAND_AI_CONF_FISH: float = 0.35
INLAND_AI_CONF_GOLD: float = 0.36
INLAND_AI_ESCAPE_CONF_FISH: float = 0.22
INLAND_WATER_MAX_DIST_PX: float = 28.0
INLAND_LAND_BARRIER_MAX_SPAN_PX: float = 180.0
_BARRIER_RAY_SAMPLES: int = 32

SKIP_ZONE_RADIUS_PX: float = 110.0
SKIP_ZONE_TTL_S: float = 14.0
SKIP_ZONE_OUT_OF_RANGE_TTL_S: float = 8.0
AHEAD_CANCEL_HALF_W_PX: float = 90.0
AHEAD_CANCEL_MAX_Y_PX: float = 380.0

# 浮漂周围水波纹：亮白色环带（低饱和、高亮度）落在浮漂外侧的窄环内。
_RIPPLE_INNER_RADIUS_PX: float = 14.0
_RIPPLE_OUTER_RADIUS_PX: float = 45.0
_RIPPLE_WHITE_S_MAX: int = 120
_RIPPLE_WHITE_V_MIN: int = 140
_RIPPLE_MIN_RATIO: float = 0.11

SkipZone = tuple[float, float, float]  # (cx, cy, expire_at_monotonic)


def build_inland_exclusion_mask(
    bgr: Frame,
    *,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    mask_route_line: bool = True,
    water_mask: Frame | None = None,
) -> Frame:
    """Mask HUD, player sprite + nickname strip, and the narrow white-line strip on the road.

    When `water_mask` is provided, pixels inside water are never excluded by HSV white-line
    detection so white aiming reticles, bobber ripples, and cast fishing lines over the pond
    never blind fish shadow detection.
    """
    h, w = bgr.shape[:2]
    mask = _fish_hud_mask(bgr).copy()
    mask[build_player_sprite_mask(h, w) > 0] = 255

    px_i, py_i = int(round(player_xy[0])), int(round(player_xy[1]))
    cv2.circle(mask, (px_i, py_i), 52, (255,), -1)
    # Own-nickname bar directly above the character's head.
    mask[max(0, py_i - 128) : max(0, py_i - 88), max(0, px_i - 72) : min(w, px_i + 72)] = 255

    if mask_route_line:
        line = detect_route_line(bgr)
        wm: Frame | None = None
        if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
            wm = (
                water_mask
                if water_mask.shape[:2] == (h, w)
                else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            )
            line = line.copy()
            line[wm > 0] = 0
        if int(np.count_nonzero(line)) > 0:
            # Dilate ~24 px around the white line (stays inside the ~90 px soil road, rejecting dirt-bank edges).
            road_strip = cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
            if wm is not None:
                road_strip[wm > 0] = 0
            mask[road_strip > 0] = 255
    return mask


def _classify_water_lighting(bgr: Frame, water_mask: Frame | None) -> tuple[bool, bool]:
    """Return `(is_warm_sunset, is_dim_night)` from pixels strictly inside `water_mask`."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0 or bgr.ndim != 3:
        return (False, False)
    h, w = bgr.shape[:2]
    wm = water_mask if water_mask.shape[:2] == (h, w) else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    # Subsample by 4x for <0.1 ms latency
    sub_mask = wm[::4, ::4] > 0
    if int(np.count_nonzero(sub_mask)) < 120:
        return (False, False)
    pix = bgr[::4, ::4][sub_mask]
    mean_b = float(pix[:, 0].mean())
    mean_g = float(pix[:, 1].mean())
    mean_r = float(pix[:, 2].mean())
    is_warm_sunset = mean_b < mean_g * 0.78 and mean_b < 72.0 and mean_g >= 30.0
    is_dim_night = max(mean_b, mean_g, mean_r) < 88.0
    return (is_warm_sunset, is_dim_night)


def _normalize_water_for_fish_det(bgr: Frame, *, is_warm_sunset: bool) -> Frame:
    """Shift warm golden-olive sunset water (or dim dusk/night water) toward daylight cyan-teal for `fish_det`."""
    f = bgr.astype(np.float32)
    if is_warm_sunset:
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        out = np.stack(
            (
                np.clip(g * 1.45 + b * 0.25, 0.0, 255.0),
                np.clip(g * 1.25 + b * 0.15, 0.0, 255.0),
                np.clip(r * 0.72 + b * 0.15, 0.0, 255.0),
            ),
            axis=-1,
        )
        return out.astype(np.uint8)
    return np.clip(f * 1.42 + 14.0, 0.0, 255.0).astype(np.uint8)


@video_annotations.show_fish
def detect_inland_fish_shadows(
    bgr: Frame,
    *,
    conf_fish: float = INLAND_AI_CONF_FISH,
    conf_gold: float = INLAND_AI_CONF_GOLD,
    max_y: int | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_xy: tuple[float, float] | None = None,
    mask_route_line: bool = True,
    water_mask: Frame | None = None,
    exclusion_mask: Frame | None = None,
    use_inland_seg: bool = True,
    inland_segmenter: InlandSegmenterAI | None = None,
    include_lead_water: bool = False,
) -> list[FishShadow]:
    """Detect fish shadows and gold-rimmed fish on an inland lake (using `inland_seg` water mask if present)."""
    fish_ai = get_fish_detector()
    if fish_ai is None or bgr.size == 0:
        return []

    eff_water = water_mask
    if eff_water is None and use_inland_seg:
        seg = inland_segmenter if inland_segmenter is not None else get_inland_segmenter()
        if seg is not None:
            seg_res = seg.segment(bgr)
            if seg_res is not None and seg_res.water_px >= 2500:
                eff_water = seg_res.water_mask

    hud_and_land = (
        exclusion_mask
        if exclusion_mask is not None
        else build_inland_exclusion_mask(
            bgr,
            player_xy=player_xy,
            mask_route_line=mask_route_line,
            water_mask=eff_water,
        )
    )
    eff_max_y = int(bgr.shape[0]) if max_y is None else int(max_y)
    ai_hits = list(
        fish_ai.detect(
            bgr,
            conf_fish=conf_fish,
            conf_gold=conf_gold,
            min_y=65,
            max_y=eff_max_y,
            hud_mask=hud_and_land,
            exclude_xy=exclude_xy,
            water_mask=eff_water,
            max_water_dist_px=INLAND_WATER_MAX_DIST_PX if eff_water is not None else None,
            pier_mask=None,
            player_xy=player_xy,
        )
    )

    is_warm_sunset, is_dim_night = _classify_water_lighting(bgr, eff_water)
    if eff_water is not None and (is_warm_sunset or is_dim_night):
        norm_bgr = _normalize_water_for_fish_det(bgr, is_warm_sunset=is_warm_sunset)
        extra_hits = fish_ai.detect(
            norm_bgr,
            conf_fish=conf_fish,
            conf_gold=conf_gold,
            min_y=65,
            max_y=eff_max_y,
            hud_mask=hud_and_land,
            exclude_xy=exclude_xy,
            water_mask=eff_water,
            max_water_dist_px=INLAND_WATER_MAX_DIST_PX,
            pier_mask=None,
            player_xy=player_xy,
        )
        for eh in extra_hits:
            dup_idx = next(
                (i for i, h0 in enumerate(ai_hits) if math.hypot(eh.cx - h0.cx, eh.cy - h0.cy) <= 38.0),
                None,
            )
            if dup_idx is None:
                ai_hits.append(eh)
            elif eh.confidence > ai_hits[dup_idx].confidence:
                ai_hits[dup_idx] = eh

    if not ai_hits:
        return []

    hsv_ai = (
        cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in ai_hits)
        else None
    )
    filtered: list[FishShadow] = []
    for d in ai_hits:
        if (
            d.is_gold
            and hsv_ai is not None
            and max(d.box[2], d.box[3]) <= 45
            and _has_nearby_bullseye_beacon(
                hsv_ai[:, :, 0], hsv_ai[:, :, 1], hsv_ai[:, :, 2], d.cx, d.cy
            )
        ):
            continue
        filtered.append(
            FishShadow(
                cx=d.cx,
                cy=d.cy,
                area_px=d.area_px,
                peak_contrast=round(d.confidence * 100.0, 1),
                box=d.box,
                dist_to_player=d.dist_to_player,
                is_gold=d.is_gold,
                source="ai_gold" if d.is_gold else "ai_fish",
                lead_water=eff_water if include_lead_water else None,
            )
        )
    return filtered


def _inland_cast_priority_key(fish: FishShadow, *, prioritize_gold: bool) -> tuple[int, float, float]:
    """Rank ready inland fish bottom-to-top within each quality tier.

    Patrol always advances upward (`-y`), so fish lower on screen (larger `cy`) will scroll out
    of view first if we step forward, whereas fish higher on screen lie along our upcoming path.
    """
    tier = 0 if (prioritize_gold and fish.is_gold) else 1
    score = float(fish.dist_to_player) - float(fish.cy) * INLAND_BOTTOM_FIRST_Y_WEIGHT
    return (tier, score, float(fish.dist_to_player))


def _fish_in_inland_reach_envelope(fish: FishShadow) -> bool:
    """Conservative outer envelope around all ready/corner bands, used to drop unreachable fish early."""
    y = float(fish.cy)
    dist = float(fish.dist_to_player)
    if y >= INLAND_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX and dist <= INLAND_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX:
        return True
    if y >= INLAND_SIDE_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX and dist <= INLAND_SIDE_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX:
        return True
    if y >= INLAND_LOWER_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX and dist <= INLAND_LOWER_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX:
        return True
    if y >= INLAND_AT_SHORE_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX and dist <= INLAND_AT_SHORE_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX:
        return True
    if y >= INLAND_CORNER_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX and dist <= INLAND_CORNER_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX:
        return abs(float(fish.cx) - float(PLAYER_SCREEN_CENTER[0])) >= INLAND_CORNER_READY_MIN_SIDE_PX - INLAND_REACH_MARGIN_SIDE_PX
    return False


def _fish_has_pond_water(
    fish: FishShadow,
    water_mask: Frame | None,
    *,
    radius_px: float = INLAND_REACH_WATER_RADIUS_PX,
) -> bool:
    """Return True when the fish center is supported by nearby water (or no water mask is available)."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return True
    h, w = water_mask.shape[:2]
    sx = int(round(float(fish.cx) * w / 1280.0))
    sy = int(round(float(fish.cy) * h / 720.0))
    rx = max(6, int(round(radius_px * w / 1280.0)))
    ry = max(6, int(round(radius_px * h / 720.0)))
    if sx < 0 or sy < 0 or sx >= w or sy >= h:
        return False
    window = water_mask[max(0, sy - ry) : min(h, sy + ry + 1), max(0, sx - rx) : min(w, sx + rx + 1)]
    return bool(window.size and np.any(window > 0))


def filter_castable_inland_fishes(
    fishes: Sequence[FishShadow],
    *,
    target_quality: str = "all",
    skip_zones: Iterable[SkipZone] = (),
    now: float = 0.0,
    direct_cast: bool = False,
    water_mask: Frame | None = None,
    bank_aware: bool = False,
) -> list[FishShadow]:
    """Apply quality policy, cast-reach envelope, pond water/barrier, skip zones, and ordering."""
    active_zones = [(zx, zy) for zx, zy, exp in skip_zones if exp > now]
    ranked = select_fish_shadows(list(fishes), target_quality=target_quality)
    out: list[FishShadow] = []
    for fish in ranked:
        if fish.cy < INLAND_FISH_MIN_Y:
            continue
        # Predictive pond casts fill the mid-lower sides beyond the old circular envelope;
        # far-side targets are still gated by pond water, land barriers, and (at shore) the dual-bank arc.
        in_direct_reach = direct_cast and (
            fish.cy >= INLAND_SIDE_READY_MIN_Y or within_pond_cast_reach(fish)
        )
        if not in_direct_reach and fish.dist_to_player > INLAND_FISH_MAX_DIST_PX:
            continue
        if not in_direct_reach and not _fish_in_inland_reach_envelope(fish):
            continue
        if not _fish_has_pond_water(fish, water_mask):
            continue
        if is_fish_separated_by_land_barrier(fish, water_mask, bank_aware=bank_aware):
            continue
        if any(math.hypot(fish.cx - zx, fish.cy - zy) <= SKIP_ZONE_RADIUS_PX for zx, zy in active_zones):
            continue
        out.append(fish)
    prioritize_gold = str(target_quality or "all").strip().lower() == "gold_priority"
    out.sort(key=lambda f: _inland_cast_priority_key(f, prioritize_gold=prioritize_gold))
    return out


def is_fish_separated_by_land_barrier(
    fish: FishShadow,
    water_mask: Frame | None,
    *,
    player_xy: tuple[float, float] = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])),
    bank_aware: bool = False,
) -> bool:
    """Return True when a grass bridge or wide land peninsula separates the player from `fish`'s pond.

    Checks the straight ray from `player_xy` to `(fish.cx, fish.cy)` against `water_mask`:
    1. Water -> Land (>= 3 consecutive samples) -> Water crossing: a land bridge between two ponds.
    2. Wide initial land span (> 180 px before first water): the fish sits in the *next* pond ahead
       across a peninsula rather than in the pond immediately beside the player.
    """
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return False
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    fx, fy = float(fish.cx), float(fish.cy)
    total_dist = math.hypot(fx - px, fy - py)
    if total_dist < 60.0:
        return False

    samples: list[bool] = []
    for i in range(_BARRIER_RAY_SAMPLES):
        t = 0.06 + (0.90 * i / max(1, _BARRIER_RAY_SAMPLES - 1))
        sx = int(round((px + (fx - px) * t) * w / 1280.0))
        sy = int(round((py + (fy - py) * t) * h / 720.0))
        x0, x1 = max(0, sx - 2), min(w, sx + 3)
        y0, y1 = max(0, sy - 2), min(h, sy + 3)
        if x1 <= x0 or y1 <= y0:
            samples.append(False)
            continue
        samples.append(bool(np.any(water_mask[y0:y1, x0:x1] > 0)))

    # 1. Detect water -> land (>=3) -> water crossing (land bridge separating two ponds).
    state = 0  # 0=init_land, 1=first_water, 2=mid_land
    w1_run = 0
    land_run = 0
    w2_run = 0
    for in_w in samples:
        if state == 0:
            if in_w:
                w1_run += 1
                if w1_run >= 2:
                    state = 1
            else:
                w1_run = 0
        elif state == 1:
            if not in_w:
                land_run += 1
                if land_run >= 3:
                    state = 2
            else:
                land_run = 0
        else:
            if in_w:
                w2_run += 1
                if w2_run >= 2:
                    return True
            else:
                w2_run = 0

    # 2. Detect wide land peninsula separating player from the next pond ahead.
    first_w_idx = next((idx for idx, v in enumerate(samples) if v), None)
    if first_w_idx is None:
        # The ray ends at 96% of the distance. A close fish touching a sloping
        # bank can have no wet samples, even when its center is in this pond.
        # Never bypass a water/land/water crossing or the wide peninsula limit.
        if bank_aware and total_dist <= INLAND_LAND_BARRIER_MAX_SPAN_PX:
            offset = bank_offset(water_mask, fx, fy)
            if offset is not None:
                dx, dy = offset
                ix, iy = round(fx * w / 1280), round(fy * h / 720)
                if water_mask[iy, ix] > 0 and (fx - px) * dx + (fy - py) * dy > 0:
                    return False
        return True
    first_t = 0.06 + (0.90 * first_w_idx / max(1, _BARRIER_RAY_SAMPLES - 1))
    land_span_px = first_t * total_dist
    if land_span_px > INLAND_LAND_BARRIER_MAX_SPAN_PX:
        return True
    return False


def within_pond_cast_reach(fish: FishShadow, view_scale: tuple[float, float] = (1.0, 1.0)) -> bool:
    """Is the centre inside the outer arc at both recorded bank heights?"""
    # 1280x720, before holding the rod. Register the reticle sweeps to the
    # stationary bank, then fit both water arcs with a shared perspective
    # scale. The outer radius is three times the inner one (195 x 139 px
    # at the origin). The water-plane origin shifts with the drop to water.
    # Fitted on 16:9. Normalized 16:10 / 21:9 frames squeeze one axis about
    # the screen centre; undo that first. Window size cancels in normalization.
    sx, sy = view_scale
    cx = 640.0 + (fish.cx - 640.0) / (sx if sx > 0 else 1.0)
    cy = 360.0 + (fish.cy - 360.0) / (sy if sy > 0 else 1.0)
    dx = (cx - PLAYER_SCREEN_CENTER[0]) / 585.0
    for origin_y in (476.0, 536.0):
        dy = cy - origin_y
        scale = 1.0 + dy / 1541.0
        if math.hypot(dx, dy / 417.0) > scale:
            return False
    return True


def is_ready_to_cast_inland(
    fish: FishShadow,
    *,
    water_mask: Frame | None = None,
    corner_turn_deg: float = 0.0,
    approach_shore: bool = False,
    at_shore: bool = False,
    bank_aware: bool = False,
    direct_cast: bool = False,
    view_scale: tuple[float, float] = (1.0, 1.0),
) -> bool:
    """Return True when the fish is inside the asymmetric cast band (or about to be left behind by a corner turn)."""
    if is_fish_separated_by_land_barrier(fish, water_mask, bank_aware=bank_aware):
        return False
    if direct_cast:
        # Predictive pond casts use the fitted dual-bank reach instead of the old
        # circular cutoffs that clipped the left/right mid-lower sides:
        # - Standing at shore (chain cast): anywhere inside the dual-bank outer arc.
        # - Stopping during patrol with shore approach: fill the mid-lower sides
        #   (y >= 275) edge-to-edge since a sideways step toward the bank follows,
        #   while keeping the upper front (255 <= y < 275) inside the outer arc.
        # - Patrol without shore approach: y >= 255 inside the dual-bank outer arc.
        if at_shore:
            if within_pond_cast_reach(fish, view_scale):
                return True
        elif approach_shore and fish.cy >= INLAND_SIDE_READY_MIN_Y:
            return True
        elif fish.cy >= INLAND_READY_MIN_Y and within_pond_cast_reach(fish, view_scale):
            return True
    else:
        if fish.cy >= INLAND_READY_MIN_Y and fish.dist_to_player <= INLAND_READY_MAX_DIST_PX:
            return True
        if fish.cy >= INLAND_SIDE_READY_MIN_Y and fish.dist_to_player <= INLAND_SIDE_READY_MAX_DIST_PX:
            return True
        if fish.cy >= INLAND_LOWER_READY_MIN_Y and fish.dist_to_player <= INLAND_LOWER_READY_MAX_DIST_PX:
            return True
        if at_shore and fish.cy >= INLAND_AT_SHORE_READY_MIN_Y and fish.dist_to_player <= INLAND_AT_SHORE_READY_MAX_DIST_PX:
            return True
    # Outside-corner rescue: when the route ahead turns away from a visible adjacent-pond fish,
    # rotating the camera first swings the fish off the bottom-side edge forever. Catch it before turning.
    if (
        approach_shore
        and water_mask is not None
        and abs(corner_turn_deg) >= INLAND_CORNER_TURN_MIN_DEG
        and fish.cy >= INLAND_CORNER_READY_MIN_Y
        and fish.dist_to_player <= INLAND_CORNER_READY_MAX_DIST_PX
    ):
        dx = float(fish.cx) - float(PLAYER_SCREEN_CENTER[0])
        if abs(dx) >= INLAND_CORNER_READY_MIN_SIDE_PX and dx * float(corner_turn_deg) < 0.0:
            return True
    return False


def inland_cancel_cooldown_s(cancel_reason: str | None) -> float:
    """Mandatory forward-patrol cooldown after a cancelled aim so the bot moves closer/past instead of retrying in place."""
    if cancel_reason in ("out_of_range", "on_target_miss"):
        return 2.2
    if cancel_reason in ("no_reticle", "target_lost"):
        return 1.4
    return 1.8


def infer_cancel_hint(target: FishShadow) -> tuple[str | None, str | None]:
    """Infer `(ocean_side, cancel_direction)` so a cancelled aim pulls the reticle back onto the white-line bank."""
    px = float(PLAYER_SCREEN_CENTER[0])
    if abs(target.cx - px) < AHEAD_CANCEL_HALF_W_PX and target.cy < AHEAD_CANCEL_MAX_Y_PX:
        return (None, "down")
    return ("left" if target.cx < px else "right", None)


def detect_inland_bobber(
    bgr: Frame,
    water_mask: Frame | None,
) -> tuple[int, int] | None:
    """Locate the floating red-and-white fishing bobber inside `water_mask` (returns `(cx, cy)` or `None`).

    Used during `wait_for_bite` so escape detection anchors on the *actual* bobber in the water
    even if a false-positive reticle hit produced a drifted `drop_xy`.
    """
    if bgr.ndim != 3 or bgr.size == 0 or water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = bgr.shape[:2]
    wm = water_mask if water_mask.shape[:2] == (h, w) else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    wm_roi = wm.copy()
    wm_roi[: int(round(h * 110.0 / 720.0)), :] = 0
    wm_roi[int(round(h * 635.0 / 720.0)) :, :] = 0
    wm_roi[:, : int(round(w * 160.0 / 1280.0))] = 0
    wm_roi[:, int(round(w * 1160.0 / 1280.0)) :] = 0
    # Exclude bottom-right [Z] food & [Tab] tool HUD slots so food icons never match as a bobber.
    wm_roi[int(round(h * 525.0 / 720.0)) :, int(round(w * 1005.0 / 1280.0)) :] = 0
    # Exclude the character sprite & hands/cuffs so pinkish sleeves near the bank never match as a bobber.
    player_excl = build_player_sprite_mask(h, w).copy()
    pcx = int(round(float(PLAYER_TILE_CENTER_XY[0]) * w / 1280.0))
    pcy = int(round(float(PLAYER_TILE_CENTER_XY[1]) * h / 720.0))
    cv2.circle(player_excl, (pcx, pcy), int(round(78.0 * min(w / 1280.0, h / 720.0))), (255,), -1)
    wm_roi[player_excl > 0] = 0
    if int(np.count_nonzero(wm_roi)) < 1500:
        return None

    # Dilate moderately so a small non-water cutout right on the bobber stays included, without reaching shore/player.
    wm_dilated = cv2.dilate(wm_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    wm_dilated[player_excl > 0] = 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (
        ((h_ch <= 15) | (h_ch >= 166))
        & (s_ch >= 75)
        & (v_ch >= 85)
        & (wm_dilated > 0)
    ).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(red)

    best_xy: tuple[int, int] | None = None
    best_score = 0.0
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if not (35 <= area <= 380 and 6 <= bw <= 30 and 6 <= bh <= 30):
            continue
        if max(bw, bh) / max(1.0, float(min(bw, bh))) > 2.2:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        ix, iy = int(round(cx)), int(round(cy))
        x0, x1 = max(0, ix - 56), min(w, ix + 57)
        y0, y1 = max(0, iy - 56), min(h, iy + 57)
        water_ring = float(np.mean(wm_roi[y0:y1, x0:x1] > 0))
        if water_ring < 0.52:
            continue
        # Require open water on all 4 cardinal sides so a character sleeve/hand at the bank edge never matches.
        sides_in_water = 0
        for sx0, sx1, sy0, sy1 in (
            (max(0, ix - 56), max(0, ix - 14), max(0, iy - 18), min(h, iy + 19)),
            (min(w, ix + 14), min(w, ix + 56), max(0, iy - 18), min(h, iy + 19)),
            (max(0, ix - 18), min(w, ix + 19), max(0, iy - 56), max(0, iy - 14)),
            (max(0, ix - 18), min(w, ix + 19), min(h, iy + 14), min(h, iy + 56)),
        ):
            if sx1 > sx0 and sy1 > sy0 and float(np.mean(wm_roi[sy0:sy1, sx0:sx1] > 0)) >= 0.22:
                sides_in_water += 1
        if sides_in_water < 4:
            continue
        lx0, lx1 = max(0, int(cx) - 24), min(w, int(cx) + 25)
        ly0, ly1 = max(0, int(cy) - 24), min(h, int(cy) + 25)
        white_px = int(np.count_nonzero((s_ch[ly0:ly1, lx0:lx1] <= 70) & (v_ch[ly0:ly1, lx0:lx1] >= 155)))
        if white_px < 40:
            continue
        score = min(float(area), 180.0) + min(float(white_px), 240.0) + water_ring * 120.0
        if score > best_score:
            best_score = score
            best_xy = (int(round(cx)), int(round(cy)))
    return best_xy


def detect_inland_bobber_ripple(
    bgr: Frame,
    water_mask: Frame | None,
    bobber_xy: tuple[int, int],
) -> bool:
    """Detect bright water-ripple rings around the floating bobber.

    The bobber itself is excluded by the inner radius; only bright, low-saturation
    pixels on water inside the surrounding annulus count toward the ripple score.
    """
    if (
        bgr.ndim != 3
        or bgr.size == 0
        or water_mask is None
        or water_mask.ndim != 2
        or water_mask.size == 0
    ):
        return False
    h, w = bgr.shape[:2]
    wm = (
        water_mask
        if water_mask.shape[:2] == (h, w)
        else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    scale = float(h) / 720.0
    rin = _RIPPLE_INNER_RADIUS_PX * scale
    rout = _RIPPLE_OUTER_RADIUS_PX * scale
    cx, cy = bobber_xy
    x0 = max(0, int(math.floor(cx - rout)))
    x1 = min(w, int(math.ceil(cx + rout)) + 1)
    y0 = max(0, int(math.floor(cy - rout)))
    y1 = min(h, int(math.ceil(cy + rout)) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = bgr[y0:y1, x0:x1]
    wm_roi = wm[y0:y1, x0:x1] > 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    annulus = (dist2 >= rin * rin) & (dist2 <= rout * rout) & wm_roi
    total = int(np.count_nonzero(annulus))
    # A sliver of water or uniform glare is not evidence of a ripple.
    if total < max(64, 0.4 * math.pi * (rout * rout - rin * rin)):
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    white = (s <= _RIPPLE_WHITE_S_MAX) & (v >= _RIPPLE_WHITE_V_MIN) & annulus
    count = int(np.count_nonzero(white))
    ratio = count / total
    if ratio >= 0.75:
        return False
    if ratio >= _RIPPLE_MIN_RATIO:
        return True

    # Contact produces narrow cyan arcs, often above the red cap. Count angular
    # coverage rather than fill, so a bright fishing line cannot qualify alone.
    blue = (hsv[:, :, 0] >= 86) & (hsv[:, :, 0] <= 116) & (s >= 42) & (v >= 145)
    if np.count_nonzero(blue & wm_roi) < 12:
        return False
    local = cv2.blur(v, (9, 9))
    bright = blue & wm_roi & (cv2.subtract(v, local) >= 18)
    row, col = np.nonzero(bright)
    if len(row) < max(14, round(30 * scale)):
        return False
    dx = (col + x0 - cx) / scale
    for offset in (0, 7, 14, 21):
        dy = (row + y0 - cy) / scale + offset
        # Foreshortened rings project as ellipses on the water plane.
        radius = np.hypot(dx, dy * 1.35)
        sectors = np.floor(np.arctan2(dy * 1.35, dx) * (6 / math.pi)).astype(int) % 12
        for inner in (7, 12, 17, 22, 27, 32):
            band = (radius >= inner) & (radius < inner + 10)
            bins = np.bincount(sectors[band], minlength=12)
            if np.count_nonzero(bins >= max(2, round(3 * scale))) >= 7:
                return True
    return False


def shift_skip_zones(
    zones: list[SkipZone],
    *,
    shift_dx: float = 0.0,
    shift_dy: float = 0.0,
    now: float = 0.0,
) -> list[SkipZone]:
    """Translate active skip zones by on-screen ground motion and prune expired / off-screen entries."""
    kept: list[SkipZone] = []
    for zx, zy, exp in zones:
        if exp <= now:
            continue
        nx = zx + float(shift_dx)
        ny = zy + float(shift_dy)
        if -80.0 <= nx <= 1360.0 and -40.0 <= ny <= 740.0:
            kept.append((nx, ny, exp))
    return kept
