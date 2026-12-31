"""Under-feet ROI vision & geometry analysis for low-angle backward-walk auto tree chopping.

Operates on normalized `1280x720` frames in the fixed low-angle chase camera while walking
backwards (`S` key = toward screen bottom):
  - Player feet stand near `(640, 588)`.
  - Upcoming white line and 90-deg turns appear unobstructed in the bottom under-feet ROI
    (`y in [500, 720]`), where pixel resolution is highest and tree canopies never occlude.
  - Ready-to-chop sand tiles (`原始沙土路`) enter from the bottom edge (`y ~ 680..720`), travel
    UPWARD on screen past the feet row (`y ~ 560..645`), and recede toward the horizon (`y < 520`).
  - Camera turn sign for backward-walk (`S` = screen-down):
      * Road turns screen-RIGHT (`branch_side == "right"`) -> rotate camera CCW (`dx < 0`, `-90 deg`)
      * Road turns screen-LEFT  (`branch_side == "left"`)  -> rotate camera CW  (`dx > 0`, `+90 deg`)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol

import cv2
import numpy as np

from .viewgen_ai import (
    ViewGenSegResult,
    get_chop_viewgen_segmenter,
)
from obsyc.agent.img_types import Frame

# Calibrated 1280x720 mid-low backward-walk geometry (`pitch_up_dy=800`, measured on 1080p gameplay):
LOWANGLE_CANON_W: int = 1280
LOWANGLE_CANON_H: int = 720
LOWANGLE_FEET_X: float = 640.0
LOWANGLE_FEET_Y: float = 560.0

# Under-feet white-line analysis bands (strictly below the character cutout `y >= 582` so outfit/facing
# differences never affect rail fitting; still gives 134 px of pure ground white-line to y=716):
RAIL_FIT_Y_MIN: int = 582
RAIL_FIT_Y_MAX: int = 716
RAIL_CENTER_HALF_W: int = 210  # Horizontal search half-width around x=640 for the straight leg
RAIL_BOTTOM_CONTINUE_Y: int = 678
RAIL_BOTTOM_MIN_PX: int = 140
RAIL_MIN_FIT_ROWS: int = 10
LINE_MIN_PX: int = 120  # Less white than this in the ROI is no line.
OWN_LINE_MAX_DX: int = 200  # The walked line comes this close to the feet; rows of trees are further apart.
OWN_LINE_BRIDGE_PX: int = 41  # Gaps up to this wide (a log or a flower on the line) do not cut it in two.

# 90-degree corner branch detection inside under-feet ROI (`y in [520, 720]`):
CORNER_ROI_Y_MIN: int = 520
CORNER_LEFT_X_MAX: int = 540
CORNER_RIGHT_X_MIN: int = 740
CORNER_MIN_SPAN_X: int = 180
CORNER_MIN_BRANCH_PX: int = 1100
CORNER_DOMINANCE_RATIO: float = 2.0

# Near-feet chop-tile detection band (`y in [450, 720]`):
# Measured on calibrated 1280x720 gameplay (`pitch_up_dy=800`): standing shoes sit at y~552..568,
# the side chop tile directly aligned with the tree trunk sits at cy~549 (`ready in [530, 574]`),
# the next unreached row sits at cy~618, and the previous passed row sits at cy~488.
CHOP_ROI_Y_MIN: int = 450
CHOP_READY_Y_MIN: float = 530.0
CHOP_READY_Y_MAX: float = 574.0
CHOP_APPROACH_Y_MAX: float = 665.0
CHOP_TARGET_Y: float = 550.0
CHOP_MIN_AREA_PX: int = 420
CHOP_MAX_AREA_PX: int = 26000
CHOP_MIN_LATERAL_DX: float = 75.0
CHOP_MAX_LATERAL_DX: float = 420.0
_CHOP_ROW_MERGE_DY_PX: float = 36.0
_CHOP_ROW_MERGE_DX_PX: float = 140.0

BranchSide = Literal["left", "right"]


class ViewGenSegmenterProtocol(Protocol):
    @property
    def ready(self) -> bool: ...

    def segment(self, bgr: Frame, *, low_angle_roi: bool = True) -> ViewGenSegResult | None: ...


@dataclass(frozen=True)
class LowAngleChopTile:
    center_xy: tuple[float, float]
    dx: float  # center_x - LOWANGLE_FEET_X (<0 left, >0 right)
    dy: float  # center_y - CHOP_TARGET_Y (>0 closer to bottom/upcoming, <0 passed behind)
    side: BranchSide
    area_px: int


@dataclass(frozen=True)
class LowAngleRouteView:
    rail_x: float | None
    rail_angle_deg: float  # >0 means bottom drifts screen-right (CCW camera fix needed)
    bottom_continues: bool
    branch_side: BranchSide | None
    branch_y: float | None
    branch_px: int
    dead_end_likely: bool
    tiles: tuple[LowAngleChopTile, ...]
    under_feet_line_px: int
    under_feet_soil_px: int
    line_y_bounds: tuple[int, int] | None
    line_x: float | None = None  # `x` of the nearest line, also where `rail_x` is not to be had: between two rows.
    line_ends: bool = False  # `dead_end_likely` without its least amount of line: right before the end hardly any shows.
    past_corner: bool = False  # The line shows on both sides: the feet are beside the leg that led to a corner.

    @property
    def has_line(self) -> bool:
        return self.rail_x is not None or self.branch_side is not None or self.under_feet_line_px >= LINE_MIN_PX

    @property
    def at_corner(self) -> bool:
        """The line goes on to the side only: the camera is turned from here."""
        return self.branch_side is not None and not self.bottom_continues

    @property
    def line_below_feet(self) -> bool:
        """Enough of the line lies below the feet to still show once the character stands on it."""
        return self.line_y_bounds is not None and self.line_y_bounds[1] >= RAIL_FIT_Y_MIN + RAIL_MIN_FIT_ROWS


def _normalize_720p(frame: Frame) -> Frame:
    if frame.shape[0] == LOWANGLE_CANON_H and frame.shape[1] == LOWANGLE_CANON_W:
        return frame
    return cv2.resize(frame, (LOWANGLE_CANON_W, LOWANGLE_CANON_H), interpolation=cv2.INTER_AREA)


def _own_line(wl_bin: Frame) -> Frame:
    """The white line without the parts that neither come near the feet nor join on to one that does.

    The ROI is wide enough to show the row next to this one. Its line would pass for a corner where this one ends, and
    make up for the real branch on the other side at a corner.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (OWN_LINE_BRIDGE_PX, 5))
    count, labels = cv2.connectedComponents(cv2.morphologyEx(wl_bin, cv2.MORPH_CLOSE, kernel))
    x = int(LOWANGLE_FEET_X)
    near = np.zeros(count, np.uint8)
    near[labels[:, x - OWN_LINE_MAX_DX : x + OWN_LINE_MAX_DX]] = 1
    return wl_bin * near[labels]


def _nearest_line_x(wl_bin: Frame) -> float | None:
    cols = np.flatnonzero(np.count_nonzero(wl_bin, axis=0) >= RAIL_MIN_FIT_ROWS)
    return float(cols[np.argmin(np.abs(cols - LOWANGLE_FEET_X))]) if cols.size else None


def _fit_straight_rail(wl_bin: Frame) -> tuple[float | None, float, bool]:
    """Fit the straight backward white line right below the player's feet (`y in [580, 716]`).

    Returns `(rail_x_at_feet, rail_angle_deg, bottom_continues)`.
    `rail_angle_deg > 0` indicates the line drifts toward `+x` (screen-right) as `y` increases downward.
    """
    h, w = wl_bin.shape[:2]
    x_lo = max(0, int(LOWANGLE_FEET_X) - RAIL_CENTER_HALF_W)
    x_hi = min(w, int(LOWANGLE_FEET_X) + RAIL_CENTER_HALF_W)

    row_ys: list[float] = []
    row_xs: list[float] = []
    for y in range(RAIL_FIT_Y_MIN, min(h, RAIL_FIT_Y_MAX)):
        xs = np.flatnonzero(wl_bin[y, x_lo:x_hi])
        if xs.size < 4:
            continue
        # Reject wide horizontal corner bars on a single row (`width > 120 px`)
        span = int(xs[-1] - xs[0]) + 1
        if span > 120:
            continue
        row_ys.append(float(y))
        row_xs.append(float(x_lo) + float(np.median(xs)))

    bottom_band = wl_bin[RAIL_BOTTOM_CONTINUE_Y:h, x_lo:x_hi]
    bottom_continues = int(np.count_nonzero(bottom_band)) >= RAIL_BOTTOM_MIN_PX

    if len(row_ys) < RAIL_MIN_FIT_ROWS:
        # Fallback: check if a small vertical stub exists right under feet
        stub = wl_bin[RAIL_FIT_Y_MIN:h, int(LOWANGLE_FEET_X) - 110 : int(LOWANGLE_FEET_X) + 110]
        if int(np.count_nonzero(stub)) >= 80:
            _, sxs = np.nonzero(stub)
            return (float(LOWANGLE_FEET_X - 110) + float(np.median(sxs)), 0.0, bottom_continues)
        return (None, 0.0, bottom_continues)

    ys_arr = np.asarray(row_ys, dtype=np.float64)
    xs_arr = np.asarray(row_xs, dtype=np.float64)
    # Robust 2-pass linear fit: x = slope * (y - LOWANGLE_FEET_Y) + x0
    dy = ys_arr - LOWANGLE_FEET_Y
    slope, intercept = np.polyfit(dy, xs_arr, 1)
    resid = np.abs(xs_arr - (slope * dy + intercept))
    inliers = resid <= 14.0
    if int(np.count_nonzero(inliers)) >= RAIL_MIN_FIT_ROWS:
        slope, intercept = np.polyfit(dy[inliers], xs_arr[inliers], 1)

    angle_deg = float(math.degrees(math.atan(slope)))
    return (float(intercept), angle_deg, bottom_continues)


def _detect_corner_branch(wl_bin: Frame) -> tuple[BranchSide | None, float | None, int, bool]:
    """Detect a clear left/right 90-deg corner branch inside the under-feet ROI (`y in [520, 720]`).

    The last value: the line shows on both sides, so the feet are past the corner, beside the leg that led there.
    """
    band = wl_bin[CORNER_ROI_Y_MIN:, :]
    ys, xs = np.nonzero(band)
    if xs.size < 120:
        return (None, None, 0, False)

    span_x = int(xs.max() - xs.min())
    if span_x < CORNER_MIN_SPAN_X:
        return (None, None, 0, False)

    left_mask = band[:, :CORNER_LEFT_X_MAX]
    right_mask = band[:, CORNER_RIGHT_X_MIN:]
    left_px = int(np.count_nonzero(left_mask))
    right_px = int(np.count_nonzero(right_mask))
    # How far the line runs to either side, in columns: past a corner (a drop led there) the leg just walked shows on
    # the other side. It runs up the screen: many pixels, but few columns.
    left_w, right_w = (int(np.count_nonzero(np.count_nonzero(m, axis=0) >= 3)) for m in (left_mask, right_mask))
    both = min(left_w, right_w) >= RAIL_MIN_FIT_ROWS and max(left_px, right_px) >= CORNER_MIN_BRANCH_PX

    if right_px >= CORNER_MIN_BRANCH_PX and right_w >= left_w * CORNER_DOMINANCE_RATIO:
        rys, _ = np.nonzero(right_mask)
        return ("right", float(CORNER_ROI_Y_MIN) + float(np.median(rys)), right_px, both)
    if left_px >= CORNER_MIN_BRANCH_PX and left_w >= right_w * CORNER_DOMINANCE_RATIO:
        lys, _ = np.nonzero(left_mask)
        return ("left", float(CORNER_ROI_Y_MIN) + float(np.median(lys)), left_px, both)
    return (None, None, 0, both)


def _merge_same_row_tile_fragments(tiles: list[LowAngleChopTile], ref_x: float) -> list[LowAngleChopTile]:
    """Merge fragments of the same sand tile split horizontally by fallen logs, bamboo, or flower edges."""
    if len(tiles) <= 1:
        return tiles
    clusters: list[list[LowAngleChopTile]] = []
    for tile in sorted(tiles, key=lambda t: (t.side, t.center_xy[1], t.center_xy[0])):
        merged = False
        for grp in clusters:
            if grp[0].side != tile.side:
                continue
            avg_y = sum(g.center_xy[1] * g.area_px for g in grp) / sum(g.area_px for g in grp)
            if (
                abs(tile.center_xy[1] - avg_y) <= _CHOP_ROW_MERGE_DY_PX
                and any(abs(tile.dx - g.dx) <= _CHOP_ROW_MERGE_DX_PX for g in grp)
            ):
                grp.append(tile)
                merged = True
                break
        if not merged:
            clusters.append([tile])

    out: list[LowAngleChopTile] = []
    for grp in clusters:
        if len(grp) == 1:
            out.append(grp[0])
            continue
        tot_area = sum(g.area_px for g in grp)
        cx = sum(g.center_xy[0] * g.area_px for g in grp) / float(tot_area)
        cy = sum(g.center_xy[1] * g.area_px for g in grp) / float(tot_area)
        out.append(
            LowAngleChopTile(
                center_xy=(cx, cy),
                dx=cx - ref_x,
                dy=cy - CHOP_TARGET_Y,
                side=grp[0].side,
                area_px=tot_area,
            )
        )
    return out


def _extract_chop_tiles(chop_bin: Frame, rail_x: float | None) -> tuple[LowAngleChopTile, ...]:
    """Extract near-feet chop tiles (`原始沙土路`) sorted by vertical closeness to `CHOP_TARGET_Y`."""
    ref_x = LOWANGLE_FEET_X if rail_x is None else float(rail_x)
    # Bridge narrow vertical occluders (bamboo stems, flower tufts, dropped logs) without merging rows.
    closed = cv2.morphologyEx(
        chop_bin,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5)),
    )
    num, _, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    tiles: list[LowAngleChopTile] = []
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if not (CHOP_MIN_AREA_PX <= area <= CHOP_MAX_AREA_PX):
            continue
        cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
        if cy < CHOP_ROI_Y_MIN:
            continue
        dx = cx - ref_x
        if not (CHOP_MIN_LATERAL_DX <= abs(dx) <= CHOP_MAX_LATERAL_DX):
            continue
        side: BranchSide = "left" if dx < 0.0 else "right"
        tiles.append(
            LowAngleChopTile(
                center_xy=(cx, cy),
                dx=dx,
                dy=cy - CHOP_TARGET_Y,
                side=side,
                area_px=area,
            )
        )
    tiles = _merge_same_row_tile_fragments(tiles, ref_x)
    tiles.sort(key=lambda t: (abs(t.dy), abs(t.dx)))
    return tuple(tiles)


def analyze_low_angle_masks(
    white_line_mask: Frame,
    soil_mask: Frame,
    chop_tile_mask: Frame,
) -> LowAngleRouteView:
    """Analyze normalized 1280x720 under-feet segmentation masks into structured navigation state."""
    wl_bin = _own_line((white_line_mask > 0).astype(np.uint8))
    so_bin = (soil_mask > 0).astype(np.uint8)
    ch_bin = (chop_tile_mask > 0).astype(np.uint8)

    wl_px = int(np.count_nonzero(wl_bin))
    so_px = int(np.count_nonzero(so_bin))
    ys, _ = np.nonzero(wl_bin)
    y_bounds = (int(ys.min()), int(ys.max())) if ys.size > 0 else None

    rail_x, rail_angle_deg, bottom_continues = _fit_straight_rail(wl_bin)
    branch_side, branch_y, branch_px, past_corner = _detect_corner_branch(wl_bin)
    tiles = _extract_chop_tiles(ch_bin, rail_x)

    # Dead-end heuristic: a clear road exists near feet, does NOT reach bottom edge,
    # has NO left/right corner branch, and soil below y=680 is nearly gone.
    bottom_soil_px = int(
        np.count_nonzero(so_bin[RAIL_BOTTOM_CONTINUE_Y:, int(LOWANGLE_FEET_X) - 140 : int(LOWANGLE_FEET_X) + 140])
    )
    line_ends = (
        not bottom_continues
        and branch_side is None
        and bottom_soil_px < 180
        and y_bounds is not None
        and y_bounds[1] < 692
    )
    dead_end_likely = wl_px >= 140 and line_ends

    return LowAngleRouteView(
        rail_x=rail_x,
        rail_angle_deg=rail_angle_deg,
        bottom_continues=bottom_continues,
        branch_side=branch_side,
        branch_y=branch_y,
        branch_px=branch_px,
        dead_end_likely=dead_end_likely,
        tiles=tiles,
        under_feet_line_px=wl_px,
        under_feet_soil_px=so_px,
        line_y_bounds=y_bounds,
        line_x=_nearest_line_x(wl_bin) if wl_px >= LINE_MIN_PX else None,
        line_ends=line_ends,
        past_corner=past_corner,
    )


def observe_low_angle_route(
    frame: Frame,
    *,
    segmenter: ViewGenSegmenterProtocol | None = None,
) -> LowAngleRouteView | None:
    """Run the 5-class view-generalized segmenter with under-feet ROI masking and parse route state."""
    seg = get_chop_viewgen_segmenter() if segmenter is None else segmenter
    if seg is None or not seg.ready:
        return None
    norm = _normalize_720p(frame)
    res = seg.segment(norm, low_angle_roi=True)
    if res is None:
        return None
    return analyze_low_angle_masks(res.white_line_mask, res.soil_mask, res.chop_tile_mask)


def backward_camera_turn_sign(branch_side: BranchSide) -> int:
    """Return horizontal camera rotation sign (`-1` CCW / `+1` CW) for a 90-deg turn while walking backwards.

    Walking backwards moves toward Screen-DOWN (`S`):
      - Screen-RIGHT branch (`"right"`) becomes new Screen-DOWN by rotating camera CCW (`-1`).
      - Screen-LEFT branch  (`"left"`)  becomes new Screen-DOWN by rotating camera CW  (`+1`).
    """
    return -1 if branch_side == "right" else 1
