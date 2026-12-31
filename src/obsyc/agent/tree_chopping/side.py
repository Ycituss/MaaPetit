"""Side-walk vision for the white-line tree route: the feet-row road, the sand tiles beside it, and how far the
ground moved between two frames.

With every tree on one side of the route the camera faces the trees and the character strafes along the line
(`A` / `D`). The camera follows the character at a fixed pitch, so the road always runs through the feet row and
the chopping spots (原始沙土路 tiles) sit one row above it. Everything here is read relative to the same frame:

* The character is masked with a fixed box (it never leaves the screen center), its colors are never used:
  outfits and hair differ from player to player.
* Trees are not recognized at all (too many kinds); the road and tiles look the same under any tree.
* No color windows tied to the game clock: the white line is white, so its color is the light of this very
  frame, and the soil and tiles are judged against it (weather, dusk, night and shadows tint them together).

Coordinates are those of the normalized 1280x720 capture, camera pitched fully top-down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from .vision import GRID_STEP_X, GRID_STEP_Y, build_chop_hud_mask

# --- Fixed screen geometry (measured on 124 stops of a daylight side-walk recording) ---------------------------
W, H = 1280, 720
OX, OY = 640, 450  # The feet.
CHAR_BOX = (545, 270, 735, 490)  # The character (~125x178, feet at y~470) plus hair swing and the axe.
ROAD_SEARCH = (345, 590)  # Rows searched for the road: one step onto a tile puts it ~80 px below the feet.
LINE_HALF = 3  # White line: its center row +-3 (the line is ~11 px tall).
FLANK_GAP = 6  # From the line center to where the soil starts.
FLANK_W = 14  # Soil rows taken on each side (each soil band is ~20 px).
ROAD_BIN = 8  # Columns are read in groups of 8.
TILE_DY = 67  # A tile's center sits ~67 px (60-72) from the road center; a tile shows ~85x54 px.
TILE_HALF_H = 22
TILE_W = (45, 135)  # Width of a whole tile (shadows and the slanted edge included).
TILE_PART_MIN = 22  # A piece cut by the character box or the screen edge shows at least this much.
PITCH_ROAD = 100.0  # One grid cell along the road row, in px.
PITCH_TILE = 93.5  # One cell along the tile row (further from the camera, so smaller).

_HUD: MaskBool | None = None


def hud_mask() -> MaskBool:
    """The chopping HUD (top bar, quest list, key hints, tool badge) as a boolean mask."""
    global _HUD
    if _HUD is None:
        _HUD = build_chop_hud_mask(H, W) > 0
    return _HUD


# --- The road under the feet -----------------------------------------------------------------------------------
# One column's profile across the road: a bright narrow band (the line) between two darker, more colored bands of
# similar color (the soil). Only relations inside the column are used: snow is as white as the line but has no two
# matching soil bands around it, and light that tints all three bands keeps the relations.
CONTRAST_MIN = 8.0  # The line is this much brighter than both soil bands (Lab L, 0-255).
CHROMA_GAIN_MIN = 8.0
FLANK_SAME_MAX = 10.0  # The two soil bands differ by at most this much in ab...
FLANK_L_DIFF_MAX = 30.0  # ...and this much in brightness.
FLANK_WARM_A = 2.0
FLANK_WARM_B = 8.0
FLANK_GREEN_MAX = -4.0  # Soil is not greener than the line by more than this (grass, crowns).
FLANK_REL_L_MAX = 0.75  # Soil is at most this bright relative to the line (shadows on snow are barely darker).
FLANK_DIFFER_MIN = 12.0  # Soil differs from the line's color (ab) by at least this...
FLANK_REL_DARK = 0.6  # ...or is much darker than it.
# One soil band in a long shadow (low sun): much darker, paler, slightly blue, still yellow.
SHADE_L_MAX = 70.0
SHADE_HUE_MAX = 35.0
SHADE_CHROMA = (0.3, 0.95)
SHADE_B_MIN = 8.0
SHADE_LINE_CHROMA = 0.8
CANDS_PER_COL = 3
FIT_TOL = 4.0  # Points this close to the fitted line belong to the road.
SLOPE_MAX = 0.25  # Up to ~14 deg: a skewed camera must still be read to be straightened.
FEET_RANGE = (-80, 95)  # Road center relative to the feet row.
MIN_INLIERS = 8
GAP_END_BINS = 4
BRIDGE_PX = 300  # A gap this short with the road going on in line after it is one road (prompt, crown, player).
BRIDGE_FREE_PX = 64  # Gaps up to this are bridged as they are (crossings, the character's shadow)...
BRIDGE_OCC_FRAC = 0.5  # ...longer ones only when mostly covered: an open gap between two roads stays a gap.
OCCLUDED_FRAC = 0.4  # A column group this textured (crown, character, prompt) or HUD is not seen.
TEX_OCC = 9.0
VERT_SEARCH = 220  # A vertical road at the end of the row is looked for this far up / down.
VERT_MIN_FRAC = 0.5
HIDDEN_TURN_EXTRA = 160  # Behind a covered end the corner may be under the cover: look that much further.
TEX_ROWS = (250, 690)  # Texture is only needed in these rows (road and tile rows).


@dataclass
class RoadEnd:
    x: float | None  # Where the road reaches on this side (screen x); None: no road seen on this side.
    reason: str  # edge (screen edge) / stop (clearly ends) / hidden (covered after it) / none
    turn: str | None = None  # A vertical road at the end: "up" / "down".
    turn_x: float | None = None


@dataclass
class SideRoad:
    y: float  # Road center at x = OX.
    k: float  # Slope dy/dx.
    pts: Frame  # The fitted points [(x, y)].
    left: RoadEnd
    right: RoadEnd
    feet_turn: list[str] = field(default_factory=list)  # A vertical road right at the feet: ["up"] / ["down"].
    feet_x: dict[str, float] = field(default_factory=dict)  # Its center x.

    @property
    def deg(self) -> float:
        return float(np.degrees(np.arctan(self.k)))

    @property
    def dy(self) -> float:
        """How far the road center is below the feet (negative: above)."""
        return self.y - OY

    def y_at(self, x):
        return self.y + self.k * (np.asarray(x, float) - OX)

    def end(self, side: str) -> RoadEnd:
        return self.left if side == "left" else self.right


def lab_of(img: Frame) -> Frame:
    """Lab as uint8 (fast medians); convert to float only where arithmetic needs it."""
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)


def texture_of(img: Frame) -> Frame:
    """Gray-level standard deviation in a 9x9 window, only over `TEX_ROWS` (zero elsewhere)."""
    y0, y1 = TEX_ROWS
    a, b = max(0, y0 - 4), min(img.shape[0], y1 + 4)
    g = cv2.cvtColor(img[a:b], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    var = cv2.blur(g * g, (9, 9)) - mu * mu
    t = cv2.sqrt(cv2.max(var, np.zeros_like(var)))
    out = np.zeros(img.shape[:2], np.float32)
    out[y0:y1] = t[y0 - a:y1 - a]
    return out


def median_axis(v: Frame, axis: int) -> Frame:
    """Median of a uint8 array along one axis (a sort, faster than `np.median`), as float32."""
    s = np.sort(v, axis=axis)
    n = v.shape[axis]
    m1 = np.take(s, (n - 1) // 2, axis=axis).astype(np.float32)
    if n % 2:
        return m1
    return (m1 + np.take(s, n // 2, axis=axis)) * 0.5


def profile_scores(prof: Frame) -> tuple[Frame, MaskBool]:
    """`prof`: (n, Y, 3) Lab profiles. Returns (score, valid), both (n, Y): each row taken as the line center."""
    n, Y, _ = prof.shape
    L = prof[..., 0]
    A = prof[..., 1] - 128.0
    B = prof[..., 2] - 128.0
    pad = FLANK_GAP + FLANK_W + 1

    def box_mean(v, a, b):
        cs = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(v, axis=1)], axis=1)
        c = np.arange(Y)
        lo = np.clip(c + a, 0, Y)
        hi = np.clip(c + b, 0, Y)
        cnt = np.maximum(hi - lo, 1)
        return (cs[:, hi] - cs[:, lo]) / cnt

    lineL = box_mean(L, -LINE_HALF, LINE_HALF + 1)
    lineA = box_mean(A, -LINE_HALF, LINE_HALF + 1)
    lineB = box_mean(B, -LINE_HALF, LINE_HALF + 1)
    uL = box_mean(L, -FLANK_GAP - FLANK_W, -FLANK_GAP)
    uA = box_mean(A, -FLANK_GAP - FLANK_W, -FLANK_GAP)
    uB = box_mean(B, -FLANK_GAP - FLANK_W, -FLANK_GAP)
    dL = box_mean(L, FLANK_GAP + 1, FLANK_GAP + 1 + FLANK_W)
    dA = box_mean(A, FLANK_GAP + 1, FLANK_GAP + 1 + FLANK_W)
    dB = box_mean(B, FLANK_GAP + 1, FLANK_GAP + 1 + FLANK_W)
    contrast = np.minimum(lineL - uL, lineL - dL)
    cl = np.hypot(lineA, lineB)
    same = np.hypot(uA - dA, uB - dB)
    # The soil judged against the line's white balance (day, bluish or purple night alike): clearly darker than the
    # line, not greener (grass, crowns), and of a clearly different color (shadows on snow).
    rel = np.maximum(uL, dL) / np.maximum(lineL, 1.0)
    not_green = np.minimum(uA, dA) - lineA > FLANK_GREEN_MAX
    differ = np.minimum(np.hypot(uA - lineA, uB - lineB), np.hypot(dA - lineA, dB - lineB))
    valid = (
        (contrast > CONTRAST_MIN)
        & (same < FLANK_SAME_MAX)
        & (np.abs(uL - dL) < FLANK_L_DIFF_MAX)
        & not_green
        & (rel < FLANK_REL_L_MAX)
        & ((differ > FLANK_DIFFER_MIN) | (rel < FLANK_REL_DARK))
    )
    # One soil band in a shadow.
    up_bright = uL >= dL
    bA, bB = np.where(up_bright, uA, dA), np.where(up_bright, uB, dB)
    sA, sB = np.where(up_bright, dA, uA), np.where(up_bright, dB, uB)
    cb, cs_ = np.hypot(bA, bB), np.hypot(sA, sB)
    dh = np.abs(np.degrees(np.arctan2(bB, bA) - np.arctan2(sB, sA)))
    dh = np.minimum(dh, 360 - dh)
    shade = (
        (contrast > CONTRAST_MIN)
        & (np.abs(uL - dL) < SHADE_L_MAX)
        & (bA > FLANK_WARM_A)
        & (bB > FLANK_WARM_B)
        & (sB > SHADE_B_MIN)
        & (dh < SHADE_HUE_MAX)
        & (cs_ > SHADE_CHROMA[0] * cb)
        & (cs_ < SHADE_CHROMA[1] * cb)
        & (cb - cl > CHROMA_GAIN_MIN)
        & (cl < SHADE_LINE_CHROMA * cs_)
    )
    valid |= shade
    valid[:, :pad] = False
    valid[:, Y - pad:] = False
    score = contrast + 0.6 * np.minimum(differ, 40.0) - 1.5 * same
    return score, valid


def _peaks(score: Frame, valid: MaskBool, k: int = CANDS_PER_COL, nms: int = 12) -> list[tuple[int, int, float]]:
    """The best few line centers of every column, `nms` rows apart: [(column, row, score)]."""
    out = []
    s = np.where(valid, score, -np.inf)
    n, Y = s.shape
    rows = np.arange(Y)
    for _ in range(k):
        j = np.argmax(s, axis=1)
        v = s[np.arange(n), j]
        for i in np.where(np.isfinite(v))[0]:
            out.append((int(i), int(j[i]), float(v[i])))
        s[np.abs(rows[None, :] - j[:, None]) <= nms] = -np.inf
    return out


def _bins() -> Frame:
    return np.array([x0 for x0 in range(0, W - ROAD_BIN + 1, ROAD_BIN)
                     if not (x0 + ROAD_BIN > CHAR_BOX[0] and x0 < CHAR_BOX[2])])


_BINS = _bins()


def _fit(pts: Frame) -> tuple[float, float, Frame] | None:
    """Robust line `y = y0 + k (x - OX)`: the one with most inliers, the one nearest the feet on a tie."""
    if len(pts) < MIN_INLIERS:
        return None
    rng = np.random.default_rng(1)
    x, y = pts[:, 0], pts[:, 1]
    i = rng.integers(0, len(pts), 400)
    j = rng.integers(0, len(pts), 400)
    dxp = x[j] - x[i]
    ok = np.abs(dxp) >= 40
    i, j, dxp = i[ok], j[ok], dxp[ok]
    if not len(i):
        return None
    k = (y[j] - y[i]) / dxp
    y0 = y[i] + k * (OX - x[i])
    ok = (np.abs(k) <= SLOPE_MAX) & (y0 - OY >= FEET_RANGE[0]) & (y0 - OY <= FEET_RANGE[1])
    k, y0 = k[ok], y0[ok]
    if not len(k):
        return None
    res = np.abs(y[None, :] - (y0[:, None] + k[:, None] * (x[None, :] - OX)))
    cnt = (res < FIT_TOL).sum(axis=1)
    b = int(np.argmax(cnt - 1e-3 * np.abs(y0 - OY)))
    if cnt[b] < MIN_INLIERS:
        return None
    q = pts[res[b] < FIT_TOL]
    A = np.c_[q[:, 0] - OX, np.ones(len(q))]
    kk, yy = np.linalg.lstsq(A, q[:, 1], rcond=None)[0]
    # One point per column (the closest to the line), then least squares again.
    r = np.abs(q[:, 1] - (yy + kk * (q[:, 0] - OX)))
    order = np.lexsort((r, q[:, 0]))
    q, xs_sorted = q[order], q[order, 0]
    q = q[np.r_[True, xs_sorted[1:] != xs_sorted[:-1]]]
    A = np.c_[q[:, 0] - OX, np.ones(len(q))]
    kk, yy = np.linalg.lstsq(A, q[:, 1], rcond=None)[0]
    return float(yy), float(kk), q


def _occluded(tex: Frame, hudm: MaskBool, x0: int, x1: int, yc: float) -> bool:
    y0, y1 = int(max(0, yc - 30)), int(min(H, yc + 30))
    if y1 <= y0:
        return True
    return float(((tex[y0:y1, x0:x1] >= TEX_OCC) | hudm[y0:y1, x0:x1]).mean()) >= OCCLUDED_FRAC


def vertical_road(lab: Frame, x_lo: float, x_hi: float, y_from: float, y_to: float,
                  step: int = 6) -> tuple[float, float | None]:
    """A vertical road (the same profile read across) within [x_lo, x_hi) from `y_from` to `y_to`.

    Returns (share of rows where it is found, its median center x).
    """
    x_lo, x_hi = int(max(0, x_lo)), int(min(W, x_hi))
    if x_hi - x_lo < 2 * (FLANK_GAP + FLANK_W) + 4:
        return 0.0, None
    sgn = 1 if y_to > y_from else -1
    ys = [y for y in range(int(y_from), int(y_to), sgn * step) if 0 <= y < H - step]
    if not ys:
        return 0.0, None
    hudm = hud_mask()
    cx0, cy0, cx1, cy1 = CHAR_BOX
    keep = [y for y in ys if hudm[y:y + step, x_lo:x_hi].mean() <= 0.3
            and not (cy0 <= y <= cy1 and x_lo < cx1 and x_hi > cx0)]
    if not keep:
        return 0.0, None
    idx = np.asarray(keep)[:, None] + np.arange(step)[None, :]
    prof = median_axis(lab[idx, x_lo:x_hi], 1)
    score, valid = profile_scores(prof)
    hits = [x_lo + int(np.argmax(np.where(valid[i], score[i], -np.inf))) for i in range(len(prof)) if valid[i].any()]
    if not hits:
        return 0.0, None
    med = float(np.median(hits))
    return sum(1 for h in hits if abs(h - med) <= 10) / len(prof), med


def _scan_side(side: str, y0: float, k: float, road_cols: set[int], tex: Frame, hudm: MaskBool) -> RoadEnd:
    """From the character box outward on `side`: how far the road goes on, and what lies after its end."""
    xs = [x for x in _BINS if (x + ROAD_BIN <= CHAR_BOX[0] if side == "left" else x >= CHAR_BOX[2])]
    xs = sorted(xs, reverse=(side == "left"))
    road_x = [x for x in xs if x in road_cols]
    if not road_x:
        occ = any(_occluded(tex, hudm, x, x + ROAD_BIN, y0 + k * (x + ROAD_BIN / 2 - OX)) for x in xs[:6])
        return RoadEnd(None, "hidden" if occ else "none")
    near = CHAR_BOX[0] if side == "left" else CHAR_BOX[2]
    last = None
    for x in road_x:
        xc = x + ROAD_BIN / 2
        ref = near if last is None else last
        gap = abs(xc - ref)
        if gap > BRIDGE_PX:
            break
        if gap > BRIDGE_FREE_PX:
            mid = [b for b in xs if min(ref, xc) < b + ROAD_BIN / 2 < max(ref, xc)]
            occ = sum(_occluded(tex, hudm, b, b + ROAD_BIN, y0 + k * (b + ROAD_BIN / 2 - OX)) for b in mid)
            if occ < BRIDGE_OCC_FRAC * len(mid):
                break
        last = xc
    if last is None:
        return RoadEnd(None, "none")
    if (last < 40) if side == "left" else (last > W - 40):
        return RoadEnd(last, "edge")
    after = [x for x in xs if (x + ROAD_BIN / 2 < last if side == "left" else x + ROAD_BIN / 2 > last)][:GAP_END_BINS + 2]
    occ = sum(_occluded(tex, hudm, x, x + ROAD_BIN, y0 + k * (x + ROAD_BIN / 2 - OX)) for x in after)
    # A 9x9 texture halo on the bare soil-to-grass border at the end of a road tile spans ~9 px and
    # straddles two 8-px bins whenever it falls near a bin boundary; require at least 3 occluded bins
    # (half the 6-bin window, matching `BRIDGE_OCC_FRAC`) to treat the road end as genuinely covered.
    return RoadEnd(last, "hidden" if occ >= 3 else "stop")


def find_road(img: Frame, lab: Frame | None = None, tex: Frame | None = None) -> SideRoad | None:
    lab = lab_of(img) if lab is None else lab
    tex = texture_of(img) if tex is None else tex
    hudm = hud_mask()
    y0s, y1s = ROAD_SEARCH
    band = lab[y0s:y1s]
    Y = band.shape[0]
    allc = median_axis(band.reshape(Y, W // ROAD_BIN, ROAD_BIN, 3), 2)
    sel = _BINS // ROAD_BIN
    cols = np.ascontiguousarray(allc[:, sel].transpose(1, 0, 2))
    hb = (hudm[y0s:y1s].reshape(Y, W // ROAD_BIN, ROAD_BIN).mean(axis=2) > 0.5)[:, sel].T
    score, valid = profile_scores(cols)
    valid &= ~hb
    cands = _peaks(score, valid)
    if not cands:
        return None
    got = _fit(np.array([(_BINS[i] + ROAD_BIN / 2, y0s + j) for i, j, _s in cands], float))
    if got is None:
        return None
    y0, k, q = got
    road_cols = {int(x - ROAD_BIN / 2) for x in q[:, 0]}
    left = _scan_side("left", y0, k, road_cols, tex, hudm)
    right = _scan_side("right", y0, k, road_cols, tex, hudm)
    road = SideRoad(y0, k, q, left, right)
    # A vertical road where the row ends: a corner.
    for e, side in ((left, "left"), (right, "right")):
        if e.x is None or e.reason not in ("stop", "hidden"):
            continue
        ye = y0 + k * (e.x - OX)
        lo, hi = e.x - 60, e.x + 60
        if e.reason == "hidden":
            lo, hi = (lo, hi + HIDDEN_TURN_EXTRA) if side == "right" else (lo - HIDDEN_TURN_EXTRA, hi)
        best = None
        for turn, (a, b) in (("up", (ye - 35, ye - VERT_SEARCH)), ("down", (ye + 35, ye + VERT_SEARCH))):
            frac, xm = vertical_road(lab, lo, hi, a, b)
            if frac >= VERT_MIN_FRAC and (best is None or frac > best[0]):
                best = (frac, turn, xm)
        if best is not None:
            e.turn, e.turn_x = best[1], best[2]
    # A vertical road right at the feet (standing on a corner, or the road just come along after a turn).
    for turn, (a, b) in (("up", (CHAR_BOX[1] - 4, CHAR_BOX[1] - 164)), ("down", (CHAR_BOX[3] + 4, CHAR_BOX[3] + 164))):
        frac, xm = vertical_road(lab, OX - 110, OX + 110, a, b)
        if frac >= VERT_MIN_FRAC and xm is not None:
            road.feet_turn.append(turn)
            road.feet_x[turn] = xm
    return road


def skew_from_side_slope(slope: float) -> float:
    """Camera yaw (deg) for a feet-row line `y = a + slope * (x - OX)`, the forward route's convention."""
    foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)
    ang4 = 4.0 * math.atan2(slope / foreshorten, 1.0)
    return float(math.degrees(0.25 * math.atan2(math.sin(ang4), math.cos(ang4))))


# --- Sand tiles beside the road ----------------------------------------------------------------------------------
# A tile is read against the line's white balance: darker than the line (lit tiles almost as bright), not greener
# (grass, crowns), clearly yellower (snow and its shadows), and smooth. Tiles and soil look alike (in shade nearly
# the same), so tiles are only looked for in the row beside the road and must form a run about one tile wide.
TEX_MAX = 9.0
COL_FRAC = 0.35  # A column is tile when this share of its rows is.
GAP_MERGE = 8
ROAD_MARGIN = 60  # Tiles count up to this far past where the road reaches.
PART_BESIDE_CHAR_MIN = 34  # A piece cut by the character box shows at least this much (else hair or the axe).
WB_L = (0.50, 1.10)  # Brightness relative to the line.
WB_A_MIN = -6.0  # Lab a not below the line's by more than this (grass ~-15, crowns ~-9, tiles in teal night light ~-5).
WB_B_MIN = 12.0  # Lab b above the line's by at least this.


@dataclass
class SideTile:
    x: float
    y: float
    w: int  # Width seen.
    kind: str  # full: a whole tile; part: cut by the character box or the screen edge (center extrapolated).
    side: int  # +1: above the road (away from the camera, the tree side); -1: below.
    frac: float = 0.0


def line_color(lab: Frame, road: SideRoad) -> Frame | None:
    """Lab of the white line: the color of this frame's light."""
    xs = road.pts[:, 0].astype(int)
    ys = np.rint(road.y_at(road.pts[:, 0])).astype(int)
    ok = (ys >= 1) & (ys < lab.shape[0] - 1)
    if ok.sum() < 6:
        return None
    # The points are bin centers: sample around them, not into the next bin (which may touch the character box).
    v = np.concatenate([lab[ys[ok] + d, np.clip(xs[ok] + k, 0, W - 1)] for d in (-1, 0, 1) for k in (-2, 0, 2)])
    return np.median(v.astype(np.float32), axis=0)


def sand_mask(lab: Frame, tex: Frame, line: Frame) -> MaskBool:
    L0, a0, b0 = (float(v) for v in line)
    lo = tuple(max(0, v) for v in (int(np.ceil(WB_L[0] * L0)), int(np.ceil(a0 + WB_A_MIN)), int(np.ceil(b0 + WB_B_MIN))))
    hi = (int(min(255, np.floor(WB_L[1] * L0))), 255, 255)
    return (cv2.inRange(lab, np.array(lo, np.uint8), np.array(hi, np.uint8)) > 0) & (tex < TEX_MAX)


def _column_signal(sand: MaskBool, road: SideRoad, side: int) -> tuple[Frame, Frame]:
    """Share of tile pixels per column in the row on `side`; NaN where the row is not seen (HUD, character)."""
    hudm = hud_mask()
    half = TILE_HALF_H
    xs = np.arange(W)
    yc = road.y_at(xs) - side * TILE_DY
    ys = np.rint(yc)[None, :].astype(int) + np.arange(-half, half)[:, None]
    inside = (ys >= 0) & (ys < sand.shape[0])
    ysc = np.clip(ys, 0, sand.shape[0] - 1)
    xx = np.broadcast_to(xs[None, :], ys.shape)
    sv = sand[ysc, xx] & inside
    hv = hudm[ysc, xx] | ~inside
    cx0, cy0, cx1, cy1 = CHAR_BOX
    in_char = (xx >= cx0) & (xx < cx1) & (ysc >= cy0) & (ysc < cy1)
    seen = ~hv & ~in_char
    n = seen.sum(axis=0)
    sig = np.where(n >= max(4, half // 2), (sv & seen).sum(axis=0) / np.maximum(n, 1), np.nan).astype(np.float32)
    sig[in_char.sum(axis=0) > half] = np.nan
    return sig, yc


def find_tiles(road: SideRoad, lab: Frame, tex: Frame, sides: tuple[int, ...] = (1, -1)) -> list[SideTile]:
    line = line_color(lab, road)
    if line is None:
        return []
    sand = sand_mask(lab, tex, line)
    lo = 0 if road.left.reason == "edge" else (road.left.x if road.left.x is not None else CHAR_BOX[0]) - ROAD_MARGIN
    hi = W if road.right.reason == "edge" else (road.right.x if road.right.x is not None else CHAR_BOX[2]) + ROAD_MARGIN
    out: list[SideTile] = []
    nominal = float(np.mean(TILE_W))
    for side in sides:
        sig, yc = _column_signal(sand, road, side)
        on = np.nan_to_num(sig, nan=0.0) >= COL_FRAC
        runs: list[tuple[int, int]] = []
        x = 0
        while x < W:
            if not on[x]:
                x += 1
                continue
            a = x
            while x < W and on[x]:
                x += 1
            if runs and a - runs[-1][1] <= GAP_MERGE:
                runs[-1] = (runs[-1][0], x)
            else:
                runs.append((a, x))
        for a, b in runs:
            w = b - a
            xc = (a + b) / 2.0
            if xc < lo or xc > hi:
                continue
            nan_left = a > 0 and np.isnan(sig[a - 1])
            nan_right = b < W and np.isnan(sig[min(W - 1, b)])
            at_edge = a <= 1 or b >= W - 1
            if TILE_W[0] <= w <= TILE_W[1] and not (nan_left or nan_right) and not at_edge:
                kind = "full"
            elif TILE_PART_MIN <= w < TILE_W[1] and (nan_left or nan_right or at_edge):
                beside_char = (nan_left and abs(a - CHAR_BOX[2]) <= 3) or (nan_right and abs(b - CHAR_BOX[0]) <= 3)
                if beside_char and w < PART_BESIDE_CHAR_MIN:
                    continue
                kind = "part"
                if w < TILE_W[0]:  # The rest is covered: move the center toward the cover.
                    if nan_right or b >= W - 1:
                        xc = a + nominal / 2
                    elif nan_left or a <= 1:
                        xc = b - nominal / 2
            else:
                continue
            out.append(SideTile(float(xc), float(yc[int(min(W - 1, max(0, xc)))]), int(w), kind, side,
                                float(np.nanmean(sig[a:b]))))
    return out


@dataclass
class SideSight:
    road: SideRoad | None
    tiles: list[SideTile] = field(default_factory=list)
    ms: float = 0.0

    def tiles_on(self, side: int = 1) -> list[SideTile]:
        return sorted((t for t in self.tiles if t.side == side), key=lambda t: t.x)


def forward_road(img: Frame) -> bool:
    """The forward view (the camera looks along the road): a road runs up the screen from above the character.

    Read like the vertical road at a corner (its own soil-line-soil profile), so it needs no daylight hours.
    """
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    frac, xm = vertical_road(lab_of(img), OX - 110, OX + 110, CHAR_BOX[1] - 4, CHAR_BOX[1] - 204)
    return frac >= VERT_MIN_FRAC and xm is not None


def see(img: Frame) -> SideSight:
    """Read one normalized 1280x720 frame."""
    t0 = time.perf_counter()
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    lab = lab_of(img)
    tex = texture_of(img)
    road = find_road(img, lab=lab, tex=tex)
    tiles = find_tiles(road, lab, tex) if road is not None else []
    return SideSight(road, tiles, (time.perf_counter() - t0) * 1000.0)


# --- How far the ground moved between two frames -----------------------------------------------------------------
# The camera follows the character: the ground moves by what the character walked. Phase correlation runs on a few
# bands (left and right of the character separately) and the trusted results are combined; rows further from the
# camera look smaller, so each band is scaled to the road row (one cell = 100 px). Screen-fixed prompts (pickup hint,
# item toasts) would pull a band toward zero while walking, so their columns are left out.
VO_BANDS = ((320, 440), (500, 620), (400, 500))
VO_MIN_RESPONSE = 0.08
VO_MIN_SPAN = 180
UI_EDGE = 20.0
UI_MOVED_BLOCKS = 6
UI_WALKING_FRAC = 0.2
UI_SAME = 4.0
UI_WIN = 31
UI_MIN_EDGES = 25
UI_STATIC_FRAC = 0.7
UI_COL_FRAC = 0.08
_PITCH_SLOPE = (PITCH_ROAD - PITCH_TILE) / TILE_DY


def pitch_at(y: float) -> float:
    """One grid cell in px at screen row `y`."""
    return PITCH_ROAD + (y - OY) * _PITCH_SLOPE


def _ui_mask(ga: Frame, gb: Frame) -> MaskBool | None:
    """While walking: textured pixels that did not change at all are screen-fixed prompts. None when not walking."""
    # Vertical edges only: horizontal stripes (the line, tile edges) do not change while strafing anyway.
    edge = np.abs(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)) > UI_EDGE * 4
    x0, y0, x1, y1 = CHAR_BOX
    edge[y0:y1, x0:x1] = False
    if int(edge.sum()) < 500:
        return None
    diff = cv2.absdiff(ga, gb)
    e = edge.astype(np.float32)
    same = (edge & (diff < UI_SAME)).astype(np.float32)
    hh, ww = (ga.shape[0] // 32) * 32, (ga.shape[1] // 32) * 32
    ne_b = e[:hh, :ww].reshape(hh // 32, 32, ww // 32, 32).sum(axis=(1, 3))
    ns_b = same[:hh, :ww].reshape(hh // 32, 32, ww // 32, 32).sum(axis=(1, 3))
    textured = ne_b >= UI_MIN_EDGES
    moved = textured & (ns_b < 0.3 * ne_b)
    if moved.sum() < UI_MOVED_BLOCKS or moved.sum() < UI_WALKING_FRAC * max(1, textured.sum()):
        return None
    k = (UI_WIN, UI_WIN)
    ne = cv2.boxFilter(e, -1, k, normalize=False)
    ns = cv2.boxFilter(same, -1, k, normalize=False)
    ui = ((ne >= UI_MIN_EDGES) & (ns >= UI_STATIC_FRAC * ne)).astype(np.uint8)
    return cv2.dilate(ui, np.ones((9, 9), np.uint8)) > 0


def _clean_span(bad_cols: MaskBool) -> tuple[int, int]:
    best, a = (0, 0), None
    for i, b in enumerate(list(bad_cols) + [True]):
        if not b and a is None:
            a = i
        elif b and a is not None:
            if i - a > best[1] - best[0]:
                best = (a, i)
            a = None
    return best


def _estimates(ga: Frame, gb: Frame, bands, ui: MaskBool | None) -> list[tuple[float, float, float]]:
    hudm = hud_mask()
    out = []
    for y0, y1 in bands:
        for x0, x1 in ((0, CHAR_BOX[0]), (CHAR_BOX[2], W)):
            bad = hudm[y0:y1, x0:x1].mean(axis=0) >= 0.01
            if ui is not None:
                bad |= ui[y0:y1, x0:x1].mean(axis=0) >= UI_COL_FRAC
            if bad.any():
                a, b = _clean_span(bad)
                if b - a < VO_MIN_SPAN:
                    continue
                x0, x1 = x0 + a, x0 + b
            pa, pb = ga[y0:y1, x0:x1], gb[y0:y1, x0:x1]
            if pa.shape[1] < VO_MIN_SPAN:
                continue
            win = cv2.createHanningWindow((pa.shape[1], pa.shape[0]), cv2.CV_32F)
            (dx, dy), r = cv2.phaseCorrelate(pa, pb, win)
            k = PITCH_ROAD / pitch_at((y0 + y1) / 2)
            out.append((dx * k, dy * k, r))
    return out


def ground_shift(prev: Frame, cur: Frame) -> tuple[float, float, float]:
    """(dx, dy, confidence): how far the ground moved from `prev` to `cur`, at the road row's scale.

    Walking right moves the ground left (negative dx). The band below the road (near crowns, off the ground) is only
    used when the tile and road rows give nothing.
    """
    ga = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ui = _ui_mask(ga, gb)
    est = [e for e in _estimates(ga, gb, (VO_BANDS[0], VO_BANDS[2]), ui) if e[2] >= VO_MIN_RESPONSE]
    if not est:
        est = [e for e in _estimates(ga, gb, (VO_BANDS[1],), ui) if e[2] >= VO_MIN_RESPONSE]
    if not est:
        return 0.0, 0.0, 0.0
    e = np.array(est)
    order = np.argsort(e[:, 0])
    c = np.cumsum(e[order, 2])
    dx = float(e[order[int(np.searchsorted(c, c[-1] / 2))], 0])
    near = np.abs(e[:, 0] - dx) <= 3.0
    return dx, float(np.median(e[near, 1])), float(e[near, 2].max())


TILE_SHIFT_MAX = 130.0  # Tiles move at most this much between two frames (10 frames / s while walking).
TILE_SHIFT_TOL = 16.0
TILE_EDGE_PAD = 50  # Tiles this close to the screen edge or the character box may be cut: not used.


def tile_shift(prev_tiles: list[tuple[float, float]], cur_tiles: list[tuple[float, float]],
               direction: int = 0) -> float | None:
    """Ground shift from the whole tiles beside the road (road-row scale), or None when they do not match.

    `direction`: where the character walks (+1 right, -1 left, 0 unknown); the ground moves the other way. Tiles are
    evenly spaced, so a match one cell off is ruled out by the direction and the largest plausible shift.
    """
    def usable(x: float) -> bool:
        return TILE_EDGE_PAD < x < W - TILE_EDGE_PAD and not (CHAR_BOX[0] - TILE_EDGE_PAD < x < CHAR_BOX[2] + TILE_EDGE_PAD)

    a = [(x, y) for x, y in prev_tiles if usable(x)]
    b = list(cur_tiles)
    need = 1 if direction else 2
    if len(a) < need or not b:
        return None
    cands = {round(xb - xa, 1) for xa, _ in a for xb, _ in b
             if abs(xb - xa) <= TILE_SHIFT_MAX and not (direction and (xb - xa) * direction > 8.0)}
    best = None
    for d in sorted(cands):
        res = []
        for xa, ya in a:
            xs = xa + d
            if not usable(xs):
                continue
            r = min(abs(xb - xs) for xb, _ in b)
            if r <= TILE_SHIFT_TOL:
                res.append((r, ya))
        if len(res) < need:
            continue
        key = (len(res), -sum(r for r, _ in res))
        if best is None or key > best[0]:
            best = (key, d)
    if best is None:
        return None
    d = best[1]
    ds = []
    for xa, ya in a:
        xs = xa + d
        if not usable(xs):
            continue
        xb = min((x for x, _ in b), key=lambda x: abs(x - xs))
        if abs(xb - xs) <= TILE_SHIFT_TOL:
            ds.append((xb - xa) * PITCH_ROAD / pitch_at(ya))
    return float(np.mean(ds)) if len(ds) >= need else None


# --- One leg of the route: position, tiles, corners ----------------------------------------------------------------
# Position `u` along the leg in road-row px (one cell = 100 px), screen right positive, 0 where the leg starts.
# The character's position `s` adds up the ground shifts and is corrected on the tiles seen again: each tile keeps
# the position it was first seen at. Corners and the end need two sightings at about the same place and are dropped
# once the road is seen running well past them.
TILE_MATCH_PX = 60.0
TILE_NEW_GAP_PX = 110.0
FIX_AGREE_PX = 20.0
SHIFT_MAX_PX = 95.0  # Whole-row alignment moves the position at most this much (under half a tile spacing).
FIX_ONE_MAX_PX = 40.0
TILE_N_MAX = 8
END_MATCH_PX = 60.0
CONFIRM = 2
PASS_MARGIN_PX = 80.0
PASS_BEHIND_PX = 40.0  # A corner at the feet or just walked past still counts the road seen running on past it.
BLIND_FIRST_PX = 90.0  # A tile first seen this far behind was under the character before (start, after a turn).
BLIND_BACK_PX = 420.0  # Such a tile is walked back to from this far.
NEAR_ONCE_PX = 160.0  # A tile seen once still counts this close ahead (a piece beside the box is hidden next).
CORNER_NO_TILE_PX = 70.0  # No chopping this close to a corner (that "tile" belongs to the next leg).
START_IGNORE_PX = 100.0  # The vertical road at a leg's start is the one just come along.
BEHIND_FAR_PX = 450.0
BEHIND_OK_PX = 100.0
FEET_ABSORB_PX = 260.0
NEAR_OBS_PX = 120.0
FEET_END_PX = 120.0
END_TILE_PX = 60.0  # A spot this far past where the line ends is still beside the last road cell.


@dataclass
class TileRec:
    u: float
    n: int = 1
    chopped: bool = False
    first_step: int = 0
    last_step: int = 0
    kinds: str = ""  # f / p per kind seen; "i": inferred, never seen.
    first_fwd: float = 0.0

    def brief(self, s: float) -> str:
        return f"{self.u - s:+.0f}{'✓' if self.chopped else ''}{'' if self.n >= 2 else '?'}"


@dataclass
class EndRec:
    """Where the road ahead ends: `kind` up / down (a corner) or stop (the route's end).

    Placed by the nearest sightings: seen from afar, a crown often hides part of the vertical road.
    """

    u: float
    kind: str
    seen: int = 1
    passes: int = 0
    obs: list[tuple[float, float, int]] = field(default_factory=list)  # (u, distance when seen, step)
    last_step: int = 0
    looks: int = 0  # Frames spent standing on it to see it again (while seen only once), or stepping about next to it.

    @property
    def overruled(self) -> bool:
        """The road was seen running on past it at least as often as it was seen: misread."""
        return self.passes >= max(2, self.seen)

    @property
    def ok(self) -> bool:
        """Confirmed: seen twice and not overruled."""
        return self.seen >= CONFIRM and not self.overruled

    @property
    def unsure(self) -> bool:
        """Seen once and not overruled: worth walking to for a second look."""
        return self.seen < CONFIRM and not self.overruled

    def brief(self, s: float) -> str:
        zh = {"up": "上拐", "down": "下拐", "stop": "尽头"}[self.kind]
        return f"{zh}{self.u - s:+.0f}(见{self.seen}{f'越{self.passes}' if self.passes else ''})"


class LegTrack:
    def __init__(self, ahead: int) -> None:
        self.ahead = ahead  # Forward is screen right (+1) or left (-1).
        self.s = 0.0
        self.tiles: list[TileRec] = []
        self.ends: list[EndRec] = []
        self.vetoed: list[float] = []
        self.walked = 0.0

    def moved(self, du: float) -> None:
        self.s += du
        self.walked += abs(du)

    def fwd(self, u: float) -> float:
        """How far `u` is ahead of the character."""
        return (u - self.s) * self.ahead

    def observe(self, sight: SideSight, step: int) -> dict[str, Any]:
        info: dict[str, Any] = {}
        road = sight.road
        if road is None:
            return info
        # 1. Tiles: correct the position on the tiles matched, then update and add.
        seen = [(self.s + (t.x - OX) * PITCH_ROAD / pitch_at(t.y), t) for t in sight.tiles_on(1)]
        fix = self._align(seen)
        if fix:
            self.s += fix
            info["fix"] = round(fix, 1)
        for u, t in seen:
            u += fix
            rec = self._nearest_tile(u)
            if rec is not None and abs(rec.u - u) <= TILE_MATCH_PX:
                n = min(rec.n, TILE_N_MAX - 1)
                rec.u = (rec.u * n + u) / (n + 1)
                rec.n += 1
                rec.last_step = step
                if t.kind[0] not in rec.kinds:
                    rec.kinds += t.kind[0]
            elif rec is None or abs(rec.u - u) > TILE_NEW_GAP_PX:
                # Tiles behind on the very first frame lie before the start; they were not hidden.
                first = self.fwd(u) if step > 0 else max(0.0, self.fwd(u))
                self.tiles.append(TileRec(u, 1, first_step=step, last_step=step, kinds=t.kind[0], first_fwd=first))
        self.tiles.sort(key=lambda r: r.u)
        # 2. Where the road ahead goes.
        e = road.end("right" if self.ahead > 0 else "left")
        if e.x is not None:
            u_end = self.s + (e.x - OX)
            if e.reason in ("edge", "hidden"):
                self._passes(u_end)
            if e.turn is not None:
                self._end_seen(self.s + ((e.turn_x if e.turn_x is not None else e.x) - OX), e.turn, step)
            elif e.reason == "stop":
                self._end_seen(u_end, "stop", step)
            info["end"] = (e.reason, e.turn, round(self.fwd(u_end)))
        # 3. Standing on a corner: the road ahead ends beside the character, a vertical road at the feet.
        near_edge = (CHAR_BOX[2] - OX) if self.ahead > 0 else (OX - CHAR_BOX[0])
        if road.feet_turn and len(road.feet_turn) == 1 and (
            e.x is None or e.reason in ("stop", "hidden", "none") and abs(e.x - OX) <= near_edge + FEET_END_PX
        ):
            kind = road.feet_turn[0]
            fx = road.feet_x.get(kind)
            u_feet = self.s + ((fx - OX) if fx is not None else 0.0)
            self._end_seen(u_feet, kind, step)
            info["feet"] = kind
            # The corner at the feet is the reliable one: a same-kind record a little further on, only ever seen
            # from afar, is that very corner measured short.
            for r in list(self.ends):
                if r.kind == kind and 0 < self.fwd(r.u) - self.fwd(u_feet) <= FEET_ABSORB_PX \
                        and min(o[1] for o in r.obs) > NEAR_OBS_PX and abs(r.u - u_feet) > END_MATCH_PX:
                    self.ends.remove(r)
                    info["absorb"] = round(r.u - self.s)
        return info

    def _align(self, seen: list[tuple[float, SideTile]]) -> float:
        """Shift of the position that lines this frame's tiles up with the recorded ones (whole row at once)."""
        recs = [r for r in self.tiles if not (r.kinds == "i" and r.n <= 2)]
        if not seen or not recs:
            return 0.0
        cands = sorted({round(r.u - u, 1) for u, _ in seen for r in recs if abs(r.u - u) <= SHIFT_MAX_PX})
        best = None
        for d in cands:
            res = []
            for u, _ in seen:
                r = min(recs, key=lambda q: abs(q.u - (u + d)))
                if abs(r.u - (u + d)) <= FIX_AGREE_PX:
                    res.append((r.u - u, r.n))
            if not res:
                continue
            key = (len(res), sum(n for _, n in res), -abs(d))
            if best is None or key > best[0]:
                best = (key, res)
        if best is None:
            return 0.0
        res = best[1]
        if len(res) >= 2:
            return float(np.mean([r for r, _ in res]))
        r, n = res[0]
        return 0.5 * r if n >= 2 and abs(r) <= FIX_ONE_MAX_PX else 0.0

    def _nearest_tile(self, u: float) -> TileRec | None:
        return min(self.tiles, key=lambda r: abs(r.u - u)) if self.tiles else None

    def _end_seen(self, u: float, kind: str, step: int = 0) -> None:
        if any(abs(u - v) <= END_MATCH_PX for v in self.vetoed) or abs(u) < START_IGNORE_PX:
            return
        dist = abs(u - self.s)
        for r in self.ends:
            if r.kind == kind and abs(r.u - u) <= END_MATCH_PX + 0.25 * dist:
                r.obs.append((u, dist, step))
                r.u = float(np.median([o[0] for o in sorted(r.obs, key=lambda o: o[1])[:3]]))
                r.seen += 1
                r.last_step = step
                return
        self.ends.append(EndRec(u, kind, 1, 0, [(u, dist, step)], step))

    def _passes(self, u_road: float) -> None:
        """The road is seen going on to `u_road`: corners and ends well before it do not hold.

        Records at the feet or just walked past count too: one misread there would otherwise never be overruled.
        """
        for r in self.ends:
            if self.fwd(u_road) - self.fwd(r.u) >= PASS_MARGIN_PX and self.fwd(r.u) > -PASS_BEHIND_PX:
                r.passes += 1

    def stop_at(self) -> EndRec | None:
        """The nearest confirmed corner or end ahead (at the feet or slightly overshot included)."""
        cands = [r for r in self.ends if r.ok and self.fwd(r.u) > -BEHIND_OK_PX]
        if not cands:  # Overshot: a confirmed corner not far behind is walked back to.
            cands = [r for r in self.ends if r.ok and r.kind != "stop" and self.fwd(r.u) > -BEHIND_FAR_PX]
            cands = sorted(cands, key=lambda r: -self.fwd(r.u))[:1]
        turns = [r for r in self.ends if r.kind != "stop" and not r.overruled]
        cands = [r for r in cands if r.kind != "stop" or not any(abs(t.u - r.u) <= 2 * END_MATCH_PX for t in turns)]
        return min(cands, key=lambda r: self.fwd(r.u)) if cands else None

    def ahead_end(self, sight: SideSight) -> tuple[str, float | None]:
        if sight is None or sight.road is None:
            return "none", None
        e = sight.road.end("right" if self.ahead > 0 else "left")
        return (e.reason, None) if e.x is None else (e.reason, (e.x - OX) * self.ahead)

    def target(self, limit: EndRec | None, back_px: float) -> TileRec | None:
        """The next tile to chop: not chopped, ahead (or overshot by `back_px`), before the corner / end."""
        cands = []
        corners = [e.u for e in self.ends if e.kind != "stop" and not e.overruled]
        for r in self.tiles:
            if any(abs(r.u - c) <= CORNER_NO_TILE_PX for c in corners):
                continue
            f = self.fwd(r.u)
            if r.chopped or (r.n < 2 and not (-back_px <= f <= NEAR_ONCE_PX)):
                continue
            if f < -back_px and not (r.first_fwd < -BLIND_FIRST_PX and f >= -BLIND_BACK_PX):
                continue
            # Before the corner; up to the end (the line stops mid-cell on the last road cell, its spot beside it).
            if limit is not None and f > self.fwd(limit.u) + (END_TILE_PX if limit.kind == "stop" else -30.0):
                continue
            cands.append(r)
        return min(cands, key=lambda r: self.fwd(r.u)) if cands else None

    def veto(self, rec: EndRec) -> None:
        self.vetoed.append(rec.u)
        if rec in self.ends:
            self.ends.remove(rec)

    def summary(self) -> str:
        tiles = ",".join(r.brief(self.s) for r in self.tiles if -400 <= self.fwd(r.u) <= 1400) or "-"
        ends = ",".join(r.brief(self.s) for r in self.ends) or "-"
        return f"s={self.s:.0f} 砖[{tiles}] 前方[{ends}]"
