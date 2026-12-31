"""Flower placement vision on Runtime's normalized game frames."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from obsyc.agent import video_annotations

from obsyc.paths import app_root

DATA = app_root() / "resource" / "data"
FLOWER_TAB_ROI = (25, 536, 495, 610)
RAISED_PLANT_ROI = (410, 180, 1100, 472)
HEADER_BOTTOM = 70
BOTTOM_SHADE_Y = 600  # Inventory gradient in the normalized 720p drag view.
MIN_GRID_JUNCTIONS = 9
Point = tuple[int, int]


def over_load_meter(point: Point) -> bool:
    x, y = point
    return 900 <= x <= 1025 and y < HEADER_BOTTOM


@dataclass(frozen=True)
class Grid:
    center: Point
    right: tuple[float, float]
    down: tuple[float, float]
    perspective: float = 0.0

    def point(self, col: int, row: int) -> Point:
        scale = 1 / (1 - self.perspective*row)
        return (round(self.center[0] + (self.right[0]*col + self.down[0]*row)*scale),
                round(self.center[1] + (self.right[1]*col + self.down[1]*row)*scale))

    @property
    def pitch(self) -> float:
        return float(np.hypot(*self.right))


def _intersections(area):
    # White lines brighten all channels. The weakest channel preserves their
    # contrast on warm soil as well as grass and suppresses colored overlays.
    b, g, r = cv2.split(area)[:3]
    white = cv2.min(cv2.min(b, g), r)
    # Only coarse lines meet in a filled diamond. Thin half-grid lines lack this junction.
    y, x = np.abs(np.indices((15, 15)) - 7)
    cross = (((x+y <= 5) | (x <= 1) | (y <= 1)) * 255).astype(np.uint8)
    score = cv2.matchTemplate(white, cross, cv2.TM_CCOEFF_NORMED)
    peaks = (score > .62) & (score == cv2.dilate(score, np.ones((13, 13), np.uint8)))
    peaks &= white[7:-7, 7:-7] > 68
    row, col = np.nonzero(peaks)
    patches = np.lib.stride_tricks.sliding_window_view(white, (15, 15))[row, col].astype(np.int16)
    # White junctions on pale paving have little contrast in all three channels.
    # Keep the original cutoff on darker ground and still require a filled diamond.
    background = patches[:, 3:-3, 3:-3].min(axis=(1, 2), keepdims=True)
    pale = background >= 120
    lit = patches > background + np.where(pale, 20, 38)
    bright = lit[:, 3:-3, 3:-3]
    filled = bright.sum(axis=(1, 2))
    # A boundary can brighten a whole row without defining a grid. Always
    # include the smaller solid diamonds visible at full zoom-out.
    core = bright[:, 2:7, 2:7].sum(axis=(1, 2))
    keep = (filled >= 49) | ((filled >= 32) & (core >= 22))
    # A thick crossing can fill the core too. Outside the diamond the four
    # arms should narrow to the template's three-pixel line width or less.
    arms = lit[:, [1, -2], 3:-3].sum(axis=(1, 2)) + lit[:, 3:-3, [1, -2]].sum(axis=(1, 2))
    keep &= ~pale.ravel() | (arms <= 4*3)
    return np.column_stack((col, row))[keep] + 7


def _step(deltas, axis, scale):
    along, across = deltas[:, :, axis], deltas[:, :, 1-axis]
    lengths = np.hypot(along, across)
    # The far edge of a zoomed-out 1080p map has 37–38 px between coarse rows.
    ok = (along > 0) & (abs(across) < along*.74) & (lengths > 36*scale) & (lengths < 91)
    nearest = np.argmin(np.where(ok, lengths, np.inf), axis=1)
    vectors = deltas[np.arange(len(deltas)), nearest][ok.any(axis=1)]
    if len(vectors) < 4:
        return None
    return np.median(vectors, axis=0)


def grid_near(frame, cursor: Point, vertical_scale=1.0, horizontal_scale=1.0) -> Grid | None:
    """Fit the local lattice around the pointer, rejecting perspective views and off-grid UI."""
    x, y = cursor
    left, top = max(0, x-210), max(0, y-210)
    area = frame[top:min(y+211, frame.shape[0]), left:x+211]
    if min(area.shape[:2]) < 50:
        return None
    points = _intersections(area) + [left, top]
    if not MIN_GRID_JUNCTIONS <= len(points) <= 150:
        return None
    deltas = points[None, :, :] - points[:, None, :]
    right, down = _step(deltas, 0, horizontal_scale), _step(deltas, 1, vertical_scale)
    if right is None or down is None:
        return None
    basis = np.array([right, down], dtype=float)
    # The preview outline can create a false junction on a half-step right
    # beside the pointer. Use the phase supported by the most intersections.
    steps = np.rint(deltas @ np.linalg.inv(basis))
    matches = np.linalg.norm(steps @ basis - deltas, axis=2) < 5
    anchor = matches.sum(axis=1).argmax()
    offsets, keep = steps[anchor], matches[anchor]
    if keep.sum() < MIN_GRID_JUNCTIONS:
        return None
    fit, _, rank, _ = np.linalg.lstsq(np.column_stack((offsets[keep], np.ones(keep.sum()))),
                                     points[keep], rcond=None)
    if rank < 3:
        return None
    basis = fit[:2]
    u, v = basis / [horizontal_scale, vertical_scale]
    if not (.90 < np.linalg.norm(u)/np.linalg.norm(v) < 1.11 and
            abs(u @ v) < .08*np.linalg.norm(u)*np.linalg.norm(v)):
        return None
    # At a junction all four neighboring centers are valid lattice anchors.
    # Landing on a particular tile is checked separately by its preview box.
    offset = (cursor-fit[2]) @ np.linalg.inv(basis)
    tile = np.floor(offset)+.5
    center = tile @ basis + fit[2]
    # Even the overhead view foreshortens distant rows. Estimate the vertical
    # perspective from the same inliers; small local patches still use the affine fit.
    perspective = 0.
    if np.ptp(offsets[keep, 1]) >= 4:
        warp, _ = cv2.findHomography(offsets[keep] - tile, points[keep])
        if warp is not None and 0 < -warp[2, 1] < .01:
            perspective = float(-warp[2, 1])
    return Grid((round(float(center[0])), round(float(center[1]))),
                (float(basis[0, 0]), float(basis[0, 1])),
                (float(basis[1, 0]), float(basis[1, 1])), perspective)


def camera_moved(before, current) -> bool:
    """Measure ground translation away from the toolbar and the inventory.

    A full-cell pan can leave a valid green outline at exactly the old screen
    position. Use independent ground patches, ignoring the moving preview.
    """
    shifts = []
    for y in (208, 380):
        for x in (220, 430, 640, 850, 1060):
            patch = before[y-60:y+60:2, x-60:x+60:2, 1]
            if patch.std() < 3:
                continue
            area = current[y-136:y+136:2, x-136:x+136:2, 1]
            scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            if score > .66:
                shifts.append(((dx-38)*2, (dy-38)*2))
    return len(shifts) >= 3 and bool(np.abs(np.median(shifts, axis=0)).max() >= 4)


def _preview_span(mask, width: float, height: float, left: int, top: int, *,
                  require_outline=False) -> Point | None:
    # Require both pairs of opposing edges to span a full coarse square.
    bounds: list[tuple[int, int]] = []
    for axis, length, span in ((0, width, height), (1, height, width)):
        edges = np.flatnonzero(mask.sum(axis=axis) >= .42*span)
        if len(edges) < 2 or not .82*length <= edges[-1]-edges[0] <= 1.12*length:
            return None
        bounds.append((int(edges[0]), int(edges[-1])))
    (x0, x1), (y0, y1) = bounds
    if require_outline:
        # The relaxed green mask can also match foliage. Require a hollow
        # square with at least one edge's worth of pixels in each corner.
        tile = mask[y0:y1+1, x0:x1+1]
        size = round(min(tile.shape)/8)
        ends = (slice(size), slice(-size, None))
        if tile.mean() > .5 or any(tile[y, x].sum() < size for x in ends for y in ends):
            return None
    return left+(x0+x1+1)//2, top+(y0+y1+1)//2


def _edge_preview(mask, grid: Grid, left: int, top: int) -> bool:
    """Check all four edges when the HUD or ground markings obscure a tile."""
    x, y = grid.center
    w, h = round(grid.right[0]/2), round(grid.down[1]/2)
    cx, cy = x-left, y-top
    tile = mask[cy-h:cy+h+1, cx-w:cx+w+1]
    if tile.shape != (2*h+1, 2*w+1):
        return False
    # Reject isolated petals, the neighboring preview and broad patches of grass.
    filled = tile.sum()
    if filled < .4*tile.size or mask.sum()-filled > .22*tile.size:
        return False
    cols, rows = tile.mean(axis=0), tile.mean(axis=1)
    west, east = cols[:5].max(), cols[-5:].max()
    north, south = rows[:5].max(), rows[-5:].max()
    if over_load_meter(grid.center):
        # The label can cover an upper corner on small tiles. Require strong
        # support along the bottom and opposite side before accepting that case.
        if south >= .75 and max(west, east) >= .75 and min(west, east) >= .42 and north >= .22:
            return True
        weak, middle, _ = sorted((west, east, north))
        return bool(south >= .60 and middle >= .50 and weak >= .25)
    # Shading at the bottom or a yellow ground marking anywhere can
    # obscure the lower edge. Require strong support on the other three.
    if min(west, east, north) >= .60:
        return bool(south >= (.22 if y >= BOTTOM_SHADE_Y else .32))
    # At the top a long item label can hide most of the left edge.
    return bool(west >= (.22 if x <= 275 and y < 100 else .42) and min(east, north, south) >= .42)


def preview_center(frame, expected: Point, grid: Grid, *, blocked=False) -> Point | None:
    """Locate the green outline or the red striped square for a blocked drop."""
    x, y = expected
    width, height = grid.right[0], grid.down[1]
    radius = round(max(width, height) * .9)
    left, top = max(0, x-radius), max(0, y-radius)
    crop = frame[top:y+radius+1, left:x+radius+1]
    b, g, r = crop.astype(np.int16).transpose(2, 0, 1)
    at_bottom = y >= BOTTOM_SHADE_Y
    if blocked:
        # The conflict overlay fills the square. A few red petals or a thin line do not.
        mask = (r >= 128) & (r-g >= 52) & (r-b >= 60)
    else:
        # The bottom is shaded and the outline can blend with yellow ground markings.
        # The inventory gradient remains at the bottom even with the bar hidden.
        green = (10*b <= 3*g) & (r <= g) & (5*r >= 2*g)
        mask = green & (g >= 128)
    center = None if blocked and mask.sum() < .4*width*height else _preview_span(mask, width, height, left, top)
    if center is None and at_bottom and not blocked:
        # Only relax the threshold if the bright outline is incomplete. Otherwise
        # shaded grass around a small preview can merge into the square.
        center = _preview_span(green & (g >= 104), width, height, left, top)
    if center is None and not blocked:
        # Pale paving and cool/emerald ground bleed blue through the translucent
        # green preview, raising B/G above 0.30. Require a hollow green outline
        # over blue-tinted ground, trying the brighter border threshold first so
        # a fainter translucent green fill does not turn the square solid.
        blue_ground = (b >= (36 if at_bottom else 48)) & (5*b >= 2*g)
        if blue_ground.mean() >= .35:
            ratio_ok = (10*b <= 7*g) & (5*r >= 2*g)
            levels = ((185, 55, 35), (128, 55, 35), (104, 38, 26)) if at_bottom else ((185, 55, 35), (128, 55, 35))
            for min_g, min_gb, min_gr in levels:
                outline = ratio_ok & (g >= min_g) & (g-b >= min_gb) & (g-r >= min_gr)
                center = _preview_span(outline, width, height, left, top, require_outline=True)
                if center is not None:
                    break
    if center is None and not blocked:
        # Bright yellow-green grass also satisfies `green`, so the mask spans
        # the whole crop. Sample the surrounding outer ring so the preview tile
        # cannot bias the grass baseline, then require a hollow green-shifted
        # outline brighter than that grass.
        grass = green & (g >= (80 if at_bottom else 128))
        if grass.mean() >= .45:
            yy, xx = np.indices(crop.shape[:2])
            in_tile = (np.abs(xx - (x - left)) <= .55 * width) & (np.abs(yy - (y - top)) <= .55 * height)
            outer = grass & ~in_tile
            if outer.mean() >= .15:
                base_g = float(np.median(g[outer]))
                base_gr = float(np.median((g - r)[outer]))
                border_hue = (
                    (10*b <= 7*g) & (r <= g) & (5*r >= 2*g)
                    & (g - b >= (32 if at_bottom else 48))
                    & (g - r >= base_gr + (8 if at_bottom else 12))
                )
                for delta in (42, 36, 30, 24, 18):
                    outline = border_hue & (g >= base_g + delta)
                    center = _preview_span(outline, width, height, left, top, require_outline=True)
                    if center is not None:
                        break
    # A yellow patch above the top row can pull the measured outline up
    # even when its overall span looks plausible. Recheck on the local grid.
    if center and not (y < 100 and abs(center[1]-y) > .20*height):
        return center if abs(center[0]-x) <= .32*width and abs(center[1]-y) <= .32*height else None
    # On the second look preview_tile fits a fresh grid at the target. Never
    # infer a partial outline from a distant grid projected across the map.
    if abs(grid.center[0]-x) > .32*width or abs(grid.center[1]-y) > .32*height:
        return None
    if at_bottom:
        mask = ((r >= 96) & (r-g >= 39) & (r-b >= 45)) if blocked else green & (g >= 80)
    return grid.center if _edge_preview(mask, grid, left, top) else None


def drop_visible(before, after, center: Point) -> bool:
    """Compare the same target with the pointer off the map in both frames."""
    x, y = center
    # Stay within the center of one coarse square. Suppress thin grid lines and
    # isolated speckles, leaving the solid part of a new plant or bud.
    area = np.s_[y-16:y+16, x-16:x+16]
    diff = cv2.absdiff(before[area], after[area]).max(axis=2)
    solid = cv2.erode(diff, np.ones((3, 3), np.uint8))
    return bool((solid > 25).mean() >= .05)


@dataclass(frozen=True)
class Stack:
    name: str
    bud: bool
    count: int | None
    center: Point
    card_size: tuple[int, int] = (80, 80)


def flower_features(tiles):
    # Ignore the quantity overlay, emphasize chroma for the near-identical bud silhouettes.
    f = tiles[:, 3:26, 4:28].astype(np.float32) - np.array([75, 83, 90], np.float32)
    f += 1.2 * (f - f.mean(axis=-1, keepdims=True))
    return f.reshape(len(f), -1)


def _mask(area, low, high):
    return cv2.inRange(area, np.array(low, np.uint8), np.array(high, np.uint8))


def _tab_yellow(area):
    # The underline and disk fade during transitions. Use their channel
    # separation to distinguish faded yellow from bright snow and grass.
    b, g, r = cv2.split(area)
    yellow = _mask(area, (50, 170, 185), (170, 255, 255))
    yellow[(cv2.subtract(g, b) < 60) | (r < g)] = 0
    return yellow


def _rects(mask):
    return sorted(tuple(cv2.boundingRect(c)) for c in
                  cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])


def _collapse_glyph():
    """20x20 mask for the raised Items bar's collapse icon (top bar + downward triangle)."""
    glyph = np.zeros((20, 20), np.uint8)
    glyph[3:6, 3:16] = 255
    glyph[3, [3, 4, 14, 15]] = 0
    triangle = np.array(
        [[4, 8], [15, 8], [16, 10], [16, 11], [10, 16], [9, 16], [3, 11], [3, 10]],
        np.int32,
    )
    cv2.fillConvexPoly(glyph, triangle, (255,))
    return glyph


class FlowerVision:
    def __init__(self, vertical_scale=1., horizontal_scale=1.):
        self.sy = vertical_scale
        self.sx = horizontal_scale
        self.last_ten_scores: dict[str, float] | None = None
        with np.load(DATA / "flower_ui.npz") as ui:
            self.ui = dict(ui)
        self.ui["collapse"] = _collapse_glyph()
        with np.load(DATA / "flower_inventory.npz") as atlas:
            self.names = atlas["names"].tolist()
            self.icons = flower_features(atlas["icons"])
            self.energy = np.square(self.icons).sum(axis=1)

    def button(self, frame, name: str) -> Point | None:
        # The construction HUD follows the screen edges, independently of map scale.
        if name in ("brush", "moon", "items"):
            # Toolbar icons are full color and change slots when the category or tool changes.
            return self._match(frame[:110, :275], name, frame, (0, 0))
        return self._button_in_roi(frame, name, publish=True)

    def _button_in_roi(self, frame, name: str, *, publish: bool = True) -> Point | None:
        x1, y1, x2, y2 = {
            "plant": (410, 472, 1100, 590), "flower": FLOWER_TAB_ROI,
            "ten": (1070, 75, 1280-round(70*self.sx), 200), "selector": (1160, 75, 1275, 200),
        }[name]
        roi = frame[y1:y2, x1:x2]
        mask = _mask(roi, (160, 200, 210), (255, 255, 255))
        if name == "ten":
            return self._match_ten(frame, roi, (x1, y1), mask, publish=publish)
        target_frame = frame if publish else None
        p = self._match(mask, name, target_frame, (x1, y1))
        if p is None:
            # Snow can pass the same white mask as the lettering. Match the
            # contrast in the highlights, keeping the blue floor to reject gold.
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            highlights = np.where(roi[:, :, 0] >= 160, np.maximum(gray, 190) - 190, 0)
            p = self._match(highlights, name, target_frame, (x1, y1))
        return (x1+p[0], y1+p[1]) if p else None

    @staticmethod
    def _template_match(image, target) -> tuple[float, Point] | None:
        h, w = target.shape[:2]
        if image.shape[0] < h or image.shape[1] < w:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(image, target, cv2.TM_CCOEFF_NORMED))
        return float(score), (int(x), int(y))

    @staticmethod
    def _strip_bright_background(mask, target):
        """Remove large 4-connected bright regions while keeping glyph-sized strokes."""
        h, w = target.shape[:2]
        max_area = int((target > 127).sum())
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        if count <= 1:
            return mask
        keep = (
            (stats[:, cv2.CC_STAT_AREA] <= max_area)
            & (stats[:, cv2.CC_STAT_WIDTH] <= w)
            & (stats[:, cv2.CC_STAT_HEIGHT] <= h)
        )
        keep[0] = False
        return np.where(keep[labels], 255, 0).astype(np.uint8)

    @staticmethod
    def _ten_digits_present(patch, target) -> bool:
        """Require both '1' and '0' glyphs so single-digit levels cannot match."""
        w = int(target.shape[1])
        s1 = round(w * 12 / 44)
        s2 = round(w * 25 / 44)
        for left, right, min_score in ((0, s1, .68), (s1, s2, .64)):
            sub_p, sub_t = patch[:, left:right], target[:, left:right]
            if not sub_p.size or sub_p.std() == 0 or sub_t.std() == 0:
                return False
            score = float(cv2.matchTemplate(sub_p, sub_t, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score < min_score:
                return False
        return True

    def _match_ten(self, frame, roi, offset: Point, mask, *, publish: bool = True) -> Point | None:
        x1, y1 = offset
        target = cv2.resize(self.ui["ten"], None, fx=self.sx, fy=self.sy, interpolation=cv2.INTER_AREA)
        h, w = int(target.shape[0]), int(target.shape[1])
        scores: dict[str, float] = {}
        self.last_ten_scores = scores

        def accept(x: int, y: int, score: float) -> Point:
            if publish:
                video_annotations.publish_frame_boxes(
                    frame, ((x1 + x, y1 + y, w, h),), label=video_annotations.Label.BUTTON, scores=(score,),
                )
            return int(x1 + x + w // 2), int(y1 + y + h // 2)

        hit = self._template_match(mask, target)
        if hit is not None:
            score, (x, y) = hit
            scores["mask"] = round(score, 4)
            if score >= .74:
                return accept(x, y, score)

        # Snow can pass the same white mask as the lettering. Match the
        # contrast in the highlights, keeping the blue floor to reject gold.
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        highlights = np.where(roi[:, :, 0] >= 160, np.maximum(gray, 190) - 190, 0)
        hit = self._template_match(highlights, target)
        if hit is not None:
            score, (x, y) = hit
            scores["highlights"] = round(score, 4)
            if score >= .74:
                return accept(x, y, score)

        # Light-yellow-white backgrounds or mixed snow/canopy edges wash out both
        # the primary mask and highlights. Strip large bright connected components
        # and search only the level-label band anchored to the selector button.
        selector = self._button_in_roi(frame, "selector", publish=False)
        if selector is None:
            return None
        dx_min, dx_max = round(42 * self.sx), round(78 * self.sx)
        dy_tol = max(8, round(12 * self.sy))
        sx1 = max(0, selector[0] - dx_max - w // 2 - x1)
        sx2 = min(roi.shape[1], selector[0] - dx_min + (w - w // 2) - x1)
        sy1 = max(0, selector[1] - dy_tol - h // 2 - y1)
        sy2 = min(roi.shape[0], selector[1] + dy_tol + (h - h // 2) - y1)
        if sy2 - sy1 < h or sx2 - sx1 < w:
            return None

        best_below: float | None = None
        best_digits_rejected: float | None = None
        for r_low in (240, 230, 210):
            candidate = mask if r_low == 210 else _mask(roi, (160, 200, r_low), (255, 255, 255))
            stripped = self._strip_bright_background(candidate, target)
            band = stripped[sy1:sy2, sx1:sx2]
            hit = self._template_match(band, target)
            if hit is None:
                continue
            score, (lx, ly) = hit
            if score >= .74:
                if self._ten_digits_present(band[ly:ly+h, lx:lx+w], target):
                    scores["bright_bg"] = round(score, 4)
                    return accept(sx1 + lx, sy1 + ly, score)
                if best_digits_rejected is None or score > best_digits_rejected:
                    best_digits_rejected = score
            elif best_below is None or score > best_below:
                best_below = score
        if best_below is not None:
            scores["bright_bg"] = round(best_below, 4)
        if best_digits_rejected is not None:
            scores["bright_bg_digits_rejected"] = round(best_digits_rejected, 4)
        return None

    def _match(self, image, name, frame=None, offset=(0, 0)) -> Point | None:
        target = cv2.resize(self.ui[name], None, fx=self.sx, fy=self.sy, interpolation=cv2.INTER_AREA)
        hit = self._template_match(image, target)
        if hit is None:
            return None
        score, (x, y) = hit
        if score >= .74:
            h, w = target.shape[:2]
            video_annotations.publish_frame_boxes(
                frame, ((offset[0] + x, offset[1] + y, w, h),), label=video_annotations.Label.BUTTON, scores=(score,),
            )
            return int(x+w//2), int(y+h//2)
        return None

    def flowers_open(self, frame) -> bool:
        # Only the selected tab has a dark flower. A white flower over warm
        # ground is still a button to click, even when the ground looks yellow.
        x1, y1, x2, y2 = FLOWER_TAB_ROI
        roi = frame[y1:y2, x1:x2]
        yellow = _tab_yellow(roi)
        for x, y, w, h in _rects(yellow):
            if not (39*self.sx <= w <= 56*self.sx and 39*self.sy <= h <= 56*self.sy):
                continue
            if yellow[y:y+h, x:x+w].mean() <= 95:
                continue
            glyph = 255 - cv2.cvtColor(roi[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            if self._match(glyph, "flower", frame, (x1+x, y1+y)):
                return True
        return False

    def _match_candidate(
        self, image, name: str, offset: Point = (0, 0),
    ) -> tuple[Point, tuple[int, int, int, int], float] | None:
        target = cv2.resize(self.ui[name], None, fx=self.sx, fy=self.sy, interpolation=cv2.INTER_AREA)
        h, w = target.shape[:2]
        if image.shape[0] < h or image.shape[1] < w:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(image, target, cv2.TM_CCOEFF_NORMED))
        if score >= .74:
            box = (int(offset[0] + x), int(offset[1] + y), int(w), int(h))
            return (int(offset[0] + x + w // 2), int(offset[1] + y + h // 2)), box, float(score)
        return None

    def _match_in_quiet(
        self, frame, name: str, roi: tuple[int, int, int, int],
    ) -> tuple[Point, tuple[int, int, int, int], float] | None:
        x1, y1, x2, y2 = roi
        if x1 >= x2 or y1 >= y2:
            return None
        area = frame[y1:y2, x1:x2]
        if area.size == 0:
            return None
        mask = _mask(area, (160, 200, 210), (255, 255, 255))
        match = self._match_candidate(mask, name, (x1, y1))
        if match is None:
            gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
            highlights = np.where(area[:, :, 0] >= 160, np.maximum(gray, 190) - 190, 0)
            match = self._match_candidate(highlights, name, (x1, y1))
        return match

    def _match_in(self, frame, name: str, roi: tuple[int, int, int, int]) -> Point | None:
        match = self._match_in_quiet(frame, name, roi)
        if match is None:
            return None
        point, box, score = match
        video_annotations.publish_frame_boxes(
            frame, (box,), label=video_annotations.Label.BUTTON, scores=(score,),
        )
        return point

    def collapse_button(self, frame) -> Point | None:
        """Locate the collapse toggle on the right end of a raised Items bottom bar."""
        if (not self._match_in_quiet(frame, "selector", (1160, 75, 1275, 200))
                or self._match_in_quiet(frame, "plant", (410, 472, 1100, 590))):
            return None
        plant_match = self._match_in_quiet(frame, "plant", RAISED_PLANT_ROI)
        if not plant_match:
            return None
        px, py = plant_match[0]
        half_h = round(28 * self.sy)
        x1 = min(frame.shape[1] - 1, px + round(180 * self.sx))
        y1 = max(0, py - half_h)
        y2 = min(frame.shape[0], py + half_h)
        candidate = self._match_in_quiet(frame, "collapse", (x1, y1, min(frame.shape[1], 1275), y2))
        if not candidate:
            return None
        # Confirm the white glyph sits inside its dark circular button surround.
        point, box, score = candidate
        cx, cy = point
        rx, ry = max(1, round(16 * self.sx)), max(1, round(16 * self.sy))
        pill = frame[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
        if pill.size == 0:
            return None
        gray = cv2.cvtColor(pill, cv2.COLOR_BGR2GRAY)
        median = float(np.median(gray))
        if median >= 150 or float(np.percentile(gray, 95)) - median < 60:
            return None
        video_annotations.publish_frame_boxes(
            frame, (box,), label=video_annotations.Label.BUTTON, scores=(score,),
        )
        return point

    def menu_stage(self, frame) -> str | None:
        """Recognize construction, Plants and Flowers from their selected controls."""
        plant = self.button(frame, "plant")
        if not self.button(frame, "selector"):
            return None
        if not plant:
            return "raised" if self._match_in(frame, "plant", RAISED_PLANT_ROI) else None
        x, y = plant
        # The selected Plants tab is underlined even when a tooltip obscures the flower.
        underline = frame[y+round(14*self.sy):y+round(23*self.sy), x-13:x+13]
        if _tab_yellow(underline).mean() < 65:
            return "items"
        if self.flowers_open(frame):
            return "flowers"
        return "plants" if self.button(frame, "flower") else None

    def selector_open(self, frame, point: Point) -> bool:
        x, y = point
        area = frame[y-10:y+10, x-90:x-10]
        return bool(_mask(area, (50, 185, 212), (158, 255, 255)).mean() > 95)

    def page_progress(self, frame) -> tuple[int, int] | None:
        """Left and right edges of the read-only inventory progress indicator."""
        area = frame[692:715]
        mask = _mask(area, (110, 122, 125), (135, 148, 153))
        # At the right end the UID text can touch the bar. Keep long horizontal runs.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 35), np.uint8))
        bars = [(x, x+w) for x, _, w, h in _rects(mask) if w > 60 and 5 <= h <= 15]
        return max(bars, key=lambda bar: bar[1]-bar[0], default=None)

    def card_shift(self, before, after, direction: int, advance: int, thumb_width: int) -> int | None:
        """Measure the displacement of an identified stack shared by the two pages."""
        # The thumb spans the visible fraction of the inventory. Its track has
        # a 35 px inset on each side. Allow less than half a card for rounding.
        expected = advance * (1280 - 70*self.sx) / thumb_width
        edge = sorted(self.card_boxes(before), reverse=direction > 0)
        current = self.card_boxes(after)
        for source in edge[:3]:
            center = source[0] + source[2]//2
            for target in current:
                shift = (center - (target[0] + target[2]//2))*direction
                if abs(shift-expected) >= source[2]/2:
                    continue
                # Even different buds can have nearly identical silhouettes.
                # The atlas index identifies both flower color and growth stage.
                icon = self._identify(self._card_tile(before, source))
                if icon is not None and icon == self._identify(self._card_tile(after, target)):
                    return shift
        return None

    def _split_card_blob(self, mask, x: int, y: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
        """Recover full cards from a blob merged with ground above the bottom dock."""
        min_w, max_w = 75*self.sx, 83*self.sx
        min_h, max_h = 76*self.sy, 84*self.sy
        expected_h = round(80*self.sy)
        strip = round(28*self.sy)
        dock_card_bot = round(720 - 30*self.sy) - 594
        top_band = max(1, round(6*self.sy))
        lower_top = y + h - strip
        recovered: list[tuple[int, int, int, int]] = []
        for cx, cy, cw, ch in _rects(mask[lower_top:y+h, x:x+w]):
            if not (min_w <= cw <= max_w and ch >= round(20*self.sy)):
                continue
            card_x = x + cx
            card_bot = lower_top + cy + ch
            col = mask[y:card_bot, card_x:card_x+cw] > 0
            ys = np.flatnonzero(col.any(axis=1))
            if not len(ys):
                continue
            card_top = y + int(ys[0])
            card_h = card_bot - card_top
            if card_h > max_h:
                # Trim sparse ground pixels leaking above the card top edge.
                dense = np.flatnonzero(col.sum(axis=1) >= .45*cw)
                if len(dense):
                    card_top = y + int(dense[0])
                    card_h = card_bot - card_top
            if card_h > max_h and w > max_w and abs(card_bot - dock_card_bot) <= 10*self.sy:
                # Uniform ground matching card color fills above the dock;
                # anchor the card height from its clean dock-backed bottom edge.
                card_top = card_bot - expected_h
                card_h = expected_h
            if not (min_h <= card_h <= max_h) or card_top < 0:
                continue
            tile_mask = mask[card_top:card_bot, card_x:card_x+cw] > 0
            if tile_mask.mean() >= .35 and tile_mask[:top_band].sum(axis=1).max() >= .45*cw:
                recovered.append((card_x, card_top + 594, cw, card_h))
        return recovered

    def card_boxes(self, frame, *, highlighted=False) -> list[tuple[int, int, int, int]]:
        """Full cards only, including flowers whose name or count is unreadable."""
        area = frame[594:]
        bounds = ((84, 95, 99), (105, 118, 129)) if highlighted else ((64, 73, 80), (86, 94, 102))
        mask = _mask(area, *bounds)
        # Card plates have a warm taupe tint (R > G > B); reject neutral/cool
        # sand or stone ground that falls inside the raw BGR box.
        b, g, r = area.astype(np.int16).transpose(2, 0, 1)
        mask[(r-g < 3) | (g-b < 3)] = 0
        # A thin horizontal toolbar edge can join adjacent cards after resizing,
        # or slice a single-pixel neutral seam across a card face.
        vertical = np.ones((3, 1), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical)
        min_w, max_w = 75*self.sx, 83*self.sx
        min_h, max_h = 76*self.sy, 84*self.sy
        boxes: list[tuple[int, int, int, int]] = []
        for x, y, w, h in _rects(mask):
            if w < min_w or h < min_h:
                continue
            if w <= max_w and h <= max_h:
                boxes.append((x, y+594, w, h))
            else:
                boxes.extend(self._split_card_blob(mask, x, y, w, h))
        boxes.sort()
        if boxes:
            video_annotations.publish_frame_boxes(
                frame, boxes, label=video_annotations.Label.MARKED if highlighted else video_annotations.Label.FLOWER,
            )
        return boxes

    @staticmethod
    def _card_tile(frame, box):
        x, y, w, h = box
        return cv2.resize(frame[y:y+h, x:x+w], (80, 80), interpolation=cv2.INTER_LINEAR)

    def stacks(self, frame) -> list[Stack]:
        result = []
        self.unidentified_cards = 0
        for box in self.card_boxes(frame):
            tile = self._card_tile(frame, box)
            match = self._identify(tile)
            if match is None:
                self.unidentified_cards += 1
            if match is not None:
                x, y, w, h = box
                result.append(Stack(self.names[match//2], match % 2 == 0,
                                    self._count(tile), (x+w//2, y+h//2), (w, h)))
        return result

    def _identify(self, tile):
        # The artwork is offset by a few pixels inside each card, differently per species.
        crops = [cv2.resize(tile[y:y+69, x:x+69], (32, 32), interpolation=cv2.INTER_AREA)
                 for y in range(2, 10) for x in range(1, 11)]
        candidates = flower_features(np.stack(crops))
        dot = 2 * (candidates @ self.icons.T)
        score = (dot / (np.square(candidates).sum(1)[:, None] + self.energy)).max(axis=0)
        second, best = np.argsort(score)[-2:]
        if score[best] >= .90 and score[best] - score[second] >= .012:
            return int(best)
        return None

    def _count(self, tile) -> int | None:
        roi = tile[55:73, 34:73]
        mask = _mask(roi, (126, 143, 149), (186, 206, 215))
        boxes = [(x, y, w, h) for x, y, w, h in _rects(mask) if 9 <= h <= 15]
        # A 1 is narrower and can sit half a pixel left of 27 on wide cards (e.g. 31).
        if not boxes or not 26 <= boxes[-1][0]+boxes[-1][2]/2 <= 32:
            return None
        number = 0
        for x, y, w, h in boxes:
            digit = cv2.resize(roi[y:y+h, x:x+w, 1], (8, 12), interpolation=cv2.INTER_AREA)
            errors = np.abs(self.ui["digits"].astype(np.int16) - digit).mean(axis=(1, 2))
            idx = int(errors.argmin())
            other = errors[self.ui["labels"] != self.ui["labels"][idx]]
            if errors[idx] > 22 or other.min() - errors[idx] < 2:
                return None
            number = number * 10 + int(self.ui["labels"][idx])
        return number or None


@lru_cache(maxsize=2)
def vision_for(vertical_scale: float, horizontal_scale: float) -> FlowerVision:
    return FlowerVision(vertical_scale, horizontal_scale)
