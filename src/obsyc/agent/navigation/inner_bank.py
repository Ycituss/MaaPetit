"""Follow the grass island inside a ring of ponds. No input or inference here."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.coastal_vision import match_fish_shadow, select_fish_shadows
from obsyc.agent.img_types import Frame, MaskBool, U8Array
from obsyc.agent.navigation.line_contour import LineContour2DPlan

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import FishShadow


# Runtime.capture normalizes both 16:9 and 16:10 to 1280x720. Geometry below
# uses quarter resolution, with water mirrored to the left for either winding.
_SCALE = 4
_X, _Y = 160, 105
_FEET = 112
_OFFSET = 13
_MAX_DIVIDER_GAP = 88
_LOST = LineContour2DPlan(False, False)


@dataclass
class BankSightings:
    """A sighting can guide the next scan, never a cast to stale coordinates."""

    pair: tuple[FishShadow, FishShadow] | None = None
    previous: FishShadow | None = None
    previous_at: float = -math.inf
    pending: FishShadow | None = None
    seen_at: float = -math.inf
    lost_lock: bool = False

    def clear(self) -> None:
        self.pair = None
        self.previous = self.pending = None
        self.previous_at = self.seen_at = -math.inf
        self.lost_lock = False

    def observe(
        self, fishes: list[FishShadow], active: FishShadow, now: float, quality: str,
    ) -> None:
        candidates = [
            f for f in select_fish_shadows(fishes, target_quality=quality)
            if f.peak_contrast >= 48 and max(f.box[2:]) <= 155
        ]
        others = [f for f in candidates if math.hypot(f.cx-active.cx, f.cy-active.cy)
                  >= max(76, 0.5*(max(active.box[2:]) + max(f.box[2:])))]
        self.pair = (active, others[0]) if len(others) == 1 and others[0].is_gold == active.is_gold else None
        if not others or now < self.previous_at + 0.10:
            return
        if self.previous is not None and now - self.previous_at <= 1.4:
            same = match_fish_shadow(others, (self.previous.cx, self.previous.cy),
                                     max_distance=104, is_gold=self.previous.is_gold)
            if same is not None:
                self.pending, self.seen_at = same, now
                self.lost_lock = False
        self.previous = max(others, key=lambda f: f.cy)
        self.previous_at = now

    def take(self, now: float) -> FishShadow | None:
        fish = self.pending if 0 <= now - self.seen_at < 15.0 else None
        self.clear()
        return fish

    @staticmethod
    def can_recheck(fish: FishShadow, *, moving: bool = False) -> bool:
        # One stride can pass during inference. At rest only look behind
        # for fish that were already in the trailing part of the frame.
        return (fish.cy >= (360 if moving else 510) and fish.peak_contrast >= 48
                and max(fish.box[2:]) <= 180)

    def remember_passed(self, fish: FishShadow, now: float, *, moving: bool = False) -> bool:
        """Request one look back, never a cast using an old screen coordinate."""
        if not self.can_recheck(fish, moving=moving):
            return False
        self.pending, self.seen_at = fish, now
        self.lost_lock = True
        return True


@dataclass(frozen=True)
class _Divider:
    top: int
    bottom: int
    upper_lip: int
    lower_lip: int

    def edge(self, row: int) -> int:
        t = min(1.0, max(0.0, (row - self.top) / (self.bottom - self.top)))
        return round(self.upper_lip + t * (self.lower_lip - self.upper_lip))

    def bridge(self, mask: U8Array) -> None:
        # Only the navigation copy spans the mouth. The cast still sees dry land.
        # Use the same lip at foot level for steering and the return step.
        # An oblique view of the far pond must not pull the camera sideways.
        rows = mask[max(0, self.top - 6):self.bottom + 7]
        rows[:, :self.edge(_FEET) + 1] = 1


def _divider(labels: Frame, stats: Frame, keep: MaskBool) -> _Divider | None:
    """Find two pools with overlapping columns and a narrow strip between their near lips."""
    pools = [
        i for i, (x, _, width, height, _) in enumerate(stats)
        if keep[i] and x <= 205 and x + width >= 86 and width >= 24 and height >= 8
    ]
    for i in pools:
        if stats[i, 1] > 90 or stats[i, 4] < 900:
            continue
        above = labels == i
        upper = len(labels) - 1 - np.argmax(above[::-1], axis=0)
        for j in pools:
            if i == j or stats[j, 1] + stats[j, 3] < 95:
                continue
            below = labels == j
            lower = np.argmax(below, axis=0)
            gap = lower - upper
            cols = np.flatnonzero((gap >= 12) & (gap <= _MAX_DIVIDER_GAP) & (upper >= 22) & (lower >= 48))
            if cols.size < 18 or cols[-1] < 85 or cols[0] > 205:
                continue
            near = cols[np.argsort(np.abs(cols - _X))[:40]]
            top, bottom = int(np.median(upper[near])), int(np.median(lower[near]))
            if top > 138:
                continue
            front = np.nonzero(above[max(0, top - 30):top + 8])[1]
            rear = np.nonzero(below[bottom - 8:bottom + 30])[1]
            if not front.size or not rear.size:
                continue
            x1, x2 = int(front.max()), int(rear.max())
            # A perpendicular bank above the gap can reach the screen edge.
            # Measure its last rows next to the strip, not the entire far arm.
            if x1 >= 315 and x2 < 200:
                x1 = max(x2, int(cols[-1]))
            if min(x1, x2) < 85 or abs(x1 - x2) > min(80, bottom - top + 20):
                continue
            return _Divider(top, bottom, x1, x2)
    return None


def _inner_envelope(mask: U8Array) -> None:
    """Use hull chords across short recesses and bypass narrow grass spurs."""
    # In the normalized view travel is vertical. Close short gaps in
    # this direction only, preserving square corners and the real water mask.
    mask[:] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((65, 3), np.uint8),
                               borderType=cv2.BORDER_REPLICATE)
    # When the tip of a spur leaves the image, its two flanks can appear
    # disconnected. The hull bounds both the local chords and the width test.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(contours))
    envelope = cv2.fillConvexPoly(np.zeros_like(mask), hull, (1,))
    pockets = cv2.subtract(envelope, mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pockets)
    if count == 1:
        return
    # A local concavity follows its hull chord. Preserve broad bends, including
    # a real right-angle corner with water on two adjacent sides of the island.
    width, height = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    local = np.hypot(width, height) <= _MAX_DIVIDER_GAP
    local[0] = False
    mask[local[labels]] = 1
    if local[1:].all():
        return

    # A long narrow spur can still reach the edge of the image. Keep the
    # width test independent of camera yaw and clip the opening to the hull.
    radius = _MAX_DIVIDER_GAP // 2
    core = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) > radius
    if not np.any(core):
        return
    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    removed = (distance > radius) & (envelope != 0) & (mask == 0)
    count, labels = cv2.connectedComponents(removed.astype(np.uint8))
    # A square corner extends only sqrt(2) radii from the core.
    spurs = np.zeros(count, dtype=bool)
    spurs[labels[distance > 1.5 * radius]] = True
    spurs[0] = False
    mask[spurs[labels]] = 1


def initial_bank_inward(water: Frame) -> int:
    """Infer winding only when the near water clearly favors one side."""
    small = water if water.shape == (180, 320) else cv2.resize(water, (320, 180), interpolation=cv2.INTER_NEAREST)
    left = np.count_nonzero(small[71:150, 67:156])
    right = np.count_nonzero(small[71:150, 164:253])
    if max(left, right) < 400 or abs(left - right) < .15 * max(left, right):
        return 0
    return 1 if left > right else -1


@dataclass(frozen=True)
class BankGeometry:
    """A directed bank in quarter-resolution coordinates, with water on the left."""

    inward: int
    ground: Frame
    water: U8Array
    steering: U8Array

    @classmethod
    def build(cls, water: Frame, side: str, *, focus_side: bool = False) -> BankGeometry | None:
        ground = pond_walking_mask(water, side)
        small = cv2.resize(ground, (320, 180), interpolation=cv2.INTER_NEAREST)
        small = (small != 0).astype(np.uint8)
        small[:14] = 0
        small[:26, :48] = small[:26, 188:] = 0
        small[149:, :60] = small[134:, 276:] = 0
        inward = (1 if side == "left" else -1) if side else initial_bank_inward(small)
        if not inward:
            return None
        if inward < 0:
            small = small[:, ::-1].copy()
        _, labels, stats, _ = cv2.connectedComponentsWithStats(small)
        keep = stats[:, cv2.CC_STAT_AREA] >= 180
        keep[0] = False
        if focus_side:
            # During oscillation recovery only, ignore detached pools entirely
            # on the island side. Keep the original water for crossing checks.
            keep &= stats[:, cv2.CC_STAT_LEFT] < _X
        steering = keep[labels].astype(np.uint8)
        if np.count_nonzero(steering) < 950:
            return None
        _inner_envelope(steering)
        divider = _divider(labels, stats, keep)
        if divider is not None and (divider.bottom >= 96 or divider.bottom - divider.top > 64):
            divider.bridge(steering)
        return cls(inward, ground, small, steering)

    def trace(self, origin_y: float, clearance: float) -> Frame | None:
        """Start on the nearest reachable contour in the original patrol direction."""
        distance = cv2.distanceTransform(1 - self.steering, cv2.DIST_L2, 5)
        land = (distance >= clearance / _SCALE).astype(np.uint8)
        contours, _ = cv2.findContours(land, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        closest = 55.0
        path = None
        for contour in contours:
            if len(contour) < 24:
                continue
            points = contour[::-1, 0, :]
            d = np.hypot(points[:, 0] - _X, points[:, 1] - origin_y)
            start = int(d.argmin())
            if d[start] > closest:
                continue
            # Never attach to the opposite shore through actual water.
            xs, ys = np.linspace((_X, origin_y), points[start], 57).round().astype(int).T
            crossing = self.water[ys, xs]
            # The avatar can cover the bank on a turn. Permit a short wet
            # prefix under the sprite, never a second crossing to another bank.
            if crossing[0]:
                if np.any(np.diff(crossing) == 1) or crossing.sum() * d[start] > 10 * len(crossing):
                    continue
            elif np.any(crossing[4:]):
                continue
            path, closest = np.roll(points, -start, axis=0), float(d[start])
        return path

    @staticmethod
    def visible_arc(points: Frame) -> Frame:
        x, y = points[:, 0], points[:, 1]
        border = np.flatnonzero((x < 3) | (x >= 317) | (y < 3) | (y >= 177))
        return points[:border[0]] if border.size else points

    def screen_xy(self, point: Frame) -> tuple[int, int]:
        x, y = point
        return int((_X + self.inward * (x - _X)) * _SCALE), int(y * _SCALE)


def _follow(bank: BankGeometry) -> LineContour2DPlan:
    path = bank.trace(_Y, _OFFSET * _SCALE)
    if path is None:
        return _LOST
    path = bank.visible_arc(path)
    if len(path) < 12:
        return _LOST
    closest = math.dist((_X, _Y), path[0])
    lengths = np.cumsum(np.hypot(*np.diff(path, axis=0).T)) * _SCALE

    def sample(lookahead: float) -> tuple[float, float]:
        return bank.screen_xy(path[min(int(lengths.searchsorted(lookahead)) + 1, len(path) - 1)])

    def bearing(point: tuple[float, float]) -> float:
        return math.degrees(math.atan2(point[0] - _X * _SCALE, _Y * _SCALE - point[1]))

    near, far = sample(138), sample(295)
    lane = ()
    if video_annotations.listening():
        stop = min(360.0, float(lengths[-1]))
        lane = tuple(sample(d) for d in range(0, int(stop), 16)) + (sample(stop),)
    return LineContour2DPlan(
        found=True, at_dead_end=False, bearing_deg=bearing(near), preview_bearing_deg=bearing(far),
        seed_xy=bank.screen_xy(path[0]), target_xy=near, preview_xy=far, reach_px=float(lengths[-1]),
        dist_to_line_px=closest * _SCALE, video_lane=lane,
    )


def coastal_background_shift(
    before: Frame, after: Frame, xy: tuple[float, float],
) -> tuple[float, float] | None:
    """Estimate how the shore moved at a fish's position, including zoom and yaw."""
    if before.shape != after.shape or before.shape[:2] != (720, 1280):
        return None
    def gray(frame: Frame) -> Frame:
        return cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    prev = gray(before)
    mask = np.zeros_like(prev)
    mask[51:319, 12:628] = 255
    mask[:111, :160] = mask[245:, 520:] = mask[102:281, 251:389] = 0
    cv2.circle(mask, (round(xy[0]*0.5), round(xy[1]*0.5)), 66, (0,), -1)
    points = cv2.goodFeaturesToTrack(prev, 110, 0.012, 10, mask=mask)
    if points is None or len(points) < 9:
        return None
    tracked, ok, err = cv2.calcOpticalFlowPyrLK(
        prev, gray(after), points, np.empty_like(points), winSize=(23, 23), maxLevel=3,
    )
    if tracked is None or ok is None or err is None:
        return None
    good = (ok.ravel() > 0) & (err.ravel() < 13)
    if np.count_nonzero(good) < 9:
        return None
    src, dst = points[good].reshape(-1, 2), tracked[good].reshape(-1, 2)
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=250)
    if matrix is None or inliers is None:
        return None
    count = int(inliers.sum())
    if count < max(12, 0.25*len(src)) or not 0.88 <= math.hypot(matrix[0, 0], matrix[0, 1]) <= 1.15:
        return None
    if np.ptp(src[inliers.ravel() > 0], axis=0).max() < 62:
        return None
    x, y = xy
    u, v = matrix @ np.array([x/2, y/2, 1])
    return float(u*2-x), float(v*2-y)


@dataclass
class CoastalSwim:
    """Track motion relative to the scenery, ignoring single-frame direction changes."""
    frame: Frame | None = None
    xy: tuple[float, float] = (0.0, 0.0)
    stamp: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    samples: int = 0

    def observe(self, frame: Frame, x: float, y: float, now: float) -> None:
        dt = now - self.stamp
        shift = (coastal_background_shift(self.frame, frame, self.xy)
                 if self.frame is not None and 0.06 <= dt <= 0.95 else None)
        self.observe_shifted(frame, x, y, now, shift)

    def observe_shifted(
        self, frame: Frame, x: float, y: float, now: float, shift: tuple[float, float] | None,
    ) -> None:
        """Also accept the shore displacement already measured during the walk."""
        dt = now - self.stamp
        old = self.xy
        self.frame, self.xy, self.stamp = frame, (x, y), now
        if shift is not None and 0.06 <= dt <= 0.95:
            vx, vy = (x-old[0]-shift[0])/dt, (y-old[1]-shift[1])/dt
            speed = math.hypot(vx, vy)
            if 15 <= speed <= 200:
                if self.samples and vx*self.vx + vy*self.vy >= 0.45*speed*math.hypot(self.vx, self.vy):
                    self.vx, self.vy = 0.35*self.vx + 0.65*vx, 0.35*self.vy + 0.65*vy
                    self.samples += 1
                else:
                    self.vx, self.vy, self.samples = vx, vy, 1
                return
        self.vx = self.vy = 0.0
        self.samples = 0


@dataclass
class InnerBankRoute:
    """Direction is latched only after a usable plan, for one task run."""

    inward: int = 0  # +1: water left (clockwise), -1: water right
    rejoin_dx: int = 0
    attempts: int = 0
    _realignments: int = field(default=0, init=False, repr=False)
    sightings: BankSightings = field(default_factory=BankSightings, init=False, repr=False, compare=False)
    swim: CoastalSwim = field(default_factory=CoastalSwim, init=False, compare=False, repr=False)
    advance_once: bool = False
    careful_until: float = 0.0
    last_reverse: float = -math.inf

    @property
    def side(self) -> str:
        return "left" if self.inward > 0 else "right" if self.inward < 0 else ""

    def anticipate(self, fishes: list[FishShadow], now: float) -> bool:
        # A fish in the next pool matters before it clears the casting barrier.
        # Brake the sprint through a missed scan. Walking can continue on a clear bank.
        sign = -1 if self.side == "left" else 1
        if any((f.cx-640)*sign >= -65 and 65 <= f.cy < 560 and f.dist_to_player < 570
               and f.peak_contrast >= 32 for f in fishes):
            self.careful_until = now + 1.45
        return now < self.careful_until

    def backstep(self, fish: FishShadow, now: float) -> float:
        if fish.cy < 540 or now - self.last_reverse < 4.0:
            return 0.0
        self.last_reverse = now
        return min(0.74, max(0.32, (fish.cy - 440) / 305 + 0.06))

    def plan(self, water: Frame | None, *, focus_side: bool = False) -> LineContour2DPlan:
        self.rejoin_dx = 0
        if water is None or water.ndim != 2 or not water.size:
            return _LOST
        bank = BankGeometry.build(water, self.side, focus_side=focus_side)
        if bank is None:
            return _LOST
        if bank.steering[_FEET, _X] and not bank.water[_FEET, _X]:
            # Only return across a verified dry strip, checking again each step.
            mainland = np.flatnonzero(bank.steering[_FEET, _X:] == 0)
            if not mainland.size:
                return _LOST
            offset = int(mainland[0]) - 1
            if offset > _OFFSET:
                step = min(36, offset + 10)
                if not np.any(bank.water[_FEET - 2:_FEET + 3, _X:_X + step + 1]):
                    self.inward = bank.inward
                    self.rejoin_dx = bank.inward * step * _SCALE
                return _LOST
        plan = _follow(bank)
        if not plan.found:
            return _LOST
        if plan.bearing_deg * bank.inward < -62 or abs(plan.bearing_deg) > 141:
            # After a cast the camera may face away from the bank. Turn along
            # its directed tangent, without pulling the player onto a spur.
            seed, near = plan.seed_xy, plan.target_xy
            if (not self.inward or self._realignments >= 10 or seed is None or near is None
                    or math.dist(seed, near) < 110):
                return _LOST
            heading = math.degrees(math.atan2(near[0] - seed[0], seed[1] - near[1]))
            self._realignments += 1
            self.advance_once = True
            # Leave the turn-in-place bearing intact when the bank runs
            # parallel to the view but the player is too far from its edge.
            return replace(plan, bearing_deg=heading) if abs(heading) > 34 else plan
        self.inward = bank.inward
        self._realignments = self.attempts = 0
        return plan


def _bridge_sprite(ground: Frame, side: str) -> None:
    """Interpolate a short bulge behind the avatar only between two visible, aligned lips."""
    view = ground if side == "left" else ground[:, ::-1]
    rows = np.r_[214:282:8, 432:469:6]
    samples = view[rows, 468:810] > 0
    if not (samples[:, 0].all() and not samples[:, -1].any()):
        return
    edges = 809 - np.argmax(samples[:, ::-1], axis=1)
    slope, intercept = np.polyfit(rows, edges, 1)
    if (abs(slope) > 0.4 or np.max(np.abs(edges - (slope*rows + intercept))) > 10
            or not 570 <= slope*450 + intercept < 655):
        return
    region = view[282:432, 468:810]
    line = np.arange(282, 432)*slope + intercept
    cols = np.arange(468, 810)
    edge = np.where(region > 0, cols, 0).max(axis=1)
    excess = edge - line
    hidden = (excess > 0) & (excess < 64) & (region[:, 0] > 0)
    if np.count_nonzero(hidden & (excess > 16)) >= 24:
        region[hidden[:, None] & (cols > line[:, None])] = 0


def pond_walking_mask(water: Frame, side: str) -> Frame:
    """Repair sprite-sized bulges in the near bank using its visible edge below the feet."""
    if water.shape != (720, 1280) or side not in ("left", "right"):
        return water
    ground = water.copy()
    _bridge_sprite(ground, side)
    view = ground if side == "left" else ground[:, ::-1]
    rows = np.arange(464, 549, 12)
    samples = view[rows, 478:793] > 0
    valid = samples[:, 0] & ~samples[:, -1]
    if np.count_nonzero(valid) < 5:
        return ground
    rows = rows[valid]
    edges = 792 - np.argmax(samples[valid, ::-1], axis=1)
    slope, intercept = np.polyfit(rows, edges, 1)
    if (abs(slope) > 1.1 or not 520 <= slope*450+intercept < 661
            or np.max(np.abs(rows*slope + intercept - edges)) > 13):
        return ground
    # Only trim the section hidden by the avatar. Leave horizontal banks,
    # paths joining pools and the original cast/land mask untouched.
    area = view[286:456, 478:793]
    cols = np.arange(478, 793)
    edge = np.where(area > 0, cols, 0).max(axis=1)
    line = np.arange(286, 456)*slope + intercept
    bulge = (edge < 744) & (edge > line+10) & (area[:, 0] > 0)
    if np.count_nonzero(bulge) < 20:
        return ground
    limit = np.maximum(line, edge-84)
    view[286:456, 478:793][bulge[:, None] & (cols >= limit[:, None])] = 0
    return ground


def match_on_bank(
    previous: list[FishShadow], visible: list[FishShadow], *, direction: int,
) -> FishShadow | None:
    """Associate a fresh, reachable fish with either member of a passing school.

    Movement along the bank mainly shifts the scene vertically. Do not widen
    the search across the water or accept a jump against the direction of travel.
    """
    for old in previous:
        best = None
        for new in visible:
            if new.is_gold != old.is_gold or (old.cx-640)*(new.cx-640) < 0:
                continue
            dx, dy = new.cx-old.cx, new.cy-old.cy
            dist = math.hypot(dx, dy)
            if dist > 95 and not (
                direction and -35 <= direction * dy <= 255 and abs(dx) <= 180
                and min(old.peak_contrast, new.peak_contrast) >= 35
                and 0.28 * old.area_px <= new.area_px <= 3.5 * old.area_px
            ):
                continue
            if best is None or dist < best[0]:
                best = (dist, new)
        if best is not None:
            return best[1]
    return None
