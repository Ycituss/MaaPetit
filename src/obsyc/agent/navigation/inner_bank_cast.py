"""Choose catching positions along a directed inner bank."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from obsyc.agent.coastal_vision import FishShadow
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_fishing_vision import (
    INLAND_FISH_MAX_DIST_PX, INLAND_LOWER_READY_MAX_DIST_PX, INLAND_READY_MAX_DIST_PX,
    is_fish_separated_by_land_barrier, is_ready_to_cast_inland,
)
from obsyc.agent.navigation.inner_bank import BankGeometry


POND_CAST_OFFSET = 38.0
Point = tuple[int, int]
# Running and braking can move a fish just beyond the acquisition radius.
# The final cast has its own, tighter reach and land checks.
POND_TRACK_DISTANCE = INLAND_FISH_MAX_DIST_PX + 60.0
POND_WALK_PX_PER_SEC = 270.0


@dataclass(frozen=True)
class BankPosition:
    path: tuple[Point, ...]
    keys: tuple[str, ...] = ()
    dx: int = 0
    dy: int = 0

    @property
    def length(self) -> float:
        return math.hypot(self.dx, self.dy)


def _stride(
    path: tuple[Point, ...], water: Frame, *, approach: FishShadow | None = None,
) -> BankPosition:
    """Follow one short arc. Replan on the next frame before rounding a corner."""
    x, y = path[0]
    # A thin false-positive fringe around the avatar must not trap it in place.
    obstacle = cv2.morphologyEx((water > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    free = cv2.distanceTransform(1 - obstacle, cv2.DIST_L2, 3)
    margin = min(14.0 if approach is not None else 26.0, float(free[y, x]))
    # Fit the first part of the path, not the chord to its far endpoint.
    waypoint = path[-1]
    # The short distance from our feet to the contour isn't a bend in the bank.
    # Including it here can turn a straight backstep into a diagonal toward water.
    ax, ay = path[1] if approach is not None and len(path) > 1 else path[0]
    for i, p in enumerate(path[1:], 1):
        dist = math.dist(p, (x, y))
        if dist >= 132 or (dist >= 65 and any(
            abs((a-ax)*(p[1]-ay) - (b-ay)*(p[0]-ax)) > 34*math.dist((ax, ay), p)
            for a, b in path[1:i]
        )):
            waypoint = p
            break
    tx, ty = waypoint[0]-x, waypoint[1]-y
    best = BankPosition(path)
    error = math.hypot(tx, ty)
    for sx, sy in ((0,-1), (-1,0), (1,0), (0,1), (-1,-1), (1,-1), (-1,1), (1,1)):
        norm = math.hypot(sx, sy)
        reach = min(144, round((tx*sx + ty*sy)/norm))
        for length in range(6, reach + 1, 6):
            dx, dy = round(length*sx/norm), round(length*sy/norm)
            if free[y+dy, x+dx] < margin:
                break
            if approach is not None:
                # A contour can curl inland around a segmentation error. Do not
                # take a stride that makes the cast longer, even at a corner.
                if 2*((approach.cx-x)*dx + (approach.cy-y)*dy) <= dx*dx + dy*dy:
                    continue
            remaining = math.hypot(tx-dx, ty-dy)
            if length >= 36 and remaining < error and free[y+dy, x+dx] >= 14:
                keys = []
                if sy:
                    keys.append("forward" if sy < 0 else "backward")
                if sx:
                    keys.append("left" if sx < 0 else "right")
                best = BankPosition(path, tuple(keys), dx, dy)
                error = remaining
    return best


@dataclass(frozen=True)
class _BankLane:
    origin: Point
    ground: Frame
    points: tuple[Point, ...]
    start: int
    sign: int


def _bank_lane(water: Frame, side: str) -> _BankLane | None:
    """Sample the same dry contour in both directions, with the start fixed at the feet."""
    if side not in ("left", "right") or water.shape != (720, 1280):
        return None
    origin = (640, 450)
    bank = BankGeometry.build(water, side)
    if bank is None:
        return None
    path = bank.trace(origin[1] / 4, POND_CAST_OFFSET)
    if path is None:
        return None
    ground = bank.ground.copy()
    blocked = bank.steering if bank.inward > 0 else bank.steering[:, ::-1]
    ground[cv2.resize(blocked, (1280, 720), interpolation=cv2.INTER_NEAREST) != 0] = 255

    def arc(pts: Frame) -> tuple[Point, ...]:
        pts = bank.visible_arc(pts)
        if not len(pts):
            return ()
        lengths = np.cumsum(np.hypot(*np.diff(pts, axis=0).T))
        end = min(len(pts)-1, int(lengths.searchsorted(100)) + 1)
        return tuple(map(bank.screen_xy, pts[list(range(0, end, 3)) + [end]]))

    forward = arc(path)
    backward = arc(np.roll(path[::-1], 1, axis=0))
    if not forward or not backward:
        return None
    points = backward[:0:-1] + forward
    return _BankLane(origin, ground, points, len(backward)-1, bank.inward)


def _bank_index(
    fish: FishShadow, water: Frame, lane: _BankLane, *,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> int | None:
    """Minimize the tangent component of the cast on the connected shore."""
    points, start, origin, sign = lane.points, lane.start, lane.origin, lane.sign
    # The tangent at our bank supports the inner island. Keep candidate
    # positions on its dry side, even if a spur curves into a clipped pool.
    sx, sy = points[start]
    ahead = points[min(len(points) - 1, start + 9)]
    ux, uy = ahead[0] - sx, ahead[1] - sy
    tolerance = 16 * math.hypot(ux, uy)
    options: list[tuple[float, int]] = []
    for i, (x, y) in enumerate(points):
        # Estimate the tangent over several samples to suppress pixel stairs.
        a, b = points[max(0, i-4)], points[min(len(points)-1, i+4)]
        tx, ty = b[0]-a[0], b[1]-a[1]
        span = math.hypot(tx, ty)
        if span < 32 or not (45 <= x < 1235 and 75 <= y < 660):
            continue
        if sign * ((x - sx) * uy - (y - sy) * ux) > tolerance:
            continue
        fx, fy = fish.cx-x, fish.cy-y
        travel = math.dist(origin, (x, y))
        # Compare shoreline points at the time we could walk to each one.
        # Never extrapolate past the next stride and camera update.
        arrival = min(0.72, travel / POND_WALK_PX_PER_SEC)
        fx += velocity[0]*arrival
        fy += velocity[1]*arrival
        normal = sign * (fx*ty - fy*tx) / span
        along = abs(fx*tx + fy*ty) / span
        if normal < 36 or math.hypot(fx, fy) > 550 or lane.ground[y, x]:
            continue
        # Several segments can have a perpendicular through the same fish.
        # Prefer the short normal, with a slight bias toward less walking.
        score = math.hypot(fx, fy) + 0.22*along + 0.035*travel
        options.append((score, i))
    for _, i in sorted(options):
        if not is_fish_separated_by_land_barrier(fish, water, player_xy=points[i]):
            return i
    return None


def bank_targets(
    eligible: list[FishShadow], water: Frame | None, *, side: str, quality: str, tracking: bool = False,
) -> list[FishShadow]:
    """Choose whom to approach before applying the narrower casting limits.

    The lower school will leave the screen first. A fish swimming away during
    braking stays eligible until it leaves tracking range or crosses a divider.
    """
    if water is None:
        return []
    candidates = []
    for f in eligible:
        if f.dist_to_player > (POND_TRACK_DISTANCE if tracking else INLAND_FISH_MAX_DIST_PX):
            continue
        if not tracking and ((f.cy < 215 and not _close_ahead(f)) or (f.cy < 290 and f.dist_to_player > 475)):
            continue
        if tracking and f.cy < 165:
            continue
        if not is_fish_separated_by_land_barrier(f, water):
            candidates.append(f)
    return order_along_bank(candidates, water, side, quality=quality)


def order_along_bank(
    candidates: list[FishShadow], water: Frame, side: str, *, quality: str,
) -> list[FishShadow]:
    """Visit the earliest casting point in the fixed direction of travel first."""
    if len(candidates) < 2:
        return candidates
    lane = _bank_lane(water, side)
    gold_first = quality == "gold_priority"

    def order(f: FishShadow) -> tuple[bool, float, float]:
        # Increasing contour index is the ORIGINAL patrol direction, including
        # after a reverse step. Project all fish on one shared contour.
        priority = gold_first and not f.is_gold
        if lane is not None:
            index = _bank_index(f, water, lane)
            if index is not None:
                return priority, float(index - lane.start), -f.cy
        return priority, (450 - f.cy)/12, -f.cy

    return sorted(candidates, key=order)


def _close_ahead(fish: FishShadow) -> bool:
    # The low-band restriction for casting from a white line can otherwise
    # reject the fish in front of our feet on every settled frame.
    return fish.cy >= 185 and fish.dist_to_player <= INLAND_READY_MAX_DIST_PX


def bank_cast_in_range(fish: FishShadow, water: Frame) -> bool:
    """A settled, aligned cast still needs an unobstructed landing within reach."""
    if _close_ahead(fish) or (fish.cy >= 300 and fish.dist_to_player <= INLAND_LOWER_READY_MAX_DIST_PX):
        return not is_fish_separated_by_land_barrier(fish, water)
    return is_ready_to_cast_inland(fish, water_mask=water)


def scan_behind(water: Frame, side: str) -> BankPosition | None:
    """Expose the trailing edge of the pond without walking across the divider."""
    lane = _bank_lane(water, side)
    if lane is None:
        return None
    arc = lane.points[:lane.start+1][::-1][:13]
    if len(arc) < 6 or math.dist(arc[0], lane.origin) > 100:
        return None
    # Already at the water's edge: follow the tangent, not a diagonal
    # toward the more inland patrol contour.
    x, y = lane.origin
    path = (lane.origin,) + tuple((x+u-arc[0][0], y+v-arc[0][1]) for u, v in arc[1:])
    step = _stride(path, lane.ground)
    if step.length < 60:
        step = _stride((lane.origin,) + arc, lane.ground)
    return step if step.length >= 60 else None


def bank_position(
    fish: FishShadow, water: Frame, side: str, *,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> BankPosition | None:
    """Project the fish onto the same directed shoreline used for target selection."""
    lane = _bank_lane(water, side)
    if lane is None:
        return None
    points, start, origin, ground = lane.points, lane.start, lane.origin, lane.ground
    i = _bank_index(fish, water, lane, velocity=velocity)
    if i is None:
        return None
    point = points[i]
    if (i < start and abs(fish.cy-origin[1]) <= 60
            and abs(fish.cx-origin[0]) >= 145 and math.dist(origin, points[start]) < 85
            and bank_cast_in_range(fish, water)):
        # At a divider a second normal can lie across the grass strip.
        # Stay on this side when the fish is already abeam.
        return BankPosition((origin, points[start]))
    arc = points[start:i+1] if i >= start else points[i:start+1][::-1]
    path = (origin,) + arc
    if abs(i-start) <= 7 and bank_cast_in_range(fish, water):
        xy = (fish.cx, fish.cy)
        if (abs(i-start) <= 3 and math.dist(origin, point) < 85) or math.dist(origin, xy) - math.dist(point, xy) < 10:
            return BankPosition(path)
    return _stride(path, ground, approach=fish)
