"""Reachable-area model and route planner for the independent cast reticle.

The calibration measures the reticle's outer fan and records an inner anchor.
Both are needed: the reachable area is an annular fan, not the convex hull of
its outer points.  A general ellipse is fitted to the measured outer
endpoints when enough non-degenerate boundary points exist; the convex fan
remains the fallback when the fit is unavailable.  A straight reticle move
between two reachable targets can cross the unreachable centre hole, so the
aim servo asks this module for a shortest safe waypoint instead of always
aiming straight at the fish.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import heapq
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable

import numpy as np

from obsyc.agent.cast_aim_defaults import ContentSize, default_reach_spec

REACH_CACHE_VERSION = 1
REACH_CACHE_KIND = "reticle_reach_v1"
GRID_STEP_PX = 12.0
GRID_MARGIN_PX = 2.0

ELLIPSE_MIN_POINTS = 5
ELLIPSE_MIN_AXIS_PX = 8.0
ELLIPSE_MAX_ASPECT = 5.0
ELLIPSE_MAX_RESIDUAL = 0.25
ELLIPSE_EPSILON = 1e-9

Point = tuple[float, float]
Endpoint = tuple[str, float, float]


@dataclass(frozen=True)
class ReachEllipse:
    """Outer reach boundary fitted in screen pixels.

    ``angle`` rotates the ``radius_x`` semi-axis (the major axis) from the
    screen x-axis.  Points are classified by their normalized radius, so the
    model handles rotated fans without converting the anchors.
    """

    center: Point
    radius_x: float
    radius_y: float
    angle: float

    def normalized_radius(self, x: float, y: float) -> float:
        dx = x - self.center[0]
        dy = y - self.center[1]
        cos_a, sin_a = math.cos(self.angle), math.sin(self.angle)
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a
        return math.hypot(u / self.radius_x, v / self.radius_y)

    def contains(self, x: float, y: float, *, margin: float = 0.0) -> bool:
        radius = self.normalized_radius(x, y)
        if margin <= 0.0:
            return radius <= 1.0 + ELLIPSE_EPSILON
        # A radial inset by at least `margin` pixels; conservative at the
        # minor-axis ends and never pushes the boundary outward.
        inset = max(1.0 - margin / min(self.radius_x, self.radius_y), 0.0)
        return radius <= inset + ELLIPSE_EPSILON


def fit_reach_ellipse(endpoints: Iterable[Point]) -> ReachEllipse | None:
    """Fit a general conic ellipse to measured outer boundary points.

    Returns ``None`` for too few/duplicate points, a non-elliptic conic, a
    numerically degenerate solution, an implausible axis ratio, or a fit whose
    measured endpoints do not actually lie on the ellipse.  Callers then keep
    the convex-fan model.
    """
    samples = [(float(x), float(y)) for x, y in endpoints]
    if len(samples) < ELLIPSE_MIN_POINTS or len(set(samples)) < ELLIPSE_MIN_POINTS:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in samples):
        return None
    mean_x = sum(x for x, _ in samples) / len(samples)
    mean_y = sum(y for _, y in samples) / len(samples)
    scale = max(math.hypot(x - mean_x, y - mean_y) for x, y in samples)
    if not math.isfinite(scale) or scale <= 0.0:
        return None
    design = np.array(
        [
            [
                ((x - mean_x) / scale) ** 2,
                ((x - mean_x) / scale) * ((y - mean_y) / scale),
                ((y - mean_y) / scale) ** 2,
                (x - mean_x) / scale,
                (y - mean_y) / scale,
                1.0,
            ]
            for x, y in samples
        ],
        dtype=np.float64,
    )
    try:
        _u, singular, vt = np.linalg.svd(design)
    except np.linalg.LinAlgError:
        return None
    if singular.size == 0 or not np.isfinite(singular).all() or float(singular[0]) <= 0.0:
        return None
    coefficients = vt[-1]
    if not np.isfinite(coefficients).all():
        return None
    a, b, c, d, e, f = (float(value) for value in coefficients)
    quad = np.array([[a, b / 2.0], [b / 2.0, c]], dtype=np.float64)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(quad)
    except np.linalg.LinAlgError:
        return None
    lam_low, lam_high = float(eigenvalues[0]), float(eigenvalues[1])
    if not (math.isfinite(lam_low) and math.isfinite(lam_high)):
        return None
    if lam_low * lam_high <= 0.0:
        return None
    try:
        center_norm = np.linalg.solve(quad * 2.0, np.array([-d, -e], dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    center_x_n, center_y_n = float(center_norm[0]), float(center_norm[1])
    if not (math.isfinite(center_x_n) and math.isfinite(center_y_n)):
        return None
    constant = float(center_norm @ quad @ center_norm) - f
    ratios = (constant / lam_low, constant / lam_high)
    if not all(math.isfinite(ratio) and ratio > 0.0 for ratio in ratios):
        return None
    axes = (math.sqrt(ratios[0]), math.sqrt(ratios[1]))
    major_index = 0 if axes[0] >= axes[1] else 1
    major_vector = eigenvectors[:, major_index]
    angle = math.atan2(float(major_vector[1]), float(major_vector[0])) % math.pi
    major_axis_px = axes[major_index] * scale
    minor_axis_px = axes[1 - major_index] * scale
    if not (math.isfinite(major_axis_px) and math.isfinite(minor_axis_px)):
        return None
    if minor_axis_px < ELLIPSE_MIN_AXIS_PX:
        return None
    if major_axis_px / minor_axis_px > ELLIPSE_MAX_ASPECT:
        return None
    ellipse = ReachEllipse(
        center=(mean_x + center_x_n * scale, mean_y + center_y_n * scale),
        radius_x=major_axis_px,
        radius_y=minor_axis_px,
        angle=angle,
    )
    for x, y in samples:
        if abs(ellipse.normalized_radius(x, y) - 1.0) > ELLIPSE_MAX_RESIDUAL:
            return None
    return ellipse


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("reach map coordinates must be numeric")
    return float(value)


def _convex_hull(points: Iterable[Point]) -> tuple[Point, ...]:
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 1:
        return tuple(pts)

    def cross(origin: Point, a: Point, b: Point) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[Point] = []
    for point in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[Point] = []
    for point in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


@dataclass(frozen=True)
class CastAimReachMap:
    mode: str
    content_size: ContentSize
    player_center: Point
    anchor: Point
    endpoints: tuple[Endpoint, ...]
    source: str = "measured"

    @cached_property
    def hull(self) -> tuple[Point, ...]:
        return _convex_hull((x, y) for _name, x, y in self.endpoints)

    @cached_property
    def inner_radius(self) -> float:
        return math.hypot(self.anchor[0] - self.player_center[0], self.anchor[1] - self.player_center[1])

    @cached_property
    def ellipse(self) -> ReachEllipse | None:
        """Fitted outer boundary, or ``None`` to use the convex-fan fallback."""
        ellipse = fit_reach_ellipse((x, y) for _name, x, y in self.endpoints)
        if ellipse is None:
            return None
        width, height = self.content_size
        if not (0.0 <= ellipse.center[0] <= width and 0.0 <= ellipse.center[1] <= height):
            return None
        # The unreachable hole is anchored at the player centre and its edge
        # passes through the calibration anchor; both must stay in the outer
        # boundary for the annular model to make sense.
        if ellipse.normalized_radius(*self.player_center) > 1.0 + ELLIPSE_EPSILON:
            return None
        if ellipse.normalized_radius(*self.anchor) > 1.0 + ELLIPSE_EPSILON:
            return None
        return ellipse

    @property
    def outer_model(self) -> str:
        return "ellipse" if self.ellipse is not None else "fan"

    @property
    def valid(self) -> bool:
        return len(self.hull) >= 3 and self.inner_radius >= 1.0

    def _inside_polygon(self, x: float, y: float, *, margin: float = 0.0) -> bool:
        hull = self.hull
        if len(hull) < 3:
            return False
        for index, (ax, ay) in enumerate(hull):
            bx, by = hull[(index + 1) % len(hull)]
            edge = math.hypot(bx - ax, by - ay)
            if edge <= 0.0:
                continue
            cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
            if cross < -1e-6:
                return False
            if margin > 0.0 and cross / edge < margin:
                return False
        return True

    def is_reachable(
        self,
        x: float,
        y: float,
        *,
        inner_margin: float = 0.0,
        outer_margin: float = 0.0,
    ) -> bool:
        """Inside the outer reach boundary and outside the unreachable inner hole."""
        if not self.valid:
            return False
        if math.hypot(x - self.player_center[0], y - self.player_center[1]) < self.inner_radius + inner_margin:
            return False
        ellipse = self.ellipse
        if ellipse is not None:
            return ellipse.contains(x, y, margin=outer_margin)
        return self._inside_polygon(x, y, margin=outer_margin)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": REACH_CACHE_VERSION,
            "kind": REACH_CACHE_KIND,
            "mode": self.mode,
            "content_size": list(self.content_size),
            "player_center": list(self.player_center),
            "anchor": list(self.anchor),
            "endpoints": [[name, x, y] for name, x, y in self.endpoints],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: object) -> CastAimReachMap | None:
        if not isinstance(raw, dict):
            return None
        try:
            if raw.get("version") != REACH_CACHE_VERSION or raw.get("kind") != REACH_CACHE_KIND:
                return None
            mode = raw.get("mode")
            if not isinstance(mode, str) or mode not in ("coastal", "pond"):
                return None
            size = raw.get("content_size")
            if not isinstance(size, list) or len(size) != 2:
                return None
            content_size = (int(_number(size[0])), int(_number(size[1])))
            pc = raw.get("player_center")
            anchor = raw.get("anchor")
            if not (isinstance(pc, list) and len(pc) == 2 and isinstance(anchor, list) and len(anchor) == 2):
                return None
            player_center = (_number(pc[0]), _number(pc[1]))
            anchor_xy = (_number(anchor[0]), _number(anchor[1]))
            raw_endpoints = raw.get("endpoints")
            if not isinstance(raw_endpoints, list):
                return None
            endpoints: list[Endpoint] = []
            for item in raw_endpoints:
                if not isinstance(item, list) or len(item) != 3:
                    return None
                endpoints.append((str(item[0]), _number(item[1]), _number(item[2])))
            result = cls(
                mode=mode,
                content_size=content_size,
                player_center=player_center,
                anchor=anchor_xy,
                endpoints=tuple(endpoints),
                source=str(raw.get("source") or "measured"),
            )
            if not result.valid:
                return None
            if not (0 <= anchor_xy[0] <= content_size[0] and 0 <= anchor_xy[1] <= content_size[1]):
                return None
            for _name, x, y in result.endpoints:
                if not (0 <= x <= content_size[0] and 0 <= y <= content_size[1]):
                    return None
            return result
        except (TypeError, ValueError, RecursionError):
            return None


def default_reach(mode: str, content_size: tuple[int, int] | None) -> CastAimReachMap | None:
    if content_size is None:
        return None
    spec = default_reach_spec(mode, content_size)
    if spec is None:
        return None
    try:
        pc = spec.get("player_center")
        anchor = spec.get("anchor")
        raw_endpoints = spec.get("endpoints")
        if not (isinstance(pc, tuple) and len(pc) == 2 and isinstance(anchor, tuple) and len(anchor) == 2):
            return None
        if not isinstance(raw_endpoints, tuple):
            return None
        endpoints: list[Endpoint] = []
        for item in raw_endpoints:
            if not isinstance(item, tuple) or len(item) != 3:
                return None
            endpoints.append((str(item[0]), _number(item[1]), _number(item[2])))
        return CastAimReachMap(
            mode=mode,
            content_size=content_size,
            player_center=(_number(pc[0]), _number(pc[1])),
            anchor=(_number(anchor[0]), _number(anchor[1])),
            endpoints=tuple(endpoints),
            source=str(spec.get("source") or "builtin"),
        )
    except (TypeError, ValueError, KeyError):
        return None


def reach_from_calibration(
    mode: str,
    content_size: tuple[int, int],
    anchor: Point | None,
    endpoints: Iterable[Endpoint],
    *,
    player_center: Point = (640.0, 420.0),
    source: str = "measured",
) -> CastAimReachMap | None:
    if anchor is None:
        return None
    try:
        result = CastAimReachMap(
            mode=mode,
            content_size=content_size,
            player_center=player_center,
            anchor=(float(anchor[0]), float(anchor[1])),
            endpoints=tuple((str(n), float(x), float(y)) for n, x, y in endpoints),
            source=source,
        )
        return result if result.valid else None
    except (TypeError, ValueError):
        return None


class CastAimReachStore:
    def __init__(self, mode: str, content_size: tuple[int, int], *, path: Path | None = None) -> None:
        if mode not in ("coastal", "pond"):
            raise ValueError(f"Unsupported cast-aim reach mode: {mode}")
        width, height = content_size
        if width <= 0 or height <= 0:
            raise ValueError("cast-aim content size must be positive")
        self.mode = mode
        self.content_size = (int(width), int(height))
        if path is None:
            from obsyc.agent.runtime_paths import data_directory
            from obsyc.paths import app_root

            path = (
                data_directory(app_root())
                / "config"
                / "cast_aim_v2"
                / f"reach-{mode}-{int(width)}x{int(height)}.json"
            )
        self.path = Path(path)

    def load(self) -> CastAimReachMap | None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        result = CastAimReachMap.from_dict(raw)
        if result is None:
            return None
        if result.mode != self.mode or result.content_size != self.content_size:
            return None
        return result

    def save(self, reach: CastAimReachMap) -> bool:
        if reach.mode != self.mode or reach.content_size != self.content_size or not reach.valid:
            return False
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(reach.to_dict(), stream, ensure_ascii=False, allow_nan=False)
            os.replace(tmp, self.path)
            tmp = None
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


class CastAimPathPlanner:
    """Shortest safe path on a coarse grid inside the calibrated reachable fan."""

    def __init__(self, reach: CastAimReachMap, *, step_px: float = GRID_STEP_PX) -> None:
        self.reach = reach
        self.step_px = max(6.0, float(step_px))

    def _walkable(self, x: float, y: float) -> bool:
        return self.reach.is_reachable(x, y, inner_margin=GRID_MARGIN_PX, outer_margin=GRID_MARGIN_PX)

    def _segment_safe(self, a: Point, b: Point) -> bool:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        samples = max(2, int(length / 4.0) + 1)
        for index in range(samples + 1):
            t = index / samples
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            if not self.reach.is_reachable(x, y, inner_margin=1.0, outer_margin=0.0):
                return False
        return True

    def _nearest_cell(self, x: float, y: float, *, max_rings: int = 14) -> tuple[int, int] | None:
        step = self.step_px
        width, height = self.reach.content_size
        nx = int(width // step) + 1
        ny = int(height // step) + 1
        cx, cy = int(round(x / step)), int(round(y / step))
        cx, cy = max(0, min(nx - 1, cx)), max(0, min(ny - 1, cy))
        best: tuple[float, int, int] | None = None
        for ring in range(max_rings + 1):
            for j in range(cy - ring, cy + ring + 1):
                for i in range(cx - ring, cx + ring + 1):
                    if max(abs(i - cx), abs(j - cy)) != ring:
                        continue
                    if not (0 <= i < nx and 0 <= j < ny):
                        continue
                    wx, wy = i * step, j * step
                    if not self._walkable(wx, wy):
                        continue
                    distance = math.hypot(wx - x, wy - y)
                    if best is None or distance < best[0]:
                        best = (distance, i, j)
            if best is not None:
                return best[1], best[2]
        return None

    def _astar(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        step = self.step_px
        width, height = self.reach.content_size
        nx = int(width // step) + 1
        ny = int(height // step) + 1

        def heuristic(cell: tuple[int, int]) -> float:
            dx, dy = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
            return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)

        open_heap: list[tuple[float, float, tuple[int, int]]] = [(heuristic(start), 0.0, start)]
        best_cost: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()
        neighbours = (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        )
        while open_heap:
            _f, cost, cell = heapq.heappop(open_heap)
            if cell in closed:
                continue
            if cell == goal:
                path = [cell]
                while cell in came_from:
                    cell = came_from[cell]
                    path.append(cell)
                return list(reversed(path))
            closed.add(cell)
            for dx, dy in neighbours:
                nxt = (cell[0] + dx, cell[1] + dy)
                if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny) or nxt in closed:
                    continue
                if dx and dy:
                    if not self._walkable((cell[0] + dx) * step, cell[1] * step) or not self._walkable(
                        cell[0] * step, (cell[1] + dy) * step
                    ):
                        continue
                if not self._walkable(nxt[0] * step, nxt[1] * step):
                    continue
                new_cost = cost + (math.sqrt(2.0) if dx and dy else 1.0)
                if new_cost >= best_cost.get(nxt, math.inf):
                    continue
                best_cost[nxt] = new_cost
                came_from[nxt] = cell
                heapq.heappush(open_heap, (new_cost + heuristic(nxt), new_cost, nxt))
        return None

    def next_waypoint(self, start: Point, goal: Point) -> Point | None:
        """Return the next aim point, or `None` when the old direct move is safe."""
        reach = self.reach
        if not reach.valid:
            return None
        if not reach.is_reachable(start[0], start[1], inner_margin=0.0) or not reach.is_reachable(
            goal[0], goal[1], inner_margin=0.0
        ):
            return None
        if self._segment_safe(start, goal):
            return goal
        start_cell = self._nearest_cell(start[0], start[1])
        goal_cell = self._nearest_cell(goal[0], goal[1])
        if start_cell is None or goal_cell is None:
            return None
        path = self._astar(start_cell, goal_cell)
        if path is None or len(path) <= 1:
            return None
        step = self.step_px
        points = [(cell[0] * step, cell[1] * step) for cell in path]
        # String-pull: choose the farthest path point visible from the current
        # reticle.  It keeps the route on the safe side of the inner hole.
        chosen = points[1]
        for point in reversed(points[1:]):
            if self._segment_safe(start, point):
                chosen = point
                break
        if math.hypot(chosen[0] - goal_cell[0] * step, chosen[1] - goal_cell[1] * step) <= 0.01:
            if self._segment_safe(chosen, goal):
                return goal
        return chosen

    def route(self, start: Point, goal: Point) -> tuple[Point, bool]:
        """Return `(aim_point, detoured)` for logging/diagnostics and servo use."""
        waypoint = self.next_waypoint(start, goal)
        if waypoint is None:
            return goal, False
        return waypoint, math.hypot(waypoint[0] - goal[0], waypoint[1] - goal[1]) > 1.0
