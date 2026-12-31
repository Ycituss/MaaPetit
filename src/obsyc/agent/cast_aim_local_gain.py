"""Optional local input-mapping table for the independent cast-aim entry.

The table stores absolute ``mouse counts / screen pixel`` values at measured
screen positions.  It is intentionally separate from the legacy flick cache and
from the new entry's global gain cache.  An absent, malformed, or low-coverage
table (fewer than two distinct measured points) simply disables local gain and
lets the new entry use its own global gain.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

from obsyc.agent.cast_aim_calibration import CAST_AIM_GAIN_MAX, CAST_AIM_GAIN_MIN

CACHE_VERSION = 1
OBSERVER_VERSION = "cast_reticle_v1"
MAX_QUERY_RADIUS_PX = 320.0
MIN_LOCAL_POINTS = 2


@dataclass(frozen=True)
class LocalGainPoint:
    x: float
    y: float
    mouse_per_screen_px_x: float
    mouse_per_screen_px_y: float
    confidence: float = 1.0
    samples: int = 1


def builtin_local_gain_points(
    mode: str, content_size: tuple[int, int] | None
) -> tuple[LocalGainPoint, ...]:
    """Convert the shipped default rows into the table's point type."""
    from obsyc.agent.cast_aim_defaults import default_local_points

    result: list[LocalGainPoint] = []
    for row in default_local_points(mode, content_size):
        try:
            x, y, gx, gy, confidence, samples = row
            result.append(LocalGainPoint(x, y, gx, gy, confidence, int(samples)))
        except (TypeError, ValueError):
            return ()
    return tuple(result)


def query_local_points(
    points: Sequence[LocalGainPoint], x: float, y: float
) -> tuple[float, float] | None:
    """Inverse-distance local gain query shared by the file table and built-in defaults."""
    if not points:
        return None
    nearest = sorted(
        ((math.hypot(p.x - x, p.y - y), p) for p in points),
        key=lambda item: item[0],
    )[:4]
    if not nearest or nearest[0][0] > MAX_QUERY_RADIUS_PX:
        return None
    weights: list[float] = []
    gx = gy = 0.0
    for distance, point in nearest:
        weight = (1.0 / (distance + 8.0)) * max(0.05, point.confidence)
        weights.append(weight)
        gx += point.mouse_per_screen_px_x * weight
        gy += point.mouse_per_screen_px_y * weight
    total = sum(weights)
    if total <= 0.0:
        return None
    return (gx / total, gy / total)


class CastAimLocalGainTable:
    """Atomic local-gain table with inverse-distance interpolation."""

    def __init__(
        self,
        mode: str,
        content_size: tuple[int, int],
        *,
        path: Path | None = None,
    ) -> None:
        if mode not in ("coastal", "pond"):
            raise ValueError(f"Unsupported local-gain mode: {mode}")
        width, height = content_size
        if width <= 0 or height <= 0:
            raise ValueError("local-gain content size must be positive")
        self.mode = mode
        self.content_size = (int(width), int(height))
        self.path = Path(path) if path is not None else None
        self._points: tuple[LocalGainPoint, ...] = ()

    @property
    def points(self) -> tuple[LocalGainPoint, ...]:
        return self._points

    def load(self) -> bool:
        self._points = ()
        if self.path is None:
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            if data.get("version") != CACHE_VERSION:
                return False
            if data.get("observer") != OBSERVER_VERSION:
                return False
            if data.get("mode") not in (None, self.mode):
                return False
            if data.get("content_size") not in (None, list(self.content_size)):
                return False
            raw_points = data.get("points")
            if not isinstance(raw_points, list) or not raw_points:
                return False
            points: list[LocalGainPoint] = []
            for raw in raw_points:
                if not isinstance(raw, dict):
                    return False
                x, y = float(raw["x"]), float(raw["y"])
                gx, gy = float(raw["mouse_per_screen_px_x"]), float(raw["mouse_per_screen_px_y"])
                if not (0.0 <= x <= 1280.0 and 0.0 <= y <= 720.0):
                    return False
                if not (
                    CAST_AIM_GAIN_MIN <= gx <= CAST_AIM_GAIN_MAX
                    and CAST_AIM_GAIN_MIN <= gy <= CAST_AIM_GAIN_MAX
                ):
                    return False
                samples = int(raw.get("samples", 1))
                if samples < 1:
                    return False
                confidence = float(raw.get("confidence", 1.0))
                if not (0.0 <= confidence <= 1.0):
                    return False
                points.append(LocalGainPoint(x, y, gx, gy, confidence, samples))
            if len(points) < MIN_LOCAL_POINTS:
                self._points = ()
                return False
            self._points = tuple(points)
            return True
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            self._points = ()
            return False

    def query(self, x: float, y: float) -> tuple[float, float] | None:
        """Return local gain at (x,y), or None outside the calibrated support."""
        return query_local_points(self._points, x, y)

    def save(self, points: tuple[LocalGainPoint, ...]) -> bool:
        if self.path is None or len(points) < MIN_LOCAL_POINTS:
            return False
        for point in points:
            if not (0.0 <= point.x <= 1280.0 and 0.0 <= point.y <= 720.0):
                return False
            if not (
                CAST_AIM_GAIN_MIN <= point.mouse_per_screen_px_x <= CAST_AIM_GAIN_MAX
                and CAST_AIM_GAIN_MIN <= point.mouse_per_screen_px_y <= CAST_AIM_GAIN_MAX
            ):
                return False
            if not (0.0 <= point.confidence <= 1.0) or point.samples < 1:
                return False
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False,
            ) as stream:
                tmp = Path(stream.name)
                json.dump(
                    {
                        "version": CACHE_VERSION,
                        "observer": OBSERVER_VERSION,
                        "mode": self.mode,
                        "content_size": list(self.content_size),
                        "points": [
                            {
                                "x": p.x,
                                "y": p.y,
                                "mouse_per_screen_px_x": p.mouse_per_screen_px_x,
                                "mouse_per_screen_px_y": p.mouse_per_screen_px_y,
                                "confidence": p.confidence,
                                "samples": p.samples,
                            }
                            for p in points
                        ],
                    },
                    stream,
                    allow_nan=False,
                )
            os.replace(tmp, self.path)
            tmp = None
            self._points = tuple(points)
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
