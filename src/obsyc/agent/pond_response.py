"""Session-local feedback for pond flicks, in normalized recognition pixels."""
from __future__ import annotations

from collections import deque
import math
from statistics import median


class PondResponse:
    """Learn from ordinary casts only. Never issue a test input on a locked fish."""

    def __init__(self) -> None:
        # Timing reacts quickly. Geometry and input response need a wider
        # range of samples from different parts of the screen.
        self.latencies: deque[float] = deque(maxlen=5)
        self.locks: deque[tuple[float, bool]] = deque(maxlen=16)
        self.axes: tuple[deque[tuple[float, float]], ...] = (deque(maxlen=16), deque(maxlen=16))

    def delay(self, fallback: float) -> float:
        return median(self.latencies) if self.latencies else fallback

    def record_lock(self, offset: tuple[float, float], hit: bool) -> None:
        # Count only isolated same-fish observations. Measure the ring relative
        # to the real center, never relative to a commanded interception point.
        self.locks.append((math.hypot(*offset), hit))

    def margin(self) -> float:
        # A miss inside an old hit radius invalidates that radius. Never assume
        # that a white line extends beyond a distance actually seen to lock.
        miss = min((r for r, hit in self.locks if not hit), default=math.inf)
        return max((r for r, hit in self.locks if hit and r < miss), default=0.0)

    def observe_axis(self, axis: int, packet: float, units: int, pixels: float) -> None:
        # Same signal floor as the flick servo. Units are per axis, packet
        # length is the vector actually sent per event, not total sweep length.
        if abs(units) < 60 or abs(pixels) < 12 or units * pixels <= 0 or packet <= 0:
            return
        gain = units / pixels
        if math.isfinite(gain) and math.isfinite(packet):
            self.axes[axis].append((packet, gain))

    def _curve(self, axis: int) -> tuple[float, float, float, float] | None:
        points = sorted(self.axes[axis])
        cuts = [i for i in range(2, len(points) - 1) if points[i - 1][0] != points[i][0]]
        if not cuts:
            return None
        split = min(cuts, key=lambda i: abs(i * 2 - len(points)))
        slow, fast = points[:split], points[split:]
        # Both speeds need independent support. Overlapping response ranges
        # are equally compatible with a linear device plus measurement noise.
        if min(g for _, g in slow) <= max(g for _, g in fast):
            return None
        lo, hi = median(p for p, _ in slow), median(p for p, _ in fast)
        a, b = median(g for _, g in slow), median(g for _, g in fast)
        return lo, hi, a, b

    def command(
        self, x: float, y: float, gx: float, gy: float, budget: int,
    ) -> tuple[int, int] | None:
        """Invert response at the actual per-event magnitude, including split boundaries."""
        curves = self._curve(0), self._curve(1)
        if not any(curves):
            return None

        def units(axis: int, packet: float, default: float) -> float:
            curve = curves[axis]
            if curve is None:
                return default
            lo, hi, a, b = curve
            weight = max(0.0, min(1.0, (packet - lo) / (hi - lo)))
            return a + weight * (b - a)

        # For each possible split count, the required input decreases as
        # packet size increases. Solve the monotone equation to sub-count
        # precision and keep only a solution using that exact split count.
        for count in range(1, budget + 1):
            low, high = 0.0, math.hypot(460, 260)
            while (high - low) * count > 0.25:
                mid = (low + high) / 2
                if math.hypot(x * units(0, mid, gx), y * units(1, mid, gy)) > mid * count:
                    low = mid
                else:
                    high = mid
            dx, dy = round(x * units(0, high, gx)), round(y * units(1, high, gy))
            if max(1, math.ceil(abs(dx) / 460), math.ceil(abs(dy) / 260)) == count:
                return dx, dy
        return None
