"""Per-cast pond bite search and diagnostics. No frames are retained."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from time import perf_counter

from obsyc.agent.fishing_vision import BITE_SEARCH_ROI, BiteHit, FishingVision, ReelResult
from obsyc.agent.img_types import Frame
from obsyc.agent.protocols import FishingVisionProtocol


# Recheck the full area even with a plausible but stale cast target. Schedule
# from the sampled frame, not from completion of the expensive full scan.
_FULL_SCAN_INTERVAL_S = 0.20
_RESERVOIR_CAP = 256


def _local_roi(center: tuple[int, int]) -> tuple[int, int, int, int] | None:
    x, y = center
    left, top, w, h = BITE_SEARCH_ROI
    if not (left <= x < left + w and top <= y < top + h):
        return None
    # The hook floats above the bobber. Never search outside the original ROI.
    x0, y0 = max(left, x - 120), max(top, y - 160)
    return x0, y0, min(left + w, x + 120) - x0, min(top + h, y + 80) - y0


def _percentiles(samples: list[float]) -> str:
    if not samples:
        return "-"
    values = sorted(samples)
    n = len(values)
    return f"{values[(n - 1) // 2] * 1000:.1f}/{values[(95 * n - 1) // 100] * 1000:.1f}ms"


@dataclass
class _Reservoir:
    """Fixed-capacity sample reservoir with a private RNG (never touches global random)."""

    cap: int = _RESERVOIR_CAP
    count: int = 0
    samples: list[float] = field(default_factory=list)
    _rng: random.Random | None = None

    def add(self, value: float) -> None:
        if not math.isfinite(value) or value < 0.0:
            return
        self.count += 1
        if len(self.samples) < self.cap:
            self.samples.append(value)
            return
        if self._rng is None:
            self._rng = random.Random()
        idx = self._rng.randrange(self.count)
        if idx < self.cap:
            self.samples[idx] = value

    def p50_p95(self, *, scale: float = 1.0, digits: int = 1) -> tuple[float, float] | None:
        if not self.samples:
            return None
        values = sorted(self.samples)
        n = len(values)
        return (
            round(values[(n - 1) // 2] * scale, digits),
            round(values[(95 * n - 1) // 100] * scale, digits),
        )


@dataclass
class BiteSessionStats:
    """Session-level pond bite performance aggregator for opt-in task_summary telemetry."""

    fast: bool = False
    casts: int = 0
    frames: int = 0
    local_n: int = 0
    full_n: int = 0
    hit_local: int = 0
    hit_full: int = 0
    reel_n: int = 0
    reel_abn: int = 0
    _intervals: _Reservoir = field(default_factory=_Reservoir)
    _costs: _Reservoir = field(default_factory=_Reservoir)
    _hold_ms: _Reservoir = field(default_factory=_Reservoir)
    _reel_s: _Reservoir = field(default_factory=_Reservoir)

    def record_cast(
        self,
        probe: BiteProbe,
        *,
        reel: ReelResult | None = None,
        reel_s: float | None = None,
    ) -> None:
        self.fast = probe.fast
        self.casts += 1
        self.frames += len(probe._costs)
        self.local_n += probe._local
        self.full_n += probe._full
        if probe._hit_source == "局部":
            self.hit_local += 1
        elif probe._hit_source == "原范围":
            self.hit_full += 1
        for iv in probe._intervals:
            self._intervals.add(iv)
        for cost in probe._costs:
            self._costs.add(cost)
        if reel is not None:
            self.reel_n += 1
            if reel.outcome not in ("caught", "new_catch", "stopped"):
                self.reel_abn += 1
            if probe._hit_at is not None and reel.first_hold_at is not None:
                self._hold_ms.add((reel.first_hold_at - probe._hit_at) * 1000.0)
            if reel_s is not None:
                self._reel_s.add(reel_s)

    def to_telemetry(self) -> dict[str, object] | None:
        if self.casts <= 0:
            return None
        out: dict[str, object] = {
            "fast": self.fast,
            "casts": self.casts,
            "frames": self.frames,
            "local_n": self.local_n,
            "full_n": self.full_n,
            "hit_local": self.hit_local,
            "hit_full": self.hit_full,
        }
        int_pct = self._intervals.p50_p95(scale=1000.0, digits=1)
        if int_pct is not None:
            out["int_p50"], out["int_p95"] = int_pct
        cost_pct = self._costs.p50_p95(scale=1000.0, digits=1)
        if cost_pct is not None:
            out["cost_p50"], out["cost_p95"] = cost_pct
        hold_pct = self._hold_ms.p50_p95(scale=1.0, digits=1)
        if hold_pct is not None:
            out["hold_p50"], out["hold_p95"] = hold_pct
        reel_pct = self._reel_s.p50_p95(scale=1.0, digits=2)
        if reel_pct is not None:
            out["reel_p50"], out["reel_p95"] = reel_pct
        if self.reel_n > 0:
            out["reel_n"] = self.reel_n
            out["reel_abn"] = self.reel_abn
        return out


@dataclass
class BiteProbe:
    fast: bool
    center: tuple[int, int] | None
    session: BiteSessionStats | None = None
    _last_frame: float | None = None
    _next_full: float = 0.0
    _intervals: list[float] = field(default_factory=list)
    _costs: list[float] = field(default_factory=list)
    _local: int = 0
    _full: int = 0
    _hit_at: float | None = None
    _hit_source: str = "无"
    _recorded: bool = False

    def detect(self, vision: FishingVisionProtocol, frame: Frame, sampled_at: float) -> BiteHit | None:
        if self._last_frame is not None:
            self._intervals.append(sampled_at - self._last_frame)
        self._last_frame = sampled_at
        start = perf_counter()
        hit = None
        roi = _local_roi(self.center) if self.fast and self.center is not None else None
        if roi is not None and isinstance(vision, FishingVision):
            self._local += 1
            hit = vision.detect_bite(frame, search_roi=roi)
            if hit is not None:
                self._hit_source = "局部"
        else:
            roi = None
        if hit is None and (roi is None or sampled_at >= self._next_full):
            self._full += 1
            self._next_full = sampled_at + _FULL_SCAN_INTERVAL_S
            hit = vision.detect_bite(frame)
            if hit is not None:
                self._hit_source = "原范围"
        end = perf_counter()
        self._costs.append(end - start)
        if hit is not None:
            self._hit_at = end
        return hit

    def summary(self, cast_idx: int, outcome: str, reel: ReelResult | None = None) -> str:
        text = (
            f"[咬钩性能] 第 {cast_idx} 竿 模式={'快速' if self.fast else '原版'} 帧数={len(self._costs)} "
            f"局部={self._local} 原范围={self._full} 命中={self._hit_source} "
            f"采样间隔P50/P95={_percentiles(self._intervals)} 识别耗时P50/P95={_percentiles(self._costs)} "
            f"结果={outcome}"
        )
        reel_s: float | None = None
        if reel is not None:
            if self._hit_at is not None and reel.first_hold_at is not None:
                reel_s = perf_counter() - reel.first_hold_at
                text += (
                    f" 命中至首次按下={(reel.first_hold_at - self._hit_at) * 1000:.1f}ms"
                    f" 按下至收线结束={reel_s:.2f}s"
                )
            text += f" 收线={reel.outcome} 渔获提示={'有' if reel.toast_detected else '无'}"
        if self.session is not None and not self._recorded:
            self._recorded = True
            self.session.record_cast(self, reel=reel, reel_s=reel_s)
        return text
