"""Controlled input-mapping diagnostic for the independent cast-aim entry.

The diagnostic holds the cast button, positions the reticle at controlled
screen points, sends open-loop probes, and records the observed reticle motion.
It never aims at a fish and attempts the existing safe land-pull cancel before
releasing the button on every non-user failure.  An explicit user stop releases
LMB immediately and sends no further mouse input.  It uses the legacy reticle
detector only as the authoritative observation for this diagnostic; it does not
write the legacy gain cache.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Sequence

from obsyc.agent.bobber_reticle_motion import (
    BobberReticleDetector,
    BobberReticleMotionTracker,
    BobberReticleSample,
)
from obsyc.agent.cast_aim_calibration import CAST_AIM_GAIN_MAX, CAST_AIM_GAIN_MIN
from obsyc.agent.cast_aim_entry import _CastAimReticleServo
from obsyc.agent.cast_aim_local_gain import LocalGainPoint
from obsyc.agent.coastal_vision import (
    CastReticle,
    CoastalAdaptiveTracker,
    _AimEvidence,
    _ExitNeedCancelPull,
    _ReleaseCancelled,
    _execute_cancel_pull,
    _settle_cancelled_release,
    detect_runtime_reticle,
)
from obsyc.agent.fishing_vision import set_left_hold
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import relative_camera
from obsyc.agent.protocols import (
    CoastalVisionProtocol,
    FishingVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)
from obsyc.agent.task_control import TaskStopped


@dataclass(frozen=True)
class MappingSample:
    target_x: float
    target_y: float
    sent_dx: int
    sent_dy: int
    observed_dx: float
    observed_dy: float
    gain_x: float | None
    gain_y: float | None


@dataclass(frozen=True)
class MappingDiagnosticResult:
    samples: tuple[MappingSample, ...]
    points: tuple[LocalGainPoint, ...]
    global_gain_x: float | None
    global_gain_y: float | None
    needs_local: bool
    cancelled: bool
    reason: str = ""
    observer_samples: tuple[BobberReticleSample, ...] = field(default_factory=tuple)
    range_anchor: tuple[float, float] | None = None
    range_endpoints: tuple[tuple[str, float, float], ...] = field(default_factory=tuple)
    local_table_saved: bool = False


_MIN_PROBE_OBSERVED_PX = 4.0


def _safe_gain(sent: int, observed: float) -> float | None:
    if abs(sent) < 20 or abs(observed) < _MIN_PROBE_OBSERVED_PX:
        return None
    magnitude = abs(sent) / abs(observed)
    if sent * observed <= 0 or not (CAST_AIM_GAIN_MIN <= magnitude <= CAST_AIM_GAIN_MAX):
        return None
    return float(magnitude)


def _probe_needs_larger_step(sent: int, observed: float) -> bool:
    """Return True when the axis moved in the commanded direction but too little."""
    if sent == 0 or abs(observed) >= _MIN_PROBE_OBSERVED_PX:
        return False
    return observed == 0.0 or sent * observed > 0.0


def _grow_probe(value: int) -> int:
    if value == 0:
        return 0
    return (1 if value > 0 else -1) * min(240, abs(value) * 2)


def _gain_rejection_reason(sent: int, observed: float) -> str | None:
    if sent == 0:
        return None
    if abs(sent) < 20:
        return "输入量过小"
    if abs(observed) < _MIN_PROBE_OBSERVED_PX:
        return "位移过小"
    if sent * observed <= 0:
        return "方向相反"
    magnitude = abs(sent) / abs(observed)
    if not (CAST_AIM_GAIN_MIN <= magnitude <= CAST_AIM_GAIN_MAX):
        return f"倍率 {magnitude:.2f} 超出范围"
    return None


def _store_gain_y(sent_dy: int, observed_dy: float, vertical_scale: float) -> float | None:
    """Convert a normalized-frame y gain to the pre-viewport store unit."""
    gain = _safe_gain(sent_dy, observed_dy)
    return None if gain is None else gain * float(vertical_scale)


# A local raster search used only while the reticle is completely undetectable.
# The game reticle can blend into red paving/grass, so moving it to a nearby
# contrasting surface is often the only way to recover observation.
_RETICLE_SEARCH_MOVES: tuple[tuple[int, int], ...] = (
    ((-300, 0),) * 8
    + ((300, 0),) * 16
    + ((-300, 0),) * 8
    + ((0, -250),) * 5
    + ((0, 250),) * 10
    + ((0, -250),) * 5
)

# A sweep input can clamp against the reachable boundary and slide along it.
# Judge the boundary by forward progress along the requested direction rather
# than total displacement, otherwise that tangential slide looks like motion.
_RANGE_SWEEP_MIN_PROGRESS_PX = 3.0
_RANGE_SWEEP_STALL_FRAMES = 2
# A ray that never leaves the anchor (for example a downward direction with no
# third-person fan extent) must not be recorded as an outer boundary point.
_RANGE_MIN_ENDPOINT_PX = 8.0


def build_local_points(samples: Iterable[MappingSample]) -> tuple[LocalGainPoint, ...]:
    """Group samples by target point and return median local gain points."""
    grouped: dict[tuple[int, int], list[MappingSample]] = {}
    for sample in samples:
        key = (int(round(sample.target_x)), int(round(sample.target_y)))
        grouped.setdefault(key, []).append(sample)
    points: list[LocalGainPoint] = []
    for (x, y), group in sorted(grouped.items()):
        gx = [
            s.gain_x
            for s in group
            if s.gain_x is not None and CAST_AIM_GAIN_MIN <= s.gain_x <= CAST_AIM_GAIN_MAX
        ]
        gy = [
            s.gain_y
            for s in group
            if s.gain_y is not None and CAST_AIM_GAIN_MIN <= s.gain_y <= CAST_AIM_GAIN_MAX
        ]
        if not gx or not gy:
            continue
        count = min(len(gx), len(gy))
        confidence = min(1.0, count / 5.0)
        points.append(
            LocalGainPoint(
                float(x),
                float(y),
                float(median(gx)),
                float(median(gy)),
                confidence,
                count,
            )
        )
    return tuple(points)


def analyze_samples(samples: Sequence[MappingSample]) -> tuple[float | None, float | None, bool]:
    """Compute a global model and flag a meaningful spatial residual.

    A position-dependent table is only recommended when repeated target points
    differ from the global median by more than 15%.  This is a diagnostic
    heuristic, not a hit-rate promise; callers should inspect the raw samples.
    """
    gx = [
        s.gain_x
        for s in samples
        if s.gain_x is not None and CAST_AIM_GAIN_MIN <= s.gain_x <= CAST_AIM_GAIN_MAX
    ]
    gy = [
        s.gain_y
        for s in samples
        if s.gain_y is not None and CAST_AIM_GAIN_MIN <= s.gain_y <= CAST_AIM_GAIN_MAX
    ]
    if not gx or not gy:
        return None, None, False
    global_x = float(median(gx))
    global_y = float(median(gy))
    points = build_local_points(samples)
    if len(points) < 2:
        return global_x, global_y, False
    spatial = max(
        max(abs(p.mouse_per_screen_px_x / global_x - 1.0), abs(p.mouse_per_screen_px_y / global_y - 1.0))
        for p in points
    )
    return global_x, global_y, spatial > 0.15


class _MappingDiagnosticSession:
    """State and helper operations for one controlled input-mapping diagnostic run."""

    def __init__(
        self,
        runtime: RuntimeProtocol,
        adapter: ForegroundInputProtocol,
        coastal: CoastalVisionProtocol,
        *,
        fishing_vision: FishingVisionProtocol | None,
        target_points: Sequence[tuple[float, float]] | None,
        ocean_side: str,
        step_px: int,
        calibration_mode: str,
        local_table_path: Path | None,
        sleep_s: float,
        navigation_gain: tuple[float, float] | None,
        auto_range: bool,
        cancel_direction: str | None,
        move_fn: Callable[..., object] | None,
        interference_check: Callable[[], bool] | None,
        on_measurement_end: Callable[[], None] | None,
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.coastal = coastal
        self.fishing_vision = fishing_vision
        self.target_points = target_points
        self.ocean_side = ocean_side
        self.step_px = step_px
        self.calibration_mode = calibration_mode
        self.local_table_path = local_table_path
        self.sleep_s = sleep_s
        self.navigation_gain = navigation_gain
        self.auto_range = auto_range
        self.cancel_direction = cancel_direction
        self.move_fn = move_fn
        self.interference_check = interference_check
        self.on_measurement_end = on_measurement_end
        self.move = move_fn or relative_camera
        self.targets = tuple(target_points or ((640.0, 420.0),))
        self.first_frame = self.runtime.capture()
        self.vertical_scale = float(self.runtime.capture_vertical_scale)
        self.viewport = getattr(self.runtime, "frame_viewport", None)
        self.content_size = getattr(self.viewport, "content_size", None)
        self.tracker = CoastalAdaptiveTracker()
        self.servo = _CastAimReticleServo(self.tracker, self.vertical_scale)
        if navigation_gain is not None:
            try:
                gx, gy = float(navigation_gain[0]), float(navigation_gain[1])
            except (TypeError, ValueError):
                gx = gy = 0.0
            if CAST_AIM_GAIN_MIN <= gx <= CAST_AIM_GAIN_MAX and CAST_AIM_GAIN_MIN <= gy <= CAST_AIM_GAIN_MAX:
                self.servo.gain_x = gx
                self.servo.gain_y = gy / self.vertical_scale
                self.servo.calibrated = True
        self.evidence = _AimEvidence(last_frame=self.first_frame)
        self.samples: list[MappingSample] = []
        self.cancelled = False
        self.reason = ""
        self.held = False
        self.range_anchor: tuple[float, float] | None = None
        self.range_endpoints: tuple[tuple[str, float, float], ...] = ()
        self.observer_tracker = BobberReticleMotionTracker(
            BobberReticleDetector(vertical_scale=self.vertical_scale)
        )

    def detect(self, frame: Frame, hint: tuple[int, int] | None = None) -> CastReticle | None:
        return detect_runtime_reticle(self.coastal, self.runtime, frame, hint_xy=hint)

    def observe(self, frame: Frame, ret: CastReticle | None) -> None:
        """Sample the independent observer only when there is an old-reticle hint.

        Running the template observer on every input-response frame made the
        automatic range sweep needlessly expensive (and could fall back to a
        full-frame scan on every miss).  The old reticle gives the observer a
        local crop hint, and sampling is limited to the anchor, boundaries and
        target rounds.
        """
        if ret is None:
            return
        self.observer_tracker.observe(frame, hint_xy=(int(ret.cx), int(ret.cy)))

    def input_guard(self) -> str | None:
        """Check focus and the held left button before sending more input."""
        if self.runtime.stopped:
            return "stopped"
        try:
            self.adapter.check()
        except TaskStopped:
            raise
        except Exception:
            return "stopped" if self.runtime.stopped else "input_lost"
        if self.runtime.stopped:
            return "stopped"
        buttons = getattr(self.adapter, "buttons", None)
        if buttons is not None and 0 not in buttons:
            return "input_lost"
        if self.interference_check is not None and self.interference_check():
            return "user_mouse"
        return None

    def detect_with_retry(self,
        frame: Frame, hint: tuple[int, int] | None = None
    ) -> tuple[Frame, CastReticle | None]:
        ret = self.detect(frame)
        if ret is None and hint is not None:
            ret = self.detect(frame, hint)
        for _ in range(5):
            if ret is not None or self.runtime.stopped:
                break
            self.runtime.sleep(self.sleep_s)
            if self.runtime.stopped:
                break
            frame = self.runtime.capture()
            ret = self.detect(frame, hint)
            self.evidence.last_frame, self.evidence.last_ret = frame, ret
        self.evidence.last_frame, self.evidence.last_ret = frame, ret
        if self.runtime.stopped:
            return frame, None
        return frame, ret

    def search_for_reticle(self,
        moves: Iterable[tuple[int, int]],
    ) -> tuple[CastReticle | None, str]:
        """Move the reticle until it is visible again.

        This is a best-effort recovery for red reticles that blend into red
        paving/grass.  Every attempted position is observed; a stop or input
        failure is reported distinctly so callers can cancel without writing
        a calibration cache.
        """
        for dx, dy in moves:
            guard = self.input_guard()
            if guard is not None:
                return None, guard
            if self.runtime.stopped:
                return None, "stopped"
            if not self.move(self.runtime.controller, dx, dy, humanize=False):
                return None, "stopped" if self.runtime.stopped else "input_lost"
            self.runtime.sleep(self.sleep_s)
            if self.runtime.stopped:
                return None, "stopped"
            frame = self.runtime.capture()
            ret = self.detect(frame)
            if ret is None:
                self.runtime.sleep(self.sleep_s)
                if self.runtime.stopped:
                    return None, "stopped"
                frame = self.runtime.capture()
                ret = self.detect(frame)
            self.evidence.last_frame, self.evidence.last_ret = frame, ret
            if self.runtime.stopped:
                return None, "stopped"
            if ret is not None:
                return ret, "found"
        return None, "reticle_missing"

    def recover_back(self,
        dx: int,
        dy: int,
        hint: tuple[int, int] | None = None,
    ) -> tuple[Frame, CastReticle | None, str]:
        """Undo one probe move and report why recovery did or did not work.

        The caller must not write a cache when the status is ``stopped`` or
        ``input_lost``; "stop" and "no reticle after a successful return" are
        very different outcomes.
        """
        guard = self.input_guard()
        if guard is not None:
            return self.evidence.last_frame, None, guard
        if self.runtime.stopped:
            return self.evidence.last_frame, None, "stopped"
        if not self.move(self.runtime.controller, -dx, -dy, humanize=False):
            status = "stopped" if self.runtime.stopped else "input_lost"
            return self.evidence.last_frame, None, status
        self.runtime.sleep(self.sleep_s)
        if self.runtime.stopped:
            return self.evidence.last_frame, None, "stopped"
        frame, ret = self.detect_with_retry(self.runtime.capture(), hint)
        if self.runtime.stopped:
            return frame, None, "stopped"
        if ret is None:
            searched, search_status = self.search_for_reticle(_RETICLE_SEARCH_MOVES)
            if self.runtime.stopped or search_status == "stopped":
                return self.evidence.last_frame, None, "stopped"
            if search_status == "input_lost":
                return self.evidence.last_frame, None, "input_lost"
            if searched is not None:
                return self.evidence.last_frame, searched, "recovered"
            return frame, None, "reticle_missing"
        return frame, ret, "recovered"

    def probe_direction(self,
        direction_dx: int,
        direction_dy: int,
        target_x: float,
        target_y: float,
    ) -> str:
        """Run one probe, retrying with a larger amplitude when travel is tiny.

        Returns ``ok``, ``skip``, ``stop_sampling`` or ``cancelled``.  The
        retries keep the calibration usable for high-DPI/high-sensitivity
        setups where the default 80-count probe would only move 1-3 px and
        would otherwise be rejected by the 4 px minimum.
        """
        probe_dx, probe_dy = direction_dx, direction_dy
        for attempt in range(3):
            guard = self.input_guard()
            if guard is not None:
                self.cancelled, self.reason = True, guard
                return "cancelled"
            frame, before = self.detect_with_retry(self.runtime.capture())
            if before is None:
                if self.runtime.stopped:
                    self.cancelled, self.reason = True, "stopped"
                    return "cancelled"
                self.reason = "reticle_lost"
                self.runtime.log(
                    "采样前准星不可检测，跳过剩余采样点；已收集的样本仍会保存。",
                    detail=True,
                )
                return "stop_sampling"
            if not self.move(
                self.runtime.controller, probe_dx, probe_dy, humanize=False
            ):
                self.cancelled, self.reason = True, "input_lost"
                return "cancelled"
            self.runtime.sleep(self.sleep_s)
            frame = self.runtime.capture()
            expected_after = (
                int(round(before.cx + probe_dx / max(self.servo.gain_x, 1.0))),
                int(round(before.cy + probe_dy / max(self.servo.gain_y, 1.0))),
            )
            frame, after = self.detect_with_retry(frame, expected_after)
            if after is None:
                if self.runtime.stopped:
                    self.cancelled, self.reason = True, "stopped"
                    return "cancelled"
                _, back, recovery = self.recover_back(
                    probe_dx,
                    probe_dy,
                    (int(round(before.cx)), int(round(before.cy))),
                )
                if recovery in ("stopped", "input_lost"):
                    self.cancelled, self.reason = True, recovery
                    return "cancelled"
                if back is None:
                    self.reason = "reticle_missing"
                    self.runtime.log(
                        "采样后准星不可检测且无法原路返回，跳过剩余采样点；"
                        "已收集的样本仍会保存。",
                        detail=True,
                    )
                    return "stop_sampling"
                self.runtime.log(
                    f"采样移动 ({probe_dx},{probe_dy}) 后准星不可检测，"
                    f"已原路返回 ({back.cx:.0f},{back.cy:.0f})，跳过该探针。",
                    detail=True,
                )
                return "skip"
            observed_dx = after.cx - before.cx
            observed_dy = after.cy - before.cy
            underobserved = _probe_needs_larger_step(
                probe_dx, observed_dx
            ) or _probe_needs_larger_step(probe_dy, observed_dy)
            next_dx, next_dy = _grow_probe(probe_dx), _grow_probe(probe_dy)
            retry = (
                underobserved
                and attempt < 2
                and (next_dx != probe_dx or next_dy != probe_dy)
            )
            if not retry:
                gain_x = _safe_gain(probe_dx, observed_dx)
                # Global/local y values are stored before viewport scaling;
                # the production servo divides them again.
                gain_y = _store_gain_y(probe_dy, observed_dy, self.vertical_scale)
                self.samples.append(
                    MappingSample(
                        target_x=target_x,
                        target_y=target_y,
                        sent_dx=probe_dx,
                        sent_dy=probe_dy,
                        observed_dx=observed_dx,
                        observed_dy=observed_dy,
                        gain_x=gain_x,
                        gain_y=gain_y,
                    )
                )
                rejection_x = _gain_rejection_reason(probe_dx, observed_dx)
                rejection_y = _gain_rejection_reason(probe_dy, observed_dy)
                if rejection_x is not None or rejection_y is not None:
                    raw_x = (
                        probe_dx / observed_dx
                        if probe_dx and observed_dx
                        else None
                    )
                    raw_y = (
                        probe_dy / observed_dy * self.vertical_scale
                        if probe_dy and observed_dy
                        else None
                    )
                    shown_x = "未探测" if probe_dx == 0 else f"{raw_x:.2f}" if raw_x is not None else "无"
                    shown_y = "未探测" if probe_dy == 0 else f"{raw_y:.2f}" if raw_y is not None else "无"
                    self.runtime.log(
                        f"探针 ({probe_dx},{probe_dy}) 在 "
                        f"({before.cx:.0f},{before.cy:.0f}) 观测位移 "
                        f"({observed_dx:.1f},{observed_dy:.1f})，原始倍率 "
                        f"X={shown_x} Y={shown_y}；"
                        f"X={rejection_x or ('有效' if probe_dx else '未探测')}，"
                        f"Y={rejection_y or ('有效' if probe_dy else '未探测')}。",
                        detail=True,
                    )
            # Return to the base reticle so the next probe starts from the
            # same controlled position. Do not add this return move as a
            # calibration sample.
            if not self.move(
                self.runtime.controller, -probe_dx, -probe_dy, humanize=False
            ):
                self.cancelled, self.reason = True, "input_lost"
                return "cancelled"
            self.runtime.sleep(self.sleep_s)
            return_frame, return_ret = self.detect_with_retry(
                self.runtime.capture(),
                (int(round(before.cx)), int(round(before.cy))),
            )
            self.evidence.last_frame, self.evidence.last_ret = return_frame, return_ret
            if return_ret is None:
                if self.runtime.stopped:
                    self.cancelled, self.reason = True, "stopped"
                    return "cancelled"
                self.reason = "reticle_lost"
                self.runtime.log(
                    "探针返回基准点后准星不可检测，跳过剩余采样点；"
                    "已收集的样本仍会保存。",
                    detail=True,
                )
                return "stop_sampling"
            if not retry:
                return "ok"
            self.runtime.log(
                f"探针 ({probe_dx},{probe_dy}) 观测位移不足，"
                f"增至 ({next_dx},{next_dy}) 重试。",
                detail=True,
            )
            probe_dx, probe_dy = next_dx, next_dy
        return "ok"

    def close(self) -> None:
        if self.held:
            set_left_hold(self.adapter, False, allow_background=False)
            self.held = False

    def navigate_to(self, tx: float, ty: float, start: CastReticle) -> CastReticle | None:
        current = start
        for _ in range(40):
            guard = self.input_guard()
            if guard is not None:
                self.cancelled, self.reason = True, guard
                return None
            ex, ey = tx - current.cx, ty - current.cy
            if abs(ex) <= 6 and abs(ey) <= 6:
                return current
            dx = int(max(-240, min(240, round(ex * self.servo.gain_x))))
            dy = int(max(-200, min(200, round(ey * self.servo.gain_y))))
            if not self.move(self.runtime.controller, dx, dy, humanize=False):
                self.cancelled, self.reason = True, "input_lost"
                return None
            self.runtime.sleep(self.sleep_s)
            if self.runtime.stopped:
                self.cancelled, self.reason = True, "stopped"
                return None
            frame = self.runtime.capture()
            expected_hint = (
                int(round(current.cx + dx / max(self.servo.gain_x, 1.0))),
                int(round(current.cy + dy / max(self.servo.gain_y, 1.0))),
            )
            current = self.detect(frame)
            if current is None:
                current = self.detect(frame, expected_hint)
            for _ in range(5):
                if current is not None or self.runtime.stopped:
                    break
                self.runtime.sleep(self.sleep_s)
                if self.runtime.stopped:
                    break
                frame = self.runtime.capture()
                current = self.detect(frame, expected_hint)
                self.evidence.last_frame, self.evidence.last_ret = frame, current
            self.evidence.last_frame, self.evidence.last_ret = frame, current
            if self.runtime.stopped:
                self.cancelled, self.reason = True, "stopped"
                return None
            if current is None:
                self.cancelled, self.reason = True, "reticle_lost"
                return None
        if abs(tx - current.cx) <= 6 and abs(ty - current.cy) <= 6:
            return current
        # Never accept a drifted anchor: subsequent endpoints and 55%
        # interior targets would all be relative to the wrong point.
        self.cancelled, self.reason = True, "range_return_not_converged"
        return None

    def sweep_to_boundary(self,
        ux: float, uy: float, start: CastReticle,
    ) -> tuple[CastReticle | None, bool, CastReticle | None]:
        current = start
        boundary: CastReticle | None = None
        no_progress = 0
        edge_boundary = False
        direction_norm = math.hypot(ux, uy)
        unit_x, unit_y = ux / direction_norm, uy / direction_norm
        for _ in range(40):
            guard = self.input_guard()
            if guard is not None:
                self.cancelled, self.reason = True, guard
                return None, False, None
            before = current
            # Keep each relative-move chunk within the controller's
            # MAX_CAMERA_PIXELS / 300-y limit.  The 40-iteration cap is the
            # retry budget for devices with higher real gain; 300 is still
            # a valid single input, unlike a 360/720-y chunk.
            dx, dy = int(round(ux * 300.0)), int(round(uy * 300.0))
            if not self.move(self.runtime.controller, dx, dy, humanize=False):
                self.cancelled, self.reason = True, "input_lost"
                return None, False, None
            self.runtime.sleep(self.sleep_s)
            frame = self.runtime.capture()
            current = self.detect(frame)
            if current is None:
                expected_hint = (
                    int(round(before.cx + dx / max(self.servo.gain_x, 1.0))),
                    int(round(before.cy + dy / max(self.servo.gain_y, 1.0))),
                )
                current = self.detect(frame, expected_hint)
            for _ in range(5):
                if current is not None or self.runtime.stopped:
                    break
                self.runtime.sleep(self.sleep_s)
                if self.runtime.stopped:
                    break
                frame = self.runtime.capture()
                current = self.detect(frame, expected_hint)
                self.evidence.last_frame, self.evidence.last_ret = frame, current
            self.evidence.last_frame, self.evidence.last_ret = frame, current
            if self.runtime.stopped:
                self.cancelled, self.reason = True, "stopped"
                return None, False, None
            if current is None:
                # Losing the reticle while sweeping means this direction
                # went unreachable.  Return along the exact input path first
                # so the real reticle is back on a visible point; treating
                # the last visible frame as the boundary without physically
                # returning would leave the game reticle somewhere else and
                # corrupt every later probe.
                _, back, recovery = self.recover_back(
                    dx,
                    dy,
                    (int(round(before.cx)), int(round(before.cy))),
                )
                if recovery in ("stopped", "input_lost"):
                    self.cancelled, self.reason = True, recovery
                    return None, False, None
                if back is None:
                    self.cancelled, self.reason = True, "reticle_lost"
                    return None, False, None
                self.runtime.log(
                    f"扫描中准星不可见，已原路返回 "
                    f"({back.cx:.0f},{back.cy:.0f})，按可达边界处理。",
                    detail=True,
                )
                boundary = before
                current = back
                self.evidence.last_ret = current
                edge_boundary = True
                break
            vx = current.cx - before.cx
            vy = current.cy - before.cy
            progress = vx * unit_x + vy * unit_y
            if progress < _RANGE_SWEEP_MIN_PROGRESS_PX:
                no_progress += 1
                if no_progress >= _RANGE_SWEEP_STALL_FRAMES:
                    if math.hypot(vx, vy) >= _RANGE_SWEEP_MIN_PROGRESS_PX:
                        self.runtime.log(
                            f"扫描中准星沿边界滑移，前进仅 {progress:.1f}px，"
                            "按可达边界处理。",
                            detail=True,
                        )
                    break
            else:
                no_progress = 0
        # Reaching the iteration cap is not evidence of a boundary: the
        # reticle may still be moving inside the fan (higher real gain
        # means each 180-count input moves less).  Do not publish such an
        # interior point as a range endpoint.
        if no_progress < _RANGE_SWEEP_STALL_FRAMES and not edge_boundary:
            self.cancelled, self.reason = True, "range_boundary_not_found"
            return None, False, None
        return current, True, boundary if boundary is not None else current

    def run(self) -> MappingDiagnosticResult:
        unexpected: BaseException | None = None
        try:
            self.adapter.release()
            self.adapter.check()
            self.held = set_left_hold(self.adapter, True, allow_background=False)
            if not self.held:
                self.cancelled, self.reason = True, "input_lost"
                return _result(
                    self.samples,
                    self.calibration_mode,
                    self.content_size,
                    self.local_table_path,
                    self.cancelled,
                    self.reason,
                    self.observer_tracker.samples,
                )
            # Wait for the first stable reticle frame rather than sampling the
            # camera pan/zoom transition.
            previous: CastReticle | None = None
            anchor_stable = False
            for _ in range(18):
                guard = self.input_guard()
                if guard is not None:
                    self.cancelled = True
                    self.reason = guard
                    break
                frame = self.runtime.capture()
                ret = self.detect(frame)
                self.evidence.last_frame, self.evidence.last_ret = frame, ret
                if ret is not None:
                    if previous is not None and abs(ret.cx - previous.cx) <= 2 and abs(ret.cy - previous.cy) <= 2:
                        anchor_stable = True
                        break
                    previous = ret
                else:
                    # A missing frame must not leave an old "previous" point that
                    # later pairs with a different position and gets accepted as a
                    # stable anchor.
                    previous = None
                self.runtime.sleep(self.sleep_s)
            if not self.cancelled and previous is not None and not anchor_stable:
                previous = None
                ret = None
                self.runtime.log(
                    "初始准星未能连续两帧稳定，放弃该锚点并重新搜索。",
                    detail=True,
                )
            if not self.cancelled and previous is None and self.calibration_mode == "coastal":
                side = -1 if self.ocean_side == "left" else 1
                self.runtime.log(
                    "未找到初始准星，尝试向海面方向搜索有效落点。",
                    detail=True,
                )
                for _ in range(10):
                    guard = self.input_guard()
                    if guard is not None:
                        self.cancelled, self.reason = True, guard
                        break
                    if not self.move(
                        self.runtime.controller, side * 300, 0, humanize=False
                    ):
                        self.cancelled = True
                        self.reason = "stopped" if self.runtime.stopped else "input_lost"
                        break
                    self.runtime.sleep(self.sleep_s)
                    frame = self.runtime.capture()
                    candidate = self.detect(frame)
                    self.evidence.last_frame, self.evidence.last_ret = frame, candidate
                    if candidate is not None:
                        previous = candidate
                        ret = candidate
                        self.runtime.log(
                            f"初始准星已搜索到落点 ({candidate.cx:.0f},{candidate.cy:.0f})，"
                            f"状态 {candidate.state}。",
                            detail=True,
                        )
                        break
            if not self.cancelled and previous is None:
                self.runtime.log(
                    "初始准星仍未找到，移动准星搜索可检测位置。",
                    detail=True,
                )
                candidate, search_status = self.search_for_reticle(_RETICLE_SEARCH_MOVES)
                if self.runtime.stopped or search_status == "stopped":
                    self.cancelled, self.reason = True, "stopped"
                elif search_status == "input_lost":
                    self.cancelled, self.reason = True, "input_lost"
                elif candidate is not None:
                    previous = candidate
                    ret = candidate
                    self.runtime.log(
                        f"移动准星后找到初始落点 "
                        f"({candidate.cx:.0f},{candidate.cy:.0f})，"
                        f"状态 {candidate.state}。",
                        detail=True,
                    )
            if self.cancelled or previous is None:
                self.cancelled = True
                self.reason = self.reason or "reticle_not_found"
                return _result(
                    self.samples,
                    self.calibration_mode,
                    self.content_size,
                    self.local_table_path,
                    self.cancelled,
                    self.reason,
                    self.observer_tracker.samples,
                )

            anchor = ret if ret is not None else previous
            self.observe(self.evidence.last_frame, anchor)



            if self.auto_range:
                # Measure the reticle's reachable fan directly instead of assuming
                # a screen rectangle.  The reticle clamps at the real fan/pole
                # boundary; use two no-forward-progress confirmations so one
                # skipped input is not treated as the edge.  The reticle may slide
                # tangentially after clamping, so forward progress along the ray
                # is the boundary signal rather than total displacement.
                # The circle is completed with downward rays: some third-person
                # camera angles do have a downward fan extent, and a direction
                # without one is skipped when the reticle cannot leave the anchor.
                # Midpoints of the measured rays are safe mapping targets inside
                # the fan.
                direction_specs = (
                    ("up", 0.0, -1.0),
                    ("up_right", 1.0, -1.0),
                    ("right", 1.0, 0.0),
                    ("down_right", 1.0, 1.0),
                    ("down", 0.0, 1.0),
                    ("down_left", -1.0, 1.0),
                    ("left", -1.0, 0.0),
                    ("up_left", -1.0, -1.0),
                )
                endpoints: list[tuple[str, float, float]] = []
                self.runtime.log(
                    f"可达范围测量开始：准星锚点 ({anchor.cx:.0f},{anchor.cy:.0f})。",
                    detail=True,
                )
                for name, ux, uy in direction_specs:
                    if self.cancelled:
                        break
                    self.runtime.log(
                        f"可达范围扫描 {name}：起点 ({anchor.cx:.0f},{anchor.cy:.0f})。",
                        detail=True,
                    )
                    edge, boundary_found, endpoint = self.sweep_to_boundary(ux, uy, anchor)
                    if edge is None or endpoint is None:
                        break
                    if not boundary_found:
                        self.cancelled, self.reason = True, "range_boundary_not_found"
                        break
                    if math.hypot(endpoint.cx - anchor.cx, endpoint.cy - anchor.cy) < _RANGE_MIN_ENDPOINT_PX:
                        # A third-person cast fan may have no downward extent;
                        # the sweep then stops at (or immediately recovers to)
                        # the anchor.  Keep measuring the remaining directions
                        # instead of publishing an interior point as boundary.
                        self.runtime.log(
                            f"可达范围扫描 {name}：准星未离开锚点，按该方向无可达范围跳过。",
                            detail=True,
                        )
                    else:
                        endpoints.append((name, endpoint.cx, endpoint.cy))
                        self.observe(self.evidence.last_frame, endpoint)
                    returned = self.navigate_to(anchor.cx, anchor.cy, edge)
                    if returned is None:
                        break
                    anchor = returned
                if not self.cancelled and anchor is not None:
                    self.range_anchor = (anchor.cx, anchor.cy)
                    self.range_endpoints = tuple(endpoints)
                    measured: list[tuple[float, float]] = []
                    for _name, ex, ey in self.range_endpoints:
                        if math.hypot(ex - anchor.cx, ey - anchor.cy) < 18.0:
                            continue
                        measured.append(
                            (
                                anchor.cx + (ex - anchor.cx) * 0.55,
                                anchor.cy + (ey - anchor.cy) * 0.55,
                            )
                        )
                    if measured:
                        self.targets = ((anchor.cx, anchor.cy), *measured)
                    else:
                        self.targets = ((anchor.cx, anchor.cy),)
                    player_center = (640.0, 420.0)
                    radii = [
                        math.hypot((ex - player_center[0]) / 640.0, (ey - player_center[1]) / 420.0)
                        for _name, ex, ey in self.range_endpoints
                    ]
                    self.runtime.log(
                        "可达范围测量：锚点 "
                        f"({anchor.cx:.0f},{anchor.cy:.0f})，"
                        + "，".join(f"{name}=({ex:.0f},{ey:.0f})" for name, ex, ey in self.range_endpoints)
                        + f"；玩家中心归一化半径 {min(radii):.2f}..{max(radii):.2f}，"
                        f"映射采样点 {len(self.targets)} 个。",
                        detail=True,
                    )

            if self.cancelled:
                return _result(
                    self.samples,
                    self.calibration_mode,
                    self.content_size,
                    self.local_table_path,
                    self.cancelled,
                    self.reason,
                    self.observer_tracker.samples,
                    self.range_anchor,
                    self.range_endpoints,
                )

            probes = (
                (self.step_px, 0),
                (-self.step_px, 0),
                (0, self.step_px),
                (0, -self.step_px),
                (self.step_px, self.step_px),
                (-self.step_px, -self.step_px),
            )
            stop_sampling = False
            for tx, ty in self.targets:
                guard = self.input_guard()
                if guard is not None:
                    self.cancelled, self.reason = True, guard
                    break
                frame, ret = self.detect_with_retry(self.runtime.capture())
                if ret is None:
                    if self.runtime.stopped:
                        self.cancelled, self.reason = True, "stopped"
                    else:
                        self.reason = "reticle_lost"
                        self.runtime.log(
                            "当前准星不可检测，跳过剩余采样点；已收集的样本仍会保存。",
                            detail=True,
                        )
                        stop_sampling = True
                    break
                skipped_target = False
                for _ in range(8):
                    guard = self.input_guard()
                    if guard is not None:
                        self.cancelled, self.reason = True, guard
                        break
                    ex, ey = tx - ret.cx, ty - ret.cy
                    if abs(ex) <= 6 and abs(ey) <= 6:
                        break
                    dx = int(max(-240, min(240, round(ex * self.servo.gain_x))))
                    dy = int(max(-200, min(200, round(ey * self.servo.gain_y))))
                    if not self.move(self.runtime.controller, dx, dy, humanize=False):
                        self.cancelled, self.reason = True, "input_lost"
                        break
                    self.runtime.sleep(self.sleep_s)
                    frame = self.runtime.capture()
                    expected_hint = (
                        int(round(ret.cx + dx / max(self.servo.gain_x, 1.0))),
                        int(round(ret.cy + dy / max(self.servo.gain_y, 1.0))),
                    )
                    last = ret
                    frame, ret = self.detect_with_retry(frame, expected_hint)
                    if ret is None:
                        if self.runtime.stopped:
                            self.cancelled, self.reason = True, "stopped"
                            break
                        _, back, recovery = self.recover_back(
                            dx,
                            dy,
                            (int(round(last.cx)), int(round(last.cy))),
                        )
                        if recovery in ("stopped", "input_lost"):
                            self.cancelled, self.reason = True, recovery
                            break
                        if back is None:
                            self.reason = "reticle_missing"
                            self.runtime.log(
                                "准星不可检测且无法原路返回，跳过剩余采样点；"
                                "已收集的样本仍会保存。",
                                detail=True,
                            )
                            stop_sampling = True
                        else:
                            self.runtime.log(
                                f"映射目标 ({tx:.0f},{ty:.0f}) 准星不可检测，"
                                f"已原路返回 ({back.cx:.0f},{back.cy:.0f})，跳过该目标。",
                                detail=True,
                            )
                            ret = back
                            skipped_target = True
                        break
                    self.evidence.last_frame, self.evidence.last_ret = frame, ret
                if self.cancelled or stop_sampling:
                    break
                if skipped_target:
                    continue
                base = ret
                if base is None:
                    self.reason = "reticle_lost"
                    stop_sampling = True
                    break
                if abs(base.cx - tx) > 8.0 or abs(base.cy - ty) > 8.0:
                    # Navigation can miss when the current environment differs from
                    # the frozen gain prior.  Keep probing at the actual reticle
                    # position and label the sample with that real position, rather
                    # than dropping every target and producing an empty diagnostic.
                    self.runtime.log(
                        f"映射目标 ({tx:.0f},{ty:.0f}) 未收敛，改在实际准星 "
                        f"({base.cx},{base.cy}) 采样。",
                        detail=True,
                    )
                sample_target_x, sample_target_y = base.cx, base.cy
                self.observe(self.evidence.last_frame, base)
                for direction_dx, direction_dy in probes:
                    status = self.probe_direction(
                        direction_dx,
                        direction_dy,
                        sample_target_x,
                        sample_target_y,
                    )
                    if status == "stop_sampling":
                        stop_sampling = True
                        break
                    if status == "cancelled":
                        break
                if self.cancelled or stop_sampling:
                    break
        except BaseException as exc:
            unexpected = exc
            raise
        finally:
            if self.on_measurement_end is not None:
                self.on_measurement_end()
            # Release LMB before any settle/retract wait.  Never attempt a land-pull
            # after input loss, a user stop or an unexpected exception: the input
            # channel may be gone, and masking the original exception would hide
            # the real failure.
            plan = None
            should_cancel = (
                self.held
                and not self.runtime.stopped
                and unexpected is None
                and self.reason not in ("input_lost", "stopped")
            )
            try:
                if should_cancel:
                    try:
                        plan = _execute_cancel_pull(
                            _ExitNeedCancelPull(
                                reason="input_mapping_diagnostic",
                                abort_triggered=True,
                                target=None,
                            ),
                            runtime=self.runtime,
                            servo=self.servo,
                            evidence=self.evidence,
                            detect_reticle=lambda frame, hint=None: self.detect(frame, hint),
                            move_fn=self.move,
                            ocean_side=self.ocean_side,
                            cancel_direction=self.cancel_direction,
                            verify_fish_before_release=True,
                            quality_policy="all",
                            track_coastal_target=False,
                        )
                    except TaskStopped:
                        raise
                    except Exception:
                        self.runtime.log(
                            "抛竿标定收尾期间回拉落点失败；已继续安全松手。",
                            detail=True,
                        )
            finally:
                self.close()
            if (
                isinstance(plan, _ReleaseCancelled)
                and self.fishing_vision is not None
                and not self.runtime.stopped
                and unexpected is None
            ):
                try:
                    from obsyc.agent.task_control import task_time

                    _settle_cancelled_release(
                        plan,
                        runtime=self.runtime,
                        adapter=self.adapter,
                        fishing_vision=self.fishing_vision,
                        evidence=self.evidence,
                        monotonic_fn=task_time.monotonic,
                    )
                except TaskStopped:
                    raise
                except Exception:
                    self.runtime.log(
                        "抛竿标定松手后的收尾检查失败；已保持安全松手状态。",
                        detail=True,
                    )
        if self.runtime.stopped and not self.cancelled:
            self.cancelled, self.reason = True, "stopped"
        return _result(
            self.samples,
            self.calibration_mode,
            self.content_size,
            self.local_table_path,
            self.cancelled,
            self.reason,
            self.observer_tracker.samples,
            self.range_anchor,
            self.range_endpoints,
        )


def run_input_mapping_diagnostic(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    coastal: CoastalVisionProtocol,
    *,
    fishing_vision: FishingVisionProtocol | None = None,
    target_points: Sequence[tuple[float, float]] | None = None,
    ocean_side: str = "right",
    step_px: int = 80,
    calibration_mode: str = "coastal",
    local_table_path: Path | None = None,
    sleep_s: float = 0.075,
    navigation_gain: tuple[float, float] | None = None,
    auto_range: bool = False,
    cancel_direction: str | None = None,
    move_fn: Callable[..., object] | None = None,
    interference_check: Callable[[], bool] | None = None,
    on_measurement_end: Callable[[], None] | None = None,
) -> MappingDiagnosticResult:
    """Run the 0A controlled reticle probe without casting.

    ``runtime`` and ``adapter`` follow the same foreground input contract as
    the normal aiming entry.  If the game leaves the foreground or stops, the
    function releases the button and reports a cancelled result.
    """

    if calibration_mode not in ("coastal", "pond"):
        raise ValueError(f"Unsupported diagnostic mode: {calibration_mode}")
    return _MappingDiagnosticSession(
        runtime,
        adapter,
        coastal,
        fishing_vision=fishing_vision,
        target_points=target_points,
        ocean_side=ocean_side,
        step_px=step_px,
        calibration_mode=calibration_mode,
        local_table_path=local_table_path,
        sleep_s=sleep_s,
        navigation_gain=navigation_gain,
        auto_range=auto_range,
        cancel_direction=cancel_direction,
        move_fn=move_fn,
        interference_check=interference_check,
        on_measurement_end=on_measurement_end,
    ).run()




def _result(
    samples: list[MappingSample],
    mode: str,
    content_size: tuple[int, int] | None,
    table_path: Path | None,
    cancelled: bool,
    reason: str,
    observer_samples: tuple[BobberReticleSample, ...] = (),
    range_anchor: tuple[float, float] | None = None,
    range_endpoints: tuple[tuple[str, float, float], ...] = (),
) -> MappingDiagnosticResult:
    global_x, global_y, needs_local = analyze_samples(samples)
    points = build_local_points(samples) if needs_local else ()
    # Local-table persistence is owned by the calibration action after the
    # global cache has been written successfully.  Writing it here first would
    # leave a new local table next to an old or missing global cache if the
    # outer global save fails.
    local_table_saved = False
    return MappingDiagnosticResult(
        samples=tuple(samples),
        points=points,
        global_gain_x=global_x,
        global_gain_y=global_y,
        needs_local=needs_local,
        cancelled=cancelled,
        reason=reason,
        observer_samples=observer_samples,
        range_anchor=range_anchor,
        range_endpoints=range_endpoints,
        local_table_saved=local_table_saved,
    )
