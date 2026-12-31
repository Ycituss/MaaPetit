"""Coastal fishing adaptive tracker."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import statistics
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from obsyc.agent.adaptive_flick import AdaptiveProfile
from obsyc.agent.img_types import Frame
from obsyc.agent.pond_patrol import PondPatrol
from obsyc.agent.pond_response import PondResponse
from obsyc.agent.cast_aim_calibration import CAST_AIM_GAIN_MAX, AimGainCache, AimGainCacheKey
from obsyc.agent.cast_aim_prediction import MovingSpeedRange, MovingSpeedStore, SpeedBand
from obsyc.agent.flick_calibration import FlickCalibration, FlickModel, FlickTrial, PondMotion

from .models import FishShadow, ADAPTIVE_FISH_BRANCHES, AimResult
from .cast_settings import (
    CAST_AIM_GUARDED_GAIN_TOLERANCE,
    CAST_AIM_GUARDED_MIN_SAMPLES,
    CAST_AIM_GUARDED_SPREAD_TOLERANCE,
    CAST_AIM_LEAD_TRANSITION_S,
    _CAST_MOVING_SPEED,
    _CAST_SPEED_SHOCK_MIN_DELTA_PX_S,
    _CAST_SPEED_SHOCK_RATIO,
    _CAST_SPEED_SHOCK_MAX_GAP_S,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import RuntimeProtocol


@dataclass(frozen=True)
class _CalibBaseline:
    """Coupled ocean-lighting baseline `(v, rb)` used to decay stale sensitivity biases."""

    v: float
    rb: float


@dataclass(frozen=True)
class _ReticleGain:
    """Coupled mouse-delta -> 1280x720 reticle-pixel gain persisted across casts."""

    x: float
    y: float


@dataclass(frozen=True)
class _VerifyRejectStreak:
    """Consecutive multi-angle verification rejections attributed to a single branch."""

    source: str
    count: int


@dataclass
class _OceanEmaState:
    """Internal cross-frame ocean appearance EMA and static-confirmed anchor envelope."""

    confirmed_frames: int = 0
    ema_b: float = 0.0
    ema_g: float = 0.0
    ema_r: float = 0.0
    ema_v: float = 0.0
    ema_s: float = 0.0
    ema_bg: float = 0.0
    ema_rb: float = 0.0
    ema_b_std: float = 10.0
    ema_g_std: float = 10.0
    ema_r_std: float = 10.0
    ema_v_std: float = 10.0
    ema_bg_std: float = 8.0
    ema_rb_std: float = 10.0
    anchor_v: float = 0.0
    anchor_bg: float = 0.0
    anchor_rb: float = 0.0
    fallback_streak: int = 0
    lost_frames: int = 0
    ema_rescues: int = 0
    last_ocean_mode: str = "init"


@dataclass
class _IndependentGainTrial:
    """Independent cast-aim provisional gains (kept separate from FlickModel)."""

    previous_candidates: dict[int, list[float]]
    values: list[float | None] = field(default_factory=lambda: [None, None])
    corrections: int = 0
    rejected: str = ""

    def motion(self, *, direct: bool, probing: bool, retry: bool) -> None:
        if not direct:
            self.corrections += 1
        if retry:
            self.rejected = "限幅重试"
        elif probing:
            self.rejected = "微扫探测"
        elif self.corrections > 3 and not self.rejected:
            self.rejected = "多次纠偏"


class _IndependentGainHistory:
    """Bounded per-axis history used only by the independent cast entry."""

    def __init__(self, seed: tuple[float | None, float | None] = (None, None)) -> None:
        self.samples: list[list[float]] = [[] if value is None else [value] for value in seed]

    def accept(self, axis: int, value: float, current: float) -> float:
        window = self.samples[axis]
        window.append(value)
        del window[:-5]
        if len(window) == 1:
            return value
        ordered = sorted(window)
        middle = len(ordered) // 2
        med = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
        weight = 0.25 if len(window) >= 4 else 0.5
        delta = (med - current) * weight
        limit = current * 0.08
        return round(current + max(-limit, min(limit, delta)), 4)


class CoastalAdaptiveTracker:
    """Session-scoped online adaptation complementing static coastal optical rules.

    Two strictly bounded closed-loop mechanisms:
    1. **Cross-frame EMA ocean appearance tracking**: Learns the calm interior color
       statistics (BGR, V, B-G, R-B and robust MAD spreads) from statically confirmed
       deep-ocean frames. Only activates as a transitional fallback when all static
       tiers collapse (`area < 20000`), while preserving hard physical rejections
       against glowing blue/pink surf foam, saturated red sand, green reefs/grass,
       and beige inland plazas, and staying bounded within an anchor drift envelope.
    2. **Reticle `hit / miss` closed-loop per-branch sensitivity**: Scales contrast
       thresholds per detection branch within tight safety bounds (`[0.78, 1.35]`,
       `[0.85, 1.35]` for `"gold"`) without ever loosening geometric, hue, surf, or
       shore-attachment guards:
       - Confirmed `on_target_miss` (reticle stayed dashed on candidate) tightens ONLY
         the offending branch and reels back any over-relaxed dry-spell probe.
       - Confirmed `hit_cast` (solid reticle on real fish) gently relaxes prior
         penalties and retains a working loosened probe under dim/low-contrast scenes.
       - Prolonged zero-candidate patrol over confirmed deep ocean gently lowers
         contrast thresholds step-by-step to recover faint fish shadows.
       - Significant lighting transitions automatically decay stale branch biases
         halfway back toward neutral `1.0`.
    """

    MIN_CONFIRM_FRAMES = 3
    MIN_SCALE = 0.78
    GOLD_MIN_SCALE = 0.85
    MAX_SCALE = 1.35

    def __init__(self, *, global_scale: float = 1.0) -> None:
        self._ocean = _OceanEmaState()
        self._global_scale: float = float(max(self.MIN_SCALE, min(self.MAX_SCALE, global_scale)))
        self._branch_bias: dict[str, float] = {b: 1.0 for b in ADAPTIVE_FISH_BRANCHES}
        self._hit_count: int = 0
        self._false_positive_count: int = 0
        self.px_per_deg: float | None = None
        self._verify_reject: _VerifyRejectStreak | None = None
        self._last_activity_at: float | None = None
        self._last_relax_at: float | None = None
        self._calib_baseline: _CalibBaseline | None = None
        self._reticle_gain: _ReticleGain | None = None
        self._reticle_samples: tuple[int, int] = (0, 0)
        self.adaptive_profile: AdaptiveProfile | None = None
        self._flick_cache: AimGainCache | FlickCalibration | None = None
        self._flick_trial: FlickTrial | _IndependentGainTrial | None = None
        self.pond_patrol: PondPatrol | None = None
        self._aim_log_label = "甩狙"
        self._independent_gain_history = _IndependentGainHistory()
        # Independent cast-aim only: online samples are held in memory until a
        # second equally clean cast agrees.  A single noisy cast never rewrites
        # the persistent calibration.
        self._guarded_learning = False
        self._guarded_pending: dict[int, list[float]] | None = None
        # Retain at most two recent correction candidates per axis across casts.
        self._correction_gain: dict[int, list[float]] = {}
        self._flick_model = FlickModel()
        self._flick_mode: str | None = None
        self._flick_overshoots = 0
        # Per-action screen-speed range and optional range-derived lead.
        self.moving_speed_range = MovingSpeedRange()
        self._speed_store: MovingSpeedStore | None = None
        self._last_release_attempt: tuple[float, float, SpeedBand] | None = None
        # Per-cast learning gates.  Turns/losses mark the whole trial dirty so
        # speed, lead-maximum, delayed-lead and gain learning all skip it.
        self._speed_learning_clean = True
        self._speed_learning_reason = ""
        self._speed_mutation_detected = False
        self._lead_probe_snapshot: tuple[float, float] | None = None
        self._lead_probe_attempted = False
        self._lead_probe_in_progress = False
        self._lead_probe_completed = False
        self._release_was_moving = False
        self._release_observation_required = False
        self._release_observation_done = False
        self._adaptive_band_prev: SpeedBand = "unknown"
        self._adaptive_speed_prev: float | None = None
        self._adaptive_speed_prev_at = 0.0
        self._lead_transition_until = 0.0

    def start_pond_patrol(self) -> PondPatrol:
        self.pond_patrol = PondPatrol(_CAST_MOVING_SPEED)
        return self.pond_patrol

    def begin_flick(
        self,
        runtime: RuntimeProtocol,
        mode: Literal["coastal", "pond"],
        *,
        pond_motion: bool | None = None,
    ) -> None:
        """Load once per capture geometry, after the first real screenshot."""
        viewport = getattr(runtime, "frame_viewport", None)
        key = (mode, *viewport.content_size) if viewport is not None else None
        self._aim_log_label = "甩狙"
        self._guarded_learning = False
        self._guarded_pending = None
        # The legacy flick path never calls begin_cast_learning(); reset its
        # quality gate here so one dirty cast cannot disable gain learning for
        # every later flick cast.
        self._speed_learning_clean = True
        self._speed_learning_reason = ""
        self._speed_mutation_detected = False
        current_flick = isinstance(self._flick_cache, FlickCalibration)
        current_key = self._flick_cache.key if current_flick and self._flick_cache is not None else None
        if (
            mode != self._flick_mode
            or key != current_key
            or (key is not None and not current_flick)
        ):
            self._flick_mode = mode
            if self.pond_patrol is not None:
                self.pond_patrol.response = PondResponse()
            self._flick_cache = FlickCalibration(key) if key is not None else None
            saved = self._flick_cache.load() if self._flick_cache else None
            self._flick_model = saved or FlickModel()
            self._flick_overshoots = 0
            self._correction_gain.clear()
            self._independent_gain_history = _IndependentGainHistory((None, None))
        self._flick_trial = self._flick_model.snapshot()
        use_pond_motion = (mode == "pond") if pond_motion is None else bool(pond_motion)
        if use_pond_motion:
            self._flick_trial.pond_motion = PondMotion(
                device=self.pond_patrol.response if self.pond_patrol is not None else None,
            )

    def finish_flick(
        self,
        runtime: RuntimeProtocol,
        result: AimResult,
        *,
        max_gain: float = 10.0,
    ) -> None:
        trial, self._flick_trial = self._flick_trial, None
        if trial is None:
            return
        if runtime.stopped:
            return
        cache = self._flick_cache
        viewport = getattr(runtime, "frame_viewport", None)
        if isinstance(trial, _IndependentGainTrial):
            gain_cache = cast(AimGainCache | None, cache)
            reason = trial.rejected
            if not self._speed_learning_clean:
                reason = reason or self._speed_learning_reason or "鱼影掉头或目标不清晰"
            if gain_cache is not None and (
                viewport is None or viewport.content_size != gain_cache.key[1:3]
            ):
                reason = "分辨率改变"
            if result.status != "hit_cast" or reason:
                self._correction_gain = trial.previous_candidates
                if not runtime.stopped:
                    runtime.log(
                        f"{self._aim_log_label}跳过学习（{result.cancel_reason or reason or result.status}），"
                        f"保留稳定倍率 {self.reticle_gain or (3.2, 3.2)}。", detail=True,
                    )
                return
            x, y = trial.values
            if x is None and y is None:
                return
            before = self.reticle_gain or (3.2, 3.2)
            observed = (x is not None, y is not None)
            if self._guarded_learning:
                self._finish_guarded_learning(
                    runtime, trial, gain_cache, before, (x, y), observed
                )
                return
            stable = (
                self._independent_gain_history.accept(0, x, before[0]) if x is not None else before[0],
                self._independent_gain_history.accept(1, y, before[1]) if y is not None else before[1],
            )
            self.record_reticle_gain(*stable, observed=observed, max_gain=max_gain)
            runtime.log(f"{self._aim_log_label}稳定倍率：{before} → {stable}，本竿纠偏 {trial.corrections} 次。", detail=True)
            if gain_cache is not None and not gain_cache.save(stable, observed):
                runtime.log(
                    f"{self._aim_log_label}倍率缓存写入失败，本次任务继续使用内存校准。",
                    detail=True,
                )
            return
        if not isinstance(trial, FlickTrial):
            return
        flick_cache = cast(FlickCalibration | None, cache)
        if flick_cache is not None and (
            viewport is None or viewport.content_size != flick_cache.key[1:]
        ):
            runtime.log("甩狙跳过学习：分辨率改变。", detail=True)
            return
        if not self._speed_learning_clean:
            runtime.log(
                f"甩狙跳过学习（{self._speed_learning_reason or '鱼影掉头或目标不清晰'}），"
                "保留当前倍率。",
                detail=True,
            )
            return
        success = result.status == "hit_cast"
        reports = self._flick_model.commit(trial, success)
        if reports:
            runtime.log(f"甩狙结算 {result.status}：{' '.join(reports)}", detail=True)
            if success and flick_cache is not None and not flick_cache.save(self._flick_model):
                runtime.log("甩狙倍率缓存写入失败，本次任务继续使用内存校准。", detail=True)

    def _finish_guarded_learning(
        self,
        runtime: RuntimeProtocol,
        trial: _IndependentGainTrial,
        cache: AimGainCache | None,
        before: tuple[float, float],
        samples: tuple[float | None, float | None],
        observed: tuple[bool, bool],
    ) -> None:
        """Stage clean per-axis gain samples and commit once they agree.

        A clean cast is one where the aim needed at most one correction and the
        observed gain stays within +-3% of the trusted baseline.  Each new
        proposal is compared only with the previous valid proposal for the same
        axis; if they agree, their average is used immediately so a short
        session can still learn.  If they disagree, the newer proposal becomes
        the anchor for the next cast.  The allowed difference is one half of
        the mean adjacent change seen in the overnight run.  Failed casts do
        not erase the pending proposal, while a different view/cache key does.
        """
        label = self._aim_log_label
        before = (float(before[0]), float(before[1]))
        if trial.corrections > 1:
            runtime.log(
                f"{label}自学习未写入：本竿纠偏 {trial.corrections} 次，"
                f"保留已累积样本与稳定倍率 {before}。",
                detail=True,
            )
            return

        proposals: list[float | None] = [None, None]
        rejected_axes: list[int] = []
        for axis in (0, 1):
            sample = samples[axis]
            if not observed[axis] or sample is None:
                continue
            tolerance = before[axis] * CAST_AIM_GUARDED_GAIN_TOLERANCE + 1e-9
            if abs(sample - before[axis]) > tolerance:
                rejected_axes.append(axis)
                continue
            delta = max(
                -before[axis] * 0.08,
                min(before[axis] * 0.08, (sample - before[axis]) * 0.35),
            )
            if abs(delta) < 0.001:
                continue
            proposals[axis] = round(before[axis] + delta, 4)
        if rejected_axes:
            names = "/".join("xy"[axis] for axis in rejected_axes)
            runtime.log(
                f"{label}自学习忽略本次 {names} 轴样本：偏离稳定倍率超过 ±3%，"
                f"保留已累积样本与稳定倍率 {before}。",
                detail=True,
            )
        if proposals[0] is None and proposals[1] is None:
            return

        pending = dict(self._guarded_pending or {})
        for axis in (0, 1):
            value = proposals[axis]
            if value is None:
                continue
            axis_samples = pending.setdefault(axis, [])
            if len(axis_samples) >= CAST_AIM_GUARDED_MIN_SAMPLES:
                del axis_samples[:-1]
            axis_samples.append(value)

        stable_values = [before[0], before[1]]
        committed = [False, False]
        used_counts = [0, 0]
        waiting_for_next = [False, False]
        for axis in (0, 1):
            axis_samples = pending.get(axis, [])
            if len(axis_samples) < CAST_AIM_GUARDED_MIN_SAMPLES:
                continue
            previous, latest = axis_samples[-2], axis_samples[-1]
            tolerance = (
                before[axis] * CAST_AIM_GUARDED_SPREAD_TOLERANCE[axis] + 1e-9
            )
            if abs(latest - previous) > tolerance:
                waiting_for_next[axis] = True
                pending[axis] = [latest]
                continue
            used_counts[axis] = 2
            stable_values[axis] = round(float(statistics.fmean((previous, latest))), 4)
            committed[axis] = True
            pending.pop(axis, None)

        self._guarded_pending = pending or None
        if any(committed):
            stable = (stable_values[0], stable_values[1])
            self._independent_gain_history = _IndependentGainHistory(stable)
            self.record_reticle_gain(
                *stable,
                observed=(committed[0], committed[1]),
                max_gain=CAST_AIM_GAIN_MAX,
            )
            runtime.log(
                f"{label}自学习确认（样本 x={used_counts[0]}、y={used_counts[1]}）："
                f"{before} → {stable}。",
                detail=True,
            )
            if cache is not None and not cache.save(
                stable, (committed[0], committed[1])
            ):
                runtime.log(
                    f"{label}倍率缓存写入失败，本次任务继续使用内存校准。",
                    detail=True,
                )
            return

        x_count = len(pending.get(0, []))
        y_count = len(pending.get(1, []))
        x_status = (
            f"{x_count}（等下一竿）"
            if waiting_for_next[0]
            else f"{x_count}/{CAST_AIM_GUARDED_MIN_SAMPLES}"
        )
        y_status = (
            f"{y_count}（等下一竿）"
            if waiting_for_next[1]
            else f"{y_count}/{CAST_AIM_GUARDED_MIN_SAMPLES}"
        )
        runtime.log(
            f"{label}自学习样本：x {x_status}，y {y_status}；"
            "累积中，尚未写入缓存。",
            detail=True,
        )

    def start_aim_session(
        self,
        cache: AimGainCache | None = None,
        *,
        guarded_learning: bool = False,
    ) -> None:
        """Start a per-cast session with an optional independent cache adapter.

        This is the public extension point for the independent cast entry.  It
        keeps the trial/history/correction state on the tracker instead of
        letting callers assemble private fields.
        """
        if isinstance(self._flick_trial, _IndependentGainTrial):
            self._correction_gain = self._flick_trial.previous_candidates
        self._aim_log_label = "独立标定"
        self._guarded_learning = bool(guarded_learning)
        old_key = self._flick_cache.key if self._flick_cache is not None else None
        self._flick_cache = cache
        if cache is None or cache.key != old_key:
            self._independent_gain_history = _IndependentGainHistory(self.reticle_gain or (None, None))
            self._guarded_pending = None
        self._flick_trial = _IndependentGainTrial({k: v.copy() for k, v in self._correction_gain.items()})

    def abort_aim_session(self) -> None:
        """Discard an unfinished cast trial without publishing its gains.

        Already-collected clean samples stay pending: a later failed or aborted
        cast must not erase earlier valid evidence for the same view cache.
        """
        self._flick_trial = None

    @property
    def has_active_trial(self) -> bool:
        return self._flick_trial is not None

    @property
    def aim_cache_key(self) -> AimGainCacheKey | None:
        return self._flick_cache.key if self._flick_cache is not None else None

    def reset_reticle_gain(self) -> None:
        """Drop gains learned for a previous calibration geometry/mode."""
        self._reticle_gain = None
        self._reticle_samples = (0, 0)
        self._independent_gain_history = _IndependentGainHistory((None, None))
        self._guarded_pending = None
        self._correction_gain.clear()
        self._flick_overshoots = 0
        self.moving_speed_range = MovingSpeedRange()
        self._speed_store = None
        self._last_release_attempt = None
        self._speed_learning_clean = True
        self._speed_learning_reason = ""
        self._speed_mutation_detected = False
        self._lead_probe_snapshot = None
        self._lead_probe_attempted = False
        self._lead_probe_in_progress = False
        self._lead_probe_completed = False
        self._release_was_moving = False
        self._release_observation_required = False
        self._release_observation_done = False
        self._adaptive_band_prev = "unknown"
        self._adaptive_speed_prev = None
        self._adaptive_speed_prev_at = 0.0
        self._lead_transition_until = 0.0

    def begin_cast_learning(self) -> None:
        """Reset per-cast quality gates and snapshot the lead ceiling."""
        self._speed_learning_clean = True
        self._speed_learning_reason = ""
        self._speed_mutation_detected = False
        self._lead_probe_snapshot = (
            self.moving_speed_range.lead_max_px,
            self.moving_speed_range.lead_boundary_px,
        )
        self._lead_probe_attempted = False
        self._lead_probe_in_progress = False
        self._lead_probe_completed = False
        self._release_was_moving = False
        self._release_observation_required = False
        self._release_observation_done = False
        self._adaptive_band_prev = "unknown"
        self._adaptive_speed_prev = None
        self._adaptive_speed_prev_at = 0.0
        self._lead_transition_until = 0.0

    @property
    def cast_learning_clean(self) -> bool:
        return self._speed_learning_clean

    @property
    def cast_learning_reason(self) -> str:
        return self._speed_learning_reason

    @property
    def speed_mutation_detected(self) -> bool:
        return self._speed_mutation_detected

    def mark_cast_dirty(self, reason: str) -> None:
        if not self._speed_learning_clean:
            return
        self._speed_learning_clean = False
        self._speed_learning_reason = reason

    def mark_cast_unknown(self, reason: str = "目标不清晰") -> None:
        self.mark_cast_dirty(reason)

    @property
    def lead_probe_attempted(self) -> bool:
        return self._lead_probe_attempted

    @property
    def lead_probe_in_progress(self) -> bool:
        return self._lead_probe_in_progress

    @property
    def lead_probe_completed(self) -> bool:
        return self._lead_probe_completed

    def begin_lead_probe(self) -> None:
        self._lead_probe_attempted = True
        self._lead_probe_in_progress = True
        self._lead_probe_completed = False

    def complete_lead_probe(self, boundary_px: float) -> None:
        self._lead_probe_in_progress = False
        self._lead_probe_completed = True
        if boundary_px > 0.0:
            self.moving_speed_range.apply_probed_lead_max(boundary_px)
        else:
            self.mark_cast_unknown("提前量探测未锁定")

    @property
    def release_was_moving(self) -> bool:
        return self._release_was_moving

    @property
    def release_observation_required(self) -> bool:
        return self._release_observation_required

    @property
    def release_observation_done(self) -> bool:
        return self._release_observation_done

    def mark_release_observation_done(self) -> None:
        self._release_observation_done = True

    def note_adaptive_band(self, band: SpeedBand, now: float) -> None:
        """Track band transitions so slowdown can briefly use half lead."""
        if (
            band == "predict"
            and self._adaptive_band_prev == "follow"
            and self.moving_speed_range.lead_max_known
        ):
            self._lead_transition_until = now + CAST_AIM_LEAD_TRANSITION_S
        elif band != "predict":
            self._lead_transition_until = 0.0
        self._adaptive_band_prev = band

    def note_adaptive_speed(self, speed: float, now: float) -> None:
        """Invalidate a cast when the fish's releasable speed jumps abruptly."""
        if not math.isfinite(speed) or speed <= 0.0:
            # Zero/non-finite here means the tracker currently has no usable
            # velocity estimate, not that the fish truly stopped.  Keep the
            # previous baseline instead of turning the next frame into a
            # bogus speed shock.
            return
        previous = self._adaptive_speed_prev
        previous_at = self._adaptive_speed_prev_at
        self._adaptive_speed_prev = speed
        self._adaptive_speed_prev_at = now
        if (
            not self._speed_learning_clean
            or previous is None
            or not math.isfinite(previous)
            or previous <= 0.0
        ):
            return
        speed_limit = self.moving_speed_range.predict_ceiling_px_s
        if (
            now - previous_at > _CAST_SPEED_SHOCK_MAX_GAP_S
            or previous > speed_limit + 1e-6
            or speed > speed_limit + 1e-6
        ):
            return
        delta = abs(speed - previous)
        if delta >= max(
            _CAST_SPEED_SHOCK_MIN_DELTA_PX_S,
            _CAST_SPEED_SHOCK_RATIO * previous,
        ):
            self._speed_mutation_detected = True
            self.mark_cast_dirty("鱼影速度突变")

    def adaptive_lead_scale(self, now: float) -> float:
        return 0.5 if now < self._lead_transition_until else 1.0

    def finish_cast_learning(
        self, runtime: RuntimeProtocol, result: AimResult | None
    ) -> None:
        """Commit a clean probed ceiling, otherwise restore the old one."""
        snapshot = self._lead_probe_snapshot
        self._lead_probe_snapshot = None
        self._lead_probe_in_progress = False
        if snapshot is None:
            return
        clean_hit = (
            result is not None
            and result.status == "hit_cast"
            and self._speed_learning_clean
        )
        if (
            (self._lead_probe_completed or self._release_observation_required)
            and clean_hit
            and not self._release_observation_done
        ):
            self.mark_cast_unknown("释放后目标未确认")
            clean_hit = False
        if self._lead_probe_completed:
            if clean_hit:
                self.save_moving_speed()
                runtime.log(
                    "移动抛竿提前量已校准：实线稳定边界 "
                    f"{self.moving_speed_range.lead_boundary_px:.0f}px，"
                    f"最大使用提前量 {self.moving_speed_range.lead_max_px:.1f}px。",
                    detail=True,
                )
            else:
                self.moving_speed_range.restore_lead_state(snapshot[0], snapshot[1])
                if not runtime.stopped:
                    reason = (
                        self._speed_learning_reason
                        or (result.cancel_reason if result is not None else "")
                        or "目标不清晰"
                    )
                    runtime.log(f"移动抛竿提前量未保存：{reason}。", detail=True)

    def attach_moving_speed_store(self, store: MovingSpeedStore) -> bool:
        """Bind a per-view speed store once and load its two learned tiers."""
        if self._speed_store is not None and self._speed_store.path == store.path:
            return False
        self._speed_store = store
        self.moving_speed_range = store.load_or_default()
        return True

    def save_moving_speed(self) -> bool:
        return (
            self._speed_store.save(self.moving_speed_range)
            if self._speed_store is not None
            else False
        )

    def note_release_attempt(
        self, vx: float, vy: float, band: SpeedBand, *, observe: bool = False
    ) -> None:
        if band in ("direct", "predict"):
            self._last_release_attempt = (vx, vy, band)
            self._release_was_moving = True
            self._release_observation_required = self._release_observation_required or observe

    def clear_release_attempt(self) -> None:
        self._last_release_attempt = None

    def confirm_cast_caught(self) -> float | None:
        """After a real catch, allow a small upward adjustment of the used tier."""
        attempt = self._last_release_attempt
        self._last_release_attempt = None
        if attempt is None or not self._speed_learning_clean:
            return None
        vx, vy, band = attempt
        promoted = self.moving_speed_range.record_caught(
            vx, vy, band=band, lead_enabled=True
        )
        self.save_moving_speed()
        return promoted

    def confirm_cast_miss(
        self, *, confirmed_detected: bool = False
    ) -> tuple[float, float, bool] | None:
        """Score an escape only when positive detection proves a tracked fish left.

        ``confirmed_detected`` must be supplied by the positive-detection escape
        callback.  No-detection retracts, empty casts and aim failures keep the
        stored speed tiers untouched.
        """
        attempt = self._last_release_attempt
        self._last_release_attempt = None
        if attempt is None or not confirmed_detected or not self._speed_learning_clean:
            return None
        vx, vy, band = attempt
        before = (
            self.moving_speed_range.direct_max_speed_px_s,
            self.moving_speed_range.predict_max_speed_px_s,
        )
        changed = self.moving_speed_range.tighten(
            vx, vy, band=band, lead_enabled=True
        )
        self.save_moving_speed()
        return before[0], before[1], changed

    def aim_trial_motion(self, *, direct: bool, probing: bool, retry: bool) -> None:
        if isinstance(self._flick_trial, _IndependentGainTrial):
            self._flick_trial.motion(direct=direct, probing=probing, retry=retry)

    def aim_trial_reject(self, reason: str) -> None:
        if isinstance(self._flick_trial, _IndependentGainTrial):
            self._flick_trial.rejected = reason

    def direct_confidence(self, ex: float, ey: float) -> int:
        """An unobserved minor axis must not throttle an otherwise calibrated cast."""
        trial = self._flick_trial
        sx, sy = (
            (trial.confidence(0), trial.confidence(1))
            if isinstance(trial, FlickTrial)
            else self._reticle_samples
        )
        significant = max(6.0, 0.2 * max(abs(ex), abs(ey)))
        return min(sx if abs(ex) >= significant else 2, sy if abs(ey) >= significant else 2)

    def direct_fraction(self, ex: float, ey: float) -> float:
        confidence = self.direct_confidence(ex, ey)
        if confidence == 0:
            return 0.78
        return 0.84 if confidence == 1 else 1.0

    def confirm_correction_gain(self, axis: int, observed: float) -> float | None:
        """Pair similar corrections on the same axis, even across casts."""
        samples = self._correction_gain.setdefault(axis, [])
        for previous in reversed(samples):
            if abs(observed - previous) <= 0.18 * min(observed, previous):
                samples.clear()
                return min(previous, observed)
        samples.append(observed)
        del samples[:-2]
        return None

    def axis_calibrated(self, axis: int) -> bool:
        return self._reticle_samples[axis] > 0

    def clear_correction_gain(self, axis: int) -> None:
        self._correction_gain.pop(axis, None)

    def record_flick_result(self, *, overshot: bool) -> None:
        self._flick_overshoots = self._flick_overshoots + 1 if overshot else 0

    @property
    def flick_overran(self) -> bool:
        return self._flick_overshoots > 0

    def allow_flick(self) -> bool:
        """After two consecutive overshoots, use a segmented approach for one cast."""
        if self._flick_overshoots < 2:
            return True
        self._flick_overshoots = 0
        return False

    @property
    def ocean_ready(self) -> bool:
        return self._ocean.confirmed_frames >= self.MIN_CONFIRM_FRAMES

    @property
    def ema_v(self) -> float:
        return self._ocean.ema_v

    @property
    def fallback_streak(self) -> int:
        return self._ocean.fallback_streak

    @property
    def last_ocean_mode(self) -> str:
        return self._ocean.last_ocean_mode

    @property
    def global_scale(self) -> float:
        return self._global_scale

    @property
    def branch_bias(self) -> Mapping[str, float]:
        return MappingProxyType(self._branch_bias)

    @property
    def hit_count(self) -> int:
        return self._hit_count

    @property
    def false_positive_count(self) -> int:
        return self._false_positive_count

    @property
    def verify_reject_streak(self) -> int:
        return self._verify_reject.count if self._verify_reject is not None else 0

    @property
    def reticle_gain(self) -> tuple[float, float] | None:
        gain = self._reticle_gain
        return (gain.x, gain.y) if gain is not None else None

    def record_reticle_gain(
        self,
        gain_x: float,
        gain_y: float,
        *,
        observed: tuple[bool, bool] = (True, True),
        max_gain: float = 10.0,
    ) -> None:
        """Persist bounded horizontal/vertical reticle gain across casts."""
        ceiling = max(0.5, float(max_gain))
        gain = _ReticleGain(
            x=round(max(0.5, min(ceiling, float(gain_x))), 4),
            y=round(max(0.5, min(ceiling, float(gain_y))), 4),
        )
        if isinstance(self._flick_trial, _IndependentGainTrial):
            if observed[0]:
                self._flick_trial.values[0] = gain.x
            if observed[1]:
                self._flick_trial.values[1] = gain.y
            return
        if isinstance(self._flick_trial, FlickTrial):
            return
        x, y = self._reticle_samples
        self._reticle_samples = (min(2, x + int(observed[0])), min(2, y + int(observed[1])))
        self._reticle_gain = gain

    def observe_ai_ocean(self, *, has_ocean: bool) -> None:
        """Record the active AI segmentation ocean mode."""
        self._ocean.last_ocean_mode = "ai_seg" if has_ocean else "ai_lost"

    @staticmethod
    def _robust_stats(arr: Frame) -> tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return med, max(3.0, 1.4826 * mad)

    def _decay_biases_on_lighting_shift(self) -> None:
        ocean = self._ocean
        baseline = self._calib_baseline
        if baseline is None:
            self._calib_baseline = _CalibBaseline(v=ocean.ema_v, rb=ocean.ema_rb)
            return
        if abs(ocean.ema_v - baseline.v) >= 18.0 or abs(ocean.ema_rb - baseline.rb) >= 24.0:
            self._global_scale = round(1.0 + 0.5 * (self._global_scale - 1.0), 4)
            for name in list(self._branch_bias):
                self._branch_bias[name] = round(1.0 + 0.5 * (self._branch_bias[name] - 1.0), 4)
            self._calib_baseline = _CalibBaseline(v=ocean.ema_v, rb=ocean.ema_rb)

    def observe_static_ocean(
        self,
        b: Frame,
        g: Frame,
        r: Frame,
        ss: Frame,
        vv: Frame,
        ocean_mask: Frame,
    ) -> None:
        """Update ocean EMA and reset anchor from a statically confirmed ocean mask."""
        mask_s = ocean_mask[::8, ::8] > 0
        if int(np.count_nonzero(mask_s)) < 300:
            return
        bs = b[::8, ::8][mask_s]
        gs = g[::8, ::8][mask_s]
        rs = r[::8, ::8][mask_s]
        ss_s = ss[::8, ::8][mask_s].astype(np.float32)
        vs = vv[::8, ::8][mask_s].astype(np.float32)
        bgs = bs - gs
        rbs = rs - bs

        med_v, std_v = self._robust_stats(vs)
        if std_v > 32.0:
            return
        med_b, std_b = self._robust_stats(bs)
        med_g, std_g = self._robust_stats(gs)
        med_r, std_r = self._robust_stats(rs)
        med_s = float(np.median(ss_s))
        med_bg, std_bg = self._robust_stats(bgs)
        med_rb, std_rb = self._robust_stats(rbs)

        ocean = self._ocean
        alpha = 1.0 if ocean.confirmed_frames == 0 else max(0.35, 1.0 / float(ocean.confirmed_frames + 1))
        ocean.ema_b = (1.0 - alpha) * ocean.ema_b + alpha * med_b
        ocean.ema_g = (1.0 - alpha) * ocean.ema_g + alpha * med_g
        ocean.ema_r = (1.0 - alpha) * ocean.ema_r + alpha * med_r
        ocean.ema_v = (1.0 - alpha) * ocean.ema_v + alpha * med_v
        ocean.ema_s = (1.0 - alpha) * ocean.ema_s + alpha * med_s
        ocean.ema_bg = (1.0 - alpha) * ocean.ema_bg + alpha * med_bg
        ocean.ema_rb = (1.0 - alpha) * ocean.ema_rb + alpha * med_rb

        ocean.ema_b_std = (1.0 - alpha) * ocean.ema_b_std + alpha * min(24.0, std_b)
        ocean.ema_g_std = (1.0 - alpha) * ocean.ema_g_std + alpha * min(24.0, std_g)
        ocean.ema_r_std = (1.0 - alpha) * ocean.ema_r_std + alpha * min(24.0, std_r)
        ocean.ema_v_std = (1.0 - alpha) * ocean.ema_v_std + alpha * min(24.0, std_v)
        ocean.ema_bg_std = (1.0 - alpha) * ocean.ema_bg_std + alpha * min(18.0, std_bg)
        ocean.ema_rb_std = (1.0 - alpha) * ocean.ema_rb_std + alpha * min(22.0, std_rb)

        ocean.anchor_v = med_v
        ocean.anchor_bg = med_bg
        ocean.anchor_rb = med_rb
        ocean.confirmed_frames += 1
        ocean.fallback_streak = 0
        ocean.lost_frames = 0
        ocean.last_ocean_mode = "static"
        self._decay_biases_on_lighting_shift()

    def observe_ema_ocean(
        self,
        med_b: float,
        med_g: float,
        med_r: float,
        med_v: float,
        med_s: float,
        med_bg: float,
        med_rb: float,
    ) -> None:
        """Gently blend ocean EMA on a validated transitional fallback frame."""
        ocean = self._ocean
        alpha = 0.12
        ocean.ema_b = (1.0 - alpha) * ocean.ema_b + alpha * med_b
        ocean.ema_g = (1.0 - alpha) * ocean.ema_g + alpha * med_g
        ocean.ema_r = (1.0 - alpha) * ocean.ema_r + alpha * med_r
        ocean.ema_v = (1.0 - alpha) * ocean.ema_v + alpha * med_v
        ocean.ema_s = (1.0 - alpha) * ocean.ema_s + alpha * med_s
        ocean.ema_bg = (1.0 - alpha) * ocean.ema_bg + alpha * med_bg
        ocean.ema_rb = (1.0 - alpha) * ocean.ema_rb + alpha * med_rb
        ocean.fallback_streak += 1
        ocean.lost_frames = 0
        ocean.ema_rescues += 1
        ocean.last_ocean_mode = "ema_tracked"
        self._decay_biases_on_lighting_shift()

    def observe_ocean_lost(self) -> None:
        """Record a frame with no valid ocean; reset stale EMA if ocean disappears for long."""
        ocean = self._ocean
        ocean.lost_frames += 1
        ocean.last_ocean_mode = "lost"
        if ocean.lost_frames >= 12:
            ocean.confirmed_frames = 0
            ocean.fallback_streak = 0

    def branch_scale(self, branch: str) -> float:
        """Return effective contrast threshold multiplier for `branch`."""
        raw = self._global_scale * self._branch_bias.get(branch, 1.0)
        lo = self.GOLD_MIN_SCALE if branch == "gold" else self.MIN_SCALE
        return float(max(lo, min(self.MAX_SCALE, raw)))

    def record_patrol_tick(
        self,
        now: float,
        *,
        ocean_ratio: float,
        had_candidates: bool,
    ) -> str | None:
        """Gently relax contrast thresholds after prolonged zero-fish patrol over open ocean."""
        if self._last_activity_at is None:
            self._last_activity_at = now
        if had_candidates or ocean_ratio < 0.06:
            self._last_activity_at = now
            self._last_relax_at = None
            return None
        elapsed = now - self._last_activity_at
        if elapsed < 22.0:
            return None
        if self._last_relax_at is not None and (now - self._last_relax_at) < 14.0:
            return None
        self._last_relax_at = now
        prev = self._global_scale
        changed = False
        if self._global_scale > self.MIN_SCALE + 1e-6:
            self._global_scale = max(self.MIN_SCALE, round(self._global_scale - 0.06, 4))
            changed = True
        for name, bias in list(self._branch_bias.items()):
            if bias > 1.0 + 1e-6:
                self._branch_bias[name] = max(1.0, round(bias - 0.03, 4))
                changed = True
        if changed:
            return (
                f"连续巡逻 {int(elapsed)}s 暂未发现鱼影（海面占比 {ocean_ratio * 100:.0f}%），"
                f"在线自适应微调识鱼灵敏度系数（{prev:.2f} -> {self._global_scale:.2f}）。"
            )
        return None

    def record_verify_result(
        self,
        *,
        verified: bool,
        candidate: FishShadow,
        now: float,
    ) -> str | None:
        """Slightly tighten a branch if multi-angle verification rejects 3 candidates in a row."""
        if verified:
            self._verify_reject = None
            self._last_activity_at = now
            return None
        src = candidate.source
        streak = self._verify_reject
        next_count = streak.count + 1 if streak is not None and streak.source == src else 1
        if next_count < 3:
            self._verify_reject = _VerifyRejectStreak(source=src, count=next_count)
            return None
        self._verify_reject = None
        prev = self.branch_scale(src)
        cur_bias = self._branch_bias.get(src, 1.0)
        self._branch_bias[src] = min(1.30, round(cur_bias + 0.04, 4))
        after = self.branch_scale(src)
        if abs(after - prev) >= 0.01:
            return (
                f"连续 3 次换视角二次确认未命中（疑似水面反光），"
                f"温和收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
            )
        return None

    def record_aim_outcome(
        self,
        aim_res: AimResult,
        *,
        candidate: FishShadow | None = None,
        now: float,
    ) -> str | None:
        """Update per-branch sensitivity from ground-truth reticle `hit_cast` / `on_target_miss`."""
        notes: list[str] = []
        for r_src in aim_res.rejected_sources:
            self._false_positive_count += 1
            prev_r = self.branch_scale(r_src)
            self._branch_bias[r_src] = min(self.MAX_SCALE, round(self._branch_bias.get(r_src, 1.0) + 0.08, 4))
            after_r = self.branch_scale(r_src)
            if abs(after_r - prev_r) >= 0.01:
                notes.append(f"{r_src}({prev_r:.2f}->{after_r:.2f})")

        src = aim_res.target_source or (candidate.source if candidate is not None else "primary")
        if aim_res.status == "hit_cast":
            self._hit_count += 1
            self._verify_reject = None
            self._last_activity_at = now
            self._last_relax_at = None
            cur_bias = self._branch_bias.get(src, 1.0)
            if cur_bias > 1.0:
                self._branch_bias[src] = max(1.0, round(cur_bias - 0.04, 4))
            if self._global_scale > 1.0:
                self._global_scale = max(1.0, round(self._global_scale - 0.04, 4))
            if notes:
                return f"瞄准过程中剔除误检分支并自动收紧：{', '.join(notes)}。"
            return None

        if aim_res.status == "cancelled" and aim_res.cancel_reason == "on_target_miss":
            self._false_positive_count += 1
            prev = self.branch_scale(src)
            cur_bias = self._branch_bias.get(src, 1.0)
            self._branch_bias[src] = min(self.MAX_SCALE, round(cur_bias + 0.09, 4))
            if self._global_scale < 1.0:
                self._global_scale = min(1.0, round(self._global_scale + 0.05, 4))
            after = self.branch_scale(src)
            if abs(after - prev) >= 0.01:
                return (
                    f"浮标覆盖目标但未亮实心环（确认非真鱼），"
                    f"在线收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
                )
        return None

    def diagnostic_tag(self) -> str:
        """Compact diagnostic suffix for patrol logs when online adaptation is active."""
        parts: list[str] = []
        if self._ocean.last_ocean_mode == "ema_tracked":
            parts.append(f"EMA海面追踪中(V≈{self._ocean.ema_v:.0f})")
        if abs(self._global_scale - 1.0) >= 0.01:
            parts.append(f"灵敏度系数 {self._global_scale:.2f}")
        if self._hit_count > 0 or self._false_positive_count > 0:
            parts.append(f"闭环命中/误检 {self._hit_count}/{self._false_positive_count}")
        return "，".join(parts)
