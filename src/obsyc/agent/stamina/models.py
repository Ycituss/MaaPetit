"""Typed recovery outcomes and per-task counters."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from obsyc.agent.img_types import Frame

if TYPE_CHECKING:
    from .vision import _FoodRuntime


@dataclass
class FoodBagBackoff:
    """Count confirmed bag openings across eat sessions, not individual Esc retries."""

    openings: int = 0
    LIMIT = 3

    @property
    def paused(self) -> bool:
        return self.openings >= self.LIMIT

    def record(self, runtime: _FoodRuntime) -> None:
        self.openings += 1
        if self.openings == self.LIMIT:
            runtime.log("连续 3 次进食打开食物背包，已暂停自动进食，请手动进食并检查游戏键位。")

    def reset(self) -> None:
        self.openings = 0


@dataclass
class FoodBagGuard:
    """One post-Z window. Three consecutive matches per Esc, at most two Esc presses."""

    hits: int = 0
    presses: int = 0
    retry_at: float = 0.0
    POLL_S = 0.18

    def should_close(self, visible: bool, now: float) -> bool:
        if not visible or now < self.retry_at or self.presses >= 2:
            self.hits = 0
            return False
        self.hits += 1
        if self.hits < 3:
            return False
        self.hits = 0
        self.presses += 1
        self.retry_at = now + 1.0
        return True


class EatFailure(StrEnum):
    DISABLED = "eat_disabled"
    LIMIT = "eat_attempt_limit"
    EMPTY = "eat_food_empty"
    BAG = "eat_bag_opened"
    KEY = "eat_key_failed"
    REJECTED = "eat_rejected"
    RECOVERY = "eat_recovery_failed"
    TIMEOUT = "eat_precheck_timeout"
    OVERLAY = "eat_overlay_blocked"
    TOOL = "eat_tool_busy"
    HIDDEN = "eat_hud_hidden"


@dataclass
class EatDiagnostics:
    """只记录本次进食的观测，不参与按键、重试或恢复判断。"""

    stop_reason: str = "进食后未能确认体力恢复"
    pre_retries: int = 0
    bag_openings: int = 0
    key_failures: int = 0
    rejections: int = 0
    press_attempts: int = 0
    failure_code: EatFailure = EatFailure.RECOVERY

    def set_failure(self, code: EatFailure, message: str) -> None:
        self.failure_code = code
        self.stop_reason = message


@dataclass(frozen=True)
class PreEatTimeout:
    attempt: int
    retries: int
    elapsed_s: float
    from_toast: bool
    blocked: bool
    sent: int
    final: bool
    deadline: float
    failure: str = ""
    source: str = ""

    @property
    def trigger_source(self) -> str:
        if self.source:
            return self.source
        return StaminaTrigger.TOAST.value if self.from_toast else StaminaTrigger.HUNGER.value


@dataclass
class EatMetrics:
    """Per-task counts only. No frames, OCR results, or free-form reasons leave the local diagnostics."""

    counts: Counter[str] = field(default_factory=Counter)
    failure: EatFailure | None = None

    grace_until: float = 0.0
    recovered_frames: int = 0
    timed_out: bool = False

    @property
    def blocked(self) -> bool:
        return self.failure not in (None, EatFailure.DISABLED, EatFailure.EMPTY)

    @property
    def stop_code(self) -> str:
        return "pre_eat_timeout" if self.timed_out else "eat_failed" if self.blocked else "stamina_exhausted"

    def record_stop(self, code: EatFailure) -> None:
        self.failure = code

    def summary(self) -> dict[str, object]:
        # Keep the counters one level below metrics: the serializer limits width to 32 and depth to 3.
        out: dict[str, object] = {}
        if self.counts:
            out["eat_stats"] = dict(self.counts)
        if self.failure:
            out["eat_failure_reason"] = self.failure.value
        return out


@dataclass(frozen=True)
class StaminaReady:
    frame: Frame
    eats_added: int = 0
    released: bool = False


@dataclass(frozen=True)
class StaminaExhausted:
    frame: Frame
    stop_reason: str


@dataclass(frozen=True)
class StaminaDepleted(StaminaExhausted):
    """Expected termination, including an empty slot or disabled auto-eating."""


@dataclass(frozen=True)
class StaminaBlocked(StaminaExhausted):
    failure: EatFailure


@dataclass(frozen=True)
class StaminaStopped(StaminaExhausted):
    stop_reason: str = "手动停止"


StaminaOutcome = StaminaReady | StaminaDepleted | StaminaBlocked | StaminaStopped


class StaminaTrigger(StrEnum):
    HUNGER = "hunger_zero"
    TOAST = "toast"
    PORTABLE = "portable_gauge"
    VITALITY = "multiplayer_vitality"


@dataclass(frozen=True)
class ToolIdlePolicy:
    is_idle: Callable[[Frame], bool] | None = None
    release_controls: Callable[[], object] = lambda: None
    dialogue: Callable[[Frame], bool] | None = None
    active: Callable[[Frame], bool] | None = None
    label: str = ""
    strategy: str = ""
    # Opt in only for a bounded, visually tracked crossing. No new movement
    # may be started by the food engine.
    continue_moving: Callable[[Frame], bool] | None = None
