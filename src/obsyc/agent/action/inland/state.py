from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Literal
from obsyc.agent.coastal_vision import AimResult, FishShadow, RouteRecast
from obsyc.agent.fishing_bite import BiteSessionStats
from obsyc.agent.fishing_shared import FishingEatMetrics
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_fishing_vision import INLAND_LOWER_READY_MIN_Y, INLAND_READY_MAX_DIST_PX


@dataclass(frozen=True)
class InlandLakeFishingResult:
    succeeded: bool
    catches: int
    casts: int
    eats: int
    grid_steps: int
    stop_reason: str


_AIM_WINDOW_DEFAULT_S = 4.5
_AIM_WINDOW_FLOOR_S = 3.2
_AIM_WINDOW_MARGIN_S = 1.5
_AIM_WINDOW_MIN_SAMPLES = 6
_AIM_WINDOW_MOVED_PX = 36.0


@dataclass
class _PondAimWindow:
    """Only shorten ordinary pond aim attempts after a run of quick hits on this device."""

    recent: deque[float] = field(default_factory=lambda: deque(maxlen=_AIM_WINDOW_MIN_SAMPLES))

    @staticmethod
    def eligible(target: FishShadow) -> bool:
        return (
            not target.is_gold and target.dist_to_player <= INLAND_READY_MAX_DIST_PX
            and target.cy < INLAND_LOWER_READY_MIN_Y
        )

    def timeout(self, target: FishShadow) -> float:
        if not self.eligible(target) or len(self.recent) < _AIM_WINDOW_MIN_SAMPLES:
            return _AIM_WINDOW_DEFAULT_S
        # Keep a clear margin above the slowest recent hit for a late correction.
        return min(
            _AIM_WINDOW_DEFAULT_S,
            max(_AIM_WINDOW_FLOOR_S, max(self.recent) + _AIM_WINDOW_MARGIN_S),
        )

    def observe(self, target: FishShadow, result: AimResult, elapsed: float) -> str:
        """Return a reason when diagnostics-worthy history was cleared."""
        if result.status != "hit_cast" or result.cancel_reason is not None:
            had_history = bool(self.recent)
            self.recent.clear()
            return "cleared" if had_history else ""
        if not self.eligible(target) or elapsed <= 0:
            return ""
        moved = False
        box = result.target_box
        if box is not None:
            final_x = float(box[0]) + float(box[2]) * 0.5
            final_y = float(box[1]) + float(box[3]) * 0.5
            moved = math.hypot(final_x - float(target.cx), final_y - float(target.cy)) > _AIM_WINDOW_MOVED_PX
        if moved:
            self.recent.clear()
            return "moving"
        # Unverified hits (no target_box) cannot prove the target stayed put.
        if box is None:
            return ""
        self.recent.append(elapsed)
        return "recorded"


@dataclass
class _SessionCounters:
    casts: int = 0
    catches: int = 0
    eats: int = 0
    gold_catches: int = 0
    new_catches: int = 0
    aim_cancels: int = 0
    cancel_reasons: Counter[str] = field(default_factory=Counter)
    escaped: int = 0
    misses: int = 0
    miss_causes: Counter[str] = field(default_factory=Counter)
    stop_reason: str = ""
    telemetry_stop_reason: str = ""
    eat_metrics: FishingEatMetrics = field(default_factory=FishingEatMetrics)
    bite_stats: BiteSessionStats = field(default_factory=BiteSessionStats)
    range_retry: RouteRecast | None = None
    flick_window: _PondAimWindow = field(default_factory=_PondAimWindow)
    hud_recheck_false_stops: int = 0

    @property
    def bank_failed(self) -> bool:
        return self.telemetry_stop_reason in ("no_start_bank", "bank_lost", "bank_rejoin_failed")


@dataclass
class _PatrolPopupState:
    """Per-session popup and HUD-occlusion guard state aligned with coastal patrol."""

    consecutive_skip_ticks: int = 0
    dialogue_recovery_failures: int = 0
    last_incoming_call_check_at: float = -999.0
    last_visit_request_check_at: float = -999.0
    visit_request_nickname: str = ""
    visit_request_seen_at: float = -999.0
    visit_request_last_click_at: float = -999.0
    visit_request_clicked_name: str = ""
    next_social_popup_check_at: float = -999.0
    blurred_rod_occluded_streak: int = 0
    next_blurred_recovery_at: float = -999.0
    hidden_hud_miss_streak: int = 0
    hidden_hud_diag_logged: bool = False
    retract_attempts: int = 0
    next_vitality_check_at: float = -999.0
    last_vitality_ocr_at: float = -999.0


@dataclass(frozen=True)
class _FishAttemptOutcome:
    status: Literal["caught", "cancelled", "retry_route", "miss", "stop", "stopped", "network_recovered", "network_failed"]
    cancel_reason: str | None = None


@dataclass(frozen=True)
class _ShoreApproachResult:
    target: FishShadow | None
    frame: Frame
    keys: tuple[str, ...]
    moved_pulses: int
    cum_dx: float
    cum_dy: float
    hit_airwall: bool
    water_mask: Frame | None = None
