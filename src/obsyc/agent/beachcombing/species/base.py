"""Base interface and typed decision model for per-species beachcombing strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from obsyc.agent.beachcombing.tracking import CLAWED_LOBSTER, CLAWED_RAISED, lobster_warning
from obsyc.agent.beachcombing_ai import BeachDetection


@dataclass(frozen=True)
class ChaseContext:
    """Snapshot of the current chase tick passed to a species strategy."""

    target: BeachDetection
    prompt_visible: bool
    holding_primary: bool
    in_catch_zone: bool
    misses: int
    was_waiting_pose: bool
    raw_distance_px: float
    in_arrival: bool
    strafe_dir: str | None
    clamp_ready: bool = True
    occluded_by_player: bool = False


@dataclass(frozen=True)
class SpeciesDecision:
    """Action directive emitted by a species strategy for the current chase frame."""

    action: str  # "approach" | "wait_pose" | "start_sneak" | "catch_tap" | "catch_release"
    move_mode: str  # "walk_chase" | "fine_align" | "sneak"
    allow_strafe: bool = False
    lead_seconds: float = 0.0
    hold_primary: bool = False
    allow_rechase: bool = True
    allow_lookback: bool = True
    log_message: str | None = None


class SpeciesStrategy(ABC):
    """Per-species capture behavior contract (分种类策略基类)."""

    name: str
    priority_tier: int
    cautious: bool = False
    allow_rechase: bool = True
    allow_lookback: bool = True
    uses_release_catch: bool = False
    prompt_sufficient: bool = False

    def should_brake_on_entry(self, target: BeachDetection, *, prompt_visible: bool) -> bool:
        """Whether entering pursuit on this target should immediately stop movement & drop sprint."""
        return prompt_visible

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        """Kalman Lead-Intercept lookahead time (0.0 for slow/cautious species)."""
        return 0.0

    @abstractmethod
    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        """Return the per-tick action directive for this species."""


class LobsterStrategy(SpeciesStrategy):
    """Hold the tongs to sneak. A warning freezes movement without releasing the tongs."""

    cautious = True
    uses_release_catch = True
    allow_rechase = False

    def should_brake_on_entry(self, target: BeachDetection, *, prompt_visible: bool) -> bool:
        return True

    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        warning = lobster_warning(ctx.target)
        if warning is not None:
            if warning == CLAWED_RAISED:
                message = "螯龙虾举钳，停步等待。"
            elif ctx.target.class_id in CLAWED_LOBSTER:
                message = "螯龙虾位置识别到海螯虾正面，保持锁定并停步等待。"
            else:
                message = "海螯虾正面朝向角色，停步等待。"
            return SpeciesDecision(
                action="wait_pose",
                move_mode="sneak",
                hold_primary=True,
                allow_rechase=False,
                allow_lookback=False,
                log_message=message,
            )
        if not ctx.holding_primary:
            return SpeciesDecision(
                action="start_sneak", move_mode="sneak", hold_primary=True, allow_rechase=False,
            )
        close_enough = ctx.in_catch_zone or ctx.raw_distance_px <= 360.0 or ctx.target.center[1] >= 200.0
        # The controller rejects ambiguous icons during a sweep and verifies persistent
        # prompts after a long occlusion. The warning check above always wins.
        visible_or_occluded = ctx.misses == 0 or ctx.occluded_by_player
        ready = ctx.prompt_visible and (self.prompt_sufficient or (close_enough and visible_or_occluded))
        return SpeciesDecision(
            action="catch_release" if ready else "approach",
            move_mode="sneak",
            hold_primary=not ready,
            allow_rechase=self.allow_rechase,
        )
