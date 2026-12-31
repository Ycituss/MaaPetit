"""Strategy for small coastal seafood (0=虾, 1=蟹, 2=寄居蟹, 3=海胆, 4=贝壳)."""
from __future__ import annotations

from obsyc.agent.beachcombing.species.base import ChaseContext, SpeciesDecision, SpeciesStrategy
from obsyc.agent.beachcombing.tracking import FLEEING_SMALL
from obsyc.agent.beachcombing_ai import BeachDetection


class SmallSeafoodStrategy(SpeciesStrategy):
    """Walk with predictive lead for fleeing targets and no lead for stationary ones."""

    name = "small_seafood"
    priority_tier = 2
    cautious = False
    allow_rechase = True
    allow_lookback = True
    uses_release_catch = False

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        if target.class_id not in FLEEING_SMALL:
            return 0.0
        return 0.25 if raw_distance_px > 155.0 else 0.12

    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        if ctx.prompt_visible and (ctx.clamp_ready or ctx.target.class_id not in FLEEING_SMALL):
            return SpeciesDecision(
                action="catch_tap",
                move_mode="fine_align",
                allow_rechase=True,
                allow_lookback=True,
            )
        return SpeciesDecision(
            action="approach",
            move_mode="walk_chase",
            allow_strafe=ctx.in_arrival,
            lead_seconds=self.lead_seconds(ctx.target, ctx.raw_distance_px),
            allow_rechase=True,
            allow_lookback=True,
        )
