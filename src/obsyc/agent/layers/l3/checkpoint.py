"""Macro preconditions and checkpoints (draft v1.2, 014 and 015).

A macro declares, as data, the facts its next input and its completion depend on. At a
safe point it hands the checkpoint one evidence function per fact; they are asked in the
declared order and only until one fails, so evidence that cannot change the decision is
never gathered, and checks that only explain a failure stay on the failure path.

Each fact answers True (positive evidence it holds), False (positive evidence it does
not) or None (not enough evidence: the macro waits and looks again, it never guesses).
The verdict is one of three: continue, end with the failed requirement's reason, or not
sure yet. What a reason means for the task (skip the dish, end the plan) is decided by
the flow that started the macro, not here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Requirement:
    fact: str    # the key of its evidence function
    label: str   # what must hold, for logs and docs
    reason: str  # the stop reason when it does not hold


@dataclass(frozen=True)
class Verdict:
    failed: Requirement | None = None
    unsure: bool = False

    @property
    def go(self) -> bool:
        return self.failed is None


def checkpoint(requirements: Sequence[Requirement], evidence: Mapping[str, Callable[[], bool | None]]) -> Verdict:
    """Ask each requirement's evidence in order; stop at the first that does not hold."""
    for requirement in requirements:
        holds = evidence[requirement.fact]()
        if holds is None:
            return Verdict(requirement, unsure=True)
        if not holds:
            return Verdict(requirement)
    return Verdict()
