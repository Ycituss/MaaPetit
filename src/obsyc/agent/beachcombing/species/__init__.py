"""Species strategy registry dispatching class IDs (0..10) to specialized capture strategies."""
from __future__ import annotations

from obsyc.agent.beachcombing.species.base import ChaseContext, LobsterStrategy, SpeciesDecision, SpeciesStrategy
from obsyc.agent.beachcombing.species.clawed_lobster import ClawedLobsterStrategy
from obsyc.agent.beachcombing.species.langoustine import LangoustineStrategy
from obsyc.agent.beachcombing.species.small_seafood import SmallSeafoodStrategy
from obsyc.agent.beachcombing.tracking import CLAWED_LOBSTER, LANGOUSTINE, SPINY_LOBSTER, target_priority


class SpinyLobsterStrategy(LobsterStrategy):
    """Class 10 has no separate warning pose. Sneak until the catch prompt appears."""

    name = "spiny_lobster"
    prompt_sufficient = True
    priority_tier = target_priority(SPINY_LOBSTER)


_SPINY_STRATEGY = SpinyLobsterStrategy()
_SMALL_STRATEGY = SmallSeafoodStrategy()
_LANGOUSTINE_STRATEGY = LangoustineStrategy()
_CLAWED_STRATEGY = ClawedLobsterStrategy()


def get_species_strategy(class_id: int) -> SpeciesStrategy:
    """Return the dedicated capture strategy instance for a catchable class ID (`0..10`)."""
    if class_id in LANGOUSTINE:
        return _LANGOUSTINE_STRATEGY
    if class_id in CLAWED_LOBSTER:
        return _CLAWED_STRATEGY
    if class_id == SPINY_LOBSTER:
        return _SPINY_STRATEGY
    return _SMALL_STRATEGY


__all__ = [
    "ChaseContext",
    "ClawedLobsterStrategy",
    "LangoustineStrategy",
    "SmallSeafoodStrategy",
    "SpinyLobsterStrategy",
    "SpeciesDecision",
    "SpeciesStrategy",
    "get_species_strategy",
]
