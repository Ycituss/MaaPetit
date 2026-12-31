"""Langoustine (5 side or back, 6 front)."""
from __future__ import annotations

from obsyc.agent.beachcombing.species.base import LobsterStrategy
from obsyc.agent.beachcombing.tracking import LANGOUSTINE_FRONT, target_priority


class LangoustineStrategy(LobsterStrategy):
    name = "langoustine"
    priority_tier = target_priority(LANGOUSTINE_FRONT)
