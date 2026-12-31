"""Clawed lobster (7 side, 8 front, 9 raised claws)."""
from __future__ import annotations

from obsyc.agent.beachcombing.species.base import LobsterStrategy
from obsyc.agent.beachcombing.tracking import CLAWED_RAISED, target_priority


class ClawedLobsterStrategy(LobsterStrategy):
    name = "clawed_lobster"
    priority_tier = target_priority(CLAWED_RAISED)
