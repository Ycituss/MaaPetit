"""What is counted when it comes to how many there are of an ingredient: one way to say which units are meant (``StackKey``), what a
stack holds (``Stack``), and what went into a cook (``Used``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

NO_STARS = 0  # the star level of a material without star levels: its stacks show none (key "0")
STAR_LEVELS = (1, 2, 3)
QUALITY_NAMES = ("白色", "蓝色", "紫色", "金色")
QUALITIES = ("white", "blue", "purple", "gold")  # the same ranks, as the task's option and the look at a slot call them


@dataclass(frozen=True, order=True)
class StackKey:
    """One ingredient at one quality (background rank) and star level; sorts cheapest first."""

    rank: int
    stars: int
    name: str

    def describe(self) -> str:
        stars = f" {self.stars}★" if self.stars else ""
        return f"{self.name}（{QUALITY_NAMES[self.rank]}{stars}）"


class Stack(NamedTuple):
    """One stack, of a list of the game or on record, and the units it holds; None when its count did not read."""

    key: StackKey
    count: int | None


def units_in(stacks: Iterable[Stack], takes: Callable[[StackKey], bool]) -> dict[StackKey, int]:
    """The units in those of the ``stacks`` that may go in (``takes``), alike ones together. One whose count did not read has none."""
    units: dict[StackKey, int] = {}
    for key, count in stacks:
        if count and takes(key):
            units[key] = units.get(key, 0) + count
    return units


@dataclass(frozen=True)
class Used:
    """``units`` of ``name`` that went into a cook, with their background ``rank`` and star level as far as anybody saw
    which they were (None otherwise)."""

    name: str
    rank: int | None
    stars: int | None
    units: int


def one_each(units: Iterable[StackKey]) -> list[Used]:
    """The units that a tray was filled with, one a slot, as what was used."""
    return [Used(unit.name, unit.rank, unit.stars, 1) for unit in units]
