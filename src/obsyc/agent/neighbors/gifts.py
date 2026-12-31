"""What every neighbor loves, likes and dislikes, as the profile page in the game lists it, and the pictures of the things
among it. Read once per agent process, and nothing in it changes (``scripts/build_neighbor_gifts.py`` makes both files)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from types import MappingProxyType

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_icons import icon_atlas
from obsyc.paths import app_root

GIFT_LIST = app_root() / "resource" / "data" / "neighbor_gifts.json"
GIFT_ATLAS = app_root() / "resource" / "data" / "neighbor_gift_icons.npz"
REACTIONS = ("love", "like", "dislike")  # in the order of the game's page


@dataclass(frozen=True)
class Gifts:
    """What a neighbor thinks of alike: things the game shows by their picture, by name with their id, and tags."""

    items: Mapping[str, str]
    tags: tuple[str, ...]

    def key(self, name: str) -> str:
        """What the records know a thing or tag by (``neighbors.rs``): a thing by its id, for the game may give it
        another name, and a tag, which has none, by its name."""
        return self.items.get(name) or f"#{name}"


@dataclass(frozen=True)
class NeighborGifts:
    """One neighbor, and by ``REACTIONS`` what they think of gifts."""

    id: str  # as the handbook has it
    name: str
    gifts: Mapping[str, Gifts]


@cache
def _neighbor_gifts(path: Path) -> Mapping[str, NeighborGifts]:
    return MappingProxyType({row["name"]: NeighborGifts(row["id"], row["name"], MappingProxyType({
        kind: Gifts({name: number for number, name in row[kind]["items"].items()}, tuple(row[kind]["tags"])) for kind in REACTIONS}))
        for row in json.loads(path.read_bytes())})


def neighbor_gifts(path: Path = GIFT_LIST) -> Mapping[str, NeighborGifts]:
    """All neighbors by name."""
    return _neighbor_gifts(Path(path).resolve())


def gift_icons(path: Path = GIFT_ATLAS) -> Mapping[str, Frame]:
    """The things some neighbor loves or dislikes, by name -> RGBA picture."""
    return icon_atlas(path).by_name
