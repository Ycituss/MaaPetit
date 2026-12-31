"""The game's materials, which what an account has is counted by, and where in the game all there is of one can be seen.

Built from two bundled files under ``resource/data``, which the host reads as well (``obsyc-account/src/materials.rs``):

- ``material_prices.json``: every material by id, with its name, category, quality, prices and cooking tags
- ``item_places.json``: the places of the game that show what an account has, and the kinds of things each shows all of

It never touches the game window, input or account data, so any task can read it. All the items of the game, also those
that are no material, are in ``item_lists``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from types import MappingProxyType
from typing import Any

from obsyc.paths import app_root

DATA = app_root() / "resource" / "data"
STOVE = "stove"  # the list of all ingredients in free cooking


@dataclass(frozen=True, slots=True)
class Material:
    id: int
    name: str
    category: str
    quality: int
    sell_prices: tuple[int, ...]  # one for each star level, the lowest first
    cooking_tags: tuple[str, ...]
    buy_price: int | None


def _material(item: Mapping[str, Any]) -> Material:
    return Material(
        id=int(item["id"]),
        name=str(item["name"]),
        category=str(item["category"]),
        quality=int(item["quality"]),
        sell_prices=tuple(int(price) for price in item["sellPrices"]),
        cooking_tags=tuple(item.get("cookingTags") or ()),
        buy_price=item.get("buyPrice"),
    )


def parse_materials(table: Mapping[str, Any]) -> dict[int, Material]:
    """The materials of a decoded ``material_prices.json`` by id. Raises ``ValueError`` when two have one."""
    materials: dict[int, Material] = {}
    for item in table["items"]:
        material = _material(item)
        if material.id in materials:
            raise ValueError(f"Duplicate material id: {material.id}")
        materials[material.id] = material
    return materials


@cache
def load_materials() -> Mapping[int, Material]:
    """The bundled materials, read once."""
    return MappingProxyType(parse_materials(json.loads((DATA / "material_prices.json").read_text(encoding="utf-8-sig"))))


@cache
def load_places() -> Mapping[str, frozenset[str]]:
    """The kinds of things each place shows all of: the categories of the materials, and ``furniture`` and ``clothing``
    (``item_lists``); none where our lists do not have everything that can be there. The first one is the ``STOVE``, the
    others are the tabs of the backpack from the top, under their names in its record."""
    rows = json.loads((DATA / "item_places.json").read_text(encoding="utf-8-sig"))
    return MappingProxyType({place: frozenset(categories) for place, categories in rows.items()})
