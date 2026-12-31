"""How the names of dishes and ingredients that were read on the screen are compared with those of the catalog, and which material the
name of an ingredient means."""

from __future__ import annotations

from collections.abc import Collection
import re
from typing import Any
import unicodedata

from obsyc.agent.cooking.catalog import CookingCatalog, load_catalog
from obsyc.agent.zh_text import normalize_zh_recipe_name

# How well the game has a dish by now, in its words (``record.PROFICIENCY_LEVELS``)
PROFICIENCY_NAMES = {0: "待掌握", 1: "入门", 2: "掌握", 3: "熟练", 4: "完美"}


def recipe_key(text: str) -> str:
    """A dish or ingredient name as it is compared: no punctuation, one width and case, and the
    Chinese variants of OCR and the Traditional client folded together."""
    cleaned = re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text)).casefold()
    return normalize_zh_recipe_name(cleaned)


class MaterialIndex:
    """Ingredient name and background rank to material id, from the game catalog's materials."""

    def __init__(self, items: list[dict[str, Any]]):
        self._by_name: dict[str, list[tuple[int, int]]] = {}
        for item in items:
            self._by_name.setdefault(str(item["name"]), []).append((int(item["id"]), int(item.get("quality", 0))))

    @classmethod
    def load(cls, catalog: CookingCatalog | None = None) -> "MaterialIndex":
        """From the game catalog (the bundled one by default)."""
        materials = (catalog or load_catalog()).materials.values()
        return cls([{"id": material.id, "name": material.name, "quality": material.quality} for material in materials])

    def candidates(self, without: Collection[int] = ()) -> dict[int, frozenset[str]]:
        """Names a stack of each background rank can be: those of the same quality, ``without`` the materials that are
        surely not in the bag (``collected.not_collected``)."""
        by_rank: dict[int, set[str]] = {}
        for name, entries in self._by_name.items():
            for material_id, quality in entries:
                if material_id not in without:
                    by_rank.setdefault(quality, set()).add(name)
        return {rank: frozenset(names) for rank, names in by_rank.items()}

    def materials(self, name: str) -> list[tuple[int, int]]:
        """Every material with this name, as (id, background rank)."""
        return [*self._by_name.get(name, [])]

    def material_id(self, name: str, rank: int) -> int | None:
        """The material with this name; a duplicate name (竹子) is told apart by its background rank."""
        entries = self._by_name.get(name, [])
        if len(entries) == 1:
            return entries[0][0]
        matching = [entry for entry in entries if entry[1] == rank]
        return matching[0][0] if len(matching) == 1 else None
