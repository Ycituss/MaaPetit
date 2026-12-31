"""Read-only cooking catalog: recipes, slot candidates and unlocks, with the materials they take (``shared.materials``).

Built from the bundled data files under ``resource/data``. It never touches the
game window, input or account data, so any task can read it. New cooking code
reads the data through here instead of opening the files itself.

- ``cuisine_recipes.json``: recipes and their slot definitions
- ``cuisine_slot_items.json``: the materials each slot accepts, by name
- ``cuisine_unlocks.json``: how each recipe is unlocked
- ``ingredient_tiers.json``: how hard each ingredient is to come by (``load_tiers``)
- ``cuisine_renamed.json``: what recipes were called before the game renamed them
- ``ingredient_kinds.json``: whole kinds of ingredients, which 单独保留 takes in one row

Recipes have no numeric id in the data yet, so they are keyed by name; the name
is also the recipe's id in ``cuisine_recipes.json`` and in the account record. A
record or a plan may still have the name from before the game changed it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Literal

from obsyc.agent.shared.materials import Material, parse_materials
from obsyc.paths import app_root

RANK_COLOURS = ("白", "蓝", "紫", "金")  # the qualities, as the background of a stack shows them
# The tabs of the ingredient list at the stove, from the first: their label, and the cooking tags of what is under each.
INVENTORY_TABS = (
    ("全部", set()),
    ("水果类", set("any_fruit apple avocado blue_fruit blueberry cactus_fruit dragon_fruit green_fruit mango melon passion_fruit pineapple plum red_fruit strawberry yellow_fruit".split())),
    ("鲜花", {"flower"}),
    ("水生生物", {"any_fish", "freshwater_fish", "sea_fish"}),
    ("海岸生物", {"any_seafood", "crab", "lobster", "sea_urchin", "shellfish", "shrimp"}),
    ("谷物", {"any_grain", "corn", "rice", "wheat"}),
    ("蔬菜类", set("any_veg bamboo_shoot cabbage carrot chili cucumber eggplant garlic green_veg mushroom potato red_veg tomato yellow_veg".split())),
    ("其他", {"egg", "meat", "milk"}),
)

type SlotQuality = Literal["normal", "purple", "gold"]
type UnlockKind = Literal["level", "free_cooking", "neighbor_or_quest"]

_LEVEL = re.compile(r"烹饪等级 (\d+)")
_FREE_COOKING = "通过自由烹饪探索"
_NEIGHBOR_OR_QUEST = "邻友或任务食谱"
# Checked in game: a juicer takes shellfish and eggs but none of these. Milk is in juicer recipes.
_JUICER_BANNED_TAGS = frozenset({
    "any_fish", "freshwater_fish", "sea_fish", "any_seafood", "crab", "shrimp", "lobster", "sea_urchin", "meat",
})


@dataclass(frozen=True, slots=True)
class Slot:
    label: str
    accepts: tuple[str, ...]
    quality: SlotQuality
    # Candidate names as the data file lists them, without repeats. None when the
    # data has no list for this recipe (奇迹盛宴, 神秘料理 and a few 秘制 dishes).
    names: tuple[str, ...] | None
    # The same candidates by material id, in that order; names the material table
    # does not know yet are left out here and listed in ``unknown``.
    candidates: tuple[int, ...] | None
    unknown: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Tier:
    """A step in how hard the ingredients of one kind are to come by."""

    kind: str  # fruit, vegetable, fish or flower
    id: str
    level: int  # from 1, the easiest of the kind
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unlock:
    kind: UnlockKind
    level: int | None
    source: str | None
    text: str


@dataclass(frozen=True, slots=True)
class Recipe:
    name: str
    category: str
    appliance: str
    quality: str
    stamina: int
    tags: tuple[str, ...]
    slots: tuple[Slot, ...]
    unlock: Unlock | None


@dataclass(frozen=True, slots=True)
class IngredientKind:
    """A whole kind of ingredients, such as 所有鱼类. The client reads the same table (``catalog/ingredientKinds.ts``)."""

    name: str  # as the log and the Chinese page call it
    tags: frozenset[str]  # an ingredient with one of these cooking tags belongs to it


class CookingCatalog:
    """Materials by id and recipes by name. Immutable once built."""

    def __init__(self, materials: Mapping[int, Material], recipes: Mapping[str, Recipe]):
        self.materials: Mapping[int, Material] = MappingProxyType(dict(materials))
        self.recipes: Mapping[str, Recipe] = MappingProxyType(dict(recipes))
        by_name: dict[str, list[int]] = {}
        for material in self.materials.values():
            by_name.setdefault(material.name, []).append(material.id)
        self._by_name = {name: tuple(ids) for name, ids in by_name.items()}
        using: dict[int, list[Recipe]] = {}
        for recipe in self.recipes.values():
            seen = set()
            for slot in recipe.slots:
                for material_id in slot.candidates or ():
                    if material_id not in seen:
                        seen.add(material_id)
                        using.setdefault(material_id, []).append(recipe)
        self._using = {material_id: tuple(found) for material_id, found in using.items()}

    def material_ids(self, name: str) -> tuple[int, ...]:
        """All ids with this name. A few names repeat across categories."""
        return self._by_name.get(name, ())

    def recipes_using(self, material_id: int) -> tuple[Recipe, ...]:
        """Recipes with a slot that lists this material, in data order."""
        return self._using.get(material_id, ())


def parse_unlock(text: str) -> Unlock:
    if match := _LEVEL.fullmatch(text):
        return Unlock("level", int(match.group(1)), None, text)
    if text == _FREE_COOKING:
        return Unlock("free_cooking", None, None, text)
    head, _, source = text.partition(" · ")
    if head == _NEIGHBOR_OR_QUEST:
        return Unlock("neighbor_or_quest", None, source or None, text)
    raise ValueError(f"Unknown recipe unlock text: {text!r}")


def is_material_allowed_for_appliance(material: Material, appliance: str) -> bool:
    """A juicer takes no fish, meat or seafood other than shellfish; other tools take everything."""
    if appliance == "juicer":
        if material.category == "aquatic":
            return False
        if "shellfish" not in material.cooking_tags and _JUICER_BANNED_TAGS.intersection(material.cooking_tags):
            return False
    return True


def _resolve(name: str, by_name: Mapping[str, list[Material]]) -> int | None:
    """The one material a candidate name stands for; None when the table lacks it."""
    found = by_name.get(name, [])
    if len(found) > 1:
        # Candidate lists name materials, so a repeated name (竹子) cannot be told apart.
        raise ValueError(f"Slot candidate {name!r} names {len(found)} materials")
    return found[0].id if found else None


def parse_catalog(
    material_prices: Mapping[str, Any],
    recipes: list[Mapping[str, Any]],
    slot_items: Mapping[str, list[list[str]]],
    unlocks: Mapping[str, str],
) -> CookingCatalog:
    """Build the catalog from the decoded data files. Raises ValueError on bad data."""
    materials = parse_materials(material_prices)
    by_name: dict[str, list[Material]] = {}
    for material in materials.values():
        by_name.setdefault(material.name, []).append(material)

    built: dict[str, Recipe] = {}
    for entry in recipes:
        name = str(entry["name"])
        if name in built:
            raise ValueError(f"Duplicate recipe: {name!r}")
        if str(entry.get("id", name)) != name:
            raise ValueError(f"Recipe {name!r} has id {entry['id']!r}; the catalog keys recipes by name")
        appliance = str(entry["appliance"])
        lists = slot_items.get(name)
        definitions = entry["ingredients"]
        if lists is not None and len(lists) != len(definitions):
            raise ValueError(f"Recipe {name!r} has {len(definitions)} slots but {len(lists)} candidate lists")
        slots = []
        for index, definition in enumerate(definitions):
            names: tuple[str, ...] | None = None
            candidates: tuple[int, ...] | None = None
            unknown: list[str] = []
            if lists is not None:
                raw_names = tuple(dict.fromkeys(str(candidate) for candidate in lists[index]))
                kept_names: list[str] = []
                ids: list[int] = []
                for candidate in raw_names:
                    material_id = _resolve(candidate, by_name)
                    if material_id is None:
                        kept_names.append(candidate)
                        unknown.append(candidate)
                    elif is_material_allowed_for_appliance(materials[material_id], appliance):
                        kept_names.append(candidate)
                        if material_id not in ids:
                            ids.append(material_id)
                names = tuple(kept_names)
                candidates = tuple(ids)
            slots.append(Slot(
                label=str(definition["label"]),
                accepts=tuple(definition["accepts"]),
                quality=definition["quality"],
                names=names,
                candidates=candidates,
                unknown=tuple(unknown),
            ))
        text = unlocks.get(name)
        built[name] = Recipe(
            name=name,
            category=str(entry["category"]),
            appliance=appliance,
            quality=str(entry["quality"]),
            stamina=int(entry["stamina"]),
            tags=tuple(entry["tags"]),
            slots=tuple(slots),
            unlock=parse_unlock(text) if text is not None else None,
        )
    strays = sorted(set(slot_items).union(unlocks).difference(built))
    if strays:
        raise ValueError(f"Candidate or unlock data for unknown recipes: {strays}")
    return CookingCatalog(materials, built)


@cache
def _load(data_dir: Path) -> CookingCatalog:
    def read(name: str, default: Any = None) -> Any:
        path = data_dir / name
        if default is not None and not path.is_file():
            return default
        return json.loads(path.read_text(encoding="utf-8-sig"))

    # Candidate lists and unlocks are optional: without them the slots and
    # unlocks are simply unknown, and the rest of the catalog still loads.
    return parse_catalog(
        read("material_prices.json"),
        read("cuisine_recipes.json"),
        read("cuisine_slot_items.json", {}),
        read("cuisine_unlocks.json", {}),
    )


def load_catalog(data_dir: Path | None = None) -> CookingCatalog:
    """The bundled catalog, read once per directory."""
    return _load((data_dir or app_root() / "resource" / "data").resolve())


@cache
def _load_tiers(path: Path) -> Mapping[str, tuple[Tier, ...]]:
    kinds = json.loads(path.read_text(encoding="utf-8-sig"))["kinds"]
    return MappingProxyType({kind: tuple(
        Tier(kind, str(tier["id"]), level, tuple(tier["names"])) for level, tier in enumerate(tiers, 1)
    ) for kind, tiers in kinds.items()})


def load_tiers(data_dir: Path | None = None) -> Mapping[str, tuple[Tier, ...]]:
    """The tiers of each kind of ingredient, the easiest to come by first. An ingredient is in one
    of them; 肉, 蛋 and 奶 are in none, they come from the shop (``Material.buy_price``)."""
    return _load_tiers((data_dir or app_root() / "resource" / "data").resolve() / "ingredient_tiers.json")


@cache
def proficiency_portions() -> Mapping[str, int | None]:
    """Effective portions to fill a day or reach 掌握 by dish quality. Purple is not known yet."""
    path = app_root() / "resource" / "data" / "cuisine_proficiency.json"
    return MappingProxyType(json.loads(path.read_text(encoding="utf-8-sig")))


@cache
def load_renamed() -> Mapping[str, str]:
    """The names that recipes had before, each with the one of today. The host and the pages read the same table."""
    return MappingProxyType(json.loads((app_root() / "resource" / "data" / "cuisine_renamed.json").read_text(encoding="utf-8-sig")))


@cache
def load_kinds() -> Mapping[str, IngredientKind]:
    """The bundled kinds of ingredients by id. A table that does not read is an error: a reserve for a whole kind would
    be taken for an ingredient nobody knows, and its food used up."""
    rows = json.loads((app_root() / "resource" / "data" / "ingredient_kinds.json").read_text(encoding="utf-8-sig"))
    return MappingProxyType({kind: IngredientKind(row["label"]["zh-CN"], frozenset(row["tags"])) for kind, row in rows.items()})
