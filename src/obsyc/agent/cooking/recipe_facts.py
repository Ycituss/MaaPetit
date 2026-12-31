"""What the game catalog says of the dishes and ingredients, by the names 自动做菜 goes by."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from obsyc.agent.cooking.catalog import INVENTORY_TABS, CookingCatalog, IngredientKind, load_catalog, load_kinds, load_renamed, proficiency_portions
from obsyc.agent.cooking.names import recipe_key
from obsyc.agent.cooking.stock.units import NO_STARS, STAR_LEVELS

LISTED = ("simple", "signature", "banquet", "secret")  # the recipe list's tabs
FREE_ONLY = "free"  # dishes made only in free cooking


@dataclass(frozen=True)
class Recipes:
    category: Mapping[str, str]  # id → record category
    slots: Mapping[str, Sequence[Sequence[str]]] = field(default_factory=dict)  # id → names each slot accepts
    materials: Mapping[str, str] = field(default_factory=dict)  # material id → name
    tags: Mapping[str, Sequence[str]] = field(default_factory=dict)  # material name → cooking tags
    starred: frozenset[str] = frozenset()  # names of the materials with star levels (1★ to 3★)
    quality: Mapping[str, int] = field(default_factory=dict)  # material name → quality rank (the lowest of a shared name)
    kinds: Mapping[str, IngredientKind] = field(default_factory=load_kinds)  # whole kinds of ingredients, by id
    dish_quality: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, catalog: CookingCatalog | None = None) -> "Recipes":
        """From the game catalog (the bundled one by default). A material with star levels has a
        price for each of them."""
        catalog = catalog or load_catalog()
        materials = catalog.materials.values()
        quality: dict[str, int] = {}
        for material in materials:
            quality[material.name] = min(material.quality, quality.get(material.name, material.quality))
        return cls({name: recipe.category for name, recipe in catalog.recipes.items()},
                   {name: [slot.names or () for slot in recipe.slots] for name, recipe in catalog.recipes.items()
                    if any(slot.names is not None for slot in recipe.slots)},
                   {str(material.id): material.name for material in materials},
                   {material.name: material.cooking_tags for material in materials},
                   frozenset(material.name for material in materials if len(material.sell_prices) == len(STAR_LEVELS)),
                   quality, dish_quality={name: recipe.quality for name, recipe in catalog.recipes.items()})

    def daily_portions(self, dish: str) -> int | None:
        return proficiency_portions().get(self.dish_quality.get(dish, ""))

    def names(self, category: str) -> set[str]:
        return {name for name, tab in self.category.items() if tab == category}

    def resolve(self, text: str) -> str | None:
        """The dish a typed or saved name means, also one from before the game renamed it."""
        renamed, written = load_renamed(), text.strip()
        names = (renamed.get(name, name) for name in (written, recipe_key(written)))
        return next((name for name in names if name in self.category), None)

    @cached_property
    def _ingredients(self) -> dict[str, str]:
        names = set(self.materials.values()) | {name for slots in self.slots.values() for slot in slots
                                                for name in slot}
        return {recipe_key(name): name for name in sorted(names)}

    def ingredient(self, text: str) -> str | None:
        """The ingredient a typed name means (Traditional glyphs and full-width forms too)."""
        name = text.strip()
        if not name:
            return None
        return name if name in self._ingredients.values() else self._ingredients.get(recipe_key(name))

    def of_kind(self, kind: IngredientKind) -> list[str]:
        """The ingredients that belong to ``kind``, by name."""
        return [name for name, tags in self.tags.items() if not kind.tags.isdisjoint(tags)]

    def levels(self, name: str) -> tuple[int, ...]:
        """The star levels an ingredient has: ``NO_STARS`` alone for one without."""
        return STAR_LEVELS if name in self.starred else (NO_STARS,)

    def tab(self, name: str) -> int:
        """The slot list's tab (``INVENTORY_TABS`` index) an ingredient sits under; 0 (全部)
        when its tags name none."""
        tags = set(self.tags.get(name, ()))
        return next((index for index, (_, group) in enumerate(INVENTORY_TABS) if index and tags & group), 0)
