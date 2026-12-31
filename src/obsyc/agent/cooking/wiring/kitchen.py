"""Shared assembly of the cooking components over one L1 adapter.

The task modules (``inventory_scan``, ``recipe_scan``, ``auto_cook``, ``value_cook``)
call these per callback. Every component built for one callback shares the adapter passed
in, so an input sent through any of them makes the others' observations stale. The read-only
pictures come from ``cooking.ingredient_pictures``, loaded once per process and shared by every
callback; what changes during a run is built anew for each.
"""

from __future__ import annotations

from pathlib import Path

from obsyc.agent.cooking.ingredient_pictures import ingredient_pictures
from obsyc.agent.cooking.free.l2.free import FreeCookingVision
from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
from obsyc.agent.cooking.slots.l2.picker import IngredientPicker
from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeListVision
from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.ingredients.l3.ingredient_list import IngredientListMacros
from obsyc.agent.cooking.recipes.l3.recipe_list import RecipeListMacros
from obsyc.agent.cooking.slots.l3.slots import SlotMacros
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.vision.dish_pictures import DishAtlas
from obsyc.agent.layers.l1 import BasicOps
from obsyc.agent.shared.item_icons import INGREDIENT_ATLAS

ATLAS = INGREDIENT_ATLAS


def ingredient_list_macros(ops: BasicOps, atlas_path: Path = ATLAS) -> IngredientListMacros:
    """The free-cooking ingredient list (inventory scan)."""
    return IngredientListMacros(IngredientListVision(ops, ingredient_pictures(atlas_path), CookingPages(ops)))


def recipe_list_macros(ops: BasicOps) -> RecipeListMacros:
    """The recipe list (recipe scan)."""
    return RecipeListMacros(RecipeListVision(ops, DishAtlas.load()), CookingPages(ops))


class Kitchen:
    """What auto cook works with, over one adapter. The cooking screen is built at once; the
    recipe list, the slot picker (with the ingredient pictures) and free cooking are built the
    first time they are needed, so cooking the selected dish loads none of them. One stove
    vision serves the cooking screen and the slot macros; one dish atlas the recipe
    list and free cooking (which tells a dish by its picture on 获得物品); and one ``CookingPages``
    all of them, so that each knows the page that another one opened."""

    def __init__(self, ops: BasicOps, atlas_path: Path = ATLAS):
        self._ops = ops
        self._atlas_path = atlas_path
        self._cooking_pages = CookingPages(ops)
        self._vision = CookingStoveVision(ops, self._cooking_pages)
        self._inventory: IngredientListVision | None = None
        self._picker: list[IngredientPicker | None] = []  # empty until built; None without pictures
        self._recipe_list: RecipeListMacros | None = None
        self._free: FreeCookMacros | None = None
        self._dishes: list[DishAtlas | None] = []  # empty until loaded; None when it cannot be read
        self.stove = StoveMacros(self._vision, slots=self._slot_macros)

    def _inventory_vision(self) -> IngredientListVision:
        if self._inventory is None:
            self._inventory = IngredientListVision(self._ops, ingredient_pictures(self._atlas_path), self._cooking_pages)
        return self._inventory

    def _dish_atlas(self) -> DishAtlas | None:
        if not self._dishes:
            self._dishes.append(DishAtlas.load())
        return self._dishes[0]

    def _slot_picker(self) -> IngredientPicker | None:
        # The slot picker needs the ingredient pictures; without them chosen ingredients are refused.
        if not self._picker:
            pictures = ingredient_pictures(self._atlas_path) if self._atlas_path.exists() else None
            self._picker.append(IngredientPicker(self._ops, self._inventory_vision(), pictures)
                                if pictures is not None else None)
        return self._picker[0]

    def _slot_macros(self) -> SlotMacros | None:
        picker = self._slot_picker()
        return SlotMacros(self._vision, picker) if picker is not None else None

    @property
    def recipe_list(self) -> RecipeListMacros:
        if self._recipe_list is None:
            self._recipe_list = RecipeListMacros(RecipeListVision(self._ops, self._dish_atlas()), self._cooking_pages)
        return self._recipe_list

    @property
    def free(self) -> FreeCookMacros:
        if self._free is None:
            self._free = FreeCookMacros(FreeCookingVision(self._ops, self._inventory_vision(), self._slot_picker(),
                                                          self._dish_atlas()))
        return self._free


def kitchen(ops: BasicOps, atlas_path: Path = ATLAS) -> Kitchen:
    return Kitchen(ops, atlas_path)
