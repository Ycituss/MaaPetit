"""Ingredient groups in a cooking plan. A slot's ``materials`` may name a group (``"group:<id>"``)
where it could name an ingredient; it means every ingredient of the group the slot accepts, each
held to the star limit the group sets for it. The plan's parsing turns groups into ingredients
here, so the rest of the task (the rotation, the stove, free cooking) never sees one.

A built-in group has every ingredient with the cooking tag it is named by; which of them there are
to choose from is up to the workbench (``PRESET_TAGS`` in ``ingredientGroups.ts``). The user's own
come from ``cooking.groups.read_ingredient_groups``, which the wiring passes in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from obsyc.agent.cooking.groups import IngredientGroup

PREFIX = "group:"
STORED = "u-"  # the ids of the user's own groups start with this (``ingredient_groups.rs``)


def is_group(item: Any) -> bool:
    return isinstance(item, str) and item.startswith(PREFIX)


def slot_items(material: Any) -> list[Any]:
    """What one slot of ``materials`` names: nothing for the game's choice, else one or several."""
    if material is None:
        return []
    return list(material) if isinstance(material, list) else [material]


def needs_stored(plan: Any) -> bool:
    """A plan (parsed JSON) names one of the user's own groups, so the stored ones must be read."""
    return isinstance(plan, list) and any(
        is_group(item) and item.startswith(PREFIX + STORED)
        for entry in plan if isinstance(entry, Mapping) and isinstance(entry.get("materials"), list)
        for material in entry["materials"] for item in slot_items(material))


@dataclass(frozen=True)
class Groups:
    """``materials`` is material id → name and ``tags`` material name → cooking tags."""

    materials: Mapping[str, str] = field(default_factory=dict)
    tags: Mapping[str, Sequence[str]] = field(default_factory=dict)
    stored: Mapping[str, IngredientGroup] = field(default_factory=dict)

    def members(self, ref: str) -> dict[str, int | None] | None:
        """The group's ingredients by name, with the most stars to use of each (None: the plan's
        own range); None when there is no such group (it was deleted)."""
        key = ref.removeprefix(PREFIX)
        group = self.stored.get(key)
        if group is None:
            return {name: None for name, tags in self.tags.items() if key in tags} or None
        return {self.materials[material]: stars for material, stars in group.items.items()
                if material in self.materials}
