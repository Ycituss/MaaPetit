"""What becomes of the ingredients on record when something is seen, typed in or used, and what is known then.

The host reads the same cases (``obsyc-account/src/backpack/ingredients.rs``). What only the host does, for a scan or for what the player
types in, is taken from the case and read here all the same: either side reads what the other one wrote."""

import json
from pathlib import Path

import pytest

from obsyc.agent.shared.inventory import Inventory, InventoryError

STORIES = json.loads((Path(__file__).parent / "fixtures/cooking/inventory_events.json").read_text(encoding="utf-8"))


def _by_level(levels):
    return {int(level): count for level, count in levels.items()}


def _happens(inventory: Inventory, step) -> None:
    for material, levels in step.get("read", {}).items():
        inventory.enter(material, _by_level(levels), step["at"])
    for material, levels in step.get("used", {}).items():
        inventory.take(material, _by_level(levels))
    for material, levels in step.get("perhaps_used", {}).items():
        inventory.may_have_used(material, _by_level(levels))


def _says(inventory: Inventory, material: str) -> list[str]:
    """As the cases write it. The agent asks how many are surely there and whether that is all; of an old number it only
    knows that it is there."""
    old = [f"was {number.count}" if number and number.old else None for number in inventory.numbers.get(material, ())]
    return [f"{level.count}" if level.sure else f"{level.count}+" if level.count else was or "?"
            for level, was in zip(inventory.levels(material), old or [None] * 3)]


@pytest.mark.parametrize("story", STORIES, ids=lambda story: story["says"])
def test_what_follows_from_what_happened(story):
    stored = story.get("start")
    for step in story["steps"]:
        inventory = Inventory.parse(stored) if stored else Inventory()
        if not {"look", "typed", "gift", "undone"} & step.keys():  # what a scan read, what the player types in and gives away go to the host
            _happens(inventory, step)
            assert inventory.section() == step["stored"]
        stored = step["stored"]
        inventory = Inventory.parse(stored)
        assert inventory.section() == stored
        # A stack whose number could not be read is only one more thing that is not known.
        expected = {material: ["?" if level == "some" else level for level in levels] for material, levels in step["knows"].items()}
        assert {material: _says(inventory, material) for material in step["knows"]} == expected
        assert inventory.complete is step["complete"]


def test_a_section_that_makes_no_sense_is_refused():
    for bad in (None, [], {}, {"items": []}, {"items": {"41002": [1, 2, 3, 4]}}, {"items": {"x": [1]}}, {"items": {"41002": [-1]}},
                {"items": {}, "looks": {}}, {"items": {}, "looks": [{"place": "stove", "at": None}]}, {"items": {}, "looks": ["stove"]},
                {"items": {}, "coverage": "partial", "carried": []}, {"items": {}, "read_at": 3}, {"items": {}, "unresolved": 3}):
        with pytest.raises(InventoryError):
            Inventory.parse(bad)


def test_a_note_of_a_gift_that_makes_no_sense_costs_none_of_the_counts():
    counts = {"items": {"41002": [7, 0, 0]}, "source": "scan", "updated_at": None}
    for nonsense in ({"given": 3, "used": 3}, {"given": {"41002": 3}}, {"given": {"41002": {"yunguo": 3}}, "used": {"41002": "x"}},
                     {"given": {"41002": {"yunguo": {"counts": None, "unread": 0}, "tika": {"counts": [-1], "unread": 0}}}}):
        assert Inventory.parse({**counts, **nonsense}).section() == counts


def test_levels_that_an_ingredient_cannot_have_are_refused_and_change_nothing():
    inventory = Inventory.parse({"items": {"41002": [1, 2, 3]}, "updated_at": "2026-12-01T08:00:00Z"})
    before = inventory.section()
    for levels in ({}, {0: 4}, {4: 1}, {0: 1, 1: 1}, {1: -1}, {1: 1_000_000}):
        with pytest.raises(InventoryError):
            inventory.enter("41002", levels, "2026-12-02T08:00:00Z")
        assert inventory.section() == before
