"""Which ingredients an account has surely not collected, by the marks of its handbooks (``shared.marks``). What was never collected cannot be in the
bag, so the scan at the stove takes no icon for it (``MaterialIndex.candidates``).

The scan asks once it has seen whose game it is: whoever started it, a page or the queue, did not know that yet.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path

from obsyc.agent.shared.marks import Marks, load_flower_ids, read_marks
from obsyc.agent.shared.materials import load_materials

from obsyc.agent.cooking.record import CookingRecordError, read_record

FROM_WATER = ("aquatic", "coastal")
# The categories of materials that the handbooks have. Forage and basic materials are in none.
CATEGORIES = (*FROM_WATER, "crop", "flower")


def not_collected(key: str, root: Path | None = None) -> frozenset[int]:
    """The numbers of these ingredients; none of a category of which nobody knows whether all that is collected is marked."""
    marks = read_marks(key, root)
    known = _left_in_the_record(key, root) if marks is None else _by_the_marks(marks)
    return frozenset(material.id for material in load_materials().values()
                     if material.category in known and material.id not in known[material.category])


def _by_the_marks(marks: Marks) -> Mapping[str, Collection[int]]:
    """What is collected of each category of which all is known."""
    known: dict[str, Collection[int]] = {}
    from_water = _numbers(marks.all_of("creature", "fish", "shore") or ())
    # The insects are in the same handbook. As long as only they are marked, nobody has come to the two other pages yet.
    if any(material.category in FROM_WATER for number in from_water if (material := load_materials().get(number))):
        known |= dict.fromkeys(FROM_WATER, from_water)
    for category in ("crop", "flower"):  # each has a handbook of the same name
        if (collected := marks.all_of(category)) is not None:
            known[category] = _numbers(collected)
    return known


def _numbers(things: Collection[str]) -> frozenset[int]:
    flowers = load_flower_ids()
    return frozenset(flowers[thing] if thing in flowers else int(thing) for thing in things if thing in flowers or thing.isascii() and thing.isdigit())


def _left_in_the_record(key: str, root: Path | None) -> Mapping[str, Collection[int]]:
    """The same as the client wrote it into the cooking record before the host had the marks. It counts until the account has some. The list is read as a
    whole or not at all: an ingredient that is not on it counts as not collected."""
    try:
        listed = read_record(key, root).get("collected")
    except CookingRecordError:
        return {}
    items, categories = (listed.get("items"), listed.get("categories")) if isinstance(listed, dict) else (None, None)
    if not isinstance(items, list) or not isinstance(categories, list) or not all(isinstance(item, str) and item.isascii() and item.isdigit() for item in items):
        return {}
    return dict.fromkeys((category for category in CATEGORIES if category in categories), frozenset(int(item) for item in items))
