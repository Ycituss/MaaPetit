"""What an account has of each ingredient, and how sure that is.

Recorded is what was seen and typed in: a number for each star level, when that was, and for every place that
shows all of a category of ingredients (``item_places.json``) when somebody last looked there and whether anything
stayed open. What follows from it is worked out here when somebody asks. The last look at its place decides:

- a number read or typed in since that look stands;
- what a look that left nothing open did not show is not there;
- after a look that left something open, what it did not show is an old number, or not known;
- what may have been used, by a cook that nobody saw the end of, is no longer surely there, and nobody knows whether it is.

Looks are kept in their order, and old numbers apart from those that stand, so nothing depends on the computer's
clock: the times only say how old a number is.

Changed here is only what cooking changes as it goes: a level that was read in a slot, and what was used. What a scan
makes of it, of the list at the stove or of the backpack, and what the player types in is for the host
(``obsyc-account/src/backpack/ingredients.rs``), which the client asks, too. What follows from it both work out: they read the cases in
``tests/fixtures/cooking/inventory_events.json``. Nothing here opens a record or looks at the screen.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any, Self, TypeGuard
import unicodedata

from obsyc.agent.shared.materials import STOVE, Material, load_materials, load_places

MAX_STARS = 3
MAX_COUNT = 999_999
MAX_MATERIALS = 4096
MAX_RANK = 3
MAX_NAME_LEN = 32


class InventoryError(RuntimeError):
    """What should go into the inventory, or stands in its record, makes no sense."""


@dataclass(frozen=True, slots=True)
class Number:
    """How many there are of one star level. What was used since it was read is off the count."""

    count: int
    at: str | None  # when it was read or typed in
    typed: bool = False
    old: bool = False  # the last look at its place did not show it, and could not tell
    given: Mapping[str, int] = field(default_factory=dict)  # by neighbor, what the last gift took of it: the host's, for undoing one


@dataclass(frozen=True, slots=True)
class Uncounted:
    """What gifts took of the stacks of an ingredient that nobody could count. The host's as well, see ``Number.given``."""

    given: Mapping[str, int]
    used: int  # in all


@dataclass(frozen=True, slots=True)
class Look:
    place: str
    at: str | None
    whole: bool  # nothing stayed open: what this look did not show is not there


@dataclass(frozen=True, slots=True)
class Level:
    """What is known of one star level."""

    count: int  # surely there
    sure: bool  # and no more than that


@dataclass
class Inventory:
    """Changed by ``enter``, ``take`` and ``may_have_used`` only."""

    numbers: dict[str, list[Number | None]] = field(default_factory=dict)  # one a star level; None is not known
    stacks: list[dict[str, Any]] = field(default_factory=list)  # seen but not read, see ``clean_unresolved``
    uncounted: dict[str, Uncounted] = field(default_factory=dict)  # as long as such stacks of the ingredient are there
    looks: list[Look] = field(default_factory=list)  # the last one at each place, the oldest first
    source: str = "scan"  # what changed it last, and when
    updated_at: str | None = None

    # ── what happened ───────────────────────────────────────────────────
    def enter(self, material: str, levels: Mapping[int, int], at: str | None) -> None:
        """Somebody read these star levels, 0 for an ingredient without stars. The others stay what they were."""
        size = 1 if 0 in levels else MAX_STARS
        numbers = self.numbers.get(material) or self._unlisted(material, size)
        if not levels or not levels.keys() <= ({0} if size == 1 else {1, 2, 3}) or len(numbers) != size:
            raise InventoryError("库存星级与食材不匹配。")
        clean_items({material: list(levels.values())})
        for level, count in levels.items():
            numbers[max(level - 1, 0)] = Number(count, at)
        self.numbers[material] = numbers
        still_open = [level for level in range(1, MAX_STARS + 1) if size > 1 and level not in levels]
        stacks: list[dict[str, Any]] = []
        for stack in self.stacks:
            if stack.get("material") == material:  # one whose stars were not read may be at any level still open
                stacks += [{**stack, "stars": level} for level in still_open if stack["stars"] in (0, level)]
            else:
                stacks.append(stack)
        self.stacks, self.updated_at = stacks, at
        self._drop_uncounted()

    def take(self, material: str, used: Mapping[int, int]) -> bool:
        """These units were used, by star level: 0 when the level is not known, which takes the lowest that has some.
        They come off the numbers that stand or, without any, off the old ones. A number never goes below 0 (it was
        older than the game) and keeps its time; an old one stays old, and says nothing any more once it is used up.
        False when there is no number to take them off."""
        numbers = self.numbers.pop(material, None)
        if numbers is None:
            return False
        all_old = all(number.old for number in numbers if number)
        for level, units in sorted(used.items(), key=lambda use: use[0] == 0):
            for index in [level - 1] if level and len(numbers) == MAX_STARS else range(len(numbers)):
                if (number := numbers[index]) and number.old == all_old:
                    left = max(0, number.count - units)
                    units -= number.count - left
                    numbers[index] = replace(number, count=left) if left or not number.old else None
        if any(numbers):
            self.numbers[material] = numbers
        return True

    def may_have_used(self, material: str, used: Mapping[int, int]) -> bool:
        """At most these units were used, by star level as in ``take``, and nobody knows whether they were. So many fewer
        are surely there, and until somebody looks again there may be more: a stack nobody could count, of each star level
        that had any."""
        numbers, known = self.numbers.get(material, []), _materials().get(material)
        had = [index + 1 if len(numbers) > 1 else 0 for index, number in enumerate(numbers) if number and number.count]
        if not self.take(material, used):
            return False
        for stars in had:
            stack = {"rank": known.quality if known else None, "stars": stars, "count": None, "material": material}
            if (0 in used or stars in used) and stack not in self.stacks:
                self.stacks.append(stack)
        return True

    def _drop_uncounted(self) -> None:
        there = {stack.get("material") for stack in self.stacks}
        self.uncounted = {material: uncounted for material, uncounted in self.uncounted.items() if material in there}

    # ── what follows from it ────────────────────────────────────────────
    @property
    def complete(self) -> bool:
        """The last look left nothing open, whatever the ingredient: what is not listed is not there."""
        looks = [self._last_look(category) for category in load_places()[STOVE]]
        return all(look is not None and look.whole for look in looks)

    def levels(self, material: str) -> list[Level]:
        """What is known of each star level of an ingredient, the lowest first; one for an ingredient without stars."""
        numbers, known, look = self.numbers.get(material), _materials().get(material), self._last_look_for(material)
        size = len(numbers) if numbers else len(known.sell_prices) if known else 1
        levels = []
        for index, number in enumerate(numbers or [None] * size):
            stars = index + 1 if size > 1 else 0
            settled = not number.old if number else look is not None and look.whole
            unread = any(stack.get("material") == material and (size == 1 or stack["stars"] in (0, stars)) for stack in self.stacks)
            levels.append(Level(number.count if number and not number.old else 0,
                                settled and not unread and not self._may_be_more(look, known, stars)))
        return levels

    def standing(self, material: str) -> int | None:
        """The star levels together, for somebody who may use them up to the last one. None without a number, and when one is
        old or a stack of it was not read: some may be gone. A stack that nobody recognized can only be more of it."""
        numbers = [number for number in self.numbers.get(material, ()) if number]
        doubted = any(number.old for number in numbers) or any(stack.get("material") == material for stack in self.stacks)
        return None if doubted or not numbers else sum(number.count for number in numbers)

    def _may_be_more(self, look: Look | None, known: Material | None, stars: int) -> bool:
        """The last look was at the stove, and a stack there that nobody recognized may be this ingredient."""
        ranks = (None, known.quality if known else None)
        return look is not None and look.place == STOVE and any(
            "material" not in stack and stack["rank"] in ranks and stack["stars"] in (0, stars) for stack in self.stacks)

    def _last_look(self, category: str) -> Look | None:
        return next((look for look in reversed(self.looks) if category in load_places().get(look.place, ())), None)

    def _last_look_for(self, material: str) -> Look | None:
        return next((look for look in reversed(self.looks) if _shows(look.place, material)), None)

    def _unlisted(self, material: str, size: int) -> list[Number | None]:
        """The numbers of an ingredient without any: none of it, when the last look says so."""
        look = self._last_look_for(material)
        return [Number(0, look.at) if look and look.whole else None] * size

    # ── the file ────────────────────────────────────────────────────────
    @classmethod
    def parse(cls, section: Any) -> Self:
        """The ``ingredients`` section of a backpack, written by any version. Raises ``InventoryError``.

        ``items`` has the numbers that stand and ``carried`` the old ones. A section without ``looks`` is of the time
        when only the list at the stove was read, or says no more than such a one: that list was looked at when the
        section was last changed, and seen whole unless ``coverage`` is ``partial``. ``read_at`` and ``edited`` have
        the times of the numbers that are not from the last look at their place or, of the old ones, from
        ``carried_at``. ``given`` and ``used`` have what gifts took (``backpack/given.rs``): how many of each count and of the stacks
        that nobody could count, by neighbor, and how many of those in all. Where they make no sense nothing was given."""
        if not isinstance(section, Mapping):
            raise InventoryError("库存记录格式无效。")
        at, partial = _time(section.get("updated_at")), section.get("coverage") == "partial"
        inventory = cls(stacks=clean_unresolved(_rows(section, "unresolved")), looks=[Look(STOVE, at, not partial)],
                        source="scan" if section.get("source") == "scan" else "manual", updated_at=at)
        if section.get("looks") is not None:
            inventory.looks = [_look(look) for look in _rows(section, "looks")]
        read_at, edited = _table(section, "read_at"), _table(section, "edited")
        given, used = _gifts(section.get("given")), section.get("used")

        def number(material: str, index: int, count: int, *, old: bool) -> Number:
            look = inventory._last_look_for(material)
            usual = _time(section.get("carried_at")) if old else look.at if look else at
            typed, read = _entry(edited, material, index), _entry(read_at, material, index)
            return Number(count, _time(typed) or _time(read) or usual, typed is not None, old,
                          {who: counts[index] for who, (counts, _) in given.get(material, {}).items() if index < len(counts) and counts[index]})

        unread, carried = (_table(section, name) if partial else {} for name in ("unread_levels", "carried"))
        for material, counts in clean_items(_table(section, "items")).items():
            inventory.numbers[material] = [None if index + 1 in (unread.get(material) or ()) else number(material, index, count, old=False)
                                           for index, count in enumerate(counts)]
        for material, counts in clean_items(carried).items():
            numbers = inventory.numbers.setdefault(material, [None] * len(counts))
            for index, count in enumerate(counts if len(counts) == len(numbers) else ()):
                if count and not ((stands := numbers[index]) and stands.count):
                    numbers[index] = number(material, index, count, old=True)
        inventory.uncounted = {
            material: Uncounted({who: unread for who, (_, unread) in given.get(material, {}).items() if unread}, count)
            for material, count in (used.items() if isinstance(used, Mapping) else ()) if _is_count(count) and count}
        inventory._drop_uncounted()
        return inventory

    def section(self) -> dict[str, Any]:
        """What ``parse`` reads. A version that knows no ``looks`` finds the conclusions it goes by in ``coverage``,
        ``unread_levels`` and ``carried``. ``looks`` and the times are only there when they say more than those."""
        partial = not self.complete
        carried_at = min((number.at for numbers in self.numbers.values() for number in numbers
                          if number and number.old and number.at), default=None)
        tables: dict[str, dict[str, list[Any]]] = {name: {} for name in ("items", "unread_levels", "carried", "read_at", "edited")}
        for material, numbers in sorted(self.numbers.items()):
            look = self._last_look_for(material)
            usual = look.at if look else self.updated_at
            if any(number and not number.old for number in numbers):
                tables["items"][material] = [number.count if number and not number.old else 0 for number in numbers]
                tables["unread_levels"][material] = [star for star, number in enumerate(numbers, start=1) if number is None]
            tables["carried"][material] = [number.count if number and number.old else 0 for number in numbers]
            tables["read_at"][material] = [number.at if number and not number.typed and number.at != (carried_at if number.old else usual)
                                           else None for number in numbers]
            tables["edited"][material] = [number.at if number and number.typed else None for number in numbers]
        items = tables.pop("items")
        tables = {name: {material: row for material, row in table.items() if any(row)} for name, table in tables.items()}
        given = {material: gifts for material in sorted({*self.numbers, *self.uncounted}) if (gifts := self._gifts_of(material))}
        looks = [{"place": look.place, "at": look.at, "whole": look.whole} for look in self.looks]
        said = [{"place": STOVE, "at": self.updated_at, "whole": not partial}]  # by the other fields
        return {
            "items": items, "source": self.source, "updated_at": self.updated_at,
            **({"unresolved": self.stacks} if self.stacks else {}),
            **({"coverage": "partial"} if partial else {}),
            **({"unread_levels": tables["unread_levels"]} if tables["unread_levels"] else {}),
            **({"carried": tables["carried"], "carried_at": carried_at} if tables["carried"] else {}),
            **({"looks": looks} if looks != said else {}),
            **{name: tables[name] for name in ("read_at", "edited") if tables[name]},
            **({"given": given} if given else {}),
            **({"used": {material: uncounted.used for material, uncounted in self.uncounted.items()}} if self.uncounted else {}),
        }

    def _gifts_of(self, material: str) -> dict[str, dict[str, Any]]:
        counts = [number.given if number else {} for number in self.numbers.get(material, ())]
        unread = self.uncounted[material].given if material in self.uncounted else {}
        return {who: {"counts": [given.get(who, 0) for given in counts], "unread": unread.get(who, 0)}
                for who in sorted({who for given in (*counts, unread) for who in given})}


@cache
def _materials() -> Mapping[str, Material]:
    return {str(number): material for number, material in load_materials().items()}


def _shows(place: str, material: str) -> bool:
    """All there is of the ingredient can be seen there. The stove lists whatever can be in the inventory."""
    known = _materials().get(material)
    return place == STOVE or (known is not None and known.category in load_places().get(place, ()))


# ── reading what others wrote ───────────────────────────────────────────
def valid_material_id(material_id: object) -> bool:
    return isinstance(material_id, str) and material_id.isascii() and material_id.isdigit() and 0 < len(material_id) <= 10


def clean_items(items: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    """Validate the same limits as the host, so that the client never rejects our file."""
    if len(items) > MAX_MATERIALS:
        raise InventoryError("库存材料数量超出上限。")
    clean: dict[str, list[int]] = {}
    for material_id, counts in items.items():
        if not valid_material_id(material_id):
            raise InventoryError(f"材料编号无效：{material_id}")
        if (not isinstance(counts, Sequence) or not 1 <= len(counts) <= MAX_STARS
                or any(not isinstance(count, int) or not 0 <= count <= MAX_COUNT for count in counts)):
            raise InventoryError(f"材料数量无效：{material_id}")
        clean[material_id] = [int(count) for count in counts]
    return clean


def clean_unresolved(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stacks a scan saw but could not fully read, with the host's limits.

    Each is ``{"rank", "stars", "count"}``: the background rank (None when even the stack was
    missed), the stars (0 when none were seen) and the count (None when unread). ``material``
    is set when the ingredient was named but its count not read; ``name`` when the name has
    no material id.
    """
    clean: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise InventoryError("未识别格子的格式无效。")
        rank, stars, count = entry.get("rank"), entry.get("stars", 0), entry.get("count")
        material, name = entry.get("material"), entry.get("name")
        if rank is not None and not (isinstance(rank, int) and 0 <= rank <= MAX_RANK):
            raise InventoryError("未识别格子的品质无效。")
        if not (isinstance(stars, int) and 0 <= stars <= MAX_STARS):
            raise InventoryError("未识别格子的星级无效。")
        if count is not None and not (isinstance(count, int) and 0 <= count <= MAX_COUNT):
            raise InventoryError("未识别格子的数量无效。")
        item: dict[str, Any] = {"rank": rank, "stars": stars, "count": count}
        if material is not None:
            if not valid_material_id(material):
                raise InventoryError(f"材料编号无效：{material}")
            item["material"] = material
        if name is not None:
            if not (isinstance(name, str) and 0 < len(name) <= MAX_NAME_LEN
                    and not any(unicodedata.category(ch) == "Cc" for ch in name)):
                raise InventoryError("未识别格子的名字无效。")
            item["name"] = name
        if isinstance(entry.get("at"), str):  # the host's, where no look has the time
            item["at"] = entry["at"]
        clean.append(item)
    if len(clean) > MAX_MATERIALS:
        raise InventoryError("未识别的格子过多。")
    return clean


def _table(section: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """One of a section's tables by ingredient; empty when it has none."""
    table = section.get(name)
    if not isinstance(table, Mapping) and (table is not None or name == "items"):
        raise InventoryError("库存记录格式无效。")
    return table or {}


def _is_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _gifts(value: object) -> dict[str, dict[str, tuple[list[int], int]]]:
    """By ingredient and neighbor, what a gift took of each count and of the stacks that nobody could count."""
    gifts: dict[str, dict[str, tuple[list[int], int]]] = {}
    for material, went in value.items() if isinstance(value, Mapping) else ():
        for who, taken in went.items() if isinstance(went, Mapping) else ():
            counts, unread = (taken.get("counts"), taken.get("unread")) if isinstance(taken, Mapping) else (None, None)
            taken_of = [count for count in counts if _is_count(count)] if isinstance(counts, list) else []
            if isinstance(counts, list) and len(taken_of) == len(counts) and _is_count(unread):
                gifts.setdefault(str(material), {})[str(who)] = taken_of, unread
    return gifts


def _rows(section: Mapping[str, Any], name: str) -> Sequence[Any]:
    rows = section.get(name)
    if rows is not None and not isinstance(rows, list):
        raise InventoryError("库存记录格式无效。")
    return rows or ()


def _look(value: Any) -> Look:
    if not isinstance(value, Mapping) or not isinstance(value.get("place"), str) or not isinstance(value.get("whole"), bool):
        raise InventoryError("库存记录格式无效。")
    return Look(value["place"], _time(value.get("at")), value["whole"])


def _entry(table: Mapping[str, Any], material: str, index: int) -> object:
    entries = table.get(material)
    return entries[index] if isinstance(entries, list) and index < len(entries) else None


def _time(value: object) -> str | None:
    return value if isinstance(value, str) else None
