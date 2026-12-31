"""Per-account cooking record shared with the desktop client and the LAN web page.

The file layout, schema and lock mirror ``obsyc-account/src/cooking.rs``:
``config/cuisine/CN/<uid>.json`` (``config/cuisine/default.json`` before an
account is known), guarded by ``config/cuisine/store.lock``. The ingredient inventory lives
in the account's backpack (``backpack_record``) under the same lock; the record read here
carries it as ``inventory``, and what it says is for ``shared.inventory`` to tell. This module
is a side service: it never touches the game and can be used by old and new code.

Written here is what cooking changes as it goes: what it used up and what it learned. What the two scans read goes into their
reports, and the host puts it into the records (``keep_recipes`` in ``obsyc-account/src/cooking.rs``, ``keep_ingredients`` in ``backpack.rs``).
Here is only what is recorded: what follows from it for a dish says the ``Account`` of a run.

What it cannot read stays in the file as it is, like in the host (``entries.rs``): a later version may know it.
A change therefore starts from the whole file, and puts something in the place of nothing but what it is about.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
import logging
import unicodedata
from pathlib import Path
from typing import Any

from obsyc.agent.file_io import RecordError
from obsyc.agent.shared.account_files import LockedFiles, account_file, config_dir, locked_files, now as _now, read_account_file
from obsyc.agent.shared.backpack_record import INGREDIENTS, read_file, write_section
from obsyc.agent.shared.inventory import Inventory, InventoryError

from obsyc.agent.cooking.catalog import load_renamed

SCHEMA_VERSION = 1
MAX_RECIPES = 1024
MAX_RECIPE_ID_LEN = 64
# Proficiency of an unlocked recipe: 0 待掌握 (never cooked), 1 入门, 2 掌握, 3 熟练, 4 完美.
PROFICIENCY_LEVELS = range(0, 5)
_LOG = logging.getLogger(__name__)


class CookingRecordError(RecordError):
    """The record could not be read or written safely."""


RECORD_ERRORS = (RuntimeError, ValueError)  # what comes of a record that cannot be read or written: the one above is a RuntimeError


@contextmanager
def _refused_as_record_error() -> Generator[None, None, None]:
    """What the files and the inventory refuse is an error of the record to those who read or write it."""
    try:
        yield
    except CookingRecordError:
        raise
    except (RecordError, InventoryError) as error:
        raise CookingRecordError(str(error)) from error


def cuisine_dir(root: Path | None = None) -> Path:
    return config_dir(root) / "cuisine"


def record_path(key: str, root: Path | None = None) -> Path:
    return account_file("cuisine", key, root)


def empty_record() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "cooking_level": None, "recipes": {}, "inventory": None,
            "collected": None, "updated_at": None}


def _read_own(key: str, root: Path | None) -> dict[str, Any]:
    """The record's own file. Its ``inventory`` is set only in a file written before the
    ingredients moved into the backpack."""
    with _refused_as_record_error():
        value = read_account_file("cuisine", key, root, empty_record())
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        raise CookingRecordError("料理记录格式无效。")
    return _by_names_of_today(value)


def _by_names_of_today(record: dict[str, Any]) -> dict[str, Any]:
    """A dish that the game has renamed since stands in the record under its old name. When it is there under both, what
    was changed last counts. The host reads it the same way (``cooking.rs``)."""
    renamed, recipes, collected = load_renamed(), record.get("recipes"), record.get("collected_recipes")
    if isinstance(recipes, dict):
        for old, new in renamed.items():
            entry = recipes.pop(old, None)
            if entry is not None and (new not in recipes or _changed_at(entry) > _changed_at(recipes[new])):
                recipes[new] = entry
    if isinstance(collected, dict) and isinstance(collected.get("items"), list):
        collected["items"] = [renamed.get(item, item) if isinstance(item, str) else item for item in collected["items"]]
    return record


def _changed_at(entry: object) -> str:
    stamp = entry.get("updated_at") if isinstance(entry, dict) else None
    return stamp if isinstance(stamp, str) else ""


def _latest(*stamps: object) -> str | None:
    return max((stamp for stamp in stamps if isinstance(stamp, str)), default=None)


def read_record(key: str, root: Path | None = None) -> dict[str, Any]:
    """One account's cooking record, with its ingredients from the backpack as ``inventory``.

    The own file is read first: a write that moves the ingredients out of it fills the backpack
    before it drops them there, so a read in between finds them in one of the two."""
    record = _read_own(key, root)
    with _refused_as_record_error():
        backpack = read_file(key, root)
    if INGREDIENTS in backpack["sections"]:
        record["inventory"] = backpack["sections"][INGREDIENTS]
        record["updated_at"] = _latest(record.get("updated_at"), backpack.get("updated_at"))
    return record


def _write_record(files: LockedFiles, key: str, record: dict[str, Any], *, inventory: bool = False) -> None:
    """Save a changed record: the ingredients to the backpack when they are
    what changed, everything else to the record's own file. Ingredients still in the own file
    move to the backpack with the first write, whatever it changes. Once the backpack has them they are
    saved, and are read there (``read_record``): when the own file cannot be written, the old ones stay in it until the next
    write, and that is no failure of this one. The host does the same (``backpack/earlier.rs``)."""
    own = {name: value for name, value in record.items() if name != "inventory"}
    moving = _read_own(key, files.root).get("inventory") is not None
    if inventory or moving:
        write_section(files, key, INGREDIENTS, record.get("inventory"), record["updated_at"])
    if not inventory:
        files.save("cuisine", key, own)
    elif moving:
        try:
            files.save("cuisine", key, own)
        except RECORD_ERRORS as error:
            _LOG.warning("食材已存进背包记录，料理记录里旧的那份没能清掉，下次写入时再清（%s）", type(error).__name__)


@contextmanager
def _store_lock(root: Path | None) -> Generator[LockedFiles, None, None]:
    """The lock of the cooking record, which guards the backpack as well."""
    with _refused_as_record_error(), locked_files("cuisine", root) as files:
        yield files


def _inventory(record: Mapping[str, Any]) -> Inventory:
    section = record.get("inventory")
    with _refused_as_record_error():
        return Inventory() if section is None else Inventory.parse(section)


def read_inventory(key: str, root: Path | None = None) -> Inventory:
    """What one account has of each ingredient; empty before anything was recorded."""
    return _inventory(read_record(key, root))


@contextmanager
def changing_inventory(of: str | Inventory, root: Path | None = None) -> Generator[Inventory, None, None]:
    """What the account ``of`` has, to be changed under the store lock: all that is done to it goes into the record in one write at the end,
    or none of it. A record that nothing was changed in stays unwritten. An inventory that somebody has in memory is
    changed there."""
    if isinstance(of, Inventory):
        yield of
        return
    with _store_lock(root) as files:
        record = read_record(of, root)
        inventory = _inventory(record)
        yield inventory
        if inventory != _inventory(record):
            record["inventory"], record["updated_at"] = inventory.section(), _now()
            _write_record(files, of, record, inventory=True)


def merge_inventory_levels(of: str | Inventory, readings: Mapping[str, Mapping[int, int]], *, root: Path | None = None) -> list[str]:
    """Refresh just the levels read in a cooking picker, by ingredient. Level 0 means a material without stars. An ingredient that
    was read with other star levels than it has on record is left out and returned."""
    left_out = []
    with changing_inventory(of, root) as inventory:
        stamp = _now()
        for material, levels in readings.items():
            try:
                inventory.enter(material, levels, stamp)
            except InventoryError:
                left_out.append(material)
    return left_out


def consume_inventory(of: str | Inventory, used: Mapping[str, Mapping[int, int]], *, seen: bool = True,
                      root: Path | None = None) -> list[str]:
    """Take what cooking used off an inventory.

    ``used`` maps a material id to units by star level: 1 to 3 for a known level, 0 when the
    level is not known. Without ``seen`` nobody saw the end of the cook: these are the most it may have used
    (``Inventory.may_have_used``). A material the inventory has no number for is left out and returned.
    The inventory keeps its source and its read time: the counts are still the scan's, less what
    this account cooked since."""
    with changing_inventory(of, root) as inventory:
        take = inventory.take if seen else inventory.may_have_used
        return [material for material, levels in used.items() if not take(material, levels)]


def _with_dishes(collected: Mapping[str, Any], names: Iterable[str], stamp: str) -> dict[str, Any]:
    """``collected_recipes`` with these dishes on the list. An item that is no name stays on it. ``since`` says of each since
    when it is there, as the host notes it (``cooking.rs``): one from before that was noted, since the list was changed last."""
    dishes = [item for item in collected["items"] if isinstance(item, str) and _valid_recipe_id(item)]
    items = sorted({*dishes, *names})
    if len(items) > MAX_RECIPES:
        raise CookingRecordError("料理记录条目过多。")
    noted = collected.get("since")
    known = noted if isinstance(noted, dict) else {}
    since = {dish: known.get(dish, collected.get("updated_at")) if dish in dishes else stamp for dish in items}
    return {**collected, "items": [*items, *(item for item in collected["items"] if item not in dishes)], "since": since,
            "updated_at": stamp}


def _valid_recipe_id(name: str) -> bool:
    # Same as Rust valid_recipe_id: non-empty, at most 64 bytes, no control characters.
    return bool(name) and len(name.encode("utf-8")) <= MAX_RECIPE_ID_LEN and not any(
        unicodedata.category(ch) == "Cc" for ch in name)


def mark_unlocked(key: str, names: Iterable[str], *, explored: bool = False,
                  root: Path | None = None) -> dict[str, Any]:
    """Record recipes the game was just seen to have learned (a first cook, or 开始烹饪 on the
    selected card). A recorded proficiency of 入门 or above is kept; 待掌握 (never cooked) no longer
    holds, so it becomes unknown. ``explored``: a first cook just taught them, so the proficiency is
    入门 and the handbook has them collected (added to ``collected_recipes`` when the record
    keeps that list; a record that never had one stays unrecorded, since one entry would read as
    the only collected dish). Everything else in the record stays untouched."""
    names = list(dict.fromkeys(names))
    if any(not _valid_recipe_id(name) for name in names):
        raise CookingRecordError("菜谱编号无效。")
    with _store_lock(root) as files:
        record = read_record(key, root)
        recipes = record.get("recipes")
        if not isinstance(recipes, dict):
            raise CookingRecordError("料理记录格式无效。")
        stamp = _now()
        for name in names:
            old = recipes.get(name)
            proficiency = old.get("proficiency") if isinstance(old, dict) and old.get("state") == "unlocked" else None
            proficiency = proficiency if proficiency in PROFICIENCY_LEVELS and proficiency != 0 else None
            if explored:
                proficiency = 1  # 入门: the first cook
            recipes[name] = {"state": "unlocked", "proficiency": proficiency, "source": "scan", "updated_at": stamp}
        if len(recipes) > MAX_RECIPES:
            raise CookingRecordError("料理记录条目过多。")
        collected = record.get("collected_recipes")
        if explored and isinstance(collected, dict) and isinstance(collected.get("items"), list):
            record["collected_recipes"] = _with_dishes(collected, names, stamp)
        record["updated_at"] = stamp
        _write_record(files, key, record)
    return record


def mark_collected(key: str, names: Iterable[str], *, root: Path | None = None) -> bool:
    """Add dishes a first cook just taught to the handbook collection (``collected_recipes``),
    for dishes the recipe list does not show (free cooking only), whose record has no state or
    proficiency. False, and nothing written, when the record keeps no collection yet: one entry
    would read as the only collected dish."""
    names = list(dict.fromkeys(names))
    if any(not _valid_recipe_id(name) for name in names):
        raise CookingRecordError("菜谱编号无效。")
    with _store_lock(root) as files:
        record = read_record(key, root)
        collected = record.get("collected_recipes")
        if not (isinstance(collected, dict) and isinstance(collected.get("items"), list)):
            return False
        stamp = _now()
        record["collected_recipes"] = _with_dishes(collected, names, stamp)
        record["updated_at"] = stamp
        _write_record(files, key, record)
    return True
