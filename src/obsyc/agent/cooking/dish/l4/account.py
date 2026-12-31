"""The account that dishes are made for: whose cooking record it is, what that says of the dishes, and when something is written
into it.

The record is a scan of some time ago, so where the screen can tell, it decides. A record that does not read only means that nothing
is known, never that the task fails; a stop is not such a failure. How much there is of each ingredient, and what is left of it, is the
ledger's to say (``Account.stock``). Whatever way a dish is made, what it used comes off here.

A run goes by the record of one account (``_Known``). When its UID did not read at first and the game turns
out to be another's, or the UID changes, all that is known goes at once, and the run hears of it before the
next dish (``Account.was_another``).

What the run does is written into the record as it goes, but only where it could be nobody else's: what went into the wrong record
stays there. Until that is so it is owed to the record, and the run reckons with it as if it were written (``Account._write``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any, Self, TypeGuard

from obsyc.agent.cooking import record
from obsyc.agent.cooking.owed import Log, Owed, StockChange, taken_off
from obsyc.agent.cooking.recipe_facts import FREE_ONLY
from obsyc.agent.cooking.record import RECORD_ERRORS
from obsyc.agent.cooking.stock.ledger import Ledger, Survey
from obsyc.agent.cooking.stock.units import StackKey, Used, one_each
from obsyc.agent.layers.l3.coverage import Covered, Whole
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.current_account import RunAccount
from obsyc.agent.shared.inventory import Inventory
from obsyc.agent.task_control import TaskStopped


def _is_number(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


class _Known:
    """What the run knows of one account. ``key`` is a part of it: an answer from the record of one can never go with a
    change to that of another."""

    def __init__(self, key: str, owed: Owed):
        self.key = key
        self.asked = False  # the record had something to say, and the run went by it
        self.stock = Ledger(self._inventory)
        self._owed = owed

    def read(self, part: str) -> Any:
        """``part`` of the record as it is now; None when it cannot be read."""
        try:
            value = record.read_record(self.key).get(part)
        except TaskStopped:
            raise
        except RECORD_ERRORS:
            return None
        self.asked = self.asked or bool(value)
        return value

    @cached_property
    def recipes(self) -> Mapping[str, Any]:
        """Read once: a run changes them only by what it is told of (``unlocked_now``)."""
        recipes = self.read("recipes")
        return recipes if isinstance(recipes, Mapping) else {}

    def _inventory(self) -> Inventory:
        """The ingredients on record as it is now, for each round takes what it used off it, and as if what it is owed were in there; none
        when it cannot be read."""
        try:
            inventory = record.read_inventory(self.key)
            self.asked = self.asked or bool(inventory.numbers)
            self._owed.reckon(inventory)
        except TaskStopped:
            raise
        except RECORD_ERRORS:
            return Inventory()
        return inventory


class Account:
    """The account whose cooking record the task reads and writes: the UID on the screen, read when first
    needed, or the one the client opens the record for when it does not read. A task runs ``with`` it: what is still owed to
    the record in the end, whatever ended the run, is written then, or goes into no record and the player is told."""

    def __init__(self, task: Task):
        self._task = task
        self._whose: RunAccount | None = None
        self._now: _Known | None = None
        self._was_another = False
        self._guessed = False  # what was used came off the record of an account that the game had not shown
        self._owed = Owed()
        self._taught: set[str] = set()  # dishes that the game learned in this run

    def __enter__(self) -> Self:
        return self

    def __exit__(self, ended_by: type[BaseException] | None, *error: object) -> None:
        try:
            self.write_owed(self._task.log, look=ended_by is None)
        finally:
            self._give_up()

    # ── whose it is ─────────────────────────────────────────────────────
    def _look(self) -> _Known:
        """See whose game it is. Nothing that the run knows of one account stays when the game turns out to be another's."""
        whose, known = self._whose, self._now
        if whose is None or known is None:
            self._whose = whose = RunAccount(self._task.account_key, unread="opened")
            known = _Known(whose.key, self._owed)
        elif (before := whose.look_again()) is not None:
            self._was_another = self._was_another or before.shown or known.asked
            # An account that was only assumed used nothing: it was used in this game. What one that was shown is owed goes to nobody else.
            if before.shown and self._owed:
                self._write(self._task.log, into=before.key)
                self._give_up()
            if self._guessed and not before.shown:  # nobody else was known here, and what went into that record stays there
                self._task.log("游戏里登录的不是这里原有的那个账号，前面没有读到 UID，做菜用掉的已经从它的库存里扣了，可以重新扫描那个账号的库存。")
            self._guessed = False
            known = _Known(whose.key, self._owed)
        self._now = known
        return known

    @property
    def _known(self) -> _Known:
        return self._now or self._look()

    def was_another(self) -> bool:
        """Look whose game it is, before a dish. True when the run has gone by the record of another account until now: what
        was decided by that one does not hold in this game. It is said once, the run goes by the right one from then on."""
        self._look()
        was, self._was_another = self._was_another, False
        return was

    def key(self) -> str:
        """The account that the run goes by, looked at when nobody has yet."""
        return self._known.key

    @property
    def stock(self) -> Ledger:
        """How much there is of each ingredient, as far as the run knows. Ask for it anew each time: it goes with the account."""
        return self._known.stock

    # ── what goes into the record ───────────────────────────────────────
    def _owner(self, look: bool) -> str | None:
        """Whose record it goes into, what the game has just shown. An account that is only assumed is looked at once more. None as
        long as it could be somebody else's (``RunAccount.may_go_in``)."""
        if look and not (self._whose is not None and self._whose.now.shown):
            self._look()
        return self._whose.key if self._whose is not None and self._whose.may_go_in else None

    def _write(self, log: Log, fresh: StockChange | None = None, *, look: bool = True, into: str | None = None) -> None:
        """Everything that the run puts into the record goes through here, and nothing does while nobody can say whose record that is: then
        it stays owed, as it does when it cannot be written, and goes in with the next. ``into``: whose record it is, when that is
        known already."""
        if fresh is not None:
            self._owed.add(fresh)
        if not self._owed:
            return
        try:
            if (owner := into or self._owner(look)) is not None:
                used = self._owed.has_used
                self._owed.write(owner, log, fresh)
                self._guessed = self._guessed or used and not (self._whose and self._whose.now.shown)
        except TaskStopped:
            raise
        except RECORD_ERRORS as error:
            self._owed.not_written(error, log)

    def write_owed(self, log: Log, *, look: bool) -> None:
        """Try once more to write what could not be before. Without ``look`` nobody looks again whose game it is: a cutscene covers the
        UID, and a stop does not wait."""
        self._write(log, look=look)

    def _give_up(self) -> None:
        """What is still owed goes into no record."""
        if lost := self._owed.drop():
            sure = self._whose is not None and self._whose.may_go_in
            self._task.log(f"库存记录一直没能写入：有{lost}。" if sure else f"没有读到游戏右下角的 UID，这里有几个账号，说不准是谁的：这次{lost}。")

    # ── dishes ──────────────────────────────────────────────────────────
    def _recipe(self, name: str) -> Mapping[str, Any] | None:
        """The dish's entry in the record when it is recorded as learned (state ``unlocked``)."""
        entry = self._known.recipes.get(name)
        return entry if isinstance(entry, Mapping) and entry.get("state") == "unlocked" else None

    def learned(self, name: str) -> bool:
        """The record has the dish as learned (a scan saw it cookable, or a cook taught it).
        待掌握 (proficiency 0) is unlocked in the list but never cooked, so it still needs exploring."""
        entry = self._recipe(name)
        if entry is None:
            return False
        proficiency = entry.get("proficiency")
        return not (_is_number(proficiency) and proficiency == 0)

    def proficiency(self, name: str) -> int | None:
        """The dish's proficiency in the record (0 待掌握 to 4 完美); None when it is not recorded
        as unlocked with a proficiency, or the record cannot be read. One that this run has just taught the game
        is at the beginning, whatever the record says."""
        if name in self._taught:
            return 0
        entry = self._recipe(name)
        proficiency = entry.get("proficiency") if entry is not None else None
        return proficiency if _is_number(proficiency) and proficiency in record.PROFICIENCY_LEVELS else None

    def collected(self, name: str) -> bool | None:
        """The record's handbook collection has the dish, or will. None when that is not known: the record
        keeps no collection (万象收藏 never synced) or cannot be read."""
        collected = self._known.read("collected_recipes")
        items = collected.get("items") if isinstance(collected, Mapping) else None
        return name in items or self._owed.collects(name) if isinstance(items, list) else None

    def mark_learned(self, name: str, category: str, log: Log, *, explored: bool) -> None:
        """Write down a dish the game knows: one made only in free cooking in the handbook
        collection, any other as learned. ``explored``: a cook of this run taught it."""
        if explored:
            self._taught.add(name)
        self._owed.add_dish(name, explored=explored, free_only=category == FREE_ONLY)
        self._write(log)

    # ── what was seen of the ingredients ────────────────────────────────
    def saw(self, readings: Mapping[str, Covered[Survey]], log: Log) -> None:
        """Keep what the slot lists showed for the dishes to come, and write it into the record."""
        # A hidden stack needs the slot's own survey after clearing the badge.
        self.stock.saw(_whole(readings))
        self.update_stock(readings, log)

    def update_stock(self, readings: Mapping[str, Covered[Survey]], log: Log) -> None:
        """Record the raw counts we actually read, before what is kept back and what is cooked."""
        levels, names = self.stock.read_in_full(_whole(readings))
        if levels:
            self._write(log, StockChange("read", levels, names))

    # ── what was used ───────────────────────────────────────────────────
    def explored_with(self, units: Sequence[StackKey], log: Log, *, seen: bool = True) -> None:
        """Take what an explore used off what is known to be there. Without ``seen`` nobody saw what it made, if anything."""
        if not seen:
            return self.may_have_used(one_each(units), log)
        with Spending(self, log, "探索") as spending:
            spending.take_units(units)

    def consume(self, used: Sequence[Used], log: Log) -> list[str]:
        """Take ``used`` off the inventory record. Returns the names of the ingredients taken off (none while that is owed to it)."""
        levels, names = self.stock.by_material(used)
        change = StockChange("used", levels, names)
        if levels:
            self._write(log, change)
        return list(change.written)

    def may_have_used(self, used: Sequence[Used], log: Log) -> None:
        """A cook was started and nobody saw what came of it: at most ``used`` went into it. The record is no longer sure
        of these, and what their lists showed before is forgotten, so that nothing goes by numbers that may be gone."""
        self.stock.doubted(used)
        levels, names = self.stock.by_material(used)
        if levels:
            self._write(log, StockChange("maybe", levels, names), look=False)


def _whole(readings: Mapping[str, Covered[Survey]]) -> dict[str, Survey]:
    """The lists that were seen whole. Of any other there may be more than it showed, so nothing goes by it."""
    return {name: reading.all for name, reading in readings.items() if isinstance(reading, Whole)}


class Spending:
    """Keeps the inventory record in step with one dish while it is made: what it uses comes off as it goes, and is
    said in one line when the dish is over, also when it was stopped. What could not be taken off,
    ``Account.consume`` says."""

    def __init__(self, account: Account, log: Log, what: str):
        self._account = account
        self._log = log
        self._what = what  # what used it, for the line: 这道菜 or 探索
        self._total: dict[str, int] = {}

    def take(self, used: Sequence[Used]) -> None:
        taken = self._account.consume(used, self._log)
        for use in used:
            if use.name in taken:
                self._total[use.name] = self._total.get(use.name, 0) + use.units

    def take_units(self, units: Sequence[StackKey]) -> None:
        """``take`` for a cook of free cooking or 探索, whose units come one by one. The stove tells the ledger itself, round by round,
        as it fills the next one by that."""
        used = one_each(units)
        for unit in used:
            self._account.stock.used(unit)
        self.take(used)

    def may_have_used(self, used: Sequence[Used]) -> None:
        """A cook was started, and nobody saw it counted."""
        self._account.may_have_used(used, self._log)

    def may_have_used_units(self, units: Sequence[StackKey]) -> None:
        """``may_have_used`` for a cook of free cooking or 探索."""
        self.may_have_used(one_each(units))

    def __enter__(self) -> Self:
        self._account.key()  # while the UID shows: what a cook left halfway may have used goes into that record
        return self

    def __exit__(self, ended_by: type[BaseException] | None, *error: object) -> None:
        self._account.write_owed(self._log, look=ended_by is None)
        if self._total:
            self._log(taken_off(self._what, self._total))
