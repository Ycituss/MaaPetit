"""What a run of the kitchen did that is not in the cooking record yet: what it read of the stock, used of it or may have used, and the
dishes that the game turned out to know.

It belongs into the record of the account whose game it is. Whose that is, and whether that is certain, says the ``Account`` of the run.
Until it is, all of this is owed to the record, and so it is while that cannot be written. The run reckons with it all the same
(``Owed.reckon``). What was done to the stock goes in with one write, in the order in which it was done: nothing comes off twice, and
what was used before a list was read does not come off the numbers that the list showed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

from obsyc.agent.cooking import record
from obsyc.agent.shared.inventory import Inventory

Log = Callable[[str], None]
# What the player hears when the stock cannot be written, by what was done last.
NOT_WRITTEN = {"read": "选料盘点未能写入库存记录", "used": "用掉的食材没能记进库存记录", "maybe": "最后一轮不知道做没做成，没能在库存记录里注明"}


def taken_off(what: str, units: Mapping[str, int]) -> str:
    """The line that says how much of what ``what`` used is off the record, by ingredient."""
    return f"库存记录已扣掉{what}用掉的：" + "、".join(f"{name} {n} 个" for name, n in units.items()) + "。"


@dataclass
class StockChange:
    """What the run read of the stock, used of it or, when nobody saw the end of a cook, may have used, in the words of the record: units
    by material and star level. ``names`` says how the materials are called."""

    how: Literal["read", "used", "maybe"]
    levels: Mapping[str, Mapping[int, int]]
    names: Mapping[str, str]
    left_out: list[str] | None = None  # the materials that this could not be done for; None while it is owed

    def make(self, inventory: Inventory) -> list[str]:
        """Change ``inventory`` accordingly. Gives the materials that this could not be done for."""
        if self.how == "read":
            return record.merge_inventory_levels(inventory, self.levels)
        return record.consume_inventory(inventory, self.levels, seen=self.how == "used")

    @property
    def written(self) -> Counter[str]:
        """The units that are in the record now, by the names of the ingredients."""
        units: Counter[str] = Counter()
        for material, levels in self.levels.items():
            if self.left_out is not None and material not in self.left_out:
                units[self.names[material]] += sum(levels.values())
        return units


def _quoted(names: Mapping[str, str]) -> str:
    return "、".join(f"「{name}」" for name in dict.fromkeys(names.values()))


def _told(changes: Iterable[StockChange]) -> Iterator[str]:
    """What the player hears of these once they are in the record. How much was used is told dish by dish."""
    done, left_out = defaultdict[str, dict[str, str]](dict), defaultdict[str, dict[str, str]](dict)  # what each is called, by material
    for change in changes:
        for material in change.levels:
            (left_out if material in (change.left_out or ()) else done)[change.how][material] = change.names[material]
    if left_out["read"]:
        yield f"{_quoted(left_out['read'])}的星级和库存记录里的对不上，没有更新。"
    if done["read"]:
        yield f"已按选料盘点更新 {len(done['read'])} 种食材的库存。"
    if left_out["used"]:
        yield f"库存记录里没有{_quoted(left_out['used'])}的数量，没有扣。"
    if done["maybe"]:
        yield f"最后一轮不知道做没做成，可能用掉的{_quoted(done['maybe'])}在库存记录里先算拿不准，下次扫描库存或选料时重新数。"


class Owed:
    """What one run owes to the record."""

    def __init__(self) -> None:
        self._stock: list[StockChange] = []
        self._dishes: list[tuple[str, bool, bool]] = []  # as ``add_dish`` was told of them
        self._said = False  # that the stock could not be written

    def __bool__(self) -> bool:
        return bool(self._stock or self._dishes)

    def add(self, change: StockChange) -> None:
        self._stock.append(change)

    def add_dish(self, name: str, *, explored: bool, free_only: bool) -> None:
        """The game knows this dish. ``explored``: a cook of this run taught it. ``free_only``: it is made only in free cooking."""
        self._dishes.append((name, explored, free_only))

    def reckon(self, inventory: Inventory) -> None:
        """Change what the record says of the stock as if it were written."""
        for change in self._stock:
            change.make(inventory)

    def collects(self, dish: str) -> bool:
        """The handbook collection is going to have it."""
        return any(dish == name and (explored or free_only) for name, explored, free_only in self._dishes)

    @property
    def has_used(self) -> bool:
        return any(change.how != "read" for change in self._stock)

    def write(self, key: str, log: Log, fresh: StockChange | None = None) -> None:
        """Put it into the record of ``key``. The stock stays owed when that cannot be written, and what is wrong goes on up. A dish that
        cannot be written is only said. ``fresh`` is what was done just now: whoever used it says so himself."""
        while self._dishes:
            self._write_dish(key, *self._dishes.pop(0), log)
        if not self._stock:
            return
        with record.changing_inventory(key) as inventory:
            left_out = [change.make(inventory) for change in self._stock]
        written, self._stock, self._said = self._stock, [], False
        for change, materials in zip(written, left_out):
            change.left_out = materials
        for line in _told(written):
            log(line)
        if before := sum((change.written for change in written if change.how == "used" and change is not fresh), Counter[str]()):
            log(taken_off("前面", before))

    @staticmethod
    def _write_dish(key: str, name: str, explored: bool, free_only: bool, log: Log) -> None:
        """One made only in free cooking goes into the handbook collection, any other is noted as learned."""
        try:
            if not free_only:
                record.mark_unlocked(key, [name], explored=explored)
            elif not record.mark_collected(key, [name]):
                log(f"料理记录还没有图鉴收集（没同步过万象收藏），「{name}」没有记进去。")
        except record.RECORD_ERRORS as error:
            log(f"「{name}」没有记下：{error}")

    def not_written(self, error: Exception, log: Log) -> None:
        """Say why the stock is still owed, once until it can be written again."""
        if self._stock and not self._said:
            self._said = True
            log(f"{NOT_WRITTEN[self._stock[-1].how]}：{error}")

    def drop(self) -> str:
        """It goes into no record. Gives what that means for the player; nothing when there were only numbers that were read."""
        used, learned = self.has_used, bool(self._dishes)
        self._stock, self._dishes = [], []
        lost = [text for text, there in (("用掉的食材没有从库存里扣", used), ("学会的菜没有记下", learned)) if there]
        again = [text for text, there in (("库存", used), ("菜谱", learned)) if there]
        return f"{'，'.join(lost)}，可以重新扫描{'和'.join(again)}" if lost else ""
