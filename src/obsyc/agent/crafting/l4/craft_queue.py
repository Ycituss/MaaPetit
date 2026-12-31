"""家具制作: make a queue of furniture at the crafting table, one piece after the other.

The queue is worked from the top, so pieces that need the same material get it in that order. Each
piece is found in the list by its name, its materials are read, and as many are made as the game
allows at once, again and again until the queue has what it asked for or the materials run out.
What was made is what was set and the result page confirms, never what was asked for.

A piece not in the list, or without enough materials, is reported and the next one goes on. When it
is not known whether something was made, everything stops: nothing is made twice.

The cards of the list also show which pieces were made before and which are in the backpack. What
came into view on the way is reported along with the queue; a piece not named there is not known.
The report also names the account they belong to, in whose handbook they are marked. When the game
turns out to be another's before anything was made, it names that one; once something was made, the queue ends.

The result goes to ``cache/craft-queue.json`` (``task_report``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from obsyc.agent.crafting.l3.crafting import CraftMacros, Crafted
from obsyc.agent.layers.l3.coverage import Part
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_params import read_session, refuse_unknown
from obsyc.agent.layers.l4.task_report import TaskReport, run_task
from obsyc.agent.layers.task import Task
from obsyc.agent.runtime_paths import cache_path
from obsyc.agent.shared.current_account import RunAccount
from obsyc.agent.shared.l4.reading import run_account

LABEL = "家具制作"
MAX_ORDERS = 100
MAX_WANTED = 999
UID_LOOKS = 3  # the queue does not wait for it long

# How it went with a line of the queue: ``short`` ran out of materials, ``missing`` is not in the list, and of an
# ``unknown`` one more may have been made than ``made`` says. The page takes off its queue what was made of the lines
# whose state it knows (``STATES`` in ``craftQueue.ts``).
type CraftState = Literal["waiting", "working", "done", "short", "missing", "failed", "unknown"]


def report_path() -> Path:
    """Where the client looks."""
    return cache_path("craft-queue.json")


@dataclass
class CraftOrder:
    """One line of the queue, and how it went."""

    id: str
    name: str
    count: int
    made: int = 0
    state: CraftState = "waiting"
    lacking: dict[str, int] = field(default_factory=dict)  # material -> how many more it takes

    @property
    def left(self) -> int:
        return max(0, self.count - self.made)


@dataclass(frozen=True)
class CraftPlan:
    """What to make. Raises ``ValueError`` from ``parse`` when the parameters make no sense."""

    session: str
    orders: tuple[CraftOrder, ...]

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> "CraftPlan":
        session = read_session(params, LABEL)
        refuse_unknown(params, ("session", "queue"))
        queue = params.get("queue")
        if not isinstance(queue, list) or not queue:
            raise ValueError("制作队列是空的。")
        if len(queue) > MAX_ORDERS:
            raise ValueError(f"制作队列最多 {MAX_ORDERS} 种家具。")
        orders = tuple(cls._order(entry) for entry in queue)
        if len({order.name for order in orders}) != len(orders):
            raise ValueError("制作队列里有重复的家具。")
        return cls(session, orders)

    @staticmethod
    def _order(entry: Any) -> CraftOrder:
        name = entry.get("name") if isinstance(entry, Mapping) else None
        count = entry.get("count") if isinstance(entry, Mapping) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError("制作队列里有一项没有家具名字。")
        refuse_unknown(entry, ("id", "name", "count"))
        if type(count) is not int or not 1 <= count <= MAX_WANTED:
            raise ValueError(f"「{name}」的制作数量要是 1 到 {MAX_WANTED} 的整数。")
        return CraftOrder(str(entry.get("id", "")), name.strip(), count)


class CraftReport(TaskReport):
    """What the queue reports: the ``account`` the pieces belong to, every line with how many were made so
    far, and what the cards showed."""

    def __init__(self, plan: CraftPlan, macros: CraftMacros, path: Path | None = None):
        super().__init__(LABEL, plan.session, path or report_path())
        self.account: str | None = None
        self._orders = plan.orders
        self._macros = macros

    def found(self) -> dict[str, Any]:
        return {"account": self.account,
                "queue": [{"id": order.id, "name": order.name, "count": order.count, "made": order.made,
                           "state": order.state, "lacking": order.lacking} for order in self._orders],
                "crafted": sorted(self._macros.crafted), "carried": sorted(self._macros.carried)}

    def close(self, order: CraftOrder, state: CraftState, text: str) -> None:
        order.state = state
        self.publish(f"{order.name} · {text}", required=True)


def crafting_account(task: Task) -> RunAccount:
    """Whose pieces are made. Nobody's when that would be a guess, which is no reason not to craft."""
    whose = run_account(task, LABEL, unread="nobody", looks=UID_LOOKS)
    if whose.now.key is not None and not whose.now.shown:
        task.log("没有读到游戏右下角的 UID，图鉴的收集进度按客户端当前的账号标。")
    return whose


def enough_for_one(crafted: Crafted) -> bool:
    """Whether what is there after ``crafted`` makes at least one more."""
    return all(material.held - material.need * crafted.made >= material.need for material in crafted.materials)


def lacking(crafted: Crafted, left: int) -> dict[str, int]:
    """What ``left`` more pieces need beyond what is there after ``crafted``."""
    more = {material.name: material.need * left - (material.held - material.need * crafted.made)
            for material in crafted.materials}
    return {name: count for name, count in more.items() if count > 0}


def craft_order(macros: CraftMacros, order: CraftOrder, report: CraftReport) -> None:
    order.state = "working"
    report.note(f"{order.name} · 正在找，要做 {order.count} 件")
    while order.left:
        found = macros.find(order.name)
        if isinstance(found, Part):
            report.close(order, "failed", f"没有找到，但没能确认列表都看全了：{found.missing}。可以再试一次")
            return
        if not found.all:
            text = "列表里没有找到，可能还没学会，或者列表开着筛选"
            if (alike := macros.resembling(order.name)) is not None:
                text += f"，也可能是读成了「{alike}」"
            report.close(order, "missing", text)
            return
        crafted = macros.make(order.name, order.left)
        order.made += crafted.made
        short = lacking(crafted, order.left)
        if crafted.made:
            report.publish(f"{order.name} · 做好 {crafted.made} 件，共 {order.made}/{order.count}", required=True)
            macros.back()
        # Short of the whole rest is no reason to stop: the game makes 99 at once at most, and the
        # materials may be enough for some of what is left.
        if order.left and not (crafted.made and enough_for_one(crafted)):
            order.lacking = short
            if short:
                needs = "，".join(f"{name} {count}" for name, count in short.items())
                report.close(order, "short", f"材料不够，还差 {order.left} 件，缺：{needs}")
            else:
                report.close(order, "failed", f"材料够，但「确认制作」点不了，还差 {order.left} 件")
            return
    report.close(order, "done", f"完成，共 {order.made} 件")


def craft_queue(macros: CraftMacros, plan: CraftPlan, report: CraftReport) -> str:
    """Work the queue; the last line of the report. What ends it early is passed on, with the state of the line
    it was at noted."""
    whose = crafting_account(macros.task)
    report.account = whose.now.key
    macros.start()
    for order in plan.orders:
        if order is not plan.orders[0] and (before := whose.look_again()) is not None:
            if before.shown and any(done.made for done in plan.orders):
                raise MacroFailed("游戏里登录的账号变了，后面的没有做。再开始一次就按现在的账号做。")
            report.account = whose.now.key
            macros.task.log("读到了游戏右下角的 UID，图鉴的收集进度按这个账号标。")
        try:
            craft_order(macros, order, report)
        except Exception:
            order.state = "unknown" if macros.awaiting else "failed" if order.left else "done"
            raise
    done = sum(order.state == "done" for order in plan.orders)
    text = f"家具制作结束：共做了 {sum(order.made for order in plan.orders)} 件，{done} 种全部做完"
    rest = len(plan.orders) - done
    return text + (f"，{rest} 种没做完。" if rest else "。")


def craft_queue_task(macros: CraftMacros, params: Mapping[str, Any]) -> bool:
    """The task ``obsyc.craft_queue`` (registered in ``crafting.wiring``)."""
    try:
        plan = CraftPlan.parse(params)
    except ValueError as error:
        macros.task.log(f"{LABEL}未开始：{error}")
        return False
    report = CraftReport(plan, macros)
    return run_task(macros.task, report, lambda: craft_queue(macros, plan, report))


__all__ = ["CraftOrder", "CraftPlan", "CraftReport", "craft_queue", "craft_queue_task", "report_path"]
