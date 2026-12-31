"""The free-cooking tray and the ingredient list beside it: the stock read off the list, the units of
one portion put in and taken out, and the last look before 开始烹饪. Nothing here starts a cook.

* The stock is read under the ingredients' own tabs, or 全部 when they span many.
* Every unit is checked as it lands: the tray grows by one, at the stack's quality, and shows
  the ingredient (or the clicked stack now carries its badge). Before 开始烹饪, on two frames:
  the tray holds the planned units, each with its ``−``, the strip names the dish's tool, and
  the button is the plain one (the high-quality one only when allowed).

What cannot be confirmed raises ``DetectionFailed`` and says why.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import assert_never

from obsyc.agent.cooking.free.l2.free import FreeCookingVision, Sent, TraySlot
from obsyc.agent.cooking.catalog import INVENTORY_TABS
from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.vision import CookStartButton, QuestionKind
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import SEEN, Coverage, Covered
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.free.l3.free_cook import FreeTimings
from obsyc.agent.cooking.free.l3.free_units import FreeDish, FreeSlot, Portion
from obsyc.agent.cooking.stock.ledger import Survey
from obsyc.agent.cooking.stock.units import Stack, StackKey

SLOT_LIMIT = 4  # the tray takes four units, in free cooking as on a dish's 探索菜肴 page


class FreeTray:
    """Holds only the L2 ``FreeCookingVision``: what is in the tray is always read off the screen."""

    def __init__(self, vision: FreeCookingVision, timings: FreeTimings):
        self._vision = vision
        self._t = timings

    def _check_stop(self) -> None:
        if self._vision.task.stopped:
            raise TaskStopped("任务已停止")

    def _look(self) -> tuple[Observation, list[TraySlot]]:
        """A new picture, and what is in the tray on it."""
        observation = self._vision.observe()
        return observation, self._vision.tray(observation)

    # ── the list ────────────────────────────────────────────────────────
    def stock(self, dish: FreeDish) -> Covered[dict[str, Survey]]:
        """Every stack of the ingredients the dish may take, read once with nothing in the tray.
        A stack seen on two overlapping pages counts once; two stacks alike in name, quality,
        stars and count count once too (an undercount is safe). These are not all the units when one that the
        dish takes did not read."""
        wanted = dish.candidates
        names = tuple(sorted(wanted))
        seen: dict[str, set[Stack]] = {name: set() for name in names}
        unread: list[str] = []
        for tab in dish.list_tabs:
            for observation in self._pages(tab):
                for cell in self._vision.cells(observation, wanted, names):
                    if cell.name is None or cell.count == 0:
                        continue
                    stack = StackKey(cell.rank, cell.stars, cell.name)
                    if cell.count is None and dish.takes(stack):
                        unread.append(cell.name)
                    seen[cell.name].add(Stack(stack, cell.count))
        surveys = {name: Survey(dish.tab(name), tuple(sorted(stacks, key=lambda stack: (stack.key, stack.count or 0))))
                   for name, stacks in seen.items()}
        missing = f"有 {len(unread)} 格数量没读清，没算进去：{'、'.join(dict.fromkeys(unread))}" if unread else None
        return Coverage(SEEN, SEEN).of(surveys, unread=missing)

    def _pages(self, tab: int) -> Iterator[Observation]:
        """The pages of list tab ``tab``, from its top to its end. Raises ``DetectionFailed`` when it was not seen to
        come to one of them: nobody may take what is missing for not there."""
        self._check_stop()
        if not self._vision.show_tab(tab):
            raise DetectionFailed(f"食材列表没能切换到「{INVENTORY_TABS[tab][0]}」")
        pages = StackReader(self._vision.stack_list)
        yield from pages
        if pages.walked.missing is not None:
            raise DetectionFailed(f"食材列表没有看全：{pages.walked.missing}")

    # ── units in ────────────────────────────────────────────────────────
    def fill(self, portion: Portion) -> str:
        """Put the units in, one per slot, each seen to land. Returns "", or which unit the list
        does not have: that one and those after it stay out."""
        for index, (slot, unit) in enumerate(zip(portion.dish.slots, portion.units)):
            listed, clicked = self._click_stack(portion.dish, slot, unit)
            if not listed:
                return f"食材列表里没找到{unit.describe()}"
            self._see_landed(slot, unit, index, clicked)
        return ""

    def _click_stack(self, dish: FreeDish, slot: FreeSlot, unit: StackKey) -> tuple[bool, tuple[int, int] | None]:
        """Click one stack of ``unit``, on its own tab or else in 全部. Returns whether the list has
        one, and where it was clicked (None when it was gone from the picture the click needed)."""
        vision = self._vision

        def locate(observation: Observation) -> tuple[int, int] | None:
            cells = [cell for cell in vision.cells(observation, {unit.name}, slot.candidates, counts=False)
                     if cell.name == unit.name and cell.rank == unit.rank and cell.stars == unit.stars]
            if not cells:
                return None
            badged = vision.badged(observation)
            # Rather a stack without a badge: none of its units is in the tray yet.
            return min(cells, key=lambda cell: any(_near(cell.center, stack) for stack in badged)).center

        for tab in dict.fromkeys((dish.tab(unit.name), 0)):
            for observation in self._pages(tab):
                if locate(observation) is None:
                    continue
                self._check_stop()
                _, point = vision.click_found(observation, locate, delay=self._t.settle)  # aimed again when stale
                return True, point
        return False, None

    def _see_landed(self, slot: FreeSlot, unit: StackKey, before: int, clicked: tuple[int, int] | None) -> None:
        """See the tray, which held ``before`` units, grow by ``unit``."""
        vision = self._vision
        for attempt in range(5):
            if attempt:
                vision.task.wait(self._t.poll)
            self._check_stop()
            observation, tray = self._look()
            if len(tray) > before + 1:
                raise DetectionFailed("托盘里多出了不止一份")
            if len(tray) < before + 1 or tray[-1].rank is None:
                continue  # not there yet, or still fading in
            last = tray[-1]
            if last.rank != unit.rank:
                raise DetectionFailed(f"放进托盘的{unit.name}品质不对（{last.rarity}）")
            icon = vision.tray_item(observation, last.center, slot.candidates)
            if icon.sure and icon.name != unit.name:
                raise DetectionFailed(f"托盘第 {before + 1} 格认成了「{icon.name}」，不是{unit.name}")
            if icon.sure or (clicked is not None and any(_near(clicked, stack) for stack in vision.badged(observation))):
                return
        raise DetectionFailed(f"点了{unit.describe()}后，没能确认托盘里多了这一份")

    # ── units out ───────────────────────────────────────────────────────
    def clear(self) -> bool:
        """Take every unit out of the tray from the bottom up (``recipe_explore.clear_ingredients``),
        each removal seen on two frames. True once the tray is seen empty.

        A "−" not sent is sent again. One sent, or uncertain, is sent again only after the tray
        was looked at and has not changed: an extra removal is no harm while emptying it."""
        vision = self._vision
        observation, units = self._look()
        if units:
            vision.task.log(f"正在取下托盘里的 {len(units)} 份食材。")
        for _ in range(SLOT_LIMIT + 3):
            if not units:
                return True
            self._check_stop()
            minus = units[-1].remove
            if vision.warning(observation) is not None or minus is None:
                return False
            command = vision.click(observation, minus, delay=0.3)
            if command.stale:
                # Nothing went out and the picture is out of date: aim from a new one.
                observation, units = self._look()
            elif command.state is not Sent.NOT_SENT:  # not sent: the same "−" again
                observation, units = self._after_removal(len(units))
        return not units

    def _after_removal(self, before: int) -> tuple[Observation, list[TraySlot]]:
        """The tray once two frames running show fewer than ``before`` units, or as it still is
        after a while: that "−" did nothing."""
        for _ in range(5):
            self._check_stop()
            observation, units = self._look()
            if len(units) < before:
                self._vision.task.wait(0.15)
                observation, units = self._look()
                if len(units) < before:
                    break
            self._vision.task.wait(0.15)
        return observation, units

    # ── before 开始烹饪 ─────────────────────────────────────────────────
    def ready(self, portion: Portion) -> tuple[Observation, CookStartButton]:
        """Check everything on two frames. Returns the last one and its button, to click from."""
        self._check(portion)
        self._vision.task.wait(self._t.double_check)
        return self._check(portion)

    def _check(self, portion: Portion) -> tuple[Observation, CookStartButton]:
        vision = self._vision
        self._check_stop()
        observation = vision.observe()
        asked = vision.warning(observation)
        if asked is not None:
            raise DetectionFailed(_unasked(asked.kind))
        tray = vision.tray(observation)
        if len(tray) != len(portion.units):
            raise DetectionFailed(f"托盘应有 {len(portion.units)} 份，识别到 {len(tray)} 份")
        if sorted(unit.rank for unit in tray if unit.rank is not None) != sorted(unit.rank for unit in portion.units):
            raise DetectionFailed("托盘里食材的品质和选的不一致")
        if any(unit.remove is None for unit in tray):
            raise DetectionFailed("托盘里有一份没看到「−」")
        if vision.appliance(observation) != portion.dish.appliance:
            raise DetectionFailed(f"底部厨具不是{portion.dish.tool}")
        button = vision.button(observation)
        if button is None or not button.enabled or button.kind not in ("start", "start_hq"):
            raise DetectionFailed("「开始烹饪」不可用")
        if button.kind == "start_hq" and not portion.hq_allowed:
            raise DetectionFailed("「开始烹饪」显示要用高品质食材，超出品质范围")
        return observation, button


def _unasked(kind: QuestionKind) -> str:
    """The game asks before anybody clicked 开始烹饪."""
    match kind:
        case "high_quality":
            return "出现了高品质食材确认框"
        case _:
            assert_never(kind)


def _near(first: tuple[int, int], second: tuple[int, int], tolerance: int = 14) -> bool:
    return abs(first[0] - second[0]) <= tolerance and abs(first[1] - second[1]) <= tolerance
