"""L3 macros for free cooking (自由烹饪): put one portion of a dish's ingredients into the tray
and cook it once, so that the game learns the dish (探索; 解锁 is what the cooking level does),
or, for a dish it knows already, to make one more (``cook``, a 什锦 dish in 自动做菜).

What the stable 菜谱探索 does in free cooking (``recipe_explore._ExploreSession.explore_one``
with ``free_target``, a58ae498), on the L2 free-cooking vision: ``free_units`` chooses the units,
``free_tray`` puts them in and checks them, ``free_cook`` follows the cook to its result.

The units come from what the run surely knows to be there (``stock``, its ledger); when that is not enough
to go by, or a unit it planned is not in the list, the list is read once from the screen, before
anything goes into the tray.

A macro cooks at most once and never retries a cook whose outcome it did not see.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from obsyc.agent.cooking.free.l2.free import FreeCookingVision
from obsyc.agent.cooking.screen.l2.cooking_page import Page
from obsyc.agent.cooking.screen.l3.cooking_page import NotOpened, go_to
from obsyc.agent.layers.l2.closed_loop import STALE_LOOKS, DetectionFailed
from obsyc.agent.layers.l3.coverage import Part
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.free.l3.free_cook import FreeCook, FreeCookResult, FreeTimings, Uncounted
from obsyc.agent.cooking.free.l3.free_tray import SLOT_LIMIT, FreeTray
from obsyc.agent.cooking.free.l3.free_units import CLAIMED, FreeDish, Portion, plan_units
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock.units import units_in


class TrayPage(NamedTuple):
    """A page with a tray to cook from."""

    name: str  # how the player is told of it
    not_open: str  # and that it is not open
    can_fail: bool  # a cook there may not make the dish, and the page that says so does not read (``FreeCook``)


TRAY_PAGES = {
    Page.FREE: TrayPage("自由烹饪", "不在自由烹饪界面，没有选料。", can_fail=False),
    Page.EXPLORE: TrayPage("探索菜肴", "不在「探索菜肴」页面，没有选料。", can_fail=True),
}


class _NoUnits(Exception):
    """The list on the screen gives no units to cook with, and why. ``short``: the stock in range is
    short (not a list that did not read, or a set another dish would claim)."""

    def __init__(self, why: str, *, short: bool):
        super().__init__(why)
        self.short = short


class FreeCookMacros:
    """L3 for the free-cooking screen. Holds only the L2 ``FreeCookingVision``."""

    def __init__(self, vision: FreeCookingVision, timings: FreeTimings = FreeTimings()):
        self._vision, self.task = vision, vision.task
        self.t = timings
        self._tray = FreeTray(vision, timings)
        self._page = Page.FREE  # the page a cook is made on: ``explore`` has its own

    @property
    def knows_dishes(self) -> bool:
        """The dish pictures ``cook`` tells the dish by are there."""
        return self._vision.knows_dishes

    def _check_stop(self) -> None:
        if self._vision.task.stopped:
            raise TaskStopped("任务已停止")

    # ── macros ──────────────────────────────────────────────────────────
    def enter(self) -> None:
        """Be in free cooking."""
        if isinstance(go_to(self._vision.cooking_pages, Page.FREE), NotOpened):
            raise MacroFailed("没有进入自由烹饪。请在灶台打开菜谱列表或自由烹饪后再运行。")

    def open_explore(self) -> bool:
        """Be on the 探索菜肴 page of the dish that is selected in the recipe list. False when the dish has no such
        button, or the page did not open."""
        return not isinstance(go_to(self._vision.cooking_pages, Page.EXPLORE), NotOpened)

    def explore(self, dish: FreeDish, *, stock: Ledger, uncounted: Uncounted) -> FreeCookResult:
        """``explore`` on the dish's 探索菜肴 page (``open_explore``) instead of free cooking: the
        page takes every slot, four too, and its list sits lower. Its tray, tool strip, 开始烹饪
        and result pages are free cooking's; a page none of those match is taken as a failed
        explore (its words change), closed with a click, and reported."""
        self._page = Page.EXPLORE
        try:
            return self.unlock(dish, stock=stock, uncounted=uncounted)
        finally:
            self._page = Page.FREE

    def clear_tray(self) -> bool:
        """Take every unit out of the tray. True once it is seen empty."""
        return self._tray.clear()

    def cook(self, dish: FreeDish, *, stock: Ledger, uncounted: Uncounted) -> FreeCookResult:
        """``explore`` for a dish the game knows: the same choice of units and checks, and done when
        获得物品 shows the dish's picture (``cooked``), or a page names it (``unlocked``: the game
        did not know it after all)."""
        return self._once(dish, stock, uncounted, known=True)

    def unlock(self, dish: FreeDish, *, stock: Ledger, uncounted: Uncounted) -> FreeCookResult:
        """Cook ``dish`` once to explore it: ``unlocked`` when a result page names it, ``cooked`` when the game turns out
        to know it (``_once``)."""
        return self._once(dish, stock, uncounted, known=False)

    def _once(self, dish: FreeDish, stock: Ledger, uncounted: Uncounted, *, known: bool) -> FreeCookResult:
        """Cook ``dish`` once in free cooking with the cheapest ingredients that may be used.

        The units are planned from what ``stock`` is sure of, when that is enough (``Ledger.for_tray``), with
        no walk through the list first; a planned unit the list does not have sends the tray back empty,
        and the screen is read and planned again once.

        Preconditions: at the stove in free cooking; the dish takes one to four units. Raises
        ``MacroFailed`` when the screen is not free cooking or the tray cannot be emptied or the
        tool switched, and after a cook whose pages never settled. ``uncounted`` gets the units of a cook
        that was started and then left without a result, by a stop or an error."""
        vision, there = self._vision, stock.for_tray(dish.allowed, dish.takes)
        if not vision.can_pick:
            return FreeCookResult("skipped", "缺少食材图标，无法自动选料")
        if not 1 <= len(dish.slots) <= SLOT_LIMIT:
            return FreeCookResult("skipped", f"托盘最多放 {SLOT_LIMIT} 份食材，这道菜要 {len(dish.slots)} 格")
        self._start_clean()
        recorded = plan_units(dish, there)[0] if there is not None else None
        portion = Portion(dish, () if recorded is None else tuple(recorded))
        try:
            if recorded is None:
                portion = self._plan_from_screen(portion)
            if not vision.select_appliance(dish.appliance):
                self._check_stop()
                raise MacroFailed(f"没能切换到{dish.tool}，请检查底部的厨具栏。")
            self._log_choice("选用" if recorded is None else "选用（按库存记录）", portion)
            missing = self._tray.fill(portion)
            if missing and recorded is not None:
                portion = self._plan_again(portion, missing)
                missing = self._tray.fill(portion)
            if missing:
                raise DetectionFailed(missing)
            return self._make(FreeCook(vision, self.t, portion, page=self._page, can_fail=TRAY_PAGES[self._page].can_fail, known=known), uncounted)
        except _NoUnits as problem:
            return FreeCookResult("skipped", str(problem), short=problem.short)
        except DetectionFailed as problem:
            return self._back_out(str(problem), portion)

    # ── steps ───────────────────────────────────────────────────────────
    def _start_clean(self) -> None:
        """Be on the page the cook starts from, with no modal over it and nothing in the tray."""
        vision = self._vision
        observation = vision.observe()
        if vision.mode(observation) != self._page:
            raise MacroFailed(TRAY_PAGES[self._page].not_open)
        warning = vision.warning(observation, structural=True)
        if warning is not None:
            vision.dismiss_warning(observation, warning)
        self._check_stop()
        if not self._tray.clear():
            raise MacroFailed("没能确认自由烹饪的托盘已清空，没有选料。")

    def _plan_from_screen(self, portion: Portion) -> Portion:
        """``portion`` with units planned from what the list shows."""
        dish = portion.dish
        try:
            read = self._tray.stock(dish)
        except DetectionFailed as error:
            raise _NoUnits(str(error), short=False) from error
        shown, missing = (read.seen, f"（{read.missing}）") if isinstance(read, Part) else (read.all, "")
        units, why = plan_units(dish, units_in((stack for survey in shown.values() for stack in survey.stacks), dish.takes))
        if units is not None:
            return replace(portion, units=tuple(units))
        raise _NoUnits(why + missing, short=not why.startswith(CLAIMED))

    def _plan_again(self, portion: Portion, missing: str) -> Portion:
        """The record ``portion`` was planned from is behind the bag: empty the tray, read the list
        on the screen once and plan again."""
        self._vision.task.log(f"{missing}，库存记录可能过时了，改为读屏幕上的食材重新选料。")
        if not self._tray.clear():
            raise MacroFailed(f"{missing}；托盘没能清空，已停下。")
        portion = self._plan_from_screen(portion)
        self._log_choice("改为选用", portion)
        return portion

    def _log_choice(self, how: str, portion: Portion) -> None:
        self._vision.task.log(f"{TRAY_PAGES[self._page].name}「{portion.dish.name}」{how}：" + "、".join(portion.describe()))

    def _make(self, cook: FreeCook, uncounted: Uncounted) -> FreeCookResult:
        """Check the tray, click 开始烹饪, once, and follow the cook to its end. A click refused as stale (the picture
        went out of date after the checks) sent nothing: everything is checked again on new frames before
        the next, at most ``STALE_LOOKS`` times."""
        result: FreeCookResult | None = None
        try:
            for _ in range(STALE_LOOKS + 1):
                if cook.click_start(*self._tray.ready(cook.portion)):
                    result = cook.follow()
                    return result
        finally:  # whatever ended it
            if result is None and cook.may_have_cooked:
                uncounted(cook.portion.units)
        raise DetectionFailed("点「开始烹饪」前画面一再过期，没有按旧画面点击")

    def _back_out(self, problem: str, portion: Portion) -> FreeCookResult:
        """Nothing was cooked: empty the tray again and report why."""
        self._vision.diagnostic(f"自由烹饪选料：{problem}", self._vision.observe(), {"units": portion.describe()})
        if not self._tray.clear():
            raise MacroFailed(f"{problem}；托盘没能清空，已停下。")
        return FreeCookResult("skipped", problem, portion.units)
