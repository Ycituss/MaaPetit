"""The stove as a run uses it, whatever brought the dish there: the player, who selected it himself (``selected``), or a plan
(``cooker``). Every cook goes through here and has the same listener, so what the game says on the way is heard in one place, whoever
asked for the dish.

Targets are portions (份): each round is set to at most 5 on the batch bar and the last
round to what is left, so 12 portions cook as 5 + 5 + 2.

Without a target and with 今日熟练度已满时停止 on, a dish is cooked to fill the day's proficiency:
the daily portions for its quality, then up to five singles (a strange dish or miracle feast
does not count). With no known threshold, make singles until the game says it is full.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import partial

from obsyc.agent.cooking.dish.l4.account import Account, Spending
from obsyc.agent.cooking.dish.l4.cooker import NotCooked
from obsyc.agent.cooking.slots.l3.chosen_slot import ChosenSlot, SlotChoice
from obsyc.agent.cooking.stock.ledger import Survey
from obsyc.agent.cooking.stock.units import Used
from obsyc.agent.cooking.stove.l3.cook import CookListener, CookOrder, CookRules, CookRun
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.layers.l3.coverage import Covered, mapped

PERFECT = 4  # proficiency 完美: nothing left to raise


def fills_day(rules: CookRules, limited: bool, proficiency: int | None = None) -> bool:
    """Whether a dish is cooked only until 今日熟练度 is full: it stops there and has no other limit
    (``limited``). Not one the record puts at 完美, which gains nothing more and is cooked for the
    dish itself, nor with the batch left as the game shows it."""
    return rules.stop_when_daily_full and rules.auto_max and not limited and proficiency != PERFECT


def made_text(run: CookRun, target: int, rounds: int = 0, t: CookingText = CookingText()) -> str:
    """How far a dish is: of ``target`` portions or, without them, of ``rounds`` rounds (0: no limit)."""
    if target:
        return t("已做 {n}/{target} 份（{rounds} 轮）", n=run.portions, target=target, rounds=run.rounds)
    return t("已完成 {n}/{target} 轮" if rounds else "已完成 {n} 轮", n=run.rounds, target=rounds)


class RoundSpending(Spending):
    """``Spending`` for the rounds of a cook, which the stove tells of by the run so far."""

    _noted = 0  # uses of the run taken off so far

    def round_done(self, run: CookRun) -> None:
        """Take off what the round just cooked used. What the slot lists showed before it goes in first."""
        if not self._noted and run.rounds == 1 and run.surveys:
            self._account.update_stock(run.surveys, self._log)
        fresh = run.used[self._noted:]
        self._noted = len(run.used)
        self.take(fresh)

    def cook_done(self, run: CookRun) -> None:
        """A cook that made no round may have read the lists all the same."""
        if not run.rounds and run.surveys:
            self._account.update_stock(run.surveys, self._log)


class Stove:
    """The stove for one run: the ``rules`` of all its cooks, whose ``account`` they are for, and the player's language. A cook goes
    with what is known of the stock (``Account.stock``), which it counts on and keeps in step.

    It keeps in mind what the slots of the dish hold, so a cook goes on with what the one before put in. Whoever selects another
    dish says so (``other_dish``)."""

    def __init__(self, macros: StoveMacros, account: Account, rules: CookRules, text: CookingText = CookingText()):
        self.macros, self.task = macros, macros.task
        self.account = account
        self.rules = rules
        self.text = text
        self._slots: Sequence[ChosenSlot] = ()  # of the dish at hand, as the last cook left them

    def other_dish(self) -> None:
        """Another dish is selected now. The stock is what it was, but what is known of the slots was of the dish before."""
        self._slots = ()
        self.account.stock.forget_badges()

    def read_stock(self, choices: Sequence[SlotChoice], names: Collection[str], say: Callable[[str], None], *, plain: Collection[str] = (),
                   again: bool = False, believe: Callable[[str, Survey], Survey] | None = None) -> Mapping[str, Covered[Survey]]:
        """See how much there is of the ingredients ``names`` in the lists of the slots they are chosen for, for this cook and those to
        come, and write it down for the account. Only those that the run has not seen yet, or with ``again`` all of them anew. ``plain``
        are those without star levels. ``believe`` leaves out of a reading what cannot be so before anybody goes by it. Gives what was
        read now, by name."""
        stock = self.account.stock
        if again:
            stock.look_again()
            self._slots = ()
        shown: dict[str, Covered[Survey]] = {}
        unread = stock.unread(names)
        if not unread:
            return shown
        if self.macros.slots is None:
            raise NotCooked("缺少食材图标，无法指定食材")
        say(self.text("检查所用食材的库存"))
        self.task.log("检查所用食材的库存。")
        shown = self.macros.slots.survey_selected(choices, unread, plain)
        if believe is not None:
            shown = {name: mapped(reading, partial(believe, name)) for name, reading in shown.items()}
        self.account.saw(shown, self.task.log)
        return shown

    def _listener(self, stage: Callable[[str], None] | None, progress: Callable[[CookRun], None],
                  uncounted: Callable[[Sequence[Used]], None]) -> CookListener:
        """Who hears it: a line for each thing that the stove tells."""
        return CookListener(progress=progress, uncounted=uncounted, stage=stage, text=self.text)

    def cook(self, order: CookOrder, progress: Callable[[CookRun], None],
             stage: Callable[[str], None] | None = None) -> CookRun:
        """Cook the dish that is selected. ``progress`` is told after each round, and ``stage`` what is being done in between."""
        def round_done(run: CookRun) -> None:
            spending.round_done(run)
            progress(run)

        with RoundSpending(self.account, self.task.log, "这道菜") as spending:
            run = self.macros.cook(replace(order, held=self._slots), self.rules, stock=self.account.stock,
                                   listener=self._listener(stage, round_done, spending.may_have_used))
            spending.cook_done(run)
        self._slots = run.slots
        self.account.stock.forget_badges()  # the slots were filled since the lists showed them
        return run
