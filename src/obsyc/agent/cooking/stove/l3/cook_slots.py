"""The slots a dish has chosen ingredients for, through one cook at the stove.

``SlotMacros`` puts an ingredient into one slot and reads its stock. What the slots of a dish mean to
each other is here: which of them still hold what they were filled with, in which order the others are
filled, what each may take of a stock they share, and how many portions that makes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l3.failure import MacroFailed

from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.ledger import Ledger, Survey
from obsyc.agent.cooking.stock.shares import portions_from_stock, slots_out
from obsyc.agent.cooking.stove.l3.cook import CookEnded
from obsyc.agent.cooking.stove.l3.cook_policy import Cook
from obsyc.agent.cooking.slots.l3.chosen_slot import StockPart, ChosenSlot, SlotSeen
from obsyc.agent.cooking.slots.l3.round_budget import RoundBudget, SlotNeed
from obsyc.agent.cooking.slots.l3.slots import SlotMacros, Stage


@dataclass
class _Filling:
    """How one round fills the slots."""

    want: int  # units each slot is to hold
    left: int | None  # portions still to cook; None without a limit
    order: Sequence[ChosenSlot]
    surveys: dict[str, Survey]  # the stock as last read, by ingredient
    budget: RoundBudget = field(default_factory=RoundBudget)
    kept: set[int] = field(default_factory=set)  # slots that hold their units already
    # How many slots share what the kept ones leave of their stack; None when none is kept. The full
    # target was checked for that stack already, so they only have to budget for this round.
    sharing: int | None = None
    pending: set[int] = field(default_factory=set)  # slots still to be filled on a change of ingredients


class ChosenSlots:
    """The chosen slots of one cook. ``fill`` gets them ready for a round and says how many portions
    they allow, ``seen`` reads them off a picture, ``consume`` takes a finished round off them."""

    def __init__(self, cook: Cook, macros: SlotMacros | None, stock: Ledger):
        self._stove = cook.stove
        self._order = cook.order
        self._listener = cook.listener
        self._run = cook.run
        self._policy = cook.policy
        self._macros = macros  # None without the ingredient pictures: no slot can be filled then
        self._stock = stock
        self.plans = [ChosenSlot(choice) for choice in cook.order.choices]
        chosen = {choice.index: (choice.name,) for choice in cook.order.choices}
        goes_in = [chosen.get(index, accepts) for index, accepts in enumerate(cook.order.slot_names or ())]  # nothing when the recipe is not known
        for plan in self.plans:
            same = [other for other in self.plans if other is not plan and other.choice.name == plan.choice.name]
            plan.shared = bool(same)  # one stack may feed two slots: refill through the list
            plan.apart = tuple(other.choice.index for other in same if other.choice.part != plan.choice.part)
            plan.alone = refill.alone(plan.choice.index, plan.choice.name, goes_in)
            before = next((slot for slot in cook.order.held if slot.alone and slot.choice == plan.choice), None)
            if before is not None and plan.alone:
                plan.stack, plan.left, plan.stock = before.stack, before.left, before.left
        self._run.slots = self.plans

    def seen(self, observation: Observation) -> list[SlotSeen]:
        """What each chosen slot shows on ``observation``."""
        assert self._macros is not None  # nothing was filled without them
        return [self._macros.seen(plan, observation) for plan in self.plans]

    def consume(self, portions: int) -> None:
        if self.plans and self._macros is not None:
            self._macros.charge(self.plans, portions)

    def fill(self) -> None:
        """Fill each slot for the portions the next round may make, refusing more than the stock holds, and have
        them decided again by what the slots took. Without a batch control on the cooking screen a cook makes 1, so each
        slot needs 1. Ends the cook when a slot cannot be filled or the stock is used up."""
        policy, run = self._policy, self._run
        for plan in self.plans:  # in every round: what a list showed may be forgotten since the last one (``Ledger.used``)
            plan.counted = self._stock.shown(plan.choice.name) is not None
        end = policy.used_up(self._spent({
            plan.choice.part: plan.first - run.portions * self._uses(plan) for plan in self.plans}))
        if end is not None:
            raise end
        want = policy.portions()
        assert want is not None  # chosen slots limit every round
        if want > 1 and self._without_bar():
            want = 1  # the checks before the click still confirm it on two pictures
        try:
            filling = self._filling(want, policy.left, first=not run.portions)
            units = [filling.want if plan.choice.index in filling.kept else self._fill(plan, filling)
                     for plan in filling.order]
        finally:
            if not run.rounds:
                self._note_first_readings()
        if policy.asks_stock:
            for plan in self.plans:
                plan.first = plan.stock or 0
            policy.stock_allows(portions_from_stock((plan.stock, self._uses(plan)) for plan in self.plans))
        end = policy.filled(units)
        if end is not None:
            raise end

    def _filling(self, want: int, left: int | None, *, first: bool) -> _Filling:
        """Which slots a round has to fill, and in which order. ``first``: no round was cooked yet, so with
        ``rotate`` the slots may change from another ingredient."""
        plans, macros = self.plans, self._macros
        filling = _Filling(want, left, plans, {name: shown for name in {plan.choice.name for plan in plans}
                                               if (shown := self._stock.shown(name)) is not None})
        changing = self._order.rotate and first
        if macros is not None:
            if all(plan.choice.part == plans[0].choice.part for plan in plans):
                self._keep_filled(macros, filling)
            elif changing:
                filling.order = macros.fill_order(plans, None)
        if changing:
            filling.pending = {plan.choice.index for plan in filling.order} - filling.kept
        return filling

    def _keep_filled(self, macros: SlotMacros, filling: _Filling) -> None:
        """With one ingredient for every slot: leave alone the slots that hold their units already."""
        plans = self.plans
        first = plans[0]
        if len(plans) > 1:
            # Finish a short stack before refilling. Unplacing it while two stacks
            # are badged could remove food from the other slot.
            sources = {plan.source for plan in plans}
            if None not in sources and len(sources) == len(plans) and all(plan.left > 0 for plan in plans):
                filling.want = min(filling.want, *(plan.left for plan in plans))
            filling.kept = macros.refilled_slots(plans, filling.want, filling.budget)
        stock = filling.surveys.get(first.choice.name)
        if (not filling.kept and stock is not None and (len(plans) > 1 or first.stack is None)
                and self._covers(stock, filling.left)):
            try:
                filling.kept = macros.confirmed_slots(plans, stock, filling.want, filling.budget)
            except MacroFailed as error:
                raise self._policy.list_failed(str(error)) from error
        if filling.kept and len(filling.kept) < len(plans):
            kept = next(plan for plan in plans if plan.choice.index in filling.kept)
            filling.sharing = len(plans) - len(filling.kept)
            # Only this exact stack was accounted for, even when every star
            # level is counted together.
            reading = stock or kept.survey
            if reading is not None:
                filling.surveys[first.choice.name] = replace(reading, stacks=tuple(
                    stack for stack in reading.stacks if stack.key == kept.stack))
        elif not filling.kept and stock is not None and len(plans) > 1:
            filling.order = macros.fill_order(plans, stock)

    def _covers(self, stock: Survey, left: int | None) -> bool:
        """``stock`` holds the portions asked for, as far as they must be there."""
        if self._order.rotate or left is None:
            return True
        usable = self.plans[0].choice.allowed.of(stock.stacks).levels()
        return sum(usable.values()) >= left * len(self.plans)

    def _fill(self, plan: ChosenSlot, filling: _Filling) -> int:
        """Put the round's units into one slot. Returns how many it holds."""
        choice, listener = plan.choice, self._listener
        uses, portions = self._uses(plan), filling.left
        if filling.sharing is not None:
            uses, portions = filling.sharing, filling.want
        need = SlotNeed(filling.want, uses, portions if self._policy.stock_holds_target else None)
        if plan.shared:
            plan.stack = None
        filling.pending.discard(choice.index)
        plan.pending = tuple(filling.pending)
        plan.survey = filling.surveys.get(choice.name)
        listener.tell("正在为第 {slot} 格{action}「{name}」", slot=choice.index + 1, action=listener.text("检查"),
                      name=listener.text(choice.name))
        if self._macros is None:
            raise self._unfilled(plan, "缺少食材图标，无法指定食材")
        try:
            placed, problem = self._macros.prepare(plan, need, filling.budget, Stage(listener.stage, listener.text))
        except MacroFailed as error:
            raise self._policy.list_failed(f"第 {choice.index + 1} 格选料失败：{error}") from error
        if problem is not None:
            raise self._unfilled(plan, problem)
        if plan.survey is not None:
            filling.surveys[choice.name] = plan.survey
        return placed

    def _unfilled(self, plan: ChosenSlot, problem: str) -> CookEnded:
        return self._policy.unfilled(plan.choice.index, problem, out=plan.out,
                                     spent=self._spent({plan.choice.part: plan.stock or 0}))

    def _note_first_readings(self) -> None:
        for plan in self.plans:
            if plan.read is not None and not plan.counted:
                self._run.surveys.setdefault(plan.choice.name, plan.read)

    def _uses(self, plan: ChosenSlot) -> int:
        """How many of the dish's slots ``plan``'s ingredient is chosen for, at its star levels."""
        return sum(1 for other in self.plans if other.choice.part == plan.choice.part)

    def _spent(self, left: dict[StockPart, int]) -> tuple[int, ...]:
        """The slots that need another ingredient, from the units left of what was chosen for them."""
        return slots_out([(plan.choice.index, plan.choice.part) for plan in self.plans], left)

    def _without_bar(self) -> bool:
        """The cooking screen shows 开始烹饪 without any batch control, on one picture."""
        observation = self._stove.observe()
        button = self._stove.button(observation)
        return button is not None and self._stove.batch(observation, button).state == "none"
