"""L3 macros for the cooking screen's ingredient slots: put a chosen ingredient into a slot
through its list, and check what a slot shows.

``SlotMacros.prepare`` is one slot from the cooking screen back to it; around it are the looks at the
cooking screen that save opening a list. The steps in the list are ``slot_survey`` (what is there) and
``slot_fill`` (out and in) over ``picker_list``; ``round_budget`` says how many units a slot may take.

None of them clicks 开始烹饪: what they may use of the cooking screen is ``StoveView``, which has
no start; ``StoveMacros`` decides on cooking.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

from obsyc.agent.cooking.slots.l2.picker import NOTHING, IngredientPicker, SlotIcon
from obsyc.agent.cooking.vision.batch import MAX_BATCH
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Covered

from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.allowance import Stock
from obsyc.agent.cooking.stock.ledger import Badge, Survey
from obsyc.agent.cooking.stock.units import Stack
from obsyc.agent.cooking.slots.l3.picker_list import ALL_TAB, OpenSlot, PickerList, Point, SlotReader, StoveView
from obsyc.agent.cooking.slots.l3.slot_fill import put_in, take_out
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice, ChosenSlot, SlotSeen, SlotShown
from obsyc.agent.cooking.slots.l3.round_budget import Ledgers, Refused, RoundBudget, Share, SlotNeed
from obsyc.agent.cooking.slots.l3.slot_survey import SlotSurveyor



@dataclass(frozen=True)
class Stage:
    """Names the step under way in the floating window, in its language; silent without one."""

    show: Callable[[str], None] | None = None
    text: CookingText = CookingText()

    def __call__(self, source: str, **values: str | int) -> None:
        if self.show is not None:
            self.show(self.text(source, **{key: self.text(value) if isinstance(value, str) else value
                                           for key, value in values.items()}))


class SlotMacros:
    """L3 for the ingredient slots of the cooking screen. Holds only L2 visions: what it may use
    of the stove (``StoveView``) and the slot picker."""

    def __init__(self, stove: StoveView, picker: IngredientPicker):
        self._stove = stove
        self._picker = picker
        self._slots = SlotReader(stove, picker)
        self._pages = PickerList(stove, picker, self._slots)
        self._surveyor = SlotSurveyor(self._pages)
        self._ledgers = Ledgers()

    # ── one slot ────────────────────────────────────────────────────────
    def prepare(self, plan: ChosenSlot, need: SlotNeed, budget: RoundBudget,
                stage: Stage = Stage()) -> tuple[int, str | None]:
        """Make the slot of ``plan`` hold the units ``need`` asks of its chosen ingredient, from the
        cooking screen back to it. Returns (units in the slot, None) or (0, why not, user-facing).

        When the slot already shows the ingredient and there is enough left of what it was filled from
        (``ChosenSlot.left``), the game's own refill is right: nothing to do. With more units in the slot than
        that, the game topped it up with something else. Then, as players do
        it, in the slot's list: read every stack of the ingredient with its count, take as usable
        what the plan allows of them (``SlotChoice.allowed``) less what the round's slots before
        took, refuse when that is not enough, take the game's choice out with its badge ``−``, then
        click the stacks with the fewest stars first and ``+`` up to the units, never past the usable
        units of a star level."""
        try:
            return self._prepare(plan, need, budget, stage)
        except DetectionFailed as error:  # the picture kept going out of date: nothing old was clicked
            return 0, str(error)

    def _prepare(self, plan: ChosenSlot, need: SlotNeed, budget: RoundBudget, stage: Stage) -> tuple[int, str | None]:
        """The steps of ``prepare``."""
        choice = plan.choice
        observation = self._stove.observe()
        centers = self._slots.centers(observation)
        if choice.index >= len(centers):
            return 0, f"没有找到第 {choice.index + 1} 个食材槽"
        shows = self._picker.slot_icon(observation, centers[choice.index], choice.candidates)
        placed = self._slots.first_look(centers[choice.index])
        if placed is None:
            return 0, f"读不到第 {choice.index + 1} 个槽位的数量"
        if plan.stack is not None and need.units <= placed <= plan.left and shows.sure and shows.name == choice.name:
            return need.units, None
        if placed > 0 and (not shows.sure or shows.name is None):
            return 0, f"认不出第 {choice.index + 1} 个槽位里现在的食材"
        holding = self._holding(observation, centers, plan, need.uses)
        plan.stack = None  # until it is filled again: a failure on the way leaves it unknown
        others = tuple(center for index, center in enumerate(centers) if index != choice.index)
        slot = OpenSlot(self._pages, choice, centers[choice.index], others, pending=plan.pending,
                        held=shows.name if placed > 0 else None, placed=placed)
        self._pages.open(observation, choice.index)
        started, moved = self._picker.task.now(), self._pages.stacks.moved
        units, problem = 0, None
        try:
            self._survey(slot, plan, stage)
            share = self._ledgers.allow(plan, need, budget, holding)
            units = self._swap(slot, plan, share, stage)
        except (DetectionFailed, Refused) as error:
            # Also when a step in the list could not confirm its result: the list still gets its
            # record and is closed.
            problem = str(error)
        self._stove.task.log(f"选料「{choice.name}」：翻页 {self._pages.stacks.moved - moved} 次，"
                        f"用时 {self._picker.task.now() - started:.1f} 秒。")
        if problem is not None:
            self._record_problem(problem, plan, need, shows)
        self._pages.close()
        return units, problem

    def _survey(self, slot: OpenSlot, plan: ChosenSlot, stage: Stage) -> None:
        """See to it that the plan has a survey of its ingredient with the stars of every stack, under
        the ingredient's own tab, or under 全部 when that does not show it."""
        choice, pages, survey = plan.choice, self._pages, plan.survey
        tab = pages.show(choice.tab(choice.name) if survey is None else survey.tab)
        if survey is None:
            self._report(stage, "检查所用食材的库存")
            survey = plan.saw(self._surveyor.survey(choice, tab, slot.held))
            if not survey.stacks and tab != ALL_TAB and pages.switch(ALL_TAB):
                survey = plan.saw(self._surveyor.survey(choice, ALL_TAB, slot.held))
        if not survey.stacks:
            plan.run_out()  # also when not all of the list was seen: what was not found does not go in, another ingredient may
            raise Refused(f"食材列表里没有找到「{choice.name}」")
        if choice.require_stars and not _all_starred(survey):
            # Another slot can keep the badge in place after this one is emptied.
            # Take a new snapshot: returning units can also change a readable stack.
            plan.forget()
            if slot.held is not None:
                self._empty(slot, stage)
                tab = pages.show(survey.tab)
                pages.hints.forget(choice.name, tab)
                survey = plan.saw(self._surveyor.survey(choice, tab))
            if not survey.stacks or not _all_starred(survey):
                plan.forget()
                raise Refused(f"未能确认「{choice.name}」被遮挡的星级")

    def _swap(self, slot: OpenSlot, plan: ChosenSlot, share: Share, stage: Stage) -> int:
        """Take out what the slot holds and put its share in. The units it holds then."""
        assert plan.survey is not None
        choice, tab = plan.choice, plan.survey.tab
        # Returned units may increase capacity on lists showing free stock. They do not
        # change the observed counts used to distinguish stacks behind badges.
        back = slot.placed if slot.held == choice.name else 0
        self._empty(slot, stage)
        self._pages.show(tab)
        self._report(stage, "正在为第 {slot} 格{action}「{name}」", slot=choice.index + 1, action="选择",
                     name=choice.name)
        filled = put_in(slot, share, tab, back)
        if not filled.units:
            # The picker was searched and the slot is still empty. Let rotation
            # try another choice without writing an inferred zero to inventory.
            plan.run_out()
            raise Refused(f"没能把「{choice.name}」放进槽位")
        self._ledgers.record(plan, filled, share.stock)
        lower = plan.refilled_with
        if lower is not None and plan.stack is not None and not plan.told:
            plan.told = True
            self._stove.task.log(f"背包里还有{f' {lower}★ 的' if lower else '没看清星级的'}「{choice.name}」，游戏续料会先拿它们，"
                                 f"所以每轮都要重新放一次 {plan.stack.stars}★ 的。")
        return filled.units

    def _empty(self, slot: OpenSlot, stage: Stage) -> None:
        """Take everything out of the slot. When the game topped a short pick up with other ingredients, the slot shows one of
        them after the other."""
        for _ in range(MAX_BATCH):
            if slot.held is None:
                return
            self._report(stage, "正在取出第 {slot} 格的「{name}」", slot=slot.choice.index + 1, name=slot.held)
            take_out(slot)
        if slot.held is not None:
            raise Refused(f"没能把「{slot.held}」从槽位里拿出来")

    def _report(self, stage: Stage, source: str, **values: str | int) -> None:
        self._stove.task.log(source.format(**values) + "。")
        stage(source, **values)

    def _record_problem(self, problem: str, plan: ChosenSlot, need: SlotNeed, shows: SlotIcon) -> None:
        self._picker.diagnostic(f"指定食材：{problem}", self._stove.observe(), {
            "slot": plan.choice.index, "want": plan.choice.name, "count": need.units, "held": shows.name,
            "stock": plan.stock})

    def _holding(self, observation: Observation, centers: Sequence[Point], plan: ChosenSlot, uses: int) -> int:
        """Units of ``plan``'s ingredient the slots hold on the cooking screen: all a read of its
        list can leave out. 0 when a slot not chosen for it shows it too: the game takes from it
        there, which the bookkeeping does not see, so no read may be raised (review of #955). Slots
        that hold it to other star levels (``ChosenSlot.apart``) take from stacks this read does not
        count."""
        name, index = plan.choice.name, plan.choice.index
        showing = []
        for at, center in enumerate(centers):
            if at in plan.apart:
                continue
            icon = self._picker.slot_icon(observation, center, plan.choice.candidates)
            if icon.sure and icon.name == name:
                showing.append((at, center))
        if sum(1 for at, _ in showing if at != index) > uses - 1:
            return 0  # more slots than the others chosen for it show it
        return sum(self._slots.units(observation, center) or 0 for _, center in showing)

    def charge(self, plans: Sequence[ChosenSlot], portions: int) -> None:
        """A completed round took ``portions`` units out of each slot of ``plans``."""
        self._ledgers.charge(plans, portions)

    def survey_selected(self, choices: Sequence[SlotChoice], wanted: set[str],
                        plain: Collection[str] = ()) -> dict[str, Covered[Survey]]:
        """Read the selected ingredients together, once per compatible picker and tab. ``plain``: those without star levels."""
        return self._surveyor.survey_selected(choices, wanted, plain)

    # ── on the cooking screen ───────────────────────────────────────────
    def seen(self, plan: ChosenSlot, observation: Observation) -> SlotSeen:
        """What the plan's slot shows on ``observation`` (``SlotSeen``)."""
        centers = self._slots.centers(observation)
        index = plan.choice.index
        if index >= len(centers):
            return SlotSeen(index, plan.choice.name, None, None)
        icon = self._picker.slot_icon(observation, centers[index], plan.choice.candidates)
        return SlotSeen(index, plan.choice.name, centers[index], icon)

    def shown(self, observation: Observation, names: Sequence[Sequence[str]] | None = None) -> list[SlotShown]:
        """Each slot's ingredient on ``observation``, read off the cooking screen (nothing is
        clicked): matched against ``names[i]``, the names slot ``i`` accepts, or against every
        ingredient picture when they are not known. The game shows one ingredient in a slot even
        when it made up a short stock with another, so this is what the slot shows, not all it holds."""
        every: tuple[str, ...] | None = None
        found = []
        for index, slot in enumerate(self._slots.rows(observation)):
            accepts = names[index] if names is not None and index < len(names) else ()
            if not accepts:
                every = every if every is not None else self._picker.names()
                accepts = every
            icon = NOTHING if slot.empty else self._picker.slot_icon(observation, slot.center, accepts)
            found.append(SlotShown(index, icon, slot.rank))
        return found

    def confirmed_slots(self, plans: Sequence[ChosenSlot], stock: Survey, want: int, budget: RoundBudget) -> set[int]:
        """One 10 badge on a verified stack accounts for both 5/5 slots of the dish."""
        choice = plans[0].choice
        if stock.badge is None and plans[0].stack is None:
            return set()
        read = choice.allowed.of(stock.stacks)
        if read.problem or refill.lowest(read.allowed) != refill.lowest(stock.stacks):
            return set()  # what the game fills the slots with is not to be used
        full = self._full_slots(plans)
        if not full:
            return set()
        kept = [plan for plan, _ in full]
        badge = stock.badge or self._surveyor.check_badge(kept[0].choice, stock.tab)
        if badge is None or badge.placed != MAX_BATCH * len(kept) or any(rank != badge.stack.rank for _, rank in full):
            return set()
        if refill.instead_of(badge.stack, stock.stacks) is not None:
            return set()  # they would be right for this round only
        owned = _owned(badge, read)
        if owned is None or owned < badge.placed + want * (len(plans) - len(kept)):
            return set()
        if not self._ledgers.adopt(kept, Stack(badge.stack, owned), read, SlotNeed(want, len(plans)), budget):
            return set()
        for plan in kept:
            plan.survey = stock
        self._stove.task.log(f"已确认「{choice.name}」{badge.stack.stars}★ 共 {badge.placed} 个，沿用 {len(kept)} 个槽位。")
        return {plan.choice.index for plan in kept}

    def _full_slots(self, plans: Sequence[ChosenSlot]) -> list[tuple[ChosenSlot, int | None]]:
        """The slots that show their chosen ingredient, each with the rank of its background. None of
        them when a slot cannot be told, or shows it without a full batch."""
        choice = plans[0].choice
        seen = self._stove.observe()
        rows = self._slots.rows(seen)
        if len(rows) != len(plans) or any(plan.choice.index >= len(rows) for plan in plans):
            return []
        full = []
        for plan in plans:
            row = rows[plan.choice.index]
            icon = self._picker.slot_icon(seen, row.center, plan.choice.candidates)
            if not icon.sure:
                return []
            if icon.name == choice.name:
                count = self._picker.slot_counts(seen, row.center)
                if count is None or count[0] != MAX_BATCH:
                    return []
                full.append((plan, row.rank))
        return full

    def refilled_slots(self, plans: Sequence[ChosenSlot], want: int, budget: RoundBudget) -> set[int]:
        """Charge the shared stock as a group, but keep each matching slot independently."""
        if not self._ledgers.can_refill(plans, want):
            return set()
        self._pages.check_stop()
        seen = self._stove.observe()
        rows = self._slots.rows(seen)
        # An automatic slot may have spent the same stock without a ledger entry.
        if len(rows) != len(plans):
            return set()
        kept: dict[int, int] = {}
        for plan in plans:
            choice = plan.choice
            if choice.index >= len(rows):
                return set()
            row = rows[choice.index]
            if plan.stack is None or row.rank != plan.stack.rank:
                continue
            icon = self._picker.slot_icon(seen, row.center, choice.candidates)
            count = self._picker.slot_counts(seen, row.center)
            if icon.sure and icon.name == choice.name and count is not None and count[0] >= want:
                kept[choice.index] = count[0]
        # The game can substitute a different ingredient in just one slot.
        if kept and len(kept) < len(plans) and not self._ledgers.share_rest(plans, kept, want, budget):
            return set()
        return set(kept)

    def fill_order(self, plans: Sequence[ChosenSlot], stock: Survey | None) -> Sequence[ChosenSlot]:
        """Release a shared ingredient before dividing it among the slots that still need it."""
        targets = {plan.choice.name for plan in plans}
        if len(targets) == 1:
            if stock is None:
                return plans
            usable = plans[0].choice.allowed.of(stock.stacks).levels()
            if len(stock.stacks) == 1 and not any(0 < units < MAX_BATCH * len(plans) for units in usable.values()):
                return plans
        seen = self._stove.observe()
        centers = self._slots.centers(seen)

        def holding(plan: ChosenSlot) -> int:
            index = plan.choice.index
            if index >= len(centers):
                return 0
            center = centers[index]
            icon = self._picker.slot_icon(seen, center, plan.choice.candidates)
            if not icon.sure or icon.name not in targets:
                return 0
            if len(targets) > 1:
                # A slot changing fish can conceal several stacks from the slot keeping it.
                return int(icon.name != plan.choice.name)
            return self._slots.units(seen, center) or 0

        return sorted(plans, key=holding, reverse=True)


def _owned(badge: Badge, stock: Stock) -> int | None:
    """Units of the stack under the badge, None when the survey does not tell which one that is: identical
    star and quality levels can span several stacks."""
    counts = [stack.count or 0 for stack in stock.allowed if stack.key == badge.stack]
    owned = counts[0] if len(counts) == 1 else badge.owned
    return owned if not stock.problem and owned in counts else None


def _all_starred(survey: Survey) -> bool:
    return all(stack.key.stars for stack in survey.stacks)
