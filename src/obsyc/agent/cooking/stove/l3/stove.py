"""L3 macros for cooking at the stove: wait for the cooking screen, then cook rounds of the
selected dish until a limit, an empty larder, the quality cap or a full backpack ends it.

A port of the earlier ``run_auto_cook_loop`` (``action/cooking.py`` at d1327e0e, and #910 at
9d0be97e; since deleted) onto the L2 stove vision, with the same timings and checks. What a cook is asked for and what
came of it is in ``cook``, and every decision on it, where it differs from that loop on purpose too, in
``cook_policy``. This module has the order of a round; its steps are modules of their own:

* ``cook_slots``: fill the slots the plan chose ingredients for.
* ``cook_ready``: set the batch and wait for two clear pictures.
* ``cook_start``: what a picture before the click shows.
* ``cook_round``: see the round through, and before the first one find the cooking screen.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from functools import cached_property

from obsyc.agent.cooking.vision.batch import MAX_BATCH
from obsyc.agent.cooking.start.l3.start import Start
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.layers.l2 import Observation

from obsyc.agent.cooking.stove.l3.cook import (
    CookEnded,
    CookListener,
    CookOrder,
    CookRules,
    CookRun,
    RoundAgain,
    RoundLeft,
    StoveTimings,
    check_stop,
)
from obsyc.agent.cooking.stove.l3.cook_policy import Cook, CookPolicy, no_templates
from obsyc.agent.cooking.stove.l3.cook_ready import RoundPreparation
from obsyc.agent.cooking.stove.l3.cook_round import CookRound, wait_for_menu
from obsyc.agent.cooking.stove.l3.cook_slots import ChosenSlots
from obsyc.agent.cooking.stove.l3.cook_start import Ready, RoundView, SlotIcons
from obsyc.agent.cooking.slots.l3.chosen_slot import ChosenSlot, SlotShown
from obsyc.agent.cooking.slots.l3.slots import SlotMacros
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock.units import Used


class StoveMacros:
    """L3 for the cooking screen: the run, its rounds, the check before each click of 开始烹饪
    and the count. Holds only the stove's L2 vision and, to choose ingredients, the slot macros
    (``SlotMacros``), which never click 开始烹饪."""

    def __init__(self, stove: CookingStoveVision, timings: StoveTimings = StoveTimings(), *,
                 slots: SlotMacros | Callable[[], SlotMacros | None] | None = None):
        self._stove, self.task = stove, stove.task
        self._slots = slots
        self.t = timings

    @property
    def slots(self) -> SlotMacros | None:
        """The slot macros for chosen ingredients. Given as a function, they are built the first
        time a round has chosen ingredients or what it used is noted."""
        if self._slots is not None and not isinstance(self._slots, SlotMacros):
            self._slots = self._slots()
        return self._slots

    @property
    def ready(self) -> bool:
        return self._stove.ready

    def shown_slots(self, names: Sequence[Sequence[str]] | None = None) -> list[SlotShown]:
        """Each slot's ingredient on the cooking screen now (``SlotMacros.shown``); empty without
        the ingredient pictures."""
        slots = self.slots
        return [] if slots is None else slots.shown(self._stove.observe(), names)

    # ── questions ───────────────────────────────────────────────────────
    def selected_dish(self, names: Collection[str]) -> str | None:
        """Which of ``names`` is selected at the stove; None when that does not read."""
        return self._stove.selected_dish(self._stove.observe(), names)

    # ── macros ──────────────────────────────────────────────────────────
    def cook(self, order: CookOrder, rules: CookRules, *, listener: CookListener, stock: Ledger) -> CookRun:
        """Cook the selected dish. A slot whose list was read before is filled by what ``stock`` knows of it, and what the rounds take
        is told there."""
        run = CookRun()
        cook = Cook(self._stove, self.t, order, rules, listener, run, CookPolicy(order, rules, run))
        return _Rounds(self, cook, stock).cook()

    def _round(self, cook: Cook, ready: Ready, start: Start) -> int:
        """See the round through after ``start`` was clicked on ``ready``. Returns the portions it made."""
        return CookRound(cook, ready, start).see_through()


class _Rounds:
    """The rounds of one cook, step by step."""

    def __init__(self, macros: StoveMacros, cook: Cook, stock: Ledger):
        self._macros = macros
        self._cook = cook
        self._stove = cook.stove
        self._listener = cook.listener
        self._run = cook.run
        self._policy = cook.policy
        self._stock = stock
        self._icons = SlotIcons(cook.order, lambda: macros.slots)
        self._use = _UseNotes(cook, self._icons, stock)

    @cached_property
    def _chosen(self) -> ChosenSlots | None:
        """Not before the first round: it needs the slot macros (``StoveMacros.slots``)."""
        if not self._cook.order.choices:
            return None
        return ChosenSlots(self._cook, self._macros.slots, self._stock)

    def cook(self) -> CookRun:
        run = self._run
        try:
            if not self._stove.ready:
                raise no_templates()
            if self._cook.order.wait_for_menu:
                menu = wait_for_menu(self._cook)
                if self._listener.uncounted is not None and self._cook.order.slot_names is None:
                    self._icons.read(menu)  # takes long: not between a look and its click, nor once a stop came
            while True:
                try:
                    self._next_round()
                except RoundAgain as again:
                    self._leave(again)
        except CookEnded as end:
            run.stop_reason, run.note, run.spent = end.reason, end.note, end.spent
            self._leave(end)
        return run

    def _leave(self, left: RoundLeft) -> None:
        """Do what is left to do about a round that did not cook."""
        stove = self._stove
        if left.record is not None:
            stove.diagnostic(*left.record)
        if left.says:
            stove.task.log(left.says)
        if left.modal is not None:
            self._run.hq_cancels += 1
            stove.dismiss_warning(*left.modal)

    def _next_round(self) -> None:
        policy = self._policy
        check_stop(self._stove)
        end = policy.another()
        if end is not None:
            raise end
        ready = self._prepare()
        for remark in policy.remarks(ready.batch, bare=ready.bare):
            self._stove.task.log(remark)
        start = Start(self._stove, poll=self._cook.timings.poll, pause=self._cook.timings.hq_confirm_retry)
        made: int | None = None
        try:
            made = self._cook_round(ready, start)
        finally:  # whatever ended it
            if made is None and start.may_have_cooked and self._listener.uncounted is not None:
                self._listener.uncounted(self._use.at_most(ready))
        self._take_off(ready, made)

    def _cook_round(self, ready: Ready, start: Start) -> int:
        """Click 开始烹饪 and see the round through. Returns the portions it made."""
        if start.click(ready.observation, ready.button).stale:
            raise self._policy.not_clicked()
        self._policy.clicked(ready.batch)
        self._listener.tell("正在烹饪第 {n} 轮", n=self._run.rounds + 1)
        return self._macros._round(self._cook, ready, start)

    def _prepare(self) -> Ready:
        """The chosen slots filled, the batch set and everything checked: the picture to click on."""
        chosen = self._chosen
        if chosen is None:
            self._policy.portions()
        else:
            chosen.fill()
        self._listener.tell("正在核对食材和份数")
        view = RoundView(self._stove, self._cook.order, self._icons, None if chosen is None else chosen.seen)
        return RoundPreparation(self._cook, view).ready()

    def _take_off(self, ready: Ready, made: int) -> None:
        """Take what the round used off everything that keeps count of the stock, and tell of the round."""
        run, chosen = self._run, self._chosen
        if chosen is not None:
            chosen.consume(made)
        self._use.note(ready, chosen.plans if chosen is not None else ())
        if self._listener.progress is not None:
            self._listener.progress(run)


class _UseNotes:
    """What the rounds took from the stock, for ``CookRun.used`` and the ledger: one unit a dish from
    each slot, of the ingredient the slot showed on the picture the round was started from. A slot or a
    batch that does not read is left out, and said once. A chosen slot counts by the stack that filled it, not by the colour
    behind it: with one misread the stack would seem to hold more than it does, and a slot the game topped up with something
    else would be cooked as it is."""

    def __init__(self, cook: Cook, icons: SlotIcons, stock: Ledger):
        self._stove = cook.stove
        self._run = cook.run
        self._icons = icons
        self._stock = stock
        self._batch_unread = False  # said
        self._slots_unread: set[int] = set()  # said, by slot

    def at_most(self, ready: Ready) -> list[Used]:
        """What the round started from ``ready`` may have used when nobody saw its end."""
        return [Used(slot.name, slot.rank, None, ready.batch or MAX_BATCH)
                for slot in self._icons.read(ready.observation) or () if slot.name is not None]

    def note(self, ready: Ready, plans: Sequence[ChosenSlot]) -> None:
        if self._icons.missing:
            return
        dishes = self._dishes(ready)
        if not dishes:
            if not self._batch_unread:
                self._batch_unread = True
                self._stove.task.log("这一轮的份数没读出来，用掉的食材没有记进库存记录。")
            return
        chosen = {plan.choice.index: plan for plan in plans}
        shown = self._icons.read(ready.observation) or []
        for slot in shown:
            if slot.name is not None:
                self._run.used.append(self._take(slot.name, slot.rank, dishes, chosen.get(slot.index)))
            elif slot.index not in self._slots_unread:
                self._slots_unread.add(slot.index)
                self._keep_unread(slot, shown, ready.observation)

    def _dishes(self, ready: Ready) -> int | None:
        """The batch read before the click, or read off that picture now when it was not limited."""
        if ready.batch is not None:
            return ready.batch
        batch = self._stove.batch(ready.observation, ready.button)
        return batch.count if batch.state in ("read", "none") else None

    def _take(self, name: str, rank: int | None, dishes: int, plan: ChosenSlot | None) -> Used:
        """``plan``: the slot's own, when an ingredient was chosen for it."""
        stars = drawn_from = None
        if plan is not None and plan.stack is not None and plan.choice.name == name:
            rank, stars, drawn_from = plan.stack.rank, plan.stack.stars, plan.drawn_from
        used = Used(name, rank, stars, dishes)
        self._stock.used(used, drawn_from)
        return used

    def _keep_unread(self, slot: SlotShown, shown: Sequence[SlotShown], observation: Observation) -> None:
        # The cook goes on, so this picture is the only trace of what did not read.
        self._stove.diagnostic("槽位里的食材认不准", observation, {
            "phase": "记录用掉的食材", "rounds": self._run.rounds, "slot": slot.index + 1,
            "slots": [other.record() for other in shown],
        })
        self._stove.task.log(f"第 {slot.index + 1} 格的食材认不准，这一格用掉的没有记进库存记录（已尝试保存这一轮开火前的画面）。")
