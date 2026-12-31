"""Getting a round at the stove ready: from the cooking screen to a picture 开始烹饪 may be clicked on.

Two pictures in a row have to show every slot within the quality range. The batch is set on the first of
them; the second is the last one before the click and is held against everything the click needs
(``CookPolicy.may_start``). With a limited batch every clear picture is also looked at for the batch controls, so
that two in a row without any (nothing is clicked then) make a round of 1.
"""

from __future__ import annotations

from typing import NamedTuple

from obsyc.agent.cooking.vision import CookStartButton, Question
from obsyc.agent.layers.l2 import Observation

from obsyc.agent.cooking.slots.l3.chosen_slot import doubts
from obsyc.agent.cooking.stove.l3.cook import check_stop
from obsyc.agent.cooking.stove.l3.cook_policy import Cook
from obsyc.agent.cooking.stove.l3.cook_start import Ready, RoundView, Shown


class _Screen(NamedTuple):
    """What the cooking screen shows first: the button, or what the game asks over it."""

    observation: Observation
    warning: Question | None
    button: CookStartButton | None


class _Clear(NamedTuple):
    """A picture with 开始烹饪 enabled."""

    observation: Observation
    button: CookStartButton


class RoundPreparation:
    """One round's way to its click. ``ready`` returns the picture to click on, or leaves the round."""

    def __init__(self, cook: Cook, view: RoundView):
        self._stove = cook.stove
        self._t = cook.timings
        self._run = cook.run
        self._policy = cook.policy
        self._view = view
        self._phase = "初检"  # which look at the slots this is, for the log and the failure record
        # The batch: still to be set, the picture that ended on, whether that showed no bar (so nothing was
        # set), and whether it was set a second time for that.
        self._to_set = cook.policy.sets_batch
        self._set_on: Observation | None = None
        self._unset = False
        self._set_twice = False

    def ready(self) -> Ready:
        picture = self._menu()
        while True:
            self._clear_slots(picture)
            seen = self._last_look(self._next())
            if isinstance(seen, Ready):
                return seen
            picture = seen

    # ── the pictures ────────────────────────────────────────────────────
    def _menu(self) -> _Clear:
        """The cooking screen as the round finds it. A redraw can hide the button once, then leave it dim
        for one more picture."""
        screen = self._look()
        if screen.warning is None and screen.button is None:
            screen = self._look(after=self._t.double_check)
        if screen.button is not None and screen.button.dimmed:
            screen = self._look(after=self._t.double_check)
        check_stop(self._stove)
        observation, warning, button = screen
        end = self._policy.against_menu(Shown(self._view, observation, warning, button))
        if end is not None:
            raise end.cancelling(observation, warning)
        assert button is not None
        return _Clear(observation, button)

    def _look(self, *, after: float | None = None) -> _Screen:
        if after is not None:
            self._stove.task.wait(after)
            check_stop(self._stove)
        observation = self._stove.observe()
        warning = self._stove.warning(observation)
        return _Screen(observation, warning, self._stove.button(observation) if warning is None else None)

    def _next(self) -> _Clear:
        """The next picture, which has to show the button enabled and no modal."""
        if self._t.double_check > 0:
            self._stove.task.wait(self._t.double_check)
        check_stop(self._stove)
        observation, warning, button = self._look()
        if warning is not None:
            raise self._policy.question_unasked(warning.kind).cancelling(observation, warning)
        return _Clear(observation, self._enabled(button, "确认帧检测到"))

    def _enabled(self, button: CookStartButton | None, when: str) -> CookStartButton:
        if button is None or not button.enabled:
            raise self._policy.no_start(when, there=button is not None)
        return button

    # ── the first clear picture ─────────────────────────────────────────
    def _clear_slots(self, picture: _Clear) -> None:
        """Look until every slot is within the range on one picture, with the batch set. The slots are
        looked at again on the picture that setting the batch ended on: more of them may be drawn in."""
        policy, view = self._policy, self._view
        while True:
            check_stop(self._stove)
            slots = view.slots(picture.observation)
            if slots.reason:
                nth = policy.another_look("slot_quality") if slots.unsure else ""
                if not nth:
                    raise policy.slots_refused(slots, picture.observation, self._phase, expected_rows=view.rows)
                self._stove.task.log(f"食材槽位{self._phase}未确认（{slots.reason}），复核 {nth}。")
                picture = self._next()
                continue
            if self._to_set:
                picture, moved = self._set_batch(picture)
                if moved:
                    self._phase = "调量后"
                    continue
            elif policy.most is not None and picture.observation is not self._set_on:
                bare = self._stove.batch(*picture).state == "none"
                if not bare and self._set_again():
                    continue
                view.bar_seen(bare)
            self._phase = "开火前确认"
            return

    def _set_batch(self, picture: _Clear) -> tuple[_Clear, bool]:
        """Set the batch to the most the round may make, or as far as it goes when nothing limits it. Returns the
        picture that ended on, and whether anything was clicked for it."""
        stove, most = self._stove, self._policy.most
        self._to_set = False
        if most is not None:
            quantity = stove.set_quantity(*picture, most)
        else:
            quantity = stove.maximize(*picture, delay=self._t.quantity_delay)
        self._run.quantity_clicks += quantity.actions
        self._set_on = quantity.observation
        self._unset = quantity.state == "none"
        self._view.bar_seen(self._unset)
        check_stop(stove)
        if quantity.warning is not None:
            raise self._policy.question_unasked(quantity.warning.kind, "调整数量时").cancelling(quantity.observation, quantity.warning)
        button = self._enabled(quantity.button, "调整数量后")
        left = self._policy.batch_set(quantity.count)
        if left is not None:
            raise left
        return _Clear(quantity.observation, button), quantity.actions > 0

    def _set_again(self) -> bool:
        """The bar shows on a picture after the one the batch was to be set on, which showed none: set it
        after all (once), rather than stop on a batch never set (review of #955)."""
        if not self._unset or self._set_twice:
            return False
        self._set_twice = self._to_set = True
        return True

    # ── the last picture before the click ───────────────────────────────
    def _last_look(self, picture: _Clear) -> Ready | _Clear:
        """Check the picture after a clear one whole. One that leaves something unsure is followed by the
        next, which is checked whole again. Returns the picture to start over from when a slot did not read, or
        when the bar shows after all."""
        policy = self._policy
        while True:
            check_stop(self._stove)
            shown = self._view.look(picture.observation)
            verdict = policy.may_start(shown)
            if verdict.failed is None:
                assert shown.button is not None
                batch = policy.batch_on(shown)
                return Ready(picture.observation, shown.button, batch, self._view, bare=shown.bar == "none")
            if verdict.unsure and self._looks_again(shown, verdict.failed.fact):
                picture = self._next()
                if verdict.failed.fact == "slot_quality":
                    return picture
            elif shown.bar in ("read", "unread") and self._set_again():
                self._stove.task.log("调量时那一帧没看到数量条，这一帧看到了，重新调量。")
                return picture
            else:
                raise policy.refusal(shown, verdict).cancelling(shown.observation, shown.warning)

    def _looks_again(self, shown: Shown, fact: str) -> bool:
        """Whether the picture that left ``fact`` unsure gets another one; if so, says why."""
        nth = self._policy.another_look(fact)
        if not nth:
            return False
        if fact == "slot_quality":
            text = f"食材槽位{self._phase}未确认（{shown.slots.reason}），复核 {nth}。"
        elif fact == "chosen_slots":
            text = f"指定食材的槽位没认准（{doubts(shown.choices)}），再看一帧确认（{nth}）。"
        elif fact == "kept_back":
            text = f"没认准游戏在槽位里放了什么，再看一帧确认（{nth}）。"
        elif shown.bar == "none":
            text = f"画面上没有数量条，再看一帧确认（{nth}）。"
        else:
            text = f"数量条上的份数没读出来，复读 {nth}。"
        self._stove.task.log(text)
        return True
