"""Seeing a round at the stove through, from the click of 开始烹饪 (``Start``) until the cooking screen is back. What is the stove's
own on the way is seen here: the menu that stays up, 开始烹饪 gone dark, a full backpack, the picture of a 奇迹盛宴. What that means
for the round is decided in ``cook_policy``. The pages are passed as fast as they go (``HurriedPages``).
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from obsyc.agent.cooking.start.l3.pages import STAGE2_POLL, Deadline, HurriedPages
from obsyc.agent.cooking.start.l3.start import Asked, Start
from obsyc.agent.cooking.vision import CookStartButton
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.stove.l3.cook import check_stop
from obsyc.agent.cooking.stove.l3.cook_policy import Cook, no_stove, question_left_over
from obsyc.agent.cooking.stove.l3.cook_start import Ready

INSUFFICIENT_CONFIRM_FRAMES = 2
DISABLED_CONFIRM_FRAMES = 3
RESULT_REVEAL_TIMEOUT = 1.0
MIRACLE_FEAST_PAUSE = 1.5
# Seconds the next page gets once one was passed: before the first round, and in a round.
MENU_PAGE_TIME = 4.0
ROUND_PAGE_TIME = 10.0


class _FeastPicture:
    """Keeps one picture of a 奇迹盛宴 result page per round (stable ``_MiracleFeastScreenshot``)."""

    def __init__(self, cook: Cook):
        self._stove = cook.stove
        self._directory = cook.rules.screenshots
        self._mask_uid = cook.rules.mask_uid
        self._done = False
        self._reveal_until: float | None = None

    def holds(self, observation: Observation) -> bool:
        """True while waiting for the result banner or saving a 奇迹盛宴 picture: the showcase on
        ``observation`` is not to be tapped away."""
        stove = self._stove
        check_stop(stove)
        if self._directory is None or self._done:
            return False
        title = stove.result_title(observation)
        if title is None:
            now = stove.task.now()
            if self._reveal_until is None:
                self._reveal_until = now + RESULT_REVEAL_TIMEOUT
            if now < self._reveal_until:
                stove.task.wait(STAGE2_POLL)
                return True
        self._done = True
        check_stop(stove)
        if title != "miracle_feast":
            return False
        stove.task.wait(MIRACLE_FEAST_PAUSE)
        check_stop(stove)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = self._directory / f"{stamp}-{uuid4().hex[:8]}.png"
        try:
            stove.save_screenshot(observation, path, mask_uid=self._mask_uid)
        except TaskStopped:
            raise
        except Exception as error:  # noqa: BLE001 - a lost picture must not end the run
            stove.task.log(f"奇迹盛宴截图保存失败，继续烹饪（{type(error).__name__}）。")
        else:
            stove.task.log(f"已保存奇迹盛宴截图：{path.name}")
        return True


def _pages(cook: Cook, deadline: Deadline, *, blind_after: float | None = None) -> HurriedPages:
    """The way past the pages. Whoever wants to look at one before it is tapped away stands here."""
    return HurriedPages(cook.stove, deadline, cook.run, poll=cook.timings.poll, screenshots=cook.rules.screenshots is not None,
                        looks={"stage2": _FeastPicture(cook).holds}, blind_after=blind_after)


def wait_for_menu(cook: Cook) -> Observation:
    """Reach the cooking screen, clearing a cutscene or reward left over from a manual cook. Returns the picture of it.

    The pages are those of a round, but no click of ours came before them. So a modal is not confirmed,
    and nothing recognised may as well mean that the player is not at the stove: no Esc is pressed then."""
    stove = cook.stove
    deadline = Deadline(stove.task.now(), max(0.2, cook.timings.start_wait), MENU_PAGE_TIME)
    pages = _pages(cook, deadline)
    while True:
        check_stop(stove)
        observation = stove.observe()
        warning = stove.warning(observation)
        if warning is not None:
            raise question_left_over(warning.kind).cancelling(observation, warning)
        if stove.button(observation) is not None:
            return observation
        step = pages.step(observation, stove.task.now())
        if step is None:
            continue
        if deadline.passed(step.now):
            raise no_stove()
        stove.task.wait(step.rest)


class _DarkButton:
    """开始烹饪 gone dark on the menu after the click: the ingredients ran out, once it stays so."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._pictures = 0
        self._since: float | None = None

    def stays(self, button: CookStartButton, now: float, seconds: float) -> bool:
        """One more picture of it, ``seconds`` being how long it must last. 食材不足 says what it means:
        two pictures of that do."""
        self._pictures += 1
        if self._since is None:
            self._since = now
        if button.kind == "insufficient":
            return self._pictures >= INSUFFICIENT_CONFIRM_FRAMES
        return self._pictures >= DISABLED_CONFIRM_FRAMES and now - self._since >= seconds


class CookRound:
    """One round, from its click on. ``see_through`` returns once it counted; anything else leaves the round."""

    def __init__(self, cook: Cook, ready: Ready, start: Start):
        self._start = start
        self._stove = cook.stove
        self._t = cook.timings
        self._run = cook.run
        self._policy = cook.policy
        self._ready = ready
        self._deadline = Deadline(start.at, max(self._t.post_click, self._t.round_clear), ROUND_PAGE_TIME)
        self._pages = _pages(cook, self._deadline, blind_after=self._t.escape_idle)
        self._left_menu = False
        self._dark = _DarkButton()
        self._next_toast = start.at  # the toast is looked for from a click on

    def see_through(self) -> int:
        """Follow the round until the cooking screen is back. Returns the portions it made (``CookPolicy.cooked``)."""
        stove, start = self._stove, self._start
        for now, observation, asked in start.pictures(self._answer):
            if asked:
                self._dark.clear()
            button = stove.button(observation)
            returned = button is not None and self._left_menu
            self._check_backpack(observation, now, returned=returned)
            if returned:
                return self._back()
            rest = self._t.poll
            if button is None:
                self._left_menu = True
                step = self._pages.step(observation, now)
                if step is None:
                    continue
                now, rest = step
            elif not button.enabled:
                self._wait_out_dark(button, now)
            else:
                self._dark.clear()
                if now - start.at >= self._t.retry_after:
                    self._click_again(observation, now)
                    continue
            self._check_time(now)
            stove.task.wait(rest)
        raise self._policy.never_came_back()  # not reached: there is no end to the pictures, ``_check_time`` has it

    def _back(self) -> int:
        """The cooking screen is back after the cutscene."""
        made, rounds = self._policy.cooked(), self._run.rounds
        if rounds == 1 or rounds % 5 == 0:
            self._stove.task.log(f"已完成第 {rounds} 轮烹饪。")
        if self._t.settle > 0:
            self._stove.task.wait(self._t.settle)
        return made

    def _answer(self, asked: Asked) -> None:
        """What the game asks gets the answer that the policy has for it."""
        kind = asked.question.kind
        left = self._policy.question(kind, stuck=asked.stuck)
        if left is not None:
            raise left.cancelling(asked.observation, asked.question)
        if not asked.confirm():
            return
        said = self._policy.confirmed(kind)
        if said:
            self._stove.task.log(said)
        self._next_toast = self._start.at
        self._deadline.restart(self._start.at)

    def _check_backpack(self, observation: Observation, now: float, *, returned: bool) -> None:
        """A full backpack still plays the cutscene but grants nothing. Read the short toast before
        sending Skip, and once more when the menu is back."""
        if not returned and (now < self._next_toast or now - self._start.at > self._t.backpack_watch):
            return
        full = self._stove.backpack_full(observation)
        check_stop(self._stove)
        self._next_toast = now + self._t.backpack_poll
        if full:
            raise self._policy.backpack_full()

    def _click_again(self, observation: Observation, now: float) -> None:
        """The menu did not react to the click: click once more, or leave the round. The retry never
        changes ingredients or the batch: it passes the check of the first click again, with the
        same batch."""
        policy = self._policy
        left = policy.click_again(self._start.did_nothing())
        if left is not None:
            raise left
        shown = self._ready.view.look(observation)
        verdict = policy.may_start(shown)
        if not verdict.go:
            raise policy.refusal(shown, verdict).cancelling(observation, shown.warning)
        assert shown.button is not None
        batch = policy.batch_on(shown)
        left = policy.other_batch(batch)
        if left is not None:
            raise left
        if self._start.click(observation, shown.button, at=now).stale:
            raise policy.not_clicked()
        policy.clicked(batch)
        self._next_toast = now

    def _wait_out_dark(self, button: CookStartButton, now: float) -> None:
        if button.dimmed:
            # A modal scrim or the cutscene fade darkens the active button: never take it
            # for an empty larder; the modal check or the cutscene resolves it.
            self._dark.clear()
        elif self._dark.stays(button, now, self._t.disabled_confirm):
            self._start.may_have_cooked = not self._start.did_nothing()  # else it was this round that they went into
            raise self._policy.went_dark()

    def _check_time(self, now: float) -> None:
        if self._deadline.passed(now):
            raise self._policy.never_came_back()
        if not self._left_menu and now - self._start.at >= self._t.post_click:
            raise self._policy.never_began(self._start.did_nothing())
