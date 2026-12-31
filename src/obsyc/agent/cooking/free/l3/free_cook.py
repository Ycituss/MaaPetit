"""One cook in free cooking, followed from the click of 开始烹饪 (``Start``) to what it made.

* What the game asks gets a yes when the units in the tray allow it.
* A click that did nothing is made once more, as long as every unit is still in the tray. An empty tray means that it cooked.
* The pages are passed one at a time (``ReadPages``), each once it was read.
* Done needs positive evidence: 探索成功 with the dish's title, or the 第一次做出了<dish> line.
  A dish the game knows shows neither: its picture on 获得物品 tells it instead (the likely
  dishes first, every dish when that does not settle it), whether or not anybody knew that the game
  knows it, and the proficiency page before it is tapped through as the stove does. Back on a cooking
  screen without any of these, or with a picture of another dish, the cook is reported as unclear.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, assert_never

from obsyc.agent.cooking.free.l2.free import FreeCookingVision
from obsyc.agent.cooking.screen.l2.cooking_page import Page
from obsyc.agent.cooking.start.l2.start import ResultPage
from obsyc.agent.cooking.start.l3.pages import ReadPages
from obsyc.agent.cooking.start.l3.start import Asked, Picture, Start
from obsyc.agent.cooking.vision import CookStartButton
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.free.l3.free_units import FreeDish, Portion
from obsyc.agent.cooking.stock.units import StackKey


@dataclass(frozen=True)
class FreeCookResult:
    """``unlocked``: a result page named the dish. ``cooked``: none did, and 获得物品 showed the
    dish's picture: the game knew it already. ``skipped``: nothing was cooked and the tray is empty again; ``short`` when the
    ingredients in range cannot fill it. ``unclear``: one cook went through, but nothing showed
    which dish it made."""

    outcome: Literal["unlocked", "cooked", "skipped", "unclear"]
    reason: str = ""
    used: tuple[StackKey, ...] = ()
    made: str = ""  # the dish a result page named instead
    short: bool = False


# Who hears of the units of a cook that was started and then left without a result.
type Uncounted = Callable[[Sequence[StackKey]], None]


@dataclass(frozen=True)
class FreeTimings:
    settle: float = 0.35  # after a click into the tray
    poll: float = 0.2
    double_check: float = 0.14
    start_wait: float = 4.5  # for the cook to start after 开始烹饪
    retry_after: float = 1.8  # one more click when the screen did not react
    back_confirm: float = 0.6  # back on the cooking screen this long with no page over it
    reward_grace: float = 2.0  # back on the cooking screen, a last look for 获得物品
    result_timeout: float = 30.0
    page_gap: float = 1.0  # between two taps on the same page
    escape_gap: float = 0.6
    other_frames: int = 8  # frames naming another dish before that is believed (a title can still be typing)
    hq_confirm_retry: float = 0.5  # after a yes to what the game asks: it may still be fading out
    away_confirm: float = 0.6  # the button gone this long (and nothing asked) before the cook counts as started
    unknown_page: float = 4.0  # away this long with no page read, exploring: a failed one, or the game knew the dish
    reward_looks: int = 6  # frames of 获得物品 to read the dish's picture on before every dish is tried
    showcase_after: float = 1.2  # away this long, past the cutscene, before tapping through a page


class MadeDish:
    """Which dish the result pages of one cook say it made.

    ``named``: a page said the dish was made for the first time. ``pictured``: 获得物品 showed its
    picture, looked at when no page named it. ``other``: the dish a page named or
    pictured instead."""

    def __init__(self, vision: FreeCookingVision, timings: FreeTimings, dish: FreeDish):
        self._vision = vision
        self._name = dish.name
        self._likely = (dish.name, *(rival.name for rival in dish.rivals))
        self._picture_looks = timings.reward_looks  # left
        self._title_looks = timings.other_frames
        self._misnamed = 0  # pictures in a row with another dish in the title
        self.named = False
        self.pictured = False
        self.other = ""

    @property
    def confirmed(self) -> bool:
        return self.named or self.pictured

    def read(self, observation: Observation, page: ResultPage) -> bool:
        """Take in what ``page`` says. False while that can still change: look at it again before
        tapping it away."""
        if page.kind == "reward":
            if not self._read_picture(observation):
                return False
        elif page.names(self._name):
            self.named = True
        else:
            self._misnamed += 1
            if self._misnamed < self._title_looks:
                return False  # the title can still be animating
            self.other = page.dish
            return True
        self._misnamed = 0
        return True

    def _read_picture(self, observation: Observation) -> bool:
        if self.confirmed or self.other or self._picture_looks <= 0:
            return True
        self._picture_looks -= 1
        last = not self._picture_looks  # the likely ones did not settle it
        # A dish with no rival has no runner-up among the likely ones: try every dish.
        guess = self._vision.reward_dish(observation, None if last or len(self._likely) < 2 else self._likely)
        if guess.name is None or not guess.sure_on_reward:
            return last  # it can still be fading in
        if guess.name == self._name:
            self.pictured = True
        else:
            self.other = guess.name  # a rival made of the same set, or any dish once all are tried
        return True


class FreeCook:
    """One cook of ``portion``: ``click_start``, then ``follow`` it back to a cooking screen.

    ``page``: the one it is made on. ``can_fail``: a cook there may not make the dish, and the page that says so is none that reads:
    it is closed with a click beside it, and reported. ``known``: the game knows the dish, as far as we know, so no page is expected to
    name it."""

    def __init__(self, vision: FreeCookingVision, timings: FreeTimings, portion: Portion, *, page: Page, can_fail: bool, known: bool):
        self._vision = vision
        self._t = timings
        self.portion = portion
        self._page = page
        self._can_fail = can_fail
        self._known = known
        self._start = Start(vision, poll=timings.poll, pause=timings.hq_confirm_retry, fades=True)
        self._retried = False
        self._made = MadeDish(vision, timings, portion.dish)
        self._pages = ReadPages(vision, self._start, read=self._made.read, unread=self._unread, poll=timings.poll,
                                page_gap=timings.page_gap, escape_gap=timings.escape_gap, away_confirm=timings.away_confirm)
        self._back_since: float | None = None  # a cooking screen with no page over it since
        self._tapped_away = False  # a page none of the known ones was closed with a click

    @property
    def may_have_cooked(self) -> bool:
        """Left without a result now, the cook may have used its units all the same."""
        return self._start.may_have_cooked

    def click_start(self, observation: Observation, button: CookStartButton) -> bool:
        """Click 开始烹饪. False when ``observation`` was out of date: nothing went out, look again."""
        self._check_stop()
        return not self._start.click(observation, button).stale

    def follow(self) -> FreeCookResult:
        """Get the pages after the click out of the way until a cooking screen is back, and say
        which dish they showed. Raises ``DetectionFailed`` when the cook did not start, and ``MacroFailed``
        when no cooking screen comes back in time."""
        for picture in self._start.pictures(self._answer, until=self._start.at + self._t.result_timeout):
            button = self._pages.past(picture)
            if button is None:
                self._back_since = None
                continue
            result = self._cooking_screen(picture.now, picture.observation, button)
            if result is not None:
                return result
        raise MacroFailed(f"点了「开始烹饪」后等待结算超时（「{self.portion.dish.name}」），已停下，没有重做。")

    # ── the click ───────────────────────────────────────────────────────
    def _answer(self, asked: Asked) -> None:
        """What the game asks gets a yes when the units in the tray allow it."""
        vision = self._vision
        match asked.question.kind:
            case "high_quality":
                allowed = self.portion.hq_allowed
                yes, no = "出现高品质食材确认框，品质范围允许，已确认。", "高品质食材确认框没有放行（超出品质范围，或确认后没有开始烹饪）"
            case _:
                assert_never(asked.question.kind)
        if asked.stuck or not allowed:
            vision.dismiss_warning(asked.observation, asked.question)
            raise DetectionFailed(no)
        if not asked.times:
            vision.task.log(yes)
        self._check_stop()
        asked.confirm()

    def _await_start(self, now: float, observation: Observation, button: CookStartButton, units: int | None) -> None:
        """The menu is still up, with ``units`` in its tray (None on another page than the cook's): see why, click once more, or
        give up."""
        vision, t, start = self._vision, self._t, self._start
        refused = vision.rejection(observation)
        if refused is not None:
            raise self._not_started(f"游戏提示「{refused}」无法放入{self.portion.dish.tool}")
        waited = now - start.at
        if not self._retried and waited >= t.retry_after and units == len(self.portion.units) and button.enabled:
            self._check_stop()
            self._retried = not start.click(observation, button).stale  # out of date: look again before the one retry
            return
        if waited >= t.start_wait:
            raise self._not_started("点了「开始烹饪」后没有开始烹饪")
        vision.task.wait(t.poll)

    def _not_started(self, why: str) -> DetectionFailed:
        self._start.may_have_cooked = False  # the menu is still up, and nobody saw the units go
        return DetectionFailed(why)

    # ── a page that does not read ───────────────────────────────────────
    def _unread(self, picture: Picture, away: float) -> None:
        """开始烹饪 has been gone for ``away`` seconds, and nobody can read what shows."""
        t = self._t
        if self._can_fail:
            if away >= t.unknown_page and not self._tapped_away and not self._pages.tapped:
                self._close_unknown(picture.observation)
        # 探索成功 may only be fading in: a tap would close it unread. When nothing came, the game knew the dish.
        elif away >= (t.showcase_after if self._known else t.unknown_page):
            self._pages.tap_on(picture)

    def _close_unknown(self, observation: Observation) -> None:
        """No result page read and no cutscene: a failed explore, whose words change."""
        self._check_stop()
        self._vision.diagnostic(f"探索菜肴：没认出结算页（「{self.portion.dish.name}」）", observation,
                                {"units": self.portion.describe()})
        if not self._vision.tap_away(observation).stale:
            self._tapped_away = True

    # ── the cooking screen ──────────────────────────────────────────────
    def _cooking_screen(self, now: float, observation: Observation, button: CookStartButton) -> FreeCookResult | None:
        """开始烹饪 is there with nothing over it: the cook has not started, or it is over."""
        vision, t = self._vision, self._t
        mode = vision.mode(observation)
        if not self._start.began:
            units = len(vision.tray(observation)) if mode == self._page else None
            if units != 0:
                self._await_start(now, observation, button, units)
                return None
            self._start.began = True  # the units are gone: cooked, its pages closed by someone else
        if mode is not None:
            if self._back_since is None:
                self._back_since = now
            back = now - self._back_since
            # A page can still open over it, 获得物品 the longest after.
            if back >= t.back_confirm and (self._settled or back >= t.reward_grace):
                return self._result()
        vision.task.wait(t.poll)
        return None

    @property
    def _settled(self) -> bool:
        """What the result goes by is there: no later page is waited for."""
        return self._made.confirmed or self._tapped_away or "reward" in self._pages.tapped or bool(self._made.other)

    def _result(self) -> FreeCookResult:
        made, units = self._made, self.portion.units
        if made.confirmed:
            return FreeCookResult("unlocked" if made.named else "cooked", used=units)
        if self._tapped_away:
            return FreeCookResult("unclear", "结算页没认出来，可能是探索失败（点了一下空白处关掉），请核对这道菜的菜谱资料", units)
        reason = (f"结算显示做出了「{made.other}」" if made.other
                  else "回到了烹饪界面，但没认出获得物品里是哪道菜" if self._known
                  else "回到了烹饪界面，但没有看到学会这道菜的提示")
        return FreeCookResult("unclear", reason, units, made.other)

    def _check_stop(self) -> None:
        if self._vision.task.stopped:
            raise TaskStopped("任务已停止")
