"""Past the pages that come after 开始烹饪 (which ones, and in which order: ``start.l2.start``), until the cooking screen is back.
There are two ways, and whoever clicked says which is his:

* ``HurriedPages``, as fast as the game lets go of them: the stove, where nobody reads what is on them. Esc at the badge as often as
  it shows, and from then on rapid taps, whatever there is. A badge that was missed gets one Esc on a guess (#687).
* ``ReadPages``, one at a time: free cooking, which has to see which dish it made. Esc once two pictures show the badge, a page is
  tapped away only when it was read, and what nobody can read is left alone for a while.

Either has an opening for whoever wants to look at a page before it goes (``looks``, ``read``). How often and how long something is
tried is not the same in the two either, and nobody wrote down why: they come from two older tasks. So both are kept, each beside
its way.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import NamedTuple, Protocol

from obsyc.agent.cooking.vision import CookStartButton
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.shared.cutscene import CutsceneStep
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.start.l2.start import ResultPage, StartVision
from obsyc.agent.cooking.start.l3.start import Picture, Start

STAGE2_POLL = 0.05  # s between two looks at the showcase, when it is tapped rapidly
PAGES_OVERTIME = 12.0  # seconds the pages can put a deadline off in all

ESCAPES = 3  # Esc past the cutscene, at most
PAGE_TAPS = 3  # taps on one kind of page that reads, at most
BLIND_TAPS = 8  # taps on pages that do not, at most


# ── as fast as they go ──────────────────────────────────────────────────

class Deadline:
    """When to give up waiting for the menu. What happens on the way there puts it off, never brings it
    forward: our own click starts the whole wait over (``restart``), a page passed gives the next one its
    time (``page_passed``), and so does a page we keep up ourselves (``hold``). Only pages may repeat
    without end (one that does not close), so they get ``PAGES_OVERTIME`` at most."""

    def __init__(self, now: float, seconds: float, page_time: float):
        self._seconds = seconds
        self._page_time = page_time
        self._at = now + seconds
        self._last = self._at + PAGES_OVERTIME

    def passed(self, now: float) -> bool:
        return now >= self._at

    def restart(self, now: float) -> None:
        self._move(now + self._seconds)

    def hold(self, now: float) -> None:
        self._move(now + self._page_time)

    def page_passed(self, now: float) -> None:
        self._at = min(self._last, max(self._at, now + self._page_time))

    def _move(self, at: float) -> None:
        self._at = max(self._at, at)
        self._last = max(self._last, self._at + PAGES_OVERTIME)


class Presses(Protocol):
    """Where the inputs are counted."""

    esc_presses: int
    escape_fallbacks: int  # of these, the ones on a guess


class Passed(NamedTuple):
    """A picture dealt with: when that was, and how long to rest before the next one."""

    now: float
    rest: float


class HurriedPages:
    """``looks``: who looks at a page before it is tapped away, by the skipper's word for it: the showcase is "stage2", 获得物品
    "reward". While he says True it is held. ``screenshots``: one of them keeps the showcase, so Esc must not close that by the way.
    ``blind_after``: seconds without anything known until Esc is pressed on a guess; None: never."""

    def __init__(self, vision: StartVision, deadline: Deadline, presses: Presses, *, poll: float, screenshots: bool = False,
                 looks: Mapping[str, Callable[[Observation], bool]] | None = None, blind_after: float | None = None):
        self._vision = vision
        self._poll = poll
        self._presses = presses
        self._deadline = deadline
        self._skipper = vision.skipper(screenshots=screenshots)
        self._looks = looks or {}
        self._blind_after = blind_after
        self._next_input = 0.0  # a page gets a moment to react before the next Esc or tap
        self._recognised = False
        self._unseen_since: float | None = None

    def step(self, observation: Observation, now: float) -> Passed | None:
        """Do what the page on ``observation`` asks for. None: it is held, or the input did not go out;
        look again at once."""
        decision = self._vision.skip_step(self._skipper, observation, now)
        if decision.action != "esc":
            if decision.kind not in ("idle", "none", "done"):
                self._recognise()
            elif not self._recognised and self._unseen_since is None:
                self._unseen_since = now
            # Never once a page was recognised: then the cook is past its cutscene, and an Esc would only restart the taps.
            if self._blind_after is not None and self._unseen_since is not None and now - self._unseen_since >= self._blind_after:
                self._escape_blind()
            return self._passed(now, fast=decision.kind == "reward_fade")
        self._recognise()
        if now >= self._next_input:
            holds = self._looks.get(decision.kind)
            if holds is not None and holds(observation):
                self._deadline.hold(self._vision.task.now())
                return None
            if self._vision.skip(observation, decision).stale:
                return None  # nothing went out: decide again on a new picture
            now = self._vision.task.now()
            self._skipper.on_acted(decision, now)
            self._acted(decision, now)
        return self._passed(now, fast=self._skipper.phase == "stage2")

    def _escape_blind(self) -> None:
        """Esc past a cutscene whose skip badge was not recognised, then on as if it had been."""
        self._recognise()
        self._presses.escape_fallbacks += 1
        self._vision.task.log("烹饪过场中未识别到跳过按钮，已按一次 Esc 跳过，之后按正常流程处理结算。")
        now = self._vision.task.now()
        self._acted(self._vision.blind_skip(self._skipper, now), now)

    def _recognise(self) -> None:
        self._recognised, self._unseen_since = True, None

    def _acted(self, decision: CutsceneStep, now: float) -> None:
        self._presses.esc_presses += 1
        self._next_input = now + decision.cooldown
        if decision.kind != "stage2":  # the showcase is tapped whatever it shows: no sign of getting on
            self._deadline.page_passed(now)

    def _passed(self, now: float, *, fast: bool) -> Passed:
        return Passed(now, min(self._poll, STAGE2_POLL) if fast else self._poll)


# ── one at a time ───────────────────────────────────────────────────────

class ReadPages:
    """``read`` gets a page that reads, on every picture of it, until it says True: then the page is tapped where it goes on.
    ``unread`` gets a picture without 开始烹饪 and without such a page, and the seconds since the button was gone. It may
    ``tap_on``. ``tapped``: the pages that were read and tapped away, by kind.

    The seconds: ``poll`` between two looks, ``page_gap`` between two taps, ``escape_gap`` between two Esc. The cook counts as
    begun (``Start.began``) with the first page that reads or an Esc, or when the button was gone for ``away_confirm``."""

    def __init__(self, vision: StartVision, start: Start, *, read: Callable[[Observation, ResultPage], bool],
                 unread: Callable[[Picture, float], None], poll: float, page_gap: float, escape_gap: float, away_confirm: float):
        self.tapped: Counter[str] = Counter()
        self._vision = vision
        self._start = start
        self._read = read
        self._unread = unread
        self._poll = poll
        self._page_gap = page_gap
        self._escape_gap = escape_gap
        self._away_confirm = away_confirm
        self._away_since: float | None = None  # 开始烹饪 not seen since
        self._escapes = 0
        self._last_escape = float("-inf")
        self._blind_taps = 0
        self._last_tap = float("-inf")  # on any page

    def past(self, picture: Picture) -> CookStartButton | None:
        """Go past what ``picture`` shows over the cooking screen. Returns 开始烹饪 when that is there with nothing over it."""
        if picture.asked:
            self._away_since = None
        page = self._vision.result(picture.observation)
        if page is not None:
            self._start.began = True
            if not self._tap_away(picture, page):
                self._vision.task.wait(self._poll)
            return None
        button = self._vision.button(picture.observation)
        if button is not None:
            self._away_since = None
            return button
        self._wait_away(picture)
        return None

    def tap_on(self, picture: Picture) -> None:
        """Tap on a page that nobody can read (the proficiency, a level up): any tap moves it on. Not while the cutscene runs,
        nor while a page of the cooking screen shows."""
        vision, observation = self._vision, picture.observation
        if (self._blind_taps < BLIND_TAPS and picture.now - self._last_tap >= self._page_gap
                and not vision.skip_badge(observation) and vision.mode(observation) is None):
            self._check_stop()
            if not vision.tap_continue(observation).stale:
                self._blind_taps += 1
                self._last_tap = vision.task.now()

    def _tap_away(self, picture: Picture, page: ResultPage) -> bool:
        """Tap ``page`` where it goes on, once it was read; a tap refused as stale is decided again on the next picture.
        False when it is not time yet, or when a fresh picture does not show the page: another helper may have moved it on."""
        if (not self._read(picture.observation, page) or self.tapped[page.kind] >= PAGE_TAPS
                or picture.now - self._last_tap < self._page_gap):
            return False
        vision = self._vision
        fresh = vision.observe()
        again = vision.result(fresh)
        if vision.warning(fresh) is not None or again is None or (again.kind, again.text) != (page.kind, page.text):
            return False
        self._check_stop()
        if not vision.click(fresh, again.point, delay=0.3).stale:
            self.tapped[page.kind] += 1
            self._last_tap = vision.task.now()
        return True

    def _wait_away(self, picture: Picture) -> None:
        """开始烹饪 is gone and no page reads: the cutscene, or a page before 获得物品. The button alone can also be hidden for a
        frame by the scrim of a question about to open: the cook has not begun for certain then."""
        if self._away_since is None:
            self._away_since = picture.now
        away = picture.now - self._away_since
        if self._skip_cutscene(picture) or away >= self._away_confirm:
            self._start.began = True
        self._unread(picture, away)
        self._vision.task.wait(self._poll)

    def _skip_cutscene(self, picture: Picture) -> bool:
        """Esc past the cutscene while its skip badge shows."""
        vision = self._vision
        if (self._escapes >= ESCAPES or picture.now - self._last_escape < self._escape_gap or not vision.skip_badge(picture.observation)
                or not vision.skip_badge(vision.observe())):  # seen twice: Esc elsewhere could close a page
            return False
        self._check_stop()
        vision.escape()
        self._escapes += 1
        self._last_escape = vision.task.now()
        return True

    def _check_stop(self) -> None:
        if self._vision.task.stopped:
            raise TaskStopped("任务已停止")
