"""One press of 开始烹饪, from the click until the cooking screen is back: the same pictures, shown to the stove and to free cooking.

What goes out at the two places, and when, stands side by side. They do not do everything alike, and for most of it nobody wrote
down why. So each keeps its way, it is said here what that is, and whoever changes one of them sees the other beside it.

Only L1 and the detectors are made up (``Game``); all of the kitchen above them is the real one.
"""

from itertools import groupby
from types import SimpleNamespace

import numpy as np
import pytest

from obsyc.agent.cooking.free.l2.free import FreeCookingVision
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.free.l3.free_units import FreeSlot
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
from obsyc.agent.cooking.slots.l2.picker import ListCell, SlotIcon
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotShown
from obsyc.agent.cooking.slots.l3.slots import SlotMacros
from obsyc.agent.cooking.start.l3.start import Start
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.cooking.stove.l3.cook import CookListener, CookOrder, CookRules
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.vision import CookStartButton, HighQualityWarningHit
from obsyc.agent.cooking.vision.dish_pictures import DishGuess
from obsyc.agent.layers.l1 import STALE, Command, Observation, Sent, TextHit
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped
from tests._stove_list import KitchenList, distinct
from tests.cooking_stock_parts import free_dish, on_record

START, CONFIRM, CANCEL, REWARD, SUCCESS = (1154, 668), (753, 588), (531, 588), (640, 659), (970, 420)
BUTTON = {"menu": (True, "start"), "dim": (False, "start"), "short": (False, "insufficient")}
STACK, SLOT = (136, 196), (1204, 322)  # the one stack of the list, and where its unit lies in the tray
DISH = "菌菇鲜鱼羹"
PURPLE, WHITE = StackKey(2, 1, "香菇"), StackKey(0, 1, "香菇")  # the game may ask before it uses the purple one


class Game:
    """L1 and the detectors over a game that shows ``script`` after 开始烹饪: what, and until when. That is so many seconds, or an
    input that ends it: "start", "confirm", "esc" or "tap". Then the cooking screen is there again, with ``then`` for its button.

    "nothing" is a page on which nothing is known: the cook at work, the showcase, the proficiency. "outline" is what is left of the
    question while it fades. ``sent`` has what went out since the click, and when; the clock moves only when somebody waits."""

    ready = auto_cook_ready = True
    can_move = False
    page = "recipes"
    unit = PURPLE  # of the one stack

    def __init__(self, *script, then="menu", disturbed=None, stop=None):
        self.script, self.then = list(script), then
        self.disturbed = disturbed  # when the player does something himself, in seconds since the click
        self.stop, self.uses = stop, 0  # he stops the task while L1 is used for this time
        self.used_up = self.counted = False  # the cook went through, so its ingredients are gone, and somebody took them off
        self.clock = self.clicked = self.since = 0.0
        self.starts, self.inputs = 0, 0
        self.tray: list[StackKey] = []
        self.sent: list[tuple[float, str]] = []
        self.logs: list[str] = []
        self.pictures: dict[int, tuple[np.ndarray, str, list[StackKey]]] = {}

    # ── the game ────────────────────────────────────────────────────────
    @property
    def after(self):
        return round(self.clock - self.clicked, 2)

    @property
    def what(self):
        if not self.starts:
            return "menu"
        while self.script and not isinstance(until := self.script[0][1], str) and self.after >= round(self.since + until, 2):
            self.since = round(self.since + until, 2)
            self.script.pop(0)
        return self.script[0][0] if self.script else self.then

    def input(self, name):
        shown, now = self.what, self.after
        if name == "start" and not self.starts:
            self.clicked = self.clock
        elif self.script and (name == self.script[0][1] or name == "cancel" and shown in ("question", "outline")):
            self.script = [] if name == "cancel" else self.script[1:]
            self.since = now
        self.starts += name == "start"
        if self.starts:
            self.sent.append((round(self.clock - self.clicked, 1), name))
        if self.starts and self.what not in ("menu", "dim", "question"):
            self.used_up, self.tray = True, []

    # ── L1 ──────────────────────────────────────────────────────────────
    @property
    def stopped(self):
        return self.stop is not None and self.uses >= self.stop

    def _use(self):
        """L1 is used once more. From the stop on it does nothing any more."""
        if self.stopped:
            raise TaskStopped("任务已停止")
        self.uses += bool(self.starts)  # a stop before the click is another matter

    def now(self):
        return self.clock

    def wait(self, seconds):
        self._use()
        self.clock += seconds

    def log(self, text):
        self.logs.append(text)

    def diagnostic(self, category, reason, observation, details):
        self.logs.append(reason)

    def observe(self):
        self._use()
        frame = np.zeros((720, 1280, 3), np.uint8)
        x, y = SLOT
        if self.what in ("menu", "dim") and self.tray:  # the "−" of the unit in the tray
            frame[y - 36:y - 13, x + 11:x + 38], frame[y - 27:y - 22, x + 17:x + 32] = (71, 130, 250), (225, 254, 255)
        self.pictures[id(frame)] = frame, self.what, list(self.tray)
        return Observation(frame, validity=self.validity())

    def validity(self):
        return self.inputs, bool(self.starts) and self.disturbed is not None and self.after >= self.disturbed

    def is_current(self, observation):
        return observation.validity == self.validity()

    def _send(self, name, delay, basis=None):
        self._use()
        if basis is not None and not self.is_current(basis):
            return STALE
        self.input(name)
        self.inputs += 1
        self.clock += delay
        return Command(Sent.SENT)

    def click(self, x, y, *, post_delay=0.45, basis):
        if (x, y) == STACK:
            self.tray.append(self.unit)
        menu = self.what in ("menu", "dim")
        if menu and (x, y) not in (STACK, START):
            self.tray = []  # its "−"
        named = {START: "start", CONFIRM: "confirm", CANCEL: "cancel", REWARD: "tap", SUCCESS: "tap"}
        return self._send(named.get((x, y), "list" if menu else "tap away"), post_delay, basis)

    def click_panel(self, x, y, *, post_delay=0.45, basis):
        return self._send("tap", post_delay, basis)

    def press(self, key, *, post_delay=0.08):
        return self._send("esc", post_delay)

    def read(self, image, roi, **how):
        shown = self.pictures[id(image)][1]
        words = {(365, 115): "背包已满" if shown == "toast" else "", (28, 26): shown if shown == "探索成功" else "", (129, 156): DISH}
        if shown in BUTTON:  # the tool, and which page this is
            words |= {(776, 650): "煮锅", (65, 654): "退出自由烹饪" if self.page == "free" else "", (128, 14): "探索菜肴" if self.page == "explore" else ""}
        return [TextHit(text, 0.99)] if (text := words.get(roi[:2], "")) else []

    # ── the detectors ───────────────────────────────────────────────────
    def detect_cook_button(self, frame):
        enabled, kind = BUTTON.get(self.pictures[id(frame)][1], (None, ""))
        return None if enabled is None else CookStartButton(START, (1052, 647, 204, 42), 0.9, 0.9 * enabled, enabled, kind, 0.9 * (kind == "start"))

    def detect_question(self, frame, *, allow_structural_fallback=False):
        shown = self.pictures[id(frame)][1]
        return HighQualityWarningHit(CANCEL, CONFIRM, 0.9, 0.9, True) if shown == "question" or shown == "outline" and allow_structural_fallback else None

    def detect_skip(self, frame):
        return SimpleNamespace(primary_score=0.9, secondary_score=0.9) if self.pictures[id(frame)][1] in ("badge", "toast") else None

    def detect_reward(self, frame):
        return SimpleNamespace(primary_score=0.9, secondary_score=0.9, click_point=REWARD) if self.pictures[id(frame)][1] == "获得物品" else None

    def detect_explore_button(self, frame):
        return None

    def detect_quantity_plus_button(self, frame, button):  # a dish without a batch bar
        return None

    detect_reward_title = detect_result_title = detect_explore_button

    def inspect_slots(self, frame, *, max_quality):
        units = self.pictures[id(frame)][2]
        return SimpleNamespace(slots=[SimpleNamespace(center=SLOT, rarity="normal" if unit is WHITE else "purple")
                                      for unit in units or range(max_quality != "gold" or not STACK)], allowed=True, blocked_reason="")


class Icons(SlotMacros):
    """The ingredient that the slot at the stove shows, for what a round may have used."""

    def __init__(self):
        pass

    def shown(self, observation, names=None):
        return [SlotShown(0, SlotIcon(PURPLE.name, 0.95, 0.5), PURPLE.rank)]


def at_the_stove(game, heard, allowed):
    stove = StoveMacros(CookingStoveVision(game, CookingPages(game), game), slots=Icons())  # type: ignore[arg-type]
    run = stove.cook(CookOrder(max_rounds=1, max_rank=2 if allowed else 1, keep={}, wait_for_menu=False), CookRules(auto_max=False), stock=Ledger(),
                     listener=CookListener(uncounted=heard.append, progress=lambda run: setattr(game, "counted", True)))
    return run.stop_reason


def in_free_cooking(game, heard, allowed, make="cook"):
    game.page = "explore" if make == "explore" else "free"
    inventory = SimpleNamespace(cooking_pages=CookingPages(game), stack_list=KitchenList(game, lambda: distinct(4), inputs=lambda: len(game.sent)))  # type: ignore[arg-type]
    picker = SimpleNamespace(show_tab=lambda tab: True, badges=lambda observation: [], slot_icon=lambda *asked: SlotIcon(PURPLE.name, 0.95, 0.5),
                             cells=lambda *asked, **how: [ListCell(game.unit.name, game.unit.rank, STACK, game.unit.stars, 9)])
    dishes = SimpleNamespace(on_reward=lambda *asked: DishGuess(DISH, 0.98, 0.4))
    free = FreeCookMacros(FreeCookingVision(game, inventory, picker, dishes, game))  # type: ignore[arg-type]
    dish = free_dish(DISH, "pot", (FreeSlot("蘑菇", (game.unit.name,), (game.unit.rank,)),))
    return getattr(free, make)(dish, stock=on_record({game.unit: 9}), uncounted=heard.append).outcome


def play(place, *script, allowed=True, **game):
    """The game as it stands when the cook has ended, and what that ended with. ", told": its ingredients may be gone, and nobody saw it
    counted."""
    screen, heard = Game(*script, **game), []
    screen.unit = PURPLE if allowed else WHITE  # only what the range has goes into the tray
    try:
        ended = (at_the_stove if place == "stove" else in_free_cooking)(screen, heard, allowed, *(() if place == "stove" else (place,)))
    except (TaskStopped, MacroFailed) as error:
        ended = "stopped" if isinstance(error, TaskStopped) else "gave up"
    return screen, ended + (", told" if heard else "")


def sent(screen):
    """What went out after the click, each with its time in seconds since, and how often in a row."""
    after = [(at, name) for at, name in screen.sent[1:] if name != "list"]
    runs = [list(run) for _, run in groupby(after, key=lambda one: one[1])]
    often = ["on and on" if len(run) > 8 else f"x{len(run)}" if len(run) > 1 else "" for run in runs]
    return ", ".join(f"{run[0][0]} {run[0][1]} {times}".strip() for run, times in zip(runs, often))


# ── the click ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("became, current, nothing", [
    (Command(Sent.SENT), True, True), (Command(Sent.UNCERTAIN), True, False), (Command(Sent.SENT, focus_lost=True), True, False),
    (Command(Sent.SENT), False, False),
], ids=["nothing else was recorded", "nobody knows whether it went out", "focus was lost meanwhile", "something else went out since"])
def test_that_a_click_did_nothing_is_only_said_when_nothing_else_can_have_been(became, current, nothing):
    game = Game()
    start = Start(SimpleNamespace(task=game, observe=game.observe, start=lambda *aimed: became, current=lambda watch: current,  # type: ignore[arg-type]
                                  warning=lambda *asked, **how: None), poll=0, pause=0)
    start.click(None, None)  # type: ignore[arg-type]
    assert start.may_have_cooked and not start.did_nothing()  # nobody has looked since
    next(start.pictures(lambda asked: None))
    assert (start.did_nothing(), start.may_have_cooked) == (nothing, not nothing)


def test_a_click_that_was_refused_used_nothing():
    start = Start(SimpleNamespace(task=Game(), start=lambda *aimed: STALE), poll=0, pause=0)  # type: ignore[arg-type]
    assert (start.click(None, None).stale, start.may_have_cooked) == (True, False)  # type: ignore[arg-type]


# ── both places ─────────────────────────────────────────────────────────

COOKS, ENDS = ("nothing", 1.7), [("badge", "esc"), ("获得物品", "tap")]  # as recorded: the badge shows 1.7 s after the click

PLAYED = {  # what shows, and what else is so; what goes out at the stove, and in free cooking for a dish that the game knows
    # The stove hurries: nobody reads what is on the pages. Free cooking looks at each of them, for the dish it made.
    "an ordinary cook": ([COOKS, ("badge", "esc"), ("nothing", 3.0), ("获得物品", "tap")], {},
                         "1.8 esc, 2.1 tap on and on: max_rounds_reached", "1.6 tap, 2.1 esc, 2.9 tap x3: cooked"),
    # The question, whatever it is about: a yes, or a no at once; two of them at most, half a second apart.
    "it asks, and may": ([("question", "confirm"), COOKS, *ENDS], {},
                         "0.2 confirm, 1.9 esc, 2.2 tap: max_rounds_reached", "0.2 confirm, 1.8 tap, 2.3 esc, 3.1 tap: cooked"),
    "it asks, and may not": ([("question", "confirm"), COOKS, *ENDS], {"allowed": False}, "0.2 cancel: hq_warning_modal", "0.2 cancel: skipped"),
    "it goes on asking": ([("question", 99)], {}, "0.2 confirm x2, 1.7 cancel: hq_confirm_no_response", "0.2 confirm x2, 1.9 cancel: skipped"),
    # What is left of a confirmed one gets another yes at the stove. Free cooking waits until it is gone (review of #955).
    "the question fades": ([("question", "confirm"), ("outline", 1.2), COOKS, *ENDS], {},
                           "0.2 confirm x2, 3.1 esc, 3.4 tap: max_rounds_reached", "0.2 confirm, 2.6 tap, 3.1 esc, 3.9 tap: cooked"),
    # Once the cook runs, free cooking takes nothing for a question any more. The stove does.
    "like a question, later": ([("nothing", 1.0), ("outline", 1.0), ("获得物品", "tap")], {},
                               "1.1 confirm x2, 2.1 tap: max_rounds_reached", "2.2 tap: cooked"),
    # A click that did nothing is made once more after 1.8 s. Then the stove waits as long again, free cooking 4.5 s.
    "the first click is lost": ([("menu", "start"), COOKS, *ENDS], {},
                                "2.0 start, 3.8 esc, 4.0 tap: max_rounds_reached", "2.0 start, 3.4 tap, 3.9 esc, 4.7 tap: cooked"),
    "both clicks are lost": ([("menu", 99)], {}, "2.0 start: cook_start_no_response", "2.0 start: skipped"),
    # That it did nothing the stove tells by nothing else having gone out since, free cooking by the units still in the tray.
    "the player clicks too": ([("menu", 99)], {"disturbed": 1.0}, "nothing: cook_start_unknown, told", "2.0 start: skipped"),
    "the button stays dim": ([("dim", 99)], {}, "nothing: cook_start_no_response", "nothing: skipped"),
    "dim, and the player clicks": ([("dim", 99)], {"disturbed": 1.0}, "nothing: cook_start_unknown, told", "nothing: skipped"),
    # The stove presses Esc at the badge as often as it shows, free cooking when two pictures show it, and three times at most.
    "Esc does not end the scene": ([COOKS, ("badge", 99)], {}, "1.8 esc on and on: round_timeout, told", "1.6 tap, 2.1 esc x3: gave up, told"),
    # A badge that was missed: one Esc on a guess at the stove (#687), never one in free cooking.
    "the badge is missed": ([("nothing", 9.0)], {}, "4.2 esc, 4.4 tap on and on: max_rounds_reached", "1.6 tap x6: unclear"),
    "no tap closes 获得物品": ([COOKS, ("badge", "esc"), ("获得物品", 99)], {},
                           "1.8 esc, 2.1 tap on and on: round_timeout, told", "1.6 tap, 2.1 esc, 2.9 tap x3: gave up, told"),
    # Only the stove reads that the backpack is full, and that the ingredients ran out.
    "the backpack is full": ([("nothing", 0.5), ("toast", 1.0), ("badge", "esc")], {}, "0.6 esc: backpack_full, told", "0.6 esc x2: unclear"),
    "食材不足": ([("short", 99)], {}, "nothing: ingredients_exhausted", "nothing: unclear"),
    "食材不足, and he clicks": ([("short", 99)], {"disturbed": 0.2}, "nothing: ingredients_exhausted, told", "nothing: unclear"),
    # The first picture of the cooking screen ends a round at the stove. Free cooking gives 获得物品 two seconds more.
    "back without a page": ([("nothing", 0.3)], {}, "nothing: max_rounds_reached", "nothing: unclear"),
}


def came(place, script, asked):
    screen, ended = play(place, *script, **asked)
    return f"{sent(screen) or 'nothing'}: {ended}"


@pytest.mark.parametrize("script, asked, stove, free", PLAYED.values(), ids=PLAYED)
def test_what_goes_out_at_both_places_and_when(script, asked, stove, free):
    assert (came("stove", script, asked), came("cook", script, asked)) == (stove, free)


@pytest.mark.parametrize("script, stove, free", [
    ([("nothing", 99)], 22, 30), ([COOKS, ("badge", "esc"), ("获得物品", 99)], 34, 30), ([COOKS, ("badge", 99)], 34, 30),
    ([("dim", 2.0), ("question", "confirm"), ("nothing", 99)], 24, 30),
], ids=["nothing that is known", "获得物品", "the badge", "it asks first"])
def test_how_long_the_cooking_screen_is_waited_for(script, stove, free):
    """At the stove a page that is passed puts it off, by 12 s at most, and a yes starts it over. In free cooking nothing does."""
    assert [round(play(place, *script)[0].after) for place in ("stove", "cook")] == [stove, free]


@pytest.mark.parametrize("script, in_free, on_its_page", [
    ([COOKS, ("badge", "esc"), ("探索成功", "tap"), ("获得物品", "tap")], "1.8 esc, 2.2 tap x2: unlocked", "1.8 esc, 2.2 tap x2: unlocked"),
    ([COOKS, ("badge", "esc"), ("nothing", 9.0)], "1.8 esc, 4.2 tap x5: unclear", "1.8 esc, 4.2 tap away: unclear"),
], ids=["the page that names the dish", "a page that nobody can read"])
def test_what_goes_out_for_a_dish_that_is_explored(script, in_free, on_its_page):
    """A page that does not read may be the one that names the dish, still fading in: it is left alone for four seconds. On the page
    探索菜肴 it is then the one of an explore that failed, whose words change."""
    assert (came("unlock", script, {}), came("explore", script, {})) == (in_free, on_its_page)


@pytest.mark.parametrize("place", ["stove", "cook", "unlock", "explore"])
def test_a_stop_at_any_moment_ends_it_at_once_and_what_may_be_gone_is_told(place):
    script = [("menu", "start"), ("question", "confirm"), ("nothing", 0.4), ("badge", "esc"), ("nothing", 1.5), ("获得物品", "tap")]
    whole, end = play(place, *script)
    halfway = 0
    for stop in range(1, whole.uses + 1):
        screen, ended = play(place, *script, stop=stop)
        assert screen.sent == whole.sent[:len(screen.sent)], stop  # nothing goes out after it
        if ended != end:  # else it came too late
            assert ended == ("stopped, told" if screen.used_up and not screen.counted else ended) and ended.startswith("stopped"), stop
            halfway += screen.used_up
    assert halfway > 10
