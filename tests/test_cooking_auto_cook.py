"""自动做菜（重构版）: the upstream fixes, plans and task wiring."""

import contextlib
import dataclasses
import json
import math
import re
import unittest
from itertools import groupby, product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent.cooking.catalog import IngredientKind
from obsyc.agent.cooking.vision.ingredient_grid import COLUMN_X, ROW_PITCH, SLOT_LIST
from obsyc.agent.cooking.vision.slots import SLOT_SWATCH_NORMAL_BGR, SLOT_SWATCH_PURPLE_BGR
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.cooking.start.l2.start import BACKPACK_TOAST_ROI
from obsyc.agent.cooking.stove.l2.stove import QUANTITY_MINUS_HUD_X, QUANTITY_PLUS_HUD_X
from obsyc.agent.layers.l1 import NOT_SENT, STALE, Command, Observation, Sent, TextHit
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.cooking.slots.l2.picker import SlotIcon
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.units import StackKey, Used
from obsyc.agent.cooking.stove.l3.cook import CookEnded, CookListener, CookOrder, CookRules, CookRun, StoveTimings
from obsyc.agent.cooking.stove.l3.cook_policy import Cook, CookPolicy
from obsyc.agent.cooking.stove.l3.cook_ready import RoundPreparation
from obsyc.agent.cooking.stove.l3.cook_start import RoundView, SlotIcons
from obsyc.agent.cooking.slots.l3.chosen_slot import ChosenSlot, SlotChoice
from obsyc.agent.cooking.slots.l3.round_budget import RoundBudget, SlotNeed
from obsyc.agent.cooking.slots.l3.slots import SlotMacros
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.stove.l4 import choices as choices_at_stove
from obsyc.agent.cooking.dish.l4.cooker import SlotPick
from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
from obsyc.agent.cooking.plans.l4.limits import Limit, Limits, Reserve
from obsyc.agent.cooking.plans.l4.options import Settings, settings_from
from obsyc.agent.cooking.plans.l4.plan import PlanEntry, PlanReading, parse_plan
from obsyc.agent.cooking.plans.l4.plan_run import PlanRun
from obsyc.agent.cooking.plans.l4.reserve import log_reserve, parse_reserve
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.task_control import TaskStopped
from tests._stove_list import KitchenList, distinct
from tests.cooking_stove_screens import (
    FakeStoveRuntime,
    StoveScreens,
    cook_loop,
    cook_with,
    draw_hq_modal,
    draw_quantity_bar,
    stove_vision,
)
from tests.cooking_stock_parts import found, free_dish, held_to, slot_choice, stacks, survey
from tests.cooking_task_parts import FakeAccount, cook_selected, logged, on_overlay, plan_run

ROOT = Path(__file__).resolve().parents[1]
SENT = Command(Sent.SENT)
BADGES = "obsyc.agent.cooking.vision.ingredient_grid.minus_centers"
NORMAL = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)


class ParkAfterAdjustingTest(unittest.TestCase):
    """The drag scenario, with the one extra picture after each adjustment that the park
    move is aimed from: the same drags, clicks, parking moves and rounds."""

    def test_the_cursor_is_parked_after_each_adjustment_from_a_fresh_picture(self):
        screens = StoveScreens()
        StoveScreens.setUpClass()
        vision = StoveScreens.vision

        class SwipeRuntime(FakeStoveRuntime):
            def __init__(self, frames):
                super().__init__(frames)
                self.swipes, self.moves = [], []

            def swipe(self, x1, y1, x2, y2, **kwargs):
                self.swipes.append((int(x1), int(y1), int(x2), int(y2)))
                return True

            def move(self, x, y):
                self.moves.append((int(x), int(y)))
                return True

        purple = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        qty1 = screens._make_main_screen([purple, purple], button_variant="hq")
        plus = draw_quantity_bar(qty1, plus_enabled=True, knob_offset=187, draw_floating_bubble=True)
        qty4 = screens._make_main_screen([purple, purple], button_variant="hq")
        draw_quantity_bar(qty4, plus_enabled=True, knob_offset=65, draw_fill_bar=True, draw_floating_bubble=True)
        full = screens._make_main_screen([purple, purple], button_variant="hq")
        draw_quantity_bar(full, plus_enabled=False, knob_offset=37, draw_fill_bar=True)
        modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(modal, screens.hq_title_bgr, screens.hq_cancel_bgr)
        cooked = [modal, screens._make_skip_screen(), screens._make_reward_screen()]
        empty = screens._make_main_screen([], enabled=False, button_variant="insufficient")
        rt = SwipeRuntime([qty1,
                           qty1, full, full, full, *cooked, qty1,  # drag; the park picture, then two clear
                           qty1, qty4, qty4, full, full, full, *cooked, empty, empty])  # drag, +, each parked
        result = cook_loop(rt, vision, max_rounds=5, max_quality="purple", auto_max_batch=True,
                                 settle_sec=0.0, double_check_sec=0.0, poll_sec=0.0, hq_confirm_retry_sec=0.0,
                                 quantity_click_delay_sec=0.0)
        self.assertEqual((result.succeeded, result.rounds, result.hq_confirms, result.quantity_clicks), (True, 2, 2, 3))
        self.assertEqual(len(rt.swipes), 2)
        self.assertGreater(rt.clicks[0][0], 1050)  # round 1 starts without a + click
        self.assertEqual(len(rt.moves), 3)  # parked after each drag and after the + click
        self.assertTrue(all(x < plus[0] - 60 and y == plus[1] for x, y in rt.moves))


class UpstreamFixesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.screens = StoveScreens()
        StoveScreens.setUpClass()
        cls.vision = StoveScreens.vision

    def menu(self, slots=(NORMAL, NORMAL), **kwargs):
        return self.screens._make_main_screen(list(slots), **kwargs)

    def test_missed_skip_badge_gets_one_escape_then_the_usual_flow(self):
        """#687: an unrecognised cutscene no longer waits for the round to time out."""
        cutscene = np.full((720, 1280, 3), (85, 110, 130), dtype=np.uint8)
        rt = FakeStoveRuntime([self.menu()] * 3 + [cutscene] * 12 + [self.menu()])
        clock = iter(float(i) for i in range(1000))
        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: next(clock)):
            result = cook_loop(rt, self.vision, max_rounds=1, auto_max_batch=False,
                                     settle_sec=0, double_check_sec=0, poll_sec=0)
        self.assertEqual((result.rounds, result.stop_reason), (1, "max_rounds_reached"))
        self.assertEqual(rt.keys, [27])
        self.assertTrue(any("未识别到跳过按钮" in text for text in rt.logs))

    def test_daily_full_stops_before_the_next_click(self):
        """#352: 今日熟练度已满 above 开始烹饪 ends the dish when asked to."""
        menu = self.menu()
        batch = [menu] * 3 + [self.screens._make_skip_screen()]
        rt = FakeStoveRuntime(batch + [menu] * 6)

        def ocr(*, roi, frame):
            # The game shows the line once a cook has used up the day's proficiency.
            if tuple(roi) == BACKPACK_TOAST_ROI or not rt.clicks:
                return []
            return [SimpleNamespace(text="今日熟练度已满")]

        rt.ocr = ocr
        result = cook_loop(rt, self.vision, max_rounds=0, auto_max_batch=False, stop_when_daily_full=True)
        self.assertEqual((result.rounds, result.stop_reason), (1, "daily_proficiency_full"))
        self.assertEqual(len(rt.clicks), 1)


    def test_no_blind_escape_once_the_round_was_seen(self):
        """The fallback Esc is for a skip badge never seen. Past the cutscene (skip, showcase taps,
        then nothing recognised while the menu is slow to come back) it would only restart the taps."""
        blank = np.full((720, 1280, 3), (85, 110, 130), dtype=np.uint8)
        frames = [self.menu()] * 3 + [self.screens._make_skip_screen()] + [blank] * 12 + [self.menu()]
        rt = FakeStoveRuntime(frames)
        clock = iter(float(i) for i in range(1000))
        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: next(clock)):
            result = cook_loop(rt, self.vision, max_rounds=1, auto_max_batch=False,
                                     settle_sec=0, double_check_sec=0, poll_sec=0)
        self.assertEqual(rt.keys, [27])  # the recognised skip only
        self.assertFalse(any("未识别到跳过按钮" in text for text in rt.logs))
        self.assertEqual((result.rounds, result.stop_reason), (1, "max_rounds_reached"))


class BarStove:
    """The cooking screen around the batch bar: slots always pass, ``set_quantity`` ends at ``count``."""

    task = property(lambda self: self)

    ready = True
    stopped = False

    def __init__(self, count):
        self.count = count
        self.logs = []

    def observe(self):
        return Observation(np.zeros((720, 1280, 3), np.uint8))

    def warning(self, observation, *, structural=False):
        return None

    def button(self, observation):
        return SimpleNamespace(enabled=True, dimmed=False, kind="start", click_point=(1100, 650))

    def slots(self, observation, max_quality):
        return SimpleNamespace(slots=[SimpleNamespace(center=(1204, 322), rarity="normal")], blocked_reason="",
                               allowed=True)

    def set_quantity(self, observation, button, target, **kwargs):
        from obsyc.agent.cooking.stove.l2.stove import Quantity
        return Quantity(observation, button, 3, None, self.count, "read")

    def quantity(self, observation, button):
        return self.count

    def batch(self, observation, button):
        from obsyc.agent.cooking.vision.batch import Batch
        return Batch("read", self.count)

    def wait(self, seconds):
        pass

    def log(self, text):
        self.logs.append(text)


class QuantityGuardTest(unittest.TestCase):
    """A batch is never cooked above what was asked for, even when − presses do not land."""

    class Ops:
        stopped = False
        can_move = False

        def __init__(self):
            self.clicks = []
            self.runs = []  # (point, times, interval) of each click_repeat
            self.logs = []

        def log(self, text):
            self.logs.append(text)

        def observe(self):
            return Observation(np.zeros((720, 1280, 3), np.uint8))

        def click(self, x, y, *, post_delay=0.45, basis=None):
            self.clicks.append((x, y))
            return SENT

        def click_repeat(self, x, y, *, times, interval=0.12, basis=None):
            self.runs.append(((x, y), times, interval))
            self.clicks += [(x, y)] * times
            return SENT

        def wait(self, seconds):
            pass

    def stove(self, counts):
        ops = self.Ops()
        vision = Mock()
        vision.detect_question.return_value = None
        vision.detect_cook_button.return_value = SimpleNamespace(enabled=True, click_point=(1100, 650))
        stove = stove_vision(ops, vision)
        stove.quantity = Mock(side_effect=counts)
        return stove, ops

    def test_a_minus_that_did_not_land_is_pressed_again(self):
        stove, ops = self.stove([5, 5, 2])
        button = SimpleNamespace(enabled=True, click_point=(1100, 650))
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), button, 2)
        self.assertEqual(quantity.count, 2)
        # Read after every run: the first run of − did not land (still 5), the second did (2).
        minus = (QUANTITY_MINUS_HUD_X, 650)
        self.assertEqual(ops.runs, [(minus, 3, 0.12), (minus, 3, 0.12)])
        self.assertEqual(quantity.actions, 6)
        self.assertEqual(ops.logs, ["数量条连点后显示 5 份，目标 2 份，补点第 2 轮。"])

    def test_a_plus_that_no_longer_moves_the_bar_ends_at_the_most_allowed(self):
        stove, ops = self.stove([1, 3, 3])
        button = SimpleNamespace(enabled=True, click_point=(1100, 650))
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), button, 5)
        self.assertEqual(quantity.count, 3)
        plus = (QUANTITY_PLUS_HUD_X, 650)
        self.assertEqual(ops.runs, [(plus, 4, 0.12), (plus, 2, 0.12)])  # 1 → 3, then 3 stays 3

    def test_the_difference_goes_in_one_run_read_once_after_it(self):
        stove, ops = self.stove([5, 2])
        button = SimpleNamespace(enabled=True, click_point=(1100, 650))
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), button, 2)
        self.assertEqual((quantity.count, quantity.state, ops.runs), (2, "read", [((QUANTITY_MINUS_HUD_X, 650), 3, 0.12)]))
        self.assertEqual(stove.quantity.call_count, 2)  # before the run and once after it

    def test_a_missing_read_does_not_repeat_the_last_adjustment(self):
        for counts, expected, plus in (([None, 2], 2, 0), ([None, None, 1, None, 2], 2, 1),
                                       ([None, None, 1, None, None], None, 1)):
            with self.subTest(counts=counts):
                stove, ops = self.stove(counts)
                button = SimpleNamespace(enabled=True, click_point=(1100, 650))
                quantity = stove.set_quantity(ops.observe(), button, 2)
                self.assertEqual(quantity.count, expected)
                self.assertEqual(ops.clicks.count((QUANTITY_PLUS_HUD_X, 650)), plus)

    def test_runs_stop_after_three_passes_and_never_pass_twelve_clicks(self):
        from obsyc.agent.cooking.stove.l2.stove import QUANTITY_MAX_CLICKS, QUANTITY_PASSES
        stove, ops = self.stove([5] * 10)  # − never lands
        button = SimpleNamespace(enabled=True, click_point=(1100, 650))
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), button, 1)
        self.assertEqual((quantity.count, len(ops.runs)), (5, QUANTITY_PASSES))
        self.assertLessEqual(len(ops.clicks), QUANTITY_MAX_CLICKS)
        stove, ops = self.stove([None] * 10)  # never reads: walk down 5, then up 4
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), button, 5)
        self.assertEqual([times for _, times, _ in ops.runs], [5, 4])
        self.assertEqual((quantity.count, quantity.state), (None, "unread"))

    def test_a_stale_run_is_aimed_again_from_a_new_picture(self):
        stove, ops = self.stove([5, 5, 2])
        answers = [STALE, SENT]
        bases = []

        def click_repeat(x, y, *, times, interval=0.12, basis=None):
            bases.append(basis)
            ops.runs.append(((x, y), times, interval))
            return answers.pop(0)

        ops.click_repeat = click_repeat
        first = Observation(np.zeros((720, 1280, 3), np.uint8))
        button = SimpleNamespace(enabled=True, click_point=(1100, 650))
        quantity = stove.set_quantity(first, button, 2)
        self.assertEqual((quantity.count, quantity.actions), (2, 3))
        self.assertIs(bases[0], first)
        self.assertIsNot(bases[1], first)  # aimed from the picture taken after the refusal

    def test_a_drag_not_sent_falls_back_to_plus_and_an_uncertain_one_is_looked_at(self):
        for state, plus_clicks in ((Sent.NOT_SENT, 1), (Sent.UNCERTAIN, 0), (Sent.SENT, 0)):
            with self.subTest(state=state):
                stove, ops = self.stove([])
                ops.drag = Mock(return_value=Command(state))
                plus = SimpleNamespace(click_point=(986, 650))
                stove.vision.detect_quantity_plus_button.return_value = plus
                stove.vision.detect_quantity_slider_knob.return_value = SimpleNamespace(center=(800, 620),
                                                                                         drag_end=(970, 620))
                observe = Mock(wraps=ops.observe)
                ops.observe = observe
                button = SimpleNamespace(enabled=True, click_point=(1100, 650))
                quantity = stove.maximize(Observation(np.zeros((720, 1280, 3), np.uint8)), button, delay=0, budget=1)
                self.assertEqual((quantity.actions, ops.clicks.count((986, 650))), (1, plus_clicks))
                self.assertEqual(observe.call_count, 1)  # after the drag, or after the + click

    def prepare(self, stove, run, want):
        """The picture a round of ``want`` is ready to start on, or None with the run's stop reason set."""
        order, rules = CookOrder(max_portions=want, max_rank=1, keep={}), CookRules(auto_max=False)
        policy = CookPolicy(order, rules, run)
        policy.portions()
        cook = Cook(stove, StoveTimings(double_check=0), order, rules, CookListener(), run, policy)
        try:
            return RoundPreparation(cook, RoundView(stove, order, SlotIcons(order, lambda: None))).ready()
        except CookEnded as end:
            run.stop_reason = end.reason
            return None

    def test_a_batch_still_above_the_target_is_not_cooked(self):
        run = CookRun()
        self.assertIsNone(self.prepare(BarStove(5), run, 2))
        self.assertEqual(run.stop_reason, "quantity_not_set")
        run = CookRun()
        ready = self.prepare(BarStove(2), run, 2)
        self.assertEqual(ready.batch if ready is not None else None, 2)
        self.assertEqual(run.stop_reason, "")


class StopTextTest(unittest.TestCase):
    def test_every_stop_reason_reads_as_text(self):
        """The summary and the overlay show ``Ending.text``, never the reason's own name."""
        from obsyc.agent.cooking.stove.l3.cook_policy import PREPARE_REQUIRES, QUALITY_STOPS, START_REQUIRES
        from obsyc.agent.cooking.dish.l4.endings import ENDINGS

        l3 = ROOT / "src/obsyc/agent/cooking/stove/l3"
        source = "".join(path.read_text(encoding="utf-8") for path in (l3 / "stove.py", *sorted(l3.glob("cook*.py"))))
        vision = (ROOT / "src/obsyc/agent/cooking/vision/slots.py").read_text(encoding="utf-8")
        reasons = set(re.findall(r'(?:stop_reason = |CookEnded\()"(\w+)"', source))
        reasons |= set(re.findall(r'"(\w+)" if there else "(\w+)"', source)[0])
        reasons |= set(re.findall(r'blocked_reason="(\w+)"', vision))
        reasons |= {requirement.reason for requirement in PREPARE_REQUIRES + START_REQUIRES} | set(QUALITY_STOPS)
        self.assertGreater(len(reasons), 15)
        self.assertEqual(sorted(reasons - set(ENDINGS)), [])
        self.assertEqual([ending.text for ending in ENDINGS.values() if re.search(r"[A-Za-z_]", ending.text)], [])


class BarRuntime(FakeStoveRuntime):
    """The cooking screen with a working batch bar, read by the real ``CookingStoveVision``: −
    and + move it between 1 and what the ingredients allow, the bubble above the knob shows it,
    and 开始烹饪 cooks that many, plays the cutscene and brings the menu back.

    ``bar=None`` is a dish below 掌握: no batch control at all (开始烹饪 alone), and each cook
    makes 1; after ``appear_after`` cooks the bar appears at 1. ``readable=False`` shows the
    bubble but OCR reads nothing in it."""

    BUBBLE = ((828, 620), (872, 640))  # inside the band read above the bar

    def __init__(self, menu, cutscene, *, bar=5, most=5, readable=True, minus_lands=True, reading=None,
                 appear_after=None):
        super().__init__([])
        self.cutscene = cutscene
        self.use(menu)
        self.bar, self.most = bar, most
        self.readable, self.minus_lands, self.reading = readable, minus_lands, reading
        self.appear_after = appear_after
        self.queue = []
        self.cooked = []  # the batch each click of 开始烹饪 cooked
        self.shown = None  # the batch on the last picture taken
        self.on_read = None  # called on every read of the bubble

    def use(self, menu):
        self.plain, self.bubbled = menu, menu.copy()
        cv2.rectangle(self.bubbled, *self.BUBBLE, (87, 205, 251), -1)

    def capture(self):
        if self.queue:
            self.shown = None
            return self.queue.pop(0)
        self.shown = self.bar
        return self.plain if self.bar is None else self.bubbled

    def click(self, x, y, *, post_delay=0.0):
        self.clicks.append((int(x), int(y)))
        if self.bar is None and x < 1000:
            return True  # no batch control there: the click lands on the scene
        if x == QUANTITY_MINUS_HUD_X:
            if not self.minus_lands:
                return False  # refused midway: ``RuntimeOps`` reports it as uncertain
            self.bar = max(1, self.bar - 1)
        elif x == QUANTITY_PLUS_HUD_X:
            self.bar = min(self.most, self.bar + 1)
        elif x > 1000:
            self.cooked.append(self.bar or 1)
            self.queue = [self.cutscene]
            if self.bar is None and self.appear_after is not None and len(self.cooked) >= self.appear_after:
                self.bar = 1  # the dish reached 掌握: the bar appears
        return True

    def ocr(self, *, roi, frame, anchor="world"):
        if frame.shape[0] < 100 and self.shown is not None:  # the bubble, cropped and enlarged
            if self.on_read is not None:
                self.on_read()
            if not self.readable:
                return []
            return [SimpleNamespace(text=self.reading or str(self.shown), score=0.95)]
        return []

    def starts(self):
        return [click for click in self.clicks if click[0] > 1000]

    def adjustments(self):
        return [click for click in self.clicks if click[0] in (QUANTITY_MINUS_HUD_X, QUANTITY_PLUS_HUD_X)]


class PortionsTest(unittest.TestCase):
    """Portions are cooked in rounds of up to 5, the last set to what is left, and a round counts
    what the bar showed on the last picture before its click."""

    @classmethod
    def setUpClass(cls):
        cls.screens = StoveScreens()
        StoveScreens.setUpClass()
        cls.vision = StoveScreens.vision

    menu = UpstreamFixesTest.menu

    def runtime(self, **kwargs):
        return BarRuntime(self.menu(), self.screens._make_skip_screen(), **kwargs)

    def cook(self, rt, portions):
        stove = stove_vision(RuntimeOps(rt), self.vision)
        timings = StoveTimings(settle=0, double_check=0, poll=0)
        return cook_with(StoveMacros(stove, timings), max_portions=portions, wait_for_menu=False)

    def test_twelve_portions_cook_as_five_five_two(self):
        rt = self.runtime()
        run = self.cook(rt, 12)
        self.assertEqual((run.rounds, run.portions, run.stop_reason), (3, 12, "portions_reached"))
        self.assertEqual(rt.cooked, [5, 5, 2])
        self.assertEqual([x for x, _ in rt.clicks].count(QUANTITY_MINUS_HUD_X), 3)

    def test_two_portions_on_a_yellow_brown_background_need_no_adjustment(self):
        rt = self.runtime(bar=2)
        cv2.rectangle(rt.bubbled, (766, 620), (827, 640), (100, 151, 194), -1)
        run = self.cook(rt, 2)
        self.assertEqual((run.portions, rt.cooked, rt.adjustments()), (2, [2], []))

    def test_a_round_counts_what_the_bar_allows_and_the_next_cooks_the_rest(self):
        rt = self.runtime(bar=3, most=3)  # the ingredients allow 3 at a time
        run = self.cook(rt, 5)
        self.assertEqual((run.portions, rt.cooked, run.stop_reason), (5, [3, 2], "portions_reached"))

    def test_a_bar_never_read_with_a_minus_that_does_not_land_is_not_cooked(self):
        from obsyc.agent.cooking.stove.l2.stove import QUANTITY_MAX_CLICKS
        rt = self.runtime(readable=False, minus_lands=False)
        run = self.cook(rt, 1)
        self.assertEqual((rt.starts(), rt.cooked, run.rounds, run.portions), ([], [], 0, 0))
        self.assertEqual(run.stop_reason, "quantity_unknown")
        self.assertLessEqual(len(rt.clicks), QUANTITY_MAX_CLICKS)
        self.assertTrue(any("读不出数量条上的份数" in text for text in rt.logs), rt.logs)

    def test_a_bar_misread_as_99_bounds_the_clicks_and_is_not_cooked(self):
        from obsyc.agent.cooking.stove.l2.stove import QUANTITY_MAX_CLICKS
        rt = self.runtime(reading="99")
        run = self.cook(rt, 1)
        self.assertEqual((rt.starts(), run.rounds, run.portions), ([], 0, 0))
        self.assertEqual(run.stop_reason, "quantity_unknown")
        self.assertLessEqual(len(rt.clicks), QUANTITY_MAX_CLICKS)  # it was 294 − presses

    def test_a_picture_gone_stale_before_the_click_is_looked_at_again(self):
        """Focus lost between the last check and the click: no click at the old point; the
        round is checked again on fresh pictures and clicked where the button is now."""
        rt = self.runtime(bar=1)
        session = SimpleNamespace(generation=0)
        reads = [0]
        moved = self.menu()
        button = moved[647:689, 1052:1232].copy()
        moved[647:689, 1052:1232] = (120, 130, 140)
        moved[647:689, 1032:1212] = button  # the menu redrawn 20 px to the left when focus comes back

        def lose_focus():
            reads[0] += 1
            if reads[0] == 2:  # the final check's read of the bar
                session.generation += 1
                rt.use(moved)

        rt.on_read = lose_focus
        with patch("obsyc.agent.layers.l1.runtime_adapter.active_session", return_value=session):
            run = self.cook(rt, 1)
        self.assertEqual((run.portions, run.stop_reason, rt.cooked), (1, "portions_reached", [1]))
        start, = rt.starts()
        self.assertEqual(start, self.vision.detect_cook_button(moved).click_point)
        self.assertTrue(any("画面已经过期" in text for text in rt.logs), rt.logs)


class SelectedPortionsTest(unittest.TestCase):
    """做当前选中的菜 with 做菜份数: rounds of up to 5 with a bar, 1 a round without one, a stop
    when the bar does not read, and 0 as before (maxed, until the ingredients run out)."""

    @classmethod
    def setUpClass(cls):
        cls.screens = StoveScreens()
        StoveScreens.setUpClass()
        cls.vision = StoveScreens.vision

    menu = UpstreamFixesTest.menu
    runtime = PortionsTest.runtime

    def run_single(self, rt, portions, **params):
        stove = stove_vision(RuntimeOps(rt), self.vision)
        macros = StoveMacros(stove, StoveTimings(settle=0, double_check=0, poll=0, start_wait=0.2))
        shown = []
        return cook_selected(macros, shown.append, settings_from({"plan": "", "max_portions": portions, **params}), FakeAccount())

    def test_seven_portions_with_a_bar_cook_as_five_and_two(self):
        rt = self.runtime()
        run = self.run_single(rt, 7)
        self.assertEqual((run.rounds, run.portions, run.stop_reason, rt.cooked), (2, 7, "portions_reached", [5, 2]))
        self.assertTrue(any("做 7 份；每轮按剩下的份数调量" in text for text in rt.logs), rt.logs)

    def test_without_a_bar_each_round_makes_one(self):
        rt = self.runtime(bar=None)
        run = self.run_single(rt, 3)
        self.assertEqual((run.rounds, run.portions, run.stop_reason, rt.cooked), (3, 3, "portions_reached", [1, 1, 1]))
        self.assertEqual(rt.adjustments(), [])

    def test_a_bar_that_does_not_read_stops_before_cooking(self):
        rt = self.runtime(readable=False)
        run = self.run_single(rt, 4)
        self.assertEqual((rt.cooked, run.rounds, run.stop_reason), ([], 0, "quantity_unknown"))

    def test_zero_cooks_as_before(self):
        stove = Mock()
        stove.cook.return_value = CookRun()
        cook_selected(stove, lambda *args, **kwargs: None, settings_from({"plan": "", "max_portions": 0}), FakeAccount())
        order, rules = stove.cook.call_args.args
        self.assertEqual((order.max_portions, rules.auto_max), (0, True))
        self.assertIn("不限份数；每轮自动拉满数量", stove.task.log.call_args.args[0])

    def test_a_round_limit_counts_rounds_whatever_each_makes(self):
        rt = self.runtime()
        run = self.run_single(rt, 0, max_rounds=2)
        self.assertEqual((run.rounds, run.stop_reason, len(rt.cooked)), (2, "max_rounds_reached", 2))
        self.assertTrue(any("最多 2 轮；每轮自动拉满数量" in text for text in rt.logs), rt.logs)

    def test_the_limit_reaches_the_stove_with_and_without_an_account(self):
        for account in (FakeAccount(), Mock()):
            stove = Mock()
            stove.cook.return_value = CookRun()
            cook_selected(stove, lambda *args, **kwargs: None, settings_from({"plan": "", "max_rounds": 10}), account)
            order, _ = stove.cook.call_args.args
            self.assertEqual((order.max_rounds, order.max_portions), (10, 0))

    def test_portions_and_rounds_are_never_both_a_limit(self):
        rt = self.runtime()
        run = self.run_single(rt, 7, max_rounds=1)
        self.assertEqual((run.portions, run.stop_reason, rt.cooked), (7, "portions_reached", [5, 2]))

    def test_the_saved_round_options_reach_the_task(self):
        """The released values of 制作上限, custom rounds included, as their pipeline overrides."""
        options = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8"))["option"]
        for case in options["AutoCook_MaxRounds"]["cases"]:
            override = case.get("pipeline_override", {}).get("Obsyc_AutoCook", {}).get("custom_action_param", {})
            expected = int(case["name"]) if case["name"].isdigit() else 0
            self.assertEqual(settings_from(override).max_rounds, expected, case["name"])
        custom = options["AutoCook_CustomRounds"]["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"]
        self.assertEqual(custom, {"max_rounds": "{rounds}"})
        errors: list[str] = []
        self.assertEqual(settings_from({"max_rounds": -3}, errors).max_rounds, 0)
        self.assertEqual(errors, ["轮数「-3」不是 0 或正整数"])


class NoBatchControlTest(unittest.TestCase):
    """A dish below 掌握 has no batch control: 开始烹饪 alone, and each cook makes 1. Two pictures
    in a row without any control make a round of 1, counted as 1; a control that is there but
    does not read still stops; each round looks again; the record's word never overrules the
    screen, except that a dish it puts at 掌握 with no control stops."""

    @classmethod
    def setUpClass(cls):
        cls.screens = StoveScreens()
        StoveScreens.setUpClass()
        cls.vision = StoveScreens.vision

    menu = UpstreamFixesTest.menu

    def runtime(self, **kwargs):
        return BarRuntime(self.menu(), self.screens._make_skip_screen(), **kwargs)

    def macros(self, rt):
        stove = stove_vision(RuntimeOps(rt), self.vision)
        return StoveMacros(stove, StoveTimings(settle=0, double_check=0, poll=0))

    def state(self, frame, text=""):
        """``CookingStoveVision.batch`` on one picture, with OCR reading ``text`` in the bubble."""
        rt = FakeStoveRuntime([frame])
        rt.ocr = lambda *, roi, frame, anchor="world": (
            [SimpleNamespace(text=text, score=0.95)] if text and frame.shape[0] < 100 else [])
        stove = stove_vision(RuntimeOps(rt), self.vision)
        observation = stove.observe()
        button = stove.button(observation)
        assert button is not None
        return stove.batch(observation, button)

    def test_the_three_states_of_the_batch_controls(self):
        from obsyc.agent.cooking.vision.batch import Batch

        bubbled = self.menu()
        cv2.rectangle(bubbled, *BarRuntime.BUBBLE, (87, 205, 251), -1)
        plus = self.menu()
        draw_quantity_bar(plus, plus_enabled=True)
        portions = self.menu()  # 可烹饪N份 above 开始烹饪, as while a slot list is open
        cv2.rectangle(portions, (1095, 594), (1195, 640), (225, 240, 250), -1)
        cv2.putText(portions, "5", (1140, 625), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 2)
        self.assertEqual(self.state(self.menu()), Batch("none", 1))
        self.assertEqual(self.state(bubbled, "3"), Batch("read", 3))
        self.assertEqual(self.state(bubbled), Batch("unread"))  # the bubble is there, its count does not read
        self.assertEqual(self.state(plus), Batch("unread"))  # + without a bubble
        self.assertEqual(self.state(portions), Batch("unread"))
        self.assertEqual(self.state(self.menu(enabled=False)), Batch("unread"))  # cannot tell

    def test_after_unlocking_three_portions_cook_as_three_rounds_of_one(self):
        from obsyc.agent.cooking.free.l4.explorer import ExploreOutcome

        rt = self.runtime(bar=None)
        macros = self.macros(rt)
        calls = []
        cook = macros.cook

        def spy(order, *args, **kwargs):
            calls.append(order.bar_expected)
            return cook(order, *args, **kwargs)

        macros.cook = spy  # type: ignore[method-assign]
        def explore(order, limits):
            account.mark_learned(order.recipe, "signature", rt.log, explored=True)
            return ExploreOutcome("unlocked", "探索成功")

        unlocker = SimpleNamespace(run=explore)
        recipes = Recipes({"田园蔬荟披萨": "signature"})
        account = FakeAccount(_recipe=lambda name: {"proficiency": 3})  # the record is not asked about a dish unlocked just now
        result = plan_run(FakeRecipeList(), macros, recipes, RunPlanTest.SETTINGS, account=account, unlocker=unlocker).run(
            [PlanEntry("田园蔬荟披萨", 3, unlock=True)])
        self.assertEqual(calls, [False])
        self.assertEqual((rt.cooked, rt.adjustments(), result.endings), ([1, 1, 1], [], ["portions_reached"]))
        self.assertIn("田园蔬荟披萨：3 份（3 轮）", "\n".join(logged(result)))
        self.assertEqual(sum("每次开火只做 1 份" in text for text in rt.logs), 1)
        self.assertFalse(any("读不出" in text or "没读出来" in text for text in rt.logs), rt.logs)

    def test_controls_that_appear_midway_take_batches_of_five(self):
        rt = self.runtime(bar=None, appear_after=2)
        run = cook_with(self.macros(rt), max_portions=12, wait_for_menu=False)
        self.assertEqual((rt.cooked, run.portions, run.rounds, run.stop_reason),
                         ([1, 1, 5, 5], 12, 4, "portions_reached"))
        self.assertTrue(any("数量条出现了" in text for text in rt.logs), rt.logs)

    def test_controls_that_are_there_but_do_not_read_still_stop(self):
        rt = self.runtime(readable=False)
        run = cook_with(self.macros(rt), max_portions=3, wait_for_menu=False)
        self.assertEqual((rt.starts(), run.portions, run.stop_reason), ([], 0, "quantity_unknown"))
        self.assertTrue(any("读不出数量条上的份数" in text for text in rt.logs), rt.logs)

    def test_a_dish_the_record_puts_at_mastered_without_controls_stops(self):
        rt = self.runtime(bar=None)
        run = cook_with(self.macros(rt), max_portions=3, wait_for_menu=False, bar_expected=True)
        self.assertEqual((rt.starts(), rt.adjustments(), run.stop_reason), ([], [], "batch_bar_missing"))
        self.assertTrue(any("料理记录里这道菜的熟练度已到「掌握」" in text for text in rt.logs), rt.logs)

    def test_a_dish_the_record_puts_below_mastered_with_controls_follows_the_bar(self):
        rt = self.runtime()
        run = cook_with(self.macros(rt), max_portions=7, wait_for_menu=False, bar_expected=False)
        self.assertEqual((rt.cooked, run.portions, run.stop_reason), ([5, 2], 7, "portions_reached"))
        self.assertTrue(any("画面上却有数量条" in text for text in rt.logs), rt.logs)

    def test_one_picture_without_controls_is_looked_at_again(self):
        """The picture ``set_quantity`` looked at showed the bar; the next one did not: one more."""
        rt = self.runtime(bar=None)
        stove = stove_vision(RuntimeOps(rt), self.vision)
        from obsyc.agent.cooking.stove.l2.stove import Quantity
        stove.set_quantity = lambda observation, button, target, **kwargs: Quantity(  # type: ignore[method-assign]
            observation, button, 0, None, 1, "read")
        run = cook_with(StoveMacros(stove, StoveTimings(settle=0, double_check=0, poll=0)), max_portions=1,
                        wait_for_menu=False)
        self.assertEqual((rt.cooked, run.stop_reason), ([1], "portions_reached"))
        self.assertTrue(any("再看一帧确认" in text for text in rt.logs), rt.logs)

    def test_without_a_limit_the_selected_dish_cooks_as_before(self):
        """The default path (no portions, no chosen ingredients) neither adjusts nor reads, as the
        stable task with no +: each round is counted, no portions."""
        rt = self.runtime(bar=None)
        run = cook_with(self.macros(rt), max_rounds=3, wait_for_menu=False)
        self.assertEqual((rt.cooked, run.rounds, run.portions, run.stop_reason),
                         ([1, 1, 1], 3, 0, "max_rounds_reached"))
        self.assertEqual(rt.adjustments(), [])

    def test_chosen_ingredients_fill_one_per_slot_without_controls(self):
        """Such a dish also shows no count under its slots (realtest 2026-12-21: 番茄炸鱼披萨)."""
        kitchen = CookWithChoicesTest().kitchen(20)
        kitchen.no_bar, kitchen.slot, kitchen.other = True, [ChooseIngredientTest.BLUE], [ChooseIngredientTest.PERCH]
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=3, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, run.portions, macros.batches), ("portions_reached", 3, [1, 1, 1]))
        self.assertEqual(kitchen.opened, 1)
        self.assertEqual(kitchen.stacks[ChooseIngredientTest.SALMON1][3], 17)
        self.assertEqual(kitchen.stacks[ChooseIngredientTest.BLUE][3], 20)

    def test_chosen_ingredients_cook_a_single_portion_without_controls(self):
        kitchen = CookWithChoicesTest().kitchen(20)
        kitchen.no_bar, kitchen.slot, kitchen.other = True, [ChooseIngredientTest.BLUE], [ChooseIngredientTest.PERCH]
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=1, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, macros.batches), ("portions_reached", [1]))


class DayRuntime(BarRuntime):
    """A dish whose 今日熟练度 fills with 5 portions: the game then shows 今日熟练度已满 above
    开始烹饪. ``lost`` are the portions (from 0, in the order cooked) that turn out 奇怪的料理 or a
    奇迹盛宴 and do not count; ``counted`` is what the day had before. ``mastered_after`` counted
    portions bring a dish that starts without batch controls to 掌握."""

    def __init__(self, menu, cutscene, *, lost=(), counted=0, mastered_after=None, dish="和煦花果茶", full=5, **kwargs):
        self.dish, self.full = dish, full
        super().__init__(menu, cutscene, **kwargs)
        self.lost, self.counted, self.mastered_after = set(lost), counted, mastered_after

    def click(self, x, y, *, post_delay=0.0):
        rounds, first = len(self.cooked), sum(self.cooked)
        sent = super().click(x, y, post_delay=post_delay)
        if len(self.cooked) > rounds:
            self.counted += sum(portion not in self.lost for portion in range(first, sum(self.cooked)))
            if self.bar is None and self.mastered_after is not None and self.counted >= self.mastered_after:
                self.bar = 1
        return sent

    def ocr(self, *, roi, frame, anchor="world"):
        if tuple(roi) == (450, 173, 230, 51):
            return [SimpleNamespace(text=self.dish, score=0.95)]
        if self.counted >= self.full and frame.shape[0] >= 100 and tuple(roi) != BACKPACK_TOAST_ROI:
            return [SimpleNamespace(text="今日熟练度已满", score=0.95)]
        return super().ocr(roi=roi, frame=frame, anchor=anchor)


class FillTheDayTest(unittest.TestCase):
    """Without a limit and with 今日熟练度已满时停止 on: 5 portions, then 1 a round until the game says
    the day is full, so that a portion that did not count is made up for without cooking 4 too many."""

    @classmethod
    def setUpClass(cls):
        cls.screens = StoveScreens()
        StoveScreens.setUpClass()
        cls.vision = StoveScreens.vision

    menu = UpstreamFixesTest.menu

    def runtime(self, **kwargs):
        return DayRuntime(self.menu(), self.screens._make_skip_screen(), **kwargs)

    def run_single(self, rt, portions=0, **params):
        return SelectedPortionsTest.run_single(self, rt, portions, stop_when_daily_full=True, **params)  # type: ignore[arg-type]

    def test_five_that_all_count_fill_the_day_in_one_round(self):
        rt = self.runtime()
        run = self.run_single(rt)
        self.assertEqual((rt.cooked, run.portions, run.stop_reason), ([5], 5, "daily_proficiency_full"))
        self.assertTrue(any("先做 5 份，之后每轮 1 份，最多补做 5 份" in text for text in rt.logs), rt.logs)
        self.assertFalse(any("之后每轮只做 1 份" in text for text in rt.logs), rt.logs)

    def test_selected_dish_uses_its_recipe_quality(self):
        for dish, full, lost, batches in (("梦幻双色升鱼筵", 3, {0, 3}, [3, 1, 1]),
                                          ("四时蔬果汤", 7, set(), [1] * 7), ("读不清", 3, set(), [1] * 3)):
            with self.subTest(dish=dish):
                rt = self.runtime(dish=dish, full=full, lost=lost)
                run = self.run_single(rt)
                self.assertEqual((rt.cooked, run.stop_reason), (batches, "daily_proficiency_full"))

    def test_an_explicit_gold_target_still_cooks_five_at_a_time(self):
        rt = self.runtime(dish="梦幻双色升鱼筵", full=3, lost=set(range(6)))
        run = self.run_single(rt, portions=7)
        self.assertEqual((rt.cooked, run.stop_reason), ([5, 2], "portions_reached"))

    def test_each_portion_that_did_not_count_is_made_up_for_with_one(self):
        for lost, cooked in (({2}, [5, 1]), ({0, 4}, [5, 1, 1]), ({1, 5}, [5, 1, 1])):  # the last: a made-up one lost too
            with self.subTest(lost=lost):
                rt = self.runtime(lost=lost)
                run = self.run_single(rt)
                self.assertEqual((rt.cooked, run.portions, run.stop_reason),
                                 (cooked, sum(cooked), "daily_proficiency_full"))
                self.assertEqual(sum("游戏还没有显示「今日熟练度已满」" in text for text in rt.logs), 1)

    def test_fewer_a_round_make_up_the_five_first(self):
        rt = self.runtime(bar=3, most=3, lost={0})  # the ingredients allow 3 at a time
        self.run_single(rt)
        self.assertEqual(rt.cooked, [3, 2, 1])

    def test_a_dish_that_gets_its_batch_controls_on_the_way(self):
        """Below 掌握 a cook makes 1. The controls appear once enough portions counted; what the day
        still lacks is then cooked together, and what did not count one by one."""
        for lost, mastered_after, cooked in (((), 5, [1] * 5), ({1}, 5, [1] * 6), ((), 2, [1, 1, 3]),
                                             ({0}, 2, [1, 1, 1, 2, 1])):
            with self.subTest(lost=lost, mastered_after=mastered_after):
                rt = self.runtime(bar=None, lost=lost, mastered_after=mastered_after)
                run = self.run_single(rt)
                self.assertEqual((rt.cooked, run.portions, run.stop_reason),
                                 (cooked, sum(cooked), "daily_proficiency_full"))

    def test_a_limit_or_a_batch_left_alone_keeps_the_rounds_as_they_were(self):
        for params, cooked in (({"portions": 12}, [5, 5]), ({"max_rounds": 3}, [5, 5]), ({"auto_max_batch": False}, [5, 5])):
            with self.subTest(params=params):
                rt = self.runtime(lost={0})
                self.run_single(rt, **params)
                self.assertEqual(rt.cooked, cooked)

    def test_a_batch_that_cannot_be_verified_does_not_lift_the_day_limit(self):
        for bar, cooked in (({"readable": False}, []), ({"minus_lands": False, "lost": {2}}, [5])):
            with self.subTest(bar=bar):
                rt = self.runtime(**bar)
                run = self.run_single(rt)
                self.assertEqual((rt.cooked, run.stop_reason), (cooked, "batch_unsafe"))

    def test_five_extra_portions_without_the_message_stop_the_dish(self):
        kitchen = CookWithChoicesTest().kitchen(20)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE], singles_after=5)
        self.assertEqual((run.stop_reason, run.portions, macros.batches),
                         ("daily_unconfirmed", 10, [5, 1, 1, 1, 1, 1]))
        self.assertEqual(sum("可能识别异常" in text for text in kitchen.logs), 1)

    def test_when_a_dish_is_cooked_to_fill_the_day(self):
        from obsyc.agent.cooking.stove.l4.stove import fills_day
        on = settings_from({"stop_when_daily_full": True}).rules
        self.assertEqual([fills_day(on, False, proficiency) for proficiency in (None, 1, 2, 3, 4)], [True, True, True, True, False])
        self.assertFalse(fills_day(on, True))
        self.assertFalse(fills_day(settings_from({}).rules, False))
        self.assertFalse(fills_day(settings_from({"stop_when_daily_full": True, "auto_max_batch": False}).rules, False))

    def test_the_plan_fills_the_day_of_each_dish_without_a_target(self):
        rt = self.runtime(lost={3})
        stove = stove_vision(RuntimeOps(rt), self.vision)
        macros = StoveMacros(stove, StoveTimings(settle=0, double_check=0, poll=0))
        settings = settings_from({"stop_when_daily_full": True})
        result = plan_run(FakeRecipeList(), macros, RunPlanTest.RECIPES, settings).run([PlanEntry("甲", 0)])
        self.assertEqual((rt.cooked, result.endings), ([5, 1], ["daily_proficiency_full"]))
        self.assertEqual(logged(result), ["甲：6 份（2 轮），今日熟练度已满"])

    def test_the_plan_leaves_other_dishes_as_they_were(self):
        class Stove(FakeStove):
            def cook(self, order, *args, **kwargs):
                self.after.append(order.singles_after)
                return super().cook(order, *args, **kwargs)

        stove = Stove({})
        stove.after = []
        proficiencies = {"甲": 3, "乙": 4, "丙": 3}
        plan_run(FakeRecipeList(), stove, RunPlanTest.RECIPES, settings_from({"stop_when_daily_full": True}),
                 account=FakeAccount(proficiency=proficiencies.get)).run([PlanEntry("甲", 0), PlanEntry("乙", 0), PlanEntry("丙", 5)])
        self.assertEqual(stove.after, [5, None, None])

    def test_chosen_ingredients_go_in_one_by_one_after_the_five(self):
        kitchen = CookWithChoicesTest().kitchen(8)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE], singles_after=5)
        self.assertEqual((run.stop_reason, run.portions, macros.batches), ("ingredients_exhausted", 8, [5, 1, 1, 1]))
        self.assertEqual(kitchen.stacks[ChooseIngredientTest.SALMON1][3], 0)


class ProficiencyPriorTest(unittest.TestCase):
    """What the account record says of a dish's batch controls."""

    def test_below_mastered_or_unlocked_just_now_expects_none(self):
        from obsyc.agent.cooking.stove.l4.cooker import bar_expected
        self.assertEqual([bar_expected(proficiency) for proficiency in (None, 0, 1, 2, 4)], [None, False, False, True, True])
        account = FakeAccount(_recipe=lambda name: {"proficiency": 3})
        self.assertEqual(account.proficiency("甲"), 3)
        account.mark_learned("甲", "simple", print, explored=True)
        self.assertEqual(account.proficiency("甲"), 0)

    def test_the_plan_hands_each_dish_its_prior(self):
        class Stove(FakeStove):
            def cook(self, order, *args, **kwargs):
                self.priors.append(order.bar_expected)
                return super().cook(order, *args, **kwargs)

        stove = Stove({})
        stove.priors = []
        recipe_list = FakeRecipeList()
        original = recipe_list.select_dish

        def select(name, *of, **how):
            stove.current = name
            return original(name, *of, **how)

        recipe_list.select_dish = select
        proficiencies = {"甲": 1, "乙": 2}
        plan_run(recipe_list, stove, RunPlanTest.RECIPES, RunPlanTest.SETTINGS, account=FakeAccount(proficiency=proficiencies.get)).run(
            [PlanEntry(name, 1) for name in "甲乙丙"])
        self.assertEqual(stove.priors, [False, True, None])

    def test_the_account_record_is_read_once_and_only_what_it_holds_counts(self):
        from obsyc.agent.cooking.record import CookingRecordError
        from obsyc.agent.cooking.dish.l4.account import Account

        record = {"recipes": {"甲": {"state": "unlocked", "proficiency": 1},
                              "乙": {"state": "unlocked", "proficiency": None},
                              "丙": {"state": "locked", "proficiency": None},
                              "丁": {"state": "unlocked", "proficiency": True},
                              "戊": {"state": "unlocked", "proficiency": 3},
                              "庚": {"state": "unlocked", "proficiency": 0}}}
        recipe_list = SimpleNamespace(account_key=Mock(return_value="CN:123456789"))
        with patch("obsyc.agent.cooking.record.read_record", return_value=record) as read:
            account = Account(recipe_list)  # type: ignore[arg-type]
            self.assertEqual([account.proficiency(name) for name in "甲乙丙丁戊己庚"], [1, None, None, None, 3, None, 0])
            # 待掌握 (0) is unlocked but never cooked: it still needs exploring.
            self.assertEqual([account.learned(name) for name in "甲乙丙戊己庚"], [True, True, False, True, False, False])
        read.assert_called_once_with("CN:123456789")
        self.assertEqual(recipe_list.account_key.call_count, 2)  # no account of the client's: it has to read the same twice
        with patch("obsyc.agent.cooking.record.read_record", side_effect=CookingRecordError("x")):
            self.assertIsNone(Account(recipe_list).proficiency("甲"))  # type: ignore[arg-type]


class PlanParseTest(unittest.TestCase):
    RECIPES = Recipes({"菌菇汤": "simple", "天然沙拉": "simple", "海鲜饭": "banquet"})

    def test_text_and_list_plans(self):
        reading = parse_plan("菌菇汤*3，天然沙拉、 海鲜饭×120份; 不存在的菜, 菌菇汤", self.RECIPES, 5)
        self.assertEqual(reading.entries, [PlanEntry("菌菇汤", 3), PlanEntry("天然沙拉", 5), PlanEntry("海鲜饭", 120)])
        self.assertEqual(reading.unknown, ["不存在的菜"])
        reading = parse_plan([{"recipe": "天然沙拉", "portions": 5000}, {"recipe": "海鲜饭"}, {"x": 1}], self.RECIPES, 0)
        self.assertEqual(reading.entries, [PlanEntry("天然沙拉", 999), PlanEntry("海鲜饭", 0)])
        self.assertEqual(parse_plan("", self.RECIPES, 0), PlanReading())
        self.assertEqual(parse_plan(None, self.RECIPES, 0), PlanReading())

    def test_every_recipe_id_resolves_to_itself(self):
        recipes = Recipes.load()
        self.assertEqual(len(recipes.category), 165)
        self.assertTrue(all(recipes.resolve(name) == name for name in recipes.category))


class FakeRecipeList:
    task = property(lambda self: self)

    def __init__(self, missing=(), statuses=()):
        self.missing = dict(missing)  # what is said of a dish that is not found
        self.statuses = dict(statuses)  # and how it stands with one that is
        self.selected: list[str] = []
        self.entered = 0

    def enter_recipe_list(self):
        self.entered += 1
        return 8

    def select_dish(self, name, category, names, pending=False):
        self.selected.append(name)
        return self.missing.get(name, Whole(True))

    def status(self):
        return self.statuses.get(self.selected[-1], "cookable")

    def log(self, text):
        pass

    def account_key(self):
        return None


class FakeStove:
    task = property(lambda self: self)

    def __init__(self, runs):
        self.slots = SimpleNamespace(survey_selected=lambda choices, wanted, plain=(): {})
        self.runs = dict(runs)
        self.cooked: list[tuple[str, int]] = []
        self.current = ""
        self.stopped = False
        self.logs: list[str] = []

    def account_key(self):
        return None

    def cook(self, order, rules, *, stock, listener):
        self.cooked.append((self.current, order.max_portions))
        rounds, reason = self.runs.get(self.current, (order.max_portions, "portions_reached"))
        run = CookRun(rounds=rounds, stop_reason=reason, portions=rounds)
        listener.progress(run)
        return run

    def log(self, text):
        self.logs.append(text)

    @contextlib.contextmanager
    def overlay(self):
        yield lambda *args, **kwargs: None


def parts(recipe_list, stove, free=None):
    """What ``auto_cook_task`` takes (``wiring.cooking.Kitchen``), from test doubles."""
    return SimpleNamespace(recipe_list=recipe_list, stove=stove, free=free)


class SettingsTest(unittest.TestCase):
    def test_miracle_feast_screenshot_directory(self):
        with patch("obsyc.agent.runtime_paths.data_directory", return_value=ROOT):
            for value, folder in (("   ", "screenshots/cooking/miracle_feast"), (" photos/feasts ", "photos/feasts")):
                with self.subTest(value=value):
                    settings = settings_from({"auto_miracle_feast_screenshot": True, "miracle_feast_screenshot_dir": value})
                    self.assertEqual(settings.rules.screenshots, ROOT / folder)

    def test_star_limit_defaults_to_none_and_ignores_bad_values(self):
        self.assertEqual(settings_from({}).limits.max_stars, 3)
        self.assertEqual(settings_from({"max_stars": 1}).limits.max_stars, 1)
        self.assertEqual(settings_from({"max_stars": "2"}).limits.max_stars, 2)
        for bad in (0, 4, "x", None):
            self.assertEqual(settings_from({"max_stars": bad}).limits.max_stars, 3)


class RunPlanTest(unittest.TestCase):
    SETTINGS = Settings()
    RECIPES = Recipes({name: "simple" for name in "甲乙丙丁戊己"}, dish_quality={"甲": "normal"})

    def run_plan(self, plan, recipe_list, stove, settings=SETTINGS):
        original = recipe_list.select_dish

        def select(name, *of, **how):
            stove.current = name
            return original(name, *of, **how)

        recipe_list.select_dish = select
        return plan_run(recipe_list, stove, self.RECIPES, settings).run(plan)

    def test_overlay_keeps_per_dish_details_separate_from_the_log(self):
        from dataclasses import replace
        from obsyc.agent.cooking.text import CookingText

        text = CookingText({"甲": "Soup", "食材不足": "Low stock", "跳过": "Skipped"})
        result = self.run_plan([PlanEntry("甲", 3)], FakeRecipeList(statuses={"甲": "no_ingredients"}), FakeStove({}),
                               replace(self.SETTINGS, text=text))
        self.assertEqual(on_overlay(result, text), ["Soup · Low stock · Skipped"])
        self.assertEqual(logged(result), ["甲：食材不足，跳过"])

    def test_blocked_slots_use_the_locale_separator_and_sentence(self):
        from dataclasses import replace
        from obsyc.agent.cooking.text import CookingText

        plan = [PlanEntry("甲", 3, blocked=(0, 2))]
        shown = []
        result = plan_run(FakeRecipeList(), FakeStove({}), self.RECIPES, self.SETTINGS, shown.append).run(plan)
        self.assertEqual(shown[-1].splitlines()[-1], "第 1 格、第 3 格没有能用的食材，跳过")
        text = CookingText({"、": ", ", "第 {n} 格": "Slot {n}", "{slots}没有能用的食材，跳过": "Skipped: {slots}"})
        localized = self.run_plan(plan, FakeRecipeList(), FakeStove({}), replace(self.SETTINGS, text=text))
        self.assertEqual(on_overlay(localized, text), ["甲 · Skipped: Slot 1, Slot 3"])
        self.assertEqual(logged(localized), logged(result))

    def test_skips_what_cannot_be_cooked_and_cooks_the_rest(self):
        for missing in (Whole(False), Part(False, "没有翻到列表底部")):
            with self.subTest(missing=missing):
                recipe_list = FakeRecipeList({"乙": missing}, {"丙": "unlearned", "丁": "no_ingredients", "戊": "daily_full"})
                stove = FakeStove({"甲": (2, "ingredients_exhausted")})
                plan = [PlanEntry(name, 3) for name in "甲乙丙丁戊"]
                result = self.run_plan(plan, recipe_list, stove)
                self.assertEqual(stove.cooked, [("甲", 3), ("戊", 3)])
                self.assertEqual(result.rounds, 5)
                self.assertEqual(result.stop_reason, "")
                lines = "\n".join(logged(result))
                for text in ("乙：菜谱列表里没有找到", "丙：还没学会", "丁：食材不足", "戊：3 份"):
                    self.assertIn(text, lines)
        stove = FakeStove({})
        settings = Settings(CookRules(stop_when_daily_full=True))
        self.run_plan([PlanEntry("戊", 3)], FakeRecipeList(statuses={"戊": "daily_full"}), stove, settings)
        self.assertEqual(stove.cooked, [])

    def test_backpack_ends_the_plan_and_three_quality_stops_too(self):
        stove = FakeStove({"甲": (1, "backpack_full")})
        result = self.run_plan([PlanEntry("甲", 3), PlanEntry("乙", 3)], FakeRecipeList(), stove)
        self.assertEqual((result.stop_reason, [name for name, _ in stove.cooked]), ("backpack_full", ["甲"]))
        stove = FakeStove({name: (0, "purple_slot") for name in "甲乙丙丁"})
        result = self.run_plan([PlanEntry(name, 1) for name in "甲乙丙丁"], FakeRecipeList(), stove)
        self.assertEqual((result.stop_reason, len(stove.cooked)), ("purple_slot", 3))


class StopTest(unittest.TestCase):
    """A stop ends the task with ``TaskStopped`` and produces no result; L4 logs what was done first."""

    def test_the_cook_loop_raises_instead_of_returning_a_stop_reason(self):
        kitchen = CookWithChoicesTest().kitchen(20)
        macros = KitchenMacros(kitchen)
        original = kitchen.cook

        def cook_then_stop(batch):
            original(batch)
            kitchen.stopped = True

        kitchen.cook = cook_then_stop
        with self.assertRaises(TaskStopped):
            cook_with(macros, max_portions=10, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])

    def test_the_plan_keeps_what_was_done_and_the_task_logs_it_before_re_raising(self):
        names = list(Recipes.load().category)[:2]

        class RecipeList(FakeRecipeList):
            @contextlib.contextmanager
            def overlay(self):
                yield lambda *args, **kwargs: None

        class Stove(FakeStove):
            ready = True

            def cook(self, *args, **kwargs):
                run = super().cook(*args, **kwargs)
                self.stopped = True
                return run

        recipe_list, stove = RecipeList(), Stove({})
        original = recipe_list.select_dish

        def select(name, *of, **how):
            stove.current = name
            return original(name, *of, **how)

        recipe_list.select_dish = select
        with self.assertRaises(TaskStopped):
            auto_cook_task(parts(recipe_list, stove), {"plan": [{"recipe": name, "portions": 2} for name in names]})
        self.assertEqual([name for name, _ in stove.cooked], names[:1])
        self.assertIn("自动做菜已停止", stove.logs[-1])
        self.assertIn(f"{names[0]}：2 份", stove.logs[-1])

        stove = FakeStove({})
        stove.stopped = True
        plan = plan_run(FakeRecipeList(), stove, RunPlanTest.RECIPES, RunPlanTest.SETTINGS)
        with self.assertRaises(TaskStopped):
            plan.run([PlanEntry(names[0], 1)])
        self.assertEqual(logged(plan.result), [])


class TaskWiringTest(unittest.TestCase):
    def test_task_options_pipeline_and_i18n(self):
        tasks = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8"))
        options = tasks["option"]
        task = next(item for item in tasks["task"] if item["name"] == "auto_cook")
        self.assertNotIn("auto_cook_next", [item["name"] for item in tasks["task"]])  # merged into it
        self.assertEqual(task["entry"], "Obsyc_AutoCook")
        self.assertEqual(task["group"], ["periodic"])
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["Obsyc_AutoCook"]["custom_action"], "obsyc.next.auto_cook")

        def walk(name):
            yield name
            for case in options[name].get("cases", []):
                for child in case.get("option", []):
                    yield from walk(child)

        names = [child for name in task["option"] for child in walk(name)]
        self.assertTrue(all(name.startswith("AutoCook_") for name in names), names)
        for name in names:  # every override goes to the refactored node only
            option = options[name]
            for case in option.get("cases", []) + [option]:
                self.assertTrue(set(case.get("pipeline_override", {})) <= {"Obsyc_AutoCook"}, name)
        # The list's own settings, as on the workbench tab, show only with a recipe list.
        scope = {case["name"]: case.get("option", []) for case in options["AutoCook_Scope"]["cases"]}
        self.assertEqual(scope, {"selected": ["AutoCook_MaxRounds"],
                                 "plan": ["AutoCook_Plan", "AutoCook_MaxStars", "AutoCook_Reserve"]})
        stars = {case["name"]: case["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"]["max_stars"]
                 for case in options["AutoCook_MaxStars"]["cases"]}
        self.assertEqual((stars, options["AutoCook_MaxStars"]["default_case"]), ({"1": 1, "2": 2, "3": 3}, "3"))
        # The list and the reserve are edited like the workbench tab (pick, then enter numbers) and
        # saved as JSON text of the same shape the tab sends; the agent parses both the same way.
        for name, field, kind, empty in (("AutoCook_Plan", "plan", "cooking_plan", "[]"),
                                         ("AutoCook_Reserve", "reserve", "cooking_reserve", "{}")):
            with self.subTest(option=name):
                field_def, = options[name]["inputs"]
                self.assertEqual((field_def["name"], field_def["input_type"], field_def["default"],
                                  field_def["pipeline_type"]), (field, kind, empty, "string"))
                self.assertNotIn("placeholder", field_def)
                self.assertEqual(field_def["pattern_msg"], f"${'option.' + name}.error")
                override = options[name]["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"]
                self.assertEqual(override, {field: "{" + field + "}"})
        defaults = pipeline["Obsyc_AutoCook"]["custom_action_param"]
        self.assertEqual((defaults["max_stars"], defaults["reserve"], defaults["plan"]), (3, "", ""))
        # Every option and choice of the released task is still there under its own name, so what
        # users saved keeps its meaning.
        released = {"AutoCook_MaxQuality": ["white", "blue", "purple", "gold"], "AutoCook_MaxBatch": ["Yes", "No"],
                    "AutoCook_MaxRounds": ["unlimited", "5", "10", "20", "50", "custom"],
                    "AutoCook_MiracleFeastScreenshot": ["Yes", "No"], "AutoCook_MiracleFeastScreenshotMaskUid": ["Yes", "No"]}
        for name, cases in released.items():
            self.assertIn(name, names)
            self.assertLessEqual(set(cases), {case["name"] for case in options[name]["cases"]}, name)
        self.assertIn("AutoCook_CustomRounds", names)
        self.assertIn("AutoCook_MiracleFeastScreenshotDir", names)
        directory = options["AutoCook_MiracleFeastScreenshotDir"]["inputs"][0]
        self.assertEqual(directory["placeholder"], "screenshots/cooking/miracle_feast")
        self.assertEqual((options["AutoCook_Scope"]["default_case"], options["AutoCook_MaxRounds"]["default_case"]),
                         ("selected", "unlimited"))
        self.assertEqual((defaults["max_rounds"], defaults["max_portions"]), (0, 0))

        keys = set(re.findall(r'"\$([^"]+)"', json.dumps([task] + [options[name] for name in names], ensure_ascii=False)))
        for locale in ("zh_cn", "zh_tw", "en_us"):
            text = json.loads((ROOT / "resource" / "i18n" / f"{locale}.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(key for key in keys if key not in text), [], locale)

    def test_the_selected_dish_takes_its_own_portion_count(self):
        """做菜份数 is one way to set 制作上限, which shows only with the selected dish: it never
        meets a round limit or the list's own counts."""
        tasks = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8"))
        options = tasks["option"]
        option = options["AutoCook_SelectedPortions"]
        task = next(item for item in tasks["task"] if item["name"] == "auto_cook")
        self.assertNotIn("AutoCook_MaxRounds", task["option"])
        scope = {case["name"]: case.get("option", []) for case in options["AutoCook_Scope"]["cases"]}
        self.assertEqual([name for name, shown in scope.items() if "AutoCook_MaxRounds" in shown], ["selected"])
        limits = {case["name"]: case for case in options["AutoCook_MaxRounds"]["cases"]}
        self.assertEqual([name for name, case in limits.items() if "AutoCook_SelectedPortions" in case.get("option", [])],
                         ["portions"])
        self.assertEqual(limits["portions"]["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"],
                         {"max_rounds": 0})
        field, = option["inputs"]
        self.assertEqual((option["type"], field["name"], field["default"], field["pipeline_type"]),
                         ("input", "portions", "5", "int"))
        for value in ("1", "7", "999"):
            self.assertIsNotNone(re.fullmatch(field["verify"], value), value)
        for value in ("", "0", "01", "1000", "-1", "1.5", "x"):
            self.assertIsNone(re.fullmatch(field["verify"], value), value)
        self.assertEqual(option["pipeline_override"], {"Obsyc_AutoCook": {"custom_action_param": {
            "max_portions": "{portions}"}}})
        # Emptied, it must not go on with the default count.
        self.assertEqual((option["min_filled"], option["min_filled_msg"]), (1, field["pattern_msg"]))
        self.assertEqual(settings_from({"plan": "", "max_portions": 7}).max_portions, 7)
        self.assertEqual(settings_from({"plan": ""}).max_portions, 0)
        keys = set(re.findall(r'"\$([^"]+)"', json.dumps(option, ensure_ascii=False)))
        self.assertEqual(len(keys), 3)
        for locale in ("zh_cn", "zh_tw", "en_us", "ja_jp", "ko_kr", "vi_vn"):
            text = json.loads((ROOT / "resource" / "i18n" / f"{locale}.json").read_text(encoding="utf-8"))
            with self.subTest(locale=locale):
                self.assertEqual(sorted(key for key in keys if not text.get(key)), [])


if __name__ == "__main__":
    unittest.main()


class FakeKitchen:
    """The chosen slot's list as a small state machine. Stacks show what is owned (or, with
    ``remaining``, what no slot holds yet); a slot holds units from stacks; clicking a stack adds
    one to the slot whose list is open when some is not in a slot yet."""

    task = property(lambda self: self)

    SLOT, OTHER = (1204, 322), (1204, 414)
    PLUS = (645, 430)

    def __init__(self, stacks, slot, other=(), hide_badge=True, remaining=False):
        self.stacks = {center: list(info) for center, info in stacks.items()}  # name, stars, rank, owned
        self.slot, self.other = list(slot), list(other)
        self.hide_badge = hide_badge
        self.remaining = remaining
        self.active = self.slot  # the slot whose list is open
        self.open = False
        self.opened = 0
        self.popup_at = None
        self.cursor = None
        self.stopped = False
        self.ready = True
        self.clicks = []
        self.tab = 5  # the list opens on the tab used last (谷物, say)
        self.tab_trail = []
        self.tab_of = {"蓝带荷包鱼": 3, "鲑鱼": 3, "黄脚立": 3}  # 水生生物
        self.bar = 5  # the batch bar
        self.no_bar = False  # a dish below 掌握: no batch control, a cook makes 1
        self.starts = 0
        self.logs = []
        self.runs = []  # (point, times) of each run of "+"
        self.records = []  # (reason, details) of each failure record
        # The list in pages (``page_of``): a stack shows only on its own.
        self.page_of = {}
        self.greyed = None  # the first page of nothing but stacks the slot does not take
        self.pictures = {}  # what the slots showed on each picture taken, by its ``seq``
        self.stack_list = KitchenList(self, lambda: distinct(6 + math.ceil(self.last_page() * self.stack_list.game.stops / ROW_PITCH)),
                                      layout=SLOT_LIST, first=196, end=lambda: self.last_page() * self.stack_list.game.stops,
                                      inputs=lambda: len(self.clicks))
        self.stack_list.game.stops = 5 * ROW_PITCH  # px from one page to the next

    page = property(lambda self: round(self.stack_list.at / self.stack_list.game.stops))
    turns = property(lambda self: self.stack_list.turns)

    def last_page(self):
        return max(self.page_of.values(), default=0)

    def on_page(self, center):
        return self.page_of.get(center, 0) == self.page

    def now(self):
        return 0.0

    def free(self, center):
        return self.stacks[center][3] - self.slot.count(center) - self.other.count(center)

    # stove side
    def account_key(self):
        return None

    def observe(self):
        seen = Observation(np.zeros((720, 1280, 3), np.uint8))
        self.pictures[seen.seq] = {self.SLOT: self.slot[:1], self.OTHER: self.other[:1]}
        return seen

    def slots(self, observation, max_quality):
        """The slots with the cream edge: an empty one has it only while its list is open."""
        return SimpleNamespace(slots=[SimpleNamespace(center=center, rarity="normal")
                                      for center, units in ((self.SLOT, self.slot), (self.OTHER, self.other))
                                      if units or (self.open and units is self.active)],
                               allowed=True, blocked_reason="")

    def button(self, observation):
        return None if self.open else SimpleNamespace(enabled=True, dimmed=False, kind="start", click_point=(1154, 668))

    def warning(self, observation, *, structural=False):
        return None

    def holds(self):
        """Portions the slots allow: one unit from each slot per portion."""
        return min(len(self.slot), len(self.other)) if self.other else len(self.slot)

    def set_quantity(self, observation, button, target, **kwargs):
        from obsyc.agent.cooking.stove.l2.stove import Quantity
        if self.no_bar:
            return Quantity(observation, button, 0, None, 1, "none")
        self.bar = max(1, min(target, self.holds()))
        return Quantity(observation, button, 1, None, self.bar, "read")

    def quantity(self, observation, button):
        return None if self.no_bar else self.bar

    def batch(self, observation, button):
        from obsyc.agent.cooking.vision.batch import Batch
        return Batch("none", 1) if self.no_bar else Batch("read", self.bar)

    def current(self, observation):
        return True

    def start(self, observation, button):
        self.starts += 1
        return SENT

    def wait(self, seconds):
        pass

    def log(self, text):
        self.logs.append(text)

    # picker side
    def names(self):
        """Every ingredient picture's name (``IngredientPicker.names``)."""
        return tuple(dict.fromkeys(name for name, *_ in self.stacks.values()))

    def slot_icon(self, observation, center, candidates):
        from obsyc.agent.cooking.slots.l2.picker import SlotIcon
        if center in self.stacks:
            return SlotIcon(self.stacks[center][0], 0.9, 0.3)
        units = self.slot if center == self.SLOT else self.other
        return SlotIcon(self.stacks[units[0]][0] if units else None, 0.9 if units else 0.2, 0.3)

    def badged_icon(self, observation, center, candidates):
        return self.slot_icon(observation, center, candidates)

    def same_icon(self, before, after, center):
        was, now = (self.pictures.get(seen.seq, {}).get(center) for seen in (before, after))
        return was == now

    def slot_counts(self, observation, center):
        units = self.slot if center == self.SLOT else self.other
        if not units or self.no_bar:
            return None  # an empty slot shows no count, nor does any slot of a dish below 掌握
        return (len(units), min(len(self.slot), len(self.other)) if self.other else len(self.slot))

    def most(self):
        """Units a slot takes: a batch, 1 without the batch control."""
        return 1 if self.no_bar else 5

    def slot_empty(self, observation, center):
        return not (self.slot if center == self.SLOT else self.other)

    def empty_slots(self, observation, found=()):
        return [center for center in (self.SLOT, self.OTHER)
                if center not in found and self.slot_empty(observation, center)]

    def is_open(self, observation):
        return self.open

    def cells(self, observation, names, candidates=(), *, counts=False):
        from obsyc.agent.cooking.slots.l2.picker import ListCell

        def shown(center, owned):
            return self.free(center) if self.remaining and owned is not None else owned

        return [ListCell(name if name in names else None, rank, center, stars if name in names else 0,
                         shown(center, owned) if counts and name in names else None)
                for center, (name, stars, rank, owned) in self.stacks.items()
                if (self.tab == 0 or self.tab_of.get(name, 0) == self.tab) and self.on_page(center)]

    def uncover_badge(self, observation):
        self.cursor = None

    def badge_count(self, observation, minus):
        stack = minus[0] - 13, minus[1] + 24
        return self.slot.count(stack) + self.other.count(stack)

    def detail_stars(self, observation, name, candidates):
        return self.stacks[self.active[0]][1] if self.active else None

    def badges(self, observation):
        found = []
        for center in self.stacks:
            if not self.on_page(center):
                continue
            minus = (center[0] + 13, center[1] - 24)
            if (center in self.slot or center in self.other) and not (self.hide_badge and self.cursor == minus):
                found.append((minus, center))
        return found

    def popup(self, observation):
        from obsyc.agent.cooking.slots.l2.picker import PopupBar
        return PopupBar((424, 430), self.PLUS, None) if self.popup_at else None

    def past_all(self, observation, tab):
        return tab != 0 and self.greyed is not None and self.page >= self.greyed

    def show_tab(self, tab):
        if tab != self.tab:
            self.stack_list.game.renew()
        self.tab = tab
        self.tab_trail.append(tab)
        return True

    def diagnostic(self, reason, observation, details):
        self.problem = reason
        self.records.append((reason, details))

    def click_found(self, observation, locate, *, delay=0.18):
        point = locate(observation)
        return (NOT_SENT, None) if point is None else (self.click(observation, point, delay=delay), point)

    def click(self, observation, point, *, delay=0.18):
        self.clicks.append(point)
        self.cursor = point
        if point == (424, 430) and self.popup_at in self.active:
            # The quantity bar stops at one. Only the stack badge removes the last unit.
            if self.active.count(self.popup_at) > 1:
                self.active.remove(self.popup_at)
            return SENT
        if point in (self.SLOT, self.OTHER):
            self.open = True
            self.stack_list.game.renew()
            self.opened += 1
            self.active = self.slot if point == self.SLOT else self.other
            return SENT
        active = self.active
        for center in self.stacks:
            if point == (center[0] + 13, center[1] - 24):
                # The badge takes a unit out of the open slot, or else out of the other one.
                for units in (active, self.other if active is self.slot else self.slot):
                    if center in units:
                        units.remove(center)
                        return SENT
                # Once the badge disappears this point selects the ingredient again.
                point = center
            if point == center and self.free(center) > 0 and len(active) < self.most():
                active.append(center)
                self.popup_at = center
                return SENT
        if point == self.PLUS and self.popup_at and self.free(self.popup_at) > 0 and len(active) < self.most():
            active.append(self.popup_at)
        return SENT

    def press(self, observation, point, times, *, interval=0.12):
        """A run of clicks at one point (the bar's "+"), each as ``click``."""
        self.runs.append((point, times))
        for _ in range(times):
            self.click(observation, point)
        return SENT

    def back(self, observation, *, retry=False):
        self.open = False
        self.popup_at = None
        self.active = self.slot
        return SENT

    def cook(self, batch):
        """One round: the slots give ``batch`` units each, and the game refills them from the
        same stacks (it keeps the choice) as far as they go."""
        for units in (self.slot, self.other):
            used = units[:batch]
            for center in used:
                self.stacks[center][3] -= 1
            refill = []
            for center in units:
                if len(refill) < len(units) and self.free(center) + units.count(center) - refill.count(center) > 0:
                    refill.append(center)
            units[:] = refill


class RefillingKitchen(FakeKitchen):
    """``FakeKitchen`` whose slots are filled again as recordings of 80 rounds show it (2026-12-28):
    with the same ingredient, from its lowest star level whatever the slot held, the fullest stack
    first, then from anything else the slot takes (``takes``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.takes = {}

    def cells(self, *args, **kwargs):
        """A stack that is used up is no longer on the list."""
        return [cell for cell in super().cells(*args, **kwargs) if self.stacks[cell.center][3] != 0]

    def cook(self, batch):
        shown = [(units, center, self.stacks[units[0]][0] if units else None)
                 for units, center in ((self.slot, self.SLOT), (self.other, self.OTHER))]
        for units, _, _ in shown:
            for center in units[::-1][:batch]:  # which of a mixed slot go first is not known: here those it does not show
                self.stacks[center][3] -= 1
            units.clear()
        for units, center, name in shown:
            if name is None:
                continue
            for stack in sorted(self.stacks, key=lambda at: (self.stacks[at][0] != name, self.stacks[at][1],
                                                             -self.stacks[at][3])):
                if self.stacks[stack][0] in (name, *self.takes.get(center, ())):
                    units += [stack] * min(self.most() - len(units), self.free(stack))


def surveyed(macros, choices, names):
    """What the slot lists show of ``names``, which nothing hides."""
    readings = macros.slots.survey_selected(choices, names)
    assert all(isinstance(reading, Whole) for reading in readings.values()), readings
    return {name: reading.all for name, reading in readings.items()}


def prepare(macros, plan, want, max_rank=3, need=None, max_stars=3):
    """``SlotMacros.prepare`` for one slot of a round of its own; ``need`` is the portions its stock must hold."""
    plan.choice = held_to(plan.choice, max_rank, max_stars)
    return macros.prepare(plan, SlotNeed(want, portions=need), RoundBudget())


class KitchenMacros(StoveMacros):
    """The cook loop over ``FakeKitchen``: the real checks before each click, and a round cooks
    what the batch bar showed on the last picture before it."""

    def __init__(self, kitchen):
        super().__init__(kitchen, slots=SlotMacros(kitchen, kitchen))
        self.kitchen = kitchen
        self.batches = []

    def _round(self, cook, ready, command):
        self.batches.append(ready.batch)
        self.kitchen.cook(ready.batch)
        return cook.policy.cooked()


class ChooseIngredientTest(unittest.TestCase):
    CHOICE = slot_choice(0, "鲑鱼", ("蓝带荷包鱼", "鲑鱼", "黄脚立"),
                         (("蓝带荷包鱼", 3), ("鲑鱼", 3), ("黄脚立", 3)))
    BLUE, SALMON3, SALMON1, SALMON_GOLD, PERCH = (204, 196), (272, 196), (340, 196), (136, 265), (204, 265)

    def kitchen(self, salmon=(10, 10, 10), **kwargs):
        stacks = {self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON3: ("鲑鱼", 3, 0, salmon[0]),
                  self.SALMON1: ("鲑鱼", 1, 0, salmon[1]), self.SALMON_GOLD: ("鲑鱼", 0, 3, salmon[2]),
                  self.PERCH: ("黄脚立", 1, 0, 40)}
        return FakeKitchen(stacks, kwargs.pop("slot", [self.BLUE] * 5), kwargs.pop("other", [self.PERCH] * 5), **kwargs)

    def prepare(self, kitchen, want, need=None, max_rank=1, choice=None, max_stars=3):
        return prepare(SlotMacros(kitchen, kitchen), ChosenSlot(choice or self.CHOICE), want, max_rank, need, max_stars)

    def test_a_filled_slot_without_a_count_holds_one_only_without_the_batch_control(self):
        kitchen = self.kitchen(slot=[self.BLUE], other=[self.PERCH])
        kitchen.slot_counts = lambda observation, center: None
        macros = SlotMacros(kitchen, kitchen)
        placed, problem = prepare(macros, ChosenSlot(self.CHOICE), 1, 1)
        self.assertEqual((placed, kitchen.clicks), (0, []))  # a count that did not read: nothing is clicked
        self.assertIn("读不到第 1 个槽位的数量", problem)
        kitchen.no_bar = True
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 1, 1), (1, None))
        self.assertEqual((kitchen.slot, kitchen.other, kitchen.runs), ([self.SALMON1], [self.PERCH], []))

    def test_an_empty_slot_of_a_dish_without_the_batch_control_is_filled(self):
        kitchen = self.kitchen(slot=[], other=[self.PERCH])
        kitchen.no_bar = True
        self.assertEqual(self.prepare(kitchen, 1), (1, None))
        self.assertEqual(kitchen.slot, [self.SALMON1])

    def test_without_counts_a_badge_that_empties_another_slot_is_still_noticed(self):
        kitchen = self.kitchen(slot=[self.BLUE], other=[self.BLUE])
        kitchen.no_bar = True
        click = kitchen.click

        def click_other(observation, point, *, delay=0.18):
            if point == (self.BLUE[0] + 13, self.BLUE[1] - 24):
                kitchen.active = kitchen.other  # the badge gives back the other slot's unit
            return click(observation, point, delay=delay)

        kitchen.click = click_other
        choice = slot_choice(0, "鲑鱼", self.CHOICE.candidates)  # no tabs: 全部 is the only list walked
        placed, problem = prepare(SlotMacros(kitchen, kitchen), ChosenSlot(choice), 1, 1)
        self.assertEqual(placed, 0)
        self.assertIn("减少的是别的槽位", problem)

    def test_takes_the_game_choice_out_although_the_cursor_hides_its_badge(self):
        kitchen = self.kitchen()
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.clicks.count((self.BLUE[0] + 13, self.BLUE[1] - 24)), 5)
        self.assertFalse(kitchen.open)

    def test_emptying_two_piles_never_adds_the_first_one_back(self):
        second = (272, 265)
        for count in (2, None, 9):
            with self.subTest(first_badge=count):
                kitchen = self.kitchen(slot=[self.BLUE] * 2 + [second] * 3)
                kitchen.stacks[second] = ["蓝带荷包鱼", 1, 0, 4]
                kitchen.badge_count = lambda seen, point, first=count: first if point[0] == self.BLUE[0] + 13 else 3
                self.assertEqual(self.prepare(kitchen, 5), (5, None))
                self.assertEqual(kitchen.slot, [self.SALMON1] * 5)
                self.assertEqual(kitchen.other, [self.PERCH] * 5)

    def test_fewest_stars_within_the_quality_range_first(self):
        kitchen = self.kitchen()
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 3)  # not the gold 0-star stack, not the 3-star one
        self.assertEqual(kitchen.clicks.count(FakeKitchen.PLUS), 2)

    def test_a_short_stack_is_topped_up_from_the_next(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        self.assertEqual(self.prepare(kitchen, 4), (4, None))
        self.assertEqual(sorted(kitchen.slot), sorted([self.SALMON1] * 2 + [self.SALMON3] * 2))

    def paged(self, salmon_page=8, pages=10):
        """A long 水生生物 tab: the game's choice at the top, the 鲑鱼 stacks ``salmon_page`` pages
        down, the list ``pages`` pages long."""
        kitchen = self.kitchen()
        kitchen.page_of = {self.BLUE: 0, self.SALMON3: salmon_page, self.SALMON1: salmon_page,
                           self.SALMON_GOLD: salmon_page, self.PERCH: pages - 1}
        return kitchen

    def test_the_list_is_walked_once_and_each_stack_found_again_where_it_was_seen(self):
        kitchen = self.paged()
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 3)
        # Down to the first page past the 鲑鱼, back to the game's choice, back to the 鲑鱼. Walking
        # each step from the top took 9 + (1 + 0) + (1 + 8) = 19 page turns.
        self.assertEqual(kitchen.turns, ["down"] * 9 + ["seek", "seek"])
        self.assertTrue(any(text.startswith("选料「鲑鱼」：翻页 11 次") for text in kitchen.logs), kitchen.logs)

    def test_a_seek_that_lands_off_walks_on_or_starts_over(self):
        kitchen = self.paged()
        kitchen.stack_list.drift = -1  # a page too high: the next page down has it
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.turns[-3:], ["seek", "seek", "down"])
        kitchen = self.paged()
        kitchen.stack_list.drift = 1  # a page too low: nothing below has it, so from the top
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 3)
        self.assertIn("食材列表在记下的位置附近没找到，从顶上重新找。", kitchen.logs)
        self.assertEqual(kitchen.turns[-9:], ["top"] + ["down"] * 8)

    def test_a_stack_not_found_again_is_named_and_the_next_one_used(self):
        kitchen = self.paged()
        real = kitchen.cells
        calls = [0]

        def cells(observation, names, candidates=(), *, counts=False):
            found = real(observation, names, candidates, counts=counts)
            if kitchen.records or kitchen.clicks.count((self.BLUE[0] + 13, self.BLUE[1] - 24)) < 5:
                return found
            calls[0] += 1  # after the take-out the 1★ stack no longer reads
            return [cell for cell in found if cell.center != self.SALMON1]

        kitchen.cells = cells  # type: ignore[method-assign]
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.slot, [self.SALMON3] * 3)
        self.assertTrue(any("没再找到盘点时看到的「鲑鱼」1★ 那一格" in text for text in kitchen.logs), kitchen.logs)
        self.assertEqual(kitchen.records[-1][0], "指定食材：没再找到「鲑鱼」1★")

    def test_one_ingredient_can_span_an_unrelated_page(self):
        kitchen = self.paged(salmon_page=2, pages=6)
        kitchen.page_of[self.PERCH] = 3
        kitchen.page_of[self.SALMON1] = 4
        macros = SlotMacros(kitchen, kitchen)
        for count in (3, 5):
            self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), count, 1), (count, None))
            self.assertEqual(kitchen.slot, [self.SALMON1] * count)

    def test_a_later_survey_of_the_same_ingredient_starts_near_its_stacks(self):
        kitchen = self.paged()
        macros = SlotMacros(kitchen, kitchen)
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 3, 1), (3, None))
        kitchen.turns.clear()
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 5, 1), (5, None))
        # Two pages above the 鲑鱼, down past them; then their badges and the stack, on that page.
        self.assertEqual(kitchen.turns[:4], ["seek", "down", "down", "down"])
        self.assertNotIn("top", kitchen.turns)
        self.assertLessEqual(len(kitchen.turns), 6)

    def test_a_later_survey_at_the_end_of_the_list_is_not_walked_again(self):
        # Real run 2026-12-21: 遮目鱼 on the last page; the second slot read it, reached the end of
        # the list, took that for "not found" and walked all 8 pages again from the top (13 s).
        kitchen = self.paged(salmon_page=8, pages=9)
        kitchen.page_of[self.PERCH] = 7
        macros = SlotMacros(kitchen, kitchen)
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 3, 1), (3, None))
        kitchen.turns.clear()
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 5, 1), (5, None))
        self.assertNotIn("top", kitchen.turns)
        self.assertNotIn("食材列表在记下的位置附近没找到，从顶上重新找。", kitchen.logs)

    def test_one_picture_without_the_scroll_thumb_is_not_the_end_of_the_list(self):
        kitchen = self.paged()
        observe, pictures, hidden = kitchen.stack_list.observe, kitchen.stack_list.pictures, []

        def flicker():  # gone on the first look at page 5
            seen = observe()
            if kitchen.page == 5 and not hidden:
                hidden.append(seen)
                pictures[seen.seq] = dataclasses.replace(pictures[seen.seq], thumb=None)
            return seen

        kitchen.stack_list.observe = flicker  # type: ignore[method-assign]
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual((kitchen.slot, len(hidden)), ([self.SALMON1] * 3, 1))

    def test_a_star_level_missing_at_the_end_of_the_list_is_looked_for_from_the_top(self):
        kitchen = self.paged(salmon_page=8, pages=9)
        macros = SlotMacros(kitchen, kitchen)
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 3, 1), (3, None))
        kitchen.page_of[self.SALMON3] = 2  # sorted elsewhere since
        kitchen.turns.clear()
        kitchen.logs.clear()
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 5, 1), (5, None))
        self.assertIn("食材列表在记下的位置附近没找到，从顶上重新找。", kitchen.logs)

    def test_a_slot_above_the_quality_range_stops_and_keeps_its_picture(self):
        # Realtest 2026-12-19: 仅白色 with blue in a slot stopped, with nothing to look at after.
        kitchen = self.kitchen()

        def blue(observation, max_quality):
            return SimpleNamespace(slots=[SimpleNamespace(center=kitchen.SLOT, rarity="blue"),
                                          SimpleNamespace(center=kitchen.OTHER, rarity="normal")],
                                   allowed=False, blocked_reason="blue_slot")

        kitchen.slots = blue  # type: ignore[method-assign]
        run = cook_with(KitchenMacros(kitchen), max_portions=2, wait_for_menu=False)
        self.assertEqual((run.stop_reason, run.rounds), ("blue_slot", 0))
        reason, details = kitchen.records[-1]
        self.assertEqual(reason, "blue_slot")
        self.assertEqual(details["slots"], [(kitchen.SLOT, "blue"), (kitchen.OTHER, "normal")])
        self.assertIn("已保存失败现场", kitchen.logs[-1])

    def test_a_later_survey_that_starts_among_the_stacks_goes_back_to_the_top(self):
        kitchen = self.paged()
        macros = SlotMacros(kitchen, kitchen)
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 3, 1), (3, None))
        kitchen.turns.clear()
        kitchen.stack_list.drift = 2  # the seek lands on the 鲑鱼 page (the list still shows it): some may be above
        self.assertEqual(prepare(macros, ChosenSlot(self.CHOICE), 5, 1), (5, None))
        self.assertEqual(kitchen.turns[:2], ["seek", "top"])
        self.assertIn("食材列表在记下的位置附近没找到，从顶上重新找。", kitchen.logs)

    def test_stacks_with_the_same_stars_are_both_used(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        kitchen.stacks[(272, 265)] = ["鲑鱼", 1, 0, 10]
        self.assertEqual(self.prepare(kitchen, 4), (4, None))
        self.assertEqual(sorted(kitchen.slot), sorted([self.SALMON1] * 2 + [(272, 265)] * 2))

    def test_more_portions_than_the_stock_are_refused_before_touching_the_slot(self):
        kitchen = self.kitchen(salmon=(0, 3, 10))
        placed, problem = self.prepare(kitchen, 5, need=5)
        self.assertEqual(placed, 0)
        self.assertIn("只有 3 个", problem)
        self.assertEqual(kitchen.slot, [self.BLUE] * 5)  # the game's choice is left in place
        self.assertFalse(kitchen.open)

    def test_without_a_target_a_short_stock_cooks_what_fits(self):
        kitchen = self.kitchen(salmon=(0, 2, 10))
        self.assertEqual(self.prepare(kitchen, 5), (2, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 2)

    def test_missing_ingredient_is_reported_and_the_list_closed(self):
        kitchen = self.kitchen()
        for center in (self.SALMON3, self.SALMON1, self.SALMON_GOLD):
            del kitchen.stacks[center]
        placed, problem = self.prepare(kitchen, 3)
        self.assertIn("没有找到「鲑鱼」", problem)
        self.assertFalse(kitchen.open)

    def test_a_star_limit_leaves_higher_stars_out_of_the_stock_and_the_slot(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        self.assertEqual(self.prepare(kitchen, 4, max_stars=1), (2, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 2)

    def test_a_star_limit_refuses_portions_beyond_the_stock_within_it(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        placed, problem = self.prepare(kitchen, 4, need=4, max_stars=2)
        self.assertEqual(placed, 0)
        self.assertIn("品质和星级范围内只有 2 个", problem)
        self.assertEqual(kitchen.slot, [self.BLUE] * 5)

    def keep(self, count):
        """The old format: ``count`` of every star level together."""
        return slot_choice(0, "鲑鱼", self.CHOICE.candidates, self.CHOICE.tabs, Reserve(total=count))

    def test_a_reserve_counts_every_stack_and_caps_what_goes_in(self):
        # 12 within the range (1★ 2, 3★ 10) and 22 in all, the gold stack too: keeping 19 leaves 3.
        kitchen = self.kitchen(salmon=(10, 2, 10))
        self.assertEqual(self.prepare(kitchen, 5, choice=self.keep(19)), (3, None))
        self.assertEqual(sorted(kitchen.slot), sorted([self.SALMON1] * 2 + [self.SALMON3]))

    def test_a_reserve_refuses_portions_beyond_what_it_leaves(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        placed, problem = self.prepare(kitchen, 5, need=8, choice=self.keep(15))
        self.assertEqual(placed, 0)
        self.assertIn("共 22 个，要保留 15 个，只能用 7 个", problem)
        self.assertEqual(kitchen.slot, [self.BLUE] * 5)  # the game's choice is left in place
        self.assertEqual(self.prepare(self.kitchen(salmon=(10, 2, 10)), 5, need=7, choice=self.keep(15)),
                         (5, None))

    def test_a_reserve_that_leaves_the_range_whole_changes_nothing(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        placed, problem = self.prepare(kitchen, 5, need=13, choice=self.keep(5))
        self.assertIn("品质范围内只有 12 个", problem)

    def test_nothing_left_after_the_reserve(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        placed, problem = self.prepare(kitchen, 5, choice=self.keep(22))
        self.assertEqual(placed, 0)
        self.assertIn("要保留 22 个，没有可以用的了", problem)
        self.assertEqual(kitchen.slot, [self.BLUE] * 5)

    def test_a_reserve_needs_every_count_even_outside_the_range(self):
        kitchen = self.kitchen(salmon=(10, 2, 10))
        kitchen.stacks[self.SALMON_GOLD][3] = None  # the gold stack's count cannot be read
        placed, problem = self.prepare(kitchen, 3, choice=self.keep(1))
        self.assertEqual(placed, 0)
        self.assertIn("读不清「鲑鱼」每一格的库存数量", problem)
        self.assertEqual(self.prepare(kitchen, 3), (3, None))  # without a reserve the range is enough

    def test_only_above_the_quality_range(self):
        kitchen = self.kitchen()
        del kitchen.stacks[self.SALMON3], kitchen.stacks[self.SALMON1]
        self.assertIn("超出品质范围", self.prepare(kitchen, 3)[1])

    def test_works_under_the_ingredients_own_tab(self):
        kitchen = self.kitchen()
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.tab_trail, [3])

    def test_falls_back_to_all_when_its_tab_does_not_show_it(self):
        kitchen = self.kitchen()
        wrong = slot_choice(0, "鲑鱼", self.CHOICE.candidates, (("蓝带荷包鱼", 3), ("鲑鱼", 2)))
        self.assertEqual(self.prepare(kitchen, 3, choice=wrong), (3, None))
        self.assertEqual(kitchen.tab_trail, [2, 0, 3, 0])  # the game choice comes out under its tab

    def test_the_game_choice_is_taken_out_under_its_own_tab(self):
        kitchen = self.kitchen()
        kitchen.tab_of["鲑鱼"] = 6
        choice = slot_choice(0, "鲑鱼", self.CHOICE.candidates, (("蓝带荷包鱼", 3), ("鲑鱼", 6)))
        self.assertEqual(self.prepare(kitchen, 3, choice=choice), (3, None))
        self.assertEqual(kitchen.tab_trail, [6, 3, 6])
        self.assertEqual(kitchen.slot, [self.SALMON1] * 3)

    def test_an_empty_slot_is_filled(self):
        kitchen = self.kitchen(slot=[])
        self.assertEqual(self.prepare(kitchen, 2), (2, None))
        self.assertEqual(kitchen.slot, [self.SALMON1] * 2)

    def test_an_empty_slot_above_another_one_keeps_its_place(self):
        """The stove does not see an empty slot whose list is closed: a slot below it was taken for it
        (realtest 2026-12-28: 「没有找到第 2 个食材槽」 after a fill that failed)."""
        salmon, perch = self.CHOICE, slot_choice(1, "黄脚立", ("黄脚立",), (("黄脚立", 3),))
        for slot, other in (([], [self.PERCH] * 5), ([self.SALMON1] * 5, []), ([], [])):
            with self.subTest(slot=slot, other=other):
                kitchen = self.kitchen(slot=slot, other=other)
                macros = SlotMacros(kitchen, kitchen)
                for choice in (salmon, perch):
                    self.assertEqual(prepare(macros, ChosenSlot(choice), 5, 1), (5, None))
                self.assertEqual((kitchen.slot, kitchen.other), ([self.SALMON1] * 5, [self.PERCH] * 5))

    def test_a_list_that_moves_under_the_first_click_is_looked_at_again(self):
        """The list still glides a few pixels after the click on a badge (realtest 2026-12-28): the rest
        comes out on the same page, without a walk from the top."""
        kitchen = self.kitchen()
        kitchen.page_of = {self.PERCH: 1}  # a list with a second page
        click, moved = kitchen.click, (self.BLUE[0], self.BLUE[1] - 11)

        def gliding(observation, point, *, delay=0.18):
            sent = click(observation, point, delay=delay)
            if len(kitchen.slot) == 4 and self.BLUE in kitchen.stacks:
                kitchen.stacks[moved] = kitchen.stacks.pop(self.BLUE)
                kitchen.slot[:] = [moved] * 4
            return sent

        kitchen.click = gliding
        self.assertEqual(self.prepare(kitchen, 3), (3, None))
        self.assertEqual(kitchen.clicks.count((moved[0] + 13, moved[1] - 24)), 4)
        self.assertEqual((kitchen.slot, kitchen.turns.count("down")), ([self.SALMON1] * 3, 1))  # the survey's

    def test_a_slot_the_game_topped_up_with_other_fish_is_emptied_of_them_all(self):
        """The game had put four 红纹鳜 and one 云纹蛇鳝 into a slot, which showed the first (realtest 2026-12-28).
        With the four out the program went on looking for 红纹鳜, down to the end of the list and again from
        the top."""
        carp = (272, 265)
        for slot in ([self.BLUE] * 4 + [self.PERCH], [self.BLUE, self.PERCH, self.BLUE, carp, carp], [self.PERCH, self.SALMON1]):
            for page_of, tab_of in (({}, {}), ({self.PERCH: 4, carp: 2, self.SALMON_GOLD: 6}, {}), ({}, {"黄脚立": 5})):
                for other in ([self.PERCH] * 5, []):
                    with self.subTest(slot=slot, page_of=page_of, tab_of=tab_of, other=other):
                        kitchen = self.kitchen(slot=slot, other=other)
                        kitchen.stacks[carp] = ["鲫鱼", 1, 0, 9]
                        kitchen.page_of = page_of
                        kitchen.tab_of |= {"鲫鱼": 3} | tab_of
                        names = "蓝带荷包鱼", "鲑鱼", "黄脚立", "鲫鱼"
                        choice = slot_choice(0, "鲑鱼", names, tuple((name, kitchen.tab_of[name]) for name in names))
                        self.assertEqual(self.prepare(kitchen, 3, choice=choice), (3, None), kitchen.logs)
                        self.assertEqual((kitchen.slot, kitchen.other), ([self.SALMON1] * 3, other))
                        self.assertNotIn("食材列表在记下的位置附近没找到，从顶上重新找。", kitchen.logs)
                        said = [line for line in kitchen.logs if line.startswith("正在取出第 1 格的")]
                        self.assertEqual(said, [f"正在取出第 1 格的「{kitchen.stacks[center][0]}」。" for center, _ in groupby(slot)])

    def test_a_badge_that_cannot_be_read_surely_is_taken_for_the_likeliest(self):
        """银鱼 and a few others hardly differ from their twins in what the badge leaves of them."""
        for sure in (False, True):
            with self.subTest(sure=sure):
                kitchen = self.kitchen(slot=[self.BLUE] * 5, other=[self.PERCH] * 5)
                read = kitchen.slot_icon
                kitchen.badged_icon = lambda observation, center, candidates: dataclasses.replace(
                    read(observation, center, candidates), margin=0.3 if sure else 0.01)
                self.assertEqual(self.prepare(kitchen, 3), (3, None), kitchen.logs)
                self.assertEqual((kitchen.slot, kitchen.other), ([self.SALMON1] * 3, [self.PERCH] * 5))

    def test_a_slot_with_more_in_it_than_its_stack_has_left_is_filled_anew(self):
        """The round left two of the seven, and the game topped the slot up. It still shows the 鲑鱼."""
        kitchen = self.kitchen(salmon=(0, 7, 0))
        macros, plan = SlotMacros(kitchen, kitchen), ChosenSlot(self.CHOICE)
        self.assertEqual(prepare(macros, plan, 5, 1), (5, None))
        for left, slot in ((7, [self.SALMON1] * 5), (2, [self.SALMON1] * 2 + [self.BLUE] * 3)):
            kitchen.stacks[self.SALMON1][3] = plan.left = left
            kitchen.slot[:] = slot
            self.assertEqual(prepare(macros, plan, 2, 1), (2, None))
            self.assertEqual(kitchen.slot, [self.SALMON1] * (5 if left == 7 else 2))
        self.assertEqual(kitchen.opened, 2)  # nothing to do while the stack has all the slot holds

    def test_a_slot_that_keeps_its_fish_is_given_up_on(self):
        kitchen = self.kitchen(slot=[self.BLUE] * 4 + [self.PERCH])
        click = kitchen.click
        kitchen.click = lambda observation, point, *, delay=0.18: (  # the minus on 黄脚立 does nothing
            SENT if point == (self.PERCH[0] + 13, self.PERCH[1] - 24) else click(observation, point, delay=delay))
        self.assertEqual(self.prepare(kitchen, 3), (0, "没能把「黄脚立」从槽位里拿出来"))
        self.assertEqual(kitchen.slot, [self.PERCH])

    def test_the_greyed_end_of_a_tab_is_not_walked(self):
        """Behind the last fish the slot takes the list goes on for pages with those it does not (realtest
        2026-12-28). How 全部 sorts them is not known: it is still walked to its end."""
        for tabs, downs in ((self.CHOICE.tabs, 3), ((), 9)):
            with self.subTest(tabs=tabs):
                kitchen = self.paged(salmon_page=1)
                kitchen.greyed = 3
                self.assertEqual(self.prepare(kitchen, 3, choice=slot_choice(0, "鲑鱼", self.CHOICE.candidates, tabs)), (3, None))
                self.assertEqual((kitchen.slot, kitchen.turns.count("down")), ([self.SALMON1] * 3, downs))

    def test_the_slot_is_emptied_even_though_an_empty_slot_shows_no_count(self):
        kitchen = self.kitchen(slot=[self.BLUE] * 2)
        self.assertEqual(self.prepare(kitchen, 2), (2, None))
        self.assertNotIn(self.BLUE, kitchen.slot)

    def test_plus_goes_in_one_run_read_once_and_a_short_run_is_made_up(self):
        kitchen = self.kitchen(slot=[])
        self.assertEqual(self.prepare(kitchen, 4), (4, None))
        self.assertEqual(kitchen.runs, [(FakeKitchen.PLUS, 3)])  # the stack's click put in 1, "+" the other 3
        # The game drops a click of a run: the next run asks for what is still missing.
        kitchen = self.kitchen(slot=[])
        real, dropped = kitchen.press, [1]

        def press(observation, point, times, *, interval=0.12):
            short = times - dropped[0]
            dropped[0] = 0
            kitchen.runs.append(("asked", times))
            return real(observation, point, short, interval=interval)

        kitchen.press = press
        self.assertEqual(self.prepare(kitchen, 4), (4, None))
        self.assertEqual([times for label, times in kitchen.runs if label == "asked"], [3, 1])
        self.assertIn("选料连点「+」后槽位里是 3 个，要 4 个，补点第 2 轮。", kitchen.logs)

    def test_each_walk_of_the_list_waits_for_it_to_hold_still_first(self):
        kitchen = self.kitchen(slot=[])
        self.assertEqual(self.prepare(kitchen, 2), (2, None))
        self.assertGreaterEqual(kitchen.stack_list.settles, 2)  # the survey and the fill each walk the list


class CookWithChoicesTest(unittest.TestCase):
    BLUE, SALMON1, PERCH = ChooseIngredientTest.BLUE, ChooseIngredientTest.SALMON1, ChooseIngredientTest.PERCH

    def kitchen(self, salmon):
        return FakeKitchen({self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON1: ("鲑鱼", 1, 0, salmon),
                            self.PERCH: ("黄脚立", 1, 0, 40)}, [self.BLUE] * 5, [self.PERCH] * 5)

    def test_the_list_is_opened_once_while_the_stack_lasts_and_checked_before_each_start(self):
        kitchen = self.kitchen(20)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=12, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, run.portions, macros.batches), ("portions_reached", 12, [5, 5, 2]))
        self.assertEqual(kitchen.opened, 1)
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 8)

    def test_picker_failure_reports_the_active_slot_and_never_starts_cooking(self):
        from obsyc.agent.layers.l3.failure import MacroFailed
        kitchen = self.kitchen(20)
        stove = KitchenMacros(kitchen)
        stages = []
        with patch.object(stove.slots, "prepare", side_effect=MacroFailed("无法返回")):
            run = cook_with(stove, max_portions=2, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE],
                            stage=stages.append)
        self.assertEqual((run.stop_reason, run.rounds, kitchen.starts), ("ingredient_picker_failed", 0, 0))
        self.assertIn("第 1 格", stages[-1])
        self.assertIn("鲑鱼", stages[-1])
        self.assertIn("无法返回", run.note)

    def test_a_target_above_the_stock_is_refused(self):
        kitchen = self.kitchen(9)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=10, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))
        self.assertIn("只有 9 个", run.note)

    def test_without_a_target_it_cooks_the_stock_and_stops(self):
        kitchen = self.kitchen(7)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, macros.batches), ("ingredients_exhausted", [5, 2]))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 0)

    def test_a_star_limit_cooks_only_the_stock_within_it(self):
        kitchen = self.kitchen(20)
        kitchen.stacks[ChooseIngredientTest.SALMON3] = ["鲑鱼", 3, 0, 30]
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, max_stars=2, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, sum(macros.batches)), ("ingredients_exhausted", 20))
        self.assertEqual(kitchen.stacks[ChooseIngredientTest.SALMON3][3], 30)

    def test_without_a_target_it_cooks_down_to_the_reserve(self):
        kitchen = self.kitchen(20)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=[ChooseIngredientTest().keep(8)])
        self.assertEqual((run.stop_reason, macros.batches), ("ingredients_exhausted", [5, 5, 2]))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 8)

    def test_a_target_within_the_reserve_is_cooked_and_one_beyond_refused(self):
        kitchen = self.kitchen(20)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=10, wait_for_menu=False, choices=[ChooseIngredientTest().keep(10)])
        self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 10))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 10)
        macros = KitchenMacros(self.kitchen(20))
        run = cook_with(macros, max_portions=10, wait_for_menu=False, choices=[ChooseIngredientTest().keep(11)])
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))
        self.assertIn("要保留 11 个，只能用 9 个", run.note)

    def test_a_slot_that_no_longer_shows_the_choice_stops_the_dish(self):
        kitchen = self.kitchen(20)
        macros = KitchenMacros(kitchen)
        original = kitchen.cook

        def cook_and_swap(batch):
            original(batch)
            kitchen.slot[:] = [self.BLUE] * len(kitchen.slot)  # the game put its own choice back

        kitchen.cook = cook_and_swap
        slots = macros.slots
        assert slots is not None
        real, calls = slots.seen, [0]

        def seen(plan, observation):
            calls[0] += 1
            found = real(plan, observation)
            # From the second round on, the slot surely shows the game's own choice at the check.
            return found if calls[0] == 1 else dataclasses.replace(found, icon=SlotIcon("蓝带荷包鱼", 0.9, 0.3))

        slots.seen = seen  # type: ignore[method-assign]
        run = cook_with(macros, max_portions=10, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 1))
        self.assertEqual(calls[0], 2)  # surely another ingredient: no second look
        # The failure record keeps the picture with what each chosen slot was taken for.
        reason, details = kitchen.records[-1]
        self.assertEqual(reason, "开火前槽位里的食材和指定的不一致")
        self.assertEqual(details["slots"][0]["want"], "鲑鱼")
        self.assertEqual((details["slots"][0]["seen"], details["slots"][0]["sure"]), ("蓝带荷包鱼", True))
        self.assertTrue(any("第 1 格指定「鲑鱼」，认出的是「蓝带荷包鱼」" in text for text in kitchen.logs), kitchen.logs)

    def test_a_slot_icon_one_picture_cannot_tell_is_looked_at_again(self):
        """An unsure icon (the right name, not by enough) gets up to two more pictures; one that
        reads surely lets the round go, three unsure ones stop it with the failure record."""
        for unsure, stops in ((1, False), (3, True)):
            with self.subTest(unsure=unsure):
                kitchen = self.kitchen(20)
                macros = KitchenMacros(kitchen)
                slots = macros.slots
                assert slots is not None
                real, calls = slots.seen, [0]

                def seen(plan, observation, real=real, calls=calls, unsure=unsure):
                    calls[0] += 1
                    found = real(plan, observation)
                    blurry = SlotIcon("鲑鱼", 0.7, 0.03, ranking=(("鲑鱼", 0.7), ("黄脚立", 0.67)))
                    return dataclasses.replace(found, icon=blurry) if calls[0] <= unsure else found

                slots.seen = seen  # type: ignore[method-assign]
                run = cook_with(macros, max_portions=5, wait_for_menu=False, choices=[ChooseIngredientTest.CHOICE])
                if stops:
                    self.assertEqual((run.stop_reason, run.rounds, calls[0]), ("ingredient_choice_failed", 0, 3))
                    _, details = kitchen.records[-1]
                    self.assertEqual((details["slots"][0]["seen"], details["slots"][0]["sure"]), ("鲑鱼", False))
                    self.assertEqual((details["rechecks"], details["slots"][0]["ranking"]),
                                     (2, [("鲑鱼", 0.7), ("黄脚立", 0.67)]))
                    self.assertTrue(any("认不准（最像「鲑鱼」0.70、「黄脚立」0.67）" in text for text in kitchen.logs))
                else:
                    self.assertEqual((run.stop_reason, run.rounds), ("portions_reached", 1))
                    self.assertTrue(any("再看一帧确认（1/2）" in text for text in kitchen.logs), kitchen.logs)

    # One ingredient chosen for both slots: each portion takes one from each slot.
    def shared(self, salmon, keep=0, remaining=False):
        kitchen = FakeKitchen({self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON1: ("鲑鱼", 1, 0, salmon),
                               self.PERCH: ("黄脚立", 1, 0, 40)}, [self.BLUE] * 5, [self.PERCH] * 5,
                              remaining=remaining)
        base = ChooseIngredientTest.CHOICE
        reserve = keep if isinstance(keep, Reserve) else Reserve(total=keep)
        return kitchen, [slot_choice(index, "鲑鱼", base.candidates, base.tabs, reserve) for index in (0, 1)]

    def test_a_shared_ingredient_never_cooks_into_its_reserve(self):
        # 10 salmon, keep 6: 4 usable, so 2 portions (2 in each slot), not 4 from each.
        kitchen, choices = self.shared(10, keep=6)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, macros.batches), ("ingredients_exhausted", [2]))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 6)
        # The bar read 2 on the last picture before the one click, and 2 were counted once.
        self.assertEqual((kitchen.starts, run.portions, run.rounds), (1, 2, 1))

    def test_one_survey_and_no_unrelated_stack_click_for_two_fish_slots(self):
        kitchen, choices = self.shared(12, keep=2)
        kitchen.page_of = {self.BLUE: 0, self.SALMON1: 5, self.PERCH: 5}
        macros = KitchenMacros(kitchen)
        with patch.object(macros.slots._surveyor, "survey", wraps=macros.slots._surveyor.survey) as survey:
            run = cook_with(macros, max_portions=5, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, survey.call_count), ("portions_reached", 1))
        self.assertEqual(kitchen.turns.count("down"), 5)
        self.assertEqual(kitchen.turns.count("top"), 0)
        self.assertEqual([point for point in kitchen.clicks if point in kitchen.stacks], [self.SALMON1] * 2)

    def test_two_equal_stacks_survive_an_overlap_with_a_clipped_star(self):
        kitchen = FakeKitchen({
            (340, 475): ("鲑鱼", 3, 0, 10), (340, 164): ("鲑鱼", 2, 0, 10),
            (136, 545): ("鲑鱼", 2, 0, 48), (136, 234): ("鲑鱼", 2, 0, 48),
            (204, 545): ("鲑鱼", 1, 0, 43), (272, 545): ("鲑鱼", 1, 0, 43),
        }, [self.BLUE] * 5)
        kitchen.page_of = {(340, 164): 1, (136, 234): 1}
        kitchen.stack_list.game.stops = 311
        stocks = surveyed(KitchenMacros(kitchen), [ChooseIngredientTest.CHOICE], {"鲑鱼"})
        self.assertCountEqual(found(stocks["鲑鱼"]), [(3, 0, 10), (2, 0, 48), (1, 0, 43), (1, 0, 43)])

    def test_switching_fish_from_two_covered_stacks_keeps_the_reserve(self):
        for count, portions in ((4, 1), (9, 6)):
            with self.subTest(count=count):
                kitchen, choices = self.masked_shared()
                second = (272, 265)
                kitchen.stacks[self.SALMON1][3] = 7
                kitchen.stacks[second] = ["鲑鱼", 1, 0, count]
                kitchen.slot[:] = [self.SALMON1] * 5
                kitchen.other[:] = [second] * 3 + [self.SALMON1] * 2
                kitchen.hide_badge = False
                choices[0] = dataclasses.replace(choices[0], allowed=Limit("鲑鱼", Reserve(keep=(0, 10, 0, 0))))
                choices[1] = dataclasses.replace(choices[1], name="黄脚立")
                macros = KitchenMacros(kitchen)
                selected = surveyed(macros, choices, {"鲑鱼", "黄脚立"})
                self.assertCountEqual(found(selected["鲑鱼"]), [(1, 0, 7), (1, 0, count)])
                self.assertEqual((len(kitchen.slot), len(kitchen.other)), (5, 5))
                run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices, max_stars=1,
                                rotate=True, selected=selected)
                self.assertEqual(run.portions, portions, kitchen.logs)
                self.assertEqual(kitchen.stacks[self.SALMON1][3] + kitchen.stacks[second][3], 10)
                self.assertEqual(kitchen.stacks[self.PERCH][3], 40 - portions)

    def test_covered_stacks_are_checked_individually_before_adding_more(self):
        high, low = (204, 265), (272, 265)
        kitchen = FakeKitchen({high: ("鲑鱼", 2, 0, 9), low: ("鲑鱼", 1, 0, 7)}, [], [high] * 3 + [low] * 2)
        cells = kitchen.cells
        kitchen.cells = lambda *a, **kw: [dataclasses.replace(cell, stars=0) for cell in cells(*a, **kw)]
        kitchen.check_ingredient = lambda seen, name, stars, candidates: kitchen.stacks[kitchen.popup_at][1] == stars
        choice = dataclasses.replace(ChooseIngredientTest.CHOICE, require_stars=True)
        plan = ChosenSlot(choice, survey=survey("鲑鱼", (1, 0, 12), (2, 0, 9)))
        placed, error = prepare(SlotMacros(kitchen, kitchen), plan, 3, max_stars=1)
        self.assertEqual((placed, error), (3, None))
        self.assertEqual(kitchen.slot, [low] * 3)
        self.assertEqual(kitchen.other, [high] * 3 + [low] * 2)

    def test_automatic_refill_charges_the_stack_shown_by_the_new_badge(self):
        kitchen, choices = self.masked_shared()
        kitchen.stacks[self.SALMON1][3] = 10
        kitchen.slot[:] = kitchen.other[:] = [self.SALMON1] * 5
        large = (340, 265)
        kitchen.stacks[(136, 335)] = ["鲑鱼", 1, 0, 26]
        kitchen.stacks[large] = ["鲑鱼", 1, 0, 99]
        cook = kitchen.cook

        def refill(batch):
            cook(batch)
            if kitchen.starts == 1:
                kitchen.slot[:] = kitchen.other[:] = [large] * 5

        kitchen.cook = refill
        macros = KitchenMacros(kitchen)
        selected = surveyed(macros, choices, {"鲑鱼"})
        run = cook_with(macros, max_portions=10, wait_for_menu=False, choices=choices, selected=selected)
        self.assertEqual(run.portions, 10)
        self.assertCountEqual(found(selected["鲑鱼"]), [(1, 0, 26), (1, 0, 89)])

    def test_two_slots_draw_from_separate_stacks_until_the_shared_reserve(self):
        for second, portions in ((41, 37), (43, 38)):
            with self.subTest(second=second):
                kitchen, choices = self.masked_shared()
                kitchen.slot[:] = [self.SALMON1] * 5
                kitchen.stacks[self.SALMON1][3] = 43
                kitchen.stacks[(272, 265)] = ["鲑鱼", 1, 0, second]
                choices = [dataclasses.replace(c, allowed=Limit("鲑鱼", Reserve(keep=(0, 10, 0, 0)))) for c in choices]
                macros = KitchenMacros(kitchen)
                selected = surveyed(macros, choices, {"鲑鱼"})
                run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices, max_stars=1,
                                rotate=True, selected=selected)
                self.assertEqual(run.portions, portions)
                left = [n for name, _, _, n in kitchen.stacks.values() if name == "鲑鱼"]
                self.assertEqual(sum(left), 10)
                self.assertCountEqual([n for _, _, n in found(selected["鲑鱼"])], left)

    def test_alternating_refills_use_only_the_shared_level_and_charge_the_kept_slot_once(self):
        kitchen, choices = self.shared(52, keep=Reserve(keep=(0, 10, 10, 0)))
        other_level = (190, 322)
        kitchen.stacks[other_level] = ["鲑鱼", 2, 0, 80]
        cook = kitchen.cook

        def substitute(batch):
            cook(batch)
            if kitchen.starts == 2:
                kitchen.slot[:] = [self.BLUE] * 5
            if kitchen.starts == 3:
                kitchen.other[:] = [self.PERCH] * 5

        kitchen.cook = substitute
        macros = KitchenMacros(kitchen)
        with patch.object(macros.slots._surveyor, "survey", wraps=macros.slots._surveyor.survey) as survey:
            run = cook_with(macros, max_portions=21, wait_for_menu=False, choices=choices)
        self.assertEqual((run.portions, run.rounds), (21, 5), kitchen.logs)
        self.assertEqual(survey.call_count, 1)
        self.assertNotIn(other_level, kitchen.clicks)
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 10)
        self.assertEqual(kitchen.opened, 4)

    def test_masked_star_is_reread_in_place_without_trying_another_fish(self):
        kitchen, choices = self.shared(20)
        kitchen.slot[:] = [self.SALMON1] * 5
        choice = dataclasses.replace(choices[0], require_stars=True)
        cells = kitchen.cells

        def masked(*args, **kwargs):
            return [dataclasses.replace(cell, stars=0) if cell.name == "鲑鱼" and kitchen.slot else cell
                    for cell in cells(*args, **kwargs)]

        kitchen.cells = masked
        kitchen.detail_stars = Mock(return_value=1)
        kitchen.check_ingredient = Mock()
        self.assertEqual(prepare(SlotMacros(kitchen, kitchen), ChosenSlot(choice), 5), (5, None))
        self.assertEqual([point for point in kitchen.clicks if point in kitchen.stacks], [self.SALMON1] * 2)
        kitchen.detail_stars.assert_called_once()
        self.assertEqual(kitchen.turns, [])
        kitchen.check_ingredient.assert_not_called()

    def test_second_slot_checks_a_badged_stack_and_only_retracts_the_added_fish(self):
        from obsyc.agent.layers.l2.closed_loop import DetectionFailed
        for second in (True, False, DetectionFailed("详情显示 2★")):
            with self.subTest(second=second):
                kitchen, choices = self.shared(40)
                choices = [dataclasses.replace(c, require_stars=True) for c in choices]
                cells = kitchen.cells

                def masked(*args, **kwargs):
                    return [dataclasses.replace(cell, stars=0) if cell.name == "鲑鱼" and self.SALMON1 in kitchen.slot
                            else cell for cell in cells(*args, **kwargs)]

                kitchen.cells = masked
                kitchen.check_ingredient = Mock(side_effect=[second])
                run = cook_with(KitchenMacros(kitchen), max_portions=5, wait_for_menu=False, choices=choices)
                kitchen.check_ingredient.assert_called_once()
                if second is True:
                    self.assertEqual(run.portions, 5)
                else:
                    self.assertEqual((kitchen.starts, kitchen.slot, kitchen.other), (0, [self.SALMON1] * 5, []))
                    self.assertIn("已撤回", run.note)

    def masked_shared(self, *, remaining=False):
        kitchen, choices = self.shared(40, remaining=remaining)
        cells = kitchen.cells

        def masked(*args, **kwargs):
            return [dataclasses.replace(cell, stars=0)
                    if cell.name == "鲑鱼" and cell.stars == 1 and cell.center in kitchen.slot + kitchen.other else cell
                    for cell in cells(*args, **kwargs)]

        kitchen.cells = masked
        kitchen.detail_stars = Mock(return_value=1)
        kitchen.check_ingredient = Mock(return_value=True)
        return kitchen, [dataclasses.replace(c, require_stars=True) for c in choices]

    def test_second_slot_relocates_the_badge_after_a_seek_with_margin(self):
        kitchen, choices = self.masked_shared()
        kitchen.page_of = {self.SALMON1: 4}
        back_to = kitchen.stack_list.back_to
        moved = self.SALMON1[0], self.SALMON1[1] + 32

        def seek_with_margin(*args, **kwargs):
            seen = back_to(*args, **kwargs)
            if kitchen.active is kitchen.other and kitchen.page == 4 and self.SALMON1 in kitchen.stacks:
                # The second slot opens on page 0 to remove its old ingredient.
                # Seeking back lands 4 thumb pixels higher, shifting the icon and its badge.
                kitchen.stacks[moved] = kitchen.stacks.pop(self.SALMON1)
                kitchen.page_of[moved] = kitchen.page_of.pop(self.SALMON1)
                kitchen.slot[:] = [moved] * len(kitchen.slot)
            return seen

        kitchen.stack_list.back_to = seek_with_margin
        run = cook_with(KitchenMacros(kitchen), max_portions=5, wait_for_menu=False, choices=choices)
        self.assertEqual(run.portions, 5)
        self.assertIn(moved, kitchen.clicks)
        kitchen.check_ingredient.assert_called_once()

    def test_another_slots_badge_does_not_hide_the_lowest_level_in_a_short_batch(self):
        for want, own in ((1, self.BLUE), (1, self.SALMON1), (3, self.SALMON1), (4, self.SALMON1)):
            with self.subTest(want=want, own=own):
                kitchen, choices = self.masked_shared()
                kitchen.slot[:] = [own] * want
                kitchen.other[:] = [self.SALMON1] * want
                kitchen.stacks[ChooseIngredientTest.SALMON3] = ["鲑鱼", 3, 0, 30]
                self.assertEqual(prepare(SlotMacros(kitchen, kitchen), ChosenSlot(choices[0]), want), (want, None))
                self.assertEqual(kitchen.slot, [self.SALMON1] * want)
                self.assertEqual(kitchen.other, [self.SALMON1] * want)
                self.assertNotIn(ChooseIngredientTest.SALMON3, kitchen.clicks)
                kitchen.detail_stars.assert_called_once()
                kitchen.check_ingredient.assert_called_once()

    def test_unconfirmed_badge_retracts_the_probe_and_does_not_spend_a_higher_level(self):
        from obsyc.agent.layers.l2.closed_loop import DetectionFailed
        for result in (None, DetectionFailed("详情显示另一种食材")):
            with self.subTest(result=result):
                kitchen, choices = self.masked_shared()
                kitchen.other[:] = [self.SALMON1]
                kitchen.stacks[ChooseIngredientTest.SALMON3] = ["鲑鱼", 3, 0, 30]
                kitchen.detail_stars.side_effect = [result]
                plan = ChosenSlot(choices[0])
                units, problem = prepare(SlotMacros(kitchen, kitchen), plan, 1)
                self.assertEqual((units, kitchen.slot, kitchen.other), (0, [], [self.SALMON1]))
                self.assertIsNotNone(problem)
                self.assertIsNone(plan.survey)
                self.assertNotIn(ChooseIngredientTest.SALMON3, kitchen.clicks)

    def test_retaking_a_survey_replaces_the_old_count_of_a_readable_stack(self):
        kitchen, choices = self.masked_shared(remaining=True)
        high = ChooseIngredientTest.SALMON3
        kitchen.stacks[high] = ["鲑鱼", 3, 0, 12]
        kitchen.slot[:] = [high] * 3 + [self.SALMON1]
        plan = ChosenSlot(choices[0])
        self.assertEqual(prepare(SlotMacros(kitchen, kitchen), plan, 1), (1, None))
        self.assertCountEqual(found(plan.survey), [(1, 0, 40), (3, 0, 12)])
        self.assertEqual(plan.stock, 52)

    def test_ambiguous_badges_do_not_take_food_out_of_the_other_slot(self):
        kitchen, choices = self.masked_shared()
        high = ChooseIngredientTest.SALMON3
        kitchen.stacks[high] = ["鲑鱼", 3, 0, 12]
        kitchen.slot[:] = [high] * 3
        kitchen.other[:] = [self.SALMON1]
        units, problem = prepare(SlotMacros(kitchen, kitchen), ChosenSlot(choices[0]), 1)
        self.assertIn("无法确认该退回", problem)
        self.assertEqual((units, kitchen.slot, kitchen.other), (0, [high] * 3, [self.SALMON1]))

    def test_full_survey_evicts_missing_levels_only_from_the_scanned_tab(self):
        kitchen, choices = self.shared(40)
        kitchen.page_of = {self.SALMON1: 2, self.PERCH: 4}
        kitchen.tab = 3
        slots = SlotMacros(kitchen, kitchen)
        gone, kept, new = StackKey(0, 2, "鲑鱼"), StackKey(0, 1, "黄脚立"), StackKey(0, 1, "鲑鱼")
        slots._pages.hints.stacks.update({(3, gone): 181, (0, gone): 182, (3, kept): 183})
        self.assertEqual(slots._surveyor.survey(choices[0], 3), Whole(survey("鲑鱼", (1, 0, 40))))
        top = kitchen.stack_list.game.thumb(2 * kitchen.stack_list.game.stops)[0]  # of the page that shows it
        self.assertEqual(slots._pages.hints.stacks, {(3, new): top, (0, gone): 182, (3, kept): 183})

    def test_a_shared_ingredient_is_split_between_its_slots(self):
        # 4 salmon make 2 portions; the first slot must not take all 4 and leave the second empty.
        kitchen, choices = self.shared(4)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, macros.batches), ("ingredients_exhausted", [2]))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 0)

    def test_last_stack_is_split_even_when_the_second_slot_holds_all_of_it(self):
        kitchen, choices = self.shared(4, keep=Reserve(keep=(0, 0, 0, 10)))
        kitchen.stacks[ChooseIngredientTest.SALMON3] = ["鲑鱼", 3, 0, 10]
        kitchen.other[:] = [self.SALMON1] * 4
        macros = KitchenMacros(kitchen)
        selected = surveyed(macros, choices, {"鲑鱼"})
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices, selected=selected, rotate=True)
        self.assertEqual((run.portions, kitchen.stacks[self.SALMON1][3]), (2, 0))
        self.assertEqual(kitchen.stacks[ChooseIngredientTest.SALMON3][3], 10)

    def test_a_shared_ingredient_keeps_the_rounds_first_count_when_the_list_shows_what_is_left(self):
        # Some stacks show what no slot holds yet: after the first slot takes 4 of 8, the second
        # slot's list reads 4. The round goes by the 8 read first.
        kitchen, choices = self.shared(8, remaining=True)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, macros.batches), ("ingredients_exhausted", [4]))
        self.assertEqual(kitchen.stacks[self.SALMON1][3], 0)
        kitchen, choices = self.shared(8, remaining=True)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=4, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, run.portions, macros.batches), ("portions_reached", 4, [4]))
        kitchen, choices = self.shared(7, remaining=True)
        run = cook_with(KitchenMacros(kitchen), max_portions=4, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))
        self.assertIn("只有 7 个", run.note)


class RefilledByTheGameTest(unittest.TestCase):
    """What the game fills a slot with again after a round, and when its list has to be opened."""

    def test_a_round_is_taken_off_the_fullest_stack_of_the_level(self):
        # 彩石鳑鲏 on the recording: 11:08:39 and, 6 rounds of the game's own refill later, 11:09:30.
        fish, round_of = "彩石鳑鲏", Used("彩石鳑鲏", 2, 1, 5)
        reading = survey(fish, (3, 2, 11), (2, 2, 41), (1, 2, 35), (1, 2, 84), (1, 2, 84), (1, 2, 79))
        for _ in range(6):
            reading = reading.after(round_of)
        self.assertCountEqual(found(reading), [(3, 2, 11), (2, 2, 41), (1, 2, 35), (1, 2, 74), (1, 2, 74), (1, 2, 69)])
        # Less than a round in each: it goes on in the next.
        reading = survey(fish, (1, 2, 4), (1, 2, 4), (1, 2, 4), (2, 2, 41)).after(round_of)
        self.assertCountEqual(found(reading), [(1, 2, 3), (1, 2, 4), (2, 2, 41)])

    def cook(self, *salmon, other="黄脚立", portions=38, names=None, reserve=Reserve(), unread=None, read=False):
        """鲑鱼 in the first slot, from ``salmon`` stacks (stars, owned). The number of the 1★ ones does not
        read from round ``unread`` on. ``read``: the list is read before the cook, as for a plan."""
        fish = {(x, 196): ("鲑鱼", stars, 0, owned) for x, (stars, owned) in zip(COLUMN_X, salmon, strict=False)}
        perch = (204, 265)
        kitchen = RefillingKitchen({**fish, perch: ("黄脚立", 1, 0, 99)}, [next(iter(fish))] * 5, [perch] * 5)
        choice = dataclasses.replace(ChooseIngredientTest.CHOICE, allowed=Limit("鲑鱼", reserve))
        names = names or [choice.candidates] * 2
        kitchen.takes = dict(zip((kitchen.SLOT, kitchen.OTHER), names))
        choices = [choice]
        if other:
            choices.append(dataclasses.replace(choice, index=1, name=other,
                                               allowed=Limit(other, reserve if other == choice.name else Reserve())))
        if unread is not None:
            cells = kitchen.cells
            kitchen.cells = lambda *args, **kwargs: [
                dataclasses.replace(cell, count=None) if cell.name == "鲑鱼" and cell.stars == 1 and kitchen.starts >= unread
                else cell for cell in cells(*args, **kwargs)]
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=portions, wait_for_menu=False, choices=choices, slot_names=names,
                        selected=surveyed(macros, choices, {"鲑鱼"}) if read else None)
        self.assertEqual((run.stop_reason, run.portions), ("portions_reached", portions), kitchen.logs)
        self.logs = kitchen.logs
        self.fills = [sum(line == f"正在为第 {slot} 格选择「{name}」。" for line in kitchen.logs)
                      for slot, name in ((1, "鲑鱼"), (2, other))]
        return [owned for name, stars, _, owned in kitchen.stacks.values() if name == "鲑鱼"]

    def test_the_slot_is_let_be_from_stack_to_stack(self):
        left = self.cook((1, 13), (1, 11), (1, 19), (2, 30))
        self.assertEqual((sum(left[:3]), left[3]), (5, 30))
        self.assertEqual(self.fills, [1, 1])

    def test_the_level_running_out_is_filled_by_hand(self):
        """38 of 38: the last round needs 3, and the game has put 2★ ones on top of them."""
        self.assertEqual(self.cook((1, 13), (1, 6), (1, 19), (2, 30)), [0, 0, 0, 30])
        self.assertEqual(self.fills, [2, 1])

    def test_a_higher_level_is_filled_by_hand_every_round_while_there_is_a_lower_one(self):
        """花鳅 on the recording: 25 2★ ones were to be used, and 20 1★ ones went instead."""
        for reserve in (Reserve(stars=(2,)), Reserve(keep=(0, -1, 0, 0)), Reserve(keep=(0, 186, 0, 0))):
            with self.subTest(reserve=reserve):
                self.assertEqual(self.cook((3, 9), (2, 25), (1, 87), (1, 99), portions=25, reserve=reserve), [9, 0, 87, 99])
                self.assertEqual(self.fills, [5, 1])
                self.assertEqual(sum("游戏续料会先拿它们，所以每轮都要重新放一次 2★ 的" in line for line in self.logs), 1)
        self.assertEqual(self.cook((3, 9), (2, 25), portions=25, reserve=Reserve(stars=(2,))), [9, 0])
        self.assertEqual(self.fills, [1, 1])  # none lower: let be
        for lower in ((1, 87), (2, 25)):  # 3★ just the same, over 1★ and over 2★ ones
            with self.subTest(lower=lower):
                self.assertEqual(self.cook((3, 14), lower, portions=14, reserve=Reserve(stars=(3,))), [0, lower[1]])
                self.assertEqual(self.fills, [3, 1])

    def test_a_lower_level_is_there_whether_its_number_reads_or_not(self):
        for unread, read in ((0, False), (0, True), (2, False)):  # from the start, or in a later round only
            with self.subTest(unread=unread, read=read):
                self.assertEqual(self.cook((3, 9), (2, 25), (1, 87), (1, 99), portions=25, reserve=Reserve(stars=(2,)),
                                           unread=unread, read=read), [9, 0, 87, 99])
                self.assertEqual(self.fills, [5, 1])

    def test_a_level_that_runs_out_on_the_books_is_looked_for_again(self):
        """Nobody sees which units go from a slot that holds two star levels, so both are charged with them. With
        that the last 1★ one was off the reading made for the plan while it was still there: the 2★ ones passed
        for the lowest level, the slot was left to the game, and the one that was to be left went first."""
        for salmon, keep, left in ((((2, 60), (1, 3)), (0, 1, 0, 0), [32, 1]),
                                   (((3, 60), (1, 4), (2, 4)), (0, 1, 1, 0), [36, 1, 1])):
            with self.subTest(salmon=salmon):
                self.assertEqual(self.cook(*salmon, portions=30, reserve=Reserve(keep=keep), read=True), left)
                self.assertEqual(self.fills, [6, 1])

    def test_a_reading_says_how_much_there_is_at_least(self):
        for count in (None, 0):  # it did not read, or the list leaves out what a slot holds
            reading = survey("花鳅", (1, 2, count), (2, 2, 25)).after(Used("花鳅", 2, 2, 5))
            self.assertEqual((found(reading), refill.lowest(reading.stacks)), ([(1, 2, count), (2, 2, 20)], 1))
        stock, one_star = Ledger(), Used("花鳅", 2, 1, 5)
        stock.saw({"花鳅": survey("花鳅", (1, 2, 5), (1, 2, 5), (2, 2, 25))})
        stock.used(one_star)
        self.assertEqual(found(stock.shown("花鳅")), [(1, 2, 5), (2, 2, 25)])
        stock.used(one_star)  # the last 1★ ones as far as the books go: the list is read again
        self.assertIsNone(stock.shown("花鳅"))

    def test_a_reserve_of_the_lowest_level_is_not_touched_once_it_is_down_to_it(self):
        self.assertEqual(self.cook((1, 10), (2, 25), portions=20, reserve=Reserve(keep=(0, 4, 0, 0))), [4, 11])

    def test_two_slots_of_a_higher_level_leave_the_lower_one(self):
        self.assertEqual(self.cook((1, 40), (2, 26), other="鲑鱼", portions=13, reserve=Reserve(stars=(2,))), [40, 0])

    def test_a_slot_that_may_draw_on_it_too_keeps_to_one_stack(self):
        """The game may put 鲑鱼 into the second slot as well: then the count of the level says nothing."""
        self.assertEqual(sum(self.cook((1, 13), (1, 11), (1, 19), other="")), 43 - 38)
        self.assertGreater(self.fills[0], 1)
        names = [ChooseIngredientTest.CHOICE.candidates, ("黄脚立",)]  # one that does not take it is no matter
        self.assertEqual(sum(self.cook((1, 13), (1, 11), (1, 19), other="", names=names)), 43 - 38)
        self.assertEqual(self.fills[0], 1)


class LaterRoundsTest(unittest.TestCase):
    """Rounds after the first, when the slots already hold the chosen ingredient again (the game
    refills them from the same stacks). The list may show every unit of a stack, or only what no
    slot holds (``remaining``): either way the units in the slots must not be taken off twice."""

    BLUE, SALMON1, SALMON3, PERCH = (ChooseIngredientTest.BLUE, ChooseIngredientTest.SALMON1,
                                     ChooseIngredientTest.SALMON3, ChooseIngredientTest.PERCH)

    def shared(self, salmon, remaining, reserve=Reserve()):
        return CookWithChoicesTest().shared(salmon, keep=reserve, remaining=remaining)

    def test_two_slots_of_one_ingredient_cook_it_all(self):
        # 20 1★ salmon in both slots: 10 portions. Shown as what is left, the second round's list
        # read 0 (both slots refilled) and the dish stopped after 5.
        for remaining in (False, True):
            with self.subTest(remaining=remaining):
                kitchen, choices = self.shared(20, remaining)
                macros = KitchenMacros(kitchen)
                run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.portions, macros.batches), ("ingredients_exhausted", 10, [5, 5]))
                self.assertEqual(kitchen.stacks[self.SALMON1][3], 0)
                kitchen, choices = self.shared(20, remaining)
                run = cook_with(KitchenMacros(kitchen), max_portions=10, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 10))
                kitchen, choices = self.shared(20, remaining)
                run = cook_with(KitchenMacros(kitchen), max_portions=11, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))  # still refused

    def test_one_slot_with_a_target_up_to_its_stock(self):
        # 7 1★ and 10 3★: 17 portions. The second round's list leaves out the 2 1★ the slot holds.
        for remaining in (False, True):
            with self.subTest(remaining=remaining):
                kitchen = FakeKitchen({self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON1: ("鲑鱼", 1, 0, 7),
                                       self.SALMON3: ("鲑鱼", 3, 0, 10), self.PERCH: ("黄脚立", 1, 0, 40)},
                                      [self.BLUE] * 5, [self.PERCH] * 5, remaining=remaining)
                run = cook_with(KitchenMacros(kitchen), max_portions=17, wait_for_menu=False,
                                choices=[ChooseIngredientTest.CHOICE])
                self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 17))
                self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON3][3]), (0, 0))

    def test_a_reserve_per_star_level_holds_over_every_round(self):
        # 1★ 10 keeping 4, and 2★ 10, in both slots: 16 usable, 8 portions, 4 1★ left.
        reserve = Reserve((0, 4, 0, 0), (1, 2))
        for remaining in (False, True):
            with self.subTest(remaining=remaining):
                kitchen = StarReserveTest().kitchen(one=10, two=10, remaining=remaining)
                choices = [StarReserveTest().choice(reserve, index) for index in (0, 1)]
                run = cook_with(KitchenMacros(kitchen), max_portions=0, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.portions), ("ingredients_exhausted", 8))
                self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[StarReserveTest.SALMON2][3]), (4, 0))

    def test_an_old_reserve_holds_over_every_round(self):
        # 20 salmon keeping 6 of all stars together, in both slots: 7 portions, 6 left.
        for remaining in (False, True):
            with self.subTest(remaining=remaining):
                kitchen, choices = self.shared(20, remaining, Reserve(total=6))
                run = cook_with(KitchenMacros(kitchen), max_portions=0, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.portions), ("ingredients_exhausted", 7))
                self.assertEqual(kitchen.stacks[self.SALMON1][3], 6)


class DayKitchen(FakeKitchen):
    """``FakeKitchen`` with a 今日熟练度 for each dish, of whose portions the first ``lost`` do not count, and a batch
    bar that goes wrong once ``after`` rounds are cooked: "stuck" where it stands, "unread", or "gone" from a dish
    that the record has at 掌握. After ``times`` settings it works again. ``made`` is what each click of 开始烹饪
    made, by dish: as many as the bar stands at, whatever was read off it."""

    BLUE, SALMON, PERCH = ChooseIngredientTest.BLUE, ChooseIngredientTest.SALMON1, ChooseIngredientTest.PERCH

    def __init__(self, bad="", *, after=0, times=99, lost=1, salmon=7):
        stacks = {self.BLUE: ("蓝带荷包鱼", 1, 0, 40), self.SALMON: ("鲑鱼", 1, 0, salmon), self.PERCH: ("黄脚立", 1, 0, 60)}
        super().__init__({center: stack for center, stack in stacks.items() if stack[3]}, ())
        self.bad, self.after, self.times, self.lost = bad, after, times, lost
        self.made: list[list[int]] = []

    def select(self):
        """Another dish: the game puts its own choice into the slots."""
        self.made.append([])
        self.slot[:], self.other[:] = [self.BLUE] * self.most(), [self.PERCH] * self.most()

    @property
    def fault(self):
        return self.bad if self.times > 0 and sum(len(rounds) for rounds in self.made) >= self.after else ""

    no_bar = property(lambda self: self.fault == "gone", lambda self, value: None)

    def set_quantity(self, observation, button, target, **kwargs):
        from obsyc.agent.cooking.stove.l2.stove import Quantity
        fault = self.fault
        if fault not in ("stuck", "unread"):
            return super().set_quantity(observation, button, target, **kwargs)
        self.times -= 1
        shows = (self.bar, "read") if fault == "stuck" else (None, "unread")
        return Quantity(observation, button, 3, None, *shows)

    def maximize(self, observation, button, *, delay):
        return self.set_quantity(observation, button, 5)

    def batch(self, observation, button):
        from obsyc.agent.cooking.vision.batch import Batch
        return Batch("unread") if self.fault == "unread" else super().batch(observation, button)

    def dish_status(self, observation, button):
        return "daily_full" if sum(self.made[-1]) - self.lost >= 5 else "cookable"

    def cook(self, batch):
        made = 1 if self.no_bar else self.bar
        assert batch in (None, made), f"counted {batch}, made {made}"
        super().cook(made)
        self.made[-1].append(made)


class FillTheDayWithinALimitTest(unittest.TestCase):
    """Keep the daily cap and the reserve through a failed batch setting, then continue the plan."""

    RECIPES = Recipes({"甲": "simple", "乙": "simple"},
                      {"甲": [["蓝带荷包鱼", "鲑鱼"], ["黄脚立"]], "乙": [["蓝带荷包鱼"], ["黄脚立"]]},
                      dish_quality={"甲": "normal", "乙": "gold"})
    KEEP = {"鲑鱼": Reserve((0, 3, 0, 0))}  # 乙 has no slot for it
    LINE = "无法确认本轮份数，已停止这道菜"

    def cook(self, kitchen, *, stock=None, chosen=(), dishes="甲乙"):
        """The plan over ``kitchen``. ``stock``: 鲑鱼 is kept back, and 甲 may make so many portions of the 蓝带荷包鱼 that
        the game put in; ``chosen``: the ingredients for the first slot of 甲."""
        class RecipeList(FakeRecipeList):
            def select_dish(self, *args, **how):
                kitchen.select()
                return super().select_dish(*args, **how)

        choices = {"甲": (SlotPick(0, chosen),) if chosen else ()}
        settings = Settings(CookRules(stop_when_daily_full=True), limits=Limits({} if stock is None else self.KEEP))
        account = FakeAccount(count=lambda name, rank: stock, proficiency=lambda dish: 2)
        return plan_run(RecipeList(), KitchenMacros(kitchen), self.RECIPES, settings, account=account).run(
            [PlanEntry(dish, 0, choices.get(dish, ())) for dish in dishes])

    def test_a_reserve_holds_when_the_batch_fails_after_the_first_round(self):
        """5 of the 7 that 甲 may make are made, one of them did not count, and no batch can be had any more."""
        for bad in ("stuck", "unread", "gone"):
            with self.subTest(bad=bad):
                kitchen = DayKitchen(bad, after=1)
                result = self.cook(kitchen, stock=7)
                self.assertEqual((kitchen.made, result.endings), ([[5], []], ["batch_unsafe", "batch_unsafe"]))
                self.assertEqual(logged(result)[0], f"甲：5 份（1 轮），{self.LINE}")

    def test_what_was_made_still_counts_when_the_batch_fails_only_once(self):
        for bad in ("stuck", "unread"):
            with self.subTest(bad=bad):
                kitchen = DayKitchen(bad, after=1, times=1, lost=99)
                result = self.cook(kitchen, stock=7, dishes="甲")
                self.assertEqual((kitchen.made, result.endings), ([[5, 1, 1]], ["reserve_held"]))  # 7 in all, not 5 and 7 more

    def test_a_dish_with_chosen_ingredients_is_left_and_the_plan_goes_on(self):
        for bad, after, first in (("stuck", 0, [5]), ("stuck", 1, [5]), ("unread", 0, []), ("unread", 1, [5]),
                                  ("gone", 0, []), ("gone", 1, [5])):
            with self.subTest(bad=bad, after=after):
                kitchen = DayKitchen(bad, after=after)
                result = self.cook(kitchen, chosen=("鲑鱼",))
                self.assertEqual((kitchen.made[0], result.endings), (first, ["batch_unsafe", "batch_unsafe"]))
                self.assertEqual(kitchen.stacks[kitchen.SALMON][3], 7 - sum(first))
                self.assertIn(self.LINE, logged(result)[0])

    def test_a_stuck_bar_does_not_spend_a_full_batch_on_one_missing_portion(self):
        for how in ({"chosen": ("鲑鱼",)}, {"stock": 12}, {"stock": 10}):
            with self.subTest(how=how):
                kitchen = DayKitchen("stuck", salmon=20)
                result = self.cook(kitchen, dishes="甲", **how)
                self.assertEqual((kitchen.made, result.endings), ([[5]], ["batch_unsafe"]))

    def test_purple_in_a_list_keeps_making_singles_until_the_game_says_full(self):
        self.RECIPES = Recipes({"甲": "simple"}, self.RECIPES.slots, dish_quality={"甲": "purple"})
        kitchen = DayKitchen(lost=2)
        result = self.cook(kitchen, dishes="甲")
        self.assertEqual((kitchen.made, result.endings), ([[1] * 7], ["daily_proficiency_full"]))

    def test_missing_daily_message_does_not_end_the_plan(self):
        kitchen = DayKitchen(lost=99)
        result = self.cook(kitchen)
        self.assertEqual(kitchen.made, [[5] + [1] * 5, [3] + [1] * 5])
        self.assertEqual(result.endings, ["daily_unconfirmed"] * 2)

    def test_the_plan_tells_the_batch_and_not_an_ingredient_that_ran_out_before(self):
        result = self.cook(DayKitchen("unread", salmon=0), chosen=("鲑鱼", "蓝带荷包鱼"), dishes="甲")
        self.assertEqual(logged(result), [f"甲：0 轮，{self.LINE}"])


class StarReserveTest(unittest.TestCase):
    """A reserve per star level, and a star range of the ingredient's own, at the stove."""

    BLUE, SALMON1, SALMON2, SALMON3, PERCH = (ChooseIngredientTest.BLUE, ChooseIngredientTest.SALMON1, (272, 265),
                                              ChooseIngredientTest.SALMON3, ChooseIngredientTest.PERCH)

    def kitchen(self, one=10, two=0, three=0, **kwargs):
        stacks = {self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON1: ("鲑鱼", 1, 0, one),
                  self.SALMON2: ("鲑鱼", 2, 0, two), self.SALMON3: ("鲑鱼", 3, 0, three),
                  self.PERCH: ("黄脚立", 1, 0, 40)}
        return FakeKitchen(stacks, [self.BLUE] * 5, [self.PERCH] * 5, **kwargs)

    def choice(self, reserve, index=0):
        base = ChooseIngredientTest.CHOICE
        return slot_choice(index, "鲑鱼", base.candidates, base.tabs, reserve)

    def test_only_1_star_keeping_4_of_10_uses_6(self):
        kitchen = self.kitchen(one=10, three=10)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=[self.choice(Reserve((0, 4, 0, 0), (1,)))])
        self.assertEqual((run.stop_reason, sum(macros.batches)), ("ingredients_exhausted", 6))
        self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON3][3]), (4, 10))

    def test_a_reserve_of_another_level_does_not_touch_1_star_only(self):
        # However much of 2★ is kept, and however little there is of it, 1★ only still gives 6.
        for keep in (0, 50, 999):
            with self.subTest(keep=keep):
                kitchen = self.kitchen(one=10, two=3)
                macros = KitchenMacros(kitchen)
                run = cook_with(macros, max_portions=6, wait_for_menu=False,
                                choices=[self.choice(Reserve((0, 4, keep, 0), (1,)))])
                self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 6))
                self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON2][3]), (4, 3))

    def test_nothing_usable_stops_and_names_the_star_level(self):
        kitchen = self.kitchen(one=207, three=40)
        run = cook_with(KitchenMacros(kitchen), max_portions=0, wait_for_menu=False,
                        choices=[self.choice(Reserve((0, 300, 0, 0), (1,)))])
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))
        self.assertIn("「鲑鱼」只用 1★：1★ 共 207 个、留 300 个、可用 0 个，没有可以用的了", run.note)
        self.assertEqual(kitchen.slot, [self.BLUE] * 5)  # the game's choice is left in place
        # With a target the short level is named too.
        run = cook_with(KitchenMacros(self.kitchen(one=10, two=10)), max_portions=8, wait_for_menu=False,
                        choices=[self.choice(Reserve((0, 4, 9, 0), (1, 2)))])
        self.assertEqual((run.stop_reason, run.rounds), ("ingredient_choice_failed", 0))
        self.assertIn("只用 1★、2★：1★ 共 10 个、留 4 个、可用 6 个；2★ 共 10 个、留 9 个、可用 1 个，只能用 7 个", run.note)

    def test_each_level_fills_from_the_fewest_stars_up_to_its_reserve(self):
        # 1★ gives 6 above its reserve, then 2★ the rest; 3★ is outside the task's range of 2★ and below.
        kitchen = self.kitchen(one=10, two=10, three=10)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=10, max_stars=2, wait_for_menu=False, choices=[self.choice(Reserve((0, 4, 0, 0)))])
        self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 10))
        self.assertEqual([kitchen.stacks[center][3] for center in (self.SALMON1, self.SALMON2, self.SALMON3)], [4, 6, 10])

    def test_the_ingredients_own_range_replaces_the_tasks(self):
        kitchen = self.kitchen(one=10, three=10)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, max_stars=1, wait_for_menu=False, choices=[self.choice(Reserve(stars=(3,)))])
        self.assertEqual((run.stop_reason, sum(macros.batches)), ("ingredients_exhausted", 10))
        self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON3][3]), (10, 0))

    def test_slots_sharing_an_ingredient_never_take_the_same_units_of_a_level(self):
        # 1★ 10 keeping 4 and 2★ 10: 16 usable, 8 portions. A list that does not show what the first
        # slot took must not let the second slot take 1★ again: it gets the one 1★ left and 2★.
        reserve = Reserve((0, 4, 0, 0), (1, 2))
        choices = [self.choice(reserve, 0), self.choice(reserve, 1)]
        for remaining in (False, True):
            with self.subTest(remaining=remaining):
                kitchen = self.kitchen(one=10, two=10, remaining=remaining)
                run = cook_with(KitchenMacros(kitchen), max_portions=5, wait_for_menu=False, choices=choices)
                self.assertEqual((run.stop_reason, run.portions), ("portions_reached", 5))
                self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON2][3]), (4, 6))
        kitchen = self.kitchen(one=10, two=10)
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=0, wait_for_menu=False, choices=choices)
        self.assertEqual((run.stop_reason, run.portions, sum(macros.batches)), ("ingredients_exhausted", 8, 8))
        self.assertEqual((kitchen.stacks[self.SALMON1][3], kitchen.stacks[self.SALMON2][3]), (4, 0))

    def test_a_stack_without_stars_is_not_used_when_its_level_cannot_be_told(self):
        kitchen = self.kitchen(one=2)
        kitchen.stacks[(272, 265)] = ["鲑鱼", 0, 0, 10]  # no stars read
        placed, problem = prepare(SlotMacros(kitchen, kitchen), ChosenSlot(self.choice(Reserve((0, 1, 0, 0)))), 5)
        self.assertEqual((placed, problem), (1, None))
        self.assertEqual(kitchen.slot, [self.SALMON1])
        kitchen = self.kitchen(one=2)
        kitchen.stacks[(272, 265)] = ["鲑鱼", 0, 0, 10]
        self.assertEqual(prepare(SlotMacros(kitchen, kitchen), ChosenSlot(self.choice(Reserve(total=1))), 5), (5, None))

    def test_a_count_the_reserve_of_a_level_needs_must_read(self):
        kitchen = self.kitchen(one=10, two=10)
        kitchen.stacks[ChooseIngredientTest.SALMON_GOLD] = ["鲑鱼", 2, 3, None]  # a 2★ gold stack, count unread
        macros = SlotMacros(kitchen, kitchen)
        placed, problem = prepare(macros, ChosenSlot(self.choice(Reserve((0, 0, 1, 0)))), 5, 1)
        self.assertEqual(placed, 0)
        self.assertIn("读不清「鲑鱼」2★ 每一格的库存数量，无法核对这一级要保留的 1 个", problem)
        # Only 1★ is kept: the 2★ count is not needed.
        self.assertEqual(prepare(macros, ChosenSlot(self.choice(Reserve((0, 1, 0, 0)))), 5, 1), (5, None))


class PickerStockTaskTest(unittest.TestCase):
    """The account receives a fresh survey once, then each completed round."""

    def setUp(self):
        import tempfile
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("obsyc.agent.shared.account_files._root", return_value=self.root))
        self.grass, self.tilapia = (204, 196), (272, 196)
        self.screen = FakeKitchen({self.grass: ("草鱼", 1, 0, 44), self.tilapia: ("罗非鱼", 1, 0, 20)},
                                  [self.grass] * 5, [self.tilapia] * 5)
        self.screen.tab_of.update({"草鱼": 3, "罗非鱼": 3})

    def task(self, portions):
        stove = KitchenMacros(self.screen)
        params = {"plan": [{"recipe": "时鱼汤", "portions": portions, "materials": ["41002", "41002"]}],
                  "max_stars": 1, "max_quality": "white", "reserve": {"41002": {"keep": {"1": 10}}}}
        with patch.object(stove.task, "overlay", create=True, return_value=contextlib.nullcontext(lambda _: None)), \
                patch("obsyc.agent.telemetry.record_task_metrics"):
            return auto_cook_task(parts(FakeRecipeList(), stove), params)

    def test_known_recipe_requires_an_unambiguous_slot_count_before_cooking(self):
        for rows, starts in (((2, 3, 2, 2), 1), ((2, 3, 3, 3), 0), ((2, 1, 1, 1), 0)):
            with self.subTest(rows=rows):
                screen = ChooseIngredientTest().kitchen()
                normal = screen.slots(screen.observe(), "white")
                extra = SimpleNamespace(center=(1204, 238), rarity="normal")
                readings = iter(rows)

                def slots(observation, max_quality):
                    count = next(readings, rows[-1])
                    found = [extra, *normal.slots] if count == 3 else normal.slots[:count]
                    return SimpleNamespace(slots=found, allowed=True, blocked_reason="")

                screen.slots = slots
                run = cook_with(KitchenMacros(screen), max_portions=5, wait_for_menu=False,
                                                slot_names=[screen.names(), screen.names()])
                self.assertEqual(screen.starts, starts, screen.logs)
                self.assertEqual(run.portions, starts * 5)

    def test_shared_slots_do_not_count_the_survey_twice(self):
        from obsyc.agent.cooking.record import read_record
        from tests.backpack_file import put_stock
        put_stock("default", {"41002": [3, 4, 7], "30161": [9]}, root=self.root)
        self.assertTrue(self.task(17), self.screen.logs)
        self.assertEqual(self.screen.starts, 4)
        record = read_record("default", root=self.root)
        self.assertEqual(record["inventory"]["items"], {"41002": [10, 4, 7], "30161": [9]})

    def test_covered_stack_counts_towards_inventory_only_when_its_stars_are_known(self):
        from obsyc.agent.cooking.record import read_record
        from tests.backpack_file import put_stock
        from obsyc.agent.cooking.dish.l4.account import Account
        choices = [choices_at_stove.slot_choice(Recipes.load(), "时鱼汤", index, "草鱼", Limit("草鱼"), ("罗非鱼",)) for index in (0, 1)]
        for units in (5, 3):
            with self.subTest(units=units):
                put_stock("default", {"41019": [81, 3, 7]}, root=self.root)
                spare = (340, 196)
                screen = FakeKitchen({self.grass: ("草鱼", 1, 0, 33), self.tilapia: ("罗非鱼", 1, 0, 99),
                                      spare: ("罗非鱼", 1, 0, 76)}, [self.grass] * 5, [self.tilapia] * units)
                screen.tab_of.update({"草鱼": 3, "罗非鱼": 3})
                screen.page_of[spare] = 2
                cells = screen.cells

                def covered(*args, **kwargs):
                    return [dataclasses.replace(cell, stars=0) if cell.center == self.tilapia else cell
                            for cell in cells(*args, **kwargs)]

                screen.cells = covered
                readings = SlotMacros(screen, screen).survey_selected(choices, {"草鱼", "罗非鱼"})
                Account(FakeRecipeList()).update_stock(readings, screen.log)
                inventory = read_record("default", root=self.root)["inventory"]["items"]
                self.assertEqual(inventory["41019"], [175 if units == 5 else 81, 3, 7])
                self.assertEqual(screen.other, [self.tilapia] * units)

    def test_partial_slot_cannot_hide_stock_from_cooking_or_inventory(self):
        from obsyc.agent.cooking.record import read_record

        screen = self.screen
        screen.slot[:] = [self.grass] * 3
        screen.stacks[(340, 196)] = ["草鱼", 1, 0, 12]
        screen.page_of[self.grass] = 4  # the visible stack alone must not end the next survey
        cells = screen.cells

        def covered(*args, **kwargs):
            return [dataclasses.replace(cell, stars=0) if cell.center == self.grass and self.grass in screen.slot
                    else cell for cell in cells(*args, **kwargs)]

        screen.cells = covered
        screen.check_ingredient = lambda seen, name, stars, candidates: screen.stacks[screen.popup_at][:2] == [name, stars]
        self.assertTrue(self.task(5), screen.logs)
        self.assertEqual(read_record("default", root=self.root)["inventory"]["items"]["41002"], [46, 0, 0])

    def test_no_inventory_yet_is_seeded_before_a_round_is_deducted(self):
        from obsyc.agent.cooking.record import read_record
        self.assertTrue(self.task(5), self.screen.logs)
        inv = read_record("default", root=self.root)["inventory"]
        self.assertEqual(inv["coverage"], "partial")
        self.assertEqual(inv["items"], {"41002": [34, 0, 0]})
        self.assertEqual(inv["unread_levels"], {"41002": [2, 3]})
        self.assertNotIn("unresolved", inv)

    def test_a_run_leaves_every_record_alone_when_nobody_knows_whose_game_it_is(self):
        """It cooks all the same, and as many as the record that it goes by allows."""
        from obsyc.agent.cooking.record import read_record
        from tests.backpack_file import put_stock
        accounts = ("CN:100000001", "CN:200000002")
        for key in accounts:
            put_stock(key, {"41002": [44, 0, 0]}, root=self.root)
        self.assertTrue(self.task(30), self.screen.logs)
        self.assertEqual([read_record(key, root=self.root)["inventory"]["items"]["41002"] for key in accounts], [[44, 0, 0]] * 2)
        self.assertEqual((self.screen.starts, self.screen.logs[-1]), (4, "没有读到游戏右下角的 UID，这里有几个账号，说不准是谁的：这次用掉的食材没有从库存里扣，可以重新扫描库存。"))

    def test_failed_inventory_write_does_not_report_a_deduction(self):
        from obsyc.agent.cooking.record import CookingRecordError

        with patch("obsyc.agent.cooking.record.merge_inventory_levels", side_effect=CookingRecordError("disk full")):
            self.assertTrue(self.task(5), self.screen.logs)
        self.assertTrue(any("未能写入" in text for text in self.screen.logs))
        self.assertFalse(any("库存记录已扣掉" in text for text in self.screen.logs))


class PlanChoicesTest(unittest.TestCase):
    def test_material_ids_become_the_ingredients_of_a_slot(self):
        recipes = Recipes.load()
        slots = recipes.slots["时鱼汤"]
        fish = next(mid for mid, name in recipes.materials.items() if name == slots[0][0])
        entries = parse_plan([{"recipe": "时鱼汤", "portions": 7, "materials": [fish, None]},
                              {"recipe": "天然沙拉", "portions": 2, "materials": ["999999"]}], recipes, 0).entries
        self.assertEqual(entries[0].choices, (SlotPick(0, (slots[0][0],)),))
        accepts, allowed = tuple(dict.fromkeys(slots[0])), Limit(slots[0][0])
        choice = choices_at_stove.slot_choice(recipes, "时鱼汤", 0, slots[0][0], allowed)
        self.assertEqual(choice, SlotChoice(0, slots[0][0], accepts, allowed, tuple((name, recipes.tab(name)) for name in accepts),
                                            require_stars=True))
        self.assertEqual(choice.tab(slots[0][0]), 3)  # 水生生物
        self.assertEqual(entries[1].choices, ())
        self.assertEqual((entries[0].unknown, entries[1].unknown), ((), (0,)))

    def test_the_workbench_reserve_goes_by_material_id(self):
        recipes = Recipes.load()
        fish = next(mid for mid, name in recipes.materials.items() if name == "鲑鱼")
        keep, notes = parse_reserve({fish: 6, "香菇": "3", "平菇": 0, "999999": 2, "x": "y"}, recipes)
        self.assertEqual(keep, {"鲑鱼": Reserve(total=6), "香菇": Reserve(total=3)})
        self.assertEqual(notes, ["单独保留里有 2 种食材认不出，已忽略"])


class OptionValueTest(unittest.TestCase):
    """The task options' JSON text: the same list and mapping the workbench tab sends."""

    @classmethod
    def setUpClass(cls):
        cls.recipes = Recipes.load()
        cls.ids = {name: mid for mid, name in cls.recipes.materials.items()}

    def plan(self):
        soup = self.recipes.slots["时鱼汤"]
        return [{"recipe": "时鱼汤", "portions": 8, "materials": [self.ids[soup[0][0]], None]},
                {"recipe": "菌菇汤", "portions": 0, "materials": [None, None], "target": "unlock"},
                {"recipe": "天然沙拉", "portions": 3, "materials": []}]

    def test_json_text_reads_as_the_workbench_list(self):
        reserve = {self.ids["鲑鱼"]: 10, self.ids["香菇"]: 0}
        keep, keep_notes = parse_reserve(json.dumps(reserve), self.recipes)
        self.assertEqual((keep, keep_notes), parse_reserve(reserve, self.recipes))
        self.assertEqual(keep, {"鲑鱼": Reserve(total=10)})  # 0 keeps nothing
        limits = Limits(keep)
        reading = parse_plan(json.dumps(self.plan(), ensure_ascii=False), self.recipes, 0, limits)
        self.assertEqual((reading, reading.notes), (parse_plan(self.plan(), self.recipes, 0, limits), []))
        self.assertEqual([(entry.recipe, entry.portions, entry.unlock, len(entry.choices)) for entry in reading.entries],
                         [("时鱼汤", 8, False, 1), ("菌菇汤", 0, True, 0), ("天然沙拉", 3, False, 0)])

    def test_empty_and_unreadable_values(self):
        self.assertEqual(parse_plan("[]", self.recipes, 0), PlanReading())
        self.assertEqual(parse_plan(" ", self.recipes, 0), PlanReading())
        self.assertEqual(parse_reserve("{}", self.recipes), ({}, []))
        for raw in ('[{"recipe": "时鱼汤"', '{"recipe": "时鱼汤"}'):
            self.assertEqual(parse_plan(raw, self.recipes, 0), PlanReading(notes=["菜谱清单的内容读不出来，已忽略"]))
        for raw in ("{", "[]"):
            self.assertEqual(parse_reserve(raw, self.recipes), ({}, ["「单独保留」的内容读不出来，已忽略"]))

    def test_an_unreadable_list_cooks_nothing(self):
        stove = FakeStove({})
        with patch("obsyc.agent.cooking.plans.l4.auto_cook.run_single") as single:
            self.assertFalse(auto_cook_task(parts(FakeRecipeList(), stove), {"plan": '[{"recipe": '}))
        single.assert_not_called()
        self.assertEqual((stove.cooked, stove.logs), ([], ["菜谱清单的内容读不出来，没有做菜。请在任务选项里清空菜谱清单后重新添加。"]))

    def run_task(self, params):
        """``auto_cook_task`` with nothing cooked: which of the two runs it would start."""
        class RecipeList(FakeRecipeList):
            @contextlib.contextmanager
            def overlay(self):
                yield lambda *args, **kwargs: None

        class Stove(FakeStove):
            ready = True

        stove = Stove({})
        with patch("obsyc.agent.cooking.plans.l4.auto_cook.run_single",
                   return_value=CookRun(stop_reason="ingredients_exhausted")) as single, \
                patch.object(PlanRun, "run", autospec=True, side_effect=lambda run, plan: run.result) as plan, \
                patch("obsyc.agent.telemetry.record_task_metrics"):
            done = auto_cook_task(parts(RecipeList(), stove), params)
        return done, single.called, plan.called, stove.logs

    def test_an_unreadable_reserve_cooks_nothing(self):
        plan = json.dumps(self.plan(), ensure_ascii=False)
        for reserve in ("{", '{"x": 1', "[]", '[{"a": 1}]', 7, "鲑鱼 五个", "鲑鱼*5，香菇"):
            for raw_plan in (plan, ""):
                with self.subTest(reserve=reserve, plan=bool(raw_plan)):
                    done, single, planned, logs = self.run_task({"plan": raw_plan, "reserve": reserve})
                    self.assertEqual((done, single, planned), (False, False, False))
                    self.assertTrue(any("没有做菜" in text for text in logs), logs)
        for reserve in ("", "{}", None, "鲑鱼*5", {self.ids["鲑鱼"]: 2, "999999": 1}):
            with self.subTest(reserve=reserve):
                self.assertEqual(self.run_task({"plan": plan, "reserve": reserve})[:3], (True, False, True))

    def test_a_list_with_nothing_to_cook_never_cooks_the_selected_dish(self):
        for raw in ('[{"recipe": "不存在的菜", "portions": 3}]', '[{"x": 1}]', [{"recipe": "不存在的菜"}],
                    "不存在的菜*3", "，，"):
            with self.subTest(plan=raw):
                done, single, planned, logs = self.run_task({"plan": raw})
                self.assertEqual((done, single, planned), (False, False, False))
                self.assertIn("菜谱清单里没有能做的菜，没有做菜。请检查清单里的菜名。", logs)
        for raw in (None, "", "  ", "[]", []):
            with self.subTest(plan=raw):
                self.assertEqual(self.run_task({"plan": raw})[:3], (True, True, False))

    def task_params(self, plan):
        """What the pipeline hands over from the task flow: the node's defaults with each option's
        override filled in, the list and the reserve as JSON text."""
        tasks = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        values = {"plan": json.dumps(plan, ensure_ascii=False),
                  "reserve": json.dumps({self.ids["鲑鱼"]: {"stars": [1], "keep": {"1": 4, "2": 0}}})}
        params = dict(pipeline["Obsyc_AutoCook"]["custom_action_param"])
        scope = next(case for case in tasks["option"]["AutoCook_Scope"]["cases"] if case["name"] == "plan")
        params.update(scope["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"])
        for name in scope["option"]:
            option = tasks["option"][name]
            override = (option.get("pipeline_override") or next(
                case for case in option["cases"] if case["name"] == option["default_case"])["pipeline_override"])
            for key, value in override["Obsyc_AutoCook"]["custom_action_param"].items():
                params[key] = values[key] if value == "{" + key + "}" else value
        return params

    def run_flow(self, params):
        class RecipeList(FakeRecipeList):
            @contextlib.contextmanager
            def overlay(self):
                yield lambda *args, **kwargs: None

        class Stove(FakeStove):
            ready = True

        seen: dict = {}

        class Run(PlanRun):
            def __init__(self, task, listed, cooks, settings, show, account):
                super().__init__(task, listed, cooks, settings, show, account)
                seen.update(unlocker=cooks.explorer, keep=settings.limits.keep)

            def run(self, plan):
                seen.update(plan=plan)
                return self.result

        stove = Stove({})
        with patch("obsyc.agent.cooking.plans.l4.plan_run.PlanRun", Run), \
                patch("obsyc.agent.cooking.plans.l4.auto_cook.run_single") as single, \
                patch("obsyc.agent.cooking.plans.l4.places.Explorer", return_value=self.unlocker), \
                patch("obsyc.agent.telemetry.record_task_metrics"):
            done = auto_cook_task(parts(RecipeList(), stove, object()), params)
        return done, seen, single, stove

    unlocker = object()

    def test_the_task_options_reach_the_agent_without_old_explore_only_entries(self):
        done, seen, _, stove = self.run_flow(self.task_params(self.plan()))
        self.assertTrue(done)
        # 菌菇汤 is an old 「只解锁」 entry (0 portions): this version explores only from the 自动探索 tab.
        self.assertEqual([(entry.recipe, entry.unlock) for entry in seen["plan"]], [("时鱼汤", False), ("天然沙拉", False)])
        self.assertIsNone(seen["unlocker"])
        self.assertTrue(any("旧版「只解锁」" in line and "菌菇汤" in line for line in stove.logs))
        self.assertEqual(seen["keep"], {"鲑鱼": Reserve((0, 4, 0, 0), (1,))})

    def test_an_explore_run_explores(self):
        params = {**self.task_params(self.plan()), "explore": True}
        done, seen, _, _ = self.run_flow(params)
        self.assertTrue(done)
        self.assertEqual([(entry.recipe, entry.unlock) for entry in seen["plan"]],
                         [("时鱼汤", False), ("菌菇汤", True), ("天然沙拉", False)])
        self.assertIs(seen["unlocker"], self.unlocker)

    def test_old_entries_alone_cook_nothing_not_even_the_selected_dish(self):
        old = [{"recipe": "菌菇汤", "portions": 0, "materials": [None, None], "target": "unlock"}]
        done, seen, single, stove = self.run_flow(self.task_params(old))
        self.assertEqual((done, seen, single.call_count), (False, {}, 0))
        self.assertIn("菜谱清单里没有能做的菜，没有做菜。请在任务选项里重新选菜。", stove.logs)
        # One with portions is cooked without exploring, as the editors show it.
        cooked = [{"recipe": "菌菇汤", "portions": 2, "materials": [None, None], "target": "unlock"}]
        done, seen, _, _ = self.run_flow(self.task_params(cooked))
        self.assertEqual([(entry.recipe, entry.portions, entry.unlock) for entry in seen["plan"]], [("菌菇汤", 2, False)])


class ReserveFormatTest(unittest.TestCase):
    """The reserve per ingredient and star level, as the workbench and the task option send it."""

    @classmethod
    def setUpClass(cls):
        cls.recipes = Recipes.load()
        cls.ids = {name: mid for mid, name in cls.recipes.materials.items()}

    def test_per_star_level_with_a_star_range_of_its_own(self):
        raw = {self.ids["青鱼"]: {"stars": [1], "keep": {"1": 4, "2": 0, "3": 6}},
               self.ids["鲑鱼"]: {"keep": {"2": 3}},  # no range of its own: the task's
               self.ids["苹果"]: {"keep": {"0": 5}},  # no star levels: kept under "0"
               self.ids["草鱼"]: {"stars": [2, 1, 2]}}
        keep, notes = parse_reserve(raw, self.recipes)
        self.assertEqual(keep, {"青鱼": Reserve((0, 4, 0, 6), (1,)), "鲑鱼": Reserve((0, 0, 3, 0)),
                                "苹果": Reserve((5, 0, 0, 0)), "草鱼": Reserve(stars=(1, 2))})
        self.assertEqual(notes, [])
        self.assertEqual(parse_reserve(json.dumps(raw), self.recipes), (keep, notes))  # the option's JSON text

    def test_nothing_to_honour_is_left_out(self):
        keep, notes = parse_reserve({self.ids["青鱼"]: {"keep": {"1": 0}}, self.ids["鲑鱼"]: {},
                                     self.ids["苹果"]: {"keep": {}}, self.ids["草鱼"]: 0}, self.recipes)
        self.assertEqual((keep, notes), ({}, []))

    def test_the_old_format_still_reads_as_every_level_together(self):
        keep, notes = parse_reserve(json.dumps({self.ids["青鱼"]: 300, self.ids["鲑鱼"]: {"keep": {"1": 2}}}),
                                    self.recipes)
        self.assertEqual(keep, {"青鱼": Reserve(total=300), "鲑鱼": Reserve((0, 2, 0, 0))})

    def test_the_chosen_slots_log_their_reserve_per_star_level(self):
        limits = Limits({"青鱼": Reserve((0, 4, 0, 0), (1,))})
        entries = parse_plan([{"recipe": "时鱼汤", "portions": 2, "materials": [self.ids["青鱼"], None]}],
                             self.recipes, 0, limits).entries
        stove = FakeStove({})
        stove.current = "时鱼汤"
        recipes = Recipes({"时鱼汤": "simple"}, {"时鱼汤": [["青鱼"], ["葱"]]})
        plan_run(FakeRecipeList(), stove, recipes, Settings(limits=limits)).run(entries)
        self.assertIn("「时鱼汤」指定食材：第 1 格用青鱼（只用 1★，1★ 留 4 个）", stove.logs)


class PlanTextTest(unittest.TestCase):
    """The task option's plan text: dishes, portions, and the ingredients in brackets."""

    @classmethod
    def setUpClass(cls):
        cls.recipes = Recipes.load()

    def parse(self, text):
        reading = parse_plan(text, self.recipes, 5)
        return {entry.recipe: (entry.portions, [(pick.index, *pick.names) for pick in entry.choices])
                for entry in reading.entries}, reading.unknown, reading.notes

    def test_ingredients_go_to_the_first_free_slot_that_takes_them(self):
        plan, unknown, notes = self.parse("菌菇汤*12（香菇，平菇），天然沙拉（香菇）、时鱼汤（自动，鲑鱼）*7；乡蔬小麦面")
        self.assertEqual(plan, {
            "菌菇汤": (12, [(0, "香菇"), (1, "平菇")]),
            "天然沙拉": (5, [(1, "香菇")]),  # the first slot takes fruit and flowers only
            "时鱼汤": (7, [(1, "鲑鱼")]),  # 自动 keeps the first slot for the game
            "乡蔬小麦面": (5, []),
        })
        self.assertEqual((unknown, notes), ([], []))

    def test_a_slot_number_pins_an_ingredient_first(self):
        plan, _, notes = self.parse("时鱼汤(鲑鱼, 1:草鱼)，菌菇汤【第2格=平菇】")
        self.assertEqual(plan["时鱼汤"], (5, [(0, "草鱼"), (1, "鲑鱼")]))
        self.assertEqual(plan["菌菇汤"], (5, [(1, "平菇")]))
        self.assertEqual(notes, [])

    def test_traditional_glyphs_and_the_reserve(self):
        keep, notes = parse_reserve("鮭魚*10，香菇 3、草魚：2", self.recipes)
        self.assertEqual((keep, notes), ({"鲑鱼": Reserve(total=10), "香菇": Reserve(total=3), "草鱼": Reserve(total=2)}, []))
        plan, _, _ = self.parse("時魚湯（鮭魚），菌菇湯*2（香菇）")
        self.assertEqual(plan, {"时鱼汤": (5, [(0, "鲑鱼")]), "菌菇汤": (2, [(0, "香菇")])})

    def test_every_item_that_cannot_be_read_is_named(self):
        plan, unknown, notes = self.parse(
            "天然沙拉（苹果，3:李子，鲑鱼，1:李子，苹果果），不存在的菜（香菇），菌菇汤*2，菌菇汤*9（香菇）\n"
            "时鱼汤（鲑鱼，鲑鱼，鲑鱼")
        self.assertEqual(plan["天然沙拉"], (5, [(0, "李子")]))
        self.assertEqual(plan["菌菇汤"], (2, []))
        self.assertEqual(plan["时鱼汤"], (5, [(0, "鲑鱼"), (1, "鲑鱼")]))
        self.assertEqual(unknown, ["不存在的菜（香菇）"])
        for text in ("只有 2 个槽位，括号里的「3:李子」已忽略",
                     "能放「苹果」的槽位都已经指定了，括号里的「苹果」已忽略",
                     "没有能放「鲑鱼」的槽位，括号里的「鲑鱼」已忽略",
                     "括号里的「苹果果」不是食材名",
                     "「菌菇汤」出现了不止一次，只按第一次写的做，「菌菇汤*9（香菇）」已忽略",
                     "「时鱼汤（鲑鱼，鲑鱼，鲑鱼」少了右括号",
                     "「时鱼汤」能放「鲑鱼」的槽位都已经指定了"):
            with self.subTest(text=text):
                self.assertTrue(any(text in note for note in notes), notes)

    def test_reserve_text_that_cannot_be_read_is_named(self):
        keep, notes = parse_reserve("鲑鱼x1000，平菇，不存在8，香菇*0", self.recipes)
        self.assertEqual(keep, {"鲑鱼": Reserve(total=999)})
        self.assertEqual(notes, ["单独保留里的「平菇」没写保留几个，已忽略", "单独保留里的「不存在8」认不出是哪种食材，已忽略"])
        self.assertEqual(parse_reserve(None, self.recipes), ({}, []))

    def test_the_log_says_where_a_reserve_does_not_reach(self):
        logs: list[str] = []
        keep = {"鲑鱼": Reserve((0, 4, 0, 6), (1,)), "香菇": Reserve((2, 0, 0, 0)), "青鱼": Reserve(total=3)}
        log_reserve(logs.append, Limits(keep), parse_plan("时鱼汤（鲑鱼）", self.recipes, 0).entries)
        self.assertIn("鲑鱼：只用 1★，1★ 留 4 个、3★ 留 6 个；香菇：留 2 个；青鱼：所有星级合计留 3 个", logs[0])
        self.assertIn("「青鱼」的保留数量是旧格式", logs[1])
        self.assertIn("「香菇」、「青鱼」没有在清单里指定给槽位", logs[2])


class PickerDetectorsTest(unittest.TestCase):
    """The picker's detectors on drawn stand-ins for the recorded screens."""

    ICONS = ROOT / "resource" / "data" / "cuisine_ingredient_icons.npz"

    class Ops:
        stopped = False

        def __init__(self, text):
            self.text = text

        def read(self, image, roi, **kwargs):
            return [TextHit(self.text, 0.9)] if self.text else []

    def picker(self, text=""):
        from obsyc.agent.cooking.slots.l2.picker import IngredientPicker
        from obsyc.agent.cooking.ingredient_pictures import ingredient_pictures
        return IngredientPicker(self.Ops(text), None, ingredient_pictures(self.ICONS))  # type: ignore[arg-type]

    def test_delayed_picker_return_does_not_send_an_extra_escape(self):
        screen = FakeKitchen({}, [])
        screen.back = Mock(return_value=SENT)
        screen.is_open = Mock(side_effect=[True, True, True, True, False, False])
        screen.button = Mock(return_value=object())
        SlotMacros(screen, screen)._pages.close()
        screen.back.assert_called_once()

    def test_stack_badge_requires_one_integer(self):
        frame = Observation(np.zeros((720, 1280, 3), np.uint8))
        for text, expected in (("１０", 10), ("5", 5), ("5/5", None), ("", None), ("0", None)):
            self.assertEqual(self.picker(text).badge_count(frame, (150, 360)), expected)

    def test_still_open_picker_retries_only_once_then_refuses_to_start(self):
        from obsyc.agent.layers.l3.failure import MacroFailed
        screen = FakeKitchen({}, [])
        screen.back = Mock(return_value=SENT)
        screen.is_open = Mock(return_value=True)
        screen.button = Mock(return_value=object())
        with self.assertRaises(MacroFailed):
            SlotMacros(screen, screen)._pages.close()
        self.assertEqual([call.kwargs["retry"] for call in screen.back.call_args_list], [False, True])
        self.assertEqual(screen.starts, 0)

    def test_a_stack_the_list_reading_misses_is_named_by_its_whole_icon(self):
        from obsyc.agent.cooking.slots.l2.picker import SlotIcon
        picker = self.picker()
        base = "obsyc.agent.cooking.slots.l2.picker."
        with patch(base + "cell_centers", return_value=[(0, (204, 300), None)]), \
                patch(base + "identify", return_value=None), patch(base + "stack_stars", return_value=1), \
                patch.object(picker, "slot_icon", return_value=SlotIcon("青鱼", 0.9, 0.3)) as whole:
            vivid = np.random.default_rng(2).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
            cells = picker.cells(Observation(vivid), {"青鱼"}, ("青鱼", "草鱼"))
        self.assertEqual([(cell.name, cell.stars) for cell in cells], [("青鱼", 1)])  # no badge over it
        whole.assert_called_once()
        with patch(base + "cell_centers", return_value=[(0, (204, 300), None)]), \
                patch(base + "identify", return_value=None), \
                patch.object(picker, "slot_icon", return_value=SlotIcon("青鱼", 0.5, 0.3)):
            cells = picker.cells(Observation(vivid), {"青鱼"}, ("青鱼", "草鱼"))
        self.assertEqual([cell.name for cell in cells], [None])  # an unsure match names nothing

    def test_ingredient_card_uses_cream_highlights_at_different_exposures(self):
        picker = self.picker("苹果")
        for color in ((200, 249, 249), (165, 207, 204), (252, 255, 255)):
            with self.subTest(color=color):
                frame = np.zeros((720, 1280, 3), np.uint8)
                view = Observation(frame)
                self.assertIsNone(picker.detail_stars(view, "苹果", ("苹果",)))
                for index in range(3):
                    x, y = view.panel_point(415 + 12 * index, 112)
                    frame[y-3:y+4, x-3:x+4] = color
                    self.assertEqual(picker.detail_stars(view, "苹果", ("苹果",)), index + 1)

    def test_detail_stars_remain_distinct_on_the_cream_card(self):
        picker = self.picker("草鱼")
        for paper, star in (((213, 234, 236), (224, 255, 255)), ((166, 192, 196), (174, 210, 212))):
            with self.subTest(paper=paper):
                frame = np.full((720, 1280, 3), paper, np.uint8)
                view = Observation(frame)
                self.assertIsNone(picker.detail_stars(view, "草鱼", ("草鱼",)))
                for index, (x, y) in enumerate(((418, 122), (426, 113), (438, 108)), 1):
                    frame[y-3:y+3, x-3:x+3] = star
                    self.assertEqual(picker.detail_stars(view, "草鱼", ("草鱼",)), index)

    def test_the_card_is_the_one_looked_for_however_unsure_its_name_reads(self):
        """鲑鱼 reads right on the card and never above 0.77 (realtest 2026-12-28), so with it in both
        slots the second one was never filled."""
        from obsyc.agent.layers.l2.closed_loop import DetectionFailed
        picker = self.picker()
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[109:116, 412:419] = 255  # one star
        view = Observation(frame)
        fish = ("鲑鱼", "草鱼", "鸟喙鱼")
        for text, score, name, stars in (("鲑鱼", 0.76, "鲑鱼", 1), ("乌喙鱼", 0.6, "鸟喙鱼", 1), ("鲑鱼", 0.2, "鲑鱼", None),
                                         ("草鱼", 0.7, "鲑鱼", None), ("说明", 0.99, "鲑鱼", None)):
            with self.subTest(text=text, score=score, name=name):
                picker._ops.read = lambda image, roi, *, min_score=0.5, **kwargs: (
                    [TextHit(text, score)] if score >= min_score else [])
                self.assertEqual(picker.detail_stars(view, name, fish), stars)
        picker._ops.read = lambda image, roi, **kwargs: [TextHit("草鱼", 0.95)]
        with self.assertRaisesRegex(DetectionFailed, "详情显示「草鱼」，与所选「鲑鱼」不符"):
            picker.detail_stars(view, "鲑鱼", fish)

    def test_an_empty_slot_is_known_by_its_plain_disc(self):
        """Dark, or in the quality's colour when it takes one only (purple: realtest 2026-12-28). On those
        pictures the disc is 64 px across, two thirds of its box in the colour. Of the disc itself 0.83 is, and
        0.03 is neither that nor the pale outline; every ingredient drawn on its own colour leaves 0.11 and more."""
        from obsyc.agent.cooking.vision.ingredients import SWATCHES
        icons = self.picker()._icons
        # Ingredients that cover little of their ground, one of each quality.
        slots = [((53, 65, 77), "竹蛏", 0), *zip(SWATCHES, ("银鱼", "奶桃美人蕉", "云纹蛇鳝", "银龙鱼"), range(4))]
        for (ground, held, rank), (sx, sy) in product(slots, ((1.0, 1.0), (0.75, 1.0), (1.0, 0.9))):
            with self.subTest(ground=ground, sx=sx, sy=sy):
                frame = np.full((720, 1280, 3), (96, 150, 176), np.uint8)
                x, half = round(1280 - 75 * sx), (round(32 * sx), round(32 * sy))
                colour = tuple(int(value) for value in ground)
                cv2.ellipse(frame, (x, 322), half, 0, 0, 360, tuple(int(value) for value in SWATCHES[rank]), -1)
                icon = cv2.resize(icons[held], (round(58 * sx), round(58 * sy)), interpolation=cv2.INTER_AREA).astype(np.float32)
                top, left = 322 - icon.shape[0] // 2, x - icon.shape[1] // 2
                area = frame[top:top + icon.shape[0], left:left + icon.shape[1]]
                area[:] = area + (icon[..., :3] - area) * (icon[..., 3:] / 255)
                cv2.rectangle(frame, (x - half[0], 500), (x + half[0], 519), colour, -1)  # no disc
                view = Observation(frame, scales=(sx, sy))
                self.assertEqual(self.picker().empty_slots(view), [])
                self.assertFalse(self.picker().slot_empty(view, (x, 322)))
                cv2.ellipse(frame, (x, 415), half, 0, 0, 360, colour, -1)
                cv2.ellipse(frame, (x, 415), (round(18 * sx), round(10 * sy)), 0, 0, 360, (214, 236, 240), 3)
                cv2.circle(frame, (x + round(24 * sx), 415 - round(24 * sy)), round(11 * sx), (214, 236, 240), -1)
                self.assertTrue(self.picker().slot_empty(view, (x, 415)))
                (found_x, found_y), = self.picker().empty_slots(view)
                self.assertLess(abs(found_x - x) + abs(found_y - 415), 4)
                self.assertEqual(self.picker().empty_slots(view, [(x + 2, 412)]), [])  # its list is open

    def test_a_slot_that_shows_another_ingredient_is_seen_at_a_glance(self):
        """On pictures of 2026-12-28 the icon changed by 0.9 at most while the slot kept its ingredient (by 4
        once). Any two that one slot can take differ by 4.5 and up, computed from their pictures."""
        icons = self.picker()._icons
        noise = np.random.default_rng(3)
        for scales in ((1.0, 1.0), (0.75, 0.9)):
            def slot(name, scales=scales):
                size = round(58 * scales[0]), round(58 * scales[1])
                icon = cv2.resize(icons[name], size, interpolation=cv2.INTER_AREA).astype(np.float32)
                left, top = 1204 - size[0] // 2, 414 - size[1] // 2
                frame = np.full((720, 1280, 3), (217, 142, 176), np.float32)
                area = frame[top:top + size[1], left:left + size[0]]
                area += (icon[..., :3] - area) * (icon[..., 3:] / 255)
                frame += noise.integers(-1, 2, frame.shape)
                frame[430:450] = noise.integers(0, 255, (20, 1280, 3))  # the count under the icon
                return Observation(frame.clip(0, 255).astype(np.uint8), scales=scales)

            picker = self.picker()
            self.assertTrue(picker.same_icon(slot("彩石鳑鲏"), slot("彩石鳑鲏"), (1204, 414)))
            for name in ("云纹蛇鳝", "红纹鳜"):
                self.assertFalse(picker.same_icon(slot("彩石鳑鲏"), slot(name), (1204, 414)))
            self.assertFalse(picker.same_icon(slot("青鱼"), slot("草鱼"), (1204, 414)))  # one picture in two colours

    def test_a_page_of_greyed_stacks_only_is_known(self):
        """The largest spread on pictures of 2026-12-28: 12 and 15 on the pages with greyed stacks only, 41 and
        up on those with three stacks or more the slot takes, next to none before the stacks are drawn."""
        from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
        from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
        from obsyc.agent.cooking.slots.l2.picker import IngredientPicker
        from obsyc.agent.cooking.vision.ingredient_grid import COLUMN_X, LIST_BACKGROUND, THUMB_COLOR
        ops = self.Ops("")
        inventory = IngredientListVision(ops, SimpleNamespace(), CookingPages(ops))  # type: ignore[arg-type]
        picker = IngredientPicker(ops, inventory, SimpleNamespace(atlas=None, by_name={}))  # type: ignore[arg-type]
        greyed, vivid = ((196, 214, 216), (172, 190, 192)), ((217, 142, 176), (60, 70, 90))

        def page(stacks, scales, thumb=(352, 420)):
            panel = np.full((720, 700, 3), LIST_BACKGROUND, np.uint8)
            for index, (ring, icon) in enumerate(stacks):
                centre = COLUMN_X[index % 4], 171 + 70 * (index // 4)
                cv2.circle(panel, centre, 29, ring, -1)
                cv2.ellipse(panel, centre, (20, 9), 30, 0, 360, icon, -1)
            if thumb:
                panel[thumb[0]:thumb[1] + 1, 383:388] = THUMB_COLOR
            frame = np.zeros((720, 1280, 3), np.uint8)
            size = round(700 * scales[0]), round(720 * scales[1])
            top = round(360 - 360 * scales[1])
            frame[top:top + size[1], :size[0]] = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
            return Observation(frame, scales=scales)

        for scales in ((1.0, 1.0), (0.9, 0.9)):
            with self.subTest(scales=scales):
                self.assertTrue(picker.past_all(page([greyed] * 28, scales), 3))
                self.assertTrue(picker.past_all(page([greyed], scales), 3))
                self.assertFalse(picker.past_all(page([vivid] + [greyed] * 27, scales), 3))
                self.assertFalse(picker.past_all(page([greyed] * 27 + [vivid], scales), 3))
                self.assertFalse(picker.past_all(page([], scales), 3))  # not drawn yet
                self.assertFalse(picker.past_all(page([greyed] * 28, scales, thumb=None), 3))
                self.assertFalse(picker.past_all(page([greyed] * 28, scales), 0))  # 全部: they may come in between

    def test_the_slot_list_is_known_by_either_title(self):
        observation = Observation(np.zeros((720, 1280, 3), np.uint8))
        for text, open_ in (("需放入水果", True), ("当前菜谱需要苹果", True), ("开始烹饪", False)):
            with self.subTest(text=text):
                self.assertIs(self.picker(text).is_open(observation), open_)

    def test_covered_return_uses_escape_only_on_a_current_view(self):
        from obsyc.agent.cooking.screen.l2.cooking_page import VK_ESCAPE
        picker = self.picker("需放入鱼类")
        view = Observation(np.zeros((720, 1280, 3), np.uint8))
        ops = Mock()
        picker._ops = ops
        ops.is_current.return_value = False
        self.assertTrue(picker.back(view, retry=True).stale)
        ops.press.assert_not_called()
        ops.is_current.return_value = True
        picker.back(view, retry=True)
        ops.press.assert_called_once_with(VK_ESCAPE, post_delay=0.25)
        ops.click.assert_not_called()

    def test_the_picked_stack_is_taken_from_its_badge_and_greyed_stacks_are_not_guessed(self):
        # Realtest 2026-12-20, a slot that takes 苹果 alone: the picked 苹果 wears a bright ring the
        # ring search misses, and every other stack is greyed out.
        from obsyc.agent.cooking.slots.l2.picker import SlotIcon as Icon
        base = "obsyc.agent.cooking.slots.l2.picker."
        frame = np.full((720, 1280, 3), 200, np.uint8)
        rng = np.random.default_rng(1)
        frame[150:190, 113:157] = rng.integers(0, 255, (40, 44, 3), dtype=np.uint8)  # a vivid icon at (135, 172)
        observation = Observation(frame)
        picker = self.picker()
        with patch(base + "cell_centers", return_value=[(0, (340, 171), None)]), \
                patch(BADGES, return_value=[(135 + 13 - 79 - 20, 172 - 24 - 136)]), \
                patch(base + "identify", side_effect=lambda panel, atlas, center, rank:
                      "苹果" if center == (135, 172) else None), \
                patch(base + "stack_stars", return_value=0), \
                patch.object(picker, "slot_icon", return_value=Icon("苹果", 0.9, 0.9)) as whole:
            cells = picker.cells(observation, {"苹果"}, ("苹果",))
        self.assertEqual([(cell.name, cell.center) for cell in cells], [(None, (340, 171)), ("苹果", (135, 172))])
        whole.assert_not_called()  # (340, 171) is flat grey: greyed out, never matched against 苹果 alone

    def test_a_badge_over_a_stack_the_list_edge_cuts_adds_nothing(self):
        # Review of #955 (6ea900eb): the badge sits at the top right, so a stack whose bottom (and
        # count) the list edge cuts still shows one.
        base = "obsyc.agent.cooking.slots.l2.picker."
        observation = Observation(np.full((720, 1280, 3), 200, np.uint8))
        picker = self.picker()
        badge = lambda x, y: (x + 13 - 79 - 20, y - 24 - 136)  # noqa: E731 - the badge over a stack at (x, y)
        with patch(base + "cell_centers", return_value=[(0, (135, 630), "bottom")]), \
                patch(BADGES, return_value=[badge(135, 630), badge(204, 635)]), \
                patch(base + "identify", return_value="苹果"), patch(base + "stack_stars", return_value=0):
            cells = picker.cells(observation, {"苹果"}, ())
        self.assertEqual(cells, [])  # its cut ring was found; the other one crosses the edge

    def test_slot_icon_names_the_ingredient(self):
        picker = self.picker()
        names = list(picker._icons)[:30]
        for name in names[::6]:
            frame = np.full((720, 1280, 3), (90, 140, 110), np.uint8)
            cv2.circle(frame, (1204, 322), 40, (215, 215, 210), -1)
            icon = cv2.resize(picker._icons[name], (50, 50), interpolation=cv2.INTER_AREA).astype(np.float32)
            alpha = icon[..., 3:4] / 255.0
            region = frame[297:347, 1179:1229].astype(np.float32)
            frame[297:347, 1179:1229] = (icon[..., :3] * alpha + region * (1 - alpha)).astype(np.uint8)
            guess = picker.slot_icon(Observation(frame), (1204, 322), names)
            with self.subTest(name=name):
                self.assertEqual(guess.name, name)
                self.assertTrue(guess.sure, guess)

    @staticmethod
    def slot(icon, size):
        """A cooking-screen slot drawn as recorded: a pale disc in a cream rim, the icon about 58 px
        across at 1280x720, and the swap badge over the icon's upper right."""
        frame = np.full((720, 1280, 3), (90, 140, 110), np.uint8)
        cv2.circle(frame, (1204, 322), 40, (236, 246, 250), -1)
        cv2.circle(frame, (1204, 322), 33, (205, 205, 205), -1)
        picture = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        alpha = picture[..., 3:4] / 255.0
        top, left = 322 - size // 2, 1204 - size // 2
        region = frame[top:top + size, left:left + size].astype(np.float32)
        frame[top:top + size, left:left + size] = (picture[..., :3] * alpha + region * (1 - alpha)).astype(np.uint8)
        cv2.circle(frame, (1228, 298), 12, (240, 248, 252), -1)
        cv2.ellipse(frame, (1228, 298), (7, 7), 0, 200, 340, (40, 60, 80), 3)
        cv2.ellipse(frame, (1228, 298), (7, 7), 0, 20, 160, (40, 60, 80), 3)
        return frame

    def test_pictures_that_differ_only_in_colour_are_told_apart_at_the_slot_size(self):
        """青鱼 and 草鱼 share one picture in other colours. At the size a cooking-screen slot draws
        its icon, the shape score alone left 青鱼 within 0.08 of 草鱼 or behind it, so a slot the
        task had just filled with 青鱼 failed the check before 开始烹饪 (realtest 2026-12-19)."""
        picker = self.picker()
        fish = Recipes.load().slots["时鱼汤"][0]  # every fish: what the dish's slots accept
        for name in ("青鱼", "草鱼"):
            for size in (55, 57, 59):
                with self.subTest(name=name, size=size):
                    guess = picker.slot_icon(Observation(self.slot(picker._icons[name], size)), (1204, 322), fish)
                    self.assertEqual(guess.name, name)
                    self.assertTrue(guess.sure, guess)
        # The verdict on the screen: the plan's slot shows its choice.
        kitchen = SimpleNamespace(slots=lambda observation, max_quality: SimpleNamespace(
            slots=[SimpleNamespace(center=(1204, 322), rarity="normal")]))
        plan = ChosenSlot(slot_choice(0, "青鱼", tuple(fish)))
        seen = SlotMacros(kitchen, picker).seen(plan, Observation(self.slot(picker._icons["青鱼"], 57)))  # type: ignore[arg-type]
        self.assertIs(seen.verdict, True)
        self.assertEqual(seen.record()["seen"], "青鱼")

    def test_a_stack_in_use_is_named_by_what_its_badge_leaves_of_the_icon(self):
        """蓝莓 under its badge read as 丰硕蓝莓, so the game's own pick was never taken out of the slot
        (realtest 2026-12-28)."""
        picker = self.picker()
        fruit = Recipes.load().slots["果酥烤鱼"][0]
        for name, scales in product(("蓝莓", "丰硕蓝莓", "甜瓜", "李子"), ((1.0, 1.0), (0.75, 0.9))):
            with self.subTest(name=name, scales=scales):
                sx, sy = scales
                frame = np.full((720, 1280, 3), (212, 234, 236), np.uint8)
                at = lambda dx, dy: (204 + round(dx * sx), 311 + round(dy * sy))  # noqa: E731
                cv2.ellipse(frame, (204, 311), (round(29 * sx), round(29 * sy)), 0, 0, 360, (187, 181, 132), -1)
                icon = cv2.resize(picker._icons[name], (round(52 * sx), round(52 * sy)), interpolation=cv2.INTER_AREA).astype(np.float32)
                left, top = 204 - icon.shape[1] // 2, 311 - icon.shape[0] // 2
                area = frame[top:top + icon.shape[0], left:left + icon.shape[1]]
                area[:] = area + (icon[..., :3] - area) * (icon[..., 3:] / 255)
                cv2.rectangle(frame, at(-20, -33), at(2, -14), (40, 40, 50), -1)
                cv2.rectangle(frame, at(2, -33), at(24, -14), (74, 126, 250), -1)
                cv2.rectangle(frame, at(10, 12), at(26, 21), (60, 80, 95), -1)  # its number
                guess = picker.badged_icon(Observation(frame, scales=scales), (204, 311), fruit)
                self.assertEqual((guess.name, guess.sure), (name, True), guess)

    def test_a_picture_far_from_every_twin_is_not_named_surely(self):
        picker = self.picker()
        icon = picker._icons["青鱼"].copy()
        icon[..., :3] = icon[..., 2::-1]  # the same picture, its blue turned red: neither twin's colour
        guess = picker.slot_icon(Observation(self.slot(icon, 57)), (1204, 322), ("青鱼", "草鱼"))
        self.assertIsNotNone(guess.colour_gap)  # the shapes tied, so colour had to decide
        self.assertFalse(guess.sure, guess)

    def test_a_slot_count_that_reads_in_part_is_read_once_more_larger(self):
        """5/5 beside 阴影钝鲈 read as 5 on every picture, so the next combination was given up (realtest
        2026-12-28)."""
        frame = Observation(np.zeros((720, 1280, 3), np.uint8))
        for texts, counts, reads in ((("5/5", "4/4"), (5, 5), 1), (("5", "5/5"), (5, 5), 2), (("", ""), None, 2)):
            with self.subTest(texts=texts):
                picker = self.picker()
                picker._ops.read = Mock(side_effect=[[TextHit(text, 0.9)] if text else [] for text in texts])
                self.assertEqual(picker.slot_counts(frame, (1204, 414)), counts)
                zooms = [call.kwargs["zoom"] for call in picker._ops.read.call_args_list]
                self.assertEqual((len(zooms), zooms), (reads, sorted(set(zooms))))

    def test_slot_counts_and_popup_bar(self):
        self.assertEqual(self.picker("5／3").slot_counts(Observation(np.zeros((720, 1280, 3), np.uint8)), (1204, 322)), (5, 3))
        frame = np.full((720, 1280, 3), (120, 150, 170), np.uint8)
        cv2.circle(frame, (645, 430), 18, (50, 50, 60), -1)
        cv2.line(frame, (636, 430), (654, 430), (255, 255, 255), 4)
        cv2.line(frame, (645, 421), (645, 439), (255, 255, 255), 4)
        cv2.rectangle(frame, (440, 400), (472, 424), (95, 200, 234), -1)
        bar = self.picker("②").popup(Observation(frame))
        self.assertIsNotNone(bar)
        assert bar is not None
        self.assertEqual((bar.plus, bar.minus, bar.count), ((645, 430), (424, 430), 2))
        self.assertIsNone(self.picker().popup(Observation(np.full((720, 1280, 3), (120, 150, 170), np.uint8))))

    def test_popup_bar_across_aspect_ratios_and_rejects_noise(self):
        from obsyc.agent.cooking.slots.l2.picker import POPUP_SPAN

        def make_frame(
            sx: float,
            sy: float,
            *,
            dark_disc: bool = True,
            solid_block: bool = False,
            vertical_bar: bool = False,
        ) -> np.ndarray:
            base = np.full((720, 1280, 3), (120, 150, 170), np.uint8)
            if dark_disc:
                cv2.circle(base, (645, 430), 18, (50, 50, 60), -1)
            if solid_block:
                cv2.rectangle(base, (636, 421), (654, 439), (255, 255, 255), -1)
            elif vertical_bar:
                cv2.rectangle(base, (643, 421), (647, 439), (255, 255, 255), -1)
            else:
                cv2.line(base, (636, 430), (654, 430), (255, 255, 255), 4)
                cv2.line(base, (645, 421), (645, 439), (255, 255, 255), 4)
            cv2.rectangle(base, (440, 400), (472, 424), (95, 200, 234), -1)
            if sx == 1.0 and sy == 1.0:
                return base
            matrix = np.array([[sx, 0.0, 0.0], [0.0, sy, 360.0 * (1.0 - sy)]], dtype=np.float32)
            return cv2.warpAffine(base, matrix, (1280, 720), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

        cases = (
            ("16:9", 1.0, 1.0),
            ("21:9", 0.744, 1.0),
            ("32:9", 0.50, 1.0),
            ("16:10", 1.0, 0.90),
        )
        for label, sx, sy in cases:
            with self.subTest(aspect=label, sx=sx, sy=sy):
                picker = self.picker("②")
                bar = picker.popup(Observation(make_frame(sx, sy), scales=(sx, sy)))
                self.assertIsNotNone(bar, f"expected popup hit for {label}")
                assert bar is not None
                exp_px = round(645 * sx)
                exp_py = round(360 + (430 - 360) * sy)
                self.assertLessEqual(abs(bar.plus[0] - exp_px), 2)
                self.assertLessEqual(abs(bar.plus[1] - exp_py), 2)
                self.assertEqual(bar.minus, (bar.plus[0] - round(POPUP_SPAN * sx), bar.plus[1]))
                self.assertEqual(bar.count, 2)

                # Non-plus shapes and crosses without a dark disc must be rejected.
                self.assertIsNone(picker.popup(Observation(make_frame(sx, sy, dark_disc=False), scales=(sx, sy))))
                self.assertIsNone(picker.popup(Observation(make_frame(sx, sy, solid_block=True), scales=(sx, sy))))
                self.assertIsNone(picker.popup(Observation(make_frame(sx, sy, vertical_bar=True), scales=(sx, sy))))


class RoundKitchen(FakeKitchen):
    """``FakeKitchen`` with the cooking screen's clock, focus and 开始烹饪: a click the game
    ignores leaves the menu up, and ``after_click`` changes what else changes after the first."""

    def __init__(self, *args, after_click=None, click_focus_lost=False, lose_focus_after=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock = 0.0
        self.generation = 0
        self.after_click = after_click
        self.click_focus_lost = click_focus_lost
        self.lose_focus_after = lose_focus_after  # waits after the first click until focus changes
        self.waits_since_click = None

    def now(self):
        return self.clock

    def wait(self, seconds):
        self.clock += max(seconds, 0.05)
        if self.waits_since_click is not None:
            self.waits_since_click += 1
            if self.waits_since_click == self.lose_focus_after:
                self.generation += 1

    def observe(self):
        return Observation(np.zeros((720, 1280, 3), np.uint8), validity=self.generation)

    def current(self, observation):
        return observation.validity == self.generation

    def backpack_full(self, observation):
        return False

    def skipper(self, *, screenshots):
        return SimpleNamespace(phase="idle")

    def start(self, observation, button):
        if not self.current(observation):
            return STALE
        self.starts += 1
        if self.starts == 1:
            self.waits_since_click = 0
            if self.after_click is not None:
                self.after_click(self)
        return Command(Sent.SENT, focus_lost=self.click_focus_lost and self.starts == 1)



class StartRetryTest(unittest.TestCase):
    """The retry after a click the menu did not react to goes through the same check as the
    first click, and only when nothing could have happened in between."""

    BLUE, SALMON1, PERCH = ChooseIngredientTest.BLUE, ChooseIngredientTest.SALMON1, ChooseIngredientTest.PERCH

    def cook(self, **kwargs):
        kitchen = RoundKitchen({self.BLUE: ("蓝带荷包鱼", 1, 0, 20), self.SALMON1: ("鲑鱼", 1, 0, 20),
                                self.PERCH: ("黄脚立", 1, 0, 40)}, [self.BLUE] * 5, [self.PERCH] * 5, **kwargs)
        run = cook_with(StoveMacros(kitchen, slots=SlotMacros(kitchen, kitchen)), max_portions=5, wait_for_menu=False,
                        choices=[ChooseIngredientTest.CHOICE])
        return kitchen, run

    def test_a_slot_changed_to_another_ingredient_of_the_same_quality_is_not_clicked_again(self):
        def swap(kitchen):
            kitchen.slot[:] = [self.PERCH] * len(kitchen.slot)  # 黄脚立, as plain as the 鲑鱼

        kitchen, run = self.cook(after_click=swap)
        self.assertEqual((kitchen.starts, run.rounds, run.portions), (1, 0, 0))
        self.assertEqual(run.stop_reason, "ingredient_choice_failed")
        self.assertIn("重试前", run.note)

    def test_a_batch_changed_before_the_retry_is_not_clicked_again(self):
        def lower(kitchen):
            kitchen.bar -= 1

        kitchen, run = self.cook(after_click=lower)
        self.assertEqual((kitchen.starts, run.rounds, run.portions, run.stop_reason), (1, 0, 0, "quantity_not_set"))

    def test_a_focus_change_after_the_click_leaves_the_result_unknown(self):
        for kwargs in ({"click_focus_lost": True}, {"lose_focus_after": 3}):
            with self.subTest(**kwargs):
                kitchen, run = self.cook(**kwargs)
                self.assertEqual((kitchen.starts, run.rounds, run.portions), (1, 0, 0))
                self.assertEqual(run.stop_reason, "cook_start_unknown")
                self.assertTrue(any("核对实际消耗" in text for text in kitchen.logs), kitchen.logs)

    def test_with_nothing_changed_one_retry_is_still_made(self):
        kitchen, run = self.cook()
        self.assertEqual((kitchen.starts, run.rounds, run.stop_reason), (2, 0, "cook_start_no_response"))


class BadValueTest(unittest.TestCase):
    """A value that is there but wrong ends the task before anything is done in the game; left
    out takes the default, and an explicit 0 keeps its meaning."""

    @classmethod
    def setUpClass(cls):
        cls.recipes = Recipes.load()
        cls.salmon = next(mid for mid, name in cls.recipes.materials.items() if name == "鲑鱼")

    def run_task(self, params):
        return OptionValueTest.run_task(self, params)  # type: ignore[arg-type]

    def test_zero_means_until_used_up_or_only_unlock_and_a_missing_count_the_default(self):
        entries = parse_plan([{"recipe": "时鱼汤", "portions": 0}, {"recipe": "菌菇汤", "portions": 0, "target": "unlock"},
                              {"recipe": "天然沙拉"}, {"recipe": "乡蔬小麦面", "portions": "4"}], self.recipes, 7).entries
        self.assertEqual([(entry.recipe, entry.portions, entry.unlock) for entry in entries],
                         [("时鱼汤", 0, False), ("菌菇汤", 0, True), ("天然沙拉", 7, False), ("乡蔬小麦面", 4, False)])
        for params in ({"plan": [{"recipe": "时鱼汤", "portions": 0}]},
                       {"plan": [{"recipe": "菌菇汤", "portions": 0, "target": "unlock"}], "explore": True},
                       {"plan": [{"recipe": "时鱼汤"}], "reserve": {self.salmon: 0}}):
            with self.subTest(params=params):
                self.assertEqual(self.run_task(params)[:3], (True, False, True))

    def test_skipped_dishes_are_omitted_and_unlimited_matches_legacy_zero(self):
        rows = [{"recipe": "时鱼汤", "portions": "skip"}, {"recipe": "天然沙拉", "portions": -1},
                {"recipe": "菌菇汤", "portions": 0}]
        entries = parse_plan(rows, self.recipes, 5).entries
        self.assertEqual([(e.recipe, e.portions) for e in entries], [("天然沙拉", 0), ("菌菇汤", 0)])

    def test_a_wrong_count_names_the_dish_or_ingredient_and_does_nothing(self):
        for params, name in (({"plan": [{"recipe": "时鱼汤", "portions": -3}]}, "时鱼汤"),
                             ({"plan": json.dumps([{"recipe": "时鱼汤", "portions": "abc"}])}, "时鱼汤"),
                             ({"plan": [{"recipe": "时鱼汤", "portions": True}]}, "时鱼汤"),
                             ({"plan": [{"recipe": "时鱼汤", "portions": 2}], "reserve": {self.salmon: "bad"}}, "鲑鱼"),
                             ({"plan": "", "reserve": json.dumps({self.salmon: -1})}, "鲑鱼"),
                             ({"max_portions": -2}, "份数")):
            with self.subTest(params=params):
                done, single, planned, logs = self.run_task(params)
                self.assertEqual((done, single, planned), (False, False, False))
                self.assertTrue(any(name in text and "不是 0 或正整数" in text for text in logs), logs)
                self.assertIn("任务选项里有不合法的数量或星级，没有做菜。请在任务选项里改正后重新运行。", logs)

    def test_too_many_portions_for_the_selected_dish_do_nothing(self):
        """A scheduled run hands over the saved count unchecked (review of #1459)."""
        done, single, planned, logs = self.run_task({"plan": "", "max_portions": 1000})
        self.assertEqual((done, single, planned), (False, False, False))
        self.assertIn("份数「1000」超过了 999", logs)
        self.assertTrue(self.run_task({"plan": "", "max_portions": 999})[0])

    def test_a_wrong_reserve_per_star_level_names_the_ingredient_and_does_nothing(self):
        fish = self.salmon
        apple = next(mid for mid, name in self.recipes.materials.items() if name == "苹果")
        for reserve, why in (({fish: {"stars": []}}, "「鲑鱼」的星级范围「[]」不对"),
                             ({fish: {"stars": [4]}}, "「鲑鱼」的星级范围「[4]」不对"),
                             ({fish: {"stars": ["1"]}}, "「鲑鱼」的星级范围"),
                             ({fish: {"stars": [True]}}, "「鲑鱼」的星级范围"),
                             ({fish: {"stars": 1}}, "「鲑鱼」的星级范围「1」不对"),
                             ({fish: {"keep": {"1": -2}}}, "「鲑鱼」1★ 的数量「-2」不是 -1、0 或正整数"),
                             ({fish: {"keep": {"2": 1.5}}}, "「鲑鱼」2★ 的数量「1.5」不是 -1、0 或正整数"),
                             ({fish: {"keep": {"3": "x"}}}, "「鲑鱼」3★ 的数量「x」不是 -1、0 或正整数"),
                             ({fish: {"keep": {"4": 1}}}, "「鲑鱼」的星级「4」不对，只能是 1、2、3"),
                             ({fish: {"keep": {"0": 1}}}, "「鲑鱼」的星级「0」不对，只能是 1、2、3"),
                             ({fish: {"keep": [1, 2]}}, "「鲑鱼」的「keep」不是按星级填的个数"),
                             ({apple: {"keep": {"1": 2}}}, "「苹果」的星级「1」不对，没有星级的食材只用「0」"),
                             ({apple: {"stars": [1]}}, "「苹果」没有星级，不能设星级范围")):
            for raw in (reserve, json.dumps(reserve)):
                with self.subTest(reserve=raw):
                    done, single, planned, logs = self.run_task({"plan": [{"recipe": "时鱼汤", "portions": 2}],
                                                                 "reserve": raw})
                    self.assertEqual((done, single, planned), (False, False, False))
                    self.assertTrue(any(why in text for text in logs), logs)
                    self.assertIn("任务选项里有不合法的数量或星级，没有做菜。请在任务选项里改正后重新运行。", logs)


class TaskEndingTest(unittest.TestCase):
    """One place decides the task's result for the selected dish and a plan alike."""

    ENDINGS = {
        "done": ("portions_reached", "max_rounds_reached", "ingredients_exhausted", "reserve_held", "no_pair",
                 "daily_proficiency_full", "backpack_full"),
        "skipped": ("hq_warning_modal", "blue_slot", "purple_slot", "gold_slot", "no_slots", "unknown_slot",
                    "ingredient_choice_failed", "free_cook_skipped"),
        "failed": ("missing_templates", "cooking_ui_not_found", "cooking_ui_closed", "quantity_not_set",
                   "quantity_unknown", "batch_bar_missing", "daily_unconfirmed", "batch_unsafe", "cook_start_no_response", "hq_confirm_no_response",
                   "round_timeout", "start_stale", "cook_other_dish", "ingredient_picker_failed", "another_account"),
        "unknown": ("cook_start_unknown", "cook_unverified"),
    }

    def test_every_stop_reason_has_one_meaning(self):
        from obsyc.agent.cooking.dish.l4.endings import ENDINGS, outcome
        self.assertEqual(self.ENDINGS, {kind: tuple(reason for reason, ending in ENDINGS.items() if ending.means == kind)
                                        for kind in ("done", "skipped", "failed", "unknown")})
        classified = {reason: kind for kind, reasons in self.ENDINGS.items() for reason in reasons}
        self.assertEqual(sorted(set(ENDINGS) - set(classified)), ["manual_stop"])  # a stop raises TaskStopped
        for reason, kind in classified.items():
            with self.subTest(reason=reason):
                self.assertEqual(outcome(reason), kind)

    def test_the_selected_dish_reports_failed_and_unknown_endings(self):
        for kind, reasons in self.ENDINGS.items():
            for reason in reasons:
                with self.subTest(reason=reason):
                    with patch("obsyc.agent.cooking.plans.l4.auto_cook.run_single",
                               return_value=CookRun(rounds=1, stop_reason=reason)):
                        done, _, _, logs = self.run_selected()
                    self.assertEqual(done, kind in ("done", "skipped"))
                    self.assertIn("自动做菜结束" if done else "自动做菜未完成", logs[-1])

    def run_selected(self):
        class RecipeList(FakeRecipeList):
            @contextlib.contextmanager
            def overlay(self):
                yield lambda *args, **kwargs: None

        class Stove(FakeStove):
            ready = True

        stove = Stove({})
        with patch("obsyc.agent.telemetry.record_task_metrics"):
            done = auto_cook_task(parts(RecipeList(), stove), {})
        return done, None, None, stove.logs

    def test_zero_rounds_distinguish_normal_exhaustion_from_failed_selection(self):
        params = {"plan": [{"recipe": "时鱼汤", "portions": 0, "materials": ["41002", None]}]}
        for reason, expected in (("ingredients_exhausted", True), ("ingredient_choice_failed", False),
                                 ("ingredient_picker_failed", False)):
            with self.subTest(reason=reason), patch("obsyc.agent.telemetry.record_task_metrics") as metrics:
                stove = FakeStove({"": (0, reason)})
                stove.ready = True
                self.assertEqual(auto_cook_task(parts(FakeRecipeList(), stove), params), expected)
                self.assertEqual(metrics.call_args.kwargs["stop_reason"], reason)
                self.assertEqual(metrics.call_args.kwargs["rounds"], 0)

    def test_a_plan_whose_next_dish_times_out_keeps_what_was_cooked_and_is_not_completed(self):
        names = list(Recipes.load().category)[:3]

        class RecipeList(FakeRecipeList):
            @contextlib.contextmanager
            def overlay(self):
                yield lambda *args, **kwargs: None

        class Stove(FakeStove):
            ready = True

        recipe_list, stove = RecipeList(), Stove({names[0]: (2, "portions_reached"), names[1]: (0, "round_timeout")})
        original = recipe_list.select_dish

        def select(name, *of, **how):
            stove.current = name
            return original(name, *of, **how)

        recipe_list.select_dish = select
        with patch("obsyc.agent.telemetry.record_task_metrics") as metrics:
            done = auto_cook_task(parts(recipe_list, stove), {"plan": [{"recipe": name, "portions": 2} for name in names]})
        self.assertFalse(done)
        self.assertEqual([name for name, _ in stove.cooked], names[:2])  # the timed-out dish is not cooked again
        self.assertIn("自动做菜未完成", stove.logs[-1])
        self.assertIn(f"{names[0]}：2 份", stove.logs[-1])
        self.assertIn(f"{names[1]}：0 份（0 轮），等待结算超时", stove.logs[-1])
        self.assertEqual(metrics.call_args.kwargs["rounds"], 2)

    def test_a_plan_that_goes_on_past_a_failed_dish_is_still_not_completed(self):
        stove = FakeStove({"甲": (0, "hq_confirm_no_response")})
        result = RunPlanTest().run_plan([PlanEntry("甲", 1), PlanEntry("乙", 1)], FakeRecipeList(), stove)
        from obsyc.agent.cooking.plans.l4.result import completed
        self.assertEqual([name for name, _ in stove.cooked], ["甲", "乙"])  # the plan goes on as before
        self.assertFalse(completed(result.endings))
        stove = FakeStove({"甲": (0, "blue_slot")})
        result = RunPlanTest().run_plan([PlanEntry("甲", 1), PlanEntry("乙", 1)], FakeRecipeList(), stove)
        self.assertTrue(completed(result.endings))


class SlotMacrosTest(unittest.TestCase):
    def test_the_slot_macros_never_click_start(self):
        """Choosing ingredients may look at the cooking screen but never cook: only ``StoveMacros``
        clicks 开始烹饪."""
        import ast
        from obsyc.agent.cooking.slots.l3.picker_list import StoveView

        for name in ("slots", "chosen_slot", "round_budget", "slot_survey", "slot_fill", "picker_list"):
            with self.subTest(name):
                tree = ast.parse((ROOT / f"src/obsyc/agent/cooking/slots/l3/{name}.py").read_text(encoding="utf-8"))
                called = {node.func.attr for node in ast.walk(tree)
                          if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
                self.assertEqual(called & {"start", "start_on", "maximize", "set_quantity"}, set())
        self.assertFalse(any(hasattr(StoveView, name) for name in ("start", "start_on")))


class BudgetTest(unittest.TestCase):
    """What may be used of an ingredient, as plain arithmetic (``Limit``, ``cooking.stock``): no screen, no state."""

    # 鲑鱼: 3★ ×10 and 1★ ×2 plain, and a gold stack of 10 outside a blue range.
    STACKS = ((3, 0, 10), (1, 0, 2), (0, 3, 10))

    def stock(self, there=STACKS, *, max_rank=1, max_stars=3, keep=0, reserve=None, by_counted=False):
        return Limit("鲑鱼", reserve or Reserve(total=keep), max_rank, max_stars, by_counted).of(stacks("鲑鱼", *there))

    def test_the_range_and_the_stars_bound_the_stacks_fewest_stars_first(self):
        stock = self.stock()
        self.assertEqual((stock.allowed, stock.in_range, stock.usable, stock.problem),
                         (stacks("鲑鱼", (1, 0, 2), (3, 0, 10)), 12, 12, None))
        self.assertEqual(self.stock(max_stars=1).usable, 2)
        self.assertEqual(self.stock(max_rank=3).usable, 22)
        self.assertEqual(self.stock(((0, 3, 10),)).problem, "out_of_range")
        self.assertEqual(self.stock(((1, 0, None), (3, 0, 4))).problem, "unreadable")

    def test_a_run_may_go_by_the_stacks_whose_count_reads(self):
        there = ((1, 0, 40), (2, 0, None), (2, 0, 25), (2, 3, None))
        for keep, usable in ((0, 25), (5, 20)):
            reserve = Reserve((0, 0, keep, 0), (2,))
            self.assertEqual(self.stock(there, reserve=reserve).problem, "unreadable")
            stock = self.stock(there, reserve=reserve, by_counted=True)
            self.assertEqual((stock.allowed, stock.usable, stock.problem), (stacks("鲑鱼", (2, 0, 25)), usable, None))
        self.assertEqual(self.stock(there[:2], reserve=Reserve(stars=(2,)), by_counted=True).problem, "unreadable")  # no other

    def test_all_fish_merges_per_level_without_overriding_individual_star_limits(self):
        recipes = Recipes({}, materials={"10": "草鱼", "11": "鲑鱼", "12": "虾"},
                          tags={"草鱼": ["freshwater_fish"], "鲑鱼": ["sea_fish"], "虾": ["shrimp"]},
                          starred=frozenset({"草鱼", "鲑鱼", "虾"}))
        raw = {"all_fish": {"keep": {"1": 10, "2": 2, "3": -1}},
               "10": {"stars": [1, 2, 3], "keep": {"1": 1, "2": 4, "3": 99}},
               "草鱼": {"keep": {"1": 5}}}
        for data in (raw, dict(reversed(list(raw.items())))):
            keep, notes = parse_reserve(data, recipes)
            self.assertFalse(notes)
            self.assertEqual(set(keep), {"草鱼", "鲑鱼"})
            self.assertEqual(keep["草鱼"].keep, (0, 10, 4, -1))
            there = ((1, 0, 15), (2, 0, 7), (3, 0, 100))
            self.assertEqual(self.stock(there, reserve=keep["草鱼"], max_stars=1).usable, 8)
            self.assertEqual(self.stock(there, reserve=keep["鲑鱼"], max_stars=1).usable, 5)

    def test_a_kind_with_and_without_star_levels_keeps_each_at_its_own(self):
        recipes = Recipes({}, materials={"10": "草鱼", "20": "番茄"}, tags={"草鱼": ["fresh"], "番茄": ["red", "fresh"], "石头": ["hard"]},
                          starred=frozenset({"草鱼"}), kinds={"all_fresh": IngredientKind("所有新鲜的", frozenset({"fresh"}))})
        keep, _ = parse_reserve({"all_fresh": {"keep": {"0": 5, "2": 3}}, "20": {"keep": {"0": 7}}}, recipes)
        self.assertEqual({name: reserve.keep for name, reserve in keep.items()}, {"草鱼": (0, 0, 3, 0), "番茄": (7, 0, 0, 0)})
        errors: list[str] = []
        parse_reserve({"all_fresh": {"keep": {"4": 1}}}, recipes, errors=errors)
        self.assertEqual(errors, ["单独保留里「所有新鲜的」的星级「4」不对，只能是 0、1、2、3"])

    def test_a_wrong_row_for_all_fish_is_named(self):
        for row, said in ((5, "所有鱼类只能按星级设置保留数量"),
                          ({"stars": [1], "keep": {}}, "所有鱼类只能按星级设置保留数量"),
                          ({"kept": {}}, "单独保留里「所有鱼类」里有认不出的设置「kept」，只能是 stars 和 keep"),
                          ({"keep": 5}, "单独保留里「所有鱼类」的「keep」不是按星级填的个数"),
                          ({"keep": {"0": 1}}, "单独保留里「所有鱼类」的星级「0」不对，只能是 1、2、3"),
                          ({"keep": {"1": "x"}}, "单独保留里「所有鱼类」1★ 的数量「x」不是 -1、0 或正整数")):
            with self.subTest(row=row):
                errors: list[str] = []
                self.assertEqual(parse_reserve({"all_fish": row}, Recipes.load(), errors=errors), ({}, []))
                self.assertEqual(errors, [said])

    def test_keep_all_and_legacy_total_share_the_same_stock(self):
        reserve = Reserve(total=12).with_minimum(Reserve(keep=(0, 3, 4, -1)))
        stock = self.stock(((1, 0, 9), (2, 0, 6), (3, 0, 1)), reserve=reserve)
        self.assertEqual(stock.room(), {1: 4, 2: 0})
        unread = self.stock(((1, 0, 9), (3, 0, None)), reserve=reserve)
        self.assertEqual((unread.problem, unread.usable), ("reserve_unreadable", 0))
        self.assertFalse(Reserve(keep=(-1, 0, 0, 0)).allows(0))
        self.assertEqual(Limit("鲑鱼", Reserve(keep=(0, -1, -1, -1))).levels(), ())

    def test_a_reserve_counts_every_stack_and_caps_what_may_be_used(self):
        for keep, usable, held in ((19, 3, True), (15, 7, True), (5, 12, False), (22, 0, True), (30, 0, True)):
            with self.subTest(keep=keep):
                stock = self.stock(keep=keep)
                self.assertEqual((stock.total, stock.usable), (22, usable))
                self.assertEqual(Limit("鲑鱼", Reserve(total=keep)).held(stock), f"共 22 个，要保留 {keep} 个" if held else "")
        unread = self.stock(((3, 0, 10), (1, 0, 2), (0, 3, None)), keep=1)
        self.assertEqual((unread.problem, unread.in_range), ("reserve_unreadable", 12))
        self.assertIsNone(self.stock(((3, 0, 10), (1, 0, 2), (0, 3, None))).problem)  # no reserve, no need

    def test_slots_sharing_an_ingredient_split_it(self):
        from obsyc.agent.cooking.stock.shares import portions_from_stock, slot_share
        # 10 salmon, keep 6: 4 usable, 2 for each of the two slots, so 2 portions.
        usable = self.stock(((1, 0, 10),), keep=6).usable
        self.assertEqual((usable, slot_share(usable, 2)), (4, 2))
        self.assertEqual(portions_from_stock([(usable, 2), (usable, 2)]), 2)
        self.assertEqual(portions_from_stock([(7, 1), (9, 2)]), 4)
        self.assertEqual(portions_from_stock([(None, 1)]), 0)
        self.assertEqual(slot_share(1, 2), 0)

    def test_each_star_level_gives_what_it_holds_beyond_its_reserve(self):
        # 1★ 10 plain and 2 gold (outside a blue range), 2★ 5, 3★ 8.
        there = ((1, 0, 10), (1, 3, 2), (2, 0, 5), (3, 0, 8))
        stock = self.stock(there, reserve=Reserve((0, 4, 1, 0)))
        self.assertEqual([(pool.stars, pool.in_range, pool.total, pool.usable) for pool in stock.pools],
                         [(1, 10, 12, 8), (2, 5, 5, 4), (3, 8, None, 8)])  # the gold 1★ counts for its reserve
        self.assertEqual((stock.usable, Limit("鲑鱼", Reserve((0, 4, 1, 0))).held(stock)),
                         (20, "1★ 共 12 个、留 4 个、可用 8 个；2★ 共 5 个、留 1 个、可用 4 个；3★ 可用 8 个"))
        self.assertEqual(self.stock(there, reserve=Reserve((0, 30, 0, 0))).usable, 13)  # never below 0 per level
        self.assertEqual(self.stock(there, reserve=Reserve((0, 0, 9, 0))).usable, 18)  # only 2★ is short

    def test_the_star_range_of_the_ingredient_or_else_the_tasks(self):
        there = ((1, 0, 10), (2, 0, 5), (3, 0, 8))
        self.assertEqual(self.stock(there, reserve=Reserve((0, 4, 99, 0), (1,))).usable, 6)  # 2★ kept or not
        self.assertEqual(self.stock(there, reserve=Reserve(stars=(1, 3))).usable, 18)
        self.assertEqual(self.stock(there, max_stars=1, reserve=Reserve(stars=(3,))).usable, 8)  # its own range wins
        self.assertEqual(self.stock(there, max_stars=2, reserve=Reserve((0, 4, 0, 0))).usable, 11)  # else the task's
        self.assertEqual(self.stock(((2, 0, 5),), reserve=Reserve(stars=(1,))).problem, "out_of_range")

    def test_a_material_without_stars_keeps_under_level_0(self):
        stock = self.stock(((0, 0, 10),), reserve=Reserve((4, 0, 0, 0)))
        self.assertEqual((stock.usable, [pool.stars for pool in stock.pools]), (6, [0]))
        # A starred ingredient's stack without stars cannot be told apart: not used with a per-level reserve.
        self.assertEqual(self.stock(((0, 0, 10), (1, 0, 3)), reserve=Reserve((0, 1, 0, 0))).usable, 2)
        self.assertEqual(self.stock(((0, 0, 10), (1, 0, 3))).usable, 13)

    def test_the_old_format_keeps_every_level_together(self):
        stock = self.stock(keep=19)
        self.assertEqual([(pool.stars, pool.total, pool.usable) for pool in stock.pools], [(None, 22, 3)])
        self.assertEqual(Reserve(total=19).describe(), "所有星级合计留 19 个")
        self.assertFalse(Reserve(total=19).by_star)

    def test_a_reserve_reads_for_the_log(self):
        self.assertEqual(Reserve((0, 4, 0, 6), (1,)).describe(), "只用 1★，1★ 留 4 个、3★ 留 6 个")
        self.assertEqual(Reserve(stars=(1, 2)).describe(), "只用 1★、2★")
        self.assertEqual(Reserve((5, 0, 0, 0)).describe(), "留 5 个")
        self.assertTrue(Reserve().empty and Reserve((0, 0, 0, 0), None).empty)
        self.assertFalse(Reserve(stars=(2,)).empty)

    def test_slots_sharing_a_per_level_reserve_split_it(self):
        from obsyc.agent.cooking.stock.shares import portions_from_stock, slot_share
        # 1★ 10 keeping 4 and 2★ 3: 9 usable, 4 for each of two slots, so 4 portions.
        usable = self.stock(((1, 0, 10), (2, 0, 3)), reserve=Reserve((0, 4, 0, 0))).usable
        self.assertEqual((usable, slot_share(usable, 2), portions_from_stock([(usable, 2), (usable, 2)])), (9, 4, 4))

    def test_what_the_rounds_took_and_the_larger_of_read_and_bookkeeping(self):
        from obsyc.agent.cooking.stock.shares import carry_over, consumed
        self.assertEqual(consumed({1: 5}, 15), {1: 15})  # one pool: every round refills from it
        self.assertEqual(consumed({1: 1, 2: 4}, 5), {1: 1, 2: 4})
        self.assertEqual(consumed({1: 3, 2: 4}, 2), {1: 2, 2: 2})  # not known which went: count both
        self.assertEqual((consumed({1: 5}, 0), consumed({}, 5)), ({}, {}))
        # The read left out what the slots hold (0 of 1★); the bookkeeping knows 10 are there.
        stock = carry_over(self.stock(((1, 0, 0), (2, 0, 5)), reserve=Reserve(stars=(1, 2))), {1: 10, 2: 3})
        self.assertEqual(([pool.usable for pool in stock.pools], stock.usable), ([10, 5], 15))

    def test_what_is_left_and_the_rounds_cap(self):
        from obsyc.agent.cooking.stove.l3.cook_policy import portions_left, round_cap
        self.assertEqual(portions_left(target=12, done=10), 2)
        self.assertEqual(portions_left(target=0, done=3, stock_limit=7, cooked=5), 2)
        self.assertIsNone(portions_left(target=0, done=0))
        self.assertEqual([round_cap(left) for left in (12, 7, 2, None)], [5, 5, 2, 5])
        self.assertEqual(round_cap(5, 3, 4), 3)  # the slots hold only 3
        self.assertEqual(round_cap(None, 5, 2), 2)  # the stock allows 2

    def test_the_cap_of_a_round_that_fills_the_day(self):
        from obsyc.agent.cooking.stove.l3.cook_policy import day_cap
        self.assertEqual([day_cap(5, done) for done in (0, 3, 5, 9, 10)], [5, 2, 1, 1, 1])
        self.assertEqual([day_cap(-3, done) for done in (0, 1, 2)], [1, 1, 1])  # 8 of them made with another ingredient
        self.assertIsNone(day_cap(None, 3))


class StaleAimTest(unittest.TestCase):
    """An input L1 refuses as stale sent nothing: it is aimed again from a new picture, a bounded
    number of times, never at the old point."""

    class Ops:
        stopped = False
        can_move = False

        def __init__(self, stale=0):
            self.stale = stale  # refuse this many clicks first
            self.clicks = []
            self.looks = 0

        def observe(self):
            self.looks += 1
            return Observation(np.zeros((720, 1280, 3), np.uint8), seq=1000 + self.looks)

        def click(self, x, y, *, post_delay=0.45, basis=None):
            assert basis is not None
            if self.stale:
                self.stale -= 1
                return STALE
            self.clicks.append((x, y, basis.seq))
            return SENT

        def click_repeat(self, x, y, *, times, interval=0.12, basis=None):
            assert basis is not None
            if self.stale:
                self.stale -= 1
                return STALE
            self.clicks += [(x, y, basis.seq)] * times
            return SENT

        def wait(self, seconds):
            pass

        def log(self, text):
            pass

    def test_a_stale_click_is_located_again_on_the_new_picture(self):
        from obsyc.agent.layers.l2.closed_loop import aim
        ops = self.Ops(stale=2)
        first = Observation(np.zeros((720, 1280, 3), np.uint8), seq=1)
        command, point = aim(ops, first, lambda seen: (seen.seq, 5), delay=0, action="测试")  # type: ignore[arg-type]
        self.assertTrue(command.sent)
        self.assertEqual((point, ops.looks, ops.clicks), ((1002, 5), 2, [(1002, 5, 1002)]))

    def test_past_its_looks_it_fails_without_clicking_and_the_slot_step_says_why(self):
        from obsyc.agent.layers.l2.closed_loop import DetectionFailed
        from obsyc.agent.layers.l2.closed_loop import aim
        ops = self.Ops(stale=9)
        with self.assertRaises(DetectionFailed) as raised:
            aim(ops, Observation(np.zeros((720, 1280, 3), np.uint8)), lambda seen: (1, 2), delay=0, action="点选食材")  # type: ignore[arg-type]
        self.assertIn("点选食材", str(raised.exception))
        self.assertEqual(ops.clicks, [])
        kitchen = ChooseIngredientTest().kitchen()
        kitchen.click_found = Mock(side_effect=DetectionFailed("点选食材时画面一再过期"))
        placed, problem = prepare(SlotMacros(kitchen, kitchen), ChosenSlot(ChooseIngredientTest.CHOICE), 3, 1)
        self.assertEqual((placed, problem), (0, "点选食材时画面一再过期"))

    def test_a_stale_quantity_click_is_aimed_again_and_counted_once(self):
        ops = self.Ops(stale=1)
        vision = Mock()
        vision.detect_question.return_value = None
        vision.detect_cook_button.return_value = SimpleNamespace(enabled=True, click_point=(1100, 650))
        stove = stove_vision(ops, vision)
        stove.quantity = Mock(side_effect=[3, 3, 2])  # type: ignore[method-assign]
        quantity = stove.set_quantity(Observation(np.zeros((720, 1280, 3), np.uint8)), vision.detect_cook_button(), 2)
        self.assertEqual((quantity.count, quantity.actions), (2, 1))
        self.assertEqual([(x, seq) for x, _, seq in ops.clicks], [(QUANTITY_MINUS_HUD_X, 1001)])  # from the new picture

    def test_the_cancel_on_a_modal_is_aimed_again_from_a_new_picture(self):
        ops = self.Ops(stale=1)
        vision = Mock()
        warning = SimpleNamespace(cancel_point=(530, 588))
        vision.detect_question.side_effect = [warning, None]  # found again, then closed
        stove = stove_vision(ops, vision)
        stove.dismiss_warning(Observation(np.zeros((720, 1280, 3), np.uint8)), warning)  # type: ignore[arg-type]
        self.assertEqual(ops.clicks, [(530, 588, 1001)])


class StockRecordTest(unittest.TestCase):
    """What cooking uses comes off the inventory record, and the slots left to the game keep the
    reserve (realtest 2026-12-20: 苹果 59, keep 57, plan 0 portions, the game's own 苹果 slot)."""

    KEY = "CN:123456789"

    def setUp(self):
        import tempfile
        from tests.backpack_file import put_stock

        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        put_stock(self.KEY, {"41012": [3, 0, 5], "30161": [12]}, root=self.root)

    def inventory(self):
        from obsyc.agent.cooking.record import read_record

        return read_record(self.KEY, self.root)["inventory"]

    def test_use_comes_off_known_levels_and_else_the_lowest_first(self):
        from obsyc.agent.cooking.record import consume_inventory

        before = self.inventory()
        missing = consume_inventory(self.KEY, {"41012": {1: 2, 0: 4}, "30161": {0: 5}, "99999": {0: 1}},
                                    root=self.root)
        after = self.inventory()
        self.assertEqual(missing, ["99999"])
        self.assertEqual(after["items"], {"41012": [0, 0, 2], "30161": [7]})
        self.assertEqual((after["source"], after["updated_at"]), (before["source"], before["updated_at"]))
        # A known level short of the use goes to 0; nothing more is taken from the others.
        consume_inventory(self.KEY, {"41012": {2: 5}, "30161": {0: 50}}, root=self.root)
        self.assertEqual(self.inventory()["items"], {"41012": [0, 0, 2], "30161": [0]})

    def test_the_account_reads_and_takes_off_its_record(self):
        from obsyc.agent.cooking.dish.l4.account import Account

        account = Account(SimpleNamespace(account_key=lambda: self.KEY))  # type: ignore[arg-type]
        logs = []
        with patch("obsyc.agent.shared.account_files._root", lambda root=None: self.root):
            self.assertEqual([account.stock.count(name) for name in ("苹果", "青鱼", "鲑鱼")], [12, 8, None])
            taken = account.consume([Used("苹果", 0, None, 5), Used("青鱼", 0, 3, 2), Used("鲑鱼", 0, None, 1)],
                                    logs.append)
            self.assertEqual([account.stock.count(name) for name in ("苹果", "青鱼")], [7, 6])
            self.assertEqual(taken, ["苹果", "青鱼"])  # what was taken off, for the caller's log
            # A record that cannot be written takes nothing off, and says so once.
            from obsyc.agent.cooking.record import CookingRecordError
            with patch("obsyc.agent.cooking.record.consume_inventory", side_effect=CookingRecordError("disk full")):
                self.assertEqual(account.consume([Used("苹果", 0, None, 1)], logs.append), [])
                self.assertEqual(account.consume([Used("苹果", 0, None, 1)], logs.append), [])
        self.assertEqual(logs, ["库存记录里没有「鲑鱼」的数量，没有扣。", "用掉的食材没能记进库存记录：disk full"])

    def test_the_inventory_record_says_whether_a_slot_has_a_unit(self):
        from tests.backpack_file import put_stock
        from obsyc.agent.cooking.free.l3.free_units import FreeSlot
        from obsyc.agent.cooking.dish.l4.account import Account

        account = Account(SimpleNamespace(account_key=lambda: self.KEY))  # type: ignore[arg-type]
        wheat = FreeSlot("小麦", ("奇异小麦", "丰硕小麦"), (2,))
        fruit = FreeSlot("水果类", ("苹果",), (0, 1))

        def has(slot, max_stars=3, **keep):
            limits = Limits(keep, 3, max_stars)
            return account.stock.has_any(slot.candidates, slot.ranks, {name: limits.of(name) for name in slot.candidates})

        with patch("obsyc.agent.shared.account_files._root", lambda root=None: self.root):
            put_stock(self.KEY, {"30215": [23], "30161": [3]}, root=self.root)
            self.assertIs(has(wheat), False)  # only the blue 小麦
            self.assertIs(has(fruit), True)
            self.assertIs(has(fruit, 苹果=Reserve(total=3)), False)
            put_stock(self.KEY, {"30216": [0, 2, 0]}, root=self.root)
            self.assertIs(has(wheat, 1), False)  # 2★ only, the range ends at 1★
            self.assertIs(has(wheat, 2), True)
            self.assertIs(has(wheat, 奇异小麦=Reserve(keep=(0, 0, 2, 0))), False)
            # A stack the scan could not read, or a scan of part of the list, cannot rule it out.
            put_stock(self.KEY, {"30215": [23]}, root=self.root,
                              unresolved=[{"rank": 2, "stars": 0, "count": None}])
            self.assertIsNone(has(wheat))
            put_stock(self.KEY, {"30215": [23]}, root=self.root, whole=False)
            self.assertIsNone(has(wheat))

    def test_the_inventory_record_gives_the_units_to_plan_an_explore_from(self):
        from obsyc.agent.cooking.names import MaterialIndex
        from tests.backpack_file import put_stock
        from obsyc.agent.cooking.free.l3.free_units import FreeSlot
        from obsyc.agent.cooking.dish.l4.account import Account

        account = Account(SimpleNamespace(account_key=lambda: self.KEY))  # type: ignore[arg-type]
        index = MaterialIndex.load()
        rank = {name: dict((str(m), r) for m, r in index.materials(name)) for name in ("奇异小麦", "苹果")}
        dish = free_dish("派对", "pot", (FreeSlot("小麦", ("奇异小麦", "丰硕小麦"), (2,)),
                                         FreeSlot("水果类", ("苹果",), (0, 1))))

        def on_record(dish, max_stars=3):
            held = held_to(dish, max_stars=max_stars)
            return account.stock.for_tray(held.allowed, held.takes)

        with patch("obsyc.agent.shared.account_files._root", lambda root=None: self.root):
            put_stock(self.KEY, {"30216": [0, 2, 0], "30161": [3]}, root=self.root)
            both = {StackKey(rank["奇异小麦"]["30216"], 2, "奇异小麦"): 2, StackKey(rank["苹果"]["30161"], 0, "苹果"): 3}
            self.assertEqual(on_record(dish), both)
            self.assertEqual(on_record(dish, 1), {StackKey(rank["苹果"]["30161"], 0, "苹果"): 3})  # 2★ out of range
            # Units to keep: the record may be ahead of the bag, and placed units are not counted
            # again, so that ingredient is left out (the screen is read when the rest cannot fill
            # the dish); a star range alone keeps nothing.
            wheat_only = {StackKey(rank["奇异小麦"]["30216"], 2, "奇异小麦"): 2}
            for kept in (Reserve(keep=(2, 0, 0, 0)), Reserve(total=2)):
                self.assertEqual(on_record(free_dish(dish.name, dish.appliance, dish.slots, reserves=(("苹果", kept),))), wheat_only)
            # A candidate the scan has no material for is left out, not a reason to read the list.
            unknown = free_dish(dish.name, dish.appliance, (dish.slots[0], FreeSlot("水果类", ("苹果", "杏鲍菇"), (0, 1))))
            self.assertEqual(on_record(unknown), both)
            ranged = free_dish(dish.name, dish.appliance, dish.slots, reserves=(("奇异小麦", Reserve(stars=(2,))),))
            self.assertEqual(on_record(ranged), both)
            # Stacks the scan could not read (usually not even named) only mean the bag may hold
            # more than the record: the record still plans.
            put_stock(self.KEY, {"30216": [0, 2, 0], "30161": [3]}, root=self.root,
                              unresolved=[{"material": None, "rank": None, "stars": 0, "count": None}])
            self.assertEqual(on_record(dish), both)
            # A scan of part of the list cannot plan alone: the screen is read instead.
            put_stock(self.KEY, {"30216": [0, 2, 0]}, root=self.root, whole=False, carried={"30161": [3]})
            self.assertIsNone(on_record(dish))

    def test_a_stop_while_reading_or_writing_the_record_is_never_swallowed(self):
        from obsyc.agent.cooking.dish.l4.account import Account

        account = Account(SimpleNamespace(account_key=lambda: self.KEY))  # type: ignore[arg-type]
        allowed = {"苹果": Limit("苹果")}
        stopped = TaskStopped("任务已停止")
        with patch("obsyc.agent.shared.account_files._root", lambda root=None: self.root), \
                patch("obsyc.agent.cooking.record.read_record", side_effect=stopped):
            for call in (lambda: account.learned("派对"), lambda: account.collected("派对"),
                         lambda: account.stock.count("苹果"), lambda: account.stock.has_any(("苹果",), (0,), allowed),
                         lambda: account.stock.usable("苹果", (0,), allowed["苹果"]),
                         lambda: account.stock.for_tray(allowed, allowed["苹果"].takes)):
                with self.assertRaises(TaskStopped):
                    call()
        with patch("obsyc.agent.shared.account_files._root", lambda root=None: self.root), \
                patch("obsyc.agent.cooking.record.consume_inventory", side_effect=stopped):
            with self.assertRaises(TaskStopped):
                account.consume([Used("苹果", 0, 0, 1)], lambda text: None)

    RECIPES = Recipes({"派对": "simple"}, {"派对": [["苹果", "梨"], ["小麦"]]})

    def guard(self, shown, *, portions=0, stock=None, keep=None, choices=()):
        from obsyc.agent.cooking.slots.l3.chosen_slot import SlotShown
        from obsyc.agent.cooking.stove.l4.slot_guard import guard_slots

        logs = []
        calls = []

        def shown_slots(names):
            calls.append(names)
            return [SlotShown(index, SlotIcon(name, 0.9 if name else 0.2, 0.3), 0) for index, name in enumerate(shown)]

        stove = SimpleNamespace(shown_slots=shown_slots, task=SimpleNamespace(log=logs.append))
        on_record = SimpleNamespace(count=lambda name, rank: (stock or {}).get(name))
        keep = {"苹果": Reserve(total=57)} if keep is None else keep
        result = guard_slots(stove, "派对", tuple(choices), portions, self.RECIPES, Limits(keep), on_record)  # type: ignore[arg-type]
        return result, logs, calls

    def refusal(self, shown, **given):
        from obsyc.agent.cooking.dish.l4.cooker import NotCooked

        with self.assertRaises(NotCooked) as refused:
            self.guard(shown, **given)
        return str(refused.exception)

    def test_a_slot_the_game_filled_with_a_kept_ingredient_is_taken_over(self):
        (choices, portions), logs, _ = self.guard(["苹果", "小麦"])
        self.assertEqual([(choice.index, choice.name, str(choice.allowed)) for choice in choices],
                         [(0, "苹果", "所有星级合计留 57 个")])
        self.assertEqual(portions, 0)  # the list read decides how many: 59 less 57 is 2
        self.assertIn("接管这一格按保留放料", logs[0])

    def test_another_ingredient_in_that_slot_holds_the_dish_to_its_record(self):
        for portions, want in ((0, 7), (10, 7), (3, 3)):
            with self.subTest(portions=portions):
                result, logs, _ = self.guard(["梨", "小麦"], portions=portions, stock={"梨": 7})
                self.assertEqual(result, ((), want))
                self.assertIn("这道菜最多做 7 份", logs[0])

    def test_without_a_record_the_slot_is_taken_over_to_read_the_list(self):
        (choices, portions), logs, _ = self.guard(["梨", "小麦"], portions=5)
        self.assertEqual([(choice.index, choice.name) for choice in choices], [(0, "梨")])
        self.assertEqual(portions, 5)
        self.assertIn("库存记录里没有它的数量", logs[0])

    def test_nothing_left_or_nothing_read_is_not_cooked(self):
        self.assertIn("按库存记录只剩 0 个", self.refusal(["梨", "小麦"], stock={"梨": 0}))
        self.assertIn("第 1 格认不准游戏放的食材", self.refusal([None, "小麦"]))

    def test_slots_that_take_no_kept_ingredient_are_not_looked_at(self):
        result, _, calls = self.guard(["苹果", "小麦"], keep={"小米": Reserve(total=3)}, portions=4)
        self.assertEqual((result, calls), (((), 4), []))
        chosen = (slot_choice(0, "梨", ("苹果", "梨"), (("苹果", 0), ("梨", 0))),)
        (choices, _), _, calls = self.guard(["梨", "小麦"], choices=chosen)
        self.assertEqual((choices, calls), (chosen, []))  # the plan chose that slot already

    def test_each_round_notes_what_each_slot_gave(self):
        kitchen = ChooseIngredientTest().kitchen()
        names = [["蓝带荷包鱼", "鲑鱼", "黄脚立"], ["蓝带荷包鱼", "鲑鱼", "黄脚立"]]
        run = cook_with(KitchenMacros(kitchen), max_portions=8, wait_for_menu=False, slot_names=names)
        self.assertEqual(run.portions, 8)
        self.assertEqual([(use.name, use.units) for use in run.used],
                         [("蓝带荷包鱼", 5), ("黄脚立", 5), ("蓝带荷包鱼", 3), ("黄脚立", 3)])

    def test_a_slot_that_does_not_read_keeps_its_picture_once(self):
        # Real run 2026-12-22: slot 2 did not read in round 2; the log was all there was to go by.
        kitchen = ChooseIngredientTest().kitchen()
        read = kitchen.slot_icon

        def blurred(observation, center, names):
            icon = read(observation, center, names)
            return dataclasses.replace(icon, margin=0.0) if center == kitchen.OTHER else icon

        kitchen.slot_icon = blurred  # type: ignore[method-assign]
        run = cook_with(KitchenMacros(kitchen), max_portions=8, wait_for_menu=False)
        self.assertEqual((run.portions, [use.name for use in run.used]), (8, ["蓝带荷包鱼", "蓝带荷包鱼"]))
        self.assertEqual([reason for reason, _ in kitchen.records], ["槽位里的食材认不准"])  # two rounds, one picture
        details = kitchen.records[0][1]
        self.assertEqual((details["rounds"], details["slot"]), (1, 2))
        self.assertEqual([(slot["slot"], slot["sure"]) for slot in details["slots"]], [(1, True), (2, False)])
        self.assertTrue(any(text.startswith("第 2 格的食材认不准") for text in kitchen.logs), kitchen.logs)


class ReviewSupplementTest(unittest.TestCase):
    """The three edges of the supplementary review of #955 (6ea900eb), and its two small ones."""

    def test_a_chosen_slot_of_the_same_ingredient_counts_against_its_record(self):
        test = StockRecordTest()
        test.RECIPES = Recipes({"派对": "simple"}, {"派对": [["苹果", "梨"], ["苹果", "梨"]]})
        chosen = (slot_choice(0, "梨", ("苹果", "梨"), (("苹果", 0), ("梨", 0))),)
        result, logs, _ = test.guard(["梨", "梨"], stock={"梨": 10}, choices=chosen)
        self.assertEqual(result, (chosen, 5))  # 2 梨 a dish, not 1
        self.assertIn("每份用 2 个", logs[0])
        self.assertIn("只剩 1 个", test.refusal(["梨", "梨"], stock={"梨": 1}, choices=chosen))

    def test_the_selected_dish_matches_every_picture_once_then_what_it_found(self):
        from obsyc.agent.cooking.slots.l3.slots import SlotMacros as Slots

        seen = []
        original = Slots.shown

        def spy(self, observation, names=None):
            seen.append(None if names is None else [tuple(accepts) for accepts in names])
            return original(self, observation, names)

        with patch.object(Slots, "shown", spy):
            run = cook_with(KitchenMacros(ChooseIngredientTest().kitchen()), max_portions=8, wait_for_menu=False)
        self.assertEqual([(use.name, use.units) for use in run.used],
                         [("蓝带荷包鱼", 5), ("黄脚立", 5), ("蓝带荷包鱼", 3), ("黄脚立", 3)])
        self.assertEqual(seen, [None, [("蓝带荷包鱼",), ("黄脚立",)]])

    def test_nothing_to_take_off_leaves_the_record_unwritten(self):
        import tempfile
        from obsyc.agent.shared.backpack_record import backpack_path
        from obsyc.agent.cooking.record import consume_inventory, read_record, record_path
        from tests.backpack_file import put_stock

        with tempfile.TemporaryDirectory() as folder:
            root, key = Path(folder), "CN:123456789"
            put_stock(key, {"30161": [12]}, root=root)
            before = (read_record(key, root)["updated_at"], backpack_path(key, root).stat().st_mtime_ns)
            self.assertEqual(consume_inventory(key, {"99999": {0: 1}}, root=root), ["99999"])
            self.assertEqual((read_record(key, root)["updated_at"], backpack_path(key, root).stat().st_mtime_ns), before)
            self.assertFalse(record_path(key, root).exists())


class ReviewRound3Test(unittest.TestCase):
    """The blocking items and edges of the third review of #955."""

    def test_a_raise_from_the_bookkeeping_is_bounded_by_what_the_slots_hold(self):
        from obsyc.agent.cooking.stock.shares import carry_over
        stock = BudgetTest().stock(((0, 0, 6),), reserve=Reserve((6, 0, 0, 0)))  # 6 there, keep 6
        self.assertEqual(stock.usable, 0)
        self.assertEqual(carry_over(stock, {0: 5}, 0).usable, 0)  # another slot takes it too: no raise
        raised = carry_over(stock, {0: 5}, 3)  # the slots hold 3: no more can be hidden from the read
        pool = raised.pools[0]
        self.assertEqual((raised.usable, pool.usable, pool.in_range, pool.total), (3, 3, 9, 9))
        self.assertIn("共 9 个、留 6 个、可用 3 个", Limit("鲑鱼", Reserve((6, 0, 0, 0))).held(raised))

    def test_no_raise_when_a_slot_not_chosen_shows_the_ingredient(self):
        test = ChooseIngredientTest()
        kitchen = test.kitchen(other=[test.SALMON1] * 5)  # the game put 鲑鱼 in the other slot too
        macros = SlotMacros(kitchen, kitchen)
        plan = ChosenSlot(test.CHOICE)
        self.assertEqual(macros._holding(kitchen.observe(), [kitchen.SLOT, kitchen.OTHER], plan, 1), 0)
        kitchen.slot[:] = [test.SALMON1] * 3
        self.assertEqual(macros._holding(kitchen.observe(), [kitchen.SLOT, kitchen.OTHER], plan, 2), 8)

    def test_a_list_step_that_fails_still_records_and_closes_the_list(self):
        from obsyc.agent.layers.l2.closed_loop import DetectionFailed
        test = ChooseIngredientTest()
        kitchen = test.kitchen()

        def broken(*args, **kwargs):
            raise DetectionFailed("翻动食材列表时画面一再过期")

        kitchen.cells = broken  # type: ignore[method-assign]
        placed, problem = prepare(SlotMacros(kitchen, kitchen), ChosenSlot(test.CHOICE), 3, 1)
        self.assertEqual(placed, 0)
        self.assertIn("画面一再过期", problem)
        self.assertFalse(kitchen.open)  # the list was closed
        self.assertIn("画面一再过期", kitchen.records[-1][0])

    def test_a_stale_badge_click_finds_the_badges_again(self):
        test = ChooseIngredientTest()
        kitchen = test.kitchen()
        real, seen = kitchen.click, []

        def click(observation, point, *, delay=0.18):
            seen.append(point)
            if point == (test.BLUE[0] + 13, test.BLUE[1] - 24) and seen.count(point) == 1:
                return STALE
            return real(observation, point, delay=delay)

        kitchen.click = click  # type: ignore[method-assign]
        badges = kitchen.badges
        looks = []
        kitchen.badges = lambda observation: looks.append(1) or badges(observation)  # type: ignore[method-assign]
        self.assertEqual(test.prepare(kitchen, 3), (3, None))
        self.assertGreaterEqual(len(looks), 2)  # looked for the badges again after the stale click
        self.assertEqual(kitchen.slot, [test.SALMON1] * 3)

    def test_a_walk_that_starts_over_from_the_top_counts_its_stacks_again(self):
        test = ChooseIngredientTest()
        kitchen = test.paged(salmon_page=8)
        kitchen.page_of[test.SALMON3] = 10  # the stacks run over three pages: 8, 9 and 10
        kitchen.page_of[test.PERCH] = 12
        macros = SlotMacros(kitchen, kitchen)
        self.assertEqual(prepare(macros, ChosenSlot(test.CHOICE), 3, 1), (3, None))
        kitchen.turns.clear()
        kitchen.stack_list.drift = -2  # the later survey starts so high its turns run out among the stacks
        self.assertEqual(prepare(macros, ChosenSlot(test.CHOICE), 5, 1), (5, None))
        self.assertIn("top", kitchen.turns)
        self.assertGreaterEqual(kitchen.turns.count("down"), 11)  # past all three pages, not cut short at the top

    def test_a_misspelt_reserve_key_is_refused(self):
        recipes = Recipes.load()
        errors = []
        keep, _ = parse_reserve({"41002": {"kepp": {"1": 4}}}, recipes, errors=errors)
        self.assertEqual(keep, {})
        self.assertTrue(any("认不出的设置「kepp」" in error for error in errors), errors)

    def test_the_bar_at_its_most_is_not_taken_for_none(self):
        # Recorded frames: at MAX 5 the + is greyed, the − button is bright and the track yellow.
        vision = stove_vision(SimpleNamespace(), SimpleNamespace())
        button = SimpleNamespace(click_point=(1154, 668))
        frame = np.zeros((720, 1280, 3), np.uint8)
        observation = Observation(frame)
        self.assertFalse(vision._bar_shown(observation, button))  # type: ignore[arg-type]
        frame[664:673, 782:957] = (40, 200, 240)  # the yellow fill (BGR)
        self.assertTrue(vision._bar_shown(Observation(frame), button))  # type: ignore[arg-type]
        frame = np.zeros((720, 1280, 3), np.uint8)
        cv2.circle(frame, (752, 668), 15, (240, 245, 248), -1)  # the − button's face
        self.assertTrue(vision._bar_shown(Observation(frame), button))  # type: ignore[arg-type]

    def test_the_batch_is_set_after_all_when_the_bar_shows_after_one_picture_without_it(self):
        kitchen = ChooseIngredientTest().kitchen(slot=[], other=[])
        kitchen.other = []
        kitchen.no_bar = True
        real = kitchen.set_quantity

        def set_quantity(observation, button, target, **kwargs):
            result = real(observation, button, target, **kwargs)
            kitchen.no_bar = False  # the bar shows from the next picture on
            return result

        kitchen.set_quantity = set_quantity  # type: ignore[method-assign]
        kitchen.slot[:] = [ChooseIngredientTest.SALMON1] * 5
        macros = KitchenMacros(kitchen)
        run = cook_with(macros, max_portions=3, wait_for_menu=False)
        self.assertEqual(macros.batches[0], 3)
        self.assertEqual(run.portions, 3)
