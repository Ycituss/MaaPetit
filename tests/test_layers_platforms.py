"""The refactored cooking layers over the real ``Runtime`` on Linux and macOS controllers: every
click, drag and wheel tick reaches the platform's own input, and what exists only on Windows is
reported as not sent. The controllers are fakes; no physical event is posted."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent.daily import runtime as runtime_module
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_keys import GameKeys
from obsyc.agent.mac import pointer, window
from obsyc.agent.mac.controller import MacController
from obsyc.agent.mac.input import MacForegroundInput
from obsyc.agent.navigation.controller import LinuxForegroundInput
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.layers.l1.ops import Sent
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeListVision
from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.task_control import TaskStopped

FRAME = np.zeros((720, 1280, 3), np.uint8)
INVENTORY = "obsyc.agent.cooking.ingredients.l2.ingredient_list"


class Job:
    succeeded = True

    def wait(self):
        return self


class LinuxController:
    """What ObsycFramework's Linux controller offers; ``refused`` names inputs that fail."""

    connected = True

    def __init__(self):
        self.info = {"type": "linux"}
        self.events = []
        self.refused = set()

    def _post(self, name, *args):
        self.events.append((name, *args))
        job = Job()
        job.succeeded = name not in self.refused
        return job

    def post_click(self, x, y):
        return self._post("click", x, y)

    def post_click_key(self, key):
        return self._post("key", key)

    def post_key_down(self, key):
        return self._post("key", key, True)

    def post_key_up(self, key):
        return self._post("key", key, False)

    def post_touch_down(self, x, y, contact=0):
        return self._post("down", x, y)

    def post_touch_move(self, x, y, contact=0):
        return self._post("move", x, y)

    def post_touch_up(self, contact=0):
        return self._post("up")

    def post_swipe(self, x1, y1, x2, y2, duration, contact=0):
        return self._post("swipe", x1, y1, x2, y2)

    def post_scroll(self, dx, dy):
        return self._post("wheel", dy)


def runtime_over(controller, adapter) -> Runtime:
    """A ``Runtime`` without its game: the frame is blank, the input path is the real one."""
    runtime = Runtime.__new__(Runtime)
    runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    runtime.controller = controller
    runtime.allow_background = False
    runtime.game_keys = GameKeys()
    runtime._input = adapter
    runtime.capture = lambda **_: FRAME  # type: ignore[method-assign]
    runtime.log = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return runtime


class PlatformCases:
    """The checks both systems share. ``events`` lists what reached the platform's input."""

    CLICK, DRAG = "click", "swipe"  # the event a click and a drag without an end hold start with
    runtime: Runtime
    events: list

    def setUp(self):
        off_windows = patch.object(runtime_adapter, "WINDOWS", False)
        off_windows.start()
        self.addCleanup(off_windows.stop)  # type: ignore[attr-defined]
        self.connect()
        self.ops = RuntimeOps(self.runtime)

    def connect(self):
        raise NotImplementedError

    def names(self):
        return [event[0] for event in self.events]

    def test_the_windows_only_retry_is_not_sent_and_nothing_is_disturbed(self):
        seen = self.ops.observe()
        for command in (self.ops.native_click(1, 2, basis=seen), self.ops.native_wheel(1, 2, delta=-480, basis=seen)):
            self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, False))
        self.assertEqual(self.events, [])
        self.assertTrue(self.ops.is_current(seen))  # nothing went out: the picture still holds
        self.ops.invalidate()
        self.assertTrue(self.ops.native_click(1, 2, basis=seen).stale)
        self.runtime.context.tasker.stopping = True
        with self.assertRaises(TaskStopped):
            self.ops.native_wheel(1, 2, delta=-480, basis=seen)

    def test_a_picture_is_out_of_date_after_an_input_of_the_tasks_own(self):
        """A task that uses the common parts goes on clicking through its ``Runtime`` in between, and need not say so."""
        rt = self.runtime
        inputs = {
            "click": lambda: rt.click(5, 6, post_delay=0), "click_box": lambda: rt.click_box((1, 2, 8, 8), post_delay=0),
            "click_panel": lambda: rt.click_panel(5, 6, post_delay=0), "click_hud": lambda: rt.click_hud(5, 6, post_delay=0),
            "swipe": lambda: rt.swipe(1, 200, 1, 90, duration_ms=80, end_hold_ms=0, post_delay=0),
            "scroll": lambda: rt.scroll(5, 6, dy=-120, post_delay=0), "move": lambda: rt.move(5, 6),
            "press_key": lambda: rt.press_key("menu", post_delay=0), "hold_key": lambda: rt.hold_key("forward", 0.01),
        }
        for name, send in inputs.items():
            with self.subTest(name):
                seen = self.ops.observe()
                self.assertTrue(self.ops.is_current(seen))
                send()
                self.assertFalse(self.ops.is_current(seen))
                before = len(self.events)
                self.assertTrue(self.ops.click(1, 2, basis=seen).stale)
                self.assertEqual(len(self.events), before)  # nothing is aimed from the old picture
        for name, during in (("foreground_click", rt.foreground_click(5, 6)), ("pressed_keys", rt.pressed_keys(["forward"]))):
            with self.subTest(name):
                seen = self.ops.observe()
                with during:
                    self.assertFalse(self.ops.is_current(seen))
                    held = self.ops.observe()
                self.assertEqual(self.ops.is_current(held), name == "foreground_click")  # the click was over before that look

    def test_two_parts_of_a_task_need_not_share_an_adapter(self):
        other = RuntimeOps(self.runtime)
        seen = self.ops.observe()
        other.click(5, 6, basis=other.observe())
        self.assertFalse(self.ops.is_current(seen))

    def test_the_recipe_list_is_turned_by_a_drag_that_is_held_at_its_end(self):
        cards = RecipeListVision(self.ops).card_list
        self.assertTrue(cards.scroll(self.ops.observe(), upward=False, other_way=False, half=False).sure)
        names = self.names()
        self.assertEqual((names.count("down"), names.count("up"), names.count("wheel")), (1, 1, 0))
        self.assertLess(names.index("down"), names.index("up"))

    def test_the_other_way_to_turn_the_recipe_list_is_the_ordinary_wheel(self):
        cards = RecipeListVision(self.ops).card_list
        self.assertTrue(cards.scroll(self.ops.observe(), upward=False, other_way=True, half=False).sure)
        self.assertEqual([event for event in self.events if event[0] == "wheel"], [("wheel", -120)] * 3)

    def test_a_missed_category_click_is_repeated(self):
        inventory = IngredientListVision(self.ops, SimpleNamespace())  # type: ignore[arg-type]
        labels = iter(["水果类"] * 3 + ["全部"])
        with patch.object(IngredientListVision, "category", side_effect=lambda *_: next(labels)), \
                patch(f"{INVENTORY}.strip_position", return_value=(300, False)):
            inventory.select_category(0, "全部")
        self.assertEqual(self.names().count(self.CLICK), 2)

    def test_the_list_of_stacks_is_turned_by_its_thumb_and_the_other_way_by_hand(self):
        stacks = IngredientListVision(self.ops, SimpleNamespace()).stack_list  # type: ignore[arg-type]
        for other_way, begins in ((False, self.DRAG), (True, "down")):  # by hand it is held at the end
            self.events.clear()
            with patch.object(StackList, "thumb", return_value=(300, 400)):
                self.assertTrue(stacks.scroll(self.ops.observe(), upward=False, other_way=other_way, half=False).sure)
            self.assertIn(begins, self.names())
            self.assertNotIn("wheel", self.names())


class LinuxTest(PlatformCases, unittest.TestCase):
    def connect(self):
        controller = LinuxController()
        self.events = controller.events
        self.controller = controller
        self.runtime = runtime_over(controller, LinuxForegroundInput(controller, lambda: False, bindings=GameKeys()))  # type: ignore[arg-type]

    def test_a_wheel_that_does_not_go_out_leaves_it_open_whether_the_list_moved(self):
        self.controller.refused = {"wheel"}
        cards = RecipeListVision(self.ops).card_list
        self.assertFalse(cards.scroll(self.ops.observe(), upward=False, other_way=True, half=False).sure)


class MacTest(PlatformCases, unittest.TestCase):
    """The window sits at (100, 200) and shows the 1280x720 picture at half its size (Retina)."""

    CLICK = DRAG = "down"
    BOUNDS = (100, 200, 640, 360)

    def connect(self):
        self.events = []
        identity = {"kCGWindowNumber": 42, "kCGWindowOwnerPID": 123, "kCGWindowName": "星布谷地", "kCGWindowIsOnscreen": True}
        for target, name, value in (
            (window, "window_info", lambda *_: identity),
            (window, "foreground", lambda *_: True),
            (window, "on_screen", lambda *_: True),
            (window, "bounds", lambda *_: self.BOUNDS),
            (pointer, "move", lambda x, y, **_: self.record("move", x, y)),
            (pointer, "button", lambda button, down, point=None: self.record("down" if down else "up")),
            (pointer, "scroll", lambda dx, dy: self.record("wheel", dy)),
            (pointer, "key", lambda code, down: self.record("key", code, down)),
        ):
            patcher = patch.object(target, name, side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        controller = MacController(SimpleNamespace(info={"type": "macos", "window_id": 42}))
        controller.frame_size = (1280, 720)
        self.runtime = runtime_over(controller, MacForegroundInput(controller, lambda: False))

    def record(self, *event):
        self.events.append(event)
        return True

    def test_points_land_inside_the_window(self):
        self.assertTrue(self.ops.click(640, 360, basis=self.ops.observe()).sent)
        self.assertEqual(self.events[0], ("move", 420.0, 380.0))
        RecipeListVision(self.ops).card_list.scroll(self.ops.observe(), upward=False, other_way=False, half=False)
        left, top, width, height = self.BOUNDS
        for name, *point in self.events:
            if name == "move":
                self.assertTrue(left <= point[0] < left + width and top <= point[1] < top + height, point)


class InputTest(unittest.TestCase):
    SENDS = {"click_window_pos", "swipe_window_pos", "scroll_window_pos", "click_window_key", "pulse_key_brief_focus", "click_mouse",
             "mouse_down", "wheel_tick", "input_character", "hold", "pressed_many", "_down", "swipe_controller", "scroll_controller"}

    def test_every_way_out_of_the_runtime_is_counted(self):
        """``Runtime.inputs`` tells whoever keeps a picture that something went out. A new kind of input asks
        ``_foreground_guard`` first, which counts it, or calls ``_count_input``."""
        tree = ast.parse(inspect.getsource(runtime_module))
        body = next(node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        calls = {method.name: {node.func.attr if isinstance(node.func, ast.Attribute) else ast.unparse(node.func)
                               for node in ast.walk(method) if isinstance(node, ast.Call)}
                 for method in body if isinstance(method, ast.FunctionDef)}

        def sends(name):
            return any(call in self.SENDS or call.startswith("post_") and call != "post_screencap" for call in calls[name])

        def counted(name):
            """Itself, or all that use it: a part of an input that was counted already."""
            users = [user for user in calls if name in calls[user]]
            return bool(calls[name] & {"_foreground_guard", "_count_input"}) or bool(users) and all(map(counted, users))

        sending = {name for name in calls if sends(name)}
        self.assertLessEqual({"click", "swipe", "scroll", "press_key", "move", "hold_key", "_tap_food"}, sending)
        self.assertEqual({name for name in sending if not counted(name)}, set())


if __name__ == "__main__":
    unittest.main()
