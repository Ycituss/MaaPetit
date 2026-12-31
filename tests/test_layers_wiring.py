"""Assembly and L1 semantics of the refactored edition (draft v1.2).

- Assembly only constructs: one L1 adapter per callback, shared by every component, and
  no screenshot, input or record write while assembling.
- L1 commands are not sent / sent / uncertain; anything but "not sent" makes earlier
  observations stale for every component over the same adapter, and so does a focus change.
- An input aimed from a stale observation is refused unsent; aimed again from a fresh one, it goes.
- A stop raises ``TaskStopped`` before anything is sent.
- Read-only pictures are loaded once per process and shared; what changes is built per callback.
"""

import contextlib
import unittest
from functools import cached_property, wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent.layers.l1 import Command, Observation, Sent
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeCard, RecipePage, RecipeListVision
from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
from obsyc.agent.cooking.slots.l2.picker import IngredientPicker
from obsyc.agent.cooking import ingredient_pictures
from obsyc.agent.shared import item_icons
from obsyc.agent.layers.l3.checkpoint import Requirement, checkpoint
from obsyc.agent.cooking.stove.l3.cook_policy import PREPARE_REQUIRES
from obsyc.agent.cooking.wiring import (
    auto_cook as cooking_auto_cook,
    inventory_scan as cooking_inventory_scan,
    recipe_scan as cooking_recipe_scan,
)
from obsyc.agent.task_control import TaskStopped
from tests._packages import NO_SETTING, registered_tasks, start

FRAME = np.zeros((720, 1280, 3), np.uint8)


class FakeRuntime:
    def __init__(self, *, click=True, stopped=False):
        self.result = click
        self.stopped = stopped
        self.sent = []
        self.delays = []
        self.on_click = None  # called with the number of clicks so far, after each click

    def capture(self):
        return FRAME

    def click(self, x, y, *, post_delay=0.45):
        self.sent.append(("click", x, y))
        self.delays.append(post_delay)
        if self.on_click is not None:
            self.on_click(len(self.sent))
        result = self.result.pop(0) if isinstance(self.result, list) else self.result
        if isinstance(result, BaseException):
            raise result
        return result

    def scroll(self, x, y, **_):
        self.sent.append(("wheel", x, y))
        return True

    def press_key(self, key, **_):
        self.sent.append(("press", key))
        return True

    def swipe(self, *points, **_):
        self.sent.append(("swipe", *points))
        return True

    def move(self, x, y):
        self.sent.append(("move", x, y))
        return True

    def sleep(self, seconds):
        pass

    def log(self, text):
        pass


class OnlyLogs:
    """A fake L1 that a task can do nothing with but say something: any other use fails the test."""

    def __init__(self):
        self.said = []

    def log(self, text):
        self.said.append(text)

    def __getattr__(self, name):
        raise AssertionError(f"used L1 before the task had begun: {name}")


class AssemblyTest(unittest.TestCase):

    def test_each_callback_builds_one_adapter_and_uses_nothing_before_the_task_begins(self):
        """Started with a setting that it does not know, a task ends before it begins: what was done until then is putting it
        together. It looks at nothing and writes nothing, and does so for every callback anew."""
        for name, action in registered_tasks().items():
            with self.subTest(name), \
                    patch("obsyc.agent.shared.account_files.LockedFiles.save", side_effect=AssertionError):
                for ops in (OnlyLogs(), OnlyLogs()):
                    self.assertEqual(start(action, {NO_SETTING: True}, ops), (False, 1))
                    self.assertEqual(len(ops.said), 1)

    def test_an_adapter_too_many_and_a_look_too_early_are_seen(self):
        """A second adapter does not hear of the clicks of the first one, and what is looked at before the task began was not asked for.
        Which functions put a task together, and which parts wait until they are needed, is up to the feature."""
        def begins_right(run):
            action = type("Action", (), {"run": wraps(run)(lambda *_: None)})
            return start(action, {NO_SETTING: True}, OnlyLogs()) == (False, 1)

        def task(ops, argv):
            ops.log(f"认不出的设置「{[*argv.custom_action_param][0]}」")
            return False

        class LaterOn:
            def __init__(self, ops):
                self.log, self._ops = ops.log, ops

            @cached_property
            def menu(self):
                return self._ops.observe()

        self.assertTrue(begins_right(lambda self, context, argv: task(LaterOn(runtime_adapter.runtime_ops(context)), argv)))
        self.assertFalse(begins_right(lambda self, context, argv: task([runtime_adapter.runtime_ops(context) for _ in range(2)][0], argv)))
        with self.assertRaisesRegex(AssertionError, "used L1 before the task had begun: observe"):
            begins_right(lambda self, context, argv: task(runtime_adapter.runtime_ops(context).observe(), argv))


class KitchenOnDemandTest(unittest.TestCase):
    """Auto cook builds what it uses: the selected dish only the cooking screen; the recipe list,
    the slot picker and free cooking when a plan first asks, once, over one L1."""

    def test_the_selected_dish_builds_neither_the_recipe_list_nor_the_slot_picker(self):
        from contextlib import contextmanager

        from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
        from obsyc.agent.cooking.stove.l3.cook import CookRun
        from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
        from obsyc.agent.cooking.wiring import kitchen as cooking

        @contextmanager
        def overlay():
            yield lambda *args, **kwargs: None

        ops = SimpleNamespace(stopped=False, overlay=overlay, log=lambda text: None)
        heavy = ("DishAtlas", "ingredient_pictures", "IngredientPicker", "RecipeListVision",
                 "IngredientListVision", "FreeCookingVision")
        with contextlib.ExitStack() as stack:
            built = {name: stack.enter_context(patch.object(cooking, name)) for name in heavy}
            stoves = stack.enter_context(patch.object(cooking, "CookingStoveVision", wraps=CookingStoveVision))
            stack.enter_context(patch("obsyc.agent.cooking.plans.l4.auto_cook.run_single",
                                      return_value=CookRun(rounds=2, stop_reason="ingredients_exhausted")))
            stack.enter_context(patch("obsyc.agent.telemetry.record_task_metrics"))
            kitchen = cooking.kitchen(ops)  # type: ignore[arg-type]
            self.assertTrue(auto_cook_task(kitchen, {}))
            self.assertEqual({name: mock.call_count + mock.load.call_count for name, mock in built.items()},
                             dict.fromkeys(heavy, 0))
            # A plan builds them when first asked, once, and there is one stove.
            for _ in range(2):
                self.assertIsNotNone(kitchen.recipe_list)
                self.assertIsNotNone(kitchen.free)
                self.assertIsNotNone(kitchen.stove.slots)
            self.assertEqual((built["DishAtlas"].load.call_count, built["IngredientListVision"].call_count,
                              built["IngredientPicker"].call_count, built["FreeCookingVision"].call_count), (1, 1, 1, 1))
            # The ingredient pictures come from the shared loader: the inventory and the picker ask it.
            self.assertEqual(built["ingredient_pictures"].call_count, 2)
            self.assertEqual(stoves.call_count, 1)
            self.assertIs(built["FreeCookingVision"].call_args.args[0], ops)


class CommandTest(unittest.TestCase):
    def test_three_states(self):
        ops = RuntimeOps(FakeRuntime(click=True))
        sent = ops.click(1, 2, basis=ops.observe())
        self.assertEqual(sent.state, Sent.SENT)
        self.assertTrue(sent.sent)
        ops = RuntimeOps(FakeRuntime(click=False))
        uncertain = ops.click(1, 2, basis=ops.observe())
        self.assertEqual(uncertain.state, Sent.UNCERTAIN)
        # It may have reached the game: callers look before retrying.
        self.assertEqual((uncertain.sent, uncertain.uncertain, uncertain.not_sent), (False, True, False))
        ops = RuntimeOps(SimpleNamespace(stopped=False, capture=lambda: FRAME))
        not_sent = ops.drag((0, 0), (1, 1), duration_ms=100, basis=ops.observe())
        self.assertEqual(not_sent.state, Sent.NOT_SENT)
        self.assertTrue(not_sent.not_sent)

    def test_a_drag_reports_its_release(self):
        runtime = SimpleNamespace(stopped=False, capture=lambda: FRAME, swipe=lambda *a, **k: True)
        ops = RuntimeOps(runtime)
        self.assertIs(ops.drag((0, 0), (1, 1), duration_ms=100, basis=ops.observe()).released, True)
        runtime.swipe = lambda *a, **k: False
        self.assertIsNone(ops.drag((0, 0), (1, 1), duration_ms=100, basis=ops.observe()).released)

    def test_a_stop_raises_before_anything_is_sent(self):
        runtime = FakeRuntime(stopped=True)
        with self.assertRaises(TaskStopped):
            RuntimeOps(runtime).click(1, 2, basis=Observation(FRAME))
        self.assertEqual(runtime.sent, [])

    def test_a_command_that_raises_still_makes_observations_stale(self):
        ops = RuntimeOps(FakeRuntime(click=RuntimeError("lost")))
        observation = ops.observe()
        with self.assertRaises(RuntimeError):
            ops.click(1, 2, basis=observation)
        self.assertFalse(ops.is_current(observation))

    def test_command_values(self):
        self.assertTrue(Command(Sent.NOT_SENT).not_sent)
        self.assertTrue(Command(Sent.UNCERTAIN).uncertain)
        self.assertTrue(Command(Sent.SENT).sent)

    def test_a_command_has_no_truth_value(self):
        # "Uncertain" is neither yes nor no; a truth test would hide which one the caller meant.
        for state in Sent:
            with self.subTest(state), self.assertRaises(TypeError):
                bool(Command(state))


class RepeatClickTest(unittest.TestCase):
    """``click_repeat``: one basis check, then a fixed-pace run at one point, sent only when whole."""

    def test_the_basis_is_checked_once_and_every_click_goes_at_the_given_pace(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        command = ops.click_repeat(5, 6, times=4, interval=0.12, basis=seen)
        self.assertEqual((command.state, command.focus_lost, command.stale), (Sent.SENT, False, False))
        self.assertEqual(runtime.sent, [("click", 5, 6)] * 4)
        self.assertEqual(runtime.delays, [0.12] * 4)
        self.assertFalse(ops.is_current(seen))  # it reached the game: look again before trusting a picture

    def test_a_stale_basis_sends_nothing(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        old = ops.observe()
        ops.invalidate()
        command = ops.click_repeat(5, 6, times=3, basis=old)
        self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, True))
        self.assertEqual(runtime.sent, [])

    def test_no_clicks_asked_sends_nothing(self):
        runtime = FakeRuntime()
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        self.assertTrue(ops.click_repeat(5, 6, times=0, basis=seen).not_sent)
        self.assertEqual(runtime.sent, [])
        self.assertTrue(ops.is_current(seen))

    def test_a_refused_click_ends_the_run_uncertain(self):
        runtime = FakeRuntime(click=[True, False, True, True])
        ops = RuntimeOps(runtime)
        command = ops.click_repeat(5, 6, times=4, basis=ops.observe())
        self.assertEqual((command.state, command.focus_lost), (Sent.UNCERTAIN, False))
        self.assertEqual(len(runtime.sent), 2)  # nothing after the refused one

    def test_a_focus_change_ends_the_run_uncertain_with_focus_lost(self):
        session = SimpleNamespace(generation=1)
        runtime = FakeRuntime()

        def lose_focus(clicks):
            if clicks == 2:
                session.generation += 1

        runtime.on_click = lose_focus
        with patch.object(runtime_adapter, "active_session", return_value=session):
            ops = RuntimeOps(runtime)
            seen = ops.observe()
            command = ops.click_repeat(5, 6, times=5, basis=seen)
        self.assertEqual((command.state, command.focus_lost), (Sent.UNCERTAIN, True))
        self.assertEqual(len(runtime.sent), 2)

    def test_a_stop_before_the_first_click_raises_and_one_midway_raises_too(self):
        runtime = FakeRuntime(stopped=True)
        with self.assertRaises(TaskStopped):
            RuntimeOps(runtime).click_repeat(5, 6, times=3, basis=Observation(FRAME))
        self.assertEqual(runtime.sent, [])
        runtime = FakeRuntime()

        def stop(clicks):
            runtime.stopped = clicks == 2

        runtime.on_click = stop
        ops = RuntimeOps(runtime)
        seen = ops.observe()
        with self.assertRaises(TaskStopped):
            ops.click_repeat(5, 6, times=5, basis=seen)
        self.assertEqual(len(runtime.sent), 2)
        self.assertFalse(ops.is_current(seen))

    def test_a_click_that_raises_still_makes_observations_stale(self):
        ops = RuntimeOps(FakeRuntime(click=[True, RuntimeError("lost")]))
        seen = ops.observe()
        with self.assertRaises(RuntimeError):
            ops.click_repeat(5, 6, times=3, basis=seen)
        self.assertFalse(ops.is_current(seen))


class FallbackTest(unittest.TestCase):
    """L2 fallbacks over the real adapter, where a refused input comes back uncertain."""

    def setUp(self):
        # The foreground retry exists on Windows only (tests/test_layers_platforms.py covers the rest).
        windows = patch.object(runtime_adapter, "WINDOWS", True)
        windows.start()
        self.addCleanup(windows.stop)

    def test_a_list_that_a_drag_does_not_move_is_turned_by_the_foreground_wheel(self):
        wheel = []

        def native(rt, x, y, wheel_delta=0, **kwargs):
            wheel.append(kwargs.get("wheel", wheel_delta))
            return True

        runtime = FakeRuntime()
        runtime.swipe = lambda *args, **kwargs: False  # refused midway: uncertain
        ops = RuntimeOps(runtime)
        cards = RecipeListVision(ops).card_list
        with patch("obsyc.agent.layers.l1.runtime_adapter.native_input", side_effect=native):
            self.assertFalse(cards.scroll(ops.observe(), upward=False, other_way=False, half=False).sure)
            self.assertEqual(wheel, [])  # somebody has to look first
            self.assertTrue(cards.scroll(ops.observe(), upward=False, other_way=True, half=False).sure)
        self.assertEqual(wheel, [-480])

    def test_an_uncertain_foreground_click_is_followed_by_a_click_only_if_nothing_changed(self):
        for header, clicks in ((["水果类"] * 4 + ["全部"], 2), (["水果类"] * 3 + ["全部"] * 2, 1)):
            with self.subTest(header=header):
                runtime = FakeRuntime()
                inventory = IngredientListVision(RuntimeOps(runtime), SimpleNamespace())  # type: ignore[arg-type]
                labels = iter(header)
                with patch("obsyc.agent.layers.l1.runtime_adapter.native_input", return_value=False), \
                        patch.object(IngredientListVision, "category", side_effect=lambda *a: next(labels)), \
                        patch("obsyc.agent.cooking.ingredients.l2.ingredient_list.strip_position", return_value=(300, False)):
                    inventory.select_category(0, "全部")
                self.assertEqual([name for name, *_ in runtime.sent], ["click"] * clicks)


def slot_picker(ops) -> IngredientPicker:
    """One that clicks where it is told to."""
    return IngredientPicker(ops, None, SimpleNamespace(atlas=None, by_name={}))  # type: ignore[arg-type]


class ValidityTest(unittest.TestCase):
    def test_an_input_through_one_component_makes_the_others_observations_stale(self):
        ops = RuntimeOps(FakeRuntime())
        recipe_list = RecipeListVision(ops)
        seen = recipe_list.observe()
        self.assertTrue(ops.is_current(seen))
        self.assertTrue(slot_picker(ops).click(seen, (9, 9)).sent)
        self.assertFalse(ops.is_current(seen))
        self.assertTrue(ops.is_current(recipe_list.observe()))

    def test_not_sent_leaves_observations_current(self):
        ops = RuntimeOps(SimpleNamespace(stopped=False, capture=lambda: FRAME))
        seen = ops.observe()
        ops.drag((0, 0), (1, 1), duration_ms=100, basis=seen)
        ops.move(1, 1, basis=seen)
        self.assertTrue(ops.is_current(seen))

    def test_a_focus_change_makes_observations_stale(self):
        session = SimpleNamespace(generation=1)
        with patch.object(runtime_adapter, "active_session", return_value=session):
            ops = RuntimeOps(FakeRuntime())
            seen = ops.observe()
            session.generation = 2
            self.assertFalse(ops.is_current(seen))

    def test_unseen_work_and_foreign_observations_are_stale(self):
        ops = RuntimeOps(FakeRuntime())
        seen = ops.observe()
        ops.invalidate()
        self.assertFalse(ops.is_current(seen))
        self.assertFalse(ops.is_current(Observation(FRAME)))


class StaleBasisTest(unittest.TestCase):
    """Over the real adapter: an input aimed from a picture that no longer holds never reaches the game."""

    CARD = RecipeCard((200, 300), 1, False)

    def setUp(self):
        self.runtime = FakeRuntime()
        self.ops = RuntimeOps(self.runtime)
        self.recipe_list = RecipeListVision(self.ops)
        self.picker = slot_picker(self.ops)

    def test_a_click_from_a_picture_another_component_sent_input_after_is_refused(self):
        seen = self.ops.observe()  # A looks at the cooking screen
        self.recipe_list.card_list.scroll(self.recipe_list.observe(), upward=False, other_way=False, half=False)  # B turns the recipe list
        received = list(self.runtime.sent)
        command = self.picker.click(seen, (9, 9))  # A clicks from its old picture
        self.assertEqual((command.state, command.stale), (Sent.NOT_SENT, True))
        self.assertEqual(self.runtime.sent, received)  # the game got nothing
        self.assertTrue(self.picker.click(self.ops.observe(), (9, 9)).sent)  # looked again: it goes
        self.assertEqual(len(self.runtime.sent), len(received) + 1)

    def test_a_click_from_before_a_focus_loss_and_return_is_refused(self):
        session = SimpleNamespace(generation=1)
        with patch.object(runtime_adapter, "active_session", return_value=session):
            seen = self.ops.observe()
            session.generation += 1  # focus lost
            session.generation += 1  # and back
            self.assertTrue(self.picker.click(seen, (9, 9)).stale)
            self.assertEqual(self.runtime.sent, [])
            self.assertTrue(self.picker.click(self.ops.observe(), (9, 9)).sent)
        self.assertEqual(len(self.runtime.sent), 1)

    def test_a_closed_loop_action_looks_again_and_aims_from_the_new_picture(self):
        old = self.recipe_list.observe()
        self.assertTrue(self.picker.click(self.ops.observe(), (9, 9)).sent)  # makes ``old`` stale
        page = RecipePage((RecipeCard((201, 300), 1, False),), 0, None)
        with patch.object(self.recipe_list, "page", return_value=page), \
                patch("obsyc.agent.cooking.recipes.l2.recipe_list.card_selected", return_value=True):
            self.assertIsNotNone(self.recipe_list.select(old, self.CARD))
        self.assertEqual([name for name, *_ in self.runtime.sent], ["click", "click"])
        self.assertEqual(self.runtime.sent[-1], ("click", 201, 300))  # aimed from the fresh picture

    def test_every_aimed_command_checks_its_basis(self):
        old = self.ops.observe()
        self.ops.invalidate()
        commands = {
            "click": lambda: self.ops.click(1, 2, basis=old),
            "click_repeat": lambda: self.ops.click_repeat(1, 2, times=3, basis=old),
            "click_panel": lambda: self.ops.click_panel(1, 2, basis=old),
            "native_click": lambda: self.ops.native_click(1, 2, basis=old),
            "wheel": lambda: self.ops.wheel(1, 2, dy=1, ticks=1, basis=old),
            "native_wheel": lambda: self.ops.native_wheel(1, 2, delta=1, basis=old),
            "drag": lambda: self.ops.drag((1, 2), (3, 4), duration_ms=10, basis=old),
            "move": lambda: self.ops.move(1, 2, basis=old),
        }
        with patch("obsyc.agent.layers.l1.runtime_adapter.native_input") as native, \
                patch("obsyc.agent.game_view.click_panel") as panel:
            for name, send in commands.items():
                with self.subTest(name):
                    self.assertTrue(send().stale)
        self.assertEqual((self.runtime.sent, native.call_count, panel.call_count), ([], 0, 0))
        self.assertFalse(self.ops.click(1, 2, basis=self.ops.observe()).stale)
        self.assertTrue(self.ops.press(27).sent)  # aims at nothing

    def test_a_stop_still_raises_before_the_basis_is_looked_at(self):
        old = self.ops.observe()
        self.runtime.stopped = True
        with self.assertRaises(TaskStopped):
            self.ops.click(1, 2, basis=old)


class SharedResourceTest(unittest.TestCase):
    """Two callbacks share the read-only pictures and nothing that changes during a run."""

    def setUp(self):
        ingredient_pictures._ingredient_pictures.cache_clear()
        item_icons._icon_atlas.cache_clear()

    def build(self):
        macros = cooking_inventory_scan.assemble(object())
        macros.expect_ingredients({0: frozenset({"小麦", "玉米"})})
        return macros, cooking_recipe_scan.assemble(object())

    def test_atlases_are_read_once_per_process(self):
        opened = []
        load = np.load

        def counting(file, *args, **kwargs):
            opened.append(Path(file).name)
            return load(file, *args, **kwargs)

        with patch.object(runtime_adapter, "runtime_ops", side_effect=lambda context: OnlyLogs()), \
                patch("numpy.load", side_effect=counting):
            (inventory, recipe_list), first = self.build(), list(opened)
            (inventory2, catalog2), second = self.build(), opened[len(first):]
        # The first callback loads each atlas.
        self.assertEqual(sorted(first), ["cuisine_dish_icons.npz", "cuisine_ingredient_icons.npz"])
        self.assertEqual(second, [])
        shared = inventory._vision._pictures
        self.assertIs(inventory2._vision._pictures, shared)
        self.assertIs(catalog2._recipe_list._dishes._icons, recipe_list._recipe_list._dishes._icons)
        # What changes during a run is the callback's own.
        self.assertIsNot(inventory2._vision, inventory._vision)
        self.assertIsNot(inventory2._vision._digits, inventory._vision._digits)
        self.assertIsNot(inventory2._vision._matcher, inventory._vision._matcher)
        self.assertIsNot(catalog2._recipe_list._dishes, recipe_list._recipe_list._dishes)

    def test_shared_pictures_cannot_be_changed(self):
        ingredients = ingredient_pictures.ingredient_pictures()
        dishes = item_icons.icon_atlas(item_icons.DISH_ATLAS).by_name
        arrays = [ingredients.icons, next(iter(ingredients.by_name.values())), ingredients.atlas.templates[0],
                  next(iter(ingredients.atlas.backgrounds.values())), next(iter(dishes.values()))]
        for array in arrays:
            with self.subTest(shape=array.shape), self.assertRaises(ValueError):
                array[0] = 0
        with self.assertRaises(TypeError):
            dishes["新菜"] = ingredients.icons[0]  # type: ignore[index]


class CheckpointTest(unittest.TestCase):
    REQUIRES = (Requirement("a", "甲", "no_a"), Requirement("b", "乙", "no_b"), Requirement("c", "丙", "no_c"))

    def test_evidence_is_asked_in_order_and_only_until_one_fails(self):
        asked = []

        def fact(name, value):
            return lambda: asked.append(name) or value

        verdict = checkpoint(self.REQUIRES, {"a": fact("a", True), "b": fact("b", False), "c": fact("c", True)})
        self.assertEqual((verdict.go, verdict.failed.reason if verdict.failed else None), (False, "no_b"))
        self.assertEqual(asked, ["a", "b"])  # the third check could not change the decision
        self.assertTrue(checkpoint(self.REQUIRES, {k: (lambda: True) for k in "abc"}).go)

    def test_not_enough_evidence_is_neither_go_nor_a_failure_reason_to_act_on(self):
        verdict = checkpoint(self.REQUIRES, {"a": lambda: None, "b": lambda: True, "c": lambda: True})
        self.assertFalse(verdict.go)
        self.assertTrue(verdict.unsure)

    def test_the_stove_declares_what_a_round_needs(self):
        self.assertEqual([r.reason for r in PREPARE_REQUIRES],
                         ["hq_warning_modal", "cooking_ui_closed", "ingredients_exhausted", "daily_proficiency_full"])


if __name__ == "__main__":
    unittest.main()
