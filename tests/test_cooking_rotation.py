"""自动做菜 with several ingredients chosen for a slot (``cooking.stove.l4.rotation``): the real stove and
slot macros over the slot list of ``test_cooking_auto_cook.FakeKitchen``."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.shares import slots_out
from obsyc.agent.cooking.stock.units import QUALITIES, StackKey
from obsyc.agent.cooking.stove.l3.cook import CookEnded, CookRules, CookRun
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.cooker import DishOrder, NotCooked, SlotPick
from obsyc.agent.cooking.dish.l4.endings import GOES_ON, outcome, then
from obsyc.agent.cooking.plans.l4.limits import Limit, Limits, Reserve
from obsyc.agent.cooking.plans.l4.options import Settings
from obsyc.agent.cooking.plans.l4.plan import PlanEntry, parse_plan
from obsyc.agent.cooking.plans.l4.reserve import log_reserve
from obsyc.agent.cooking.stove.l4.rotation import MAX_MISSES, Rotation, enough, listed
from obsyc.agent.cooking.free.l4.free_dish import FreeDishes
from obsyc.agent.cooking.stove.l4.cooker import StoveCooker
from obsyc.agent.task_control import TaskStopped
from tests import test_cooking_auto_cook as kitchen_tests
from tests.cooking_task_parts import FakeAccount, at_stove

BLUE, SALMON, PERCH = "蓝带荷包鱼", "鲑鱼", "黄脚立"
AT = {BLUE: kitchen_tests.ChooseIngredientTest.BLUE, SALMON: kitchen_tests.ChooseIngredientTest.SALMON1,
      PERCH: kitchen_tests.ChooseIngredientTest.PERCH}
FakeKitchen, KitchenMacros = kitchen_tests.FakeKitchen, kitchen_tests.KitchenMacros


class CookRotatingTest(unittest.TestCase):
    RECIPES = Recipes({"鱼汤": "simple"}, {"鱼汤": [[BLUE, SALMON, PERCH, "金鱼"], [PERCH, SALMON, BLUE]]},
                      quality={BLUE: 0, SALMON: 0, PERCH: 0, "金鱼": 3}, dish_quality={"鱼汤": "normal"},
                      tags={name: ("any_fish",) for name in (BLUE, SALMON, PERCH, "金鱼")})

    def kitchen(self, *, blue=20, salmon=7, perch=40):
        stock = {BLUE: blue, SALMON: salmon, PERCH: perch}
        return FakeKitchen({AT[name]: (name, 1, 0, count) for name, count in stock.items() if count},
                           [AT[BLUE]] * (5 if blue else 0), [AT[PERCH]] * 5)

    def cook(self, kitchen, chosen, portions, *, keep=None, units=None, max_quality="blue", caps=None, fill=False):
        """``chosen``: slot → names; ``units``: what the inventory record says (left out: no record),
        all of 1★ unless by star level; ``caps``: slot → the group's star limits by name. ``fill``: up
        to the day's proficiency, on a day that never shows as full."""
        macros = KitchenMacros(kitchen)
        choices = tuple(SlotPick(index, tuple(names), tuple((caps or {}).get(index, {}).items())) for index, names in chosen.items())

        def known(name, ranks, allowed):
            count = (units or {}).get(name)
            if isinstance(count, dict):
                return {stars: n for stars, n in count.items() if allowed.takes(StackKey(0, stars, name))}, True
            count, sure = count if isinstance(count, tuple) else (count or 0, count is not None)
            return {1: count}, sure

        account = FakeAccount() if units is None else FakeAccount(usable=known, count=lambda name, rank: units.get(name))
        kitchen.dish_status = lambda observation, button: "cookable"
        said: list[str] = []
        settings = Settings(CookRules(stop_when_daily_full=fill), limits=Limits(keep or {}, QUALITIES.index(max_quality)))
        try:
            run, _ = StoveCooker(at_stove(macros, account, settings), self.RECIPES).cook(  # type: ignore[arg-type]
                DishOrder("鱼汤", portions, choices), settings.limits, said.append)
        except NotCooked as refused:
            return CookRun(), str(refused), macros, said
        return run, None, macros, said

    def test_one_runs_out_and_the_next_round_uses_the_next(self):
        kitchen = self.kitchen(salmon=7)
        run, refused, macros, said = self.cook(kitchen, {0: [SALMON, BLUE]}, 12)
        self.assertEqual([text for text in said if "格选择" in text],
                         [f"正在为第 1 格选择「{name}」" for name in (SALMON, BLUE)])
        self.assertIsNone(refused)
        # 7 salmon make 5 + 2, never mixed with another fish; the 5 left to cook use the blue one.
        self.assertEqual((run.stop_reason, run.portions, macros.batches), ("portions_reached", 12, [5, 2, 5]))
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (0, 15))
        self.assertEqual([text for text in said if text.startswith("已做")],
                         ["已做 5/12 份（1 轮）", "已做 7/12 份（2 轮）", "已做 12/12 份（3 轮）"])

    def test_chosen_slots_share_the_usable_stock_after_reserves(self):
        for slots in (1, 2):
            kitchen = self.kitchen(salmon=13)
            run, refused, _, _ = self.cook(kitchen, {i: [SALMON] for i in range(slots)}, 20,
                                            keep={SALMON: Reserve(total=4)})
            self.assertEqual((refused, run.portions), (None, 9 // slots))
            self.assertEqual(kitchen.stacks[AT[SALMON]][3], 13 - run.portions * slots)

    def test_without_a_target_it_cooks_until_every_one_is_used_up(self):
        kitchen = self.kitchen(salmon=3, blue=4)
        run, refused, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 0)
        self.assertEqual((refused, run.stop_reason, macros.batches), (None, "ingredients_exhausted", [3, 4]))
        self.assertIn("选的食材都用完了", run.note)

    def test_the_portions_of_the_day_count_across_the_turns(self):
        """Filling the day's proficiency: 5 portions from both ingredients, then 1 a round."""
        run, refused, macros, _ = self.cook(self.kitchen(salmon=3, blue=4), {0: [SALMON, BLUE]}, 0, fill=True)
        self.assertEqual((refused, run.portions, macros.batches), (None, 7, [3, 2, 1, 1]))
        said = [text for text in macros.kitchen.logs if "之后每轮只做 1 份" in text]
        self.assertEqual(len(said), 1, macros.kitchen.logs)

    def test_a_target_beyond_all_of_them_is_cooked_as_far_as_they_go_without_a_record(self):
        run, refused, macros, _ = self.cook(self.kitchen(salmon=3, blue=4), {0: [SALMON, BLUE]}, 9)
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 7))

    def test_the_record_caps_the_target_at_the_total_of_all_chosen_ingredients(self):
        kitchen = self.kitchen()
        run, refused, _, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 30, units={SALMON: 7, BLUE: 20})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 27))
        # An ingredient the record cannot tell of could make up for it: the list decides.
        _, refused, _, _ = self.cook(self.kitchen(), {0: [SALMON, BLUE]}, 30, units={SALMON: 7})
        self.assertIsNone(refused)

    def test_the_record_puts_the_larger_stock_first_and_what_it_lacks_last(self):
        kitchen = self.kitchen(salmon=7, blue=20)
        _, _, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 5, units={SALMON: 7, BLUE: 20})
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (7, 15))
        kitchen = self.kitchen(salmon=7, blue=20)
        self.cook(kitchen, {0: [BLUE, SALMON]}, 5, units={SALMON: 7, BLUE: 0})
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (2, 20))

    def test_one_the_list_does_not_have_is_passed_over(self):
        kitchen = self.kitchen(salmon=0, blue=6)
        run, refused, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 6)
        self.assertEqual((refused, run.stop_reason, macros.batches), (None, "portions_reached", [5, 1]))
        self.assertTrue(any("第 1 格：食材列表里没有找到「鲑鱼」" in text for text in kitchen.logs))
        run, refused, _, _ = self.cook(self.kitchen(salmon=0, blue=0), {0: [SALMON, BLUE]}, 6)
        self.assertEqual((refused, run.stop_reason, run.rounds), (None, "ingredient_choice_failed", 0))
        self.assertIn("都没有能用的", run.note)

    def test_a_reserve_of_one_of_them_is_left(self):
        kitchen = self.kitchen(salmon=7, blue=20)
        run, _, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 8, keep={SALMON: Reserve((0, 4, 0, 0))})
        self.assertEqual((run.portions, macros.batches), (8, [3, 5]))
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (4, 15))

    def test_slots_sharing_the_same_ones_split_the_odd_unit(self):
        kitchen = self.kitchen(salmon=3, blue=20)
        run, refused, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE], 1: [SALMON, BLUE]}, 4)
        # Both use salmon for 1 portion; the last salmon goes to slot 1 while slot 2 turns to blue.
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "portions_reached", 4))
        self.assertEqual(macros.batches, [1, 1, 2])
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (0, 15))

    def test_ones_above_the_quality_range_are_left_out(self):
        kitchen = self.kitchen()
        run, refused, _, _ = self.cook(kitchen, {0: ["金鱼", SALMON]}, 5)
        self.assertEqual((refused, run.stop_reason), (None, "portions_reached"))
        self.assertTrue(any("「金鱼」超出「食材品质范围」" in text for text in kitchen.logs))
        _, refused, _, _ = self.cook(self.kitchen(), {0: ["金鱼", "金鱼"]}, 5)
        self.assertIn("超出「食材品质范围」", refused)

    def test_slots_that_share_one_leave_it_to_the_slot_that_has_no_other(self):
        """Self-review of #1408: 4 of each and 4 portions; both slots took the salmon and it stopped at 2."""
        for chosen, count in (({0: [SALMON, BLUE], 1: [SALMON]}, 4), ({0: [SALMON], 1: [SALMON, BLUE]}, 4),
                              ({0: [SALMON, BLUE], 1: [SALMON]}, 3), ({0: [BLUE, SALMON], 1: [SALMON, BLUE]}, 4)):
            for target in (count, 0):
                kitchen = self.kitchen(salmon=count, blue=count)
                run, refused, _, _ = self.cook(kitchen, chosen, target, units={SALMON: count, BLUE: count})
                with self.subTest(chosen=chosen, count=count, target=target):
                    self.assertEqual((refused, run.portions), (None, count))
                    self.assertEqual(run.stop_reason, "portions_reached" if target else "ingredients_exhausted")
                    self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (0, 0))

    def test_what_a_slot_may_take_first_is_only_held_back_as_far_as_it_must(self):
        # 6 salmon, 2 blue, 4 portions: salmon goes first (more of it), but only for 2 in both slots.
        kitchen = self.kitchen(salmon=6, blue=2)
        run, refused, macros, said = self.cook(kitchen, {0: [SALMON, BLUE], 1: [SALMON]}, 4, units={SALMON: 6, BLUE: 2})
        self.assertEqual((refused, run.stop_reason, macros.batches), (None, "portions_reached", [2, 2]))
        self.assertEqual([text for text in said if text.startswith("已做")], ["已做 2/4 份（1 轮）", "已做 4/4 份（2 轮）"])

    def test_the_last_odd_unit_goes_to_the_slot_that_has_no_other(self):
        # No record: both take salmon until one is left, then slot 1 turns to the blue one.
        kitchen = self.kitchen(salmon=3, blue=20)
        run, refused, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE], 1: [SALMON]}, 0)
        self.assertEqual((refused, run.stop_reason, macros.batches), (None, "ingredients_exhausted", [1, 1]))
        self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[AT[BLUE]][3]), (0, 19))

    def test_a_record_with_stacks_left_unread_never_refuses(self):
        # Review of #1408: 7 are known, but a stack the scan could not read may be more of them.
        run, refused, _, _ = self.cook(self.kitchen(), {0: [SALMON, BLUE]}, 12, units={SALMON: (7, False), BLUE: 0})
        self.assertEqual((refused, run.portions), (None, 12))

    def test_a_slot_taken_over_for_its_reserve_ends_the_dish_when_it_runs_out(self):
        """Review of #1408: the slot has no other ingredient to turn to; it raised KeyError."""
        keep = {PERCH: Reserve((0, 34, 0, 0))}
        for units in (None, {SALMON: 7, BLUE: 20, PERCH: 6}):
            kitchen = self.kitchen()
            run, refused, macros, _ = self.cook(kitchen, {0: [SALMON, BLUE]}, 0, keep=keep, units=units)
            with self.subTest(units=units):
                self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 6))
                self.assertEqual(kitchen.stacks[AT[PERCH]][3], 34)
                self.assertIn("第 2 格接管后只用「黄脚立」，它没有可以用的了", run.note)
        keep = {PERCH: Reserve((0, 40, 0, 0))}
        run, refused, _, _ = self.cook(self.kitchen(), {0: [SALMON, BLUE]}, 9, keep=keep)
        self.assertEqual((refused, run.stop_reason, run.rounds), (None, "ingredient_choice_failed", 0))
        _, refused, _, _ = self.cook(self.kitchen(), {0: [SALMON, BLUE]}, 9, keep=keep, units={SALMON: 7, BLUE: 20, PERCH: 0})
        self.assertIn("最多制作 0 份", refused)

    def test_a_slot_taken_over_counts_for_what_the_others_may_take(self):
        # The game put perch in slot 2 and 6 of it may be used: slot 1 leaves them to it.
        kitchen = self.kitchen(blue=6, salmon=0)
        run, refused, _, _ = self.cook(kitchen, {0: [PERCH, BLUE]}, 6, keep={PERCH: Reserve((0, 34, 0, 0))},
                                       units={BLUE: 6, PERCH: 6})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "portions_reached", 6))
        self.assertEqual((kitchen.stacks[AT[PERCH]][3], kitchen.stacks[AT[BLUE]][3]), (34, 0))

    def starry(self, one, two, *, blue=0):
        """``one`` 鲑鱼 of 1★ and ``two`` of 2★."""
        stacks = {kitchen_tests.ChooseIngredientTest.SALMON3: (SALMON, 2, 0, two), AT[SALMON]: (SALMON, 1, 0, one),
                  AT[BLUE]: (BLUE, 1, 0, blue), AT[PERCH]: (PERCH, 1, 0, 40)}
        stacks = {center: stack for center, stack in stacks.items() if stack[3]}
        return FakeKitchen(stacks, [AT[PERCH]] * 5, [AT[PERCH]] * 5)

    def test_slots_that_hold_one_ingredient_to_different_stars_each_have_their_own_units(self):
        """Review of #1446: one budget and one end for both would let the slot without a limit take
        the 1★ units, or stop it when they run out."""
        stars = kitchen_tests.ChooseIngredientTest.SALMON3
        for units in (None, {SALMON: {1: 4, 2: 4}}):
            for loose in (0, 1):
                kitchen = self.starry(4, 4)
                run, refused, macros, _ = self.cook(kitchen, {0: [SALMON], 1: [SALMON]}, 4, units=units,
                                                    caps={1 - loose: {SALMON: 1}})
                with self.subTest(units=units, loose=loose):
                    self.assertEqual((refused, run.stop_reason, run.portions), (None, "portions_reached", 4))
                    self.assertEqual((kitchen.stacks[AT[SALMON]][3], kitchen.stacks[stars][3]), (0, 0))

    def test_the_slot_held_to_fewer_stars_ends_the_dish_when_its_units_run_out(self):
        kitchen = self.starry(2, 10)
        run, refused, _, _ = self.cook(kitchen, {0: [SALMON], 1: [SALMON]}, 5, caps={0: {SALMON: 1}},
                                       units={SALMON: {1: 2, 2: 10}})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 2))
        kitchen = self.starry(2, 10)
        run, refused, _, _ = self.cook(kitchen, {0: [SALMON], 1: [SALMON]}, 5, caps={0: {SALMON: 1}})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 2))
        self.assertEqual(kitchen.stacks[kitchen_tests.ChooseIngredientTest.SALMON3][3], 8)

    def test_a_slot_without_a_limit_goes_on_with_the_stars_the_other_may_not_use(self):
        kitchen = self.starry(5, 3, blue=20)
        run, refused, _, _ = self.cook(kitchen, {0: [SALMON, BLUE], 1: [SALMON]}, 0, caps={0: {SALMON: 1}},
                                       units={SALMON: {1: 5, 2: 3}, BLUE: {1: 20}})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "ingredients_exhausted", 8))
        self.assertEqual(kitchen.stacks[AT[BLUE]][3], 12)

    def test_what_a_reserve_still_allows_counts_across_the_turns(self):
        # Slot 2 shows perch, 6 of them in the record: past those the game could take the salmon kept back.
        kitchen = self.kitchen(blue=4, salmon=20)
        run, refused, _, _ = self.cook(kitchen, {0: [BLUE, SALMON]}, 0, keep={SALMON: Reserve((0, 5, 0, 0))},
                                       units={BLUE: 4, SALMON: 3, PERCH: 6})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "reserve_held", 6))
        self.assertEqual((kitchen.stacks[AT[BLUE]][3], kitchen.stacks[AT[SALMON]][3]), (0, 18))

    def test_a_later_turn_that_may_not_be_cooked_ends_the_dish_with_what_was_made(self):
        kitchen, looks = self.kitchen(blue=4, salmon=20), []

        def shown(macros, names=None):
            looks.append(names)
            return real(macros, names) if len(looks) == 1 else []  # then the slot left to the game does not read

        real = KitchenMacros.shown_slots
        with patch.object(KitchenMacros, "shown_slots", shown):
            run, refused, _, _ = self.cook(kitchen, {0: [BLUE, SALMON]}, 0, keep={SALMON: Reserve((0, 5, 0, 0))},
                                           units={BLUE: 4, SALMON: 3, PERCH: 6})
        self.assertEqual((refused, run.stop_reason, run.portions), (None, "reserve_held", 4))

    def test_a_dish_held_short_of_its_portions_by_a_reserve_says_so(self):
        # Slot 2 shows perch, 6 of them in the record: past those the game could take the salmon kept back.
        keep = {SALMON: Reserve((0, 5, 0, 0))}
        for target in (0, 9):
            for chosen in ({0: [BLUE, "金鱼"]}, {0: [BLUE]}):
                macros = KitchenMacros(self.kitchen())
                choices = tuple(SlotPick(index, tuple(names)) for index, names in chosen.items())
                account = FakeAccount(usable=lambda *args: ({1: 20}, True), count=lambda *args: 6)
                run, in_portions = StoveCooker(at_stove(macros, account, Settings()), self.RECIPES).cook(  # type: ignore[arg-type]
                    DishOrder("鱼汤", target, choices), Limits(keep), lambda text: None)
                with self.subTest(target=target, chosen=chosen):
                    self.assertEqual((run.stop_reason, run.portions), ("reserve_held", 6))
                    self.assertTrue(in_portions)  # so that the line says how many were made
        self.assertEqual((outcome("reserve_held"), then("reserve_held") == GOES_ON), ("done", True))

    def test_another_ending_ends_the_dish_without_turning(self):
        kitchen = self.kitchen(salmon=20)
        macros = KitchenMacros(kitchen)
        with patch.object(KitchenMacros, "_round", side_effect=CookEnded("backpack_full")):
            run, _ = StoveCooker(at_stove(macros, FakeAccount(), Settings()), self.RECIPES).cook(  # type: ignore[arg-type]
                DishOrder("鱼汤", 9, (SlotPick(0, (SALMON, BLUE)),)), Limits(), lambda text: None)
        self.assertEqual((run.stop_reason, run.rounds), ("backpack_full", 0))


class SlotsOutTest(unittest.TestCase):
    def test_which_slots_need_another_ingredient(self):
        slots = [(2, SALMON), (0, SALMON), (1, BLUE)]
        self.assertEqual(slots_out(slots, {SALMON: 0, BLUE: 4}), (0, 2))
        self.assertEqual(slots_out(slots, {SALMON: 1, BLUE: 0}), (1, 2))  # slot 0 goes on with the last one
        self.assertEqual(slots_out(slots, {SALMON: 2, BLUE: 1}), ())
        self.assertEqual(slots_out(slots, {BLUE: 0}), (1,))  # only the ingredients asked about


class RotationTest(unittest.TestCase):
    @staticmethod
    def choose(index, name, limit):
        return SlotChoice(index, name, (name,), limit)

    def rotation(self, names, units, quality=None):
        return Rotation([SlotPick(0, tuple(names))], Limits(max_rank=3), choose=self.choose,
                        quality=lambda name: (quality or {}).get(name, 0),
                        units=lambda name, limit: ({1: units.get(name, 0)}, name in units))

    @staticmethod
    def turn(rotation, *, cooked):
        rotation.current()
        return rotation.turn([0], cooked)

    def test_lower_quality_first_then_the_larger_stock_then_the_order_chosen(self):
        rotation = self.rotation("甲乙丙丁戊", {"甲": 3, "乙": 9, "丙": 50, "丁": 0}, {"丙": 1})
        self.assertEqual(rotation.names, ("乙", "甲", "丙", "丁", "戊"))

    def test_after_several_misses_what_the_record_lacks_is_not_tried(self):
        names = [f"食材{index}" for index in range(20)]
        rotation = self.rotation(names, {})
        turns = 0
        while self.turn(rotation, cooked=False):
            turns += 1
        self.assertEqual((turns, rotation.gave_up), (MAX_MISSES - 1, True))
        rotation = self.rotation(names, {})
        for _ in range(MAX_MISSES - 1):
            self.turn(rotation, cooked=False)
        self.assertTrue(self.turn(rotation, cooked=True))  # one that was there starts the count again
        self.assertFalse(rotation.gave_up)

    def test_every_one_tried_is_not_giving_up(self):
        rotation = self.rotation([f"食材{index}" for index in range(MAX_MISSES)], {})
        while self.turn(rotation, cooked=False):
            pass
        self.assertFalse(rotation.gave_up)  # review of #1408: nothing was left out

    def test_the_stock_is_enough_only_for_every_slot_at_once(self):
        one, other = ("甲", 1), ("乙", 1)
        both = (one, other)
        self.assertTrue(enough({one: 4, other: 4}, [(both, 4), ((one,), 4)]))
        self.assertFalse(enough({one: 3, other: 9}, [(both, 4), ((one,), 4)]))
        self.assertFalse(enough({one: 4, other: 3}, [(both, 4), ((one,), 4)]))
        self.assertTrue(enough({}, [(both, 0)]))

    def test_a_slot_with_a_choice_leaves_the_other_its_only_one(self):
        rotation = Rotation([SlotPick(0, ("甲", "乙")), SlotPick(1, ("甲",))], Limits(max_rank=3), choose=self.choose,
                            quality=lambda name: 0, units=lambda name, limit: ({1: {"甲": 9, "乙": 3}[name]}, True))
        for left, cooked, using, most in ((4, 0, "甲甲", 0), (0, 0, "甲甲", 3), (6, 3, "甲甲", 3), (3, 0, "乙甲", 0)):
            turn = rotation.current(left)
            assert turn is not None
            with self.subTest(left=left):
                self.assertEqual(("".join(choice.name for choice in turn.choices), turn.most), (using, most))
            rotation.cooked(cooked)

    def test_slots_that_share_need_their_units_together(self):
        rotation = Rotation([SlotPick(index, ("甲", "乙")) for index in (0, 1)], Limits(max_rank=3), choose=self.choose,
                            quality=lambda name: 0, units=lambda name, limit: ({1: {"甲": 3, "乙": 4}[name]}, True))
        for requested in (3, 4):
            turn = rotation.current(requested)
            assert turn is not None
            self.assertEqual(turn.available, 3)

    def test_long_lists_are_named_in_part(self):
        self.assertEqual(listed("甲乙"), "「甲」「乙」")
        self.assertEqual(listed("甲乙丙丁戊"), "「甲」「乙」「丙」「丁」等 5 种")


class ParseTest(unittest.TestCase):
    def test_a_list_of_ids_is_one_slot_and_unknown_ids_are_said(self):
        recipes = Recipes.load()
        ids = {name: mid for mid, name in recipes.materials.items()}
        fish = [name for name in recipes.slots["时鱼汤"][0]][:3]
        materials = [[ids[fish[0]], ids[fish[1]], ids[fish[0]], "999999"], []]
        reading = parse_plan([{"recipe": "时鱼汤", "portions": 7, "materials": materials}], recipes, 0)
        entries = reading.entries
        self.assertEqual([(choice.index, choice.names) for choice in entries[0].choices], [(0, (fish[0], fish[1]))])
        self.assertEqual(entries[0].unknown, ())
        self.assertEqual(reading.notes, ["「时鱼汤」第 1 格选的食材有 1 种暂时认不出，只在其余 2 种里选"])
        entries = parse_plan([{"recipe": "时鱼汤", "portions": 7, "materials": [["999999"], None]}], recipes, 0).entries
        self.assertEqual((entries[0].choices, entries[0].unknown), ((), (0,)))

    def test_a_reserve_of_any_of_them_counts_as_chosen(self):
        logs: list[str] = []
        entry = PlanEntry("鱼汤", 1, (SlotPick(0, (SALMON, BLUE)),))
        log_reserve(logs.append, Limits({BLUE: Reserve((0, 2, 0, 0))}), [entry])
        self.assertFalse(any("没有在清单里指定给槽位" in text for text in logs))

    def test_free_cooking_takes_any_of_them(self):
        data = FreeDishes.load()
        name, recipe = next((name, recipe) for name, recipe in data.recipes.items()
                            if recipe.category == "free" and len(recipe.slots[0].names or ()) > 3)
        accepts = tuple(dict.fromkeys(recipe.slots[0].names or ()))
        dish, why = data.dish(name, lambda text: 0, Limits(max_rank=3), [SlotPick(0, (accepts[1], accepts[2]))])
        self.assertEqual(why, "")
        assert dish is not None
        self.assertEqual(dish.slots[0].candidates, (accepts[1], accepts[2]))


class RecordUnitsTest(unittest.TestCase):
    KEY = "CN:100001"

    def test_units_within_the_range_and_the_reserve(self):
        from tests.backpack_file import put_stock

        recipes = Recipes.load()
        ids = {name: mid for mid, name in recipes.materials.items()}
        with tempfile.TemporaryDirectory() as folder, \
                patch("obsyc.agent.shared.account_files._root", lambda root=None: Path(folder)):
            account = Account(SimpleNamespace(account_key=lambda: self.KEY))  # type: ignore[arg-type]

            def units(name, *held, **options):
                return account.stock.usable(name, range(4), Limit(name, *held, **options))

            self.assertEqual(units(SALMON), ({}, False))  # nothing scanned yet
            put_stock(self.KEY, {ids[SALMON]: [5, 3, 2]}, root=Path(folder))
            self.assertEqual(units(SALMON), ({1: 5, 2: 3, 3: 2}, True))
            self.assertEqual(units(SALMON, max_stars=1), ({1: 5}, True))
            self.assertEqual(units(SALMON, Reserve((0, 4, 0, 0), (1, 3)), max_stars=1), ({1: 1, 3: 2}, True))
            self.assertEqual(units(SALMON, Reserve(total=4)), ({0: 6}, True))
            self.assertEqual(units(BLUE), ({}, True))  # a whole scan without it
            # A stack the scan could not name may be more of it (review of #1408): 10 are known, not all.
            put_stock(self.KEY, {ids[SALMON]: [5, 3, 2]}, unresolved=[{"rank": 0, "stars": 1, "count": 4}],
                              root=Path(folder))
            self.assertEqual(units(SALMON), ({1: 5, 2: 3, 3: 2}, False))
            self.assertEqual(units(BLUE), ({}, False))
            with patch("obsyc.agent.cooking.record.read_record", side_effect=TaskStopped("任务已停止")), \
                    self.assertRaises(TaskStopped):
                units(SALMON)


if __name__ == "__main__":
    unittest.main()
