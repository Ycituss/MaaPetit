"""性价比做饭 (#1001): the pairing by what the sale price rounds up, and the task around it."""

import contextlib
import dataclasses
import json
import random
import re
import tempfile
import unittest
from functools import cache
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent.cooking.catalog import load_catalog, load_tiers
from obsyc.agent.cooking.plans.l4.limits import Limits
from obsyc.agent.cooking.value.l4.value_cook import LEAST, LOOSER, OPEN_TO, Pantry, value_cook_task
from obsyc.agent.cooking.value.l4.value_plan import (
    Combo,
    Unit,
    best,
    only_choice,
    portions,
    rounding,
    sale,
    schedule,
)
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeListVision
from obsyc.agent.cooking.recipes.l3.recipe_list import PENDING, RecipeListMacros
from obsyc.agent.cooking.slots.l2.picker import SlotIcon
from obsyc.agent.cooking.stove.l3.cook import CookEnded, CookRun
from obsyc.agent.cooking.vision.ingredient_grid import COLUMN_X
from obsyc.agent.layers.l1 import Observation
from obsyc.agent.task_control import TaskStopped
from tests.test_cooking_auto_cook import KitchenMacros, RefillingKitchen, parts

ROOT = Path(__file__).resolve().parents[1]


class RoundingTest(unittest.TestCase):
    def test_the_sale_price_is_a_fifth_more_rounded_once(self):
        """The whole-number rule of ``perfectSale`` in ``client/src/catalog/cookingSale.ts``."""
        self.assertEqual([sale(total) for total in (28, 29, 30, 31, 32)], [34, 35, 36, 37, 38])
        self.assertEqual([rounding(total) for total in (28, 29, 30, 31, 32)], [4, 2, 0, -2, -4])
        self.assertTrue(all(rounding(total) == rounding(total + 5) for total in range(200)))


class PairingTest(unittest.TestCase):
    GRASS, TILAPIA, SALMON = Unit(14, "草鱼", 1), Unit(14, "罗非鱼", 1), Unit(14, "鲑鱼", 1)
    BLACK, BLACK2 = Unit(16, "青鱼", 1), Unit(18, "青鱼", 2)
    CRUCIAN = Unit(17, "鲫鱼", 1)

    def test_the_best_rounding_goes_first_and_each_goes_as_far_as_the_stock(self):
        tiger = Unit(18, "水虎鱼", 2)
        fish = (self.GRASS, self.TILAPIA, self.BLACK, self.CRUCIAN, tiger)
        stock = {self.GRASS: 4, self.TILAPIA: 9, self.BLACK: 30, self.CRUCIAN: 12, tiger: 7}
        plan = schedule((fish, fish), stock, least=2)
        self.assertEqual([(combo.total, combo.rounding, combo.portions) for combo in plan],
                         [(33, 4, 12), (28, 4, 4), (34, 2, 7)])  # 4 portions do not fill a round: they wait
        self.assertEqual(schedule((fish, fish), stock, least=4), plan[:2])
        self.assertEqual([combo.portions for combo in schedule((fish, fish), stock, least=2, limit=14)], [12, 2])

    def test_no_fish_goes_into_two_slots(self):
        """The game may put another fish into such a slot for the next cook, whatever the star levels."""
        fish = (self.GRASS, self.BLACK, self.BLACK2)
        self.assertEqual(schedule((fish, fish), {self.GRASS: 99, self.BLACK: 99, self.BLACK2: 99}, least=2), [])
        other = Unit(18, "水虎鱼", 2)
        combo = best(((*fish, other),) * 2, {self.BLACK: 99, self.BLACK2: 99, other: 10}, least=2)
        self.assertEqual((combo.key, combo.portions), ((self.BLACK, other), 10))

    def test_slots_that_take_one_ingredient_only_share_it(self):
        """珍蟹腌笃鲜 takes 竹笋 in two slots, and nothing else goes there."""
        self.assertEqual(only_choice((("竹笋",), ("青蟹", "花蟹"), ("竹笋", "竹笋"))), {"竹笋"})
        self.assertEqual(only_choice((("竹笋",), ("青蟹", "竹笋"))), frozenset())
        shoot, crab, crab2 = Unit(9, "竹笋"), Unit(15, "青蟹", 1), Unit(20, "青蟹", 2)
        slots, stock = ((shoot,), (crab, crab2), (shoot,)), {shoot: 21, crab: 4, crab2: 30}
        self.assertEqual(schedule(slots, stock, least=4), [])
        plan = schedule(slots, stock, least=4, twice={"竹笋"})
        self.assertEqual([(combo.units, combo.portions) for combo in plan], [((shoot, crab2, shoot), 10)])

    def test_the_most_portions_come_first_and_none_is_left_without_a_partner(self):
        fish = (self.GRASS, self.TILAPIA, self.SALMON)
        plan = schedule((fish, fish), {self.GRASS: 300, self.TILAPIA: 40, self.SALMON: 280}, least=4)
        self.assertEqual((plan[0].key, sum(combo.portions for combo in plan)), ((self.GRASS, self.SALMON), 310))
        # Three alike in number: two of them cooked up together would leave the third alone.
        plan = schedule((fish, fish), dict.fromkeys(fish, 100), least=4)
        self.assertEqual((sum(combo.portions for combo in plan), len(plan)), (150, 3))

    def test_what_is_in_the_slots_stays_there(self):
        fish = (self.GRASS, self.TILAPIA, self.SALMON)
        stock = {self.GRASS: 30, self.TILAPIA: 50, self.SALMON: 60}
        for current, units in (((self.SALMON, self.GRASS), (self.SALMON, self.TILAPIA)),
                               ((self.GRASS, self.SALMON), (self.TILAPIA, self.SALMON))):
            with self.subTest(current=current):
                self.assertEqual(best((fish, fish), stock, least=4, current=current).units, units)
        # A unit only goes where the dish takes it.
        combo = best(((self.GRASS,), fish), stock, least=4, current=(self.TILAPIA, self.GRASS))
        self.assertEqual(combo.units, (self.GRASS, self.SALMON))

    def test_a_combination_for_less_than_a_round_waits(self):
        fish = (self.GRASS, self.TILAPIA, self.BLACK, self.CRUCIAN)
        stock = {self.GRASS: 4, self.TILAPIA: 4, self.BLACK: 5, self.CRUCIAN: 5}
        self.assertEqual(best((fish, fish), stock, least=4).total, 33)

    def test_a_skipped_combination_gives_way_to_the_next(self):
        fish = (self.GRASS, self.TILAPIA, self.SALMON)
        stock = dict.fromkeys(fish, 50)
        skip = set()
        while (combo := best((fish, fish), stock, least=4, skip=skip)) is not None:
            self.assertNotIn(combo.key, skip)
            skip.add(combo.key)
        self.assertEqual(skip, {tuple(sorted(pair)) for pair in combinations(fish, 2)})

    def test_a_wider_slot_leaves_what_the_narrower_one_needs(self):
        """露营方便烤鱼 takes a freshwater fish and any fish."""
        river, sea = Unit(16, "青鱼", 1), Unit(17, "弓纹刺盖鱼", 1)
        both = Unit(17, "鲫鱼", 1)
        stock = {river: 10, sea: 10, both: 10}
        plan = schedule(((river, both), (river, both, sea)), stock, least=4)
        self.assertEqual([(combo.units, combo.portions) for combo in plan], [((river, sea), 10)])

    def test_what_is_easiest_to_come_by_goes_first(self):
        """李子 and 芒果 come from the trees at home, 蓝莓 from the islets of a season."""
        plum, mango = Unit(2, "李子"), Unit(2, "芒果")
        apple, berry = Unit(2, "苹果", tier=2), Unit(2, "瘦小蓝莓", tier=5)
        fruit, fish = (berry, apple, mango, plum), (self.BLACK,)
        stock = {plum: 3, mango: 20, apple: 40, berry: 300, self.BLACK: 500}
        plan = schedule((fruit, fish), stock, least=4)
        self.assertEqual([(combo.units[0], combo.portions) for combo in plan],
                         [(mango, 20), (plum, 3), (apple, 40), (berry, 300)])
        # What rounds up more is still worth more: 6 + 17 = 23 before 2 + 17 = 19.
        dear = Unit(6, "蓝莓", tier=5)
        combo = best(((dear, plum), (self.CRUCIAN,)), dict.fromkeys((dear, plum, self.CRUCIAN), 9), least=2)
        self.assertEqual((combo.units, combo.rounding), ((dear, self.CRUCIAN), 4))
        # The rarest ingredient in a combination says how hard it is to make.
        winter, islet = Unit(16, "写鲤", 1, tier=4), Unit(16, "三色锦鲤", 1, tier=3)
        crop = Unit(2, "瘦小草莓", tier=3)
        stock = {winter: 90, islet: 9, plum: 90, crop: 90}
        self.assertEqual(best(((plum, crop), (winter, islet)), stock, least=4).units, (plum, islet))

    def test_a_slot_for_something_rare_does_not_open_the_others(self):
        berry, winter = Unit(2, "瘦小蓝莓", tier=5), Unit(16, "写鲤", 1, tier=4)
        plan = schedule(((berry,), (winter, self.BLACK)), {berry: 60, winter: 50, self.BLACK: 20}, least=4)
        self.assertEqual([(combo.units[1], combo.portions) for combo in plan], [(self.BLACK, 20), (winter, 40)])

    def test_fish_easy_to_come_by_do_not_wait_for_rare_ones(self):
        """``_room`` keeps some of a fish back for others left without a partner, but not for rare ones."""
        winter = Unit(14, "银鱼", 1, tier=4)
        fish = (self.GRASS, self.TILAPIA, winter)
        plan = schedule((fish, fish), {self.GRASS: 300, self.TILAPIA: 40, winter: 280}, least=4)
        self.assertEqual([(combo.key, combo.portions) for combo in plan],
                         [((self.TILAPIA, self.GRASS), 40), ((self.GRASS, winter), 260)])

    def test_what_comes_from_the_shop_has_to_be_made_up_for(self):
        """蛋 costs 10 and sells for 2: a dish needs some 40 worth of other things to bring anything in."""
        egg = Unit(2, "蛋", bought=10)
        cheap = [Unit(11 + 5 * (index % 5), f"便宜{index}") for index in range(12)]  # up to 31, all of them +0.4
        dear = Unit(41, "丰硕番茄", tier=4)
        slots, stock = ((egg,), (*cheap, dear)), {egg: 99, **dict.fromkeys(cheap, 50), dear: 8}
        plan = schedule(slots, stock, least=4)
        self.assertEqual([(combo.units, combo.portions, combo.sale - combo.cost) for combo in plan], [((egg, dear), 8, 1)])
        self.assertEqual(plan[0].describe(), "蛋 + 丰硕番茄（2 + 41 = 43，卖 52，凑整 +0.4，蛋买来要 10，多赚 1）")
        # Two others make up for it together, though the first there are of each are too cheap.
        fish = [Unit(3 + 5 * (index % 3), f"小鱼{index}", 1) for index in range(12)] + [Unit(28, "大鱼", 1)]
        slots = ((egg,), (*cheap, dear), tuple(fish))
        combo = best(slots, {egg: 99, **dict.fromkeys((*cheap, *fish), 50)}, least=-4)
        self.assertGreater(combo.sale, combo.cost)
        self.assertIsNone(best(((egg,), tuple(cheap)), stock, least=-4))

    def test_two_slots_hardly_lose_anything_against_every_other_way_to_cook(self):
        """What the rounding adds to small random bags against the most there is. 3 of 1,500 such bags
        stay a little below, none of these."""
        rng = random.Random(11)
        for _ in range(250):
            fish = tuple(Unit(rng.randrange(1, 40), f"鱼{index}", 1) for index in range(rng.randrange(2, 6)))
            cut = rng.randrange(1, len(fish))
            slots = rng.choice(((fish, fish), (fish, fish[:cut]), (fish[:cut], fish[cut:])))
            tens = {unit: rng.randrange(4) for unit in fish}
            least = rng.choice((4, 2, 0))
            pairs = {tuple(sorted(units)) for units in product(*slots)
                     if units[0] != units[1] and rounding(units[0].price + units[1].price) >= least}

            @cache
            def most(left):
                counts = dict(zip(fish, left))
                return max((rounding(pair[0].price + pair[1].price)
                            + most(tuple(count - (unit in pair) for unit, count in counts.items()))
                            for pair in pairs if portions(pair, counts)), default=0)

            plan = schedule(slots, {unit: 10 * count for unit, count in tens.items()}, least=least)
            for unit, count in tens.items():
                self.assertLessEqual(sum(combo.portions for combo in plan if unit in combo.units), 10 * count)
            self.assertGreaterEqual(sum(combo.rounding * combo.portions for combo in plan),
                                    10 * most(tuple(tens.values())), (slots, tens, least))


class SelectedDishTest(unittest.TestCase):
    """The dish on the centre panel and its proficiency, read off the cooking screen."""

    class Ops:
        stopped = False

        def __init__(self, *panels):
            self.panels = list(panels)  # what each picture shows: (title, word under 熟练度等级)
            self.waits = 0

        def observe(self):
            self.now = self.panels.pop(0) if len(self.panels) > 1 else self.panels[0]
            return Observation(np.zeros((720, 1280, 3), np.uint8))

        def read(self, image, roi, *, zoom=1.0, **kwargs):
            title, tier = self.now
            text = title if roi[1] < 240 else tier
            return [SimpleNamespace(text=text)] if text else []

        def wait(self, seconds):
            self.waits += 1

    def selected(self, *panels):
        self.ops = self.Ops(*panels)
        return RecipeListMacros(RecipeListVision(self.ops), None).selected_dish({"时鱼汤", "果香鱼壶"})

    def test_the_word_on_the_panel_is_the_proficiency(self):
        for word, tier in (("入门", 1), ("掌握", 2), ("熟练", 3), ("完美", 4)):
            self.assertEqual(self.selected(("时鱼汤", word)), ("时鱼汤", tier))
        # The line above it holds one of the words too, and is not it.
        self.assertEqual(self.selected(("时鱼汤", "熟练度等级")), ("时鱼汤", None))

    def test_a_panel_still_opening_is_looked_at_again(self):
        self.assertEqual(self.selected(("", ""), ("", ""), ("果香鱼壶", "完美")), ("果香鱼壶", 4))
        self.assertEqual(self.ops.waits, 2)
        self.assertIsNone(self.selected(("", "")))
        self.assertIsNone(self.selected(("没有这道菜", "完美")))

    def test_a_stop_ends_the_looking(self):
        self.ops = self.Ops(("", ""))
        self.ops.stopped = True
        with self.assertRaises(TaskStopped):
            RecipeListMacros(RecipeListVision(self.ops), None).selected_dish({"时鱼汤"})


FISH = [(x, y) for y in (196, 265) for x in COLUMN_X]  # where the stacks of a list lie


class Kitchen(RefillingKitchen):
    """``RefillingKitchen`` whose slots are read off the picture given (what a round used is read off
    the one before it), and whose detail card is that of the stack clicked."""

    def slots(self, observation, tier):
        listed = (self.SLOT if self.active is self.slot else self.OTHER) if self.open else None
        return SimpleNamespace(slots=[SimpleNamespace(center=center, rarity="normal")
                                      for center, units in self.pictures[observation.seq].items()
                                      if units or center == listed], allowed=True, blocked_reason="")

    def slot_icon(self, observation, center, candidates):
        if center in self.stacks:
            return super().slot_icon(observation, center, candidates)
        shown = self.pictures[observation.seq][center]
        return SlotIcon(self.stacks[shown[0]][0] if shown else None, 0.9 if shown else 0.2, 0.3)

    def detail_stars(self, observation, name, candidates):
        return self.stacks[self.cursor][1] if self.cursor in self.stacks else None


class ValueCookTaskTest(unittest.TestCase):
    """The task over ``Kitchen``: the real slot macros, the real checks before each click."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("obsyc.agent.shared.account_files._root", return_value=self.root))
        # The overlay is read below: in Chinese, whatever the machine is set to.
        self.enterContext(patch("obsyc.agent.cooking.text.mxu_config", return_value={"settings": {"language": "zh-CN"}}))

    def kitchen(self, *stacks, slot=None, other=None):
        """``stacks``: (name, stars, rank, owned) from the left; the game put the first in both slots."""
        screen = Kitchen(dict(zip(FISH, stacks)), [FISH[0]] * 5 if slot is None else slot,
                         [FISH[0]] * 5 if other is None else other)
        recipes = Recipes.load()
        screen.tab_of = {name: recipes.tab(name) for name, *_ in stacks}
        return screen

    def run_task(self, screen, dish="时鱼汤", tier=4, **params):
        self.stove = KitchenMacros(screen)
        screen.takes = dict(zip((screen.SLOT, screen.OTHER), Recipes.load().slots.get(dish, ())))
        self.shown = []
        self.metrics = {}
        kitchen = parts(SimpleNamespace(selected_dish=lambda names: (dish, tier) if dish in names else None), self.stove)
        with patch.object(self.stove.task, "overlay", create=True, return_value=contextlib.nullcontext(self.shown.append)), \
                patch.object(self.stove.task, "account_key", create=True, return_value=None), \
                patch("obsyc.agent.telemetry.record_task_metrics", side_effect=lambda **kw: self.metrics.update(kw)):
            return value_cook_task(kitchen, {"max_quality": "white", "least": "good", **params})

    def left(self, screen):
        return {(name, stars): owned for name, stars, _, owned in screen.stacks.values()}

    def misread(self, screen, stacks, **change):
        """The list reads the ``stacks`` it names with ``change``. ``stacks``: their places, or what gives them
        at the time."""
        cells = screen.cells
        screen.cells = lambda *args, **kwargs: [
            dataclasses.replace(cell, **change)
            if cell.name and cell.center in (stacks() if callable(stacks) else stacks) else cell
            for cell in cells(*args, **kwargs)]

    def test_the_pairs_that_round_up_are_cooked_and_the_rest_is_kept(self):
        # 14 + 14 = 28 (+0.4), 16 + 17 = 33 (+0.4), 16 + 18 = 34 (+0.2). 16 + 16 rounds down and is left.
        screen = self.kitchen(("草鱼", 1, 0, 7), ("罗非鱼", 1, 0, 7), ("青鱼", 1, 0, 40), ("鲫鱼", 1, 0, 12),
                              ("水虎鱼", 2, 0, 6))
        self.assertTrue(self.run_task(screen), screen.logs)
        self.assertEqual(self.left(screen), {("草鱼", 1): 0, ("罗非鱼", 1): 0, ("青鱼", 1): 22, ("鲫鱼", 1): 0,
                                             ("水虎鱼", 2): 0})
        self.assertEqual(self.metrics["portions"], 7 + 12 + 6)
        self.assertEqual(self.metrics["stop_reason"], "no_pair")
        worth, sold = 7 * 28 + 12 * 33 + 6 * 34, 7 * 34 + 12 * 40 + 6 * 41
        self.assertIn(f"「时鱼汤」做了 25 份，食材回收价共 {worth} 碎钱，成品共卖 {sold} 碎钱，"
                      "凑整多赚 8.8。", screen.logs)
        # The overlay counts the rounding alone, not the 20% every combination brings.
        self.assertTrue(any("已做 25 份 · 凑整多赚 8.8" in text for text in self.shown), self.shown)
        self.assertEqual(screen.logs[-1], "性价比做饭结束：没有划算的搭配了。")
        # The record follows: read off the list first, then less what the rounds used.
        from obsyc.agent.cooking.record import read_record
        items = read_record("default", root=self.root)["inventory"]["items"]
        self.assertEqual((items["41002"], items["41012"]), ([0, 0, 0], [22, 0, 0]))

    def test_a_run_leaves_every_record_alone_when_nobody_knows_whose_game_it_is(self):
        from obsyc.agent.cooking.record import read_inventory
        from tests.backpack_file import put_stock
        for key in ("CN:100000001", "CN:200000002"):
            put_stock(key, {"41002": [7, 0, 0]}, root=self.root)
        screen = self.kitchen(("草鱼", 1, 0, 7), ("罗非鱼", 1, 0, 7))
        self.assertTrue(self.run_task(screen), screen.logs)
        self.assertEqual(self.metrics["portions"], 7)
        for key in ("CN:100000001", "CN:200000002"):
            self.assertEqual(read_inventory(key, self.root).levels("41002")[0].count, 7)
        self.assertEqual(sum("说不准是谁的：这次用掉的食材没有从库存里扣，可以重新扫描库存。" in line for line in screen.logs), 1)

    def test_a_slot_left_empty_is_filled(self):
        for slot, other in (([FISH[2]] * 4, []), ([], [FISH[2]] * 4), ([], [])):
            with self.subTest(slot=slot, other=other):
                screen = self.kitchen(("草鱼", 1, 0, 7), ("罗非鱼", 1, 0, 7), ("青鱼", 1, 0, 9), slot=slot, other=other)
                self.assertTrue(self.run_task(screen), screen.logs)
                self.assertEqual(self.left(screen), {("草鱼", 1): 0, ("罗非鱼", 1): 0, ("青鱼", 1): 9})

    def test_a_slot_topped_up_with_other_fish_is_emptied_first(self):
        """Realtest 2026-12-28: the game's own pick was four of one fish and one of another. The next
        combination has the same to clear away whenever a fish ran out (``Kitchen.cook``)."""
        screen = self.kitchen(("草鱼", 1, 0, 7), ("罗非鱼", 1, 0, 7), ("青鱼", 1, 0, 9), ("鲫鱼", 1, 0, 9),
                              slot=[FISH[2]] * 4 + [FISH[1]], other=[FISH[3]] * 2 + [FISH[2]] * 3)
        self.assertTrue(self.run_task(screen), screen.logs)
        self.assertEqual(set(self.left(screen).values()), {0}, screen.logs)
        self.assertEqual(self.metrics["portions"], 7 + 9)

    def test_a_stack_in_another_colour_than_the_fish_has_is_not_used(self):
        """The fish of 果酥烤鱼 is purple: on a white ground the picture was taken for the wrong one."""
        fruit, fish = "芒果", "彩石鳑鲏"
        for rank, made in ((0, 0), (2, 10)):
            with self.subTest(rank=rank):
                screen = self.kitchen((fruit, 0, 0, 30), (fish, 1, rank, 10), other=[FISH[1]] * 5)
                self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple"), screen.logs)
                self.assertEqual((self.metrics["portions"], self.left(screen)[fish, 1]), (made, 10 - made))
                self.assertEqual(sum("底色却是白色，和它的品质（紫色）对不上" in line for line in screen.logs), int(not made))
        from obsyc.agent.cooking.record import read_record
        items = read_record("default", root=self.root)["inventory"]["items"]
        self.assertEqual([sum(count or 0 for count in counts) for counts in items.values()], [20, 0])

    def test_a_fish_that_runs_out_is_not_made_up_for_by_another(self):
        """The game tops the slot up with 写鲤 for the last 2 portions. The slots of this kitchen always look white,
        and the fish is purple: what was used of it is taken off its stack all the same."""
        screen = self.kitchen(("芒果", 0, 0, 9), ("李子", 0, 0, 8), ("彩石鳑鲏", 1, 2, 16), ("写鲤", 1, 2, 30),
                              other=[FISH[2]] * 5)
        self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple", least="best"), screen.logs)
        self.assertEqual(list(self.left(screen).values()), [0, 1, 0, 30], screen.logs)

    def test_the_slots_are_filled_once_for_a_combination_and_kept_for_the_next(self):
        """Realtest 2026-12-28: the 芒果 was taken out and put back every 19 rounds, twice in a row, and
        again with every new fish."""
        screen = self.kitchen(("芒果", 0, 0, 94), ("芒果", 0, 0, 99), ("彩石鳑鲏", 1, 2, 35), ("彩石鳑鲏", 1, 2, 84),
                              ("彩石鳑鲏", 2, 2, 41), ("太阳鱼", 1, 2, 60), other=[FISH[2]] * 5)
        self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple", max_stars=1, least="best"), screen.logs)
        self.assertEqual([owned for *_, owned in screen.stacks.values()], [5, 9, 0, 0, 41, 0])
        fills = [line for line in screen.logs if line.startswith("正在为第")]
        # The last 4 of 119 彩石鳑鲏: the game put a 2★ one on top.
        self.assertEqual(fills, ["正在为第 1 格选择「芒果」。", *["正在为第 2 格选择「彩石鳑鲏」。"] * 2,
                                 "正在为第 2 格选择「太阳鱼」。"])

    def test_a_2_star_fish_is_not_made_up_for_by_its_1_star_ones(self):
        """Realtest 2026-12-28: of 25 portions with 花鳅 2★ the game made 20 from 1★ ones, which sell for
        3 less and do not round up."""
        screen = self.kitchen(("芒果", 0, 0, 90), ("花鳅", 1, 2, 87), ("花鳅", 1, 2, 99), ("花鳅", 2, 2, 25),
                              other=[FISH[1]] * 5)
        self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple", max_stars=2, least="best"), screen.logs)
        self.assertEqual([owned for *_, owned in screen.stacks.values()], [65, 87, 99, 0])
        self.assertEqual(self.metrics["portions"], 25)

    def grilled(self, screen, **params):
        """果酥烤鱼 with fish up to 2★. Returns what each stack has left and how often each slot was filled."""
        params = {"max_quality": "purple", "max_stars": 2, "least": "best", **params}
        self.assertTrue(self.run_task(screen, dish="果酥烤鱼", **params), screen.logs)
        fills = [sum(line.startswith(f"正在为第 {slot} 格选择") for line in screen.logs) for slot in (1, 2)]
        return [owned for *_, owned in screen.stacks.values()], fills

    def test_a_lower_star_stack_that_does_not_count_is_there_all_the_same(self):
        """Review of #1753: with the number of the 1★ 花鳅 unread the 2★ ones passed for the lowest level, the
        slot was left to the game, and of 75 portions 50 were made from 1★ ones."""
        mango, low, high = stacks = ("芒果", 0, 0, 90), ("花鳅", 1, 2, 87), ("花鳅", 2, 2, 25)
        for keep, left, rounds in ((0, [65, 87, 0], 5), (5, [70, 87, 5], 4)):
            with self.subTest(keep=keep):
                screen = self.kitchen(*stacks, other=[FISH[2]] * 5)
                self.misread(screen, [FISH[1]], count=None)
                self.assertEqual(self.grilled(screen, keep=keep), (left, [1, rounds]))
        with self.subTest("the number goes unread in the second reading"):
            screen = self.kitchen(mango, low, ("花鳅", 2, 2, 10), high, other=[FISH[2]] * 5)
            self.misread(screen, lambda: [FISH[1 if screen.starts else 3]], count=None)
            self.assertEqual(self.grilled(screen), ([55, 87, 0, 0], [2, 7]))
        with self.subTest("the ring is misread, so it may be another fish or not"):
            screen = self.kitchen(*stacks, other=[FISH[2]] * 5)
            self.misread(screen, [FISH[1]], rank=0)
            self.assertEqual(self.grilled(screen), ([65, 87, 0], [1, 5]))
        # The badge of a stack in a slot covers its stars. A slot that is not full does not tell them either.
        for more in ((), (("花鳅", 2, 2, 10),)):  # with a number of the level to be used unread as well
            with self.subTest("the stars are under a badge", more=more):
                screen = self.kitchen(*stacks, *more, other=[FISH[1]] * 3)
                self.misread(screen, lambda: screen.slot + screen.other, stars=0)
                self.misread(screen, [FISH[3]], count=None)
                self.assertEqual(self.grilled(screen), ([65, 87, 0, *(owned for *_, owned in more)], [1, 5]))
        with self.subTest("the list leaves out what the slots hold, all of the lower ones"):
            screen = self.kitchen(mango, ("花鳅", 1, 2, 5), high, other=[FISH[1]] * 5)
            screen.remaining = True
            self.misread(screen, lambda: screen.slot + screen.other, stars=0)
            self.assertEqual(self.grilled(screen), ([65, 5, 0], [1, 5]))

    def test_a_stack_that_does_not_count_costs_no_filling_when_the_game_takes_none_lower(self):
        """Nothing below the 2★ 花鳅: the slot is filled once and let be."""
        mango, known = ("芒果", 0, 0, 90), ("花鳅", 2, 2, 25)
        for stars in (2, 3):
            with self.subTest(stars=stars):
                screen = self.kitchen(mango, known, ("花鳅", stars, 2, 30), other=[FISH[1]] * 5)
                self.misread(screen, [FISH[2]], count=None)
                stacks, fills = self.grilled(screen, max_portions=25)
                self.assertEqual((stacks[0], sum(stacks[1:]), fills), (65, 30, [1, 1]))
        with self.subTest("a badge covers its stars"):  # 25 are planned with, the 30 when the list is read again
            screen = self.kitchen(mango, known, ("花鳅", 2, 2, 30), other=[FISH[2]] * 3)
            self.misread(screen, lambda: screen.slot + screen.other, stars=0)
            self.assertEqual(self.grilled(screen), ([35, 0, 0], [2, 2]))

    def test_only_the_best_rounding_when_asked_for(self):
        stacks = ("青鱼", 1, 0, 20), ("鲫鱼", 1, 0, 6), ("水虎鱼", 2, 0, 6)
        for least, portions_ in (("best", 6), ("good", 12), ("even", 12)):
            with self.subTest(least=least):
                self.assertTrue(self.run_task(self.kitchen(*stacks), least=least))
                self.assertEqual(self.metrics["portions"], portions_)

    def test_the_portions_asked_for_are_the_most(self):
        screen = self.kitchen(("草鱼", 1, 0, 30), ("罗非鱼", 1, 0, 30))
        self.assertTrue(self.run_task(screen, max_portions=8))
        self.assertEqual((self.metrics["portions"], self.metrics["stop_reason"]), (8, "portions_reached"))
        self.assertEqual(self.stove.batches, [5, 3])

    def test_a_preview_reads_and_cooks_nothing(self):
        screen = self.kitchen(("草鱼", 1, 0, 30), ("罗非鱼", 1, 0, 30))
        before = self.left(screen)
        self.assertTrue(self.run_task(screen, preview=True))
        self.assertEqual((screen.starts, self.left(screen), screen.slot, screen.other),
                         (0, before, [FISH[0]] * 5, [FISH[0]] * 5))
        self.assertFalse(screen.open)
        self.assertTrue(any("（14 + 14 = 28，卖 34，凑整 +0.4）× " in line for line in screen.logs), screen.logs)
        self.assertEqual(screen.logs[-1], "性价比做饭结束：只看方案，没有做菜。")
        self.assertIn("能做 30 份", self.shown[-1])

    def test_quality_stars_and_what_to_keep_are_kept_to(self):
        """沙丁鱼 1★ (15) would go with 青鱼 2★ (18), and 草鱼 1★ (14) with 黄金鳉 1★ (39), but only white
        fish of 1★ are allowed."""
        screen = self.kitchen(("草鱼", 1, 0, 20), ("罗非鱼", 1, 0, 12), ("青鱼", 2, 0, 9), ("沙丁鱼", 1, 0, 9),
                              ("黄金鳉", 1, 2, 9))
        self.assertTrue(self.run_task(screen, max_stars=1, keep=4, least="best"), screen.logs)
        self.assertEqual(self.left(screen), {("草鱼", 1): 12, ("罗非鱼", 1): 4, ("青鱼", 2): 9, ("沙丁鱼", 1): 9,
                                             ("黄金鳉", 1): 9})
        self.assertEqual(self.metrics["portions"], 8)
        self.assertIn("每种食材的每个星级各留 4 个", screen.logs[0])

    def test_fruit_has_no_stars_and_pairs_by_its_price(self):
        """果香鱼壶: a purple fish and a fruit. The fish decides, by the last digit of its price. The
        slots of this kitchen always look white: what is to be left is left all the same."""
        recipes = Recipes.load()
        fish = recipes.slots["果香鱼壶"][1]
        fruit = "芒果",
        prices = {item["name"]: item["sellPrices"] for item in
                  json.loads((ROOT / "resource/data/material_prices.json").read_text(encoding="utf-8"))["items"]}
        self.assertNotIn(fruit[0], recipes.starred)
        cost = prices[fruit[0]][0]
        good = next(name for name in fish if (prices[name][0] + cost) % 5 == 3)
        bad = next(name for name in fish if (prices[name][0] + cost) % 5 == 2)
        screen = self.kitchen((fruit[0], 0, 0, 30), (good, 1, 2, 12), (bad, 1, 2, 12), other=[FISH[2]] * 5)
        self.assertTrue(self.run_task(screen, dish="果香鱼壶", max_quality="purple", keep=2), screen.logs)
        self.assertEqual(self.left(screen), {(fruit[0], 0): 20, (good, 1): 2, (bad, 1): 12})
        self.assertEqual(self.stove.batches, [5, 5])
        self.assertFalse(self.run_task(screen, dish="果香鱼壶"))
        self.assertIn("第 2 格至少要用紫色食材，超出了「食材品质范围」", screen.logs[-1])

    def test_only_what_the_task_is_open_to_goes_in(self):
        """果酥烤鱼 takes any fruit and any purple fish, and all of these round up by 0.4. 彩石鳑鲏 lives in
        the rivers at home, 写鲤 only on the islets of a season."""
        stacks = ("芒果", 0, 0, 8), ("苹果", 0, 0, 9), ("瘦小蓝莓", 0, 0, 20), ("彩石鳑鲏", 1, 2, 30), ("写鲤", 2, 2, 30)
        for opened, left in (({}, [0, 9, 20, 22, 30]),
                             ({"fruit": "islet_tree"}, [0, 0, 20, 13, 30]),
                             ({"fruit": "limited"}, [0, 0, 7, 0, 30]),
                             ({"fruit": "limited", "fish": "limited"}, [0, 0, 0, 0, 23])):
            with self.subTest(opened):
                screen = self.kitchen(*stacks, other=[FISH[3]] * 5)
                self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple", **opened), screen.logs)
                self.assertEqual(list(self.left(screen).values()), left, screen.logs)
                self.assertFalse(any("不收放开的食材" in line for line in screen.logs))
        # Nothing it is open to is there: the log says what each slot has.
        screen = self.kitchen(("苹果", 0, 0, 9), ("彩石鳑鲏", 1, 2, 30), other=[FISH[1]] * 5)
        self.assertTrue(self.run_task(screen, dish="果酥烤鱼", max_quality="purple"))
        self.assertIn("放开的食材里能用的：\n第 1 格：没有\n第 2 格：彩石鳑鲏 1★ × 30", screen.logs)
        self.assertEqual((screen.starts, screen.logs[-1]), (0, "性价比做饭结束：没有划算的搭配了。"))

    def test_every_dish_has_something_for_each_slot_at_the_narrowest(self):
        """A slot that takes nothing the task is open to gets the easiest of what it takes, and 肉, 蛋 and
        奶 go only where nothing else does."""
        catalog, recipes = load_catalog(), Recipes.load()
        materials = {material.name: material for material in catalog.materials.values() if material.sell_prices}
        level = {name: (tier.kind, tier.level) for tiers in load_tiers().values() for tier in tiers for name in tier.names}
        shop = {"肉", "蛋", "奶"}
        seen = set()
        for dish, slots in recipes.slots.items():
            pantry = Pantry(recipes, materials, dish, Limits(max_rank=3, max_stars=3), dict.fromkeys(OPEN_TO, 1))
            for index, (names, units) in enumerate(zip(slots, pantry.slots)):
                used = {unit.name for unit in units}
                self.assertTrue(used, dish)
                if used & shop:
                    self.assertEqual((used, set(names) <= shop, {unit.bought for unit in units}), (set(names), True, {10}), dish)
                    continue
                easiest = min(level[name][1] for name in names if name in level)
                self.assertEqual({level[name][1] for name in used}, {easiest}, dish)
                self.assertEqual(index in pantry.beyond, easiest > 1, dish)
                seen.add(easiest)
        self.assertEqual(seen, {1, 2, 3, 4, 5})
        screen = self.kitchen(("瘦小蓝莓", 0, 0, 9), ("蓝莓", 0, 1, 9))
        berries = next(dish for dish, slots in recipes.slots.items() if len(slots) == 2
                       and any(set(names) == {name for name in names if name.endswith("蓝莓")} for names in slots))
        self.run_task(screen, dish=berries, max_quality="gold", preview=True)
        self.assertTrue(any("不收放开的食材，用它收的最容易得到的一档：" in line and "蓝莓" in line for line in screen.logs), screen.logs)

    def test_what_comes_from_the_shop_counts_at_what_it_costs(self):
        """花果罐罐奶: 奶 costs 10 and sells for 2. With 芒果 (2 + 2 = 4) a dish sells for 5, less than the 奶
        alone; with a flower at 48 it sells for 60."""
        screen = self.kitchen(("芒果", 0, 0, 9), ("奶", 0, 1, 30), ("黑绒百合", 0, 2, 7), other=[FISH[1]] * 5)
        self.assertTrue(self.run_task(screen, dish="花果罐罐奶", max_quality="purple", flower="bred", least="even"), screen.logs)
        self.assertEqual(list(self.left(screen).values()), [9, 23, 0], screen.logs)
        self.assertIn("「奶」按买价 10 碎钱一个算成本，算下来不赚的搭配不做。", screen.logs)
        self.assertIn("「花果罐罐奶」做了 7 份，食材成本（肉、蛋、奶按买价，其余按回收价）共 406 碎钱，成品共卖 420 碎钱，"
                      "凑整多赚 0。", screen.logs)

    def test_a_count_that_does_not_read_is_left_alone_until_it_does(self):
        screen = self.kitchen(("草鱼", 1, 0, 20), ("罗非鱼", 1, 0, 10), ("鲑鱼", 1, 0, 10))
        cells = screen.cells

        def unread(*args, **kwargs):
            return [dataclasses.replace(cell, count=None) if cell.name == "鲑鱼" and not screen.starts else cell
                    for cell in cells(*args, **kwargs)]

        screen.cells = unread
        self.assertTrue(self.run_task(screen), screen.logs)
        self.assertTrue(any("数量没读出来" in line for line in screen.logs))
        self.assertEqual(set(self.left(screen).values()), {0})
        self.assertEqual(sum("再看一遍" in line for line in screen.logs), 2)

    def test_nothing_to_pair_is_a_normal_end(self):
        """青鱼 1★ + 2★ (16 + 18 = 34) would add 0.2, but one fish does not go into two slots."""
        screen = self.kitchen(("青鱼", 1, 0, 50), ("青鱼", 2, 0, 50))
        self.assertTrue(self.run_task(screen))
        self.assertEqual((screen.starts, screen.logs[-2:]), (0, ["「凑整要求」放宽了也没有能做的搭配。",
                                                               "性价比做饭结束：没有划算的搭配了。"]))

    def test_the_end_says_what_a_looser_choice_would_still_make(self):
        """青鱼 1★ + 水虎鱼 2★ (16 + 18 = 34) adds 0.2, 草鱼 + 青鱼 (14 + 16 = 30) nothing, and no pair 0.4."""
        end = "性价比做饭结束：没有划算的搭配了。"
        stacks = ("青鱼", 1, 0, 40), ("水虎鱼", 2, 0, 6), ("草鱼", 1, 0, 9)
        said = {"best": ["「凑整要求」放宽到「+0.2 及以上」还能做 6 份，放宽到「不少卖就做」还能做 15 份。", end],
                "good": ["「凑整要求」放宽到「不少卖就做」还能做 9 份。", end]}
        for least, made in (("best", 0), ("good", 6), ("even", 15)):  # as many as was said they would
            with self.subTest(least=least):
                screen = self.kitchen(*stacks)
                self.assertTrue(self.run_task(screen, least=least), screen.logs)
                self.assertEqual((self.metrics["portions"], screen.logs[-1]), (made, end))
                self.assertEqual([line for line in screen.logs if "放宽" in line], said.get(least, [])[:1])
        screen = self.kitchen(*stacks)
        self.assertTrue(self.run_task(screen, least="best", preview=True))
        self.assertEqual((screen.starts, screen.logs[-2:]), (0, said["best"]))
        # With a plan there is no need for it, and after cooking it goes by what is left.
        stacks = ("青鱼", 1, 0, 20), ("鲫鱼", 1, 0, 6), ("水虎鱼", 2, 0, 6)
        screen = self.kitchen(*stacks)
        self.assertTrue(self.run_task(screen, least="best", preview=True))
        self.assertFalse(any("放宽" in line for line in screen.logs), screen.logs)
        self.assertTrue(self.run_task(screen, least="best"))
        self.assertEqual((self.metrics["portions"], screen.logs[-2:]),
                         (6, ["「凑整要求」放宽到「+0.2 及以上」还能做 6 份。", end]))

    def test_only_a_dish_at_its_best_is_cooked(self):
        screen = self.kitchen(("草鱼", 1, 0, 30))
        for tier in (3, 1, PENDING):
            self.assertFalse(self.run_task(screen, tier=tier))
            self.assertEqual(screen.logs[-1], "性价比做饭未完成：「时鱼汤」无法获取最佳收益，请先将熟练度提升至完美。")
        # Not read off the screen: the record says, and without one nothing is cooked.
        self.assertFalse(self.run_task(screen, tier=None))
        self.assertIn("熟练度没读出来", screen.logs[-1])
        with patch("obsyc.agent.cooking.dish.l4.account.Account.proficiency", return_value=4):
            self.assertTrue(self.run_task(screen, tier=None, preview=True))
        self.assertFalse(self.run_task(screen, dish="没有这道菜"))
        self.assertIn("没有读到选中的菜", screen.logs[-1])
        self.assertEqual((screen.starts, screen.opened), (0, 1))

    def test_wrong_values_cook_nothing(self):
        for params in ({"keep": -1}, {"keep": "几个"}, {"keep": True}, {"max_portions": -3}, {"least": "most"},
                       {"fruit": "all"}, {"fish": 4}):
            with self.subTest(params):
                screen = self.kitchen(("草鱼", 1, 0, 30))
                self.assertFalse(self.run_task(screen, **params))
                self.assertEqual((screen.starts, screen.opened, self.shown), (0, 0, []))

    def test_slots_that_cannot_be_filled_end_it_after_three(self):
        screen = self.kitchen(("草鱼", 1, 0, 30), ("罗非鱼", 1, 0, 30), ("鲑鱼", 1, 0, 30))
        runs = []

        def cook(self, order, rules, **kwargs):
            runs.append(tuple(choice.name for choice in order.choices))
            return CookRun(stop_reason="ingredient_choice_failed", note="没能把「草鱼」放进槽位")

        with patch.object(KitchenMacros, "cook", cook):
            self.assertFalse(self.run_task(screen))
        self.assertEqual((len(runs), len(set(runs))), (3, 3))
        self.assertEqual(screen.logs[-1], "性价比做饭未完成：指定食材没有完成（没能把「草鱼」放进槽位）。")

    def test_a_full_backpack_ends_it_and_a_stop_says_what_was_made(self):
        screen = self.kitchen(("草鱼", 1, 0, 30), ("罗非鱼", 1, 0, 30))
        rounds = KitchenMacros._round

        def full(self, cook, ready, start):
            if cook.run.rounds:
                raise CookEnded("backpack_full")
            return rounds(self, cook, ready, start)

        with patch.object(KitchenMacros, "_round", full):
            self.assertTrue(self.run_task(screen))
        self.assertEqual((self.metrics["portions"], screen.logs[-1]), (5, "性价比做饭结束：背包已满。"))

        def stop(self, cook, ready, start):
            if cook.run.rounds:
                raise TaskStopped("任务已停止")
            return rounds(self, cook, ready, start)

        with patch.object(KitchenMacros, "_round", stop), self.assertRaises(TaskStopped):
            self.run_task(screen)
        self.assertRegex(screen.logs[-1], r"^性价比做饭已停止：「时鱼汤」做了 5 份，食材回收价共 140 碎钱")


class ValueCookWiringTest(unittest.TestCase):
    def test_task_options_node_and_texts(self):
        tasks = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8"))
        names = [item["name"] for item in tasks["task"]]
        task = tasks["task"][names.index("value_cook")]
        self.assertEqual(names.index("value_cook"), names.index("auto_cook") + 1)
        self.assertEqual((task["entry"], task["group"], task["default_check"]), ("Obsyc_ValueCook", ["periodic"], False))
        node = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))["Obsyc_ValueCook"]
        self.assertEqual(node["custom_action"], "obsyc.next.value_cook")
        # What each option sets, and that its default is the node's own value.
        options = {name: tasks["option"][name] for name in task["option"]}
        self.assertEqual(sorted(options), sorted(name for name in tasks["option"] if name.startswith("ValueCook_")))
        choices = {}
        for name, option in options.items():
            for case in option.get("cases", [option]):
                override, = case["pipeline_override"].items()
                self.assertEqual(override[0], "Obsyc_ValueCook")
                (param, value), = override[1]["custom_action_param"].items()
                choices.setdefault(param, {})[case["name"] if "cases" in option else ""] = value
                if "cases" in option and case["name"] == option["default_case"]:
                    self.assertEqual(node["custom_action_param"][param], value, name)
        self.assertEqual(choices, {
            "least": {"best": "best", "good": "good", "even": "even"},
            "max_quality": {"white": "white", "blue": "blue", "purple": "purple", "gold": "gold"},
            "max_stars": {"1": 1, "2": 2, "3": 3},
            "max_portions": {"": "{portions}"},
            "keep": {"": "{keep}"},
            **{kind: {tier.id: tier.id for tier in tiers} for kind, tiers in load_tiers().items()},
            "preview": {"Yes": True, "No": False},
        })
        self.assertEqual(set(choices), set(node["custom_action_param"]))
        self.assertEqual({kind: node["custom_action_param"][kind] for kind in OPEN_TO}, OPEN_TO)
        for name in ("ValueCook_Portions", "ValueCook_Keep"):
            field, = options[name]["inputs"]
            self.assertEqual((field["default"], field["pipeline_type"], options[name]["min_filled"]), ("0", "int", 1))
            for value, fits in (("0", True), ("999", True), ("", False), ("1000", False), ("-1", False), ("01", False)):
                self.assertEqual(bool(re.fullmatch(field["verify"], value)), fits, value)
        keys = set(re.findall(r'"\$([^"]+)"', json.dumps([task, options], ensure_ascii=False)))
        marks = {"zh_cn": "（默认）", "zh_tw": "（預設）", "en_us": "(default)", "ja_jp": "（標準）", "ko_kr": "(기본값)",
                 "vi_vn": "(mặc định)"}
        for locale, mark in marks.items():
            text = json.loads((ROOT / "resource" / "i18n" / f"{locale}.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(key for key in keys if not text.get(key)), [], locale)
            # The choice whose label says it is the default is the default.
            for name, option in options.items():
                if option["type"] == "select":
                    marked = [case["name"] for case in option["cases"] if mark in text[case["label"][1:]].lower()]
                    self.assertEqual(marked, [option["default_case"]], (locale, name))
        self.assertEqual([options[f"ValueCook_{name}"]["default_case"] for name in ("Least", "MaxStars")], ["best", "2"])
        # The log calls the looser choices what the option calls them.
        text = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        self.assertEqual([wish for wish in LEAST if wish not in LOOSER], ["best"])
        for wish, name in LOOSER.items():
            self.assertTrue(text[f"option.ValueCook_Least.case.{wish}"].startswith(name), name)

    def test_the_overlay_has_its_words_in_every_language(self):
        source = (ROOT / "src/obsyc/agent/cooking/value/l4/value_cook.py").read_text(encoding="utf-8")
        used = set(re.findall(r'\bt\("([^"]+)"', source)) | set(re.findall(r'(?:if [\w.]+ else|t\() ?"(已做[^"]+|能做[^"]+)"', source))
        messages = json.loads((ROOT / "resource/data/cooking_overlay.json").read_text(encoding="utf-8"))["messages"]
        self.assertGreater(len(used), 5)
        self.assertEqual(sorted(text for text in used | {"性价比做饭", "没有划算的搭配了"} if not all(messages.get(text, [""]))), [])


if __name__ == "__main__":
    unittest.main()
