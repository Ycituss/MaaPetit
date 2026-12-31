"""One free cook off the happy path: the units chosen, the tray, and the pages after 开始烹饪."""

from dataclasses import replace
from itertools import cycle
from types import SimpleNamespace
import unittest

from obsyc.agent.cooking.vision.dish_pictures import DishGuess
from obsyc.agent.cooking.vision.ingredient_grid import ROW_PITCH
from obsyc.agent.cooking.slots.l2.picker import ListCell, SlotIcon
from obsyc.agent.cooking.start.l2.start import ResultPage
from obsyc.agent.cooking.plans.l4.limits import KEEP_ALL, Reserve
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.free.l3.free_tray import FreeTray
from obsyc.agent.cooking.free.l3.free_units import FreeSlot, Rival, plan_units
from obsyc.agent.layers.l1 import STALE
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped
from tests import test_cooking_explore as kitchen_tests
from tests._stove_list import KitchenList, distinct
from tests.cooking_stock_parts import free_dish, on_record, survey
from tests.test_cooking_explore import FAST, FEAST, PURPLE_SOUP, SALMON, SENT, SHIITAKE_1, SOUP, STACKS, FakeFreeKitchen, nobody

SUCCESS, FIRST_COOK, REWARD = (970, 420), (640, 610), (640, 659)  # where the fake pages are tapped
MODAL = SimpleNamespace(kind="high_quality", confirm_point=(720, 470), cancel_point=(560, 470))


def refuse(kitchen, command, times, when=lambda: True):
    """The next ``times`` uses of ``command`` are refused as stale: nothing reaches the game, and the
    picture they were aimed from must not be used for it again."""
    send, refused = getattr(kitchen, command), []

    def sent(observation, *args, **kwargs):
        assert not any(observation is old for old in refused), "aimed again from a picture that was refused"
        if len(refused) < times and when():
            refused.append(observation)
            return STALE
        return send(observation, *args, **kwargs)

    setattr(kitchen, command, sent)


def ignore_start(kitchen, times):
    """The first ``times`` clicks of 开始烹饪 go out and do nothing."""
    start = kitchen.start

    def ignored(observation, button):
        if kitchen.starts < times:
            kitchen.starts += 1
            return SENT
        return start(observation, button)

    kitchen.start = ignored


def counting(kitchen, command):
    """``command`` goes out and changes nothing; the calls are listed."""
    calls: list[tuple] = []

    def counted(*args, **kwargs):
        calls.append(args)
        return SENT

    setattr(kitchen, command, counted)
    return calls


def unlock(kitchen, dish=SOUP, stock=on_record(), **kwargs):
    return FreeCookMacros(kitchen, FAST).unlock(dish, stock=stock, uncounted=nobody, **kwargs)


class PagedKitchen(FakeFreeKitchen):
    """The ingredient list in pages: ``pages_of`` gives each stack's page; the list opens on the last."""

    def __init__(self, stacks, pages_of, **kwargs):
        super().__init__(stacks, **kwargs)
        self.pages_of, last, step = pages_of, max(pages_of.values()), 4 * ROW_PITCH
        self.stack_list = KitchenList(self, lambda: distinct(4 * last + 6), end=lambda: last * step, inputs=lambda: len(self.clicks))
        self.stack_list.game.stops, self.stack_list.game.at = step, last * step
        self.read: list[int] = []  # the pages, as they were read

    def cells(self, observation, names, candidates, *, counts=True):
        page = round(self.stack_list.pictures[observation.seq].at / self.stack_list.game.stops)
        self.read.append(page)
        return [cell for cell in super().cells(observation, names, candidates, counts=counts) if self.pages_of[cell.center] == page]


class SlowKitchen(FakeFreeKitchen):
    """A unit shows in the tray only ``lands_after`` seconds after the click on its stack."""

    def __init__(self, lands_after):
        super().__init__(STACKS)
        self.lands_after, self.clicked = lands_after, 0.0

    def click(self, observation, point, *, delay=0.35):
        if point in self.stacks:
            self.clicked = self.clock
        return super().click(observation, point, delay=delay)

    def tray(self, observation):
        units = super().tray(observation)
        return units[:-1] if self.clock - self.clicked < self.lands_after else units


class ChooseUnitsTest(unittest.TestCase):
    SLOTS = (FreeSlot("鱼类", ("鲑鱼", "鲈鱼"), (0, 1)),) * 2

    def dish(self, *reserves, slots=SLOTS, rivals=()):
        return free_dish("双鱼汤", "pot", slots, reserves=reserves, rivals=rivals)

    def test_one_unit_cannot_fill_two_slots(self):
        self.assertEqual(plan_units(self.dish(), {StackKey(0, 0, "鲑鱼"): 1}), (None, "库存不够每格各放一份"))
        self.assertEqual(plan_units(self.dish(), {StackKey(0, 0, "鲑鱼"): 1, StackKey(1, 0, "鲈鱼"): 1})[0],
                         [StackKey(0, 0, "鲑鱼"), StackKey(1, 0, "鲈鱼")])
        self.assertIn("第 1 格（鱼类）", plan_units(self.dish(), {StackKey(0, 0, "鲑鱼"): 0})[1])  # a stack used up is none

    def test_a_rival_claims_only_the_qualities_it_takes(self):
        white = Rival("白鱼汤", ((frozenset({"鲑鱼"}), (0,)),))
        dish = self.dish(slots=self.SLOTS[:1], rivals=(white,))
        self.assertEqual(plan_units(dish, {StackKey(0, 0, "鲑鱼"): 1, StackKey(1, 0, "鲑鱼"): 1})[0], [StackKey(1, 0, "鲑鱼")])

    def test_a_total_kept_beside_a_minimum_per_star_level_bounds_every_level_together(self):
        stock = {StackKey(0, 1, "鲑鱼"): 3, StackKey(0, 2, "鲑鱼"): 3}
        for total, units in ((4, [StackKey(0, 1, "鲑鱼"), StackKey(0, 2, "鲑鱼")]), (5, None), (6, None)):
            with self.subTest(total=total):
                dish = self.dish(("鲑鱼", Reserve((0, 2, 0, 0), total=total)))
                self.assertEqual(plan_units(dish, stock)[0], units)

    def test_a_star_level_kept_whole_gives_nothing(self):
        dish = self.dish(("鲑鱼", Reserve((0, KEEP_ALL, 0, 0))), slots=self.SLOTS[:1])
        stock = {StackKey(0, 1, "鲑鱼"): 9, StackKey(1, 2, "鲑鱼"): 1}
        self.assertEqual(plan_units(dish, stock)[0], [StackKey(1, 2, "鲑鱼")])

    def test_the_slot_with_the_fewest_choices_gets_its_unit_first(self):
        slots = (FreeSlot("鱼类", ("鲑鱼", "鲈鱼"), (0, 1)), FreeSlot("鲑鱼", ("鲑鱼",), (0,)))
        units, _ = plan_units(self.dish(slots=slots), {StackKey(0, 0, "鲑鱼"): 1, StackKey(1, 0, "鲈鱼"): 1})
        self.assertEqual(units, [StackKey(1, 0, "鲈鱼"), StackKey(0, 0, "鲑鱼")])

    def test_the_search_for_a_set_no_rival_claims_ends(self):
        first, second = ([f"{side}{index:02}" for index in range(40)] for side in "甲乙")
        slots = (FreeSlot("甲", tuple(first), (0,)), FreeSlot("乙", tuple(second), (0,)))
        stock = {StackKey(0, 0, name): 1 for name in (*first, *second)}
        for free, found in ((2, True), (39, False)):  # 甲 number ``free`` is the first the rival leaves alone
            with self.subTest(free=free):
                rival = Rival("别的菜", ((frozenset(first[:free]), (0,)), (frozenset(second), (0,))))
                units, why = plan_units(self.dish(slots=slots, rivals=(rival,)), stock)
                self.assertEqual(units, [StackKey(0, 0, first[free]), StackKey(0, 0, second[0])] if found else None)
                self.assertEqual("别的菜" in why, not found)


class SurveyTest(unittest.TestCase):
    def test_every_page_is_read_from_the_top_and_a_unit_is_clicked_on_its_page(self):
        pages = {center: index % 3 for index, center in enumerate(STACKS)}
        kitchen = PagedKitchen(STACKS, pages)
        result = unlock(kitchen)
        self.assertEqual((result.outcome, result.used), ("unlocked", (StackKey(0, 1, "香菇"), StackKey(0, 0, "鲑鱼"))))
        self.assertEqual(kitchen.used(), ["香菇", "鲑鱼"])
        self.assertEqual(kitchen.read[:3], [0, 1, 2])  # from the top, one page at a time
        self.assertEqual(kitchen.stack_list.turns[:3], ["top", "down", "down"])

    def test_the_tabs_read_are_the_ingredients_own_or_the_whole_list(self):
        for tabs, read in ((SOUP.tabs, [3, 6]), ((), [0]),
                           ((("香菇", 6), ("鲑鱼", 3), ("鲈鱼", 3)), [0]),  # 杏鲍菇 has no tab of its own
                           ((("香菇", 1), ("杏鲍菇", 2), ("鲑鱼", 3), ("鲈鱼", 3)), [1, 2, 3]),
                           ((("香菇", 1), ("杏鲍菇", 2), ("鲑鱼", 3), ("鲈鱼", 4)), [0])):
            with self.subTest(tabs=tabs):
                kitchen = FakeFreeKitchen({})
                shown = []
                kitchen.show_tab = lambda tab, shown=shown: shown.append(tab) or True
                self.assertEqual(unlock(kitchen, replace(SOUP, tabs=tabs)).outcome, "skipped")
                self.assertEqual(shown, read)

    def test_a_unit_missing_from_its_own_tab_is_looked_for_in_the_whole_list(self):
        record = {StackKey(0, 1, "香菇"): 1, StackKey(0, 0, "鲑鱼"): 1}
        for moved in (SHIITAKE_1, SALMON):
            with self.subTest(moved=moved):
                kitchen = FakeFreeKitchen({**STACKS, moved: (*STACKS[moved][:4], 5)})
                result = unlock(kitchen, stock=on_record(record))
                self.assertEqual((result.outcome, result.used), ("unlocked", tuple(record)))
                self.assertEqual(kitchen.used(), ["香菇", "鲑鱼"])  # never one of the stacks without a name

    def test_a_unit_gone_from_the_list_that_was_just_read_is_not_planned_again(self):
        kitchen = FakeFreeKitchen(STACKS)
        cells = kitchen.cells
        kitchen.cells = lambda observation, names, candidates, *, counts=True: [
            cell for cell in cells(observation, names, candidates, counts=counts) if counts or cell.name != "鲑鱼"]
        result = unlock(kitchen)
        self.assertEqual((result.outcome, result.reason, kitchen.units), ("skipped", "食材列表里没找到鲑鱼（白色）", []))
        self.assertFalse(any("库存记录" in line for line in kitchen.logs))

    def test_a_count_that_does_not_read_is_left_out_and_said(self):
        kitchen = FakeFreeKitchen(STACKS)
        cells = kitchen.cells
        kitchen.cells = lambda *args, **kwargs: [replace(cell, count=None) if cell.name in ("鲑鱼", "鲈鱼") else cell
                                                 for cell in cells(*args, **kwargs)]
        result = unlock(kitchen)  # the gold 鲈鱼 is out of range: whether it reads does not matter
        self.assertEqual((result.outcome, result.short, kitchen.clicks), ("skipped", True, []))
        self.assertIn("有 1 格数量没读清，没算进去：鲑鱼", result.reason)

    def test_the_stock_is_all_there_is_only_when_every_count_was_read(self):
        shown = {"香菇": survey("香菇", (1, 0, 1), (3, 0, 5), (1, 1, 5), tab=6), "杏鲍菇": survey("杏鲍菇", (2, 0, 2), tab=6),
                 "鲑鱼": survey("鲑鱼", (0, 0, 2)), "鲈鱼": survey("鲈鱼", (0, 3, 9))}
        kitchen = FakeFreeKitchen(STACKS)
        self.assertEqual(FreeTray(kitchen, FAST).stock(SOUP), Whole(shown))
        cells = kitchen.cells
        kitchen.cells = lambda *args, **kwargs: [replace(cell, count=None) if cell.center == SALMON else cell
                                                 for cell in cells(*args, **kwargs)]
        shown["鲑鱼"] = survey("鲑鱼", (0, 0, None))
        self.assertEqual(FreeTray(kitchen, FAST).stock(SOUP), Part(shown, "有 1 格数量没读清，没算进去：鲑鱼"))
        kitchen = PagedKitchen(STACKS, {center: index % 3 for index, center in enumerate(STACKS)})
        kitchen.stack_list.game.answer = lambda nth, by: by if nth < 3 else 0.0  # it does not go on
        with self.assertRaisesRegex(DetectionFailed, "食材列表没有看全：翻页没有反应"):
            FreeTray(kitchen, FAST).stock(SOUP)

    def test_a_list_that_cannot_be_read_through_is_not_a_short_stock(self):
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.show_tab = lambda tab: False
        result = unlock(kitchen)
        self.assertEqual((result.outcome, result.short), ("skipped", False))
        self.assertIn("没能切换到「水生生物」", result.reason)
        kitchen = PagedKitchen(STACKS, {center: 1 for center in STACKS})
        kitchen.stack_list.game.answer = lambda nth, by: 0.0
        result = unlock(kitchen)
        self.assertEqual((result.outcome, result.short), ("skipped", False))
        self.assertIn("没有看全", result.reason)

    def test_a_record_behind_the_bag_and_nothing_in_the_list_leaves_the_tray_empty(self):
        record = {StackKey(0, 3, "鲈鱼"): 4, StackKey(0, 1, "香菇"): 1}
        only_mushrooms = {center: stack for center, stack in STACKS.items() if stack[0] == "香菇"}
        kitchen = FakeFreeKitchen(only_mushrooms)
        result = unlock(kitchen, stock=on_record(record))
        self.assertEqual((result.outcome, result.short, kitchen.units, kitchen.starts), ("skipped", True, [], 0))
        kitchen = FakeFreeKitchen(STACKS)
        self.assertEqual(unlock(kitchen, stock=on_record(record)).outcome, "unlocked")
        self.assertEqual([line for line in kitchen.logs if "选用" in line],
                         ["自由烹饪「菌菇鲜鱼羹」选用（按库存记录）：香菇（白色 1★）、鲈鱼（白色 3★）",
                          "自由烹饪「菌菇鲜鱼羹」改为选用：香菇（白色 1★）、鲑鱼（白色）"])
        kitchen = FakeFreeKitchen(only_mushrooms)
        tray = kitchen.tray
        kitchen.tray = lambda observation: [replace(unit, remove=None) for unit in tray(observation)]
        with self.assertRaisesRegex(MacroFailed, "食材列表里没找到鲈鱼.*；托盘没能清空，已停下"):
            unlock(kitchen, stock=on_record(record))


class TrayTest(unittest.TestCase):
    def test_units_are_not_chosen_when_they_could_not_be_put_in(self):
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.can_pick = False
        self.assertIn("缺少食材图标", unlock(kitchen).reason)
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.select_appliance = lambda tool: False
        with self.assertRaisesRegex(MacroFailed, "没能切换到煮锅"):
            unlock(kitchen)
        self.assertEqual(kitchen.clicks, [])

    def test_a_modal_left_open_is_cancelled_before_anything_else(self):
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.modal = "open"
        self.assertEqual((unlock(kitchen).outcome, kitchen.cancels), ("unlocked", 1))

    def test_a_tray_that_does_not_empty_ends_the_macro(self):
        without_effect = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1])
        clicks = counting(without_effect, "click")
        unseen = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1])
        tray = unseen.tray
        unseen.tray = lambda observation: [replace(unit, remove=None) for unit in tray(observation)]
        for kitchen in (without_effect, unseen):
            with self.assertRaisesRegex(MacroFailed, "没能确认自由烹饪的托盘已清空"):
                unlock(kitchen)
        self.assertEqual((len(clicks), unseen.clicks), (7, []))

    def test_a_minus_refused_as_stale_is_aimed_again_and_a_modal_is_left_alone(self):
        kitchen = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1, SALMON])
        refuse(kitchen, "click", 2)
        self.assertTrue(FreeCookMacros(kitchen, FAST).clear_tray())
        self.assertEqual((kitchen.units, len(kitchen.clicks)), ([], 2))
        self.assertEqual(kitchen.logs, ["正在取下托盘里的 2 份食材。"])
        kitchen = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1])
        kitchen.modal = "open"
        self.assertFalse(FreeCookMacros(kitchen, FAST).clear_tray())
        self.assertEqual(kitchen.clicks, [])

    def test_a_unit_that_did_not_land_as_planned_is_taken_out_and_nothing_is_cooked(self):
        for spoil, reason in (
            (lambda units: [replace(unit, rarity="gold") for unit in units], "放进托盘的香菇品质不对（gold）"),
            (lambda units: units * 2, "托盘里多出了不止一份"),
            (lambda units: [replace(unit, rarity="unknown") for unit in units], "没能确认托盘里多了这一份"),
            (lambda units: [], "没能确认托盘里多了这一份"),
        ):
            with self.subTest(reason=reason):
                kitchen = FakeFreeKitchen(STACKS)
                tray = kitchen.tray
                kitchen.tray = lambda observation, tray=tray, spoil=spoil: spoil(tray(observation))
                result = unlock(kitchen)
                self.assertEqual((result.outcome, result.short, kitchen.starts), ("skipped", False, 0))
                self.assertIn(reason, result.reason)
                self.assertIn(reason, kitchen.problem)  # a failure record is kept

    def test_a_unit_that_takes_a_moment_to_land_is_waited_for(self):
        for lands_after, outcome in ((0.9, "unlocked"), (1.3, "skipped")):
            with self.subTest(lands_after=lands_after):
                self.assertEqual(FreeCookMacros(SlowKitchen(lands_after)).unlock(SOUP, stock=on_record(), uncounted=nobody).outcome, outcome)

    def test_a_minus_is_not_clicked_again_while_the_unit_is_still_leaving(self):
        kitchen = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1])
        clicks = counting(kitchen, "click")
        (unit,), shown = kitchen.tray(None), iter([1, 1, 1, 1, 0, 0])
        kitchen.tray = lambda observation: [unit] * next(shown, 0)
        self.assertTrue(FreeCookMacros(kitchen, FAST).clear_tray())
        self.assertEqual((len(clicks), round(kitchen.clock, 2)), (1, 0.6))

    def test_one_picture_without_the_unit_does_not_mean_it_left(self):
        kitchen = FakeFreeKitchen(STACKS, tray=[SHIITAKE_1])
        clicks = counting(kitchen, "click")
        (unit,), shown = kitchen.tray(None), iter([1, 0, 1, 1, 1, 1, 1])  # the "−" did nothing: once more
        kitchen.tray = lambda observation: [unit] * next(shown, 0)
        self.assertTrue(FreeCookMacros(kitchen, FAST).clear_tray())
        self.assertEqual(len(clicks), 2)

    def test_the_icon_in_the_tray_or_the_badge_on_the_clicked_stack_names_the_unit(self):
        unsure = SlotIcon(None, 0.2, 0.0)
        for icon, badges, outcome in (
            (None, [], "unlocked"),  # the icon as it is
            (unsure, [(0, 0)], "unlocked"),
            (unsure, [], "skipped"), (unsure, [(68, 0)], "skipped"), (unsure, [(0, 90)], "skipped"),  # a neighbour's
            (SlotIcon("杏鲍菇", 0.9, 0.3), [(0, 0)], "skipped"),
        ):
            with self.subTest(icon=icon, badges=badges):
                kitchen = FakeFreeKitchen(STACKS)
                if icon is not None:
                    kitchen.tray_item = lambda *args, icon=icon: icon
                kitchen.badged = lambda observation, kitchen=kitchen, badges=badges: [  # from the stack clicked last
                    (x + dx, y + dy) for x, y in kitchen.clicks[-1:] for dx, dy in badges]
                result = unlock(kitchen)
                self.assertEqual((result.outcome, kitchen.units), (outcome, []))
        self.assertIn("托盘第 1 格认成了「杏鲍菇」，不是香菇", result.reason)

    def test_everything_is_checked_before_the_click(self):
        full = 2  # units SOUP puts in: the check starts then

        def when_full(kitchen, name, value):
            real = getattr(kitchen, name)
            setattr(kitchen, name, lambda *args, **kwargs: value if len(kitchen.units) == full else real(*args, **kwargs))

        for name, value, reason in (
            ("appliance", "oven", "底部厨具不是煮锅"),
            ("appliance", None, "底部厨具不是煮锅"),
            ("button", None, "「开始烹饪」不可用"),
            ("button", SimpleNamespace(enabled=False, kind="start"), "「开始烹饪」不可用"),
            ("button", SimpleNamespace(enabled=True, kind="insufficient"), "「开始烹饪」不可用"),
            ("button", SimpleNamespace(enabled=True, kind="start_hq"), "「开始烹饪」显示要用高品质食材，超出品质范围"),
        ):
            with self.subTest(name=name, value=value):
                kitchen = FakeFreeKitchen(STACKS)
                when_full(kitchen, name, value)
                result = unlock(kitchen)
                self.assertEqual((result.outcome, result.reason), ("skipped", reason))
                self.assertEqual(result.used, (StackKey(0, 1, "香菇"), StackKey(0, 0, "鲑鱼")))
                self.assertEqual((kitchen.starts, kitchen.units), (0, []))
        # With a purple unit in it is the button to click.
        kitchen = kitchen_tests.HighQualityModalTest().kitchen()
        when_full(kitchen, "button", SimpleNamespace(enabled=True, kind="start_hq"))
        self.assertEqual(unlock(kitchen, PURPLE_SOUP).outcome, "unlocked")

    def test_a_tray_that_changed_before_the_click_is_not_cooked(self):
        for spoil, reason in (
            (lambda units: units[:1], "托盘应有 2 份，识别到 1 份"),
            (lambda units: [units[0], replace(units[1], rarity="blue")], "托盘里食材的品质和选的不一致"),
            (lambda units: [units[0], replace(units[1], remove=None)], "托盘里有一份没看到「−」"),
        ):
            with self.subTest(reason=reason):
                kitchen = FakeFreeKitchen(STACKS)
                tray, looks = kitchen.tray, []

                def spoiled(observation, tray=tray, looks=looks, spoil=spoil):
                    units = tray(observation)
                    looks.append(len(units))
                    return spoil(units) if looks.count(2) == 2 else units  # as it landed, then on the next look

                kitchen.tray = spoiled
                self.assertEqual((unlock(kitchen).reason, kitchen.starts, kitchen.units), (reason, 0, []))

    def test_a_modal_over_the_tray_before_the_click_ends_the_macro(self):
        """Nothing is confirmed that was not asked for, and the tray under it cannot be emptied."""
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.warning = lambda observation, *, structural=False: MODAL if len(kitchen.units) == 2 else None
        with self.assertRaisesRegex(MacroFailed, "出现了高品质食材确认框；托盘没能清空"):
            unlock(kitchen)
        self.assertEqual(kitchen.starts, 0)


class StartTest(unittest.TestCase):
    """The click of 开始烹饪, and its one retry."""

    def test_a_click_refused_as_stale_is_made_after_checking_again(self):
        kitchen = FakeFreeKitchen(STACKS)
        appliance, checks = kitchen.appliance, []
        kitchen.appliance = lambda observation: checks.append(observation) or appliance(observation)
        refuse(kitchen, "start", 2)
        self.assertEqual((unlock(kitchen).outcome, kitchen.starts), ("unlocked", 1))
        self.assertEqual(len(checks), 3 * 2)  # two pictures before every click

    def test_pictures_that_keep_going_stale_cook_nothing(self):
        kitchen = FakeFreeKitchen(STACKS)
        appliance, checks = kitchen.appliance, []
        kitchen.appliance = lambda observation: checks.append(observation) or appliance(observation)
        refuse(kitchen, "start", 9)
        result = unlock(kitchen)
        self.assertEqual((result.outcome, kitchen.starts, kitchen.units, len(checks)), ("skipped", 0, [], 3 * 2))
        self.assertIn("画面一再过期", result.reason)

    def test_what_changed_while_the_click_was_refused_is_noticed(self):
        kitchen = FakeFreeKitchen(STACKS)

        def start(observation, button):
            kitchen.tool = "oven"
            return STALE

        kitchen.start = start
        self.assertEqual(unlock(kitchen).reason, "底部厨具不是煮锅")

    def test_a_click_that_did_nothing_is_made_once_more(self):
        for ignored, outcome in ((1, "unlocked"), (9, "skipped")):
            with self.subTest(ignored=ignored):
                kitchen = FakeFreeKitchen(STACKS)
                ignore_start(kitchen, ignored)
                result = unlock(kitchen)
                self.assertEqual((result.outcome, kitchen.starts, kitchen.units), (outcome, 2, []))
        self.assertEqual(result.reason, "点了「开始烹饪」后没有开始烹饪")

    def test_the_retry_waits_for_a_current_picture_and_an_active_button(self):
        kitchen = FakeFreeKitchen(STACKS)
        ignore_start(kitchen, 1)
        refuse(kitchen, "start", 2, when=lambda: kitchen.starts == 1)
        self.assertEqual((unlock(kitchen).outcome, kitchen.starts), ("unlocked", 2))
        kitchen = FakeFreeKitchen(STACKS)
        ignore_start(kitchen, 9)
        kitchen.button = lambda observation: SimpleNamespace(enabled=not kitchen.starts, kind="start")
        self.assertEqual((unlock(kitchen).reason, kitchen.starts), ("点了「开始烹饪」后没有开始烹饪", 1))


class ModalTest(unittest.TestCase):
    def kitchen(self):
        return kitchen_tests.HighQualityModalTest().kitchen(fade=1)

    def test_a_confirm_refused_as_stale_is_decided_again(self):
        kitchen = self.kitchen()
        refuse(kitchen, "start", 3, when=lambda: kitchen.modal == "open")
        result = unlock(kitchen, PURPLE_SOUP)
        self.assertEqual((result.outcome, kitchen.cancels, kitchen.starts), ("unlocked", 0, 2))

    def test_a_frame_like_the_modal_after_the_cook_started_is_waited_out(self):
        kitchen = FakeFreeKitchen(STACKS)
        frames = [MODAL, MODAL]
        kitchen.warning = lambda observation, *, structural=False: frames.pop() if kitchen.escapes and frames else None
        self.assertEqual((unlock(kitchen).outcome, kitchen.cancels, kitchen.starts), ("unlocked", 0, 1))


class PagesTest(unittest.TestCase):
    """The pages between 开始烹饪 and the cooking screen."""

    def times_out(self, kitchen, macro=unlock):
        with self.assertRaisesRegex(MacroFailed, "等待结算超时（「菌菇鲜鱼羹」），已停下，没有重做"):
            macro(kitchen)
        self.assertEqual(kitchen.starts, 1)  # never cooked again

    def test_a_page_that_moved_on_by_itself_is_not_tapped(self):
        for script, taps in ((("cutscene", "success", "first_cook", "reward"), [FIRST_COOK, REWARD]),
                             (("cutscene", "success", "failed", "reward"), [REWARD]),  # to one that does not read
                             (("cutscene", "reward", "success"), [SUCCESS])):  # to one still to be read
            with self.subTest(script=script):
                kitchen = FakeFreeKitchen(STACKS, pages=script)
                result, looks = kitchen.result, []

                def moved(observation, kitchen=kitchen, result=result, looks=looks, first=script[1]):
                    page = result(observation)
                    if page is not None and page.kind == first and observation is not None:
                        looks.append(page)
                        if len(looks) == 2:  # the look before the tap
                            kitchen.pages.pop(0)
                            page = result(observation)
                            if page is None:
                                kitchen.pages.pop(0)
                    return page

                kitchen.result = moved
                self.assertEqual(unlock(kitchen).outcome, "unlocked")
                self.assertEqual([point for point in kitchen.clicks if point in (SUCCESS, FIRST_COOK, REWARD)], taps)

    def test_a_page_under_a_modal_is_not_tapped(self):
        kitchen = FakeFreeKitchen(STACKS, pages=("cutscene", "success"))
        tapped, covered = [], []
        click = kitchen.click

        def warning(observation, *, structural=False):
            if structural or not kitchen.pages or len(covered) == 3:
                return None
            covered.append(observation)
            return MODAL

        kitchen.warning = warning
        kitchen.click = lambda observation, *args, **kwargs: tapped.append(observation) or click(observation, *args, **kwargs)
        self.assertEqual(unlock(kitchen).outcome, "unlocked")
        self.assertEqual(len(covered), 3)
        self.assertFalse(any(tap is picture for tap in tapped for picture in covered))

    def test_a_tap_refused_as_stale_is_made_on_the_next_picture(self):
        kitchen = FakeFreeKitchen(STACKS)
        refuse(kitchen, "click", 2, when=lambda: bool(kitchen.pages))
        self.assertEqual(unlock(kitchen).outcome, "unlocked")
        self.assertEqual(kitchen.clicks[-3:], [SUCCESS, FIRST_COOK, REWARD])

    def test_a_page_that_stays_is_tapped_three_times_at_most(self):
        kitchen = FakeFreeKitchen(STACKS, pages=("success",))
        click = kitchen.click

        def stays(observation, point, *, delay=0.35):
            if not kitchen.pages:
                return click(observation, point, delay=delay)
            kitchen.clicks.append(point)
            return SENT

        kitchen.click = stays
        self.times_out(kitchen)
        self.assertEqual(kitchen.clicks.count(SUCCESS), 3)

    def test_esc_needs_the_skip_badge_on_two_pictures(self):
        kitchen = FakeFreeKitchen(STACKS)
        badge = cycle((True, False))
        kitchen.skip_badge = lambda observation: next(badge)
        self.times_out(kitchen)
        self.assertEqual(kitchen.escapes, 0)

    def test_a_cutscene_esc_does_not_end_gets_three_at_most(self):
        kitchen = FakeFreeKitchen(STACKS)
        escapes = counting(kitchen, "escape")
        self.times_out(kitchen)
        self.assertEqual(len(escapes), 3)

    def test_taps_through_the_proficiency_page_are_limited(self):
        def cook(kitchen):
            return FreeCookMacros(kitchen, FAST).cook(SOUP, stock=on_record(), uncounted=nobody)

        kitchen = FakeFreeKitchen(STACKS, pages=("cutscene", "showcase"))
        taps = counting(kitchen, "tap_continue")
        self.times_out(kitchen, cook)
        self.assertEqual(len(taps), 8)
        kitchen = FakeFreeKitchen(STACKS, pages=("cutscene", "showcase", "reward"))
        kitchen.pictured = SOUP.name
        refuse(kitchen, "tap_continue", 9)  # refused ones are not counted
        self.assertEqual((cook(kitchen).outcome, kitchen.continues), ("cooked", 1))

    def test_an_unknown_page_is_only_closed_on_the_explore_page(self):
        kitchen = FakeFreeKitchen(STACKS, pages=("failed",))
        self.times_out(kitchen)
        self.assertEqual(kitchen.taps_away, 0)
        kitchen = FakeFreeKitchen(STACKS, pages=("failed",))
        kitchen.screen = "explore"
        refuse(kitchen, "tap_away", 2)
        result = FreeCookMacros(kitchen, FAST).explore(FEAST, stock=on_record(), uncounted=nobody)
        self.assertEqual((result.outcome, kitchen.taps_away), ("unclear", 1))

    def test_a_stop_after_the_click_ends_the_cook_where_it_is(self):
        kitchen = FakeFreeKitchen(STACKS)
        escape = kitchen.escape

        def stopping():
            kitchen.stopped = True
            return escape()

        kitchen.escape = stopping
        with self.assertRaises(TaskStopped):
            unlock(kitchen)
        self.assertNotIn(SUCCESS, kitchen.clicks)


class OnItsPageTest(unittest.TestCase):
    def test_free_cooking_after_an_explore_page_is_free_cooking_again(self):
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.screen = "explore"
        macros = FreeCookMacros(kitchen, FAST)
        mushroom = free_dish("菌菇鲜鱼羹", "pot", SOUP.slots[:1], SOUP.tabs)  # one slot is a dish too
        self.assertEqual(macros.explore(mushroom, stock=on_record(), uncounted=nobody).outcome, "unlocked")
        self.assertIn("探索菜肴「菌菇鲜鱼羹」选用：香菇（白色 1★）", kitchen.logs)
        kitchen.screen = "free"
        self.assertEqual(macros.unlock(SOUP, stock=on_record(), uncounted=nobody).outcome, "unlocked")

    def test_nothing_is_chosen_while_another_page_is_open(self):
        kitchen = FakeFreeKitchen(STACKS)
        kitchen.screen = "explore"
        with self.assertRaisesRegex(MacroFailed, "不在自由烹饪界面"):
            unlock(kitchen)
        kitchen.screen = "free"
        with self.assertRaisesRegex(MacroFailed, "不在「探索菜肴」页面"):
            FreeCookMacros(kitchen, FAST).explore(SOUP, stock=on_record(), uncounted=nobody)

    def test_a_failure_of_the_list_while_placing_a_unit_empties_the_tray_again(self):
        kitchen = FakeFreeKitchen(STACKS)
        show = kitchen.show_tab

        def fails_after_the_first_unit(tab):
            if kitchen.units:
                raise DetectionFailed("食材列表未滚动。")
            return show(tab)

        kitchen.show_tab = fails_after_the_first_unit
        result = unlock(kitchen)
        self.assertEqual((result.outcome, result.reason, kitchen.units), ("skipped", "食材列表未滚动。", []))

    def test_only_stacks_of_the_dish_are_named(self):
        kitchen = FakeFreeKitchen(STACKS)
        asked = []
        kitchen.cells = lambda observation, names, candidates, *, counts=True: asked.append((names, candidates)) or [
            ListCell("香菇", 3, SHIITAKE_1, 0, 5)]  # gold: out of range
        self.assertEqual(unlock(kitchen).short, True)
        self.assertEqual(asked[0], ({"香菇", "杏鲍菇", "鲑鱼", "鲈鱼"}, tuple(sorted(("香菇", "杏鲍菇", "鲑鱼", "鲈鱼")))))


class Recording(FakeFreeKitchen):
    """After 开始烹饪 the screen shows ``shown``, whatever is sent: (seconds since the click it lasts
    until, what), the last one for good. ``sent`` has what went out since, and when.

    "menu" is the cooking screen with the units still in the tray, "one unit" with one taken out,
    "back" with none left, "no button" with 开始烹饪 hidden; "outline" is a modal while its text does not
    read, as when it fades; "blank" reads as nothing."""

    PAGES = {"success": ResultPage("success", SUCCESS, "菌菇鲜鱼羹"), "typing": ResultPage("success", SUCCESS, "菌菇"),
             "reward": ResultPage("reward", REWARD)}

    def __init__(self, *shown, **kwargs):
        super().__init__(kitchen_tests.STACKS | {kitchen_tests.PURPLE_SHIITAKE: ("香菇", 2, 1, 3, 6)}, **kwargs)
        self.shown = shown
        self.clicked = 0.0
        self.sent: list[tuple[float, str]] = []

    @property
    def what(self):
        if not self.starts:
            return "menu"
        since = round(self.clock - self.clicked, 3)
        return next((what for until, what in self.shown[:-1] if since < until), self.shown[-1][1])

    def send(self, name):
        self.sent.append((round(self.clock - self.clicked, 1), name))
        return SENT

    def mode(self, observation):
        return self.screen if self.what in ("menu", "one unit", "back", "no button") else None

    def tray(self, observation):
        units = super().tray(observation)
        return {"menu": units, "one unit": units[:1]}.get(self.what, [])

    def button(self, observation):
        return super().button(observation) if self.mode(observation) and self.what != "no button" else None

    def warning(self, observation, *, structural=False):
        return MODAL if self.what == "modal" or (self.what == "outline" and structural) else None

    def skip_badge(self, observation):
        return self.what == "badge"

    def result(self, observation):
        return self.PAGES.get(self.what)

    def reward_dish(self, observation, names=None):
        return DishGuess(self.pictured, 0.98, 0.4) if self.pictured else DishGuess("黑暗料理", 0.42, 0.03)

    def start(self, observation, button):
        if not self.starts:
            self.clicked = self.clock
        self.starts += 1
        return self.send("confirm" if button is MODAL else "start")

    def click(self, observation, point, *, delay=0.35):
        if point not in (SUCCESS, FIRST_COOK, REWARD):
            return super().click(observation, point, delay=delay)
        self.send("tap")
        self.clock += delay
        return SENT

    def escape(self):
        return self.send("esc")

    def tap_continue(self, observation):
        return self.send("tap on")

    def tap_away(self, observation):
        return self.send("tap away")

    def dismiss_warning(self, observation, warning):
        self.send("cancel")
        self.shown = ((0, "menu"),)


class TimingTest(unittest.TestCase):
    """What goes out when, in seconds since 开始烹饪, with the timings used in the game."""

    def play(self, *shown, macro="unlock", dish=SOUP, pictured=None, **kwargs):
        kitchen = Recording(*shown)
        kitchen.pictured = pictured
        kitchen.clock = 100.0  # choosing and placing the units took its time
        if macro == "explore":
            kitchen.screen = "explore"
        self.result = getattr(FreeCookMacros(kitchen), macro)(dish, stock=on_record(), uncounted=nobody, **kwargs)
        self.placing = round(kitchen.clicked - 100.0, 2)
        self.ended = round(kitchen.clock - kitchen.clicked, 1)
        self.assertEqual(kitchen.sent.pop(0), (0.0, "start"))
        self.logs = kitchen.logs
        return self.result.outcome, kitchen.sent

    def test_one_more_click_after_a_while_and_then_the_wait_starts_over(self):
        self.assertEqual(self.play((0, "menu")), ("skipped", [(1.8, "start")]))
        self.assertEqual(self.placing, 0.35 * 2 + 0.14)  # two units, then two pictures a moment apart
        self.assertGreaterEqual(self.ended, 1.8 + 4.5)
        self.assertLess(self.ended, 1.8 + 4.5 + 2.0)  # taking the units out again included

    def test_no_second_click_when_a_unit_left_the_tray(self):
        self.assertEqual(self.play((0, "one unit")), ("skipped", []))
        self.assertGreaterEqual(self.ended, 4.5)

    def test_the_button_hidden_for_moments_does_not_add_up_to_a_started_cook(self):
        blinks = [(at / 10, "blank" if at % 10 else "menu") for at in range(5, 100, 5)]
        outcome, sent = self.play(*blinks, (0, "menu"))
        self.assertEqual((outcome, self.result.reason, len(sent)), ("skipped", "点了「开始烹饪」后没有开始烹饪", 1))
        # Hidden for longer, or with a page read, it did start: no second click, though the tray looks full.
        self.assertEqual(self.play((0.9, "blank"), (0, "menu")), ("unclear", []))
        self.assertEqual(self.play((0.1, "typing"), (0, "menu")), ("unclear", []))

    def test_the_modal_is_confirmed_twice_half_a_second_apart_and_then_cancelled(self):
        outcome, sent = self.play((0, "modal"), dish=PURPLE_SOUP)
        self.assertEqual((outcome, sent), ("skipped", [(0.0, "confirm"), (0.6, "confirm"), (1.2, "cancel")]))
        self.assertEqual(sum("已确认" in line for line in self.logs), 1)
        # What is left of it while it fades is neither confirmed again nor cancelled, however long.
        outcome, sent = self.play((0.1, "modal"), (3.0, "outline"), (0, "back"), dish=PURPLE_SOUP)
        self.assertEqual((outcome, sent), ("unclear", [(0.0, "confirm")]))
        self.assertEqual(sum("已确认" in line for line in self.logs), 1)
        # Before a confirm the outline alone is the modal, and out of range it is cancelled at once.
        self.assertEqual(self.play((0, "outline")), ("skipped", [(0.0, "cancel")]))

    def test_the_wait_for_the_cook_starts_at_the_confirm(self):
        for shown, sent in (((1.5, "menu"), (1.7, "modal"), (0, "menu")), [(1.6, "confirm"), (3.4, "start")]), (
                # The button hidden before the modal and after it does not add up to a started cook.
                ((0.3, "blank"), (0.5, "modal"), (0.9, "blank"), (0, "menu")), [(0.4, "confirm"), (2.2, "start")]):
            with self.subTest(shown=shown):
                self.assertEqual(self.play(*shown, dish=PURPLE_SOUP), ("skipped", sent))

    def test_something_like_the_modal_once_the_cook_started_is_left_alone(self):
        self.assertEqual(self.play((1.0, "blank"), (2.0, "modal"), (0, "back"), dish=PURPLE_SOUP),
                         ("unclear", []))

    def test_esc_goes_out_three_times_with_a_pause_and_a_page_is_tapped_once_a_second(self):
        outcome, sent = self.play((0.5, "blank"), (4.5, "badge"), (9.0, "success"), (0, "back"))
        self.assertEqual(outcome, "unlocked")
        # A tap takes 0.3 s, and the pause counts from its end.
        self.assertEqual(sent, [(0.6, "esc"), (1.2, "esc"), (1.8, "esc"), (4.6, "tap"), (5.9, "tap"), (7.2, "tap")])
        self.assertGreaterEqual(self.ended, 9.0 + 0.6)  # a page could still open over the cooking screen
        self.assertLess(self.ended, 9.0 + 1.2)

    def test_a_cooking_screen_counts_only_without_a_page_after_it(self):
        for between in ("blank", "reward"):
            with self.subTest(between=between):
                flickers = [(at / 10, "back" if at % 10 else between) for at in range(25, 65, 5)]
                self.assertEqual(self.play((2.0, "success"), *flickers, (0, "back"))[0], "unlocked")
                self.assertGreaterEqual(self.ended, 6.0 + 0.6)

    def test_without_a_page_naming_the_dish_the_reward_is_waited_for(self):
        self.assertEqual(self.play((1.0, "blank"), (0, "back")), ("unclear", []))
        self.assertGreaterEqual(self.ended, 1.0 + 2.0)
        self.assertLess(self.ended, 1.0 + 2.6)
        # It was there already: tapped away once its picture had all its looks.
        self.assertEqual(self.play((2.0, "reward"), (0, "back")), ("unclear", [(1.0, "tap")]))
        self.assertLess(self.ended, 2.0 + 1.2)
        # Known by its picture, it can show that late; once it is tapped away nothing more is waited for.
        outcome, sent = self.play((1.0, "blank"), (2.6, "back"), (3.0, "reward"), (0, "back"), macro="cook",
                                  pictured=SOUP.name)
        self.assertEqual((outcome, sent), ("cooked", [(2.6, "tap")]))
        self.assertLess(self.ended, 3.0 + 1.2)

    def test_a_title_is_believed_to_name_another_dish_only_after_a_while(self):
        self.assertEqual(self.play((1.4, "typing"), (2.0, "success"), (0, "back"))[0], "unlocked")
        outcome, sent = self.play((3.0, "typing"), (0, "back"))
        self.assertEqual((outcome, self.result.made, sent[0]), ("unclear", "菌菇", (1.4, "tap")))
        self.assertLess(self.ended, 3.0 + 1.2)  # another dish: not waited for any longer

    def test_the_proficiency_page_is_tapped_through_once_a_second_after_the_cutscene(self):
        outcome, sent = self.play((2.0, "badge"), (5.0, "blank"), (6.0, "reward"), (0, "back"), macro="cook",
                                  pictured=SOUP.name)
        self.assertEqual(outcome, "cooked")
        self.assertEqual(sent, [(0.0, "esc"), (0.6, "esc"), (1.2, "esc"), (2.0, "tap on"), (3.0, "tap on"), (4.0, "tap on"),
                                (5.0, "tap")])
        self.assertEqual(self.play((3.0, "blank"), (0, "back"), macro="cook")[1], [(1.2, "tap on"), (2.2, "tap on")])
        self.assertEqual(self.play((3.0, "blank"), (0, "back"))[1], [])  # exploring, such a page is not tapped
        self.assertEqual(self.play((3.0, "no button"), (0, "back"), macro="cook")[1], [])  # nor is a cooking screen

    def test_an_unknown_page_of_a_failed_explore_is_closed_once_after_a_while(self):
        self.assertEqual(self.play((6.0, "blank"), (0, "back"), macro="explore"), ("unclear", [(4.0, "tap away")]))
        self.assertIn("可能是探索失败", self.result.reason)
        self.assertLess(self.ended, 6.0 + 1.2)
        # A page that read was there: what follows it is no failed explore.
        outcome, sent = self.play((1.0, "success"), (7.0, "blank"), (0, "back"), macro="explore")
        self.assertEqual((outcome, sent), ("unlocked", [(0.0, "tap")]))

    def test_a_cook_that_never_comes_back_is_given_up_after_half_a_minute(self):
        kitchen = Recording((0, "blank"))
        with self.assertRaisesRegex(MacroFailed, "等待结算超时"):
            FreeCookMacros(kitchen).unlock(SOUP, stock=on_record(), uncounted=nobody)
        self.assertGreaterEqual(kitchen.clock - kitchen.clicked, 30.0)
        self.assertLess(kitchen.clock - kitchen.clicked, 30.4)


class PictureTest(unittest.TestCase):
    """How sure the picture on 获得物品 has to be."""

    def test_a_close_match_or_a_close_second_is_not_believed(self):
        for guess, outcome in ((DishGuess(SOUP.name, 0.85, 0.13), "cooked"), (DishGuess(SOUP.name, 0.84, 0.4), "unclear"),
                               (DishGuess(SOUP.name, 0.98, 0.12), "unclear"), (DishGuess(None, 0.98, 0.4), "unclear")):
            with self.subTest(guess=guess):
                kitchen = FakeFreeKitchen(STACKS, pages=("reward",))
                kitchen.reward_dish = lambda observation, names=None, guess=guess: guess
                result = FreeCookMacros(kitchen, FAST).cook(SOUP, stock=on_record(), uncounted=nobody)
                self.assertEqual((result.outcome, result.made), (outcome, ""))

    def test_a_picture_once_told_is_not_looked_at_again(self):
        for pictured, outcome, looks in ((SOUP.name, "cooked", 1), ("番茄汤", "unclear", 1), (None, "unclear", 6)):
            with self.subTest(pictured=pictured):
                kitchen = Recording((4.0, "reward"), (0, "back"))
                kitchen.pictured, reads = pictured, []
                read = kitchen.reward_dish
                kitchen.reward_dish = lambda *args, read=read, reads=reads: reads.append(args) or read(*args)
                self.assertEqual((FreeCookMacros(kitchen).cook(SOUP, stock=on_record(), uncounted=nobody).outcome, len(reads)), (outcome, looks))


class StopTest(unittest.TestCase):
    """The task can be stopped at any moment."""

    COMMANDS = ("click", "click_found", "start", "escape", "tap_continue", "tap_away", "scroll", "show_tab",
                "select_appliance", "dismiss_warning")

    class Stopping:
        """``kitchen``, stopped while it answers use number ``moment``. Its commands raise from then
        on, as L1's do. ``pictures`` counts the ones taken, ``late`` those of them after the stop."""

        def __init__(self, kitchen, moment):
            self.kitchen, self.moment = kitchen, moment
            self.uses = self.pictures = self.late = 0

        def __getattr__(self, name):
            value = getattr(self.kitchen, name)
            if not callable(value):
                return value

            def use(*args, **kwargs):
                self.uses += 1
                stops = self.uses == self.moment  # an answer can take more uses (``click_found``)
                self.pictures += name == "observe"
                self.late += name == "observe" and self.kitchen.stopped
                if self.kitchen.stopped and name in StopTest.COMMANDS:
                    raise TaskStopped("任务已停止")
                answer = value(*args, **kwargs)
                self.kitchen.stopped = self.kitchen.stopped or stops
                return answer

            return use

    def test_a_stop_at_any_moment_ends_the_macro_at_once_and_what_it_may_have_used_is_told(self):
        def kitchen():
            screen = kitchen_tests.HighQualityModalTest().kitchen(scrim=1, fade=1)
            screen.script = ["cutscene", "showcase", "first_cook", "reward"]
            screen.units = [SHIITAKE_1]
            return screen

        whole, before, asked, halfway = self.Stopping(kitchen(), None), 0, 0, 0
        made = FreeCookMacros(whole, FAST).cook(PURPLE_SOUP, stock=on_record(), uncounted=nobody)
        for moment in range(1, whole.uses + 1):
            stopping, heard = self.Stopping(screen := kitchen(), moment), []
            try:
                FreeCookMacros(stopping, FAST).cook(PURPLE_SOUP, stock=on_record(), uncounted=heard.append)
            except TaskStopped:
                self.assertLessEqual(stopping.late, 2, moment)  # one, and one to make sure of what it shows
                before, halfway = before + (not screen.starts), halfway + bool(screen.pages)
                asked += screen.modal == "open" and not heard  # the game asks first: nothing is cooked yet
                self.assertTrue(heard == [made.used] if screen.pages else screen.starts or not heard, moment)
            else:  # too late: the last picture had the result on it
                self.assertGreaterEqual(stopping.pictures - stopping.late, whole.pictures - 1, moment)
                self.assertEqual(heard, [])
        self.assertTrue(before and asked and halfway)

    def test_a_click_that_was_refused_used_nothing(self):
        kitchen, heard = FakeFreeKitchen(STACKS), []
        refuse(kitchen, "start", 9)
        result = FreeCookMacros(kitchen, FAST).cook(SOUP, stock=on_record(), uncounted=heard.append)
        self.assertEqual((result.outcome, heard), ("skipped", []))


if __name__ == "__main__":
    unittest.main()
