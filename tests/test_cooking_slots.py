"""The slot macros when the list, a badge or a count is not as expected: they refuse, look again or put back.

The usual ways through are in ``test_cooking_auto_cook``, whose kitchen is used here."""

import dataclasses
import unittest
from types import SimpleNamespace

from tests.cooking_stock_parts import held_to, stacks, survey
from tests.cooking_stove_screens import cook_with
from obsyc.agent.cooking.plans.l4.limits import Limit, Reserve
from obsyc.agent.cooking.slots.l3.chosen_slot import ChosenSlot
from obsyc.agent.cooking.slots.l3.round_budget import Filled, Given, Ledgers, Refused, RoundBudget, SlotNeed
from obsyc.agent.cooking.slots.l3.slots import SlotMacros
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.layers.l1 import NOT_SENT, STALE
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped
from tests import test_cooking_auto_cook as kitchen_tests

SENT = kitchen_tests.SENT
ONE_STAR = StackKey(0, 1, "鲑鱼")
BLUE, SALMON1, PERCH = (204, 196), (340, 196), (204, 265)


def minus(center):
    """The badge's minus button of the stack at ``center``."""
    return center[0] + 13, center[1] - 24


def choices(count=1, **changes):
    choice = dataclasses.replace(kitchen_tests.ChooseIngredientTest.CHOICE, **changes)
    return [dataclasses.replace(choice, index=index) for index in range(count)]


def kitchen(salmon=20, slot=None, other=None, **kwargs):
    return kitchen_tests.FakeKitchen(
        {BLUE: ("蓝带荷包鱼", 1, 0, 20), SALMON1: ("鲑鱼", 1, 0, salmon), PERCH: ("黄脚立", 1, 0, 40)},
        [BLUE] * 5 if slot is None else slot, [PERCH] * 5 if other is None else other, **kwargs)


def prepare(screen, want, choice=None, survey=None):
    """One slot of a round of its own: (units, why not) and the plan."""
    plan = ChosenSlot(choice or choices()[0], survey=survey)
    return kitchen_tests.prepare(SlotMacros(screen, screen), plan, want), plan


class RefusalTest(unittest.TestCase):
    def test_a_slot_that_cannot_be_judged_is_left_as_it_is(self):
        def no_slots(screen):
            screen.slots = lambda observation, max_quality: SimpleNamespace(slots=[])

        def unsure(screen):
            read = screen.slot_icon
            screen.slot_icon = lambda seen, center, names: dataclasses.replace(read(seen, center, names), margin=0.0)

        def unread_stock(screen):
            screen.stacks[SALMON1][3] = None

        def no_tab(screen):
            screen.show_tab = lambda tab: False

        for change, why in ((no_slots, "没有找到第 1 个食材槽"), (unsure, "认不出第 1 个槽位里现在的食材"),
                            (unread_stock, "读不清「鲑鱼」的库存数量"), (no_tab, "食材列表没能切换分类")):
            with self.subTest(why=why):
                screen = kitchen()
                change(screen)
                (units, problem), _ = prepare(screen, 3)
                self.assertEqual((units, problem, screen.slot, screen.open), (0, why, [BLUE] * 5, False))

    def test_units_a_badge_does_not_give_back_are_tried_under_all_and_then_refused(self):
        screen = kitchen()
        click = screen.click
        screen.click = lambda seen, point, *, delay=0.18: (
            SENT if point == minus(BLUE) else click(seen, point, delay=delay))
        (units, problem), _ = prepare(screen, 3)
        self.assertEqual((units, problem), (0, "没能把「蓝带荷包鱼」从槽位里拿出来"))
        self.assertEqual((screen.tab_trail, screen.slot, screen.open), ([3, 0], [BLUE] * 5, False))

    def test_a_badge_click_that_stays_stale_gives_up_without_an_old_click(self):
        screen = kitchen()
        click = screen.click
        screen.click = lambda seen, point, *, delay=0.18: (
            STALE if point == minus(BLUE) else click(seen, point, delay=delay))
        (units, problem), _ = prepare(screen, 3)
        self.assertEqual((units, problem), (0, "取出槽位里的食材时画面一再过期，没有按旧画面继续点。"))
        self.assertEqual((screen.slot, screen.open), ([BLUE] * 5, False))

    def test_a_list_that_does_not_open_ends_the_step(self):
        screen = kitchen()
        screen.is_open = lambda observation: False
        for step in (lambda macros: kitchen_tests.prepare(macros, ChosenSlot(choices()[0]), 3),
                     lambda macros: macros.survey_selected(choices(), {"鲑鱼"})):
            with self.assertRaisesRegex(MacroFailed, "点开食材槽后没有出现食材列表"):
                step(SlotMacros(screen, screen))

    def test_a_stop_in_the_list_clicks_nothing_more(self):
        for step in (lambda screen: prepare(screen, 3),
                     lambda screen: SlotMacros(screen, screen).survey_selected(choices(), {"鲑鱼"})):
            with self.subTest():
                screen = kitchen()
                screen.page_of = {PERCH: 1}
                read = screen.cells

                def cells(*args, screen=screen, read=read, **kwargs):
                    screen.stopped = True
                    return read(*args, **kwargs)

                screen.cells = cells
                with self.assertRaises(TaskStopped):
                    step(screen)
                self.assertEqual((screen.clicks, screen.open, screen.slot), ([screen.SLOT], True, [BLUE] * 5))

    def test_a_survey_that_fails_closes_the_list_again(self):
        screen = kitchen()
        screen.show_tab = lambda tab: screen.tab_trail.append(tab)
        with self.assertRaisesRegex(MacroFailed, "食材列表没能切换分类"):
            SlotMacros(screen, screen).survey_selected(choices(), {"鲑鱼"})
        self.assertEqual((screen.tab_trail, screen.open), ([3, 0], False))


class SeenInPartTest(unittest.TestCase):
    """A game that does not go on in the list leaves open what comes after."""

    def test_what_was_seen_fills_the_slot_and_the_account_hears_whether_that_is_all(self):
        there = survey("鲑鱼", (1, 0, 20))
        for answers, read in ((True, Whole(there)), (False, Part(there, "翻页没有反应，说不准列表是不是到头了"))):
            with self.subTest(answers=answers):
                screen = kitchen()
                screen.page_of = {BLUE: 0, SALMON1: 8, PERCH: 20}
                if not answers:
                    screen.stack_list.game.answer = lambda nth, by, game=screen.stack_list.game: (
                        0.0 if by > 0 and game.at >= 9 * game.stops else by)
                macros = SlotMacros(screen, screen)
                for turn in range(2):  # the second one begins near the stacks and ends once it has met them: it knows no more
                    plan = ChosenSlot(choices()[0])
                    self.assertEqual((kitchen_tests.prepare(macros, plan, 3 + turn), plan.read), ((3 + turn, None), read))
                self.assertNotIn("top", screen.turns)

    def test_a_stack_whose_stars_a_badge_hides_is_no_part_of_what_was_read(self):
        screen = kitchen(slot=[SALMON1] * 3)
        cells = screen.cells
        screen.cells = lambda *args, **kwargs: [dataclasses.replace(cell, stars=0) if cell.name == "鲑鱼" else cell for cell in cells(*args, **kwargs)]
        macros = SlotMacros(screen, screen)
        found = macros.survey_selected(choices(require_stars=True), {"鲑鱼"})["鲑鱼"]
        self.assertEqual(found, Part(survey("鲑鱼"), "未能确认「鲑鱼」被遮挡的星级"))


class StageTest(unittest.TestCase):
    def test_the_step_under_way_is_shown_in_the_windows_language_and_logged_in_the_games(self):
        words = {"检查所用食材的库存": "Checking stock", "正在核对食材和份数": "Checking slots",
                 "正在为第 {slot} 格{action}「{name}」": "{action} {name}, slot {slot}",
                 "正在取出第 {slot} 格的「{name}」": "Take {name} out of slot {slot}",
                 "选择": "Select", "检查": "Check", "鲑鱼": "Salmon", "蓝带荷包鱼": "Sunfish"}
        screen, shown = kitchen(), []
        run = cook_with(kitchen_tests.KitchenMacros(screen), max_portions=3, wait_for_menu=False, choices=choices(),
                        stage=shown.append, text=CookingText(words))
        self.assertEqual(run.portions, 3)
        self.assertEqual(shown[:5], ["Check Salmon, slot 1", "Checking stock", "Take Sunfish out of slot 1", "Select Salmon, slot 1",
                                     "Checking slots"])
        self.assertEqual([text for text in screen.logs if text.startswith(("检查", "正在"))],
                         ["检查所用食材的库存。", "正在取出第 1 格的「蓝带荷包鱼」。", "正在为第 1 格选择「鲑鱼」。"])


class CoveredStackTest(unittest.TestCase):
    """A stack of the other slot: its badge hides the stars, so a unit is put in and checked on its card."""

    def screen(self, salmon=20, slot=None, other=None, masked=True):
        screen = kitchen(salmon, slot=slot or [], other=[SALMON1] if other is None else other)
        cells = screen.cells
        screen.cells = lambda *args, **kwargs: [
            dataclasses.replace(cell, stars=0) if masked and cell.center in screen.slot + screen.other else cell
            for cell in cells(*args, **kwargs)]
        screen.check_ingredient = lambda seen, name, stars, names: screen.stacks[screen.popup_at][1] == stars
        return screen

    def test_a_probe_that_cannot_be_taken_back_ends_the_choice(self):
        def no_minus(screen):
            screen.badges = lambda observation, badges=screen.badges: [] if screen.slot else badges(observation)

        def not_sent(screen):
            screen.click = lambda seen, point, *, delay=0.18, click=screen.click: (
                NOT_SENT if point == minus(SALMON1) else click(seen, point, delay=delay))

        def nothing_back(screen):
            screen.click = lambda seen, point, *, delay=0.18, click=screen.click: (
                SENT if point == minus(SALMON1) else click(seen, point, delay=delay))

        def both_back(screen):
            def click(seen, point, *, delay=0.18, click=screen.click):
                if point == minus(SALMON1):
                    screen.other.pop()
                return click(seen, point, delay=delay)

            screen.click = click

        for change, why in ((no_minus, "没找到刚放入的食材的减号"), (not_sent, "没能撤回刚放入的食材"),
                            (nothing_back, "撤回食材后未能确认槽位数量"), (both_back, "撤回食材后未能确认其他槽位数量")):
            with self.subTest(why=why):
                screen = self.screen(other=[SALMON1] * 2)
                change(screen)
                (units, problem), plan = prepare(screen, 1, choices(require_stars=True)[0])
                self.assertEqual((units, problem, plan.survey, screen.open), (0, why, None, False))

    def test_a_count_off_after_a_look_at_the_card_ends_the_choice(self):
        screen = self.screen(slot=[SALMON1] * 5)
        counts = screen.slot_counts
        screen.slot_counts = lambda seen, center: (4, 5) if screen.clicks[-1:] == [SALMON1] else counts(seen, center)
        (units, problem), _ = prepare(screen, 5, choices(require_stars=True)[0])
        self.assertEqual((units, problem), (0, "查看食材详情后，槽位数量与预期不符"))

    def test_a_covered_stack_without_a_free_unit_leaves_the_slot_empty(self):
        screen = self.screen(5, other=[SALMON1] * 5)  # the other slot holds all of it
        settles = screen.stack_list.settles
        (units, problem), plan = prepare(screen, 3, choices(require_stars=True)[0], survey("鲑鱼", (1, 0, 5)))
        self.assertEqual((units, problem), (0, "没能把「鲑鱼」放进槽位"))
        self.assertEqual((plan.stock, plan.out, screen.slot, screen.other), (0, True, [], [SALMON1] * 5))
        self.assertGreater(screen.stack_list.settles, settles + 1)  # looked again before it said so

    def test_a_card_that_adds_more_than_one_unit_is_not_trusted(self):
        screen = self.screen(other=[SALMON1] * 5)
        click = screen.click

        def twice(seen, point, *, delay=0.18):
            click(seen, point, delay=delay)
            return click(seen, point, delay=delay)

        screen.click = twice
        (units, problem), _ = prepare(screen, 3, choices(require_stars=True)[0], survey("鲑鱼", (1, 0, 20)))
        self.assertEqual((units, problem), (0, "未能确认刚放入 1 个「鲑鱼」"))

    def test_a_stale_run_of_plus_is_aimed_again_from_the_new_picture(self):
        screen = kitchen(slot=[])
        press, answers, bases = screen.press, [STALE, SENT], []

        def refused_once(seen, point, times, *, interval=0.12):
            bases.append(seen)
            return STALE if answers.pop(0) is STALE else press(seen, point, times, interval=interval)

        screen.press = refused_once
        self.assertEqual(prepare(screen, 4)[0], (4, None))
        self.assertEqual(screen.runs, [(screen.PLUS, 3)])
        self.assertIsNot(bases[0], bases[1])


class SharedSlotsTest(unittest.TestCase):
    """Two slots of one ingredient: which of them may be kept as they are."""

    def full(self, salmon=20):
        """Both slots full from one stack, and what the survey of the list says about it."""
        screen = kitchen(salmon, slot=[SALMON1] * 5, other=[SALMON1] * 5)
        macros = SlotMacros(screen, screen)
        chosen = choices(2, require_stars=True)
        return screen, macros, [ChosenSlot(held_to(choice, 1)) for choice in chosen], macros.survey_selected(chosen, {"鲑鱼"})["鲑鱼"].all

    @staticmethod
    def confirmed(macros, plans, stock, want=5):
        return macros.confirmed_slots(plans, stock, want, RoundBudget())

    def test_two_full_slots_are_kept_only_on_one_verified_stack(self):
        screen, macros, plans, stock = self.full()
        self.assertEqual(stock.badge.placed, 10)
        self.assertEqual(self.confirmed(macros, plans, stock), {0, 1})
        self.assertEqual([(plan.stack, plan.left, plan.stock) for plan in plans], [(ONE_STAR, 20, 20)] * 2)

        def unsure(screen):
            read = screen.slot_icon
            screen.slot_icon = lambda seen, center, names: dataclasses.replace(read(seen, center, names), margin=0.0)

        def one_short(screen):
            screen.other.pop()

        def both_changed(screen):
            screen.slot[:] = screen.other[:] = [PERCH] * 5

        def background(screen):
            rows = [SimpleNamespace(center=screen.SLOT, rarity="normal"),
                    SimpleNamespace(center=screen.OTHER, rarity="blue")]
            screen.slots = lambda observation, max_quality: SimpleNamespace(slots=rows)

        def one_row(screen):
            screen.slots = lambda observation, max_quality: SimpleNamespace(
                slots=[SimpleNamespace(center=screen.SLOT, rarity="normal")])

        for change in (unsure, one_short, both_changed, background, one_row):
            with self.subTest(change=change.__name__):
                screen, macros, plans, stock = self.full()
                change(screen)
                self.assertEqual(self.confirmed(macros, plans, stock), set())
                self.assertEqual([(plan.stack, plan.stock) for plan in plans], [(None, None)] * 2)

    def test_a_survey_that_does_not_carry_the_round_keeps_no_slot(self):
        for name, change in (("badge over other units", {"badge": 9}), ("unread", {"stacks": [(1, 0, None)]}),
                             ("another level", {"stacks": [(2, 0, 20)]}), ("too few", {"stacks": [(1, 0, 9)]}),
                             ("two alike", {"stacks": [(1, 0, 12), (1, 0, 12)]})):
            with self.subTest(name):
                _, macros, plans, stock = self.full()
                if "badge" in change:
                    stock = dataclasses.replace(stock, badge=dataclasses.replace(stock.badge, placed=change["badge"]))
                else:
                    stock = dataclasses.replace(stock, stacks=stacks("鲑鱼", *change["stacks"]))
                self.assertEqual(self.confirmed(macros, plans, stock), set())

    def test_a_kept_slot_holding_more_than_its_share_is_not_kept(self):
        # 8 left for two slots: the first still holds 5, so the other could not get its 4.
        for held, kept in ((5, set()), (4, {0})):
            with self.subTest(held=held):
                screen, macros, plans, stock = self.full()
                self.assertEqual(self.confirmed(macros, plans, stock), {0, 1})
                macros.charge(plans, 6)
                screen.stacks[SALMON1][3] = 8
                screen.slot[:], screen.other[:] = [SALMON1] * held, [PERCH] * 4
                self.assertEqual(macros.refilled_slots(plans, 4, RoundBudget()), kept)

    def test_the_badge_is_looked_at_again_when_the_survey_has_none(self):
        for refuse, kept in ((False, {0, 1}), (True, set())):
            with self.subTest(refuse=refuse):
                screen, macros, plans, stock = self.full()
                plans[0].stack = ONE_STAR
                opened, show = screen.opened, screen.show_tab
                if refuse:
                    screen.show_tab = lambda tab, show=show: False
                self.assertEqual(self.confirmed(macros, plans, dataclasses.replace(stock, badge=None)), kept)
                self.assertEqual((screen.opened, screen.open), (opened + 1, False))

    def test_a_failure_at_the_badge_closes_the_list_and_ends_the_step(self):
        screen, macros, plans, stock = self.full()
        plans[0].stack = ONE_STAR

        def broken():
            raise DetectionFailed("食材列表的画面一再过期")

        screen.stack_list.settle = broken
        with self.assertRaisesRegex(MacroFailed, "食材列表的画面一再过期"):
            self.confirmed(macros, plans, dataclasses.replace(stock, badge=None))
        self.assertFalse(screen.open)

    def test_what_may_be_used_by_level(self):
        there = stacks("鲑鱼", (1, 0, 9), (2, 0, 6), (2, 1, 4), (3, 0, None))
        self.assertEqual(Limit("鲑鱼", max_rank=1, max_stars=2).of(there).levels(), {1: 9, 2: 10})
        self.assertEqual(Limit("鲑鱼", max_rank=1).of(there).levels(), {})  # the 3★ count did not read
        self.assertEqual(Limit("鲑鱼", Reserve((0, 4, 9, 0)), 1, 2).of(there).levels(), {1: 5, 2: 1})
        self.assertEqual(Limit("鲑鱼", Reserve(total=5), 1).of(stacks("鲑鱼", (1, 0, 9), (2, 0, 6))).levels(), {0: 10})


class LedgerTest(unittest.TestCase):
    """The stock two slots of one ingredient share over the rounds of a cook, without a screen."""

    def setUp(self):
        self.ledgers = Ledgers()

    def plans(self, *there, reserve=Reserve()):
        return [ChosenSlot(choice, survey=survey("鲑鱼", *there)) for choice in choices(2, allowed=Limit("鲑鱼", reserve))]

    def fill(self, plan, budget, want=5, uses=2, separate=None):
        """Give the slot what it may take of the first stack, as ``put_in`` does. The units."""
        share = self.ledgers.allow(plan, SlotNeed(want, uses), budget, 0)
        stack = share.stacks[0]
        pool = plan.choice.allowed.pool(stack.key)
        most = min(stack.count, share.room[pool])
        units = min(share.units, most)
        share.room[pool] -= units
        self.ledgers.record(plan, Filled(units, (Given(stack, units, most),), separate), share.stock)
        return units

    def test_the_slots_of_a_round_never_take_the_same_units(self):
        plans, budget = self.plans((1, 0, 7)), RoundBudget()
        self.assertEqual([self.fill(plan, budget) for plan in plans], [3, 3])  # 7 make 3 portions, not 5
        self.assertEqual([plan.stock for plan in plans], [7, 7])  # both say what the dish may use in all

    def test_a_round_is_charged_to_the_stack_that_feeds_both_slots(self):
        plans, budget = self.plans((1, 0, 14)), RoundBudget()
        for plan in plans:
            self.fill(plan, budget)
        self.assertIs(plans[0].source, plans[1].source)
        self.ledgers.charge(plans, 5)
        self.assertEqual((plans[0].source.left, [plan.drawn_from for plan in plans]), (4, [14, 9]))
        # 4 are left: 2 for each slot, although each alone could still give its own count.
        self.assertEqual([self.ledgers.can_refill(plans, want) for want in (2, 3)], [True, False])

    def test_two_stacks_of_one_level_feed_a_slot_each(self):
        plans, budget = self.plans((1, 0, 6), (1, 0, 6)), RoundBudget()
        self.fill(plans[0], budget)
        self.fill(plans[1], budget, separate=6)  # seen beside the one in use
        self.assertIsNot(plans[0].source, plans[1].source)
        self.ledgers.charge(plans, 5)
        self.assertEqual([plan.source.left for plan in plans], [1, 1])
        # The level still holds 2, but the game refills a slot from its own stack only.
        self.assertEqual([self.ledgers.can_refill(plans, want) for want in (1, 2)], [True, False])

    def test_a_slot_the_game_gave_away_shares_the_round_and_the_dish_keeps_its_stock(self):
        """#1538: what the round left for that slot was taken for the dish's whole stock, and the dish changed its
        fish early."""
        plans, budget = self.plans((1, 0, 50), reserve=Reserve((0, 10, 0, 0))), RoundBudget()
        for plan in plans:
            self.fill(plan, budget)
        self.ledgers.charge(plans, 5)
        self.assertTrue(self.ledgers.can_refill(plans, 5))
        budget = RoundBudget()  # the next round: only slot 0 still shows the ingredient, 5 of it
        self.assertTrue(self.ledgers.share_rest(plans, {0: 5}, 5, budget))
        self.assertEqual(self.fill(plans[1], budget, uses=1), 5)
        self.assertEqual(plans[1].stock, 30)  # 50 less 10 cooked and 10 kept, not the 25 beyond slot 0
        # Slot 0 holding more than its share must give the excess back first.
        self.assertTrue(self.ledgers.share_rest(plans, {0: 5}, 5, RoundBudget()))
        self.assertFalse(self.ledgers.share_rest(plans, {0: 39}, 5, RoundBudget()))

    def test_a_list_that_leaves_out_what_the_slots_hold_does_not_shorten_the_cook(self):
        plans, budget = self.plans((1, 0, 20)), RoundBudget()
        for plan in plans:
            self.fill(plan, budget)
        self.ledgers.charge(plans, 5)
        for holding, usable in ((10, 10), (0, 0)):  # 0: another slot takes it too, so the read stands
            with self.subTest(holding=holding):
                plan = plans[0]
                plan.survey = survey("鲑鱼", (1, 0, 0))  # all 10 left are in the slots
                need = SlotNeed(5, 2)
                if usable:
                    self.assertEqual(self.ledgers.allow(plan, need, RoundBudget(), holding).units, 5)
                else:
                    with self.assertRaisesRegex(Refused, "只有 0 个，2 格都用它，不够做 1 份"):
                        self.ledgers.allow(plan, need, RoundBudget(), holding)
                self.assertEqual(plan.stock, usable)

    def test_a_slot_fed_by_two_star_levels_is_charged_for_both(self):
        plan = ChosenSlot(choices(allowed=Limit("鲑鱼", Reserve((0, 1, 0, 0))))[0], survey=survey("鲑鱼", (1, 0, 4), (2, 0, 9)))
        share = self.ledgers.allow(plan, SlotNeed(5), RoundBudget(), 0)
        self.assertEqual((share.units, share.room), (5, {1: 3, 2: 9}))
        one, two = share.stacks
        self.ledgers.record(plan, Filled(5, (Given(one, 3, 3), Given(two, 2, 9))), share.stock)
        self.assertEqual((plan.stack, plan.left, self.ledgers.can_refill([plan], 1)), (None, 0, False))
        self.ledgers.charge([plan], 5)
        # Which units went is not known: each level gave at most what was put in from it.
        plan.survey = survey("鲑鱼", (1, 0, 1), (2, 0, 0))  # the list leaves out what the slot holds again
        self.assertEqual(self.ledgers.allow(plan, SlotNeed(5), RoundBudget(), 5).stock.room(), {1: 0, 2: 5})


if __name__ == "__main__":
    unittest.main()
