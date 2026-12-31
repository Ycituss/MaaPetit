"""What the player keeps back (单独保留) stays, also in a slot that the game fills. Such a slot shows one ingredient even when the game
made up a short stock with another, so how many there are of the one shown has to be sure, whichever way a dish came to the stove."""

import json
from types import SimpleNamespace

import pytest

from obsyc.agent.cooking import record
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.vision.batch import Batch
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotShown
from obsyc.agent.cooking.stock.units import StackKey, Used
from obsyc.agent.cooking.stove.l3.cook import CookRun
from obsyc.agent.cooking.stove.l4.stove import RoundSpending
from obsyc.agent.cooking.free.l3.free_cook import FreeCookResult
from obsyc.agent.cooking.dish.l4.account import Account, Spending
from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
from obsyc.agent.cooking.plans.l4.limits import KEEP_ALL, Limits, Reserve
from obsyc.agent.cooking.stove.l4.slot_guard import guard_slots
from obsyc.agent.task_control import TaskStopped
from tests import test_cooking_stove as steps
from tests.backpack_file import put_stock
from tests.cooking_stock_parts import survey
from tests.test_cooking_task import FISH_SOUP, HOTPOT, kitchen, report  # noqa: F401

GRASS_CARP, SALMON = "草鱼", "鲑鱼"
CARP_ID, BLACK_CARP_ID = "41002", "41012"
KEEP = Limits({SALMON: Reserve((0, KEEP_ALL, KEEP_ALL, KEEP_ALL))})


@pytest.fixture
def account(tmp_path, monkeypatch):
    """An account with 10 草鱼 on record, 5 of 1★ and 5 of 2★, and 3 青鱼, that a whole scan saw."""
    monkeypatch.setattr("obsyc.agent.shared.account_files._root", lambda root=None: tmp_path)
    put_stock("default", {CARP_ID: [5, 5, 0], BLACK_CARP_ID: [3, 0, 0]})
    return Account(SimpleNamespace(account_key=lambda: None))  # type: ignore[arg-type]


def on_record(key="default"):
    """The 草鱼 of each star level that are surely there, and whether there are surely no more."""
    return [(level.count, level.sure) for level in record.read_inventory(key).levels(CARP_ID)]


def slot(index, name):
    return SlotShown(index, SimpleNamespace(sure=name is not None, name=name), 0)  # type: ignore[arg-type]


def guard(account, slots, shown, portions=0):
    """What the task holds a dish to whose slots take ``slots`` and show ``shown``: the slots it takes over, and the portions."""
    stove = SimpleNamespace(shown_slots=lambda names: [slot(index, name) for index, name in enumerate(shown)], task=SimpleNamespace(log=lambda text: None))
    recipes = Recipes({"汤": "simple"}, {"汤": slots})
    choices, most = guard_slots(stove, "汤", (), portions, recipes, KEEP, account.stock)  # type: ignore[arg-type]
    return [choice.index for choice in choices], most


# ── how many there are of what a slot shows ─────────────────────────────

@pytest.mark.parametrize("slots, shown, held_to", [
    ([[GRASS_CARP, SALMON], ["葱"]], [GRASS_CARP, "葱"], 10),
    ([[GRASS_CARP, SALMON], [GRASS_CARP]], [GRASS_CARP, GRASS_CARP], 5),
    ([[GRASS_CARP, SALMON], [GRASS_CARP, "葱"]], [GRASS_CARP, None], 5),
    ([[GRASS_CARP, SALMON], [GRASS_CARP, "葱"]], [GRASS_CARP, "葱"], 5),
    ([[GRASS_CARP, SALMON], [GRASS_CARP, "青鱼", SALMON]], [GRASS_CARP, "青鱼"], 3),
], ids=["one slot", "a second one that takes nothing kept", "one that does not read", "one that turns to it when the other runs out",
        "one that is held to what it shows"])
def test_every_slot_that_draws_on_a_stock_counts(account, slots, shown, held_to):
    assert guard(account, slots, shown) == ([], held_to)


def unread(account):
    """So the record is not sure of the 草鱼: the slot is taken over, to be filled by what its list shows."""
    return guard(account, [[GRASS_CARP, SALMON]], [GRASS_CARP]) == ([0], 0)


def test_a_stack_that_nobody_recognized_is_no_doubt_about_a_number(account):
    put_stock("default", {CARP_ID: [5, 5, 0]}, unresolved=[{"rank": 0, "stars": 0, "count": None}])
    assert account.stock.count(GRASS_CARP) == 10  # it can only be more of it


def test_an_old_number_is_not_counted_on(account):
    put_stock("default", {}, unresolved=[{"rank": 0, "stars": 0, "count": None}], whole=False, carried={CARP_ID: [5, 5, 0]})
    assert [number.count for number in record.read_inventory("default").numbers[CARP_ID] if number and number.old] == [5, 5]
    assert unread(account)


def test_what_a_cook_nobody_saw_the_end_of_may_have_used_is_not_counted_on(account):
    said = []
    account.stock.saw({name: survey(name, (1, 0, 5)) for name in (GRASS_CARP, "青鱼")})
    with Spending(account, said.append, "这道菜") as spending:
        spending.may_have_used([Used(GRASS_CARP, 0, None, 5), Used("没有的", 0, None, 5)])
    assert account.stock.unread((GRASS_CARP, "青鱼")) == {GRASS_CARP}
    assert unread(account) and "拿不准" in said[0]
    assert on_record() == [(0, False), (5, False), (0, True)]  # so many are surely there, or more
    record.merge_inventory_levels("default", {CARP_ID: {1: 2, 2: 5}})  # somebody looked again
    assert account.stock.count(GRASS_CARP) == 7


def test_a_cook_of_free_cooking_that_showed_nothing_leaves_a_doubt(account):
    account.stock.saw({GRASS_CARP: survey(GRASS_CARP, (1, 0, 5))})
    account.explored_with([StackKey(0, 1, GRASS_CARP)], lambda text: None, seen=False)
    assert (on_record(), account.stock.shown(GRASS_CARP)) == ([(4, False), (5, True), (0, True)], None)


def test_whose_stock_it_is_is_seen_before_the_cook(account):
    """A cutscene covers the UID, and a stop does not wait for another look."""
    uids = ["CN:123456789"]
    put_stock(uids[0], {CARP_ID: [9, 0, 0]})
    with Spending(Account(SimpleNamespace(account_key=uids.pop)), lambda text: None, "这道菜") as spending:  # type: ignore[arg-type]
        assert uids == []
        spending.may_have_used([Used(GRASS_CARP, 0, None, 5)])
    assert (on_record("CN:123456789")[0], on_record()[0]) == ((4, False), (5, True))
    looks = []
    with Spending(Account(SimpleNamespace(account_key=lambda: looks.append(1))), lambda text: None, "这道菜") as spending:  # type: ignore[arg-type]
        before = len(looks)
        spending.may_have_used([Used(GRASS_CARP, 0, None, 5)])
        assert len(looks) == before > 0


def test_what_could_not_be_taken_off_is_taken_off_with_the_next(account, monkeypatch):
    write, busy = record.consume_inventory, [True]

    def consume(*args, **options):
        if busy and busy.pop():
            raise record.CookingRecordError("料理记录正忙。")
        return write(*args, **options)

    monkeypatch.setattr(record, "consume_inventory", consume)
    run = CookRun(rounds=1, used=[Used(GRASS_CARP, 0, None, 5)])
    with RoundSpending(account, lambda text: None, "这道菜") as spending:
        spending.round_done(run)
        assert account.stock.count(GRASS_CARP) == 5  # they are gone, though that is not written down
        run.used.append(Used(GRASS_CARP, 0, None, 2))
        spending.round_done(run)
        assert account.stock.count(GRASS_CARP) == 3
        busy.append(True)
        run.used.append(Used(GRASS_CARP, 0, None, 1))
        spending.round_done(run)
    assert account.stock.count(GRASS_CARP) == 2  # tried once more when the dish was over


# ── at the stove ────────────────────────────────────────────────────────

class Icons(steps.ScriptedSlots):
    """The slot shows ``shows``, one a picture, the last one stays; None where the icon cannot be told."""

    def __init__(self, *shows):
        super().__init__()
        self.shows, self.asked = list(shows), []

    def shown(self, observation, names=None):
        self.asked.append(names)
        return [slot(0, self.shows.pop(0) if len(self.shows) > 1 else self.shows[0])]


def cook(pictures, icons, **asked):
    """``steps.StoveStepsTest().cook`` with 鲑鱼 kept back: the run, and what was done to the game."""
    stove = steps.ScriptedStove(*pictures)
    asked = {"keep": KEEP.kept, "slot_names": [[GRASS_CARP, SALMON]], **asked}
    return steps.StoveStepsTest().cook(stove, slots=icons, **asked), [did[0] for did in stove.did if did[0] != "wait"], stove.logs


ONE = steps.picture(batch=Batch("read", 1))


@pytest.mark.parametrize("known", [True, False], ids=["the recipe", "nobody knows the recipe"])
def test_no_round_is_started_with_a_kept_ingredient_in_a_slot_of_the_game(known):
    names = {} if known else {"slot_names": None}
    run, did, logs = cook([ONE, ONE, steps.SKIP, ONE], Icons(GRASS_CARP, SALMON), max_portions=9, **names)
    assert (run.stop_reason, run.portions, did.count("start")) == ("reserve_held", 1, 1)
    assert "「鲑鱼」" in logs[-1]
    run, did, _ = cook([ONE], Icons(SALMON), **names)
    assert (run.stop_reason, "start" in did) == ("reserve_held", False)


def test_a_slot_that_cannot_be_told_is_looked_at_again_and_then_not_cooked():
    run, did, logs = cook([ONE, ONE, ONE, steps.SKIP, ONE], Icons(None, GRASS_CARP), max_rounds=1)
    assert (run.stop_reason, did.count("start")) == ("max_rounds_reached", 1)
    run, did, logs = cook([ONE], Icons(None))
    assert (run.stop_reason, "start" in did, "认不准" in logs[-1]) == ("reserve_held", False, True)


TWO = steps.picture(batch=Batch("read", 2))


@pytest.mark.parametrize("asked, after, rounds, told", [
    ({"max_portions": 2}, [steps.SKIP, steps.REWARD], 0, 2), ({"max_rounds": 1}, [steps.SKIP, steps.REWARD], 0, 5),
    ({"max_portions": 2}, [TWO], 0, None), ({"max_portions": 2}, [steps.picture("short")], 0, None), ({"max_portions": 2}, [steps.SKIP, TWO], 1, None),
], ids=["the pages never close", "of a batch nobody read", "the menu never goes away", "the ingredients had run out", "it was counted"])
def test_the_most_that_a_round_may_have_used_is_told_when_nobody_saw_its_end(asked, after, rounds, told):
    heard = []
    run, _, _ = cook([TWO, TWO, *after], Icons(GRASS_CARP), keep=(), uncounted=heard.append, **asked)
    assert run.rounds == rounds
    assert [(use.name, use.units) for used in heard for use in used] == ([(GRASS_CARP, told)] if told else [])


@pytest.mark.parametrize("moment", ["start", "skip"])
@pytest.mark.parametrize("ended_by", [TaskStopped("任务已停止"), RuntimeError("the window is gone")], ids=["a stop", "an error"])
def test_whatever_ends_a_round_once_the_click_went_out_it_is_told_and_goes_on_up(moment, ended_by):
    """Also while the click goes out. The icons were read before: a stop does not wait for the long match of a dish whose recipe
    nobody knows."""
    heard, stove, icons = [], steps.ScriptedStove(steps.MENU, steps.MENU, steps.MENU, steps.SKIP), Icons(GRASS_CARP)

    def ends(*args):
        stove.did.append((moment,))
        raise ended_by

    setattr(stove, moment, ends)
    with pytest.raises(type(ended_by)):
        steps.StoveStepsTest().cook(stove, slots=icons, wait_for_menu=True, max_portions=5,
                                    uncounted=lambda used: heard.append((used, stove.did[-1])))
    assert [([(use.name, use.units) for use in used], last) for used, last in heard] == [([(GRASS_CARP, 5)], (moment,))]
    assert icons.asked == [None, [(GRASS_CARP,)]]


def test_a_stop_before_the_click_tells_nothing():
    heard, stove = [], steps.ScriptedStove(steps.MENU)
    button = stove.button
    stove.button = lambda observation: setattr(stove, "stopped", True) or button(observation)  # type: ignore[method-assign]
    with pytest.raises(TaskStopped):
        steps.StoveStepsTest().cook(stove, slots=Icons(GRASS_CARP), max_portions=5, uncounted=heard.append)
    assert heard == []


# ── a cook left halfway, through the whole task ─────────────────────────

@pytest.mark.parametrize("params", [
    {}, {"plan": [{"recipe": FISH_SOUP, "portions": 2, "materials": []}]}, {"plan": [{"recipe": HOTPOT, "portions": 2, "materials": []}]},
    {"plan": [{"recipe": HOTPOT, "portions": 0, "materials": [], "target": "unlock"}], "explore": True},
    {"plan": [{"recipe": FISH_SOUP, "portions": 0, "materials": [], "target": "unlock"}], "explore": True},
], ids=["selected dish", "list", "free cooking", "explore in free cooking", "explore"])
def test_a_cook_that_was_stopped_leaves_a_doubt_whichever_way_it_came_to_be(kitchen, account, monkeypatch, params):  # noqa: F811
    if params:
        exploring = "explore" in params
        kitchen.recipe_list.statuses = ["unlearned" if exploring else "cookable"]
        monkeypatch.setattr(Account, "collected", lambda self, name: not exploring)

    def at_the_stove(order, rules, *, stock, listener):
        listener.uncounted([Used(GRASS_CARP, 0, 1, 1)])
        raise TaskStopped("任务已停止")

    def in_free_cooking(dish, *, uncounted, **ranges):
        uncounted([StackKey(0, 1, GRASS_CARP)])
        raise TaskStopped("任务已停止")

    kitchen.stove.cook, kitchen.free.cook = at_the_stove, in_free_cooking
    with pytest.raises(TaskStopped):
        auto_cook_task(kitchen, params)
    assert on_record() == [(4, False), (5, True), (0, True)]


@pytest.mark.parametrize("plan, outcome, left", [
    ({"recipe": HOTPOT, "portions": 1, "materials": []}, "unclear", [(4, False), (5, True)]),
    ({"recipe": HOTPOT, "portions": 0, "materials": [], "target": "unlock"}, "unclear", [(4, False), (5, True)]),
    ({"recipe": HOTPOT, "portions": 0, "materials": [], "target": "unlock"}, "cooked", [(4, True), (5, True)]),
    ({"recipe": HOTPOT, "portions": 2, "materials": [], "target": "unlock"}, "cooked", [(2, True), (5, True)]),
    ({"recipe": FISH_SOUP, "portions": 0, "materials": [], "target": "unlock"}, "unclear", [(5, True), (5, True)]),
], ids=["cooked", "explored", "the game knew it", "the game knew it, and more are wanted", "the list says it failed: that takes nothing"])
def test_what_becomes_of_the_stock_when_no_page_names_the_dish(kitchen, account, plan, outcome, left):  # noqa: F811
    exploring = "target" in plan
    path = record.record_path("default")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "cooking_level": 3, "updated_at": None, "inventory": None, "recipes": {},
                                "collected_recipes": {"items": [] if exploring else [HOTPOT], "updated_at": None}}), encoding="utf-8")
    kitchen.recipe_list.statuses = ["unlearned" if exploring else "cookable"]
    kitchen.free.cook = lambda dish, **ranges: FreeCookResult(outcome, "", (StackKey(0, 1, GRASS_CARP),))
    kitchen.free.unlock = kitchen.free.explore = kitchen.free.cook
    auto_cook_task(kitchen, {"plan": [plan], "explore": exploring})
    assert on_record()[:2] == left
    assert any("游戏早就会做" in line for line in kitchen.stove.logs) is (outcome == "cooked")


# ── the dish that is selected already ───────────────────────────────────

def test_what_is_kept_back_goes_with_a_dish_of_a_list_whose_slots_were_seen_to(kitchen, account):  # noqa: F811
    kitchen.stove.shown_slots = lambda names: [slot(index, GRASS_CARP) for index in range(len(names))]
    assert auto_cook_task(kitchen, {"plan": [{"recipe": FISH_SOUP, "portions": 9, "materials": []}], "reserve": {"41270": {"keep": {"1": -1}}}})
    [asked] = kitchen.stove.asked
    assert (list(asked["keep"]), asked["lasts"], asked["max_portions"]) == ([SALMON], True, 5)  # two slots draw on the 10

@pytest.mark.parametrize("params", [{}, {"plan": []}, {"plan": ""}], ids=["selected dish", "an empty list", "no list"])
def test_what_is_kept_back_goes_with_the_selected_dish(kitchen, params):  # noqa: F811
    kitchen.stove.selected_dish = lambda names: FISH_SOUP
    assert auto_cook_task(kitchen, {**params, "max_portions": 3, "reserve": {"41270": {"keep": {"1": -1}}}})
    [asked] = kitchen.stove.asked
    assert (list(asked["keep"]), asked["lasts"], [SALMON in names for names in asked["slot_names"]]) == ([SALMON], False, [True, True])
    assert "接管" not in "".join(kitchen.stove.logs) and "停下" in kitchen.stove.logs[1]  # what is said is what is done
