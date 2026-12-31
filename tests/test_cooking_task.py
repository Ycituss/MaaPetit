"""自动做菜 from its entry to the game and to the user: what the options, the plan and the account record
have the kitchen do, and what is said of it. Only the kitchen is a stand-in (the layer below), so
these tests do not depend on how the task is built."""

import contextlib
from dataclasses import fields, replace
import re
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest

from obsyc.agent.cooking import record
from obsyc.agent.cooking.catalog import load_catalog
from obsyc.agent.cooking.groups import IngredientGroup, IngredientGroupError
from obsyc.agent.cooking.free.l3.free_cook import FreeCookResult
from obsyc.agent.cooking.recipe_facts import FREE_ONLY, LISTED, Recipes
from obsyc.agent.cooking.recipes.l4.listed_dishes import Stands
from obsyc.agent.cooking.screen.l2.selected_dish import DishStatus
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.stove.l3.cook import CookListener, CookRun
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
from obsyc.agent.cooking.dish.l4.cooker import Made
from obsyc.agent.cooking.dish.l4.endings import GOES_ON, outcome
from obsyc.agent.cooking.plans.l4.options import Settings
from obsyc.agent.cooking.plans.l4.places import at_the_stove, in_free_cooking, place_of
from obsyc.agent.cooking.plans.l4.plan import Plan, PlanEntry
from obsyc.agent.cooking.plans.l4.plan_run import cook_plan
from obsyc.agent.cooking.plans.l4.result import Overlay
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped
from tests.backpack_file import put_stock
from tests.cooking_stock_parts import found, survey

FISH_SOUP, MUSHROOM_SOUP, HOTPOT = "时鱼汤", "菌菇鲜鱼羹", "家常什锦砂锅"  # the last is made only in free cooking
FEAST = "奇迹盛宴大锅炖"  # in no list, and not made in free cooking
GRASS_CARP, SALMON = "41002", "41270"  # 草鱼 and 鲑鱼: both dishes above take either, the second one in slot 2
CHINESE = re.compile(r"[\u4e00-\u9fff]")


class Stove:
    """The cooking screen. A cook says its step, makes a round of 2 portions and ends as ``ends`` says
    for it: with a stop reason, or something to raise."""

    task = property(lambda self: self)

    ready = True
    stopped = False

    def __init__(self):
        self.ends = []
        self.asked = []  # the options of each cook
        self.lists = {}  # what the slot list of an ingredient shows
        self.looked_up = []  # the ingredients of each look at the slot lists
        self.logs = []
        self.shown = []
        self.slots = SimpleNamespace(survey_selected=self._survey)

    def _survey(self, choices, wanted, plain=()):
        self.looked_up.append(set(wanted))
        return {name: self.lists[name] for name in wanted}

    def cook(self, order, rules, *, stock, listener):
        self.asked.append({**vars(order), "best_quality": order.best_quality, **vars(rules),
                           "lists": {name: stock.shown(name) for name in self.lists if stock.shown(name)}})
        listener.tell("正在检查菜谱和食材槽")  # nobody hears the steps of the selected dish
        run = CookRun(rounds=1, portions=2)
        listener.progress(run)
        end = self.ends.pop(0) if self.ends else "portions_reached"
        if isinstance(end, Exception):
            raise end
        run.stop_reason = end
        return run

    def account_key(self):
        return None

    def log(self, text):
        self.logs.append(text)

    @contextlib.contextmanager
    def overlay(self):
        yield self.shown.append


class RecipeList:
    """The recipe list, which has every dish."""

    def __init__(self, task):
        self.task = task
        self.statuses = ["cookable"]  # of the dish selected, one a look, the last one stays; None: the screen is closed
        self.select_dish = Mock(return_value=Whole(True))

    def enter_recipe_list(self):
        return 8

    def status(self):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]


class Free:
    """Free cooking, where every cook makes what was asked for."""

    knows_dishes = True

    def __init__(self):
        self.first = False  # the dish cooked was never made before
        self.made = []
        self.allowed = []  # whether some slot of each cook takes purple ingredients

    def enter(self):
        pass

    def open_explore(self):
        return True

    def cook(self, dish, *, uncounted, stock):
        self.made.append(dish)
        self.allowed.append(any(2 in slot.ranks for slot in dish.slots))
        return FreeCookResult("unlocked" if self.first else "cooked", used=(StackKey(0, 1, "草鱼"),))

    def explore(self, dish, **ranges):
        return replace(self.cook(dish, **ranges), outcome="unlocked")

    unlock = explore


@pytest.fixture
def report(monkeypatch):
    """The metrics of the task."""
    report = Mock()
    monkeypatch.setattr("obsyc.agent.telemetry.record_task_metrics", report)
    return report


@pytest.fixture
def kitchen(tmp_path, monkeypatch, report):
    """What the task is given, with an empty account record of its own."""
    monkeypatch.setattr("obsyc.agent.shared.account_files._root", lambda root=None: tmp_path)
    stove = Stove()
    return SimpleNamespace(stove=stove, recipe_list=RecipeList(stove), free=Free())


def dish(recipe, portions=2, materials=()):
    return {"recipe": recipe, "portions": portions, "materials": list(materials)}


# ── what is asked for reaches the kitchen ───────────────────────────────

@pytest.mark.parametrize("plan", ["", [dish(FISH_SOUP)]], ids=["selected dish", "plan"])
@pytest.mark.parametrize("quality, stars, highest, daily, mask", [("gold", 1, False, True, False),
                                                                  ("white", 2, True, False, True)])
def test_every_option_reaches_the_stove(kitchen, tmp_path, plan, quality, stars, highest, daily, mask):
    assert auto_cook_task(kitchen, {
        "plan": plan, "max_quality": quality, "max_stars": stars, "auto_max_batch": highest,
        "stop_when_daily_full": daily, "auto_miracle_feast_screenshot": True,
        "miracle_feast_screenshot_dir": str(tmp_path), "miracle_feast_screenshot_mask_uid": mask})
    [asked] = kitchen.stove.asked
    expected = {"best_quality": quality, "auto_max": highest, "stop_when_daily_full": daily,
                "screenshots": tmp_path, "mask_uid": mask}
    assert {name: asked[name] for name in expected} == expected


@pytest.mark.parametrize("quality, stars, fits", [("white", 3, [(0, 1), (0, 2), (0, 3)]), ("blue", 1, [(0, 1), (1, 1)]),
                                                  ("purple", 2, [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)])])
def test_the_range_of_quality_and_stars_holds_for_what_is_chosen(kitchen, quality, stars, fits):
    """For a slot at the stove, and for whatever goes into the tray of free cooking."""
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=[GRASS_CARP, None]), dish(HOTPOT, 1)], "max_quality": quality, "max_stars": stars})
    [asked], [made] = kitchen.stove.asked, kitchen.free.made
    every = [StackKey(rank, level, "草鱼") for rank in range(4) for level in (1, 2, 3)]
    for allowed in (asked["choices"][0].allowed, made.allowed["草鱼"]):
        assert [(stack.rank, stack.stars) for stack in every if allowed.takes(stack)] == fits


def test_the_stove_is_told_what_each_slot_of_the_dish_accepts(kitchen):
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)]})
    accepted = [list(slot.names or ()) for slot in load_catalog().recipes[FISH_SOUP].slots]
    assert [list(names) for names in kitchen.stove.asked[0]["slot_names"]] == accepted


@pytest.mark.parametrize("recorded, expected", [({"state": "unlocked", "proficiency": 3}, True),
                                                ({"state": "unlocked", "proficiency": 1}, False), (None, None)])
def test_the_stove_is_told_what_the_record_says_of_the_dish(kitchen, monkeypatch, recorded, expected):
    """From 掌握 on, the cooking screen has the batch controls."""
    recipes = {FISH_SOUP: recorded} if recorded else {}
    monkeypatch.setattr("obsyc.agent.cooking.record.read_record", lambda *args: {"recipes": recipes, "inventory": None})
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)]})
    assert kitchen.stove.asked[0]["bar_expected"] is expected


@pytest.mark.parametrize("quality, allowed", [("blue", False), ("purple", True)])
def test_purple_ingredients_are_used_only_when_the_range_has_them(kitchen, monkeypatch, quality, allowed):
    """The three cooks the task fills the tray for itself: 探索 on the dish's own page and in free
    cooking, and a dish made there."""
    kitchen.recipe_list.statuses = ["unlearned"]
    collected = {"collected_recipes": {"items": [], "updated_at": None}, "recipes": {}, "inventory": None}
    monkeypatch.setattr("obsyc.agent.cooking.record.read_record", lambda *args: collected)
    monkeypatch.setattr("obsyc.agent.cooking.record.mark_unlocked", Mock())
    monkeypatch.setattr("obsyc.agent.cooking.record.mark_collected", Mock(return_value=[HOTPOT]))
    explore = [{**dish(name, 0), "target": "unlock"} for name in (FISH_SOUP, HOTPOT)]
    auto_cook_task(kitchen, {"plan": explore, "explore": True, "max_quality": quality})
    collected["collected_recipes"]["items"].append(HOTPOT)
    auto_cook_task(kitchen, {"plan": [dish(HOTPOT, 1)], "max_quality": quality})
    assert kitchen.free.allowed == [allowed] * 3


def test_the_ingredient_groups_are_read_only_when_the_plan_names_one(kitchen):
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    read = Mock(return_value={"u-a": IngredientGroup("鱼", {GRASS_CARP: None})})
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=[GRASS_CARP, None])]}, read)
    read.assert_not_called()
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=["group:u-a", None])]}, read)
    read.assert_called_once_with()
    # A dish left out of the list for now does not need the group it names, which may be gone.
    gone = Mock(side_effect=IngredientGroupError("食材组文件无法读取。"))
    left_out = {**dish(FISH_SOUP, materials=["group:u-a", None]), "portions": "skip"}
    assert auto_cook_task(kitchen, {"plan": [left_out, dish(MUSHROOM_SOUP)]}, gone)


def test_the_star_limit_of_a_group_holds_for_each_of_its_ingredients_in_free_cooking(kitchen):
    group = IngredientGroup("鱼", {GRASS_CARP: None, SALMON: 1})
    auto_cook_task(kitchen, {"plan": [dish(HOTPOT, 1, ["group:u-a", None])]}, lambda: {"u-a": group})
    [made] = kitchen.free.made
    assert [made.allowed[name].takes(StackKey(0, 2, name)) for name in ("草鱼", "鲑鱼")] == [True, False]


@pytest.mark.parametrize("params", [
    {}, {"plan": [dish(FISH_SOUP)]}, {"plan": [dish(FISH_SOUP, materials=["group:u-a", None])]},
    {"plan": [{**dish(FISH_SOUP), "target": "unlock"}], "explore": True},
], ids=["selected dish", "list", "group", "explore"])
def test_all_that_the_stove_can_tell_is_heard_whatever_brought_the_dish_there(kitchen, params):
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    kitchen.stove.cook = cooks = Mock(wraps=kitchen.stove.cook)
    assert auto_cook_task(kitchen, params, lambda: {"u-a": IngredientGroup("鱼", {GRASS_CARP: None})})
    of_a_cook = {"progress", "uncounted"}
    given = {part.name for part in fields(CookListener)} - {"stage", "text"} - of_a_cook  # the steps, by who wants to know them
    for call in cooks.call_args_list:
        unheard = [name for name in given if getattr(call.kwargs["listener"], name) == getattr(CookListener(), name)]
        assert unheard == [], "connect it in Stove._listener of cooking/stove/l4/stove.py"
    assert cooks.called
    assert all(getattr(call.kwargs["listener"], name) for call in cooks.call_args_list for name in of_a_cook)


# ── which dishes are cooked ─────────────────────────────────────────────

def test_every_dish_has_its_place_but_for_those_that_are_made_nowhere():
    recipes = Recipes.load()
    places = {category: place_of(PlanEntry(name, 1), recipes) for name, category in recipes.category.items()}
    assert places == {**dict.fromkeys(LISTED, at_the_stove), FREE_ONLY: in_free_cooking, "miracle": None, "mysterious": None}


def test_whatever_the_game_says_of_a_selected_dish_is_understood():
    assert {*get_args(DishStatus)} == {*Stands} - {Stands.NOT_LISTED, Stands.CLOSED}


def test_a_dish_in_no_list_is_said_and_left_out(kitchen):
    assert auto_cook_task(kitchen, {"plan": [dish(FEAST), dish(FISH_SOUP)]})
    kitchen.recipe_list.select_dish.assert_called_once()
    assert f"{FEAST}：不在菜谱列表里，自动做菜做不了" in kitchen.stove.logs[-1]


@pytest.mark.parametrize("materials, cooked", [([], False), ([GRASS_CARP, None], True)])
def test_a_dish_short_of_ingredients_is_cooked_only_with_ones_chosen(kitchen, materials, cooked):
    """A slot with an ingredient chosen may just be empty: the slot lists say what there is."""
    kitchen.recipe_list.statuses = ["no_ingredients"]
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=materials)]})
    assert bool(kitchen.stove.asked) == cooked


def test_without_the_ingredient_pictures_only_dishes_left_to_the_game_are_cooked(kitchen):
    kitchen.stove.slots = None
    chosen = dish(FISH_SOUP, materials=[GRASS_CARP, None])
    assert auto_cook_task(kitchen, {"plan": [chosen, dish(MUSHROOM_SOUP)]})
    assert [asked["choices"] for asked in kitchen.stove.asked] == [()]
    assert f"「{FISH_SOUP}」缺少食材图标，无法指定食材。" in kitchen.stove.logs
    assert f"{FISH_SOUP}：缺少食材图标，无法指定食材" in kitchen.stove.logs[-1]
    assert not auto_cook_task(kitchen, {"plan": [chosen]})  # nothing at all was made


def test_without_the_screens_templates_a_plan_does_not_start(kitchen):
    kitchen.stove.ready = False
    assert not auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)]})
    kitchen.recipe_list.select_dish.assert_not_called()


def test_slot_lists_that_do_not_open_end_the_plan(kitchen):
    kitchen.stove.slots.survey_selected = Mock(side_effect=MacroFailed("食材列表没能切换分类"))
    assert not auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=[GRASS_CARP, None]), dish(MUSHROOM_SOUP)]})
    assert kitchen.stove.asked == []
    assert kitchen.stove.logs[-1] == f"自动做菜未完成：共 0 轮。\n{FISH_SOUP}：0 份（0 轮），食材列表没能切换分类"


def test_a_record_the_slot_lists_could_not_confirm_does_not_cut_the_portions(kitchen):
    """The last scan may be behind the bag: it is no limit while a stack of the ingredient is unread."""
    put_stock("default", {GRASS_CARP: [2, 0, 0], SALMON: [1, 0, 0]})
    kitchen.stove.lists = {name: Part(survey(name, (1, 0, None)), "未能确认被遮挡的星级") for name in ("草鱼", "鲑鱼")}
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, 5, [[GRASS_CARP, SALMON], None])]})
    assert not [line for line in kitchen.stove.logs if "按库存记录最多制作" in line]


# ── from one dish to the next ───────────────────────────────────────────

def test_what_a_slot_showed_says_nothing_about_the_next_dish(kitchen):
    """An ingredient already in the slot goes first, of those with stock; the most there is, otherwise."""
    in_slot = survey("草鱼", (1, 0, 5), badge=object())  # type: ignore[arg-type]
    kitchen.stove.lists = {"草鱼": Whole(in_slot), "鲑鱼": Whole(survey("鲑鱼", (1, 0, 9)))}
    either = [GRASS_CARP, SALMON]
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP, materials=[either, None]), dish(MUSHROOM_SOUP, materials=[None, either])]})
    assert [asked["choices"][0].name for asked in kitchen.stove.asked] == ["草鱼", "鲑鱼"]


@pytest.mark.parametrize("between, looks", [([], 1), ([dish(HOTPOT, 1)], 2)], ids=["listed dishes", "free cooking"])
def test_the_slot_lists_are_read_once_until_free_cooking_used_something(kitchen, between, looks):
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    plan = [dish(FISH_SOUP, materials=[GRASS_CARP, None]), *between, dish(MUSHROOM_SOUP, materials=[None, GRASS_CARP])]
    assert auto_cook_task(kitchen, {"plan": plan})
    assert (len(kitchen.stove.asked), kitchen.stove.looked_up) == (2, [{"草鱼"}] * looks)
    assert [list(asked["lists"]) for asked in kitchen.stove.asked] == [["草鱼"]] * 2  # the stove counts on it


def test_what_an_explore_used_is_no_longer_counted_on(kitchen):
    kitchen.stove.lists = {"草鱼": Whole(survey("草鱼", (1, 0, 9)))}
    kitchen.recipe_list.statuses = ["cookable", "unlearned", "cookable"]
    plan = [dish(FISH_SOUP, materials=[GRASS_CARP, None]), {**dish(MUSHROOM_SOUP, materials=[None, GRASS_CARP]), "target": "unlock"}]
    assert auto_cook_task(kitchen, {"plan": plan, "explore": True})
    assert found(kitchen.stove.asked[-1]["lists"]["草鱼"]) == [(1, 0, 8)]


# ── what is written down ────────────────────────────────────────────────

def test_a_cook_that_made_nothing_still_writes_down_the_stock_it_read(kitchen):
    kitchen.stove.cook = lambda *args, **options: CookRun(stop_reason="ingredient_choice_failed", surveys={"草鱼": Whole(survey("草鱼", (1, 0, 9)))})
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)]})
    assert record.read_record("default")["inventory"]["items"][GRASS_CARP] == [9, 0, 0]


def test_a_dish_learned_that_cannot_be_written_down_does_not_end_the_plan(kitchen, monkeypatch):
    for name in ("mark_collected", "mark_unlocked"):
        monkeypatch.setattr(f"obsyc.agent.cooking.record.{name}", Mock(side_effect=record.CookingRecordError("无法保存料理记录：磁盘空间不足。")))
    kitchen.free.first = True
    assert auto_cook_task(kitchen, {"plan": [dish(HOTPOT, 1), dish(FISH_SOUP)]})
    assert f"「{HOTPOT}」没有记下：无法保存料理记录：磁盘空间不足。" in kitchen.stove.logs
    kitchen.recipe_list.statuses = ["unlearned", "cookable"]
    assert auto_cook_task(kitchen, {"plan": [{**dish(FISH_SOUP), "target": "unlock"}], "explore": True})
    assert f"「{FISH_SOUP}」没有记下：无法保存料理记录：磁盘空间不足。" in kitchen.stove.logs
    assert len(kitchen.stove.asked) == 2


def test_the_report_of_the_selected_dish_has_what_was_made_and_asked_for(kitchen, report):
    auto_cook_task(kitchen, {"max_portions": 7, "max_quality": "purple"})
    said = {"rounds": 1, "portions": 2, "stop_reason": "portions_reached", "max_portions": 7, "max_quality": "purple"}
    assert {name: report.call_args.kwargs[name] for name in said} == said


def test_only_an_explore_run_reports_how_many_dishes_were_learned(kitchen, report):
    kitchen.recipe_list.statuses = ["unlearned"]
    auto_cook_task(kitchen, {"plan": [{**dish(FISH_SOUP, 0), "target": "unlock"}], "explore": True})
    kitchen.recipe_list.statuses = ["cookable"]
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)]})
    assert [(call.kwargs["unlocked"], call.kwargs["rounds"]) for call in report.call_args_list] == [(1, 0), (None, 1)]


# ── how it ends, and what is said ───────────────────────────────────────

def test_the_reserve_in_force_is_said_first(kitchen):
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)], "reserve": {"50130": {"keep": {"0": 5}}}})  # 香菇, not in this dish
    assert kitchen.stove.logs[0].endswith("：香菇：留 5 个。")
    auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP)], "reserve": {"999999": {"keep": {"0": 5}}}})
    assert "单独保留里有 1 种食材认不出，已忽略" in kitchen.stove.logs


@pytest.mark.parametrize("target, summary", [("cook", "共 0 轮。"), ("unlock", "共 0 轮，探索成功 0 道。")])
def test_a_closed_cooking_screen_ends_the_plan(kitchen, target, summary):
    kitchen.recipe_list.statuses = [None]
    plan = [{**dish(name), "target": target} for name in (FISH_SOUP, MUSHROOM_SOUP)]
    assert not auto_cook_task(kitchen, {"plan": plan, "explore": target == "unlock"})
    assert kitchen.recipe_list.select_dish.call_count == 1
    assert kitchen.stove.logs[-1] == f"自动做菜未完成：{summary}\n{FISH_SOUP}：烹饪界面已关闭"


def test_an_explore_page_that_does_not_open_is_said(kitchen):
    kitchen.recipe_list.statuses = ["unlearned"]
    kitchen.free.open_explore = lambda: False
    auto_cook_task(kitchen, {"plan": [{**dish(FISH_SOUP, 0), "target": "unlock"}], "explore": True})
    assert kitchen.free.made == []
    assert f"{FISH_SOUP}：没能打开这道菜的「探索菜肴」页面，没有尝试探索" in kitchen.stove.logs[-1]


def test_a_plan_ends_at_the_third_dish_in_a_row_the_quality_range_stops(kitchen):
    names = [name for name, recipe in load_catalog().recipes.items() if recipe.category == "simple"][:6]
    over = "purple_slot"
    kitchen.stove.ends = [over, over, "portions_reached", over, over, over]
    assert auto_cook_task(kitchen, {"plan": [dish(name) for name in names]})
    assert len(kitchen.stove.asked) == 6  # a dish that went well starts the count again
    kitchen.stove.ends = [over] * 6
    assert auto_cook_task(kitchen, {"plan": [dish(name) for name in names]})
    assert len(kitchen.stove.asked) == 6 + 3


@pytest.mark.parametrize("plan, said", [
    ("", ["自动做菜已停止（自动做菜 · 当前选中的菜，已完成 1 轮）。"]),
    ([dish(FISH_SOUP), dish(MUSHROOM_SOUP)],
     [f"自动做菜已停止（自动做菜 · {MUSHROOM_SOUP}（2/2），已做 2/2 份（1 轮））。", f"{FISH_SOUP}：2 份（1 轮），已做够份数"]),
], ids=["selected dish", "plan"])
def test_a_stopped_task_says_how_far_it_was(kitchen, plan, said):
    kitchen.stove.ends = ["portions_reached"] * (len(plan) - 1 if plan else 0) + [TaskStopped("任务已停止")]
    with pytest.raises(TaskStopped):
        auto_cook_task(kitchen, {"plan": plan})
    assert kitchen.stove.logs[-1].split("\n") == said


class Tasting(Plan):
    """A run that is after something else than a list the player wrote: a portion of each dish to try it."""

    name = "试菜"

    def __init__(self, dishes):
        super().__init__([PlanEntry(name, 1) for name in dishes])
        self.liked = []

    def done(self, entry, made):
        if outcome(made.stop_reason) != "done":
            return made
        self.liked.append(entry.recipe)
        return replace(made, line="尝过了")

    def then(self, reason):
        return GOES_ON if outcome(reason) == "skipped" else super().then(reason)

    def completed(self, result):
        return bool(self.liked), result.stop_reason

    def counts(self, result):
        return (("尝了 {n} 道", len(self.liked)),)

    def told(self, result, *, failed=False):
        return [*result.dishes, *((entry.recipe, Made("没轮到")) for entry in self.entries[len(result.dishes):])]


@pytest.mark.parametrize("ends, done, summary, told", [
    (["purple_slot"] * 4, True, "自动做菜结束：共 5 轮，尝了 1 道。", [*["超出品质范围"] * 4, "尝过了"]),
    (["portions_reached", MacroFailed("食材列表没有打开")], False, "自动做菜未完成：食材列表没有打开", ["尝过了", *["没轮到"] * 4]),
], ids=["goes on", "failed"])
def test_a_run_of_another_kind_says_itself_what_it_is_after(kitchen, ends, done, summary, told):
    recipes = Recipes.load()
    names, kitchen.stove.ends = list(recipes.category)[:5], ends
    assert cook_plan(kitchen, Overlay(Mock()), Tasting(names), recipes, Settings(), Account(kitchen.stove)) is done
    said, *lines = kitchen.stove.logs[-1].split("\n")
    assert (said, [line.partition("：")[0] for line in lines]) == (summary, names)
    assert [line for line, end in zip(lines, told, strict=True) if not line.endswith(end)] == []


def test_a_step_that_fails_ends_the_plan_as_not_completed(kitchen):
    kitchen.stove.ends = [MacroFailed("食材列表没有打开")]
    assert not auto_cook_task(kitchen, {"plan": [dish(FISH_SOUP), dish(MUSHROOM_SOUP)]})
    assert (len(kitchen.stove.asked), kitchen.stove.logs[-1]) == (1, "自动做菜未完成：食材列表没有打开")
    assert kitchen.stove.shown[-1] == "自动做菜未完成\n食材列表没有打开"


@pytest.mark.parametrize("params", [
    {}, {"max_portions": 3}, {"plan": [dish(FISH_SOUP), dish(HOTPOT, 1)]},
    {"plan": [{**dish(FISH_SOUP), "target": "unlock"}], "explore": True},
], ids=["selected dish", "selected dish, portions", "plan", "explore"])
def test_the_overlay_speaks_the_clients_language_and_the_log_chinese(kitchen, monkeypatch, params):
    monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": "en-US"}})
    assert auto_cook_task(kitchen, params)
    assert kitchen.stove.shown and not [text for text in kitchen.stove.shown if CHINESE.search(text)]
    assert "自动做菜结束" in kitchen.stove.logs[-1]
