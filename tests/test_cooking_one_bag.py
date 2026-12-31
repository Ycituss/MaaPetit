"""自动做菜 from its entry down to the clicks, with the stove and free cooking over one bag: the two fake kitchens
(``test_cooking_auto_cook``, ``test_cooking_explore``) count the same units. Whichever way a dish is made, what has to stay stays, what
one dish used is gone for the next, and in the end the account's record has what the bag has."""

import contextlib
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import pytest

from obsyc.agent.cooking import record
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.plans.l4 import auto_cook
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.layers.l3.coverage import Whole
from tests import test_cooking_auto_cook as listed
from tests import test_cooking_explore as tray
from tests.backpack_file import put_stock

RECIPES = Recipes.load()
IDS = {name: material for material, name in RECIPES.materials.items()}
SOUP, STEW, MUSHROOMS, GRILL = "时鱼汤", "菌菇鲜鱼羹", "菌菇汤", "家常什锦烧烤"  # the last one is made only in free cooking
CARP, BLACK_CARP, TILAPIA, SHIITAKE = "草鱼", "青鱼", "罗非鱼", "香菇"


class Stack(list):
    """A stack as one of the two kitchens has it, its units at 3. ``twin`` is the same one in the other."""

    twin = None

    def __setitem__(self, index, value):
        super().__setitem__(index, value)
        list.__setitem__(self.twin, index, value)


class Tray(FreeCookMacros):
    def cook(self, dish, **options):
        kitchen = self._vision
        kitchen.made = kitchen.pictured = dish.name
        kitchen.script = ["cutscene", "reward"]
        return super().cook(dish, **options)


class Bag:
    """A bag of (ingredient, stars, units), a stack each and all of them white, with the kitchen that cooks from it. ``puts`` is what
    the game puts into the slots of a listed dish by itself."""

    def __init__(self, *stacks, puts=(TILAPIA, TILAPIA)):
        assert not any(RECIPES.quality[name] for name, _, _ in stacks)
        places = [(136 + 68 * index, 196) for index in range(len(stacks))]
        self._stove = listed.FakeKitchen({place: (name, stars, 0, units) for place, (name, stars, units) in zip(places, stacks)}, [], [])
        self._tray = tray.FakeFreeKitchen({place: (name, 0, stars, units, RECIPES.tab(name)) for place, (name, stars, units) in zip(places, stacks)})
        for place in places:
            one, other = Stack(self._stove.stacks[place]), Stack(self._tray.stacks[place])
            one.twin, other.twin = other, one
            self._stove.stacks[place], self._tray.stacks[place] = one, other
        self._stove.tab_of = {name: RECIPES.tab(name) for name, _, _ in stacks}
        self._stove.dish_status = lambda observation, button: "cookable"  # it is looked at once more before each click
        self._stove.unlearned = lambda observation: False
        self._stove.overlay = lambda: contextlib.nullcontext(lambda text: None)
        self._tray.knows_dishes = True
        self._puts = puts
        self.task = self._stove

    # ── the recipe list ─────────────────────────────────────────────────
    def enter_recipe_list(self):
        self._tray.screen = "recipes"
        return 8

    def status(self):
        return "cookable"

    def select_dish(self, name, category, names, pending=False):
        for slot, wanted in zip((self._stove.slot, self._stove.other), self._puts):
            place = next(place for place, stack in self._stove.stacks.items() if stack[0] == wanted)
            slot[:] = [place] * min(5, self._stove.free(place))
        return Whole(True)

    # ── the task ────────────────────────────────────────────────────────
    def cook(self, *plan, keep=None):
        """Cook the dishes (name, portions, what is chosen for each slot). Returns what was said."""
        def ids(chosen):
            return None if chosen is None else IDS[chosen] if isinstance(chosen, str) else [IDS[name] for name in chosen]

        kitchen = SimpleNamespace(stove=listed.KitchenMacros(self._stove), recipe_list=self, free=Tray(self._tray, tray.FAST))
        plan = [{"recipe": name, "portions": portions, "materials": [ids(chosen) for chosen in slots]} for name, portions, *slots in plan]
        assert auto_cook.auto_cook_task(kitchen, {  # type: ignore[arg-type]
            "plan": plan, "reserve": {IDS[name]: {"keep": levels} for name, levels in (keep or {}).items()}})
        return "\n".join(self._tray.logs + self._stove.logs)

    def left(self):
        """The units of each ingredient and star level."""
        left = {}
        for name, stars, _, units in self._stove.stacks.values():
            left[name, stars] = left.get((name, stars), 0) + units
        return left


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """An account without a record, and no report of the task."""
    monkeypatch.setattr("obsyc.agent.shared.account_files._root", lambda root=None: tmp_path)
    monkeypatch.setattr("obsyc.agent.telemetry.record_task_metrics", lambda **said: None)


def scanned(bag):
    """The record has seen all of the bag."""
    items = {}
    for (name, stars), units in bag.left().items():
        items.setdefault(IDS[name], [0, 0, 0] if stars else [0])[max(0, stars - 1)] = units
    put_stock("default", items)


def on_record(bag):
    """What the record is sure of, for what is in the bag."""
    inventory = record.read_inventory("default")
    return {(name, stars): level.count if level.sure else None for name, stars in bag.left()
            for level in [inventory.levels(IDS[name])[max(0, stars - 1)]]}


# ── one bag ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("known", [False, True], ids=["nothing on record", "scanned"])
def test_what_has_to_stay_stays_whichever_way_a_dish_is_made(known):
    """Free cooking ends when what may be used is gone, the listed dish after it has nothing to take, and the run goes on."""
    bag = Bag((CARP, 1, 12), (TILAPIA, 2, 30), (SHIITAKE, 0, 40))
    if known:
        scanned(bag)
    said = bag.cook((SOUP, 2, CARP, TILAPIA), (GRILL, 0, CARP, TILAPIA), (STEW, 2, SHIITAKE, CARP), (MUSHROOMS, 3, SHIITAKE, SHIITAKE), keep={CARP: {"1": 5}})
    assert bag.left() == {(CARP, 1): 5, (TILAPIA, 2): 23, (SHIITAKE, 0): 34}
    assert said.split("自动做菜结束：")[1].split("\n")[1:] == [
        "时鱼汤：2 份（1 轮），已做够份数",
        "家常什锦烧烤：5 份（自由烹饪），食材用完：第 1 格（素菜/荤菜）在品质和星级范围内没有可用的食材（已扣掉保留数量）",
        "菌菇鲜鱼羹：0 份（0 轮），「草鱼」1★ 共 5 个、留 5 个、可用 0 个，没有可以用的了",
        "菌菇汤：3 份（1 轮），已做够份数"]


def test_a_slot_that_the_game_filled_keeps_to_it_as_well():
    bag = Bag((CARP, 1, 12), (TILAPIA, 2, 30), puts=(CARP, TILAPIA))
    said = bag.cook((SOUP, 0, None, TILAPIA), keep={CARP: {"1": 5}})
    assert bag.left() == {(CARP, 1): 5, (TILAPIA, 2): 23}
    assert "「时鱼汤」第 1 格游戏放的是「草鱼」，它设了保留数量，接管这一格按保留放料。" in said


@pytest.mark.parametrize("known", [False, True], ids=["nothing on record", "scanned"])
def test_the_record_has_what_is_left_after_dishes_of_both_kinds(known):
    """Free cooking plans from the record when that is complete, so what the stove used has to be off it, and the other way round."""
    bag = Bag((CARP, 1, 4), (CARP, 2, 9), (TILAPIA, 2, 30), (SHIITAKE, 0, 40))
    if known:
        scanned(bag)
    said = bag.cook((SOUP, 3, CARP, TILAPIA), (GRILL, 4, CARP, TILAPIA), (STEW, 5, SHIITAKE, CARP))
    assert bag.left() == {(CARP, 1): 0, (CARP, 2): 1, (TILAPIA, 2): 23, (SHIITAKE, 0): 35}
    assert ("（按库存记录）" in said) == known
    assert on_record(bag) == bag.left()


# ── a reason that only the plans know ───────────────────────────────────

@pytest.mark.parametrize("dish, puts", [
    ((SOUP, 0, CARP, TILAPIA), TILAPIA), ((SOUP, 0, CARP, CARP), TILAPIA), ((SOUP, 0, [CARP, BLACK_CARP], TILAPIA), TILAPIA),
    ((SOUP, 0, None, TILAPIA), CARP), ((GRILL, 0, CARP, TILAPIA), TILAPIA),
], ids=["a slot it is chosen for", "two slots", "a slot that goes on with another one", "a slot that the game filled", "the tray"])
def test_a_new_reason_holds_everywhere_without_a_word_to_anybody_below(monkeypatch, dish, puts):
    """Two 草鱼 are for a guest. Nobody but ``Limits`` is told: the slots, the stove, free cooking and the ledger ask it, and look
    into no reason (``cooking.stock.allowance``). Whoever looks into one again eats these two here."""
    from obsyc.agent.cooking.plans.l4.limits import Limit, Limits

    @dataclass(frozen=True)
    class ForAGuest(Limit):
        open, keeps = False, True

        def __str__(self):
            return "留 2 个给客人"

        def of(self, stacks):
            stock = super().of(stacks)
            [pool] = stock.pools
            pool = replace(pool, total=pool.in_range, keep=2, usable=max(0, pool.usable - 2))
            return replace(stock, pools=(pool,), usable=pool.usable)

        def held(self, stock):
            return "有 2 个是客人的"

    class WithAGuest(Limits):
        def of(self, name, stars=None):
            limit = super().of(name, stars)
            return limit if name != CARP else ForAGuest(*(getattr(limit, field.name) for field in fields(limit)))

        @property
        def kept(self):
            return (CARP,)

    asked_for = auto_cook.read_settings
    monkeypatch.setattr(auto_cook, "read_settings", lambda *asked: replace(asked_for(*asked), limits=WithAGuest()))
    bag = Bag((CARP, 1, 8), (BLACK_CARP, 1, 3), (TILAPIA, 2, 40), puts=(puts, TILAPIA))
    said = bag.cook(dish)
    assert bag.left()[CARP, 1] == 2
    assert ("（留 2 个给客人）" in said) == (dish[0] == SOUP and dish[2] is not None)  # the player reads why
