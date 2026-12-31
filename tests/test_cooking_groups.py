"""Ingredient groups in a cooking plan (``cooking.plans.l4.groups``) and the file they are read from."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from obsyc.agent.cooking.groups import IngredientGroup, IngredientGroupError, groups_path, read_ingredient_groups
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
from obsyc.agent.cooking.plans.l4.groups import Groups, needs_stored
from obsyc.agent.cooking.plans.l4.limits import Limits, Reserve
from obsyc.agent.cooking.plans.l4.options import Settings
from obsyc.agent.cooking.plans.l4.plan import parse_plan
from obsyc.agent.cooking.plans.l4.plan_run import PlanRun
from obsyc.agent.cooking.free.l4.free_dish import FreeDishes
from tests import test_cooking_auto_cook as kitchen_tests
from tests.cooking_task_parts import logged, plan_run

# Those of the workbench (``PRESET_TAGS`` in ``ingredientGroups.ts``)
PRESETS = ("any_fish", "freshwater_fish", "sea_fish", "any_seafood", "crab", "shrimp", "shellfish",
           "any_veg", "any_fruit", "any_grain", "flower")
SALMON, BLUE = "鲑鱼", "蓝带荷包鱼"
RECIPES = Recipes.load()
IDS = {name: material for material, name in RECIPES.materials.items()}


def groups(**stored):
    return Groups(RECIPES.materials, RECIPES.tags, {
        key: IngredientGroup("组", {IDS[name]: stars for name, stars in items.items()}) for key, items in stored.items()})


def parse(materials, stored=None, keep=None, recipe="时鱼汤"):
    reading = parse_plan([{"recipe": recipe, "portions": 5, "materials": materials}], RECIPES, 0, Limits(keep or {}),
                         groups=stored or groups())
    return reading.entries[0], reading.notes


def reserve(entry, name, **keep):
    """What the first slot chosen has to leave of ``name``, and its star range, when the dish is cooked."""
    return Limits(keep).of(name, entry.choices[0].cap(name)).reserve


class ExpandTest(unittest.TestCase):
    def test_a_built_in_group_is_every_accepted_ingredient_of_its_kind(self):
        entry, notes = parse(["group:freshwater_fish", None])
        accepts = RECIPES.slots["时鱼汤"][0]
        self.assertEqual(set(entry.choices[0].names),
                         {name for name in accepts if "freshwater_fish" in RECIPES.tags[name]})
        self.assertEqual((entry.choices[0].caps, notes), ((), []))
        for preset in PRESETS:
            self.assertTrue(groups().members(f"group:{preset}"), preset)

    def test_a_group_and_single_ingredients_go_together(self):
        stored = groups(**{"u-a": {SALMON: 1, "小麦": None}})  # wheat does not fit the slot
        entry, notes = parse([["group:u-a", IDS[BLUE]], None], stored)
        self.assertEqual((entry.choices[0].names, entry.choices[0].caps, notes), ((SALMON, BLUE), ((SALMON, 1),), []))
        self.assertEqual(reserve(entry, SALMON), Reserve(stars=(1,)))

    def test_one_group_serves_several_dishes_and_slots(self):
        stored = groups(**{"u-a": {SALMON: 2, BLUE: None}})
        plan = [{"recipe": name, "portions": 1, "materials": ["group:u-a", "group:u-a"]} for name in ("时鱼汤", "汤汁番茄鱼")]
        for entry in parse_plan(plan, RECIPES, 0, groups=stored).entries:
            fitting = [index for index, slot in enumerate(RECIPES.slots[entry.recipe]) if SALMON in slot][:2]
            self.assertEqual([choice.index for choice in entry.choices], fitting)
            self.assertTrue(all(choice.names == (SALMON, BLUE) for choice in entry.choices))

    def test_an_ingredient_named_twice_goes_by_the_looser_limit(self):
        stored = groups(**{"u-a": {SALMON: 1}, "u-b": {SALMON: 2}})
        self.assertEqual(parse([["group:u-a", "group:u-b"], None], stored)[0].choices[0].caps, ((SALMON, 2),))
        self.assertEqual(parse([["group:u-a", IDS[SALMON]], None], stored)[0].choices[0].caps, ())
        self.assertEqual(parse([[IDS[SALMON], "group:u-a"], None], stored)[0].choices[0].caps, ())

    def test_the_star_limit_holds_together_with_the_reserve(self):
        stored = groups(**{"u-a": {SALMON: 2, BLUE: None}})
        keep = {SALMON: Reserve((0, 4, 0, 0), (1, 3))}
        entry, _ = parse(["group:u-a", None], stored, keep)
        self.assertEqual(reserve(entry, SALMON, **keep), Reserve((0, 4, 0, 0), (1,)))
        entry, notes = parse(["group:u-a", None], stored, {SALMON: Reserve(stars=(3,))})
        self.assertEqual(entry.choices[0].names, (BLUE,))
        self.assertIn("和保留数量里设的星级范围没有重合", notes[0])
        entry, notes = parse(["group:u-a", None], stored, {SALMON: Reserve(total=5)})
        self.assertEqual(entry.choices[0].names, (BLUE,))
        self.assertIn("旧格式", notes[0])

    def test_a_deleted_group_leaves_the_rest_or_the_game(self):
        entry, notes = parse([["group:u-gone", IDS[SALMON]], None])
        self.assertEqual((entry.choices[0].names, entry.unknown), ((SALMON,), ()))
        self.assertEqual(notes, ["「时鱼汤」第 1 格选的食材组已经删除，不用它"])
        # Said once: ``unknown`` is what this build cannot name, which these are not.
        entry, notes = parse(["group:u-gone", None])
        self.assertEqual((entry.choices, entry.unknown, entry.blocked), ((), (), ()))
        self.assertEqual(notes, ["「时鱼汤」第 1 格选的食材组已经删除，这一格按没选食材处理"])
        entry, notes = parse(["group:flower", None])
        self.assertEqual((entry.choices, entry.unknown, entry.blocked), ((), (), ()))
        self.assertEqual(notes, ["「时鱼汤」第 1 格选的食材组里没有能放进这一格的食材，这一格按没选食材处理"])
        entry, _ = parse(["not an id", None])
        self.assertEqual((entry.choices, entry.unknown, entry.blocked), ((), (0,), ()))

    def test_a_slot_whose_every_choice_is_ruled_out_is_told_apart_from_an_unknown_one(self):
        only = groups(**{"u-a": {SALMON: 1}})
        for keep in ({SALMON: Reserve(stars=(3,))}, {SALMON: Reserve(total=5)}):
            entry, notes = parse(["group:u-a", None], only, keep)
            with self.subTest(keep=keep):
                self.assertEqual((entry.choices, entry.unknown, entry.blocked), ((), (), (0,)))
                self.assertTrue(notes[0].startswith("「时鱼汤」第 1 格不用「鲑鱼」"), notes)
                entry, _ = parse([["group:u-a", IDS[BLUE]], None], only, keep)  # another one will do
                self.assertEqual(([choice.names for choice in entry.choices], entry.blocked), ([(BLUE,)], ()))
        # Chosen by itself, it goes by its reserve alone.
        keep = {SALMON: Reserve(stars=(3,))}
        entry, _ = parse([IDS[SALMON], None], only, keep)
        self.assertEqual((reserve(entry, SALMON, **keep), entry.blocked), (Reserve(stars=(3,)), ()))

    def test_free_cooking_holds_the_ingredient_to_the_limit(self):
        data = FreeDishes.load()
        name = next(name for name, recipe in data.recipes.items() if recipe.category == "free"
                    and SALMON in (recipe.slots[0].names or ()))
        entry, _ = parse(["group:u-a"], groups(**{"u-a": {SALMON: 1, BLUE: None}}), recipe=name)
        dish, why = data.dish(name, lambda text: 0, Limits(max_rank=3), entry.choices)
        self.assertEqual(why, "")
        assert dish is not None
        self.assertEqual(dish.slots[0].candidates, (SALMON, BLUE))
        self.assertFalse(dish.allowed[SALMON].takes(StackKey(0, 2, SALMON)))
        self.assertTrue(dish.allowed[BLUE].open)


class BlockedDishTest(unittest.TestCase):
    """Review of #1446: left to the game, a slot whose every choice is ruled out took the 3★ 鲑鱼 the
    plan was to leave alone."""

    def run_plan(self, materials, **entry):
        limits = Limits({SALMON: Reserve(stars=(3,))})
        plan = [{"recipe": "时鱼汤", "portions": 5, "materials": materials, **entry},
                {"recipe": "汤汁番茄鱼", "portions": 1, "materials": []}]
        entries = parse_plan(plan, RECIPES, 0, limits, groups(**{"u-a": {SALMON: 1}})).entries
        recipe_list, stove = kitchen_tests.FakeRecipeList(), kitchen_tests.FakeStove({})
        stove.shown_slots = lambda names=None: []
        select = recipe_list.select_dish

        def follow(name, *of, **how):
            stove.current = name
            return select(name, *of, **how)

        recipe_list.select_dish = follow
        unlocker = SimpleNamespace(run=lambda *args, **kwargs: self.fail("explored a dish that is not to be cooked"))
        with patch("obsyc.agent.cooking.stove.l4.cooker.guard_slots",
                   side_effect=lambda stove, recipe, choices, portions, *args: (choices, portions)):
            result = plan_run(recipe_list, stove, RECIPES, Settings(limits=limits),
                              unlocker=unlocker).run(entries)
        return result, recipe_list, stove

    def test_it_is_skipped_before_anything_is_touched_and_the_next_dish_is_cooked(self):
        for explore in (False, True):
            result, recipe_list, stove = self.run_plan(["group:u-a", None], unlock=explore)
            with self.subTest(explore=explore):
                self.assertEqual((recipe_list.selected, stove.cooked), (["汤汁番茄鱼"], [("汤汁番茄鱼", 1)]))
                self.assertIn("时鱼汤：第 1 格选的食材都被星级上限和保留数量排除了，没有能用的，跳过", logged(result))

    def test_another_choice_that_is_allowed_still_cooks(self):
        _, _, stove = self.run_plan([["group:u-a", IDS[BLUE]], None])
        self.assertEqual(stove.cooked, [("时鱼汤", 5), ("汤汁番茄鱼", 1)])


class StoredGroupsTest(unittest.TestCase):
    def write(self, folder, value):
        path = groups_path(Path(folder))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")

    def test_what_the_client_saved_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(read_ingredient_groups(Path(folder)), {})
            self.write(folder, {"schema_version": 1, "groups": [
                {"id": "u-a", "name": "下饭鱼", "items": [{"id": "41002", "max_stars": 1}, {"id": "41006"}]}]})
            self.assertEqual(read_ingredient_groups(Path(folder)),
                             {"u-a": IngredientGroup("下饭鱼", {"41002": 1, "41006": None})})
            for bad in ("{", {"schema_version": 2, "groups": []}, {"schema_version": 1},
                        {"schema_version": 1, "groups": [{"id": "u-a", "name": "鱼"}]},
                        {"schema_version": 1, "groups": [{"id": "u-a", "name": "鱼", "items": [{"id": "1", "max_stars": 9}]}]}):
                self.write(folder, bad)
                with self.subTest(bad=bad), self.assertRaises(IngredientGroupError):
                    read_ingredient_groups(Path(folder))

    def test_what_the_host_stores_is_read_as_it_was_saved(self):
        """The host writes the same file for this change (``obsyc-web/src/cases.rs``)."""
        cases = Path(__file__).with_name("fixtures") / "records" / "ingredient_groups.json"
        for case in json.loads(cases.read_text(encoding="utf-8")):
            (_, change), *_ = case["asked"]
            path, content = case["stored"]
            with tempfile.TemporaryDirectory() as folder:
                self.write(folder, content)
                self.assertEqual(groups_path(Path(folder)), Path(folder) / path)
                self.assertEqual(read_ingredient_groups(Path(folder)), {
                    key: IngredientGroup(group["name"], {item["id"]: item.get("max_stars") for item in group["items"]})
                    for key, group in change["changes"].items()})

    def test_the_file_is_only_needed_for_the_users_own_groups(self):
        self.assertFalse(needs_stored([{"recipe": "时鱼汤", "materials": ["group:any_fish", None]}]))
        self.assertTrue(needs_stored([{"recipe": "时鱼汤", "materials": [None, ["41002", "group:u-a"]]}]))
        self.assertFalse(needs_stored("时鱼汤*5"))

    def test_groups_that_do_not_read_cook_nothing(self):
        logs: list[str] = []
        stove = SimpleNamespace(task=SimpleNamespace(log=logs.append))

        def broken():
            raise IngredientGroupError("食材组文件无法读取。")

        plan = [{"recipe": "时鱼汤", "portions": 1, "materials": ["group:u-a", None]}]
        with patch.object(PlanRun, "run") as run:
            self.assertFalse(auto_cook_task(kitchen_tests.parts(None, stove), {"plan": plan}, broken))
        run.assert_not_called()
        self.assertIn("食材组文件无法读取。没有做菜。", logs[-1])


if __name__ == "__main__":
    unittest.main()
