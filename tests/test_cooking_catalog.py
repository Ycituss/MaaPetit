"""只读料理目录的解析，以及它和客户端图鉴数据的一致性。

槽位候选和解锁等级在两处各存一份：
- 智能体：resource/data/cuisine_slot_items.json（按材料名）、cuisine_unlocks.json（文字）
- 客户端图鉴：client/src/data/handbook/cookingDetails.json（按材料编号）
改了一处漏了另一处时，这里的测试会失败。
"""

from __future__ import annotations

import ast
import json
import shutil
import tempfile
from pathlib import Path
import unittest

from obsyc.agent.cooking.catalog import is_material_allowed_for_appliance, load_catalog, parse_catalog, parse_unlock

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "resource/data"
HANDBOOK = ROOT / "client/src/data/handbook/cookingDetails.json"

# 已知缺口：槽位候选里出现、材料表还没有收录的材料。新增缺口时测试会失败，补进材料表后从这里删掉。
KNOWN_MISSING = {"杏鲍菇"}
HANDBOOK_UNLOCK_KINDS = {"level": "level", "freeCooking": "free_cooking", "neighborOrQuest": "neighbor_or_quest"}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


RECIPE = {
    "id": "果茶", "name": "果茶", "category": "simple", "appliance": "pot", "quality": "normal", "stamina": 30,
    "tags": ["饮品"],
    "ingredients": [
        {"accepts": ["apple"], "label": "苹果", "quality": "normal", "isCategory": False},
        {"accepts": ["grain"], "label": "谷物", "quality": "normal", "isCategory": True},
    ],
}


def _minimal(**overrides):
    data = {
        "material_prices": {"items": [
            {"id": 1, "name": "苹果", "category": "forage", "quality": 0, "sellPrices": [2], "cookingTags": ["apple"]},
            {"id": 2, "name": "竹子", "category": "material", "quality": 1, "sellPrices": [5]},
            {"id": 3, "name": "竹子", "category": "env_plant", "quality": 0, "sellPrices": [1]},
            {"id": 4, "name": "小麦", "category": "crop", "quality": 1, "sellPrices": [3], "cookingTags": ["grain"]},
        ]},
        "recipes": [RECIPE],
        "slot_items": {"果茶": [["苹果", "杏鲍菇", "苹果"], ["小麦"]]},
        "unlocks": {"果茶": "烹饪等级 3"},
    }
    data.update(overrides)
    return data


class ParseTests(unittest.TestCase):
    def test_builds_ids_and_keeps_unknown_names(self):
        catalog = parse_catalog(**_minimal())
        slots = catalog.recipes["果茶"].slots
        # 名字按数据里的顺序去重保留，认不出的名字也在；编号只收材料表里有的。
        self.assertEqual(slots[0].names, ("苹果", "杏鲍菇"))
        self.assertEqual(slots[0].candidates, (1,))
        self.assertEqual(slots[0].unknown, ("杏鲍菇",))
        self.assertEqual((slots[1].names, slots[1].candidates, slots[1].unknown), (("小麦",), (4,), ()))
        self.assertEqual(catalog.material_ids("竹子"), (2, 3))
        self.assertEqual([r.name for r in catalog.recipes_using(4)], ["果茶"])
        self.assertEqual(catalog.recipes_using(2), ())
        unlock = catalog.recipes["果茶"].unlock
        self.assertEqual(unlock and unlock.level, 3)

    def test_recipe_without_candidate_lists(self):
        catalog = parse_catalog(**_minimal(slot_items={}, unlocks={}))
        recipe = catalog.recipes["果茶"]
        self.assertEqual((recipe.slots[0].names, recipe.slots[0].candidates), (None, None))
        self.assertIsNone(recipe.unlock)

    def test_rejects_inconsistent_data(self):
        cases = {
            "slot count": _minimal(slot_items={"果茶": [["苹果"]]}),
            # 候选按名字记，重名的材料（竹子）分不出是哪一个。
            "repeated name": _minimal(slot_items={"果茶": [["苹果"], ["竹子"]]}),
            "stray": _minimal(unlocks={"果茶": "烹饪等级 3", "不存在": "烹饪等级 1"}),
            "duplicate id": _minimal(material_prices={"items": _minimal()["material_prices"]["items"] * 2}),
            "duplicate recipe": _minimal(recipes=[RECIPE, RECIPE]),
            "recipe id": _minimal(recipes=[{**RECIPE, "id": "guocha"}]),
            "unlock text": _minimal(unlocks={"果茶": "等级 3"}),
        }
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                parse_catalog(**data)

    def test_loads_without_optional_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("material_prices.json", "cuisine_recipes.json"):
                shutil.copy(DATA / name, Path(folder) / name)
            catalog = load_catalog(Path(folder))
        recipe = next(iter(catalog.recipes.values()))
        self.assertTrue(all(slot.names is None and slot.candidates is None for slot in recipe.slots))
        self.assertIsNone(recipe.unlock)

    def test_unlock_texts(self):
        self.assertEqual(parse_unlock("烹饪等级 9").level, 9)
        self.assertEqual(parse_unlock("通过自由烹饪探索").kind, "free_cooking")
        self.assertIsNone(parse_unlock("邻友或任务食谱").source)
        self.assertEqual(parse_unlock("邻友或任务食谱 · 蛮蛮").source, "蛮蛮")

    def test_juicer_takes_only_shellfish_eggs_and_milk_among_meat(self):
        materials = {"items": [
            {"id": 1, "name": "苹果", "category": "forage", "quality": 0, "sellPrices": [2], "cookingTags": ["apple", "veg_dish"]},
            {"id": 2, "name": "梭子蟹", "category": "coastal", "quality": 0, "sellPrices": [25], "cookingTags": ["any_seafood", "crab", "meat_dish"]},
            {"id": 3, "name": "虎纹对虾", "category": "coastal", "quality": 0, "sellPrices": [25], "cookingTags": ["any_seafood", "shrimp", "meat_dish"]},
            {"id": 4, "name": "海燕海星", "category": "coastal", "quality": 0, "sellPrices": [25], "cookingTags": ["any_seafood", "meat_dish"]},
            {"id": 5, "name": "肉", "category": "material", "quality": 1, "sellPrices": [2], "cookingTags": ["meat", "meat_dish"]},
            {"id": 6, "name": "蛋", "category": "material", "quality": 1, "sellPrices": [2], "cookingTags": ["egg", "meat_dish"]},
            {"id": 7, "name": "珠贝", "category": "coastal", "quality": 0, "sellPrices": [25], "cookingTags": ["any_seafood", "shellfish", "meat_dish"]},
        ]}
        slot = {"accepts": ["veg_dish", "meat_dish"], "label": "素菜/荤菜", "quality": "normal", "isCategory": True}
        drink = {**RECIPE, "id": "家常什锦饮", "name": "家常什锦饮", "appliance": "juicer", "ingredients": [slot]}
        pot = {**drink, "id": "家常什锦砂锅", "name": "家常什锦砂锅", "appliance": "pot"}
        names = [["梭子蟹", "虎纹对虾", "海燕海星", "肉", "蛋", "珠贝", "苹果"]]
        catalog = parse_catalog(materials, [drink, pot], {"家常什锦饮": names, "家常什锦砂锅": names}, {})
        self.assertEqual(catalog.recipes["家常什锦饮"].slots[0].names, ("蛋", "珠贝", "苹果"))
        self.assertEqual(catalog.recipes["家常什锦砂锅"].slots[0].names, tuple(names[0]))
        self.assertEqual([r.name for r in catalog.recipes_using(2)], ["家常什锦砂锅"])

    def test_filters_fish_from_juicer_slots_but_keeps_shellfish_and_other_tools(self):
        materials = {"items": [
            {"id": 1, "name": "苹果", "category": "forage", "quality": 0, "sellPrices": [2], "cookingTags": ["apple", "veg_dish"]},
            {"id": 2, "name": "红鲑", "category": "aquatic", "quality": 3, "sellPrices": [130, 143, 169], "cookingTags": ["any_fish", "meat_dish"]},
            {"id": 3, "name": "珠贝", "category": "coastal", "quality": 0, "sellPrices": [25, 28, 33], "cookingTags": ["shellfish", "meat_dish"]},
        ]}
        juicer_recipe = {
            **RECIPE, "id": "梦幻什锦饮", "name": "梦幻什锦饮", "appliance": "juicer",
            "ingredients": [
                {"accepts": ["veg_dish", "meat_dish"], "label": "素菜/荤菜", "quality": "gold", "isCategory": True},
                {"accepts": ["veg_dish", "meat_dish"], "label": "素菜/荤菜", "quality": "normal", "isCategory": True},
            ],
        }
        pot_recipe = {
            **juicer_recipe, "id": "梦幻什锦砂锅", "name": "梦幻什锦砂锅", "appliance": "pot",
        }
        catalog = parse_catalog(
            materials,
            [juicer_recipe, pot_recipe],
            {
                "梦幻什锦饮": [["红鲑", "珠贝", "苹果"], ["红鲑", "苹果"]],
                "梦幻什锦砂锅": [["红鲑", "珠贝", "苹果"], ["红鲑", "苹果"]],
            },
            {},
        )
        self.assertEqual(catalog.recipes["梦幻什锦饮"].slots[0].names, ("珠贝", "苹果"))
        self.assertEqual(catalog.recipes["梦幻什锦饮"].slots[0].candidates, (3, 1))
        self.assertEqual(catalog.recipes["梦幻什锦砂锅"].slots[0].names, ("红鲑", "珠贝", "苹果"))
        self.assertEqual([r.name for r in catalog.recipes_using(2)], ["梦幻什锦砂锅"])
        self.assertEqual([r.name for r in catalog.recipes_using(3)], ["梦幻什锦饮", "梦幻什锦砂锅"])

    def test_module_stays_pure(self):
        """目录是领域库：不碰画面、输入和账号记录，也不导入任何智能体模块。它用的材料表也一样。"""
        for module, uses in (("cooking/catalog", {"obsyc.agent.shared.materials"}), ("shared/materials", set())):
            tree = ast.parse((ROOT / f"src/obsyc/agent/{module}.py").read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    imported.add(node.module or "")
            self.assertTrue({name.split(".")[0] for name in imported}.isdisjoint({"cv2", "numpy", "obsyc"}))
            self.assertEqual({name for name in imported if name.startswith("obsyc.agent")}, uses)


class BundledDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(DATA)

    def test_loads_every_entry(self):
        self.assertEqual(len(self.catalog.materials), len(_read(DATA / "material_prices.json")["items"]))
        self.assertEqual(len(self.catalog.recipes), len(_read(DATA / "cuisine_recipes.json")))

    def test_only_known_candidates_are_missing(self):
        """每个候选名字都对应材料表里唯一的材料（重名在加载时就会报错），只有已知缺口除外。"""
        missing = {name for recipe in self.catalog.recipes.values() for slot in recipe.slots for name in slot.unknown}
        self.assertEqual(missing, KNOWN_MISSING)

    def test_juicer_recipes_have_no_fish_candidates(self):
        fish_ids = {m.id for m in self.catalog.materials.values() if m.category == "aquatic"}
        fish_names = {m.name for m in self.catalog.materials.values() if m.category == "aquatic"}
        for recipe in self.catalog.recipes.values():
            if recipe.appliance != "juicer":
                continue
            for slot in recipe.slots:
                self.assertTrue(fish_ids.isdisjoint(slot.candidates or ()), recipe.name)
                self.assertTrue(fish_names.isdisjoint(slot.names or ()), recipe.name)
        for fish_id in fish_ids:
            juicer_uses = [r.name for r in self.catalog.recipes_using(fish_id) if r.appliance == "juicer"]
            self.assertEqual(juicer_uses, [], f"Fish {fish_id} must not be linked to juicer recipes")

    def test_slot_definitions_align_with_slot_candidates(self):
        """每道菜每个槽位的 accepts 与 quality 必须与 cuisine_slot_items.json 同下标候选一致，防止槽位错位。"""
        all_materials = tuple(self.catalog.materials.values())
        checked_recipes = 0
        for recipe in self.catalog.recipes.values():
            if not recipe.slots or recipe.slots[0].candidates is None:
                continue
            checked_recipes += 1
            for index, slot in enumerate(recipe.slots):
                with self.subTest(recipe=recipe.name, slot=index, label=slot.label):
                    assert slot.candidates is not None
                    self.assertTrue(slot.candidates, f"{recipe.name} slot[{index}] has no known candidates")
                    mats = [self.catalog.materials[mid] for mid in slot.candidates]
                    accepts = set(slot.accepts)

                    bad_tag = [m.name for m in mats if not accepts.intersection(m.cooking_tags)]
                    self.assertEqual(
                        bad_tag,
                        [],
                        f"{recipe.name} slot[{index}] ({slot.label}, accepts={slot.accepts}) has mismatched candidates",
                    )
                    for tag in slot.accepts:
                        self.assertTrue(
                            any(tag in m.cooking_tags for m in mats),
                            f"{recipe.name} slot[{index}] ({slot.label}) tag {tag!r} has no matching candidate",
                        )

                    qualities = {m.quality for m in mats}
                    if slot.quality == "purple":
                        self.assertEqual(
                            qualities,
                            {2},
                            f"{recipe.name} slot[{index}] ({slot.label}) expects purple (quality 2) candidates",
                        )
                    elif slot.quality == "gold":
                        self.assertEqual(
                            qualities,
                            {3},
                            f"{recipe.name} slot[{index}] ({slot.label}) expects gold (quality 3) candidates",
                        )
                    else:
                        has_low_quality = any(
                            m.quality < 2
                            and is_material_allowed_for_appliance(m, recipe.appliance)
                            and accepts.intersection(m.cooking_tags)
                            for m in all_materials
                        )
                        if has_low_quality:
                            self.assertLess(
                                min(qualities),
                                2,
                                f"{recipe.name} slot[{index}] ({slot.label}) is normal but candidates are all >= purple",
                            )
        self.assertGreater(checked_recipes, 140)

        melon_tea = self.catalog.recipes["甜瓜珍色花茶"]
        self.assertEqual(
            [(s.label, s.accepts, s.quality) for s in melon_tea.slots],
            [("甜瓜", ("melon",), "normal"), ("鲜花", ("flower",), "purple"), ("甜瓜", ("melon",), "normal")],
        )
        veggie_wheat = self.catalog.recipes["珍蔬麦饮"]
        self.assertEqual(
            [(s.label, s.accepts, s.quality) for s in veggie_wheat.slots],
            [("小麦", ("wheat",), "normal"), ("蔬菜类", ("any_veg",), "purple"), ("小麦", ("wheat",), "normal")],
        )

    @unittest.skipUnless(HANDBOOK.is_file(), "client handbook data not in this checkout")
    def test_candidates_match_handbook(self):
        handbook = _read(HANDBOOK)
        names = {int(key): item["name"] for key, item in handbook["items"].items()}
        listed = {name for name, recipe in self.catalog.recipes.items() if recipe.slots and recipe.slots[0].names is not None}
        self.assertEqual(listed, set(handbook["recipes"]))
        for name, entry in handbook["recipes"].items():
            slots = self.catalog.recipes[name].slots
            self.assertEqual(len(slots), len(entry["slotItems"]), name)
            for slot, ids in zip(slots, entry["slotItems"], strict=True):
                ids = [int(i) for i in ids]
                with self.subTest(recipe=name, slot=slot.label):
                    self.assertEqual(set(slot.names or ()), {names[i] for i in ids})
                    self.assertEqual(set(slot.candidates or ()), {i for i in ids if i in self.catalog.materials})
                    self.assertEqual(set(slot.unknown), {names[i] for i in ids if i not in self.catalog.materials})

    @unittest.skipUnless(HANDBOOK.is_file(), "client handbook data not in this checkout")
    def test_unlocks_match_handbook(self):
        recipes = _read(HANDBOOK)["recipes"]
        with_unlock = {name for name, recipe in self.catalog.recipes.items() if recipe.unlock is not None}
        self.assertEqual(with_unlock, set(recipes))
        for name, entry in recipes.items():
            unlock = self.catalog.recipes[name].unlock
            with self.subTest(recipe=name):
                assert unlock is not None
                self.assertEqual(unlock.kind, HANDBOOK_UNLOCK_KINDS[entry["unlockKind"]])
                self.assertEqual(unlock.level, entry["level"])
                self.assertEqual(unlock.source, entry["unlockSource"])


if __name__ == "__main__":
    unittest.main()
