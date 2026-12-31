"""``ingredient_tiers.json`` against the slot lists and the handbook: how hard each ingredient is to come by."""

import json
import unittest
from pathlib import Path

from obsyc.agent.cooking.catalog import load_catalog, load_tiers

ROOT = Path(__file__).resolve().parents[1]
HANDBOOK = ROOT / "client/src/data/handbook"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class IngredientTiersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.tiers = load_tiers()
        cls.of = {name: (tier.kind, tier.id) for tiers in cls.tiers.values() for tier in tiers for name in tier.names}
        cls.names = {name for recipe in cls.catalog.recipes.values() for slot in recipe.slots for name in slot.names or ()}
        starsea = _read(HANDBOOK / "starsea.json")
        cls.home_trees = {galaxy["tree"] for galaxy in starsea["galaxies"]}
        seasonal = {region["id"]: region["seasonal"] for region in starsea["regions"]}
        cls.seasonal_islets = {islet["id"]: seasonal.get(islet["region"], False) for islet in starsea["islets"]}
        # What grows on the islets, by item id: whether each of the islets is there for a season only.
        cls.grows = {}
        for islet in starsea["islets"]:
            for item in islet["specialties"]:
                cls.grows.setdefault(item["itemId"], []).append(seasonal.get(islet["region"], False))

    def test_every_ingredient_is_in_one_tier(self):
        """One that is missing goes only where the slot takes nothing else: add it by where it comes from."""
        listed = [name for tiers in self.tiers.values() for tier in tiers for name in tier.names]
        self.assertEqual(len(listed), len(set(listed)))
        bought = {material.name for material in self.catalog.materials.values() if material.buy_price}
        self.assertEqual(bought, {"肉", "蛋", "奶"})
        self.assertEqual(set(listed), self.names - bought)
        for kind, tiers in self.tiers.items():
            self.assertEqual([tier.level for tier in tiers], list(range(1, len(tiers) + 1)), kind)
            self.assertEqual(len({tier.id for tier in tiers}), len(tiers), kind)

    def test_fish_and_seafood_go_by_where_they_live(self):
        for creature in _read(HANDBOOK / "creatures.json")["creatures"]:
            name, where = creature["names"]["zh-CN"], creature["where"]
            if name not in self.names:
                continue
            tier = ("limited" if where == "starsea-snow" else "islet" if where.startswith("starsea")
                    else "beach" if creature["kind"] == "shore" else "home")
            self.assertEqual(self.of[name], ("fish", tier), name)

    def test_crops_go_by_their_seeds(self):
        """In the shop, bred or found on an islet that stays, or from a season's islets."""
        materials = self.catalog.materials
        for crop in _read(HANDBOOK / "cropDetails.json")["crops"].values():
            fruits = crop["fruits"]
            grown = [season for item in fruits.values() for season in self.grows.get(item, ())]
            for form, item in fruits.items():
                tier = ("limited" if grown and all(grown)
                        else "crop" if crop["seedShop"] and form in ("stunted", "normal") else "bred")
                self.assertEqual(self.of[materials[item].name][1], tier, materials[item].name)

    def test_flowers_go_by_their_seeds_too(self):
        variants = _read(HANDBOOK / "flowerDetails.json")["variants"].values()
        common, season = {}, {}
        for flower in (flower for flower in variants if flower["quality"] == "common"):
            common.setdefault(flower["family"], []).append(bool(flower["seed"].get("shops")))
            season.setdefault(flower["family"], []).extend(self.seasonal_islets[islet["id"]] for islet in flower["acquisition"])
        for flower in variants:
            family = flower["family"]
            tier = ("limited" if season[family] and all(season[family]) else "bred" if flower["quality"] != "common"
                    else "shop" if all(common[family]) else "islet")
            name = self.catalog.materials[flower["itemId"]].name
            self.assertEqual(self.of[name], ("flower", tier), name)

    def test_the_trees_at_home_come_first_and_the_rest_is_by_hand(self):
        self.assertEqual(set(self.tiers["fruit"][0].names), self.home_trees)
        self.assertEqual(self.tiers["fruit"][1].names, ("苹果", "牛油果", "仙人掌果"))
        self.assertEqual([self.of[name] for name in ("竹笋", "香菇", "平菇", "金针菇", "杏鲍菇")],
                         [("vegetable", "bamboo")] + [("vegetable", "mushroom")] * 4)


if __name__ == "__main__":
    unittest.main()
