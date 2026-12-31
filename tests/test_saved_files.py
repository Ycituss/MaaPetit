"""Files as the releases wrote them (``fixtures/saved``): players have such files, so whatever changes goes on reading them.

This is what the agent makes of them. The host and the pages have such a test for what they read
(``obsyc-account/tests/saved_files.rs``, ``client/tests/savedFiles.test.ts``). What gets into the folder, and when, is in
``scripts/saved_files.py``.
"""

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from obsyc.agent.cooking import record
from obsyc.agent.cooking.catalog import load_catalog, load_renamed
from obsyc.agent.cooking.collected import not_collected
from obsyc.agent.cooking.groups import read_ingredient_groups
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.plans.l4.options import Findings
from obsyc.agent.cooking.plans.l4.plan import read_plan
from obsyc.agent.cooking.plans.l4.reserve import read_settings
from obsyc.agent.cooking.recipe_facts import Recipes
import saved_files

SAVED = Path(__file__).resolve().parents[1] / saved_files.SAVED
GROUPS = "ingredient_groups"
ACCOUNTS = sorted({(path.relative_to(SAVED).parts[0], path.parent.name if path.parent.name == "CN" else "", path.stem)
                   for folder in ("cuisine", "backpack") for path in SAVED.glob(f"*/config/{folder}/**/*.json") if path.stem != GROUPS})
OPTIONS = [path for path in sorted(SAVED.glob("*/task_options.json")) if path.parent.name != saved_files.TODAY]


def by_names_of_today(text: str) -> str:
    """The game has renamed some dishes since they were saved."""
    for old, new in load_renamed().items():
        text = text.replace(f'"{old}"', f'"{new}"')
    return text


def written(path: Path) -> dict:
    return json.loads(by_names_of_today(path.read_text(encoding="utf-8"))) if path.exists() else {}


def lead_astray(renamed: dict[str, str], dishes: set[str]) -> list[str]:
    """The old names that lead to no dish, or that a dish has today: its records would go to another one."""
    return [old for old, new in renamed.items() if new not in dishes or old in dishes]


def test_an_old_name_leads_to_the_dish_that_had_it():
    assert lead_astray(dict(load_renamed()), set(load_catalog().recipes)) == []
    # Renamed twice, each name leads to the one of today. A step in between leads nowhere, and neither may a name be in use.
    assert lead_astray({"鱼汤": "时鱼汤", "鲜鱼汤": "时鱼汤"}, {"时鱼汤", "菌菇汤"}) == []
    assert lead_astray({"鱼汤": "鲜鱼汤", "鲜鱼汤": "时鱼汤", "菌菇汤": "时鱼汤"}, {"时鱼汤", "菌菇汤"}) == ["鱼汤", "菌菇汤"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSYC_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("release, region, uid", ACCOUNTS)
def test_the_agent_knows_all_that_a_release_saved_of_an_account(release, region, uid, home):
    shutil.copytree(SAVED / release / "config", home / "config")
    own, backpack = (written(home / "config" / folder / region / f"{uid}.json") for folder in ("cuisine", "backpack"))
    ingredients = backpack.get("sections", {}).get("ingredients") or own.get("inventory") or {}
    dishes, counts, unread = own.get("recipes", {}), ingredients.get("items", {}), ingredients.get("unread_levels", {})
    key = f"{region}:{uid}" if region else uid

    def read() -> dict:
        account, inventory = Account(SimpleNamespace(account_key=lambda: key)), record.read_inventory(key)
        return {
            "level": record.read_record(key).get("cooking_level"),
            "learned": {name for name in dishes if account.learned(name)},
            "proficiency": {name: account.proficiency(name) for name in dishes},
            "collected dishes": {name for name in dishes if account.collected(name)},
            "not collected": not_collected(key),
            "counts": {material: [level.count for level in inventory.levels(material)] for material in counts},
            "unread stars": {material: [star for star in stars if not inventory.levels(material)[star - 1].sure] for material, stars in unread.items()},
            "old numbers": {material for material in ingredients.get("carried", {}) if any(inventory.numbers.get(material, ()))},
        }

    listed = own.get("collected") or {"items": [], "categories": []}
    said = {
        "level": own.get("cooking_level"),
        "learned": {name for name, dish in dishes.items() if dish["state"] == "unlocked" and dish["proficiency"] != 0},
        "proficiency": {name: dish["proficiency"] for name, dish in dishes.items()},
        "collected dishes": set((own.get("collected_recipes") or {}).get("items", ())) & set(dishes),
        # In this record until the host had the marks of the handbooks
        "not collected": {number for number, material in load_catalog().materials.items()
                          if material.category in listed["categories"] and str(number) not in listed["items"]},
        "counts": counts,
        "unread stars": unread,
        "old numbers": set(ingredients.get("carried", {})),
    }
    assert read() == said
    # The next task writes it down anew, wherever it belongs by now.
    record.mark_unlocked(key, [])
    assert read() == said


@pytest.mark.parametrize("release", [path.relative_to(SAVED).parts[0] for path in SAVED.glob(f"v*/config/cuisine/{GROUPS}.json")])
def test_the_agent_knows_the_ingredient_groups_of_a_release(release, home):
    shutil.copytree(SAVED / release / "config", home / "config")
    said = {group["id"]: (group["name"], {item["id"]: item.get("max_stars") for item in group["items"]})
            for group in written(home / f"config/cuisine/{GROUPS}.json")["groups"]}
    assert {key: (group.name, group.items) for key, group in read_ingredient_groups().items()} == said


@pytest.mark.parametrize("options", OPTIONS, ids=lambda path: path.parent.name)
def test_the_agent_cooks_what_a_task_was_set_to_in_a_release(options, home):
    """自动流 keeps the list and the reserve of 自动做菜 as text."""
    shutil.copytree(options.parent / "config", home / "config")
    recipes, found = Recipes.load(), Findings()
    saved = json.loads(options.read_text(encoding="utf-8"))
    set_to = {"plan": json.dumps(saved["AutoCook_Plan"]), "reserve": json.dumps(saved["AutoCook_Reserve"])}
    settings = read_settings(set_to, recipes, found)
    entries, _ = read_plan(set_to, recipes, settings, read_ingredient_groups, found)
    # 0 meant until the ingredients run out. A dish that was only to be learned is a matter of the tab 自动探索 since v0.3.0-beta.4.
    plan, reserve = written(options)["AutoCook_Plan"], written(options)["AutoCook_Reserve"]
    dishes = [dish for dish in plan if dish["portions"] != "skip" and not (dish.get("target") == "unlock" and dish["portions"] == 0)]
    assert [(entry.recipe, entry.portions, len(entry.choices), entry.unknown) for entry in entries or ()] == [
        (dish["recipe"], max(dish["portions"], 0), sum(slot is not None for slot in dish["materials"]), ()) for dish in dishes]
    kept = {material: settings.limits.keep[recipes.materials[material]] for material in reserve if material not in recipes.kinds}
    assert {material: rule.total or {"stars": list(rule.stars or ()), "keep": {"1": rule.kept(1)}} for material, rule in kept.items()} == {
        material: rule for material, rule in reserve.items() if material in kept}


def test_a_release_adds_what_none_before_it_saved(tmp_path):
    shutil.copytree(SAVED.parent, tmp_path / "tests/fixtures", ignore=lambda folder, names: [
        name for name in names if Path(folder) == SAVED.parent and name not in ("records", "tasks", "saved")])
    folder = tmp_path / saved_files.SAVED
    before = {path: path.read_bytes() for path in folder.rglob("*.json")}
    saved_files.keep("v9.0.0", tmp_path)
    assert saved_files.keep("v9.0.1", tmp_path) == []
    # A wish that somebody bought at the market, which no release had
    case = tmp_path / "tests/fixtures/records/wishlist.json"
    case.write_text(case.read_text(encoding="utf-8").replace("glenn", "market"), encoding="utf-8")
    [added] = saved_files.keep("v9.1.0", tmp_path)
    assert added.relative_to(folder).as_posix() == "v9.1.0/config/wishlist/CN/500000001.json"
    assert written(added)["wishes"]["1836"] == {"count": 999, "way": "market"}
    assert {path: path.read_bytes() for path in before} == before, "what a release saved stays as it was"
