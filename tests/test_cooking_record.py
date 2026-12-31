"""The cooking record and the ingredients in the backpack, between the agent and the host, which both write them.

``fixtures/records/cooking.json`` and ``backpack.json`` are played on the real host (``obsyc-web/src/cases.rs``) and by the pages
(``client/tests/recordCases.test.ts``). ``found`` in them is a file as the agent leaves it for the host, ``stored`` one as the host
leaves it for the agent. A word or a level that only one of the two knows is not shown, and it stays in the file: the last
exchange has some that neither knows. What a scan read the host puts into it (``fixtures/tasks/recipe_scan.json`` and
``inventory_scan.json``), and the next task of the queue goes by that.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from obsyc.agent import file_io
from obsyc.agent.cooking import record
from obsyc.agent.cooking.catalog import load_renamed
from obsyc.agent.cooking.collected import not_collected
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.stock.units import Used
from obsyc.agent.shared import account_files
from obsyc.agent.shared.backpack_record import backpack_path

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "CN:500000001"


def files(record_name: str, side: str) -> list[list]:
    """The files in the case of a record that one side leaves there for the other."""
    case = json.loads((FIXTURES / f"records/{record_name}.json").read_text(encoding="utf-8"))
    return [exchange[side] for exchange in case if side in exchange]


SCANNED, EXPLORED, LATER = files("cooking", "found")
SAVED, KEPT = files("cooking", "stored")
[COUNTED] = files("backpack", "found")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSYC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(record, "_now", lambda: "2026-12-25T00:00:00Z")
    return tmp_path


def save(folder: Path, file: list = SAVED) -> dict:
    """What the pages changed, as the host saved it."""
    path, content = file
    (folder / path).parent.mkdir(parents=True)
    (folder / path).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return content


def written(folder: Path, path: str) -> dict:
    return json.loads((folder / path).read_text(encoding="utf-8"))


def after_a_scan(name: str) -> list[list]:
    """What the host has stored after each run of a scan, before the next task of the queue starts."""
    runs = json.loads((FIXTURES / f"tasks/{name}.json").read_text(encoding="utf-8"))["runs"]
    return [run["host"][0]["stored"] for run in runs]


def test_the_next_task_goes_by_the_recipes_that_a_scan_has_just_read(folder):
    path, content = after_a_scan("recipe_scan")[0]
    save(folder, [path, content])
    account = Account(SimpleNamespace(account_key=lambda: KEY))
    assert {name: (account.learned(name), account.proficiency(name)) for name in content["recipes"]} == {
        "和煦花果茶": (False, 0), "时鱼汤": (True, 1), "天然沙拉": (True, 2), "菌菇汤": (True, 3), "海鲜大铺面": (True, 4), "绵绵麦奶": (True, None), "烤米布丁": (False, None)}
    record.mark_unlocked(KEY, ["烤米布丁"], explored=True)
    assert {**written(folder, path), "recipes": {}} == {**content, "recipes": {}}, "which scan it was stays in the record, with all else"


def test_the_next_task_goes_by_the_ingredients_that_a_scan_has_just_read(folder):
    whole, part = after_a_scan("inventory_scan")
    save(folder, whole)
    levels = {material: record.read_inventory(KEY).levels(material) for material in ("30220", "41001", "41002", "30161")}
    assert {material: [level.count for level in seen] for material, seen in levels.items()} == {"30220": [12], "41001": [4, 0, 0], "41002": [5, 0, 2], "30161": [0]}
    assert not any(level.sure for seen in levels.values() for level in seen), "a stack that nobody recognized may be more of any of them"
    record.consume_inventory(KEY, {"41002": {1: 2}})
    path, content = whole
    now = written(folder, path)
    assert now["sections"]["ingredients"]["items"]["41002"] == [3, 0, 2] and now["last_scan"] == content["last_scan"]
    (folder / path).write_text(json.dumps(part[1]), encoding="utf-8")
    after = record.read_inventory(KEY)
    assert [(level.count, level.sure) for level in after.levels("30220")] == [(12, True)] and not after.levels("41002")[0].sure


def test_the_case_has_all_that_a_scan_can_write():
    entries = SCANNED[1]["recipes"].values()
    assert {entry["proficiency"] for entry in entries} == {None, *record.PROFICIENCY_LEVELS}, "a dish of each, for the host to read"


def test_the_agent_goes_by_what_the_pages_saved(folder):
    recipes = save(folder)["recipes"]
    account = Account(SimpleNamespace(account_key=lambda: KEY))
    assert {name: (account.learned(name), account.proficiency(name), account.collected(name)) for name in recipes} == {
        "和煦花果茶": (False, 0, False), "时鱼汤": (True, 1, True), "菌菇汤": (True, 3, True),
        "海鲜大铺面": (True, 4, False), "绵绵麦奶": (True, 3, False), "烤米布丁": (False, None, False)}
    assert not_collected(KEY).isdisjoint({30220, 41002, 43073, 50195}) and len(not_collected(KEY)) > 400


def test_a_dish_that_was_explored_is_added_and_the_rest_stays_as_it_was_saved(folder):
    save(folder)
    record.mark_unlocked(KEY, ["烤米布丁"], explored=True)
    path, content = EXPLORED
    assert written(folder, path) == content


def test_the_host_finds_in_the_backpack_what_was_counted_at_the_stove(folder):
    record.merge_inventory_levels(KEY, {"41002": {1: 5, 3: 2}})
    path, content = COUNTED
    assert written(folder, path) == content


def test_what_the_agent_cannot_read_stays_in_the_file(folder):
    save(folder, LATER)
    account = Account(SimpleNamespace(account_key=lambda: KEY))
    assert (account.learned("菌菇汤"), account.collected("菌菇汤"), not_collected(KEY)) == (False, False, frozenset())
    assert record.mark_collected(KEY, ["烤米布丁"])
    path, content = KEPT
    assert written(folder, path) == content, "the same as after the host noted it"
    record.mark_unlocked(KEY, ["绵绵麦奶"], explored=True)
    now = written(folder, path)
    assert now["recipes"].pop("绵绵麦奶")["proficiency"] == 1
    dishes, before = now.pop("collected_recipes"), content["collected_recipes"]
    assert dishes == {"items": ["时鱼汤", "烤米布丁", "绵绵麦奶", 7], "since": {**before["since"], "绵绵麦奶": dishes["updated_at"]},
                      "updated_at": dishes["updated_at"]}
    assert now == {name: content[name] for name in content if name != "collected_recipes"}


def test_open_pages_hear_of_every_change_once_and_only_when_the_file_is_free(tmp_path, monkeypatch):
    told = []

    def written():
        with record._store_lock(tmp_path):  # whoever hears of it can read and write at once
            told.append(record.read_record("CN:5", tmp_path)["recipes"])

    monkeypatch.setattr(account_files, "emit_records_written", written)
    record.mark_unlocked("CN:5", ["地三鲜"], root=tmp_path)
    assert [list(dishes) for dishes in told] == [["地三鲜"]]
    assert record.mark_collected("CN:5", ["地三鲜"], root=tmp_path) is False  # nothing written, nothing told
    assert len(told) == 1


def test_a_record_is_saved_under_no_lock_but_its_own(tmp_path):
    with account_files.locked_files("backpack", tmp_path) as files, pytest.raises(RuntimeError, match="says nothing of who else writes cuisine"):
        files.save("cuisine", "default", {})
    with account_files.locked_files("cuisine", tmp_path) as files:
        files.save("backpack", "default", {})  # the two are changed together, so one lock guards both
    with pytest.raises(RuntimeError, match="the lock is gone"):
        files.save("backpack", "default", {})
    assert [path.name for path in (tmp_path / "config").glob("*/*.json")] == ["default.json"]


def test_a_dish_recorded_under_both_its_names_is_as_it_was_changed_last(folder):
    path, content = SAVED
    old, new = next(iter(load_renamed().items()))
    entry = {"state": "unlocked", "proficiency": 3, "source": "scan", "updated_at": "2026-12-20T00:00:00Z"}
    for earlier, later in ((new, old), (old, new)):
        dishes = {earlier: {**entry, "updated_at": "2026-12-19T00:00:00Z", "proficiency": 1}, later: entry}
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(json.dumps({**content, "recipes": dishes}), encoding="utf-8")
        assert record.read_record(KEY)["recipes"] == {new: entry}


# ── ingredients from before there was a backpack ────────────────────────
@pytest.fixture
def held_open(monkeypatch):
    """The files that somebody else holds open: nothing can take their place."""
    held, write = set(), file_io.write_json

    def write_json(path, value):
        if path in held:
            raise PermissionError(13, "somebody holds it open")
        write(path, value)

    monkeypatch.setattr(file_io, "write_json", write_json)
    return held


def cooking(uses, account, said):
    """Each round of a run, by the 1★ 草鱼 that it used: what it was told came off, and how many are left on record."""
    return [(account.consume([Used("草鱼", 0, 1, units)], said.append), record.read_inventory(KEY).levels("41002")[0].count) for units in uses]


def earlier(folder):
    """The cooking record of an earlier version, which has the ingredients in it."""
    stock = {"items": {"41002": [9, 0, 0]}, "source": "scan", "updated_at": "2026-12-01T08:00:00Z"}
    path, content = SAVED
    save(folder, [path, {**content, "inventory": stock}])
    return record.record_path(KEY), {**content, "inventory": stock}


def test_ingredients_come_off_once_although_their_earlier_place_cannot_be_cleared(folder, held_open):
    """Once the backpack has them they are saved, and are looked for nowhere else. The host goes by the same
    (``ingredients_are_saved_although_their_earlier_place_cannot_be_cleared`` in ``backpack.rs``)."""
    path, content = earlier(folder)
    held_open.add(path)
    said = []
    assert cooking([5, 1], Account(SimpleNamespace(account_key=lambda: KEY)), said) == [(["草鱼"], 4), (["草鱼"], 3)]  # type: ignore[arg-type]
    assert (said, json.loads(path.read_text(encoding="utf-8"))) == ([], content)
    with pytest.raises(record.CookingRecordError):
        record.mark_unlocked(KEY, ["菌菇汤"])  # a dish is in that file itself, so it is not saved
    held_open.clear()
    record.consume_inventory(KEY, {"41002": {1: 1}})  # the next write clears it
    assert json.loads(path.read_text(encoding="utf-8")) == {name: value for name, value in content.items() if name != "inventory"} | {"updated_at": "2026-12-25T00:00:00Z"}
    assert record.read_inventory(KEY).levels("41002")[0].count == 2


def test_what_cannot_be_saved_waits_and_comes_off_with_the_next(folder, held_open):
    path, content = earlier(folder)
    held_open.add(backpack_path(KEY))
    said = []
    with Account(SimpleNamespace(account_key=lambda: KEY, log=said.append)) as account:  # type: ignore[arg-type]
        assert cooking([5, 1], account, said) == [([], 9), ([], 9)]
        assert (len(said), json.loads(path.read_text(encoding="utf-8"))) == (1, content)
        held_open.clear()
        assert cooking([1], account, said) == [(["草鱼"], 2)]
        assert said[1:] == ["库存记录已扣掉前面用掉的：草鱼 6 个。"]
        held_open.add(backpack_path(KEY))
        cooking([1], account, said)
    assert said[-1] == "库存记录一直没能写入：有用掉的食材没有从库存里扣，可以重新扫描库存。"
