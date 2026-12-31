import hashlib
import json
from collections import Counter
from pathlib import PureWindowsPath

import pytest

import obsyc.agent.account_state as acct
from obsyc.agent.orchard import OrchardError, Point, Tree
from obsyc.agent.orchard.harvest import HarvestLog
from obsyc.agent.orchard.ledger import Ledger
from obsyc.agent.orchard.map import Atlas, publish
from tests.test_orchard_map import scene


def day_key():
    return "2026-12-15"


def test_reservation_and_picker_resolve_the_same_tree_after_a_small_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    picker = publish(tmp_path, Atlas(scene()), Point(640, 162))
    def state():
        return json.loads(picker.read_text("utf8").split("const data=", 1)[1].split(";\n", 1)[0])
    original = Tree("A", Point(622, 156), 1, 40.)
    shifted = Tree("B", Point(633, 156), 1, 40.)
    ledger = Ledger(tmp_path, "123456789", day_key)
    ledger.file.write_text(json.dumps({"day": ledger.day, "trees": {"622,156": 1}}))
    assert ledger.count(original) == 1
    assert ledger.reserve_remaining(shifted, "123456789") == 2
    book = HarvestLog()
    attempt = book.begin(shifted, shifted.stand())
    attempt.reserved, attempt.levels = 2, (20, 18)
    book.receive(Counter({"热木": 1}), attempt)
    ledger.sync(state()["version"], book)
    ledger.refresh_picker(state()["version"])
    assert state()["progress"]["trees"] == [[622, 156, "partial", 1]]
    assert Ledger(tmp_path, "123456789", day_key).count(Tree("C", Point(634, 156), 1, 40.)) == 0


def test_return_is_durable_before_next_progress_save(tmp_path, monkeypatch):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    tree = Tree("T", Point(622, 156), 1, 40.)
    book = HarvestLog()
    ledger = Ledger(tmp_path, "123456789", day_key)
    attempt = book.begin(tree, tree.stand())
    attempt.reserved, attempt.levels = ledger.reserve_remaining(tree, "123456789"), (14, 11)
    book.receive(Counter({"碎木": 1}), attempt)
    ledger.sync("map", book)
    assert Ledger(tmp_path, "123456789", day_key).returns("map", [tree], {}) == [tree]
    assert not Ledger(tmp_path, "123456789", day_key).returns("other", [tree], {})
    assert not Ledger(tmp_path, "123456789", day_key).returns("map", [], {})
    ledger.checked("map", tree)
    assert not Ledger(tmp_path, "123456789", day_key).returns("map", [tree], {})
    ledger.sync("map", book)
    assert not Ledger(tmp_path, "123456789", day_key).returns("map", [tree], {})
    assert Ledger(tmp_path, "123456789", day_key).count(tree) == 3


def test_default_config_works_on_a_system_drive_without_touching_it(monkeypatch):
    from obsyc.agent.orchard import ledger as orchard_ledger
    monkeypatch.delenv("OBSYC_ORCHARD_DIR", raising=False)
    root = PureWindowsPath("C:", "/") / "config"
    monkeypatch.setattr(orchard_ledger, "account_state_path", lambda: root / "account_state.json")
    assert orchard_ledger.orchard_dir() == root / "orchard"


def test_daily_budget_survives_restart(tmp_path,monkeypatch):
    monkeypatch.setattr(acct,"STATE_PATH",tmp_path/"account.json")
    t = Tree("R01",Point(212,128),1,40)
    other = Ledger(tmp_path, "123456789", day_key)
    assert Ledger(tmp_path, "123456789", day_key).reserve_remaining(t, "123456789") == 3
    assert other.count(t) == 3
    t2 = Tree("renumbered",Point(214,127),1,40)
    with pytest.raises(OrchardError):
        other.reserve_remaining(t2, "123456789")
    assert Ledger(tmp_path, "123456789", lambda: "next").count(t2) == 0


def test_day_change_after_planning_cannot_spend_the_next_days_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    day = "first"
    ledger = Ledger(tmp_path, "123456789", lambda: day)
    tree = Tree("A", Point(212, 128), 1, 40)
    assert not ledger.count(tree)
    day = "second"
    with pytest.raises(OrchardError, match="游戏日"):
        ledger.reserve_remaining(tree, "123456789")
    assert not ledger.file.exists()


@pytest.mark.parametrize("old_key", ["default", "123456789"])
def test_old_daily_file_does_not_grant_another_swing_or_transfer_anonymous_receipts(tmp_path, monkeypatch, old_key):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")

    old = tmp_path / f"daily-{hashlib.sha256(old_key.encode()).hexdigest()[:16]}.json"
    raw = json.dumps({"day": day_key(), "trees": {"212,128": 3},
                      "results": {"212,128": ["map", "verified", 3]}})
    old.write_text(raw)
    tree = Tree("T", Point(214, 128), 1, 40)
    ledger = Ledger(tmp_path, "123456789", day_key)
    attempted, credited = ledger.selection_status("map", [tree])
    assert attempted == {"T"}
    assert credited == ({"T"} if old_key != "default" else set())
    with pytest.raises(OrchardError):
        ledger.reserve_remaining(tree, "123456789")
    assert not Ledger(tmp_path, "987654321", day_key).selection_status("map", [tree])[1]
    assert old.read_text() == raw


def test_picker_distinguishes_reserved_partial_and_received_after_reopening(tmp_path, monkeypatch):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path/"account.json")
    ledger = Ledger(tmp_path, "123456789", day_key)
    file = publish(tmp_path, Atlas(scene()), Point(640, 162))
    def payload():
        return json.loads(file.read_text("utf8").split("const data=", 1)[1].split(";\n", 1)[0])
    version = payload()["version"]
    book = HarvestLog()
    for i, (levels, wood) in enumerate([((15, 12), 2), ((4, 2), 1), ((3, 0), 0), ((), 0)]):
        t = Tree(str(i), Point(622, 156+33*i), 1, 40.)
        ledger.reserve_remaining(t, "123456789")
        a = book.begin(t, t.stand())
        a.reserved, a.levels = 3, levels
        if wood:
            book.receive(Counter({"碎木": wood}), a)
    ledger.sync(version, book)
    ledger.refresh_picker(version)
    ledger.reserve_remaining(Tree("extra", Point(658, 155), -1, 40.), "123456789")
    Ledger(tmp_path, "123456789", day_key).refresh_picker(version)
    status = payload()["progress"]
    assert status["day"] == ledger.day
    assert set(status["legend"]) == {m[2] for m in status["trees"]}
    assert "未确认" in status["legend"]["unconfirmed"][0]
    assert [p[2] for p in status["trees"]] == ["verified", "partial", "no_receipt", "unconfirmed", "reserved"]
    assert [p[3] for p in status["trees"]] == [2, 1, 0, 0, 0]
    assert status["trees"][0][:2] == [622, 156]
    assert ledger.account not in file.read_text("utf8")
    # 另一张地图不能覆盖当前页，也不能把旧收获标作新的。
    original = file.read_bytes()
    ledger.refresh_picker("other-map")
    assert file.read_bytes() == original


@pytest.mark.parametrize("broken", [{"trees": []}, {"trees": {"120,20": -1}},
                                    {"trees": {"120,20": 3}, "returns": {"120,20": ["token"]}}])
def test_damaged_daily_file_never_grants_more_attempts(tmp_path, monkeypatch, broken):
    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    ledger = Ledger(tmp_path, "123456789", day_key)
    raw = json.dumps({"day": ledger.day, **broken})
    ledger.file.write_text(raw, encoding="utf8")
    with pytest.raises(OrchardError, match="记录"):
        ledger.reserve_remaining(Tree("T", Point(120, 20), 1, 40), "123456789")
    assert ledger.file.read_text(encoding="utf8") == raw
