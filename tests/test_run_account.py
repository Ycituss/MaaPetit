"""One run is about one account. The UID in the corner of the game may read late, change, or never come: no answer from the
record of one account may go with what is done in the game of another."""

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest

from obsyc.agent.cooking import record
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.free.l3.free_cook import FreeCookResult
from obsyc.agent.cooking.ingredients.l3.ingredient_list import IngredientListMacros
from obsyc.agent.cooking.names import MaterialIndex
from obsyc.agent.cooking.plans.l4.auto_cook import auto_cook_task
from obsyc.agent.cooking.recipes.l3.recipe_list import RECIPE_TABS, TabReading
from obsyc.agent.cooking.ingredients.l4.inventory_scan import InventoryReport, scan_inventory
from obsyc.agent.cooking.recipes.l4.recipe_scan import RecipeReport, scan_recipes
from obsyc.agent.cooking.stock.units import Used
from obsyc.agent.cooking.stove.l3.cook import CookRun
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4 import task_report
from obsyc.agent.layers.l4.task_report import run_task
from obsyc.agent.shared import account_files
from obsyc.agent.shared.backpack_record import backpack_path
from obsyc.agent.shared.current_account import AccountUnknown, GameAccount, RunAccount, Unread
from obsyc.agent.shared.l4.reading import AccountReport, KeptReport
from obsyc.agent.task_control import TaskStopped
from tests.backpack_file import put_stock
from tests.cooking_stock_parts import survey
from tests.test_cooking_inventory_scan import FakeList, distinct_rows
from tests.test_cooking_task import FISH_SOUP, GRASS_CARP, HOTPOT, MUSHROOM_SOUP, SALMON, dish, kitchen, report  # noqa: F401

FIRST, OTHER = "CN:100000001", "CN:200000002"
UNREAD = get_args(Unread.__value__)
WRONG = "CN:100000007"  # the first one with a digit read wrong


def reads(*uids):
    """What each look at the corner of the game says; the last one stays."""
    left = list(uids)
    return lambda: left.pop(0) if len(left) > 1 else left[0]


@pytest.fixture
def two_accounts(tmp_path, monkeypatch):
    """The client treats the first one as current. It has learned the fish soup and has fish, the other one nothing."""
    monkeypatch.setattr("obsyc.agent.shared.account_files._root", lambda root=None: tmp_path)
    for key in (FIRST, OTHER):
        put_stock(key, {GRASS_CARP: [9, 0, 0], SALMON: [9, 0, 0]})
    record.mark_unlocked(FIRST, [FISH_SOUP], explored=True)
    (tmp_path / "config" / "account_state.json").write_text(json.dumps({"current_uid": FIRST}), encoding="utf-8")
    return tmp_path


# ── whose game it is ────────────────────────────────────────────────────
def test_a_run_begins_with_the_account_that_the_game_shows(two_accounts):
    for unread in UNREAD:
        assert RunAccount(reads(FIRST), unread=unread).now == GameAccount(FIRST, shown=True)
        assert RunAccount(reads(None, OTHER, OTHER), unread=unread).now == GameAccount(OTHER, shown=True)
        assert RunAccount(reads(None), unread=unread).now == GameAccount(FIRST, shown=False)


@pytest.mark.parametrize("uids", [[None], [OTHER, None]], ids=["never", "once, and it may be a digit read wrong"])
def test_each_run_says_what_it_does_when_nobody_can_tell_whose_game_it_is(two_accounts, uids):
    if uids == [None]:  # several accounts are known here, and the client treats none as current
        (two_accounts / "config" / "account_state.json").unlink()
    with pytest.raises(AccountUnknown, match="不知道现在登录的是哪个账号"):
        RunAccount(reads(*uids), unread="refuse")
    whose = RunAccount(reads(*uids), unread="nobody")
    assert whose.now == GameAccount(None, shown=False)
    with pytest.raises(LookupError):
        whose.key  # noqa: B018
    assert RunAccount(reads(*uids), unread="opened").now == GameAccount(FIRST, shown=False)


@pytest.mark.parametrize("uids, before, now", [
    ([None], None, GameAccount(FIRST, False)),               # never
    ([FIRST], None, GameAccount(FIRST, True)),               # late, and as assumed
    ([OTHER, OTHER], GameAccount(FIRST, False), GameAccount(OTHER, True)),
    ([OTHER, None], None, GameAccount(FIRST, False)),        # one look alone may be wrong
    ([OTHER, FIRST], None, GameAccount(FIRST, False)),
    ([WRONG, WRONG], None, GameAccount(FIRST, False)),       # and two looks at a page that stands still are one
])
def test_a_uid_that_reads_late_says_whose_game_it_was_all_along(two_accounts, uids, before, now):
    whose = RunAccount(reads(*[None] * 5, *uids), unread="refuse")
    assert (whose.look_again(), whose.now) == (before, now)


def test_an_account_one_digit_off_is_another_when_it_has_records_here(two_accounts):
    record.mark_unlocked(WRONG, [FISH_SOUP], explored=True)
    whose = RunAccount(reads(FIRST, WRONG, None, WRONG, WRONG), unread="refuse")
    assert [whose.look_again() for _ in range(2)] == [None, GameAccount(FIRST, shown=True)]


def test_a_uid_that_changes_says_whose_game_it_was_before(two_accounts):
    whose = RunAccount(reads(FIRST, FIRST, None, WRONG, OTHER, OTHER), unread="refuse")
    assert [whose.look_again() for _ in range(4)] == [None, None, None, GameAccount(FIRST, shown=True)]
    assert whose.key == OTHER


@pytest.mark.parametrize("uids, known, sure", [
    ([FIRST], 2, True), ([*[None] * 5, OTHER], 2, True), ([None], 1, True), ([None], 2, False), ([OTHER, None], 2, False),
], ids=["shown", "late", "nobody else is known here", "never", "once, and it may be a digit read wrong"])
def test_something_goes_into_a_record_only_where_nobody_else_can_have_played(two_accounts, uids, known, sure):
    """The host asks the same of a scan (``Found::may_go_in``), with the same answer to how many are known (``fixtures/account_choice.json``)."""
    if known == 1:
        backpack_path(OTHER).unlink()
    run = RunAccount(reads(*uids), unread="opened")
    run.look_again()
    assert run.may_go_in is sure


# ── what a run did, and into whose record it goes ───────────────────────
UNSURE = "没有读到游戏右下角的 UID，这里有几个账号，说不准是谁的：这次"


def playing(*uids, said):
    """The account of a run, by what each look at the corner of the game says."""
    return Account(SimpleNamespace(account_key=reads(*uids), log=said.append))  # type: ignore[arg-type]


def carp(units):
    return [Used("草鱼", 0, 1, units)]


def left(*keys):
    """The 1★ 草鱼 on each record. There were 9."""
    return [record.read_inventory(key).levels(GRASS_CARP)[0].count for key in keys]


@pytest.mark.parametrize("uids, goes_to", [
    ([FIRST], FIRST), ([*[None] * 7, OTHER], OTHER), ([*[None] * 7, FIRST], FIRST), ([None], None), ([OTHER, None], None),
], ids=["from the start", "late, and another", "late, and as assumed", "never", "once, and it may be a digit read wrong"])
def test_what_a_run_does_goes_into_the_record_of_the_one_whose_game_it_is(two_accounts, uids, goes_to):
    """All of it, also what was done before the UID read, and none of it into that of somebody else, where it would stay."""
    said = []
    with playing(*uids, said=said) as account:
        account.consume(carp(3), said.append)
        assert account.stock.count("草鱼") == 6  # the run reckons with it, written or not
        account.consume(carp(2), said.append)
        assert account.stock.count("草鱼") == 4
        account.mark_learned(MUSHROOM_SOUP, "banquet", said.append, explored=True)
    assert left(FIRST, OTHER) == [4 if key == goes_to else 9 for key in (FIRST, OTHER)]
    assert [key for key in (FIRST, OTHER) if MUSHROOM_SOUP in learned(key)] == ([goes_to] if goes_to else [])
    lost = [f"{UNSURE}用掉的食材没有从库存里扣，学会的菜没有记下，可以重新扫描库存和菜谱。"]
    assert [line for line in said if UNSURE in line] == ([] if goes_to else lost)


def test_what_had_to_wait_is_written_in_one_go(two_accounts, monkeypatch):
    written, said = [], []
    monkeypatch.setattr(account_files, "emit_records_written", lambda: written.append(left(FIRST, OTHER)))
    with playing(*[None] * 7, OTHER, said=said) as account:
        account.update_stock({"草鱼": Whole(survey("草鱼", (1, 0, 8)))}, said.append)
        account.consume(carp(2), said.append)
        account.may_have_used(carp(2), said.append)  # nobody saw the end of that one, and it did not wait for another look
        assert written == []
        account.consume(carp(1), said.append)
        assert written == [[9, 3]]
    assert (len(written), said) == (1, ["已按选料盘点更新 1 种食材的库存。", "最后一轮不知道做没做成，可能用掉的「草鱼」在库存记录里先算拿不准，下次扫描库存或选料时重新数。",
                                        "库存记录已扣掉前面用掉的：草鱼 2 个。"])


def test_with_one_account_known_a_run_writes_as_it_goes(two_accounts):
    backpack_path(OTHER).unlink()
    said = []
    with playing(None, said=said) as account:
        account.consume(carp(3), said.append)
        assert left(FIRST) == [6]
    assert said == []


def test_the_player_hears_when_it_was_not_the_only_account_known_here(two_accounts):
    """As long as nobody else is known it can only be that one. What went into its record stays there."""
    backpack_path(OTHER).unlink()
    said = []
    with playing(*[None] * 6, OTHER, said=said) as account:
        after_each = [(account.consume(carp(1), said.append), left(FIRST))[1] for _ in range(4)]
    assert after_each[0] == [8] and after_each[-2] == after_each[-1]
    assert [line for line in said if "不是这里原有的那个账号" in line] == ["游戏里登录的不是这里原有的那个账号，前面没有读到 UID，做菜用掉的已经从它的库存里扣了，可以重新扫描那个账号的库存。"]


@pytest.mark.parametrize("ended_by", [None, TaskStopped("任务已停止"), RuntimeError("the window is gone")], ids=["its last dish", "a stop", "an error"])
def test_whatever_ends_a_run_the_player_hears_what_went_into_no_record(two_accounts, ended_by):
    looks, said = [], []
    task = SimpleNamespace(account_key=lambda: looks.append(1), log=said.append)
    with pytest.raises(type(ended_by)) if ended_by else contextlib.nullcontext(), Account(task) as account:  # type: ignore[arg-type]
        account.consume(carp(3), said.append)
        before = len(looks)
        if ended_by is not None:
            raise ended_by
    assert (left(FIRST, OTHER), said) == ([9, 9], [f"{UNSURE}用掉的食材没有从库存里扣，可以重新扫描库存。"])
    assert len(looks) == before + (ended_by is None)  # a stop does not wait for another look


def test_a_stop_while_it_looks_for_the_uid_goes_on_up(two_accounts):
    said, uids = [], iter([None] * 5)

    def look():
        for uid in uids:
            return uid
        raise TaskStopped("任务已停止")

    with pytest.raises(TaskStopped), Account(SimpleNamespace(account_key=look, log=said.append)) as account:  # type: ignore[arg-type]
        account.consume(carp(3), said.append)
    assert (left(FIRST, OTHER), len(said)) == ([9, 9], 1)


@pytest.fixture
def busy(monkeypatch):
    """The client holds the records as long as there is something in here."""
    held, lock = [], record._store_lock

    def store_lock(root):
        if held:
            raise record.CookingRecordError("料理记录被客户端占用。")
        return lock(root)

    monkeypatch.setattr(record, "_store_lock", store_lock)
    return held


@pytest.mark.parametrize("uids, held", [([*[None] * 8, FIRST], []), ([FIRST], [1])], ids=["nobody knows whose game it is", "the client holds the record"])
def test_what_was_used_before_a_list_was_read_does_not_come_off_what_that_showed(two_accounts, busy, uids, held):
    """The list shows what is left. What was used until then and could not be written is no longer to be taken off."""
    said = []
    busy += held
    with playing(*uids, said=said) as account:
        account.consume(carp(5), said.append)
        account.update_stock({"草鱼": Whole(survey("草鱼", (1, 0, 4)))}, said.append)
        assert account.stock.count("草鱼") == 4
        busy.clear()
        account.consume(carp(1), said.append)
    assert left(FIRST, OTHER) == [3, 9]


@pytest.mark.parametrize("free_again, first, told", [
    (True, 6, "库存记录已扣掉前面用掉的：草鱼 3 个。"), (False, 9, "库存记录一直没能写入：有用掉的食材没有从库存里扣，可以重新扫描库存。"),
], ids=["free again", "still busy"])
def test_what_one_account_is_owed_goes_to_no_other(two_accounts, busy, free_again, first, told):
    """Somebody else has logged in since, and the record of the one before was busy all the while."""
    said = []
    busy.append(1)
    with playing(FIRST, OTHER, said=said) as account:
        account.consume(carp(3), said.append)
        if free_again:
            busy.clear()
        assert account.was_another()
        busy.clear()
        account.consume(carp(1), said.append)
    assert (left(FIRST, OTHER), said[1:]) == ([first, 8], [told])


def test_what_was_read_before_a_plan_begins_again_is_that_of_the_one_who_plays(two_accounts):
    """The lists were theirs all along, whoever's record the run went by until then."""
    said = []
    with playing(*[None] * 6, OTHER, said=said) as account:
        account.saw({"草鱼": Whole(survey("草鱼", (1, 0, 5)))}, said.append)
        assert account.stock.count("草鱼") == 5
        assert account.was_another()
        assert (account.key(), account.stock.count("草鱼")) == (OTHER, 5)
    assert (left(FIRST, OTHER), said) == ([9, 5], ["已按选料盘点更新 1 种食材的库存。"])


def test_a_dish_that_waits_to_be_written_down_counts_as_collected(two_accounts):
    """Else the one that was just explored would not be cooked."""
    path = record.record_path(FIRST)
    path.write_text(json.dumps({**record.read_record(FIRST), "inventory": None, "collected_recipes": {"items": [], "updated_at": None}}), encoding="utf-8")
    said = []
    with playing(None, said=said) as account:
        assert account.collected(HOTPOT) is False
        account.mark_learned(HOTPOT, "free", said.append, explored=True)
        assert account.collected(HOTPOT) is True
    assert record.read_record(FIRST)["collected_recipes"]["items"] == []


# ── a run of 自动做菜 ───────────────────────────────────────────────────
SOUPS = [dish(FISH_SOUP), dish(MUSHROOM_SOUP)]
EXPLORE = [{**entry, "target": "unlock"} for entry in SOUPS]


def learned(key):
    return [name for name, entry in record.read_record(key)["recipes"].items() if entry["state"] == "unlocked"]


def stock(key):
    return record.read_record(key)["inventory"]["items"][GRASS_CARP]


def test_without_a_uid_a_run_goes_by_the_record_that_the_client_opens_and_writes_into_none(two_accounts, kitchen):
    kitchen.recipe_list.statuses = ["cookable", "unlearned", "cookable"]  # the first soup is learned by its record
    assert auto_cook_task(kitchen, {"plan": EXPLORE, "explore": True})
    assert len(kitchen.free.made) == 1
    assert (learned(FIRST), stock(FIRST), learned(OTHER), stock(OTHER)) == ([FISH_SOUP], [9, 0, 0], [], [9, 0, 0])
    assert kitchen.stove.logs[-1] == f"{UNSURE}用掉的食材没有从库存里扣，学会的菜没有记下，可以重新扫描库存和菜谱。"


@pytest.mark.parametrize("params", [{}, {"plan": [dish(FISH_SOUP)]}, {"plan": [dish(HOTPOT, 3)]},
                                    {"plan": [{**dish(MUSHROOM_SOUP, 0), "target": "unlock"}, dish(HOTPOT)], "explore": True}],
                         ids=["selected dish", "list", "free cooking", "explore"])
def test_a_run_that_is_stopped_says_that_nothing_was_taken_off(two_accounts, kitchen, params):
    """Whichever way the dish came to be made. The stop comes once something was used."""
    def at_the_stove(order, rules, *, stock, listener):
        listener.progress(CookRun(rounds=1, portions=2, used=carp(2)))
        raise TaskStopped("任务已停止")

    def in_free_cooking(dish, *, uncounted, stock, cook=kitchen.free.cook):
        if kitchen.free.made:
            raise TaskStopped("任务已停止")
        return cook(dish, uncounted=uncounted, stock=stock)

    if "explore" in params:
        kitchen.recipe_list.statuses = ["unlearned"]
    kitchen.stove.cook, kitchen.free.cook = at_the_stove, in_free_cooking
    with pytest.raises(TaskStopped):
        auto_cook_task(kitchen, params)
    assert (stock(FIRST), stock(OTHER)) == ([9, 0, 0], [9, 0, 0])
    assert kitchen.stove.logs[-1].startswith(f"{UNSURE}用掉的食材没有从库存里扣")


def test_a_uid_that_reads_before_anything_is_made_begins_the_plan_again(two_accounts, kitchen):
    """By the record of the first account there is nothing to do for the first dish. The other one has not learned it."""
    kitchen.stove.account_key = reads(*[None] * 5, OTHER)
    kitchen.recipe_list.statuses = ["unlearned"]
    assert auto_cook_task(kitchen, {"plan": [{**entry, "portions": 0} for entry in EXPLORE], "explore": True})
    assert (learned(FIRST), stock(FIRST), learned(OTHER), stock(OTHER)) == ([FISH_SOUP], [9, 0, 0], [FISH_SOUP, MUSHROOM_SOUP], [7, 0, 0])
    assert sum("从头来" in line for line in kitchen.stove.logs) == 1


@pytest.mark.parametrize("uids", [[*[None] * 5, OTHER], [FIRST, OTHER]], ids=["late", "changes"])
def test_a_uid_that_reads_once_something_is_made_ends_the_run_before_the_next_dish(two_accounts, kitchen, uids):
    kitchen.stove.account_key = reads(*uids)
    assert auto_cook_task(kitchen, {"plan": SOUPS}) is False
    assert len(kitchen.stove.asked) == 1  # the second dish was planned by a record that is not theirs
    told = kitchen.stove.logs[-1]
    assert f"{MUSHROOM_SOUP}：没有做，游戏里登录的账号和开始时认的不一样" in told and "未完成" in told
    assert "没有做，游戏里登录的账号和开始时认的不一样" in kitchen.stove.shown[-1]


def test_a_dish_that_was_made_without_a_word_of_it_is_not_made_again(two_accounts, kitchen):
    """Explored once, and no page said that it was learned: that took ingredients all the same."""
    kitchen.free.explore = lambda dish, **_: FreeCookResult("unclear", "没有看到探索成功")
    kitchen.recipe_list.statuses = ["unlearned"]
    kitchen.stove.account_key = reads(*[None] * 5, OTHER)
    assert auto_cook_task(kitchen, {"plan": [{**entry, "portions": 0} for entry in reversed(EXPLORE)], "explore": True}) is False
    assert "没有做，游戏里登录的账号和开始时认的不一样" in kitchen.stove.logs[-1]


def test_what_is_used_before_the_uid_reads_comes_off_the_right_record_as_well(two_accounts, kitchen):
    """Free cooking notes every portion. The UID reads after the first one of three."""
    kitchen.stove.account_key = reads(*[None] * 6, OTHER)
    assert auto_cook_task(kitchen, {"plan": [dish(HOTPOT, 3), dish(FISH_SOUP)]}) is False
    assert (stock(FIRST), stock(OTHER)) == ([9, 0, 0], [6, 0, 0])
    assert kitchen.stove.asked == []  # the soup was planned by the record of the first account


def test_a_run_that_was_told_nothing_goes_on(kitchen):
    """The first run of a new player: no record says anything yet, so nothing was decided by a wrong one."""
    kitchen.stove.account_key = reads(*[None] * 5, OTHER)
    assert auto_cook_task(kitchen, {"plan": SOUPS})
    assert len(kitchen.stove.asked) == 2


def test_the_selected_dish_goes_by_no_record(two_accounts, kitchen):
    kitchen.stove.account_key = reads(*[None] * 5, OTHER)
    assert auto_cook_task(kitchen, {"plan": ""})


# ── the scans at the stove ──────────────────────────────────────────────
@pytest.mark.parametrize("uids, known, key, times", [
    ([None], {}, FIRST, 1), ([*[None] * 5, OTHER], {}, OTHER, 1),
    ([*[None] * 5, OTHER], {FIRST: {41003}}, OTHER, 2),
    ([FIRST, OTHER], {}, OTHER, 2),
], ids=["never", "late", "late, and named by the wrong record", "changes"])
def test_an_inventory_is_that_of_the_account_whose_record_named_it(two_accounts, quiet, uids, known, key, times):
    """What one account surely does not have settles the names of icons that are not certain."""
    asked = []
    report = scan_the_list(quiet, uids, lambda key: asked.append(key) or known.get(key, ()))
    assert (report.account, asked) == (key, [FIRST, OTHER][:times])


@pytest.mark.parametrize("uids, known", [
    ([FIRST, OTHER, OTHER, FIRST, FIRST], {}),
    # It was taken for the first one until the last look, and what they surely do not have had named what was read.
    ([*[None] * 6, OTHER], {FIRST: {41003}}),
], ids=["changes and back", "reads when all is read"])
def test_an_inventory_of_nobody_knows_whom_is_not_kept(two_accounts, quiet, uids, known):
    with pytest.raises(MacroFailed, match="说不准读到的是谁的"):
        scan_the_list(quiet, uids, lambda key: known.get(key, ()))
    assert (quiet.account, quiet.items) == (None, {})


def scan_the_list(report, uids, missing):
    vision = FakeList(distinct_rows(3))
    vision.account_key = reads(*uids)
    scan_inventory(IngredientListMacros(vision), report, lambda *_: None, MaterialIndex.load(), missing=missing)
    return report


@pytest.fixture
def quiet(tmp_path, monkeypatch):
    """A report of the inventory that writes no log."""
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)
    return InventoryReport("a" * 32, tmp_path / "report.json")


def scan_the_recipes(path, uids):
    macros = SimpleNamespace(enter_recipe_list=lambda: 8, read_tab=lambda index, *_: Part(TabReading(index, *RECIPE_TABS[index], None), "没有显示收集数"),
                             task=SimpleNamespace(account_key=reads(*uids), stopped=False, log=lambda text: None))
    report = RecipeReport("a" * 32, path)
    scan_recipes(macros, report, lambda *_: None, {})
    return report


@pytest.mark.parametrize("uids, key", [([None], FIRST), ([*[None] * 5, OTHER], OTHER), ([FIRST], FIRST)])
def test_the_recipes_go_to_the_account_that_the_game_shows(two_accounts, quiet, uids, key):
    assert scan_the_recipes(two_accounts / "report.json", uids).account == key


def test_the_recipes_of_two_accounts_are_nobodys(two_accounts, quiet):
    with pytest.raises(MacroFailed, match="说不准读到的是谁的"):
        scan_the_recipes(two_accounts / "report.json", [FIRST, OTHER])


# ── what a scan found, and whose it is ──────────────────────────────────
@pytest.fixture
def scanned(two_accounts, monkeypatch):
    """A scan that finds something, with what each look at the UID says: how it ended, and its report."""
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)

    def run(kind, *uids):
        path = Path(two_accounts) / "report.json"
        task = SimpleNamespace(stopped=False, account_key=reads(*uids), log=lambda text: None)

        class Report(kind):
            def found(self):
                return {**super().found(), "results": {"fish": 3}}

        report = Report("扫描", "a" * 32, path)

        def scan():
            report.settle_account(task, unread="refuse")
            return "扫描完成。"
        done = run_task(task, report, scan)
        return done, json.loads(path.read_text(encoding="utf-8"))
    return run


@pytest.mark.parametrize("uids, done, account, certain", [
    ([None], True, FIRST, False), ([FIRST], True, FIRST, True), ([OTHER], True, OTHER, True),
    ([*[None] * 5, FIRST], True, FIRST, True), ([*[None] * 5, OTHER], True, OTHER, True),
    ([FIRST, OTHER], False, None, False), ([OTHER, OTHER, FIRST], False, None, False), ([FIRST, WRONG], True, FIRST, True),
], ids=["never", "from the start", "another from the start", "late", "late and another", "changes", "changes back", "reads wrong"])
def test_what_the_host_keeps_goes_to_the_account_that_the_game_shows_in_the_end(scanned, uids, done, account, certain):
    """Without an account the host keeps nothing (``keep_report`` in ``scan_reports.rs``)."""
    ended, report = scanned(KeptReport, *uids)
    assert (ended, report["account"], report["account_certain"]) == (done, account, certain)
    assert ("这次没有存" in report["lines"][-1]) is not done


def test_what_a_page_takes_over_is_for_the_scan_to_make_certain(scanned):
    """The album looks again after each tab (``AccountReport.look_again``)."""
    assert scanned(AccountReport, FIRST, OTHER)[0] is True


@pytest.mark.parametrize("uids, whose", [
    ([FIRST, FIRST], [(FIRST, True), (FIRST, True)]),
    ([None], [(FIRST, False), (FIRST, False)]),
    ([*[None] * 5, FIRST], [(FIRST, True), (FIRST, True)]),       # what it was taken for, and a page that says so
    ([*[None] * 5, OTHER], [(OTHER, False), (OTHER, True)]),      # two looks at one page are one
    ([FIRST, OTHER, OTHER, None], [(OTHER, False), (OTHER, False)]),
    ([WRONG, WRONG, FIRST], [(FIRST, False), (FIRST, True)]),     # the one that is known here was read wrong at first
    ([FIRST, WRONG], [(FIRST, False), (FIRST, False)]),
], ids=["shown", "never", "late", "late and another", "changes", "read wrong at first", "reads wrong"])
def test_a_second_page_confirms_whose_game_it_is(two_accounts, uids, whose):
    run = RunAccount(reads(*uids), unread="refuse")
    assert run.confirmed is False
    assert [(run.look_again(), (run.now.key, run.confirmed))[1] for _ in range(2)] == whose
