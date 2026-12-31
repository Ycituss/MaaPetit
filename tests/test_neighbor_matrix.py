from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from obsyc.agent.action import npc_visit as visit
from obsyc.agent.action import visit_matrix as matrix


def test_matrix_day_and_account(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "one")
    monkeypatch.setattr(matrix, "server_day_key", lambda: "2026-01-01")
    ledger = matrix.Ledger()
    ledger.save({"plan": {"热贝尔": ["special", "gift"], "云果": ["chat"]}, "levels": {"云果": "6"}})
    ledger.record("热贝儿", "special", "完成", "ok")
    restored = matrix.Ledger()
    assert restored.result("热贝尔", "special")["status"] in matrix.BLOCKED
    assert not restored.result("热贝尔", "gift")
    assert restored.snapshot()["people"]["云果"]["level"] == "6"
    monkeypatch.setattr(matrix, "server_day_key", lambda: "2026-01-02")
    assert not restored.valid()
    assert not matrix.Ledger().result("热贝尔", "special")
    assert matrix.Ledger().snapshot()["plan"]["云果"] == ["chat"]
    monkeypatch.setattr(matrix, "account", lambda: "two")
    assert not matrix.Ledger().snapshot()["plan"]


def test_page_overlap(monkeypatch):
    runtime = Mock(stopped=False, capture_horizontal_scale=1.0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    runtime.capture.return_value = frame
    runtime.ocr.side_effect = [[NS(text=n)] for n in ["缇卡", "云果", "媞卡", "热贝尔"]]
    monkeypatch.setattr(visit.maps, "MAP_PORTRAIT_XS", (107, 211))
    monkeypatch.setattr(visit.maps, "open_map", lambda rt: True)
    monkeypatch.setattr(visit.maps, "switch_map_category_tab", Mock(return_value=NS(clicked=True, detected_category="友邻")))
    monkeypatch.setattr(visit.maps, "slot_has_portrait", Mock(return_value=True))
    monkeypatch.setattr(visit.maps, "close_map_safe", Mock())
    swipe = Mock(side_effect=[(frame, True), (frame, False)])
    monkeypatch.setattr(visit.maps, "_swipe_portrait_bar_next_page", swipe)
    assert visit._scan_neighbors(runtime) == ["缇卡", "云果", "热贝尔"]


def test_recovery_before_next_task(monkeypatch):
    runtime = Mock(stopped=False)
    cfg = visit.chat.parse_npc_chat_params({"target_mode": "热贝尔", "max_rounds": 1})
    monkeypatch.setattr(visit.chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    monkeypatch.setattr(visit.abilities, "run_special", Mock(return_value=(False, "unavailable")))
    chat = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(visit.chat, "_run_dialogue_session", chat)
    for safe in [False, True]:
        ledger = Mock()
        monkeypatch.setattr(visit, "_recover", Mock(return_value=safe))
        job = visit.Visit(cfg, ("special", "chat"), "budget", ())
        assert visit._visit(runtime, None, None, job, ledger, job.tasks) is safe
        assert chat.call_count == int(safe)
        assert ledger.record.call_args_list[0].args[2] == "失败"


def test_inline_rows_use_display_order_and_ignore_saved_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "inline")
    ledger = matrix.Ledger()
    ledger.profile("幻雪", level="4")
    assert len(ledger.snapshot()["names"]) == 10
    assert matrix.REMOVED.isdisjoint(ledger.snapshot()["names"])
    ledger.save({"plan": {"缇卡": ["chat"]}, "levels": {}})
    # Incoming overrides may be sorted or reflect the order of user clicks.
    jobs = visit._prepare_visits(Mock(), ledger, {
        "target_mode": "inline",
        "visit_rows": {"rebeier": {"special": True, "gift": True}, "yunguo": {"chat": True}},
        "visit_levels": {"yunguo": "6", "tika": ""},
    })
    assert [(j.config.target_name, j.tasks) for j in jobs] == [
        ("云果", ("chat",)), ("热贝尔", ("special", "gift")),
    ]
    with pytest.raises(ValueError, match="勾选"):
        visit._prepare_visits(Mock(), ledger, {"target_mode": "inline"})
    saved = matrix.Ledger().snapshot()
    assert saved["plan"] == {"缇卡": ["chat"]}
    assert saved["people"]["云果"]["level"] == "6"


def test_gift_choices_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "gift")
    ledger = matrix.Ledger()
    _, saved = ledger.inline_plan({"visit_rows": {
        "rebeier": {"gift": True, "choice": "budget"},
        "yunguo": {"gift": True, "choice": "love"},
        "heyu": {"gift": True, "choice": "custom", "custom": "苹果"},
        "manman": {"gift": True, "choice": "love_专业放映机"},
    }})
    assert saved["鹤玉"]["gift_name"] == "苹果"
    assert saved["蛮蛮"] == {"gift_strategy": "favorite", "gift_name": "专业放映机"}
    for name, expected in [("云果", ["苹果", "竹子"]), ("热贝尔", ["裁荷长凳", "暖黄新草盆栽"])]:
        config = NS(target_name=name, target_candidates=())
        items = visit.gifts.gift_candidates(config, saved[name])
        assert items[:2] == expected
        searches = visit.gifts.search_plan(items, saved[name]["gift_strategy"])
        order = list(dict.fromkeys(item for _, _, group in searches for item in group))
        assert order == items


def test_daily_reservation_survives_stale_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    first, second = matrix.Ledger(), matrix.Ledger()
    assert first.reserve("热贝尔", "gift")
    assert not second.reserve("热贝儿", "gift")
    assert not second.record("热贝尔", "gift", "失败", "other action")
    assert second.result("热贝尔", "gift")["status"] == "待核实"
    assert first.record("热贝尔", "gift", "完成", "ok", submitted=True)
    assert not second.reserve("热贝儿", "gift")
    assert second.result("热贝尔", "gift")["status"] == "完成"
    assert second.reserve("热贝尔", "special")


def test_visit_snapshot_keeps_original_gifts(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    ledger = matrix.Ledger()
    row = {"gift": True, "choice": "love_苹果"}
    params = {"target_mode": "inline", "visit_rows": {"yunguo": row}}
    jobs = visit._prepare_visits(Mock(), ledger, params)
    row["choice"] = "love_竹子"
    assert jobs[0].candidates == ("苹果",)
    assert visit._prepare_visits(Mock(), ledger, params)[0].candidates == ("竹子",)
    assert set(ledger.snapshot()["specials"]) == set(visit.abilities.SPECIAL_STEPS)


def test_chat_releases_menu_without_gift_candidates(monkeypatch):
    runtime = Mock(stopped=False)
    ledger = Mock()
    cfg = visit.chat.parse_npc_chat_params(dict(target_mode="云果", max_rounds=1))
    job = visit.Visit(cfg, ("chat", "gift"), "building", ())
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(visit.chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    monkeypatch.setattr(visit.chat, "_run_dialogue_session", session)
    recover = Mock(return_value=True)
    monkeypatch.setattr(visit, "_recover", recover)
    assert visit._visit(runtime, None, None, job, ledger, job.tasks)
    assert not session.call_args.kwargs["hold_menu"]
    recover.assert_called_once()
    assert [c.args[2] for c in ledger.record.call_args_list] == ["完成", "跳过"]


def test_batch_skips_completed_tasks_and_recovers_only_between_interactions(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    runtime = Mock(stopped=False)
    ledger = matrix.Ledger()
    ledger.record("云果", "gift", "待核实", "未确认")
    jobs = visit._prepare_visits(runtime, ledger, {"target_mode": "inline", "max_rounds": 1, "visit_rows": {
        "mianduoli": {"chat": True},
        "yunguo": {"chat": True, "gift": True},
    }})
    monkeypatch.setattr(visit.chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(visit.chat, "_run_dialogue_session", session)
    recover = Mock(return_value=True)
    monkeypatch.setattr(visit, "_recover", recover)
    gift = Mock()
    monkeypatch.setattr(visit, "give_gift", gift)
    for _ in range(2):
        assert visit._run_visits(runtime, None, None, ledger, jobs, batch=True)
    assert [call.args[2].target_name for call in session.call_args_list] == ["云果", "绵朵莉"]
    assert recover.call_count == 3  # initial HUD, then one check after each chat
    gift.assert_not_called()
    assert ledger.result("云果", "gift")["status"] == "待核实"


def test_unknown_quiz_image_masks_uid_before_crop(tmp_path, monkeypatch):
    import cv2

    from obsyc.agent.action import visit_quiz

    monkeypatch.setattr(visit_quiz, "RESOURCE", tmp_path / "resource")
    frame = np.full((720, 1280, 3), 255, np.uint8)
    mask = visit_quiz.diagnostic_image

    def check_mask(*args, **kwargs):
        safe, info = mask(*args, **kwargs)
        # The phone title is outside the quiz crop, so check the full image first.
        assert not safe[148:196, 96:280].any()
        assert frame[148:196, 96:280].all()
        return safe, info

    monkeypatch.setattr(visit_quiz, "diagnostic_image", check_mask)
    visit_quiz._save_unknown(Mock(), frame)
    path, = (tmp_path / "debug/traffic_quiz").glob("*.png")
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert not image[-20:, -140:].any()
    assert image[200, 200].all()
    assert frame[-1, -1].all()


@pytest.mark.parametrize("safe, confirmed", [(False, False), (True, True), (True, False)])
def test_no_chat_entry_requires_recovery_before_independent_gift(tmp_path, monkeypatch, safe, confirmed):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    runtime = Mock(stopped=False)
    ledger = matrix.Ledger()
    jobs = visit._prepare_visits(runtime, ledger, {
        "target_mode": "云果", "max_rounds": 1, "visit_chat": True, "visit_gift": True,
    })
    # Drive the real hold_menu / exit_unavailable branch: gift and exit, no chat.
    menu = visit.chat._FrameState(True, (), False, None, (
        visit.chat.ChoiceItem("有礼物送你！", (861, 241, 172, 44)),
        visit.chat.ChoiceItem("晚点再聊。", (861, 310, 172, 44)),
    ))
    events = []
    monkeypatch.setattr(visit.chat, "_inspect_frame", Mock(return_value=menu))
    monkeypatch.setattr(visit.chat, "_try_open_nearby_dialogue",
                        lambda *a, **kw: events.append("open") or "in_dialogue")
    monkeypatch.setattr(visit, "_recover", lambda *a, **kw: events.append("recover") or safe)

    def give(*args, before_submit, **kwargs):
        assert before_submit()
        events.append("gift")
        return confirmed, "赠送成功" if confirmed else "已点击赠送，结果未确认"

    monkeypatch.setattr(visit, "give_gift", give)
    result = visit._run_visits(runtime, None, None, ledger, jobs, batch=False)
    assert result == (safe and confirmed)
    assert ledger.result("云果", "chat") == {"status": "失败", "reason": "当前对话无闲聊入口"}
    if safe:
        assert events == ["open", "recover", "open", "gift", "recover"]
        assert ledger.result("云果", "gift")["status"] == ("完成" if confirmed else "待核实")
    else:
        assert events == ["open", "recover"]
        assert not ledger.result("云果", "gift")


@pytest.mark.parametrize("strategy", ["budget", "building", "custom", "favorite", "love"])
def test_each_budget_gift_uses_only_its_filter(strategy):
    for item, label in (("旷野木栅栏", "户外"), ("裁荷长凳", "起居"), ("朱顶红盆栽", "装饰"),
                        ("凉草编织地板", "房间"), ("暖黄新草盆栽", "全部")):
        assert list(visit.gifts.search_plan([item], strategy)) == [(447, label, {item})]


def test_mixed_gifts_do_not_widen_furniture_filter():
    items = ["朱顶红盆栽", "暖黄新草盆栽", "旷野木栅栏", "苹果"]
    plan = list(visit.gifts.search_plan(items, "like"))
    assert plan[:3] == [(447, "装饰", {items[0]}), (447, "全部", {items[1]}), (447, "户外", {items[2]})]
    assert plan[3:] and all(tab != 447 and group == {"苹果"} for tab, _, group in plan[3:])
    assert all(tab != 447 for tab, _, _ in visit.gifts.search_plan(["未知材料"], "love"))


@pytest.mark.parametrize("first_filter,second_filter,limit", [("起居", "全部", 5), ("全部", "起居", 30)])
@pytest.mark.parametrize("retry", [False, True])
def test_budget_scrolls_before_next_item(monkeypatch, first_filter, second_filter, limit, retry):
    import numpy as np
    from unittest.mock import Mock
    from obsyc.agent.action import visit_inventory as inv

    items = ("裁荷长凳", "暖黄新草盆栽")
    if first_filter == "全部":
        items = items[::-1]
    runtime = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0)
    runtime.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    filters = []
    scroll = Mock(return_value=True)
    monkeypatch.setattr(inv, "_filter_furniture", lambda rt, cap, scale, label: filters.append(label) or True)
    monkeypatch.setattr(inv, "_match", lambda *args, **kwargs: True)
    monkeypatch.setattr(inv, "_recipient_matches", lambda *args: True)
    # The first wheel event may land on the overlay. Count the offset retry too.
    monkeypatch.setattr(inv, "_same_grid", lambda *args: retry and scroll.call_count == 1)
    monkeypatch.setattr(inv, "_full_grid", lambda *args: True)
    monkeypatch.setattr(inv, "_scroll", scroll)
    monkeypatch.setattr(inv, "_gift_templates", lambda *args: (True,))
    monkeypatch.setattr(inv, "_icon_cells", lambda f, s, name: [] if name == items[0] else [(990, 200)])
    monkeypatch.setattr(inv, "_read", lambda *args: items[1])
    config = NS(target_candidates=("热贝尔",))
    assert inv._select_inventory_gift(runtime, config, items, "budget", lambda: 0) == items[1]
    assert filters == [first_filter, second_filter]
    assert scroll.call_count == limit
    assert all(call.args[3] == -120 for call in scroll.call_args_list)
    strides = [call.kwargs["steps"] for call in scroll.call_args_list]
    assert strides == ([6, 2] if retry else [6, 6]) + [6] * (limit - 2)


def test_daily_stones_survive_reservation_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    ledger = matrix.Ledger()
    ledger.note_stones(0)
    for count in (1, 2, 3):
        assert ledger.reserve("热贝尔", "special")
        ledger.note_stones(count)
        ledger.note_stones(count - 1)
        assert ledger.owns_submission("热贝尔", "special")
        status = "部分完成" if count < 3 else "完成"
        assert ledger.record("热贝尔", "special", status, "开石", submitted=True)
        ledger = matrix.Ledger()
        assert ledger.result("热贝尔", "special")["stone_count"] == count
    assert not ledger.reserve("热贝尔", "special")


@pytest.mark.parametrize("name", visit.gifts.catalog()["priority"])
def test_budget_icons_on_dark_slots(name):
    import cv2
    from obsyc.agent.action import visit_inventory as inv

    # Use the built-in icon, resized and blurred on a different slot background.
    frame = np.full((720, 1280, 3), (202, 220, 230), np.uint8)
    cv2.circle(frame, (990, 238), 29, (95, 95, 95), -1)
    icon = inv._gift_icons()[name]
    icon = cv2.resize(np.where(icon == 155, 95, icon).astype(np.uint8), (48, 48))
    frame[214:262, 966:1014] = icon[:, :, None]
    cv2.putText(frame, "2", (1004, 263), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (35, 35, 35), 2)
    cells = inv._icon_cells(cv2.GaussianBlur(frame, (5, 5), 1.2), 1.0, name)
    assert any(abs(x-990) <= 4 and abs(y-238) <= 4 for x, y in cells)


@pytest.mark.parametrize("item,expected_pages,found_last", [
    ("暖黄新草盆栽", 31, True),
    ("暖黄新草盆栽", 31, False),
    ("朱顶红盆栽", 6, False),
])
def test_budget_last_item_search_limit_and_name_check(monkeypatch, tmp_path, item, expected_pages, found_last):
    import cv2
    from obsyc.agent.action import visit_inventory as inv

    runtime = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0)
    runtime.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setenv("OBSYC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(inv, "_filter_furniture", lambda *args: True)
    monkeypatch.setattr(inv, "_match", lambda *args, **kwargs: True)
    monkeypatch.setattr(inv, "_recipient_matches", lambda *args: True)
    monkeypatch.setattr(inv, "_same_grid", lambda *args: False)
    monkeypatch.setattr(inv, "_full_grid", lambda *args: False)
    wheel = Mock(return_value=True)
    monkeypatch.setattr(inv, "_scroll", wheel)
    hits = Mock(return_value=[(990, 238)])
    monkeypatch.setattr(inv, "_icon_cells", hits)
    # A similar pot must be rejected even with a visible gift button.
    labels = iter(["其他盆栽"] * (expected_pages - 1) + ["", item if found_last else "其他盆栽"])
    monkeypatch.setattr(inv, "_read", lambda *args: next(labels))
    config = NS(target_candidates=("热贝尔",))
    found = inv._select_inventory_gift(runtime, config, [item], "budget", lambda: wheel.call_count * 0.8)
    assert found == (item if found_last else None)
    assert hits.call_count == expected_pages
    assert wheel.call_count == expected_pages - 1
    assert all(call.args[3] == -120 for call in wheel.call_args_list)
    debug = tmp_path / "debug" / "neighbor_gifts" / f"{item}.png"
    assert debug.exists() == (not found_last)
    if not found_last:
        image = cv2.imdecode(np.fromfile(debug, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (602, 312 * expected_pages, 3)


@pytest.mark.parametrize("settled", ["chat", "gift"])
def test_refresh_after_walk_avoids_repeating_or_retaining_menu(tmp_path, monkeypatch, settled):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    ledger, other = matrix.Ledger(), matrix.Ledger()
    rt = Mock(stopped=False)
    job, = visit._prepare_visits(rt, ledger, dict(target_mode="云果", visit_chat=True, visit_gift=True))
    calls = []

    def nearby(*args, **kwargs):
        if not calls:
            assert other.record("云果", settled, "完成", "手动标记")
        calls.append("open")
        return "in_dialogue"

    chat = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    gift = Mock(return_value=(True, "赠送成功"))
    monkeypatch.setattr(visit.chat, "_try_open_nearby_dialogue", nearby)
    monkeypatch.setattr(visit.chat, "_run_dialogue_session", chat)
    monkeypatch.setattr(visit, "give_gift", gift)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    assert visit._visit(rt, None, None, job, ledger, job.tasks)
    assert ledger.result("云果", settled)["reason"] == "手动标记"
    if settled == "chat":
        chat.assert_not_called()
        gift.assert_called_once()
    else:
        assert not chat.call_args.kwargs["hold_menu"]
        gift.assert_not_called()


def test_late_result_cannot_overwrite_reset_or_new_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    old = matrix.Ledger()
    assert old.reserve("热贝尔", "special")
    assert old.owns_submission("热贝尔", "special")
    other = matrix.Ledger()
    other.update(lambda data: data["days"][other.day]["热贝尔"]["special"].update(status="未执行"))
    assert not old.owns_submission("热贝尔", "special")
    assert not old.record("热贝尔", "special", "完成", "旧结果", submitted=True)
    assert other.reserve("热贝尔", "special")
    assert not old.record("热贝尔", "special", "完成", "旧结果", submitted=True)
    assert other.record("热贝尔", "special", "完成", "新结果", submitted=True)


def test_map_sync_preserves_completed_results(tmp_path, monkeypatch):
    from obsyc.agent.action.visit_map_status import sync_card

    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    rt = Mock(stopped=False)
    sync_card(rt, matrix.Ledger(), ("云果", {"chat": "完成", "gift": "未执行"}))
    ledger = matrix.Ledger()
    assert ledger.result("云果", "chat")["status"] == "完成"
    assert ledger.result("云果", "gift")["status"] == "未执行"
    sync_card(rt, ledger, ("云果", {"chat": "未执行", "gift": "完成"}))
    assert ledger.result("云果", "chat")["status"] == "完成"
    assert ledger.result("云果", "gift")["status"] == "完成"


def test_map_tracking_stops_when_no_work_left(tmp_path, monkeypatch):
    from obsyc.agent.action import visit_navigation as nav

    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    rt = Mock(stopped=False)
    config = NS(target_name="云果", target_candidates=("云果",))
    ledger = matrix.Ledger()
    monkeypatch.setattr(nav, "read_card", lambda *_: ("云果", {"chat": "完成", "gift": "完成"}))
    tracker = Mock(side_effect=lambda *args, **kw: kw["before_tracking"](None))
    monkeypatch.setattr(nav.maps, "start_map_tracking", tracker)
    assert not nav.track_neighbor(rt, config, ledger, lambda _: None, ["chat", "gift"])
    assert tracker.call_count == 1
    assert nav.track_neighbor(rt, config, ledger, lambda _: None, ["chat", "special"])


@pytest.mark.parametrize("stopped", [False, True])
def test_visit_panel_released_on_return_or_stop(monkeypatch, stopped):
    rt = visit.VisitRuntime.__new__(visit.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.controller = NS(info={"hwnd": 42})
    panel = visit.VisitOverlay()
    panel.start = Mock(return_value=True)
    factory = Mock(return_value=panel)
    monkeypatch.setattr(visit, "VisitOverlay", factory)
    monkeypatch.setattr(visit.nav, "BeaconNavigator", Mock())

    def run(runtime, *args, batch):
        assert batch and runtime.overlay is panel
        if stopped:
            raise visit.TaskStopped("stop")
        return True

    monkeypatch.setattr(visit, "_run_visits", run)
    if stopped:
        with pytest.raises(visit.TaskStopped):
            visit.run_with_controls(rt, Mock(), [], batch=True)
    else:
        assert visit.run_with_controls(rt, Mock(), [], batch=True)
    factory.assert_called_once_with(42)
    panel.start.assert_called_once()
    assert panel.closed.is_set() and rt.overlay is None


def test_report_reset_releases_map_sync_but_invalidates_old_submission(tmp_path, monkeypatch):
    from obsyc.agent.action.visit_map_status import sync_card

    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    owner, report = matrix.Ledger(), matrix.Ledger()
    rt = Mock(stopped=False)
    assert owner.reserve("云果", "gift")
    card = ("云果", {"gift": "完成"})
    sync_card(rt, report, card)
    assert owner.owns_submission("云果", "gift")

    def manual_reset(data):
        # Same row as the Rust stats_query manual edit, with reservation cleared.
        row = data["days"][report.day]["云果"]["gift"]
        row.update(status="未执行", reason="手动重置为未执行")
        row.pop("reservation")

    assert report.update(manual_reset)
    assert not owner.record("云果", "gift", "完成", "old", submitted=True)
    sync_card(rt, report, card)
    assert matrix.Ledger().result("云果", "gift") == {"status": "完成", "reason": "地图友邻卡片"}


def test_retired_editor_never_starts_a_visit(monkeypatch):
    runtime = Mock()
    monkeypatch.setattr(visit, "VisitRuntime", Mock(return_value=runtime))
    monkeypatch.setattr(matrix, "Ledger", Mock())
    run = Mock()
    monkeypatch.setattr(visit, "run_with_controls", run)
    action = visit.NpcVisitAction()
    assert not action.run.__wrapped__(action, None, NS(custom_action_param='{"target_mode":"editor"}'))
    run.assert_not_called()
    assert "友邻任务设置" in runtime.log.call_args.args[0]


@pytest.mark.parametrize("mode", ["sync_daily", "scan"])
@pytest.mark.parametrize("error", [visit.TaskStopped, visit.GameWindowClosed])
def test_neighbor_scan_propagates_cancellation(monkeypatch, mode, error):
    monkeypatch.setattr(visit, "VisitRuntime", Mock())
    monkeypatch.setattr(matrix, "Ledger", Mock())
    monkeypatch.setattr(visit, "_scan_neighbors", Mock(side_effect=error("stop")))
    with pytest.raises(error, match="stop"):
        # Test the action boundary before the framework translates cancellation.
        action = visit.NpcVisitAction()
        action.run.__wrapped__(action, None, NS(custom_action_param='{"target_mode":"' + mode + '"}'))


def test_cannot_open_map_skips_other_portrait_strategies(monkeypatch):
    from obsyc.agent.action import visit_navigation as nav

    rt = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0)
    ledger = NS(roster=("云果",), data={}, valid=lambda: True)
    config = NS(target_name="云果", target_candidates=("云果",))
    opener = Mock(return_value=False)
    monkeypatch.setattr(nav.maps, "is_already_tracking_on_hud", lambda *a, **kw: False)
    monkeypatch.setattr(nav.maps, "open_map", opener)
    assert not nav.track_neighbor(rt, config, ledger, lambda _: np.zeros((68, 68, 4), np.uint8))
    opener.assert_called_once_with(rt)
    rt.sleep.assert_not_called()


@pytest.mark.parametrize("reason, attempts", [("map_unavailable", 1), ("portrait_miss", 2)])
def test_only_retry_map_search_when_map_available(monkeypatch, reason, attempts):
    from obsyc.agent.action import visit_navigation as nav

    rt = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0)
    ledger = NS(roster=("云果",), data={}, valid=lambda: True)
    config = NS(target_name="云果", target_candidates=("云果",))
    tracker = Mock(return_value=False, last_failure_reason=reason)
    monkeypatch.setattr(nav.maps, "start_map_tracking", tracker)
    assert not nav.track_neighbor(rt, config, ledger, lambda _: np.zeros((68, 68, 4), np.uint8))
    assert tracker.call_count == attempts
