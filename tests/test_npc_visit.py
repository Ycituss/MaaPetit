"""Offline tests for the shared visit and gift actions. No account screenshots."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import npc_visit as visit
from obsyc.agent.action import visit_inventory as inventory
from obsyc.paths import app_root


def test_map_filters_exclusions_and_deduplicates_aliases(monkeypatch):
    names = ["云果", "缇卡", "媞卡", *visit.EXCLUDED, "未知"]
    runtime = Mock(stopped=False, capture_horizontal_scale=1.0)
    runtime.ocr.side_effect = [[NS(text=name)] for name in names]
    monkeypatch.setattr(visit.maps, "MAP_PORTRAIT_XS", range(len(names)))
    monkeypatch.setattr(visit.maps, "open_map", Mock(return_value=True))
    monkeypatch.setattr(
        visit.maps, "switch_map_category_tab", Mock(return_value=NS(clicked=True, detected_category="友邻"))
    )
    close = Mock()
    monkeypatch.setattr(visit.maps, "close_map_safe", close)
    monkeypatch.setattr(visit.maps, "slot_has_portrait", Mock(return_value=True))
    assert visit._scan_neighbors(runtime) == ["云果", "缇卡"]
    close.assert_called_once_with(runtime)


@pytest.mark.parametrize("mode", ["chat", "gift", "both"])
def test_visit_navigates_once(mode, monkeypatch):
    runtime = Mock(stopped=False)
    ledger = Mock()
    params = dict(target_mode="云果", max_rounds=1, visit_mode=mode)
    job, = visit._prepare_visits(runtime, ledger, params)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    probe = Mock(side_effect=["not_found", "in_dialogue", "in_dialogue"])
    nav = Mock(return_value=True)
    gift = Mock(return_value=(True, "ok"))
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", probe)
    monkeypatch.setattr(chat, "_track_and_navigate", nav)
    monkeypatch.setattr(chat, "_run_dialogue_session", session)
    monkeypatch.setattr(visit, "give_gift", gift)
    assert visit._visit(runtime, None, None, job, ledger, job.tasks)
    assert nav.call_count == 1
    assert gift.call_count == int(mode != "chat")
    assert session.call_count == int(mode != "gift")
    if mode == "both":
        assert session.call_args.kwargs["hold_menu"]


def _screen(scale, **locations):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for key, (x, y) in locations.items():
        ref = inventory._template(key, scale)
        anchor = 0 if key in ("panel", "category") else 360
        y = round(anchor + (y - anchor) * scale)
        h, w = ref.shape
        frame[y : y + h, x : x + w] = ref[:, :, None]
    return frame


@pytest.mark.parametrize("scale", [1.0, 0.9])
@pytest.mark.parametrize("failure", ["", "wrong_name", "wrong_item", "pending"])
def test_gift_requires_verified_recipient_and_item(scale, failure, monkeypatch):
    runtime = Mock(stopped=False, capture_vertical_scale=scale, capture_horizontal_scale=1.0)
    cfg = chat.parse_npc_chat_params(dict(target_mode="云果"))
    menu = chat._FrameState(True, (), False, None, (chat.ChoiceItem("想送你礼物！" if scale == 1 else "有礼物送你！", (870, 240, 150, 45)),))
    line = chat._FrameState(True, (), False, None, ())
    blank = chat._FrameState(False, (), False, None, ())
    states = iter([menu, line, line, blank])
    monkeypatch.setattr(chat, "_inspect_frame", lambda *a: next(states))
    monkeypatch.setattr(chat, "_check_dialogue_speaker", lambda *a: ("match", "云果"))
    config = dict(panel=(80, 24), category=(933, 17))
    empty = _screen(scale)
    grid = _screen(scale, **config)
    icon = _screen(scale, **config, icon=(1038, 324))
    detail = _screen(scale, **config, preview=(677, 83), title=(681, 215), give=(721, 462))
    frames = iter(
        [empty, empty]
        # Opening, tab, filter, choices, filter closed, scroll to top twice.
        + [grid] * 7
        + [icon, detail, detail, detail]
        + ([] if failure == "pending" else [empty, empty])
    )
    runtime.capture.side_effect = lambda: next(frames, detail)
    runtime.ui.is_main_hud.return_value = True

    filters = iter([[NS(text="户外", box=(902, 530, 40, 25))], []])
    details = iter([inventory.FENCE, "旷野木栅栏图纸" if failure == "wrong_item" else inventory.FENCE])

    def ocr(*, roi, frame):
        if roi[0] == 855:
            return next(filters)
        if roi[0] == 72:
            return [NS(text="赠礼：缇卡" if failure == "wrong_name" else "赠礼：云果")]
        if roi[0] == 636:
            return [NS(text=next(details, inventory.FENCE))]
        return []

    runtime.ocr.side_effect = ocr
    ticks = iter(range(200))
    reserve = Mock(return_value=True)
    ok, reason = inventory.give_gift(runtime, None, cfg, (inventory.FENCE,), lambda: next(ticks),
                                     "building", before_submit=reserve)
    assert ok == (not failure)
    status = visit._result_status("gift", ok, reason, reserve.called)
    assert status == {"": "完成", "pending": "待核实"}.get(failure, "失败")
    if ok:
        assert "赠送成功" in reason
    assert reserve.call_count == int(failure in ("", "pending"))
    assert runtime.click_box.call_count == {"wrong_name": 1, "wrong_item": 5}.get(failure, 6)
    if failure != "wrong_name":
        scrolls = runtime.scroll_in_place.call_args_list + runtime.scroll.call_args_list
        assert len(scrolls) == 1
        assert scrolls[0].kwargs["steps"] == 6 and scrolls[0].args == (990, 205)
        assert scrolls[0].kwargs["dy"] == -120
    if not failure:
        assert sum(c.args == (640, 610) for c in runtime.click.call_args_list) == 2


@pytest.mark.parametrize("reason", ["赠送成功，已返回大世界", "已完成赠送操作并退出对白，未检测到成功提示"])
def test_completed_gift_status_does_not_depend_on_success_toast(reason):
    assert visit._result_status("gift", True, reason, submitted=True) == "完成"


def test_combined_chat_leaves_menu_for_gift(monkeypatch):
    runtime = Mock(stopped=False)
    cfg = chat.parse_npc_chat_params(dict(target_mode="云果", max_rounds=1))
    menu = chat._FrameState(
        True,
        (),
        False,
        None,
        (
            chat.ChoiceItem("我们聊天吧？", (861, 181, 172, 44)),
            chat.ChoiceItem("有礼物送你！", (861, 241, 172, 44)),
            chat.ChoiceItem("晚点再聊。", (861, 310, 172, 44)),
        ),
    )
    bubble = chat._FrameState(True, (), False, None, ())
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=[menu, bubble, menu]))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None))
    ticks = iter(range(50))
    result = chat._run_dialogue_session(
        runtime,
        None,
        cfg,
        completed_rounds=0,
        consecutive_unavailable=0,
        clock=lambda: next(ticks),
        hold_menu=True,
    )
    assert result.completed_rounds == 1
    assert runtime.click_box.call_count == 1
    assert runtime.click_box.call_args.args[0] == menu.choices[0].box


def test_visit_options_are_opt_in():
    import json

    from obsyc.agent.action.visit_dialogue_data import RESIDENT_ADDRESS

    root = app_root()
    data = json.loads((root / "tasks/Routine.json").read_text("utf8"))
    tasks = {t["name"]: t for t in data["task"]}
    assert {"npc_visit", "npc_gift", "npc_chat"} & tasks.keys() == {"npc_visit", "npc_chat"}
    assert not tasks["npc_visit"]["default_check"]
    assert "NpcChat_Rounds" not in tasks["npc_visit"]["option"]
    assert data["option"]["NpcVisit_Chat"]["default_case"] == "Yes"
    choices = data["option"]["NpcVisit_Target"]["cases"]
    names = {
        c["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]["target_mode"] for c in choices
    }
    options = data["option"]
    assert len(choices) == len(names) == 10
    assert {c["name"] for c in choices} == {k.removeprefix("NpcVisit_Row_") for k in options if k.startswith("NpcVisit_Row_")}
    zh = json.loads((root / "resource/i18n/zh_cn.json").read_text("utf8"))
    for case in choices:
        call_key = "NpcVisit_Call_" + case["name"]
        assert call_key not in case["option"]
        assert all(m["option"].count(call_key) == 1 for m in options["NpcVisit_EditMatrix"]["cases"])
        assert options[call_key]["default_case"] == "unset"
        _, real_name, nickname = options[call_key]["cases"]
        assert real_name["label"] == case["label"]
        name, alias = (zh[c["label"].removeprefix("$")] for c in (real_name, nickname))
        assert RESIDENT_ADDRESS[name][0] == alias
        for entry, expected in ((real_name, name), (nickname, alias)):
            params = entry["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]
            assert params["visit_call_names"] == {case["name"]: expected}
        row = options["NpcVisit_Row_" + case["name"]]
        available = any(c["name"] == "special" for c in row["cases"])
        assert ("NpcVisit_Special" in case["option"]) == available
        assert ("NpcVisit_NoAbility" in case["option"]) != available
    assert {"NpcVisit_TableAction", "NpcVisit_RunAfterSave"}.isdisjoint(options)
    table = next(c for c in options["NpcVisit_EditMatrix"]["cases"] if c["name"] == "Yes")
    assert table["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]["target_mode"] == "inline"
    assert all("NpcVisit_Nicknames" in case["option"] for case in options["NpcVisit_EditMatrix"]["cases"])
    assert [field["name"] for field in options["NpcVisit_Nicknames"]["inputs"]] == [c["name"] for c in choices]
    assert table["option"] == ["NpcVisit_Nicknames"] + [
        prefix + c["name"] for c in choices for prefix in ("NpcVisit_Call_", "NpcVisit_Row_", "NpcVisit_Send_")
    ] + ["NpcVisit_EditLevels"]
    assert all(options["NpcVisit_Send_" + c["name"]]["default_case"] == "No" for c in choices)
    assert visit.EXCLUDED.isdisjoint(names)


def test_visit_catalog_matches_handbook_dish_tags():
    import json
    import runpy

    root = app_root()
    builder = runpy.run_path(str(root / "scripts/build_visit_gifts.py"))
    dishes = json.loads((root / "resource/data/cuisine_recipes.json").read_text("utf8"))
    tags = builder["dish_tags"](dishes)
    preferences = visit.gifts.catalog()["preferences"]
    assert "卡拉红汁炖肉" in tags["荤菜"]
    assert "卡拉红汁炖肉" in preferences["热贝尔"]["like"]
    assert "神秘的果汁" in tags["神秘菜肴"]
    assert "神秘的果汁" in preferences["云果"]["like"]


def test_gift_menus_match_for_each_neighbor():
    import json

    options = json.loads((app_root() / "tasks/Routine.json").read_text("utf8"))["option"]
    for target in options["NpcVisit_Target"]["cases"]:
        key = target["name"]
        single = options["NpcVisit_Strategy_" + key]
        table = options["NpcVisit_Pick_" + key]
        assert table["default_case"] == single["default_case"]
        assert [(c["name"], c["label"]) for c in table["cases"]] == [
            (c["name"], c["label"]) for c in single["cases"]
        ], key


@pytest.mark.parametrize("table", [False, True])
def test_manual_waits_for_neighbor_without_moving(monkeypatch, table):
    runtime = Mock(stopped=False)
    ledger = Mock(data={"people": {}}, roster={})
    ledger.inline_plan.return_value = ({"云果": ["chat"]}, {})
    params = dict(target_mode="inline" if table else "云果", visit_mode="chat", nav_mode="manual")
    job, = visit._prepare_visits(runtime, ledger, params)
    probe = Mock(side_effect=["not_found", "not_found", "in_dialogue"])
    tracking = Mock(return_value=True)
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", probe)
    monkeypatch.setattr(visit.maps, "start_map_tracking", tracking)
    monkeypatch.setattr(chat, "_run_dialogue_session", session)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    navigator = Mock()
    assert visit._visit(runtime, None, navigator, job, ledger, job.tasks)
    tracking.assert_called_once()
    assert tracking.call_args.args[1] == "云果" and probe.call_count == 3
    navigator.navigate_to.assert_not_called()
    session.assert_called_once()


def test_manual_learns_portrait_and_matches_it_on_next_visit(monkeypatch):
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[594:662, 73:141] = np.random.default_rng(1).integers(0, 255, (68, 68, 1), dtype=np.uint8)
    runtime = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    ledger = Mock(data={"people": {}}, roster={"云果": None})
    monkeypatch.setattr(visit, "handbook_image", lambda _: None)
    ledger.portrait = visit.matrix.Ledger.portrait
    ledger.profiles.side_effect = ledger.data["people"].update
    config = visit._visit_config(dict(target_mode="云果", nav_mode="manual"))

    def track(rt, name, **kwargs):
        if not ledger.data["people"]:
            kwargs["on_portrait"](frame, 107, name)
        else:
            template = kwargs["load_bgr_fn"](kwargs["npc_templates"][name])
            hit = visit.maps._default_match_template(frame, template, visit.maps.MAP_PORTRAITS_ROI, threshold=.8)
            assert hit[:2] == (107, 628)
        return True

    monkeypatch.setattr(visit.maps, "start_map_tracking", track)
    assert visit._track_neighbor(runtime, config, ledger)
    assert "云果" in ledger.data["people"]
    assert visit._track_neighbor(runtime, config, ledger)


def test_first_lookup_uses_handbook_without_slot_scan(monkeypatch):
    runtime = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    ledger = Mock(data={"people": {}}, roster={"云果": None})
    art = np.random.default_rng(5).integers(0, 255, (210, 210, 4), dtype=np.uint8)
    monkeypatch.setattr(visit, "handbook_image", lambda name: art if name == "云果" else None)
    track = Mock(return_value=True)
    monkeypatch.setattr(visit.maps, "start_map_tracking", track)
    config = visit._visit_config(dict(target_mode="云果", nav_mode="manual"))
    assert visit._track_neighbor(runtime, config, ledger)
    kwargs = track.call_args.kwargs
    assert kwargs["portrait_only"]
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[584:672, 63:151] = cv2.resize(art[:, :, :3], (88, 88), interpolation=cv2.INTER_AREA)
    hit = kwargs["match_template_fn"](frame, None, visit.maps.MAP_PORTRAITS_ROI, threshold=.8)
    assert hit[:2] == (107, 628)


@pytest.mark.parametrize("speaker", [("unknown", ""), ("match", "多杰"), ("other", "云果")])
def test_nearby_only_requires_full_speaker(monkeypatch, speaker):
    config = chat.parse_npc_chat_params(dict(target_mode="多杰朗", nav_mode="nearby_only"))
    runtime = Mock(stopped=False)
    monkeypatch.setattr(chat, "_inspect_frame", Mock(return_value=NS(in_dialogue=True)))
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=speaker))
    with pytest.raises(visit.NeedsUser):
        chat._try_open_nearby_dialogue(runtime, None, None, config.target_candidates,
                                       wait_s=0, clock=lambda: 0, visit_config=config, seeking_chat=True)
    runtime.press_key.assert_not_called()
    runtime.click_box.assert_not_called()


def test_nearby_only_pauses_then_retries_same_task(monkeypatch):
    runtime, ledger = Mock(stopped=False), Mock()
    job, = visit._prepare_visits(runtime, ledger, dict(target_mode="云果", nav_mode="nearby_only", visit_mode="chat"))
    probe = Mock(side_effect=["not_found", "in_dialogue"])
    pause = Mock(return_value="retry")
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", probe)
    monkeypatch.setattr(visit, "_pause_visit", pause)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    monkeypatch.setattr(chat, "_run_dialogue_session", session)
    assert visit._visit(runtime, None, None, job, ledger, job.tasks)
    pause.assert_called_once()
    assert "云果" in str(pause.call_args.args[4])
    session.assert_called_once()
    ledger.record.assert_called_once()
    assert ledger.record.call_args.args[:3] == ("云果", "chat", "完成")


@pytest.mark.parametrize("mode", ["inline", "matrix"])
def test_nearby_table_preserves_order_and_never_opens_map(monkeypatch, mode):
    plan = {"云果": ["chat"], "多杰朗": ["chat"]}
    ledger = Mock(data={"plan": plan})
    ledger.inline_plan.return_value = (plan, {})
    ledger.result.return_value = {}
    runtime = Mock(stopped=False)
    jobs = visit._prepare_visits(runtime, ledger, dict(target_mode=mode, nav_mode="nearby_only"))
    assert [job.config.target_name for job in jobs] == list(plan)
    assert all(job.config.nav_mode == "nearby_only" for job in jobs)
    probe = Mock(side_effect=["in_dialogue", "not_found", "in_dialogue"])
    pause = Mock(return_value="retry")
    recover = Mock(return_value=True)
    track = Mock()
    monkeypatch.setattr(visit, "_track_neighbor", track)
    monkeypatch.setattr(visit, "_recover", recover)
    monkeypatch.setattr(visit, "_pause_visit", pause)
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", probe)
    monkeypatch.setattr(chat, "_run_dialogue_session", Mock(return_value=NS(completed_rounds=1, exit_reason="")))
    visit._run_visits(runtime, None, None, ledger, jobs, batch=True)
    assert [c.kwargs["visit_config"].target_name for c in probe.call_args_list] == ["云果", "多杰朗", "多杰朗"]
    pause.assert_called_once()
    track.assert_not_called()
    assert recover.call_count == 2


@pytest.mark.parametrize("digit", ["0", "1", "2", "3"])
def test_stone_counter_excludes_hammer_and_uid(digit):
    from obsyc.agent.action import visit_stones as stones

    runtime = Mock(capture_vertical_scale=1., capture_horizontal_scale=1.)
    merged = NS(text="13", box=(1132, 657, 66, 43))
    uid = NS(text="8000", box=(1173, 703, 34, 15))
    count = NS(text=digit, box=(1173, 665, 22, 28))
    runtime.ocr.return_value = [count, uid]
    assert stones._remaining(runtime, None, [merged]) == int(digit)
    x, y, w, h = runtime.ocr.call_args.kwargs["roi"]
    assert x > 1170 and y + h <= 700
    runtime.ocr.return_value = [uid, merged]
    assert stones._remaining(runtime, None, [merged]) is None


def test_portrait_miss_reopens_map_for_name_scan(monkeypatch):
    runtime = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    ledger = Mock(data={"people": {}}, roster={"云果": None})
    art = np.random.default_rng(5).integers(0, 255, (210, 210, 4), dtype=np.uint8)
    monkeypatch.setattr(visit, "handbook_image", lambda _: art)
    track = Mock(side_effect=[False, True])
    monkeypatch.setattr(visit.maps, "start_map_tracking", track)
    config = visit._visit_config(dict(target_mode="云果", nav_mode="manual"))
    assert visit._track_neighbor(runtime, config, ledger)
    assert [call.kwargs["portrait_only"] for call in track.call_args_list] == [True, False]


def test_rightmost_portrait_on_offset_page():
    import numpy as np
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in (60, 144, 246, 350, 454, 556, 660, 763, 866, 968, 1074, 1176):
        frame[598:655, x-24:x+24] = 230
    assert visit.maps.portrait_centers(frame)[-1] == 1176
    x, _, width, _ = visit.maps.MAP_PORTRAITS_ROI
    assert x + width >= 1176 + 34


def test_rebeier_empty_inventory_reply(monkeypatch):
    from obsyc.agent.action import visit_stones as stones

    runtime = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0)
    runtime.capture.return_value = NS(shape=(720, 1280, 3))
    runtime.ocr.return_value = [
        NS(text=line, box=(350, 580, 400, 25)) for line in
        ("嗷？你现在身上可没什么能预猜、", "或开石的宝贝，回头再来找我？")
    ]
    monkeypatch.setattr(chat, "_check_dialogue_speaker", lambda *_: ("match", "热贝尔"))
    monkeypatch.setattr(chat, "_wait_dialogue_exit", lambda *args, **kwargs: True)
    submit = Mock()
    assert stones.run_stones(runtime, None, NS(target_candidates=("热贝尔",)), lambda: 0, submit, Mock()) == (
        True, "无可用未知石料"
    )
    submit.assert_not_called()
    assert not stones._no_stones("今天是哪个石头小宝贝？")
