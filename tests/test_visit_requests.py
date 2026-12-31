"""Offline neighbor request menus. Only the offer above the friendship entry can start a request."""

import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import npc_visit as visit
from obsyc.paths import app_root


def menu(*labels):
    boxes = tuple((860, 295 + i * 56, 202, 47) for i in range(len(labels)))
    choices = tuple(chat.ChoiceItem(text, box) for text, box in zip(labels, boxes) if text)
    return chat._FrameState(True, boxes, False, None, choices)


OFFER = menu("我能帮你做什么？", "找你有点事。", "回见。")
NORMAL = menu("有点事找你。", "回见。")
HUD = chat._FrameState(False, (), False, None, ())


def test_shared_request_switch_is_opt_in():
    data = json.loads((app_root() / "tasks/Routine.json").read_text("utf-8-sig"))
    option = data["option"]["NpcVisit_AcceptRequests"]
    assert option["default_case"] == "No"
    for case in option["cases"]:
        params = case["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]
        assert params["visit_accept_requests"] is (case["name"] == "Yes")
        ledger = NS(data={"plan": {"缇卡": ["chat"], "云果": []}})
        for settings in [dict(target_mode="matrix"), dict(target_mode="缇卡", visit_chat=True)]:
            job, = visit._prepare_visits(None, ledger, {**params, **settings})
            assert job.tasks == (("request", "chat") if case["name"] == "Yes" else ("chat",))
    decision = chat.select_dialogue_choice(
        OFFER.choices, chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
    )
    assert decision.choice == OFFER.choices[1]
    assert chat._is_skip_text(OFFER.choices[0].text)


def simulate(monkeypatch, *frames, speaker="match"):
    rt = Mock(stopped=False)
    rt.capture.side_effect = frames
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, detector, frame, **kwargs: frame)
    monkeypatch.setattr(chat, "_check_dialogue_speaker", lambda *_: (speaker, ""))
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda rt, frame: frame is HUD)
    return rt


def test_request_waits_for_friendship_entry_and_reads_only_above(monkeypatch):
    from dataclasses import replace

    first = menu("我能帮你做什么？", "我有事找你！", "回见。")
    frames = [
        menu(), menu("闲聊一下。", "回见。"), menu("我能帮你做什么？"),
        menu("", "我有事找你！", "回见。"),
        replace(first, choices=first.choices[::-1]), menu("交给我吧！", "再想想"), HUD,
    ]
    rt = simulate(monkeypatch, *frames)
    config = chat.NpcChatConfig("缇卡", ("缇卡",), visit_unknown_last=True)
    reserve = Mock(side_effect=lambda: rt.capture.call_count == 5)
    result, _, _ = visit.accept_request(rt, None, config, lambda: 0, reserve, lambda: True)
    assert result == "已接受"
    reserve.assert_called_once()
    assert [c.args[0] for c in rt.click_box.call_args_list] == [first.pills[0], first.pills[0]]


def test_opening_chat_prompt_waits_for_manual_reply_before_checking(monkeypatch):
    prompt = menu("闲聊一下。", "回见。")
    runtime = simulate(monkeypatch, prompt, prompt, NORMAL)
    config = chat.NpcChatConfig("缇卡", ("缇卡",), visit_pause_replies=True)
    reserve = Mock()
    result, _, _ = visit.accept_request(runtime, None, config, lambda: 0, reserve, lambda: True)
    assert result == "未刷新" and runtime.capture.call_count == 3
    runtime.click_box.assert_not_called()
    reserve.assert_not_called()


def test_greeting_without_menu_reopens_once_without_recording_request(monkeypatch):
    runtime = simulate(monkeypatch, menu(), HUD, menu(), HUD)
    ledger = Mock()
    job, = visit._prepare_visits(runtime, ledger, dict(target_mode="缇卡", visit_chat=False, visit_accept_requests=True))
    nearby = Mock(return_value="in_dialogue")
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", nearby)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    assert visit._visit(runtime, None, None, job, ledger, job.tasks)
    assert nearby.call_count == 2
    ledger.reserve.assert_not_called()
    ledger.record.assert_not_called()
    runtime.click_box.assert_not_called()


@pytest.mark.parametrize("with_ability", [False, True])
def test_absent_offer_continues_in_place_through_gift(monkeypatch, with_ability):
    hats = menu("我要买帽子。", "闲聊一下。", "这礼物，请收下！", "现在没事了……")
    confirm = menu("我来选一个！", "下次吧")
    # In the chat-only case the previous parent click must identify a sparse submenu.
    chat_menu = hats if with_ability else menu("闲聊一下。", "回见。")
    ability_frames = [hats, hats, hats, confirm, menu(), hats] if with_ability else []
    after_chat = hats if with_ability else menu("这礼物，请收下！", "回见。")
    rt = simulate(monkeypatch, menu(), NORMAL, NORMAL, *ability_frames, chat_menu, chat_menu, menu(),
                  after_chat, after_chat)
    rt.ocr.return_value = [NS(text="你选中了星月夜草帽")]
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", lambda *_: None)
    monkeypatch.setattr(chat, "_check_dialogue_speaker", lambda *_: ("match", "多杰朗"))
    config = chat.parse_npc_chat_params(dict(target_mode="多杰朗", max_rounds=1))
    tasks = ("request", "special", "chat", "gift") if with_ability else ("request", "chat", "gift")
    job = visit.Visit(config, tasks, "budget", ("旷野木栅栏",))
    ledger = Mock()
    ledger.reserve.return_value = True
    gift = Mock(return_value=(True, "赠送成功"))
    recover = Mock(side_effect=lambda *a, **kw: gift.called)
    monkeypatch.setattr(visit, "give_gift", gift)
    monkeypatch.setattr(visit, "_recover", recover)
    assert visit._visit(rt, None, None, job, ledger, tasks)
    assert [c.args[0] for c in rt.click_box.call_args_list] == [
        NORMAL.pills[0], *([hats.pills[0], confirm.pills[0]] if with_ability else []),
        chat_menu.pills[int(with_ability)],
    ]
    assert [(c.args[1], c.args[2]) for c in ledger.record.call_args_list] == [
        (key, "未刷新" if key == "request" else "完成") for key in tasks
    ]
    gift.assert_called_once()
    recover.assert_called_once()
    rt.press_key.assert_not_called()


@pytest.mark.parametrize("safe", [True, False])
def test_chat_entry_missing_requires_safe_exit_and_reentry_before_gift(monkeypatch, safe):
    gifts = menu("这礼物，请收下！", "回见。")
    rt = simulate(monkeypatch, NORMAL, NORMAL, gifts, gifts, gifts, NORMAL)
    ledger = Mock()
    config = chat.parse_npc_chat_params(dict(target_mode="缇卡", max_rounds=1))
    job = visit.Visit(config, ("request", "chat", "gift"), "budget", ("旷野木栅栏",))
    gift = Mock(return_value=(True, "赠送成功"))
    monkeypatch.setattr(visit, "give_gift", gift)
    events = []
    original = chat._try_open_nearby_dialogue

    def enter(*args, **kwargs):
        events.append("enter")
        return original(*args, **kwargs)

    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", enter)
    monkeypatch.setattr(visit, "_recover", lambda *a, **kw: events.append("exit") or safe)
    gift.side_effect = lambda *a, **kw: events.append("gift") or (True, "赠送成功")
    assert visit._visit(rt, None, None, job, ledger, job.tasks) is safe
    # The request and chat share the initial dialogue. Only after recovery
    # may a new check of the target lead to an independent gift attempt.
    assert events == ["enter", "enter", "exit"] + (["enter", "gift", "exit"] if safe else [])
    assert [c.args[2] for c in ledger.record.call_args_list] == ["未刷新", "失败"] + (["完成"] if safe else [])


@pytest.mark.parametrize("seeking_chat", [False, True])
def test_advance_any_plain_speaker_but_stop_before_another_neighbors_menu(monkeypatch, seeking_chat):
    rt = simulate(monkeypatch, menu(), menu(), NORMAL, speaker="other")
    config = chat.NpcChatConfig("缇卡", ("缇卡",), nav_mode="nearby_only")
    with pytest.raises(chat.visit_dialogue.NeedsUser, match="对话对象"):
        chat._try_open_nearby_dialogue(
            rt, None, None, config.target_candidates, wait_s=1, clock=lambda: 0,
            visit_config=config, seeking_chat=seeking_chat,
        )
    assert rt.click.call_count == 2
    rt.click_box.assert_not_called()


def test_request_once_then_original_chat(monkeypatch):
    offer = OFFER
    first = menu("当然可以！", "下次再说")
    second = menu("交给我吧！", "再想想")
    runtime = simulate(monkeypatch, offer, offer, menu(), first, first, second, NORMAL)
    ledger = Mock()
    job, = visit._prepare_visits(runtime, ledger, dict(target_mode="缇卡", visit_chat=True, visit_accept_requests=True))
    session = Mock(return_value=NS(completed_rounds=1, exit_reason=""))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    monkeypatch.setattr(chat, "_run_dialogue_session", session)
    monkeypatch.setattr(visit, "_recover", Mock(return_value=True))
    assert visit._visit(runtime, None, None, job, ledger, job.tasks)
    assert [call.args[0] for call in runtime.click_box.call_args_list] == [
        offer.pills[0], first.pills[0], second.pills[0],
    ]
    assert sum(c.args == (640, 610) for c in runtime.click.call_args_list) == 1
    ledger.reserve.assert_called_once_with("缇卡", "request")
    assert [call.args[1:3] for call in ledger.record.call_args_list] == [("request", "已接受"), ("chat", "完成")]
    session.assert_called_once()


@pytest.mark.parametrize(("frames", "speaker", "clicks", "status"), [
    ((NORMAL,), "match", 0, "未刷新"),
    ((menu("找你有点事。", "我能帮你做什么？", "回见。"),), "match", 0, "未刷新"),
    ((menu("我能帮你做什么？"), NORMAL), "match", 0, "未刷新"),
    ((menu(), HUD), "match", 0, None),
    ((menu("闲聊一下。", "这礼物，请收下！", "回见。"),) * 2, "match", 0, None),
    ((OFFER,), "other", 0, "失败"),
    ((OFFER,), "unknown", 0, "失败"),
    ((OFFER, menu("提交物品", "取消")), "match", 1, "待核实"),
    ((OFFER, menu("", "下一项"), menu("好的！", "拒绝"), HUD), "match", 2, "已接受"),
])
def test_request_boundaries(monkeypatch, frames, speaker, clicks, status):
    runtime = simulate(monkeypatch, *frames, speaker=speaker)
    job, = visit._prepare_visits(runtime, None, dict(target_mode="缇卡", visit_chat=False, visit_accept_requests=True))
    assert job.tasks == ("request",)
    result, _, _ = visit.accept_request(runtime, None, job.config, lambda: 0, lambda: True, lambda: True)
    assert result == status
    assert runtime.click_box.call_count == clicks
    assert all(call.args[0] == OFFER.pills[0] for call in runtime.click_box.call_args_list)


@pytest.mark.parametrize(("legacy", "current"), [("完成", "已接受"), ("跳过", "未刷新")])
def test_request_history_and_summary(tmp_path, monkeypatch, legacy, current):
    monkeypatch.setattr(visit.matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(visit.matrix, "account", lambda: "test")
    ledger = visit.matrix.Ledger()
    ledger.record("缇卡", "request", legacy, "")
    ledger.record("缇卡", "chat", "完成", "")
    runtime = Mock(stopped=False)
    jobs = visit._prepare_visits(runtime, ledger, dict(target_mode="缇卡", visit_chat=True, visit_accept_requests=True))
    assert visit._run_visits(runtime, None, None, ledger, jobs, batch=False)
    assert ledger.result("缇卡", "request")["status"] == current
    assert any(f"委托 {current}" in call.args[0] for call in runtime.log.call_args_list)
    assert ledger.data["days"][ledger.day]["缇卡"]["request"]["status"] == legacy


@pytest.mark.parametrize("call_name,index", [("萨飞里", 1), ("飞耳多", 0)])
def test_delayed_address_before_request(monkeypatch, call_name, index):
    prompt = menu("有趣，我想叫你“飞耳\n多”", "可我更习惯叫你萨飞里。")
    runtime = simulate(monkeypatch, prompt, NORMAL)
    monkeypatch.setattr(chat.visit_dialogue, "check_dialogue_speaker", lambda *_: ("match", "萨飞里"))
    config = chat.NpcChatConfig("萨飞里", ("萨飞里",), visit_unknown_last=True)
    result, _, _ = visit.accept_request(runtime, None, config, lambda: 0, lambda: True, lambda: True,
                                         call_name=call_name)
    assert result == "未刷新"
    assert runtime.click_box.call_args.args[0] == prompt.pills[index]


def test_last_unknown_reply_is_optional_and_keeps_address_protection():
    options = menu("造型奇怪，难道是镇海石？", "禁止搬运，会不会事出有因？")
    config = chat.parse_npc_chat_params(dict(target_mode="热贝尔"))
    with pytest.raises(chat.visit_dialogue.UnknownChoices):
        chat.visit_dialogue.choose_reply(None, None, config, options.choices, "")
    config = chat.parse_npc_chat_params(dict(target_mode="热贝尔", visit_unknown_last=True))
    choice, _ = chat.visit_dialogue.choose_reply(None, None, config, options.choices[::-1], "")
    assert choice == options.choices[-1]
    with pytest.raises(chat.visit_dialogue.NeedsUser):
        chat.visit_dialogue.choose_reply(None, None, config, menu("叫我小星", "改名字").choices, "")
