"""Visit dialogue policy. No controller or in-game actions."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import npc_visit as visits
from obsyc.agent.action import visit_controls as controls
from obsyc.agent.action import visit_menu
from obsyc.agent.action import visit_overlay as panels
from obsyc.agent.action import visit_quiz as quiz
from obsyc.agent.action.visit_exit import return_to_hud
from obsyc.agent.action import visit_dialogue as dialogue
from obsyc.agent.action import visit_matrix as matrix


def menu(*buttons):
    boxes = tuple((860, 125 + 55 * i, 215, 44) for i in range(len(buttons)))
    choices = tuple(chat.ChoiceItem(text, box) for text, box in zip(buttons, boxes))
    return chat._FrameState(True, boxes, False, None, choices)


NICKNAME = menu("你有什么新昵称？", "我有新昵称的灵感。", "习惯这个昵称了。", "其实叫我本名就好。")
CONFIG = chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1})


def test_nicknames_follow_target_in_both_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    ledger = matrix.Ledger()
    names = {"rebeier": "月亮", "yunguo": "小星"}
    calls = {"rebeier": "热贝尔", "yunguo": "闷果儿"}
    plan = visits._prepare_visits(None, ledger, {
        "target_mode": "inline", "visit_nicknames": names, "visit_call_names": calls,
        "visit_rows": {key: {"chat": True} for key in ("rebeier", "yunguo", "tika")},
    })
    assert [(v.config.target_name, v.expected_nickname) for v in plan] == [
        ("云果", "小星"), ("热贝尔", "月亮"), ("缇卡", ""),
    ]
    assert [v.call_name for v in plan] == ["闷果儿", "热贝尔", ""]
    single, = visits._prepare_visits(None, ledger, {
        "target_mode": "热贝尔", "visit_nicknames": names, "visit_call_names": calls,
    })
    assert single.call_name == "热贝尔"
    assert single.expected_nickname == "月亮"


def test_keep_only_on_readable_exact_nickname_and_correct_speaker(monkeypatch):
    rt = Mock(capture_vertical_scale=1.0)
    speaker = Mock(return_value=("match", "云果"))
    monkeypatch.setattr(dialogue, "check_dialogue_speaker", speaker)

    def choose(text, nickname="小星", score=0.99):
        rt.ocr.return_value = [NS(text=text, box=(400, 545, 390, 25), score=score)]
        return dialogue.choose_reply(rt, None, CONFIG, NICKNAME.choices, nickname)[0]

    assert choose("小星、小星，我很好奇。") == NICKNAME.choices[2]
    assert choose("我现在叫你“小星”，要换吗？") == NICKNAME.choices[2]
    for text, nickname, score in [
        ("小星星，你好", "小星", 0.99), ("小星，你好", "", 0.99),
        ("小星，你好", "小星", 0.65), ("改成小星好吗？", "小星", 0.99),
        ("小星、小月，喜欢哪个？", "小星", 0.99), ("", "小星", 0.99),
        ("星星，你的昵称是月亮。", "星星", 0.99), ("STAR，你好", "star", 0.99),
    ]:
        with pytest.raises(dialogue.NeedsUser):
            choose(text, nickname, score)
    speaker.return_value = ("unknown", "")
    with pytest.raises(dialogue.NeedsUser):
        choose("小星，你好")


def test_whole_groups_only():
    for options, index in [
        (menu("最近看过……", "最近没看电影。"), 1),
        (menu("恐怖电影", "浪漫电影", "纪实电影", "我不看电影"), 3),
        (menu("对，我听了。", "最近有听其他歌曲。"), 0),
        (menu("学更简单的做菜方式？", "交给擅长的人？", "不如以后都给我。"), 0),
    ]:
        assert dialogue.choose_reply(None, None, CONFIG, options.choices, "")[0] == options.choices[index]
    for options in [menu("最近看过……"), menu("最近看过", "卖掉"), menu("想聊聊新称呼", "再见")]:
        with pytest.raises(dialogue.NeedsUser):
            dialogue.choose_reply(None, None, CONFIG, options.choices, "")


@pytest.mark.parametrize("unexpected", [menu("玩一局吧", "回见。"), NICKNAME, None])
def test_stop_before_recovery_or_next_visit(monkeypatch, unexpected):
    runtime = Mock(stopped=False)
    ledger = Mock()
    ledger.result.return_value = {}
    job = visits.Visit(CONFIG, ("chat", "gift"), "budget", ("礼物",))
    second = visits.Visit(chat.parse_npc_chat_params({"target_mode": "热贝尔"}), ("chat",), "budget", ())
    probe = Mock(return_value="in_dialogue")
    monkeypatch.setattr(visits, "_pause_visit", Mock(return_value=False))
    recover = Mock(return_value=True)
    gift = Mock()
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", probe)
    monkeypatch.setattr(visits, "_recover", recover)
    monkeypatch.setattr(visits, "give_gift", gift)
    state = unexpected or chat._FrameState(False, (), False, None, ())
    entry = menu("和你聊聊。", "送你礼物！", "未识别的菜单功能")
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=[entry, state]))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None if unexpected else (1, 2, 3, 4)))
    assert not visits._run_visits(runtime, None, None, ledger, [job, second], batch=True)
    assert ledger.record.call_args.args[:3] == ("云果", "chat", "失败")
    recover.assert_called_once()  # initial HUD check only
    probe.assert_called_once()
    runtime.click_box.assert_called_once_with(entry.pills[0], post_delay=chat.CHOICE_CLICK_DELAY_S)
    runtime.press_key.assert_not_called()
    gift.assert_not_called()


def test_resident_name_is_independent_and_can_change(monkeypatch):
    speaker = Mock(return_value=("match", "云果"))
    monkeypatch.setattr(dialogue, "check_dialogue_speaker", speaker)
    first = menu("有意思，我想叫你“闷果儿”。", "我习惯叫你的“云果”。")
    later = menu("还是想叫你“闷果儿”。", "叫回“云果”吧！")

    def choose(buttons, call_name, expected=""):
        return dialogue.choose_reply(None, None, CONFIG, buttons, expected, call_name=call_name)[0]

    for state in (first, later):
        nick, real = state.choices
        assert choose(state.choices, "闷果儿") == nick
        assert choose((real, nick), "云果", "闷果儿") == real
    for options, preference in [
        (first.choices, ""), (later.choices, "哈尔"), (first.choices[:1], "闷果儿"),
        (NICKNAME.choices, "闷果儿"), (menu("想叫你闷果儿", "别的事情").choices, "闷果儿"),
    ]:
        with pytest.raises(dialogue.NeedsUser):
            choose(options, preference, "闷果儿" if not preference else "")
    speaker.return_value = ("match", "云")
    with pytest.raises(dialogue.NeedsUser):
        choose(later.choices, "闷果儿")


def test_yunguo_chat_menu_with_outing_invitation(monkeypatch):
    # All six choices were displayed together. The invitation is a known service, never a chat reply.
    labels = ("聊点什么吗？", "送你礼物！", "一起聚餐吧！", "推荐穿搭", "走！一起去玩吧。", "我想好再找你……")
    options = menu(*labels)
    assert chat._is_skip_text(labels[4])
    runtime = Mock(stopped=False)
    runtime.ocr.return_value = [NS(text="云果")]
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=[options, menu(), options]))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None))
    progress = chat._run_dialogue_session(
        runtime, None, CONFIG, completed_rounds=0, consecutive_unavailable=0, clock=iter(range(30)).__next__,
        hold_menu=True, expected_nickname="",
    )
    assert progress.completed_rounds == 1
    runtime.click_box.assert_called_once_with(options.pills[0], post_delay=chat.CHOICE_CLICK_DELAY_S)
    mixed = menu(*labels[:4], "陌生选项", labels[-1])
    assert visit_menu._visit_menu(mixed) == (mixed.choices[0],)
    assert visit_menu._visit_menu(mixed, include_exit=True) == (mixed.choices[0], mixed.choices[-1])


def test_chat_entry_skips_other_ocr_and_unknown_followup_resumes(monkeypatch):
    first = menu("陌生功能", "聊点什么吗？", "未读按钮")
    rt = Mock(stopped=False)
    rt.ocr.side_effect = [
        [NS(text=c.text, box=c.box, video_score=0.99)] for c in first.choices[:2]
    ]
    detector = Mock()
    detector.detect.return_value = NS(kind="choices", choice_boxes=first.pills)
    frame = chat._inspect_frame(rt, detector, object(), stop_on_chat=True)
    assert rt.ocr.call_count == 2
    assert frame.choices == (first.choices[1],)
    assert visit_menu._visit_menu(frame) == frame.choices

    parent = menu("陌生功能", "找你有点事。")
    reply = menu("没见过的回复", "回见。")
    frames = [parent, frame, reply, reply, menu(), menu(), parent]
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=frames))
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=("match", "云果")))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None))
    saved = Mock()
    monkeypatch.setattr(dialogue, "save_dialogue", saved)
    result = manual_session(rt, CONFIG, iter(range(30)).__next__)
    assert result.completed_rounds == 1
    saved.assert_called_once()
    rt.click.assert_called_once()
    assert [call.args[0] for call in rt.click_box.call_args_list] == [parent.pills[1], first.pills[1]]
    rt.press_key.assert_not_called()


def test_minigame_needs_manual_input():
    with pytest.raises(dialogue.NeedsUser, match="小游戏"):
        visit_menu._visit_menu(menu("玩一局吧", "不了"))
    assert visit_menu._visit_menu(menu("聊点什么吗", "小游戏"))[0].text == "聊点什么吗"


def test_resume_needs_current_click_and_safe_hud(monkeypatch):
    runtime = Mock(spec=visits.VisitRuntime, stopped=False)
    runtime.overlay = Mock()
    runtime.overlay.closed.is_set.return_value = False
    runtime.overlay.command.side_effect = ["retry", "done"]
    runtime.ocr.return_value = []
    monkeypatch.setattr(controls, "_save_dialogue", Mock())
    monkeypatch.setattr(chat, "_is_main_hud_safe", Mock(side_effect=[False]*8 + [True, True]))
    monkeypatch.setattr(chat, "_inspect_frame", Mock(return_value=NS(in_dialogue=False)))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None))
    assert visits._pause_visit(runtime, None, Mock(), "云果", "小游戏") == "done"
    assert runtime.overlay.command.call_count == 2
    runtime.click_box.assert_not_called()
    runtime.press_key.assert_not_called()


@pytest.mark.parametrize("decision", ["retry", "done"])
def test_resume_controls_only_current_activity(monkeypatch, decision):
    runtime = Mock(stopped=False)
    ledger = Mock()
    job = visits.Visit(CONFIG, ("chat", "gift"), "budget", ("礼物",))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    session = Mock(side_effect=[dialogue.NeedsUser("小游戏"), NS(completed_rounds=1, exit_reason="")])
    monkeypatch.setattr(chat, "_run_dialogue_session", session)
    monkeypatch.setattr(visits, "_pause_visit", Mock(return_value=decision))
    monkeypatch.setattr(visits, "_recover", Mock(return_value=True))
    gift = Mock(return_value=(True, "ok"))
    monkeypatch.setattr(visits, "give_gift", gift)
    assert visits._visit(runtime, None, None, job, ledger, job.tasks)
    assert session.call_count == (2 if decision == "retry" else 1)
    gift.assert_called_once()
    assert ledger.record.call_args_list[0].args[2] == "完成"


def _pause_then(runtime, command):
    overlay = runtime.overlay
    original = overlay.show
    paused = []

    def respond(title, detail, actions=()):
        original(title, detail, actions)
        if "continue" in dict(overlay.panel.actions):
            paused.append(overlay.panel)
            overlay.commands.put((overlay.panel, command))

    overlay.show = respond
    overlay.commands.put((overlay.panel, "pause"))
    return paused


@pytest.mark.parametrize("command", ["pending", "continue"])
def test_manual_pause_after_submit_never_replays(monkeypatch, command):
    runtime = visits.VisitRuntime.__new__(visits.VisitRuntime)
    runtime.context = NS(tasker=NS(stopping=False))
    runtime.overlay = visits.VisitOverlay()
    runtime.log = Mock()
    ledger = Mock()
    ledger.reserve.return_value = True
    job = visits.Visit(CONFIG, ("gift",), "budget", ("礼物",))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))

    def submit(*args, before_submit, **kwargs):
        assert before_submit()
        paused = _pause_then(runtime, command)
        assert runtime.stopped == (command == "pending")
        assert paused[0].actions == (panels.CONTINUE, panels.PENDING, panels.DONE)
        return command == "continue", "已确认赠送" if command == "continue" else "用户暂停"

    gift = Mock(side_effect=submit)
    monkeypatch.setattr(visits, "give_gift", gift)
    pause = Mock(return_value="pending")
    monkeypatch.setattr(visits, "_pause_visit", pause)
    monkeypatch.setattr(visits, "_recover", Mock(return_value=True))
    assert visits._visit(runtime, None, None, job, ledger, job.tasks)
    gift.assert_called_once()
    ledger.reserve.assert_called_once()
    if command == "pending":
        assert pause.call_args.kwargs["protected"]
        assert ledger.record.call_args.args[2] == "待核实"
    else:
        pause.assert_not_called()
        assert ledger.record.call_args.args[2] == "完成"


def test_incidental_speaker_on_exit(monkeypatch):
    rt = Mock(stopped=False)
    event = menu("鹤老板，你去哪里了？", "鹤老板，竟然不在家啊！")
    monkeypatch.setattr(dialogue, "check_dialogue_speaker", Mock(return_value=("match", "鹤玉")))
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=[event, event, chat._FrameState(False, (), False, None, ())]))
    monkeypatch.setattr(chat, "_is_main_hud_safe", Mock(return_value=True))
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", Mock(return_value=None))
    assert chat._wait_dialogue_exit(rt, None, clock=lambda: 0, guarded=True)
    rt.click_box.assert_called_once_with(event.pills[0], post_delay=chat.CHOICE_CLICK_DELAY_S)


def test_goals_and_game_menu(monkeypatch):
    goals = menu("坚持存钱一周", "尝试学一门乐器", "尝试学一支舞", "没什么目标。")
    verify = Mock(return_value=("match", "绵朵莉"))
    monkeypatch.setattr(dialogue, "check_dialogue_speaker", verify)
    assert dialogue.event_reply(None, None, goals.choices) == goals.choices[-1]
    verify.return_value = ("other", "云果")
    with pytest.raises(dialogue.NeedsUser):
        dialogue.event_reply(None, None, goals.choices)
    with pytest.raises(dialogue.NeedsUser, match="小游戏"):
        visit_menu._visit_menu(menu("比大小", "记忆考验", "异步制胜", "下次吧！"))


@pytest.mark.parametrize("command", ["retry", "done"])
def test_running_panel_dispatches_direct_command(command):
    runtime = visits.VisitRuntime.__new__(visits.VisitRuntime)
    runtime.context = NS(tasker=NS(stopping=False))
    runtime.overlay = visits.VisitOverlay()
    runtime.overlay.show("云果", "执行中", panels.RUN_ACTIONS)
    assert command in dict(runtime.overlay.panel.actions)
    runtime.overlay.commands.put((runtime.overlay.panel, command))
    assert runtime.stopped and runtime.manual_command == command
    assert "retry" not in dict(panels.SUBMITTED_ACTIONS)


@pytest.mark.parametrize("command", ["retry", "done"])
def test_control_wakes_animation_delay(command):
    import threading
    runtime = visits.VisitRuntime.__new__(visits.VisitRuntime)
    runtime.context = NS(tasker=NS(stopping=False))
    runtime.overlay = visits.VisitOverlay()
    runtime.overlay.show("云果", "执行中", panels.RUN_ACTIONS)
    timer = threading.Timer(0.03, runtime.overlay.commands.put, args=((runtime.overlay.panel, command),))
    timer.start()
    try:
        with pytest.raises(visits.TaskStopped):
            runtime.sleep(0.5)
        assert runtime.manual_command == command
    finally:
        timer.join()


@pytest.mark.parametrize("verdict, expected", [("不错，答对了。", True), ("没答对", False), ("", False)])
@pytest.mark.parametrize("scale,shift", [(1.0, 0), (0.9, 36), (0.9, 72)],
                         ids=["16:9", "16:10-center", "16:10-bottom"])
def test_quiz_closes_result_then_advances_plain_lines(monkeypatch, verdict, expected, scale, shift):
    config = chat.parse_npc_chat_params(dict(target_mode="哈佩诺", visit_unknown_last="manual"))
    question = [
        NS(text="开车犯困时要怎么做？", box=(922, 186, 201, 21)),
        NS(text="A 请艾莎莎尼代驾", box=(866, 281, 159, 23)),
        NS(text="B 喝一杯莫白的安神茶", box=(866, 372, 197, 22)),
        NS(text="C 在车内和阿奇宝决斗", box=(866, 461, 196, 22)),
    ]
    defer = NS(text="我再想想", box=(996, 540, 92, 28))
    learned = NS(text="我学会了！", box=(996, 540, 90, 28))
    for hit in [*question, defer, learned]:
        x, y, w, h = hit.box
        hit.box = (x, round(y * scale + shift), w, round(h * scale))
    rt = Mock(stopped=False, capture_vertical_scale=scale, capture_horizontal_scale=1.0)
    now = [0.0]
    rt.sleep.side_effect = lambda delay: now.__setitem__(0, now[0] + delay)
    rt.click.side_effect = lambda *a, **kw: rt.sleep(6) or True
    frames = ["question"] * 2 + ["result"] * 2 + ["line"] * 9 + ["menu"]
    frames = [NS(kind=kind, shape=(720, 1280, 3)) for kind in frames]
    rt.capture.side_effect = frames

    def ocr(*, frame, roi, anchor="auto"):
        assert anchor == "auto"
        if roi[0] == 760 and frame.kind in ("question", "result"):
            return question + [defer if frame.kind == "question" else learned]
        if frame.kind == "result" and roi[0] <= 385:
            assert roi[1] <= round(20 * scale + shift)
            assert roi[1] + roi[3] >= round(230 * scale + shift)
            return [NS(text=verdict)] if verdict else []
        return []

    rt.ocr.side_effect = ocr
    next_menu = menu("闲聊一下。", "送你礼物！")
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, d, f, **kw: next_menu if f.kind == "menu" else menu())
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda *_: False)
    reserve = Mock(return_value=True)
    keep = Mock(return_value=True)
    ok, reason = quiz.run_quiz(rt, None, lambda: now[0], reserve, config, on_menu=keep)
    assert ok is expected
    if not verdict:
        assert "未检测到成功提示" in reason
    elif not expected:
        assert "明确失败" in reason
    reserve.assert_called_once()
    assert [call.args[0] for call in rt.click_box.call_args_list] == [question[1].box, learned.box]
    assert rt.click.call_count == 9
    keep.assert_called_once_with(frames[-1], next_menu)


@pytest.mark.parametrize("shape,hs", [((900, 1440, 3), 1.0), ((720, 1280, 3), 0.75)])
def test_quiz_rejects_unsupported_frame_before_ocr_or_submission(shape, hs):
    rt = Mock(stopped=False, capture_horizontal_scale=hs, capture_vertical_scale=1.0)
    rt.capture.return_value = NS(shape=shape)
    reserve = Mock()
    ok, reason = quiz.run_quiz(rt, None, iter((0, 1, 46)).__next__, reserve)
    assert not ok and "不支持" in reason
    rt.ocr.assert_not_called()
    rt.click_box.assert_not_called()
    reserve.assert_not_called()


def test_hat_verdict_uses_desquashed_ultrawide_ocr(monkeypatch):
    import numpy as np

    from obsyc.agent.daily import runtime as daily
    from obsyc.agent.game_view import GameViewport

    rt = daily.Runtime.__new__(daily.Runtime)
    rt.context = Mock()
    rt.context.tasker.stopping = False
    rt.frame_viewport = GameViewport((3440, 1440), 0, 1440)
    rt.context.run_recognition.return_value = None
    monkeypatch.setattr(daily, "run_with_metrics", lambda name, category, run: run())
    quiz.AbilityResult(rt, "买帽子").observe(np.zeros((720, 1280, 3), dtype=np.uint8))
    _, image, _ = rt.context.run_recognition.call_args.args
    assert image.shape[:2] == (720, 1720)


@pytest.mark.parametrize("entry,direct", [("我要买帽子。", False), ("我想买帽子！", False), ("我要买帽子。", True), ("今天也想买帽子！", True)])
def test_hat_menu_variants(monkeypatch, entry, direct):
    rt = Mock(stopped=False)
    config = chat.parse_npc_chat_params({"target_mode": "多杰朗"})
    hats = menu("闲聊一下。", entry, "这礼物，请收下！", "现在没事了……")
    confirm = menu("我来选一个！", "下次吧")
    frames = [hats if direct else menu("找你有点事。"), hats, confirm]
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=frames))
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=("match", "多杰朗")))
    rt.ocr.return_value = [NS(text="你选中了星月夜草帽")]
    monkeypatch.setattr(chat, "_wait_dialogue_exit", lambda *args, observe, **kw: observe(None) or True)
    reserve = Mock(return_value=True)
    assert visits.abilities.run_special(rt, None, config, lambda: 0, "多杰朗", reserve, nearby=Mock())[0]
    assert rt.click_box.call_count == (2 if direct else 3)
    assert rt.click_box.call_args_list[-2].args[0] == hats.pills[1]
    reserve.assert_called_once()

@pytest.mark.parametrize("text", ["今天不买帽子了", "下次再买帽子吧", "确定买帽子？", "怎么买帽子？"])
def test_rejected_hat_entries(text):
    assert not visit_menu._entry_matches(text, visit_menu.ABILITY_KEYWORDS["多杰朗"])


def test_keyword_entries():
    for name, text in [("绵朵莉", "今天想兑换玩偶。"), ("热贝尔", "来猜个石吧！"), ("哈佩诺", "来试试星海交通问答吧")]:
        assert visit_menu._entry_matches(text, visit_menu.ABILITY_KEYWORDS[name])
    assert visit_menu._entry_matches("我想送你一份礼物！", visit_menu.GIFT_KEYWORDS)
    assert not visit_menu._entry_matches("这次不送礼了。", visit_menu.GIFT_KEYWORDS)
    with pytest.raises(dialogue.NeedsUser):
        visit_menu._unique_entry(menu("买帽子", "我想买帽子").choices, visit_menu.ABILITY_KEYWORDS["多杰朗"])


def test_plain_dialogue_click_only():
    rt = Mock(stopped=False)
    chat._advance_bubble(rt, menu())
    chat._advance_bubble(rt, menu("未知选项"))
    chat._advance_bubble(rt, chat._FrameState(True, ((860, 125, 215, 44),), False, None, ()))
    chat._advance_bubble(rt, chat._FrameState(True, (), True, None, ()))
    rt.click.assert_called_once_with(640, 610, post_delay=chat.SKIP_POST_DELAY_S)
    rt.press_key.assert_not_called()


def test_stone_prediction_advances_until_hud(monkeypatch):
    from obsyc.agent.action import visit_stones as stones

    rt = Mock(stopped=False)
    rt.find_text.return_value = None
    rt.ui.is_main_hud.side_effect = [False, False, False, True]
    first = (865, 250, 160, 46)
    options = chat._FrameState(True, ((865, 310, 160, 46), first), False, None, ())
    animation = chat._FrameState(False, (), False, None, ())
    monkeypatch.setattr(chat, "_inspect_frame", Mock(side_effect=[animation, options, menu()]))
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=("match", "热贝尔")))
    config = NS(target_candidates=("热贝尔",))
    assert stones._advance_after_prediction(rt, None, config, lambda: 0) == "hud"
    rt.click_box.assert_called_once_with(first, post_delay=0.75)
    assert rt.click.call_count == 2


@pytest.mark.parametrize("stock,quota,expected", [(1, 3, 1), (2, 3, 2), (3, 3, 3), (3, 1, 1), (2, 0, 0), (0, 3, 0)])
def test_stone_rounds_stop_at_inventory_or_daily_limit(monkeypatch, stock, quota, expected):
    from obsyc.agent.action import visit_stones as stones

    rt = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    rt.capture.return_value = NS(shape=(720, 1280, 3))
    submit = Mock(return_value=True)
    reopen = Mock(return_value=(True, ""))
    def hits(**kwargs):
        return [NS(text="猜石和开石", box=(80, 27, 114, 24)),
                NS(text="今日可开石次数", box=(1106, 619, 138, 26)),
                NS(text=str(quota - submit.call_count), box=(1173, 665, 22, 28)),
                NS(text="未知石料", box=(470, 190, 70, 22)),
                NS(text="预猜石料", box=(480, 400, 70, 22))]
    rt.ocr.side_effect = hits
    monkeypatch.setattr(stones, "_tiles", lambda *_: [(99, 159)] if submit.call_count < stock else [])
    monkeypatch.setattr(stones, "_advance_after_prediction", Mock(return_value="hud"))
    monkeypatch.setattr(chat, "_wait_dialogue_exit", Mock(return_value=True))
    counts = []
    assert stones.run_stones(rt, None, None, lambda: 0, submit, reopen, progress=counts.append)[0]
    assert counts[-1] == 3 - quota + expected
    assert submit.call_count == rt.click_box.call_count == expected
    assert reopen.call_count == expected - int(0 < quota == expected)


@pytest.mark.parametrize("action,text,status", [
    ("买帽子", "你选中了星月夜草帽", "完成"),
    ("买帽子", "金币不足", "失败"),
    ("兑换玩偶", "再见", "待核实"),
    ("交通问答", "没答对", "失败"),
    ("交通问答", "你没有答对哦", "失败"),
])
def test_ability_requires_evidence(action, text, status):
    from obsyc.agent.action.visit_result import AbilityResult

    rt = Mock()
    rt.ocr.return_value = [NS(text=text)]
    result = AbilityResult(rt, action)
    result.observe(None)
    assert visits._result_status("special", *result.finish(), submitted=True) == status


def test_stone_submission_waits_for_old_panel_to_disappear(monkeypatch):
    from obsyc.agent.action import visit_stones as stones

    rt = Mock(stopped=False)
    rt.ui.is_main_hud.side_effect = [False, False, False]
    rt.find_text.side_effect = [True, False, True]
    state = chat._FrameState(False, (), False, None, ())
    monkeypatch.setattr(chat, "_inspect_frame", Mock(return_value=state))
    assert stones._advance_after_prediction(rt, None, None, lambda: 0) == "panel"
    rt.sleep.assert_called_once_with(0.3)
    rt.click.assert_called_once()


def manual_dialogue(monkeypatch, *frames, mode="manual"):
    config = chat.parse_npc_chat_params(dict(target_mode="云果", max_rounds=1, visit_unknown_last=mode))
    assert config.visit_pause_replies == (mode == "manual") and not config.visit_unknown_last
    rt = Mock(stopped=False, overlay=visits.VisitOverlay())
    rt.overlay.show("云果 · 闲聊", "执行中", panels.RUN_ACTIONS)
    rt.capture.side_effect = frames
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, detector, frame, **kw: frame)
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", lambda *args: None)
    monkeypatch.setattr(chat, "_check_dialogue_speaker", lambda *args: ("match", "云果"))
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda rt, frame: not frame.in_dialogue)
    if mode == "manual":
        monkeypatch.setattr(dialogue, "choose_reply", Mock(side_effect=AssertionError("自动选择了回复")))
    monkeypatch.setattr(dialogue, "save_dialogue", Mock())
    return rt, config


def manual_session(rt, config, clock=lambda: 0):
    return chat._run_dialogue_session(
        rt, None, config, completed_rounds=0, consecutive_unavailable=0,
        hold_menu=True, expected_nickname="", clock=clock,
    )


def test_manual_story_does_not_count(monkeypatch):
    hud = chat._FrameState(False, (), False, None, ())
    story = menu("聊聊吗？", "以后再说。")
    rt, config = manual_dialogue(monkeypatch, menu(), story, story, menu(), menu(), hud)
    state = manual_session(rt, config)
    assert state.ended_before_chat and state.completed_rounds == 0
    assert rt.click.call_count == 2
    rt.click_box.assert_not_called()
    assert rt.overlay.panel.detail == "执行中"


def test_manual_replies_resume_after_stable_clear_and_keep_real_chat(monkeypatch):
    parent = menu("回见。", "找你有点事。")
    entry = menu("聊点什么吗？")
    reply = menu("最近看过……", "最近没看电影。")
    unreadable = chat._FrameState(True, reply.pills, False, None, ())
    # One empty frame between questions is not a reason to click through.
    rt, config = manual_dialogue(
        monkeypatch, parent, menu(), entry, reply, unreadable, menu(), NICKNAME, menu(), menu(), parent,
    )
    elapsed = [0]

    def manual_wait(_):
        assert "请在游戏中选择回复" in rt.overlay.panel.detail
        elapsed[0] += 80

    rt.sleep.side_effect = manual_wait
    state = manual_session(rt, config, lambda: elapsed[0])
    assert state.completed_rounds == 1 and state.succeeded
    assert [c.args[0] for c in rt.click_box.call_args_list] == [parent.pills[1], entry.pills[0]]
    assert rt.click.call_count == 2
    assert rt.overlay.panel.actions == panels.RUN_ACTIONS


def test_manual_story_returns_to_task_menu_directly(monkeypatch):
    parent = menu("有点事找你。")
    entry = menu("闲聊一下。", "送你礼物！")
    rt, config = manual_dialogue(monkeypatch, NICKNAME, parent, entry, menu("吃过了", "还没有"), entry)
    result = manual_session(rt, config)
    assert result.completed_rounds == 1
    assert rt.click_box.call_count == 2
    rt.click.assert_not_called()


def test_affinity_click_without_chat_never_completes(monkeypatch):
    hud = chat._FrameState(False, (), False, None, ())
    rt, config = manual_dialogue(monkeypatch, menu("我有事找你。"), menu(), hud)
    assert manual_session(rt, config).completed_rounds == 0
    rt.click_box.assert_called_once()


def test_chat_retry_after_story_only_once(monkeypatch):
    hud = chat._FrameState(False, (), False, None, ())
    rt, config = manual_dialogue(monkeypatch, menu(), hud, menu(), hud)
    job = visits.Visit(config, ("chat",), "budget", ())
    reopen = Mock(return_value="in_dialogue")
    ok, reason, reuse = visits.execute(rt, None, job, Mock(), lambda: 0, "chat", [],
                                        nearby=reopen, before_submit=Mock(), give_gift=Mock())
    assert not ok and not reuse and "普通对话" in reason
    reopen.assert_called_once_with(seeking_chat=True)


@pytest.mark.parametrize("command", ["我有事找你！", "这礼物，请收下！", "我能帮你做什么？", "我要买帽子。"])
def test_task_entries_stay_automatic(command):
    assert not visit_menu._manual_reply(menu(command, "回见。"))


def test_rejected_chat_click_not_counted(monkeypatch):
    rt, config = manual_dialogue(monkeypatch, menu("找你有点事。"), menu("闲聊一下。"))
    rt.click_box.side_effect = [True, False]
    with pytest.raises(dialogue.NeedsUser, match="未能点击闲聊入口"):
        manual_session(rt, config)


def test_request_panel_remains_interruptible_while_choosing():
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("云果 · 委托", "请在游戏中选择回复", panels.RUN_ACTIONS)
    assert dict(rt.overlay.panel.actions)["done"] == "已接受→"
    original = rt.overlay.panel
    paused = _pause_then(rt, "continue")
    assert not rt.stopped and rt.manual_command is None
    assert dict(paused[0].actions) == {"continue": "继续", "retry": "重做", "done": "已接受→"}
    assert rt.overlay.panel == original and rt.overlay.panel is not original


def test_f5_resume_rechecks_dialogue_without_hud(monkeypatch):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("云果 · 闲聊", "执行中", panels.RUN_ACTIONS)
    old, fresh = menu("旧选项"), menu("找你有点事。")
    session = Mock()
    monkeypatch.setattr(controls, "active_session", lambda: session)
    monkeypatch.setattr(controls.Runtime, "capture", Mock(return_value=fresh))
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, detector, image, **opts: image)
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=("match", "云果")))
    monkeypatch.setattr(chat, "_is_main_hud_safe", Mock(side_effect=AssertionError))
    paused = _pause_then(rt, "continue")
    frame, state, waited = chat._visit_frame(rt, None, old, CONFIG, lambda: 0)
    assert frame is state is fresh and waited == 0
    assert not rt.stopped and not rt.refresh_after_pause and not rt.verify_after_pause
    assert paused[0].actions == (panels.CONTINUE, panels.RETRY, panels.DONE)
    assert rt.overlay.panel.actions == panels.RUN_ACTIONS
    session.begin_pause.assert_called_once()
    session.release_inputs.assert_called_once()
    session.end_pause.assert_called_once()


@pytest.mark.parametrize("command", ["retry", "done", "continue"])
def test_f5_wait_keeps_other_controls(command):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("云果 · 闲聊", "执行中", panels.RUN_ACTIONS)
    _pause_then(rt, command)
    if command == "continue":
        rt.sleep(0.01)
        assert not rt.stopped and rt.manual_command is None
    else:
        with pytest.raises(visits.TaskStopped):
            rt.sleep(0.01)
        assert rt.manual_command == command


def test_f5_mid_chat_does_not_reopen_menu(monkeypatch):
    parent = menu("回见。", "找你有点事。")
    entry = menu("聊点什么吗？")
    frames = iter([parent, menu(), entry, menu("旧回复"), menu(), parent])
    fake, config = manual_dialogue(monkeypatch)
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay, rt.log = fake.overlay, fake.log
    rt.click, rt.click_box = fake.click, fake.click_box
    monkeypatch.setattr(controls.Runtime, "capture", lambda self, **kwargs: next(frames))

    def inspect(runtime, detector, frame, **kwargs):
        if frame.choices and frame.choices[0].text == "旧回复":
            _pause_then(runtime, "continue")
        return frame

    monkeypatch.setattr(chat, "_inspect_frame", inspect)
    result = manual_session(rt, config)
    assert result.completed_rounds == 1 and result.succeeded
    assert [call.args[0] for call in rt.click_box.call_args_list] == [parent.pills[1], entry.pills[0]]
    assert rt.overlay.panel.detail == "执行中"


def test_stop_during_manual_pause_releases_clock(monkeypatch):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("云果 · 闲聊", "执行中", panels.RUN_ACTIONS)
    session = Mock()
    monkeypatch.setattr(controls, "active_session", lambda: session)

    def command(timeout=0):
        if "pause" in dict(rt.overlay.panel.actions):
            return "pause"
        rt.context.tasker.stopping = True
        return None

    rt.overlay.command = command
    with pytest.raises(visits.TaskStopped):
        rt.check_stopped()
    session.end_pause.assert_called_once()
    assert not rt.has_command


def test_manual_mode_reaches_table(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "account_state_path", lambda: tmp_path / "account.json")
    monkeypatch.setattr(matrix, "account", lambda: "test")
    params = dict(target_mode="inline", visit_unknown_last="manual", visit_rows={"yunguo": {"chat": True}})
    job, = visits._prepare_visits(None, matrix.Ledger(), params)
    assert job.config.visit_pause_replies


def test_default_pause_unknown_then_known_without_hud(monkeypatch):
    parent = menu("找你有点事。")
    entry = menu("和你聊聊。")
    unknown = menu("没有见过的一句", "还有这一句")
    known = menu("最近看过……", "最近没看电影。")
    rt, config = manual_dialogue(monkeypatch, parent, entry, unknown, unknown, known, parent, mode=False)
    clock = [0.0]

    def wait_for_user(_):
        assert "请在游戏中选择回复" in rt.overlay.panel.detail
        clock[0] += 90

    rt.sleep.side_effect = wait_for_user
    result = manual_session(rt, config, lambda: clock[0])
    assert result.completed_rounds == 1
    assert [c.args[0] for c in rt.click_box.call_args_list] == [parent.pills[0], entry.pills[0], known.pills[1]]
    assert rt.overlay.panel.detail == "执行中"
    dialogue.save_dialogue.assert_called_once()
    rt.click.assert_not_called()


def test_default_pause_before_affinity_no_chat_credit(monkeypatch):
    story = menu("没见过的开场选项", "回见。")
    unreadable = chat._FrameState(True, story.pills, False, None, ())
    hud = chat._FrameState(False, (), False, None, ())
    rt, config = manual_dialogue(monkeypatch, story, unreadable, menu(), story, menu(), menu(), hud, mode=False)
    result = manual_session(rt, config)
    assert result.ended_before_chat and not result.completed_rounds
    rt.click_box.assert_not_called()
    rt.click.assert_called_once()


def test_wrong_speaker_wait_advances_only_plain_lines(monkeypatch):
    runtime = Mock(spec=visits.VisitRuntime, stopped=False)
    runtime.overlay = Mock()
    runtime.overlay.closed.is_set.return_value = False
    runtime.overlay.command.side_effect = [None, None, None, "retry"]
    runtime.capture.side_effect = [menu("我能帮你做什么？"), menu(), menu("回见。")]
    monkeypatch.setattr(controls, "_save_dialogue", Mock())
    monkeypatch.setattr(controls, "return_to_hud", Mock(return_value=True))
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, detector, frame: frame)
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", lambda *_: None)
    assert visits._pause_visit(runtime, Mock(), Mock(), "云果", "对话对象不符", config=CONFIG) == "retry"
    runtime.click.assert_called_once()
    runtime.click_box.assert_not_called()


def test_unknown_pause_advances_interjection_then_rechecks_next_menu(monkeypatch):
    rt, config = manual_dialogue(monkeypatch, menu("新剧情"), menu(), menu(), menu("找你有点事。"), mode=False)
    monkeypatch.setattr(chat, "_check_dialogue_speaker", Mock(return_value=("other", "缇卡")))
    with pytest.raises(dialogue.NeedsUser, match="对话对象改变"):
        manual_session(rt, config)
    rt.click.assert_called_once()
    rt.click_box.assert_not_called()



@pytest.mark.parametrize("command", ["retry", "done"])
@pytest.mark.parametrize("paused", [False, True])
def test_command_exits_dialogue_before_retry_or_next(monkeypatch, command, paused):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.log, rt.sleep, rt.click, rt.click_box = Mock(), Mock(), Mock(), Mock()
    ledger = Mock()
    job = visits.Visit(CONFIG, ("chat", "gift"), "budget", ("礼物",))
    first = menu("我要买帽子。", "闲聊一下。", "现在没事了……")
    second = menu("我能帮你做什么？", "找你有点事。", "回见。")
    hud = chat._FrameState(False, (), False, None, ())
    dots = chat._FrameState(True, (), True, None, ())
    rt.capture = Mock(side_effect=[menu(), dots, first, second, hud, menu(), hud, hud])
    monkeypatch.setattr(chat, "_inspect_frame", lambda rt, detector, frame, **kw: frame)
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda rt, frame: frame is hud)
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", lambda *_: None)
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))
    monkeypatch.setattr(visits, "_recover", Mock(return_value=True))
    calls = []

    def perform(runtime, detector, visit, ledger, clock, key, *args, **kwargs):
        calls.append(key)
        if len(calls) == 1:
            if paused:
                _pause_then(rt, command)
            else:
                rt.overlay.commands.put((rt.overlay.panel, command))
            rt.check_stopped()
            pytest.fail("the original interaction should unwind")
        assert rt.capture.call_count == 8
        return True, "ok", False

    monkeypatch.setattr(visits, "execute", perform)
    assert visits._visit(rt, None, None, job, ledger, job.tasks)
    assert calls == (["chat", "chat", "gift"] if command == "retry" else ["chat", "gift"])
    assert [c.args[0] for c in rt.click_box.call_args_list] == [first.pills[-1], second.pills[-1]]
    assert rt.click.call_count == 2
    assert [c.args[1] for c in ledger.record.call_args_list] == ["chat", "gift"]
    assert ("手动标记" in ledger.record.call_args_list[0].args[3]) == (command == "done")


def test_pending_command_waits_for_manual_reply_then_leaves(monkeypatch):
    hud = chat._FrameState(False, (), False, None, ())
    unknown = menu("确认购买", "帮我敲开！")
    leave = menu("比大小", "记忆考验", "下次吧！")
    rt, config = manual_dialogue(monkeypatch, unknown, NICKNAME, leave, leave, hud, hud)
    assert return_to_hud(rt, None, config, ledger=Mock(), overlay=rt.overlay, title="云果", command_label="重做")
    rt.click_box.assert_called_once_with(leave.pills[2], post_delay=chat.CHOICE_CLICK_DELAY_S)
    rt.click.assert_not_called()
    rt.press_key.assert_not_called()


@pytest.mark.parametrize("heading", ["赠礼：云果", "兑换玩偶", "猜石和开石"])
def test_control_closes_known_panel_without_submitting(monkeypatch, heading):
    hud = chat._FrameState(False, (), False, None, ())
    panel = chat._FrameState(False, (), False, None, ())
    rt, config = manual_dialogue(monkeypatch, panel, menu("回见"), hud, hud)
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda rt, frame: frame is hud)
    rt.ocr.return_value = [NS(text=heading)]
    assert return_to_hud(rt, None, config, ledger=Mock(), overlay=rt.overlay, title="云果", command_label="完成→")
    rt.click_hud.assert_called_once_with(1222, 39, post_delay=0.7)
    rt.click.assert_not_called()
    rt.click_box.assert_called_once()


def test_command_does_not_guess_on_account_change(monkeypatch):
    rt, config = manual_dialogue(monkeypatch, menu("送你礼物", "回见"))
    ledger = Mock()
    ledger.valid.side_effect = [True, False]
    assert not return_to_hud(rt, None, config, ledger=ledger, overlay=rt.overlay, title="云果", command_label="重做")
    rt.click_box.assert_not_called()
    rt.press_key.assert_not_called()


def test_shortcuts_have_one_meaning_even_after_submission():
    assert panels._KEYS["pause"] == panels._KEYS["continue"] == 0x74
    assert [action for action, vk in panels._KEYS.items() if vk == 0x75] == ["retry"]
    assert [action for action, vk in panels._KEYS.items() if vk == 0x76] == ["done"]
    protected = panels.paused_actions(panels.SUBMITTED_ACTIONS)
    assert panels.PENDING in protected and panels.RETRY not in protected


def test_f5_while_exiting_preserves_confirmed_command(monkeypatch):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.log, rt.sleep, rt.click_box = Mock(), Mock(), Mock()
    old, fresh = menu("现在没事了"), menu("闲聊", "回见。")
    hud = chat._FrameState(False, (), False, None, ())
    paused = []
    monkeypatch.setattr(controls.Runtime, "capture", Mock(side_effect=[old, fresh, hud, hud]))

    def inspect(runtime, detector, frame):
        if frame is old:
            paused.append(_pause_then(rt, "continue"))
        return frame

    monkeypatch.setattr(chat, "_inspect_frame", inspect)
    monkeypatch.setattr(chat, "_find_text_input_cancel_box", lambda *_: None)
    monkeypatch.setattr(chat, "_is_main_hud_safe", lambda rt, frame: frame is hud)
    assert visits._pause_visit(rt, None, Mock(), "云果 · 闲聊", None, requested="done", config=CONFIG) == "done"
    assert paused[0][0].actions == (panels.CONTINUE,)
    rt.click_box.assert_called_once_with(fresh.pills[1], post_delay=chat.CHOICE_CLICK_DELAY_S)
    assert rt.manual_command is None


def test_ordinary_exit_confirms_two_consecutive_hud_frames(monkeypatch):
    hud = chat._FrameState(False, (), False, None, ())
    menu_frame = menu("聊点什么吗", "回见")
    rt, config = manual_dialogue(monkeypatch, hud, menu_frame, hud, hud)
    rt.overlay.show("云果 · 闲聊", "执行中", panels.RUN_ACTIONS)
    assert return_to_hud(rt, None, config, overlay=rt.overlay, title="云果 · 闲聊")
    assert rt.capture.call_count == 4
    assert rt.overlay.panel.actions == panels.RUN_ACTIONS
    rt.click_box.assert_called_once_with(menu_frame.pills[1], post_delay=chat.CHOICE_CLICK_DELAY_S)


def test_real_stop_never_counts_as_success_or_failure(monkeypatch):
    rt, ledger = Mock(stopped=False), Mock()
    job = visits.Visit(CONFIG, ("chat", "gift"), "budget", ("礼物",))
    monkeypatch.setattr(chat, "_try_open_nearby_dialogue", Mock(return_value="in_dialogue"))

    def stop(*args, **kwargs):
        rt.stopped = True
        return False, "用户停止", False

    execute = Mock(side_effect=stop)
    monkeypatch.setattr(visits, "execute", execute)
    assert not visits._visit(rt, None, None, job, ledger, job.tasks)
    execute.assert_called_once()
    ledger.record.assert_not_called()


def test_f5_at_purchase_dispatch_rechecks_screen_and_cancels_old_button(monkeypatch):
    from obsyc.agent.action import visit_abilities

    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("多杰朗", "友邻能力", panels.SUBMITTED_ACTIONS)
    rt.log = Mock()
    cfg = chat.parse_npc_chat_params(dict(target_mode="多杰朗"))
    frames = iter([menu("我要买帽子"), menu("我要买帽子"), menu("我来选一个"), menu("我来选一个")])
    monkeypatch.setattr(controls.Runtime, "capture", lambda *a, **kw: next(frames))
    monkeypatch.setattr(chat, "_inspect_frame", lambda runtime, detector, frame, **kw: frame)
    changed = False

    def guard(runtime, **kw):
        nonlocal changed
        if runtime.last_visit_frame.choices[0].text == "我来选一个":
            _pause_then(runtime, "continue")
            changed = True

    monkeypatch.setattr(controls.Runtime, "_foreground_guard", guard)
    monkeypatch.setattr(chat, "_check_dialogue_speaker",
                        lambda *_: ("other", "缇卡") if changed else ("match", "多杰朗"))
    sent = []

    def click(box, **kwargs):
        rt._foreground_guard()
        sent.append(rt.last_visit_frame.choices[0].text)
        return True

    rt.click_box = click
    with pytest.raises(dialogue.NeedsUser, match="对话对象改变"):
        visit_abilities._open_special(rt, None, cfg, lambda: 0, "多杰朗", lambda: True)
    assert changed and sent == ["我要买帽子"]


def test_pause_during_post_click_delay_does_not_replay(monkeypatch):
    rt = visits.VisitRuntime.__new__(visits.VisitRuntime)
    rt.context = NS(tasker=NS(stopping=False))
    rt.overlay = visits.VisitOverlay()
    rt.overlay.show("云果", "送礼", panels.SUBMITTED_ACTIONS)
    monkeypatch.setattr(controls.Runtime, "_foreground_guard", lambda *a, **kw: None)
    sent = []

    def click(box, **kwargs):
        rt._foreground_guard()
        sent.append(box)
        _pause_then(rt, "continue")
        rt.check_stopped()
        return True

    rt.click_box = click
    box = (725, 460, 30, 20)
    assert controls.click_verified(rt, box, post_delay=0.8) is True
    assert controls.click_verified(rt, box, post_delay=0.8) is None
    assert rt.refresh_after_pause and sent == [box]
