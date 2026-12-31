from contextlib import nullcontext
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from obsyc.agent import local_ocr
from obsyc.agent import star_visit as star
from obsyc.agent.daily.runtime import OCRHit, Runtime
from obsyc.agent.navigation.controller import Win32ForegroundInput
from obsyc.agent.game_view import GameViewport
from obsyc.agent.task_control import TaskStopped


def screen(n=0, enabled=False):
    frame = np.full((720, 1280), 210, np.uint8)
    for name, x, y in (("use", 500, 157), ("paste", 824, 314), ("visit", 608, 472)):
        tile = star._template("star_code_" + name)
        if name == "visit" and enabled:
            tile = cv2.bitwise_not(tile)
        h, w = tile.shape
        frame[y:y+h, x:x+w] = tile
    for x in (505, 542, 578, 615, 659, 695, 732, 768)[:n]:
        frame[328:347, x-4:x+4] = 55
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def fake_clipboard():
    cb = Mock()
    cb.borrow.return_value = nullcontext()
    cb.opened.return_value = nullcontext()
    cb.snapshot.return_value = "ABCD1234"
    return cb


def keyboard_frames():
    return [screen()] + [screen(i) for i in range(8)] + [screen(8, True)]


@pytest.mark.parametrize("skip", ["跳过", "Skip"])
def test_visit_by_keyboard(skip):
    rt = Mock(stopped=False)
    rt.capture.side_effect = keyboard_frames() + [screen(8, True), np.zeros_like(screen())]
    rt.ocr.side_effect = [[OCRHit("请求已发出", (460, 165, 150, 25))],
                          [OCRHit("Esc", (1100, 30, 34, 20)), OCRHit(skip, (1150, 31, 48, 22))]]
    with patch.object(star, "_matches_target", return_value=True):
        assert star.visit_by_star_code(rt, " abcd1234 ")
    rt.press_key.assert_called_once_with("Esc", post_delay=.65)
    assert not rt.ocr.call_args_list[0].kwargs["frame"][315:360, 485:790].any()
    assert [c.args for c in rt.click.call_args_list] == [(505, 339), (640, 487)]
    assert "".join(c.args[0] for c in rt.input_character.call_args_list) == "ABCD1234"
    assert "ABCD1234" not in str(rt.log.call_args_list)


@pytest.mark.parametrize("stage", ["before_open", "after_focus", "waiting"])
def test_fishing_deadline_stops_visit(stage):
    rt = Mock(stopped=False, allow_background=True)
    rt.capture.side_effect = keyboard_frames() + [screen(8, True)]
    rt.ocr.return_value = []

    def expired():
        return {"before_open": True, "after_focus": rt.click.called, "waiting": rt.ocr.called}[stage]

    with patch.object(star, "_matches_target", return_value=True):
        assert not star.visit_by_star_code(rt, "ABCD1234", expired=expired)
    assert rt.allow_background
    assert rt.click.call_count == {"before_open": 0, "after_focus": 1, "waiting": 2}[stage]
    if stage == "before_open":
        rt.capture.assert_not_called()
    if stage != "waiting":
        rt.input_character.assert_not_called()


@pytest.mark.parametrize("code", [None, "", "ABCD", "12345678", "ABC!1234", "ABCDEFGH5", "USA-12345678", "BAD-ABCD1234", "EUR-ABCD12345"])
def test_reject_before_input(code):
    rt = Mock(stopped=False)
    assert not star.visit_by_star_code(rt, code)
    rt.capture.assert_not_called()


@pytest.mark.parametrize("count,enabled,verified", [(7, True, True), (8, False, True), (8, True, False)])
def test_incomplete_disabled_or_wrong_input(count, enabled, verified):
    rt = Mock(stopped=False)
    rt.capture.side_effect = keyboard_frames()[:-1] + [screen(count, enabled)] * 3
    with patch.object(star, "_matches_target", return_value=verified), patch.object(star, "MacTextClipboard") as clipboard:
        assert not star.visit_by_star_code(rt, "ABCD1234")
    clipboard.assert_not_called()
    rt.click.assert_called_once_with(505, 339, post_delay=.22)


@pytest.mark.parametrize("region", ["ASIA", "USA", "EUR", "THM"])
def test_prefixed_visit_clears_old_row_and_types_body_only(region):
    rt = Mock(stopped=False)
    rt.capture.side_effect = [screen(i, i == 8) for i in range(8, 0, -1)] + keyboard_frames()
    with (
        patch.object(star, "_panel_region", return_value=region + "-"),
        patch.object(star, "_matches_target", return_value=True) as verify,
        patch.object(star, "_wait_for_arrival", return_value=True),
        patch.object(star, "MacTextClipboard") as clipboard,
    ):
        assert star.visit_by_star_code(rt, region.lower() + "-abcd1234")
    clipboard.assert_not_called()
    assert [c.args for c in rt.press_key.call_args_list] == [(8,)] * 8
    assert "".join(c.args[0] for c in rt.input_character.call_args_list) == "ABCD1234"
    assert verify.call_args.args[1] == "ABCD1234"
    assert rt.click.call_args.args == (640, 487)


@pytest.mark.parametrize("regions", [["USA-"], [""], ["ASIA-"] + ["USA-"] * 3])
def test_region_change_or_mismatch_never_submits(regions):
    rt = Mock(stopped=False)
    rt.capture.side_effect = keyboard_frames() + [screen(8, True)] * 2
    with patch.object(star, "_panel_region", side_effect=regions), patch.object(star, "_matches_target", return_value=True):
        assert not star.visit_by_star_code(rt, "ASIA-ABCD1234")
    assert rt.click.call_count == int(len(regions) > 1)


@pytest.mark.parametrize("count", [0, 3, 8])
def test_unresponsive_input_never_submits_or_pastes(count):
    rt = Mock(stopped=False)
    rt.capture.return_value = screen(count, count == 8)
    with patch.object(star, "MacTextClipboard") as clipboard:
        assert not star.visit_by_star_code(rt, "ABCD1234")
    clipboard.assert_not_called()
    assert rt.input_character.call_count == int(count == 0)
    rt.click.assert_called_once_with(505, 339, post_delay=.22)


def test_clear_row_tolerates_two_missed_backspaces():
    rt = Mock(stopped=False)
    rt.capture.side_effect = [screen(n) for n in (8, 7, 6, 5, 4, 4, 3, 2, 1, 0)]
    assert star._clear_row(rt, ((860, 339), (640, 487)), 8, lambda: False)
    assert rt.press_key.call_count == 10


@pytest.mark.parametrize("char,foreground,stopped", [
    ("", True, False), ("AB", True, False), ("中", True, False), ("-", True, False),
    ("A", False, False), ("3", True, True), ("B", True, False), ("7", True, False),
])
def test_runtime_sends_only_literal_game_characters(char, foreground, stopped):
    adapter = object.__new__(Win32ForegroundInput)
    adapter.hwnd = 123
    adapter.user32 = Mock()
    adapter.user32.GetForegroundWindow.return_value = 123 if foreground else 456
    adapter.stopped = lambda: stopped
    rt = Mock()
    rt._foreground_input.return_value = adapter
    sent = Runtime.input_character(rt, char)
    rt._foreground_guard.assert_called_once_with(require_foreground=True)
    if char in ("B", "7"):
        assert sent
        adapter.user32.PostMessageW.assert_called_once_with(123, 0x0102, ord(char), 1)
    else:
        assert not sent
        adapter.user32.PostMessageW.assert_not_called()


def test_visit_focus_event_carries_kind_separately_from_display_text():
    rt = Mock(stopped=False)
    with patch("obsyc.agent.daily.runtime.write_message", return_value=True):
        Runtime.log(rt, "arbitrary localized message", kind="failure")
    override = rt.context.run_task.call_args.args[1]
    assert override["Obsyc_Daily_Message"]["focus"]["Node.Action.Starting"] == {
        "content": "arbitrary localized message", "kind": "failure",
    }


def test_bad_star_code_message_stops_without_resending():
    rt = Mock(stopped=False)
    rt.capture.return_value = screen(8, True)
    rt.ocr.return_value = [OCRHit("当前星空码错误，", (420, 160, 180, 24)), OCRHit("请重新输入", (610, 160, 160, 24))]
    assert not star._wait_for_arrival(rt)
    assert "当前星空码错误，请重新输入" in rt.log.call_args.args[0]
    rt.click.assert_not_called()
    rt.sleep.assert_not_called()


@pytest.mark.parametrize("width,height,paste,visit_y", [
    (1280, 720, (860, 339), 487),
    (1280, 800, (860, 341), 474),
    (1920, 1200, (860, 341), 474),
    (2560, 1080, (805, 339), 487),
    (3440, 1440, (803, 339), 487),
])
def test_english_panel_geometry(width, height, paste, visit_y):
    view = GameViewport((width, height), 0, height)
    frame = np.zeros_like(screen())
    # Position a real icon and mark the centres of the three English labels.
    icon = cv2.resize(star._template("star_code_paste"), None, fx=view.horizontal_scale, fy=view.vertical_scale)
    h, w = icon.shape
    left, top = paste[0] - w // 2, paste[1] - h // 2
    frame[top:top+h, left:left+w] = icon[:, :, None]
    for x, y, value in ((658, 487, 1), (551, 162, 2), (552, 180, 3)):
        frame[round(360 + (y - 360) * view.vertical_scale), view.panel_x(x)] = value
    with patch.object(star, "_read_label", side_effect=lambda crop: {1: "Visit", 2: "Use Star", 3: "Code"}.get(int(crop.max()), "")):
        detected, visit = star.panel(frame, view)
        assert detected == pytest.approx(paste, abs=1)
        assert visit == (640, visit_y)
        frame[visit_y, :] = 0
        assert star.panel(frame, view) is None


def test_region_allows_spacing_but_preserves_separator():
    with patch.object(star, "_read_label", return_value=" USA - "):
        assert star._panel_region(screen(), (860, 339), (640, 487)) == "USA-"


def test_main_menu_to_multiplayer_to_use_tab():
    rt = Mock(stopped=False)
    hud = np.zeros((720, 1280, 3), np.uint8)
    icon = star._template("multiplayer_entry")
    hud[35:67, 70:113] = cv2.cvtColor(icon, cv2.COLOR_GRAY2BGR)
    menu = np.zeros_like(hud)
    other_tab = menu.copy()
    other_tab[157:184, 500:604] = 255 - screen()[157:184, 500:604]
    blank = screen()
    rt.capture.side_effect = [hud, menu, other_tab, blank]
    rt.find_text.side_effect = [None, Mock(score=.93, box=(295, 587, 70, 22))]
    assert star.open_panel(rt) is blank
    assert rt.click.call_args_list[0].kwargs == {"hold_alt": True}
    rt.click_box.assert_called_once_with((295, 587, 70, 22))
    assert rt.click.call_args_list[-1].args == (552, 170)


def home_screen(view, x=798):
    frame = np.zeros((720, 1280, 3), np.uint8)
    template, mask = star._door_template()
    door = cv2.resize(np.where(mask, template, np.uint8(235)), None, fx=view.horizontal_scale, fy=view.vertical_scale / .9)
    h, w = door.shape
    left = view.hud_x(x) - w // 2
    frame[12:12+h, left:left+w] = cv2.cvtColor(door, cv2.COLOR_GRAY2BGR)
    return frame


@pytest.mark.parametrize("marker", ["回家", "phone"])
@pytest.mark.parametrize("width", [1920, 2560])
def test_visit_from_guest_hud_after_closing_nested_menus(marker, width):
    viewport = GameViewport((width, 1080), 0, 1080)
    rt = Mock(stopped=False, frame_viewport=viewport)
    overlay, phone, guest, loading = (np.zeros_like(screen()) for _ in range(4))
    blank = screen()
    rt.capture.side_effect = [overlay, phone, guest, loading, blank]

    if marker == "回家":
        guest[:] = home_screen(viewport)

    def phone_labels(*, frame, **kwargs):
        hits = [OCRHit("Esc", (20, 5, 38, 20))]
        if frame is guest and marker == "phone":
            hits.append(OCRHit("267 ms", (30, 65, 45, 15)))
        return hits

    rt.find_text.return_value = None
    rt.ocr.side_effect = phone_labels
    assert star.open_panel(rt) is blank
    assert [c.args for c in rt.press_key.call_args_list] == [("menu",), ("menu",)]
    rt.click.assert_called_once_with(viewport.hud_x(130), 40, hold_alt=True)


def test_unknown_screen_limits_escape_and_never_clicks():
    rt = Mock(stopped=False)
    rt.capture.return_value = np.zeros_like(screen())
    rt.find_text.return_value = None
    rt.ocr.return_value = []
    assert star.open_panel(rt) is None
    assert rt.press_key.call_count == 3
    rt.click.assert_not_called()


def test_deadline_during_hud_search_prevents_escape():
    rt = Mock(stopped=False)
    rt.capture.return_value = np.zeros_like(screen())
    rt.find_text.return_value = None
    rt.ocr.return_value = []
    assert star.open_panel(rt, expired=lambda: rt.find_text.called) is None
    rt.press_key.assert_not_called()
    rt.click.assert_not_called()


def test_shared_visit_restores_caller_state_when_stopped():
    rt = Mock(stopped=False, allow_background=True)
    session = Mock()

    def cancel():
        assert not rt.allow_background
        raise TaskStopped("stop")

    rt.capture.side_effect = cancel
    with patch.object(star, "active_session", return_value=session), pytest.raises(TaskStopped):
        star.visit_by_star_code(rt, "ABCD1234")
    assert rt.allow_background is True
    session.evidence.release_frame.assert_called_once()
    session.set_allow_background.assert_called_once_with(True)


def test_star_visit_is_experimental_and_opt_in():
    import json
    from pathlib import Path

    routine = Path(__file__).resolve().parents[1] / "tasks" / "Routine.json"
    tasks = json.loads(routine.read_text(encoding="utf-8"))["task"]
    task, = [item for item in tasks if item["name"] == "star_visit"]
    assert task["group"] == ["experimental"]
    assert task["default_check"] is False


@pytest.mark.parametrize("message", [
    "Invalid Star Code region. Please check and try again.",
    "该星球正在建设中，暂时无法拜访。", "星空码已过期", "对方已关闭访问权限", "星球人数已满",
    "联机玩家客户端版本不一致，无法进行多人游戏",
    "主人正忙，没有回应拜访请求", "访问请求已被拒绝", "目标星球主人某位好友正忙，没有回应拜访请求。",
])
def test_rejection_after_pending_never_resends(message):
    rt = Mock(stopped=False)
    rt.capture.return_value = screen(8, True)
    box = (450, 165, 250, 25)
    sent = [OCRHit("访问请求已发出", box)]
    rt.ocr.side_effect = [sent, sent, [], [OCRHit(message[:3], box), OCRHit(message[3:], box)]]
    assert not star._wait_for_arrival(rt)
    assert sum("等待对方回应" in c.args[0] for c in rt.log.call_args_list) == 1
    assert "失败" in rt.log.call_args.args[0]
    rt.click.assert_not_called()
    rt.press_key.assert_not_called()


def test_star_visit_unknown_prompt_times_out_without_input():
    rt = Mock(stopped=False)
    rt.capture.return_value = np.zeros_like(screen())
    rt.ocr.return_value = [OCRHit("确认", (675, 460, 60, 20)), OCRHit("Esc 跳过", (210, 26, 110, 24)),
                           OCRHit("拜访请求已发送", (480, 170, 220, 26))]
    with patch.object(star.task_time, "monotonic", side_effect=[0, 0, 91]):
        assert not star._wait_for_arrival(rt)
    assert "超时" in rt.log.call_args.args[0]
    rt.click.assert_not_called()
    rt.press_key.assert_not_called()


@pytest.mark.parametrize("size", [(1152, 720), (1920, 1080), (2560, 1080)])
@pytest.mark.parametrize("x", [798, 868])
def test_star_visit_home_requires_two_consecutive_frames(size, x):
    view = GameViewport(size, 0, size[1])
    rt = Mock(stopped=False, frame_viewport=view)
    home = home_screen(view, x)
    assert star.return_home_icon(rt, home)[0] == view.hud_x(x)
    rt.capture.side_effect = [home, np.zeros_like(home), home, home]
    rt.ocr.return_value = []
    assert star._wait_for_arrival(rt)
    assert rt.capture.call_count == 4
    assert rt.ocr.call_count == 4
    rt.press_key.assert_not_called()


def test_old_home_icon_does_not_hide_visit_rejection():
    rt = Mock(stopped=False)
    rt.capture.return_value = home_screen(star.REFERENCE_VIEWPORT)
    rt.ocr.side_effect = [[], [OCRHit("该星球正在建设中暂时无法拜访。", (445, 175, 250, 25))]]
    assert not star._wait_for_arrival(rt)
    assert rt.log.call_args.kwargs["kind"] == "failure"
    rt.press_key.assert_not_called()


def test_local_code_check_rejects_wrong_or_uncertain_characters():
    cells = star._cell_ink(screen(8, True), (860, 339), (640, 487))
    model = Mock()
    keys = list("_ABCD1234")
    scores = np.eye(len(keys), dtype=np.float32)[None, :, :]
    model.run.return_value = scores
    with patch.object(local_ocr, "local_ocr_session", return_value=(model, keys)):
        assert star._matches_target(cells, "ABCD1234")
        assert not star._matches_target(cells, "ABCD1235")
        scores[0, 1, 1] = .4
        assert not star._matches_target(cells, "ABCD1234")


def test_wrong_position_and_plain_orange_do_not_match():
    rt = Mock(stopped=False)
    frame = np.roll(home_screen(star.REFERENCE_VIEWPORT), 180, axis=0)
    frame[20:65, 847:889] = (80, 180, 248)
    assert star.return_home_icon(rt, frame) is None
    assert star.return_home_icon(rt, home_screen(star.REFERENCE_VIEWPORT) // 2) is None


def test_macos_visit_restores_private_pasteboard_before_submit():
    from obsyc.agent.mac.star_clipboard import AppKit, MacTextClipboard

    if AppKit is None or star.MacTextClipboard is not MacTextClipboard:
        pytest.skip("requires macOS PyObjC")
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    try:
        board.setString_forType_("previous", AppKit.NSPasteboardTypeString)
        rt = mac_input_runtime()
        rt.capture.side_effect = [screen(2)] * 2 + [screen(8, True)] * 2
        observed = []

        def click(*args, **kwargs):
            observed.append(board.stringForType_(AppKit.NSPasteboardTypeString))
            return True

        rt.click.side_effect = click
        with (
            patch.object(star, "MacTextClipboard", return_value=MacTextClipboard(board)),
            patch.object(star, "_wait_for_arrival", return_value=True),
        ):
            assert star.visit_by_star_code(rt, "abcd1234")
        assert observed == ["ABCD1234", "previous"]
    finally:
        board.releaseGlobally()


def mac_input_runtime():
    rt = Mock(stopped=False, controller=Mock(spec=star.MacController))
    rt.find_text.return_value = None
    return rt


@pytest.mark.parametrize("verified", [True, False])
def test_mac_types_first_and_verifies_before_visit(verified):
    rt = mac_input_runtime()
    empty = screen()
    full = screen(8, True)
    rt.capture.side_effect = [empty] + [np.roll(screen(i), i % 3, axis=0) for i in range(8)] + [full] * 5 + [empty * 0]
    cb = fake_clipboard()
    with (
        patch.object(star, "MacTextClipboard", return_value=cb),
        patch.object(star, "_matches_target", return_value=verified) as verify,
        patch.object(star, "_wait_for_arrival", return_value=True) as arrival,
    ):
        assert star.visit_by_star_code(rt, "abcd1234") is verified
    assert verify.called
    cb.borrow.assert_not_called()
    assert [c.args[0] for c in rt.press_key.call_args_list] == [ord(c) for c in "ABCD1234"] + ([] if verified else ["Esc"])
    assert [c.args for c in rt.click.call_args_list] == [(505, 339)] + ([(640, 487)] if verified else [])
    assert arrival.call_count == int(verified)
    assert "ABCD1234" not in str(rt.log.call_args_list)


def test_mac_partial_paste_never_appends_and_closes_known_panels():
    rt = mac_input_runtime()
    rt.capture.side_effect = [screen(3)] * 10 + [screen() * 0]
    rt.find_text.return_value = Mock(score=.95)
    with patch.object(star, "MacTextClipboard", return_value=fake_clipboard()):
        assert not star.visit_by_star_code(rt, "abcd1234")
    assert [c.args for c in rt.click.call_args_list] == [(860, 339)]
    assert [c.args for c in rt.press_key.call_args_list] == [("Esc",), ("Esc",)]


def test_mac_late_paste_or_lost_panel_stops_keyboard():
    for changed in [screen(8, True), screen() * 0]:
        rt = mac_input_runtime()
        rt.capture.side_effect = [screen(), changed]
        assert not star._type_empty_row(rt, "ABCD1234", ((860, 339), (640, 487)), lambda: False)
        assert [c.args for c in rt.press_key.call_args_list] == [(ord("A"),)]


def test_mac_cancel_during_paste_delay_sends_no_input():
    rt = mac_input_runtime()
    rt.capture.return_value = screen(2)
    rt.sleep.side_effect = TaskStopped("cancel")
    with patch.object(star, "MacTextClipboard", return_value=fake_clipboard()), pytest.raises(TaskStopped):
        star.visit_by_star_code(rt, "abcd1234")
    rt.press_key.assert_not_called()
    rt.click.assert_not_called()


def test_mac_zero_response_uses_paste_only_after_empty_recheck():
    rt = mac_input_runtime()
    rt.capture.side_effect = [screen()] * 11 + [screen(8, True)] * 2
    with patch.object(star, "MacTextClipboard", return_value=fake_clipboard()), patch.object(star, "_wait_for_arrival", return_value=True):
        assert star.visit_by_star_code(rt, "abcd1234")
    assert [c.args for c in rt.press_key.call_args_list] == [(ord("A"),)]
    assert [c.args for c in rt.click.call_args_list] == [(505, 339), (860, 339), (640, 487)]
    rt.sleep.assert_any_call(.55)


def test_mac_panel_tolerance_is_bounded():
    original = ((861, 341), (640, 474))
    assert star._same_panel(((861, 342), (639, 473)), original)
    assert not star._same_panel(((861, 342), (640, 480)), original)
    assert not star._same_panel(None, original)
