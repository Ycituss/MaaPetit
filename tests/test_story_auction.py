from contextlib import nullcontext

import cv2
import numpy as np
import pytest

from obsyc.agent import story_auction as auction


def scene(*, solo=True, locked=False, filled=False, clock=True, icon=True):
    frame = np.full((720, 1280, 3), 50, np.uint8)
    yellow = (80, 200, 250)
    if clock:
        cv2.putText(frame, "00:42", (58, 105), cv2.FONT_HERSHEY_SIMPLEX, .8, yellow, 2)
    if solo:
        frame[127:182, 52:187] = 245
    if locked:
        return frame
    frame[634:684, 856:918] = yellow
    frame[648:673, 874:899] = 45
    if icon:
        frame[646:672, 767:788] = yellow
    frame[649:670, 435:600:2] = 230 if filled else 120
    return frame


def test_requires_timer_and_auction_controls():
    assert auction.inspect_frame(scene()).phase == "solo"
    assert auction.inspect_frame(scene(solo=False)) == auction.View("free", "empty", True, (569, 659))
    assert auction.inspect_frame(scene(filled=True)).field == "filled"
    for image in (scene(locked=True), scene(clock=False), scene(icon=False), scene()[:360]):
        assert auction.inspect_frame(image).phase is None


def pc_scene(*, solo=True, filled=False, caret=True):
    # Synthetic PC layout, using only the geometry of the controls.
    image = scene(solo=solo, locked=True)
    cv2.rectangle(image, (326, 636), (952, 696), (85, 193, 231), 3)
    image[655:678, 346:364] = 170  # microphone
    image[645:686, 762:765] = 80  # divider
    image[645:690, 876:945] = (80, 200, 250)
    image[657:679, 897:917] = 50
    cv2.circle(image, (845, 667), 16, (170, 170, 170), -1)
    cv2.circle(image, (790, 667), 12, (170, 170, 170), -1)
    image[657:674, 387:620:2] = 132
    if caret:
        image[653:676, 383:386] = 210
    if filled:
        image[653:676, 380:640] = 50
        image[657:674, 388:450:2] = 234
    return image


@pytest.mark.parametrize("solo", [True, False])
def test_pc_composer_requires_both_controls_and_ignores_blinking_caret(solo):
    phase = "solo" if solo else "free"
    image = pc_scene(solo=solo)
    view = auction.inspect_frame(image)
    assert view == auction.View(phase, "empty", True, (568, 667))
    assert auction.inspect_frame(pc_scene(solo=solo, caret=False)) == view
    assert auction.inspect_frame(pc_scene(solo=solo, filled=True)).field == "filled"
    image[645:690, 770:810] = 50
    assert auction.inspect_frame(image).phase is None


class FakeRuntime:
    stopped = False
    read_text = None

    def report_regions(self, view):
        pass

    def __init__(self, frames):
        self.frames = iter(frames)
        self.keys = []

    def capture(self):
        return next(self.frames)

    def keyboard_ready(self):
        return True

    def click(self, x, y, **kwargs):
        self.keys.append((x, y))
        return True

    def pressed_keys(self, keys):
        assert keys == ("paste_modifier",)
        return nullcontext()

    def press_key(self, key, **kwargs):
        self.keys.append(key)
        return True

    def sleep(self, seconds):
        pass


def test_no_enter_when_paste_fails_or_phase_changes(monkeypatch):
    monkeypatch.setattr(auction, "exchange", lambda event: 7)
    for frames in ([scene()] * 10, [scene(locked=True)] * 10, [scene(solo=False, filled=True)]):
        runtime = FakeRuntime([scene(), scene(), *frames])
        with pytest.raises(auction.Paused):
            auction.send_one(runtime, lambda: 7, auction.inspect_frame(scene()))
        assert runtime.keys == [(569, 659), "V"]
    runtime = FakeRuntime([scene()] * 2)
    with pytest.raises(auction.Paused):
        auction.send_one(runtime, lambda: 9, auction.inspect_frame(scene()))
    assert runtime.keys == [(569, 659)]


def test_refocus_before_each_paste_and_check_after_click(monkeypatch):
    events = []
    monkeypatch.setattr(auction, "exchange", lambda event: events.append(event) or 7)
    empty = auction.inspect_frame(pc_scene(caret=False))
    runtime = FakeRuntime(([pc_scene()] * 2 + [pc_scene(filled=True)] * 2 + [pc_scene(caret=False)] * 2) * 2)
    for _ in range(2):
        auction.send_one(runtime, lambda: 7, empty)
    assert runtime.keys == [(568, 667), "V", "Enter"] * 2
    assert events.count("sent") == 2
    for changed in [scene(locked=True), pc_scene(filled=True), pc_scene(solo=False)]:
        events.clear()
        runtime = FakeRuntime([changed] * 6)
        with pytest.raises(auction.Paused):
            auction.send_one(runtime, lambda: 7, empty)
        assert runtime.keys == [(568, 667)]
        assert "paste" not in events


@pytest.mark.parametrize("changed_after", [0, 1, 2])
def test_clipboard_replacement_pauses_before_the_next_key(monkeypatch, changed_after):
    events = []
    monkeypatch.setattr(auction, "exchange", lambda event: events.append(event) or 5)
    stamps = iter([5] * changed_after + [6])
    runtime = FakeRuntime([pc_scene()] * 2 + [pc_scene(filled=True)] * 2)
    with pytest.raises(auction.Paused, match="clipboardChanged"):
        auction.send_one(runtime, lambda: next(stamps), auction.inspect_frame(pc_scene()))
    assert runtime.keys == [(568, 667)] + (["V"] if changed_after == 2 else [])
    assert "sent" not in events


def test_requires_visible_paste_and_stops_on_uncleared_input(monkeypatch):
    events = []
    monkeypatch.setattr(auction, "exchange", lambda event: events.append(event) or 7)
    runtime = FakeRuntime([scene()] * 2 + [scene(filled=True)] * 16)
    with pytest.raises(auction.Paused):
        auction.send_one(runtime, lambda: 7, auction.inspect_frame(scene()))
    assert runtime.keys == [(569, 659), "V", "Enter"]
    assert events.count("confirming") == 1
    assert "sent" not in events


def test_per_message_range_and_turn_order(monkeypatch):
    now = [0.]
    monkeypatch.setattr(auction.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(auction, "exchange", lambda event: 0)
    draws, messages = [], []

    def draw(lo, hi):
        draws.append((lo, hi))
        return (lo + hi) / 2

    def send(runtime, sequence, view):
        messages.append((view.phase, now[0]))
        return now[0]

    monkeypatch.setattr(auction.random, "uniform", draw)
    monkeypatch.setattr(auction, "send_one", send)
    runtime = FakeRuntime([scene(locked=True)] * 3 + [scene()] * 6 +
                          [scene(solo=False)] * 8 + [scene()] * 4)
    runtime.sleep = lambda seconds: now.__setitem__(0, now[0] + 1)
    with pytest.raises(auction.Paused):
        auction.run(runtime, lambda: 7, (3, 3), (2, 6))
    assert messages == [("solo", 4), ("solo", 7), ("free", 12), ("free", 16)]
    assert draws == [(3, 3), (3, 3), (2, 6), (2, 6)]


@pytest.mark.parametrize("brightness", [.88, 1., 1.28])
def test_mic_and_divider_keep_empty_text_stable(brightness):
    frame = pc_scene()
    frame[645:690, 876:947] = cv2.resize(frame[645:690, 876:945], (71, 45))
    frame[666, 500:507] = 220
    view = auction.inspect_frame(cv2.convertScaleAbs(frame, alpha=brightness))
    assert view.phase == "solo" and view.field == "empty"
    assert view.composer == (378, 651, 380, 32)


def test_ignores_gray_stroke_edges_but_rejects_highlights_over_placeholder():
    image = pc_scene(filled=True)
    image[657:674, 388:660] = 130
    image[657:674, 389:660:3] = 230
    assert auction.inspect_frame(image).field == "filled"
    image = pc_scene()
    image[657:674, 642:655] = 230
    assert auction.inspect_frame(image).field == "unknown"
    image[651:683, 378:758] = 230
    assert auction.inspect_frame(image).composer is None


def test_ocr_blocks_disabled_turn_and_confirms_skip():
    image = pc_scene(solo=False)
    locked = auction.inspect_frame(image, lambda _: "非当前发言轮次")
    assert locked.field == "locked" and locked.input_point is None
    view = auction.inspect_frame(image, lambda crop: "跳过发言" if crop.shape[1] < 200 else "输入聊天信息")
    assert view.phase == "solo" and view.field == "empty"
    assert auction.inspect_frame(image, lambda _: "").field == "unknown"


def test_render_gaps_and_single_bright_frame_do_not_trigger_enter(monkeypatch):
    events = []
    monkeypatch.setattr(auction, "exchange", lambda event: events.append(event) or 7)
    blank = pc_scene()
    blank[653:677, 381:640] = 50
    empty = pc_scene()
    filled = pc_scene(filled=True)
    runtime = FakeRuntime([blank, empty, empty, blank, filled, blank, filled, filled, blank, empty, empty])
    auction.send_one(runtime, lambda: 7, auction.inspect_frame(empty))
    assert runtime.keys == [(568, 667), "V", "Enter"]
    assert events.index("confirming") < events.index("sent")
    assert not list(runtime.frames)
    runtime = FakeRuntime([empty, empty, filled] + [empty] * 9)
    with pytest.raises(auction.Paused, match="pasteFailed"):
        auction.send_one(runtime, lambda: 7, auction.inspect_frame(empty))
    assert runtime.keys == [(568, 667), "V"]


def test_run_worker_maps_navigation_error_by_focus_state(monkeypatch, capsys):
    from obsyc.agent.game_view import GameFrameSizeError
    from obsyc.agent.navigation.models import NavigationError

    class BrokenRuntime(FakeRuntime):
        def __init__(self, *, stopped: bool, error: Exception):
            super().__init__([])
            self.stopped = stopped
            self._error = error

        def capture(self):
            raise self._error

    monkeypatch.setattr(auction, "exchange", lambda event: 0)
    with pytest.raises(auction.Paused, match="focusLost"):
        auction.run_worker(BrokenRuntime(stopped=True, error=NavigationError("unfocused")), lambda: 0, (1, 1), (2, 2))
    assert capsys.readouterr().err == ""

    with pytest.raises(auction.Paused, match="automation"):
        auction.run_worker(
            BrokenRuntime(stopped=False, error=GameFrameSizeError("unexpected aspect ratio")),
            lambda: 0,
            (1, 1),
            (2, 2),
        )
    assert "unexpected aspect ratio" in capsys.readouterr().err


def test_pc_composer_tolerates_16_10_vertical_scale():
    # Simulate 16:10 MatchWidth vertical compression (~0.9x) on the composer bar.
    image = scene(solo=True, locked=True)
    cv2.rectangle(image, (326, 640), (952, 694), (85, 193, 231), 3)
    image[656:677, 346:364] = 170  # microphone
    image[648:685, 762:765] = 80  # divider (h=40, vertical_scale=0.9 -> x-3*h would be too tight)
    image[648:688, 876:945] = (80, 200, 250)
    image[658:678, 897:917] = 50
    cv2.circle(image, (845, 668), 15, (170, 170, 170), -1)
    cv2.circle(image, (790, 668), 11, (170, 170, 170), -1)
    image[659:674, 387:620:2] = 132
    view = auction.inspect_frame(image, vertical_scale=0.9)
    assert view.phase == "solo"
    assert view.field == "empty"
    assert view.composer is not None

