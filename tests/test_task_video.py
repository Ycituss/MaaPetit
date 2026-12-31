"""Controller-cache video tests. No running client, game or desktop access."""
from contextlib import closing
from io import BytesIO
import json
import mmap
from queue import Queue
import threading
from unittest.mock import Mock, call

import cv2
import numpy as np

from obsyc.agent import task_video as video, video_annotations as annotations, video_caption as caption


def packet(elapsed, *, record=True, preview=False, step=1):
    header = {
        "width": 320, "height": 180, "step": step, "elapsed": elapsed,
        "settings": {"record": record, "preview": preview, "minutes": 1, "clips": 5},
    }
    return (json.dumps(header) + "\n").encode() + bytes([200]) * (320 * 180 * 3)


def test_preview_without_recording_has_no_output(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(video.Preview, "show", lambda _, image: shown.append(image))
    video.run(BytesIO(packet(0, preview=True, record=False)), tmp_path)
    assert len(shown) == 1
    assert not list(tmp_path.iterdir())
    assert np.all(shown[0][-4:, -42:] == (31, 22, 10))


def test_pin_is_left_of_the_native_minimize_button_at_each_dpi():
    for dpi in [96, 120, 144, 192]:
        bar = caption._TitleBar()
        button = bar.buttons[2]
        width, height = round(46 * dpi / 96), round(30 * dpi / 96)
        bar.rect.left = -1200
        button.left, button.top, button.right, button.bottom = -310, 14, -310 + width, 14 + height
        assert caption._pin_bounds(bar) == (-310 - width, 14, -310, 14 + height)
        bar.rect.left = -310
        assert caption._pin_bounds(bar) is None
    assert caption._pin_bounds(caption._TitleBar()) is None


def test_pin_only_toggles_on_a_complete_caption_click():
    pin = caption.CaptionPin.__new__(caption.CaptionPin)
    pin.user, pin.owner, pin.layer = Mock(), 1234, 5678
    pin.pinned = pin.pressed = pin.hover = False
    pin.bounds = (-110, 10, -50, 50)
    pin._capture, pin._release, pin._paint = Mock(), Mock(), Mock()
    pin._style = Mock(side_effect=[8, 0, 0])

    def to_screen(hwnd, point):
        point._obj.x -= 600
        point._obj.y += 50
        return True

    def pack(x, y):
        return (x & 65535) | ((y & 65535) << 16)

    pin._to_screen = to_screen
    down, up = pack(-80, 30), pack(520, -20)
    assert not pin._mouse(0xA1, 8, pack(-40, 30))  # native minimize
    assert not pin._mouse(0xA1, 2, pack(-120, 30))  # native drag
    assert pin._mouse(0xA1, 2, down)
    assert pin._mouse(0x202, 0, pack(520, 2))  # dragged into the image
    assert pin._mouse(0xA1, 2, down)
    pin._mouse(0x215, 0, 0)  # lost capture
    assert not pin._mouse(0x202, 0, up)
    pin.user.SetWindowPos.assert_not_called()
    for requested, actual in [(-1, True), (-2, False), (-1, False)]:
        assert pin._mouse(0xA1, 2, down) and pin._mouse(0x202, 0, up)
        # On failure the glyph and layer must follow the real owner style.
        assert pin.pinned is actual
        assert pin.user.SetWindowPos.call_args_list[-2:] == [
            call(pin.owner, requested, 0, 0, 0, 0, 0x213),
            call(pin.layer, -1 if actual else -2, 0, 0, 0, 0, 0x213),
        ]


def test_preview_uses_physical_pixels_and_the_entire_image_remains_clear():
    source = np.full((720, 1280, 3), 128, np.uint8)
    for dpi, size in [(96, (560, 315)), (120, (700, 394)), (144, (840, 473)), (192, (1120, 630))]:
        assert video._initial_size(dpi) == size
        width, height = size
        image = video._preview_surface(source, width, height)
        assert image.shape == (height, width, 3)
        assert np.all(image[:-1] == 128)
        assert np.all(source == 128)


def test_idle_and_first_frame_have_different_messages(monkeypatch):
    monkeypatch.setenv("OBSYC_VIDEO_LANGUAGE", "zh-CN")
    assert video._empty_label(video.Waiting.IDLE)[0] == "当前任务未开始"
    assert video._empty_label(video.Waiting.FIRST_FRAME)[0] == "等待任务画面"
    image = video._preview_surface(video.Waiting.IDLE, 840, 473)
    assert image.shape == (473, 840, 3)
    assert image[250:310].max() > 180


def test_idle_preview_opens_before_any_frame_and_can_be_closed(tmp_path, monkeypatch, capsys):
    waiting = threading.Event()
    dismissed = threading.Event()
    control = {"channel": None, "previewId": 4, "settings": {"preview": True, "record": False, "clips": 5}}

    class IdleStream(BytesIO):
        def readline(self, size=-1):
            if self.tell():
                assert waiting.wait(3) and dismissed.wait(3)
            return super().readline(size)

    def show(view, image):
        assert image is video.Waiting.IDLE
        view.visible = True
        waiting.set()

    monkeypatch.setattr(annotations, "select_channel", lambda tag: None)
    monkeypatch.setattr(video.Preview, "show", show)
    monkeypatch.setattr(cv2, "waitKey", lambda _: 0)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 0)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: dismissed.set())
    video.run(IdleStream(json.dumps(control).encode() + b"\n"), tmp_path)
    assert capsys.readouterr().out.splitlines() == ["preview-closed:4"]
    assert not list(tmp_path.iterdir())


def test_one_window_returns_to_idle_and_excludes_waiting_images_from_clips(tmp_path, monkeypatch):
    channels, windows, shown = [], [], []

    def show(view, image):
        if not view.visible:
            windows.append(view)
            view.visible = True
        shown.append(image if isinstance(image, video.Waiting) else None)

    def control(channel):
        data = {"channel": channel, "settings": {"preview": True, "record": bool(channel), "clips": 5}}
        return json.dumps(data).encode() + b"\n"

    monkeypatch.setattr(annotations, "select_channel", channels.append)
    monkeypatch.setattr(video.Preview, "show", show)
    monkeypatch.setattr(video.Preview, "pump", lambda _: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: None)
    source = control(None)
    for channel in ["one", "two"]:
        source += control(channel) + packet(0, preview=True) + control(None)
    video.run(BytesIO(source), tmp_path)
    assert channels == [None, "one", None, "two", None]
    assert len(windows) == 1
    assert shown == [video.Waiting.IDLE] + [video.Waiting.FIRST_FRAME, None, video.Waiting.IDLE] * 2
    logs = list(tmp_path.glob("*.jsonl"))
    assert len(logs) == 2 and len(list(tmp_path.glob("*.mp4"))) == 2
    assert all(len(path.read_text().splitlines()) == 1 for path in logs)


def test_busy_preview_keeps_waiting_event_but_replaces_stale_frames(tmp_path, monkeypatch):
    shown = []

    class BusyPreview(Queue):
        def put(self, item, block=True, timeout=None):
            # Let the UI consume only when the reader would otherwise block.
            if block and self.full():
                shown.append(self.get_nowait())
            super().put(item, block, timeout)

    monkeypatch.setattr(annotations, "select_channel", lambda _: None)
    monkeypatch.setattr(video, "render", lambda frame, step, elapsed, marks: step)
    control = {"channel": "one", "settings": {"preview": True, "record": False, "clips": 5}}
    source = json.dumps(control).encode() + b"\n"
    source += packet(0, preview=True, record=False, step=1)
    source += packet(0.2, preview=True, record=False, step=2)
    frames = BusyPreview(maxsize=1)
    video._read(BytesIO(source), tmp_path, frames, Mock())
    assert shown == [(0, video.Waiting.FIRST_FRAME), (0, 2)]
    assert frames.get_nowait() is None


def test_window_close_notifies_once_keeps_recording_and_allows_reopen(tmp_path, monkeypatch, capsys):
    def dismiss(preview, image):
        preview.dismissed = True

    monkeypatch.setattr(video.Preview, "show", dismiss)
    first = packet(0, preview=True) + packet(0.2, preview=True)
    reopened = packet(0.4, preview=True).replace(b'{"width"', b'{"previewId":1,"width"', 1)
    video.run(BytesIO(first + reopened), tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("recording-saved:5") == 1
    assert [line for line in lines if line.startswith("preview-closed:")] == [
        "preview-closed:0", "preview-closed:1",
    ]
    notes, = tmp_path.glob("*.jsonl")
    assert len(notes.read_text().splitlines()) == 3


def test_preview_can_close_while_input_is_blocked(tmp_path, monkeypatch, capsys):
    closed = threading.Event()
    ticks = []
    ui = threading.get_ident()

    class IdleStream(BytesIO):
        def readline(self, size=-1):
            if self.tell():
                assert closed.wait(3), "the window never processed its close message"
            return super().readline(size)

    def pump(delay):
        assert threading.get_ident() == ui
        ticks.append(delay)

    monkeypatch.setattr(video.Preview, "show", lambda view, _: setattr(view, "visible", True))
    monkeypatch.setattr(cv2, "waitKey", pump)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1 if len(ticks) < 3 else 0)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: closed.set())
    video.run(IdleStream(packet(0, preview=True, record=False)), tmp_path)
    assert len(ticks) == 3
    assert capsys.readouterr().out.splitlines() == ["preview-closed:0"]


def test_record_off_exports_in_place_while_the_same_preview_keeps_rendering(tmp_path, monkeypatch, capsys):
    opened = threading.Event()
    advanced = threading.Event()
    windows = []
    exported = []
    control = json.dumps({"settings": {"preview": True, "record": False, "clips": 4}}).encode() + b"\n"

    class Source(BytesIO):
        def readline(self, size=-1):
            line = super().readline(size)
            if line == control:
                assert opened.wait(3)
            return line

    def show(view, _):
        if not view.visible:
            windows.append(view)
            view.visible = True
            opened.set()
        else:
            advanced.set()

    def export(db, _):
        assert advanced.wait(3), "export blocked preview refresh"
        exported.append(db.execute("SELECT count(*) FROM frames").fetchone()[0])

    monkeypatch.setattr(video.Preview, "show", show)
    monkeypatch.setattr(video.Preview, "pump", lambda _: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: None)
    monkeypatch.setattr(video, "export", export)
    source = packet(0, preview=True) + control + packet(0.3, preview=True, record=False)
    video.run(Source(source), tmp_path)
    assert len(windows) == 1 and exported == [1]
    assert capsys.readouterr().out.splitlines() == ["recording-saved:4"]


def test_panel_and_hud_clicks_publish_normalized_capture_coordinates(monkeypatch):
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.game_view import DisplayProfile, require_game_frame

    viewport = require_game_frame(np.full((1440, 3440, 3), 60, np.uint8), DisplayProfile.ULTRAWIDE)
    runtime = Runtime.__new__(Runtime)
    monkeypatch.setattr(runtime, "_input_viewport", lambda: viewport)
    monkeypatch.setattr(runtime, "_foreground_guard", lambda: None)
    monkeypatch.setattr(runtime, "_use_background_input", lambda: False)
    controller = Mock()
    monkeypatch.setattr(runtime, "controller", controller, raising=False)
    publish = Mock()
    monkeypatch.setattr(annotations, "publish", publish)
    for click in (runtime.click_panel, runtime.click_hud):
        assert click(368, 128, post_delay=0)
        publish.assert_called_with("click", [viewport.to_reference(*controller.post_click.call_args.args)])
    controller.post_click.return_value.wait.return_value.succeeded = False
    assert not runtime.click_hud(368, 128, post_delay=0)
    assert publish.call_count == 2


def test_eof_finalizes_decodable_tail_with_aligned_metadata(tmp_path):
    # A partial last frame must not lose the rest on cancellation.
    source = packet(0) + packet(60, step=2) + packet(60.5, step=3) + packet(61)[:-1]
    video.run(BytesIO(source), tmp_path)
    movie, = tmp_path.glob("*.mp4")
    assert movie.name.startswith("task-") and ".partial" not in movie.name
    log = movie.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    assert [(r["step"], r["frame"]) for r in map(json.loads, log)] == [(2, 0), (3, 3)]
    player = cv2.VideoCapture(str(movie))
    try:
        assert player.get(cv2.CAP_PROP_FRAME_COUNT) == 4
        ok, frame = player.read()
        assert ok and frame.shape == (540, 960, 3)
        assert frame[-6:, -48:].max() < 45
        assert frame[100, 100].min() > 170
    finally:
        player.release()


def test_smaller_window_trims_old_samples_and_replaces_duplicate_ticks():
    image = np.zeros((18, 32, 3), np.uint8)
    with closing(video.new_buffer()) as db:
        for tick in (0, 1, 2, 360, 361):
            video.append(db, image, tick, 5, {})
        video.append(db, image, 361, 1, {})
        assert db.execute("SELECT tick FROM frames ORDER BY tick").fetchall() == [(2,), (360,), (361,)]


def test_annotations_expire_independently_and_idle_publish_is_lazy(monkeypatch):
    now = 100.0
    monkeypatch.setattr(annotations.time, "monotonic", lambda: now)
    with mmap.mmap(-1, 2048) as shared:
        monkeypatch.setattr(annotations, "_channel", lambda: shared)
        annotations.publish("click", ((1 / 0, 0) for _ in range(1)))
        assert annotations.snapshot() == {}
        annotations.publish("boxes", [(2, 3, 8, 9)])
        now += 0.4
        annotations.publish("path", [(10, 20), (30, 40)])
        assert annotations.snapshot()["boxes"] == [(2, 3, 8, 9)]
        now += 0.2
        assert annotations.snapshot() == {"path": [(10, 20), (30, 40)]}
        now += 1
        assert not annotations.snapshot()


def test_marker_layer_is_visible_on_normalized_frame_and_does_not_mutate_source():
    frame = np.full((800, 1280, 3), 200, np.uint8)
    frame[:40] = frame[-40:] = 0
    source = frame.copy()
    image = video.render(frame, 1, 3, {"boxes": [(100, 200, 90, 50)], "click": [(300, 300)]})
    assert image.shape == (720, 1280, 3)
    assert image[200, 120, 2] > image[200, 120, 0]
    assert np.all(image[-4:, -40:] == (31, 22, 10))
    assert np.array_equal(source, frame)


def test_held_keys_are_published_named_and_cleared(monkeypatch):
    from types import SimpleNamespace

    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.game_keys import DEFAULTS, key_label, parse_key

    for value, _ in DEFAULTS.values():
        binding = parse_key(value)
        assert parse_key(key_label(binding.kind, binding.code)) == binding
    runtime = Runtime.__new__(Runtime)
    adapter = SimpleNamespace(held={160, 87}, buttons={1})
    monkeypatch.setattr(runtime, "_input", adapter, raising=False)
    assert list(runtime._held_inputs()) == [(0, 87), (0, 160), (1, 1)]
    monkeypatch.setattr(annotations.time, "monotonic", lambda: 100.0)
    with mmap.mmap(-1, 2048) as shared:
        monkeypatch.setattr(annotations, "_channel", lambda: shared)
        annotations.snapshot()  # a viewer is listening
        annotations.publish("keys", runtime._held_inputs())
        marks = annotations.snapshot()
        assert marks == {"keys": [(0, 87), (0, 160), (1, 1)]}
        adapter.held.clear()
        adapter.buttons.clear()
        annotations.publish("keys", runtime._held_inputs())
        assert annotations.snapshot() == {}
    frame = np.full((720, 1280, 3), 200, np.uint8)
    bar = (slice(684, 718), slice(900, 1262))
    assert np.all(video.render(frame, 1, 3, {})[bar] == (31, 22, 10))
    assert np.any(video.render(frame, 1, 3, marks)[bar] != (31, 22, 10))
