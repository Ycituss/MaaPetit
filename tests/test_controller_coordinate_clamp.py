"""Tests for capture-frame coordinate clamping in `swipe_controller` and `scroll_controller`."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from obsyc.agent.action.assist.hands import Hands
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import DisplayProfile, GameViewport
from obsyc.agent.img_types import Frame
from obsyc.agent.mac import pointer, window as mac_window
from obsyc.agent.mac.controller import MacController
from obsyc.agent.mac.input import MacForegroundInput
from obsyc.agent.navigation.controller import (
    ForegroundInput,
    LinuxForegroundInput,
    scroll_controller,
    swipe_controller,
)
from tests.test_cursor_bounds import _FakeWin32User32, _make_win32_adapter


class _DoneJob:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self) -> _DoneJob:
        return self


class _RecordingController:
    def __init__(
        self,
        *,
        frame_size: tuple[int, int] | None = None,
        cached_image: Frame | None = None,
        cached_image_error: Exception | None = None,
    ) -> None:
        self.info: dict[str, object] = {"type": "linux"}
        self.connected = True
        if frame_size is not None:
            self.frame_size = frame_size
        self._cached_image = cached_image
        self._cached_image_error = cached_image_error
        self.cached_image_reads = 0
        self.events: list[tuple[object, ...]] = []

    @property
    def cached_image(self) -> Frame | None:
        self.cached_image_reads += 1
        if self._cached_image_error is not None:
            raise self._cached_image_error
        return self._cached_image

    def post_screencap(self) -> _DoneJob:
        return _DoneJob(True)

    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("click", x, y, contact))
        return _DoneJob(True)

    def post_click_key(self, key: int) -> _DoneJob:
        self.events.append(("click_key", key))
        return _DoneJob(True)

    def post_key_down(self, key: int) -> _DoneJob:
        self.events.append(("key_down", key))
        return _DoneJob(True)

    def post_key_up(self, key: int) -> _DoneJob:
        self.events.append(("key_up", key))
        return _DoneJob(True)

    def post_swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: int,
        contact: int = 0,
        pressure: int = 1,
    ) -> _DoneJob:
        del pressure
        self.events.append(("swipe", x1, y1, x2, y2, duration, contact))
        return _DoneJob(True)

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("touch_move", x, y, contact))
        return _DoneJob(True)

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _DoneJob:
        del pressure
        self.events.append(("touch_down", x, y, contact))
        return _DoneJob(True)

    def post_touch_up(self, contact: int = 0) -> _DoneJob:
        self.events.append(("touch_up", contact))
        return _DoneJob(True)

    def post_scroll(self, dx: int, dy: int) -> _DoneJob:
        self.events.append(("scroll", dx, dy))
        return _DoneJob(True)

    def post_relative_move(self, dx: int, dy: int) -> _DoneJob:
        self.events.append(("relative_move", dx, dy))
        return _DoneJob(True)


def _fast_clock():
    now = [0.0]

    def _now() -> float:
        return now[0]

    def _sleep(sec: float) -> bool:
        now[0] += max(1e-4, float(sec))
        return True

    return _now, _sleep


@pytest.mark.parametrize(
    ("frame_size", "begin", "end", "expected_begin", "expected_end"),
    [
        # 16:9 standard reference (unchanged behavior)
        ((1280, 720), (1100, 620), (1279, 719), (1100, 620), (1279, 719)),
        # 21:9 ultrawide (1720x720 scaled capture for 3440x1440 window)
        ((1720, 720), (1550, 520), (1550, 180), (1550, 520), (1550, 180)),
        # 21:9 native unscaled capture (3440x1440)
        ((3440, 1440), (3100, 1120), (3100, 360), (3100, 1120), (3100, 360)),
        # 32:9 super-ultrawide (2560x720)
        ((2560, 720), (2200, 480), (2559, 160), (2200, 480), (2559, 160)),
        # 16:10 taller capture (1280x800)
        ((1280, 800), (640, 780), (640, 750), (640, 780), (640, 750)),
    ],
)
def test_swipe_controller_preserves_in_bounds_coords_across_aspect_ratios(
    frame_size: tuple[int, int],
    begin: tuple[int, int],
    end: tuple[int, int],
    expected_begin: tuple[int, int],
    expected_end: tuple[int, int],
) -> None:
    # Fast post_swipe path (end_hold_ms=0)
    ctrl_fast = _RecordingController()
    assert swipe_controller(
        ctrl_fast,
        begin,
        end,
        duration_ms=160,
        end_hold_ms=0,
        frame_size=frame_size,
    )
    assert ctrl_fast.events == [("swipe", *expected_begin, *expected_end, 160, 0)]
    assert ctrl_fast.cached_image_reads == 0

    # Inertia-free ease-out + end-hold path (end_hold_ms > 0)
    ctrl_hold = _RecordingController()
    now_fn, sleep_fn = _fast_clock()
    assert swipe_controller(
        ctrl_hold,
        begin,
        end,
        duration_ms=140,
        end_hold_ms=120,
        frame_size=frame_size,
        now_fn=now_fn,
        sleep_fn=sleep_fn,
    )
    moves = [(ev[1], ev[2]) for ev in ctrl_hold.events if ev[0] == "touch_move"]
    downs = [(ev[1], ev[2]) for ev in ctrl_hold.events if ev[0] == "touch_down"]
    assert moves[0] == expected_begin
    assert downs == [expected_begin]
    assert moves[-1] == expected_end
    assert ctrl_hold.events[-1] == ("touch_up", 0)
    assert ctrl_hold.cached_image_reads == 0


@pytest.mark.parametrize(
    ("frame_size", "point", "expected"),
    [
        ((1280, 720), (1200, 680), (1200, 680)),
        ((1720, 720), (1550, 360), (1550, 360)),
        ((3440, 1440), (3100, 1080), (3100, 1080)),
        ((2560, 720), (2400, 360), (2400, 360)),
        ((1280, 800), (640, 775), (640, 775)),
    ],
)
def test_scroll_controller_preserves_in_bounds_coords_across_aspect_ratios(
    frame_size: tuple[int, int],
    point: tuple[int, int],
    expected: tuple[int, int],
) -> None:
    ctrl = _RecordingController()
    assert scroll_controller(
        ctrl,
        point[0],
        point[1],
        0,
        -120,
        steps=2,
        frame_size=frame_size,
        sleep_fn=lambda _s: True,
    )
    assert ctrl.events == [
        ("touch_move", expected[0], expected[1], 0),
        ("scroll", 0, -120),
        ("scroll", 0, -120),
    ]
    assert ctrl.cached_image_reads == 0


@pytest.mark.parametrize(
    "frame_size",
    [(1280, 720), (1720, 720), (2560, 720), (1280, 800), (3440, 1440)],
)
def test_swipe_and_scroll_clamp_negative_and_oversized_coords_to_frame_bounds(
    frame_size: tuple[int, int],
) -> None:
    max_x, max_y = frame_size[0] - 1, frame_size[1] - 1

    ctrl = _RecordingController()
    assert swipe_controller(
        ctrl,
        (-40, -15),
        (frame_size[0] + 500, frame_size[1] + 300),
        duration_ms=160,
        end_hold_ms=0,
        frame_size=frame_size,
    )
    assert ctrl.events == [("swipe", 0, 0, max_x, max_y, 160, 0)]

    ctrl.events.clear()
    assert scroll_controller(
        ctrl,
        -10,
        -20,
        0,
        -120,
        frame_size=frame_size,
        sleep_fn=lambda _s: True,
    )
    assert ctrl.events[0] == ("touch_move", 0, 0, 0)

    ctrl.events.clear()
    assert scroll_controller(
        ctrl,
        frame_size[0] + 999,
        frame_size[1] + 999,
        0,
        -120,
        frame_size=frame_size,
        sleep_fn=lambda _s: True,
    )
    assert ctrl.events[0] == ("touch_move", max_x, max_y, 0)


def test_frame_bounds_fallback_priority_and_safe_defaults() -> None:
    # 1. Uses controller.frame_size when explicit frame_size is omitted without reading cached_image.
    ctrl_with_attr = _RecordingController(
        frame_size=(1720, 720),
        cached_image_error=AssertionError("cached_image must not be read when controller.frame_size is set"),
    )
    assert scroll_controller(ctrl_with_attr, 1550, 360, 0, -120, sleep_fn=lambda _s: True)
    assert ctrl_with_attr.events[0] == ("touch_move", 1550, 360, 0)
    assert ctrl_with_attr.cached_image_reads == 0

    # 2. Infers from controller.cached_image.shape when frame_size and controller.frame_size are absent.
    ctrl_with_img = _RecordingController(cached_image=np.zeros((800, 1720, 3), dtype=np.uint8))
    assert swipe_controller(ctrl_with_img, (1550, 770), (1600, 790), end_hold_ms=0)
    assert ctrl_with_img.events == [("swipe", 1550, 770, 1600, 790, 160, 0)]

    # 3. Falls back safely to (1279, 719) when cached_image raises, is empty, or frame_size is invalid.
    for ctrl in (
        _RecordingController(cached_image_error=RuntimeError("no cached image")),
        _RecordingController(cached_image=np.empty((0, 0, 3), dtype=np.uint8)),
        _RecordingController(),
    ):
        assert swipe_controller(ctrl, (1550, 800), (1600, 900), end_hold_ms=0)
        assert ctrl.events == [("swipe", 1279, 719, 1279, 719, 160, 0)]

    ctrl_invalid_arg = _RecordingController()
    assert scroll_controller(
        ctrl_invalid_arg,
        1550,
        800,
        0,
        -120,
        frame_size=(0, 720),
        sleep_fn=lambda _s: True,
    )
    assert ctrl_invalid_arg.events[0] == ("touch_move", 1279, 719, 0)

    # Boolean dimensions must not be mistaken for 1x1 frame_size.
    ctrl_bool = _RecordingController()
    assert scroll_controller(
        ctrl_bool,
        640,
        360,
        0,
        -120,
        frame_size=(True, True),  # type: ignore[arg-type]
        sleep_fn=lambda _s: True,
    )
    assert ctrl_bool.events[0] == ("touch_move", 640, 360, 0)


class _FakeForegroundAdapter(ForegroundInput):
    def __init__(self, *, focused: bool = True) -> None:
        self.supports_background_window_messages = False
        self._focused = focused

    def foreground(self) -> bool:
        return self._focused

    def poll_input_focus(self) -> bool:
        return self._focused

    def force_release_mouse(self, button: int = 0) -> None:
        del button


def _make_runtime(capture: Frame, profile: DisplayProfile) -> tuple[Runtime, _RecordingController]:
    ctrl = _RecordingController(cached_image=capture)
    context = SimpleNamespace(
        get_node_data=lambda _name: {},
        tasker=SimpleNamespace(controller=ctrl, stopping=False),
    )
    rt = Runtime(context)
    rt.display_profile = profile
    rt.allow_background = False
    rt._foreground_guard = lambda **_kw: None  # type: ignore[method-assign]
    rt.sleep = lambda seconds: None  # type: ignore[method-assign]
    rt._input = _FakeForegroundAdapter()
    return rt, ctrl


def test_runtime_foreground_swipe_and_scroll_map_ultrawide_and_16x10_without_truncation() -> None:
    # 21:9 scaled capture (1720x720 for 3440x1440 window): ref x=1153 -> capture x=1549 (> 1279).
    rt_21x9, ctrl_21x9 = _make_runtime(
        np.full((720, 1720, 3), 60, dtype=np.uint8),
        DisplayProfile.ULTRAWIDE,
    )
    rt_21x9.capture()
    assert rt_21x9.frame_viewport == GameViewport((1720, 720), 0, 720)
    expected_x = rt_21x9.frame_viewport.to_capture(1153, 360)[0]
    assert expected_x == 1549

    assert rt_21x9.swipe(1153, 520, 1153, 180, duration_ms=160, end_hold_ms=0, post_delay=0)
    assert ctrl_21x9.events[-1] == ("swipe", 1549, 520, 1549, 180, 160, 0)

    # Also verify inertia-free end_hold_ms > 0 path preserves right-side coordinates.
    ctrl_21x9.events.clear()
    now_fn, sleep_fn = _fast_clock()
    with (
        mock.patch("obsyc.agent.navigation.controller.wall_time.monotonic", new=now_fn),
        mock.patch("obsyc.agent.navigation.controller.wall_time.sleep", new=sleep_fn),
    ):
        assert rt_21x9.swipe(1153, 520, 1153, 180, duration_ms=120, end_hold_ms=100, post_delay=0)
    moves = [(ev[1], ev[2]) for ev in ctrl_21x9.events if ev[0] == "touch_move"]
    downs = [(ev[1], ev[2]) for ev in ctrl_21x9.events if ev[0] == "touch_down"]
    assert moves[0] == (1549, 520)
    assert downs == [(1549, 520)]
    assert moves[-1] == (1549, 180)
    assert ctrl_21x9.events[-1] == ("touch_up", 0)

    ctrl_21x9.events.clear()
    with mock.patch("obsyc.agent.navigation.controller.wall_time.sleep", return_value=None):
        assert rt_21x9.scroll(1153, 360, dy=-120, steps=2, step_interval=0.0, post_delay=0)
    assert ctrl_21x9.events == [
        ("touch_move", 1549, 360, 0),
        ("scroll", 0, -120),
        ("scroll", 0, -120),
    ]

    # 21:9 native unscaled capture (3440x1440): both x and y exceed 1279x719.
    rt_native, ctrl_native = _make_runtime(
        np.full((1440, 3440, 3), 60, dtype=np.uint8),
        DisplayProfile.ULTRAWIDE,
    )
    rt_native.capture()
    assert rt_native.frame_viewport == GameViewport((3440, 1440), 0, 1440)
    assert rt_native.swipe(1153, 500, 1153, 200, duration_ms=160, end_hold_ms=0, post_delay=0)
    assert ctrl_native.events[-1] == ("swipe", 3099, 1000, 3099, 400, 160, 0)

    # 16:10 letterboxed 1280x800 capture: ref y=700 -> capture y=740 (> 719).
    capture_16x10 = np.zeros((800, 1280, 3), dtype=np.uint8)
    capture_16x10[40:760, :] = 60
    rt_16x10, ctrl_16x10 = _make_runtime(capture_16x10, DisplayProfile.FULLSCREEN)
    rt_16x10.capture()
    assert rt_16x10.frame_viewport == GameViewport((1280, 800), 40, 720)
    assert rt_16x10.frame_viewport.to_capture(640, 700) == (640, 740)

    assert rt_16x10.swipe(640, 700, 640, 680, duration_ms=160, end_hold_ms=0, post_delay=0)
    assert ctrl_16x10.events[-1] == ("swipe", 640, 740, 640, 720, 160, 0)

    ctrl_16x10.events.clear()
    with mock.patch("obsyc.agent.navigation.controller.wall_time.sleep", return_value=None):
        assert rt_16x10.scroll(640, 700, dy=-120, steps=1, step_interval=0.0, post_delay=0)
    assert ctrl_16x10.events[0] == ("touch_move", 640, 740, 0)


def test_assist_swipe_and_scroll_preserve_ultrawide_and_16x10_coords() -> None:
    capture = np.full((720, 1720, 3), 60, dtype=np.uint8)
    ctrl = _RecordingController(cached_image=capture)
    context = SimpleNamespace(
        get_node_data=lambda _name: {},
        tasker=SimpleNamespace(controller=ctrl, stopping=False),
    )
    assist = Hands(context)
    assist.display_profile = DisplayProfile.ULTRAWIDE
    assert assist.take_picture() is not None
    assist.pause = lambda seconds: True  # type: ignore[method-assign]
    adapter = _FakeForegroundAdapter()
    assist._foreground_input = lambda: adapter  # type: ignore[method-assign]

    assert assist.page_swipe(1153, 520, 1153, 180, duration_ms=160, delay=0, end_hold_ms=0)
    assert ctrl.events[-1] == ("swipe", 1549, 520, 1549, 180, 160, 0)

    ctrl.events.clear()
    assert assist.page_scroll(1153, 360, dy=-120, steps=2, delay=0)
    assert ctrl.events == [
        ("touch_move", 1549, 360, 0),
        ("scroll", 0, -120),
        ("scroll", 0, -120),
    ]

    # 16:10 letterboxed 1280x800 capture: ref y=700 -> capture y=740 (> 719).
    capture_16x10 = np.zeros((800, 1280, 3), dtype=np.uint8)
    capture_16x10[40:760, :] = 60
    ctrl_16x10 = _RecordingController(cached_image=capture_16x10)
    assist_16x10 = Hands(
        SimpleNamespace(
            get_node_data=lambda _name: {},
            tasker=SimpleNamespace(controller=ctrl_16x10, stopping=False),
        )
    )
    assist_16x10.display_profile = DisplayProfile.FULLSCREEN
    assert assist_16x10.take_picture() is not None
    assist_16x10.pause = lambda seconds: True  # type: ignore[method-assign]
    assist_16x10._foreground_input = lambda: adapter  # type: ignore[method-assign]
    assert assist_16x10.page_swipe(640, 700, 640, 680, duration_ms=160, delay=0, end_hold_ms=0)
    assert ctrl_16x10.events[-1] == ("swipe", 640, 740, 640, 720, 160, 0)
    ctrl_16x10.events.clear()
    assert assist_16x10.page_scroll(640, 700, dy=-120, steps=1, delay=0)
    assert ctrl_16x10.events[0] == ("touch_move", 640, 740, 0)


def test_win32_window_point_coords_maps_ultrawide_right_side_to_client_and_screen() -> None:
    u32 = _FakeWin32User32(
        client_origin=(100, 40),
        client_size=(3440, 1440),
        monitor_rect=(0, 0, 3840, 1600),
        work_rect=(0, 0, 3840, 1560),
    )
    adapter = _make_win32_adapter(u32)

    coords = adapter._window_point_coords(1550, 360, ref_size=(1720, 720), check_work_area=True)
    assert coords is not None
    _lparam, screen_x, screen_y, client_x, client_y = coords
    assert (client_x, client_y) == (3100, 720)
    assert (screen_x, screen_y) == (3200, 760)
    assert adapter._window_point_coords(640, 360, ref_size=(0, 720)) is None


def test_linux_foreground_input_forwards_ref_size_for_ultrawide_and_16x10() -> None:
    ctrl = _RecordingController()
    adapter = object.__new__(LinuxForegroundInput)
    adapter.controller = ctrl
    adapter.stopped = lambda: False
    adapter.ready = lambda: True

    assert adapter.swipe_window_pos((1550, 520), (1550, 180), duration_ms=160, ref_size=(1720, 720))
    assert ctrl.events[-1] == ("swipe", 1550, 520, 1550, 180, 160, 0)

    ctrl.events.clear()
    with mock.patch("obsyc.agent.navigation.controller.wall_time.sleep", return_value=None):
        assert adapter.scroll_window_pos(640, 775, 0, -120, steps=1, step_interval=0.0, ref_size=(1280, 800))
    assert ctrl.events == [("touch_move", 640, 775, 0), ("scroll", 0, -120)]


def test_mac_foreground_input_swipe_and_scroll_preserve_retina_ultrawide_coords() -> None:
    identity = {
        "kCGWindowNumber": 42,
        "kCGWindowOwnerPID": 123,
        "kCGWindowName": "星布谷地",
        "kCGWindowIsOnscreen": True,
    }
    moves: list[tuple[float, float]] = []
    scrolls: list[tuple[int, int]] = []
    inner = SimpleNamespace(info={"type": "macos", "window_id": 42})

    with (
        mock.patch.object(mac_window, "window_info", return_value=identity),
        mock.patch.object(mac_window, "foreground", return_value=True),
        mock.patch.object(mac_window, "on_screen", return_value=True),
        mock.patch.object(mac_window, "bounds", return_value=(0, 0, 1720, 720)),
        mock.patch.object(pointer, "move", side_effect=lambda x, y, **_kw: moves.append((x, y)) or True),
        mock.patch.object(pointer, "button", return_value=True),
        mock.patch.object(pointer, "scroll", side_effect=lambda dx, dy: scrolls.append((dx, dy)) or True),
        mock.patch("obsyc.agent.navigation.controller.wall_time.sleep", return_value=None),
        mock.patch("obsyc.agent.mac.controller.time.monotonic", side_effect=[0.0, 1.0]),
    ):
        mac_ctrl = MacController(inner)
        mac_ctrl.frame_size = (3440, 1440)
        mac_input = MacForegroundInput(mac_ctrl, lambda: False)

        # Right-side 21:9 Retina coordinate (3100, 1080) -> global point (1550.0, 540.0), not clamped to (1279, 719).
        assert mac_input.scroll_window_pos(3100, 1080, 0, -120, ref_size=(3440, 1440))
        assert moves[-1] == pytest.approx((1550.0, 540.0))
        assert scrolls == [(0, -120)]

        moves.clear()
        assert mac_input.swipe_window_pos((3100, 1080), (3100, 360), duration_ms=160, ref_size=(3440, 1440))
        assert moves[0] == pytest.approx((1550.0, 540.0))
        assert moves[-1] == pytest.approx((1550.0, 180.0))
