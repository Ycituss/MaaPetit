"""Reading the account while the app's own UID cover hides it in the picture."""
import ctypes
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from obsyc.agent import stats_accounts, uid_cover
from obsyc.agent.action import glenn_food
from obsyc.agent.action.tree_chopping_orchard import Controller
from obsyc.agent.game_view import parse_game_frame
from obsyc.agent.glenn_food_view import ShopView
from obsyc.agent.stats_accounts import detect_account_key, uncovered_frame
from obsyc.agent.task_control import TaskStopped

ROOT = Path(__file__).resolve().parents[1]
FRAME_POOL, DXGI_WINDOW, SCREEN_DC = 2, 8, 32
SCENE, COVER, UID = 120, 60, 255
# 16:9, 16:10 and 21:9 windows, at and above the reference size.
WINDOWS = [(1280, 720), (1920, 1080), (1280, 800), (1920, 1200), (2560, 1080), (3440, 1440)]


def window(width, height, uid):
    """A game window whose bottom right corner, where the game writes the UID, has the value ``uid``."""
    picture = np.full((height, width, 3), SCENE, np.uint8)
    scale = min(width / 1280, height / 720)
    picture[height - round(15 * scale):, width - round(140 * scale):] = uid
    return picture


class Reader:
    """A runtime that takes its pictures as the real one does and reads the made-up UID only where
    the area it is given holds all of it."""

    context = None
    stopped = False

    def __init__(self, screen, method=DXGI_WINDOW, text="UID: 102337275"):
        self.controller = SimpleNamespace(info={"type": "win32", "hwnd": 42, "screencap_method": method})
        self.screen, self.text = screen, text
        self.reads = 0

    def capture(self):
        self.viewport, content = parse_game_frame(self.screen)
        self.capture_vertical_scale = self.viewport.vertical_scale
        self.capture_horizontal_scale = self.viewport.horizontal_scale
        return self.viewport.normalize(content)

    def sleep(self, seconds):
        del seconds

    def ocr(self, *, roi, frame, **_):
        self.reads += 1
        x, y, w, h = roi
        inside, everywhere = (np.count_nonzero(part > 200) for part in (frame[y:y + h, x:x + w], frame))
        if not inside or inside < everywhere:
            return []
        return [SimpleNamespace(text=self.text, score=.99, box=(x, y, w, h))]


def behind(picture, shown=True):
    return patch.multiple(
        stats_accounts,
        cover_shown=MagicMock(return_value=shown),
        window_picture=MagicMock(return_value=picture),
    )


def test_the_cover_is_looked_up_by_the_class_the_client_registers():
    source = ROOT / "client/src-tauri/crates/obsyc-obsyc/src/commands/uid_mask.rs"
    assert re.findall(r'const CLASS: .*w!\("(\w+)"\)', source.read_text(encoding="utf-8")) == [uid_cover.COVER_CLASS]


@pytest.mark.parametrize("size", WINDOWS)
@pytest.mark.parametrize("method", [DXGI_WINDOW, SCREEN_DC])
def test_a_covered_uid_is_read_from_the_game_window(size, method, tmp_path):
    reader = Reader(window(*size, COVER), method)
    frame = reader.capture()
    before = frame.copy()
    with behind(window(*size, UID)):
        assert detect_account_key(reader, frame, root=tmp_path) == "CN:102337275"
        stats_accounts.window_picture.assert_called_once_with(42)
    assert reader.reads == 2
    assert (frame == before).all()  # The caller's own picture keeps the cover.


@pytest.mark.parametrize("size", WINDOWS)
def test_the_food_shop_checks_the_account_behind_the_cover(size):
    shop = ShopView(Reader(window(*size, COVER)))
    with behind(window(*size, UID)):
        assert glenn_food.shop_uid(shop) == "102337275"
    with behind(None), pytest.raises(glenn_food.Unreadable, match="UID"):
        glenn_food.shop_uid(shop)


@pytest.mark.parametrize("size", [size for size in WINDOWS if size[0] / size[1] < 1.8])
def test_the_orchard_checks_the_account_behind_the_cover(size):
    orchard = Controller.__new__(Controller)
    orchard.rt = Reader(window(*size, COVER))
    frame = orchard.rt.capture()
    with behind(window(*size, UID)):
        assert orchard.read_uid(frame) == "102337275"
        orchard.rt.text = "102337275"  # Still not enough without its label.
        assert orchard.read_uid(frame) is None
    with behind(window(*size, UID), shown=False):
        assert orchard.read_uid(frame) is None


def test_a_readable_uid_needs_no_second_picture(tmp_path):
    reader = Reader(window(1280, 720, UID))
    with behind(window(1280, 720, UID)):
        assert detect_account_key(reader, reader.capture(), root=tmp_path) == "CN:102337275"
        stats_accounts.window_picture.assert_not_called()
    assert reader.reads == 1


@pytest.mark.parametrize("info", [
    {"type": "win32", "hwnd": 42, "screencap_method": FRAME_POOL},
    {"type": "custom", "hwnd": 42, "screencap_method": FRAME_POOL},  # The HDR proxy around it.
    {"type": "win32", "hwnd": 42, "screencap_method": 16},  # PrintWindow
    {"type": "win32", "hwnd": 42, "screencap_method": 1},  # GDI
    {"type": "adb"},
    None,
])
def test_screenshots_without_the_cover_are_not_taken_twice(info, tmp_path):
    reader = Reader(window(1280, 720, SCENE))  # A menu that shows no UID.
    reader.controller.info = info
    with behind(window(1280, 720, UID)):
        assert detect_account_key(reader, reader.capture(), root=tmp_path) is None
        stats_accounts.cover_shown.assert_not_called()
        stats_accounts.window_picture.assert_not_called()
    assert reader.reads == 1


@pytest.mark.parametrize(("picture", "shown"), [
    (window(1280, 720, UID), False),  # Nothing covers the UID, it just cannot be read.
    (None, True),
    (np.zeros((1080, 1920, 3), np.uint8), True),  # The window was not drawn.
    (window(1000, 1000, UID), True),  # No layout the game is played in.
])
def test_the_account_stays_unknown_without_a_usable_picture(picture, shown, tmp_path):
    reader = Reader(window(1280, 720, COVER))
    with behind(picture, shown):
        assert uncovered_frame(reader) is None
        assert detect_account_key(reader, reader.capture(), root=tmp_path) is None
    assert reader.reads == 1


def test_a_failed_second_picture_only_leaves_the_account_unknown():
    orchard = Controller.__new__(Controller)
    orchard.rt = Reader(window(1280, 720, COVER))
    frame = orchard.rt.capture()
    with behind(None):
        stats_accounts.window_picture.side_effect = OSError("access violation")
        assert orchard.read_uid(frame) is None
        stats_accounts.window_picture.side_effect = TaskStopped("stopped")
        with pytest.raises(TaskStopped):
            orchard.read_uid(frame)


@pytest.mark.parametrize("failing", ["CreateCompatibleDC", "CreateDIBSection", "SelectObject", "PrintWindow"])
def test_a_refused_windows_call_gives_no_picture(failing, monkeypatch):
    pixels = ctypes.create_string_buffer(64 * 40 * 4)

    def client_area(_, area):
        area._obj.right, area._obj.bottom = 64, 40
        return True

    def bitmap(canvas, header, usage, address, *_):
        del canvas, header, usage
        address._obj.value = ctypes.addressof(pixels)
        return 2

    user, gdi = MagicMock(), MagicMock()
    user.IsHungAppWindow.return_value = False
    user.GetClientRect.side_effect = client_area
    gdi.CreateDIBSection.side_effect = bitmap
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(uid_cover, "_user32", lambda: user)
    monkeypatch.setattr(uid_cover, "_gdi32", lambda: gdi)
    assert uid_cover.window_picture(42) is not None
    call = getattr(user if failing == "PrintWindow" else gdi, failing)
    call.side_effect, call.return_value = None, None
    gdi.DeleteDC.reset_mock()
    gdi.DeleteObject.reset_mock()
    assert uid_cover.window_picture(42) is None
    assert gdi.DeleteDC.called == (failing != "CreateCompatibleDC")
    assert gdi.DeleteObject.called == (failing in ("SelectObject", "PrintWindow"))


@pytest.mark.skipif(sys.platform != "win32", reason="needs Windows windows")
def test_the_window_picture_leaves_out_the_window_on_top():
    from ctypes import c_int, windll, wintypes

    from obsyc.agent.recipe_hint_window import (
        api, configure_dpi, destroy, restore_dpi, service_messages, show_window, u,
    )

    create = api(
        u, "CreateWindowExW", wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.DWORD, c_int, c_int, c_int, c_int, wintypes.HWND, wintypes.HMENU,
        wintypes.HINSTANCE, wintypes.LPVOID,
    )
    quiet = 0x08000000 | 0x00000080 | 0x00000008  # Never activated, no taskbar button, topmost.
    previous_dpi = configure_dpi()
    windows = []
    try:
        for style in (0x6, 0x4):  # SS_WHITERECT below, SS_BLACKRECT on top.
            windows.append(create(quiet, "STATIC", "", 0x80000000 | style, 0, 0, 64, 40, None, None, None, None))
            show_window(windows[-1], 4)
        assert all(windows)
        visible = uid_cover._user32().IsWindowVisible
        # Over ssh Windows does not show the desktop itself, and so no window on it. Never skip in CI.
        if not visible(api(u, "GetDesktopWindow", wintypes.HWND)()) and "GITHUB_ACTIONS" not in os.environ:
            pytest.skip("needs a desktop that shows windows, which a session over ssh does not have")
        assert all(map(visible, windows))
        for _ in range(3):  # Let both paint themselves and reach the desktop.
            service_messages()
            windll.dwmapi.DwmFlush()
        picture = uid_cover.window_picture(windows[0])
        assert picture is not None and picture.shape == (40, 64, 3)
        assert (picture == 255).all()
    finally:
        for window in windows:
            destroy(window)
        restore_dpi(previous_dpi)
    assert uid_cover.window_picture(windows[0]) is None
