"""The progress callback must work without creating any real windows in tests."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from obsyc.agent.progress_overlay import progress_overlay


@pytest.mark.parametrize(("platform", "info"), [("linux", {"hwnd": 42}), ("win32", {}), ("win32", None)])
def test_without_window_progress_does_not_load_win32(monkeypatch, platform, info):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "obsyc.agent.recipe_hint_window", None)
    rt = SimpleNamespace(controller=SimpleNamespace(info=info))
    with progress_overlay(rt) as show:
        show("1/2")


def test_overlay_tracks_focus_and_restores_dpi_even_when_close_fails(monkeypatch):
    window = Mock()
    window.game_is_foreground.side_effect = [True, False]
    overlay = window.Overlay.return_value
    overlay.close.side_effect = OSError("close")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "obsyc.agent.recipe_hint_window", window)
    rt = SimpleNamespace(controller=SimpleNamespace(info={"hwnd": 42}))
    with pytest.raises(OSError, match="close"), progress_overlay(rt) as show:
        show("1/2")
        show("2/2")
    overlay.display.assert_called_once_with(42, "1/2")
    overlay.hide.assert_called_once()
    window.restore_dpi.assert_called_once_with(window.configure_dpi.return_value)
