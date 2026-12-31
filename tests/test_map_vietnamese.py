from unittest.mock import Mock

import numpy as np
import pytest

from obsyc.agent.navigation import beacon_nav, map_return, map_session


@pytest.mark.parametrize("label, roi", [
    (text, map_session.MAP_HEADER_ROI)
    for text in ("区域负荷", "Display Area Load", "エリア負荷表示", "Tải Trọng Khu Vực", "Tai Trong Khu Vuc", "Ti Trng Khu Vc")
] + [
    (text, map_session.MAP_TABS_ROI)
    for text in ("友邻", "Houses", "ご近所さん", "Hàng Xóm", "Công Trình", "Công Trinh", "Nhà Ở", "Hang Xom", "Cong Trinh", "Nha O")
])
def test_map_labels(label, roi):
    rt = Mock()
    rt.find_text.side_effect = lambda patterns, **kw: label if kw["roi"] == roi and label in patterns else None
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert map_session.is_map_open(rt, frame)
    assert beacon_nav._is_map_open(rt, frame)
    assert not beacon_nav._is_map_open(rt, None)


@pytest.fixture
def scene(monkeypatch):
    rt = Mock(stopped=False)
    rt.find_text.return_value = None
    hud = np.zeros((720, 1280, 3), np.uint8)
    overlay = hud.copy()
    overlay[650:] = (59, 64, 65)
    monkeypatch.setattr(beacon_nav, "_is_dialogue_open_for_runtime", lambda *_: False)
    return rt, hud, overlay


def test_new_map_with_unreadable_text_closes_once(scene):
    rt, hud, overlay = scene
    rt.capture.side_effect = [hud, overlay, overlay, overlay, hud]
    assert not beacon_nav.open_map(rt)
    assert [c.args[0] for c in rt.press_key.call_args_list] == [beacon_nav.VK_M] * 2
    rt.click.assert_not_called()


def test_transient_miss_does_not_toggle_again(scene):
    rt, hud, overlay = scene
    rt.capture.side_effect = [hud, overlay, overlay]
    rt.find_text.side_effect = [None, None, None, None, "Hàng Xóm"]
    assert beacon_nav.open_map(rt)
    rt.press_key.assert_called_once()


def test_no_blind_cleanup(scene):
    rt, hud, overlay = scene
    rt.capture.return_value = hud
    assert not beacon_nav._recover_unreadable_map(rt, hud)
    assert not beacon_nav._recover_unreadable_map(rt, overlay)
    rt.stopped = True
    assert not beacon_nav._recover_unreadable_map(rt, overlay)
    rt.press_key.assert_not_called()


def test_persistent_overlay_is_not_reported_closed(scene):
    rt, _, overlay = scene
    rt.capture.return_value = overlay
    assert not map_return._close_map_safely(rt)
    rt.press_key.assert_called_once()
    rt.click.assert_not_called()


def test_preexisting_unidentified_overlay_not_toggled(scene):
    rt, _, overlay = scene
    rt.capture.return_value = overlay
    assert not beacon_nav.open_map(rt)
    rt.press_key.assert_not_called()


def test_locator_lost_ocr_after_open(scene, monkeypatch):
    rt, hud, overlay = scene
    rt.capture.side_effect = [hud, overlay, overlay, hud]
    monkeypatch.setattr(map_return, "is_star_sea_island", lambda *a, **kw: False)
    monkeypatch.setattr(beacon_nav, "open_map", lambda _: True)
    result = map_return.locate_player_on_map_4way(rt, player_name="test")
    assert not result["found"]
    rt.press_key.assert_called_once()
