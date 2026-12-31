"""Offline resident fertilizer recognition and click/closure sequencing."""
import json
from queue import SimpleQueue
from unittest.mock import Mock, patch

import numpy as np
import pytest

from obsyc.agent.action.assist.kinds import fertilizer as fert
from obsyc.agent.game_view import REFERENCE_VIEWPORT, GameViewport, scale_bottom_anchored_roi
from obsyc.agent.img_types import OCRHit


@pytest.mark.parametrize(('materials', 'summary', 'expected'), [
    ('0/50', '开始配肥', None),
    ('0/50', '50份 开始配肥', None),
    ('17/50', '13小时20分钟 50份 MAX 开始配肥', fert.Batch(50, 800)),
    ('17/50', '13小時20分鐘 50份 MAX 開始配肥', fert.Batch(50, 800)),
    ('17/50', '13小时20分钟 17份 开始配肥', None),
    ('17/50', '13小时20分钟 55份 开始配肥', None),
    ('17/50', '8小时 50份 开始配肥', None),
    ('17/50', '13小时 50份 开始配肥', fert.Batch(50, 800)),
    ('17/50', '13小时20分钟 50份', None),
    ('1/50', '2份 开始配肥', fert.Batch(2, 160)),
    ('5/50', '10份 开始配肥', fert.Batch(10, 160)),
    ('50/50', '20小时 75份 开始配肥', fert.Batch(75, 1200)),
])
def test_batch(materials, summary, expected):
    assert fert.parse_batch(materials, summary) == expected


@pytest.mark.parametrize(('width', 'height'), [(1280, 720), (1280, 800), (3440, 1440)])
def test_foreground_click_must_be_followed_by_closure(width, height, monkeypatch):
    viewport = GameViewport((width, height), 0, height)
    runtime = Mock(viewport=viewport)
    sampler = Mock(viewport=runtime.viewport, clicks=SimpleQueue(), pressed_at=None)
    make_sampler = Mock(return_value=sampler)
    monkeypatch.setattr(fert, 'ButtonSampler', make_sampler)
    sent = []
    monkeypatch.setattr('obsyc.agent.client_events._write_event_line', sent.append)
    monkeypatch.setattr(fert.time, 'monotonic', lambda: 100.0)
    watcher = fert.FertilizerWatcher(runtime)
    scene = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene[400:, :, 1] = 180
    panel = scene.copy()
    fert._crop(panel, viewport.hud_roi((68, 140, 26, 430)))[:] = 230
    fert._crop(panel, viewport.hud_roi((1200, 22, 40, 18)))[:] = 230
    label = viewport.hud_roi(scale_bottom_anchored_roi((1042, 652, 87, 28), viewport.vertical_scale))
    output = viewport.hud_roi(scale_bottom_anchored_roi((1016, 581, 112, 45), viewport.vertical_scale))
    hit = lambda text: [OCRHit(text, (0, 0, 80, 20))]
    runtime.ocr.side_effect = [hit('配肥'), hit('3/50'), hit('10份开始配肥'), hit('17/50'), hit('50份开始配肥')]
    watcher.observe(panel, 98.0)
    if viewport.is_ultrawide:
        button = make_sampler.call_args.args[2]
        assert fert._inside((1180, 666), button) and not fert._inside((980, 666), button)
    assert watcher.batch is None
    fert._crop(panel, label)[:] = 50
    fert._crop(panel, label)[:, :40] = 230
    watcher.observe(panel, 98.2)
    watcher.observe(panel, 98.4)
    assert watcher.batch == fert.Batch(10, 160) and runtime.ocr.call_count == 3
    sampler.clicks.put(fert.Click(97.8, 97.9, 1000))
    watcher.observe(panel, 98.6)
    assert watcher.click is None
    # The final ingredient change is captured just before the button is pressed.
    fert._crop(panel, output)[:] = 230
    sampler.clicks.put(fert.Click(99.4, 99.6, 3000))
    watcher.observe(panel, 99.3)
    assert watcher.batch == fert.Batch(50, 800)
    scene[140:570, 68:94] = 255  # Bright sky after the panel closes.
    watcher.observe(scene, 99.7)
    assert not sent
    sampler.clicks.put(fert.Click(99.8, 99.9, 3300))
    watcher.observe(scene, 99.95)
    watcher.observe(scene, 100.0)
    assert len(sent) == 1
    payload = json.loads(sent[0].removeprefix('__OBSYC_FERTILIZER_V1__'))
    assert (payload['startedAt'], payload['minutes'], payload['bags']) == (3000, 800, 50)
    assert watcher.batch is None


@pytest.mark.parametrize(('case', 'expected'), [
    ('retry', (2800, 50, 800)),
    ('new_recipe', (1750, 10, 160)),
    ('double', (1000, 50, 800)),
    ('late_confirmation', (1000, 50, 800)),
    ('expired', None),
    ('overlay', None),
    ('empty', None),
    ('ocr_miss', (1000, 50, 800)),
    ('stale', None),
    ('conflict', None),
    ('zero', None),
])
def test_click_timing_and_final_capture(case, expected, monkeypatch):
    runtime = Mock(viewport=REFERENCE_VIEWPORT)
    sampler = Mock(viewport=REFERENCE_VIEWPORT, clicks=SimpleQueue(), pressed_at=None)
    monkeypatch.setattr(fert, 'ButtonSampler', lambda *args: sampler)
    watcher = fert.FertilizerWatcher(runtime)
    sent = Mock()
    monkeypatch.setattr(fert, 'emit_fertilizer_start', sent)
    clock = Mock()
    monkeypatch.setattr(fert.time, 'monotonic', clock)

    def observe(frame, now, capture=None):
        clock.return_value = now
        watcher.observe(frame, capture if capture is not None else now - 0.01)

    scene = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene[400:, :, 1] = 180
    panel = scene.copy()
    panel[140:570, 68:94] = 230
    panel[22:40, 1200:1240] = 230
    panel[652:680, 1042:1129] = 50
    panel[652:680, 1042:1082] = 230
    summary = {'new_recipe': '10份开始配肥', 'conflict': '8小时50份开始配肥'}.get(case, '')
    runtime.ocr.side_effect = [
        [OCRHit(text, (0, 0, 80, 20))] if text else []
        for text in ('配肥', '17/50', '50份开始配肥', '0/50' if case == 'zero' else '3/50', summary)
    ]
    observe(panel, 0.1 if case == 'stale' else 0.7)
    sampler.clicks.put(fert.Click(0.95, 1.0, 1000))
    close = 1.2
    if case in ('retry', 'new_recipe'):
        observe(panel, 1.3)
        if case == 'retry':
            sampler.clicks.put(fert.Click(2.75, 2.8, 2800))
            observe(panel, 2.85)
            close = 2.95
        else:
            panel[581:626, 1016:1128] = 230
            sampler.clicks.put(fert.Click(1.70, 1.75, 1750))
            observe(panel, 1.76, 1.68)
            close = 1.9
    elif case == 'double':
        sampler.clicks.put(fert.Click(1.04, 1.09, 1090))
    elif case in ('late_confirmation', 'expired'):
        close = 2.96 if case == 'late_confirmation' else 3.1
    elif case == 'overlay':
        dimmed = (panel * 0.72).astype(np.uint8)
        observe(dimmed, 1.1)
        observe(dimmed, 1.2)
        observe(panel, 1.3)
        close = 3.2
    else:
        panel[581:626, 1016:1128] = 230
        if case == 'empty':
            panel[652:680, 1042:1129] = 150
        observe(panel, 1.01, 0.93)
    observe(scene, close)
    observe(scene, close + 0.1)
    if expected:
        sent.assert_called_once_with(*expected)
    else:
        sent.assert_not_called()


def test_new_recipe_after_unconfirmed_click_requires_a_new_click(monkeypatch):
    runtime = Mock(viewport=REFERENCE_VIEWPORT)
    watcher = fert.FertilizerWatcher(runtime)
    sampler = Mock(viewport=REFERENCE_VIEWPORT, clicks=SimpleQueue(), pressed_at=None)
    watcher.sampler = sampler
    watcher.batch = fert.Batch(50, 800)
    sampler.clicks.put(fert.Click(99.0, 99.1, 1000))
    monkeypatch.setattr(fert.time, 'monotonic', lambda: 100.0)
    panel = np.zeros((720, 1280, 3), dtype=np.uint8)
    panel[140:570, 68:94] = 230
    panel[22:40, 1200:1240] = 230
    panel[652:680, 1042:1082] = 230
    runtime.ocr.side_effect = [
        [OCRHit('3/50', (0, 0, 80, 20))], [OCRHit('10份开始配肥', (0, 0, 80, 20))],
    ]
    watcher.observe(panel, 99.3)
    assert watcher.click is None and watcher.batch == fert.Batch(10, 160)
    sampler.clicks.put(fert.Click(99.5, 99.6, 1500))
    scene = np.zeros_like(panel)
    scene[400:, :, 1] = 180
    with patch.object(fert, 'emit_fertilizer_start') as sent:
        watcher.observe(scene, 99.7)
        watcher.observe(scene, 99.9)
        sent.assert_called_once_with(1500, 10, 160)


@pytest.mark.parametrize('interrupted', [True, False])
def test_pressed_button_dimming_and_focus_loss(interrupted, monkeypatch):
    runtime = Mock(viewport=REFERENCE_VIEWPORT)
    watcher = fert.FertilizerWatcher(runtime)
    sampler = Mock(viewport=REFERENCE_VIEWPORT, clicks=SimpleQueue(), pressed_at=99.0)
    watcher.sampler = sampler
    watcher.batch = fert.Batch(50, 800)
    panel = np.zeros((720, 1280, 3), dtype=np.uint8)
    panel[140:570, 68:94] = 230
    panel[22:40, 1200:1240] = 230
    monkeypatch.setattr(fert.time, 'monotonic', lambda: 100.0)
    watcher.observe(panel, 99.1)
    assert watcher.batch == fert.Batch(50, 800)
    sampler.pressed_at = None
    sampler.clicks.put(fert.Click(99.0, 99.3, 3000))
    scene = np.zeros_like(panel)
    scene[400:, :, 1] = 180
    with patch.object(fert, 'emit_fertilizer_start') as sent:
        watcher.observe(scene, 99.4)
        sampler.thread.is_alive.return_value = not interrupted
        watcher.observe(scene, 99.6)
        if interrupted:
            sent.assert_not_called()
        else:
            sent.assert_called_once_with(3000, 50, 800)


@pytest.mark.parametrize(('press', 'release', 'click'), [
    ((1050, 665), (1050, 665), True),
    ((1220, 40), (1220, 40), False),
    ((1050, 665), (1220, 40), False),
    ((500, 200), (1050, 665), False),
])
def test_button_sampler(press, release, click):
    rt = Mock()
    rt.primary_pointer.side_effect = [
        (False, press), (True, press), (False, release),
        (True, (510, 210)), (False, (510, 210)), None,
    ]
    with patch.object(fert.Thread, 'start'):
        sampler = fert.ButtonSampler(rt, REFERENCE_VIEWPORT, (960, 641, 203, 49))
    sampler._sample(rt, (960, 641, 203, 49))
    assert sampler.clicks.qsize() == int(click)
    if press == (1220, 40):
        assert rt.primary_pointer.call_count == 2
