"""Resident inventory logic with synthetic frames, no game or network."""

from concurrent.futures import Future
import json
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import cv2
import numpy as np
import pytest

from obsyc.agent.action.assist.item_labels.inventory import Collection, FlowerScan, Flowers
from obsyc.agent.action.assist.item_labels import vision as r
from obsyc.agent.action.assist.item_labels.session import Session, layouts
from obsyc.agent.action.assist.item_labels.resident import ResidentLabels
from obsyc.agent.shared.item_lists import listed_items, living_items
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.task_control import TaskStopped

ROOT = Path(__file__).resolve().parents[1]


class FlowerScanTests(unittest.TestCase):
    def setUp(self):
        self.memory = Collection(ROOT)
        self.scan = FlowerScan(Flowers(ROOT / "resource/data"))
        self.memory.flowers = self.scan
        self.view = np.zeros((700, 1280, 3), np.uint8)
        self.memory.counts.bag = self.memory.counts.build = lambda v, x, y: int(v[y + 20, x + 20, 0]) or None
        self.tick = 0

    def read(self, items, mode="E", offset=0, repeats=3, tab=None, step=0.15):
        labels = []
        self.view.fill(0)
        if tab is not None:
            self.view[285:291, 778:818] = (96, 213, 251)
            cv2.circle(self.view, (tab, 331), 24, (96, 228, 251), -1)
        for i, (name, qty) in enumerate(items):
            x, y = 70 + i * 87 + offset, 405
            labels.append((x, y, name))
            self.view[y + 20, x + 20] = qty
        for _ in range(repeats):
            self.tick += step
            self.memory.observe(self.view, mode, labels, now=self.tick)

    def test_separate_sources_and_stack_updates(self):
        items = [
            ("粉月季", 8),
            ("粉月季株", 3),
            ("粉月季花苞", 4),
            ("粉月季种子", 15),
            ("粉月季盆栽", 23),
            ("菠萝种子", 60),
            ("丰硕茄子株", 17),
        ]
        self.read(items, "B")
        self.assertEqual(self.scan.counts, {"粉月季种子": 15})
        self.read(items)
        self.assertEqual(self.scan.counts, {"粉月季株": 3, "粉月季花苞": 4, "粉月季种子": 15})
        self.assertTrue(self.scan.changed)
        self.scan.changed = False
        self.read(items, "S")
        self.assertFalse(self.scan.changed)
        self.read([("粉月季株", 2)])
        self.read([("粉月季株", 1)], repeats=1)
        self.assertEqual(self.scan.counts["粉月季株"], 2)
        self.read([("粉月季株", 1)])
        self.assertEqual(self.scan.counts["粉月季株"], 1)
        self.read([("粉月季株", 99), ("粉月季株", 7)])
        self.assertEqual(self.scan.counts["粉月季株"], 106)
        self.memory.clear()
        self.assertFalse(self.scan.counts)
        self.assertTrue(self.scan.changed)

    def test_partial_stack_never_replaces_full_total(self):
        for mode, name in (("S", "粉月季株"), ("E", "青百合花苞"), ("B", "红向日葵种子")):
            with self.subTest(mode=mode):
                self.memory.clear()
                self.read([(name, 99), (name, 7)], mode)
                for missing in ([(name, 0), (name, 7)], [(name, 7), (name, 0)]):
                    # One missing digit, both before and after a readable stack.
                    for offset in (3, 8, 13, 19, 25):
                        self.read(missing, mode, offset, repeats=1)
                    self.assertEqual(self.scan.counts[name], 106)
                    self.read(missing + [("床", 2)], mode, repeats=5)
                    self.assertEqual(self.memory.known["床"], 2)
                    self.assertEqual(self.memory.known[name], 106)
                    self.assertEqual(self.scan.counts[name], 106)
                self.read([(name, 98), (name, 6)], mode)
                self.assertEqual(self.memory.known[name], 104)
                self.assertEqual(self.scan.counts[name], 104)

    def test_unreadable_duplicate_breaks_confirmation(self):
        items = [("青百合株", 4), ("青百合株", 5)]
        self.read(items, repeats=2)
        self.read([items[0], ("青百合株", 0)], repeats=3)
        self.read(items, repeats=1)
        self.assertFalse(self.memory.known)
        self.assertFalse(self.scan.counts)
        self.read(items, repeats=1)
        self.assertEqual(self.memory.known["青百合株"], 9)
        self.assertEqual(self.scan.counts["青百合株"], 9)

    def test_closing_gap_and_offscreen(self):
        a, b, c, d = ("白百合株", 10), ("青百合花苞", 1), ("黄百合株", 3), ("红帝王花株", 2)
        self.read([a, b, c, d])
        self.read([b, c, d])
        self.assertEqual(self.scan.counts[a[0]], 10)
        self.read([a, b, c, d])
        self.read([a, c, d])
        self.assertEqual(self.scan.counts[b[0]], 0)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.read([a, b, c, d])
        self.assertEqual(self.scan.counts[b[0]], 1)

    def test_gap_after_placement_and_unreadable_neighbours(self):
        a, b, c = ("杉树", 20), ("青百合花苞", 1), ("竹子", 7)
        self.read([a, b, c])
        # Placing an item can hide the toolbar and reset the tracker.
        r.Tracker(None, self.memory).reset()
        self.read([("杉树", 0), ("竹子", 0)], offset=2)
        self.assertEqual(self.scan.counts[b[0]], 0)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.assertTrue(self.scan.changed)
        self.read([a, b, c])
        self.assertEqual(self.scan.counts[b[0]], 1)

    def test_last_stack_pending_and_recovery(self):
        a, b = ("白百合株", 5), ("青百合花苞", 1)
        self.read([a, b])
        self.scan.changed = False
        self.read([a], repeats=2)
        self.assertFalse(self.scan.changed)  # one stable sample is insufficient
        self.read([a], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], -1)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.read([a, b])
        self.assertEqual(self.scan.counts[b[0]], 1)
        self.read([a, (b[0], 0)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], 1)
        self.read([a, (b[0], 0)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], -1)
        self.read([a, (b[0], 4)])
        self.assertEqual(self.scan.counts[b[0]], 4)

    def test_scroll_and_category_are_not_depletion(self):
        a, b, c = ("白百合株", 1), ("青百合花苞", 1), ("黄百合株", 2)
        self.read([a, b, c], "S")
        self.read([b, c], "S")
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c])
        self.read([a, b], offset=14)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c], tab=55)
        self.read([a, c], tab=264)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([], tab=55)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c], tab=264)
        self.read([b, c], tab=264)
        self.assertEqual(self.scan.counts[a[0]], -1)  # horizontal change on vertical list

    def test_lone_stack(self):
        a = ("黄百合株", 2)
        self.read([a], tab=264)
        self.read([], tab=264, repeats=1)
        self.assertEqual(self.scan.counts[a[0]], 2)
        self.read([], tab=264)
        self.assertEqual(self.scan.counts[a[0]], -1)
        self.read([a], tab=264)
        self.assertEqual(self.scan.counts[a[0]], 2)
        self.memory.clear()
        self.read([], tab=264)
        self.assertFalse(self.scan.counts)

    def test_last_pair_rechecked_quickly(self):
        a, b = ("白百合株", 10), ("青百合花苞", 3)
        self.read([a, b])
        self.read([a, (b[0], 2)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], 3)
        self.assertTrue(self.scan.rechecking)
        self.read([a, (b[0], 2)], repeats=1, step=0.06)
        self.assertEqual(self.scan.counts[b[0]], 2)
        self.assertFalse(self.scan.rechecking)
        self.read([a], step=0.06)
        self.assertEqual(self.scan.counts[b[0]], -1)

    def test_motion_does_not_write_shop(self):
        for offset in (10, 16, 20, 28, 40):
            self.read([("白冰凌花苞", 3), ("白冰凌花株", 6)], "S", offset, 1)
        self.assertEqual(self.scan.counts, {"白冰凌花苞": 3, "白冰凌花株": 6})
        self.assertFalse(self.memory.known)


def test_native_and_tall():
    assert len(list(layouts(3840, 2160))) == 1
    assert any((area.width, area.height) == (1280, 800) for area in layouts(2560, 1600))
    assert any(area.width == 1280 for area in layouts(3440, 1440))


def test_no_living_pack(tmp_path):
    groups = living_items(pack=tmp_path / "missing.npz", icons=tmp_path)
    engine = r.Matcher(ROOT, living=groups, goods={})
    assert not engine.complete
    assert engine.card(np.full((720, 1280, 3), 230, np.uint8), 200.0, 200.0) is None
    session = Session(ROOT, None, engine, False)
    assert session.memory.flowers is None
    assert session.read(np.zeros((720, 1280, 3), np.uint8))[1] == []
    assert "青月季株" in engine.flowers.plant_names
    assert "银杏树" not in engine.flowers.plant_names
    assert not engine.seeds.names and not engine.crops.names


def test_latest_frame_and_worker_failure():
    worker = ResidentLabels(1, False)
    worker.submit("old")
    worker.submit("new")
    assert worker.latest is not None and worker.latest[1] == "new"
    worker.failure = ValueError("bad pack")
    with pytest.raises(RuntimeError):
        worker.check()
    with patch("obsyc.agent.action.assist.item_labels.resident.report") as send:
        worker.close()
        send.assert_called_once_with(None)


def test_label_sources_share_the_backpack_catalogue():
    data = ROOT / "resource/data"
    crops = {
        i["name"]
        for i in json.loads((data / "material_prices.json").read_bytes())["items"]
        if i.get("category") == "crop"
    }
    groups = r.label_groups(listed_items(data / "bag_items.json"), crops)
    icons = json.loads((ROOT / "client/src/data/bagWikiIcons.json").read_bytes())
    assert "银杏树" in groups["plants"] and "黄百合种子" in groups["seeds"]
    assert "枯萎番茄株" not in groups["crops"]
    for name, minimum in (("plants", 60), ("seeds", 80), ("crops", 123)):
        assert len(set(groups[name]) & icons.keys()) >= minimum


def test_icon_bank_interrupt_and_incomplete_group():
    icon = np.zeros((53, 53, 4), np.uint8)
    names = ["a", "b", "c"]
    pictures = dict.fromkeys(names, icon)
    assert r.group_icons(names, pictures, Mock())[1].shape == (3, 48, 48, 4)
    checkpoint = Mock(side_effect=[None, TaskStopped("stop")])
    with pytest.raises(TaskStopped):
        r.group_icons(names, pictures, checkpoint)
    assert checkpoint.call_count == 2
    assert r.group_icons(names, {"a": icon}, Mock()) == ([], None)


def test_resident_keeps_the_visible_grid_while_typing_but_hides_on_focus_loss():
    # Feed a single slot, let Ctrl+D toggle the client, focus the search box
    # for longer than the stale-frame timeout, then switch to another app.
    worker = ResidentLabels(1, True)
    worker.latest = (10.0, np.zeros((720, 1280, 3), np.uint8))
    scanner = Mock(mode="S")
    scanner.memory.unsaved = False
    scanner.memory.flowers.counts = {"青月季株": 2}
    scanner.read.return_value = ("area", [(70, 650, "青月季株")])
    engine = Mock(complete=True)
    window = Mock(paused=False, hover=False, conflicts=set(), editor=None)
    window.active.side_effect = (True, True, True, False)

    def submit(fn, arg):
        result = Future()
        result.set_result(fn(arg))
        return result

    pool = Mock()
    pool.submit.side_effect = submit

    def pump(mode, pairs, clear):
        assert pairs
        window.editor = 2 if window.pump.call_count == 3 else None
        return window.pump.call_count == 2

    window.pump.side_effect = pump
    with (
        patch.object(worker.stop, "wait", side_effect=[False, False, False, False, True]),
        patch("obsyc.agent.action.assist.item_labels.resident.time.monotonic", side_effect=[10.05, 10.25, 11.0, 11.4]),
        patch("obsyc.agent.action.assist.item_labels.resident.report") as send,
    ):
        worker._serve(scanner, window, engine, pool)
    scanner.read.assert_called_once()
    assert window.paint.call_count == 2
    assert window.hide.call_count == 2
    assert [(p.args[0]["state"], p.args[0]["toggle"], p.args[0]["labels"]) for p in send.call_args_list] == [
        ("waiting", 0, 0),
        ("S", 1, 1),
        ("background", 1, 0),
    ]
    assert send.call_args.args[0]["stock"] == {"青月季株": 2}


@pytest.fixture
def resident_harness(monkeypatch):
    # Portable owner-thread tests, including Windows-only dependencies.
    import sys
    from obsyc.agent.action.assist.item_labels import resident

    window = Mock(paused=False, editor=None, conflicts=set(), hover=False)
    window.pump.return_value = False
    window.active.return_value = window.exists.return_value = True
    scanner = Mock(mode="-")
    scanner.memory.flowers = None
    scanner.memory.unsaved = False
    scanner.read.return_value = ("area", [])
    closed = Event()
    window.close.side_effect = closed.set
    monkeypatch.setitem(
        sys.modules, resident.__package__ + ".window", SimpleNamespace(Window=lambda h: window)
    )
    monkeypatch.setitem(sys.modules, "obsyc.agent.recipe_hint_window", Mock())
    monkeypatch.setattr(resident, "Matcher", Mock(return_value=Mock(complete=True)))
    monkeypatch.setattr(resident, "Session", Mock(return_value=scanner))
    send = Mock()
    monkeypatch.setattr(resident, "report", send)
    return window, scanner, closed, send


def test_blocked_recognition_releases_window_before_join_and_restart(resident_harness):
    window, scanner, closed, send = resident_harness
    entered, release = Event(), Event()

    def blocked(frame):
        entered.set()
        assert release.wait(5)
        return "area", [(10, 10, "银杏树")]

    scanner.read.side_effect = blocked
    worker = ResidentLabels(1, False)
    worker.submit(np.zeros((20, 20, 3), np.uint8))
    worker.start()
    closer = Thread(target=worker.close)
    try:
        assert entered.wait(3)
        closer.start()
        assert closed.wait(1)
        assert all(call.args[0] is not None for call in send.call_args_list)
    finally:
        release.set()
        if closer.ident is not None:
            closer.join(3)
        else:
            worker.close()
    assert not closer.is_alive() and not worker.thread.is_alive()
    window.paint.assert_not_called()
    assert send.call_args.args == (None,)
    closed.clear()
    restart = ResidentLabels(1, False)
    ready = Event()
    window.pump.side_effect = lambda *args: ready.set()
    restart.start()
    try:
        assert ready.wait(3)
    finally:
        restart.close()
    assert closed.is_set() and window.close.call_count == 2


def test_closed_game_and_task_stopped_keep_cancellation_semantics(resident_harness):
    window, scanner, closed, _ = resident_harness
    window.exists.return_value = False
    worker = ResidentLabels(1, False)
    worker.start()
    try:
        assert closed.wait(3)
    finally:
        worker.close()
    with pytest.raises(GameWindowClosed):
        worker.check()
    window.exists.return_value = True
    closed.clear()
    error = TaskStopped("cancelled by controller")
    scanner.read.side_effect = error
    worker = ResidentLabels(1, False)
    worker.submit(np.zeros((20, 20, 3), np.uint8))
    worker.start()
    try:
        assert closed.wait(3)
    finally:
        worker.close()
    with pytest.raises(TaskStopped) as info:
        worker.check()
    assert info.value is error


def test_stop_during_atlas_loading_never_opens_window(resident_harness):
    window, _, _, send = resident_harness
    entered = Event()
    worker = ResidentLabels(1, False)

    def load(root, *, checkpoint):
        entered.set()
        assert worker.stop.wait(3)
        checkpoint()
        pytest.fail("atlas loading continued after cancellation")

    with patch("obsyc.agent.action.assist.item_labels.resident.Matcher", side_effect=load):
        worker.start()
        try:
            assert entered.wait(3)
        finally:
            worker.close()
    assert not worker.thread.is_alive()
    assert not window.mock_calls
    send.assert_called_once_with(None)
