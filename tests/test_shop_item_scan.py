"""Offline tests for the key pipeline (steps + timed OCR section with saved results).

These tests use fake runtimes and patched OCR/publish functions; they do not require
the game, a real Obsyc session, or network access. They cover ordered steps and key
events, timed OCR during presses, suppression of intermediate logs, gate/hold_until stop behavior,
shop_probe title and card scanning, result cleanup, history persistence, and the
publish_shop_items step.
Star-code values in these tests are synthetic test fixtures and do not correspond
to real accounts.
"""
from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
import threading
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from obsyc.agent.action.shop_item_scan import ShopItemScanAction
from obsyc.agent.shop_item_scan import (
    ShopItemScanRunner,
    KeyStep,
    PipelineResult,
    prune_prefix_texts,
)
from obsyc.agent.aggregator_publish import (
    AggregatorConnectionError,
    AggregatorPublishError,
    ShopPublishResult,
)
from obsyc.agent.shop_item_vision import ShopItemRecognition
from obsyc.agent.task_control import TaskStopped

_DETECTED_CARD_CENTERS = [
    (610, 296), (770, 296), (930, 296), (1090, 296),
    (610, 481), (770, 481), (930, 481), (1090, 481),
    (610, 666), (770, 666), (930, 666), (1090, 666),
]


class _FakeClock:
    """Deterministic monotonic clock driven by _FakeRuntime.sleep."""

    def __init__(self) -> None:
        self._now_us = 0

    def now(self) -> float:
        return self._now_us / 1_000_000.0

    def advance(self, seconds: float) -> None:
        delta = max(0.0, float(seconds))
        self._now_us += round(delta * 1_000_000)


class _FakeRuntime:
    """Records key actions and serves canned OCR hits; clock advances on sleep."""

    _active_clock: _FakeClock | None = None

    def __init__(self, texts=("购买",), on_ocr=None):
        self.stopped = False
        self.pressed: list[tuple[str, float | None, float]] = []
        self.sleeps: list[float] = []
        self.events: list[tuple[str, ...]] = []
        self.logs: list[str] = []
        self.clicks: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []
        self.ocr_calls = 0
        self._texts = list(texts)
        self._on_ocr = on_ocr
        self._adapter = None

    def press_key(self, target, *, post_delay=0.0):
        self.pressed.append((str(target), None, float(post_delay)))
        self.events.append(("press", str(target)))
        return True

    def hold_key(self, target, seconds):
        self.pressed.append((str(target), float(seconds), 0.0))
        return True

    def sleep(self, seconds):
        duration = float(seconds)
        self.sleeps.append(duration)
        clock = self._active_clock
        if clock is not None:
            clock.advance(duration)

    def log(self, text, **kwargs):
        self.logs.append(str(text))

    def click(self, x, y, *, post_delay=0.45, hold_alt=False):
        self.clicks.append((int(x), int(y)))
        return True

    def move(self, x, y):
        self.moves.append((int(x), int(y)))
        return True

    def capture(self):
        return None

    def _foreground_input(self):
        if self._adapter is None:
            self._adapter = _FakeAdapter(self.events, self)
        return self._adapter

    @contextmanager
    def pressed_keys(self, keys):
        adapter = self._foreground_input()
        with adapter.pressed_many(keys):
            yield adapter

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto"):
        self.ocr_calls += 1
        self.events.append(("ocr",))
        if self._on_ocr is not None:
            self._on_ocr(self.ocr_calls)
        return [SimpleNamespace(text=t) for t in self._texts]


class _FakeAdapter:
    """Minimal foreground-input adapter that records key down/up events."""

    _KNOWN = ("forward", "left", "backward", "right", "slow_walk", "interact",
              "sprint", "jump", "skip")

    def __init__(self, events, runtime=None):
        self.events = events
        self.runtime = runtime
        self.held: list[str] = []

    def wait(self, seconds, *, restore=True):
        if self.runtime is not None:
            self.runtime.sleep(seconds)

    @contextmanager
    def pressed_many(self, keys):
        bindings = [self.bindings.get(k) for k in keys]
        acquired = []
        try:
            for binding in bindings:
                if binding.name in self.held:
                    continue
                self._down(binding)
                acquired.append(binding)
            yield
        finally:
            for binding in reversed(acquired):
                self._up(binding)

    def _down(self, binding):
        self.held.append(binding.name)
        self.events.append(("down", binding.name))

    def _up(self, binding):
        if binding.name in self.held:
            self.held.remove(binding.name)
            self.events.append(("up", binding.name))

    @property
    def bindings(self):
        runtime = self

        class _Bindings:
            def get(self, name):
                if name not in _FakeAdapter._KNOWN:
                    raise ValueError(f"unknown key: {name}")
                return SimpleNamespace(name=name)

        return _Bindings()


def _sequence_recognizer(names):
    """Return a shop-item recognizer that cycles through the given names."""
    values = list(names)
    index = 0

    def recognize(_runtime):
        nonlocal index
        name = values[min(index, len(values) - 1)]
        index += 1
        return ShopItemRecognition(name, [name], "fallback")

    return recognize


class ShopItemScanTests(unittest.TestCase):
    catalog_patch: object

    def setUp(self):
        """Default catalog check accepts all names; individual tests override it."""
        self._clock = _FakeClock()
        _FakeRuntime._active_clock = self._clock
        self.addCleanup(setattr, _FakeRuntime, "_active_clock", None)
        self.monotonic_patch = patch(
            "obsyc.agent.shop_item_scan.time.monotonic",
            side_effect=self._clock.now,
        )
        self.monotonic_patch.start()
        self.addCleanup(self.monotonic_patch.stop)
        self.catalog_patch = patch(
            "obsyc.agent.shop_item_scan.check_shop_item_catalog_item",
            return_value=True,
        )
        self.catalog_mock = self.catalog_patch.start()
        self.addCleanup(self.catalog_patch.stop)
        self.detect_patch = patch(
            "obsyc.agent.shop_item_scan.detect_coin_centers",
            return_value=list(_DETECTED_CARD_CENTERS),
        )
        self.detect_mock = self.detect_patch.start()
        self.addCleanup(self.detect_patch.stop)

    """Behavior tests for ShopItemScanRunner and its text-cleaning helpers."""

    def test_steps_run_in_order_and_record_keys(self):
        """Runs steps in order and records press/hold key events."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="t", history_dir=tmp)
            result = runner.run(
                [
                    {"action": "forward", "seconds": 1.5},
                    {"action": "sprint"},
                    {"action": "interact", "post_delay": 0.5},
                ]
            )
        self.assertEqual(result.steps_run, 3)
        self.assertEqual(rt.pressed, [
            ("forward", 1.5, 0.0),
            ("sprint", None, 0.0),
            ("interact", None, 0.5),
        ])

    def test_gate_matches_when_ocr_splits_text_across_segments(self):
        """Matches gate text when OCR splits it into adjacent fragments."""
        rt = _FakeRuntime(texts=("进入", "格连商店"))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="split", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "gate": {"text": "进入格连商店"},
                        "interval_s": 1.0,
                        "duration_s": 1.0,
                    },
                    {"action": "interact"},
                ]
            )
        self.assertFalse(result.failed)
        self.assertEqual([p[0] for p in rt.pressed], ["interact"])

    def test_gate_fails_when_shop_prompt_missing(self):
        """Fails the pipeline when the gate prompt is never recognized."""
        rt = _FakeRuntime(texts=("背包",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="gate_fail", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "gate": {"text": "进入格连商店"},
                        "interval_s": 0.05,
                        "duration_s": 0.3,
                    },
                    {"action": "interact"},
                ]
            )
        self.assertTrue(result.failed)
        self.assertIn("进入格连商店", result.failure_reason)
        self.assertEqual(rt.pressed, [])  # subsequent steps must not run
        self.assertEqual(result.steps_run, 1)

    def test_gate_passes_and_continues_flow(self):
        """Passes the gate and continues executing the remaining steps."""
        rt = _FakeRuntime(texts=("进入格连商店",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="gate_ok", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "gate": {"text": "进入格连商店"},
                        "interval_s": 0.05,
                        "duration_s": 1.0,
                    },
                    {"action": "interact"},
                ]
            )
        self.assertFalse(result.failed)
        self.assertEqual([p[0] for p in rt.pressed], ["interact"])
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(_FakeRuntime(texts=("进入格连商店",)), name="gate_history", history_dir=tmp)
            result = runner.run(
                [{"gate": {"text": "进入格连商店"}, "interval_s": 0.05, "duration_s": 1.0}]
            )
            import json

            entries = json.loads(Path(runner.history_path).read_text(encoding="utf-8"))
        self.assertFalse(result.failed)
        self.assertEqual(entries[-1]["gate"], "进入格连商店")
        self.assertTrue(entries[-1]["matched"])
        self.assertNotIn("samples", entries[-1])

    def test_wait_step_sleeps_requested_seconds(self):
        """Sleeps for the configured wait duration through the runtime."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="wait", history_dir=tmp)
            result = runner.run([{"wait": 10.0}, {"action": "interact"}])
        self.assertFalse(result.failed)
        self.assertIn(10.0, rt.sleeps)
        self.assertEqual([p[0] for p in rt.pressed], ["interact"])

    def test_keys_step_holds_all_keys_simultaneously(self):
        """Holds all keys simultaneously for a multi-key step."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="keys", history_dir=tmp)
            result = runner.run([{"keys": ["right", "backward"], "seconds": 2.0}])
        self.assertFalse(result.failed)
        self.assertEqual(
            rt.events,
            [("down", "right"), ("down", "backward"), ("up", "backward"), ("up", "right")],
        )
        self.assertIn(2.0, rt.sleeps)

    def test_keys_wait_splits_over_eight_seconds_without_recognition(self):
        """Splits a long key hold into bounded waits while keeping keys held."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="long_keys", history_dir=tmp)
            result = runner.run(
                [{"keys": ["right", "forward"], "seconds": 17.5}]
            )
        self.assertFalse(result.failed)
        self.assertEqual(rt.sleeps, [8.0, 8.0, 1.5])
        self.assertEqual(rt.events, [
            ("down", "right"),
            ("down", "forward"),
            ("up", "forward"),
            ("up", "right"),
        ])

    def test_hold_with_recognize_samples_while_keys_are_held(self):
        """Samples OCR while keys are held."""
        rt = _FakeRuntime(texts=("优雅紫色连衣裙",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="hold_read", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "start_recognize": {"text": "", "roi": [0, 0, 1280, 720]},
                        "interval_s": 0.05,
                    },
                    {"keys": ["right"], "seconds": 0.3},
                ]
            )
        self.assertFalse(result.failed)
        names = [e[0] for e in rt.events]
        self.assertEqual(names[0], "down")
        self.assertEqual(names[-1], "up")
        self.assertIn("ocr", names)
        self.assertGreaterEqual(len(result.samples), 1)
        self.assertEqual(result.samples[0]["texts"], ["优雅紫色连衣裙"])

    def test_recognized_text_is_not_logged_during_scan(self):
        """Keeps intermediate OCR text out of the runtime log."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="live",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["优雅紫色连衣裙"]),
            ):
                result = runner.run(
                    [
                        {
                            "start_recognize": {"mode": "shop_item"},
                            "interval_s": 0.05,
                        },
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertEqual(rt.logs, ["识别到商品：优雅紫色连衣裙"])
        self.assertGreaterEqual(len(result.samples), 1)

    def test_start_recognize_keeps_sampling_across_subsequent_holds(self):
        """Keeps start_recognize sampling active across subsequent hold steps."""
        rt = _FakeRuntime(texts=("购买",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="persist", history_dir=tmp)
            result = runner.run(
                [
                    {"start_recognize": {"text": "购买"}, "interval_s": 0.05},
                    {"action": "right", "seconds": 0.2},
                    {"keys": ["left", "backward"], "seconds": 0.2},
                ]
            )
            self.assertFalse(Path(result.history_path).exists())
        self.assertFalse(result.failed)
        self.assertGreaterEqual(len(result.samples), 2)
        self.assertEqual(rt.logs, [])
        self.catalog_mock.assert_not_called()
        names = [e[0] for e in rt.events]
        self.assertIn("ocr", names)
        self.assertIn(("down", "right"), rt.events)
        self.assertIn(("down", "left"), rt.events)

    def test_start_recognize_shop_item_mode_records_item_name(self):
        """Uses shop-item OCR in start_recognize mode and stores the item name."""
        rt = _FakeRuntime()
        recognition = ShopItemRecognition("优雅紫色连衣裙", ["优雅紫色连衣裙", "购买"], "fallback")
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="persist_shop",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=recognition,
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["right", "forward"], "seconds": 0.15},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(result.samples[0]["texts"], ["优雅紫色连衣裙"])
        self.assertEqual(result.samples[0]["method"], "fallback")
        self.assertEqual(rt.ocr_calls, 0)
        self.assertEqual(rt.logs, ["识别到商品：优雅紫色连衣裙"])

    def test_hold_until_releases_key_then_presses_f_on_match(self):
        """Releases held keys before pressing on_match after hold_until succeeds."""
        rt = _FakeRuntime(texts=("打开货柜",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="hold_until", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "hold_until": {
                            "keys": ["backward"],
                            "recognize": {"text": "打开货柜"},
                            "interval_s": 0.05,
                            "timeout_s": 2.0,
                            "on_match": {"action": "interact", "post_delay": 0.5},
                        }
                    }
                ]
            )
        self.assertFalse(result.failed)
        names = [e[0] for e in rt.events]
        self.assertEqual(names[0], "down")
        # 命中后先松开方向键，再按 F
        up_index = rt.events.index(("up", "backward"))
        press_index = rt.events.index(("press", "interact"))
        self.assertLess(up_index, press_index)
        self.assertIn("ocr", names)
        self.assertIn(("interact", None, 0.5), rt.pressed)

    def test_hold_until_times_out_without_pressing(self):
        """Fails hold_until on timeout without pressing the on_match key."""
        rt = _FakeRuntime(texts=("背包",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="hold_timeout", history_dir=tmp)
            result = runner.run(
                [
                    {
                        "hold_until": {
                            "keys": ["backward"],
                            "recognize": {"text": "打开货柜"},
                            "interval_s": 0.05,
                            "timeout_s": 0.25,
                            "on_match": {"action": "interact"},
                        }
                    }
                ]
            )
        self.assertTrue(result.failed)
        self.assertEqual(result.failure_reason, "未识别到「打开货柜」")
        self.assertNotIn("interact", [p[0] for p in rt.pressed])
        self.assertIn(("up", "backward"), rt.events)

    def test_shop_item_mode_uses_shop_ocr_and_records_item_name(self):
        """Uses shop item OCR for recognize mode and stores the result."""
        rt = _FakeRuntime()
        recognition = ShopItemRecognition(
            "优雅紫色连衣裙", ["优雅紫色连衣裙", "购买", "1,100"], "fallback"
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="shop", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=recognition,
            ):
                result = runner.run(
                    [
                        {
                            "start_recognize": {"mode": "shop_item"},
                            "interval_s": 0.05,
                        },
                        {"keys": ["right"], "seconds": 0.2},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(result.samples[0]["texts"], ["优雅紫色连衣裙"])
        self.assertEqual(result.samples[0]["method"], "fallback")
        self.assertEqual(result.samples[0]["raw_texts"], ["优雅紫色连衣裙", "购买", "1,100"])
        # mode=shop_item must not call the generic OCR path
        self.assertEqual(rt.ocr_calls, 0)

    def test_catalog_filters_deduped_candidates_and_keeps_short_names(self):
        """Deduplicates cache names before querying the catalog and keeps catalog-valid names."""
        rt = _FakeRuntime()
        self.catalog_mock.side_effect = lambda name, **kwargs: name != "测试商品B"
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="catalog_filter",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(
                    ["测试商品A", "短", "测试商品B", "测试商品A"]
                ),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(self.catalog_mock.call_count, 3)
        self.assertEqual(
            {call.args[0] for call in self.catalog_mock.call_args_list},
            {"测试商品A", "短", "测试商品B"},
        )
        self.assertEqual(result.shop_items, ["测试商品A", "短"])
        self.assertEqual(result.catalog_status, "ok")
        self.assertCountEqual(rt.logs, ["识别到商品：测试商品A", "识别到商品：短"])

    def test_catalog_business_failure_uses_fallback_including_first_candidate(self):
        """Treats any unconfirmed catalog lookup as fallback and rechecks the first item."""
        rt = _FakeRuntime()
        self.catalog_mock.side_effect = AggregatorPublishError("上游返回 HTTP 503")
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="catalog_business_fallback",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["测试商品A", "测试商品B"]),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertGreaterEqual(self.catalog_mock.call_count, 1)
        self.assertEqual(result.shop_items, ["测试商品A", "测试商品B"])
        self.assertEqual(result.catalog_status, "error")
        self.assertEqual(rt.logs, [])

    def test_catalog_partial_failure_preserves_confirmed_short_names(self):
        """Keeps confirmed items and applies fallback only to unconfirmed names."""
        rt = _FakeRuntime()
        short_checked = threading.Event()
        def catalog(name, **kwargs):
            if name == "短":
                short_checked.set()
                return True
            if name == "测试商品A":
                short_checked.wait(timeout=2.0)
                raise AggregatorConnectionError("offline")
            return True
        self.catalog_mock.side_effect = catalog
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="partial_failure",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["短", "测试商品A", "测试商品B"]),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(result.catalog_status, "network_error")
        self.assertEqual(result.shop_items, ["短", "测试商品A", "测试商品B"])
        self.assertIn("识别到商品：短", rt.logs)
        self.assertNotIn("识别到商品：测试商品A", rt.logs)

    def test_catalog_connection_failure_uses_local_fallback_filters(self):
        """Falls back to short/long-length and prefix filtering when catalog is unreachable."""
        rt = _FakeRuntime()
        self.catalog_mock.side_effect = AggregatorConnectionError("offline")
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="catalog_fallback",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(
                    [
                        "短",
                        "测试商品A",
                        "殿黄恐龙",
                        "殿黄恐龙睡衣",
                        "这是一个超过十五个字的商品名称测试",
                    ]
                ),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(result.shop_items, ["测试商品A", "殿黄恐龙睡衣"])
        self.assertEqual(result.catalog_status, "network_error")
        self.assertEqual(rt.logs, [])

    def test_short_sample_cache_keeps_early_candidate_names(self):
        """Keeps item-name candidates independent of the bounded read cache."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="short_cache", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(
                    ["测试商品A", "测试商品B", "测试商品C"]
                ),
            ), patch("obsyc.agent.shop_item_scan.MAX_SAMPLES_PER_SECTION", 2):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.25},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertLessEqual(len(result.samples), 2)
        self.assertEqual(result.shop_items[:3], ["测试商品A", "测试商品B", "测试商品C"])

    def test_prune_prefix_texts_handles_order_and_non_prefix_pairs(self):
        """Preserves non-prefix pairs and input order when pruning prefixes."""
        self.assertEqual(
            prune_prefix_texts(
                ["殿黄恐龙睡衣", "殿黄恐龙", "殿黄恐龙鞋", "殿黄恐龙", "其他商品"]
            ),
            ["殿黄恐龙睡衣", "殿黄恐龙鞋", "其他商品"],
        )

    def test_publish_shop_items_step_posts_cleaned_items(self):
        """Publishes cleaned items and passes identity fields from the step."""
        rt = _FakeRuntime()
        outcome = ShopPublishResult(
            published_items=["测试商品"],
            entries=[{"id": "id-0", "ownerToken": "token-0"}],
            state_path="config/aggregator/publish_state.json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="publish",
                history_dir=tmp,
                publish_identity={
                    "starCode": "TEST1234",
                    "authorUid": "123456789",
                    "authorName": "昵称",
                },
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=ShopItemRecognition(
                    "测试商品", ["测试商品"], "fallback"
                ),
            ), patch(
                "obsyc.agent.shop_item_scan.publish_shop_items",
                return_value=outcome,
            ) as publish_mock:
                result = runner.run(
                    [
                        {
                            "start_recognize": {"mode": "shop_item"},
                            "interval_s": 0.05,
                        },
                        {"action": "right", "seconds": 0.15},
                        {"publish_shop_items": {"catalog_check": False}},
                    ]
                )
            history = __import__("json").loads(
                (Path(tmp) / "publish.json").read_text(encoding="utf-8")
            )
        args, kwargs = publish_mock.call_args
        self.assertEqual(args[0], ["测试商品"])
        self.assertEqual(kwargs["star_code"], "TEST1234")
        self.assertEqual(kwargs["author_uid"], "123456789")
        self.assertEqual(kwargs["author_name"], "昵称")
        self.assertFalse(kwargs["catalog_check"])
        self.assertTrue(callable(kwargs["stop_check"]))
        self.assertFalse(result.failed)
        self.assertTrue(result.publish_uploaded)
        self.assertIn("识别结果：测试商品", rt.logs)
        self.assertIn("扫描内容完毕，正在上传聚合站。", rt.logs)
        self.assertLess(
            rt.logs.index("识别结果：测试商品"),
            rt.logs.index("扫描内容完毕，正在上传聚合站。"),
        )
        publish_entries = [entry for entry in history if "publish" in entry]
        self.assertEqual(len(publish_entries), 1)
        self.assertEqual(
            publish_entries[0]["publish"]["published_items"], ["测试商品"]
        )

    def test_publish_shop_items_skips_without_star_code(self):
        """Skips publish entirely when no star code is configured."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="publish_skip", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.publish_shop_items"
            ) as publish_mock:
                result = runner.run([{"publish_shop_items": {}}])
        publish_mock.assert_not_called()
        self.assertFalse(result.failed)
        self.assertFalse(result.publish_uploaded)
        self.assertEqual(rt.logs, [])

    def test_shop_probe_clicks_ocr_title_centers_and_scans_detected_cards(self):
        """Clicks OCR-detected title centers and hovers detected coin positions."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="probe_detected",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            # OCR titles and coin detections are supplied by mocks; no real screenshots.
            title_centers = [(640, 95), (810, 95), (975, 95), (1140, 95)]
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=ShopItemRecognition("测试商品", [], "fallback"),
            ), patch(
                "obsyc.agent.shop_item_scan.recognize_shop_title",
                side_effect=title_centers,
            ):
                result = runner.run(
                    [{"shop_probe": {"settle_s": 0.0, "hover_s": 0.0}}]
                )
        self.assertFalse(result.failed)
        self.assertEqual(rt.clicks, title_centers)
        self.assertEqual(rt.moves, _DETECTED_CARD_CENTERS * len(title_centers))
        self.assertEqual(
            runner.pending_move_positions,
            _DETECTED_CARD_CENTERS * len(title_centers),
        )
        self.assertEqual(self.detect_mock.call_count, len(title_centers))
        self.assertEqual(result.shop_items, ["测试商品"])
        self.assertEqual(rt.logs, ["识别到商品：测试商品"])

    def test_shop_probe_scan_scope_limits_titles_and_cards(self):
        """Limits scanned titles and cards according to the scan config."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="probe_scope",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            title_centers = [(836, 96), (1160, 96)]
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=ShopItemRecognition("测试商品", [], "fallback"),
            ), patch(
                "obsyc.agent.shop_item_scan.recognize_shop_title",
                side_effect=title_centers,
            ):
                result = runner.run(
                    [
                        {
                            "shop_probe": {
                                "settle_s": 0.0,
                                "hover_s": 0.0,
                                "scan": {
                                    "杂货小物": [[0, 0], [0, 1]],
                                    "星球建设": "all",
                                },
                            }
                        }
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(rt.clicks, title_centers)
        self.assertEqual(len(rt.moves), 2 + 12)
        self.assertEqual(self.detect_mock.call_count, 2)
        self.assertEqual(rt.logs, ["识别到商品：测试商品"])

    def test_shop_probe_fails_when_no_title_text_is_recognized(self):
        """Fails the probe when no title text is recognized."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="probe_missing", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_title",
                return_value=None,
            ):
                result = runner.run(
                    [
                        {
                            "shop_probe": {
                                "settle_s": 0.0,
                                "hover_s": 0.0,
                                "scan": {"杂货小物": [[0, 0]]},
                            }
                        }
                    ]
                )
        self.assertTrue(result.failed)
        self.assertEqual(result.failure_reason, "未识别到任何商店标签标题")
        self.assertEqual(rt.clicks, [])
        self.assertEqual(rt.moves, [])
        self.assertEqual(rt.logs, [])

    def test_recognize_section_stops_when_task_stopped(self):
        """Stops the recognition section when the task is marked stopped."""
        holder = {}

        class _StoppingRuntime(_FakeRuntime):
            def sleep(self, seconds):
                holder["rt"].stopped = True

        rt = _StoppingRuntime()
        holder["rt"] = rt
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="s", history_dir=tmp)
            result = runner.run(
                [
                    {"start_recognize": {"text": "x"}, "interval_s": 0.5},
                    {"keys": ["forward"], "seconds": 999.0},
                    {"action": "interact"},
                ]
            )
        self.assertTrue(result.stopped)
        # The key step after the section must NOT run once stopped.
        self.assertEqual(rt.pressed, [])

    def test_no_star_code_still_validates_catalog_but_skips_upload(self):
        """Validates catalog without a star code, then naturally skips upload."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="offline", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["测试商品"]),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(self.catalog_mock.call_count, 1)
        self.assertEqual(result.catalog_status, "ok")
        self.assertEqual(result.shop_items, ["测试商品"])
        self.assertFalse(result.publish_uploaded)

    def test_gate_and_hold_text_does_not_query_catalog(self):
        """Gate and hold_until OCR text must not become shop item candidates."""
        rt = _FakeRuntime(texts=("进入格连商店",))
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="gate_no_catalog",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            result = runner.run(
                [
                    {
                        "gate": {"text": "进入格连商店"},
                        "interval_s": 0.05,
                        "duration_s": 0.2,
                    },
                    {"action": "interact"},
                ]
            )
        self.assertFalse(result.failed)
        self.catalog_mock.assert_not_called()
        self.assertEqual(result.shop_items, [])

    def test_catalog_check_false_skips_catalog_requests(self):
        """Respects catalog_check: false even when a star code is configured."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="catalog_disabled",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["测试商品"]),
            ), patch(
                "obsyc.agent.shop_item_scan.publish_shop_items",
                return_value=ShopPublishResult(published_items=["测试商品"]),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                        {"publish_shop_items": {"catalog_check": False}},
                    ]
                )
        self.assertFalse(result.failed)
        self.catalog_mock.assert_not_called()
        self.assertEqual(result.catalog_status, "disabled")
        self.assertTrue(result.publish_uploaded)

    def test_catalog_network_failure_skips_upload(self):
        """Records network failure and skips upload even with a star code."""
        rt = _FakeRuntime()
        self.catalog_mock.side_effect = AggregatorConnectionError("offline")
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="network_skip_upload",
                history_dir=tmp,
                publish_identity={"starCode": "TEST1234"},
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=_sequence_recognizer(["测试商品"]),
            ), patch(
                "obsyc.agent.shop_item_scan.publish_shop_items"
            ) as publish_mock:
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.3},
                        {"publish_shop_items": {"catalog_check": True}},
                    ]
                )
        self.assertFalse(result.failed)
        self.assertEqual(result.catalog_status, "network_error")
        publish_mock.assert_not_called()
        self.assertFalse(result.publish_uploaded)

    def test_catalog_circuit_breaker_blocks_new_requests(self):
        """Once a query fails, queued checks do not send more HTTP requests."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="breaker", history_dir=tmp)
            runner._catalog_checks_enabled = True
            runner._catalog_query_failed.set()
            runner._catalog_network_failed.set()
            runner._start_catalog_check("新商品")
            future = runner._catalog_futures["新商品"]
            with self.assertRaises(AggregatorConnectionError):
                future.result(timeout=1)
            runner._shutdown_catalog_checks()
        self.catalog_mock.assert_not_called()

    def test_catalog_future_wait_stops_promptly(self):
        """A pending future wait raises TaskStopped when the task is stopped."""
        rt = _FakeRuntime()
        rt.stopped = True
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="stop_wait", history_dir=tmp)
            with self.assertRaises(TaskStopped):
                runner._await_catalog_future(Future())

    def test_history_accumulates_across_runs(self):
        """Appends history records across multiple runs."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="acc", history_dir=tmp)
            runner._append_history(
                {"at": "2026-12-16T00:00:00+08:00", "name": "acc"}
            )
            runner._append_history(
                {"at": "2026-12-16T00:00:01+08:00", "name": "acc"}
            )
            path = Path(tmp) / "acc.json"
            import json
            entries = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["name"], "acc")

    def test_history_keeps_only_recent_entries(self):
        """Trims task history to the configured recent-entry limit."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="history_cap", history_dir=tmp)
            with patch("obsyc.agent.shop_item_scan.MAX_HISTORY_ENTRIES", 2):
                for index in range(3):
                    runner._append_history(
                        {"at": f"2026-12-16T00:00:0{index}+08:00", "name": "history_cap"}
                    )
            import json

            entries = json.loads(Path(runner.history_path).read_text(encoding="utf-8"))
        self.assertEqual([entry["at"] for entry in entries], [
            "2026-12-16T00:00:01+08:00",
            "2026-12-16T00:00:02+08:00",
        ])

    def test_task_stopped_from_generic_ocr_is_not_swallowed(self):
        """Propagates TaskStopped raised by generic OCR instead of returning no hits."""
        def fail_on_ocr(_call):
            raise TaskStopped("stopped")
        rt = _FakeRuntime(on_ocr=fail_on_ocr)
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="stopped_ocr", history_dir=tmp)
            with self.assertRaises(TaskStopped):
                runner.run(
                    [
                        {"start_recognize": {"text": ""}, "interval_s": 0.05},
                        {"keys": ["forward"], "seconds": 0.2},
                    ]
                )

    def test_task_stopped_during_hold_poll_releases_keys(self):
        """Propagates TaskStopped and releases held keys from the safe-hold context."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(rt, name="stopped_hold", history_dir=tmp)
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                side_effect=TaskStopped("stopped"),
            ):
                with self.assertRaises(TaskStopped):
                    runner.run(
                        [
                            {
                                "start_recognize": {"mode": "shop_item"},
                                "interval_s": 0.05,
                            },
                            {"keys": ["right", "backward"], "seconds": 0.2},
                        ]
                    )
        self.assertIn(("down", "right"), rt.events)
        self.assertIn(("down", "backward"), rt.events)
        self.assertIn(("up", "backward"), rt.events)
        self.assertIn(("up", "right"), rt.events)

    def test_action_logs_only_final_result_and_upload_status(self):
        """Action replaces intermediate OCR logs with final summary and upload status."""
        rt = _FakeRuntime()
        result = PipelineResult(
            samples=[{"texts": ["测试商品"]}],
            shop_items=["测试商品"],
            publish_uploaded=True,
        )
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}]},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertTrue(ok)
        self.assertEqual(
            rt.logs,
            ["识别结果：测试商品", "是否上传到聚合站：是"],
        )

    def test_action_reports_not_uploaded_when_publish_skipped(self):
        """Action reports no upload when no publish step produced an upload."""
        rt = _FakeRuntime()
        result = PipelineResult()
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}]},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertTrue(ok)
        self.assertEqual(
            rt.logs,
            ["识别结果：（未识别到文字）", "是否上传到聚合站：否"],
        )

    def test_publish_connection_failure_keeps_pre_upload_summary(self):
        """Connection failures flag the publish error after logging the summary."""
        rt = _FakeRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ShopItemScanRunner(
                rt,
                name="publish_conn",
                history_dir=tmp,
                publish_identity={
                    "starCode": "TEST1234",
                    "authorUid": "123456789",
                    "authorName": "昵称",
                },
            )
            with patch(
                "obsyc.agent.shop_item_scan.recognize_shop_item",
                return_value=ShopItemRecognition("测试商品", ["测试商品"], "fallback"),
            ), patch(
                "obsyc.agent.shop_item_scan.publish_shop_items",
                side_effect=AggregatorConnectionError("timed out"),
            ):
                result = runner.run(
                    [
                        {"start_recognize": {"mode": "shop_item"}, "interval_s": 0.05},
                        {"action": "right", "seconds": 0.1},
                        {"publish_shop_items": {"catalog_check": False}},
                    ]
                )
        self.assertTrue(result.failed)
        self.assertTrue(result.publish_connection_failed)
        self.assertFalse(result.publish_uploaded)
        self.assertEqual(
            result.failure_reason,
            "聚合站连接失败，请检查网络后重新运行。",
        )
        self.assertIn("识别结果：测试商品", rt.logs)
        self.assertIn("扫描内容完毕，正在上传聚合站。", rt.logs)

    def test_action_logs_only_upload_status_when_summary_already_logged(self):
        """Action does not duplicate the summary already printed before upload."""
        rt = _FakeRuntime()
        result = PipelineResult(publish_uploaded=True, summary_logged=True)
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}]},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertTrue(ok)
        self.assertEqual(rt.logs, ["是否上传到聚合站：是"])

    def test_action_reports_connection_failure_and_returns_false(self):
        """Connection failure logs the requested message and fails the action."""
        rt = _FakeRuntime()
        result = PipelineResult(
            failed=True,
            failure_reason="聚合站连接失败，请检查网络后重新运行。",
            publish_connection_failed=True,
            summary_logged=True,
        )
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}]},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertFalse(ok)
        self.assertEqual(rt.logs, ["聚合站连接失败，请检查网络后重新运行。"])

    def test_action_warns_when_catalog_network_error_skips_upload(self):
        """Warns when a star code is set but catalog network failure skips upload."""
        rt = _FakeRuntime()
        result = PipelineResult(
            shop_items=["测试商品"],
            summary_logged=True,
            catalog_status="network_error",
        )
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}], "publish_star_code": "TEST1234"},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertTrue(ok)
        self.assertEqual(rt.logs, [
            "[警告] 聚合站目录校验网络异常，已跳过自动上传，未上传到聚合站。",
            "是否上传到聚合站：否",
        ])

    def test_action_warns_when_upload_fails_with_star_code(self):
        for reason in ("聚合站发布：上游返回 HTTP 503", "聚合站发布：已受理，勿重复发布"):
            with self.subTest(reason=reason):
                self._assert_publish_warning(reason)

    def _assert_publish_warning(self, reason):
        rt = _FakeRuntime()
        result = PipelineResult(
            failed=True,
            failure_reason=reason,
            publish_failed=True,
            summary_logged=True,
        )
        with patch(
            "obsyc.agent.action.shop_item_scan.Runtime", return_value=rt
        ), patch(
            "obsyc.agent.action.shop_item_scan.parse_custom_param",
            return_value={"steps": [{}], "publish_star_code": "TEST1234"},
        ), patch(
            "obsyc.agent.action.shop_item_scan.ShopItemScanRunner"
        ) as runner_cls:
            runner_cls.return_value.run.return_value = result
            ok = ShopItemScanAction.run.__wrapped__(
                ShopItemScanAction(),
                None,
                SimpleNamespace(custom_action_param="{}"),
            )
        self.assertFalse(ok)
        self.assertEqual(rt.logs, [
            f"[警告] {reason}。"
        ])

if __name__ == "__main__":
    unittest.main()
