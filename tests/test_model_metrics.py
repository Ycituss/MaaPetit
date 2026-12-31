from __future__ import annotations

import os
import random
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent.coastal_ai import (
    FISH_MODEL_PATH,
    _Cv2ModelNet,
    _infer_net,
    _model_id_from_path,
)
import obsyc.agent.model_metrics as model_metrics
import obsyc.agent.ort_ctypes as ort_ctypes
from obsyc.agent import message_log
from obsyc.agent import registration as registration
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.model_metrics import (
    SAMPLE_CAP,
    ColdOnce,
    ModelMetrics,
    format_model_metrics,
    model_metrics_scope,
    run_with_metrics,
)


class TestModelMetrics(unittest.TestCase):
    def setUp(self) -> None:
        # Tests validate the enabled path by default; switch-specific tests
        # override OBSYC_MODEL_METRICS explicitly.
        env = patch.dict(os.environ, {"OBSYC_MODEL_METRICS": "1"})
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def _start(metrics: ModelMetrics, model_id: str = "fish/fish_det", backend: str = "ort:cpu"):
        attempt = metrics.begin(model_id, backend)
        assert attempt is not None
        return attempt

    def test_attempt_statuses_are_exact(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1))
        self._start(metrics).finish("success")
        self._start(metrics).finish("error")
        self._start(metrics).finish("cancelled")
        state = metrics.snapshot()[("fish/fish_det", "ort:cpu")]
        self.assertEqual(state["attempts"], 3)
        self.assertEqual(state["success"], 1)
        self.assertEqual(state["errors"], 1)
        self.assertEqual(state["cancelled"], 1)
        self.assertEqual(state["abandoned"], 0)
        self.assertEqual(
            state["attempts"],
            state["success"] + state["errors"] + state["cancelled"] + state["abandoned"],
        )

    def test_drain_does_not_reopen_closed_metrics(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1))
        metrics.close()
        metrics.drain()
        self.assertTrue(metrics.closed)

    def test_close_marks_inflight_abandoned_and_ignores_late_finish(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1))
        attempt = self._start(metrics)
        metrics.close()
        attempt.finish("success")
        state = metrics.snapshot()[("fish/fish_det", "ort:cpu")]
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["success"], 0)
        self.assertEqual(state["abandoned"], 1)

    def test_percentiles_use_injected_clock(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        metrics = ModelMetrics(rng=random.Random(1), clock=clock)
        for millis in (10, 20, 30, 40, 50):
            attempt = self._start(metrics)
            now += millis / 1000.0
            attempt.finish("success")
        state = metrics.snapshot()[("fish/fish_det", "ort:cpu")]
        self.assertAlmostEqual(state["p50_ms"], 30.0)
        self.assertAlmostEqual(state["p95_ms"], 50.0)

    def test_samples_are_bounded_and_p95_reported_as_estimated(self) -> None:
        global_state = random.getstate()
        self.addCleanup(random.setstate, global_state)
        rng = random.Random(1)
        initial_state = rng.getstate()
        metrics = ModelMetrics(rng=rng)
        for _ in range(SAMPLE_CAP + 3):
            self._start(metrics).finish("success")
        self.assertNotEqual(rng.getstate(), initial_state)
        self.assertEqual(random.getstate(), global_state)
        state = metrics.snapshot()[("fish/fish_det", "ort:cpu")]
        self.assertEqual(state["success"], SAMPLE_CAP + 3)
        self.assertEqual(state["sample_n"], SAMPLE_CAP)
        self.assertTrue(state["estimated"])
        text = format_model_metrics(metrics.snapshot())
        self.assertIn("≈p95=", text)

    def test_format_skips_percentiles_when_all_failed(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1))
        self._start(metrics).finish("error")
        text = format_model_metrics(metrics.snapshot(), action="test")
        self.assertIn("attempts=1", text)
        self.assertIn("errors=1", text)
        self.assertNotIn("p50=", text)

    def test_nested_scope_reuses_parent(self) -> None:
        with model_metrics_scope() as outer:
            with model_metrics_scope() as inner:
                self.assertIs(inner, outer)
        self.assertIs(outer.closed, True)

    def test_scope_flushes_one_summary(self) -> None:
        flushed: list[str] = []
        with model_metrics_scope(action="unit", flush=flushed.append):
            run_with_metrics("ocr/rec", "ort:cpu", lambda: 1)
        self.assertEqual(len(flushed), 1)
        self.assertIn("action=unit", flushed[0])
        self.assertIn("attempts=1", flushed[0])

    def test_agent_recognition_gets_its_own_metrics_scope(self) -> None:
        token = registration._LOCAL_REGISTRATION.set(True)
        flushed: list[str] = []
        try:
            @registration.agent_recognition("test.recognition_metrics")
            class Probe:
                def analyze(self, _context, _argv):
                    run_with_metrics("ocr/rec", "ort:cpu", lambda: 1)
                    return None

            context = SimpleNamespace(tasker=None)
            argv = SimpleNamespace(task_detail=None, image=None, node_name="recognize")
            with patch.object(model_metrics, "_flush_default", side_effect=flushed.append):
                self.assertIsNone(Probe().analyze(context, argv))
        finally:
            registration._LOCAL_REGISTRATION.reset(token)
            registration._RECOGNITION_TYPES.pop("test.recognition_metrics", None)
        self.assertEqual(len(flushed), 1)
        self.assertIn("action=recognize", flushed[0])
        self.assertIn("attempts=1", flushed[0])

    def test_run_with_metrics_records_success_and_reraised_error(self) -> None:
        def failed() -> None:
            raise ValueError("model failed")

        with model_metrics_scope() as scope:
            self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 7), 7)
            with self.assertRaises(ValueError):
                run_with_metrics("ocr/rec", "ort:cpu", failed)
        state = scope.snapshot()[("ocr/rec", "ort:cpu")]
        self.assertEqual(state["success"], 1)
        self.assertEqual(state["errors"], 1)

    def test_outer_stop_after_success_does_not_rewrite_history(self) -> None:
        with model_metrics_scope() as scope:
            self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 1), 1)
            with self.assertRaises(TaskStopped):
                raise TaskStopped("任务已停止。")
        state = scope.snapshot()[("ocr/rec", "ort:cpu")]
        self.assertEqual(state["success"], 1)
        self.assertEqual(state["cancelled"], 0)

    def test_task_stopped_counts_as_cancelled(self) -> None:
        def stopped() -> None:
            raise TaskStopped("任务已停止。")

        with model_metrics_scope() as scope:
            with self.assertRaises(TaskStopped):
                run_with_metrics("ocr/rec", "ort:cpu", stopped)
        state = scope.snapshot()[("ocr/rec", "ort:cpu")]
        self.assertEqual(state["cancelled"], 1)
        self.assertEqual(state["errors"], 0)

    def test_reservoir_preserves_global_random_state_with_metrics_on_or_off(self) -> None:
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        for enabled in ("0", "1"):
            with self.subTest(enabled=enabled), patch.dict(os.environ, {"OBSYC_MODEL_METRICS": enabled}):
                reports = []
                with model_metrics_scope(flush=reports.append) as metrics:
                    for _ in range(SAMPLE_CAP + 1):
                        run_with_metrics("ocr/rec", "ort:cpu", lambda: 7)
                self.assertEqual(bool(reports), enabled == "1")
                if metrics is not None:
                    stats = metrics.snapshot()[("ocr/rec", "ort:cpu")]
                    self.assertEqual(stats["success"], SAMPLE_CAP + 1)
                    self.assertEqual(stats["sample_n"], SAMPLE_CAP)
                    self.assertTrue(stats["estimated"])
                self.assertEqual(random.getstate(), state)

    def test_environment_switch_is_read_at_runtime(self) -> None:
        with patch.dict(os.environ, {"OBSYC_MODEL_METRICS": "0"}):
            with model_metrics_scope() as scope:
                self.assertIsNone(scope)
                self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 7), 7)
                self.assertFalse(model_metrics._read_enabled())
        with patch.dict(os.environ, {"OBSYC_MODEL_METRICS": "1"}):
            self.assertTrue(model_metrics._read_enabled())
            with model_metrics_scope() as scope:
                self.assertIsNotNone(scope)

    def test_metrics_start_failure_does_not_change_result(self) -> None:
        with model_metrics_scope() as scope:
            with patch.object(scope, "begin", side_effect=RuntimeError("metrics failed")):
                self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 11), 11)

    def test_metrics_finish_failure_does_not_change_result(self) -> None:
        with model_metrics_scope() as scope:
            with patch.object(scope, "_finish", side_effect=RuntimeError("metrics failed")):
                self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 12), 12)

    def test_environment_switch_values(self) -> None:
        for raw in ("0", "false", "FALSE", "off", "no"):
            with patch.dict(os.environ, {"OBSYC_MODEL_METRICS": raw}):
                self.assertFalse(model_metrics._read_enabled())
        for raw in ("1", "true", "", "on"):
            with patch.dict(os.environ, {"OBSYC_MODEL_METRICS": raw}):
                self.assertTrue(model_metrics._read_enabled())

    def test_disabled_environment_does_not_create_attempts(self) -> None:
        with patch.dict(os.environ, {"OBSYC_MODEL_METRICS": "0"}):
            with patch.object(model_metrics, "_begin_unattributed") as begin_unattributed:
                with model_metrics_scope() as scope:
                    self.assertIsNone(scope)
                    self.assertEqual(run_with_metrics("ocr/rec", "ort:cpu", lambda: 7), 7)
                begin_unattributed.assert_not_called()

    def test_unattributed_bucket_cap_evicts_oldest(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1), max_buckets=3)
        for index in range(4):
            self._start(metrics, f"model/{index}").finish("success")
        snapshot = metrics.snapshot()
        self.assertEqual(len(snapshot), 3)
        self.assertNotIn(("model/0", "ort:cpu"), snapshot)
        self.assertIn(("model/3", "ort:cpu"), snapshot)

    def test_evicted_inflight_bucket_does_not_leak_into_recreated_key(self) -> None:
        metrics = ModelMetrics(rng=random.Random(1), max_buckets=1)
        old = self._start(metrics, "model/A")
        self._start(metrics, "model/B")  # evicts A while old is in flight
        new = self._start(metrics, "model/A")  # evicts B, rebuilds A
        old.finish("success")
        new.finish("success")
        state = metrics.snapshot()[("model/A", "ort:cpu")]
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["success"], 1)

    def test_cold_attempt_is_marked_without_changing_result(self) -> None:
        with model_metrics_scope() as scope:
            self.assertEqual(
                run_with_metrics("ocr/rec", "ort:cpu", lambda: 9, cold=True),
                9,
            )
        state = scope.snapshot()[("ocr/rec", "ort:cpu")]
        self.assertEqual(state["cold"], 1)
        self.assertEqual(state["success"], 1)

    def test_raw_cv2_net_is_counted_without_changing_forward(self) -> None:
        class RawNet:
            def __init__(self) -> None:
                self.calls = 0

            def setInput(self, blob: np.ndarray) -> None:
                self.blob = blob

            def forward(self) -> np.ndarray:
                self.calls += 1
                return np.zeros((1,), dtype=np.float32)

        net = RawNet()
        blob = np.zeros((1, 3, 2, 2), dtype=np.float32)
        with model_metrics_scope() as scope:
            result = _infer_net(net, blob)
        self.assertEqual(result.shape, (1,))
        self.assertEqual(net.calls, 1)
        state = scope.snapshot()[("unattributed", "cv2")]
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["success"], 1)

    def test_cv2_wrapper_marks_only_first_call_cold(self) -> None:
        class RawNet:
            def setInput(self, blob: np.ndarray) -> None:
                self.blob = blob

            def forward(self) -> np.ndarray:
                return np.zeros((1,), dtype=np.float32)

        net = _Cv2ModelNet("cv2/test", RawNet())
        blob = np.zeros((1, 3, 2, 2), dtype=np.float32)
        with model_metrics_scope() as scope:
            net.run(blob)
            net.run(blob)
        state = scope.snapshot()[("cv2/test", "cv2")]
        self.assertEqual(state["success"], 2)
        self.assertEqual(state["cold"], 1)

    def test_ort_session_consumes_cold_atomically(self) -> None:
        session = object.__new__(ort_ctypes.OrtCtypesSession)
        session._lock = threading.Lock()
        session._cold = ColdOnce()
        session.model_id = "ort/test"
        session.backend_device = "cpu"
        session._run_impl = lambda blob: blob

        results: list[bool] = []
        barrier = threading.Barrier(4)

        def consume() -> None:
            barrier.wait()
            results.append(session._cold.consume())

        threads = [threading.Thread(target=consume) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results.count(True), 1)

    def test_ort_session_passes_cold_only_once_and_warmup_consumes_it(self) -> None:
        session = object.__new__(ort_ctypes.OrtCtypesSession)
        session._lock = threading.Lock()
        session._cold = ColdOnce()
        session.model_id = "ort/test"
        session.backend_device = "cpu"
        session._run_impl = lambda blob: blob
        calls: list[bool] = []

        def captured(_model_id, _backend, fn, *, cold=False):
            calls.append(cold)
            return fn()

        with patch.object(ort_ctypes, "run_with_metrics", captured):
            session.run(object(), record=False)
            session.run(object())
            session.run(object())
        self.assertEqual(calls, [False, False])

        warm = object.__new__(ort_ctypes.OrtCtypesSession)
        warm._lock = threading.Lock()
        warm._cold = ColdOnce()
        warm.model_id = "ort/test"
        warm.backend_device = "cpu"
        warm._run_impl = lambda blob: blob
        with patch.object(ort_ctypes, "run_with_metrics", captured):
            warm.run(object())
            warm.run(object())
        self.assertEqual(calls[-2:], [True, False])

    def test_model_hud_summary_is_chunked(self) -> None:
        lines = ["[模型推理] action=test"]
        lines.extend(
            f"model=model/{index} backend=cpu attempts=1 success=1 errors=0 "
            f"cancelled=0 abandoned=0 cold=0 ok_total_s=0.001 p50=1.00ms p95=2.00ms"
            for index in range(10)
        )
        text = "\n".join(lines)
        chunks = message_log._model_hud_chunks(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= message_log._HUD_MODEL_CHUNK_CHARS for chunk in chunks))
        self.assertEqual("\n".join(chunks), text)

    def test_runtime_ocr_records_high_level_ocr_call(self) -> None:
        class Context:
            def __init__(self) -> None:
                self.calls = 0

            def run_recognition(self, _name, _image, _override):
                self.calls += 1
                return None

        runtime = object.__new__(Runtime)
        runtime.context = Context()
        runtime.frame_viewport = None
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with model_metrics_scope() as scope:
            self.assertEqual(runtime.ocr(frame=frame), [])
        state = scope.snapshot()[("ocr_runtime", "obsyc:ocr")]
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["success"], 1)
        self.assertEqual(runtime.context.calls, 1)

    def test_model_id_comes_from_model_relative_path(self) -> None:
        self.assertEqual(_model_id_from_path(FISH_MODEL_PATH), "fish/fish_det")


if __name__ == "__main__":
    unittest.main()
