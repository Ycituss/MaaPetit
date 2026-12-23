from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from maapetit import benchmark_worker as worker


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSession:
    def __init__(self, clock: _Clock, *, run_seconds: float = 0.012, load_seconds: float = 0.1,
                 fail_message: str | None = None) -> None:
        self.clock = clock
        self.run_seconds = run_seconds
        self.load_seconds = load_seconds
        self.backend_device = "cpu"
        self.device_label = "CPU"
        self.execution_provider = "CPUExecutionProvider"
        self.fail_message = fail_message
        self.closed = False
        self.calls = 0
        self.shapes: list[tuple[int, ...]] = []

    def run(self, blob, *, record: bool = True):
        self.calls += 1
        self.shapes.append(tuple(blob.shape))
        self.clock.advance(self.run_seconds)
        if self.fail_message is not None:
            raise RuntimeError(self.fail_message)
        return np.zeros((1, 2), dtype=np.float32)

    def close(self) -> None:
        self.closed = True


class BenchmarkWorkerStatsTests(unittest.TestCase):
    def test_summarize_samples_reports_percentiles_and_bounds(self) -> None:
        stats = worker.summarize_samples([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(stats["mean"], 25.0)
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 40.0)
        self.assertEqual(stats["p50"], 25.0)
        self.assertAlmostEqual(stats["p95"], 38.5)
        self.assertEqual(set(worker.summarize_samples([]).values()), {0.0})

    def test_pond_grade_thresholds_and_keys(self) -> None:
        self.assertEqual(worker.grade_pond_vision(40.0), "优秀")
        self.assertEqual(worker.grade_pond_vision(40.1), "良好")
        self.assertEqual(worker.grade_pond_vision(75.0), "良好")
        self.assertEqual(worker.grade_pond_vision(120.0), "一般")
        self.assertEqual(worker.grade_pond_vision(120.1), "偏慢")
        self.assertEqual(worker.grade_pond_vision(worker.POND_GRADE_THRESHOLDS[-1][0] + 1), "偏慢")
        self.assertEqual(worker.POND_GRADE_KEYS["偏慢"], "slow")

    def test_model_specs_reference_existing_models(self) -> None:
        keys = [spec.key for spec in worker.MODEL_SPECS]
        self.assertEqual(len(keys), len(set(keys)))
        for spec in worker.MODEL_SPECS:
            self.assertTrue((worker.app_root() / spec.relative_path).is_file(), spec.relative_path)
            self.assertEqual(spec.shape[:2], (1, 3))

    def test_summary_combines_typical_vision_pairs(self) -> None:
        def result(key: str, p50: float) -> worker.ModelResult:
            spec = worker._MODEL_BY_KEY[key]
            return worker.ModelResult(
                key=spec.key, label=spec.label, relative_path=spec.relative_path, shape=spec.shape,
                requested_backend="cpu", ok=True, mean_ms=p50, p50_ms=p50, p95_ms=p50, p99_ms=p50,
                min_ms=p50, max_ms=p50, iterations=3, warmup=1,
                actual_backend="ort:cpu", device="cpu", execution_provider="CPUExecutionProvider",
            )

        summary = worker._summarize_backend([result("fish_det", 30.0), result("inland_seg_v7", 20.0)])
        self.assertEqual(summary["pond_vision_ms"], 50.0)
        self.assertEqual(summary["pond_grade"], "良好")
        self.assertEqual(summary["pond_grade_key"], "good")
        failed = worker.ModelResult(
            key="fish_det", label="fish", relative_path="x", shape=(1, 3, 384, 640),
            requested_backend="cpu", ok=False, error="missing",
        )
        self.assertNotIn("coastal_vision_ms", worker._summarize_backend([failed, result("inland_seg_v7", 20.0)]))


class BenchmarkWorkerModelTests(unittest.TestCase):
    def _spec(self) -> worker.ModelSpec:
        return worker.ModelSpec("demo", "示例模型", "resource/model/demo.onnx", (1, 3, 16, 16))

    def _make_root(self, tmp: str) -> Path:
        root = Path(tmp)
        model = root / "resource" / "model" / "demo.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"fake onnx bytes")
        return root

    def test_benchmark_model_measures_warmup_and_iterations(self) -> None:
        clock = _Clock()
        session = _FakeSession(clock)
        captured: dict[str, object] = {}

        def factory(raw: bytes, **kwargs):
            captured["raw"] = raw
            captured.update(kwargs)
            clock.advance(session.load_seconds)
            return session

        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_root(tmp)
            result = worker.benchmark_model(
                self._spec(), root, backend="cpu", iterations=4, warmup=2, timer=clock, session_factory=factory,
            )

        self.assertTrue(result.ok, result.error)
        self.assertAlmostEqual(result.load_ms, 100.0, places=3)
        self.assertAlmostEqual(result.p50_ms, 12.0, places=3)
        self.assertEqual(result.actual_backend, "ort:cpu")
        self.assertEqual(result.device, "CPU")
        self.assertEqual(session.calls, 6)
        self.assertTrue(session.closed)
        self.assertEqual(captured["warmup_shape"], (1, 3, 16, 16))
        self.assertEqual(captured["model_id"], "demo")
        self.assertEqual(session.shapes[0], (1, 3, 16, 16))

    def test_benchmark_model_reports_missing_invalid_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = worker.benchmark_model(
                self._spec(), root, backend="cpu", iterations=2, warmup=0,
                timer=_Clock(), session_factory=lambda *a, **k: _FakeSession(_Clock()),
            )
            self.assertFalse(missing.ok)
            self.assertIn("找不到模型文件", missing.error or "")
            self.assertNotIn(tmp, missing.error or "")

            root = self._make_root(tmp)
            bad = worker.benchmark_model(
                self._spec(), root, backend="cpu", iterations=0, warmup=0,
                timer=_Clock(), session_factory=lambda *a, **k: _FakeSession(_Clock()),
            )
            self.assertFalse(bad.ok)
            self.assertIn("iterations", bad.error or "")

            clock = _Clock()
            session = _FakeSession(clock, fail_message="boom")
            failed = worker.benchmark_model(
                self._spec(), root, backend="cpu", iterations=1, warmup=0,
                timer=clock, session_factory=lambda *a, **k: session,
            )
            self.assertFalse(failed.ok)
            self.assertIn("boom", failed.error or "")
            self.assertTrue(session.closed)

            none = worker.benchmark_model(
                self._spec(), root, backend="directml", iterations=1, warmup=0,
                timer=_Clock(), session_factory=lambda *a, **k: None,
            )
            self.assertFalse(none.ok)
            self.assertIn("ONNX Runtime", none.error or "")

    def test_report_serializes_to_json_compatible_dict(self) -> None:
        report = worker.BenchmarkReport(
            environment={"app_version": "test", "python": "3.12"},
            backends=(),
            iterations=2,
            warmup=1,
            selected_models=("reticle_cls",),
            comparison=(),
            generated_at="2026-01-01T00:00:00+08:00",
        )
        payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["options"]["models"], ["reticle_cls"])
        self.assertEqual(payload["backends"], {})
        self.assertNotIn("root", payload)
        self.assertNotIn("onnxruntime_path", payload["environment"])
        self.assertNotIn("models_dir", payload["environment"])

    def test_environment_and_errors_never_expose_host_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = worker._environment_info(root, None)
            self.assertNotIn("onnxruntime_path", env)
            self.assertNotIn("models_dir", env)
            text = f"failed at {root}/resource/model/demo.onnx"
            redacted = worker._redact_paths(text, root)
            self.assertNotIn(str(root), redacted)
            self.assertIn("./resource/model/demo.onnx", redacted)

    def test_fallback_session_reports_cpu_device_label(self) -> None:
        class StaleLabelSession(_FakeSession):
            def __init__(self, clock: _Clock) -> None:
                super().__init__(clock)
                self.backend_device = "cpu"
                del self.device_label
                self._device_label = "DirectML GPU 0 - Test GPU"

        clock = _Clock()
        session = StaleLabelSession(clock)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_root(tmp)
            result = worker.benchmark_model(
                self._spec(), root, backend="directml", iterations=1, warmup=0,
                timer=clock, session_factory=lambda *a, **k: session,
            )
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.actual_backend, "ort:cpu")
        self.assertEqual(result.device, "CPU")

    def test_find_onnxruntime_library_reuses_shared_lookup(self) -> None:
        from unittest.mock import patch

        with patch(
            "maapetit.agent.ort_ctypes.find_onnxruntime_dll", return_value=Path("/tmp/ort.so"),
        ) as finder:
            self.assertEqual(worker._find_onnxruntime_library(Path("/tmp/root")), Path("/tmp/ort.so"))
        finder.assert_called_once_with(root=Path("/tmp/root"))


if __name__ == "__main__":
    unittest.main()
