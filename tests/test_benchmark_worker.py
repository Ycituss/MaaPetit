from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from obsyc import benchmark_worker as worker


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSession:
    def __init__(
        self,
        clock: _Clock,
        *,
        run_seconds: float = 0.012,
        load_seconds: float = 0.1,
        fail_message: str | None = None,
        backend_device: str = "cpu",
        device_label: str = "CPU",
        execution_provider: str | None = None,
        fallback_after: int | None = None,
    ) -> None:
        self.clock = clock
        self.run_seconds = run_seconds
        self.load_seconds = load_seconds
        self.backend_device = backend_device
        self.device_label = device_label
        self.execution_provider = execution_provider or (
            "DmlExecutionProvider" if backend_device.startswith("dml") else "CPUExecutionProvider"
        )
        self.fallback_after = fallback_after
        self.fail_message = fail_message
        self.closed = False
        self.calls = 0
        self.shapes: list[tuple[int, ...]] = []

    def run(self, blob, *, record: bool = True):
        self.calls += 1
        self.shapes.append(tuple(blob.shape))
        self.clock.advance(self.run_seconds)
        if self.fallback_after is not None and self.calls >= self.fallback_after:
            self.backend_device = "cpu"
            self.device_label = "CPU"
            self.execution_provider = "CPUExecutionProvider"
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
        fallback_dml = worker.ModelResult(
            key="fish_det", label="fish", relative_path="x", shape=(1, 3, 384, 640),
            requested_backend="directml", ok=True, p50_ms=30.0,
            actual_backend="ort:cpu", device="CPU", fallback_to_cpu=True,
        )
        dml_seg = worker.ModelResult(
            key="inland_seg_v7", label="seg", relative_path="y", shape=(1, 3, 288, 480),
            requested_backend="directml", ok=True, p50_ms=20.0,
            actual_backend="ort:dml:0", device="DirectML GPU 0",
        )
        dml_summary = worker._summarize_backend([fallback_dml, dml_seg])
        self.assertNotIn("pond_vision_ms", dml_summary)
        self.assertIn("inland_v7_ms", dml_summary)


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
            self.assertEqual(missing.error_code, "model_missing")
            self.assertIn("找不到模型文件", missing.error or "")
            self.assertNotIn(tmp, missing.error or "")

            root = self._make_root(tmp)
            bad = worker.benchmark_model(
                self._spec(), root, backend="cpu", iterations=0, warmup=0,
                timer=_Clock(), session_factory=lambda *a, **k: _FakeSession(_Clock()),
            )
            self.assertFalse(bad.ok)
            self.assertEqual(bad.error_code, "invalid_iterations")
            self.assertIn("iterations", bad.error or "")

            clock = _Clock()
            session = _FakeSession(clock, fail_message="boom at C:/Users/O'Neil\\secret.onnx")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                failed = worker.benchmark_model(
                    self._spec(), root, backend="cpu", iterations=1, warmup=0,
                    timer=clock, session_factory=lambda *a, **k: session,
                )
            self.assertFalse(failed.ok)
            self.assertEqual(failed.error_code, "inference_failed")
            self.assertEqual(failed.error, "模型推理失败，详情见本机日志。")
            self.assertNotIn("boom", failed.error or "")
            self.assertNotIn("O'Neil", failed.error or "")
            # Full exception detail is written to the local host log (stderr) only.
            self.assertIn("boom at C:/Users/O'Neil\\secret.onnx", stderr.getvalue())
            self.assertTrue(session.closed)

            none = worker.benchmark_model(
                self._spec(), root, backend="directml", iterations=1, warmup=0,
                timer=_Clock(), session_factory=lambda *a, **k: None,
            )
            self.assertFalse(none.ok)
            self.assertEqual(none.error_code, "ort_unavailable")
            self.assertIn("ONNX Runtime", none.error or "")

    def test_session_creation_failure_is_controlled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_root(tmp)

            def failing_factory(raw: bytes, **kwargs):
                raise RuntimeError("无法打开/home/alice/model.onnx at C:/Users/O'Neil\\x")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                result = worker.benchmark_model(
                    self._spec(), root, backend="cpu", iterations=1, warmup=0,
                    timer=_Clock(), session_factory=failing_factory,
                )
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "session_failed")
        self.assertEqual(result.error, "模型会话创建失败，详情见本机日志。")
        self.assertNotIn("alice", result.error or "")
        self.assertNotIn("O'Neil", result.error or "")
        self.assertIn("/home/alice/model.onnx", stderr.getvalue())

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
            outside = worker._redact_paths(
                "failed at 'C:/Program Files/Python/python.exe' or /home/user/model.onnx",
                root,
            )
            self.assertNotIn("Program Files", outside)
            self.assertNotIn("/home/user", outside)
            self.assertNotIn("python.exe", outside)
            self.assertIn("<path>", outside)
            # Single quotes inside a Windows path and CJK text before a POSIX path.
            quoted = worker._redact_paths(
                "failed at C:/Users/O'Neil\\AppData\\Local\\Temp\\model.onnx", root
            )
            self.assertNotIn("O'Neil", quoted)
            self.assertNotIn("AppData", quoted)
            self.assertNotIn("model.onnx", quoted)
            prefixed = worker._redact_paths("无法打开/home/alice/model.onnx", root)
            self.assertNotIn("/home/alice", prefixed)
            self.assertNotIn("model.onnx", prefixed)
            self.assertIn("<path>", prefixed)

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
            "obsyc.agent.ort_ctypes.find_onnxruntime_dll", return_value=Path("/tmp/ort.so"),
        ) as finder:
            self.assertEqual(worker._find_onnxruntime_library(Path("/tmp/root")), Path("/tmp/ort.so"))
        finder.assert_called_once_with(root=Path("/tmp/root"))


class BenchmarkWorkerComparisonTests(unittest.TestCase):
    def _specs(self) -> tuple[worker.ModelSpec, worker.ModelSpec]:
        return (
            worker.ModelSpec("model_a", "模型 A", "resource/model/a.onnx", (1, 3, 16, 16)),
            worker.ModelSpec("model_b", "模型 B", "resource/model/b.onnx", (1, 3, 16, 16)),
        )

    def _run(self, modes: dict[str, str]) -> tuple[worker.BenchmarkReport, list[dict[str, object]]]:
        specs = self._specs()
        clock = _Clock()
        captured_env: list[dict[str, object]] = []

        def factory(raw: bytes, **kwargs):
            is_dml = os.environ.get("OBSYC_ORT_DML") == "1"
            model_id = str(kwargs["model_id"])
            captured_env.append({
                "model": model_id,
                "dml": is_dml,
                "device": os.environ.get("OBSYC_DML_DEVICE_ID"),
            })
            if not is_dml:
                return _FakeSession(clock, run_seconds=0.030)
            mode = modes[model_id]
            if mode == "dml":
                return _FakeSession(
                    clock, run_seconds=0.010,
                    backend_device="dml:0", device_label="DirectML GPU 0 - Fake",
                )
            if mode == "mid":
                return _FakeSession(
                    clock, run_seconds=0.010,
                    backend_device="dml:0", device_label="DirectML GPU 0 - Fake",
                    fallback_after=2,
                )
            return _FakeSession(clock, run_seconds=0.020)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for spec in specs:
                path = root / spec.relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fake onnx bytes")
            with (
                patch.object(worker, "MODEL_SPECS", specs),
                patch.object(worker, "_MODEL_BY_KEY", {spec.key: spec for spec in specs}),
                patch.object(worker, "_find_onnxruntime_library", return_value=None),
            ):
                report = worker.run_benchmark(
                    root=root,
                    iterations=3,
                    warmup=0,
                    backends=("cpu", "directml"),
                    dml_device="gpu-id-xyz",
                    timer=clock,
                    session_factory=factory,
                )
        return report, captured_env

    def test_all_fallback_models_are_not_comparable(self) -> None:
        report, captured = self._run({"model_a": "cpu", "model_b": "cpu"})
        dml = report.backends[1]
        self.assertTrue(all(model.fallback_to_cpu for model in dml.models))
        self.assertEqual(len(report.comparison), 2)
        for row in report.comparison:
            self.assertEqual(row["faster"], "fallback")
            self.assertIsNone(row["speedup"])
            self.assertIsNone(row["directml_p50_ms"])
        dml_env = {item["device"] for item in captured if item["dml"]}
        self.assertEqual(dml_env, {"gpu-id-xyz"})
        cpu_env = {item["device"] for item in captured if not item["dml"]}
        self.assertEqual(cpu_env, {None})

    def test_partial_fallback_only_compares_gpu_models(self) -> None:
        report, _ = self._run({"model_a": "dml", "model_b": "cpu"})
        rows = {row["key"]: row for row in report.comparison}
        self.assertEqual(rows["model_a"]["faster"], "directml")
        self.assertAlmostEqual(rows["model_a"]["speedup"], 3.0, places=2)
        self.assertEqual(rows["model_b"]["faster"], "fallback")
        self.assertIsNone(rows["model_b"]["speedup"])
        dml_models = {model.key: model for model in report.backends[1].models}
        self.assertFalse(dml_models["model_a"].fallback_to_cpu)
        self.assertEqual(dml_models["model_a"].fallback_reason, "")
        self.assertTrue(dml_models["model_b"].fallback_to_cpu)
        self.assertEqual(dml_models["model_b"].fallback_reason, "init")
        self.assertIn("以下模型的 DirectML 初始化失败并回退 CPU", " ".join(report.backends[1].warnings))

    def test_mid_timing_fallback_is_marked_not_comparable(self) -> None:
        report, _ = self._run({"model_a": "mid", "model_b": "dml"})
        rows = {row["key"]: row for row in report.comparison}
        dml_models = {model.key: model for model in report.backends[1].models}
        self.assertTrue(dml_models["model_a"].fallback_to_cpu)
        self.assertEqual(dml_models["model_a"].actual_backend, "ort:cpu")
        self.assertEqual(dml_models["model_a"].device, "CPU")
        self.assertEqual(dml_models["model_a"].fallback_reason, "runtime")
        self.assertEqual(rows["model_a"]["faster"], "fallback")
        self.assertIsNone(rows["model_a"]["speedup"])
        self.assertEqual(rows["model_b"]["faster"], "directml")
        self.assertIn("以下模型在运行中途回退 CPU: model_a", " ".join(report.backends[1].warnings))

    def test_report_nested_model_errors_never_expose_raw_exceptions(self) -> None:
        report, _ = self._run({"model_a": "cpu", "model_b": "cpu"})
        payload = json.dumps(report.to_dict(), ensure_ascii=False)
        models = report.to_dict()["backends"]["cpu"]["models"]
        for model in models:
            self.assertTrue(model["ok"])
            self.assertEqual(model["fallback_reason"], "")
        self.assertNotIn("root", payload)
        # Failed models carry stable codes and controlled summaries only.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = worker.ModelSpec("demo", "示例模型", "resource/model/demo.onnx", (1, 3, 16, 16))
            model_path = root / spec.relative_path
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"fake")

            def failing_factory(raw: bytes, **kwargs):
                raise RuntimeError(
                    "无法打开/home/alice/model.onnx or C:/Users/O'Neil\\AppData\\x.onnx"
                )

            clock = _Clock()
            stderr = io.StringIO()
            with (
                redirect_stderr(stderr),
                patch.object(worker, "MODEL_SPECS", (spec,)),
                patch.object(worker, "_MODEL_BY_KEY", {spec.key: spec}),
                patch.object(worker, "_find_onnxruntime_library", return_value=None),
            ):
                failed_report = worker.run_benchmark(
                    root=root,
                    iterations=1,
                    warmup=0,
                    backends=("cpu",),
                    timer=clock,
                    session_factory=failing_factory,
                )
        nested = json.loads(json.dumps(failed_report.to_dict(), ensure_ascii=False))
        failed_model = nested["backends"]["cpu"]["models"][0]
        self.assertFalse(failed_model["ok"])
        self.assertEqual(failed_model["error_code"], "session_failed")
        self.assertEqual(failed_model["error"], "模型会话创建失败，详情见本机日志。")
        serialized = json.dumps(nested, ensure_ascii=False)
        for leaked in ("/home/alice", "O'Neil", "AppData", "RuntimeError"):
            self.assertNotIn(leaked, serialized)
        self.assertIn("/home/alice", stderr.getvalue())

    def test_dml_device_is_injected_only_for_directml_backend(self) -> None:
        report, captured = self._run({"model_a": "dml", "model_b": "dml"})
        self.assertEqual(report.backends[0].backend, "cpu")
        self.assertEqual(report.backends[1].backend, "directml")
        self.assertTrue(all(item["device"] == "gpu-id-xyz" for item in captured if item["dml"]))
        self.assertTrue(all(item["device"] is None for item in captured if not item["dml"]))


if __name__ == "__main__":
    unittest.main()
