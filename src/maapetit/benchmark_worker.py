"""Internal worker for the in-app MaaPetit inference benchmark.

Invoked by the desktop/Web host through ``python -m maapetit.benchmark_worker``;
it reuses MaaFramework's bundled ONNX Runtime and the models under
``resource/model`` and prints one JSON report on stdout. Not a public CLI tool.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from maapetit.paths import app_root


SCHEMA_VERSION = 1
DEFAULT_ITERATIONS = 20
DEFAULT_WARMUP = 3

# Reference thresholds for one typical pond vision pass (inland v7 + fish_det),
# in milliseconds. They only compare raw model inference across machines.
POND_GRADE_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (40.0, "优秀"),
    (75.0, "良好"),
    (120.0, "一般"),
)
POND_SLOW_GRADE = "偏慢"
POND_GRADE_KEYS = {"优秀": "excellent", "良好": "good", "一般": "average", "偏慢": "slow"}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    relative_path: str
    shape: tuple[int, int, int, int]


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("fish_det", "鱼影检测", "resource/model/fish/fish_det.onnx", (1, 3, 384, 640)),
    ModelSpec("inland_seg_v7", "鱼塘白线分割 v7", "resource/model/inland/inland_seg.onnx", (1, 3, 288, 480)),
    ModelSpec("inland_seg_v6", "鱼塘白线分割 v6", "resource/model/inland/inland_seg_v6.onnx", (1, 3, 288, 480)),
    ModelSpec("inland_seg_v4", "鱼塘白线分割 v4", "resource/model/inland/inland_seg_v4.onnx", (1, 3, 192, 320)),
    ModelSpec("coastal_seg", "海岸分割", "resource/model/coastal/coastal_seg.onnx", (1, 3, 192, 320)),
    ModelSpec("chop_tile_seg", "砍树点分割", "resource/model/tree/chop_tile_seg.onnx", (1, 3, 288, 480)),
    ModelSpec("reticle_cls", "准星四分类", "resource/model/coastal/reticle_cls.onnx", (1, 3, 96, 96)),
)
_MODEL_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


@dataclass(frozen=True)
class ModelResult:
    key: str
    label: str
    relative_path: str
    shape: tuple[int, int, int, int]
    requested_backend: str
    ok: bool
    load_ms: float = 0.0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    iterations: int = 0
    warmup: int = 0
    actual_backend: str = ""
    device: str = ""
    execution_provider: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "key": self.key,
            "label": self.label,
            "relative_path": self.relative_path,
            "shape": list(self.shape),
            "requested_backend": self.requested_backend,
            "ok": self.ok,
            "iterations": self.iterations,
            "warmup": self.warmup,
            "load_ms": round(self.load_ms, 3),
        }
        if self.ok:
            data.update(
                {
                    "mean_ms": round(self.mean_ms, 3),
                    "p50_ms": round(self.p50_ms, 3),
                    "p95_ms": round(self.p95_ms, 3),
                    "p99_ms": round(self.p99_ms, 3),
                    "min_ms": round(self.min_ms, 3),
                    "max_ms": round(self.max_ms, 3),
                    "actual_backend": self.actual_backend,
                    "device": self.device,
                    "execution_provider": self.execution_provider,
                }
            )
        else:
            data["error"] = self.error or "未知错误"
        return data


@dataclass(frozen=True)
class BackendReport:
    backend: str
    models: tuple[ModelResult, ...]
    summary: dict[str, Any]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "models": [result.to_dict() for result in self.models],
            "summary": self.summary,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    root: Path
    environment: dict[str, Any]
    backends: tuple[BackendReport, ...]
    iterations: int
    warmup: int
    selected_models: tuple[str, ...]
    comparison: tuple[dict[str, Any], ...] = ()
    generated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "maapetit.benchmark",
            "generated_at": self.generated_at,
            "root": str(self.root),
            "environment": self.environment,
            "options": {
                "iterations": self.iterations,
                "warmup": self.warmup,
                "models": list(self.selected_models),
            },
            "backends": {report.backend: report.to_dict() for report in self.backends},
            "comparison": list(self.comparison),
        }


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * max(0.0, min(1.0, fraction))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower]) * (1.0 - weight) + float(sorted_values[upper]) * weight


def summarize_samples(samples_ms: Sequence[float]) -> dict[str, float]:
    """Return mean/min/max and p50/p95/p99 for absolute latency samples (ms)."""
    if not samples_ms:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(float(value) for value in samples_ms)
    return {
        "mean": sum(ordered) / len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
    }


def grade_pond_vision(p50_ms: float) -> str:
    for threshold, grade in POND_GRADE_THRESHOLDS:
        if p50_ms <= threshold:
            return grade
    return POND_SLOW_GRADE


def _model_input(shape: tuple[int, ...]) -> Any:
    import numpy as np

    return np.random.default_rng(0).random(shape, dtype=np.float32)


def benchmark_model(
    spec: ModelSpec,
    root: Path,
    *,
    backend: str,
    iterations: int,
    warmup: int,
    dll_path: Path | str | None = None,
    timer: Callable[[], float] = time.perf_counter,
    session_factory: Callable[..., Any] | None = None,
) -> ModelResult:
    """Benchmark one model using the selected backend and return its statistics."""
    model_path = root / spec.relative_path

    def make_result(
        *,
        ok: bool,
        load_ms: float = 0.0,
        mean_ms: float = 0.0,
        p50_ms: float = 0.0,
        p95_ms: float = 0.0,
        p99_ms: float = 0.0,
        min_ms: float = 0.0,
        max_ms: float = 0.0,
        actual_backend: str = "",
        device: str = "",
        execution_provider: str = "",
        error: str | None = None,
    ) -> ModelResult:
        return ModelResult(
            key=spec.key,
            label=spec.label,
            relative_path=spec.relative_path,
            shape=spec.shape,
            requested_backend=backend,
            ok=ok,
            load_ms=load_ms,
            mean_ms=mean_ms,
            p50_ms=p50_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            min_ms=min_ms,
            max_ms=max_ms,
            iterations=iterations,
            warmup=warmup,
            actual_backend=actual_backend,
            device=device,
            execution_provider=execution_provider,
            error=error,
        )

    if not model_path.is_file():
        return make_result(ok=False, error=f"找不到模型文件: {model_path}")
    if iterations < 1:
        return make_result(ok=False, error="iterations 必须大于 0")
    if warmup < 0:
        return make_result(ok=False, error="warmup 不能为负数")

    if session_factory is None:
        from maapetit.agent.ort_ctypes import create_ort_session

        session_factory = create_ort_session

    raw = model_path.read_bytes()
    if not raw:
        return make_result(ok=False, error=f"模型文件为空: {model_path}")

    started = timer()
    session: Any = None
    try:
        kwargs: dict[str, Any] = {
            "dll_path": dll_path,
            "warmup_shape": spec.shape,
            "model_id": spec.key,
            "use_coreml": False,
        }
        session = session_factory(raw, **kwargs)
        load_ms = max(0.0, (timer() - started) * 1000.0)
        if session is None:
            return make_result(
                ok=False,
                load_ms=load_ms,
                error="ONNX Runtime 不可用或模型会话创建失败",
            )

        sample = _model_input(spec.shape)
        for _ in range(warmup):
            session.run(sample, record=False)

        timings: list[float] = []
        for _ in range(iterations):
            tick = timer()
            session.run(sample, record=False)
            timings.append((timer() - tick) * 1000.0)

        stats = summarize_samples(timings)
        actual_backend = f"ort:{getattr(session, 'backend_device', 'unknown')}"
        device = str(getattr(session, "_device_label", "") or getattr(session, "backend_device", ""))
        return make_result(
            ok=True,
            load_ms=load_ms,
            mean_ms=stats["mean"],
            p50_ms=stats["p50"],
            p95_ms=stats["p95"],
            p99_ms=stats["p99"],
            min_ms=stats["min"],
            max_ms=stats["max"],
            actual_backend=actual_backend,
            device=device,
            execution_provider=str(getattr(session, "execution_provider", "") or ""),
        )
    except Exception as error:  # noqa: BLE001 - CLI reports failures per model
        return make_result(
            ok=False,
            load_ms=max(0.0, (timer() - started) * 1000.0),
            error=f"{type(error).__name__}: {error}",
        )
    finally:
        if session is not None:
            close = getattr(session, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

def _summarize_backend(
    results: Sequence[ModelResult],
) -> dict[str, Any]:
    by_key = {result.key: result for result in results if result.ok}
    summary: dict[str, Any] = {}
    fish = by_key.get("fish_det")
    inland = by_key.get("inland_seg_v7")
    if fish is not None and inland is not None:
        pond_ms = fish.p50_ms + inland.p50_ms
        summary["pond_vision_ms"] = round(pond_ms, 3)
        summary["pond_grade"] = grade_pond_vision(pond_ms)
        summary["pond_grade_key"] = POND_GRADE_KEYS[summary["pond_grade"]]
    coastal = by_key.get("coastal_seg")
    if fish is not None and coastal is not None:
        summary["coastal_vision_ms"] = round(fish.p50_ms + coastal.p50_ms, 3)
    if inland is not None:
        summary["inland_v7_ms"] = round(inland.p50_ms, 3)
    if inland is not None and "inland_seg_v4" in by_key:
        summary["inland_v4_ms"] = round(by_key["inland_seg_v4"].p50_ms, 3)
    summary["thresholds_ms"] = {
        "excellent": POND_GRADE_THRESHOLDS[0][0],
        "good": POND_GRADE_THRESHOLDS[1][0],
        "average": POND_GRADE_THRESHOLDS[2][0],
    }
    return summary


def _backend_warnings(backend: str, results: Sequence[ModelResult]) -> tuple[str, ...]:
    warnings: list[str] = []
    if backend == "directml":
        ok = [result for result in results if result.ok]
        if ok and not any(result.actual_backend.startswith("ort:dml") for result in ok):
            warnings.append("DirectML 不可用或初始化失败，所有模型实际回退为 CPU 推理")
        elif any(result.ok and result.actual_backend.startswith("ort:dml") for result in ok):
            fallback = [result.key for result in ok if not result.actual_backend.startswith("ort:dml")]
            if fallback:
                warnings.append(f"以下模型的 DirectML 初始化失败并回退 CPU: {', '.join(fallback)}")
    return tuple(warnings)


def _find_onnxruntime_library(root: Path) -> Path | None:
    from maapetit.agent.ort_ctypes import find_onnxruntime_dll

    configured = os.environ.get("MAAFW_BINARY_PATH", "").strip()
    if configured:
        found = find_onnxruntime_dll(Path(configured) / "onnxruntime_maa.dll") if os.name == "nt" else None
        if found is None:
            found = find_onnxruntime_dll()
        if found is not None:
            return found
    maafw_dir = root / "maafw"
    if os.name == "nt":
        candidate = maafw_dir / "onnxruntime_maa.dll"
        if candidate.is_file():
            return candidate
    elif sys.platform == "darwin":
        for name in ("libonnxruntime_maa.dylib", "libonnxruntime.dylib"):
            candidate = maafw_dir / name
            if candidate.is_file():
                return candidate
        for candidate in sorted(maafw_dir.glob("libonnxruntime.*.dylib")):
            if candidate.is_file():
                return candidate
    else:
        for name in ("libonnxruntime_maa.so", "libonnxruntime.so.1", "libonnxruntime.so"):
            candidate = maafw_dir / name
            if candidate.is_file():
                return candidate
    return find_onnxruntime_dll()


@contextmanager
def _inference_environment(backend: str):
    keys = ("MAAPETIT_ORT_DML", "MAAPETIT_MODEL_METRICS")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ["MAAPETIT_ORT_DML"] = "1" if backend == "directml" else "0"
    # Benchmark raw model time without attribution/metrics bookkeeping overhead.
    os.environ["MAAPETIT_MODEL_METRICS"] = "0"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(value).strip():
                    return str(value).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown"


def _environment_info(root: Path, dll_path: Path | None) -> dict[str, Any]:
    try:
        interface = json.loads((root / "interface.json").read_text(encoding="utf-8-sig"))
        app_version = str(interface.get("version", ""))
    except (OSError, json.JSONDecodeError):
        app_version = ""
    ort_version = ""
    if dll_path is not None:
        try:
            from maapetit.agent.ort_ctypes import get_ort_runtime

            runtime = get_ort_runtime(dll_path)
            ort_version = runtime.version if runtime is not None else ""
        except Exception:
            ort_version = ""
    return {
        "app_version": app_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": _cpu_name(),
        "cpu_count": os.cpu_count() or 0,
        "onnxruntime": ort_version,
        "onnxruntime_path": str(dll_path) if dll_path is not None else "",
        "models_dir": str(root / "resource" / "model"),
    }


def run_benchmark(
    *,
    root: Path | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    warmup: int = DEFAULT_WARMUP,
    backends: Sequence[str] = ("cpu",),
    dll_path: Path | str | None = None,
    timer: Callable[[], float] = time.perf_counter,
    session_factory: Callable[..., Any] | None = None,
) -> BenchmarkReport:
    resolved_root = (root or app_root()).expanduser().resolve()
    selected = [spec.key for spec in MODEL_SPECS]
    requested_backends = list(backends) or ["cpu"]

    resolved_dll: Path | None
    if dll_path is not None:
        candidate = Path(dll_path).expanduser().resolve()
        resolved_dll = candidate if candidate.is_file() else None
    else:
        resolved_dll = _find_onnxruntime_library(resolved_root)

    reports: list[BackendReport] = []
    for backend in requested_backends:
        if backend == "directml" and os.name != "nt":
            raise ValueError("DirectML 后端仅支持 Windows")
        with _inference_environment(backend):
            results: list[ModelResult] = []
            for key in selected:
                spec = _MODEL_BY_KEY[key]
                results.append(
                    benchmark_model(
                        spec,
                        resolved_root,
                        backend=backend,
                        iterations=iterations,
                        warmup=warmup,
                        dll_path=resolved_dll,
                        timer=timer,
                        session_factory=session_factory,
                    )
                )
        reports.append(
            BackendReport(
                backend=backend,
                models=tuple(results),
                summary=_summarize_backend(results),
                warnings=_backend_warnings(backend, results),
            )
        )

    comparison: list[dict[str, Any]] = []
    if "cpu" in requested_backends and "directml" in requested_backends:
        cpu = next(report for report in reports if report.backend == "cpu")
        dml = next(report for report in reports if report.backend == "directml")
        cpu_map = {result.key: result for result in cpu.models if result.ok}
        for result in dml.models:
            base = cpu_map.get(result.key)
            if not result.ok or base is None:
                continue
            speedup = base.p50_ms / result.p50_ms if result.p50_ms > 0 else 0.0
            comparison.append(
                {
                    "key": result.key,
                    "label": result.label,
                    "cpu_p50_ms": round(base.p50_ms, 3),
                    "directml_p50_ms": round(result.p50_ms, 3),
                    "speedup": round(speedup, 3),
                    "faster": "directml" if speedup > 1.05 else ("cpu" if speedup < 0.95 else "similar"),
                }
            )

    return BenchmarkReport(
        root=resolved_root,
        environment=_environment_info(resolved_root, resolved_dll),
        backends=tuple(reports),
        iterations=iterations,
        warmup=warmup,
        selected_models=tuple(selected),
        comparison=tuple(comparison),
        generated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )



def main(argv: Sequence[str] | None = None) -> int:
    """Internal worker entry point (host-managed arguments, JSON stdout)."""
    import argparse
    import logging

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "directml", "both"), default="cpu")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2

    logging.getLogger("maapetit").setLevel(logging.ERROR)
    backends = ("cpu", "directml") if args.backend == "both" else (args.backend,)
    try:
        report = run_benchmark(
            root=args.root,
            iterations=max(1, min(100, args.iterations)),
            warmup=max(0, min(20, args.warmup)),
            backends=backends,
        )
    except Exception as error:  # noqa: BLE001 - host reports failures to the UI
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report.to_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
