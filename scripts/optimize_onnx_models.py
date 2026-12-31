"""Convert and validate bundled ONNX models with Opset >= 13 and FP16-B weights.

Scheme B (FP16-B) stores eligible FP32 initializers as IEEE-754 FP16 (preserving
subnormals) and prepends a shared ``Cast(to=FLOAT)`` node per weight tensor so
all compute and graph I/O stay FP32.  ``update_ocr_lockfile`` is pure stdlib and
can be imported without ``onnx`` or ``numpy`` installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from onnx import ModelProto, NodeProto, TensorProto


@dataclass(frozen=True)
class ConvertPolicy:
    min_opset: int = 13
    min_elements: int = 64
    max_fp16_abs: float = 65504.0
    exclude_consumer_ops: frozenset[str] = frozenset({"BatchNormalization", "Resize", "Clip"})


@dataclass(frozen=True)
class ModelReport:
    path: str
    opset_before: int
    opset_after: int
    size_before: int
    size_after: int
    converted_initializers: int
    skipped_initializers: int
    sha256_after: str


@dataclass(frozen=True)
class ValidationReport:
    path: str
    opset: int
    fp32_io_ok: bool
    conv_kernel_shape_ok: bool
    checker_ok: bool
    fp16_initializers: int
    cast_nodes: int
    max_abs_diff: float | None

    def structural_ok(self, min_opset: int = 13) -> bool:
        return (
            self.opset >= min_opset
            and self.fp32_io_ok
            and self.conv_kernel_shape_ok
            and self.checker_ok
            and self.cast_nodes >= self.fp16_initializers
        )


def _default_opset(model: ModelProto) -> int:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    return 0


def _has_attr(node: NodeProto, name: str) -> bool:
    return any(attr.name == name for attr in node.attribute)


def _cast_target_dtype(node: NodeProto) -> int | None:
    for attr in node.attribute:
        if attr.name == "to":
            return int(attr.i)
    return None


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    idx = 1
    while f"{base}_{idx}" in used:
        idx += 1
    candidate = f"{base}_{idx}"
    used.add(candidate)
    return candidate


def _collect_used_names(model: ModelProto) -> set[str]:
    graph = model.graph
    used: set[str] = set()
    for vi in (*graph.input, *graph.output, *graph.value_info):
        if vi.name:
            used.add(vi.name)
    for init in graph.initializer:
        if init.name:
            used.add(init.name)
    for node in graph.node:
        if node.name:
            used.add(node.name)
        used.update(inp for inp in node.input if inp)
        used.update(out for out in node.output if out)
    return used


def _build_consumers(model: ModelProto) -> dict[str, list[NodeProto]]:
    consumers: dict[str, list[NodeProto]] = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return consumers


def _build_dummy_input(model: ModelProto) -> Any:
    import numpy as np

    init_names = {init.name for init in model.graph.initializer}
    inputs = [vi for vi in model.graph.input if vi.name not in init_names]
    if len(inputs) != 1:
        return None
    tensor_type = inputs[0].type.tensor_type
    shape: list[int] = []
    for idx, dim in enumerate(tensor_type.shape.dim):
        if dim.dim_value > 0:
            shape.append(int(dim.dim_value))
        elif idx == 0:
            shape.append(1)
        elif idx == 1:
            shape.append(3)
        else:
            shape.append(64)
    if not shape:
        return None
    rng = np.random.default_rng(0)
    return np.asarray(rng.uniform(0.0, 1.0, size=tuple(shape)), dtype=np.float32)


def _infer_ort(raw: bytes, sample: Any) -> Any:
    try:
        from obsyc.agent.ort_ctypes import create_ort_session, find_onnxruntime_dll
    except Exception:
        return None
    if find_onnxruntime_dll() is None:
        return None
    try:
        sess = create_ort_session(raw)
        if sess is None:
            return None
        try:
            return sess.run(sample)
        finally:
            sess.close()
    except Exception:
        return None


def _infer_cv2(raw: bytes, sample: Any) -> Any:
    try:
        import cv2
        import numpy as np

        buf = np.frombuffer(raw, dtype=np.uint8)
        net = cv2.dnn.readNetFromONNX(buf)
        net.setInput(sample)
        return np.asarray(net.forward(), dtype=np.float32)
    except Exception:
        return None


def _compute_runtime_diff(reference_raw: bytes, candidate_raw: bytes, model: ModelProto) -> float | None:
    import numpy as np

    sample = _build_dummy_input(model)
    if sample is None:
        return None
    for infer in (_infer_ort, _infer_cv2):
        ref_out = infer(reference_raw, sample)
        if ref_out is None:
            continue
        cand_out = infer(candidate_raw, sample)
        if cand_out is None:
            return float("inf")
        ref_arr = np.asarray(ref_out, dtype=np.float32)
        cand_arr = np.asarray(cand_out, dtype=np.float32)
        if ref_arr.shape != cand_arr.shape:
            return float("inf")
        if not (bool(np.all(np.isfinite(ref_arr))) and bool(np.all(np.isfinite(cand_arr)))):
            return float("inf")
        return float(np.max(np.abs(ref_arr - cand_arr)))
    return None


def convert_model_bytes(
    raw: bytes,
    *,
    policy: ConvertPolicy = ConvertPolicy(),
    path: str = "<memory>",
) -> tuple[bytes, ModelReport]:
    """Upgrade opset to ``>= policy.min_opset`` and apply Scheme B FP16 weight storage."""
    import numpy as np
    import onnx
    from onnx import TensorProto, checker, helper, numpy_helper, version_converter

    model = onnx.load_from_string(raw)
    opset_before = _default_opset(model)
    upgraded = False
    if opset_before < policy.min_opset:
        model = version_converter.convert_version(model, policy.min_opset)
        upgraded = True
    opset_after = _default_opset(model)

    consumers = _build_consumers(model)
    used_names = _collect_used_names(model)

    new_initializers: list[TensorProto] = []
    cast_nodes: list[NodeProto] = []
    converted_names: set[str] = set()
    converted_count = 0
    skipped_count = 0

    for init in model.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            new_initializers.append(init)
            continue

        arr = np.asarray(numpy_helper.to_array(init), dtype=np.float32)
        node_list = consumers.get(init.name, [])
        eligible = (
            arr.size > 0
            and arr.size >= policy.min_elements
            and bool(node_list)
            and not any(node.op_type in policy.exclude_consumer_ops for node in node_list)
            and not any(node.op_type == "Conv" and not _has_attr(node, "kernel_shape") for node in node_list)
            and bool(np.all(np.isfinite(arr)))
            and float(np.max(np.abs(arr))) <= policy.max_fp16_abs
        )
        if not eligible:
            new_initializers.append(init)
            skipped_count += 1
            continue

        fp16_name = _unique_name(f"{init.name}_fp16", used_names)
        cast_name = _unique_name(f"Cast_fp16_{init.name}", used_names)
        fp16_tensor = numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
        new_initializers.append(fp16_tensor)
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[init.name],
                name=cast_name,
                to=TensorProto.FLOAT,
            )
        )
        converted_names.add(init.name)
        converted_count += 1

    if converted_count > 0:
        graph = model.graph
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)

        remaining_inputs = [vi for vi in graph.input if vi.name not in converted_names]
        if len(remaining_inputs) != len(graph.input):
            del graph.input[:]
            graph.input.extend(remaining_inputs)

        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    checker.check_model(model, full_check=True)
    out_bytes: bytes = bytes(model.SerializeToString()) if (upgraded or converted_count > 0) else raw
    report = ModelReport(
        path=path,
        opset_before=opset_before,
        opset_after=opset_after,
        size_before=len(raw),
        size_after=len(out_bytes),
        converted_initializers=converted_count,
        skipped_initializers=skipped_count,
        sha256_after=hashlib.sha256(out_bytes).hexdigest(),
    )
    return out_bytes, report


def validate_model_bytes(
    raw: bytes,
    *,
    reference_raw: bytes | None = None,
    min_opset: int = 13,
    path: str = "<memory>",
) -> ValidationReport:
    """Verify structural invariants, FP32 I/O, Conv kernel_shape, and optional runtime diff."""
    import onnx
    from onnx import TensorProto, checker

    model = onnx.load_from_string(raw)
    opset = _default_opset(model)
    graph = model.graph

    init_names = {init.name for init in graph.initializer}
    fp16_init_names = {init.name for init in graph.initializer if init.data_type == TensorProto.FLOAT16}

    graph_inputs = [vi for vi in graph.input if vi.name not in init_names]
    graph_outputs = list(graph.output)
    fp32_io_ok = (
        bool(graph_inputs)
        and bool(graph_outputs)
        and all(vi.type.tensor_type.elem_type == TensorProto.FLOAT for vi in (*graph_inputs, *graph_outputs))
    )

    conv_kernel_shape_ok = all(
        _has_attr(node, "kernel_shape")
        for node in graph.node
        if node.op_type == "Conv"
    )

    checker_ok = True
    try:
        checker.check_model(model, full_check=True)
    except Exception:
        checker_ok = False

    cast_nodes = sum(
        1
        for node in graph.node
        if node.op_type == "Cast"
        and _cast_target_dtype(node) == TensorProto.FLOAT
        and len(node.input) == 1
        and node.input[0] in fp16_init_names
    )

    max_abs_diff: float | None = None
    if reference_raw is not None and opset >= min_opset and checker_ok:
        max_abs_diff = _compute_runtime_diff(reference_raw, raw, model)

    return ValidationReport(
        path=path,
        opset=opset,
        fp32_io_ok=fp32_io_ok,
        conv_kernel_shape_ok=conv_kernel_shape_ok,
        checker_ok=checker_ok,
        fp16_initializers=len(fp16_init_names),
        cast_nodes=cast_nodes,
        max_abs_diff=max_abs_diff,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_ocr_lockfile(lock_path: Path, repo_root: Path) -> bool:
    """Sync ``size`` and ``sha256`` in ``build/resource-models.lock.json``. Pure stdlib."""
    raw_data: object = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected JSON object in {lock_path}")
    files_obj: object = raw_data.get("files")
    if not isinstance(files_obj, list):
        raise ValueError(f"Expected 'files' list in {lock_path}")

    changed = False
    updated_files: list[dict[str, object]] = []
    for entry in files_obj:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid file entry in {lock_path}")
        entry_map: dict[str, object] = {str(k): v for k, v in entry.items()}
        rel_path = entry_map.get("path")
        if not isinstance(rel_path, str):
            raise ValueError(f"Missing string 'path' in {lock_path}")
        target = repo_root / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Locked model file not found: {target}")
        actual_size = target.stat().st_size
        actual_sha = _sha256_file(target)
        if entry_map.get("size") != actual_size or entry_map.get("sha256") != actual_sha:
            entry_map["size"] = actual_size
            entry_map["sha256"] = actual_sha
            changed = True
        updated_files.append(entry_map)

    if changed:
        out_data: dict[str, object] = {str(k): v for k, v in raw_data.items()}
        out_data["files"] = updated_files
        lock_path.write_text(
            json.dumps(out_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return changed


def _discover_models(repo_root: Path, requested: list[str]) -> list[Path]:
    if requested:
        paths = [(repo_root / item if not Path(item).is_absolute() else Path(item)) for item in requested]
        return sorted(paths)
    model_dir = repo_root / "resource" / "model"
    return sorted(model_dir.rglob("*.onnx"))


def _rel_display(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert and validate bundled ONNX models (Opset >= 13 + FP16-B).",
    )
    parser.add_argument("models", nargs="*", help="Optional .onnx paths (defaults to resource/model/**/*.onnx)")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify models satisfy Opset >= 13 and FP16-B invariants")
    mode.add_argument("--in-place", action="store_true", help="Convert and overwrite models in place")
    parser.add_argument("--update-lock", action="store_true", help="Sync build/resource-models.lock.json hashes")
    parser.add_argument("--validate-runtime", action="store_true", help="Compare runtime inference before/after")
    parser.add_argument("--min-opset", type=int, default=13)
    parser.add_argument("--min-elements", type=int, default=64)
    args = parser.parse_args(argv)

    if args.check and args.update_lock:
        parser.error("--update-lock cannot be used with --check")

    repo_root = Path(args.repo_root).resolve()
    policy = ConvertPolicy(min_opset=int(args.min_opset), min_elements=int(args.min_elements))
    model_paths = _discover_models(repo_root, list(args.models))
    if not model_paths:
        print("No ONNX models found.", file=sys.stderr)
        return 1

    ok = True
    total_before = 0
    total_after = 0

    for model_path in model_paths:
        rel = _rel_display(model_path, repo_root)
        raw_before = model_path.read_bytes()
        total_before += len(raw_before)

        if args.check:
            v_report = validate_model_bytes(raw_before, min_opset=policy.min_opset, path=rel)
            pending: int | str = "n/a"
            if v_report.checker_ok:
                try:
                    _, c_report = convert_model_bytes(raw_before, policy=policy, path=rel)
                    pending = c_report.converted_initializers
                except Exception:
                    pending = "error"
            passed = (
                v_report.structural_ok(policy.min_opset)
                and v_report.fp16_initializers > 0
                and pending == 0
            )
            status = "PASS" if passed else "FAIL"
            print(
                f"[{status}] {rel}: opset={v_report.opset} fp16={v_report.fp16_initializers} "
                f"casts={v_report.cast_nodes} fp32_io={v_report.fp32_io_ok} "
                f"conv_ks={v_report.conv_kernel_shape_ok} checker={v_report.checker_ok} "
                f"pending={pending}"
            )
            ok = ok and passed
            total_after += len(raw_before)
            continue

        out_bytes, m_report = convert_model_bytes(raw_before, policy=policy, path=rel)
        ref = raw_before if args.validate_runtime else None
        v_report = validate_model_bytes(out_bytes, reference_raw=ref, min_opset=policy.min_opset, path=rel)

        runtime_ok = True
        if args.validate_runtime:
            diff = v_report.max_abs_diff
            runtime_ok = diff is not None and diff != float("inf")
        passed = v_report.structural_ok(policy.min_opset) and runtime_ok
        ok = ok and passed
        if args.in_place and passed and out_bytes != raw_before:
            model_path.write_bytes(out_bytes)

        total_after += len(out_bytes)
        if args.validate_runtime:
            diff_str = (
                f" max_diff={v_report.max_abs_diff:.4g}"
                if v_report.max_abs_diff is not None
                else " max_diff=unavailable"
            )
        else:
            diff_str = ""
        pct = ((m_report.size_after - m_report.size_before) / m_report.size_before * 100.0) if m_report.size_before else 0.0
        print(
            f"[{'PASS' if passed else 'FAIL'}] {rel}: opset {m_report.opset_before}->{m_report.opset_after} "
            f"{m_report.size_before:,} -> {m_report.size_after:,} B ({pct:+.2f}%) "
            f"converted={m_report.converted_initializers} skipped={m_report.skipped_initializers} "
            f"sha256={m_report.sha256_after[:16]}{diff_str}"
        )

    if args.update_lock and ok:
        lock_path = repo_root / "build" / "resource-models.lock.json"
        lock_changed = update_ocr_lockfile(lock_path, repo_root)
        print(f"Lockfile {lock_path.name}: {'updated' if lock_changed else 'unchanged'}")

    total_pct = ((total_after - total_before) / total_before * 100.0) if total_before else 0.0
    print(f"Total: {total_before:,} -> {total_after:,} B ({total_pct:+.2f}%)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
