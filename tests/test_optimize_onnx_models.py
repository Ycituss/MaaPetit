from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import optimize_onnx_models as opt_mod


def _make_synthetic_opset12_model() -> bytes:
    """Build a valid Opset 12 model with Conv+kernel_shape, bias, BN, Clip, and Resize."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    conv1_w = rng.normal(0.0, 0.25, size=(16, 3, 3, 3)).astype(np.float32)  # 432 elems -> FP16
    conv1_b = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)  # 16 elems (< 64) -> stays FP32
    conv2_w = rng.normal(0.0, 0.25, size=(64, 16, 1, 1)).astype(np.float32)  # 1,024 elems -> FP16
    bn_scale = np.ones((64,), dtype=np.float32)  # 64 elems, BN consumer -> stays FP32
    bn_bias = np.zeros((64,), dtype=np.float32)
    bn_mean = np.zeros((64,), dtype=np.float32)
    bn_var = np.full((64,), 1.5e-5, dtype=np.float32)  # small variance protected from FP16
    clip_min = np.array(0.0, dtype=np.float32)
    clip_max = np.array(6.0, dtype=np.float32)
    resize_roi = np.array([], dtype=np.float32)
    resize_scales = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)

    initializers = [
        numpy_helper.from_array(conv1_w, name="conv1_w"),
        numpy_helper.from_array(conv1_b, name="conv1_b"),
        numpy_helper.from_array(conv2_w, name="conv2_w"),
        numpy_helper.from_array(bn_scale, name="bn_scale"),
        numpy_helper.from_array(bn_bias, name="bn_bias"),
        numpy_helper.from_array(bn_mean, name="bn_mean"),
        numpy_helper.from_array(bn_var, name="bn_var"),
        numpy_helper.from_array(clip_min, name="clip_min"),
        numpy_helper.from_array(clip_max, name="clip_max"),
        numpy_helper.from_array(resize_roi, name="resize_roi"),
        numpy_helper.from_array(resize_scales, name="resize_scales"),
    ]
    nodes = [
        helper.make_node(
            "Conv",
            inputs=["x", "conv1_w", "conv1_b"],
            outputs=["c1"],
            name="Conv1",
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node(
            "Conv",
            inputs=["c1", "conv2_w"],
            outputs=["c2"],
            name="Conv2",
            kernel_shape=[1, 1],
        ),
        helper.make_node(
            "BatchNormalization",
            inputs=["c2", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            outputs=["bn"],
            name="BN1",
            epsilon=1e-5,
        ),
        helper.make_node("Clip", inputs=["bn", "clip_min", "clip_max"], outputs=["cl"], name="Clip1"),
        helper.make_node(
            "Resize",
            inputs=["cl", "resize_roi", "resize_scales"],
            outputs=["y"],
            name="Resize1",
            mode="nearest",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_opset12",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64, 32, 32])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _make_conv_model(
    weight: np.ndarray,
    *,
    include_kernel_shape: bool = True,
    duplicate_in_graph_input: bool = False,
    opset: int = 13,
) -> bytes:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    init = numpy_helper.from_array(weight.astype(np.float32), name="w")
    attrs: dict[str, object] = {"pads": [1, 1, 1, 1]}
    if include_kernel_shape:
        attrs["kernel_shape"] = [3, 3]
    node = helper.make_node("Conv", inputs=["x", "w"], outputs=["y"], name="Conv0", **attrs)
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])]
    if duplicate_in_graph_input:
        inputs.append(helper.make_tensor_value_info("w", TensorProto.FLOAT, list(weight.shape)))
    graph = helper.make_graph(
        [node],
        "conv_guard_test",
        inputs=inputs,
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, weight.shape[0], 8, 8])],
        initializer=[init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=7)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


class OptimizeOnnxModelsLockfileTest(unittest.TestCase):
    """Pure-stdlib lockfile tests that run even when optional onnx is absent."""

    def test_update_ocr_lockfile_syncs_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ocr_dir = root / "resource" / "model" / "ocr"
            ocr_dir.mkdir(parents=True)
            det_path = ocr_dir / "det.onnx"
            keys_path = ocr_dir / "keys.txt"
            det_bytes = b"fake-fp16-det-payload"
            keys_bytes = b"a\r\nb\r\n"
            det_path.write_bytes(det_bytes)
            keys_path.write_bytes(keys_bytes)

            lock_path = root / "build" / "resource-models.lock.json"
            lock_path.parent.mkdir(parents=True)
            initial = {
                "source": {"model": "PP-OCRv6 small"},
                "files": [
                    {"path": "resource/model/ocr/det.onnx", "sha256": "0" * 64, "size": 1},
                    {
                        "path": "resource/model/ocr/keys.txt",
                        "sha256": hashlib.sha256(keys_bytes).hexdigest(),
                        "size": len(keys_bytes),
                    },
                ],
            }
            lock_path.write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")

            self.assertTrue(opt_mod.update_ocr_lockfile(lock_path, root))
            updated = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["source"], {"model": "PP-OCRv6 small"})
            self.assertEqual(updated["files"][0]["size"], len(det_bytes))
            self.assertEqual(updated["files"][0]["sha256"], hashlib.sha256(det_bytes).hexdigest())
            self.assertEqual(updated["files"][1]["size"], len(keys_bytes))

            # Second run must be a no-op.
            self.assertFalse(opt_mod.update_ocr_lockfile(lock_path, root))


@unittest.skipIf(importlib.util.find_spec("onnx") is None, "onnx not installed")
class OptimizeOnnxModelsTest(unittest.TestCase):
    def test_synthetic_opset12_end_to_end_conversion(self) -> None:
        import onnx
        from onnx import TensorProto

        raw = _make_synthetic_opset12_model()
        out_bytes, report = opt_mod.convert_model_bytes(raw)
        v_report = opt_mod.validate_model_bytes(out_bytes)

        self.assertEqual(report.opset_before, 12)
        self.assertEqual(report.opset_after, 13)
        self.assertEqual(report.converted_initializers, 2)  # conv1_w, conv2_w
        self.assertEqual(report.skipped_initializers, 9)  # conv1_b, 4x BN, 2x Clip, 2x Resize
        self.assertLess(report.size_after, report.size_before)

        self.assertEqual(v_report.opset, 13)
        self.assertTrue(v_report.fp32_io_ok)
        self.assertTrue(v_report.conv_kernel_shape_ok)
        self.assertTrue(v_report.checker_ok)
        self.assertEqual(v_report.fp16_initializers, 2)
        self.assertEqual(v_report.cast_nodes, 2)

        converted_model = onnx.load_from_string(out_bytes)
        dtype_by_name = {init.name: init.data_type for init in converted_model.graph.initializer}
        self.assertEqual(dtype_by_name["conv1_w_fp16"], TensorProto.FLOAT16)
        self.assertEqual(dtype_by_name["conv2_w_fp16"], TensorProto.FLOAT16)
        for kept_fp32 in ("conv1_b", "bn_scale", "bn_bias", "bn_mean", "bn_var", "clip_min", "clip_max", "resize_scales"):
            self.assertEqual(dtype_by_name[kept_fp32], TensorProto.FLOAT)

    def test_idempotency_and_edge_case_guards(self) -> None:
        raw = _make_synthetic_opset12_model()
        out1, _ = opt_mod.convert_model_bytes(raw)
        out2, report2 = opt_mod.convert_model_bytes(out1)
        self.assertEqual(report2.converted_initializers, 0)
        self.assertEqual(out2, out1)

        rng = np.random.default_rng(1)
        base_w = rng.normal(0.0, 0.1, size=(8, 3, 3, 3)).astype(np.float32)  # 216 elems >= 64

        # Overflow (> 65504), NaN, and Inf weights must stay FP32.
        for bad_val in (70000.0, np.nan, np.inf):
            w = base_w.copy()
            w[0, 0, 0, 0] = np.float32(bad_val)
            raw_bad = _make_conv_model(w)
            _, rep_bad = opt_mod.convert_model_bytes(raw_bad)
            self.assertEqual(rep_bad.converted_initializers, 0)
            self.assertEqual(rep_bad.skipped_initializers, 1)

        # Legacy graph.input duplicate initializer is removed cleanly when converted.
        raw_dup = _make_conv_model(base_w, duplicate_in_graph_input=True)
        out_dup, rep_dup = opt_mod.convert_model_bytes(raw_dup)
        val_dup = opt_mod.validate_model_bytes(out_dup)
        self.assertEqual(rep_dup.converted_initializers, 1)
        self.assertTrue(val_dup.checker_ok)
        self.assertTrue(val_dup.fp32_io_ok)

        # Conv missing kernel_shape attribute must be skipped and flagged by validator.
        raw_no_ks = _make_conv_model(base_w, include_kernel_shape=False)
        out_no_ks, rep_no_ks = opt_mod.convert_model_bytes(raw_no_ks)
        val_no_ks = opt_mod.validate_model_bytes(out_no_ks)
        self.assertEqual(rep_no_ks.converted_initializers, 0)
        self.assertFalse(val_no_ks.conv_kernel_shape_ok)

    def test_synthetic_backend_parity_cv2_dnn_and_ort(self) -> None:
        import cv2
        from obsyc.agent import ort_ctypes as ort_mod

        rng = np.random.default_rng(0)
        weight = rng.normal(0.0, 0.2, size=(16, 3, 3, 3)).astype(np.float32)
        raw_fp32 = _make_conv_model(weight, include_kernel_shape=True, opset=12)
        raw_fp16b, report = opt_mod.convert_model_bytes(raw_fp32)
        self.assertEqual(report.opset_after, 13)
        self.assertEqual(report.converted_initializers, 1)

        sample = rng.uniform(0.0, 1.0, size=(1, 3, 8, 8)).astype(np.float32)

        net_ref = cv2.dnn.readNetFromONNX(np.frombuffer(raw_fp32, dtype=np.uint8))
        net_ref.setInput(sample)
        out_ref = np.asarray(net_ref.forward(), dtype=np.float32)

        net_fp16b = cv2.dnn.readNetFromONNX(np.frombuffer(raw_fp16b, dtype=np.uint8))
        net_fp16b.setInput(sample)
        out_cv = np.asarray(net_fp16b.forward(), dtype=np.float32)

        self.assertEqual(out_ref.shape, out_cv.shape)
        self.assertLess(float(np.max(np.abs(out_ref - out_cv))), 5e-3)

        if ort_mod.find_onnxruntime_dll() is not None:
            sess = ort_mod.create_ort_session(raw_fp16b)
            self.assertIsNotNone(sess)
            assert sess is not None
            try:
                out_ort = sess.run(sample)
            finally:
                sess.close()
            self.assertEqual(out_ort.shape, out_cv.shape)
            self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-3)

    def test_fp16_compute_without_cast_is_rejected(self) -> None:
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        # FP16-A: FP16 weights and FP16 compute, with FP32 I/O restored only by
        # a trailing Cast.  Scheme B requires one Cast per FP16 initializer.
        weight = np.full((8, 3, 3, 3), 0.1, dtype=np.float16)
        init = numpy_helper.from_array(weight, name="w")
        nodes = [
            helper.make_node("Cast", ["x"], ["x16"], name="Cast_in", to=TensorProto.FLOAT16),
            helper.make_node(
                "Conv",
                inputs=["x16", "w"],
                outputs=["y16"],
                name="Conv0",
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node("Cast", ["y16"], ["y"], name="Cast_out", to=TensorProto.FLOAT),
        ]
        graph = helper.make_graph(
            nodes,
            "fp16_compute_test",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 8, 8])],
            initializer=[init],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
        onnx.checker.check_model(model, full_check=True)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fp16_compute.onnx"
            path.write_bytes(model.SerializeToString())
            report = opt_mod.validate_model_bytes(path.read_bytes())
            self.assertEqual(report.fp16_initializers, 1)
            self.assertEqual(report.cast_nodes, 0)
            self.assertFalse(report.structural_ok())
            self.assertEqual(opt_mod.main(["--check", str(path)]), 1)

    def test_validate_runtime_requires_backend_evidence(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        nodes = [helper.make_node("Add", inputs=["a", "b"], outputs=["y"], name="Add0")]
        graph = helper.make_graph(
            nodes,
            "two_input_test",
            inputs=[
                helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4]),
            ],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
        onnx.checker.check_model(model, full_check=True)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two_input.onnx"
            raw = model.SerializeToString()
            path.write_bytes(raw)
            self.assertEqual(opt_mod.main(["--validate-runtime", str(path)]), 1)
            self.assertEqual(path.read_bytes(), raw)

    def test_empty_tensor_and_cli_check_error_guards(self) -> None:
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        # Empty FP32 initializer with min_elements=0 must not raise ValueError.
        empty_init = numpy_helper.from_array(np.array([], dtype=np.float32), name="empty_w")
        node = helper.make_node("Identity", inputs=["empty_w"], outputs=["y"], name="Id0")
        graph = helper.make_graph(
            [node],
            "empty_tensor_test",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [0])],
            initializer=[empty_init],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
        _, rep = opt_mod.convert_model_bytes(
            model.SerializeToString(),
            policy=opt_mod.ConvertPolicy(min_elements=0),
        )
        self.assertEqual(rep.converted_initializers, 0)
        self.assertEqual(rep.skipped_initializers, 1)

        # --check on a malformed model must return exit code 1 cleanly without raising.
        bad_node = helper.make_node("NonExistentOpXYZ", inputs=["x"], outputs=["y"], name="Bad0")
        bad_graph = helper.make_graph(
            [bad_node],
            "bad_model",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        bad_model = helper.make_model(bad_graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.onnx"
            bad_path.write_bytes(bad_model.SerializeToString())
            rc = opt_mod.main(["--check", str(bad_path)])
            self.assertEqual(rc, 1)

        # --check combined with --update-lock must be rejected by CLI parser.
        with self.assertRaises(SystemExit) as ctx:
            opt_mod.main(["--check", "--update-lock"])
        self.assertNotEqual(ctx.exception.code, 0)


class InlandSegmenterModelParityTest(unittest.TestCase):
    """Verify bundled inland_seg.onnx loads cleanly and matches between ORT ctypes and cv2.dnn."""

    def test_bundled_inland_seg_loads_and_matches_ort_and_cv2_dnn(self) -> None:
        import cv2
        from obsyc.agent import coastal_ai as coastal_ai_mod
        from obsyc.agent import inland_ai as inland_ai_mod
        from obsyc.agent import ort_ctypes as ort_mod

        if not hasattr(cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if not inland_ai_mod.INLAND_SEG_MODEL_PATH.is_file():
            self.skipTest("bundled inland_seg.onnx not found")

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        seg_cv = inland_ai_mod.InlandSegmenterAI(prefer_ort=False)
        try:
            self.assertTrue(seg_cv.ready)
            self.assertEqual(seg_cv.backend, "opencv_dnn")
            res_cv = seg_cv.segment(frame, refine_white_line_cv=False)
            self.assertIsNotNone(res_cv)
            assert res_cv is not None
            self.assertEqual(res_cv.white_line_mask.shape, (720, 1280))
            self.assertEqual(res_cv.water_mask.shape, (720, 1280))
            self.assertIsNotNone(res_cv.soil_mask)
            assert res_cv.soil_mask is not None
            self.assertEqual(res_cv.soil_mask.shape, (720, 1280))

            if ort_mod.find_onnxruntime_dll() is None:
                return

            seg_ort = inland_ai_mod.InlandSegmenterAI(prefer_ort=True)
            try:
                self.assertTrue(seg_ort.ready)
                self.assertEqual(seg_ort.backend, "onnxruntime")
                small = cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = coastal_ai_mod._infer_net(seg_ort._net, blob)
                out_cv = coastal_ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                is_cpu = getattr(seg_ort._net, "backend_device", "cpu") == "cpu"
                if is_cpu:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-4)
                else:
                    # Apple Silicon CoreML EP runs internal FP16 kernels; verify bounded logit drift
                    # and exact argmax/mask parity against FP32 OpenCV DNN.
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 0.1)
                    self.assertLess(float(np.mean(np.abs(out_ort - out_cv))), 0.02)
                    self.assertTrue(
                        np.array_equal(np.argmax(out_ort[0], axis=0), np.argmax(out_cv[0], axis=0))
                    )
            finally:
                seg_ort.close()
        finally:
            seg_cv.close()

    def test_bundled_inland_seg_v4_loads_and_matches_ort_and_cv2_dnn(self) -> None:
        import cv2
        from obsyc.agent import coastal_ai as coastal_ai_mod
        from obsyc.agent import inland_ai as inland_ai_mod
        from obsyc.agent import ort_ctypes as ort_mod

        if not hasattr(cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if not inland_ai_mod.INLAND_SEG_V4_MODEL_PATH.is_file():
            self.skipTest("bundled inland_seg_v4.onnx not found")

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        seg_cv = inland_ai_mod.InlandSegmenterAI(
            inland_ai_mod.INLAND_SEG_V4_MODEL_PATH,
            input_w=inland_ai_mod._INLAND_SEG_V4_INPUT_W,
            input_h=inland_ai_mod._INLAND_SEG_V4_INPUT_H,
            prefer_ort=False,
        )
        try:
            self.assertTrue(seg_cv.ready)
            self.assertEqual(seg_cv.backend, "opencv_dnn")
            res_cv = seg_cv.segment(frame, refine_white_line_cv=False)
            self.assertIsNotNone(res_cv)
            assert res_cv is not None
            self.assertEqual(res_cv.white_line_mask.shape, (720, 1280))
            self.assertEqual(res_cv.water_mask.shape, (720, 1280))
            self.assertIsNone(res_cv.soil_mask)

            if ort_mod.find_onnxruntime_dll() is None:
                return

            seg_ort = inland_ai_mod.InlandSegmenterAI(
                inland_ai_mod.INLAND_SEG_V4_MODEL_PATH,
                input_w=inland_ai_mod._INLAND_SEG_V4_INPUT_W,
                input_h=inland_ai_mod._INLAND_SEG_V4_INPUT_H,
                prefer_ort=True,
            )
            try:
                self.assertTrue(seg_ort.ready)
                self.assertEqual(seg_ort.backend, "onnxruntime")
                small = cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = coastal_ai_mod._infer_net(seg_ort._net, blob)
                out_cv = coastal_ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                self.assertEqual(out_ort.shape[1], 3)
                is_cpu = getattr(seg_ort._net, "backend_device", "cpu") == "cpu"
                if is_cpu:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-4)
                else:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 0.1)
                    self.assertLess(float(np.mean(np.abs(out_ort - out_cv))), 0.02)
                    self.assertTrue(
                        np.array_equal(np.argmax(out_ort[0], axis=0), np.argmax(out_cv[0], axis=0))
                    )
            finally:
                seg_ort.close()
        finally:
            seg_cv.close()

    def test_bundled_inland_seg_v6_loads_and_matches_ort_and_cv2_dnn(self) -> None:
        import cv2
        from obsyc.agent import coastal_ai as coastal_ai_mod
        from obsyc.agent import inland_ai as inland_ai_mod
        from obsyc.agent import ort_ctypes as ort_mod

        if not hasattr(cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if not inland_ai_mod.INLAND_SEG_V6_MODEL_PATH.is_file():
            self.skipTest("bundled inland_seg_v6.onnx not found")

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        seg_cv = inland_ai_mod.InlandSegmenterAI(
            inland_ai_mod.INLAND_SEG_V6_MODEL_PATH,
            input_w=inland_ai_mod._INLAND_SEG_INPUT_W,
            input_h=inland_ai_mod._INLAND_SEG_INPUT_H,
            prefer_ort=False,
        )
        try:
            self.assertTrue(seg_cv.ready)
            self.assertEqual(seg_cv.backend, "opencv_dnn")
            res_cv = seg_cv.segment(frame, refine_white_line_cv=False)
            self.assertIsNotNone(res_cv)
            assert res_cv is not None
            self.assertEqual(res_cv.white_line_mask.shape, (720, 1280))
            self.assertEqual(res_cv.water_mask.shape, (720, 1280))
            self.assertIsNotNone(res_cv.soil_mask)

            if ort_mod.find_onnxruntime_dll() is None:
                return

            seg_ort = inland_ai_mod.InlandSegmenterAI(
                inland_ai_mod.INLAND_SEG_V6_MODEL_PATH,
                input_w=inland_ai_mod._INLAND_SEG_INPUT_W,
                input_h=inland_ai_mod._INLAND_SEG_INPUT_H,
                prefer_ort=True,
            )
            try:
                self.assertTrue(seg_ort.ready)
                self.assertEqual(seg_ort.backend, "onnxruntime")
                small = cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = coastal_ai_mod._infer_net(seg_ort._net, blob)
                out_cv = coastal_ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                self.assertEqual(out_ort.shape[1], 4)
                is_cpu = getattr(seg_ort._net, "backend_device", "cpu") == "cpu"
                if is_cpu:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-4)
                else:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 0.1)
                    self.assertLess(float(np.mean(np.abs(out_ort - out_cv))), 0.02)
                    self.assertTrue(
                        np.array_equal(np.argmax(out_ort[0], axis=0), np.argmax(out_cv[0], axis=0))
                    )
            finally:
                seg_ort.close()
        finally:
            seg_cv.close()

    def test_bundled_chop_tile_seg_loads_and_matches_ort_and_cv2_dnn(self) -> None:
        import cv2
        from obsyc.agent.tree_chopping import tile_ai as chop_tile_ai_mod
        from obsyc.agent import coastal_ai as coastal_ai_mod
        from obsyc.agent import ort_ctypes as ort_mod

        if not hasattr(cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if not chop_tile_ai_mod.CHOP_TILE_SEG_MODEL_PATH.is_file():
            self.skipTest("bundled chop_tile_seg.onnx not found")

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        seg_cv = chop_tile_ai_mod.ChopTileSegmenterAI(prefer_ort=False)
        try:
            self.assertTrue(seg_cv.ready)
            self.assertEqual(seg_cv.backend, "opencv_dnn")
            res_cv = seg_cv.segment(frame)
            self.assertIsNotNone(res_cv)
            assert res_cv is not None
            self.assertEqual(res_cv.tile_mask.shape, (720, 1280))
            self.assertIsNotNone(res_cv.soil_mask)
            assert res_cv.soil_mask is not None
            self.assertEqual(res_cv.soil_mask.shape, (720, 1280))

            if ort_mod.find_onnxruntime_dll() is None:
                return

            seg_ort = chop_tile_ai_mod.ChopTileSegmenterAI(prefer_ort=True)
            try:
                self.assertTrue(seg_ort.ready)
                self.assertEqual(seg_ort.backend, "onnxruntime")
                small = cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = coastal_ai_mod._infer_net(seg_ort._net, blob)
                out_cv = coastal_ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                self.assertEqual(out_ort.shape[1], 3)
                is_cpu = getattr(seg_ort._net, "backend_device", "cpu") == "cpu"
                if is_cpu:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-4)
                else:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 0.1)
                    self.assertLess(float(np.mean(np.abs(out_ort - out_cv))), 0.02)
                    self.assertTrue(
                        np.array_equal(np.argmax(out_ort[0], axis=0), np.argmax(out_cv[0], axis=0))
                    )
            finally:
                seg_ort.close()
        finally:
            seg_cv.close()

    def test_bundled_chop_viewgen_seg_loads_and_matches_ort_and_cv2_dnn(self) -> None:
        import cv2
        from obsyc.agent.tree_chopping import viewgen_ai as viewgen_ai_mod
        from obsyc.agent import coastal_ai as coastal_ai_mod
        from obsyc.agent import ort_ctypes as ort_mod

        if not hasattr(cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if not viewgen_ai_mod.CHOP_VIEWGEN_MODEL_PATH.is_file():
            self.skipTest("bundled chop_viewgen_seg.onnx not found")

        rng = np.random.default_rng(43)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        seg_cv = viewgen_ai_mod.ChopViewGenSegmenterAI(prefer_ort=False)
        try:
            self.assertTrue(seg_cv.ready)
            self.assertEqual(seg_cv.backend, "opencv_dnn")
            res_cv = seg_cv.segment(frame, low_angle_roi=True)
            self.assertIsNotNone(res_cv)
            assert res_cv is not None
            self.assertEqual(res_cv.white_line_mask.shape, (720, 1280))
            self.assertEqual(res_cv.chop_tile_mask.shape, (720, 1280))

            if ort_mod.find_onnxruntime_dll() is None:
                return

            seg_ort = viewgen_ai_mod.ChopViewGenSegmenterAI(prefer_ort=True)
            try:
                self.assertTrue(seg_ort.ready)
                self.assertEqual(seg_ort.backend, "onnxruntime")
                small = cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = coastal_ai_mod._infer_net(seg_ort._net, blob)
                out_cv = coastal_ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                self.assertEqual(out_ort.shape[1], 5)
                is_cpu = getattr(seg_ort._net, "backend_device", "cpu") == "cpu"
                if is_cpu:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 5e-4)
                else:
                    self.assertLess(float(np.max(np.abs(out_ort - out_cv))), 0.1)
                    self.assertLess(float(np.mean(np.abs(out_ort - out_cv))), 0.02)
                    self.assertTrue(
                        np.array_equal(np.argmax(out_ort[0], axis=0), np.argmax(out_cv[0], axis=0))
                    )
            finally:
                seg_ort.close()
        finally:
            seg_cv.close()


if __name__ == "__main__":
    unittest.main()
