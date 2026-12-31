"""Offline regression tests for AI fish detector, coastal ocean/pier segmentation, and pier bypass."""
from __future__ import annotations

from contextlib import contextmanager
import os
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent.action import coastal_fishing as cf_mod
from obsyc.agent.action.coastal_patrol import (
    casting as casting_mod,
    movement as movement_mod,
    pier as pier_mod,
    scan as scan_mod,
)
from obsyc.agent import coastal_ai as ai_mod
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.game_keys import Binding
from obsyc.agent.navigation import controller as nav_ctrl


class _FakeNet:
    """Deterministic fake cv2.dnn.Net returning synthetic YOLO (1, 6, N) outputs."""

    def __init__(self, detections_640x384: list[tuple[float, float, float, float, float, float]]):
        # Each tuple: (cx, cy, w, h, p_fish, p_gold) in 640x384 letterbox coordinates.
        self._dets = detections_640x384

    def setInput(self, _blob) -> None:
        pass

    def forward(self) -> np.ndarray:
        arr = np.zeros((1, 6, max(12, len(self._dets))), dtype=np.float32)
        for i, row in enumerate(self._dets):
            arr[0, :, i] = row
        return arr


class TestReticleThreads(unittest.TestCase):
    @patch.object(ai_mod, "_dml_enabled", return_value=False)
    @patch.object(sys, "platform", "linux")
    def test_cpu_budget(self, _dml):
        model = ai_mod._model_id_from_path(ai_mod.RETICLE_CLS_MODEL_PATH)
        with patch.object(os, "sched_getaffinity", create=True) as affinity:
            for n, expected in ((1, 0), (4, 0), (7, 0), (8, 4), (20, 4)):
                affinity.return_value = set(range(n))
                self.assertEqual(ai_mod._cpu_threads_for_model(model), expected)
            for path in (ai_mod.FISH_MODEL_PATH, ai_mod.COASTAL_SEG_MODEL_PATH):
                self.assertEqual(ai_mod._cpu_threads_for_model(ai_mod._model_id_from_path(path)), 0)
            affinity.side_effect = OSError
            self.assertEqual(ai_mod._cpu_threads_for_model(model), 0)

    @patch.object(os, "sched_getaffinity", None, create=True)
    @patch.object(os, "cpu_count", return_value=16)
    @patch.object(ai_mod, "_dml_enabled", return_value=False)
    def test_platform_defaults(self, dml, cpus):
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(ai_mod._cpu_threads_for_model("coastal/reticle_cls"), 0)
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(ai_mod._cpu_threads_for_model("coastal/reticle_cls"), 4)
            dml.return_value = True
            self.assertEqual(ai_mod._cpu_threads_for_model("coastal/reticle_cls"), 0)
            dml.return_value = False
            cpus.return_value = None
            self.assertEqual(ai_mod._cpu_threads_for_model("coastal/reticle_cls"), 0)


@contextmanager
def _aim_scene(moves, clock, ocean, shadows):
    from obsyc.agent import fishing_vision as fv_mod

    def move(_controller, dx, dy, **kwargs):
        moves.append((dx, dy))
        return True

    with (
        patch.object(nav_ctrl, "relative_camera", new=move),
        patch.object(cf_mod.task_time, "monotonic", new=lambda: clock[0]),
        patch.object(fv_mod, "set_left_hold", return_value=True),
        patch.object(cv_mod, "segment_open_ocean", return_value=ocean),
        patch.object(cv_mod, "detect_fish_shadows", return_value=shadows),
    ):
        yield


class _PierRun:
    """Observe input at capture, sleep and timed holds during a pier detour."""

    stopped = False

    def __init__(self):
        self.action = cf_mod.CoastalFishingAction()
        self.controller = SimpleNamespace()
        # Like GameKeys, expose get() only, no indexing or iteration.
        keys = ("forward", "backward", "left", "right")
        self.bindings = SimpleNamespace(get={key: key for key in keys}.get)
        self.active: set[str] = set()
        self.snapshots: list[frozenset[str]] = []
        self.holds: list[frozenset[str]] = []
        self.events: list[str] = []
        self.forward_ticks = 0

    def capture(self):
        if "forward" in self.active:
            self.forward_ticks += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def sleep(self, _s):
        self.snapshots.append(frozenset(self.active))

    def log(self, _m, **kw):
        pass

    def release(self):
        self.active.clear()

    def _down(self, key):
        self.active.add(key)
        self.events.append(f"down:{key}")

    def _up(self, key):
        self.active.discard(key)
        self.events.append(f"up:{key}")

    def wait(self, duration_s, *, restore):
        self.holds.append(frozenset(self.active))

    @staticmethod
    def clock(step):
        now = 0.0

        def tick():
            nonlocal now
            now += step
            return now

        return patch.object(cf_mod.task_time, "monotonic", new=tick)

    def bypass(self, side, *, desired_offset_px, near_feet_px=0):
        return self.action._bypass_pier_obstacle(
            self, self, side,
            desired_offset_px=desired_offset_px,
            near_feet_px=near_feet_px,
            tracker=cf_mod.CoastalAdaptiveTracker(),
            init_frame=self.capture(),
            init_ocean=np.zeros((720, 1280), dtype=np.uint8),
        )


class TestCoastalAIHelpers(unittest.TestCase):
    def test_fish_detection_keeps_water_between_actual_quest_glyphs(self) -> None:
        if not hasattr(cv_mod.cv2, "rectangle"):
            self.skipTest("requires real OpenCV runtime")
        frame = np.full((720, 1280, 3), (100, 75, 30), dtype=np.uint8)
        ocean = np.full((720, 1280), 255, dtype=np.uint8)
        cv_mod.cv2.rectangle(frame, (122, 216), (137, 235), (145, 209, 239), -1)
        detector = ai_mod.FishDetectorAI.__new__(ai_mod.FishDetectorAI)
        detector.input_w, detector.input_h = 640, 384
        detector._lock = threading.Lock()
        detector._net = _FakeNet([
            (125.0, 112.0, 20.0, 12.0, 0.94, 0.01),  # aquatic shadow at (250, 200)
            (515.0, 112.0, 20.0, 12.0, 0.94, 0.01),  # mirror control
            (65.0, 124.0, 16.0, 10.0, 0.94, 0.01),  # overlapping the quest text
        ])
        with patch.object(cv_mod, "get_fish_detector", return_value=detector):
            found = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertEqual({(fish.cx, fish.cy) for fish in found}, {(250.0, 200.0), (1030.0, 200.0)})

    def test_red_reticle_survives_outside_tool_buttons_on_both_shores(self) -> None:
        if not hasattr(cv_mod.cv2, "ellipse"):
            self.skipTest("requires real OpenCV runtime")
        vision = cv_mod.CoastalVision()
        for scale in (0.9, 1.0):
            for x in (220, 1060):
                with self.subTest(scale=scale, x=x):
                    frame = np.full((720, 1280, 3), (78, 105, 134), dtype=np.uint8)
                    color = (25, 15, 242)
                    cv_mod.cv2.ellipse(frame, (x, 630), (44, round(36 * scale)), 0, 0, 360, color, 5)
                    cv_mod.cv2.line(frame, (x - 5, 626), (x + 5, 634), color, 2)
                    cv_mod.cv2.line(frame, (x + 5, 626), (x - 5, 634), color, 2)
                    reticle = vision.detect_cast_reticle(frame, vertical_scale=scale)
                    self.assertIsNotNone(reticle)
                    self.assertEqual(reticle.state, "red")
                    self.assertAlmostEqual(reticle.cx, x, delta=4)

    def test_fish_detector_unmaps_letterbox_respects_exclude_hud_pier_and_water_gate(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1280x720 -> 640x360 with pad_y=12, scale=0.5.
        # Det 0: normal fish at 1280x720 (400, 300) -> letterbox (200, 162), size (40, 30)
        # Det 1: gold fish at 1280x720 (700, 260) -> letterbox (350, 142), size (44, 32)
        # Det 2: overlapping reticle at (500, 340) -> letterbox (250, 182) (must be excluded)
        # Det 3: on wooden pier at (960, 300) -> letterbox (480, 162) (must be excluded)
        # Det 4: wet-sand beach creature 50px outside water (x=870) -> letterbox (435, 162) (must be excluded by 22px water gate)
        det = ai_mod.FishDetectorAI(model_path=ai_mod.FISH_MODEL_PATH.with_name("__missing__.onnx"))
        det._net = _FakeNet(
            [
                (200.0, 162.0, 40.0, 30.0, 0.82, 0.05),
                (350.0, 142.0, 44.0, 32.0, 0.08, 0.76),
                (250.0, 182.0, 36.0, 28.0, 0.90, 0.01),
                (480.0, 162.0, 40.0, 30.0, 0.88, 0.02),
                (435.0, 162.0, 40.0, 30.0, 0.85, 0.02),
            ]
        )

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[:, :820] = 255
        pier = np.zeros((720, 1280), dtype=np.uint8)
        pier[200:400, 900:1040] = 255

        hits = det.detect(
            frame,
            conf_fish=0.25,
            conf_gold=0.35,
            hud_mask=cv_mod.build_hud_mask(720, 1280),
            exclude_xy=(500.0, 340.0),
            water_mask=water,
            max_water_dist_px=22.0,
            pier_mask=pier,
        )
        self.assertEqual(len(hits), 2)
        golds = [h for h in hits if h.is_gold]
        normals = [h for h in hits if not h.is_gold]
        self.assertEqual(len(golds), 1)
        self.assertEqual(len(normals), 1)
        self.assertAlmostEqual(golds[0].cx, 700.0, delta=3.0)
        self.assertAlmostEqual(golds[0].cy, 260.0, delta=3.0)
        self.assertAlmostEqual(normals[0].cx, 400.0, delta=3.0)
        self.assertAlmostEqual(normals[0].cy, 300.0, delta=3.0)

    def test_analyze_pier_obstacle_distinguishes_ahead_pier_from_empty_or_tiny_noise(self) -> None:
        empty = np.zeros((720, 1280), dtype=np.uint8)
        empty_st = ai_mod.analyze_pier_obstacle(empty)
        self.assertIsInstance(empty_st, ai_mod.PierAbsent)
        self.assertEqual(empty_st.total_px, 0)

        tiny = np.zeros((720, 1280), dtype=np.uint8)
        tiny[120:160, 500:540] = 255
        tiny_st = ai_mod.analyze_pier_obstacle(tiny)
        self.assertIsInstance(tiny_st, ai_mod.PierAbsent)
        self.assertEqual(tiny_st.total_px, 1600)

        side_only = np.zeros((720, 1280), dtype=np.uint8)
        side_only[480:680, 0:120] = 255  # 24,000 px far to the side/behind feet
        side_st = ai_mod.analyze_pier_obstacle(side_only)
        self.assertIsInstance(side_st, ai_mod.PierDetected)
        assert isinstance(side_st, ai_mod.PierDetected)
        self.assertFalse(side_st.triggers_bypass)
        self.assertEqual(side_st.total_px, 24000)
        self.assertIsInstance(side_st.pier_left_x, float)
        self.assertIsInstance(side_st.pier_top_y, float)
        self.assertIsInstance(side_st.side_front_px, int)

        ahead_pier = np.zeros((720, 1280), dtype=np.uint8)
        ahead_pier[140:380, 480:780] = 255
        st = ai_mod.analyze_pier_obstacle(ahead_pier)
        self.assertIsInstance(st, ai_mod.PierDetected)
        assert isinstance(st, ai_mod.PierDetected)
        self.assertTrue(st.triggers_bypass)
        self.assertTrue(st.blocking_center)
        self.assertGreater(st.ahead_px, 40000)

    def test_bundled_onnx_models_load_from_bytes_and_infer_cleanly(self) -> None:
        if not hasattr(cv_mod.cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        if ai_mod.COASTAL_SEG_MODEL_PATH.is_file():
            seg = ai_mod.CoastalSegmenterAI()
            try:
                self.assertTrue(seg.ready)
                res = seg.segment(np.zeros((720, 1280, 3), dtype=np.uint8))
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.ocean_mask.shape, (720, 1280))
                self.assertEqual(res.pier_mask.shape, (720, 1280))
            finally:
                seg.close()
        if ai_mod.FISH_MODEL_PATH.is_file():
            det = ai_mod.FishDetectorAI()
            try:
                self.assertTrue(det.ready)
                hits = det.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
                self.assertIsInstance(hits, list)
            finally:
                det.close()
        if ai_mod.RETICLE_CLS_MODEL_PATH.is_file():
            clf = ai_mod.ReticleClassifierAI()
            try:
                self.assertTrue(clf.ready)
                cls = clf.classify(np.zeros((720, 1280, 3), dtype=np.uint8), 640, 360)
                self.assertIsNotNone(cls)
                assert cls is not None
                self.assertIn(cls.label, ai_mod.RETICLE_CLASSES)
                self.assertAlmostEqual(sum(cls.probs), 1.0, places=4)
            finally:
                clf.close()

    def test_ort_ctypes_backend_matches_cv2_dnn_and_falls_back_cleanly(self) -> None:
        if not hasattr(cv_mod.cv2, "dnn"):
            self.skipTest("requires OpenCV dnn module")
        from obsyc.agent import ort_ctypes as ort_mod

        # 1. Fallback path: when ORT session creation returns None (e.g. missing DLL),
        # both detectors transparently fall back to opencv_dnn.
        if ai_mod.COASTAL_SEG_MODEL_PATH.is_file():
            with patch.object(ai_mod, "create_ort_session", return_value=None):
                seg_fb = ai_mod.CoastalSegmenterAI()
                try:
                    self.assertTrue(seg_fb.ready)
                    self.assertEqual(seg_fb.backend, "opencv_dnn")
                finally:
                    seg_fb.close()

        # 2. When bundled obsycfw/onnxruntime_obs.dll is present, verify ORT ctypes runs,
        # produces numerically equivalent outputs to cv2.dnn, and handles close() safely.
        dll = ort_mod.find_onnxruntime_dll()
        if dll is None:
            return

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        if ai_mod.COASTAL_SEG_MODEL_PATH.is_file():
            seg_ort = ai_mod.CoastalSegmenterAI(prefer_ort=True)
            seg_cv = ai_mod.CoastalSegmenterAI(prefer_ort=False)
            try:
                self.assertEqual(seg_ort.backend, "onnxruntime")
                self.assertEqual(seg_cv.backend, "opencv_dnn")
                small = cv_mod.cv2.resize(frame, (seg_ort.input_w, seg_ort.input_h), interpolation=cv_mod.cv2.INTER_AREA)
                blob = cv_mod.cv2.dnn.blobFromImage(
                    small, 1.0 / 255.0, (seg_ort.input_w, seg_ort.input_h), swapRB=True, crop=False
                )
                out_ort = ai_mod._infer_net(seg_ort._net, blob)
                out_cv = ai_mod._infer_net(seg_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                seg_tol = 5e-4 if getattr(seg_ort._net, "backend_device", "cpu") == "cpu" else 0.05
                self.assertLess(float(np.max(np.abs(out_ort - out_cv))), seg_tol)
            finally:
                seg_ort.close()
                seg_cv.close()

        if ai_mod.FISH_MODEL_PATH.is_file():
            det_ort = ai_mod.FishDetectorAI(prefer_ort=True)
            det_cv = ai_mod.FishDetectorAI(prefer_ort=False)
            try:
                self.assertEqual(det_ort.backend, "onnxruntime")
                self.assertEqual(det_cv.backend, "opencv_dnn")
                canvas, _, _, _ = det_ort._letterbox(frame)
                blob = cv_mod.cv2.dnn.blobFromImage(
                    canvas, 1.0 / 255.0, (det_ort.input_w, det_ort.input_h), swapRB=True, crop=False
                )
                out_ort = ai_mod._infer_net(det_ort._net, blob)
                out_cv = ai_mod._infer_net(det_cv._net, blob)
                self.assertEqual(out_ort.shape, out_cv.shape)
                # Class probabilities (rows 4..5) match within 5e-4 on CPU FP32; pixel coords (0..640) within 1e-2 px.
                det_cpu = getattr(det_ort._net, "backend_device", "cpu") == "cpu"
                self.assertLess(float(np.max(np.abs(out_ort[0, 4:, :] - out_cv[0, 4:, :]))), 5e-4 if det_cpu else 0.05)
                self.assertLess(float(np.max(np.abs(out_ort[0, :4, :] - out_cv[0, :4, :]))), 1e-2 if det_cpu else 5.0)
                # Closing twice must be idempotent and subsequent run() must fail cleanly.
                raw_sess = det_ort._net
                det_ort.close()
                det_ort.close()
                self.assertFalse(det_ort.ready)
                self.assertEqual(det_ort.backend, "none")
                with self.assertRaises(ort_mod.OrtCtypesError):
                    raw_sess.run(blob)
            finally:
                det_ort.close()
                det_cv.close()

        if ai_mod.RETICLE_CLS_MODEL_PATH.is_file():
            clf_ort = ai_mod.ReticleClassifierAI(prefer_ort=True)
            clf_cv = ai_mod.ReticleClassifierAI(prefer_ort=False)
            try:
                self.assertEqual(clf_ort.backend, "onnxruntime")
                self.assertEqual(clf_cv.backend, "opencv_dnn")
                r_ort = clf_ort.classify(frame, 640, 360)
                r_cv = clf_cv.classify(frame, 640, 360)
                self.assertIsNotNone(r_ort)
                self.assertIsNotNone(r_cv)
                assert r_ort is not None and r_cv is not None
                self.assertEqual(r_ort.label, r_cv.label)
                self.assertLess(
                    max(abs(a - b) for a, b in zip(r_ort.probs, r_cv.probs)),
                    5e-4,
                )
            finally:
                clf_ort.close()
                clf_cv.close()

    def test_pier_bypass_detours_inland_and_reacquires_same_ocean_side(self) -> None:
        run = _PierRun()
        yaws: list[int] = []

        # Realistic closed-loop pier-watching glide relative to player (640, 420):
        # 1) Pier ahead overlapping player (x=0..760, y=40..220) -> glide diagonally forward+right
        # 2) Pier shifted left clear of player (x=0..530, y=140..320) -> release right, walk forward
        # 3) Pier beside player (x=0..530, y=280..440) -> keep walking forward
        # 4) Pier trailing edge passed player feet (x=0..530, y=450..640) -> switch to forward+left return
        # 5) Back on normal shoreline lane (ocean left x<480, no pier) -> done!
        ocean_inland = np.zeros((720, 1280), dtype=np.uint8)
        ocean_inland[:, :180] = 255
        ocean_shore = np.zeros((720, 1280), dtype=np.uint8)
        ocean_shore[:, :480] = 255

        p1 = np.zeros((720, 1280), dtype=np.uint8)
        p1[40:220, :760] = 255
        p2 = np.zeros((720, 1280), dtype=np.uint8)
        p2[140:320, :530] = 255
        p3 = np.zeros((720, 1280), dtype=np.uint8)
        p3[280:440, :530] = 255
        p4 = np.zeros((720, 1280), dtype=np.uint8)
        p4[450:640, :530] = 255
        p5 = np.zeros((720, 1280), dtype=np.uint8)

        seg_seq = iter([
            (ocean_inland, p1),
            (ocean_inland, p2),
            (ocean_inland, p3),
            (ocean_inland, p4),
            (ocean_inland, p5),
            (ocean_shore, p5),
            (ocean_shore, p5),
        ])

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, _dy, **_kw: yaws.append(dx)),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_seq, (ocean_shore, p5))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=12.0),
            run.clock(step=0.30),
        ):
            ok = run.bypass("left", desired_offset_px=150.0, near_feet_px=3000)

        self.assertTrue(ok)
        # Closed-loop pier-watching glide uses ZERO camera yaw and glides forward+right -> forward -> forward+left!
        self.assertEqual(yaws, [])
        self.assertIn({"backward", "right"}, run.holds)
        downs = [k for k in run.events if k.startswith("down:")]
        self.assertIn("down:forward", downs)
        self.assertIn("down:right", downs)
        self.assertIn("down:left", downs)

    def test_pier_bypass_still_walks_forward_when_pier_exits_side_edge_in_phase1(self) -> None:
        run = _PierRun()

        # Wide ramp exits side edge after Phase 1 -> empty pier mask when Phase 2 begins.
        # Phase 2 must NOT exit on tick 1; it must walk forward for the fallback pass duration.
        empty_pier = np.zeros((720, 1280), dtype=np.uint8)
        ocean_right = np.zeros((720, 1280), dtype=np.uint8)
        ocean_right[:, 820:] = 255
        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(ocean_right, empty_pier)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=12.0),
            run.clock(step=0.35),
        ):
            ok = run.bypass("right", desired_offset_px=150.0)

        self.assertTrue(ok)
        # Must walk forward >= 6 ticks (~2.1s), never breaking on tick 1!
        self.assertGreaterEqual(run.forward_ticks, 6)

    def test_pier_bypass_returns_false_when_inland_route_stalls(self) -> None:
        run = _PierRun()

        blocked_pier = np.zeros((720, 1280), dtype=np.uint8)
        blocked_pier[140:380, 480:780] = 255
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)

        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty_oc, blocked_pier)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=0.2),
        ):
            ok = run.bypass("left", desired_offset_px=150.0)

        self.assertFalse(ok)

    def test_pier_bypass_returns_seaward_before_failing_after_inland_detour(self) -> None:
        run = _PierRun()
        walk_calls: list[tuple[tuple[str, ...], bool, bool]] = []

        # Pier ramp extending all the way left (ocean_side="right"): Phase 1 walks diagonally inland
        # with zero ocean visible until lateral abort budget triggers -> aborts early and retraces
        # diagonally backward+seaward ("backward", "right") with stop_on_pier=True so it never climbs
        # straight sideways onto the wooden pier ramp.
        wide_pier = np.zeros((720, 1280), dtype=np.uint8)
        wide_pier[120:320, :780] = 255
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        def _fake_walk(_rt, _ad, keys, _dur, **kw):
            walk_calls.append((tuple(keys), bool(kw.get("stop_on_shore_lane")), bool(kw.get("stop_on_pier"))))
            return "ocean"

        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty_oc, wide_pier)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            run.clock(step=0.45),
            patch.object(run.action, "_walk_guarded", side_effect=_fake_walk),
        ):
            ok = run.bypass("right", desired_offset_px=140.0)

        self.assertFalse(ok)
        self.assertEqual(walk_calls, [(("backward", "right"), True, True)])

    def test_pier_bypass_backs_straight_down_ramp_when_already_on_pier_deck(self) -> None:
        run = _PierRun()

        on_deck_pier = np.zeros((720, 1280), dtype=np.uint8)
        on_deck_pier[220:660, 200:860] = 255
        off_deck_pier = np.zeros((720, 1280), dtype=np.uint8)
        off_deck_pier[80:260, 100:520] = 255
        passed_pier = np.zeros((720, 1280), dtype=np.uint8)
        passed_pier[460:660, 100:520] = 255
        left_ocean = np.zeros((720, 1280), dtype=np.uint8)
        left_ocean[:, :440] = 255

        # First 2 captures during straight-backward ramp exit show feet leaving deck, then clear pass!
        seq = iter([
            (left_ocean, on_deck_pier),
            (left_ocean, off_deck_pier),
            (left_ocean, off_deck_pier),
            (left_ocean, passed_pier),
            (left_ocean, np.zeros((720, 1280), dtype=np.uint8)),
        ])
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(
                pier_mod,
                "segment_coastal_scene",
                side_effect=lambda *_a, **_kw: next(seq, (left_ocean, np.zeros((720, 1280), dtype=np.uint8))),
            ),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            run.clock(step=0.25),
        ):
            ok = run.bypass("left", desired_offset_px=55.0, near_feet_px=30000)

        self.assertTrue(ok)
        # First action must be straight backward (NOT sideways into bridge drop-off)!
        self.assertEqual(run.events[:2], ["down:backward", "up:backward"])

    def test_pier_bypass_phase2_keeps_forward_and_waits_for_side_front_clearance(self) -> None:
        run = _PierRun()
        snapshots = run.snapshots

        # Phase 1 close overlapping pier (pier_bottom_y >= 265 & blocking_center) must STILL hold
        # `forward + inland` (never pure sideways `right`), and Phase 2 with tiny top-left ocean
        # (< 5% ratio) + pier at bottom-left must hold pure `forward` while pier is in side-front
        # (`pier_top_y < 460`), then diagonal `forward + left` (never pure `left`).
        tiny_ocean = np.zeros((720, 1280), dtype=np.uint8)
        tiny_ocean[:180, :180] = 255
        full_ocean = np.zeros((720, 1280), dtype=np.uint8)
        full_ocean[:, :480] = 255

        p_close_overlap = np.zeros((720, 1280), dtype=np.uint8)
        p_close_overlap[160:340, 80:720] = 255  # close & overlapping player_x=640
        p_clear_p1 = np.zeros((720, 1280), dtype=np.uint8)
        p_clear_p1[450:660, 40:520] = 255  # pier_top_y ~ 454 (< 460 -> still side-front!)
        p_behind = np.zeros((720, 1280), dtype=np.uint8)
        p_behind[505:710, 40:520] = 255  # pier_top_y ~ 509 (>= 460 -> clear behind feet!)
        p_empty = np.zeros((720, 1280), dtype=np.uint8)

        seq = iter([
            (tiny_ocean, p_close_overlap),  # Phase 1 tick 1: close overlapping pier -> MUST hold {"forward", "right"}
            (tiny_ocean, p_clear_p1),       # Phase 1 tick 2: forward_s=0.5 >= 0.45, trailing_passed -> enter Phase 2
            (tiny_ocean, p_clear_p1),       # Phase 2 tick 1: pier still in side-front -> MUST hold pure {"forward"}
            (tiny_ocean, p_behind),         # Phase 2 tick 2: pier cleared behind feet & ocean < 5% -> MUST hold {"forward", "left"}
            (full_ocean, p_empty),          # Phase 2 tick 3: reacquired shoreline -> done
        ])
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seq, (full_ocean, p_empty))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=10.0),
            run.clock(step=0.50),
        ):
            ok = run.bypass("left", desired_offset_px=55.0)

        self.assertTrue(ok)
        # Never dropped forward into pure sideways strafe in EITHER Phase 1 or Phase 2!
        self.assertNotIn(frozenset({"right"}), snapshots)
        self.assertNotIn(frozenset({"left"}), snapshots)
        self.assertIn(frozenset({"forward", "right"}), snapshots)
        self.assertIn(frozenset({"forward"}), snapshots)
        self.assertIn(frozenset({"forward", "left"}), snapshots)

    def test_pier_bypass_finishes_wide_ramp_without_premature_abort_onto_deck(self) -> None:
        run = _PierRun()
        snapshots = run.snapshots

        # Reproduce exact wide-ramp right-ocean geometry: 3.5s of diagonal forward+left with
        # ocean ratio ~2.3% (< 4%) must NOT trigger premature inland_moved_s >= 3.0 abort into
        # pure right strafe onto the ramp; once pier_left_x clears 715px it walks straight forward
        # then diagonally forward+right back onto the shoreline.
        tiny_right_oc = np.zeros((720, 1280), dtype=np.uint8)
        tiny_right_oc[:200, 1175:] = 255  # ~2.3% ocean ratio
        shore_right_oc = np.zeros((720, 1280), dtype=np.uint8)
        shore_right_oc[:, 800:] = 255

        p_overlap = np.zeros((720, 1280), dtype=np.uint8)
        p_overlap[195:505, 560:1270] = 255  # overlapping player_x=640
        p_cleared_x = np.zeros((720, 1280), dtype=np.uint8)
        p_cleared_x[195:505, 725:1270] = 255  # cleared ramp tip (clr = 85 >= 75)
        p_behind = np.zeros((720, 1280), dtype=np.uint8)
        p_behind[480:700, 725:1270] = 255
        p_empty = np.zeros((720, 1280), dtype=np.uint8)

        seq = iter([
            (tiny_right_oc, p_overlap),    # t=0.5 -> fwd+left
            (tiny_right_oc, p_overlap),    # t=1.0
            (tiny_right_oc, p_overlap),    # t=1.5
            (tiny_right_oc, p_overlap),    # t=2.0
            (tiny_right_oc, p_overlap),    # t=2.5
            (tiny_right_oc, p_overlap),    # t=3.0
            (tiny_right_oc, p_overlap),    # t=3.5 (effective lateral = 2.45s < 4.0s!)
            (tiny_right_oc, p_cleared_x),  # t=4.0 -> switches to pure forward!
            (tiny_right_oc, p_behind),     # t=4.5 -> trailing_passed -> Phase 2!
            (tiny_right_oc, p_behind),     # Phase 2 tick 1 -> forward+right!
            (shore_right_oc, p_empty),     # Phase 2 tick 2 -> reacquired!
        ])
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seq, (shore_right_oc, p_empty))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            run.clock(step=0.50),
        ):
            ok = run.bypass("right", desired_offset_px=55.0)

        self.assertTrue(ok)
        self.assertNotIn(frozenset({"right"}), snapshots)
        self.assertIn(frozenset({"forward", "left"}), snapshots)
        self.assertIn(frozenset({"forward"}), snapshots)
        self.assertIn(frozenset({"forward", "right"}), snapshots)

    def test_coastal_pier_localizer_atlas_and_waypoint_planner(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.CoastalPierLocalizer()
        self.assertTrue(loc.ready)
        self.assertGreaterEqual(loc.keyframe_count, 10)
        # Blank frame returns None cleanly with zero false positives.
        self.assertIsNone(loc.estimate_pose(np.zeros((720, 1280, 3), dtype=np.uint8), ocean_side="right"))

        # Ocean right (+Y patrol, yaw=0): WP1 (-58,-95) -> WP2 (-58,+165) -> WP3 (+160,+380).
        p_south = pp.PierPose(x=280.0, y=-420.0, yaw_deg=0.0, inliers=25, keyframe="v1_0185")
        wps_r = pp.plan_pier_bypass_waypoints("right", p_south)
        self.assertEqual(len(wps_r), 3)
        self.assertLess(wps_r[0][0], -30.0)
        self.assertGreater(wps_r[1][1], wps_r[0][1])
        self.assertGreater(wps_r[2][0], 100.0)
        # From south approach (+280,-420) toward WP1 (-58,-95) at yaw=0 -> forward+left!
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_r[0][0] - p_south.x, wps_r[0][1] - p_south.y, 0.0),
            ("forward", "left"),
        )
        # Passing straight from WP1 to WP2 at yaw=0 -> forward!
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_r[1][0] - wps_r[0][0], wps_r[1][1] - wps_r[0][1], 0.0),
            ("forward",),
        )
        # Returning from WP2 to WP3 at yaw=0 -> forward+right!
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_r[2][0] - wps_r[1][0], wps_r[2][1] - wps_r[1][1], 0.0),
            ("forward", "right"),
        )

        # Ocean left (-Y patrol, yaw=180): from north (+180,+380) toward WP1 (-58,+155) -> forward+right!
        p_north = pp.PierPose(x=180.0, y=380.0, yaw_deg=180.0, inliers=22, keyframe="v2_0145")
        wps_l = pp.plan_pier_bypass_waypoints("left", p_north)
        self.assertEqual(len(wps_l), 3)
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_l[0][0] - p_north.x, wps_l[0][1] - p_north.y, 180.0),
            ("forward", "right"),
        )
        # Returning from WP2 (-58,-135) to WP3 (+220,-390) at yaw=180 -> forward+left!
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_l[2][0] - wps_l[1][0], wps_l[2][1] - wps_l[1][1], 180.0),
            ("forward", "left"),
        )

        # On-deck pose prepends straight ramp-exit waypoint (-50, 10) -> pure left down ramp at yaw=0!
        p_deck = pp.PierPose(x=98.0, y=-10.0, yaw_deg=0.0, inliers=15, keyframe="v1_0220")
        self.assertTrue(pp.is_pose_on_pier_deck(p_deck))
        wps_deck = pp.plan_pier_bypass_waypoints("right", p_deck)
        self.assertEqual(wps_deck[0], (-50.0, 10.0))
        self.assertEqual(
            pp.pier_world_delta_to_keys(wps_deck[0][0] - p_deck.x, wps_deck[0][1] - p_deck.y, 0.0),
            ("left",),
        )
        # Mild yaw tilt on sand bypass leg with keep_forward=True keeps W held (never snaps pure sideways inland).
        self.assertEqual(
            pp.pier_world_delta_to_keys(-260.0, -100.0, 175.0, keep_forward=True),
            ("forward", "right"),
        )
        # Camera yaw alignment squares inland-skewed camera back toward shore-parallel (0° / 180°).
        self.assertEqual(pp.pier_yaw_align_dx("right", -10.0), 52)
        self.assertEqual(pp.pier_yaw_align_dx("right", 2.0), 0)
        self.assertEqual(pp.pier_yaw_align_dx("left", -168.0), -62)
        self.assertEqual(pp.pier_yaw_align_dx("left", 168.0), 62)
        # Heavily skewed entries (e.g. +80° facing the pier wall) still square back smoothly, while 90°+ is rejected.
        self.assertEqual(pp.pier_yaw_align_dx("right", 80.0), -180)
        self.assertEqual(pp.pier_yaw_align_dx("right", 90.0), 0)  # outlier rejected

    def test_pier_bypass_with_3dof_pose_tracks_waypoints_and_hands_off_on_exit(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        run = _PierRun()
        snapshots = run.snapshots

        pose_seq = iter([
            pp.PierPose(x=250.0, y=-380.0, yaw_deg=0.0, inliers=26, keyframe="v1_0185"),  # entry -> WP1 (fwd+left)
            pp.PierPose(x=-52.0, y=-85.0, yaw_deg=0.0, inliers=28, keyframe="v1_0230"),   # reached WP1 -> WP2 (fwd)
            pp.PierPose(x=-55.0, y=168.0, yaw_deg=0.0, inliers=20, keyframe="v1_0285"),   # reached WP2 -> WP3 (fwd+right)
            None,  # pier scrolled off screen on final return leg -> keeps diagonal fwd+right until shoreline!
            None,
        ])

        class _FakePierLoc:
            ready = True

            def estimate_pose_tracked(self, *_a, **_kw):
                return (next(pose_seq, None), None)

        tiny_oc = np.zeros((720, 1280), dtype=np.uint8)
        tiny_oc[:180, 1175:] = 255
        shore_oc = np.zeros((720, 1280), dtype=np.uint8)
        shore_oc[:, 800:] = 255
        empty_pr = np.zeros((720, 1280), dtype=np.uint8)
        seg_seq = iter([
            (tiny_oc, empty_pr),
            (tiny_oc, empty_pr),
            (tiny_oc, empty_pr),
            (shore_oc, empty_pr),
        ])
        cam_moves: list[tuple[int, int]] = []
        with (
            patch.object(pier_mod, "get_coastal_pier_localizer", return_value=_FakePierLoc()),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_seq, (shore_oc, empty_pr))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=9.0),
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_moves.append((dx, dy)), True)[1]),
            run.clock(step=0.15),
        ):
            ok = run.bypass("right", desired_offset_px=55.0)

        self.assertTrue(ok)
        self.assertEqual(cam_moves, [])
        self.assertIn(frozenset({"forward", "left"}), snapshots)
        self.assertIn(frozenset({"forward"}), snapshots)
        self.assertIn(frozenset({"forward", "right"}), snapshots)
        self.assertNotIn(frozenset({"right"}), snapshots)

    def test_pier_bypass_with_3dof_pose_cuts_seaward_immediately_when_pier_clears_behind_feet(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        action = cf_mod.CoastalFishingAction()
        snapshots: list[frozenset[str]] = []
        logs: list[str] = []
        active: set[str] = set()

        class _GetOnlyBindings:
            def __init__(self, m):
                self._m = m

            def get(self, k, default=None):
                return self._m.get(k, default)

        class _FakeRuntime:
            stopped = False
            controller = SimpleNamespace()

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s):
                snapshots.append(frozenset(active))

            def log(self, m, **kw):
                logs.append(m)

        class _FakeAdapter:
            bindings = _GetOnlyBindings(
                {"forward": "forward", "backward": "backward", "left": "left", "right": "right"}
            )

            def release(self):
                active.clear()

            def _down(self, key):
                active.add(key)

            def _up(self, key):
                active.discard(key)

        # Exact replay of PASS 1 / PASS 3 from 10-09-02.mp4:
        # last_pose reaches (-48, +31) (inland corridor), next tick pier clears behind feet (top_y=564)
        # while SIFT pose becomes None -> MUST immediately cut diagonal forward+right WITHOUT logging
        # "位姿中途丢失" or falling back into mask Phase 1 extra straight `W`!
        pose_seq = iter([
            pp.PierPose(x=300.0, y=-440.0, yaw_deg=-10.0, inliers=20, keyframe="v3_0130"),
            pp.PierPose(x=-48.0, y=31.0, yaw_deg=-8.0, inliers=10, keyframe="v1_0220"),
            None,
            None,
        ])

        class _FakePierLoc:
            ready = True

            def estimate_pose_tracked(self, *_a, **_kw):
                return (next(pose_seq, None), None)

        tiny_oc = np.zeros((720, 1280), dtype=np.uint8)
        shore_oc = np.zeros((720, 1280), dtype=np.uint8)
        shore_oc[:, 800:] = 255
        p_beside = np.zeros((720, 1280), dtype=np.uint8)
        p_beside[390:620, 720:1220] = 255
        p_behind = np.zeros((720, 1280), dtype=np.uint8)
        p_behind[560:710, 720:1220] = 255  # pier_top_y ~ 563 >= 460 -> cleared behind feet!
        empty_pr = np.zeros((720, 1280), dtype=np.uint8)
        seg_seq = iter([
            (tiny_oc, p_beside),
            (tiny_oc, p_behind),
            (shore_oc, empty_pr),
        ])
        t_now = [0.0]

        def _fake_mono():
            t_now[0] += 0.15
            return t_now[0]

        cam_moves: list[tuple[int, int]] = []
        with (
            patch.object(pier_mod, "get_coastal_pier_localizer", return_value=_FakePierLoc()),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_seq, (shore_oc, empty_pr))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=9.0),
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_moves.append((dx, dy)), True)[1]),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
        ):
            ok = action._bypass_pier_obstacle(
                _FakeRuntime(),
                _FakeAdapter(),
                "right",
                desired_offset_px=55.0,
                near_feet_px=0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                init_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                init_ocean=np.zeros((720, 1280), dtype=np.uint8),
            )

        self.assertTrue(ok)
        # Initial pose (`yaw=-10°`, `inliers=20`) squares camera right (+dx); low-inlier frame (`inliers=10`) does not twitch.
        self.assertEqual(cam_moves, [(52, 0)])
        self.assertFalse(any("位姿中途丢失" in m for m in logs))
        self.assertIn(frozenset({"forward", "right"}), snapshots)

    def test_pier_return_handoff_handles_wide_clear_shallow_water_and_clean_stop(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp
        from obsyc.agent.navigation.models import NavigationError
        from obsyc.agent.task_control import TaskStopped

        # 1. Clear daytime shallow surf can leave `|steer_err_x| ~ 260` even when feet already touch
        #    the foam line (`ocean_ratio ~ 0.22-0.26`). Once the pier has left view, hand back cleanly.
        self.assertTrue(
            cf_mod._pier_return_shoreline_reacquired(
                SimpleNamespace(ocean_ratio=0.219, front_ocean_ratio=0.0, steer_err_x=-263.9),
                "left",
                pier_in_side_front=False,
                pier_total_px=0,
            )
        )
        self.assertTrue(
            cf_mod._pier_return_shoreline_reacquired(
                SimpleNamespace(ocean_ratio=0.260, front_ocean_ratio=0.0, steer_err_x=256.0),
                "right",
                pier_in_side_front=False,
                pier_total_px=0,
            )
        )
        # While still inland beside the pier (`ocean_ratio=0.071`) or pier still visible, do not exit early.
        self.assertFalse(
            cf_mod._pier_return_shoreline_reacquired(
                SimpleNamespace(ocean_ratio=0.071, front_ocean_ratio=0.0, steer_err_x=1081.0),
                "right",
                pier_in_side_front=False,
                pier_total_px=250_000,
            )
        )
        self.assertFalse(
            cf_mod._pier_return_shoreline_reacquired(
                SimpleNamespace(ocean_ratio=0.22, front_ocean_ratio=0.0, steer_err_x=256.0),
                "right",
                pier_in_side_front=False,
                pier_total_px=12_000,
            )
        )

        # 2. User-initiated TaskStopped during `_bypass_pier_with_pose` must propagate TaskStopped
        #    and release keys via `adapter.release()`, NEVER calling `adapter._up()` -> NavigationError.
        action = cf_mod.CoastalFishingAction()
        released = [False]

        class _GetOnlyBindings:
            def __init__(self, m):
                self._m = m

            def get(self, k, default=None):
                return self._m.get(k, default)

        class _StopRuntime:
            stopped = False
            controller = SimpleNamespace()

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s):
                self.stopped = True
                raise TaskStopped("任务已停止。")

            def log(self, _m, **kw):
                pass

        class _StrictAdapter:
            bindings = _GetOnlyBindings(
                {"forward": "forward", "backward": "backward", "left": "left", "right": "right"}
            )

            def _down(self, _key):
                pass

            def _up(self, _key):
                raise NavigationError("已停止导航。")

            def release(self):
                released[0] = True

        init_pose = pp.PierPose(x=204.0, y=219.0, yaw_deg=180.0, inliers=16, keyframe="v2_0150")
        with self.assertRaises(TaskStopped):
            action._bypass_pier_with_pose(
                _StopRuntime(),
                _StrictAdapter(),
                "left",
                init_pose,
                SimpleNamespace(ready=True, estimate_pose_tracked=lambda *_a, **_kw: (None, None)),
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertTrue(released[0])

    def test_reacquire_lost_coast_peak_sliver_and_raised_horizon_scan_ignore_sky(self) -> None:
        # 1. Helper checks: sky-blue exclusion & shortest 360° step offset.
        h, w = 100, 200
        deep_sea_bgr = np.full((h, w, 3), (185, 115, 25), dtype=np.uint8)
        bright_sky_bgr = np.full((h, w, 3), (250, 232, 200), dtype=np.uint8)
        upper_only = np.zeros((h, w), dtype=np.uint8)
        upper_only[:30, :] = 255
        lower_patch = np.zeros((h, w), dtype=np.uint8)
        lower_patch[40:70, 50:150] = 255

        self.assertEqual(cf_mod._ocean_scan_ratio(deep_sea_bgr, upper_only, exclude_top_frac=0.32, filter_sky=True), 0.0)
        self.assertEqual(cf_mod._ocean_scan_ratio(bright_sky_bgr, lower_patch, exclude_top_frac=0.32, filter_sky=True), 0.0)
        self.assertGreater(cf_mod._ocean_scan_ratio(deep_sea_bgr, lower_patch, exclude_top_frac=0.32, filter_sky=True), 0.20)
        self.assertEqual(cf_mod._rewind_scan_steps(16, 18), 2)
        self.assertEqual(cf_mod._rewind_scan_steps(2, 18), 16)
        self.assertEqual(cf_mod._rewind_scan_steps(18, 18), 0)

        # 2. Case A: top-down 18-step sweep (5040 px) sees only a 2.5% sliver at step 16 -> unwinds exact 2 steps back, walks, locks.
        action = cf_mod.CoastalFishingAction()
        empty = np.zeros((h, w), dtype=np.uint8)
        sliver = np.zeros((h, w), dtype=np.uint8)
        sliver[:10, :50] = 255  # 500 / 20000 = 2.5%
        close_oc = np.zeros((h, w), dtype=np.uint8)
        close_oc[:, :80] = 255  # 40%
        seg_a = [(empty, empty)] * 15 + [(sliver, empty)] + [(empty, empty)] * 2 + [(close_oc, empty)]
        seg_a_iter = iter(seg_a)
        cam_a: list[tuple[int, int]] = []
        walks_a: list[tuple[str, ...]] = []
        rt_a = SimpleNamespace(stopped=False, controller=object(), capture=lambda: deep_sea_bgr, sleep=lambda _s: None)
        ad_a = SimpleNamespace(release=lambda: None, check=lambda: None)
        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_a.append((dx, dy)), True)[1]),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_a_iter)),
            patch.object(scan_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(scan_mod, "detect_ocean_side", return_value="left"),
            patch.object(action, "_walk_guarded", side_effect=lambda _rt, _ad, keys, *_a, **_kw: walks_a.append(tuple(keys)) or "ocean"),
        ):
            side_a, ok_a = action._reacquire_lost_coast(rt_a, ad_a, "right", desired_offset_px=45.0, allow_map_return=False, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side_a, ok_a), ("left", True))
        self.assertEqual(walks_a, [("forward",)])
        # 18 scan steps (+280 = 5040px) + 2 exact rewind steps (-280) to land on step 16; never pitched up (dy == 0).
        self.assertTrue(all(dy == 0 for _, dy in cam_a))
        self.assertEqual([dx for dx, _ in cam_a[-2:]], [-280, -280])

        # 3. Case B: top-down sees 0% ocean across all 18 steps -> raises camera pitch, rejects bright sky on step 2,
        #    locks distant deep-sea ocean on step 3, restores top-down pitch, walks straight to sea!
        frame_seq = [deep_sea_bgr] * 18 + [deep_sea_bgr, bright_sky_bgr, deep_sea_bgr, deep_sea_bgr]
        seg_b = (
            [(empty, empty)] * 18
            + [(empty, empty), (lower_patch, empty), (lower_patch, empty), (close_oc, empty)]
        )
        f_iter = iter(frame_seq)
        s_iter = iter(seg_b)
        cam_b: list[tuple[int, int]] = []
        walks_b: list[tuple[str, ...]] = []
        pitch_restores = [0]
        rt_b = SimpleNamespace(stopped=False, controller=object(), capture=lambda: next(f_iter, deep_sea_bgr), sleep=lambda _s: None)
        ad_b = SimpleNamespace(release=lambda: None, check=lambda: None)
        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_b.append((dx, dy)), True)[1]),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(s_iter)),
            patch.object(scan_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(scan_mod, "detect_ocean_side", return_value="right"),
            patch.object(scan_mod, "pitch_to_top_down", side_effect=lambda *_a, **_kw: pitch_restores.__setitem__(0, pitch_restores[0] + 1)),
            patch.object(action, "_walk_guarded", side_effect=lambda _rt, _ad, keys, *_a, **_kw: walks_b.append(tuple(keys)) or "ocean"),
        ):
            side_b, ok_b = action._reacquire_lost_coast(rt_b, ad_b, "left", desired_offset_px=45.0, allow_map_return=False, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side_b, ok_b), ("right", True))
        self.assertTrue(any(dy < 0 for _, dy in cam_b))  # gently pitched up for horizon sweep
        self.assertEqual(pitch_restores[0], 1)  # restored full top-down before walking
        self.assertEqual(walks_b, [("forward",)])

        # 4. Case C (startup inland): `run()` with patrol_only=True triggers the same raised-horizon
        #    360° scan at startup when top-down sees 0% ocean, walks straight to sea, and enters patrol.
        import json

        seg_c_calls = [0]
        cam_c: list[tuple[int, int]] = []
        walks_c: list[tuple[str, ...]] = []
        logs_c: list[str] = []

        def _seg_open_c(_f, **_kw):
            seg_c_calls[0] += 1
            # Call 1 = init_frame, calls 2..19 = top-down 18 steps (all empty),
            # call 20 = raised step 1 (empty), call 21 = raised step 2 (distant horizon ocean!),
            # call 22+ = post-walk close ocean.
            if seg_c_calls[0] <= 20:
                return empty
            if seg_c_calls[0] == 21:
                return lower_patch
            return close_oc

        class _StartupRt:
            stopped = False
            controller = object()
            display_profile = cf_mod.DisplayProfile.WINDOWED
            capture_vertical_scale = 1.0

            def capture(self):
                return deep_sea_bgr

            def ocr(self, *_a, **_kw):
                return ()

            def sleep(self, _s):
                pass

            def log(self, m, **_kw):
                logs_c.append(str(m))
                if "开始沿海岸线巡逻" in str(m):
                    self.stopped = True

            def _foreground_input(self):
                return SimpleNamespace(
                    bindings={"forward": Binding("key", ord("W"))},
                    release=lambda: None,
                    release_key=lambda _code: None,
                    check=lambda: None,
                )

        fake_argv = SimpleNamespace(
            node_name="Obsyc_CoastalPatrolTest",
            custom_action_param=json.dumps({"patrol_only": True}),
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=_StartupRt()),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None)),
            patch.object(cf_mod, "FishingSessionTracker", return_value=SimpleNamespace(finish=lambda *a, **kw: None, try_detect_account=lambda *a, **kw: "default", fish_rarity={})),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_c.append((dx, dy)), True)[1]),
            patch.object(cf_mod, "segment_open_ocean", side_effect=_seg_open_c),
            patch.object(scan_mod, "pitch_to_top_down"),
            patch.object(scan_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", side_effect=lambda _f, ocean_mask=None: "right" if (ocean_mask is close_oc) else None) as detect_side,
            patch.object(scan_mod, "detect_ocean_side", detect_side),
            patch.object(action, "_walk_guarded", side_effect=lambda _rt, _ad, keys, *_a, **_kw: walks_c.append(tuple(keys)) or "ocean"),
            patch("obsyc.agent.telemetry.record_task_metrics"),
        ):
            action.run(object(), fake_argv)
        self.assertTrue(any(dy < 0 for _, dy in cam_c))
        self.assertEqual(walks_c, [("forward",)])
        self.assertTrue(any("开始沿海岸线巡逻" in m for m in logs_c))

        # 5. Case D (progressive multi-stage pitch-up for lower-DPI PCs):
        #    Stage 1 (-560 dy) sees 0% ocean across all 12 steps -> escalates to Stage 2 (-1120 dy total),
        #    spots distant ocean on Stage 2 step 1, and restores top-down with proportional downward steps (>= 8).
        stage_d_calls = [0]
        cam_d: list[tuple[int, int]] = []
        restore_steps_d: list[int] = []

        def _seg_d(_f, **_kw):
            stage_d_calls[0] += 1
            if stage_d_calls[0] <= 18:
                return (empty, empty)  # Stage 1 (all 18 steps): too steep on low DPI
            if stage_d_calls[0] == 19:
                return (lower_patch, empty)  # Stage 2 step 1: ocean now visible!
            return (close_oc, empty)

        rt_d = SimpleNamespace(stopped=False, controller=object(), capture=lambda: deep_sea_bgr, sleep=lambda _s: None)
        ad_d = SimpleNamespace(release=lambda: None, check=lambda: None)
        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (cam_d.append((dx, dy)), True)[1]),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=_seg_d),
            patch.object(scan_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(scan_mod, "detect_ocean_side", return_value="left"),
            patch.object(scan_mod, "pitch_to_top_down", side_effect=lambda *_a, **kw: restore_steps_d.append(int(kw.get("steps", 0)))),
            patch.object(action, "_walk_guarded", return_value="ocean"),
        ):
            side_d, ok_d, _ = action._scan_360_in_place(
                rt_d, ad_d, scan_sign=1, fallback_side="right", raised=True,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual((side_d, ok_d), ("left", True))
        total_up_d = sum(-dy for _, dy in cam_d if dy < 0)
        self.assertEqual(total_up_d, 1120)  # 2 stages * 560 dy
        self.assertEqual(len(restore_steps_d), 1)
        self.assertGreaterEqual(restore_steps_d[0], 8)

    def test_aim_reticle_ai_center_nudge_converges_and_skips_when_already_centered(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        oc = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_clock = [10.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)

        coastal = cv_mod.CoastalVision()

        # Case 1: approach lands on outer rim at 556 (76px from live AI fish center 480)
        # -> conservative approach step (<=320) + 1 safe center-nudge to 510!
        moves_1: list[tuple[int, int]] = []
        seq_1 = iter([
            cv_mod.CastReticle("miss", 620, 340, 0.9, 0.45, 18, 120),
            cv_mod.CastReticle("hit", 556, 340, 0.95, 0.96, 0, 195),
            cv_mod.CastReticle("hit", 510, 340, 0.95, 0.97, 0, 198),
        ])
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq_1, None)
        ai_fish_1 = cv_mod.FishShadow(480.0, 340.0, 400, 80.0, (460, 325, 40, 30), 160.0, False, "ai_fish")

        with _aim_scene(moves_1, fake_clock, oc, [ai_fish_1]):
            res1 = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish_1, ocean_side="left"
            )

        self.assertEqual(res1.status, "hit_cast")
        self.assertLessEqual(abs(moves_1[0][0]), 320)
        self.assertEqual(res1.drop_xy, (510, 340))
        self.assertEqual(len(moves_1), 2)

        # Case 2: approach already lands near center at 492 (12px from 480) -> immediate release, zero extra nudge!
        moves_2: list[tuple[int, int]] = []
        seq_2 = iter([
            cv_mod.CastReticle("miss", 620, 340, 0.9, 0.45, 18, 120),
            cv_mod.CastReticle("hit", 492, 340, 0.95, 0.97, 0, 198),
        ])
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq_2, None)
        with _aim_scene(moves_2, fake_clock, oc, [ai_fish_1]):
            res2 = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish_1, ocean_side="left"
            )

        self.assertEqual(res2.status, "hit_cast")
        self.assertEqual(len(moves_2), 1)
        self.assertEqual(res2.drop_xy, (492, 340))

        # Case 3: tighter 18px off-center lock (>14px) -> triggers one safe center-nudge!
        moves_3: list[tuple[int, int]] = []
        seq_3 = iter([
            cv_mod.CastReticle("miss", 620, 340, 0.9, 0.45, 18, 120),
            cv_mod.CastReticle("hit", 498, 340, 0.95, 0.96, 0, 195),
            cv_mod.CastReticle("hit", 484, 340, 0.95, 0.97, 0, 198),
        ])
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq_3, None)
        with _aim_scene(moves_3, fake_clock, oc, [ai_fish_1]):
            res3 = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish_1, ocean_side="left"
            )

        self.assertEqual(res3.status, "hit_cast")
        self.assertEqual(len(moves_3), 2)
        self.assertEqual(res3.drop_xy, (484, 340))

    def test_aim_reticle_coarse_to_fine_and_cross_cast_gain_memory(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        oc = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_clock = [40.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)
        tracker = cv_mod.CoastalAdaptiveTracker()
        ai_fish = cv_mod.FishShadow(760.0, 340.0, 400, 82.0, (740, 325, 40, 30), 180.0, False, "ai_fish")

        # Cast 1: starts far on red shore (x=520 -> dist=240px) with true PC ratio ~2.0 counts/px.
        # Uncalibrated step 1 uses capped 0.78x (dx=360) -> moves 180px to x=700 (dist=60px),
        # learning gain_x = 0.55*3.2 + 0.45*2.0 = 2.66; step 2 (dist=60 <= 75) brakes with 0.55x!
        moves_1: list[tuple[int, int]] = []
        seq_1 = iter([
            cv_mod.CastReticle("red", 520, 340, 0.2, 0.7, 0, 400),
            cv_mod.CastReticle("miss", 700, 340, 0.9, 0.45, 16, 110),
            cv_mod.CastReticle("hit", 756, 340, 0.96, 0.97, 0, 198),
        ])
        coastal = cv_mod.CoastalVision()
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq_1, None)

        with _aim_scene(moves_1, fake_clock, oc, [ai_fish]):
            res1 = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish, ocean_side="right", tracker=tracker
            )

        self.assertEqual(res1.status, "hit_cast")
        self.assertEqual(len(moves_1), 2)
        # Step 1 (far, uncalibrated) capped <= 360; step 2 (near dist=60px) finely damped << step 1!
        self.assertEqual(moves_1[0][0], 360)
        self.assertLess(moves_1[1][0], 110)
        self.assertIsNotNone(tracker.reticle_gain)
        assert tracker.reticle_gain is not None
        self.assertLess(tracker.reticle_gain[0], 2.8)

        # Cast 2: reuses persisted gain_x from tracker immediately on step 1 -> smaller, accurate coarse step!
        moves_2: list[tuple[int, int]] = []
        seq_2 = iter([
            cv_mod.CastReticle("red", 560, 340, 0.2, 0.7, 0, 400),  # dist=200px (>150 -> 0.92x with learned gain)
            cv_mod.CastReticle("hit", 755, 340, 0.96, 0.97, 0, 198),
        ])
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq_2, None)
        with _aim_scene(moves_2, fake_clock, oc, [ai_fish]):
            res2 = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish, ocean_side="right", tracker=tracker
            )

        self.assertEqual(res2.status, "hit_cast")
        self.assertEqual(len(moves_2), 1)
        expected_dx = int(round(200.0 * tracker.reticle_gain[0] * 0.92))
        self.assertLessEqual(abs(moves_2[0][0] - expected_dx), 35)

    def test_aim_reticle_ai_center_nudge_rolls_back_immediately_when_slipping_off_solid(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        oc = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_clock = [20.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)

        moves: list[tuple[int, int]] = []
        # Step 1 ("miss") observes live AI fish on the locked aiming camera and calibrates gain;
        # Step 2 hits outer rim at 550 (70px from live AI center 480) -> center-nudge slips to "miss"
        # -> immediately steps back (-cdx, -cdy) and releases on confirmed solid back_ret at (550, 340).
        seq = iter([
            cv_mod.CastReticle("miss", 620, 340, 0.90, 0.45, 18, 120),
            cv_mod.CastReticle("hit", 550, 340, 0.95, 0.96, 0, 195),
            cv_mod.CastReticle("miss", 495, 340, 0.90, 0.48, 16, 110),
            cv_mod.CastReticle("hit", 550, 340, 0.95, 0.96, 0, 195),
        ])
        coastal = cv_mod.CoastalVision()
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq, None)
        ai_fish = cv_mod.FishShadow(480.0, 340.0, 400, 82.0, (460, 325, 40, 30), 160.0, False, "ai_fish")

        with _aim_scene(moves, fake_clock, oc, [ai_fish]):
            res = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish, ocean_side="left"
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (550, 340))
        # Move 0: miss->hit approach; Move 1: center-nudge; Move 2: exact inverse rollback!
        self.assertEqual(len(moves), 3)
        self.assertEqual(moves[2], (-moves[1][0], -moves[1][1]))

    def test_aim_reticle_never_nudges_toward_stale_pre_aim_coordinates_on_frame1_hit(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        oc = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_clock = [30.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)

        moves: list[tuple[int, int]] = []
        # Holding LMB panned the camera so reticle opens ALREADY on solid "hit" at (342, 330),
        # while `initial_target` (293, 322) is stale pre-aim coordinates (49px away).
        # Must release immediately without nudging left toward stale pre-aim coords!
        coastal = cv_mod.CoastalVision()
        coastal.detect_cast_reticle = lambda _f, **kw: cv_mod.CastReticle("hit", 342, 330, 0.96, 0.97, 0, 195)
        pre_aim_fish = cv_mod.FishShadow(293.0, 322.0, 3390, 88.0, (265, 300, 56, 44), 350.0, False, "ai_fish")

        with _aim_scene(moves, fake_clock, oc, []):
            res = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=pre_aim_fish, ocean_side="left"
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (342, 330))
        self.assertEqual(moves, [])

    def test_solid_ring_tolerates_bright_shallow_arc_while_rejecting_dashed_ring(self) -> None:
        import cv2
        from obsyc.agent import coastal_vision as cv_mod

        coastal = cv_mod.CoastalVision()
        self.assertTrue(coastal.reticle_ready)
        # Synthesize a solid white ellipse over a half-bright shallow-water background (left half bright
        # green, right half deep blue) so ring contrast dips on one arc (cov ~ 0.55..0.75, tr <= 6).
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        frame[:, :155] = (140, 175, 115)  # bright shallow green-teal
        frame[:, 155:] = (110, 75, 35)    # deep blue water
        cx, cy = 160, 150
        # Draw solid outer ring (rx=56, ry=34) centered at (cx, cy + 8)
        cv2.ellipse(frame, (cx, cy + 8), (56, 34), 0, 0, 360, (240, 245, 240), 3, cv2.LINE_AA)
        hsv_roi = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        solid_ret = coastal._classify_bobber_ring(hsv_roi, 0, 0, 0.90, 1.0, cx, cy)
        self.assertIsNotNone(solid_ret)
        assert solid_ret is not None
        self.assertEqual(solid_ret.state, "hit")
        self.assertLessEqual(solid_ret.transitions, 10)

        # Now draw a 20-dash ring on dark water -> must remain "miss" even with crisp bright dashes.
        frame_dash = np.full((320, 320, 3), (110, 75, 35), dtype=np.uint8)
        for k in range(20):
            a0 = k * 18.0
            cv2.ellipse(frame_dash, (cx, cy + 8), (56, 34), 0, a0, a0 + 8.0, (240, 245, 240), 3, cv2.LINE_AA)
        dash_ret = coastal._classify_bobber_ring(cv2.cvtColor(frame_dash, cv2.COLOR_BGR2HSV), 0, 0, 0.90, 1.0, cx, cy)
        self.assertIsNotNone(dash_ret)
        assert dash_ret is not None
        self.assertEqual(dash_ret.state, "miss")
        self.assertGreater(dash_ret.transitions, 16)

    def test_red_reticle_detects_thin_dashed_ring_with_center_star_and_rejects_empty_ring(self) -> None:
        import cv2
        from obsyc.agent import coastal_vision as cv_mod

        coastal = cv_mod.CoastalVision()
        frame = np.full((720, 1280, 3), (110, 165, 115), dtype=np.uint8)
        cx, cy = 640, 360
        # Thin red dashed ellipse (~0.06 fill ratio, matching live invalid-cast reticle) + center star.
        for k in range(18):
            a0 = k * 20.0
            cv2.ellipse(frame, (cx, cy), (38, 28), 0, a0, a0 + 8.0, (55, 60, 225), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, (55, 60, 225), -1)
        with patch.object(cv_mod, "get_reticle_classifier", return_value=None):
            ret = coastal.detect_cast_reticle(frame)
            self.assertIsNotNone(ret)
            assert ret is not None
            self.assertEqual(ret.state, "red")
            self.assertLess(ret.score, 0.08)
            self.assertLessEqual(abs(ret.cx - cx), 4)
            self.assertLessEqual(abs(ret.cy - cy), 4)

            # Same red dashed ring WITHOUT center star must be rejected.
            frame_no_star = frame.copy()
            cv2.circle(frame_no_star, (cx, cy), 10, (110, 165, 115), -1)
            self.assertIsNone(coastal.detect_cast_reticle(frame_no_star))

    def test_reticle_ai_refines_solid_miss_red_and_rejects_none_clutter(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        coastal = cv_mod.CoastalVision()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        base_miss = cv_mod.CastReticle("miss", 500, 320, 0.88, 0.48, 8, 90)

        class _FakeClf:
            def __init__(self, label: str, conf: float):
                self._label = label
                self._conf = conf

            def classify(self, _bgr, _cx, _cy, *, vertical_scale=1.0):
                return ai_mod.ReticleClassification(self._label, self._conf, (0.0, 0.0, 0.0, 0.0))

        # 1. AI confidently upgrades bright-shallow solid ring from OpenCV "miss" -> "hit".
        with patch.object(cv_mod, "get_reticle_classifier", return_value=_FakeClf("solid", 0.96)):
            out = coastal._refine_white_reticle(frame, base_miss, 0.88, 1.0, 500, 312, 1.0)
            self.assertIsNotNone(out)
            assert out is not None
            self.assertEqual(out.state, "hit")

        # 2. AI confidently rejects bright surf foam ("none") -> None.
        with patch.object(cv_mod, "get_reticle_classifier", return_value=_FakeClf("none", 0.94)):
            self.assertIsNone(coastal._refine_white_reticle(frame, base_miss, 0.88, 1.0, 500, 312, 1.0))

        # 3. Low-confidence AI preserves OpenCV classification.
        with patch.object(cv_mod, "get_reticle_classifier", return_value=_FakeClf("solid", 0.55)):
            out = coastal._refine_white_reticle(frame, base_miss, 0.88, 1.0, 500, 312, 1.0)
            self.assertIsNotNone(out)
            assert out is not None
            self.assertEqual(out.state, "miss")

        # 4. Strong bobber match with dipped ring contrast recovers via high-confidence AI.
        with patch.object(cv_mod, "get_reticle_classifier", return_value=_FakeClf("solid", 0.95)):
            out = coastal._refine_white_reticle(frame, None, 0.82, 1.0, 500, 312, 1.0)
            self.assertIsNotNone(out)
            assert out is not None
            self.assertEqual(out.state, "hit")

    def test_aim_reticle_center_nudge_skips_distant_target_beyond_single_fish_lock_radius(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        oc = np.full((720, 1280), 255, dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_clock = [40.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)

        moves: list[tuple[int, int]] = []
        # Reticle turns solid at 575 (95px away from live AI fish at 480 > 78px lock radius)
        # -> release immediately on confirmed solid lock instead of dragging off to another fish.
        seq = iter([
            cv_mod.CastReticle("miss", 620, 340, 0.90, 0.45, 18, 120),
            cv_mod.CastReticle("hit", 575, 340, 0.95, 0.96, 0, 195),
        ])
        coastal = cv_mod.CoastalVision()
        coastal.detect_cast_reticle = lambda _f, **kw: next(seq, None)
        ai_fish = cv_mod.FishShadow(480.0, 340.0, 400, 82.0, (460, 325, 40, 30), 160.0, False, "ai_fish")

        with _aim_scene(moves, fake_clock, oc, [ai_fish]):
            res = cv_mod.aim_and_cast_reticle(
                rt, adapter, coastal, fvision, mode="strict", initial_target=ai_fish, ocean_side="left"
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (575, 340))
        self.assertEqual(len(moves), 1)


    def test_detect_and_segment_return_safely_if_closed_during_inference(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        det = ai_mod.FishDetectorAI(
            model_path=ai_mod.FISH_MODEL_PATH.with_name("__missing__.onnx"),
            prefer_ort=False,
        )
        det._net = _FakeNet([])
        with patch.object(det, "_letterbox", side_effect=lambda bgr: (det.close(), (np.zeros((384, 640, 3), dtype=np.uint8), 0.5, 0, 12))[1]):
            self.assertEqual(det.detect(frame), [])

        seg = ai_mod.CoastalSegmenterAI(
            model_path=ai_mod.COASTAL_SEG_MODEL_PATH.with_name("__missing__.onnx"),
            prefer_ort=False,
        )
        seg._net = _FakeNet([])
        with patch.object(ai_mod.cv2, "resize", side_effect=lambda *a, **kw: (seg.close(), np.zeros((192, 320, 3), dtype=np.uint8))[1]):
            self.assertIsNone(seg.segment(frame))

    def test_get_ort_runtime_caches_explicit_dll_path(self) -> None:
        import tempfile
        from pathlib import Path
        from obsyc.agent import ort_ctypes as ort_mod

        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / "onnxruntime_obs.dll"
            dll.write_bytes(b"placeholder")
            created: list[Path] = []
            with (
                patch.object(ort_mod, "_RUNTIMES_BY_PATH", {}),
                patch.object(ort_mod, "find_onnxruntime_dll", return_value=dll),
                patch.object(ort_mod, "_OrtRuntime", side_effect=lambda p: (created.append(p), object())[1]),
            ):
                rt1 = ort_mod.get_ort_runtime(dll)
                rt2 = ort_mod.get_ort_runtime(dll)
                self.assertIsNotNone(rt1)
                self.assertIs(rt1, rt2)
                self.assertEqual(len(created), 1)

    def test_find_onnxruntime_dll_prefers_obsycfw_binary_path_on_windows(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from obsyc.agent import ort_ctypes as ort_mod

        if os.name != "nt":
            self.skipTest("find_onnxruntime_dll is Windows-only")
        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / "onnxruntime_obs.dll"
            dll.write_bytes(b"placeholder")
            with patch.dict(os.environ, {"OBSYCFW_BINARY_PATH": tmp}):
                self.assertEqual(ort_mod.find_onnxruntime_dll(), dll)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux shared-library names")
    def test_find_onnxruntime_dll_uses_linux_sonames(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from obsyc.agent import ort_ctypes as ort_mod

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            soname = base / "libonnxruntime.so.1"
            soname.write_bytes(b"placeholder")
            with patch.dict(os.environ, {"OBSYCFW_BINARY_PATH": tmp}):
                self.assertEqual(ort_mod.find_onnxruntime_dll(), soname)

            obsyc_variant = base / "libonnxruntime_obs.so"
            obsyc_variant.write_bytes(b"placeholder")
            with patch.dict(os.environ, {"OBSYCFW_BINARY_PATH": tmp}):
                self.assertEqual(ort_mod.find_onnxruntime_dll(), obsyc_variant)

            explicit = base / "custom-onnxruntime.so.1"
            explicit.write_bytes(b"placeholder")
            with patch.dict(os.environ, {"OBSYCFW_BINARY_PATH": tmp}):
                self.assertEqual(ort_mod.find_onnxruntime_dll(explicit), explicit)

            self.assertEqual(
                ort_mod._onnxruntime_library_names(),
                ("libonnxruntime_obs.so", "libonnxruntime.so.1", "libonnxruntime.so"),
            )

    def test_pier_localizer_multi_lighting_atlas_and_ocean_side_filter(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.CoastalPierLocalizer()
        self.assertTrue(loc.ready)
        self.assertGreaterEqual(loc.keyframe_count, 40)

        # Verify hemisphere filtering only queries matching ocean_side keyframes.
        queried_names: list[str] = []
        fake_feats = pp._BevFeatures(
            pts=np.zeros((20, 2), dtype=np.float32),
            desc=np.zeros((20, 128), dtype=np.float32),
        )

        def _rec_match(_feats, kf, **_kw):
            queried_names.append(kf.name)
            return None

        with (
            patch.object(loc, "_extract_bev_features", return_value=fake_feats),
            patch.object(loc, "_match_keyframe", side_effect=_rec_match),
        ):
            loc.estimate_pose(np.zeros((720, 1280, 3), dtype=np.uint8), ocean_side="left")
        left_count = len(queried_names)
        self.assertGreater(left_count, 0)
        self.assertLess(left_count, loc.keyframe_count)
        kf_yaws = {k.name: k.yaw_deg for k in loc.keyframes}
        self.assertTrue(all(abs(kf_yaws[n]) >= 80.0 for n in queried_names))

        queried_names.clear()
        with (
            patch.object(loc, "_extract_bev_features", return_value=fake_feats),
            patch.object(loc, "_match_keyframe", side_effect=_rec_match),
        ):
            loc.estimate_pose(np.zeros((720, 1280, 3), dtype=np.uint8), ocean_side="right")
        self.assertGreater(len(queried_names), 0)
        self.assertLess(len(queried_names), loc.keyframe_count)
        self.assertTrue(all(abs(kf_yaws[n]) <= 100.0 for n in queried_names))

    def test_pier_2d_fallback_sidesteps_wide_close_ramp_wall_and_recovers(self) -> None:
        action = cf_mod.CoastalFishingAction()
        snapshots: list[frozenset[str]] = []
        active: set[str] = set()

        class _FakeRuntime:
            stopped = False
            controller = SimpleNamespace()

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s):
                snapshots.append(frozenset(active))

            def log(self, _m, **kw):
                pass

        class _FakeAdapter:
            bindings = {"forward": "forward", "backward": "backward", "left": "left", "right": "right"}

            def release(self):
                active.clear()

            def _down(self, key):
                active.add(key)

            def _up(self, key):
                active.discard(key)

        tiny_ocean = np.zeros((720, 1280), dtype=np.uint8)
        tiny_ocean[:180, :180] = 255
        full_ocean = np.zeros((720, 1280), dtype=np.uint8)
        full_ocean[:, :480] = 255

        # Wide close ramp extending to x=960 (clr = 640 - 960 = -320 <= -220, bottom_y = 280 >= 240):
        # 45-deg forward+right would smash straight into the ramp wall -> must step pure {"right"} first!
        p_wide_wall = np.zeros((720, 1280), dtype=np.uint8)
        p_wide_wall[20:285, 40:965] = 255
        p_cleared = np.zeros((720, 1280), dtype=np.uint8)
        p_cleared[140:340, 40:540] = 255
        p_behind = np.zeros((720, 1280), dtype=np.uint8)
        p_behind[500:700, 40:520] = 255
        p_empty = np.zeros((720, 1280), dtype=np.uint8)

        seq = iter([
            (tiny_ocean, p_wide_wall),
            (tiny_ocean, p_cleared),
            (tiny_ocean, p_behind),
            (tiny_ocean, p_behind),
            (full_ocean, p_empty),
        ])
        t_now = [0.0]

        def _fake_mono():
            t_now[0] += 0.50
            return t_now[0]

        with (
            patch.object(pier_mod, "get_coastal_pier_localizer", return_value=None),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seq, (full_ocean, p_empty))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
        ):
            ok = action._bypass_pier_obstacle(
                _FakeRuntime(),
                _FakeAdapter(),
                "left",
                desired_offset_px=55.0,
                near_feet_px=0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                init_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                init_ocean=np.zeros((720, 1280), dtype=np.uint8),
            )

        self.assertTrue(ok)
        self.assertEqual(snapshots[0], frozenset({"right"}))
        self.assertIn(frozenset({"forward"}), snapshots)

    def test_pitch_to_top_down_default_stroke_covers_low_dpi_mice(self) -> None:
        moves: list[tuple[int, int]] = []
        rt = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: None)
        ad = SimpleNamespace(check=lambda: None)
        with patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]):
            cf_mod.pitch_to_top_down(rt, ad, cf_mod._COASTAL_MODE_CONFIG)
        total_dy = sum(dy for _, dy in moves)
        self.assertGreaterEqual(total_dy, 2400)

    def test_pier_lost_pose_handoff_refreshes_live_feet_state_and_finishes_cleanly(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        action = cf_mod.CoastalFishingAction()
        key_events: list[str] = []
        active: set[str] = set()

        class _FakeRuntime:
            stopped = False
            controller = SimpleNamespace()

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s):
                pass

            def log(self, _m, **kw):
                pass

        class _FakeAdapter:
            bindings = {"forward": "forward", "backward": "backward", "left": "left", "right": "right"}

            def release(self):
                active.clear()

            def _down(self, key):
                key_events.append(f"down:{key}")
                active.add(key)

            def _up(self, key):
                key_events.append(f"up:{key}")
                active.discard(key)

        full_ocean = np.zeros((720, 1280), dtype=np.uint8)
        full_ocean[:, :480] = 255
        p_behind = np.zeros((720, 1280), dtype=np.uint8)
        p_behind[500:700, 40:500] = 255  # pier already behind feet, near_feet_px == 0!
        p_empty = np.zeros((720, 1280), dtype=np.uint8)

        seq = iter([
            (full_ocean, p_behind),  # fresh_f live check after lost pose -> near_feet_px=0 (no backward!)
            (full_ocean, p_behind),  # Phase 1 tick 1 -> trailing_passed once forward_s >= 0.45
            (full_ocean, p_behind),  # Phase 1 tick 2 -> trailing_passed!
            (full_ocean, p_empty),   # Phase 2 tick 1 -> reacquired shoreline!
        ])
        t_now = [0.0]

        def _fake_mono():
            t_now[0] += 0.50
            return t_now[0]

        fake_loc = SimpleNamespace(
            ready=True,
            estimate_pose_tracked=lambda *_a, **_kw: (
                pp.PierPose(x=180.0, y=320.0, yaw_deg=175.0, inliers=20, keyframe="v2_0060"),
                None,
            ),
        )
        with (
            patch.object(pier_mod, "get_coastal_pier_localizer", return_value=fake_loc),
            patch.object(action, "_bypass_pier_with_pose", return_value="lost"),
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seq, (full_ocean, p_empty))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
        ):
            ok = action._bypass_pier_obstacle(
                _FakeRuntime(),
                _FakeAdapter(),
                "left",
                desired_offset_px=55.0,
                near_feet_px=30000,  # stale pre-pose on-deck value!,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                init_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                init_ocean=np.zeros((720, 1280), dtype=np.uint8),
            )

        self.assertTrue(ok)
        # Must NOT blindly back up on stale pre-pose near_feet_px after 3-DOF already moved off deck!
        self.assertNotIn("down:backward", key_events)

    def test_pier_shuttle_test_mode_bypasses_walks_runout_and_flips_180(self) -> None:
        action = cf_mod.CoastalFishingAction()
        logs: list[str] = []
        turn_calls: list[str] = []
        bypass_calls: list[str] = []
        t_now = [0.0]

        def _fake_mono():
            t_now[0] += 0.6
            return t_now[0]

        class _ShuttleAdapter:
            bindings = {
                "forward": Binding("key", ord("W")),
                "backward": Binding("key", ord("S")),
                "left": Binding("key", ord("A")),
                "right": Binding("key", ord("D")),
                "sprint": Binding("key", 0xA0),
            }

            def foreground(self):
                return False

            def check(self):
                pass

            def release(self):
                pass

            def release_key(self, _code):
                pass

            def _down(self, _k):
                pass

            def _up(self, _k):
                pass

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        right_oc = np.zeros((720, 1280), dtype=np.uint8)
        right_oc[:, 760:] = 255
        pier_ahead = np.zeros((720, 1280), dtype=np.uint8)
        pier_ahead[20:260, 320:1020] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda m, **kw: logs.append(str(m)),
            _foreground_input=lambda: _ShuttleAdapter(),
        )

        # First 2 patrol ticks see pier -> trigger bypass; then 4 clear ticks walk past shuttle_post_pass_s (1.8s)
        # -> auto smooth turnaround -> stop cleanly!
        seg_step = [0]

        def _seg(_f, **_kw):
            seg_step[0] += 1
            if seg_step[0] <= 2:
                return (right_oc, pier_ahead)
            return (right_oc, empty)

        def _fake_bypass(_rt, _ad, side, **_kw):
            bypass_calls.append(side)
            action._last_pier_bypass_mode = "3dof"
            return True

        def _fake_smooth(_rt, _ad, old_side, **_kw):
            turn_calls.append(old_side)
            rt.stopped = True
            return ("smooth_turned", "left" if old_side == "right" else "right", 0)

        fake_argv = SimpleNamespace(
            node_name="Obsyc_PierBypassTest",
            custom_action_param='{"patrol_only": true, "pier_shuttle_test": true, "shuttle_post_pass_s": 1.8, "pier_bypass_mode": "3dof"}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not upload telemetry in shuttle test")))),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", side_effect=_seg),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "coastal_scene_motion", return_value=12.0),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action, "_bypass_pier_obstacle", side_effect=_fake_bypass),
            patch.object(action, "_try_smooth_turn_with_streak", side_effect=_fake_smooth),
        ):
            ok = action.run(object(), fake_argv)

        self.assertTrue(ok)
        self.assertEqual(bypass_calls, ["right"])
        self.assertEqual(turn_calls, ["right"])
        self.assertTrue(any("3-DOF 闭环 1 次" in m for m in logs))

    def test_unified_contour_2d_pier_passes_smoothly_without_interrupt_and_flips_in_shuttle(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        right_oc = np.zeros((720, 1280), dtype=np.uint8)
        right_oc[:, 760:] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)
        pier_ahead = np.zeros((720, 1280), dtype=np.uint8)
        pier_ahead[110:270, 420:1060] = 255
        # Pier 90px to right of player: large near_feet_px (>13k) yet 0% under feet [390:460, 590:690].
        pier_beside = np.zeros((720, 1280), dtype=np.uint8)
        pier_beside[160:480, 730:1220] = 255

        t_now = [0.0]

        def _fake_mono() -> float:
            t_now[0] += 0.65
            return t_now[0]

        logs: list[str] = []
        turn_calls: list[str] = []
        plan_kwargs: list[dict[str, object]] = []

        class _ShuttleAdapter:
            bindings = SimpleNamespace(get=lambda k, default=None: k)

            def check(self) -> None:
                pass

            def foreground(self) -> bool:
                return True

            def release(self) -> None:
                pass

            def _down(self, _b) -> None:
                pass

            def _up(self, _b) -> None:
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda m, **kw: logs.append(str(m)),
            _foreground_input=lambda: _ShuttleAdapter(),
        )

        # Ticks 1-2: pier ahead; Tick 3: pier-only beside (0% ocean);
        # Ticks 4-5: 2-frame flicker (empty, empty) -> held pier mask prevents lost_coast;
        # Ticks 6+: pier cleared & back on right coastline -> logs pass -> walks runout -> flips!
        seg_step = [0]

        def _seg(_f, **_kw):
            seg_step[0] += 1
            if seg_step[0] <= 2:
                return (right_oc, pier_ahead)
            if seg_step[0] == 3:
                return (empty, pier_beside)
            if seg_step[0] in (4, 5):
                return (empty, empty)
            return (right_oc, empty)

        real_plan = cf_mod.plan_coastal_contour_2d

        def _spy_plan(*args, **kwargs):
            plan_kwargs.append(dict(kwargs))
            return real_plan(*args, **kwargs)

        def _fake_smooth(_rt, _ad, old_side, **_kw):
            turn_calls.append(old_side)
            rt.stopped = True
            return ("smooth_turned", "left" if old_side == "right" else "right", 0)

        fake_argv = SimpleNamespace(
            node_name="Obsyc_PierBypassTest",
            custom_action_param='{"patrol_only": true, "pier_shuttle_test": true, "shuttle_post_pass_s": 1.8}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None)),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", side_effect=_seg),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "coastal_scene_motion", return_value=12.0),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod, "plan_coastal_contour_2d", side_effect=_spy_plan),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(
                action,
                "_bypass_pier_obstacle",
                side_effect=AssertionError("unified contour_2d mode must not interrupt into _bypass_pier_obstacle"),
            ),
            patch.object(action, "_try_smooth_turn_with_streak", side_effect=_fake_smooth),
        ):
            ok = action.run(object(), fake_argv)

        self.assertTrue(ok)
        self.assertEqual(turn_calls, ["right"])
        self.assertTrue(any(kw.get("pier_extra_pad_px") == 52.0 and kw.get("allow_pier_only") is True for kw in plan_kwargs))
        held_pier_calls = [kw for kw in plan_kwargs if kw.get("pier_mask") is not None]
        self.assertGreaterEqual(len(held_pier_calls), 5)
        self.assertTrue(any("贴边绿线转视角" in m for m in logs))
        self.assertTrue(any("2D 绿线贴边 1 次" in m for m in logs))
        self.assertFalse(any("3-DOF 闭环" in m for m in logs))
        self.assertFalse(any("踩上码头桥面" in m for m in logs))
        self.assertFalse(any("丢海" in m or "暂未看到深海" in m for m in logs))

    def test_unified_contour_deck_backoff_caps_at_3_and_falls_back_to_turnaround(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        right_oc = np.zeros((720, 1280), dtype=np.uint8)
        right_oc[:, 760:] = 255
        pier_under_feet = np.zeros((720, 1280), dtype=np.uint8)
        pier_under_feet[350:520, 500:780] = 255  # 100% coverage under [390:460, 590:690]

        t_now = [0.0]

        def _fake_mono() -> float:
            t_now[0] += 0.5
            return t_now[0]

        back_downs = [0]
        turn_calls: list[str] = []

        class _DeckAdapter:
            bindings = SimpleNamespace(get=lambda k, default=None: cf_mod.Binding("key", 83 if k == "backward" else 87))

            def check(self) -> None:
                pass

            def foreground(self) -> bool:
                return True

            def release(self) -> None:
                pass

            def release_key(self, _code: int) -> None:
                pass

            def _down(self, b) -> None:
                if getattr(b, "code", None) == 83:
                    back_downs[0] += 1

            def _up(self, _b) -> None:
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            _foreground_input=lambda: _DeckAdapter(),
        )

        def _fake_smooth(_rt, _ad, old_side, *, label="", **_kw):
            turn_calls.append(label)
            rt.stopped = True
            return ("smooth_turned", "left" if old_side == "right" else "right", 0)

        fake_argv = SimpleNamespace(
            node_name="Obsyc_PierBypassTest",
            custom_action_param='{"patrol_only": true, "pier_shuttle_test": true}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False)),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None)),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(right_oc, pier_under_feet)),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action, "_try_smooth_turn_with_streak", side_effect=_fake_smooth),
        ):
            action.run(object(), fake_argv)

        # Two bounded straight backoffs, then the 3rd trigger hands off to turnaround instead of looping S forever.
        self.assertEqual(back_downs[0], 2)
        self.assertEqual(turn_calls, ["码头桥面脱困"])

    def test_coastal_fishing_always_sprint_keeps_shift_on_during_curves_and_brakes_on_fish(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        left_oc = np.zeros((720, 1280), dtype=np.uint8)
        left_oc[:, :460] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)
        sprint_wants: list[tuple[bool, float]] = []
        tick = [0]

        class _SprintAdapter:
            bindings = SimpleNamespace(get=lambda k, default=None: k)

            def check(self) -> None:
                pass

            def foreground(self) -> bool:
                return True

            def release(self) -> None:
                pass

            def _down(self, _b) -> None:
                pass

            def _up(self, _b) -> None:
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
            _foreground_input=lambda: _SprintAdapter(),
        )

        class _SpySprintSync:
            def __init__(self, *_a, **_kw) -> None:
                pass

            def sync(self, _f, _now, *, want: bool, min_interval_s: float = 1.8, **_kw) -> bool:
                sprint_wants.append((bool(want), float(min_interval_s)))
                if not want and tick[0] >= 2:
                    rt.stopped = True
                return True

            def brake_live(self, *_a, **_kw) -> None:
                pass

        curved_plan = cv_mod.Contour2DPlan(
            bearing_deg=28.0,
            preview_bearing_deg=35.0,
            dist_to_lane_px=15.0,
            player_ocean_dist_px=60.0,
        )
        fish_hit = cv_mod.FishShadow(360.0, 260.0, 900, 85.0, (340, 245, 40, 30), 300.0, False, "ai_fish")

        def _detect_fish(*_a, **_kw):
            tick[0] += 1
            return [] if tick[0] == 1 else [fish_hit]

        fake_argv = SimpleNamespace(
            node_name="Obsyc_CoastalFishing",
            custom_action_param='{"always_sprint": true, "auto_eat": false, "record_harvest": false}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None)),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "FishingSessionTracker", return_value=SimpleNamespace(finish=lambda *a, **kw: None, try_detect_account=lambda *a, **kw: "default", fish_rarity={})),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(cf_mod, "dismiss_fishing_blocking_popup", return_value=(False, None)),
            patch.object(cf_mod, "detect_incoming_call_popup", return_value=None),
            patch.object(casting_mod, "is_map_overlay_frame", return_value=False),
            patch.object(cf_mod, "is_cast_line_active", return_value=False),
            patch.object(cf_mod, "segment_open_ocean", return_value=left_oc),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(left_oc, empty)),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", return_value="left"),
            patch.object(cf_mod, "detect_fish_shadows", side_effect=_detect_fish),
            patch.object(cf_mod, "plan_coastal_contour_2d", return_value=curved_plan),
            patch.object(cf_mod, "_PatrolSprintSync", _SpySprintSync),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod, "pitch_to_top_down"),
        ):
            action.run(object(), fake_argv)

        # Tick 1 (curved 28° patrol): still requests sprint ON with fast 0.6s cooldown;
        # Tick 2 (fish spotted): immediately brakes sprint OFF before aiming.
        self.assertIn((True, 0.6), sprint_wants)
        self.assertIn((False, 0.6), sprint_wants)

    def test_pier_3dof_pose_progress_prevents_smooth_sand_false_stall_while_jitter_stalls(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        right_oc = np.zeros((720, 1280), dtype=np.uint8)
        right_oc[:, 760:] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)
        p_ahead = np.zeros((720, 1280), dtype=np.uint8)
        p_ahead[20:220, 420:1050] = 255

        class _MiniAdapter:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D"}

            def release(self):
                pass

            def _down(self, _k):
                pass

            def _up(self, _k):
                pass

        # Case A: mot == 0.0 (textureless flat beach sand) for 8 ticks, but 3-DOF pose advances 25px/tick -> MUST NOT stall!
        poses_moving = iter([
            pp.PierPose(x=260.0, y=-390.0, yaw_deg=0.0, inliers=20, keyframe="v1_0160"),
            pp.PierPose(x=220.0, y=-340.0, yaw_deg=0.0, inliers=20, keyframe="v1_0185"),
            pp.PierPose(x=170.0, y=-280.0, yaw_deg=0.0, inliers=20, keyframe="v1_0195"),
            pp.PierPose(x=110.0, y=-220.0, yaw_deg=0.0, inliers=20, keyframe="v1_0205"),
            pp.PierPose(x=40.0, y=-150.0, yaw_deg=0.0, inliers=20, keyframe="v1_0220"),
            pp.PierPose(x=-30.0, y=-80.0, yaw_deg=0.0, inliers=20, keyframe="v1_0230"),
            pp.PierPose(x=-30.0, y=50.0, yaw_deg=0.0, inliers=20, keyframe="v1_0260"),
            pp.PierPose(x=180.0, y=200.0, yaw_deg=0.0, inliers=20, keyframe="v3_0330"),
        ])
        segs_moving = iter([(empty, p_ahead)] * 7 + [(right_oc, empty)])
        t_a = [0.0]

        def _mono_a():
            t_a[0] += 0.25
            return t_a[0]

        rt_a = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: None, log=lambda *a, **kw: None)
        loc_a = SimpleNamespace(
            ready=True,
            estimate_pose_tracked=lambda *_a, **_kw: (next(poses_moving, None), None),
        )
        with (
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(segs_moving, (right_oc, empty))),
            patch.object(pier_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(pier_mod, "coastal_scene_motion", return_value=0.0),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_a),
        ):
            res_a = action._bypass_pier_with_pose(
                rt_a,
                _MiniAdapter(),
                "right",
                pp.PierPose(x=295.0, y=-425.0, yaw_deg=0.0, inliers=20, keyframe="v1_0160"),
                loc_a,
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_a, "ok")

        # Case B: truly stuck with +-3px SIFT jitter around (295, -425) and mot == 0.0 -> MUST detect blocked!
        jitter = [295.0, 298.0, 293.0, 297.0, 294.0, 296.0, 295.0, 297.0]
        j_idx = [0]

        def _jitter_pose(*_a, **_kw):
            x = jitter[min(j_idx[0], len(jitter) - 1)]
            j_idx[0] += 1
            return pp.PierPose(x=x, y=-425.0, yaw_deg=0.0, inliers=20, keyframe="v1_0160")

        t_b = [0.0]

        def _mono_b():
            t_b[0] += 0.25
            return t_b[0]

        rt_b = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: None, log=lambda *a, **kw: None)
        loc_b = SimpleNamespace(
            ready=True,
            estimate_pose_tracked=lambda *_a, **_kw: (_jitter_pose(), None),
        )
        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, p_ahead)),
            patch.object(pier_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(pier_mod, "coastal_scene_motion", return_value=0.0),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_b),
        ):
            res_b = action._bypass_pier_with_pose(
                rt_b,
                _MiniAdapter(),
                "right",
                pp.PierPose(x=295.0, y=-425.0, yaw_deg=0.0, inliers=20, keyframe="v1_0160"),
                loc_b,
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_b, "blocked")

    def test_pier_localizer_hybrid_live_vo_bridges_when_atlas_misses(self) -> None:
        import cv2
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.CoastalPierLocalizer()
        if not loc.ready:
            self.skipTest("pier atlas missing")

        # Synthesize a rich textured ground image and translate it cleanly in image space
        # while emptying the static atlas keyframes so ONLY live BEV VO can track it.
        rng = np.random.default_rng(20261208)
        base = np.full((720, 1280, 3), 120, dtype=np.uint8)
        for _ in range(180):
            cx = int(rng.integers(240, 940))
            cy = int(rng.integers(120, 560))
            rad = int(rng.integers(8, 28))
            col = tuple(int(v) for v in rng.integers(30, 235, size=3))
            cv2.circle(base, (cx, cy), rad, col, -1)
            cv2.rectangle(base, (cx - rad, cy - rad // 2), (cx + rad // 2, cy + rad), (255 - col[0], col[1], 255 - col[2]), 2)

        # Keep localizer ready with an unreachable dummy atlas keyframe so atlas lookup misses.
        from dataclasses import replace

        dummy_pts = np.zeros((12, 2), dtype=np.float32)
        dummy_desc = np.zeros((12, 128), dtype=np.float32)
        assert isinstance(loc._atlas, pp._LoadedPierAtlas)
        loc._atlas = replace(
            loc._atlas,
            keyframes=(
                pp.PierKeyframe("dummy_far", 999.0, 999.0, 180.0, dummy_pts, dummy_desc),
            ),
        )

        # Seed anchor from base frame at known left-ocean entry pose (+150, +250, 180°).
        feats0 = loc._extract_bev_features(base)
        self.assertIsNotNone(feats0)
        assert feats0 is not None
        qpts0, qdesc0 = feats0.pts, feats0.desc
        self.assertGreaterEqual(len(qpts0), 40)
        p0 = pp.PierPose(x=150.0, y=250.0, yaw_deg=180.0, inliers=40, keyframe="tl_nt_l1")
        anchor0 = pp.PierVoAnchor(pose=p0, pts=qpts0, desc=qdesc0, hops=0)

        # Shift scene down-left by (dx=-24, dy=+36) -> player moved forward+right (inland) cleanly!
        M_shift = np.float32([[1.0, 0.0, -24.0], [0.0, 1.0, 36.0]])
        shifted = cv2.warpAffine(base, M_shift, (1280, 720), borderValue=(120, 120, 120))
        pose1, anchor1 = loc.estimate_pose_tracked(
            shifted,
            hint_xy=(p0.x, p0.y),
            ocean_side="left",
            vo_anchor=anchor0,
        )
        self.assertIsNotNone(pose1)
        assert pose1 is not None and anchor1 is not None
        self.assertEqual(pose1.keyframe, "live_vo")
        self.assertGreaterEqual(pose1.inliers, 20)
        # Moving scene left (inland toward player) & down (forward toward -Y) must decrease x and decrease y.
        self.assertLess(pose1.x, p0.x - 10.0)
        self.assertLess(pose1.y, p0.y - 10.0)
        self.assertLess(abs(pp.wrap_angle_deg(pose1.yaw_deg - 180.0)), 4.0)

        # Hop budget exhaustion stops open-loop VO drift cleanly.
        exhausted = pp.PierVoAnchor(pose=p0, pts=qpts0, desc=qdesc0, hops=12)
        pose_ex, _ = loc.estimate_pose_tracked(
            shifted,
            hint_xy=(p0.x, p0.y),
            ocean_side="left",
            vo_anchor=exhausted,
            max_vo_hops=12,
        )
        self.assertIsNone(pose_ex)

    def test_pier_3dof_lost_pose_wall_clock_and_pure_inland_abort_under_lag(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty = np.zeros((720, 1280), dtype=np.uint8)
        p_ahead = np.zeros((720, 1280), dtype=np.uint8)
        p_ahead[200:360, 480:620] = 255

        class _Bindings:
            def get(self, k, default=None):
                return k if k in ("forward", "backward", "left", "right") else default

        # Case 1: Under high lag (0.40s/tick), losing lock right when `last_valid_keys` is pure inland
        # (`{"right"}` on ocean_side="left") MUST abort immediately on the first missed tick instead
        # of coasting 5 ticks (~2.0s) straight inland!
        held_history: list[frozenset[str]] = []
        active: set[str] = set()

        class _LagAdapter:
            bindings = _Bindings()

            def release(self):
                active.clear()

            def _down(self, k):
                active.add(k)

            def _up(self, k):
                active.discard(k)

        t_lag = [0.0]

        def _mono_lag():
            t_lag[0] += 0.40
            return t_lag[0]

        # Entry on sand at (+170, +315, 180°) -> WP0 is (-32, +115).
        # Tick 1 locks at (+65, +112, 180°), where WP0 is pure inland (`last_valid_keys == {"right"}`).
        # Tick 2 drops lock (`None`) under 0.40s/tick stutter -> must abort IMMEDIATELY (no extra coast tick!).
        rt_1 = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: held_history.append(frozenset(active)),
            log=lambda *a, **kw: None,
        )
        poses_1 = iter([
            (pp.PierPose(x=65.0, y=112.0, yaw_deg=180.0, inliers=20, keyframe="tl_nt_l1"), None),
            (None, None),
            (None, None),
        ])
        loc_1 = SimpleNamespace(ready=True, estimate_pose_tracked=lambda *_a, **_kw: next(poses_1, (None, None)))
        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, p_ahead)),
            patch.object(pier_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_lag),
        ):
            res_1 = action._bypass_pier_with_pose(
                rt_1,
                _LagAdapter(),
                "left",
                pp.PierPose(x=170.0, y=315.0, yaw_deg=180.0, inliers=25, keyframe="tl_nt_l1"),
                loc_1,
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_1, "lost")
        self.assertEqual(
            held_history,
            [frozenset({"forward", "right"}), frozenset({"right"})],
            f"pure-inland coast must abort immediately on first missed tick under lag: {held_history}",
        )

        # Case 2: Diagonal coasting (`{"forward", "right"}`) under 0.40s/tick lag is wall-clock capped
        # (`<= 0.65s`), aborting after at most 2 ticks instead of 5 ticks (~2.0s).
        held_history_2: list[frozenset[str]] = []
        active.clear()
        t_lag_2 = [0.0]

        def _mono_lag_2():
            t_lag_2[0] += 0.40
            return t_lag_2[0]

        rt_2 = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: held_history_2.append(frozenset(active)),
            log=lambda *a, **kw: None,
        )
        loc_2 = SimpleNamespace(ready=True, estimate_pose_tracked=lambda *_a, **_kw: (None, None))
        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, p_ahead)),
            patch.object(pier_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_lag_2),
        ):
            res_2 = action._bypass_pier_with_pose(
                rt_2,
                _LagAdapter(),
                "left",
                pp.PierPose(x=170.0, y=315.0, yaw_deg=180.0, inliers=25, keyframe="tl_nt_l1"),
                loc_2,
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_2, "lost")
        self.assertLessEqual(len(held_history_2), 2, f"wall-clock cap must bound lag coasting: {held_history_2}")

    def test_pier_localizer_vo_does_not_burn_hops_on_moderate_inlier_small_steps(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.CoastalPierLocalizer()
        if not loc.ready:
            self.skipTest("pier atlas missing")

        from dataclasses import replace

        p0 = pp.PierPose(x=300.0, y=-400.0, yaw_deg=-12.0, inliers=13, keyframe="tl_nt_r3")
        pts = np.zeros((32, 2), dtype=np.float32)
        desc = np.zeros((32, 128), dtype=np.float32)
        feats = pp._BevFeatures(pts=pts, desc=desc)
        anchor0 = pp.PierVoAnchor(pose=p0, pts=pts, desc=desc, hops=0)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert isinstance(loc._atlas, pp._LoadedPierAtlas)
        loc._atlas = replace(
            loc._atlas,
            keyframes=(
                pp.PierKeyframe("dummy_far", 999.0, 999.0, 0.0, pts[:12], desc[:12]),
            ),
        )

        # Small 30px step with night-typical 17 inliers must NOT burn a VO hop.
        p_small = pp.PierPose(x=275.0, y=-385.0, yaw_deg=-10.0, inliers=17, keyframe="live_vo")
        with (
            patch.object(loc, "_extract_bev_features", return_value=feats),
            patch.object(loc, "_match_keyframe", return_value=None),
            patch.object(loc, "_match_live_vo_anchor", return_value=p_small),
        ):
            pose_s, anchor_s = loc.estimate_pose_tracked(
                dummy_frame,
                hint_xy=(p0.x, p0.y),
                ocean_side="right",
                vo_anchor=anchor0,
            )
        self.assertIsNotNone(pose_s)
        self.assertIs(anchor_s, anchor0)
        self.assertEqual(anchor_s.hops, 0)

        # Low inliers (13 < 15) with real displacement (30px >= 25px) DOES promote cleanly.
        p_low = pp.PierPose(x=275.0, y=-385.0, yaw_deg=-10.0, inliers=13, keyframe="live_vo")
        with (
            patch.object(loc, "_extract_bev_features", return_value=feats),
            patch.object(loc, "_match_keyframe", return_value=None),
            patch.object(loc, "_match_live_vo_anchor", return_value=p_low),
        ):
            pose_l, anchor_l = loc.estimate_pose_tracked(
                dummy_frame,
                hint_xy=(p0.x, p0.y),
                ocean_side="right",
                vo_anchor=anchor0,
            )
        self.assertIsNotNone(pose_l)
        assert anchor_l is not None
        self.assertEqual(anchor_l.hops, 1)

        # Large >= 65px step with strong inliers DOES promote cleanly.
        p_far = pp.PierPose(x=240.0, y=-350.0, yaw_deg=-10.0, inliers=28, keyframe="live_vo")
        with (
            patch.object(loc, "_extract_bev_features", return_value=feats),
            patch.object(loc, "_match_keyframe", return_value=None),
            patch.object(loc, "_match_live_vo_anchor", return_value=p_far),
        ):
            pose_f, anchor_f = loc.estimate_pose_tracked(
                dummy_frame,
                hint_xy=(p0.x, p0.y),
                ocean_side="right",
                vo_anchor=anchor0,
            )
        self.assertIsNotNone(pose_f)
        assert anchor_f is not None
        self.assertEqual(anchor_f.hops, 1)

    def test_pier_bypass_reprobes_3dof_on_closer_approach_after_frame0_miss(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty = np.zeros((720, 1280), dtype=np.uint8)
        # Pier prominently in front (`ahead_px >= 40000`) on right-ocean approach.
        p_front = np.zeros((720, 1280), dtype=np.uint8)
        p_front[150:390, 560:860] = 255

        probe_calls = [0]
        locked_pose = pp.PierPose(x=288.0, y=-410.0, yaw_deg=-10.0, inliers=16, keyframe="tl_nt_r3")

        def _fake_probe(_bgr, **_kw):
            probe_calls[0] += 1
            # Frame 0 misses at range; tick after approaching closer locks cleanly!
            if probe_calls[0] == 1:
                return (None, None)
            return (locked_pose, None)

        fake_loc = SimpleNamespace(ready=True, estimate_pose_tracked=_fake_probe)

        class _Bindings:
            def get(self, k, default=None):
                return k if k in ("forward", "backward", "left", "right") else default

        class _Adapter:
            bindings = _Bindings()
            released = 0

            def release(self):
                self.released += 1

            def _down(self, _k):
                pass

            def _up(self, _k):
                pass

        t_now = [0.0]

        def _mono():
            t_now[0] += 0.14
            return t_now[0]

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(pier_mod, "get_coastal_pier_localizer", return_value=fake_loc),
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, p_front)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono),
            patch.object(action, "_bypass_pier_with_pose", return_value="ok") as mock_3dof,
        ):
            ok = action._bypass_pier_obstacle(
                rt,
                _Adapter(),
                "right",
                desired_offset_px=45.0,
                init_frame=frame,
                init_ocean=empty,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertTrue(ok)
        self.assertEqual(action._last_pier_bypass_mode, "3dof")
        self.assertEqual(probe_calls[0], 2)
        mock_3dof.assert_called_once()

    def test_pier_atlas_supports_both_legacy_and_upgraded_piers_without_starvation(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.CoastalPierLocalizer()
        self.assertTrue(loc.ready)

        left_legacy = [k for k in loc.keyframes if abs(k.yaw_deg) >= 80.0 and not k.name.startswith("p2_")]
        left_p2 = [k for k in loc.keyframes if abs(k.yaw_deg) >= 80.0 and k.name.startswith("p2_")]
        right_legacy = [k for k in loc.keyframes if abs(k.yaw_deg) <= 100.0 and not k.name.startswith("p2_")]
        right_p2 = [k for k in loc.keyframes if abs(k.yaw_deg) <= 100.0 and k.name.startswith("p2_")]
        self.assertGreaterEqual(len(left_legacy), 10)
        self.assertGreaterEqual(len(right_legacy), 15)
        self.assertGreaterEqual(len(left_p2), 8)
        self.assertGreaterEqual(len(right_p2), 8)

        # Even inside dense legacy approach clusters, full-hemisphere distance ordering keeps
        # ALL legacy and upgraded keyframes searchable without skin classification or truncation.
        right_ordered = loc._select_ordered_keyframes(hint_xy=(292.0, -414.0), ocean_side="right")
        self.assertEqual(len(right_ordered), len(right_legacy) + len(right_p2))
        self.assertTrue(any(k.name.startswith("p2_") for k in right_ordered))
        self.assertTrue(any(not k.name.startswith("p2_") for k in right_ordered))

        left_ordered = loc._select_ordered_keyframes(hint_xy=(170.0, 312.0), ocean_side="left")
        self.assertEqual(len(left_ordered), len(left_legacy) + len(left_p2))
        self.assertTrue(any(k.name.startswith("p2_") for k in left_ordered))
        self.assertTrue(any(not k.name.startswith("p2_") for k in left_ordered))

    def test_pier_localizer_missing_atlas_stays_unavailable_and_preserves_anchor(self) -> None:
        from pathlib import Path
        import tempfile
        from obsyc.agent import coastal_pier_pose as pp

        with tempfile.TemporaryDirectory() as tmp:
            loc = pp.CoastalPierLocalizer(atlas_path=Path(tmp) / "missing_atlas.npz")
        self.assertFalse(loc.ready)
        self.assertIsInstance(loc._atlas, pp._PierAtlasUnavailable)
        self.assertEqual(loc.keyframe_count, 0)
        self.assertEqual(loc.keyframes, ())
        self.assertEqual(loc._select_ordered_keyframes(hint_xy=None, ocean_side="left"), [])

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIsNone(loc.estimate_pose(frame, ocean_side="left"))
        anchor = pp.PierVoAnchor(
            pose=pp.PierPose(x=10.0, y=20.0, yaw_deg=0.0, inliers=20, keyframe="kf"),
            pts=np.zeros((16, 2), dtype=np.float32),
            desc=np.zeros((16, 128), dtype=np.float32),
            hops=1,
        )
        pose, next_anchor = loc.estimate_pose_tracked(frame, ocean_side="left", vo_anchor=anchor)
        self.assertIsNone(pose)
        self.assertIs(next_anchor, anchor)

    def test_pier_3dof_clears_upgraded_bevel_and_never_orbits_return_wp3(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp
        from obsyc.agent.coastal_ai import PierDetected

        # 1. Tiny far-seaward dock sliver above feet (`side_front_px=404`) must not falsely
        #    hold `pier_in_side_front` once the main pier body is behind the player.
        sliver_st = PierDetected(
            ahead_px=0,
            near_feet_px=0,
            total_px=6328,
            pier_bottom_y=714.0,
            blocking_center=False,
            triggers_bypass=False,
            pier_left_x=209.0,
            pier_right_x=422.0,
            pier_top_y=41.0,
            side_front_px=404,
        )
        self.assertFalse(cf_mod._is_pier_in_side_front(sliver_st))
        real_wall_st = PierDetected(
            ahead_px=0,
            near_feet_px=0,
            total_px=40000,
            pier_bottom_y=620.0,
            blocking_center=False,
            triggers_bypass=False,
            pier_left_x=180.0,
            pier_right_x=520.0,
            pier_top_y=360.0,
            side_front_px=12000,
        )
        self.assertTrue(cf_mod._is_pier_in_side_front(real_wall_st))

        # 2. Approaching the upgraded ramp bevel at `(-17.1, -131.8)` must keep diagonal
        #    `forward+left` toward `WP1=(-52,-105)` instead of prematurely switching to pure `forward`.
        action = cf_mod.CoastalFishingAction()
        held_history: list[frozenset[str]] = []
        active: set[str] = set()

        class _Bindings:
            def get(self, k, default=None):
                return k if k in ("forward", "backward", "left", "right") else default

        class _Adapter:
            bindings = _Bindings()

            def release(self):
                active.clear()

            def _down(self, k):
                active.add(k)

            def _up(self, k):
                active.discard(k)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty = np.zeros((720, 1280), dtype=np.uint8)
        shore_r = np.zeros((720, 1280), dtype=np.uint8)
        shore_r[:, 780:] = 255
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: held_history.append(frozenset(active)),
            log=lambda *a, **kw: None,
        )
        poses_r = iter([
            pp.PierPose(x=-17.1, y=-131.8, yaw_deg=0.8, inliers=16, keyframe="p2_r06"),
            pp.PierPose(x=-48.0, y=-102.0, yaw_deg=0.5, inliers=24, keyframe="p2_r07"),
            pp.PierPose(x=-50.0, y=120.0, yaw_deg=0.5, inliers=24, keyframe="p2_r09"),
            pp.PierPose(x=185.0, y=215.0, yaw_deg=0.0, inliers=24, keyframe="p2_r12"),
        ])
        seg_r = iter([(empty, empty), (empty, empty), (empty, empty), (shore_r, empty)])

        class _Loc:
            ready = True

            def estimate_pose_tracked(self, *_a, **_kw):
                return (next(poses_r, None), None)

        t_now = [0.0]

        def _mono():
            t_now[0] += 0.14
            return t_now[0]

        with (
            patch.object(pier_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_r, (shore_r, empty))),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono),
        ):
            res_r = action._bypass_pier_with_pose(
                rt,
                _Adapter(),
                "right",
                pp.PierPose(x=120.0, y=-240.0, yaw_deg=1.0, inliers=26, keyframe="p2_r03"),
                _Loc(),
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_r, "ok")
        # Tick 1 (at x=-17.1, y=-131.8) must hold diagonal `forward+left`, never pure `forward`.
        self.assertEqual(held_history[1], frozenset({"forward", "left"}))

        # 3. On `ocean_side="left"` final return leg overshooting `WP3=(+210,-280)` to `(+265,-310)`
        #    beside the south promenade (`ocean_ratio=0.097, has_ahead_coast=True, side_front_px=404`),
        #    must NEVER reverse (`backward`) or pull inland (`right`) and must exit cleanly.
        held_history.clear()
        active.clear()
        poses_l = iter([
            pp.PierPose(x=-50.0, y=-115.0, yaw_deg=-178.0, inliers=26, keyframe="p2_l07"),
            pp.PierPose(x=265.0, y=-310.0, yaw_deg=-172.0, inliers=24, keyframe="p2_l11"),
        ])
        coast_low = SimpleNamespace(
            ocean_ratio=0.097,
            ahead_x=403.0,
            side_x=447.0,
            steer_err_x=-179.7,
            has_ahead_coast=True,
            front_ocean_ratio=0.0,
            inland_ocean_ratio=0.0,
        )

        class _LocL:
            ready = True

            def estimate_pose_tracked(self, *_a, **_kw):
                return (next(poses_l, None), None)

        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, empty)),
            patch.object(pier_mod, "analyze_pier_obstacle", return_value=sliver_st),
            patch.object(pier_mod, "analyze_coastline", return_value=coast_low),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono),
        ):
            res_l = action._bypass_pier_with_pose(
                rt,
                _Adapter(),
                "left",
                pp.PierPose(x=-50.0, y=105.0, yaw_deg=-178.0, inliers=28, keyframe="p2_l05"),
                _LocL(),
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_l, "ok")
        self.assertFalse(any("backward" in s for s in held_history))
        self.assertFalse(any("right" in s for s in held_history))

        # 4. Once well past the ramp (`ocean_side="left"`, `y <= -200`) on the return leg,
        #    an offshore dock in far-left water (`blocking_center=False`, large `side_front_px`)
        #    must NOT trap the player in pure `forward` inland; it must cut seaward (`forward+left`)
        #    and exit cleanly once back on the shoreline lane.
        held_history.clear()
        active.clear()
        offshore_dock_st = PierDetected(
            ahead_px=25000,
            near_feet_px=0,
            total_px=104000,
            pier_bottom_y=512.0,
            blocking_center=False,
            triggers_bypass=True,
            pier_left_x=0.0,
            pier_right_x=380.0,
            pier_top_y=76.0,
            side_front_px=89000,
        )
        coast_inland = SimpleNamespace(
            ocean_ratio=0.05,
            ahead_x=200.0,
            side_x=200.0,
            steer_err_x=-350.0,
            has_ahead_coast=True,
            front_ocean_ratio=0.0,
            inland_ocean_ratio=0.0,
        )
        coast_shore_l = SimpleNamespace(
            ocean_ratio=0.16,
            ahead_x=560.0,
            side_x=575.0,
            steer_err_x=-20.0,
            has_ahead_coast=True,
            front_ocean_ratio=0.0,
            inland_ocean_ratio=0.0,
        )
        poses_offshore = iter([
            pp.PierPose(x=130.0, y=-240.0, yaw_deg=-178.0, inliers=20, keyframe="p2_l11"),
            None,
            None,
        ])
        coasts_offshore = iter([coast_inland, coast_inland, coast_shore_l])

        class _LocOff:
            ready = True

            def estimate_pose_tracked(self, *_a, **_kw):
                return (next(poses_offshore, None), None)

        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, empty)),
            patch.object(pier_mod, "analyze_pier_obstacle", return_value=offshore_dock_st),
            patch.object(pier_mod, "analyze_coastline", side_effect=lambda *_a, **_kw: next(coasts_offshore, coast_shore_l)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono),
        ):
            res_off = action._bypass_pier_with_pose(
                rt,
                _Adapter(),
                "left",
                pp.PierPose(x=-50.0, y=-115.0, yaw_deg=-178.0, inliers=24, keyframe="p2_l07"),
                _LocOff(),
                desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_off, "ok")
        self.assertIn(frozenset({"forward", "left"}), held_history)

        # 5. If a static HUD popup (e.g. area-building card) freezes `live_vo` at the same
        #    pose while ground motion is high (`mot=8.0`), `_bypass_pier_with_pose` must reject
        #    the frozen VO lock instead of marching straight inland forever, and must drop
        #    `live_vo` immediately once the pier leaves view (`total_px == 0`) to cut seaward.
        held_history.clear()
        active.clear()
        frozen_vo = pp.PierPose(x=-50.0, y=40.0, yaw_deg=-178.0, inliers=55, keyframe="live_vo")
        saw_vo_anchor_after_clear: list[object] = []

        class _LocFrozenVo:
            ready = True

            def estimate_pose_tracked(self, *_a, **kw):
                saw_vo_anchor_after_clear.append(kw.get("vo_anchor"))
                return (frozen_vo, kw.get("vo_anchor"))

        coasts_clear = iter([coast_inland, coast_shore_l])
        with (
            patch.object(pier_mod, "segment_coastal_scene", return_value=(empty, empty)),
            patch.object(pier_mod, "analyze_coastline", side_effect=lambda *_a, **_kw: next(coasts_clear, coast_shore_l)),
            patch.object(pier_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono),
        ):
            res_clear = action._bypass_pier_with_pose(
                rt,
                _Adapter(),
                "left",
                pp.PierPose(x=-50.0, y=40.0, yaw_deg=-178.0, inliers=24, keyframe="p2_l06"),
                _LocFrozenVo(),
                desired_offset_px=45.0,
                init_vo_anchor=pp.PierVoAnchor(
                    pose=frozen_vo,
                    pts=np.zeros((24, 2), dtype=np.float32),
                    desc=np.zeros((24, 128), dtype=np.float32),
                ),
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_clear, "ok")
        self.assertEqual(saw_vo_anchor_after_clear[0], None)
        self.assertIn(frozenset({"forward", "left"}), held_history)

        # 6. Late 3-DOF reprobe after already clearing the ramp (e.g. `(+48, +228)` on right
        #    or `(+40, -145)` on left) must go straight to return WP3, NEVER prepend WP1 behind player!
        wps_past_r = pp.plan_pier_bypass_waypoints(
            "right", pp.PierPose(x=48.0, y=228.0, yaw_deg=28.0, inliers=27, keyframe="p2_r10")
        )
        self.assertEqual(wps_past_r, [(185.0, 225.0)])
        wps_past_l = pp.plan_pier_bypass_waypoints(
            "left", pp.PierPose(x=40.0, y=-145.0, yaw_deg=-175.0, inliers=24, keyframe="p2_l08")
        )
        self.assertEqual(wps_past_l, [(195.0, -225.0)])

    def test_pier_localizer_rejects_weak_atlas_teleport_and_keeps_live_vo(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp

        loc = pp.get_coastal_pier_localizer()
        if loc is None or not loc.ready:
            self.skipTest("pier atlas unavailable")
        p0 = pp.PierPose(x=210.0, y=-510.0, yaw_deg=15.0, inliers=16, keyframe="p2_r00")
        pts = np.zeros((32, 2), dtype=np.float32)
        desc = np.zeros((32, 128), dtype=np.float32)
        feats = pp._BevFeatures(pts=pts, desc=desc)
        anchor0 = pp.PierVoAnchor(pose=p0, pts=pts, desc=desc, hops=0)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Weak 13-inlier spurious atlas match teleporting >400 units away must be rejected in favor of live_vo.
        teleport_cand = pp.PierPose(x=31.0, y=-77.0, yaw_deg=42.0, inliers=13, keyframe="p2_r06")
        vo_good = pp.PierPose(x=185.0, y=-460.0, yaw_deg=12.0, inliers=22, keyframe="live_vo")
        with (
            patch.object(loc, "_extract_bev_features", return_value=feats),
            patch.object(loc, "_match_keyframe", return_value=teleport_cand),
            patch.object(loc, "_match_live_vo_anchor", return_value=vo_good),
        ):
            pose, _ = loc.estimate_pose_tracked(
                dummy_frame,
                hint_xy=(p0.x, p0.y),
                ocean_side="right",
                vo_anchor=anchor0,
            )
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertEqual(pose.keyframe, "live_vo")
        self.assertAlmostEqual(pose.y, -460.0)

    def test_walk_guarded_stop_on_patrol_ocean_ignores_top_horizon_and_stops_in_patrol_or_front_corridor(
        self,
    ) -> None:
        h, w = 720, 1280
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        empty = np.zeros((h, w), dtype=np.uint8)
        horizon_only = np.zeros((h, w), dtype=np.uint8)
        horizon_only[:108, :] = 255  # Top horizon only (`y=0..108`): 0% in patrol band `y=110..600`
        patrol_entered = horizon_only.copy()
        patrol_entered[110:210, :] = 255  # ~20% in patrol band `y=110..600`, front corridor `y=230..410` still clear
        front_corridor_only = np.zeros((h, w), dtype=np.uint8)
        front_corridor_only[230:330, 540:740] = 255  # >50% of ahead corridor, only ~3.2% of full patrol band

        def _run_walk(
            masks: list[cv_mod.Frame],
            *,
            duration: float = 0.36,
            stop_on_ocean: bool = False,
            stop_on_front_ocean: bool = False,
            stop_on_patrol_ocean: bool = False,
        ) -> tuple[str, int]:
            caps = [0]
            clock = [0.0]
            pressed: set[Binding] = set()
            fwd = Binding("key", ord("W"))

            def _sleep(s: float) -> bool:
                clock[0] += s
                return True

            rt = SimpleNamespace(
                stopped=False,
                capture=lambda: (caps.__setitem__(0, caps[0] + 1), blank)[1],
                sleep=_sleep,
            )
            ad = SimpleNamespace(bindings={"forward": fwd}, _down=pressed.add, _up=pressed.remove)
            seq = iter([(m, empty) for m in masks])
            with (
                patch.object(movement_mod.task_time, "monotonic", side_effect=lambda: clock[0]),
                patch.object(movement_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seq)),
                patch.object(movement_mod, "coastal_scene_motion", return_value=8.0),
            ):
                res = cf_mod.CoastalFishingAction._walk_guarded(
                    rt,  # type: ignore[arg-type]
                    ad,  # type: ignore[arg-type]
                    ("forward",),
                    duration,
                    ocean_side="right",
                    step_s=0.12,
                    tracker=cf_mod.CoastalAdaptiveTracker(),
                    stop_on_ocean=stop_on_ocean,
                    stop_on_front_ocean=stop_on_front_ocean,
                    stop_on_patrol_ocean=stop_on_patrol_ocean,
                )
            self.assertFalse(pressed)
            return res, caps[0]

        # 1. Horizon-only ocean must NOT abort a patrol-ocean return walk early.
        res_horizon, caps_horizon = _run_walk(
            [horizon_only, horizon_only, horizon_only],
            stop_on_patrol_ocean=True,
            stop_on_front_ocean=True,
        )
        self.assertEqual(res_horizon, "done")
        self.assertEqual(caps_horizon, 4)  # initial capture + 3 walk steps

        # 2. Legacy `stop_on_ocean=True` preserves immediate stop on top-half ocean for non-horizon callers.
        res_legacy, caps_legacy = _run_walk(
            [horizon_only, horizon_only, horizon_only],
            stop_on_ocean=True,
        )
        self.assertEqual(res_legacy, "ocean")
        self.assertEqual(caps_legacy, 2)  # initial capture + step 0 immediate stop

        # 3. Patrol-band ocean recovery stops as soon as ocean enters `y=110..600` (>= 8%).
        res_patrol, caps_patrol = _run_walk(
            [horizon_only, patrol_entered, patrol_entered],
            stop_on_patrol_ocean=True,
            stop_on_front_ocean=True,
        )
        self.assertEqual(res_patrol, "ocean")
        self.assertEqual(caps_patrol, 3)  # initial + step 0 (horizon) + step 1 (patrol band)

        # 4. Near front corridor ocean (`y=230..410, x=540..740`) stops safely even when total patrol band < 8%.
        res_front, caps_front = _run_walk(
            [horizon_only, front_corridor_only, front_corridor_only],
            stop_on_patrol_ocean=True,
            stop_on_front_ocean=True,
        )
        self.assertEqual(res_front, "ocean")
        self.assertEqual(caps_front, 3)

        # 5. Normal non-horizon `stop_on_front_ocean=True` preserves exact behavior.
        res_front_only, caps_front_only = _run_walk(
            [horizon_only, front_corridor_only],
            duration=0.24,
            stop_on_front_ocean=True,
        )
        self.assertEqual(res_front_only, "ocean")
        self.assertEqual(caps_front_only, 3)

    def test_horizon_return_livelock_escalates_cleanly_to_reacquire_when_mid_band_stays_empty(
        self,
    ) -> None:
        """Issue #1646 regression: repeated horizon-only frames must NOT livelock in ~1s horizon return."""
        action = cf_mod.CoastalFishingAction()
        h, w = 720, 1280
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        empty = np.zeros((h, w), dtype=np.uint8)
        right_oc = np.zeros((h, w), dtype=np.uint8)
        right_oc[:, 760:] = 255
        # Horizon ocean in `y=0..108` (`_ahead_horizon_ocean_ratio` ~= 50% >= 8%),
        # while patrol band `y=110..600` has 0% ocean (< 3%).
        horizon_only = np.zeros((h, w), dtype=np.uint8)
        horizon_only[:108, :] = 255

        t_now = [0.0]

        def _fake_mono() -> float:
            t_now[0] += 0.25
            return t_now[0]

        logs: list[str] = []
        reacquire_calls: list[str] = []
        walk_calls: list[tuple[tuple[str, ...], dict[str, object], str]] = []
        real_walk_guarded = cf_mod.CoastalFishingAction._walk_guarded

        class _Adapter:
            bindings = SimpleNamespace(get=lambda k, default=None: Binding("key", ord("W")) if k == "forward" else Binding("key", ord("S")))

            def check(self) -> None:
                pass

            def foreground(self) -> bool:
                return True

            def release(self) -> None:
                pass

            def _down(self, _b) -> None:
                pass

            def _up(self, _b) -> None:
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture_horizontal_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda m, **kw: logs.append(str(m)),
            _foreground_input=lambda: _Adapter(),
        )

        def _spy_walk(rt_arg, ad_arg, keys, dur, **kw):
            res = real_walk_guarded(rt_arg, ad_arg, keys, dur, **kw)
            walk_calls.append((tuple(keys), dict(kw), res))
            return res

        def _fake_reacquire(_rt, _ad, side, **_kw):
            reacquire_calls.append(side)
            rt.stopped = True
            return (side, True)

        fake_argv = SimpleNamespace(
            node_name="Obsyc_CoastalPatrolTest",
            custom_action_param='{"patrol_only": true, "patrol_profile": "contour_2d"}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None),
            ),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(horizon_only, empty)),
            patch.object(movement_mod, "segment_coastal_scene", return_value=(horizon_only, empty)),
            patch.object(movement_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action, "_walk_guarded", side_effect=_spy_walk),
            patch.object(action, "_reacquire_lost_coast", side_effect=_fake_reacquire),
        ):
            ok = action.run(object(), fake_argv)

        self.assertFalse(ok)  # stopped inside `_fake_reacquire`
        # Must escalate cleanly to 360-deg / map coast reacquisition instead of looping forever.
        self.assertEqual(reacquire_calls, ["right"])
        # Horizon return (tick 1) + seaward probe (tick 5) each ran once with patrol-band guards and returned "done".
        self.assertEqual(len(walk_calls), 2)
        self.assertTrue(walk_calls[0][1].get("stop_on_patrol_ocean"))
        self.assertTrue(walk_calls[0][1].get("stop_on_front_ocean"))
        self.assertFalse(walk_calls[0][1].get("stop_on_ocean", False))
        self.assertEqual(walk_calls[0][2], "done")
        self.assertEqual(walk_calls[1][2], "done")
        self.assertFalse(any("检测到前方远处海面，已直行贴回海岸线继续巡逻。" in m for m in logs))

    def test_horizon_return_guards_false_ocean_return_and_resumes_patrol_on_real_recovery(
        self,
    ) -> None:
        h, w = 720, 1280
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        empty = np.zeros((h, w), dtype=np.uint8)
        right_oc = np.zeros((h, w), dtype=np.uint8)
        right_oc[:, 760:] = 255
        horizon_only = np.zeros((h, w), dtype=np.uint8)
        horizon_only[:108, :] = 255
        # Brief 3.5% mid-band flicker (just above 3% lost-coast threshold, below 8% healthy threshold).
        flicker_oc = horizon_only.copy()
        flicker_oc[110:360, 1188:] = 255  # 250 * 92 / (490 * 1280) ~= 3.67%

        def _make_runtime_and_adapter(logs: list[str]):
            class _Adapter:
                bindings = SimpleNamespace(get=lambda k, default=None: Binding("key", ord("W")) if k == "forward" else Binding("key", ord("S")))

                def check(self) -> None:
                    pass

                def foreground(self) -> bool:
                    return True

                def release(self) -> None:
                    pass

                def _down(self, _b) -> None:
                    pass

                def _up(self, _b) -> None:
                    pass

            rt = SimpleNamespace(
                stopped=False,
                controller=object(),
                display_profile=cf_mod.DisplayProfile.WINDOWED,
                capture_vertical_scale=1.0,
                capture_horizontal_scale=1.0,
                capture=lambda: frame,
                sleep=lambda _s: None,
                log=lambda m, **kw: logs.append(str(m)),
                _foreground_input=lambda: _Adapter(),
            )
            return rt

        fake_argv = SimpleNamespace(
            node_name="Obsyc_CoastalPatrolTest",
            custom_action_param='{"patrol_only": true, "patrol_profile": "contour_2d"}',
        )

        # Case A: Even if `_walk_guarded` returns `"ocean"` (e.g. narrow front corridor hit)
        # while the next patrol frame STILL has < 3% mid-band ocean, `lost_coast_ticks` must NOT
        # reset to 0 and must escalate cleanly to `_reacquire_lost_coast` without looping.
        action_a = cf_mod.CoastalFishingAction()
        logs_a: list[str] = []
        rt_a = _make_runtime_and_adapter(logs_a)
        reacquire_a: list[str] = []
        walk_count_a = [0]
        t_a = [0.0]

        def _mono_a() -> float:
            t_a[0] += 0.3
            return t_a[0]

        def _fake_walk_a(*_a, **_kw) -> str:
            walk_count_a[0] += 1
            return "ocean"

        def _fake_reacquire_a(_rt, _ad, side, **_kw):
            reacquire_a.append(side)
            rt_a.stopped = True
            return (side, True)

        with (
            patch.object(cf_mod, "Runtime", return_value=rt_a),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None),
            ),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(horizon_only, empty)),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_a),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action_a, "_walk_guarded", side_effect=_fake_walk_a),
            patch.object(action_a, "_reacquire_lost_coast", side_effect=_fake_reacquire_a),
        ):
            self.assertFalse(action_a.run(object(), fake_argv))

        self.assertEqual(reacquire_a, ["right"])
        # At most tick 1 (horizon return) + tick 5 (seaward probe) = 2 calls, NEVER an infinite loop.
        self.assertEqual(walk_count_a[0], 2)
        self.assertEqual(sum(1 for m in logs_a if "检测到前方远处海面，已直行贴回海岸线继续巡逻。" in m), 1)

        # Case B: Genuine recovery — tick 1 sees horizon-only ocean, horizon-return walk brings ocean
        # into the patrol band (`right_oc`), and tick 2+ resumes normal patrol without `_reacquire_lost_coast`.
        action_b = cf_mod.CoastalFishingAction()
        logs_b: list[str] = []
        rt_b = _make_runtime_and_adapter(logs_b)
        seg_calls_b = [0]
        t_b = [0.0]

        def _mono_b() -> float:
            t_b[0] += 0.3
            return t_b[0]

        def _seg_b(_f, **_kw):
            seg_calls_b[0] += 1
            if seg_calls_b[0] == 1:
                return (horizon_only, empty)
            if seg_calls_b[0] >= 4:
                rt_b.stopped = True
            return (right_oc, empty)

        with (
            patch.object(cf_mod, "Runtime", return_value=rt_b),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None),
            ),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", side_effect=_seg_b),
            patch.object(movement_mod, "segment_coastal_scene", side_effect=[(horizon_only, empty), (right_oc, empty)]),
            patch.object(movement_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_b),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(
                action_b,
                "_reacquire_lost_coast",
                side_effect=AssertionError("must not invoke _reacquire_lost_coast after genuine patrol-band recovery"),
            ),
        ):
            self.assertTrue(action_b.run(object(), fake_argv))

        self.assertEqual(sum(1 for m in logs_b if "检测到前方远处海面，已直行贴回海岸线继续巡逻。" in m), 1)
        self.assertGreaterEqual(seg_calls_b[0], 4)

        # Case C: Flicker guard — a 1-frame 3.6% flicker after horizon return resets `lost_coast_ticks`,
        # yet cooldown blocks immediate re-triggering of horizon return and escalates to `_reacquire_lost_coast`.
        action_c = cf_mod.CoastalFishingAction()
        logs_c: list[str] = []
        rt_c = _make_runtime_and_adapter(logs_c)
        reacquire_c: list[str] = []
        walk_count_c = [0]
        seg_calls_c = [0]
        t_c = [0.0]

        def _mono_c() -> float:
            t_c[0] += 0.3
            return t_c[0]

        def _seg_c(_f, **_kw):
            seg_calls_c[0] += 1
            if seg_calls_c[0] == 2:
                return (flicker_oc, empty)
            return (horizon_only, empty)

        def _fake_walk_c(*_a, **_kw) -> str:
            walk_count_c[0] += 1
            return "ocean"

        def _fake_reacquire_c(_rt, _ad, side, **_kw):
            reacquire_c.append(side)
            rt_c.stopped = True
            return (side, True)

        with (
            patch.object(cf_mod, "Runtime", return_value=rt_c),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None),
            ),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", side_effect=_seg_c),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_c),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action_c, "_walk_guarded", side_effect=_fake_walk_c),
            patch.object(action_c, "_reacquire_lost_coast", side_effect=_fake_reacquire_c),
        ):
            self.assertFalse(action_c.run(object(), fake_argv))

        self.assertEqual(reacquire_c, ["right"])
        self.assertEqual(sum(1 for m in logs_c if "检测到前方远处海面，已直行贴回海岸线继续巡逻。" in m), 1)
        self.assertEqual(walk_count_c[0], 2)

        # Case D: Streak cap — even when > 8.0s elapses between repeated marginal 3.6% flickers
        # (past cooldown, below 8% healthy coast), horizon return stops at `_HORIZON_RETURN_MAX_STREAK` (2)
        # and escalates cleanly to `_reacquire_lost_coast`.
        action_d = cf_mod.CoastalFishingAction()
        logs_d: list[str] = []
        rt_d = _make_runtime_and_adapter(logs_d)
        reacquire_d: list[str] = []
        walk_count_d = [0]
        seg_calls_d = [0]
        t_d = [0.0]

        def _mono_d() -> float:
            t_d[0] += 0.1
            return t_d[0]

        def _seg_d(_f, **_kw):
            seg_calls_d[0] += 1
            if seg_calls_d[0] in (2, 4):
                t_d[0] += 10.0  # advance past `_HORIZON_RETURN_COOLDOWN_S` (8.0s)
                return (flicker_oc, empty)
            return (horizon_only, empty)

        def _fake_walk_d(*_a, **_kw) -> str:
            walk_count_d[0] += 1
            return "ocean"

        def _fake_reacquire_d(_rt, _ad, side, **_kw):
            reacquire_d.append(side)
            rt_d.stopped = True
            return (side, True)

        with (
            patch.object(cf_mod, "Runtime", return_value=rt_d),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda *a, **kw: None),
            ),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "segment_open_ocean", return_value=right_oc),
            patch.object(cf_mod, "segment_coastal_scene", side_effect=_seg_d),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_mono_d),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action_d, "_walk_guarded", side_effect=_fake_walk_d),
            patch.object(action_d, "_reacquire_lost_coast", side_effect=_fake_reacquire_d),
        ):
            self.assertFalse(action_d.run(object(), fake_argv))

        self.assertEqual(reacquire_d, ["right"])
        self.assertEqual(
            sum(1 for m in logs_d if "检测到前方远处海面，已直行贴回海岸线继续巡逻。" in m),
            cf_mod._HORIZON_RETURN_MAX_STREAK,
        )
        self.assertEqual(walk_count_d[0], cf_mod._HORIZON_RETURN_MAX_STREAK + 1)


if __name__ == "__main__":
    unittest.main()
