"""Offline beachcombing detector, oblique 4-class segmenter, sand-edge patrol and target lock tests."""
from __future__ import annotations

import math
import os
import unittest
from dataclasses import dataclass
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent import beachcombing_ai as ai
from obsyc.agent import ort_ctypes
from obsyc.agent.beachcombing.navigation import path_hits_deep_ocean, plan_sand_edge_route
from obsyc.agent.beachcombing.reef import ReefOrbiter, compute_reef_avoidance, reef_apf_avoidance_deg
from obsyc.agent.beachcombing.tracking import (
    CLAWED_FRONT,
    CLAWED_LOBSTER,
    CLAWED_RAISED,
    LANGOUSTINE,
    LANGOUSTINE_FRONT,
    PreemptDebouncer,
    TargetKalman2D,
    compute_chase_steering,
    in_catch_zone,
    is_clamp_sweet_spot,
    is_near_level_target,
    match_target,
    project_oblique_shift,
    quantize_wasd_8way,
    select_priority_target,
    should_preempt_target,
)
from obsyc.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
    BeachDetection,
)
from obsyc.agent.game_view import REFERENCE_SIZE
from obsyc.agent.img_types import Frame


def _predictions(*rows: tuple[float, float, float, float, int, float]) -> np.ndarray:
    output = np.zeros((1, 19, len(rows)), dtype=np.float32)
    for i, (cx, cy, w, h, class_id, confidence) in enumerate(rows):
        output[0, :4, i] = cx, cy, w, h
        output[0, 4 + class_id, i] = confidence
    return output


class TestBeachDetector(unittest.TestCase):
    def test_letterbox_rgb_xyxy_and_per_class_nms_for_both_layouts(self) -> None:
        # Default beachcombing_det.onnx is 16:9 native 544x960 (scale=0.75, pad_x=0, pad_y=2 for 1280x720).
        output = _predictions(
            (300.375, 227.1875, 60, 30, 3, 0.90),
            (303, 228, 60, 30, 3, 0.85),
            (300.375, 227.1875, 60, 30, 9, 0.80),
            (600, 392, 75, 30, 5, 0.249),
            (960, 542, 30, 30, 14, 0.25),
        )
        output[0, 4, 0] = 0.7
        frame = np.full((720, 1280, 3), (0, 51, 255), dtype=np.uint8)
        net = Mock()
        with patch.object(ai, "create_ort_session", return_value=net):
            detector = ai.BeachDetectorAI()
        for layout in (output, output.transpose(0, 2, 1)):
            with self.subTest(shape=layout.shape):
                net.forward.return_value = layout
                hits = detector.detect(frame)
                self.assertEqual([d.class_id for d in hits], [3, 9, 14])
                self.assertAlmostEqual(hits[0].confidence, 0.9)
                self.assertEqual(hits[0].box, (360.5, 280.25, 440.5, 320.25))
                self.assertEqual(hits[0].center, (400.5, 300.25))
                self.assertEqual(hits[2].box, (1260, 700, 1280, 720))
                self.assertEqual(detector.detect(frame, confidence=0.95), [])
        blob = net.setInput.call_args.args[0]
        self.assertEqual(blob.shape, (1, 3, 544, 960))
        np.testing.assert_allclose(blob[0, :, 1, 0], 114 / 255)
        np.testing.assert_allclose(blob[0, :, 2, 0], [1, 0.2, 0])

    def test_detect_crop_maps_roi_coordinates_back_to_full_frame(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        net = Mock()
        # The same 960x544 network letterboxes a 512x512 crop with 208 px of padding on each side.
        net.forward.return_value = _predictions((480.0, 272.0, 34.0, 34.0, 1, 0.88))
        with patch.object(ai, "create_ort_session", return_value=net):
            crop_det = ai.BeachDetectorAI()
        hits = crop_det.detect_crop(frame, (700.0, 360.0), crop_size=512)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].class_id, 1)
        self.assertEqual(hits[0].center, (700.0, 360.0))

    def test_nms_uses_iou_045(self) -> None:
        output = _predictions(
            (100, 300, 100, 50, 1, 0.95),
            (137, 300, 100, 50, 1, 0.8),
            (138, 300, 100, 50, 1, 0.7),
        )
        hits = ai._decode(output, width=960, height=960, scale=1, pad_x=0, pad_y=0, confidence=0.25)
        self.assertEqual([d.center for d in hits], [(100, 300), (138, 300)])

    def test_padding_degenerate_and_nonfinite_boxes_are_dropped(self) -> None:
        output = _predictions(
            (210, 0, 30, 30, 6, 0.85),
            (100, 480, 30, 30, 2, 0.9),
            (800, 480, 30, 30, 3, 0.9),
            (500, 480, 30, -1, 4, 0.9),
            (500, 480, 0, 30, 5, 0.9),
            (np.nan, 480, 30, 30, 8, 0.9),
        )
        hits = ai._decode(output, width=720, height=1280, scale=0.75, pad_x=210, pad_y=0, confidence=0.25)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].box, (0, 0, 20, 20))

    def test_empty_and_wrong_model_output(self) -> None:
        kwargs = dict(width=960, height=960, scale=1, pad_x=0, pad_y=0, confidence=0.25)
        self.assertEqual(ai._decode(_predictions(), **kwargs), [])
        for shape in ((1, 6, 8400), (2, 19, 12), (19,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                ai._decode(np.zeros(shape, dtype=np.float32), **kwargs)

    def test_bundled_onnx_models_infer_with_default_backend_and_opencv_fallback(self) -> None:
        self.assertTrue(ai.BEACH_MODEL_PATH.is_file())
        self.assertTrue(ai.BEACH_SEG_MODEL_PATH.is_file())
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch.dict(os.environ, {"OBSYC_ORT_DML": "0"}):
            detector = ai.BeachDetectorAI()
            segmenter = ai.BeachSegmenterAI()
        with patch.object(ai, "create_ort_session", return_value=None):
            det_fb = ai.BeachDetectorAI()
            seg_fb = ai.BeachSegmenterAI()
        for m in (detector, det_fb, segmenter, seg_fb):
            self.addCleanup(m.close)
        self.assertEqual(det_fb.backend, "opencv_dnn")
        self.assertEqual(seg_fb.backend, "opencv_dnn")
        if ort_ctypes.get_ort_runtime() is not None:
            self.assertEqual(detector.backend, "onnxruntime")
            self.assertEqual(segmenter.backend, "onnxruntime")
        for model in (detector, det_fb):
            self.assertTrue(model.ready)
            self.assertEqual(model.detect(frame), [])
            self.assertEqual(model.detect(frame[:0]), [])
            model.close()
            self.assertFalse(model.ready)
            self.assertEqual(model.detect(frame), [])
        for seg in (segmenter, seg_fb):
            self.assertTrue(seg.ready)
            res = seg.segment(frame)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.mask.shape, (192, 320))
            self.assertIsNone(seg.segment(frame[:0]))
            seg.close()
            self.assertFalse(seg.ready)
            self.assertIsNone(seg.segment(frame))

    def test_beach_models_follow_global_backend_and_reuse_its_session_cache(self) -> None:
        from obsyc.agent import task_control

        session = Mock(directml_enabled=False)
        with (
            patch.object(ai, "_DETECTORS", {}),
            patch.object(ai, "_SEGMENTERS", {}),
            patch.object(task_control, "active_session", return_value=session),
            patch.dict(os.environ, {"OBSYC_ORT_DML": ""}),
            patch.object(ai, "create_ort_session", return_value=Mock()) as load,
        ):
            for getter in (ai.get_beach_detector, ai.get_beach_segmenter):
                session.directml_enabled = False
                cpu = getter()
                self.assertIsNotNone(cpu)
                self.assertIs(getter(), cpu)
                session.directml_enabled = True
                gpu = getter()
                self.assertIsNotNone(gpu)
                self.assertIsNot(cpu, gpu)
                with patch.dict(os.environ, {"OBSYC_ORT_DML": "0"}):
                    self.assertIs(getter(), cpu)
                self.assertIs(getter(), gpu)
            self.assertEqual(load.call_count, 4)
            for call in load.call_args_list:
                self.assertNotIn("use_dml", call.kwargs)

    def test_beach_models_attribute_model_id_for_ort_and_cv2_fallback(self) -> None:
        from obsyc.agent.model_metrics import model_metrics_scope

        with patch.object(ai, "create_ort_session", return_value=Mock()) as load:
            ai.BeachDetectorAI()
            ai.BeachSegmenterAI()
        self.assertEqual(load.call_count, 2)
        self.assertEqual(load.call_args_list[0].kwargs.get("model_id"), "beachcombing/beachcombing_det")
        self.assertEqual(load.call_args_list[1].kwargs.get("model_id"), "beachcombing/beach_seg")

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch.object(ai, "create_ort_session", return_value=None):
            det_fb = ai.BeachDetectorAI()
            seg_fb = ai.BeachSegmenterAI()
        self.addCleanup(det_fb.close)
        self.addCleanup(seg_fb.close)
        with (
            patch.dict(os.environ, {"OBSYC_MODEL_METRICS": "1"}),
            model_metrics_scope(flush=lambda _: None) as scope,
        ):
            det_fb.detect(frame)
            seg_fb.segment(frame)
        assert scope is not None
        snap = scope.snapshot()
        self.assertIn(("beachcombing/beachcombing_det", "cv2"), snap)
        self.assertIn(("beachcombing/beach_seg", "cv2"), snap)
        self.assertNotIn(("unattributed", "cv2"), snap)

    def test_missing_bundled_models_are_unavailable(self) -> None:
        with (
            patch.object(ai, "_DETECTORS", {}),
            patch.object(ai, "_SEGMENTERS", {}),
            patch.object(ai, "BEACH_MODEL_PATH", ai.BEACH_MODEL_PATH.with_name("__missing__.onnx")),
            patch.object(ai, "BEACH_SEG_MODEL_PATH", ai.BEACH_SEG_MODEL_PATH.with_name("__missing__.onnx")),
        ):
            self.assertIsNone(ai.get_beach_detector())
            self.assertIsNone(ai.get_beach_segmenter())


def _target(class_id: int, x: float = 640, y: float = 420, size: float = 40, score: float = 0.8) -> BeachDetection:
    r = size / 2
    return BeachDetection(class_id, score, (x - r, y - r, x + r, y + r))


_FLOW_SIZE = (160, 90)


@dataclass(frozen=True)
class FlowEstimate:
    """Fast 160×90 optical-flow readout in 1280×720 pixel/frame units (legacy diagnostic helper)."""

    bg_dx: float
    bg_dy: float
    flow_map: Frame


def to_flow_gray(frame: Frame) -> Frame:
    """Downscale a BGR frame to 160×90 grayscale."""
    small = cv2.resize(frame, _FLOW_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def estimate_optical_flow(prev_gray: Frame, curr_gray: Frame) -> FlowEstimate:
    """Estimate background camera/ground motion in 1280×720 px/frame from two 160×90 gray frames."""
    flow_buf = np.empty((prev_gray.shape[0], prev_gray.shape[1], 2), dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, flow_buf, 0.5, 2, 9, 2, 5, 1.1, 0,
    )
    h, w = flow.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    mask[round(h * 0.30) : round(h * 0.84), round(w * 0.08) : round(w * 0.92)] = True
    mask[round(h * 0.38) : round(h * 0.82), round(w * 0.38) : round(w * 0.62)] = False
    fx = flow[:, :, 0][mask]
    fy = flow[:, :, 1][mask]
    sx = REFERENCE_SIZE[0] / float(w)
    sy = REFERENCE_SIZE[1] / float(h)
    bg_dx = float(np.median(fx)) * sx if fx.size else 0.0
    bg_dy = float(np.median(fy)) * sy if fy.size else 0.0
    return FlowEstimate(bg_dx=bg_dx, bg_dy=bg_dy, flow_map=flow)


class TestSandEdgeRoute(unittest.TestCase):
    def _base_mask(self, fill: int = SEG_SHALLOW_SHOAL) -> np.ndarray:
        m = np.full((192, 320), fill, dtype=np.uint8)
        m[:36, :] = SEG_OTHER  # sky above horizon
        return m

    def test_follows_seaward_sand_edge_in_ccw_and_cw(self) -> None:
        # CCW: sand on left (x < 140), shallow shoal on right (x >= 140)
        ccw = self._base_mask()
        ccw[36:, :140] = SEG_BEACH_SAND
        route = plan_sand_edge_route(ccw)
        assert route is not None
        self.assertEqual((route.patrol_dir, route.ocean_side, route.mode), ("ccw", "right", "sand_edge"))
        self.assertTrue(route.forward_clear and route.bearing_deg < 0)
        self.assertEqual((route.strafe, route.camera_deg, route.sprint_clear), ("left", 0, False))

        # CW mirror: sand on right (x >= 180), shallow shoal on left
        cw = ccw[:, ::-1].copy()
        route_cw = plan_sand_edge_route(cw)
        assert route_cw is not None
        self.assertEqual((route_cw.patrol_dir, route_cw.ocean_side, route_cw.mode), ("cw", "left", "sand_edge"))
        self.assertTrue(route_cw.forward_clear and route_cw.bearing_deg > 0)
        self.assertEqual((route_cw.strafe, route_cw.camera_deg, route_cw.sprint_clear), ("right", 0, False))

    def test_wide_dry_sand_does_not_require_water_in_every_frame(self) -> None:
        m = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
        m[:54] = SEG_OTHER
        m[75:142, 140:180] = SEG_OTHER
        self.assertIsNone(plan_sand_edge_route(m))
        route = plan_sand_edge_route(m, patrol_dir="ccw")
        assert route is not None
        self.assertEqual((route.mode, route.camera_deg, route.strafe), ("dry_sand", 0.0, None))
        self.assertTrue(route.forward_clear)
        self.assertFalse(route.sprint_clear)

    def test_ignores_isolated_shadow_blobs_and_hugs_real_border_sand(self) -> None:
        m = self._base_mask()
        m[36:, :110] = SEG_BEACH_SAND
        # Isolated fake sand blob near bottom center (e.g. shadow) should be ignored.
        m[145:175, 165:220] = SEG_BEACH_SAND
        route = plan_sand_edge_route(m, patrol_dir="ccw")
        assert route is not None
        self.assertEqual(route.mode, "sand_edge")
        # Sand is to the left of player (x=110 vs px=160), so route pulls gently left (< 0), never backward.
        self.assertTrue(-50.0 < route.bearing_deg < 0.0)

    def test_deep_edge_fallback_when_sand_is_offscreen(self) -> None:
        m = self._base_mask()
        m[36:, 215:] = SEG_DEEP_OCEAN
        route = plan_sand_edge_route(m)
        assert route is not None
        self.assertEqual((route.patrol_dir, route.ocean_side, route.mode), ("ccw", "right", "deep_edge"))
        self.assertTrue(route.forward_clear and abs(route.bearing_deg) <= 25.0)

    def test_wide_shoal_drifts_toward_sand_and_detours_around_reef_box(self) -> None:
        m = self._base_mask()
        route = plan_sand_edge_route(m, patrol_dir="ccw")
        assert route is not None
        self.assertEqual(route.mode, "shoal_drift")
        self.assertTrue(route.forward_clear and route.bearing_deg < 0.0)

        # Reef rock blocking straight ahead triggers non-clear detour toward sand/clearer side.
        blocked = plan_sand_edge_route(m, patrol_dir="ccw", reef_boxes=[(520.0, 260.0, 760.0, 520.0)])
        assert blocked is not None
        self.assertFalse(blocked.forward_clear)
        self.assertLessEqual(blocked.bearing_deg, -20.0)

    def test_all_blocked_returns_none(self) -> None:
        m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        self.assertIsNone(plan_sand_edge_route(m, patrol_dir="ccw"))

    def test_rejects_landward_grass_edge_and_picks_only_seaward_sand_edge(self) -> None:
        # Left = inland grass (SEG_OTHER), middle = beach sand, far right = real water (shoal + deep).
        m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        m[36:, 110:215] = SEG_BEACH_SAND
        m[36:, 215:270] = SEG_SHALLOW_SHOAL
        m[36:, 270:] = SEG_DEEP_OCEAN
        # In CW mode (ocean should be on left), the left border of sand is inland grass (SEG_OTHER) -> rejected!
        # Only deep_edge / seaward side is valid, never the landward grass edge on the left.
        m_grass_only = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        m_grass_only[36:, 160:] = SEG_BEACH_SAND
        self.assertIsNone(plan_sand_edge_route(m_grass_only, patrol_dir="cw"))
        # In CCW mode (sand left, sea right), it picks the RIGHT (seaward) edge of sand (bearing > 0 toward water).
        route = plan_sand_edge_route(m, patrol_dir="ccw")
        assert route is not None
        self.assertEqual(route.mode, "sand_edge")
        self.assertGreater(route.bearing_deg, 10.0)

    def test_path_hits_deep_ocean_ignores_distant_horizon_behind_crab(self) -> None:
        m = self._base_mask()
        # Distant deep ocean only at top horizon (y < 60), crab sits in shallow shoal at (720, 260) -> seg (180, 69).
        m[:60, :] = SEG_DEEP_OCEAN
        self.assertFalse(path_hits_deep_ocean(m, (720.0, 260.0)))
        # Real deep ocean blocking between player feet (160, 142) and target -> True.
        m[75:125, 145:195] = SEG_DEEP_OCEAN
        self.assertTrue(path_hits_deep_ocean(m, (720.0, 260.0)))
        # Non-mutually-exclusive joint fusion (Round 26):
        # 1) A detected blue reef rock (class 14) painted as SEG_DEEP_OCEAN must NOT abort pursuit!
        self.assertFalse(
            path_hits_deep_ocean(m, (720.0, 260.0), reef_boxes=[(580.0, 280.0, 780.0, 470.0)])
        )
        # 2) Evening shallow-bay reflection at target only (beach_seg=0.60, coastal_seg=0.00) -> NOT deep ocean!
        m_bay = self._base_mask()
        m_bay[60:80, 145:190] = SEG_DEEP_OCEAN
        empty_om = np.zeros((720, 1280), dtype=np.uint8)
        self.assertFalse(path_hits_deep_ocean(m_bay, (720.0, 260.0), ocean_mask=empty_om))
        # 3) Joint consensus (BOTH beach_seg AND coastal_seg confirm deep ocean) -> True!
        full_om = np.zeros((720, 1280), dtype=np.uint8)
        full_om[220:320, 580:780] = 255
        self.assertTrue(path_hits_deep_ocean(m_bay, (720.0, 260.0), ocean_mask=full_om))

    def test_optical_flow_measures_horizontal_pan_shift(self) -> None:
        base = np.full((720, 1280, 3), 90, dtype=np.uint8)
        for cx in range(120, 1200, 140):
            for cy in range(220, 620, 120):
                cv2.circle(base, (cx, cy), 34, (200, 160, 80), -1)
        # Shift scene LEFT by 32px in 1280p (simulating a right camera pan).
        shifted = np.roll(base, -32, axis=1)
        g0 = to_flow_gray(base)
        g1 = to_flow_gray(shifted)
        est = estimate_optical_flow(g0, g1)
        self.assertLess(est.bg_dx, -20.0)
        self.assertAlmostEqual(est.bg_dy, 0.0, delta=6.0)


class TestBeachTracking(unittest.TestCase):
    def test_oblique_projection_translates_horizontally_and_vertically(self) -> None:
        dx, dy = project_oblique_shift(15.0, 120, vertical_scale=1.0)
        self.assertTrue(-260.0 < dx < -220.0)
        self.assertAlmostEqual(dy, -27.6, places=1)
        dx_left, dy0 = project_oblique_shift(-10.0, 0)
        self.assertGreater(dx_left, 140.0)
        self.assertEqual(dy0, 0.0)

    def test_lower_camera_only_near_a_level_target(self) -> None:
        self.assertFalse(is_near_level_target(_target(3, y=230)))
        self.assertFalse(is_near_level_target(_target(3, y=420)))
        self.assertTrue(is_near_level_target(_target(3, y=485)))
        self.assertFalse(is_near_level_target(_target(3, x=100, y=500)))
        self.assertFalse(is_near_level_target(_target(14, y=510)))
        self.assertTrue(is_near_level_target(_target(9, y=420, size=110)))
        self.assertTrue(is_near_level_target(_target(3, y=422), vertical_scale=0.9))

    def test_nearest_target_and_ignore_list(self) -> None:
        ignored = [_target(c) for c in (11, 12, 13, 14)]
        self.assertIsNone(select_priority_target(ignored))
        self.assertIsNone(select_priority_target([]))
        for hit in ignored:
            self.assertIsNone(match_target(hit, [hit]))
            self.assertFalse(in_catch_zone(hit))
        for c in range(5):
            near = _target(c, 660, 415, score=0.3)
            far = _target(1, 640, 360, score=0.99)
            self.assertIs(select_priority_target([*ignored, far, near]), near)

    def test_spiny_lobster_is_trackable_and_yields_to_pose_aware_lobsters(self) -> None:
        spiny = _target(10, 640, 420)
        self.assertIs(match_target(spiny, [spiny]), spiny)
        self.assertTrue(in_catch_zone(spiny))
        self.assertIs(select_priority_target([_target(1), spiny]), spiny)
        for kind in (5, 6, 7, 8, 9):
            other = _target(kind)
            self.assertIsNone(match_target(spiny, [other]))
            self.assertIs(select_priority_target([other, spiny]), other)

    def test_pose_transitions_keep_species_separate(self) -> None:
        self.assertEqual(LANGOUSTINE, {5, 6})
        self.assertEqual(CLAWED_LOBSTER, {7, 8, 9})
        self.assertEqual((LANGOUSTINE_FRONT, CLAWED_FRONT, CLAWED_RAISED), (6, 8, 9))
        for group in (LANGOUSTINE, CLAWED_LOBSTER):
            for old in group:
                for new in group:
                    pose = _target(new, 650)
                    others = [_target(c) for c in range(15) if c not in group]
                    self.assertIs(match_target(_target(old), [*others, pose]), pose)
        self.assertIsNone(match_target(_target(1), [_target(2)]))

    def test_overlap_gate_then_nearest_center_with_bounded_motion(self) -> None:
        previous = _target(7, size=100)
        exact_gate = _target(8, 700, size=100)
        below_gate = _target(8, 701, size=100)
        tiny = _target(9, 645, size=20)
        self.assertIs(match_target(previous, [tiny, exact_gate]), exact_gate)
        self.assertIs(match_target(previous, [below_gate, tiny]), tiny)
        shifted = _target(1, 690)
        self.assertIs(match_target(_target(1), [_target(1, 701), shifted]), shifted)
        self.assertIsNone(match_target(previous, [_target(8, 880)]))
        self.assertIsNone(match_target(previous, []))

    def test_idle_shift_does_not_expand_tracking_radius(self) -> None:
        previous = _target(0)
        just_outside = _target(0, 705)
        for shift in ((0.0, 0.0), (math.inf, 0.0), (0.0, math.nan)):
            self.assertIsNone(match_target(previous, [just_outside], expected_shift=shift))

    def test_kalman_lead_intercept_tracks_moving_crab(self) -> None:
        kf = TargetKalman2D(600.0, 340.0)
        for step in range(1, 7):
            kf.predict(0.05)
            kf.update(600.0 + step * 12.0, 340.0 - step * 3.0)  # +240 px/s right, -60 px/s up
        vx, vy = kf.vel
        self.assertGreater(vx, 150.0)
        self.assertLess(vy, -25.0)
        lx, ly = kf.lead_point(0.25)
        self.assertGreater(lx, kf.pos[0] + 30.0)
        self.assertLess(ly, kf.pos[1] - 5.0)
        # Camera-moved update must re-anchor position WITHOUT spiking velocity to ±520 px/s!
        kf_cam = TargetKalman2D(640.0, 300.0)
        kf_cam.predict(0.05)
        kf_cam.update(420.0, 300.0, cam_moved=True)
        self.assertAlmostEqual(kf_cam.pos[0], 420.0)
        self.assertLess(abs(kf_cam.vel[0]), 5.0)
        # Predictive clamp sweet-spot gate: holds off 1–2 frames for fast off-axis fleeing crab,
        # fires immediately when centered/paused or prompt_streak >= 3.
        self.assertFalse(
            is_clamp_sweet_spot(
                (760.0, 370.0), (830.0, 340.0), feet_y=540.0, vel_xy=(320.0, -140.0), prompt_streak=1,
            )
        )
        self.assertTrue(
            is_clamp_sweet_spot(
                (650.0, 450.0), (670.0, 445.0), feet_y=540.0, vel_xy=(90.0, 40.0), prompt_streak=1,
            )
        )
        self.assertTrue(
            is_clamp_sweet_spot(
                (760.0, 370.0), (830.0, 340.0), feet_y=540.0, vel_xy=(320.0, -140.0), prompt_streak=3,
            )
        )
        # Round 26 regression: body turned sideways (`body_aligned=False`) or crab 83px off-axis -> wait to align!
        self.assertFalse(
            is_clamp_sweet_spot(
                (557.0, 385.0), (557.0, 385.0), feet_y=540.0, vel_xy=(0.0, 0.0), prompt_streak=1, body_aligned=False,
            )
        )
        self.assertFalse(
            is_clamp_sweet_spot(
                (557.0, 385.0), (557.0, 385.0), feet_y=540.0, vel_xy=(0.0, 0.0), prompt_streak=1, body_aligned=True,
            )
        )

    def test_pitch_coupled_steering_dampens_topdown_and_enables_arrival_strafe(self) -> None:
        # Same close off-center target: full topdown (+540) damps violent angle and requests A/D strafe.
        obl = compute_chase_steering((760.0, 460.0), (760.0, 460.0), feet_y=540.0, chase_dy=0)
        top = compute_chase_steering((760.0, 460.0), (760.0, 460.0), feet_y=508.0, chase_dy=540)
        self.assertLess(abs(top.angle_deg), abs(obl.angle_deg))
        self.assertTrue(top.in_arrival)
        self.assertEqual(top.strafe_dir, "right")
        # 8-way WASD quantization: 0°=W, 45°=W+D, 90°=D, 135°=S+D, 180°=S, -45°=W+A, -90°=A, -135°=S+A!
        self.assertEqual(quantize_wasd_8way(0.0), ("forward",))
        self.assertEqual(quantize_wasd_8way(45.0), ("forward", "right"))
        self.assertEqual(quantize_wasd_8way(90.0), ("right",))
        self.assertEqual(quantize_wasd_8way(135.0), ("backward", "right"))
        self.assertEqual(quantize_wasd_8way(180.0), ("backward",))
        self.assertEqual(quantize_wasd_8way(-45.0), ("forward", "left"))
        self.assertEqual(quantize_wasd_8way(-90.0), ("left",))
        self.assertEqual(quantize_wasd_8way(-135.0), ("backward", "left"))
        # Off-axis front-right crab emits W+D immediately alongside positive camera yaw!
        diag = compute_chase_steering((920.0, 380.0), (920.0, 380.0), feet_y=540.0, chase_dy=0)
        self.assertEqual(diag.move_keys, ("forward", "right"))
        self.assertGreater(diag.angle_deg, 10.0)

    def test_reef_apf_avoidance_curves_away_from_blocking_reef_and_ignores_distant_reef(self) -> None:
        # Reef centered slightly right of player lane -> repels LEFT (< 0).
        deflect = reef_apf_avoidance_deg([(590.0, 320.0, 740.0, 480.0)], feet_y=540.0)
        self.assertLess(deflect, -10.0)
        # Reef behind a closer crab is ignored so pursuit isn't disrupted.
        ignored = reef_apf_avoidance_deg(
            [(590.0, 260.0, 740.0, 360.0)], feet_y=540.0, target_center=(650.0, 450.0),
        )
        self.assertEqual(ignored, 0.0)
        # Side reef outside the player->lobster corridor must NEVER whip camera off target.
        side_ignored = reef_apf_avoidance_deg(
            [(734.0, 233.0, 1075.0, 547.0)], feet_y=540.0, preferred_side=-1.0, target_center=(510.0, 195.0),
        )
        self.assertEqual(side_ignored, 0.0)
        # Hard close-reef avoidance backs off + strafes around a wedged boulder away from deep sea!
        m_sea_right = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        m_sea_right[:, 210:] = SEG_DEEP_OCEAN
        wedged = compute_reef_avoidance([(510.0, 260.0, 820.0, 520.0)], m_sea_right, "ccw")
        self.assertTrue(wedged.active and wedged.detour_side == "left" and "backward" in wedged.walk_keys)
        self.assertLess(wedged.yaw_deg, 0.0)
        # Interrupted ReefOrbiter MUST enforce cooldown so it never re-orbits 7x on the same boulder!
        orb = ReefOrbiter(cooldown_s=16.0)
        reef_det = BeachDetection(14, 0.90, (540.0, 220.0, 740.0, 430.0))
        self.assertTrue(orb.maybe_start([reef_det], m_sea_right, "ccw", now=10.0))
        orb.reset(10.8, apply_cooldown=False)
        self.assertFalse(orb.maybe_start([reef_det], m_sea_right, "ccw", now=12.0))

    def test_excluded_classes_cannot_be_selected_or_interrupt_a_chase(self) -> None:
        crab_near = _target(1, x=640, y=460, score=0.95)
        for kind in (11, 12, 13, 14):
            other = _target(kind, x=640, y=415, score=0.99)
            self.assertIsNone(select_priority_target([other]))
            self.assertIs(select_priority_target([other, crab_near]), crab_near)
            self.assertIsNone(should_preempt_target(crab_near, [other]))

    def test_preemption_debouncer_keeps_species_separate(self) -> None:
        lang = _target(5, x=520, y=300, score=0.80)
        clawed = _target(7, x=900, y=220, score=0.75)
        # Temporal debouncer rejects single-frame class flickers and confirms 2 consecutive hits.
        db = PreemptDebouncer(min_hits=2)
        self.assertIsNone(db.confirm(lang))
        self.assertIsNone(db.confirm(None))  # 1-frame flicker vanished -> reset!
        self.assertIsNone(db.confirm(clawed))
        self.assertIs(db.confirm(clawed), clawed)

    def test_pier_wall_ahead_blocks_forward_and_steers_inland_toward_ramp(self) -> None:
        # CW shoreline (deep ocean left, sand right) with a wide stone pier wall spanning BOTH sides of avatar.
        m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        m[:54, :] = SEG_OTHER
        m[54:, :95] = SEG_DEEP_OCEAN
        m[54:, 230:] = SEG_BEACH_SAND
        m[72:118, 92:232] = SEG_OTHER  # wide stone bridge railing across left + right wings
        route = plan_sand_edge_route(m, patrol_dir="cw")
        assert route is not None
        self.assertTrue(route.pier_wall_ahead)
        self.assertFalse(route.forward_clear)
        # CW has sand/ramp on RIGHT -> must steer RIGHT (+deg) inland onto dry sand!
        self.assertGreaterEqual(route.bearing_deg, 30.0)

        # Avatar head alone in the center column (x=138..182) must NEVER trigger pier_wall_ahead!
        m_avatar = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        m_avatar[:54, :] = SEG_OTHER
        m_avatar[54:, :95] = SEG_DEEP_OCEAN
        m_avatar[54:, 200:] = SEG_BEACH_SAND
        m_avatar[74:120, 140:180] = SEG_OTHER
        open_route = plan_sand_edge_route(m_avatar, patrol_dir="cw")
        assert open_route is not None
        self.assertFalse(open_route.pier_wall_ahead)
        self.assertTrue(open_route.forward_clear)

        # Dry sand + sunny inland grass (deep=0, on_shallows=False) must NEVER enter shoal_drift!
        m_inland = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        m_inland[110:, :] = SEG_BEACH_SAND
        m_inland[70:110, 40:260] = SEG_SHALLOW_SHOAL  # noisy sunlit grass patch
        self.assertIsNone(plan_sand_edge_route(m_inland, patrol_dir="cw"))

        # Wide dry sand with sunlit inland grass on LEFT and real deep ocean on RIGHT:
        # disconnected grass must be rejected so CCW steers RIGHT (> 0 deg) toward real ocean!
        m_grass_vs_sea = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
        m_grass_vs_sea[:54, :] = SEG_OTHER
        m_grass_vs_sea[54:92, :135] = SEG_SHALLOW_SHOAL  # sunlit inland grass on left
        m_grass_vs_sea[54:125, 265:] = SEG_DEEP_OCEAN    # real deep blue ocean on right
        sea_route = plan_sand_edge_route(m_grass_vs_sea, patrol_dir="ccw")
        assert sea_route is not None
        self.assertGreater(sea_route.bearing_deg, 0.0)

    def test_coastal_seg_pier_mask_erases_wooden_planks_and_blocks_ahead(self) -> None:
        from obsyc.agent.beachcombing.navigation import is_pier_blocking_oblique

        # Simulated 1280x720 wooden pier ahead in oblique view (~180k ahead_px, ~20k near_feet_px).
        pier_m = np.zeros((720, 1280), dtype=np.uint8)
        pier_m[180:520, 260:1040] = 255
        blocking, obs = is_pier_blocking_oblique(pier_m)
        self.assertTrue(blocking and getattr(obs, "ahead_px", 0) >= 55000)

        # Tiny distant bench patch (~10k px, near_feet=0) must NOT falsely block open beach!
        bench_m = np.zeros((720, 1280), dtype=np.uint8)
        bench_m[200:260, 900:1080] = 255
        self.assertFalse(is_pier_blocking_oblique(bench_m)[0])

        # Passing pier_mask + pier_ahead=True into plan_sand_edge_route blocks forward & steers inland (+deg in cw).
        seg = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        seg[:54, :] = SEG_OTHER
        seg[54:, :95] = SEG_DEEP_OCEAN
        seg[54:, 150:] = SEG_BEACH_SAND  # wooden planks falsely painted as sand by beach_seg
        route = plan_sand_edge_route(seg, patrol_dir="cw", pier_mask=pier_m, pier_ahead=True)
        assert route is not None
        self.assertTrue(route.pier_wall_ahead)
        self.assertFalse(route.forward_clear)
        self.assertGreaterEqual(route.bearing_deg, 30.0)

        # Dry flank remains usable when wood occludes the forward lane.
        from obsyc.agent.beachcombing.navigation import compute_pier_bypass_step, pier_sand_flank
        from obsyc.agent.coastal_ai import PierAbsent

        pier_m[:, :555] = 0
        self.assertTrue(pier_sand_flank(seg[:, ::-1].copy(), pier_m, "ccw"))
        for direction, side in (("ccw", "left"), ("cw", "right")):
            step = compute_pier_bypass_step(
                obs, direction, elapsed_s=2, clear_streak=0, clear_walk_s=0,
                ground_clear=False, side_clear=True, back_clear=True,
            )
            self.assertTrue(step.active)
            self.assertEqual((step.walk_keys, step.yaw_deg), ((side,), 0))
        for walked, done in ((0.1, False), (1.5, True)):
            step = compute_pier_bypass_step(
                PierAbsent(), "ccw", elapsed_s=3.5, clear_streak=5, clear_walk_s=walked,
                ground_clear=True, side_clear=True, back_clear=True,
            )
            self.assertEqual(step.cleared, done)
            self.assertEqual(step.walk_keys, () if done else ("forward",))
            self.assertEqual(step.yaw_deg, 0)

    def test_reef_orbiter_starts_on_prominent_reef_peeks_inward_and_enforces_cooldown(self) -> None:
        orb = ReefOrbiter(cooldown_s=14.0, max_duration_s=2.0)
        reef = BeachDetection(14, 0.85, (560.0, 260.0, 720.0, 420.0))
        seg = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        self.assertTrue(orb.maybe_start([reef], seg, "cw", now=10.0))
        cmd = orb.step([reef], seg, now=10.2)
        self.assertTrue(cmd.active)
        self.assertIn("right", cmd.walk_keys)  # cw sand is on right -> orbit right
        self.assertLess(cmd.yaw_deg, 0.0)      # moving right -> peek camera left toward rock!
        # Finishes cleanly after max_duration_s and respects cooldown.
        end_cmd = orb.step([reef], seg, now=12.5)
        self.assertTrue(end_cmd.done)
        self.assertFalse(orb.maybe_start([reef], seg, "cw", now=15.0))
        self.assertTrue(orb.maybe_start([reef], seg, "cw", now=27.0))

    def test_heading_tracker_counts_cw_ccw_laps_and_detects_post_chase_reversal(self) -> None:
        from obsyc.agent.beachcombing.navigation import PatrolHeadingTracker

        ht = PatrolHeadingTracker()
        self.assertTrue(ht.lock("cw"))
        ht.record_yaw(720, 8.0, in_patrol=True)   # +90 deg
        ht.record_yaw(2160, 8.0, in_patrol=True)  # +270 deg -> total +360 deg = 1.0 lap
        self.assertAlmostEqual(ht.patrol_yaw_deg, 360.0)
        self.assertAlmostEqual(ht.estimated_laps, 1.0)
        # Require consecutive opposite frames, then stable alignment before another correction.
        ccw_mask = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
        ccw_mask[:54, :] = SEG_OTHER
        ccw_mask[54:, :140] = SEG_BEACH_SAND
        ht.arm_post_chase_check()
        for _ in range(3):
            self.assertFalse(ht.check_reversed(ccw_mask))
        self.assertTrue(ht.check_reversed(ccw_mask))
        ht.arm_post_chase_check()
        for _ in range(20):
            self.assertFalse(ht.check_reversed(ccw_mask))
        self.assertEqual(ht.reversals_corrected, 1)

    def test_inland_dusk_grass_rejected_even_with_false_coastal_ocean_mask(self) -> None:
        from obsyc.agent.beachcombing.navigation import (
            infer_patrol_dir,
            is_forward_ground_beach,
            score_coastal_water_view,
        )

        # Round 23 regression: blue-green dusk inland grass (SEG_OTHER) falsely marked by coastal_seg ocean_mask
        # must NEVER trigger deep_edge, shoal_drift, false CW/CCW reversal, or forward walking into grass!
        grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        grass[140:, 110:150] = SEG_BEACH_SAND
        grass[70:115, 20:90] = SEG_SHALLOW_SHOAL  # noisy sunlit grass patch
        fake_ocean = np.zeros((720, 1280), dtype=np.uint8)
        fake_ocean[220:540, 80:460] = 255  # dusk grass false positive in coastal_seg
        empty_pier = np.zeros((720, 1280), dtype=np.uint8)

        self.assertIsNone(
            plan_sand_edge_route(grass, patrol_dir="cw", pier_mask=empty_pier, ocean_mask=fake_ocean)
        )
        self.assertIsNone(infer_patrol_dir(grass, ocean_mask=fake_ocean, strict=True))
        self.assertFalse(is_forward_ground_beach(grass, ocean_mask=fake_ocean))
        self.assertEqual(score_coastal_water_view(grass, ocean_mask=fake_ocean), 0)

        # Conversely, real sunset ocean (beach_seg mislabels it as sand/shoal, 0% SEG_OTHER) IS fused cleanly!
        sunset_shore = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
        sunset_shore[:54, :] = SEG_OTHER
        sunset_shore[54:, :140] = SEG_SHALLOW_SHOAL
        real_ocean = np.zeros((720, 1280), dtype=np.uint8)
        real_ocean[210:680, :360] = 255  # left side is real sunset deep ocean (CW: sea left, sand right)
        route = plan_sand_edge_route(
            sunset_shore, patrol_dir="cw", pier_mask=empty_pier, ocean_mask=real_ocean,
        )
        assert route is not None
        self.assertFalse(route.pier_wall_ahead)
        self.assertEqual(infer_patrol_dir(sunset_shore, ocean_mask=real_ocean, strict=True), "cw")
        self.assertGreater(score_coastal_water_view(sunset_shore, ocean_mask=real_ocean), 5000)

    def test_twilight_sand_healing_and_bottom_sand_border_preserve_shoreline_against_grass(self) -> None:
        from obsyc.agent.beachcombing.navigation import heal_beach_seg_mask

        # Round 24 regression: twilight purple beach flanked by green grass on left (x < 70)
        # and shallow/deep ocean on right (x >= 220), with Swiss-cheese SEG_OTHER holes in the purple sand
        # and a 10px white surf-foam strip (SEG_OTHER) at x=210..220.
        seg = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        seg[54:, 85:210] = SEG_OTHER       # purple sand mislabeled as SEG_OTHER
        seg[80:186, 175:210] = SEG_BEACH_SAND  # confident seed strip along edge
        seg[54:, 220:275] = SEG_SHALLOW_SHOAL
        seg[54:, 275:] = SEG_DEEP_OCEAN

        # Synthesize matching 720p BGR frame: green grass left, purple twilight sand middle, white foam, blue sea.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :280] = (55, 115, 65)      # green inland grass (G - R = +50 -> excluded!)
        frame[:, 280:840] = (135, 98, 108)  # twilight purple sand (R > G -> healed!)
        frame[:, 840:880] = (230, 230, 230) # white surf foam (min >= 205 -> excluded!)
        frame[:, 880:] = (210, 125, 60)     # blue ocean

        healed = heal_beach_seg_mask(seg, frame)
        # Purple sand holes healed while green grass stays 100% SEG_OTHER!
        self.assertGreater(int(np.count_nonzero(healed == SEG_BEACH_SAND)), 12000)
        self.assertTrue(np.all(healed[60:180, :65] == SEG_OTHER))

        # Bottom-touching middle sand + per-point near_water shoreline extraction locks cleanly onto sand_edge!
        route = plan_sand_edge_route(healed, patrol_dir="ccw")
        assert route is not None
        self.assertEqual(route.mode, "sand_edge")
        self.assertTrue(route.forward_clear)
        self.assertGreater(route.bearing_deg, -15.0)
        self.assertLess(route.bearing_deg, 50.0)

    def test_sunset_sand_without_seeds_guides_only_recovery_and_ignores_grass_and_ui(self) -> None:
        from obsyc.agent.beachcombing.navigation import detour_ground_clear, shore_recovery_hint

        m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        m[94:107, :36] = SEG_BEACH_SAND  # left cliff mislabel
        frame = np.full((192, 320, 3), (99, 94, 19), dtype=np.uint8)
        frame[54:130, :90] = (140, 138, 138)
        frame[:45] = frame[72:146, 138:182] = (171, 127, 156)
        self.assertIsNone(shore_recovery_hint(m, frame))
        frame[65:108, 288:] = (171, 127, 156)
        hint = shore_recovery_hint(m, frame)
        assert hint is not None
        self.assertEqual(hint.kind, "沙滩")
        self.assertGreater(hint.yaw_deg, 28)
        self.assertFalse(detour_ground_clear(m))
        self.assertFalse(np.any(m[:, 288:] == SEG_BEACH_SAND))
        pier = np.zeros_like(m)
        pier[:, 288:] = 255
        self.assertIsNone(shore_recovery_hint(m, frame, pier_mask=pier))
        self.assertIsNone(shore_recovery_hint(m, frame, ocean_mask=pier))

    def test_distant_open_sea_can_guide_a_probe_but_near_deep_water_blocks_it(self) -> None:
        from obsyc.agent.beachcombing.navigation import shore_recovery_hint

        m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
        m[55:85, 50:130] = SEG_DEEP_OCEAN
        hint = shore_recovery_hint(m, None)
        assert hint is not None
        self.assertEqual(hint.kind, "海面")
        self.assertLess(hint.yaw_deg, 0)
        m[108:155, 100:220] = SEG_DEEP_OCEAN
        self.assertIsNone(shore_recovery_hint(m, None))

    def test_coastal_path_memory_tracks_odometry_detour_heading_and_loop_traps(self) -> None:
        from obsyc.agent.beachcombing.path_memory import CoastalPathMemory

        pm = CoastalPathMemory()
        pm.record_yaw(20.0)
        pm.record_cruising_heading()
        self.assertAlmostEqual(pm.cruise_heading_deg or 0.0, 20.0)

        # Pier bypass turns -90° left (heading -> -70°): detour_rejoin_yaw_deg restores exact +90° back to 20°!
        pm.begin_detour()
        pm.record_yaw(-90.0)
        rejoin = pm.detour_rejoin_yaw_deg()
        assert rejoin is not None
        self.assertAlmostEqual(rejoin, 90.0, places=1)
        pm.finish_detour(now=10.0, grace_s=3.0)
        self.assertTrue(pm.detour_grace_active(11.5))
        self.assertFalse(pm.detour_grace_active(13.5))

        # Reef obstacle memory commits to ONE side near the boulder & detects 3 hits at the same spot!
        pm.mark_obstacle("reef", commit_side="left", now=14.0)
        self.assertEqual(pm.committed_side_near(15.0, kind="reef"), "left")
        pm.mark_obstacle("reversal", commit_side="left", now=16.0, ahead_dist=0.5)
        pm.mark_obstacle("reef", commit_side="left", now=18.0)
        self.assertTrue(pm.is_loop_trapped(19.0))
        pm.mark_loop_escape(19.0)
        self.assertEqual(pm.loop_escapes, 1)
        self.assertFalse(pm.is_loop_trapped(20.0))  # cooldown + cleared spot

        # compute_reef_avoidance respects forced_side and caps outward yaw against yaw_from_cruise_deg!
        capped = compute_reef_avoidance(
            [(510.0, 260.0, 820.0, 520.0)],
            None,
            "ccw",
            forced_side="left",
            yaw_from_cruise_deg=-45.0,
        )
        self.assertTrue(capped.active and capped.detour_side == "left")
        self.assertGreaterEqual(capped.yaw_deg, -3.5)  # capped so |yaw_from_cruise + yaw| <= 48°!

        # Odometry loop detection: walking back-and-forth (>= 4.8 walked, < 1.9 net) flags loop trap!
        pm2 = CoastalPathMemory()
        t = 0.0
        for step in range(18):
            t += 0.5
            pm2.step_motion(("forward",) if step % 4 < 2 else ("backward",), t, sprinting=True, phase="patrol")
        self.assertGreater(pm2.total_distance, 5.0)
        self.assertTrue(pm2.is_loop_trapped(t))
