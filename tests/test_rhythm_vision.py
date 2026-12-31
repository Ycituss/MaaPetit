"""Offline regression tests for rhythm challenge vision and beat-replay timing."""
from __future__ import annotations

from collections.abc import Callable
import copy
import random
import re
import unittest
from collections import deque
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent import rhythm_charts as rc
from obsyc.agent import rhythm_vision as rv
from obsyc.agent.rhythm_chart_tracker import PlanNote, Rejection, RoundPlan
from obsyc.agent.game_view import DisplayProfile, require_game_frame
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.rhythm_audio import Note as AudioNote
from obsyc.agent.rhythm_song_card import SongCard
from obsyc.agent.task_control import TaskStopped


def _make_samples(
    spec: list[tuple[float, str, float, float, float]],
    *,
    t0: float = 10.0,
) -> list[rv.HostSample]:
    return [
        rv.HostSample(t=t0 + dt, pose=pose, score=score, motion=mot, margin=margin)
        for dt, pose, score, mot, margin in spec
    ]


def _make_local_samples(spec: list[tuple[float, str, float, float, float]]) -> list[rv.HostSample]:
    return [
        rv.HostSample(t=t, pose=pose, score=score, motion=5.0, margin=0.25, primary_score=primary, local_motion=mot)
        for t, pose, score, primary, mot in spec
    ]


class TestRhythmHostMetrics(unittest.TestCase):
    def test_primary_score_uses_the_named_template_when_available(self) -> None:
        scores = {"host_idle_1.png": 0.30, "host_w.png": 0.71, "host_w_in.png": 0.82, "host_w_on.png": 0.96}

        def load_template(path: Path) -> np.ndarray | None:
            if path.name in scores:
                return np.full((1, 1), scores[path.name], dtype=np.float32)
            return None

        crop = np.zeros((1, 1, 3), dtype=np.uint8)
        with (
            patch.object(rv, "_load_bgr_template", side_effect=load_template),
            patch.object(rv.cv2, "matchTemplate", side_effect=lambda crop, tpl, method: tpl) as match,
        ):
            vision = rv.RhythmVision(Path("rhythm"))
            pose, score, margin, primary = vision.classify_host_crop_full(crop)
            self.assertEqual(pose, "W")
            self.assertAlmostEqual(score, 0.96)
            self.assertAlmostEqual(margin, 0.66)
            self.assertAlmostEqual(primary, 0.71)
            self.assertEqual(match.call_count, 4)
            self.assertEqual(vision.classify_host_crop_detail(crop), (pose, score, margin))

            del scores["host_w.png"]
            missing_primary = rv.RhythmVision(Path("rhythm"))
            self.assertNotIn("W", missing_primary._primary_tpls)
            self.assertEqual(missing_primary.classify_host_crop_full(crop), (pose, score, margin, score))

            scores.update({"host_w_in.png": 0.36, "host_w_on.png": 0.40})
            low_confidence = rv.RhythmVision(Path("rhythm"))
            pose, score, margin, primary = low_confidence.classify_host_crop_full(crop)
            self.assertEqual(pose, "IDLE")
            self.assertAlmostEqual(score, 0.40)
            self.assertEqual(margin, 0.0)
            self.assertAlmostEqual(primary, 0.30)

    def test_motion_metrics_select_and_normalize_the_reference(self) -> None:
        crop = np.zeros((10, 10, 3), dtype=np.uint8)
        crop[:2] = (12, 30, 48)
        ref = np.zeros_like(crop)
        history = deque([(0.0, ref)])
        self.assertEqual(rv._compute_fps_invariant_motion_metrics(history, 0.010, crop), (0.0, 0.0, False))
        self.assertEqual(rv._compute_fps_invariant_motion_metrics(history, 0.100, crop), (0.0, 0.0, False))
        mean, local, valid = rv._compute_fps_invariant_motion_metrics(history, 0.080, crop)
        self.assertTrue(valid)
        self.assertAlmostEqual(mean, 6.0 * 0.055 / 0.080)
        self.assertAlmostEqual(local, 30.0 * 0.055 / 0.080)

        history.extend([(0.067, ref), (0.076, crop.copy())])
        self.assertEqual(rv._compute_fps_invariant_motion_metrics(history, 0.100, crop), (6.0, 30.0, True))
        self.assertEqual(rv._compute_fps_invariant_motion(history, 0.100, crop), 6.0)

        rng = np.random.default_rng(7)
        rand_ref = rng.integers(0, 256, (180, 140, 3), dtype=np.uint8)
        rand_crop = rng.integers(0, 256, (180, 140, 3), dtype=np.uint8)
        diff = cv2.absdiff(rand_crop, rand_ref)
        rand_mean, rand_p90, rand_valid = rv._compute_fps_invariant_motion_metrics(deque([(0.0, rand_ref)]), 0.033, rand_crop)
        self.assertTrue(rand_valid)
        self.assertAlmostEqual(rand_mean, float(np.mean(diff)), places=5)
        self.assertAlmostEqual(rand_p90, float(np.percentile(diff.mean(axis=2), 90)), places=5)


class TestRhythmDisplayProfiles(unittest.TestCase):
    def test_fullscreen_banner_recognition_and_phase_switches(self) -> None:
        vision = rv.RhythmVision()
        for phase, template, roi in (
            ("LISTEN", vision._listen_tpl, rv.LISTEN_BANNER_ROI),
            ("PLAY", vision._play_tpl, rv.PLAY_BANNER_ROI),
        ):
            bgr, mask = template
            x, y = roi[:2]
            h, w = bgr.shape[:2]
            reference = np.full((720, 1280, 3), 110, dtype=np.uint8)
            patch = reference[y + 6:y + 6 + h, x + 5:x + 5 + w]
            np.copyto(patch, bgr, where=(mask > 0))
            self.assertEqual(vision.detect_banner(reference).phase, phase)
            for anchor_y in (0, 180, 360):
                with self.subTest(phase=phase, anchor_y=anchor_y):
                    frame, scale = self._normalize_fullscreen(reference, anchor_y=anchor_y)
                    fullscreen = rv.RhythmVision(vertical_scale_fn=lambda: scale)
                    strict_hit = fullscreen.detect_banner(frame)
                    self.assertIsNotNone(strict_hit)
                    self.assertEqual(strict_hit.phase, phase)
                    self.assertEqual(fullscreen.detect_banner_fast(frame), phase)
                    self.assertIsNone(fullscreen.detect_banner(np.full_like(frame, 110)))

    def test_host_crop_tolerates_wider_world_projection_and_camera_shift(self) -> None:
        vision = rv.RhythmVision()
        x, y, w, h = rv.HOST_POSE_ROI
        for pose in ("IDLE", "A", "D", "W"):
            for dx, dy in ((0, 0), (6, -7), (-6, 7)):
                reference = np.full((720, 1280, 3), 110, dtype=np.uint8)
                reference[y + dy:y + dy + h, x + dx:x + dx + w] = vision._host_tpls[pose][0]
                # The stage keeps its vertical field of view; opening a narrower viewport crops its sides.
                factor = 1600 / 720
                native = cv2.warpAffine(
                    reference,
                    np.float32([[factor, 0, 1280 - 640 * factor], [0, factor, 0]]),
                    (2560, 1600),
                    borderMode=cv2.BORDER_REPLICATE,
                )
                viewport = require_game_frame(native, DisplayProfile.FULLSCREEN)
                for frame, scale in ((reference, 1.0), (viewport.normalize(native), viewport.vertical_scale)):
                    with self.subTest(pose=pose, dx=dx, dy=dy, scale=scale):
                        detector = rv.RhythmVision(vertical_scale_fn=lambda: scale)
                        observed, confidence, _ = detector.classify_host_crop_detail(detector.extract_host_crop(frame))
                        self.assertEqual(observed, pose)
                        self.assertGreater(confidence, 0.90)

    def test_ultrawide_banner_and_host_recognition(self) -> None:
        """21:9 squeezes centered UI and the stage horizontally about the screen centre."""
        reference_vision = rv.RhythmVision()
        for phase, template, roi in (
            ("LISTEN", reference_vision._listen_tpl, rv.LISTEN_BANNER_ROI),
            ("PLAY", reference_vision._play_tpl, rv.PLAY_BANNER_ROI),
        ):
            bgr, mask = template
            x, y = roi[:2]
            h, w = bgr.shape[:2]
            reference = np.full((720, 1280, 3), 110, dtype=np.uint8)
            patch = reference[y + 6:y + 6 + h, x + 5:x + 5 + w]
            np.copyto(patch, bgr, where=(mask > 0))
            frame, vertical, horizontal = self._normalize_ultrawide(reference)
            vision = rv.RhythmVision(
                vertical_scale_fn=lambda: vertical, horizontal_scale_fn=lambda: horizontal,
            )
            strict_hit = vision.detect_banner(frame)
            self.assertIsNotNone(strict_hit)
            self.assertEqual(strict_hit.phase, phase)
            self.assertEqual(vision.detect_banner_fast(frame), phase)
            self.assertIsNone(vision.detect_banner(np.full_like(frame, 110)))

        x, y, w, h = rv.HOST_POSE_ROI
        for pose in ("IDLE", "A", "D", "W"):
            for dx, dy in ((0, 0), (6, -7), (-6, 7)):
                reference = np.full((720, 1280, 3), 110, dtype=np.uint8)
                reference[y + dy:y + dy + h, x + dx:x + dx + w] = reference_vision._host_tpls[pose][0]
                frame, vertical, horizontal = self._normalize_ultrawide(reference)
                detector = rv.RhythmVision(
                    vertical_scale_fn=lambda: vertical, horizontal_scale_fn=lambda: horizontal,
                )
                crop = detector.extract_host_crop(frame)
                assert crop is not None
                observed, confidence, _ = detector.classify_host_crop_detail(crop)
                self.assertEqual(observed, pose, (pose, dx, dy))
                self.assertGreater(confidence, 0.90)

    def test_scale_callback_stop_propagates(self) -> None:
        def stop() -> float:
            raise TaskStopped("stopped")

        for kwargs in (
            {"vertical_scale_fn": stop},
            {"horizontal_scale_fn": stop},
        ):
            with self.subTest(kwargs=tuple(kwargs)):
                vision = rv.RhythmVision(**kwargs)
                with self.assertRaises(TaskStopped):
                    vision.detect_banner_fast(np.zeros((720, 1280, 3), dtype=np.uint8))

    @staticmethod
    def _normalize_ultrawide(reference: np.ndarray) -> tuple[np.ndarray, float, float]:
        capture = cv2.warpAffine(
            reference,
            np.float32([[2, 0, 440], [0, 2, 0]]),
            (3440, 1440),
            borderMode=cv2.BORDER_REPLICATE,
        )
        viewport = require_game_frame(capture, DisplayProfile.ULTRAWIDE)
        return viewport.normalize(capture), viewport.vertical_scale, viewport.horizontal_scale

    @staticmethod
    def _normalize_fullscreen(reference: np.ndarray, *, anchor_y: int) -> tuple[np.ndarray, float]:
        capture = cv2.warpAffine(
            reference,
            np.float32([[2, 0, 0], [0, 2, anchor_y * 160 / 720]]),
            (2560, 1600),
            borderMode=cv2.BORDER_REPLICATE,
        )
        viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
        return viewport.normalize(capture), viewport.vertical_scale


class TestRhythmNoteParsing(unittest.TestCase):
    def test_fast_w_repeat_with_flat_onset_template_score(self) -> None:
        # host_w_in masks the wind-up dip in the best score, while host_w still sees it.
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 8.0),
            (0.400, "W", 0.91, 0.74, 45.0),
            (0.430, "W", 0.92, 0.90, 34.0),
            (0.465, "W", 0.95, 0.95, 14.0),
            (0.515, "W", 0.94, 0.89, 19.0),
            (0.550, "W", 0.93, 0.80, 21.0),
            (0.576, "W", 0.94, 0.78, 42.0),
            (0.607, "W", 0.95, 0.90, 31.0),
            (0.640, "W", 0.96, 0.95, 18.0),
        ])
        notes = rv.parse_listen_notes(samples, 0.0, 1.412)
        self.assertEqual(notes, [rv.RhythmNote(0.400, "W", "POSE"), rv.RhythmNote(0.576, "W", "RETRIG")])

    def test_single_w_hold_ignores_onset_template_rebound(self) -> None:
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 8.0),
            (0.400, "W", 0.95, 0.92, 45.0),
            (0.430, "W", 0.95, 0.91, 35.0),
            (0.465, "W", 0.94, 0.90, 14.0),
            (0.515, "W", 0.91, 0.87, 19.0),
            (0.550, "W", 0.85, 0.81, 21.0),
            (0.576, "W", 0.81, 0.78, 42.0),
            (0.607, "W", 0.94, 0.77, 31.0),
            (0.640, "W", 0.95, 0.75, 18.0),
        ])
        self.assertEqual(rv.parse_listen_notes(samples, 0.0, 1.412), [rv.RhythmNote(0.400, "W", "POSE")])

    def test_fast_d_repeat_preserves_trough_when_snap_exceeds_peak(self) -> None:
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 8.0),
            (0.400, "D", 0.79, 0.79, 46.0),
            (0.427, "D", 0.89, 0.89, 35.0),
            (0.456, "D", 0.912, 0.912, 14.0),
            (0.510, "D", 0.900, 0.900, 20.0),
            (0.543, "D", 0.825, 0.825, 21.0),
            (0.575, "D", 0.951, 0.951, 33.0),
            (0.605, "D", 0.952, 0.952, 20.0),
            (0.635, "D", 0.949, 0.949, 18.0),
        ])
        notes = rv.parse_listen_notes(samples, 0.0, 1.412)
        self.assertEqual(notes, [rv.RhythmNote(0.400, "D", "POSE"), rv.RhythmNote(0.575, "D", "RETRIG")])

    def test_duplicate_frames_during_a_entry_do_not_arm_retrigger(self) -> None:
        # Video 1 R07: the capture stalls mid-entry, then sees a large motion spike as A settles.
        samples = [
            rv.HostSample(
                t=t, pose=pose, score=score, motion=0.0, margin=0.25, local_motion=mot,
                is_duplicate=duplicate, motion_valid=not duplicate,
            )
            for t, pose, score, mot, duplicate in [
                (0.100, "IDLE", 0.88, 8.0, False),
                (0.400, "A", 0.77, 45.0, False),
                (0.430, "A", 0.89, 41.0, False),
                (0.462, "A", 0.86, 33.0, False),
                (0.478, "A", 0.86, 0.0, True),
                (0.494, "A", 0.86, 0.0, True),
                (0.510, "A", 0.86, 0.0, True),
                (0.528, "A", 0.91, 48.0, False),
                (0.560, "A", 0.94, 32.0, False),
                (0.592, "A", 0.95, 28.0, False),
                (0.624, "A", 0.96, 16.0, False),
            ]
        ]
        self.assertEqual(rv.parse_listen_notes(samples, 0.0, 1.600), [rv.RhythmNote(0.400, "A", "POSE")])

    def test_a_reset_retrigger_anchors_on_onset_impulse_not_late_trough(self) -> None:
        # Reproduces V3-S3 R06: A-A reset spikes on the beat (+1.09s/+1.12s) well before the trough (+1.18s).
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 10.0),
            (0.720, "IDLE", 0.72, 0.72, 18.0),
            (0.757, "A", 0.714, 0.710, 70.7),
            (0.788, "A", 0.729, 0.705, 47.7),
            (0.939, "A", 0.897, 0.837, 20.3),
            (1.030, "A", 0.974, 0.948, 16.0),
            (1.060, "A", 0.950, 0.944, 19.3),
            (1.090, "A", 0.880, 0.835, 40.0),
            (1.121, "A", 0.818, 0.781, 25.0),
            (1.151, "A", 0.763, 0.723, 26.7),
            (1.181, "A", 0.766, 0.721, 18.3),
            (1.242, "A", 0.816, 0.763, 16.3),
            (1.333, "A", 0.943, 0.887, 20.0),
            (1.363, "A", 0.968, 0.941, 20.0),
        ])
        notes = rv.parse_listen_notes(samples, 0.0, 2.847)
        self.assertEqual([n.key for n in notes], ["A", "A"])
        self.assertEqual(notes[1].kind, "RETRIG")
        self.assertLess(notes[1].offset, 1.135)
        self.assertGreaterEqual(notes[1].offset, 1.085)

    def test_one_beat_w_hold_decay_anchors_on_snap_up_not_early_decay(self) -> None:
        # Reproduces V3-S6 R02: 1-beat W-W must anchor on the snap-up (~0.939s), not the early hold decay (~0.848s).
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 10.0),
            (0.454, "W", 0.681, 0.620, 63.0),
            (0.485, "W", 0.723, 0.723, 61.0),
            (0.575, "W", 0.968, 0.968, 10.7),
            (0.697, "W", 0.897, 0.860, 11.7),
            (0.757, "W", 0.863, 0.756, 23.3),
            (0.818, "W", 0.813, 0.663, 18.7),
            (0.848, "W", 0.833, 0.643, 19.3),
            (0.878, "W", 0.820, 0.650, 9.3),
            (0.909, "W", 0.858, 0.687, 20.0),
            (0.939, "W", 0.968, 0.758, 38.7),
            (0.969, "W", 0.894, 0.894, 49.3),
            (1.030, "W", 0.967, 0.967, 9.3),
            (1.060, "W", 0.972, 0.972, 12.7),
        ])
        notes = rv.parse_listen_notes(samples, 0.0, 1.817)
        self.assertEqual([n.key for n in notes], ["W", "W"])
        self.assertEqual(notes[1].kind, "RETRIG")
        self.assertAlmostEqual(notes[1].offset, 0.939, delta=0.015)

    def test_end_of_bar_truncated_a_retrigger_is_detected(self) -> None:
        # Reproduces V3-S6 R07: 3rd A at +1.605s is cut off by bar end (1.817s) before full +0.055 rebound.
        samples = _make_local_samples([
            (0.100, "IDLE", 0.88, 0.88, 10.0),
            (0.666, "IDLE", 0.640, 0.640, 63.3),
            (0.697, "A", 0.645, 0.644, 67.3),
            (0.727, "A", 0.700, 0.675, 65.0),
            (0.999, "A", 0.916, 0.913, 17.7),
            (1.030, "A", 0.914, 0.914, 11.7),
            (1.090, "A", 0.875, 0.875, 14.7),
            (1.121, "A", 0.868, 0.853, 25.7),
            (1.151, "A", 0.865, 0.807, 45.0),
            (1.181, "A", 0.778, 0.720, 41.3),
            (1.212, "A", 0.773, 0.719, 13.0),
            (1.302, "A", 0.815, 0.764, 17.3),
            (1.363, "A", 0.910, 0.858, 19.0),
            (1.393, "A", 0.936, 0.886, 10.7),
            (1.454, "A", 0.979, 0.979, 17.3),
            (1.545, "A", 0.919, 0.919, 15.7),
            (1.575, "A", 0.882, 0.882, 19.3),
            (1.605, "A", 0.887, 0.859, 37.0),
            (1.636, "A", 0.819, 0.760, 43.3),
            (1.666, "A", 0.768, 0.718, 22.7),
            (1.696, "A", 0.765, 0.722, 17.0),
            (1.726, "A", 0.779, 0.739, 14.7),
            (1.757, "A", 0.809, 0.765, 15.3),
        ])
        notes = rv.parse_listen_notes(samples, 0.0, 1.817)
        self.assertEqual([n.key for n in notes], ["A", "A", "A"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG", "RETRIG"])
        self.assertAlmostEqual(notes[2].offset, 1.605, delta=0.035)

    def test_fast_170bpm_alternating_burst_detected(self) -> None:
        # 170 BPM bar (~1.41s), 5 consecutive 8th notes (~176ms apart): W-D-W-D-W.
        t0 = 10.0
        bar_dur = 1.412
        beat_notes = [
            (0.353, "W"),
            (0.529, "D"),
            (0.706, "W"),
            (0.882, "D"),
            (1.059, "W"),
        ]
        # 60 FPS samples (16.7ms step)
        samples: list[rv.HostSample] = []
        t = 0.0
        while t <= bar_dur:
            pose = "IDLE"
            score = 0.85
            mot = 4.0
            for idx, (nt, nk) in enumerate(beat_notes):
                next_nt = beat_notes[idx + 1][0] if idx + 1 < len(beat_notes) else bar_dur - 0.12
                if nt <= t < next_nt:
                    pose = nk
                    age = t - nt
                    score = 0.76 if age < 0.03 else 0.94
                    mot = 17.5 if age < 0.04 else 5.0
                    break
            samples.append(rv.HostSample(t=t0 + t, pose=pose, score=score, motion=mot, margin=0.25))
            t += 0.017

        notes = rv.parse_listen_notes(samples, t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["W", "D", "W", "D", "W"])
        for got, (exp_off, _) in zip(notes, beat_notes):
            self.assertAlmostEqual(got.offset, exp_off, delta=0.035)

    def test_fast_same_key_retrigger_followed_by_different_pose(self) -> None:
        # Hard pattern A-A-D at ~200ms spacing: the 2nd A is followed quickly by D (NOT IDLE).
        t0 = 20.0
        bar_dur = 1.60
        spec = [
            (0.05, "IDLE", 0.88, 4.0, 0.25),
            (0.20, "IDLE", 0.86, 4.2, 0.25),
            # 1st A at +0.40s
            (0.40, "A", 0.78, 18.0, 0.22),
            (0.42, "A", 0.90, 14.0, 0.30),
            (0.45, "A", 0.96, 6.2, 0.35),
            (0.48, "A", 0.96, 5.1, 0.35),
            (0.51, "A", 0.92, 5.8, 0.32),
            # Wind-up dip + snap for 2nd A around +0.58..0.60s
            (0.54, "A", 0.80, 9.2, 0.20),
            (0.57, "A", 0.71, 13.4, 0.15),
            (0.59, "A", 0.85, 16.5, 0.28),
            (0.62, "A", 0.93, 10.2, 0.33),
            (0.65, "A", 0.91, 6.4, 0.30),
            # Rapid switch to D at +0.76s (within old confirm_win if 2nd A triggered late)
            (0.76, "D", 0.79, 17.8, 0.22),
            (0.79, "D", 0.92, 13.0, 0.32),
            (0.83, "D", 0.95, 5.5, 0.35),
            (0.95, "IDLE", 0.82, 11.0, 0.20),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["A", "A", "D"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG", "POSE"])

    def test_exit_to_idle_and_hold_sway_produce_no_false_retrigger(self) -> None:
        # Single W followed by gentle hold sway (0.96 -> 0.87 -> 0.90) and exit-to-idle tail.
        t0 = 30.0
        bar_dur = 2.18
        spec = [
            (0.10, "IDLE", 0.88, 4.0, 0.25),
            (0.55, "W", 0.75, 18.0, 0.20),
            (0.58, "W", 0.91, 16.0, 0.32),
            (0.62, "W", 0.96, 5.2, 0.36),
            (0.68, "W", 0.95, 4.8, 0.35),
            # Gentle hold sway (motion spike ~11.2, shallow dip only -0.09, small rebound +0.03)
            (0.75, "W", 0.87, 11.2, 0.28),
            (0.79, "W", 0.90, 8.0, 0.30),
            (0.83, "W", 0.89, 6.0, 0.29),
            # Monotonically decaying exit into IDLE
            (1.05, "W", 0.74, 13.5, 0.16),
            (1.09, "W", 0.67, 14.2, 0.08),
            (1.13, "IDLE", 0.74, 12.0, 0.12),
            (1.18, "IDLE", 0.84, 7.0, 0.24),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_end_of_bar_monotone_decay_rejected(self) -> None:
        # Single A decaying into end-of-bar PLAY without ever rebounding.
        t0 = 40.0
        bar_dur = 2.18
        spec = [
            (0.55, "A", 0.78, 19.0, 0.24),
            (0.58, "A", 0.95, 7.0, 0.38),
            (0.80, "A", 0.96, 4.8, 0.40),
            (1.90, "A", 0.82, 8.5, 0.26),
            (1.94, "A", 0.73, 13.3, 0.18),
            (1.98, "A", 0.69, 15.3, 0.13),
            (2.02, "A", 0.66, 12.1, 0.10),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["A"])

    def test_slow_fps_single_crisp_peak_survives(self) -> None:
        # At ~22 FPS (45ms/frame), a fast 16th-note peak may only appear on 1 clean frame.
        t0 = 50.0
        bar_dur = 1.60
        spec = [
            (0.10, "IDLE", 0.88, 4.0, 0.25),
            (0.40, "W", 0.85, 16.0, 0.24),
            (0.445, "W", 0.93, 6.0, 0.30),
            # Fast single-frame D between W and A
            (0.56, "D", 0.84, 17.5, 0.22),
            (0.69, "A", 0.82, 18.0, 0.20),
            (0.735, "A", 0.94, 6.5, 0.32),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["W", "D", "A"])

    def test_27fps_rapid_same_key_repeat_with_prior_trough(self) -> None:
        # Reproduces Hard 8th-note (272ms) consecutive identical notes at ~27 FPS (37ms/frame),
        # where the wind-up dip occurs at j-1 (before min_retrig_gap) and the motion spike lands
        # on the snap frame j.
        t0 = 60.0
        bar_dur = 2.18
        spec = [
            (0.11, "IDLE", 0.88, 4.0, 0.25),
            (0.50, "IDLE", 0.86, 4.5, 0.25),
            # 1st W at +0.55s
            (0.55, "W", 0.76, 18.0, 0.20),
            (0.587, "W", 0.91, 17.5, 0.30),
            (0.624, "W", 0.95, 6.8, 0.35),   # single settled frame at +74ms!
            # Rapid wind-up dip at +111..+148ms (before min_retrig_gap = 152ms)
            (0.661, "W", 0.84, 9.0, 0.24),
            (0.698, "W", 0.74, 10.1, 0.16),  # dip trough at j-1!
            # Snap frame at +185ms (score already jumped back up to 0.88!)
            (0.735, "W", 0.88, 15.8, 0.28),
            (0.772, "W", 0.94, 8.2, 0.34),
            (0.809, "W", 0.93, 5.5, 0.33),
            # Followed quickly by D at +1.09s
            (1.09, "D", 0.82, 17.0, 0.25),
            (1.127, "D", 0.94, 7.0, 0.34),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["W", "W", "D"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG", "POSE"])

    def test_27fps_rapid_same_key_repeat_straddling_dip(self) -> None:
        # Even if 37ms sampling straddles the wind-up dip trough so score stays >=0.80,
        # a sharp snap impulse (>=12.5, prominence >=4.8) holding strong without IDLE triggers.
        t0 = 70.0
        bar_dur = 2.18
        spec = [
            (0.11, "IDLE", 0.88, 4.0, 0.25),
            (0.55, "A", 0.78, 19.0, 0.24),
            (0.587, "A", 0.93, 15.0, 0.34),
            (0.624, "A", 0.95, 6.2, 0.36),
            (0.661, "A", 0.91, 7.0, 0.32),
            # Trough fell between 0.698 and 0.735; 0.735 catches sharp snap impulse
            (0.698, "A", 0.86, 9.0, 0.27),
            (0.735, "A", 0.87, 13.8, 0.28),
            (0.772, "A", 0.94, 7.5, 0.34),
            (0.809, "A", 0.95, 5.2, 0.35),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["A", "A"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG"])

    def test_bar_start_carryover_pose_suppressed_without_clipping_early_note(self) -> None:
        # Host still holding previous PLAY bar's beat-3.5 pose D through +0.19s must NOT emit
        # a fake D@0.19, while a genuine beat-0.5 pose A@0.28s after returning to IDLE IS detected.
        t0 = 80.0
        bar_dur = 2.18
        spec = [
            (0.11, "D", 0.85, 6.5, 0.25),
            (0.15, "D", 0.80, 7.2, 0.20),
            (0.19, "D", 0.72, 10.5, 0.12),
            (0.23, "IDLE", 0.78, 11.0, 0.16),
            (0.28, "A", 0.79, 18.0, 0.22),
            (0.32, "A", 0.93, 12.0, 0.33),
            (0.36, "A", 0.96, 5.5, 0.36),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["A"])
        self.assertAlmostEqual(notes[0].offset, 0.28, delta=0.01)

    def test_idle_sway_low_confidence_flicker_does_not_emit_phantom_pose(self) -> None:
        # Reproduces Hard Round 11: during IDLE sway before D-W-D-W, W briefly edges out IDLE
        # at score ~0.60, margin ~0.02 for 3 frames without ever forming a real W pose.
        t0 = 90.0
        bar_dur = 2.19
        spec = [
            (0.45, "IDLE", 0.97, 6.0, 0.35),
            (0.76, "IDLE", 0.67, 7.6, 0.05),
            (0.79, "IDLE", 0.62, 8.3, 0.01),
            (0.83, "W", 0.60, 8.5, 0.017),
            (0.86, "W", 0.595, 7.1, 0.028),
            (0.90, "W", 0.584, 6.2, 0.011),
            (0.93, "IDLE", 0.584, 6.2, 0.003),
            (1.03, "IDLE", 0.70, 8.0, 0.10),
            (1.10, "D", 0.74, 15.9, 0.082),
            (1.14, "D", 0.90, 15.2, 0.28),
            (1.24, "D", 0.98, 5.5, 0.38),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["D"])
        self.assertAlmostEqual(notes[0].offset, 1.10, delta=0.02)

    def test_smooth_same_key_retrigger_with_slow_rebound_and_beat_aligned_trough(self) -> None:
        # Reproduces Hard Rounds 3/8/13: smooth A->A / D->D retrigger with moderate motion (~9.9)
        # and ~0.22s rebound from trough to peak; must trigger once near trough (not late peak)
        # and never double-fire while climbing out of the trough.
        t0 = 110.0
        bar_dur = 2.19
        spec = [
            (0.11, "IDLE", 0.88, 4.0, 0.25),
            (1.34, "IDLE", 0.62, 22.4, 0.05),
            # 1st A at +1.38s
            (1.38, "A", 0.63, 21.7, 0.07),
            (1.41, "A", 0.72, 21.7, 0.17),
            (1.48, "A", 0.76, 5.8, 0.23),
            (1.55, "A", 0.84, 5.4, 0.30),
            (1.62, "A", 0.916, 5.8, 0.37),
            # 2nd A wind-up dip (~9.96 motion, trough at +1.69s, full rebound by +1.93s)
            (1.65, "A", 0.811, 9.96, 0.27),
            (1.69, "A", 0.734, 9.41, 0.20),
            (1.72, "A", 0.753, 5.78, 0.22),
            (1.79, "A", 0.825, 6.64, 0.28),
            (1.86, "A", 0.926, 13.2, 0.39),  # climbing motion spike must NOT double-trigger!
            (1.93, "A", 0.973, 5.52, 0.43),
            (2.00, "A", 0.937, 4.80, 0.40),
        ]
        notes = rv.parse_listen_notes(_make_samples(spec, t0=t0), t0, t0 + bar_dur)
        self.assertEqual([n.key for n in notes], ["A", "A"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG"])
        # Timestamp must anchor near wind-up trough (~1.69s), NOT the late rebound peak (~1.93s).
        self.assertAlmostEqual(notes[1].offset, 1.69, delta=0.04)

    def test_fast_132bpm_deep_dip_three_frame_rebound_and_flat_trough_anchor(self) -> None:
        # Reproduces 132 BPM WADD tail: deep dip (~0.116) from 0.961 peak down to a flat bottom
        # (0.845268 -> 0.845254) followed by 3 monotonic rising frames peaking at 0.891 (+0.046 gain).
        spec = [
            (1.088, "IDLE", 0.870, 0.870, 14.3),
            (1.118, "IDLE", 0.629, 0.618, 69.7),
            (1.149, "IDLE", 0.609, 0.601, 59.0),
            (1.179, "D", 0.737, 0.723, 65.7),
            (1.209, "D", 0.860, 0.860, 57.7),
            (1.239, "D", 0.918, 0.918, 27.3),
            (1.269, "D", 0.961, 0.961, 19.0),
            (1.300, "D", 0.952, 0.952, 10.3),
            (1.330, "D", 0.880, 0.880, 27.0),
            (1.360, "D", 0.845268, 0.845268, 19.0),
            (1.390, "D", 0.845254, 0.845254, 27.33),
            (1.421, "D", 0.853, 0.853, 16.0),
            (1.451, "D", 0.878, 0.878, 17.0),
            (1.481, "D", 0.891, 0.891, 16.7),
            (1.511, "D", 0.887, 0.887, 15.0),
        ]
        notes = rv.parse_listen_notes(_make_local_samples(spec), 0.0, 1.814)
        self.assertEqual([n.key for n in notes], ["D", "D"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG"])
        self.assertAlmostEqual(notes[1].offset, 1.390, delta=0.015)

    def test_end_of_bar_tail_lookahead_recovers_late_retrigger(self) -> None:
        # Reproduces 132 BPM WDAA (`bar=1.783s`): 2nd A impulse at +1.632s only finishes its
        # 3rd rising rebound frame at +1.753s (inside the final `end_margin` 0.045s before `t_play`).
        spec = [
            (1.330, "IDLE", 0.694, 0.684, 69.7),
            (1.360, "IDLE", 0.643, 0.643, 66.7),
            (1.390, "A", 0.701, 0.683, 72.7),
            (1.421, "A", 0.715, 0.689, 16.0),
            (1.451, "A", 0.744, 0.709, 22.3),
            (1.481, "A", 0.784, 0.741, 18.0),
            (1.511, "A", 0.827, 0.776, 18.3),
            (1.541, "A", 0.891, 0.839, 24.0),
            (1.572, "A", 0.882, 0.826, 16.7),
            (1.602, "A", 0.834, 0.783, 18.3),
            (1.632, "A", 0.760, 0.715, 29.33),
            (1.662, "A", 0.754, 0.712, 19.7),
            (1.693, "A", 0.770, 0.723, 15.7),
            (1.723, "A", 0.797, 0.746, 14.3),
            (1.753, "A", 0.814, 0.762, 9.0),
        ]
        notes = rv.parse_listen_notes(_make_local_samples(spec), 0.0, 1.783)
        self.assertEqual([n.key for n in notes], ["A", "A"])
        self.assertEqual([n.kind for n in notes], ["POSE", "RETRIG"])
        self.assertAlmostEqual(notes[1].offset, 1.632, delta=0.025)


class TestRhythmSessionScheduler(unittest.TestCase):
    def test_initial_ts_and_fast_split_key_execution(self) -> None:
        # Deterministic virtual clock verifying:
        # 1. `initial_ts` anchors Round 1 `t_listen` cleanly (zero startup drift).
        # 2. Split `post_key_down` / `post_key_up` fires key-down right on scheduled target.
        # 3. Screencap is locked out while notes are queued during PLAY.
        clock = [100.0]
        key_events: list[tuple[str, int, float]] = []
        capture_times_in_play: list[float] = []

        class FakeJob:
            def __init__(self, succeeded: bool = True):
                self.succeeded = succeeded

            def wait(self):
                return self

        class FakeController:
            def post_key_down(self, vk: int):
                key_events.append(("down", vk, clock[0]))
                return FakeJob(True)

            def post_key_up(self, vk: int):
                key_events.append(("up", vk, clock[0]))
                return FakeJob(True)

        class FakeAdapter:
            capture_requires_foreground = False

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

        class FakeVision:
            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, frame):
                self.sample = frame["crop"]
                return np.zeros((198, 158, 3), dtype=np.uint8)

            def classify_host_crop_detail(self, crop):
                return self.sample["pose"], self.sample["score"], self.sample["margin"]

        # Schedule:
        # LISTEN: 100.00 .. 101.60 (bar = 1.60s), notes W@+0.40s and D@+0.60s
        # PLAY:   101.60 .. 103.20
        # NONE:   >= 103.20 (exits after 4.2s)
        def fake_capture():
            clock[0] += 0.016
            t = clock[0]
            if t < 101.60:
                off = t - 100.0
                if 0.40 <= off < 0.60:
                    crop = {"pose": "W", "score": 0.92, "margin": 0.30}
                elif 0.60 <= off < 0.90:
                    crop = {"pose": "D", "score": 0.93, "margin": 0.31}
                else:
                    crop = {"pose": "IDLE", "score": 0.88, "margin": 0.25}
                return {"phase": "LISTEN", "crop": crop}
            if t < 103.20:
                capture_times_in_play.append(t)
                return {"phase": "PLAY", "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}}
            return {"phase": None, "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}}

        def fake_sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        orig_motion = rv._compute_fps_invariant_motion
        rv._compute_fps_invariant_motion = lambda hist, ts, crop: 5.0
        try:
            res = rv.run_rhythm_session(
                FakeAdapter(),
                FakeController(),
                FakeVision(),
                capture_frame=fake_capture,
                sleep_fn=fake_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                initial_phase="LISTEN",
                initial_frame={"phase": "LISTEN", "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}},
                initial_ts=100.0,
                replay_bias=-0.015,
            )
        finally:
            rv._compute_fps_invariant_motion = orig_motion

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.notes_played, 2)
        downs = [(vk, ts) for kind, vk, ts in key_events if kind == "down"]
        ups = [(vk, ts) for kind, vk, ts in key_events if kind == "up"]
        self.assertEqual([vk for vk, _ in downs], [ord("W"), ord("D")])
        self.assertEqual([vk for vk, _ in ups], [ord("W"), ord("D")])
        # Verify hold duration is crisp (~22ms), NOT 65ms!
        for (_, t_d), (_, t_u) in zip(downs, ups):
            self.assertAlmostEqual(t_u - t_d, rv.RHYTHM_KEY_HOLD_SEC, delta=0.005)
        # Verify both notes fired with ~200ms spacing and zero screencap happened right before either note.
        self.assertAlmostEqual(downs[1][1] - downs[0][1], 0.20, delta=0.025)
        for _, t_d in downs:
            for cap_t in capture_times_in_play:
                self.assertFalse(0.0 < (t_d - cap_t) < rv.PLAY_CAPTURE_LOCKOUT_SEC)

    def test_slow_round1_truncation_calibration_unit_cases(self) -> None:
        # Positive: real 75 BPM (V1, V3-S4) and 85 BPM (V3-S3) Round 1 observations
        positive_cases = [
            ("V1 75 BPM", 2.817, [("W", 0.454), ("D", 1.212), ("D", 1.636), ("W", 2.060)], 0.402, 3.219),
            ("V3-S4 75 BPM", 2.847, [("W", 0.454), ("A", 1.272), ("A", 1.666), ("W", 2.060)], 0.382, 3.229),
            ("V3-S3 85 BPM", 2.514, [("W", 0.394), ("W", 1.090), ("D", 1.787), ("A", 2.211)], 0.359, 2.873),
            # Simulated +100ms entry polling lag on V1 (observed bar shrinks to 2.717s)
            ("V1 +100ms poll lag", 2.717, [("W", 0.354), ("D", 1.112), ("D", 1.536), ("W", 1.960)], 0.473, 3.190),
        ]
        for label, bar_dur, spec, exp_delta, exp_bar in positive_cases:
            with self.subTest(label=label):
                notes = [rv.RhythmNote(key=k, offset=off, kind="POSE") for k, off in spec]
                cal_notes, cal_bar = rv._calibrate_initial_listen_notes(notes, bar_dur)
                self.assertAlmostEqual(cal_bar, exp_bar, delta=0.015)
                self.assertAlmostEqual(cal_notes[0].offset - spec[0][1], exp_delta, delta=0.015)

        # Negative: fast songs, single-note bars, untruncated slow bars, and mixed 8th+16th patterns
        negative_cases = [
            ("Fast 132 BPM", 1.817, [("W", 0.485), ("A", 0.757), ("D", 1.151)]),
            ("Fast 124 BPM", 1.938, [("D", 0.757), ("A", 1.121), ("W", 1.514)]),
            ("Single note", 2.820, [("W", 0.450)]),
            ("Slow Beat-1 start", 3.200, [("W", 0.830), ("A", 1.630), ("D", 2.030), ("W", 2.430)]),
            ("Slow full 0.5+1.5+2.5", 3.200, [("W", 0.430), ("A", 1.230), ("D", 2.030)]),
            ("Mixed 8th+16th 3.20s", 3.200, [("W", 0.430), ("A", 1.430), ("D", 1.830)]),
            ("Mixed 8th+16th 2.80s", 2.800, [("W", 0.380), ("A", 1.255), ("D", 1.605)]),
        ]
        for label, bar_dur, spec in negative_cases:
            with self.subTest(label=label):
                notes = [rv.RhythmNote(key=k, offset=off, kind="POSE") for k, off in spec]
                cal_notes, cal_bar = rv._calibrate_initial_listen_notes(notes, bar_dur)
                self.assertEqual(cal_bar, bar_dur)
                self.assertEqual(cal_notes, notes)

    def _run_scheduler_scenario(
        self,
        *,
        initial_phase: str,
        listen_start: float,
        listen_end: float,
        play_end: float,
        note_windows: list[tuple[float, float, str]],
        capture_lag: float | None = None,
        charts: rc.ChartLibrary | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> tuple[rv.RhythmSessionResult, list[tuple[str, int, float]]]:
        clock = [100.0]
        key_events: list[tuple[str, int, float]] = []

        class FakeJob:
            def __init__(self, succeeded: bool = True):
                self.succeeded = succeeded

            def wait(self):
                return self

        class FakeController:
            def post_key_down(self, vk: int):
                key_events.append(("down", vk, clock[0]))
                return FakeJob(True)

            def post_key_up(self, vk: int):
                key_events.append(("up", vk, clock[0]))
                return FakeJob(True)

        class FakeAdapter:
            capture_requires_foreground = False

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

        class FakeVision:
            def __init__(self) -> None:
                self._idx = 0
                self.sample: dict[str, object] = {}

            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, frame):
                self._idx += 1
                self.sample = frame["crop"]
                return np.full((198, 158, 3), (self._idx * 7) % 256, dtype=np.uint8)

            def classify_host_crop_detail(self, crop):
                return self.sample["pose"], self.sample["score"], self.sample["margin"]

        def fake_capture():
            clock[0] += 0.016
            t = clock[0]
            if initial_phase == "PLAY" and t < listen_start:
                return {"phase": "PLAY", "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}}
            if listen_start <= t < listen_end:
                off = t - listen_start
                crop = {"pose": "IDLE", "score": 0.88, "margin": 0.25}
                for start_off, end_off, key in note_windows:
                    if start_off <= off < end_off:
                        crop = {"pose": key, "score": 0.93, "margin": 0.32}
                        break
                return {"phase": "LISTEN", "crop": crop}
            if listen_end <= t < play_end:
                return {"phase": "PLAY", "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}}
            return {"phase": None, "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25}}

        def fake_sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        orig_metrics = rv._compute_fps_invariant_motion_metrics
        rv._compute_fps_invariant_motion_metrics = lambda hist, ts, crop: (5.0, 12.0, True)
        try:
            init_frame = {
                "phase": initial_phase,
                "crop": {"pose": "IDLE", "score": 0.88, "margin": 0.25},
            }
            res = rv.run_rhythm_session(
                FakeAdapter(),
                FakeController(),
                FakeVision(),
                capture_frame=fake_capture,
                sleep_fn=fake_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                initial_phase=initial_phase,
                initial_frame=init_frame,
                initial_ts=100.0,
                replay_bias=-0.055,
                capture_lag=capture_lag,
                charts=charts,
                log_fn=log_fn,
            )
        finally:
            rv._compute_fps_invariant_motion_metrics = orig_metrics
        return res, key_events

    def test_slow_round1_scheduler_calibrates_keydown_and_bar_duration(self) -> None:
        # 75 BPM Round 1 truncated to 7/8 (bar_r1 = 2.80s, true bar = 3.20s):
        # true beats 1.0, 2.0, 2.5, 3.0 -> observed offsets 0.43, 1.23, 1.63, 2.03s.
        res, events = self._run_scheduler_scenario(
            initial_phase="LISTEN",
            listen_start=100.0,
            listen_end=102.80,
            play_end=106.00,
            note_windows=[
                (0.43, 0.70, "W"),
                (1.23, 1.50, "D"),
                (1.63, 1.90, "A"),
                (2.03, 2.30, "W"),
            ],
        )
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.notes_played, 4)
        self.assertAlmostEqual(res.avg_bar_sec, 3.20, delta=0.04)
        downs = [(vk, ts) for kind, vk, ts in events if kind == "down"]
        self.assertEqual([vk for vk, _ in downs], [ord("W"), ord("D"), ord("A"), ord("W")])
        # t_play is ~102.808, calibrated delta is +0.40s, replay_bias=-0.055s -> 1st key ~103.58s (NOT 103.18s)
        self.assertAlmostEqual(downs[0][1] - 102.808, 0.775, delta=0.03)
        self.assertAlmostEqual(downs[3][1] - 102.808, 2.375, delta=0.03)
        self.assertTrue(res.report.first_round_calibrated)

    def test_a_first_round_pressed_from_the_chart_is_not_calibrated(self) -> None:
        # The same truncated slow round 1, pressed from a chart plan: the plan gives the notes
        # and their grid, so neither the parsed notes nor the bar are calibrated, and the log
        # shows the poses as parsed.
        chart_notes = [rv.RhythmNote(offset=off, key=key, kind="CHART")
                       for off, key in ((0.83, "W"), (1.63, "D"), (2.03, "A"), (2.43, "W"))]
        logs: list[str] = []
        with mock.patch.object(rv._VisionChart, "plan_round", return_value=chart_notes):
            res, events = self._run_scheduler_scenario(
                initial_phase="LISTEN",
                listen_start=100.0,
                listen_end=102.80,
                play_end=106.00,
                note_windows=[(0.43, 0.70, "W"), (1.23, 1.50, "D"), (1.63, 1.90, "A"), (2.03, 2.30, "W")],
                charts=_LIBRARY,
                log_fn=logs.append,
            )
        self.assertEqual(res.notes_played, 4)
        self.assertFalse(res.report.first_round_calibrated)
        self.assertAlmostEqual(res.avg_bar_sec, 2.80, delta=0.04)
        line = next(text for text in logs if text.startswith("节奏挑战第 1 轮"))
        self.assertNotIn("首轮校准", line)
        first = re.search(r"\[W@(\d+\.\d+)", line)
        assert first is not None, line
        self.assertAlmostEqual(float(first.group(1)), 0.43, delta=0.05)
        downs = [ts for kind, _vk, ts in events if kind == "down"]
        self.assertAlmostEqual(downs[0] - 102.808, 0.83 - 0.055, delta=0.03)

    def test_replayed_poses_lead_by_the_capture_lag(self) -> None:
        # A live frame is older than its time stamp: every replayed pose is pressed that much
        # earlier, and nothing else about the round changes.
        downs: list[list[tuple[int, float]]] = []
        for lag in (None, 0.07):
            res, events = self._run_scheduler_scenario(
                initial_phase="LISTEN",
                listen_start=100.0,
                listen_end=102.80,
                play_end=106.00,
                note_windows=[(0.43, 0.70, "W"), (1.23, 1.50, "D"), (1.63, 1.90, "A"), (2.03, 2.30, "W")],
                capture_lag=lag,
            )
            self.assertEqual(res.notes_played, 4)
            downs.append([(vk, ts) for kind, vk, ts in events if kind == "down"])
        plain, early = downs
        self.assertEqual([vk for vk, _ in early], [vk for vk, _ in plain])
        for (_, t_plain), (_, t_early) in zip(plain, early):
            self.assertAlmostEqual(t_early, t_plain - 0.07, delta=0.002)

    def test_mid_song_play_entry_never_calibrates_first_observed_listen(self) -> None:
        # Entering mid-song on PLAY: subsequent LISTEN round has rounds == 0 when finishing,
        # yet must NOT be treated as a truncated countdown Round 1 even if offsets look shifted.
        res, events = self._run_scheduler_scenario(
            initial_phase="PLAY",
            listen_start=101.50,
            listen_end=104.30,
            play_end=107.10,
            note_windows=[
                (0.43, 0.70, "W"),
                (1.23, 1.50, "D"),
                (1.63, 1.90, "A"),
                (2.03, 2.30, "W"),
            ],
        )
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.notes_played, 4)
        self.assertAlmostEqual(res.avg_bar_sec, 2.80, delta=0.04)
        downs = [(vk, ts) for kind, vk, ts in events if kind == "down"]
        self.assertAlmostEqual(downs[0][1] - 104.31, 0.375, delta=0.04)


class _FakeJob:
    succeeded = True

    def wait(self):
        return self


class _FakeController:
    def __init__(self, clock: list[float]) -> None:
        self.clock = clock
        self.events: list[tuple[str, int, float]] = []

    def post_key_down(self, vk: int):
        self.events.append(("down", vk, self.clock[0]))
        return _FakeJob()

    def post_key_up(self, vk: int):
        self.events.append(("up", vk, self.clock[0]))
        return _FakeJob()

    def downs(self) -> list[tuple[int, float]]:
        return [(vk, t) for kind, vk, t in self.events if kind == "down"]


class _FakeAdapter:
    capture_requires_foreground = False

    def window_alive(self) -> bool:
        return True

    def foreground(self) -> bool:
        return True

    def capturable(self) -> bool:
        return True


class _NoVision:
    """Audio sessions never look at the screen."""

    def __getattr__(self, name: str):
        raise AssertionError(f"audio mode must not use vision ({name})")


def _no_capture():
    raise AssertionError("audio mode must not capture the screen")


class _FakeAudio:
    """A ``RhythmAudioSource`` whose beat clock follows a fixed phase schedule.

    ``schedule`` lists ``(end_time, phase)``; the phase is ``None`` after the last end.
    ``banner_phase`` advances the virtual clock like a frame capture would.
    """

    beat_period: float | None = None
    bar_period: float | None = None
    banner_delay: float | None = None
    phase_source: str | None = None
    count_in_beeps: int | None = None
    last_note_at: float | None = None
    chart_rejection = None
    known_charts: tuple = ()

    def __init__(
        self,
        clock: list[float],
        schedule: list[tuple[float, str]],
        notes: list[AudioNote] | None = None,
        *,
        active: bool = True,
        clock_offset: float | None = 0.0,
    ) -> None:
        self.clock = clock
        self.schedule = schedule
        self.notes = list(notes or [])
        self.active = active
        self.error: str | None = None
        self.clock_offset = clock_offset
        self.begun_at: list[float | None] = []
        self.begun_song: SongCard | None = None
        self.ended = 0
        self.phase_calls = 0

    def begin_session(self, initial_ts: float | None = None, initial_phase: str = "LISTEN",
                      song: SongCard | None = None) -> bool:
        self.begun_at.append(initial_ts)
        self.begun_phase = initial_phase
        self.begun_song = song
        return self.active

    def end_session(self) -> None:
        self.ended += 1

    def banner_phase(self, now: float) -> str | None:
        self.phase_calls += 1
        self.clock[0] += 0.016
        for end, phase in self.schedule:
            if self.clock[0] < end:
                return phase
        return None

    def chart_round(self, start: float, bar: float):
        return None

    def chart_keys(self, plan):
        return plan

    def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
        return list(self.notes)

    def round_notes(
        self, expected_listen: float, round_index: int, tol: float = 1.5, bar: float | None = None
    ) -> tuple[float, list[AudioNote]]:
        return 0.0, []

    stats: dict[str, object] = {}   # what ``diagnostics`` gives

    def diagnostics(self) -> dict[str, object]:
        return dict(self.stats)


def _virtual_sleep(clock: list[float]):
    def sleep(sec: float) -> bool:
        clock[0] += max(0.0, float(sec))
        return True

    return sleep


def _run_audio_session(
    clock: list[float],
    audio: _FakeAudio,
    *,
    controller: _FakeController | None = None,
    log_fn: Callable[[str], None] | None = None,
    song: SongCard | None = None,
    initial_ts: float = 100.0,
    adapter: _FakeAdapter | None = None,
    capture_lag: float | None = None,
) -> tuple[rv.RhythmSessionResult, _FakeController]:
    if controller is None:
        controller = _FakeController(clock)
    res = rv.run_rhythm_session(
        adapter if adapter is not None else _FakeAdapter(),
        controller,
        _NoVision(),
        capture_frame=_no_capture,
        sleep_fn=_virtual_sleep(clock),
        is_stopped=lambda: False,
        now_fn=lambda: clock[0],
        initial_phase="LISTEN",
        initial_frame={"phase": "LISTEN"},
        initial_ts=initial_ts,
        capture_lag=capture_lag,
        audio=audio,
        log_fn=log_fn,
        song=song,
    )
    return res, controller


class TestRhythmSessionAudioChart(unittest.TestCase):
    def test_audio_session_logs_banner_delay_once_and_press_timing_per_round(self) -> None:
        clock = [100.0]

        class RoundAudio(_FakeAudio):
            def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
                return [AudioNote(start + 0.4, "W", 0.90), AudioNote(start + 0.6, "D", 0.90)]

        class SlowController(_FakeController):
            def post_key_down(self, vk: int):
                job = super().post_key_down(vk)
                self.clock[0] += 0.004  # the key-down takes 4 ms to deliver
                return job

        audio = RoundAudio(
            clock,
            [(101.60, "LISTEN"), (103.20, "PLAY"), (104.80, "LISTEN"), (106.40, "PLAY")],
        )
        audio.banner_delay = 0.129
        logs: list[str] = []
        res, _ = _run_audio_session(clock, audio, controller=SlowController(clock), log_fn=logs.append)

        self.assertEqual(res.rounds, 2)
        self.assertEqual(res.notes_played, 4)
        self.assertEqual(
            [line for line in logs if "横幅" in line],
            ["节奏挑战：横幅比首个 whoosh 晚 129ms 识别（按键按音频时钟，不受影响）。"],
        )
        self.assertEqual(
            [line for line in logs if "次按键相对计划" in line],
            [
                "节奏挑战第 1 轮：2 次按键相对计划平均 +4ms，最晚 +4ms（发键平均 4ms）。",
                "节奏挑战第 2 轮：2 次按键相对计划平均 +4ms，最晚 +4ms（发键平均 4ms）。",
            ],
        )

    def test_audio_session_logs_how_the_clock_started_without_the_first_whoosh(self) -> None:
        for how, beeps, delay, line in (
            ("banner", None, None, "节奏挑战：首个 whoosh 被音乐盖住，相位钟从横幅起步，谱面网格按检出音符对齐。"),
            ("countdown", 2, 0.041,
             "节奏挑战：首个 whoosh 被音乐盖住，相位钟按 3-2-1 倒数（听到 2 声）起步，横幅晚 41ms 识别。"),
        ):
            with self.subTest(how=how):
                clock = [100.0]
                audio = _FakeAudio(
                    clock,
                    [(101.60, "LISTEN"), (103.20, "PLAY"), (104.80, "LISTEN"), (106.40, "PLAY")],
                )
                audio.phase_source = how
                audio.count_in_beeps = beeps
                audio.banner_delay = delay
                logs: list[str] = []
                _run_audio_session(clock, audio, log_fn=logs.append)
                self.assertEqual([entry for entry in logs if "相位钟" in entry or "横幅" in entry], [line])

    def test_a_wait_that_wakes_early_never_spins_at_the_bar_end(self) -> None:
        # A sleep can wake a little early. Short of the earliest bar end by less than the
        # wait resolves, the loop must poll the phase instead of waiting again: that wait
        # returns at once and would leave a simulated clock where it is.
        class LateAudio(_FakeAudio):
            def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
                return [AudioNote(start + 1.55, "W", 0.90)]   # past the earliest bar end

        clock = [100.0]
        checks = [0]

        def early_sleep(sec: float) -> bool:
            clock[0] += sec - 0.001 if sec > 0.002 else sec
            return True

        def stopped() -> bool:
            checks[0] += 1
            return checks[0] > 100_000

        res = rv.run_rhythm_session(
            _FakeAdapter(),
            _FakeController(clock),
            _NoVision(),
            capture_frame=_no_capture,
            sleep_fn=early_sleep,
            is_stopped=stopped,
            now_fn=lambda: clock[0],
            initial_phase="LISTEN",
            initial_ts=100.0,
            audio=LateAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")]),
        )
        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.notes_played, 1)

    def test_late_audio_notes_are_appended_while_play_runs(self) -> None:
        clock = [100.0]

        class LateAudio(_FakeAudio):
            lookups = 0

            def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
                # The last LISTEN note resolves after PLAY starts: the session must
                # append it while the bar runs instead of freezing the first chart.
                self.lookups += 1
                notes = [AudioNote(100.4, "W", 0.90)]
                if self.lookups >= 2:
                    notes.append(AudioNote(100.6, "D", 0.90))
                return notes

        audio = LateAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")])
        res, controller = _run_audio_session(clock, audio)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.notes_played, 2)
        downs = controller.downs()
        self.assertEqual([vk for vk, _ in downs], [ord("W"), ord("D")])
        self.assertAlmostEqual(downs[0][1], 101.60 + 0.40 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertAlmostEqual(downs[1][1], 101.60 + 0.60 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertEqual(audio.begun_at, [100.0])
        self.assertEqual(audio.ended, 1)

    def test_notes_found_after_play_starts_keep_the_round_timing(self) -> None:
        # Nothing was detected yet when PLAY started, and the banner was seen 130 ms after
        # the whoosh: the note found later counts from the same LISTEN start and bar
        # correction as the round's other notes, not from the whoosh plus that correction.
        clock = [100.13]

        class LateAudio(_FakeAudio):
            def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
                return [AudioNote(100.5, "A", 0.90)] if self.clock[0] >= 101.70 else []

            def round_notes(
                self, expected_listen: float, round_index: int, tol: float = 1.5, bar: float | None = None
            ) -> tuple[float, list[AudioNote]]:
                return 100.0, [AudioNote(100.5, "A", 0.90)]

        audio = LateAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")])
        audio.bar_period = 1.6
        res, controller = _run_audio_session(clock, audio, initial_ts=100.13)

        downs = controller.downs()
        self.assertEqual([vk for vk, _ in downs], [ord("A")])
        self.assertAlmostEqual(downs[0][1], 100.5 + 1.6 + rv.AUDIO_REPLAY_BIAS, delta=0.01)
        self.assertEqual(res.notes_played, 1)

    def test_an_audio_note_found_after_its_press_time_is_skipped(self) -> None:
        # Pressed late, it would land in the window of the next note.
        clock = [100.0]

        class LateAudio(_FakeAudio):
            def notes_for_session(self, start: float, bar: float) -> list[AudioNote]:
                notes = [AudioNote(100.9, "W", 0.90)]
                if self.clock[0] >= 101.75:   # its press time was 100.0 + 1.6 + bias
                    notes.insert(0, AudioNote(100.0, "A", 0.90))
                return notes

        res, controller = _run_audio_session(clock, LateAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")]))

        self.assertEqual([vk for vk, _ in controller.downs()], [ord("W")])
        self.assertEqual(res.notes_played, 1)


class TestBarOutlierFilter(unittest.TestCase):
    def test_the_audio_bar_rejects_a_failed_bar(self) -> None:
        value, corrected = rv.sanitize_bar_duration(8.39, [2.80, 2.80], 2.836)
        self.assertTrue(corrected)
        self.assertAlmostEqual(value, 2.836, delta=1e-6)

    def test_normal_bar_is_kept(self) -> None:
        value, corrected = rv.sanitize_bar_duration(2.82, [2.80, 2.80], 2.836)
        self.assertFalse(corrected)
        self.assertAlmostEqual(value, 2.82)

    def test_measured_median_without_the_audio_bar(self) -> None:
        value, corrected = rv.sanitize_bar_duration(8.39, [2.80, 2.82, 2.80])
        self.assertTrue(corrected)
        self.assertAlmostEqual(value, 2.80)

    def test_too_few_measured_bars_check_nothing(self) -> None:
        # The first bar was measured short (its banner seen 0.6 s late): until three
        # intervals are in, none is a reference.
        for measured in ([], [1.34], [1.34, 1.94]):
            with self.subTest(measured=measured):
                self.assertEqual(rv.sanitize_bar_duration(1.94, measured), (1.94, False))

    def test_one_skewed_bar_does_not_become_the_reference(self) -> None:
        self.assertEqual(rv.sanitize_bar_duration(1.94, [1.34, 1.94, 1.94]), (1.94, False))
        # Nor do two failed bars among the last five.
        self.assertEqual(rv.sanitize_bar_duration(1.94, [1.94, 5.8, 1.94, 3.9, 1.94]), (1.94, False))


class TestRhythmSessionAudioOnly(unittest.TestCase):
    def test_audio_mode_does_not_use_vision_or_capture(self) -> None:
        clock = [100.0]
        audio = _FakeAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")])
        res, controller = _run_audio_session(clock, audio)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.notes_played, 0)
        self.assertEqual(controller.events, [])

    def test_the_audio_session_ends_when_the_session_raises(self) -> None:
        # The resident loop's pause raises once the game window is gone, and on a stop:
        # the audio session ends all the same, and the error goes on to the caller.
        for error in (GameWindowClosed("game window closed"), TaskStopped("stopped")):
            with self.subTest(error=type(error).__name__):
                clock = [100.0]
                audio = _FakeAudio(clock, [(101.60, "LISTEN"), (103.20, "PLAY")])

                def pause(sec: float, error: Exception = error) -> bool:
                    raise error

                with self.assertRaises(type(error)):
                    rv.run_rhythm_session(
                        _FakeAdapter(), _FakeController(clock), _NoVision(),
                        capture_frame=_no_capture, sleep_fn=pause, is_stopped=lambda: False,
                        now_fn=lambda: clock[0], initial_phase="LISTEN", initial_ts=100.0, audio=audio,
                    )
                self.assertEqual(audio.begun_at, [100.0])
                self.assertEqual(audio.ended, 1)

    def test_audio_listen_sleeps_on_the_real_clock(self) -> None:
        # No frame to catch in audio mode: the LISTEN poll sleeps between phase reads
        # instead of spinning out the precision wait the vision bars need.
        class ListenAudio(_FakeAudio):
            def banner_phase(self, now: float) -> str | None:
                self.phase_calls += 1
                return "LISTEN"

        audio = ListenAudio([0.0], [])
        polls = iter(range(12))
        waits: list[float] = []

        def pause(sec: float) -> bool:
            waits.append(sec)
            return True

        with mock.patch.object(rv, "_precision_wait", side_effect=AssertionError("spun")) as spin:
            res = rv.run_rhythm_session(
                _FakeAdapter(), _FakeController([0.0]), _NoVision(),
                capture_frame=_no_capture, sleep_fn=pause, is_stopped=lambda: next(polls, None) is None,
                now_fn=rv.wall_time.perf_counter, initial_phase="LISTEN", audio=audio,
            )
        self.assertEqual(res.outcome, "stopped")
        spin.assert_not_called()
        self.assertGreaterEqual(audio.phase_calls, 10)
        self.assertTrue(waits)
        self.assertTrue(all(0.002 < w <= 0.015 for w in waits), waits)

    def test_audio_mode_ends_when_the_phase_clock_stops(self) -> None:
        clock = [100.0]
        res, _ = _run_audio_session(clock, _FakeAudio(clock, []))

        self.assertEqual(res.outcome, "completed")
        # Without a phase the no-banner timeout must end the session, not poll forever.
        self.assertLess(clock[0], 105.0)

    def test_a_failing_phase_clock_ends_the_session_like_no_phase(self) -> None:
        class BrokenAudio(_FakeAudio):
            def banner_phase(self, now: float) -> str | None:
                self.clock[0] += 0.016
                raise RuntimeError("broken")

        clock = [100.0]
        logs: list[str] = []
        res, controller = _run_audio_session(clock, BrokenAudio(clock, []), log_fn=logs.append)

        self.assertEqual(res.outcome, "completed")
        self.assertLess(clock[0], 105.0)
        self.assertEqual(controller.events, [])
        self.assertEqual(sum("相位钟出错" in line for line in logs), 1, logs)
        self.assertTrue(res.report.phase_error)
        self.assertEqual(res.report.end, "no_phase")
        self.assertEqual(res.report.failures(res.outcome, res.rounds), ["phase_error", "no_rounds"])

    def test_audio_chart_schedules_clicks_with_canonical_bar(self) -> None:
        clock = [100.0]
        audio = _FakeAudio(clock, [(102.0, "LISTEN"), (104.6, "PLAY")], [AudioNote(100.5, "A", 0.9)])
        audio.bar_period = 2.2  # whoosh-fitted bar; the measured phase bar is 2.0
        res, controller = _run_audio_session(clock, audio)

        downs = controller.downs()
        self.assertEqual([vk for vk, _ in downs], [ord("A")])
        self.assertAlmostEqual(downs[0][1], 100.0 + 2.2 + 0.5 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertEqual(res.notes_played, 1)

    def test_a_half_beat_count_in_checks_bars_against_the_audio_bar(self) -> None:
        # The slow songs count in on half beats: four beeps make half a bar. The bar check
        # must use the session's bar, or every round would move half a bar.
        clock = [100.0]
        audio = _FakeAudio(clock, [(102.82, "LISTEN"), (105.65, "PLAY"), (108.47, "LISTEN"), (111.29, "PLAY")])
        audio.beat_period = 0.3529
        audio.bar_period = 2.8233
        logs: list[str] = []
        res, _ = _run_audio_session(clock, audio, log_fn=logs.append)

        self.assertEqual(res.rounds, 2)
        self.assertFalse([line for line in logs if "小节间隔异常" in line], logs)
        self.assertAlmostEqual(res.avg_bar_sec, 2.82, delta=0.03)


class TestRhythmSessionVisionBars(unittest.TestCase):
    def test_a_first_bar_measured_short_leaves_the_later_bars_alone(self) -> None:
        # Audio off, 1.94 s bars. The first LISTEN banner is seen 0.6 s late, so the first
        # interval measures 1.34 s; the later rounds keep the bars they measure.
        bar = 1.94
        clock = [100.6]
        idle = {"pose": "IDLE", "score": 0.88, "margin": 0.25}

        class PoseVision:
            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, frame):
                self.sample = frame["crop"]
                return np.zeros((198, 158, 3), dtype=np.uint8)

            def classify_host_crop_detail(self, crop):
                return self.sample["pose"], self.sample["score"], self.sample["margin"]

        def capture():
            clock[0] += 0.016
            k, off = divmod(clock[0] - 100.0, bar)
            if k >= 8:
                return {"phase": None, "crop": idle}
            if k % 2 == 1:
                return {"phase": "PLAY", "crop": idle}
            if 0.80 <= off < 1.00:
                return {"phase": "LISTEN", "crop": {"pose": "W", "score": 0.92, "margin": 0.30}}
            return {"phase": "LISTEN", "crop": idle}

        logs: list[str] = []
        with mock.patch.object(rv, "_compute_fps_invariant_motion", lambda hist, ts, crop: 5.0):
            res = rv.run_rhythm_session(
                _FakeAdapter(),
                _FakeController(clock),
                PoseVision(),
                capture_frame=capture,
                sleep_fn=_virtual_sleep(clock),
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                initial_phase="LISTEN",
                initial_frame={"phase": "LISTEN", "crop": idle},
                initial_ts=100.6,
                log_fn=logs.append,
            )

        bars = [float(m) for m in re.findall(r"视觉识别到 \S+（小节 ([0-9.]+)s", "\n".join(logs))]
        self.assertEqual(res.rounds, 4)
        self.assertFalse([line for line in logs if "小节间隔异常" in line], logs)
        self.assertEqual(len(bars), 4, logs)
        self.assertAlmostEqual(bars[0], 1.34, delta=0.03)
        for measured in bars[1:]:
            self.assertAlmostEqual(measured, bar, delta=0.03)


_CHART = rc.load_library().charts[2]   # 03 星空漫游指北·困难, 13 rounds
_ROUND = [(101.60, "LISTEN"), (103.20, "PLAY")]


def _plan(notes: list[tuple[float, str]], *, listen: float = 100.0, bar: float = 1.6,
          classes: str = "XYZXYZ", provisional: bool = False) -> RoundPlan:
    """A locked chart plan for the round that starts at ``listen``: ``(slot, key)`` notes."""
    return RoundPlan(
        chart=_CHART, chart_round=4, tracker_round=4, listen=listen, bar=bar,
        notes=[PlanNote(slot, cls, listen + (slot + rc.SLOT_OFFSET) * bar / 16, key, heard=True)
               for (slot, key), cls in zip(notes, classes)],
        locked=True, provisional=provisional, lead=12.0, misses=0, extras=0, candidates=1,
    )


class _ChartAudio(_FakeAudio):
    """A fake audio source whose ``chart_round`` hands out ``plans`` in turn (then None)."""

    def __init__(self, clock: list[float], schedule: list[tuple[float, str]],
                 plans: list[RoundPlan | None], notes: list[AudioNote] | None = None) -> None:
        super().__init__(clock, schedule, notes)
        self.plans = list(plans)
        self.asked: list[float] = []
        self.key_calls = 0

    def chart_round(self, start: float, bar: float):
        self.asked.append(self.clock[0])
        return self.plans.pop(0) if self.plans else None

    def chart_keys(self, plan):
        self.key_calls += 1
        return plan


class TestRhythmSessionChart(unittest.TestCase):
    """Audio sessions replay the pre-encoded chart's plan when it has one."""

    def test_a_chart_plan_presses_every_note_on_its_grid(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [_plan([(0, "A"), (4, "W")])])
        logs: list[str] = []
        res, controller = _run_audio_session(clock, audio, log_fn=logs.append)

        downs = controller.downs()
        self.assertEqual([vk for vk, _ in downs], [ord("A"), ord("W")])
        self.assertAlmostEqual(downs[0][1], 100.4 + 1.6 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertAlmostEqual(downs[1][1], 100.8 + 1.6 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertEqual(res.notes_played, 2)
        self.assertFalse([line for line in logs if "音频识别到" in line])
        lines = [line for line in logs if line.startswith("节奏挑战第 1 轮：")]
        self.assertEqual(len(lines), 1)
        self.assertIn("谱面 03 星空漫游指北·困难 R05/13，已锁定，网格校正 +0ms，方向 AW（谱型 XY）", lines[0])
        self.assertIn("2 次按键相对计划", lines[0])

    def test_the_capture_lag_leaves_audio_presses_alone(self) -> None:
        # Audio presses are timed by the audio blocks: only vision presses lead by the lag.
        downs = []
        for lag in (0.0, 0.07):
            clock = [100.0]
            audio = _ChartAudio(clock, _ROUND, [_plan([(0, "A"), (4, "W")])])
            _res, controller = _run_audio_session(clock, audio, capture_lag=lag)
            downs.append(controller.downs())
        self.assertEqual(len(downs[0]), 2)
        self.assertEqual(downs[1], downs[0])

    def test_an_unlocked_plan_logs_a_grid_off_the_sessions_start(self) -> None:
        # The first round's grid can sit off the LISTEN start the session gave (the
        # banner's, or a start the opening notes moved): the log says by how much.
        plan = _plan([(0, "A"), (4, "W")], classes="XY")
        plan.locked = False
        plan.lead = float("inf")
        plan.correction = -0.392
        self.assertIn("R05/13，领先 ∞，网格校正 -392ms，方向 AW（谱型 XY）", rv._chart_round_text(plan))
        plan.correction = -0.01
        self.assertNotIn("网格校正", rv._chart_round_text(plan))

    def test_a_provisional_plan_is_asked_again_before_the_first_press(self) -> None:
        clock = [100.0]
        first = _plan([(0, "A"), (4, "W")], provisional=True)
        second = _plan([(2, "D"), (6, "D")], classes="XX")
        audio = _ChartAudio(clock, _ROUND, [first, second])
        _, controller = _run_audio_session(clock, audio)

        downs = controller.downs()
        self.assertEqual([vk for vk, _ in downs], [ord("D"), ord("D")])
        self.assertAlmostEqual(downs[0][1], 100.6 + 1.6 + rv.AUDIO_REPLAY_BIAS, delta=0.03)
        self.assertEqual(len(audio.asked), 2)
        self.assertLess(audio.asked[1], 100.4 + 1.6 + rv.AUDIO_REPLAY_BIAS)

    def test_a_plan_that_stops_fitting_falls_back_to_the_detections(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(
            clock, _ROUND, [_plan([(0, "A"), (4, "W")], provisional=True), None], [AudioNote(100.5, "D", 0.9)]
        )
        audio.chart_rejection = Rejection("03 星空漫游指北·困难 R05/13", (0.0, 4.0), "misses", 0.0, 2, 0)
        logs: list[str] = []
        _, controller = _run_audio_session(clock, audio, log_fn=logs.append)

        self.assertEqual([vk for vk, _ in controller.downs()], [ord("D")])
        self.assertTrue(
            any("不再成立" in line and "有 2 个音符没听到" in line and "改按检出音符 D" in line for line in logs),
            logs,
        )

    def test_each_press_takes_the_keys_heard_up_to_it(self) -> None:
        class KeyAudio(_ChartAudio):
            def chart_keys(self, plan):
                self.key_calls += 1
                if self.key_calls == 2:   # just before the second press
                    for note in plan.notes:
                        note.key = "D"
                return plan

        clock = [100.0]
        audio = KeyAudio(clock, _ROUND, [_plan([(0, "A"), (4, "W")])])
        _, controller = _run_audio_session(clock, audio)

        self.assertEqual([vk for vk, _ in controller.downs()], [ord("A"), ord("D")])
        self.assertEqual(audio.key_calls, 2)

    def test_each_press_takes_the_keys_of_the_plan_chart_keys_gives(self) -> None:
        # The source may give a new plan rather than change the one it was asked about.
        class CopyAudio(_ChartAudio):
            def chart_keys(self, plan):
                self.key_calls += 1
                fresh = copy.deepcopy(plan)
                if self.key_calls == 2:   # just before the second press
                    for note in fresh.notes:
                        note.key = "D"
                return fresh

        clock = [100.0]
        audio = CopyAudio(clock, _ROUND, [_plan([(0, "A"), (4, "W")])])
        _, controller = _run_audio_session(clock, audio)

        self.assertEqual([vk for vk, _ in controller.downs()], [ord("A"), ord("D")])
        self.assertEqual(audio.key_calls, 2)

    def test_late_chart_notes_are_skipped(self) -> None:
        clock = [100.0]
        # The first note's press (100.87 s) is already over when PLAY starts at 101.6 s.
        audio = _ChartAudio(clock, _ROUND, [_plan([(0, "A"), (11, "W")], listen=99.0)])
        res, controller = _run_audio_session(clock, audio)

        self.assertEqual([vk for vk, _ in controller.downs()], [ord("W")])
        self.assertEqual(res.notes_played, 1)

    def test_a_round_without_a_chart_plan_says_why(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [None], [AudioNote(100.5, "A", 0.9)])
        audio.chart_rejection = Rejection("03 星空漫游指北·困难 R05/13", (0.0,), "lead", 1.2, 0, 0)
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append)

        line = next(line for line in logs if "音频识别到" in line)
        self.assertIn("未用谱面：03 星空漫游指北·困难 R05/13 领先 1.2 不够", line)

    def test_the_end_phase_completes_the_session(self) -> None:
        clock = [100.0]
        audio = _FakeAudio(clock, _ROUND + [(200.0, "END")])
        res, _ = _run_audio_session(clock, audio)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.rounds, 1)
        self.assertLess(clock[0], 103.5)

    def test_notes_hold_the_session_open_until_the_first_phase(self) -> None:
        class StartingAudio(_FakeAudio):
            @property
            def last_note_at(self) -> float | None:
                return self.clock[0] - 0.5   # the song is on, its first whooshes masked

        clock = [100.0]
        audio = StartingAudio(clock, [(106.0, None), (107.6, "LISTEN"), (109.2, "PLAY")])
        res, _ = _run_audio_session(clock, audio)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(res.rounds, 1)

    def test_notes_hold_the_session_open_for_a_limited_time(self) -> None:
        class NoisyAudio(_FakeAudio):
            @property
            def last_note_at(self) -> float | None:
                return self.clock[0] - 0.5

        clock = [100.0]
        res, _ = _run_audio_session(clock, NoisyAudio(clock, []))

        self.assertEqual(res.outcome, "completed")
        self.assertGreater(clock[0], 100.0 + 19.5)
        self.assertLess(clock[0], 100.0 + 21.0)


class TestRhythmSessionSongCard(unittest.TestCase):
    """The song card goes to the audio source, and the log says what the session aligns to."""

    CARD = SongCard(numbers=(21,), song="走一起去派对", level="hard", seen_at=70.0,
                    keep_until=300.0, text="走一起去派对 困难节奏")

    def test_the_card_goes_to_the_audio_source(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [None])
        audio.known_charts = ("chart 21",)
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append, song=self.CARD)

        self.assertIs(audio.begun_song, self.CARD)
        self.assertIn("节奏挑战：本场曲目「走一起去派对·困难」，只按这张谱面对齐。", logs)
        self.assertFalse([line for line in logs if "改按全部谱面识别" in line])

    def test_a_card_without_its_level_aligns_to_the_songs_charts(self) -> None:
        clock = [100.0]
        card = SongCard(numbers=(19, 20, 21), song="走一起去派对", level=None, seen_at=70.0,
                        keep_until=300.0, text="走一起去派对")
        audio = _ChartAudio(clock, _ROUND, [None])
        audio.known_charts = ("chart 19", "chart 20", "chart 21")
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append, song=card)

        self.assertIn("节奏挑战：本场曲目「走一起去派对·难度未读出」，只按这首歌的谱面对齐。", logs)

    def test_a_card_the_charts_cannot_use_is_said(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [None])
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append, song=self.CARD)

        self.assertTrue(any("本场曲目「走一起去派对·困难」" in line and "按全部谱面识别" in line for line in logs), logs)

    def test_dropped_card_charts_are_said_once(self) -> None:
        class DroppingAudio(_ChartAudio):
            def chart_round(self, start: float, bar: float):
                self.known_charts = ()   # the tracker gave up on the card's charts
                return super().chart_round(start, bar)

        clock = [100.0]
        audio = DroppingAudio(clock, _ROUND, [None, None])
        audio.known_charts = ("chart 21",)
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append, song=self.CARD)

        self.assertEqual(sum("改按全部谱面识别" in line for line in logs), 1, logs)

    def test_no_card_says_nothing(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [None])
        logs: list[str] = []
        _run_audio_session(clock, audio, log_fn=logs.append)

        self.assertIsNone(audio.begun_song)
        self.assertFalse([line for line in logs if "本场曲目" in line])


class TestRhythmSessionAudioFallback(unittest.TestCase):
    """A session whose audio cannot start runs on vision like a session without audio."""

    def _run_vision_round(self, audio: _FakeAudio, clock: list[float]) -> tuple[rv.RhythmSessionResult, list[int], list[str]]:
        class PoseVision:
            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, frame):
                self.sample = frame["crop"]
                return np.zeros((198, 158, 3), dtype=np.uint8)

            def classify_host_crop_detail(self, crop):
                return self.sample["pose"], self.sample["score"], self.sample["margin"]

        idle = {"pose": "IDLE", "score": 0.88, "margin": 0.25}

        def capture():
            clock[0] += 0.016
            off = clock[0] - 100.0
            if off < 1.60:
                if 0.40 <= off < 0.60:
                    return {"phase": "LISTEN", "crop": {"pose": "W", "score": 0.92, "margin": 0.30}}
                if 0.60 <= off < 0.90:
                    return {"phase": "LISTEN", "crop": {"pose": "D", "score": 0.93, "margin": 0.31}}
                return {"phase": "LISTEN", "crop": idle}
            if off < 3.20:
                return {"phase": "PLAY", "crop": idle}
            return {"phase": None, "crop": idle}

        controller = _FakeController(clock)
        logs: list[str] = []
        with mock.patch.object(rv, "_compute_fps_invariant_motion", lambda hist, ts, crop: 5.0):
            res = rv.run_rhythm_session(
                _FakeAdapter(),
                controller,
                PoseVision(),
                capture_frame=capture,
                sleep_fn=_virtual_sleep(clock),
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                initial_phase="LISTEN",
                initial_frame={"phase": "LISTEN", "crop": idle},
                initial_ts=100.0,
                audio=audio,
                log_fn=logs.append,
            )
        return res, [vk for vk, _ in controller.downs()], logs

    def test_unavailable_audio_runs_the_session_on_vision(self) -> None:
        clock = [100.0]
        audio = _FakeAudio(clock, [], active=False)
        audio.error = "device removed"
        res, keys, logs = self._run_vision_round(audio, clock)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(keys, [ord("W"), ord("D")])
        self.assertEqual(audio.phase_calls, 0)
        self.assertIn("节奏挑战：音频采集暂不可用（device removed），本次使用视觉识别。", logs)
        self.assertTrue(any("视觉识别到 WD" in line for line in logs))

    def test_the_report_says_why_audio_did_not_run(self) -> None:
        for stats, want in (({"error": "silent"}, "silent"), ({"error": "capture"}, "capture"), ({}, "unavailable")):
            with self.subTest(want=want):
                clock = [100.0]
                audio = _FakeAudio(clock, [], active=False)
                audio.stats = stats
                res, _, _ = self._run_vision_round(audio, clock)

                report = res.report
                self.assertEqual(report.mode, "vision")
                self.assertEqual(report.audio_fallback, want)
                self.assertEqual(report.end, "no_banner")
                self.assertEqual(report.failures(res.outcome, res.rounds), ["audio_fallback"])

    def test_a_vision_session_reports_how_fast_it_sampled(self) -> None:
        clock = [100.0]
        res, keys, _ = self._run_vision_round(None, clock)

        report = res.report
        self.assertEqual(keys, [ord("W"), ord("D")])
        self.assertEqual((report.mode, report.entry, report.end), ("vision", "LISTEN", "no_banner"))
        self.assertIsNone(report.audio_fallback)
        self.assertEqual(len(report.fps), 1)
        self.assertGreater(report.fps[0], 50.0)    # a frame every 16 ms
        self.assertEqual(report.presses, 2)
        self.assertIsNone(report.event(outcome=res.outcome, rounds=res.rounds, notes_played=res.notes_played,
                                       avg_bar_sec=res.avg_bar_sec, duration_s=4.0))

    def test_failed_audio_start_runs_the_session_on_vision(self) -> None:
        clock = [100.0]

        class BrokenAudio(_FakeAudio):
            def begin_session(self, initial_ts: float | None = None, initial_phase: str = "LISTEN",
                              song: SongCard | None = None) -> bool:
                raise RuntimeError("device lost")

        audio = BrokenAudio(clock, [])
        res, keys, logs = self._run_vision_round(audio, clock)

        self.assertEqual(res.outcome, "completed")
        self.assertEqual(keys, [ord("W"), ord("D")])
        self.assertEqual(audio.phase_calls, 0)
        self.assertIn("节奏挑战：音频采集启动失败（device lost），本次使用视觉识别。", logs)
        self.assertEqual(res.report.audio_fallback, "error")
        self.assertEqual(res.report.mode, "vision")


class TestRhythmSessionReport(unittest.TestCase):
    """An audio session fills its failure report (``rhythm_report``), logging or not."""

    def test_a_chart_session_reports_its_rounds_presses_and_audio(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND + [(200.0, "END")], [_plan([(0, "A"), (4, "W")])])
        audio.stats = {"charts": True, "source": "process", "error": None, "feed_ms_p50": 1.5, "lost_blocks": 0}
        res, _ = _run_audio_session(clock, audio)

        report = res.report
        self.assertEqual((report.mode, report.entry, report.end), ("audio", "LISTEN", "chart_end"))
        self.assertTrue(report.charts)
        self.assertEqual((report.chart_rounds, report.detected_rounds), (1, 0))
        self.assertEqual((report.lock_round, report.locked_chart), (1, 3))
        self.assertEqual(report.presses, 2)
        self.assertEqual(report.audio_stats, {"source": "process", "feed_ms_p50": 1.5, "lost_blocks": 0})
        self.assertEqual(report.card, "none")
        self.assertIsNone(report.event(outcome=res.outcome, rounds=res.rounds, notes_played=res.notes_played,
                                       avg_bar_sec=res.avg_bar_sec, duration_s=4.0))

    def test_a_round_without_a_chart_plan_reports_why(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [None], [AudioNote(100.5, "A", 0.9)])
        audio.chart_rejection = Rejection("03 星空漫游指北·困难 R05/13", (0.0,), "lead", 1.2, 0, 0)
        res, _ = _run_audio_session(clock, audio)

        report = res.report
        self.assertEqual((report.chart_rounds, report.detected_rounds), (0, 1))
        self.assertEqual(dict(report.rejections), {"lead": 1})
        self.assertEqual((report.empty_rounds, report.end), (0, "no_phase"))

    def test_a_dropped_plan_reports_a_detected_round(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(
            clock, _ROUND, [_plan([(0, "A"), (4, "W")], provisional=True), None], [AudioNote(100.5, "D", 0.9)]
        )
        audio.chart_rejection = Rejection("03 星空漫游指北·困难 R05/13", (0.0, 4.0), "misses", 0.0, 2, 0)
        res, _ = _run_audio_session(clock, audio)

        report = res.report
        self.assertEqual(report.dropped_plans, 1)
        self.assertEqual((report.chart_rounds, report.detected_rounds), (0, 1))
        self.assertEqual(dict(report.rejections), {"misses": 1})
        self.assertIn("dropped_plan", report.failures(res.outcome, res.rounds))

    def test_a_round_with_nothing_to_press_is_reported(self) -> None:
        clock = [100.0]
        res, _ = _run_audio_session(clock, _FakeAudio(clock, _ROUND))
        self.assertEqual((res.rounds, res.report.empty_rounds), (1, 1))

    def test_late_chart_notes_are_reported(self) -> None:
        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [_plan([(0, "A"), (11, "W")], listen=99.0)])
        res, _ = _run_audio_session(clock, audio)
        self.assertEqual(res.report.late_skips, 1)

    def test_presses_that_cannot_be_sent_are_reported(self) -> None:
        class Background(_FakeAdapter):
            capture_requires_foreground = True

            def foreground(self) -> bool:
                return False

        clock = [100.0]
        audio = _ChartAudio(clock, _ROUND, [_plan([(0, "A"), (4, "W")])])
        res, controller = _run_audio_session(clock, audio, adapter=Background())

        self.assertEqual(controller.events, [])
        self.assertEqual((res.notes_played, res.report.failed_taps, res.report.presses), (0, 2, 0))

    def test_how_the_clock_started_is_reported(self) -> None:
        for how, beeps, delay, want in (
            ("whoosh", None, 0.129, ("whoosh", None, 129)),
            ("countdown", 2, 0.041, ("countdown", 2, 41)),
            ("banner", None, None, ("banner", None, None)),
        ):
            with self.subTest(how=how):
                clock = [100.0]
                audio = _FakeAudio(clock, _ROUND)
                audio.phase_source = how
                audio.count_in_beeps = beeps
                audio.banner_delay = delay
                res, _ = _run_audio_session(clock, audio)
                report = res.report
                self.assertEqual((report.clock_start, report.count_in_beeps, report.banner_delay_ms), want)

    def test_the_song_card_is_reported(self) -> None:
        level = TestRhythmSessionSongCard.CARD
        song = SongCard(numbers=(19, 20, 21), song="走一起去派对", level=None, seen_at=70.0,
                        keep_until=300.0, text="走一起去派对")
        for card, known, want in (
            (level, ("chart 21",), "chart"),
            (song, ("chart 19", "chart 20", "chart 21"), "song"),
            (level, (), "unknown"),
            (None, (), "none"),
        ):
            with self.subTest(want=want):
                clock = [100.0]
                audio = _ChartAudio(clock, _ROUND, [None])
                audio.known_charts = known
                res, _ = _run_audio_session(clock, audio, song=card)
                self.assertEqual((res.report.card, res.report.card_dropped), (want, False))

    def test_dropped_card_charts_are_reported(self) -> None:
        class DroppingAudio(_ChartAudio):
            def chart_round(self, start: float, bar: float):
                self.known_charts = ()   # the tracker gave up on the card's charts
                return super().chart_round(start, bar)

        clock = [100.0]
        audio = DroppingAudio(clock, _ROUND, [None])
        audio.known_charts = ("chart 21",)
        res, _ = _run_audio_session(clock, audio, song=TestRhythmSessionSongCard.CARD)
        self.assertEqual((res.report.card, res.report.card_dropped), ("chart", True))
        event = res.report.event(outcome=res.outcome, rounds=res.rounds, notes_played=res.notes_played,
                                 avg_bar_sec=res.avg_bar_sec, duration_s=4.0)
        assert event is not None
        self.assertEqual(event["card"], "dropped")
        self.assertIn("card_dropped", event["failures"])

    def test_a_failing_diagnostics_leaves_the_audio_stats_out(self) -> None:
        class NoStats(_ChartAudio):
            def diagnostics(self) -> dict[str, object]:
                raise RuntimeError("gone")

        clock = [100.0]
        res, _ = _run_audio_session(clock, NoStats(clock, _ROUND + [(200.0, "END")], [_plan([(0, "A")])]))
        self.assertEqual((res.report.audio_stats, res.report.end), ({}, "chart_end"))


_LIBRARY = rc.load_library()


def _vision_song(
    c: rc.Chart, *, origin: float = 100.0, rounds: int = 6, seed: int = 3, banner_lag: float = 0.008,
    entry_late: float = 0.3, drop: tuple[tuple[int, int], ...] = (), flip: tuple[tuple[int, int], ...] = (),
) -> list[tuple[float, float, list[rv.RhythmNote], list[tuple[float, str]]]]:
    """Rounds of ``c`` as vision parses them: per round the LISTEN start the session gives
    (the entry frame ``entry_late`` into round 1, then its banners ``banner_lag`` late), the
    PLAY banner, the parsed notes (onsets their pose's lag after the banner grid, within
    the parse window; ``drop``/``flip``: (round, note) missed / read as the key of another
    class of its round) and the truth (grid time, key)."""
    rng = random.Random(seed)
    out = []
    for n in range(rounds):
        rnd = c.rounds[n]
        listen = origin + 2 * n * c.bar
        mapping = dict(zip(rnd.classes(), rng.sample(rc.KEYS, len(rnd.classes()))))
        t_listen = listen + (entry_late if n == 0 else banner_lag)
        t_play = listen + c.bar + banner_lag
        lo, hi = rv.listen_parse_window(t_listen, t_play)
        parsed: list[rv.RhythmNote] = []
        truth: list[tuple[float, str]] = []
        for i, note in enumerate(rnd.notes):
            key = mapping[note.cls]
            g = listen + (note.slot + rc.SLOT_OFFSET) * c.bar / 16
            truth.append((g, key))
            if (n, i) in drop:
                continue
            seen = key
            if (n, i) in flip:
                seen = next(mapping[cls] for cls in rnd.classes() if cls != note.cls)
            onset = g + banner_lag + rv.VISION_ONSET_LAG["POSE"][seen] + rng.uniform(-0.01, 0.01)
            if lo <= onset <= hi:
                parsed.append(rv.RhythmNote(offset=onset - t_listen, key=seen, kind="POSE"))
        out.append((t_listen, t_play, parsed, truth))
    return out


def _drive_vision_chart(
    c: rc.Chart, song: list[tuple[float, float, list[rv.RhythmNote], list[tuple[float, str]]]], *,
    card: SongCard | None = None, logs: list[str] | None = None,
) -> tuple[rv._VisionChart, list[list[rv.RhythmNote] | None]]:
    """Feed ``song`` to a vision chart the way ``run_rhythm_session`` does at each PLAY start."""
    report = rv.RhythmSessionReport()
    chart = rv._VisionChart(
        _LIBRARY, song=card, entry_ts=song[0][0], initial_phase="LISTEN",
        log_fn=logs.append if logs is not None else None, report=report,
    )
    planned: list[list[rv.RhythmNote] | None] = []
    for n, (t_listen, t_play, parsed, _truth) in enumerate(song):
        if n > 0:
            chart.banner(t_listen, "LISTEN", n)
        chart.banner(t_play, "PLAY", n)
        planned.append(chart.plan_round(n + 1, t_listen, t_play, c.bar, parsed))
    return chart, planned


class TestVisionChart(unittest.TestCase):
    """Vision aligned to the pre-encoded charts (``_VisionChart``)."""

    def assert_pressed_on_grid(self, notes: list[rv.RhythmNote], truth: list[tuple[float, str]],
                               t_play: float, bar: float, banner_lag: float = 0.008) -> None:
        self.assertEqual([n.key for n in notes], [k for _, k in truth])
        for note, (g, _key) in zip(notes, truth):
            self.assertEqual(note.kind, "CHART")
            # Pressed one bar after the banner grid's note time plus the mean onset lag.
            self.assertAlmostEqual(t_play + note.offset, g + banner_lag + bar + rv.VISION_GRID_LAG, delta=0.006)

    def test_evidence_scores_parsed_notes_and_nothing_where_no_frame_was_parsed(self) -> None:
        ev = rv.VisionEvidence()
        ev.add_round([rv.VisionDetection(10.5, "A")], (10.1, 11.8), 12.5)
        self.assertEqual(ev.score("A", 10.53, 0.02), rv.VISION_NOTE_SCORE)   # within VISION_SCORE_TOL
        self.assertEqual(ev.score("D", 10.5, 0.04), 0.0)                     # parsed span, another key
        self.assertEqual(ev.score("A", 10.9, 0.04), 0.0)                     # parsed span, no note
        self.assertEqual(ev.score("A", 9.9, 0.04), rv.VISION_UNSEEN_SCORE)   # before the span: unseen
        self.assertLess(rc.NO_EVIDENCE, rv.VISION_UNSEEN_SCORE)
        self.assertLess(rv.VISION_UNSEEN_SCORE, rc.WEAK_SCORE)
        self.assertEqual(ev.final_until("W"), 12.5)

    def test_rounds_are_pressed_on_the_banner_grid_with_the_patterns_keys(self) -> None:
        c = _LIBRARY.charts[2]   # 03 星空漫游指北·困难
        # A key misread as another class's key of its round, and a missed note, each in a
        # class with another note in its round: the same-key pattern sets both right.
        flip = next((n, i) for n in range(3, 8) for i, note in enumerate(c.rounds[n].notes)
                    if c.rounds[n].pattern.count(note.cls) >= 2 and len(c.rounds[n].classes()) >= 2)
        drop = next((n, i) for n in range(3, 8) if n != flip[0] for i, note in enumerate(c.rounds[n].notes)
                    if c.rounds[n].pattern.count(note.cls) >= 2)
        song = _vision_song(c, rounds=8, flip=(flip,), drop=(drop,))
        chart, planned = _drive_vision_chart(c, song)

        planned_rounds = [n for n, notes in enumerate(planned) if notes is not None]
        self.assertLessEqual(set(range(3, 8)), set(planned_rounds), planned)
        for n in planned_rounds:
            with self.subTest(round=n + 1):
                notes = planned[n]
                assert notes is not None
                self.assert_pressed_on_grid(notes, song[n][3], song[n][1], c.bar)
        locked = chart.tracker.locked
        assert locked is not None
        self.assertEqual(locked[0].number, 3)
        self.assertTrue(chart.report.charts)
        self.assertEqual(chart.report.chart_rounds, len(planned_rounds))

    def test_the_first_round_seen_late_is_placed_from_its_play_banner(self) -> None:
        # The resident loop framed the first LISTEN banner 0.45 s late; the song card names
        # the chart. Its PLAY banner places the grid, so round 1 is pressed from the chart.
        c = _LIBRARY.charts[17]   # 18 飞行、公路与探险的艺术·困难
        song = _vision_song(c, rounds=4, entry_late=0.45, seed=8)
        card = SongCard(numbers=(18,), song=c.song, level="hard", seen_at=song[0][0] - 30.0,
                        keep_until=song[0][0] + 400.0, text=c.song)
        logs: list[str] = []
        chart, planned = _drive_vision_chart(c, song, card=card, logs=logs)

        for n, notes in enumerate(planned):
            with self.subTest(round=n + 1):
                self.assertIsNotNone(notes)
                assert notes is not None
                self.assert_pressed_on_grid(notes, song[n][3], song[n][1], c.bar)
        assert chart.plan is not None
        self.assertEqual(chart.plan.chart_round, 3)
        self.assertEqual(chart.report.card, "chart")
        self.assertIn(f"节奏挑战：本场曲目「{card.label}」，只按这张谱面对齐。", logs)

    def test_a_plan_whose_notes_match_none_of_the_poses_is_not_used(self) -> None:
        # The game stalled before the last round: its banners and poses come half a sixteenth
        # late, between the locked grid's columns, so the lock's plan for it puts no note on
        # a pose. The round's poses are pressed instead.
        c = _LIBRARY.charts[2]   # 03 星空漫游指北·困难
        song = _vision_song(c, rounds=9)
        stall = 0.5 * c.bar / 16
        t_listen, t_play, parsed, truth = song[-1]
        song[-1] = (t_listen + stall, t_play + stall, parsed, truth)
        self.assertGreaterEqual(len(parsed), rv.VISION_UNMATCHED_MIN)
        chart, planned = _drive_vision_chart(c, song)

        self.assertIsNotNone(planned[-2])
        self.assertIsNone(planned[-1])
        self.assertIsNotNone(chart.tracker.locked)
        assert chart.rejection is not None
        self.assertEqual(chart.rejection.reason, "unmatched")
        self.assertIn(f"R09/13 的音符一个都没对上看到的 {len(parsed)} 个动作", chart.round_text())
        self.assertEqual(chart.report.rejections["unmatched"], 1)
        self.assertEqual(chart.report.unplanned_after_lock, 1)

    def test_without_a_timed_banner_no_round_is_planned(self) -> None:
        c = _LIBRARY.charts[2]
        song = _vision_song(c, rounds=1)
        chart = rv._VisionChart(_LIBRARY, song=None, entry_ts=song[0][0], initial_phase="LISTEN",
                                log_fn=None, report=rv.RhythmSessionReport())
        t_listen, t_play, parsed, _truth = song[0]
        self.assertIsNone(chart.plan_round(1, t_listen, t_play, c.bar, parsed))
        self.assertEqual(chart.round_text(), "")
        self.assertEqual(chart.report.detected_rounds, 0)


class TestRhythmSessionVisionChart(unittest.TestCase):
    """A vision session with the chart library presses the chart on the banners' grid."""

    def _run(self, c: rc.Chart, *, rounds: int, entry: float, card: SongCard | None, seed: int = 5,
             capture_lag: float | None = None, initial_phase: str = "LISTEN",
             ) -> tuple[list[tuple[float, str]], _FakeController, list[str], rv.RhythmSessionResult]:
        bar = c.bar
        origin = 100.0
        rng = random.Random(seed)
        idle = {"pose": "IDLE", "score": 0.88, "margin": 0.25}
        poses: list[tuple[float, float, str]] = []
        presses: list[tuple[float, str]] = []
        for n in range(rounds):
            rnd = c.rounds[n]
            mapping = dict(zip(rnd.classes(), rng.sample(rc.KEYS, len(rnd.classes()))))
            listen = origin + 2 * n * bar
            for note in rnd.notes:
                key = mapping[note.cls]
                g = listen + (note.slot + rc.SLOT_OFFSET) * bar / 16
                onset = g + rv.VISION_ONSET_LAG["POSE"][key]
                poses.append((onset, onset + 0.10, key))
                # Banners and onsets are both seen on the 16 ms frames: ~8 ms late on average.
                presses.append((g + 0.008 + bar + rv.VISION_GRID_LAG + rv.DEFAULT_REPLAY_BIAS, key))
        clock = [origin + entry]

        class PoseVision:
            def detect_banner_fast(self, frame):
                return frame["phase"]

            def extract_host_crop(self, frame):
                self.sample = frame["crop"]
                return np.zeros((198, 158, 3), dtype=np.uint8)

            def classify_host_crop_detail(self, crop):
                return self.sample["pose"], self.sample["score"], self.sample["margin"]

        def frame_at(t: float) -> dict:
            k, off = divmod(t - origin, bar)
            phase = None
            if 0 <= k < 2 * rounds:
                phase = "PLAY" if k % 2 == 1 else ("LISTEN" if off < 1.2 else None)
            pose = next((p for p in poses if p[0] <= t < p[1]), None)
            crop = {"pose": pose[2], "score": 0.92, "margin": 0.30} if pose is not None else idle
            return {"phase": phase, "crop": crop}

        def capture():
            clock[0] += 0.016
            return frame_at(clock[0])

        controller = _FakeController(clock)
        logs: list[str] = []
        with mock.patch.object(rv, "_compute_fps_invariant_motion", lambda hist, ts, crop: 5.0):
            res = rv.run_rhythm_session(
                _FakeAdapter(),
                controller,
                PoseVision(),
                capture_frame=capture,
                sleep_fn=_virtual_sleep(clock),
                is_stopped=lambda: clock[0] > origin + 2 * rounds * bar + 10.0,
                now_fn=lambda: clock[0],
                initial_phase=initial_phase,
                initial_frame=frame_at(origin + entry),
                initial_ts=origin + entry,
                capture_lag=capture_lag,
                log_fn=logs.append,
                song=card,
                charts=_LIBRARY,
            )
        return presses, controller, logs, res

    def assert_pressed(self, presses: list[tuple[float, str]], controller: _FakeController,
                       wanted: range) -> None:
        downs = [(t, next(k for k, v in rv.VK_MAP.items() if v == vk)) for vk, t in controller.downs()]
        for i in wanted:
            t, key = presses[i]
            near = [d for d in downs if abs(d[0] - t) <= 0.012]
            with self.subTest(note=i):
                self.assertEqual([d[1] for d in near], [key], (t, key, downs))

    def test_a_known_chart_is_pressed_on_the_banner_grid_from_the_first_round(self) -> None:
        c = _LIBRARY.charts[17]   # 18 飞行、公路与探险的艺术·困难
        card = SongCard(numbers=(18,), song=c.song, level="hard", seen_at=70.0, keep_until=500.0, text=c.song)
        presses, controller, logs, res = self._run(c, rounds=3, entry=0.40, card=card)

        rounds = [line for line in logs if line.startswith("节奏挑战第 ")]
        self.assertEqual(len(rounds), 3, logs)
        for line in rounds:
            self.assertIn("；谱面 18 飞行、公路与探险的艺术·困难 R0", line)
        self.assert_pressed(presses, controller, range(len(presses)))
        self.assertEqual(res.report.chart_rounds, 3)
        self.assertEqual(res.report.card, "chart")

    def test_chart_presses_lead_by_the_capture_lag(self) -> None:
        # A live frame is older than its time stamp: every chart press comes that much earlier.
        c = _LIBRARY.charts[17]
        card = SongCard(numbers=(18,), song=c.song, level="hard", seen_at=70.0, keep_until=500.0, text=c.song)
        presses, controller, _logs, res = self._run(c, rounds=3, entry=0.40, card=card, capture_lag=0.07)

        self.assert_pressed([(t - 0.07, key) for t, key in presses], controller, range(len(presses)))
        self.assertEqual(len(controller.downs()), len(presses))
        self.assertEqual(res.report.chart_rounds, 3)

    def test_a_play_switch_the_guard_held_back_does_not_place_the_grid(self) -> None:
        # The entry frame came 0.4 s before PLAY: the PLAY switch waits out MIN_BAR_SWITCH_SEC,
        # so its time is late and the grid starts at the next LISTEN banner instead.
        c = _LIBRARY.charts[17]
        card = SongCard(numbers=(18,), song=c.song, level="hard", seen_at=70.0, keep_until=500.0, text=c.song)
        presses, controller, logs, _res = self._run(c, rounds=3, entry=c.bar - 0.40, card=card)

        rounds = [line for line in logs if line.startswith("节奏挑战第 ")]
        self.assertEqual(len(rounds), 3, logs)
        self.assertNotIn("；谱面 ", rounds[0])
        self.assertNotIn("未用谱面", rounds[0])
        for line in rounds[1:]:
            self.assertIn("；谱面 18", line)
        first_round = len(c.rounds[0].notes)
        self.assert_pressed(presses, controller, range(first_round, len(presses)))

    def test_a_listen_switch_the_guard_held_back_does_not_place_the_grid(self) -> None:
        # The entry frame came on a PLAY banner 0.4 s before the next LISTEN banner: that
        # LISTEN switch waits out MIN_BAR_SWITCH_SEC, so its time is late, and the grid starts
        # at the round's PLAY banner instead. Every banner the chart is given lies on the grid.
        c = _LIBRARY.charts[17]
        card = SongCard(numbers=(18,), song=c.song, level="hard", seen_at=70.0, keep_until=500.0, text=c.song)
        given: list[tuple[float, str]] = []
        banner = rv._VisionChart.banner

        def spy(chart: rv._VisionChart, t: float, phase: str, round_index: int) -> None:
            given.append((t, phase))
            banner(chart, t, phase, round_index)

        with mock.patch.object(rv._VisionChart, "banner", spy):
            presses, controller, logs, _res = self._run(
                c, rounds=4, entry=2 * c.bar - 0.40, card=card, initial_phase="PLAY")

        self.assertEqual(given[0][1], "PLAY")
        for t, _phase in given:
            self.assertAlmostEqual(t, 100.0 + round((t - 100.0) / c.bar) * c.bar, delta=0.02)
        rounds = [line for line in logs if line.startswith("节奏挑战第 ")]
        self.assertEqual(len(rounds), 3, logs)
        for line in rounds[1:]:
            self.assertIn("；谱面 18", line)
        later = len(c.rounds[0].notes) + len(c.rounds[1].notes)
        self.assert_pressed(presses, controller, range(later, len(presses)))

    def test_a_whole_locked_session_reports_no_failure(self) -> None:
        # Vision ends on the no-banner timeout after the last round: with the chart locked and
        # every round pressed from it, the session played cleanly and sends nothing.
        c = _LIBRARY.charts[2]   # 03 星空漫游指北·困难
        card = SongCard(numbers=(3,), song=c.song, level="hard", seen_at=70.0, keep_until=500.0, text=c.song)
        presses, controller, _logs, res = self._run(c, rounds=len(c.rounds), entry=0.40, card=card)

        self.assert_pressed(presses, controller, range(len(presses)))
        report = res.report
        self.assertEqual((res.outcome, report.end, res.rounds), ("completed", "no_banner", len(c.rounds)))
        self.assertIsNotNone(report.lock_round)
        self.assertEqual(report.failures(res.outcome, res.rounds), [])
        self.assertIsNone(report.event(outcome=res.outcome, rounds=res.rounds, notes_played=res.notes_played,
                                       avg_bar_sec=res.avg_bar_sec, duration_s=60.0))
        self.assertEqual(report.chart_end_round, len(c.rounds))


if __name__ == "__main__":
    unittest.main()
