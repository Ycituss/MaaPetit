from __future__ import annotations

import unittest

import cv2
import numpy as np

from obsyc.agent.navigation.pitch_control import (
    PitchCalibration,
    PitchControlConfig,
    PitchController,
    measure_vertical_pitch_shift,
)


def _make_textured_panorama(height: int = 2400, width: int = 1280, seed: int = 7) -> np.ndarray:
    """Create a rich, high-contrast synthetic world panorama for virtual camera rendering."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width, 3), (45, 70, 52), dtype=np.uint8)
    # Soft gradient bands + scattered circles/rectangles so LK corners and phase correlation both lock cleanly.
    y_grad = np.linspace(0, 70, height, dtype=np.float32)[:, None, None]
    canvas = np.clip(canvas.astype(np.float32) + y_grad, 0, 255).astype(np.uint8)
    for _ in range(1800):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(20, height - 20))
        r = int(rng.integers(5, 22))
        col = tuple(int(v) for v in rng.integers(30, 235, size=3))
        cv2.circle(canvas, (cx, cy), r, col, -1)
    for y in range(40, height, 75):
        cv2.line(canvas, (0, y), (width, y), (95, 115, 100), 2)
    return canvas


class _VirtualPitchCamera:
    """Simulated third-person camera with configurable sensitivity, mouse accel, Y-invert, and boom limit."""

    def __init__(
        self,
        *,
        initial_u: float = 0.4,
        px_per_mouse_dy: float = 0.55,
        full_span_px: float = 520.0,
        inverted_y: bool = False,
        accel_power: float = 1.0,
        frame_size: tuple[int, int] = (1280, 720),
        blank_after_moves: int | None = None,
    ) -> None:
        self.w, self.h = frame_size
        self.full_span_px = float(full_span_px)
        self.px_per_mouse_dy = float(px_per_mouse_dy)
        self.inverted_y = bool(inverted_y)
        self.accel_power = float(accel_power)
        self.blank_after_moves = blank_after_moves
        self.moves_sent = 0
        self.u = max(0.0, min(1.0, float(initial_u)))
        self._pano = _make_textured_panorama(height=max(2000, int(self.full_span_px + self.h + 400)), width=self.w)
        # Base crop top when u = 0.0; as camera pitches UP (u increases), viewport moves UP in panorama
        # so world features move DOWN on screen (`curr_y > prev_y`, `dy > 0`).
        self._base_top = int(self.full_span_px) + 180

    def send_dy(self, mouse_dy: int) -> bool:
        self.moves_sent += 1
        if mouse_dy == 0:
            return True
        # Nonlinear mouse acceleration model: |dy|^accel_power normalized around 60 px.
        mag = abs(float(mouse_dy))
        effective_mag = (mag / 60.0) ** self.accel_power * 60.0
        # Standard non-inverted PC camera: +mouse_dy pitches DOWN (u decreases), -mouse_dy pitches UP (u increases).
        sign = 1.0 if self.inverted_y else -1.0
        delta_flow_px = sign * (1.0 if mouse_dy > 0 else -1.0) * effective_mag * self.px_per_mouse_dy
        delta_u = delta_flow_px / self.full_span_px
        self.u = max(0.0, min(1.0, self.u + delta_u))
        return True

    def capture(self) -> np.ndarray:
        if self.blank_after_moves is not None and self.moves_sent >= self.blank_after_moves:
            # Flat textureless frame to force Scheme 2 step fallback.
            return np.full((self.h, self.w, 3), 120, dtype=np.uint8)
        top = int(round(self._base_top - self.u * self.full_span_px))
        top = max(0, min(self._pano.shape[0] - self.h, top))
        frame = self._pano[top : top + self.h, : self.w].copy()
        # Draw a static HUD + static central character sprite (does NOT move with background).
        cv2.rectangle(frame, (0, 0), (self.w, int(self.h * 0.10)), (30, 35, 42), -1)
        cv2.rectangle(frame, (int(self.w * 0.45), int(self.h * 0.38)), (int(self.w * 0.55), int(self.h * 0.72)), (210, 210, 235), -1)
        # Draw a bright synthetic UID watermark in bottom-right to verify diagnostic masking.
        cv2.rectangle(frame, (self.w - 170, self.h - 28), (self.w - 8, self.h - 4), (255, 255, 255), -1)
        return frame


class PitchFlowMeasurementTests(unittest.TestCase):
    def test_lk_flow_direction_and_magnitude_for_16_9_and_16_10(self) -> None:
        for size in ((1280, 720), (1280, 800)):
            with self.subTest(size=size):
                cam = _VirtualPitchCamera(initial_u=0.2, full_span_px=500.0, frame_size=size)
                f0 = cam.capture()
                # Pitch UP by +0.10 -> background shifts DOWN by +50 px (in camera coords).
                cam.u = 0.3
                f1 = cam.capture()
                sample = measure_vertical_pitch_shift(f0, f1)
                expected_720 = 50.0 * (720.0 / float(size[1]))
                self.assertEqual(sample.method, "lk")
                self.assertGreater(sample.confidence, 0.5)
                self.assertAlmostEqual(sample.dy_720, expected_720, delta=3.5)

                # Pitch DOWN by -0.10 -> background shifts UP (-expected_720).
                rev = measure_vertical_pitch_shift(f1, f0)
                self.assertAlmostEqual(rev.dy_720, -expected_720, delta=3.5)

    def test_phase_correlate_fallback_preserves_sign_on_smooth_waves(self) -> None:
        # Pure horizontal sinusoidal stripes have zero 2D corners (aperture problem for LK), forcing phase correlation.
        h, w = 720, 1280
        yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
        base = 128.0 + 45.0 * np.sin(2.0 * np.pi * yy / 95.0)
        f0 = np.repeat(np.clip(base, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        shifted = 128.0 + 45.0 * np.sin(2.0 * np.pi * (yy - 24.0) / 95.0)
        f1 = np.repeat(np.clip(shifted, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        sample = measure_vertical_pitch_shift(f0, f1)
        self.assertEqual(sample.method, "phase")
        self.assertGreater(sample.confidence, 0.3)
        self.assertAlmostEqual(sample.dy_720, 24.0, delta=2.5)


class PitchControllerCrossDeviceTests(unittest.TestCase):
    def _make_ctrl(self, cam: _VirtualPitchCamera) -> PitchController:
        return PitchController(
            send_dy=cam.send_dy,
            capture=cam.capture,
            sleep=lambda _: None,
            config=PitchControlConfig(step_settle_s=0.0),
        )

    def test_cross_device_sensitivities_and_mouse_acceleration(self) -> None:
        scenarios = [
            ("normal", 0.55, 1.0, False, 0.4),
            ("high_dpi", 2.10, 1.0, False, 0.8),
            ("low_dpi", 0.20, 1.0, False, 0.2),
            ("mouse_accel", 0.65, 1.28, False, 0.5),
            ("inverted_y_mid", 0.60, 1.0, True, 0.5),
            ("inverted_y_at_bottom", 0.60, 1.0, True, 0.0),
            ("normal_at_bottom", 0.55, 1.0, False, 0.0),
            ("normal_at_top", 0.55, 1.0, False, 1.0),
        ]
        for name, gain, accel, inv_y, init_u in scenarios:
            with self.subTest(scenario=name):
                cam = _VirtualPitchCamera(
                    initial_u=init_u,
                    px_per_mouse_dy=gain,
                    accel_power=accel,
                    inverted_y=inv_y,
                    full_span_px=520.0,
                )
                ctrl = self._make_ctrl(cam)
                cal = ctrl.calibrate()
                self.assertIsNotNone(cal)
                assert cal is not None
                self.assertEqual(cal.mouse_down_sign, -1 if inv_y else 1)
                self.assertFalse(cal.boom_collision_suspected)
                self.assertAlmostEqual(cal.full_flow_px, 520.0, delta=25.0)

                for target_u in (0.0, 0.25, 0.50, 0.75, 1.0):
                    res = ctrl.set_pitch(target_u, reanchor=True)
                    self.assertTrue(res.succeeded, msg=f"{name} target={target_u} res={res}")
                    self.assertAlmostEqual(cam.u, target_u, delta=0.045, msg=f"{name} target={target_u}")

                # Direct relative hop without re-anchoring: 1.0 -> 0.35 -> 0.75.
                res_down = ctrl.set_pitch(0.35, reanchor=False)
                self.assertTrue(res_down.succeeded)
                self.assertAlmostEqual(cam.u, 0.35, delta=0.05)

                res_up = ctrl.set_pitch(0.75, reanchor=False)
                self.assertTrue(res_up.succeeded)
                self.assertAlmostEqual(cam.u, 0.75, delta=0.05)

    def test_scheme2_fallback_on_textureless_frames(self) -> None:
        cam = _VirtualPitchCamera(initial_u=0.3, px_per_mouse_dy=0.55, full_span_px=520.0)
        ctrl = self._make_ctrl(cam)
        cal = ctrl.calibrate()
        self.assertIsNotNone(cal)
        # Anchor at u = 0.0, then turn the scene completely flat right after anchoring.
        ctrl.set_pitch(0.0, reanchor=True)
        cam.blank_after_moves = cam.moves_sent + 1
        res = ctrl.set_pitch(0.60, reanchor=False)
        self.assertTrue(res.succeeded)
        self.assertGreater(res.flow_fallback_steps, 0)
        self.assertAlmostEqual(cam.u, 0.60, delta=0.08)

    def test_boom_collision_flagged_when_span_is_severely_truncated(self) -> None:
        cam = _VirtualPitchCamera(initial_u=0.0, px_per_mouse_dy=0.55, full_span_px=120.0)
        ctrl = self._make_ctrl(cam)
        cal = ctrl.calibrate()
        self.assertIsNotNone(cal)
        assert cal is not None
        self.assertTrue(cal.boom_collision_suspected)

    def test_local_flow_per_step_tracks_nonlinear_orbital_curve(self) -> None:
        # Mirrors real Petit Planet orbital boom: ~10 px/step near top-down, ~60 px/step near eye-level.
        cal = PitchCalibration(
            mouse_down_sign=1,
            step_dy=160,
            full_steps=8.0,
            full_flow_px=300.0,
            full_angle_deg=22.0,
            lower_net_flow_px=240.0,
            flow_per_step_px=40.0,
            profile_u=(0.0, 0.04, 0.10, 0.20, 0.34, 0.51, 0.69, 0.90, 1.0),
            profile_flow=(0.0, 12.0, 30.0, 60.0, 102.0, 153.0, 207.0, 270.0, 300.0),
            profile_steps=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
            bottom_drive_steps=7,
            top_sweep_steps=10,
            boom_collision_suspected=False,
            probe_dv_720=-12.0,
        )
        self.assertAlmostEqual(cal.local_flow_per_step(6.0), 12.0, delta=0.5)
        self.assertAlmostEqual(cal.local_flow_per_step(240.0), 63.0, delta=0.5)

    def test_dense_canopy_foreground_parallax_does_not_flip_polarity_or_abort(self) -> None:
        """Reproduces dense forest runs where upper near-lens leaves sweep opposite to ground across the full sweep."""
        cam = _VirtualPitchCamera(initial_u=0.50, px_per_mouse_dy=0.55, full_span_px=500.0)
        leaf_pano = _make_textured_panorama(height=2400, width=1280, seed=99)
        orig_capture = cam.capture

        def _canopy_capture() -> np.ndarray:
            frame = orig_capture()
            # Overlay dense upper-half near-lens canopies moving OPPOSITE to ground across the entire pitch sweep,
            # leaving lower ground (`y >= 380`) showing true distant ground motion (mirrors real forest runs).
            leaf_top = int(round(400 + cam.u * cam.full_span_px * 1.4))
            leaf_crop = leaf_pano[leaf_top : leaf_top + frame.shape[0], : frame.shape[1]]
            frame[100:370, 30:460] = leaf_crop[100:370, 30:460]
            frame[100:370, 820:1250] = leaf_crop[100:370, 820:1250]
            return frame

        ctrl = PitchController(
            send_dy=cam.send_dy,
            capture=_canopy_capture,
            sleep=lambda _: None,
            config=PitchControlConfig(step_settle_s=0.0),
        )
        cal = ctrl.calibrate()
        self.assertIsNotNone(cal)
        assert cal is not None
        self.assertEqual(cal.mouse_down_sign, 1)
        self.assertGreater(cal.lower_net_flow_px, 100.0)
        for target_u in (0.25, 0.50, 0.75):
            res = ctrl.set_pitch(target_u, reanchor=True)
            self.assertTrue(res.succeeded)
            self.assertAlmostEqual(cam.u, target_u, delta=0.04)
        # Direct relative hop in dense forest: 0.75 -> 0.40 -> 0.75 stays dead-on.
        self.assertTrue(ctrl.set_pitch(0.40, reanchor=False).succeeded)
        self.assertAlmostEqual(cam.u, 0.40, delta=0.04)
        self.assertTrue(ctrl.set_pitch(0.75, reanchor=False).succeeded)
        self.assertAlmostEqual(cam.u, 0.75, delta=0.04)


if __name__ == "__main__":
    unittest.main()
