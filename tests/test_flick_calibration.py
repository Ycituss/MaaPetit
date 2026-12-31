from dataclasses import replace
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from obsyc.agent import coastal_vision as cv
from obsyc.agent.flick_calibration import (
    FlickCalibration, FlickModel, FlickObservation, MotionContext, PondMotion, Sample, plan_z,
)
from obsyc.agent.game_view import GameViewport


def learn(model, response, z=0.0, sign=1, axis=1, noise=0, success=True):
    trial = model.snapshot()
    u = sign * 600
    trial.best[axis] = Sample(u, response * u + noise, z, u / trial.gain(axis), 2, True)
    return model.commit(trial, success)


def motion(scale=1.0):
    before = FlickObservation(1, 1.0, 1, (500, 460), (700, 220), "miss", True)
    return MotionContext(before, (800, -720), 220, 720, scale, (200, -180 * scale), True)


def end(scale=1.0):
    return FlickObservation(2, 1.2, 1, (660, 380 - 180 * scale), (660, 140), "hit", True)


class PondMotionTests(unittest.TestCase):
    def setUp(self):
        self.trial = FlickModel().snapshot()
        self.motion = PondMotion()
        self.frame = 0

    def observe(self, t, x, y=360, *, shift=(0, 0), state="miss", epoch=0, valid=True):
        self.frame += 1
        obs = FlickObservation(self.frame, t, epoch, (420, 360), (x, y), state, valid)
        self.motion.observe(self.trial, obs, shift, min_speed=26, max_lead=52)
        return self.motion.ahead

    def test_pan_is_removed_and_forecast_uses_observed_cadence(self):
        self.assertEqual(self.observe(0, 500), (0, 0))
        self.assertEqual(self.observe(0.25, 450, 350, shift=(-50, -10)), (0, 0))
        self.assertEqual(self.observe(0.5, 440, 350, shift=(-30, 0)), (10, 0))
        self.assertEqual(self.observe(1, 480, 350), (40, 0))
        self.assertEqual(self.observe(1.125, 490, 350), (10, 0))
        self.assertEqual(self.observe(1.25, 490, 350), (0, 0))

    def test_reversal_turn_loss_and_reacquisition(self):
        self.observe(0, 500)
        self.observe(0.25, 520)
        self.assertEqual(self.observe(0.5, 500), (0, 0))
        self.assertEqual(self.observe(0.75, 500, 380), (0, 0))
        self.assertEqual(self.observe(1, 520, valid=False), (0, 0))
        self.assertEqual(self.observe(1.25, 540), (0, 0))
        self.assertEqual(self.observe(1.5, 560, state="red"), (0, 0))
        self.assertEqual(self.observe(1.75, 580), (0, 0))
        self.assertEqual(self.observe(2, 600, epoch=1), (0, 0))
        self.assertEqual(self.observe(3, 610, epoch=1), (0, 0))
        self.assertEqual(self.observe(3.25, 720, epoch=1), (0, 0))

    def test_learned_perspective_is_local_and_does_not_change_calibration(self):
        model = FlickModel()
        for _ in range(24):
            for z in (-0.3, 0.3):
                learn(model, 0.15 * (1 - z), z)
                learn(model, 0.2, axis=0)
        self.trial = model.snapshot()
        before = model.snapshot()
        self.observe(0, 920, 300)
        self.observe(0.25, 924, 330)
        dx, dy = self.observe(0.5, 928, 360)
        self.assertGreater(dy, 30)
        self.assertGreater(dx, 4)
        self.assertEqual(before, self.trial)

    def test_forecast_cannot_run_away_on_long_steps(self):
        self.observe(0, 500)
        self.observe(0.5, 560, 400)
        self.assertAlmostEqual(math.hypot(*self.observe(1, 620, 440)), 52)

    def test_duration_prior_shortens_a_mature_swim_without_forcing_a_stop(self):
        self.observe(0, 400)
        self.observe(0.5, 430)
        early = self.observe(1, 460)[0]
        self.observe(1.5, 490)
        later = self.observe(2, 520)[0]
        self.assertGreater(later, 0)
        self.assertLess(later, early)
        self.assertEqual(self.observe(2.5, 520), (0, 0))

    def test_long_rest_only_increases_lead_after_observed_restart(self):
        self.observe(0, 500)
        self.observe(0.5, 500)
        short = self.observe(1, 520)[0]
        for i in range(1, 12):
            self.assertEqual(self.observe(1 + 0.5 * i, 520), (0, 0))
        self.assertLess(self.observe(7, 500)[0], -short)

    def test_measured_motion_survives_a_run_longer_than_the_duration_model(self):
        self.observe(0, 100)
        for i in range(1, 30):
            lead = self.observe(i / 2, 100 + i * 20)
        self.assertAlmostEqual(lead[0], 20)
        for i in range(30, 44):
            self.assertEqual(self.observe(i / 2, 680), (0, 0))
        self.assertLess(self.observe(22, 660)[0], -10)


class ResponseTests(unittest.TestCase):
    def test_random_devices_height_and_direction(self):
        rng = random.Random(37)
        for _ in range(20):
            response = 10 ** rng.uniform(-1.4, 0.5)
            model = FlickModel()
            for i in range(250):
                z = rng.uniform(-0.4, 0.4)
                learn(model, response * (1 + z), z, 1 if z < 0 else -1)
                learn(model, response, z, 1 if z < 0 else -1, axis=0)
            for z in (-0.3, 0, 0.3):
                self.assertAlmostEqual(model.axes[1].predict(z)[0] / response, 1 + z, delta=0.02)
                self.assertAlmostEqual(model.axes[0].predict(0)[0] / response, 1)

    def test_single_height_and_swimming_variance(self):
        rng = random.Random(54)
        early, late = [], []
        for _ in range(40):
            model = FlickModel()
            for i in range(160):
                learn(model, 0.22, 0.3, 1 if i % 4 else -1, noise=rng.gauss(0, 5))
                if i == 5:
                    early.append(model.axes[1].predict(0.3)[0])
            late.append(model.axes[1].predict(0.3)[0])
            self.assertGreater(model.axes[1].predict(-0.3)[0], late[-1])
        self.assertLess(statistics.variance(late), statistics.variance(early) / 5)
        self.assertAlmostEqual(statistics.mean(late), 0.22, delta=0.001)

    def test_relative_motion_scale_midpoint_and_axis_selection(self):
        for scale in (1.0, 0.9):
            model = FlickModel()
            trial = model.snapshot()
            trial.pending = motion(scale)
            trial.settle(end(scale))
            self.assertAlmostEqual(trial.best[1].z, 0.5 - 340 / 720)
            self.assertNotEqual(trial.best[1].z, plan_z(460, 650, 720))
            for _ in range(6):
                trial.pending = replace(motion(scale), direct=False, sent=(900, -900))
                trial.settle(end(scale))
            model.commit(trial, True)
            for axis in model.axes:
                self.assertEqual(axis.accepted_casts, 1)
                self.assertAlmostEqual(axis.predict(plan_z(460, 220, 720))[0], 0.25)
            self.assertEqual(trial.confidence(0), 0)
            self.assertEqual(trial.gain(0), 3.2)

    def test_choose_each_axis_independently_by_expected_quality(self):
        trial = FlickModel().snapshot()
        for x, y in [(40, -90), (80, -40), (10, -10), (20, -30)]:
            trial.pending = replace(motion(), direct=False, sent=(x, y), expected=(x / 4, y / 4))
            trial.settle(end())
        self.assertEqual([s.u for s in trial.best], [80, -90])

    def test_dirty_evidence(self):
        for m, after, reason in [
            (replace(motion(), retry=True), end(), ""),
            (replace(motion(), probing=True), end(), ""),
            (replace(motion(), before=replace(motion().before, reticle_state="red")), end(), ""),
            (motion(), end(), "限幅"), (motion(), None, ""),
            (motion(), replace(end(), track_epoch=2), ""),
            (motion(), replace(end(), association_valid=False), ""),
            (motion(), replace(end(), frame_id=1), ""),
        ]:
            trial = FlickModel().snapshot()
            trial.pending = m
            self.assertTrue(trial.settle(after, reason))
            self.assertEqual(trial.best, [None, None])

    def test_single_outlier_local_bias_and_global_step(self):
        model = FlickModel()
        for i in range(60):
            learn(model, 0.25, (-1) ** i * 0.2)
        learn(model, 1.0, 0.2)
        self.assertAlmostEqual(model.axes[1].predict(0)[0], 0.25, delta=0.001)
        for i in range(8):
            learn(model, 0.5, 0.2, (-1) ** i)
        self.assertIsNone(model.detectors[1].candidate)
        self.assertAlmostEqual(model.axes[1].predict(0)[0], 0.25, delta=0.01)
        learn(model, 0.25, 0)
        for i in range(3):
            learn(model, 0.5, (-1) ** i * 0.2, (-1) ** i, success=False)
        self.assertEqual(model.snapshot().confidence(1), 0)
        self.assertAlmostEqual(model.axes[1].predict(0)[0], 0.25, delta=0.01)
        self.assertAlmostEqual(model.snapshot().gain(1), 2, delta=0.1)
        learn(model, 0.5, -0.2)
        self.assertAlmostEqual(model.axes[1].predict(0)[0], 0.5, delta=0.02)


class PerspectiveTests(unittest.TestCase):
    def test_pond_single_outlier_does_not_throttle_a_learned_axis(self):
        tracker = cv.CoastalAdaptiveTracker()
        runtime = SimpleNamespace()
        tracker.begin_flick(runtime, "pond")
        model = tracker._flick_model
        for i in range(60):
            learn(model, 0.15, (-1) ** i * 0.2)
        start = cv.CastReticle("miss", 600, 420, 0.9, 0.4, 8, 50)
        for i in range(3):
            learn(model, 0.3, (-1) ** i * 0.2, (-1) ** i, success=False)
            tracker.begin_flick(runtime, "pond")
            servo = cv._ReticleServo(tracker, 1, flick=True)
            self.assertEqual(servo.trial.confidence(1), 0)
            _, dy = servo.approach_move(start, 600, 295, 125)
            if i < 2:
                self.assertEqual(dy, round(-125 * servo.gain_y))
            else:
                # Multiple independent casts now support a changed response.
                self.assertLess(abs(dy), 125 * servo.gain_y)

    def test_second_cast_uses_only_device_response_and_weak_geometry(self):
        for b in (0.025, 0.2, 2.0):
            model = FlickModel()
            learn(model, b, 0.2)
            learn(model, b, axis=0)
            trial = model.snapshot()
            self.assertAlmostEqual(trial.frozen[1].predict(0.2)[0], b)
            self.assertTrue(b < trial.frozen[1].predict(0)[0] < 1.15 * b)
            self.assertAlmostEqual(trial.frozen[0].coupling, 0.5)
            self.assertAlmostEqual(trial.gain(0), 1 / b)
            self.assertEqual(trial.perspective(900, 1000, 0, 1), 0)
            self.assertAlmostEqual(trial.perspective(900, 1000, 200, 0.9),
                                   (950 / 1280 - 0.5) * 180 / trial.gain(1))

    def test_control_and_settlement_share_frozen_feature(self):
        tracker = cv.CoastalAdaptiveTracker()
        tracker.begin_flick(SimpleNamespace(), "pond")
        for _ in range(5):
            learn(tracker._flick_model, 0.2, axis=0)
            learn(tracker._flick_model, 0.15)
        tracker.begin_flick(SimpleNamespace(), "pond")
        trial = tracker._flick_trial
        trial.frame_w = 1600
        servo = cv._ReticleServo(tracker, 0.9, flick=True)
        fish = cv.FishShadow(1200, 260, 400, 82, (1180, 245, 40, 30), 180)
        phase = cv._ApproachTarget(cv._TrackedFish.from_live(fish, 0))
        for y in (260, 460):
            start = cv.CastReticle("miss", 1000, 460, 0.9, 0.4, 8, 50)
            before = FlickObservation(1, 1, 0, (1000, 460), (1200, y), "miss", True)
            trial.current = before
            dx, dy = servo.approach_move(start, 1200, y, 280, direct=True)
            p = (1100 / 1600 - 0.5) * dy * 0.9 / trial.gain(1)
            self.assertEqual(dx, round((200 - 0.5 * p) * 5))
            cv._record_flick_input(trial, phase, servo, (dx, dy), True)
            self.assertAlmostEqual(trial.pending.perspective, p)
            trial.best = [None, None]
            trial.settle(replace(before, frame_id=2, captured_at=1.2, reticle_xy=(1200, y)))
            self.assertAlmostEqual(trial.best[0].perspective, p)

    def test_joint_online_fit_across_devices_and_scenes(self):
        rng = random.Random(884)
        for k, coupling in [(0, 0), (-1.2, 1.4)]:
            for _ in range(10):
                bx, by = (10 ** rng.uniform(-1.7, 0.5) for _ in range(2))
                model = FlickModel()
                for i in range(64):
                    z = rng.uniform(-0.4, 0.4)
                    trial = model.snapshot()
                    u = round(rng.choice([-140, 140]) / bx)
                    v = round(rng.choice([-180, 180]) / by)
                    p = rng.uniform(-70, 70)
                    trial.best = [Sample(u, bx * u + coupling * p, z, u * bx, 2, True, 720, p),
                                  Sample(v, by * (1 + k * z) * v, z, v * by, 2, True)]
                    model.commit(trial, True)
                x, y = model.axes
                self.assertAlmostEqual(x.predict(0)[0] / bx, 1, delta=0.04)
                self.assertAlmostEqual(x.coupling, coupling, delta=0.1)
                for z in (-0.3, 0.3):
                    self.assertAlmostEqual(y.predict(z)[0] / by, 1 + k * z, delta=0.05)
                scaled = x.rescaled(3.5)
                self.assertAlmostEqual(scaled.coupling, x.coupling)
                self.assertAlmostEqual(scaled.predict(0)[0], x.predict(0)[0] * 3.5)

    def test_collinear_and_horizontal_inputs_do_not_invent_shape(self):
        for p in (0, 30):
            model = FlickModel()
            for _ in range(30):
                trial = model.snapshot()
                trial.best[0] = Sample(500, 100 + 0.5 * p, 0, 100, 2, True, 720, p)
                model.commit(trial, True)
            self.assertAlmostEqual(model.axes[0].coupling, 0.5)
            self.assertAlmostEqual(model.axes[0].predict(0)[0], 0.2)

    def test_global_sensitivity_change_keeps_geometric_component(self):
        model = FlickModel()
        def observe(u, p, z, b, success):
            trial = model.snapshot()
            trial.best[0] = Sample(u, u * b + p * 1.4, z, u * b, 2, True, 720, p)
            model.commit(trial, success)

        for i in range(60):
            observe(800, (-1) ** i * 50, 0, 0.2, True)
        old = model.axes[0].coupling
        for i in range(3):
            observe((-1) ** i * 800, 25, (-1) ** i * 0.2, 0.4, False)
        self.assertIsNotNone(model.detectors[0].candidate)
        self.assertAlmostEqual(model.snapshot().frozen[0].coupling, old)
        observe(800, 25, 0.2, 0.4, True)
        self.assertAlmostEqual(model.axes[0].predict(0)[0], 0.4, delta=0.005)
        self.assertAlmostEqual(model.axes[0].coupling, old, delta=0.03)


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        local = patch("obsyc.agent.flick_calibration.app_root", return_value=Path(tmp.name))
        local.start()
        self.addCleanup(local.stop)
        self.rt = SimpleNamespace(frame_viewport=GameViewport((1920, 1200), 0, 1200), log=Mock(), stopped=False)
        self.cache = FlickCalibration(("pond", 1920, 1200))

    def test_restart_mode_and_cancel(self):
        for status in ("hit_cast", "cancelled", "hit_cast"):
            tracker = cv.CoastalAdaptiveTracker()
            tracker.begin_flick(self.rt, "pond")
            tracker.record_reticle_gain(9, 9)
            trial = tracker._flick_trial
            trial.pending = replace(motion(), sent=(800, 0))
            trial.settle(end())
            tracker.finish_flick(self.rt, cv.AimResult(status, None))
        self.assertEqual(self.cache.load().axes[0].accepted_casts, 2)
        self.assertIsNone(json.loads(self.cache.path.read_text())["y"])
        tracker.begin_flick(self.rt, "pond")
        for _ in range(2):
            tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        self.assertAlmostEqual(tracker._flick_trial.gain(0), 4)
        tracker.begin_flick(self.rt, "coastal")
        self.assertEqual(tracker._flick_trial.gain(0), 3.2)
        self.rt.frame_viewport = GameViewport((1920, 1080), 0, 1080)
        tracker.begin_flick(self.rt, "pond")
        self.assertEqual(tracker._flick_trial.gain(0), 3.2)

    def test_dirty_flick_cast_does_not_commit_or_save(self) -> None:
        tracker = cv.CoastalAdaptiveTracker()
        tracker.begin_flick(self.rt, "pond")
        tracker.mark_cast_dirty("鱼影掉头")
        tracker._flick_model.commit = Mock(return_value=[])
        tracker.finish_flick(self.rt, cv.AimResult("hit_cast", None))
        tracker._flick_model.commit.assert_not_called()
        self.assertIsNone(self.cache.load())

    def test_candidate_stays_in_memory_until_a_new_success(self):
        model = FlickModel()
        for i in range(80):
            learn(model, 0.25, (-1) ** i * 0.2)
        for i in range(3):
            learn(model, 0.125, (-1) ** i * 0.2, (-1) ** i)
        self.assertTrue(self.cache.save(model))
        self.assertAlmostEqual(model.snapshot().gain(1), 8, delta=0.1)
        self.assertAlmostEqual(self.cache.load().snapshot().gain(1), 4, delta=0.1)
        learn(model, 0.125, -0.2, -1)
        self.assertTrue(self.cache.save(model))
        self.assertAlmostEqual(self.cache.load().snapshot().gain(1), 8, delta=0.1)

    def test_speed_uncertainty_never_corrects_measured_travel(self):
        trial = FlickModel().snapshot()
        trial.pending = motion()
        trial.settle(end())
        slow = trial.best[0]
        fast = FlickModel().snapshot()
        fast.pending = replace(motion(), speed=(80, 0))
        fast.settle(end())
        self.assertLess(fast.best[0].quality, slow.quality)
        self.assertEqual(fast.best[0].d, slow.d)

    def test_cache_validation_and_atomic_failure(self):
        model = FlickModel()
        learn(model, 0.25, 0.1)
        self.assertTrue(self.cache.save(model))
        original = self.cache.path.read_bytes()
        learn(model, 0.25, -0.1)
        with patch("obsyc.agent.flick_calibration.os.replace", side_effect=PermissionError):
            self.assertFalse(self.cache.save(model))
        self.assertEqual(self.cache.path.read_bytes(), original)
        self.assertEqual(list(self.cache.path.parent.iterdir()), [self.cache.path])
        self.assertEqual(self.cache.load().axes[1].accepted_casts, 1)
        for key, value in [("weight", True), ("weight_sq", 0), ("weight_sq", 0.1), ("az", 100),
                           ("azz", -1), ("residual_scale", float("nan")), ("b", float("inf"))]:
            data = json.loads(original)
            data["y"][key] = value
            self.cache.path.write_text(json.dumps(data))
            self.assertIsNone(self.cache.load(), key)
        for data in ["{", "[]", '{"version":3,"x":5,"y":6}', json.dumps(dict(json.loads(original), mode="coastal"))]:
            self.cache.path.write_text(data)
            self.assertIsNone(self.cache.load())

    def test_xy_cache_rejects_inconsistent_statistics_and_old_schema(self):
        model = FlickModel()
        for p in (25, -25, 50):
            trial = model.snapshot()
            trial.best[0] = Sample(600, 120 + p, 0, 120, 2, True, 720, p)
            model.commit(trial, True)
        self.assertTrue(self.cache.save(model))
        self.assertEqual(self.cache.load().axes[0], model.axes[0])
        original = self.cache.path.read_bytes()
        for key, value in [('x_second', False), ('x_second', 0.001), ('bz', 10), ('azz', -1), ('az', 1)]:
            data = json.loads(original)
            data['x'][key] = value
            self.cache.path.write_text(json.dumps(data))
            self.assertIsNone(self.cache.load(), key)
        self.cache.path.write_text(json.dumps(dict(json.loads(original), version=4)))
        self.assertIsNone(self.cache.load())
