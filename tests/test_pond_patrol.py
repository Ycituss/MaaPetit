from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent import coastal_vision as cv
from obsyc.agent import fishing_vision
from obsyc.agent.action.inland_lake_fishing import _track_pond_scans
from obsyc.agent.pond_response import PondResponse
from obsyc.agent.flick_calibration import FlickModel, FlickObservation, MotionContext, PondMotion


class PondPatrolTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(25)
        self.frame = cv2.GaussianBlur(rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), (7, 7), 0)
        self.water = np.ones((720, 1280), dtype=np.uint8)
        self.fish = cv.FishShadow(700, 340, 400, 82, (680, 325, 40, 30), 180, lead_water=self.water)
        self.tracker = cv.CoastalAdaptiveTracker()
        self.history = self.tracker.start_pond_patrol()
        self.ring = cv.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)

    def opening(self, frame, live, *, t=0.25, extra=()):
        rt = SimpleNamespace(log=lambda *a, **kw: None)
        self.tracker.begin_flick(rt, "pond")
        servo = cv._ReticleServo(self.tracker, 1, flick=True)
        fishes = [live, *extra]
        cv._observe_flick(servo.trial, self.ring, live, fishes, t, None, (0, 0), rt, reset=True)
        self.history.handoff(servo.trial, frame, fishes, self.fish, live, t, 52)
        return cv._pond_intercept(servo, cv._TrackedFish.from_live(live, t))

    def test_remove_pan_zoom_and_rotation_before_first_push(self):
        self.history.observe(self.frame, [self.fish], 0)
        matrix = cv2.getRotationMatrix2D((640, 360), 1.5, 1.025)
        matrix[:, 2] += (-26, 12)
        frame = cv2.warpAffine(self.frame, matrix, (1280, 720))
        x, y = matrix @ (700, 340, 1)
        self.assertEqual(self.opening(frame, replace(self.fish, cx=x, cy=y)), (0, 0))
        lead = self.opening(frame, replace(self.fish, cx=x + 20, cy=y))
        self.assertAlmostEqual(lead[0], 10, delta=1)
        self.assertAlmostEqual(lead[1], 0, delta=1)

    def test_stale_ambiguous_reversed_or_unregistered_views_have_no_lead(self):
        live = replace(self.fish, cx=720)
        self.history.observe(self.frame, [self.fish], 0)
        self.assertEqual(self.opening(self.frame, live, t=1), (0, 0))
        self.assertEqual(self.opening(np.zeros_like(self.frame), live), (0, 0))
        self.assertEqual(self.opening(self.frame, live, extra=[replace(live, cx=735)]), (0, 0))
        self.assertEqual(self.opening(self.frame, replace(live, is_gold=True)), (0, 0))
        self.history.observe(self.frame, [replace(self.fish, cx=720)], 1)
        self.history.observe(self.frame, [self.fish], 1.25)
        self.assertEqual(self.opening(self.frame, live, t=1.5), (0, 0))

    def test_unregistered_zoom_only_carries_unique_patrol_velocity_once(self):
        self.history.observe(self.frame, [replace(self.fish, cx=680)], 0)
        self.history.observe(self.frame, [self.fish], 0.25)
        self.history.observe(self.frame, [self.fish], 0.26)  # duplicate shore scan
        blank = np.zeros_like(self.frame)
        live = replace(self.fish, cx=610, cy=260)
        lead = self.opening(blank, live, t=0.5)
        self.assertAlmostEqual(lead[0], 20, delta=0.5)
        self.assertAlmostEqual(lead[1], 0, delta=0.5)
        self.assertIsNone(self.tracker._flick_trial.pond_motion.velocity)
        other = replace(live, cx=820)
        self.assertEqual(self.opening(blank, live, t=0.5, extra=[other]), (0, 0))
        self.assertEqual(self.opening(blank, replace(live, is_gold=True), t=0.5), (0, 0))
        self.assertEqual(self.opening(blank, live, t=1.0), (0, 0))

    def test_large_zoom_with_fixed_quest_overlay_does_not_move_stationary_fish(self):
        matrix = cv2.getRotationMatrix2D((640, 360), 0, 1.12)
        matrix[:, 2] += (-110, -75)
        frame = cv2.warpAffine(self.frame, matrix, (1280, 720))
        frame[:320, :400] = self.frame[:320, :400]
        self.history.observe(self.frame, [self.fish], 0)
        x, y = matrix @ (700, 340, 1)
        self.assertEqual(self.opening(frame, replace(self.fish, cx=x, cy=y)), (0, 0))
        dx, dy = self.opening(frame, replace(self.fish, cx=x, cy=y + 20))
        self.assertAlmostEqual(dx, 0, delta=1)
        self.assertAlmostEqual(dy, 10, delta=1)

    def test_pre_hold_velocity_is_independent_of_rod_zoom_and_tracks_device_time(self):
        self.history.observe(self.frame, [self.fish], 0)
        shift = np.array([[1., 0., -18.], [0., 1., 6.]])
        held = cv2.warpAffine(self.frame, shift, (1280, 720))
        self.history.prepare(held, lambda _: [replace(self.fish, cx=694, cy=346)], 0.2)
        live = replace(self.fish, cx=590, cy=270)
        zoom = np.zeros_like(self.frame)
        self.opening(zoom, live, t=0.6)
        self.history.response.latencies.extend([0.61, 0.67, 0.64])
        x, y = self.opening(zoom, live, t=0.6)
        self.assertAlmostEqual(x, 60 * 0.64, delta=1)
        self.assertAlmostEqual(y, 0, delta=1)
        self.history.response.record_lock((10, 0), True)
        self.assertAlmostEqual(self.opening(zoom, live, t=0.6)[0], x + 10, delta=1)
        self.history.response.record_lock((9, 0), False)
        self.assertAlmostEqual(self.opening(zoom, live, t=0.6)[0], x, delta=1)

    def test_pre_hold_stop_or_reverse_cancels_patrol_velocity(self):
        for dx in (0, -10):
            with self.subTest(dx=dx):
                self.history.observe(self.frame, [replace(self.fish, cx=680)], 0)
                self.history.observe(self.frame, [self.fish], 0.25)
                held = self.frame.copy()
                held[:40, :40] = 0
                self.history.prepare(held, lambda _: [replace(self.fish, cx=700 + dx)], 0.45)
                self.assertEqual(self.opening(np.zeros_like(held), replace(self.fish, cx=600), t=0.75), (0, 0))

    def test_acceleration_is_learned_per_packet_and_axis_without_changing_linear_devices(self):
        for gain in (0.8, 3.2, 8., 16.):
            response = PondResponse()
            for packet in (240, 250, 420, 430):
                response.observe_axis(0, packet, packet, packet / gain)
                actual = gain if packet < 300 else gain / 2
                response.observe_axis(1, packet, packet, packet / actual)
            self.assertEqual(response.command(240 / gain, 0, gain, gain, 16), (240, 0))
            self.assertEqual(response.command(0, 240 / gain, gain, gain, 16), (0, 240))
            self.assertEqual(response.command(430 / gain, 0, gain, gain, 16), (430, 0))
            self.assertEqual(cv._pond_packet_size(0, 960), 240)
            self.assertEqual(response.command(0, 960 / gain, gain, gain, 16), (0, 960))
            self.assertIsNone(response.command(0, 960 / gain, gain, gain, 1))

    def test_nonlinear_command_uses_resulting_packet_size(self):
        device = PondResponse()
        for packet, gain in [(100, 6), (100, 6), (300, 3), (300, 3)]:
            device.observe_axis(0, packet, packet, packet / gain)
        # At 200 counts the true response is 4.5 units/px. Using the
        # original 6 units/px to choose an acceleration band would undershoot.
        self.assertEqual(device.command(200 / 4.5, 0, 6, 6, 16), (200, 0))
        self.assertEqual(device.command(120, 0, 6, 6, 16), (360, 0))

    def test_first_response_on_slow_device_still_measures_motion_and_rejects_reversal(self):
        for dt in (0.610, 0.625, 0.672, 0.734):
            for direction in (-1, 1):
                with self.subTest(dt=dt, direction=direction):
                    trial = FlickModel().snapshot()
                    motion = PondMotion(device=PondResponse(), first_at=1.)
                    before = FlickObservation(1, 1., 1, (500, 350), (700., 350.), "miss", True)
                    motion.observe(trial, before, (0., 0.), min_speed=26, max_lead=52)
                    motion.carry((50., 0.), 0.2, 0.42, 52)
                    trial.pending = MotionContext(before, (640, 0), 350, 720, 1., (200., 0.), True)
                    after = FlickObservation(2, 1. + dt, 1, (620, 350),
                                             (620 + direction * 50 * dt, 350.), "hit", True)
                    motion.observe(trial, after, (-80., 0.), min_speed=26, max_lead=52)
                    self.assertAlmostEqual(motion.velocity[0], direction * 50)
                    if direction == 1:
                        # The swim-duration prior can shorten the forecast.
                        self.assertGreater(motion.ahead[0], 0)
                        self.assertLessEqual(motion.ahead[0], 50 * dt)
                    else:
                        self.assertEqual(motion.ahead, (0., 0.))

    def test_distinct_school_outside_zoom_search_does_not_block_pre_hold_speed(self):
        other = replace(self.fish, cx=200)
        self.history.observe(self.frame, [self.fish, other], 0)
        held = self.frame.copy()
        held[:40, :40] = 0
        self.history.prepare(held, lambda _: [replace(self.fish, cx=710), other], 0.2)
        live = replace(self.fish, cx=640)
        trial = FlickModel().snapshot()
        motion = trial.pond_motion = PondMotion(device=self.history.response)
        motion.last = FlickObservation(1, 0.6, 1, (500, 340), (640, 340), "miss", True)
        self.history.handoff(trial, np.zeros_like(held), [live, other], self.fish, live, 0.6, 52, snap_radius=210)
        self.assertAlmostEqual(motion.ahead[0], 20, delta=1)

    def test_device_timing_is_updated_by_a_clean_occluded_release(self):
        clock = [0.0]
        live = replace(self.fish, cx=720)
        scans = iter([[live], []])
        rings = iter([self.ring, replace(self.ring, state="hit", cx=740, transitions=0),
                      replace(self.ring, state="hit", cx=740, transitions=0)])
        times = iter([0., 0.25, 0.75, 0.92])

        def capture():
            clock[0] = next(times)
            return self.frame

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=capture, sleep=lambda _: None, log=lambda *a, **kw: None)
        self.history.observe(self.frame, [self.fish], 0.)
        self.tracker.begin_flick(rt, "pond")
        with (
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fishing_vision, "set_left_hold", return_value=True),
        ):
            result = cv.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),
                SimpleNamespace(tool_tab_ready=False), initial_target=self.fish, tracker=self.tracker,
                fish_detector=lambda _: next(scans), direct_first_move=True,
                verify_fish_before_release=True, predictive_lead=True,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertAlmostEqual(self.history.response.delay(0), 0.67)
        self.assertEqual(self.history.response.margin(), 0)

    def _school_release(self, recheck_scan, hit_xy=(705, 345)):
        """First push hits fish A; the recheck frame shows only ``recheck_scan``."""
        clock = [0.0]
        logs, sends = [], []
        scans = iter([[self.fish, replace(self.fish, cy=190)], recheck_scan])
        hit = replace(self.ring, state="hit", cx=hit_xy[0], cy=hit_xy[1], transitions=0)
        rings = iter([self.ring, hit, hit])
        times = iter([0., 0.25, 0.6, 0.75])

        def capture():
            clock[0] = next(times)
            return self.frame

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=capture, sleep=lambda _: None,
                             log=lambda message, **kw: logs.append(str(message)))
        self.history.observe(self.frame, [self.fish], 0.)
        self.tracker.begin_flick(rt, "pond")
        with (
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch("obsyc.agent.navigation.controller.relative_camera",
                  side_effect=lambda _, x, y, **kw: sends.append((x, y)) or True),
            patch.object(fishing_vision, "set_left_hold", return_value=True),
        ):
            result = cv.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),
                SimpleNamespace(tool_tab_ready=False), initial_target=self.fish, tracker=self.tracker,
                fish_detector=lambda _: next(scans), direct_first_move=True,
                verify_fish_before_release=True, predictive_lead=True,
            )
        return result, logs, sends

    def test_ring_hiding_target_releases_instead_of_jumping_to_school_neighbour(self):
        # Replay of a pond cast that alternated between two fish 150px apart.
        result, logs, sends = self._school_release([replace(self.fish, cy=190)])
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(sends, [(320, 0), (320, 0)])  # only the opening push
        self.assertTrue(any("白实线遮住目标鱼影" in line for line in logs), logs)

    def test_ring_on_target_does_not_recentre_onto_a_neighbour(self):
        result, logs, sends = self._school_release([replace(self.fish, cy=460)], hit_xy=(700, 380))
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(sends, [(320, 0), (320, 0)])  # only the opening push
        self.assertTrue(any("不向同群其他鱼影收心" in line for line in logs), logs)

    def test_pond_identity_gate_keeps_swims_and_rejects_school_neighbours(self):
        target = cv._TrackedFish.from_live(self.fish, 0.)
        self.assertTrue(cv._is_pond_target(replace(self.fish, cx=740), target, (0., 0.), 0.4))
        self.assertFalse(cv._is_pond_target(replace(self.fish, cy=233), target, (0., 0.), 0.39))
        self.assertTrue(cv._is_pond_target(replace(self.fish, cy=233), target, (0., -100.), 0.39))

    def test_follow_up_flick_does_not_measure_a_school_neighbour(self):
        rt = SimpleNamespace(log=lambda *a, **kw: None)
        self.tracker.begin_flick(rt, "pond")
        trial = cv._ReticleServo(self.tracker, 1, flick=True).trial
        previous = cv._TrackedFish.from_live(replace(self.fish, cx=775, cy=188), 0.)
        neighbour = replace(self.fish, cx=754, cy=293)
        before = FlickObservation(1, 0., 1, (747, 314), (775., 188.), "hit", True)
        trial.pond_motion.last = before
        trial.frame_id = 1
        trial.epoch = 1
        trial.pending = MotionContext(before, (221, -863), 188, 720, 1., (0., 0.), False)
        cv._observe_flick(trial, replace(self.ring, state="hit", cx=774, cy=218), neighbour,
                          [neighbour], 0.39, previous, (0., 0.), rt)
        self.assertFalse(trial.current.association_valid)
        self.assertEqual(trial.pond_motion.ahead, (0., 0.))

    def test_pond_direct_release_skips_recentre_inside_40px(self):
        plan = cv._plan_verified_center_nudge
        still = cv._TrackedFish.from_live(self.fish, 0.)
        for dist, expect in ((17, None), (39, None), (41, (41., 0.))):
            self.assertEqual(plan(dist, 0., tracked=still, center_nudges_done=0, predictive_lead=True,
                                  full_pond_move=True, pond_lead=(0., 0.))[0], expect)
        moving = replace(still, vx=60., vel_samples=2)
        # A fish swimming out of the ring is judged at its projected position.
        self.assertIsNone(plan(25, 0., tracked=moving, center_nudges_done=0, predictive_lead=True,
                               full_pond_move=True, pond_lead=(12., 0.))[0])
        self.assertEqual(plan(25, 0., tracked=moving, center_nudges_done=0, predictive_lead=True,
                              full_pond_move=True, pond_lead=(20., 0.))[0], (45., 0.))
        # Coastal casts keep their tighter recentre threshold.
        self.assertIsNotNone(plan(25, 0., tracked=still, center_nudges_done=0, predictive_lead=True)[0])

    def test_pond_tolerances_are_measured_in_16x9_reference_pixels(self):
        plan = cv._plan_verified_center_nudge
        still = cv._TrackedFish.from_live(self.fish, 0.)
        # 16:10 squeezes y by 0.9 and 21:9 squeezes x by 0.744 after normalization.
        for scale, edge, expect_nudge in (
            ((1.0, 0.9), (0., 34.), False),    # 37.8 reference px
            ((1.0, 0.9), (0., 38.), True),     # 42.2 reference px
            ((0.744, 1.0), (31., 0.), True),   # 41.7 reference px
            ((0.744, 1.0), (29., 0.), False),  # 39.0 reference px
        ):
            with self.subTest(scale=scale, edge=edge):
                vec = plan(*edge, tracked=still, center_nudges_done=0, predictive_lead=True,
                           full_pond_move=True, pond_lead=(0., 0.), view_scale=scale)[0]
                self.assertEqual(vec is not None, expect_nudge)
        self.assertEqual(cv.capture_view_scale(SimpleNamespace()), (1.0, 1.0))
        rt = SimpleNamespace(capture_horizontal_scale=1.0, capture_vertical_scale=0.9)
        self.assertEqual(cv.capture_view_scale(rt), (1.0, 0.9))
        # A neighbour 110 px away (outside the 87 px gate) looks 82 px away when squeezed on ultrawide.
        target = cv._TrackedFish.from_live(self.fish, 0.)
        neighbour = replace(self.fish, cx=self.fish.cx + 110 * 0.744)
        self.assertTrue(cv._is_pond_target(neighbour, target, (0., 0.), 0.39))
        self.assertFalse(cv._is_pond_target(neighbour, target, (0., 0.), 0.39, (0.744, 1.0)))

    def test_pond_reach_arc_follows_the_normalized_aspect(self):
        from obsyc.agent.inland_fishing_vision import within_pond_cast_reach
        # Find a fish just outside the 16:9 arc straight ahead, then squeeze it as 16:10 would.
        far = next(y for y in range(360, 0, -1) if not within_pond_cast_reach(replace(self.fish, cx=640, cy=y)))
        outside = replace(self.fish, cx=640, cy=far)
        squeezed = replace(outside, cy=360 + (far - 360) * 0.9)
        self.assertTrue(within_pond_cast_reach(squeezed))
        self.assertFalse(within_pond_cast_reach(squeezed, (1.0, 0.9)))
        self.assertEqual(within_pond_cast_reach(outside, (1.0, 1.0)), within_pond_cast_reach(outside))

    def test_patrol_to_occluded_white_ring_leads_on_first_input_only(self):
        for bank in (False, True):
            with self.subTest(bank=bank):
                if bank:
                    self.water[:, 737:] = 0
                clock = [0.0]
                frames = iter([[self.fish], [replace(self.fish, cx=720)], []])
                scan, patrol = _track_pond_scans(self.tracker, lambda _: next(frames),
                                                lambda *_: [replace(self.fish, cx=680)])
                hit = replace(self.ring, state="hit", cx=720 if bank else 740, transitions=0)
                rings = iter([self.ring, hit, hit])
                sends = []
                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: self.frame, sleep=lambda _: None, log=lambda *a, **kw: None)
                with (
                    patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
                    patch("obsyc.agent.navigation.controller.relative_camera",
                          side_effect=lambda _, x, y, **kw: sends.append((x, y))),
                    patch.object(fishing_vision, "set_left_hold", return_value=True),
                ):
                    patrol(self.frame, self.water)
                    clock[0] = 0.25
                    initial = scan(self.frame)[0]
                    clock[0] = 0.5
                    self.tracker.begin_flick(rt, "pond")
                    result = cv.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),
                        SimpleNamespace(tool_tab_ready=False), initial_target=initial, tracker=self.tracker,
                        fish_detector=scan, direct_first_move=True, verify_fish_before_release=True,
                        predictive_lead=True,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertAlmostEqual(sum(x for x, _ in sends) / 3.2, hit.cx - 500, delta=0.5)
                self.assertEqual(self.tracker._flick_trial.best, [None, None])
                self.tracker = cv.CoastalAdaptiveTracker()
