from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent import coastal_vision as cv
from obsyc.agent import fishing_vision as fv
from obsyc.agent.adaptive_flick import AdaptiveProfile, AxisResponse, camera_shift, raw_size, scene_sample
from obsyc.agent.flick_calibration import AdaptiveCalibration, FlickCalibration, FlickModel, Sample
from obsyc.agent.game_view import GameViewport


def ring(x: int, y: int, state: str = 'miss') -> cv.CastReticle:
    return cv.CastReticle(state, x, y, 0.95, 0.9, 0, 180)


def background():
    rng = np.random.default_rng(7)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x, y in rng.integers((80, 80), (1200, 640), size=(320, 2)):
        cv2.circle(frame, (int(x), int(y)), int(rng.integers(3, 14)), (100, 180, 220), -1)
    return frame


class AdaptiveFlickTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        local = patch('obsyc.agent.flick_calibration.app_root', return_value=Path(temp.name))
        local.start()
        self.addCleanup(local.stop)
        self.runtime = SimpleNamespace(
            frame_viewport=GameViewport((1920, 1080), 0, 1080), stopped=False, log=Mock(),
            capture_vertical_scale=1.0, controller=SimpleNamespace(resolution=(1920, 1080)), sleep=Mock(),
        )

    def test_diagonal_pond_edge_and_no_false_bank_in_open_water(self):
        from obsyc.agent.adaptive_flick import bank_offset
        y, x = np.indices((720, 1280))
        # Like the reported slope: grass below-left, water above-right.
        water = (x - y >= 300).astype(np.uint8)
        shift = bank_offset(water, 710, 400)
        self.assertIsNotNone(shift)
        dx, dy = shift
        self.assertGreater(dx, 0)
        self.assertLess(dy, 0)
        self.assertLessEqual(dx*dx + dy*dy, 27*27)
        self.assertIsNone(bank_offset(water, 810, 400))
        self.assertIsNone(bank_offset(water, 670, 400))
        self.assertIsNone(bank_offset(None, 710, 400))
        self.assertIsNone(bank_offset(water, 10, 10))
        pond = np.ones_like(water)
        pond[390:410, 700:720] = 0
        self.assertIsNone(bank_offset(pond, 710, 400))
        pond.fill(0)
        pond[:, 705:715] = 1
        self.assertIsNone(bank_offset(pond, 710, 400))

    def test_endpoint_water_exception_does_not_cross_land(self):
        from obsyc.agent.inland_fishing_vision import is_fish_separated_by_land_barrier as blocked
        mask = np.zeros((720, 1280), np.uint8)
        mask[:, 780:] = 255
        fish = cv.FishShadow(781, 420, 500, 90, (760, 400, 42, 40), 141)
        self.assertTrue(blocked(fish, mask, player_xy=(640, 420)))
        self.assertFalse(blocked(fish, mask, player_xy=(640, 420), bank_aware=True))
        self.assertTrue(blocked(replace(fish, cx=778), mask, player_xy=(640, 420), bank_aware=True))
        self.assertTrue(blocked(fish, mask, player_xy=(550, 420), bank_aware=True))
        mask[:, 665:700] = 255
        self.assertTrue(blocked(replace(fish, cx=810), mask, player_xy=(640, 420), bank_aware=True))

    def test_bank_exception_is_opt_in_during_patrol_selection(self):
        from obsyc.agent.action.inland_lake_fishing import _select_ready_inland_fishes
        mask = np.zeros((720, 1280), np.uint8)
        mask[:, 780:] = 255
        fish = cv.FishShadow(781, 420, 500, 90, (760, 400, 42, 40), 141)
        args = dict(frame=background(), seg_res=None, water_mask=mask, approach_shore=False, plan_frame=Mock())
        self.assertEqual(_select_ready_inland_fishes([fish], **args), ([], None))
        self.assertEqual(_select_ready_inland_fishes([fish], bank_aware=True, **args), ([fish], None))

    def test_camera_compensation_applies_once_and_respects_chunk_budget(self):
        profile = AdaptiveProfile('pond', None)
        profile.x = AxisResponse(8, True)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        start = ring(400, 320)
        servo.limit_time(0.08)
        self.assertEqual(servo.approach_move(start, 900, 320, 500, direct=True), (460, 0))
        servo.send_split(object(), start, 320, 0, move_fn=lambda *a, **kw: True)
        servo.shift = (35, 0)
        self.assertFalse(servo.awaiting_response(ring(475, 320), bg_shift=(35, 0)))
        self.assertTrue(servo.awaiting_response(ring(435, 320), bg_shift=(35, 0)))

    def test_pond_scan_preserves_real_fish_and_updates_bank_after_camera_pan(self):
        from obsyc.agent.action.inland_lake_fishing import _make_pond_aim_scan
        mask = np.zeros((720, 1280), np.uint8)
        mask[:, 780:] = 255
        fish = cv.FishShadow(787, 430, 500, 90, (767, 415, 40, 30), 147)
        segment = Mock(side_effect=[SimpleNamespace(water_px=50000, water_mask=mask),
                                    SimpleNamespace(water_px=50000, water_mask=np.ones_like(mask))])
        scan = _make_pond_aim_scan(segment, lambda img, water: [fish])
        img = background()
        found = scan(img)[0]
        self.assertGreater(found.bank_offset[0], 0)
        self.assertEqual(found.cx, fish.cx)
        self.assertIsNone(fish.bank_offset)
        self.assertIsNone(scan(img)[0].bank_offset)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        servo.bank = found.bank_offset
        servo.lead = (-20, 10)
        self.assertGreater(servo.approach_move(ring(788, 430), 787, 430, 1, center=True)[0], 0)
        phase = cv._MicroProbing(cv._TrackedFish.from_live(found, 1), (787, 430), 1, step=1)
        for step in range(1, 7):
            self.assertGreater(servo.probe_move(ring(787, 430), replace(phase, step=step))[0], 0)
        servo.clear_history()
        self.assertIsNone(servo.bank)

    def test_straight_burst_stops_without_coasting_and_can_restart(self):
        from obsyc.agent.adaptive_flick import SwimTrack
        track = SwimTrack()
        for travel in (0, 2, -1):
            track.update(travel, 0, .3, latency=.3, inferred=False)
            self.assertEqual(track.ahead, (0, 0))
        track.update(60, 0, .3, latency=.3, inferred=False)
        self.assertEqual(track.ahead, (15, 0))
        track.update(60, 0, .3, latency=.3, inferred=False)
        self.assertAlmostEqual(track.ahead[0], 52.8)
        track.update(1, 0, .3, latency=.3, inferred=False)
        self.assertEqual(track.ahead, (0, 0))
        track.update(0, -45, .3, latency=.3, inferred=True)
        self.assertEqual(track.ahead, (0, -9))
        track.update(0, -45, .3, latency=.3, inferred=True)
        self.assertAlmostEqual(track.ahead[1], -30.6)
        track.update(0, -45, 1.2, latency=.3, inferred=True)
        self.assertEqual(track.samples, 0)

    def test_inferred_swim_requires_calibration_and_does_not_train_gain(self):
        from obsyc.agent.adaptive_flick import SwimTrack
        profile = AdaptiveProfile('pond', None)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        self.assertIsNone(servo.swim)
        servo.swim = SwimTrack()
        water = np.ones((720, 1280), np.uint8)
        frame = np.zeros((720, 1280, 3), np.uint8)
        fish = cv.FishShadow(700, 300, 450, 90, (680, 290, 40, 20), 240)
        old = cv._TrackedFish.from_live(fish, 1)
        def poll(x, *, crowded=False, bank=False, registered=False):
            servo.prepare_sample(frame, ring(400, 300), eligible=True, reference=old)
            servo.send_split(object(), ring(400, 300), 320, 0, move_fn=lambda *a, **kw: True)
            end = ring(450, 300)
            servo.measure(frame)
            if registered:
                servo.shift = (-30, 0)
            servo.observe_move(frame, end, direct=False)
            current = replace(fish, cx=x)
            visible = [current, replace(current, cx=x+50)] if crowded else [current]
            servo.bank = (15, 0) if bank else None
            servo.predict_swim(end, cv._TrackedFish.from_live(current, 1.3), visible, 1.3, water, self.runtime)
            servo.observe_target(end, current, visible, 1.3, self.runtime)
            return servo.lead[0]
        self.assertEqual(poll(710), 0)
        servo.x, servo.y = AxisResponse(4, True), AxisResponse(7, True)
        servo._refresh_gains()
        self.assertGreater(poll(710), 0)
        self.assertGreater(poll(710), 10)
        self.assertEqual(servo.x.gain, 4)
        self.assertIsNone(servo.x.candidate)
        self.assertEqual(poll(670), 0)
        self.assertGreater(poll(710, registered=True), 0)
        self.assertEqual(poll(710, crowded=True), 0)
        self.assertEqual(poll(710, bank=True), 0)
        servo.clear_history()
        self.assertEqual(servo.swim.samples, 0)

    def test_recheck_uses_observation_time_and_keeps_straight_swim_until_stop(self):
        from obsyc.agent.adaptive_flick import SwimTrack
        profile = AdaptiveProfile('pond', None)
        profile.x, profile.y = AxisResponse(4, True), AxisResponse(6, True)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        servo.swim = SwimTrack()
        frame = background()
        wet = np.ones((720, 1280), np.uint8)
        fish = cv.FishShadow(600, 320, 500, 90, (580, 305, 40, 30), 200, lead_water=wet)
        origin = cv._TrackedFish.from_live(fish, 1)
        for i, x in enumerate((640, 680, 680)):
            start = ring(450 + 40*i, 320, 'hit' if i else 'miss')
            end = ring(start.cx + 40, 320, 'hit')
            servo.prepare_sample(frame, start, eligible=True, reference=origin)
            servo.send_split(object(), start, 160, 0, move_fn=lambda *a, **kw: True)
            servo.observe_move(frame, end, direct=False)
            current = replace(fish, cx=x)
            when = 1.4 + i*.4
            self.runtime.capture = lambda: frame
            check = cv._confirm_verified_hit(
                ret=end, phase=cv._ApproachTarget(target=origin), now_t=when-.05,
                aim_deadline=10, center_nudges_done=0, quality_policy='all', runtime=self.runtime,
                servo=servo, evidence=cv._AimEvidence(frame), detect_reticle=lambda *_: end,
                scan_fish=lambda *_: [current], abort_check=None, move_fn=Mock(), monotonic_fn=lambda: when,
            )
            self.assertIsInstance(check, cv._RecheckContinue)
            self.assertEqual(check.now_t, when)
            origin = check.phase.target
            self.assertEqual(servo.swim.samples, (1, 2, 0)[i])
            self.assertFalse(servo.has_motion_sample(end))
            if i < 2:
                self.assertGreater(servo.lead[0], (0, 15)[i])
            else:
                self.assertEqual(servo.lead, (0, 0))

    def test_twentieth_cast_jump_is_not_a_swimming_velocity(self):
        from obsyc.agent.adaptive_flick import SwimTrack
        profile = AdaptiveProfile('pond', None)
        profile.x, profile.y = AxisResponse(4.31, True), AxisResponse(5.46, True)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        servo.swim = SwimTrack()
        frame = np.zeros((720, 1280, 3), np.uint8)
        fish = cv.FishShadow(714, 634, 500, 90, (694, 619, 40, 30), 200)
        start, end = ring(792, 333), ring(743, 468, 'hit')
        servo.prepare_sample(frame, start, eligible=True, reference=cv._TrackedFish.from_live(fish, 1))
        servo.send_split(object(), start, -331, 1615, move_fn=lambda *a, **kw: True)
        servo.observe_move(frame, end, direct=True)
        new = replace(fish, cx=758, cy=338)
        servo.resume_recheck(frame, end, cv._TrackedFish.from_live(new, 1.68), [new],
                             np.ones((720, 1280), np.uint8), self.runtime)
        self.assertEqual(servo.swim.samples, 0)
        self.assertEqual(servo.lead, (0, 0))
        self.assertIn('预判跳过', self.runtime.log.call_args.args[0])

    def test_prediction_requires_water_along_the_whole_path(self):
        from obsyc.agent.adaptive_flick import safe_lead
        wet = np.ones((720, 1280), np.uint8)
        self.assertEqual(safe_lead(wet, 500, 300, (50, 0)), (50, 0))
        wet[:, 525:529] = 0
        self.assertEqual(safe_lead(wet, 500, 300, (50, 0)), (0, 0))
        self.assertEqual(safe_lead(None, 500, 300, (50, 0)), (0, 0))

    def test_motion_switch_is_opt_in_and_adaptive_only(self):
        import json
        opts = json.loads((Path(__file__).parents[1]/'tasks/Fishing.json').read_text(encoding='utf8'))['option']
        for action in ('CoastalFishing', 'InlandLakeFishing'):
            key = action + '_MotionLead'
            for case in opts[action+'_CastStrategy']['cases']:
                self.assertEqual(key in case.get('option', []), case['name'] == 'adaptive_flick')
            self.assertEqual(opts[key]['default_case'], 'No')
            for case in opts[key]['cases']:
                params = case['pipeline_override']['Obsyc_'+action]['custom_action_param']
                self.assertIs(params['motion_lead'], case['name'] == 'Yes')

    def test_background_pan_and_unreliable_texture(self):
        frame = background()
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 32], [0, 1, -18]]), (1280, 720))
        shift = camera_shift(scene_sample(frame), scene_sample(shifted), (420, 340))
        self.assertIsNotNone(shift)
        np.testing.assert_allclose(shift, (32, -18), atol=1.0)
        blank = scene_sample(np.zeros_like(frame))
        self.assertIsNone(camera_shift(blank, blank, (420, 340)))

    def test_motion_compensation_scaling_and_rejected_samples(self):
        frame = background()
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 32], [0, 1, -18]]), (1280, 720))
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 0.9, AdaptiveProfile('pond', None))
        start = ring(420, 340)
        for _ in range(2):
            servo.prepare_sample(frame, start, eligible=True)
            servo.send_split(object(), start, 240, -180, move_fn=lambda *a, **kw: True)
            servo.observe_move(shifted, ring(512, 292), direct=True)
        self.assertAlmostEqual(servo.x.gain, 4.0, delta=0.05)
        self.assertAlmostEqual(servo.y.gain, 5.4, delta=0.05)
        self.assertAlmostEqual(servo.gain_y, 6.0, delta=0.05)
        for eligible, result, sent in [(False, ring(490, 360), True), (True, ring(450, 360, 'red'), True),
                                       (True, start, True), (True, ring(480, 390), False)]:
            servo.prepare_sample(frame, start, eligible=eligible)
            servo.send_split(object(), start, 240, 180, move_fn=lambda *a, **kw: sent)
            servo.observe_move(frame, result, direct=False)
            self.assertIsNone(servo.x.candidate)
            self.assertIsNone(servo.y.candidate)

    def test_change_requires_agreement_and_rejects_wrong_direction(self):
        axis = AxisResponse(4.0, True)
        for travel in (0, -60, 5, 900):
            self.assertFalse(axis.observe(240, travel, 1.0))
            self.assertIsNone(axis.candidate)
        self.assertFalse(axis.observe(240, 30, 1.0))
        self.assertEqual(axis.gain, 4.0)
        self.assertLessEqual(axis.working_gain, 6.4)
        self.assertTrue(axis.observe(320, 40, 1.0))
        self.assertEqual(axis.gain, 8.0)
        self.assertTrue(axis.observe(-200, -25, 1.0))

    def test_cache_isolation_restart_and_discard_interrupted_trial(self):
        original = FlickCalibration(('pond', 1920, 1080))
        model = FlickModel()
        trial = model.snapshot()
        trial.best[1] = Sample(540, 60, 0, 160, 2, True)
        model.commit(trial, True)
        self.assertTrue(original.save(model))
        profile = AdaptiveProfile('pond', (1920, 1080))
        x, y = profile.begin()
        self.assertFalse(x.confirmed)
        x.observe(240, 60, 1.0)
        profile.commit(self.runtime, x, y)
        self.assertIsNone(AdaptiveProfile('pond', (1920, 1080)).x.candidate)
        x, y = profile.begin()
        x.observe(240, 60, 1.0)
        profile.commit(self.runtime, x, y)
        for mode, size in [('coastal', (1920, 1080)), ('pond', (1280, 720))]:
            self.assertFalse(AdaptiveProfile(mode, size).x.confirmed)
        x, y = profile.begin()
        y.observe(240, 30, 1.0)
        y.observe(240, 30, 1.0)
        self.runtime.stopped = True
        profile.commit(self.runtime, x, y)
        self.runtime.stopped = False
        self.runtime.controller.resolution = (1280, 720)
        profile.commit(self.runtime, x, y)
        self.assertFalse(profile.y.confirmed)
        self.assertEqual(AdaptiveCalibration(('pond', 1920, 1080)).load(), (4, None))
        self.assertEqual(original.load().axes, model.axes)

    def test_failed_long_move_forces_a_bounded_probe_without_discarding_saved_gain(self):
        profile = AdaptiveProfile('pond', (1920, 1080))
        profile.commit(self.runtime, AxisResponse(7.5, True), AxisResponse())
        profile.probe_next = True
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1.0, profile)
        dx, dy = servo.approach_move(ring(400, 340), 900, 340, 500, direct=True)
        self.assertEqual((dx, dy), (320, 0))
        self.assertEqual(AdaptiveProfile('pond', (1920, 1080)).x.gain, 7.5)

    def test_raw_size_cache_does_not_alias_normalized_screenshot(self):
        self.runtime.controller.resolution = (2560, 1440)
        self.runtime.frame_viewport = GameViewport((1280, 720), 0, 720)
        self.assertEqual(raw_size(self.runtime), (2560, 1440))
        profile = AdaptiveProfile('pond', raw_size(self.runtime))
        self.assertEqual(profile.x.gain, 6.4)
        self.assertEqual(profile.cache.path.name, 'adaptive_pond-2560x1440.json')
        profile.commit(self.runtime, AxisResponse(13.33, True), AxisResponse(40, True))
        self.assertFalse(profile.cache.save((41, 7), (True, True)))
        self.assertEqual(AdaptiveProfile('pond', (2560, 1440)).cache.load(), (13.33, 40))
        normalized = AdaptiveProfile('pond', (1280, 720))
        self.assertFalse(normalized.x.confirmed)
        normalized.cache.path.write_text('{"version":2,"x":5.5,"y":7.0}')
        self.assertIsNone(normalized.cache.load())
        original = FlickCalibration(('pond', 2560, 1440))
        original.path.write_text('{"version":2,"x":13.33,"y":7.0}')
        self.assertIsNone(original.load())
        self.runtime.controller.resolution = (0, 0)
        self.assertIsNone(raw_size(self.runtime))
        self.assertIsNone(AdaptiveProfile('pond', raw_size(self.runtime)).cache)

    def test_high_gain_and_interleaved_noisy_measurements(self):
        axis = AxisResponse()
        self.assertFalse(axis.observe(-240, -18, 1.0))
        self.assertFalse(axis.observe(-240, -40, 1.0))
        self.assertTrue(axis.observe(240, 19, 1.0))
        self.assertTrue(axis.ready)
        self.assertAlmostEqual(axis.gain, 13, delta=0.1)
        for _ in range(2):
            axis.observe(240, 6, 1.0)
        self.assertEqual(axis.gain, 40)
        self.assertFalse(axis.observe(420, 10, 1.0))
        self.assertTrue(axis.ready)

    def test_known_vertical_gain_unblocked_by_unknown_x_and_vice_versa(self):
        profile = AdaptiveProfile('pond', (2560, 1440))
        profile.y = AxisResponse(6.55, True)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        # Observed in the original test run, which sent (81, -240).
        dx, dy = servo.approach_move(ring(350, 458), 410, 350, 123, direct=True)
        self.assertEqual((dx, dy), (230, -697))
        chunks = cv._split_reticle_move(dx, dy, max_dx_chunk=460)
        self.assertTrue(all(abs(x) <= 460 and abs(y) <= 260 for x, y in chunks))
        self.assertEqual(sum(y for _, y in chunks), dy)
        profile.x, profile.y = AxisResponse(12, True), AxisResponse()
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        self.assertEqual(servo.approach_move(ring(400, 400), 600, 200, 283, direct=True), (2364, -384))

    def test_compensated_response_before_timeout_and_camera_only_motion(self):
        frame = background()
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        start = ring(451, 356)
        servo.prepare_sample(frame, start, eligible=True)
        servo.send_split(object(), start, 24, 240, move_fn=lambda *a, **kw: True)
        # Camera pan alone must not acknowledge a pending command.
        servo.measure(cv2.warpAffine(frame, np.float32([[1, 0, 48], [0, 1, 32]]), (1280, 720)))
        self.assertTrue(servo.awaiting_response(ring(499, 388)))
        # The screen y barely moves while the camera moves up by 36px.
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 44], [0, 1, -36]]), (1280, 720))
        servo.measure(shifted)
        self.assertFalse(servo.awaiting_response(ring(499, 354)))
        self.assertGreater(servo.response(ring(499, 354))[2], 33)
        servo.clear_history()
        self.assertIsNone(servo.shift)

    def test_region_model_needs_repeated_and_separated_evidence(self):
        axis = AxisResponse(8, True)
        for _ in range(3):
            axis.record_region((210, 120), 9.5)
        self.assertEqual(axis.gain_at(210, 120), 8)
        for _ in range(3):
            axis.record_region((210, 600), 6.5)
        self.assertGreater(axis.gain_at(210, 120), 8)
        self.assertLess(axis.gain_at(210, 600), 8)
        self.assertEqual(axis.gain_at(1000, 300), 8)
        profile = AdaptiveProfile('pond', None)
        profile.x = axis
        x, _ = profile.begin()
        x.record_region((210, 120), 8)
        self.assertEqual(len(axis.cells[(0, 0)]), 3)

    def test_short_tracking_and_motion_prediction_guards(self):
        frame = background()
        frame[260:340, 770:870] = 160
        cv2.ellipse(frame, (820, 300), (18, 10), 20, 0, 360, (20, 20, 20), -1)
        shifted = frame.copy()
        shifted[260:340, 770:870] = 160
        cv2.ellipse(shifted, (832, 304), (18, 10), 20, 0, 360, (20, 20, 20), -1)
        target = cv._TrackedFish.from_live(cv.FishShadow(820, 300, 500, 70, (802, 290, 36, 20), 200), 1)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        start = ring(380, 300)
        servo.prepare_sample(frame, start, eligible=True)
        servo.send_split(object(), start, 200, 0, move_fn=lambda *a, **kw: True)
        servo.measure(shifted)
        local = servo.track_local(target, ring(510, 300), 1.2)
        self.assertIsNotNone(local)
        self.assertEqual((local.cx, local.cy), (832, 304))
        self.assertIsNone(servo.track_local(target, ring(510, 300), 1.2))
        self.assertIsNone(servo.track_local(target, ring(805, 300), 1.2))
        old = replace(target, vel_samples=1, vx=100)
        new = replace(old, x=850, last_seen_at=1.3, vx=180, vel_samples=2)
        servo.update_lead(old, new, 1.3)
        self.assertEqual(servo.lead, (20, 0))
        servo.update_lead(old, replace(new, x=790), 1.3)
        self.assertEqual(servo.lead, (0, 0))
        servo.update_lead(old, new, 1.5)
        self.assertEqual(servo.lead, (0, 0))

    def test_mask_reused_only_for_same_camera_and_fresh_fish_detection(self):
        from obsyc.agent.action.inland_lake_fishing import _make_pond_aim_scan
        segment = Mock(return_value=SimpleNamespace(water_px=3000, water_mask=np.ones((720, 1280))))
        detect = Mock(return_value=[])
        scan = _make_pond_aim_scan(segment, detect)
        img = background()
        for _ in range(3):
            scan(img)
        self.assertEqual(segment.call_count, 1)
        scan(img)
        img.fill(180)
        scan(img)
        self.assertEqual(segment.call_count, 3)
        self.assertEqual(detect.call_count, 5)

    def test_bobber_feedback_rejects_outliers_and_requires_consistent_landings(self):
        profile = AdaptiveProfile('pond', None)
        frame = background()
        for _ in range(2):
            profile.record_landing(scene_sample(frame), frame, (380, 320), (398, 320))
        self.assertEqual(profile.landing_bias(), (0, 0))
        profile.record_landing(scene_sample(frame), frame, (380, 320), (398, 320))
        self.assertAlmostEqual(profile.landing_bias()[0], 9, delta=0.1)
        profile.record_landing(scene_sample(frame), frame, (380, 320), (362, 320))
        self.assertEqual(profile.landing_bias(), (0, 0))

    def test_large_stable_lock_centers_once_without_overshooting(self):
        profile = AdaptiveProfile('pond', None)
        profile.x, profile.y = AxisResponse(4.55, True), AxisResponse(6.61, True)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, profile)
        opts = dict(drift=2.0, isolated=True, ordinary=True, confidence=0.85)
        for gap in (29, 34, 39, 55, 59, 69, 71, 75, 79):
            step = servo.center_step((gap, 0), **opts)
            self.assertLessEqual(step, 0.80)
            self.assertLessEqual(step * gap, 50.001)
            if gap >= 55:
                self.assertGreater(step * gap, 30)
            else:
                self.assertAlmostEqual(step, 0.70)
        for key, value in [('drift', 10), ('isolated', False), ('ordinary', False), ('confidence', 0.4)]:
            self.assertAlmostEqual(servo.center_step((60, 0), **{**opts, key: value}), 0.5)
        servo.y.candidate = 9.0
        self.assertAlmostEqual(servo.center_step((36, 48), **opts), 0.5)
        self.assertGreater(servo.center_step((60, 0), **opts), 0.5)

    def test_stale_pre_pan_target_does_not_get_six_blind_probes(self):
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        fish = cv.FishShadow(752, 444, 400, 90, (732, 429, 40, 30), 110)
        old = replace(cv._TrackedFish.from_initial(fish, 0), first_snap_miss_streak=5)
        for active, should_stop in [(old, True), (cv._TrackedFish.from_live(fish, 1), False)]:
            phase = cv._MicroProbing(active, (752, 444), 1.0, step=1)
            result = cv._compute_steering_step(
                phase, ring(749, 426), servo, predictive_lead=False,
                evidence=cv._AimEvidence(background()), runtime=self.runtime, direct_first_move=False,
            )
            self.assertEqual(isinstance(result, cv._ExitNeedCancelPull), should_stop)

    def test_high_gain_nudge_waits_for_delayed_solid_ring_without_resending(self):
        from obsyc.agent.task_control import task_time

        tracker = cv.CoastalAdaptiveTracker()
        profile = tracker.adaptive_profile = AdaptiveProfile('pond', (1920, 1080))
        profile.y = AxisResponse(40, True)
        fish = cv.FishShadow(500, 300, 360, 80, (480, 285, 40, 30), 200, False, 'ai_fish')
        now = 0.0
        inputs = []
        frame = background()

        def advance(seconds):
            nonlocal now
            now += seconds

        def send(_ctrl, dx, dy, **kwargs):
            inputs.append((now, dx, dy))
            return True

        def detect(*args, **kwargs):
            # The same solid ring persists for a few frames after the last chunk.
            y = 340 if not inputs or now < inputs[-1][0] + 0.18 else 312
            return ring(500, y, 'hit')

        self.runtime.sleep = advance
        self.runtime.capture = lambda: frame
        with (
            patch.object(task_time, 'monotonic', side_effect=lambda: now),
            patch('obsyc.agent.navigation.controller.relative_camera', side_effect=send),
            patch.object(fv, 'set_left_hold'),
        ):
            result = cv.aim_and_cast_reticle(
                self.runtime, SimpleNamespace(release=Mock(), check=Mock()),
                SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                ocean_side='right', initial_target=fish, tracker=tracker, fish_detector=lambda _: [fish],
                direct_first_move=True, verify_fish_before_release=True, adaptive_mode='pond',
            )
        self.assertEqual(result.status, 'hit_cast')
        self.assertEqual(result.drop_xy, (500, 312))
        self.assertEqual(sum(dy for _, _, dy in inputs), -1120)
        self.assertTrue(all(dx == 0 and -260 <= dy < 0 for _, dx, dy in inputs))
        self.assertEqual(profile.y.gain, 40)

    def test_featureless_water_without_reference_never_learns_screen_travel(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('coastal', None))
        for index in range(3):
            start = ring(400, 360)
            servo.prepare_sample(frame, start, eligible=True)
            servo.send_split(object(), start, 240, 0, move_fn=lambda *a, **kw: True)
            servo.observe_move(frame, ring(440, 360), direct=index == 0)
            self.assertFalse(servo.x.ready)
            self.assertIsNone(servo.x.candidate)

    def test_follow_camera_learns_from_error_not_raw_ring_travel(self):
        # Two adjacent corrections from V2 pond log. Camera motion halved the
        # apparent X response and V2 learned ~10 instead of ~5 counts per pixel.
        frame = np.zeros((720, 1280, 3), np.uint8)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', (2560, 1440)))
        for x, y, fx, fy, rx, ry, tx, ty, dy in [
            (697, 256, 995, 238, 745, 254, 952, 246, -101),
            (745, 254, 952, 246, 789, 256, 901, 250, -15),
        ]:
            fish = cv.FishShadow(fx, fy, 400, 90, (fx-20, fy-15, 40, 30), 100)
            old = cv._TrackedFish.from_live(fish, 1.0)
            new = replace(fish, cx=tx, cy=ty)
            start, end = ring(x, y), ring(rx, ry)
            servo.prepare_sample(frame, start, eligible=True, reference=old)
            servo.send_split(object(), start, 460, dy, move_fn=lambda *a, **kw: True)
            servo.observe_move(frame, end, direct=False)
            servo.observe_target(end, new, [new], 1.33, self.runtime)
            servo.observe_target(end, new, [new], 1.33, self.runtime)
            self.assertEqual(servo.x.ready, x == 745)
        self.assertAlmostEqual(servo.x.gain, (460/91 + 460/95)/2, places=3)
        self.assertIsNone(servo.y.candidate)
        self.assertTrue(servo.x.relative_only)
        self.assertLessEqual(servo.approach_move(end, 1250, 256, 461, direct=True)[0], 4 * 460)

    def test_ambiguous_stale_and_reversed_fish_motion_do_not_teach_gain(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        start, end = ring(350, 300), ring(394, 300)
        fish = cv.FishShadow(650, 300, 450, 91, (630, 285, 40, 30), 200)
        old = cv._TrackedFish.from_live(fish, 1.0)
        for new, at, ambiguous in [
            (replace(fish, cx=600), 1.33, True), (replace(fish, cx=600), 2.0, False),
            (replace(fish, cx=730), 1.3, False), (replace(fish, is_gold=True), 1.3, False),
            (replace(fish, area_px=1200), 1.3, False), (replace(fish, cx=480), 1.3, False),
        ]:
            servo.prepare_sample(frame, start, eligible=True, reference=old)
            servo.send_split(object(), start, 460, 0, move_fn=lambda *a, **kw: True)
            servo.observe_move(frame, end, direct=False)
            servo.observe_target(end, new, [new, fish] if ambiguous else [new], at, self.runtime)
            self.assertIsNone(servo.x.candidate)
            self.assertFalse(servo.x.confirmed)

    def test_camera_recovery_requires_unique_fresh_target_and_distance_reduction(self):
        servo = cv._AdaptiveReticleServo(cv.CoastalAdaptiveTracker(), 1, AdaptiveProfile('pond', None))
        start = ring(359, 485)
        fish = cv.FishShadow(250, 552, 500, 90, (230, 537, 40, 30), 180)
        old = cv._TrackedFish.from_live(fish, 1.0)
        servo.prepare_sample(background(), start, eligible=True, reference=old)
        servo.send_split(object(), start, -220, 130, move_fn=lambda *a, **kw: True)
        ret = ring(369, 461)
        current = replace(fish, cx=326, cy=508)
        self.assertTrue(servo.awaiting_response(ret))
        self.assertTrue(servo.recovered_progress(ret, [current], 1.55))
        self.assertFalse(servo.recovered_progress(ret, [current, fish], 1.55))
        self.assertFalse(servo.recovered_progress(ret, [current], 2.0))
        self.assertFalse(servo.recovered_progress(ret, [fish], 1.55))
        self.assertFalse(servo.recovered_progress(ret, [replace(fish, cx=260, cy=528)], 1.55))
        servo.clear_history()
        self.assertFalse(servo.recovered_progress(ret, [current], 1.55))

    def test_previous_screen_only_cache_is_ignored(self):
        cache = AdaptiveCalibration(('pond', 2560, 1440))
        cache.path.parent.mkdir(parents=True, exist_ok=True)
        cache.path.write_text('{"version":3,"x":10.15,"y":11.75}')
        self.assertIsNone(cache.load())
        self.assertTrue(cache.save((5.0, 6.8), (True, True)))
        self.assertEqual(AdaptiveProfile('pond', (2560, 1440)).cache.load(), (5.0, 6.8))

    def test_virtual_device_feedback_converges_without_mutating_original_tracker(self):
        for gain, size in [(3.2, (1280, 720)), (4.0, (1920, 1080)), (6.0, (2560, 1440)), (8.0, (3840, 2160))]:
            with self.subTest(gain=gain):
                self.runtime.frame_viewport = GameViewport((1280, 720), 0, 720)
                self.runtime.controller.resolution = size
                self._check_device(gain)

    def _check_device(self, gain: float):
        frame = background()
        tracker = cv.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(8.9, 9.2)
        fish = cv.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, 'ai_fish')
        position = [500.0]
        tick = [0]
        moves = []

        def capture():
            tick[0] += 1
            frame[0, 0] = tick[0] % 255
            return frame

        def detect(*args, **kwargs):
            x = round(position[0])
            return ring(x, 340, 'hit' if abs(900 - x) < 26 else 'miss')

        def send(_ctrl, dx, dy, **_kwargs):
            moves.append((tick[0], dx, dy))
            position[0] += dx / gain
            return True

        self.runtime.capture = capture
        for warm in (False, True):
            position[0] = 500
            moves.clear()
            with (
                patch('obsyc.agent.navigation.controller.relative_camera', side_effect=send),
                patch.object(fv, 'set_left_hold') as hold,
            ):
                result = cv.aim_and_cast_reticle(
                    self.runtime, SimpleNamespace(release=Mock(), check=Mock()),
                    SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                    ocean_side='right', initial_target=fish, tracker=tracker, fish_detector=lambda _: [fish],
                    direct_first_move=True, verify_fish_before_release=True, adaptive_mode='pond',
                )
            self.assertEqual(result.status, 'hit_cast')
            self.assertFalse(hold.call_args.args[1])
            self.assertEqual(tracker.reticle_gain, (8.9, 9.2))
            self.assertTrue(all(abs(dx) <= 460 and dy == 0 for _, dx, dy in moves))
            intervals = len({tick for tick, _, _ in moves})
            if not warm:
                self.assertLessEqual(sum(dx for tick, dx, _ in moves if tick == moves[0][0]),
                                     320 * self.runtime.controller.resolution[0] / 1280)
                self.assertEqual(intervals, 3)
                self.assertTrue(tracker.adaptive_profile.x.confirmed)
            else:
                self.assertEqual(intervals, 1)
