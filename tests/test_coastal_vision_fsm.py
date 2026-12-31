from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent import fishing_vision as fv_mod


class CoastalAdaptiveTrackerEncapsulationTests(unittest.TestCase):
    def test_coupled_fields_are_read_only_and_transitions_enforce_bounds(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker(global_scale=0.1)
        self.assertEqual(tracker.global_scale, tracker.MIN_SCALE)
        self.assertIsNone(tracker.reticle_gain)
        self.assertEqual(tracker.verify_reject_streak, 0)
        self.assertEqual(tracker.last_ocean_mode, "init")

        for attr, value in (
            ("global_scale", 1.0),
            ("reticle_gain", (3.0, 3.0)),
            ("verify_reject_streak", 2),
            ("last_ocean_mode", "static"),
            ("ema_v", 50.0),
            ("fallback_streak", 1),
            ("hit_count", 1),
            ("false_positive_count", 1),
        ):
            with self.assertRaises(AttributeError):
                setattr(tracker, attr, value)

        with self.assertRaises(TypeError):
            tracker.branch_bias["primary"] = 9.0  # type: ignore[index]

        tracker.record_reticle_gain(0.05, 99.0)
        self.assertEqual(tracker.reticle_gain, (0.5, 10.0))

        tracker.observe_ai_ocean(has_ocean=True)
        self.assertEqual(tracker.last_ocean_mode, "ai_seg")
        tracker.observe_ai_ocean(has_ocean=False)
        self.assertEqual(tracker.last_ocean_mode, "ai_lost")

        cand = cv_mod.FishShadow(400.0, 300.0, 220, 45.0, (380, 285, 40, 30), 180.0, False, "day_neutral")
        self.assertIsNone(tracker.record_verify_result(verified=False, candidate=cand, now=1.0))
        self.assertEqual(tracker.verify_reject_streak, 1)
        self.assertIsNone(tracker.record_verify_result(verified=True, candidate=cand, now=2.0))
        self.assertEqual(tracker.verify_reject_streak, 0)


class RouteRecastTests(unittest.TestCase):
    def test_route_retry_uses_patrol_distance_and_tolerates_a_missed_frame(self) -> None:
        start = cv_mod.FishShadow(870, 182, 500, 40, (850, 167, 40, 30), 330)
        retry = cv_mod.RouteRecast(start, 10.0, 20.0)
        closer = replace(start, cx=840, cy=240, dist_to_player=275)
        self.assertIsNone(retry.observe([closer], 10.0))  # camera change before walking
        self.assertIsNone(retry.observe([], 10.3))
        self.assertIsNone(retry.observe([replace(start, dist_to_player=325)], 10.4))
        self.assertEqual(retry.observe([closer], 10.5), closer)
        self.assertFalse(retry.expired(10.5, 21.0))
        self.assertTrue(retry.expired(11.7, 21.7))
        self.assertTrue(retry.expired(10.0, 24.1))


class ReticleServoAndAimFsmTests(unittest.TestCase):
    def test_live_velocity_seeds_without_bias_and_requires_continuity(self):
        fish = cv_mod.FishShadow(600, 340, 400, 82, (580, 325, 40, 30), 180)
        initial = cv_mod._TrackedFish.from_initial(replace(fish, cx=580), 0)
        live = initial.updated_from_match(fish, 0.25)
        self.assertEqual(live.vel_samples, 0)
        first = live.updated_from_match(replace(fish, cx=620), 0.5)
        self.assertEqual(first.vx, 80)
        self.assertFalse(first.moving)
        target = first.updated_from_match(replace(fish, cx=640), 0.75)
        self.assertEqual(target.lead_offset(enabled=True), (24, 0))
        self.assertEqual(target.lead_offset(enabled=False), (0, 0))
        self.assertFalse(target.after_scan(0.9).moving)
        crowded = cv_mod._refresh_phase_from_scan(
            cv_mod._ApproachTarget(target), cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            [replace(fish, cx=660), replace(fish, cx=675)], 1, track_coastal_target=True,
            quality_policy="all", runtime=SimpleNamespace(),
        )
        assert isinstance(crowded, cv_mod._ApproachTarget)
        self.assertFalse(crowded.target.moving)
        for x in (620, 640, 642, 740):
            self.assertFalse(target.updated_from_match(replace(fish, cx=x), 1).moving)
        self.assertFalse(target.updated_from_match(replace(fish, cx=700), 1.5).moving)
        fast = target.updated_from_match(replace(fish, cx=680, cy=370), 1)
        self.assertAlmostEqual(np.hypot(*fast.lead_offset(enabled=True)), 24)

    def test_moving_fish_leaves_probe_and_first_flick_keeps_raw_target(self):
        fish = cv_mod.FishShadow(620, 340, 400, 82, (600, 325, 40, 30), 180)
        target = replace(cv_mod._TrackedFish.from_live(fish, 1), vx=80, vel_samples=2)
        ring = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(SimpleNamespace(), "coastal")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        trial = servo.trial
        assert trial is not None
        evidence = cv_mod._AimEvidence(np.zeros((720, 1280, 3), dtype=np.uint8))

        def steer(phase, ret, direct=False):
            step = cv_mod._compute_steering_step(
                phase, ret, servo, predictive_lead=True, evidence=evidence,
                runtime=SimpleNamespace(log=lambda *a, **kw: None), direct_first_move=direct,
            )
            assert isinstance(step, cv_mod._SteeringMove)
            return step

        probe = cv_mod._MicroProbing(target, (610, 340), 1, step=2)
        self.assertIsInstance(steer(probe, replace(ring, state="red")).phase, cv_mod._ApproachTarget)
        self.assertEqual(servo.aim_x, 620)
        self.assertIsNone(steer(probe, replace(ring, cx=644)).move)
        correction = steer(probe, ring)
        self.assertIsInstance(correction.phase, cv_mod._ApproachTarget)
        self.assertEqual(servo.aim_x, 644)
        trial.current = cv_mod.FlickObservation(1, 1, 0, (600, 340), (620, 340), "miss", True)
        assert correction.move is not None
        cv_mod._record_flick_input(trial, correction.phase, servo, correction.move, False)
        assert trial.pending is not None
        self.assertEqual(trial.pending.speed, (80, 0))
        trial.settle(cv_mod.FlickObservation(2, 1.25, 0, (630, 340), (640, 340), "miss", True))
        assert trial.best[0] is not None
        self.assertEqual(trial.best[0].d, 10)
        start = replace(ring, cx=300)
        flick = steer(cv_mod._ApproachTarget(target), start, True)
        self.assertTrue(flick.direct)
        self.assertEqual(servo.aim_x, target.x)
        assert flick.move is not None
        servo.send_split(None, start, *flick.move, move_fn=lambda *a, **kw: True)
        self.assertFalse(servo.crossed_target(replace(ring, cx=620), target))
        self.assertTrue(servo.crossed_target(replace(ring, cx=644), target))

    def test_recheck_retains_only_unambiguous_swimming_and_releases_close_without_nudge(self):
        fish = cv_mod.FishShadow(600, 340, 400, 82, (580, 325, 40, 30), 180)
        target = replace(cv_mod._TrackedFish.from_live(fish, 1), vx=80, vel_samples=1)
        # Reticle is close to the swimming fish (edge_dist=10px), inside the
        # tightened center dead-zone, so rechecking releases without a nudge.
        ring = cv_mod.CastReticle("hit", 620, 340, 0.9, 0.9, 0, 190)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for locked, ambiguous in [(True, False), (False, False), (False, True)]:
            fishes = [replace(fish, cx=630)]
            if ambiguous:
                fishes.append(replace(fish, cx=640))
            result = cv_mod._confirm_verified_hit(
                ret=ring, phase=cv_mod._ApproachTarget(target), now_t=1.2, aim_deadline=4,
                center_nudges_done=0, quality_policy="all", move_bg=(10, 0),
                runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                        sleep=lambda _: None, log=lambda *a, **kw: None),
                servo=cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1),
                evidence=cv_mod._AimEvidence(frame),
                detect_reticle=lambda *_: ring if locked else replace(ring, state="miss"),
                scan_fish=lambda *_: fishes, abort_check=None, move_fn=lambda *_: self.fail("unexpected nudge"),
                monotonic_fn=lambda: 1.25,
            )
            if locked:
                self.assertIsInstance(result, cv_mod._ExitHitLocked)
            else:
                assert isinstance(result, cv_mod._RecheckContinue)
                resumed = cv_mod._phase_target(result.phase)
                assert resumed is not None
                self.assertEqual(resumed.vx, 0 if ambiguous else 80)
                self.assertEqual(resumed.moving, not ambiguous)

    def test_tightened_verified_center_nudge_policy(self):
        fish = cv_mod.FishShadow(600, 340, 400, 82, (580, 325, 40, 30), 180)
        stationary = cv_mod._TrackedFish.from_live(fish, 1.0)
        moving_right = replace(stationary, vx=80.0, vel_samples=2)

        # Stationary offsets below 17px release without a nudge; 17px and up
        # triggers an 80% recenter (capped at 52px).
        vec_in, _, _ = cv_mod._plan_verified_center_nudge(14.0, 0.0, tracked=stationary, center_nudges_done=0, predictive_lead=True)
        self.assertIsNone(vec_in)
        vec_mid, _, _ = cv_mod._plan_verified_center_nudge(22.0, 0.0, tracked=stationary, center_nudges_done=0, predictive_lead=True)
        self.assertIsNotNone(vec_mid)
        assert vec_mid is not None
        self.assertAlmostEqual(vec_mid[0], 17.6, places=2)

        # Large offset (60px) uses up to 52px cap in one step (0.80 * 60 = 48px),
        # and an 82px offset caps at 52px. A stationary cast gets at most ONE
        # calibration (一次锁定一次校准): once one recenter already ran, further
        # rechecks release instead of nudging again.
        vec_big, _, _ = cv_mod._plan_verified_center_nudge(60.0, 0.0, tracked=stationary, center_nudges_done=0, predictive_lead=True)
        assert vec_big is not None
        self.assertAlmostEqual(vec_big[0], 48.0, places=2)
        vec_cap, _, _ = cv_mod._plan_verified_center_nudge(82.0, 0.0, tracked=stationary, center_nudges_done=0, predictive_lead=True)
        assert vec_cap is not None
        self.assertAlmostEqual(vec_cap[0], 52.0, places=2)
        vec_second, _, _ = cv_mod._plan_verified_center_nudge(24.0, 0.0, tracked=stationary, center_nudges_done=1, predictive_lead=True)
        self.assertIsNone(vec_second)
        vec_second_small, _, _ = cv_mod._plan_verified_center_nudge(17.0, 0.0, tracked=stationary, center_nudges_done=1, predictive_lead=True)
        self.assertIsNone(vec_second_small)
        vec_third, _, _ = cv_mod._plan_verified_center_nudge(30.0, 0.0, tracked=stationary, center_nudges_done=2, predictive_lead=True)
        self.assertIsNone(vec_third)

        # Moving fish swimming toward reticle releases without nudge; swimming away far off-center nudges once with lead.
        vec_toward, _, skip_toward = cv_mod._plan_verified_center_nudge(-30.0, 0.0, tracked=moving_right, center_nudges_done=0, predictive_lead=True)
        self.assertIsNone(vec_toward)
        self.assertTrue(skip_toward)
        vec_away, _, skip_away = cv_mod._plan_verified_center_nudge(40.0, 0.0, tracked=moving_right, center_nudges_done=0, predictive_lead=True)
        self.assertFalse(skip_away)
        assert vec_away is not None
        self.assertAlmostEqual(vec_away[0], 51.2, places=2)  # 0.80 * (40 + 24 lead)
        vec_away_second, _, _ = cv_mod._plan_verified_center_nudge(40.0, 0.0, tracked=moving_right, center_nudges_done=1, predictive_lead=True)
        self.assertIsNone(vec_away_second)

    def test_verified_recheck_releases_when_movement_restricted(self):
        # The solid line is locked but the reticle is clamped near the screen
        # edge (movement restricted) with a small offset inside the safe release
        # radius: another calibration would only spin until the aim deadline.
        # Recheck must release on this lock instead.
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1)
        servo.gain_x, servo.gain_y = 4.5, 5.5
        start = cv_mod.CastReticle("miss", 506, 296, 0.9, 0.4, 8, 50)
        servo.send_split(None, start, -2, 62, move_fn=lambda *a, **kw: True)
        locked_ret = replace(start, state="hit", cx=506, cy=294)  # solid lock, only ~2px of the commanded move arrived
        self.assertTrue(servo.is_clamped(locked_ret, bg_shift=(0, 0)))
        fish = cv_mod.FishShadow(526, 294, 400, 82, (510, 279, 40, 30), 180)
        target = cv_mod._TrackedFish.from_live(fish, 1.0)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = cv_mod._confirm_verified_hit(
            ret=locked_ret, phase=cv_mod._ApproachTarget(target), now_t=1.2, aim_deadline=4,
            center_nudges_done=0, quality_policy="all", move_bg=(0, 0),
            runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                    sleep=lambda _: None, log=lambda *a, **kw: None),
            servo=servo, evidence=cv_mod._AimEvidence(frame),
            detect_reticle=lambda *_: locked_ret, scan_fish=lambda *_: [fish],
            abort_check=None, move_fn=lambda *_: self.fail("unexpected nudge on a clamped reticle"),
            monotonic_fn=lambda: 1.25,
        )
        self.assertIsInstance(result, cv_mod._ExitHitLocked)

    def test_verified_recheck_large_clamped_offset_keeps_aiming(self):
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1)
        servo.gain_x, servo.gain_y = 4.5, 5.5
        start = cv_mod.CastReticle("miss", 506, 296, 0.9, 0.4, 8, 50)
        servo.send_split(None, start, -2, 62, move_fn=lambda *a, **kw: True)
        locked_ret = replace(start, state="hit", cx=506, cy=294)
        self.assertTrue(servo.is_clamped(locked_ret, bg_shift=(0, 0)))
        fish = cv_mod.FishShadow(560, 294, 400, 82, (540, 279, 40, 30), 180)
        target = cv_mod._TrackedFish.from_live(fish, 1.0)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []
        result = cv_mod._confirm_verified_hit(
            ret=locked_ret, phase=cv_mod._ApproachTarget(target), now_t=1.2, aim_deadline=4,
            center_nudges_done=0, quality_policy="all", move_bg=(0, 0),
            runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                    sleep=lambda _: None, log=lambda msg, **kw: logs.append(str(msg))),
            servo=servo, evidence=cv_mod._AimEvidence(frame),
            detect_reticle=lambda *_: locked_ret, scan_fish=lambda *_: [fish],
            abort_check=None, move_fn=lambda *_: self.fail("unexpected nudge on a clamped reticle"),
            monotonic_fn=lambda: 1.25,
        )
        self.assertIsInstance(result, cv_mod._RecheckContinue)
        assert isinstance(result, cv_mod._RecheckContinue)
        self.assertFalse(result.center_nudge_used)
        self.assertIsInstance(result.phase, cv_mod._ApproachTarget)
        self.assertEqual(result.phase.target.x, 560)
        self.assertTrue(any("超过直接松手安全阈值" in line for line in logs))
        self.assertFalse(any("直接松手抛竿" in line for line in logs))

    def test_verified_recheck_releases_after_one_calibration(self):
        # One lock + one calibration: after the first recenter already ran, a
        # small remaining offset still releases on the solid lock instead of
        # nudging again.
        ring = cv_mod.CastReticle("hit", 640, 340, 0.9, 0.4, 8, 50)
        fish = cv_mod.FishShadow(640, 360, 400, 82, (620, 365, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1)
        outcome = cv_mod._confirm_verified_hit(
            ret=ring, phase=cv_mod._ApproachTarget(cv_mod._TrackedFish.from_live(fish, 0)),
            now_t=0, aim_deadline=1, center_nudges_done=1, quality_policy="all",
            runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                    sleep=lambda _: None, log=lambda *a, **kw: None),
            servo=servo, evidence=cv_mod._AimEvidence(frame), detect_reticle=lambda *_: ring,
            scan_fish=lambda *_: [fish], abort_check=None,
            move_fn=lambda *_: self.fail("unexpected second calibration"),
            monotonic_fn=lambda: 0,
        )
        self.assertIsInstance(outcome, cv_mod._ExitHitLocked)

    def test_verified_recheck_threshold_keeps_large_offsets_aiming(self):
        ring = cv_mod.CastReticle("hit", 640, 340, 0.9, 0.4, 8, 50)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for offset, outcome_type in (
            (39.0, cv_mod._ExitHitLocked),
            (40.0, cv_mod._RecheckContinue),
        ):
            fish = cv_mod.FishShadow(
                640, 340 + offset, 400, 82, (620, 365, 40, 30), 180, False, "ai_fish"
            )
            servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1)
            outcome = cv_mod._confirm_verified_hit(
                ret=ring,
                phase=cv_mod._ApproachTarget(cv_mod._TrackedFish.from_live(fish, 0)),
                now_t=0, aim_deadline=1, center_nudges_done=1, quality_policy="all",
                runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                        sleep=lambda _: None, log=lambda *a, **kw: None),
                servo=servo, evidence=cv_mod._AimEvidence(frame), detect_reticle=lambda *_: ring,
                scan_fish=lambda *_: [fish], abort_check=None,
                move_fn=lambda *_: self.fail("unexpected second calibration"),
                monotonic_fn=lambda: 0,
            )
            self.assertIsInstance(outcome, outcome_type)
            if isinstance(outcome, cv_mod._RecheckContinue):
                self.assertFalse(outcome.center_nudge_used)
                self.assertIsInstance(outcome.phase, cv_mod._ApproachTarget)
                self.assertEqual(outcome.phase.target.x, 640)

    def test_verified_recheck_rejected_large_offset_nudge_keeps_aiming(self):
        ring = cv_mod.CastReticle("hit", 640, 340, 0.9, 0.4, 8, 50)
        fish = cv_mod.FishShadow(640, 380, 400, 82, (620, 365, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1)
        servo.gain_y = 40
        outcome = cv_mod._confirm_verified_hit(
            ret=ring, phase=cv_mod._ApproachTarget(cv_mod._TrackedFish.from_live(fish, 0)),
            now_t=0, aim_deadline=1, center_nudges_done=0, quality_policy="all",
            runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                    sleep=lambda _: None, log=lambda *a, **kw: None),
            servo=servo, evidence=cv_mod._AimEvidence(frame), detect_reticle=lambda *_: ring,
            scan_fish=lambda *_: [fish], abort_check=None,
            move_fn=lambda *a, **kw: False, monotonic_fn=lambda: 0,
        )
        self.assertIsInstance(outcome, cv_mod._RecheckContinue)
        assert isinstance(outcome, cv_mod._RecheckContinue)
        self.assertFalse(outcome.center_nudge_used)
        self.assertIsInstance(outcome.phase, cv_mod._ApproachTarget)
        self.assertEqual(outcome.phase.target.x, 640)

    def test_screen_space_limits_and_boundary_jitter(self):
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1, flick=True)
        start = cv_mod.CastReticle("miss", 506, 296, 0.9, 0.4, 8, 50)
        for gx, gy, move, delta, bg, stuck in [
            (40, 40, (0, 160), (0, 4), (0, 0), False),
            (4.5, 5.5, (-2, 62), (0, -2), (0, 0), True),
            (4.57, 7.81, (-320, 186), (-3, -2), (5, 6), True),
            (4, 4, (0, 160), (0, 0), (0, -40), False),
        ]:
            servo.gain_x, servo.gain_y = gx, gy
            servo.send_split(None, start, *move, move_fn=lambda *a, **kw: True)
            end = replace(start, cx=start.cx + delta[0], cy=start.cy + delta[1])
            self.assertEqual(servo.is_clamped(end, bg_shift=bg), stuck)
            self.assertEqual(servo.awaiting_response(end, bg_shift=bg), stuck)
        self.assertFalse(servo.send_single(None, start, 0, 400, move_fn=lambda *a, **kw: False))
        self.assertFalse(servo.has_motion_sample(start))

    def test_verified_center_split_and_rejection(self):
        ring = cv_mod.CastReticle("hit", 640, 340, 0.9, 0.4, 8, 50)
        fish = cv_mod.FishShadow(640, 370, 400, 82, (620, 365, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for gain, accepted in [(20, True), (40, True), (40, False)]:
            servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1, flick=True)
            servo.gain_y = gain
            sent, waits = [], []

            def move(_, x, y, **kw):
                self.assertLessEqual(abs(y), 260)
                sent.append(y)
                return accepted

            outcome = cv_mod._confirm_verified_hit(
                ret=ring, phase=cv_mod._ApproachTarget(cv_mod._TrackedFish.from_live(fish, 0)),
                now_t=0, aim_deadline=1, center_nudges_done=0, quality_policy="all",
                runtime=SimpleNamespace(capture=lambda: frame, stopped=False, controller=None,
                                        sleep=waits.append, log=lambda *a, **kw: None),
                servo=servo, evidence=cv_mod._AimEvidence(frame), detect_reticle=lambda *_: ring,
                scan_fish=lambda *_: [fish], abort_check=None, move_fn=move, monotonic_fn=lambda: 0,
            )
            self.assertEqual(servo.has_motion_sample(ring), accepted)
            if accepted:
                self.assertIsInstance(outcome, cv_mod._RecheckContinue)
                self.assertGreater(sum(sent), 300)
                self.assertEqual(len(waits), len(sent) - 1)
            else:
                self.assertIsInstance(outcome, cv_mod._ExitHitLocked)
                self.assertEqual(waits, [])

    def test_stale_red_requires_recapture_even_on_partial_move(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        red = cv_mod.CastReticle("red", 950, 460, 0.88, 0.75, 0, 340)
        for fresh in (None, red, replace(red, state="miss")):
            servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1, flick=True)
            sends = iter([True, False])
            self.assertEqual(servo.send_split(None, red, 900, 0, move_fn=lambda *a, **kw: next(sends)), (450, 0))
            events = []
            observed = iter([fresh, red])
            plan = cv_mod._execute_cancel_pull(
                cv_mod._ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=None),
                runtime=SimpleNamespace(stopped=False, controller=None, sleep=lambda _: None,
                                        capture=lambda: events.append("capture") or frame, log=lambda *a, **kw: None),
                servo=servo, evidence=cv_mod._AimEvidence(frame, last_ret=red),
                detect_reticle=lambda *_: next(observed), move_fn=lambda *a, **kw: events.append("pull"),
                ocean_side="right", cancel_direction="down", verify_fish_before_release=True,
                quality_policy="all", track_coastal_target=True,
            )
            self.assertTrue(plan.on_red)
            self.assertEqual(events, ["capture"] if fresh == red else ["capture", "pull", "capture"])

    def test_axis_budgets_follow_confidence_and_remaining_time(self):
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4, 4, observed=(False, True))
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        servo.gain_x = servo.gain_y = 40
        start = cv_mod.CastReticle("miss", 500, 500, 0.9, 0.4, 8, 50)
        self.assertEqual(servo.approach_move(start, 700, 500, 200)[0], 320)
        self.assertGreater(servo.approach_move(start, 500, 300, 200)[1] * -1, 210)
        self.assertGreater(-servo.approach_move(start, 500, 300, 200, direct=True)[1], 7 * 260)
        fish = cv_mod.FishShadow(500, 500, 400, 82, (480, 485, 40, 30), 180)
        phase = cv_mod._MicroProbing(cv_mod._TrackedFish.from_live(fish, 0), (500, 500), 1, step=2)
        self.assertEqual(servo.probe_move(start, phase), (320, -1280))
        servo.limit_time(0.1)
        self.assertEqual(servo.probe_move(start, phase), (320, -260))
        servo.gain_x = 0.05
        self.assertEqual(servo.approach_move(start, 511, 500, 11)[0], 1)

    def test_reveal_waits_for_fresh_frames_and_discards_pending_only(self):
        for gain in (0.5, 40):
            tracker = cv_mod.CoastalAdaptiveTracker()
            tracker.begin_flick(SimpleNamespace(), "pond")
            trial = tracker._flick_trial
            start = cv_mod.CastReticle("miss", 500, 500, 0.9, 0.4, 8, 50)
            before = cv_mod.FlickObservation(1, 1, 0, (500, 500), (800, 300), "miss", True)
            trial.pending = cv_mod.MotionContext(before, (300, 0), 300, 720, 1, (100, 0), True)
            trial.settle(replace(before, frame_id=2, captured_at=2, reticle_xy=(600, 500)))
            verified = trial.best[0]
            self.assertIsNotNone(verified)
            trial.pending = cv_mod.MotionContext(before, (300, 0), 300, 720, 1, (100, 0), True)
            servo = cv_mod._ReticleServo(tracker, 1, flick=True)
            servo.gain_y = gain
            servo.send_single(None, start, 100, 0, move_fn=lambda *a, **kw: True)
            reveal, settler = cv_mod._ReticleReveal(), cv_mod._FlickSettler()
            settler.start()
            frame = np.zeros((10, 10), dtype=np.uint8)
            rt = SimpleNamespace(controller=None, sleep=lambda _: None, log=lambda *a, **kw: None)
            moves = []

            def move(_, x, y, **kw):
                self.assertIsNone(trial.pending)
                self.assertFalse(settler.active)
                self.assertFalse(servo.has_motion_sample(start))
                self.assertLessEqual(abs(y), 260)
                moves.append(y)

            for pixel, expected in [(0, 35), (0, 0), (1, 50), (2, 70), (3, 0)]:
                frame.fill(pixel)
                moves.clear()
                reveal.advance(frame, rt, servo, settler, move)
                self.assertEqual(sum(moves), -round(expected * gain))
            self.assertIs(trial.best[0], verified)

    def test_direct_approach_scales_and_splits_without_losing_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        ret = cv_mod.CastReticle("miss", 500, 500, 0.9, 0.4, 8, 50)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        self.assertEqual(servo.approach_move(ret, 900, 500, 400, direct=True), (998, 0))
        self.assertEqual(servo.approach_move(ret, 900, 500, 400), (320, 0))
        self.assertEqual(servo.approach_move(ret, 560, 500, 60, direct=True), servo.approach_move(ret, 560, 500, 60))
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.25)
        delta = servo.approach_move(ret, 200, 200, 424, direct=True)
        self.assertEqual(delta, (-1008, -806))
        chunks = cv_mod._split_reticle_move(*delta)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(all(abs(dy) <= 260 for _, dy in chunks))
        self.assertEqual((sum(x for x, _ in chunks), sum(y for _, y in chunks)), delta)
        self.assertEqual(servo.approach_move(ret, 1150, 500, 650, direct=True), (2184, 0))

    def test_coastal_direct_approach_only_on_first_live_move(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        initial = cv_mod.FishShadow(800, 340, 400, 82, (780, 325, 40, 30), 180, False, "ai_fish")
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        # Intermediate x positions from the camera before the final solid lock.
        for enabled, visible, positions, expected, waits_ms in (
            (True, True, [700, 700], [1344], [95, 30, 30]),  # Repeated capture: wait for fresh feedback.
            (True, True, [865], [1344], [95, 65]),  # A near miss turns solid without nudging.
            (True, True, [700, 840], [1344], [95, 30, 65]),  # Still moving, then locks.
            (True, True, [], [1344], [95]),  # Instant hit does not need an extra sample.
            (True, False, [700], [400, 400], [50, 50]),
            (False, True, [700], [320, 320], [65, 65]),
        ):
            with self.subTest(enabled=enabled, visible=visible, positions=positions):
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4, 4)
                rings = iter([
                    cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
                    *(cv_mod.CastReticle("miss", x, 340, 0.9, 0.4, 8, 50) for x in positions),
                    cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
                ])
                scans = iter([[fish] if visible else [], [fish]])
                waits: list[float] = []
                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=waits.append, log=lambda *a, **kw: None)
                with (
                    patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),  # type: ignore[arg-type]
                        SimpleNamespace(tool_tab_ready=False),  # type: ignore[arg-type]
                        mode="strict", ocean_side="right", initial_target=initial, tracker=tracker,
                        fish_detector=lambda _: next(scans, [fish]), direct_first_move=enabled,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual([c.args[1:] for c in move.call_args_list], [(chunk, 0) for dx in expected for chunk in ([448] * 3 if dx == 1344 else [dx])])
                self.assertEqual([round(sec * 1000) for sec in waits[1:] if 0.02 <= sec < 0.2], waits_ms)
                if len(expected) == 1:
                    self.assertEqual(tracker.reticle_gain, (4.0, 4.0))

    def test_verified_flick_uses_raw_fish_before_nudge_and_skips_occlusion(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = cv_mod.FishShadow(700, 340, 400, 82, (680, 325, 40, 30), 180, False, "ai_fish")
        for visible, offset, ambiguous in [(True, 40, False), (True, 10, False), (False, 0, False), (True, 10, True)]:
            with self.subTest(visible=visible, offset=offset, ambiguous=ambiguous):
                tracker = cv_mod.CoastalAdaptiveTracker()
                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=lambda _: None, log=lambda *a, **kw: None)
                tracker.begin_flick(rt, "pond")
                trial = tracker._flick_trial
                ring = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
                hit = replace(ring, state="hit", cx=700 - offset)
                rings = iter([ring, hit, hit, replace(hit, cx=700), replace(hit, cx=700)])
                detected = [fish] if visible else []
                if ambiguous:
                    detected.append(replace(fish, cx=720))
                scans = iter([[fish], detected, detected])
                sends = []

                def move(_controller, x, y, **kwargs):
                    sends.append((x, y))
                    if len(sends) == 3:
                        self.assertIsNotNone(trial.best[0])
                        self.assertEqual(trial.best[0].d, 160)
                    return True

                with (
                    patch("obsyc.agent.task_control.task_time.monotonic", side_effect=(i / 100 for i in range(100))),
                    patch("obsyc.agent.navigation.controller.relative_camera", side_effect=move),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),
                        SimpleNamespace(tool_tab_ready=False), initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: next(scans), direct_first_move=True,
                        verify_fish_before_release=True, predictive_lead=False,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(len(sends), 3 if offset == 40 else 2)
                if visible and not ambiguous:
                    self.assertEqual(trial.best[0].d, 200 - offset)
                    self.assertEqual(trial.best[0].u, sum(x for x, _ in sends[:2]))
                else:
                    self.assertIsNone(trial.best[0])

    def test_pond_direct_covers_gap_and_swim_in_one_move(self):
        runtime = SimpleNamespace(log=lambda *a, **kw: None)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(runtime, "pond")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        ring = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        fish = cv_mod.FishShadow(600, 340, 400, 82, (580, 325, 40, 30), 180)
        evidence = cv_mod._AimEvidence(np.zeros((720, 1280, 3), dtype=np.uint8))
        target = None
        for t, x in [(0.0, 600), (0.25, 620), (0.5, 640)]:
            live = replace(fish, cx=x)
            cv_mod._observe_flick(servo.trial, ring, live, [live], t, target, (0, 0), runtime)
            target = (cv_mod._TrackedFish.from_live(live, t) if target is None
                      else target.updated_from_match(live, t))
        step = cv_mod._compute_steering_step(
            cv_mod._ApproachTarget(target), ring, servo, predictive_lead=True,
            evidence=evidence, runtime=runtime,
        )
        self.assertEqual(step.move, (round(60 * servo.gain_x), 0))
        self.assertEqual(step.phase.target.x, 640)

    def test_pond_direct_intercepts_approaching_fish_without_overshooting(self):
        runtime = SimpleNamespace(log=lambda *a, **kw: None)
        ring = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        water = np.ones((720, 1280), dtype=np.uint8)
        evidence = cv_mod._AimEvidence(np.zeros((720, 1280, 3), dtype=np.uint8))
        # The fish swims down by 52 px per observation. The predicted point
        # can be short of the ring, exactly on it, or just past it.
        for gap in (60, 52, 51):
            with self.subTest(gap=gap):
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.begin_flick(runtime, "pond")
                servo = cv_mod._ReticleServo(tracker, 1, flick=True)
                target = None
                for index in range(3):
                    y = ring.cy - gap - (2 - index) * 52
                    fish = cv_mod.FishShadow(600, y, 400, 82, (580, y - 15, 40, 30), 180, lead_water=water)
                    t = index * 0.25
                    cv_mod._observe_flick(servo.trial, ring, fish, [fish], t, target, (0, 0), runtime)
                    target = (cv_mod._TrackedFish.from_live(fish, t) if target is None
                              else target.updated_from_match(fish, t))
                step = cv_mod._compute_steering_step(
                    cv_mod._ApproachTarget(target), ring, servo, predictive_lead=True,
                    evidence=evidence, runtime=runtime,
                )
                if gap == 52:
                    self.assertIsNone(step.move)
                else:
                    self.assertEqual(step.move, (0, round((52 - gap) * servo.gain_y)))

    def test_pond_oblique_approach_preserves_sideways_travel(self):
        tracker = cv_mod.CoastalAdaptiveTracker()
        runtime = SimpleNamespace(log=lambda *a, **kw: None)
        tracker.begin_flick(runtime, "pond")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        ring = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        # From (30, 40) relative to the ring, the fish closes the whole gap
        # and swims another (-8, 6) perpendicular to that approach.
        water = np.ones((720, 1280), dtype=np.uint8)
        target = None
        for t, x, y in [(0, 706, 448), (0.25, 668, 414), (0.5, 630, 380)]:
            fish = cv_mod.FishShadow(x, y, 400, 82, (x - 20, y - 15, 40, 30), 180, lead_water=water)
            cv_mod._observe_flick(servo.trial, ring, fish, [fish], t, target, (0, 0), runtime)
            target = (cv_mod._TrackedFish.from_live(fish, t) if target is None
                      else target.updated_from_match(fish, t))
        step = cv_mod._compute_steering_step(
            cv_mod._ApproachTarget(target), ring, servo, predictive_lead=True,
            evidence=cv_mod._AimEvidence(np.zeros((720, 1280, 3), dtype=np.uint8)), runtime=runtime,
        )
        self.assertEqual(step.move, (round(-8 * servo.gain_x), round(6 * servo.gain_y)))

    def test_pond_verified_lock_corrects_full_offset_with_time_to_recheck(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(capture=lambda: frame, controller=object(), stopped=False,
                                  log=lambda *a, **kw: None, sleep=lambda _: None)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(runtime, "pond")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        ring = cv_mod.CastReticle("hit", 600, 340, 0.9, 0.9, 0, 190)
        fish = cv_mod.FishShadow(600, 257, 400, 82, (580, 242, 40, 30), 180)
        moves = []
        result = cv_mod._confirm_verified_hit(
            ret=ring, phase=cv_mod._ApproachTarget(cv_mod._TrackedFish.from_live(fish, 0)),
            now_t=0.2, aim_deadline=3, center_nudges_done=0, quality_policy="all",
            runtime=runtime, servo=servo, evidence=cv_mod._AimEvidence(frame),
            detect_reticle=lambda *_: ring, scan_fish=lambda *_: [fish], abort_check=None,
            move_fn=lambda _, x, y, **kw: moves.append((x, y)), monotonic_fn=lambda: 0.25,
        )
        self.assertTrue(result.center_nudge_used)
        self.assertEqual(tuple(map(sum, zip(*moves))), (0, round(-83 * servo.gain_y)))

    def test_pond_direct_uses_full_travel_across_ranges_and_splits_input(self):
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(SimpleNamespace(), "pond")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        ring = cv_mod.CastReticle("miss", 720, 500, 0.9, 0.4, 8, 50)
        servo.gain_x, servo.gain_y = 4.5, 6.5
        for gap in (24, 65, 75, 81, 125, 150, 240, 279):
            with self.subTest(gap=gap):
                start = replace(ring, state="red") if gap == 279 else ring
                move = servo.approach_move(start, 720, 500 - gap, gap, direct=gap == 279)
                self.assertEqual(move, (0, round(-gap * servo.gain_y)))
                chunks = []
                servo.send_split(None, start, *move, move_fn=lambda _, x, y, **kw: chunks.append((x, y)))
                self.assertEqual(tuple(map(sum, zip(*chunks))), move)
                self.assertTrue(all(abs(x) <= 460 and abs(y) <= 260 for x, y in chunks))
        servo.limit_time(0.1)
        self.assertEqual(servo.approach_move(ring, 920, 300, 283), (180, -260))

    def test_pond_overrun_retains_guarded_recovery(self):
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(SimpleNamespace(), "pond")
        ring = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        tracker.record_flick_result(overshot=True)
        self.assertLess(servo.approach_move(ring, 700, 340, 100)[0], 100 * servo.gain_x)
        tracker.record_flick_result(overshot=True)
        recovery = cv_mod._ReticleServo(tracker, 1, flick=True)
        self.assertFalse(tracker.allow_flick())
        self.assertLess(recovery.approach_move(ring, 700, 340, 100)[0], 100 * recovery.gain_x)

    def test_pond_blocked_lead_keeps_moving_fish_nudge_limit(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.ones(frame.shape[:2], dtype=np.uint8)
        water[:, 655:] = 0
        ring = cv_mod.CastReticle("hit", 600, 340, 0.9, 0.9, 0, 190)
        runtime = SimpleNamespace(capture=lambda: frame, controller=object(), stopped=False,
                                  log=lambda *a, **kw: None, sleep=lambda _: None)
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(runtime, "pond")
        servo = cv_mod._ReticleServo(tracker, 1, flick=True)
        fish = cv_mod.FishShadow(600, 340, 400, 82, (580, 325, 40, 30), 180, lead_water=water)
        target = cv_mod._TrackedFish.from_live(fish, 0)
        cv_mod._observe_flick(servo.trial, ring, fish, [fish], 0, None, (0, 0), runtime)
        second = replace(fish, cx=620)
        cv_mod._observe_flick(servo.trial, ring, second, [second], 0.25, target, (0, 0), runtime)
        target = target.updated_from_match(second, 0.25)
        result = cv_mod._confirm_verified_hit(
            ret=ring, phase=cv_mod._ApproachTarget(target), now_t=0.4, aim_deadline=4,
            center_nudges_done=1, quality_policy="all", move_bg=(0, 0), runtime=runtime,
            servo=servo, evidence=cv_mod._AimEvidence(frame), detect_reticle=lambda *_: ring,
            scan_fish=lambda *_: [replace(fish, cx=640)], abort_check=None,
            move_fn=lambda *a, **kw: self.fail("bank rejection must not allow a second correction"),
            monotonic_fn=lambda: 0.5,
        )
        self.assertIsInstance(result, cv_mod._ExitHitLocked)
        # A dashed ring at the current fish position should wait for a fresh
        # observation, without sweeping around a supposedly stationary fish.
        live = replace(fish, cx=640)
        step = cv_mod._compute_steering_step(
            cv_mod._ApproachTarget(target.updated_from_match(live, 0.5)),
            replace(ring, state="miss", cx=640), servo, predictive_lead=True,
            evidence=cv_mod._AimEvidence(frame), runtime=runtime,
        )
        self.assertIsInstance(step.phase, cv_mod._ApproachTarget)
        self.assertIsNone(step.move)

    def test_only_pond_direct_follows_swim_on_verified_hit(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.ones(frame.shape[:2], dtype=np.uint8)
        bank = water.copy()
        bank[:, 735:] = 0
        for mode, mask, enabled, expected in [
            # Pond releases inside 40 px without recentring, so use a 48 px residual.
            ("pond", water, True, 230),  # 48 px residual + 24 px early lead
            ("pond", bank, True, 154),   # projected path would cross land
            ("pond", water, False, 154),
            ("coastal", water, True, 123),
        ]:
            with self.subTest(mode=mode, enabled=enabled, bank=mask is bank):
                clock = [0.0]
                def capture():
                    clock[0] += 0.125
                    return frame

                runtime = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                          capture=capture, sleep=lambda _: None, log=lambda *a, **kw: None)
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.begin_flick(runtime, mode)
                fish = cv_mod.FishShadow(700, 340, 400, 82, (680, 325, 40, 30), 180, lead_water=mask)
                ring = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
                hit = replace(ring, state="hit", cx=700)
                centered = replace(hit, cx=748)
                rings = iter([ring, hit, hit, centered, centered])
                scans = iter([[fish], [replace(fish, cx=748)], [replace(fish, cx=748)]])
                sends = []
                def move(_, x, y, **kwargs):
                    sends.append((x, y))
                    return True

                with (
                    patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
                    patch("obsyc.agent.navigation.controller.relative_camera", side_effect=move),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        runtime, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),
                        SimpleNamespace(tool_tab_ready=False), initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: next(scans), direct_first_move=True,
                        verify_fish_before_release=True, predictive_lead=enabled,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(sends[-1], (expected, 0))
                self.assertEqual(len(sends), 3)
                self.assertEqual(tracker._flick_trial.best[0].d, 152)

    def test_shifted_target_and_reanchor_are_not_motion_evidence(self):
        fish = cv_mod.FishShadow(700, 340, 400, 82, (680, 325, 40, 30), 180, False, "ai_fish")
        target = cv_mod._TrackedFish.from_live(fish, 1.0)
        self.assertIsNone(target.shifted(5, -10).detection)
        rt = SimpleNamespace(log=lambda *a, **kw: None)
        ring = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for other in (replace(fish, is_gold=True), replace(fish, cx=1000)):
            phase = cv_mod._refresh_phase_from_scan(
                cv_mod._ApproachTarget(target), replace(ring, state="red"), [other], 1.2,
                track_coastal_target=False, quality_policy="gold_priority", runtime=rt,
            )
            self.assertIsNot(phase.target.identity, target.identity)
            trial = cv_mod.FlickModel().snapshot()
            cv_mod._observe_flick(trial, ring, fish, [fish], 1, target, (0, 0), rt)
            trial.pending = cv_mod.MotionContext(trial.current, (300, 0), 340, 720, 1, (100, 0), True)
            cv_mod._observe_flick(trial, replace(ring, cx=600), other, [other], 1.2, target, (0, 0), rt,
                                  reset=phase.target.identity is not target.identity)
            self.assertEqual(trial.epoch, 1)
            self.assertEqual(trial.best, [None, None])

    def test_interrupted_split_cannot_publish_requested_total(self):
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.begin_flick(SimpleNamespace(), "coastal")
        trial = tracker._flick_trial
        before = cv_mod.FlickObservation(1, 1.0, 0, (500, 300), (800, 300), "miss", True)
        trial.pending = cv_mod.MotionContext(before, (900, 0), 300, 720, 1, (300, 0), True)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        result = iter([True, False])
        ring = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        servo.send_split(None, ring, 900, 0, move_fn=lambda *a, **kw: next(result), between_chunks=lambda: None)
        self.assertIsNone(trial.pending)
        self.assertFalse(servo.has_motion_sample(ring))

    def test_flick_waits_for_stable_samples_and_recenters_before_probing(self) -> None:
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        for positions, stamps in (
            ([920, 920], [1, 2]),  # Overshoot inside the old probe radius.
            ([700, 700, 950, 950], [1, 1, 2, 3]),  # Same render returned twice.
            ([650, 750, 850, 970, 970], [1, 2, 3, 4, 5]),  # Still moving at sample three.
        ):
            with self.subTest(positions=positions):
                tracker = cv_mod.CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4, 4)
                samples = iter([(500, 0), *zip(positions, stamps), (900, 9)])
                moves: list[tuple[int, int, int]] = []
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)

                def detect(*_args, **_kwargs):
                    x, stamp = next(samples)
                    frame.fill(stamp)
                    return cv_mod.CastReticle("hit" if stamp == 9 else "miss", x, 340, 0.9, 0.4, 8, 50)

                def send(_ctrl, dx, dy, **_kwargs):
                    moves.append((int(frame[0, 0, 0]), dx, dy))
                    return True

                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=lambda _: None, log=lambda *a, **kw: None)
                with (
                    patch("obsyc.agent.navigation.controller.relative_camera", side_effect=send),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                        ocean_side="right", initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: [fish], direct_first_move=True,
                    )
                self.assertEqual(result.status, "hit_cast")
                corrections = [move for move in moves if move[0] != 0]
                self.assertEqual(len(corrections), 1)
                self.assertLess(corrections[0][1], 0)
                self.assertEqual(corrections[0][0], stamps[-1])

    def test_flick_waits_for_response_even_when_background_changes(self) -> None:
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        # Fresh frames and a little detector jitter are not evidence that either
        # the initial flick or subsequent correction has reached the game.
        positions = iter([500, 501, 500, 501, 800, 800, 801, 800, 900])
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        moves: list[tuple[int, int]] = []

        def detect(*_args, **_kwargs):
            x = next(positions)
            frame[0, 0, 0] += 1
            return cv_mod.CastReticle("hit" if x == 900 else "miss", x, 340, 0.9, 0.4, 8, 50)

        def send(_ctrl, dx, dy, **_kwargs):
            moves.append((int(frame[0, 0, 0]), dx))
            return True

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=lambda: frame, sleep=lambda _: None, log=lambda *a, **kw: None)
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=send),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=detect), SimpleNamespace(tool_tab_ready=False),
                ocean_side="right", initial_target=fish, tracker=cv_mod.CoastalAdaptiveTracker(),
                fish_detector=lambda _: [fish], direct_first_move=True,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual({stamp for stamp, _ in moves}, {1, 6})
        self.assertEqual(len([dx for stamp, dx in moves if stamp == 6]), 1)

    def test_small_response_only_counts_for_close_corrections(self) -> None:
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        servo.send_split(None, start, 128, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(replace(start, cx=505)))
        self.assertFalse(servo.awaiting_response(replace(start, cx=505), near=True))
        self.assertTrue(servo.awaiting_response(replace(start, cy=365), near=True))
        self.assertTrue(servo.awaiting_response(replace(start, cx=501), near=True))

    def test_verified_center_nudge_waits_for_its_own_response(self) -> None:
        fish = cv_mod.FishShadow(680, 340, 400, 82, (660, 325, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = [0.0]
        logs: list[str] = []
        # Initial solid lock, verification, two delayed frames, then a new lock.
        samples = iter([("hit", 640)] * 2 + [("miss", 640)] * 2 + [("hit", 668)] * 2)

        def sleep(seconds):
            now[0] += seconds

        def detect(*_args, **_kwargs):
            state, x = next(samples)
            return cv_mod.CastReticle(state, x, 340, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=lambda: frame, sleep=sleep, log=lambda s, **kw: logs.append(s))
        with (
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(cv_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                reason="timeout", on_red=True, target=None,
            )) as cancel,
        ):
            result = cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                ocean_side="right", initial_target=fish, fish_detector=lambda _: [fish],
                direct_first_move=True, verify_fish_before_release=True,
            )
        self.assertEqual(result.status, "hit_cast")
        move.assert_called_once()
        cancel.assert_not_called()
        self.assertFalse(any("复测落点" in s for s in logs))

    def test_flick_rechecks_before_one_bounded_retry(self) -> None:
        fish = cv_mod.FishShadow(690, 340, 400, 82, (670, 325, 40, 30), 180, False, "ai_fish")
        for outcome, expected_moves in (
            ("late_hit", 1), ("retry_hit", 2), ("stuck", 5), ("frozen", 1), ("clamped_retry", 5),
        ):
            with self.subTest(outcome=outcome):
                moves: list[int] = []
                hints: list[object] = []
                logs: list[str] = []
                now = [0.0]
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                tracker = cv_mod.CoastalAdaptiveTracker()
                start_x = 640
                if outcome == "clamped_retry":
                    # Force a segmented approach with a retry still above the 90-count clamp threshold.
                    tracker.record_flick_result(overshot=True)
                    tracker.record_flick_result(overshot=True)
                    start_x = 590

                def sleep(seconds):
                    now[0] += seconds

                def detect(_coastal, _runtime, _img, *, hint_xy):
                    hints.append(hint_xy)
                    if outcome != "frozen":
                        frame[0, 0, 0] += 1
                    hit = (outcome == "late_hit" and any("复测落点" in s for s in logs)) or (
                        outcome == "retry_hit" and len(moves) == 2
                    )
                    return cv_mod.CastReticle("hit" if hit else "miss", 690 if hit else start_x, 340, 0.9, 0.4, 8, 50)

                rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                                     capture=lambda: frame, sleep=sleep, log=lambda s, **kw: logs.append(s))
                with (
                    patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
                    patch("obsyc.agent.navigation.controller.relative_camera",
                          side_effect=lambda _c, dx, dy, **kw: moves.append(dx)),
                    patch.object(cv_mod, "detect_runtime_reticle", side_effect=detect),
                    patch.object(fv_mod, "set_left_hold", return_value=True),
                    patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                        reason="timeout", on_red=True, target=None,
                    )) as cancel,
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                        ocean_side="right", initial_target=fish, tracker=tracker,
                        fish_detector=lambda _: [fish], direct_first_move=True,
                    )
                self.assertEqual(len(moves), expected_moves)
                self.assertTrue(any("复测落点" in s and "沿输入方向" in s for s in logs))
                self.assertGreaterEqual(hints.count(None), 2)
                if expected_moves == 2:
                    self.assertEqual(moves[1], round(moves[0] / 2))
                    self.assertIsNone(tracker.reticle_gain)
                if outcome.endswith("hit"):
                    self.assertEqual(result.status, "hit_cast")
                    cancel.assert_not_called()
                else:
                    cancel.assert_called_once()
                    reason = "out_of_range" if outcome in ("clamped_retry", "stuck") else "timeout"
                    self.assertEqual(cancel.call_args.args[0].reason, reason)

    def test_flick_rejects_delayed_motion_and_keeps_unobserved_axis_conservative(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        servo.send_split(None, start, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 750, 340, 0.9, 0.4, 8, 50))
        self.assertIsNone(tracker.reticle_gain)
        servo.send_split(None, start, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50))
        fresh = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        dx, _ = fresh.approach_move(start, 700, 340, 200, direct=True)
        _, dy = fresh.approach_move(start, 500, 540, 200, direct=True)
        self.assertEqual(dy, dx)
        self.assertLess(dx, 640)

    def test_flick_learns_short_travel_only_after_independent_confirmation(self) -> None:
        for axis in (0, 1):
            with self.subTest(axis=axis):
                tracker = cv_mod.CoastalAdaptiveTracker()
                servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)

                def ring(pos):
                    x, y = (pos, 340) if axis == 0 else (640, pos)
                    return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

                # Actual gain 4.6 instead of 3.2: both motions fall outside the 25% gate.
                for start, sent, travel in [(100, 920, 200), (300, 230, 50)]:
                    move = (sent, 0) if axis == 0 else (0, sent)
                    servo.send_split(None, ring(start), *move, move_fn=lambda *a, **kw: True)
                    servo.calibrate(ring(start + travel), direct=start == 100)
                    if start == 100:
                        servo.calibrate(ring(start + travel))  # same command is not confirmation
                        self.assertIsNone(tracker.reticle_gain)
                self.assertIsNone(tracker.reticle_gain)
                target = ring(400)
                delta = servo.approach_move(ring(200), target.cx, target.cy, 200, direct=True)
                self.assertEqual(abs(delta[axis]), round(200 * 4.32 * 0.78))

    def test_flick_does_not_learn_clipped_or_inconsistent_short_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for sent, travel in [(920, 200), (320, 0), (320, 70), (320, 50), (320, -50)]:
            servo.send_split(None, start, sent, 0, move_fn=lambda *a, **kw: True)
            servo.calibrate(cv_mod.CastReticle("miss", 500 + travel, 340, 0.9, 0.4, 8, 50), direct=sent == 920)
            self.assertIsNone(tracker.reticle_gain)

    def test_learned_vertical_flick_is_not_limited_to_four_inputs(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.2, 5.2)
        tracker.record_reticle_gain(5.2, 5.2)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 640, 480, 0.9, 0.4, 8, 50)
        dx, dy = servo.approach_move(start, 840, 80, 447, direct=True)
        self.assertAlmostEqual(dy / 5.2, -400, delta=1)
        self.assertAlmostEqual(dx / 5.2, 200, delta=1)
        events = []
        servo.send_split(None, start, dx, dy, move_fn=lambda _, x, y, **kw: events.append((x, y)),
                         between_chunks=lambda: events.append(None))
        self.assertEqual(events[1::2], [None] * 7)
        chunks = events[::2]
        self.assertTrue(all(abs(x) <= 460 and abs(y) <= 260 for x, y in chunks))
        self.assertEqual(tuple(map(sum, zip(*chunks))), (dx, dy))

    def test_late_response_and_reverse_correction_calibrate_fast_device(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)

        def ring(x, y=340):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        servo.send_split(None, ring(500), 998, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(ring(501, 360)))
        self.assertTrue(servo.awaiting_response(ring(490)))
        self.assertFalse(servo.awaiting_response(ring(999)))
        servo.calibrate(ring(999), direct=True)
        self.assertIsNone(tracker.reticle_gain)
        servo.send_split(None, ring(999), -200, 0, move_fn=lambda *a, **kw: True)
        self.assertTrue(servo.awaiting_response(ring(999)))
        self.assertFalse(servo.awaiting_response(ring(899)))
        servo.calibrate(ring(899))
        self.assertAlmostEqual(servo.gain_x, 2.06)

    def test_flick_does_not_pair_background_corrections_across_casts(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        start = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        for sign in (1, -1):
            servo = cv_mod._ReticleServo(tracker, 1.2, flick=True)
            servo.send_split(None, start, 120 * sign, 120 * sign, move_fn=lambda *a, **kw: True)
            end = replace(start, cx=start.cx + 100 * sign, cy=start.cy + 120 * sign)
            servo.calibrate(end)
            servo.calibrate(end)  # Re-reading one command must not count twice.
            if sign == 1:
                self.assertIsNone(tracker.reticle_gain)
        self.assertIsNone(tracker.reticle_gain)

    def test_flick_preserves_first_move_candidate_through_tiny_adjustment(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for sent, travel in [(400, 200), (-40, -20), (-160, -80)]:
            servo.send_split(None, start, sent, 0, move_fn=lambda *a, **kw: True)
            servo.calibrate(replace(start, cx=start.cx + travel), direct=sent == 400)
        self.assertAlmostEqual(servo.gain_x, 2.06)

    def test_camera_shift_cannot_write_long_term_flick_gain(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()

        def ring(x, y):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        # Recorded first moves include a camera shift. Corrections are independent
        # observations on the locked camera, not confirmations of the first ratio.
        for start, move, settled, correction, after in (
            ((623, 248), (1042, 80), (741, 293), (320, 42), (795, 301)),
            ((624, 236), (577, -31), (691, 282), (260, -25), (730, 282)),
            ((624, 235), (326, 0), (666, 282), (246, -1), (704, 287)),
        ):
            servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
            servo.send_split(None, ring(*start), *move, move_fn=lambda *a, **kw: True)
            servo.calibrate(ring(*settled), direct=True)
            servo.send_split(None, ring(*settled), *correction, move_fn=lambda *a, **kw: True)
            servo.calibrate(ring(*after))

        fresh = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        self.assertEqual(fresh.gain_x, 3.2)
        self.assertEqual(fresh.gain_y, 3.2)
        dx, dy = fresh.approach_move(ring(624, 235), 1024, 246, 400, direct=True)
        self.assertEqual(dx, 998)
        self.assertLessEqual(dy, 36)

    def test_flick_does_not_promote_a_single_slow_correction(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        ret = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        servo.send_split(None, ret, 320, 0, move_fn=lambda *a, **kw: True)
        servo.calibrate(cv_mod.CastReticle("miss", 554, 300, 0.9, 0.4, 8, 50))
        self.assertIsNone(tracker.reticle_gain)

    def test_flick_overrun_in_either_direction_falls_back_for_one_cast(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        fish = cv_mod.FishShadow(500, 340, 400, 82, (480, 325, 40, 30), 180, False, "ai_fish")
        target = cv_mod._TrackedFish.from_live(fish, 0.0)
        for x, y in ((800, 340), (500, 500)):
            self.assertTrue(tracker.allow_flick())
            start = cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)
            dx, dy = servo.approach_move(start, 500, 340, 300, direct=True)
            servo.send_split(None, start, dx, dy, move_fn=lambda *a, **kw: True)
            end = cv_mod.CastReticle("miss", 480 if dx else 500, 320 if dy else 340, 0.9, 0.4, 8, 50)
            self.assertTrue(servo.crossed_target(end, target))
            tracker.record_flick_result(overshot=True)
        self.assertFalse(tracker.allow_flick())
        self.assertTrue(tracker.allow_flick())

    def test_flick_distinguishes_frozen_capture_from_cast_radius_limit(self) -> None:
        for updated, reason in ((False, "timeout"), (True, "out_of_range")):
            with self.subTest(updated=updated):
                self._check_stalled_flick(updated, reason)

    def _check_stalled_flick(self, updated: bool, reason: str) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        def capture():
            if updated:
                frame[0, 0, 0] += 1  # Capture backend reuses the same buffer.
            return frame

        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        ring = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        rt = SimpleNamespace(stopped=False, controller=object(), capture_vertical_scale=1.0,
                             capture=capture, sleep=sleep, log=lambda *a, **kw: None)
        with (
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_execute_cancel_pull", return_value=cv_mod._ReleaseCancelled(
                reason="timeout", on_red=True, target=None,
            )) as cancel,
        ):
            cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: ring), SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                ocean_side="right", initial_target=fish, fish_detector=lambda _: [fish], direct_first_move=True,
            )
        expected_travel = 2118 if updated else 1318
        self.assertEqual(sum(call.args[1] for call in move.call_args_list), expected_travel)
        cancel.assert_called_once()
        self.assertEqual(cancel.call_args.args[0].reason, reason)

    def test_partial_split_stops_and_discards_motion(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        start = cv_mod.CastReticle("miss", 640, 540, 0.9, 0.4, 8, 50)
        end = cv_mod.CastReticle("miss", 640, 440, 0.9, 0.4, 8, 50)
        calls = []

        def send(_controller, dx, dy, **_kwargs):
            calls.append((dx, dy))
            return len(calls) != 2

        servo.send_split(object(), start, 0, -960, move_fn=send)
        self.assertEqual(calls, [(0, -240), (0, -240)])
        self.assertFalse(servo.has_motion_sample(end))
        self.assertIsNone(servo.predict_hint())
        servo.calibrate(end)
        self.assertEqual(tracker.reticle_gain, (4.0, 4.0))

    def test_direct_move_rejects_short_travel_but_learns_normal_gain(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4, 4)
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        start = cv_mod.CastReticle("miss", 640, 540, 0.9, 0.4, 8, 50)
        for y in (440, 540, 120, 340):
            servo.send_split(object(), start, 0, -960, move_fn=lambda *a, **kw: True)
            end = cv_mod.CastReticle("miss", 640, y, 0.9, 0.4, 8, 50)
            servo.calibrate(end, direct=True)
            if y == 340:
                self.assertAlmostEqual(servo.gain_y, 4.36)
            else:
                self.assertEqual(tracker.reticle_gain, (4.0, 4.0))
            self.assertEqual(servo.is_clamped(end), y == 540)

    def test_reticle_servo_calibration_clamp_and_rollback(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = cv_mod._ReticleServo(tracker, vertical_scale=1.0)
        self.assertFalse(servo.calibrated)

        r0 = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        moves: list[tuple[int, int]] = []
        servo.send_single(object(), r0, 200, 0, move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)))
        r1 = cv_mod.CastReticle("miss", 600, 300, 0.9, 0.4, 8, 50)
        servo.calibrate(r1)
        self.assertTrue(servo.calibrated)
        self.assertIsNotNone(tracker.reticle_gain)
        assert tracker.reticle_gain is not None
        self.assertAlmostEqual(tracker.reticle_gain[0], 0.55 * 3.2 + 0.45 * 2.0, places=3)

        # Clamped when a large delta barely moves the reticle.
        servo.send_single(object(), r1, 150, 0, move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)))
        self.assertTrue(servo.is_clamped(cv_mod.CastReticle("miss", 602, 300, 0.9, 0.4, 8, 50)))
        self.assertFalse(servo.is_clamped(cv_mod.CastReticle("miss", 630, 300, 0.9, 0.4, 8, 50)))

        # Nudge slips off solid -> rolls back to original solid lock cleanly.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(controller=object(), sleep=lambda _s: None, capture=lambda: frame)
        seq = iter([
            cv_mod.CastReticle("miss", 620, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
        ])
        nudge_moves: list[tuple[int, int]] = []
        outcome = servo.try_nudge_with_rollback(
            rt,  # type: ignore[arg-type]
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
            40,
            -20,
            detect_reticle=lambda _f, _h: next(seq, None),
            move_fn=lambda _c, dx, dy, **_kw: nudge_moves.append((dx, dy)),
        )
        self.assertIsInstance(outcome, cv_mod._NudgeHit)
        assert isinstance(outcome, cv_mod._NudgeHit)
        self.assertTrue(outcome.rolled_back)
        self.assertEqual(nudge_moves, [(40, -20), (-40, 20)])

        # Nudge slips off both forward and rollback -> _NudgeSlipped.
        seq_fail = iter([
            cv_mod.CastReticle("miss", 620, 300, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("miss", 600, 300, 0.9, 0.4, 8, 50),
        ])
        outcome_fail = servo.try_nudge_with_rollback(
            rt,  # type: ignore[arg-type]
            cv_mod.CastReticle("hit", 600, 300, 0.95, 0.96, 0, 180),
            40,
            0,
            detect_reticle=lambda _f, _h: next(seq_fail, None),
            move_fn=lambda _c, dx, dy, **_kw: None,
        )
        self.assertIsInstance(outcome_fail, cv_mod._NudgeSlipped)
        self.assertFalse(servo.has_motion_sample(r1))

    def test_strict_mode_without_initial_target_cancels_cleanly_on_empty_scan(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = [0.0]

        def _sleep(sec: float) -> None:
            clock[0] += sec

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
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        rets = iter([
            cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("red", 900, 570, 0.2, 0.6, 0, 400),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None))

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                coastal,  # type: ignore[arg-type]
                fvision,  # type: ignore[arg-type]
                mode="strict",
                initial_target=None,
                ocean_side="left",
                fish_detector=lambda _f: [],
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "target_lost")

    def test_gold_only_first_frame_flicker_preserves_first_live_snap_for_camera_shift_reanchor(self) -> None:
        initial_gold = cv_mod.FishShadow(
            260.0, 220.0, 420, 80.0, (240, 200, 40, 40), 380.0, is_gold=True, source="ai_gold",
        )
        nearby_ordinary = cv_mod.FishShadow(
            290.0, 235.0, 320, 50.0, (270, 220, 40, 30), 360.0, is_gold=False, source="ai_fish",
        )
        shifted_gold = cv_mod.FishShadow(
            620.0, 260.0, 430, 82.0, (600, 240, 40, 40), 260.0, is_gold=True, source="ai_gold",
        )
        ret = cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50)
        logs: list[str] = []
        rt = SimpleNamespace(log=lambda msg, **_kw: logs.append(str(msg)))

        # Frame 1: gold fish flickers out while an ordinary fish sits within 75px of the pre-aim
        # coordinates. `preserve_metadata=True` must keep `first_live_snap=True` and
        # `first_snap_miss_streak=1` (while `live_synced` stays False).
        phase0 = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_initial(initial_gold, 0.0))
        phase1 = cv_mod._refresh_phase_from_scan(
            phase0,
            ret,
            [nearby_ordinary],
            0.12,
            track_coastal_target=True,
            quality_policy="gold_only",
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertIsInstance(phase1, cv_mod._ApproachTarget)
        assert isinstance(phase1, cv_mod._ApproachTarget)
        self.assertTrue(phase1.target.first_live_snap)
        self.assertEqual(phase1.target.first_snap_miss_streak, 1)
        self.assertFalse(phase1.target.live_synced)
        self.assertTrue(phase1.target.is_gold)

        # Frame 2: the real gold fish appears ~331px away (>210px snap radius, <=460px re-anchor
        # radius). Because `first_live_snap` and `first_snap_miss_streak=1` were preserved, frame 2
        # hits `next_miss >= 2` and re-anchors cleanly onto the shifted gold fish.
        phase2 = cv_mod._refresh_phase_from_scan(
            phase1,
            ret,
            [shifted_gold],
            0.24,
            track_coastal_target=True,
            quality_policy="gold_only",
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertIsInstance(phase2, cv_mod._ApproachTarget)
        assert isinstance(phase2, cv_mod._ApproachTarget)
        self.assertAlmostEqual(phase2.target.x, shifted_gold.cx)
        self.assertAlmostEqual(phase2.target.y, shifted_gold.cy)
        self.assertFalse(phase2.target.first_live_snap)
        self.assertEqual(phase2.target.first_snap_miss_streak, 0)
        self.assertTrue(phase2.target.live_synced)
        self.assertTrue(any("已重锚" in m for m in logs))

    def test_awaiting_target_steering_step_cancels_when_target_is_lost(self) -> None:
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), vertical_scale=1.0)
        ret = cv_mod.CastReticle("miss", 500, 320, 0.9, 0.4, 8, 50)
        evidence = cv_mod._AimEvidence(last_frame=np.zeros((720, 1280, 3), dtype=np.uint8))
        rt = SimpleNamespace(log=lambda *_a, **_kw: None)

        strict_res = cv_mod._compute_steering_step(
            cv_mod._AwaitingTarget(),
            ret,
            servo,
            predictive_lead=False,
            evidence=evidence,
            runtime=rt,  # type: ignore[arg-type]
        )
        self.assertEqual(
            strict_res,
            cv_mod._ExitNeedCancelPull(reason="target_lost", abort_triggered=False, target=None),
        )

    def test_flick_recovers_from_red_shore_deflection_instead_of_cancelling(self) -> None:
        fish = cv_mod.FishShadow(760, 340, 400, 82, (740, 325, 40, 30), 180, False, "ai_fish")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = [0.0]
        moves: list[tuple[int, int]] = []
        # 1) Start on miss(500,340), flick overshoots onto shore red(920,340).
        # 2) Settling confirms red(920,340), then closed-loop pulls left toward fish(760,340).
        # 3) Due to cliff deflection/camera shift, red moves sideways/backwards to (932,350)
        #    until past response.deadline — must NOT cancel, must clear history and keep steering back!
        # 4) Next step pulls reticle back onto water miss(810,340) -> hit(760,340).
        stage = [0]
        commands = set()

        def sleep(seconds: float) -> None:
            now[0] += seconds

        def detect(*_args, **_kwargs):
            frame[0, 0, 0] = (int(frame[0, 0, 0]) + 1) % 250
            m = len(commands)
            if m == 0:
                return cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
            if m == 1:
                # After first flick (which may split into chunks, recorded as 1 or 2 moves)
                return cv_mod.CastReticle("red", 920, 340, 0.85, 0.7, 0, 320)
            if m == 2:
                # Deflected backwards/sideways while red -> negative progress past 0.45s deadline!
                stage[0] += 1
                return cv_mod.CastReticle("red", 934, 352, 0.85, 0.7, 0, 320)
            if m == 3:
                return cv_mod.CastReticle("miss", 810, 340, 0.9, 0.4, 8, 50)
            return cv_mod.CastReticle("hit", 760, 340, 0.96, 0.95, 0, 180)

        def send(_ctrl, dx: int, dy: int, **_kw):
            commands.add(int(frame[0, 0, 0]))
            moves.append((dx, dy))
            return True

        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(3.5, 3.5)
        rt = SimpleNamespace(
            stopped=False, controller=object(), capture_vertical_scale=1.0,
            capture=lambda: frame, sleep=sleep, log=lambda *a, **kw: None,
        )
        with (
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: now[0]),
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=send),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_execute_cancel_pull") as cancel,
        ):
            result = cv_mod.aim_and_cast_reticle(
                rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                SimpleNamespace(detect_cast_reticle=detect),  # type: ignore[arg-type]
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),  # type: ignore[arg-type]
                ocean_side="right", initial_target=fish, tracker=tracker,
                fish_detector=lambda _: [fish], direct_first_move=True,
            )
        self.assertEqual(result.status, "hit_cast")
        cancel.assert_not_called()
        self.assertGreaterEqual(stage[0], 2)

    def test_red_cancel_releases_immediately_without_dragging_into_water(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        red_ret = cv_mod.CastReticle("red", 950, 460, 0.88, 0.75, 0, 340)
        evidence = cv_mod._AimEvidence(last_frame=frame, last_ret=red_ret)
        servo = cv_mod._ReticleServo(cv_mod.CoastalAdaptiveTracker(), 1.0, flick=True)
        rt = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _: None, capture=lambda: frame, log=lambda *a, **kw: None)
        moves: list[tuple[int, int]] = []
        plan = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=None),
            runtime=rt,  # type: ignore[arg-type]
            servo=servo,
            evidence=evidence,
            detect_reticle=lambda _f, _h: None,
            move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)),
            ocean_side="right",
            cancel_direction="down",
            verify_fish_before_release=True,
            quality_policy="all",
            track_coastal_target=True,
        )
        self.assertEqual(plan, cv_mod._ReleaseCancelled(reason="out_of_range", on_red=True, target=None))
        self.assertEqual(moves, [])
        self.assertEqual(evidence.last_red_xy, (950, 460))

    def test_red_reticle_close_to_target_probes_outward_and_moves_briskly(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        servo = cv_mod._ReticleServo(tracker, 1.0, flick=True)
        red_mid = cv_mod.CastReticle("red", 600, 340, 0.85, 0.7, 0, 300)
        miss_mid = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        dx_red, _ = servo.approach_move(red_mid, 690, 340, 90.0)
        dx_miss, _ = servo.approach_move(miss_mid, 690, 340, 90.0)
        self.assertGreater(dx_red, dx_miss)

        # Within 34px on red: immediately enter hex micro-probe at step=1 with 1.35x scale (never stall at step=0).
        fish = cv_mod.FishShadow(604, 342, 220, 75.0, (584, 327, 40, 30), 180.0, False, "ai_fish")
        phase = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(fish, 0.0))
        evidence = cv_mod._AimEvidence(last_frame=np.zeros((720, 1280, 3), dtype=np.uint8))
        rt = SimpleNamespace(log=lambda *_a, **_kw: None)
        step = cv_mod._compute_steering_step(
            phase, red_mid, servo, predictive_lead=False, evidence=evidence, runtime=rt,  # type: ignore[arg-type]
        )
        self.assertIsInstance(step, cv_mod._SteeringMove)
        assert isinstance(step, cv_mod._SteeringMove)
        self.assertIsInstance(step.phase, cv_mod._MicroProbing)
        assert isinstance(step.phase, cv_mod._MicroProbing)
        self.assertEqual(step.phase.step, 1)
        self.assertAlmostEqual(step.phase.scale, 1.35)

    def test_camera_motion_tracker_compensates_elevation_drop_for_gain_and_fish_tracking(self) -> None:
        import cv2 as _cv2

        rng = np.random.default_rng(7)
        base = _cv2.GaussianBlur(rng.integers(20, 235, (720, 1280, 3), dtype=np.uint8), (5, 5), 1.5)
        shifted = _cv2.warpAffine(base, np.float32([[1, 0, -40], [0, 1, -80]]), (1280, 720))
        tracker_cam = cv_mod._AimCameraMotionTracker()
        self.assertEqual(tracker_cam.observe(base), (0.0, 0.0))
        dx, dy = tracker_cam.observe(shifted)
        self.assertAlmostEqual(dx, -40.0, delta=2.0)
        self.assertAlmostEqual(dy, -80.0, delta=2.0)

        # World-space calibration: reticle moved +100px on screen while camera panned -100px
        # => true world travel = +200px, so 800 mouse counts yields world gain ~4.0 (not 8.0!).
        adapt = cv_mod.CoastalAdaptiveTracker()
        adapt.record_reticle_gain(4.0, 4.0)
        servo = cv_mod._ReticleServo(adapt, 1.0, flick=True)
        start = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        servo.send_split(None, start, 800, 0, move_fn=lambda *a, **kw: True)
        end = cv_mod.CastReticle("miss", 600, 340, 0.9, 0.4, 8, 50)
        self.assertFalse(servo.awaiting_response(end, bg_shift=(-100.0, 0.0)))
        servo.calibrate(end, direct=True, bg_shift=(-100.0, 0.0))
        self.assertAlmostEqual(servo.gain_x, 4.0, delta=0.05)

        # Elevation drop (-80px): reticle commanded downward (+160 counts -> +40px) lands at screen -40px,
        # which is +40px in world space -> NOT awaiting response!
        servo.send_split(None, start, 0, 160, move_fn=lambda *a, **kw: True)
        after_drop = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        self.assertTrue(servo.awaiting_response(after_drop, bg_shift=(0.0, 0.0)))
        self.assertFalse(servo.awaiting_response(after_drop, bg_shift=(0.0, -80.0)))

        # Fish tracking across -80px elevation jump re-matches the shifted fish seamlessly.
        fish_before = cv_mod.FishShadow(700.0, 360.0, 300, 80.0, (680, 345, 40, 30), 200.0, False, "ai_fish")
        fish_after = cv_mod.FishShadow(704.0, 282.0, 300, 80.0, (684, 267, 40, 30), 200.0, False, "ai_fish")
        phase0 = cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_live(fish_before, 0.0))
        phase1 = cv_mod._refresh_phase_from_scan(
            phase0,
            after_drop,
            [fish_after],
            0.12,
            track_coastal_target=True,
            quality_policy="all",
            runtime=SimpleNamespace(log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            bg_shift=(0.0, -80.0),
        )
        self.assertIsInstance(phase1, cv_mod._ApproachTarget)
        assert isinstance(phase1, cv_mod._ApproachTarget)
        self.assertAlmostEqual(phase1.target.y, 282.0)

    def test_red_reticle_history_predicts_hint_for_local_fast_path(self) -> None:
        import cv2 as _cv2

        hist = cv_mod._ReticleHistory()
        red = cv_mod.CastReticle("red", 800, 400, 0.85, 0.7, 0, 300)
        hist.record(red, (-200, 80))
        self.assertEqual(hist.predict_hint(4.0, 4.0), (750, 420))

        # Verify CoastalVision.detect_cast_reticle finds a hollow red ring via the local hint crop.
        img = np.full((720, 1280, 3), (80, 130, 70), dtype=np.uint8)
        _cv2.ellipse(img, (750, 420), (34, 26), 0, 0, 360, (25, 25, 240), 3)
        _cv2.circle(img, (750, 420), 4, (25, 25, 240), -1)
        vision = cv_mod.CoastalVision()
        with patch.object(cv_mod, "get_reticle_classifier", return_value=None):
            hit = vision.detect_cast_reticle(img, hint_xy=(760, 415))
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.state, "red")
        self.assertAlmostEqual(hit.cx, 750, delta=4)
        self.assertAlmostEqual(hit.cy, 420, delta=4)

    def test_first_live_snap_large_camera_shift_starts_valid_flick_observation(self) -> None:
        from obsyc.agent.flick_calibration import FlickModel

        pre_aim = cv_mod.FishShadow(782.0, 321.0, 300, 80.0, (762, 306, 40, 30), 172.0, False, "ai_fish")
        live_aim = cv_mod.FishShadow(728.0, 200.0, 300, 80.0, (708, 185, 40, 30), 200.0, False, "ai_fish")
        cur_target = cv_mod._TrackedFish.from_initial(pre_aim, 0.0)
        ret = cv_mod.CastReticle("miss", 928, 458, 0.9, 0.4, 8, 50)
        rt = SimpleNamespace(log=lambda *_a, **_kw: None)

        phase1 = cv_mod._refresh_phase_from_scan(
            cv_mod._ApproachTarget(target=cur_target),
            ret,
            [live_aim],
            0.12,
            track_coastal_target=True,
            quality_policy="all",
            runtime=rt,  # type: ignore[arg-type]
        )
        live = cv_mod._phase_target(phase1)
        self.assertIsNotNone(live)
        assert live is not None
        self.assertTrue(live.live_synced)
        trial = FlickModel().snapshot()
        cv_mod._observe_flick(
            trial,
            ret,
            live.detection,
            [live_aim],
            0.12,
            cur_target,
            (0.0, 0.0),
            rt,  # type: ignore[arg-type]
            reset=(cur_target is None or not cur_target.live_synced or live.identity is not cur_target.identity),
        )
        self.assertIsNotNone(trial.current)
        assert trial.current is not None
        self.assertTrue(trial.current.association_valid)
        self.assertEqual(trial.current.fish_xy, (728.0, 200.0))

    def test_flick_startup_reuse_unseen_confirm_fast_settle_and_scaled_cancel(self) -> None:
        from dataclasses import replace

        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
        f2 = np.full((720, 1280, 3), 50, dtype=np.uint8)
        target = cv_mod.FishShadow(640.0, 340.0, 400, 82.0, (620, 325, 40, 30), 180.0, False, "ai_fish")
        hit = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 0, 195)
        miss_far = cv_mod.CastReticle("miss", 640, 240, 0.9, 0.4, 8, 50)
        red = cv_mod.CastReticle("red", 760, 420, 0.9, 0.8, 0, 100)

        # 1. initial_frame skips pre-LMB capture; flick uses 0.16s hold while adaptive pond keeps 0.36s.
        for amode, exp_hold in ((None, 0.16), ("pond", 0.36)):
            caps, sleeps = [0], []
            rt = SimpleNamespace(
                stopped=False, controller=object(), capture_vertical_scale=1.0, frame_viewport=None,
                capture=lambda c=caps: (c.__setitem__(0, c[0] + 1), f1)[1],
                sleep=sleeps.append, log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
            )
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
                patch.object(fv_mod, "set_left_hold", return_value=True),
            ):
                r = cv_mod.aim_and_cast_reticle(
                    rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                    SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: hit),  # type: ignore[arg-type]
                    SimpleNamespace(tool_tab_ready=False),  # type: ignore[arg-type]
                    mode="strict", ocean_side="left", initial_target=target, direct_first_move=True,
                    adaptive_mode=amode, verify_fish_before_release=False, initial_frame=f0,
                )
            self.assertEqual((r.status, caps[0], round(sleeps[0], 2)), ("hit_cast", 1, exp_hold))

        # 2. _FlickSettler fast_exit_far exits on sample 2 when far (>50px) and trailing <=18px.
        tr = cv_mod.CoastalAdaptiveTracker()
        tr.record_reticle_gain(4.0, 4.0)
        servo = cv_mod._ReticleServo(tr, 1.0, flick=True)
        settler = cv_mod._FlickSettler()
        settler.start()
        tk = cv_mod._TrackedFish.from_live(target, 0.0)
        rt_n = SimpleNamespace(log=lambda *_a, **_kw: None, stopped=False, capture=lambda: f1, sleep=lambda _s: None)
        a1, _ = settler.observe(ret=miss_far, frame=f1, cur_target=tk, move_bg=(0.0, 0.0), last_step_bg=(0.0, 0.0), servo=servo, tracker=tr, trial=None, runtime=rt_n)  # type: ignore[arg-type]
        a2, _ = settler.observe(ret=replace(miss_far, cy=254), frame=f2, cur_target=tk, move_bg=(0.0, 0.0), last_step_bg=(0.0, 0.0), servo=servo, tracker=tr, trial=None, runtime=rt_n)  # type: ignore[arg-type]
        self.assertEqual((a1, a2), ("continue", "done"))

        # 3. _confirm_verified_hit: reuse_frame skips capture & camera.observe; unseen fragmented/chained
        # rings run 65ms recheck and fail closed (timeout) when <120ms deadline headroom remains.
        cam_obs = [0]
        fake_cam = SimpleNamespace(observe=lambda _f: cam_obs.__setitem__(0, cam_obs[0] + 1), move_shift=(0.0, 0.0), consume_fish_shift=lambda: (0.0, 0.0))
        res_reuse = cv_mod._confirm_verified_hit(
            ret=hit, phase=cv_mod._ApproachTarget(target=tk), now_t=0.5, aim_deadline=4.5, center_nudges_done=1,
            quality_policy="all", runtime=SimpleNamespace(stopped=False, capture=lambda: self.fail("no cap"), sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0), detect_reticle=lambda *_a: self.fail("no det"),
            scan_fish=lambda *_a: [target], abort_check=None, move_fn=lambda *_a, **_kw: True,
            monotonic_fn=lambda: 0.5, camera=fake_cam, reuse_frame=f1, reuse_anchor_xy=(620, 340),  # type: ignore[arg-type]
        )
        self.assertEqual((isinstance(res_reuse, cv_mod._ExitHitLocked), cam_obs[0]), (True, 0))

        for cu, cf, tr_n, dl, exp_t in (
            (False, True, 4, 4.5, cv_mod._RecheckContinue),
            (False, True, 2, 4.5, cv_mod._ExitHitLocked),
            (True, False, 0, 0.10, cv_mod._ExitNeedCancelPull),
            (False, True, 4, 0.10, cv_mod._ExitNeedCancelPull),
        ):
            sl_u, seq_u = [], iter([replace(hit, transitions=tr_n), cv_mod.CastReticle("miss", 640, 340, 0.9, 0.4, 8, 50)])
            ru = cv_mod._confirm_verified_hit(
                ret=replace(hit, transitions=tr_n), phase=cv_mod._ApproachTarget(target=tk), now_t=0.0,
                aim_deadline=dl, center_nudges_done=0, quality_policy="all",
                runtime=SimpleNamespace(stopped=False, capture=lambda: f1, sleep=sl_u.append, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
                servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0), detect_reticle=lambda *_a, it=seq_u: next(it),
                scan_fish=lambda *_a: [], abort_check=None, move_fn=lambda *_a, **_kw: True,
                monotonic_fn=lambda: 0.0, confirm_unseen_hit=cu, confirm_fragmented_unseen_hit=cf,
            )
            self.assertIsInstance(ru, exp_t)
            if dl > 1.0:
                self.assertEqual(len(sl_u), 1 if tr_n >= 4 else 0)

        # 4. Scaled cancel pull: stale red (fast_red_release=False) does NOT shortcut even on abort_triggered=True,
        # while high-DPI pull scales past 480/260 into chunked moves and reaches red.
        tr_hi = cv_mod.CoastalAdaptiveTracker()
        tr_hi.record_reticle_gain(6.0, 8.0)
        sv_hi = cv_mod._ReticleServo(tr_hi, 1.0, flick=True)
        ev_red = cv_mod._AimEvidence(last_frame=f0, last_ret=red)
        moves_c: list[tuple[int, int]] = []
        plan_stale = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull("duration_reached", abort_triggered=True, target=tk),
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=sv_hi, evidence=ev_red, detect_reticle=lambda *_a: miss_far,
            move_fn=lambda _c, dx, dy, **_kw: moves_c.append((dx, dy)),
            ocean_side="right", cancel_direction="left", verify_fish_before_release=True,
            quality_policy="all", track_coastal_target=True, fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertTrue(isinstance(plan_stale, cv_mod._ReleaseCancelled) and not plan_stale.on_red and len(moves_c) > 7)
        ev_fresh = cv_mod._AimEvidence(last_frame=f1, last_ret=red)
        plan_fresh = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull("timeout", abort_triggered=False, target=tk),
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=sv_hi, evidence=ev_fresh, detect_reticle=lambda *_a: self.fail("should shortcut"),
            move_fn=lambda *_a, **_kw: self.fail("should not move"),
            ocean_side="right", cancel_direction="left", verify_fish_before_release=True,
            quality_policy="all", track_coastal_target=True, fast_red_release=True, scaled_cancel_pull=True,
        )
        self.assertTrue(isinstance(plan_fresh, cv_mod._ReleaseCancelled) and plan_fresh.on_red)

        # 5. Round 24 R1 + F1: duplicate red frames during down & lateral cancel pulls never shortcut on_red=True,
        # while down pull scales past 240 into chunked moves and accepts fresh red on subsequent frame.
        down_dup_moves: list[tuple[int, int]] = []
        plan_down_dup = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull("duration_reached", abort_triggered=True, target=tk),
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: f0, sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=sv_hi, evidence=cv_mod._AimEvidence(last_frame=f0, last_ret=red), detect_reticle=lambda *_a: red,
            move_fn=lambda _c, dx, dy, **_kw: down_dup_moves.append((dx, dy)),
            ocean_side="right", cancel_direction="down", verify_fish_before_release=True,
            quality_policy="all", track_coastal_target=True, fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertTrue(isinstance(plan_down_dup, cv_mod._ReleaseCancelled) and not plan_down_dup.on_red and len(down_dup_moves) > 5)

        down_seq, down_ok_moves = iter([f0, f1]), []
        plan_down_ok = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull("timeout", abort_triggered=False, target=tk),
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: next(down_seq, f1), sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=sv_hi, evidence=cv_mod._AimEvidence(last_frame=f0, last_ret=red), detect_reticle=lambda *_a: red,
            move_fn=lambda _c, dx, dy, **_kw: down_ok_moves.append((dx, dy)),
            ocean_side="right", cancel_direction="down", verify_fish_before_release=True,
            quality_policy="all", track_coastal_target=True, fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertTrue(isinstance(plan_down_ok, cv_mod._ReleaseCancelled) and plan_down_ok.on_red and len(down_ok_moves) > 4)

        lat_dup_moves: list[tuple[int, int]] = []
        plan_lat_dup = cv_mod._execute_cancel_pull(
            cv_mod._ExitNeedCancelPull("duration_reached", abort_triggered=True, target=tk),
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: f0, sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=sv_hi, evidence=cv_mod._AimEvidence(last_frame=f0, last_ret=red), detect_reticle=lambda *_a: red,
            move_fn=lambda _c, dx, dy, **_kw: lat_dup_moves.append((dx, dy)),
            ocean_side="right", cancel_direction="left", verify_fish_before_release=True,
            quality_policy="all", track_coastal_target=True, fast_red_release=False, scaled_cancel_pull=True,
        )
        self.assertTrue(isinstance(plan_lat_dup, cv_mod._ReleaseCancelled) and not plan_lat_dup.on_red and len(lat_dup_moves) > 0)

        # 6. Round 24 R2: after _confirm_verified_hit returns a recheck red on f2, steering snapshots f2 (not f1)
        # so a duplicate f2 red on immediate abort/timeout cannot bypass cancel pull as a "fresh" red frame.
        f3 = np.full((720, 1280, 3), 75, dtype=np.uint8)
        r2_caps = iter([f1, f2, f2, f2])
        r2_moves: list[tuple[int, int]] = []
        r2_rt = SimpleNamespace(
            stopped=False, controller=object(), capture_vertical_scale=1.0, frame_viewport=None,
            capture=lambda: next(r2_caps, f3), sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        seen_cancel_plans: list[cv_mod._ReleaseCancelled] = []
        orig_settle_cancel = cv_mod._settle_cancelled_release

        def _spy_settle_cancel(*a, **kw):
            seen_cancel_plans.append(a[0])
            return orig_settle_cancel(*a, **kw)

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: r2_moves.append((dx, dy)) or True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "_settle_cancelled_release", side_effect=_spy_settle_cancel),
        ):
            r2_out = cv_mod.aim_and_cast_reticle(
                r2_rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                SimpleNamespace(detect_cast_reticle=lambda img, *_a, **_kw: hit if img is f1 else (red if img is f2 else miss_far)),  # type: ignore[arg-type]
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False, click_ready=False, is_bite_prompt_visible=lambda _f: False),  # type: ignore[arg-type]
                mode="strict", ocean_side="right", initial_target=target, direct_first_move=True,
                verify_fish_before_release=True, initial_frame=f0, timeout_s=4.0,
                fish_detector=lambda _f: [target],
                abort_check=lambda _f, _r: "duration_reached" if len(r2_moves) >= 1 else None,
            )
        self.assertEqual(r2_out.status, "cancelled")
        self.assertEqual(len(seen_cancel_plans), 1)
        self.assertFalse(seen_cancel_plans[0].on_red)
        self.assertGreater(len(r2_moves), 2)

        # 7. Round 2 deep optimizations:
        # (a) flick tiered center-nudge thresholds (23/25px) vs default (17/18px);
        self.assertIsNone(cv_mod._plan_verified_center_nudge(22.0, 0.0, tracked=None, center_nudges_done=0, predictive_lead=False, first_min_offset=23.0, second_min_offset=25.0)[0])
        self.assertIsNotNone(cv_mod._plan_verified_center_nudge(24.0, 0.0, tracked=None, center_nudges_done=0, predictive_lead=False, first_min_offset=23.0, second_min_offset=25.0)[0])
        self.assertIsNone(cv_mod._plan_verified_center_nudge(24.0, 0.0, tracked=None, center_nudges_done=1, predictive_lead=False, first_min_offset=23.0, second_min_offset=25.0)[0])
        self.assertIsNotNone(cv_mod._plan_verified_center_nudge(26.0, 0.0, tracked=None, center_nudges_done=1, predictive_lead=False, first_min_offset=23.0, second_min_offset=25.0)[0])
        self.assertIsNotNone(cv_mod._plan_verified_center_nudge(18.0, 0.0, tracked=None, center_nudges_done=1, predictive_lead=False)[0])

        # (b) flick micro-probe early exit when pre-hold target was never reacquired for >=3 scans;
        stale_t = replace(cv_mod._TrackedFish.from_initial(target, 0.0), first_snap_miss_streak=3)
        early_probe = cv_mod._compute_steering_step(
            cv_mod._MicroProbing(target=stale_t, anchor=(640.0, 340.0), scale=1.0, step=1),
            miss_far, servo, predictive_lead=False, evidence=cv_mod._AimEvidence(last_frame=f0), runtime=rt_n,  # type: ignore[arg-type]
        )
        self.assertTrue(isinstance(early_probe, cv_mod._ExitNeedCancelPull) and early_probe.reason == "on_target_miss")

        # (c) unseen-shadow release log includes cov/tr/复核2次 diagnostic tag;
        unseen_logs: list[str] = []
        ru_log = cv_mod._confirm_verified_hit(
            ret=replace(hit, transitions=2), phase=cv_mod._ApproachTarget(target=tk), now_t=0.0,
            aim_deadline=4.5, center_nudges_done=0, quality_policy="all",
            runtime=SimpleNamespace(stopped=False, capture=lambda: f1, sleep=lambda _s: None, log=lambda m, **_kw: unseen_logs.append(m)),  # type: ignore[arg-type]
            servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0), detect_reticle=lambda *_a: replace(hit, transitions=2),
            scan_fish=lambda *_a: [], abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
        )
        self.assertIsInstance(ru_log, cv_mod._ExitHitLocked)
        self.assertTrue(any("cov=0.97, tr=2, 复核2次=False" in m for m in unseen_logs))

        # (d) aim-loop stamina OCR gating (flick_enhanced only):
        #     - 0 OCRs after reticle_ever_seen or healthy food HUD with toast_ready=True;
        #     - fallback OCR when toast_ready=False so low-stamina toasts are never missed;
        #     - immediate OCR on hunger_zero / late low_stamina_toast;
        #     - non-flick (adaptive_flick / center_recheck) preserves original streak==2 OCR behavior!
        for case_name, direct_flag, amode_flag, det_seq, fv_hud, ocr_hit, exp_status, exp_ocr in (
            ("mid_aim_miss", True, None, [miss_far, None, None, None, None, None, None, None], None, True, "cancelled", 0),
            ("healthy_hud_toast_ready", True, None, [None, None, None, None, None, None, None, None], SimpleNamespace(ready=True, toast_ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "cancelled", 0),
            ("healthy_hud_no_toast_tpl", True, None, [None, None, None, None], SimpleNamespace(ready=True, toast_ready=False, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "stamina", 1),
            ("fv_not_ready_toast_ready", True, None, [None, None, None, None], SimpleNamespace(ready=False, toast_ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "stamina", 1),
            ("english_toast_pill_override", True, None, [None, None, None], SimpleNamespace(ready=True, toast_ready=True, has_center_toast_pill=lambda _f: True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "stamina", 1),
            ("hunger_zero", True, None, [None, None, None], SimpleNamespace(ready=True, toast_ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=True, low_stamina_toast=False)), True, "stamina", 1),
            ("late_toast", True, None, [None, None, None], SimpleNamespace(ready=True, toast_ready=True, inspect=lambda _f, c=[0]: (c.__setitem__(0, c[0] + 1), SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=c[0] >= 2))[1]), True, "stamina", 1),
            ("non_flick_center_recheck", False, None, [miss_far, None, None], SimpleNamespace(ready=True, toast_ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "stamina", 1),
            ("non_flick_adaptive_pond", True, "pond", [None, None], SimpleNamespace(ready=True, toast_ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False)), True, "stamina", 1),
        ):
            ocr_cnt = [0]
            it_d = iter(det_seq)
            rt_st = SimpleNamespace(
                stopped=False, controller=object(), capture_vertical_scale=1.0, frame_viewport=None,
                capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None,
                find_text=lambda *_a, **_kw: (ocr_cnt.__setitem__(0, ocr_cnt[0] + 1), object() if ocr_hit else None)[1],
            )
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
                patch.object(fv_mod, "set_left_hold", return_value=True),
            ):
                res_st = cv_mod.aim_and_cast_reticle(
                    rt_st, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                    SimpleNamespace(detect_cast_reticle=lambda *_a, **_kw: next(it_d, None)),  # type: ignore[arg-type]
                    SimpleNamespace(tool_tab_ready=False, rod_action_ready=False, click_ready=False, is_bite_prompt_visible=lambda _f: False),  # type: ignore[arg-type]
                    mode="strict", ocean_side="right", initial_target=target, direct_first_move=direct_flag,
                    adaptive_mode=amode_flag, verify_fish_before_release=False, initial_frame=f0, timeout_s=4.0, food_vision=fv_hud,
                )
            self.assertEqual((case_name, res_st.status, ocr_cnt[0]), (case_name, exp_status, exp_ocr))

        # (e) Intentional 41-52px center nudge reused on the next fresh frame measures drift against
        #     expected_landing_xy (not pre-nudge xy), so an occluded shadow still passes stable_lock,
        #     while genuine >40px overshoot beyond expected_landing_xy is still rejected.
        nudge_target = cv_mod.FishShadow(700.0, 340.0, 420, 75.0, (680, 325, 40, 30), 80.0, False, "ai_fish")
        nudge_hit_pre = cv_mod.CastReticle("hit", 640, 340, 0.95, 0.97, 1, 200)
        nudge_hit_post = cv_mod.CastReticle("hit", 690, 340, 0.95, 0.97, 1, 200)
        nudge_hit_over = cv_mod.CastReticle("hit", 745, 340, 0.95, 0.97, 1, 200)
        nudge_res = cv_mod._confirm_verified_hit(
            ret=nudge_hit_pre, phase=cv_mod._ApproachTarget(target=cv_mod._TrackedFish.from_initial(nudge_target, 0.0)),
            now_t=0.0, aim_deadline=4.5, center_nudges_done=0, quality_policy="all",
            runtime=SimpleNamespace(stopped=False, controller=object(), capture=lambda: f1, sleep=lambda _s: None, log=lambda *_a, **_kw: None),  # type: ignore[arg-type]
            servo=servo, evidence=cv_mod._AimEvidence(last_frame=f0), detect_reticle=lambda *_a: nudge_hit_pre,
            scan_fish=lambda *_a: [nudge_target], abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.0,
        )
        self.assertIsInstance(nudge_res, cv_mod._RecheckContinue)
        assert isinstance(nudge_res, cv_mod._RecheckContinue)
        self.assertTrue(nudge_res.center_nudge_used)
        self.assertIsNotNone(nudge_res.expected_landing_xy)
        assert nudge_res.expected_landing_xy is not None
        self.assertEqual(nudge_res.expected_landing_xy, (688, 340))

        # Fresh post-nudge frame landing at (690, 340) (+50px from pre-nudge, 1px from expected) with occluded fish casts!
        post_ok = cv_mod._confirm_verified_hit(
            ret=nudge_hit_post, phase=nudge_res.phase, now_t=0.1, aim_deadline=4.5, center_nudges_done=1,
            quality_policy="all", runtime=rt_n, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f1),  # type: ignore[arg-type]
            detect_reticle=lambda *_a: self.fail("should reuse post-nudge frame"),
            scan_fish=lambda *_a: [], abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.1,
            reuse_frame=f2, reuse_anchor_xy=nudge_res.expected_landing_xy,
        )
        self.assertIsInstance(post_ok, cv_mod._ExitHitLocked)
        # Genuine >40px overshoot beyond expected_landing_xy (745 vs 691 = 54px) is still rejected!
        post_bad = cv_mod._confirm_verified_hit(
            ret=nudge_hit_over, phase=nudge_res.phase, now_t=0.1, aim_deadline=4.5, center_nudges_done=1,
            quality_policy="all", runtime=rt_n, servo=servo, evidence=cv_mod._AimEvidence(last_frame=f1),  # type: ignore[arg-type]
            detect_reticle=lambda *_a: self.fail("should reuse post-nudge frame"),
            scan_fish=lambda *_a: [], abort_check=None, move_fn=lambda *_a, **_kw: True, monotonic_fn=lambda: 0.1,
            reuse_frame=f2, reuse_anchor_xy=nudge_res.expected_landing_xy,
        )
        self.assertIsInstance(post_bad, cv_mod._RecheckContinue)

        # End-to-end inside aim_and_cast_reticle: 50px intentional nudge lands at (690, 340) with occluded shadow -> casts!
        e2e_caps = iter([f1, f1, f2])
        e2e_rt = SimpleNamespace(
            stopped=False, controller=object(), capture_vertical_scale=1.0, frame_viewport=None,
            capture=lambda: next(e2e_caps, f2), sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, find_text=lambda *_a, **_kw: None,
        )
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            e2e_res = cv_mod.aim_and_cast_reticle(
                e2e_rt, SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                SimpleNamespace(detect_cast_reticle=lambda img, *_a, **_kw: nudge_hit_pre if img is f1 else nudge_hit_post),  # type: ignore[arg-type]
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False, click_ready=False, is_bite_prompt_visible=lambda _f: False),  # type: ignore[arg-type]
                mode="strict", ocean_side="right", initial_target=nudge_target, direct_first_move=True,
                verify_fish_before_release=True, initial_frame=f0, timeout_s=4.0,
                fish_detector=lambda img: [nudge_target] if img is f1 else [],
            )
        self.assertEqual((e2e_res.status, e2e_res.drop_xy), ("hit_cast", (690, 340)))


if __name__ == "__main__":
    unittest.main()
