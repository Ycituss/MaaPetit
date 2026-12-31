"""Tests for humanized mouse/camera motion pacing in `relative_camera()` (`MouseMotionSpeed`)."""
from __future__ import annotations

import os
import time as wall_time
import unittest
from unittest import mock

from obsyc.agent.navigation import controller as ctrl_mod
from obsyc.agent.navigation.controller import (
    _DEFAULT_MOUSE_MOTION_SPEED,
    _MOUSE_MOTION_PRESETS,
    _ease_in_out,
    _humanized_motion_steps,
    _resolve_motion_profile,
    relative_camera,
)
from obsyc.agent.task_control import ForegroundSession
from tests.test_cursor_bounds import _FakeWin32User32, _Job, _make_win32_adapter
from tests.test_focus_lost_debounce import _FakeContext


class _FakeSession(ForegroundSession):
    """Use the real focus policy with deterministic generation changes.

    `bump_generation_after` counts only `require_foreground=True` calls, i.e. real
    `adapter.check()` invocations -- not the extra plain `wait()` calls `task_time.sleep()`
    makes internally via `monotonic()` -- so the generation bump lands deterministically
    regardless of real wall-clock sleep jitter.
    """

    def __init__(self, *, speed: str = "natural", bump_generation_after: int | None = None):
        super().__init__(_FakeContext())
        self.mouse_motion_speed = speed
        self._bump_generation_after = bump_generation_after
        self._check_calls = 0

    def wait(self, adapter=None, *, require_foreground: bool = False, allow_background: bool = False) -> None:
        if not require_foreground:
            return
        self._check_calls += 1
        if self._bump_generation_after is not None and self._check_calls > self._bump_generation_after:
            self._generation += 1

    def active_seconds(self) -> float:
        return wall_time.monotonic()

    def stopped(self) -> bool:
        return False


class TestEaseInOut(unittest.TestCase):
    def test_endpoints_and_midpoint(self) -> None:
        self.assertEqual(_ease_in_out(0.0), 0.0)
        self.assertEqual(_ease_in_out(1.0), 1.0)
        self.assertAlmostEqual(_ease_in_out(0.5), 0.5)

    def test_monotonic_increasing(self) -> None:
        samples = [_ease_in_out(u / 20) for u in range(21)]
        self.assertEqual(samples, sorted(samples))

    def test_eases_into_and_out_of_the_motion(self) -> None:
        # Smoothstep accelerates in / decelerates out: the first tenth of travel covers much
        # less ground than a linear ramp would, and the middle covers more than the edges.
        self.assertLess(_ease_in_out(0.1), 0.1 * 1.5)
        self.assertGreater(_ease_in_out(0.5) - _ease_in_out(0.4), _ease_in_out(0.1) - _ease_in_out(0.0))


class TestResolveMotionProfile(unittest.TestCase):
    def setUp(self) -> None:
        # Never let a stray env var from the test runner's shell leak into these cases.
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("OBSYC_HUMANIZE_MOUSE", None)
        self.addCleanup(self._env_patch.stop)

    def test_explicit_bool_overrides_session(self) -> None:
        session = _FakeSession(speed="relaxed")
        self.assertIsNone(_resolve_motion_profile(False, session))
        self.assertEqual(_resolve_motion_profile(True, session), _MOUSE_MOTION_PRESETS["natural"])

    def test_explicit_string_overrides_session(self) -> None:
        session = _FakeSession(speed="relaxed")
        self.assertEqual(_resolve_motion_profile("brisk", session), _MOUSE_MOTION_PRESETS["brisk"])

    def test_unknown_explicit_string_falls_back_to_default_off(self) -> None:
        session = _FakeSession(speed="natural")
        self.assertEqual(
            _resolve_motion_profile("not-a-real-speed", session),
            _MOUSE_MOTION_PRESETS[_DEFAULT_MOUSE_MOTION_SPEED],
        )

    def test_session_speed_used_when_no_override_or_env(self) -> None:
        session = _FakeSession(speed="relaxed")
        self.assertEqual(_resolve_motion_profile(None, session), _MOUSE_MOTION_PRESETS["relaxed"])

    def test_env_var_overrides_session(self) -> None:
        session = _FakeSession(speed="relaxed")
        with mock.patch.dict(os.environ, {"OBSYC_HUMANIZE_MOUSE": "brisk"}):
            self.assertEqual(_resolve_motion_profile(None, session), _MOUSE_MOTION_PRESETS["brisk"])

    def test_env_var_legacy_0_1_aliases(self) -> None:
        session = _FakeSession(speed="relaxed")
        with mock.patch.dict(os.environ, {"OBSYC_HUMANIZE_MOUSE": "0"}):
            self.assertIsNone(_resolve_motion_profile(None, session))
        with mock.patch.dict(os.environ, {"OBSYC_HUMANIZE_MOUSE": "1"}):
            self.assertEqual(_resolve_motion_profile(None, session), _MOUSE_MOTION_PRESETS["natural"])

    def test_no_session_and_no_env_defaults_to_instant_off(self) -> None:
        self.assertIsNone(_resolve_motion_profile(None, None))
        self.assertEqual(_DEFAULT_MOUSE_MOTION_SPEED, "instant")


class TestHumanizedMotionSteps(unittest.TestCase):
    def test_short_move_below_min_dist_is_a_single_unsplit_step(self) -> None:
        profile = _MOUSE_MOTION_PRESETS["natural"]
        steps = list(_humanized_motion_steps(3, 2, profile))
        self.assertEqual(steps, [(3, 2, 0.0)])

    def test_steps_sum_exactly_to_the_requested_delta(self) -> None:
        for speed in ("brisk", "natural", "relaxed"):
            profile = _MOUSE_MOTION_PRESETS[speed]
            for dx, dy in [(200, -60), (-350, 10), (90, 90), (-15, -400)]:
                with self.subTest(speed=speed, dx=dx, dy=dy):
                    steps = list(_humanized_motion_steps(dx, dy, profile))
                    total_dx = sum(s[0] for s in steps)
                    total_dy = sum(s[1] for s in steps)
                    self.assertEqual((total_dx, total_dy), (dx, dy))
                    self.assertGreaterEqual(len(steps), 3)
                    self.assertLessEqual(len(steps), profile["max_steps"])

    def test_last_step_has_no_trailing_delay(self) -> None:
        profile = _MOUSE_MOTION_PRESETS["relaxed"]
        steps = list(_humanized_motion_steps(500, 0, profile))
        self.assertEqual(steps[-1][2], 0.0)
        self.assertTrue(all(s[2] >= 0.0 for s in steps))


class TestRelativeCameraHumanizedIntegration(unittest.TestCase):
    def _controller_and_adapter(self):
        u32 = _FakeWin32User32(cursor=(960, 540), initial_clip=(0, 0, 1920, 1080))
        adapter = _make_win32_adapter(u32)
        sent: list[tuple[int, int]] = []

        class _Ctrl:
            def post_relative_move(self, dx: int, dy: int):
                sent.append((dx, dy))
                u32.apply_relative_motion(dx, dy)
                return _Job(True)

        return _Ctrl(), adapter, u32, sent

    def test_natural_speed_splits_into_multiple_individually_confined_steps(self) -> None:
        controller, adapter, u32, sent = self._controller_and_adapter()
        session = _FakeSession(speed="natural")

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=session),
        ):
            self.assertTrue(relative_camera(controller, 200, 0))

        self.assertGreater(len(sent), 1, "a 200px move at Natural speed should be split into multiple sub-steps")
        self.assertEqual((sum(d[0] for d in sent), sum(d[1] for d in sent)), (200, 0))
        clip_events = [e for e in u32.events if e[0] == "ClipCursor"]
        # Each sub-step must engage+release ClipCursor on its own -- never held across the whole
        # gesture, which would trap the OS cursor through any `check()`/sleep between steps.
        self.assertEqual(len(clip_events), 2 * len(sent))

    def test_instant_default_sends_a_single_unsplit_step_without_a_session(self) -> None:
        controller, adapter, u32, sent = self._controller_and_adapter()

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
        ):
            self.assertTrue(relative_camera(controller, 200, 0))

        self.assertEqual(sent, [(200, 0)])

    def test_explicit_humanize_false_bypasses_session_speed(self) -> None:
        controller, adapter, u32, sent = self._controller_and_adapter()
        session = _FakeSession(speed="relaxed")

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=session),
        ):
            self.assertTrue(relative_camera(controller, 200, 0, humanize=False))

        self.assertEqual(sent, [(200, 0)])

    def test_aborts_remaining_steps_when_generation_changes_mid_gesture(self) -> None:
        controller, adapter, u32, sent = self._controller_and_adapter()
        # Simulate a focus-lost pause/resume (or minimize/restore) cycle landing after the
        # gesture's 2nd sub-step has already gone out.
        session = _FakeSession(speed="relaxed", bump_generation_after=3)

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=session),
        ):
            result = relative_camera(controller, 500, 0)

        self.assertFalse(result, "a stale gesture after a pause/resume cycle must abort, not keep sending")
        self.assertEqual(len(sent), 2, "only the sub-steps sent before the generation bump should go out")


if __name__ == "__main__":
    unittest.main()
