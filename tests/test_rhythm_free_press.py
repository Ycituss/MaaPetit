"""Offline tests for the rhythm free-press hint detection and heartbeat state machine."""
from __future__ import annotations

import random
import unittest

import cv2
import numpy as np

from types import SimpleNamespace
from unittest import mock

from obsyc.agent import rhythm_charts, rhythm_vision as rv
from obsyc.agent.action.assist import hands as hands_mod
from obsyc.agent.action.assist.help import Look
from obsyc.agent.action.assist.kinds.rhythm import Rhythm
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.rhythm_free_press import RhythmFreePress

TEMPLATE = RESOURCE / "image" / "rhythm" / "free_press_w.png"


def _frame_with_w_hint(vertical_scale: float = 1.0, horizontal_scale: float = 1.0) -> np.ndarray:
    """A 1280x720 normalized frame with the W hint pill pasted at its reference spot."""
    pair = rv._load_rgba_template(TEMPLATE)
    if pair is None:
        raise AssertionError(f"{TEMPLATE} is missing")
    bgr, mask3 = pair
    width = max(1, round(bgr.shape[1] * horizontal_scale))
    height = max(1, round(bgr.shape[0] * vertical_scale))
    tpl = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask3[:, :, 0], (width, height), interpolation=cv2.INTER_NEAREST)
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    x = round(640 + (548 - 640) * horizontal_scale)
    y = round(720 + (508 - 720) * vertical_scale)
    region = frame[y:y + height, x:x + width]
    region[mask > 0] = tpl[mask > 0]
    return frame


class TestFreePressVision(unittest.TestCase):
    def test_matches_w_hint_across_display_profiles(self) -> None:
        for vertical_scale, horizontal_scale in ((1.0, 1.0), (1.0, 0.75), (0.9, 1.0)):
            with self.subTest(vertical=vertical_scale, horizontal=horizontal_scale):
                vision = rv.RhythmVision(
                    vertical_scale_fn=lambda v=vertical_scale: v,
                    horizontal_scale_fn=lambda h=horizontal_scale: h,
                )
                frame = _frame_with_w_hint(vertical_scale, horizontal_scale)
                score = vision.free_press_score(frame)
                self.assertGreaterEqual(score, rv.FREE_PRESS_MATCH_THRESHOLD)
                self.assertTrue(vision.detect_free_press(frame))

    def test_blank_frame_and_banner_are_negative(self) -> None:
        vision = rv.RhythmVision()
        blank = np.full((720, 1280, 3), 40, dtype=np.uint8)
        self.assertFalse(vision.detect_free_press(blank))
        frame = _frame_with_w_hint()
        # A yellow PLAY banner in the color ROI takes precedence over the hint pill.
        frame[180:236, 500:780] = (0, 200, 250)
        self.assertEqual(vision.free_press_score(frame), 0.0)
        self.assertFalse(vision.detect_free_press(frame))

    def test_missing_template_disables_detection(self) -> None:
        vision = rv.RhythmVision(image_root=RESOURCE / "image" / "rhythm" / "missing")
        self.assertFalse(vision.free_press_ready)
        self.assertEqual(vision.free_press_score(_frame_with_w_hint()), 0.0)


class TestRhythmFreePress(unittest.TestCase):
    def test_confirm_then_first_delay(self) -> None:
        fp = RhythmFreePress(
            random.Random(7),
            interval=(1.0, 1.0),
            first_delay=(0.3, 0.3),
            combo_gap=(0.1, 0.1),
            confirm_polls=2,
            exit_sec=1.5,
        )
        self.assertFalse(fp.observe(True, 0.0))
        self.assertTrue(fp.observe(True, 0.1))
        self.assertTrue(fp.active)
        self.assertFalse(fp.due(0.35))
        self.assertTrue(fp.due(0.4))

    def test_gestures_cover_all_keys_including_w_and_combos(self) -> None:
        fp = RhythmFreePress(
            random.Random(11),
            interval=(1.0, 1.0),
            first_delay=(0.1, 0.1),
            combo_gap=(0.1, 0.1),
            confirm_polls=1,
        )
        fp.observe(True, 0.0)
        taps: list[tuple[float, str]] = []
        now = 0.0
        while now <= 120.0:
            if fp.due(now):
                key = fp.pick_key()
                taps.append((round(now, 2), key))
                fp.mark_tapped(now, key)
            now += 0.05
        keys = [key for _, key in taps]
        self.assertEqual(set(keys), {"A", "W", "D"})
        self.assertGreaterEqual(keys.count("W"), 10)
        gaps = [round(b[0] - a[0], 2) for a, b in zip(taps, taps[1:])]
        # Consecutive-key gestures: 0.1 s gaps, including same-key repeats (A-A, W-W, D-D).
        self.assertIn(0.1, gaps)
        self.assertTrue(any(
            a[1] == b[1] and round(b[0] - a[0], 2) == 0.1
            for a, b in zip(taps, taps[1:])
        ))
        self.assertTrue(any(gap >= 0.95 for gap in gaps))
        # The shuffled bag draws each of A/W/D once per three gestures: between two W
        # gestures there are at most four non-W gestures (two 3-key gestures before W
        # and two after it), so W can never be absent for long.
        longest_without_w = 0
        run = 0
        for key in keys:
            run = 0 if key == "W" else run + 1
            longest_without_w = max(longest_without_w, run)
        self.assertLessEqual(longest_without_w, 12)

    def test_short_miss_keeps_phase_and_long_miss_exits(self) -> None:
        fp = RhythmFreePress(random.Random(1), interval=(1.0, 1.0))
        fp.observe(True, 0.0)
        fp.observe(True, 0.1)
        self.assertTrue(fp.active)
        self.assertTrue(fp.observe(False, 0.5))
        self.assertTrue(fp.observe(True, 0.6))
        self.assertTrue(fp.observe(False, 1.0))
        self.assertFalse(fp.observe(False, 2.1))
        self.assertFalse(fp.active)
        self.assertFalse(fp.due(10.0))

    def test_reset_clears_state(self) -> None:
        fp = RhythmFreePress(random.Random(2), interval=(1.0, 1.0))
        fp.observe(True, 0.0)
        fp.observe(True, 0.1)
        fp.mark_tapped(1.1, "A")
        fp.reset()
        self.assertFalse(fp.active)
        self.assertFalse(fp.due(10.0))
        self.assertFalse(fp.observe(True, 20.0))
        self.assertTrue(fp.observe(True, 20.1))


class _Job:
    succeeded = True


class _Handle:
    def __init__(self, controller: "_Controller", kind: str, vk: int) -> None:
        self._controller = controller
        self._kind = kind
        self._vk = vk

    def wait(self) -> _Job:
        self._controller.events.append((self._kind, self._vk))
        return _Job()


class _Controller:
    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def post_key_down(self, vk: int) -> _Handle:
        return _Handle(self, "down", vk)

    def post_key_up(self, vk: int) -> _Handle:
        return _Handle(self, "up", vk)


class _Adapter:
    capture_requires_foreground = True

    def __init__(self, foreground: bool = True) -> None:
        self._foreground = foreground

    def foreground(self) -> bool:
        return self._foreground

    def capturable(self) -> bool:
        return False

    def click_window_key(self, *args: object, **kwargs: object) -> bool:
        return False


class TestTapRhythmKey(unittest.TestCase):
    def test_taps_with_short_hold_and_reports_down(self) -> None:
        clock = [0.0]

        def sleep(seconds: float) -> bool:
            clock[0] += max(0.0, seconds)
            return True

        controller = _Controller()
        downs: list[tuple[float, float]] = []
        ok = rv.tap_rhythm_key(
            "W",
            controller=controller,
            adapter=_Adapter(True),
            now_fn=lambda: clock[0],
            sleep_fn=sleep,
            is_stopped=lambda: False,
            on_down=lambda down_at, posted_at: downs.append((down_at, posted_at)),
        )
        self.assertTrue(ok)
        self.assertEqual([kind for kind, _ in controller.events], ["down", "up"])
        self.assertEqual(controller.events[0][1], ord("W"))
        self.assertEqual(len(downs), 1)
        self.assertGreaterEqual(clock[0], rv.RHYTHM_KEY_HOLD_SEC)

    def test_stopped_or_background_does_not_tap(self) -> None:
        controller = _Controller()
        self.assertFalse(rv.tap_rhythm_key(
            "A",
            controller=controller,
            adapter=_Adapter(True),
            now_fn=lambda: 0.0,
            sleep_fn=lambda seconds: True,
            is_stopped=lambda: True,
        ))
        self.assertFalse(rv.tap_rhythm_key(
            "A",
            controller=controller,
            adapter=_Adapter(False),
            now_fn=lambda: 0.0,
            sleep_fn=lambda seconds: True,
            is_stopped=lambda: False,
        ))
        self.assertFalse(rv.tap_rhythm_key(
            "X",
            controller=controller,
            adapter=_Adapter(True),
            now_fn=lambda: 0.0,
            sleep_fn=lambda seconds: True,
            is_stopped=lambda: False,
        ))
        self.assertEqual(controller.events, [])

    def test_background_fallback_stays_available_by_default(self) -> None:
        controller = _Controller()
        clicks: list[int] = []

        class _BackgroundAdapter:
            capture_requires_foreground = False

            def foreground(self) -> bool:
                return False

            def capturable(self) -> bool:
                return True

            def click_window_key(self, vk: int, sleep_fn: object, seconds: float = 0.0) -> bool:
                clicks.append(vk)
                return True

        self.assertTrue(rv.tap_rhythm_key(
            "A",
            controller=controller,
            adapter=_BackgroundAdapter(),
            now_fn=lambda: 0.0,
            sleep_fn=lambda seconds: True,
            is_stopped=lambda: False,
        ))
        self.assertEqual(clicks, [ord("A")])


class _Vision:
    """What the stage shows, picture by picture."""

    ready = free_press_ready = True

    def __init__(self, hit: bool = True) -> None:
        self.hit = hit
        self.asked = 0
        self.banner: SimpleNamespace | None = None

    def detect_free_press(self, frame: object) -> bool:
        self.asked += 1
        return self.hit

    def detect_banner(self, frame: object) -> SimpleNamespace | None:
        return self.banner


class TestTryingKeysBeforeASong(unittest.TestCase):
    """The kind of help itself, with the player's window and the stage stood in for."""

    def rhythm(self, vision: _Vision, seed: int = 3, *, wanted: bool = True, **stand_ins: object) -> Rhythm:
        self.logs: list[str] = []
        self.hands = SimpleNamespace(**{
            "switched_on": lambda node, default=True: wanted if node == "Obsyc_Assist_Rhythm_FreePress" else default,
            "log": lambda message, detail=False: self.logs.append(message),
            "controller": object(), "window": SimpleNamespace(foreground=lambda: True), "pause": lambda seconds: True,
            "stopped": False, "stopped_by_now": False, **stand_ins,
        })
        with mock.patch.object(rv, "RhythmVision", return_value=vision), mock.patch.object(rhythm_charts, "load_library", side_effect=OSError):
            rhythm = Rhythm(SimpleNamespace(hands=self.hands))
        if rhythm.free_press is not None:
            rhythm.free_press = RhythmFreePress(
                random.Random(seed), interval=(0.1, 0.1), first_delay=(0.1, 0.1), combo_gap=(0.1, 0.1), confirm_polls=1, exit_sec=1.5)
        return rhythm

    def look(self, rhythm: Rhythm, at: float) -> Look:
        return rhythm.look(Picture(self.hands, np.zeros((720, 1280, 3), dtype=np.uint8), at, at, True))

    def test_taps_a_random_key_when_due_and_goes_on_looking_for_the_song(self) -> None:
        rhythm = self.rhythm(_Vision())
        with mock.patch.object(rv, "tap_rhythm_key", return_value=True) as tap:
            self.assertIs(self.look(rhythm, 0.0), Look.NOTHING)
            self.assertTrue(rhythm.free_press.active)
            tap.assert_not_called()
            # Not an act: that would keep it from looking for the banner until its cooldown is over.
            self.assertIs(self.look(rhythm, 0.1), Look.NOTHING)
        tap.assert_called_once()
        self.assertIn(tap.call_args.args[0], ("A", "W", "D"))
        self.assertTrue(any("自由按键阶段" in line for line in self.logs))

    def test_never_taps_on_a_picture_without_the_hints_during_the_exit_window(self) -> None:
        vision = _Vision()
        rhythm = self.rhythm(vision, 5)
        with mock.patch.object(rv, "tap_rhythm_key", return_value=True) as tap:
            self.look(rhythm, 0.0)
            vision.hit = False
            self.look(rhythm, 0.1)
            # Still inside the 1.5 s exit debounce, but a miss frame must not tap.
            self.assertTrue(rhythm.free_press.active)
            self.assertTrue(rhythm.free_press.due(0.1))
            tap.assert_not_called()
            vision.hit = True
            self.look(rhythm, 0.2)
        tap.assert_called_once()

    def test_does_not_tap_into_the_background_when_focus_is_lost_between_checks(self) -> None:
        class _FocusLosingWindow:
            capture_requires_foreground = False

            def __init__(self) -> None:
                self.foreground_calls = 0
                self.background_taps: list[int] = []

            def foreground(self) -> bool:
                self.foreground_calls += 1
                return self.foreground_calls <= 1

            def capturable(self) -> bool:
                return True

            def click_window_key(self, vk: int, *args: object, **kwargs: object) -> bool:
                self.background_taps.append(vk)
                return True

        window, controller = _FocusLosingWindow(), _Controller()
        rhythm = self.rhythm(_Vision(), 6, window=window, controller=controller)
        self.look(rhythm, 0.0)
        self.look(rhythm, 0.1)
        self.assertEqual(window.foreground_calls, 2)
        self.assertEqual(window.background_taps, [])
        self.assertEqual(controller.events, [])

    def test_asks_anew_whether_it_was_stopped_before_tapping(self) -> None:
        rhythm = self.rhythm(_Vision(), 7, stopped_by_now=True)
        with mock.patch.object(rv, "tap_rhythm_key", return_value=True) as tap:
            self.look(rhythm, 0.0)
            self.look(rhythm, 0.1)
        tap.assert_not_called()

        fresh_queries: list[bool] = []

        class _StaleStopSession:
            def stopped(self, *, fresh: bool = False) -> bool:
                fresh_queries.append(fresh)
                return fresh

        with mock.patch.object(hands_mod, "active_session", return_value=_StaleStopSession()):
            self.assertTrue(hands_mod.Hands.stopped_by_now.fget(SimpleNamespace(stopped=False)))
        self.assertEqual(fresh_queries, [True])

    def test_does_not_tap_while_the_game_is_not_in_front(self) -> None:
        rhythm = self.rhythm(_Vision(), 4, window=SimpleNamespace(foreground=lambda: False))
        with mock.patch.object(rv, "tap_rhythm_key", return_value=True) as tap:
            self.look(rhythm, 0.0)
            self.look(rhythm, 0.5)
        self.assertTrue(rhythm.free_press.active)
        tap.assert_not_called()

    def test_is_off_until_the_player_wants_it(self) -> None:
        vision = _Vision()
        rhythm = self.rhythm(vision, wanted=False)
        self.assertIsNone(rhythm.free_press)
        self.assertIs(self.look(rhythm, 0.0), Look.NOTHING)
        self.assertEqual(vision.asked, 0)

    def test_says_when_its_template_is_missing_and_plays_songs_all_the_same(self) -> None:
        vision = _Vision()
        vision.free_press_ready = False
        self.assertIsNone(self.rhythm(vision).free_press)
        self.assertTrue(any("free_press_w.png" in line for line in self.logs))

    def test_a_song_ends_the_phase_at_once(self) -> None:
        vision = _Vision()
        rhythm = self.rhythm(vision)
        self.look(rhythm, 0.0)
        self.assertTrue(rhythm.free_press.active)
        vision.banner = SimpleNamespace(phase="LISTEN")
        played = SimpleNamespace(rounds=1, notes_played=4, avg_bar_sec=2.0, outcome="completed")
        with mock.patch.object(rhythm, "_play", return_value=played), mock.patch.object(rhythm, "_report"):
            self.assertIs(self.look(rhythm, 0.1), Look.TOOK_OVER)
        self.assertFalse(rhythm.free_press.active)


if __name__ == "__main__":
    unittest.main()
