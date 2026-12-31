from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace
import json
import time
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent import fishing_audio as fa
from obsyc.agent import fishing_shared as fs
from obsyc.agent import fishing_vision as fv
from obsyc.agent.fishing_shared import CastMiss
from tests._fishing_fakes import FakeFishingVision, FakeRuntime


def _band_noise(sample_rate: int, seconds: float, *, low: float, high: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = int(round(sample_rate * seconds))
    noise = rng.standard_normal(count)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(count, 1.0 / sample_rate)
    spectrum[(freqs < low) | (freqs > high)] = 0.0
    filtered = np.fft.irfft(spectrum, count)
    peak = float(np.max(np.abs(filtered))) or 1.0
    return (filtered / peak).astype(np.float32)


def _knock_signal(sample_rate: int, *, amplitude: float = 0.5) -> np.ndarray:
    body = _band_noise(sample_rate, 0.06, low=2500.0, high=6000.0, seed=7)
    t = np.arange(body.size, dtype=np.float32) / sample_rate
    envelope = np.exp(-t / 0.012) + 0.6 * np.where(t >= 0.018, np.exp(-(t - 0.018) / 0.012), 0.0)
    return (body * envelope * amplitude).astype(np.float32)


def _feed_all(detector: fa.KnockDetector, samples: np.ndarray, *, chunk_s: float = 0.05) -> list[float]:
    step = max(1, int(round(detector.sample_rate * chunk_s)))
    events: list[int] = []
    for start in range(0, samples.size, step):
        events.extend(detector.feed(samples[start : start + step]))
    return [index / detector.sample_rate for index in events]


class KnockDetectorTests(unittest.TestCase):
    def test_detects_double_bounce_knock_in_band(self) -> None:
        sample_rate = 48000
        samples = np.zeros(sample_rate * 3, dtype=np.float32)
        samples += (np.random.default_rng(1).standard_normal(samples.size) * 0.001).astype(np.float32)
        knock = _knock_signal(sample_rate)
        start = sample_rate  # 1.0 s
        samples[start : start + knock.size] += knock
        events = _feed_all(fa.KnockDetector(sample_rate), samples)
        self.assertTrue(events, "synthetic double-bounce knock was not detected")
        self.assertLess(abs(events[0] - 1.0), 0.05)

    def test_detects_same_knock_for_any_feed_chunk_size(self) -> None:
        sample_rate = 48000
        samples = np.zeros(sample_rate * 3, dtype=np.float32)
        samples += (np.random.default_rng(5).standard_normal(samples.size) * 0.001).astype(np.float32)
        knock = _knock_signal(sample_rate)
        start = sample_rate
        samples[start : start + knock.size] += knock
        baseline: list[float] | None = None
        for chunk_s in (0.01, 0.02, 0.05, 0.2, 0.5, 1.0):
            with self.subTest(chunk_s=chunk_s):
                detector = fa.KnockDetector(sample_rate)
                step = max(1, int(round(sample_rate * chunk_s)))
                events: list[int] = []
                for index in range(0, samples.size, step):
                    events.extend(detector.feed(samples[index : index + step]))
                self.assertTrue(events, f"knock lost with {chunk_s}s feed chunks")
                self.assertLess(abs(events[0] / sample_rate - 1.0), 0.05)
                # Frame-level judging must not depend on how the stream is chunked.
                if baseline is None:
                    baseline = [round(e / sample_rate, 3) for e in events]
                self.assertEqual([round(e / sample_rate, 3) for e in events], baseline)

    def test_lookahead_holds_back_tail_frames_in_streaming_mode(self) -> None:
        sample_rate = 48000
        detector = fa.KnockDetector(sample_rate)
        # 0.5 s of silence: the last 80 ms still lack their future audio, so
        # they must not be judged yet (frames are held for the lookahead).
        block = np.zeros(int(sample_rate * 0.02), dtype=np.float32)
        for _ in range(25):
            detector.feed(block)
        processed_before = detector._pending_start
        # Everything up to the last lookahead span is still pending: the most
        # recent frames are not judged until their future audio arrives.
        pending = detector._total - detector._pending_start
        self.assertGreaterEqual(pending, detector._win)
        self.assertLessEqual(pending, detector._win + detector._lookahead)
        for _ in range(10):
            detector.feed(block)
        self.assertGreater(detector._pending_start, processed_before)
        pending = detector._total - detector._pending_start
        self.assertGreaterEqual(pending, detector._win)
        self.assertLessEqual(pending, detector._win + detector._lookahead)

    def test_ignores_low_frequency_burst(self) -> None:
        sample_rate = 48000
        samples = np.zeros(sample_rate * 2, dtype=np.float32)
        burst = _band_noise(sample_rate, 0.05, low=100.0, high=800.0, seed=3) * 0.8
        start = sample_rate // 2
        samples[start : start + burst.size] += burst
        events = _feed_all(fa.KnockDetector(sample_rate), samples)
        self.assertEqual(events, [])

    def test_ignores_quiet_noise_and_single_click(self) -> None:
        sample_rate = 48000
        rng = np.random.default_rng(2)
        samples = (rng.standard_normal(sample_rate * 2) * 0.002).astype(np.float32)
        click = _band_noise(sample_rate, 0.004, low=2500.0, high=6000.0, seed=4) * 0.5
        start = sample_rate // 2
        samples[start : start + click.size] += click
        events = _feed_all(fa.KnockDetector(sample_rate), samples)
        self.assertEqual(events, [])

    def test_rejects_non_positive_sample_rate(self) -> None:
        with self.assertRaises(ValueError):
            fa.KnockDetector(0)


class _FakeMonitor:
    def __init__(self, *, running: bool = True, signal_age: float | None = 0.1) -> None:
        self.running = running
        self._signal_age = signal_age
        self._events: list[float] = []

    def signal_age(self) -> float | None:
        return self._signal_age

    def events(self) -> list[float]:
        return list(self._events)

    def add(self, when: float) -> None:
        self._events.append(when)


class _Clock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def perf_counter(self) -> float:
        return self.now


class KnockGateTests(unittest.TestCase):
    def _gate(self, monitor: _FakeMonitor, clock: _Clock, **kwargs) -> fa.KnockGate:
        gate = fa.KnockGate(monitor, **kwargs)
        patch.object(fa.time, "perf_counter", side_effect=clock.perf_counter).start()
        self.addCleanup(patch.stopall)
        gate.arm(100.0)
        return gate

    def test_silence_starts_after_landing_delay(self) -> None:
        monitor = _FakeMonitor()
        clock = _Clock(100.0)
        gate = self._gate(monitor, clock, silence_seconds=6.0)
        self.assertTrue(gate.available)
        clock.now = 106.8
        self.assertLess(gate.silent_seconds(), 6.0)
        clock.now = 106.95
        self.assertGreaterEqual(gate.silent_seconds(), 6.0)

    def test_knock_before_landing_is_ignored(self) -> None:
        monitor = _FakeMonitor()
        clock = _Clock(100.0)
        gate = self._gate(monitor, clock)
        monitor.add(100.4)  # splash/cast sound right after release
        clock.now = 104.95
        self.assertEqual(gate.knocks(), 0)

    def test_knock_after_landing_resets_silence_and_protects(self) -> None:
        monitor = _FakeMonitor()
        clock = _Clock(100.0)
        gate = self._gate(monitor, clock, silence_seconds=6.0)
        monitor.add(101.2)
        clock.now = 102.0
        self.assertEqual(gate.knocks(), 1)
        self.assertEqual(gate.last_knock_at(), 101.2)
        self.assertAlmostEqual(gate.silent_seconds(), 0.8)
        # Keep polling like the bite loop does so this is not treated as a pause.
        for now in (102.9, 103.8, 104.7, 105.6, 106.5, 107.3):
            clock.now = now
            gate.silent_seconds()
        self.assertGreaterEqual(gate.silent_seconds(), 6.0)

    def test_gate_unavailable_when_capture_not_running(self) -> None:
        clock = _Clock(100.0)
        gate = self._gate(_FakeMonitor(running=False), clock)
        self.assertFalse(gate.available)

    def test_gate_unavailable_when_audio_silent_too_long(self) -> None:
        clock = _Clock(100.0)
        monitor = _FakeMonitor(signal_age=30.0)
        gate = self._gate(monitor, clock, silence_seconds=20.0)
        self.assertFalse(gate.available)

    def test_signal_hold_covers_longest_configured_window(self) -> None:
        # BGM off, only sound effects: audio can be quiet for the whole
        # 0.9 s + 20 s window; the gate must stay available.
        clock = _Clock(100.0)
        monitor = _FakeMonitor(signal_age=20.5)
        gate = self._gate(monitor, clock, silence_seconds=20.0)
        self.assertTrue(gate.available)
        monitor._signal_age = 25.0
        self.assertFalse(gate.available)

    def test_arm_starts_from_release_timestamp(self) -> None:
        monitor = _FakeMonitor()
        clock = _Clock(200.0)
        gate = fa.KnockGate(monitor)
        with patch.object(fa.time, "perf_counter", side_effect=clock.perf_counter):
            gate.arm(190.0)
            monitor.add(194.5)  # 4.5 s after release, after landing
            clock.now = 194.6
            self.assertEqual(gate.knocks(), 1)

    def test_long_gap_restarts_silence_but_keeps_landing_floor(self) -> None:
        monitor = _FakeMonitor()
        clock = _Clock(100.0)
        gate = self._gate(monitor, clock, silence_seconds=6.0)
        clock.now = 110.0  # loop paused (focus lost) for 10 s
        self.assertLess(gate.silent_seconds(), 6.0)
        # The landing floor is still 100.9 s, so a knock right after the pause is
        # accepted instead of restarting a second 0.9 s landing window.
        monitor.add(110.2)
        clock.now = 110.5
        self.assertEqual(gate.knocks(), 1)
        self.assertAlmostEqual(gate.silent_seconds(), 0.3)


class _FakeReader:
    def __init__(self, capture: "_FakeCapture") -> None:
        self._capture = capture

    def read(self, timeout: float = 0.05) -> list[object]:
        del timeout
        if self._capture.fail_after_reads:
            self._capture.fail_after_reads -= 1
            if self._capture.fail_after_reads == 0:
                self._capture.running = False
                self._capture.error = "device removed"
                return []
        if not self._capture.blocks:
            self._capture.running = False
            return []
        return [self._capture.blocks.popleft()]

    def close(self) -> None:
        self._capture.closed = True


class _FakeCapture:
    """Minimal stand-in for `GameAudioCapture` fed from a list of blocks."""

    last: "_FakeCapture | None" = None

    def __init__(self, blocks: list[object], *, start_ok: bool = True, error: str | None = None,
                 source: str = "process") -> None:
        self.blocks = deque(blocks)
        self.start_ok = start_ok
        self.error = error
        self.source_value = source
        self.source: str | None = None
        self.running = False
        self.closed = False
        self.fail_after_reads = 0
        self.start_order: list[str] = []
        _FakeCapture.last = self

    def start(self, timeout: float = 4.0, *, stopped=lambda: False) -> bool:
        del timeout, stopped
        self.start_order.append("start")
        if self.start_ok:
            self.running = True
            self.source = self.source_value
        return self.start_ok

    def reader(self, since: float | None = None):
        del since
        self.start_order.append("reader")
        return _FakeReader(self)

    def stop(self) -> None:
        self.start_order.append("stop")
        self.running = False


def _blocks_from(samples: np.ndarray, *, start_t: float = 500.0) -> list[object]:
    block = fa.SAMPLE_RATE * 20 // 1000
    blocks = []
    for index in range(0, samples.size - block + 1, block):
        blocks.append(SimpleNamespace(samples=samples[index : index + block], t=start_t + index / fa.SAMPLE_RATE))
    return blocks


class KnockMonitorTests(unittest.TestCase):
    def _wait_until(self, predicate, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("condition not reached")

    def test_reads_capture_blocks_and_maps_knock_to_block_time(self) -> None:
        sample_rate = fa.SAMPLE_RATE
        samples = np.zeros(sample_rate * 3, dtype=np.float32)
        samples += (np.random.default_rng(9).standard_normal(samples.size) * 0.001).astype(np.float32)
        knock = _knock_signal(sample_rate)
        start = sample_rate
        samples[start : start + knock.size] += knock
        capture = _FakeCapture(_blocks_from(samples))
        with patch.object(fa, "GameAudioCapture", return_value=capture):
            monitor = fa.KnockMonitor(31415)
            monitor.start()
            self._wait_until(lambda: monitor.events() and not monitor.running)
        self.assertIs(capture, _FakeCapture.last)
        self.assertEqual(monitor.source, "process")
        self.assertIsNone(monitor.failure_reason)
        self.assertTrue(monitor.events(), "knock not reported by monitor")
        self.assertLess(abs(monitor.events()[0] - 501.0), 0.08)
        monitor.stop()
        self.assertEqual(capture.start_order[-1], "stop")

    def test_start_failure_is_reported_not_raised(self) -> None:
        capture = _FakeCapture([], start_ok=False, error="no output device")
        with patch.object(fa, "GameAudioCapture", return_value=capture):
            monitor = fa.KnockMonitor()
            monitor.start()
        self.assertFalse(monitor.running)
        self.assertEqual(monitor.failure_reason, "no output device")
        self.assertEqual(monitor.events(), [])

    def test_mid_run_capture_error_is_reported(self) -> None:
        sample_rate = fa.SAMPLE_RATE
        samples = np.zeros(sample_rate, dtype=np.float32)
        capture = _FakeCapture(_blocks_from(samples, start_t=10.0))
        capture.fail_after_reads = 1
        with patch.object(fa, "GameAudioCapture", return_value=capture):
            monitor = fa.KnockMonitor()
            monitor.start()
            self._wait_until(lambda: monitor.failure_reason is not None)
        self.assertFalse(monitor.running)
        self.assertIn("device removed", monitor.failure_reason or "")

    def test_process_id_is_forwarded_to_shared_capture(self) -> None:
        capture = _FakeCapture([], start_ok=False, error="process loopback unsupported")
        with patch.object(fa, "GameAudioCapture", return_value=capture) as cls:
            monitor = fa.KnockMonitor(1234)
            monitor.start()
        cls.assert_called_once_with(1234)
        self.assertEqual(monitor.process_id, 1234)
        self.assertEqual(monitor.failure_reason, "process loopback unsupported")

    def test_system_fallback_source_is_exposed_for_the_callers_log(self) -> None:
        capture = _FakeCapture([], start_ok=True, source="system")
        with patch.object(fa, "GameAudioCapture", return_value=capture):
            monitor = fa.KnockMonitor(1234)
            monitor.start()
            self.assertEqual(monitor.source, "system")
            monitor.stop()


class _BiteGate:
    def __init__(self, *, available: bool, silent: float, knock_count: int = 0) -> None:
        self.available = available
        self._silent = silent
        self._knocks = knock_count
        self.silence_seconds = 6.0

    def knocks(self) -> int:
        return self._knocks

    def silent_seconds(self) -> float:
        return self._silent


class _SharedClock:
    def __init__(self, step: float = 0.25) -> None:
        self.t = 0.0
        self.step = step

    def monotonic(self) -> float:
        cur = self.t
        self.t += self.step
        return cur


class WaitForBiteKnockGateTests(unittest.TestCase):
    def _run_with_runtime(self, gate, *, timeout: float = 10.0, check_escape=None, detect_bite=None):
        vision = SimpleNamespace(
            tool_tab_ready=False,
            rod_action_ready=False,
            is_tool_visible=lambda _frame: False,
            detect_bite=detect_bite or (lambda _frame: None),
        )
        runtime = FakeRuntime(frames=[np.zeros((4, 4, 3), dtype=np.uint8)])
        with (
            patch.object(fs.task_time, "monotonic", side_effect=_SharedClock(0.3).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", return_value=False),
        ):
            result = fs.wait_for_bite(
                runtime,
                SimpleNamespace(),
                vision,
                SimpleNamespace(detect=lambda _frame: None),
                SimpleNamespace(ready=False),
                initial_frame=None,
                bite_timeout=timeout,
                check_escape=check_escape,
                knock_gate=gate,
            )
        return result, runtime

    def _run(self, gate, *, timeout: float = 10.0):
        return self._run_with_runtime(gate, timeout=timeout)[0]

    def test_no_knock_returns_bite_no_knock(self) -> None:
        res = self._run(_BiteGate(available=True, silent=6.2))
        self.assertIsInstance(res, fs.BiteNoKnock)
        assert isinstance(res, fs.BiteNoKnock)
        self.assertAlmostEqual(res.silent_seconds, 6.2)
        self.assertIsNotNone(res.frame)

    def test_unavailable_gate_keeps_vision_only_wait(self) -> None:
        res = self._run(_BiteGate(available=False, silent=9.0), timeout=3.0)
        self.assertIsInstance(res, fs.BiteTimeout)

    def test_unavailable_gate_logs_fallback_only_once_per_cast(self) -> None:
        _, runtime = self._run_with_runtime(_BiteGate(available=False, silent=9.0), timeout=3.0)
        fallback = [line for line in runtime.logs if "本竿按纯视觉流程等待" in line]
        self.assertEqual(len(fallback), 1, runtime.logs)

    def test_gate_failing_mid_cast_logs_once_and_keeps_vision_wait(self) -> None:
        class _FlakyGate:
            silence_seconds = 6.0

            def __init__(self) -> None:
                self._calls = 0

            @property
            def available(self) -> bool:
                value = self._calls < 2
                self._calls += 1
                return value

            def knocks(self) -> int:
                return 0

            def silent_seconds(self) -> float:
                return 0.2

        gate = _FlakyGate()
        res, runtime = self._run_with_runtime(gate, timeout=4.0)
        self.assertIsInstance(res, fs.BiteTimeout)
        failed = [line for line in runtime.logs if "在等待中失效" in line]
        self.assertEqual(len(failed), 1, runtime.logs)

    def test_heard_knock_vetoes_visual_escape_until_bite_or_silence(self) -> None:
        # Once a knock has been heard and the audio gate is still active, a visual
        # escape false-positive must NOT abort the cast before the fish bites.
        calls = 0

        def _bite(_frame):
            nonlocal calls
            calls += 1
            return SimpleNamespace(cx=1, cy=1, score=0.95, scale=1.0) if calls >= 3 else None

        res, runtime = self._run_with_runtime(
            _BiteGate(available=True, silent=1.2, knock_count=1),
            timeout=5.0,
            check_escape=lambda *_a: True,
            detect_bite=_bite,
        )
        self.assertIsInstance(res, fs.BiteDetected)
        self.assertTrue(any("暂停视觉鱼影游走提前收竿" in line for line in runtime.logs), runtime.logs)

        # Before any knock is heard, visual escape still retracts promptly.
        res_no_knock, _ = self._run_with_runtime(
            _BiteGate(available=True, silent=1.2, knock_count=0),
            timeout=5.0,
            check_escape=lambda *_a: True,
        )
        self.assertIsInstance(res_no_knock, fs.BiteEscaped)

        # When audio is unavailable (muted / capture down), visual escape falls back automatically.
        res_unavail, _ = self._run_with_runtime(
            _BiteGate(available=False, silent=1.2, knock_count=2),
            timeout=5.0,
            check_escape=lambda *_a: True,
        )
        self.assertIsInstance(res_unavail, fs.BiteEscaped)


class FinishCastKnockGateTests(unittest.TestCase):
    def test_no_knock_retracts_and_reports_miss_cause(self) -> None:
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        vision = FakeFishingVision(tool_tab_ready=False)
        runtime = FakeRuntime(frames=[frame])
        with (
            patch.object(fs.task_time, "monotonic", side_effect=_SharedClock(0.2).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", return_value=False),
            patch.object(fv, "retract_cast_and_wait", return_value=True),
            patch.object(fv, "is_idle_hud", return_value=True),
        ):
            res = fs.finish_cast_and_reel(
                runtime,
                SimpleNamespace(),
                vision,
                SimpleNamespace(detect=lambda _frame: None),
                SimpleNamespace(ready=False),
                policy=fs.CastReelPolicy(
                    escaped_retract_log_fmt="escaped {cast_idx}",
                    unconfirmed_cast_log_fmt="unconfirmed {cast_idx}",
                    incomplete_reel_log_fmt="incomplete {cast_idx}",
                    red_line_bounds=(0, 0, 0, 0),
                ),
                bite_timeout=20.0,
                reel_timeout=20.0,
                record_harvest=False,
                cast_idx=1,
                knock_gate=_BiteGate(available=True, silent=6.2),
            )
        self.assertIsInstance(res, CastMiss)
        assert isinstance(res, CastMiss)
        self.assertEqual(res.cause, "no_knock")
        self.assertTrue(any("未听到碰钩声" in line for line in runtime.logs))
        self.assertIs(res.frame, frame)


class KnockOptionWiringTests(unittest.TestCase):
    def test_task_switch_i18n_and_pipeline_default_are_wired(self) -> None:
        root = Path(__file__).resolve().parents[1]
        fishing_cfg = json.loads((root / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        task = next(t for t in fishing_cfg["task"] if t["name"] == "fishing_inland_lake")
        self.assertIn("InlandLakeFishing_KnockSound", task["option"])
        option = fishing_cfg["option"]["InlandLakeFishing_KnockSound"]
        self.assertEqual(option["type"], "switch")
        self.assertEqual(option["default_case"], "Yes")
        for case, expected in (("Yes", True), ("No", False)):
            case_cfg = next(c for c in option["cases"] if c["name"] == case)
            override = case_cfg["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]
            self.assertIs(override["knock_sound_gate"], expected)
        yes_cfg = next(c for c in option["cases"] if c["name"] == "Yes")
        self.assertIn("InlandLakeFishing_KnockSoundWait", yes_cfg["option"])

        wait_opt = fishing_cfg["option"]["InlandLakeFishing_KnockSoundWait"]
        self.assertEqual(wait_opt["type"], "input")
        self.assertNotIn("advanced", wait_opt)  # follows other sub-option inputs
        second = wait_opt["inputs"][0]
        self.assertEqual(second["name"], "seconds")
        self.assertEqual(second["default"], "8")
        self.assertEqual(second["pipeline_type"], "int")
        import re as _re
        pattern = _re.compile(second["verify"])
        for value in ("4", "6", "8", "10", "20"):
            self.assertIsNotNone(pattern.fullmatch(value), value)
        for value in ("0", "3", "21", "99", "abc", "6.5"):
            self.assertIsNone(pattern.fullmatch(value), value)
        override = wait_opt["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]
        self.assertEqual(override["knock_silence_seconds"], "{seconds}")

        for locale in ("zh_cn", "en_us"):
            strings = json.loads((root / "resource" / "i18n" / f"{locale}.json").read_text(encoding="utf-8"))
            for key in ("label", "description"):
                self.assertIn(f"option.InlandLakeFishing_KnockSound.{key}", strings)
                self.assertIn(f"option.InlandLakeFishing_KnockSoundWait.{key}", strings)
            self.assertIn(
                "option.InlandLakeFishing_KnockSoundWait.input.seconds.label", strings
            )
            self.assertIn(
                "option.InlandLakeFishing_KnockSoundWait.input.seconds.pattern_msg", strings
            )

        pipeline = json.loads(
            (root / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8")
        )
        default = pipeline["Obsyc_InlandLakeFishing"]["custom_action_param"]
        self.assertIs(default["knock_sound_gate"], True)
        self.assertEqual(default["knock_silence_seconds"], 8.0)
        # The runtime fallback constant must match the UI/pipeline default.
        self.assertEqual(fa.KNOCK_SILENCE_SECONDS, 8.0)

    def test_aim_result_has_default_release_timestamp(self) -> None:
        from obsyc.agent.coastal_vision import AimResult

        self.assertIsNone(AimResult("cancelled", None).released_at)
        self.assertEqual(AimResult("hit_cast", None, released_at=12.5).released_at, 12.5)


if __name__ == "__main__":
    unittest.main()
