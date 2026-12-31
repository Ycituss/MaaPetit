"""Offline tests for the rhythm audio runtime on a fake game audio capture (no audio device)."""
from __future__ import annotations

from collections.abc import Callable
import dataclasses
import threading
import time
import unittest
from unittest import mock

import numpy as np

from obsyc.agent import rhythm_audio_runtime as rar
from obsyc.agent.game_audio import AudioBlock, GameAudioCapture
from obsyc.agent.rhythm_audio import HOP, HPSS_WIN, SR, WINDOW_LEN, Note
from obsyc.agent.rhythm_song_card import SONG_START_SEC, SongCard

BLOCK_SEC = HOP / SR


class _FakeReader:
    def __init__(self, capture: _FakeCapture, start: int) -> None:
        self._capture = capture
        self._next = start
        self.closed = False

    def read(self, timeout: float = 0.05) -> list[AudioBlock]:
        with self._capture.cond:
            if not self.closed and self._next >= len(self._capture.blocks):
                self._capture.cond.wait(timeout)
            if self.closed:
                return []
            blocks = self._capture.blocks[self._next:]
            self._next += len(blocks)
            return blocks

    def close(self) -> None:
        with self._capture.cond:
            self.closed = True
            self._capture.cond.notify_all()


class _FakeCapture:
    """The public surface of ``GameAudioCapture`` the runtime uses, fed by the test."""

    source = "process"

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.blocks: list[AudioBlock] = []
        self.readers: list[_FakeReader] = []
        self.running = False
        self.error: str | None = None
        self.stopped: Callable[[], bool] | None = None
        self.stops = 0

    def start(self, timeout: float = 4.0, *, stopped: Callable[[], bool] = lambda: False) -> bool:
        self.stopped = stopped
        self.running = True
        return True

    def stop(self) -> None:
        self.stops += 1
        self.running = False

    def push(self, t: float, position: int | None = None,
             samples: np.ndarray | None = None) -> AudioBlock:
        with self.cond:
            if position is None:
                position = self.blocks[-1].position + HOP if self.blocks else 0
            data = np.zeros(HOP) if samples is None else np.array(samples, dtype=np.float64)
            data.setflags(write=False)  # the real capture hands out read-only arrays
            block = AudioBlock(len(self.blocks), t, position, data, False)
            self.blocks.append(block)
            self.cond.notify_all()
            return block

    def blocks_since(self, t_min: float) -> list[AudioBlock]:
        with self.cond:
            return [block for block in self.blocks if block.t >= t_min]

    def reader(self, since: float | None = None) -> _FakeReader:
        with self.cond:
            start = len(self.blocks)
            if since is not None:
                start = next((b.index for b in self.blocks if b.t >= since), start)
            reader = _FakeReader(self, start)
            self.readers.append(reader)
            return reader


class _RecordingDetector:
    template_dir = rar.DEFAULT_TEMPLATE_DIR

    def __init__(self) -> None:
        self.fed: list[tuple[float, bool]] = []

    def feed(self, chunk: np.ndarray, t: float, *, review: bool = True) -> list[Note]:
        self.fed.append((t, not np.any(chunk)))
        return []

    def review_pending(self, now: float) -> list[tuple[float, str, float]]:
        return []

    def accept_reviewed(self, reviewed: list[tuple[float, str, float]]) -> list[Note]:
        return []

    def reset(self) -> None:
        pass


class _CountingLock:
    """A lock that counts how often it is taken."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.taken = 0

    def __enter__(self) -> _CountingLock:
        self._lock.acquire()
        self.taken += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


class _LockedReads(list):
    """A list that fails a read made while ``lock`` is free: the feed thread adds to the
    detector's notes and whooshes under it."""

    def __init__(self, items: list, lock: threading.Lock) -> None:
        super().__init__(items)
        self.lock = lock
        self.reads = 0

    def _check(self) -> None:
        if not self.lock.locked():
            raise AssertionError("read without the runtime lock")
        self.reads += 1

    def __iter__(self):
        self._check()
        return super().__iter__()

    def __getitem__(self, index):
        self._check()
        return super().__getitem__(index)

    def __len__(self) -> int:
        self._check()
        return super().__len__()


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while not condition():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.005)
    return True


def _started_runtime(**kwargs: object) -> tuple[rar.RhythmAudioRuntime, _FakeCapture]:
    capture = _FakeCapture()
    rt = rar.RhythmAudioRuntime(capture=capture, **kwargs)  # type: ignore[arg-type]
    rt.start()
    return rt, capture


def _detection_runtime(bar: float) -> rar.RhythmAudioRuntime:
    """A runtime without the chart library: sessions replay the detected notes."""
    rt = rar.RhythmAudioRuntime(bar=bar)
    rt.tracker = None
    return rt


class TestRuntimeCapture(unittest.TestCase):
    def test_creates_a_capture_for_the_game_process(self) -> None:
        rt = rar.RhythmAudioRuntime(4321)
        self.assertIsInstance(rt.capture, GameAudioCapture)
        self.assertEqual(rt.capture.process_id, 4321)
        self.assertFalse(rt.available)
        self.assertFalse(rt.begin_session(1.0))

    def test_start_and_stop_drive_the_capture(self) -> None:
        capture = _FakeCapture()
        rt = rar.RhythmAudioRuntime(capture=capture)  # type: ignore[arg-type]
        stopped = mock.Mock(return_value=False)
        self.assertTrue(rt.start(stopped))
        self.assertIs(capture.stopped, stopped)
        self.assertTrue(rt.available)
        capture.error = "device removed"
        self.assertEqual(rt.error, "device removed")
        rt.stop()
        self.assertEqual(capture.stops, 1)
        self.assertFalse(rt.available)


class TestRuntimeSession(unittest.TestCase):
    def test_session_replays_preroll_and_follows_live_blocks(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        # Captured before the session: only the last PREROLL_SEC is replayed.
        for i in range(20):
            capture.push(now - rar.PREROLL_SEC - 1.0 + i * BLOCK_SEC)
        replayed = 10
        for i in range(replayed):
            capture.push(now - 1.0 + i * BLOCK_SEC)
        try:
            self.assertTrue(rt.begin_session(5.0))
            self.assertEqual(rt.initial_ts, 5.0)
            for i in range(5):  # captured during the session
                capture.push(now + i * BLOCK_SEC)
            expected = (replayed + 5) * HOP
            self.assertTrue(_wait_for(lambda: rt.detector._signal.total >= expected))
            time.sleep(0.05)
            self.assertEqual(rt.detector._signal.total, expected)
        finally:
            rt.end_session()
        self.assertIsNone(rt._feed_thread)
        self.assertTrue(capture.readers[0].closed)

    def test_a_play_banner_reads_back_to_the_whoosh_of_its_listen_bar(self) -> None:
        # A PLAY banner's LISTEN bar began up to PLAY_WHOOSH_MAX_BAR earlier (a slow
        # song's 2.82-3.2 s): PREROLL_SEC alone would never feed its whoosh.
        rt, capture = _started_runtime()
        detector = _RecordingDetector()
        rt.detector = detector  # type: ignore[assignment]
        now = time.perf_counter()
        for i in range(300):   # the capture's 6 s of history
            capture.push(now - 6.0 + i * BLOCK_SEC, samples=np.full(HOP, 0.01))
        with mock.patch.object(rar, "beat_from_countdown", return_value=None):
            self.assertTrue(rt.begin_session(now, "PLAY"))
            last = capture.blocks[-1].t
            self.assertTrue(_wait_for(lambda: bool(detector.fed) and detector.fed[-1][0] == last))
            rt.end_session()
        since = now - rar.BANNER_LAG_SEC - rar.PLAY_WHOOSH_MAX_BAR - WINDOW_LEN / SR
        self.assertGreaterEqual(detector.fed[0][0], since)
        self.assertLess(detector.fed[0][0], since + BLOCK_SEC)
        self.assertLess(detector.fed[0][0], now - rar.PREROLL_SEC - 1.0)

    def test_end_session_wakes_a_waiting_feed_thread(self) -> None:
        rt, capture = _started_runtime()
        with mock.patch.object(rar, "_READ_TIMEOUT", 30.0):
            self.assertTrue(rt.begin_session())
            thread = rt._feed_thread
            assert thread is not None
            time.sleep(0.05)  # let it block in read()
            started = time.perf_counter()
            rt.end_session()
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertFalse(thread.is_alive())

    def test_feed_thread_ends_when_the_capture_stops(self) -> None:
        rt, capture = _started_runtime()
        self.assertTrue(rt.begin_session())
        thread = rt._feed_thread
        assert thread is not None
        capture.running = False  # the device was removed
        self.assertTrue(_wait_for(lambda: not thread.is_alive(), timeout=2.0))
        self.assertTrue(capture.readers[0].closed)
        self.assertFalse(rt.begin_session())  # the next session runs on vision
        rt.end_session()

    def test_a_new_session_does_not_revive_the_old_feed_thread(self) -> None:
        rt, capture = _started_runtime()
        self.assertTrue(rt.begin_session())
        first = rt._feed_thread
        self.assertTrue(rt.begin_session())
        assert first is not None
        self.assertFalse(first.is_alive())
        self.assertTrue(capture.readers[0].closed)
        self.assertFalse(capture.readers[1].closed)
        rt.end_session()

    def test_a_new_session_restarts_the_phase_clock(self) -> None:
        rt, _capture = _started_runtime()
        rt.initial_ts = 10.13
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertIsNotNone(rt.banner_delay)
        try:
            self.assertTrue(rt.begin_session(20.0))
            self.assertIsNone(rt.clock_offset)
            self.assertIsNone(rt.banner_delay)
            self.assertIsNone(rt.banner_phase(20.1))  # no whoosh in this session yet
        finally:
            rt.end_session()

    def test_a_silent_capture_runs_the_session_on_vision(self) -> None:
        # A muted game: the process loopback hands out exact zeros.
        rt, capture = _started_runtime()
        now = time.perf_counter()
        for i in range(150):                       # 3 s before the banner
            capture.push(now - 3.0 + i * BLOCK_SEC)
        self.assertFalse(rt.begin_session(5.0))
        self.assertIn("没有录到游戏声音", rt.error or "")
        self.assertEqual(capture.readers, [])      # no feed thread
        self.assertIsNone(rt._feed_thread)
        self.assertTrue(rt.available)
        # One block of sound is enough to try the audio.
        capture.push(now - 0.01, samples=np.full(HOP, 0.001))
        try:
            self.assertTrue(rt.begin_session(5.0))
            self.assertIsNone(rt._session_error)
        finally:
            rt.end_session()

    def test_too_little_history_is_not_called_silent(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        for i in range(round(rar.SILENT_CHECK_MIN_SEC / BLOCK_SEC) - 1):
            capture.push(now - 2.0 + i * BLOCK_SEC)
        try:
            self.assertTrue(rt.begin_session(5.0))
        finally:
            rt.end_session()

    def test_a_session_whose_capture_stops_gives_no_phase(self) -> None:
        rt, capture = _started_runtime()
        try:
            self.assertTrue(rt.begin_session(10.13))
            rt.detector.whooshes = [10.0]
            rt.detector.notes = [Note(10.5, "A", 0.9)]
            self.assertEqual(rt.banner_phase(10.6), "LISTEN")
            capture.running = False                # the device was removed mid-song
            self.assertIsNone(rt.banner_phase(10.7))
        finally:
            rt.end_session()

    def test_a_session_whose_feed_thread_died_gives_no_phase(self) -> None:
        rt, capture = _started_runtime()
        try:
            self.assertTrue(rt.begin_session(10.13))
            rt.detector.whooshes = [10.0]
            rt.detector.notes = [Note(10.5, "A", 0.9)]
            self.assertEqual(rt.banner_phase(10.6), "LISTEN")
            thread = rt._feed_thread
            assert thread is not None
            with mock.patch.object(rt.detector, "feed", side_effect=RuntimeError("bad block")), \
                    self.assertLogs(rar._LOG, "ERROR"):
                capture.push(time.perf_counter(), samples=np.ones(HOP))
                self.assertTrue(_wait_for(lambda: not thread.is_alive(), timeout=2.0))
            self.assertIsNone(rt.banner_phase(10.7))
        finally:
            rt.end_session()

    def test_countdown_is_searched_on_one_timeline(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        capture.push(now - 9.0)  # outside the countdown window
        first = capture.push(now - 2.0, position=100 * HOP, samples=np.full(HOP, 0.25))
        capture.push(now - 2.0 + BLOCK_SEC, samples=np.full(HOP, 0.5))
        # 30 ms of audio lost before the last block
        capture.push(now - 2.0 + 3 * BLOCK_SEC + 0.03, position=103 * HOP + 1440,
                     samples=np.full(HOP, 0.75))
        seen: list[np.ndarray] = []

        def fake_countdown(audio: np.ndarray, _template_dir: object) -> tuple[float, float]:
            seen.append(audio)
            return 0.5, 0.6

        with mock.patch.object(rar, "beat_from_countdown", fake_countdown):
            self.assertTrue(rt.begin_session())
        rt.end_session()
        audio = seen[0]
        self.assertEqual(len(audio), 4 * HOP + 1440)
        np.testing.assert_array_equal(audio[:HOP], 0.25)
        np.testing.assert_array_equal(audio[HOP:2 * HOP], 0.5)
        np.testing.assert_array_equal(audio[2 * HOP:3 * HOP + 1440], 0.0)
        np.testing.assert_array_equal(audio[3 * HOP + 1440:], 0.75)
        self.assertEqual(rt.beat_zero, first.t + 0.5)
        self.assertEqual(rt.beat_period, 0.6)


class TestRuntimeLostAudio(unittest.TestCase):
    def _feed(self, *blocks: tuple[float, int]) -> list[tuple[float, bool]]:
        rt = rar.RhythmAudioRuntime(capture=_FakeCapture())  # type: ignore[arg-type]
        detector = _RecordingDetector()
        rt.detector = detector  # type: ignore[assignment]
        for index, (t, position) in enumerate(blocks):
            data = np.ones(HOP)
            data.setflags(write=False)
            rt._feed(AudioBlock(index, t, position, data, index > 0))
        return detector.fed

    def test_continuous_blocks_are_fed_as_they_are(self) -> None:
        fed = self._feed((1.0, 0), (1.02, HOP), (1.04, 2 * HOP))
        self.assertEqual(fed, [(1.0, False), (1.02, False), (1.04, False)])

    def test_lost_audio_is_fed_as_silence_before_the_next_block(self) -> None:
        # 3 blocks and 300 samples lost: the silence ends where the new block starts.
        fed = self._feed((1.0, 0), (1.0 + 4 * BLOCK_SEC + 300 / SR, 4 * HOP + 300))
        t = 1.0 + 4 * BLOCK_SEC + 300 / SR
        self.assertEqual(len(fed), 5)
        self.assertEqual([silent for _, silent in fed], [False, True, True, True, False])
        for (got, _), want in zip(fed[1:], [t - 3 * BLOCK_SEC, t - 2 * BLOCK_SEC, t - BLOCK_SEC, t]):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_silence_for_long_losses_stops_at_the_detector_look_back(self) -> None:
        fed = self._feed((1.0, 0), (31.0, 30 * SR))
        silent = [t for t, quiet in fed if quiet]
        self.assertEqual(len(silent), rar._FILL_BLOCKS)
        self.assertGreaterEqual(rar._FILL_BLOCKS * HOP, WINDOW_LEN)
        self.assertGreaterEqual(rar._FILL_BLOCKS * HOP, HPSS_WIN * SR)
        self.assertLess((rar._FILL_BLOCKS - 1) * HOP, HPSS_WIN * SR)
        self.assertAlmostEqual(silent[0], 31.0 - rar._FILL_BLOCKS * BLOCK_SEC, delta=1e-9)
        self.assertEqual(fed[-1], (31.0, False))

    def test_the_hpss_review_runs_outside_the_lock(self) -> None:
        # The review takes tens of ms; the session's reads of the key scores must not wait
        # for it, nor for the whole silence fill of a gap.
        rt = rar.RhythmAudioRuntime(capture=_FakeCapture())  # type: ignore[arg-type]
        lock = _CountingLock()
        rt._lock = lock  # type: ignore[assignment]
        calls: list[tuple[str, bool]] = []
        reviews: list[bool] = []    # the review flag of each detector feed
        nows: list[float] = []
        accepted: list[list[tuple[float, str, float]]] = []

        class Detector(_RecordingDetector):
            def feed(self, chunk: np.ndarray, t: float, *, review: bool = True) -> list[Note]:
                calls.append(("feed", lock.locked()))
                reviews.append(review)
                return super().feed(chunk, t, review=review)

            def review_pending(self, now: float) -> list[tuple[float, str, float]]:
                calls.append(("review", lock.locked()))
                nows.append(now)
                return [(now - 0.4, "A", 0.9)]

            def accept_reviewed(self, reviewed: list[tuple[float, str, float]]) -> list[Note]:
                calls.append(("accept", lock.locked()))
                accepted.append(reviewed)
                return []

        rt.detector = Detector()  # type: ignore[assignment]
        data = np.ones(HOP)
        data.setflags(write=False)
        rt._feed(AudioBlock(0, 1.0, 0, data, False))
        rt._feed(AudioBlock(1, 1.0 + 3 * BLOCK_SEC, 3 * HOP, data, True))   # two blocks lost
        self.assertEqual(calls, [
            ("feed", True), ("review", False), ("accept", True),
            ("feed", True), ("feed", True), ("feed", True), ("review", False), ("accept", True),
        ])
        self.assertEqual(lock.taken, 6)    # once per detector block, once per accept
        self.assertEqual(reviews, [False] * 4)
        self.assertEqual(len(nows), 2)
        self.assertAlmostEqual(nows[0], 1.0 + BLOCK_SEC, delta=1e-12)
        self.assertAlmostEqual(nows[1], 1.0 + 4 * BLOCK_SEC, delta=1e-12)
        self.assertEqual([r[0][1] for r in accepted], ["A", "A"])

    def test_a_new_session_does_not_fill_from_the_last_one(self) -> None:
        rt, capture = _started_runtime()
        detector = _RecordingDetector()
        rt.detector = detector  # type: ignore[assignment]
        now = time.perf_counter()
        with mock.patch.object(rar, "beat_from_countdown", return_value=None):
            self.assertTrue(rt.begin_session())
            # Live in the first session, too old for the next pre-roll.
            capture.push(now - 4.0, samples=np.ones(HOP))
            self.assertTrue(_wait_for(lambda: len(detector.fed) == 1))
            rt.end_session()
            capture.push(now - 0.5, position=500 * HOP, samples=np.ones(HOP))
            self.assertTrue(rt.begin_session())
            self.assertTrue(_wait_for(lambda: len(detector.fed) >= 2))
            time.sleep(0.05)
            rt.end_session()
        self.assertEqual(detector.fed, [(now - 4.0, False), (now - 0.5, False)])


class TestRuntimeDiagnostics(unittest.TestCase):
    """The anonymous numbers of a session's failure report (``rhythm_report``)."""

    def test_they_say_why_a_session_did_not_start(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        for i in range(150):                       # a muted game: 3 s of exact zeros
            capture.push(now - 3.0 + i * BLOCK_SEC)
        self.assertFalse(rt.begin_session(5.0))
        stats = rt.diagnostics()
        self.assertEqual((stats["error"], stats["source"], stats["charts"]), ("silent", "process", True))
        capture.running = False                    # then the device is removed
        self.assertFalse(rt.begin_session(5.0))
        self.assertEqual(rt.diagnostics()["error"], "capture")

    def test_they_name_no_error_while_all_is_well(self) -> None:
        rt, _capture = _started_runtime()
        rt.tracker = None
        stats = rt.diagnostics()
        self.assertEqual(stats, {"charts": False, "source": "process", "error": None, "lost_blocks": 0})

    def test_they_time_the_feed_and_count_the_lost_blocks(self) -> None:
        rt = rar.RhythmAudioRuntime(capture=_FakeCapture())  # type: ignore[arg-type]
        rt.detector = _RecordingDetector()  # type: ignore[assignment]
        rt._fed_since = 5.0                 # the session began at 5.0: the 4.0 block is pre-roll
        # perf_counter before and after each block: fed 10, 10 and 5 ms long, the session's
        # blocks 30 and 20 ms after their audio ended.
        stamps = iter([5.49, 5.50, 5.04, 5.05, 5.055, 5.06])
        with mock.patch.object(rar.time, "perf_counter", side_effect=lambda: next(stamps)):
            for index, (t, position) in enumerate(((4.0, 0), (5.0, 50 * HOP), (5.02, 51 * HOP))):
                data = np.ones(HOP)
                data.setflags(write=False)
                rt._feed(AudioBlock(index, t, position, data, index > 0))
        stats = rt.diagnostics()
        self.assertEqual(stats["lost_blocks"], 49)
        self.assertEqual((stats["feed_ms_p50"], stats["feed_ms_p99"], stats["feed_ms_max"]), (10.0, 10.0, 10.0))
        self.assertEqual((stats["lag_ms_p99"], stats["lag_ms_max"]), (30.0, 30.0))

    def test_a_new_session_starts_them_afresh(self) -> None:
        rt, _capture = _started_runtime()
        with rt._stats_lock:
            rt._feed_ms.append(3.0)
            rt._lag_ms.append(40.0)
            rt._lost_blocks = 7
        try:
            self.assertTrue(rt.begin_session())
        finally:
            rt.end_session()
        stats = rt.diagnostics()
        self.assertEqual(stats["lost_blocks"], 0)
        self.assertNotIn("feed_ms_p50", stats)
        self.assertNotIn("lag_ms_max", stats)


class TestRuntimeRoundNotes(unittest.TestCase):
    """The phase clock and note windows on whoosh spacing alone (no chart library)."""

    def test_round_notes_uses_explicit_bar(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.detector.notes = [Note(10.0, "A", 0.9), Note(12.5, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=3.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A", "W"])

        _, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual([n.key for n in notes], ["A"])

    def test_round_notes_extrapolates_missing_whoosh(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.detector.notes = [Note(10.4, "A", 0.9), Note(18.4, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A"])

        # Round 3's whoosh was masked; extrapolate 2 rounds from the anchor.
        whoosh, notes = rt.round_notes(18.0, round_index=3, bar=2.0)
        self.assertAlmostEqual(whoosh, 18.0, delta=1e-6)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_notes_for_whoosh_snaps_and_deduplicates_by_slot(self) -> None:
        rt = _detection_runtime(bar=2.0)
        whoosh = 10.0
        downbeat = whoosh + 2.0 / 4.0
        step = 2.0 / 16.0
        rt.detector.notes = [
            Note(downbeat + 2 * step + 0.040, "W", 0.80),
            Note(downbeat + 2 * step - 0.030, "A", 0.90),
            Note(downbeat + 4 * step, "D", 0.70),
        ]

        notes = rt.notes_for_whoosh(whoosh, bar=2.0)

        self.assertEqual([n.key for n in notes], ["A", "D"])
        self.assertAlmostEqual(notes[0].t, downbeat + 2 * step, delta=1e-9)
        self.assertAlmostEqual(notes[1].t, downbeat + 4 * step, delta=1e-9)

    def test_beat_clock_reanchors_to_whoosh_spacing(self) -> None:
        rt = _detection_runtime(bar=2.8)
        rt.beat_period = 0.72  # slightly wrong count-in estimate
        rt.beat_zero = 0.0
        rt._beats_per_bar = 4
        rt.detector.whooshes = [10.0, 15.6]
        rt.detector.bar = 2.8
        rt.detector.notes = [
            Note(10.5, "D", 0.9),
            Note(15.6 + 2 * 0.7, "A", 0.9),
        ]

        notes = rt.notes_for_whoosh(15.6, bar=2.8)

        weight = rar.RhythmAudioRuntime._tempo_weight(2.0)
        expected_beat = 0.72 + weight * (0.7 - 0.72)
        self.assertAlmostEqual(rt.beat_period, expected_beat, delta=1e-9)
        self.assertEqual(rt.beat_zero, 15.6)
        self.assertEqual([n.key for n in notes], ["A"])
        step = expected_beat / 4.0
        index = round(1.4 / step)
        self.assertAlmostEqual(notes[0].t, 15.6 + index * step, delta=1e-9)

    def test_tempo_weight_curve_starts_0_3_and_falls_to_0_01(self) -> None:
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(0.0), 0.3, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(17.0), 0.26375, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(34.0), 0.01, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(100.0), 0.01, delta=1e-9)
        weights = [rar.RhythmAudioRuntime._tempo_weight(float(b)) for b in range(0, 35, 2)]
        self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])))

    def test_weighted_tempo_blends_each_new_whoosh_once(self) -> None:
        rt = _detection_runtime(bar=2.181)
        rt.beat_period = 0.72
        rt._beats_per_bar = 4

        rt._update_tempo([10.0])
        self.assertAlmostEqual(rt.beat_period, 0.72, delta=1e-9)

        rt._update_tempo([10.0, 15.6])
        weight2 = rar.RhythmAudioRuntime._tempo_weight(2.0)
        beat1 = 0.72 + weight2 * (0.7 - 0.72)
        self.assertAlmostEqual(rt.beat_period, beat1, delta=1e-9)

        # Re-processing the same whooshes must not change the tempo again.
        rt._update_tempo([10.0, 15.6])
        self.assertAlmostEqual(rt.beat_period, beat1, delta=1e-9)

        rt._update_tempo([10.0, 15.6, 21.28])
        weight4 = rar.RhythmAudioRuntime._tempo_weight(4.0)
        beat2 = beat1 + weight4 * (5.68 / 8.0 - beat1)
        self.assertAlmostEqual(rt.beat_period, beat2, delta=1e-9)

    def test_weighted_tempo_infers_missed_whoosh_intervals(self) -> None:
        rt = _detection_runtime(bar=2.181)
        rt.beat_period = 0.70
        rt._beats_per_bar = 4

        rt._update_tempo([10.0, 21.3])  # two 2-bar intervals (one cue missed)

        weight = rar.RhythmAudioRuntime._tempo_weight(4.0)
        expected = 0.70 + weight * (11.3 / (2 * 2 * 4) - 0.70)
        self.assertAlmostEqual(rt.beat_period, expected, delta=1e-9)
        self.assertEqual(rt._tempo_intervals, 2)

    def test_phase_reanchors_to_whoosh_and_corrects_tempo(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.49  # count-in bar 1.96s, slightly fast
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        rt.detector.whooshes.append(14.0)
        rt.detector.notes.append(Note(14.5, "D", 0.9))
        self.assertEqual(rt.banner_phase(14.8), "LISTEN")
        weight = rar.RhythmAudioRuntime._tempo_weight(2.0)
        self.assertAlmostEqual(rt.beat_period, 0.49 + weight * (0.5 - 0.49), delta=1e-9)
        self.assertAlmostEqual(rt._phase_origin, 14.0, delta=1e-9)
        # Without the re-anchor the old 1.96s bar would already be in PLAY here.
        self.assertEqual(rt.banner_phase(15.9), "LISTEN")
        self.assertEqual(rt.banner_phase(16.1), "PLAY")

    def test_phase_ignores_whoosh_outside_anchor_tolerance(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        rt.detector.whooshes.append(12.5)  # 1.5 s from predicted 14.0 LISTEN
        rt.detector.notes.append(Note(12.7, "D", 0.9))
        self.assertEqual(rt.banner_phase(13.0), "PLAY")
        self.assertAlmostEqual(rt._phase_origin, 10.0, delta=1e-9)

    def test_notes_for_session_uses_whoosh_bar_and_nearest_anchor(self) -> None:
        rt = _detection_runtime(bar=2.181)
        rt.beat_period = 0.704
        rt._clock_offset = 0.0
        rt.detector.whooshes = [10.0, 15.64, 21.28]
        rt.detector.notes = [
            Note(10.5, "A", 0.9),
            Note(15.7, "W", 0.9),
            Note(21.3, "D", 0.9),
        ]
        captured: dict[str, float] = {}
        original = rt.notes_for_window

        def spy(start: float, bar: float):
            captured["start"] = start
            captured["bar"] = bar
            return original(start, bar)

        rt.notes_for_window = spy  # type: ignore[method-assign]
        notes = rt.notes_for_session(15.6, 2.80)

        self.assertAlmostEqual(captured["bar"], rt.beat_period * 4.0, delta=1e-9)
        self.assertGreater(rt.beat_period, 0.704)
        self.assertLess(rt.beat_period, 0.706)
        self.assertEqual(rt.beat_zero, 15.64)
        self.assertEqual(rt._beats_per_bar, 4)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_notes_for_session_waits_for_clock_offset(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.notes_for_session(10.0, 2.0), [])

    def test_banner_phase_drives_phases_without_screen_capture(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.bar = 2.0
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        # No valid whoosh for the rest of the song, but the beat clock keeps running.
        self.assertEqual(rt.banner_phase(14.2), "LISTEN")
        self.assertIsNone(rt.banner_phase(16.7))

    def test_banner_phase_waits_for_the_first_valid_whoosh(self) -> None:
        rt = _detection_runtime(bar=2.0)
        self.assertIsNone(rt.banner_phase(10.0))
        rt.detector.whooshes = [10.0]  # no note in its LISTEN bar yet: not valid
        self.assertIsNone(rt.banner_phase(10.2))
        self.assertIsNone(rt.clock_offset)
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertEqual(rt.clock_offset, 0.0)
        self.assertEqual(rt._phase_origin, 10.0)
        self.assertIsNone(rt.banner_delay)  # no banner frame time was given

    def test_phase_starts_at_the_whoosh_not_the_banner_frame(self) -> None:
        # The resident loop saw the banner 130 ms after the whoosh. Timing the phase
        # from that frame would make every press of the session 130 ms late.
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.13
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertEqual(rt.clock_offset, 0.0)
        self.assertAlmostEqual(rt.banner_delay, 0.13, delta=1e-9)
        self.assertEqual(rt.banner_phase(11.99), "LISTEN")
        self.assertEqual(rt.banner_phase(12.01), "PLAY")

    def test_session_chart_window_starts_at_the_listen_start(self) -> None:
        # The session notices each LISTEN bar a little late (round 1 at the banner
        # frame, later rounds at a phase poll); a note on the first beat must stay in
        # the chart all the same.
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.13
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]  # the round-2 whoosh at 14.0 is missed
        rt.detector.notes = [
            Note(10.01, "W", 0.9),
            Note(11.5, "A", 0.9),
            Note(14.01, "D", 0.9),
        ]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")

        first = rt.notes_for_session(10.13, 2.0)
        self.assertEqual([n.key for n in first], ["W", "A"])
        self.assertAlmostEqual(first[0].t, 10.0, delta=1e-9)

        second = rt.notes_for_session(14.012, 2.0)
        self.assertEqual([n.key for n in second], ["D"])
        self.assertAlmostEqual(second[0].t, 14.0, delta=1e-9)

    def test_a_session_with_no_note_heard_ends_after_the_silence(self) -> None:
        # The banner started the clock, but no note of the host is ever heard (the game's
        # sound is gone): the silence runs from the phase clock's start.
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.13
        rt.beat_period = 0.5
        origin = 10.13 - rar.BANNER_LAG_SEC
        self.assertEqual(rt.banner_phase(origin + rar.BANNER_START_WAIT_SEC), "LISTEN")
        self.assertEqual(rt.phase_source, "banner")
        silence = rar.PHASE_END_SILENCE_BARS * 2.0 + 0.1
        self.assertIsNotNone(rt.banner_phase(origin + silence - 0.05))
        self.assertIsNone(rt.banner_phase(origin + silence + 0.05))

    def test_banner_phase_survives_missed_whooshes(self) -> None:
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]  # later cues are buried by the music
        rt.detector.bar = 2.0
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        rt.detector.notes.append(Note(14.6, "D", 0.9))
        self.assertEqual(rt.banner_phase(14.2), "LISTEN")
        self.assertEqual(rt.banner_phase(16.0), "PLAY")


class TestRuntimeCharts(unittest.TestCase):
    """The chart tracker's tempo and grid drive the phase clock and the session's end."""

    def _first_round(self, rt: rar.RhythmAudioRuntime) -> None:
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

    def test_a_half_beat_countdown_starts_the_phase_on_the_library_bar(self) -> None:
        # Charts 4-9 count in on half beats: 4 x 0.353 s would make a 1.41 s bar.
        rt = rar.RhythmAudioRuntime(bar=2.181)
        assert rt.tracker is not None
        rt.beat_period = 0.3529
        rt.tracker.note_countdown(0.3529)
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.80), "LISTEN")
        self.assertEqual(rt.banner_phase(12.85), "PLAY")
        self.assertAlmostEqual(rt.bar_period or 0.0, 2.8233, delta=0.001)

    def test_a_half_beat_count_in_makes_a_bar_of_eight_beeps(self) -> None:
        # The session checks its bars against ``bar_period``: it must stay the whole bar
        # when the tracker no longer gives the countdown's tempo (its charts pruned).
        for period, beats, bar in ((0.3529, 8, 2.8233), (0.7059, 4, 2.8233), (0.6, None, 2.4)):
            with self.subTest(period=period):
                rt, capture = _started_runtime()
                capture.push(time.perf_counter() - 1.0, samples=np.full(HOP, 0.1))
                with mock.patch.object(rar, "beat_from_countdown", return_value=(0.0, period)):
                    self.assertTrue(rt.begin_session())
                rt.end_session()
                self.assertEqual(rt._beats_per_bar, beats)
                assert rt.tracker is not None
                with mock.patch.object(rt.tracker, "tempo", return_value=None):
                    self.assertAlmostEqual(rt.bar_period or 0.0, bar, delta=0.002)

    def test_a_whoosh_spacing_estimate_goes_on_the_library_tempo(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.beat_period = 0.5   # 2.0 s measured; the library's nearest tempo is 2.0339 s
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.02), "LISTEN")
        self.assertEqual(rt.banner_phase(12.05), "PLAY")
        self.assertAlmostEqual(rt.bar_period or 0.0, 2.0339, delta=0.001)

    def test_a_tempo_far_from_the_library_is_kept(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.5)
        rt.beat_period = 0.625
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.49), "LISTEN")
        self.assertEqual(rt.banner_phase(12.51), "PLAY")

    def test_the_locked_grid_runs_the_phase_through_quiet_bars_to_the_end(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        assert rt.tracker is not None
        self._first_round(rt)
        anchor, bar = 10.004, 2.1818
        end = anchor + 2 * 13 * bar
        with mock.patch.object(rt.tracker, "grid", return_value=(anchor, bar)), \
                mock.patch.object(rt.tracker, "song_end", return_value=end):
            self.assertEqual(rt.banner_phase(10.1), "LISTEN")
            self.assertEqual(rt.banner_phase(anchor + bar + 0.01), "PLAY")
            # Many bars without a detected note: the locked chart keeps the clock.
            self.assertEqual(rt.banner_phase(anchor + 24 * bar + 0.05), "LISTEN")
            self.assertEqual(rt.banner_phase(end - 0.05), "PLAY")
            self.assertEqual(rt.banner_phase(end + rar.SONG_END_GRACE_SEC + 0.01), "END")
        self.assertEqual(rt._phase_origin, anchor)

    def test_locked_rounds_with_nothing_heard_end_the_session(self) -> None:
        # The player left the challenge mid-song: the locked chart must not go on pressing.
        rt = rar.RhythmAudioRuntime(bar=2.181)
        assert rt.tracker is not None
        self._first_round(rt)
        anchor, bar = 10.004, 2.1818
        end = anchor + 2 * 13 * bar
        unheard = mock.Mock(return_value=rar.LOCKED_UNHEARD_ROUNDS - 1)
        with mock.patch.object(rt.tracker, "grid", return_value=(anchor, bar)), \
                mock.patch.object(rt.tracker, "song_end", return_value=end), \
                mock.patch.object(rt.tracker, "unheard_rounds", unheard):
            self.assertEqual(rt.banner_phase(anchor + 8 * bar + 0.05), "LISTEN")
            unheard.return_value = rar.LOCKED_UNHEARD_ROUNDS
            self.assertIsNone(rt.banner_phase(anchor + 9 * bar + 0.05))

    def test_chart_round_asks_the_tracker_at_the_phase_clock_listen_start(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        tracker = mock.Mock()
        tracker.tempo.return_value = 2.0
        tracker.grid.return_value = None
        tracker.clock.return_value = None
        rt.tracker = tracker
        self.assertIsNone(rt.chart_round(10.13, 2.0))   # the phase clock is not running
        tracker.evaluate.assert_not_called()
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        tracker.begin.assert_called_once_with(10.0)
        tracker.advance.assert_called()

        plan = rt.chart_round(14.12, 2.0)   # seen 120 ms into round 2

        args = tracker.evaluate.call_args.args
        self.assertAlmostEqual(args[0], 14.0, delta=1e-9)
        self.assertIs(args[1], rt.detector.evidence)
        self.assertEqual(args[2], rt.detector.notes)
        self.assertEqual(args[3], [10.0])
        self.assertIs(plan, tracker.evaluate.return_value)
        self.assertIs(rt.chart_keys(plan), tracker.keys.return_value)

    def test_without_the_chart_library_rounds_have_no_plan(self) -> None:
        with mock.patch.object(rar, "load_library", side_effect=FileNotFoundError("charts.json")):
            with self.assertLogs(rar._LOG, "WARNING"):
                rt = rar.RhythmAudioRuntime(bar=2.0)
        self.assertIsNone(rt.tracker)
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertIsNone(rt.chart_round(10.13, 2.0))
        self.assertIsNone(rt.chart_rejection)

    def test_a_masked_first_whoosh_starts_the_phase_from_the_banner(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        assert rt.tracker is not None
        rt.initial_ts = 10.13
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertIsNone(rt.banner_phase(10.5))    # still waiting for the whoosh
        self.assertIsNone(rt.phase_source)
        self.assertEqual(rt.banner_phase(10.13 - rar.BANNER_LAG_SEC + rar.BANNER_START_WAIT_SEC), "LISTEN")
        self.assertEqual(rt.phase_source, "banner")
        self.assertAlmostEqual(rt._phase_origin or 0.0, 10.13 - rar.BANNER_LAG_SEC, delta=1e-9)
        self.assertIsNone(rt.banner_delay)
        self.assertEqual(rt.clock_offset, 0.0)
        self.assertTrue(rt.tracker._approx)

    def test_note_silence_does_not_end_a_young_session_without_a_grid(self) -> None:
        # The first rounds of a song can be two notes each, masked by the music: no note is
        # detected for several bars, and the chart tracker has nothing to place yet.
        rt = rar.RhythmAudioRuntime(bar=2.181)
        assert rt.tracker is not None
        rt.initial_ts = 10.13
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        origin = 10.13 - rar.BANNER_LAG_SEC
        self.assertEqual(rt.banner_phase(origin + rar.BANNER_START_WAIT_SEC), "LISTEN")
        bar = rt.tracker.snap_tempo(2.181) or 0.0    # the session bar: the library's 2.1818 s
        self.assertGreater(bar, 2.0)
        self.assertEqual(rt.banner_phase(origin + 4 * bar + 0.05), "LISTEN")    # 8 s of silence
        self.assertIsNone(rt.banner_phase(origin + 10 * bar + 0.05))            # past the grace

    def test_note_silence_does_not_end_a_young_session_on_a_placed_grid(self) -> None:
        # A whoosh on a tempo the song card gave places the grid at once; the notes of the
        # next rounds can still all be masked before a chart locks.
        rt = rar.RhythmAudioRuntime(bar=2.0)
        tracker = mock.Mock()
        tracker.tempo.return_value = 2.0
        tracker.grid.return_value = None              # no chart locked
        tracker.clock.return_value = (10.0, 2.0)      # the grid is placed
        rt.tracker = tracker
        rt.initial_ts = 10.13
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.3), "LISTEN")
        self.assertEqual(rt.banner_phase(10.0 + 4 * 2.0 + 0.05), "LISTEN")   # 8 s of silence
        self.assertIsNone(rt.banner_phase(10.0 + 11 * 2.0 + 0.05))           # past the grace

    def test_the_whoosh_of_the_banner_bar_starts_the_phase_before_it_is_valid(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        rt.initial_ts = 10.13
        rt.detector.whooshes = [10.0]               # no note of its bar heard yet
        self.assertEqual(rt.banner_phase(10.3), "LISTEN")
        self.assertEqual(rt.phase_source, "whoosh")
        self.assertEqual(rt._phase_origin, 10.0)
        self.assertAlmostEqual(rt.banner_delay or 0.0, 0.13, delta=1e-9)

    def test_a_whoosh_after_the_banner_does_not_start_the_phase(self) -> None:
        # A cue-shaped sound 370 ms after the banner frame: the bar began before it.
        rt = rar.RhythmAudioRuntime(bar=2.181)
        rt.initial_ts = 10.13
        rt.detector.whooshes = [10.50]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        origin = 10.13 - rar.BANNER_LAG_SEC
        self.assertIsNone(rt.banner_phase(origin + rar.BANNER_START_WAIT_SEC - 0.05))
        self.assertEqual(rt.banner_phase(origin + rar.BANNER_START_WAIT_SEC), "LISTEN")
        self.assertEqual(rt.phase_source, "banner")
        self.assertAlmostEqual(rt._phase_origin or 0.0, origin, delta=1e-9)

    def test_a_play_banner_without_a_whoosh_starts_the_next_round_on_the_tracker(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        tracker = mock.Mock()
        tracker.tempo.return_value = None
        tracker.snap_tempo.return_value = 2.1818
        tracker.grid.return_value = None
        tracker.clock.return_value = None
        rt.tracker = tracker
        rt.initial_ts = 12.13
        rt.initial_phase = "PLAY"
        rt.detector.whooshes = [12.0]               # at the PLAY banner: not this bar's LISTEN start
        play = 12.13 - rar.BANNER_LAG_SEC
        self.assertIsNone(rt.banner_phase(12.5))
        self.assertEqual(rt.banner_phase(play + rar.BANNER_START_WAIT_SEC), "PLAY")
        tracker.begin.assert_called_once()
        self.assertAlmostEqual(tracker.begin.call_args.args[0], play, delta=1e-9)
        self.assertEqual(tracker.begin.call_args.kwargs, {"play": True, "approximate": True})
        self.assertAlmostEqual(rt._phase_origin or 0.0, play - 2.1818, delta=1e-9)
        self.assertEqual(rt.banner_phase(play + 2.1818 + 0.01), "LISTEN")

    @staticmethod
    def _play_start(tempo: float | None, whoosh: float) -> tuple[rar.RhythmAudioRuntime, mock.Mock]:
        rt = rar.RhythmAudioRuntime(bar=2.82)
        tracker = mock.Mock()
        tracker.tempo.return_value = tempo
        tracker.snap_tempo.return_value = None
        tracker.grid.return_value = None
        tracker.clock.return_value = None
        rt.tracker = tracker
        rt.initial_ts = 12.13
        rt.initial_phase = "PLAY"
        rt.detector.whooshes = [whoosh]
        return rt, tracker

    def test_a_play_banner_takes_the_whoosh_of_its_listen_bar(self) -> None:
        # No tempo yet: anywhere PLAY_WHOOSH_MIN_BAR to PLAY_WHOOSH_MAX_BAR before it.
        rt, tracker = self._play_start(None, 9.0)    # 3.15 s before the banner's bar
        self.assertEqual(rt.banner_phase(12.3), "PLAY")
        self.assertEqual(rt.phase_source, "whoosh")
        tracker.begin.assert_called_once_with(9.0)

    def test_on_a_known_tempo_a_play_banner_looks_for_its_whoosh_one_bar_before_it(self) -> None:
        # A slow song's first bar: the last count-in beep masks its whoosh, and a
        # cue-shaped sound comes half a beat later, still within the range above.
        play = 12.13 - rar.BANNER_LAG_SEC
        listen = play - 2.8235
        for whoosh, source in ((listen + 0.353, "banner"), (listen - 0.1, "whoosh")):
            with self.subTest(source=source):
                rt, tracker = self._play_start(2.8235, whoosh)
                self.assertEqual(rt.banner_phase(play + rar.BANNER_START_WAIT_SEC), "PLAY")
                self.assertEqual(rt.phase_source, source)
                if source == "whoosh":
                    tracker.begin.assert_called_once_with(whoosh)
                else:
                    tracker.begin.assert_called_once_with(play, play=True, approximate=True)

    def test_the_tracker_grid_drives_the_phase_once_its_tempo_is_placed(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        tracker = mock.Mock()
        tracker.tempo.return_value = 2.0339
        tracker.grid.return_value = None
        tracker.clock.return_value = (10.02, 2.0339)
        rt.tracker = tracker
        self._first_round(rt)
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertEqual(rt._phase_origin, 10.02)
        self.assertEqual(rt.banner_phase(10.02 + 2.0339 - 0.01), "LISTEN")
        self.assertEqual(rt.banner_phase(10.02 + 2.0339 + 0.01), "PLAY")
        clock_args = tracker.clock.call_args.args
        self.assertEqual(clock_args[0], [10.0])
        self.assertEqual(clock_args[1], rt.detector.notes)

    def test_before_its_first_listen_start_a_listen_session_is_not_in_play(self) -> None:
        # Within the 50 ms the clock allows before its start, or before a grid placed a
        # little late, a session that began on LISTEN is in that LISTEN bar; one that
        # began on PLAY is in the PLAY bar before its grid's first LISTEN start.
        rt = _detection_runtime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.03]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt._phase_origin, 10.03)
        for phase in ("LISTEN", "PLAY"):
            with self.subTest(phase=phase):
                rt = rar.RhythmAudioRuntime(bar=2.181)
                tracker = mock.Mock()
                tracker.tempo.return_value = 2.0339
                tracker.grid.return_value = None
                tracker.clock.return_value = (10.65, 2.0339)
                rt.tracker = tracker
                rt.initial_phase = phase
                self._first_round(rt)
                self.assertEqual(rt.banner_phase(10.6), phase)
                self.assertEqual(rt._phase_origin, 10.65)

    def test_last_note_at_is_the_newest_note_heard(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        self.assertIsNone(rt.last_note_at)
        rt.detector.notes = [Note(10.5, "A", 0.9), Note(11.2, "W", 0.9), Note(10.9, "D", 0.5)]
        self.assertEqual(rt.last_note_at, 11.2)

    def test_the_session_reads_the_detector_notes_and_whooshes_under_the_lock(self) -> None:
        for tracked in (False, True):
            with self.subTest(tracked=tracked):
                rt = rar.RhythmAudioRuntime(bar=2.0)
                rt.tracker = None
                if tracked:
                    tracker = mock.Mock()
                    tracker.tempo.return_value = 2.0
                    tracker.grid.return_value = None
                    tracker.clock.return_value = None
                    rt.tracker = tracker
                rt.initial_ts = 10.0
                rt.beat_period = 0.5
                notes = _LockedReads([Note(10.5, "A", 0.9), Note(11.2, "W", 0.9)], rt._lock)
                whooshes = _LockedReads([10.0], rt._lock)
                rt.detector.notes, rt.detector.whooshes = notes, whooshes
                self.assertEqual(rt.banner_phase(10.6), "LISTEN")
                self.assertEqual(rt.last_note_at, 11.2)
                self.assertEqual(rt.round_notes(10.0, round_index=0, bar=2.0)[0], 10.0)
                self.assertTrue(rt.notes_for_session(10.1, 2.0))
                self.assertTrue(rt.notes_for_whoosh(10.0))
                rt.chart_round(10.1, 2.0)
                self.assertGreater(notes.reads, 0)
                self.assertGreater(whooshes.reads, 0)


class TestRuntimeSongCard(unittest.TestCase):
    CARD = SongCard(numbers=(21,), song="走一起去派对", level="hard", seen_at=100.0, keep_until=400.0, text="")

    def _begin(self, initial_ts: float, phase: str = "LISTEN",
               card: SongCard | None = None) -> tuple[rar.RhythmAudioRuntime, mock.Mock]:
        rt, _ = _started_runtime()
        tracker = rt.tracker
        assert tracker is not None
        with mock.patch.object(tracker, "know", wraps=tracker.know) as know:
            try:
                self.assertTrue(rt.begin_session(initial_ts, phase, card or self.CARD))
            finally:
                rt.end_session()
        return rt, know

    def test_the_card_names_the_sessions_charts(self) -> None:
        rt, know = self._begin(130.0)
        know.assert_called_once_with((21,), from_start=True)
        self.assertEqual([c.number for c in rt.known_charts], [21])

    def test_only_the_cards_first_session_can_be_the_first_round(self) -> None:
        for ts, phase, card in (
            (100.0 + SONG_START_SEC + 1.0, "LISTEN", self.CARD),
            (99.0, "LISTEN", self.CARD),
            (130.0, "LISTEN", dataclasses.replace(self.CARD, opening=False)),
            (130.0, "PLAY", dataclasses.replace(self.CARD, opening=False)),
        ):
            with self.subTest(ts=ts, phase=phase, opening=card.opening):
                _, know = self._begin(ts, phase, card)
                know.assert_called_once_with((21,), from_start=False)

    def test_the_cards_first_session_begun_on_play_is_the_first_round_without_a_count_in(self) -> None:
        # Its LISTEN banner was missed. The count-in and the opening banner's lag are the
        # LISTEN start's.
        rt, know = self._begin(130.0, "PLAY")
        know.assert_called_once_with((21,), from_start=True)
        self.assertIsNone(rt._count_in)
        self.assertEqual(rt._opening_lag, 0.0)

    def test_a_session_without_a_card_knows_no_chart(self) -> None:
        rt, _ = _started_runtime()
        try:
            self.assertTrue(rt.begin_session(130.0))
            self.assertEqual(rt.known_charts, ())
        finally:
            rt.end_session()

    def test_the_cards_sound_is_listened_for_between_sessions(self) -> None:
        rt, capture = _started_runtime()
        self.assertIsNotNone(rt._card_cue)   # the shipped template
        heard: list[float] = []

        class FakeCue:
            def feed(self, block: AudioBlock) -> float | None:
                heard.append(block.t)
                return block.t - 1.0 if block.t == 5.0 else None

        rt._card_cue = FakeCue()  # type: ignore[assignment]
        self.assertIsNone(rt.song_card_cue())   # nothing captured yet; never waits
        for t in (4.96, 4.98, 5.0, 5.02):
            capture.push(t)
        self.assertEqual(rt.song_card_cue(), 4.0)
        self.assertEqual(heard, [4.96, 4.98, 5.0, 5.02])
        self.assertIsNone(rt.song_card_cue())   # each block is heard once
        self.assertEqual(len(heard), 4)
        rt.stop()
        self.assertTrue(capture.readers[0].closed)
        self.assertIsNone(rt.song_card_cue())


class TestCountInStart(unittest.TestCase):
    """``count_in_start``: the first whoosh's time from the beeps of a known count-in."""

    BEAT = 1.9355 / 4.0
    COUNTS = (-3.0, -2.0, -1.0)

    def _beeps(self, listen: float, offsets: dict[float, float], score: float = 0.45) -> list[tuple[float, float]]:
        return [(listen + c * self.BEAT + rar.COUNT_IN_LAG_SEC + off, score) for c, off in offsets.items()]

    def test_the_beeps_on_the_counts_give_their_mean_start(self) -> None:
        beeps = self._beeps(50.0, {-3.0: 0.006, -2.0: -0.004, -1.0: 0.001})
        start, n = rar.count_in_start(beeps, self.COUNTS, self.BEAT, 50.03) or (0.0, 0)
        self.assertAlmostEqual(start, 50.001, delta=1e-9)
        self.assertEqual(n, 3)

    def test_two_beeps_are_enough_and_one_is_not(self) -> None:
        for offsets, n in (({-3.0: 0.0, -2.0: 0.0}, 2), ({-3.0: 0.0, -1.0: 0.0}, 2), ({-1.0: 0.0}, 0)):
            with self.subTest(counts=sorted(offsets)):
                found = rar.count_in_start(self._beeps(50.0, offsets), self.COUNTS, self.BEAT, 50.0)
                if n:
                    self.assertEqual(found, (mock.ANY, n))
                    assert found is not None
                    self.assertAlmostEqual(found[0], 50.0, delta=1e-9)
                else:
                    self.assertIsNone(found)

    def test_stray_peaks_between_the_counts_do_not_move_it(self) -> None:
        beeps = self._beeps(50.0, {-3.0: 0.0, -2.0: 0.0, -1.0: 0.0})
        beeps += [(50.0 - 2.5 * self.BEAT, 0.9), (50.0 - 1.4 * self.BEAT, 0.8), (50.3, 0.9)]
        found = rar.count_in_start(sorted(beeps), self.COUNTS, self.BEAT, 50.05)
        assert found is not None
        self.assertAlmostEqual(found[0], 50.0, delta=1e-9)
        self.assertEqual(found[1], 3)

    def test_beeps_off_the_beat_or_far_from_the_banner_give_no_start(self) -> None:
        off_beat = [(50.0 - k * 0.60, 0.5) for k in (1, 2, 3)]     # another tempo's count-in
        self.assertIsNone(rar.count_in_start(off_beat, self.COUNTS, self.BEAT, 50.0))
        beeps = self._beeps(50.0, {-3.0: 0.0, -2.0: 0.0, -1.0: 0.0})
        # Two of them also fit one count later (50.48) and earlier (49.52): the banner's
        # window must hold none of the three starts.
        for near in (50.0 + self.BEAT + rar.BANNER_WHOOSH_EARLY + 0.01, 50.0 - self.BEAT - rar.BANNER_WHOOSH_LATE - 0.01):
            with self.subTest(near=near):
                self.assertIsNone(rar.count_in_start(beeps, self.COUNTS, self.BEAT, near))
        late = self._beeps(50.0, {-3.0: 0.0, -2.0: rar.COUNT_IN_TOL + 0.005, -1.0: 0.0})
        self.assertEqual((rar.count_in_start(late, self.COUNTS, self.BEAT, 50.0) or (0.0, 0))[1], 2)

    def test_a_banner_seen_late_still_gets_all_three_beeps(self) -> None:
        # 0.39 s late (seen once live): the start one count later, which two of the beeps
        # fit, is nearer the banner, but all three fit the right one.
        beeps = self._beeps(50.0, {-3.0: 0.0, -2.0: 0.0, -1.0: 0.0})
        found = rar.count_in_start(beeps, self.COUNTS, self.BEAT, 50.39)
        assert found is not None
        self.assertAlmostEqual(found[0], 50.0, delta=1e-9)
        self.assertEqual(found[1], 3)

    def test_two_beeps_one_count_apart_take_the_count_nearer_the_banner(self) -> None:
        # The "2" and "1" of a slow song also fit as its "3" and "2" half a beat later;
        # the banner picks (the opening notes of a known chart check it).
        beat = 2.8235 / 4.0
        counts = (-1.0, -0.5, 0.0)
        beeps = [(50.0 + c * beat + rar.COUNT_IN_LAG_SEC, s) for c, s in ((-0.5, 0.44), (0.0, 0.46))]
        for near, start in ((50.02, 50.0), (50.33, 50.0 + 0.5 * beat)):
            with self.subTest(near=near):
                found = rar.count_in_start(beeps, counts, beat, near)
                assert found is not None
                self.assertAlmostEqual(found[0], start, delta=1e-9)
                self.assertEqual(found[1], 2)

    def test_slow_songs_count_half_beats_up_to_the_whoosh(self) -> None:
        beat = 3.2 / 4.0
        counts = (-1.0, -0.5, 0.0)
        beeps = [(50.0 + c * beat + rar.COUNT_IN_LAG_SEC, 0.42) for c in counts]
        found = rar.count_in_start(beeps, counts, beat, 50.02)
        assert found is not None
        self.assertAlmostEqual(found[0], 50.0, delta=1e-9)
        self.assertEqual(found[1], 3)


class _CountInSpy:
    """Stands in for ``countdown_beeps`` on the audio the runtime joins: it answers
    ``beeps`` (session clock) and keeps what it was asked."""

    def __init__(self, beeps: list[tuple[float, float]]) -> None:
        self.beeps = beeps
        self.calls = 0
        self.threshold: float | None = None
        self.span: tuple[float, float] | None = None
        self._t0 = 0.0
        self._join = rar._join

    def join(self, blocks: list[AudioBlock]) -> tuple[float, np.ndarray]:
        self._t0, audio = self._join(blocks)
        return self._t0, audio

    def countdown_beeps(self, audio: np.ndarray, _template_dir: object,
                        threshold: float) -> list[tuple[float, float]]:
        self.calls += 1
        self.threshold = threshold
        self.span = (self._t0, self._t0 + len(audio) / SR)
        return [(t - self._t0, score) for t, score in self.beeps]


class TestRuntimeCountIn(unittest.TestCase):
    """The first session after a song card starts from the song's 3-2-1 when the music
    masks its first whoosh."""

    CARD = SongCard(numbers=(21,), song="走一起去派对", level="hard", seen_at=100.0, keep_until=400.0, text="")
    SLOW_CARD = SongCard(numbers=(6,), song="没有作业的暑假", level="hard", seen_at=100.0, keep_until=400.0, text="")
    LISTEN = 130.0              # the song's first LISTEN start, its whoosh masked
    beat = 0.0
    slow_beat = 0.0

    @classmethod
    def setUpClass(cls) -> None:
        for number, attr in ((21, "beat"), (6, "slow_beat")):
            tracker = rar.RhythmAudioRuntime(bar=2.0).tracker
            assert tracker is not None
            tracker.know((number,))
            setattr(cls, attr, (tracker.tempo() or 0.0) / 4.0)   # the session's: its tempo's bar / 4

    def _run(self, beeps: list[tuple[float, float]], *, card: SongCard | None = CARD,
             whooshes: list[float] | None = None,
             banner: float | None = None) -> tuple[rar.RhythmAudioRuntime, _CountInSpy]:
        """Begin the session the banner (``banner``, else seen 30 ms into its bar) starts
        and run the phase clock past the whoosh wait; ``beeps`` are the count-in
        candidates heard."""
        rt, capture = _started_runtime()
        # Use audible history on the song's clock, independent of machine uptime.
        samples = np.full(HOP, 0.01)
        for i in range(int(5.0 / BLOCK_SEC)):
            capture.push(self.LISTEN - 4.0 + i * BLOCK_SEC, samples=samples)
        spy = _CountInSpy(beeps)
        initial_ts = self.LISTEN + 0.03 if banner is None else banner
        try:
            with mock.patch.object(rar, "time") as clock, \
                    mock.patch.object(rar, "beat_from_countdown", return_value=None), \
                    mock.patch.object(rar, "_join", spy.join), \
                    mock.patch.object(rar, "countdown_beeps", spy.countdown_beeps):
                clock.perf_counter.return_value = self.LISTEN + 1.0
                self.assertTrue(rt.begin_session(initial_ts, "LISTEN", card))
                if whooshes is not None:
                    rt.detector.whooshes = whooshes
                shown = initial_ts - rar.BANNER_LAG_SEC
                self.assertEqual(rt.banner_phase(shown + rar.BANNER_START_WAIT_SEC), "LISTEN")
        finally:
            rt.end_session()
        return rt, spy

    def _count_in(self, offsets: dict[float, float]) -> list[tuple[float, float]]:
        """Beeps on the counts ``offsets`` names, that far off them."""
        return [(self.LISTEN + c * self.beat + rar.COUNT_IN_LAG_SEC + off, 0.45) for c, off in offsets.items()]

    def test_the_count_in_starts_the_phase_clock_on_the_tracker(self) -> None:
        rt, spy = self._run(self._count_in({-3.0: 0.004, -2.0: -0.002, -1.0: 0.001}))
        self.assertEqual(rt.phase_source, "countdown")
        self.assertEqual(rt.count_in_beeps, 3)
        origin = self.LISTEN + 0.001                # the mean of the beeps
        self.assertAlmostEqual(rt._phase_origin or 0.0, origin, delta=1e-9)
        self.assertAlmostEqual(rt.banner_delay or 0.0, 0.029, delta=1e-9)
        assert rt.tracker is not None
        self.assertAlmostEqual(rt.tracker._anchor or 0.0, origin, delta=1e-9)
        self.assertFalse(rt.tracker._approx)        # an exact start: no grid search on notes
        self.assertEqual(spy.threshold, rar.COUNT_IN_THR)
        assert spy.span is not None                 # the audio holds the "3" with a lead
        self.assertLess(spy.span[0], self.LISTEN - 3.0 * self.beat - 0.3)
        self.assertGreater(spy.span[1], self.LISTEN + 0.5)

    def test_without_two_beeps_of_the_count_in_the_banner_starts_it(self) -> None:
        for beeps in ([], self._count_in({-1.0: 0.0}), [(self.LISTEN - k * 0.6, 0.5) for k in (1, 2, 3)]):
            with self.subTest(beeps=beeps):
                rt, spy = self._run(beeps)
                self.assertEqual(spy.calls, 1)
                self.assertEqual(rt.phase_source, "banner")
                self.assertIsNone(rt.count_in_beeps)
                self.assertAlmostEqual(rt._phase_origin or 0.0, self.LISTEN + 0.03 - rar.BANNER_LAG_SEC, delta=1e-9)
                assert rt.tracker is not None
                self.assertTrue(rt.tracker._approx)

    def test_only_the_cards_first_session_listens_for_the_count_in(self) -> None:
        beeps = self._count_in({-3.0: 0.0, -2.0: 0.0, -1.0: 0.0})
        for card in (None, dataclasses.replace(self.CARD, opening=False),
                     dataclasses.replace(self.CARD, seen_at=self.LISTEN - SONG_START_SEC - 1.0)):
            with self.subTest(card=card):
                rt, spy = self._run(beeps, card=card)
                self.assertEqual(spy.calls, 0)
                self.assertEqual(rt.phase_source, "banner")

    def test_the_whoosh_of_the_banner_bar_still_comes_first(self) -> None:
        rt, spy = self._run(self._count_in({-3.0: 0.0, -2.0: 0.0, -1.0: 0.0}), whooshes=[self.LISTEN + 0.01])
        self.assertEqual(spy.calls, 0)
        self.assertEqual(rt.phase_source, "whoosh")
        self.assertAlmostEqual(rt._phase_origin or 0.0, self.LISTEN + 0.01, delta=1e-9)
        self.assertEqual(rt._opening_lag, 0.0)

    def test_a_slow_songs_first_banner_frames_the_bar_half_a_beat_before_it(self) -> None:
        # Live: the banner 389 ms after the bar start, the whoosh masked by the last beep
        # ("1", on the whoosh) and a cue-shaped sound half a beat later; only the "2" and
        # "1" heard. Without the half beat, that sound would start the clock half a beat
        # late (and the two beeps would fit it too).
        half = 0.5 * self.slow_beat
        beeps = [(self.LISTEN + c * self.slow_beat + rar.COUNT_IN_LAG_SEC, s) for c, s in ((-0.5, 0.44), (0.0, 0.46))]
        rt, spy = self._run(beeps, card=self.SLOW_CARD, whooshes=[self.LISTEN + half], banner=self.LISTEN + half + 0.036)
        self.assertAlmostEqual(rt._opening_lag, half, delta=1e-9)
        self.assertEqual(spy.calls, 1)
        self.assertEqual(rt.phase_source, "countdown")
        self.assertEqual(rt.count_in_beeps, 2)
        self.assertAlmostEqual(rt._phase_origin or 0.0, self.LISTEN, delta=1e-9)
        self.assertAlmostEqual(rt.banner_delay or 0.0, half + 0.036, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
