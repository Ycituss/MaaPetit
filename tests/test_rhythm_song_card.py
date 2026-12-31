"""Offline tests for the song card reader (``obsyc.agent.rhythm_song_card``)."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from obsyc.agent import rhythm_song_card as sc
from obsyc.agent.game_audio import AudioBlock
from obsyc.agent.rhythm_audio import DEFAULT_TEMPLATE_DIR
from obsyc.agent.rhythm_charts import load_library
from obsyc.agent.task_control import TaskStopped

LIBRARY = load_library()
HEADER = sc._load_template(sc.app_root() / "resource" / "image" / "rhythm" / "song_card_header.png")
HEADER_AT = (558, 126)          # where the template was cut from a 1280x720 card frame
SR = sc.CUE_SR
HOP = 960


def _frame(*, header: bool, scale: float = 1.0, anchor_y: int = sc.CENTER_Y, seed: int = 0) -> np.ndarray:
    """A dim 1280x720 stage with (optionally) the card's header where the game draws it."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(10, 45, size=(720, 1280, 3), dtype=np.uint8)
    if header:
        assert HEADER is not None
        tpl = HEADER
        x, y = HEADER_AT
        if scale != 1.0:
            tpl = cv2.resize(tpl, (tpl.shape[1], round(tpl.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)
            y = round(anchor_y + (y - anchor_y) * scale)
        frame[y:y + tpl.shape[0], x:x + tpl.shape[1]] = tpl
    return frame


class _Ocr:
    """``Runtime.ocr`` stand-in: hands out ``results`` in turn (then the last one)."""

    def __init__(self, *results: list[str]) -> None:
        self.results = list(results)
        self.calls: list[dict] = []

    def __call__(self, *, roi, frame, anchor="auto"):
        self.calls.append({"roi": tuple(roi), "anchor": anchor, "shape": frame.shape})
        texts = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        return [SimpleNamespace(text=t, box=(0, 0, 1, 1), score=0.9) for t in texts]


class TestMatchCard(unittest.TestCase):
    def test_title_and_level_name_one_chart(self) -> None:
        self.assertEqual(sc.match_card(["走一起去派对", "困难节奏"], LIBRARY), ("走一起去派对", "hard", (21,)))
        self.assertEqual(sc.match_card(["星空漫游指北", "中等节奏"], LIBRARY), ("星空漫游指北", "normal", (2,)))
        self.assertEqual(sc.match_card(["放风进行中简单节奏"], LIBRARY), ("放风进行中", "easy", (7,)))

    def test_ocr_slips_and_punctuation_still_match(self) -> None:
        self.assertEqual(sc.match_card(["走一起去派材", "困难节奏"], LIBRARY)[2], (21,))
        self.assertEqual(sc.match_card(["我们为什么不跳个舞", "简单节奏"], LIBRARY)[2], (10,))
        self.assertEqual(sc.match_card(["飞行公路与探险的艺术", "困难节奏"], LIBRARY)[2], (18,))

    def test_an_unread_level_names_the_songs_charts(self) -> None:
        self.assertEqual(sc.match_card(["你看窗外阳光正好"], LIBRARY), ("你看窗外阳光正好", None, (22, 23, 24)))

    def test_no_title_no_card(self) -> None:
        self.assertIsNone(sc.match_card([], LIBRARY))
        self.assertIsNone(sc.match_card(["本场曲目"], LIBRARY))
        self.assertIsNone(sc.match_card(["困难节奏"], LIBRARY))
        self.assertIsNone(sc.match_card(["abc", "123"], LIBRARY))


class TestSongCardReader(unittest.TestCase):
    def setUp(self) -> None:
        self.assertIsNotNone(HEADER, "resource/image/rhythm/song_card_header.png is missing")
        self.reader = sc.SongCardReader(LIBRARY)
        self.assertTrue(self.reader.ready)

    def test_the_header_marks_the_card(self) -> None:
        self.assertGreater(self.reader.header_score(_frame(header=True)), 0.95)
        self.assertLess(self.reader.header_score(_frame(header=False)), 0.5)

    def test_a_card_is_read_once_and_kept_for_its_song(self) -> None:
        ocr = _Ocr(["走一起去派对", "困难节奏"])
        cards = [self.reader.poll(_frame(header=True), 10.0 + 0.1 * i, ocr) for i in range(25)]
        read = [c for c in cards if c is not None]
        self.assertEqual(len(read), 1)
        card = read[0]
        self.assertIs(cards[0], card)
        self.assertEqual((card.numbers, card.label, card.seen_at), ((21,), "走一起去派对·困难", 10.0))
        self.assertEqual(len(ocr.calls), 1)
        self.assertEqual(ocr.calls[0]["roi"], sc.TEXT_ROI)
        self.assertEqual(ocr.calls[0]["anchor"], "world")
        self.assertIs(self.reader.current(40.0), card)
        self.assertIsNone(self.reader.current(9.0))
        self.assertIsNone(self.reader.current(card.keep_until + 1.0))
        # The song's whole length fits: a first round 75 s after the card, then 22 rounds.
        self.assertGreater(card.keep_until, 10.0 + sc.SONG_START_SEC + 2 * 1.9355 * 22)

    def test_only_the_first_session_gets_the_opening_card(self) -> None:
        self.reader.poll(_frame(header=True), 10.0, _Ocr(["走一起去派对", "困难节奏"]))
        first = self.reader.take(40.0)
        second = self.reader.take(60.0)
        assert first is not None and second is not None
        self.assertTrue(first.opening)
        self.assertFalse(second.opening)
        self.assertEqual(second.numbers, first.numbers)

    def test_the_placeholder_card_is_read_again(self) -> None:
        ocr = _Ocr([], ["走一起去派对", "困难节奏"])
        self.assertIsNone(self.reader.poll(_frame(header=True), 10.0, ocr))
        self.assertIsNone(self.reader.poll(_frame(header=True), 10.1, ocr))   # within READ_INTERVAL_SEC
        card = self.reader.poll(_frame(header=True), 10.0 + sc.READ_INTERVAL_SEC, ocr)
        self.assertIsNotNone(card)
        self.assertEqual(len(ocr.calls), 2)

    def test_a_level_shown_after_the_title_completes_the_card(self) -> None:
        # Live, the difficulty line shows about 0.3 s after the title.
        ocr = _Ocr(["你看窗外阳光正好"], ["你看窗外阳光正好"], ["你看窗外阳光正好", "困难节奏"])
        first = self.reader.poll(_frame(header=True), 10.0, ocr)
        assert first is not None
        self.assertEqual((first.numbers, first.label), ((22, 23, 24), "你看窗外阳光正好·难度未读出"))
        self.assertIsNone(self.reader.poll(_frame(header=True), 10.4, ocr))     # still no level
        self.assertIs(self.reader.current(10.5), first)
        card = self.reader.poll(_frame(header=True), 10.8, ocr)
        assert card is not None
        self.assertEqual((card.numbers, card.label, card.seen_at), ((24,), "你看窗外阳光正好·困难", 10.0))
        self.assertTrue(card.opening)
        self.assertIs(self.reader.current(40.0), card)
        self.assertGreater(card.keep_until, 10.0 + sc.SONG_START_SEC + 2 * 1.9355 * 22)
        for i in range(10):                                                     # read in full
            self.assertIsNone(self.reader.poll(_frame(header=True), 11.2 + 0.4 * i, ocr))
        self.assertEqual(len(ocr.calls), 3)

    def test_the_cards_sound_keeps_reading_until_the_level_shows(self) -> None:
        ocr = _Ocr(["你看窗外阳光正好"], ["你看窗外阳光正好", "中等节奏"])
        self.reader.note_cue(20.0)
        first = self.reader.poll(_frame(header=False), 20.5, ocr)
        assert first is not None
        self.assertIsNone(first.level)
        card = self.reader.poll(_frame(header=False), 20.9, ocr)
        assert card is not None
        self.assertEqual((card.numbers, card.seen_at), ((23,), 20.5))
        self.assertIsNone(self.reader.poll(_frame(header=False), 21.3, ocr))
        self.assertEqual(len(ocr.calls), 2)

    def test_frames_without_the_card_are_not_read(self) -> None:
        ocr = _Ocr(["走一起去派对", "困难节奏"])
        for i in range(10):
            self.assertIsNone(self.reader.poll(_frame(header=False, seed=i), 10.0 + i, ocr))
        self.assertIsNone(self.reader.poll(None, 30.0, ocr))
        self.assertEqual(ocr.calls, [])

    def test_the_cards_sound_reads_frames_without_the_header(self) -> None:
        ocr = _Ocr(["走一起去派对", "困难节奏"])
        self.reader.note_cue(20.0)
        self.assertIsNone(self.reader.poll(_frame(header=False), 19.9, ocr))   # before the card
        card = self.reader.poll(_frame(header=False), 21.2, ocr)
        assert card is not None
        self.assertEqual(card.numbers, (21,))
        self.reader.note_cue(100.0)
        self.assertIsNone(self.reader.poll(_frame(header=False), 100.0 + sc.CUE_WINDOW_SEC + 0.1, ocr))
        self.assertEqual(len(ocr.calls), 1)

    def test_a_16_10_frame_is_searched_about_the_centre_and_the_top(self) -> None:
        reader = sc.SongCardReader(LIBRARY, vertical_scale_fn=lambda: 0.9)
        self.assertGreater(reader.header_score(_frame(header=True, scale=0.9, anchor_y=sc.CENTER_Y)), 0.9)
        self.assertGreater(reader.header_score(_frame(header=True, scale=0.9, anchor_y=0)), 0.9)
        ocr = _Ocr(["走一起去派对", "困难节奏"])
        reader.poll(_frame(header=True, scale=0.9), 10.0, ocr)
        x, y, w, h = ocr.calls[0]["roi"]
        for anchor in (0, sc.CENTER_Y):
            top = anchor + (sc.TEXT_ROI[1] - anchor) * 0.9
            bottom = anchor + (sc.TEXT_ROI[1] + sc.TEXT_ROI[3] - anchor) * 0.9
            self.assertLessEqual(y, top)
            self.assertGreaterEqual(y + h, bottom)
        self.assertEqual((x, w), (sc.TEXT_ROI[0], sc.TEXT_ROI[2]))

    def test_a_21_9_frame_squeezes_the_header_and_text_roi_about_the_centre(self) -> None:
        from obsyc.agent.game_view import DisplayProfile, require_game_frame

        reference = _frame(header=True)
        capture = cv2.warpAffine(
            reference,
            np.float32([[2, 0, 440], [0, 2, 0]]),
            (3440, 1440),
            borderMode=cv2.BORDER_REPLICATE,
        )
        viewport = require_game_frame(capture, DisplayProfile.ULTRAWIDE)
        frame = viewport.normalize(capture)
        reader = sc.SongCardReader(
            LIBRARY,
            vertical_scale_fn=lambda: viewport.vertical_scale,
            horizontal_scale_fn=lambda: viewport.horizontal_scale,
        )
        self.assertGreater(reader.header_score(frame), 0.9)
        self.assertLess(reader.header_score(np.full_like(frame, 110)), 0.5)
        ocr = _Ocr(["走一起去派对", "困难节奏"])
        self.assertIsNotNone(reader.poll(frame, 10.0, ocr))
        self.assertEqual(ocr.calls[0]["roi"], sc.card_roi(sc.TEXT_ROI, 1.0, viewport.horizontal_scale))
        x, y, w, h = ocr.calls[0]["roi"]
        self.assertGreater(x, sc.TEXT_ROI[0])
        self.assertLess(x + w, sc.TEXT_ROI[0] + sc.TEXT_ROI[2])
        self.assertAlmostEqual(w, round(sc.TEXT_ROI[2] * viewport.horizontal_scale), delta=2)

    def test_stop_from_scale_callback_propagates(self) -> None:
        def stop() -> float:
            raise TaskStopped("stopped")

        reader = sc.SongCardReader(LIBRARY, horizontal_scale_fn=stop)
        with self.assertRaises(TaskStopped):
            reader.header_score(np.zeros((720, 1280, 3), dtype=np.uint8))


# ------------------------------------------------------------------ the card's sound


def _sting(rng: np.random.Generator) -> np.ndarray:
    """1.4 s like the card's sound: three knocks, then a tone with harmonics sweeping up."""
    n = int(1.4 * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for at in (0.0, 0.15, 0.3):
        i = int(at * SR)
        k = int(0.06 * SR)
        out[i:i + k] += rng.normal(0.0, 0.5, k) * np.exp(-np.arange(k) / (0.012 * SR))
    sweep = t >= 0.5
    f0 = 150.0 + 150.0 * np.clip((t - 0.5) / 0.9, 0.0, 1.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / SR
    for h in range(1, 6):
        out[sweep] += 0.12 / h * np.sin(h * phase[sweep])
    return out


def _music(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Chords that change every half second over a little noise."""
    n = int(seconds * SR)
    out = rng.normal(0.0, 0.01, n)
    t = np.arange(int(0.5 * SR)) / SR
    for start in range(0, n, len(t)):
        chord = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(110.0, 880.0, 3)) * 0.03
        out[start:start + len(t)] += chord[:n - start]
    return out


def _features(x: np.ndarray) -> np.ndarray:
    """Offline frames of what ``SongCardCue`` computes per block (an independent copy)."""
    pad = np.concatenate([np.zeros(sc.CUE_NFFT - HOP), x])
    n = len(x) // HOP
    window = np.hanning(sc.CUE_NFFT)
    edges = np.geomspace(sc.CUE_FMIN, sc.CUE_FMAX, sc.CUE_BANDS + 1)
    freqs = np.fft.rfftfreq(sc.CUE_NFFT, 1.0 / SR)
    out = np.empty((n, sc.CUE_BANDS))
    for k in range(n):
        power = np.abs(np.fft.rfft(pad[k * HOP:k * HOP + sc.CUE_NFFT] * window)) ** 2
        for b in range(sc.CUE_BANDS):
            inside = (freqs >= edges[b]) & (freqs < edges[b + 1])
            value = power[inside].sum() if inside.any() else power[np.argmin(np.abs(freqs - math.sqrt(edges[b] * edges[b + 1])))]
            out[k, b] = 10.0 * np.log10(value + sc.CUE_FLOOR)
    return out


def _stream(cue: sc.SongCardCue, x: np.ndarray, t0: float, *, skip: tuple[int, int] | None = None) -> list[float]:
    """Feed ``x`` as 20 ms blocks from session time ``t0``; ``skip`` drops blocks [a, b)."""
    found = []
    first = True
    for k in range(len(x) // HOP):
        if skip is not None and skip[0] <= k < skip[1]:
            continue
        block = AudioBlock(k, t0 + k * HOP / SR, k * HOP, x[k * HOP:(k + 1) * HOP], first)
        first = False
        t = cue.feed(block)
        if t is not None:
            found.append(t)
    return found


class TestSongCardCue(unittest.TestCase):
    ONSET = 3.0

    @classmethod
    def setUpClass(cls) -> None:
        # The template: frames of the sting over one piece of music, from LEAD before it.
        rng = np.random.default_rng(1)
        clip = _music(4.0, rng)
        at = int(1.0 * SR)
        clip[at:at + int(1.4 * SR)] += _sting(np.random.default_rng(7))
        start = int(round((1.0 - sc.CUE_LEAD_SEC) * SR / HOP))
        cls.template = _features(clip)[start:start + 60]

    def _song(self, seed: int, onsets: tuple[float, ...], seconds: float = 8.0) -> np.ndarray:
        x = _music(seconds, np.random.default_rng(seed))
        for onset in onsets:
            at = int(onset * SR)
            x[at:at + int(1.4 * SR)] += _sting(np.random.default_rng(7))
        return x

    def test_hears_the_sound_over_other_music(self) -> None:
        cue = sc.SongCardCue(self.template)
        found = _stream(cue, self._song(2, (self.ONSET,)), 500.0)
        self.assertEqual(len(found), 1, found)
        self.assertAlmostEqual(found[0], 500.0 + self.ONSET, delta=0.04)

    def test_music_and_silence_alone_never_match(self) -> None:
        cue = sc.SongCardCue(self.template)
        x = np.concatenate([_music(20.0, np.random.default_rng(3)), np.zeros(2 * SR)])
        self.assertEqual(_stream(cue, x, 0.0), [])

    def test_a_gap_restarts_the_window(self) -> None:
        cue = sc.SongCardCue(self.template)
        mid = int((self.ONSET + 0.6) * SR / HOP)
        self.assertEqual(_stream(cue, self._song(4, (self.ONSET,)), 0.0, skip=(mid, mid + 5)), [])

    def test_one_cue_per_card(self) -> None:
        cue = sc.SongCardCue(self.template)
        self.assertEqual(len(_stream(cue, self._song(5, (2.0, 7.0), 10.0), 0.0)), 1)
        cue = sc.SongCardCue(self.template)
        self.assertEqual(len(_stream(cue, self._song(5, (2.0, 2.0 + sc.CUE_REFRACTORY_SEC + 1.0), 16.0), 0.0)), 2)

    def test_the_shipped_template_loads(self) -> None:
        cue = sc.SongCardCue.load(DEFAULT_TEMPLATE_DIR)
        assert cue is not None
        self.assertEqual(cue.frames, 60)
        self.assertIsNone(sc.SongCardCue.load(sc.app_root() / "no-such-dir"))
        with self.assertRaises(ValueError):
            sc.SongCardCue(np.zeros((60, sc.CUE_BANDS)))
        with self.assertRaises(ValueError):
            sc.SongCardCue(np.ones((60, 8)))


if __name__ == "__main__":
    unittest.main()
