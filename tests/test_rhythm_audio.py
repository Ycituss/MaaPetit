"""Offline tests for the audio-side rhythm detector (``obsyc.agent.rhythm_audio``)."""
from __future__ import annotations

import unittest

import numpy as np

from obsyc.agent import rhythm_audio as ra
from obsyc.agent.rhythm_dsp import fir_filter, ncc

TEMPLATE_DIR = ra.DEFAULT_TEMPLATE_DIR


def _template(name: str) -> np.ndarray:
    return np.load(TEMPLATE_DIR / f"{name}.npy")


class TestTemplates(unittest.TestCase):
    def test_templates_exist_and_are_normalized(self) -> None:
        for key in ra.KEYS:
            path = TEMPLATE_DIR / f"{key.lower()}.npy"
            self.assertTrue(path.exists(), path)
            data = np.load(path)
            self.assertEqual(data.ndim, 1)
            self.assertEqual(len(data), ra.TEMPLATE_LEN)
            self.assertAlmostEqual(float(np.linalg.norm(data)), 1.0, places=5)
        for name in ("whoosh", "countdown_beep"):
            self.assertEqual(len(_template(name)), int(0.35 * ra.SR))

    def test_detector_loads_templates(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        for key in ra.KEYS:
            self.assertIn(key, det.t48)
            self.assertEqual(len(det.t48[key]), ra.TEMPLATE_LEN)
            self.assertEqual(len(det.t22[key]), ra.HPSS_TEMPLATE_LEN)
        self.assertEqual(len(det.whoosh), int(0.35 * ra.SR))

    def test_reset_restores_bar(self) -> None:
        det = ra.RhythmAudioDetector(bar=2.0, hpss=False)
        det.bar = 2.8  # simulate a previous song's learned tempo
        det.reset()
        self.assertEqual(det.bar, 2.0)


class TestDsp(unittest.TestCase):
    def test_resample_length(self) -> None:
        y = ra.resample_48k_to_22k(np.zeros(ra.SR, dtype=np.float64))
        self.assertEqual(len(y), ra.SR_HPSS)

    def test_hpss_keeps_clicks_and_suppresses_sustain(self) -> None:
        sr = ra.SR_HPSS
        n = sr  # 1 s
        t = np.arange(n) / sr
        sustain = 0.3 * np.sin(2 * np.pi * 440.0 * t)
        clicks = np.zeros(n)
        click_mask = np.zeros(n, dtype=bool)
        for center in (0.2, 0.5, 0.8):
            i = int(center * sr)
            clicks[i:i + 64] = 0.8 * np.hanning(64)
            click_mask[i:i + 64] = True
        mix = sustain + clicks
        perc = ra.hpss_percussive(mix)
        # the percussive output keeps most of the click energy ...
        click_ratio = float(np.sum(perc[click_mask] ** 2) / max(np.sum(mix[click_mask] ** 2), 1e-12))
        # ... and drops most of the steady sine
        steady = ~click_mask
        steady_ratio = float(np.sum(perc[steady] ** 2) / max(np.sum(mix[steady] ** 2), 1e-12))
        self.assertGreater(click_ratio, 0.4)
        self.assertLess(steady_ratio, 0.5)

    def test_ncc_peaks_at_template_position(self) -> None:
        tpl = _template("a")
        sig = np.zeros(ra.SR * 2)
        pos = ra.SR // 2
        sig[pos:pos + len(tpl)] += tpl
        curve = ncc(sig, tpl)
        peak = int(np.argmax(curve))
        self.assertLessEqual(abs(peak - pos), 2)
        self.assertGreater(float(curve[peak]), 0.95)


def _synthetic_stream(placements: list[tuple[str, float, float]], seconds: float) -> np.ndarray:
    """Noise with templates added at (name, start time, amplitude)."""
    n = int(seconds * ra.SR)
    sig = 0.002 * np.random.default_rng(5).normal(size=n)
    for name, start, amp in placements:
        tpl = _template(name)
        i = int(round(start * ra.SR))
        sig[i:i + len(tpl)] += amp * tpl
    return sig


def _masked_stream(key: str, tone: float, start: float = 2.5, seconds: float = 3.6) -> np.ndarray:
    """A key sound at ``start`` under a sustained 1 kHz tone (the music bed) of amplitude ``tone``."""
    n = int(seconds * ra.SR)
    t = np.arange(n) / ra.SR
    sig = 0.002 * np.random.default_rng(5).normal(size=n) + tone * np.sin(2 * np.pi * 1000.0 * t)
    i = int(round(start * ra.SR))
    sig[i:i + ra.TEMPLATE_LEN] += 0.8 * _template(key)
    return sig


# Tone amplitudes that keep each key's band-passed score between RAW_FLOOR and RAW_ACCEPT.
MASKING_TONE = {"a": 0.006, "d": 0.01}


def _feed_all(det: ra.RhythmAudioDetector, sig: np.ndarray, t0: float) -> list[ra.Note]:
    out: list[ra.Note] = []
    for b in range(len(sig) // ra.HOP):
        out.extend(det.feed(sig[b * ra.HOP:(b + 1) * ra.HOP], t0 + b * ra.HOP / ra.SR))
    return out


class TestStreaming(unittest.TestCase):
    def test_feed_finds_whoosh_and_keys(self) -> None:
        placements = [("whoosh", 1.0, 0.6), ("a", 1.6, 0.8), ("w", 2.2, 0.8), ("d", 2.8, 0.8)]
        det = ra.RhythmAudioDetector(hpss=False)
        t0 = 100.0
        emitted = _feed_all(det, _synthetic_stream(placements, 4.5), t0)

        # The band-pass shifts the correlation peaks by a few samples.
        self.assertEqual(len(det.whooshes), 1)
        self.assertAlmostEqual(det.whooshes[0], t0 + 1.0 + ra.WHOOSH_PRE, delta=0.001)
        self.assertEqual(det.listen_start, det.whooshes[0])
        self.assertEqual([n.key for n in det.notes], ["A", "W", "D"])
        self.assertEqual(emitted, det.notes)
        for note, (name, start, _amp) in zip(det.notes, placements[1:]):
            expected = t0 + start + ra.PRE + ra.KEY_TIME_OFFSET[name.upper()]
            self.assertAlmostEqual(note.t, expected, delta=0.001)
            self.assertEqual(note.source, "raw")
            self.assertGreaterEqual(note.score, ra.RAW_ACCEPT[note.key])

    def test_a_whoosh_inside_the_gap_is_not_recorded_when_its_peak_leaves_the_window(self) -> None:
        # The second cue sounds just inside WHOOSH_MIN_GAP of the first, so it is no whoosh;
        # once its peak leaves the scan window, the window's later maximum must not pass the
        # gap in its place. A cue just outside the gap is recorded at its own peak.
        t0 = 100.0
        for margin, expected in ((-0.0005, [1.0]), (0.002, [1.0, 1.0 + ra.WHOOSH_MIN_GAP + 0.002])):
            with self.subTest(margin=margin):
                second = 1.0 + ra.WHOOSH_MIN_GAP + margin
                placements = [("whoosh", 1.0, 0.6), ("whoosh", second, 0.6)]
                det = ra.RhythmAudioDetector(hpss=False)
                _feed_all(det, _synthetic_stream(placements, second + 1.0), t0)
                self.assertEqual(len(det.whooshes), len(expected), det.whooshes)
                for got, start in zip(det.whooshes, expected):
                    self.assertAlmostEqual(got, t0 + start + ra.WHOOSH_PRE, delta=0.001)

    def test_feed_is_deterministic_and_reset_clears_state(self) -> None:
        placements = [("whoosh", 0.8, 0.5), ("d", 1.3, 0.7), ("a", 1.9, 0.6)]
        sig = _synthetic_stream(placements, 3.0)
        det = ra.RhythmAudioDetector(hpss=False)
        first = _feed_all(det, sig, 50.0)
        whooshes = list(det.whooshes)
        det.reset()
        self.assertEqual((det.notes, det.whooshes, det.listen_start), ([], [], None))
        second = _feed_all(det, sig, 50.0)
        self.assertEqual(second, first)
        self.assertEqual(det.whooshes, whooshes)

    def test_feed_rejects_partial_blocks(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        with self.assertRaises(ValueError):
            det.feed(np.zeros(ra.HOP - 1), 0.0)

    def test_a_weak_note_under_the_music_is_found_by_the_hpss_review(self) -> None:
        # The tone keeps the band-passed score under RAW_ACCEPT; the review of the last
        # HPSS_WIN, VERIFY_DELAY after the sound, must look for it where it is.
        t0 = 100.0
        for key, tone in MASKING_TONE.items():
            with self.subTest(key=key):
                det = ra.RhythmAudioDetector()
                emitted = _feed_all(det, _masked_stream(key, tone), t0)
                k = key.upper()
                t = t0 + 2.5 + ra.PRE + ra.KEY_TIME_OFFSET[k]
                raw = det.evidence.score(k, t, 0.01)
                self.assertTrue(ra.RAW_FLOOR <= raw < ra.RAW_ACCEPT[k], raw)
                # One note for the sound, which can peak twice (the same-key gap).
                self.assertEqual([(n.key, n.source) for n in emitted], [(k, "hpss")])
                self.assertEqual(det.notes, emitted)
                self.assertAlmostEqual(emitted[0].t, t, delta=0.002)
                self.assertGreaterEqual(emitted[0].score, ra.HPSS_THR[k])

    def test_review_false_leaves_the_hpss_review_to_the_caller(self) -> None:
        sig = _masked_stream("d", MASKING_TONE["d"])
        det = ra.RhythmAudioDetector()
        t0 = 100.0
        blocks = len(sig) // ra.HOP
        for b in range(blocks):
            self.assertEqual(det.feed(sig[b * ra.HOP:(b + 1) * ra.HOP], t0 + b * ra.HOP / ra.SR, review=False), [])
        self.assertEqual(det.notes, [])
        now = t0 + blocks * ra.HOP / ra.SR
        reviewed = det.review_pending(now)
        self.assertTrue(reviewed)
        self.assertTrue(all(k == "D" for _, k, _ in reviewed), reviewed)
        self.assertEqual(det.review_pending(now), [])     # off the queue
        notes = det.accept_reviewed(reviewed)
        self.assertEqual([(n.key, n.source) for n in notes], [("D", "hpss")])

    def test_the_hpss_review_scores_its_window_as_key_curves_scores_a_recording(self) -> None:
        # The raw audio of the window at 22.05 kHz, separated, and only the percussive part
        # band-passed, once: the review gives the score key_curves' HPSS curve has there.
        sig = _masked_stream("d", MASKING_TONE["d"])
        det = ra.RhythmAudioDetector()
        t0 = 100.0
        blocks = len(sig) // ra.HOP
        for b in range(blocks):
            det.feed(sig[b * ra.HOP:(b + 1) * ra.HOP], t0 + b * ra.HOP / ra.SR, review=False)
        now = t0 + blocks * ra.HOP / ra.SR
        need = int(ra.HPSS_WIN * ra.SR)
        window = sig[blocks * ra.HOP - need:blocks * ra.HOP]
        perc = fir_filter(ra.hpss_percussive(ra.resample_48k_to_22k(window)), ra._bandpass(ra.SR_HPSS))
        reviewed = det.review_pending(now)
        self.assertTrue(reviewed)
        m = int(0.012 * ra.SR_HPSS)
        for t_ref, k, score in reviewed:
            curve = ncc(perc, det.t22[k])
            exp = int(round((t_ref - ra.PRE - (now - ra.HPSS_WIN)) * ra.SR_HPSS))
            self.assertAlmostEqual(score, float(curve[max(0, exp - m):exp + m + 1].max()), places=9)
        self.assertGreaterEqual(max(score for _, _, score in reviewed), ra.HPSS_THR["D"])

    def test_without_hpss_weak_candidates_are_not_kept(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        _feed_all(det, _masked_stream("d", MASKING_TONE["d"]), 100.0)
        self.assertEqual(det.notes, [])
        self.assertEqual(det._pending, [])

    def test_same_key_detections_of_one_sound_give_one_note(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        notes = det.accept_reviewed([
            (10.0, "D", 0.7), (10.004, "D", 0.6), (10.002, "W", 0.6), (10.0 + ra.NOTE_MIN_GAP + 0.01, "D", 0.7),
        ])
        self.assertEqual([(round(n.t, 3), n.key) for n in notes], [(10.0, "D"), (10.002, "W"), (10.13, "D")])
        self.assertEqual(det.accept_reviewed([(9.995, "D", 0.9)]), [])   # late, but the same sound
        det.reset()
        self.assertEqual(len(det.accept_reviewed([(10.0, "D", 0.7)])), 1)


class TestKeyEvidence(unittest.TestCase):
    def test_pools_scores_into_bins_and_clamps_negative_ones(self) -> None:
        ev = ra.KeyEvidence(seconds=1.0, bin_sec=0.005, rate=1000)
        values = np.zeros(20)
        values[7] = 0.8   # detection time 10.0082
        values[13] = -0.5  # 10.0142
        ev.add("A", 10.0012, values)
        self.assertAlmostEqual(ev.score("A", 10.0082, 0.001), 0.8, places=6)
        self.assertEqual(ev.score("A", 10.0142, 0.0), 0.0)
        self.assertEqual(ev.score("A", 10.0192, 0.001), 0.0)
        self.assertEqual(ev.score("W", 10.0082, 0.01), 0.0)
        self.assertAlmostEqual(ev.final_until("A"), 10.0202)
        self.assertEqual(ev.final_until("W"), float("-inf"))

    def test_a_bin_shared_by_two_blocks_keeps_the_larger_score(self) -> None:
        ev = ra.KeyEvidence(seconds=1.0, bin_sec=0.005, rate=1000)
        ev.add("D", 20.0012, np.array([0.1, 0.2, 0.3]))
        ev.add("D", 20.0042, np.array([0.6, 0.1]))
        self.assertAlmostEqual(ev.score("D", 20.002, 0.0), 0.6, places=6)
        self.assertAlmostEqual(ev.score("D", 20.0055, 0.0), 0.1, places=6)

    def test_old_bins_fall_out_of_the_ring(self) -> None:
        ev = ra.KeyEvidence(seconds=0.05, bin_sec=0.005, rate=1000)
        values = np.full(200, 0.5)
        values[0] = 0.9
        ev.add("W", 1.0001, values)
        self.assertEqual(ev.score("W", 1.0001, 0.0), 0.0)
        self.assertAlmostEqual(ev.score("W", 1.19, 0.004), 0.5, places=6)
        ev.reset()
        self.assertEqual(ev.score("W", 1.19, 0.004), 0.0)

    def test_detector_evidence_matches_its_notes(self) -> None:
        placements = [("whoosh", 1.0, 0.6), ("a", 1.6, 0.8), ("w", 2.2, 0.8), ("d", 2.8, 0.8)]
        det = ra.RhythmAudioDetector(hpss=False)
        t0 = 100.0
        _feed_all(det, _synthetic_stream(placements, 4.5), t0)
        self.assertEqual([n.key for n in det.notes], ["A", "W", "D"])
        for note in det.notes:
            self.assertAlmostEqual(det.evidence.score(note.key, note.t, 0.003), note.score, places=4)
            for other in ra.KEYS:
                if other != note.key:
                    self.assertLess(det.evidence.score(other, note.t, 0.01), note.score)
        last_block = t0 + (int(4.5 * ra.SR) // ra.HOP - 1) * ra.HOP / ra.SR
        for k in ra.KEYS:
            expected = (int(last_block * ra.SR) - ra.TEMPLATE_LEN + ra.HOP) / ra.SR + ra.PRE + ra.KEY_TIME_OFFSET[k]
            self.assertAlmostEqual(det.evidence.final_until(k), expected, delta=1e-6)
        det.reset()
        self.assertEqual(det.evidence.score("A", det.notes[0].t if det.notes else t0 + 1.6, 0.5), 0.0)


class TestRounds(unittest.TestCase):
    def test_slot_and_round_strings(self) -> None:
        bar = 2.0
        whoosh = 1.0
        downbeat = whoosh + bar / 4.0
        notes = [
            ra.Note(downbeat, "A", 0.9),
            ra.Note(downbeat + 4 * (bar / 16.0), "W", 0.8),
            ra.Note(downbeat + 8 * (bar / 16.0), "D", 0.7),
        ]
        rounds, used = ra.build_rounds(notes, [whoosh], bar=bar)
        self.assertEqual(used, bar)
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0].listen_slots, "A...W...D.......")
        self.assertEqual(rounds[0].play_slots, "................")

    def test_play_copy_is_assigned_to_play_bar(self) -> None:
        bar = 2.0
        whoosh = 1.0
        downbeat = whoosh + bar / 4.0
        notes = [
            ra.Note(downbeat, "A", 0.9),
            ra.Note(downbeat + bar, "A", 0.9),
        ]
        rounds, _ = ra.build_rounds(notes, [whoosh], bar=bar)
        self.assertEqual(rounds[0].listen_slots, "A...............")
        self.assertEqual(rounds[0].play_slots, "A...............")

    def test_songs_reset_round_numbers(self) -> None:
        bar = 2.0
        whooshes = [1.0, 3.36, 20.0, 22.36]
        notes = [ra.Note(t, "A", 0.9) for t in whooshes]
        rounds, _ = ra.build_rounds(notes, whooshes, bar=bar)
        self.assertEqual(
            [(r.song, r.index) for r in rounds],
            [(1, 1), (1, 2), (2, 1), (2, 2)],
        )

    def test_countdown_starts_a_new_song(self) -> None:
        bar = 2.0
        whooshes = [1.0, 3.36, 5.72]
        notes = [ra.Note(t, "A", 0.9) for t in whooshes]
        rounds, _ = ra.build_rounds(notes, whooshes, bar=bar, countdowns=[5.2])
        self.assertEqual(
            [(r.song, r.index) for r in rounds],
            [(1, 1), (1, 2), (2, 1)],
        )

    def test_key_time_offset_is_applied(self) -> None:
        self.assertAlmostEqual(ra.KEY_TIME_OFFSET["A"], -0.1363)
        self.assertEqual(ra.KEY_TIME_OFFSET["W"], 0.0)
        self.assertEqual(ra.KEY_TIME_OFFSET["D"], 0.0)

    def test_snap_note_to_grid_moves_jitter_and_leaves_outside_notes(self) -> None:
        bar = 2.85
        whoosh = 1.0
        step = bar / 16.0
        downbeat = whoosh + bar / 4.0
        raw = ra.Note(downbeat + 4 * step + 0.045, "W", 0.9)
        snapped = ra.snap_note_to_grid(raw, whoosh, bar)
        self.assertAlmostEqual(snapped.t, downbeat + 4 * step, delta=1e-9)
        self.assertEqual(snapped.key, "W")

        outside = ra.Note(whoosh - 0.5, "A", 0.9)
        self.assertEqual(ra.snap_note_to_grid(outside, whoosh, bar).t, outside.t)

    def test_beat_from_countdown_covers_slow_and_fast_tempos(self) -> None:
        tpl = _template("countdown_beep")
        audio = np.zeros(int(4.0 * ra.SR))
        for t in (1.0, 1.55, 2.10):
            i = int(t * ra.SR)
            audio[i:i + len(tpl)] += tpl
        beat = ra.beat_from_countdown(audio, TEMPLATE_DIR)
        assert beat is not None
        zero, period = beat
        self.assertAlmostEqual(zero, 1.0 + ra.WHOOSH_PRE, delta=0.15)
        self.assertAlmostEqual(period, 0.55, delta=0.03)

    def test_countdown_beeps_lists_beeps_the_music_keeps_under_the_threshold(self) -> None:
        tpl = _template("countdown_beep")
        audio = np.random.default_rng(1).standard_normal(int(4.0 * ra.SR)) * 0.02   # the music
        for t in (1.0, 1.5, 2.0):
            i = int(t * ra.SR)
            audio[i:i + len(tpl)] += tpl
        self.assertEqual(ra.countdown_beeps(audio, TEMPLATE_DIR), [])   # COUNTDOWN_THR
        self.assertIsNone(ra.beat_from_countdown(audio, TEMPLATE_DIR))
        beeps = ra.countdown_beeps(audio, TEMPLATE_DIR, 0.35)
        self.assertEqual(len(beeps), 3)
        for (got, score), t in zip(beeps, (1.0, 1.5, 2.0)):
            self.assertAlmostEqual(got, t + ra.WHOOSH_PRE, delta=0.005)
            self.assertTrue(0.35 <= score < ra.COUNTDOWN_THR, score)
        self.assertEqual(ra.countdown_beeps(audio, TEMPLATE_DIR / "missing", 0.35), [])

    def test_beat_snap_and_dynamic_slots_for_shorter_bars(self) -> None:
        note = ra.Note(1.0 + 3 * 0.5 / 4.0 + 0.04, "W", 0.9)
        snapped = ra.snap_note_to_beat(note, 1.0, 0.5)
        self.assertAlmostEqual(snapped.t, 1.0 + 3 * 0.5 / 4.0, delta=1e-9)

        bar = 2.0
        whoosh = 1.0
        notes = [ra.Note(2.0, "A", 0.9), ra.Note(2.25, "D", 0.8), ra.Note(2.5, "W", 0.7)]
        rounds, _ = ra.build_rounds(
            notes, [whoosh], bar=bar, beat_period=1.0, beat_zero=2.0
        )
        self.assertEqual(rounds[0].slots, 8)
        self.assertEqual(rounds[0].beat, 1.0)
        self.assertEqual(len(rounds[0].listen_slots), 8)
        self.assertEqual(rounds[0].listen_slots, "ADW.....")


class TestSyntheticEndToEnd(unittest.TestCase):
    def test_analyze_finds_a_note_in_a_synthetic_bar(self) -> None:
        bar = 2.0
        whoosh_t = 1.0
        # the A template reference is one 16th later than the sound; place the
        # template so the corrected note time lands on the downbeat.
        t_ref = whoosh_t + bar / 4.0 - ra.KEY_TIME_OFFSET["A"]
        n = int((whoosh_t + bar * 2 + 1.0) * ra.SR)
        sig = np.zeros(n, dtype=np.float64)
        whoosh = _template("whoosh")
        # place the whoosh so its reference (start + WHOOSH_PRE) is at whoosh_t
        w0 = int((whoosh_t - ra.WHOOSH_PRE) * ra.SR)
        sig[w0:w0 + len(whoosh)] += 0.6 * whoosh
        tpl = _template("a")
        # place the A template so its reference (start + PRE) is at t_ref
        a0 = int((t_ref - ra.PRE) * ra.SR)
        sig[a0:a0 + len(tpl)] += 0.8 * tpl
        sig += 0.001 * np.random.default_rng(0).normal(size=n)

        analysis = ra.analyze(sig, sr=ra.SR, template_dir=TEMPLATE_DIR, bar=bar)
        keys = [note.key for note in analysis.notes]
        self.assertIn("A", keys)
        self.assertEqual(len(analysis.rounds), 1)
        self.assertEqual(analysis.rounds[0].listen_slots[0], "A")

    def test_key_curves_peak_at_the_sound_and_can_be_reused(self) -> None:
        sig = _synthetic_stream([("w", 1.0, 0.8)], 3.0)
        curves = ra.key_curves(sig)
        self.assertEqual(set(curves), set(ra.KEYS))
        w = curves["W"]
        # curve sample i scores a template starting at i, reported at start + PRE
        self.assertAlmostEqual(int(np.argmax(w)) / ra.SR_HPSS + ra.PRE, 1.0 + ra.PRE, delta=0.002)
        self.assertGreater(float(w.max()), 0.8)
        self.assertEqual(ra.analyze(sig, curves=curves).notes, ra.analyze(sig).notes)


if __name__ == "__main__":
    unittest.main()
