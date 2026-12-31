"""The shipped rhythm chart library (``resource/audio/rhythm/charts.json``) and its model."""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from obsyc.agent import rhythm_charts
from tests.rhythm_audio_debug import charts as chart_io
from tests.rhythm_audio_debug import media

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "resource" / "audio" / "rhythm" / "charts.json"
LEVELS = ["easy", "normal", "hard"]


def canonical(pattern: str) -> str:
    """Name classes in order of first use, as the library stores them."""
    names: dict[str, str] = {}
    for c in pattern:
        if c not in names:
            names[c] = "XYZ"[len(names)] if len(names) < 3 else "?"
    return "".join(names[c] for c in pattern)


class ShippedChartsTest(unittest.TestCase):
    data: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(CHARTS.read_text(encoding="utf-8"))

    def test_eight_songs_each_easy_normal_hard_in_order(self) -> None:
        charts = self.data["charts"]
        self.assertEqual(self.data["version"], 1)
        self.assertEqual(len(charts), 24)
        for i in range(0, len(charts), 3):
            group = charts[i:i + 3]
            self.assertEqual([c["level"] for c in group], LEVELS)
            self.assertEqual(len({c["song"] for c in group}), 1)
        self.assertEqual(len({c["song"] for c in charts}), 8)

    def test_levels_of_a_song_share_bar_and_round_count(self) -> None:
        songs: dict[str, list[dict]] = defaultdict(list)
        for chart in self.data["charts"]:
            songs[chart["song"]].append(chart)
        for song, group in songs.items():
            bars = [c["bar"] for c in group]
            self.assertLess(max(bars) - min(bars), 0.002, song)
            self.assertEqual(len({len(c["rounds"]) for c in group}), 1, song)

    def test_rounds_are_well_formed(self) -> None:
        for number, chart in enumerate(self.data["charts"], 1):
            self.assertTrue(1.0 < chart["bar"] < 5.0, number)
            count_in = chart.get("count_in", [])
            self.assertLessEqual(len(count_in), 3, number)
            self.assertEqual(count_in, sorted(count_in), number)
            # before the first whoosh; on the slow songs the last beep lands on it (~0)
            self.assertTrue(all(-4.0 < beat < 0.1 for beat in count_in), number)
            for r, rnd in enumerate(chart["rounds"], 1):
                with self.subTest(chart=number, round=r):
                    slots, pattern = rnd["slots"], rnd["pattern"]
                    self.assertTrue(slots)
                    self.assertEqual(len(slots), len(pattern))
                    self.assertEqual(slots, sorted(set(slots)))
                    for slot in slots:
                        self.assertTrue(0 <= slot <= 11.5 and float(2 * slot).is_integer(), slot)
                    self.assertEqual(pattern, canonical(pattern))
                    self.assertTrue(set(pattern) <= set("XYZ"))
                    self.assertTrue(set(rnd.get("unsure", [])) <= set(slots))

    def test_runtime_loads_it_by_default(self) -> None:
        self.assertEqual(rhythm_charts.DEFAULT_CHARTS.resolve(), CHARTS.resolve())
        library = rhythm_charts.load_library()
        self.assertEqual(len(library.charts), 24)
        self.assertEqual(library.charts[2].title, "03 星空漫游指北·困难")
        self.assertEqual(sum(len(rnd.notes) for c in library.charts for rnd in c.rounds),
                         sum(len(rnd["slots"]) for c in self.data["charts"] for rnd in c["rounds"]))
        for chart, raw in zip(library.charts, self.data["charts"]):
            self.assertEqual([rnd.pattern for rnd in chart.rounds], [r["pattern"] for r in raw["rounds"]])
            self.assertEqual([rnd.slots for rnd in chart.rounds], [r["slots"] for r in raw["rounds"]])

    def test_a_library_outside_the_model_is_refused(self) -> None:
        good = {"song": "s", "level": "easy", "bar": 2.0, "rounds": [{"slots": [0, 2.5], "pattern": "XY"}]}

        def rounds(slots: list[float], pattern: str) -> dict:
            return {"charts": [dict(good, rounds=[{"slots": slots, "pattern": pattern}])]}

        cases = {
            "no chart": {"charts": []},
            "no round": {"charts": [dict(good, rounds=[])]},
            "zero bar": {"charts": [dict(good, bar=0)]},
            "nan bar": {"charts": [dict(good, bar=float("nan"))]},
            "no note": rounds([], ""),
            "slot past the bar": rounds([0, rhythm_charts.SLOTS], "XY"),
            "negative slot": rounds([-0.5, 1], "XY"),
            "slot off the grid": rounds([0, 2.25], "XY"),
            "pattern length": rounds([0, 2], "X"),
            "four classes": rounds([0, 1, 2, 3], "XYZW"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "charts.json"
            path.write_text(json.dumps({"version": 1, "charts": [good]}), encoding="utf-8")
            self.assertEqual(rhythm_charts.load_library(path).charts[0].rounds[0].slots, [0.0, 2.5])
            for name, data in cases.items():
                with self.subTest(name):
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rhythm_charts.load_library(path)

    def test_each_song_counts_in_on_its_beats(self) -> None:
        songs: dict[str, list[rhythm_charts.Chart]] = defaultdict(list)
        for chart in rhythm_charts.load_library().charts:
            songs[chart.song].append(chart)
        half_beats = {"没有作业的暑假", "放风进行中"}
        for song, charts in songs.items():
            counts = rhythm_charts.count_in_beats(charts)
            self.assertEqual(counts, (-1.0, -0.5, 0.0) if song in half_beats else (-3.0, -2.0, -1.0), song)
            for chart in charts:   # every beep heard is on one of them
                for beat in chart.count_in:
                    self.assertLess(min(abs(beat - c) for c in counts), 0.1, (chart.number, beat))

    def test_the_first_banner_shows_one_count_after_the_last_beep(self) -> None:
        # On the whoosh after -3, -2, -1; half a beat late after the slow songs' -1, -0.5
        # and the whoosh itself (live: 389 ms after the bar start on a 2.82 s bar).
        self.assertEqual(rhythm_charts.opening_banner_beat((-3.0, -2.0, -1.0)), 0.0)
        self.assertEqual(rhythm_charts.opening_banner_beat((-1.0, -0.5, 0.0)), 0.5)
        self.assertEqual(rhythm_charts.opening_banner_beat(()), 0.0)

    def test_the_debug_ui_keeps_unsaved_charts_when_saving_them_fails(self) -> None:
        from tests.rhythm_audio_debug import app

        ui = SimpleNamespace(library=SimpleNamespace(dirty=True, path=Path("charts.json")))
        ui._save_charts = lambda: None   # failed: the changes are still unsaved
        with mock.patch.object(app.messagebox, "askyesnocancel", return_value=True):
            self.assertFalse(app.DebugApp._confirm_discard(ui))  # type: ignore[arg-type]
            ui._save_charts = lambda: setattr(ui.library, "dirty", False)
            self.assertTrue(app.DebugApp._confirm_discard(ui))  # type: ignore[arg-type]

    def test_debug_ui_shares_the_model(self) -> None:
        self.assertIs(chart_io.load_library, rhythm_charts.load_library)
        self.assertIs(chart_io.assign, rhythm_charts.assign)
        self.assertIs(chart_io.DELTA, rhythm_charts.DELTA)


class ChartModelTest(unittest.TestCase):
    def test_canonical_names_classes_in_order_of_first_use(self) -> None:
        self.assertEqual(rhythm_charts.canonical("YXY"), "XYX")
        self.assertEqual(rhythm_charts.canonical("ZZX"), "XXY")
        self.assertEqual(rhythm_charts.canonical(""), "")
        for pattern in ("X", "XY", "XYX", "XXYZ", "XYZZY"):
            self.assertEqual(rhythm_charts.canonical(pattern), canonical(pattern))

    def test_assign_keeps_equal_letters_on_one_key(self) -> None:
        scores = [{"A": 0.9, "W": 0.1, "D": 0.2}, {"A": 0.1, "W": 0.2, "D": 0.8},
                  {"A": 0.7, "W": 0.3, "D": 0.1}]
        mapping, lead, runner = rhythm_charts.assign(scores, "XYX")
        self.assertEqual(mapping, {"X": "A", "Y": "D"})
        self.assertAlmostEqual(lead, (0.9 + 0.8 + 0.7) - (0.9 + 0.2 + 0.7))
        self.assertEqual(runner, {"X": "A", "Y": "W"})

    def test_assign_overrules_a_weak_note_by_the_pattern(self) -> None:
        # The second note alone looks like W, but it shares a key with a clear A.
        scores = [{"A": 0.9, "W": 0.1, "D": 0.1}, {"A": 0.40, "W": 0.45, "D": 0.1}]
        mapping, lead, _ = rhythm_charts.assign(scores, "XX")
        self.assertEqual(mapping, {"X": "A"})
        self.assertGreater(lead, 0.0)

    def test_assign_never_shares_a_key_between_letters(self) -> None:
        scores = [{"A": 0.9, "W": 0.1, "D": 0.1}, {"A": 0.8, "W": 0.3, "D": 0.2}]
        mapping, _, _ = rhythm_charts.assign(scores, "XY")
        self.assertEqual(mapping["X"], "A")
        self.assertEqual(mapping["Y"], "W")

    def test_assign_without_notes(self) -> None:
        self.assertEqual(rhythm_charts.assign([], ""), ({}, 0.0, {}))

    def test_a_count_in_needs_two_beeps_heard(self) -> None:
        chart = rhythm_charts.load_library().charts[0]
        self.assertEqual(rhythm_charts.count_in_beats([]), ())
        self.assertEqual(rhythm_charts.count_in_beats([dataclasses.replace(chart, count_in=[-0.98])]), ())
        halves = dataclasses.replace(chart, count_in=[-0.98, -0.49])
        self.assertEqual(rhythm_charts.count_in_beats([halves]), (-1.0, -0.5, 0.0))


class DebugAudioCacheTest(unittest.TestCase):
    """The debug UI reuses the audio it extracted only while its sources are unchanged."""

    def test_the_audio_cache_follows_its_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "rec.mp4"
            video.write_bytes(b"v" * 2048)
            other = root / "other.m4a"
            other.write_bytes(b"a" * 2048)
            cache = root / "rec_rhythm_debug"
            out = cache / "audio_48k_mono.wav"

            def extract(_ffmpeg: str, _args: list[str], target: Path) -> None:
                target.write_bytes(b"w" * 2048)

            with mock.patch.object(media, "run_ffmpeg", side_effect=extract) as run:
                self.assertEqual(media.ensure_audio(video, cache, "ffmpeg"), out)
                self.assertEqual(media.ensure_audio(video, cache, "ffmpeg"), out)
                self.assertEqual(run.call_count, 1)    # the second call reused the cache
                # Another --audio source, or a replaced recording, extracts again.
                media.ensure_audio(video, cache, "ffmpeg", other)
                self.assertEqual(run.call_count, 2)
                self.assertIn(str(other), run.call_args.args[1])
                media.ensure_audio(video, cache, "ffmpeg")
                self.assertEqual(run.call_count, 3)
                video.write_bytes(b"v" * 4096)
                media.ensure_audio(video, cache, "ffmpeg")
                self.assertEqual(run.call_count, 4)


if __name__ == "__main__":
    unittest.main()
