"""Offline tests for the rhythm session failure report (``rhythm_report``). When the resident
assist sends one is in ``test_assist_stories.py``."""
from __future__ import annotations

from collections.abc import Callable
import json
import re
import unittest

from obsyc.agent import rhythm_charts as rc
from obsyc.agent import rhythm_report as rr
from obsyc.agent import telemetry
from obsyc.agent.rhythm_chart_tracker import PlanNote, Rejection, RoundPlan

_LIBRARY = rc.load_library()
_CHART = _LIBRARY.charts[2]   # 03 星空漫游指北·困难


def _plan(*, locked: bool = True, conflict: bool = False, correction: float = 0.0,
          heard: tuple[bool, ...] = (True, True), chart: rc.Chart = _CHART, chart_round: int = 4,
          first: int = 0) -> RoundPlan:
    """A plan for ``chart_round`` of ``chart``, whose tracker round 0 played chart round ``first``."""
    return RoundPlan(
        chart=chart, chart_round=chart_round, tracker_round=chart_round - first, listen=100.0, bar=1.6,
        notes=[PlanNote(slot, cls, 100.0 + (slot + rc.SLOT_OFFSET) * 0.1, key, heard=h)
               for slot, cls, key, h in zip((0, 4), "XY", "AW", heard)],
        locked=locked, provisional=False, lead=12.0, misses=0, extras=0, candidates=1,
        conflict=conflict, correction=correction,
    )


def _rejection(reason: str) -> Rejection:
    return Rejection("03 星空漫游指北·困难 R05/13", (0.0, 4.0), reason, 1.2, 1, 0)


def _clean_audio_report() -> rr.RhythmSessionReport:
    """A session that played cleanly: a chart locked in its first round, ended on the chart."""
    report = rr.RhythmSessionReport(mode="audio", charts=True, end="chart_end", clock_start="whoosh")
    for round_no in range(1, 13):
        report.note_plan(round_no, _plan())
        report.note_press(0.002, 0.001)
    return report


def _event(report: rr.RhythmSessionReport, outcome: str = "completed", rounds: int = 12) -> dict[str, object] | None:
    return report.event(outcome=outcome, rounds=rounds, notes_played=24, avg_bar_sec=1.6, duration_s=48.0)


def _strings(value: object) -> list[str]:
    """Every string in ``value``: its dict keys and its values."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (k, *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


class TestReportFailures(unittest.TestCase):
    def test_a_clean_session_sends_nothing(self) -> None:
        report = _clean_audio_report()
        self.assertEqual(report.failures("completed", 12), [])
        self.assertIsNone(_event(report))

    def test_each_failure_is_named_on_its_own(self) -> None:
        def vision() -> rr.RhythmSessionReport:
            return rr.RhythmSessionReport(end="no_banner")

        def unplanned(r: rr.RhythmSessionReport) -> None:
            r.note_detected(_rejection("misses"))

        cases: list[tuple[str, Callable[[], rr.RhythmSessionReport], Callable[[rr.RhythmSessionReport], None],
                          str, int]] = [
            ("stopped", _clean_audio_report, lambda r: None, "stopped", 12),
            ("window_lost", _clean_audio_report, lambda r: None, "window_lost", 12),
            ("audio_fallback", vision, lambda r: setattr(r, "audio_fallback", "silent"), "completed", 12),
            ("phase_error", _clean_audio_report, lambda r: setattr(r, "phase_error", True), "completed", 12),
            ("capture_lost", _clean_audio_report, lambda r: r.note_audio_stats({"charts": True, "error": "capture"}),
             "completed", 12),
            ("no_rounds", vision, lambda r: None, "completed", 0),
            ("no_lock", lambda: rr.RhythmSessionReport(mode="audio", charts=True, end="chart_end"),
             lambda r: None, "completed", rr.NO_LOCK_ROUNDS),
            ("card_dropped", _clean_audio_report, lambda r: setattr(r, "card_dropped", True), "completed", 12),
            ("relock", _clean_audio_report, lambda r: r.note_plan(13, _plan(chart_round=5, first=1)), "completed", 13),
            ("unplanned_after_lock", _clean_audio_report, unplanned, "completed", 12),
            ("early_end", _clean_audio_report, lambda r: setattr(r, "end", "no_phase"), "completed", 12),
            ("empty_rounds", vision, lambda r: setattr(r, "empty_rounds", 1), "completed", 12),
            ("late_skips", _clean_audio_report, lambda r: setattr(r, "late_skips", 1), "completed", 12),
            ("tap_failed", _clean_audio_report, lambda r: setattr(r, "failed_taps", 2), "completed", 12),
            ("press_lag", _clean_audio_report, lambda r: r.note_press(rr.PRESS_LAG_MS / 1000.0 + 0.001, 0.001),
             "completed", 12),
            ("pattern_conflict", _clean_audio_report, lambda r: r.note_plan(13, _plan(conflict=True)),
             "completed", 13),
            ("dropped_plan", _clean_audio_report, lambda r: setattr(r, "dropped_plans", 1), "completed", 12),
            ("bar_fix", vision, lambda r: setattr(r, "bar_fixes", 1), "completed", 12),
            ("low_fps", vision, lambda r: r.fps.extend([rr.LOW_FPS - 4, rr.LOW_FPS - 2, rr.LOW_FPS + 10]),
             "completed", 12),
        ]
        for code, make, change, outcome, rounds in cases:
            with self.subTest(code=code):
                report = make()
                change(report)
                self.assertEqual(report.failures(outcome, rounds), [code])
                event = _event(report, outcome, rounds)
                assert event is not None
                self.assertEqual(event["failures"], [code])

    def test_a_session_that_got_to_the_charts_last_round_did_not_end_early(self) -> None:
        # Vision ends every session on the no-banner timeout: a session locked from round 1
        # that played the chart's last round sends nothing, also when that round was pressed
        # from its poses (its plan matched none of them: only that is reported).
        rounds = len(_CHART.rounds)
        for last_planned in (True, False):
            with self.subTest(last_planned=last_planned):
                report = rr.RhythmSessionReport(charts=True, card="chart", end="no_banner")
                for round_no in range(1, rounds + 1):
                    if round_no < rounds or last_planned:
                        report.note_plan(round_no, _plan(chart_round=round_no - 1))
                    else:
                        report.note_detected(_rejection("unmatched"))
                    report.note_press(0.002, 0.001)
                if last_planned:
                    self.assertIsNone(_event(report, rounds=rounds))
                else:
                    self.assertEqual(report.failures("completed", rounds), ["unplanned_after_lock"])
                self.assertEqual(report.chart_end_round, rounds)

    def test_a_session_that_ended_before_the_charts_last_round_ended_early(self) -> None:
        # Locked from session round 3, which played R07 (round 1 played R05): R13, the chart's
        # last round, comes in round 9.
        for end in ("no_banner", "no_phase"):
            with self.subTest(end=end):
                report = rr.RhythmSessionReport(charts=True, end=end)
                for round_no in range(3, 9):
                    report.note_plan(round_no, _plan(chart_round=round_no + 3, first=4))
                self.assertEqual(report.chart_end_round, 9)
                self.assertEqual(report.failures("completed", 8), ["early_end"])
                self.assertEqual(report.failures("completed", 9), [])

    def test_a_lock_that_gives_way_is_a_relock(self) -> None:
        # Locked on another difficulty of the song, its lock dropped (an unlocked plan), then
        # the chart playing locked: the event names that lock, when it began, and the relock.
        # A lock on other rounds of the same chart, or taken again after it was dropped,
        # counts as well; a lock that stays does not.
        other = _LIBRARY.charts[1]   # 02 星空漫游指北·普通
        cases: list[tuple[str, list[tuple[int, RoundPlan]], tuple[int, int, int]]] = [
            ("another chart", [(3, _plan(chart=other, chart_round=2)), (4, _plan(chart=other, chart_round=3)),
                               (5, _plan(chart_round=4, locked=False)), (6, _plan(chart_round=5))], (3, 6, 1)),
            ("other rounds", [(3, _plan(chart_round=2)), (4, _plan(chart_round=5, first=2))], (3, 4, 1)),
            ("taken again", [(3, _plan(chart_round=2)), (4, _plan(chart_round=3, locked=False)),
                             (5, _plan(chart_round=4)), (6, _plan(chart_round=5))], (3, 5, 1)),
            ("kept", [(2, _plan(chart_round=1, locked=False)), (3, _plan(chart_round=2)),
                      (4, _plan(chart_round=3))], (3, 3, 0)),
        ]
        for label, plans, (number, lock_round, relocks) in cases:
            with self.subTest(case=label):
                report = rr.RhythmSessionReport(mode="audio", charts=True, end="chart_end")
                for round_no, plan in plans:
                    report.note_plan(round_no, plan)
                self.assertEqual((report.locked_chart, report.lock_round, report.relocks),
                                 (number, lock_round, relocks))
                rounds = plans[-1][0]
                self.assertEqual(report.failures("completed", rounds), ["relock"] if relocks else [])
                if relocks:
                    event = _event(report, rounds=rounds)
                    assert event is not None
                    chart = event["chart"]
                    assert isinstance(chart, dict)
                    self.assertEqual((chart["locked"], chart["lock_round"], chart["relocks"]),
                                     (number, lock_round, relocks))

    def test_a_press_inside_the_lag_limit_is_no_failure(self) -> None:
        report = _clean_audio_report()
        report.note_press(rr.PRESS_LAG_MS / 1000.0 - 0.001, 0.001)
        report.note_press(-0.010, 0.001)   # early presses never count as lag
        self.assertEqual(report.failures("completed", 12), [])

    def test_a_first_press_sets_the_latest(self) -> None:
        report = rr.RhythmSessionReport()
        report.note_press(-0.004, 0.001)
        self.assertEqual(report.press_late_max, -0.004)
        report.note_press(-0.006, 0.001)
        self.assertEqual(report.press_late_max, -0.004)


class TestReportEvent(unittest.TestCase):
    def _failing_audio_report(self) -> rr.RhythmSessionReport:
        report = rr.RhythmSessionReport(mode="audio", entry="PLAY", charts=True, card="song", end="no_phase")
        report.clock_start = "countdown"
        report.count_in_beeps = 2
        report.banner_delay_ms = 41
        report.note_detected(_rejection("lead"))                   # round 1
        report.note_plan(2, _plan(locked=False, heard=(True, False)))
        report.note_plan(3, _plan(correction=-0.012))             # locks
        report.note_plan(4, _plan(correction=0.020, conflict=True))
        report.note_detected(_rejection("misses"))                 # round 5, after the lock
        report.note_press(0.003, 0.001)
        report.note_press(0.031, 0.002)
        report.late_skips = 1
        report.note_audio_stats({
            "charts": True, "source": "process", "error": None, "feed_ms_p50": 1.25, "feed_ms_p99": 6.5,
            "feed_ms_max": 31.0, "lag_ms_p99": 24.0, "lag_ms_max": 420.0, "lost_blocks": 3, "other": "x",
        })
        return report

    def test_the_event_of_a_failed_audio_session(self) -> None:
        event = _event(self._failing_audio_report(), rounds=5)
        self.assertEqual(event, {
            "failures": ["unplanned_after_lock", "early_end", "late_skips", "press_lag", "pattern_conflict"],
            "outcome": "completed",
            "end": "no_phase",
            "mode": "audio",
            "entry": "PLAY",
            "rounds": 5,
            "notes_played": 24,
            "avg_bar_sec": 1.6,
            "duration_s": 48.0,
            "card": "song",
            "clock": {"start": "countdown", "beeps": 2, "banner_ms": 41},
            "audio": {"source": "process", "feed_ms_p50": 1.25, "feed_ms_p99": 6.5, "feed_ms_max": 31.0,
                      "lag_ms_p99": 24.0, "lag_ms_max": 420.0, "lost_blocks": 3},
            "chart": {"planned": 3, "detected": 2, "filled": 1, "locked": 3, "lock_round": 3,
                      "max_correction_ms": 20.0, "rejected": {"lead": 1, "misses": 1},
                      "unplanned_after_lock": 1, "conflicts": 1},
            "press": {"late_skips": 1, "failed": 0, "late_ms_mean": 17.0, "late_ms_max": 31.0, "send_ms_mean": 1.5},
        })

    def test_the_event_of_a_failed_vision_session(self) -> None:
        report = rr.RhythmSessionReport(entry="LISTEN", audio_fallback="silent", end="no_banner")
        report.fps.extend([28.0, 31.0, 30.0])
        report.first_round_calibrated = True
        report.empty_rounds = 1
        event = _event(report, rounds=3)
        assert event is not None
        self.assertEqual(event["failures"], ["audio_fallback", "empty_rounds"])
        self.assertEqual(event["audio_fallback"], "silent")
        self.assertEqual(event["vision"], {"first_calib": True, "fps_min": 28.0, "fps_median": 30.0})
        self.assertEqual(event["empty_rounds"], 1)
        self.assertNotIn("chart", event)
        self.assertNotIn("clock", event)
        self.assertNotIn("audio", event)

    def test_the_event_holds_codes_and_numbers_only(self) -> None:
        # No song or chart name, key sequence, OCR text or anything about the player: every
        # string in the event is an ASCII code.
        report = self._failing_audio_report()
        report.card_dropped = True
        event = _event(report, rounds=5)
        for text in _strings(event):
            self.assertRegex(text, r"^[A-Za-z0-9_]+$")
        self.assertNotIn("AW", _strings(event))

    def test_the_largest_event_passes_the_telemetry_limits_unchanged(self) -> None:
        report = self._failing_audio_report()
        report.mode = "audio"
        report.audio_fallback = "error"
        report.phase_error = True
        report.card_dropped = True
        report.empty_rounds = report.bar_fixes = report.dropped_plans = report.failed_taps = 99
        for reason in ("lead", "misses", "extras", "unheard", "none", "unplaced"):
            report.note_detected(_rejection(reason))
        report.fps.extend([12.0] * 40)
        event = _event(report, outcome="window_lost", rounds=40)
        assert event is not None
        self.assertEqual(telemetry._sanitize_value(event), event)
        envelope = {"kind": "rhythm_session", "version": "v" + "9" * 31, "client": "c" * 64, "data": event}
        size = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.assertLess(size, telemetry.MAX_EVENT_BYTES // 2)


if __name__ == "__main__":
    unittest.main()
