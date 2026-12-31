"""Failure report of one rhythm-challenge session: the ``rhythm_session`` telemetry event.

``run_rhythm_session`` fills a :class:`RhythmSessionReport` while it runs and returns it in
its result. The resident loop sends it as the anonymous ``rhythm_session`` event
(``obsyc.agent.telemetry``: only with usage telemetry turned on, in release builds)
only for a session in which something went wrong, as ``failures`` names it: a session
that played cleanly sends nothing. At most ``EVENTS_PER_RUN`` go out per resident-assist
run, so a song that keeps failing cannot use up the day's events of other tasks.

The report holds what the automation did and why, as categories, counts and timings: what
ran the session and why audio did not, how its clock started, whether the song card was
read and kept, which library chart it ended locked on, when that lock began and how often
the lock changed, why rounds had no chart plan, presses skipped or sent late, how it ended.
It never holds audio, frames, OCR text, the keys of a round, or anything about the player
or the account.

Failure codes
-------------
- ``stopped``, ``window_lost``: the session's outcome (the assist stopped, the game
  window closed) when it is not ``completed``.
- ``audio_fallback``: audio recognition was on, but the session ran on vision
  (``audio_fallback`` says why: ``silent``, the game was muted; ``capture``, the capture
  is not running; ``error``, starting the audio session raised; ``unavailable``).
- ``phase_error``: the audio phase clock raised.
- ``capture_lost``: the game audio capture stopped during the session.
- ``no_rounds``: not one round was played.
- ``no_lock``: a chart library was there, but ``NO_LOCK_ROUNDS`` rounds or more locked no
  chart.
- ``card_dropped``: the song card's charts kept misfitting and were dropped.
- ``relock``: a locked chart gave way, and a chart locked again (another chart, the same
  chart on other rounds, or the same alignment once the lock had been dropped).
- ``unplanned_after_lock``: a round after the chart locked had no chart plan.
- ``early_end``: the session ended on silence (no phase, no banner) while a chart was
  locked, before the round that plays the locked chart's last round. Vision ends every
  session that way (only audio ends one at the chart's end), so a session that got to that
  round, planned or not, did not end early.
- ``empty_rounds``: a round had nothing to press.
- ``late_skips``: presses were skipped because their time had passed.
- ``tap_failed``: key presses could not be sent.
- ``press_lag``: a key-down came more than ``PRESS_LAG_MS`` after its plan.
- ``pattern_conflict``: confident notes contradicted the chart's same-key pattern.
- ``dropped_plan``: a chart plan stopped fitting once its evidence was complete.
- ``bar_fix``: a LISTEN-to-PLAY interval was off and replaced.
- ``low_fps``: vision sampled the host at under ``LOW_FPS`` frames per second.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from obsyc.agent.rhythm_chart_tracker import Rejection, RoundPlan

EVENTS_PER_RUN = 5
NO_LOCK_ROUNDS = 4
# A key-down this late moves a press off the middle of the PERFECT window.
PRESS_LAG_MS = 25.0
LOW_FPS = 24.0
# Keys of ``RhythmAudioSource.diagnostics`` that go into the event's "audio" group.
_AUDIO_STATS = (
    "source", "error", "feed_ms_p50", "feed_ms_p99", "feed_ms_max", "lag_ms_p99", "lag_ms_max", "lost_blocks",
)


@dataclass
class RhythmSessionReport:
    """What one session did and what went wrong (see the module docstring)."""

    mode: str = "vision"                  # what ran the session: "audio" or "vision"
    entry: str = "LISTEN"                 # the phase the session began in
    audio_fallback: str | None = None     # audio was on, vision ran: "silent", "capture", "error"
    end: str = ""                         # "chart_end", "no_phase", "no_banner", "stopped", "window_lost"
    # Audio mode: what started the phase clock ("whoosh", "countdown", "banner"), the
    # 3-2-1 beeps that started it, and how long after that start the first banner came.
    clock_start: str | None = None
    count_in_beeps: int | None = None
    banner_delay_ms: int | None = None
    phase_error: bool = False
    card: str = "none"                    # "chart", "song" (no level), "unknown" (not in the library), "none"
    card_dropped: bool = False
    charts: bool = False                  # a chart library was there to align to
    locked_chart: int | None = None       # the library number of the chart locked last
    lock_round: int | None = None         # the session round that lock began in
    relocks: int = 0                      # locks taken after the first (see ``relock``)
    # The session round that plays the locked chart's last round, by its latest plan.
    chart_end_round: int | None = None
    chart_rounds: int = 0                 # rounds pressed from a chart plan
    detected_rounds: int = 0              # rounds pressed from detected notes
    empty_rounds: int = 0                 # rounds with nothing to press
    rejections: Counter[str] = field(default_factory=Counter)   # why rounds had no plan
    unplanned_after_lock: int = 0
    dropped_plans: int = 0
    conflicts: int = 0                    # chart rounds whose confident notes broke the pattern
    filled_notes: int = 0                 # chart notes pressed without a detection
    max_correction_ms: float = 0.0        # largest grid correction of a locked plan
    late_skips: int = 0
    failed_taps: int = 0
    presses: int = 0
    press_late_sum: float = 0.0           # key-down minus plan, seconds
    press_late_max: float = 0.0
    send_sum: float = 0.0                 # time to send a key-down, seconds
    bar_fixes: int = 0
    fps: list[float] = field(default_factory=list)   # vision: samples per second of each round
    first_round_calibrated: bool = False
    audio_stats: dict[str, object] = field(default_factory=dict)
    # The lock as plans showed it, (chart number, chart round of tracker round 0), and
    # whether a plan since was not locked (the tracker dropped it).
    _lock: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _lock_lost: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------- recording
    def note_press(self, late: float, send: float) -> None:
        """A key-down came ``late`` after its plan (negative: early) and took ``send`` to send."""
        self.press_late_max = late if self.presses == 0 else max(self.press_late_max, late)
        self.presses += 1
        self.press_late_sum += late
        self.send_sum += send

    def note_plan(self, round_no: int, plan: RoundPlan) -> None:
        """Round ``round_no`` (1-based) is pressed from ``plan``.

        A locked plan on another chart or alignment than the lock before it, or after a plan
        that was not locked (the tracker locks for good: only a dropped lock unlocks its
        plans), is a lock of its own: ``locked_chart`` and ``lock_round`` follow it."""
        self.chart_rounds += 1
        if plan.locked:
            lock = (plan.chart.number, plan.chart_round - plan.tracker_round)
            if self._lock is None or lock != self._lock or self._lock_lost:
                if self._lock is not None:
                    self.relocks += 1
                self._lock = lock
                self._lock_lost = False
                self.lock_round = round_no
                self.locked_chart = plan.chart.number
            self.chart_end_round = round_no + len(plan.chart.rounds) - 1 - plan.chart_round
            self.max_correction_ms = max(self.max_correction_ms, abs(plan.correction) * 1000.0)
        elif self._lock is not None:
            self._lock_lost = True
        if plan.conflict:
            self.conflicts += 1
        self.filled_notes += sum(not n.heard for n in plan.notes)

    def note_detected(self, rejection: Rejection | None) -> None:
        """A round was pressed from its detected notes; ``rejection``: why it had no chart plan."""
        self.detected_rounds += 1
        if rejection is not None:
            self.rejections[rejection.reason] += 1
        if self.lock_round is not None:
            self.unplanned_after_lock += 1

    def note_audio_stats(self, stats: Mapping[str, object]) -> None:
        """``RhythmAudioSource.diagnostics`` at the end of an audio session."""
        self.charts = bool(stats.get("charts", self.charts))
        self.audio_stats = {k: stats[k] for k in _AUDIO_STATS if stats.get(k) is not None}

    # ---------------------------------------------------------------- report
    def failures(self, outcome: str, rounds: int) -> list[str]:
        """What went wrong (the module docstring's codes); empty for a clean session."""
        out: list[str] = []
        if outcome != "completed":
            out.append(outcome)
        if self.audio_fallback:
            out.append("audio_fallback")
        if self.phase_error:
            out.append("phase_error")
        if self.audio_stats.get("error") == "capture":
            out.append("capture_lost")
        if rounds == 0:
            out.append("no_rounds")
        if self.charts and rounds >= NO_LOCK_ROUNDS and self.lock_round is None:
            out.append("no_lock")
        if self.card_dropped:
            out.append("card_dropped")
        if self.relocks:
            out.append("relock")
        if self.unplanned_after_lock:
            out.append("unplanned_after_lock")
        if (
            self.chart_end_round is not None and rounds < self.chart_end_round
            and self.end in ("no_phase", "no_banner")
        ):
            out.append("early_end")
        if self.empty_rounds:
            out.append("empty_rounds")
        if self.late_skips:
            out.append("late_skips")
        if self.failed_taps:
            out.append("tap_failed")
        if self.presses and self.press_late_max * 1000.0 > PRESS_LAG_MS:
            out.append("press_lag")
        if self.conflicts:
            out.append("pattern_conflict")
        if self.dropped_plans:
            out.append("dropped_plan")
        if self.bar_fixes:
            out.append("bar_fix")
        if self.fps and statistics.median(self.fps) < LOW_FPS:
            out.append("low_fps")
        return out

    def event(
        self, *, outcome: str, rounds: int, notes_played: int, avg_bar_sec: float, duration_s: float,
    ) -> dict[str, object] | None:
        """The ``rhythm_session`` event payload, or None when nothing went wrong."""
        failures = self.failures(outcome, rounds)
        if not failures:
            return None
        payload: dict[str, object] = {
            "failures": failures,
            "outcome": outcome,
            "end": self.end,
            "mode": self.mode,
            "entry": self.entry,
            "rounds": rounds,
            "notes_played": notes_played,
            "avg_bar_sec": round(avg_bar_sec, 3),
            "duration_s": duration_s,
            "card": "dropped" if self.card_dropped else self.card,
        }
        if self.audio_fallback:
            payload["audio_fallback"] = self.audio_fallback
        if self.mode == "audio":
            clock = {"start": self.clock_start, "beeps": self.count_in_beeps, "banner_ms": self.banner_delay_ms}
            payload["clock"] = {k: v for k, v in clock.items() if v is not None}
            if self.audio_stats:
                payload["audio"] = dict(self.audio_stats)
        if self.charts:
            chart: dict[str, object] = {
                "planned": self.chart_rounds,
                "detected": self.detected_rounds,
                "filled": self.filled_notes,
            }
            if self.lock_round is not None:
                chart["locked"] = self.locked_chart
                chart["lock_round"] = self.lock_round
                chart["max_correction_ms"] = round(self.max_correction_ms, 1)
                if self.relocks:
                    chart["relocks"] = self.relocks
            if self.rejections:
                chart["rejected"] = dict(self.rejections)
            for key, value in (
                ("unplanned_after_lock", self.unplanned_after_lock),
                ("dropped_plans", self.dropped_plans),
                ("conflicts", self.conflicts),
            ):
                if value:
                    chart[key] = value
            payload["chart"] = chart
        press: dict[str, object] = {"late_skips": self.late_skips, "failed": self.failed_taps}
        if self.presses:
            press["late_ms_mean"] = round(self.press_late_sum / self.presses * 1000.0, 1)
            press["late_ms_max"] = round(self.press_late_max * 1000.0, 1)
            press["send_ms_mean"] = round(self.send_sum / self.presses * 1000.0, 1)
        payload["press"] = press
        if self.empty_rounds:
            payload["empty_rounds"] = self.empty_rounds
        if self.bar_fixes:
            payload["bar_fixes"] = self.bar_fixes
        if self.mode == "vision":
            vision: dict[str, object] = {"first_calib": self.first_round_calibrated}
            if self.fps:
                vision["fps_min"] = round(min(self.fps), 1)
                vision["fps_median"] = round(statistics.median(self.fps), 1)
            payload["vision"] = vision
        return payload
