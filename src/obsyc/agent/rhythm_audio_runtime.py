"""Rhythm-challenge audio runtime on the shared game audio capture.

``obsyc.agent.game_audio.GameAudioCapture`` records the game (process loopback of
the game window's process, or the default playback device when that is not
available) as 20 ms mono blocks at 48 kHz. This module feeds those blocks to
:class:`RhythmAudioDetector` and turns its detections into a beat clock and
per-round charts.

Threading model
---------------
- ``RhythmAudioRuntime`` owns one ``GameAudioCapture`` for the whole assist run.
  For each rhythm session it resets the detector and starts a feed thread whose
  cursor first replays the capture history (so the listen-bar whoosh that sounded
  just before the banner is not lost) and then follows live blocks.

- The feed thread and the session share the detector under one lock: the session
  reads the pooled key scores (``chart_round``, ``chart_keys``) between two blocks. The
  feed thread holds it for one detector block at a time and runs the HPSS review of
  weak candidates outside it, so a read waits at most one block.

- Between sessions the resident loop listens for the song card's sound through a
  cursor of its own (``song_card_cue``), which catches up on the capture's history
  after each session.

Block times ``t`` are ``time.perf_counter()`` stamps from the audio engine, and the
detector derives every whoosh and note time from them. The session runs on the same
clock, so ``clock_offset`` is 0 and the phase clock starts at the whoosh of the bar the
session's first banner showed; how late the session saw that banner only goes to the
log (``banner_delay``). When the music masks that whoosh, the first session of a song
the card named starts from the song's 3-2-1 count-in when it is heard
(``count_in_start``); otherwise the banner itself starts the clock (corrected by
``BANNER_LAG_SEC``) and the chart tracker places the round grid from the next whooshes
once two agree, and until then from the notes: on the charts the song card named, when
it was read. A banner seen late can let a cue-shaped sound or the wrong count start the
clock a whole step off; on the charts the card named, the opening notes then move the
grid by whole sixteenths. Audio that the capture
lost (a gap or blocks the cursor missed) is fed to the detector as silence, up to the
2 s the detector looks back, so detections right after it still get the right times.

Charts
------
A :class:`ChartTracker` over the pre-encoded chart library follows the song.
``chart_round`` asks it for the round the session just heard, and it drives the phase
clock: the library bar as soon as a count-in or the rounds leave one tempo (a
whoosh-spacing estimate within 2.5 % of a library tempo is put on it), that tempo's
round grid once the tracker has placed it, and the fitted grid of the locked chart
after that. Once the locked chart's last PLAY bar is
over, ``banner_phase`` returns ``"END"``. Without the library (or for a song it does
not know), the session replays the detected notes as before.

Ending
------
``banner_phase`` gives no phase, so the session ends on its no-banner timeout, when the
capture fails or the feed thread ends, after a long stretch with no note heard (counted
from the phase clock's start before the first note), and, once a chart is locked, after
``LOCKED_UNHEARD_ROUNDS`` of its rounds in a row with none of their notes heard. A capture
that recorded no sound before the banner (a muted game) runs the session on vision:
``begin_session`` gives False.

Tunables
--------
- ``PREROLL_SEC = 2.6``: audio replayed into the detector at ``begin_session`` so a
  whoosh that fired just before the visual banner is not lost. On a PLAY banner it goes
  back to ``PLAY_WHOOSH_MAX_BAR`` (and a scan window) before the banner instead, for the
  whoosh of its LISTEN bar (``_preroll_since``).
- ``COUNTDOWN_WINDOW_SEC = 6.0``: audio searched for the 3-2-1 count-in. The capture
  keeps 6 s of history by default, which covers both.

Usage::

    from obsyc.agent.rhythm_audio_runtime import RhythmAudioRuntime

    rt = RhythmAudioRuntime(pid)       # loads resource/audio/rhythm templates
    if rt.start():                     # opens the game's audio (pid None: playback device)
        rt.begin_session(banner_ts, "LISTEN")   # reset detector + replay pre-roll
        phase = rt.banner_phase(now)   # "LISTEN" / "PLAY" / "END" / None
        plan = rt.chart_round(listen_start, bar)   # None: replay the detections
        notes = rt.notes_for_session(listen_start, bar)
        rt.end_session()
    rt.stop()
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
import logging
import math
from pathlib import Path
import threading
import time
from typing import NamedTuple

import numpy as np

from obsyc.agent.game_audio import AudioBlock, AudioReader, GameAudioCapture
from obsyc.agent.rhythm_audio import (
    BEAT_SUBDIVISIONS,
    DEFAULT_BAR,
    DEFAULT_TEMPLATE_DIR,
    HOP,
    HPSS_WIN,
    SR,
    WINDOW_LEN,
    Note,
    RhythmAudioDetector,
    beat_from_countdown,
    countdown_beeps,
    snap_note_to_beat,
    snap_note_to_grid,
)
from obsyc.agent.rhythm_chart_tracker import ChartTracker, Rejection, RoundPlan
from obsyc.agent.rhythm_charts import (
    Chart,
    ChartLibrary,
    count_in_beats,
    load_library,
    opening_banner_beat,
)
from obsyc.agent.rhythm_dsp import Signal
from obsyc.agent.rhythm_song_card import SONG_START_SEC, SongCard, SongCardCue

_LOG = logging.getLogger(__name__)

PREROLL_SEC = 2.6
COUNTDOWN_WINDOW_SEC = 6.0
# The session's first banner frame is seen about this long after its bar began on the
# audio clock. The resident loop sees the banner up to its 0.1 s cadence after it shows,
# but the game's sound reaches the loopback about 0.1 s after the frame that shows it:
# -57, -41, +7 and +24 ms measured live (four sessions, two songs).
BANNER_LAG_SEC = -0.02
# A whoosh in this window around the LISTEN start the banner gives starts the phase
# clock, valid or not: waiting for a note of its bar would hold the start for up to a
# bar. The banner can be seen late (0.39 s once live); the whoosh comes at most a few
# tens of ms after it. On a known chart the opening notes still check a start that came
# from a cue-shaped sound (``ChartTracker``'s start check): the slow songs sound one half
# a beat after their masked first whoosh.
BANNER_WHOOSH_EARLY = 0.5
BANNER_WHOOSH_LATE = 0.15
# A PLAY banner: its LISTEN bar began one (unknown) bar earlier.
PLAY_WHOOSH_MIN_BAR = 1.5
PLAY_WHOOSH_MAX_BAR = 4.0
# Without such a whoosh this long after the banner's bar began, the banner starts the
# phase clock.
BANNER_START_WAIT_SEC = 0.6
# In the first session of a song the card named, its 3-2-1 count-in starts the clock
# instead when heard (``count_in_start``). The music can keep those beeps well under
# ``COUNTDOWN_THR`` (0.32-0.51 live), so they count from ``COUNT_IN_THR`` once the
# song's beat leaves no doubt: ``COUNT_IN_MIN_BEEPS`` beeps within ``COUNT_IN_TOL`` of
# their counts, and the LISTEN start they give in the banner's whoosh window (which only
# picks the count). A beep is found ``COUNT_IN_LAG_SEC`` after its count, as seen from
# the whoosh.
COUNT_IN_THR = 0.35
COUNT_IN_MIN_BEEPS = 2
COUNT_IN_TOL = 0.03
COUNT_IN_LAG_SEC = 0.014
# ``banner_phase`` says "END" this long after the locked chart's last PLAY bar.
SONG_END_GRACE_SEC = 0.1
# Once a chart is locked, this many of its rounds in a row with none of their notes heard
# end the session (``ChartTracker.unheard_rounds``): the player left the challenge, or
# its sound is gone, and the chart must not go on pressing A/W/D.
LOCKED_UNHEARD_ROUNDS = 2
# ``begin_session`` gives False (the session runs on vision) when the capture's last
# ``COUNTDOWN_WINDOW_SEC`` hold at least ``SILENT_CHECK_MIN_SEC`` of audio and none of it
# reaches ``SILENT_PEAK``: the game is muted (process loopback hands out exact zeros for
# a silent process) or plays on another device. A song is audible before its banners.
SILENT_CHECK_MIN_SEC = 2.0
SILENT_PEAK = 1e-5
# How long one cursor read waits, so the feed thread notices a stop within 50 ms.
_READ_TIMEOUT = 0.05
# Lost audio is replaced by silence up to the detector's longest look back, the HPSS
# review of the last HPSS_WIN (the correlation window is shorter): anything older
# never reaches a detection.
_FILL_BLOCKS = math.ceil(HPSS_WIN * SR / HOP)
_SILENCE = np.zeros(HOP, dtype=np.float64)
_SILENCE.setflags(write=False)
# ``diagnostics`` keeps the feed timings of this many recent blocks (about 160 s: a song).
_STATS_BLOCKS = 8192
# The synthetic banner keeps running on the beat clock when whoosh detection drops
# out (music masking); only a long stretch without any detected note ends it. The
# in-song gap between the last note of one LISTEN bar and the first note of the
# next can reach ~2.1 bars, so leave a full bar of headroom.
PHASE_END_SILENCE_BARS = 3.0
# Until a chart is locked, note silence ends no session younger than this (as long as
# the session waits for its first phase): the first rounds can be a few notes the music
# masks, also on a grid placed at once (a whoosh start on a tempo the song card gave).
START_SILENCE_GRACE_SEC = 20.0
# Whooshes mark LISTEN starts two bars apart. Adjacent valid whooshes in this range
# give the real song tempo (the 3-2-1 count-in is only a two-gap estimate).
WHOOSH_TEMPO_MIN_GAP = 3.0
WHOOSH_TEMPO_MAX_GAP = 6.5
# A valid whoosh re-anchors the session phase only if it lands this close to the
# LISTEN start predicted by the running beat clock; this rejects cue-shaped noise.
PHASE_ANCHOR_TOL = 0.3
# Tempo fitting: each newly validated whoosh blends its implied beat into the running
# estimate with a weight that starts at 0.3 and falls to 0.01 by the last bar.
# The song length is ~17 rounds x 2 bars = 34 bars; the cubic ease keeps early cues
# decisive (correcting a biased 3-2-1 count-in) and late cues to noise damping.
TEMPO_WEIGHT_START = 0.3
TEMPO_WEIGHT_MIN = 0.01
TEMPO_WEIGHT_DECAY_BARS = 34.0


def count_in_start(beeps: Sequence[tuple[float, float]], counts: Sequence[float], beat: float,
                   near: float) -> tuple[float, int] | None:
    """The first whoosh's time a count-in gives, and how many beeps gave it.

    ``beeps`` are ``(time, score)`` candidates (``countdown_beeps``), ``counts`` the
    song's count-in in beats of ``beat`` seconds from the whoosh (``count_in_beats``).
    Every beep on every count proposes a start in the banner's whoosh window around
    ``near`` (``BANNER_WHOOSH_EARLY`` before it to ``BANNER_WHOOSH_LATE`` after); the start
    the most beeps fit within ``COUNT_IN_TOL`` (then the louder ones, then the one nearer
    ``near``) wins, averaged over them. None below ``COUNT_IN_MIN_BEEPS`` beeps. A banner
    seen late leaves two counts in the window: all three beeps pick the start, two (the
    same beeps one count apart) leave it to the nearer one, which the opening notes of a
    known chart check (``ChartTracker``'s start check).
    """
    best: tuple[tuple[int, float, float], float] | None = None
    for t, _ in beeps:
        for count in counts:
            start = t - COUNT_IN_LAG_SEC - count * beat
            if not -BANNER_WHOOSH_EARLY <= start - near <= BANNER_WHOOSH_LATE:
                continue
            fits: list[tuple[float, float]] = []    # start each count's beep gives, score
            for c in counts:
                expect = start + c * beat + COUNT_IN_LAG_SEC
                near_beeps = [(abs(u - expect), u, s) for u, s in beeps if abs(u - expect) <= COUNT_IN_TOL]
                if near_beeps:
                    _, u, s = min(near_beeps)
                    fits.append((u - COUNT_IN_LAG_SEC - c * beat, s))
            if len(fits) < COUNT_IN_MIN_BEEPS:
                continue
            fitted = sum(x for x, _ in fits) / len(fits)
            rank = (len(fits), round(sum(s for _, s in fits), 6), -abs(fitted - near))
            if best is None or rank > best[0]:
                best = (rank, fitted)
    return (best[1], best[0][0]) if best is not None else None


def _quantile(ordered: list[float], q: float) -> float:
    """The ``q`` quantile (nearest rank) of the non-empty sorted ``ordered``."""
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _silent(blocks: list[AudioBlock]) -> bool:
    """Whether ``blocks`` hold at least ``SILENT_CHECK_MIN_SEC`` of audio, none of it
    reaching ``SILENT_PEAK``."""
    if len(blocks) * HOP < SILENT_CHECK_MIN_SEC * SR:
        return False
    return all(float(np.max(np.abs(block.samples))) < SILENT_PEAK for block in blocks)


def _join(blocks: list[AudioBlock]) -> tuple[float, Signal]:
    """Samples of ``blocks`` on one timeline, with silence where audio is missing.

    Returns the time of the first sample and the samples. ``position`` advances by the
    missing time across a gap, so the result spans the same time as the blocks.
    """
    first = blocks[0]
    out = np.zeros(blocks[-1].position + HOP - first.position, dtype=np.float64)
    for block in blocks:
        at = block.position - first.position
        out[at:at + HOP] = block.samples
    return first.t, out


class _Heard(NamedTuple):
    """The detector's notes and whooshes at one moment (``RhythmAudioRuntime._heard``)."""

    notes: list[Note]
    whooshes: list[float]


class RhythmAudioRuntime:
    """Game audio capture + streaming detector, scoped to one resident-assist run.

    ``process_id`` is the game process (``None`` records the default playback device);
    ``capture`` replaces the capture the runtime would create, for tests. ``charts`` is
    the chart library (default: the one shipped in ``resource/audio/rhythm``); when it
    cannot be read, ``tracker`` is None and sessions replay the detected notes.
    """

    def __init__(self, process_id: int | None = None, *, template_dir: Path | str | None = None,
                 bar: float = DEFAULT_BAR, capture: GameAudioCapture | None = None,
                 charts: ChartLibrary | None = None) -> None:
        self.capture = capture if capture is not None else GameAudioCapture(process_id)
        self.detector = RhythmAudioDetector(template_dir=template_dir or DEFAULT_TEMPLATE_DIR, bar=bar)
        self.bar = float(bar)
        self.tracker: ChartTracker | None = None
        try:
            self.tracker = ChartTracker(charts if charts is not None else load_library())
        except Exception:
            _LOG.warning("rhythm chart library unavailable; sessions replay detected notes", exc_info=True)
        self._card_cue: SongCardCue | None = None
        try:
            self._card_cue = SongCardCue.load(self.detector.template_dir)
        except Exception:
            _LOG.warning("song card sound template unreadable; cards are read from frames only", exc_info=True)
        # The resident loop's cursor for ``song_card_cue``.
        self._cue_reader: AudioReader | None = None
        # Held by the feed thread around each detector block and while it adds reviewed
        # notes, and by the session while it reads what the detector heard: its notes,
        # whooshes (``_heard``) and key scores.
        self._lock = threading.Lock()
        self._feed_thread: threading.Thread | None = None
        # The session's cursor; closing it ends that session's feed thread.
        self._reader: AudioReader | None = None
        # Position the next fed block should start at, to find lost audio.
        self._next_position: int | None = None
        self._active = False
        self._anchor_whoosh: float | None = None
        self._anchor_round = 0
        self.beat_period: float | None = None
        self.beat_zero: float | None = None
        self._beats_per_bar: int | None = None
        self._tempo_last_whoosh: float | None = None
        self._tempo_intervals = 0
        self.initial_ts: float | None = None
        self.initial_phase = "LISTEN"
        self._clock_offset: float | None = None
        self._phase_origin: float | None = None
        self._phase_source: str | None = None
        self._banner_delay: float | None = None
        # The count-in (counts in beats, beat) of the song the card named, for the first
        # session after the card; the beeps that started the clock.
        self._count_in: tuple[tuple[float, ...], float] | None = None
        self._count_in_beeps: int | None = None
        # How long after its bar began that session's first banner shows (the slow songs':
        # half a beat, ``opening_banner_beat``).
        self._opening_lag = 0.0
        # Why the last ``begin_session`` gave False while the capture runs.
        self._session_error: str | None = None
        # The session's feed statistics (``diagnostics``): ms to feed each recent block, ms
        # after its audio each recent block was fed, and blocks lost. The feed thread writes
        # them, the session reads them: both hold ``_stats_lock``.
        self._stats_lock = threading.Lock()
        self._feed_ms: deque[float] = deque(maxlen=_STATS_BLOCKS)
        self._lag_ms: deque[float] = deque(maxlen=_STATS_BLOCKS)
        self._lost_blocks = 0
        # Capture time the session began at: earlier (pre-roll) blocks have no lag.
        self._fed_since = 0.0

    # ---------------------------------------------------------------- public
    @property
    def error(self) -> str | None:
        """Why the last ``begin_session`` gave False (the game was silent), else why the
        capture failed; None when nothing went wrong."""
        return self._session_error or self.capture.error

    @property
    def clock_offset(self) -> float | None:
        """Session clock minus audio clock: 0.0 once ``banner_phase`` has started the
        phase clock (both are ``time.perf_counter()``), ``None`` before."""
        return self._clock_offset

    @property
    def banner_delay(self) -> float | None:
        """How long after the whoosh (or the count-in's LISTEN start) that started the
        phase clock the session's first banner frame came, for logs; ``None`` until one has
        started the clock, or without ``initial_ts``."""
        return self._banner_delay

    @property
    def phase_source(self) -> str | None:
        """What started the phase clock: ``"whoosh"``, ``"countdown"`` (its whoosh was
        masked; the 3-2-1 of the song the card named gave the start), ``"banner"`` (the
        chart tracker places the grid from the notes), None before."""
        return self._phase_source

    @property
    def count_in_beeps(self) -> int | None:
        """How many 3-2-1 beeps started the phase clock (``phase_source`` "countdown")."""
        return self._count_in_beeps

    @property
    def bar_period(self) -> float | None:
        """The session's bar (``_session_bar`` of the whoosh-fitted beat clock), if known."""
        return self._session_bar(self._beat_bar())

    @property
    def chart_rejection(self) -> Rejection | None:
        """Why the last ``chart_round`` gave no plan (None: it gave one, or no library)."""
        return self.tracker.rejection if self.tracker is not None else None

    @property
    def known_charts(self) -> tuple[Chart, ...]:
        """The charts the session's song card named, while the tracker still trusts them."""
        return self.tracker.known if self.tracker is not None else ()

    @property
    def last_note_at(self) -> float | None:
        """Session-clock time of the newest detected note, None before the first."""
        with self._lock:
            recent = self.detector.notes[-8:]   # weak notes resolve a little out of order
        if not recent:
            return None
        return max(note.t for note in recent) + (self._clock_offset or 0.0)

    @property
    def available(self) -> bool:
        return self.capture.running

    def diagnostics(self) -> dict[str, object]:
        """Anonymous numbers about the session for its failure report (``rhythm_report``).

        ``charts``: a chart library is there. ``source``: the capture's (``"process"`` or
        ``"system"``). ``error``: ``"capture"`` while the capture is not running (it failed,
        or stopped during the session), else ``"silent"`` when the last ``begin_session`` gave
        False on a muted game; None otherwise. ``feed_ms_*``: how long feeding one block to the
        detector took; ``lag_ms_*``: how long after its audio a block of the session (not of
        the pre-roll) was fed, the detector falling behind (the max includes catching up
        with the pre-roll), each over the session's last ``_STATS_BLOCKS`` blocks;
        ``lost_blocks``: blocks of audio the capture lost.
        """
        with self._stats_lock:
            feeds = sorted(self._feed_ms)
            lags = sorted(self._lag_ms)
            lost = self._lost_blocks
        if not self.available:
            error: str | None = "capture"
        elif self._session_error is not None:
            error = "silent"
        else:
            error = None
        out: dict[str, object] = {
            "charts": self.tracker is not None,
            "source": self.capture.source,
            "error": error,
            "lost_blocks": lost,
        }
        if feeds:
            out["feed_ms_p50"] = round(_quantile(feeds, 0.50), 2)
            out["feed_ms_p99"] = round(_quantile(feeds, 0.99), 2)
            out["feed_ms_max"] = round(feeds[-1], 2)
        if lags:
            out["lag_ms_p99"] = round(_quantile(lags, 0.99), 1)
            out["lag_ms_max"] = round(lags[-1], 1)
        return out

    def start(self, stopped: Callable[[], bool] = lambda: False) -> bool:
        """Open the game audio; ``stopped`` is polled while it opens (see ``GameAudioCapture``)."""
        return self.capture.start(stopped=stopped)

    def stop(self) -> None:
        self.end_session()
        if self._cue_reader is not None:
            self._cue_reader.close()
            self._cue_reader = None
        self.capture.stop()

    def song_card_cue(self) -> float | None:
        """When a song card appeared (session clock), if its sound was heard since the
        last call (``SongCardCue``); None otherwise, or without the sound's template.

        For the resident loop between sessions: it never waits, and its cursor is not
        the session's.
        """
        cue = self._card_cue
        if cue is None or not self.available:
            return None
        if self._cue_reader is None or self._cue_reader.closed:
            self._cue_reader = self.capture.reader()
        found = None
        for block in self._cue_reader.read(timeout=0.0):
            t = cue.feed(block)
            if t is not None:
                found = t
        return found

    def begin_session(self, initial_ts: float | None = None, initial_phase: str = "LISTEN",
                      song: SongCard | None = None) -> bool:
        """Reset the detector and start feeding it; ``False`` if capture is unavailable.

        ``initial_ts`` is the session-clock time of the first banner frame and
        ``initial_phase`` its phase: the phase clock starts at the whoosh of that bar, or
        from the banner when the whoosh is masked (see ``banner_phase``). Without
        ``initial_ts`` the first valid whoosh starts it. ``song`` is the song card read
        before the song: the chart tracker then follows only the charts it names, from
        their first round when this is the card's first session and it begins within
        ``SONG_START_SEC`` of the card (``ChartTracker.know``); such a session that begins
        on LISTEN can also start from the song's 3-2-1 count-in (``count_in_start``), and
        its banner frames a bar that began ``opening_banner_beat`` earlier (half a beat for
        the slow songs).

        ``False`` also when the capture recorded no sound before the banner (``_silent``:
        a muted game); ``error`` then says so, and the session runs on vision.
        """
        if not self.available:
            return False
        self.end_session()
        self._session_error = None
        now = time.perf_counter()  # the capture's clock
        with self._stats_lock:
            self._feed_ms.clear()
            self._lag_ms.clear()
            self._lost_blocks = 0
            self._fed_since = now
        count_blocks = self.capture.blocks_since(now - COUNTDOWN_WINDOW_SEC)
        if _silent(count_blocks):
            self._session_error = f"开局前 {COUNTDOWN_WINDOW_SEC:g} 秒没有录到游戏声音，游戏可能被静音"
            return False
        with self._lock:
            self.detector.reset()
        if self.tracker is not None:
            self.tracker.reset()
        self._anchor_whoosh = None
        self._anchor_round = 0
        self.beat_period = None
        self.beat_zero = None
        self._beats_per_bar = None
        self._tempo_last_whoosh = None
        self._tempo_intervals = 0
        self.initial_ts = initial_ts
        self.initial_phase = initial_phase
        self._clock_offset = None
        self._phase_origin = None
        self._phase_source = None
        self._banner_delay = None
        self._count_in = None
        self._count_in_beeps = None
        self._opening_lag = 0.0
        if count_blocks:
            count_t, count_audio = _join(count_blocks)
            found = beat_from_countdown(count_audio, self.detector.template_dir)
            if found is not None:
                self.beat_zero = count_t + found[0]
                self.beat_period = found[1]
                if self.tracker is not None:
                    self.tracker.note_countdown(found[1])
                    # The slow songs count half beats: their bar is 8 beeps, not 4.
                    self._beats_per_bar = self.tracker.countdown_counts(found[1])
        if song is not None and self.tracker is not None:
            # Also on a PLAY banner (its LISTEN banner missed): a whoosh start keeps that
            # round as tracker round 0, a banner start moves the prior to the next one
            # (``ChartTracker.begin``).
            from_start = (song.opening and initial_ts is not None
                          and 0.0 <= initial_ts - song.seen_at <= SONG_START_SEC)
            known = self.tracker.know(song.numbers, from_start=from_start)
            bar = self.tracker.tempo()
            if known and from_start and bar and initial_phase == "LISTEN":
                name = self.tracker.known[0].song
                counts = count_in_beats([c for c in self.tracker.library.charts if c.song == name])
                if counts:
                    self._count_in = (counts, bar / 4.0)
                    self._opening_lag = opening_banner_beat(counts) * bar / 4.0
        self._active = True
        self._next_position = None
        self._reader = self.capture.reader(since=self._preroll_since(now))
        self._feed_thread = threading.Thread(
            target=self._feed_loop,
            args=(self._reader,),
            name="rhythm-feed",
            daemon=True,
        )
        self._feed_thread.start()
        return True

    def _preroll_since(self, now: float) -> float:
        """Capture time the session's reader starts at: ``PREROLL_SEC`` before ``now``, and
        on a PLAY banner early enough for the whoosh of its LISTEN bar, which began up to
        ``PLAY_WHOOSH_MAX_BAR`` before it (``_start_clock``), plus the detector's scan window
        (one clock: the banner's time is a capture time)."""
        since = now - PREROLL_SEC
        if self.initial_phase == "PLAY" and self.initial_ts is not None:
            shown = self.initial_ts - BANNER_LAG_SEC
            since = min(since, shown - PLAY_WHOOSH_MAX_BAR - WINDOW_LEN / SR)
        return since

    def end_session(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._reader is not None:
            self._reader.close()  # ends the feed thread and wakes it at once
            self._reader = None
        if self._feed_thread is not None:
            self._feed_thread.join(timeout=2.0)
            self._feed_thread = None

    def round_notes(self, expected_listen: float, round_index: int,
                    tol: float = 1.5, bar: float | None = None) -> tuple[float, list[Note]]:
        """Notes for the LISTEN bar of ``round_index``.

        Returns ``(whoosh_time, notes)``; ``(0.0, [])`` means the audio has no anchor
        yet and the caller should leave this round without a chart.

        Whoosh recall is not reliable on every song (some cues are masked by the music),
        so a detected whoosh is only used when it lands within ``tol`` of the visual
        LISTEN start. If it is missing, the round start is extrapolated from the last
        anchored whoosh and the visually measured bar. The detector emits note
        candidates continuously; this method selects the ones inside the round window.
        """
        bar = (self._beat_bar() or float(self.detector.bar)) if bar is None else float(bar)
        whooshes = self._heard().whooshes
        if whooshes and abs(whooshes[-1] - expected_listen) <= tol:
            self._anchor_whoosh = whooshes[-1]
            self._anchor_round = round_index
            return self._anchor_whoosh, self.notes_for_whoosh(self._anchor_whoosh, bar=bar)
        if self._anchor_whoosh is None:
            return 0.0, []
        expected = self._anchor_whoosh + (round_index - self._anchor_round) * 2.0 * bar
        return expected, self.notes_for_whoosh(expected, bar=bar)

    def notes_for_window(self, start: float, bar: float) -> list[Note]:
        """Notes inside ``[start, start + bar)``, snapped to the beat grid."""
        heard = self._heard()
        self._refresh_beat(bar, heard, start=start)
        best: dict[int, Note] = {}
        for note in heard.notes:
            if not (start - 0.10 <= note.t < start + bar - 0.02):
                continue
            if self.beat_period is not None and self.beat_zero is not None:
                snapped = snap_note_to_beat(note, self.beat_zero, self.beat_period)
                step = self.beat_period / BEAT_SUBDIVISIONS
                index = int(round((snapped.t - self.beat_zero) / step))
            else:
                snapped = snap_note_to_grid(note, start, bar)
                step = bar / 16.0
                downbeat = start + bar / 4.0
                index = int(round((snapped.t - downbeat) / step))
            if not (start <= snapped.t < start + bar):
                continue
            if index not in best or snapped.score > best[index].score:
                best[index] = snapped
        return [best[index] for index in sorted(best)]

    def notes_for_session(self, start: float, bar: float) -> list[Note]:
        """Notes for the LISTEN bar the session saw start at ``start`` (session clock).

        ``start`` is when the session noticed the bar (the banner frame in round 1, a
        phase poll later), a little after it began, so the window starts at the phase
        clock's LISTEN start nearest to it and a note on the first beat stays in the
        chart. The window uses the bar derived from whoosh spacing rather than the
        synthetic bar passed by the session; ``_refresh_beat`` anchors the grid to the
        whoosh nearest the window start.
        """
        if self._clock_offset is None:
            return []
        valid = self._valid_whooshes(bar, self._heard())
        audio_bar = self._update_tempo(valid)
        if audio_bar is None:
            audio_bar = self._beat_bar() or (
                float(self.detector.bar) if self.detector.bar else bar
            )
        audio_bar = self._session_bar(audio_bar) or audio_bar
        start_audio = self._listen_start(start - self._clock_offset, audio_bar)
        return self.notes_for_window(start_audio, audio_bar)

    def chart_round(self, start: float, bar: float) -> RoundPlan | None:
        """The chart plan for the LISTEN bar the session saw start at ``start`` (session clock).

        ``start`` goes to the phase clock's nearest LISTEN start, and the tracker picks the
        round on its own grid. None without a chart library, before the phase clock runs,
        or when no chart round fits the bar clearly: the session then replays the
        detected notes.
        """
        tracker = self.tracker
        offset = self._clock_offset
        if tracker is None or offset is None:
            return None
        hint = self._beat_bar() or (float(self.detector.bar) if self.detector.bar else bar)
        listen = self._listen_start(start - offset, self._session_bar(hint) or hint)
        with self._lock:
            return tracker.evaluate(
                listen, self.detector.evidence, list(self.detector.notes), list(self.detector.whooshes)
            )

    def chart_keys(self, plan: RoundPlan) -> RoundPlan:
        """Choose ``plan``'s keys again from the key scores heard so far (``ChartTracker.keys``)."""
        if self.tracker is None:
            return plan
        with self._lock:
            return self.tracker.keys(plan, self.detector.evidence)

    def _session_bar(self, estimate: float | None) -> float | None:
        """The bar the session runs on: the chart tracker's tempo once it knows one, else
        ``estimate`` put on the library tempo within 2.5 % of it (as is when none is)."""
        tracker = self.tracker
        if tracker is None:
            return estimate
        tempo = tracker.tempo()
        if tempo is not None:
            return tempo
        snapped = tracker.snap_tempo(estimate)
        return snapped if snapped is not None else estimate

    def _listen_start(self, t: float, bar: float) -> float:
        """The phase clock's LISTEN start nearest to ``t`` (``t`` itself before it runs)."""
        origin = self._phase_origin
        if origin is None or bar <= 0.0:
            return t
        return origin + 2.0 * bar * round((t - origin) / (2.0 * bar))

    def notes_for_whoosh(self, whoosh: float, bar: float | None = None) -> list[Note]:
        """Notes belonging to ``whoosh``'s LISTEN bar, snapped to the beat grid.

        With a 3-2-1 beat clock, notes snap to the global beat subdivisions; without
        one, the round's 4/4 bar grid is the fallback. ``bar`` should be the visually
        measured LISTEN duration for the current round.
        """
        if bar is None:
            hint = self._beat_bar() or float(self.detector.bar)
            audio_bar = self._update_tempo(self._valid_whooshes(hint, self._heard()))
            bar = audio_bar or hint
        else:
            bar = float(bar)
        return self.notes_for_window(whoosh, bar)

    def _heard(self) -> _Heard:
        """The detector's notes and whooshes, copied together under the lock the feed
        thread adds to them under (within a session they only grow)."""
        with self._lock:
            return _Heard(list(self.detector.notes), list(self.detector.whooshes))

    @staticmethod
    def _valid_whooshes(bar: float, heard: _Heard) -> list[float]:
        """Whooshes that actually have detected notes in their LISTEN bar.

        A whoosh-shaped false positive in the music would otherwise create an empty
        round and shift the synthetic LISTEN/PLAY phase.
        """
        return [w for w in heard.whooshes
                if any(w - 0.05 <= note.t < w + bar - 0.02 for note in heard.notes)]

    def _beat_bar(self) -> float | None:
        """Bar duration implied by the current beat clock, if one exists."""
        if self.beat_period is not None:
            return self.beat_period * (self._beats_per_bar or 4)
        return None

    @staticmethod
    def _tempo_weight(bars_elapsed: float) -> float:
        """Weight of a new whoosh observation at ``bars_elapsed`` bars into the song.

        0.3 at the start, easing (1 - s^3) down to 0.01 at ~34 bars (17 rounds).
        """
        s = min(1.0, max(0.0, bars_elapsed / TEMPO_WEIGHT_DECAY_BARS))
        return TEMPO_WEIGHT_MIN + (TEMPO_WEIGHT_START - TEMPO_WEIGHT_MIN) * (1.0 - s ** 3)

    def _update_tempo(self, valid: list[float]) -> float | None:
        """Blend each newly recognized whoosh into the running beat period.

        Whooshes sound every two bars. A new valid whoosh gives a beat observation
        from its distance to the previous valid whoosh; if cues were missed, the
        distance is divided by the inferred number of two-bar intervals. The
        observation is blended in with a decaying weight (see ``_tempo_weight``):
        early whooshes correct the biased 3-2-1 count-in quickly, late whooshes only
        damp noise instead of jumping the tempo. Each whoosh is applied once.
        """
        if not valid:
            return self._beat_bar()
        if self._tempo_last_whoosh is None:
            self._tempo_last_whoosh = valid[0]
        last = self._tempo_last_whoosh
        first_new = next((i for i, w in enumerate(valid) if w > last + 1e-6), None)
        if first_new is None:
            return self._beat_bar()
        for i in range(first_new, len(valid)):
            w = valid[i]
            prev_w = valid[i - 1] if i > 0 else last
            gap = w - prev_w
            if gap < WHOOSH_TEMPO_MIN_GAP:
                self._tempo_last_whoosh = w
                continue
            bar_hint = self._beat_bar() or (
                float(self.detector.bar) if self.detector.bar else None
            )
            n = (
                max(1, int(round(gap / (2.0 * bar_hint))))
                if bar_hint and bar_hint > 0.0
                else 1
            )
            if n > 8 or gap > WHOOSH_TEMPO_MAX_GAP * n:
                self._tempo_last_whoosh = w
                continue
            two_bar = gap / n
            if self._beats_per_bar is None:
                if self.beat_period is not None and self.beat_period > 0.0:
                    beats = int(round((two_bar / 2.0) / self.beat_period))
                    self._beats_per_bar = max(1, min(8, beats))
                else:
                    # The game's charts are 4-beat bars (4/4 and 4/2); the fallback
                    # 16-slot grid already assumes the same.
                    self._beats_per_bar = 4
            self._tempo_intervals += n
            bars = 2.0 * self._tempo_intervals
            obs_beat = two_bar / (2.0 * self._beats_per_bar)
            if self.beat_period is None or self.beat_period <= 0.0:
                self.beat_period = obs_beat
            else:
                weight = self._tempo_weight(bars)
                self.beat_period += weight * (obs_beat - self.beat_period)
            self._tempo_last_whoosh = w
        return self._beat_bar()

    def _refresh_beat(self, bar: float, heard: _Heard, start: float | None = None) -> None:
        """Update tempo from whooshes and anchor the grid to the nearest whoosh.

        ``beat_zero`` is the valid whoosh closest to ``start`` (the LISTEN window
        start), so a missed current whoosh falls back to the previous grid line
        instead of an unrelated/newer cue. Tempo comes from whoosh spacing, never
        from the synthetic session bar.
        """
        valid = self._valid_whooshes(bar, heard)
        self._update_tempo(valid)
        if self.beat_period is None or not valid:
            return
        if start is not None:
            self.beat_zero = min(valid, key=lambda w: abs(w - start))
        else:
            self.beat_zero = valid[-1]

    def banner_phase(self, now: float) -> str | None:
        """Synthetic banner phase for the audio-only session: "LISTEN", "PLAY", "END" or None.

        The phase clock starts at the whoosh of the bar the first banner showed
        (``_start_clock``): the session shares the audio clock, and the banner frame
        (``initial_ts``) only came later by the time the resident loop took to see it.
        Its bar is the session bar (``_session_bar``: the chart tracker's tempo, else
        whoosh spacing on the library tempo), and every valid whoosh within
        ``PHASE_ANCHOR_TOL`` of the predicted LISTEN start re-anchors the phase (a
        cue-shaped false positive farther away is ignored). Missing whooshes only
        free-run between anchors; only a long gap in detected notes (celebration/lobby)
        ends the session, and not before ``START_SILENCE_GRACE_SEC`` while no chart is
        locked; before the first note, that gap runs from the phase clock's start. Once
        the chart tracker has placed the grid of the one tempo left
        (``ChartTracker.clock``), that grid is the phase clock; once a chart is locked, its
        fitted grid is, quiet notes do not end the session, and "END" follows its last
        PLAY bar; only ``LOCKED_UNHEARD_ROUNDS`` of its rounds in a row with none of their
        notes heard end it early. None as soon as the session's audio stops: the capture
        failed, or the feed thread ended.
        """
        if self._audio_lost():
            return None
        heard = self._heard()
        hint = self._beat_bar() or (
            float(self.detector.bar) if self.detector.bar else DEFAULT_BAR
        )
        hint = self._session_bar(hint) or hint
        valid = self._valid_whooshes(hint, heard)
        bar = self._update_tempo(valid)
        if bar is None:
            bar = float(self.detector.bar) if self.detector.bar else DEFAULT_BAR
        bar = self._session_bar(bar) or bar
        if self._clock_offset is None and not self._start_clock(now, valid, bar, heard.whooshes):
            return None
        offset = self._clock_offset or 0.0
        tracker = self.tracker
        locked: tuple[float, float] | None = None
        grid: tuple[float, float] | None = None
        if tracker is not None:
            with self._lock:
                # The notes and whooshes as of the key scores the tracker reads.
                heard = _Heard(list(self.detector.notes), list(self.detector.whooshes))
                tracker.advance(self.detector.evidence, heard.whooshes, heard.notes)
            bar = self._session_bar(bar) or bar
            locked = tracker.grid()
            grid = locked if locked is not None else tracker.clock(heard.whooshes, heard.notes)
        if grid is not None:
            # A grid's anchor can lie ahead (a session that began on PLAY); the floor
            # below still gives the phase before it.
            self._phase_origin, bar = grid
            base = self._phase_origin + offset
            end = tracker.song_end() if tracker is not None and locked is not None else None
            if end is not None and now - offset > end + SONG_END_GRACE_SEC:
                return "END"
        else:
            base = self._phase_origin if self._phase_origin is not None else now
            if valid:
                anchor = valid[-1] + offset
                k = int(round((anchor - base) / (2.0 * bar)))
                predicted = base + 2.0 * k * bar
                if abs(anchor - predicted) <= PHASE_ANCHOR_TOL:
                    self._phase_origin = anchor
                    base = anchor
            if now < base - 0.05:
                return None
        index = int((now - base) // bar)
        if index < 0 and self.initial_phase != "PLAY":
            # Just before the clock's first LISTEN start (the 50 ms allowed above, or a grid
            # placed a little late) a session that began on LISTEN is in that bar already;
            # only one that began on PLAY has a PLAY bar before it.
            index = 0
        phase = "LISTEN" if index % 2 == 0 else "PLAY"
        if locked is not None:
            if tracker is not None and tracker.unheard_rounds() >= LOCKED_UNHEARD_ROUNDS:
                return None
            return phase
        if (tracker is not None and self.initial_ts is not None
                and now - self.initial_ts < START_SILENCE_GRACE_SEC):
            return phase
        # Before the first note, the silence runs from the phase clock's start.
        last = max((note.t for note in heard.notes), default=self._phase_origin)
        if last is not None and now - offset > last + PHASE_END_SILENCE_BARS * bar + 0.1:
            return None
        return phase

    def _audio_lost(self) -> bool:
        """The session's audio stopped: the capture failed, or the feed thread ended (it
        ends with the capture, and when the detector raises)."""
        if not self._active:
            return False
        thread = self._feed_thread
        return not self.capture.running or (thread is not None and not thread.is_alive())

    def _start_clock(self, now: float, valid: list[float], bar: float, whooshes: list[float]) -> bool:
        """Start the phase clock; False while it waits for the first bar's whoosh.

        Without a banner time, the first valid whoosh starts it. With one, the whoosh of
        the banner's bar does, and when the music masks it, once
        ``BANNER_START_WAIT_SEC`` have passed, the count-in of the song the card named
        (``_count_in_start``), else the banner itself, ``BANNER_LAG_SEC`` early, from which
        the chart tracker places each tempo's grid by the notes. Timing the phase from the
        banner alone would add its detection delay (different every session) to every
        press. The first banner of a slow song that counts half beats shows half a beat
        into its bar (``_opening_lag``): its window would otherwise hold the cue-shaped
        sound there and leave the count-in two counts to choose from. A PLAY banner's LISTEN
        bar began one bar earlier: on the tempo the tracker gives, the whoosh is looked for
        in the same window there, else anywhere ``PLAY_WHOOSH_MIN_BAR`` to
        ``PLAY_WHOOSH_MAX_BAR`` before it.
        """
        banner = self.initial_ts
        if banner is None:
            if not valid:
                return False
            self._start_phase(valid[0], "whoosh")
            return True
        shown = banner - BANNER_LAG_SEC - self._opening_lag   # when the banner's bar began, about
        play = self.initial_phase == "PLAY"
        tempo = self.tracker.tempo() if self.tracker is not None and play else None
        if tempo:
            # Not across the whole range, where a whoosh-shaped sound of the LISTEN bar
            # could start the clock.
            near = [w for w in whooshes
                    if -BANNER_WHOOSH_EARLY <= w - (shown - tempo) <= BANNER_WHOOSH_LATE]
        elif play:
            near = [w for w in whooshes
                    if PLAY_WHOOSH_MIN_BAR <= shown - w <= PLAY_WHOOSH_MAX_BAR]
        else:
            near = [w for w in whooshes
                    if -BANNER_WHOOSH_EARLY <= w - shown <= BANNER_WHOOSH_LATE]
        if near:
            self._start_phase(near[-1], "whoosh")
            return True
        if now < shown + BANNER_START_WAIT_SEC:   # one clock: offset 0
            return False
        if play:
            self._start_phase(shown - bar, "banner", play_start=shown)
            return True
        counted = self._count_in_start(shown)
        if counted is not None:
            self._count_in_beeps = counted[1]
            self._start_phase(counted[0], "countdown")
        else:
            self._start_phase(shown, "banner")
        return True

    def _count_in_start(self, shown: float) -> tuple[float, int] | None:
        """``count_in_start`` of the beeps before ``shown`` (about the banner's LISTEN
        start), for the first session of a song the card named; None otherwise."""
        if self._count_in is None:
            return None
        counts, beat = self._count_in
        since = shown + (min(counts) - 1.0) * beat - BANNER_WHOOSH_EARLY
        blocks = self.capture.blocks_since(since)
        if not blocks:
            return None
        t0, audio = _join(blocks)
        beeps = [(t0 + t, s) for t, s in countdown_beeps(audio, self.detector.template_dir, COUNT_IN_THR)]
        return count_in_start(beeps, counts, beat, shown)

    def _start_phase(self, origin: float, source: str, play_start: float | None = None) -> None:
        self._clock_offset = 0.0
        self._phase_origin = origin
        self._phase_source = source
        if source in ("whoosh", "countdown") and self.initial_ts is not None:
            self._banner_delay = self.initial_ts - origin
        if self.tracker is not None:
            if source in ("whoosh", "countdown"):
                self.tracker.begin(origin)
            elif play_start is not None:
                self.tracker.begin(play_start, play=True, approximate=True)
            else:
                self.tracker.begin(origin, approximate=True)

    # --------------------------------------------------------------- feeder
    def _feed_loop(self, reader: AudioReader) -> None:
        try:
            # Ends when the capture fails too: ``banner_phase`` then gives no phase, the
            # session ends on its no-banner timeout, and the next one falls back to vision.
            while not reader.closed and self.capture.running:
                for block in reader.read(timeout=_READ_TIMEOUT):
                    if reader.closed:
                        return
                    self._feed(block)
        except Exception:
            # ``banner_phase`` sees the thread gone and gives no phase either.
            _LOG.exception("rhythm audio feed stopped")
        finally:
            reader.close()

    def _feed(self, block: AudioBlock) -> None:
        """Feed one block, after silence for audio lost just before it.

        The lock is held for one detector block at a time, and the HPSS review of weak
        candidates (``RhythmAudioDetector.review_pending``, tens of ms) runs outside it:
        the session's reads of the key scores never wait for either. How long it took
        goes into ``diagnostics``.
        """
        started = time.perf_counter()
        gap = 0
        if self._next_position is not None:
            gap = (block.position - self._next_position) // HOP
            for k in range(min(gap, _FILL_BLOCKS), 0, -1):
                with self._lock:
                    self.detector.feed(_SILENCE, block.t - k * HOP / SR, review=False)
        with self._lock:
            self.detector.feed(block.samples, block.t, review=False)
        self._next_position = block.position + HOP
        reviewed = self.detector.review_pending(block.t + HOP / SR)
        if reviewed:
            with self._lock:
                self.detector.accept_reviewed(reviewed)
        done = time.perf_counter()
        with self._stats_lock:
            self._feed_ms.append((done - started) * 1000.0)
            if block.t >= self._fed_since:
                self._lag_ms.append((done - block.t - HOP / SR) * 1000.0)
            if gap > 0:
                self._lost_blocks += gap
