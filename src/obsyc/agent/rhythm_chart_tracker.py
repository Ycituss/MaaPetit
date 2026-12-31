"""Align a live rhythm-challenge session to the pre-encoded charts (``rhythm_charts``).

The session hears every LISTEN bar before it has to replay it, so the tracker never
predicts: after each LISTEN bar it compares what it heard with every chart round that
could be playing, and the round that fits gives the exact note positions. Keys still come
from the audio, chosen per round under the chart's same-key pattern.

Hypotheses
----------
A hypothesis is a chart and the chart round of the tracker's first round (``first``);
tracker round ``n`` then plays chart round ``first + n``. Every chart starts with every
first round, so a session that joins mid-song is covered; a countdown just before the
first round favours ``first = 0`` and the tempos it allows. Each evaluated round adds a
score to every hypothesis: notes it predicts that are heard count for it, predicted notes
that are clearly silent and loud unpredicted sixteenths count against it, and so does a
same-key pattern the key scores contradict. Hypotheses far behind the best are dropped.

A round's positions are taken from the best hypothesis when its slots lead every other
slot set still alive, and when it fits the round (at most one silent predicted note and
one loud unpredicted sixteenth). Once the chart is locked and its grid fitted, silent
notes no longer reject a round: the host's LISTEN sounds can come late (46-52 ms seen)
while the replay stays on the grid, so only loud unpredicted sixteenths do. Otherwise
the round has no plan and the session falls back to the detected notes. The host sounds
every note of a LISTEN bar, so locked rounds in a row with none of their notes heard
(``unheard_rounds``) mean the challenge or its sound is gone, and the session ends.

Clock
-----
Each tempo keeps its own round grid: the first LISTEN start the session gives, at the
library bar (exact to 0.02 %, so it holds over a song), moved by the median offset of the
whooshes within ``WHOOSH_FIT_TOL`` of its round starts. The LISTEN start the session
gives for a round only picks the round on that grid, so a session clock that drifts
(whooshes masked by the music while the tempo is still unknown) does not shift the
columns. Once one hypothesis leads all others by ``LOCK_LEAD``, matched detections (minus
their key's ``delta``) and whooshes of the accepted rounds fit the locked grid's origin and
bar by least squares, with the chart's bar as a prior, so a single late host sound or a
masked whoosh does not move the presses. Only rounds planned on the grid of the newest
plan (within half a sixteenth) fit it: a round planned before the notes moved the grid
by whole sixteenths had its notes matched to the wrong slots.

Vision gives the tracker the same inputs from the screen (``rhythm_vision._VisionChart``):
the host's parsed pose onsets, already moved onto the grid (a tracker with zero
``delta``), as evidence and detections, and the first frames of the LISTEN and PLAY
banners as its whooshes, one a bar (``whoosh_bars=1``); the locked grid is fitted to the
banners alone (``fit_notes=False``). Its start is exact: the first
banner the session itself timed, the PLAY banner of a round whose LISTEN bar it saw when
the resident loop's poll framed the LISTEN banner late (``begin(..., listened=True)``).

A start the session could only time from its banner (the whoosh masked:
``begin(..., approximate=True)``) is off by however late the banner was seen: its bar
began up to ``START_EARLY_SEC`` before it or ``START_LATE_SEC`` after. Later whooshes
time it as exactly as a whoosh start: once ``WHOOSH_TIMING_MIN`` of them agree (within
``WHOOSH_FIT_TOL``) on one offset in that window, on a tempo's round grid, that offset
places the grid, and only the tempos whose whooshes agree most take part from then on
(those of the wrong tempos drift apart by whole sixteenths a round). A lone whoosh-shaped
sound does not: the slow songs sound one half a beat after their first whoosh. Until
then, the known chart's notes place its grid (see Known chart), and every other tempo's
grid moves by the circular mean of the sixteenth phases of the notes detected in its
LISTEN bars; its rounds are scored only once those phases agree (``PHASE_FIT_MIN_NOTES``,
``PHASE_FIT_MIN_R``) or a whoosh lands on the grid: until then the tempo takes no part.
The notes of the wrong tempos drift off their sixteenths within a round, so they rarely
agree. Phases only place a grid within a sixteenth, a whole sixteenth off when the start
was off by more than half a sixteenth.

Whooshes check an exact start the same way, on every tempo: a whoosh-shaped sound or a
count-in read a count off in the banner's window can put it off by up to that window's
width either way, and once more whooshes agree on another offset than on the start (its
own whoosh counts there), the grid moves there. All tempos keep taking part: an exact
start places them all. Two whooshes can agree on a wrong tempo's grid by chance, though,
so a tempo whose hypotheses were all dropped comes back (see Known chart) only when its
whooshes agree the most.

Whooshes can time a start only after a chart was locked on it: they were masked for
rounds, and on a grid a whole sixteenth or more off another chart's rounds (often another
difficulty of the song, rounds later) fit the shifted notes. When they time the locked
tempo half a sixteenth or more from its fitted grid, the lock is dropped and the tempo's
rounds are scored again on their grid.

``advance`` scores every tempo's rounds on its own grid as their evidence completes,
whatever the session's clock does, and ``tempo`` gives the session clock its bar as soon
as one tempo is left (or a countdown fits only one), ``clock`` that tempo's grid;
``snap_tempo`` puts a whoosh-spacing estimate on the library tempo. A tempo placed late
is scored only from the rounds whose key evidence is still kept.

Known chart
-----------
When the song card before the song named the chart (``know``; the song's charts when
the card's difficulty was not read), only those hypotheses are scored, their tempo is the
session's from the start, and a session that began right after the card favours their
first round. On an approximate start their grid is placed by the host's notes themselves
until whooshes time it: the offset in the start's window at which the most detected notes
fall on a chart round's notes (no whole-sixteenth ambiguity, and the first round's notes
are enough). Known charts that do not fit, or whose grid the notes cannot place,
``KNOWN_MISFIT_ROUNDS`` rounds in a row before one is locked were misread: the whole
library is scored again from the next rounds.

A start a whoosh or the count-in gave is exact to a few milliseconds, but a banner that
framed it late can let a cue-shaped sound or a count-in read one count off put it a
whole count off (half a beat or a beat). When a prior favours the first round (the
card's first session), the known chart's notes check it until whooshes do (see Clock):
the grid moves by the whole
sixteenth within ``START_CHECK_SLOTS`` at which ``START_CHECK_MARGIN`` more of the
chart's notes of its first ``CHART_SHIFT_ROUNDS`` rounds have a detection than at the
start, and more than at any other. Whole sixteenths keep the cue's timing; the host's
notes can come late. Rounds scored before the start moved (by the notes or the
whooshes) are scored again on the moved grid while their evidence is kept, and the
hypotheses they dropped come back; so are those of an approximate start once the known
chart's notes or the whooshes move its grid by half a sixteenth or more (not the notes'
phases, which can only flip it by one).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.rhythm_charts import (
    DELTA,
    KEY_SCORE_SLOTS,
    KEYS,
    MATCH_TOL,
    NO_EVIDENCE,
    SLOT_OFFSET,
    SLOTS,
    WEAK_SCORE,
    Chart,
    ChartLibrary,
    assign,
)

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]

COLUMNS = 2 * SLOTS          # half sixteenths 0, 0.5, ..., 11.5
EXTRA_SCORE = 0.50           # an unpredicted sixteenth this loud contradicts a round
CONFIDENT_SCORE = 0.55       # a note this loud, leading its second key by
CONFIDENT_MARGIN = 0.15      # this much, overrules the same-key pattern
KEY_WINDOW_SLOTS = 0.5       # a note's keys are read this many sixteenths around it, at most
                             # half the gap to its nearest neighbour in the round
MISS_PENALTY = 2.0
EXTRA_PENALTY = 2.0
PATTERN_WEIGHT = 1.0
SONG_START_PRIOR = 3.0       # countdown heard before the first round: first = 0
TEMPO_MISMATCH_PRIOR = -4.0  # countdown spacing fits neither 4 nor 8 counts per bar
COUNTDOWN_TEMPO_TOL = 0.03
LIBRARY_TEMPO_TOL = 0.025    # a measured bar this close to a library tempo is that tempo
PRUNE = 8.0
DECIDE_LEAD = 2.0
LOCK_LEAD = 6.0
LOCK_ROUNDS = 2
MAX_MISSES = 1
MAX_EXTRAS = 1
FIT_MIN_POINTS = 4
FIT_OUTLIER = 0.025
FIT_PRIOR_WEIGHT = 400.0     # (10 ms point noise / 0.5 ms bar prior) ** 2
WHOOSH_FIT_TOL = 0.06
TEMPO_GROUP_TOL = 0.001
# An approximate start's bar began at most this long before it (a banner seen late:
# 0.39 s once live) or after it: the runtime's window for the banner's whoosh.
START_EARLY_SEC = 0.5
START_LATE_SEC = 0.15
WHOOSH_TIMING_MIN = 2        # whooshes that agree on an approximate start's offset to time it
PHASE_FIT_MIN_NOTES = 6      # detected notes, and how well their sixteenth phases agree
PHASE_FIT_MIN_R = 0.75       # (resultant length), to place a grid on an approximate start;
                             # wrong tempos reached 0.63-0.65 on six notes live
CHART_SHIFT_TOL_SLOTS = 0.2  # a detection this close to a predicted note matches it
CHART_SHIFT_MIN_NOTES = 2    # matched notes that place a known chart's grid
CHART_SHIFT_ROUNDS = 4       # tracker rounds whose notes place it (the lock fit refines it later)
CHART_SHIFT_PULL = 0.5       # matched notes one sixteenth of distance from the start is worth
START_CHECK_SLOTS = 4        # whole sixteenths an exact start is checked either way (a count: half a beat or a beat)
START_CHECK_TOL_SLOTS = 0.3  # a detection this close to a chart note matches it (host sounds come late)
START_CHECK_MARGIN = 2       # notes more than at the start that move an exact start
KNOWN_MISFIT_ROUNDS = 3      # rounds in a row a known chart does not fit before it is dropped
EVIDENCE_KEEP_SEC = 7.0      # rounds scored late must be this recent (KeyEvidence keeps 8 s)


class Evidence(Protocol):
    """Pooled key scores on the session clock (``rhythm_audio.KeyEvidence``; vision:
    ``rhythm_vision.VisionEvidence``)."""

    def score(self, key: str, t: float, tol: float) -> float: ...
    def final_until(self, key: str) -> float: ...


class Detection(Protocol):
    @property
    def t(self) -> float: ...
    @property
    def key(self) -> str: ...


@dataclass
class PlanNote:
    slot: float
    cls: str
    t: float                    # LISTEN sound time on the audio clock (grid time)
    key: str = ""
    heard: bool = False         # a detection matched it
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RoundPlan:
    """Where and what to replay for one LISTEN bar; PLAY repeats it ``bar`` later."""

    chart: Chart
    chart_round: int            # 0-based
    tracker_round: int
    listen: float               # LISTEN start on the audio clock
    bar: float
    notes: list[PlanNote]
    locked: bool
    provisional: bool           # some of its evidence was not complete yet
    lead: float                 # over the best other slot set (inf: none alive)
    misses: int
    extras: int
    candidates: int
    margin: float = 0.0
    conflict: bool = False
    correction: float = 0.0     # grid LISTEN start minus the one the session gave

    @property
    def pattern(self) -> str:
        return "".join(n.cls for n in self.notes)

    @property
    def label(self) -> str:
        return f"{self.chart.title} R{self.chart_round + 1:02d}/{len(self.chart.rounds)}"


@dataclass(frozen=True)
class Rejection:
    """Why ``evaluate`` gave no plan (``ChartTracker.rejection``), for the session log."""

    label: str                  # the best hypothesis' round, "" when no chart round fits
    slots: tuple[float, ...]
    # "lead" | "misses" | "extras" | "unheard" | "none" | "unplaced"; vision sets "unmatched"
    # for a plan none of whose notes matched a pose (``rhythm_vision._VisionChart``).
    reason: str
    lead: float
    misses: int
    extras: int


@dataclass
class _Columns:
    """One tempo's view of a round: support per half sixteenth."""

    round: int                  # tracker round at this tempo
    start: float                # LISTEN start of its grid (audio clock)
    bar: float
    support: FloatArray         # best key score per column
    final: BoolArray            # every key's score is complete there
    scores: list[dict[str, float]]


class ChartTracker:
    """Chart hypotheses for one session; see the module docstring.

    ``delta``: per key, how far after its grid time a note shows in the evidence and
    detections the tracker is given (default ``DELTA``, the host's sounds; vision moves its
    onsets onto the grid itself and passes zeros). ``whoosh_bars``: the bars between the
    grid starts the whooshes mark (2: a whoosh at each LISTEN start; 1: vision's LISTEN
    and PLAY banners). ``fit_notes``: matched detections fit the locked grid along with
    the whooshes (vision fits its banners alone: its onsets scatter twice as much, and a
    session's poses can lag the table by 10-20 ms for rounds on end, which tilts the bar).
    """

    def __init__(
        self,
        library: ChartLibrary,
        *,
        delta: Mapping[str, float] | None = None,
        whoosh_bars: int = 2,
        fit_notes: bool = True,
    ) -> None:
        self.library = library
        self.delta = {k: float((DELTA if delta is None else delta).get(k, 0.0)) for k in KEYS}
        if whoosh_bars not in (1, 2):
            raise ValueError(f"whoosh_bars must be 1 or 2, not {whoosh_bars}")
        self.whoosh_bars = whoosh_bars
        self.fit_notes = fit_notes
        self.charts = list(library.charts)
        self._presence: list[BoolArray] = []
        for chart in self.charts:
            rows = np.zeros((len(chart.rounds), COLUMNS), dtype=bool)
            for j, rnd in enumerate(chart.rounds):
                for note in rnd.notes:
                    col = int(round(note.slot * 2))
                    if 0 <= col < COLUMNS:
                        rows[j, col] = True
            self._presence.append(rows)
        bars = sorted({chart.bar for chart in self.charts})
        groups: list[list[float]] = []
        for bar in bars:
            if groups and bar / groups[-1][0] - 1.0 <= TEMPO_GROUP_TOL:
                groups[-1].append(bar)
            else:
                groups.append([bar])
        self._group_bar = [sum(g) / len(g) for g in groups]
        self._group_of = []
        for chart in self.charts:
            self._group_of.append(min(range(len(groups)), key=lambda i: abs(self._group_bar[i] - chart.bar)))
        self._integer_cols = np.arange(COLUMNS) % 2 == 0
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self) -> None:
        self._anchor: float | None = None
        self._anchor_bars = 0.0       # tracker round 0's LISTEN starts this many bars after it
        self._approx = False          # the anchor is the banner's time, not a whoosh's
        # Per tempo: the inputs a grid was computed from, (anchor, bar, placed), and whether
        # its whole sixteenths are known (an exact start, or placed by whooshes or a known
        # chart's notes rather than by the notes' phases).
        self._grids: dict[int, tuple[tuple[object, ...], tuple[float, float, bool], bool]] = {}
        # The whooshes a start's offsets were found from, per tempo the offset, and the tempos
        # whose whooshes agree the most.
        self._timing: tuple[tuple[object, ...], dict[int, float], frozenset[int]] | None = None
        self._onsets: tuple[tuple[object, ...], FloatArray] | None = None
        self._prior = [np.zeros(len(c.rounds)) for c in self.charts]
        self._alive = [np.ones(len(c.rounds), dtype=bool) for c in self.charts]
        self._round_scores: list[dict[int, FloatArray]] = [{} for _ in self.charts]
        # Per tracker round: the grid origin its plan used, and its fit points.
        self._points: dict[int, tuple[float, list[tuple[float, float]]]] = {}
        self._fit: tuple[float, float] | None = None   # anchor, bar of the locked chart
        self._locked: tuple[int, int] | None = None
        self._countdown_group: int | None = None
        self._complete: dict[int, int] = {}   # per tempo: last round scored on complete evidence
        self._scored_on: dict[int, float] = {}   # per tempo: the grid origin rounds were last scored on
        self._known: tuple[int, ...] = ()     # the charts the song card named
        self._known_misfits = 0               # rounds in a row they did not fit
        self._misfit_round: int | None = None  # the tracker round counted last
        self._heard: dict[int, bool] = {}     # per tracker round of the locked chart: any note heard
        self.rejection: Rejection | None = None   # why the last evaluate gave no plan

    def begin(
        self, listen: float, *, play: bool = False, approximate: bool = False, listened: bool = False,
    ) -> None:
        """Start the round grids at the session's first LISTEN start (audio clock).

        ``evaluate`` starts them itself when called first; starting them when the phase
        clock starts lets ``advance`` score the rounds before the session asks. With
        ``play`` the time is the start of the PLAY bar the session began in, and tracker
        round 0 is the next round (this one's LISTEN bar was not all heard): a prior for
        the song's first round (``note_countdown``, ``know``) moves one round on. With
        ``listened`` as well, the session saw that LISTEN bar and tracker round 0 is this
        round, its LISTEN start one bar (of each tempo) before the time (vision: its
        LISTEN banner was framed late, its PLAY banner on time).
        ``approximate``: the time comes from the banner, not a whoosh (see Clock in the
        module docstring); an exact one can still move by whole sixteenths on a known
        chart's opening notes (see Known chart).
        """
        if self._anchor is None:
            self._anchor = float(listen)
            self._anchor_bars = (-1.0 if listened else 1.0) if play else 0.0
            self._approx = approximate
            if play and not listened:
                for c in range(len(self.charts)):
                    self._prior[c] = np.roll(self._prior[c], 1)

    def note_countdown(self, period: float | None) -> None:
        """A 3-2-1 was heard before the first round, ``period`` apart (None: unknown).

        Favours hypotheses that start at the chart's first round, and penalises tempos the
        spacing fits neither as 4 counts per bar nor as the slow songs' 8 half counts.
        A spacing that fits exactly one tempo gives ``tempo`` until rounds decide.
        """
        if self._anchor is not None:
            return
        fitting: set[int] = set()
        for c, chart in enumerate(self.charts):
            self._prior[c][:] = 0.0
            self._prior[c][0] += SONG_START_PRIOR
            if period:
                fits = any(abs(n * period / chart.bar - 1.0) <= COUNTDOWN_TEMPO_TOL for n in (4.0, 8.0))
                if fits:
                    fitting.add(self._group_of[c])
                else:
                    self._prior[c] += TEMPO_MISMATCH_PRIOR
        self._countdown_group = fitting.pop() if len(fitting) == 1 else None

    def countdown_counts(self, period: float | None) -> int | None:
        """Counts per bar of a 3-2-1 ``period`` apart: 4, or 8 for the slow songs that count
        half beats, when its spacing fits the library's tempos (within ``note_countdown``'s
        tolerance) one way only; None when it fits both ways or neither."""
        if not period or period <= 0.0:
            return None
        ways = {n for n in (4, 8) for bar in self._group_bar if abs(n * period / bar - 1.0) <= COUNTDOWN_TEMPO_TOL}
        return ways.pop() if len(ways) == 1 else None

    def know(self, numbers: Sequence[int], *, from_start: bool = False) -> bool:
        """The song card named the charts ``numbers`` (one song): score only their
        hypotheses (see Known chart in the module docstring). ``from_start``: the session
        began in the first round after the card, which they then favour (call it before
        ``begin``). False when the library has none of them or they are not one tempo
        (nothing changes)."""
        wanted = {int(n) for n in numbers}
        indices = tuple(c for c, chart in enumerate(self.charts) if chart.number in wanted)
        if not indices or len({self._group_of[c] for c in indices}) != 1:
            return False
        self._known = indices
        self._known_misfits = 0
        self._misfit_round = None
        for c in range(len(self.charts)):
            if c not in indices:
                self._alive[c][:] = False
            elif from_start:
                self._prior[c][0] = max(float(self._prior[c][0]), SONG_START_PRIOR)
        return True

    @property
    def known(self) -> tuple[Chart, ...]:
        """The charts the song card named, while they are still trusted (else empty)."""
        return tuple(self.charts[c] for c in self._known)

    # ------------------------------------------------------------- queries
    @property
    def locked(self) -> tuple[Chart, int] | None:
        """The locked chart and the chart round of tracker round 0."""
        if self._locked is None:
            return None
        c, first = self._locked
        return self.charts[c], first

    def grid(self) -> tuple[float, float] | None:
        """``(anchor, bar)``: tracker round ``n``'s LISTEN starts at ``anchor + 2 n bar``."""
        return self._fit

    def tempo(self) -> float | None:
        """The session's bar: fitted once locked, else the known chart's, else the only
        tempo still alive (on an approximate start: the only one placed), else the tempo a
        countdown fitted alone while any of its charts is alive; None while several are
        possible."""
        if self._fit is not None:
            return self._fit[1]
        group = self._tempo_group()
        return self._group_bar[group] if group is not None else None

    def clock(self, whooshes: Sequence[float] = (), detections: Sequence[Detection] = ()) -> tuple[float, float] | None:
        """``(anchor, bar)`` for the session's phase clock: the fitted grid once locked,
        else the grid of the tempo ``tempo`` gives once it is placed; None before."""
        if self._fit is not None:
            return self._fit
        group = self._tempo_group()
        if group is None or self._anchor is None:
            return None
        anchor, bar, placed = self._grid_of(group, whooshes, detections)
        return (anchor, bar) if placed else None

    def snap_tempo(self, bar: float | None) -> float | None:
        """The library tempo within ``LIBRARY_TEMPO_TOL`` of a measured ``bar``, else None."""
        if not bar or bar <= 0.0:
            return None
        best = min(self._group_bar, key=lambda b: abs(bar / b - 1.0))
        return best if abs(bar / best - 1.0) <= LIBRARY_TEMPO_TOL else None

    def unheard_rounds(self) -> int:
        """How many of the locked chart's rounds in a row, up to the newest ``advance``
        scored, had none of their notes heard (no key score of ``WEAK_SCORE`` at any of
        them); 0 while no chart is locked. The host sounds every note of a LISTEN bar, so
        a run of them means the challenge or its sound is gone."""
        if self._locked is None:
            return 0
        count = 0
        for n in sorted(self._heard, reverse=True):
            if self._heard[n]:
                break
            count += 1
        return count

    def song_end(self) -> float | None:
        """Audio time the locked chart's last PLAY bar ends, once the grid is fitted."""
        if self._locked is None or self._fit is None:
            return None
        c, first = self._locked
        anchor, bar = self._fit
        last = len(self.charts[c].rounds) - 1 - first
        return anchor + 2.0 * last * bar + 2.0 * bar

    # ----------------------------------------------------------- evaluation
    def evaluate(
        self,
        listen: float,
        evidence: Evidence,
        detections: Sequence[Detection] = (),
        whooshes: Sequence[float] = (),
    ) -> RoundPlan | None:
        """Score the LISTEN bar that started near ``listen`` (audio clock) and plan it.

        Calling it again for the same round (more evidence complete) replaces that
        round's scores. Returns None when no chart round fits it clearly.
        """
        if self._anchor is None:
            self._anchor = float(listen)
        self._place_timed(whooshes, detections)
        columns: dict[int, _Columns] = {}
        unplaced: set[int] = set()
        best: tuple[float, int, int] | None = None   # total, chart, first
        for c in range(len(self.charts)):
            alive = self._alive[c]
            if not alive.any():
                continue
            g = self._group_of[c]
            if g in unplaced:
                continue
            if g not in columns:
                anchor, bar, placed = self._grid_of(g, whooshes, detections)
                if not placed:
                    unplaced.add(g)
                    continue
                self._regrid(g, anchor, bar)
                n = int(round((float(listen) - anchor) / (2.0 * bar)))
                columns[g] = self._columns(n, anchor + 2.0 * n * bar, bar, evidence)
            col = columns[g]
            if col.round < 0:
                continue
            self._round_scores[c][col.round] = self._round_score(c, col)
            total = self._totals(c)
            alive &= np.isfinite(total)
            if alive.any():
                i = int(np.argmax(np.where(alive, total, -np.inf)))
                if best is None or total[i] > best[0]:
                    best = (float(total[i]), c, i)
        if best is None:
            self.rejection = Rejection("", (), "unplaced" if unplaced and not columns else "none", 0.0, 0, 0)
            return None
        self._prune(best[0], set(columns))
        plan = self._plan(best, columns, evidence, detections, whooshes)
        if plan is not None:
            plan.correction = plan.listen - float(listen)
        self._check_known(plan, float(listen))
        return plan

    def _check_known(self, plan: RoundPlan | None, listen: float) -> None:
        """Drop known charts that keep misfitting before one is locked (misread card).

        A round counts once: ``evaluate`` asked again for the same round (more evidence
        complete) does not count it twice."""
        if not self._known:
            return
        if plan is not None or self._locked is not None:
            self._known_misfits = 0
            self._misfit_round = None
            return
        rejection = self.rejection
        misfit = rejection is not None and (
            rejection.reason in ("misses", "extras", "unheard", "none", "unplaced")
            # No clear leader, and the best of them misses notes too.
            or (rejection.reason == "lead" and rejection.misses > MAX_MISSES)
        )
        if not misfit or self._anchor is None:
            return
        bar = self._group_bar[self._group_of[self._known[0]]]
        n = int(round((listen - self._anchor) / (2.0 * bar)))
        if n == self._misfit_round:
            return
        self._misfit_round = n
        self._known_misfits += 1
        if self._known_misfits >= KNOWN_MISFIT_ROUNDS:
            self._release()

    def _release(self) -> None:
        """Score the whole library again; rounds already over are not scored again, since
        their key evidence may be gone (``advance`` starts each tempo at its kept rounds)."""
        self._known = ()
        self._known_misfits = 0
        self._misfit_round = None
        self._locked = None
        self._fit = None
        self._heard = {}
        self._points = {}
        self._complete = {}
        for c in range(len(self.charts)):
            self._alive[c][:] = True
            self._round_scores[c] = {}
            self._prior[c][:] = 0.0

    def _regrid(self, g: int, anchor: float, bar: float) -> None:
        """Forget what a tempo's rounds scored before its grid moved half a sixteenth or
        more by whole sixteenths: an exact start the opening notes moved, or an approximate
        start the known chart's notes or the whooshes placed elsewhere. Their columns were
        the wrong slots. The hypotheses they dropped come back, and ``advance`` scores the
        rounds whose evidence is kept again. A locked chart's fitted grid only refines
        (whooshes that time its tempo elsewhere drop the lock first: ``_place_timed``), and
        a grid only the notes' phases place keeps its scores: a phase is known within a
        sixteenth, so it can flip by one without saying which is right."""
        old = self._scored_on.get(g)
        self._scored_on[g] = anchor
        if old is None or abs(anchor - old) < 0.5 * bar / 16.0:
            return
        if self._fit is not None and self._locked is not None and self._group_of[self._locked[0]] == g:
            return
        cached = self._grids.get(g)
        if self._approx and not (cached is not None and cached[2]):
            return
        for c in range(len(self.charts)):
            if self._group_of[c] == g:
                self._round_scores[c] = {}
                if not self._known or c in self._known:
                    self._alive[c][:] = True
        self._complete.pop(g, None)
        self._known_misfits = 0
        self._misfit_round = None
        if self._locked is not None and self._group_of[self._locked[0]] == g:
            self._locked = None
            self._heard = {}

    def _place_timed(self, whooshes: Sequence[float], detections: Sequence[Detection]) -> None:
        """Move the grids of the tempos whooshes time (``_regrid``) before the scoring
        passes over them: rounds scored on a grid a whole sixteenth off can have dropped
        every hypothesis of the tempo playing, and they come back. A lock whose fitted grid
        lies half a sixteenth or more from where they time its tempo was taken on such a
        grid (another chart round fits the shifted notes) and is dropped first.

        A tempo with no hypothesis left comes back only where the whooshes agree the most:
        an exact start keeps every tempo two of them happen to agree on, and a wrong tempo
        brought back would stand scored on one round alone (unpenalised for the rounds
        before, where ``advance`` does not score them again) beside the tempo playing."""
        timing = self._whoosh_timing(whooshes)
        if self._fit is not None and self._locked is not None and self._anchor is not None:
            g = self._group_of[self._locked[0]]
            offset = timing.get(g)
            if offset is not None:
                start = self._anchor + self._anchor_bars * self._group_bar[g] + offset
                if abs(self._fit[0] - start) >= 0.5 * self._fit[1] / 16.0:
                    self._drop_lock()
        most = self._timing[2] if timing and self._timing is not None else frozenset()
        for g in timing:
            if g not in most and not self._group_alive(g):
                continue
            anchor, bar, _placed = self._grid_of(g, whooshes, detections)
            self._regrid(g, anchor, bar)

    def advance(
        self, evidence: Evidence, whooshes: Sequence[float] = (), detections: Sequence[Detection] = ()
    ) -> None:
        """Score, at every tempo still alive, each round whose evidence is now complete.

        The session asks for plans on its own phase clock, which is off while the tempo
        is unknown (whooshes masked, no countdown: a default bar drifts by most of a bar
        per round). Scoring each tempo's rounds on its own grid as they complete lets the
        rounds settle the tempo anyway, and ``tempo`` then corrects the phase clock.
        """
        done = min(evidence.final_until(k) - self.delta[k] for k in KEYS)   # complete up to here
        if self._anchor is None or not math.isfinite(done):
            return
        self._place_timed(whooshes, detections)
        best = -np.inf
        scored = False
        placed_groups: set[int] = set()
        for g in range(len(self._group_bar)):
            if not any(self._group_of[c] == g and self._alive[c].any() for c in range(len(self.charts))):
                continue
            anchor, bar, placed = self._grid_of(g, whooshes, detections)
            if not placed:
                continue
            self._regrid(g, anchor, bar)
            members = [c for c in range(len(self.charts)) if self._group_of[c] == g and self._alive[c].any()]
            placed_groups.add(g)
            s16 = bar / 16.0
            last_col = (COLUMNS / 2.0 - 0.5 + SLOT_OFFSET + KEY_SCORE_SLOTS) * s16
            newest = math.floor((done - last_col - anchor) / (2.0 * bar))
            # A tempo placed late (or the library after a misread card) starts at the
            # rounds whose key evidence is still kept: older ones would read as silence.
            first_col = (SLOT_OFFSET - KEY_SCORE_SLOTS) * s16 - max(abs(d) for d in self.delta.values())
            kept = math.ceil((done - EVIDENCE_KEEP_SEC - first_col - anchor) / (2.0 * bar))
            for n in range(max(self._complete.get(g, -1) + 1, kept, 0), newest + 1):
                col = self._columns(n, anchor + 2.0 * n * bar, bar, evidence)
                for c in members:
                    self._round_scores[c][n] = self._round_score(c, col)
                    self._alive[c] &= np.isfinite(self._totals(c))
                self._note_heard(g, col)
                scored = True
            self._complete[g] = max(self._complete.get(g, -1), newest)
        if not scored:
            return
        # Tempos not placed yet were not scored: their totals are only priors.
        for c in range(len(self.charts)):
            if self._alive[c].any() and self._group_of[c] in placed_groups:
                best = max(best, float(np.max(np.where(self._alive[c], self._totals(c), -np.inf))))
        if np.isfinite(best):
            self._prune(best, placed_groups)

    def keys(self, plan: RoundPlan, evidence: Evidence) -> RoundPlan:
        """Re-read the key scores of ``plan`` and choose its keys under its pattern.

        Confident notes (``CONFIDENT_SCORE`` and ``CONFIDENT_MARGIN`` over their second key)
        that contradict the pattern win for that round, and ``conflict`` is set.
        """
        s16 = plan.bar / 16.0
        slots = [n.slot for n in plan.notes]
        for i, note in enumerate(plan.notes):
            gap = min((abs(note.slot - x) for j, x in enumerate(slots) if j != i), default=math.inf)
            tol = min(KEY_WINDOW_SLOTS, 0.5 * gap) * s16
            note.scores = {k: evidence.score(k, note.t + self.delta[k], tol) for k in KEYS}
        mapping, margin, _ = assign([n.scores for n in plan.notes], plan.pattern)
        keys = [mapping.get(n.cls, "") for n in plan.notes]
        confident: dict[int, str] = {}
        for i, note in enumerate(plan.notes):
            ranked = sorted(note.scores.items(), key=lambda kv: -kv[1])
            if ranked[0][1] >= CONFIDENT_SCORE and ranked[0][1] - ranked[1][1] >= CONFIDENT_MARGIN:
                confident[i] = ranked[0][0]
        conflict = False
        for i, key in confident.items():
            for j, other in confident.items():
                if j <= i:
                    continue
                same_class = plan.notes[i].cls == plan.notes[j].cls
                if same_class != (key == other):
                    conflict = True
        if conflict:
            keys = [confident.get(i, key) for i, key in enumerate(keys)]
        for note, key in zip(plan.notes, keys):
            note.key = key
        plan.margin = margin
        plan.conflict = conflict
        return plan

    # ------------------------------------------------------------ internals
    def _group_alive(self, g: int) -> bool:
        """Whether any hypothesis of tempo ``g`` is alive."""
        return any(self._group_of[c] == g and self._alive[c].any() for c in range(len(self.charts)))

    def _tempo_group(self) -> int | None:
        if self._known:
            return self._group_of[self._known[0]]
        if self._anchor is not None:
            groups = {self._group_of[c] for c in range(len(self.charts)) if self._alive[c].any()}
            if self._approx:
                groups = {g for g in groups if g in self._grids and self._grids[g][1][2]}
            if len(groups) == 1:
                return groups.pop()
        g = self._countdown_group
        if g is not None and any(self._group_of[c] == g and self._alive[c].any() for c in range(len(self.charts))):
            return g
        return None

    def _grid_of(
        self, group: int, whooshes: Sequence[float], detections: Sequence[Detection]
    ) -> tuple[float, float, bool]:
        """``(anchor, bar, placed)`` of a tempo's round grid (see Clock and Known chart in
        the module docstring). ``placed`` is False while an approximate start has neither
        whooshes that time it, nor notes that agree on the grid's sixteenths (on the known
        chart's notes, for its tempo), nor a whoosh on it; and once whooshes time other
        tempos only. An exact start moves where whooshes time it, else by whole sixteenths
        when the known chart's opening notes say so (``_start_check``)."""
        if self._fit is not None and self._locked is not None and self._group_of[self._locked[0]] == group:
            return self._fit[0], self._fit[1], True
        known = bool(self._known) and self._group_of[self._known[0]] == group
        key = (
            self._anchor, len(whooshes), whooshes[-1] if whooshes else None,
            len(detections), detections[-1].t if detections else None,
            self._known if known else None,
        )
        cached = self._grids.get(group)
        if cached is not None and cached[0] == key:
            return cached[1]
        bar = self._group_bar[group]
        anchor = (float(self._anchor) if self._anchor is not None else 0.0) + self._anchor_bars * bar
        timing = self._whoosh_timing(whooshes)
        shift = timing.get(group)
        whole = True   # the grid's whole sixteenths are known
        if self._approx and timing and shift is None:
            # Whooshes time other tempos: had this one been playing, they would agree on
            # it as well.
            grid = (anchor, bar, False)
            self._grids[group] = (key, grid, False)
            return grid
        if shift is None and self._approx:
            shift = self._chart_shift(anchor, bar, detections) if known else self._phase_shift(anchor, bar, detections)
            whole = known and shift is not None
        elif shift is None and known:
            shift = self._start_check(anchor, bar, detections)
        if shift is not None:
            anchor += shift
        offsets = []
        period = self.whoosh_bars * bar
        for w in whooshes:
            r = w - (anchor + round((w - anchor) / period) * period)
            if abs(r) <= WHOOSH_FIT_TOL:
                offsets.append(r)
        if offsets:
            anchor += float(np.median(offsets))
        grid = (anchor, bar, not self._approx or shift is not None or bool(offsets))
        self._grids[group] = (key, grid, whole)
        return grid

    def _whoosh_timing(self, whooshes: Sequence[float]) -> dict[int, float]:
        """A start's offset per tempo, from the whooshes (see Clock in the module
        docstring); empty until one is found.

        On each tempo's round grid from the start, the whooshes whose offset from their
        round's start lies in the start's window are grouped by offset, ``WHOOSH_FIT_TOL``
        wide; the largest group of at least ``WHOOSH_TIMING_MIN`` gives the offset (its
        median; of groups as large, the one nearest the start). An approximate start's
        window is ``START_EARLY_SEC`` before it to ``START_LATE_SEC`` after, and only the
        tempos whose group is as large as any tempo's are kept. An exact start can be off
        by that window's width either way (a whoosh-shaped sound or a count-in in it), and
        its own whoosh, at offset 0, is one of the group there. Either way it notes which
        tempos have a group as large as any (for ``_place_timed``).
        """
        if self._anchor is None or len(whooshes) < WHOOSH_TIMING_MIN:
            return {}
        key = (self._anchor, len(whooshes), whooshes[-1])
        if self._timing is not None and self._timing[0] == key:
            return self._timing[1]
        if self._approx:
            early, late = START_EARLY_SEC, START_LATE_SEC
        else:
            early = late = START_EARLY_SEC + START_LATE_SEC
        times = np.asarray(whooshes, dtype=np.float64)
        found: dict[int, tuple[int, float]] = {}
        for g, bar in enumerate(self._group_bar):
            period = self.whoosh_bars * bar
            r = times - (self._anchor + self._anchor_bars * bar)
            r = np.sort(r - period * np.round(r / period))
            r = r[(r >= -early) & (r <= late)]
            if len(r) < WHOOSH_TIMING_MIN:
                continue
            ends = np.searchsorted(r, r + WHOOSH_FIT_TOL, side="right")
            counts = ends - np.arange(len(r))
            size = int(counts.max())
            if size < WHOOSH_TIMING_MIN:
                continue
            offsets = (float(np.median(r[i:ends[i]])) for i in np.flatnonzero(counts == size))
            found[g] = (size, min(offsets, key=abs))
        most = max((size for size, _ in found.values()), default=0)
        timing = {g: offset for g, (size, offset) in found.items() if size == most or not self._approx}
        self._timing = (key, timing, frozenset(g for g, (size, _) in found.items() if size == most))
        return timing

    def _phase_shift(self, anchor: float, bar: float, detections: Sequence[Detection]) -> float | None:
        """How far the notes detected in a grid's LISTEN bars sit from its sixteenths
        (circular mean, within half a sixteenth); None while they do not agree.

        Thirty-second notes sit half a sixteenth off and only weaken the agreement: they
        point the opposite way, along the same line.
        """
        if len(detections) < PHASE_FIT_MIN_NOTES:
            return None
        key = (len(detections), detections[-1].t)
        if self._onsets is None or self._onsets[0] != key:
            self._onsets = (key, np.array([d.t - self.delta.get(d.key, 0.0) for d in detections], dtype=np.float64))
        s16 = bar / 16.0
        u = self._onsets[1] - anchor
        pos = np.mod(u, 2.0 * bar)
        keep = (u >= -2.0 * bar) & (pos >= (SLOT_OFFSET - 0.5) * s16) & (pos < (SLOT_OFFSET + 12.5) * s16)
        if int(keep.sum()) < PHASE_FIT_MIN_NOTES:
            return None
        theta = 2.0 * np.pi * pos[keep] / s16
        c, s = float(np.cos(theta).mean()), float(np.sin(theta).mean())
        if math.hypot(c, s) < PHASE_FIT_MIN_R:
            return None
        return math.atan2(s, c) / (2.0 * np.pi) * s16

    def _chart_shift(self, anchor: float, bar: float, detections: Sequence[Detection]) -> float | None:
        """Offset of the known chart's grid from an approximate start, from the host's notes.

        For every first round of the known charts, dropped or not (the offset must not
        hang on what the rounds it places scored), the detected notes (minus their key's
        ``delta``) are paired with the notes of the chart's rounds they could be, at
        offsets in the start's window (``START_EARLY_SEC`` before it to ``START_LATE_SEC``
        after); the offset the most pairs agree on (within ``CHART_SHIFT_TOL_SLOTS``) wins,
        less ``CHART_SHIFT_PULL`` per sixteenth from the start, plus a little for a first
        round a prior favours. None until ``CHART_SHIFT_MIN_NOTES`` notes agree.
        """
        if not self._known or len(detections) < CHART_SHIFT_MIN_NOTES:
            return None
        s16 = bar / 16.0
        tol = CHART_SHIFT_TOL_SLOTS * s16
        onsets = np.array([d.t - self.delta.get(d.key, 0.0) for d in detections], dtype=np.float64)
        u = onsets - anchor
        onsets = onsets[(u >= -START_EARLY_SEC) & (u < 2.0 * bar * CHART_SHIFT_ROUNDS + START_LATE_SEC)]
        if len(onsets) < CHART_SHIFT_MIN_NOTES:
            return None
        best: tuple[float, float] | None = None   # value, shift
        for c, first in ((c, f) for c in self._known for f in range(len(self.charts[c].rounds))):
            chart = self.charts[c]
            times: list[float] = []
            for n in range(CHART_SHIFT_ROUNDS):
                j = first + n
                if j >= len(chart.rounds):
                    break
                start = anchor + 2.0 * n * bar
                times.extend(start + (note.slot + SLOT_OFFSET) * s16 for note in chart.rounds[j].notes)
            if len(times) < CHART_SHIFT_MIN_NOTES:
                continue
            diff = (onsets[:, None] - np.array(times)[None, :]).ravel()
            cand = np.sort(diff[(diff >= -START_EARLY_SEC) & (diff <= START_LATE_SEC)])
            if len(cand) < CHART_SHIFT_MIN_NOTES:
                continue
            # Windows 2 tol wide over the sorted differences: the most pairs in one.
            ends = np.searchsorted(cand, cand + 2.0 * tol, side="right")
            counts = ends - np.arange(len(cand))
            bonus = 0.5 if self._prior[c][first] > 0.0 else 0.0
            for i in np.flatnonzero(counts >= CHART_SHIFT_MIN_NOTES):
                shift = float(cand[i:ends[i]].mean())
                value = float(counts[i]) - CHART_SHIFT_PULL * abs(shift) / s16 + bonus
                if best is None or value > best[0]:
                    best = (value, shift)
        return best[1] if best is not None else None

    def _start_check(self, anchor: float, bar: float, detections: Sequence[Detection]) -> float | None:
        """Whole sixteenths an exact start is off, from the known chart's opening notes.

        Only for the first rounds a prior favours (the card's first session: the chart's
        first round), dropped or not: rounds scored on a start a count off can drop the
        right one before its notes move the start. Each whole sixteenth within
        ``START_CHECK_SLOTS`` counts the chart's notes of ``CHART_SHIFT_ROUNDS`` rounds that
        have a detection (minus its key's ``delta``) within ``START_CHECK_TOL_SLOTS``; the
        best count moves the start when no other shift ties it, it beats the start's own
        count by ``START_CHECK_MARGIN`` and it reaches ``CHART_SHIFT_MIN_NOTES``. None
        otherwise.
        """
        if len(detections) < CHART_SHIFT_MIN_NOTES:
            return None
        firsts = [(c, int(f)) for c in self._known for f in np.flatnonzero(self._prior[c] > 0.0)]
        if not firsts:
            return None
        s16 = bar / 16.0
        # Two or more (checked above): the nearest-onset lookup compares two neighbours.
        onsets = np.sort(np.array([d.t - self.delta.get(d.key, 0.0) for d in detections], dtype=np.float64))
        tol = START_CHECK_TOL_SLOTS * s16
        counts = dict.fromkeys(range(-START_CHECK_SLOTS, START_CHECK_SLOTS + 1), 0)
        for c, first in firsts:
            chart = self.charts[c]
            times: list[float] = []
            for n in range(CHART_SHIFT_ROUNDS):
                j = first + n
                if j >= len(chart.rounds):
                    break
                times.extend(anchor + 2.0 * n * bar + (note.slot + SLOT_OFFSET) * s16 for note in chart.rounds[j].notes)
            notes = np.array(times, dtype=np.float64)
            for k in counts:
                predicted = notes + k * s16
                i = np.clip(np.searchsorted(onsets, predicted), 1, len(onsets) - 1)
                gap = np.minimum(np.abs(onsets[i] - predicted), np.abs(onsets[i - 1] - predicted))
                counts[k] = max(counts[k], int((gap <= tol).sum()))
        best = max(counts, key=counts.__getitem__)
        top = counts[best]
        # A tie moves nothing: a note or two of a beat-long figure fit two grids alike.
        if (
            best != 0
            and top >= max(counts[0] + START_CHECK_MARGIN, CHART_SHIFT_MIN_NOTES)
            and sum(n == top for n in counts.values()) == 1
        ):
            return best * s16
        return None

    def _columns(self, n: int, start: float, bar: float, evidence: Evidence) -> _Columns:
        s16 = bar / 16.0
        tol = KEY_SCORE_SLOTS * s16
        support = np.zeros(COLUMNS)
        final = np.zeros(COLUMNS, dtype=bool)
        scores: list[dict[str, float]] = []
        finals = {k: evidence.final_until(k) for k in KEYS}
        for col in range(COLUMNS):
            t = start + (col / 2.0 + SLOT_OFFSET) * s16
            s = {k: evidence.score(k, t + self.delta[k], tol) for k in KEYS}
            scores.append(s)
            support[col] = max(s.values())
            final[col] = all(finals[k] >= t + self.delta[k] + tol for k in KEYS)
        return _Columns(n, start, bar, support, final, scores)

    def _round_score(self, c: int, col: _Columns) -> FloatArray:
        """Round score of every hypothesis ``first`` of chart ``c`` for ``col``'s round."""
        n = col.round
        rows = self._presence[c]
        count = len(rows)
        out = np.full(count, -np.inf)
        firsts = np.arange(count)
        valid = firsts + n < count
        if not valid.any():
            return out
        pred = rows[firsts[valid] + n]
        heard = (col.support >= WEAK_SCORE) & col.final
        silent = (col.support < NO_EVIDENCE) & col.final
        loud = (col.support >= EXTRA_SCORE) & col.final & self._integer_cols
        hits = (pred & heard).sum(axis=1)
        misses = (pred & silent).sum(axis=1)
        extras = (~pred & loud).sum(axis=1)
        m = hits - MISS_PENALTY * misses - EXTRA_PENALTY * extras
        m = m - PATTERN_WEIGHT * self._pattern_cost(c, firsts[valid] + n, col, heard)
        out[valid] = m
        return out

    def _pattern_cost(self, c: int, rounds: NDArray[np.intp], col: _Columns, heard: BoolArray) -> FloatArray:
        """How much the best keys under each round's pattern lose to free per-note keys."""
        chart = self.charts[c]
        cost = np.zeros(len(rounds))
        for i, j in enumerate(rounds):
            notes = [n for n in chart.rounds[int(j)].notes if heard[int(round(n.slot * 2))]]
            if len(notes) < 2:
                continue
            scores = [col.scores[int(round(n.slot * 2))] for n in notes]
            pattern = "".join(n.cls for n in notes)
            mapping, _, _ = assign(scores, pattern)
            constrained = sum(s[mapping[n.cls]] for s, n in zip(scores, notes))
            free = sum(max(s.values()) for s in scores)
            cost[i] = max(0.0, free - constrained)
        return cost

    def _totals(self, c: int) -> FloatArray:
        total = self._prior[c].copy()
        total[~self._alive[c]] = -np.inf
        for m in self._round_scores[c].values():
            total = total + m
        return total

    def _prune(self, best: float, groups: set[int]) -> None:
        """Drop the hypotheses more than ``PRUNE`` below ``best``, in the tempo ``groups``
        that were scored: a tempo not placed yet holds only its priors, and a wrong tempo
        that happens to fit first must not end it before its own notes are scored."""
        for c in range(len(self.charts)):
            if self._group_of[c] in groups and self._alive[c].any():
                self._alive[c] &= self._totals(c) >= best - PRUNE

    def _plan(
        self,
        best: tuple[float, int, int],
        columns: dict[int, _Columns],
        evidence: Evidence,
        detections: Sequence[Detection],
        whooshes: Sequence[float],
    ) -> RoundPlan | None:
        best_total, c, first = best
        chart = self.charts[c]
        group = self._group_of[c]
        col = columns[group]
        n, start = col.round, col.start
        j = first + n
        rnd = chart.rounds[j]
        slots = tuple(x.slot for x in rnd.notes)
        runner = -np.inf   # best hypothesis with other slots
        others = -np.inf   # best other hypothesis
        candidates = 0
        for c2, chart2 in enumerate(self.charts):
            alive = self._alive[c2]
            g2 = self._group_of[c2]
            if not alive.any() or g2 not in columns:
                continue
            n2 = columns[g2].round
            total = self._totals(c2)
            for f in np.flatnonzero(alive):
                j2 = int(f) + n2
                if n2 < 0 or j2 >= len(chart2.rounds):
                    continue
                candidates += 1
                if (c2, int(f)) != (c, first):
                    others = max(others, float(total[f]))
                same = g2 == group and tuple(x.slot for x in chart2.rounds[j2].notes) == slots
                if not same:
                    runner = max(runner, float(total[f]))
        lead = best_total - runner
        if self._locked is not None and self._locked != (c, first):
            self._drop_lock()   # another hypothesis leads now
        cols = [int(round(s * 2)) for s in slots]
        heard = (col.support >= WEAK_SCORE) & col.final
        silent = (col.support < NO_EVIDENCE) & col.final
        loud = (col.support >= EXTRA_SCORE) & col.final & self._integer_cols
        pred = np.zeros(COLUMNS, dtype=bool)
        pred[cols] = True
        misses = int((pred & silent).sum())
        extras = int((~pred & loud).sum())
        provisional = not bool(col.final[pred | self._integer_cols].all())
        trusted = self._locked == (c, first) and self._fit is not None
        reason = ""
        if extras > MAX_EXTRAS:
            reason = "extras"
        elif not trusted and lead < DECIDE_LEAD:
            reason = "lead"
        elif not trusted and misses > MAX_MISSES:
            reason = "misses"
        elif not trusted and not (pred & heard).any():
            reason = "unheard"
        if reason:
            label = f"{chart.title} R{j + 1:02d}/{len(chart.rounds)}"
            self.rejection = Rejection(label, slots, reason, lead, misses, extras)
            return None
        self._take_lock(c, first, best_total - others)
        self.rejection = None
        s16 = col.bar / 16.0
        notes = [PlanNote(x.slot, x.cls, start + (x.slot + SLOT_OFFSET) * s16) for x in rnd.notes]
        notes.sort(key=lambda n: n.slot)
        plan = RoundPlan(
            chart=chart,
            chart_round=j,
            tracker_round=n,
            listen=start,
            bar=col.bar,
            notes=notes,
            locked=trusted,
            provisional=provisional,
            lead=lead,
            misses=misses,
            extras=extras,
            candidates=candidates,
        )
        self._match(plan, detections, whooshes)
        self.keys(plan, evidence)
        return plan

    def _note_heard(self, g: int, col: _Columns) -> None:
        """Keep whether any note the locked chart predicts in ``col``'s round was heard
        (``unheard_rounds``); rounds of other tempos, or without notes, say nothing."""
        if self._locked is None or self._group_of[self._locked[0]] != g:
            return
        c, first = self._locked
        j = first + col.round
        if not 0 <= j < len(self.charts[c].rounds):
            return
        pred = self._presence[c][j]
        if pred.any():
            self._heard[col.round] = bool((pred & (col.support >= WEAK_SCORE)).any())

    def _drop_lock(self) -> None:
        self._locked = None
        self._fit = None
        self._heard = {}

    def _take_lock(self, c: int, first: int, lead: float) -> None:
        """Lock a clear leader, only on a round its plan fits (``_plan`` drops the lock
        when another hypothesis leads): scored in ``LOCK_ROUNDS`` rounds, ``lead`` ahead of
        every other hypothesis by ``LOCK_LEAD``. A plan rejected for its notes must not
        lock (a misread card's prior can lead by that much): the lock would keep the card
        from being dropped (``_check_known``)."""
        if self._locked is not None:
            return
        rounds = sum(1 for m in self._round_scores[c].values() if np.isfinite(m[first]))
        if rounds >= LOCK_ROUNDS and lead >= LOCK_LEAD:
            self._locked = (c, first)
            self._fit = None
            self._heard = {}

    def _match(self, plan: RoundPlan, detections: Sequence[Detection], whooshes: Sequence[float]) -> None:
        """Mark heard notes and keep this round's fit points; refit a locked grid.

        Rounds whose plan used a grid origin more than half a sixteenth from this plan's
        lose their points (see Clock in the module docstring)."""
        tol = MATCH_TOL * plan.bar / 16.0
        used: set[int] = set()
        points: list[tuple[float, float]] = []
        dets = [(d.t - self.delta.get(d.key, 0.0), d) for d in detections]
        for note in plan.notes:
            best = None
            for i, (u, _d) in enumerate(dets):
                gap = abs(u - note.t)
                if i not in used and gap <= tol and (best is None or gap < best[0]):
                    best = (gap, i)
            if best is not None:
                used.add(best[1])
                note.heard = True
                if self.fit_notes:
                    points.append((2.0 * plan.tracker_round + (note.slot + SLOT_OFFSET) / 16.0, dets[best[1]][0]))
        for w in whooshes:
            if abs(w - plan.listen) <= WHOOSH_FIT_TOL:
                points.append((2.0 * plan.tracker_round, float(w)))
            elif self.whoosh_bars == 1 and abs(w - plan.listen - plan.bar) <= WHOOSH_FIT_TOL:
                points.append((2.0 * plan.tracker_round + 1.0, float(w)))   # the round's PLAY banner
        origin = plan.listen - 2.0 * plan.tracker_round * plan.bar
        self._points[plan.tracker_round] = (origin, points)
        half = 0.5 * plan.bar / 16.0
        self._points = {r: v for r, v in self._points.items() if abs(v[0] - origin) <= half}
        if self._locked is not None:
            self._refit()

    def _refit(self) -> None:
        if self._locked is None:
            return
        c, _first = self._locked
        prior_bar = self.charts[c].bar
        pts = [p for _, ps in self._points.values() for p in ps]
        if len(pts) < FIT_MIN_POINTS:
            return
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        anchor, bar = self._solve(x, y, prior_bar)
        keep = np.abs(y - (anchor + bar * x)) <= FIT_OUTLIER
        if keep.sum() >= FIT_MIN_POINTS and not keep.all():
            anchor, bar = self._solve(x[keep], y[keep], prior_bar)
        if abs(bar / prior_bar - 1.0) <= 0.01:
            self._fit = (anchor, bar)

    @staticmethod
    def _solve(x: FloatArray, y: FloatArray, prior_bar: float) -> tuple[float, float]:
        """Least squares ``y = anchor + bar x`` with a pull of ``bar`` toward the chart's."""
        n = float(len(x))
        sx, sy = float(x.sum()), float(y.sum())
        sxx, sxy = float((x * x).sum()), float((x * y).sum())
        lam = FIT_PRIOR_WEIGHT
        det = n * (sxx + lam) - sx * sx
        if det <= 0.0:
            return float(y.mean() - prior_bar * x.mean()), prior_bar
        bar = (n * (sxy + lam * prior_bar) - sx * sy) / det
        anchor = (sy - bar * sx) / n
        return float(anchor), float(bar)
