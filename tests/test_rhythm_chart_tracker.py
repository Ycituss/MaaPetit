"""Offline tests for live chart alignment (``obsyc.agent.rhythm_chart_tracker``)."""
from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field

from obsyc.agent import rhythm_charts as rc
from obsyc.agent.rhythm_chart_tracker import PRUNE, ChartTracker, RoundPlan

LIBRARY = rc.load_library()


def chart(number: int) -> rc.Chart:
    return LIBRARY.charts[number - 1]


@dataclass(frozen=True)
class Det:
    t: float
    key: str


@dataclass
class FakeEvidence:
    """Key scores as the detector pools them: a peak per sound at its detection time."""

    events: dict[str, list[tuple[float, float]]] = field(
        default_factory=lambda: {k: [] for k in rc.KEYS})
    final: float = math.inf

    def add(self, key: str, t: float, score: float) -> None:
        self.events[key].append((t, score))

    def score(self, key: str, t: float, tol: float) -> float:
        return max((s for u, s in self.events[key] if abs(u - t) <= tol), default=0.0)

    def final_until(self, key: str) -> float:
        return self.final


@dataclass
class Song:
    evidence: FakeEvidence
    detections: list[Det]
    listens: list[float]
    truth: list[list[tuple[float, str]]]   # per round: (slot, key)


def play(c: rc.Chart, origin: float = 50.0, first: int = 0, rounds: int | None = None, *,
         seed: int = 1, jitter: float = 0.004, late: dict[int, float] | None = None,
         quiet: dict[tuple[int, float], float] | None = None) -> Song:
    """Simulate the LISTEN bars of ``c`` from chart round ``first``, keys drawn per round."""
    rng = random.Random(seed)
    ev = FakeEvidence()
    dets: list[Det] = []
    listens: list[float] = []
    truth: list[list[tuple[float, str]]] = []
    last = len(c.rounds) if rounds is None else min(len(c.rounds), first + rounds)
    for n, j in enumerate(range(first, last)):
        listen = origin + 2 * n * c.bar
        listens.append(listen)
        rnd = c.rounds[j]
        mapping = dict(zip(rnd.classes(), rng.sample(rc.KEYS, len(rnd.classes()))))
        shift = (late or {}).get(n, 0.0)
        keys = []
        for note in rnd.notes:
            k = mapping[note.cls]
            g = listen + (note.slot + rc.SLOT_OFFSET) * c.bar / 16 + shift
            t = g + rc.DELTA[k] + rng.uniform(-jitter, jitter)
            score = (quiet or {}).get((n, note.slot), 0.72)
            ev.add(k, t, score)
            for other in rc.KEYS:
                if other != k:
                    ev.add(other, g + rc.DELTA[other], 0.22)
            if score >= 0.55:
                dets.append(Det(t, k))
            keys.append((note.slot, k))
        truth.append(keys)
    return Song(ev, dets, listens, truth)


def run(tracker: ChartTracker, song: Song, phase_error: float = 0.003) -> list[RoundPlan | None]:
    plans = []
    for listen in song.listens:
        plans.append(tracker.evaluate(listen + phase_error, song.evidence, song.detections, song.listens))
    return plans


class TrackerTest(unittest.TestCase):
    def assert_plan_matches(self, plan: RoundPlan, truth: list[tuple[float, str]], listen: float,
                            bar: float, tol: float = 0.004) -> None:
        self.assertEqual([n.slot for n in plan.notes], [s for s, _ in truth])
        self.assertEqual([n.key for n in plan.notes], [k for _, k in truth])
        for note in plan.notes:
            self.assertAlmostEqual(note.t, listen + (note.slot + rc.SLOT_OFFSET) * bar / 16, delta=tol)

    def test_locks_the_chart_from_the_song_start(self) -> None:
        c = chart(3)
        song = play(c)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        plans = run(tracker, song)
        for n, plan in enumerate(plans):
            with self.subTest(round=n + 1):
                self.assertIsNotNone(plan)
                assert plan is not None
                self.assertIs(plan.chart, c)
                self.assertEqual(plan.chart_round, n)
                self.assert_plan_matches(plan, song.truth[n], song.listens[n], c.bar, tol=0.006)
        locked = tracker.locked
        self.assertIsNotNone(locked)
        assert locked is not None
        self.assertEqual((locked[0].number, locked[1]), (3, 0))
        grid = tracker.grid()
        assert grid is not None
        self.assertAlmostEqual(grid[0], song.listens[0], delta=0.002)
        self.assertAlmostEqual(grid[1], c.bar, delta=0.0005)
        self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.0005)
        end = tracker.song_end()
        assert end is not None
        self.assertAlmostEqual(end, song.listens[0] + 2 * len(c.rounds) * c.bar, delta=0.02)

    def test_every_chart_is_followed_from_its_start(self) -> None:
        for c in LIBRARY.charts:
            with self.subTest(chart=c.title):
                song = play(c, seed=c.number)
                tracker = ChartTracker(LIBRARY)
                tracker.note_countdown(c.bar / (8 if c.count_in and c.count_in[-1] > -0.5 else 4))
                plans = run(tracker, song)
                missing = [n + 1 for n, p in enumerate(plans) if p is None]
                self.assertLessEqual(len(missing), 1, missing)
                for n, plan in enumerate(plans):
                    if plan is not None:
                        self.assertEqual([x.slot for x in plan.notes], [s for s, _ in song.truth[n]], n + 1)
                        self.assertEqual([x.key for x in plan.notes], [k for _, k in song.truth[n]], n + 1)
                locked = tracker.locked
                self.assertIsNotNone(locked)
                assert locked is not None
                self.assertIs(locked[0], c)

    def test_joining_mid_song_never_plans_wrong_slots(self) -> None:
        c = chart(21)
        song = play(c, first=6, seed=4)
        tracker = ChartTracker(LIBRARY)
        plans = run(tracker, song)
        planned = 0
        for n, plan in enumerate(plans):
            if plan is not None:
                planned += 1
                self.assertEqual([x.slot for x in plan.notes], [s for s, _ in song.truth[n]], n + 1)
        self.assertGreaterEqual(planned, len(plans) - 3)
        locked = tracker.locked
        assert locked is not None
        self.assertEqual((locked[0].number, locked[1]), (21, 6))

    def test_a_silent_note_is_still_replayed(self) -> None:
        c = chart(3)
        quiet_round = 6
        slot = c.rounds[quiet_round].notes[1].slot
        song = play(c, quiet={(quiet_round, slot): 0.2})
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        plan = run(tracker, song)[quiet_round]
        assert plan is not None
        self.assertIn(slot, [x.slot for x in plan.notes])
        self.assertFalse(next(x for x in plan.notes if x.slot == slot).heard)
        self.assertEqual(plan.misses, 1)

    def test_same_tempo_songs_are_told_apart(self) -> None:
        for number in (19, 20, 21, 22, 23, 24):
            c = chart(number)
            with self.subTest(chart=c.title):
                song = play(c, seed=number + 10)
                tracker = ChartTracker(LIBRARY)
                tracker.note_countdown(c.bar / 4)
                plans = run(tracker, song)
                for n, plan in enumerate(plans):
                    if plan is not None:
                        self.assertEqual([x.slot for x in plan.notes], [s for s, _ in song.truth[n]])
                locked = tracker.locked
                assert locked is not None
                self.assertIs(locked[0], c)

    def test_a_late_host_round_does_not_move_the_grid(self) -> None:
        c = chart(3)
        song = play(c, late={7: 0.05})
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        plans = run(tracker, song)
        plan = plans[7]
        assert plan is not None
        self.assertTrue(plan.locked)
        # Positions stay on the grid; the keys are read from the late sounds.
        self.assert_plan_matches(plan, song.truth[7], song.listens[7], c.bar, tol=0.006)
        grid = tracker.grid()
        assert grid is not None
        self.assertAlmostEqual(grid[0], song.listens[0], delta=0.002)
        self.assertAlmostEqual(grid[1], c.bar, delta=0.0005)
        later = plans[8]
        assert later is not None
        self.assert_plan_matches(later, song.truth[8], song.listens[8], c.bar, tol=0.006)

    def test_confident_audio_overrules_the_pattern(self) -> None:
        c = chart(3)   # round 1 is XYXY
        song = play(c, rounds=1)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        plan = tracker.evaluate(song.listens[0], song.evidence, song.detections)
        assert plan is not None
        self.assertEqual(plan.pattern, "XYXY")
        self.assertFalse(plan.conflict)
        # Make the third note (class X) clearly a third key.
        keys = [k for _, k in song.truth[0]]
        third = next(k for k in rc.KEYS if k not in keys[:2])
        g = song.listens[0] + (plan.notes[2].slot + rc.SLOT_OFFSET) * c.bar / 16
        song.evidence.add(third, g + rc.DELTA[third], 0.95)
        tracker.keys(plan, song.evidence)
        self.assertTrue(plan.conflict)
        self.assertEqual(plan.notes[2].key, third)
        self.assertEqual(plan.notes[0].key, keys[0])

    def test_an_unknown_song_gets_no_plan(self) -> None:
        ev = FakeEvidence()
        bar = 2.5
        rng = random.Random(3)
        listens = []
        for n in range(6):
            listen = 10.0 + 2 * n * bar
            listens.append(listen)
            for slot in sorted(rng.sample(range(12), 4)):
                k = rng.choice(rc.KEYS)
                ev.add(k, listen + (slot + 4) * bar / 16 + rc.DELTA[k], 0.7)
        tracker = ChartTracker(LIBRARY)
        plans = [tracker.evaluate(listen, ev) for listen in listens]
        self.assertTrue(all(p is None for p in plans), [p.label for p in plans if p])
        self.assertIsNone(tracker.locked)

    def test_plan_is_provisional_until_its_evidence_is_complete(self) -> None:
        c = chart(3)
        song = play(c, rounds=1)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        listen = song.listens[0]
        song.evidence.final = listen + 0.7 * c.bar
        early = tracker.evaluate(listen, song.evidence, song.detections)
        self.assertTrue(early is None or early.provisional)
        song.evidence.final = math.inf
        plan = tracker.evaluate(listen, song.evidence, song.detections)
        assert plan is not None
        self.assertFalse(plan.provisional)
        self.assert_plan_matches(plan, song.truth[0], listen, c.bar)

    def test_tempo_is_known_once_one_tempo_is_left(self) -> None:
        c = chart(12)
        song = play(c, rounds=4)
        tracker = ChartTracker(LIBRARY)
        self.assertIsNone(tracker.tempo())
        run(tracker, song)
        self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)

    def test_a_countdown_gives_the_tempo_before_the_first_round(self) -> None:
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(chart(5).bar / 8)   # the slow songs count in on half beats
        self.assertAlmostEqual(tracker.tempo() or 0.0, chart(5).bar, delta=0.001)
        tracker.reset()
        tracker.note_countdown(0.3)                 # fits no tempo
        self.assertIsNone(tracker.tempo())

    def test_a_countdown_spacing_says_how_many_counts_make_a_bar(self) -> None:
        tracker = ChartTracker(LIBRARY)
        for c in LIBRARY.charts:
            half = bool(c.count_in) and c.count_in[-1] > -0.5   # the last beep on the whoosh
            with self.subTest(chart=c.number):
                self.assertEqual(tracker.countdown_counts(c.bar / (8 if half else 4)), 8 if half else 4)
        for period in (None, 0.0, 0.3, 0.6):        # fits no tempo either way
            self.assertIsNone(tracker.countdown_counts(period))

    def test_a_countdown_tempo_whose_charts_are_all_dropped_is_no_tempo(self) -> None:
        # A misheard 3-2-1 fitted one tempo alone; once the rounds have ruled out all
        # of its charts, it must not keep driving the phase clock.
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(chart(12).bar / 4)
        self.assertAlmostEqual(tracker.tempo() or 0.0, chart(12).bar, delta=0.002)
        for c, alive in zip(tracker.charts, tracker._alive):
            if abs(c.bar / chart(12).bar - 1.0) < 0.01:
                alive[:] = False
        self.assertIsNone(tracker.tempo())

    def test_pruning_spares_tempos_not_placed_yet(self) -> None:
        # On a banner start only the tempos whose grid the notes placed are scored. One
        # that fits by chance and leads by more than PRUNE (a prior gives the lead here)
        # must not end the others, which hold only their priors until their own notes are
        # scored.
        c = chart(12)
        song = play(c, rounds=5, seed=3)
        tracker = ChartTracker(LIBRARY)
        tracker.begin(song.listens[0])
        own = tracker._group_of[c.number - 1]
        real = tracker._grid_of

        def only_own(group: int, whooshes, detections):
            anchor, bar, placed = real(group, whooshes, detections)
            return anchor, bar, placed and group == own

        tracker._grid_of = only_own   # type: ignore[method-assign]
        tracker._prior[c.number - 1][0] += PRUNE
        song.evidence.final = song.listens[-1] + 2 * c.bar
        tracker.advance(song.evidence)
        mine = [i for i in range(len(tracker.charts)) if tracker._group_of[i] == own]
        others = [i for i in range(len(tracker.charts)) if tracker._group_of[i] != own]
        self.assertGreater(max(float(max(tracker._totals(i))) for i in mine), PRUNE)
        self.assertTrue(others)
        self.assertTrue(all(tracker._alive[i].any() for i in others))
        self.assertTrue(tracker._alive[c.number - 1][0])
        self.assertFalse(all(tracker._alive[i].all() for i in mine))   # pruned where scored

    def test_rounds_settle_the_tempo_on_their_own_clock(self) -> None:
        # No countdown, whooshes masked, and the session never asks: scoring each
        # tempo's rounds as their evidence completes still leaves one tempo.
        c = chart(12)
        song = play(c, rounds=6, seed=5)
        tracker = ChartTracker(LIBRARY)
        tracker.begin(song.listens[0])
        known_at = None
        t = song.listens[0]
        while t < song.listens[-1] + 2 * c.bar:
            song.evidence.final = t
            tracker.advance(song.evidence)
            if known_at is None and tracker.tempo() is not None:
                known_at = t
            t += 0.1
        self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)
        assert known_at is not None
        self.assertLess(known_at, song.listens[3])

    def test_a_drifting_session_clock_does_not_shift_the_columns(self) -> None:
        # The session's bar is 0.1 s too long and the whooshes are masked: its LISTEN
        # starts drift 0.2 s a round, but each round stays on the chart's own grid.
        c = chart(3)
        song = play(c, rounds=5, seed=6)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        tracker.begin(song.listens[0])
        planned = 0
        for n, listen in enumerate(song.listens):
            drift = 0.2 * n
            plan = tracker.evaluate(listen + drift, song.evidence, song.detections)
            if plan is None:
                continue
            planned += 1
            self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
            self.assertAlmostEqual(plan.correction, -drift, delta=0.006)
        self.assertGreaterEqual(planned, 4)

    def test_a_round_without_a_plan_says_why(self) -> None:
        tracker = ChartTracker(LIBRARY)
        self.assertIsNone(tracker.evaluate(10.0, FakeEvidence()))   # nothing heard
        rejection = tracker.rejection
        assert rejection is not None
        self.assertIn(rejection.reason, ("lead", "misses", "unheard"))
        self.assertTrue(rejection.label)
        c = chart(3)
        song = play(c, rounds=2, seed=2)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        self.assertIsNotNone(run(tracker, song)[-1])
        self.assertIsNone(tracker.rejection)

    def test_a_banner_start_places_each_grid_from_the_notes(self) -> None:
        # The whoosh was masked: the first LISTEN start is the banner's, tens of ms off.
        # No round is scored on it; the notes' sixteenth phases place the grid.
        for number, error in ((12, 0.045), (8, -0.06)):
            with self.subTest(chart=number, error=error):
                c = chart(number)
                song = play(c, rounds=6, seed=7)
                tracker = ChartTracker(LIBRARY)
                start = song.listens[0] + error
                tracker.begin(start, approximate=True)
                first_note = min(d.t for d in song.detections)
                self.assertIsNone(tracker.evaluate(start, song.evidence, [d for d in song.detections if d.t <= first_note]))
                rejection = tracker.rejection
                assert rejection is not None
                self.assertEqual(rejection.reason, "unplaced")
                t = song.listens[0]
                while t < song.listens[-1] + 2 * c.bar:
                    song.evidence.final = t
                    tracker.advance(song.evidence, (), [d for d in song.detections if d.t <= t])
                    t += 0.1
                self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)
                grid = tracker.clock((), song.detections)
                assert grid is not None
                self.assertAlmostEqual(grid[0], song.listens[0], delta=0.005)
                planned = 0
                for n, listen in enumerate(song.listens):
                    plan = tracker.evaluate(listen + error, song.evidence, song.detections)
                    if plan is not None:
                        planned += 1
                        self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
                self.assertGreaterEqual(planned, 4)

    def test_a_play_banner_start_tracks_from_the_next_round(self) -> None:
        # The session began 30 ms into a PLAY bar; that round's LISTEN bar was not all
        # heard, so tracker round 0 is the next one, also in the card's first session.
        c = chart(3)
        for known in (False, True):
            with self.subTest(known=known):
                song = play(c, rounds=6, seed=8)
                tracker = ChartTracker(LIBRARY)
                if known:
                    tracker.know([3], from_start=True)
                tracker.begin(song.listens[0] + c.bar + 0.03, play=True, approximate=True)
                t = song.listens[0]
                while t < song.listens[-1] + 2 * c.bar:
                    song.evidence.final = t
                    tracker.advance(song.evidence, (), [d for d in song.detections if d.t <= t])
                    t += 0.1
                planned = 0
                for n, listen in enumerate(song.listens[1:], start=1):
                    plan = tracker.evaluate(listen + 0.03, song.evidence, song.detections)
                    if plan is None:
                        continue
                    planned += 1
                    self.assertEqual((plan.chart_round, plan.tracker_round), (n, n - 1))
                    self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
                self.assertGreaterEqual(planned, 3)

    def test_a_play_banner_start_moves_the_first_round_prior_to_the_next_round(self) -> None:
        # A countdown before the song, or the card's first session: the song's first round
        # is the one the session began in, tracker round 0 from a whoosh and the round
        # before it from a PLAY banner.
        c = LIBRARY.charts.index(chart(21))
        for on_play, favoured in ((False, 0), (True, 1)):
            for heard in ("card", "countdown"):
                with self.subTest(play=on_play, heard=heard):
                    tracker = ChartTracker(LIBRARY)
                    if heard == "card":
                        tracker.know([21], from_start=True)
                    else:
                        tracker.note_countdown(chart(21).bar / 4.0)
                    tracker.begin(50.0, play=on_play, approximate=on_play)
                    self.assertEqual([f for f, p in enumerate(tracker._prior[c]) if p > 0.0], [favoured])

    def test_a_known_chart_is_followed_from_its_first_round(self) -> None:
        c = chart(21)
        song = play(c, rounds=6, seed=21)
        tracker = ChartTracker(LIBRARY)
        self.assertTrue(tracker.know([21], from_start=True))
        self.assertEqual(tracker.known, (c,))
        self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)   # before any round
        plans = run(tracker, song)
        for n, plan in enumerate(plans):
            with self.subTest(round=n + 1):
                assert plan is not None
                self.assertEqual((plan.chart, plan.chart_round), (c, n))
                self.assert_plan_matches(plan, song.truth[n], song.listens[n], c.bar, tol=0.006)
        self.assertEqual(tracker.known, (c,))

    def test_know_takes_charts_of_one_tempo_it_has(self) -> None:
        tracker = ChartTracker(LIBRARY)
        self.assertFalse(tracker.know([99]))
        self.assertFalse(tracker.know([3, 21]))   # two tempos: nothing changes
        self.assertEqual(tracker.known, ())
        self.assertIsNone(tracker.tempo())
        self.assertTrue(tracker.know([19, 20, 21]))   # the card's level was not read
        self.assertEqual([x.number for x in tracker.known], [19, 20, 21])
        tracker.reset()
        self.assertEqual(tracker.known, ())

    def test_a_known_chart_places_a_banner_start_from_its_first_round(self) -> None:
        # The whoosh was masked and the banner start is off, by more than half a sixteenth
        # (60 ms here), where the notes' sixteenth phases alone would put the grid a whole
        # sixteenth off, up to a banner seen 0.27 s late (2.2 sixteenths). The known chart's
        # notes place it from round 1. Seen 0.4 s late, the start's window also holds the
        # opening figure's repeat three sixteenths on, which round 1's notes alone favour
        # (it is nearer the start); round 2's notes place the grid, and it moves.
        c = chart(21)
        for error in (-0.10, -0.05, 0.0, 0.05, 0.27, 0.40):
            with self.subTest(error=error):
                song = play(c, rounds=5, seed=31)
                tracker = ChartTracker(LIBRARY)
                tracker.know([21], from_start=True)
                tracker.begin(song.listens[0] + error, approximate=True)
                planned = []
                for n, listen in enumerate(song.listens):
                    end = listen + c.bar + 0.1   # the LISTEN bar's evidence is complete
                    song.evidence.final = end
                    plan = tracker.evaluate(listen + error, song.evidence, [d for d in song.detections if d.t <= end])
                    if plan is not None and (n > 0 or error < 0.3):
                        planned.append(n)
                        self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
                rounds = list(range(len(song.listens)))
                self.assertEqual(planned, rounds if error < 0.3 else rounds[1:])

    def test_whooshes_time_a_banner_start_seen_late(self) -> None:
        # The first whoosh was masked and the banner seen late: the notes' phases put the
        # grid a whole sixteenth or more off (2.4 sixteenths late on chart 12, 1.5 on chart
        # 6), and rounds 1-2 are scored there. Once the whooshes of rounds 2 and 3 agree,
        # they time it: only their tempo takes part, the rounds are scored again on the
        # moved grid, and every round from round 3 is planned from the chart.
        for number, error in ((12, 0.27), (12, 0.45), (6, 0.27), (6, -0.12)):
            with self.subTest(chart=number, error=error):
                c = chart(number)
                song = play(c, rounds=7, seed=number)
                whooshes = song.listens[1:]
                tracker = ChartTracker(LIBRARY)
                tracker.begin(song.listens[0] + error, approximate=True)
                t = song.listens[0]
                for n, listen in enumerate(song.listens):
                    end = listen + c.bar + 0.1   # the LISTEN bar's evidence is complete
                    while t < end:   # the session's phase polls
                        t += 0.05
                        song.evidence.final = t
                        heard = [w for w in whooshes if w <= t]
                        tracker.advance(song.evidence, heard, [d for d in song.detections if d.t <= t])
                        if len(heard) == 1:
                            self.assertEqual(tracker._whoosh_timing(heard), {})   # one times nothing
                        elif len(heard) == 2 and tracker.locked is None:
                            self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)
                    heard = [w for w in whooshes if w <= end]
                    plan = tracker.evaluate(listen + error, song.evidence, [d for d in song.detections if d.t <= end], heard)
                    if n >= 2:
                        assert plan is not None, n + 1
                        self.assertIs(plan.chart, c)
                        self.assertEqual(plan.chart_round, n)
                        self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
                grid = tracker.clock(whooshes, song.detections)
                assert grid is not None
                self.assertAlmostEqual(grid[0], song.listens[0], delta=0.003)

    def test_whooshes_move_an_exact_start_a_count_off(self) -> None:
        # No card: a slow song's first session started from the whoosh-shaped sound half a
        # beat after its masked first whoosh (two sixteenths late), or a count-in read one
        # count off (a beat on a fast song). Once the whooshes of rounds 2 and 3 agree on
        # the true start, more of them than on the start, the grid moves there, and every
        # round from round 3 is planned from the chart.
        for number, k, cue in ((6, 2, True), (12, -4, False), (21, 4, False)):
            with self.subTest(chart=number, sixteenths=k):
                c = chart(number)
                s16 = c.bar / 16
                song = play(c, rounds=7, seed=number + 1)
                start = song.listens[0] + k * s16
                whooshes = ([start] if cue else []) + song.listens[1:]
                tracker = ChartTracker(LIBRARY)
                tracker.begin(start)
                t = song.listens[0]
                for n, listen in enumerate(song.listens):
                    end = listen + c.bar + 0.1
                    while t < end:
                        t += 0.05
                        song.evidence.final = t
                        heard = [w for w in whooshes if w <= t]
                        tracker.advance(song.evidence, heard, [d for d in song.detections if d.t <= t])
                    heard = [w for w in whooshes if w <= end]
                    plan = tracker.evaluate(listen + k * s16, song.evidence, [d for d in song.detections if d.t <= end], heard)
                    if n >= 2:
                        assert plan is not None, n + 1
                        self.assertIs(plan.chart, c)
                        self.assertEqual(plan.chart_round, n)
                        self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
                grid = tracker.clock(whooshes, song.detections)
                assert grid is not None
                self.assertAlmostEqual(grid[0], song.listens[0], delta=0.003)

    def test_an_exact_start_stays_where_its_whooshes_agree(self) -> None:
        # A right whoosh start, one more whoosh on it, and two whoosh-shaped sounds that
        # agree elsewhere in the window: no more of them than on the start, which keeps
        # its place.
        c = chart(21)
        tracker = ChartTracker(LIBRARY)
        tracker.begin(50.0)
        group = tracker._group_of[LIBRARY.charts.index(c)]
        whooshes = [50.0, 50.0 + 2 * c.bar + 0.004, 50.0 + 4 * c.bar - 0.3, 50.0 + 6 * c.bar - 0.29]
        self.assertAlmostEqual(tracker._whoosh_timing(whooshes)[group], 0.002, delta=0.001)

    def test_a_lone_whoosh_shaped_sound_does_not_time_a_banner_start(self) -> None:
        # Half a beat after a slow song's masked first whoosh a sound passes for one: with
        # a banner seen 0.27 s late it falls in the start's window. It agrees with no real
        # whoosh of its tempo, so only the next two time the start, where the whooshes are.
        # On another tempo it happens to agree with one of them (a pair as large as the
        # real one): both tempos take part until a third whoosh agrees with the real pair.
        c = chart(6)
        origin = 50.0
        tracker = ChartTracker(LIBRARY)
        tracker.begin(origin + 0.27, approximate=True)
        cue = origin + 2 * c.bar / 16
        real = [origin + 2 * c.bar, origin + 4 * c.bar, origin + 6 * c.bar]
        group = tracker._group_of[LIBRARY.charts.index(c)]
        self.assertEqual(tracker._whoosh_timing([cue]), {})
        self.assertEqual(tracker._whoosh_timing([cue, real[0]]), {})
        timing = tracker._whoosh_timing([cue, *real[:2]])
        self.assertIn(group, timing)
        self.assertAlmostEqual(timing[group], -0.27, delta=0.005)
        timing = tracker._whoosh_timing([cue, *real])
        self.assertEqual(list(timing), [group])
        self.assertAlmostEqual(timing[group], -0.27, delta=0.005)

    def test_whooshes_that_time_a_locked_tempo_elsewhere_drop_the_lock(self) -> None:
        # No card: a slow song's first session started from the whoosh-shaped sound half a
        # beat after its masked first whoosh (two sixteenths late), and the music masks the
        # whooshes up to round 5. On the late grid another chart's rounds fit the shifted
        # notes, and one is locked and fitted there before the whooshes can time the start.
        # Once those of rounds 5 and 6 agree on the true start, the lock is dropped, and
        # every round from round 6 is planned from the chart on the true grid.
        c = chart(6)
        s16 = c.bar / 16
        song = play(c, rounds=10, seed=106)
        start = song.listens[0] + 2 * s16
        whooshes = [start] + song.listens[4:]
        tracker = ChartTracker(LIBRARY)
        tracker.begin(start)
        t = song.listens[0]
        locked_late = False
        for n, listen in enumerate(song.listens):
            end = listen + c.bar + 0.1
            while t < end:   # the session's phase polls
                t += 0.05
                song.evidence.final = t
                heard = [w for w in whooshes if w <= t]
                tracker.advance(song.evidence, heard, [d for d in song.detections if d.t <= t])
            heard = [w for w in whooshes if w <= end]
            plan = tracker.evaluate(listen + 2 * s16, song.evidence, [d for d in song.detections if d.t <= end], heard)
            fit = tracker.grid()
            if n < 5 and fit is not None:
                locked_late = locked_late or abs(fit[0] - song.listens[0]) >= 0.5 * s16
            if n >= 5:
                assert plan is not None, n + 1
                self.assertIs(plan.chart, c)
                self.assertEqual(plan.chart_round, n)
                self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)
        self.assertTrue(locked_late)
        grid = tracker.clock(whooshes, song.detections)
        assert grid is not None
        self.assertAlmostEqual(grid[0], song.listens[0], delta=0.003)

    def test_whooshes_agreeing_by_chance_do_not_bring_back_a_dropped_tempo(self) -> None:
        # Vision's tracker on an exact start with no card: banners every bar. By round 6 the
        # 1.818 s tempo is dropped. Four whooshes that agree on its grid, 0.3 s into its rounds
        # (more than its banners do: every fifth banner of this 2.182 s song falls back on
        # it), time it too, as an exact start keeps every tempo whooshes agree on; but far
        # fewer agree there than on the tempo playing, so its hypotheses stay dropped rather
        # than come back scored on one round alone.
        c = chart(3)
        song = play(c, rounds=6, seed=7)
        banners = sorted([*song.listens, *(t + c.bar for t in song.listens)])
        tracker = ChartTracker(LIBRARY, whoosh_bars=1, fit_notes=False)
        tracker.begin(song.listens[0])
        for listen in song.listens:
            seen = [b for b in banners if b <= listen + c.bar + 0.001]
            tracker.evaluate(listen + 0.003, song.evidence, song.detections, seen)
        playing = tracker._group_of[LIBRARY.charts.index(c)]
        g = tracker._group_of[LIBRARY.charts.index(chart(10))]   # 1.818 s bars
        self.assertTrue(tracker._group_alive(playing))
        self.assertFalse(tracker._group_alive(g))
        bar = tracker._group_bar[g]
        assert tracker._anchor is not None
        chance = [tracker._anchor + k * bar + 0.3 for k in (40, 41, 42, 43)]
        whooshes = sorted(banners + chance)
        timing = tracker._whoosh_timing(whooshes)
        self.assertAlmostEqual(timing[g], 0.3, delta=0.001)
        tracker._place_timed(whooshes, song.detections)
        self.assertFalse(tracker._group_alive(g))
        self.assertTrue(tracker._group_alive(playing))

    def test_known_opening_notes_move_an_exact_start_a_count_off(self) -> None:
        # A whoosh or count-in start a whole count off: a cue-shaped sound half a beat
        # after a masked first whoosh (+2 sixteenths), or a count-in read one count off
        # (half a beat or a beat, either way). The first round's notes move it, once
        # enough of them disagree, straight to the truth; every round is then planned.
        c = chart(6)
        s16 = c.bar / 16
        for k in (-4, -2, 2, 4):
            with self.subTest(sixteenths=k):
                song = play(c, rounds=5, seed=61)
                tracker = ChartTracker(LIBRARY)
                tracker.know([6], from_start=True)
                tracker.begin(song.listens[0] + k * s16)
                placed = []
                for i in range(len(song.truth[0]) + 1):     # round 1's notes one by one
                    grid = tracker.clock((), song.detections[:i])
                    assert grid is not None
                    # Two decimals: the tracker moves by its tempo's sixteenths, not the chart's.
                    placed.append(round((grid[0] - song.listens[0]) / s16, 2))
                self.assertEqual(placed[0], k)
                self.assertEqual(placed[-1], 0.0)
                self.assertEqual(set(placed), {k, 0.0})
                for n, listen in enumerate(song.listens):
                    end = listen + c.bar + 0.1
                    song.evidence.final = end
                    plan = tracker.evaluate(listen + k * s16, song.evidence, [d for d in song.detections if d.t <= end])
                    assert plan is not None
                    self.assertEqual(plan.chart_round, n)
                    self.assert_plan_matches(plan, song.truth[n], listen, c.bar, tol=0.006)

    def test_a_round_planned_before_the_start_moved_leaves_the_fit(self) -> None:
        # A start a beat early on a chart that opens with the same beat-long figure twice:
        # only round 2's notes move it, so round 1 is planned on the early grid (its notes
        # matched a beat off). The lock in round 2 fits only the rounds on the moved grid.
        c = chart(5)
        s16 = c.bar / 16
        song = play(c, rounds=6, seed=63)
        tracker = ChartTracker(LIBRARY)
        tracker.know([5], from_start=True)
        tracker.begin(song.listens[0] - 4 * s16)
        plans = []
        for listen in song.listens:
            end = listen + c.bar + 0.1
            song.evidence.final = end
            plans.append(tracker.evaluate(listen, song.evidence, [d for d in song.detections if d.t <= end]))
        early = plans[0]
        assert early is not None
        self.assertAlmostEqual(early.listen, song.listens[0] - 4 * s16, delta=1e-6)
        for n in range(1, len(plans)):
            with self.subTest(round=n + 1):
                plan = plans[n]
                assert plan is not None
                self.assert_plan_matches(plan, song.truth[n], song.listens[n], c.bar, tol=0.006)
        self.assertIsNotNone(tracker.locked)
        grid = tracker.grid()
        assert grid is not None
        self.assertAlmostEqual(grid[0], song.listens[0], delta=0.003)

    def test_rounds_scored_before_the_start_moved_are_scored_again(self) -> None:
        # A start two sixteenths late whose first note the music masks: the two notes left
        # fit two shifts alike, so only round 2's notes move it. Round 1, scored on the late
        # grid as the session polls, dropped the chart's first round; once the start moves
        # it is scored again, and every later round is planned from the first round.
        c = chart(5)
        s16 = c.bar / 16
        song = play(c, rounds=6, seed=64, quiet={(0, 0): 0.2})
        tracker = ChartTracker(LIBRARY)
        tracker.know([5], from_start=True)
        tracker.begin(song.listens[0] + 2 * s16)
        plans = []
        t = song.listens[0]
        for listen in song.listens:
            end = listen + c.bar + 0.1
            while t < end:   # the session's phase polls
                t += 0.05
                song.evidence.final = t
                tracker.advance(song.evidence, (), [d for d in song.detections if d.t <= t])
            plans.append(tracker.evaluate(listen + 2 * s16, song.evidence, [d for d in song.detections if d.t <= end]))
        for n in range(1, len(plans)):
            with self.subTest(round=n + 1):
                plan = plans[n]
                assert plan is not None
                self.assertEqual(plan.chart_round, n)
                self.assert_plan_matches(plan, song.truth[n], song.listens[n], c.bar, tol=0.006)

    def test_an_exact_start_on_the_beat_stays_put(self) -> None:
        # A stray note on a sixteenth between the first round's notes does not move a
        # right start, nor do the notes of a song joined mid-way (no prior for the first
        # round).
        c = chart(6)
        s16 = c.bar / 16
        song = play(c, rounds=3, seed=62)
        stray = Det(song.listens[0] + (2 + rc.SLOT_OFFSET) * s16 + rc.DELTA["W"], "W")
        dets = sorted(song.detections + [stray], key=lambda d: d.t)
        tracker = ChartTracker(LIBRARY)
        tracker.know([6], from_start=True)
        tracker.begin(song.listens[0])
        for i in range(len(dets) + 1):
            grid = tracker.clock((), dets[:i])
            assert grid is not None
            self.assertAlmostEqual(grid[0], song.listens[0], delta=1e-9)
        tracker = ChartTracker(LIBRARY)
        tracker.know([6])
        tracker.begin(song.listens[0] + 2 * s16)
        grid = tracker.clock((), song.detections)
        assert grid is not None
        self.assertAlmostEqual(grid[0], song.listens[0] + 2 * s16, delta=1e-9)

    def test_a_misread_card_gives_way_to_the_library(self) -> None:
        # The card named a chart of the same tempo that is not the one playing.
        c = chart(21)
        song = play(c, rounds=12, seed=41)
        tracker = ChartTracker(LIBRARY)
        tracker.know([23], from_start=True)
        plans = run(tracker, song)
        self.assertEqual(tracker.known, ())
        for n, plan in enumerate(plans):
            if plan is not None:
                self.assertIs(plan.chart, c, n + 1)
                self.assertEqual([x.slot for x in plan.notes], [s for s, _ in song.truth[n]], n + 1)
        self.assertGreaterEqual(sum(p is not None for p in plans), len(plans) - 6)
        locked = tracker.locked
        assert locked is not None
        self.assertIs(locked[0], c)

    def test_rounds_a_misread_card_does_not_fit_do_not_lock_it(self) -> None:
        # Chart 6 named, chart 4 played (same tempo): by round 2 the card's first-round
        # prior leads chart 6's other rounds by LOCK_LEAD, though its notes do not fit. A
        # lock then would keep the card for the whole song.
        c = chart(4)
        song = play(c, rounds=12, seed=41)
        tracker = ChartTracker(LIBRARY)
        tracker.know([6], from_start=True)
        plans = run(tracker, song)
        self.assertEqual(tracker.known, ())
        locked = tracker.locked
        assert locked is not None
        self.assertIs(locked[0], c)
        right = 0
        for n, plan in enumerate(plans):
            if plan is not None:
                self.assertIs(plan.chart, c, n + 1)
                self.assertEqual([x.slot for x in plan.notes], [s for s, _ in song.truth[n]], n + 1)
                right += 1
        self.assertGreaterEqual(right, 9)

    def test_a_round_asked_again_counts_once_against_the_card(self) -> None:
        c = chart(4)
        song = play(c, rounds=4, seed=41)
        tracker = ChartTracker(LIBRARY)
        tracker.know([6], from_start=True)
        for _ in range(3):   # the session asks again as the round's evidence completes
            self.assertIsNone(tracker.evaluate(song.listens[0] + 0.003, song.evidence, song.detections, song.listens))
        self.assertEqual([x.number for x in tracker.known], [6])
        for listen in song.listens[1:3]:
            self.assertIsNone(tracker.evaluate(listen + 0.003, song.evidence, song.detections, song.listens))
        self.assertEqual(tracker.known, ())

    def test_a_tempo_placed_late_skips_rounds_whose_evidence_is_gone(self) -> None:
        # A banner start whose notes reach the tracker only 15.4 s in (bar 1.82 s): the
        # grid is placed then, and rounds whose notes are older than EVIDENCE_KEEP_SEC
        # would read as silence, so scoring starts at round 4 (its notes began 4.2 s
        # before; round 3's 7.8 s before).
        c = chart(12)
        song = play(c, rounds=8, seed=9)
        tracker = ChartTracker(LIBRARY)
        tracker.begin(song.listens[0] + 0.02, approximate=True)
        late = song.listens[4] + 0.9
        t = song.listens[0]
        while t < song.listens[-1] + 2 * c.bar:
            song.evidence.final = t
            tracker.advance(song.evidence, (), [d for d in song.detections if late <= t and d.t <= t])
            t += 0.1
        scored = sorted(tracker._round_scores[c.number - 1])
        self.assertEqual(scored, list(range(3, len(song.listens))))
        self.assertAlmostEqual(tracker.tempo() or 0.0, c.bar, delta=0.001)

    def test_locked_rounds_with_no_note_heard_are_counted(self) -> None:
        # The player left after six rounds: the host's next LISTEN bars are silent.
        c = chart(3)
        played = 6
        song = play(c, rounds=played)
        tracker = ChartTracker(LIBRARY)
        tracker.note_countdown(c.bar / 4)
        tracker.begin(song.listens[0])
        self.assertEqual(tracker.unheard_rounds(), 0)
        unheard = []
        for n in range(played + 3):
            listen = song.listens[0] + 2 * n * c.bar
            song.evidence.final = listen + 2 * c.bar    # round n's LISTEN bar is complete
            tracker.advance(song.evidence, song.listens, song.detections)
            if n < played:
                tracker.evaluate(listen, song.evidence, song.detections, song.listens)
            unheard.append(tracker.unheard_rounds())
        locked = tracker.locked
        assert locked is not None
        self.assertIs(locked[0], c)
        self.assertEqual(unheard[:played], [0] * played)
        self.assertEqual(unheard[played:], [1, 2, 3])
        # A round heard again resets the run; a new session forgets it.
        tracker._heard[played + 3] = True
        self.assertEqual(tracker.unheard_rounds(), 0)
        tracker.reset()
        self.assertEqual(tracker.unheard_rounds(), 0)

    def test_measured_bars_go_on_library_tempos(self) -> None:
        tracker = ChartTracker(LIBRARY)
        self.assertAlmostEqual(tracker.snap_tempo(2.0) or 0.0, chart(13).bar, delta=0.001)
        self.assertAlmostEqual(tracker.snap_tempo(2.80) or 0.0, 2.8233, delta=0.001)
        self.assertIsNone(tracker.snap_tempo(2.5))
        self.assertIsNone(tracker.snap_tempo(None))

    def test_a_play_start_after_its_listen_bar_was_seen_keeps_that_round(self) -> None:
        # Vision: the first LISTEN banner was framed late, its PLAY banner on time. Tracker
        # round 0 is that round, starting one bar (of each tempo) before the PLAY start, and
        # the card's first-round prior stays on it.
        c = chart(18)
        song = play(c, rounds=4, seed=118)
        tracker = ChartTracker(LIBRARY)
        self.assertTrue(tracker.know([18], from_start=True))
        tracker.begin(song.listens[0] + c.bar, play=True, listened=True)
        for n, listen in enumerate(song.listens):
            with self.subTest(round=n + 1):
                # The session's LISTEN start of the first round is the late banner.
                plan = tracker.evaluate(listen + (0.4 if n == 0 else 0.003), song.evidence, song.detections, ())
                assert plan is not None
                self.assertEqual((plan.chart.number, plan.chart_round, plan.tracker_round), (18, n, n))
                self.assert_plan_matches(plan, song.truth[n], listen, c.bar)

    def test_banners_every_bar_fit_the_locked_grid_without_the_notes(self) -> None:
        # Vision's tracker: whooshes at every LISTEN and PLAY start, and notes that come
        # 12 ms late on the grid all song. Fitted to the banners alone, the grid stays on
        # them; with the notes it would move toward them.
        c = chart(3)
        song = play(c, seed=103, late=dict.fromkeys(range(len(c.rounds)), 0.012))
        banners = sorted([*song.listens, *(t + c.bar for t in song.listens)])
        anchors = {}
        for fit_notes in (False, True):
            tracker = ChartTracker(LIBRARY, whoosh_bars=1, fit_notes=fit_notes)
            tracker.begin(song.listens[0])
            for listen in song.listens:
                seen = [b for b in banners if b <= listen + c.bar + 0.001]   # up to this PLAY start
                tracker.evaluate(listen + 0.003, song.evidence, song.detections, seen)
            locked = tracker.locked
            grid = tracker.grid()
            assert locked is not None and grid is not None
            self.assertIs(locked[0], c)
            anchors[fit_notes] = grid[0]
            if not fit_notes:
                self.assertAlmostEqual(grid[1], c.bar, delta=0.0001)
        self.assertAlmostEqual(anchors[False], song.listens[0], delta=0.001)
        self.assertGreater(anchors[True] - song.listens[0], 0.004)

    def test_whooshes_are_one_or_two_bars_apart(self) -> None:
        with self.assertRaises(ValueError):
            ChartTracker(LIBRARY, whoosh_bars=3)


if __name__ == "__main__":
    unittest.main()
