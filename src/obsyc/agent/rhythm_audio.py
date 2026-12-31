"""Audio-side detector for 阿莱舞台「节奏挑战」(Petit Planet).

The host's A/W/D demonstration sounds are fixed samples; this module detects them in
the game audio and turns them into note times. It is the audio counterpart of
`rhythm_vision.py`, with no GUI/threading dependencies and NumPy only (the signal
processing lives in `rhythm_dsp.py`).

Pipeline
--------
- 48 kHz mono; a 300-6000 Hz band-pass and template normalized cross-correlation give
  the raw candidate score.
- Weak candidates are re-scored on a harmonic/percussive-separated (HPSS) version of a
  rolling 2 s window; the percussive component suppresses the sustained music bed. The
  review takes the window's raw audio at 22.05 kHz and band-passes the percussive part
  once, as ``key_curves`` scores a recording.
- A ``whoosh`` template marks the start of every LISTEN bar. The bar after the whoosh
  begins one beat later; notes are placed on a 16th grid for display.
- A -136.3 ms: the A template's reference point is about one 16th later than the sound
  (calibrated against a hand-verified chart); W/D need no correction.

The module exposes both an offline analyzer (``analyze``, plus ``key_curves`` for the
per-key scores; used by the debug UI) and a streaming detector (``feed`` +
``service_pending``) for the agent. A caller that shares the detector with readers
under a lock feeds with ``review=False`` and runs the HPSS review on its own
(``review_pending`` outside the lock, then ``accept_reviewed`` under it), so readers
never wait for it.

Streaming cost
--------------
A 20 ms block is band-passed and then correlated with all four templates, both by
uniformly partitioned convolution (``BlockCorrelator``): one 1920-point FFT of the new
block, a multiply-add over the stored block spectra, and one inverse FFT per output.
Each correlation value is computed once and kept, instead of re-correlating the whole
0.42 s window every block. The HPSS check runs only on the STFT frames that reach the
scored lags, on the last ``HPSS_WIN`` of audio up to the block that completes a weak
candidate's ``VERIFY_DELAY``.

Tunables (module constants)
---------------------------
- ``SR = 48000`` / ``BAND = (300, 6000)``: capture rate and detection band.
- ``TEMPLATE_LEN = 0.40 s``, ``HOP = 20 ms``: streaming template and block length.
- ``RAW_ACCEPT``: direct-accept NCC per key (A 0.55 / W 0.45 / D 0.55);
  ``RAW_FLOOR = 0.40`` and ``HPSS_THR`` (A 0.55 / W 0.50 / D 0.55) gate HPSS review.
- ``WHOOSH_THR = 0.50``, ``WHOOSH_MIN_GAP = 3.0 s``: LISTEN-bar whoosh.
- ``COUNTDOWN_THR = 0.60``: 3-2-1 count-in beeps (0.45–0.65 s spacing).
- ``KEY_TIME_OFFSET = {"A": -0.1363, "W": 0.0, "D": 0.0}``: A template reference is one
  16th late; W/D need no correction.
- ``DEFAULT_BAR = 2.181 s``; ``RhythmAudioDetector`` updates the bar from whoosh spacing.
- ``GRID_PHASE_SEC = 0.0``: optional 16th-grid phase calibration. Detected LISTEN
  notes are snapped to ``whoosh + bar/4 + phase + slot * bar/16`` before scheduling.
"""
from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from obsyc.agent.rhythm_dsp import (
    BlockCorrelator,
    Resampler,
    Signal,
    butter_impulse_response,
    find_peaks,
    fir_filter,
    hpss_percussive,
    hpss_percussive_range,
    ncc,
    read_wav,
)
from obsyc.paths import app_root

DEFAULT_TEMPLATE_DIR = app_root() / "resource" / "audio" / "rhythm"

SR = 48000
SR_HPSS = 22050
RESAMPLE_UP = 147  # 48000 * 147 / 320 = 22050
RESAMPLE_DOWN = 320

BAND = (300.0, 6000.0)
PRE = 0.15
POST = 0.25
TEMPLATE_LEN = int((PRE + POST) * SR)          # 19200 @48k
HPSS_TEMPLATE_LEN = int((PRE + POST) * SR_HPSS)  # 8820 @22.05k
HOP = 960                                        # 20 ms
WINDOW_LEN = TEMPLATE_LEN + HOP                  # samples scored per block

WHOOSH_PRE = 0.08
WHOOSH_THR = 0.50
WHOOSH_MIN_GAP = 3.0
COUNTDOWN_THR = 0.60
COUNTDOWN_MIN_GAP = 0.30
COUNTDOWN_MAX_GAP = 1.00
BEAT_SUBDIVISIONS = 4

RAW_ACCEPT = {"A": 0.55, "W": 0.45, "D": 0.55}
RAW_FLOOR = 0.40
HPSS_THR = {"A": 0.55, "W": 0.50, "D": 0.55}
HPSS_WIN = 2.0
VERIFY_DELAY = 0.30
# Same-key detections closer than this are one sound: a sound can peak twice within a
# few ms, and the HPSS review re-finds one already accepted. The charts keep same-key
# notes at least 227 ms apart, and the offline peak search keeps this gap as well.
NOTE_MIN_GAP = 0.12

# The A template reference is one 16th later than the actual sound.
KEY_TIME_OFFSET = {"A": -0.1363, "W": 0.0, "D": 0.0}

DEFAULT_BAR = 2.181
GRID_PHASE_SEC = 0.0  # optional 16th-grid phase calibration; 0 = whoosh + bar/4
KEYS = "AWD"
# Key scores kept for chart alignment: max-pooled into bins of EVIDENCE_BIN seconds of
# detection time, over the last EVIDENCE_SEC seconds.
EVIDENCE_BIN = 0.005
EVIDENCE_SEC = 8.0

# Raw audio kept for the HPSS check (the check reads the last HPSS_WIN).
_HISTORY_LEN = int((HPSS_WIN + 1.0) * SR)
# Template positions scanned per block for the keys: the newest HOP plus the last one
# of the previous block, so a peak on the boundary is compared in both blocks.
_KEY_LAGS = WINDOW_LEN - TEMPLATE_LEN + 1


@dataclass(frozen=True)
class Note:
    """A detected note. ``t`` is the corrected sound time in seconds."""

    t: float
    key: str
    score: float
    source: str = "raw"  # "raw" | "hpss"

    def shifted(self, dt: float) -> Note:
        return Note(self.t + dt, self.key, self.score, self.source)


@dataclass
class Round:
    """One LISTEN + PLAY bar pair."""

    listen_start: float
    play_start: float
    bar: float
    listen_slots: str
    play_slots: str
    listen_notes: list[Note] = field(default_factory=list)
    play_notes: list[Note] = field(default_factory=list)
    song: int = 0          # 1-based song index (split by 321 countdown / long gaps)
    index: int = 0         # 1-based round index inside the song
    beat: float = 0.0      # one beat duration used for this round's grid
    slots: int = 16        # subdivisions drawn for the LISTEN/PLAY bar


@dataclass
class Analysis:
    notes: list[Note]
    whooshes: list[float]
    rounds: list[Round]
    bar: float
    countdowns: list[float] = field(default_factory=list)
    beat_period: float = 0.0
    beat_zero: float = 0.0


@cache
def _bandpass(sr: int) -> Signal:
    """Impulse response of the order-4 ``BAND`` Butterworth band-pass at ``sr``."""
    return butter_impulse_response(4, BAND, "bandpass", sr)


@cache
def _resampler(up: int, down: int) -> Resampler:
    return Resampler(up, down)


def _load_template(path: Path, length: int | None = None) -> Signal:
    t = np.load(path).astype(np.float64)
    if length is not None:
        t = t[:length]
    t = t - t.mean()
    norm = np.linalg.norm(t)
    if norm <= 1e-9:
        raise ValueError(f"empty template: {path}")
    return t / norm


def resample_48k_to_22k(x: Signal) -> Signal:
    return _resampler(RESAMPLE_UP, RESAMPLE_DOWN)(np.asarray(x, dtype=np.float64))


def _newest_root_energy(w: Signal, length: int) -> Signal:
    """Root energy of ``w`` under each of the ``HOP`` newest windows of ``length`` samples.

    The windows end at the last ``HOP`` samples of ``w``. They share all but their first
    and last ``HOP - 1`` samples, so the shared part is summed once.
    """
    j0 = len(w) - length - HOP + 1
    core = w[j0 + HOP - 1:j0 + length]
    head = w[j0:j0 + HOP - 1]
    tail = w[j0 + length:]
    energy = np.full(HOP, float(np.dot(core, core)))
    energy[:-1] += np.cumsum((head * head)[::-1])[::-1]
    energy[1:] += np.cumsum(tail * tail)
    return np.sqrt(np.maximum(energy, 1e-12))


class _History:
    """The last ``capacity`` samples of a stream as one contiguous slice."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._buf = np.zeros(2 * capacity)
        self._end = capacity
        self.total = 0

    def append(self, x: Signal) -> None:
        n = len(x)
        if self._end + n > len(self._buf):
            self._buf[:self._capacity] = self._buf[self._end - self._capacity:self._end]
            self._end = self._capacity
        self._buf[self._end:self._end + n] = x
        self._end += n
        self.total += n

    def last(self, n: int) -> Signal:
        """The newest ``n <= capacity`` samples (zeros before the stream started)."""
        return self._buf[self._end - n:self._end]


class KeyEvidence:
    """Each key's NCC max-pooled into ``EVIDENCE_BIN`` bins of detection time.

    Bin ``j`` of key ``k`` holds the largest score (at least 0) of a ``k`` template whose
    detection time (reference + ``KEY_TIME_OFFSET[k]``) falls in ``[j, j + 1) * bin`` on the
    audio clock, for the last ``EVIDENCE_SEC`` seconds. The detector writes it from the feed
    thread and the session reads it, both under the runtime's lock; ``final_until`` is the
    detection time up to which a key's scores are complete, so a reader only trusts windows
    that end before it.
    """

    def __init__(self, seconds: float = EVIDENCE_SEC, bin_sec: float = EVIDENCE_BIN,
                 rate: int = SR) -> None:
        self.bin = float(bin_sec)
        self.rate = int(rate)
        self.size = int(math.ceil(seconds / bin_sec))
        self._bins = {k: np.zeros(self.size, dtype=np.float32) for k in KEYS}
        self._newest: dict[str, int | None] = {k: None for k in KEYS}
        self._final = {k: -math.inf for k in KEYS}

    def reset(self) -> None:
        # The reverse of ``add``: no bin is trusted before its scores are cleared.
        for k in KEYS:
            self._final[k] = -math.inf
            self._newest[k] = None
            self._bins[k].fill(0.0)

    def add(self, key: str, t0: float, values: Signal) -> None:
        """Pool ``values[j]``, the scores at detection times ``t0 + j / rate``."""
        n = len(values)
        if n == 0:
            return
        bins = self._bins[key]
        first = math.floor(t0 / self.bin)
        last = math.floor((t0 + (n - 1) / self.rate) / self.bin)
        starts = [0]
        for b in range(first + 1, last + 1):
            j = math.ceil((b * self.bin - t0) * self.rate)
            starts.append(min(max(j, starts[-1] + 1), n - 1))
        maxima = np.maximum.reduceat(np.asarray(values), starts)
        newest = self._newest[key]
        for i, b in enumerate(range(first, last + 1)):
            v = max(float(maxima[i]), 0.0)
            slot = b % self.size
            if newest is None or b > newest:
                if newest is not None:
                    # Bins nothing was scored into (not expected: lost audio is fed as silence).
                    for skipped in range(max(newest + 1, b - self.size + 1), b):
                        bins[skipped % self.size] = 0.0
                bins[slot] = v
                newest = b
            elif b > newest - self.size and v > bins[slot]:
                bins[slot] = v
        self._newest[key] = newest
        self._final[key] = t0 + (n - 1) / self.rate

    def final_until(self, key: str) -> float:
        return self._final[key]

    def score(self, key: str, t: float, tol: float) -> float:
        """Largest score of ``key`` in the bins covering ``t +- tol`` (0 outside the kept span)."""
        newest = self._newest[key]
        if newest is None:
            return 0.0
        lo = max(math.floor((t - tol) / self.bin), newest - self.size + 1)
        hi = min(math.floor((t + tol) / self.bin), newest)
        if hi < lo:
            return 0.0
        bins = self._bins[key]
        i0, i1 = lo % self.size, hi % self.size
        if i0 <= i1:
            return float(bins[i0:i1 + 1].max())
        return float(max(bins[i0:].max(), bins[:i1 + 1].max()))


class RhythmAudioDetector:
    """Streaming detector. Feed 20 ms (960-sample @48k) blocks; service weak notes.

    ``feed`` returns the notes it resolves. Strong candidates are accepted directly;
    weak ones are queued (with ``hpss``; dropped without it) and re-scored on HPSS once
    ``VERIFY_DELAY`` of audio follows them, at the end of a later ``feed``. With
    ``review=False`` the caller runs that review itself: ``review_pending`` scores the
    ready candidates and takes them off the queue, ``accept_reviewed`` adds the ones that
    pass (``service_pending`` does both).
    """

    def __init__(
        self,
        template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
        bar: float = DEFAULT_BAR,
        hpss: bool = True,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.bar = float(bar)
        self._default_bar = float(bar)
        self.hpss = hpss
        self.t48 = {k: _load_template(self.template_dir / f"{k.lower()}.npy") for k in KEYS}
        self.whoosh = _load_template(self.template_dir / "whoosh.npy")
        self.t22: dict[str, Signal] = {}
        for k in KEYS:
            t = _load_template(self.template_dir / f"{k.lower()}.npy", TEMPLATE_LEN)
            t = resample_48k_to_22k(t)[:HPSS_TEMPLATE_LEN]
            self.t22[k] = t / np.linalg.norm(t)
        for k, t in self.t48.items():
            if len(t) != TEMPLATE_LEN:
                raise ValueError(f"template {k} must have {TEMPLATE_LEN} samples")
        if not 0 < len(self.whoosh) <= TEMPLATE_LEN:
            raise ValueError("whoosh template must not be longer than the key templates")
        self._ir22 = _bandpass(SR_HPSS)
        # Correlating with the reversed impulse response applies the band-pass filter.
        self._band_filter = BlockCorrelator([_bandpass(SR)[::-1]], HOP)
        self._correlator = BlockCorrelator([self.t48[k] for k in KEYS] + [self.whoosh], HOP)
        self._whoosh_lags = WINDOW_LEN - len(self.whoosh) + 1
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.bar = self._default_bar
        self._band_filter.reset()
        self._correlator.reset()
        self._signal = _History(WINDOW_LEN)   # band-passed, for the template scan
        self._raw = _History(_HISTORY_LEN)    # as captured, for the HPSS review
        self._key_ncc = {k: _History(_KEY_LAGS) for k in KEYS}
        self._whoosh_ncc = _History(self._whoosh_lags)
        self._prev = {k: (0.0, 0.0) for k in KEYS}
        self._prev_whoosh = (0.0, 0.0)
        self._whoosh_peak = -1e9
        self._pending: list[tuple[float, str, float, float]] = []
        self.listen_start: float | None = None
        self.last_whoosh = -1e9
        self.whooshes: list[float] = []
        self.notes: list[Note] = []
        # Per key: the times of its newest notes (``NOTE_MIN_GAP``). A weak note resolves
        # ``VERIFY_DELAY`` late, out of order by well under 8 same-key notes.
        self._recent: dict[str, deque[float]] = {k: deque(maxlen=8) for k in KEYS}
        # Kept across reset() so readers holding it stay valid; cleared in place.
        if not hasattr(self, "evidence"):
            self.evidence = KeyEvidence()
        self.evidence.reset()

    # ------------------------------------------------------------ streaming
    def feed(self, chunk: Signal, t: float, *, review: bool = True) -> list[Note]:
        """Feed one 20 ms block (``HOP`` samples) starting at absolute time ``t`` (s).

        ``review=False`` leaves the weak candidates queued for ``review_pending``.
        """
        chunk = np.asarray(chunk, dtype=np.float64)
        if len(chunk) != HOP:
            raise ValueError(f"feed expects {HOP} samples, got {len(chunk)}")
        self._raw.append(chunk)
        y = self._band_filter.process(chunk)[0]
        self._signal.append(y)
        corr = self._correlator.process(y)
        # Each template position is scored once, in the block where its window
        # completes, and the score is kept: a peak keeps exactly the same value while it
        # stays in the scanned window, so the peak tests below do not depend on rounding.
        w = self._signal.last(WINDOW_LEN)
        key_norm = _newest_root_energy(w, TEMPLATE_LEN)
        for i, k in enumerate(KEYS):
            self._key_ncc[k].append(corr[i] / key_norm)
        self._whoosh_ncc.append(corr[len(KEYS)] / _newest_root_energy(w, len(self.whoosh)))

        emitted: list[Note] = []
        if self._signal.total >= WINDOW_LEN:
            # Lag j of the scanned window is the template starting j samples after
            # ``t - TEMPLATE_LEN / SR`` (the window holds the last WINDOW_LEN samples).
            base = int(t * SR) - TEMPLATE_LEN

            # whoosh (bar-start cue): every lag of the window where it fits
            whoosh_ncc = self._whoosh_ncc.last(self._whoosh_lags)
            jw = int(np.argmax(whoosh_ncc))
            vw = float(whoosh_ncc[jw])
            t_whoosh = (base + jw) / SR + WHOOSH_PRE
            # The previous block's maximum, if it stopped rising in this one, is a peak:
            # while it stays in the window, this block's maximum is the same position. Once
            # a peak the gap held back has left the window, the window's maximum can be the
            # same sound's tail, still above the threshold and now past the gap: a whoosh
            # also has to be more than a template length after every such maximum.
            pw, pt_whoosh = self._prev_whoosh
            if pw >= WHOOSH_THR and vw <= pw:
                if (pt_whoosh - self.last_whoosh > WHOOSH_MIN_GAP
                        and pt_whoosh - self._whoosh_peak > len(self.whoosh) / SR):
                    if self.last_whoosh > 0.0:
                        period = pt_whoosh - self.last_whoosh
                        if 2.5 <= period <= 6.5:
                            self.bar = period / 2.0
                    self.listen_start = pt_whoosh
                    self.last_whoosh = pt_whoosh
                    self.whooshes.append(pt_whoosh)
                self._whoosh_peak = pt_whoosh
            self._prev_whoosh = (vw, t_whoosh)

            for k in KEYS:
                key_ncc = self._key_ncc[k].last(_KEY_LAGS)
                self.evidence.add(k, base / SR + PRE + KEY_TIME_OFFSET[k], key_ncc)
                j = int(np.argmax(key_ncc))
                v = float(key_ncc[j])
                t_ref = (base + j) / SR + PRE
                pv, pt = self._prev[k]
                if pv >= RAW_FLOOR and v <= pv:
                    if pv >= RAW_ACCEPT[k]:
                        emitted.extend(self._emit(pt, k, pv, "raw"))
                    elif self.hpss:
                        self._pending.append((pt, k, pv, pt + VERIFY_DELAY))
                self._prev[k] = (v, t_ref)

        if review:
            emitted.extend(self.service_pending(t + HOP / SR))
        return emitted

    def service_pending(self, now: float) -> list[Note]:
        """Resolve weak candidates whose HPSS window is complete (``now``: the end of the
        newest block fed)."""
        return self.accept_reviewed(self.review_pending(now))

    def review_pending(self, now: float) -> list[tuple[float, str, float]]:
        """HPSS scores ``(t_ref, key, score)`` of the weak candidates ``VERIFY_DELAY`` or more
        before ``now``, the end of the newest block fed; they leave the queue. Reads only the
        detector's own audio history, which only ``feed`` and ``reset`` change, so it can run
        outside a lock that serialises those with readers of the notes."""
        if not self._pending:
            return []
        ready = [p for p in self._pending if now >= p[3]]
        if not ready:
            return []
        self._pending = [p for p in self._pending if now < p[3]]
        return [(t_ref, k, self._hpss_score(t_ref, k, now)) for t_ref, k, _raw, _ in ready]

    def accept_reviewed(self, reviewed: list[tuple[float, str, float]]) -> list[Note]:
        """Add the reviewed candidates whose HPSS score passes ``HPSS_THR``."""
        out: list[Note] = []
        for t_ref, k, score in reviewed:
            if score >= HPSS_THR[k]:
                out.extend(self._emit(t_ref, k, score, "hpss"))
        return out

    def _emit(self, t_ref: float, key: str, score: float, source: str) -> list[Note]:
        t = t_ref + KEY_TIME_OFFSET[key]
        recent = self._recent[key]
        if any(abs(t - u) < NOTE_MIN_GAP for u in recent):
            return []
        recent.append(t)
        note = Note(t=t, key=key, score=score, source=source)
        self.notes.append(note)
        return [note]

    def _hpss_score(self, t_ref: float, key: str, now: float) -> float:
        """The key's NCC on the HPSS percussive part of the last ``HPSS_WIN`` of audio,
        which ends at ``now`` (the end of the newest block fed), within 12 ms of
        ``t_ref``; -9 before ``HPSS_WIN`` of audio was fed.

        The window is scored as ``key_curves`` scores a recording: its raw audio at
        22.05 kHz is separated, and only the percussive part is band-passed, once."""
        need = int(HPSS_WIN * SR)
        if self._raw.total < need:
            return -9.0
        start = now - need / SR
        seg48 = self._raw.last(need)
        resampler = _resampler(RESAMPLE_UP, RESAMPLE_DOWN)
        n22 = resampler.output_length(need)
        tpl = self.t22[key]
        exp = int(round(((t_ref - PRE) - start) * SR_HPSS))
        m = int(0.012 * SR_HPSS)
        lo, hi = max(0, exp - m), min(n22 - len(tpl) + 1, exp + m + 1)
        if hi <= lo:
            return -9.0
        ir = self._ir22

        def raw22(a: int, b: int) -> Signal:
            # 22.05 kHz samples [a, b) of the segment.
            return resampler(seg48, a, b)

        # The band-pass after the separation starts len(ir) - 1 samples early, so the
        # scored samples have the whole filter history (zero state at the segment start).
        r0 = max(0, lo - (len(ir) - 1))
        perc = fir_filter(hpss_percussive_range(raw22, n22, r0, hi - 1 + len(tpl)), ir)[lo - r0:]
        return float(np.max(ncc(perc, tpl)))


# ---------------------------------------------------------------- offline API
def _detect_whooshes(audio48: Signal, template_dir: Path) -> list[float]:
    band = fir_filter(audio48, _bandpass(SR))
    whoosh = _load_template(Path(template_dir) / "whoosh.npy")
    curve = ncc(band, whoosh)
    times = np.arange(len(curve)) / SR + WHOOSH_PRE
    peaks = find_peaks(curve, WHOOSH_THR, int(WHOOSH_MIN_GAP * SR))
    return [float(times[p]) for p in peaks]


def countdown_beeps(
    audio48: Signal, template_dir: Path | str, threshold: float = COUNTDOWN_THR
) -> list[tuple[float, float]]:
    """3-2-1 count-in beep candidates: ``(time, score)`` of every template peak scoring at
    least ``threshold``, 0.15 s apart or more (none without the template)."""
    path = Path(template_dir) / "countdown_beep.npy"
    if not path.exists():
        return []
    tpl = _load_template(path)
    band = fir_filter(audio48, _bandpass(SR))
    curve = ncc(band, tpl)
    times = np.arange(len(curve)) / SR + WHOOSH_PRE
    peaks = find_peaks(curve, threshold, int(0.15 * SR))
    return [(float(times[p]), float(curve[p])) for p in peaks]


def _detect_countdown_groups(audio48: Signal, template_dir: Path) -> list[tuple[float, float, float]]:
    """Find 3-2-1 groups with equal beep spacing; returns (t3, t2, t1)."""
    beeps = [t for t, _ in countdown_beeps(audio48, template_dir)]
    groups: list[tuple[float, float, float]] = []
    i = 0
    while i + 2 < len(beeps):
        d1 = beeps[i + 1] - beeps[i]
        d2 = beeps[i + 2] - beeps[i + 1]
        if (
            COUNTDOWN_MIN_GAP <= d1 <= COUNTDOWN_MAX_GAP
            and COUNTDOWN_MIN_GAP <= d2 <= COUNTDOWN_MAX_GAP
            and abs(d1 - d2) <= 0.15
        ):
            groups.append((beeps[i], beeps[i + 1], beeps[i + 2]))
            i += 3
        else:
            i += 1
    return groups


def _detect_countdown(audio48: Signal, template_dir: Path) -> list[float]:
    """Detect the 3-2-1 count-in; returns the times of the "1" beep of each group."""
    return [group[2] for group in _detect_countdown_groups(audio48, template_dir)]


def beat_from_countdown(audio48: Signal, template_dir: Path) -> tuple[float, float] | None:
    """Return ``(beat_zero, beat_period)`` from the last 3-2-1 group.

    ``beat_zero`` is the first beep of the group; the three beeps are consecutive
    beats, so the beat grid extends over the whole song from there.
    """
    groups = _detect_countdown_groups(audio48, template_dir)
    if not groups:
        return None
    t3, _, t1 = groups[-1]
    period = (t1 - t3) / 2.0
    if period <= 0.0:
        return None
    return t3, period


def key_curves(
    audio48: Signal, template_dir: Path | str = DEFAULT_TEMPLATE_DIR
) -> dict[str, Signal]:
    """Score every key template along a 48 kHz recording (offline).

    Each curve is the larger of the raw and the HPSS-percussive band-passed NCC on the
    22.05 kHz grid: sample ``i`` scores a sound at ``i / SR_HPSS + PRE`` seconds, before
    the key's ``KEY_TIME_OFFSET``. The offline note detector picks their peaks; the
    debug UI also reads them between peaks (key scores at chart note times).
    """
    mono22 = resample_48k_to_22k(audio48)
    ir22 = _bandpass(SR_HPSS)
    raw22 = fir_filter(mono22, ir22)
    perc22 = fir_filter(hpss_percussive(mono22), ir22)
    curves: dict[str, Signal] = {}
    for k in KEYS:
        t = _load_template(Path(template_dir) / f"{k.lower()}.npy", TEMPLATE_LEN)
        t = resample_48k_to_22k(t)[:HPSS_TEMPLATE_LEN]
        t = t / np.linalg.norm(t)
        curves[k] = np.maximum(ncc(raw22, t), ncc(perc22, t))
    return curves


def _detect_notes(audio48: Signal, template_dir: Path) -> list[Note]:
    return notes_from_curves(key_curves(audio48, template_dir))


def notes_from_curves(curves: dict[str, Signal]) -> list[Note]:
    """Turn ``key_curves`` into notes: accepted peaks, one per 90 ms."""
    events: list[Note] = []
    for k in KEYS:
        curve = curves[k]
        times = np.arange(len(curve)) / SR_HPSS + PRE
        peaks = find_peaks(curve, RAW_FLOOR, int(0.12 * SR_HPSS))
        for p in peaks:
            # the offline path uses the real thresholds, not the streaming split
            if curve[p] < RAW_ACCEPT[k] and curve[p] < HPSS_THR[k]:
                continue
            events.append(
                Note(
                    t=float(times[p]) + KEY_TIME_OFFSET[k],
                    key=k,
                    score=float(curve[p]),
                    source="raw" if curve[p] >= RAW_ACCEPT[k] else "hpss",
                )
            )
    events.sort(key=lambda n: n.t)
    merged: list[Note] = []
    for n in events:
        if merged and n.t - merged[-1].t < 0.09:
            if n.score > merged[-1].score:
                merged[-1] = n
        else:
            merged.append(n)
    return merged


def _slot(t: float, start: float, beat: float, slots: int) -> int:
    step = beat / BEAT_SUBDIVISIONS
    origin = start + beat
    return int(round((t - origin) / step))


def snap_note_to_beat(note: Note, beat_zero: float, beat_period: float,
                      subdivisions: int = BEAT_SUBDIVISIONS) -> Note:
    """Move a detected note to the nearest beat-subdivision line."""
    if beat_period <= 0.0 or subdivisions <= 0:
        return note
    step = beat_period / subdivisions
    index = int(round((note.t - beat_zero) / step))
    target = beat_zero + index * step
    return note.shifted(target - note.t)


def snap_note_to_grid(note: Note, whoosh: float, bar: float,
                      phase: float = GRID_PHASE_SEC) -> Note:
    """Bar-based fallback: snap to the 4/4 16th grid when no beat clock exists."""
    if bar <= 0.0:
        return note
    step = bar / 16.0
    downbeat = whoosh + bar / 4.0 + phase
    slot = int(round((note.t - downbeat) / step))
    target = downbeat + slot * step
    if not (whoosh <= target < whoosh + bar):
        return note
    return note.shifted(target - note.t)


def _slots(notes: list[Note], start: float, beat: float, slots: int) -> str:
    grid = ["."] * max(0, slots)
    best: dict[int, Note] = {}
    for n in notes:
        j = _slot(n.t, start, beat, slots)
        if 0 <= j < slots and (j not in best or n.score > best[j].score):
            best[j] = n
    for j, n in best.items():
        grid[j] = n.key
    return "".join(grid)


def _fill_missing_whooshes(whooshes: list[float], bar: float) -> list[float]:
    """Interpolate a missed whoosh when the gap is 2-3 round periods."""
    if len(whooshes) < 2:
        return whooshes
    period = float(np.median(np.diff(whooshes)))
    if period <= 0:
        return whooshes
    filled: list[float] = [whooshes[0]]
    for w in whooshes[1:]:
        gap = w - filled[-1]
        n = int(round(gap / period))
        if 2 <= n <= 3:
            start = filled[-1]
            for k in range(1, n):
                filled.append(start + k * period)
        filled.append(w)
    return filled


def _drop_empty_whooshes(whooshes: list[float], notes: list[Note], bar: float) -> list[float]:
    """Drop whoosh candidates with no detected notes in their listen+play span."""
    kept = []
    for w in whooshes:
        if any(w - 0.10 <= n.t < w + 2 * bar for n in notes):
            kept.append(w)
    return kept


def _split_songs(
    whooshes: list[float],
    bar: float,
    countdowns: list[float] | None,
) -> list[list[float]]:
    """Split the whoosh sequence into songs.

    A new song starts at a whoosh that follows a long gap (> max(8 s, 4 bars)) or that
    comes 0..2 s after a 3-2-1 count-in's "1" beep.
    """
    if not whooshes:
        return []
    gap = max(8.0, 4.0 * bar)
    segments: list[list[float]] = [[whooshes[0]]]
    for w in whooshes[1:]:
        new_song = (w - segments[-1][-1]) > gap
        if not new_song and countdowns:
            new_song = any(0.0 < (w - c) <= 2.0 for c in countdowns)
        if new_song:
            segments.append([w])
        else:
            segments[-1].append(w)
    return segments


def build_rounds(
    notes: list[Note],
    whooshes: list[float],
    bar: float | None = None,
    countdowns: list[float] | None = None,
    beat_period: float | None = None,
    beat_zero: float | None = None,
) -> tuple[list[Round], float]:
    """Group notes into LISTEN+PLAY rounds. Returns (rounds, bar)."""
    if not whooshes:
        return [], float(bar or DEFAULT_BAR)
    if bar is None:
        if len(whooshes) >= 2:
            bar = float(np.median(np.diff(whooshes))) / 2.0
        else:
            bar = DEFAULT_BAR
    bar = float(bar)
    whooshes = _fill_missing_whooshes(whooshes, bar)
    whooshes = _drop_empty_whooshes(whooshes, notes, bar)
    rounds: list[Round] = []
    for song_idx, segment in enumerate(_split_songs(whooshes, bar, countdowns), 1):
        for round_idx, L0 in enumerate(segment, 1):
            play0 = L0 + bar
            if beat_period and beat_period > 0.0:
                beat = float(beat_period)
                beats = max(1, int(round(bar / beat)))
                slots = beats * BEAT_SUBDIVISIONS
                snap_zero = beat_zero if beat_zero is not None else L0 + beat
            else:
                beat = bar / 4.0
                slots = 16
                snap_zero = L0 + beat
            ln = [snap_note_to_beat(n, snap_zero, beat) for n in notes
                  if L0 - 0.05 <= n.t < L0 + bar - 0.05]
            pn = [n for n in notes if play0 - 0.05 <= n.t < play0 + bar - 0.05]
            rounds.append(
                Round(
                    listen_start=L0,
                    play_start=play0,
                    bar=bar,
                    listen_slots=_slots(ln, L0, beat, slots),
                    play_slots=_slots(pn, play0, beat, slots),
                    listen_notes=ln,
                    play_notes=pn,
                    song=song_idx,
                    index=round_idx,
                    beat=beat,
                    slots=slots,
                )
            )
    return rounds, bar


def analyze(
    audio: Signal,
    sr: int = SR,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
    bar: float | None = None,
    curves: dict[str, Signal] | None = None,
) -> Analysis:
    """Analyze a mono recording (offline). ``audio`` is float32/float64 in [-1, 1].

    ``curves`` reuses ``key_curves`` of the same 48 kHz audio instead of computing
    them again (the debug UI keeps them).
    """
    audio = np.asarray(audio, dtype=np.float64)
    if sr != SR:
        audio = _resampler(SR, sr)(audio)
    whooshes = _detect_whooshes(audio, Path(template_dir))
    countdowns = _detect_countdown(audio, Path(template_dir))
    if curves is None:
        curves = key_curves(audio, Path(template_dir))
    notes = notes_from_curves(curves)
    rounds, used_bar = build_rounds(notes, whooshes, bar, countdowns=countdowns)
    return Analysis(
        notes=notes,
        whooshes=whooshes,
        rounds=rounds,
        bar=used_bar,
        countdowns=countdowns,
    )


def analyze_file(
    path: Path | str,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
    bar: float | None = None,
) -> Analysis:
    sr, data = read_wav(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return analyze(data, sr=sr, template_dir=template_dir, bar=bar)
