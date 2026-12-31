"""Chart library for the debug UI: edit and save ``charts.json``, align a chart to a
recording and choose each round's keys.

The chart model, the file format, ``DELTA`` and ``assign`` live in
``obsyc.agent.rhythm_charts`` (shared with the live session); this module
re-exports them for the UI and adds saving, alignment and the review list.

Alignment model
---------------
Chart round ``r`` (0-based) starts at ``origin + 2 r bar``; the detector reports a note
of key ``k`` at its grid time + ``DELTA[k]`` (measured on game audio against the whoosh
grid). ``identify`` slides every chart over the recording (5 ms bins, FFT
cross-correlation of the detections, the LISTEN windows and the whoosh score) and keeps
the best non-overlapping fits; ``fit`` refines origin and bar by least squares on the
matched notes and whooshes.

Key choice
----------
Each note gets a score per key: the key curve's maximum within ``KEY_SCORE_SLOTS`` of its
expected detection time. Every one-to-one map from the round's classes (X/Y/Z) to A/W/D
is scored by the sum over the notes; the best map gives the keys and its lead over the
runner-up (``margin``) says how sure the choice is.

Tunables
--------
- ``DELTA``: detection minus grid per key (A -24, D -34, W -50 ms).
- ``MATCH_TOL = 0.35`` sixteenths: a detection this close matches a chart note.
- ``KEY_SCORE_SLOTS = 0.35`` sixteenths: window for a key's score around a chart note.
- ``WEAK_SCORE = 0.40`` / ``NO_EVIDENCE = 0.30``: undetected notes with a key score this
  high are "weak"; below ``NO_EVIDENCE`` the recording does not support the note.
- ``EXTRA_REVIEW = 0.50``, ``MARGIN_REVIEW = 0.15``: review-list thresholds.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from obsyc.agent import rhythm_audio as ra
# The chart model and the tunables the live session shares, re-exported for the UI modules.
from obsyc.agent.rhythm_charts import (  # noqa: F401
    BIN,
    CLASSES,
    DELTA,
    KEY_SCORE_SLOTS,
    KEYS,
    LEVEL_BY_NAME,
    LEVELS,
    MATCH_TOL,
    NO_EVIDENCE,
    SLOT_OFFSET,
    WEAK_SCORE,
    Chart,
    ChartLibrary,
    ChartNote,
    ChartRound,
    assign,
    canonical,
    load_library,
)

EXTRA_REVIEW = 0.50
MARGIN_REVIEW = 0.15
WHOOSH_ANCHOR = 0.45
LISTEN_WINDOW = (-0.5, 12.5)  # slots counted as the LISTEN window
_ID_RADIUS = 8                # bins (+-40 ms) for chart identification


def _num(x: float) -> float | int:
    return int(x) if float(x).is_integer() else float(x)


def library_json(lib: ChartLibrary) -> dict:
    charts = []
    for chart in lib.charts:
        rounds = []
        for rnd in chart.rounds:
            rnd.sort()
            item: dict = {"slots": [_num(n.slot) for n in rnd.notes],
                          "pattern": canonical(rnd.pattern)}
            unsure = [_num(n.slot) for n in rnd.notes if n.unsure]
            if unsure:
                item["unsure"] = unsure
            item.update(rnd.extra)
            rounds.append(item)
        charts.append({"song": chart.song, "level": chart.level, "bar": chart.bar,
                       "count_in": chart.count_in, **chart.extra, "rounds": rounds})
    return {"version": lib.version, "about": lib.about, **lib.extra, "charts": charts}


def save_library(lib: ChartLibrary) -> Path:
    """Write the library back in place. The first save keeps the original as ``.bak``."""
    backup = lib.path.with_name(lib.path.name + ".bak")
    if lib.path.exists() and not backup.exists():
        shutil.copy2(lib.path, backup)
    text = json.dumps(library_json(lib), ensure_ascii=False, indent=1) + "\n"
    tmp = lib.path.with_name(lib.path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, lib.path)
    for chart in lib.charts:
        for rnd in chart.rounds:
            labels = canonical(rnd.pattern)
            for note, cls in zip(rnd.notes, labels):
                note.cls = cls
                note.edited = False
    lib.dirty = False
    return backup


def fmt_slot(slot: float) -> str:
    return str(int(slot)) if float(slot).is_integer() else f"{slot:g}"


# --------------------------------------------------------------------- evidence
@dataclass
class Evidence:
    """Key and whoosh scores max-pooled into ``BIN``-second bins from t = 0.

    ``keys[k][j]`` is the largest key-``k`` score whose detection time (with the key's
    ``KEY_TIME_OFFSET``) falls in bin ``j``; ``whoosh[j]`` likewise for the whoosh.
    """

    keys: dict[str, np.ndarray]
    whoosh: np.ndarray
    duration: float

    def key_score(self, key: str, t: float, tol: float = 0.04) -> float:
        return _window_max(self.keys[key], t, tol)[1]

    def whoosh_peak(self, t: float, tol: float = 0.03) -> tuple[float, float]:
        return _window_max(self.whoosh, t, tol)


def _window_max(a: np.ndarray, t: float, tol: float) -> tuple[float, float]:
    """(time, value) of the largest bin within ``t +- tol``; (t, 0) outside the data."""
    i0 = max(0, int(np.floor((t - tol) / BIN)))
    i1 = min(len(a), int(np.floor((t + tol) / BIN)) + 1)
    if i1 <= i0:
        return t, 0.0
    j = i0 + int(np.argmax(a[i0:i1]))
    return (j + 0.5) * BIN, float(a[j])


def pool(curve: np.ndarray, rate: float, t0: float, duration: float) -> np.ndarray:
    """Max-pool a curve sampled at ``t0 + i / rate`` into ``BIN`` bins over the recording."""
    n = int(np.ceil(duration / BIN)) + 1
    out = np.zeros(n, dtype=np.float32)
    if len(curve) == 0:
        return out
    j = np.floor((t0 + np.arange(len(curve)) / rate) / BIN).astype(np.int64)
    ok = (j >= 0) & (j < n)
    if not ok.any():
        return out
    jv = j[ok]
    cv = np.asarray(curve, dtype=np.float64)[ok]
    starts = np.flatnonzero(np.r_[True, jv[1:] != jv[:-1]])
    out[jv[starts]] = np.maximum(np.maximum.reduceat(cv, starts), 0.0)
    return out


def make_evidence(curves: dict[str, np.ndarray], whoosh: np.ndarray, duration: float) -> Evidence:
    keys = {k: pool(c, ra.SR_HPSS, ra.PRE + ra.KEY_TIME_OFFSET[k], duration)
            for k, c in curves.items()}
    return Evidence(keys, pool(whoosh, ra.SR, ra.WHOOSH_PRE, duration), duration)


# -------------------------------------------------------------------- alignment
@dataclass
class Alignment:
    chart: Chart
    origin: float           # LISTEN whoosh of chart round 1, recording seconds
    bar: float
    first: int = 0          # first chart round inside the recording (0-based)
    stop: int = 0           # one past the last
    hits: int = 0           # chart notes with a detection
    expected: int = 0       # chart notes inside the recording
    detected: int = 0       # detections inside the chart's LISTEN windows
    whooshes: int = 0       # rounds with a whoosh at their LISTEN start
    residual_ms: float = 0.0
    manual: bool = False

    def listen(self, r: int) -> float:
        return self.origin + 2.0 * r * self.bar

    def grid(self, r: int, slot: float) -> float:
        return self.listen(r) + (slot + SLOT_OFFSET) * self.bar / 16.0

    @property
    def start(self) -> float:
        return self.listen(self.first)

    @property
    def end(self) -> float:
        return self.listen(self.stop)

    @property
    def rounds(self) -> range:
        return range(self.first, self.stop)

    @property
    def f1(self) -> float:
        total = self.expected + self.detected
        return 2.0 * self.hits / total if total else 0.0

    def summary(self) -> str:
        return (f"{self.chart.title} · R{self.first + 1:02d}-R{self.stop:02d} @ {self.start:.2f}s · "
                f"小节 {self.bar:.4f}s · 命中 {self.hits}/{self.expected} · "
                f"LISTEN 内检出 {self.detected} · whoosh {self.whooshes}/{len(self.rounds)} · "
                f"F1 {self.f1:.2f} · 残差 {self.residual_ms:.0f} ms")


@dataclass
class _Template:
    chart: Chart
    notes: np.ndarray
    windows: np.ndarray
    starts: np.ndarray


def _impulses(times: list[float] | np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    idx = np.floor(np.asarray(times, dtype=np.float64) / BIN).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < n)]
    np.add.at(out, idx, 1.0)
    return out


def _dilate(x: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or len(x) == 0:
        return x.copy()
    padded = np.pad(x, radius)
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1).max(axis=1)


def _template(chart: Chart) -> _Template:
    b = chart.bar
    m = int(np.ceil(2.0 * len(chart.rounds) * b / BIN)) + 1
    times = [2 * r * b + (n.slot + SLOT_OFFSET) * b / 16.0
             for r, rnd in enumerate(chart.rounds) for n in rnd.notes]
    windows = np.zeros(m)
    for r in range(len(chart.rounds)):
        lo = int(np.floor((2 * r * b + (SLOT_OFFSET + LISTEN_WINDOW[0]) * b / 16.0) / BIN))
        hi = int(np.floor((2 * r * b + (SLOT_OFFSET + LISTEN_WINDOW[1]) * b / 16.0) / BIN))
        windows[max(lo, 0):min(hi, m)] = 1.0
    starts = _impulses([2 * r * b for r in range(len(chart.rounds))], m)
    return _Template(chart, _impulses(times, m), windows, starts)


def _grid_times(notes: list[ra.Note]) -> np.ndarray:
    return np.array([n.t - DELTA.get(n.key, 0.0) for n in notes], dtype=np.float64)


def _scan(templates: list[_Template], det: np.ndarray, whoosh: np.ndarray,
          ) -> tuple[float, _Template, float] | None:
    """Best (score, template, origin) over all charts and offsets."""
    n = len(det)
    if n == 0 or not templates:
        return None
    longest = max(len(t.notes) for t in templates)
    nfft = 1 << (n + longest - 2).bit_length()
    f_det = np.fft.rfft(det, nfft)
    f_dil = np.fft.rfft(_dilate(det, _ID_RADIUS), nfft)
    f_valid = np.fft.rfft(np.ones(n), nfft)
    f_wh = np.fft.rfft(whoosh, nfft)
    best: tuple[float, _Template, float] | None = None
    for tpl in templates:
        m = len(tpl.notes)

        def corr(f_sig: np.ndarray, kernel: np.ndarray, m: int = m) -> np.ndarray:
            return np.fft.irfft(f_sig * np.fft.rfft(kernel[::-1], nfft), nfft)[: n + m - 1]

        hits = corr(f_dil, tpl.notes)
        expected = corr(f_valid, tpl.notes)
        detected = corr(f_det, tpl.windows)
        wh = corr(f_wh, tpl.starts)
        score = 2.0 * hits - 0.5 * expected - 0.5 * detected + wh
        score[expected < 2.5] = -np.inf
        i = int(np.argmax(score))
        if np.isfinite(score[i]) and (best is None or score[i] > best[0]):
            best = (float(score[i]), tpl, (i - (m - 1)) * BIN)
    return best


def _bounds(al: Alignment, duration: float) -> tuple[int, int]:
    count = len(al.chart.rounds)
    first = 0
    while first < count and al.listen(first) + 2.0 * al.bar <= 0.0:
        first += 1
    stop = count
    while stop > first and al.listen(stop - 1) >= duration:
        stop -= 1
    return first, stop


def _nearest(u: np.ndarray, t: float) -> int | None:
    if len(u) == 0:
        return None
    i = int(np.searchsorted(u, t))
    cands = [j for j in (i - 1, i) if 0 <= j < len(u)]
    return min(cands, key=lambda j: abs(u[j] - t))


def _measure(al: Alignment, notes: list[ra.Note], evidence: Evidence) -> None:
    al.first, al.stop = _bounds(al, evidence.duration)
    u = _grid_times(notes)
    tol = MATCH_TOL * al.bar / 16.0
    hits = expected = detected = whooshes = 0
    residuals: list[float] = []
    for r in al.rounds:
        for note in al.chart.rounds[r].notes:
            g = al.grid(r, note.slot)
            if not 0.0 <= g < evidence.duration:
                continue
            expected += 1
            j = _nearest(u, g)
            if j is not None and abs(u[j] - g) <= tol:
                hits += 1
                residuals.append(u[j] - g)
        lo = al.listen(r) + (SLOT_OFFSET + LISTEN_WINDOW[0]) * al.bar / 16.0
        hi = al.listen(r) + (SLOT_OFFSET + LISTEN_WINDOW[1]) * al.bar / 16.0
        detected += int(np.count_nonzero((u >= lo) & (u < hi)))
        if evidence.whoosh_peak(al.listen(r))[1] >= WHOOSH_ANCHOR:
            whooshes += 1
    al.hits, al.expected, al.detected, al.whooshes = hits, expected, detected, whooshes
    al.residual_ms = float(np.median(np.abs(residuals)) * 1000.0) if residuals else 0.0


def fit(al: Alignment, notes: list[ra.Note], evidence: Evidence) -> Alignment:
    """Refine origin and bar by least squares on matched notes and whooshes."""
    u = _grid_times(notes)
    chart = al.chart
    for _ in range(3):
        xs: list[float] = []
        ys: list[float] = []
        tol = MATCH_TOL * al.bar / 16.0
        for r, rnd in enumerate(chart.rounds):
            for note in rnd.notes:
                g = al.grid(r, note.slot)
                j = _nearest(u, g)
                if j is not None and abs(u[j] - g) <= tol:
                    xs.append(2.0 * r + (note.slot + SLOT_OFFSET) / 16.0)
                    ys.append(float(u[j]))
            tw, sw = evidence.whoosh_peak(al.listen(r))
            if sw >= WHOOSH_ANCHOR:
                xs.append(2.0 * r)
                ys.append(tw)
        if len(xs) < 4:
            break
        design = np.c_[np.ones(len(xs)), np.asarray(xs)]
        y = np.asarray(ys)
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        keep = np.abs(y - design @ coef) <= 0.025
        if keep.sum() >= 4:
            coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        origin, bar = float(coef[0]), float(coef[1])
        if abs(bar / chart.bar - 1.0) > 0.01:
            break
        al.origin, al.bar = origin, bar
    _measure(al, notes, evidence)
    return al


def _signals(notes: list[ra.Note], evidence: Evidence,
             used: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(evidence.whoosh)
    free = [x for x in notes if not any(a <= x.t <= b for a, b in used)]
    det = np.minimum(_impulses(_grid_times(free), n), 1.0)
    wh = _dilate(np.clip((evidence.whoosh.astype(np.float64) - 0.30) / 0.30, 0.0, 1.0), 4)
    for a, b in used:
        wh[max(0, int(a / BIN)):max(0, int(b / BIN) + 1)] = 0.0
    return det, wh


def acceptable(al: Alignment) -> bool:
    return al.hits >= max(6, 0.5 * al.expected) and al.f1 >= 0.5


def identify(library: ChartLibrary, notes: list[ra.Note], evidence: Evidence,
             max_charts: int = 8) -> list[Alignment]:
    """Find the library charts played in a recording, in time order."""
    templates = [_template(c) for c in library.charts if c.rounds]
    used: list[tuple[float, float]] = []
    found: list[Alignment] = []
    for _ in range(max_charts):
        det, wh = _signals(notes, evidence, used)
        best = _scan(templates, det, wh)
        if best is None:
            break
        _, tpl, origin = best
        al = fit(Alignment(tpl.chart, origin, tpl.chart.bar), notes, evidence)
        if not acceptable(al) or any(al.start < b and a < al.end for a, b in used):
            break
        found.append(al)
        used.append((al.start - 0.5, al.end + 0.5))
    found.sort(key=lambda a: a.origin)
    return found


def align_chart(chart: Chart, notes: list[ra.Note], evidence: Evidence) -> Alignment | None:
    """Best placement of one chart, accepted or not (the user picked it)."""
    if not chart.rounds:
        return None
    det, wh = _signals(notes, evidence, [])
    best = _scan([_template(chart)], det, wh)
    if best is None:
        return None
    al = fit(Alignment(chart, best[2], chart.bar), notes, evidence)
    al.manual = True
    return al


# ----------------------------------------------------------------------- checks
@dataclass
class NoteCheck:
    index: int
    note: ChartNote
    t: float                         # grid time
    scores: dict[str, float]
    key: str = ""                    # chosen key ("" = no choice)
    detection: ra.Note | None = None
    status: str = "miss"             # ok | key | weak | miss


@dataclass
class RoundCheck:
    alignment: Alignment
    round: int                       # chart round (0-based)
    listen: float
    bar: float
    notes: list[NoteCheck]
    extras: list[ra.Note]
    mapping: dict[str, str]
    margin: float
    runner_up: dict[str, str]
    window: list[ra.Note] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"R{self.round + 1:02d}"

    def slot_of(self, t_detection: float, key: str) -> float:
        return (t_detection - DELTA.get(key, 0.0) - self.listen) / (self.bar / 16.0) - SLOT_OFFSET




def check_round(al: Alignment, r: int, notes: list[ra.Note], evidence: Evidence) -> RoundCheck:
    rnd = al.chart.rounds[r]
    rnd.sort()
    s16 = al.bar / 16.0
    items = []
    for i, note in enumerate(rnd.notes):
        g = al.grid(r, note.slot)
        tol = KEY_SCORE_SLOTS * s16
        items.append(NoteCheck(i, note, g, {k: evidence.key_score(k, g + DELTA[k], tol) for k in KEYS}))
    mapping, margin, runner = assign([it.scores for it in items], rnd.pattern)
    listen = al.listen(r)
    lo = listen + (SLOT_OFFSET + LISTEN_WINDOW[0]) * s16
    hi = listen + (SLOT_OFFSET + LISTEN_WINDOW[1]) * s16
    window = [d for d in notes if lo <= d.t - DELTA.get(d.key, 0.0) < hi]
    used: set[int] = set()
    tol = MATCH_TOL * s16
    for it in items:
        it.key = mapping.get(it.note.cls, "")
        best = None
        for j, d in enumerate(window):
            gap = abs(d.t - DELTA.get(d.key, 0.0) - it.t)
            if j not in used and gap <= tol and (best is None or gap < best[0]):
                best = (gap, j)
        if best is not None:
            used.add(best[1])
            it.detection = window[best[1]]
            it.status = "ok" if it.detection.key == it.key else "key"
        elif it.key and it.scores[it.key] >= WEAK_SCORE:
            it.status = "weak"
        else:
            it.status = "miss"
    extras = [d for j, d in enumerate(window) if j not in used]
    return RoundCheck(al, r, listen, al.bar, items, extras, mapping, margin, runner, window)


def check_alignment(al: Alignment, notes: list[ra.Note], evidence: Evidence) -> list[RoundCheck]:
    return [check_round(al, r, notes, evidence) for r in al.rounds]


def row_text(rc: RoundCheck, what: str = "keys") -> str:
    """One round in the user's notation (16 cells, 32 when a note sits on a half slot).

    ``what``: ``keys`` (chosen keys), ``classes`` (X/Y/Z) or ``detected`` (detector).
    """
    half = any(not float(it.note.slot).is_integer() for it in rc.notes)
    scale = 2 if half else 1
    cells = ["."] * (16 * scale)
    if what == "detected":
        for d in rc.window:
            j = int(round(rc.slot_of(d.t, d.key) * scale))
            if 0 <= j < len(cells):
                cells[j] = d.key
    else:
        for it in rc.notes:
            j = int(round(it.note.slot * scale))
            if 0 <= j < len(cells):
                cells[j] = (it.key or "?") if what == "keys" else it.note.cls
    return "".join(cells)


@dataclass
class ReviewItem:
    t: float
    kind: str
    text: str
    check: RoundCheck
    note: int | None = None


REVIEW_KINDS = {
    "unsure": "待核对",
    "half": "半拍",
    "miss": "听不到",
    "key": "方向",
    "extra": "多出",
    "margin": "分配",
}


def review_items(checks: list[RoundCheck]) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    for rc in checks:
        title = f"{rc.alignment.chart.number:02d} {rc.label}"
        for it in rc.notes:
            where = f"{title} 第 {fmt_slot(it.note.slot)} 位"
            if it.note.unsure:
                items.append(ReviewItem(it.t, "unsure", f"{where}：谱上标记待核对", rc, it.index))
            if not float(it.note.slot).is_integer():
                items.append(ReviewItem(it.t, "half", f"{where}：三十二分音", rc, it.index))
            top = max(it.scores.values()) if it.scores else 0.0
            if it.status == "miss" and top < NO_EVIDENCE:
                items.append(ReviewItem(it.t, "miss", f"{where}：录音里听不到（最高 {top:.2f}）",
                                        rc, it.index))
            if it.status == "key" and it.detection is not None:
                items.append(ReviewItem(it.t, "key", f"{where}：检出 {it.detection.key}，"
                                        f"按同键结构选的是 {it.key}", rc, it.index))
        for d in rc.extras:
            if d.score >= EXTRA_REVIEW:
                slot = rc.slot_of(d.t, d.key)
                items.append(ReviewItem(d.t, "extra", f"{title} 第 {slot:.1f} 位：检出 {d.key} "
                                        f"{d.score:.2f}，谱上没有", rc))
        if rc.notes and rc.margin < MARGIN_REVIEW:
            items.append(ReviewItem(rc.listen, "margin", f"{title}：方向选择没把握"
                                    f"（领先 {rc.margin:.2f}）", rc))
    items.sort(key=lambda item: item.t)
    return items
