"""Timeline rows of the debug UI on the recording's time axis (video-editor style).

Rows
----
- Ruler: round labels (chart rounds once a chart is aligned) and each chart's title.
- 谱面: the aligned chart. A note takes the key chosen for its round. Filled = the
  detector heard it; pale = only a weak score; hollow = nothing there; yellow corner =
  the detector heard another key; orange frame + "?" = marked unsure in the chart file;
  "½" = half slot; white dot = edited, not saved. The PLAY bar shows dashed press
  targets one bar later. The brighter grid line is slot 0 (first beat after the whoosh).
- 检出: the offline detector's notes; a yellow foot = inside a chart round but not on
  the chart.
- 证据: A/W/D template scores (whoosh in grey) from 0 to 1, the maximum per pixel; the
  dotted line is 0.5.

During playback only the playhead moves; the rest is redrawn when the view pages, the
data changes or the window is resized.

Tunables
--------
- ``DEFAULT_VIEW_ROUNDS = 3`` rounds in view (0 = everything).
- ``MARGIN_LEFT``, ``MARGIN_RIGHT``, ``RULER_H``, ``ROW_C``, ``ROW_L``, ``ROW_S``: geometry.
- ``LOOKAHEAD = 0.2 s``: a seek to just before a whoosh already shows that round.
- ``COLORS``: key colours (also used by the side panel).
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

import numpy as np

from obsyc.agent import rhythm_audio as ra

from . import charts

COLORS = {"A": "#e5646a", "W": "#56c271", "D": "#5c9ded", "": "#9a9ab0"}
WHOOSH_COLOR = "#7c7c8c"
BG = "#121218"
LISTEN_BG = "#23232e"
PLAY_BG = "#18181f"
EVIDENCE_BG = "#15151b"
EVIDENCE_LISTEN = "#1b1b24"
GRID = "#2e2e3a"
GRID_BEAT = "#464658"
GRID_ZERO = "#8080a0"
TEXT = "#d7d7e0"
MUTED = "#8c8ca0"
UNSURE = "#ffa94d"
WARN = "#ffd43b"
SELECT = "#ffffff"
PLAYHEAD = "#ffd166"
MARGIN_LEFT = 46
MARGIN_RIGHT = 10
RULER_H = 22
ROW_C = 58
ROW_L = 32
ROW_S = 92
LOOKAHEAD = 0.2  # s: the playhead counts as in a round this long before its whoosh
GAP = 4
DEFAULT_VIEW_ROUNDS = 3
FONT = ("Microsoft YaHei UI", 9)
SMALL = ("Consolas", 8)
SMALL_B = ("Consolas", 8, "bold")
MONO = ("Consolas", 9)
MONO_B = ("Consolas", 9, "bold")


def _mix(color: str, other: str, a: float) -> str:
    """Blend ``a`` of ``color`` with ``1 - a`` of ``other`` (both ``#rrggbb``)."""
    c1 = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    c2 = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a * x + (1 - a) * y):02x}" for x, y in zip(c1, c2))


@dataclass
class ViewRound:
    listen: float
    bar: float
    label: str
    check: charts.RoundCheck | None = None
    title: str = ""


@dataclass
class TimelineModel:
    rounds: list[ViewRound]
    notes: list[ra.Note]
    off_chart: set[int]              # id() of detections in a chart round but not on it
    evidence: charts.Evidence | None
    duration: float


class TimelineView(tk.Canvas):
    def __init__(self, master, on_seek=None, on_pick=None, on_edit=None, **kwargs):
        height = RULER_H + ROW_C + ROW_L + ROW_S + 2 * GAP + 8
        super().__init__(master, bg=BG, highlightthickness=0, height=height, **kwargs)
        self.on_seek = on_seek
        self.on_pick = on_pick
        self.on_edit = on_edit
        self.model: TimelineModel | None = None
        self.time = 0.0
        self.view_rounds = DEFAULT_VIEW_ROUNDS
        self.view_start = 0.0
        self.view_span = 1.0
        self.selection: tuple[charts.RoundCheck, int] | None = None
        self.edit_mode = False
        self._hits: list[tuple[float, float, charts.RoundCheck, int]] = []
        self._current = -1
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_click)
        self.bind("<Shift-Button-1>", lambda e: self._on_click(e, half=True))
        self.bind("<Button-3>", self._on_right)

    # ----------------------------------------------------------------- geometry
    @property
    def y_c(self) -> int:
        return RULER_H

    @property
    def y_l(self) -> int:
        return RULER_H + ROW_C + GAP

    @property
    def y_s(self) -> int:
        return self.y_l + ROW_L + GAP

    @property
    def y_end(self) -> int:
        return self.y_s + ROW_S

    def _plot_width(self) -> int:
        return max(1, self.winfo_width() - MARGIN_LEFT - MARGIN_RIGHT)

    def time_to_x(self, t: float) -> float:
        return MARGIN_LEFT + (t - self.view_start) / max(1e-6, self.view_span) * self._plot_width()

    def x_to_time(self, x: float) -> float:
        return self.view_start + (x - MARGIN_LEFT) / self._plot_width() * self.view_span

    # ----------------------------------------------------------------------- API
    def set_model(self, model: TimelineModel | None, keep_view: bool = False) -> None:
        self.model = model
        if not keep_view:
            self._view_for_time(self.time)
        self._current = self._round_at(self.time)
        self.redraw()

    def set_time(self, t: float) -> None:
        self.time = t
        if self.model is None:
            return
        lo = self.view_start + 0.02 * self.view_span
        hi = self.view_start + 0.98 * self.view_span
        current = self._round_at(t)
        if not lo <= t <= hi:
            self._view_for_time(t)
            self._current = current
            self.redraw()
        elif current != self._current:
            self._current = current
            self.redraw()
        else:
            self._draw_playhead()

    def set_view_rounds(self, rounds: int) -> None:
        self.view_rounds = max(0, int(rounds))
        self._view_for_time(self.time)
        self.redraw()

    def set_selection(self, selection: tuple[charts.RoundCheck, int] | None) -> None:
        self.selection = selection
        self.redraw()

    def current_round(self) -> ViewRound | None:
        if self.model is None or self._current < 0:
            return None
        return self.model.rounds[self._current]

    def round_index_at(self, t: float) -> int:
        return self._round_at(t)

    # ---------------------------------------------------------------------- view
    def _round_at(self, t: float) -> int:
        if self.model is None:
            return -1
        t += LOOKAHEAD
        for i, vr in enumerate(self.model.rounds):
            if vr.listen <= t < vr.listen + 2.0 * vr.bar:
                return i
        return -1

    def _view_for_time(self, t: float) -> None:
        if self.model is None:
            self.view_start, self.view_span = 0.0, 1.0
            return
        rounds = self.model.rounds
        duration = max(1.0, self.model.duration)
        if self.view_rounds <= 0 or not rounds:
            first = min([0.0] + [r.listen for r in rounds])
            last = max([duration] + [r.listen + 2.0 * r.bar for r in rounds])
            self.view_start, self.view_span = first, last - first
            return
        i = self._round_at(t)
        if i >= 0:
            span = 2.0 * rounds[i].bar * self.view_rounds + 0.5
            self.view_start, self.view_span = rounds[i].listen - 0.3, span
            return
        nearest = min(rounds, key=lambda r: abs(r.listen - t))
        span = 2.0 * nearest.bar * self.view_rounds + 0.5
        self.view_start, self.view_span = t - 0.1 * span, span

    # ---------------------------------------------------------------------- draw
    def redraw(self) -> None:
        self.delete("all")
        self._hits = []
        width = self.winfo_width()
        if width <= MARGIN_LEFT + MARGIN_RIGHT + 10:
            return
        if self.model is None:
            self._draw_labels(width)
            self.create_text(MARGIN_LEFT + 8, self.y_c + 12, anchor="nw", text="尚未加载录屏",
                             fill=MUTED, font=FONT)
            return
        self.create_rectangle(MARGIN_LEFT, self.y_s, width - MARGIN_RIGHT, self.y_end,
                              fill=EVIDENCE_BG, outline="")
        t0, t1 = self.view_start, self.view_start + self.view_span
        for i, vr in enumerate(self.model.rounds):
            if vr.listen + 2.0 * vr.bar < t0 or vr.listen > t1:
                continue
            self._draw_round(vr, i == self._current)
        self._draw_detections(t0, t1)
        self._draw_evidence(width)
        # mask whatever spilled into the margins, then label the rows
        self.create_rectangle(0, 0, MARGIN_LEFT - 1, self.y_end + 8, fill=BG, outline="")
        self.create_rectangle(width - MARGIN_RIGHT + 1, 0, width, self.y_end + 8, fill=BG, outline="")
        self._draw_labels(width)
        self._draw_playhead()

    def _draw_labels(self, width: int) -> None:
        self.create_text(6, self.y_c + ROW_C / 2, anchor="w", text="谱面", fill=TEXT, font=FONT)
        self.create_text(6, self.y_l + ROW_L / 2, anchor="w", text="检出", fill=TEXT, font=FONT)
        self.create_text(6, self.y_s + 12, anchor="w", text="证据", fill=TEXT, font=FONT)
        y_half = self.y_s + ROW_S - 2 - 0.5 * (ROW_S - 4)
        self.create_text(MARGIN_LEFT - 4, y_half, anchor="e", text="0.5", fill=MUTED, font=SMALL)
        if self.edit_mode:
            self.create_text(width - MARGIN_RIGHT, 3, anchor="ne", fill=UNSURE, font=FONT,
                             text="编辑：点空位加音（Shift=半拍），右键改组，Delete 删除")

    def _draw_round(self, vr: ViewRound, current: bool) -> None:
        x0 = self.time_to_x(vr.listen)
        x1 = self.time_to_x(vr.listen + vr.bar)
        x2 = self.time_to_x(vr.listen + 2.0 * vr.bar)
        yc, yl = self.y_c, self.y_l
        for y, h in ((yc, ROW_C), (yl, ROW_L)):
            self.create_rectangle(x0, y, x1, y + h, fill=LISTEN_BG, outline="")
            self.create_rectangle(x1, y, x2, y + h, fill=PLAY_BG, outline="")
        self.create_rectangle(x0, self.y_s, x1, self.y_end, fill=EVIDENCE_LISTEN, outline="")
        if current:
            self.create_rectangle(x0, yc - 1, x2, yl + ROW_L + 1, outline="#6c6c8c")
        px16 = (x1 - x0) / 16.0
        for half, base in ((0, vr.listen), (1, vr.listen + vr.bar)):
            for k in range(16):
                if px16 < 5.0 and k % 4:
                    continue
                if k == charts.SLOT_OFFSET and half == 0:
                    color = GRID_ZERO
                elif k % 4 == 0:
                    color = GRID_BEAT
                else:
                    color = GRID
                x = self.time_to_x(base + k * vr.bar / 16.0)
                self.create_line(x, yc + 3, x, yc + ROW_C - 3, fill=color)
                self.create_line(x, yl + 3, x, yl + ROW_L - 3, fill=color)
        self.create_text(x0 + 3, RULER_H / 2, anchor="w", text=vr.label,
                         fill=TEXT if current else MUTED, font=MONO_B if current else MONO)
        if vr.title:
            self.create_line(x0, 1, x0, yl + ROW_L, fill="#9a9ab8")
            self.create_text(x0 + 34, RULER_H / 2, anchor="w", text=vr.title, fill="#b9c8ff", font=FONT)
        if vr.check is not None:
            self._draw_chart(vr.check, px16)

    def _draw_chart(self, rc: charts.RoundCheck, px16: float) -> None:
        top, bottom = self.y_c + 11, self.y_c + ROW_C - 14
        w = max(5.0, min(px16 * 0.72, 18.0))
        for it in rc.notes:
            x = self.time_to_x(it.t)
            color = COLORS.get(it.key, COLORS[""])
            a, b = x - w / 2, x + w / 2
            if it.status in ("ok", "key"):
                self.create_rectangle(a, top, b, bottom, fill=color, outline="")
                text_color = "#101014"
            elif it.status == "weak":
                self.create_rectangle(a, top, b, bottom, fill=_mix(color, LISTEN_BG, 0.45), outline=color)
                text_color = TEXT
            else:
                self.create_rectangle(a + 1, top + 1, b - 1, bottom - 1, outline=color, width=2)
                text_color = color
            if it.status == "key":
                self.create_polygon(b - 7, top, b, top, b, top + 7, fill=WARN, outline="")
            if w >= 7.5 and it.key:
                self.create_text(x, (top + bottom) / 2, text=it.key, fill=text_color,
                                 font=MONO_B if w >= 11 else SMALL_B)
            if px16 >= 11:
                self.create_text(x, bottom + 7, text=it.note.cls, fill=MUTED, font=SMALL)
            marks = ""
            if it.note.unsure:
                self.create_rectangle(a - 3, top - 3, b + 3, bottom + 3, outline=UNSURE, width=1, dash=(3, 2))
                marks += "?"
            if not float(it.note.slot).is_integer():
                marks += "½"
            if it.note.edited:
                marks += "•"
            if marks:
                self.create_text(x, top - 6, text=marks, font=SMALL_B,
                                 fill=UNSURE if it.note.unsure else TEXT)
            if self.selection and self.selection[0] is rc and self.selection[1] == it.index:
                self.create_rectangle(a - 2, top - 2, b + 2, bottom + 2, outline=SELECT, width=2)
            xp = self.time_to_x(it.t + rc.bar)
            self.create_rectangle(xp - w / 2, top + 5, xp + w / 2, bottom - 5, outline=color, dash=(2, 2))
            self._hits.append((x, w, rc, it.index))

    def _draw_detections(self, t0: float, t1: float) -> None:
        if self.model is None:
            return
        yl = self.y_l
        rounds = [r for r in self.model.rounds if r.listen + 2 * r.bar >= t0 and r.listen <= t1]
        bar = rounds[0].bar if rounds else 2.0
        roomy = (self.time_to_x(t0 + bar / 16.0) - self.time_to_x(t0)) >= 10.0
        for d in self.model.notes:
            if d.t < t0 - 0.1 or d.t > t1 + 0.1:
                continue
            x = self.time_to_x(d.t)
            color = COLORS.get(d.key, TEXT)
            self.create_line(x, yl + 4, x, yl + ROW_L - 7, fill=color, width=2)
            if roomy:
                self.create_text(x + 3, yl + ROW_L / 2 - 2, anchor="w", text=d.key, fill=color, font=SMALL_B)
            if id(d) in self.model.off_chart:
                self.create_rectangle(x - 4, yl + ROW_L - 6, x + 4, yl + ROW_L - 3, fill=WARN, outline="")

    def _draw_evidence(self, width: int) -> None:
        if self.model is None or self.model.evidence is None:
            return
        ev = self.model.evidence
        xa, xb = MARGIN_LEFT, width - MARGIN_RIGHT
        if xb - xa < 4:
            return
        cols = np.arange(xa, xb + 1, dtype=np.float64)
        times = self.view_start + (cols - MARGIN_LEFT) / self._plot_width() * self.view_span
        y0, h = self.y_s, ROW_S
        y_half = y0 + h - 2 - 0.5 * (h - 4)
        self.create_line(xa, y_half, xb, y_half, fill=GRID_BEAT, dash=(1, 3))
        series = [(ev.whoosh, WHOOSH_COLOR)] + [(ev.keys[k], COLORS[k]) for k in charts.KEYS if k in ev.keys]
        for arr, color in series:
            if len(arr) == 0:
                continue
            edges = np.clip(np.floor(times / charts.BIN).astype(np.int64), 0, len(arr) - 1)
            # the last reduceat segment runs to the end of its input: cut it at the view
            vals = np.maximum.reduceat(arr[: edges[-1] + 1], edges[:-1]).astype(np.float64)
            inside = (times[:-1] >= 0.0) & (times[:-1] <= ev.duration)
            vals = np.where(inside, np.clip(vals, 0.0, 1.0), 0.0)
            coords = np.empty(2 * len(vals))
            coords[0::2] = cols[:-1]
            coords[1::2] = y0 + h - 2 - vals * (h - 4)
            self.create_line(*coords.tolist(), fill=color, width=1)

    def _draw_playhead(self) -> None:
        self.delete("playhead")
        x = self.time_to_x(self.time)
        if MARGIN_LEFT - 1 <= x <= self.winfo_width() - MARGIN_RIGHT + 1:
            self.create_line(x, 2, x, self.y_end + 3, fill=PLAYHEAD, width=2, tags="playhead")

    # -------------------------------------------------------------------- events
    def _hit(self, x: float) -> tuple[charts.RoundCheck, int] | None:
        best = None
        for xc, w, rc, idx in self._hits:
            gap = abs(xc - x)
            if gap <= max(6.0, w / 2 + 2) and (best is None or gap < best[0]):
                best = (gap, rc, idx)
        return (best[1], best[2]) if best else None

    def _listen_round(self, t: float) -> ViewRound | None:
        if self.model is None:
            return None
        for vr in self.model.rounds:
            if vr.listen <= t < vr.listen + vr.bar:
                return vr
        return None

    def _on_click(self, event, half: bool = False) -> None:
        if self.model is None:
            return
        t = self.x_to_time(event.x)
        if self.y_c <= event.y < self.y_c + ROW_C:
            hit = self._hit(event.x)
            if hit is not None:
                if self.on_pick:
                    self.on_pick(*hit)
                return
            vr = self._listen_round(t)
            if self.edit_mode and vr is not None and vr.check is not None:
                rc = vr.check
                slot = (t - rc.listen) / (rc.bar / 16.0) - charts.SLOT_OFFSET
                slot = round(slot * 2.0) / 2.0 if half else float(round(slot))
                if 0.0 <= slot <= 11.5:
                    if self.on_edit:
                        self.on_edit("add", rc, slot)
                    return
        if self.on_seek:
            self.on_seek(max(0.0, t))

    def _on_right(self, event) -> None:
        if not self.edit_mode or not (self.y_c <= event.y < self.y_c + ROW_C):
            return
        hit = self._hit(event.x)
        if hit is not None and self.on_edit:
            self.on_edit("cycle", *hit)
