"""Pre-encoded rhythm-challenge charts: the library in ``resource/audio/rhythm/charts.json``.

Every song of the rhythm challenge has an easy, a normal and a hard chart. A chart fixes
the rhythm of each round and which of its notes share a key; the game draws the keys
themselves anew every round of every play, so the library stores slots and same-key
patterns, never keys. Live play only has to tell the keys apart.

File format (version 1)
-----------------------
``{"version": 1, "about": ..., "charts": [{"song", "level", "bar", "count_in", "rounds":
[{"slots": [...], "pattern": "XYXY", "unsure": [...]}]}]}``. A round is a LISTEN bar then a
PLAY bar of ``bar`` seconds. Slot ``s`` (sixteenths, may be .5) sounds
``(s + SLOT_OFFSET) * bar / 16`` after the round's LISTEN whoosh, so slot 0 is the first
beat after it, and the player repeats the bar one bar later. In ``pattern`` equal letters
share a key and different letters never do; letters are named in order of first use
(``canonical``). ``count_in`` holds the 3-2-1 beeps found before the song, in beats
(``bar / 4``) relative to its first whoosh; ``count_in_beats`` gives a song's whole
count-in from them. ``unsure`` lists slots still waiting for a manual check.
Unknown fields are kept when the debug UI saves the file.

Timing model
------------
Chart round ``r`` (0-based) starts at ``origin + 2 r bar``. The streaming detector reports
a note of key ``k`` at its grid time + ``DELTA[k]``, measured on game audio against the
whoosh grid.

Key choice
----------
``assign`` scores every one-to-one map from a round's classes (X/Y/Z) to A/W/D by the sum
of the notes' key scores and returns the best map with its lead over the runner-up.

The debug UI (``tests/rhythm_audio_debug``) edits the same objects; ``ChartNote.edited``
and ``ChartLibrary.dirty`` only serve it.
"""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from obsyc.agent.rhythm_audio import DEFAULT_TEMPLATE_DIR, EVIDENCE_BIN, KEYS

DEFAULT_CHARTS = DEFAULT_TEMPLATE_DIR / "charts.json"

CLASSES = "XYZ"
LEVELS = {"easy": "简单", "normal": "中等", "hard": "困难"}
LEVEL_BY_NAME = {name: level for level, name in LEVELS.items()}
# Detection time minus grid time per key (A -24, D -34, W -50 ms).
DELTA = {"A": -0.024, "D": -0.034, "W": -0.050}
# Slot 0 is the first beat (four sixteenths) after the LISTEN whoosh.
SLOT_OFFSET = 4
# A round's notes sit on slots 0 to SLOTS - 0.5, in half sixteenths: the rest of its bar.
SLOTS = 12
# Key scores are max-pooled into bins of this many seconds.
BIN = EVIDENCE_BIN
# A detection this many sixteenths from a chart note matches it.
MATCH_TOL = 0.35
# A key's score for a chart note is its maximum this many sixteenths around the note.
KEY_SCORE_SLOTS = 0.35
# A chart note whose best key scores this high is heard even without a detection; below
# NO_EVIDENCE the audio does not support it.
WEAK_SCORE = 0.40
NO_EVIDENCE = 0.30

_CHART_KEYS = ("song", "level", "bar", "count_in", "rounds")
_ROUND_KEYS = ("slots", "pattern", "unsure")


@dataclass
class ChartNote:
    slot: float
    cls: str
    unsure: bool = False
    edited: bool = False


@dataclass
class ChartRound:
    notes: list[ChartNote] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pattern(self) -> str:
        return "".join(n.cls for n in self.notes)

    @property
    def slots(self) -> list[float]:
        return [n.slot for n in self.notes]

    def classes(self) -> list[str]:
        seen: list[str] = []
        for n in self.notes:
            if n.cls not in seen:
                seen.append(n.cls)
        return seen

    def sort(self) -> None:
        self.notes.sort(key=lambda n: n.slot)


@dataclass
class Chart:
    number: int
    song: str
    level: str
    bar: float
    count_in: list[float]
    rounds: list[ChartRound]
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return f"{self.number:02d} {self.song}·{LEVELS.get(self.level, self.level)}"

    @property
    def note_count(self) -> int:
        return sum(len(r.notes) for r in self.rounds)


@dataclass
class ChartLibrary:
    path: Path
    version: int
    about: str
    charts: list[Chart]
    extra: dict[str, Any] = field(default_factory=dict)
    dirty: bool = False

    def find(self, song: str, level: str) -> Chart | None:
        for chart in self.charts:
            if chart.song == song and chart.level == level:
                return chart
        return None


def count_in_beats(charts: Sequence[Chart]) -> tuple[float, ...]:
    """A song's 3-2-1 count-in, in beats from its first whoosh, from the beeps its charts
    heard (``count_in``): one beat apart on beats -3, -2, -1, or for the slow songs that
    count half beats, on -1, -0.5 and the whoosh. Empty when no chart heard two beeps."""
    gaps = sorted(b - a for chart in charts for a, b in zip(chart.count_in, chart.count_in[1:]))
    if not gaps:
        return ()
    return (-1.0, -0.5, 0.0) if gaps[len(gaps) // 2] < 0.75 else (-3.0, -2.0, -1.0)


def opening_banner_beat(counts: Sequence[float]) -> float:
    """The beat, from the first whoosh, that the song's first LISTEN banner shows on: one
    count after the last count-in beep (``count_in_beats``). The songs counting -3, -2, -1
    show it on the whoosh; the slow songs that count half beats up to the whoosh itself
    show it half a beat late, with a cue-shaped sound, as the last beep masks the whoosh.
    0 without a count-in."""
    if len(counts) < 2:
        return 0.0
    return max(0.0, 2.0 * counts[-1] - counts[-2])


def load_library(path: Path | str = DEFAULT_CHARTS) -> ChartLibrary:
    """Read a chart library.

    ``ValueError`` when the file has no chart, a chart no round or no positive ``bar``, or
    a round no note, a slot off the half-sixteenth grid or outside ``[0, SLOTS)``, a
    pattern that does not fit its slots, or more than three classes (there are three
    keys)."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    charts: list[Chart] = []
    if not raw.get("charts"):
        raise ValueError(f"{path.name}: 没有谱面")
    for number, item in enumerate(raw["charts"], 1):
        bar = float(item["bar"])
        if not (math.isfinite(bar) and bar > 0.0):
            raise ValueError(f"{path.name}: 谱面 {number} 的 bar 是 {bar}，应为正数")
        if not item.get("rounds"):
            raise ValueError(f"{path.name}: 谱面 {number} 没有回合")
        rounds: list[ChartRound] = []
        for r_idx, r in enumerate(item["rounds"], 1):
            slots = [float(s) for s in r.get("slots", [])]
            pattern = str(r.get("pattern", ""))
            where = f"{path.name}: 谱面 {number} 第 {r_idx} 轮"
            if not slots:
                raise ValueError(f"{where}没有音")
            off = [s for s in slots if not (0.0 <= s < SLOTS and (2.0 * s).is_integer())]
            if off:
                raise ValueError(f"{where}的格位 {off} 不在 0 到 {SLOTS - 0.5:g} 的半个十六分格上")
            if len(pattern) != len(slots):
                raise ValueError(f"{where}有 {len(slots)} 个音，pattern 却是 {pattern!r}")
            if len(set(pattern)) > len(CLASSES):
                raise ValueError(f"{where}的 pattern {pattern!r} 超过 {len(CLASSES)} 个键")
            unsure = {float(s) for s in r.get("unsure", [])}
            notes = [ChartNote(s, c, s in unsure) for s, c in zip(slots, pattern)]
            extra = {k: v for k, v in r.items() if k not in _ROUND_KEYS}
            rounds.append(ChartRound(notes, extra))
        charts.append(Chart(
            number=number,
            song=str(item["song"]),
            level=str(item["level"]),
            bar=bar,
            count_in=[float(x) for x in item.get("count_in", [])],
            rounds=rounds,
            extra={k: v for k, v in item.items() if k not in _CHART_KEYS},
        ))
    return ChartLibrary(
        path=path,
        version=int(raw.get("version", 1)),
        about=str(raw.get("about", "")),
        charts=charts,
        extra={k: v for k, v in raw.items() if k not in ("version", "about", "charts")},
    )


def canonical(pattern: str) -> str:
    """Relabel classes in order of first use: ``"YXY"`` -> ``"XYX"``."""
    mapping: dict[str, str] = {}
    for c in pattern:
        if c not in mapping:
            mapping[c] = CLASSES[len(mapping)] if len(mapping) < len(CLASSES) else c
    return "".join(mapping[c] for c in pattern)


def assign(scores: list[dict[str, float]], pattern: str,
           ) -> tuple[dict[str, str], float, dict[str, str]]:
    """Best one-to-one class -> key map: (map, lead over the runner-up, runner-up).

    ``scores[i][k]`` is note ``i``'s score for key ``k``; ``pattern[i]`` is its class. With a
    single possible map the lead is its total score.
    """
    classes: list[str] = []
    for c in pattern:
        if c not in classes:
            classes.append(c)
    if not classes or len(classes) > len(KEYS):
        return {}, 0.0, {}
    ranked = []
    for keys in itertools.permutations(KEYS, len(classes)):
        mapping = dict(zip(classes, keys))
        ranked.append((sum(s[mapping[c]] for s, c in zip(scores, pattern)), mapping))
    ranked.sort(key=lambda item: -item[0])
    if len(ranked) == 1:
        return ranked[0][1], ranked[0][0], {}
    return ranked[0][1], ranked[0][0] - ranked[1][0], ranked[1][1]
