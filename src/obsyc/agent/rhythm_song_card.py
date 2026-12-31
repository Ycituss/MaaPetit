"""Read the song card ("本场曲目") the rhythm challenge shows before its song.

About half a minute before the first round the game shows the song's title and
difficulty in the middle of the screen for under three seconds, with a sound of its own
(a few knocks, then a record spinning up). The resident loop reads each card once: while
the card's header matches its template, or shortly after ``SongCardCue`` heard the card's
sound in the game audio, the title and difficulty are read by OCR and matched to the
chart library. The difficulty line comes a few tenths of a second after the title; a card
read before it is read again until its level shows. The sessions of that song then align
to those charts (``ChartTracker.know``).

Coordinates are on the 1280x720 reference frame. A 16:10 frame maps them about the
screen centre or the top edge (``scale_vertical_roi``); both are searched, as for the
banner. A 21:9 frame squeezes them horizontally about the screen centre
(``panel_roi``), and the header template is squeezed with it.
"""
from __future__ import annotations

import dataclasses
import difflib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from obsyc.agent.game_view import ocr_roi, panel_roi, resolve_display_scales, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.rhythm_charts import ChartLibrary
from obsyc.agent.zh_text import normalize_zh_ocr
from obsyc.paths import app_root

if TYPE_CHECKING:
    from obsyc.agent.game_audio import AudioBlock

HEADER_ROI = (540, 118, 200, 52)    # "本场曲目" between its two bars: x 566-714, y 130-156
TEXT_ROI = (400, 445, 480, 75)      # title (y 455-482) over difficulty (y 490-510), centred on x 640
CENTER_Y = 360
ROI_PAD_Y = 4
HEADER_THRESHOLD = 0.75             # live cards 0.98-1.00 after their first frame; other frames <= 0.39
READ_INTERVAL_SEC = 0.3             # OCR at most this often while the card shows
CARD_HOLD_SEC = 5.0                 # no new card this soon after one; a card without its level is read again
CUE_WINDOW_SEC = 3.0                # frames are read until this long after the card appeared
# A LISTEN start this soon after the card can be the first round: the reference recordings
# hear the first whoosh 28-62 s after the card (the same within a song).
SONG_START_SEC = 75.0
CARD_KEEP_MARGIN_SEC = 15.0         # a card serves sessions until its song is surely over
TITLE_MIN_RATIO = 0.6               # OCR title similarity (1: the title is in the text)
TITLE_MIN_MARGIN = 0.15             # over the second best title
# The difficulty line reads "<level>节奏".
LEVEL_WORDS = (("简单", "easy"), ("中等", "normal"), ("普通", "normal"), ("困难", "hard"))

# The card's sound: log band energies of 20 ms blocks (see ``SongCardCue``).
CUE_TEMPLATE = "song_card.npy"
CUE_SR = 48000
CUE_NFFT = 2048
CUE_FMIN = 200.0
CUE_FMAX = 12000.0
CUE_BANDS = 32
CUE_FLOOR = 1e-3                    # added to each band's power before the log
CUE_MIN_STD_DB = 2.0                # a window flatter than this (near silence) never matches
CUE_THRESHOLD = 0.7                 # live cards 0.90-0.94, reference recordings 0.81-0.94; else <= 0.46
CUE_LEAD_SEC = 0.10                 # the template starts this long before the card shows
CUE_REFRACTORY_SEC = 10.0


@dataclass(frozen=True)
class SongCard:
    """What one song card named."""

    numbers: tuple[int, ...]    # the charts it names: one, or the song's when no level was read
    song: str
    level: str | None
    seen_at: float              # session clock (perf_counter) of the frame it was read from
    keep_until: float           # after this its song is surely over
    text: str                   # what OCR read
    opening: bool = True        # no session has started with this card yet

    @property
    def label(self) -> str:
        names = {"easy": "简单", "normal": "中等", "hard": "困难"}
        return f"{self.song}·{names.get(self.level or '', '难度未读出')}"


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", normalize_zh_ocr(text or ""))


def match_card(texts: Sequence[str], library: ChartLibrary) -> tuple[str, str | None, tuple[int, ...]] | None:
    """``(song, level, chart numbers)`` the card's OCR lines name, or None.

    The title must reach ``TITLE_MIN_RATIO`` and lead the next title by
    ``TITLE_MIN_MARGIN``; the level is the first difficulty word read (None: all of the
    song's charts).
    """
    lines = [x for x in (_norm(t) for t in texts) if x]
    if not lines:
        return None
    joined = "".join(lines)
    level = next((lvl for word, lvl in LEVEL_WORDS if word in joined), None)
    scored: list[tuple[float, str]] = []
    for song in sorted({c.song for c in library.charts}):
        title = _norm(song)
        if not title:
            continue
        best = max(
            1.0 if title in line else difflib.SequenceMatcher(None, title, line).ratio()
            for line in [*lines, joined]
        )
        scored.append((best, song))
    if not scored:
        return None
    scored.sort(reverse=True)
    ratio, song = scored[0]
    if ratio < TITLE_MIN_RATIO or (len(scored) > 1 and ratio - scored[1][0] < TITLE_MIN_MARGIN):
        return None
    charts = [c for c in library.charts if c.song == song and (level is None or c.level == level)]
    if not charts:
        charts = [c for c in library.charts if c.song == song]
        level = None
    return song, level, tuple(c.number for c in charts)


def card_roi(
    roi: tuple[int, int, int, int], scale: float, horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """``roi`` in a frame of vertical/horizontal scale, for a centre- or top-anchored card."""
    x, top_y, w, top_h = scale_vertical_roi(roi, scale, anchor_y=0, pad_y=ROI_PAD_Y)
    _, mid_y, _, mid_h = scale_vertical_roi(roi, scale, anchor_y=CENTER_Y, pad_y=ROI_PAD_Y)
    y = min(top_y, mid_y)
    box = (x, y, w, max(top_y + top_h, mid_y + mid_h) - y)
    return panel_roi(box, horizontal_scale)


def _load_template(path: Path) -> Frame | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _cue_bands() -> NDArray[np.float64]:
    """Power-spectrum bins to ``CUE_BANDS`` log-spaced bands (each band sums its bins)."""
    edges = np.geomspace(CUE_FMIN, CUE_FMAX, CUE_BANDS + 1)
    freqs = np.fft.rfftfreq(CUE_NFFT, 1.0 / CUE_SR)
    bands = np.zeros((len(freqs), CUE_BANDS))
    for b in range(CUE_BANDS):
        bins = np.flatnonzero((freqs >= edges[b]) & (freqs < edges[b + 1]))
        if len(bins) == 0:
            bins = np.array([int(np.argmin(np.abs(freqs - math.sqrt(edges[b] * edges[b + 1]))))])
        bands[bins, b] = 1.0
    return bands


class SongCardCue:
    """Hears the song card's sound in the game audio, one 20 ms block at a time.

    Each block adds a frame of log band energies over the ``CUE_NFFT`` samples that end
    with it. The last ``len(template)`` frames are correlated with the template after
    taking each band's mean out of both, so the level and tone of the music under the
    card do not matter. ``feed`` returns when the card appeared (the block clock) once
    the correlation reaches ``CUE_THRESHOLD``, at most once per ``CUE_REFRACTORY_SEC``.
    The template's 1.2 s end about 1.1 s after the card shows; the card stays up for
    about 1.6 s more.
    """

    def __init__(self, template: ArrayLike) -> None:
        tpl = np.asarray(template, dtype=np.float64)
        if tpl.ndim != 2 or tpl.shape[1] != CUE_BANDS or len(tpl) < 2:
            raise ValueError(f"song card cue template must be (frames, {CUE_BANDS}), not {tpl.shape}")
        tpl = tpl - tpl.mean(axis=0)
        norm = float(np.linalg.norm(tpl))
        if norm <= 1e-9:
            raise ValueError("song card cue template is flat")
        self._template = tpl / norm
        self._bands = _cue_bands()
        self._window = np.hanning(CUE_NFFT)
        self._samples = np.zeros(CUE_NFFT)
        self._frames = np.zeros_like(tpl)     # ring of the last len(tpl) frames
        self._head = 0
        self._count = 0
        self._next_position: int | None = None
        self._last_cue = -math.inf

    @classmethod
    def load(cls, template_dir: Path | str) -> SongCardCue | None:
        """The cue with ``template_dir``'s template; None when the file is missing."""
        path = Path(template_dir) / CUE_TEMPLATE
        if not path.is_file():
            return None
        return cls(np.load(path))

    @property
    def frames(self) -> int:
        return len(self._template)

    def feed(self, block: AudioBlock) -> float | None:
        """Add one block; when the card appeared if this block completes its sound."""
        x = np.asarray(block.samples, dtype=np.float64)
        n = len(x)
        if n == 0:
            return None
        if block.gap or self._next_position is None or block.position != self._next_position:
            self._samples[:] = 0.0
            self._head = 0
            self._count = 0
        self._next_position = block.position + n
        if n >= CUE_NFFT:
            self._samples[:] = x[-CUE_NFFT:]
        else:
            self._samples[:-n] = self._samples[n:]
            self._samples[-n:] = x
        power = np.abs(np.fft.rfft(self._samples * self._window)) ** 2
        length = len(self._frames)
        self._frames[self._head] = 10.0 * np.log10(power @ self._bands + CUE_FLOOR)
        self._head = (self._head + 1) % length
        self._count = min(self._count + 1, length)
        end = float(block.t) + n / CUE_SR
        if self._count < length or end - self._last_cue < CUE_REFRACTORY_SEC:
            return None
        window = np.concatenate((self._frames[self._head:], self._frames[:self._head]))
        window -= window.mean(axis=0)
        var = float(np.sum(window * window))
        if var < window.size * CUE_MIN_STD_DB ** 2:
            return None
        if float(np.sum(window * self._template)) / math.sqrt(var) < CUE_THRESHOLD:
            return None
        self._last_cue = end
        return end - length * n / CUE_SR + CUE_LEAD_SEC


class SongCardReader:
    """Reads each song card once in the resident loop (see the module docstring)."""

    def __init__(
        self,
        library: ChartLibrary,
        *,
        image_root: Path = app_root() / "resource" / "image" / "rhythm",
        vertical_scale_fn: Callable[[], float] | None = None,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ) -> None:
        self.library = library
        self._header = _load_template(image_root / "song_card_header.png")
        self._scaled: tuple[tuple[float, float], Frame] | None = None
        self._vertical_scale = vertical_scale_fn or (lambda: 1.0)
        self._horizontal_scale_fn = horizontal_scale_fn
        self.card: SongCard | None = None
        self._next_read = -math.inf
        self._cue_at: float | None = None

    @property
    def ready(self) -> bool:
        return self._header is not None

    def _scales(self) -> tuple[float, float]:
        """Current ``(vertical, horizontal)`` residual squeeze of the normalized frames."""
        return resolve_display_scales(self._vertical_scale, self._horizontal_scale_fn)

    def _header_template(self, scale: float, horizontal_scale: float = 1.0) -> Frame | None:
        tpl = self._header
        if tpl is None or (scale == 1.0 and horizontal_scale == 1.0):
            return tpl
        key = (scale, horizontal_scale)
        if self._scaled is None or self._scaled[0] != key:
            h, w = tpl.shape[:2]
            self._scaled = (
                key,
                cv2.resize(
                    tpl,
                    (max(1, round(w * horizontal_scale)), max(1, round(h * scale))),
                    interpolation=cv2.INTER_LINEAR,
                ),
            )
        return self._scaled[1]

    def header_score(self, frame: Frame) -> float:
        """Template match of the card's header (0 when the frame cannot hold it)."""
        scale, hscale = self._scales()
        tpl = self._header_template(scale, hscale)
        if tpl is None or frame.ndim != 3:
            return 0.0
        x, y, w, h = card_roi(HEADER_ROI, scale, hscale)
        crop = frame[y:y + h, x:x + w]
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            return 0.0
        result = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        valid = np.where(np.isfinite(result), result, 0.0)
        return float(valid.max())

    def note_cue(self, t: float) -> None:
        """A card appeared at ``t`` (session clock; see ``SongCardCue``): read the next frames."""
        self._cue_at = float(t)

    def poll(self, frame: Frame | None, now: float, ocr: Callable[..., Sequence[Any]]) -> SongCard | None:
        """Read the card if this frame shows it; the new card, else None.

        ``ocr`` is ``Runtime.ocr`` (``roi``, ``frame``, ``anchor``); it runs at most every
        ``READ_INTERVAL_SEC`` and only while the header matches or within
        ``CUE_WINDOW_SEC`` of a card the cue heard. The difficulty line shows a few
        tenths of a second after the title, so a card read without its level is kept and
        read again for ``CARD_HOLD_SEC``: once the level is read, the card is returned
        again with it, still dated from its first read.
        """
        if frame is None or now < self._next_read:
            return None
        card = self.card
        if card is not None and not 0.0 <= now - card.seen_at < CARD_HOLD_SEC:
            card = None                     # an earlier card: this is a new one
        if card is not None and card.level is not None:
            return None                     # this card is read
        cue = self._cue_at is not None and 0.0 <= now - self._cue_at <= CUE_WINDOW_SEC
        if not cue and self.header_score(frame) < HEADER_THRESHOLD:
            return None
        self._next_read = now + READ_INTERVAL_SEC
        scale, hscale = self._scales()
        roi = card_roi(TEXT_ROI, scale, hscale)
        hits = ocr_roi(ocr, roi=roi, frame=frame, anchor="world")
        texts = [str(getattr(hit, "text", "")) for hit in hits or ()]
        found = match_card(texts, self.library)
        if found is None:
            return None
        song, level, numbers = found
        if card is not None and level is None:
            return None                     # still no level: nothing new
        seen_at = float(now) if card is None else card.seen_at
        charts = [c for c in self.library.charts if c.number in numbers]
        length = max(2.0 * c.bar * len(c.rounds) for c in charts)
        self.card = SongCard(
            numbers=numbers,
            song=song,
            level=level,
            seen_at=seen_at,
            keep_until=seen_at + SONG_START_SEC + length + CARD_KEEP_MARGIN_SEC,
            text=" ".join(texts),
            opening=True if card is None else card.opening,
        )
        if level is not None:
            self._cue_at = None
        return self.card

    def current(self, now: float) -> SongCard | None:
        """The card for a session starting at ``now``: the last one read, while its song
        can still be playing."""
        card = self.card
        if card is None or not card.seen_at <= now <= card.keep_until:
            return None
        return card

    def take(self, now: float) -> SongCard | None:
        """``current(now)`` for a session that starts now. Only the first session after
        the card gets it with ``opening`` set: a later one cannot start on the first round."""
        card = self.current(now)
        if card is not None and card.opening:
            self.card = dataclasses.replace(card, opening=False)
        return card
