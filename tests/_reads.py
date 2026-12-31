"""Stand-ins for what reads a picture (``shared.screen_text``).

- ``Says``: a screen by what it says and where.
- ``read_in_place``: for stand-ins of a ``Runtime`` that know what stands where on the whole picture. The shared modules have
  some places enlarged before they are read; the stand-ins are asked for the place itself. Some only answer ``find_text``, which
  cannot tell what stands at a place, only whether a word they are asked for is there: they are asked for every word.
"""
from __future__ import annotations

from collections.abc import Sequence

from obsyc.agent.game_view import ocr_roi
from obsyc.agent.img_types import Frame, OCRHit
from obsyc.agent.layers.l1 import TextHit
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.shared import phone, reward_page, world_hud

WORDS = (*reward_page.PROMPTS, *reward_page.TITLES, *world_hud.NAMES, *phone.APPS)


class Says:
    """``lines``: each text with its middle on the 1280x720 picture. ``faint``: the words that OCR only reads when they are enlarged."""

    def __init__(self, *lines: tuple[str, int, int], faint: Sequence[str] = ()):
        self.lines, self.faint = lines, faint

    def read(self, image: Frame, roi: tuple[int, int, int, int], *, zoom: float = 1.0, width_scale: float = 1.0,
             min_score: float = 0.75) -> Sequence[OCRHit]:
        x, y, w, h = roi
        return [OCRHit(text, (cx - 30, cy - 8, 60, 16)) for text, cx, cy in self.lines
                if x <= cx < x + w and y <= cy < y + h and (zoom >= 2 or text not in self.faint)]


def read_in_place(monkeypatch) -> None:
    def read(self, image, roi, *, min_score=0.75, anchor="world", **_):
        if hasattr(self._rt, "ocr"):
            hits = ocr_roi(self._rt.ocr, roi=roi, frame=image, anchor=anchor)
        else:
            hits = [hit for word in WORDS if (hit := self._rt.find_text((word,), roi=roi, frame=image)) is not None]
        return [TextHit(hit.text, getattr(hit, "score", 1.0), getattr(hit, "box", None)) for hit in hits]

    monkeypatch.setattr(RuntimeOps, "read", read)
