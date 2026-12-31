"""What a screen says at one of its places: for the modules beside this one that know a screen by its words.

They do no OCR of their own, but are handed what reads: ``read`` of the L1 operations. In the layers that is ``ops.read``, in
``action/`` and elsewhere ``RuntimeOps(runtime).read``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from obsyc.agent.img_types import Frame
from obsyc.agent.template_detector import Roi
from obsyc.agent.zh_text import normalize_zh_ocr


class Line(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def score(self) -> float: ...
    @property
    def box(self) -> Roi | None: ...  # on the picture it was read from


class Read(Protocol):
    def __call__(self, image: Frame, roi: Roi, /, *, zoom: float = 1.0, width_scale: float = 1.0,
                 min_score: float = 0.75) -> Sequence[Line]: ...


def folded(text: str) -> str:
    """Simplified, without a space, and with no capitals: so a word is found however it is written. Both sides have to be folded."""
    return "".join(normalize_zh_ocr(text).split()).casefold()


def middle(line: Line) -> tuple[int, int] | None:
    """Where to click for it."""
    return (line.box[0] + line.box[2] // 2, line.box[1] + line.box[3] // 2) if line.box else None


def says(lines: Sequence[Line], words: Sequence[str]) -> bool:
    """Whether one of the ``words`` stands in one of the lines."""
    wanted = [folded(word) for word in words]
    return any(word in text for text in (folded(line.text) for line in lines) for word in wanted)
