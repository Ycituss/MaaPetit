"""Shared image array types and OCR observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# OpenCV 4.10 MatLike-compatible numeric array (BGR/HSV/gray frames, uint8 masks, float32 maps).
type Frame = NDArray[np.integer[Any] | np.floating[Any]]
type MaskBool = NDArray[np.bool_]
type F32Array = NDArray[np.float32]
type I16Array = NDArray[np.int16]
type U8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class OCRHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0
    # Raw framework fallbacks can omit a score. Preserve the action's historical
    # default without showing a made-up 1.000 in the video.
    video_score: float | None = field(default=None, compare=False, repr=False)

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)
