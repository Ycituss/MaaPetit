"""Small FIFO caches for segmentation results from reusable capture buffers."""

from __future__ import annotations

import zlib
from collections.abc import Callable

import numpy as np

from obsyc.agent.img_types import Frame


class FrameCache[T]:
    """Match frame shape, dtype, full-frame CRC32 and segmentation context without promoting hits."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._entries: list[tuple[tuple[object, ...], T]] = []

    def clear(self) -> None:
        # A computation already in progress can only write to the old list.
        self._entries = []

    def get_or_compute(self, frame: Frame, context: tuple[object, ...], compute: Callable[[], T]) -> T:
        entries = self._entries
        try:
            key = (frame.shape, frame.dtype.str, zlib.crc32(np.ascontiguousarray(frame)), *context)
        except (BufferError, MemoryError, OverflowError, TypeError):
            return compute()
        for cached_key, value in entries:
            if cached_key == key:
                return value
        value = compute()
        entries.insert(0, (key, value))
        del entries[self._capacity:]
        return value


def freeze_masks(*masks: Frame | None) -> None:
    """Prevent one consumer from modifying the masks shared by the others."""
    for mask in masks:
        if mask is not None:
            mask.flags.writeable = False
