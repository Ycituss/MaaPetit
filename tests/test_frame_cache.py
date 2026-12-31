from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from obsyc.agent.frame_cache import FrameCache
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.tree_chopping.line import segment_line_route, set_line_segmenter, set_tile_segmenter
from obsyc.agent.tree_chopping.vision import segment_tiles_and_canopy


def test_frame_cache_matches_full_content_and_context() -> None:
    cache = FrameCache[object](capacity=4)
    frame = np.zeros((6, 8), dtype=np.uint8)[:, ::2]
    result = cache.get_or_compute(frame, ("day",), object)
    assert cache.get_or_compute(frame.copy(), ("day",), object) is result
    assert cache.get_or_compute(frame, ("dusk",), object) is not result
    assert cache.get_or_compute(frame.T, ("day",), object) is not result
    assert cache.get_or_compute(frame.view(np.int8), ("day",), object) is not result

    frame[3, 1] = 1
    assert cache.get_or_compute(frame, ("day",), object) is not result


def test_frame_cache_evicts_in_insertion_order_and_clears() -> None:
    cache = FrameCache[object](capacity=2)
    frame = np.zeros((2, 2), dtype=np.uint8)
    first = cache.get_or_compute(frame, (1,), object)
    second = cache.get_or_compute(frame, (2,), object)
    assert cache.get_or_compute(frame, (1,), object) is first
    latest = cache.get_or_compute(frame, (3,), object)
    assert cache.get_or_compute(frame, (2,), object) is second
    assert cache.get_or_compute(frame, (1,), object) is not first

    cache.clear()
    assert cache.get_or_compute(frame, (3,), object) is not latest


def test_clear_discards_a_result_still_being_computed() -> None:
    cache = FrameCache[object](capacity=1)
    frame = np.zeros((2, 2), dtype=np.uint8)

    def compute() -> object:
        cache.clear()
        return object()

    stale = cache.get_or_compute(frame, (), compute)
    assert cache.get_or_compute(frame, (), object) is not stale


def test_checksum_failure_bypasses_cache_but_propagates_task_stop() -> None:
    cache = FrameCache[object](capacity=1)
    frame = np.zeros((2, 2), dtype=np.uint8)
    result = cache.get_or_compute(frame, (), object)
    with patch("obsyc.agent.frame_cache.zlib.crc32", side_effect=BufferError):
        assert cache.get_or_compute(frame, (), object) is not result
    assert cache.get_or_compute(frame, (), object) is result
    with patch("obsyc.agent.frame_cache.zlib.crc32", side_effect=TaskStopped), pytest.raises(TaskStopped):
        cache.get_or_compute(frame, (), object)


@pytest.mark.parametrize("set_segmenter", [set_line_segmenter, set_tile_segmenter])
def test_restoring_a_segmenter_rebuilds_the_same_frame(set_segmenter) -> None:
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    masks = segment_line_route(frame)
    assert segment_line_route(frame) is masks
    # Return to the original cache key without relying on Python to recycle an object id.
    set_segmenter(object())
    set_segmenter(None)
    assert segment_line_route(frame) is not masks


def test_cached_segmentation_masks_are_read_only() -> None:
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    for segment in (segment_line_route, segment_tiles_and_canopy):
        masks = segment(frame)
        assert segment(frame.copy()) is masks
        assert all(not mask.flags.writeable for mask in masks)
