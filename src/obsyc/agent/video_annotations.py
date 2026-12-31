"""Short-lived annotations from the agent to the local task video worker.

Coordinates are in Obsyc's normalized 1280x720 space. The ``keys`` layer holds
``(kind, code)`` rows for the keys (kind 0) and mouse buttons (kind 1) held at the
last capture. Each label is a numeric kind plus a measured value (-1 when
absent). No frames, recognition text, instance IDs or task arguments cross the channel.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from enum import IntEnum
from functools import lru_cache, partial, wraps
from itertools import chain, islice, repeat
import mmap
from numbers import Real
import os
import struct
import sys
import time
from typing import TYPE_CHECKING, Protocol
import zlib

if TYPE_CHECKING:
    from obsyc.agent.img_types import Frame

# Each layer has an independent timestamp. A stale click must not get a new
# lifetime just because a later recognition refreshed the boxes.
# Preserve geometry offsets and the existing 2 KiB mapping. The two-column
# layers leave space for short-lived focus and input messages.
_LAYERS = {
    "boxes": (8, 4), "path": (520, 2), "click": (1032, 2), "keys": (1544, 2),
    "input": (1240, 2), "selection": (1448, 4), "focus": (1752, 2),
}
_HEADER = struct.Struct("<dII")
_PULSE = struct.Struct("<d")
_LIMIT = 24
# Screen coordinates fit signed shorts. Scores may be raw ranking values.
# A complete 4 x 8 inventory and its labels fit in one checksummed block.
_LABELED_BOX = struct.Struct("<hhhhhi")
_POINT = struct.Struct("<ii")
_EXTENDED = 1 << 31
_MAX_BOXES = 32


class Label(IntEnum):
    MATCH = 0
    FISH = 1
    SELECTED = 2
    ALTERNATIVE = 3
    FILTERED = 4
    HOOK = 5
    OCR = 6
    BUTTON = 7
    PLAYER = 8
    DIALOGUE = 9
    COIN = 10
    TILE = 11
    ITEM = 12
    SOLD_OUT = 13
    MODAL = 14
    TEMPLATE = 15
    HUD = 16
    DISABLED = 17
    START = 18
    START_HQ = 19
    PLUS = 20
    SLIDER = 21
    MAP = 22
    ARROW = 23
    INSUFFICIENT = 24
    TARGET = 25
    SKIP = 26
    REWARD = 27
    CONFIRM = 28
    COMPLETE = 29
    CATCH = 30
    LISTEN = 31
    PLAY = 32
    LOW_STAMINA = 33
    SLOT = 34
    MARKED = 35
    UNDONATED = 36
    JUMP = 37
    FLOWER = 38
    INGREDIENT = 39
    WARNING = 40
    MARKED_WARNING = 41


class Input(IntEnum):
    TAP = 1
    MOUSE = 2
    SWIPE = 3
    SCROLL = 4
    MOVE = 5
    HOLD = 6
    HOLD_MOUSE = 7


class Focus(IntEnum):
    AIM = 1
    HIT = 2
    RED = 3
    FLOAT = 4
    APPROACH = 5
    DANGER = 6
    REEL = 7


class _Boxed(Protocol):
    @property
    def box(self) -> tuple[int, int, int, int]: ...


def _value(label: Label, score: object) -> float:
    if not isinstance(score, Real):
        return -1
    value = float(score)
    if label == Label.INGREDIENT:
        return value * 1000 if 0 <= value < 1000 else -1
    if label in (Label.PLAYER, Label.TILE, Label.PLUS):
        return value if 0 <= value < 2**31 - 1 else -1
    return value * 1000 if 0 <= value <= 1.000001 else -1


def publish_frame_boxes(
    frame: Frame | None, boxes: Iterable[Iterable[float]], *,
    label: Label = Label.MATCH, scores: Iterable[object] = (),
) -> None:
    """Crops, panoramas and enlarged OCR inputs use a different coordinate space."""
    if getattr(frame, "shape", ())[:2] == (720, 1280):
        details = ((label, _value(label, score)) for score in chain(scores, repeat(None)))
        publish("boxes", boxes, details=details)


def publish_input(kind: Input, code: int, point: tuple[int, int] | None = None) -> None:
    publish("input", ((kind, code), point) if point is not None else ((kind, code),))


def publish_fish(
    hits: Sequence[_Boxed], selected: _Boxed | None = None, *,
    eligible: Iterable[_Boxed] | None = None,
) -> None:
    """Use only the detector's own scores. Contrast from a CV branch is not a probability."""
    def labels():
        accepted = None if eligible is None else {hit.box for hit in eligible}
        for hit in hits:
            if selected is not None and hit.box == selected.box:
                kind = Label.SELECTED
            elif accepted is not None and hit.box not in accepted:
                kind = Label.FILTERED
            else:
                kind = Label.ALTERNATIVE if selected is not None else Label.FISH
            score = -1
            if getattr(hit, "source", None) in ("ai_fish", "ai_gold"):
                score = _value(kind, getattr(hit, "peak_contrast", -1) / 100)
            yield kind, score

    publish("boxes", (hit.box for hit in hits), details=labels())


def show_fish[**P, T: _Boxed](detect: Callable[P, list[T]]) -> Callable[P, list[T]]:
    @wraps(detect)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> list[T]:
        hits = detect(*args, **kwargs)
        publish_fish(hits)
        return hits

    return wrapped


def _hit_label(hit: _Boxed, label: Label) -> tuple[Label, float]:
    score = getattr(hit, "score", None)
    if label == Label.HOOK:
        score = getattr(hit, "cc_score", None)
    elif label == Label.BUTTON:
        label = {
            "start": Label.START, "start_hq": Label.START_HQ, "insufficient": Label.INSUFFICIENT,
        }.get(getattr(hit, "kind", ""), label)
        if label != Label.INSUFFICIENT and not getattr(hit, "enabled", True):
            label = Label.DISABLED
    elif label == Label.PLUS:
        score = getattr(hit, "contrast", None)
    elif label == Label.DIALOGUE:
        score = getattr(hit, "video_score", None)
    elif score is None:
        score = getattr(hit, "confidence", None)
    return label, _value(label, score)


def show_boxes[**P, T: _Boxed](
    detect: Callable[P, list[T]], *, label: Label = Label.MATCH,
) -> Callable[P, list[T]]:
    """Forward screen-space detections without rerunning the detector or copying frames."""
    @wraps(detect)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> list[T]:
        hits = detect(*args, **kwargs)
        # A new scan supersedes the previous one, even when it found nothing.
        publish("boxes", (hit.box for hit in hits), details=(_hit_label(hit, label) for hit in hits))
        return hits

    return wrapped


def show_box[**P, T: _Boxed](
    detect: Callable[P, T | None], *, label: Label = Label.MATCH,
) -> Callable[P, T | None]:
    """A missed UI probe must not erase the successful probe next to it."""
    @wraps(detect)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T | None:
        result = detect(*args, **kwargs)
        if result is not None:
            publish("boxes", (hit.box for hit in (result,)), details=(_hit_label(hit, label) for hit in (result,)))
        return result

    return wrapped


show_hook = partial(show_box, label=Label.HOOK)
show_button = partial(show_box, label=Label.BUTTON)
show_plus = partial(show_box, label=Label.PLUS)
show_slider = partial(show_box, label=Label.SLIDER)
show_dialogue = partial(show_boxes, label=Label.DIALOGUE)


def publish_route(
    start: tuple[float, float], target: tuple[float, float], preview: tuple[float, float], *, found: bool = True,
    lane: Iterable[Iterable[float]] = (),
) -> None:
    """Omit the planner's unset (0, 0) points and clear the old route when guidance is lost."""
    if not found or target == (0, 0):
        publish("path", ())
        return
    publish("path", (start, target) if preview in ((0, 0), target) else (start, target, preview), details=lane)


def publish_focus(
    kind: Focus, point: tuple[float, float], target: tuple[float, float] | None = None, *,
    duration_ms: float = 0, score: float | None = None,
) -> None:
    value = _value(Label.MATCH, score) if kind in (Focus.AIM, Focus.RED, Focus.HIT) else duration_ms
    head = (kind, value)
    publish("focus", (head, point) if target is None else (head, point, target))


def select_channel(tag: str | None) -> None:
    """Rebind the preview process when its window is reused by another run."""
    _channel.cache_clear()
    if tag:
        os.environ["OBSYC_VIDEO_CHANNEL"] = tag
    else:
        os.environ.pop("OBSYC_VIDEO_CHANNEL", None)


@lru_cache(maxsize=1)
def _channel() -> mmap.mmap | None:
    tag = os.getenv("OBSYC_VIDEO_CHANNEL")
    if tag and sys.platform == "win32":
        try:
            return mmap.mmap(-1, 2048, tagname="Local\\" + tag)
        except OSError:
            pass
    return None


def listening() -> bool:
    channel = _channel()
    return channel is not None and 0 <= time.monotonic() - float(_PULSE.unpack_from(channel)[0]) < 1


def _encode(
    layer: str, points: Iterable[Iterable[float]], details: Iterable[Iterable[float]] | None,
) -> tuple[int, bytes]:
    if layer == "boxes" and details is not None:
        rows = zip(islice(points, _MAX_BOXES), chain(details, repeat((Label.MATCH, -1))))
        return _EXTENDED, b"".join(_LABELED_BOX.pack(*map(round, box), *map(round, tag)) for box, tag in rows)
    row = struct.Struct("<" + "i" * _LAYERS[layer][1])
    limit = 1 if layer == "selection" else _LIMIT
    data = b"".join(row.pack(*map(round, point)) for point in islice(points, limit))
    if layer == "path" and data and details is not None:
        lane = b"".join(_POINT.pack(*map(round, point)) for point in islice(details, _LIMIT))
        if lane:
            return _EXTENDED, bytes([len(data) // row.size]) + data + lane
    return 0, data


def publish(
    layer: str, points: Iterable[Iterable[float]], *, details: Iterable[Iterable[float]] | None = None,
) -> None:
    """Best effort only. Skip the conversion entirely when no viewer is listening."""
    channel = _channel()
    if channel is None:
        return
    now = time.monotonic()
    if not 0 <= now - _PULSE.unpack_from(channel)[0] < 1:
        return
    offset, _ = _LAYERS[layer]
    try:
        flag, payload = _encode(layer, points, details)
    except (AttributeError, OverflowError, TypeError, ValueError, struct.error):
        return
    # Two scans can share a clock tick. Keep the geometry and its metadata in
    # the same write and CRC rather than trying to join them by timestamp.
    block = _HEADER.pack(now, flag | len(payload), zlib.crc32(payload)) + payload
    channel[offset:offset + len(block)] = block


def snapshot() -> dict[str, list[tuple[int, ...]]]:
    channel = _channel()
    marks: dict[str, list[tuple[int, ...]]] = {}
    if channel is None:
        return marks
    now = time.monotonic()
    _PULSE.pack_into(channel, 0, now)
    stamps = {}
    for name, (offset, fields) in _LAYERS.items():
        block = channel[offset:offset + (512 if name in ("boxes", "path") else 208)]
        stamp, length, check = _HEADER.unpack_from(block)
        size = length & ~_EXTENDED
        if not 0 <= now - stamp < 0.55 or not 0 < size <= len(block) - _HEADER.size:
            continue
        payload = block[_HEADER.size:_HEADER.size + size]
        if zlib.crc32(payload) != check:
            continue
        stamps[name] = stamp
        if length & _EXTENDED:
            if name == "boxes" and size % _LABELED_BOX.size == 0 and size <= _MAX_BOXES * _LABELED_BOX.size:
                rows = [tuple(map(int, row)) for row in _LABELED_BOX.iter_unpack(payload)]
                marks["boxes"] = [row[:4] for row in rows]
                marks["labels"] = [row[4:] for row in rows]
            elif name == "path" and (size - 1) % _POINT.size == 0:
                count = payload[0]
                points = [tuple(map(int, row)) for row in _POINT.iter_unpack(payload[1:])]
                if 0 < count <= _LIMIT and 0 < len(points) - count <= _LIMIT:
                    marks["path"] = points[:count]
                    marks["lane"] = points[count:]
            continue
        row = struct.Struct("<" + "i" * fields)
        if size <= _LIMIT * row.size and size % row.size == 0:
            marks[name] = [tuple(map(int, item)) for item in row.iter_unpack(payload)]
    if "input" in marks and "click" in marks:
        del marks["input" if stamps["click"] >= stamps["input"] else "click"]
    return marks
