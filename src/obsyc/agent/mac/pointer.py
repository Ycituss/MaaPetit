"""CoreGraphics input primitives. Callers gate presses; releases never refocus."""
from __future__ import annotations

import importlib
from typing import Any


def _load_optional(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


Q: Any = _load_optional("Quartz")


def cursor() -> tuple[float, float]:
    point = Q.CGEventGetLocation(Q.CGEventCreate(None))
    return float(point.x), float(point.y)


def _post(event) -> bool:
    if event is None:
        return False
    Q.CGEventPost(Q.kCGHIDEventTap, event)
    return True


def key(code: int, down: bool) -> bool:
    return bool(Q and _post(Q.CGEventCreateKeyboardEvent(None, code, down)))


def button(button: int, down: bool, point=None) -> bool:
    if Q is None or button not in range(5):
        return False
    kinds = ((Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp),
             (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp),
             (Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp))
    kind = kinds[min(button, 2)][0 if down else 1]
    # Scene buttons use the current position and must never warp the pointer.
    return _post(Q.CGEventCreateMouseEvent(None, kind, point or cursor(), button))


def move(x: float, y: float, *, held: int | None = None, delta=None) -> bool:
    if Q is None:
        return False
    kind = Q.kCGEventMouseMoved if held is None else (
        Q.kCGEventLeftMouseDragged if held == 0 else
        Q.kCGEventRightMouseDragged if held == 1 else Q.kCGEventOtherMouseDragged)
    event = Q.CGEventCreateMouseEvent(None, kind, (x, y), held or 0)
    if event is None:
        return False
    if delta is not None:
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventDeltaX, int(delta[0]))
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventDeltaY, int(delta[1]))
    return _post(event)


def relative_move(dx: int, dy: int, rect, *, held=None, ready=lambda: True) -> bool:
    """Emit real motion with explicit deltas for Wine's relative mouse path."""
    if Q is None or rect is None:
        return False
    x, y = cursor()
    rx, ry, width, height = rect
    steps = max(1, (max(abs(dx), abs(dy))+79)//80)
    old_dx = old_dy = 0
    for i in range(1, steps+1):
        px, py = round(dx*i/steps), round(dy*i/steps)
        sx, sy = px-old_dx, py-old_dy
        # Long camera turns may span more than the window width. Recenter each
        # time a step would leave it, without adding the warp to the event delta.
        if not (rx <= x+sx < rx+width and ry <= y+sy < ry+height):
            x, y = rx+width/2, ry+height/2
            if not ready() or Q.CGWarpMouseCursorPosition((x, y)) != 0:
                return False
        if not ready() or not move(x+sx, y+sy, held=held, delta=(sx, sy)):
            return False
        x, y = x+sx, y+sy
        old_dx, old_dy = px, py
    return True


def scroll(dx: int, dy: int) -> bool:
    return bool(Q and _post(Q.CGEventCreateScrollWheelEvent(
        None, Q.kCGScrollEventUnitPixel, 2, int(dy), -int(dx))))


def text(value: str) -> bool:
    if Q is None:
        return False
    event = Q.CGEventCreateKeyboardEvent(None, 0, True)
    if event is None:
        return False
    # The length is UTF-16 code units, including surrogate pairs.
    Q.CGEventKeyboardSetUnicodeString(event, len(value.encode("utf-16-le"))//2, value)
    if not _post(event):
        return False
    Q.CGEventSetType(event, Q.kCGEventKeyUp)
    return _post(event)
