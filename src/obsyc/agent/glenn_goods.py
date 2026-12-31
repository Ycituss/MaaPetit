"""Shared foreground actions on the sell screen at Glenn's Goods."""

from __future__ import annotations

from typing import Any

from obsyc.agent.game_view import DisplayProfile
from obsyc.agent.glenn_sell_vision import (
    FORBIDDEN_SELL_BUTTON_ROI,
    GridSlot,
    detect_tile_selected,
)

MAX_DESELECT_RETRIES = 3


def _is_in_forbidden_sell_roi(x: int, y: int) -> bool:
    fx, fy, fw, fh = FORBIDDEN_SELL_BUTTON_ROI
    return fx <= x <= fx + fw and fy <= y <= fy + fh


def safe_point(x: int, y: int) -> tuple[int, int]:
    ix, iy = int(x), int(y)
    if _is_in_forbidden_sell_roi(ix, iy):
        raise RuntimeError(f"安全拦截：禁止点击底部出售按钮区域 ({ix}, {iy})。")
    return ix, iy


def safe_click(runtime: Any, x: int, y: int, *, post_delay: float = 0.35) -> bool:
    return bool(runtime.click(*safe_point(x, y), post_delay=post_delay))


def deselect_slot(runtime: Any, slot: GridSlot) -> bool:
    """Fail-closed helper: click the top-right orange `-` cancel button and verify deselection."""
    for _ in range(MAX_DESELECT_RETRIES):
        if runtime.stopped:
            return False
        safe_click(runtime, slot.cancel_btn_xy[0], slot.cancel_btn_xy[1], post_delay=0.28)
        frame = runtime.capture()
        if not detect_tile_selected(frame, slot.cx, slot.cy):
            return True
    return False


def is_supported_16x9_viewport(runtime: Any) -> tuple[bool, DisplayProfile | None]:
    """Return `(is_16x9, detected_profile)` for the runtime's latest captured viewport."""
    viewport = getattr(runtime, "viewport", None)
    if viewport is None:
        return (True, None)
    profile = getattr(viewport, "detected_profile", None)
    if not isinstance(profile, DisplayProfile):
        return (True, None)
    return (profile == DisplayProfile.WINDOWED, profile)
