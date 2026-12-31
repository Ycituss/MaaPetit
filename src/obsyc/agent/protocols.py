"""Narrow structural Protocols for shared agent runtime, input, and vision boundaries.

These Protocols decouple shared helpers and tests from concrete runtime/vision
implementations (`Runtime`, `ForegroundInput`, `FishingVision`, `CoastalVision`,
`FoodVision`, `DialogueDetector`), enabling lightweight, statically type-checked
fakes instead of module-global monkeypatching.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from obsyc.agent.img_types import Frame

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import CastReticle
    from obsyc.agent.shared.dialogue import DialogueHit
    from obsyc.agent.daily.runtime import OCRHit
    from obsyc.agent.fishing_vision import BiteHit
    from obsyc.agent.stamina.vision import FoodStatus
    from obsyc.agent.navigation.controller import ControllerProtocol


class RuntimeProtocol(Protocol):
    """Narrow runtime boundary shared across fishing and vision helpers."""

    @property
    def stopped(self) -> bool: ...

    @property
    def controller(self) -> ControllerProtocol: ...

    @property
    def capture_vertical_scale(self) -> float: ...

    def capture(self) -> Frame: ...

    def sleep(self, seconds: float) -> None: ...

    def log(self, text: str, *, detail: bool = False) -> None: ...

    def ocr(
        self,
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = None,
        ignore_case: bool = False,
    ) -> OCRHit | None: ...

    def click(
        self,
        x: int,
        y: int,
        *,
        post_delay: float = 0.45,
        hold_alt: bool = False,
    ) -> bool: ...

    def click_box(
        self,
        box: tuple[int, int, int, int],
        *,
        post_delay: float = 0.45,
    ) -> bool: ...

    def press_key(
        self,
        target: int | str,
        *,
        post_delay: float = 0.0,
    ) -> bool: ...

    def diagnostic(
        self,
        category: str,
        reason: str,
        image: Frame | None = None,
        details: dict[str, Any] | None = None,
    ) -> object: ...


class ForegroundInputProtocol(Protocol):
    """Narrow foreground/background mouse-and-key input boundary."""

    @property
    def controller(self) -> ControllerProtocol: ...

    @property
    def buttons(self) -> set[int]: ...

    def check(self) -> None: ...

    def release(self) -> object: ...

    def window_alive(self) -> bool: ...

    def foreground(self) -> bool: ...

    def capturable(self) -> bool: ...

    def click_mouse(self, button: int, seconds: float = ...) -> bool: ...

    def mouse_down(self, button: int = 0) -> object: ...

    def release_mouse(self, button: int) -> object: ...

    def bg_left_down(self) -> bool: ...

    def bg_left_up(self) -> bool: ...


class FishingVisionProtocol(Protocol):
    """Narrow fishing HUD, bite, and red-line vision boundary."""

    @property
    def bite_ready(self) -> bool: ...

    @property
    def tool_tab_ready(self) -> bool: ...

    @property
    def rod_action_ready(self) -> bool: ...

    def detect_bite(self, frame: Frame) -> BiteHit | None: ...

    def is_tool_visible(self, frame: Frame) -> bool: ...

    def is_fishing_rod_equipped(self, frame: Frame) -> bool: ...

    def is_fishing_rod_active(self, frame: Frame) -> bool: ...

    def detect_red_line(
        self,
        frame: Frame,
        region: tuple[int, int, int, int] = ...,
        *,
        ignore_segments: Iterable[tuple[int, int, int, int]] = ...,
    ) -> tuple[int, int, int, int] | None: ...


class CoastalVisionProtocol(Protocol):
    """Narrow coastal reticle vision boundary."""

    @property
    def reticle_ready(self) -> bool: ...

    def detect_cast_reticle(
        self,
        bgr: Frame,
        *,
        hint_xy: tuple[int, int] | None = None,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> CastReticle | None: ...


class FoodVisionProtocol(Protocol):
    """Narrow food HUD and stamina-toast vision boundary."""

    @property
    def ready(self) -> bool: ...

    @property
    def toast_ready(self) -> bool: ...

    def is_hud_visible(self, frame: Frame) -> bool: ...

    def inspect(self, frame: Frame) -> FoodStatus: ...

    def eat_rejected(self, frame: Frame) -> bool: ...


class DialogueDetectorProtocol(Protocol):
    """Narrow dialogue-bubble detection boundary."""

    def detect(self, frame: Frame) -> DialogueHit | None: ...


__all__ = [
    "CoastalVisionProtocol",
    "DialogueDetectorProtocol",
    "FishingVisionProtocol",
    "FoodVisionProtocol",
    "ForegroundInputProtocol",
    "RuntimeProtocol",
]
