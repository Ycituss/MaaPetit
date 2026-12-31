"""Typed lightweight fakes conforming to `obsyc.agent.protocols` for fishing tests."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from obsyc.agent.coastal_vision import CastReticle
from obsyc.agent.shared.dialogue import DialogueHit
from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.fishing_vision import BiteHit
from obsyc.agent.stamina.vision import FoodStatus
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ControllerProtocol
from obsyc.agent.protocols import (
    CoastalVisionProtocol,
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)


def make_blank_frame(height: int = 720, width: int = 1280) -> Frame:
    """Create a small or full-size blank BGR test frame."""
    return np.zeros((height, width, 3), dtype=np.uint8)


class FakeJob:
    """Minimal Obsyc job stub satisfying `_JobLike`."""

    def __init__(self, *, succeeded: bool = True) -> None:
        self._succeeded = succeeded

    @property
    def succeeded(self) -> bool:
        return self._succeeded

    def wait(self) -> FakeJob:
        return self


class FakeController:
    """Lightweight controller double satisfying `ControllerProtocol`."""

    def __init__(self, *, info: object = None, connected: bool = True) -> None:
        self._info = info if info is not None else {}
        self._connected = connected
        self.relative_moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[int] = []

    @property
    def info(self) -> object:
        return self._info

    @property
    def connected(self) -> bool:
        return self._connected

    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> FakeJob:
        self.clicks.append((x, y))
        return FakeJob()

    def post_click_key(self, key: int) -> FakeJob:
        self.keys.append(key)
        return FakeJob()

    def post_key_down(self, key: int) -> FakeJob:
        self.keys.append(key)
        return FakeJob()

    def post_key_up(self, key: int) -> FakeJob:
        self.keys.append(key)
        return FakeJob()

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> FakeJob:
        return FakeJob()

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> FakeJob:
        return FakeJob()

    def post_touch_up(self, contact: int = 0) -> FakeJob:
        return FakeJob()

    def post_swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: int,
        contact: int = 0,
        pressure: int = 1,
    ) -> FakeJob:
        return FakeJob()

    def post_scroll(self, dx: int, dy: int) -> FakeJob:
        return FakeJob()

    def post_relative_move(self, dx: int, dy: int) -> FakeJob:
        self.relative_moves.append((dx, dy))
        return FakeJob()


@dataclass
class FakeRuntime:
    """Lightweight runtime double satisfying `RuntimeProtocol`."""

    frames: list[Frame] = field(default_factory=lambda: [make_blank_frame(4, 4)])
    stopped: bool = False
    controller: FakeController = field(default_factory=FakeController)
    capture_vertical_scale: float = 1.0
    find_text_fn: Callable[[str | Iterable[str], Sequence[int], Frame | None, bool], OCRHit | None] | None = None
    ocr_fn: Callable[[Sequence[int], Frame | None], Sequence[OCRHit]] | None = None
    on_sleep: Callable[[float], None] | None = None
    on_capture: Callable[[int, Frame], None] | None = None
    logs: list[str] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)
    clicks: list[tuple[int, int]] = field(default_factory=list)
    pressed_keys: list[int | str] = field(default_factory=list)
    diagnostics: list[tuple[str, str]] = field(default_factory=list)
    _capture_idx: int = field(default=0, init=False, repr=False)

    def capture(self) -> Frame:
        idx = self._capture_idx
        self._capture_idx += 1
        frame = self.frames[min(idx, len(self.frames) - 1)]
        if self.on_capture is not None:
            self.on_capture(idx, frame)
        return frame

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self.on_sleep is not None:
            self.on_sleep(seconds)

    def log(self, text: str, *, detail: bool = False) -> None:
        self.logs.append(text)

    def ocr(
        self,
        *,
        roi: Sequence[int] = (),
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]:
        if self.ocr_fn is not None:
            return self.ocr_fn(roi, frame)
        return ()

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = (),
        frame: Frame | None = None,
        ignore_case: bool = False,
    ) -> OCRHit | None:
        if self.find_text_fn is not None:
            return self.find_text_fn(patterns, roi, frame, ignore_case)
        return None

    def click(
        self,
        x: int,
        y: int,
        *,
        post_delay: float = 0.45,
        hold_alt: bool = False,
    ) -> bool:
        self.clicks.append((x, y))
        return True

    def click_box(
        self,
        box: tuple[int, int, int, int],
        *,
        post_delay: float = 0.45,
    ) -> bool:
        x, y, w, h = box
        return self.click(x + w // 2, y + h // 2, post_delay=post_delay)

    def press_key(
        self,
        target: int | str,
        *,
        post_delay: float = 0.0,
    ) -> bool:
        self.pressed_keys.append(target)
        return True

    def diagnostic(
        self,
        category: str,
        reason: str,
        image: Frame | None = None,
        details: dict[str, Any] | None = None,
    ) -> object:
        self.diagnostics.append((category, reason))
        return None


@dataclass
class FakeForegroundInput:
    """Lightweight input double satisfying `ForegroundInputProtocol`."""

    controller: FakeController = field(default_factory=FakeController)
    buttons: set[int] = field(default_factory=set)
    alive: bool = True
    is_foreground: bool = True
    is_capturable: bool = True
    checks: int = 0
    releases: int = 0
    mouse_clicks: list[tuple[int, float]] = field(default_factory=list)
    bg_left_held: bool = False

    def check(self) -> None:
        self.checks += 1

    def release(self) -> object:
        self.releases += 1
        self.buttons.clear()
        self.bg_left_held = False
        return None

    def window_alive(self) -> bool:
        return self.alive

    def foreground(self) -> bool:
        return self.is_foreground

    def capturable(self) -> bool:
        return self.is_capturable

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        self.mouse_clicks.append((button, seconds))
        return True

    def mouse_down(self, button: int = 0) -> object:
        self.buttons.add(button)
        return None

    def release_mouse(self, button: int) -> object:
        self.buttons.discard(button)
        return None

    def bg_left_down(self) -> bool:
        self.bg_left_held = True
        return True

    def bg_left_up(self) -> bool:
        self.bg_left_held = False
        return True


@dataclass
class FakeFishingVision:
    """Lightweight fishing vision double satisfying `FishingVisionProtocol`."""

    bite_ready: bool = True
    tool_tab_ready: bool = False
    rod_action_ready: bool = False
    detect_bite_fn: Callable[[Frame], BiteHit | None] | None = None
    tool_visible_fn: Callable[[Frame], bool] | None = None
    rod_equipped_fn: Callable[[Frame], bool] | None = None
    rod_active_fn: Callable[[Frame], bool] | None = None
    red_line_fn: Callable[[Frame, tuple[int, int, int, int]], tuple[int, int, int, int] | None] | None = None

    def detect_bite(self, frame: Frame) -> BiteHit | None:
        if self.detect_bite_fn is not None:
            return self.detect_bite_fn(frame)
        return None

    def is_tool_visible(self, frame: Frame) -> bool:
        if self.tool_visible_fn is not None:
            return self.tool_visible_fn(frame)
        return False

    def is_fishing_rod_equipped(self, frame: Frame) -> bool:
        if self.rod_equipped_fn is not None:
            return self.rod_equipped_fn(frame)
        return False

    def is_fishing_rod_active(self, frame: Frame) -> bool:
        if self.rod_active_fn is not None:
            return self.rod_active_fn(frame)
        return False

    def detect_red_line(
        self,
        frame: Frame,
        region: tuple[int, int, int, int] = (0, 0, 0, 0),
        *,
        ignore_segments: Iterable[tuple[int, int, int, int]] = (),
    ) -> tuple[int, int, int, int] | None:
        if self.red_line_fn is not None:
            return self.red_line_fn(frame, region)
        return None


@dataclass
class FakeCoastalVision:
    """Lightweight coastal vision double satisfying `CoastalVisionProtocol`."""

    reticle_ready: bool = True
    detect_reticle_fn: Callable[[Frame, tuple[int, int] | None, float], CastReticle | None] | None = None

    def detect_cast_reticle(
        self,
        bgr: Frame,
        *,
        hint_xy: tuple[int, int] | None = None,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> CastReticle | None:
        if self.detect_reticle_fn is not None:
            return self.detect_reticle_fn(bgr, hint_xy, vertical_scale)
        return None


@dataclass
class FakeFoodVision:
    """Lightweight food vision double satisfying `FoodVisionProtocol`."""

    ready: bool = False
    toast_ready: bool = False
    status: FoodStatus = field(
        default_factory=lambda: FoodStatus(hud_visible=False, hunger_zero=False, food_configured=False)
    )
    inspect_fn: Callable[[Frame], FoodStatus] | None = None
    hud_visible_fn: Callable[[Frame], bool] | None = None
    eat_rejected_fn: Callable[[Frame], bool] | None = None

    def is_hud_visible(self, frame: Frame) -> bool:
        if self.hud_visible_fn is not None:
            return self.hud_visible_fn(frame)
        return self.inspect(frame).hud_visible

    def inspect(self, frame: Frame) -> FoodStatus:
        if self.inspect_fn is not None:
            return self.inspect_fn(frame)
        return self.status

    def eat_rejected(self, frame: Frame) -> bool:
        if self.eat_rejected_fn is not None:
            return self.eat_rejected_fn(frame)
        return False


@dataclass
class FakeDialogueDetector:
    """Lightweight dialogue detector double satisfying `DialogueDetectorProtocol`."""

    detect_fn: Callable[[Frame], DialogueHit | None] | None = None

    def detect(self, frame: Frame) -> DialogueHit | None:
        if self.detect_fn is not None:
            return self.detect_fn(frame)
        return None


# Compile-time protocol conformance assertions checked by `ty check`.
_CONTROLLER_CONFORMS: ControllerProtocol = FakeController()
_RUNTIME_CONFORMS: RuntimeProtocol = FakeRuntime()
_INPUT_CONFORMS: ForegroundInputProtocol = FakeForegroundInput()
_FISHING_VISION_CONFORMS: FishingVisionProtocol = FakeFishingVision()
_COASTAL_VISION_CONFORMS: CoastalVisionProtocol = FakeCoastalVision()
_FOOD_VISION_CONFORMS: FoodVisionProtocol = FakeFoodVision()
_DIALOGUE_CONFORMS: DialogueDetectorProtocol = FakeDialogueDetector()

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import CoastalVision
    from obsyc.agent.shared.dialogue import DialogueDetector
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.fishing_vision import FishingVision
    from obsyc.agent.stamina.vision import FoodVision
    from obsyc.agent.navigation.controller import ForegroundInput

    def _assert_concrete_conformance(
        runtime: Runtime,
        adapter: ForegroundInput,
        fishing_vision: FishingVision,
        coastal_vision: CoastalVision,
        food_vision: FoodVision,
        dialogue_detector: DialogueDetector,
    ) -> tuple[
        RuntimeProtocol,
        ForegroundInputProtocol,
        FishingVisionProtocol,
        CoastalVisionProtocol,
        FoodVisionProtocol,
        DialogueDetectorProtocol,
    ]:
        return (
            runtime,
            adapter,
            fishing_vision,
            coastal_vision,
            food_vision,
            dialogue_detector,
        )
