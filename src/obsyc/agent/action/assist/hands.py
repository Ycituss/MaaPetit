"""How the assist looks at the game and acts in it, with a player at the keyboard.

A task has the game to itself: when the game loses the focus, it waits, or brings it back. The assist is a guest. It never
waits for the game and never takes the focus. What it sends goes out only while the game is in front, or as a message to its
window, and it goes on watching behind other windows. That is why it does not go through ``Runtime.capture`` and
``Runtime.click``, nor through L1 of the layers. Another way to act that a kind of help needs becomes one more here.
"""
from __future__ import annotations

import time as wall_time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from obsyc.agent.client_config import node_action_params
from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.game_view import GameFrameSizeError, hud_roi, require_game_frame
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ForegroundInput, scroll_controller, swipe_controller
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.task_control import active_session
from obsyc.agent.vision import anisotropic_scale

if TYPE_CHECKING:
    from obsyc.agent.fishing_vision import FishingVision


class Hands(Runtime):
    def __init__(self, context) -> None:
        super().__init__(context)
        self._last_frame_size_error: str | None = None
        self._keep_original = False
        self._original: Frame | None = None
        self._tab: dict[float, Frame] | None = None  # the picture of the `Tab` badge, by the scale of the window
        self.fishing_vision: FishingVision | None = None  # while a fish is waited for, this one looks for the badge

    @property
    def window(self) -> ForegroundInput:
        return self._foreground_input()

    def settings(self, node: str) -> dict[str, Any]:
        return node_action_params(self.context, node)

    def switched_on(self, node: str, default: bool = True) -> bool:
        return bool(self.settings(node).get("value", default))

    @property
    def stopped_by_now(self) -> bool:
        """``stopped``, asked anew: the loop keeps an answer for a moment, and in it the player may have stopped the assist."""
        session = active_session()
        return self.stopped if session is None else session.stopped(fresh=True)

    # ── time and pictures ───────────────────────────────────────────────
    def pause(self, seconds: float) -> bool:
        """False when the assist was stopped meanwhile."""
        deadline = wall_time.monotonic() + max(0.0, float(seconds))
        while True:
            if self.stopped:
                return False
            if self._input is not None and not self._input.window_alive():
                raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
            remaining = deadline - wall_time.monotonic()
            if remaining <= 0:
                return True
            wall_time.sleep(min(0.05, remaining))

    def keep_original(self) -> None:
        """Also offer the same capture before resizing, for overlays anchored to the game window."""
        self._keep_original = True

    @property
    def original(self) -> Frame | None:
        return self._original

    def take_picture(self) -> Frame | None:
        """None when it could not be taken. A window of a shape that nobody knows is said once, and does not end the assist."""
        self.frame_viewport = None
        self._original = None
        job = self.controller.post_screencap()
        job.wait()
        if not job.succeeded:
            return None
        frame = self.controller.cached_image
        if frame is None or not frame.size:
            return None
        try:
            viewport = require_game_frame(frame, self.display_profile)
        except GameFrameSizeError as error:
            message = str(error)
            if message != self._last_frame_size_error:
                self._last_frame_size_error = message
                self.log(message)
            return None
        self._last_frame_size_error = None
        self.frame_viewport = viewport
        session = active_session()
        self._viewport_generation = session.generation if session is not None else None
        if self._keep_original:
            self._original = frame
        return viewport.normalize(frame)

    def tab_hud_visible(self, frame: Frame) -> bool | None:
        """Whether the `Tab` badge of the tool shows. It takes less than 0.1 ms. None when nobody can tell."""
        if frame.ndim != 3 or frame.shape[0] < 630 or frame.shape[1] < 1265:
            return None
        if self.fishing_vision is not None:
            return self.fishing_vision.is_tool_visible(frame) if self.fishing_vision.tool_tab_ready else None
        from obsyc.agent.fishing_vision import TOOL_TAB_CC_THRESHOLD, TOOL_TAB_ROI, TOOL_TAB_SQ_THRESHOLD, tool_tab_match_scores

        scale = self.capture_horizontal_scale
        template = self._tab_template(scale)
        if template is None:
            return None
        cc, sq = tool_tab_match_scores(frame, template, roi=hud_roi(TOOL_TAB_ROI, scale))
        return cc >= TOOL_TAB_CC_THRESHOLD and sq >= TOOL_TAB_SQ_THRESHOLD

    def _tab_template(self, scale: float) -> Frame | None:
        if self._tab is None:
            path = RESOURCE / "image" / "fishing" / "tool_tab.png"
            raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
            self._tab = {} if raw is None or raw.ndim != 3 else {1.0: np.ascontiguousarray(raw)}
        if not self._tab:
            return None
        key = round(min(1.0, max(0.4, float(scale))), 3)
        if key >= 0.999:
            key = 1.0
        if key not in self._tab:
            self._tab[key] = np.ascontiguousarray(anisotropic_scale(self._tab[1.0], scale_x=key))
        return self._tab[key]

    # ── in front, or as a message to the window ─────────────────────────
    def click_at(self, point: tuple[int, int], front: bool, *, seconds: float = 0.05) -> bool:
        viewport = self._input_viewport()
        cx, cy = viewport.to_capture(*point)
        if front:
            return bool(self.controller.post_click(cx, cy).wait().succeeded)
        return self.window.click_window_pos(cx, cy, self.pause, seconds=seconds, ref_size=viewport.frame_size)

    def click_and_give_back_the_cursor(self, point: tuple[int, int], front: bool, *, seconds: float = 0.04) -> bool:
        viewport = self._input_viewport()
        cx, cy = viewport.to_capture(*point)
        if not front:
            return self.window.click_window_pos(cx, cy, self.pause, seconds=seconds, ref_size=viewport.frame_size)
        with self.window.restore_cursor():
            return bool(self.controller.post_click(cx, cy).wait().succeeded)

    def escape(self, front: bool) -> bool:
        if front:
            return bool(self.controller.post_click_key(27).wait().succeeded)
        return self.window.click_window_key(27, self.pause, seconds=0.06)

    # ── only in front ───────────────────────────────────────────────────
    def tap(self, binding: Binding) -> bool:
        if binding.kind == "mouse":
            return self.window.click_mouse(binding.code, seconds=0.04)
        return bool(self.controller.post_click_key(binding.code).wait().succeeded)

    def hold(self, binding: Binding, seconds: float) -> bool:
        """Lets go at once when the player leaves the game or stops the assist."""
        window = self.window
        if binding.kind == "mouse":
            return window.click_mouse(binding.code, seconds=min(max(float(seconds), 0.01), 1.0))
        code = binding.code
        if code in window.held:
            return False
        window.held.add(code)
        pressed = False
        try:
            pressed = bool(self.controller.post_key_down(code).wait().succeeded)
            if not pressed:
                return False
            deadline = wall_time.monotonic() + max(0.0, float(seconds))
            while not self.stopped and window.foreground():
                remaining = deadline - wall_time.monotonic()
                if remaining <= 0:
                    break
                self.pause(min(0.05, remaining))
        finally:
            window.release_key(code, strict=True)
        return pressed

    # On a page that the player has opened. Each waits for the page to follow, and does nothing once the player has left the game.
    def picture_current(self) -> bool:
        """Discard positions recognised before a focus change or pause."""
        session = active_session()
        return not self.stopped_by_now and self.window.foreground() and (
            session is None or (not session.waiting and self._viewport_generation == session.generation)
        )

    def page_click(self, x: int, y: int, delay: float = 0.65) -> bool:
        if self.stopped or not self.window.foreground():
            return False
        return self._then(self.click_at((x, y), True), delay)

    def page_key(self, key: int, delay: float = 0.65) -> bool:
        if self.stopped or not self.window.foreground():
            return False
        code = int(key)
        return self._then(self.escape(True) if code == 27 else bool(self.controller.post_click_key(code).wait().succeeded), delay)

    def page_swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 160, delay: float = 0.25, *, end_hold_ms: int = 300,
    ) -> bool:
        window = self.window
        if self.stopped or not window.foreground():
            return False
        viewport = self._input_viewport()
        return self._then(swipe_controller(
            self.controller, viewport.to_capture(x1, y1), viewport.to_capture(x2, y2), duration_ms=max(80, int(duration_ms)),
            end_hold_ms=max(0, int(end_hold_ms)), frame_size=viewport.frame_size, stopped=lambda: self.stopped, ready=window.foreground,
            sleep_fn=self.pause, release_fallback=lambda: window.force_release_mouse(0)), delay)

    def page_scroll(self, x: int, y: int, dy: int = -120, steps: int = 4, delay: float = 0.25) -> bool:
        window = self.window
        if self.stopped or not window.foreground():
            return False
        viewport = self._input_viewport()
        sx, sy = viewport.to_capture(x, y)
        return self._then(scroll_controller(
            self.controller, sx, sy, 0, int(dy), steps=max(1, int(steps)), frame_size=viewport.frame_size, stopped=lambda: self.stopped,
            ready=window.foreground, sleep_fn=self.pause), delay)

    def _then(self, sent: bool, delay: float) -> bool:
        if sent and delay > 0:
            self.pause(delay)
        return sent
