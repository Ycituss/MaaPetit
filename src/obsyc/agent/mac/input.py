"""Foreground adapter sharing bounded macro timing with the Windows adapter."""
from __future__ import annotations

from collections.abc import Callable
import re
import time as wall_time

from obsyc.agent.game_keys import GameKeys
from obsyc.agent.navigation.controller import ForegroundInput, swipe_controller, scroll_controller
from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
from .controller import MacController
from . import window


class MacForegroundInput(ForegroundInput):
    capture_requires_foreground = True

    def __init__(self, controller, stopped, ready=lambda: True, bindings=None):
        self._mac: MacController = controller if isinstance(controller, MacController) else MacController(controller)
        self.controller = self._mac
        self.stopped, self.ready = stopped, ready
        self._mac.stopped = stopped
        self.bindings = bindings or GameKeys()
        self.held, self.buttons = self._mac.held, self._mac.buttons
        self.user32 = None
        self._bg_left_held = False
        info = window.window_info(self._mac.window_id)
        if not info or not re.fullmatch(r"\s*(Petit\s*Planet|星布谷地)\s*", str(info.get("kCGWindowName") or "")):
            raise NavigationError("当前连接的窗口不是星布谷地，请重新连接。")
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.register(self)

    def window_alive(self) -> bool:
        return self._mac.window_alive()

    def minimized(self) -> bool:
        return not window.on_screen(self._mac.window_id)

    def foreground(self) -> bool:
        return self.window_alive() and window.foreground(self._mac.window_id)

    def foreground_window_info(self) -> dict[str, object]:
        return {
            "platform": "macos",
            "expected_window_id": self._mac.window_id,
            "expected_minimized": self.minimized(),
            "fg_pid": window.frontmost_pid(),
        }

    def activate(self) -> bool:
        return not self.stopped() and window.focus_window(
            self._mac.window_id, timeout=1.5, stopped=self.stopped
        )

    def _relative_move_fallback(self, dx: int, dy: int) -> bool:
        return False

    def check(self):
        if self.stopped():
            raise NavigationError("任务已停止。")
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.wait(self, require_foreground=True)
        else:
            if not self.foreground():
                self.release()
            while not self.foreground():
                if self.stopped():
                    raise NavigationError("任务已停止。")
                if not self.window_alive():
                    raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
                wall_time.sleep(.05)

    def capturable(self):
        return self.foreground() and not self.minimized()

    def release(self):
        self._mac.release_all()
        self._bg_left_held = False

    def release_key(self, key, *, strict: bool = False):
        if key in self.held:
            self._mac.post_key_up(key)

    def release_mouse(self, button=0):
        if button in self.buttons:
            self._mac.post_touch_up(button)

    force_key_up = release_key
    force_mouse_up = release_mouse
    force_release_mouse = release_mouse

    def mouse_down(self, button=0, *, verify_position: Callable[[], None] | None = None):
        if button not in range(5):
            raise NavigationError("鼠标动作输入失败。")
        self.check()
        if verify_position is not None:
            verify_position()
        if not self._mac.scene_down(button).succeeded:
            raise NavigationError("鼠标动作输入失败。")

    def mouse_up(self, button=0):
        # Never run check() on a release: Stop or focus loss must not block it.
        if button in self.buttons and not self.controller.post_touch_up(button).succeeded:
            raise NavigationError("鼠标动作释放失败。")

    def _down(self, binding):
        self.check()
        if binding.kind == "mouse":
            if binding.code not in self.buttons:
                self.mouse_down(binding.code)
        elif binding.code not in self.held and not self.controller.post_key_down(binding.code).succeeded:
            raise NavigationError("宏按键输入失败。")

    def _up(self, binding):
        if binding.kind == "mouse":
            self.mouse_up(binding.code)
        else:
            self.release_key(binding.code)

    def key_up(self, key):
        self._up(self.bindings.get(key))

    def click_window_key(self, key, pause=None, seconds=.05):
        self.check()
        if not self.controller.post_key_down(key).succeeded:
            return False
        try:
            (pause or self.wait)(max(.01, min(1, seconds)))
            return not self.stopped()
        finally:
            self.release_key(key)

    pulse_key_brief_focus = click_window_key

    def _point(self, x, y, ref_size):
        if not self._mac.frame_size:
            self._mac.post_screencap().wait()
        size = self._mac.frame_size
        if not size:
            raise NavigationError("未获取到游戏画面，请重新连接。")
        return round(x*size[0]/ref_size[0]), round(y*size[1]/ref_size[1])

    def click_window_pos(self, x, y, pause=None, seconds=.06, *, with_cursor_pos=True,
                         hold_alt=False, ref_size=(1280, 720)):
        self.check()
        x, y = self._point(x, y, ref_size)
        cursor_vk = None
        if hold_alt:
            binding = self.bindings.get("cursor")
            cursor_vk = self._mac.cursor_modifier(binding.code if binding.kind != "mouse" else 0x12)
            if not self.controller.post_key_down(cursor_vk).succeeded:
                return False
        try:
            if cursor_vk is not None:
                (pause or self.wait)(.08)
            if not self.controller.post_touch_down(x, y).succeeded:
                return False
            try:
                (pause or self.wait)(max(.01, min(1, seconds)))
                return not self.stopped()
            finally:
                self.release_mouse(0)
        finally:
            if cursor_vk is not None:
                self.release_key(cursor_vk)

    def swipe_window_pos(self, begin, end, duration_ms=160, *, end_hold_ms=0, ref_size=(1280, 720)):
        self.check()
        # Shared swipe helper retains its ease-out timing and held end point.
        begin = self._point(*begin, ref_size)
        end = self._point(*end, ref_size)
        return swipe_controller(self.controller, begin, end, duration_ms=duration_ms,
                                end_hold_ms=end_hold_ms, frame_size=self._mac.frame_size,
                                stopped=self.stopped, ready=self.foreground,
                                release_fallback=self.release_mouse)

    def scroll_window_pos(self, x, y, dx, dy, *, steps=1, step_interval=.025, ref_size=(1280, 720)):
        self.check()
        x, y = self._point(x, y, ref_size)
        return scroll_controller(self.controller, x, y, dx, dy, steps=steps,
                                 step_interval=step_interval, frame_size=self._mac.frame_size,
                                 stopped=self.stopped, ready=self.foreground)

    def bg_left_down(self) -> bool:
        return False

    def bg_left_up(self) -> bool:
        self._bg_left_held = False
        return True
