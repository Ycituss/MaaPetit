from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import logging
import numbers
import os
import random
import re
import time as wall_time
from typing import Protocol, TypedDict, TypeVar, cast
from obsyc.agent import video_annotations
from obsyc.agent.task_control import task_time as time

from .models import GameWindowClosed, NavigationError
from obsyc.agent.game_keys import Binding, GameKeys


class _JobLike(Protocol):
    @property
    def succeeded(self) -> bool: ...
    def wait(self) -> _JobLike: ...


class ControllerProtocol(Protocol):
    @property
    def info(self) -> object: ...
    @property
    def connected(self) -> bool: ...
    def post_click(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_click_key(self, key: int) -> _JobLike: ...
    def post_key_down(self, key: int) -> _JobLike: ...
    def post_key_up(self, key: int) -> _JobLike: ...
    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1) -> _JobLike: ...
    def post_touch_up(self, contact: int = 0) -> _JobLike: ...
    def post_swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: int,
        contact: int = 0,
        pressure: int = 1,
    ) -> _JobLike: ...
    def post_scroll(self, dx: int, dy: int) -> _JobLike: ...
    def post_relative_move(self, dx: int, dy: int) -> _JobLike: ...


MAX_CAMERA_PIXELS = 8192
_WM_ACTIVATE = 0x0006
_WM_SETFOCUS = 0x0007
_WA_ACTIVE = 1
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSEHWHEEL = 0x020E
_MK_LBUTTON = 0x0001
_SMTO_NORMAL = 0x0000
_ERROR_TIMEOUT = 1460
_WINDOW_SEND_TIMEOUT_MS = 2000
_MONITOR_DEFAULTTONEAREST = 2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_LOGGER = logging.getLogger(__name__)


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class MouseEvent(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class InputPayload(ctypes.Union):
    # Windows x64 INPUT's largest member is MOUSEINPUT (32 bytes).
    _fields_ = [("mouse", MouseEvent), ("alignment", ctypes.c_byte*32)]


class MouseInput(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("payload", InputPayload)]


def send_mouse(user32, flags, *, dx=0, dy=0, data=0) -> bool:
    event = MouseInput(type=0, payload=InputPayload(mouse=MouseEvent(
        dx=dx, dy=dy, mouseData=data, dwFlags=flags)))
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(MouseInput), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    return bool(user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) == 1)


def _parse_win32_controller_info(info: object) -> tuple[int, int] | None:
    """Parse `(hwnd, screencap_method)` from a valid Win32 or HDR CustomController `info` dict."""
    if not isinstance(info, dict):
        return None
    hwnd = info.get("hwnd")
    if type(hwnd) is not int or not 0 < hwnd < 2 ** (ctypes.sizeof(ctypes.c_void_p) * 8):
        return None
    # ObsycFramework `ObsycControllerGetInfo` forces `type="custom"` on CustomController proxies even
    # when `get_info()` forwards a real Win32 `hwnd` (e.g. Rust HDR WGC tonemap proxy).
    if info.get("type") not in ("win32", "custom"):
        return None
    capture_method = info.get("screencap_method", 0)
    return (hwnd, capture_method if type(capture_method) is int else 0)


def is_win32_controller_info(info: object) -> bool:
    """Return True if `controller.info` points to a valid Win32 window (native or HDR CustomController proxy)."""
    return _parse_win32_controller_info(info) is not None


def _copies_desktop(capture_method: int) -> bool:
    """Whether a Win32 screenshot method copies the desktop, with whatever is in front of the game."""
    from obsyc.define import ObsycWin32ScreencapMethodEnum

    return bool(capture_method & int(ObsycWin32ScreencapMethodEnum.Foreground
                                     | ObsycWin32ScreencapMethodEnum.DXGI_DesktopDup))


def desktop_captured_window(info: object) -> int | None:
    """The game window's handle when its screenshots also show the windows in front of it."""
    parsed = _parse_win32_controller_info(info)
    return parsed[0] if parsed is not None and _copies_desktop(parsed[1]) else None


def is_macos_controller_info(info: object) -> bool:
    """Return True if `controller.info` points to a valid macOS window (native or SCStream proxy)."""
    if not isinstance(info, dict):
        return False
    window_id = info.get("window_id")
    if type(window_id) is not int or window_id <= 0:
        return False
    return info.get("type") in ("macos", "custom")


def is_linux_controller_info(info: object) -> bool:
    """Return True if `controller.info` describes a Obsyc Linux/WlRoots controller."""
    if not isinstance(info, dict):
        return False
    return str(info.get("type") or "").lower() in ("linux", "wlroots")


_MAX_WAIT_SECONDS = 8
MAX_WAIT_SECONDS = _MAX_WAIT_SECONDS
_MAX_MOVEMENT_SECONDS = 30


class ForegroundInput:
    """Bounded Obsyc key pulses. Stop/focus loss always releases held keys."""

    platform_mode: str
    supports_background_window_messages: bool
    capture_requires_foreground: bool

    def __new__(cls, *args, **kwargs):
        if cls is ForegroundInput:
            target = Win32ForegroundInput if os.name == "nt" else LinuxForegroundInput
            return super().__new__(target)
        return super().__new__(cls)

    def __init__(
        self,
        controller: ControllerProtocol,
        stopped: Callable[[], bool],
        ready: Callable[[], bool] = lambda: True,
        bindings: GameKeys | None = None,
    ):
        self.controller = controller
        self.stopped: Callable[[], bool] = stopped
        self.ready: Callable[[], bool] = ready
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self._bg_left_held = False
        self._bg_left_lparam = 0
        self.bindings = bindings or GameKeys()

    def _register_active_session(self) -> None:
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.register(self)

    def check_continuous_focus(self) -> None:
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.check_continuous_focus(self)

    def poll_input_focus(self) -> bool:
        """Latch loss during a gesture without interrupting its mandatory release."""
        if self.foreground():
            return True
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.note_focus_loss()
        return False

    def window_alive(self) -> bool:
        raise NotImplementedError

    def minimized(self) -> bool:
        raise NotImplementedError

    def foreground(self) -> bool:
        raise NotImplementedError

    def activate(self) -> bool:
        return bool(self.controller.post_key_up(18).wait().succeeded)

    def foreground_window_info(self) -> dict[str, object]:
        raise NotImplementedError

    def check(self) -> None:
        raise NotImplementedError

    def capturable(self) -> bool:
        raise NotImplementedError

    def pulse_key_brief_focus(self, key: int) -> bool:
        raise NotImplementedError

    def click_window_key(self, key, pause=None, seconds=.05) -> bool:
        raise NotImplementedError

    def click_window_pos(
        self,
        x,
        y,
        pause=None,
        seconds=.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    def scroll_window_pos(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        raise NotImplementedError

    @property
    def generation(self):
        from obsyc.agent.task_control import active_session
        session = active_session()
        return session.generation if session else 0

    def bg_left_down(self) -> bool:
        raise NotImplementedError

    def bg_left_up(self) -> bool:
        raise NotImplementedError

    @contextmanager
    def restore_cursor(self) -> Generator[None]:
        """Preserve and restore OS cursor position around a foreground click when supported."""
        yield

    def release(self):
        # Obsyc Seize's key_up can refocus the game. Direct ups on focus loss avoid
        # stealing focus while still preventing globally stuck movement keys.
        for key in list(self.held):
            self.release_key(key)
        for button in list(self.buttons):
            self.release_mouse(button)
        self.bg_left_up()

    def release_key(self, key, *, strict: bool = False):
        raise NotImplementedError

    def release_mouse(self, button):
        raise NotImplementedError

    def force_release_mouse(self, button: int = 0) -> None:
        raise NotImplementedError

    def click_mouse(self, button, seconds=.05) -> bool:
        """Pulse a scene button without moving the cursor or releasing movement."""
        if button not in (0, 1, 2, 3, 4) or not .01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        self.check()
        if button in self.buttons:
            raise NavigationError("该鼠标按键正在按住，不能重复点击。")
        try:
            self.mouse_down(button)
            self.wait(seconds, restore=False)
            self.check()
            return True
        finally:
            self.release_mouse(button)

    def force_key_up(self, key):
        raise NotImplementedError

    def force_mouse_up(self, button):
        raise NotImplementedError

    def hold(self, key, seconds):
        """Press any registered game action, for route-authored key steps."""
        movement = key in ("forward", "backward", "left", "right")
        limit = _MAX_MOVEMENT_SECONDS if movement else _MAX_WAIT_SECONDS
        if not 0 <= seconds <= limit:
            raise NavigationError("动作等待时间超出限制。")
        binding = self.bindings.get(key)
        self._down(binding)
        try:
            kind = video_annotations.Input.HOLD_MOUSE if binding.kind == "mouse" else video_annotations.Input.HOLD
            video_annotations.publish_input(kind, binding.code)
            # Split the wait, not the input: keep the key down between chunks.
            while seconds > _MAX_WAIT_SECONDS:
                self.wait(_MAX_WAIT_SECONDS)
                seconds -= _MAX_WAIT_SECONDS
            self.wait(seconds)
        finally:
            if binding.kind == "mouse":
                self.release_mouse(binding.code)
            else:
                self.release_key(binding.code)

    @contextmanager
    def pressed(self, action: str) -> Generator[None, None, None]:
        """Release only the input acquired here, even if a stop interrupts the press."""
        binding = self.bindings.get(action)
        if binding.code in (self.buttons if binding.kind == "mouse" else self.held):
            self.check()
            yield
            return
        try:
            self._down(binding)
            yield
        finally:
            if binding.kind == "mouse":
                self.release_mouse(binding.code)
            else:
                self.release_key(binding.code)

    @contextmanager
    def pressed_many(self, actions: Iterable[str]) -> Generator[None, None, None]:
        """Press several game actions together and safely release only newly acquired inputs."""
        bindings = [self.bindings.get(action) for action in actions]
        acquired: list[Binding] = []
        try:
            for binding in bindings:
                if binding.kind == "mouse":
                    if binding.code in self.buttons:
                        self.check()
                        continue
                elif binding.code in self.held:
                    self.check()
                    continue
                # Append before the down call: a failed post_key_down/mouse_down
                # may already have recorded the input and must still be released.
                acquired.append(binding)
                if binding.kind == "mouse":
                    self.mouse_down(binding.code)
                else:
                    self._down(binding)
            yield
        finally:
            for binding in reversed(acquired):
                if binding.kind == "mouse":
                    self.release_mouse(binding.code)
                else:
                    self.release_key(binding.code)

    def press_key(self, key: int) -> None:
        """Press and track a single raw virtual-key code under foreground checks."""
        self._down(Binding("key", key))

    def _down(self, binding):
        self.check()
        if binding.kind == "key" and binding.code in self.held:
            return
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                return
            self.mouse_down(binding.code)
            return
        self.held.add(binding.code)
        if not self.controller.post_key_down(binding.code).wait().succeeded:
            raise NavigationError("宏按键输入失败。")

    def _up(self, binding):
        self.check()
        if binding.kind == "mouse":
            if binding.code in self.buttons:
                self.mouse_up(binding.code)
        elif binding.code in self.held:
            if not self.controller.post_key_up(binding.code).wait().succeeded:
                raise NavigationError("按键释放失败。")
            self.held.discard(binding.code)

    def mouse_down(self, button=0, *, verify_position: Callable[[], None] | None = None):
        raise NotImplementedError

    def mouse_up(self, button=0):
        if button not in self.buttons:
            raise NavigationError("鼠标按键尚未按下。")
        self.check()
        if not self.controller.post_touch_up(button).wait().succeeded:
            raise NavigationError("鼠标动作释放失败。")
        self.buttons.discard(button)

    def wait(self, seconds, *, restore=True):
        if not 0 <= seconds <= _MAX_WAIT_SECONDS:
            raise NavigationError("动作等待时间超出限制。")
        keys, buttons = set(self.held), set(self.buttons)
        generation = self.generation
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            self.check()
            if restore and self.generation != generation:
                generation = self.generation
                # A bounded macro/ability hold resumes only its remaining
                # active duration. Navigation movement replans separately.
                for key in keys:
                    self._down(Binding("key", key))
                for button in buttons:
                    self.mouse_down(button)
            time.sleep(min(.05, max(0, deadline-time.monotonic())))

    def _relative_move_fallback(self, dx: int, dy: int) -> bool:
        return False

    @contextmanager
    def _confined_cursor_to_game(self, *, dx: int = 0, dy: int = 0, margin_px: int = 4):
        yield


class LinuxForegroundInput(ForegroundInput):
    """Linux/Wayland backend: tracks liveness via `controller.connected`, no Win32 handles."""

    hwnd: None = None
    user32: None = None
    kernel32: None = None

    def __init__(
        self,
        controller: ControllerProtocol,
        stopped: Callable[[], bool],
        ready: Callable[[], bool] = lambda: True,
        bindings: GameKeys | None = None,
    ):
        super().__init__(controller, stopped, ready=ready, bindings=bindings)
        try:
            info = controller.info
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            info = {}
        # Wayland 不允许外部进程查询全局前景窗口；Linux 以 controller.connected 判定存活。
        if not is_linux_controller_info(info):
            raise NavigationError("前台导航仅支持 Windows 游戏窗口或 Linux 控制器。")
        self.platform_mode = "linux"
        self.supports_background_window_messages = False
        self.capture_requires_foreground = False
        self._register_active_session()

    def window_alive(self) -> bool:
        try:
            return bool(self.controller.connected)
        except (OSError, RuntimeError, ValueError):
            return False

    def minimized(self) -> bool:
        return False

    def foreground(self) -> bool:
        return self.window_alive()

    def foreground_window_info(self) -> dict[str, object]:
        """Collect privacy-safe metadata for the active OS foreground window."""
        return {"platform": "linux", "connected": self.window_alive()}

    def check(self) -> None:
        if self.stopped():
            raise NavigationError("已停止导航。")
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.wait(self, require_foreground=True)
        elif not self.foreground():
            self.release()
            raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")

    def capturable(self) -> bool:
        return self.window_alive()

    def pulse_key_brief_focus(self, key: int) -> bool:
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("按键参数无效。")
        if self.stopped() or not self.capturable():
            return False
        return bool(self.controller.post_click_key(key).wait().succeeded)

    def click_window_key(self, key, pause=None, seconds=.05) -> bool:
        if type(key) is not int or not 0 < key < 256 or not .01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.capturable():
            return False
        if not self.controller.post_key_down(key).wait().succeeded:
            raise NavigationError("宏按键输入失败。")
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            try:
                self.controller.post_key_up(key).wait()
            except (OSError, RuntimeError, ValueError):
                pass

    def click_window_pos(
        self,
        x,
        y,
        pause=None,
        seconds=.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        if not .01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        alt = 18 if hold_alt else None
        try:
            if alt is not None and not self.controller.post_key_down(alt).wait().succeeded:
                return False
            succeeded = bool(self.controller.post_click(int(round(x)), int(round(y))).wait().succeeded)
            if not succeeded:
                return False
            if pause is not None:
                pressed = bool(pause(seconds))
            else:
                wall_time.sleep(seconds)
                pressed = not self.stopped()
            return pressed and not self.stopped()
        finally:
            if alt is not None:
                try:
                    self.controller.post_key_up(alt).wait()
                except (OSError, RuntimeError, ValueError):
                    pass

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        if self.stopped() or not self.capturable():
            return False
        return swipe_controller(
            self.controller,
            begin,
            end,
            duration_ms=duration_ms,
            end_hold_ms=end_hold_ms,
            frame_size=ref_size,
            stopped=self.stopped,
            ready=self.capturable,
        )

    def scroll_window_pos(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        if self.stopped() or not self.capturable():
            return False
        return scroll_controller(
            self.controller,
            x,
            y,
            dx,
            dy,
            steps=steps,
            step_interval=step_interval,
            frame_size=ref_size,
            stopped=self.stopped,
            ready=self.capturable,
        )

    def bg_left_down(self) -> bool:
        # Linux 没有窗口消息级后台按住语义，由前台 touch 接口负责。
        return False

    def bg_left_up(self) -> bool:
        return True

    def release_key(self, key, *, strict: bool = False):
        if key not in self.held:
            return
        if not strict:
            try:
                try:
                    self.controller.post_key_up(key).wait()
                except (OSError, RuntimeError, ValueError):
                    pass
            finally:
                self.held.discard(key)
            return
        last_error: Exception | None = None
        for _ in range(2):
            try:
                if bool(self.controller.post_key_up(key).wait().succeeded):
                    self.held.discard(key)
                    return
            except (OSError, RuntimeError, ValueError) as exc:
                last_error = exc
        raise NavigationError(f"Linux 按键释放失败 (vk={key})。") from last_error

    def release_mouse(self, button):
        if button not in self.buttons:
            return
        try:
            try:
                self.controller.post_touch_up(button).wait()
            except (OSError, RuntimeError, ValueError):
                pass
        finally:
            self.buttons.discard(button)

    def force_release_mouse(self, button: int = 0) -> None:
        self.force_mouse_up(button)

    def force_key_up(self, key):
        try:
            self.controller.post_key_up(key).wait()
        except (OSError, RuntimeError, ValueError):
            pass

    def force_mouse_up(self, button):
        try:
            self.controller.post_touch_up(button).wait()
        except (OSError, RuntimeError, ValueError):
            pass

    def mouse_down(self, button=0, *, verify_position: Callable[[], None] | None = None):
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        if button in (3, 4):
            # ObsycFramework 5.14.2 UInput 把 X1/X2 映射成 BTN_LEFT，静默降级会误触发主键。
            raise NavigationError("Linux 输入不支持鼠标侧键。")
        self.check()
        if verify_position is not None:
            verify_position()
        self.buttons.add(button)
        # Linux 控制器没有独立的鼠标按下接口；用屏幕中心 touch_down 保持与 mouse_up 配对。
        if not self.controller.post_touch_down(640, 360, button).wait().succeeded:
            raise NavigationError("鼠标动作输入失败。")


class Win32ForegroundInput(ForegroundInput):
    """Win32 backend bound to a validated game HWND, `user32`, and `kernel32`."""

    hwnd: int
    user32: ctypes.WinDLL
    kernel32: ctypes.WinDLL

    def __init__(
        self,
        controller: ControllerProtocol,
        stopped: Callable[[], bool],
        ready: Callable[[], bool] = lambda: True,
        bindings: GameKeys | None = None,
    ):
        super().__init__(controller, stopped, ready=ready, bindings=bindings)
        # Controller.info is forwarded by ObsycAgentServer; Toolkit enumeration
        # is not. Bind to the client's actual HWND, never an independently found
        # window or the current foreground window.
        try:
            info = controller.info
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
            raise NavigationError("无法读取当前连接的游戏窗口，请重新连接后再试。") from error
        self.platform_mode = "win32"
        self.supports_background_window_messages = True
        parsed = _parse_win32_controller_info(info)
        if parsed is None:
            raise NavigationError("当前连接没有有效的 Windows 游戏窗口，导航已停止。")
        hwnd, capture_method = parsed
        self.hwnd = hwnd
        self.capture_requires_foreground = _copies_desktop(capture_method)
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.GetCurrentThreadId.argtypes = []
        self.kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel32.OpenProcess.restype = wintypes.HANDLE
        self.kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self.kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.CloseHandle.restype = wintypes.BOOL
        self.user32.GetForegroundWindow.argtypes = []
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        self.user32.SetForegroundWindow.restype = wintypes.BOOL
        self.user32.BringWindowToTop.argtypes = [wintypes.HWND]
        self.user32.BringWindowToTop.restype = wintypes.BOOL
        self.user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self.user32.ShowWindow.restype = wintypes.BOOL
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        self.user32.AttachThreadInput.restype = wintypes.BOOL
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.IsWindow.argtypes = [wintypes.HWND]
        self.user32.IsWindow.restype = wintypes.BOOL
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.IsIconic.restype = wintypes.BOOL
        self.user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        self.user32.MapVirtualKeyW.restype = wintypes.UINT
        self.user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.user32.PostMessageW.restype = wintypes.BOOL
        self.user32.SendMessageTimeoutW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.user32.SendMessageTimeoutW.restype = ctypes.c_size_t
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClientRect.restype = wintypes.BOOL
        self.user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user32.ClientToScreen.restype = wintypes.BOOL
        self.user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user32.ScreenToClient.restype = wintypes.BOOL
        self.user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self.user32.GetCursorPos.restype = wintypes.BOOL
        self.user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.user32.SetCursorPos.restype = wintypes.BOOL
        self.user32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
        self.user32.ClipCursor.restype = wintypes.BOOL
        self.user32.GetClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClipCursor.restype = wintypes.BOOL
        self.user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        self.user32.MonitorFromWindow.restype = wintypes.HMONITOR
        self.user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
        self.user32.GetMonitorInfoW.restype = wintypes.BOOL
        try:
            self.user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
            self.user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
        except Exception:
            pass
        self.user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self.user32.GetWindowTextLengthW.restype = ctypes.c_int
        self.user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetWindowTextW.restype = ctypes.c_int
        self.user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetClassNameW.restype = ctypes.c_int
        if not self.user32.IsWindow(self.hwnd):
            raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
        class_name = ctypes.create_unicode_buffer(257)
        if (not self.user32.GetClassNameW(self.hwnd, class_name, len(class_name))
                or class_name.value not in {"UnityWndClass", "UnrealWindow"}):
            raise NavigationError("当前连接的窗口不是游戏客户端，请重新连接星布谷地。")
        length = self.user32.GetWindowTextLengthW(self.hwnd)
        if not 0 < length <= 256:
            raise NavigationError("无法确认连接窗口的标题，导航已停止。")
        title = ctypes.create_unicode_buffer(length+1)
        if (not self.user32.GetWindowTextW(self.hwnd, title, len(title))
                or not re.fullmatch(r"\s*(Petit\s*Planet|星布谷地)\s*", title.value)):
            raise NavigationError("当前连接的窗口不是星布谷地，导航已停止，请检查连接对象。")
        self._register_active_session()

    def window_alive(self) -> bool:
        return bool(self.user32.IsWindow(self.hwnd))

    def activate(self) -> bool:
        return bool(self.controller.post_key_up(18).wait().succeeded)

    def minimized(self) -> bool:
        return bool(self.user32.IsIconic(self.hwnd))

    def foreground(self) -> bool:
        return bool(self.user32.IsWindow(self.hwnd) and self.user32.GetForegroundWindow() == self.hwnd)

    def _process_basename(self, pid: int) -> str | None:
        """Return only the executable basename for a PID (never full user paths)."""
        if not pid:
            return None
        try:
            handle = self.kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        except Exception:
            return None
        if not handle:
            return None
        try:
            buf = ctypes.create_unicode_buffer(2048)
            size = wintypes.DWORD(len(buf))
            if self.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                raw = str(buf.value).strip()
                if raw:
                    return raw.replace("/", "\\").rsplit("\\", 1)[-1] or None
            return None
        except Exception:
            return None
        finally:
            try:
                self.kernel32.CloseHandle(handle)
            except Exception:
                pass

    def foreground_window_info(self) -> dict[str, object]:
        """Collect privacy-safe metadata for the active OS foreground window."""
        expected_hwnd = self.hwnd
        minimized = False
        try:
            minimized = bool(self.user32.IsIconic(expected_hwnd))
        except Exception:
            minimized = False
        info: dict[str, object] = {
            "expected_hwnd": expected_hwnd,
            "expected_minimized": minimized,
            "fg_hwnd": None,
            "fg_class": None,
            "fg_pid": None,
            "fg_process": None,
        }
        try:
            fg_hwnd = int(self.user32.GetForegroundWindow() or 0)
        except Exception:
            return info
        if not fg_hwnd:
            return info
        info["fg_hwnd"] = fg_hwnd
        try:
            class_buf = ctypes.create_unicode_buffer(257)
            if self.user32.GetClassNameW(fg_hwnd, class_buf, len(class_buf)):
                class_name = class_buf.value.strip()
                if class_name:
                    info["fg_class"] = class_name[:128]
        except Exception:
            pass
        try:
            pid = wintypes.DWORD(0)
            self.user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
            fg_pid = int(pid.value)
        except Exception:
            fg_pid = 0
        if fg_pid > 0:
            info["fg_pid"] = fg_pid
            info["fg_process"] = self._process_basename(fg_pid)
        return info

    @contextmanager
    def restore_cursor(self) -> Generator[None]:
        saved_pos: tuple[int, int] | None = None
        try:
            pt = wintypes.POINT()
            if self.user32.GetCursorPos(ctypes.byref(pt)):
                saved_pos = (int(pt.x), int(pt.y))
        except Exception:
            saved_pos = None
        try:
            yield
        finally:
            if saved_pos is not None:
                try:
                    self.user32.SetCursorPos(saved_pos[0], saved_pos[1])
                except Exception:
                    pass

    def check(self) -> None:
        if self.stopped():
            raise NavigationError("已停止导航。")
        from obsyc.agent.task_control import active_session
        session = active_session()
        if session is not None:
            session.wait(self, require_foreground=True)
        elif not self.foreground():
            self.release()
            while not self.foreground():
                if self.stopped():
                    raise NavigationError("任务已停止。")
                if not self.user32.IsWindow(self.hwnd):
                    raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
                time.sleep(.05)

    def capturable(self) -> bool:
        return bool(
            self.user32.IsWindow(self.hwnd)
            and not self.user32.IsIconic(self.hwnd)
            and (not self.capture_requires_foreground or self.foreground())
        )

    @contextmanager
    def _per_monitor_dpi(self):
        prev = None
        try:
            prev = self.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            prev = None
        try:
            yield
        finally:
            if prev:
                try:
                    self.user32.SetThreadDpiAwarenessContext(prev)
                except Exception:
                    pass

    def _clickable_screen_bounds(
        self,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Compute physical screen bounds inside client area and away from taskbar/offscreen edges."""
        with self._per_monitor_dpi():
            if not self.user32.IsWindow(self.hwnd):
                return None
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return None
            cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if cw <= 0 or ch <= 0:
                return None
            origin = wintypes.POINT(0, 0)
            if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
                return None
            c_left, c_top = int(origin.x), int(origin.y)
            c_right, c_bottom = c_left + cw, c_top + ch
            hmon = self.user32.MonitorFromWindow(self.hwnd, _MONITOR_DEFAULTTONEAREST)
            if not hmon:
                return None
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if not self.user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                return None
            mon, work = mi.rcMonitor, mi.rcWork
            left = max(c_left, int(mon.left))
            top = max(c_top, int(mon.top))
            right = min(c_right, int(mon.right))
            bottom = min(c_bottom, int(mon.bottom))
            if left >= right or top >= bottom:
                return None
            if not check_work_area:
                return left, top, right, bottom
            mon_w = int(mon.right - mon.left)
            mon_h = int(mon.bottom - mon.top)
            is_oversized = ch > mon_h + 2 or cw > mon_w + 2
            is_fullscreen_fg = (
                not is_oversized
                and c_left <= int(mon.left)
                and c_top <= int(mon.top)
                and c_right >= int(mon.right)
                and c_bottom >= int(mon.bottom)
                and self.poll_input_focus()
            )
            if is_fullscreen_fg:
                return left, top, right, bottom
            pad = max(0, int(margin_px))
            s_left = int(work.left) + pad if work.left > mon.left else int(work.left)
            s_top = int(work.top) + pad if work.top > mon.top else int(work.top)
            s_right = int(work.right) - pad if work.right < mon.right else int(work.right)
            s_bottom = int(work.bottom) - pad if work.bottom < mon.bottom else int(work.bottom)
            left = max(left, s_left)
            top = max(top, s_top)
            right = min(right, s_right)
            bottom = min(bottom, s_bottom)
            if left >= right or top >= bottom:
                return None
            return left, top, right, bottom

    def _screen_point_clickable(
        self,
        screen_x: int,
        screen_y: int,
        *,
        margin_px: int = 2,
        check_work_area: bool = True,
    ) -> bool:
        bounds = self._clickable_screen_bounds(
            margin_px=margin_px,
            check_work_area=check_work_area,
        )
        if bounds is None:
            return False
        left, top, right, bottom = bounds
        return left <= screen_x < right and top <= screen_y < bottom

    def _safe_cursor_bounds(self, *, margin_px: int = 4) -> tuple[int, int, int, int] | None:
        """Compute physical screen bounds strictly inside the game client area and away from the taskbar."""
        if self.user32 is None:
            return None
        bounds = self._clickable_screen_bounds(margin_px=margin_px, check_work_area=True)
        self.check_continuous_focus()
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        inset = max(0, int(margin_px))
        if inset > 0 and (right - left) > inset * 2 + 16 and (bottom - top) > inset * 2 + 16:
            return (left + inset, top + inset, right - inset, bottom - inset)
        return (left, top, right, bottom)

    def _ensure_cursor_in_bounds(
        self,
        bounds: tuple[int, int, int, int] | None = None,
        *,
        margin_px: int = 4,
        predicted_delta: tuple[int, int] = (0, 0),
    ) -> bool:
        """Ensure the OS cursor stays inside safe game client bounds without warping an in-bounds cursor."""
        if self.user32 is None:
            return True
        if not (
            hasattr(self.user32, "GetCursorPos")
            and hasattr(self.user32, "SetCursorPos")
            and hasattr(self.user32, "GetClientRect")
            and hasattr(self.user32, "MonitorFromWindow")
        ):
            return True
        target = bounds if bounds is not None else self._safe_cursor_bounds(margin_px=margin_px)
        if target is None:
            return False
        left, top, right, bottom = target
        pt = wintypes.POINT()
        with self._per_monitor_dpi():
            if not self.user32.GetCursorPos(ctypes.byref(pt)):
                return True
            cx, cy = int(pt.x), int(pt.y)
            dx, dy = int(predicted_delta[0]), int(predicted_delta[1])
            in_now = left <= cx < right and top <= cy < bottom
            in_after = left <= (cx + dx) < right and top <= (cy + dy) < bottom
            if in_now and in_after:
                return True
            mid_x = (left + right) // 2
            mid_y = (top + bottom) // 2
            return bool(self.user32.SetCursorPos(mid_x, mid_y))

    @contextmanager
    def _confined_cursor_to_game(self, *, dx: int = 0, dy: int = 0, margin_px: int = 4):
        """Keep the OS cursor inside safe game client bounds across a foreground relative camera move.

        Leaves Unity's own cursor lock (e.g. `CursorLockMode.Locked` center-point clip rect)
        untouched. When the cursor is unconfined (windowed mode or unlocked cursor), temporarily
        clips it away from the Windows taskbar/other monitors via `ClipCursor`, and falls back to
        pre/post bounds recentering if `ClipCursor` is denied by Windows.
        """
        if (
            self.user32 is None
            or not (
                hasattr(self.user32, "ClipCursor")
                and hasattr(self.user32, "GetClipCursor")
                and hasattr(self.user32, "GetCursorPos")
                and hasattr(self.user32, "SetCursorPos")
                and hasattr(self.user32, "GetClientRect")
                and hasattr(self.user32, "MonitorFromWindow")
            )
        ):
            yield
            return
        bounds = self._safe_cursor_bounds(margin_px=margin_px)
        if bounds is None:
            yield
            return
        left, top, right, bottom = bounds
        prev_clip = wintypes.RECT()
        has_prev = False
        clipped = False
        try:
            with self._per_monitor_dpi():
                has_prev = bool(self.user32.GetClipCursor(ctypes.byref(prev_clip)))
                # Use `<=` for left/right and top/bottom so a degenerate 0x0 center-point
                # lock from Unity (`CursorLockMode.Locked`) counts as already confined.
                already_confined = (
                    has_prev
                    and left <= int(prev_clip.left) <= int(prev_clip.right) <= right
                    and top <= int(prev_clip.top) <= int(prev_clip.bottom) <= bottom
                )
                if not already_confined:
                    self._ensure_cursor_in_bounds(bounds)
                    clip_rect = wintypes.RECT(left, top, right, bottom)
                    clipped = bool(self.user32.ClipCursor(ctypes.byref(clip_rect)))
                    if not clipped and (dx != 0 or dy != 0):
                        self._ensure_cursor_in_bounds(bounds, predicted_delta=(dx, dy))
        except Exception:
            clipped = False
        try:
            yield
        finally:
            try:
                if not clipped and self.poll_input_focus():
                    self._ensure_cursor_in_bounds(bounds)
            finally:
                if clipped:
                    try:
                        with self._per_monitor_dpi():
                            self.user32.ClipCursor(ctypes.byref(prev_clip) if has_prev else None)
                    except Exception:
                        pass

    @contextmanager
    def _borrowed_cursor(self, screen_x: int, screen_y: int, *, enabled: bool = True, lease_ms: int = 450):
        from obsyc.agent.mouse_guard import guarded_borrowed_cursor

        clip_rect = (
            self._clickable_screen_bounds(margin_px=2, check_work_area=True)
            if enabled
            else None
        )
        with guarded_borrowed_cursor(
            screen_x,
            screen_y,
            enabled=enabled,
            clickable_check=lambda sx, sy: self._screen_point_clickable(
                sx, sy, margin_px=2, check_work_area=True
            ),
            per_monitor_dpi=self._per_monitor_dpi,
            stopped=self.stopped,
            ready=self.capturable,
            lease_ms=lease_ms,
            clip_rect=clip_rect,
        ) as lease:
            yield lease

    def _send_window_message(
        self,
        msg: int,
        wparam: int,
        lparam: int,
        error_label: str,
        *,
        allow_post_fallback: bool = False,
        ignore_stop: bool = False,
    ) -> bool:
        if not self.hwnd or not self.user32.IsWindow(self.hwnd):
            return False
        if not ignore_stop and self.stopped():
            return False
        result = ctypes.c_size_t(0)
        ctypes.set_last_error(0)
        ok = self.user32.SendMessageTimeoutW(
            self.hwnd,
            msg,
            wparam,
            lparam,
            _SMTO_NORMAL,
            _WINDOW_SEND_TIMEOUT_MS,
            ctypes.byref(result),
        )
        if ok:
            return True
        err = ctypes.get_last_error()
        if allow_post_fallback and err in (0, _ERROR_TIMEOUT) and self.user32.IsWindow(self.hwnd):
            ctypes.set_last_error(0)
            if self.user32.PostMessageW(self.hwnd, msg, wparam, lparam):
                return True
            err = ctypes.get_last_error() or err
        if self.stopped() or not self.user32.IsWindow(self.hwnd):
            return False
        if err in (0, _ERROR_TIMEOUT):
            return False
        raise NavigationError(f"无法向游戏窗口发送{error_label}（错误 {err}）。")

    def _wake_background_window(self, pause=None) -> bool:
        """Notify an unfocused Unity window via WM_ACTIVATE + WM_SETFOCUS without stealing OS focus."""
        if not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if not self.foreground():
            if not self._send_window_message(_WM_ACTIVATE, _WA_ACTIVE, 0, "后台激活通知", allow_post_fallback=True):
                return False
            self._send_window_message(_WM_SETFOCUS, 0, 0, "后台焦点通知", allow_post_fallback=True)
            if pause is not None:
                pause(0.015)
            else:
                wall_time.sleep(0.015)
        return not self.stopped()

    def _window_point_coords(
        self,
        x,
        y,
        *,
        ref_size: tuple[int, int] = (1280, 720),
        check_work_area: bool = True,
    ):
        if (type(x) not in (int, float) or type(y) not in (int, float)
                or not (x == x and y == y) or not self.user32.IsWindow(self.hwnd)):
            return None
        with self._per_monitor_dpi():
            rc = wintypes.RECT()
            if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rc)):
                return None
            width, height = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if width <= 0 or height <= 0:
                return None
            ref_w, ref_h = ref_size
            if ref_w <= 0 or ref_h <= 0:
                return None
            cx = max(0, min(width - 1, int(round(float(x) * width / ref_w))))
            cy = max(0, min(height - 1, int(round(float(y) * height / ref_h))))
            pt = wintypes.POINT(cx, cy)
            if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
                return None
            sx, sy = int(pt.x), int(pt.y)
            if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=check_work_area):
                return None
            lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
            return lparam, sx, sy, cx, cy

    def _activate_window(self, target_hwnd: int) -> bool:
        """Reliably switch OS foreground focus to target_hwnd using AttachThreadInput fallback."""
        if (
            not target_hwnd
            or not self.user32.IsWindow(target_hwnd)
            or not self.user32.IsWindowVisible(target_hwnd)
        ):
            return False
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        if self.user32.SetForegroundWindow(target_hwnd):
            if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
                return True
        cur_tid = int(self.kernel32.GetCurrentThreadId())
        fg_hwnd = int(self.user32.GetForegroundWindow() or 0)
        fg_tid = int(self.user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(self.user32.GetWindowThreadProcessId(target_hwnd, None))
        attached: list[int] = []
        try:
            for tid in dict.fromkeys((fg_tid, target_tid)):
                if tid and tid != cur_tid and self.user32.AttachThreadInput(cur_tid, tid, True):
                    attached.append(tid)
            if self.user32.IsIconic(target_hwnd):
                self.user32.ShowWindow(target_hwnd, 9)
            self.user32.BringWindowToTop(target_hwnd)
            self.user32.SetForegroundWindow(target_hwnd)
        finally:
            for tid in reversed(attached):
                self.user32.AttachThreadInput(cur_tid, tid, False)
        if int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd):
            return True
        # Final fallback: lone Alt key-up unlocks Windows foreground lock without opening menus.
        self.user32.keybd_event(18, 0, 0x0002, 0)
        self.user32.BringWindowToTop(target_hwnd)
        self.user32.SetForegroundWindow(target_hwnd)
        return int(self.user32.GetForegroundWindow() or 0) == int(target_hwnd)

    def pulse_key_brief_focus(self, key: int) -> bool:
        """Wait for a natural keyboard/mouse pause, briefly focus (~0.3s) to send a 3D hotkey, then restore focus."""
        if type(key) is not int or not 0 < key < 256:
            raise NavigationError("按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)

        from obsyc.agent.mouse_guard import yield_for_user_idle
        if not yield_for_user_idle(
            stopped=self.stopped,
            ready=self.capturable,
            game_foreground=self.foreground,
        ):
            return False
        if self.foreground():
            return bool(self.controller.post_click_key(key).wait().succeeded)

        prev_hwnd = int(self.user32.GetForegroundWindow() or 0)
        succeeded = False
        try:
            if not self._activate_window(self.hwnd):
                self.controller.post_key_up(18).wait()
            deadline = wall_time.monotonic() + 0.32
            while not self.foreground() and wall_time.monotonic() < deadline:
                if self.stopped():
                    return False
                wall_time.sleep(0.015)
            if self.foreground() and not self.stopped():
                # Give Unity ~150ms after WM_ACTIVATE so Raw Input re-binds and won't swallow the first key.
                wall_time.sleep(0.15)
                if self.foreground() and not self.stopped():
                    succeeded = bool(self.controller.post_click_key(key).wait().succeeded)
                    wall_time.sleep(0.10)
        finally:
            if prev_hwnd and prev_hwnd != self.hwnd:
                for _ in range(3):
                    if self._activate_window(prev_hwnd):
                        break
                    wall_time.sleep(0.03)
        return succeeded

    def input_character(self, char: str) -> bool:
        # WM_CHAR delivers the literal character even with a Chinese IME active.
        if len(char) != 1 or not char.isascii() or not char.isalnum():
            return False
        if self.stopped() or not self.foreground():
            return False
        return bool(self.user32.PostMessageW(self.hwnd, 0x0102, ord(char), 1))

    def click_window_key(self, key, pause=None, seconds=.05) -> bool:
        """Post an atomic window-scoped key pulse (back-to-back PostMessageW, zero gap)."""
        if type(key) is not int or not 0 < key < 256 or not .01 <= seconds <= 1:
            raise NavigationError("后台按键参数无效。")
        if self.stopped() or not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            return False
        # Queue WM_ACTIVATE + WM_SETFOCUS + WM_KEYDOWN back-to-back in the same Win32
        # message-pump burst (matching verified commit 88c7537) so Unity consumes focus
        # and keydown before the next frame boundary can clear focus.
        if not self.foreground():
            self.user32.PostMessageW(self.hwnd, _WM_ACTIVATE, _WA_ACTIVE, 0)
            self.user32.PostMessageW(self.hwnd, _WM_SETFOCUS, 0, 0)
        scan = self.user32.MapVirtualKeyW(key, 4)  # MAPVK_VK_TO_VSC_EX
        extended = (scan >> 8) in (0xE0, 0xE1)
        flags = 1 | ((scan & 0xFF) << 16) | (int(extended) << 24)
        down, up = (0x0104, 0x0105) if key in (18, 164, 165) else (0x0100, 0x0101)
        if not self.user32.PostMessageW(self.hwnd, down, key, flags):
            raise NavigationError(f"无法向游戏窗口发送后台按键（错误 {ctypes.get_last_error()}）。")
        try:
            if pause is not None:
                return bool(pause(seconds))
            wall_time.sleep(seconds)
            return not self.stopped()
        finally:
            if self.user32.IsWindow(self.hwnd):
                self.user32.PostMessageW(self.hwnd, up, key, flags | 0xC0000000)

    def click_window_pos(
        self,
        x,
        y,
        pause=None,
        seconds=.06,
        *,
        with_cursor_pos: bool = True,
        hold_alt: bool = False,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        """Send a synchronous background left click without stealing focus; briefly borrows OS cursor."""
        if not .01 <= seconds <= 1:
            raise NavigationError("后台点击时长参数无效。")
        if self.stopped() or not self.capturable():
            return False
        coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=bool(with_cursor_pos))
        if coords is None:
            return False
        lparam, screen_x, screen_y, _, _ = coords
        if not self._wake_background_window(pause):
            return False
        alt_scan = self.user32.MapVirtualKeyW(18, 4) if hold_alt else 0
        alt_down_lp = (1 | ((alt_scan & 0xFF) << 16) | (1 << 29)) if hold_alt else 0
        alt_up_lp = (alt_down_lp | 0xC0000000) if hold_alt else 0
        alt_sent = False
        with self._borrowed_cursor(screen_x, screen_y, enabled=with_cursor_pos, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            try:
                if hold_alt:
                    self.user32.PostMessageW(self.hwnd, 0x0104, 18, alt_down_lp)
                    alt_sent = True
                    wall_time.sleep(0.045)
                if with_cursor_pos:
                    wall_time.sleep(0.002)
                if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
                    return False
                # Let unfocused Unity EventSystem / InputSystem update hover coordinates before DOWN.
                wall_time.sleep(0.06 if with_cursor_pos else 0.01)
                if with_cursor_pos:
                    cursor_ok.renew(350)
                if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lparam, "后台鼠标点击"):
                    return False
                try:
                    if with_cursor_pos:
                        wall_time.sleep(seconds)
                        pressed = not self.stopped()
                    else:
                        pressed = bool(pause(seconds)) if pause is not None else (wall_time.sleep(seconds), not self.stopped())[1]
                finally:
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, lparam, "后台鼠标点击释放", allow_post_fallback=True, ignore_stop=True
                    )
                if with_cursor_pos:
                    wall_time.sleep(0.025)
                    return pressed and not self.stopped()
                return pressed
            finally:
                if alt_sent and self.user32.IsWindow(self.hwnd):
                    self.user32.PostMessageW(self.hwnd, 0x0105, 18, alt_up_lp)

    def swipe_window_pos(
        self,
        begin: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 160,
        *,
        end_hold_ms: int = 0,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        """Send a synchronous bounded drag between two points in background by briefly borrowing the cursor."""
        if self.stopped() or not self.capturable():
            return False
        c0 = self._window_point_coords(begin[0], begin[1], ref_size=ref_size, check_work_area=True)
        c1 = self._window_point_coords(end[0], end[1], ref_size=ref_size, check_work_area=True)
        if c0 is None or c1 is None:
            return False
        lp0, sx0, sy0, cx0, cy0 = c0
        lp1, sx1, sy1, cx1, cy1 = c1
        if not self._wake_background_window():
            return False
        duration_s = max(0.08, min(1.5, float(duration_ms or 160) / 1000.0))
        hold_s = max(0.0, min(1.0, float(end_hold_ms or 0) / 1000.0))
        use_eased = hold_s > 0.0
        last_lp = lp0
        pressed = False
        with self._borrowed_cursor(sx0, sy0, enabled=True, lease_ms=500) as cursor_lease:
            if not cursor_lease:
                return False
            wall_time.sleep(0.002)
            if not self._send_window_message(_WM_MOUSEMOVE, 0, lp0, "后台拖动起点", allow_post_fallback=True):
                return False
            wall_time.sleep(0.02)
            if not self._send_window_message(_WM_LBUTTONDOWN, _MK_LBUTTON, lp0, "后台拖动按下"):
                return False
            pressed = True
            try:
                wall_time.sleep(0.015)

                def _move_bg(cx: int, cy: int, sx: int, sy: int) -> bool:
                    nonlocal last_lp
                    if not self._screen_point_clickable(sx, sy, margin_px=2, check_work_area=True):
                        return False
                    last_lp = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
                    cursor_lease.renew(400)
                    with self._per_monitor_dpi():
                        self.user32.SetCursorPos(sx, sy)
                    return self._send_window_message(
                        _WM_MOUSEMOVE, _MK_LBUTTON, last_lp, "后台拖动轨迹", allow_post_fallback=True
                    )

                start_cx, start_cy, start_sx, start_sy = cx0, cy0, sx0, sy0
                dist_px = ((end[0] - begin[0]) ** 2 + (end[1] - begin[1]) ** 2) ** 0.5
                if use_eased and dist_px >= 40.0:
                    # Cross Unity's pixelDragThreshold cleanly right near start so OnBeginDrag
                    # anchors before the main fast drag instead of eating the first large jump.
                    prime_frac = min(14.0, dist_px * 0.10) / dist_px
                    start_cx = round(cx0 + (cx1 - cx0) * prime_frac)
                    start_cy = round(cy0 + (cy1 - cy0) * prime_frac)
                    start_sx = round(sx0 + (sx1 - sx0) * prime_frac)
                    start_sy = round(sy0 + (sy1 - sy0) * prime_frac)
                    if not _move_bg(start_cx, start_cy, start_sx, start_sy):
                        return False
                    wall_time.sleep(0.014)

                step_interval = 0.014
                t0 = wall_time.monotonic()
                last_c = (start_cx, start_cy)
                while True:
                    if self.stopped() or not self.capturable():
                        return False
                    elapsed = wall_time.monotonic() - t0
                    if elapsed <= 0.0:
                        wall_time.sleep(min(step_interval, duration_s))
                        continue
                    u = min(1.0, elapsed / duration_s)
                    ratio = (1.0 - (1.0 - u) ** 3) if use_eased else u
                    cx = round(start_cx + (cx1 - start_cx) * ratio)
                    cy = round(start_cy + (cy1 - start_cy) * ratio)
                    sx = round(start_sx + (sx1 - start_sx) * ratio)
                    sy = round(start_sy + (sy1 - start_sy) * ratio)
                    if (cx, cy) != last_c or u >= 1.0:
                        if not _move_bg(cx, cy, sx, sy):
                            return False
                        last_c = (cx, cy)
                    if u >= 1.0:
                        break
                    remaining = duration_s - (wall_time.monotonic() - t0)
                    if remaining > 0.0:
                        wall_time.sleep(min(step_interval, remaining))

                if last_lp != lp1:
                    if not _move_bg(cx1, cy1, sx1, sy1):
                        return False

                if hold_s > 0.0:
                    hold_deadline = wall_time.monotonic() + hold_s
                    while True:
                        if self.stopped() or not self.capturable():
                            return False
                        cursor_lease.renew(400)
                        remaining = hold_deadline - wall_time.monotonic()
                        if remaining <= 0.0:
                            break
                        wall_time.sleep(min(0.025, remaining))
                else:
                    wall_time.sleep(0.03)
                return not self.stopped()
            finally:
                if pressed:
                    self._send_window_message(
                        _WM_LBUTTONUP, 0, last_lp, "后台拖动释放", allow_post_fallback=True, ignore_stop=True
                    )
                    wall_time.sleep(0.02)

    def scroll_window_pos(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        *,
        steps: int = 1,
        step_interval: float = 0.025,
        ref_size: tuple[int, int] = (1280, 720),
    ) -> bool:
        """Send synchronous WM_MOUSEWHEEL in background by briefly borrowing the cursor."""
        if self.stopped() or not self.capturable():
            return False
        coords = self._window_point_coords(x, y, ref_size=ref_size, check_work_area=True)
        if coords is None:
            return False
        lparam, screen_x, screen_y, _, _ = coords
        if not self._wake_background_window():
            return False
        screen_lparam = ((screen_y & 0xFFFF) << 16) | (screen_x & 0xFFFF)
        repeat = max(1, min(12, int(steps or 1)))
        gap = max(0.0, min(0.2, float(step_interval)))
        with self._borrowed_cursor(screen_x, screen_y, enabled=True, lease_ms=450) as cursor_ok:
            if not cursor_ok:
                return False
            wall_time.sleep(0.002)
            if not self._send_window_message(_WM_MOUSEMOVE, 0, lparam, "后台鼠标移动", allow_post_fallback=True):
                return False
            wall_time.sleep(0.04)
            for idx in range(repeat):
                if self.stopped() or not self.capturable():
                    return False
                cursor_ok.renew(350)
                if dy:
                    delta_y = max(-32768, min(32767, round(dy)))
                    if not self._send_window_message(_WM_MOUSEWHEEL, (delta_y & 0xFFFF) << 16, screen_lparam, "后台滚轮消息"):
                        return False
                if dx:
                    delta_x = max(-32768, min(32767, round(dx)))
                    if not self._send_window_message(_WM_MOUSEHWHEEL, (delta_x & 0xFFFF) << 16, screen_lparam, "后台横向滚轮消息"):
                        return False
                if idx + 1 < repeat and gap > 0.0:
                    wall_time.sleep(gap)
            wall_time.sleep(0.03)
        return not self.stopped()

    def bg_left_down(self) -> bool:
        """Hold Left Mouse via window message without stealing focus or moving the cursor.

        Used by background fishing reel where Unity reads button state directly without
        requiring screen cursor positioning.
        """
        if self.stopped() or not self.capturable():
            return False
        if self._bg_left_held:
            return True
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return False
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return False
        cx = width // 2
        cy = height // 2
        lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
        if not self.user32.PostMessageW(self.hwnd, _WM_MOUSEMOVE, 0, lparam):
            return False
        if not self.user32.PostMessageW(self.hwnd, _WM_LBUTTONDOWN, _MK_LBUTTON, lparam):
            return False
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        return True

    def _post_bg_left_up(self, lparam: int) -> bool:
        """Post `WM_LBUTTONUP` with one retry; retain pending held state if both attempts fail."""
        if not self.user32.IsWindow(self.hwnd):
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if not posted:
            posted = bool(self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam))
        if posted:
            self._bg_left_held = False
            self._bg_left_lparam = 0
            return True
        self._bg_left_held = True
        self._bg_left_lparam = lparam
        _LOGGER.warning(
            "Background PostMessageW WM_LBUTTONUP failed (hwnd=%s, lparam=0x%x); keeping held state for retry.",
            self.hwnd,
            lparam,
        )
        return False

    def bg_left_up(self) -> bool:
        """Release any background Left Mouse hold posted by `bg_left_down`."""
        if not self._bg_left_held:
            return True
        return self._post_bg_left_up(self._bg_left_lparam)

    def release_key(self, key, *, strict: bool = False):
        if key not in self.held:
            return
        try:
            if self.poll_input_focus():
                try:
                    released = self.controller.post_key_up(key).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_key_up(key)
            else:
                self.force_key_up(key)
        finally:
            self.held.discard(key)

    def release_mouse(self, button):
        if button not in self.buttons:
            return
        try:
            if self.poll_input_focus():
                try:
                    released = self.controller.post_touch_up(button).wait().succeeded
                except (OSError, RuntimeError, ValueError):
                    released = False
                if not released:
                    self.force_mouse_up(button)
            else:
                self.force_release_mouse(button)
        finally:
            self.buttons.discard(button)

    def force_release_mouse(self, button: int = 0) -> None:
        """Release a mouse button without refocusing the game window, also clearing game-side LMB state."""
        self.force_mouse_up(button)
        # SendInput only delivers WM_LBUTTONUP to the currently focused window;
        # post WM_LBUTTONUP directly to the backgrounded game HWND as well so
        # switching windows to stop an aiming/reeling/dragging task cannot leave LMB stuck.
        if button == 0 and self.user32.IsWindow(self.hwnd):
            lparam = self._bg_left_lparam
            if not lparam:
                rect = wintypes.RECT()
                if self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
                    cx = max(1, (rect.right - rect.left) // 2)
                    cy = max(1, (rect.bottom - rect.top) // 2)
                    lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
            self.user32.PostMessageW(self.hwnd, _WM_LBUTTONUP, 0, lparam)

    def force_key_up(self, key):
        # Cleanup only: do not require a working Agent channel or refocus.
        extended = key in {33, 34, 35, 36, 37, 38, 39, 40, 45, 46, 163, 165}
        self.user32.keybd_event(key, 0, 0x0002 | (0x0001 if extended else 0), 0)

    def force_mouse_up(self, button):
        self.user32.mouse_event({0: 0x0004, 1: 0x0010, 2: 0x0040, 3: 0x0100, 4: 0x0100}[button],
                                0, 0, button-2 if button >= 3 else 0, 0)

    def mouse_down(self, button=0, *, verify_position: Callable[[], None] | None = None):
        if button not in (0, 1, 2, 3, 4):
            raise NavigationError("鼠标按键未登记。")
        self.check()
        # Obsyc Seize touch_down relocates the cursor before pressing. Scene
        # buttons must only press, otherwise that warp can turn the camera.
        # Only recenter when the OS cursor has escaped the game's safe client bounds
        # (e.g. over the taskbar or another window), otherwise pressing would steal focus.
        if not self._ensure_cursor_in_bounds():
            raise NavigationError("游戏窗口当前无安全可点击区域，已取消鼠标按下以防误触外部窗口。")
        if verify_position is not None:
            verify_position()
        self.check_continuous_focus()
        self.buttons.add(button)
        flags = {0: 0x0002, 1: 0x0008, 2: 0x0020, 3: 0x0080, 4: 0x0080}[button]
        if not send_mouse(self.user32, flags, data=button-2 if button >= 3 else 0):
            self.buttons.discard(button)
            raise NavigationError("鼠标动作输入失败。")

    def wheel_tick(self, delta: int) -> bool:
        """Send only MOUSEEVENTF_WHEEL so the pointer stays over the hovered map."""
        return self.poll_input_focus() and send_mouse(self.user32, 0x0800, data=delta)

    def _relative_move_fallback(self, dx: int, dy: int) -> bool:
        return send_mouse(self.user32, 0x0001, dx=dx, dy=dy)


_HUMANIZE_ENV_VAR = "OBSYC_HUMANIZE_MOUSE"
_DEFAULT_MOUSE_MOTION_SPEED = "instant"

# Named motion presets driven by the `MouseMotionSpeed` global option
# (options/Runtime.json -> Obsyc_MouseMotion, read live via
# `ForegroundSession.mouse_motion_speed`). `None` means "no sub-stepping at
# all" -- the exact single-shot behavior this project shipped with before
# humanized motion existed, i.e. the speed a user picks "Instant" for.
class _MotionProfile(TypedDict):
    min_dist: float
    max_steps: int
    step_span: float
    interval: float
    jitter: float
    pixel_jitter: int


_MOUSE_MOTION_PRESETS: dict[str, _MotionProfile | None] = {
    "instant": None,
    "brisk": {
        "min_dist": 9.0, "max_steps": 10, "step_span": 24.0,
        "interval": 0.006, "jitter": 0.003, "pixel_jitter": 1,
    },
    "natural": {
        "min_dist": 9.0, "max_steps": 16, "step_span": 16.0,
        "interval": 0.009, "jitter": 0.004, "pixel_jitter": 1,
    },
    "relaxed": {
        "min_dist": 7.0, "max_steps": 22, "step_span": 11.0,
        "interval": 0.013, "jitter": 0.006, "pixel_jitter": 1,
    },
}
# "0"/"1" kept for backwards compatibility with the original on/off env toggle.
_ENV_SPEED_ALIASES = {"0": "instant", "1": "natural"}


def _ease_in_out(u: float) -> float:
    """Smoothstep: zero velocity at both ends, like a hand accelerating into and settling out of a motion."""
    return u * u * (3.0 - 2.0 * u)


def _resolve_motion_profile(explicit: bool | str | None, session: object | None) -> _MotionProfile | None:
    """Resolve the active named speed to its step-profile (or None for "instant"/no sub-stepping).

    Precedence: an explicit per-call override (bool or preset name) > the
    `OBSYC_HUMANIZE_MOUSE` env var (debug/test escape hatch) > the
    `MouseMotionSpeed` global-option value cached on the active session > "instant" (off).
    """
    if isinstance(explicit, bool):
        speed = "natural" if explicit else "instant"
    elif isinstance(explicit, str):
        speed = explicit.strip().lower()
    else:
        raw = os.environ.get(_HUMANIZE_ENV_VAR)
        env_speed = _ENV_SPEED_ALIASES.get(raw, raw.strip().lower() if raw else None) if raw is not None else None
        if env_speed is not None:
            speed = env_speed
        elif session is not None:
            speed = str(getattr(session, "mouse_motion_speed", _DEFAULT_MOUSE_MOTION_SPEED))
        else:
            speed = _DEFAULT_MOUSE_MOTION_SPEED
    return _MOUSE_MOTION_PRESETS.get(speed, _MOUSE_MOTION_PRESETS[_DEFAULT_MOUSE_MOTION_SPEED])


def _humanized_motion_steps(dx: int, dy: int, profile: _MotionProfile) -> Generator[tuple[int, int, float]]:
    """Split one requested relative-move delta into an eased burst of smaller sub-moves.

    Sub-step sums always reconcile to exactly (dx, dy) on the final step regardless of
    rounding/jitter drift, so callers' closed-loop math (which assumes the full delta lands)
    is unaffected -- only the path/timing used to get there changes.
    """
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < profile["min_dist"]:
        yield dx, dy, 0.0
        return
    steps = max(3, min(profile["max_steps"], round(dist / profile["step_span"])))
    pixel_jitter = profile["pixel_jitter"]
    interval, jitter = profile["interval"], profile["jitter"]
    sent_x = sent_y = 0
    for i in range(1, steps + 1):
        if i == steps:
            step_dx = dx - sent_x
            step_dy = dy - sent_y
        else:
            u = i / steps
            frac = _ease_in_out(u)
            step_dx = round(dx * frac) - sent_x
            step_dy = round(dy * frac) - sent_y
            if pixel_jitter and abs(step_dx) >= 2:
                step_dx += random.choice((-pixel_jitter, 0, 0, pixel_jitter))
            if pixel_jitter and abs(step_dy) >= 2:
                step_dy += random.choice((-pixel_jitter, 0, 0, pixel_jitter))
        sent_x += step_dx
        sent_y += step_dy
        delay = 0.0
        if i < steps:
            delay = max(0.0, interval + random.uniform(-jitter, jitter))
        yield int(step_dx), int(step_dy), delay


def _send_relative_move_once(controller: ControllerProtocol, adapter: ForegroundInput, dx: int, dy: int) -> bool:
    """Send one physical relative-move delta, confining the OS cursor only for this single call."""
    if dx == 0 and dy == 0:
        return True
    with adapter._confined_cursor_to_game(dx=dx, dy=dy):
        adapter.check_continuous_focus()
        if controller.post_relative_move(dx, dy).wait().succeeded:
            return True
        if not adapter.poll_input_focus():
            return False
        return adapter._relative_move_fallback(dx, dy)


_ControllerT = TypeVar("_ControllerT")


def adapt_controller(controller: _ControllerT) -> _ControllerT:
    """Keep native adaptation at the boundary; ADB/custom controllers pass through."""
    import sys
    if sys.platform == "darwin":
        from obsyc.agent.mac.controller import MacController
        if isinstance(controller, MacController):
            return controller
        info = getattr(controller, "info", None)
        if is_macos_controller_info(info):
            return cast(_ControllerT, MacController(controller))
    return controller


def create_foreground_input(
    controller: ControllerProtocol,
    stopped: Callable[[], bool],
    ready: Callable[[], bool] = lambda: True,
    bindings: GameKeys | None = None,
) -> ForegroundInput:
    controller = adapt_controller(controller)
    from obsyc.agent.mac.controller import MacController
    if isinstance(controller, MacController):
        from obsyc.agent.mac.input import MacForegroundInput
        return MacForegroundInput(controller, stopped, ready, bindings)
    return ForegroundInput(controller, stopped, ready, bindings)


def relative_camera(controller: ControllerProtocol, dx: int, dy: int, *, humanize: bool | str | None = None) -> bool:
    """Prefer native Obsyc relative motion; bounded fallback for older Seize builds.

    This is part of the application, not a computer-use testing workaround.
    No background or arbitrary-window injection is supported.

    By default (`humanize=None`), the active `MouseMotionSpeed` setting (see
    options/Runtime.json; off/"Instant" unless the user opts in) decides pacing:
    when enabled, moves larger than a few pixels are delivered as a short eased
    burst of smaller sub-moves with timing/magnitude jitter instead of one single
    teleport-like delta, so camera turns and aim corrections read as continuous
    motion rather than discrete mechanical ticks. "Instant" (the default, or
    passing `humanize=False`) keeps the original single-shot behavior and speed.
    """
    if (type(dx) is not int or type(dy) is not int
            or abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > 300):
        return False
    controller = adapt_controller(controller)
    from obsyc.agent.task_control import active_session
    session = active_session()
    stopped = session.stopped if session is not None else getattr(controller, "stopped", lambda: False)
    adapter = create_foreground_input(controller, stopped)
    if session is not None:
        adapter.check()
    if not adapter.poll_input_focus():
        return False
    profile = _resolve_motion_profile(humanize, session)
    if profile is None:
        return _send_relative_move_once(controller, adapter, dx, dy)
    generation = session.generation if session is not None else None
    for step_dx, step_dy, delay_s in _humanized_motion_steps(dx, dy, profile):
        if session is not None:
            adapter.check()
            if session.generation != generation:
                # A pause/focus-lost recovery cycle landed mid-gesture: the precomputed
                # sub-steps no longer reflect a continuous motion, so stop rather than
                # dump the remaining stale delta onto whatever the camera is now at.
                return False
        if not adapter.poll_input_focus():
            return False
        if not _send_relative_move_once(controller, adapter, step_dx, step_dy):
            return False
        if delay_s > 0:
            time.sleep(delay_s)
    return True


_DEFAULT_CAPTURE_BOUNDS = (1279, 719)


def _positive_int_dim(value: object) -> int | None:
    if type(value) is int:
        return value if value > 0 else None
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        iv = int(value)
        return iv if iv > 0 else None
    return None


def _bounds_from_size(size: object) -> tuple[int, int] | None:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        return None
    fw = _positive_int_dim(size[0])
    fh = _positive_int_dim(size[1])
    if fw is None or fh is None:
        return None
    return (max(1, fw) - 1, max(1, fh) - 1)


def _resolve_capture_bounds(
    controller: ControllerProtocol,
    frame_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Return inclusive `(max_x, max_y)` bounds in the controller's capture coordinate space."""
    bounds = _bounds_from_size(frame_size)
    if bounds is not None:
        return bounds

    try:
        ctrl_size = getattr(controller, "frame_size", None)
    except Exception:
        ctrl_size = None
    bounds = _bounds_from_size(ctrl_size)
    if bounds is not None:
        return bounds

    try:
        cached = getattr(controller, "cached_image", None)
    except Exception:
        cached = None
    shape = getattr(cached, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 2:
        fh = _positive_int_dim(shape[0])
        fw = _positive_int_dim(shape[1])
        if fw is not None and fh is not None:
            return (max(1, fw) - 1, max(1, fh) - 1)

    return _DEFAULT_CAPTURE_BOUNDS


def swipe_controller(
    controller: ControllerProtocol,
    begin: tuple[int, int],
    end: tuple[int, int],
    *,
    duration_ms: int = 160,
    end_hold_ms: int = 0,
    contact: int = 0,
    frame_size: tuple[int, int] | None = None,
    stopped: Callable[[], bool] | None = None,
    ready: Callable[[], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], object] | None = None,
    release_fallback: Callable[[], object] | None = None,
) -> bool:
    """Perform a foreground swipe; when `end_hold_ms > 0`, use fast ease-out drag + hold to cancel ScrollRect inertia."""
    is_stopped = stopped or (lambda: False)
    is_ready = ready or (lambda: True)
    now = now_fn or wall_time.monotonic
    slp = sleep_fn or wall_time.sleep

    if is_stopped() or not is_ready():
        return False

    max_x, max_y = _resolve_capture_bounds(controller, frame_size)
    sx1 = max(0, min(max_x, int(begin[0])))
    sy1 = max(0, min(max_y, int(begin[1])))
    sx2 = max(0, min(max_x, int(end[0])))
    sy2 = max(0, min(max_y, int(end[1])))
    dur_ms = max(80, min(1500, int(duration_ms or 160)))
    hold_ms = max(0, min(1000, int(end_hold_ms or 0)))

    if hold_ms <= 0:
        return bool(controller.post_swipe(sx1, sy1, sx2, sy2, max(100, dur_ms), contact=contact).wait().succeeded)

    # Hover start point first so Unity EventSystem updates pointer position before LMB down.
    if not controller.post_touch_move(sx1, sy1, contact).wait().succeeded:
        return False
    if slp(0.015) is False or is_stopped() or not is_ready():
        return False

    down_attempted = False
    pressed = False
    try:
        down_attempted = True
        # Keep down_attempted=True even if wait().succeeded is False so finally idempotently releases LMB.
        if not controller.post_touch_down(sx1, sy1, contact).wait().succeeded:
            return False
        pressed = True
        if slp(0.015) is False or is_stopped() or not is_ready():
            return False

        start_x, start_y = sx1, sy1
        dist = ((sx2 - sx1) ** 2 + (sy2 - sy1) ** 2) ** 0.5
        if dist >= 40.0:
            # Prime drag just past Unity's pixelDragThreshold so OnBeginDrag anchors near start
            # instead of absorbing the first high-speed ease-out step.
            prime_frac = min(14.0, dist * 0.10) / dist
            start_x = round(sx1 + (sx2 - sx1) * prime_frac)
            start_y = round(sy1 + (sy2 - sy1) * prime_frac)
            if not controller.post_touch_move(start_x, start_y, contact).wait().succeeded:
                return False
            if slp(0.014) is False or is_stopped() or not is_ready():
                return False

        duration_s = dur_ms / 1000.0
        step_interval = 0.014
        t0 = now()
        last_pt = (start_x, start_y)
        while True:
            if is_stopped() or not is_ready():
                return False
            elapsed = now() - t0
            if elapsed <= 0.0:
                if slp(min(step_interval, duration_s)) is False:
                    return False
                continue
            u = min(1.0, elapsed / duration_s)
            ratio = 1.0 - (1.0 - u) ** 3
            nx = round(start_x + (sx2 - start_x) * ratio)
            ny = round(start_y + (sy2 - start_y) * ratio)
            if (nx, ny) != last_pt or u >= 1.0:
                if not controller.post_touch_move(nx, ny, contact).wait().succeeded:
                    return False
                last_pt = (nx, ny)
            if u >= 1.0:
                break
            remaining = duration_s - (now() - t0)
            if remaining > 0.0:
                if slp(min(step_interval, remaining)) is False:
                    return False

        if last_pt != (sx2, sy2):
            if not controller.post_touch_move(sx2, sy2, contact).wait().succeeded:
                return False

        # Hold stationary at destination while LMB stays pressed so Unity ScrollRect decays
        # m_Velocity toward zero before OnEndDrag (preventing post-release inertial coasting).
        hold_deadline = now() + (hold_ms / 1000.0)
        while True:
            if is_stopped() or not is_ready():
                return False
            remaining = hold_deadline - now()
            if remaining <= 0.0:
                break
            if slp(min(0.025, remaining)) is False:
                return False

        return not is_stopped() and bool(is_ready())
    finally:
        if pressed or down_attempted:
            still_ready = bool(is_ready())
            released = False
            if still_ready:
                try:
                    released = bool(controller.post_touch_up(contact).wait().succeeded)
                except (OSError, RuntimeError, ValueError):
                    released = False
            if not released and release_fallback is not None:
                release_fallback()
            elif not released and not still_ready:
                try:
                    controller.post_touch_up(contact).wait()
                except (OSError, RuntimeError, ValueError):
                    pass


def scroll_controller(
    controller: ControllerProtocol,
    x: int,
    y: int,
    dx: int = 0,
    dy: int = -120,
    *,
    steps: int = 1,
    step_interval: float = 0.025,
    frame_size: tuple[int, int] | None = None,
    stopped: Callable[[], bool] | None = None,
    ready: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], object] | None = None,
) -> bool:
    """Hover `(x, y)` inside the target scroll viewport and send foreground mouse-wheel ticks (zero inertia)."""
    is_stopped = stopped or (lambda: False)
    is_ready = ready or (lambda: True)
    slp = sleep_fn or wall_time.sleep

    if is_stopped() or not is_ready():
        return False

    max_x, max_y = _resolve_capture_bounds(controller, frame_size)
    sx = max(0, min(max_x, int(x)))
    sy = max(0, min(max_y, int(y)))
    if not controller.post_touch_move(sx, sy).wait().succeeded:
        return False
    # Give Unity EventSystem ~2 frames to update pointer hover over the scrollable viewport.
    if slp(0.03) is False or is_stopped() or not is_ready():
        return False

    repeat = max(1, min(12, int(steps or 1)))
    gap = max(0.0, min(0.2, float(step_interval)))
    scroll_dx = int(dx)
    scroll_dy = int(dy)
    for idx in range(repeat):
        if is_stopped() or not is_ready():
            return False
        if not controller.post_scroll(scroll_dx, scroll_dy).wait().succeeded:
            return False
        if idx + 1 < repeat and gap > 0.0:
            if slp(gap) is False:
                return False

    return not is_stopped() and bool(is_ready())



