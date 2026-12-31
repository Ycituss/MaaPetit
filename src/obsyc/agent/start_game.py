"""Prepare the official launcher and game before submitting the daily queue."""
from __future__ import annotations

from obsyc.agent.runtime_paths import data_directory

import configparser
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from threading import Timer


from obsyc.agent.file_io import write_json
from obsyc.paths import app_root

ROOT = app_root()
REPORT = data_directory(ROOT) / "logs/startup" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-launch.json")

PROGRAMS = ("PetitPlanet.exe",)
GAME_CLASSES = ("UnityWndClass", "UnrealWindow")
GAME_TITLE_PATTERN = re.compile(r"\s*(Petit\s*Planet|星布谷地)\s*")
LAUNCHER_EXECUTABLES = {"hyp.exe", "launcher.exe"}
HYP_GAME_BIZ = "hyg_cn"
HYP_REGISTRY = r"Software\miHoYo\HYP"


def save_record(record):
    try:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        write_json(REPORT, record)
    except (OSError, ValueError):
        pass


@contextmanager
def startup_step(record, stage):
    """Bound native initialization, including cleanup that can block on a stuck job."""
    record.update(success=False, stage=stage)
    save_record(record)

    def timed_out():
        record.update(success=False, reason=f"启动初始化超时（{stage}），本轮停止。")
        save_record(record)
        # This is the owned prerequisite process, with no daily tasks queued.
        # Native destructors can block on the same job; leave the game untouched.
        os._exit(1)

    timer = Timer(30, timed_out)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def focus_window(hwnd, *, sleep=time.sleep):
    """Activate once at startup, then verify without repeatedly stealing focus."""
    if sys.platform == "darwin":
        from obsyc.agent.mac.window import focus_window as mac_focus
        return mac_focus(hwnd)
    if os.name != "nt":
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    if not user32.IsWindow(hwnd):
        return False
    if user32.GetForegroundWindow() == hwnd and not user32.IsIconic(hwnd):
        return True

    current_thread = kernel32.GetCurrentThreadId()
    foreground_thread = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
    target_thread = user32.GetWindowThreadProcessId(hwnd, None)
    attached = []
    try:
        # The helper is launched in the background. Share the foreground input
        # queue during activation so Windows can grant it foreground access.
        for thread in dict.fromkeys((foreground_thread, target_thread)):
            if thread and thread != current_thread and user32.AttachThreadInput(current_thread, thread, True):
                attached.append(thread)
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE; preserve maximized windows.
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        for thread in reversed(attached):
            user32.AttachThreadInput(current_thread, thread, False)

    deadline, stable_since = time.monotonic()+3, None
    while time.monotonic() < deadline:
        if not user32.IsWindow(hwnd):
            return False
        now = time.monotonic()
        if user32.GetForegroundWindow() == hwnd and not user32.IsIconic(hwnd):
            stable_since = now if stable_since is None else stable_since
            if now-stable_since >= .15:
                return True
        else:
            stable_since = None
        sleep(.05)
    return False


def game_window():
    if sys.platform == "darwin":
        from obsyc.agent.mac.host import active
        return active().game_window()
    if os.name != "nt":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    prev_dpi = None
    try:
        user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
        prev_dpi = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        prev_dpi = None
    found = []

    @callback_type
    def visit(hwnd, _):
        title = ctypes.create_unicode_buffer(257)
        class_name = ctypes.create_unicode_buffer(257)
        if (user32.IsWindowVisible(hwnd)
                and user32.GetClassNameW(hwnd, class_name, len(class_name))
                and class_name.value in GAME_CLASSES
                and user32.GetWindowTextW(hwnd, title, len(title))
                and GAME_TITLE_PATTERN.fullmatch(title.value)):
            rect = wintypes.RECT()
            if user32.IsIconic(hwnd):
                # Minimized game windows may report an empty client area.
                found.append((int(hwnd), class_name.value))
            elif user32.GetClientRect(hwnd, ctypes.byref(rect)):
                width, height = rect.right-rect.left, rect.bottom-rect.top
                if width >= 640 and height >= 360:
                    found.append((int(hwnd), class_name.value))
        return True

    try:
        if not user32.EnumWindows(visit, 0):
            raise OSError("无法枚举游戏窗口。")
    finally:
        if prev_dpi:
            try:
                user32.SetThreadDpiAwarenessContext(prev_dpi)
            except Exception:
                pass
    return found[0] if found else None


def _read_registry_folder(subkey, name):
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            raw, kind = winreg.QueryValueEx(key, name)
        if not isinstance(raw, str) or "\0" in raw:
            return None
        if kind == winreg.REG_EXPAND_SZ:
            raw = winreg.ExpandEnvironmentStrings(raw)
    except OSError:
        return None
    folder = Path(raw.strip().strip('"'))
    return folder if folder.is_absolute() and folder != folder.parent else None


def _hyp_registry_keys():
    import winreg

    # Keep the original key available even if enumeration is denied.
    keys = {"1_1"}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, HYP_REGISTRY) as root:
            for index in range(winreg.QueryInfoKey(root)[0]):
                try:
                    keys.add(winreg.EnumKey(root, index))
                except OSError:
                    continue
    except OSError:
        pass
    # Stable tie-break only. The key names need not represent version numbers.
    return sorted(keys, key=lambda name: (name != "1_1", name))


def _nearby_launchers(folder):
    # Support <launcher>/games/PetitPlanet Game without climbing to the drive root.
    for base in (folder, folder.parent, folder.parent.parent):
        if base != base.parent:
            yield base / "launcher.exe"


def _windows_launcher_candidates():
    incomplete = []
    unassociated = []
    installed_games = []
    incomplete_games = []
    for key in _hyp_registry_keys():
        subkey = rf"{HYP_REGISTRY}\{key}"
        install = _read_registry_folder(subkey, "InstallPath")
        game = _read_registry_folder(rf"{subkey}\{HYP_GAME_BIZ}", "GameInstallPath")
        try:
            if game and game.is_dir():
                if any((game / name).is_file() for name in PROGRAMS):
                    installed_games.append(game)
                    if install:
                        yield install / "launcher.exe"
                else:
                    incomplete_games.append(game)
                    if install:
                        incomplete.append(install / "launcher.exe")
                continue
        except OSError:
            pass
        if install:
            unassociated.append(install / "launcher.exe")

    # A game library can contain unrelated launchers. Exhaust explicit paths first.
    yield from incomplete
    yield from unassociated
    for game in installed_games + incomplete_games:
        yield from _nearby_launchers(game)
    legacy = _read_registry_folder(r"Software\PetitPlanet Launcher", "")
    if legacy:
        yield from _nearby_launchers(legacy)


def resolve_program(value):
    """Accept the official miHoYo Launcher (HoYoPlay), or locate it from PetitPlanet.exe."""
    if sys.platform == "darwin":
        from obsyc.agent.mac.host import active
        return active().resolve_program(value)
    if value:
        path = Path(os.path.expandvars(value.strip().strip('"'))).expanduser()
        if path.is_file():
            if path.name.lower() in LAUNCHER_EXECUTABLES:
                return path.resolve()
            if path.name.lower() in {name.lower() for name in PROGRAMS}:
                for folder in path.resolve().parents:
                    candidate = folder / "launcher.exe"
                    if candidate.is_file():
                        return candidate
        raise ValueError("请选择米哈游官方启动器 launcher.exe（或游戏目录内的 PetitPlanet.exe）。")
    seen = set()
    for candidate in _windows_launcher_candidates():
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    config_path = Path(os.environ.get("LOCALAPPDATA", "")) / "PetitPlanet Launcher/config.ini"
    config = configparser.ConfigParser(interpolation=None)
    if config_path.is_file():
        config.read(config_path, encoding="utf-8-sig")
        directory = config.get("Download", "gameDir", fallback="").strip().strip('"')
        if directory:
            folder = Path(directory)
            for base in (folder, folder.parent):
                if base == base.parent:
                    continue
                candidate = base / "launcher.exe"
                if candidate.is_file():
                    return candidate.resolve()
    raise ValueError("未找到米哈游官方启动器，请在启动游戏任务中选择 launcher.exe。")


class LauncherWindows:
    def __init__(self, folder):
        self.folder = folder.resolve()
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        self.user32.EnumWindows.argtypes = [self.callback_type, wintypes.LPARAM]
        self.user32.EnumWindows.restype = wintypes.BOOL
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClientRect.restype = wintypes.BOOL
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self.user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        self.user32.SetForegroundWindow.restype = wintypes.BOOL
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.IsIconic.restype = wintypes.BOOL
        self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel32.OpenProcess.restype = wintypes.HANDLE
        self.kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.CloseHandle.restype = wintypes.BOOL

    def find(self):
        found = []

        @self.callback_type
        def visit(hwnd, _):
            rect = wintypes.RECT()
            if not (self.user32.IsWindowVisible(hwnd) and self.user32.GetClientRect(hwnd, ctypes.byref(rect))):
                return True
            width, height = rect.right-rect.left, rect.bottom-rect.top
            if width < 640 or height < 360:
                return True
            pid = wintypes.DWORD()
            self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            process = self.kernel32.OpenProcess(0x1000, False, pid.value)
            if process:
                try:
                    name, length = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
                    if self.kernel32.QueryFullProcessImageNameW(process, 0, name, ctypes.byref(length)):
                        path = Path(name.value)
                        if (path.name.lower() in LAUNCHER_EXECUTABLES
                                and path.is_relative_to(self.folder)):
                            found.append((width*height, int(hwnd)))
                finally:
                    self.kernel32.CloseHandle(process)
            return True

        if not self.user32.EnumWindows(visit, 0):
            raise OSError("无法查找官方启动器窗口。")
        return max(found)[1] if found else None

    def foreground(self, hwnd):
        return self.user32.GetForegroundWindow() == hwnd and not self.user32.IsIconic(hwnd)

    def focus(self, hwnd):
        if not focus_window(hwnd):
            raise RuntimeError("未能自动将官方启动器切到前台，请检查窗口状态和权限后重试。")


class LauncherRuntime:
    """A separate Obsyc session because the game controller does not exist yet."""

    def __init__(self, windows, hwnd):
        from obsyc.controller import Win32Controller
        from obsyc.define import ObsycWin32InputMethodEnum, ObsycWin32ScreencapMethodEnum
        from obsyc.resource import Resource
        from obsyc.tasker import Tasker
        self.windows, self.hwnd = windows, hwnd
        self.image = None
        self.resource = Resource()
        # DirectML OCR can initialize in a corrupted state during launcher startup and
        # emit "_ _" for every detected box; CPU inference is fast and deterministic.
        self.resource.use_cpu()
        if not self.resource.post_bundle(ROOT / "resource").wait().succeeded:
            raise RuntimeError("无法加载启动器识别所需的项目资源。")
        if sys.platform == "darwin":
            from obsyc.controller import MacOSController
            controller = MacOSController(hwnd)
        else:
            controller = Win32Controller(
                hwnd, ObsycWin32ScreencapMethodEnum.PrintWindow,
                ObsycWin32InputMethodEnum.Seize, ObsycWin32InputMethodEnum.Seize)
        controller.set_screenshot_target_long_side(1280)
        if not controller.post_connection().wait().succeeded:
            raise RuntimeError("无法连接官方启动器窗口。")
        self.tasker = Tasker()
        if not self.tasker.bind(self.resource, controller):
            raise RuntimeError("无法建立官方启动器识别会话。")
        from obsyc.agent.navigation.controller import adapt_controller
        self.controller = adapt_controller(controller)

    def button(self):
        from obsyc.define import OCRResult
        from obsyc.pipeline import JOCR, JRecognitionType
        if not self.windows.foreground(self.hwnd):
            return None
        captured = self.controller.post_screencap().wait()
        if not captured.succeeded:
            return None
        self.image = self.controller.cached_image
        if self.image is None or not self.windows.foreground(self.hwnd):
            return None
        height, width = self.image.shape[:2]
        # Only the lower-right game button area, excluding top-bar launcher updates.
        roi = (width//2, height*3//4, width-width//2, height-height*3//4)
        job = self.tasker.post_recognition(JRecognitionType.OCR, JOCR(
            roi=roi, expected=[r"^\s*(启动(游戏)?|啟動(遊戲)?|开始游戏|開始遊戲|更新(游戏)?|游戏更新|更新遊戲|遊戲更新|运行中|運行中|執行中|[Ss][Tt][Aa][Rr][Tt]( [Gg][Aa][Mm][Ee])?|[Uu][Pp][Dd][Aa][Tt][Ee]( [Gg][Aa][Mm][Ee])?|[Rr][Uu][Nn][Nn][Ii][Nn][Gg])\s*$"],
            threshold=.6), self.image)
        detail = job.wait().get()
        if not detail or not detail.nodes:
            return None
        recognition = detail.nodes[-1].recognition
        if not recognition or not recognition.hit or not isinstance(recognition.best_result, OCRResult):
            return None
        text = re.sub(r"\s+", "", recognition.best_result.text).lower()
        state = ("update" if "更新" in text or "update" in text
                 else "running" if "运行" in text or "運行" in text or "執行" in text or "running" in text
                 else "start")
        return state, recognition.box

    def action(self, state, box):
        from obsyc.pipeline import JActionType, JClick
        if not box or not self.windows.foreground(self.hwnd):
            return False
        point = (box[0]+box[2]//2, box[1]+box[3]//2, 1, 1)
        # Use a window-bound Obsyc click, and guard focus again after mouse movement.
        if not self.controller.post_touch_move(point[0], point[1]).wait().succeeded:
            return False
        time.sleep(.2)
        if not self.windows.foreground(self.hwnd):
            return False
        current = self.button()
        if not current or current[0] != state or not current[1]:
            return False
        box = current[1]
        point = (box[0]+box[2]//2, box[1]+box[3]//2, 1, 1)
        if not self.windows.foreground(self.hwnd):
            return False
        if sys.platform == "darwin":
            return self.controller.post_click(point[0], point[1]).wait().succeeded
        return self.tasker.post_action(JActionType.Click, JClick(target=point)).wait().succeeded


def _wait_direct_launch(host, program, timeout, record):
    host.launch_game(program)
    record["stage"] = "wait_game"
    save_record(record)
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        found_game = game_window()
        if found_game:
            game_hwnd, game_class = found_game
            record.update(success=True, stage="game_window",
                          game_hwnd=game_hwnd, game_class=game_class,
                          remaining_seconds=max(0, deadline - time.monotonic()))
            save_record(record)
            return
        time.sleep(.5)
    raise RuntimeError(f"等待 {host.name} 启动游戏超时，请检查启动器状态；记录见 logs/startup。")


def _configure_obsycfw_dir() -> Path | None:
    """Use packaged `obsycfw` when present; otherwise let `obsyc` load its wheel `bin`."""
    env_dir = os.environ.get("OBSYCFW_BINARY_PATH")
    if env_dir:
        path = Path(env_dir)
        if path.is_dir():
            return path
        # obsyc reads this variable at import time, even when the directory is gone.
        del os.environ["OBSYCFW_BINARY_PATH"]
    for candidate in (ROOT / "obsycfw", Path.cwd() / "obsycfw"):
        if candidate.is_dir():
            os.environ["OBSYCFW_BINARY_PATH"] = str(candidate)
            return candidate
    return None


def _is_launcher_executable(program) -> bool:
    if not program:
        return False
    return Path(program).name.lower() in LAUNCHER_EXECUTABLES


def _launch_windows_program(program: Path | str, *, existing_launcher: bool, timeout: float) -> None:
    program_path = Path(program)
    is_launcher = _is_launcher_executable(program_path)
    if existing_launcher and not is_launcher:
        return
    command = [str(program_path), f"--game={HYP_GAME_BIZ}"] if is_launcher else [str(program_path)]
    try:
        proc = subprocess.Popen(command, cwd=str(program_path.parent))
    except OSError as error:
        if existing_launcher:
            raise RuntimeError(f"切换官方启动器至星布谷地页面失败：{error}") from error
        raise
    if existing_launcher:
        # HoYoPlay is single-instance: re-invoking with --game=hyg_cn forwards the
        # game selection to the running launcher and exits once the handoff completes.
        switch_started = time.monotonic()
        wait_limit = min(3.0, max(0.5, float(timeout)))
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=wait_limit)
            except subprocess.TimeoutExpired:
                pass
        remaining_after_wait = float(timeout) - (time.monotonic() - switch_started)
        settle = min(1.0, max(0.0, remaining_after_wait))
        if settle > 0:
            time.sleep(settle)


def launch_game(program, timeout, record):
    if sys.platform == "darwin":
        from obsyc.agent.mac.host import active
        host = active()
        if not host.supports_launcher_ui:
            _wait_direct_launch(host, program, timeout, record)
            return
    obsycfw_dir = _configure_obsycfw_dir()
    from obsyc.library import Library
    from obsyc.tasker import Tasker
    if obsycfw_dir is not None:
        Library.open(obsycfw_dir)
    Tasker.set_log_dir(str(data_directory(ROOT) / "logs/startup/framework"))
    Tasker.set_save_on_error(False)
    if sys.platform == "darwin":
        from obsyc.agent.mac.host import active
        windows = active().launcher_windows()
    else:
        windows = LauncherWindows(Path(program).parent)
    clicks = {"start": 0, "update": 0}
    found_game = game_window()
    if found_game:
        game_hwnd, game_class = found_game
        record.update(success=True, stage="game_window", clicks=clicks,
                      game_hwnd=game_hwnd, game_class=game_class,
                      remaining_seconds=max(0, float(timeout)))
        save_record(record)
        return
    hwnd = windows.find()
    remaining = float(timeout)
    last_tick = time.monotonic()
    if sys.platform == "darwin":
        if not hwnd:
            active().launch_game(program)
    elif not hwnd or _is_launcher_executable(program):
        switched = bool(hwnd)
        if switched:
            record["stage"] = "switch_launcher"
            record["launcher_switched"] = True
            save_record(record)
        _launch_windows_program(program, existing_launcher=switched, timeout=remaining)
        if switched:
            now = time.monotonic()
            remaining = max(0.0, remaining - (now - last_tick))
            last_tick = now
    record["stage"] = "wait_launcher"
    save_record(record)
    runtime = None
    last_click = {"start": -float("inf"), "update": -float("inf")}
    paused = False
    while remaining > 0:
        found_game = game_window()
        if found_game:
            game_hwnd, game_class = found_game
            record.update(success=True, stage="game_window", clicks=clicks,
                          game_hwnd=game_hwnd, game_class=game_class,
                          remaining_seconds=max(0, remaining))
            save_record(record)
            return
        hwnd = windows.find()
        if hwnd and (runtime is None or runtime.hwnd != hwnd):
            windows.focus(hwnd)
            with startup_step(record, "connect_launcher"):
                runtime = LauncherRuntime(windows, hwnd)
            record["stage"] = "launcher_button"
            save_record(record)
        now = time.monotonic()
        foreground = bool(hwnd and windows.foreground(hwnd))
        # Do not consume the active timeout or click when the user switches windows.
        if not paused and (not hwnd or foreground):
            remaining -= now-last_tick
        last_tick, paused = now, bool(hwnd and not foreground)
        if runtime and hwnd and foreground:
            button = runtime.button()
            if button:
                state, box = button
                record["button"] = state
                record["stage"] = "updating" if state == "update" else "wait_game"
                # Update/start clicks are debounced; progress/running text is never clicked.
                if state != "running" and now-last_click[state] >= 10:
                    if clicks[state] < 3 and runtime.action(state, box):
                        clicks[state] += 1
                        last_click[state] = now
        time.sleep(.5)
    record["clicks"] = clicks
    if runtime and runtime.image is not None:
        from obsyc.agent.diagnostics import save_image
        folder = data_directory(ROOT) / "logs/startup"
        folder.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-launcher.png"
        save_image(folder / name, runtime.image, full_frame=False)
        record["screenshot"] = "logs/startup/"+name
    raise RuntimeError("等待官方启动器更新或启动游戏超时，请检查启动器提示；记录见 logs/startup。")


def prepare_game(timeout, record):
    """Keep the batch disconnected until hot updates and restarts are complete."""
    obsycfw_dir = _configure_obsycfw_dir()
    from obsyc.library import Library
    from obsyc.controller import Win32Controller
    from obsyc.define import ObsycWin32InputMethodEnum, ObsycWin32ScreencapMethodEnum
    from obsyc.resource import Resource
    from obsyc.tasker import Tasker
    from obsyc.agent.client_config import mxu_config
    from obsyc.agent.game_view import DISPLAY_PROFILE_NODE, DisplayProfile
    from obsyc.agent.network_recovery import NETWORK_RECONNECT_NODE, network_reconnect_override_from_mxu_config
    from obsyc.agent.registration import local_registration

    config = mxu_config(ROOT) or {}
    option = (config.get("globalOptionValues") or {}).get("GameDisplayProfile") or {}
    try:
        profile = DisplayProfile(option.get("caseName"))
    except (ValueError, TypeError):
        profile = DisplayProfile.WINDOWED
    reconnect_param = network_reconnect_override_from_mxu_config(config)

    if obsycfw_dir is not None:
        Library.open(obsycfw_dir)
    Tasker.set_log_dir(str(data_directory(ROOT) / "logs/startup/framework"))
    Tasker.set_save_on_error(False)
    remaining = float(record.get("remaining_seconds", timeout))
    restarts = 0
    record.update(success=False, stage="enter_game")
    save_record(record)
    found_game = game_window()
    hwnd, game_class = found_game if found_game else (None, None)
    while hwnd and remaining > 0:
        preparing_at = time.monotonic()
        with startup_step(record, "focus_game"):
            if not focus_window(hwnd):
                raise RuntimeError("未能自动将星布谷地切到前台，请检查窗口状态和权限后重试。")
        with startup_step(record, "load_game_resource"):
            resource = Resource()
            resource.use_cpu()
            if not resource.post_bundle(ROOT / "resource").wait().succeeded:
                raise RuntimeError("无法加载进入游戏所需的资源。")
            if sys.platform == "darwin" and not resource.post_bundle(ROOT / "resource/platforms/macos").wait().succeeded:
                raise RuntimeError("无法加载 macOS 输入资源。")
            with local_registration(resource) as handlers:
                from obsyc.agent.action import daily_config as _daily_config
                from obsyc.agent.action import start_game as _start_game
                from obsyc.agent.action import game_key as _game_key
                from obsyc.agent.recognition import ui_template as _ui_template
        record.update(game_hwnd=hwnd, game_class=game_class, screencap="ScreenDC")
        with startup_step(record, "connect_game"):
            # Startup pauses outside the foreground. Prefer ScreenDC (avoids the
            # FramePool crash observed in the helper process), and fall back to
            # PrintWindow on dual-monitor / cross-GPU environments where ScreenDC fails.
            controller = None
            methods = (
                ("ScreenDC", ObsycWin32ScreencapMethodEnum.ScreenDC),
                ("PrintWindow", ObsycWin32ScreencapMethodEnum.PrintWindow),
            ) if sys.platform != "darwin" else (("ScreenCaptureKit", 1),)
            for cap_name, cap_method in methods:
                if sys.platform == "darwin":
                    from obsyc.controller import MacOSController
                    candidate = MacOSController(hwnd, cap_method, 1)
                else:
                    candidate = Win32Controller(
                        hwnd, cap_method,
                        ObsycWin32InputMethodEnum.Seize, ObsycWin32InputMethodEnum.Seize)
                candidate.set_screenshot_target_short_side(720)
                if candidate.post_connection().wait().succeeded:
                    controller = candidate
                    record["screencap"] = cap_name
                    break
            if controller is None:
                raise RuntimeError("无法连接进入游戏所需的窗口。")
            tasker = Tasker()
            if not tasker.bind(resource, controller):
                raise RuntimeError("无法建立进入游戏的启动会话。")
        remaining -= time.monotonic()-preparing_at
        if remaining <= 0:
            break
        action = handlers["obsyc.start_game"]
        record["stage"] = "enter_game"
        save_record(record)
        try:
            result = tasker.post_task("Obsyc_StartGame", {
                DISPLAY_PROFILE_NODE: {"custom_action_param": {"profile": profile}},
                NETWORK_RECONNECT_NODE: {"custom_action_param": reconnect_param},
                "Obsyc_StartGame": {"custom_action_param": {
                    "timeout": max(1, min(900, int(remaining))), "bootstrap": True,
                    "allow_restart": restarts < 3,
                }},
            }).wait().get()
        finally:
            # A stop requested inside a local callback can complete the task
            # job before the callback returns. Drain the stop queue before the
            # owning Tasker is destroyed, including on failure or restart.
            with startup_step(record, "close_game_session"):
                action.callback_finished.wait()
                tasker.post_stop().wait()
            record["stage"] = "enter_game"
        remaining -= action.elapsed_seconds
        if not action.restart_requested:
            if result and result.status.succeeded:
                record.update(success=True, stage="ready", restarts=restarts,
                              game_hwnd=hwnd, game_class=game_class)
                return
            raise RuntimeError("尚未完成进入游戏，请检查 logs/startup 中的记录和截图。")

        if remaining <= 0:
            break

        restarts += 1
        record.update(stage="wait_restart", restarts=restarts, previous_game_hwnd=hwnd)
        save_record(record)
        # The old task has ended. Dispose its controller and rebuild the whole
        # local session on the new HWND; queued daily tasks do not exist yet.
        del result, tasker, controller, resource, handlers, action
        if sys.platform == "darwin":
            from obsyc.agent.mac.window import window_info
            window_alive = lambda wid: window_info(wid) is not None
        else:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.IsWindow.argtypes = [wintypes.HWND]
            user32.IsWindow.restype = wintypes.BOOL
            window_alive = user32.IsWindow
        previous_hwnd, disappeared = hwnd, False
        waiting_at = time.monotonic()
        deadline = waiting_at+remaining
        while time.monotonic() < deadline:
            disappeared = disappeared or not window_alive(previous_hwnd)
            candidate_found = game_window()
            if candidate_found and (candidate_found[0] != previous_hwnd or disappeared):
                hwnd, game_class = candidate_found
                remaining -= time.monotonic()-waiting_at
                record.update(stage="enter_game", game_hwnd=hwnd, game_class=game_class)
                break
            if not disappeared and time.monotonic()-waiting_at >= 15:
                raise RuntimeError("重启确认后原游戏窗口仍未关闭，请检查游戏提示。")
            time.sleep(.25)
        else:
            raise RuntimeError("等待更新后的游戏窗口超时，请检查游戏是否已自动重启。")
    raise RuntimeError("启动等待时间已用完，请检查游戏更新或登录提示。")


def main():
    record = {"stage": "launch", "success": False}
    code = 1
    fault_log = None
    try:
        if os.name != "nt" and sys.platform != "darwin":
            raise RuntimeError("启动游戏任务仅支持 Windows。")
        save_record(record)
        import faulthandler
        fault_log = REPORT.with_suffix(".fault.log").open("w", encoding="utf-8")
        faulthandler.enable(file=fault_log)
        options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
        if sys.platform == "darwin":
            from obsyc.agent.mac.host import configure
            host = configure(options)
            record.update(platform="macos", **host.metadata())
        timeout = int(options.get("StartGameTimeout", {}).get("seconds", 900))
        if not 30 <= timeout <= 900:
            raise ValueError("启动等待上限应在30至900秒之间。")
        found_game = game_window()
        if found_game:
            window, game_class = found_game
            record.update(success=True, already_running=True,
                          game_hwnd=window, game_class=game_class)
        else:
            program = resolve_program(options.get("StartGameProgram", {}).get("path", ""))
            launch_game(program, timeout, record)
        prepare_game(timeout, record)
        code = 0
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError, ImportError, configparser.Error) as error:
        record["success"] = False
        record["reason"] = str(error)
    finally:
        save_record(record)
        if fault_log is not None:
            faulthandler.disable()
            fault_log.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
