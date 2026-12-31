"""MacGacha host provider for native macOS game launch, scoping, and close."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any, ClassVar
from urllib.parse import unquote, urlparse

from . import window
from .host import GAME_TITLE, MacGameHost, register_provider

GAME_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PLAY_URL_PATTERN = re.compile(r"^macgacha://play/[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PROTECTED_PROCESS_NAMES = {"macgacha", "wineserver"}


def _decode_install_path(raw: str | None) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.startswith("file://"):
        parsed = urlparse(text)
        if parsed.scheme != "file":
            return None
        path_text = unquote(parsed.path)
        if re.match(r"^/[A-Za-z]:/", path_text):
            path_text = path_text[1:]
        return Path(path_text).resolve() if path_text else None
    return Path(text).expanduser().resolve()


def _load_record(record_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"无法读取 MacGacha 游戏记录：{record_path}") from error
    if not isinstance(data, dict):
        raise ValueError(f"MacGacha 游戏记录格式无效：{record_path}")
    return data


def _is_petit_planet_record(game_id: str, record: dict[str, Any]) -> bool:
    executable = str(record.get("executable", "")).strip().lower()
    if executable == "petitplanet.exe":
        return True
    return game_id.lower().startswith("petit-planet")


def _process_command_name(pid: int) -> str:
    try:
        result = subprocess.run(
            ["/bin/ps", "-p", str(pid), "-o", "comm="],
            capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return Path(result.stdout.strip()).name.lower() if result.stdout.strip() else ""


@dataclass(frozen=True)
class MacGachaHost(MacGameHost):
    """Launch and manage Petit Planet through the native MacGacha launcher."""

    app: Path
    data_dir: Path
    game_id: str
    install_path: Path | None = None

    name: ClassVar[str] = "macgacha"
    supports_launcher_ui: ClassVar[bool] = False

    @property
    def play_url(self) -> str:
        return f"macgacha://play/{self.game_id}"

    @classmethod
    def resolve(cls, settings: dict[str, Any]) -> MacGachaHost:
        app_value = str(settings.get("app", "")).strip()
        apps = (
            [Path(app_value).expanduser()] if app_value
            else [Path("/Applications/MacGacha.app"), Path.home() / "Applications/MacGacha.app"]
        )
        app = next(
            (p.resolve() for p in apps if (p / "Contents/MacOS/MacGacha").is_file()),
            None,
        )
        if app is None:
            raise ValueError("未找到 MacGacha，请在 MacGacha 设置中选择应用路径。")

        data_value = str(settings.get("data_dir", "")).strip()
        data_dir = (
            Path(data_value).expanduser().resolve() if data_value
            else (Path.home() / "Library/Application Support/MacGacha").resolve()
        )
        games_dir = data_dir / "Games"
        if not games_dir.is_dir():
            raise ValueError("MacGacha 数据目录不存在或尚未安装游戏，请先在 MacGacha 中安装《星布谷地》。")

        game_id = str(settings.get("game_id", "")).strip()
        if game_id:
            if not GAME_ID_PATTERN.fullmatch(game_id):
                raise ValueError("MacGacha 游戏 ID 格式无效，请填写如 petit-planet-cn 的标识符。")
            record_path = (games_dir / game_id / "record.json").resolve()
            if not record_path.is_relative_to(games_dir.resolve()) or not record_path.is_file():
                raise ValueError(f"MacGacha 中未找到游戏记录「{game_id}」，请检查游戏 ID 或先安装游戏。")
            record = _load_record(record_path)
            install_path = _decode_install_path(record.get("installPath"))
            return cls(app=app, data_dir=data_dir, game_id=game_id, install_path=install_path)

        candidates: list[tuple[str, Path | None]] = []
        for entry in sorted(games_dir.iterdir()):
            if not entry.is_dir() or not GAME_ID_PATTERN.fullmatch(entry.name):
                continue
            record_path = entry / "record.json"
            if not record_path.is_file():
                continue
            try:
                record = _load_record(record_path)
            except ValueError:
                continue
            if _is_petit_planet_record(entry.name, record):
                candidates.append((entry.name, _decode_install_path(record.get("installPath"))))

        if len(candidates) == 1:
            matched_id, install_path = candidates[0]
            return cls(app=app, data_dir=data_dir, game_id=matched_id, install_path=install_path)
        if not candidates:
            raise ValueError("未在 MacGacha 中找到已安装的《星布谷地》，请先安装游戏或填写游戏 ID。")
        names = "、".join(item[0] for item in candidates)
        raise ValueError(f"MacGacha 中检测到多个《星布谷地》记录（{names}），请在设置中指定游戏 ID。")

    def _scope_prefixes(self) -> tuple[str, ...]:
        prefixes = [str(self.data_dir) + "/"]
        if self.install_path is not None:
            prefixes.append(str(self.install_path) + "/")
        return tuple(dict.fromkeys(prefixes))

    def owns_pid(self, pid: int) -> bool:
        """Verify ownership via open files under MacGacha's game or data folder."""
        if pid <= 0:
            return False
        if _process_command_name(pid) in PROTECTED_PROCESS_NAMES:
            return False
        try:
            result = subprocess.run(
                ["/usr/sbin/lsof", "-a", "-p", str(pid), "-Fn"],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        app_prefix = "n" + str(self.app) + "/"
        prefixes = tuple("n" + prefix for prefix in self._scope_prefixes())
        matched_scope = False
        for line in result.stdout.splitlines():
            if line.startswith(app_prefix):
                return False
            if line.startswith(prefixes):
                matched_scope = True
        return matched_scope

    def resolve_program(self, value: str):
        raw = str(value or "").strip().strip('"')
        if not raw:
            return None
        if raw.lower().startswith("macgacha://"):
            if not PLAY_URL_PATTERN.fullmatch(raw):
                raise ValueError("MacGacha 启动链接格式无效，应为 macgacha://play/<游戏ID>。")
            return raw
        path = Path(raw).expanduser().resolve()
        if path.suffix.lower() == ".app" and (path / "Contents/Info.plist").is_file():
            return path
        raise ValueError("MacGacha 模式下启动路径可留空，或填写 macgacha://play/<游戏ID> / 游戏快捷方式 .app。")

    def launch_game(self, program=None):
        """Launch Petit Planet through MacGacha's URL scheme or a game shortcut .app."""
        if isinstance(program, Path):
            cmd = ["/usr/bin/open", "-a", str(program)]
        elif isinstance(program, str) and program:
            cmd = ["/usr/bin/open", "-a", str(self.app), program]
        else:
            cmd = ["/usr/bin/open", "-a", str(self.app), self.play_url]
        return subprocess.Popen(cmd)

    def _window_still_owned(self, window_id: int, expected_pid: int) -> bool:
        info = window.window_info(window_id)
        return bool(info and int(info.get("kCGWindowOwnerPID", 0)) == expected_pid)

    def _wait_closed(self, window_id: int, expected_pid: int, seconds: float, stopped) -> bool:
        deadline = time.monotonic() + max(0.1, float(seconds))
        while time.monotonic() < deadline:
            if stopped():
                raise RuntimeError("关闭游戏已停止。")
            if not self._window_still_owned(window_id, expected_pid):
                return True
            time.sleep(0.1)
        return not self._window_still_owned(window_id, expected_pid)

    def close(self, window_id: int, *, force: bool = False, graceful_wait: float = 6.0,
              stopped=lambda: False) -> bool:
        identity = window.window_info(window_id)
        if identity is None:
            return True
        pid = int(identity.get("kCGWindowOwnerPID", 0))
        if not GAME_TITLE.fullmatch(str(identity.get("kCGWindowName") or "")) or not self.owns_pid(pid):
            raise RuntimeError("连接窗口不属于配置的 MacGacha 游戏环境，未执行关闭。")
        if stopped():
            raise RuntimeError("关闭游戏已停止。")

        # Prefer pressing the exact window's AXCloseButton; fall back to SIGTERM on the verified game PID.
        closed_requested = window.close_window(window_id)
        if not closed_requested:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                return True

        if self._wait_closed(window_id, pid, graceful_wait, stopped):
            return True

        if not force:
            return True

        if not self._window_still_owned(window_id, pid) or not self.owns_pid(pid):
            return not self._window_still_owned(window_id, pid)

        try:
            sigkill = int(getattr(signal, "SIGKILL", signal.SIGTERM))
            os.kill(pid, sigkill)
        except ProcessLookupError:
            return True

        if self._wait_closed(window_id, pid, 3.0, stopped):
            return True
        raise RuntimeError("未能关闭 MacGacha 中的《星布谷地》进程，请检查权限后手动关闭。")

    def metadata(self) -> dict[str, Any]:
        info = {
            "host": self.name,
            "macgacha_app": str(self.app),
            "game_id": self.game_id,
        }
        if self.install_path is not None:
            info["install_path"] = str(self.install_path)
        return info


register_provider("macgacha", MacGachaHost, option_key="MacGacha")
