"""Host-provider abstraction for launching, scoping, and closing macOS games.

Core capture and CoreGraphics input in ``agent/mac/`` operate on any native
macOS game window matching ``GAME_TITLE``. Host providers only own launcher-
specific lifecycle operations (discovery scoping, game launch, and safe close).

Registered providers:
- ``macgacha`` (:mod:`mac.macgacha`): default native MacGacha launcher support.

Extension point for future providers:
1. Subclass :class:`MacGameHost` and call :func:`register_provider`.
2. Add a case and provider sub-option to ``options/MacOSHost.json`` that sets
   ``Obsyc_MacOSHost.custom_action_param.provider``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import re
from typing import Any, ClassVar

from obsyc.paths import app_root
from . import window

ROOT = app_root()
GAME_TITLE = re.compile(r"\s*(Petit\s*Planet|星布谷地)\s*")
DEFAULT_PROVIDER = "macgacha"

# Provider keys map lowercase names to host classes.
PROVIDERS: dict[str, type[MacGameHost]] = {}
# Option names in globalOptionValues for provider-specific settings blocks.
PROVIDER_OPTION_KEYS: dict[str, str] = {
    "macgacha": "MacGacha",
}


class MacGameHost(ABC):
    """Contract implemented by each macOS game-launch host provider."""

    name: ClassVar[str] = ""
    # Hosts that open a Windows launcher UI requiring OCR button clicks set True.
    # Direct-launch hosts (such as MacGacha via macgacha://play/<id>) set False.
    supports_launcher_ui: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def resolve(cls, settings: dict[str, Any]) -> MacGameHost:
        """Validate user settings and return a ready host instance."""

    @abstractmethod
    def owns_pid(self, pid: int) -> bool:
        """Verify that native PID belongs to this host's configured game environment."""

    def windows(self, *, game: bool = True) -> list[dict[str, Any]]:
        """Return matching game windows owned by this host; reject ambiguity."""
        if not game:
            return []
        matches = []
        for item in window.all_windows():
            layer = int(item.get("kCGWindowLayer", 0))
            if not (0 <= layer <= window.GAME_WINDOW_MAX_LAYER):
                continue
            title = str(item.get("kCGWindowName") or "")
            if not GAME_TITLE.fullmatch(title):
                continue
            if self.owns_pid(int(item.get("kCGWindowOwnerPID", 0))):
                matches.append(item)
        if len(matches) > 1:
            raise RuntimeError("检测到多个匹配的游戏窗口，请关闭多余窗口后重试。")
        return matches

    def game_window(self) -> tuple[int, str] | None:
        matches = self.windows(game=True)
        return (int(matches[0]["kCGWindowNumber"]), "MacOS") if matches else None

    def resolve_program(self, value: str):
        """Optionally resolve a user-specified launch target (shortcut/executable)."""
        return value.strip() if value else None

    @abstractmethod
    def launch_game(self, program=None):
        """Launch the game (or launcher UI when ``supports_launcher_ui`` is True)."""

    def launcher_windows(self):
        """Return a launcher-window helper when ``supports_launcher_ui`` is True."""
        raise NotImplementedError(f"Host provider '{self.name}' does not expose a launcher UI.")

    @abstractmethod
    def close(self, window_id: int, *, force: bool = False, graceful_wait: float = 6.0,
              stopped=lambda: False) -> bool:
        """Safely close only the verified game window belonging to this host."""

    def metadata(self) -> dict[str, Any]:
        """Return non-sensitive host metadata for startup diagnostics."""
        return {"host": self.name}


def register_provider(name: str, provider_cls: type[MacGameHost], *, option_key: str | None = None) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Host provider name cannot be empty.")
    PROVIDERS[key] = provider_cls
    if option_key:
        PROVIDER_OPTION_KEYS[key] = option_key


def _ensure_builtin_providers() -> None:
    if "macgacha" not in PROVIDERS:
        from . import macgacha  # noqa: F401 - registers MacGachaHost


def available_providers() -> tuple[str, ...]:
    _ensure_builtin_providers()
    return tuple(sorted(PROVIDERS))


def resolve_host(settings: dict[str, Any] | None = None) -> MacGameHost:
    """Resolve the active macOS host provider from merged settings."""
    _ensure_builtin_providers()
    params = dict(settings or {})
    provider = str(params.get("provider") or DEFAULT_PROVIDER).strip().lower()
    provider_cls = PROVIDERS.get(provider)
    if provider_cls is not None:
        return provider_cls.resolve(params)
    raise ValueError(f"不支持的 macOS 游戏托管方案：{provider}。")


def _extract_saved_provider(global_values: dict[str, Any]) -> str:
    raw = global_values.get("MacOSHost")
    if isinstance(raw, dict):
        return str(raw.get("caseName") or raw.get("provider") or DEFAULT_PROVIDER).strip().lower()
    if isinstance(raw, str) and raw.strip():
        return str(raw).strip().lower()
    return DEFAULT_PROVIDER


def _extract_option_values(source: dict[str, Any], key: str) -> dict[str, Any]:
    raw = source.get(key)
    if not isinstance(raw, dict):
        return {}
    values = raw.get("values")
    return dict(values) if isinstance(values, dict) else dict(raw)


_ACTIVE: MacGameHost | None = None


def configure(options: dict[str, Any] | None = None) -> MacGameHost:
    """Configure and cache the active host for the standalone startup helper."""
    global _ACTIVE
    from obsyc.agent.client_config import mxu_config

    _ensure_builtin_providers()
    opts = options or {}
    config = mxu_config(ROOT) or {}
    saved_globals = config.get("globalOptionValues") or {}

    raw_host = opts.get("MacOSHost")
    if isinstance(raw_host, dict):
        provider = str(raw_host.get("provider") or raw_host.get("caseName") or "").strip().lower()
    elif isinstance(raw_host, str):
        provider = raw_host.strip().lower()
    else:
        provider = ""
    if not provider:
        provider = _extract_saved_provider(saved_globals)

    option_key = PROVIDER_OPTION_KEYS.get(provider, "")
    merged = {}
    if option_key:
        merged.update(_extract_option_values(saved_globals, option_key))
        merged.update(_extract_option_values(opts, option_key))
    if isinstance(raw_host, dict):
        for k, v in raw_host.items():
            if k not in {"type", "caseName", "values"}:
                merged[k] = v
    merged["provider"] = provider

    _ACTIVE = resolve_host(merged)
    return _ACTIVE


def active() -> MacGameHost:
    if _ACTIVE is None:
        raise RuntimeError("macOS 游戏托管环境尚未配置。")
    return _ACTIVE
