"""Cooperative foreground pause and active-time deadlines for game tasks."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import threading
import time as wall_time
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol
from weakref import WeakSet

from maapetit.agent.img_types import Frame
from maapetit.agent.client_config import node_action_params
from maapetit.agent.navigation.models import GameWindowClosed, NavigationError
from maapetit.agent.game_view import GameFrameSizeError, GameViewport, display_profile, parse_game_frame
from maapetit.agent.message_log import write_message
from maapetit.agent.diagnostics import FailureEvidence
from maapetit.agent.log_rotation import maybe_rotate_agent_log
from maapetit.agent.performance import count
from maapetit.agent.ort_ctypes import ManualDevice

_MOUSE_MOTION_SPEEDS = {"instant", "brisk", "natural", "relaxed"}
_DEFAULT_MOUSE_MOTION_SPEED = "instant"

if TYPE_CHECKING:
    from maapetit.agent.navigation.controller import ForegroundInput


class TaskStopped(NavigationError):
    pass


class FocusLost(NavigationError):
    """A position-dependent task cannot resume its previous actions."""

    def __init__(self) -> None:
        super().__init__("游戏失去焦点或会话已变化，请切回游戏并重新定位后再启动。")


_ACTIVE: ContextVar[ForegroundSession | None] = ContextVar("foreground_task", default=None)
REFOCUS_INTERVAL = 3
DEFAULT_STOP_POLL_INTERVAL = 0.1
FOCUS_LOST_DEBOUNCE = 0.15
FOCUS_LOST_POLL_INTERVAL = 0.025
_SESSIONS: OrderedDict[tuple[int, object], ForegroundSession] = OrderedDict()
_RUNNING: dict[int, ForegroundSession] = {}


def active_session() -> ForegroundSession | None:
    return _ACTIVE.get()


class _Releasable(Protocol):
    def release(self) -> object: ...


class _WaitJob(Protocol):
    @property
    def succeeded(self) -> bool: ...


class _PostHandle(Protocol):
    def wait(self) -> _WaitJob: ...


class _KeyUpController(Protocol):
    def post_key_up(self, key: int) -> _PostHandle: ...


class _WindowAdapter(Protocol):
    @property
    def stopped(self) -> Callable[[], bool]: ...
    @property
    def capture_requires_foreground(self) -> bool: ...
    @property
    def controller(self) -> _KeyUpController: ...
    def window_alive(self) -> bool: ...
    def minimized(self) -> bool: ...
    def foreground_window_info(self) -> dict[str, object]: ...
    def foreground(self) -> bool: ...


def _activate_adapter(active: _WindowAdapter) -> bool:
    activate = getattr(active, "activate", None)
    if callable(activate):
        return bool(activate())
    return bool(active.controller.post_key_up(18).wait().succeeded)


def _format_hwnd(value: object) -> str:
    if type(value) is int and value > 0:
        return f"0x{value:X}"
    return "none"


def _format_foreground_info(info: dict[str, object]) -> str:
    if not info:
        return "unavailable"
    if info.get("platform") == "linux":
        return f"platform=linux connected={bool(info.get('connected'))}"
    parts: list[str] = []
    if "fg_hwnd" in info:
        parts.append(f"fg_hwnd={_format_hwnd(info.get('fg_hwnd'))}")
    if "fg_class" in info:
        parts.append(f"class={info.get('fg_class') or 'unknown'}")
    if "fg_process" in info:
        parts.append(f"process={info.get('fg_process') or 'unknown'}")
    fg_pid = info.get("fg_pid")
    if type(fg_pid) is int and fg_pid > 0:
        parts.append(f"pid={fg_pid}")
    if info.get("expected_minimized"):
        parts.append("minimized=true")
    return " ".join(parts) if parts else "unavailable"


def active_clock():
    """Return a non-blocking pause-adjusted clock for live telemetry.

    Falls back explicitly to the plain monotonic clock when no task session is
    active, so callers that run outside the agent loop (for example the resident
    helper) keep their previous wall-clock semantics.
    """
    session = active_session()
    return session.active_seconds if session is not None else wall_time.monotonic


@dataclass(frozen=True)
class _SessionIdle:
    """Session created; initial startup focus handshake has not yet run."""


@dataclass(frozen=True)
class _SessionRunning:
    """Session is active and not currently paused."""


@dataclass(frozen=True)
class _SessionPaused:
    """Session is paused in a foreground/minimized wait since `started_at`."""

    started_at: float


@dataclass(frozen=True)
class _SessionStopped:
    """Session terminated by an unrecoverable frame-validation failure."""

    reason: str


_SessionLifecycle = _SessionIdle | _SessionRunning | _SessionPaused | _SessionStopped


@dataclass(frozen=True)
class _StopCache:
    checked_at: float
    stopping: bool


@dataclass
class _BackgroundObservation:
    observed_foreground: bool | None = None


class ForegroundSession:
    def __init__(self, context):
        self.context = context
        self.display_profile = display_profile(context)
        self.mouse_motion_speed = self._resolve_mouse_motion_speed()
        self.directml_enabled, self.directml_device = self._resolve_directml()
        self.water_surface = self._resolve_water_surface()
        self.directml_logged: set[tuple[str, str]] = set()
        self._controller = None
        self._adapter: _WindowAdapter | ForegroundInput | None = None
        self._inputs: WeakSet[_Releasable] = WeakSet()
        self._pause_lock = threading.Lock()
        self._lifecycle: _SessionLifecycle = _SessionIdle()
        self._paused_seconds: float = 0.0
        self._generation: int = 0
        self._required_generation: int | None = None
        self._stop_poll_interval: float = DEFAULT_STOP_POLL_INTERVAL
        self._stop_cache: _StopCache | None = None
        self._bg_observation: _BackgroundObservation | None = None
        self._allow_background: bool = False
        self.evidence = FailureEvidence()
        self.capture_size: tuple[int, int] | None = None  # The last screenshot, before `normalize`.

    @property
    def started(self) -> bool:
        with self._pause_lock:
            return not isinstance(self._lifecycle, _SessionIdle)

    @property
    def waiting(self) -> bool:
        with self._pause_lock:
            return isinstance(self._lifecycle, _SessionPaused)

    @property
    def paused_seconds(self) -> float:
        with self._pause_lock:
            return self._paused_seconds

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def frame_failure(self) -> str | None:
        with self._pause_lock:
            if isinstance(self._lifecycle, _SessionStopped):
                return self._lifecycle.reason
            return None

    def mark_started(self) -> None:
        """Transition an idle session into the running state."""
        with self._pause_lock:
            if isinstance(self._lifecycle, _SessionIdle):
                self._lifecycle = _SessionRunning()

    def set_allow_background(self, allow: bool) -> None:
        self._allow_background = bool(allow)

    def bind_context(self, context) -> None:
        self.context = context

    def release_inputs(self) -> None:
        for inputs in list(self._inputs):
            inputs.release()

    def end_node_scope(self) -> None:
        """Release per-callback proxies while preserving pause accounting across nodes."""
        self._inputs.clear()
        self._allow_background = False
        self._stop_cache = None
        self.evidence.release_frame()
        self._adapter = None
        self._controller = None
        self.context = None

    def register(self, inputs: _Releasable) -> None:
        self._inputs.add(inputs)

    def _require_context(self):
        context = self.context
        if context is None:
            raise RuntimeError("ForegroundSession has no bound context outside an active node scope.")
        return context

    @property
    def controller(self):
        # Repeated Tasker.controller queries replace the Agent's native proxy,
        # invalidating controllers already held by Runtime/input adapters.
        # All nested callbacks must use one proxy for the active root scope.
        if self._controller is None:
            from maapetit.agent.navigation.controller import adapt_controller
            self._controller = adapt_controller(self._require_context().tasker.controller)
        return self._controller

    def notify(self, message: str) -> None:
        self._require_context().run_task("MaaPetit_Daily_Message", {
            "MaaPetit_Daily_Message": {"focus": {"Node.Action.Starting": message}}})

    def begin_pause(self) -> float | None:
        """Start the single shared pause interval; return start time or None if already paused/stopped."""
        with self._pause_lock:
            if isinstance(self._lifecycle, (_SessionPaused, _SessionStopped)):
                return None
            started_at = wall_time.monotonic()
            self._lifecycle = _SessionPaused(started_at=started_at)
            return started_at

    def end_pause(self, *, commit: bool = True) -> None:
        """Settle the active pause exactly once, including stop/exception exits."""
        with self._pause_lock:
            if not isinstance(self._lifecycle, _SessionPaused):
                return
            started_at = self._lifecycle.started_at
            if commit:
                self._paused_seconds += max(0.0, wall_time.monotonic() - started_at)
            self._lifecycle = _SessionRunning()

    def _fail_frame(self, message: str) -> None:
        with self._pause_lock:
            if isinstance(self._lifecycle, _SessionPaused):
                self._paused_seconds += max(0.0, wall_time.monotonic() - self._lifecycle.started_at)
            self._lifecycle = _SessionStopped(reason=message)

    def _confirm_focus_lost(self, adapter: _WindowAdapter, *, lost_at: float) -> tuple[bool, float, int]:
        """Re-check focus loss across FOCUS_LOST_DEBOUNCE to filter transient flickers.

        Skips waiting immediately when the game window is minimized, closed, or the
        task is stopping. Returns `(confirmed, elapsed_s, samples)`.
        """
        samples = 1
        if FOCUS_LOST_DEBOUNCE <= 0 or adapter.minimized():
            return True, 0.0, samples
        deadline = lost_at + FOCUS_LOST_DEBOUNCE
        while True:
            remaining = deadline - wall_time.monotonic()
            if remaining <= 1e-6:
                return True, max(0.0, wall_time.monotonic() - lost_at), samples
            wall_time.sleep(min(FOCUS_LOST_POLL_INTERVAL, remaining))
            if self.stopped() or adapter.stopped():
                raise TaskStopped("任务已停止。")
            if not adapter.window_alive():
                self.window_closed()
            samples += 1
            if adapter.foreground():
                return False, max(0.0, wall_time.monotonic() - lost_at), samples
            if adapter.minimized():
                return True, max(0.0, wall_time.monotonic() - lost_at), samples

    def _record_focus_diagnostic(
        self,
        kind: str,
        *,
        initial_fg: dict[str, object],
        confirmed_fg: dict[str, object] | None = None,
        elapsed_s: float,
        samples: int,
    ) -> None:
        """Persist file-only foreground window diagnostics for export/postmortem."""
        elapsed_ms = round(max(0.0, elapsed_s) * 1000)
        expected = _format_hwnd(
            (confirmed_fg or {}).get("expected_hwnd") or initial_fg.get("expected_hwnd")
        )
        initial_text = _format_foreground_info(initial_fg)
        if kind == "focus_lost_debounced":
            detail = (
                f"前台判定短暂失焦已自动忽略（持续 {elapsed_ms}ms，采样 {samples} 次，"
                f"目标 hwnd={expected}；失焦时 {initial_text}）"
            )
            payload: dict[str, object] = {
                "elapsed_ms": elapsed_ms,
                "samples": samples,
                "initial": initial_fg,
            }
        else:
            confirmed_text = _format_foreground_info(confirmed_fg or initial_fg)
            if confirmed_fg and confirmed_text != initial_text:
                detail = (
                    f"确认游戏已离开前台（持续 {elapsed_ms}ms，采样 {samples} 次，"
                    f"目标 hwnd={expected}；初检 {initial_text}；确认时 {confirmed_text}）"
                )
            else:
                detail = (
                    f"确认游戏已离开前台（持续 {elapsed_ms}ms，采样 {samples} 次，"
                    f"目标 hwnd={expected}；当前 {confirmed_text}）"
                )
            payload = {
                "elapsed_ms": elapsed_ms,
                "samples": samples,
                "initial": initial_fg,
                "confirmed": confirmed_fg or initial_fg,
            }
        self.evidence.observe(kind, **payload)
        write_message(detail, None)

    def active_seconds(self) -> float:
        """Return a non-blocking pause-adjusted running-time snapshot.

        Unlike `task_time.monotonic()` this never calls `wait()`, so stats can
        flush while a foreground pause is still in progress. The in-flight
        interval is subtracted without being settled here, keeping the value
        continuous when `end_pause()` later commits it.
        """
        with self._pause_lock:
            now = wall_time.monotonic()
            paused = self._paused_seconds
            if isinstance(self._lifecycle, _SessionPaused):
                paused += now - self._lifecycle.started_at
        return now - paused

    def parse_frame(self, frame: Frame | None) -> tuple[GameViewport, Frame]:
        """Reject incompatible coordinates once, before any recovery can click."""
        failure = self.frame_failure
        if failure is not None:
            raise TaskStopped(failure)
        try:
            viewport, valid_frame = parse_game_frame(frame, self.display_profile)
        except GameFrameSizeError as error:
            self.evidence.save("frame_size", str(error), image=frame, generation=self._generation)
            message = f"任务已停止：{error}"
            self._fail_frame(message)
            write_message(message, message)
            for inputs in list(self._inputs):
                try:
                    inputs.release()
                except Exception:
                    traceback.print_exc()
            try:
                self.notify(message)
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    context = self.context
                    if context is not None:
                        context.tasker.post_stop()
                except Exception:
                    traceback.print_exc()
            raise TaskStopped(message) from error
        self.capture_size = viewport.frame_size
        return (viewport, valid_frame)

    def validate_frame(self, frame: Frame | None) -> GameViewport:
        return self.parse_frame(frame)[0]

    def _focus_lost_mode(self):
        try:
            mode = str(node_action_params(self.context, "MaaPetit_FocusLost").get("mode") or "pause").strip().lower()
            return mode if mode in {"pause", "return", "background"} else "pause"
        except Exception:
            traceback.print_exc()
            return "pause"

    def _returns_to_game(self):
        return self._focus_lost_mode() == "return"

    def background_mode(self):
        return self._focus_lost_mode() == "background"

    def _resolve_directml(self) -> tuple[bool, ManualDevice | None]:
        try:
            params = node_action_params(self.context, "MaaPetit_DirectMLAcceleration")
            device = params.get("device", "auto")
            return params.get("enabled") is True, None if device == "auto" else ManualDevice(str(device))
        except Exception:
            return False, None

    def _resolve_water_surface(self):
        """`FishingWaterSurface` global option selects the fish-shadow detector weights."""
        try:
            surface = str(node_action_params(self.context, "MaaPetit_WaterSurface").get("surface")
                          or "default").strip().lower()
            from maapetit.agent import coastal_ai
            return coastal_ai.set_water_surface(surface)
        except Exception:
            traceback.print_exc()
            return "default"

    def _resolve_mouse_motion_speed(self):
        """`MouseMotionSpeed` global-option value, cached once (like `display_profile`) so
        `navigation.controller.relative_camera()` does not re-query/parse it on every call."""
        try:
            speed = str(node_action_params(self.context, "MaaPetit_MouseMotion").get("speed")
                        or _DEFAULT_MOUSE_MOTION_SPEED).strip().lower()
            return speed if speed in _MOUSE_MOTION_SPEEDS else _DEFAULT_MOUSE_MOTION_SPEED
        except Exception:
            traceback.print_exc()
            return _DEFAULT_MOUSE_MOTION_SPEED

    def window_closed(self):
        """Stop the queue: every task after a closed game could only fail too.

        The resident helper handles this itself and waits for the game to return.
        """
        self.release_inputs()
        if self._bg_observation is None:
            try:
                self.notify("游戏窗口已关闭，后续任务已停止。重新打开游戏后再运行。")
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    context = self.context
                    if context is not None:
                        context.tasker.post_stop()
                except Exception:
                    traceback.print_exc()
        raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")

    @contextmanager
    def coalesce_stop_queries(self, interval: float = .05):
        """Bound resident-helper IPC polling without caching window focus."""
        previous = self._stop_poll_interval
        self._stop_poll_interval = interval
        self._stop_cache = None
        try:
            yield
        finally:
            self._stop_poll_interval = previous
            self._stop_cache = None

    def stopped(self, *, fresh: bool = False) -> bool:
        if self.frame_failure is not None:
            return True
        now = wall_time.monotonic()
        cache = self._stop_cache
        if (
            not fresh
            and self._stop_poll_interval > 0
            and cache is not None
            and (cache.stopping or now - cache.checked_at < self._stop_poll_interval)
        ):
            count("control.stop_reused")
            return cache.stopping
        stopping = bool(self._require_context().tasker.stopping)
        # Timestamp after the IPC response so slow queries do not immediately repeat.
        self._stop_cache = _StopCache(checked_at=wall_time.monotonic(), stopping=stopping)
        count("control.stop_queries")
        if not stopping:
            maybe_rotate_agent_log()
        return stopping

    @contextmanager
    def background_observation(self):
        """Allow resident-helper captures; physical input still requires focus."""
        previous = self._bg_observation
        self._bg_observation = _BackgroundObservation()
        self._generation += 1
        try:
            yield
        finally:
            self._bg_observation = previous
            if self._bg_observation is not None:
                self._bg_observation.observed_foreground = None
            self._generation += 1

    @contextmanager
    def continuous_foreground(self):
        """Abort position-dependent input on focus loss, including nested Runtime calls."""
        previous = self._required_generation
        if previous is None:
            self._required_generation = self.generation
        try:
            yield
        finally:
            self._required_generation = previous

    def note_focus_loss(self) -> None:
        """Latch a failed drag or camera readiness probe without interrupting key-up."""
        if self._required_generation == self.generation:
            self._generation += 1

    def check_continuous_focus(self, active: _WindowAdapter) -> None:
        """Revalidate after nested window probes and before physical input."""
        if self._required_generation is None:
            return
        if self.stopped():
            raise TaskStopped("任务已停止。")
        if self.waiting or self.generation != self._required_generation or not active.foreground():
            self.note_focus_loss()
            self.release_inputs()
            raise FocusLost()

    def wait(
        self,
        adapter: _WindowAdapter | None = None,
        *,
        require_foreground: bool = False,
        allow_background: bool = False,
    ) -> None:
        if self.waiting and self._required_generation is None:
            return
        active: _WindowAdapter | ForegroundInput
        if adapter is None:
            if self._adapter is None:
                from maapetit.agent.navigation.controller import create_foreground_input
                self._adapter = create_foreground_input(self.controller, self.stopped)
            active = self._adapter
        else:
            active = adapter
        if not active.window_alive():
            self.window_closed()
        if self._required_generation is not None:
            self.check_continuous_focus(active)
            if not self.started:
                self.mark_started()
            return
        bg_capable = bool(
            (allow_background or self._allow_background)
            and not require_foreground
            and not active.capture_requires_foreground
        )
        if not self.started:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            self.mark_started()
            # Keep automatic startup focus for foreground tasks, never steal focus in background UI mode.
            if self._bg_observation is None and not bg_capable and not active.foreground():
                if not _activate_adapter(active):
                    raise NavigationError("未能自动聚焦游戏，请检查窗口连接。")
                # Give Unity ~180ms after WM_ACTIVATE so Raw Input re-binds and won't swallow the first key
                # (matching the 0.15s foreground stability settle used on mid-task refocus recovery).
                deadline = wall_time.monotonic() + 0.35
                while not active.foreground() and wall_time.monotonic() < deadline:
                    if self.stopped() or active.stopped():
                        raise TaskStopped("任务已停止。")
                    wall_time.sleep(0.015)
                if active.foreground() and not self.stopped():
                    wall_time.sleep(0.18)
        if bg_capable:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            if not active.minimized():
                return
            if self.begin_pause() is None:
                return
            try:
                self.notify("游戏窗口已最小化，任务暂停；恢复窗口后自动继续（无需置于前台）。")
                while active.minimized():
                    if self.stopped() or active.stopped():
                        raise TaskStopped("任务已停止。")
                    if not active.window_alive():
                        self.window_closed()
                    wall_time.sleep(0.08)
                self._generation += 1
                self.notify("游戏窗口已恢复，任务继续。")
            finally:
                self.end_pause()
            return
        bg_obs = self._bg_observation
        if bg_obs is not None and not require_foreground:
            if self.stopped():
                raise TaskStopped("任务已停止。")
            foreground = active.foreground()
            if bg_obs.observed_foreground is not None and foreground != bg_obs.observed_foreground:
                self.release_inputs()
                self._generation += 1
            bg_obs.observed_foreground = foreground
            return
        if active.foreground():
            return
        if self.stopped():
            raise TaskStopped("任务已停止。")
        lost_at = self.begin_pause()
        if lost_at is None:
            return
        commit_pause = True
        try:
            initial_fg = active.foreground_window_info()
            confirmed, elapsed_s, samples = self._confirm_focus_lost(active, lost_at=lost_at)
            if not confirmed:
                commit_pause = False
                self._record_focus_diagnostic(
                    "focus_lost_debounced",
                    initial_fg=initial_fg,
                    elapsed_s=elapsed_s,
                    samples=samples,
                )
                return
            confirmed_fg = active.foreground_window_info()
            self._record_focus_diagnostic(
                "focus_lost",
                initial_fg=initial_fg,
                confirmed_fg=confirmed_fg,
                elapsed_s=elapsed_s,
                samples=samples,
            )
            self.release_inputs()
            bring_back = self._bg_observation is None and self._returns_to_game()
            self.notify("游戏已离开前台，正在切回游戏继续运行。" if bring_back
                        else "游戏已离开前台，任务暂停；切回星布谷地后自动继续。")
            stable_since: float | None = None
            refocused_at: float | None = None
            while True:
                if self.stopped() or active.stopped():
                    raise TaskStopped("任务已停止。")
                if not active.window_alive():
                    self.window_closed()
                now = wall_time.monotonic()
                if active.foreground():
                    stable_since = now if stable_since is None else stable_since
                    if now-stable_since >= .15:
                        break
                else:
                    stable_since = None
                    # Spaced out so a user alt-tabbing away can still reach the stop button.
                    if bring_back and (refocused_at is None or now-refocused_at >= REFOCUS_INTERVAL):
                        refocused_at = now
                        _activate_adapter(active)
                wall_time.sleep(.05)
            self._generation += 1
            self.notify("游戏已回到前台，任务继续。")
        finally:
            self.end_pause(commit=commit_pause)


@contextmanager
def task_session(context, task_id):
    parent = active_session()
    if parent is not None:
        yield parent
        return
    tasker = getattr(context, "tasker", None)
    if tasker is None:
        yield None
        return
    handle = getattr(tasker, "_handle", None)
    handle = getattr(handle, "value", handle)
    tasker_key = handle if type(handle) is int else id(tasker)
    if tasker_key in _RUNNING:
        # Native nested callbacks can arrive on another Python thread.
        # They must share their waiting parent's input gate and active clock.
        session = _RUNNING[tasker_key]
        token = _ACTIVE.set(session)
        try:
            yield session
        finally:
            _ACTIVE.reset(token)
        return
    key = (tasker_key, task_id)
    session = _SESSIONS.get(key)
    if session is None:
        session = ForegroundSession(context)
        _SESSIONS[key] = session
        while len(_SESSIONS) > 16:
            _SESSIONS.popitem(last=False)
    else:
        _SESSIONS.move_to_end(key)
        session.bind_context(context)
        # A fresh pipeline reads the option the client just saved. Session objects are
        # cached across nodes, so refresh it once at the start of every automation flow
        # instead of re-detecting (and re-writing config) on every capture.
        session.display_profile = display_profile(context)
    token = _ACTIVE.set(session)
    _RUNNING[tasker_key] = session
    try:
        yield session
    finally:
        try:
            session.release_inputs()
            if session.frame_failure is not None or context.tasker.stopping:
                _SESSIONS.pop(key, None)
        finally:
            # Native proxy/context lifetimes end with the callback. Persist
            # only pause accounting across successive pipeline nodes.
            session.end_node_scope()
            _RUNNING.pop(tasker_key, None)
            _ACTIVE.reset(token)


class TaskTime:
    def monotonic(self) -> float:
        session = active_session()
        if session is None:
            return wall_time.monotonic()
        session.wait()
        return session.active_seconds()

    def sleep(self, seconds: float) -> None:
        session = active_session()
        if session is None:
            wall_time.sleep(seconds)
            return
        deadline = self.monotonic() + seconds
        while True:
            if session.stopped():
                raise TaskStopped("任务已停止。")
            remaining = deadline - self.monotonic()
            if remaining <= 0:
                return
            wall_time.sleep(min(.05, remaining))

    def __getattr__(self, name):
        return getattr(wall_time, name)


task_time = TaskTime()
