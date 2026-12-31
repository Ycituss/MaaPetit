from __future__ import annotations

from collections.abc import Callable, Generator
from functools import wraps
from copy import copy
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
import time
import traceback
from typing import TYPE_CHECKING, Any, TypeVar
from obsyc.agent import video_annotations
from obsyc.agent.debug_hud import debug_hud_scope, emit_log as hud_log, finish_scope as finish_debug_hud
from obsyc.agent.performance import action_profile
from obsyc.agent.message_log import message_scope
from obsyc.agent.model_metrics import model_metrics_scope
from obsyc.agent.ort_ctypes import ort_provider_scope
from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
from obsyc.agent.task_control import TaskStopped, task_session
from obsyc.agent.telemetry import emit_env_profile_once, emit_event, telemetry_scope

from obsyc.agent.agent_server import AgentServer
from obsyc.custom_action import CustomAction
from obsyc.custom_recognition import CustomRecognition

if TYPE_CHECKING:
    from obsyc.context import Context
    from obsyc.define import Rect
    from obsyc.resource import Resource
    import numpy as np

_ActionT = TypeVar("_ActionT", bound=CustomAction)
_RecognitionT = TypeVar("_RecognitionT", bound=CustomRecognition)


_LOCAL_REGISTRATION = ContextVar("local_action_registration", default=False)
_ACTION_TYPES = {}
_RECOGNITION_TYPES = {}
_TELEMETRY_SILENT_ACTIONS = frozenset(
    {
        "LogMessageAction",
        "InspectUIAction",
        "PressConfiguredKeyAction",
        "obsyc.daily_config",
        "obsyc.feature_settings",
        "obsyc.game_key",
    }
)


@contextmanager
def local_registration(resource: Resource) -> Generator[dict[str, Any], None, None]:
    """Reuse guarded handlers in the startup coordinator's local Obsyc session."""
    handlers: dict[str, Any] = {}
    token = _LOCAL_REGISTRATION.set(True)
    try:
        yield handlers
        # Imports are cached across game restarts; bind fresh instances each time.
        for name, cls in _ACTION_TYPES.items():
            handler = cls()
            finished = Event()
            finished.set()
            run = handler.run

            def local_run(context, argv, run=run, finished=finished):
                finished.clear()
                try:
                    return run(context, argv)
                finally:
                    finished.set()

            # Native cancellation may finish a job before its Python callback.
            # The startup owner must retain the Tasker until both have ended.
            handler.run = local_run
            handler.callback_finished = finished
            if not resource.register_custom_action(name, handler):
                raise RuntimeError(f"无法注册启动动作：{name}")
            handlers[name] = handler
        for name, cls in _RECOGNITION_TYPES.items():
            if not resource.register_custom_recognition(name, cls()):
                raise RuntimeError(f"无法注册启动识别：{name}")
    finally:
        _LOCAL_REGISTRATION.reset(token)


def agent_action(
    name: str,
    *,
    stop_on_failure: bool = False,
) -> Callable[[type[_ActionT]], type[_ActionT]]:
    def register(cls: type[_ActionT]) -> type[_ActionT]:
        run = cls.run

        @wraps(run)
        def guarded(
            self: CustomAction,
            context: Context,
            argv: CustomAction.RunArg,
        ) -> CustomAction.RunResult | bool:
            task_id = getattr(getattr(argv, "task_detail", None), "task_id", 0)
            succeeded = False
            outcome = "failed"
            started_at = time.monotonic()
            with (
                action_profile(argv.node_name) as profile,
                message_scope(argv.node_name),
                debug_hud_scope(name, argv.node_name, task_id=task_id),
                telemetry_scope() as t_metrics,
                ort_provider_scope(),
                model_metrics_scope(action=str(argv.node_name or name)),
            ):
                try:
                    with task_session(context, task_id) as session:
                        saved = session.evidence.saved if session else 0
                        try:
                            result = run(self, context, argv)
                        except TaskStopped:
                            outcome = "stopped"
                            raise
                        except Exception as error:
                            if (isinstance(error, NavigationError) and not isinstance(error, GameWindowClosed)
                                    and session and session.stopped(fresh=True)):
                                # 停止后按键、截图等操作都会失败，由此抛出的错误按正常停止处理。
                                # 停止状态会缓存一小会儿，可能还是停止前一刻的答案，所以重新查。
                                raise TaskStopped(str(error)) from error
                            outcome = "exception"
                            if session:
                                session.evidence.save("action_exception", str(error), details={
                                    "node": argv.node_name, "action": name,
                                    "traceback": traceback.format_exc()[-3000:]},
                                    generation=session.generation)
                            raise
                        if (session and not result and not session.stopped(fresh=True)
                                and session.evidence.saved == saved
                                and name not in {"obsyc.daily_config", "obsyc.feature_settings"}):
                            session.evidence.save("action_failed", "动作返回失败", details={
                                "node": argv.node_name, "action": name,
                                "phase": "after_action_return"}, generation=session.generation)
                        if session and session.stopped():
                            outcome = "stopped"
                        elif result:
                            outcome = "completed"
                        else:
                            outcome = "failed"
                    succeeded = bool(result)
                    if profile is not None:
                        profile.succeeded = bool(result)
                    return result
                except TaskStopped:
                    outcome = "stopped"
                    return False
                except Exception as error:
                    outcome = "exception"
                    hud_log(_debug_exception(error), level="error", task_id=task_id)
                    # Never let an exception escape a ctypes boolean callback:
                    # its undefined return value can otherwise look successful.
                    if profile is not None:
                        profile.succeeded = False
                    traceback.print_exc()
                    try:
                        context.run_task("Obsyc_Daily_Message", {
                            "Obsyc_Daily_Message": {"focus": {
                                "Node.Action.Starting": f"{argv.node_name} 未完成：{error}。"}}})
                    except Exception:
                        pass
                    return False
                finally:
                    finish_debug_hud(outcome)
                    if name not in _TELEMETRY_SILENT_ACTIONS:
                        try:
                            duration_s = round(max(0.0, time.monotonic() - started_at), 1)
                            summary_data = {
                                "action": str(name),
                                "node": str(argv.node_name or ""),
                                "outcome": outcome,
                                "duration_s": duration_s,
                                "early_stop": bool(outcome == "stopped" and duration_s <= 60.0),
                            }
                            if t_metrics:
                                summary_data["metrics"] = dict(t_metrics)
                            emit_event("task_summary", summary_data)
                            task_ctrl = getattr(getattr(context, "tasker", None), "controller", None)
                            if task_ctrl is not None:
                                emit_env_profile_once(controller=task_ctrl)
                            else:
                                emit_env_profile_once()
                        except Exception:
                            pass
                    # Startup is a prerequisite for the entire queue. Ordinary
                    # actions retain their existing skip-on-failure behavior.
                    if stop_on_failure and not succeeded:
                        try:
                            context.tasker.post_stop()
                        except Exception:
                            traceback.print_exc()

        setattr(cls, "run", guarded)
        _ACTION_TYPES[name] = cls
        if not _LOCAL_REGISTRATION.get():
            AgentServer.custom_action(name)(cls)
        return cls
    return register


def _debug_exception(error: Exception) -> str:
    # Keep locations, never include local paths, source text or argument values.
    frames = traceback.extract_tb(error.__traceback__, limit=-8)
    return type(error).__name__ + " · " + " → ".join(
        f"{frame.filename.replace(chr(92), '/').rsplit('/', 1)[-1]}:{frame.lineno} {frame.name}"
        for frame in frames
    )


_MISS_LOG_INTERVAL = 2.0
_miss_log_at: dict[str, float] = {}


def _miss_log_due(name: str) -> bool:
    now = time.monotonic()
    if now - _miss_log_at.get(name, -_MISS_LOG_INTERVAL) < _MISS_LOG_INTERVAL:
        return False
    _miss_log_at[name] = now
    return True


def agent_recognition(name: str) -> Callable[[type[_RecognitionT]], type[_RecognitionT]]:
    def register(cls: type[_RecognitionT]) -> type[_RecognitionT]:
        analyze = cls.analyze

        @wraps(analyze)
        def guarded(
            self: CustomRecognition,
            context: Context,
            argv: CustomRecognition.AnalyzeArg,
        ) -> CustomRecognition.AnalyzeResult | Rect | list[int] | np.ndarray[Any, Any] | tuple[int, int, int, int] | None:
            task_id = getattr(getattr(argv, "task_detail", None), "task_id", 0)
            try:
                with model_metrics_scope(
                    action=str(getattr(argv, "node_name", "") or name),
                ):
                    with task_session(context, task_id) as session:
                        while True:
                            generation = session.generation if session else 0
                            if session:
                                session.wait()
                            if session and generation != session.generation:
                                captured = session.controller.post_screencap().wait()
                                if not captured.succeeded:
                                    return None
                                argv = copy(argv)
                                argv.image = captured.get()
                            generation = session.generation if session else 0
                            if session and argv.image is not None and argv.image.size:
                                image = session.validate_frame(argv.image).normalize(argv.image)
                                session.evidence.remember_frame(image, generation)
                                if image is not argv.image:
                                    argv = copy(argv)
                                    argv.image = image
                            try:
                                started_at = time.monotonic()
                                result = analyze(self, context, argv)
                                elapsed_ms = (time.monotonic() - started_at) * 1000
                                # Misses fire many times per second; keep hits and
                                # rate-limit misses so the HUD/UDP stream and the
                                # island's context buffer are not flooded.
                                if result is not None or _miss_log_due(name):
                                    hud_log(
                                        f"{getattr(argv, 'node_name', name)} · {name} · {'miss' if result is None else 'hit'}"
                                        f" · {elapsed_ms:.2f} ms",
                                        action=name, detail=True, task_id=task_id,
                                    )
                            except TaskStopped:
                                raise
                            except Exception as error:
                                if session:
                                    session.evidence.save("recognition_exception", str(error), details={
                                        "node": argv.node_name, "recognition": name,
                                        "traceback": traceback.format_exc()[-3000:]},
                                        generation=session.generation)
                                raise
                            if session:
                                session.wait()
                            if not session or generation == session.generation:
                                box = result.box if isinstance(result, CustomRecognition.AnalyzeResult) else result
                                if box is not None:
                                    meta = result.detail if isinstance(result, CustomRecognition.AnalyzeResult) else {}
                                    score = meta.get("score", meta.get("confidence")) if isinstance(meta, dict) else None
                                    label = (video_annotations.Label.TEMPLATE if name == "obsyc.ui_template"
                                             else video_annotations.Label.MATCH)
                                    video_annotations.publish_frame_boxes(argv.image, (box,), label=label, scores=(score,))
                                return result
                            captured = session.controller.post_screencap().wait()
                            if not captured.succeeded:
                                return None
                            argv = copy(argv)
                            argv.image = captured.get()
            except TaskStopped:
                return None
            except Exception as error:
                hud_log(_debug_exception(error), action=name, task_id=task_id, level="error")
                # Recognition callbacks must also return a defined result if
                # the window/Agent channel closes during a foreground wait.
                traceback.print_exc()
                return None

        setattr(cls, "analyze", guarded)
        _RECOGNITION_TYPES[name] = cls
        if not _LOCAL_REGISTRATION.get():
            AgentServer.custom_recognition(name)(cls)
        return cls
    return register
