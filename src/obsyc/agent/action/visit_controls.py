"""Visit controls. F5 stays on the stack. F6 and F7 end exactly one attempt."""

from __future__ import annotations

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action import visit_matrix as matrix
from obsyc.agent.action.visit_exit import return_to_hud
from obsyc.agent.action.visit_overlay import (
    DONE, EXITING_ACTIONS, PENDING, RETRY, VisitOverlay, action_label, paused_actions,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.task_control import TaskStopped, active_session, task_time


class _RecheckFrame(Exception):
    """No input was sent. The button must be located again on a fresh frame."""


class VisitRuntime(Runtime):
    """Keep F5 on the current call stack. Only retry and advance unwind the interaction."""

    overlay: VisitOverlay | None = None
    manual_command: str | None = None

    visit_ledger: matrix.Ledger | None = None
    refresh_after_pause = False
    _checking_click = False
    verify_after_pause = False
    last_visit_frame = None

    @property
    def has_command(self):
        return self.manual_command is not None

    def take_command(self):
        command, self.manual_command = self.manual_command, None
        return command

    def capture(self, *, stop_on_bad_frame=True):
        # Retain just the latest observation, before the pause UI changes the screen.
        self.check_stopped()
        self.refresh_after_pause = False
        self.last_visit_frame = super().capture(stop_on_bad_frame=stop_on_bad_frame)
        return self.last_visit_frame

    def _controls_active(self):
        # The request task relabels "done" as "accepted" without changing its key.
        return self.overlay is not None and "pause" in dict(self.overlay.panel.actions)

    def _pause_in_place(self, overlay: VisitOverlay) -> str | None:
        panel = overlay.panel
        actions = paused_actions(panel.actions)
        if panel.actions == EXITING_ACTIONS:
            hint = "继续后执行原退出指令"
        elif "retry" in dict(panel.actions):
            hint = "重做或完成会自动退出对话"
        else:
            hint = "可能已提交，不可重做"
        session = active_session()
        started = session.begin_pause() if session else None
        try:
            if session:
                session.release_inputs()
            overlay.show(panel.title, f"已暂停 · 可原地继续\n{hint}", actions)
            # Only poll cancellation and the overlay. Normal waits would re-enter
            # the pause controls or wait for the game to regain focus.
            while not super().stopped and not overlay.closed.is_set():
                command = overlay.command(timeout=0.08)
                if command not in dict(actions):
                    continue
                if self.visit_ledger is not None and not self.visit_ledger.valid():
                    raise TaskStopped("暂停期间账号或日期已变化")
                if command != "continue":
                    return command
                self.refresh_after_pause = True
                self.verify_after_pause = True
                overlay.show(panel.title, panel.detail, panel.actions)
                return None
            raise TaskStopped("暂停期间任务停止或悬浮窗已关闭")
        finally:
            if session and started is not None:
                session.end_pause()

    def _poll_controls(self, timeout=0.0):
        if self.overlay and not self.has_command and self._controls_active():
            command = self.overlay.command(timeout)
            if not command or command not in dict(self.overlay.panel.actions):
                return False
            if command == "pause":
                command = self._pause_in_place(self.overlay)
            if command:
                self.manual_command = command
        return self.has_command

    @property
    def stopped(self):
        return super().stopped or self._poll_controls()

    def sleep(self, seconds):
        # Keep the session's focus-aware clock and cancellation checks, but let
        # overlay input wake long animation and navigation delays immediately.
        if not self._controls_active():
            return super().sleep(seconds)
        self._sync_session_background()
        deadline = task_time.monotonic() + seconds
        while True:
            self.check_stopped()
            remaining = deadline - task_time.monotonic()
            if remaining <= 0:
                return
            if self._poll_controls(min(0.05, remaining)):
                raise TaskStopped("切换当前友邻互动")

    def _foreground_guard(self, *, require_foreground=False):
        self.check_stopped()
        super()._foreground_guard(require_foreground=require_foreground)
        self.check_stopped()
        # Runtime.click polls us one last time before dispatching input. A pause
        # here invalidates the caller's coordinates even after its own checks.
        if self._checking_click:
            self._checking_click = False
            if self.refresh_after_pause:
                raise _RecheckFrame


def click_verified(runtime, box, *, post_delay) -> bool | None:
    """None only before dispatch. Never retry on a pause during the post-click delay."""
    if visit_menu._stale_frame(runtime):
        return None
    if isinstance(runtime, VisitRuntime):
        runtime._checking_click = True
    try:
        return runtime.click_box(box, post_delay=post_delay) is not False
    except _RecheckFrame:
        return None
    finally:
        if isinstance(runtime, VisitRuntime):
            runtime._checking_click = False


def _save_dialogue(runtime, detector, title, exc):
    if runtime.stopped:
        return
    frame = runtime.last_visit_frame if isinstance(runtime, VisitRuntime) else None
    if frame is None:
        frame = runtime.capture()
    chat.visit_dialogue.save_dialogue(
        runtime, frame, title, exc, lambda: chat._inspect_frame(runtime, detector, frame).choices,
    )


def resolve_interruption(runtime, detector, ledger, title, exc, *, protected=False, recovery=False, requested=None, config=None):
    """Resolve a command or exception after the old interaction has unwound."""
    overlay = runtime.overlay if isinstance(runtime, VisitRuntime) else None
    if runtime.stopped or not ledger.valid():
        return None
    if exc:
        _save_dialogue(runtime, detector, title, exc)
    if not overlay or overlay.closed.is_set():
        runtime.log(f"【{title}】{exc or '手动暂停'}，悬浮窗不可用，停止访问")
        return None
    if recovery:
        actions = (("resume", "继续退出"),)
    elif protected:
        actions = (PENDING, DONE)
    else:
        actions = (RETRY, DONE)
    hint = str(exc or "手动暂停") if recovery or not protected else "可能已提交，禁止重做"
    if recovery and requested in ("done", "pending", "retry"):
        requested = "resume"
    while not runtime.stopped and ledger.valid() and not overlay.closed.is_set():
        if requested in dict(actions):
            command, requested = requested, None
        else:
            watch_lines = bool(exc and detector is not None and config is not None)
            detail = "无选项对白自动推进 · 选择操作后退出" if watch_lines else "选择操作后自动退出对话"
            overlay.show(title, f"已暂停 · {hint}\n{detail}", actions)
            runtime.log(f"【{title}】已暂停 · {hint}。选择操作后会自动退出对话。")
            while not runtime.stopped and ledger.valid() and not overlay.closed.is_set():
                command = overlay.command(timeout=0.25)
                if command in dict(actions):
                    break
                # A player can answer the other speaker while the task awaits a
                # decision. F5's explicit pause is separate and never sends input.
                if watch_lines and not command:
                    frame = runtime.capture()
                    state = chat._inspect_frame(runtime, detector, frame)
                    if (chat._plain_dialogue(state) and chat._find_text_input_cancel_box(runtime, frame) is None
                            and ledger.valid() and not overlay.closed.is_set()):
                        chat._advance_bubble(runtime, state)
            else:
                return None
        label = action_label(title, (command, dict(actions)[command])).rstrip("→")
        if return_to_hud(runtime, detector, config, ledger=ledger, overlay=overlay, title=title, command_label=label):
            overlay.show(title, "已退出对话")
            runtime.log(f"【{title}】{label}", detail=True)
            return command
        overlay.show(title, "未能确认主画面")
        hint = "未能退出，请处理当前界面后再试"
    return None
