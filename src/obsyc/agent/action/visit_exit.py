"""One exit boundary for ordinary completion and explicit retry/advance."""

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_dialogue import NeedsUser
from obsyc.agent.action.visit_overlay import EXITING_ACTIONS
from obsyc.agent.task_control import task_time


def _visit_panel_open(runtime, frame):
    titles = [chat._compact_text(h.text) for h in runtime.ocr(frame=frame, roi=(0, 0, 345, 85))]
    return any(t.startswith(("赠礼", "兑换玩偶", "猜石和开石")) for t in titles)


def _leave_reply(runtime, frame, state, config):
    """Leaving never starts another activity or guesses an unrecognized reply."""
    leave = visit_menu._visit_exit_choice(state)
    if leave or config is None or config.visit_pause_replies:
        return leave
    if not state.choices or len(state.choices) != len(state.pills) or not all(c.is_pill for c in state.choices):
        return None
    try:
        chat.visit_dialogue.check_minigame(state.choices)
        event = chat.visit_dialogue.event_reply(runtime, frame, state.choices)
    except NeedsUser:
        return None
    if event:
        return event
    reply = chat.visit_dialogue.casual_reply(config.target_name, state.choices)
    if reply and chat._check_dialogue_speaker(runtime, frame, config.target_candidates)[0] == "match":
        return reply[0]
    return None


def return_to_hud(runtime, detector, config=None, *, ledger=None, overlay=None, title="", command_label=""):
    """Only a stable overworld allows a new interaction.

    A manual command is already chosen. During its exit the only permitted
    control is pause/continue. An ordinary exit retains the live task buttons.
    """
    def active():
        return (not runtime.stopped and (ledger is None or ledger.valid())
                and (overlay is None or not overlay.closed.is_set()))

    explicit = bool(command_label)
    actions = EXITING_ACTIONS if explicit else (overlay.panel.actions if overlay else ())
    detail = f"正在退出对话 · {command_label}\n确认主画面后自动继续" if explicit else "正在结束本项互动"

    def show(message):
        if overlay:
            overlay.show(title, message, actions)

    show(detail)
    stable = misses = closes = attempts = 0
    last_choice = None
    last_click_at = float("-inf")
    manual = False
    deadline = task_time.monotonic() + 18
    while active():
        frame = runtime.capture()
        state = chat._inspect_frame(runtime, detector, frame)
        modal = chat._find_text_input_cancel_box(runtime, frame) is not None
        if not active():
            return False
        if visit_menu._stale_frame(runtime):
            stable = 0
            continue
        if not modal and not state.in_dialogue and chat._is_main_hud_safe(runtime, frame):
            stable += 1
            if stable >= 2:
                if not active():
                    return False
                if not visit_menu._stale_frame(runtime):
                    return True
                stable = 0
            runtime.sleep(0.08)
            continue
        stable = 0
        has_buttons = state.in_dialogue and not state.waiting_dots and bool(state.pills or state.choices)
        choice = _leave_reply(runtime, frame, state, config) if has_buttons and not modal else None
        # Keep F6/F7 pending during a manual answer. No blind skip, purchase,
        # nickname change, or hand-in, even with the "last option" policy.
        if modal or (has_buttons and not choice):
            if not manual:
                if not explicit:
                    if modal:
                        raise NeedsUser("退出前出现文本输入框")
                    chat.visit_dialogue.check_minigame(state.choices)
                if not explicit and config is None:
                    return False
                if config and not config.visit_pause_replies and not modal:
                    chat.visit_dialogue.save_dialogue(
                        runtime, frame, title or config.target_name, "退出时未识别的选项", lambda: state.choices,
                    )
                after = f"处理后自动退出并{command_label}" if explicit else "处理后自动继续"
                show(f"请在游戏中处理当前选项\n{after}")
                runtime.log(f"【友邻任务】请在游戏中处理当前选项，{after}")
                manual = True
            runtime.sleep(0.25)
            continue
        if manual:
            show(detail)
            deadline = task_time.monotonic() + 18
            manual = False
            # Re-scan after the reply fades. The next menu may be animating in.
            runtime.sleep(0.15)
            continue
        if not active():
            return False
        if chat._plain_dialogue(state) and not modal:
            # Long closing dialogue is progress, not time spent searching for the HUD.
            deadline = task_time.monotonic() + 18
        if task_time.monotonic() >= deadline:
            return False
        if visit_menu._stale_frame(runtime):
            continue
        if not state.in_dialogue:
            # No dialogue is not sufficient evidence of the overworld. Only
            # the three known unsubmitted inventory panels have this close X.
            misses += 1
            if misses >= 8:
                return False
            if closes < 2 and _visit_panel_open(runtime, frame) and active() and not visit_menu._stale_frame(runtime):
                runtime.click_hud(1222, 39, post_delay=0.7)
                closes += 1
            else:
                runtime.sleep(0.4)
            continue
        misses = 0
        if choice:
            signature = chat.visit_dialogue.label(choice.text)
            now = task_time.monotonic()
            if signature == last_choice and (now - last_click_at < 1 or not visit_menu._visit_exit_choice(state)):
                runtime.sleep(chat.POLL_INTERVAL_S)
                continue
            attempts = attempts + 1 if signature == last_choice else 1
            if attempts > chat.MAX_CONSECUTIVE_SAME_EXIT_CLICKS:
                return False
            last_choice, last_click_at = signature, now
            runtime.click_box(choice.box, post_delay=chat.CHOICE_CLICK_DELAY_S)
        elif state.waiting_dots or not state.has_bubble:
            runtime.sleep(chat.WAITING_DOTS_SLEEP_S)
        else:
            chat._advance_bubble(runtime, state)
    return False
