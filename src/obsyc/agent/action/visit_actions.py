"""Perform one interaction in a verified dialogue. No movement or scheduling."""

from obsyc.agent.action import visit_abilities as abilities
from obsyc.agent.action.visit_dialogue import NeedsUser
from obsyc.agent.action.visit_requests import accept_request
from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified
from obsyc.agent.action import visit_matrix as matrix


def _result_status(key, ok, reason, submitted):
    if not ok and reason.startswith("明确失败"):
        return "失败"
    if ok and submitted and "次数已用完" in reason:
        return "完成"
    if "已达上限" in reason or "次数已用完" in reason:
        return "已达上限"
    if (not ok and submitted) or (key == "special" and "未检测到成功提示" in reason):
        return "待核实"
    if ok and not submitted and key == "special":
        return "跳过"
    return "完成" if ok else "失败"


def _invite(runtime, detector, config, clock, valid):
    """Confirm an outing once and leave the companion active."""
    deadline = clock() + 40
    phase = "menu"
    verified = False
    previous = ()
    while not runtime.stopped and valid() and clock() < deadline:
        frame = runtime.capture()
        frame, state, waited = chat._visit_frame(runtime, detector, frame, config, clock, commands=("跟我一起来",))
        deadline += waited
        if not state.in_dialogue:
            if chat._is_main_hud_safe(runtime, frame):
                if phase == "confirmed":
                    return True, "已确认邀请并返回主界面"
                return False, "未确认邀请"
            runtime.sleep(chat.POLL_INTERVAL_S)
            continue
        if state.waiting_dots:
            runtime.sleep(chat.WAITING_DOTS_SLEEP_S)
            continue
        if chat._plain_dialogue(state):
            chat._advance_bubble(runtime, state)
            continue
        speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
        if speaker == "other":
            raise NeedsUser("邀请对象不匹配")
        verified |= speaker == "match"
        if runtime.stopped or not valid():
            break
        if visit_menu._stale_frame(runtime):
            continue
        if not verified:
            runtime.sleep(chat.WAITING_DOTS_SLEEP_S)
            continue
        if not state.choices:
            runtime.sleep(chat.POLL_INTERVAL_S)
            continue
        labels = tuple(chat.visit_dialogue.label(c.text) for c in state.choices)
        if labels == previous:
            runtime.sleep(chat.POLL_INTERVAL_S)
            continue
        if any(t in ("原地等我", "跟紧我", "自由活动", "退出邀约", "先玩到这") for t in labels):
            return True, "该友邻已在同行"
        if phase == "confirmed":
            if visit_menu._visit_menu(state):
                return False, "已点击邀请，未确认同行"
            raise NeedsUser("邀请后出现未知选项")
        wanted = {"跟我一起来"} if phase == "invite" else {"走一起去玩吧", "一起去玩吧", "一起去玩", "邀你同行"}
        next_phase = "confirmed" if phase == "invite" else "invite"
        matches = [item for item, key in zip(state.choices, labels) if key in wanted]
        if not matches and phase == "menu":
            matches = [item for item, key in zip(state.choices, labels) if key in visit_menu._VISIT_SUBMENU]
            next_phase = "submenu"
        if len(matches) != 1:
            if visit_menu._visit_menu(state):
                return False, "当前菜单没有可用的同行邀请"
            raise NeedsUser("未识别到唯一的同行邀请选项")
        clicked = click_verified(runtime, matches[0].box, post_delay=chat.CHOICE_CLICK_DELAY_S)
        if clicked is None:
            continue
        if not clicked:
            raise NeedsUser("未确认邀约点击")
        previous, phase = labels, next_phase
    return False, "邀请同行超时或已停止"


def execute(runtime, detector, visit, ledger, clock, key, remaining, *, nearby, before_submit, give_gift,
            affinity_open=False):
    config = visit.config
    name = config.target_name
    next_in_menu = any(k in ("special", "chat") or (k == "gift" and visit.candidates) for k in remaining)
    reuse_dialogue = False
    if key == "request":
        for attempt in range(2):
            result, reason, in_menu = accept_request(
                runtime, detector, config, clock, before_submit, ledger.valid,
                expected=visit.expected_nickname, call_name=visit.call_name, enter_affinity=next_in_menu,
            )
            if attempt or result is not None or in_menu or runtime.stopped or not ledger.valid():
                break
            runtime.log(f"【{name}】开场对白已结束，再次交谈以打开好感菜单")
            if nearby() != "in_dialogue":
                break
        reuse_dialogue = in_menu and any(k != "gift" or visit.candidates for k in remaining)
    elif key == "invite":
        ok, reason = _invite(runtime, detector, config, clock, ledger.valid)
    elif key == "special":
        def retain_menu(frame, state):
            nonlocal reuse_dialogue
            if not state.choices or state.waiting_dots:
                return False
            if not visit_menu._friendship_entries(state):
                return False
            if chat._check_dialogue_speaker(runtime, frame, config.target_candidates)[0] != "match":
                return False
            reuse_dialogue = not runtime.stopped and ledger.valid() and not visit_menu._stale_frame(runtime)
            return reuse_dialogue

        ok, reason = abilities.run_special(
            runtime, detector, config, clock, matrix.canonical(name), before_submit, nearby=nearby,
            progress=ledger.note_stones if matrix.canonical(name) == "热贝尔" else None,
            on_menu=retain_menu if next_in_menu else None,
        )
    elif key == "chat":
        keep_menu = bool(visit.candidates) and "gift" in remaining
        for attempt in range(2):
            progress = chat._run_dialogue_session(
                runtime, detector, config, completed_rounds=0, consecutive_unavailable=0,
                clock=clock, hold_menu=keep_menu, start_in_affinity=affinity_open and not attempt,
                expected_nickname=visit.expected_nickname, call_name=visit.call_name,
            )
            if (attempt or getattr(progress, "ended_before_chat", False) is not True
                    or runtime.stopped or not ledger.valid()):
                break
            runtime.log(f"【{name}】普通对话不计入闲聊，再次尝试打开好感菜单")
            if nearby(seeking_chat=True) != "in_dialogue":
                break
        ok = progress.completed_rounds == 1
        # Never reuse a failed chat's submenu, even if its gift button is visible.
        reuse_dialogue = keep_menu and ok
        reason = progress.exit_reason or ("闲聊完成" if ok else "无法闲聊")
    else:
        ok, reason = give_gift(
            runtime, detector, config, visit.candidates, clock, visit.strategy,
            before_submit=before_submit, ledger=ledger,
        )
    return result if key == "request" else ok, reason, reuse_dialogue
