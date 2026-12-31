"""Neighbor ability dialogues, including verification before spending items."""

from functools import lru_cache

import cv2
import numpy as np

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified
from obsyc.agent.action.visit_result import AbilityResult
from obsyc.agent.action.visit_quiz import run_quiz
from obsyc.agent.action.visit_stones import run_stones


def _doll_slots(frame, submit, scale):
    """Locate the two selected-card minus badges relative to 提交创想卡."""
    x, y, w, h = submit
    center = x + w // 2
    top = y + h // 2

    def patch(dx, dy, width, height):
        left = center + dx
        upper = top + round(dy * scale)
        return frame[upper:upper + round(height * scale), left:left + width, :3]

    orange_low = np.array([25, 65, 205], np.uint8)
    orange_high = np.array([135, 175, 255], np.uint8)
    occupied = []
    for dx in (-47, 29):
        badge = patch(dx - 14, 40, 28, 26)
        orange = cv2.inRange(badge, orange_low, orange_high)
        occupied.append(cv2.countNonZero(orange) > 115 * scale)
    # Disabled 确定 has dim lettering. Both selected slots must also be present.
    label = patch(-72, 137, 56, 32)
    bright = cv2.inRange(label, np.array([175, 225, 235], np.uint8), np.full(3, 255, np.uint8))
    return tuple(occupied), cv2.countNonZero(bright) > 85 * scale


def _exchange_doll(runtime, detector, clock, before_submit, config=None, *, on_menu=None):
    deadline = clock() + 50
    first = second = None
    attempts = 0
    last_click = 0
    ready_frames = 0
    scale, hs = chat._runtime_scales(runtime)
    while not runtime.stopped and clock() < deadline:
        runtime.sleep(0.3)
        frame = runtime.capture()
        if frame.shape[:2] != (720, 1280) or hs < 0.999:
            return False, "兑换玩偶需要标准化 1280×720 画面"
        hits = runtime.ocr(frame=frame)
        labels = {chat._compact_text(hit.text): hit.box for hit in hits}
        submit = labels.get("提交创想卡")
        if not submit or "兑换玩偶" not in labels:
            ready_frames = 0
            if not attempts and not submit and "兑换玩偶" not in labels:
                deadline += _advance_doll_dialogue(runtime, detector, frame, config, clock)
            continue
        x, y, w, h = submit
        if not (1150 <= x + w // 2 <= 1230 and 420 <= y + h // 2 <= 545):
            continue
        slots, enabled = _doll_slots(frame, submit, scale)
        if runtime.stopped:
            return False, "任务已停止"
        if not attempts:
            if any(slots) or enabled:
                return False, "已有选卡，停止自动兑换"
            heading = next((box for text, box in labels.items() if text.endswith("创想卡") and box[0] < 150), None)
            if not heading:
                continue
            left, top, _, height = heading
            if not (55 <= left <= 105 and 80 <= top <= 155):
                continue
            row_y = top + height // 2 + round(47 * scale)
            # The first two tiles are 68 pixels apart. Stay clear of the minus buttons.
            first = (90, row_y - 6, 16, 14)
            second = (158, row_y - 6, 16, 14)
            box = first
        elif all(slots) and enabled and attempts >= 2:
            confirm = labels.get("确定")
            if not confirm or abs(confirm[0] + confirm[2] / 2 - (x + w / 2 - 45)) > 18:
                continue
            if abs(confirm[1] + confirm[3] / 2 - (y + h / 2 + 153 * scale)) > 15:
                continue
            ready_frames += 1
            if ready_frames < 2:
                continue
            if not before_submit():
                return False, "已停止兑换"
            clicked = click_verified(runtime, confirm, post_delay=0.8)
            if clicked is None:
                ready_frames = 0
                continue
            if not clicked:
                return False, "兑换提交状态未知，不重复确认"
            break
        elif slots == (True, False) and not enabled and attempts == 1:
            box = second
        elif slots == (True, False) and not enabled and attempts == 2 and clock() - last_click >= 2:
            box = first
        else:
            ready_frames = 0
            continue
        if box is None or runtime.stopped or runtime.click_box(box, post_delay=0.6) is False:
            return False, "选卡未完成"
        attempts += 1
        last_click = clock()
    else:
        return False, "未核实两张创想卡，未提交兑换"

    result = AbilityResult(runtime, "兑换玩偶")
    if chat._wait_dialogue_exit(runtime, detector, clock=clock, timeout_s=30, observe=result.observe,
                                visit_config=config, on_menu=on_menu):
        return result.finish()
    return False, "兑换已提交，未确认对话结束，不重复兑换"


def _advance_doll_dialogue(runtime, detector, frame, config, clock):
    frame, state, waited = chat._visit_frame(runtime, detector, frame, config, clock, affinity=True)
    if runtime.stopped or not state.in_dialogue:
        return waited
    exit_choice = next((c for c in state.choices if chat._is_exit_text(c.text)), None)
    if exit_choice:
        runtime.click_box(exit_choice.box, post_delay=chat.CHOICE_CLICK_DELAY_S)
    elif chat._plain_dialogue(state):
        chat._advance_bubble(runtime, state)
    return waited


SPECIAL_STEPS = {
    name: (words[0], "我来选一个") if name == "多杰朗" else (words[0],)
    for name, words in visit_menu.ABILITY_KEYWORDS.items()
}


@lru_cache(maxsize=2)
def _entry_icon(target):
    from obsyc.agent.daily.runtime import RESOURCE

    try:
        with np.load(RESOURCE / "neighbor_icons.npz", allow_pickle=False) as icons:
            return icons[target]
    except (OSError, KeyError, ValueError):
        return None


def _icon_entry(runtime, frame, state, target):
    """Only restore a missing or fragmentary label next to a unique ability icon."""
    if target not in ("多杰朗", "热贝尔") or not state.pills or not isinstance(frame, np.ndarray):
        return None
    icon = _entry_icon(target)
    if icon is None:
        return None
    vs, hs = chat._runtime_scales(runtime)
    icon = cv2.resize(icon, (round(27 * hs), round(23 * vs)))
    matches = []
    for box in state.pills:
        x, y, _, h = box
        cx, cy = x - round(27 * hs), y + h // 2
        region = frame[max(0, cy - icon.shape[0] // 2 - 6):cy + icon.shape[0] // 2 + 8,
                       max(0, cx - icon.shape[1] // 2 - 6):cx + icon.shape[1] // 2 + 8, :3]
        if any(a < b for a, b in zip(region.shape, icon.shape)):
            continue
        score = cv2.matchTemplate(region, icon, cv2.TM_CCOEFF_NORMED).max()
        if score < 0.84:
            continue
        labels = [chat.visit_dialogue.label(c.text) for c in state.choices
                  if y <= c.box[1] + c.box[3] // 2 <= y + h]
        fragments = ("帽", "买") if target == "多杰朗" else ("猜", "石")
        if any(label and (any(w in label for w in visit_menu._ENTRY_BLOCKERS)
                          or not any(w in label for w in fragments)) for label in labels):
            continue
        matches.append(chat.ChoiceItem(visit_menu.ABILITY_KEYWORDS[target][0], box))
    return matches[0] if len(matches) == 1 else None


def _open_special(runtime, detector, config, clock, target, before_submit):
    """Select each dialogue choice once, after verifying the speaker."""
    verified = False
    keywords = visit_menu.ABILITY_KEYWORDS[target]

    def entry_icon(frame, state):
        return _icon_entry(runtime, frame, state, target)

    for step in ("我有事找你", *SPECIAL_STEPS[target]):
        deadline = clock() + 30
        while not runtime.stopped and clock() < deadline:
            frame = runtime.capture()
            if target == "哈佩诺" and chat._runtime_scales(runtime)[1] < 0.999:
                return False, "超宽屏暂不支持交通问答，未进入答题"
            frame, state, waited = chat._visit_frame(
                runtime, detector, frame, config, clock, affinity=step != "我有事找你", commands=(step,),
                entry_icon=entry_icon if step in ("我有事找你", keywords[0]) else None,
            )
            deadline += waited
            if not state.in_dialogue or (state.waiting_dots and not state.choices):
                runtime.sleep(chat.POLL_INTERVAL_S)
                continue
            if chat._plain_dialogue(state):
                chat._advance_bubble(runtime, state)
                continue
            speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
            if speaker == "other":
                return False, "友邻能力对话对象不匹配"
            verified |= speaker == "match"
            if runtime.stopped:
                return False, "任务已停止"
            entry = None
            if verified and step in ("我有事找你", keywords[0]):
                entry = visit_menu._unique_entry(state.choices, keywords) or _icon_entry(runtime, frame, state, target)
            if step == "我有事找你":
                if entry:
                    # Already in the submenu. Recheck the entry on a fresh frame.
                    break
                choices = [c for c in state.choices if chat._is_submenu_text(c.text)]
            elif step == keywords[0]:
                choices = [entry] if entry else []
            else:
                choices = [c for c in state.choices if chat._reply_key(c.text) == step]
            if verified and len(choices) == 1:
                if step == "我来选一个" and not before_submit():
                    return False, "已停止购买"
                clicked = click_verified(runtime, choices[0].box, post_delay=chat.CHOICE_CLICK_DELAY_S)
                if clicked is None:
                    verified = False
                    continue
                runtime.log(f"【{target}】{choices[0].text}")
                if not clicked:
                    return False, f"未确认点击「{step}」，停止友邻能力"
                break
            runtime.sleep(chat.POLL_INTERVAL_S)
        else:
            return False, f"未完成「{step}」，停止友邻能力"

    return True, ""


def run_special(runtime, detector, config, clock, target, before_submit, *, nearby, progress=None, on_menu=None):
    def open_menu():
        return _open_special(runtime, detector, config, clock, target, before_submit)

    ok, reason = open_menu()
    if not ok:
        return False, reason
    if target == "哈佩诺":
        return run_quiz(runtime, detector, clock, before_submit, config, on_menu=on_menu)
    if target == "热贝尔":
        def reopen():
            if nearby() != "in_dialogue":
                return False, "未能重新与热贝尔对话"
            return open_menu()

        return run_stones(runtime, detector, config, clock, before_submit, reopen, progress=progress,
                          on_menu=on_menu)
    if target == "绵朵莉":
        return _exchange_doll(runtime, detector, clock, before_submit, config, on_menu=on_menu)
    result = AbilityResult(runtime, "买帽子")
    if not chat._wait_dialogue_exit(runtime, detector, clock=clock, timeout_s=25, observe=result.observe,
                                    visit_config=config, on_menu=on_menu):
        return False, "已选择帽子盲盒，未确认对话结束，不重复购买"
    return result.finish()
