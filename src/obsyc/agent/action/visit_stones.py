"""Rebella's stone guessing during a combined neighbor visit."""

import cv2
import numpy as np

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified
from obsyc.agent.game_view import scale_bottom_anchored_roi


def _remaining(runtime, frame, hits):
    # Exclude the hammer on the left and the UID immediately below the digit.
    scale, _ = chat._runtime_scales(runtime)
    roi = scale_bottom_anchored_roi((1172, 656, 35, 42), scale)
    x, y, w, h = roi

    def read(results):
        values = set()
        for hit in results:
            left, top, width, height = hit.box
            if not (x <= left + width / 2 < x + w and y <= top + height / 2 < y + h):
                continue
            text = hit.text.strip()
            if text in ("0", "1", "2", "3"):
                values.add(int(text))
        return values.pop() if len(values) == 1 else None

    count = read(hits)
    if count is not None:
        return count
    return read(runtime.ocr(frame=frame, roi=roi, anchor="natural"))


def _tiles(frame, scale):
    # Empty slots are beige. Always check the detail name before submitting.
    low, high = np.zeros(3, np.uint8), np.full(3, 165, np.uint8)
    for row in range(7):
        y = round((159 + row * 69.5) * scale)
        for x in (99, 167, 235, 303):
            patch = frame[y - 20:y + 20, x - 20:x + 20, :3]
            if patch.size and cv2.countNonZero(cv2.inRange(patch, low, high)) > 65:
                yield x, y


def _finish(runtime, detector, clock, config, reason, *, on_menu=None):
    if not runtime.stopped and runtime.click(1222, 40, post_delay=0.7):
        if chat._wait_dialogue_exit(runtime, detector, clock=clock, timeout_s=15, visit_config=config, on_menu=on_menu):
            return True, reason
    return False, f"{reason}，未确认退出开石界面"


def _advance_after_prediction(runtime, detector, config, clock, *, on_menu=None):
    """Advance this round only. A cutscene without a bubble is not the HUD."""
    departed = False
    chose_open = False
    deadline = clock() + 75
    while not runtime.stopped and clock() < deadline:
        frame = runtime.capture()
        if chat._is_main_hud_safe(runtime, frame):
            return "hud" if chose_open else None
        # After prediction, the first button is the opening command even when its label is unreadable.
        reply_config = config if getattr(config, "visit_pause_replies", False) is True else None
        frame, state, waited = chat._visit_frame(
            runtime, detector, frame, reply_config, clock, affinity=True, commands=("帮我敲开",),
        )
        deadline += waited
        if waited:
            # Recheck the HUD and stone panel before advancing the animation.
            continue
        if runtime.stopped:
            break
        if not state.in_dialogue and runtime.find_text("猜石和开石", frame=frame, roi=(35, 0, 205, 80)):
            if departed:
                return "panel"
            runtime.sleep(0.3)
            continue
        departed = True
        if state.pills or state.choices:
            speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
            if speaker == "other":
                raise chat.visit_dialogue.NeedsUser("猜石对话对象已改变")
            # Never apply the first-reply rule to a returning friendship menu.
            if visit_menu._friendship_entries(state):
                if not chose_open:
                    return None
                if on_menu:
                    on_menu(frame, state)
                return "menu"
            boxes = state.pills or [c.box for c in state.choices]
            first = min(boxes, key=lambda box: (box[1], box[0]))
            if runtime.stopped:
                break
            clicked = click_verified(runtime, first, post_delay=0.75)
            if clicked is None:
                continue
            if not clicked:
                break
            chose_open = True
        else:
            # This point is outside both the stone grid and the prediction button.
            if runtime.stopped or runtime.click(640, 610, post_delay=0.6) is False:
                break
    return None


def _no_stones(text):
    return (("没什么能预猜" in text and ("身上" in text or "开石" in text))
            or ("开石的宝贝" in text and "回头再来" in text)
            or any(word in text for word in ("没有未知石料", "没有可以预猜的石料", "没有能开石的石料")))


def run_stones(runtime, detector, config, clock, before_submit, reopen, *, progress=None, on_menu=None):
    scale, horizontal = chat._runtime_scales(runtime)
    phase = "panel"
    deadline = clock() + 35
    previous = None
    candidates = []
    while not runtime.stopped and clock() < deadline:
        runtime.sleep(0.35)
        frame = runtime.capture()
        if frame.shape[:2] != (720, 1280) or horizontal < 0.999:
            return False, "猜石需要标准化 1280×720 画面"
        hits = runtime.ocr(frame=frame)
        labels = {chat._compact_text(h.text): h.box for h in hits}
        if runtime.stopped:
            break
        panel = any("猜石和开石" in t and b[0] < 230 and b[1] < 85 for t, b in labels.items())
        if not panel and _no_stones("".join(labels)):
            speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
            if speaker != "other" and not runtime.stopped:
                if progress:
                    progress(0 if previous is None else 4 - previous)
                runtime.log("【热贝尔】没有可用未知石料，结束猜石")
                if chat._wait_dialogue_exit(runtime, detector, clock=clock, timeout_s=15,
                                            visit_config=config, on_menu=on_menu):
                    return True, "无可用未知石料" if previous is None else "已开石，剩余未知石料不足"
                return False, "没有可用未知石料，未确认退出对话"
        if panel:
            if clock() + 2 >= deadline:
                return False, "无法确认剩余次数或石料状态"
            if not any("可开石次数" in t and b[0] > 1000 for t, b in labels.items()):
                continue
            left = _remaining(runtime, frame, hits)
            if left is None:
                continue
            if progress:
                progress(3 - left)
            if not left:
                return _finish(runtime, detector, clock, config, "今日开石次数已用完", on_menu=on_menu)
            if previous is not None and left >= previous:
                # Wait for the updated counter before allowing a second submission.
                continue
            if phase != "select":
                candidates = list(_tiles(frame, scale))
            elif "未知石料" in labels:
                x, y, _, _ = labels["未知石料"]
                button = labels.get("预猜石料")
                if not (375 < x < 620 and 150 < y < 240 and button
                        and 400 < button[0] < 600 and 360 < button[1] < 465):
                    continue
                runtime.log(f"【热贝尔】今日剩余 {left} 次，预猜未知石料")
                if not before_submit():
                    return False, "已停止预猜"
                clicked = click_verified(runtime, button, post_delay=0.9)
                if clicked is None:
                    continue
                if not clicked:
                    return False, "预猜提交状态未知，不重复点击"
                result = _advance_after_prediction(runtime, detector, config, clock,
                                                   on_menu=on_menu if left == 1 else None)
                if result is None or runtime.stopped:
                    return False, "已提交预猜，未确认对话结束，不重复提交"
                previous = left
                if result in ("hud", "menu"):
                    if progress:
                        progress(4 - left)
                    if left == 1:
                        return True, "今日开石次数已用完"
                    ok, reason = reopen()
                    if not ok:
                        return False, reason
                phase = "panel"
                candidates.clear()
                deadline = clock() + 35
                continue
            elif not any(375 < b[0] < 620 and 150 < b[1] < 240 for b in labels.values()):
                continue
            if not candidates:
                return _finish(runtime, detector, clock, config, "未找到可用未知石料", on_menu=on_menu)
            if not runtime.click(*candidates.pop(0), post_delay=0.75):
                return False, "选取石料失败"
            phase = "select"
            continue

        frame, state, waited = chat._visit_frame(runtime, detector, frame, config, clock, affinity=True)
        deadline += waited
        if state.in_dialogue and not state.waiting_dots:
            if chat._plain_dialogue(state):
                chat._advance_bubble(runtime, state)
                continue
            speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
            if speaker == "other" or runtime.stopped:
                return False, "猜石对话已中断"
    return False, "猜石中断或等待选石超时"
