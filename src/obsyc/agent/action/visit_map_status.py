"""Read only the selected neighbor card, never the portrait strip or world labels."""

import cv2
import numpy as np

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_matrix as matrix


def read_card(runtime, frame, roster):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    vs, hs = chat._runtime_scales(runtime)
    h, w = frame.shape[:2]
    # Right anchored, vertically centred panel in the 1280 x 720 game view.
    x = round(w * (1 - 270 * hs / 1280))
    top = round(h * (360 - 40 * vs) / 720)
    bottom = round(h * (360 + 200 * vs) / 720)
    if not (0 <= x < w and 0 <= top < bottom <= h):
        return None
    card = cv2.resize(frame[top:bottom, x:], (270, 240), interpolation=cv2.INTER_AREA)
    white = cv2.inRange(card, np.array((160, 212, 225)), np.array((246, 255, 255)))
    # Search button and the gold intimacy line must both be visible before OCR.
    if np.mean(white[194:220, 160:210]) < 190:
        return None
    gold = cv2.inRange(card[79:104, 42:218], np.array((50, 165, 205)), np.array((170, 246, 255)))
    if cv2.countNonZero(gold) < 100:
        return None
    states = {}
    for task, y in (("chat", 128), ("gift", 158)):
        icon = card[y-9:y+9, 84:108]
        yellow = cv2.inRange(icon, np.array((40, 195, 215)), np.array((148, 255, 255)))
        # A tick has a raised right tip, a lower centre and a dark outline.
        for contour in cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            left, start, width, height = cv2.boundingRect(contour)
            if not (10 <= width <= 18 and 7 <= height <= 14 and cv2.contourArea(contour) >= 32):
                continue
            mark = yellow[start:start+height, left:left+width]
            if (mark[:3, -5:].any() and not mark[:2, :4].any()
                    and mark[-2:, 3:9].any() and np.min(icon[:, :, 2]) < 115):
                states[task] = "完成"
                break
        if (task not in states and cv2.countNonZero(yellow) < 6
                and cv2.countNonZero(white[y-11:y+6, 82:105]) > 40
                and cv2.countNonZero(white[y-13:y+4, 106:178]) > 65):
            states[task] = "未执行"
    if not states:
        return None
    roi = (round(1280 - 260 * hs), round(360 - 24 * vs), round(230 * hs), round(48 * vs))
    names = {matrix.canonical(chat._compact_text(hit.text)) for hit in runtime.ocr(frame=frame, roi=roi, anchor="world")}
    names.discard("")
    if len(names) != 1 or not names.issubset(roster):
        return None
    return names.pop(), states


def sync_card(runtime, ledger, card):
    if not card or runtime.stopped or not ledger.valid():
        return
    name, states = card

    def edit(data):
        row = data["days"][ledger.day].setdefault(name, {})
        changed = False
        for task, status in states.items():
            old = row.get(task, {})
            # Never erase a manual result or interrupt an active submission.
            if old and (status != "完成" or old.get("status") in ("完成", "已达上限") or old.get("reservation")):
                continue
            row[task] = {"status": status, "reason": "地图友邻卡片"}
            changed = True
        return changed

    if ledger.update(edit):
        runtime.log(f"【{name}】地图核对 · " + " · ".join(
            matrix.TASKS[k] + v for k, v in states.items()))
