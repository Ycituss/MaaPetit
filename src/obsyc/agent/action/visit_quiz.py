"""Harpeno's daily traffic quiz. Match text even when the game shuffles choices."""

import json
from datetime import datetime
from functools import lru_cache

import cv2

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified
from obsyc.agent.action.visit_result import AbilityResult
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.diagnostics import diagnostic_image


@lru_cache(maxsize=1)
def _bank():
    return json.loads((RESOURCE / "traffic_quiz.json").read_text(encoding="utf8"))["rules"]


def _panel_button(hits, label):
    # The same button below answer C changes from 我再想想 to 我学会了.
    boxes = []
    for hit in hits:
        x, y, w, h = hit.box
        if x + w / 2 >= 800 and 460 < y + h / 2 < 620 and chat._reply_key(hit.text) == label:
            boxes.append(hit.box)
    return boxes[0] if len(boxes) == 1 else None


def _read_panel(hits, vertical_scale):
    defer = _panel_button(hits, "我再想想")
    if not defer:
        return None
    bottom = defer[1] + defer[3] / 2
    # Measure from the detected button. MatchWidth scales the row spacing
    # on 16:10, regardless of whether the panel is centred or bottom-aligned.
    groups = [[], [], [], []]
    for hit in hits:
        x, top, w, h = hit.box
        if x + w / 2 < 800 or x < defer[0] - 226 or x > defer[0] + 190:
            continue
        y = top + h / 2
        distance = (bottom - y) / vertical_scale
        for group, center in zip(groups, (357, 262, 171, 81)):
            if abs(distance - center) < 41:
                group.append((round(y / 10), x, chat._reply_key(hit.text), hit.box))
                break
    lines = ["".join(item[2] for item in sorted(group)) for group in groups]
    if not all(lines):
        return defer, None
    matches = [answer for key, answer in _bank() if key in lines[0]]
    if len(matches) != 1:
        return defer, None
    rows = [i for i in range(1, 4) if all(key in lines[i] for key in matches[0])]
    if len(rows) != 1:
        return defer, None
    row = rows[0]
    # Use the widest detected text fragment, including for wrapped answers.
    return defer, (row, max(groups[row], key=lambda item: item[3][2])[3], matches[0])


def _save_unknown(runtime, frame):
    try:
        folder = RESOURCE.parent / "debug" / "traffic_quiz"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.png"
        safe, _ = diagnostic_image(frame, full_frame=True)
        ok, image = cv2.imencode(".png", safe[:, 750:])
        if ok:
            path.write_bytes(image.tobytes())
            runtime.log(f"【哈佩诺】未匹配题目已保存到 {path}")
    except (OSError, ValueError, cv2.error) as exc:
        runtime.log(f"【哈佩诺】未能保存题目截图：{exc}")


def run_quiz(runtime, detector, clock, before_submit, config=None, *, on_menu=None):
    deadline = clock() + 45
    previous = None
    seen_at = None
    explained = False
    result = AbilityResult(runtime, "交通问答")
    submitted = None
    dismiss_attempts = 0
    dismiss_after = 0.0

    def finish():
        if not submitted or submitted.startswith("未稳定"):
            return False, submitted or "未出现题目"
        return result.finish()

    while not runtime.stopped and clock() < deadline:
        runtime.sleep(0.35)
        frame = runtime.capture()
        vs, hs = chat._runtime_scales(runtime)
        if frame.shape[:2] != (720, 1280) or hs < 0.999:
            return False, "交通问答画面尺寸或比例不支持，停止自动作答"
        hits = runtime.ocr(frame=frame, roi=(760, 40, 520, 610))
        if runtime.stopped:
            break
        if visit_menu._stale_frame(runtime):
            continue
        learned = _panel_button(hits, "我学会了")
        if learned:
            # The question and all answers stay visible on the result panel.
            # The verdict appears above Harpeno, outside the usual dialogue ROI.
            submitted = submitted or "已进入答题结果页"
            # Include the top, centre and bottom interpretations of y=20..230.
            top = int(20 * vs)
            bottom = 720 - int((720 - 230) * vs)
            result.observe(frame, roi=(165, top, 580, bottom - top))
            if dismiss_attempts >= 2 or clock() < dismiss_after:
                continue
            if runtime.stopped or visit_menu._stale_frame(runtime):
                continue
            dismiss_attempts += 1
            runtime.click_box(learned, post_delay=0.6)
            dismiss_after = clock() + 1.2
            deadline = clock() + 35
            runtime.log("【哈佩诺】点击「我学会了」，继续对话")
            continue
        panel = _read_panel(hits, vs)
        if panel:
            if submitted:
                continue
            defer, answer = panel
            if seen_at is None:
                seen_at = clock()
            if answer and previous == (answer[0], answer[2]):
                if not before_submit():
                    return False, "已停止答题"
                if visit_menu._stale_frame(runtime):
                    previous = None
                    continue
                box = answer[1]
                submitted = f"已选择 {'ABC'[answer[0] - 1]}"
            elif clock() - seen_at >= 5:
                _save_unknown(runtime, frame)
                box = defer
                submitted = "未稳定匹配题目和选项，已选择「我再想想」"
            else:
                previous = (answer[0], answer[2]) if answer else None
                continue
            clicked = click_verified(runtime, box, post_delay=0.8)
            if clicked is None:
                previous = seen_at = submitted = None
                continue
            if not clicked:
                return False, "问答点击状态未知，不重复提交"
            runtime.log(f"【哈佩诺】{submitted}")
            deadline = clock() + 35
            continue

        previous = None
        if submitted:
            result.observe(frame)
        frame, state, waited = chat._visit_frame(
            runtime, detector, frame, config, clock, affinity=True, commands=("我明白了",),
        )
        deadline += waited
        if runtime.stopped:
            break
        if not state.in_dialogue:
            if chat._is_main_hud_safe(runtime, frame):
                return finish()
            continue
        if chat._plain_dialogue(state):
            chat._advance_bubble(runtime, state)
            # Do not time out halfway through a long sequence of spoken lines.
            deadline = max(deadline, clock() + 10)
            continue
        if state.choices:
            if submitted or (not any(chat._reply_key(c.text) == '我明白了' for c in state.choices)
                             and any(chat._is_exit_text(c.text) for c in state.choices)):
                if on_menu and on_menu(frame, state):
                    return finish()
                ok = chat._wait_dialogue_exit(runtime, detector, clock=clock, timeout_s=20, observe=result.observe,
                                              visit_config=config, on_menu=on_menu)
                return finish() if ok else (False, "问答未正常退出")
            intro = [c for c in state.choices if chat._reply_key(c.text) == "我明白了"]
            if not explained and len(intro) == 1:
                explained = True
                runtime.click_box(intro[0].box, post_delay=0.6)
    return False, "交通问答中断或超时，不重复提交"
