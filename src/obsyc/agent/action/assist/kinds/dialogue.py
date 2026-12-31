"""Goes on with dialogues, and picks an answer when the player wants that."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import re
import time as wall_time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent.action.assist.bubble_text import BubbleText, is_other_text, looks_different, read_bubble
from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.action.assist.word_list import typed_words
from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST
from obsyc.agent.img_types import Frame, I16Array
from obsyc.agent.shared.dialogue import CHOICE_ROI, DialogueHit
from obsyc.agent.zh_text import normalize_zh_ocr

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist

type Box = tuple[int, int, int, int]

WHICH = {"first": "自动选第一项", "single": "仅自动选唯一选项", "pause": "遇到选项暂停"}
_MARKS = re.compile(r"[\s·•:：，,。.!！?？~～…]+")


@dataclass
class _Answers:
    """The answers that are open, and what was read there. A menu that is left to the player stays open, so it is read once."""

    boxes: tuple[Box, ...] | None = None  # where they were on the last picture: they slide in
    looks: I16Array | None = None
    word: str | None = None               # the one that leaves them to the player
    empty: int = 0                        # looks at which nothing could be read
    told: str | None = None


@dataclass
class _Line:
    """What was last pressed, and what for: the same bubble is not gone on from twice."""

    ready: tuple[BubbleText | None, float] = (None, 0.0)  # the line that waited for a key, and when it was pressed
    typed: BubbleText | None = None                       # the line of which all was asked for at once
    chosen: tuple[I16Array | None, float] = (None, 0.0)   # the answers of which one was clicked, and when
    answers: _Answers = field(default_factory=_Answers)


class Dialogue(Help):
    """It asks for all of a line at once while it is being written, and goes on once the line waits for a key.

    Everybody else asks it, by way of ``assist.talk``, whether a dialogue is open. So it comes before them."""

    name, switch, by_default = "dialogue", "Obsyc_Assist_Dialogue", True
    counts = ("advances", "choice_blocks")
    front, behind, away = 0.20, 0.50, 0.50
    hush, sees_all = None, True
    # As long as a dialogue goes on, and for so long after its bubble was last seen
    LIVELY, LIVELY_BEHIND, GRACE = 0.05, 0.10, 0.35
    AFTER_TYPING, AFTER_LINE, AFTER_ANSWER = 0.12, 0.14, 0.16
    # The same line or answer is tried again after that
    SAME_LINE, SAME_ANSWERS = 0.45, 0.48

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.detector = assist.talk.detector
        if not self.detector.ready:
            raise Missing("缺少自动对话识别模板（resource/image/dialogue/），自动对话将跳过。")
        assist.talk.helped = True
        chosen = self.hands.settings("Obsyc_Assist_DialogueChoice")
        mode = str(chosen.get("mode", "first")).strip().lower()
        self.mode = mode if mode in WHICH else "first"
        spare_menus = bool(chosen.get("skip_npc_menu", True))
        own = parse_dialogue_choice_keywords(chosen.get("blacklist", ""))
        self.for_the_player = parse_dialogue_choice_keywords((*(DEFAULT_DIALOGUE_CHOICE_BLACKLIST if spare_menus else ()), *own))
        self.key = self.hands.game_keys.get("skip")
        self.said = self._says(spare_menus, own)
        self.cooldown = self.AFTER_LINE
        self.advances = self.choice_blocks = 0
        self.lively = False
        self.missing_since: float | None = None
        self.leaving = False  # the player is back in the world, and the bubble only fades
        self.line = _Line()
        self.ignored, self.last_behind, self.clicks_behind = 0, None, False

    def _says(self, spare_menus: bool, own: tuple[str, ...]) -> str:
        code = self.key.code
        key = "鼠标左键" if self.key.kind == "mouse" else "Space" if code == 32 else chr(code) if 32 < code < 127 else f"VK_{code}"
        notes = [f"选项：{WHICH[self.mode]}"]
        if self.mode != "pause" and self.for_the_player:
            if spare_menus:
                notes.append("避开友邻/功能菜单")
            if own:
                notes.append(f"自定义排除：{'/'.join(own[:3])}{'…' if len(own) > 3 else ''}")
        return f"自动对话（推进键 {key}，{'，'.join(notes)}）"

    # ── when ────────────────────────────────────────────────────────────
    def turn(self) -> None:
        view = self.assist.view
        if self.lively and not view.front and view.blind:
            self.lively, self.missing_since = False, None
        self._pace(view.front)

    def _pace(self, front: bool) -> None:
        if self.lively and (front or not self.assist.view.blind):
            self.every = self.LIVELY if front else self.LIVELY_BEHIND
        else:
            self.every = self.front if front else self.away

    def gap(self, why: Gap) -> None:
        if why in (Gap.MINIMIZED, Gap.BUSY, Gap.ANEW):
            self.lively, self.missing_since, self.leaving = False, None, False
        if why is Gap.ANEW:
            self.line = _Line()
            self.ignored, self.last_behind = 0, None
        if why in (Gap.MISSED, Gap.ANEW):
            self._pace(self.hands.window.foreground())

    # ── what ────────────────────────────────────────────────────────────
    def look(self, seen: Picture) -> Look:
        acted = self._go_on(seen)
        self._pace(self.hands.window.foreground())
        return Look.ACTED if acted else Look.NOTHING

    def _go_on(self, seen: Picture) -> bool:
        now = wall_time.monotonic()
        hit = self._what_is_open(seen)
        if hit is None:
            self._nothing_open(now)
            return False
        if self.hands.stopped or not self.hands.window.window_alive():
            return False
        talk = self.assist.talk
        talk.open, talk.seen_at, self.missing_since = True, now, None
        front = self.hands.window.foreground()
        go_on = {"waiting": self._waiting, "choice": self._choice, "teardrop": self._ready, "typing": self._typing}[hit.kind]
        if not go_on(seen, hit, now, front):
            return False
        self.lively = True
        self.advances += 1
        self.tell(self.advances, 25, f"自动对话已触发 {self.advances} 次（最近状态：{hit.kind} / {hit.template}）。")
        return True

    def _what_is_open(self, seen: Picture) -> DialogueHit | None:
        """A bubble that closes looks like a line that is being written. Once the world shows up behind it, it is one."""
        in_the_world = seen.tab_visible is True
        if self.detector.has_overworld_interact_f(seen.frame) or in_the_world:
            self.leaving = self.detector.has_bubble_body(seen.frame)
            return None
        hit = self.detector.detect(seen.frame, include_waiting=True)
        if hit is None:
            if not self.detector.has_bubble_body(seen.frame):
                self.leaving = False
        elif hit.kind != "typing":
            self.leaving = False
        return hit

    def _nothing_open(self, now: float) -> None:
        self.line.chosen, self.line.answers = (None, 0.0), _Answers()
        self.ignored, self.last_behind, self.clicks_behind = 0, None, False
        if self.missing_since is None:
            self.missing_since = now
        elif now - self.missing_since >= self.GRACE:
            self.line.ready, self.line.typed = (None, 0.0), None
            self.lively = self.leaving = False
            self.assist.harvest.reset_dialogue_sig()

    def _text(self, seen: Picture) -> BubbleText | None:
        return read_bubble(seen.frame, self.hands.capture_vertical_scale, self.hands.capture_horizontal_scale)

    def _waiting(self, seen: Picture, hit: DialogueHit, now: float, front: bool) -> bool:
        """``○ ○ ○``: it goes on by itself. The line stays known: for a moment after the dots it looks as if it were being written."""
        self.line = _Line(typed=self._text(seen))
        return False

    def _ready(self, seen: Picture, hit: DialogueHit, now: float, front: bool) -> bool:
        line = self.line
        line.chosen, line.answers = (None, 0.0), _Answers()
        text = self._text(seen)
        before, pressed = line.ready
        if before is not None and now - pressed < self.SAME_LINE and not is_other_text(before, text):
            return False
        self.assist.harvest.observe_dialogue(self.hands, seen.frame, now, dialogue_sig=text, sig_changed=True)
        self._does_the_key_work(front, text)
        if not self._advance(front):
            return False
        line.ready, line.typed = (text, wall_time.monotonic()), None
        self.cooldown = self.AFTER_LINE
        return True

    def _typing(self, seen: Picture, hit: DialogueHit, now: float, front: bool) -> bool:
        line = self.line
        line.chosen, line.answers = (None, 0.0), _Answers()
        text = self._text(seen)
        closing = line.ready[0] is not None and not is_other_text(line.ready[0], text)
        asked_for = line.typed is not None and not is_other_text(line.typed, text)
        if self.leaving or closing or asked_for or not self._advance(front):
            return False
        line.typed, line.ready = text, (None, 0.0)
        self.cooldown = self.AFTER_TYPING
        return True

    def _choice(self, seen: Picture, hit: DialogueHit, now: float, front: bool) -> bool:
        line, answers = self.line, self.line.answers
        line.typed = None
        boxes = hit.choice_boxes or ((hit.box,) if hit.box is not None else ())
        looks = _looks(seen.frame, choice_menu_roi(boxes)) if boxes else None
        if hit.box is None or not (self.mode == "first" or self.mode == "single" and hit.choice_count == 1):
            answers.boxes = None
            self._leave_it(seen, now)
            return False
        before, clicked = line.chosen
        if before is not None and looks is not None and now - clicked < self.SAME_ANSWERS and not looks_different(before, looks):
            return False
        if not _stand_still(answers.boxes, boxes):
            line.answers = _Answers(boxes=boxes, told=answers.told)
            self.lively = True
            return False
        if not self._read(seen.frame, boxes):
            self.lively = True
            return False
        if answers.word is not None:
            self._leave_it(seen, now)
            if answers.told != answers.word:
                answers.told = answers.word
                self.choice_blocks += 1
                self.hands.log(f"检测到友邻/受保护对话选项（命中「{answers.word}」），已暂停自动选择等待手动操作。", detail=True)
            return False
        x, y, w, h = hit.box
        if not self.hands.click_at((x + w // 2, y + h // 2), front):
            line.ready = (None, 0.0)
            return False
        at = wall_time.monotonic()
        line.chosen, line.ready = (looks, at), (self._text(seen), at)
        answers.boxes = None
        self.cooldown = self.AFTER_ANSWER
        return True

    def _leave_it(self, seen: Picture, now: float) -> None:
        """To the player. The question stays in the bubble after he has chosen, and is no new line then."""
        self.lively = False
        self.line.ready = (self._text(seen), now)

    def _read(self, frame: Frame, boxes: tuple[Box, ...]) -> bool:
        """Whether a word leaves the answers to the player. False: nothing could be read yet, for the words fade in after the boxes."""
        if not self.for_the_player:
            return True
        answers, roi = self.line.answers, choice_menu_roi(boxes)
        looks = _looks(frame, roi)
        if looks is not None and answers.looks is not None and answers.empty == 0 and float(np.abs(answers.looks - looks).mean()) < 3.5:
            return True
        texts = [hit.text for hit in self.hands.ocr(roi=roi, frame=frame) if hit.text.strip()]
        if not texts and answers.empty == 0:
            answers.empty = 1
            return False
        answers.looks, answers.empty = looks, 0
        answers.word = match_dialogue_choice_blacklist(texts, self.for_the_player) if texts else None
        return True

    # ── the key ─────────────────────────────────────────────────────────
    def _does_the_key_work(self, front: bool, text: BubbleText | None) -> None:
        """Behind other windows the game may ignore a key. After two in vain it is clicked instead, which borrows the cursor."""
        if front or self.clicks_behind or self.key.kind != "key":
            self.ignored, self.last_behind = 0, None
            return
        if self.last_behind is None or is_other_text(self.last_behind, text):
            self.ignored = 0
        else:
            self.ignored += 1
            if self.ignored >= 2:
                self.clicks_behind = True
                self.hands.log("后台键盘消息连续 2 次未被游戏响应，已临时切换为短暂借用鼠标的后台点击推进。", detail=True)
        self.last_behind = text

    def _advance(self, front: bool) -> bool:
        if front:
            return self.hands.tap(self.key)
        if self.key.kind == "mouse" and self.key.code != 0:
            return False
        if self.key.kind == "mouse" or self.clicks_behind:
            return self.hands.click_at((640, 620), False, seconds=0.06)
        return self.hands.window.click_window_key(self.key.code, self.hands.pause, seconds=0.06)


# ── the answers ─────────────────────────────────────────────────────────
def _looks(frame: Frame, roi: Box) -> I16Array | None:
    if frame.ndim != 3:
        return None
    x, y, w, h = roi
    if w <= 0 or h <= 0 or frame.shape[0] < y + h or frame.shape[1] < x + w:
        return None
    return cv2.resize(cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY), (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)


def _stand_still(before: tuple[Box, ...] | None, now: tuple[Box, ...]) -> bool:
    return bool(before) and len(before) == len(now) and all(abs(was - is_) <= 4 for a, b in zip(before, now) for was, is_ in zip(a, b))


def choice_menu_roi(boxes: Iterable[Box], *, pad: int = 6) -> Box:
    """Around all the answers."""
    boxes = [box for box in boxes if box[2] > 0 and box[3] > 0]
    if not boxes:
        return CHOICE_ROI
    left, top = max(0, min(box[0] for box in boxes) - pad), max(0, min(box[1] for box in boxes) - pad)
    right, bottom = min(1280, max(box[0] + box[2] for box in boxes) + pad), min(720, max(box[1] + box[3] for box in boxes) + pad)
    return (left, top, right - left, bottom - top) if right > left and bottom > top else CHOICE_ROI


def _clean(text: str) -> str:
    return _MARKS.sub("", normalize_zh_ocr(text or ""))


def parse_dialogue_choice_keywords(typed: str | Iterable[str] | None) -> tuple[str, ...]:
    return typed_words(typed, _clean)


def match_dialogue_choice_blacklist(texts: Iterable[str], blacklist: Iterable[str]) -> str | None:
    """The first of these words that stands in any of the answers."""
    words = [(clean, word) for word in blacklist if (clean := _clean(word))]
    return next((word for text in map(_clean, texts) if text for clean, word in words if clean in text), None)
