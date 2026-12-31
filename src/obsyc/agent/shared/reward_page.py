"""The page 获得物品: the golden banner at the top and ``点击屏幕继续`` at the bottom, over the darkened game.

Cooking ends on it, and so do buying in a shop and claiming what a page gives. There are two ways to know it:

- ``RewardPage`` by its pictures, without OCR, so it can be asked on every picture. Simplified Chinese and English.
- ``shows_reward`` by its words, in both ways to write Chinese and in Japanese. The game waits with other words on some of
  these pages, and calls them 恭喜获得 as well.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.game_view import panel_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.screen_text import Read, says
from obsyc.agent.template_detector import Roi, TemplateDetector, TemplateHit, best_match, read_template

# Normalized 1280x720 ROIs with generous margins around calibrated UI positions.
REWARD_TITLE_ROI = (520, 130, 240, 85)
REWARD_CONTINUE_ROI = (530, 620, 220, 80)

# Thresholds calibrated with >0.32 separation margin against 1,300+ historical non-cooking frames.
REWARD_CONTINUE_CC_THRESHOLD = 0.72
REWARD_TITLE_CC_THRESHOLD = 0.72
REWARD_TITLE_STRIP_CC_THRESHOLD = 0.80
REWARD_TITLE_GOLD_MIN_RATIO = 0.08

# What it says at its foot and at its top. There is more room than for the pictures, as these are longer or shorter.
PROMPTS = ("点击屏幕继续", "点击空白处继续", "点击任意位置继续", "点击继续",
           "画面をタップして続行", "画面をクリックして続行", "空白部分をクリック")
TITLES = ("获得物品", "恭喜获得", "獲得アイテム", "アイテム獲得")
PROMPTS_ROI = (420, 560, 440, 150)
TITLES_ROI = (480, 110, 320, 95)


@dataclass(frozen=True)
class _RewardTemplates:
    """Title and prompt of one language, which have to be seen together, even during fades."""

    continue_gray: Frame
    title_gray: Frame
    strips: tuple[tuple[int, Frame], ...]


def _load_reward(suffix: str) -> _RewardTemplates | None:
    title = read_template(f"cooking/cook_reward_title{suffix}")
    prompt = read_template(f"cooking/cook_reward_continue{suffix}")
    if title is None or prompt is None or title.shape[1] < 60:
        return None
    # Three overlapping strips tolerate a sparkle obscuring one third of either title.
    width = title.shape[1]
    a, b = width // 3, 2 * width // 3
    strips = tuple(
        (x, np.ascontiguousarray(title[:, x:end]))
        for x, end in ((0, a + 1), (a - 1, b + 1), (b - 1, width))
    )
    return _RewardTemplates(prompt, title, strips)


def _has_gold_title_ink(title_bgr: Frame) -> bool:
    if title_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(title_bgr, cv2.COLOR_BGR2HSV)
    gold = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 60)
        & (hsv[:, :, 2] >= 150)
    )
    return float(gold.mean()) >= REWARD_TITLE_GOLD_MIN_RATIO


class RewardPage(TemplateDetector):
    """Finds the page while sparkles move over its title and its backdrop is still fading."""

    @cached_property
    def _rewards(self) -> tuple[_RewardTemplates, ...]:
        return tuple(pair for suffix in ("", "_en") if (pair := _load_reward(suffix)) is not None)

    @property
    def reward_ready(self) -> bool:
        return bool(self._rewards)

    def _match_reward_title(self, crop: Frame, gray: Frame, pair: _RewardTemplates) -> float | None:
        """Require gold ink and either a full match or two correctly spaced strips."""
        full = self._scaled(pair.title_gray)
        h, w = full.shape[:2]
        score, x, y = best_match(gray, full)
        if score >= REWARD_TITLE_CC_THRESHOLD and _has_gold_title_ink(crop[y : y + h, x : x + w]):
            return score

        # Estimate the full title origin from each strip unaffected by sparkles.
        hits = []
        for offset, strip in pair.strips:
            score, x, y = best_match(gray, self._scaled(strip))
            if score >= REWARD_TITLE_STRIP_CC_THRESHOLD:
                hits.append((score, x - round(offset * self.horizontal_scale()), y))
        for (a, ax, ay), (b, bx, by) in combinations(hits, 2):
            if abs(ax - bx) > 3 or abs(ay - by) > 3:
                continue
            x = max(0, min(crop.shape[1] - w, ax))
            y = max(0, min(crop.shape[0] - h, (ay + by) // 2))
            if _has_gold_title_ink(crop[y : y + h, x : x + w]):
                return min(a, b)
        return None

    def detect_reward_title(self, frame: Frame) -> float | None:
        """Detect the golden `获得物品` banner alone (e.g., while `点击屏幕继续` is fading in)."""
        x, y, w, h = self.panel_roi(REWARD_TITLE_ROI, vertical_anchors=(0, 360))
        if frame.ndim != 3 or frame.shape[0] < y + h or frame.shape[1] < x + w:
            return None
        crop = frame[y : y + h, x : x + w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for pair in self._rewards:
            score = self._match_reward_title(crop, gray, pair)
            if score is not None:
                return score
        return None

    def detect_reward(self, frame: Frame) -> TemplateHit | None:
        """Require a matching pair of localized title and continue prompt."""
        x, y, w, h = self.panel_roi(REWARD_CONTINUE_ROI, vertical_anchors=(360, 720))
        tx, ty, tw, th = self.panel_roi(REWARD_TITLE_ROI, vertical_anchors=(0, 360))
        if frame.ndim != 3 or frame.shape[0] < max(y + h, ty + th) or frame.shape[1] < max(x + w, tx + tw):
            return None
        prompt = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        for pair in self._rewards:
            shown = self._scaled(pair.continue_gray)
            score, dx, dy = best_match(prompt, shown)
            if score < REWARD_CONTINUE_CC_THRESHOLD:
                continue
            crop = frame[ty : ty + th, tx : tx + tw]
            title = self._match_reward_title(crop, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), pair)
            if title is not None:
                ph, pw = shown.shape[:2]
                video_annotations.publish_frame_boxes(
                    frame, ((x + dx, y + dy, pw, ph),), label=video_annotations.Label.REWARD, scores=(score,),
                )
                return TemplateHit("reward", (x + dx + pw // 2, y + dy + ph // 2), title, score)
        return None


def shows_reward(picture: Frame | None, scales: tuple[float, float], read: Read, *, title: bool = True) -> bool:
    """Whether the page is there, by the words at its foot or, with ``title``, by those at its top. The cards of 络米足迹 say 获得物品
    of what they give: whoever looks there goes by the foot alone."""
    def said(words: tuple[str, ...], place: Roi) -> bool:
        return picture is not None and says(read(picture, panel_roi(place, scales[0]), min_score=0.0), words)

    return said(PROMPTS, PROMPTS_ROI) or title and said(TITLES, TITLES_ROI)
