"""The phone, open over the world: a grid of apps, and below it a dock with pictures.

It is known by the names in its grid, by two of them: single ones stand on other screens as well, 络米足迹 and 星湾 in the top row of
the world. Where the language of the game is not known here, both pictures of the dock tell it. One of them does not: 制作完成
shows something like the gear.

While it opens, the phone is a card without anything on it. That does not count: nothing on it can be clicked.
"""

from __future__ import annotations

from functools import cache

import cv2

from obsyc.agent import video_annotations
from obsyc.agent.game_view import anchor_roi, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.screen_text import Read, folded, middle
from obsyc.agent.template_detector import Roi, best_match, fit_template, read_template

# As they stand in the grid, then what they are called in Japanese as far as that is known.
APPS = ("奇物商城", "星海唤舟", "活动中心", "络米足迹", "万象收藏", "友呼", "星湾", "问田", "星订单", "备忘录", "小街角", "小栖地",
        "キュリオモール", "ルミートレイル", "万象フォリオ")
APPS_ROI = (90, 140, 410, 440)
ENOUGH = 2  # names; on recorded pictures there were 9 to 11 of them, and none on any other screen
MAIL, SETTINGS = "ui/phone_mail", "ui/phone_settings"
DOCK_ROI = (100, 570, 390, 90)
DOCK_LIKE = 0.78  # recorded: 0.95 and more once the phone stands still


def phone_apps(picture: Frame | None, scales: tuple[float, float], read: Read) -> dict[str, tuple[int, int] | None]:
    """The apps whose names were read, each with the middle of its name; none of them unless the phone is open. The place is None
    when the name was read twice."""
    if picture is None:
        return {}
    found: dict[str, tuple[int, int] | None] = {}
    for line in read(picture, anchor_roi(APPS_ROI, scales[0]), min_score=0.0):
        name = next((name for name in APPS if folded(name) == folded(line.text)), None)
        if name is not None:
            found[name] = middle(line) if name not in found else None
    return found if len(found) >= ENOUGH else {}


def shows_phone(picture: Frame | None, scales: tuple[float, float], read: Read) -> bool:
    """Whether the phone is open, so that something on it can be clicked."""
    return picture is not None and (_shows_dock(picture, scales) or bool(phone_apps(picture, scales, read)))


def _shows_dock(picture: Frame, scales: tuple[float, float]) -> bool:
    # Whether a 16:10 window has the phone in the middle or at an edge was never seen: there is room for either.
    x, y, w, h = scale_vertical_roi(anchor_roi(DOCK_ROI, scales[0]), scales[1], anchor_y=360, pad_y=26)
    boxes: list[Roi] = []
    scores: list[float] = []
    for name in (MAIL, SETTINGS):
        template = _template(name)
        if template is None:
            return False
        template = fit_template(template, *scales)
        score, left, top = best_match(picture[y:y + h, x:x + w], template)
        if score < DOCK_LIKE:
            return False
        boxes.append((x + left, y + top, template.shape[1], template.shape[0]))
        scores.append(score)
    video_annotations.publish_frame_boxes(picture, boxes, label=video_annotations.Label.TEMPLATE, scores=scores)
    return True


@cache
def _template(name: str) -> Frame | None:
    return read_template(name, cv2.IMREAD_COLOR)
