"""What the cooking screen says of the dish that is selected in the recipe list: its name and its proficiency on the centre panel, and
at the lower right how it stands with it (``DishStatus``) and the button that leads on. 开始烹饪, which cooks it there, is the stove's."""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from obsyc.agent.cooking.names import PROFICIENCY_NAMES, recipe_key
from obsyc.agent.cooking.vision.buttons import CookStartButton, buttons_at
from obsyc.agent.cooking.vision.recipe_cards import dish_title_roi
from obsyc.agent.layers.l1 import BasicOps, Observation
from obsyc.agent.layers.l1.ops import text_key

TITLE_ROI = (450, 173, 230, 51)  # the dish's name on the centre panel
PROFICIENCY_ROI = (510, 252, 130, 28)  # its proficiency there, the word under 熟练度等级
# What the game prints in the action area of the selected dish (#352's ``classify_status``):
# ``今日熟练度已满`` above a still-active 开始烹饪, 探索菜肴 for a dish not learned yet,
# 食材不足 for one whose ingredients are gone.
DAILY_FULL_MARKERS = ("今日熟练度已满", "今日提升熟练度已达上限", "今日熟練度已滿", "今日提升熟練度已達上限")
STATUS_ABOVE_BUTTON = 70  # px of the action area above the button box that the status line can use

DishStatus = Literal["cookable", "daily_full", "unlearned", "no_ingredients", "unknown"]


def selected_dish(ops: BasicOps, observation: Observation, names: Collection[str]) -> str | None:
    """The dish named on the centre panel, between the recipe list and 开始烹饪, if it is one of ``names``."""
    roi = dish_title_roi(TITLE_ROI, *observation.scales)
    for zoom in (1.0, 2.0):
        for hit in ops.read(observation.frame, roi, zoom=zoom):
            name = recipe_key(hit.text)
            if name in names:
                return name
    return None


def selected_proficiency(ops: BasicOps, observation: Observation) -> int | None:
    """The proficiency of the dish on the centre panel, 1 入门 to 4 完美; None when it does not read there."""
    levels = {text_key(word): level for level, word in PROFICIENCY_NAMES.items() if level}
    roi = dish_title_roi(PROFICIENCY_ROI, *observation.scales)
    for zoom in (1.0, 2.0):
        for hit in ops.read(observation.frame, roi, zoom=zoom):
            if (level := levels.get(text_key(hit.text))) is not None:
                return level
    return None


def dish_status(ops: BasicOps, observation: Observation, button: CookStartButton | None) -> DishStatus | None:
    """The game's verdict on it, read around its action button: 开始烹饪 (or its 食材不足 fork) when that shows, else 探索菜肴.
    None when neither does: the cooking screen is not up."""
    if button is None:
        return "unlearned" if explore_button(ops, observation) is not None else None
    if button.kind == "insufficient":
        return "no_ingredients"
    x, y, w, h = button.box
    top = max(0, y - round(STATUS_ABOVE_BUTTON * observation.scales[1]))
    text = text_key("".join(hit.text for hit in ops.read(
        observation.frame, (max(0, x - 40), top, w + 80, y + h - top), min_score=0.0)))
    if any(text_key(marker) in text for marker in DAILY_FULL_MARKERS):
        return "daily_full"
    return "cookable" if button.enabled else "unknown"


def explore_button(_: BasicOps, observation: Observation) -> tuple[int, int] | None:
    """Where 探索菜肴 is (frame px), in place of 开始烹饪 for a dish not learned yet; None when it is not shown."""
    hit = buttons_at(observation.scales).detect_explore_button(observation.frame)
    return None if hit is None else (int(hit.click_point[0]), int(hit.click_point[1]))
