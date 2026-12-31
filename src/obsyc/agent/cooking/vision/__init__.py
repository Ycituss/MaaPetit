"""What the cooking screens show, in Chinese and English.

``CookingVision`` is all of it over one window. Each part is a detector of its own:

- ``buttons``: ``开始烹饪``, ``食材不足`` and ``探索菜肴`` at the bottom right.
- ``quantity``: the batch bar's ``+`` and slider knob, left of that button.
- ``slots``: the ingredient slots down the right side, held against the quality the player allows
  (fail-closed: a slot that cannot be told is not allowed).
- ``questions``: what the game asks before it cooks. So far that is ``warning``, the dialog about high-quality ingredients.
- ``result``: the title of the showcase, 奇迹盛宴 or 完美.
- ``shared.cutscene`` and ``shared.reward_page``: the skip badge and 获得物品, which are not cooking's alone.

The lists beside them are read by functions and by an atlas of icons: ``recipe_cards`` and ``dish_pictures`` for the recipe
list, ``ingredient_grid`` and ``ingredients`` for the ingredient lists.

Everything here is given a picture and says what is on it. Nothing looks at the game or registers an action, so the resident
assist (``action/assist/kinds/cutscenes.py``), the layers of this package and offline tests can all import it.
What looks, waits and clicks is in the ``l2`` of the parts.
"""
from __future__ import annotations

from obsyc.agent.shared.cutscene import SkipBadge
from obsyc.agent.shared.reward_page import RewardPage

from obsyc.agent.cooking.vision.buttons import CookStartButton
from obsyc.agent.cooking.vision.quantity import QuantityBar, QuantityPlusButton, QuantitySliderKnob
from obsyc.agent.cooking.vision.questions import Question, QuestionKind, Questions
from obsyc.agent.cooking.vision.result import ResultTitle
from obsyc.agent.cooking.vision.slots import (
    DEFAULT_COOK_MAX_QUALITY,
    IngredientSlotInspection,
    IngredientSlots,
    SlotSafetyReport,
    normalize_cook_max_quality,
)
from obsyc.agent.cooking.vision.warning import HighQualityWarningHit

__all__ = ["DEFAULT_COOK_MAX_QUALITY", "CookStartButton", "CookingVision", "HighQualityWarningHit",
           "IngredientSlotInspection", "QuantityPlusButton", "QuantitySliderKnob", "Question", "QuestionKind",
           "SlotSafetyReport", "normalize_cook_max_quality"]


class CookingVision(QuantityBar, IngredientSlots, Questions, ResultTitle, RewardPage, SkipBadge):
    """Every detector of the cooking screens, over one window."""

    @property
    def ready(self) -> bool:
        return self.skip_ready and self.reward_ready and self.menu_ready

    @property
    def auto_cook_ready(self) -> bool:
        return self.ready and self.warning_ready
