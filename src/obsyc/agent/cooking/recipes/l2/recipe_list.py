"""L2 for the stove's recipe list (菜谱目录): tabs, recipe cards and the selected dish. It is turned in ``card_list``.

Card geometry, the scroll thumb and the level padlocks are in ``recipe_cards``, which works on
the 1280x720 capture with its residual squeeze. This module adds what a full recipe scan needs on top: each card's proficiency from
its bottom row, the tab header's ``unlocked/total`` count and the cooking level.

Every input here is aimed from an observation and names it (``basis``). When L1 refuses one as
stale, the action looks again and decides from the new picture (``StaleBudget``).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any

import cv2
import numpy as np

from obsyc.agent.cooking.vision.buttons import buttons_at
from obsyc.agent.cooking.vision.dish_pictures import DishAtlas, DishGuess
from obsyc.agent.cooking.vision.recipe_cards import (
    CardRow,
    card_column,
    card_rows,
    card_selected,
    dimmed_cards,
    find_cards,
    recipe_thumb,
)
from obsyc.agent.game_view import hud_x
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Observation
from obsyc.agent.layers.l1.ops import text_key
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.recipes.l2.card_list import CardList
from obsyc.agent.cooking.screen.l2.selected_dish import DishStatus, dish_status, selected_dish, selected_proficiency

# (label, record category, x to click while the previous tab is open, header label x while open)
LIST_TABS = (
    ("简单", "simple", 80, 108),
    ("招牌", "signature", 282, 163),
    ("宴客", "banquet", 336, 218),
    ("秘制", "secret", 390, 273),
)
TAB_Y = 50
# The open tab draws its label beside its icon, so the icons right of it sit where CATALOG_TABS
# has them and the ones left of it close up from the left edge (宴客 open: 简单 80, 招牌 132; 2026-12-20).
TAB_ICON_LEFT, TAB_ICON_STEP = 80, 52
LABEL_ROI = (0, 33, 62, 24)  # x comes from the tab
COUNT_ROI = (0, 55, 62, 18)
LEVEL_ROI = (994, 29, 36, 26)  # the number in the Lv badge, top right
PENDING = "pending"  # 待掌握: known recipe that was never cooked
CARD_SLACK = 8  # px a card's centre may differ between two pictures of a list that did not move


@dataclass(frozen=True)
class RecipeCard:
    center: tuple[int, int]
    proficiency: int | str | None  # 1 入门, 2 掌握, 3 熟练, 4 完美, "pending" 待掌握, None unclear
    dimmed: bool  # mastered but short of ingredients


@dataclass(frozen=True)
class RecipePage:
    cards: tuple[RecipeCard, ...]
    padlocks: int  # level-locked cards in view
    thumb: tuple[int, int] | None
    rows: tuple[CardRow, ...] = field(default=(), repr=False)  # in which all of them stand


def _hat_blobs(mask: np.ndarray[Any, np.dtype[np.bool_]]) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return sum(1 for i in range(1, count)
               if stats[i, 4] >= 30 and 8 <= stats[i, 2] <= 20 and 6 <= stats[i, 3] <= 20 and stats[i, 0] > 0)


def card_proficiency(frame: Frame, center: tuple[int, int], scales: tuple[float, float] = (1.0, 1.0)) -> int | str | None:
    """Proficiency from the card's bottom row: the 待掌握 ribbon, the 完美 badge, or 1-3 chef hats."""
    sx, sy = scales
    cx, cy = center
    row = frame[cy + round(50 * sy):cy + round(72 * sy), cx - round(50 * sx):cx + round(50 * sx)]
    if row.shape[:2] != (22, 100):
        if not row.size:
            return None
        row = cv2.resize(row, (100, 22), interpolation=cv2.INTER_AREA)
    b, g, r = (row[..., i].astype(np.int16) for i in range(3))
    teal = int(np.count_nonzero((b > 125) & (b < 205) & (g > 130) & (g < 195) & (r > 45) & (r < 110)))
    if teal > 500:
        return PENDING
    gold = int(np.count_nonzero((r > 190) & (g > 130) & (g < 205) & (b < 120)))
    if gold > 300:
        return 4
    hats = _hat_blobs((g > 225) & (r > 225) & (b > 190))
    if not hats:  # a dimmed card greys its hats too
        gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY).astype(np.int16)
        hats = _hat_blobs(gray > np.median(gray) + 18)
    return hats if 1 <= hats <= 3 else None


def parse_count(text: str) -> tuple[int, int] | None:
    """``"16/43"`` → (16, 43). NFKC turns a full-width slash into ``/``."""
    parts = re.sub(r"\s", "", unicodedata.normalize("NFKC", text)).split("/")
    if len(parts) == 2 and all(part.isdecimal() for part in parts):
        unlocked, total = int(parts[0]), int(parts[1])
        if 0 <= unlocked <= total <= 200:
            return unlocked, total
    return None


class RecipeListVision:
    """L2 for the recipe list. Holds only an L1 ``BasicOps``."""

    def __init__(self, ops: BasicOps, dishes: DishAtlas | None = None):
        self._ops = ops
        self.task: Task = ops
        self._dishes = dishes
        self._page: tuple[int, RecipePage] | None = None  # the last page read, by observation
        self.card_list = CardList(ops, lambda seen: self.page(seen).rows)  # the same list, for the walk through it
        self._open_tab: int | None = None  # the tab ``open_tab`` last saw open

    # ── detections ──────────────────────────────────────────────────────
    def observe(self) -> Observation:
        return self._ops.observe()

    def _read(self, observation: Observation, roi: tuple[int, int, int, int], *, zoom: float = 2.0) -> list[str]:
        return [hit.text for hit in self._ops.read(observation.frame, roi, zoom=zoom)]

    def cooking_level(self, observation: Observation) -> int | None:
        sx, sy = observation.scales
        x, y, w, h = LEVEL_ROI
        roi = (hud_x(x, sx), round(y * sy), round(w * sx), round(h * sy))
        for text in self._read(observation, roi, zoom=3.0):
            digits = text_key(text)
            if digits.isdecimal() and 1 <= int(digits) <= 99:
                return int(digits)
        return None

    def tab_header(self, observation: Observation, index: int) -> tuple[bool, tuple[int, int] | None]:
        """Whether tab ``index`` is open, and its ``unlocked/total`` when shown (秘制 shows none)."""
        label, _, _, label_x = LIST_TABS[index]
        sx, sy = observation.scales

        def roi(base: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            _, y, w, h = base
            return round(label_x * sx), round(y * sy), round(w * sx), round(h * sy)

        is_open = any(label in text_key(text) for text in self._read(observation, roi(LABEL_ROI)))
        counts = next(filter(None, map(parse_count, self._read(observation, roi(COUNT_ROI)))), None)
        return is_open, counts

    def page(self, observation: Observation) -> RecipePage:
        if self._page is not None and self._page[0] == observation.seq:
            return self._page[1]
        frame, scales = observation.frame, observation.scales
        bright = find_cards(frame, scales, include_dimmed=False)
        cards = [RecipeCard((cx, cy), card_proficiency(frame, (cx, cy), scales), False) for cx, cy, _ in bright]
        cards += [RecipeCard((cx, cy), card_proficiency(frame, (cx, cy), scales), True)
                  for cx, cy in dimmed_cards(frame, scales, bright)]
        cards.sort(key=lambda card: (card.center[1] // 15, card.center[0]))
        thumb = recipe_thumb(frame, scales)
        rows = card_rows(frame, scales, [card.center for card in cards], thumb)
        padlocks = sum(picture is None for row in rows for picture in row.cards.values())
        page = RecipePage(tuple(cards), padlocks, thumb, tuple(rows))
        self._page = (observation.seq, page)
        return page

    @staticmethod
    def spot(observation: Observation, card: RecipeCard) -> tuple[float, int]:
        """How high the card stands in the list's own px (``CardRow.y``), and its column."""
        sx, sy = observation.scales
        return card.center[1] / sy, card_column(card.center[0] / sx)

    def locate(self, observation: Observation, card: RecipeCard) -> tuple[int, int] | None:
        """Where ``card``, read on this or an earlier picture of the list, is on ``observation``:
        the nearest card within ``CARD_SLACK`` of its centre, or None (the list moved)."""
        x, y = card.center
        near = [other.center for other in self.page(observation).cards
                if abs(other.center[0] - x) <= CARD_SLACK and abs(other.center[1] - y) <= CARD_SLACK]
        return min(near, key=lambda c: abs(c[0] - x) + abs(c[1] - y)) if near else None

    def identify(self, observation: Observation, card: RecipeCard, names: Collection[str]) -> DishGuess:
        """Which of ``names`` the card shows, from its picture alone (no click)."""
        if self._dishes is None:
            return DishGuess(None, 0.0, 0.0)
        return self._dishes.guess(observation.frame, card.center, names, observation.scales)

    def selected_name(self, observation: Observation, names: Collection[str]) -> str | None:
        """The dish named on the centre panel, if it is one of ``names``."""
        return selected_dish(self._ops, observation, names)

    def selected_proficiency(self, observation: Observation) -> int | str | None:
        """The proficiency of the dish on the centre panel (``RecipeCard.proficiency``): the word there, else the badge of the selected
        card when the list shows it. None when neither reads."""
        level = selected_proficiency(self._ops, observation)
        return level or next((card.proficiency for card in self.page(observation).cards
                              if card_selected(observation.frame, *card.center, observation.scales)), None)

    def status(self, observation: Observation) -> DishStatus | None:
        """What the game says of the selected dish (``screen.l2.selected_dish``)."""
        return dish_status(self._ops, observation, buttons_at(observation.scales).detect_cook_button(observation.frame))

    # ── commands and closed-loop actions ───────────────────────────────
    def tab_x(self, index: int, attempt: int) -> int:
        """Where to click tab ``index``: right of the open tab at its CATALOG_TABS place, left of it
        closed up from the left edge. The open tab is the one last seen; tries alternate, so a
        wrong guess (the game reopened on another tab) costs one click."""
        right = LIST_TABS[index][2]
        left = TAB_ICON_LEFT + index * TAB_ICON_STEP
        order = (left, right) if self._open_tab is not None and index < self._open_tab else (right, left)
        return order[attempt % 2]

    def open_tab(self, index: int) -> Observation:
        """Click a tab icon until its label shows in the header."""
        label = LIST_TABS[index][0]
        observation = self._ops.observe()
        looks = StaleBudget(self._ops, f"切换到「{label}」分类")
        clicks = 0
        while clicks < 3:
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if self.tab_header(observation, index)[0]:
                self._open_tab = index
                return observation
            sx, sy = observation.scales
            click_x = self.tab_x(index, clicks)
            command = self._ops.click(round(click_x * sx), round(TAB_Y * sy), post_delay=0.6, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            clicks += 1
            observation = self._ops.observe()
        if self.tab_header(observation, index)[0]:
            self._open_tab = index
            return observation
        raise DetectionFailed(f"没能切换到「{label}」分类。")

    def select(self, observation: Observation, card: RecipeCard) -> Observation | None:
        """Click a card and confirm its selection border; the picture showing it, or None.

        ``observation`` is the latest picture the caller has; ``card`` may come from an earlier
        one of the same list (a click makes every picture before it stale). The card is found on
        ``observation`` first (``locate``) and clicked there, so no screenshot is added for it.
        None when it is on neither that picture nor one fresh look, the click was not sent, or
        no selection border showed.
        """
        basis = observation
        looks = StaleBudget(self._ops, "点选菜谱卡片")
        clicks = 0
        missing = False
        while clicks < 2:
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            target = self.locate(basis, card)
            if target is None and not missing:
                missing = True  # perhaps caught mid-change: one fresh look before giving up
                basis = self._ops.observe()
                target = self.locate(basis, card)
            if target is None:
                self._ops.log("要点的菜谱卡片不在原来的位置，没有点击。")
                return None
            command = self._ops.click(*target, post_delay=0.32, basis=basis)
            if command.stale:
                basis = looks.look_again()
                continue
            if command.not_sent:
                return None
            clicks += 1
            for check in range(2):
                if check:
                    self._ops.wait(0.18)
                basis = self._ops.observe()
                if card_selected(basis.frame, *target, basis.scales):
                    return basis
        return None
