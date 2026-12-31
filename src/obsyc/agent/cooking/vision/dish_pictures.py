"""Which dish a picture on the screen shows, told by the wiki's dish pictures: a card of the recipe list, or what
获得物品 shows after a cook. Everything here works on a picture; nothing sends an input."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_icons import DISH_ATLAS, icon_atlas

DISH_CROP = 46  # half the square around a card's centre that holds its picture
DISH_SIZES = (54, 60, 65, 71)  # the picture's size on a 1280x720 card, a little either way
# A card counts as read from its picture when it matches this well and clearly beats the
# runner-up; on the recorded list the correct dish led by 0.16 or more, faded 待掌握 art included.
DISH_MIN_SCORE = 0.5
DISH_MIN_MARGIN = 0.13
# 获得物品 after one cook shows one item, its picture in the middle of the window (1280x720 px,
# from the centre): about 84 px across, within a round frame.
REWARD_DISH_CENTER = (638, 343)
REWARD_DISH_CROP = 64
REWARD_DISH_SIZES = (76, 84, 92)
REWARD_MIN_SCORE = 0.85  # a dish's own picture there scores about 0.98, another dish's at most about 0.6
REWARD_MIN_MARGIN = 0.13


@dataclass(frozen=True)
class DishGuess:
    """The dish a picture matches best, how well, and by how much over the runner-up."""

    name: str | None
    score: float
    margin: float

    @property
    def confident(self) -> bool:
        """Enough to name a card of the recipe list by it."""
        return self.name is not None and self.score >= DISH_MIN_SCORE and self.margin >= DISH_MIN_MARGIN

    @property
    def sure_on_reward(self) -> bool:
        """Enough to say that 获得物品 shows this dish, which is written down on the strength of it."""
        return self.name is not None and self.score >= REWARD_MIN_SCORE and self.margin >= REWARD_MIN_MARGIN


class DishAtlas:
    """The wiki's dish pictures (``resource/data/cuisine_dish_icons.npz``), matched against a
    card's art. A card shows the same picture whatever the language, so this works for every
    client; the proficiency row under it is left out, and the 待掌握 cards' faded art still matches.

    The pictures are shared read-only by the process (``item_icons``); the
    templates scaled to one window are kept per instance, one instance per callback."""

    def __init__(self, icons: Mapping[str, Frame]):
        self._icons = icons
        self._scaled: dict[tuple[str, float, float, tuple[int, ...]], list[tuple[Frame, Frame]]] = {}

    @classmethod
    def load(cls, path: Path = DISH_ATLAS) -> "DishAtlas | None":
        """Over the shared pictures at ``path``, or None when they cannot be read."""
        try:
            return cls(icon_atlas(path).by_name)
        except (OSError, ValueError, KeyError):
            return None

    def __contains__(self, name: str) -> bool:
        return name in self._icons

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._icons)

    def _templates(self, name: str, scales: tuple[float, float],
                   sizes: tuple[int, ...] = DISH_SIZES) -> list[tuple[Frame, Frame]]:
        sx, sy = scales
        key = (name, round(sx, 3), round(sy, 3), sizes)
        cached = self._scaled.get(key)
        if cached is None:
            icon = self._icons[name]
            cached = []
            for size in sizes:
                w, h = max(8, round(size * sx)), max(8, round(size * sy))
                small = cv2.resize(icon, (w, h), interpolation=cv2.INTER_AREA)
                cached.append((np.ascontiguousarray(small[..., :3]), ((small[..., 3] > 128) * 255).astype(np.uint8)))
            self._scaled[key] = cached
        return cached

    def on_reward(self, frame: Frame, scales: tuple[float, float], names: Collection[str] | None = None) -> DishGuess:
        """The dish among ``names`` (every dish picture when None, close to a second) whose picture 获得物品 shows
        after a cook (one item)."""
        x, y = REWARD_DISH_CENTER
        center = (round(640 + (x - 640) * scales[0]), round(360 + (y - 360) * scales[1]))
        return self.guess(frame, center, self.names if names is None else names, scales,
                          sizes=REWARD_DISH_SIZES, reach=REWARD_DISH_CROP)

    def guess(self, frame: Frame, center: tuple[int, int], names: Collection[str],
              scales: tuple[float, float] = (1.0, 1.0), *, sizes: tuple[int, ...] = DISH_SIZES,
              reach: int = DISH_CROP) -> DishGuess:
        """``sizes`` and ``reach``: the picture's sizes to try and half the square searched, at
        1280x720 (a recipe card's by default)."""
        sx, sy = scales
        cx, cy = center
        rx, ry = round(reach * sx), round(reach * sy)
        crop = frame[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
        scores: list[tuple[float, str]] = []
        for name in names:
            if name not in self._icons:
                continue
            best = -1.0
            for template, mask in self._templates(name, scales, sizes):
                if template.shape[0] > crop.shape[0] or template.shape[1] > crop.shape[1]:
                    continue
                result = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED, mask=mask)
                result[~np.isfinite(result)] = -1.0
                best = max(best, float(result.max()))
            scores.append((best, name))
        if not scores:
            return DishGuess(None, 0.0, 0.0)
        scores.sort(reverse=True)
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        return DishGuess(scores[0][1], scores[0][0], scores[0][0] - runner_up)
