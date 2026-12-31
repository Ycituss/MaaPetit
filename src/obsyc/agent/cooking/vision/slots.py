"""The round ingredient slots down the right side of the cooking screens, and whether what is in them
stays within the quality the player allows.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import numpy as np

from obsyc.agent.game_view import hud_x
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.template_detector import TemplateDetector

COOK_MAX_QUALITY_ALLOWED: dict[str, frozenset[str]] = {
    "white": frozenset(("normal",)),
    "blue": frozenset(("normal", "blue")),
    "purple": frozenset(("normal", "blue", "purple")),
    "gold": frozenset(("normal", "blue", "purple", "gold")),
}
DEFAULT_COOK_MAX_QUALITY = "blue"


def normalize_cook_max_quality(value: object) -> str:
    """Normalize user-selected auto-cook ingredient quality cap, defaulting fail-closed to `blue`."""
    text = str(value or "").strip().lower()
    if text in COOK_MAX_QUALITY_ALLOWED:
        return text
    return DEFAULT_COOK_MAX_QUALITY


# Right-column ingredient slot scan bounds & solid UI rarity swatches (BGR).
SLOT_CENTER_X_CANDIDATES = (1206, 1204, 1208)
SLOT_SCAN_Y_MIN = 170
SLOT_SCAN_Y_MAX = 560
SLOT_PATCH_RADIUS = 36
SLOT_NMS_MIN_DY = 70
SLOT_RIM_MIN_RATIO = 0.62
SLOT_RIM_MIN_CONTRAST = 24.0

SLOT_SWATCH_NORMAL_BGR = np.array((198.0, 203.0, 203.0), dtype=np.float32)
SLOT_SWATCH_BLUE_BGR = np.array((187.0, 181.0, 132.0), dtype=np.float32)
SLOT_SWATCH_PURPLE_BGR = np.array((165.0, 133.0, 159.0), dtype=np.float32)
SLOT_SWATCH_GOLD_BGR = np.array((60.0, 166.0, 207.0), dtype=np.float32)

SLOT_NORMAL_MIN_RATIO = 0.45
SLOT_RARE_BLOCK_RATIO = 0.20
SLOT_RARE_CONTAMINATION_MAX = 0.08


class _SlotShape(NamedTuple):
    """A slot at one squeeze: how far it reaches from its centre, and which of its pixels tell the cream
    rim and the background. Both leave out the top-right swap icon and the bottom-right count badge."""

    half_width: int
    half_height: int
    rim: MaskBool
    background: MaskBool

    def around(self, picture: Frame, cx: int, cy: int) -> Frame:
        return picture[cy - self.half_height : cy + self.half_height + 1, cx - self.half_width : cx + self.half_width + 1]

    def rim_score(self, picture: Frame, cx: int, cy: int) -> float:
        """How much of the rim of a slot centred there shows; 0 when that is too little to be one."""
        patch = self.around(picture, cx, cy)
        rim = patch[self.rim]
        shown = float(((rim[:, 0] > 200.0) & (rim[:, 1] > 220.0) & (rim[:, 2] > 225.0)).mean())
        if shown < SLOT_RIM_MIN_RATIO:
            return 0.0
        contrast = float(np.linalg.norm(rim.mean(axis=0) - patch[self.background].mean(axis=0)))
        return shown if contrast >= SLOT_RIM_MIN_CONTRAST else 0.0


@cache
def _slot_shape(sx: float, sy: float) -> _SlotShape:
    """The slot column is edge-anchored, so on ultrawide its circular slots become
    horizontal ellipses (``sx < 1``) and on 16:10 fullscreen they become
    vertical ellipses (``sy < 1``) in the normalized 1280x720 frame. The masks
    are evaluated in reference-pixel space so the original rim/background thresholds
    remain valid across 16:9, 16:10, and 21:9.
    """
    half_width = SLOT_PATCH_RADIUS if sx >= 0.999 else max(1, int(np.ceil(35.0 * sx)))
    half_height = SLOT_PATCH_RADIUS if sy >= 0.999 else max(1, int(np.ceil(35.0 * sy)))
    gy, gx = np.ogrid[
        -half_height : half_height + 1,
        -half_width : half_width + 1,
    ]
    ref_x = gx if sx >= 0.999 else gx / sx
    ref_y = gy if sy >= 0.999 else gy / sy
    dist = np.hypot(ref_x, ref_y)
    ang = np.degrees(np.arctan2(ref_y, ref_x))
    left_arc = (ang >= 100.0) | (ang <= -90.0)
    rim = (dist >= 32.0) & (dist <= 35.0) & left_arc
    background = (dist >= 24.0) & (dist <= 29.0) & left_arc
    return _SlotShape(half_width, half_height, rim, background)


RARITY_RANK = {"normal": 0, "blue": 1, "purple": 2, "gold": 3}  # the background of an ingredient, as a quality rank


@dataclass(frozen=True)
class IngredientSlotInspection:
    center: tuple[int, int]
    rarity: str  # "normal" | "blue" | "purple" | "gold" | "unknown"


@dataclass(frozen=True)
class SlotSafetyReport:
    slots: tuple[IngredientSlotInspection, ...]
    allowed: bool
    blocked_reason: str  # "" | "no_slots" | "gold_slot" | "purple_slot" | "blue_slot" | "unknown_slot"
    max_quality: str = DEFAULT_COOK_MAX_QUALITY


class IngredientSlots(TemplateDetector):
    """Found by their cream rims; what is in one is told by the colour of the disc behind it."""

    @staticmethod
    def _classify_slot_bg_pixels(pts_bgr: Frame) -> str:
        """Classify opaque circular slot background pixels fail-closed into normal/blue/purple/gold/unknown."""
        if pts_bgr.size == 0:
            return "unknown"
        b = pts_bgr[:, 0]
        g = pts_bgr[:, 1]
        r = pts_bgr[:, 2]
        max_c = np.maximum(np.maximum(b, g), r)
        min_c = np.minimum(np.minimum(b, g), r)

        d_purple = np.linalg.norm(pts_bgr - SLOT_SWATCH_PURPLE_BGR, axis=1)
        d_gold = np.linalg.norm(pts_bgr - SLOT_SWATCH_GOLD_BGR, axis=1)
        d_blue = np.linalg.norm(pts_bgr - SLOT_SWATCH_BLUE_BGR, axis=1)
        d_normal = np.linalg.norm(pts_bgr - SLOT_SWATCH_NORMAL_BGR, axis=1)

        is_purple = (d_purple <= 24.0) | (
            (b - g >= 16.0) & (r - g >= 14.0) & (max_c >= 100.0) & (max_c <= 215.0)
        )
        is_gold = (d_gold <= 28.0) | (
            (r - b >= 90.0) & (g - b >= 65.0) & (r >= 155.0) & (g >= 120.0) & (b <= 115.0)
        )
        is_blue = (
            (~is_purple)
            & (~is_gold)
            & (
                (d_blue <= 24.0)
                | (
                    (b - r >= 35.0)
                    & (g - r >= 30.0)
                    & (np.abs(b - g) <= 22.0)
                    & (b >= 145.0)
                    & (b <= 220.0)
                )
            )
        )
        is_normal = (
            (~is_purple)
            & (~is_gold)
            & (~is_blue)
            & (
                (d_normal <= 22.0)
                | ((max_c - min_c <= 18.0) & (max_c >= 172.0) & (max_c <= 228.0))
            )
        )

        purple_ratio = float(is_purple.mean())
        gold_ratio = float(is_gold.mean())
        blue_ratio = float(is_blue.mean())
        normal_ratio = float(is_normal.mean())

        if gold_ratio >= SLOT_RARE_BLOCK_RATIO:
            rarity = "gold"
        elif purple_ratio >= SLOT_RARE_BLOCK_RATIO:
            rarity = "purple"
        elif (
            blue_ratio >= SLOT_NORMAL_MIN_RATIO
            and purple_ratio < SLOT_RARE_CONTAMINATION_MAX
            and gold_ratio < SLOT_RARE_CONTAMINATION_MAX
        ):
            rarity = "blue"
        elif (
            normal_ratio >= SLOT_NORMAL_MIN_RATIO
            and purple_ratio < SLOT_RARE_CONTAMINATION_MAX
            and gold_ratio < SLOT_RARE_CONTAMINATION_MAX
        ):
            rarity = "normal"
        else:
            rarity = "unknown"
        return rarity

    def _slot_centers(self, picture: Frame, shape: _SlotShape) -> list[tuple[int, int]]:
        """The slots from the top down, each where its rim shows best."""
        sx, sy = self.horizontal_scale(), self.vertical_scale()
        columns = [hud_x(x, sx) for x in SLOT_CENTER_X_CANDIDATES]
        rim_dx = max(1, round(34 * sx))
        rows = slice(SLOT_SCAN_Y_MIN, SLOT_SCAN_Y_MAX + 1, 2)
        # One pixel of the rim rules out most places.
        likely = [(cx, (picture[rows, cx - rim_dx] > (195.0, 215.0, 220.0)).all(axis=1)) for cx in columns]
        found: list[tuple[float, int, int]] = []
        for row, cy in enumerate(range(rows.start, rows.stop, rows.step)):
            score, cx = max(((shape.rim_score(picture, cx, cy), cx) for cx, cream in likely if cream[row]),
                            key=lambda hit: hit[0], default=(0.0, 0))
            if score > 0.0:
                found.append((score, cx, cy))

        # Non-maximum suppression vertically (slots are ~93px apart at 16:9, ~84px at 16:10).
        min_dy = max(1, round(SLOT_NMS_MIN_DY * sy))
        centers: list[tuple[int, int]] = []
        for _, cx, cy in sorted(found, key=lambda hit: hit[0], reverse=True):
            if all(abs(cy - other) >= min_dy for _, other in centers):
                centers.append((cx, cy))
        return sorted(centers, key=lambda center: center[1])

    def _slots(self, frame: Frame) -> tuple[IngredientSlotInspection, ...]:
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return ()
        picture = frame.astype(np.float32)
        shape = _slot_shape(self.horizontal_scale(), self.vertical_scale())
        return tuple(
            IngredientSlotInspection((cx, cy), self._classify_slot_bg_pixels(shape.around(picture, cx, cy)[shape.background]))
            for cx, cy in self._slot_centers(picture, shape)
        )

    def inspect_slots(
        self,
        frame: Frame,
        *,
        max_quality: str = DEFAULT_COOK_MAX_QUALITY,
    ) -> SlotSafetyReport:
        """Locate all right-column circular ingredient slots and verify all are within `max_quality`."""
        quality = normalize_cook_max_quality(max_quality)
        slots = self._slots(frame)

        def report(blocked_reason: str) -> SlotSafetyReport:
            return SlotSafetyReport(slots, allowed=not blocked_reason, blocked_reason=blocked_reason, max_quality=quality)

        if not slots:
            return report(blocked_reason="no_slots")
        beyond = {slot.rarity for slot in slots} - COOK_MAX_QUALITY_ALLOWED[quality]
        if "gold" in beyond:
            return report(blocked_reason="gold_slot")
        if "purple" in beyond:
            return report(blocked_reason="purple_slot")
        if "blue" in beyond:
            return report(blocked_reason="blue_slot")
        if beyond:
            return report(blocked_reason="unknown_slot")
        return report(blocked_reason="")
