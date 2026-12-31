"""Ingredient cells of the cooking lists: icons, quality colours, stars and counts.

This package's own copy of what it used to borrow from the stable edition (854ebd5e):
``recipe_vision`` (``color_mask``, ``IngredientAtlas``, ``minus_centers``, ``stack_stars``,
``quantity_has_digit``) and ``recipe_inventory`` (``category_index``, ``stack_count``), so those modules can be deleted without touching this package. The atlas is the one change: it is
handed its pictures (``cooking.ingredient_pictures``) instead of opening the file.
Everything here works on a picture or on text; nothing sends an input.
"""

from __future__ import annotations

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.cooking.catalog import INVENTORY_TABS
from obsyc.agent.shared.item_cell import STARS, star_mask

# Slot background colours by quality rank: white, blue, purple, gold.
SWATCHES = [(198,203,203), (187,181,132), (165,133,159), (60,166,207)]
_Y, _X = np.ogrid[-28:29, -28:29]
RING = (_X**2 + _Y**2 >= 24**2) & (_X**2 + _Y**2 <= 27**2)

TAB_ALIASES = {
    "水果": 1, "鲜花类": 2, "花卉": 2, "鱼类": 3,
    "赶海生物": 4, "海鲜": 4, "拾潮生物": 4,
    "谷物类": 5, "蔬菜": 6, "其他食材": 7,
}


def color_mask(image, low, high):
    return cv2.inRange(image, np.asarray(low, dtype=np.uint8), np.asarray(high, dtype=np.uint8))


class IngredientAtlas:
    """Names an ingredient by its icon. ``cooking.ingredient_pictures`` reads the pictures and builds it:
    ``icons`` (RGBA) in the order of ``names``, and the quality rank of every crop by name."""

    def __init__(self, names, icons, crops):
        self.names = list(names)
        self.templates = [cv2.resize(icon, (24, 24), interpolation=cv2.INTER_AREA) for icon in icons]
        # Different size variants of the same crop can swap visual rank
        # after selection. Only resolve these ties using the observed rarity.
        self.crop_variants = {}
        for base, quality in crops.items():
            if quality != 1:
                continue
            family = {i: crops[name] for i, name in enumerate(self.names)
                      if name in crops and name.endswith(base)}
            for index in family:
                self.crop_variants[index] = family
        templates = np.asarray(self.templates, dtype=np.float32)[:, 5:19, 2:22]
        alpha = templates[:, :, :, 3:] / 255
        self.backgrounds = {
            color: templates[:, :, :, :3] * alpha + np.asarray(color, np.float32) * (1 - alpha)
            for color in SWATCHES
        }

    def identify(self, frame, center, color):
        x, y = center
        expected = self.backgrounds[tuple(color)]
        # Estimate a small capture tint from the outer ring, never from
        # the ingredient itself. Keep every atlas entry in the comparison.
        ring = frame[y-28:y+29, x-28:x+29]
        tint = 0
        if ring.shape[:2] == (57, 57):
            samples = ring[RING].astype(np.float32) - np.asarray(color, np.float32)
            samples = samples[np.max(np.abs(samples), axis=1) <= 20]
            if len(samples) >= 0.45 * RING.sum():
                delta = np.median(samples, axis=0)
                if np.max(np.abs(delta)) > 5:
                    tint = delta
        scores = np.full(len(expected), np.inf)
        samples_by_size = []
        for side in (50, 54, 58, 62, 66):
            crop = frame[y-side//2:y+side//2, x-side//2:x+side//2]
            if crop.shape[:2] != (side, side):
                continue
            actual = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)[5:19, 2:22]
            sample = actual - tint
            samples_by_size.append(sample)
            scores = np.minimum(scores, np.abs(expected - sample).mean(axis=(1, 2, 3)))
        if len(scores) < 2:
            return None
        winner = int(scores.argmin())
        family = self.crop_variants.get(winner)
        if family:
            rank = SWATCHES.index(tuple(color))
            minimum = scores[winner]
            for idx, quality in family.items():
                if quality != rank:
                    scores[idx] = np.inf
            candidate = int(scores.argmin())
            if candidate not in family or scores[candidate] > minimum + 3:
                return None
        a, b = np.argsort(scores)[:2]
        # A large margin over *all* other icons can tolerate more colour drift.
        # Never eliminate an out-of-recipe lookalike before comparing scores.
        margin = scores[b] - scores[a]
        if (scores[a] < 16 and margin > 3) or (scores[a] < 20 and margin > 8):
            video_annotations.publish_frame_boxes(
                frame, ((x - 28, y - 28, 57, 57),), label=video_annotations.Label.INGREDIENT, scores=(scores[a],),
            )
            return self.names[a]
        # Slender fish leave much of the background visible. Require the
        # same global winner after subtracting the rarity colour as well.
        if not family and scores[a] < 11 and margin > 1.5:
            templates = (expected - np.asarray(color, np.float32)).reshape(len(expected), -1)
            samples = (np.asarray(samples_by_size, np.float32) - color).reshape(len(samples_by_size), -1)
            lengths = np.linalg.norm(templates, axis=1)[:, None] * np.linalg.norm(samples, axis=1)
            similarity = (np.einsum("ij,kj->ik", templates, samples) / np.maximum(1, lengths)).max(axis=1)
            best, second = np.argsort(similarity)[-2:][::-1]
            if best == a and similarity[a] > .93 and similarity[a]-similarity[second] > .045:
                video_annotations.publish_frame_boxes(
                    frame, ((x - 28, y - 28, 57, 57),), label=video_annotations.Label.INGREDIENT, scores=(scores[a],),
                )
                return self.names[a]
        return None


def minus_centers(patch, *, tray=False):
    """Find the cream dash even when the orange badge merges with the artwork."""
    orange = color_mask(patch, (40, 90, 195), (100, 165, 255))
    cream = color_mask(patch, (160, 205, 220), (255, 255, 255))
    # The dash can be enclosed by the cream inventory panel.
    for contour in cv2.findContours(cream, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        left, top, w, h = cv2.boundingRect(contour)
        if not (9 <= w <= 17 and 3 <= h <= 7 and w >= 2*h and cv2.contourArea(contour) >= 18):
            continue
        x, y = left + w//2, top + h//2
        dx, dy = (10, 7) if tray else (8, 6)
        if x < dx+1 or y < dy+1 or x+dx+1 >= patch.shape[1] or y+dy+1 >= patch.shape[0]:
            continue
        bands = (orange[y-dy-1:y-dy+2, x-5:x+6], orange[y+dy-1:y+dy+2, x-5:x+6],
                 orange[y-2:y+3, x-dx-1:x-dx+2], orange[y-2:y+3, x+dx-1:x+dx+2])
        if all(cv2.countNonZero(band) >= .6*band.size for band in bands):
            yield x, y


def stack_stars(frame, center):
    """Read the cream stars at the upper left of a normalized inventory cell."""
    if not isinstance(frame, np.ndarray):
        return 0
    x, y = center
    stars = 0
    for dx, dy in STARS:
        patch = frame[y+dy-2:y+dy+3, x+dx-2:x+dx+3]
        if patch.shape[:2] != (5, 5):
            return 0
        bright = cv2.countNonZero(star_mask(patch))
        if bright < 13:
            break
        stars += 1
    return stars


def quantity_has_digit(frame, center):
    """Check the units digit, clear of the mushroom bag at the left edge."""
    if not isinstance(frame, np.ndarray):
        return None
    x, y = center
    digits = frame[y+11:y+25, x+16:x+30]
    if digits.shape[:2] != (14, 14):
        return None
    # A number always leaves dark ink at the right, even for multi-digit stacks.
    ink = np.count_nonzero(np.max(digits[1:11, 3:11], axis=2) < 140)
    if ink >= 5:
        return True
    # The tip of a tail or a claw can leave a few dark pixels there. The thinnest number leaves
    # more, so they mean nothing as long as the panel and the disc show clearly around them.
    panel_seen, disc_seen = (80, 50) if ink else (20, 15)
    if (cv2.countNonZero(color_mask(digits, (170, 215, 215), (245, 255, 255))) >= panel_seen
            and any(cv2.countNonZero(color_mask(digits, tuple(v-22 for v in c),
                                                  tuple(v+22 for v in c))) >= disc_seen for c in SWATCHES)):
        return False
    return None


def quantity_ink_end(frame, center):
    """How far right of the centre the count's dark ink reaches, or None when there is none.

    A single digit ends 21 or 22 px right of the centre. Two digits end at 23 or more, except
    that a narrow final 1 can end at 22."""
    x, y = center
    area = frame[y+10:y+24, x+10:x+34]
    if area.shape[:2] != (14, 24):
        return None
    columns = np.flatnonzero(np.count_nonzero(np.max(area, axis=2) < 140, axis=0) >= 2)
    return int(columns[-1]) + 10 if len(columns) else None


def category_index(text):
    return next((i for i, (label, _) in enumerate(INVENTORY_TABS) if label == text),
                TAB_ALIASES.get(text))


def stack_count(frame, center, read, *, unreadable=0):
    x, y = center
    number = read(frame, (x + 10, y + 8, 23, 18))
    return int(number) if number and len(number) <= 4 and number.isdecimal() else unreadable
