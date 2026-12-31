"""Cooking exploration: recipe vision."""
import json
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent import video_annotations
from .recipe_inventory import SLOT_QUALITY


def _color_mask(image, low, high):
    return cv2.inRange(image, np.asarray(low, dtype=np.uint8), np.asarray(high, dtype=np.uint8))


class IngredientAtlas:
    def __init__(self, path):
        with np.load(path) as data:
            self.names = data["names"].tolist()
            self.templates = []
            for icon in data["icons"]:
                small = cv2.resize(icon, (24, 24), interpolation=cv2.INTER_AREA)
                self.templates.append(small)
        # Different size variants of the same crop can swap visual rank
        # after selection. Only resolve these ties using the observed rarity.
        prices = Path(path).with_name("material_prices.json")
        self.crop_variants = {}
        if prices.is_file():
            crops = {item["name"]: item["quality"] for item in json.loads(prices.read_bytes())["items"]
                     if item["category"] == "crop"}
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


_Y, _X = np.ogrid[-28:29, -28:29]
RING = (_X**2 + _Y**2 >= 24**2) & (_X**2 + _Y**2 <= 27**2)
SWATCHES = [(198,203,203), (187,181,132), (165,133,159), (60,166,207)]


def verified_slots(report, ranks, limit):
    return (report.allowed and len(report.slots) == len(ranks)
            and all(0 <= rank <= limit for rank in ranks)
            and sorted(slot.rarity for slot in report.slots) == sorted(SLOT_QUALITY[r] for r in ranks))


def minus_centers(patch, *, tray=False):
    """Find the cream dash even when the orange badge merges with the artwork."""
    orange = _color_mask(patch, (40, 90, 195), (100, 165, 255))
    cream = _color_mask(patch, (160, 205, 220), (255, 255, 255))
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


def selected_ingredients(frame, atlas, allowed, limit=1):
    """A selected stack has an orange minus badge that breaks its colour contour."""
    patch = frame[136:658, 99:378]
    mask = _color_mask(patch, (40, 90, 195), (100, 165, 255))
    centers = list(minus_centers(patch))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        left, top, w, h = cv2.boundingRect(contour)
        if 19 <= w <= 25 and 16 <= h <= 22:
            cx, cy = left + w//2, top + h//2
            if not any(abs(cx-u) <= 5 and abs(cy-v) <= 5 for u, v in centers):
                centers.append((cx, cy))
    for cx, cy in centers:
        x, y = cx + 99 - 13, cy + 136 + 23
        if not (169 <= y <= 625 and 130 <= x <= 345):
            continue
        rim = frame[y, [x-31, x+31]].astype(np.int16)
        if np.max(np.abs(rim - (225, 254, 255))) > 16:
            continue
        for rank, color in enumerate(SWATCHES[:limit+1]):
            sides = frame[y, [x-25, x+25]].astype(np.int16)
            if np.max(np.abs(sides - color)) > 20:
                continue
            name = selected_icon(frame, atlas, (x, y), rank)
            if name in allowed and not any(word in name for word in ("巨型", "巨大", "特大")):
                yield rank, name, (x, y)


def stack_stars(frame, center):
    """Read the cream stars at the upper left of a normalized inventory cell."""
    if not isinstance(frame, np.ndarray):
        return 0
    x, y = center
    stars = 0
    for dx, dy in ((-17, -23), (-23, -17), (-10, -26)):
        patch = frame[y+dy-2:y+dy+3, x+dx-2:x+dx+3]
        if patch.shape[:2] != (5, 5):
            return 0
        bright = cv2.countNonZero(_color_mask(patch, (183, 238, 238), (244, 255, 255)))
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
    if ink:
        return None
    if (cv2.countNonZero(_color_mask(digits, (170, 215, 215), (245, 255, 255))) >= 20
            and any(cv2.countNonZero(_color_mask(digits, tuple(v-22 for v in c),
                                                  tuple(v+22 for v in c))) >= 15 for c in SWATCHES)):
        return False
    return None


def _offset_icon(frame, atlas, center, color):
    # Only adjust the artwork sample. Keep the ring centre for clicks and count OCR.
    x, y = center
    matches = []
    for dx, dy in ((-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, -2),
                   (0, 1), (-1, 1), (1, 1), (-1, -1), (1, -1)):
        name = atlas.identify(frame, (x + dx, y + dy), color)
        if name is not None:
            matches.append((name, dx, dy))
    if not matches:
        return None
    name, dx, dy = matches[0]
    if len(matches) >= 2:
        return name if all(hit[0] == name for hit in matches) else None
    # A thin icon can match at only one neighbouring pixel after resizing.
    # Require the same full-atlas winner half a pixel to either side of that hit.
    if abs(dx) + abs(dy) != 1:
        return None
    for step in (.5, 1.5):
        patch = cv2.getRectSubPix(frame, (67, 67), (x + step * dx, y + step * dy))
        if atlas.identify(patch, (33, 33), color) != name:
            return None
    return name


def inventory(frame, atlas, allowed, *, limit=1):
    selected = list(selected_ingredients(frame, atlas, allowed, limit))
    yield from selected
    area = frame[136:658, 79:377]
    for rank, color in enumerate(SWATCHES):
        if rank > limit:
            break
        mask = _color_mask(area, tuple(v-20 for v in color), tuple(v+20 for v in color))
        if rank == 0:
            # A dimmed cream panel can enter the white stack's RGB range.
            # Its yellow cast separates it from the neutral grey backing.
            mask[cv2.subtract(area[:, :, 2], area[:, :, 0]) > 18] = 0
        # Antennae and claws split the rarity ring. Bridge small gaps only
        # within the cell, then fit the outer arc for asymmetric fragments.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (36 <= min(w, h) and 53 <= max(w, h) <= 62):
                continue
            if min(w, h) < 55 or abs(w-h) > 3:
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if not (27 <= radius <= 31 and 27 <= cx <= area.shape[1]-27
                        and 27 <= cy <= area.shape[0]-27):
                    continue
                # Last row may lose a few pixels along its bottom edge.
                if w >= 55 and h < w and abs(y + radius - cy) <= 1.5:
                    cx, cy = x+w//2, y+round(radius)
                center = (79+round(cx), 136+round(cy))
            else:
                center = (79+x+w//2, 136+y+h//2)
            if any(abs(center[0]-sx) < 12 and abs(center[1]-sy) < 12 for _, _, (sx, sy) in selected):
                continue
            name = atlas.identify(frame, center, color)
            if name is None:
                # Artwork can sit below the ring centre. Never retry a
                # recognized out-of-recipe icon against a narrower list.
                name = atlas.identify(frame, (center[0], center[1]+2), color)
            if name is None:
                name = _offset_icon(frame, atlas, center, color)
            if name in allowed and not any(word in name for word in ("巨型","巨大","特大")):
                yield rank, name, center

def selected_icon(frame, atlas, center, rank):
    # The artwork sits slightly lower than the ring. Reject ambiguous matches.
    x, y = center
    names = {atlas.identify(frame, (x + dx, y + dy), SWATCHES[rank])
             for dx, dy in ((0, 0), (0, 2), (1, 3), (2, 3), (2, 4), (0, 4), (-1, 1))}
    names.discard(None)
    return names.pop() if len(names) == 1 else None


def tray_patch(frame, center, scales):
    """Undo the HUD squeeze around a detected slot, without moving its click origin."""
    if scales == (1., 1.):
        return frame, center
    x, y = center
    dx, dy = (round(48*s) for s in scales)
    crop = frame[y-dy:y+dy, x-dx:x+dx]
    if crop.shape[:2] != (2*dy, 2*dx):
        return None, None
    return cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC), (48, 48)


def icon_sample(view, center):
    x, y = center
    patch = view[y-17:y+17, x-17:x+17]
    if patch.shape[:2] != (34, 34) or np.max(patch.std(axis=(0, 1))) < 10:
        return None
    return cv2.resize(patch, (12, 12), interpolation=cv2.INTER_AREA)


def same_icon(first, second):
    return first is not None and second is not None and cv2.absdiff(first, second).mean() <= 12


def verified_tray(frame, atlas, report, chosen, limit, scales=(1., 1.), *,
                  references=None, pending=None, reasons=None):
    def fail(message):
        if reasons is not None:
            reasons.append(message)
        return False

    if len(report.slots) != len(chosen):
        return fail(f"托盘期望 {len(chosen)} 格，识别 {len(report.slots)} 格")
    if not verified_slots(report, [rank for rank, _ in chosen], limit):
        return fail("托盘品质不符或超限，识别到 " + "、".join(s.rarity for s in report.slots))
    remaining = list(chosen)
    for index, slot in enumerate(sorted(report.slots, key=lambda s: s.center[1])):
        rank = SLOT_QUALITY.index(slot.rarity)
        view, origin = tray_patch(frame, slot.center, scales)
        if origin is None:
            return fail("托盘图标区域不完整")
        item = selected_icon(view, atlas, origin, rank)
        if not item:
            if references is None:
                return fail("托盘图标未识别")
            sample = icon_sample(view, origin)
            if index in references and same_icon(references[index], sample):
                item = chosen[index][1]
            elif pending is not None and index == len(chosen)-1 and sample is not None:
                # Provisional only. Caller must verify the clicked stack on two frames.
                pending.append(sample)
                item = chosen[index][1]
            else:
                return fail(f"托盘第 {index+1} 格图标未识别或已变化")
            if rank != chosen[index][0]:
                return fail(f"托盘第 {index+1} 格品质与选料不符")
        if (rank, item) not in remaining:
            return fail(f"托盘第 {index+1} 格识别为{item}，与计划食材或品质不符")
        remaining.remove((rank, item))
    return True
