"""Offline collection and flower recognition. SPDX-License-Identifier: AGPL-3.0-only
The swatches, bag glyphs and flower feature/digit methods are derived from
Obsyc client/src/catalog/flowerHybrid.ts, agent/shared/item_cell.py and
agent/flower_vision.py. No game interaction or background scanning.
"""

import json
import os
import time

import cv2
import numpy as np

from obsyc.agent.flower_vision import flower_features as _features
from obsyc.agent.local_ocr import read_line_label
from obsyc.agent.shared.item_cell import DIGIT_TEMPLATES

# Only the atlas's two plant stages get swatches. Never infer them from
# colour words in a generic food, picked flower, planter or furniture name.
SWATCHES = {
    "紫罗兰": "8458c9",
    "堇紫": "5a3f9c",
    "奶桃": "f7b6a8",
    "奶黄": "f7e7a8",
    "嫣夜": "504282",
    "嫣紫": "a855c9",
    "嫣红": "d63e78",
    "宝蓝": "4c96e6",
    "寒霜": "dceeff",
    "摇蓝": "4c96e6",
    "星什": "2f3d73",
    "星漫": "7aa7f5",
    "朝颜": "a873ce",
    "浅粉": "f49a96",
    "浅紫": "d9c2ee",
    "浅蓝": "88c9f9",
    "淡粉": "f8bdd0",
    "淡蓝": "88c9f9",
    "灿黄": "f4b728",
    "炽橙": "f27830",
    "炽金": "e89d22",
    "炽霞": "e86652",
    "玉金": "b4c964",
    "瑰茶": "a84d3a",
    "紫霞": "a478c4",
    "绮霞": "e86652",
    "绯粉": "e35d8a",
    "蓝白": "7cb5f2",
    "雀黄": "f7df65",
    "雾绒": "2b2633",
    "霞粉": "f07fa4",
    "青夏": "9ad85c",
    "香槟": "ead2a8",
    "鹅黄": "f4e684",
    "黑绒": "2b2633",
    "橘": "ee8833",
    "橙": "ee8833",
    "白": "f4f6f9",
    "粉": "f398b8",
    "紫": "8458c9",
    "红": "dc4545",
    "绿": "4aa865",
    "蓝": "4b8be8",
    "青": "3cb8a8",
    "黄": "f5d24e",
}
GLYPH = tuple(DIGIT_TEMPLATES.values())
BASE = np.array([75, 83, 90], np.float32)


class BudPalette:
    """Find the parts that change colour among buds of the same species."""

    def __init__(self, ids, tiles):
        self.ids = ids
        family = tiles[ids].astype(np.float32)
        # Similar stems and leaves have little variance. Weight the most
        # distinctive pixels and keep the number and label bands out.
        weight = family.var(axis=0).max(axis=2)
        weight[:3] = 0
        weight[22:] = 0
        y, x = np.where(weight > weight.max() * 0.14)
        w = weight[y, x]
        self.scale = (w / np.linalg.norm(w))[:, None]
        bank = (family[:, y, x] * self.scale).reshape(len(ids), -1)
        self.bank = bank.T.copy()
        self.energy = np.square(bank).sum(1)
        # Test all integer displacements within four pixels in one pass.
        dy, dx = np.mgrid[-4:5, -4:5].reshape(2, 81, 1)
        self.samples = {}
        for side in (55, 69):
            yy = (4.5 + (y + 0.5) * side / 32 + dy).astype(np.float32)
            xx = (4.5 + (x + 0.5) * side / 32 + dx).astype(np.float32)
            self.samples[side] = cv2.convertMaps(xx, yy, cv2.CV_16SC2)

    def match(self, view, slot, build):
        x, y, bg = slot
        side = 69 if build else 55
        # Keep the native pixels here. Interpolate only once at the
        # subpixel positions of the high-variance parts of the bud.
        tile = cv2.getRectSubPix(view, (side + 10, side + 10), (int(x), int(y)))
        if not build or not np.array_equal(bg, BASE):
            tint = bg.astype(float)
            tile[cv2.inRange(tile, tint - 14, tint + 14) != 0] = BASE
        blurred = cv2.GaussianBlur(tile, (5, 5), 0.45 if build else 0.35)
        samples = cv2.remap(blurred, *self.samples[side], cv2.INTER_LINEAR)
        f = (samples * self.scale).reshape(len(samples), -1)
        squared = np.square(f).sum(1)[:, None] + self.energy - 2 * (f @ self.bank)
        errors = np.sqrt(np.maximum(0, squared.min(0)))
        a, b = errors.argsort()[:2]
        if errors[a] <= 40 and errors[b] - errors[a] >= 4:
            return self.ids[a]
        return None


class Flowers:
    def __init__(self, data):
        with np.load(data / "flower_inventory.npz", allow_pickle=False) as atlas:
            self.names = []
            self.colors = {}
            families = {}
            for name in atlas["names"].tolist():
                prefix = next((p for p in SWATCHES if name.startswith(p)), "")
                color = SWATCHES.get(prefix)
                species = name[len(prefix) :] or name
                families.setdefault(species, []).append(len(self.names))
                for stage in (("苞" if name.endswith("冰凌花") else "花苞"), "株"):
                    self.names.append(name + stage)
                    if color is not None:
                        self.colors[name + stage] = color
            self.tiles = atlas["icons"]
            self.buds = {}
            for group in families.values():
                if len(group) > 1:
                    palette = BudPalette(group, self.tiles)
                    self.buds.update(dict.fromkeys(group, palette))
            f = _features(self.tiles)
            self.bank = f.T.copy()
            self.energy = np.square(f).sum(1)

    def load_plants(self, trees, images):
        # Keep the full-resolution flower atlas for conservative retries.
        # The small bank checks nine alignments for all new cells in one pass.
        names = list(self.names)
        tiles = list(self.tiles)
        if trees:
            tree = images.astype(np.float32)
            alpha = tree[:, :, :, 3:] / 255
            blended = tree[:, :, :, :3] * alpha + BASE * (1 - alpha)
            tiles.extend(blended.astype(np.uint8))
            names.extend(trees)
        self.plant_names = names
        yy, xx = np.mgrid[:24, :24]
        keep = (yy >= 3) & (yy < 20) & (xx >= 3) & (xx < 21)
        y, x = np.where(keep)
        self.offsets = np.array([((y + j) * 26 + x + i) for j in range(3) for i in range(3)])
        refs = np.stack([cv2.resize(t, (24, 24), interpolation=cv2.INTER_AREA)[keep] for t in tiles])
        bank = self.colored(refs)
        self.pictures = bank.T.copy()
        self.norm = np.square(bank).sum(1)

    @staticmethod
    def colored(samples):
        b, g, r = cv2.split(samples.astype(np.float32) - BASE)
        mid = (b + g + r) * 0.4
        return cv2.merge((b * 2.2 - mid, g * 2.2 - mid, r * 2.2 - mid)).reshape(len(samples), -1)

    def plants(self, view, slots, build):
        if not slots:
            return {}
        side = 75 if build else 60
        small = np.empty((len(slots), 26, 26, 3), np.uint8)
        for i, (x, y, bg) in enumerate(slots):
            patch = cv2.getRectSubPix(view, (side, side), (x - 0.5, y - 0.5))
            if not build or abs(int(bg[0]) - 75) > 8:
                tint = bg.astype(float)
                patch[cv2.inRange(patch, tint - 14, tint + 14) != 0] = BASE
            cv2.resize(patch, (26, 26), dst=small[i], interpolation=cv2.INTER_AREA)
        patches = small.reshape(len(slots), -1, 3)[:, self.offsets].reshape(len(slots) * 9, -1, 3)
        f = self.colored(patches)
        scores = 2 * (f @ self.pictures) / (np.square(f).sum(1)[:, None] + self.norm)
        scores = scores.reshape(len(slots), 9, -1).max(1)
        top = np.argpartition(-scores, 1, axis=1)[:, :2]
        result = {}
        for i, (a, b) in enumerate(top):
            value = scores[i, a]
            if value >= 0.74 and a in self.buds:
                # The whole silhouette selects the species. Only resolve a
                # colour if its bud pattern and overall shape both agree.
                bud = self.buds[a].match(view, slots[i], build)
                if bud is not None and scores[i, bud] >= 0.71:
                    result[i] = self.names[bud], max(0.9, scores[i, bud])
            elif value >= 0.87 and value - scores[i, b] > 0.014:
                result[i] = self.plant_names[a], value
            elif value >= 0.74 and a < len(self.names):
                flower = self.identify(view, *slots[i], build)
                if flower:
                    result[i] = flower, 0.9
        return result

    def identify(self, view, x, y, bg, build):
        # Test the full coloured flower silhouette. Ignore lower-right counts.
        side = 69 if build else 55
        tile = cv2.getRectSubPix(view, (side + 10, side + 10), (x - 0.5, y - 0.5))
        if not build or not np.array_equal(bg, BASE):
            # Only strip the flat slot background. Leave actual petals untouched.
            tile[np.max(np.abs(tile.astype(np.float32) - bg), axis=2) < 14] = BASE
        step = 2 if build else 1
        crops = [
            cv2.resize(tile[j : j + side, i : i + side], (32, 32), interpolation=cv2.INTER_AREA)
            for j in range(1, 10, step)
            for i in range(1, 10, step)
        ]
        f = _features(np.stack(crops))
        scores = (2 * (f @ self.bank) / (np.square(f).sum(1)[:, None] + self.energy)).max(0)
        a, b = np.argsort(-scores)[:2]
        if scores[a] >= 0.89 and scores[a] - scores[b] >= 0.012:
            return self.names[a]
        return None


def _mask(image, low, high):
    return cv2.inRange(image, np.array(low, np.uint8), np.array(high, np.uint8))


def _boxes(mask):
    return sorted(
        (
            tuple(cv2.boundingRect(c))
            for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        ),
        key=lambda rect: rect[0],
    )


class Quantities:
    def __init__(self, data, ocr):
        self.ocr = ocr
        with np.load(data / "flower_ui.npz", allow_pickle=False) as ui:
            self.digits = ui["digits"].astype(np.int16)
            self.codes = ui["labels"]

    def build(self, view, x, y):
        roi = view[y + 15 : y + 33, x - 6 : x + 33]
        mask = _mask(roi, (126, 143, 149), (186, 206, 215))
        boxes = [b for b in _boxes(mask) if 9 <= b[3] <= 15 and b[1] >= 1]
        if not boxes or not 26 <= boxes[-1][0] + boxes[-1][2] / 2 <= 32:
            return None
        # Read the contiguous, right-aligned glyphs. A light trunk or pot
        # can otherwise be mistaken for a preceding digit.
        first = len(boxes) - 1
        while first > 0:
            left, top, w, h = boxes[first - 1]
            if not (8 <= boxes[first][0] - left <= 12 and abs(boxes[-1][1] - top) <= 1):
                break
            first -= 1
        value = 0
        for left, top, w, h in boxes[first:]:
            digit = cv2.resize(roi[top : top + h, left : left + w, 1], (8, 12), interpolation=cv2.INTER_AREA)
            errors = np.abs(self.digits - digit).mean(axis=(1, 2))
            best = errors.argmin()
            code = int(self.codes[best])
            if errors[best] > 28 or errors[self.codes != code].min() - errors[best] < 2:
                return None
            value = value * 10 + code
        return value or None

    def bag(self, view, x, y):
        # Only dark digits surrounded by a pale stroke qualify. A stack of one
        # has no glyph in the bag. If there is an ambiguous mark, skip it.
        roi = view[y + 7 : y + 27, x + 7 : x + 30]
        qty = self._bag_digits(roi)
        if qty is None and view.shape[0] > 720:
            # Small native-height captures can have fragmented outlines.
            # Retry only unresolved glyphs using the same digit safeguards.
            qty = self._bag_digits(cv2.GaussianBlur(roi, (3, 3), 0.45))
        return qty

    def _bag_digits(self, roi):
        mask = _mask(roi, (33, 45, 60), (106, 120, 140))
        parts = _boxes(mask)
        parts = [
            (l, t, w, h) for l, t, w, h in parts if l >= 2 and 2 <= t <= 9 and 3 <= w <= 8 and 7 <= h <= 11
        ]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if not parts or parts[-1][0] < 8:
            if max(cv2.matchTemplate(gray, g, cv2.TM_CCOEFF_NORMED).max() for g in GLYPH) < 0.68:
                return 1
            return None
        l, t, w, h = parts[-1]
        if not 11 <= l + w / 2 <= 18:
            return None
        pair = len(parts) >= 2 and 6 <= l - parts[-2][0] <= 10 and abs(t - parts[-2][1]) <= 1
        if pair:
            l0, t0, w0, h0 = parts[-2]
            if l0 + w0 / 2 > 10 or l + w / 2 < 13:
                return None
        else:
            # A lone digit sits closer to the centre. In the units column of
            # a pair a broken tens glyph must never turn 24 into 4.
            if l + w / 2 >= 15:
                return None
            l0 = l
        if t + h >= 19 or (gray[t + h : t + h + 2, l0 : l + w] > 175).mean() < 0.45:
            return None
        # Narrow pairs can be 11 or 17 after scaling. Read both glyphs.
        patch = roi[t - 2 : t + h + 2, max(0, l0 - 2) : l + w + 2]
        text = self.ocr.read(patch)
        if not text and pair:
            # A dark envelope edge sometimes enters the two-pixel border.
            # Preserve both glyphs, reducing only the padding on a retry.
            text = self.ocr.read(roi[t - 1 : t + h + 1, l0 - 1 : l + w + 1])
        if text.isdecimal() and len(text) == (2 if pair else 1) and not text.startswith("0"):
            return int(text)
        return None


class CropPlants:
    """Secondary lookup for unrecognised live plants, never seed counts."""

    def __init__(self, names, images):
        self.names = names
        self.refs = None
        if names:
            icons = images.astype(np.float32)
            alpha = icons[:, :, :, 3:] / 255
            rgb = icons[:, :, :, :3] * alpha + BASE * (1 - alpha)
            self.refs = np.stack([self.core(t) for t in rgb.astype(np.uint8)])

    def identify(self, view, x, y, bg):
        if self.refs is None:
            return None
        # Use the plant silhouette and fruit together, excluding the label,
        # lower right quantity and colour of the rarity disc.
        tint = bg.astype(float)
        patch = cv2.getRectSubPix(view, (60, 60), (x - 0.5, y - 0.5))
        patch[cv2.inRange(patch, tint - 14, tint + 14) != 0] = BASE
        tests = np.stack([self.core(patch[i : i + 54, j : j + 54]) for i in (2, 3, 4) for j in (2, 3, 4)])
        distances, ids = cv2.batchDistance(tests, self.refs, cv2.CV_32F, normType=cv2.NORM_L1, K=2)
        errors = np.full(len(self.names), np.inf)
        np.minimum.at(errors, ids, distances / self.refs.shape[1])
        a, b = errors.argsort()[:2]
        if errors[a] < 12 and errors[b] - errors[a] > 4:
            return self.names[a]
        return None

    @staticmethod
    def core(tile):
        sample = cv2.resize(tile, (26, 26), interpolation=cv2.INTER_AREA)[3:23, 4:22]
        sample[16:, 12:] = 0
        return sample.flatten()


class Seeds:
    """Read the emblem independently of the nearly identical bag or envelope."""

    def __init__(self, names, images):
        self.names = names
        if not names:
            return
        icons = images.astype(np.float32)
        alpha = icons[:, :, :, 3:] / 255
        tiles = (icons[:, :, :, :3] * alpha + np.array([196, 202, 203], np.float32) * (1 - alpha)).astype(
            np.uint8
        )
        self.refs = np.stack([cv2.resize(t, (54, 54)) for t in tiles])
        self.emblems = self.refs[:, 19:39, 17:37].reshape(len(tiles), -1).copy()

    def identify(self, view, slots):
        if not self.names:
            return {}
        cells = [i for i, (_, _, bg) in enumerate(slots) if bg[1] > 185 and bg[0] > 165]
        if not cells:
            return {}
        tiles = []
        for n in cells:
            x, y, _ = slots[n]
            tiles.append(view[int(y) - 30 : int(y) + 30, int(x) - 30 : int(x) + 30])
        tiles = np.stack(tiles)
        # Search +/- 3 px for the badge. The count and the previous label
        # must not influence either the identity or the runner-up margin.
        tests = np.stack(
            [tiles[:, 19 + j : 39 + j, 17 + i : 37 + i] for j in range(7) for i in range(7)], axis=1
        )
        width = self.emblems.shape[1]
        distance, index = cv2.batchDistance(
            tests.reshape(-1, width), self.emblems, cv2.CV_32F, normType=cv2.NORM_L1, K=2
        )
        found = {}
        for n, (errors, ids) in enumerate(
            zip(distance.reshape(len(cells), -1), index.reshape(len(cells), -1))
        ):
            best = errors.argmin()
            choice = ids[best]
            if errors[best] > 18 * width or errors[ids != choice].min() - errors[best] < 3 * width:
                continue
            j, i = divmod(int(best) // 2, 7)
            # Reject unrelated items even if a small part resembles the badge.
            actual = tiles[n, j + 7 : j + 38, i + 7 : i + 47]
            if cv2.absdiff(actual, self.refs[choice, 7:38, 7:47]).mean() < 28:
                found[cells[n]] = self.names[choice]
        return found


class LocalOCR:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def read(self, patch):
        self.checkpoint()
        return read_line_label(patch, color=True, confidence=0.93).strip() if patch.size else ""


def shop_areas(view):
    # Geometry relative to the centre of the purchase dialogue, normalized
    # to a height of 720. Inspect an NPC badge, a name and a separate price.
    c = view.shape[1] // 2
    badge = view[489:522, c - 280 : c - 195]
    if cv2.countNonZero(_mask(badge, (99, 164, 199), (161, 220, 248))) < 1470:
        return None
    paper = view[570:649, c - 264 : c + 233]
    if (
        cv2.countNonZero(_mask(paper, (190, 215, 216), (236, 253, 255)))
        < paper.shape[0] * paper.shape[1] * 0.60
    ):
        return None
    cyan = _mask(paper, (159, 146, 40), (214, 205, 126))
    x, y, w, h = cv2.boundingRect(cyan[:36])
    if w < 24 or h < 13 or h > 28 or x + w > 490 or cv2.countNonZero(cyan[38:76, :220]) < 48:
        return None
    left = c - 264 + x
    top = 570 + y
    return (
        view[493:520, c - 263 : c - 213],
        view[top - 3 : top + h + 3, left - 3 : left + w + 3],
        left + w // 2,
        top - 18,
    )


class GardenShop:
    """Glen's gardening grid. Only the bag can supply quantities."""

    def __init__(self, ocr):
        self.ocr = ocr
        self.tab_key = None
        self.active = False
        self.titles = {}

    @staticmethod
    def selected(view):
        # The right end of the active underline fits into the idle probe.
        bar = view[116:122, -269:-205]
        gap = view[116:122, -191:-148]
        ivory = lambda patch: cv2.countNonZero(_mask(patch, (192, 227, 235), (243, 255, 255)))
        return ivory(bar) > 310 and ivory(gap) < 100

    def cards(self, view, known):
        if not known or not self.selected(view):
            return None
        tab = view[81:109, -321:-234]
        key = tab.tobytes()
        if self.tab_key != key:
            self.tab_key = key
            self.active = self.ocr.read(tab) == "缤纷园艺"
        if not self.active:
            return None
        result = []
        for offset in (613, 451, 289, 128):
            x = view.shape[1] - offset
            # An available card has a light nameplate above a dark price
            # band. Locate that edge afresh, even in mid-scroll. Dimmed
            # sold-out cards fail the light test. Never OCR the price.
            side = view[130:700, x + 53 : x + 57, 2].mean(axis=1)
            edges = np.flatnonzero((side[:-2] > 210) & (side[1:-1] >= 150) & (side[2:] < 150)) + 132
            for y in edges:
                if y < 182 or y > 692 or side[y - 130 : y - 124].mean() > 102:
                    continue
                patch = view[y - 23 : y - 2, x - 58 : x + 58]
                if patch[:, :5, 2].mean() < 210 or patch[:, -5:, 2].mean() < 210:
                    continue
                ink = _mask(patch, (15, 30, 35), (145, 155, 165))
                l, t, w, h = cv2.boundingRect(ink)
                if not (38 <= w <= 110 and 10 <= h <= 17 and abs(l + w / 2 - 58) < 4):
                    continue
                title = patch[:, max(0, l - 5) : l + w + 5]
                key = title.tobytes()
                if key not in self.titles:
                    if len(self.titles) >= 96:
                        self.titles.pop(next(iter(self.titles)))
                    self.titles[key] = self.ocr.read(title)
                name = self.titles[key]
                count = known.get(name)
                if name.endswith("种子") and count and count > 0:
                    result.append((x, int(y) - 36, f"【已拥有：{count}】"))
        return result


def complete_totals(labels, read):
    """A visible stack without a quantity invalidates that name for this sample."""
    seen = {}
    incomplete = set()
    for x, y, name in labels:
        qty = read(x, y, name)
        if qty:
            seen[name] = seen.get(name, 0) + qty
        else:
            incomplete.add(name)
    for name in incomplete:
        seen.pop(name, None)
    return seen


class FlowerScan:
    """Session-only stacks. Never inherit the shop's historical positives."""

    PENDING = -1  # Wire value: exclude from totals until a fresh observation.

    def __init__(self, flowers):
        self.plants = set(flowers.names)
        self.seeds = {name[:-1] + "种子" for name in self.plants if name.endswith("株")}
        self.counts = {}
        self.changed = False
        self.anchor = None
        self.reset_view()

    def reset_view(self):
        self.priority = False
        self.rechecking = False
        self.moving = None
        self.bag_reads = {}

    def store(self, seen):
        if any(self.counts.get(n) != q for n, q in seen.items()):
            self.counts.update(seen)
            self.changed = True

    def scroll(self, view, mode, labels, read, now):
        # The shop needs a stationary layout. In the opt-in scan two frames
        # may instead agree on a name and quantity at different coordinates.
        # Skip the first layout, and bound the poll rate during a drag.
        if mode == "B":
            self.priority = self.rechecking = False
        elif not self.priority:
            prior = self.anchor[1] if self.anchor and self.anchor[0][0] == mode else ()
            self.priority = any(
                self.counts.get(n) in (self.PENDING, 1, 2, 3)
                for group in (prior, labels)
                for _, _, n in group
            )
        if self.moving is None or self.moving[0] != mode or now - self.moving[1] > 0.5:
            self.moving = (mode, now, {})
            return
        if now - self.moving[1] < (0.025 if mode == "B" else 0.05 if self.priority else 0.08):
            return
        if mode == "B":
            # Bag digits invoke OCR. Rotate a small budget over visible flower
            # seeds rather than blocking one frame for the entire grid.
            stacks = {}
            for x, y, name in labels:
                if name in self.seeds:
                    stacks.setdefault(name, []).append((x, y))
            for name in sorted(stacks, key=lambda n: self.bag_reads.get(n, (0, None))[0])[:2]:
                stamp, prior = self.bag_reads.get(name, (0, None))
                values = [read(view, x, y) for x, y in stacks[name]]
                qty = sum(values) if all(values) else None
                if qty and qty == prior and now - stamp < 1.2:
                    self.store({name: qty})
                self.bag_reads[name] = (now, qty)
            self.moving = (mode, now, {})
        else:
            seen = complete_totals(
                (item for item in labels if item[2] in self.plants),
                lambda x, y, _: read(view, x, y),
            )
            prior = self.moving[2]
            self.store({n: q for n, q in seen.items() if prior.get(n) == q})
            self.moving = (mode, now, seen)

    @staticmethod
    def page(view, mode):
        # Active tab underline and optional subcategory disc. Layouts can reflow
        # with aspect ratio, so compare positions instead of hardcoding Plants.
        if mode == "B":
            return None
        for bar in (517, 560) if mode == "S" else (270, 227):
            line = _mask(view[bar + 11 : bar + 25], (60, 186, 230), (141, 252, 255))
            tabs = [(x + w // 2) // 8 for x, y, w, h in _boxes(line) if 32 <= w <= 90 and 4 <= h <= 9]
            if len(tabs) != 1:
                continue
            row = _mask(view[bar + 35 : bar + 87], (60, 205, 237), (138, 253, 255))
            sub = next(
                ((x + w // 2) // 8 for x, y, w, h in _boxes(row) if 42 <= w <= 52 and 42 <= h <= 52), None
            )
            return bar, tabs[0], sub
        return None

    def reconcile(self, view, mode, labels, seen):
        # Compare stable layouts only. A toolbar can vanish briefly during
        # placement, so keep the last stable reference across tracker resets.
        page = (mode, view.shape[1], self.page(view, mode))
        cells = sorted(labels, key=lambda p: (p[1], p[0]))
        anchor = self.anchor
        self.anchor = (page, cells)
        if not anchor or anchor[0] != page or not anchor[1]:
            return
        old = anchor[1]
        names = {n for x, y, n in cells}
        missing = [
            i
            for i, (_, _, n) in enumerate(old)
            if n not in names
            and self.counts.get(n, 0) != 0
            and n in (self.seeds if mode == "B" else self.plants)
        ]
        if not missing:
            return

        def occupant(pos, name):
            x, y = pos[:2]
            return next(
                (
                    cell
                    for cell in cells
                    if cell[2] == name and abs(cell[0] - x) <= 3 and abs(cell[1] - y) <= 3
                ),
                None,
            )

        def clipped(item, neighbour, match):
            # A one-pixel drag can clip an edge cell while every other name
            # still appears stationary within the grid's rounding tolerance.
            if mode == "S":
                x = item[0] + match[0] - neighbour[0]
                return not 65 < x < view.shape[1] - 65
            if mode == "E":
                y = item[1] + match[1] - neighbour[1]
                return y >= 668 or y <= 350 or y <= 393 <= item[1]
            return False

        for i in missing:
            item = old[i]
            name = item[2]
            left = i > 0 and occupant(old[i - 1], old[i - 1][2])
            right = i + 1 < len(old) and occupant(old[i + 1], old[i + 1][2])
            if (left and clipped(item, old[i - 1], left)) or (right and clipped(item, old[i + 1], right)):
                continue
            filled = i + 1 < len(old) and not right and occupant(item, old[i + 1][2])
            if left and filled:
                # Pinned predecessor + successor closing the gap. Their digit
                # crops may be obscured; only the two stable names are needed.
                seen[name] = 0
            elif mode != "B" and 0 < self.counts[name] <= 3:
                # At an edge or a hole, don't turn a possible miss into zero.
                # Whole-strip shifts have no pinned neighbour. In the expanded
                # grid a horizontal shift within one row cannot be a scroll.
                short_strip = (
                    mode == "S"
                    and page[2] is not None
                    and item[0] <= 73
                    and old[-1][0] + 87 <= view.shape[1] - 65
                )
                first = i == 0 and filled and abs(old[1][1] - item[1]) <= 3 and (mode == "E" or short_strip)
                lone = len(old) == 1 and not cells and page[2] is not None
                if left or right or first or lone:
                    seen[name] = self.PENDING

    def update(self, view, mode, labels, observed, previous, stable):
        eligible = self.seeds if mode == "B" else self.plants
        seen = {n: q for n, q in observed.items() if n in eligible and previous.get(n) == q}
        names = {n for x, y, n in labels if n in eligible}
        if stable:
            if self.moving is not None:
                self.reconcile(view, mode, labels, seen)
            if mode != "B":
                for n in names:
                    if n not in observed and n not in previous and 0 < self.counts.get(n, 0) <= 3:
                        seen[n] = self.PENDING
            self.bag_reads.clear()
            self.moving = None
            self.store(seen)
        # Low stacks include the last self-pair (two or three of one colour).
        # Recheck changes promptly but allow the host to reuse settled frames.
        if mode != "B":
            low = any(
                self.counts.get(n) in (self.PENDING, 1, 2, 3) or observed.get(n) in (1, 2, 3) for n in names
            )
            self.priority = low or (not stable and self.priority)
            self.rechecking = self.priority and (
                not stable or any(observed.get(n) != previous.get(n) for n in names)
            )


class Collection:
    """Last confirmed positive observations. A scan is never a complete inventory."""

    def __init__(self, root, filename=None, seed=None, *, checkpoint=lambda: None):
        self.checkpoint = checkpoint
        self.path = filename
        self.ocr = LocalOCR(checkpoint)
        self.garden = GardenShop(self.ocr)
        self.counts = Quantities(root / "resource/data", self.ocr)
        self.known = {}
        self.flowers = None
        self.shop_key = None
        self.offer = ""
        self.unsaved = False
        self.reset()
        if filename and filename.is_file():
            try:
                doc = json.loads(filename.read_text("utf8"))
                if isinstance(doc, dict) and doc.get("version") == 1:
                    seed = doc.get("items")
            except (OSError, ValueError):
                self.unsaved = True
        if isinstance(seed, dict):
            self.known = {
                n: q for n, q in seed.items() if isinstance(n, str) and type(q) is int and 0 < q < 10000
            }

    def reset(self):
        self.previous = {}
        self.previous_layout = None
        self.sample_time = 0
        self.last_patch = {}

    def save(self):
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(dict(version=1, items=self.known), ensure_ascii=False, sort_keys=True),
                encoding="utf8",
            )
            os.replace(temp, self.path)
            self.unsaved = False
        except OSError:
            self.unsaved = True

    def clear(self):
        self.reset()
        self.known.clear()
        if self.flowers:
            self.flowers.counts.clear()
            self.flowers.anchor = None
            self.flowers.reset_view()
            self.flowers.changed = True
        self.save()

    def observe(self, view, mode, labels, now=None):
        # The persistent shop memory only accepts stationary views. The optional
        # flower scan can also follow moving stacks without saving them.
        # A stable empty island inventory can be evidence for its last stack.
        if mode not in ("B", "S", "E") or (not labels and (not self.flowers or mode == "B")):
            self.reset()
            return
        layout = (mode, tuple(labels))
        if layout != self.previous_layout:
            if self.flowers:
                read = self.counts.bag if mode == "B" else self.counts.build

                def read_moving(frame, x, y):
                    self.checkpoint()
                    return read(frame, x, y)

                self.flowers.scroll(view, mode, labels, read_moving, time.monotonic() if now is None else now)
            self.reset()
            self.previous_layout = layout
            return
        now = time.monotonic() if now is None else now
        interval = 0.05 if self.flowers and self.flowers.priority else 0.13
        if now - self.sample_time < interval:
            return
        stable = self.sample_time != 0
        self.sample_time = now
        read = self.counts.bag if mode == "B" else self.counts.build

        def read_stack(x, y, name):
            self.checkpoint()
            key = (x, y, name)
            crop = view[y + 7 : y + 33, x - 6 : x + 33]
            cached = self.last_patch.get(key)
            if cached is not None and cached[1] and cached[2] >= 2 and np.array_equal(cached[0], crop):
                qty = cached[1]
            else:
                qty = read(view, x, y)
                self.last_patch[key] = (
                    crop.copy(),
                    qty,
                    1 if not cached or qty != cached[1] else cached[2] + 1,
                )
            return qty

        seen = complete_totals(labels, read_stack)
        self.checkpoint()
        changed = {n: q for n, q in seen.items() if q == self.previous.get(n) and self.known.get(n) != q}
        if self.flowers:
            self.flowers.update(view, mode, labels, seen, self.previous, stable)
        self.previous = seen
        if changed:
            self.known.update(changed)
            self.save()

    def shop(self, areas):
        if areas is None or not self.known:
            return None
        npc, title, x, y = areas
        key = (npc.tobytes(), title.tobytes())
        if key != self.shop_key:
            self.shop_key = key
            self.offer = self.ocr.read(title) if self.ocr.read(npc) == "格连" else ""
        count = self.known.get(self.offer)
        if count and self.offer:
            return [(x, y, f"【已拥有：{count}】")]
        return []
