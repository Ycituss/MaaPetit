"""Per-resident-session state. Coordinates are in the chosen game viewport."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from .inventory import Collection, FlowerScan, shop_areas
from .vision import Tracker, bag_column, detect_mode, tall_bag


@dataclass(frozen=True)
class Layout:
    x: int
    y: int
    w: int
    h: int
    width: int
    height: int = 720

    def sample(self, frame):
        crop = frame[self.y : self.y + self.h, self.x : self.x + self.w]
        if crop.shape[:2] != (self.height, self.width):
            crop = cv2.resize(crop, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return crop[:-20]


def layouts(w, h):
    # Keep the native mapping first. Some clients fit the UI to a centred
    # 16:9 area, others anchor controls to the top/bottom or stretch them.
    native = round(w * 720 / h)
    if 880 <= native <= 3840:
        yield Layout(0, 0, w, h, native)
    if abs(native - 1280) <= 5:
        return
    fw, fh = min(w, round(h * 16 / 9)), min(h, round(w * 9 / 16))
    yield Layout((w - fw) // 2, (h - fh) // 2, fw, fh, 1280)
    if fh < h:
        yield Layout(0, h - fh, fw, fh, 1280)
        yield Layout(0, 0, fw, fh, 1280)
        height = round(h * 1280 / w)
        if 720 < height <= 1050:
            yield Layout(0, 0, w, h, 1280, height)
    yield Layout(0, 0, w, h, 1280)


class Session:
    def __init__(self, root: Path, path: Path | None, engine, pairs: bool, *, checkpoint=lambda: None):
        self.checkpoint = checkpoint
        self.memory = Collection(root, path, checkpoint=checkpoint)
        if pairs:
            self.memory.flowers = FlowerScan(engine.flowers)
        self.tracker = Tracker(engine, self.memory)
        self.mode = "-"
        self.size = None
        self.preferred = None

    def suspend(self):
        self.tracker.reset()
        self.mode = "-"

    def read(self, frame, now=None):
        h, w = frame.shape[:2]
        if self.size != (w, h):
            self.suspend()
            self.size = w, h
            self.preferred = None
        candidates = list(layouts(w, h))
        if self.preferred is not None:
            candidates.remove(self.preferred)
            candidates.insert(0, self.preferred)
        for area in candidates:
            self.checkpoint()
            view = area.sample(frame)
            extra = area.height - 720
            tags = None
            if extra:
                mode = "B" if tall_bag(view, extra) else "-"
            else:
                mode = detect_mode(view)
                if mode == "B" and len(candidates) > 1 and not bag_column(view):
                    continue
                if mode == "-" and self.memory.known:
                    tags = self.memory.shop(shop_areas(view))
                    if tags is not None and self.memory.offer:
                        mode = "G"
                    else:
                        tags = self.memory.garden.cards(view, self.memory.known)
                        if tags is not None:
                            mode = "N"
            if mode == "-":
                continue
            self.preferred = area
            self.mode = mode
            if tags is not None:
                self.tracker.reset()
                return area, tags
            tags = self.tracker.track(view, mode, extra)
            self.checkpoint()
            self.memory.observe(view, mode, tags, now)
            return area, tags
        self.suspend()
        return candidates[0], []
