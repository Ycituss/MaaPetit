"""Map the independently anchored panels in Glenn's Goods to reference pixels."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2

from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import desquash_frame
from obsyc.agent.glenn_goods import safe_point
from obsyc.agent.img_types import Frame


@dataclass
class ShopView:
    runtime: Runtime
    panel: Literal["shop", "picker", "filter"] = "shop"
    picker_closed: bool = False

    @property
    def context(self):
        return self.runtime.context

    @property
    def stopped(self) -> bool:
        return self.runtime.stopped

    def sleep(self, seconds: float):
        self.runtime.sleep(seconds)

    def capture(self) -> Frame:
        return self.arrange(self.runtime.capture())

    def arrange(self, raw: Frame) -> Frame:
        """The panel's parts of a `Runtime.capture` picture, moved to their reference places."""
        rt = self.runtime
        frame = desquash_frame(raw, rt.capture_horizontal_scale)
        if rt.capture_vertical_scale < 1:
            frame = cv2.resize(frame, (1280, round(720 / rt.capture_vertical_scale)))
        height, width = frame.shape[:2]
        if (width, height) == (1280, 720):
            return frame
        top = (height - 720) // 2
        if self.panel == "picker":
            left = (width - 1280) // 2
            return frame[top : top + 720, left : left + 1280].copy()
        if self.panel == "filter":
            return frame[-720:, -1280:].copy()
        # Keep all inventory rows on taller screens. The item details are
        # vertically centered, the header and Buy switch stay on the left.
        shop = frame[:, -1280:].copy()
        shop[:70, :250] = frame[:70, :250]
        shop[630:720, :250] = frame[-90:, :250]
        shop[600:720, 600:870] = frame[-120:, -680:-410]
        shop[100:600, 500:880] = frame[100 + top : 600 + top, -780:-400]
        return shop

    def point(self, x: int, y: int) -> tuple[int, int]:
        ax = 640 if self.panel == "picker" else 1280
        ay = 720 if self.panel == "filter" else 360
        if self.panel == "shop" and 880 <= x <= 1195:
            ay = 0
        return (
            round(ax + (x - ax) * self.runtime.capture_horizontal_scale),
            round(ay + (y - ay) * self.runtime.capture_vertical_scale),
        )

    def click(self, x: int, y: int, *, post_delay: float):
        if post_delay:
            return self.runtime.click(*self.point(x, y), post_delay=post_delay)
        with self.during_click(x, y):
            return True

    def during_click(self, x: int, y: int):
        return self.runtime.foreground_click(*self.point(*safe_point(x, y)))

    def move(self, x: int, y: int):
        return self.runtime.move(*self.point(x, y))

    def ocr(self, *, roi: Sequence[int], frame: Frame | None = None):
        return self.runtime.ocr(frame=self.capture() if frame is None else frame, roi=roi, anchor="natural")
