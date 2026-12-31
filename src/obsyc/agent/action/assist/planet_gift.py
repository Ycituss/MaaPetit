"""Foreground-only gift stand assist. All points are in normalized game space."""
from collections.abc import Callable
from enum import Enum, auto
from functools import lru_cache
import time as wall_time

import cv2
import numpy as np

from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.img_types import Frame
from obsyc.agent.vision import read_image

SEND_COOLDOWN = 5.0
PANEL_DELAY = 0.55
PANEL_TIMEOUT = 8.0
# Bounds include both top-anchored and centred 16:10 layouts.
_REGIONS = {
    "prompt": (730, 170, 1190, 645),
    "panel": (825, 0, 1060, 115),
    "box": (860, 56, 1190, 620),
    "name": (535, 120, 910, 335),
    "send": (520, 330, 940, 650),
}


class Stage(Enum):
    READY = auto()
    OPENING = auto()
    SELECTED = auto()


@lru_cache(maxsize=4)
def _templates(vertical: float) -> dict[str, list[Frame]]:
    bank = {}
    for key in _REGIONS:
        path = RESOURCE / "image" / "exploration" / "planet_gift" / f"{key}.png"
        image = read_image(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        scales = (
            (1.0, .96, 1.04, .92, 1.08, .88, 1.12, .84, 1.16)
            if key in ("name", "send") else (1.0, .95, 1.05, .90, 1.10)
        )
        bank[key] = [cv2.resize(image, None, fx=s, fy=s * vertical) for s in scales]
    return bank


def _locate(gray: Frame, key: str, templates: list[Frame]) -> tuple[float, int, int]:
    x, y, right, bottom = _REGIONS[key]
    roi = gray[y:bottom, x:right]
    best = (-1., 0, 0)
    for template in templates:
        if roi.shape[0] < template.shape[0] or roi.shape[1] < template.shape[1]:
            continue
        scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        # The focused Send button can invert text/background contrast.
        if key == "send":
            scores = np.abs(scores)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        best = max(best, (score, x + u + template.shape[1] // 2, y + v + template.shape[0] // 2))
        # Avoid four extra passes over the HUD when there is no interaction prompt.
        if key == "prompt" and score < .30 and template is templates[0]:
            break
        if score >= .90:
            break
    return best


class PlanetGift:
    def __init__(self, log: Callable[[str], None]) -> None:
        _templates(1.0)
        self.log = log
        self.panel_misses = 0
        self.stage = Stage.READY
        self.until = 0.0
        self.deadline = 0.0
        self.details = ""

    def step(
        self, frame: Frame, vertical: float, interact: Callable[[], bool],
        click: Callable[[int, int], bool],
    ) -> bool:
        """Return true after attempting input so other helpers discard this frame."""
        now = wall_time.monotonic()
        if now < self.until or frame.shape[:2] != (720, 1280):
            return False
        if self.stage != Stage.READY and now >= self.deadline:
            self.log("自动赠礼超时：" + (self.details or "未找到礼物面板或礼盒图标"))
            self.stage = Stage.READY
            self.until = now + 1.0
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bank = _templates(round(vertical, 3))

        def locate(key: str) -> tuple[float, int, int]:
            return _locate(gray, key, bank[key])

        # A session may start with the gift panel already open.
        panel = locate("panel")[0] >= .77
        if self.stage == Stage.SELECTED and not panel:
            # A single missed header can be an animation.
            self.panel_misses += 1
            if self.panel_misses >= 2:
                self.stage = Stage.READY
                self.details = ""
            return False
        self.panel_misses = 0
        if panel:
            name, nx, ny = locate("name")
            send, sx, sy = locate("send")
            self.details = f"礼盒名称 {name:.2f}，赠送按钮 {send:.2f}，相对位置 ({sx-nx}, {sy-ny})"
            if name >= .69 and send >= .72 and -4 <= sx-nx <= 75 and 160 * vertical <= sy-ny <= 360:
                ok = click(sx, sy)
                # Start at click completion. Never inspect the result or wait for departure.
                self.until = wall_time.monotonic() + SEND_COOLDOWN
                self.stage = Stage.READY
                self.log("已点击赠送，暂停识别 5 秒" if ok else "赠送点击失败，5 秒后重新识别")
                return True
            if self.stage == Stage.SELECTED:
                return False
            score, x, y = locate("box")
            if score < .81:
                return False
            ok = click(x, y)
            next_stage = Stage.SELECTED
        elif self.stage == Stage.READY and locate("prompt")[0] >= .77:
            ok = interact()
            next_stage = Stage.OPENING
        else:
            return False

        end = wall_time.monotonic()
        self.details = ""
        self.stage = next_stage if ok else Stage.READY
        self.deadline = end + PANEL_TIMEOUT
        self.until = end + (PANEL_DELAY if ok else SEND_COOLDOWN)
        if not ok:
            self.log("自动赠礼输入失败，5 秒后重新识别")
        else:
            self.log("已触发放置赠礼" if next_stage == Stage.OPENING else "已点击礼盒")
        return True
