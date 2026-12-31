"""Read low stamina and verify recovery on the 16:9 HUD."""

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

PORTABLE_LOW_THRESHOLD = 7

# Normalized 12 x 16 silhouettes from the recorded HUD. Include 7/8/9
# to confirm recovery without confusing a low 6 with an 8.
_DIGITS = (
    "0f0 3f8 7fc 79e f1e e0e e0e e0f e0f e0e e0e e0e f1e 7fc 3fc 1f8",
    "01e 03f fff fff 03f 03f 01f 01f 01f 01f 01f 01f 01f 01f 01f 01e",
    "1fc ffe ffe f1f 00f 00f 00f 00e 01e 03c 078 1f0 3e0 fff fff fff",
    "3f8 ffc 7fe 61e 00e 01e 03c 0f8 0fc 0fe 00f 00f 40f 7ff ffe 7fc",
    "01e 03e 03e 07e 0fe 0fe 1ce 3ce 38e 70e fff fff fff 01e 00e 00e",
    "ffe ffe ffe f80 f80 f80 ffc ffe ffe 00f 00f 00f 00f f3f ffe ffc",
    "00e 07e 0fe 1e0 3c0 380 3bc ffe fff f8f f87 f87 387 3ff 1fe 0fc",
    "fff fff fff 00f 00e 01e 01e 03c 03c 038 078 078 0f0 0f0 0e0 1e0",
    "0f8 1fe 3fe 38f 387 38f 3de 1fc 1fe 38f f07 f07 f07 fdf 3fe 1fc",
    "0f0 3fc 3fe f8e f0f f07 f0f fdf 3ff 3ff 00e 00e 01c 07c 3f8 3e0",
)
_GLYPHS = np.array(
    [
        [[int(bit) for bit in f"{int(row, 16):012b}"] for row in digit.split()]
        for digit in _DIGITS
    ],
    np.uint8,
)


def read_digit(frame, key, scale=1.0, zero=False):
    """Recognize an isolated HUD digit, including a restored 7, 8 or 9."""
    if key is None:
        return None
    x = key[0] - round(87 * scale)
    y = key[1] - 51
    width = round(48 * scale)
    if (
        x < 0
        or y < 0
        or width < 1
        or x + width > frame.shape[1]
        or y + 39 > frame.shape[0]
    ):
        return None
    roi = frame[y : y + 39, x : x + width, :3]
    if roi.size == 0:
        return None
    if width != 48:
        roi = cv2.resize(roi, (48, 39))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(
        hsv,
        np.array((2, 95, 100), dtype=np.uint8),
        np.array((22, 255, 255), dtype=np.uint8),
    )
    orange[cv2.subtract(roi[:, :, 2], roi[:, :, 1]) < 43] = 0
    white = cv2.inRange(
        hsv,
        np.array((0, 0, 180), dtype=np.uint8),
        np.array((180, 88, 255), dtype=np.uint8),
    )
    mask = cv2.bitwise_or(orange, white)
    # The bright arc lies to the right of the number.
    mask[:, 39:] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i, (xx, yy, w, h, area) in enumerate(stats[1:], 1):
        if not (
            4 <= w <= 16
            and 13 <= h <= 20
            and 35 <= area <= 155
            and 21 <= xx + w / 2 <= 30
            and 18 <= yy + h / 2 <= 25
        ):
            continue
        row = mask[yy : yy + h]
        if np.count_nonzero(row[:, :xx]) + np.count_nonzero(row[:, xx + w :]) > 14:
            continue
        shape = (labels[yy : yy + h, xx : xx + w] == i).astype(np.uint8)
        norm = cv2.resize(shape, (12, 16), interpolation=cv2.INTER_NEAREST)
        scores = (_GLYPHS & norm).sum((1, 2)) / (_GLYPHS | norm).sum((1, 2))
        second, best = np.argsort(scores)[-2:]
        if scores[best] < 0.69 or scores[best] - scores[second] < 0.055:
            return None
        if best == 0 and not zero:
            return None
        return int(best)
    return None


class PortableGauge:
    def __init__(self) -> None:
        self.sample: tuple[int, float, Frame] | None = None

    def confirmed(self, frame: Frame, digit: int | None, now: float) -> bool:
        previous, self.sample = self.sample, None
        if digit is None or digit >= PORTABLE_LOW_THRESHOLD:
            return False
        self.sample = (digit, now, frame)
        return (previous is not None and previous[0] == digit
                and previous[2] is not frame and 0 < now - previous[1] <= 0.42)

    def restored(self, frame: Frame, key: tuple[int, int], scale: float, now: float) -> bool:
        previous, self.sample = self.sample, None
        x, y = key
        left, right = x - round(87 * scale), x - round(39 * scale)
        if not (0 <= left < right <= frame.shape[1] and 0 <= y - 44 < y - 16 <= frame.shape[0]):
            return False
        roi = frame[y - 44 : y - 16, left:right]
        if roi.size == 0:
            return False
        digit = read_digit(frame, key, scale, True)
        bright = cv2.inRange(
            cv2.cvtColor(roi, cv2.COLOR_BGR2HSV),
            np.array((0, 0, 180), dtype=np.uint8),
            np.array((180, 88, 255), dtype=np.uint8),
        )
        # Exclude the bright curved stamina bar. Two distinct pale glyphs
        # at their HUD baselines suffice even if the display fades immediately.
        if bright.shape[1] != 48:
            bright = cv2.resize(
                bright, (48, 28), interpolation=cv2.INTER_NEAREST
            )
        glyphs = [
            (int(x0), int(width))
            for x0, y0, width, height, area in cv2.connectedComponentsWithStats(
                bright
            )[2][1:]
            if 3 <= y0 <= 10
            and 4 <= width <= 16
            and 12 <= height <= 20
            and 34 <= area <= 155
            and x0 + width <= 38
        ]
        pair = any(
            3 <= x0 <= 15 and 17 <= x1 <= 28 and 10 <= x1 - x0 <= 18
            for x0, _ in glyphs
            for x1, _ in glyphs
        )
        # A single pale shape might be the gauge. Require the same
        # recognized high digit in two distinct, closely spaced frames.
        if len(glyphs) != 1 or digit is None or digit < PORTABLE_LOW_THRESHOLD:
            return pair and digit is None
        self.sample = (digit, now, frame)
        return (previous is not None and previous[0] == digit
                and previous[2] is not frame and 0 < now - previous[1] <= 0.42)
