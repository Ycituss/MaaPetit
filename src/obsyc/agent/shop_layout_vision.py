"""格连商店界面布局与金币图标检测。

顶部标签页标题仍由 ``shop_title_vision`` OCR 定位；商品卡片位置改为通过
``resource/image/exploration/shop_coin_icon.png`` 在归一化截图中模板匹配，
不再依赖写死的 1280x720 卡片槽位。检测结果会保持图像坐标，由调用方通过
``Runtime.move`` 反算成实际截图坐标。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.img_types import Frame
from obsyc.paths import app_root

# 格连商店标签页标题（自左向右）；实际点击坐标由 OCR 实时识别结果决定。
SHOP_TAB_TITLES: tuple[str, ...] = ("备忘所需", "杂货小物", "缤纷园艺", "星球建设")

COIN_TEMPLATE_PATH = (
    app_root() / "resource" / "image" / "exploration" / "shop_coin_icon.png"
)
COIN_MATCH_THRESHOLD = 0.88
COIN_ROW_TOLERANCE = 40


@dataclass(frozen=True)
class DetectedCard:
    """由金币图标检测并按行列归组后的商品卡片。"""

    row: int
    col: int
    center: tuple[int, int]


def load_coin_template(path: Path | None = None) -> Frame | None:
    """读取金币图标模板；资源缺失或不可读时返回 None。"""
    target = Path(path) if path is not None else COIN_TEMPLATE_PATH
    try:
        encoded = target.read_bytes()
    except OSError:
        return None
    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def detect_coin_centers(
    frame: Any,
    *,
    template: Frame | None = None,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
    threshold: float = COIN_MATCH_THRESHOLD,
) -> list[tuple[int, int]]:
    """在归一化截图中匹配金币图标，返回按从上到下、从左到右排序的中心点。

    ``horizontal_scale`` / ``vertical_scale`` 是当前视口的压缩比例；21:9 或
    16:10 画面会额外尝试对应方向的缩放模板，因此不需要写死屏幕比例。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return []
    image = frame
    if image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    coin = template if template is not None else load_coin_template()
    if coin is None or coin.size == 0:
        return []
    if coin.ndim == 2:
        coin = cv2.cvtColor(coin, cv2.COLOR_GRAY2BGR)
    elif coin.shape[2] == 4:
        coin = cv2.cvtColor(coin, cv2.COLOR_BGRA2BGR)

    # 只搜索商店右侧商品网格区域，忽略顶部标题栏和左侧背景中的图标。
    search_top = int(image.shape[0] * 0.2)
    search_left = int(image.shape[1] * 0.42)
    search = image[search_top:, search_left:, :]
    if search.size == 0:
        return []

    scales: list[tuple[float, float]] = [(1.0, 1.0)]
    h_scale = float(horizontal_scale)
    v_scale = float(vertical_scale)
    if 0 < h_scale < 1.0:
        scales.append((h_scale, 1.0))
    if 0 < v_scale < 1.0:
        scales.append((1.0, v_scale))
    if 0 < h_scale < 1.0 and 0 < v_scale < 1.0:
        scales.append((h_scale, v_scale))

    candidates: list[tuple[float, int, int, int, tuple[int, int, int, int]]] = []
    for sx, sy in scales:
        tw = max(4, int(round(coin.shape[1] * sx)))
        th = max(4, int(round(coin.shape[0] * sy)))
        if tw > search.shape[1] or th > search.shape[0]:
            continue
        scaled = cv2.resize(
            coin,
            (tw, th),
            interpolation=cv2.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv2.INTER_LINEAR,
        )
        result = cv2.matchTemplate(search, scaled, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(result >= threshold)
        radius = max(8, int(round(min(tw, th) * 0.5)))
        for y, x in zip(ys, xs):
            score = float(result[y, x])
            cx = int(round(float(x) + search_left + tw / 2.0))
            cy = int(round(float(y) + search_top + th / 2.0))
            box = (int(x) + search_left, int(y) + search_top, tw, th)
            candidates.append((score, cx, cy, radius, box))

    # 抑制同一金币在相邻像素/不同缩放下的重复峰值。
    accepted: list[tuple[int, int, int]] = []
    boxes = []
    scores = []
    for score, cx, cy, radius, box in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(
            (cx - ax) ** 2 + (cy - ay) ** 2 <= max(radius, ar) ** 2
            for ax, ay, ar in accepted
        ):
            continue
        accepted.append((cx, cy, radius))
        boxes.append(box)
        scores.append(score)
    video_annotations.publish_frame_boxes(frame, boxes, label=video_annotations.Label.COIN, scores=scores)
    return sorted(((cx, cy) for cx, cy, _ in accepted), key=lambda point: (point[1], point[0]))


def group_coin_cards(centers: Sequence[tuple[int, int]]) -> tuple[DetectedCard, ...]:
    """把金币中心点按行分组并生成从 0 开始的行列编号。"""
    if not centers:
        return ()
    ordered = sorted(((int(x), int(y)) for x, y in centers), key=lambda point: (point[1], point[0]))
    rows: list[list[tuple[int, int]]] = []
    for point in ordered:
        if not rows:
            rows.append([point])
            continue
        row_y = sum(item[1] for item in rows[-1]) / len(rows[-1])
        if abs(point[1] - row_y) <= COIN_ROW_TOLERANCE:
            rows[-1].append(point)
        else:
            rows.append([point])
    cards: list[DetectedCard] = []
    for row_index, row in enumerate(rows):
        row.sort(key=lambda point: point[0])
        for col_index, (x, y) in enumerate(row):
            cards.append(DetectedCard(row=row_index, col=col_index, center=(x, y)))
    return tuple(cards)
