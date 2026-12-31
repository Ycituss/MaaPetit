"""格连商店商品名识别：从聚合站 F8 流程（`shop_ocr.rs`）移植的提取逻辑。

与 Rust 侧保持一致的识别策略：
1. 先在画面右侧商品网格区域检测黄色选中框；命中则只识别框内文字，
   并提取卡片上的商品名；
2. 未命中（或卡片提取失败）则回退到右侧「购买 / 试穿」提示区域，
   识别提示正上方的商品名。

噪声过滤、文本清理、行长/行距容差等规则逐项对齐 `shop_ocr.rs`。

本模块只处理截图/OCR 与文本提取，不直接发送鼠标或键盘输入；
调用方通过 ``ShopItemRecognition.method`` 判断命中的是卡片、回退还是异常分支。

当前自动识别复用与手动 F8 同源的 ``shop_ocr.rs`` 规则；为避免影响手动识别，
本 PR 暂不修改手动侧共享源码。公共物品/短名称规则及自动与手动行为一致性，建议与
「我的发布」自动/手动互通后续一起改造。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import string
from typing import Any, Iterable

import numpy as np

from obsyc.agent import video_annotations


@dataclass(frozen=True)
class ShopOcrBox:
    """单个 OCR 文本框（像素坐标，对应 1280×720 参考帧）。"""

    text: str
    x: int
    y: int
    w: int
    h: int


@dataclass
class ShopItemRecognition:
    """一次商品识别结果。`method` 记录命中的分支。"""

    item_name: str | None
    raw_texts: list[str]
    # 命中分支：yellow_card / fallback / no_frame / error。
    method: str


# 商品名前后常见的装饰性标点，清理时一并去掉。
_CLEAN_CHARS = "·•:：|[]【】()（）\"'"
# 商店/游戏 UI 固定文字，不能当作商品名。
_UI_WORDS = frozenset(
    {
        "背包",
        "星湾",
        "活动中心",
        "星海唤舟",
        "沐雪季",
        "取消",
        "确认",
        "返回",
        "对话",
        "显示鼠标",
        "关闭",
        "已售罄",
        "已拥有",
        "当前区域暂不可用",
        "备忘所需",
        "杂货小物",
        "缤纷园艺",
        "星球建设",
        "格连商店",
    }
)
_ASCII_BUTTONS = frozenset(
    {"TAB", "ESC", "ALT", "ENTER", "SHIFT", "CTRL", "SPACE", "F1", "F2", "F3"}
)


def _round_half_up(value: float) -> int:
    """对齐 Rust `f64::round()`（四舍五入，0.5 远离零）。"""
    return int(math.floor(value + 0.5))


def clean_item_text(raw: str) -> str:
    """去掉首尾空白与常见装饰标点。"""
    return raw.strip().strip(_CLEAN_CHARS).strip()


def is_anchor_button(text: str) -> bool:
    """判断文本是否属于购买/试穿/查看详情等交互按钮。"""
    t = text.strip()
    return (
        "购买" in t
        or "试穿" in t
        or "查看服装详情" in t
        or "查看家具详情" in t
        or "查看商品详情" in t
        or "查看详情" in t
        or t.lower() == "buy"
        or t.lower() == "try on"
    )


def is_noise_text(text: str) -> bool:
    """过滤过短/过长文本、按钮、HUD 数字与固定 UI 词。"""
    t = clean_item_text(text)
    if not t:
        return True
    char_len = len(t)
    if char_len > 15:
        return True
    if is_anchor_button(t):
        return True
    # 纯 ASCII 文本通常是快捷键、FPS/UID 等 HUD 信息或英文按钮。
    if all(
        c.isascii() and (c.isalnum() or c in string.punctuation or c.isspace())
        for c in t
    ):
        upper = t.upper()
        if char_len <= 4 or upper in _ASCII_BUTTONS:
            return True
        stripped = "".join(c for c in t if c not in ",. +-")
        if (
            (not stripped or stripped.isdigit())
            or any(marker in upper for marker in ("MS", "FPS", "UID", "CPU", "GPU"))
            or upper.endswith("%")
        ):
            return True
    return t in _UI_WORDS


def has_cjk(text: str) -> bool:
    """判断文本中是否包含常用中日韩统一表意文字。"""
    return any("\u4e00" <= c <= "\u9fff" for c in text)


def extract_shop_item_name(boxes: Iterable[ShopOcrBox]) -> str | None:
    """从右侧提示区 OCR 框提取「购买 / 试穿」提示正上方的商品名。"""
    boxes = list(boxes)
    if not boxes:
        return None

    # 优先找「购买」/buy 锚点；没有时退而求其次找任意试穿/查看详情锚点。
    # 多个锚点同时出现时取最靠上的一个，作为商品名的垂直参照。
    anchors = [b for b in boxes if "购买" in b.text or b.text.lower() == "buy"]
    anchor = min(anchors, key=lambda b: b.y) if anchors else None
    if anchor is None:
        fallback_anchors = [b for b in boxes if is_anchor_button(b.text)]
        anchor = min(fallback_anchors, key=lambda b: b.y) if fallback_anchors else None

    if anchor is not None:
        # 商品名应位于锚点上方有限距离内，并在其左右一定水平范围内。
        # 这些常量与 Rust 实现一一对应，避免因 UI 缩放产生不同结果。
        max_gap = max(90, min(200, anchor.h * 5))
        min_x = anchor.x - 140
        max_x = anchor.x + anchor.w + 180

        above = [
            b
            for b in boxes
            if not is_noise_text(b.text)
            and (b.y + b.h) <= anchor.y + 18
            and (anchor.y - (b.y + b.h)) <= max_gap
            and (b.x + b.w) >= min_x
            and b.x <= max_x
        ]

        if above:
            # 自上而下找离锚点最近的一行，再收集同一行的 OCR 片段并拼接。
            above.sort(key=lambda b: -(b.y + b.h))
            target_y = above[0].y
            line_tol = max(above[0].h // 2, 14)
            same_line = [b for b in above if abs(b.y - target_y) <= line_tol]
            same_line.sort(key=lambda b: b.x)
            joined = "".join(
                clean_item_text(b.text)
                for b in same_line
                if clean_item_text(b.text)
            )
            cleaned = clean_item_text(joined)
            if cleaned and len(cleaned) <= 15 and not is_noise_text(cleaned):
                return cleaned

    # 没有锚点时，退回到画面中部 y=360 附近最近的中文候选。
    candidates = []
    for b in boxes:
        cleaned = clean_item_text(b.text)
        if (
            cleaned
            and not is_noise_text(cleaned)
            and has_cjk(cleaned)
            and len(cleaned) >= 2
        ):
            candidates.append((b, cleaned))
    if not candidates:
        return None
    _, text = min(candidates, key=lambda pair: abs(pair[0].y - 360))
    return text


def extract_selected_card_item_name(boxes: Iterable[ShopOcrBox]) -> str | None:
    """从黄色选中卡片框内的 OCR 框提取商品名。"""
    candidates = []
    for b in boxes:
        cleaned = clean_item_text(b.text)
        if cleaned and not is_noise_text(cleaned) and has_cjk(cleaned):
            candidates.append(b)
    if not candidates:
        return None
    # 与 shop_ocr.rs 一致，取卡片内最下方的一行作为商品名候选。
    candidates.sort(key=lambda b: -(b.y + b.h))
    target_y = candidates[0].y
    line_tol = max(candidates[0].h // 2, 12)
    same_line = [b for b in candidates if abs(b.y - target_y) <= line_tol]
    same_line.sort(key=lambda b: b.x)
    joined = "".join(
        clean_item_text(b.text) for b in same_line if clean_item_text(b.text)
    )
    cleaned = clean_item_text(joined)
    if cleaned and len(cleaned) <= 15 and not is_noise_text(cleaned):
        return cleaned
    return None


def detect_yellow_selection_box(frame: Any) -> tuple[int, int, int, int] | None:
    """检测右侧商品网格的亮黄色选中边框，返回参考帧像素 `(x, y, w, h)`。"""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] not in (3, 4):
        return None
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return None

    x0 = _round_half_up(width * 0.42)
    y0 = _round_half_up(height * 0.14)
    x1 = min(width, _round_half_up(width * 0.99))
    y1 = min(height, _round_half_up(height * 0.98))
    if x1 <= x0 or y1 <= y0:
        return None

    # 只保留商品网格区域；BGR 通道转 int32，避免差值下溢。
    roi = frame[y0:y1, x0:x1, :3].astype(np.int32)
    b = roi[:, :, 0]
    g = roi[:, :, 1]
    r = roi[:, :, 2]
    mask = (
        (r >= 210)
        & (g >= 170)
        & (b <= 115)
        & ((r - b) >= 105)
        & ((g - b) >= 65)
    )
    # 通过行/列方向的黄色像素数定位边框：长边需要满足最小长度才算选中框。
    row_counts = mask.sum(axis=1)
    col_counts = mask.sum(axis=0)

    min_row = _round_half_up(width * 0.08)
    min_col = _round_half_up(height * 0.14)
    rows = np.flatnonzero(row_counts >= min_row)
    if rows.size == 0:
        return None
    cols = np.flatnonzero(col_counts >= min_col)
    if cols.size == 0:
        return None

    first_y, last_y = int(rows[0]), int(rows[-1])
    first_x, last_x = int(cols[0]), int(cols[-1])
    bx = x0 + first_x
    by = y0 + first_y
    bw = last_x - first_x + 1
    bh = last_y - first_y + 1

    # 选中卡片有固定尺寸范围；不满足范围的黄色噪声/按钮背景直接丢弃。
    min_w = _round_half_up(width * 0.08)
    max_w = _round_half_up(width * 0.30)
    min_h = _round_half_up(height * 0.15)
    max_h = _round_half_up(height * 0.45)
    if bw < min_w or bw > max_w or bh < min_h or bh > max_h:
        return None
    return (bx, by, bw, bh)


def _boxes_from_hits(hits: Iterable[Any]) -> list[ShopOcrBox]:
    """把 runtime.ocr 返回的命中对象转换成统一的 ShopOcrBox 列表。"""
    boxes: list[ShopOcrBox] = []
    for hit in hits:
        text = str(getattr(hit, "text", "") or "").strip()
        if not text:
            continue
        box = getattr(hit, "box", None)
        if not box or len(box) < 4:
            continue
        try:
            x, y, w, h = (int(v) for v in box[:4])
        except (TypeError, ValueError):
            continue
        boxes.append(ShopOcrBox(text, x, y, w, h))
    return boxes


def recognize_shop_item(runtime: Any, frame: Any = None) -> ShopItemRecognition:
    """按 `shop_ocr.rs` 的流程识别当前画面中的格连商店商品名。"""
    image = runtime.capture() if frame is None else frame
    if (
        image is None
        or getattr(image, "ndim", 0) != 3
        or getattr(image, "size", 0) == 0
    ):
        return ShopItemRecognition(None, [], "no_frame")

    height, width = image.shape[:2]

    # 分支 1：优先识别黄色选中卡片。
    yellow = detect_yellow_selection_box(image)
    if yellow is not None:
        if (height, width) == (720, 1280):
            video_annotations.publish("selection", (yellow,))
        hits = runtime.ocr(roi=yellow, frame=image, anchor="world")
        boxes = _boxes_from_hits(hits)
        name = extract_selected_card_item_name(boxes)
        if name:
            return ShopItemRecognition(name, [b.text for b in boxes], "yellow_card")

    # 分支 2：没有黄色选中卡片时，回退到世界场景右侧提示区。
    # ROI 与 Rust 侧一致：右侧 52% 宽度、从 25% 高度开始、覆盖 62% 高度。
    roi_x = _round_half_up(width * 0.48)
    roi_y = _round_half_up(height * 0.25)
    roi_w = max(1, width - roi_x)
    roi_h = max(1, min(_round_half_up(height * 0.62), height - roi_y))
    hits = runtime.ocr(roi=(roi_x, roi_y, roi_w, roi_h), frame=image, anchor="world")
    boxes = _boxes_from_hits(hits)
    name = extract_shop_item_name(boxes)
    return ShopItemRecognition(name, [b.text for b in boxes], "fallback")
