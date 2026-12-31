"""格连商店顶部标签页标题 OCR 识别。

先用 OCR 在标题栏中定位并匹配目标标题文字，再返回可点击中心；
未识别到文字时不返回坐标，调用方不会盲点固定位置。

这是普通视觉辅助模块，不是通过 ``@agent_recognition`` 注册的识别器：
它由 ``ShopItemScanRunner`` 在 ``shop_probe`` 步骤中直接调用。
"""
from __future__ import annotations

import time
from typing import Any, Iterable

# 顶部标题栏区域（1280×720 参考坐标），覆盖四个标题文字。
TITLE_ROW_ROI: tuple[int, int, int, int] = (560, 70, 680, 60)

# 同一标题内字块的最大横向间隔（px），用于合并被 OCR 拆开的文字块。
# 该值需小于相邻标题之间的间距，避免把不同标题错误合并。
_TITLE_CHAR_GAP = 30


def _normalize_text(text: str) -> str:
    """去掉所有空白字符，避免 OCR 在汉字之间插入空格导致匹配失败。"""
    return "".join(str(text).split())


def title_groups(hits: Iterable[Any]) -> list[tuple[str, tuple[int, int, int, int]]]:
    """把 OCR 结果按同一行、横向相邻合并为标题组，返回 (文字, 联合框)。"""
    # 先收集并校验所有 OCR 命中；不完整或尺寸异常的框直接忽略。
    items: list[tuple[int, int, int, int, str]] = []
    for hit in hits:
        text = str(getattr(hit, "text", "") or "").strip()
        box = getattr(hit, "box", None)
        if not text or not box or len(box) < 4:
            continue
        try:
            x, y, w, h = (int(v) for v in box[:4])
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        items.append((x, y, w, h, text))
    # 按 x 再按 y 排序，便于从左到右把所有命中归入相邻簇。
    items.sort(key=lambda item: (item[0], item[1]))

    # 每个 cluster 保存 [x, y, w, h, texts]；后续不断合并相交/相邻的框。
    clusters: list[list[Any]] = []
    for x, y, w, h, text in items:
        placed = False
        for cluster in clusters:
            cx, cy, cw, ch, texts = cluster
            vertical_overlap = not (y + h <= cy or y >= cy + ch)
            gap = x - (cx + cw)
            # 只有垂直方向有重叠且水平间距不超过阈值，才视为同一个标题。
            if vertical_overlap and gap <= _TITLE_CHAR_GAP:
                nx = min(cx, x)
                ny = min(cy, y)
                nr = max(cx + cw, x + w)
                nb = max(cy + ch, y + h)
                cluster[0], cluster[1], cluster[2], cluster[3] = (
                    nx,
                    ny,
                    nr - nx,
                    nb - ny,
                )
                texts.append(text)
                placed = True
                break
        if not placed:
            clusters.append([x, y, w, h, [text]])

    # 把文本按加入顺序拼成标题；每组的联合框就是最终可点击区域。
    groups: list[tuple[str, tuple[int, int, int, int]]] = []
    for x, y, w, h, texts in clusters:
        groups.append(("".join(texts), (x, y, w, h)))
    return groups


def find_title_center(
    hits: Iterable[Any],
    name: str,
) -> tuple[int, int] | None:
    """从 OCR 命中中查找标题文字，返回匹配标题组的中心点。"""
    expected = _normalize_text(name)
    if not expected:
        return None
    for text, (x, y, w, h) in title_groups(hits):
        # 使用包含判断，兼容 OCR 把目标标题与其他文字粘在一起的情况。
        if expected in _normalize_text(text):
            return (x + w // 2, y + h // 2)
    return None


def recognize_shop_title(
    runtime: Any,
    name: str,
    *,
    timeout_s: float = 5.0,
    interval_s: float = 0.2,
) -> tuple[int, int] | None:
    """OCR 识别指定标题文字，识别到后返回其中心；超时返回 None。

    每次循环只识别标题栏 ROI；未命中时按 ``interval_s`` 可中断等待，
    直到超过 ``timeout_s`` 或任务停止。默认参数使单次标题识别最多等待 5 秒。
    """
    deadline = time.monotonic() + max(0.0, timeout_s)
    interval = max(0.05, interval_s)
    while True:
        # runtime.ocr 返回带 text/box 的命中列表；标题组逻辑会处理拆字。
        hits = runtime.ocr(roi=TITLE_ROW_ROI)
        center = find_title_center(hits, name)
        if center is not None:
            return center
        # timeout_s<=0 表示只尝试一次，不进入重试等待。
        if timeout_s <= 0 or time.monotonic() >= deadline:
            return None
        # 任务停止时及时退出，避免 shop_probe 结束前仍长时间等待标题。
        if bool(getattr(runtime, "stopped", False)):
            return None
        runtime.sleep(interval)
