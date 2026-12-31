"""林区木材核验。同一轮的全部通知、树位关联和当日动作预算分别记账。"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache

import cv2
import numpy as np

from obsyc.paths import app_root

from ..img_types import Frame
from . import OrchardError, Point, Tree


@dataclass
class Attempt:
    tree: Tree
    at: Point
    reserved: int = 0
    levels: tuple[int, ...] = ()
    direct: Counter[str] = field(default_factory=Counter)
    recovered: Counter[str] = field(default_factory=Counter)

    @property
    def hit(self) -> bool:
        # 读数跳回、孤立的数字和超过本轮次数的骤降都不足以证明命中。
        return (len(self.levels) >= 2
                and 0 < self.levels[0] - self.levels[-1] <= self.reserved
                and all(a >= b for a, b in zip(self.levels, self.levels[1:])))

    @property
    def confirmed(self) -> bool:
        return self.hit and bool(self.direct or self.recovered)

    @property
    def wood(self) -> int:
        return self.direct.total() + self.recovered.total()

    @property
    def observed_cost(self) -> int | None:
        """预留次数只是输入上限。体力栏消失或读数不可信时不推测实际命中次数。"""
        return self.levels[0] - self.levels[-1] if self.hit else None

    @property
    def status(self) -> str:
        if not self.hit:
            return "unconfirmed"
        if not self.confirmed:
            return "no_receipt"
        return "verified" if self.observed_cost == 3 else "partial"

    def snapshot(self) -> dict[str, object]:
        return {
            "name": self.tree.name,
            "center": [float(self.tree.center.x), float(self.tree.center.y)],
            "position": [float(self.at.x), float(self.at.y)],
            "side": self.tree.side,
            "reserved": self.reserved,
            "stamina": self.levels,
            "observed_cost": self.observed_cost,
            "status": self.status,
            "hit": self.hit,
            "confirmed": self.confirmed,
            "direct": dict(self.direct),
            "recovered": dict(self.recovered),
        }


class HarvestLog:
    def __init__(self) -> None:
        self.attempts: list[Attempt] = []
        self.total: Counter[str] = Counter()

    def begin(self, tree: Tree, at: Point) -> Attempt:
        if any(a.tree.name == tree.name or a.tree.center.distance(tree.center) < 12 for a in self.attempts):
            raise OrchardError("林区任务出现重复树位")
        attempt = Attempt(tree, at)
        self.attempts.append(attempt)
        return attempt

    def receive(self, items: Counter[str], attempt: Attempt | None = None, *, recovery: bool = False) -> None:
        """旧物和命中不明的拾取只进入总数，已经离开的目标不得接收后续通知。"""
        if attempt is not None and (not self.attempts or self.attempts[-1] is not attempt):
            raise OrchardError("拾取记录与当前树位不符")
        self.total.update(items)
        if attempt is not None and attempt.hit:
            (attempt.recovered if recovery else attempt.direct).update(items)

    @property
    def confirmed(self) -> dict[str, dict[str, int]]:
        return {a.tree.name: dict(a.direct + a.recovered) for a in self.attempts if a.confirmed}

    @property
    def attributed(self) -> Counter[str]:
        amounts: Counter[str] = Counter()
        for a in self.attempts:
            if a.confirmed:
                amounts.update(a.direct)
                amounts.update(a.recovered)
        return amounts

    def snapshot(self) -> dict[str, object]:
        return {
            "confirmed": self.confirmed,
            "unconfirmed": [a.tree.name for a in self.attempts if a.reserved and not a.confirmed],
            "total_wood": self.total.total(),
            "by_item": dict(self.total),
            "unassigned": dict(self.total - self.attributed),
            "attempts": [a.snapshot() for a in self.attempts],
        }


# 仅接受物价表中的木材条目。客户端语言和游戏内 OCR 语言相互独立。
WOOD_IDS = frozenset({30104, 30106, 30107, 30108, 30111, 30112, 30113, 30115})


@cache
def wood_names() -> frozenset[str]:
    catalog = app_root() / "resource" / "data" / "material_prices.json"
    items = json.loads(catalog.read_text(encoding="utf8"))["items"]
    names = frozenset(str(item["name"]) for item in items if item["id"] in WOOD_IDS and item["category"] == "material")
    if len(names) != len(WOOD_IDS):
        raise OrchardError("物价表中的木材条目不完整，无法核实收获")
    return names


def wood_rows(texts: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        match = re.fullmatch(r"([一-鿿]+)(?:[×xX*]([1-9][0-9]?))?", "".join(text.split()))
        if match and match[1] in wood_names():
            counts[match[1]] += int(match[2] or 1)
    return counts


def feed_text(frame: Frame, scale: float) -> Frame:
    """只保留通知栏两行文字。排除左侧物品图标和移动的场景。"""
    top, bottom = (round(360 + offset * scale) for offset in (26, 135))
    strip = cv2.cvtColor(frame[top:bottom, 38:178], cv2.COLOR_BGR2GRAY)
    return cv2.resize(strip, (140, 109), interpolation=cv2.INTER_AREA)


def receipt_row(box: tuple[int, int, int, int], scale: float) -> bool:
    x, y, _, h = box
    cy = (y + h / 2 - 360) / scale + 360
    return 48 <= x <= 88 and 10 <= h / scale <= 39 and min(abs(cy - 413), abs(cy - 464)) < 10


def read_receipt(frame: Frame, scale: float,
                 hits: Iterable[tuple[str, float, tuple[int, int, int, int]]]) -> tuple[Counter[str], Frame]:
    """仅跟踪确实出现木材的文字行，另一行即使有静止高光也不影响换页。"""
    counts: Counter[str] = Counter()
    active: set[int] = set()
    for text, score, box in hits:
        if score < .85 or not receipt_row(box, scale):
            continue
        items = wood_rows([text])
        if items:
            active.add(int(box[1] + box[3]/2 > 360 + 78*scale))
            counts.update(items)
    strip = feed_text(frame, scale)
    if active:
        if 0 not in active:
            strip[:51, :] = 0
        if 1 not in active:
            strip[51:, :] = 0
    return counts, strip


def _page_left(previous: Frame, current: Frame) -> bool:
    """文字已滑出左侧才允许同名物品再次计数。单次 OCR 漏读不代表换页。"""
    found = False
    for y in (27, 78):
        reference = previous[y-10:y+11, 33:75]
        if np.count_nonzero(reference > 170) < 50:
            continue
        found = True
        search = current[y-14:y+15, 29:79]
        score = cv2.minMaxLoc(cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED))[1]
        if score >= .52:
            return False
    return found


class Receipts:
    """先记录拾取前基线，只接受连续两帧稳定出现的新增木材。"""
    def __init__(self, baseline: Counter[str], strip: Frame) -> None:
        self.previous = baseline
        self.credited = baseline.copy()
        self.anchor = strip if baseline else None
        self.blank = 0

    def observe(self, rows: Counter[str], strip: Frame) -> Counter[str]:
        """返回本帧首次核实的增量。同一页短暂漏读不会重置已记数量。"""
        self.blank = 0 if rows else self.blank + 1
        if rows:
            self.anchor = strip
        elif self.anchor is not None and _page_left(self.anchor, strip):
            self.credited.clear()
            self.anchor = None
        stable = rows & self.previous
        added = stable - self.credited
        self.credited |= stable
        self.previous = rows
        return added

    def settled(self, elapsed: float) -> bool:
        """混合掉落的第三页可能在按 F 后约 3.9 秒才稳定，短暂失读时仍保留锚点。"""
        return elapsed >= 4.25 and self.blank >= 3 and self.anchor is None
