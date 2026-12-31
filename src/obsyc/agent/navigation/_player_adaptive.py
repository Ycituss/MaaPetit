"""零硬编码自适应玩家定位与四向离屏名字小箭头（`◀/▶/▲/▼`）检测辅助模块。

支持任意玩家的中文/英文/数字/日韩/混合昵称，严禁硬编码任何特定玩家名：
1. 固定 UI 停用词与非地图边栏 ROI 过滤；
2. 白字黑边浮动名字标签视觉校验（高对比亮字 + 紧邻深描边，排除普通地景 OCR 误读）；
3. 视口四边离屏指示器检测（支持 OCR 联合与纯视觉无 OCR 双模式），由小三角相对名字质心的偏移
   直接输出归一化单位指向向量 `(dir_x, dir_y)`；
4. 在屏三级定位：大橙三角（`area >= 35`，精确 `yaw_deg`）→ 缩远微型亮橙点（`6 <= area < 35`，
   用 `小人中心 -> 橙点中心` 估粗 `yaw_deg`）→ 仅名字标签+下方 3D 小人兜底（`yaw_deg=None`）。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from types import SimpleNamespace
from typing import Any
import unicodedata

import cv2
import numpy as np

from obsyc.agent.game_view import (
    clamp_hs, desquash_frame, natural_roi, ocr_roi, squash_box, squash_xy, unsquash_x,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped
from .models import GameWindowClosed

# 固定地图 UI 停用词（全小写用于匹配；绝不包含任何玩家昵称）。
UI_NAME_STOPWORDS: tuple[str, ...] = (
    "区域负荷显示", "区域负荷", "区域", "负荷", "地图", "返回", "友邻", "设施", "房屋",
    "取消追踪", "追踪", "跟踪", "传送", "uid", "npc", "缩放", "图例", "标记", "筛选",
)

# 1280×720 全画幅下 `M` 地图主视口（放行南滩 y=470..569 与左下 x<54 离屏 ◀，底部头像栏 y>=570 在外）。
ADAPTIVE_VIEWPORT_1280: tuple[int, int, int, int] = (0, 8, 1280, 562)
FIXED_UI_EXCLUSIONS_1280: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 210, 84),     # 左上星球名
    (930, 16, 250, 60),  # 右上区域负荷开关（y<=53 含余量，放行 y≈80 顶边离屏名）
    (1180, 16, 100, 84), # 右上关闭 X 按钮
    (8, 172, 84, 300),   # 左侧缩放条 +/-（保留 y<172 与 y>472 通道）
    (54, 504, 426, 66),  # 左下友邻/设施/房屋胶囊（留空 x<54 放行 ◀）
)
# 与 `FIXED_UI_EXCLUSIONS_1280` 一一对应的超宽屏锚点：左上/左缩放/左下贴左屏边，
# 右上两项贴右屏边；用于把排除区映射到去压缩后的自然比例帧。
_FIXED_UI_EXCLUSION_ANCHORS: tuple[str, ...] = ("left", "right", "right", "left", "left")


def fixed_ui_exclusions_natural(
    horizontal_scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], ...]:
    """把 1280×720 固定 UI 排除区映射到去压缩后的自然比例帧（1px = 1 参考像素）。"""
    hs = clamp_hs(horizontal_scale)
    return tuple(
        natural_roi(roi, hs, anchor=anchor)
        for roi, anchor in zip(FIXED_UI_EXCLUSIONS_1280, _FIXED_UI_EXCLUSION_ANCHORS)
    )


def _wrap_ocr_natural(
    ocr_fn: Callable[..., Any], squeezed_frame: Frame, hs: float,
) -> Callable[..., Any]:
    """把自然比例帧的 OCR 请求转成压缩帧 ROI 调底层 OCR，再把结果框换回自然比例坐标。"""

    def _map_hits(raw: Any) -> Any:
        if raw is None or isinstance(raw, str):
            return raw
        out: list[Any] = []
        for item in raw:
            box = getattr(item, "box", None)
            if isinstance(box, (tuple, list)) and len(box) == 4:
                bx, by, bw, bh = (int(round(float(v))) for v in box)
                box = (int(round(bx / hs)), by, max(1, int(round(bw / hs))), bh)
            out.append(SimpleNamespace(
                text=getattr(item, "text", ""), box=box, score=getattr(item, "score", 1.0),
            ))
        return out

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        roi = kwargs.pop("roi", None)
        kwargs.pop("frame", None)
        # 外层 ROI 已经是压缩帧坐标；必须 world 锚，避免 Runtime.ocr 默认 auto 再次偏移并扩框。
        kwargs.pop("anchor", None)
        if roi is not None:
            rx, ry, rw, rh = (int(v) for v in roi)
            x0 = int(round(rx * hs))
            x1 = max(x0 + 1, int(round((rx + rw) * hs)))
            raw = ocr_roi(
                ocr_fn, roi=(x0, ry, max(1, x1 - x0), rh),
                frame=squeezed_frame, anchor="world", **kwargs,
            )
            return _map_hits(raw)
        if kwargs or not args:
            return _map_hits(ocr_fn(frame=squeezed_frame, **kwargs))
        return ocr_fn(*args)

    return _wrapped


def _squash_offscreen(item: OffscreenNameIndicator, hs: float) -> OffscreenNameIndicator:
    return replace(item, bbox=squash_box(item.bbox, hs), arrow_bbox=squash_box(item.arrow_bbox, hs))


def _squash_candidate(item: AdaptivePlayerCandidate, hs: float) -> AdaptivePlayerCandidate:
    return replace(
        item,
        foot_xy=squash_xy(item.foot_xy, hs),
        arrow_xy=squash_xy(item.arrow_xy, hs),
        name_bbox=None if item.name_bbox is None else squash_box(item.name_bbox, hs),
    )


def _squash_adaptive_result(res: AdaptivePlayerResult, hs: float) -> AdaptivePlayerResult:
    if hs >= 0.999:
        return res
    return replace(
        res,
        foot_xy=squash_xy(res.foot_xy, hs),
        arrow_xy=squash_xy(res.arrow_xy, hs),
        offscreen_indicators=tuple(_squash_offscreen(o, hs) for o in res.offscreen_indicators),
        candidates=tuple(_squash_candidate(c, hs) for c in res.candidates),
    )


@dataclass(frozen=True)
class OffscreenNameIndicator:
    """视口边缘离屏玩家名字标签 + 指向小三角检测结果（输入图像原生像素坐标）。"""

    name: str
    bbox: tuple[int, int, int, int]  # (x, y, w, h) 名字或整体标签框
    arrow_bbox: tuple[int, int, int, int]  # (x, y, w, h) 白色小三角框
    dir_xy: tuple[float, float]  # 归一化单位指向向量：东(+1,0) 西(-1,0) 北(0,-1) 南(0,+1)
    side: str  # "east" | "west" | "north" | "south" | "corner"
    score: float
    from_ocr: bool = False


@dataclass(frozen=True)
class AdaptivePlayerCandidate:
    """单名在屏玩家候选定位结果（用于好友岛多人同屏位移消歧）。"""

    foot_xy: tuple[float, float]
    arrow_xy: tuple[float, float] | None
    yaw_deg: float | None
    score: float
    source: str  # "arrow" | "micro_orange" | "name_only"
    name: str = ""
    name_bbox: tuple[int, int, int, int] | None = None
    has_character_blob: bool = False
    area: float = 0.0


@dataclass(frozen=True)
class AdaptivePlayerResult:
    """`locate_player_adaptive` 的统一结构化返回。"""

    found: bool
    offscreen: bool = False
    foot_xy: tuple[float, float] | None = None
    arrow_xy: tuple[float, float] | None = None
    yaw_deg: float | None = None
    score: float = 0.0
    source: str = "none"  # "arrow" | "micro_orange" | "name_only" | "offscreen" | "none"
    discovered_name: str = ""
    offscreen_dir_xy: tuple[float, float] | None = None
    offscreen_indicators: tuple[OffscreenNameIndicator, ...] = ()
    ambiguous: bool = False
    candidates: tuple[AdaptivePlayerCandidate, ...] = ()


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _strip_edge_arrows(text: str) -> str:
    return "".join(ch for ch in text if ch not in "◀▶▲▼◁▷△▽←→↑↓<>")


def clean_player_name_token(
    raw: str | None,
    *,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
) -> str:
    """通用玩家昵称清洗：去空白与纯标点/下划线，拒纯数字、单字符噪声、星球名与固定 UI 词。"""
    no_ws = "".join(_strip_edge_arrows(str(raw or "")).split())
    if not no_ws:
        return ""
    stripped = "".join(
        ch for ch in no_ws
        if ch != "_" and unicodedata.category(ch)[0] not in ("P", "S", "C", "Z")
    )
    if not stripped or stripped.isdigit():
        return ""
    low = stripped.lower()
    if any(sw in low for sw in UI_NAME_STOPWORDS):
        return ""
    if planet_name:
        p_norm = "".join(
            ch for ch in str(planet_name).split()
            if ch
        ).lower()
        p_clean = "".join(
            ch for ch in p_norm if ch != "_" and unicodedata.category(ch)[0] not in ("P", "S", "C", "Z")
        )
        if p_clean and p_clean not in ("home", "island") and (low == p_clean or (len(low) >= 2 and low in p_clean)):
            return ""
    for ex in exclude_names:
        e_low = "".join(str(ex or "").split()).lower()
        if e_low and low == e_low:
            return ""
    if any(_is_cjk_char(ch) for ch in stripped):
        return stripped[:16]
    return stripped[:16] if sum(1 for ch in stripped if ch.isalnum()) >= 2 else ""


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    if abs(len(a) - len(b)) > 2:
        return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr: list[int] = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def fuzzy_name_similarity(observed: str, target: str) -> float:
    """昵称模糊相似度：精确 `1.0`、长度 `>=2` 且编辑距离 `1` 为 `0.86`、子串包含 `<=0.82`。"""
    o = "".join(str(observed or "").split()).lower()
    t = "".join(str(target or "").split()).lower()
    if not o or not t:
        return 0.0
    if o == t:
        return 1.0
    if min(len(o), len(t)) >= 2 and _edit_distance(o, t) == 1:
        return 0.86
    if t in o or o in t:
        return 0.82 * (min(len(o), len(t)) / float(max(len(o), len(t))))
    common = sum(1 for ch in set(t) if ch in o)
    return 0.55 * (common / float(max(len(o), len(t))))


def _is_full_16_9_frame(
    w: int, h: int, apply_ui_mask: bool | None, horizontal_scale: float = 1.0,
) -> bool:
    if apply_ui_mask is not None:
        return bool(apply_ui_mask)
    hs = clamp_hs(horizontal_scale)
    ref_w = w * hs
    return ref_w >= 960 and h >= 540 and abs((ref_w / float(max(1, h))) - (1280.0 / 720.0)) < 0.4


def _viewport_bounds(w: int, h: int, is_full: bool) -> tuple[int, int, int, int]:
    if not is_full:
        return (0, 0, w, h)
    rx, ry, rw, rh = ADAPTIVE_VIEWPORT_1280
    x0 = max(0, min(w - 1, int(round(rx * w / 1280.0))))
    y0 = max(0, min(h - 1, int(round(ry * h / 720.0))))
    x1 = max(x0 + 1, min(w, int(round((rx + rw) * w / 1280.0))))
    y1 = max(y0 + 1, min(h, int(round((ry + rh) * h / 720.0))))
    return (x0, y0, x1, y1)


def _in_fixed_ui_zone(
    cx: float, cy: float, w: int, h: int, is_full: bool, horizontal_scale: float = 1.0,
) -> bool:
    if not is_full:
        return False
    hs = clamp_hs(horizontal_scale)
    nat_ref_w = 1280.0 / hs
    nx = cx * (nat_ref_w / float(max(1, w)))
    ny = cy * (720.0 / float(max(1, h)))
    if ny < 8.0 or ny >= 570.0:
        return True
    return any(
        rx <= nx < (rx + rw) and ry <= ny < (ry + rh)
        for rx, ry, rw, rh in fixed_ui_exclusions_natural(hs)
    )


def _unit_vec(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return (0.0, 0.0)
    return (round(dx / n, 4), round(dy / n, 4))


def _is_floating_name_badge(hsv: Frame, lab: Frame, box: tuple[int, int, int, int]) -> tuple[bool, float]:
    """验证文字框是否具有「白字（`S<=55, V>=200`）+ 紧邻深色描边（`L<=142`）」浮动标签特征。"""
    h, w = hsv.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, x - 3), max(0, y - 3)
    x1, y1 = min(w, x + bw + 3), min(h, y + bh + 3)
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return (False, 0.0)
    sh, sl = hsv[y0:y1, x0:x1], lab[y0:y1, x0:x1]
    white = ((sh[:, :, 1] <= 62) & (sh[:, :, 2] >= 172)).astype(np.uint8)
    w_cnt = int(np.count_nonzero(white))
    area = float((x1 - x0) * (y1 - y0))
    w_ratio = w_cnt / max(1.0, area)
    if w_cnt < 6 or not (0.012 <= w_ratio <= 0.68):
        return (False, 0.0)
    ring = (cv2.dilate(white, np.ones((5, 5), dtype=np.uint8)) > 0) & (white == 0)
    if not np.any(ring):
        return (False, 0.0)
    dark_ratio = float(np.mean(sl[:, :, 0][ring] <= 142))
    if dark_ratio < 0.14:
        return (False, 0.0)
    return (True, min(1.0, dark_ratio * 1.4))


def _find_edge_arrow_near_box(
    hsv: Frame,
    lab: Frame,
    box: tuple[int, int, int, int],
    vp: tuple[int, int, int, int],
    scale: float,
) -> tuple[tuple[int, int, int, int], tuple[float, float], str, float] | None:
    """在名字框紧邻的左/右/上/下外侧窗口中检测白色高对比小三角脉冲（`◀/▶/▲/▼`）。"""
    vx0, vy0, vx1, vy1 = vp
    h, w = hsv.shape[:2]
    bx, by, bw, bh = box
    bcx, bcy = bx + bw * 0.5, by + bh * 0.5
    edge_band_x = max(80.0, (vx1 - vx0) * 0.105)
    edge_band_y = max(56.0, (vy1 - vy0) * 0.16)
    area_lo = max(6, int(round(6 * scale * scale)))
    area_hi = max(65, int(round(70 * scale * scale)))
    pad_h = max(14, int(round(20 * scale)))
    pad_v = max(22, int(round(30 * scale)))

    # (side, search_rect, dir_xy, expect_vertical_arrow)
    probes: list[tuple[str, tuple[int, int, int, int], tuple[float, float], bool]] = []
    if (vx1 - (bx + bw)) <= edge_band_x:
        probes.append(("east", (bx + bw - 1, by - 4, min(w, bx + bw + pad_h + 6), min(h, by + bh + 4)), (1.0, 0.0), True))
    if (bx - vx0) <= edge_band_x:
        probes.append(("west", (max(0, bx - pad_h - 6), by - 4, bx + 1, min(h, by + bh + 4)), (-1.0, 0.0), True))
    if (by - vy0) <= edge_band_y:
        # 顶边截止到 by+1 避免与名字顶行白字粘连，向上覆盖实机 ▲=[610,69,9,8]（by=81）。
        probes.append(("north", (bx - 4, max(0, by - pad_v), min(w, bx + bw + 4), min(h, by + 1)), (0.0, -1.0), False))
    if (vy1 - (by + bh)) <= edge_band_y:
        probes.append(("south", (bx - 4, max(0, by + bh - 1), min(w, bx + bw + 4), min(h, by + bh + pad_v)), (0.0, 1.0), False))

    found: list[tuple[float, str, tuple[int, int, int, int], tuple[float, float]]] = []
    for side, (sx0, sy0, sx1, sy1), default_dir, vert_shape in probes:
        rx0, ry0, rx1, ry1 = max(0, int(sx0)), max(0, int(sy0)), min(w, int(sx1)), min(h, int(sy1))
        if (rx1 - rx0) < 3 or (ry1 - ry0) < 3:
            continue
        sh, sl = hsv[ry0:ry1, rx0:rx1], lab[ry0:ry1, rx0:rx1]
        mw = ((sh[:, :, 1] <= 58) & (sh[:, :, 2] >= 198)).astype(np.uint8)
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(mw, connectivity=8)
        for k in range(1, n_cc):
            kx, ky, kw, kh, ka = (int(st[k, c]) for c in range(5))
            if not (area_lo <= ka <= area_hi) or max(kw, kh) > max(14, int(round(16 * scale))) or min(kw, kh) < 2:
                continue
            fill = ka / float(max(1, kw * kh))
            if fill < 0.30 or (vert_shape and kw > kh + 2) or ((not vert_shape) and kh > kw + 2):
                continue
            gx, gy = rx0 + kx, ry0 + ky
            px0, py0, px1, py1 = max(0, gx - 3), max(0, gy - 3), min(w, gx + kw + 3), min(h, gy + kh + 3)
            c_sub = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
            c_sub[gy - py0 : gy - py0 + kh, gx - px0 : gx - px0 + kw] = (lbl[ky : ky + kh, kx : kx + kw] == k).astype(np.uint8)
            ring = (cv2.dilate(c_sub, np.ones((7, 7), dtype=np.uint8)) > 0) & (c_sub == 0)
            dark_r = float(np.mean(lab[py0:py1, px0:px1, 0][ring] <= 145)) if np.any(ring) else 0.0
            if dark_r < 0.26:
                continue
            acx, acy = gx + kw * 0.5, gy + kh * 0.5
            # 优先使用精确正交边方向，仅在多边同时命中时合成斜向单位向量。
            sc = dark_r * (0.6 + 0.4 * fill) * min(1.5, ka / 16.0)
            if (acx - bcx) * default_dir[0] + (acy - bcy) * default_dir[1] >= 0.0:
                found.append((sc, side, (gx, gy, kw, kh), default_dir))

    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    # 若同时命中一个水平边与一个垂直边（角落），合成归一化对角向量。
    sides_seen: dict[str, tuple[float, tuple[int, int, int, int], tuple[float, float]]] = {}
    for sc, side, abb, dxy in found:
        if side not in sides_seen:
            sides_seen[side] = (sc, abb, dxy)
    dx = sum(v[2][0] for v in sides_seen.values())
    dy = sum(v[2][1] for v in sides_seen.values())
    if len(sides_seen) >= 2 and abs(dx) > 0.1 and abs(dy) > 0.1:
        top = found[0]
        return (top[2], _unit_vec(dx, dy), "corner", round(top[0], 3))
    sc0, side0, abb0, dxy0 = found[0]
    return (abb0, dxy0, side0, round(sc0, 3))


def _scan_visual_offscreen_indicators(
    hsv: Frame,
    lab: Frame,
    vp: tuple[int, int, int, int],
    scale: float,
    is_full: bool,
    horizontal_scale: float = 1.0,
) -> list[OffscreenNameIndicator]:
    """纯视觉无 OCR 扫描四边离屏白色小三角 + 紧邻内侧白字黑边名字字条（防 OCR 漏读边缘小字）。"""
    h, w = hsv.shape[:2]
    vx0, vy0, vx1, vy1 = vp
    band_x = max(144, int(round((vx1 - vx0) * 0.13))) if is_full else max(92, int(round((vx1 - vx0) * 0.095)))
    # 全画幅 1280x720 扩展至 (0,8,1280,562) 后，仍覆盖实机顶边停靠线 (y≈69..94) 与南侧友邻上方/底边带；裁切瓦片保持 14px 防误报。
    band_y_north = max(28, int(round(90 * scale))) if is_full else max(14, int(round(14 * scale)))
    band_y_south = max(48, int(round(112 * scale))) if is_full else max(14, int(round(14 * scale)))
    area_lo = max(6, int(round(8 * scale * scale)))
    area_hi = max(60, int(round(62 * scale * scale)))

    mw = ((hsv[:, :, 1] <= 58) & (hsv[:, :, 2] >= 176)).astype(np.uint8)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(mw, connectivity=8)
    out: list[OffscreenNameIndicator] = []
    text_w = max(46, int(round(56 * scale)))
    text_h = max(16, int(round(20 * scale)))

    for k in range(1, n_cc):
        x, y, bw, bh, area = (int(st[k, c]) for c in range(5))
        if not (area_lo <= area <= area_hi) or min(bw, bh) < 3 or max(bw, bh) > max(12, int(round(13 * scale))):
            continue
        if x < vx0 or y < vy0 or (x + bw) > vx1 or (y + bh) > vy1:
            continue
        acx, acy = x + bw * 0.5, y + bh * 0.5
        if _in_fixed_ui_zone(acx, acy, w, h, is_full, horizontal_scale):
            continue
        fill = area / float(max(1, bw * bh))
        if not (0.45 <= fill <= 0.85):
            continue

        # 确定所属边缘及对应内侧名字框 / 外侧净空框。
        side_cfg: list[tuple[str, tuple[float, float], tuple[int, int, int, int], tuple[int, int, int, int] | None]] = []
        if (vx1 - (x + bw)) <= band_x and bh >= bw + 1:
            inner = (max(vx0, x - text_w), max(vy0, y - 10), max(vx0 + 1, x - 2), min(vy1, y + bh + 10))
            outer = (x + bw + 3, max(vy0, y - 4), min(vx1, x + bw + 18), min(vy1, y + bh + 4))
            side_cfg.append(("east", (1.0, 0.0), inner, outer))
        elif (x - vx0) <= band_x and bh >= bw + 1:
            inner = (min(vx1 - 1, x + bw + 2), max(vy0, y - 10), min(vx1, x + bw + text_w), min(vy1, y + bh + 10))
            outer = (max(vx0, x - 18), max(vy0, y - 4), x - 3, min(vy1, y + bh + 4))
            side_cfg.append(("west", (-1.0, 0.0), inner, outer))
        if (y - vy0) <= band_y_north and bw >= bh + 1:
            inner = (max(vx0, x - 24), min(vy1 - 1, y + bh + 6), min(vx1, x + bw + 24), min(vy1, y + bh + text_h + 18))
            outer = (max(vx0, x - 10), max(vy0, y - 10), min(vx1, x + bw + 10), y - 2) if (y - vy0) >= 4 else None
            side_cfg.append(("north", (0.0, -1.0), inner, outer))
        elif (vy1 - (y + bh)) <= band_y_south and bw >= bh + 1:
            inner = (max(vx0, x - 24), max(vy0, y - text_h - 18), min(vx1, x + bw + 24), max(vy0 + 1, y - 6))
            outer = (max(vx0, x - 10), y + bh + 2, min(vx1, x + bw + 10), min(vy1, y + bh + 10)) if (vy1 - (y + bh)) >= 4 else None
            side_cfg.append(("south", (0.0, 1.0), inner, outer))
        if not side_cfg:
            continue

        px0, py0, px1, py1 = max(0, x - 3), max(0, y - 3), min(w, x + bw + 3), min(h, y + bh + 3)
        c_sub = (lbl[py0:py1, px0:px1] == k).astype(np.uint8)
        ring = (cv2.dilate(c_sub, np.ones((7, 7), dtype=np.uint8)) > 0) & (c_sub == 0)
        dark_r = float(np.mean(lab[py0:py1, px0:px1, 0][ring] <= 145)) if np.any(ring) else 0.0
        if dark_r < 0.62:
            continue

        for side, dxy, (ix0, iy0, ix1, iy1), outer in side_cfg:
            if (ix1 - ix0) < 12 or (iy1 - iy0) < 10:
                continue
            if outer is not None:
                ox0, oy0, ox1, oy1 = outer
                if (ox1 - ox0) >= 4 and (oy1 - oy0) >= 4:
                    out_d = cv2.dilate((lab[oy0:oy1, ox0:ox1, 0] <= 145).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
                    if float(np.mean((mw[oy0:oy1, ox0:ox1] > 0) & out_d)) > 0.25:
                        continue
            # 验证内侧存在紧邻深色描边的白字名字笔画（屏蔽周围纯白高光雪地干扰）。
            in_h, in_l = hsv[iy0:iy1, ix0:ix1], lab[iy0:iy1, ix0:ix1]
            in_dark = (in_l[:, :, 0] <= 145).astype(np.uint8)
            in_dark_near = cv2.dilate(in_dark, np.ones((5, 5), dtype=np.uint8)) > 0
            iw = (((in_h[:, :, 1] <= 55) & (in_h[:, :, 2] >= 200)) & in_dark_near).astype(np.uint8)
            iw_cnt = int(np.count_nonzero(iw))
            iw_ratio = iw_cnt / float(max(1, iw.size))
            if iw_cnt < 14 or iw_ratio > 0.48:
                continue
            i_ring = (cv2.dilate(iw, np.ones((5, 5), dtype=np.uint8)) > 0) & (iw == 0)
            i_dark = float(np.mean(in_l[:, :, 0][i_ring] <= 145)) if np.any(i_ring) else 0.0
            if i_dark < 0.36:
                continue
            ys_w, xs_w = np.nonzero(iw)
            nb = (ix0 + int(xs_w.min()), iy0 + int(ys_w.min()), int(xs_w.max() - xs_w.min()) + 1, int(ys_w.max() - ys_w.min()) + 1)
            sc = round(dark_r * 0.6 + i_dark * 0.4, 3)
            out.append(OffscreenNameIndicator("", nb, (x, y, bw, bh), dxy, side, sc, from_ocr=False))
            break

    out.sort(key=lambda item: item.score, reverse=True)
    return out


def _extract_ocr_boxes(
    ocr_fn: Callable[..., Any] | None,
    frame: Frame,
    vp: tuple[int, int, int, int],
    *,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
    min_score: float = 0.50,
) -> list[tuple[str, tuple[int, int, int, int], float]]:
    if not callable(ocr_fn):
        return []
    vx0, vy0, vx1, vy1 = vp
    roi = (vx0, vy0, vx1 - vx0, vy1 - vy0)
    try:
        raw = ocr_fn(roi=roi, frame=frame) or ()
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return []
    if isinstance(raw, str):
        return []
    items: list[tuple[str, tuple[int, int, int, int], float]] = []
    fh, fw = frame.shape[:2]
    for hit in raw:
        sc = getattr(hit, "score", None)
        if isinstance(sc, (int, float)) and not isinstance(sc, bool) and float(sc) < min_score:
            continue
        box = getattr(hit, "box", None)
        if not (isinstance(box, (tuple, list)) and len(box) == 4):
            continue
        bx, by, bw, bh = (int(round(float(v))) for v in box)
        if bw < 6 or bh < 6 or bw > int(fw * 0.35) or bh > int(fh * 0.16):
            continue
        txt = clean_player_name_token(
            str(getattr(hit, "text", "") or ""), planet_name=planet_name, exclude_names=exclude_names,
        )
        if not txt:
            continue
        bx = max(0, min(fw - 1, bx))
        by = max(0, min(fh - 1, by))
        bw = max(1, min(fw - bx, bw))
        bh = max(1, min(fh - by, bh))
        f_sc = float(sc) if isinstance(sc, (int, float)) and not isinstance(sc, bool) else 0.85
        items.append((txt, (bx, by, bw, bh), f_sc))
    return items


def _boxes_close(a: tuple[int, int, int, int], b: tuple[int, int, int, int], tol: float = 40.0) -> bool:
    acx, acy = a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bcx, bcy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    return math.hypot(acx - bcx, acy - bcy) <= tol


def detect_offscreen_name_indicators(
    frame: Frame | None,
    *,
    ocr_fn: Callable[..., Any] | None = None,
    self_name: str | None = None,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
    apply_ui_mask: bool | None = None,
    horizontal_scale: float = 1.0,
) -> list[OffscreenNameIndicator]:
    """检测视口四边离屏玩家浮动名字标签 + 小箭头（`◀/▶/▲/▼`），返回归一化指向向量。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] < 3 or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    if h < 48 or w < 64:
        return []
    hs = clamp_hs(horizontal_scale)
    orig_frame = frame
    ocr_use = ocr_fn
    if hs < 0.999:
        frame = desquash_frame(frame, hs)
        h, w = frame.shape[:2]
        if callable(ocr_fn):
            ocr_use = _wrap_ocr_natural(ocr_fn, orig_frame, hs)
    is_full = _is_full_16_9_frame(w, h, apply_ui_mask, hs)
    vp = _viewport_bounds(w, h, is_full)
    scale = (h / 720.0) if is_full else max(0.5, (h / 398.0))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    target = clean_player_name_token(self_name) if self_name else ""
    results: list[OffscreenNameIndicator] = []
    for txt, box, ocr_sc in _extract_ocr_boxes(ocr_use, frame, vp, planet_name=planet_name, exclude_names=exclude_names):
        cx, cy = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5
        if _in_fixed_ui_zone(cx, cy, w, h, is_full, hs):
            continue
        ok_badge, b_sc = _is_floating_name_badge(hsv, lab, box)
        if not ok_badge:
            continue
        arrow = _find_edge_arrow_near_box(hsv, lab, box, vp, scale)
        if arrow is None:
            continue
        abb, dxy, side, a_sc = arrow
        sim_bonus = 2.0 * fuzzy_name_similarity(txt, target) if target else 0.0
        results.append(OffscreenNameIndicator(
            name=txt, bbox=box, arrow_bbox=abb, dir_xy=dxy, side=side,
            score=round(ocr_sc * 0.4 + b_sc * 0.3 + a_sc * 0.3 + sim_bonus, 3), from_ocr=True,
        ))

    for vis in _scan_visual_offscreen_indicators(hsv, lab, vp, scale, is_full, hs):
        if any(_boxes_close(vis.arrow_bbox, r.arrow_bbox, tol=28.0 * scale) or _boxes_close(vis.bbox, r.bbox, tol=42.0 * scale) for r in results):
            continue
        results.append(vis)

    results.sort(key=lambda r: r.score, reverse=True)
    if hs < 0.999:
        results = [_squash_offscreen(item, hs) for item in results]
    return results


def _fuse_arrow_heading(
    tri_yaw: float | None,
    cube_xy: tuple[float, float],
    arrow_xy: tuple[float, float],
    min_vec_px: float,
) -> float | None:
    """融合三角尖角航向与「角色方块 -> 橙色箭头」方向向量，杜绝近等边/切边引起的 120°/180° 翻转。"""
    dx, dy = arrow_xy[0] - cube_xy[0], arrow_xy[1] - cube_xy[1]
    vec_yaw: float | None = None
    if math.hypot(dx, dy) >= min_vec_px:
        yv = math.degrees(math.atan2(dx, -dy)) % 360.0
        vec_yaw = 0.0 if abs(yv - 360.0) < 1e-6 else float(yv)
    if tri_yaw is not None and vec_yaw is not None:
        diff = abs(((tri_yaw - vec_yaw + 180.0) % 360.0) - 180.0)
        return round(tri_yaw if diff <= 55.0 else vec_yaw, 2)
    picked = tri_yaw if tri_yaw is not None else vec_yaw
    return None if picked is None else round(picked, 2)


def _search_below_name_label(
    hsv: Frame,
    lab: Frame,
    box: tuple[int, int, int, int],
    scale: float,
    extract_yaw_fn: Callable[[Frame, float, float], float | None],
    feet_back_ratio: float,
) -> tuple[str, tuple[float, float], tuple[float, float] | None, float | None, float, bool]:
    """先在名字正下方定位 3D 角色方块，再绕方块 360° 完整搜索橙色朝向三角并融合航向。"""
    h, w = hsv.shape[:2]
    bx, by, bw, bh = box
    ncx, ncy = bx + bw * 0.5, by + bh * 0.5
    ref_h = max(14.0 * scale, float(bh))
    exp_oy = ncy + 1.74 * ref_h

    # 1. 名字正下方窄窗定位 3D 角色方块（剔除高饱和亮橙箭头像素，防止方块与箭头粘连）。
    cx_half = max(24.0 * scale, ref_h * 1.45, bw * 0.70)
    cx0, cx1 = max(0, int(math.floor(ncx - cx_half))), min(w, int(math.ceil(ncx + cx_half)))
    cy0 = max(0, int(math.floor(by + bh + 1.0 * scale)))
    cy1 = min(h, int(math.ceil(by + bh + max(42.0 * scale, ref_h * 2.6))))
    char_xy: tuple[float, float] | None = None
    char_foot_y = 0.0
    if (cx1 - cx0) >= 6 and (cy1 - cy0) >= 6:
        ch_h, ch_l = hsv[cy0:cy1, cx0:cx1], lab[cy0:cy1, cx0:cx1]
        bx0, by0 = max(0, cx0 - 16), max(0, cy0 - 6)
        bx1, by1 = min(w, cx1 + 16), min(h, cy1 + 12)
        ring_l = lab[by0:by1, bx0:bx1].astype(np.float32)
        ring_m = np.ones(ring_l.shape[:2], dtype=bool)
        ring_m[cy0 - by0 : cy1 - by0, cx0 - bx0 : cx1 - bx0] = False
        bg_med = np.median(ring_l[ring_m], axis=0) if np.any(ring_m) else np.median(ring_l.reshape(-1, 3), axis=0)
        de = np.linalg.norm(ch_l.astype(np.float32) - bg_med[None, None, :], axis=2)
        strict_arrow = (
            (ch_h[:, :, 0] >= 6) & (ch_h[:, :, 0] <= 20)
            & (ch_h[:, :, 1] >= 120) & (ch_h[:, :, 2] >= 185)
            & (ch_l[:, :, 1] >= 142) & (ch_l[:, :, 2] >= 162)
        )
        # 角色 3D 方块固定位于浮动昵称正下方中轴线上，要求与局部地景具备显著色差且几何紧凑，避免误吸偏侧树影/暗地砖。
        char_mask = ((de >= 26.0) & (~strict_arrow)).astype(np.uint8)
        char_area_min = max(30, int(round(36 * scale * scale)))
        win_w, win_h = cx1 - cx0, cy1 - cy0
        max_dx_center = max(10.0 * scale, 0.50 * ref_h)
        nc_ch, _, st_ch, ct_ch = cv2.connectedComponentsWithStats(char_mask, connectivity=8)
        exp_cy = by + bh + 1.25 * ref_h
        best_ch = None
        for k in range(1, nc_ch):
            kw = int(st_ch[k, cv2.CC_STAT_WIDTH])
            kh = int(st_ch[k, cv2.CC_STAT_HEIGHT])
            ka = int(st_ch[k, cv2.CC_STAT_AREA])
            if ka < char_area_min or ka > int(0.48 * char_mask.size):
                continue
            if kw >= int(0.76 * win_w) or kh >= int(0.82 * win_h):
                continue
            if not (0.42 <= (kw / float(max(1, kh))) <= 2.20):
                continue
            gx, gy = cx0 + float(ct_ch[k][0]), cy0 + float(ct_ch[k][1])
            if abs(gx - ncx) > max_dx_center:
                continue
            dist_exp = math.hypot(gx - ncx, gy - exp_cy)
            if best_ch is None or dist_exp < best_ch[0]:
                best_ch = (dist_exp, gx, gy, cy0 + float(st_ch[k, cv2.CC_STAT_TOP]) + 0.80 * float(kh))
        if best_ch is not None:
            char_xy, char_foot_y = (best_ch[1], best_ch[2]), best_ch[3]

    cube_ref = char_xy if char_xy is not None else (ncx, by + bh + 1.25 * ref_h)
    cube_foot = (char_xy[0], min(float(h - 1), char_foot_y)) if char_xy is not None else (ncx, min(float(h - 1), exp_oy))

    # 2. 绕角色方块 360° 宽窗搜索完整亮橙朝向三角/缩远微型橙点（避免朝东/西时把箭头切半）。
    rx_half = max(68.0 * scale, ref_h * 4.2, bw * 1.4)
    sx0, sx1 = max(0, int(math.floor(cube_ref[0] - rx_half))), min(w, int(math.ceil(cube_ref[0] + rx_half)))
    sy0 = max(0, int(math.floor(by - 6.0 * scale)))
    sy1 = min(h, int(math.ceil(cube_ref[1] + max(64.0 * scale, ref_h * 3.8))))
    if (sx1 - sx0) >= 6 and (sy1 - sy0) >= 6:
        sh, sl = hsv[sy0:sy1, sx0:sx1], lab[sy0:sy1, sx0:sx1]
        om = (
            (sh[:, :, 0] >= 5) & (sh[:, :, 0] <= 22)
            & (sh[:, :, 1] >= 100) & (sh[:, :, 2] >= 145)
            & (sl[:, :, 1] >= 138) & (sl[:, :, 2] >= 152)
        ).astype(np.uint8)
        a_lo = max(5, int(round(6 * scale * scale)))
        a_hi = max(1200, int(round(1600 * scale * scale)))
        big_thr = max(24, int(round(28 * scale * scale)))
        max_orbit = max(72.0 * scale, ref_h * 4.2)
        n_cc, lbl, st, ct = cv2.connectedComponentsWithStats(om, connectivity=8)
        best_big = None
        best_micro = None
        for k in range(1, n_cc):
            kx, ky, kw, kh, ka = (int(st[k, c]) for c in range(5))
            if not (a_lo <= ka <= a_hi):
                continue
            ox, oy = sx0 + float(ct[k][0]), sy0 + float(ct[k][1])
            d_cube = math.hypot(ox - cube_ref[0], oy - cube_ref[1])
            if d_cube > max_orbit:
                continue
            sub_m = (lbl[ky : ky + kh, kx : kx + kw] == k)
            ma = float(np.median(sl[ky : ky + kh, kx : kx + kw, 1][sub_m]))
            mv = float(np.median(sh[ky : ky + kh, kx : kx + kw, 2][sub_m]))
            if mv < 155.0:
                continue
            fill = ka / float(max(1, kw * kh))
            sc = (ma - 128.0) * (mv / 255.0) * (1.0 + min(2.5, ka / 60.0)) / (1.0 + d_cube / max(20.0, ref_h * 1.8))
            if ka >= big_thr and ma >= 140.0 and (0.28 <= fill <= 0.68):
                if best_big is None or sc > best_big[0]:
                    best_big = (sc, k, kx, ky, kw, kh, ka, ox, oy)
            elif ka < big_thr and d_cube <= max(38.0 * scale, ref_h * 2.4):
                if best_micro is None or sc > best_micro[0]:
                    best_micro = (sc, ka, ox, oy)

        if best_big is not None:
            _, k, kx, ky, kw, kh, ka, ox, oy = best_big
            sub_u8 = (lbl[ky : ky + kh, kx : kx + kw] == k).astype(np.uint8)
            cnts, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            tri_yaw = extract_yaw_fn(max(cnts, key=cv2.contourArea), ox - (sx0 + kx), oy - (sy0 + ky)) if cnts else None
            yaw = _fuse_arrow_heading(tri_yaw, cube_ref, (ox, oy), max(5.0, 0.35 * ref_h))
            if char_xy is not None:
                fx, fy = cube_foot
            elif yaw is not None:
                sq = math.sqrt(float(ka))
                rad = math.radians(yaw)
                fx = ox - math.sin(rad) * max(feet_back_ratio * sq, 1.5 * sq)
                fy = oy + math.cos(rad) * max(feet_back_ratio * sq, 1.5 * sq)
            else:
                fx, fy = cube_foot
            return ("arrow", (round(fx, 2), round(fy, 2)), (round(ox, 2), round(oy, 2)), yaw, float(ka), char_xy is not None)

        if best_micro is not None:
            _, ka, ox, oy = best_micro
            est_yaw = _fuse_arrow_heading(None, cube_ref, (ox, oy), 2.0) if char_xy is not None else None
            fx, fy = cube_foot if char_xy is not None else (ox, oy)
            return ("micro_orange", (round(fx, 2), round(fy, 2)), (round(ox, 2), round(oy, 2)), est_yaw, float(ka), char_xy is not None)

    if char_xy is not None and abs(char_xy[0] - ncx) <= 1.6 * ref_h and (0.45 * ref_h <= (char_xy[1] - ncy) <= 2.55 * ref_h):
        fx_fb, fy_fb = round(char_xy[0], 2), round(min(float(h - 1), 0.5 * exp_oy + 0.5 * char_foot_y), 2)
    else:
        fx_fb, fy_fb = round(max(0.0, min(float(w - 1), ncx - (ncx - w * 0.5) * 0.035)), 2), round(min(float(h - 1), exp_oy), 2)
    return ("name_only", (fx_fb, fy_fb), None, None, 0.0, char_xy is not None)


def _read_roi_text_scored(
    ocr_fn: Callable[..., Any], frame: Frame, roi: tuple[int, int, int, int],
    fallback_fn: Callable[..., str], min_score: float = 0.60,
) -> str:
    try:
        raw = ocr_fn(roi=roi, frame=frame)
    except TypeError:
        return fallback_fn(ocr_fn, frame, roi)
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    parts: list[str] = []
    for item in raw:
        sc = getattr(item, "score", None)
        if isinstance(sc, (int, float)) and not isinstance(sc, bool) and float(sc) < min_score:
            continue
        parts.append(str(getattr(item, "text", item) or ""))
    return "".join(parts)


def _locate_adaptive_core(
    frame: Frame,
    *,
    poses: list[Any],
    read_roi_text_fn: Callable[..., str],
    extract_yaw_fn: Callable[[Frame, float, float], float | None],
    feet_back_ratio: float,
    ocr_fn: Callable[..., Any] | None = None,
    self_name: str | None = None,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
    predicted_xy: tuple[float, float] | None = None,
    apply_ui_mask: bool | None = None,
    require_arrow_and_name: bool = True,
    horizontal_scale: float = 1.0,
) -> AdaptivePlayerResult:
    """在自然比例（去压缩）帧上执行三级定位核心；输入坐标空间由 `horizontal_scale` 声明。"""
    h, w = frame.shape[:2]
    hs = clamp_hs(horizontal_scale)
    is_full = _is_full_16_9_frame(w, h, apply_ui_mask, hs)
    vp = _viewport_bounds(w, h, is_full)
    scale = (h / 720.0) if is_full else max(0.5, (h / 398.0))
    target = clean_player_name_token(self_name) if self_name else ""

    cands: list[AdaptivePlayerCandidate] = []
    ocr_ok = callable(ocr_fn)
    for p in poses:
        pname = ""
        if ocr_ok:
            try:
                raw_txt = _read_roi_text_scored(ocr_fn, frame, p.name_roi, read_roi_text_fn)
                pname = clean_player_name_token(raw_txt, planet_name=planet_name, exclude_names=exclude_names)
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception:
                pname = ""
        # 三角上方读不出名字 = 不是角色（篝火/装饰箭头/图标），直接丢掉。
        if require_arrow_and_name and ocr_ok and not pname:
            continue
        cands.append(AdaptivePlayerCandidate(
            foot_xy=p.foot_xy, arrow_xy=p.arrow_xy, yaw_deg=p.yaw_deg,
            score=100.0 + min(50.0, p.score / 20000.0), source="arrow",
            name=pname, name_bbox=p.name_roi, has_character_blob=True, area=p.area,
        ))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    offscreens: list[OffscreenNameIndicator] = []
    ocr_boxes = _extract_ocr_boxes(ocr_fn, frame, vp, planet_name=planet_name, exclude_names=exclude_names)

    for txt, box, ocr_sc in ocr_boxes:
        cx, cy = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5
        if _in_fixed_ui_zone(cx, cy, w, h, is_full, hs):
            continue
        ok_badge, b_sc = _is_floating_name_badge(hsv, lab, box)
        if not ok_badge:
            continue
        arrow = _find_edge_arrow_near_box(hsv, lab, box, vp, scale)
        if arrow is not None:
            abb, dxy, side, a_sc = arrow
            sim_b = 2.0 * fuzzy_name_similarity(txt, target) if target else 0.0
            offscreens.append(OffscreenNameIndicator(
                name=txt, bbox=box, arrow_bbox=abb, dir_xy=dxy, side=side,
                score=round(ocr_sc * 0.4 + b_sc * 0.3 + a_sc * 0.3 + sim_b, 3), from_ocr=True,
            ))
            continue

        src_kind, fxy, axy, yaw, o_area, has_char = _search_below_name_label(
            hsv, lab, box, scale, extract_yaw_fn, feet_back_ratio,
        )
        # 贴边纯文字浮动标签（无 arrow/micro_orange）：即使下方海/崖误判 has_char=True 也视为离屏指示器（覆盖 720p y=81, vy0=64）。
        sim_t = fuzzy_name_similarity(txt, target) if target else 0.0
        if src_kind != "arrow":
            vx0, vy0, vx1, vy1 = vp
            bx, by, bw, bh = box
            ex_lo = (92.0 * scale) if is_full else (vx0 + 24.0 * scale)
            # 右边缘阈值按自然比例帧宽度换算：贴右屏边的停靠安全边在去压缩帧里同样贴右。
            ex_hi = ((1280.0 - 86.0 * hs) * w / 1280.0) if is_full else (vx1 - 24.0 * scale)
            ey_lo = (90.0 * scale) if is_full else (vy0 + 26.0 * scale)
            ey_hi = (482.0 * scale) if is_full else (vy1 - 24.0 * scale)
            edx = (-1.0 if bx <= ex_lo else 0.0) + (1.0 if (bx + bw) >= ex_hi else 0.0)
            edy = (-1.0 if by <= ey_lo else 0.0) + (1.0 if (by + bh) >= ey_hi else 0.0)
            if edx != 0.0 or edy != 0.0:
                if (target and sim_t >= 0.70) or ((not target) and ocr_sc >= 0.75):
                    side_lbl = "corner" if (edx != 0.0 and edy != 0.0) else ("east" if edx > 0 else ("west" if edx < 0 else ("south" if edy > 0 else "north")))
                    sc_o = round(0.42 + (sim_t if target else ocr_sc * 0.45), 3)
                    offscreens.append(OffscreenNameIndicator(txt, box, box, _unit_vec(edx, edy), side_lbl, sc_o, from_ocr=True))
                continue
            if src_kind == "name_only" and (not has_char) and sim_t < 0.80:
                continue
        # 若与已检出大橙三角重合（考虑方块与箭头的轨道间距），合并为方块位置 + 融合航向 + 清晰昵称。
        merge_tol = max(48.0, 56.0 * scale)
        merged_idx = next(
            (i for i, c in enumerate(cands)
             if math.hypot(c.foot_xy[0] - fxy[0], c.foot_xy[1] - fxy[1]) <= merge_tol
             or (axy is not None and c.arrow_xy is not None and math.hypot(c.arrow_xy[0] - axy[0], c.arrow_xy[1] - axy[1]) <= max(20.0, 24.0 * scale))),
            None,
        )
        if merged_idx is not None:
            old = cands[merged_idx]
            better_name = txt if (not old.name or (target and fuzzy_name_similarity(txt, target) > fuzzy_name_similarity(old.name, target))) else old.name
            best_foot = fxy if has_char else old.foot_xy
            best_yaw = yaw if (src_kind == "arrow" and yaw is not None) else old.yaw_deg
            cands[merged_idx] = AdaptivePlayerCandidate(
                best_foot, old.arrow_xy or axy, best_yaw, old.score + 8.0, old.source, better_name, box, True, old.area or o_area,
            )
            continue
        base_sc = {"arrow": 100.0, "micro_orange": 72.0, "name_only": 38.0}[src_kind]
        if has_char:
            base_sc += 12.0
        if len(txt) >= 2:
            base_sc += 4.0
        cands.append(AdaptivePlayerCandidate(
            foot_xy=fxy, arrow_xy=axy, yaw_deg=yaw,
            score=round(base_sc + ocr_sc * 10.0 + b_sc * 8.0, 2), source=src_kind,
            name=txt, name_bbox=box, has_character_blob=has_char, area=o_area,
        ))

    for vis in _scan_visual_offscreen_indicators(hsv, lab, vp, scale, is_full, hs):
        if any(_boxes_close(vis.arrow_bbox, r.arrow_bbox, tol=28.0 * scale) or _boxes_close(vis.bbox, r.bbox, tol=42.0 * scale) for r in offscreens):
            continue
        offscreens.append(vis)
    offscreens.sort(key=lambda r: r.score, reverse=True)

    # 候选排序与昵称匹配：
    if cands:
        if target:
            named_matches = [(fuzzy_name_similarity(c.name, target), c) for c in cands if c.name]
            named_matches.sort(key=lambda it: (it[0], it[1].score), reverse=True)
            if named_matches and named_matches[0][0] >= 0.50:
                picked = named_matches[0][1]
                return AdaptivePlayerResult(
                    True, False, picked.foot_xy, picked.arrow_xy, picked.yaw_deg,
                    picked.score, picked.source, picked.name or target,
                    None, tuple(offscreens), False, tuple(cands),
                )
            # 若在屏全是无名候选或明确不同名的他人，而离屏精确/1-距离命中 self_name，优先追离屏！
            off_match = [o for o in offscreens if o.name and fuzzy_name_similarity(o.name, target) >= 0.80]
            if off_match and all((not c.name) or fuzzy_name_similarity(c.name, target) < 0.45 for c in cands):
                bo = off_match[0]
                return AdaptivePlayerResult(
                    False, True, None, None, None, bo.score, "offscreen",
                    bo.name, bo.dir_xy, tuple(offscreens), False, tuple(cands),
                )
        else:
            # 首次无名定位：若存在带 OCR 昵称的离屏箭头而在屏全是无名孤立候选，优先追离屏（不影响 ocr_fn=None 纯视觉）。
            ocr_offs = [o for o in offscreens if o.from_ocr and o.name]
            if ocr_offs and all(not c.name for c in cands):
                bo = ocr_offs[0]
                return AdaptivePlayerResult(
                    False, True, None, None, None, bo.score, "offscreen",
                    bo.name, bo.dir_xy, tuple(offscreens), False, tuple(cands),
                )

        ambiguous = False
        if not target and len(cands) >= 2:
            strong = [c for c in cands if c.source in ("arrow", "micro_orange") or c.has_character_blob]
            if len(strong) >= 2:
                ambiguous = True
        if predicted_xy is not None and len(cands) >= 2:
            px, py = float(predicted_xy[0]), float(predicted_xy[1])
            cands.sort(key=lambda c: (math.hypot(c.foot_xy[0] - px, c.foot_xy[1] - py), -c.score))
        else:
            cands.sort(key=lambda c: c.score, reverse=True)
        picked = cands[0]
        return AdaptivePlayerResult(
            True, False, picked.foot_xy, picked.arrow_xy, picked.yaw_deg,
            picked.score, picked.source, picked.name,
            None, tuple(offscreens), ambiguous, tuple(cands),
        )

    if offscreens:
        bo = offscreens[0]
        return AdaptivePlayerResult(
            False, True, None, None, None, bo.score, "offscreen",
            bo.name, bo.dir_xy, tuple(offscreens), False, (),
        )
    return AdaptivePlayerResult(found=False)


def locate_player_adaptive_impl(
    frame: Frame | None,
    *,
    detect_poses_fn: Callable[..., list[Any]],
    read_roi_text_fn: Callable[..., str],
    extract_yaw_fn: Callable[[Frame, float, float], float | None],
    feet_back_ratio: float,
    ocr_fn: Callable[..., Any] | None = None,
    self_name: str | None = None,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
    predicted_xy: tuple[float, float] | None = None,
    apply_ui_mask: bool | None = None,
    require_arrow_and_name: bool = True,
    horizontal_scale: float = 1.0,
) -> AdaptivePlayerResult:
    """零硬编码自适应玩家定位（大橙三角 → 浮动名字+微型橙点 → 纯名字+小人 → 四向离屏小箭头）。

    `require_arrow_and_name=True`（默认）时，只在 OCR 可用时收紧判据：**方向三角与头顶名字
    必须同时命中**才算玩家。只凭橙色三角会把篝火、装饰箭头、金色图标一起认进来；
    只凭名字又会把别人的浮动标签认成自己。OCR 不可用时退回纯视觉，避免整条链路失效。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] < 3 or frame.size == 0:
        return AdaptivePlayerResult(found=False)
    h, w = frame.shape[:2]
    if h < 32 or w < 32:
        return AdaptivePlayerResult(found=False)

    hs = clamp_hs(horizontal_scale)
    if hs < 0.999:
        # 21:9 归一化帧横向压扁，几何/字形阈值都按 1px=1 参考像素标定，故在去压缩的自然比例
        # 空间里做判定，OCR 经适配器往返，结果坐标再映射回输入帧（压缩）坐标系。
        nat = desquash_frame(frame, hs)
        # 检测器直接吃已去压缩的 nat，避免二次 desquash 和坐标往返取整；返回坐标已是自然帧尺度。
        poses = detect_poses_fn(nat, apply_ui_mask=apply_ui_mask, already_natural=True)
        ocr_use = _wrap_ocr_natural(ocr_fn, frame, hs) if callable(ocr_fn) else ocr_fn
        pred_use = (unsquash_x(predicted_xy[0], hs), predicted_xy[1]) if predicted_xy is not None else None
        res = _locate_adaptive_core(
            nat, poses=poses, read_roi_text_fn=read_roi_text_fn, extract_yaw_fn=extract_yaw_fn,
            feet_back_ratio=feet_back_ratio, ocr_fn=ocr_use, self_name=self_name, planet_name=planet_name,
            exclude_names=exclude_names, predicted_xy=pred_use, apply_ui_mask=apply_ui_mask,
            require_arrow_and_name=require_arrow_and_name, horizontal_scale=hs,
        )
        return _squash_adaptive_result(res, hs)

    return _locate_adaptive_core(
        frame, poses=detect_poses_fn(frame, apply_ui_mask=apply_ui_mask),
        read_roi_text_fn=read_roi_text_fn, extract_yaw_fn=extract_yaw_fn,
        feet_back_ratio=feet_back_ratio, ocr_fn=ocr_fn, self_name=self_name, planet_name=planet_name,
        exclude_names=exclude_names, predicted_xy=predicted_xy, apply_ui_mask=apply_ui_mask,
        require_arrow_and_name=require_arrow_and_name, horizontal_scale=1.0,
    )


__all__ = [
    "ADAPTIVE_VIEWPORT_1280", "AdaptivePlayerCandidate", "AdaptivePlayerResult",
    "OffscreenNameIndicator", "UI_NAME_STOPWORDS", "clean_player_name_token",
    "detect_offscreen_name_indicators", "fuzzy_name_similarity", "locate_player_adaptive_impl",
]
