"""Shared zero-OCR pre-screen & claiming helpers for 足迹手册 and 万象收藏.

Kept in a registration-free module so both standalone daily claim tasks
(`agent/action/claim_tasks.py`) and resident assist (`agent/action/assist/kinds/claims.py`)
share the exact same calibrated ROIs, cached templates, and safe claiming loops
without re-running `@agent_action`.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import math
from pathlib import Path
import re
import time as wall_time
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from obsyc.agent.account_state import account_state_lock, load_account_state, save_account_state
from obsyc.agent.daily.clock import (
    DAILY_RESET_HOUR,
    MAX_RETAINED_DAYS,
    server_day_key,
    server_day_start,
    server_now,
)
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.game_view import (
    REFERENCE_VIEWPORT,
    GameViewport,
    anchor_roi as _anchor_roi,
    hud_roi as _hud_roi,
    hud_x as _hud_x,
    panel_roi as _panel_roi,
    panel_x as _panel_x,
    scales_of,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.shared.reward_page import shows_reward
from obsyc.agent.shared.world_hud import shows_world

# Calibrated 1280x720 ROIs for 足迹手册 (Loomix Footprints).
FOOTPRINTS_HEADER_ROI = (30, 15, 260, 75)
FOOTPRINTS_HEADER_KEYWORDS = ("足迹手册", "络米足迹", "常驻", "常設", "ルミートレイル", "トレイル手帳")
FOOTPRINTS_TOP_TABS_ROI = (25, 10, 425, 68)
FOOTPRINTS_DAILY_TAB_BADGE_ROI = (260, 0, 220, 68)
FOOTPRINTS_DAILY_HINT_ROI = (20, 175, 920, 115)
FOOTPRINTS_DAILY_ANIM_ROI = (40, 180, 1180, 460)
FOOTPRINTS_DAILY_REWARD_ROI = (860, 400, 400, 240)
FOOTPRINTS_HUD_ENTRY_ROI = (900, 0, 380, 100)
FOOTPRINTS_HUD_BADGE_ROI = (880, 0, 400, 44)
FOOTPRINTS_HUD_BADGE_THRESHOLD = 0.68
FOOTPRINTS_HUD_ENTRY_KEYWORDS = ("络米足迹", "足迹", "足跡", "Footprints", "Loomi")
FOOTPRINTS_HUD_FORBID_KEYWORDS = ("街市导览", "导览", "活动中心", "活动", "星海唤舟", "星湾", "星球建设", "背包")
FOOTPRINTS_HUD_CLOSE_X_ROI = (1150, 0, 130, 100)
FOOTPRINTS_HUD_CLOSE_X_FALLBACK = (1222, 40)
FOOTPRINTS_SIDEBAR_ROI = (40, 68, 105, 632)
FOOTPRINTS_CARDS_ROI = (140, 100, 1030, 610)
FOOTPRINTS_JUMP_UP_ROI = (1135, 145, 115, 105)
FOOTPRINTS_JUMP_UP_PT = (1191, 191)
FOOTPRINTS_JUMP_DOWN_ROI = (1135, 590, 115, 115)
FOOTPRINTS_JUMP_DOWN_PT = (1191, 650)
FOOTPRINTS_SCROLL_PT = (640, 380)
FOOTPRINTS_SCROLL_WHEEL_DELTA = -120
FOOTPRINTS_SCROLL_WHEEL_STEPS = 4
FOOTPRINTS_SCROLL_START = (640, 540)
FOOTPRINTS_SCROLL_END = (640, 240)
FOOTPRINTS_SCROLL_DURATION_MS = 160
FOOTPRINTS_SCROLL_END_HOLD_MS = 300
FOOTPRINTS_SCROLL_POST_DELAY = 0.25

# Calibrated 1280x720 ROIs for 万象收藏 (Omnidex).
ENCYCLOPEDIA_HEADER_KEYWORDS = ("万象收藏", "万象フォリオ")
ENCYCLOPEDIA_VALUE_MARKERS = ("收藏值", "収集値", "フォリオ値", "コレクション値")
JA_ENCYCLOPEDIA_CLAIMS = ("受け取る", "一括受取", "受取", "報酬を受け取る")
ENCYCLOPEDIA_HEADER_ROI = (20, 15, 220, 75)
ENCYCLOPEDIA_MAIN_BADGE_ROI = (10, 80, 1250, 620)
ENCYCLOPEDIA_MAIN_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("植物", 584, 238),
    ("杂物", 1014, 244),
    ("家具", 258, 478),
    ("服饰", 872, 399),
    ("生物", 598, 535),
    ("菜肴", 995, 577),
    ("当前收藏值", 147, 655),
)
ENCYCLOPEDIA_TOP_PILL_ROI = (340, 6, 600, 76)
ENCYCLOPEDIA_MILESTONE_BAR_ROI = (280, 608, 940, 98)
ENCYCLOPEDIA_CAPSULE_ROI = (50, 605, 315, 95)
ENCYCLOPEDIA_CAPSULE_PT = (180, 656)
ENCYCLOPEDIA_GROUP_GIFT_ROI = (1100, 82, 130, 540)
# Full category content viewport (above bottom 收集度 capsule/bar at y>=608, covering both
# right-side per-group chests at x~=1140 and all 6 columns of grid-card badges such as 服饰->套装).
ENCYCLOPEDIA_CONTENT_GIFT_ROI = (60, 82, 1165, 526)
ENCYCLOPEDIA_SCROLL_DIFF_ROI = (60, 85, 1160, 520)
ENCYCLOPEDIA_SCROLL_PT = (640, 380)
ENCYCLOPEDIA_SCROLL_WHEEL_DELTA = -120
ENCYCLOPEDIA_SCROLL_WHEEL_STEPS = 5
ENCYCLOPEDIA_SCROLL_START = (640, 540)
ENCYCLOPEDIA_SCROLL_END = (640, 180)
ENCYCLOPEDIA_SCROLL_POST_DELAY = 0.25
ENCYCLOPEDIA_MAX_SCROLL_STEPS = 16
ENCYCLOPEDIA_RETURN_PT = (1222, 40)
ENCYCLOPEDIA_CATEGORY_HEADER_ROI = (70, 15, 220, 75)
ENCYCLOPEDIA_CATEGORY_KEYWORDS = ("生物", "植物", "杂物", "家具", "服饰", "菜肴")
# New-record tally splash ("有XX条新的万象记录" / "其中包含XX条稀有记录") & settlement confirm pill ("确认").
ENCYCLOPEDIA_SETTLE_CONFIRM_ROI = (860, 610, 360, 100)
ENCYCLOPEDIA_SETTLE_TEXT_ROI = (260, 180, 760, 260)
ENCYCLOPEDIA_SETTLE_KEYWORDS = ("新的万象记录", "万象记录", "稀有记录")
# Per-record breakdown screen ("总计收藏值" / "下一个" / top-right "Esc 跳过").
ENCYCLOPEDIA_SETTLE_SKIP_ROI = (1080, 0, 200, 90)
ENCYCLOPEDIA_SETTLE_SKIP_KEYWORDS = ("跳过", "Skip", "スキップ")
ENCYCLOPEDIA_SETTLE_SKIP_PT = (1195, 34)
ENCYCLOPEDIA_SETTLE_CARD_ROI = (500, 350, 380, 260)
ENCYCLOPEDIA_SETTLE_CARD_KEYWORDS = ("总计收藏值", "下一个")

# Union ROI covering all Footprints and Omnidex orange gift badges in one pass.
BADGE_SCAN_ROI = (10, 0, 1250, 706)
_ORANGE_BADGE_PRE_LOWER = np.array([2, 105, 145], dtype=np.uint8)
_ORANGE_BADGE_PRE_UPPER = np.array([18, 255, 255], dtype=np.uint8)
_ORANGE_BADGE_LOWER = np.array([2, 100, 145], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)
_ORANGE_JUMP_LOWER = np.array([3, 150, 180], dtype=np.uint8)
_ORANGE_JUMP_UPPER = np.array([16, 255, 255], dtype=np.uint8)

_BadgeCore = tuple[int, int, Frame]
_BadgeVariant = tuple[int, int, Frame, Frame, Frame, int]
_BADGE_MATCHER_CACHE: dict[
    tuple[int, tuple[int, ...], int, int, float],
    tuple[tuple[_BadgeCore, ...], tuple[_BadgeVariant, ...]],
] = {}
_GROUP_GIFT_VARIANTS_CACHE: dict[
    tuple[int, tuple[int, ...], int, int, float],
    tuple[_BadgeVariant, ...],
] = {}


def _get_group_gift_variants(
    tpl: Frame, horizontal_scale: float = 1.0,
) -> tuple[_BadgeVariant, ...]:
    """Build cached circular-masked ~2x variants for large right-column group gift chests & jump buttons.

    On 万象收藏 category pages, completed per-group reward chests (orange gift circle on a golden
    bar with a top-right '!' badge) and the floating orange gift jump button share the same circular
    orange-and-white gift artwork as `gift_badge.png` (20x20) at roughly 1.85x-2.15x scale (~37-43px).
    On 21:9 ultrawide the normalized frame squeezes the full-width page horizontally, so the
    glyphs also need horizontally squeezed variants (same ladder as `_get_badge_matcher`).
    """
    th, tw = tpl.shape[:2]
    hx = min(1.0, max(0.4, float(horizontal_scale)))
    key = (id(tpl), tpl.shape, int(tpl[0, 0, 0]), int(tpl[th // 2, tw // 2, 0]), round(hx, 3))
    cached = _GROUP_GIFT_VARIANTS_CACHE.get(key)
    if cached is not None:
        return cached

    cx, cy = (tw - 1) / 2.0, (th - 1) / 2.0
    radius = min(tw, th) * 0.44
    yy, xx = np.mgrid[0:th, 0:tw]
    base_mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2).astype(np.uint8) * 255
    h_scales = list(dict.fromkeys((1.0, hx, (1.0 + hx) / 2 if hx < 0.95 else 1.0)))
    variants: list[_BadgeVariant] = []
    seen_variants: set[tuple[int, int]] = set()
    for base_scale in (1.75, 1.90, 2.05, 2.20):
        for v_aspect in (1.0, 0.9):
            for h_aspect in h_scales:
                nw = max(18, int(round(tw * base_scale * h_aspect)))
                nh = max(24, int(round(th * base_scale * v_aspect)))
                if (nw, nh) in seen_variants:
                    continue
                seen_variants.add((nw, nh))
                t_s = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_LINEAR)
                m_s = cv2.resize(base_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                m_bool = m_s > 0
                m_count = max(1, int(np.count_nonzero(m_bool)))
                m3 = cv2.merge([m_s, m_s, m_s])
                variants.append((nw, nh, np.ascontiguousarray(t_s), np.ascontiguousarray(m3), m_bool, m_count))

    built = tuple(variants)
    if len(_GROUP_GIFT_VARIANTS_CACHE) >= 8:
        _GROUP_GIFT_VARIANTS_CACHE.clear()
    _GROUP_GIFT_VARIANTS_CACHE[key] = built
    return built


def _hud_horizontal_scale(runtime: object) -> float:
    """Horizontal squeeze of the normalized frame the runtime is acting on (1.0 when unknown)."""
    viewport = getattr(runtime, "frame_viewport", None)
    if not isinstance(viewport, GameViewport):
        return 1.0
    return viewport.horizontal_scale


def _encyclopedia_group_gift_roi(
    frame: Frame, horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Return the right-column scan ROI for per-group reward chests & floating jump buttons.

    ROIs are matched on the normalized 1280x720 frame. On 21:9 ultrawide the 万象收藏 page is
    a full-width height-scaled UI: left-anchored columns keep their 16:9 x, the grid shows
    extra columns, and the right-column chests/jump button stay pinned to the right screen
    edge (x~=1145..1242 squeezed). Use the anchor union so the ROI covers every plausible
    anchoring (raw reference, centred band and edge-pinned HUD).
    """
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = _anchor_roi(ENCYCLOPEDIA_GROUP_GIFT_ROI, horizontal_scale)
    rx = max(0, min(fw - 1, rx))
    rw = max(1, min(rw, fw - rx))
    rh = max(1, min(rh, max(0, fh - ry)))
    return (rx, ry, rw, rh)


def _get_badge_matcher(
    tpl: Frame, horizontal_scale: float = 1.0,
) -> tuple[tuple[_BadgeCore, ...], tuple[_BadgeVariant, ...]]:
    """Build cached corner-free core templates and circular-masked 16:9 / 16:10 badge variants.

    `gift_badge.png` (20x20 BGR) has mint/charcoal background pixels in its four outer corners
    and is calibrated at 16:9 (1.0 vertical scale). On 16:10 fullscreen (e.g. 2560x1600 captured
    at 1152x720 and normalized to 1280x720, `vertical_scale = 0.9`) or over bright golden/cream
    milestone bars and collapsed `收集度` capsules, unmasked 20x20 matching loses correlation
    from both corner mismatch and vertical compression.
    """
    th, tw = tpl.shape[:2]
    hx = min(1.0, max(0.4, float(horizontal_scale)))
    key = (id(tpl), tpl.shape, int(tpl[0, 0, 0]), int(tpl[th // 2, tw // 2, 0]), round(hx, 3))
    cached = _BADGE_MATCHER_CACHE.get(key)
    if cached is not None:
        return cached

    mx = max(2, int(round(tw * 0.15)))
    my = max(2, int(round(th * 0.15)))
    core = np.ascontiguousarray(tpl[my : th - my, mx : tw - mx])
    ch, cw = core.shape[:2]
    cores: list[_BadgeCore] = []
    seen_cores: set[tuple[int, int]] = set()
    # The badge is matched on the normalized 1280x720 frame, where a wide capture leaves
    # glyphs horizontally squeezed (`horizontal_scale` 0.74 on 21:9) and a
    # 16:10 capture leaves them vertically squeezed. Cover the ladder instead of plumbing
    # the live scale through every in-menu call site.
    # Only build templates for the current squeeze (plus 16:10's vertical squeeze),
    # cached per scale. The old fixed 5x4 ladder matched 40 variants on every scan.
    h_scales = list(dict.fromkeys((1.0, hx, (1.0 + hx) / 2 if hx < 0.95 else 1.0)))
    core_scales = [(sx, sy) for sy in (1.0, 0.9) for sx in h_scales]
    for sx, sy in core_scales:
        ncw = max(8, int(round(cw * sx)))
        nch = max(8, int(round(ch * sy)))
        if (ncw, nch) not in seen_cores:
            seen_cores.add((ncw, nch))
            c_img = core if (ncw, nch) == (cw, ch) else cv2.resize(core, (ncw, nch), interpolation=cv2.INTER_AREA)
            cores.append((ncw, nch, np.ascontiguousarray(c_img)))

    cx, cy = (tw - 1) / 2.0, (th - 1) / 2.0
    radius = min(tw, th) * 0.44
    yy, xx = np.mgrid[0:th, 0:tw]
    base_mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2).astype(np.uint8) * 255
    variants: list[_BadgeVariant] = []
    seen_variants: set[tuple[int, int]] = set()
    for base_scale in (0.85, 0.92, 1.00, 1.10):
        for v_aspect in (1.0, 0.9):
            for h_aspect in h_scales:
                nw = max(12, int(round(tw * base_scale * h_aspect)))
                nh = max(12, int(round(th * base_scale * v_aspect)))
                if (nw, nh) in seen_variants:
                    continue
                seen_variants.add((nw, nh))
                interp = cv2.INTER_AREA if (nw <= tw and nh <= th) else cv2.INTER_LINEAR
                t_s = tpl if (nw, nh) == (tw, th) else cv2.resize(tpl, (nw, nh), interpolation=interp)
                m_s = base_mask if (nw, nh) == (tw, th) else cv2.resize(base_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                m_bool = m_s > 0
                m_count = max(1, int(np.count_nonzero(m_bool)))
                m3 = cv2.merge([m_s, m_s, m_s])
                variants.append((nw, nh, np.ascontiguousarray(t_s), np.ascontiguousarray(m3), m_bool, m_count))

    built = (tuple(cores), tuple(variants))
    if len(_BADGE_MATCHER_CACHE) >= 8:
        _BADGE_MATCHER_CACHE.clear()
    _BADGE_MATCHER_CACHE[key] = built
    return built


def _point_in_roi(pt: tuple[int, int], roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    return rx <= pt[0] < rx + rw and ry <= pt[1] < ry + rh


def filter_badges_in_roi(
    badges: list[tuple[int, int]],
    roi: tuple[int, int, int, int],
    *,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Filter pre-scanned badge centers to `roi` with optional sidebar sub-category ordering."""
    matched = [pt for pt in badges if _point_in_roi(pt, roi)]
    if prioritize_sub_x is not None:
        matched.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        matched.sort(key=lambda pt: (pt[0], pt[1]))
    return matched


def find_gift_badges_roi(
    frame: Frame | None,
    tpl: Frame | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float = 0.76,
    prioritize_sub_x: int | None = None,
    horizontal_scale: float = 1.0,
) -> list[tuple[int, int]]:
    """Detect deduplicated orange gift badges inside `roi` across 16:9 and 16:10 aspect scales."""
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    min_h = max(12, int(round(th * 0.85 * 0.9))) if (tw >= 14 and th >= 14) else th
    min_w = max(12, int(round(tw * 0.85))) if (tw >= 14 and th >= 14) else tw
    if crop.shape[0] < min_h or crop.shape[1] < min_w:
        return []

    if tw < 14 or th < 14:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)
        if ys.size == 0:
            return []
        raw_hits = sorted(
            ((float(res[y, x]), rx + int(x) + tw // 2, ry + int(y) + th // 2) for y, x in zip(ys, xs)),
            reverse=True,
        )
    else:
        # Stage 1: fast half-res orange + white-bow density pre-filter (excludes golden progress stripes).
        half = crop[::2, ::2]
        hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
        omask = (cv2.inRange(hsv, _ORANGE_BADGE_PRE_LOWER, _ORANGE_BADGE_PRE_UPPER) > 0).astype(np.uint8)
        if int(omask.sum()) < 8:
            return []
        odens = cv2.boxFilter(omask, cv2.CV_16U, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)
        wmask = ((hsv[:, :, 1] <= 120) & (hsv[:, :, 2] >= 165)).astype(np.uint8)
        wdens = cv2.boxFilter(wmask, cv2.CV_16U, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        cand_mask = ((odens >= 8) & (wdens >= 3)).astype(np.uint8)
        num, _, stats, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        if num <= 1:
            return []

        cores, variants = _get_badge_matcher(tpl, horizontal_scale)
        crop_h, crop_w = crop.shape[:2]
        coarse_thresh = max(0.50, threshold - 0.24)
        seed_hits: list[tuple[float, int, int]] = []
        for idx in range(1, num):
            hx, hy, hw, hh, _ = stats[idx]
            x0 = max(0, int(hx) * 2 - 14)
            y0 = max(0, int(hy) * 2 - 14)
            x1 = min(crop_w, int(hx + hw) * 2 + 16)
            y1 = min(crop_h, int(hy + hh) * 2 + 16)
            sub = crop[y0:y1, x0:x1]
            for cw, ch, c_tpl in cores:
                if sub.shape[0] < ch or sub.shape[1] < cw:
                    continue
                res = cv2.matchTemplate(sub, c_tpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= coarse_thresh)
                for y, x in zip(ys, xs):
                    seed_hits.append((float(res[y, x]), x0 + int(x) + cw // 2, y0 + int(y) + ch // 2))
        if not seed_hits:
            return []
        seed_hits.sort(reverse=True)
        seeds: list[tuple[int, int]] = []
        for _, sx, sy in seed_hits:
            if all(abs(sx - px) > 12 or abs(sy - py) > 12 for px, py in seeds):
                seeds.append((sx, sy))

        # Stage 2: exact circular-masked match + masked orange/white-bow check on tight candidate windows.
        raw_hits = []
        for sx, sy in seeds:
            x0 = max(0, sx - 15)
            y0 = max(0, sy - 15)
            x1 = min(crop_w, sx + 16)
            y1 = min(crop_h, sy + 16)
            sub = crop[y0:y1, x0:x1]
            best_sc = -1.0
            best_pt: tuple[int, int] | None = None
            for vw, vh, t_s, m3, m_bool, m_count in variants:
                if sub.shape[0] < vh or sub.shape[1] < vw:
                    continue
                res = cv2.matchTemplate(sub, t_s, cv2.TM_CCOEFF_NORMED, mask=m3)
                res = np.where(np.isfinite(res) & (res <= 1.001), res, 0.0)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv < threshold or mv <= best_sc:
                    continue
                bx, by = int(ml[0]), int(ml[1])
                patch = sub[by : by + vh, bx : bx + vw]
                phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                p_orange = int(
                    np.count_nonzero(cv2.inRange(phsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER)[m_bool])
                )
                if p_orange < m_count * 0.18:
                    continue
                p_white = int(np.count_nonzero(((phsv[:, :, 1] <= 120) & (phsv[:, :, 2] >= 165))[m_bool]))
                if p_white < max(8, int(m_count * 0.10)):
                    continue
                best_sc = float(mv)
                best_pt = (rx + x0 + bx + vw // 2, ry + y0 + by + vh // 2)
            if best_pt is not None:
                raw_hits.append((best_sc, best_pt[0], best_pt[1]))
        if not raw_hits:
            return []
        raw_hits.sort(reverse=True)

    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    if prioritize_sub_x is not None:
        deduped.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def find_encyclopedia_group_gifts(
    frame: Frame | None,
    tpl: Frame | None,
    *,
    roi: tuple[int, int, int, int] | None = None,
    threshold: float = 0.72,
    horizontal_scale: float = 1.0,
) -> list[tuple[int, int]]:
    """Detect large circular orange group gift chests and floating gift jump buttons on category pages.

    Returns deduplicated icon centers `(cx, cy)` sorted top-to-bottom so visible group chests above a
    bottom-right floating jump button are claimed before jumping.
    """
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    th, tw = tpl.shape[:2]
    if tw < 14 or th < 14:
        return []
    rx, ry, rw, rh = (
        _encyclopedia_group_gift_roi(frame, horizontal_scale) if roi is None else roi
    )
    if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    min_side = max(20, int(round(min(tw, th) * 1.75 * 0.9)))
    if crop.shape[0] < min_side or crop.shape[1] < min_side:
        return []

    # Stage 1: fast half-res orange + white-gift-interior density pre-filter.
    half = crop[::2, ::2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    omask = (cv2.inRange(hsv, _ORANGE_BADGE_PRE_LOWER, _ORANGE_BADGE_PRE_UPPER) > 0).astype(np.uint8)
    if int(omask.sum()) < 28:
        return []
    odens = cv2.boxFilter(omask, cv2.CV_16U, (19, 19), normalize=False, borderType=cv2.BORDER_CONSTANT)
    wmask = ((hsv[:, :, 1] <= 120) & (hsv[:, :, 2] >= 165)).astype(np.uint8)
    wdens = cv2.boxFilter(wmask, cv2.CV_16U, (15, 15), normalize=False, borderType=cv2.BORDER_CONSTANT)
    cand_mask = ((odens >= 24) & (wdens >= 16)).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    if num <= 1:
        return []

    # Stage 2: circular-masked template match at ~1.75x-2.20x across 16:9 / 16:10 / 21:9 aspect ratios.
    variants = _get_group_gift_variants(tpl, horizontal_scale)
    crop_h, crop_w = crop.shape[:2]
    raw_hits: list[tuple[float, int, int]] = []
    for idx in range(1, num):
        hx, hy, hw, hh, _ = stats[idx]
        x0 = max(0, int(hx) * 2 - 18)
        y0 = max(0, int(hy) * 2 - 18)
        x1 = min(crop_w, int(hx + hw) * 2 + 20)
        y1 = min(crop_h, int(hy + hh) * 2 + 20)
        sub = crop[y0:y1, x0:x1]
        best_sc = -1.0
        best_pt: tuple[int, int] | None = None
        for vw, vh, t_s, m3, m_bool, m_count in variants:
            if sub.shape[0] < vh or sub.shape[1] < vw:
                continue
            res = cv2.matchTemplate(sub, t_s, cv2.TM_CCOEFF_NORMED, mask=m3)
            res = np.where(np.isfinite(res) & (res <= 1.001), res, 0.0)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv < threshold or mv <= best_sc:
                continue
            bx, by = int(ml[0]), int(ml[1])
            patch = sub[by : by + vh, bx : bx + vw]
            phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            p_orange = int(
                np.count_nonzero(cv2.inRange(phsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER)[m_bool])
            )
            if p_orange < m_count * 0.20:
                continue
            p_white = int(np.count_nonzero(((phsv[:, :, 1] <= 120) & (phsv[:, :, 2] >= 165))[m_bool]))
            if p_white < m_count * 0.18:
                continue
            best_sc = float(mv)
            best_pt = (rx + x0 + bx + vw // 2, ry + y0 + by + vh // 2)
        if best_pt is not None:
            raw_hits.append((best_sc, best_pt[0], best_pt[1]))
    if not raw_hits:
        return []
    raw_hits.sort(reverse=True)
    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 24 or abs(py - hy) > 24 for hx, hy in deduped):
            deduped.append((px, py))
    deduped.sort(key=lambda pt: (pt[1], pt[0]))
    return deduped


def has_orange_jump_btn(frame: Frame | None, roi: tuple[int, int, int, int]) -> bool:
    """Detect the floating orange gift jump arrow on the right edge of 足迹手册."""
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _ORANGE_JUMP_LOWER, _ORANGE_JUMP_UPPER)
    return int(cv2.countNonZero(mask)) >= 220


def frame_changed(prev: Frame | None, curr: Frame, roi: tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


def encyclopedia_main_target(
    bx: int, by: int, horizontal_scale: float = 1.0,
) -> tuple[str, int, int]:
    """Map an orange gift badge on 万象收藏 main desk to its parent button center (never click the badge!).

    `bx`/`by` are badge coordinates on the normalized frame. On 21:9 ultrawide the desk buttons
    can be anchored to the screen edges or to the centred 16:9 band, so each reference target
    is tried under all three interpretations (raw reference, `panel_x`, `hud_x`) and the
    closest one within tolerance wins. Only x is squeezed by `horizontal_scale`; y stays in
    natural pixels, so distances are compared after unsqueezing x. The returned click point
    is in the squeezed frame.
    """
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    pad_x = round(18 * scale)
    best: tuple[float, str, int, int] | None = None
    for name, ref_x, cy in ENCYCLOPEDIA_MAIN_TARGETS:
        for cx in dict.fromkeys((_hud_x(ref_x, scale), _panel_x(ref_x, scale), ref_x)):
            if cx <= bx + pad_x and cy >= by - 18:
                dist = math.hypot((bx - cx) / scale, by - cy)
                if dist <= 150.0 and (best is None or dist < best[0]):
                    best = (dist, name, cx, cy)
    if best is not None:
        return (best[1], best[2], best[3])
    return (
        "分类",
        max(_hud_x(40, scale), bx - round(46 * scale)),
        min(680, by + 30),
    )


def is_encyclopedia_bar_expanded(frame: Frame | None, horizontal_scale: float = 1.0) -> bool:
    """Expanded bottom milestone progress bar fills its dark brown track.

    The sample window (reference x=500..1020) sits inside the bar track under every 21:9
    anchoring (full-width extended bar, centred 16:9 band or raw reference layout).
    """
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = _panel_roi((500, 640, 520, 48), horizontal_scale)
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2] < 95)) >= 0.55


def is_encyclopedia_top_tab_selected(
    frame: Frame | None, tab_x: int, horizontal_scale: float = 1.0,
) -> bool:
    """Selected top sub-tab circle shows bright yellow in its lower half (y=45..63)."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 63:
        return False
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    half = max(4, int(round(14 * scale)))
    x1 = max(0, tab_x - half)
    x2 = min(frame.shape[1], tab_x + half)
    patch = frame[45:63, x1:x2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 180)
    return float(np.mean(mask)) >= 0.18


@dataclass(frozen=True)
class _ScrollSpec:
    wheel_pt: tuple[int, int]
    wheel_delta: int
    wheel_steps: int
    swipe_start: tuple[int, int]
    swipe_end: tuple[int, int]
    swipe_duration_ms: int
    post_delay: float


_FOOTPRINTS_SCROLL = _ScrollSpec(
    wheel_pt=FOOTPRINTS_SCROLL_PT,
    wheel_delta=FOOTPRINTS_SCROLL_WHEEL_DELTA,
    wheel_steps=FOOTPRINTS_SCROLL_WHEEL_STEPS,
    swipe_start=FOOTPRINTS_SCROLL_START,
    swipe_end=FOOTPRINTS_SCROLL_END,
    swipe_duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
    post_delay=FOOTPRINTS_SCROLL_POST_DELAY,
)
_ENCYCLOPEDIA_SCROLL = _ScrollSpec(
    wheel_pt=ENCYCLOPEDIA_SCROLL_PT,
    wheel_delta=ENCYCLOPEDIA_SCROLL_WHEEL_DELTA,
    wheel_steps=ENCYCLOPEDIA_SCROLL_WHEEL_STEPS,
    swipe_start=ENCYCLOPEDIA_SCROLL_START,
    swipe_end=ENCYCLOPEDIA_SCROLL_END,
    swipe_duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
    post_delay=ENCYCLOPEDIA_SCROLL_POST_DELAY,
)


class OCRHitLike(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def box(self) -> tuple[int, int, int, int]: ...


class ClaimOCRRuntime(Protocol):
    def ocr(self, *, roi: tuple[int, int, int, int] = ..., frame: Frame | None = ...) -> Sequence[OCRHitLike]: ...
    def find_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: tuple[int, int, int, int] = ...,
        frame: Frame | None = ...,
        exact: bool = ...,
    ) -> OCRHitLike | None: ...


class _ReleaseAdapter(Protocol):
    def release(self) -> object: ...


class _HudClaimRuntime(ClaimOCRRuntime, Protocol):
    @property
    def stopped(self) -> bool: ...
    def capture(self) -> Frame: ...
    def sleep(self, seconds: float) -> None: ...
    def click(self, x: int, y: int, /, *, post_delay: float = ...) -> object: ...
    def press_key(self, key: int | str, /, *, post_delay: float = ...) -> object: ...
    def wait_for_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: tuple[int, int, int, int] = ...,
        timeout: float = ...,
    ) -> OCRHitLike | None: ...
    def log(self, text: str, /, *, detail: bool = ...) -> object: ...
    def _use_background_input(self) -> bool: ...


@dataclass(frozen=True)
class _ClaimDriver:
    """Immutable I/O facade unifying direct `Runtime` calls and injected resident-assist callbacks."""

    runtime: ClaimOCRRuntime
    _capture: Callable[[], Frame | None]
    _click: Callable[[int, int, float], bool]
    _scroll: Callable[[int, int, int, int, float], bool] | None
    _swipe: Callable[[int, int, int, int, int, float], bool]
    _sleep: Callable[[float], bool]
    _now: Callable[[], float]
    _stopped: Callable[[], bool]
    _press_key: Callable[[int, float], bool] | None = None
    _use_bg: Callable[[], bool] | None = None

    @classmethod
    def from_runtime(
        cls,
        runtime: ClaimOCRRuntime,
        *,
        capture_fn: Callable[[], Frame | None] | None = None,
        click_fn: Callable[[int, int, float], bool] | None = None,
        scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
        swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
        press_key_fn: Callable[[int, float], bool] | None = None,
        sleep_fn: Callable[[float], bool] | None = None,
        now_fn: Callable[[], float] | None = None,
        is_stopped: Callable[[], bool] | None = None,
    ) -> _ClaimDriver:
        rt: Any = runtime
        cap = capture_fn or (lambda: rt.capture())
        clk = click_fn or (lambda x, y, d: bool(rt.click(x, y, post_delay=d)))
        scr = scroll_fn
        if scr is None and swipe_fn is None and hasattr(rt, "scroll"):
            scr = lambda x, y, dy, st, d: bool(rt.scroll(x, y, dy=dy, steps=st, post_delay=d))
        swp = swipe_fn or (
            lambda x1, y1, x2, y2, dur, d: bool(
                rt.swipe(
                    x1,
                    y1,
                    x2,
                    y2,
                    duration_ms=dur,
                    end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS,
                    post_delay=d,
                )
            )
        )
        pkey = press_key_fn
        use_bg: Callable[[], bool] | None = None
        if pkey is None and hasattr(rt, "press_key"):
            pkey = lambda key, d: bool(rt.press_key(key, post_delay=d))
            bg_fn = getattr(rt, "_use_background_input", None)
            if callable(bg_fn):
                use_bg = lambda: bool(bg_fn())
        if sleep_fn is not None:
            slp = sleep_fn
        elif hasattr(rt, "sleep"):
            slp = lambda s: (rt.sleep(s), True)[1]
        else:
            slp = lambda _s: True
        return cls(
            runtime=runtime,
            _capture=cap,
            _click=clk,
            _scroll=scr,
            _swipe=swp,
            _sleep=slp,
            _now=now_fn or wall_time.monotonic,
            _stopped=is_stopped or (lambda: bool(rt.stopped)),
            _press_key=pkey,
            _use_bg=use_bg,
        )

    @property
    def can_press_key(self) -> bool:
        return self._press_key is not None

    @property
    def use_background_input(self) -> bool:
        return bool(self._use_bg()) if self._use_bg is not None else False

    def capture(self) -> Frame | None:
        return self._capture()

    def click(self, x: int, y: int, delay: float) -> bool:
        return bool(self._click(x, y, delay))

    def viewport(self) -> GameViewport:
        """Geometry of the last capture, or the 16:9 reference when unknown."""
        viewport = getattr(self.runtime, "frame_viewport", None)
        return viewport if isinstance(viewport, GameViewport) else REFERENCE_VIEWPORT

    def horizontal_scale(self) -> float:
        """Horizontal squeeze of the normalized frame this driver is acting on."""
        return self.viewport().horizontal_scale

    def anchor_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return _anchor_roi(roi, self.horizontal_scale())

    def hud_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return _hud_roi(roi, self.horizontal_scale())

    def hud_x(self, x: int) -> int:
        return self.viewport().hud_x(x)

    def scaled_dx(self, dx: int) -> int:
        """A reference-pixel horizontal offset measured on a squeezed frame."""
        return round(dx * self.horizontal_scale())

    def click_hud(self, x: int, y: int, delay: float) -> bool:
        """Click a hard-coded point anchored to the nearest screen edge."""
        return self.click(self.viewport().hud_x(x), y, delay)

    def click_box(self, box: tuple[int, int, int, int], delay: float) -> bool:
        x, y, w, h = box
        return self.click(x + w // 2, y + h // 2, delay)

    def press_key(self, key: int, delay: float) -> bool:
        if self._press_key is None:
            return False
        return bool(self._press_key(int(key), delay))

    def scroll_viewport(self, spec: _ScrollSpec) -> None:
        scrolled = False
        if self._scroll is not None:
            scrolled = bool(
                self._scroll(
                    spec.wheel_pt[0],
                    spec.wheel_pt[1],
                    spec.wheel_delta,
                    spec.wheel_steps,
                    spec.post_delay,
                )
            )
        if not scrolled:
            self._swipe(
                spec.swipe_start[0],
                spec.swipe_start[1],
                spec.swipe_end[0],
                spec.swipe_end[1],
                spec.swipe_duration_ms,
                spec.post_delay,
            )

    def sleep(self, seconds: float) -> bool:
        return self._sleep(seconds) is not False

    def now(self) -> float:
        return float(self._now())

    def stopped(self) -> bool:
        return bool(self._stopped())

    def find_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: tuple[int, int, int, int],
        frame: Frame | None,
        exact: bool = False,
    ) -> OCRHitLike | None:
        return self.runtime.find_text(patterns, roi=roi, frame=frame, exact=exact)

    def log(self, message: str, *, detail: bool = False) -> None:
        log_fn = getattr(self.runtime, "log", None)
        if callable(log_fn):
            log_fn(message, detail=detail)


@lru_cache(maxsize=32)
def _load_bgr_cached(resolved_path: str) -> Frame | None:
    path = Path(resolved_path)
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.ndim != 3:
        return None
    arr = np.ascontiguousarray(raw)
    arr.setflags(write=False)
    return arr


def load_resource_bgr(rel_path: str, *, base_dir: Path | None = None) -> Frame | None:
    """Load and cache a read-only BGR template from `resource/image/<rel_path>` (or `base_dir`)."""
    root = (RESOURCE / "image") if base_dir is None else base_dir
    return _load_bgr_cached(str((root / rel_path).resolve()))


def _pick_untried_badge(
    badges: Sequence[tuple[int, int]],
    tried: Sequence[tuple[int, int]],
    *,
    min_dist: int = 14,
) -> tuple[int, int] | None:
    for pt in badges:
        if all(abs(pt[0] - tb[0]) > min_dist or abs(pt[1] - tb[1]) > min_dist for tb in tried):
            return pt
    return None


class CollectionAssistVision:
    """Cached zero-OCR pre-screen for 足迹手册 and 万象收藏 resident auto-claim."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "ui",
        *,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._horizontal_scale_fn = horizontal_scale_fn
        self._badge_tpl = self._load_bgr("gift_badge.png")

    def horizontal_scale(self) -> float:
        if self._horizontal_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.4, float(self._horizontal_scale_fn())))
        except (TypeError, ValueError):
            return 1.0

    def _load_bgr(self, filename: str) -> Frame | None:
        return load_resource_bgr(filename, base_dir=self._image_root)

    @property
    def ready(self) -> bool:
        return self._badge_tpl is not None

    @property
    def badge_template(self) -> Frame | None:
        return self._badge_tpl

    def scan_gift_badges(self, frame: Frame | None, *, threshold: float = 0.76) -> list[tuple[int, int]]:
        """Run a single deduplicated orange gift-badge scan across the shared UI union ROI."""
        return find_gift_badges_roi(
            frame, self._badge_tpl, BADGE_SCAN_ROI,
            threshold=threshold, horizontal_scale=self.horizontal_scale(),
        )

    def has_footprints_cue(
        self,
        frame: Frame | None,
        *,
        badges: list[tuple[int, int]] | None = None,
        horizontal_scale: float | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 足迹手册 cues (jump arrows or sidebar/daily badges)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        scale = self.horizontal_scale() if horizontal_scale is None else min(1.0, max(0.4, float(horizontal_scale)))
        if has_orange_jump_btn(frame, _anchor_roi(FOOTPRINTS_JUMP_UP_ROI, scale)) or has_orange_jump_btn(
            frame, _anchor_roi(FOOTPRINTS_JUMP_DOWN_ROI, scale)
        ):
            return True
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, _anchor_roi(FOOTPRINTS_SIDEBAR_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(FOOTPRINTS_DAILY_TAB_BADGE_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(FOOTPRINTS_DAILY_REWARD_ROI, scale))
        )

    def has_encyclopedia_cue(
        self,
        frame: Frame | None,
        *,
        badges: list[tuple[int, int]] | None = None,
        horizontal_scale: float | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 万象收藏 cues (main desk, category, or group chests)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        scale = self.horizontal_scale() if horizontal_scale is None else min(1.0, max(0.4, float(horizontal_scale)))
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if all_badges and (
            filter_badges_in_roi(all_badges, _anchor_roi(ENCYCLOPEDIA_MAIN_BADGE_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(ENCYCLOPEDIA_TOP_PILL_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(ENCYCLOPEDIA_MILESTONE_BAR_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(ENCYCLOPEDIA_CAPSULE_ROI, scale))
            or filter_badges_in_roi(all_badges, _anchor_roi(ENCYCLOPEDIA_CONTENT_GIFT_ROI, scale))
        ):
            return True
        return bool(find_encyclopedia_group_gifts(frame, self._badge_tpl, horizontal_scale=scale))

    @staticmethod
    def header_signature(frame: Frame | None, roi: tuple[int, int, int, int]) -> Frame | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (32, 12), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def sig_changed(prev: Frame | None, curr: Frame | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 4.0


def has_reward_popup(runtime: ClaimOCRRuntime, frame: Frame | None, *, include_title: bool = True) -> bool:
    """Whether the page 获得物品 lies over what is claimed here."""
    return shows_reward(frame, scales_of(runtime), RuntimeOps(runtime).read, title=include_title)


def _dismiss_reward_popup(
    driver: _ClaimDriver,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
) -> bool:
    dismissed = False
    for _ in range(4):
        if driver.stopped():
            return dismissed
        frame = driver.capture()
        if frame is None:
            return dismissed
        if has_reward_popup(driver.runtime, frame, include_title=False):
            driver.click(640, 675, 0.55)
            dismissed = True
            continue
        if driver.find_text(screen_anchor, roi=anchor_roi, frame=frame) is not None:
            return dismissed
        driver.click(640, 675, 0.55)
        dismissed = True
    return dismissed


def dismiss_reward_popup(
    runtime: Any,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
    *,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss reward overlays until the underlying screen anchor reappears."""
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        is_stopped=is_stopped,
    )
    return _dismiss_reward_popup(driver, screen_anchor, anchor_roi)


def _dismiss_encyclopedia_reward(driver: _ClaimDriver) -> bool:
    dismissed = False
    for _ in range(4):
        if driver.stopped():
            return dismissed
        frame = driver.capture()
        if frame is None:
            return dismissed
        if has_reward_popup(driver.runtime, frame):
            driver.click(640, 675, 0.65)
            dismissed = True
            continue
        break
    return dismissed


def _wait_daily_orbit_badge(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    max_wait: float = 4.5,
) -> tuple[Frame | None, list[tuple[int, int]]]:
    deadline = driver.now() + max_wait
    prev_frame: Frame | None = None
    quiet_polls = 0
    reward_roi = driver.anchor_roi(FOOTPRINTS_DAILY_REWARD_ROI)
    tab_roi = driver.anchor_roi(FOOTPRINTS_DAILY_TAB_BADGE_ROI)
    anim_roi = driver.anchor_roi(FOOTPRINTS_DAILY_ANIM_ROI)
    frame = driver.capture()
    while not driver.stopped() and frame is not None:
        badges = find_gift_badges_roi(
            frame, badge_tpl, reward_roi, threshold=0.78,
            horizontal_scale=driver.horizontal_scale(),
        )
        if badges:
            return (frame, badges)
        tab_has_badge = bool(find_gift_badges_roi(
            frame, badge_tpl, tab_roi, threshold=0.78,
            horizontal_scale=driver.horizontal_scale(),
        ))
        animating = prev_frame is None or frame_changed(prev_frame, frame, anim_roi)
        if tab_has_badge or animating:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 2:
                return (frame, [])
        if driver.now() >= deadline:
            if tab_has_badge:
                driver.log("「每日」页签显示待领角标，但未在等待时间内检测到右侧奖励气泡角标。", detail=True)
            return (frame, [])
        prev_frame = frame
        if not driver.sleep(0.35):
            return (frame, [])
        frame = driver.capture()
    return (frame, [])


def wait_daily_orbit_badge(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    max_wait: float = 4.5,
    capture_fn: Callable[[], Frame | None] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[Frame | None, list[tuple[int, int]]]:
    """Wait for unread-distance and orbit fill animations on 「每日」 to settle and yield the reward badge."""
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=is_stopped,
    )
    return _wait_daily_orbit_badge(driver, badge_tpl, max_wait=max_wait)


def _claim_footprints_daily_orbit(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    only_if_badged: bool = False,
) -> int:
    frame = driver.capture()
    if frame is None:
        return 0
    daily_tab = driver.find_text(("每日", "デイリー", "毎日"), roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
    if daily_tab is None:
        return 0

    on_daily = (
        driver.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if only_if_badged and not on_daily:
        has_tab_badge = bool(
            find_gift_badges_roi(
                frame, badge_tpl, driver.anchor_roi(FOOTPRINTS_DAILY_TAB_BADGE_ROI),
                threshold=0.78, horizontal_scale=driver.horizontal_scale(),
            )
        )
        if not has_tab_badge:
            return 0

    if not on_daily:
        driver.click_box(daily_tab.box, 0.75)

    claimed_daily = 0
    stall_count = 0
    reward_roi = driver.anchor_roi(FOOTPRINTS_DAILY_REWARD_ROI)
    for round_idx in range(15):
        if driver.stopped():
            break
        wait_sec = 4.8 if round_idx == 0 else 2.4
        frame, badges = _wait_daily_orbit_badge(driver, badge_tpl, max_wait=wait_sec)
        if frame is None or not badges:
            break
        bx, by = badges[0]
        # Reward bubble sits centered to the lower-left of its top-right gift badge
        # (calibrated on 1280x720: badge=(1145, 484), bubble center~(1101, 520)).
        # `bx` is already a squeezed-frame coordinate, so its offset must be squeezed too.
        driver.click(max(driver.hud_x(860), bx - driver.scaled_dx(44)), min(680, by + 36), 0.8)
        dismissed = _dismiss_reward_popup(driver, FOOTPRINTS_HEADER_KEYWORDS, FOOTPRINTS_HEADER_ROI)
        after_frame = driver.capture()
        if after_frame is None:
            break
        after_badges = find_gift_badges_roi(
            after_frame, badge_tpl, reward_roi, threshold=0.78,
            horizontal_scale=driver.horizontal_scale(),
        )
        if dismissed or not after_badges or frame_changed(frame, after_frame, reward_roi):
            claimed_daily += 1
            stall_count = 0
        else:
            stall_count += 1
            if stall_count >= 2:
                break
    return claimed_daily


def claim_footprints_daily_orbit(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    only_if_badged: bool = False,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Switch to 「每日」 tab (when unlocked) and claim all ready orbit reward bubbles."""
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=is_stopped,
    )
    return _claim_footprints_daily_orbit(driver, badge_tpl, only_if_badged=only_if_badged)


def _claim_footprints_current_page(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
) -> tuple[int, int]:
    claimed_perm = 0
    claimed_daily = 0

    frame = driver.capture()
    if frame is None:
        return (0, 0)
    on_daily_initially = (
        driver.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if on_daily_initially:
        if resident_mode:
            claimed_daily += _claim_footprints_daily_orbit(driver, badge_tpl, only_if_badged=False)
            return (claimed_perm, claimed_daily)
        perm_tab = driver.find_text(("常驻", "常設", "恒常"), roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
        if perm_tab is not None:
            driver.click_box(perm_tab.box, 0.7)

    consecutive_jumps = 0
    scroll_steps = 0
    just_scrolled = False
    last_jump_frame: Frame | None = None
    last_scroll_frame: Frame | None = None
    tried_badges: list[tuple[int, int]] = []
    jump_up_roi = driver.anchor_roi(FOOTPRINTS_JUMP_UP_ROI)
    jump_down_roi = driver.anchor_roi(FOOTPRINTS_JUMP_DOWN_ROI)
    cards_roi = driver.anchor_roi(FOOTPRINTS_CARDS_ROI)
    sidebar_roi = driver.anchor_roi(FOOTPRINTS_SIDEBAR_ROI)

    for _ in range(max_rounds):
        if driver.stopped():
            break
        frame = driver.capture()
        if frame is None:
            break
        if resident_mode and driver.find_text(
            FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame
        ) is None:
            if has_reward_popup(driver.runtime, frame):
                _dismiss_reward_popup(driver, FOOTPRINTS_HEADER_KEYWORDS, FOOTPRINTS_HEADER_ROI)
                continue
            break

        # 1. Claim all visible golden 领取 cards first.
        hit = driver.find_text(("领取", "受け取る", "受取"), roi=FOOTPRINTS_CARDS_ROI, frame=frame, exact=True)
        if hit is not None:
            driver.click_box(hit.box, 0.75)
            _dismiss_reward_popup(driver, FOOTPRINTS_HEADER_KEYWORDS, FOOTPRINTS_HEADER_ROI)
            claimed_perm += 1
            consecutive_jumps = 0
            scroll_steps = 0
            just_scrolled = False
            last_jump_frame = None
            last_scroll_frame = None
            tried_badges.clear()
            continue

        # 2. Primary navigation: click right-side floating orange gift jump button (up or down).
        has_up = has_orange_jump_btn(frame, jump_up_roi)
        has_down = has_orange_jump_btn(frame, jump_down_roi)
        jump_stalled = last_jump_frame is not None and not frame_changed(
            last_jump_frame, frame, cards_roi
        )
        if (has_up or has_down) and consecutive_jumps < 5 and not jump_stalled:
            if just_scrolled and has_up:
                pt = FOOTPRINTS_JUMP_UP_PT
            elif has_down:
                pt = FOOTPRINTS_JUMP_DOWN_PT
            else:
                pt = FOOTPRINTS_JUMP_UP_PT
            last_jump_frame = frame
            driver.click_hud(pt[0], pt[1], 0.75)
            consecutive_jumps += 1
            just_scrolled = False
            scroll_steps = 0
            last_scroll_frame = None
            continue

        badges = find_gift_badges_roi(
            frame, badge_tpl, sidebar_roi, threshold=0.78,
            prioritize_sub_x=driver.hud_x(102),
            horizontal_scale=driver.horizontal_scale(),
        )
        if not badges and not (has_up or has_down):
            break

        # 3. Prefer instant zero-inertia mouse wheel scroll over the cards viewport;
        #    fall back to fast ease-out drag + end-hold only if wheel scroll is unavailable.
        can_scroll = scroll_steps < 5 and frame_changed(last_scroll_frame, frame, cards_roi)
        if can_scroll:
            last_scroll_frame = frame
            driver.scroll_viewport(_FOOTPRINTS_SCROLL)
            scroll_steps += 1
            just_scrolled = True
            last_jump_frame = None
            continue

        # 4. Fallback: switch to the next sidebar category/sub-category carrying an orange gift badge.
        next_badge = _pick_untried_badge(badges, tried_badges)
        if next_badge is None:
            break

        bx, by = next_badge
        tried_badges.append(next_badge)
        consecutive_jumps = 0
        scroll_steps = 0
        just_scrolled = False
        last_jump_frame = None
        last_scroll_frame = None
        driver.click(max(driver.hud_x(30), bx - driver.scaled_dx(32)), min(690, by + 20), 0.75)

    if not driver.stopped():
        claimed_daily += _claim_footprints_daily_orbit(driver, badge_tpl, only_if_badged=resident_mode)

    return (claimed_perm, claimed_daily)


def claim_footprints_current_page(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """Claim permanent milestones and daily orbit rewards on an already-open 足迹手册 page.

    In `resident_mode=True`:
    - If the user is on 「每日」, claims daily orbit rewards first without forcing a switch away
      unless permanent badges also exist.
    - Stops immediately if the user leaves 足迹手册.
    - Never closes the page when done.
    """
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        scroll_fn=scroll_fn,
        swipe_fn=swipe_fn,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=is_stopped,
    )
    return _claim_footprints_current_page(
        driver,
        badge_tpl,
        resident_mode=resident_mode,
        max_rounds=max_rounds,
    )


def _encyclopedia_header_text(runtime: ClaimOCRRuntime, frame: Frame | None) -> str | None:
    if frame is None:
        return None
    hit = runtime.find_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return None
    return hit.text


def _is_value_title(text: str) -> bool:
    return any(marker in text for marker in ENCYCLOPEDIA_VALUE_MARKERS)


def is_encyclopedia_main_header(runtime: ClaimOCRRuntime, frame: Frame | None) -> bool:
    """Return True only on the 万象收藏 main desk header (never on the 万象收藏值 sub-page)."""
    text = _encyclopedia_header_text(runtime, frame)
    return text is not None and not _is_value_title(text)


def is_encyclopedia_value_header(runtime: ClaimOCRRuntime, frame: Frame | None) -> bool:
    """Return True on the 万象收藏值 milestone sub-page header."""
    text = _encyclopedia_header_text(runtime, frame)
    return text is not None and _is_value_title(text)


def _frame_animating(prev: Frame | None, curr: Frame) -> bool:
    """Detect full-screen transitions or localized progress-bar animations on settlement screens."""
    if prev is None or prev.shape != curr.shape:
        return True
    fh, fw = curr.shape[:2]
    margin_x = min(40, fw // 10)
    margin_y = min(40, fh // 10)
    a = prev[margin_y : fh - margin_y, margin_x : fw - margin_x]
    b = curr[margin_y : fh - margin_y, margin_x : fw - margin_x]
    if a.size == 0:
        return False
    diff = cv2.absdiff(a, b)
    if float(np.mean(diff)) > 1.0:
        return True
    max_ch = np.max(diff, axis=2)
    return int(np.count_nonzero(max_ch > 20)) >= 150


def _find_encyclopedia_settle_confirm(runtime: ClaimOCRRuntime, frame: Frame | None) -> OCRHitLike | None:
    if frame is None or frame.ndim != 3:
        return None
    confirm_roi = ENCYCLOPEDIA_SETTLE_CONFIRM_ROI
    return runtime.find_text("确认", roi=confirm_roi, frame=frame, exact=True)


def _find_encyclopedia_settle_skip(runtime: ClaimOCRRuntime, frame: Frame | None) -> OCRHitLike | None:
    if frame is None or frame.ndim != 3:
        return None
    skip_roi = ENCYCLOPEDIA_SETTLE_SKIP_ROI
    return runtime.find_text(ENCYCLOPEDIA_SETTLE_SKIP_KEYWORDS, roi=skip_roi, frame=frame)


def _find_encyclopedia_settle_card(runtime: ClaimOCRRuntime, frame: Frame | None) -> OCRHitLike | None:
    if frame is None or frame.ndim != 3:
        return None
    card_roi = ENCYCLOPEDIA_SETTLE_CARD_ROI
    return runtime.find_text(ENCYCLOPEDIA_SETTLE_CARD_KEYWORDS, roi=card_roi, frame=frame)


def _skip_encyclopedia_settle_record(
    driver: _ClaimDriver,
    frame: Frame,
    *,
    skip_hit: OCRHitLike | None,
    card_hit: OCRHitLike | None,
    attempt: int,
) -> str:
    """Skip the per-record breakdown screen via Esc or top-right 「跳过」 button."""
    prefer_esc = driver.can_press_key and not driver.use_background_input
    if prefer_esc:
        if attempt % 2 == 0 and driver.press_key(27, 0.85):
            return "按 Esc "
        if skip_hit is not None:
            driver.click_box(skip_hit.box, 0.85)
            return "点击「跳过」"
        if attempt >= 3 and card_hit is not None and "下一个" in card_hit.text:
            driver.click_box(card_hit.box, 0.85)
            return "点击「下一个」"
        sx, sy = ENCYCLOPEDIA_SETTLE_SKIP_PT
        driver.click_hud(sx, sy, 0.85)
        return "点击右上角跳过区域"

    # Background mode or callers without key-input support: prefer clicking 「跳过」 directly.
    if skip_hit is not None and (not driver.can_press_key or attempt % 2 == 0):
        driver.click_box(skip_hit.box, 0.85)
        return "点击「跳过」"
    if driver.can_press_key and driver.press_key(27, 0.85):
        return "按 Esc "
    if card_hit is not None and "下一个" in card_hit.text and attempt >= 2:
        driver.click_box(card_hit.box, 0.85)
        return "点击「下一个」"
    sx, sy = ENCYCLOPEDIA_SETTLE_SKIP_PT
    driver.click_hud(sx, sy, 0.85)
    return "点击右上角跳过区域"


def _settle_encyclopedia_value_intro(driver: _ClaimDriver, *, max_wait: float = 15.0) -> Frame | None:
    """Advance through new-record tally splash, per-record 「跳过」 cards, and 「确认」 until 万象收藏值 is ready."""
    deadline = driver.now() + max_wait
    prev_frame: Frame | None = None
    quiet_polls = 0
    splash_polls = 0
    splash_clicks = 0
    skip_attempts = 0
    confirm_clicks = 0

    frame = driver.capture()
    while not driver.stopped() and frame is not None:
        if _encyclopedia_header_text(driver.runtime, frame) is not None:
            return frame
        if has_reward_popup(driver.runtime, frame):
            _dismiss_encyclopedia_reward(driver)
            prev_frame = None
            quiet_polls = 0
            splash_polls = 0
            frame = driver.capture()
            continue

        confirm_hit = _find_encyclopedia_settle_confirm(driver.runtime, frame)
        if confirm_hit is not None and confirm_clicks < 4:
            driver.click_box(confirm_hit.box, 0.9)
            confirm_clicks += 1
            driver.log("检测到万象收藏值新增记录结算界面，已自动点击「确认」。", detail=True)
            prev_frame = None
            quiet_polls = 0
            splash_polls = 0
            frame = driver.capture()
            continue

        skip_hit = _find_encyclopedia_settle_skip(driver.runtime, frame)
        card_hit = None if skip_hit is not None else _find_encyclopedia_settle_card(driver.runtime, frame)
        if (skip_hit is not None or card_hit is not None) and skip_attempts < 6:
            mode = _skip_encyclopedia_settle_record(
                driver,
                frame,
                skip_hit=skip_hit,
                card_hit=card_hit,
                attempt=skip_attempts,
            )
            skip_attempts += 1
            driver.log(f"检测到万象收藏值单条记录结算界面，已自动{mode}跳过。", detail=True)
            prev_frame = None
            quiet_polls = 0
            splash_polls = 0
            frame = driver.capture()
            continue

        splash_roi = ENCYCLOPEDIA_SETTLE_TEXT_ROI
        splash_hit = driver.find_text(
            ENCYCLOPEDIA_SETTLE_KEYWORDS,
            roi=splash_roi,
            frame=frame,
        )
        if splash_hit is not None:
            quiet_polls = 0
            # The splash screen displays continuously glowing stars/particles at the bottom,
            # so advance after brief dwell instead of waiting for full-screen pixel stillness.
            splash_polls += 1
            if splash_polls >= 3 and splash_clicks < 6:
                fh, fw = frame.shape[:2]
                driver.click(fw // 2, min(fh - 40, 660), 0.75)
                splash_clicks += 1
                splash_polls = 0
                driver.log("检测到万象收藏值新增记录提示界面，已自动点击继续。", detail=True)
                prev_frame = None
                frame = driver.capture()
                continue
        else:
            splash_polls = 0
            animating = prev_frame is not None and _frame_animating(prev_frame, frame)
            if animating or prev_frame is None:
                quiet_polls = 0
            else:
                quiet_polls += 1
                if quiet_polls >= 4:
                    return frame

        if driver.now() >= deadline:
            return frame
        prev_frame = frame
        if not driver.sleep(0.35):
            return frame
        frame = driver.capture()
    return frame


def _return_to_encyclopedia_main(
    driver: _ClaimDriver,
    *,
    return_delay: float = 0.8,
    handle_settle_confirm: bool = False,
) -> None:
    esc_tried = False
    skip_attempts = 0
    for _ in range(4):
        if driver.stopped():
            break
        frame = driver.capture()
        if frame is None or is_encyclopedia_main_header(driver.runtime, frame):
            break
        if handle_settle_confirm:
            if has_reward_popup(driver.runtime, frame):
                _dismiss_encyclopedia_reward(driver)
                continue
            if not is_encyclopedia_value_header(driver.runtime, frame):
                confirm_hit = _find_encyclopedia_settle_confirm(driver.runtime, frame)
                if confirm_hit is not None:
                    driver.click_box(confirm_hit.box, 0.9)
                    continue
                skip_hit = _find_encyclopedia_settle_skip(driver.runtime, frame)
                card_hit = None if skip_hit is not None else _find_encyclopedia_settle_card(driver.runtime, frame)
                if (skip_hit is not None or card_hit is not None) and skip_attempts < 3:
                    _skip_encyclopedia_settle_record(
                        driver,
                        frame,
                        skip_hit=skip_hit,
                        card_hit=card_hit,
                        attempt=skip_attempts,
                    )
                    skip_attempts += 1
                    continue
            if not esc_tried and driver.can_press_key and not driver.use_background_input:
                esc_tried = True
                if driver.press_key(27, return_delay):
                    continue
        rx, ry = ENCYCLOPEDIA_RETURN_PT
        driver.click_hud(rx, ry, return_delay)


def _claim_encyclopedia_collection_value_page(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    return_to_main: bool = True,
    max_settle_wait: float = 15.0,
) -> int:
    claimed = 0
    resettle_count = 0
    post_claim_settle_left = 0
    entry_anim_waits_left = 8
    quiet_empty_polls = 0
    prev_frame: Frame | None = None
    left_page = False
    frame = _settle_encyclopedia_value_intro(driver, max_wait=max_settle_wait)
    for step in range(28):
        if driver.stopped():
            break
        if step > 0:
            frame = driver.capture()
        if frame is None:
            break
        header_text = _encyclopedia_header_text(driver.runtime, frame)
        if header_text is not None and not _is_value_title(header_text):
            break
        if has_reward_popup(driver.runtime, frame):
            _dismiss_encyclopedia_reward(driver)
            prev_frame = None
            continue
        in_value_hdr = header_text is not None and _is_value_title(header_text)
        if not in_value_hdr:
            confirm_hit = _find_encyclopedia_settle_confirm(driver.runtime, frame)
            if confirm_hit is not None:
                driver.click_box(confirm_hit.box, 0.9)
                frame = _settle_encyclopedia_value_intro(driver, max_wait=max_settle_wait)
                prev_frame = None
                quiet_empty_polls = 0
                continue
            is_settle_screen = (
                _find_encyclopedia_settle_skip(driver.runtime, frame) is not None
                or _find_encyclopedia_settle_card(driver.runtime, frame) is not None
                or driver.find_text(
                    ENCYCLOPEDIA_SETTLE_KEYWORDS,
                    roi=ENCYCLOPEDIA_SETTLE_TEXT_ROI,
                    frame=frame,
                )
                is not None
            )
            if is_settle_screen:
                if resettle_count < 2:
                    resettle_count += 1
                    frame = _settle_encyclopedia_value_intro(driver, max_wait=max_settle_wait)
                    prev_frame = None
                    quiet_empty_polls = 0
                    continue
                break
            if post_claim_settle_left > 0:
                post_claim_settle_left -= 1
                prev_frame = frame
                if not driver.sleep(0.35):
                    break
                continue
            left_page = True
            break
        fh = frame.shape[0]
        claim_roi = (100, 90, 1080, 600)
        badge_roi = driver.anchor_roi((80, 90, 1120, 600))
        hit = driver.find_text(
            ("一键领取", "全部领取", "领取全部", "领取奖励", "领取", *JA_ENCYCLOPEDIA_CLAIMS),
            roi=claim_roi,
            frame=frame,
            exact=True,
        )
        if hit is not None:
            driver.click_box(hit.box, 0.75)
            _dismiss_encyclopedia_reward(driver)
            claimed += 1
            post_claim_settle_left = 2
            quiet_empty_polls = 0
            prev_frame = frame
            continue
        badges = find_gift_badges_roi(
            frame, badge_tpl, badge_roi, threshold=0.76,
            horizontal_scale=driver.horizontal_scale(),
        )
        if badges:
            bx, by = badges[0]
            driver.click(max(driver.hud_x(60), bx - driver.scaled_dx(24)), min(fh - 35, by + 20), 0.75)
            _dismiss_encyclopedia_reward(driver)
            claimed += 1
            post_claim_settle_left = 2
            quiet_empty_polls = 0
            prev_frame = frame
            continue
        if post_claim_settle_left > 0 and (
            post_claim_settle_left == 2 or _frame_animating(prev_frame, frame)
        ):
            post_claim_settle_left -= 1
            prev_frame = frame
            if not driver.sleep(0.35):
                break
            continue
        if claimed == 0:
            # Right after skipping the new-record breakdown intro, the 万象收藏值 header
            # can appear before the milestone cards and 领取 button finish fading/sliding in.
            animating = prev_frame is None or _frame_animating(prev_frame, frame)
            if animating:
                quiet_empty_polls = 0
                if entry_anim_waits_left > 0:
                    entry_anim_waits_left -= 1
                    prev_frame = frame
                    if not driver.sleep(0.35):
                        break
                    continue
            else:
                quiet_empty_polls += 1
                if quiet_empty_polls < 2:
                    prev_frame = frame
                    if not driver.sleep(0.35):
                        break
                    continue
        break

    if return_to_main and not left_page:
        _return_to_encyclopedia_main(driver, return_delay=0.75, handle_settle_confirm=True)
    return claimed


def claim_encyclopedia_collection_value_page(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    press_key_fn: Callable[[int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
    max_settle_wait: float = 15.0,
) -> int:
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        press_key_fn=press_key_fn,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=is_stopped,
    )
    return _claim_encyclopedia_collection_value_page(
        driver,
        badge_tpl,
        return_to_main=return_to_main,
        max_settle_wait=max_settle_wait,
    )


def _claim_encyclopedia_content_badge(driver: _ClaimDriver, badge_pt: tuple[int, int]) -> None:
    bx, by = badge_pt
    driver.click(max(driver.hud_x(70), bx - driver.scaled_dx(16)), min(605, by + 16), 0.8)
    if _dismiss_encyclopedia_reward(driver):
        return
    post_frame = driver.capture()
    if post_frame is None:
        return
    claim_btn = driver.find_text(
        ("一键领取", "领取奖励", "领取", *JA_ENCYCLOPEDIA_CLAIMS),
        roi=(100, 90, 1080, 600),
        frame=post_frame,
        exact=True,
    )
    if claim_btn is not None:
        driver.click_box(claim_btn.box, 0.8)
        _dismiss_encyclopedia_reward(driver)


def _claim_encyclopedia_group_gift(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    gift_pt: tuple[int, int],
    *,
    before_frame: Frame,
    group_roi: tuple[int, int, int, int],
) -> str:
    """Click the center of a large right-column group gift chest or floating gift jump button.

    Returns:
        ``"claimed"`` when a reward popup / claim button was resolved or the chest cleared in-place;
        ``"scrolled"`` when the click activated a floating jump button that scrolled the list;
        ``"noop"`` when nothing visibly changed.
    """
    gx, gy = gift_pt
    driver.click(gx, gy, 0.8)
    if _dismiss_encyclopedia_reward(driver):
        return "claimed"
    post_frame = driver.capture()
    if post_frame is None:
        return "noop"
    claim_btn = driver.find_text(
        ("一键领取", "领取奖励", "领取", *JA_ENCYCLOPEDIA_CLAIMS),
        roi=(100, 90, 1080, 600),
        frame=post_frame,
        exact=True,
    )
    if claim_btn is not None:
        driver.click_box(claim_btn.box, 0.8)
        _dismiss_encyclopedia_reward(driver)
        return "claimed"
    if frame_changed(before_frame, post_frame, driver.anchor_roi(ENCYCLOPEDIA_SCROLL_DIFF_ROI)):
        return "scrolled"
    after_gifts = find_encyclopedia_group_gifts(
        post_frame, badge_tpl, roi=group_roi, horizontal_scale=driver.horizontal_scale(),
    )
    if all(abs(pt[0] - gx) > 22 or abs(pt[1] - gy) > 22 for pt in after_gifts):
        return "claimed"
    return "noop"


def _find_next_encyclopedia_top_tab(
    frame: Frame,
    badge_tpl: Frame | None,
    tried_tabs: Sequence[int],
    *,
    horizontal_scale: float = 1.0,
) -> tuple[bool, tuple[int, int] | None]:
    top_badges = find_gift_badges_roi(
        frame, badge_tpl, _anchor_roi(ENCYCLOPEDIA_TOP_PILL_ROI, horizontal_scale), threshold=0.76,
        horizontal_scale=horizontal_scale,
    )
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    selected_has_badge = False
    next_tab: tuple[int, int] | None = None
    for bx, by in top_badges:
        tab_x = max(_panel_x(360, scale), bx - round(18 * scale))
        tab_y = max(44, min(62, by + 20))
        if is_encyclopedia_top_tab_selected(frame, tab_x, scale):
            selected_has_badge = True
            continue
        if next_tab is None and all(abs(tab_x - tx) > round(22 * scale) for tx in tried_tabs):
            next_tab = (tab_x, tab_y)
    return (selected_has_badge, next_tab)


def _claim_encyclopedia_category_page(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    return_to_main: bool = True,
) -> int:
    claimed = 0
    tried_tabs: list[int] = []
    tried_content_badges: list[tuple[int, int]] = []
    tried_group_gifts: list[tuple[int, int]] = []
    group_jump_count = 0
    bar_badge_attempts: dict[tuple[int, int], int] = {}
    expanded_bar_this_tab = False
    bar_settle_polls_left = 0
    prev_bar_frame: Frame | None = None
    scroll_steps = 0
    last_scroll_frame: Frame | None = None

    for _ in range(50):
        if driver.stopped():
            break
        frame = driver.capture()
        if frame is None or is_encyclopedia_main_header(driver.runtime, frame):
            break
        if has_reward_popup(driver.runtime, frame):
            _dismiss_encyclopedia_reward(driver)
            continue

        # 1. Expanded bottom milestone bar -> click golden ticket circle center (bottom-left of badge).
        bar_expanded = is_encyclopedia_bar_expanded(frame, driver.horizontal_scale())
        if bar_expanded:
            bar_badges = find_gift_badges_roi(
                frame, badge_tpl, driver.anchor_roi(ENCYCLOPEDIA_MILESTONE_BAR_ROI), threshold=0.76,
                horizontal_scale=driver.horizontal_scale(),
            )
            untried_bar = next(
                (pt for pt in bar_badges if bar_badge_attempts.get((pt[0] // 16, pt[1] // 16), 0) < 2),
                None,
            )
            if untried_bar is not None:
                bar_settle_polls_left = 0
                prev_bar_frame = None
                bx, by = untried_bar
                bucket = (bx // 16, by // 16)
                attempt = bar_badge_attempts.get(bucket, 0) + 1
                bar_badge_attempts[bucket] = attempt
                driver.click(
                    max(driver.hud_x(80), bx - driver.scaled_dx(24)), min(690, by + 20), 0.8,
                )
                dismissed = _dismiss_encyclopedia_reward(driver)
                if dismissed:
                    bar_badge_attempts.pop(bucket, None)
                    claimed += 1
                elif attempt == 1:
                    claimed += 1
                continue
            if bar_settle_polls_left > 0 and frame_changed(
                prev_bar_frame, frame, driver.anchor_roi(ENCYCLOPEDIA_MILESTONE_BAR_ROI)
            ):
                prev_bar_frame = frame
                bar_settle_polls_left -= 1
                if not driver.sleep(0.25):
                    break
                continue
            bar_settle_polls_left = 0
            prev_bar_frame = None
        else:
            if bar_settle_polls_left > 0:
                prev_bar_frame = frame
                bar_settle_polls_left -= 1
                if not driver.sleep(0.25):
                    break
                continue
            # Only expand the collapsed bottom-left 收集度 capsule immediately when the capsule
            # itself displays an orange gift badge (avoids needlessly expanding an empty tab).
            capsule_badges = find_gift_badges_roi(
                frame, badge_tpl, driver.anchor_roi(ENCYCLOPEDIA_CAPSULE_ROI), threshold=0.76,
                horizontal_scale=driver.horizontal_scale(),
            )
            if capsule_badges:
                expanded_bar_this_tab = True
                bar_settle_polls_left = 2
                prev_bar_frame = frame
                driver.click_hud(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue

        # 2. Content-area gift icons carrying an orange gift badge (covers both far-right per-group
        #    chests at x~=1140 and multi-column grid cards such as 服饰->套装 across all 6 columns).
        content_badges = find_gift_badges_roi(
            frame, badge_tpl, driver.anchor_roi(ENCYCLOPEDIA_CONTENT_GIFT_ROI), threshold=0.76,
            horizontal_scale=driver.horizontal_scale(),
        )
        untried_content = _pick_untried_badge(content_badges, tried_content_badges)
        if untried_content is not None:
            tried_content_badges.append(untried_content)
            _claim_encyclopedia_content_badge(driver, untried_content)
            claimed += 1
            continue

        # 2b. Large right-column per-group reward chests (orange gift + '!') and floating orange
        #     gift jump buttons — click their circular center directly instead of applying a corner offset.
        group_roi = _encyclopedia_group_gift_roi(frame, driver.horizontal_scale())
        group_gifts = find_encyclopedia_group_gifts(
            frame, badge_tpl, roi=group_roi, horizontal_scale=driver.horizontal_scale(),
        )
        untried_group = _pick_untried_badge(group_gifts, tried_group_gifts, min_dist=22)
        if untried_group is not None:
            outcome = _claim_encyclopedia_group_gift(
                driver,
                badge_tpl,
                untried_group,
                before_frame=frame,
                group_roi=group_roi,
            )
            if outcome == "claimed":
                tried_group_gifts.append(untried_group)
                claimed += 1
                group_jump_count = 0
                continue
            if outcome == "scrolled" and group_jump_count < 8:
                group_jump_count += 1
                tried_group_gifts.clear()
                tried_content_badges.clear()
                last_scroll_frame = None
                continue
            tried_group_gifts.append(untried_group)
            continue

        # 3. Top center sub-tab pill for sub-tabs carrying an orange gift badge.
        selected_has_badge, next_tab = _find_next_encyclopedia_top_tab(
            frame, badge_tpl, tried_tabs, horizontal_scale=driver.horizontal_scale(),
        )

        # 4. If the currently active sub-tab itself still carries a badge (e.g., capsule badge
        #    missed or set/group reward lies below the fold or behind the bottom-left capsule),
        #    try expanding 收集度 once, then scroll all the way to the bottom until content stops moving.
        if selected_has_badge:
            if (
                not bar_expanded
                and not expanded_bar_this_tab
                and driver.find_text(("收集度", "収集度"), roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            ):
                expanded_bar_this_tab = True
                bar_settle_polls_left = 2
                prev_bar_frame = frame
                driver.click_hud(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue
            if scroll_steps < ENCYCLOPEDIA_MAX_SCROLL_STEPS and frame_changed(
                last_scroll_frame, frame, driver.anchor_roi(ENCYCLOPEDIA_SCROLL_DIFF_ROI)
            ):
                last_scroll_frame = frame
                driver.scroll_viewport(_ENCYCLOPEDIA_SCROLL)
                scroll_steps += 1
                tried_content_badges.clear()
                tried_group_gifts.clear()
                continue

        if next_tab is not None:
            tried_tabs.append(next_tab[0])
            tried_content_badges.clear()
            tried_group_gifts.clear()
            group_jump_count = 0
            bar_badge_attempts.clear()
            expanded_bar_this_tab = False
            bar_settle_polls_left = 0
            prev_bar_frame = None
            scroll_steps = 0
            last_scroll_frame = None
            driver.click(next_tab[0], next_tab[1], 0.85)
            continue

        break

    if return_to_main:
        _return_to_encyclopedia_main(driver, return_delay=0.8)
    return claimed


def claim_encyclopedia_category_page(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    press_key_fn: Callable[[int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        scroll_fn=scroll_fn,
        swipe_fn=swipe_fn,
        press_key_fn=press_key_fn,
        sleep_fn=sleep_fn,
        is_stopped=is_stopped,
    )
    return _claim_encyclopedia_category_page(driver, badge_tpl, return_to_main=return_to_main)


def _claim_encyclopedia_main_page(
    driver: _ClaimDriver,
    badge_tpl: Frame | None,
    *,
    resident_mode: bool = False,
) -> int:
    claimed = 0
    tried_main_targets: set[str] = set()
    for _ in range(8):
        if driver.stopped():
            break
        frame = driver.capture()
        if frame is None:
            break
        if not is_encyclopedia_main_header(driver.runtime, frame):
            if resident_mode:
                break
            driver.click_hud(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8)
            continue
        badges = find_gift_badges_roi(
            frame, badge_tpl, driver.anchor_roi(ENCYCLOPEDIA_MAIN_BADGE_ROI), threshold=0.76,
            horizontal_scale=driver.horizontal_scale(),
        )
        next_target: tuple[str, int, int] | None = None
        for bx, by in badges:
            name, tx, ty = encyclopedia_main_target(bx, by, driver.horizontal_scale())
            key = f"{name}:{tx // 20}:{ty // 20}"
            if key not in tried_main_targets:
                tried_main_targets.add(key)
                next_target = (name, tx, ty)
                break
        if next_target is None:
            break

        name, tx, ty = next_target
        driver.click(tx, ty, 0.95)
        if name == "当前收藏值":
            claimed += _claim_encyclopedia_collection_value_page(driver, badge_tpl, return_to_main=True)
        else:
            claimed += _claim_encyclopedia_category_page(driver, badge_tpl, return_to_main=True)
    return claimed


def claim_encyclopedia_main_page(
    runtime: Any,
    badge_tpl: Frame | None,
    *,
    resident_mode: bool = False,
    capture_fn: Callable[[], Frame | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    press_key_fn: Callable[[int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Claim all badged categories & collection-value rewards from 万象收藏 main desk."""
    driver = _ClaimDriver.from_runtime(
        runtime,
        capture_fn=capture_fn,
        click_fn=click_fn,
        scroll_fn=scroll_fn,
        swipe_fn=swipe_fn,
        press_key_fn=press_key_fn,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=is_stopped,
    )
    return _claim_encyclopedia_main_page(driver, badge_tpl, resident_mode=resident_mode)


FOOTPRINTS_CLAIM_MODE_REALTIME: Literal["realtime"] = "realtime"
FOOTPRINTS_CLAIM_MODE_SCHEDULED: Literal["scheduled"] = "scheduled"
FOOTPRINTS_CLAIM_MODE_PERIODIC: Literal["periodic"] = "periodic"
FootprintsClaimMode = Literal["realtime", "scheduled", "periodic"]
DEFAULT_FOOTPRINTS_CLAIM_TIME = "05:50"
DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES = 60
SUPPORTED_FOOTPRINTS_PERIODIC_INTERVALS: tuple[int, ...] = (30, 60)
DEFAULT_FOOTPRINTS_SCHEDULED_MAX_RETRIES = 3
DEFAULT_FOOTPRINTS_SCHEDULED_RETRY_COOLDOWN_S = 60.0
FOOTPRINTS_SCHEDULED_STATE_KEY = "fishing_footprints_scheduled_claim"
FOOTPRINTS_PERIODIC_STATE_KEY = "fishing_footprints_periodic_claim"
_FOOTPRINTS_PRE_RESET_HOUR = 5
_FOOTPRINTS_PRE_RESET_MINUTE = 50
_FOOTPRINTS_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def normalize_footprints_claim_mode(raw: object) -> FootprintsClaimMode:
    """Normalize fishing footprints claim mode to `'realtime'` (default), `'scheduled'`, or `'periodic'`."""
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned == FOOTPRINTS_CLAIM_MODE_SCHEDULED:
            return FOOTPRINTS_CLAIM_MODE_SCHEDULED
        if cleaned == FOOTPRINTS_CLAIM_MODE_PERIODIC:
            return FOOTPRINTS_CLAIM_MODE_PERIODIC
    return FOOTPRINTS_CLAIM_MODE_REALTIME


def normalize_footprints_periodic_interval(raw: object) -> int:
    """Normalize periodic Footprints claim interval to `60` (hourly, default) or `30` (half-hourly)."""
    if raw is None or isinstance(raw, bool):
        return DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES
    if isinstance(raw, int):
        return raw if raw in SUPPORTED_FOOTPRINTS_PERIODIC_INTERVALS else DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES
    if isinstance(raw, float):
        if raw.is_integer() and int(raw) in SUPPORTED_FOOTPRINTS_PERIODIC_INTERVALS:
            return int(raw)
        return DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in ("30", "30m", "half_hourly", "half_hour"):
            return 30
        if cleaned in ("60", "60m", "hourly", "hour"):
            return 60
    return DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES


def parse_footprints_claim_time(raw: object) -> tuple[int, int, bool]:
    """Parse an `HH:MM` scheduled claim time; returns `(hour, minute, is_valid)`.

    Missing/empty input falls back to `DEFAULT_FOOTPRINTS_CLAIM_TIME` with `is_valid=True`
    so legacy configs do not emit spurious warnings. Invalid values fall back to `05:50`
    with `is_valid=False`.
    """
    if raw is None:
        return (5, 50, True)
    if not isinstance(raw, str):
        return (5, 50, False)
    cleaned = raw.strip().replace("：", ":")
    if not cleaned:
        return (5, 50, True)
    match = _FOOTPRINTS_TIME_RE.match(cleaned)
    if match is None:
        return (5, 50, False)
    hour = int(match.group(1))
    minute = int(match.group(2))
    if not (0 <= hour < 24 and 0 <= minute < 60):
        return (5, 50, False)
    return (hour, minute, True)


def format_footprints_claim_time(hour: int, minute: int) -> str:
    return f"{int(hour):02d}:{int(minute):02d}"


def scheduled_claim_trigger_at(hour: int, minute: int, now: datetime | None = None) -> datetime:
    """Map `(hour, minute)` onto the active `[06:00, next 06:00)` server game day."""
    day_start = server_day_start(now)
    target_day = day_start + timedelta(days=1) if hour < DAILY_RESET_HOUR else day_start
    return target_day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def _pre_reset_slot_for_day(day_start: datetime) -> datetime:
    """Return the `05:50` pre-reset final catch-up timestamp for the game day starting at `day_start`."""
    return (day_start + timedelta(days=1)).replace(
        hour=_FOOTPRINTS_PRE_RESET_HOUR,
        minute=_FOOTPRINTS_PRE_RESET_MINUTE,
        second=0,
        microsecond=0,
    )


def format_periodic_slot_key(slot_dt: datetime) -> str:
    """Format a periodic slot timestamp as a lexicographically ordered server time key (`YYYY-MM-DDTHH:MM`)."""
    return server_now(slot_dt).strftime("%Y-%m-%dT%H:%M")


def is_periodic_pre_reset_slot(slot_dt: datetime) -> bool:
    """Return True if `slot_dt` is the `05:50` pre-reset final catch-up slot."""
    dt = server_now(slot_dt)
    return dt.hour == _FOOTPRINTS_PRE_RESET_HOUR and dt.minute == _FOOTPRINTS_PRE_RESET_MINUTE


def periodic_latest_slot_at(
    now: datetime | None = None,
    interval_minutes: int = DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES,
) -> datetime:
    """Return the latest natural periodic boundary `<= now` in the active server game day.

    Within each `[06:00, next 06:00)` game day, the ordered slots are every `interval_minutes`
    (`60` -> on the hour, `30` -> on the hour and half-hour) plus the `05:50` pre-reset catch-up slot.
    """
    cur = server_now(now)
    interval = normalize_footprints_periodic_interval(interval_minutes)
    day_start = server_day_start(cur)
    pre_reset = _pre_reset_slot_for_day(day_start)
    if cur >= pre_reset:
        return pre_reset
    elapsed_minutes = int((cur - day_start).total_seconds() // 60)
    slot_offset = (elapsed_minutes // interval) * interval
    return day_start + timedelta(minutes=slot_offset)


def periodic_next_slot_after(
    now: datetime | None = None,
    interval_minutes: int = DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES,
    *,
    inclusive: bool = False,
) -> datetime:
    """Return the earliest periodic boundary `>= now` (`inclusive=True`) or `> now` (`inclusive=False`).

    Used to anchor session startup:
    - Starting at `20:17` aligns to `21:00` (60m) or `20:30` (30m), never treating past `20:00` as due.
    - Starting at exact boundary second `00` (e.g. `21:00:00`) matches that boundary (`inclusive=True`).
    - Starting at `05:35` aligns to the `05:50` pre-reset catch-up slot.
    """
    cur = server_now(now)
    interval = normalize_footprints_periodic_interval(interval_minutes)
    latest = periodic_latest_slot_at(cur, interval)
    if inclusive and cur == latest:
        return latest
    day_start = server_day_start(cur)
    pre_reset = _pre_reset_slot_for_day(day_start)
    if latest >= pre_reset:
        return day_start + timedelta(days=1)
    candidate = latest + timedelta(minutes=interval)
    if candidate > pre_reset:
        return pre_reset
    return candidate


def normalize_footprints_account_key(account_key: str | None) -> str:
    """Normalize an account key (`CN:<digits>`, arbitrary non-empty UID, or `'default'`)."""
    raw = str(account_key or "").strip()
    if not raw or raw == "default":
        return "default"
    if raw.startswith("CN:"):
        digits = raw[3:].strip()
        if digits and len(digits) <= 32 and digits.isascii() and digits.isdigit():
            return f"CN:{digits}"
        return "default"
    if 6 <= len(raw) <= 32 and raw.isascii() and raw.isdigit():
        return f"CN:{raw}"
    return raw


def _resolve_footprints_account_key(state: Mapping[str, object], account_key: str | None) -> str:
    if account_key is not None:
        return normalize_footprints_account_key(account_key)
    raw_current: object = state.get("current_uid")
    if isinstance(raw_current, str) and raw_current.strip():
        return normalize_footprints_account_key(raw_current)
    return "default"


def _extract_scheduled_claim_done(bucket: object, day_key: str) -> bool:
    if not isinstance(bucket, dict):
        return False
    records: object = bucket.get(FOOTPRINTS_SCHEDULED_STATE_KEY)
    if not isinstance(records, dict):
        return False
    entry: object = records.get(day_key)
    if isinstance(entry, dict):
        return str(entry.get("status", "done")) == "done"
    return bool(entry)


def _check_persisted_scheduled_claim(
    *,
    day_key: str,
    account_key: str | None = None,
    root: Path | None = None,
) -> tuple[bool, str]:
    acct_state = load_account_state(root)
    target_account = _resolve_footprints_account_key(acct_state, account_key)
    raw_accounts: object = acct_state.get("accounts")
    if not isinstance(raw_accounts, dict):
        return (False, target_account)
    if _extract_scheduled_claim_done(raw_accounts.get(target_account), day_key):
        return (True, target_account)
    if target_account.startswith("CN:") and _extract_scheduled_claim_done(
        raw_accounts.get(target_account[3:]), day_key
    ):
        return (True, target_account)
    return (False, target_account)


def is_scheduled_footprints_claimed_today(
    *,
    day_key: str | None = None,
    account_key: str | None = None,
    root: Path | None = None,
    server_now_fn: Callable[[], datetime] = server_now,
) -> bool:
    """Return True if the account has already completed today's scheduled Footprints claim."""
    target_day = day_key or server_day_key(server_now_fn())
    done, _ = _check_persisted_scheduled_claim(
        day_key=target_day,
        account_key=account_key,
        root=root,
    )
    return done


def record_scheduled_footprints_claimed(
    *,
    day_key: str | None = None,
    account_key: str | None = None,
    scheduled_time: str = DEFAULT_FOOTPRINTS_CLAIM_TIME,
    claimed_perm: int = 0,
    claimed_daily: int = 0,
    root: Path | None = None,
    server_now_fn: Callable[[], datetime] = server_now,
) -> str:
    """Atomically persist today's scheduled Footprints claim completion under the account bucket."""
    cur_dt = server_now(server_now_fn())
    target_day = day_key or server_day_key(cur_dt)
    with account_state_lock(root):
        acct_state = load_account_state(root)
        target_account = _resolve_footprints_account_key(acct_state, account_key)
        raw_accounts: object = acct_state.get("accounts")
        accounts: dict[str, object] = (
            {str(k): v for k, v in raw_accounts.items()} if isinstance(raw_accounts, dict) else {}
        )
        acct_state["accounts"] = accounts
        raw_bucket: object = accounts.get(target_account)
        bucket: dict[str, object] = (
            {str(k): v for k, v in raw_bucket.items()} if isinstance(raw_bucket, dict) else {}
        )
        accounts[target_account] = bucket
        raw_records: object = bucket.get(FOOTPRINTS_SCHEDULED_STATE_KEY)
        records: dict[str, object] = (
            {str(k): v for k, v in raw_records.items()} if isinstance(raw_records, dict) else {}
        )
        bucket[FOOTPRINTS_SCHEDULED_STATE_KEY] = records
        records[target_day] = {
            "status": "done",
            "scheduled_time": scheduled_time,
            "claimed_perm": int(claimed_perm),
            "claimed_daily": int(claimed_daily),
            "claimed_at": cur_dt.isoformat(timespec="seconds"),
        }
        day_keys = sorted(records.keys())
        for stale in day_keys[:-MAX_RETAINED_DAYS]:
            records.pop(stale, None)
        save_account_state(acct_state, root)
    return target_account


def _extract_periodic_last_slot(bucket: object, day_key: str) -> str | None:
    if not isinstance(bucket, dict):
        return None
    records: object = bucket.get(FOOTPRINTS_PERIODIC_STATE_KEY)
    if not isinstance(records, dict):
        return None
    entry: object = records.get(day_key)
    if isinstance(entry, dict):
        status = str(entry.get("status", "done"))
        if status not in ("done", "no_badge"):
            return None
        raw_slot: object = entry.get("last_slot_key")
        if isinstance(raw_slot, str) and raw_slot.strip():
            return raw_slot.strip()
        return None
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    return None


def _check_persisted_periodic_claim(
    *,
    day_key: str,
    slot_key: str,
    account_key: str | None = None,
    root: Path | None = None,
) -> tuple[bool, str, str | None]:
    acct_state = load_account_state(root)
    target_account = _resolve_footprints_account_key(acct_state, account_key)
    raw_accounts: object = acct_state.get("accounts")
    if not isinstance(raw_accounts, dict):
        return (False, target_account, None)
    slots: list[str] = []
    primary = _extract_periodic_last_slot(raw_accounts.get(target_account), day_key)
    if primary is not None:
        slots.append(primary)
    if target_account.startswith("CN:"):
        legacy = _extract_periodic_last_slot(raw_accounts.get(target_account[3:]), day_key)
        if legacy is not None:
            slots.append(legacy)
    best_slot = max(slots) if slots else None
    return (bool(best_slot is not None and best_slot >= slot_key), target_account, best_slot)


def is_periodic_footprints_slot_handled(
    *,
    slot_key: str,
    day_key: str | None = None,
    account_key: str | None = None,
    root: Path | None = None,
    server_now_fn: Callable[[], datetime] = server_now,
) -> bool:
    """Return True if the account has already processed `slot_key` (or a later slot) on `day_key`."""
    target_day = day_key or server_day_key(server_now_fn())
    done, _, _ = _check_persisted_periodic_claim(
        day_key=target_day,
        slot_key=slot_key,
        account_key=account_key,
        root=root,
    )
    return done


def record_periodic_footprints_claimed(
    *,
    slot_key: str,
    day_key: str | None = None,
    account_key: str | None = None,
    interval_minutes: int = DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES,
    claimed_perm: int = 0,
    claimed_daily: int = 0,
    status: Literal["done", "no_badge"] = "done",
    root: Path | None = None,
    server_now_fn: Callable[[], datetime] = server_now,
) -> str:
    """Atomically persist the latest processed periodic Footprints slot under the account bucket."""
    cur_dt = server_now(server_now_fn())
    target_day = day_key or server_day_key(cur_dt)
    norm_interval = normalize_footprints_periodic_interval(interval_minutes)
    with account_state_lock(root):
        acct_state = load_account_state(root)
        target_account = _resolve_footprints_account_key(acct_state, account_key)
        raw_accounts: object = acct_state.get("accounts")
        accounts: dict[str, object] = (
            {str(k): v for k, v in raw_accounts.items()} if isinstance(raw_accounts, dict) else {}
        )
        acct_state["accounts"] = accounts
        raw_bucket: object = accounts.get(target_account)
        bucket: dict[str, object] = (
            {str(k): v for k, v in raw_bucket.items()} if isinstance(raw_bucket, dict) else {}
        )
        accounts[target_account] = bucket
        raw_records: object = bucket.get(FOOTPRINTS_PERIODIC_STATE_KEY)
        records: dict[str, object] = (
            {str(k): v for k, v in raw_records.items()} if isinstance(raw_records, dict) else {}
        )
        bucket[FOOTPRINTS_PERIODIC_STATE_KEY] = records
        existing_slot = _extract_periodic_last_slot(bucket, target_day)
        effective_slot = max(existing_slot, slot_key) if existing_slot is not None else slot_key
        records[target_day] = {
            "status": status,
            "last_slot_key": effective_slot,
            "interval_minutes": norm_interval,
            "claimed_perm": int(claimed_perm),
            "claimed_daily": int(claimed_daily),
            "claimed_at": cur_dt.isoformat(timespec="seconds"),
        }
        day_keys = sorted(records.keys())
        for stale in day_keys[:-MAX_RETAINED_DAYS]:
            records.pop(stale, None)
        save_account_state(acct_state, root)
    return target_account


@dataclass
class HudFootprintsClaimState:
    """Mutable per-session state, scheduling config & anti-loop cooldown for HUD Footprints auto-claim."""

    cooldown_until: float = 0.0
    attempts: int = 0
    total_claimed_perm: int = 0
    total_claimed_daily: int = 0
    mode: FootprintsClaimMode = FOOTPRINTS_CLAIM_MODE_REALTIME
    scheduled_time: str = DEFAULT_FOOTPRINTS_CLAIM_TIME
    scheduled_max_retries: int = DEFAULT_FOOTPRINTS_SCHEDULED_MAX_RETRIES
    scheduled_retry_cooldown_s: float = DEFAULT_FOOTPRINTS_SCHEDULED_RETRY_COOLDOWN_S
    scheduled_day_key: str | None = None
    scheduled_failure_count: int = 0
    scheduled_retry_until: float = 0.0
    scheduled_done_key: tuple[str, str] | None = None
    scheduled_invalid_time_warned: bool = False
    periodic_interval_minutes: int = DEFAULT_FOOTPRINTS_PERIODIC_INTERVAL_MINUTES
    periodic_started_at: datetime | None = None
    periodic_first_due_at: datetime | None = None
    periodic_active_slot_key: str | None = None
    periodic_failure_count: int = 0
    periodic_retry_until: float = 0.0
    periodic_done_slot: tuple[str, str] | None = None
    resume_realtime_after_order: bool = False

    @classmethod
    def from_params(cls, params: Mapping[str, object]) -> HudFootprintsClaimState:
        mode = normalize_footprints_claim_mode(params.get("auto_claim_footprints_mode"))
        raw_time: object = params.get("auto_claim_footprints_time")
        if raw_time is None:
            scheduled_time = DEFAULT_FOOTPRINTS_CLAIM_TIME
        elif isinstance(raw_time, str):
            scheduled_time = raw_time.strip() or DEFAULT_FOOTPRINTS_CLAIM_TIME
        else:
            scheduled_time = str(raw_time)
        interval_minutes = normalize_footprints_periodic_interval(
            params.get("auto_claim_footprints_interval_minutes")
        )
        return cls(
            mode=mode,
            scheduled_time=scheduled_time,
            periodic_interval_minutes=interval_minutes,
        )

    @property
    def is_scheduled_mode(self) -> bool:
        return self.mode == FOOTPRINTS_CLAIM_MODE_SCHEDULED

    @property
    def is_periodic_mode(self) -> bool:
        return self.mode == FOOTPRINTS_CLAIM_MODE_PERIODIC

    @property
    def normalized_scheduled_time(self) -> str:
        hour, minute, _ = parse_footprints_claim_time(self.scheduled_time)
        return format_footprints_claim_time(hour, minute)

    @property
    def normalized_periodic_interval_minutes(self) -> int:
        return normalize_footprints_periodic_interval(self.periodic_interval_minutes)

    @property
    def periodic_interval_label_zh(self) -> str:
        return "每半小时" if self.normalized_periodic_interval_minutes == 30 else "每小时整点"

    @property
    def total_claimed(self) -> int:
        return self.total_claimed_perm + self.total_claimed_daily


def _sync_scheduled_day_state(state: HudFootprintsClaimState, day_key: str) -> None:
    if state.scheduled_day_key != day_key:
        state.scheduled_day_key = day_key
        state.scheduled_failure_count = 0
        state.scheduled_retry_until = 0.0
        state.scheduled_done_key = None


def _sync_periodic_slot_state(state: HudFootprintsClaimState, slot_key: str) -> None:
    if state.periodic_active_slot_key != slot_key:
        state.periodic_active_slot_key = slot_key
        state.periodic_failure_count = 0
        state.periodic_retry_until = 0.0


def _ensure_periodic_first_due_at(state: HudFootprintsClaimState, cur_dt: datetime) -> datetime:
    if state.periodic_first_due_at is None:
        anchor = server_now(state.periodic_started_at) if state.periodic_started_at is not None else cur_dt
        state.periodic_first_due_at = periodic_next_slot_after(
            anchor,
            state.normalized_periodic_interval_minutes,
            inclusive=True,
        )
    return state.periodic_first_due_at


class _LogRuntime(Protocol):
    def log(self, text: str, /, *, detail: bool = ...) -> object: ...


def warn_if_invalid_scheduled_footprints_time(
    runtime: _LogRuntime,
    state: HudFootprintsClaimState,
) -> tuple[int, int]:
    """Parse `state.scheduled_time` and log a one-time fallback warning if invalid."""
    hour, minute, valid = parse_footprints_claim_time(state.scheduled_time)
    if state.is_scheduled_mode and not valid and not state.scheduled_invalid_time_warned:
        state.scheduled_invalid_time_warned = True
        runtime.log(
            f"定时领取络米足迹时间配置无效（{state.scheduled_time!r}），"
            f"已回退使用默认时间 {DEFAULT_FOOTPRINTS_CLAIM_TIME}。"
        )
    return (hour, minute)


def _is_periodic_footprints_claim_due(
    state: HudFootprintsClaimState,
    *,
    now_fn: Callable[[], float] = wall_time.monotonic,
    server_now_fn: Callable[[], datetime] = server_now,
    account_key: str | None = None,
    state_root: Path | None = None,
) -> bool:
    cur_dt = server_now(server_now_fn())
    day_key = server_day_key(cur_dt)
    first_due = _ensure_periodic_first_due_at(state, cur_dt)
    slot_dt = periodic_latest_slot_at(cur_dt, state.normalized_periodic_interval_minutes)
    if slot_dt < first_due:
        return False
    slot_key = format_periodic_slot_key(slot_dt)
    _sync_periodic_slot_state(state, slot_key)
    max_retries = max(1, int(state.scheduled_max_retries))
    if state.periodic_failure_count >= max_retries:
        return False
    if float(now_fn()) < state.periodic_retry_until:
        return False
    if state.periodic_done_slot is not None and state.periodic_done_slot[1] >= slot_key:
        if account_key is None or normalize_footprints_account_key(account_key) == state.periodic_done_slot[0]:
            return False
    already_done, resolved_acct, persisted_slot = _check_persisted_periodic_claim(
        day_key=day_key,
        slot_key=slot_key,
        account_key=account_key,
        root=state_root,
    )
    if already_done:
        state.periodic_done_slot = (resolved_acct, persisted_slot or slot_key)
        return False
    return True


def is_scheduled_footprints_claim_due(
    state: HudFootprintsClaimState,
    *,
    now_fn: Callable[[], float] = wall_time.monotonic,
    server_now_fn: Callable[[], datetime] = server_now,
    account_key: str | None = None,
    state_root: Path | None = None,
) -> bool:
    """Check timed claims and resume a realtime check deferred for a star order."""
    if state.is_periodic_mode:
        return _is_periodic_footprints_claim_due(
            state,
            now_fn=now_fn,
            server_now_fn=server_now_fn,
            account_key=account_key,
            state_root=state_root,
        )
    if not state.is_scheduled_mode:
        return state.resume_realtime_after_order
    cur_dt = server_now(server_now_fn())
    day_key = server_day_key(cur_dt)
    _sync_scheduled_day_state(state, day_key)
    hour, minute, _ = parse_footprints_claim_time(state.scheduled_time)
    if cur_dt < scheduled_claim_trigger_at(hour, minute, cur_dt):
        return False
    max_retries = max(1, int(state.scheduled_max_retries))
    if state.scheduled_failure_count >= max_retries:
        return False
    if float(now_fn()) < state.scheduled_retry_until:
        return False
    if state.scheduled_done_key is not None and state.scheduled_done_key[1] == day_key:
        if account_key is None or normalize_footprints_account_key(account_key) == state.scheduled_done_key[0]:
            return False
    already_done, resolved_acct = _check_persisted_scheduled_claim(
        day_key=day_key,
        account_key=account_key,
        root=state_root,
    )
    if already_done:
        state.scheduled_done_key = (resolved_acct, day_key)
        return False
    return True


@dataclass(frozen=True)
class HudFootprintsClaimResult:
    """Outcome of a single `maybe_claim_hud_footprints` check/execution."""

    triggered: bool = False
    claimed_perm: int = 0
    claimed_daily: int = 0
    returned_to_hud: bool = True
    reason: str = ""

    @property
    def total_claimed(self) -> int:
        return self.claimed_perm + self.claimed_daily


def _find_hud_footprints_entry(
    runtime: ClaimOCRRuntime,
    frame: Frame | None,
) -> tuple[int, int] | None:
    """Locate the top-right 「络米足迹」 HUD entry via OCR even when no orange badge is shown."""
    if frame is None or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 90 or fw < 420:
        return None
    hud_roi = _anchor_roi(FOOTPRINTS_HUD_ENTRY_ROI, _hud_horizontal_scale(runtime))
    hit = runtime.find_text(FOOTPRINTS_HUD_ENTRY_KEYWORDS, roi=hud_roi, frame=frame)
    if hit is None:
        return None
    if any(bad in hit.text for bad in FOOTPRINTS_HUD_FORBID_KEYWORDS):
        return None
    bx, by, bw, bh = hit.box
    cx = max(20, min(fw - 20, int(bx) + int(bw) // 2))
    cy = max(20, min(fh - 20, int(by) + int(bh) // 2))
    return (cx, cy)



def find_hud_footprints_badge(
    runtime: ClaimOCRRuntime,
    frame: Frame | None,
    badge_tpl: Frame | None,
    *,
    threshold: float = FOOTPRINTS_HUD_BADGE_THRESHOLD,
) -> tuple[int, int] | None:
    """Detect a claimable orange gift badge specifically on the top-right 「络米足迹」 HUD button.

    Two-stage detection:
    1. Zero-OCR fast path: scan only the narrow top-right HUD badge strip (`y=0..44`) for
       `gift_badge.png`. Returns `None` in <1ms with zero OCR whenever no gift badge is shown.
    2. Label verification: only when a gift badge is found, OCR the tight label region directly
       beneath that badge to confirm it belongs to 「络米足迹」 (works regardless of whether
       「星球建设」 shifted the slot left, and strictly rejects 「活动中心」 or Bazaar 「街市导览」).

    Returns the safe button click center `(cx, cy)` when confirmed, else `None`.
    """
    if frame is None or badge_tpl is None or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 90 or fw < 420:
        return None
    viewport = getattr(runtime, "frame_viewport", None)
    h = min(1.0, max(0.4, float(getattr(viewport, "horizontal_scale", 1.0) or 1.0)))
    badge_roi = _hud_roi(FOOTPRINTS_HUD_BADGE_ROI, h)
    badges = find_gift_badges_roi(
        frame, badge_tpl, badge_roi, threshold=threshold, horizontal_scale=h,
    )
    if not badges:
        return None

    for bx, by in badges:
        lx = max(0, bx - round(60 * h))
        ly = max(0, by + 24)
        lw = min(round(76 * h), fw - lx)
        lh = min(44, fh - ly)
        if lw < 24 or lh < 16:
            continue
        hit = runtime.find_text(FOOTPRINTS_HUD_ENTRY_KEYWORDS, roi=(lx, ly, lw, lh), frame=frame)
        if hit is None:
            continue
        matched_text = hit.text
        if any(bad in matched_text for bad in FOOTPRINTS_HUD_FORBID_KEYWORDS):
            continue
        click_x = max(20, min(fw - 20, bx - round(24 * h)))
        click_y = max(20, min(fh - 20, by + 22))
        return (click_x, click_y)
    return None


def _close_footprints_to_main_hud(runtime: _HudClaimRuntime) -> bool:
    """Close Footprints without sending Esc to an unconfirmed screen."""
    esc_sent = False
    close_clicked = False
    header_streak = 0
    for _ in range(9):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if runtime.stopped:
            return False
        if has_reward_popup(runtime, frame):
            header_streak = 0
            runtime.click(640, 675, post_delay=0.55)
            continue
        header = runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame)
        if header is None:
            header_streak = 0
            if shows_world(frame, scales_of(runtime), RuntimeOps(runtime).read):
                return True
        elif not esc_sent:
            esc_sent = True
            runtime.press_key(27, post_delay=0.65)
            continue
        elif not close_clicked:
            header_streak += 1
            if header_streak >= 2:
                # A missed HUD OCR is not proof that Footprints is still open. Only
                # retry after two positive title reads, and use X instead of another Esc.
                close_clicked = True
                close_hud = getattr(runtime, "click_hud", None)
                if callable(close_hud):
                    close_hud(*FOOTPRINTS_HUD_CLOSE_X_FALLBACK, post_delay=0.7)
                else:
                    x = _hud_roi((FOOTPRINTS_HUD_CLOSE_X_FALLBACK[0], 0, 1, 1), _hud_horizontal_scale(runtime))[0]
                    runtime.click(x, FOOTPRINTS_HUD_CLOSE_X_FALLBACK[1], post_delay=0.7)
                continue
        runtime.sleep(0.2)
    return False


def _open_and_claim_batch_footprints(
    runtime: _HudClaimRuntime,
    frame: Frame,
    vision: CollectionAssistVision,
    state: HudFootprintsClaimState,
    *,
    entry_pt: tuple[int, int] | None,
    adapter: _ReleaseAdapter | None,
) -> tuple[Literal["ok", "open_failed", "close_failed", "stopped"], int, int, bool]:
    """Open Footprints, claim all permanent/daily rewards, and verify return to the main HUD."""
    if adapter is not None:
        try:
            adapter.release()
        except Exception:
            pass

    state.attempts += 1
    opened = False
    use_bg = bool(runtime._use_background_input())
    if not use_bg:
        runtime.press_key(ord("L"), post_delay=0.9)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0)
            is not None
        )
    if not opened and not runtime.stopped:
        click_pt = entry_pt if entry_pt is not None else _find_hud_footprints_entry(runtime, frame)
        if click_pt is not None:
            runtime.click(click_pt[0], click_pt[1], post_delay=1.0)
            opened = (
                runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
                is not None
            )

    if not opened:
        returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False
        if runtime.stopped:
            return ("stopped", 0, 0, False)
        return ("open_failed", 0, 0, returned)

    claimed_perm, claimed_daily = claim_footprints_current_page(
        runtime,
        vision.badge_template,
        resident_mode=False,
    )
    state.total_claimed_perm += claimed_perm
    state.total_claimed_daily += claimed_daily
    if runtime.stopped:
        return ("stopped", claimed_perm, claimed_daily, False)

    returned = _close_footprints_to_main_hud(runtime)
    if runtime.stopped:
        return ("stopped", claimed_perm, claimed_daily, False)
    if not returned:
        return ("close_failed", claimed_perm, claimed_daily, False)
    return ("ok", claimed_perm, claimed_daily, True)


def maybe_claim_hud_footprints(
    runtime: _HudClaimRuntime,
    frame: Frame | None,
    vision: CollectionAssistVision | None,
    state: HudFootprintsClaimState,
    *,
    adapter: _ReleaseAdapter | None = None,
    now_fn: Callable[[], float] = wall_time.monotonic,
    server_now_fn: Callable[[], datetime] = server_now,
    account_key: str | None = None,
    state_root: Path | None = None,
    after_claim_cooldown_s: float = 25.0,
    zero_claim_cooldown_s: float = 300.0,
    open_fail_cooldown_s: float = 180.0,
) -> HudFootprintsClaimResult:
    """Check and claim 「络米足迹」 rewards at a safe idle boundary.

    Supports three strategies via `state.mode`:
    - `'realtime'` (default): Zero-OCR pre-screen on the top-right HUD gift badge; opens and
      claims whenever a badge appears, with anti-loop cooldowns.
    - `'scheduled'`: Batch-claims once per 06:00-reset server game day after `state.scheduled_time`
      (default `05:50`), persisted per account in `account_state.json`. Opens Footprints directly
      when due even if the orange badge was transiently missed, and distinguishes clean completion
      (including confirmed 0 claimable rewards) from open/close failures with bounded retries.
    - `'periodic'`: Aligns to natural server-time hourly (`60`m) or half-hourly (`30`m) boundaries plus
      a `05:50` pre-reset final catch-up slot. Skips opening Footprints when `badge_template` is
      available and no gift badge is visible, coalesces multiple missed boundaries into a single
      run, and persists the latest processed slot per account in `account_state.json`.
    """
    if runtime.stopped or vision is None or not vision.ready or frame is None:
        return HudFootprintsClaimResult(triggered=False, reason="not_ready")

    # Both fishing tasks also call this helper at startup and immediately
    # after a catch. Defer before badge detection, retries or slot accounting.
    from obsyc.agent import star_orders

    if star_orders.precedes_footprints():
        if state.is_periodic_mode:
            _ensure_periodic_first_due_at(state, server_now(server_now_fn()))
        elif not state.is_scheduled_mode:
            state.resume_realtime_after_order = True
        return HudFootprintsClaimResult(triggered=False, reason="order_pending")
    state.resume_realtime_after_order = False

    if state.is_periodic_mode:
        cur_dt = server_now(server_now_fn())
        day_key = server_day_key(cur_dt)
        interval_minutes = state.normalized_periodic_interval_minutes
        first_due = _ensure_periodic_first_due_at(state, cur_dt)
        slot_dt = periodic_latest_slot_at(cur_dt, interval_minutes)
        if slot_dt < first_due:
            return HudFootprintsClaimResult(triggered=False, reason="not_due")

        slot_key = format_periodic_slot_key(slot_dt)
        slot_label = format_footprints_claim_time(slot_dt.hour, slot_dt.minute)
        slot_desc = (
            f"日切前补领窗口（{slot_label}）"
            if is_periodic_pre_reset_slot(slot_dt)
            else f"周期领取时间（{slot_label}）"
        )
        _sync_periodic_slot_state(state, slot_key)

        if account_key is not None:
            norm_acct = normalize_footprints_account_key(account_key)
            if (
                state.periodic_done_slot is not None
                and state.periodic_done_slot[0] == norm_acct
                and state.periodic_done_slot[1] >= slot_key
            ):
                return HudFootprintsClaimResult(triggered=False, reason="already_claimed_slot")

        already_done, resolved_acct, persisted_slot = _check_persisted_periodic_claim(
            day_key=day_key,
            slot_key=slot_key,
            account_key=account_key,
            root=state_root,
        )
        if already_done:
            state.periodic_done_slot = (resolved_acct, persisted_slot or slot_key)
            return HudFootprintsClaimResult(triggered=False, reason="already_claimed_slot")

        max_retries = max(1, int(state.scheduled_max_retries))
        if state.periodic_failure_count >= max_retries:
            return HudFootprintsClaimResult(triggered=False, reason="retry_exhausted")

        now = float(now_fn())
        if now < state.periodic_retry_until:
            return HudFootprintsClaimResult(triggered=False, reason="retry_cooldown")

        entry_pt = find_hud_footprints_badge(runtime, frame, vision.badge_template)
        if vision.badge_template is not None and entry_pt is None:
            persisted_acct = record_periodic_footprints_claimed(
                slot_key=slot_key,
                day_key=day_key,
                account_key=account_key,
                interval_minutes=interval_minutes,
                claimed_perm=0,
                claimed_daily=0,
                status="no_badge",
                root=state_root,
                server_now_fn=server_now_fn,
            )
            state.periodic_done_slot = (persisted_acct, slot_key)
            state.periodic_failure_count = 0
            state.periodic_retry_until = 0.0
            runtime.log(
                f"已到达{slot_desc}，右上角「络米足迹」无礼物角标，已跳过本周期并等待下次周期边界。",
                detail=True,
            )
            return HudFootprintsClaimResult(
                triggered=False,
                returned_to_hud=True,
                reason="no_badge",
            )

        outcome, claimed_perm, claimed_daily, returned = _open_and_claim_batch_footprints(
            runtime,
            frame,
            vision,
            state,
            entry_pt=entry_pt,
            adapter=adapter,
        )
        if outcome == "stopped":
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=False,
                reason="stopped",
            )
        if outcome == "open_failed":
            state.periodic_failure_count += 1
            state.periodic_retry_until = float(now_fn()) + float(state.scheduled_retry_cooldown_s)
            if state.periodic_failure_count >= max_retries:
                runtime.log(
                    f"已到达{slot_desc}，但连续 {state.periodic_failure_count} 次未能打开「络米足迹」，"
                    "本周期暂不再重试，将在下次周期边界恢复。"
                )
            else:
                runtime.log(
                    f"已到达{slot_desc}但未能打开「络米足迹」"
                    f"（第 {state.periodic_failure_count}/{max_retries} 次），将在冷却后重试。",
                    detail=True,
                )
            return HudFootprintsClaimResult(
                triggered=True,
                returned_to_hud=returned,
                reason="open_failed",
            )
        if outcome == "close_failed":
            state.periodic_failure_count += 1
            state.periodic_retry_until = float(now_fn()) + float(state.scheduled_retry_cooldown_s)
            if state.periodic_failure_count >= max_retries:
                runtime.log(
                    f"周期领取「络米足迹」（{slot_label}）后未能确认返回主界面（已重试 {state.periodic_failure_count} 次），"
                    "未标记本周期完成，暂不再重试。"
                )
            else:
                runtime.log(
                    f"周期领取「络米足迹」（{slot_label}）后未能确认返回主界面"
                    f"（第 {state.periodic_failure_count}/{max_retries} 次），暂不标记本周期完成，将在冷却后重试。",
                    detail=True,
                )
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=False,
                reason="close_failed",
            )

        total = claimed_perm + claimed_daily
        persisted_acct = record_periodic_footprints_claimed(
            slot_key=slot_key,
            day_key=day_key,
            account_key=account_key,
            interval_minutes=interval_minutes,
            claimed_perm=claimed_perm,
            claimed_daily=claimed_daily,
            status="done",
            root=state_root,
            server_now_fn=server_now_fn,
        )
        state.periodic_done_slot = (persisted_acct, slot_key)
        state.periodic_failure_count = 0
        state.periodic_retry_until = 0.0

        if total > 0:
            if claimed_daily > 0:
                runtime.log(
                    f"已到达{slot_desc}，集中领取「络米足迹」{total} 项奖励"
                    f"（常驻 {claimed_perm}，每日 {claimed_daily}），本周期已完成，继续钓鱼。"
                )
            else:
                runtime.log(
                    f"已到达{slot_desc}，集中领取「络米足迹」{total} 项奖励，本周期已完成，继续钓鱼。"
                )
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=True,
                reason="claimed",
            )

        runtime.log(
            f"已到达{slot_desc}，检查「络米足迹」后当前无可领奖励，本周期不再重复打开，继续钓鱼。"
        )
        return HudFootprintsClaimResult(
            triggered=True,
            claimed_perm=0,
            claimed_daily=0,
            returned_to_hud=True,
            reason="nothing_claimed",
        )

    if state.is_scheduled_mode:
        hour, minute = warn_if_invalid_scheduled_footprints_time(runtime, state)
        time_label = format_footprints_claim_time(hour, minute)
        cur_dt = server_now(server_now_fn())
        day_key = server_day_key(cur_dt)
        _sync_scheduled_day_state(state, day_key)

        trigger_at = scheduled_claim_trigger_at(hour, minute, cur_dt)
        if cur_dt < trigger_at:
            return HudFootprintsClaimResult(triggered=False, reason="not_due")

        if account_key is not None:
            norm_acct = normalize_footprints_account_key(account_key)
            if state.scheduled_done_key == (norm_acct, day_key):
                return HudFootprintsClaimResult(triggered=False, reason="already_claimed_today")

        already_done, resolved_acct = _check_persisted_scheduled_claim(
            day_key=day_key,
            account_key=account_key,
            root=state_root,
        )
        if already_done:
            state.scheduled_done_key = (resolved_acct, day_key)
            return HudFootprintsClaimResult(triggered=False, reason="already_claimed_today")

        max_retries = max(1, int(state.scheduled_max_retries))
        if state.scheduled_failure_count >= max_retries:
            return HudFootprintsClaimResult(triggered=False, reason="retry_exhausted")

        now = float(now_fn())
        if now < state.scheduled_retry_until:
            return HudFootprintsClaimResult(triggered=False, reason="retry_cooldown")

        entry_pt = find_hud_footprints_badge(runtime, frame, vision.badge_template)
        outcome, claimed_perm, claimed_daily, returned = _open_and_claim_batch_footprints(
            runtime,
            frame,
            vision,
            state,
            entry_pt=entry_pt,
            adapter=adapter,
        )
        if outcome == "stopped":
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=False,
                reason="stopped",
            )
        if outcome == "open_failed":
            state.scheduled_failure_count += 1
            state.scheduled_retry_until = float(now_fn()) + float(state.scheduled_retry_cooldown_s)
            if state.scheduled_failure_count >= max_retries:
                runtime.log(
                    f"已到达每日定时领取时间（{time_label}），但连续 {state.scheduled_failure_count} 次未能打开「络米足迹」，"
                    "本日暂不再重试，将在次日 06:00 刷新后恢复。"
                )
            else:
                runtime.log(
                    f"已到达每日定时领取时间（{time_label}）但未能打开「络米足迹」"
                    f"（第 {state.scheduled_failure_count}/{max_retries} 次），将在冷却后重试。",
                    detail=True,
                )
            return HudFootprintsClaimResult(
                triggered=True,
                returned_to_hud=returned,
                reason="open_failed",
            )
        if outcome == "close_failed":
            state.scheduled_failure_count += 1
            state.scheduled_retry_until = float(now_fn()) + float(state.scheduled_retry_cooldown_s)
            if state.scheduled_failure_count >= max_retries:
                runtime.log(
                    f"每日定时领取「络米足迹」（{time_label}）后未能确认返回主界面（已重试 {state.scheduled_failure_count} 次），"
                    "未标记本日完成，暂不再重试。"
                )
            else:
                runtime.log(
                    f"每日定时领取「络米足迹」（{time_label}）后未能确认返回主界面"
                    f"（第 {state.scheduled_failure_count}/{max_retries} 次），暂不标记本日完成，将在冷却后重试。",
                    detail=True,
                )
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=False,
                reason="close_failed",
            )

        total = claimed_perm + claimed_daily
        persisted_acct = record_scheduled_footprints_claimed(
            day_key=day_key,
            account_key=account_key,
            scheduled_time=time_label,
            claimed_perm=claimed_perm,
            claimed_daily=claimed_daily,
            root=state_root,
            server_now_fn=server_now_fn,
        )
        state.scheduled_done_key = (persisted_acct, day_key)
        state.scheduled_failure_count = 0
        state.scheduled_retry_until = 0.0

        if total > 0:
            if claimed_daily > 0:
                runtime.log(
                    f"已到达每日定时领取时间（{time_label}），集中领取「络米足迹」{total} 项奖励"
                    f"（常驻 {claimed_perm}，每日 {claimed_daily}），本日已完成，继续钓鱼。"
                )
            else:
                runtime.log(
                    f"已到达每日定时领取时间（{time_label}），集中领取「络米足迹」{total} 项奖励，本日已完成，继续钓鱼。"
                )
            return HudFootprintsClaimResult(
                triggered=True,
                claimed_perm=claimed_perm,
                claimed_daily=claimed_daily,
                returned_to_hud=True,
                reason="claimed",
            )

        runtime.log(
            f"已到达每日定时领取时间（{time_label}），检查「络米足迹」后当前无可领奖励，本日不再重复打开，继续钓鱼。"
        )
        return HudFootprintsClaimResult(
            triggered=True,
            claimed_perm=0,
            claimed_daily=0,
            returned_to_hud=True,
            reason="nothing_claimed",
        )

    now = float(now_fn())
    if now < state.cooldown_until:
        return HudFootprintsClaimResult(triggered=False, reason="cooldown")

    entry_pt = find_hud_footprints_badge(runtime, frame, vision.badge_template)
    if entry_pt is None:
        return HudFootprintsClaimResult(triggered=False, reason="no_badge")

    if adapter is not None:
        try:
            adapter.release()
        except Exception:
            pass

    state.attempts += 1
    opened = False
    use_bg = bool(runtime._use_background_input())
    if not use_bg:
        runtime.press_key(ord("L"), post_delay=0.9)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0)
            is not None
        )
    if not opened and not runtime.stopped:
        runtime.click(entry_pt[0], entry_pt[1], post_delay=1.0)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
            is not None
        )

    if not opened:
        returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False
        state.cooldown_until = float(now_fn()) + open_fail_cooldown_s
        runtime.log("检测到右上角「络米足迹」角标但未能打开界面，已跳过并暂缓检测。", detail=True)
        return HudFootprintsClaimResult(
            triggered=True,
            returned_to_hud=returned,
            reason="open_failed",
        )

    claimed_perm, claimed_daily = claim_footprints_current_page(
        runtime,
        vision.badge_template,
        resident_mode=False,
    )
    returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False

    total = claimed_perm + claimed_daily
    state.total_claimed_perm += claimed_perm
    state.total_claimed_daily += claimed_daily

    if total > 0:
        state.cooldown_until = float(now_fn()) + after_claim_cooldown_s
        if claimed_daily > 0:
            runtime.log(
                f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项（常驻 {claimed_perm}，每日 {claimed_daily}），继续钓鱼。"
            )
        else:
            runtime.log(f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项奖励，继续钓鱼。")
        return HudFootprintsClaimResult(
            triggered=True,
            claimed_perm=claimed_perm,
            claimed_daily=claimed_daily,
            returned_to_hud=returned,
            reason="claimed",
        )

    state.cooldown_until = float(now_fn()) + zero_claim_cooldown_s
    runtime.log("打开「络米足迹」后未检测到可领奖励，5 分钟内暂停重复检测。", detail=True)
    return HudFootprintsClaimResult(
        triggered=True,
        claimed_perm=0,
        claimed_daily=0,
        returned_to_hud=returned,
        reason="nothing_claimed",
    )
