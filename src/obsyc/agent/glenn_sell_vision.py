"""Computer-vision & OCR recognition helpers for Glenn's Goods daily fish auto-selection.

All coordinates are defined in Obsyc's canonical 1280x720 reference frame
(`Runtime.capture()` normalizes 16:9 / 16:10 / ultrawide captures to 1280x720).
Calibrated against 4 real 16:9 Glenn's Goods captures:
  0. Main creature sell grid (4 columns x 8 visible rows, warning badges, stack counts)
  1. Selected `黑带软棘鱼` (3 stars, `水生生物·海鱼`, qty 1, orange `-` cancel button)
  2. Selected `彩虹鱊` (1 star, `水生生物·河鱼`, qty 1, green `未捐赠` capsule + tile `⚠️`)
  3. Selected `花鮨` (1 star, `水生生物·海鱼`, qty 14, arc slider + `-`/`+` buttons)
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from obsyc.agent import video_annotations

from obsyc.agent.fishing_vision import is_radiant_catch_text
from obsyc.agent.glenn_sell_plan import canonicalize_known_fish
from obsyc.agent.img_types import F32Array, Frame
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.vision import read_image
from obsyc.paths import app_root

if TYPE_CHECKING:
    from obsyc.agent.daily.runtime import OCRHit


class _OcrRuntime(Protocol):
    def ocr(
        self,
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...


# ---------------------------------------------------------------------------
# Reference geometry (1280x720)
# ---------------------------------------------------------------------------
SHOP_HEADER_ROI = (20, 0, 220, 65)
BUY_BUTTON_ROI = (105, 648, 115, 62)
TAB_TITLE_ROI = (880, 0, 160, 55)
CREATURE_TAB_XY = (1232, 323)
CREATURE_TAB_ROI = (1212, 305, 40, 40)

GRID_REGION_ROI = (880, 35, 315, 610)
GRID_SCROLL_XY = (1035, 350)

BUBBLE_INTERIOR_ROI = (650, 290, 160, 90)
BUBBLE_UNDONATED_BADGE_ROI = (545, 80, 105, 45)
BUBBLE_STAR_ARC_ROI = (555, 115, 60, 75)
BUBBLE_NAME_ROI = (620, 185, 235, 58)
BUBBLE_CATEGORY_ROI = (620, 240, 235, 46)
# Yellow slider quantity badge search band (y=418..472, x=625..845) for HSV blob detection.
BUBBLE_SLIDER_QTY_SEARCH_ROI = (625, 418, 220, 54)
# Fallback full-band OCR ROI starting at y=424 to stay strictly below the unit coin price row.
BUBBLE_SLIDER_QTY_ROI = (625, 424, 220, 48)

SLIDER_MINUS_XY = (623, 455)
SLIDER_PLUS_XY = (845, 455)
# Leftmost point of the yellow arc slider track (just right of `-` button, verified on real captures).
BUBBLE_SLIDER_MIN_XY = (658, 480)

# Safety reference only: MVP hard-locks against ever clicking inside this region.
FORBIDDEN_SELL_BUTTON_ROI = (620, 625, 250, 90)

SHOP_HEADER_KEYWORDS = ("格连商店", "格連商店", "glenn")
BUY_BUTTON_KEYWORDS = ("买东西", "買東西", "buy")
NON_SELL_SWITCH_KEYWORDS = ("卖东西", "賣東西")
SELL_BUTTON_KEYWORDS = ("选择出售物品", "選擇出售物品", "出售物品", "sell item", "select item")
CREATURE_TAB_KEYWORDS = ("生物", "creature", "critter")
UNDONATED_BADGE_KEYWORDS = ("未捐赠", "未捐贈", "undonated", "not donated")

_PANEL_BEIGE_BGR = np.array([207.0, 224.0, 232.0], dtype=np.float32)
_WARN_TEMPLATE_REL_PATH = Path("resource/image/glenn_sell_undonated_warn.png")
_WARN_TEMPLATE_THRESHOLD = 0.72
_INT_RE = re.compile(r"\d+")
_CM_OR_PRICE_RE = re.compile(r"(?:cm|mm|kg|合计|合計|详情|詳情)", re.IGNORECASE)


@dataclass(frozen=True)
class GridSlot:
    """One detected circular inventory tile in the right-hand 4-column grid."""

    row: int
    col: int
    cx: int
    cy: int
    score: float
    has_undonated_warn: bool
    is_selected: bool
    has_stack_number_hint: bool
    cancel_btn_xy: tuple[int, int]
    stack_count_roi: tuple[int, int, int, int]
    selected_badge_roi: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetailBubbleInfo:
    """Parsed contents of the left-hand beige detail bubble for the currently selected slot."""

    raw_name: str | None
    canonical_name: str | None
    category: str | None
    stars: int | None
    selected_qty: int | None
    is_undonated: bool
    is_radiant: bool
    minus_btn_xy: tuple[int, int] = SLIDER_MINUS_XY
    plus_btn_xy: tuple[int, int] = SLIDER_PLUS_XY
    slider_min_xy: tuple[int, int] = BUBBLE_SLIDER_MIN_XY


def _clamp_roi(frame: Frame, roi: Sequence[int]) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x, y, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    x0 = max(0, min(w - 1, x))
    y0 = max(0, min(h - 1, y))
    x1 = max(x0 + 1, min(w, x + rw))
    y1 = max(y0 + 1, min(h, y + rh))
    return (x0, y0, x1 - x0, y1 - y0)


def _crop(frame: Frame, roi: Sequence[int]) -> Frame:
    x, y, w, h = _clamp_roi(frame, roi)
    return frame[y : y + h, x : x + w]


@lru_cache(maxsize=1)
def _tile_disk_kernel() -> F32Array:
    yy, xx = np.mgrid[-35:36, -35:36]
    dist = np.sqrt(xx**2 + yy**2)
    disk = (dist <= 27.0).astype(np.float32)
    annulus = ((dist >= 31.0) & (dist <= 35.0)).astype(np.float32)
    return disk / float(disk.sum()) - annulus / float(annulus.sum())


@lru_cache(maxsize=1)
def load_undonated_warn_template() -> Frame | None:
    """Load the bundled 20x19 yellow `⚠️` warning triangle template."""
    path = app_root() / _WARN_TEMPLATE_REL_PATH
    if not path.is_file():
        return None
    tpl = read_image(path, cv2.IMREAD_COLOR)
    return tpl if tpl is not None and tpl.size > 0 else None


def detect_tile_undonated_warn(
    frame: Frame,
    cx: int,
    cy: int,
    *,
    warn_template: Frame | None = None,
    threshold: float = _WARN_TEMPLATE_THRESHOLD,
) -> bool:
    """Detect the bottom-left yellow `⚠️` undonated badge on one grid tile."""
    tpl = warn_template if warn_template is not None else load_undonated_warn_template()
    if tpl is None:
        return False
    h, w = frame.shape[:2]
    x0 = max(0, cx - 38)
    y0 = max(0, cy + 2)
    x1 = min(w, cx - 4)
    y1 = min(h, cy + 34)
    if (x1 - x0) < tpl.shape[1] or (y1 - y0) < tpl.shape[0]:
        return False
    search = frame[y0:y1, x0:x1]
    res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max_val) >= threshold


def detect_tile_selected(frame: Frame, cx: int, cy: int) -> bool:
    """Detect whether a grid tile is currently selected (top-right orange `-` + top-left dark badge)."""
    h, w = frame.shape[:2]
    tr = frame[max(0, cy - 38) : max(1, cy - 10), max(0, cx + 2) : min(w, cx + 32)]
    tl = frame[max(0, cy - 38) : max(1, cy - 12), max(0, cx - 26) : min(w, cx + 10)]
    if tr.size == 0 or tl.size == 0:
        return False
    tr_hsv = cv2.cvtColor(tr, cv2.COLOR_BGR2HSV)
    org_mask = (
        ((tr_hsv[:, :, 0] <= 14) | (tr_hsv[:, :, 0] >= 170))
        & (tr_hsv[:, :, 1] >= 135)
        & (tr_hsv[:, :, 2] >= 160)
    )
    if int(org_mask.sum()) < 35:
        return False
    tl_hsv = cv2.cvtColor(tl, cv2.COLOR_BGR2HSV)
    blk_cnt = int((tl_hsv[:, :, 2] < 75).sum())
    return blk_cnt >= 45


def detect_tile_has_stack_number(frame: Frame, cx: int, cy: int) -> bool:
    """Fast pixel pre-check: return False when bottom-right corner definitely has no stack number (`stock == 1`).

    Returns True when dark digit strokes (or an overlapping dark fish tail) are present,
    signaling that the caller should verify the exact count via OCR or the detail bubble.
    """
    h, w = frame.shape[:2]
    br = frame[max(0, cy + 12) : min(h, cy + 32), max(0, cx + 8) : min(w, cx + 32)]
    if br.shape[0] < 12 or br.shape[1] < 12:
        return True
    hsv = cv2.cvtColor(br, cv2.COLOR_BGR2HSV)
    inner = hsv[3:18, 4:22]
    inner_dark = int((inner[:, :, 2] <= 130).sum())
    if inner_dark > 3:
        return True
    white_px = (hsv[:, :, 2] >= 240) & (hsv[:, :, 1] <= 35)
    dark_px = hsv[:, :, 2] <= 135
    dark_dil = cv2.dilate(dark_px.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outlined_white = int((white_px & dark_dil).sum())
    return outlined_white >= 4


def detect_grid_slots(
    frame: Frame,
    *,
    warn_template: Frame | None = None,
) -> list[GridSlot]:
    """Detect all visible circular inventory slots in the 4-column right-hand grid."""
    extra = max(0, frame.shape[0] - 720)
    gx, gy, gw, gh = GRID_REGION_ROI
    gx, gy, gw, gh = _clamp_roi(frame, (gx, gy, gw, gh + extra))
    roi = frame[gy : gy + gh, gx : gx + gw].astype(np.float32)
    non_beige = (np.linalg.norm(roi - _PANEL_BEIGE_BGR, axis=2) > 22.0).astype(np.float32)
    resp = cv2.filter2D(non_beige, cv2.CV_32F, _tile_disk_kernel(), borderType=cv2.BORDER_CONSTANT)
    dil = cv2.dilate(resp, np.ones((45, 45), np.uint8))
    ys, xs = np.where((resp == dil) & (resp > 0.30))

    candidates = sorted(
        ((float(resp[y, x]), int(x + gx), int(y + gy)) for y, x in zip(ys, xs)),
        reverse=True,
    )
    kept: list[tuple[float, int, int]] = []
    for score, cx, cy in candidates:
        if not (55 <= cy <= 615 + extra and 895 <= cx <= 1175):
            continue
        if any(abs(cx - kx) < 42 and abs(cy - ky) < 42 for _, kx, ky in kept):
            continue
        kept.append((score, cx, cy))

    kept.sort(key=lambda item: (item[2] // 40, item[1]))
    rows: list[list[tuple[float, int, int]]] = []
    for item in kept:
        if not rows or abs(item[2] - rows[-1][0][2]) > 30:
            rows.append([item])
        else:
            rows[-1].append(item)

    tpl = warn_template if warn_template is not None else load_undonated_warn_template()
    slots: list[GridSlot] = []
    for row_idx, row_items in enumerate(rows):
        row_items.sort(key=lambda item: item[1])
        for col_idx, (score, cx, cy) in enumerate(row_items):
            has_warn = detect_tile_undonated_warn(frame, cx, cy, warn_template=tpl)
            is_sel = detect_tile_selected(frame, cx, cy)
            has_num_hint = detect_tile_has_stack_number(frame, cx, cy)
            cancel_xy = (cx + 15, max(10, cy - 22))
            stack_roi = _clamp_roi(frame, (cx + 2, cy + 8, 34, 26))
            badge_roi = _clamp_roi(frame, (cx - 28, cy - 36, 38, 26))
            slots.append(
                GridSlot(
                    row=row_idx,
                    col=col_idx,
                    cx=cx,
                    cy=cy,
                    score=score,
                    has_undonated_warn=has_warn,
                    is_selected=is_sel,
                    has_stack_number_hint=has_num_hint,
                    cancel_btn_xy=cancel_xy,
                    stack_count_roi=stack_roi,
                    selected_badge_roi=badge_roi,
                )
            )
    if frame.shape[:2] == (720, 1280) and video_annotations.listening():
        def details():
            for slot in slots:
                kind = video_annotations.Label.SLOT
                if slot.is_selected and slot.has_undonated_warn:
                    kind = video_annotations.Label.MARKED_WARNING
                elif slot.is_selected:
                    kind = video_annotations.Label.MARKED
                elif slot.has_undonated_warn:
                    kind = video_annotations.Label.UNDONATED
                yield kind, slot.score * 1000

        video_annotations.publish("boxes", ((s.cx - 27, s.cy - 27, 54, 54) for s in slots), details=details())
    return slots


def detect_bubble_open(frame: Frame) -> bool:
    """Return True when the left-hand beige item detail bubble is visible."""
    patch = _crop(frame, BUBBLE_INTERIOR_ROI).astype(np.float32)
    ratio = float((np.linalg.norm(patch - _PANEL_BEIGE_BGR, axis=2) < 35.0).mean())
    return ratio >= 0.70


def detect_bubble_undonated_pixel(frame: Frame) -> bool:
    """Return True when the green `未捐赠` capsule badge is present at the top-left of the bubble."""
    patch = _crop(frame, BUBBLE_UNDONATED_BADGE_ROI)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green_px = int(
        (
            (hsv[:, :, 0] >= 45)
            & (hsv[:, :, 0] <= 85)
            & (hsv[:, :, 1] >= 45)
            & (hsv[:, :, 2] >= 80)
        ).sum()
    )
    return green_px >= 180


def detect_bubble_stars(frame: Frame) -> int | None:
    """Count the 1..3 bright 4-pointed stars along the top-left arc of the detail bubble."""
    if not detect_bubble_open(frame):
        return None
    patch = _crop(frame, BUBBLE_STAR_ARC_ROI)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] >= 242) & (hsv[:, :, 1] <= 55)).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    star_count = 0
    for idx in range(1, num_labels):
        _, _, w, h, area = stats[idx]
        if 8 <= w <= 26 and 8 <= h <= 26 and 45 <= area <= 350:
            star_count += 1
    return star_count if star_count in (1, 2, 3) else None


def detect_creature_tab_active_pixel(frame: Frame) -> bool:
    """Detect whether the 3rd sidebar icon (Creatures / fish) has its dark-brown active disc."""
    patch = _crop(frame, CREATURE_TAB_ROI)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    dark_bg = int((hsv[:, :, 2] < 115).sum())
    white_fg = int(((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 35)).sum())
    return dark_bg >= 450 and white_fg >= 40


def detect_radiant_visual_badge(frame: Frame, slot: GridSlot | None = None) -> bool:
    """Extension hook for future pixel-level radiant (`焕彩`) visual badge calibration.

    Currently returns False; radiant protection in MVP relies on `is_radiant_catch_text`
    against the detail bubble OCR lines.
    """
    del frame, slot
    return False


def compute_grid_fingerprint(frame: Frame) -> F32Array:
    """Downsampled grayscale fingerprint of the inventory grid for scroll end-of-list detection."""
    patch = _crop(frame, GRID_REGION_ROI)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA).astype(np.float32)


def grid_frames_similar(fp_a: F32Array, fp_b: F32Array, *, max_mad: float = 3.5) -> bool:
    """Return True when two grid fingerprints are virtually identical (scroll hit bottom)."""
    if fp_a.shape != fp_b.shape:
        return False
    return float(np.mean(np.abs(fp_a - fp_b))) <= max_mad


def slot_visual_signature(frame: Frame, slot: GridSlot) -> F32Array:
    """Compact grayscale signature of a tile's central icon (excluding selection/count edges)."""
    patch = _crop(frame, (slot.cx - 18, slot.cy - 18, 36, 36))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _locate_yellow_qty_bubble_box(frame: Frame) -> tuple[int, int, int, int] | None:
    """Locate the exact `(x, y, w, h)` bounding box of the yellow circular quantity badge."""
    rx, ry, rw, rh = _clamp_roi(frame, BUBBLE_SLIDER_QTY_SEARCH_ROI)
    patch = frame[ry : ry + rh, rx : rx + rw]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    ymask = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 32)
        & (hsv[:, :, 1] > 120)
        & (hsv[:, :, 2] > 150)
    ).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ymask)
    best: tuple[int, int, int, int, int] | None = None
    for idx in range(1, num_labels):
        x, y, w, h, area = stats[idx]
        if 18 <= w <= 56 and 18 <= h <= 50 and 250 <= area <= 2200:
            if best is None or area > best[0]:
                best = (int(area), int(rx + x), int(ry + y), int(w), int(h))
    if best is None:
        return None
    _, bx, by, bw, bh = best
    return _clamp_roi(frame, (bx, by, bw, bh))


def _locate_yellow_qty_bubble_roi(frame: Frame) -> tuple[int, int, int, int] | None:
    """Backward-compatible wrapper returning the tight yellow quantity badge ROI."""
    return _locate_yellow_qty_bubble_box(frame)


def _render_qty_bubble_for_only_rec(
    frame: Frame,
    bubble_box: tuple[int, int, int, int],
) -> Frame:
    """Extract bright white digits from the yellow bubble as black-on-white with white padding.

    Bypasses PP-OCR DBNet's tendency to miss single-character white-on-yellow digits (`1`).
    """
    ax, ay, bw, bh = bubble_box
    inset = 3 if bw > 10 and bh > 10 else 0
    inner = _crop(frame, (ax + inset, ay + inset, max(4, bw - 2 * inset), max(4, bh - 2 * inset)))
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    white_digit_mask = (hsv[:, :, 2] > 210) & (hsv[:, :, 1] < 80)
    canvas = np.full((inner.shape[0], inner.shape[1], 3), 255, dtype=np.uint8)
    canvas[white_digit_mask] = 0
    return cv2.copyMakeBorder(
        canvas,
        top=6,
        bottom=6,
        left=10,
        right=10,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def _extract_only_rec_candidates(detail: object) -> list[tuple[str, float]]:
    """Extract `(text, score)` pairs from a ObsycFramework `RecognitionDetail` (including `only_rec`)."""
    if detail is None:
        return []
    out: list[tuple[str, float]] = []

    def _collect_item(item: object) -> None:
        if item is None:
            return
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            raw_score: object = item.get("score", 1.0)
        else:
            text = str(getattr(item, "text", "") or "").strip()
            raw_score = getattr(item, "score", 1.0)
        if isinstance(raw_score, (int, float)):
            score = float(raw_score)
        else:
            try:
                score = float(str(raw_score).strip()) if raw_score not in (None, "") else 1.0
            except ValueError:
                score = 1.0
        if text:
            out.append((text, score))

    for attr in ("filtered_results", "all_results"):
        bucket = getattr(detail, attr, None)
        if isinstance(bucket, (list, tuple)) and bucket:
            for item in bucket:
                _collect_item(item)
            if out:
                return out

    best = getattr(detail, "best_result", None)
    if best is not None:
        _collect_item(best)
        if out:
            return out

    raw = getattr(detail, "raw_detail", None)
    if isinstance(raw, dict):
        for key in ("filtered", "all"):
            bucket = raw.get(key)
            if isinstance(bucket, list):
                for item in bucket:
                    _collect_item(item)
                if out:
                    return out
        best_raw = raw.get("best")
        if best_raw is not None:
            _collect_item(best_raw)
    return out


def recognize_line(context: object, image: Frame) -> list[tuple[str, float]]:
    """Recognize an already cropped line without running text detection."""
    run_recognition = getattr(context, "run_recognition", None)
    if not callable(run_recognition):
        return []
    h, w = image.shape[:2]
    roi_list = [0, 0, int(w), int(h)]
    override = {
        "Obsyc_Daily_OCR": {
            "recognition": "OCR",
            "only_rec": True,
            "roi": roi_list,
            "expected": [".*"],
        }
    }
    try:
        detail = run_recognition("Obsyc_Daily_OCR", image, override)
    except TaskStopped:
        raise
    except Exception:
        return []

    return _extract_only_rec_candidates(detail)


def read_number(
    context: object,
    image: Frame,
    *,
    roi: tuple[int, int, int, int] | None = None,
    min_score: float = 0.25,
) -> tuple[int | None, float]:
    """Run ObsycFramework `OCR` with `only_rec=True` and return `(parsed_int, best_score)`."""
    # The agent transmits the entire image to Obsyc even for only_rec with an ROI.
    if roi is not None:
        image = np.ascontiguousarray(_crop(image, roi))
    candidates = recognize_line(context, image)
    best_val: int | None = None
    best_score = 0.0
    for text, score in candidates:
        if score < min_score:
            continue
        parsed = parse_positive_int_from_texts((text,))
        if parsed is not None and score >= best_score:
            best_val = parsed
            best_score = score
    return (best_val, best_score)


# ---------------------------------------------------------------------------
# OCR parsing & screen/bubble inspection
# ---------------------------------------------------------------------------
def _texts_from_hits(hits: Sequence[OCRHit], *, min_score: float = 0.25) -> list[str]:
    ordered = sorted(
        (hit for hit in hits if hit.text.strip() and float(hit.score) >= min_score),
        key=lambda h: (int(h.box[1]), int(h.box[0])),
    )
    return [hit.text.strip() for hit in ordered]


def _any_keyword(texts: Iterable[str], keywords: Iterable[str]) -> bool:
    joined = "".join("".join(texts).split()).casefold()
    if not joined:
        return False
    return any(kw.casefold() in joined for kw in keywords)


def parse_positive_int_from_texts(texts: Iterable[str]) -> int | None:
    """Extract a clean positive integer from OCR texts (ignoring units like `cm` or prices)."""
    for raw in texts:
        text = str(raw or "").strip()
        if not text or _CM_OR_PRICE_RE.search(text):
            continue
        cleaned = re.sub(r"^[x×*]+", "", text).strip()
        if cleaned.isdigit():
            val = int(cleaned)
            if 1 <= val <= 9999:
                return val
    for raw in texts:
        text = str(raw or "").strip()
        if not text or _CM_OR_PRICE_RE.search(text):
            continue
        match = _INT_RE.search(text)
        if match:
            val = int(match.group(0))
            if 1 <= val <= 9999:
                return val
    return None


def is_glenn_sell_screen(runtime: _OcrRuntime, frame: Frame) -> bool:
    """Verify the game is on Glenn's Goods sell screen (works for both 0-selected and N-selected states).

    Requires:
    1. Top-left header matches `格连商店`.
    2. Bottom-left switch button does NOT read `卖东西` (which means we are on the buy screen).
    3. At least one sell-mode anchor matches:
       - Bottom-left switch button reads `买东西`, OR
       - Bottom sell button (read-only OCR, never clicked) reads `选择出售物品` / `出售物品(N)`.
    """
    header_texts = _texts_from_hits(runtime.ocr(roi=SHOP_HEADER_ROI, frame=frame))
    if not _any_keyword(header_texts, SHOP_HEADER_KEYWORDS):
        return False
    buy_texts = _texts_from_hits(runtime.ocr(roi=BUY_BUTTON_ROI, frame=frame))
    if _any_keyword(buy_texts, NON_SELL_SWITCH_KEYWORDS):
        return False
    if _any_keyword(buy_texts, BUY_BUTTON_KEYWORDS):
        return True
    sell_btn_texts = _texts_from_hits(runtime.ocr(roi=FORBIDDEN_SELL_BUTTON_ROI, frame=frame))
    return _any_keyword(sell_btn_texts, SELL_BUTTON_KEYWORDS)


def is_creature_tab_selected(runtime: _OcrRuntime, frame: Frame) -> bool:
    """Verify the top-right tab title reads `生物` (Creatures)."""
    title_texts = _texts_from_hits(runtime.ocr(roi=TAB_TITLE_ROI, frame=frame))
    return _any_keyword(title_texts, CREATURE_TAB_KEYWORDS)


def read_tile_stack_count(
    runtime: _OcrRuntime,
    frame: Frame,
    slot: GridSlot,
) -> int | None:
    """Read stack count from a grid tile (returns 1 with zero OCR when no stack digits exist)."""
    if not slot.has_stack_number_hint and not slot.is_selected:
        return 1
    hits = runtime.ocr(roi=slot.stack_count_roi, frame=frame)
    val = parse_positive_int_from_texts(_texts_from_hits(hits, min_score=0.50))
    if val is not None and val >= 2:
        return val
    return None


def read_selected_quantity(
    runtime: _OcrRuntime,
    frame: Frame,
    slot: GridSlot | None = None,
) -> int | None:
    """Read the currently selected quantity from the yellow slider badge (or tile top capsule).

    When running with a live ObsycFramework `context`, uses `only_rec=True` on both a
    black-on-white preprocessed crop and the raw inner ROI of the located yellow bubble
    to bypass PP-OCR DBNet's single-digit `1` miss. Gracefully falls back to standard
    `runtime.ocr()` when `context` is unavailable (e.g., offline tests).
    """
    bubble_box = _locate_yellow_qty_bubble_box(frame)
    if bubble_box is not None:
        ax, ay, bw, bh = bubble_box
        inset = 3 if bw > 10 and bh > 10 else 0
        inner_roi = _clamp_roi(frame, (ax + inset, ay + inset, max(4, bw - 2 * inset), max(4, bh - 2 * inset)))

        context = getattr(runtime, "context", None)
        if context is not None and callable(getattr(context, "run_recognition", None)):
            preprocessed = _render_qty_bubble_for_only_rec(frame, bubble_box)
            val_pre, score_pre = read_number(context, preprocessed)
            val_raw, score_raw = read_number(context, frame, roi=inner_roi)
            if val_pre is not None and val_raw is not None:
                return val_pre if (val_pre == val_raw or score_pre >= score_raw) else val_raw
            if val_pre is not None:
                return val_pre
            if val_raw is not None:
                return val_raw

        # Fallback for runtimes without `context` (or if `only_rec` returned nothing):
        # clamp top edge >= 424 so the unit coin price row above can never bleed in.
        safe_top = max(BUBBLE_SLIDER_QTY_ROI[1], ay)
        safe_bottom = min(frame.shape[0], ay + bh)
        if safe_bottom - safe_top >= 12:
            safe_roi = _clamp_roi(frame, (ax, safe_top, bw, safe_bottom - safe_top))
            hits = runtime.ocr(roi=safe_roi, frame=frame)
            val = parse_positive_int_from_texts(_texts_from_hits(hits, min_score=0.25))
            if val is not None:
                return val

    hits = runtime.ocr(roi=BUBBLE_SLIDER_QTY_ROI, frame=frame)
    val = parse_positive_int_from_texts(_texts_from_hits(hits, min_score=0.25))
    if val is not None:
        return val
    if slot is not None:
        badge_hits = runtime.ocr(roi=slot.selected_badge_roi, frame=frame)
        return parse_positive_int_from_texts(_texts_from_hits(badge_hits, min_score=0.25))
    return None


def inspect_detail_bubble(
    runtime: _OcrRuntime,
    frame: Frame,
    slot: GridSlot | None = None,
) -> DetailBubbleInfo | None:
    """Parse all fields from the open left-hand detail bubble."""
    if not detect_bubble_open(frame):
        return None

    name_texts = _texts_from_hits(runtime.ocr(roi=BUBBLE_NAME_ROI, frame=frame))
    raw_name = "".join(name_texts).strip() or None
    canonical_name = canonicalize_known_fish(raw_name)
    if canonical_name is None:
        for line in name_texts:
            cand = canonicalize_known_fish(line)
            if cand is not None:
                canonical_name = cand
                raw_name = line
                break

    cat_texts = _texts_from_hits(runtime.ocr(roi=BUBBLE_CATEGORY_ROI, frame=frame))
    category = "".join(cat_texts).strip() or None

    undonated_pixel = detect_bubble_undonated_pixel(frame)
    undonated_ocr = False
    badge_texts: list[str] = []
    if not undonated_pixel:
        badge_texts = _texts_from_hits(runtime.ocr(roi=BUBBLE_UNDONATED_BADGE_ROI, frame=frame))
        undonated_ocr = _any_keyword(badge_texts, UNDONATED_BADGE_KEYWORDS)
    is_undonated = undonated_pixel or undonated_ocr

    all_texts = [*name_texts, *cat_texts, *badge_texts]
    is_radiant = is_radiant_catch_text(all_texts) or detect_radiant_visual_badge(frame, slot)

    stars = detect_bubble_stars(frame)
    selected_qty = read_selected_quantity(runtime, frame, slot)

    return DetailBubbleInfo(
        raw_name=raw_name,
        canonical_name=canonical_name,
        category=category,
        stars=stars,
        selected_qty=selected_qty,
        is_undonated=is_undonated,
        is_radiant=is_radiant,
        minus_btn_xy=SLIDER_MINUS_XY,
        plus_btn_xy=SLIDER_PLUS_XY,
        slider_min_xy=BUBBLE_SLIDER_MIN_XY,
    )
