"""Visual detectors, multi-aspect geometry, and modal OCR validation for grocery bulk purchase."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, TypeGuard

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.daily.runtime import OCRHit, RESOURCE
from obsyc.agent.game_view import (
    GameViewport,
    REFERENCE_ASPECT,
    REFERENCE_SIZE,
    desquash_frame,
    horizontal_scale_of,
    hud_x,
    natural_width,
    ocr_roi,
    resolve_display_scales,
)
from obsyc.agent.img_types import F32Array, Frame, MaskBool
from obsyc.agent.shared.reward_page import RewardPage
from obsyc.agent.zh_text import normalize_zh_ocr

ITEM_ORDER = ("meat", "egg", "milk")
ITEM_CN_NAME = {
    "meat": "肉",
    "egg": "蛋",
    "milk": "奶",
}
ITEM_EXACT_NAMES: dict[str, frozenset[str]] = {
    "meat": frozenset(("肉", "meat")),
    "egg": frozenset(("蛋", "egg")),
    "milk": frozenset(("奶", "milk")),
}

GROCERY_TAB_KEYWORDS = ("杂货小物", "Groceries", "Sundries", "General")
NON_GROCERY_SHOP_TAB_KEYWORDS = (
    "备忘所需",
    "缤纷园艺",
    "星球建设",
    "Gardening",
    "Planet",
    "Memo",
    "Wishlist",
)
MODAL_HEADER_TITLES = ("购买物品", "purchase item", "purchase")
MODAL_BUY_BUTTON_LABELS = frozenset(("购买", "buy"))
MODAL_FORBIDDEN_KEYWORDS = (
    "充值",
    "兑换",
    "不足",
    "前往",
    "支付",
    "续费",
    "付款",
    "星钻",
    "星石",
    "点券",
    "结晶",
    "祈愿",
    "抽取",
    "解锁",
    "补足",
    "限购",
    "¥",
    "￥",
    "top up",
    "top-up",
    "recharge",
    "exchange",
    "convert",
    "insufficient",
    "not enough",
    "payment",
)
REWARD_OVERLAY_KEYWORDS = (
    "获得物品",
    "点击屏幕继续",
    "点击继续",
    "Item Obtained",
    "Items Obtained",
    "Tap to continue",
    "Click to continue",
)
SAFE_DISMISS_XY = (640, 675)
SHOP_GRID_SCROLL_REF_XY = (910, 380)
TOP_TAB_BAR_ROI = (80, 0, 1160, 145)
_LABEL_STRIP_RE = re.compile(r"[\s:：·•【】\[\]()（）]+")
_STOCK_NUM_RE = re.compile(r"[x×*]?\d+")
_PREVIEW_SCALES: tuple[float, ...] = tuple(float(s) for s in np.linspace(0.85, 1.45, 13))


def _clean_ocr_label(text: str) -> str:
    return _LABEL_STRIP_RE.sub("", normalize_zh_ocr(str(text or ""))).casefold()


def runtime_display_scales(runtime: Any) -> tuple[float, float]:
    """Resolve `(vertical_scale, horizontal_scale)` from a Runtime or test stub via `game_view`."""
    viewport = getattr(runtime, "frame_viewport", None)
    raw_v = getattr(runtime, "capture_vertical_scale", None)
    raw_h = getattr(runtime, "capture_horizontal_scale", None)
    v_val = (
        float(raw_v)
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool)
        else (viewport.vertical_scale if isinstance(viewport, GameViewport) else 1.0)
    )
    h_val = (
        float(raw_h)
        if isinstance(raw_h, (int, float)) and not isinstance(raw_h, bool)
        else horizontal_scale_of(runtime)
    )
    return resolve_display_scales(
        (lambda: v_val) if math.isfinite(v_val) and v_val > 0 else None,
        (lambda: h_val) if math.isfinite(h_val) and h_val > 0 else None,
    )


def scroll_xy(runtime: Any) -> tuple[int, int]:
    """Return normalized `(x, y)` centered over the right-anchored grocery card grid."""
    _, h_scale = runtime_display_scales(runtime)
    return (hud_x(SHOP_GRID_SCROLL_REF_XY[0], h_scale), SHOP_GRID_SCROLL_REF_XY[1])


def find_text_roi(
    runtime: Any,
    patterns: str | Iterable[str],
    *,
    roi: tuple[int, int, int, int],
    frame: Frame,
    exact: bool = False,
    ignore_case: bool = False,
    anchor: str = "auto",
) -> Any:
    """Call `runtime.find_text` with an explicit ROI anchor, tolerating stubs without `anchor`."""
    kwargs: dict[str, Any] = {"roi": roi, "frame": frame}
    if exact:
        kwargs["exact"] = True
    if ignore_case:
        kwargs["ignore_case"] = True
    try:
        return runtime.find_text(patterns, anchor=anchor, **kwargs)
    except TypeError:
        return runtime.find_text(patterns, **kwargs)


def is_valid_bgr_frame(frame: Frame | None) -> TypeGuard[Frame]:
    return bool(
        frame is not None
        and getattr(frame, "ndim", 0) == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
        and frame.shape[2] >= 3
    )


def natural_frame_factors(
    fh: int,
    fw: int,
    horizontal_scale: float,
    vertical_scale: float,
) -> tuple[int, int, float, float]:
    """Return `(nat_w, nat_h, to_frame_x, to_frame_y)` for natural 1:1 720p UI proportions."""
    if fh <= 0 or fw <= 0:
        return (fw, fh, 1.0, 1.0)
    vs, hs = resolve_display_scales(
        (lambda: vertical_scale) if math.isfinite(vertical_scale) and vertical_scale > 0 else None,
        (lambda: horizontal_scale) if math.isfinite(horizontal_scale) and horizontal_scale > 0 else None,
    )
    # 1. Normalized ~16:9 captures (e.g. 1280x720 from Runtime.capture) carrying residual
    #    horizontal (21:9) or vertical (16:10) squeeze: restore to 1:1 natural UI proportions.
    aspect_dev = (fw / float(fh)) / REFERENCE_ASPECT
    if abs(aspect_dev - 1.0) <= 0.08 and (hs < 0.999 or vs < 0.999):
        nat_w = natural_width(fw, hs) if hs < 0.999 else fw
        nat_h = max(1, int(round(fh / vs))) if vs < 0.999 else fh
        if nat_w != fw or nat_h != fh:
            return (nat_w, nat_h, fw / float(nat_w), fh / float(nat_h))
    # 2. Raw non-normalized frames passed outside Runtime.capture(), regardless of hs/vs:
    #    - Taller-than-16:9 / 16:10 uses Unity MatchWidth (1280x800 is 1:1; 2560x1600 -> 1280x800).
    #    - 16:9 and 21:9 use MatchHeight (1280x720 / 1707x720 are 1:1; 2560x1080 / 3440x1440 / 5120x2160 -> *x720).
    ref_w, ref_h = REFERENCE_SIZE
    if aspect_dev < 0.95:
        if fw >= ref_w // 2 and abs(fw - ref_w) > 2:
            nat_w = ref_w
            nat_h = max(1, int(round(fh * (ref_w / float(fw)))))
            return (nat_w, nat_h, fw / float(nat_w), fh / float(nat_h))
        return (fw, fh, 1.0, 1.0)
    if fh >= 480 and abs(fh - ref_h) > 2:
        nat_h = ref_h
        nat_w = max(1, int(round(fw * (ref_h / float(fh)))))
        return (nat_w, nat_h, fw / float(nat_w), fh / float(nat_h))
    return (fw, fh, 1.0, 1.0)


def prepare_natural_frame(
    frame: Frame,
    horizontal_scale: float,
    vertical_scale: float,
) -> tuple[Frame, float, float]:
    """Restore a squeezed normalized frame (or high-res raw capture) to natural 1:1 UI proportions."""
    fh, fw = frame.shape[:2]
    if fh <= 0 or fw <= 0:
        return (frame, 1.0, 1.0)
    nat_w, nat_h, sx, sy = natural_frame_factors(fh, fw, horizontal_scale, vertical_scale)
    if nat_w == fw and nat_h == fh:
        return (frame, 1.0, 1.0)
    if nat_h == fh and nat_w > fw:
        # Delegate horizontal 21:9 desquash directly to `game_view.desquash_frame`.
        nat = desquash_frame(frame, fw / float(nat_w))
        return (nat, fw / float(nat.shape[1]), 1.0)
    interp = cv2.INTER_AREA if (nat_w < fw or nat_h < fh) else cv2.INTER_LINEAR
    return (cv2.resize(frame, (nat_w, nat_h), interpolation=interp), sx, sy)


def map_xy(
    xy: tuple[int, int], sx: float, sy: float, fw: int, fh: int,
) -> tuple[int, int]:
    x, y = xy
    if sx == 1.0 and sy == 1.0:
        return (x, y)
    return (
        max(0, min(fw - 1, int(round(x * sx)))),
        max(0, min(fh - 1, int(round(y * sy)))),
    )


def map_box(
    box: tuple[int, int, int, int], sx: float, sy: float, fw: int, fh: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    if sx == 1.0 and sy == 1.0:
        return (x, y, w, h)
    x0 = max(0, min(fw - 1, int(round(x * sx))))
    y0 = max(0, min(fh - 1, int(round(y * sy))))
    x1 = max(x0 + 1, min(fw, int(round((x + w) * sx))))
    y1 = max(y0 + 1, min(fh, int(round((y + h) * sy))))
    return (x0, y0, x1 - x0, y1 - y0)


@dataclass(frozen=True)
class CardMatch:
    item_key: str
    center_xy: tuple[int, int]
    score: float
    sold_out: bool


@dataclass(frozen=True)
class PurchaseModal:
    bbox: tuple[int, int, int, int]
    slider_left_xy: tuple[int, int]
    slider_right_xy: tuple[int, int]
    plus_btn_xy: tuple[int, int]
    cancel_xy: tuple[int, int]
    buy_xy: tuple[int, int]
    preview_roi: tuple[int, int, int, int]
    header_roi: tuple[int, int, int, int]
    title_roi: tuple[int, int, int, int]
    coin_roi: tuple[int, int, int, int]


def _stock_from_hits(hits: list[OCRHit], modal: PurchaseModal) -> int | None:
    """Only accept one high-confidence number next to the bag icon."""
    x, y, w, h = modal.bbox
    values = []
    for hit in hits:
        cx, cy = hit.center
        if not (0.43 <= (cx - x) / w <= 0.61 and 0.145 <= (cy - y) / h <= 0.228):
            continue
        text = str(hit.text).strip()
        if hit.score >= 0.90 and re.fullmatch(r"[0-9]{1,7}", text):
            values.append(int(text))
    return values[0] if len(values) == 1 else None


@dataclass(frozen=True, slots=True)
class _MaskedTemplateEntry:
    tw: int
    th: int
    tf: F32Array
    mf: F32Array
    n: float
    t_prime: F32Array
    t_norm: float
    tf_sq_sum: float


def _build_masked_template_entry(
    tpl_bgr: Frame, alpha: Frame, tw: int, th: int, interp: int
) -> _MaskedTemplateEntry:
    rt = cv2.resize(tpl_bgr, (tw, th), interpolation=interp)
    rm = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_NEAREST) >= 128
    mf: F32Array = np.ascontiguousarray(rm, dtype=np.float32)
    n = float(mf.sum())
    tf: F32Array = np.ascontiguousarray(rt, dtype=np.float32)
    t_prime: F32Array = np.empty_like(tf)
    inv_n = 1.0 / max(1.0, n)
    for c in range(3):
        mean_c = float((tf[:, :, c] * mf).sum()) * inv_n
        t_prime[:, :, c] = (tf[:, :, c] - mean_c) * mf
    t_prime = np.ascontiguousarray(t_prime)
    t_norm = float(np.sqrt(np.sum(t_prime * t_prime)))
    tf_masked = tf * mf[:, :, None]
    tf_sq_sum = float(np.sum(tf_masked * tf_masked))
    return _MaskedTemplateEntry(tw, th, tf, mf, n, t_prime, t_norm, tf_sq_sum)


def _masked_ccoeff_map(
    pf: F32Array,
    p0: Frame,
    p1: Frame,
    p2: Frame,
    p_sq: Frame,
    entry: _MaskedTemplateEntry,
) -> Frame:
    """Exact masked TM_CCOEFF_NORMED via unmasked FFT-backed TM_CCORR."""
    num = cv2.matchTemplate(pf, entry.t_prime, cv2.TM_CCORR)
    s0 = cv2.matchTemplate(p0, entry.mf, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(p1, entry.mf, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(p2, entry.mf, cv2.TM_CCORR)
    ssq = cv2.matchTemplate(p_sq, entry.mf, cv2.TM_CCORR)
    i_var = np.maximum(0.0, ssq - (s0 * s0 + s1 * s1 + s2 * s2) / entry.n)
    denom = np.sqrt(i_var) * entry.t_norm
    return np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-6)


def _score_masked_patch(
    sub: F32Array,
    s0: Frame,
    s1: Frame,
    s2: Frame,
    s_sq: Frame,
    entry: _MaskedTemplateEntry,
) -> float:
    cc_map = _masked_ccoeff_map(sub, s0, s1, s2, s_sq, entry)
    _, cc_val, _, max_loc = cv2.minMaxLoc(cc_map)
    lx, ly = int(max_loc[0]), int(max_loc[1])
    patch = sub[ly : ly + entry.th, lx : lx + entry.tw]
    mf3 = entry.mf[:, :, None]
    diff = (patch - entry.tf) * mf3
    sq_num = float(np.sum(diff * diff))
    p_m = patch * mf3
    sq_den = float(np.sqrt(np.sum(p_m * p_m) * entry.tf_sq_sum))
    sq_val = 1.0 - (sq_num / sq_den if sq_den > 1e-6 else 1.0)
    return min(float(cc_val), sq_val)


class ShopBulkBuyVision:
    """Visual detector for grocery item cards, purchase quantity modal, and reward overlay."""

    def __init__(
        self,
        image_root: Path | None = None,
        *,
        horizontal_scale_fn: Callable[[], float] | None = None,
        vertical_scale_fn: Callable[[], float] | None = None,
    ) -> None:
        base_dir = (image_root or RESOURCE) / "image" / "exploration"
        self._horizontal_scale_fn = horizontal_scale_fn
        self._vertical_scale_fn = vertical_scale_fn
        self._templates: dict[str, tuple[Frame, Frame, Frame]] = {}
        self._bgr_resize_cache: dict[tuple[str, int, int, int], Frame] = {}
        self._preview_cache: dict[str, tuple[list[_MaskedTemplateEntry], list[_MaskedTemplateEntry]]] | None = None
        self._reward_page: RewardPage | None = None
        missing: list[str] = []
        for key in ITEM_ORDER:
            tpl_path = base_dir / f"shop_{key}_icon.png"
            if not tpl_path.is_file():
                missing.append(str(tpl_path))
                continue
            raw = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
                missing.append(f"{tpl_path}(invalid)")
                continue
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
            mask3 = np.ascontiguousarray(cv2.merge([alpha, alpha, alpha]))
            self._templates[key] = (bgr, alpha, mask3)
        self.ready = len(self._templates) == len(ITEM_ORDER) and not missing

    def _display_scales(self) -> tuple[float, float]:
        """Return `(vertical_scale, horizontal_scale)` for the current runtime viewport."""
        return resolve_display_scales(self._vertical_scale_fn, self._horizontal_scale_fn)

    def _natural_frame(self, frame: Frame) -> tuple[Frame, float, float]:
        v_scale, h_scale = self._display_scales()
        return prepare_natural_frame(frame, h_scale, v_scale)

    def get_reward_page(self, *, reward_page_cls: Callable[..., RewardPage] = RewardPage) -> RewardPage:
        if self._reward_page is None:
            if self._horizontal_scale_fn is not None or self._vertical_scale_fn is not None:
                self._reward_page = reward_page_cls(
                    horizontal_scale_fn=self._horizontal_scale_fn,
                    vertical_scale_fn=self._vertical_scale_fn,
                )
            else:
                self._reward_page = reward_page_cls()
        return self._reward_page

    @staticmethod
    def _footer_mask(frame: Frame) -> MaskBool:
        b = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        r = frame[:, :, 2].astype(np.int16)
        return (
            (r >= 45)
            & (r <= 82)
            & (g >= 45)
            & (g <= 82)
            & (b >= 42)
            & (b <= 80)
            & (np.abs(r - g) < 15)
            & (np.abs(r - b) < 16)
        )

    @classmethod
    def _detect_card_footer_components(
        cls,
        frame: Frame,
        *,
        collect_raw_fallback: bool = False,
    ) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int]]]:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cls._footer_mask(frame).astype(np.uint8))
        footers: list[tuple[int, int, int, int]] = []
        for idx in range(1, num_labels):
            fx, fy, fw, fh, area = (int(v) for v in stats[idx])
            if 105 <= fw <= 245 and 28 <= fh <= 80 and area >= 2200:
                footers.append((fx, fy, fw, fh))
        footers.sort(key=lambda c: (c[1] // 80, c[0]))
        raw_dark: list[tuple[int, int, int]] = []
        if collect_raw_fallback and not footers:
            raw_dark = sorted(
                (
                    (int(stats[idx, 2]), int(stats[idx, 3]), int(stats[idx, 4]))
                    for idx in range(1, num_labels)
                    if int(stats[idx, 4]) >= 500
                ),
                key=lambda item: item[2],
                reverse=True,
            )[:4]
        return (footers, raw_dark)

    @classmethod
    def _detect_card_footers(cls, frame: Frame) -> list[tuple[int, int, int, int]]:
        footers, _ = cls._detect_card_footer_components(frame, collect_raw_fallback=False)
        return footers

    def _get_bgr_template(self, key: str, tw: int, th: int, interp: int) -> Frame:
        cache_key = (key, tw, th, interp)
        cached = self._bgr_resize_cache.get(cache_key)
        if cached is not None:
            return cached
        tpl_bgr = self._templates[key][0]
        resized: Frame = (
            tpl_bgr
            if (tpl_bgr.shape[1] == tw and tpl_bgr.shape[0] == th)
            else cv2.resize(tpl_bgr, (tw, th), interpolation=interp)
        )
        self._bgr_resize_cache[cache_key] = resized
        return resized

    def _score_roi_bgr(
        self,
        roi: Frame,
        scales: tuple[float, ...],
        *,
        keys: tuple[str, ...] = ITEM_ORDER,
    ) -> dict[str, tuple[float, tuple[int, int], tuple[int, int]]]:
        """Return `{item_key: (best_score, center_xy_in_roi, (tw, th))}` using BGR matching."""
        rh, rw = roi.shape[:2]
        out: dict[str, tuple[float, tuple[int, int], tuple[int, int]]] = {}
        for key in keys:
            tpl_bgr, _, _ = self._templates[key]
            bh, bw = tpl_bgr.shape[:2]
            best_score = -1.0
            best_center = (rw // 2, rh // 2)
            best_wh = (bw, bh)
            for s in scales:
                tw = max(12, int(round(bw * s)))
                th = max(12, int(round(bh * s)))
                if tw >= rw or th >= rh:
                    continue
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                rt = self._get_bgr_template(key, tw, th, interp)
                res = cv2.matchTemplate(roi, rt, cv2.TM_CCOEFF_NORMED)
                res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, mv, _, ml = cv2.minMaxLoc(res)
                mv_f = float(mv)
                if mv_f > best_score:
                    best_score = mv_f
                    best_center = (int(ml[0]) + tw // 2, int(ml[1]) + th // 2)
                    best_wh = (tw, th)
            out[key] = (best_score, best_center, best_wh)
        return out

    def _inspect_item_card(
        self,
        frame: Frame | None,
        item_key: str,
        *,
        diagnose: bool = False,
    ) -> tuple[CardMatch | None, str]:
        """Unified card detector & diagnostic core so both paths share identical geometry and gates."""
        if not self.ready or item_key not in self._templates or not is_valid_bgr_frame(frame):
            return (None, "invalid_frame_or_templates" if diagnose else "")

        orig_h, orig_w = frame.shape[:2]
        v_scale, h_scale = self._display_scales()
        nat, sx, sy = prepare_natural_frame(frame, h_scale, v_scale)
        fh, fw_img = nat.shape[:2]
        footers, raw_dark = self._detect_card_footer_components(nat, collect_raw_fallback=diagnose)
        median_fw = float(np.median([c[2] for c in footers])) if footers else 150.4
        other_keys = tuple(k for k in ITEM_ORDER if k != item_key)

        best_match: CardMatch | None = None
        best_box: tuple[int, int, int, int] | None = None
        best_footer_score = -1.0
        best_footer_margin = -1.0

        for fx, fy, fw, _ in footers:
            eff_fw = min(float(fw), median_fw * 1.06)
            by0 = max(0, fy - int(round(0.95 * eff_fw)))
            by1 = min(fh, max(by0 + 16, fy - int(round(0.14 * eff_fw))))
            bx0 = max(0, fx + int(round(0.05 * eff_fw)))
            bx1 = min(fw_img, max(bx0 + 16, fx + int(round(0.95 * eff_fw))))
            if by1 - by0 < 40 or bx1 - bx0 < 40:
                continue
            card_roi = nat[by0:by1, bx0:bx1, :3]

            base_s = eff_fw / 150.4
            scales = (0.88 * base_s, 0.95 * base_s, 1.00 * base_s, 1.08 * base_s)
            target_score, (cx, cy), (tw, th) = self._score_roi_bgr(card_roi, scales, keys=(item_key,))[item_key]
            if target_score < 0.76 and not diagnose:
                continue
            other_scores = self._score_roi_bgr(card_roi, scales, keys=other_keys)
            other_best = max(other_scores[k][0] for k in other_keys)
            margin = target_score - other_best
            if target_score > best_footer_score:
                best_footer_score = target_score
                best_footer_margin = margin
            if target_score >= 0.76 and margin >= 0.15:
                sold_out = float(card_roi.mean()) < 162.0
                card_cx = min(fw_img - 1, max(0, fx + int(round(eff_fw)) // 2))
                card_cy = min(fh - 1, max(0, (by0 + fy) // 2))
                if best_match is None or target_score > best_match.score:
                    best_box = (bx0 + cx - tw // 2, by0 + cy - th // 2, tw, th)
                    best_match = CardMatch(
                        item_key=item_key,
                        center_xy=map_xy((card_cx, card_cy), sx, sy, orig_w, orig_h),
                        score=target_score,
                        sold_out=sold_out,
                    )

        if best_match is not None and not diagnose:
            if best_box is not None:
                video_annotations.publish_frame_boxes(
                    frame,
                    (map_box(best_box, sx, sy, orig_w, orig_h),),
                    scores=(best_match.score,),
                    label=video_annotations.Label.SOLD_OUT if best_match.sold_out else video_annotations.Label.ITEM,
                )
            return (best_match, "")

        # Fallback: direct multi-scale grid search in case yellow highlight border merged the footer
        gx0 = max(0, int(round(fw_img * 0.06)))
        gx1 = min(fw_img, max(int(round(fw_img * 0.96)), fw_img - 32))
        gy0 = max(0, int(round(fh * 0.10)))
        gy1 = min(fh, int(round(fh * 0.92)))
        grid_roi = nat[gy0:gy1, gx0:gx1, :3]
        grid_desc = "too_small"
        grid_match: CardMatch | None = None
        grid_box: tuple[int, int, int, int] | None = None

        if grid_roi.shape[0] >= 60 and grid_roi.shape[1] >= 60:
            grid_keys = ITEM_ORDER if diagnose else (item_key,)
            g_scores = self._score_roi_bgr(grid_roi, (0.80, 0.90, 1.00, 1.10, 1.25), keys=grid_keys)
            t_score, (tcx, tcy), (tw, th) = g_scores[item_key]
            if t_score >= 0.76 or diagnose:
                px0 = max(0, tcx - tw // 2 - 8)
                px1 = min(grid_roi.shape[1], tcx + tw // 2 + 8)
                py0 = max(0, tcy - th // 2 - 8)
                py1 = min(grid_roi.shape[0], tcy + th // 2 + 8)
                local_patch = grid_roi[py0:py1, px0:px1]
                local_scores = self._score_roi_bgr(local_patch, (0.95, 1.00, 1.05), keys=other_keys)
                other_best = max(local_scores[k][0] for k in other_keys)
                grid_margin = t_score - other_best
                if diagnose:
                    all_scores = ",".join(f"{k}={g_scores[k][0]:.3f}" for k in ITEM_ORDER)
                    grid_desc = f"({all_scores},margin={grid_margin:.3f})"
                if t_score >= 0.76 and grid_margin >= 0.15:
                    sold_out = float(local_patch.mean()) < 162.0
                    grid_box = (gx0 + tcx - tw // 2, gy0 + tcy - th // 2, tw, th)
                    grid_match = CardMatch(
                        item_key=item_key,
                        center_xy=map_xy((gx0 + tcx, gy0 + tcy), sx, sy, orig_w, orig_h),
                        score=t_score,
                        sold_out=sold_out,
                    )

        final_match = best_match if best_match is not None else grid_match
        if not diagnose:
            if final_match is not None and grid_box is not None:
                video_annotations.publish_frame_boxes(
                    frame,
                    (map_box(grid_box, sx, sy, orig_w, orig_h),),
                    scores=(final_match.score,),
                    label=video_annotations.Label.SOLD_OUT if final_match.sold_out else video_annotations.Label.ITEM,
                )
            return (final_match, "")

        footer_sizes = [(fw, fh_c) for _, _, fw, fh_c in footers[:6]]
        raw_dark_desc = f" raw_dark={raw_dark}" if not footers else ""
        matched_desc = f" matched={final_match.center_xy}({final_match.score:.3f})" if final_match is not None else ""
        detail = (
            f"frame={orig_w}x{orig_h} scale=({h_scale:.3f},{v_scale:.3f}) nat={fw_img}x{fh} "
            f"footers={len(footers)} sizes={footer_sizes}{raw_dark_desc} "
            f"footer_best=({best_footer_score:.3f},margin={best_footer_margin:.3f}) "
            f"grid={grid_desc}{matched_desc}"
        )
        return (final_match, detail)

    def find_item_card(self, frame: Frame | None, item_key: str) -> CardMatch | None:
        match, _ = self._inspect_item_card(frame, item_key, diagnose=False)
        return match

    def diagnose_item_card(self, frame: Frame | None, item_key: str) -> str:
        """Return concise diagnostic details explaining why `find_item_card` missed."""
        _, detail = self._inspect_item_card(frame, item_key, diagnose=True)
        return detail

    def is_tab_underlined(self, frame: Frame | None, tab_box: tuple[int, int, int, int]) -> bool:
        """Check whether the cream active-tab indicator pill sits directly under `tab_box`."""
        if not is_valid_bgr_frame(frame):
            return False
        fh, fw_img = frame.shape[:2]
        v_scale, h_scale = self._display_scales()
        _, _, sx, sy = natural_frame_factors(fh, fw_img, h_scale, v_scale)
        bx, by, bw, bh = tab_box
        pad_x = max(4, int(round(20 * sx)))
        band_h = max(8, int(round(36 * sy)))
        ux0 = max(0, bx - pad_x)
        ux1 = min(fw_img, bx + bw + pad_x)
        uy0 = min(fh, max(0, by + bh))
        uy1 = min(fh, by + bh + band_h)
        min_w = max(8, int(round(20 * sx)))
        min_h = max(4, int(round(6 * sy)))
        if ux1 - ux0 < min_w or uy1 - uy0 < min_h:
            return False
        band = frame[uy0:uy1, ux0:ux1, :3].astype(np.int16)
        bb, bg, br = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        bright = (br >= 225) & (bg >= 220) & (bb >= 185) & ((br - bb) <= 55)
        max_row = float(bright.mean(axis=1).max()) if bright.size else 0.0
        return max_row >= 0.55 and float(bright.mean()) >= 0.10

    @staticmethod
    def _cream_components(
        frame: Frame | None,
    ) -> list[tuple[int, int, int, int, int]]:
        """Return `(x, y, w, h, area)` for warm-cream dialog connected components, largest first."""
        if not is_valid_bgr_frame(frame):
            return []
        bgr = frame[:, :, :3]
        cand = cv2.inRange(bgr, np.array((199, 219, 223), dtype=np.uint8), np.array((255, 255, 255), dtype=np.uint8))
        rx, ry, rw, rh = cv2.boundingRect(cand)
        if rw < 100 or rh < 80:
            return []
        sub = bgr[ry : ry + rh, rx : rx + rw]
        b = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        r = sub[:, :, 2].astype(np.int16)
        cream = (
            (cand[ry : ry + rh, rx : rx + rw] > 0)
            & (np.abs(r - g) < 16)
            & ((r - b) >= 8)
            & ((r - b) <= 42)
        )
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cream.astype(np.uint8))
        if num_labels <= 1:
            return []
        comps = [
            (rx + int(stats[idx, 0]), ry + int(stats[idx, 1]), int(stats[idx, 2]), int(stats[idx, 3]), int(stats[idx, 4]))
            for idx in range(1, num_labels)
            if int(stats[idx, 4]) >= 1000
        ]
        comps.sort(key=lambda item: item[4], reverse=True)
        return comps

    @classmethod
    def _find_cream_dialog_bbox(
        cls,
        frame: Frame | None,
        *,
        min_w: int = 450,
        max_w: int = 1050,
        min_h: int = 260,
        max_h: int = 650,
    ) -> tuple[int, int, int, int] | None:
        for x0, y0, mw, mh, _ in cls._cream_components(frame):
            if not (min_w <= mw <= max_w and min_h <= mh <= max_h):
                continue
            aspect = float(mw) / float(max(1, mh))
            if 1.45 <= aspect <= 2.15:
                return (x0, y0, mw, mh)
        return None

    @staticmethod
    def _has_two_separated_buttons(frame: Frame, bbox: tuple[int, int, int, int]) -> bool:
        fh, fw_img = frame.shape[:2]
        x0, y0, mw, mh = bbox
        cancel_xy = (int(round(x0 + 0.313 * mw)), int(round(y0 + 0.902 * mh)))
        buy_xy = (int(round(x0 + 0.696 * mw)), int(round(y0 + 0.902 * mh)))
        for cx, cy in (cancel_xy, buy_xy):
            hw = max(12, int(round(0.08 * mw)))
            hh = max(8, int(round(0.04 * mh)))
            bx0, bx1 = max(0, cx - hw), min(fw_img, cx + hw)
            by0, by1 = max(0, cy - hh), min(fh, cy + hh)
            patch = frame[by0:by1, bx0:bx1, :3]
            if patch.size == 0:
                return False
            dark_ratio = float(((patch[:, :, 0] < 85) & (patch[:, :, 1] < 85) & (patch[:, :, 2] < 85)).mean())
            if dark_ratio < 0.45:
                return False

        # Reject single wide/centered buttons by requiring a cream gap between the two buttons.
        gap_cx = int(round(x0 + 0.50 * mw))
        gap_cy = int(round(y0 + 0.902 * mh))
        # On a 594 px panel the gap is only 14 px wide. Sample its center
        # over most of the button height so a bright glyph cannot mimic a gap.
        ghw = max(3, int(round(0.008 * mw)))
        ghh = max(8, int(round(0.055 * mh)))
        gx0, gx1 = max(0, gap_cx - ghw), min(fw_img, gap_cx + ghw)
        gy0, gy1 = max(0, gap_cy - ghh), min(fh, gap_cy + ghh)
        gap_patch = frame[gy0:gy1, gx0:gx1, :3]
        if gap_patch.size == 0:
            return False
        return bool(np.all((gap_patch.min(axis=2) >= 198).mean(axis=1) >= 0.75))

    def detect_unexpected_dialog_cancel(self, frame: Frame | None) -> tuple[int, int] | None:
        """Detect a non-purchase cream dialog: returns left Cancel XY for 2-button modals, or (-1, -1)."""
        if not is_valid_bgr_frame(frame):
            return None
        orig_h, orig_w = frame.shape[:2]
        nat, sx, sy = self._natural_frame(frame)
        bbox = self._find_cream_dialog_bbox(nat, min_w=380, max_w=1080, min_h=200, max_h=650)
        if bbox is None:
            return None
        if self._has_two_separated_buttons(nat, bbox):
            x0, y0, mw, mh = bbox
            cancel_nat = (int(round(x0 + 0.313 * mw)), int(round(y0 + 0.902 * mh)))
            return map_xy(cancel_nat, sx, sy, orig_w, orig_h)
        return (-1, -1)

    @classmethod
    def _inspect_purchase_modal_natural(
        cls,
        frame: Frame,
        *,
        diagnose: bool = False,
    ) -> tuple[PurchaseModal | None, str]:
        best_bbox = cls._find_cream_dialog_bbox(frame, min_w=450, max_w=1050, min_h=260, max_h=650)
        if best_bbox is None:
            if not diagnose:
                return (None, "")
            comps = cls._cream_components(frame)
            if not comps:
                return (None, "gate=no_cream_candidate")
            cx, cy, cw, ch, area = comps[0]
            return (
                None,
                f"gate=cream_bbox_or_aspect largest=({cx},{cy},{cw}x{ch},ar={cw / max(1, ch):.3f},area={area})",
            )

        fh, fw_img = frame.shape[:2]
        x0, y0, mw, mh = best_bbox
        aspect = float(mw) / float(max(1, mh))
        if not (1.45 <= aspect <= 1.98):
            return (None, f"gate=aspect bbox={best_bbox} ar={aspect:.3f}" if diagnose else "")

        if not cls._has_two_separated_buttons(frame, best_bbox):
            return (None, f"gate=two_buttons bbox={best_bbox} ar={aspect:.3f}" if diagnose else "")

        # 1. Verify dark brown-grey modal header wings directly above `y0`
        hy0 = max(0, y0 - int(round(0.095 * mh)))
        hy1 = max(0, y0 - 2)
        if hy1 - hy0 < 10:
            return (None, f"gate=header_height bbox={best_bbox}" if diagnose else "")
        wing_scores: list[float] = []
        for rx0, rx1 in ((0.08, 0.32), (0.68, 0.88)):
            wx0 = max(0, int(round(x0 + rx0 * mw)))
            wx1 = min(fw_img, int(round(x0 + rx1 * mw)))
            wing = frame[hy0:hy1, wx0:wx1, :3].astype(np.int16)
            if wing.size == 0:
                return (None, f"gate=header_wings bbox={best_bbox} empty" if diagnose else "")
            wb, wg, wr = wing[:, :, 0], wing[:, :, 1], wing[:, :, 2]
            spread = np.maximum(np.maximum(wr, wg), wb) - np.minimum(np.minimum(wr, wg), wb)
            hdr_ok = float(
                ((wb >= 35) & (wb <= 98) & (wg >= 35) & (wg <= 98) & (wr >= 35) & (wr <= 102) & (spread <= 22)).mean()
            )
            wing_scores.append(hdr_ok)
            if hdr_ok < 0.55:
                return (
                    None,
                    f"gate=header_wings bbox={best_bbox} ratios={[round(s, 3) for s in wing_scores]}"
                    if diagnose
                    else "",
                )

        # 2. Verify left teal circular item plate (absent on plain confirm/exchange popups)
        pcx = int(round(x0 + 0.20 * mw))
        pcy = int(round(y0 + 0.45 * mh))
        prx = max(16, int(round(0.085 * mw)))
        pry = max(16, int(round(0.145 * mh)))
        proi = frame[max(0, pcy - pry) : min(fh, pcy + pry), max(0, pcx - prx) : min(fw_img, pcx + prx), :3].astype(
            np.int16
        )
        if proi.size == 0:
            return (None, f"gate=teal_plate bbox={best_bbox} empty" if diagnose else "")
        pb, pg, pr = proi[:, :, 0], proi[:, :, 1], proi[:, :, 2]
        teal_ratio = float(((pb > pr + 16) & (pg > pr + 8) & (pb >= 120) & (pr <= 165)).mean())
        if teal_ratio < 0.12:
            return (None, f"gate=teal_plate bbox={best_bbox} teal={teal_ratio:.3f}" if diagnose else "")

        # 3. Verify warm gold coin currency indicator in total cost row (rejects gem/cash popups)
        cx0 = max(0, int(round(x0 + 0.68 * mw)))
        cx1 = min(fw_img, int(round(x0 + 0.92 * mw)))
        cy0 = max(0, int(round(y0 + 0.64 * mh)))
        cy1 = min(fh, int(round(y0 + 0.78 * mh)))
        croi = frame[cy0:cy1, cx0:cx1, :3].astype(np.int16)
        if croi.size == 0:
            return (None, f"gate=gold_coin bbox={best_bbox} empty" if diagnose else "")
        cb, cg, cr = croi[:, :, 0], croi[:, :, 1], croi[:, :, 2]
        gold_ratio = float(((cr >= 185) & (cg >= 130) & (cb <= 125) & ((cr - cb) >= 75)).mean())
        if gold_ratio < 0.015:
            return (None, f"gate=gold_coin bbox={best_bbox} gold={gold_ratio:.4f}" if diagnose else "")

        cancel_xy = (int(round(x0 + 0.313 * mw)), int(round(y0 + 0.902 * mh)))
        buy_xy = (int(round(x0 + 0.696 * mw)), int(round(y0 + 0.902 * mh)))
        hx0 = max(0, int(round(x0 + 0.28 * mw)))
        hy_roi = max(0, y0 - int(round(0.115 * mh)))
        hw_roi = max(20, min(fw_img - hx0, int(round(0.44 * mw))))
        hh_roi = max(16, min(fh - hy_roi, int(round(0.12 * mh))))

        return (
            PurchaseModal(
                bbox=best_bbox,
                slider_left_xy=(int(round(x0 + 0.558 * mw)), int(round(y0 + 0.552 * mh))),
                slider_right_xy=(int(round(x0 + 0.832 * mw)), int(round(y0 + 0.552 * mh))),
                plus_btn_xy=(int(round(x0 + 0.880 * mw)), int(round(y0 + 0.552 * mh))),
                cancel_xy=cancel_xy,
                buy_xy=buy_xy,
                preview_roi=(
                    max(0, int(round(x0 + 0.04 * mw))),
                    max(0, int(round(y0 + 0.18 * mh))),
                    max(20, min(fw_img - max(0, int(round(x0 + 0.04 * mw))), int(round(0.32 * mw)))),
                    max(20, min(fh - max(0, int(round(y0 + 0.18 * mh))), int(round(0.56 * mh)))),
                ),
                header_roi=(hx0, hy_roi, hw_roi, hh_roi),
                title_roi=(
                    max(0, int(round(x0 + 0.35 * mw))),
                    max(0, int(round(y0 + 0.02 * mh))),
                    max(20, min(fw_img - max(0, int(round(x0 + 0.35 * mw))), int(round(0.35 * mw)))),
                    max(20, min(fh - max(0, int(round(y0 + 0.02 * mh))), int(round(0.24 * mh)))),
                ),
                coin_roi=(cx0, cy0, max(20, cx1 - cx0), max(16, cy1 - cy0)),
            ),
            "gate=matched" if diagnose else "",
        )

    def detect_purchase_modal(self, frame: Frame | None) -> PurchaseModal | None:
        if not is_valid_bgr_frame(frame):
            return None
        orig_h, orig_w = frame.shape[:2]
        nat, sx, sy = self._natural_frame(frame)
        nat_modal, _ = self._inspect_purchase_modal_natural(nat, diagnose=False)
        if nat_modal is None:
            return None
        mapped_bbox = map_box(nat_modal.bbox, sx, sy, orig_w, orig_h)
        video_annotations.publish_frame_boxes(frame, (mapped_bbox,), label=video_annotations.Label.MODAL)
        if sx == 1.0 and sy == 1.0:
            return nat_modal
        return PurchaseModal(
            bbox=mapped_bbox,
            slider_left_xy=map_xy(nat_modal.slider_left_xy, sx, sy, orig_w, orig_h),
            slider_right_xy=map_xy(nat_modal.slider_right_xy, sx, sy, orig_w, orig_h),
            plus_btn_xy=map_xy(nat_modal.plus_btn_xy, sx, sy, orig_w, orig_h),
            cancel_xy=map_xy(nat_modal.cancel_xy, sx, sy, orig_w, orig_h),
            buy_xy=map_xy(nat_modal.buy_xy, sx, sy, orig_w, orig_h),
            preview_roi=map_box(nat_modal.preview_roi, sx, sy, orig_w, orig_h),
            header_roi=map_box(nat_modal.header_roi, sx, sy, orig_w, orig_h),
            title_roi=map_box(nat_modal.title_roi, sx, sy, orig_w, orig_h),
            coin_roi=map_box(nat_modal.coin_roi, sx, sy, orig_w, orig_h),
        )

    def diagnose_purchase_modal(self, frame: Frame | None) -> str:
        """Return concise diagnostic details explaining why `detect_purchase_modal` rejected `frame`."""
        if not is_valid_bgr_frame(frame):
            return "invalid_frame"
        orig_h, orig_w = frame.shape[:2]
        v_scale, h_scale = self._display_scales()
        nat, _, _ = self._natural_frame(frame)
        nh, nw = nat.shape[:2]
        _, reason = self._inspect_purchase_modal_natural(nat, diagnose=True)
        return f"frame={orig_w}x{orig_h} scale=({h_scale:.3f},{v_scale:.3f}) nat={nw}x{nh} {reason}"

    @staticmethod
    def is_slider_at_max(frame: Frame | None, modal: PurchaseModal) -> bool:
        """Fail-closed check: require BOTH full yellow slider track AND greyed-out `[+]` button."""
        if not is_valid_bgr_frame(frame):
            return False
        fh, fw_img = frame.shape[:2]
        x0, y0, mw, mh = modal.bbox

        sx0 = max(0, int(round(x0 + 0.72 * mw)))
        sx1 = min(fw_img, int(round(x0 + 0.83 * mw)))
        sy0 = max(0, int(round(y0 + 0.51 * mh)))
        sy1 = min(fh, int(round(y0 + 0.59 * mh)))
        bar = frame[sy0:sy1, sx0:sx1, :3].astype(np.int16)
        if bar.size == 0:
            return False
        sb, sg, sr = bar[:, :, 0], bar[:, :, 1], bar[:, :, 2]
        yel_ratio = float(((sr > 210) & (sg > 170) & (sb < 140) & ((sr - sb) > 80)).mean())
        dark_track_ratio = float(((sr < 85) & (sg < 85) & (sb < 85)).mean())
        if yel_ratio < 0.30 or dark_track_ratio > 0.10:
            return False

        px0 = max(0, int(round(x0 + 0.855 * mw)))
        px1 = min(fw_img, int(round(x0 + 0.905 * mw)))
        py0 = max(0, int(round(y0 + 0.51 * mh)))
        py1 = min(fh, int(round(y0 + 0.59 * mh)))
        plus = frame[py0:py1, px0:px1, :3].astype(np.int16)
        if plus.size == 0:
            return False
        plb, plg, plr = plus[:, :, 0], plus[:, :, 1], plus[:, :, 2]
        plus_dark = float(((plr < 85) & (plg < 85) & (plb < 85)).mean())
        plus_grey = float(
            ((plr >= 100) & (plr <= 175) & (np.abs(plr - plg) <= 18) & (np.abs(plr - plb) <= 18)).mean()
        )
        return plus_dark < 0.08 and plus_grey >= 0.15

    def _ensure_preview_cache(
        self,
    ) -> dict[str, tuple[list[_MaskedTemplateEntry], list[_MaskedTemplateEntry]]]:
        if self._preview_cache is not None:
            return self._preview_cache
        cache: dict[str, tuple[list[_MaskedTemplateEntry], list[_MaskedTemplateEntry]]] = {}
        for key in ITEM_ORDER:
            tpl_bgr, alpha, _ = self._templates[key]
            bh, bw = tpl_bgr.shape[:2]
            full_entries: list[_MaskedTemplateEntry] = []
            half_entries: list[_MaskedTemplateEntry] = []
            for s in _PREVIEW_SCALES:
                tw = max(12, int(round(bw * s)))
                th = max(12, int(round(bh * s)))
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                full_entries.append(_build_masked_template_entry(tpl_bgr, alpha, tw, th, interp))
                half_entries.append(
                    _build_masked_template_entry(tpl_bgr, alpha, max(8, tw // 2), max(8, th // 2), cv2.INTER_AREA)
                )
            cache[key] = (full_entries, half_entries)
        self._preview_cache = cache
        return cache

    def _score_modal_preview_items(
        self,
        frame: Frame | None,
        modal: PurchaseModal,
        keys: tuple[str, ...],
    ) -> dict[str, float] | None:
        if not self.ready or not is_valid_bgr_frame(frame):
            return None

        px, py, pw, ph = modal.preview_roi
        fh, fw_img = frame.shape[:2]
        preview = frame[max(0, py) : min(fh, py + ph), max(0, px) : min(fw_img, px + pw), :3]
        prev_h, prev_w = preview.shape[:2]
        if prev_h < 24 or prev_w < 24:
            return None

        v_scale, h_scale = self._display_scales()
        _, _, sx, sy = natural_frame_factors(fh, fw_img, h_scale, v_scale)
        if sx != 1.0 or sy != 1.0:
            nat_pw = max(1, int(round(prev_w / sx)))
            nat_ph = max(1, int(round(prev_h / sy)))
            if nat_pw != prev_w or nat_ph != prev_h:
                interp = cv2.INTER_AREA if (nat_pw < prev_w or nat_ph < prev_h) else cv2.INTER_LINEAR
                preview = cv2.resize(preview, (nat_pw, nat_ph), interpolation=interp)
                prev_h, prev_w = preview.shape[:2]
                if prev_h < 24 or prev_w < 24:
                    return None

        cache = self._ensure_preview_cache()
        pf = np.ascontiguousarray(preview, dtype=np.float32)
        use_pyramid = prev_h >= 96 and prev_w >= 96
        if use_pyramid:
            p_half = np.ascontiguousarray(
                cv2.resize(preview, (prev_w // 2, prev_h // 2), interpolation=cv2.INTER_AREA),
                dtype=np.float32,
            )
            hph, hpw = p_half.shape[:2]
            hp0, hp1, hp2 = cv2.split(p_half)
            hp_sq = np.ascontiguousarray(hp0 * hp0 + hp1 * hp1 + hp2 * hp2)
        else:
            fp0, fp1, fp2 = cv2.split(pf)
            fp_sq = np.ascontiguousarray(fp0 * fp0 + fp1 * fp1 + fp2 * fp2)

        def _score_key(key: str) -> float:
            full_entries, half_entries = cache[key]
            best = 0.0
            if use_pyramid:
                coarse: list[tuple[float, int, int, int]] = []
                n_scales = len(half_entries)
                for idx in range(0, n_scales, 2):
                    h_entry = half_entries[idx]
                    f_entry = full_entries[idx]
                    if (
                        f_entry.tw >= prev_w
                        or f_entry.th >= prev_h
                        or h_entry.tw >= hpw
                        or h_entry.th >= hph
                        or h_entry.t_norm <= 1e-6
                        or h_entry.n <= 0.0
                    ):
                        continue
                    cm = _masked_ccoeff_map(p_half, hp0, hp1, hp2, hp_sq, h_entry)
                    _, cv_val, _, ml = cv2.minMaxLoc(cm)
                    coarse.append((float(cv_val), idx, int(ml[0]) * 2, int(ml[1]) * 2))
                if not coarse:
                    return 0.0
                coarse.sort(key=lambda item: item[0], reverse=True)
                refine: list[tuple[int, int, int]] = []
                seen: set[int] = set()
                _, best_idx, best_cx0, best_cy0 = coarse[0]
                for cand_idx in (best_idx, best_idx - 1, best_idx + 1):
                    if 0 <= cand_idx < n_scales and cand_idx not in seen:
                        seen.add(cand_idx)
                        refine.append((cand_idx, best_cx0, best_cy0))
                for _, idx, cx0, cy0 in coarse[1:2]:
                    if idx not in seen:
                        seen.add(idx)
                        refine.append((idx, cx0, cy0))
                margin = 10
                for idx, cx0, cy0 in refine:
                    entry = full_entries[idx]
                    if entry.tw >= prev_w or entry.th >= prev_h or entry.t_norm <= 1e-6 or entry.n <= 0.0:
                        continue
                    rx0 = max(0, cx0 - margin)
                    ry0 = max(0, cy0 - margin)
                    rx1 = min(prev_w, cx0 + entry.tw + margin)
                    ry1 = min(prev_h, cy0 + entry.th + margin)
                    if rx1 - rx0 < entry.tw or ry1 - ry0 < entry.th:
                        continue
                    sub = np.ascontiguousarray(pf[ry0:ry1, rx0:rx1])
                    s0, s1, s2 = cv2.split(sub)
                    s_sq = np.ascontiguousarray(s0 * s0 + s1 * s1 + s2 * s2)
                    combined = _score_masked_patch(sub, s0, s1, s2, s_sq, entry)
                    if combined > best:
                        best = combined
                return best

            for entry in full_entries:
                if entry.tw >= prev_w or entry.th >= prev_h or entry.t_norm <= 1e-6 or entry.n <= 0.0:
                    continue
                combined = _score_masked_patch(pf, fp0, fp1, fp2, fp_sq, entry)
                if combined > best:
                    best = combined
            return best

        return {key: _score_key(key) for key in keys if key in self._templates}

    def match_modal_preview(self, frame: Frame | None, modal: PurchaseModal, item_key: str) -> bool:
        """Strictly match left circular preview icon using BGR+alpha template matching."""
        if item_key not in self._templates:
            return False
        target_scores = self._score_modal_preview_items(frame, modal, (item_key,))
        if not target_scores:
            return False
        target_score = target_scores[item_key]
        if target_score < 0.72:
            return False
        other_keys = tuple(k for k in ITEM_ORDER if k != item_key)
        other_scores = self._score_modal_preview_items(frame, modal, other_keys)
        if not other_scores:
            return False
        return all((target_score - score) >= 0.08 for score in other_scores.values())

    def diagnose_modal_preview(self, frame: Frame | None, modal: PurchaseModal) -> str:
        """Return per-item preview template scores for mismatch diagnostics."""
        scores = self._score_modal_preview_items(frame, modal, ITEM_ORDER)
        if not scores:
            return f"preview_roi={modal.preview_roi} unavailable"
        v_scale, h_scale = self._display_scales()
        score_str = ",".join(f"{k}={scores.get(k, 0.0):.3f}" for k in ITEM_ORDER)
        return f"scale=({h_scale:.3f},{v_scale:.3f}) preview_roi={modal.preview_roi} scores=({score_str})"

    def validate_modal_for_item(
        self,
        frame: Frame | None,
        modal: PurchaseModal,
        item_key: str,
        runtime=None,
        stock_out: list[int | None] | None = None,
    ) -> tuple[bool, str]:
        """Validate preview icon, modal header, exact item name, Buy label, and absence of forbidden terms."""
        if not self.match_modal_preview(frame, modal, item_key):
            return (False, "preview_mismatch")

        if runtime is None or frame is None:
            return (True, "")

        fh, fw_img = frame.shape[:2]
        x0, y0, mw, mh = modal.bbox
        fx0 = max(0, x0)
        fy0 = max(0, y0 - int(round(0.12 * mh)))
        full_modal_roi = (
            fx0,
            fy0,
            max(1, min(fw_img, x0 + mw) - fx0),
            max(1, min(fh, y0 + mh) - fy0),
        )

        if callable(getattr(runtime, "ocr", None)):
            hits = ocr_roi(runtime.ocr, roi=full_modal_roi, frame=frame, anchor="world")
            if not hits:
                return (False, "modal_ocr_empty")

            if stock_out is not None:
                stock_out.append(_stock_from_hits(hits, modal))
            for hit in hits:
                lowered = normalize_zh_ocr(str(hit.text)).casefold()
                if any(kw in lowered for kw in MODAL_FORBIDDEN_KEYWORDS):
                    return (False, "forbidden_modal_keyword")

            header_hits = [h for h in hits if h.center[1] <= y0 + 0.06 * mh]
            if not any(
                any(t in normalize_zh_ocr(str(h.text)).casefold() for t in MODAL_HEADER_TITLES)
                for h in header_hits
            ):
                return (False, "modal_header_mismatch")

            title_hits = [
                h
                for h in hits
                if (y0 <= h.center[1] <= y0 + 0.16 * mh) and (x0 + 0.30 * mw <= h.center[0] <= x0 + 0.85 * mw)
            ]
            name_labels: list[str] = []
            for h in title_hits:
                cleaned = _clean_ocr_label(h.text)
                if not cleaned or _STOCK_NUM_RE.fullmatch(cleaned):
                    continue
                name_labels.append(cleaned)
            expected_names = ITEM_EXACT_NAMES[item_key]
            if not name_labels or any(lbl not in expected_names for lbl in name_labels):
                return (False, "item_name_mismatch")

            buy_hits = [
                h
                for h in hits
                if abs(h.center[0] - modal.buy_xy[0]) <= 0.16 * mw
                and abs(h.center[1] - modal.buy_xy[1]) <= 0.08 * mh
            ]
            if not buy_hits or any(_clean_ocr_label(h.text) not in MODAL_BUY_BUTTON_LABELS for h in buy_hits):
                return (False, "buy_button_mismatch")

            return (True, "")

        if callable(getattr(runtime, "find_text", None)):
            if (
                find_text_roi(
                    runtime, MODAL_FORBIDDEN_KEYWORDS, roi=full_modal_roi, frame=frame, ignore_case=True, anchor="world"
                )
                is not None
            ):
                return (False, "forbidden_modal_keyword")
            if (
                find_text_roi(
                    runtime,
                    ("购买物品", "Purchase Item", "Purchase"),
                    roi=modal.header_roi,
                    frame=frame,
                    ignore_case=True,
                    anchor="world",
                )
                is None
            ):
                return (False, "modal_header_mismatch")
            if (
                find_text_roi(
                    runtime,
                    tuple(ITEM_EXACT_NAMES[item_key]),
                    roi=modal.title_roi,
                    frame=frame,
                    exact=True,
                    ignore_case=True,
                    anchor="world",
                )
                is None
            ):
                return (False, "item_name_mismatch")

        return (True, "")

    def verify_modal_item(
        self,
        frame: Frame | None,
        modal: PurchaseModal,
        item_key: str,
        runtime=None,
    ) -> bool:
        ok, _ = self.validate_modal_for_item(frame, modal, item_key, runtime=runtime)
        return ok

    def is_reward_overlay(self, frame: Frame | None, reward_page=None, runtime=None) -> bool:
        if not is_valid_bgr_frame(frame):
            return False

        fh, fw = frame.shape[:2]
        if reward_page is None:
            try:
                reward_page = self.get_reward_page()
            except Exception:
                reward_page = None

        if reward_page is not None and getattr(reward_page, "reward_ready", False):
            chk = frame
            if fh != 720 and fh > 0:
                new_w = max(320, int(round(fw * (720.0 / float(fh)))))
                chk = cv2.resize(
                    frame[:, :, :3],
                    (new_w, 720),
                    interpolation=cv2.INTER_AREA if fh > 720 else cv2.INTER_LINEAR,
                )
            cv_h_scale = (
                float(reward_page.horizontal_scale())
                if callable(getattr(reward_page, "horizontal_scale", None))
                else 1.0
            )
            if chk.shape[0] == 720 and chk.shape[1] > 1340:
                if cv_h_scale >= 0.999:
                    # Raw ultrawide capture: crop the centered 16:9 reward band for 1280-centered RewardPage.
                    band_left = (chk.shape[1] - 1280) // 2
                    chk = chk[:, band_left : band_left + 1280]
                else:
                    # Raw ultrawide capture paired with a 21:9-scaled RewardPage: normalize to 1280x720
                    # so its horizontally squeezed templates and panel ROIs align cleanly.
                    chk = cv2.resize(chk[:, :, :3], REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
            if reward_page.detect_reward(chk) is not None or reward_page.detect_reward_title(chk) is not None:
                return True

        # Structural fallback: darkened backdrop + golden top banner + bottom cream prompt
        nat, _, _ = self._natural_frame(frame)
        nfh, nfw = nat.shape[:2]
        band_w = min(nfw, max(1, int(round(nfh * REFERENCE_ASPECT))))
        band_x = (nfw - band_w) // 2
        top_banner = nat[
            int(nfh * 0.14) : int(nfh * 0.23),
            band_x + int(band_w * 0.42) : band_x + int(band_w * 0.68),
            :3,
        ]
        bottom_prompt = nat[
            int(nfh * 0.89) : int(nfh * 0.96),
            band_x + int(band_w * 0.40) : band_x + int(band_w * 0.60),
            :3,
        ]
        corners = nat[0 : max(8, int(nfh * 0.08)), 0 : max(8, int(band_w * 0.08)), :3]
        if top_banner.size > 0 and bottom_prompt.size > 0 and corners.size > 0:
            dark_bg = float(corners.mean()) < 105.0
            tb = top_banner[:, :, 0].astype(np.int16)
            tg = top_banner[:, :, 1].astype(np.int16)
            tr = top_banner[:, :, 2].astype(np.int16)
            gold_ratio = float(((tr > 205) & (tg > 180) & (tb < 150) & ((tr - tb) > 75)).mean())
            bp = bottom_prompt
            cream_ratio = float(((bp[:, :, 2] > 180) & (bp[:, :, 1] > 175) & (bp[:, :, 0] > 155)).mean())
            if dark_bg and gold_ratio >= 0.025 and cream_ratio >= 0.015:
                return True

        if runtime is not None and callable(getattr(runtime, "find_text", None)):
            if (
                find_text_roi(
                    runtime,
                    REWARD_OVERLAY_KEYWORDS,
                    roi=(260, 80, 760, 620),
                    frame=frame,
                    ignore_case=True,
                    anchor="panel",
                )
                is not None
            ):
                return True

        return False
