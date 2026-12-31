"""The prompts beside `[F]` for what can be picked up, and which of them the player wants. The chopping tasks look for them as well."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
import re
import time as wall_time
from typing import Literal

import cv2
import numpy as np

from obsyc.agent.action.assist.word_list import typed_words
from obsyc.agent.daily.runtime import OCRHit, RESOURCE, Runtime
from obsyc.agent.game_view import panel_roi, panel_x
from obsyc.agent.img_types import Frame, I16Array, MaskBool
from obsyc.agent.shared.dialogue import INTERACT_F_CC_THRESHOLD
from obsyc.agent.template_detector import match_scores
from obsyc.agent.vision import anisotropic_scale
from obsyc.agent.zh_text import normalize_zh_ocr


# Calibrated 1280x720 ROIs for `[F]` interact prompt column (actual game labels from TagButtonInfoData).
INTERACT_F_ROI = (830, 340, 50, 180)
PICKUP_PILL_X = 865
PICKUP_PILL_W = 220
INTERACT_F_SQ_THRESHOLD = 0.86
PICKUP_TEXT_CC_THRESHOLD = 0.86
PICKUP_TEXT_SQ_THRESHOLD = 0.88
PICKUP_LABEL_PICK = "拾取"
PICKUP_LABEL_HARVEST = "采摘"
PICKUP_LABEL_SNOWBALL = "拾取雪球"
PICKUP_LABEL_OPEN = "打开"
HOLD_SECONDS = 0.65  # some prompts want the key held

DEFAULT_PICKUP_EXACT_LABELS: tuple[str, ...] = (PICKUP_LABEL_PICK,)
_PICKUP_SEP_RE = re.compile(r"[\s·•:：]+")


def _normalize_pickup_text(text: str) -> str:
    return _PICKUP_SEP_RE.sub("", normalize_zh_ocr(text or ""))


def parse_pickup_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    return typed_words(raw, _normalize_pickup_text)


@dataclass(frozen=True)
class PickupHit:
    kind: str  # "template" | "ocr"
    label: str


class PickupDetector:
    """Fast (<0.5ms) detector for 《星布谷地》 `[F]` interact prompts with sub-toggle & keyword filtering."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._f_tpl = self._load_bgr("interact_f.png")
        self._pickup_tpl = self._load_bgr("pickup_text.png")
        self._horizontal_scale_fn = horizontal_scale_fn
        self._scaled_templates: dict[tuple[float, float], tuple[Frame | None, Frame | None]] = {}
        self._exact_labels: tuple[str, ...] = ()
        self._blacklist: tuple[str, ...] = ()
        self._extra_whitelist: tuple[str, ...] = ()
        self._last_rejected_sig: I16Array | None = None
        self._last_rejected_at: float = 0.0
        self.configure_filter(
            exact_labels=exact_labels,
            blacklist=blacklist,
            extra_whitelist=extra_whitelist,
        )

    def _horizontal_scale(self) -> float:
        if self._horizontal_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.4, float(self._horizontal_scale_fn())))
        except Exception:
            return 1.0

    def _templates(self, vertical_scale: float = 1.0) -> tuple[Frame | None, Frame | None]:
        scale = self._horizontal_scale()
        key = (scale, vertical_scale)
        cached = self._scaled_templates.get(key)
        if cached is not None:
            return cached
        pair = (
            anisotropic_scale(self._f_tpl, scale_x=scale, scale_y=vertical_scale) if self._f_tpl is not None else None,
            anisotropic_scale(self._pickup_tpl, scale_x=scale, scale_y=vertical_scale) if self._pickup_tpl is not None else None,
        )
        self._scaled_templates[key] = pair
        return pair

    def configure_filter(
        self,
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._exact_labels = parse_pickup_keywords(exact_labels)
        self._blacklist = parse_pickup_keywords(blacklist)
        self._extra_whitelist = parse_pickup_keywords(extra_whitelist)
        self.reset_cache()

    @property
    def exact_labels(self) -> tuple[str, ...]:
        return self._exact_labels

    @property
    def blacklist(self) -> tuple[str, ...]:
        return self._blacklist

    @property
    def extra_whitelist(self) -> tuple[str, ...]:
        return self._extra_whitelist

    def is_blacklisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        return bool(norm) and any(bad in norm for bad in self._blacklist)

    def is_whitelisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        if not norm or self.is_blacklisted(norm):
            return False
        if norm in self._exact_labels:
            return True
        return any(kw in norm for kw in self._extra_whitelist)

    def _load_bgr(self, filename: str) -> Frame | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._f_tpl is not None or self._pickup_tpl is not None

    @staticmethod
    def _has_trailing_pill_text(
        crop: Frame, lx: int, ly: int, th: int, *, horizontal_scale: float = 1.0,
    ) -> bool:
        """Return True if the charcoal interact pill continues with text after `拾取`.

        In `pickup_text.png` (80x34), `拾取` spans x=17..55 and x=56..79 is dark charcoal
        fill (~BGR [43, 46, 54]). Checking in-pill columns beyond x=58 distinguishes bare
        `[F] 拾取` (even on bright snow backgrounds) from extended prompts like `[F] 拾取雪球`.
        The column offsets are scaled by `horizontal_scale` because ultrawide narrows the
        pill (and therefore the template) horizontally.
        """
        scale = min(1.0, max(0.4, float(horizontal_scale)))
        x1 = lx + max(1, round(58 * scale))
        x2 = min(crop.shape[1], lx + max(2, round(124 * scale)))
        if x2 - x1 < 8:
            return False
        top = crop[max(0, ly + 1) : min(crop.shape[0], ly + 5), x1:x2]
        bot = crop[max(0, ly + th - 5) : min(crop.shape[0], ly + th - 1), x1:x2]
        mid = crop[max(0, ly + 5) : min(crop.shape[0], ly + th - 5), x1:x2]
        if top.size == 0 or bot.size == 0 or mid.size == 0:
            return False

        def _charcoal_cols(band: Frame) -> MaskBool:
            b = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            r = band[:, :, 2].astype(np.int16)
            mask = (np.abs(b - 43) <= 22) & (np.abs(g - 46) <= 22) & (np.abs(r - 54) <= 22)
            return mask.mean(axis=0) >= 0.5

        in_pill_cols = _charcoal_cols(top) & _charcoal_cols(bot)
        if not np.any(in_pill_cols):
            return False
        pill_mid = mid[:, in_pill_cols]
        cream_ink = (
            (pill_mid[:, :, 0] >= 160)
            & (pill_mid[:, :, 1] >= 180)
            & (pill_mid[:, :, 2] >= 185)
        )
        return int(cream_ink.sum()) >= 12

    def _pill_sig(self, frame: Frame, fy: int) -> I16Array:
        y1 = max(0, fy - 20)
        y2 = min(720, fy + 20)
        h_scale = self._horizontal_scale()
        x1 = panel_x(875, h_scale)
        x2 = max(x1 + 1, panel_x(1055, h_scale))
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (36, 10), interpolation=cv2.INTER_AREA).astype(np.int16)

    def reset_cache(self) -> None:
        self._last_rejected_sig = None
        self._last_rejected_at = 0.0

    @staticmethod
    def _pill_row_hits(row_hits: list[OCRHit]) -> list[OCRHit]:
        """Keep the leftmost contiguous OCR cluster belonging to the `[F]` interact pill."""
        if len(row_hits) <= 1:
            return row_hits
        pill_hits = [row_hits[0]]
        prev_box = row_hits[0].box
        for hit in row_hits[1:]:
            box = hit.box
            gap = box[0] - (prev_box[0] + prev_box[2])
            if gap > 24:
                break
            pill_hits.append(hit)
            prev_box = box
        return pill_hits

    @staticmethod
    def _selected_pill_y(frame: Frame, h_scale: float, v_scale: float) -> int | None:
        """Require a light key glyph next to the opaque row, never a lower pickup option."""
        left, right = panel_x(860, h_scale), panel_x(1100, h_scale)
        mask = cv2.inRange(frame[300:560, left:right], np.array([37, 41, 48]), np.array([48, 51, 59]))
        rows = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if x > 30 * h_scale or w < 100 * h_scale or not 32 * v_scale <= h <= 64 * v_scale:
                continue
            cy = 300 + y + h // 2
            if not 340 <= cy <= 520 or cv2.contourArea(contour) < 0.75 * w * h:
                continue
            badge = frame[cy - 10:cy + 10, panel_x(830, h_scale):left + x]
            glyph = np.all(badge >= [155, 170, 180], axis=2)
            backing = cv2.inRange(badge, np.array([36, 50, 60]), np.array([80, 95, 105]))
            if np.count_nonzero(glyph) >= 5 and np.count_nonzero(backing) >= 60 * h_scale * v_scale:
                rows.append(cy)
        return rows[0] if len(rows) == 1 else None

    def detect(self, frame: Frame, runtime: Runtime | None = None) -> PickupHit | None:
        result = self.probe(frame, runtime)
        return result if isinstance(result, PickupHit) else None

    def probe(
        self, frame: Frame, runtime: Runtime | None = None, *, allow_key_fallback: bool = False,
    ) -> PickupHit | Literal["other"] | None:
        """Return 'other' for a readable rejected label, None while the prompt is unresolved."""
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._exact_labels and not self._extra_whitelist:
            return None

        fy = 445
        f_matched = False
        h_scale = self._horizontal_scale()
        vertical = getattr(runtime, "capture_vertical_scale", 1.0)
        v_scale = float(vertical) if isinstance(vertical, (int, float)) else 1.0
        f_tpl, pickup_tpl = self._templates(v_scale)
        if f_tpl is not None:
            fx, fy0, fw, fh = INTERACT_F_ROI
            fx0 = panel_x(fx, h_scale)
            fx1 = max(fx0 + 1, panel_x(fx + fw, h_scale))
            sq_f, cc_f, _, ly = match_scores(frame[fy0 : fy0 + fh, fx0:fx1], f_tpl)
            if cc_f >= INTERACT_F_CC_THRESHOLD and sq_f >= INTERACT_F_SQ_THRESHOLD:
                fy = fy0 + ly + f_tpl.shape[0] // 2
                f_matched = True

        if not f_matched:
            self.reset_cache()
            if allow_key_fallback:
                selected = self._selected_pill_y(frame, h_scale, v_scale)
                if selected is None:
                    return None
                fy = selected
                pickup_tpl = None  # Require full-label OCR without a confirmed F.
            elif f_tpl is not None:
                return None

        # Fast template path (<0.4ms) for bare `[F] 拾取` only; extended labels like `[F] 拾取雪球`
        # carry trailing cream ink inside the pill and must fall through to exact OCR evaluation.
        if pickup_tpl is not None and self.is_whitelisted(PICKUP_LABEL_PICK):
            ry = max(0, fy - 26)
            rh = min(52, 720 - ry)
            px0 = panel_x(PICKUP_PILL_X, h_scale)
            px1 = max(px0 + 1, panel_x(PICKUP_PILL_X + PICKUP_PILL_W, h_scale))
            crop = frame[ry : ry + rh, px0:px1]
            sq_p, cc_p, lx_p, ly_p = match_scores(crop, pickup_tpl)
            if (
                cc_p >= PICKUP_TEXT_CC_THRESHOLD
                and sq_p >= PICKUP_TEXT_SQ_THRESHOLD
                and not self._has_trailing_pill_text(
                    crop, lx_p, ly_p, pickup_tpl.shape[0], horizontal_scale=h_scale
                )
            ):
                self.reset_cache()
                return PickupHit("template", PICKUP_LABEL_PICK)

        if (f_matched or allow_key_fallback) and runtime is not None:
            now = wall_time.monotonic()
            sig = self._pill_sig(frame, fy)
            if (
                not allow_key_fallback
                and self._last_rejected_sig is not None
                and (now - self._last_rejected_at) < 1.5
                and float(np.abs(sig - self._last_rejected_sig).mean()) < 4.5
            ):
                return None
            ocr_y = max(0, fy - 24)
            ocr_h = min(48, 720 - ocr_y)
            roi = (875, ocr_y, 195, ocr_h)
            if allow_key_fallback:
                hits = runtime.ocr(roi=panel_roi(roi, h_scale), frame=frame, anchor="world")
            else:
                hits = runtime.ocr(roi=roi, frame=frame)
            row_hits = [
                h
                for h in hits
                if h.text.strip() and abs((h.box[1] + h.box[3] / 2.0) - fy) <= 18.0
            ]
            row_hits.sort(key=lambda h: h.box[0])
            pill_hits = self._pill_row_hits(row_hits)
            combined_label = _normalize_pickup_text("".join(h.text for h in pill_hits))
            if combined_label and self.is_whitelisted(combined_label) and not any(
                self.is_blacklisted(h.text) for h in pill_hits
            ):
                self.reset_cache()
                return PickupHit("ocr", combined_label)
            self._last_rejected_sig = sig
            self._last_rejected_at = now
            if combined_label:
                return "other"
        return None

