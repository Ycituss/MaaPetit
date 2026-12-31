"""Coastal fishing reticle detector."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import clamp_hs, horizontal_scale_of
from obsyc.agent.coastal_ai import get_reticle_classifier
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.time_budget import timed_fn

from .models import coastal_reference_frame, CastReticle
from .ocean_mask import _cast_hud_mask, whiteness_highpass

if TYPE_CHECKING:
    from obsyc.agent.protocols import CoastalVisionProtocol, RuntimeProtocol


_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_MATCH_THRESHOLD = 0.56
_ELLIPSE_THETAS = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
_ELLIPSE_COS = np.cos(_ELLIPSE_THETAS)
_ELLIPSE_SIN = np.sin(_ELLIPSE_THETAS)
_RED_THETAS = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
_RED_COS = np.cos(_RED_THETAS)
_RED_SIN = np.sin(_RED_THETAS)


class CoastalVision:
    """Stateful template-backed detector for coastal cast reticles and coastline cues."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing"):
        self._image_root = image_root
        self._bobber_templates: list[tuple[str, float, Frame]] = []
        self._bobber_templates_half: list[tuple[str, float, Frame]] = []
        self._last_bobber_scale: float | None = None
        self._load_templates()

    def _load_gray(self, filename: str) -> Frame | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self, vertical_scale: float = 1.0) -> None:
        self._template_vertical_scale = vertical_scale
        self._last_bobber_scale = None
        self._bobber_templates.clear()
        self._bobber_templates_half.clear()
        for name, filename in (
            ("miss", "cast_bobber_miss.png"),
            ("hit", "cast_bobber_hit.png"),
        ):
            base = self._load_gray(filename)
            if base is None:
                continue
            th, tw = base.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, int(round(tw * scale)))
                sh = max(8, int(round(th * scale * vertical_scale)))
                if (sw, sh) == (tw, th):
                    scaled = base
                else:
                    interp = cv2.INTER_AREA if sw <= tw and sh <= th else cv2.INTER_CUBIC
                    scaled = cv2.resize(base, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bobber_templates.append((name, scale, scaled_c))
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bobber_templates_half.append((name, scale, np.ascontiguousarray(half)))

    @property
    def reticle_ready(self) -> bool:
        return bool(self._bobber_templates)

    def _match_bobber_in_crop(
        self,
        hp_crop: Frame,
        ox: int,
        oy: int,
        best: tuple[float, float, int, int] | None = None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[float, float, int, int] | None:
        ch, cw = hp_crop.shape[:2]
        templates = self._bobber_templates
        if fast_scale is not None:
            # Try templates near the last matched scale first and early-exit on a crisp match.
            near = [t for t in templates if abs(t[1] - fast_scale) <= 0.14]
            rest = [t for t in templates if abs(t[1] - fast_scale) > 0.14]
            for _, scale, tpl in near:
                th, tw = tpl.shape[:2]
                if ch < th or cw < tw:
                    continue
                res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                score = float(mv)
                if best is None or score > best[0]:
                    best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
            if best is not None and best[0] >= max(_BOBBER_MATCH_THRESHOLD + 0.12, 0.72):
                return best
            templates = rest
        for _, scale, tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            score = float(mv)
            if best is None or score > best[0]:
                best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
        return best

    def _classify_bobber_ring(
        self,
        hsv_roi: Frame,
        ox: int,
        oy: int,
        score: float,
        scale: float,
        cx: int,
        cy: int,
    ) -> CastReticle | None:
        rh, rw = hsv_roi.shape[:2]
        lx = cx - ox
        ly = cy - oy
        vertical_scale = self._template_vertical_scale
        y_offset = int(round(8.0 * scale * vertical_scale))
        ry_center_l = ly + y_offset
        v = hsv_roi[:, :, 2].astype(np.float32)
        s = hsv_roi[:, :, 1].astype(np.float32)
        ring_map = np.clip(v - 0.35 * s, 0.0, 255.0)
        best_ring: dict[str, float | int] | None = None
        rx_lo = max(36, int(round(48.0 * scale)))
        rx_hi = min(92, int(round(72.0 * scale)))
        dr_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
        cos_row = _ELLIPSE_COS[None, :]
        sin_row = _ELLIPSE_SIN[None, :]
        for rx in range(rx_lo, rx_hi, 2):
            x2 = np.clip(np.round(lx + (rx + dr_vec) * cos_row).astype(np.intp), 0, rw - 1)
            xi = np.clip(np.round(lx + rx * 0.72 * _ELLIPSE_COS).astype(np.intp), 0, rw - 1)
            for base_aspect in (0.48, 0.56, 0.64, 0.72, 0.80):
                aspect = base_aspect * vertical_scale
                ry = rx * aspect
                y2 = np.clip(
                    np.round(ry_center_l + (ry + dr_vec * aspect) * sin_row).astype(np.intp),
                    0,
                    rh - 1,
                )
                vals = ring_map[y2, x2].max(axis=0)
                yi = np.clip(np.round(ry_center_l + ry * 0.72 * _ELLIPSE_SIN).astype(np.intp), 0, rh - 1)
                contrast = vals - ring_map[yi, xi]
                mean_c = float(np.mean(contrast))
                if best_ring is None or mean_c > best_ring["mean_c"]:
                    # Keep vals >= 145.0 without 1-sample gap bridging: a real dashed miss ring
                    # sits over a faint translucent circular glow halo (~110..138) between dashes,
                    # so lowering vals below 145 turns dashed rings into false cov=1.00 solid hits.
                    on = (contrast >= 32.0) & (vals >= 145.0)
                    cov72 = float(np.mean(on))
                    tr = int(np.sum(on != np.roll(on, 1)))
                    best_ring = {
                        "mean_c": mean_c,
                        "cov72": cov72,
                        "tr": tr,
                        "p50": float(np.percentile(contrast, 50)),
                    }
        if best_ring is not None and best_ring["cov72"] >= 0.30 and best_ring["mean_c"] >= 22.0:
            p_v = v[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            p_s = s[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            ib = int(np.sum((p_v >= 200.0) & (p_s <= 130.0)))
            tr = int(best_ring["tr"])
            cov = float(best_ring["cov72"])
            p50 = float(best_ring["p50"])
            is_hit = (
                (cov >= 0.58 and tr <= 10)
                or (cov >= 0.50 and tr <= 6)
                or (tr <= 10 and ib >= 170 * vertical_scale and p50 >= 65.0)
            )
            self._last_bobber_scale = scale
            return CastReticle(
                state="hit" if is_hit else "miss",
                cx=cx,
                cy=cy + y_offset,
                score=score,
                coverage=cov,
                transitions=tr,
                inner_bright=ib,
            )
        return None

    def _refine_white_reticle(
        self,
        bgr: Frame,
        hit_ret: CastReticle | None,
        score: float,
        scale: float,
        cx: int,
        cy: int,
        vertical_scale: float,
    ) -> CastReticle | None:
        """Refine white bobber ring classification with ultra-light 4-class AI crop classifier."""
        ret_ai = get_reticle_classifier()
        if ret_ai is None:
            return hit_ret
        y_offset = int(round(8.0 * scale * vertical_scale))
        rcx = hit_ret.cx if hit_ret is not None else cx
        rcy = hit_ret.cy if hit_ret is not None else (cy + y_offset)
        if hit_ret is None and score < 0.72:
            return None
        cls = ret_ai.classify(bgr, rcx, rcy, vertical_scale=vertical_scale)
        if cls is None:
            return hit_ret
        if cls.label == "none" and cls.confidence >= 0.80:
            return None
        if hit_ret is not None:
            if cls.label == "solid" and cls.confidence >= 0.72:
                return CastReticle(
                    state="hit",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=hit_ret.score,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            if cls.label == "miss" and cls.confidence >= 0.50:
                return CastReticle(
                    state="miss",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=hit_ret.score,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            if cls.label == "red" and cls.confidence >= 0.78:
                return CastReticle(
                    state="red",
                    cx=hit_ret.cx,
                    cy=hit_ret.cy,
                    score=cls.confidence,
                    coverage=hit_ret.coverage,
                    transitions=hit_ret.transitions,
                    inner_bright=hit_ret.inner_bright,
                )
            return hit_ret
        # Recover strong bobber match over extreme bright shallow/snow water when ring contrast dipped.
        if cls.label == "solid" and cls.confidence >= 0.85:
            self._last_bobber_scale = scale
            return CastReticle(state="hit", cx=rcx, cy=rcy, score=score, coverage=cls.confidence, transitions=0, inner_bright=0)
        if cls.label == "miss" and cls.confidence >= 0.85:
            self._last_bobber_scale = scale
            return CastReticle(state="miss", cx=rcx, cy=rcy, score=score, coverage=cls.confidence, transitions=30, inner_bright=0)
        return None

    def _detect_red_reticle(
        self,
        bgr: Frame,
        hsv: Frame,
        hud: Frame,
        vertical_scale: float,
        *,
        ox: int = 0,
        oy: int = 0,
        allow_warm_fallback: bool = True,
    ) -> CastReticle | None:
        """Detect the hollow red invalid cast ring inside `hsv` (optionally a local crop at `(ox, oy)`)."""
        fh, fw = bgr.shape[:2]
        rh, rw = hsv.shape[:2]
        ret_ai = get_reticle_classifier()
        min_red_px = (90 if ret_ai is not None else 120) * vertical_scale
        min_red_fill = 0.032 if ret_ai is not None else 0.042
        max_red_aspect = 1.68 if ret_ai is not None else 1.55

        def _scan_red_mask(red_mask: Frame, *, require_ai: bool = False) -> tuple[CastReticle | None, bool]:
            if int(cv2.countNonZero(red_mask)) < min_red_px:
                return (None, False)
            dil_r = cv2.dilate(red_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            num_r, _, stats_r, _ = cv2.connectedComponentsWithStats(dil_r)
            had_oversized = False
            for lbl in range(1, num_r):
                x, y, bw, bh, _ = stats_r[lbl]
                if bw > 130 or bh / vertical_scale > 115:
                    had_oversized = True
                    continue
                if not (42 <= bw <= 130 and 32 <= bh / vertical_scale <= 115):
                    continue
                aspect = bw * vertical_scale / max(1, bh)
                if not (0.85 <= aspect <= max_red_aspect):
                    continue
                sub = red_mask[y : y + bh, x : x + bw]
                px = int(cv2.countNonZero(sub))
                if px > 2200 * vertical_scale:
                    had_oversized = True
                    continue
                fill_ratio = px / float(bw * bh)
                if not (min_red_px <= px <= 2200 * vertical_scale and min_red_fill <= fill_ratio <= 0.34):
                    continue
                rcx = x + bw / 2.0
                rcy = y + bh / 2.0
                rx_e = bw * 0.40
                ry_e = bh * 0.40
                ring_hits = 0
                mid_hits = 0
                for c_th, s_th in zip(_RED_COS, _RED_SIN):
                    px1 = int(round(rcx + rx_e * float(c_th)))
                    py1 = int(round(rcy + ry_e * float(s_th)))
                    if (
                        0 <= px1 < rw
                        and 0 <= py1 < rh
                        and np.any(red_mask[max(0, py1 - 2) : py1 + 3, max(0, px1 - 2) : px1 + 3] > 0)
                    ):
                        ring_hits += 1
                    px2 = int(round(rcx + rx_e * 0.52 * float(c_th)))
                    py2 = int(round(rcy + ry_e * 0.52 * float(s_th)))
                    if 0 <= px2 < rw and 0 <= py2 < rh and red_mask[py2, px2] > 0:
                        mid_hits += 1
                cx_l = int(round(rcx))
                cy_l = int(round(rcy))
                cy_pad = max(6, int(round(10 * vertical_scale)))
                center_px = int(
                    cv2.countNonZero(
                        red_mask[
                            max(0, cy_l - cy_pad) : min(rh, cy_l + cy_pad + 1),
                            max(0, cx_l - 12) : min(rw, cx_l + 13),
                        ]
                    )
                )
                cx_i = ox + cx_l
                cy_i = oy + cy_l
                if not (0 <= cx_i < fw and 0 <= cy_i < fh):
                    continue
                if ret_ai is not None:
                    if ring_hits >= 11 and mid_hits <= 9 and center_px >= 6 * vertical_scale:
                        cls = ret_ai.classify(bgr, cx_i, cy_i, vertical_scale=vertical_scale)
                        if cls is not None:
                            if cls.label == "red" and cls.confidence >= 0.70:
                                return (
                                    CastReticle(
                                        state="red",
                                        cx=cx_i,
                                        cy=cy_i,
                                        score=cls.confidence,
                                        coverage=ring_hits / 36.0,
                                        transitions=mid_hits,
                                        inner_bright=px,
                                    ),
                                    had_oversized,
                                )
                            continue
                if (not require_ai) and ring_hits >= 16 and mid_hits <= 6 and center_px >= 12 * vertical_scale:
                    return (
                        CastReticle(
                            state="red",
                            cx=cx_i,
                            cy=cy_i,
                            score=fill_ratio,
                            coverage=ring_hits / 36.0,
                            transitions=mid_hits,
                            inner_bright=px,
                        ),
                        had_oversized,
                    )
            return (None, had_oversized)

        red = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 150)
        ).astype(np.uint8) * 255
        red[hud > 0] = 0
        red_hit, had_oversized = _scan_red_mask(red, require_ai=False)
        if red_hit is not None:
            return red_hit

        # Sunset/warm-sand fallback: when large warm orange-red sand merges with the thin crimson
        # reticle into an oversized connected component, isolate locally prominent thin red strokes
        # via morphological top-hat and require AI confirmation to prevent false positives.
        if allow_warm_fallback and had_oversized and ret_ai is not None:
            sub_bgr = bgr[oy : oy + rh, ox : ox + rw]
            b_ch = sub_bgr[:, :, 0].astype(np.int16)
            g_ch = sub_bgr[:, :, 1].astype(np.int16)
            r_ch = sub_bgr[:, :, 2].astype(np.int16)
            red_prom = np.clip(r_ch - np.maximum(g_ch, b_ch), 0, 255).astype(np.uint8)
            red_th = cv2.morphologyEx(
                red_prom,
                cv2.MORPH_TOPHAT,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            red_local = (
                (red_th >= 22)
                & ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
                & (hsv[:, :, 1] >= 100)
                & (hsv[:, :, 2] >= 130)
            ).astype(np.uint8) * 255
            red_local[hud > 0] = 0
            red_hit_local, _ = _scan_red_mask(red_local, require_ai=True)
            if red_hit_local is not None:
                return red_hit_local
        return None

    @timed_fn("recognition")
    def detect_cast_reticle(
        self,
        bgr: Frame,
        *,
        hint_xy: tuple[int, int] | None = None,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> CastReticle | None:
        """Locate and classify the fishing cast reticle."""
        bgr = coastal_reference_frame(bgr, horizontal_scale)
        if vertical_scale != self._template_vertical_scale:
            self._load_templates(vertical_scale)
        h, w = bgr.shape[:2]
        hud = _cast_hud_mask(h, w)

        # Fast path A: when previous reticle position is known, check both white bobber and
        # hollow red ring inside a local 360x280 crop (~5-8 ms vs ~150-300 ms full frame!).
        if hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0 = max(0, hx - 180)
            y0 = max(0, hy - 140)
            x1 = min(w, hx + 180)
            y1 = min(h, hy + 140)
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                sub_bgr = bgr[y0:y1, x0:x1]
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                sub_hud = hud[y0:y1, x0:x1]
                if self._bobber_templates:
                    sub_hp = whiteness_highpass(sub_hsv)
                    sub_hp[sub_hud > 0] = 0
                    local_best = self._match_bobber_in_crop(
                        sub_hp, x0, y0, fast_scale=self._last_bobber_scale
                    )
                    if local_best is not None and local_best[0] >= _BOBBER_MATCH_THRESHOLD:
                        score, scale, cx, cy = local_best
                        # Expand ring check ROI slightly if matched near local crop edge.
                        if (cx - x0) >= 95 and (x1 - cx) >= 95 and (cy - y0) >= 95 and (y1 - cy) >= 95:
                            hit_ret = self._classify_bobber_ring(sub_hsv, x0, y0, score, scale, cx, cy)
                        else:
                            rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                            rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                            ring_hsv = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                            hit_ret = self._classify_bobber_ring(ring_hsv, rx0, ry0, score, scale, cx, cy)
                        hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy, vertical_scale)
                        if hit_ret is not None:
                            return hit_ret
                local_red = self._detect_red_reticle(
                    bgr, sub_hsv, sub_hud, vertical_scale, ox=x0, oy=y0,
                )
                if local_red is not None:
                    return local_red

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Full-frame 0.5x coarse-to-fine bobber match + elliptical ring continuity check.
        if self._bobber_templates:
            hp = whiteness_highpass(hsv)
            hp[hud > 0] = 0
            best: tuple[float, float, int, int] | None = None
            if self._bobber_templates_half and h >= 120 and w >= 120:
                hp_half = cv2.resize(hp, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                hh_img, hw_img = hp_half.shape[:2]
                peaks: list[tuple[float, int, int]] = []
                coarse_floor = _BOBBER_MATCH_THRESHOLD - 0.16
                # Every other scale across miss/hit (6 coarse matches instead of 12) covers
                # the full 0.78..1.38 scale range, then full-res refines with all 12 templates.
                for idx_t, (_, _, tpl_h) in enumerate(self._bobber_templates_half):
                    if len(self._bobber_templates_half) >= 12 and (idx_t % 2 == 1):
                        continue
                    th, tw = tpl_h.shape[:2]
                    if hh_img < th or hw_img < tw:
                        continue
                    res_h = cv2.matchTemplate(hp_half, tpl_h, cv2.TM_CCOEFF_NORMED)
                    _, mv, _, ml = cv2.minMaxLoc(res_h)
                    if float(mv) >= coarse_floor:
                        peaks.append((float(mv), (int(ml[0]) + tw // 2) * 2, (int(ml[1]) + th // 2) * 2))
                peaks.sort(key=lambda item: item[0], reverse=True)
                chosen: list[tuple[int, int]] = []
                for _, px, py in peaks:
                    if all(abs(px - ox) > 28 or abs(py - oy) > 28 for ox, oy in chosen):
                        chosen.append((px, py))
                        if len(chosen) >= 4:
                            break
                for px, py in chosen:
                    x0 = max(0, px - 52)
                    y0 = max(0, py - 52)
                    x1 = min(w, px + 52)
                    y1 = min(h, py + 52)
                    best = self._match_bobber_in_crop(hp[y0:y1, x0:x1], x0, y0, best)
            else:
                best = self._match_bobber_in_crop(hp, 0, 0)

            if best is not None and best[0] >= _BOBBER_MATCH_THRESHOLD:
                score, scale, cx, cy = best
                rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                hit_ret = self._classify_bobber_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy, vertical_scale)
                if hit_ret is not None:
                    return hit_ret

        # 2. Hollow red invalid cast indicator on dry land (rejects solid red lanterns/props).
        return self._detect_red_reticle(bgr, hsv, hud, vertical_scale)


def detect_runtime_reticle(
    coastal: CoastalVisionProtocol,
    runtime: RuntimeProtocol,
    frame: Frame,
    *,
    hint_xy: tuple[int, int] | None = None,
    horizontal_scale: float | None = None,
) -> CastReticle | None:
    scale = runtime.capture_vertical_scale
    hs = clamp_hs(
        horizontal_scale_of(runtime) if horizontal_scale is None else horizontal_scale
    )
    if hs < 0.999:
        try:
            return coastal.detect_cast_reticle(
                frame, hint_xy=hint_xy, vertical_scale=scale, horizontal_scale=hs,
            )
        except TypeError:
            pass
    return coastal.detect_cast_reticle(frame, hint_xy=hint_xy, vertical_scale=scale)
