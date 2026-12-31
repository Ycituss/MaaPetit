"""Registration-free ONNX unified route & inland-water semantic segmenter for 《星布谷地》(Petit Planet).

Runs pure-CPU ONNX inference with zero extra Python dependencies by reusing
ObsycFramework's bundled ONNX Runtime shared library via `ort_ctypes` (with
automatic fallback to OpenCV's `cv2.dnn` CPU backend):

`InlandSegmenterAI` (`resource/model/inland/inland_seg.onnx`, MobileNetV2 + /2-FPN, 480x288):
  - class 0: background (grass, cliffs, waterfalls, tree canopies, buildings, furniture, player, HUD)
  - class 1: white_line (耕种土路 + 绿茵场 white route ribbon across day/dusk/night/shadows)
  - class 2: inland_water (inland lakes, ponds, sunken ponds, and rivers across all lighting)
  - class 3: tilled_soil (耕种土路 roadbed surrounding the white route line; feeds both pond fishing
             soil-guided white-line extraction and auto tree chopping route segmentation)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import cv2
import numpy as np

from obsyc.agent.coastal_ai import _OnnxNet, _get_model, _infer_net, _load_onnx_net, _net_backend_name, _net_ready
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.ort_ctypes import DmlCacheKey, OrtCtypesSession
from obsyc.agent.tree_chopping.vision import build_player_sprite_mask

INLAND_SEG_MODEL_PATH = RESOURCE / "model" / "inland" / "inland_seg.onnx"
INLAND_SEG_V6_MODEL_PATH = RESOURCE / "model" / "inland" / "inland_seg_v6.onnx"
INLAND_SEG_V4_MODEL_PATH = RESOURCE / "model" / "inland" / "inland_seg_v4.onnx"
_INLAND_SEG_INPUT_W = 480
_INLAND_SEG_INPUT_H = 288
_INLAND_SEG_V4_INPUT_W = 320
_INLAND_SEG_V4_INPUT_H = 192
DEFAULT_INLAND_LINE_MODEL = "v7"
INLAND_LINE_MODEL_KEYS: tuple[str, ...] = ("v7", "v6", "v4")
_INLAND_LINE_MODEL_SPECS: dict[str, tuple[Path, int, int]] = {
    "v7": (INLAND_SEG_MODEL_PATH, _INLAND_SEG_INPUT_W, _INLAND_SEG_INPUT_H),
    "v6": (INLAND_SEG_V6_MODEL_PATH, _INLAND_SEG_INPUT_W, _INLAND_SEG_INPUT_H),
    "v4": (INLAND_SEG_V4_MODEL_PATH, _INLAND_SEG_V4_INPUT_W, _INLAND_SEG_V4_INPUT_H),
}
_SOIL_CV_W = 480
_SOIL_CV_H = 270


def normalize_inland_line_model(raw: object) -> str:
    """Normalize an inland white-line model selector (`'v7'`, `'v6'`, or `'v4'`)."""
    val = str(raw or DEFAULT_INLAND_LINE_MODEL).strip().lower()
    return val if val in _INLAND_LINE_MODEL_SPECS else DEFAULT_INLAND_LINE_MODEL


def _shift_bool(mask: MaskBool, dx: int, dy: int) -> MaskBool:
    h, w = mask.shape[:2]
    out = np.zeros_like(mask)
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    xd0, xd1 = max(0, dx), max(0, dx) + (xs1 - xs0)
    yd0, yd1 = max(0, dy), max(0, dy) + (ys1 - ys0)
    if xs1 > xs0 and ys1 > ys0:
        out[yd0:yd1, xd0:xd1] = mask[ys0:ys1, xs0:xs1]
    return out


def _build_valid_land_mask(
    h: int,
    w: int,
    water_mask: Frame | None = None,
    *,
    exclude_north_cliff: bool = True,
) -> MaskBool:
    water_excl = np.zeros((h, w), dtype=bool)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        wm = (
            water_mask
            if water_mask.shape[:2] == (h, w)
            else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        wm_b = wm > 0
        wm_dil = cv2.dilate(wm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        if exclude_north_cliff:
            # Exclude vertical north pond cliff bank (0..16 px above water at 480x270, ~42 px at 720p)
            # without clipping horizontal white-line tracks laid flush along a pond's north shore.
            cliff_n = _shift_bool(wm_b, 0, -6) | _shift_bool(wm_b, 0, -12) | _shift_bool(wm_b, 0, -16)
            water_excl = wm_dil | cliff_n
        else:
            water_excl = wm_dil

    hud = np.zeros((h, w), dtype=bool)
    hud[: int(h * 0.12), int(w * 0.56) :] = True
    hud[: int(h * 0.14), : int(w * 0.16)] = True
    hud[int(h * 0.12) : int(h * 0.34), : int(w * 0.24)] = True
    hud[int(h * 0.84) :, : int(w * 0.16)] = True
    hud[int(h * 0.74) :, int(w * 0.86) :] = True
    hud[int(h * 0.94) :, int(w * 0.82) :] = True
    player_m = build_player_sprite_mask(h, w) > 0
    return (~water_excl) & (~hud) & (~player_m)


def _extract_thin_ribbons_in_corridor(
    im_bgr: Frame,
    corridor: MaskBool,
    valid_land: MaskBool,
    soil_b: MaskBool,
    *,
    sat_max: int,
    tophat_min: int,
    lum_delta: float,
    lum_floor: float,
    min_area: int,
    min_span: int,
    min_halo_soil_ratio: float,
) -> Frame:
    """Extract thin bright white-line ribbons strictly inside a verified tilled-soil corridor."""
    h, w = im_bgr.shape[:2]
    lab = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]
    S = hsv[:, :, 1]

    soil_pixels = L[soil_b]
    if soil_pixels.size < 120:
        return np.zeros((h, w), dtype=np.uint8)
    # Use lower-middle soil median (45th pct) so embedded white-line pixels don't lift the baseline.
    soil_L_ref = float(np.percentile(soil_pixels, 45))

    # Separable rectangular morphological opening (~3x faster than elliptical on CPU).
    k_th = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    L_open = cv2.morphologyEx(L, cv2.MORPH_OPEN, k_th)
    L_tophat = cv2.subtract(L, L_open)

    cand = (
        corridor
        & valid_land
        & (L_tophat >= tophat_min)
        & (L >= max(lum_floor, soil_L_ref + lum_delta))
        & (S <= sat_max)
    ).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    dist = cv2.distanceTransform(cand, cv2.DIST_L2, 5)
    fat = (dist > 6.5).astype(np.uint8) * 255
    if int(np.count_nonzero(fat)) > 0:
        cand[cv2.dilate(fat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0] = 0

    num_w, lbl_w, stats_w, _ = cv2.connectedComponentsWithStats(cand)
    wl = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_w):
        area = int(stats_w[i, cv2.CC_STAT_AREA])
        bw = int(stats_w[i, cv2.CC_STAT_WIDTH])
        bh = int(stats_w[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or max(bw, bh) < min_span:
            continue
        if (area / max(1.0, float(bw * bh))) > 0.68 and min(bw, bh) > 14:
            continue
        comp = (lbl_w == i).astype(np.uint8) * 255
        halo = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) & (~comp)
        hp = int(np.count_nonzero(halo))
        if hp > 0 and (int(np.count_nonzero((halo > 0) & soil_b)) / hp) < min_halo_soil_ratio:
            continue
        wl[lbl_w == i] = 255
    return wl


def extract_soil_guided_white_line(
    bgr: Frame,
    soil_mask: Frame,
    water_mask: Frame | None = None,
    seed_line_mask: Frame | None = None,
) -> Frame:
    """Lighting-agnostic (~3 ms at 480x270) bright-ridge white-line extractor anchored inside neural `soil_mask`.

    Because the neural `tilled_soil` roadbed is 70-90 px wide and semantically rejects waterfalls,
    player outfits, beach loungers, and stone paths, confining local Lab Top-Hat ridge extraction
    strictly inside `soil_mask` recovers crisp 90-degree corners, Z-bends, oblique off-track lines,
    and cool-blue night tracks without relying on global grass percentiles or brittle HSV windows.
    """
    if bgr.ndim != 3 or bgr.size == 0 or soil_mask.ndim < 2 or soil_mask.size == 0:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    oh, ow = bgr.shape[:2]
    w, h = _SOIL_CV_W, _SOIL_CV_H
    im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if (oh, ow) != (h, w) else bgr
    sm = soil_mask if soil_mask.shape[:2] == (h, w) else cv2.resize(soil_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    valid_land = _build_valid_land_mask(h, w, water_mask, exclude_north_cliff=False)
    soil_u8 = ((sm > 0) & valid_land).astype(np.uint8) * 255
    if int(np.count_nonzero(soil_u8)) < 260:
        return np.zeros((oh, ow), dtype=np.uint8)

    # Close across the embedded white ribbon (including any neural white-line pixels) so the
    # corridor spans wide 90-degree corner apexes and oblique bends seamlessly.
    road_seed = soil_u8.copy()
    if seed_line_mask is not None and seed_line_mask.ndim >= 2 and seed_line_mask.size > 0:
        lm = (
            seed_line_mask
            if seed_line_mask.shape[:2] == (h, w)
            else cv2.resize(seed_line_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        road_seed[(lm > 0) & valid_land] = 255
    soil_closed = cv2.morphologyEx(road_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    soil_b = soil_u8 > 0
    corridor = (soil_closed > 0) & valid_land

    wl = _extract_thin_ribbons_in_corridor(
        im,
        corridor,
        valid_land,
        soil_b,
        sat_max=134,
        tophat_min=22,
        lum_delta=24.0,
        lum_floor=80.0,
        min_area=42,
        min_span=15,
        min_halo_soil_ratio=0.30,
    )
    return cv2.resize(wl, (ow, oh), interpolation=cv2.INTER_NEAREST) if (oh, ow) != (h, w) else wl


def extract_soil_sandwich_white_line(
    bgr: Frame,
    water_mask: Frame | None = None,
    soil_mask: Frame | None = None,
) -> Frame:
    """Fast (~5 ms at 480x270) geometry-guided Lab Top-Hat white-line extractor inside brown tilled soil.

    When a neural `soil_mask` is provided with sufficient area, delegates to `extract_soil_guided_white_line`.
    Otherwise falls back to pure-CV Lab `a*` soil segmentation + opposing-side Soil-Sandwich corridor.
    """
    if bgr.ndim != 3 or bgr.size == 0:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    if soil_mask is not None and soil_mask.ndim >= 2 and int(np.count_nonzero(soil_mask)) >= 1200:
        return extract_soil_guided_white_line(bgr, soil_mask, water_mask=water_mask)

    oh, ow = bgr.shape[:2]
    w, h = _SOIL_CV_W, _SOIL_CV_H
    im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if (oh, ow) != (h, w) else bgr

    valid_land = _build_valid_land_mask(h, w, water_mask, exclude_north_cliff=True)
    if int(np.count_nonzero(valid_land)) < 3800:
        return np.zeros((oh, ow), dtype=np.uint8)

    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    a_ch = lab[:, :, 1]

    # Use 22nd percentile (not 42nd) so large-water scenes where tilled soil occupies ~45% of remaining
    # land still anchor cleanly on cooler green grass rather than pulling the baseline up into soil.
    grass_a = float(np.percentile(a_ch[valid_land], 22))
    L_p88 = float(np.percentile(L[valid_land], 88))
    if L_p88 < 20.0:
        return np.zeros((oh, ow), dtype=np.uint8)

    soil_a_margin = 9.0 if L_p88 < 145.0 else 11.5
    soil_raw = (valid_land & (a_ch >= grass_a + soil_a_margin) & (L <= L_p88)).astype(np.uint8) * 255
    soil_clean = cv2.morphologyEx(soil_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    soil_clean = cv2.morphologyEx(soil_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    num_s, lbl_s, stats_s, _ = cv2.connectedComponentsWithStats(soil_clean)
    soil_road = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_s):
        if int(stats_s[i, cv2.CC_STAT_AREA]) >= 200:
            soil_road[lbl_s == i] = 255
    if int(np.count_nonzero(soil_road)) < 350:
        return np.zeros((oh, ow), dtype=np.uint8)

    soil_b = soil_road > 0
    sandwich = np.zeros((h, w), dtype=bool)
    for d in (6, 9, 12):
        sandwich |= _shift_bool(soil_b, -d, 0) & _shift_bool(soil_b, d, 0)
        sandwich |= _shift_bool(soil_b, 0, -d) & _shift_bool(soil_b, 0, d)
        dd = int(round(d * 0.72))
        sandwich |= _shift_bool(soil_b, -dd, -dd) & _shift_bool(soil_b, dd, dd)
        sandwich |= _shift_bool(soil_b, -dd, dd) & _shift_bool(soil_b, dd, -dd)
    border = np.zeros((h, w), dtype=bool)
    border[:14, :] = True
    border[-14:, :] = True
    soil_dil = cv2.dilate(soil_road, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    corridor = (
        cv2.dilate(
            (sandwich | (border & soil_dil)).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        > 0
    )

    wl = _extract_thin_ribbons_in_corridor(
        im,
        corridor,
        valid_land,
        soil_b,
        sat_max=124,
        tophat_min=15,
        lum_delta=18.0,
        lum_floor=78.0,
        min_area=50,
        min_span=15,
        min_halo_soil_ratio=0.26,
    )
    return cv2.resize(wl, (ow, oh), interpolation=cv2.INTER_NEAREST) if (oh, ow) != (h, w) else wl


def _gate_cv_components_by_neural_seed(wl_cv: Frame, wl_nn: Frame) -> Frame:
    """Keep only `wl_cv` connected components touching a dilated halo of neural `wl_nn`.

    Prevents CV soil/bright-ridge refinement from spawning standalone false-positive islands on
    dark wooden bridges, stairs, or furniture where the neural segmenter had zero white-line
    response, while still bridging broken 90-degree corners and Z-bend gaps directly connected to
    the neural white line.
    """
    if int(np.count_nonzero(wl_cv)) == 0:
        return wl_cv
    if int(np.count_nonzero(wl_nn)) < 200:
        return wl_cv
    h, w = wl_cv.shape[:2]
    sw, sh = _SOIL_CV_W, _SOIL_CV_H
    cv_s = wl_cv if (h, w) == (sh, sw) else cv2.resize(wl_cv, (sw, sh), interpolation=cv2.INTER_NEAREST)
    nn_s = wl_nn if wl_nn.shape[:2] == (sh, sw) else cv2.resize(wl_nn, (sw, sh), interpolation=cv2.INTER_NEAREST)
    halo = cv2.dilate((nn_s > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
    num, lbl, _, _ = cv2.connectedComponentsWithStats((cv_s > 0).astype(np.uint8), connectivity=8)
    kept = np.zeros((sh, sw), dtype=np.uint8)
    for i in range(1, num):
        comp = lbl == i
        if np.any(comp & halo):
            kept[comp] = 255
    return cv2.resize(kept, (w, h), interpolation=cv2.INTER_NEAREST) if (h, w) != (sh, sw) else kept


@dataclass(frozen=True)
class InlandSegResult:
    white_line_mask: Frame
    water_mask: Frame
    white_line_px: int
    water_px: int
    soil_mask: Frame | None = None
    soil_px: int = 0


class InlandSegmenterAI:
    """Thread-safe MobileNetV2-FPN unified route & water segmenter (`bg / white_line / inland_water / tilled_soil`)."""

    def __init__(
        self,
        model_path: Path = INLAND_SEG_MODEL_PATH,
        *,
        input_w: int = _INLAND_SEG_INPUT_W,
        input_h: int = _INLAND_SEG_INPUT_H,
        prefer_ort: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_w = int(input_w)
        self.input_h = int(input_h)
        self._lock = threading.Lock()
        self._net: _OnnxNet | None = _load_onnx_net(
            self.model_path,
            prefer_ort=prefer_ort,
            warmup_shape=(1, 3, self.input_h, self.input_w),
        )

    @property
    def ready(self) -> bool:
        return _net_ready(self._net)

    @property
    def backend(self) -> str:
        return _net_backend_name(self._net)

    def close(self) -> None:
        with self._lock:
            net = self._net
            self._net = None
        if isinstance(net, OrtCtypesSession):
            net.close()

    def segment(
        self,
        bgr: Frame,
        *,
        white_line_thr: float = 0.42,
        water_thr: float = 0.50,
        soil_thr: float = 0.45,
        refine_white_line_cv: bool = True,
    ) -> InlandSegResult | None:
        if self._net is None or bgr.size == 0:
            return None

        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(
            small, 1.0 / 255.0, (self.input_w, self.input_h), swapRB=True, crop=False
        )
        with self._lock:
            net = self._net
            if net is None:
                return None
            out = _infer_net(net, blob)

        logits = out[0] if out.ndim == 4 else out  # (C, H, W), C=3 or 4
        logits = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=0, keepdims=True)

        wl_s = (probs[1] >= float(white_line_thr)).astype(np.uint8) * 255
        wa_s = (probs[2] >= float(water_thr)).astype(np.uint8) * 255

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        wa_s = cv2.morphologyEx(wa_s, cv2.MORPH_OPEN, k3)

        wl_full = cv2.resize(wl_s, (w, h), interpolation=cv2.INTER_NEAREST)
        wa_full = cv2.resize(wa_s, (w, h), interpolation=cv2.INTER_NEAREST)

        soil_full: Frame | None = None
        soil_px = 0
        if probs.shape[0] >= 4:
            so_s = (probs[3] >= float(soil_thr)).astype(np.uint8) * 255
            so_s = cv2.morphologyEx(so_s, cv2.MORPH_OPEN, k3)
            soil_full = cv2.resize(so_s, (w, h), interpolation=cv2.INTER_NEAREST)
            soil_full[wa_full > 0] = 0
            soil_px = int(np.count_nonzero(soil_full))

        if refine_white_line_cv and bgr.ndim == 3:
            nn_wl_px = int(np.count_nonzero(wl_full))
            if soil_full is not None:
                # Require stronger soil coverage when neural white_line had zero response so wooden
                # bridges / brown furniture never spawn standalone tracks out of thin air.
                min_soil = 1200 if nn_wl_px >= 200 else 3500
                wl_cv = (
                    extract_soil_guided_white_line(bgr, soil_full, water_mask=wa_full, seed_line_mask=wl_full)
                    if soil_px >= min_soil
                    else None
                )
            else:
                wl_cv = extract_soil_sandwich_white_line(bgr, water_mask=wa_full) if nn_wl_px >= 200 else None
            if wl_cv is not None and int(np.count_nonzero(wl_cv)) > 0:
                wl_cv = _gate_cv_components_by_neural_seed(wl_cv, wl_full)
                if int(np.count_nonzero(wl_cv)) > 0:
                    wl_full = cv2.bitwise_or(wl_full, wl_cv)
                    wl_full[wa_full > 0] = 0
        return InlandSegResult(
            white_line_mask=wl_full,
            water_mask=wa_full,
            white_line_px=int(np.count_nonzero(wl_full)),
            water_px=int(np.count_nonzero(wa_full)),
            soil_mask=soil_full,
            soil_px=soil_px,
        )


_inland_seg_singletons: dict[str, dict[DmlCacheKey, InlandSegmenterAI | None]] = {key: {} for key in INLAND_LINE_MODEL_KEYS}


def get_inland_segmenter(model: str = DEFAULT_INLAND_LINE_MODEL) -> InlandSegmenterAI | None:
    """Share one segmenter per line model and DirectML setting."""
    key = normalize_inland_line_model(model)
    model_path, input_w, input_h = _INLAND_LINE_MODEL_SPECS[key]
    return _get_model(
        _inland_seg_singletons[key], lambda: InlandSegmenterAI(model_path, input_w=input_w, input_h=input_h),
    )
