"""Registration-free 5-class view-generalized ONNX segmenter for 《星布谷地》(Petit Planet) tree chopping.

Runs pure-CPU ONNX inference with zero extra Python dependencies by reusing
ObsycFramework's bundled ONNX Runtime shared library via `ort_ctypes` (with
automatic fallback to OpenCV's `cv2.dnn` CPU backend):

`ChopViewGenSegmenterAI` (`resource/model/tree/chop_viewgen_seg.onnx`, MobileNetV2 + /2-FPN, 480x288):
  - class 0: background (grass, tree trunks, canopies, sky, stone paths, buildings, player, HUD)
  - class 1: white_line (耕种土路 + 绿茵场 white route ribbon across top-down & low-angle views)
  - class 2: inland_water (inland lakes, ponds, rivers)
  - class 3: tilled_soil (耕种土路 roadbed surrounding the white line)
  - class 4: chop_tile (原始沙土路 chop spots beside the white-line route)

Supports optional inference-time lower-screen under-feet ROI masking (`low_angle_roi=True`)
for low-angle backward-walk mode so only the road and chop tiles immediately around/below the
player's feet are kept, eliminating distant clutter, sky, and parallel-road interference.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import cv2
import numpy as np

from obsyc.agent.coastal_ai import _OnnxNet, _get_model, _infer_net, _load_onnx_net, _net_backend_name, _net_ready
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.img_types import Frame
from obsyc.agent.ort_ctypes import DmlCacheKey, OrtCtypesSession
from .vision import build_chop_hud_mask

CHOP_VIEWGEN_MODEL_PATH = RESOURCE / "model" / "tree" / "chop_viewgen_seg.onnx"
_VIEWGEN_INPUT_W = 480
_VIEWGEN_INPUT_H = 288
DEFAULT_LINE_THR = 0.45
DEFAULT_SOIL_THR = 0.45
DEFAULT_CHOP_THR = 0.48

# Normalized 16:9 under-feet ROI fractions for low-angle backward-walk mode:
# - White-line & roadbed ROI focuses strictly on the bottom ground band below/around the feet
#   (`y in [0.695, 1.000]`, i.e. `y in [500, 720]` at 1280x720) so distant parallel roads and sky are ignored.
# - Ready-to-chop side tile ROI starts slightly higher (`y in [0.638, 1.000]`, i.e. `y >= 460` at 1280x720)
#   so approaching/ready flank tiles beside the feet remain fully visible.
LOW_ANGLE_LINE_ROI_Y_MIN_FRAC: float = 0.694
LOW_ANGLE_LINE_ROI_X_MIN_FRAC: float = 0.085
LOW_ANGLE_LINE_ROI_X_MAX_FRAC: float = 0.915

LOW_ANGLE_CHOP_ROI_Y_MIN_FRAC: float = 0.625
LOW_ANGLE_CHOP_ROI_X_MIN_FRAC: float = 0.105
LOW_ANGLE_CHOP_ROI_X_MAX_FRAC: float = 0.895


def build_low_angle_player_mask(h: int, w: int) -> Frame:
    """Return a uint8 mask excluding the center character column in low-angle backward-walk view.

    Uses a generous camera-to-ground cutout (`x in [43%, 57%]`, `y in [34%, 80.8%]`, i.e. `y <= 582`
    at 1280x720) so different character heights, outfits, white shoes, or facing directions (`S` vs `A`/`D`)
    never leak into the ground white-line mask (`y >= 582`), while leaving side chop flanks untouched.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = int(round(h * 0.34)), int(round(h * 0.808))
    x0, x1 = int(round(w * 0.43)), int(round(w * 0.57))
    mask[y0:y1, x0:x1] = 255
    return mask


def build_low_angle_line_roi_mask(h: int, w: int) -> Frame:
    """Return a uint8 ROI mask (255 = keep) restricting white-line/soil decoding to under-feet ground."""
    roi = np.zeros((h, w), dtype=np.uint8)
    y0 = int(round(h * LOW_ANGLE_LINE_ROI_Y_MIN_FRAC))
    x0 = int(round(w * LOW_ANGLE_LINE_ROI_X_MIN_FRAC))
    x1 = int(round(w * LOW_ANGLE_LINE_ROI_X_MAX_FRAC))
    roi[y0:h, x0:x1] = 255
    roi[build_chop_hud_mask(h, w) > 0] = 0
    roi[build_low_angle_player_mask(h, w) > 0] = 0
    return roi


def build_low_angle_chop_roi_mask(h: int, w: int) -> Frame:
    """Return a uint8 ROI mask (255 = keep) restricting chop-tile decoding to near-feet flanks."""
    roi = np.zeros((h, w), dtype=np.uint8)
    y0 = int(round(h * LOW_ANGLE_CHOP_ROI_Y_MIN_FRAC))
    x0 = int(round(w * LOW_ANGLE_CHOP_ROI_X_MIN_FRAC))
    x1 = int(round(w * LOW_ANGLE_CHOP_ROI_X_MAX_FRAC))
    roi[y0:h, x0:x1] = 255
    roi[build_chop_hud_mask(h, w) > 0] = 0
    roi[build_low_angle_player_mask(h, w) > 0] = 0
    return roi


@dataclass(frozen=True)
class ViewGenSegResult:
    white_line_mask: Frame
    soil_mask: Frame
    chop_tile_mask: Frame
    water_mask: Frame
    white_line_px: int
    soil_px: int
    chop_tile_px: int
    water_px: int


class ChopViewGenSegmenterAI:
    """Thread-safe 5-class MobileNetV2-FPN segmenter (`bg / white_line / water / tilled_soil / chop_tile`)."""

    def __init__(
        self,
        model_path: Path = CHOP_VIEWGEN_MODEL_PATH,
        *,
        input_w: int = _VIEWGEN_INPUT_W,
        input_h: int = _VIEWGEN_INPUT_H,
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
        line_thr: float = DEFAULT_LINE_THR,
        soil_thr: float = DEFAULT_SOIL_THR,
        chop_thr: float = DEFAULT_CHOP_THR,
        low_angle_roi: bool = True,
    ) -> ViewGenSegResult | None:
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

        logits = out[0] if out.ndim == 4 else out  # (5, H, W)
        if logits.ndim != 3 or logits.shape[0] < 5:
            return None
        logits = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=0, keepdims=True)

        def _up_bin(prob_map: Frame, thr: float) -> Frame:
            pm = prob_map.astype(np.float32)
            if pm.shape != (h, w):
                pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
            return (pm >= float(thr)).astype(np.uint8) * 255

        wl_full = _up_bin(probs[1], line_thr)
        wa_full = _up_bin(probs[2], 0.50)
        so_full = _up_bin(probs[3], soil_thr)
        ch_full = _up_bin(probs[4], chop_thr)

        if low_angle_roi:
            line_roi = build_low_angle_line_roi_mask(h, w) == 0
            chop_roi = build_low_angle_chop_roi_mask(h, w) == 0
            wl_full[line_roi] = 0
            so_full[line_roi] = 0
            ch_full[chop_roi] = 0
        else:
            hud = build_chop_hud_mask(h, w) > 0
            wl_full[hud] = 0
            so_full[hud] = 0
            ch_full[hud] = 0

        # Ensure white_line takes priority over soil/chop_tile at thin borders
        so_full[wl_full > 0] = 0
        ch_full[wl_full > 0] = 0

        return ViewGenSegResult(
            white_line_mask=wl_full,
            soil_mask=so_full,
            chop_tile_mask=ch_full,
            water_mask=wa_full,
            white_line_px=int(np.count_nonzero(wl_full)),
            soil_px=int(np.count_nonzero(so_full)),
            chop_tile_px=int(np.count_nonzero(ch_full)),
            water_px=int(np.count_nonzero(wa_full)),
        )


_viewgen_singletons: dict[DmlCacheKey, ChopViewGenSegmenterAI | None] = {}


def get_chop_viewgen_segmenter() -> ChopViewGenSegmenterAI | None:
    return _get_model(_viewgen_singletons, ChopViewGenSegmenterAI)
