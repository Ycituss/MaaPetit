"""Registration-free ONNX AI vision detectors for 《星布谷地》(Petit Planet) fishing.

Runs pure-CPU ONNX inference with zero extra Python dependencies by reusing
MaaFramework's bundled ONNX Runtime shared library via `ctypes` (with automatic
fallback to OpenCV's `cv2.dnn` CPU backend), loading ONNX weights from memory
buffers so install paths containing non-ASCII characters work reliably:

1. `FishDetectorAI` (`resource/model/fish/fish_det.onnx`, YOLOv8n 640x384):
   Detects ordinary fish shadows / schools (`class 0`) and gold-rimmed high-quality
   fish (`class 1`) across all coastal weather/lighting conditions (day, overcast,
   shallow teal morning, warm sunset, night, HDR, low-gfx) as well as the Galactic
   Bazaar canal.
2. `CoastalSegmenterAI` (`resource/model/coastal/coastal_seg.onnx`, MobileNetV2-FPN 320x192):
   Segments open fish-bearing ocean (`class 1`) and wooden coastal piers/ramps
   (`class 2`) while rejecting inland grass, snow, rocks, and town plazas (`class 0`),
   enabling lighting-invariant coastline tracking and proactive pier bypass.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
from typing import Protocol

import cv2
import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.daily.runtime import RESOURCE
from maapetit.agent.ort_ctypes import (
    DmlCacheKey, ManualDevice, OrtCtypesSession, _dml_enabled, create_ort_session, dml_cache_key,
    record_cv_fallback,
)
from maapetit.agent.model_metrics import ColdOnce, run_with_metrics
from maapetit.agent.time_budget import timed_fn


FISH_MODEL_PATH = RESOURCE / "model" / "fish" / "fish_det.onnx"
SAKURA_FISH_MODEL_PATH = RESOURCE / "model" / "fish" / "fish_det_sakura.onnx"
COASTAL_SEG_MODEL_PATH = RESOURCE / "model" / "coastal" / "coastal_seg.onnx"
RETICLE_CLS_MODEL_PATH = RESOURCE / "model" / "coastal" / "reticle_cls.onnx"

_FISH_INPUT_W = 640
_FISH_INPUT_H = 384
_SAKURA_INPUT_SIZE = 960
_WATER_SURFACE = "default"
_WATER_SURFACE_LOCK = threading.Lock()
_SEG_INPUT_W = 320
_SEG_INPUT_H = 192
_RETICLE_CROP_W = 192
_RETICLE_CROP_H = 144
_RETICLE_INPUT_SIZE = 96
RETICLE_CLASSES: tuple[str, ...] = ("none", "miss", "solid", "red")

_DEFAULT_PLAYER_XY = (640.0, 420.0)


@dataclass(frozen=True)
class FishDetection:
    cx: float
    cy: float
    box: tuple[int, int, int, int]
    area_px: int
    confidence: float
    is_gold: bool
    dist_to_player: float


@dataclass(frozen=True)
class CoastalSegResult:
    ocean_mask: Frame
    pier_mask: Frame
    ocean_px: int


@dataclass(frozen=True)
class ReticleClassification:
    label: str  # "none" | "miss" | "solid" | "red"
    confidence: float
    probs: tuple[float, float, float, float]


@dataclass(frozen=True)
class PierAbsent:
    """No meaningful wooden-pier silhouette is present in the frame (`total_px < 4000`)."""

    total_px: int = 0


@dataclass(frozen=True)
class PierDetected:
    """Wooden-pier geometry measured from a non-trivial pier mask (`total_px >= 4000`)."""

    ahead_px: int
    near_feet_px: int
    total_px: int
    pier_left_x: float
    pier_right_x: float
    pier_top_y: float
    pier_bottom_y: float
    side_front_px: int
    blocking_center: bool
    triggers_bypass: bool


PierObstacle = PierDetected | PierAbsent


class _Cv2ModelNet:
    """Small adapter that keeps a cv2 net runnable and adds model timing."""

    def __init__(self, model_id: str, net: cv2.dnn.Net) -> None:
        self.model_id = model_id
        self._raw_net = net
        self._cold = ColdOnce()
        self._lock = threading.Lock()

    def run(self, blob: Frame) -> Frame:
        cold = self._cold.consume()
        record_cv_fallback(self.model_id)
        with self._lock:
            return run_with_metrics(self.model_id, "cv2", lambda: self._forward(blob), cold=cold)

    def _forward(self, blob: Frame) -> Frame:
        self._raw_net.setInput(blob)
        return self._raw_net.forward()


def _model_id_from_path(model_path: Path) -> str:
    path = Path(model_path)
    try:
        relative = path.resolve().relative_to((RESOURCE / "model").resolve())
        value = relative.with_suffix("").as_posix()
        return value or "unattributed"
    except (OSError, ValueError):
        return path.stem or "unattributed"


_OnnxNet = OrtCtypesSession | _Cv2ModelNet | cv2.dnn.Net


def _cpu_threads_for_model(model_id: str) -> int:
    """Keep ORT/platform defaults (0) except for the tiny 96x96 CPU classifier."""
    if model_id != "coastal/reticle_cls" or sys.platform == "darwin" or _dml_enabled():
        return 0
    # A full worker pool costs more to coordinate than this small crop needs.
    # Respect restricted CPU masks and leave small or unknown hosts on auto.
    affinity = getattr(os, "sched_getaffinity", None)
    try:
        available = len(affinity(0)) if affinity is not None else os.cpu_count()
    except (OSError, NotImplementedError):
        return 0
    return 4 if available is not None and available >= 8 else 0


def _load_onnx_net(
    model_path: Path, *, prefer_ort: bool = True, warmup_shape: tuple[int, ...],
) -> _OnnxNet | None:
    """Load an ONNX network from bytes so non-ASCII Windows paths never fail.

    Prefers MaaFramework's bundled ONNX Runtime library via `ctypes` for ~2x faster
    and ~7-11x lower-CPU pure-CPU inference, falling back transparently to `cv2.dnn`
    whenever the shared library is unavailable or initialization fails.
    """
    if not model_path.is_file():
        return None
    raw = model_path.read_bytes()
    if not raw:
        return None
    model_id = _model_id_from_path(model_path)
    if prefer_ort:
        ort_sess = create_ort_session(
            raw, warmup_shape=warmup_shape, model_id=model_id,
            intra_op_threads=_cpu_threads_for_model(model_id),
        )
        if ort_sess is not None:
            return ort_sess
    net = cv2.dnn.readNetFromONNX(np.frombuffer(raw, dtype=np.uint8))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return _Cv2ModelNet(model_id, net)


def _infer_net(net: _OnnxNet, blob: Frame) -> Frame:
    if isinstance(net, (OrtCtypesSession, _Cv2ModelNet)):
        return net.run(blob)
    model_id = str(getattr(net, "model_id", "unattributed") or "unattributed")

    def _raw_forward() -> Frame:
        net.setInput(blob)
        return net.forward()

    return run_with_metrics(model_id, "cv2", _raw_forward)


def _net_ready(net: _OnnxNet | None) -> bool:
    return net.ready if isinstance(net, OrtCtypesSession) else net is not None


def _net_backend_name(net: _OnnxNet | None) -> str:
    if not _net_ready(net):
        return "none"
    if isinstance(net, OrtCtypesSession):
        return "onnxruntime"
    return "opencv_dnn"


class FishDetectorAI:
    """Thread-safe ONNX fish & gold-fish detector (ORT CPU with `cv2.dnn` fallback).

    Default weights use YOLOv8n 640x384 with 2 classes (`fish`, `gold_fish`).
    Sakura water surface uses a dedicated YOLO11n 960x960 6-class model:
    `0: single_shadow`, `1: five_school`, `2: golden_shadow`, `3: bobber`,
    `4: aim_ring_solid`, `5: aim_ring_dashed`. Only shadow classes are used here.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        input_w: int | None = None,
        input_h: int | None = None,
        prefer_ort: bool = True,
        sakura: bool = False,
    ) -> None:
        self.sakura = bool(sakura)
        self.model_path = Path(model_path or (SAKURA_FISH_MODEL_PATH if self.sakura else FISH_MODEL_PATH))
        self.input_w = int(input_w or (_SAKURA_INPUT_SIZE if self.sakura else _FISH_INPUT_W))
        self.input_h = int(input_h or (_SAKURA_INPUT_SIZE if self.sakura else _FISH_INPUT_H))
        self.class_ids: tuple[int, ...] = (0, 1, 2) if self.sakura else (0, 1)
        self.fish_classes: tuple[int, ...] = (0, 1) if self.sakura else (0,)
        self.gold_class: int = 2 if self.sakura else 1
        self._lock = threading.Lock()
        self._net = _load_onnx_net(
            self.model_path, prefer_ort=prefer_ort, warmup_shape=(1, 3, self.input_h, self.input_w),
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

    def _letterbox(self, bgr: Frame) -> tuple[Frame, float, int, int]:
        h, w = bgr.shape[:2]
        scale = min(self.input_w / max(1, w), self.input_h / max(1, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_w - nw) // 2
        pad_y = (self.input_h - nh) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def detect(
        self,
        bgr: Frame,
        *,
        conf_fish: float = 0.28,
        conf_gold: float = 0.35,
        iou_nms: float = 0.45,
        min_y: int = 65,
        max_y: int = 595,
        hud_mask: Frame | None = None,
        exclude_xy: tuple[float, float] | None = None,
        water_mask: Frame | None = None,
        max_water_dist_px: float | None = None,
        pier_mask: Frame | None = None,
        player_xy: tuple[float, float] = _DEFAULT_PLAYER_XY,
    ) -> list[FishDetection]:
        if self._net is None or bgr.size == 0:
            return []

        h, w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = self._letterbox(bgr)
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (self.input_w, self.input_h), swapRB=True, crop=False
        )
        with self._lock:
            net = self._net
            if net is None:
                return []
            out = _infer_net(net, blob)

        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T  # (N, 4 + num_classes)
        if out.shape[1] < 5:
            return []

        boxes_xywh = out[:, :4]
        scores = out[:, 4:]
        class_ids_cfg = tuple(int(c) for c in getattr(self, "class_ids", (0, 1)))
        shadow_scores = scores[:, class_ids_cfg]
        shadow_classes = np.argmax(shadow_scores, axis=1)
        class_ids = np.asarray(class_ids_cfg)[shadow_classes]
        confs = shadow_scores[np.arange(shadow_scores.shape[0]), shadow_classes]

        min_thr = float(min(conf_fish, conf_gold))
        keep = confs >= min_thr
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confs = confs[keep]

        cx_arr = (boxes_xywh[:, 0] - pad_x) / scale
        cy_arr = (boxes_xywh[:, 1] - pad_y) / scale
        bw_arr = boxes_xywh[:, 2] / scale
        bh_arr = boxes_xywh[:, 3] / scale
        x1 = np.clip(cx_arr - bw_arr * 0.5, 0.0, float(w - 1))
        y1 = np.clip(cy_arr - bh_arr * 0.5, 0.0, float(h - 1))
        x2 = np.clip(cx_arr + bw_arr * 0.5, 1.0, float(w))
        y2 = np.clip(cy_arr + bh_arr * 0.5, 1.0, float(h))

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        nms_scores = confs.tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, min_thr, float(iou_nms))
        if len(idxs) == 0:
            return []

        # Optional water-proximity guardrail (rejects inland traps while allowing nearshore fish).
        water_dist: Frame | None = None
        if water_mask is not None and max_water_dist_px is not None:
            if int(np.count_nonzero(water_mask)) > 0:
                water_dist = cv2.distanceTransform(
                    (water_mask == 0).astype(np.uint8) * 255, cv2.DIST_L2, 3
                )
            else:
                return []

        px, py = float(player_xy[0]), float(player_xy[1])
        results: list[FishDetection] = []
        for idx in np.asarray(idxs).reshape(-1):
            cls = int(class_ids[idx])
            conf = float(confs[idx])
            is_gold = cls == getattr(self, "gold_class", 1)
            if is_gold and conf < conf_gold:
                continue
            if (not is_gold) and conf < conf_fish:
                continue

            bx, by, bw, bh = [int(round(v)) for v in nms_boxes[idx]]
            bw = max(1, bw)
            bh = max(1, bh)
            fcx = bx + bw * 0.5
            fcy = by + bh * 0.5
            if fcy < min_y or fcy > max_y:
                continue

            ix = min(w - 1, max(0, int(round(fcx))))
            iy = min(h - 1, max(0, int(round(fcy))))

            if hud_mask is not None and hud_mask[iy, ix] > 0:
                continue

            if exclude_xy is not None:
                ex_dx = (fcx - float(exclude_xy[0])) / 78.0
                ex_dy = (fcy - float(exclude_xy[1])) / 54.0
                if (ex_dx * ex_dx + ex_dy * ex_dy) <= 1.0:
                    continue

            if pier_mask is not None and pier_mask[iy, ix] > 0:
                continue

            if water_dist is not None and max_water_dist_px is not None:
                if float(water_dist[iy, ix]) > float(max_water_dist_px):
                    continue
            elif water_mask is not None and max_water_dist_px is None:
                # Strict water containment (used by Galactic Bazaar canal mask)
                if water_mask[iy, ix] == 0:
                    continue

            dist = math.hypot(fcx - px, fcy - py)
            results.append(
                FishDetection(
                    cx=round(fcx, 1),
                    cy=round(fcy, 1),
                    box=(bx, by, bw, bh),
                    area_px=max(1, int(round(bw * bh * 0.55))),
                    confidence=round(conf, 4),
                    is_gold=is_gold,
                    dist_to_player=dist,
                )
            )

        results.sort(key=lambda d: (d.dist_to_player, -d.confidence))
        return results


class CoastalSegmenterAI:
    """Thread-safe MobileNetV2-FPN coastal semantic segmenter (`other / ocean / wooden_pier`)."""

    def __init__(
        self,
        model_path: Path = COASTAL_SEG_MODEL_PATH,
        *,
        input_w: int = _SEG_INPUT_W,
        input_h: int = _SEG_INPUT_H,
        prefer_ort: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_w = int(input_w)
        self.input_h = int(input_h)
        self._lock = threading.Lock()
        self._net = _load_onnx_net(
            self.model_path, prefer_ort=prefer_ort, warmup_shape=(1, 3, self.input_h, self.input_w),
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
        ocean_thr: float = 0.50,
        pier_thr: float = 0.50,
    ) -> CoastalSegResult | None:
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

        logits = out[0] if out.ndim == 4 else out  # (3, H, W)
        logits = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=0, keepdims=True)

        oc_s = (probs[1] >= float(ocean_thr)).astype(np.uint8) * 255
        pr_s = (probs[2] >= float(pier_thr)).astype(np.uint8) * 255

        # Clean isolated specks on the low-res grid before upsampling
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        oc_s = cv2.morphologyEx(oc_s, cv2.MORPH_OPEN, k3)
        pr_s = cv2.morphologyEx(pr_s, cv2.MORPH_OPEN, k3)

        oc_full = cv2.resize(oc_s, (w, h), interpolation=cv2.INTER_NEAREST)
        pr_full = cv2.resize(pr_s, (w, h), interpolation=cv2.INTER_NEAREST)
        return CoastalSegResult(
            ocean_mask=oc_full,
            pier_mask=pr_full,
            ocean_px=int(np.count_nonzero(oc_full)),
        )


@timed_fn("recognition")
def analyze_pier_obstacle(
    pier_mask: Frame | None,
    *,
    ahead_min_px: int = 16000,
) -> PierObstacle:
    """Inspect a 1280x720 wooden-pier mask for proactive bypass ahead of the player."""
    if pier_mask is None or pier_mask.size == 0:
        return PierAbsent()

    h, w = pier_mask.shape[:2]
    total_px = int(np.count_nonzero(pier_mask))
    if total_px < 4000:
        return PierAbsent(total_px=total_px)

    # Forward approach corridor ahead of player (upper-middle viewport)
    y0, y1 = int(h * 0.10), int(h * 0.61)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    ahead_roi = pier_mask[y0:y1, x0:x1]
    ahead_px = int(np.count_nonzero(ahead_roi))

    # Immediate player-feet contact zone
    fy0, fy1 = int(h * 0.40), int(h * 0.65)
    fx0, fx1 = int(w * 0.37), int(w * 0.63)
    near_feet_px = int(np.count_nonzero(pier_mask[fy0:fy1, fx0:fx1]))

    # Central forward walking lane
    cy0, cy1 = int(h * 0.16), int(h * 0.61)
    cx0, cx1 = int(w * 0.34), int(w * 0.66)
    center_px = int(np.count_nonzero(pier_mask[cy0:cy1, cx0:cx1]))

    # Compute robust full-frame pier bounding edges (2nd/98th percentile over main pier body)
    # so closed-loop bypass can servo directly off the pier's exact relative position to (640, 420).
    all_ys, all_xs = np.nonzero(pier_mask)
    pier_left_x = float(np.percentile(all_xs, 2))
    pier_right_x = float(np.percentile(all_xs, 98))
    pier_top_y = float(np.percentile(all_ys, 2))
    pier_bottom_y = float(np.percentile(all_ys, 98))

    # Pier pixels still ahead of / level with player feet (`y < 460` at 720p) so tiny far-seaward
    # dock slivers in the top corner cannot falsely hold `pier_in_side_front` after clearing the pier.
    side_front_px = int(np.count_nonzero(pier_mask[: int(h * 0.64), :]))

    blocking_center = center_px >= 6000 or near_feet_px >= 2500
    triggers_bypass = ahead_px >= ahead_min_px and (blocking_center or ahead_px >= 32000)
    return PierDetected(
        ahead_px=ahead_px,
        near_feet_px=near_feet_px,
        total_px=total_px,
        pier_left_x=pier_left_x,
        pier_right_x=pier_right_x,
        pier_top_y=pier_top_y,
        pier_bottom_y=pier_bottom_y,
        side_front_px=side_front_px,
        blocking_center=blocking_center,
        triggers_bypass=triggers_bypass,
    )


class ReticleClassifierAI:
    """Thread-safe ultra-light 4-class reticle crop classifier (none / miss / solid / red)."""

    def __init__(self, model_path: Path = RETICLE_CLS_MODEL_PATH, *, prefer_ort: bool = True) -> None:
        self._model_path = Path(model_path)
        self._net = _load_onnx_net(
            self._model_path, prefer_ort=prefer_ort, warmup_shape=(1, 3, _RETICLE_INPUT_SIZE, _RETICLE_INPUT_SIZE),
        )
        self._lock = threading.Lock()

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

    def classify(
        self,
        bgr: Frame,
        cx: int,
        cy: int,
        *,
        vertical_scale: float = 1.0,
    ) -> ReticleClassification | None:
        if self._net is None or bgr.ndim != 3:
            return None
        h, w = bgr.shape[:2]
        if h < 32 or w < 32:
            return None
        v_scale = max(0.5, min(1.5, float(vertical_scale)))
        crop_w = _RETICLE_CROP_W
        crop_h = max(32, int(round(_RETICLE_CROP_H * v_scale)))
        hw = crop_w // 2
        hh = crop_h // 2
        x0, y0 = int(cx) - hw, int(cy) - hh
        x1, y1 = x0 + crop_w, y0 + crop_h
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)
        sub = bgr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
        if sub.size == 0:
            return None
        if pad_l or pad_t or pad_r or pad_b:
            sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

        resized = cv2.resize(sub, (_RETICLE_INPUT_SIZE, _RETICLE_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...].astype(np.float32) * (1.0 / 255.0))
        with self._lock:
            if self._net is None:
                return None
            raw = _infer_net(self._net, blob)
        logits = np.asarray(raw, dtype=np.float32).reshape(-1)
        if logits.size < len(RETICLE_CLASSES):
            return None
        logits = logits[: len(RETICLE_CLASSES)]
        shifted = logits - float(np.max(logits))
        exps = np.exp(shifted)
        probs = exps / max(float(np.sum(exps)), 1e-8)
        best_idx = int(np.argmax(probs))
        return ReticleClassification(
            label=RETICLE_CLASSES[best_idx],
            confidence=float(probs[best_idx]),
            probs=(float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3])),
        )


_SINGLETON_LOCK = threading.Lock()
# Separate caches so changing the setting cannot reuse the other backend or
# close a model that another task is still using.
_FISH_DETECTORS: dict[DmlCacheKey, FishDetectorAI | None] = {}
_FISH_DETECTORS_SAKURA: dict[DmlCacheKey, FishDetectorAI | None] = {}
_COASTAL_SEGMENTERS: dict[DmlCacheKey, CoastalSegmenterAI | None] = {}
_RETICLE_CLASSIFIERS: dict[DmlCacheKey, ReticleClassifierAI | None] = {}


def set_water_surface(surface: str | None) -> str:
    """Select the fish-shadow detector weights for the current water surface."""
    global _WATER_SURFACE
    mode = "sakura" if str(surface or "default").strip().lower() == "sakura" else "default"
    with _WATER_SURFACE_LOCK:
        _WATER_SURFACE = mode
    return mode


def get_water_surface() -> str:
    with _WATER_SURFACE_LOCK:
        return _WATER_SURFACE


class _CachedModel(Protocol):
    @property
    def ready(self) -> bool: ...


def _get_model[T: _CachedModel](cache: dict[DmlCacheKey, T | None], factory: Callable[[], T]) -> T | None:
    use_dml = dml_cache_key(_dml_enabled())
    with _SINGLETON_LOCK:
        # Bound manual caches to one task. Other live callers retain their own references.
        if isinstance(use_dml, ManualDevice) and use_dml not in cache:
            for key in list(cache):
                if isinstance(key, ManualDevice):
                    del cache[key]
        if use_dml in cache:
            cached = cache[use_dml]
            # Missing weights stay negatively cached. A failed runtime rebuild
            # leaves a closed session, which must not poison the next lookup.
            if cached is None or cached.ready:
                return cached
        model = factory()
        cache[use_dml] = model if model.ready else None
        return cache[use_dml]


def get_fish_detector() -> FishDetectorAI | None:
    if get_water_surface() == "sakura":
        return _get_model(_FISH_DETECTORS_SAKURA, lambda: FishDetectorAI(sakura=True))
    return _get_model(_FISH_DETECTORS, FishDetectorAI)


def get_coastal_segmenter() -> CoastalSegmenterAI | None:
    return _get_model(_COASTAL_SEGMENTERS, CoastalSegmenterAI)


def get_reticle_classifier() -> ReticleClassifierAI | None:
    return _get_model(_RETICLE_CLASSIFIERS, ReticleClassifierAI)


def reset_ai_models() -> None:
    """Reset lazy singletons (useful in offline unit tests)."""
    with _SINGLETON_LOCK:
        old = [
            *_FISH_DETECTORS.values(), *_FISH_DETECTORS_SAKURA.values(),
            *_COASTAL_SEGMENTERS.values(), *_RETICLE_CLASSIFIERS.values(),
        ]
        _FISH_DETECTORS.clear()
        _FISH_DETECTORS_SAKURA.clear()
        _COASTAL_SEGMENTERS.clear()
        _RETICLE_CLASSIFIERS.clear()
    for model in old:
        if model is not None:
            model.close()
