"""ONNX detection (15 Petit-Dataset classes) and oblique 4-class beach terrain segmentation."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import threading

import cv2
import numpy as np

from obsyc.agent.coastal_ai import (
    _Cv2ModelNet,
    _OnnxNet,
    _infer_net,
    _model_id_from_path,
    _net_backend_name,
)
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.img_types import Frame
from obsyc.agent.ort_ctypes import OrtCtypesSession, _dml_enabled, create_ort_session


BEACH_MODEL_PATH = RESOURCE / "model" / "beachcombing" / "beachcombing_det.onnx"
BEACH_SEG_MODEL_PATH = RESOURCE / "model" / "beachcombing" / "beach_seg.onnx"

_FEATURES = 4 + 15  # cx, cy, width, height, then per-class probabilities
_NMS_IOU = 0.45
_SEG_INPUT_W = 320
_SEG_INPUT_H = 192
_LOG = logging.getLogger(__name__)

# Oblique beach segmenter class IDs (`beach_seg.onnx`).
SEG_OTHER = 0
SEG_DEEP_OCEAN = 1
SEG_SHALLOW_SHOAL = 2
SEG_BEACH_SAND = 3


@dataclass(frozen=True)
class BeachDetection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in the original frame
    # A conflicting pose at the same position can veto movement without changing the tracked species.
    warning_class_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass(frozen=True)
class BeachSegResult:
    """4-class oblique terrain label map at 192×320 (`0=other, 1=deep, 2=shoal, 3=sand`)."""

    mask: Frame
    sand_px: int
    shoal_px: int
    deep_px: int


def _input_shape(model: bytes) -> tuple[int, int]:
    # Ultralytics exports store imgsz as [H, W] in trailing ONNX metadata (square or 16:9 rect).
    match = re.search(rb"imgsz\x12.\[(\d{3,4}), *(\d{3,4})\]", model[-4096:], re.DOTALL)
    if match:
        h, w = int(match[1]), int(match[2])
        if 128 <= h <= 1920 and 128 <= w <= 1920:
            return (h, w)
    return (960, 960)


def _decode(
    output: Frame, *, width: int, height: int, scale: float, pad_x: int, pad_y: int, confidence: float,
) -> list[BeachDetection]:
    rows = output[0] if output.ndim == 3 and output.shape[0] == 1 else output
    if rows.ndim != 2 or _FEATURES not in rows.shape:
        raise ValueError(f"Unexpected beachcombing YOLO output shape: {output.shape}")
    if rows.shape[0] == _FEATURES:
        rows = rows.T

    scores = rows[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(rows)), class_ids]
    keep = (confs >= confidence) & (confs <= 1.0)
    if not np.any(keep):
        return []

    boxes = rows[keep, :4]
    class_ids, confs = class_ids[keep], confs[keep]
    cx, cy, bw, bh = boxes.T
    x1 = np.clip((cx - bw / 2 - pad_x) / scale, 0, width)
    y1 = np.clip((cy - bh / 2 - pad_y) / scale, 0, height)
    x2 = np.clip((cx + bw / 2 - pad_x) / scale, 0, width)
    y2 = np.clip((cy + bh / 2 - pad_y) / scale, 0, height)
    valid = np.isfinite(boxes).all(axis=1) & (x2 > x1) & (y2 > y1)
    if not np.any(valid):
        return []

    xywh = np.stack((x1, y1, x2 - x1, y2 - y1), axis=1)[valid]
    indices = np.flatnonzero(valid)
    # OpenCV's score comparison is strict. Apply our inclusive threshold above.
    selected = cv2.dnn.NMSBoxesBatched(
        xywh.tolist(), confs[valid].tolist(), class_ids[valid].tolist(), 0.0, _NMS_IOU,
    )
    return [
        BeachDetection(
            int(class_ids[i]), float(confs[i]), (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
        )
        for i in indices[np.asarray(selected, dtype=np.intp).reshape(-1)]
    ]


class BeachDetectorAI:
    """Thread-safe YOLO detector using ORT (optional DirectML) or OpenCV DNN."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._net: _OnnxNet | None = None
        if not BEACH_MODEL_PATH.is_file():
            return
        data = BEACH_MODEL_PATH.read_bytes()
        if not data:
            return
        self._in_h, self._in_w = _input_shape(data)
        self._canvas = np.full((self._in_h, self._in_w, 3), 114, dtype=np.uint8)
        model_id = _model_id_from_path(BEACH_MODEL_PATH)
        self._net = create_ort_session(
            data, warmup_shape=(1, 3, self._in_h, self._in_w), model_id=model_id,
        )
        if self._net is None:
            # Loading from bytes also supports non-ASCII installation paths on Windows.
            net = cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = _Cv2ModelNet(model_id, net)

    @property
    def ready(self) -> bool:
        return self._net is not None

    @property
    def backend(self) -> str:
        return _net_backend_name(self._net)

    def close(self) -> None:
        with self._lock:
            net, self._net = self._net, None
        if isinstance(net, OrtCtypesSession):
            net.close()

    def detect(self, frame: Frame, *, confidence: float = 0.25) -> list[BeachDetection]:
        if not self.ready or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            return []
        height, width = frame.shape[:2]
        in_h, in_w = self._in_h, self._in_w
        scale = min(in_w / width, in_h / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        pad_x, pad_y = (in_w - w) // 2, (in_h - h) // 2
        with self._lock:
            if self._net is None:
                return []
            canvas = self._canvas
            if pad_y > 0 or pad_x > 0 or h < in_h or w < in_w:
                canvas.fill(114)
            canvas[pad_y:pad_y + h, pad_x:pad_x + w] = cv2.resize(frame, (w, h))
            blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
            output = _infer_net(self._net, blob)
        return _decode(
            output, width=width, height=height, scale=scale, pad_x=pad_x, pad_y=pad_y, confidence=confidence,
        )

    def detect_crop(
        self,
        frame: Frame,
        center: tuple[float, float],
        *,
        crop_size: int = 512,
        confidence: float = 0.25,
    ) -> list[BeachDetection]:
        """Reuse this detector on a square ROI around `center` and map back to full-frame coords."""
        if not self.ready or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            return []
        height, width = frame.shape[:2]
        side = max(128, min(int(crop_size), width, height))
        cx0 = max(0, min(width - side, int(round(center[0] - side / 2.0))))
        cy0 = max(0, min(height - side, int(round(center[1] - side / 2.0))))
        sub = frame[cy0 : cy0 + side, cx0 : cx0 + side]
        hits = self.detect(sub, confidence=confidence)
        if not hits:
            return []
        return [
            BeachDetection(
                d.class_id,
                d.confidence,
                (d.box[0] + cx0, d.box[1] + cy0, d.box[2] + cx0, d.box[3] + cy0),
            )
            for d in hits
        ]


class BeachSegmenterAI:
    """Thread-safe oblique 4-class beach terrain segmenter (`other / deep_ocean / shallow_shoal / beach_sand`)."""

    def __init__(self) -> None:
        self.input_w = _SEG_INPUT_W
        self.input_h = _SEG_INPUT_H
        self._lock = threading.Lock()
        self._net: _OnnxNet | None = None
        if not BEACH_SEG_MODEL_PATH.is_file():
            return
        data = BEACH_SEG_MODEL_PATH.read_bytes()
        if not data:
            return
        model_id = _model_id_from_path(BEACH_SEG_MODEL_PATH)
        self._net = create_ort_session(
            data, warmup_shape=(1, 3, self.input_h, self.input_w), model_id=model_id,
        )
        if self._net is None:
            net = cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = _Cv2ModelNet(model_id, net)

    @property
    def ready(self) -> bool:
        return self._net is not None

    @property
    def backend(self) -> str:
        return _net_backend_name(self._net)

    def close(self) -> None:
        with self._lock:
            net, self._net = self._net, None
        if isinstance(net, OrtCtypesSession):
            net.close()

    def segment(self, frame: Frame) -> BeachSegResult | None:
        if not self.ready or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            return None
        small = cv2.resize(frame, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(small, 1 / 255.0, (self.input_w, self.input_h), swapRB=True, crop=False)
        with self._lock:
            net = self._net
            if net is None:
                return None
            out = _infer_net(net, blob)
        logits = out[0] if out.ndim == 4 else out
        if logits.ndim != 3 or logits.shape[0] != 4:
            raise ValueError(f"Unexpected beach_seg ONNX output shape: {out.shape}")
        mask = np.argmax(logits, axis=0).astype(np.uint8)
        return BeachSegResult(
            mask=mask,
            sand_px=int(np.count_nonzero(mask == SEG_BEACH_SAND)),
            shoal_px=int(np.count_nonzero(mask == SEG_SHALLOW_SHOAL)),
            deep_px=int(np.count_nonzero(mask == SEG_DEEP_OCEAN)),
        )


_DETECTORS: dict[bool, BeachDetectorAI] = {}
_SEGMENTERS: dict[bool, BeachSegmenterAI] = {}
_MODEL_LOCK = threading.Lock()


def _get_model[T: (BeachDetectorAI, BeachSegmenterAI)](cache: dict[bool, T], factory: type[T]) -> T | None:
    # Match the global ORT policy, including OBSYC_ORT_DML. Never reuse
    # a DirectML session when the current task requests CPU inference.
    use_dml = _dml_enabled()
    with _MODEL_LOCK:
        model = cache.get(use_dml)
        if model is not None and model.ready:
            return model
        try:
            model = factory()
        except (OSError, cv2.error) as exc:
            _LOG.warning("赶海模型 %s 加载失败: %s", factory.__name__, exc)
            return None
        if not model.ready:
            return None
        cache[use_dml] = model
        return model


def get_beach_detector() -> BeachDetectorAI | None:
    return _get_model(_DETECTORS, BeachDetectorAI)


def get_beach_segmenter() -> BeachSegmenterAI | None:
    return _get_model(_SEGMENTERS, BeachSegmenterAI)
