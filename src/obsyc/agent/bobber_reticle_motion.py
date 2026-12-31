"""Independent observer for the held-LMB bobber reticle.

This module deliberately does not use ``CoastalVision``, ``_ReticleServo`` or
``CoastalAdaptiveTracker`` state.  It provides a small template-based detector
and a time-series tracker for diagnostics/cross-validation.  The production aim
entry currently treats the legacy reticle detector as authoritative; this
observer is a separate observation source until it is qualified for control.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from obsyc.agent.coastal_vision import _cast_hud_mask, whiteness_highpass
from obsyc.agent.img_types import Frame
from obsyc.paths import app_root

_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_THRESHOLD = 0.56


@dataclass(frozen=True)
class BobberReticleObservation:
    x: float
    y: float
    confidence: float
    scale: float


@dataclass(frozen=True)
class BobberReticleSample:
    time_s: float
    x: float
    y: float
    dx: float
    dy: float
    confidence: float
    visible: bool = True


class BobberReticleDetector:
    """Small stateless template detector for the bobber reticle."""

    def __init__(
        self,
        *,
        image_root: Path | None = None,
        vertical_scale: float = 1.0,
    ) -> None:
        root = image_root or (app_root() / "resource" / "image" / "fishing")
        self._templates: list[tuple[float, Frame]] = []
        for filename in ("cast_bobber_miss.png", "cast_bobber_hit.png"):
            path = root / filename
            if not path.is_file():
                continue
            raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.ndim != 2:
                continue
            h, w = raw.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, int(round(w * scale)))
                sh = max(8, int(round(h * scale * float(vertical_scale))))
                template = raw if (sw, sh) == (w, h) else cv2.resize(
                    raw, (sw, sh), interpolation=cv2.INTER_AREA if sw <= w and sh <= h else cv2.INTER_CUBIC,
                )
                self._templates.append((scale, np.ascontiguousarray(template)))

    @property
    def ready(self) -> bool:
        return bool(self._templates)

    def detect(
        self,
        bgr: Frame,
        *,
        hint_xy: tuple[int, int] | None = None,
    ) -> BobberReticleObservation | None:
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hp = whiteness_highpass(hsv)
        hud = _cast_hud_mask(h, w)
        hp[hud > 0] = 0
        best: tuple[float, float, int, int] | None = None
        if hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0, y0 = max(0, hx - 180), max(0, hy - 140)
            x1, y1 = min(w, hx + 180), min(h, hy + 140)
            crop = hp[y0:y1, x0:x1]
            if crop.size:
                for scale, tpl in self._templates:
                    th, tw = tpl.shape[:2]
                    if crop.shape[0] < th or crop.shape[1] < tw:
                        continue
                    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
                    candidate = (float(score), scale, x0 + int(loc[0]) + tw // 2, y0 + int(loc[1]) + th // 2)
                    if best is None or candidate[0] > best[0]:
                        best = candidate
        else:
            for scale, tpl in self._templates:
                th, tw = tpl.shape[:2]
                if h < th or w < tw:
                    continue
                _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(hp, tpl, cv2.TM_CCOEFF_NORMED))
                candidate = (float(score), scale, int(loc[0]) + tw // 2, int(loc[1]) + th // 2)
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best is None or best[0] < _BOBBER_THRESHOLD:
            return None
        score, scale, cx, cy = best
        return BobberReticleObservation(float(cx), float(cy), score, scale)


class BobberReticleMotionTracker:
    """Own stateful time series for the independent reticle observer."""

    def __init__(
        self,
        detector: BobberReticleDetector,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        max_samples: int = 600,
    ) -> None:
        self.detector = detector
        self._time = time_fn
        self._samples: deque[BobberReticleSample] = deque(maxlen=max_samples)
        self._anchor: tuple[float, float] | None = None
        self._last: BobberReticleObservation | None = None

    @property
    def samples(self) -> tuple[BobberReticleSample, ...]:
        return tuple(self._samples)

    def reset(self) -> None:
        self._samples.clear()
        self._anchor = None
        self._last = None

    def observe(
        self,
        frame: Frame,
        *,
        hint_xy: tuple[int, int] | None = None,
    ) -> BobberReticleSample | None:
        if hint_xy is None and self._last is not None:
            hint_xy = (int(self._last.x), int(self._last.y))
        observation = self.detector.detect(frame, hint_xy=hint_xy)
        if observation is None:
            return None
        if self._anchor is None:
            self._anchor = (observation.x, observation.y)
        ax, ay = self._anchor
        sample = BobberReticleSample(
            time_s=float(self._time()),
            x=observation.x,
            y=observation.y,
            dx=observation.x - ax,
            dy=observation.y - ay,
            confidence=observation.confidence,
        )
        self._samples.append(sample)
        self._last = observation
        return sample

    def recent(self, n: int = 3) -> tuple[BobberReticleSample, ...]:
        return tuple(list(self._samples)[-max(1, n):])
