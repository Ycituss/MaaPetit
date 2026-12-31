"""Per-axis calibration for the experimental cast strategy, independent of Flick Cast."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from statistics import median
from typing import Literal

import cv2
import numpy as np

from obsyc.agent.flick_calibration import ADAPTIVE_GAIN_MAX, AdaptiveCalibration
from obsyc.agent.img_types import Frame
from obsyc.agent.protocols import RuntimeProtocol

CastMode = Literal['coastal', 'pond']


def bank_offset(water: Frame | None, x: float, y: float) -> tuple[int, int] | None:
    """Find a point with room for the ring on the water side of a nearby bank.

    Coordinates are normalized to 1280x720. A coherent shoreline must cross
    the local window. Do not treat an isolated segmentation hole as a bank.
    """
    if water is None or water.ndim != 2 or not water.size:
        return None
    h, w = water.shape
    cx, cy = round(x * w / 1280), round(y * h / 720)
    rx, ry = max(1, round(48 * w / 1280)), max(1, round(48 * h / 720))
    if not (rx <= cx < w - rx and ry <= cy < h - ry):
        return None
    patch = water[cy-ry:cy+ry+1, cx-rx:cx+rx+1]
    if patch.shape != (97, 97):
        patch = cv2.resize(patch, (97, 97), interpolation=cv2.INTER_NEAREST)
    wet = (patch > 0).astype(np.uint8)
    if not 0.34 <= wet.mean() <= 0.85:
        return None
    # Require water at the fish or within a small segmentation tolerance.
    if not wet[44:53, 44:53].any():
        return None
    moment = cv2.moments(wet, binaryImage=True)
    nx, ny = moment['m10'] / moment['m00'] - 48, moment['m01'] / moment['m00'] - 48
    length = math.hypot(nx, ny)
    if length < 6:
        return None
    depth = cv2.distanceTransform(wet, cv2.DIST_L2, 3)
    if depth[48, 48] >= 26:
        return None
    # A short continuous ray, never a jump across an island or to another pond.
    start = False
    for distance in range(1, 27):
        dx, dy = round(distance * nx / length), round(distance * ny / length)
        if not wet[48+dy, 48+dx]:
            if start or distance > 5:
                return None
            continue
        start = True
        if depth[48+dy, 48+dx] >= 24 and distance >= 5:
            return dx, dy
    return None


@dataclass
class SwimTrack:
    """One cast, one fish. Stop immediately instead of coasting on an old velocity."""

    velocity: tuple[float, float] = (0.0, 0.0)
    samples: int = 0
    ahead: tuple[float, float] = (0.0, 0.0)

    def reset(self) -> None:
        self.velocity = self.ahead = (0.0, 0.0)
        self.samples = 0

    def update(self, dx: float, dy: float, dt: float, *, latency: float, inferred: bool) -> None:
        if not 0.05 <= dt <= 0.75 or math.hypot(dx, dy) < (10 if inferred else 5):
            self.reset()
            return
        vx, vy = dx / dt, dy / dt
        speed = math.hypot(vx, vy)
        if not (38 if inferred else 25) <= speed <= 240:
            self.reset()
            return
        ox, oy = self.velocity
        old_speed = math.hypot(ox, oy)
        if self.samples and (vx * ox + vy * oy < 0.90 * speed * old_speed or speed < 0.45 * old_speed):
            # An inconsistent direction is more likely an identity swap than a turn.
            self.reset()
            return
        if self.samples and speed <= 1.7 * old_speed:
            vx, vy = 0.35 * ox + 0.65 * vx, 0.35 * oy + 0.65 * vy
        self.velocity = vx, vy
        self.samples += 1
        # One sample may cover only part of the burst, or a camera transient.
        cap = (9 if inferred else 15) if self.samples == 1 else (36 if inferred else 55)
        trust = 0.30 if self.samples == 1 else (0.68 if inferred else 0.88)
        seconds = min(cap / math.hypot(vx, vy), min(0.40, max(0.08, latency)) * trust)
        self.ahead = vx * seconds, vy * seconds


def safe_lead(water: Frame | None, x: float, y: float, ahead: tuple[float, float]) -> tuple[float, float]:
    """Require the entire short path, including a margin, to lie in observed water."""
    if water is None or water.ndim != 2 or not water.size:
        return 0.0, 0.0
    h, w = water.shape
    dx, dy = ahead
    mx, my = max(1, round(10*w/1280)), max(1, round(10*h/720))
    for i in range(9):
        cx, cy = round((x + dx*i/8)*w/1280), round((y + dy*i/8)*h/720)
        if (not mx <= cx < w-mx or not my <= cy < h-my
                or not np.all(water[cy-my:cy+my+1, cx-mx:cx+mx+1])):
            return 0.0, 0.0
    return ahead


def scene_sample(frame: Frame) -> Frame:
    # A separate buffer is essential when capture reuses the same image each tick.
    return cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def camera_shift(before: Frame, after: Frame, origin: tuple[int, int]) -> tuple[float, float] | None:
    """Estimate pan and zoom at the old ring center from widely distributed background features."""
    transform = scene_transform(before, after, [origin])
    if transform is None:
        return None
    x, y = origin
    dx, dy = transform @ (x, y, 2.0) - (x, y)
    if not (abs(dx) <= 180 and abs(dy) <= 140):
        return None
    return float(dx), float(dy)


def scene_transform(
    before: Frame, after: Frame, exclude: list[tuple[int, int]], *, patrol: bool = False, zoom: bool = False,
) -> Frame | None:
    """Background similarity transform in half-resolution scene coordinates."""
    mask = np.zeros((360, 640), np.uint8)
    mask[54:302, 64:576] = 255
    mask[110:272, 257:383] = 0  # character and rod
    if patrol:
        # The quest list and action icons stay fixed while the world moves.
        mask[:165, :205] = mask[270:, :130] = mask[265:, 500:] = 0
    for x, y in exclude:
        cv2.circle(mask, (x // 2, y // 2), 28 if patrol else 56, (0,), -1)
    transform = _flow_transform(before, after, mask)
    if transform is not None or not zoom:
        return transform
    # Raising the rod can move features beyond the optical-flow search window.
    # Match scale-invariant features only on this transition, never every tick.
    sift = cv2.SIFT.create(contrastThreshold=0.015)
    p, d = sift.detectAndCompute(before, mask)
    q, e = sift.detectAndCompute(after, np.full_like(mask, 255))
    if len(p) < 12 or len(q) < 12:
        return None
    matcher = cv2.BFMatcher()
    reverse = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(e, d, k=2) if m.distance < 0.75 * n.distance}
    pairs = [m for m, n in matcher.knnMatch(d, e, k=2)
             if m.distance < 0.75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    if len(pairs) < 12:
        return None
    src = np.array([p[m.queryIdx].pt for m in pairs], dtype=np.float32)
    dst = np.array([q[m.trainIdx].pt for m in pairs], dtype=np.float32)
    return _fit_scene(src, dst, 0.5)


def _flow_transform(before: Frame, after: Frame, mask: Frame) -> Frame | None:
    points = cv2.goodFeaturesToTrack(before, 96, 0.02, 18, mask=mask)
    if points is None or len(points) < 12:
        return None
    tracked, status, error = cv2.calcOpticalFlowPyrLK(
        before, after, points, np.empty_like(points), winSize=(21, 21), maxLevel=3,
    )
    valid = (status.ravel() == 1) & (error.ravel() < 20)
    if np.count_nonzero(valid) < 12:
        return None
    src = points[valid].reshape(-1, 2)
    return _fit_scene(src, tracked[valid].reshape(-1, 2), 0.65)


def _fit_scene(src: Frame, dst: Frame, min_fraction: float) -> Frame | None:
    transform, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.0)
    if transform is None or inliers is None or int(inliers.sum()) < max(10, min_fraction * len(src)):
        return None
    spread = np.ptp(src[inliers.ravel() != 0], axis=0)
    if spread[0] < 120 or spread[1] < 60 or not 0.8 <= transform[0, 0] <= 1.2 or abs(transform[1, 0]) > 0.08:
        return None
    return transform


def raw_size(runtime: RuntimeProtocol) -> tuple[int, int] | None:
    """Obsyc's controller resolution is raw even when cached_image is resized to 720p."""
    try:
        size = getattr(runtime.controller, 'resolution', None)
    except (AttributeError, OSError, RuntimeError):
        return None
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        return None
    w, h = size
    return (w, h) if type(w) is int and type(h) is int and w > 0 and h > 0 else None


@dataclass
class AxisResponse:
    """Mouse units per normalized pixel. Confirm large changes with independent samples."""

    gain: float = 3.2
    confirmed: bool = False
    candidate: float | None = None
    previous: float | None = None
    # Limit long sweeps when calibration relies on a potentially swimming landmark.
    relative_only: bool = False
    # One bounded, session-only spatial model per axis. The global value survives restarts.
    cells: dict[tuple[int, int], tuple[float, ...]] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return self.confirmed and self.candidate is None

    def observe(self, sent: int, travel: float, scale: float, *, relative: bool = False) -> bool:
        # A small reliable displacement is meaningful on a high-resolution device.
        if abs(sent) < 60 or abs(travel) < (6 if abs(sent) >= 240 else 10):
            return False
        value = sent * scale / travel
        if not 0.5 <= value <= ADAPTIVE_GAIN_MAX:
            return False
        if self.confirmed and abs(value - self.gain) <= 0.22 * self.gain:
            weight = 0.125 if relative else 0.25
            self.gain = round((1 - weight) * self.gain + weight * value, 4)
        else:
            # Keep a second candidate so one noisy sample between two clean ones
            # cannot continually reset the slow axis.
            match = next((v for v in (self.candidate, self.previous)
                          if v is not None and abs(value - v) <= 0.15 * v), None)
            if match is None:
                self.previous, self.candidate = self.candidate, value
                return False
            self.gain = round((value + match) / 2, 4)
            self.cells.clear()
        self.relative_only = relative
        self.confirmed = True
        self.candidate = self.previous = None
        return True

    @property
    def working_gain(self) -> float:
        if self.candidate is None:
            return self.gain
        # Slow down immediately after overshoot. Limit any increase until confirmed.
        return min(self.candidate, 1.6 * self.gain)

    def record_region(self, xy: tuple[int, int], value: float) -> None:
        if not self.ready or abs(value - self.gain) > 0.25 * self.gain:
            return
        key = (xy[0] * 3 // 1280, xy[1] // 240)
        self.cells[key] = (*self.cells.get(key, ())[-4:], value)

    def gain_at(self, x: int, y: int) -> float:
        if not self.ready or len(self.cells) < 2:
            return self.working_gain
        # Require repeated measurements in at least two regions and meaningful
        # spatial variation. Blend conservatively and never extrapolate far away.
        points = []
        for (i, j), values in self.cells.items():
            if len(values) < 3 or max(values) > min(values) * 1.15:
                continue
            distance = math.hypot(x - (i + 0.5) * 1280 / 3, y - (j + 0.5) * 240)
            points.append((distance, median(values)))
        if len(points) < 2 or min(points)[0] > 260:
            return self.gain
        values = [v for _, v in points]
        if max(values) < min(values) * 1.15:
            return self.gain
        weights = [(1 / max(d, 80) ** 2, v) for d, v in points]
        local = sum(w * v for w, v in weights) / sum(w for w, _ in weights)
        return max(0.85 * self.gain, min(1.15 * self.gain, (self.gain + local) / 2))


class AdaptiveProfile:
    """Isolate attempts until a verified cast. Unknown raw sizes use only session memory."""

    def __init__(self, mode: CastMode, size: tuple[int, int] | None):
        self.probe_next = False
        self.mode = mode
        self.size = size
        self.cache = AdaptiveCalibration((mode, *size)) if size else None
        saved = self.cache.load() if self.cache else None
        x, y = saved or (None, None)
        self.scale = min(3.0, max(1.0, size[0] / 1280)) if size else 1.0
        # Revalidate a saved calibration before allowing very long moves on this device.
        self.x = AxisResponse(x or 3.2 * self.scale, x is not None, relative_only=x is not None)
        self.y = AxisResponse(y or 3.2 * self.scale, y is not None, relative_only=y is not None)
        self.settle_s = 0.07
        self.landing_offsets: list[tuple[float, float]] = []

    def begin(self) -> tuple[AxisResponse, AxisResponse]:
        return replace(self.x, cells=self.x.cells.copy()), replace(self.y, cells=self.y.cells.copy())

    def commit(self, runtime: RuntimeProtocol, x: AxisResponse, y: AxisResponse) -> None:
        if runtime.stopped or raw_size(runtime) != self.size:
            return
        self.probe_next = False
        if (x.gain, y.gain) != (self.x.gain, self.y.gain) or (x.confirmed, y.confirmed) != (self.x.confirmed, self.y.confirmed):
            runtime.log(
                f"甩狙2.0已复核，稳定倍率 X={x.gain if x.confirmed else '待校准'}，"
                f"Y={y.gain if y.confirmed else '待校准'}。", detail=True,
            )
        self.x, self.y = x, y
        if self.cache and not self.cache.save((x.gain, y.gain), (x.confirmed, y.confirmed)):
            runtime.log('甩狙2.0校准写入失败，本次任务继续使用内存倍率。', detail=True)

    def record_landing(self, before: Frame, after: Frame, drop: tuple[int, int], bobber: tuple[int, int]) -> None:
        # A float is only comparable to a reticle if the two scenes register.
        shift = camera_shift(before, scene_sample(after), drop)
        if shift is None or math.hypot(*shift) > 30:
            return
        dx, dy = bobber[0] - drop[0] - shift[0], bobber[1] - drop[1] - shift[1]
        if math.hypot(dx, dy) <= 30:
            self.landing_offsets = [*self.landing_offsets[-3:], (dx, dy)]

    def landing_bias(self) -> tuple[float, float]:
        if len(self.landing_offsets) < 3:
            return 0.0, 0.0
        dx = median(x for x, _ in self.landing_offsets)
        dy = median(y for _, y in self.landing_offsets)
        if any(math.hypot(x - dx, y - dy) > 7 for x, y in self.landing_offsets):
            return 0.0, 0.0
        factor = min(0.5, 10 / max(1, math.hypot(dx, dy)))
        return dx * factor, dy * factor
