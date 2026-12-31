"""Local sand motion for short crab associations. Never supplies a catch observation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from obsyc.agent.beachcombing_ai import SEG_BEACH_SAND, BeachDetection
from obsyc.agent.img_types import Frame


Point = tuple[float, float]
_SIZE = (320, 180)  # quarter-size Runtime viewport
_VIEW = np.zeros((180, 320), np.uint8)
_VIEW[33:152, 16:298] = 255
_VIEW[:96, :98] = 0  # quest text
_VIEW[60:, 126:194] = 0  # player, equipment and shadow
_VIEW[115:, 265:] = 0  # tool HUD


def _gray(frame: Frame) -> Frame:
    return cv2.cvtColor(cv2.resize(frame, _SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _sand_shift(
    before: Frame, after: Frame, sand: Frame, center: Point, radius: int, camera: Point,
) -> Point | None:
    """Track nearby ground outside the crab, filtering both ends of each LK track."""
    x, y = (round(c / 4) for c in center)
    roi = np.zeros_like(_VIEW)
    cv2.ellipse(roi, (x, y), (76, 38), 0, 0, 360, (255,), -1)
    cv2.circle(roi, (x, y), radius, (0,), -1)
    roi = cv2.bitwise_and(roi, _VIEW, mask=sand)
    if cv2.countNonZero(roi) < 260:
        return None
    a, b = _gray(before), _gray(after)
    p = cv2.goodFeaturesToTrack(a, 60, 0.002, 5, mask=roi)
    if p is None or len(p) < 6:
        return None
    # A camera command may not have rendered yet. Try both hypotheses in one LK call.
    initial = p.copy()
    dual = math.hypot(*camera) > 24
    if dual:
        initial = np.concatenate((p, p + np.asarray(camera, np.float32) / 4))
        p = np.concatenate((p, p))
    q, ok, err = cv2.calcOpticalFlowPyrLK(
        a, b, p, initial, winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    if q is None or ok is None or err is None:
        return None
    # Keep one vote per feature even when both initializations converge.
    if dual:
        cost = np.where(ok.ravel() == 1, err.ravel(), np.inf).reshape(2, -1)
        n = cost.shape[1]
        indices = np.arange(n) + n * np.argmin(cost, axis=0)
        p, q, ok, err = p[:n], q[indices], ok[indices], err[indices]
    keep = (ok.ravel() == 1) & (err.ravel() < 14)
    p, q = p[keep], q[keep]
    if len(p) < 6:
        return None
    back, status, _ = cv2.calcOpticalFlowPyrLK(
        b, a, q, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    if back is None or status is None:
        return None
    u, v = np.rint(q[:, 0]).astype(int).T
    good = (status.ravel() == 1) & (np.linalg.norm((back - p)[:, 0], axis=1) < 0.8)
    good &= _VIEW[v.clip(0, 179), u.clip(0, 319)] != 0
    flow = (q - p)[good, 0]
    if len(flow) < 6:
        return None
    inliers = np.linalg.norm(flow - np.median(flow, axis=0), axis=1) < 2.5
    support = p[good, 0][inliers]
    if len(support) < max(6, 0.55 * len(p)) or np.ptp(support, axis=0).max() < 22:
        return None
    dx, dy = np.median(flow[inliers], axis=0) * 4
    if abs(dx) > 200 or abs(dy) > 110:
        return None
    return float(dx), float(dy)


@dataclass(slots=True)
class CrabGroundFlow:
    """Keep screen offsets from the last sighting separate from steering and clamp velocity."""

    sand: Frame | None = None
    shift: Point | None = None
    velocity: Point | None = None
    _ground: Point | None = None
    _age: int = 0
    _elapsed: float = 0.0

    def seed(self, segmentation: Frame | None) -> None:
        self._age = 0
        if segmentation is None:
            self.sand = None
            return
        terrain = cv2.resize(segmentation, _SIZE, interpolation=cv2.INTER_NEAREST)
        self.sand = cv2.erode((terrain == SEG_BEACH_SAND).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))

    def project(
        self, before: Frame, after: Frame, target: BeachDetection, camera: Point, dt: float, misses: int,
    ) -> None:
        previous = self.shift if misses else (0.0, 0.0)
        self._elapsed = self._elapsed + dt if misses else dt
        self.shift = self._ground = None
        self._age += 1
        if (
            self.sand is None or previous is None or self._age > 6 or misses > 3
            or self._elapsed > 0.32 or dt >= 0.25 or abs(camera[0]) > 205
            or before.shape != after.shape or before.shape[:2] != (720, 1280)
        ):
            self.sand = self.velocity = None
            return
        x, y = target.center
        x0, y0, x1, y1 = target.box
        radius = max(13, round(math.hypot(x1 - x0, y1 - y0) / 8) + 6)
        center = x + previous[0], y + previous[1]
        self._ground = _sand_shift(before, after, self.sand, center, radius, camera)
        if self._ground is None:
            self.sand = self.velocity = None
            return
        dx, dy = self._ground
        transform = np.array([[1, 0, dx / 4], [0, 1, dy / 4]], dtype=np.float32)
        self.sand = cv2.warpAffine(self.sand, transform, _SIZE, flags=cv2.INTER_NEAREST)
        vx, vy = self.velocity or (0.0, 0.0)
        horizon = min(dt, 0.12) * 0.65 ** misses
        self.shift = previous[0] + dx + vx * horizon, previous[1] + dy + vy * horizon

    def observe(self, target: BeachDetection, match: BeachDetection, dt: float, misses: int) -> None:
        # A gap, class switch or implausible jump is not a velocity measurement.
        if self._ground is None or misses or target.class_id != match.class_id:
            self.velocity = None
            return
        dx, dy = self._ground
        x, y = target.center
        vx = (match.center[0] - x - dx) / max(0.02, dt)
        vy = (match.center[1] - y - dy) / max(0.02, dt)
        if math.hypot(vx, vy) > 560:
            self.velocity = None
            return
        if self.velocity is not None:
            vx = 0.6 * vx + 0.4 * self.velocity[0]
            vy = 0.6 * vy + 0.4 * self.velocity[1]
        self.velocity = vx, vy
