"""Shared camera angle estimation and paired-pond bite timing."""

import time

import cv2
import numpy as np

from obsyc.agent.action.pond_fishing import HookVision, PondFishing


def pair_grid(im):
    # Crop first so even edges spanning the entire screen supply endpoints.
    # A reduced frame keeps yaw sampling out of the critical brake interval.
    small = cv2.resize(im[90:636, 172:1108], (468, 273), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    yaw = edge_yaw(gray)
    if yaw is not None:
        return yaw
    # Tinted light can make the path and its background equally bright.
    chroma = cv2.addWeighted(small[:, :, 0], 1.5, small[:, :, 1], -1.5, 128)
    return edge_yaw(chroma)


def edge_yaw(channel):
    lines = cv2.createLineSegmentDetector(0).detect(channel)[0]
    if lines is None:
        return None
    x, y, u, v = lines[:, 0].T * 2

    def flat(a, b):
        s = 1 + 0.00076 * (b - 360)
        return (a - 468) / s, (b - 360) / (0.78 * s)

    x, y = flat(x, y)
    u, v = flat(u, v)
    size = np.hypot(u - x, v - y)
    mask = size > 82
    w = size[mask]
    if w.sum() < 275:
        return None
    degrees = np.degrees(np.arctan2(v - y, u - x))[mask]
    # The layout is orthogonal. Diagonal HUD strokes cannot dominate the vote.
    diff = (degrees[None, :] - np.arange(-45, 45)[:, None] + 45) % 90 - 45
    i = (np.maximum(0, 1 - abs(diff) / 5) @ w).argmax()
    near = w * (abs(diff[i]) < 3.2)
    if near.sum() < w.sum() * 0.30:
        return None
    angle = i - 45 + float(np.average(diff[i], weights=near))
    # A 45-degree view is diagonal, never straight on this layout.
    return (angle + 45) % 90 - 45


class PairHookVision(HookVision):
    first_check = None

    def detect_bite(self, frame, **kwargs):
        if self.first_check is None:
            self.first_check = time.monotonic()
        return super().detect_bite(frame, **kwargs)


class PairFishing(PondFishing):
    vision_type = PairHookVision

    def need_margin(self, detected, check_margin):
        # Two normal detections already fill this pond. A third inference
        # cannot discover a third fish. Keep the extra pass for gold filters.
        if self.quality == "all" and len(detected) >= 2:
            return False
        return super().need_margin(detected, check_margin)

    def preview_water(self, pond, frame, prior, now):
        # Reuse only the water boundary between adjacent stationary frames.
        # Fish positions, eligibility and the two-frame match are always fresh.
        prev = self.observed_frame
        if (
            not self.route.params.get("fast_aim", True)
            or not prior
            or prior[0] != pond
            or not 0 <= now - prior[1] <= 0.38
            or self.observed_generation != self.adapter.generation
            or self.observed_water is None
            or prev is None
            or prev.shape != frame.shape
            or self.route.early_dx
        ):
            return None
        diff = cv2.absdiff(prev[90:630:8, 140:1140:8], frame[90:630:8, 140:1140:8])
        if diff.mean() > 5 or (diff > 16).mean() > 0.05:
            return None
        return self.observed_water

    def bite_limit(self, target):
        # Last round had a successful 24 s two-fish attempt. Preserve the
        # stock 20 s bite window on multi-fish and high-quality targets.
        if (
            self.route.params.get("fast_aim", True)
            and self.quality == "all"
            and self.remaining == 1
            and not target.is_gold
        ):
            return 14.0
        return super().bite_limit(target)

    def cast(self, target, frame, *, chained=False):
        before = self.count.casts
        started = time.monotonic()
        self.fv.first_check = None
        result = super().cast(target, frame, chained=chained)
        end = time.monotonic()
        check, hook = self.fv.first_check, self.fv.hooked_at
        casts = self.count.casts - before
        # The engine may recast internally. Do not count that as one long
        # bite wait. No I/O is performed inside the time-critical bite loop.
        msg = f"timing casts={casts} total={end - started:.3f} limit={self.bite_limit(target):g}"
        if check is not None:
            msg += f" to_check={check - started:.3f}"
        if hook is not None and started <= hook <= end:
            if casts == 1 and check is not None and check <= hook:
                msg += f" wait={hook - check:.3f}"
            msg += f" reel_result={end - hook:.3f}"
        self.route.event(msg)
        return result
