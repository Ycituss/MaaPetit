"""Coastal fishing target tracking."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import statistics

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

from .models import FishShadow, CastReticle
from .cast_settings import (
    _CAST_MOVING_SPEED,
    _CAST_LEAD_MAX_PX,
    _CAST_VELOCITY_HISTORY_MAX,
    _CAST_VELOCITY_HISTORY_WINDOW_S,
)


def _fish_tracking_radius(dt: float) -> float:
    return max(75.0, min(145.0, 55.0 + 180.0 * max(0.0, dt)))


# Logged pond swims stay below ~100 px/s. Fish in one school sit 100-170 px
# apart, so the generic radius can hand a hidden target to its neighbour.
_POND_IDENTITY_SPEED = 160.0
_POND_IDENTITY_SLACK = 25.0


def _pond_identity_radius(dt: float) -> float:
    """Largest displacement still explained by one pond fish between two frames."""
    return min(_fish_tracking_radius(dt), _POND_IDENTITY_SLACK + _POND_IDENTITY_SPEED * max(0.0, dt))


def _pond_projected_target(target: _TrackedFish, shift: tuple[float, float], now: float) -> tuple[float, float]:
    lead = min(max(0.0, now - target.last_seen_at), 0.6) if target.vel_samples else 0.0
    return (target.x + shift[0] + target.vx * lead, target.y + shift[1] + target.vy * lead)


def capture_view_scale(runtime: object) -> tuple[float, float]:
    """Residual (horizontal, vertical) squeeze of the normalized 1280x720 frame."""
    sx = getattr(runtime, "capture_horizontal_scale", 1.0)
    sy = getattr(runtime, "capture_vertical_scale", 1.0)
    return (float(sx) if isinstance(sx, (int, float)) and sx > 0 else 1.0,
            float(sy) if isinstance(sy, (int, float)) and sy > 0 else 1.0)


def _ref_dist(dx: float, dy: float, scale: tuple[float, float] = (1.0, 1.0)) -> float:
    """World distance in 16:9 reference pixels. 16:10 frames arrive squeezed
    vertically and 21:9 frames horizontally, so undo that before comparing
    against thresholds measured on 16:9. Window size cancels in normalization."""
    return math.hypot(dx / scale[0], dy / scale[1])


def _is_pond_target(
    fish: FishShadow, target: _TrackedFish, shift: tuple[float, float], now: float,
    scale: tuple[float, float] = (1.0, 1.0),
) -> bool:
    px, py = _pond_projected_target(target, shift, now)
    return _ref_dist(fish.cx - px, fish.cy - py, scale) <= _pond_identity_radius(now - target.last_seen_at)


def _subpixel_peak_2d(res: Frame, mx: int, my: int) -> tuple[float, float]:
    """Parabolic 1D sub-pixel refinement along X and Y around a `matchTemplate` peak."""
    rh, rw = res.shape[:2]
    ox = oy = 0.0
    if 0 < mx < rw - 1:
        a, b, c = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-6:
            ox = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
    if 0 < my < rh - 1:
        a, b, c = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-6:
            oy = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
    return (mx + ox, my + oy)


def _estimate_aim_bg_shift(prev_small: Frame, curr_small: Frame) -> tuple[float, float]:
    """Estimate static-background screen shift `(bg_dx, bg_dy)` between two 1/4-res aim crops.

    While holding LMB, the game camera smoothly pans (~0.55x) toward the cast reticle and
    jumps vertically (~±80 px at 720p) when crossing an elevation cliff. Matching four
    quadrant patches at 1/4 resolution (~3-4 ms) captures both smooth pans and large
    single-step elevation jumps while staying immune to local player/reticle motion and
    uniform/blank test frames.
    """
    if prev_small.shape != curr_small.shape or prev_small.size == 0:
        return (0.0, 0.0)
    sh, sw = prev_small.shape[:2]
    if sh < 80 or sw < 120 or float(np.std(prev_small)) < 2.5 or float(np.std(curr_small)) < 2.5:
        return (0.0, 0.0)
    px = min(36, sw // 5)
    py = min(28, sh // 4)
    pw = max(24, (sw - 2 * px) // 2)
    ph = max(20, (sh - 2 * py) // 2)
    quadrants = (
        (px, py),
        (sw - px - pw, py),
        (px, sh - py - ph),
        (sw - px - pw, sh - py - ph),
    )
    shifts: list[tuple[float, float, float]] = []
    for tx, ty in quadrants:
        tpl = prev_small[ty : ty + ph, tx : tx + pw]
        if float(np.std(tpl)) < 3.5:
            continue
        sx0, sy0 = max(0, tx - px), max(0, ty - py)
        sx1, sy1 = min(sw, tx + pw + px), min(sh, ty + ph + py)
        search = curr_small[sy0:sy1, sx0:sx1]
        if search.shape[0] < ph or search.shape[1] < pw:
            continue
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if float(mv) >= 0.62:
            rx, ry = _subpixel_peak_2d(res, int(ml[0]), int(ml[1]))
            shifts.append(((sx0 + rx - tx) * 4.0, (sy0 + ry - ty) * 4.0, float(mv)))
    if not shifts:
        return (0.0, 0.0)
    if len(shifts) >= 2:
        mx = float(np.median([s[0] for s in shifts]))
        my = float(np.median([s[1] for s in shifts]))
        good = [(x, y) for x, y, _ in shifts if math.hypot(x - mx, y - my) <= 18.0]
        if len(good) >= 2:
            return (
                float(np.median([p[0] for p in good])),
                float(np.median([p[1] for p in good])),
            )
        best = max(shifts, key=lambda s: s[2])
        return (best[0], best[1]) if best[2] >= 0.78 else (0.0, 0.0)
    return (shifts[0][0], shifts[0][1]) if shifts[0][2] >= 0.75 else (0.0, 0.0)


class _AimCameraMotionTracker:
    """Tracks frame-to-frame background translation during LMB aiming for world-space servoing."""

    def __init__(self) -> None:
        self._prev_small: Frame | None = None
        self._last_step: tuple[float, float] = (0.0, 0.0)
        self._move_shift: tuple[float, float] = (0.0, 0.0)
        self._fish_shift: tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def _prep(frame: Frame) -> Frame | None:
        if frame.ndim != 3 or frame.shape[0] < 360 or frame.shape[1] < 640:
            return None
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.16) : int(h * 0.88), int(w * 0.14) : int(w * 0.90)]
        small = cv2.resize(roi, (roi.shape[1] // 4, roi.shape[0] // 4), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def observe(self, frame: Frame) -> tuple[float, float]:
        small = self._prep(frame)
        if small is None:
            self._last_step = (0.0, 0.0)
            return self._last_step
        if self._prev_small is None:
            self._prev_small = small
            self._last_step = (0.0, 0.0)
            return self._last_step
        dx, dy = _estimate_aim_bg_shift(self._prev_small, small)
        self._prev_small = small
        self._last_step = (dx, dy)
        self._move_shift = (self._move_shift[0] + dx, self._move_shift[1] + dy)
        self._fish_shift = (self._fish_shift[0] + dx, self._fish_shift[1] + dy)
        return self._last_step

    def mark_move_origin(self) -> None:
        self._move_shift = (0.0, 0.0)

    def consume_fish_shift(self) -> tuple[float, float]:
        shift = self._fish_shift
        self._fish_shift = (0.0, 0.0)
        return shift

    @property
    def move_shift(self) -> tuple[float, float]:
        return self._move_shift

    @property
    def last_step(self) -> tuple[float, float]:
        return self._last_step


@dataclass
class _ReticleHistory:
    prev_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None

    def predict_hint(self, gain_x: float, gain_y: float) -> tuple[int, int] | None:
        ret = self.prev_ret
        if ret is None or ret.state not in ("hit", "miss", "red"):
            return None
        move = self.prev_move
        if move is not None:
            return (
                int(round(ret.cx + move[0] / max(gain_x, 1.0))),
                int(round(ret.cy + move[1] / max(gain_y, 1.0))),
            )
        return (ret.cx, ret.cy)

    def motion_sample(
        self,
        curr_ret: CastReticle,
        *,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[int, int, int, int] | None:
        if self.prev_ret is None or self.prev_move is None:
            return None
        return (
            self.prev_move[0],
            self.prev_move[1],
            int(round((curr_ret.cx - self.prev_ret.cx) - bg_shift[0])),
            int(round((curr_ret.cy - self.prev_ret.cy) - bg_shift[1])),
        )

    def record(self, ret: CastReticle, move: tuple[int, int]) -> None:
        self.prev_ret = ret
        self.prev_move = move

    def clear(self) -> None:
        self.prev_ret = None
        self.prev_move = None


def _ai_conf_of(fish: FishShadow) -> float | None:
    if fish.source in ("ai_fish", "ai_gold"):
        return round(float(fish.peak_contrast) / 100.0, 3)
    return None


@dataclass(frozen=True)
class _TrackedFish:
    """Immutable snapshot of the active aiming target, velocity estimate, and sync state."""

    x: float
    y: float
    area: int
    is_gold: bool
    source: str
    box: tuple[int, int, int, int]
    conf: float | None
    last_seen_at: float
    vx: float = 0.0
    vy: float = 0.0
    vel_samples: int = 0
    first_live_snap: bool = True
    first_snap_miss_streak: int = 0
    live_synced: bool = False
    detection: FishShadow | None = field(default=None, compare=False)
    identity: object = field(default_factory=object, compare=False)
    # Recent instantaneous screen velocities.  The public vx/vy are the
    # component-wise median of this short sliding window.
    velocity_history: tuple[tuple[float, float], ...] = field(
        default=(), compare=False, repr=False
    )
    # Matches velocity_history one-for-one; used to bound the window in time
    # instead of in frames, since capture frame rate varies by machine.
    velocity_history_times: tuple[float, ...] = field(
        default=(), compare=False, repr=False
    )
    # Two consecutive displacements against the pre-turn heading mark a real
    # reversal; a single noisy jump does not dirty the cast's learning.
    turn_streak: int = 0
    turn_reference: tuple[float, float] | None = field(
        default=None, compare=False, repr=False
    )
    turn_detected: bool = False

    @classmethod
    def from_initial(cls, fish: FishShadow, now: float) -> _TrackedFish:
        return cls(
            x=fish.cx,
            y=fish.cy,
            area=int(fish.area_px),
            is_gold=bool(fish.is_gold),
            source=fish.source,
            box=fish.box,
            conf=_ai_conf_of(fish),
            last_seen_at=now,
            first_live_snap=True,
            live_synced=False,
        )

    @classmethod
    def from_live(cls, fish: FishShadow, now: float) -> _TrackedFish:
        return cls(
            x=fish.cx,
            y=fish.cy,
            area=int(fish.area_px),
            is_gold=bool(fish.is_gold),
            source=fish.source,
            box=fish.box,
            conf=_ai_conf_of(fish),
            last_seen_at=now,
            first_live_snap=False,
            live_synced=True,
            detection=fish,
        )

    def updated_from_match(
        self,
        fish: FishShadow,
        now: float,
        *,
        preserve_metadata: bool = False,
    ) -> _TrackedFish:
        dt = now - self.last_seen_at
        vx, vy, samples = 0.0, 0.0, 0
        history = self.velocity_history
        history_times = self.velocity_history_times
        turn_streak = self.turn_streak
        turn_reference = self.turn_reference
        turn_detected = self.turn_detected
        if self.live_synced and self.is_gold == fish.is_gold and 0.04 <= dt <= 0.60:
            inst_vx = (fish.cx - self.x) / dt
            inst_vy = (fish.cy - self.y) / dt
            speed = math.hypot(inst_vx, inst_vy)
            if 0 < speed <= 220.0:
                # Detect a real reversal against the heading from before the
                # first reversed displacement.  The reference is preserved
                # through the history reset so the second reverse frame is
                # compared with the same old heading.
                if turn_streak > 0 and turn_reference is not None:
                    if turn_reference[0] * inst_vx + turn_reference[1] * inst_vy < 0:
                        turn_streak += 1
                    else:
                        turn_streak = 0
                        turn_reference = None
                elif self.vel_samples >= 1 and self.speed >= _CAST_MOVING_SPEED and (self.vx != 0.0 or self.vy != 0.0):
                    if self.vx * inst_vx + self.vy * inst_vy < 0:
                        turn_streak = 1
                        turn_reference = (self.vx, self.vy)
                    else:
                        turn_streak = 0
                        turn_reference = None
                if turn_streak >= 2:
                    turn_detected = True
                # Seed from the first displacement. A stop or turn invalidates
                # the old heading; require another agreeing displacement.
                same_band = (self.speed >= _CAST_MOVING_SPEED) == (speed >= _CAST_MOVING_SPEED)
                if (
                    self.vel_samples
                    and same_band
                    and self.vx * inst_vx + self.vy * inst_vy > 0
                ):
                    if history:
                        if len(history_times) != len(history):
                            history_times = tuple(
                                now - dt * (len(history) - index)
                                for index in range(len(history))
                            )
                        pairs = [*zip(history, history_times), ((inst_vx, inst_vy), now)]
                        pairs = [
                            (velocity, stamp)
                            for velocity, stamp in pairs
                            if now - stamp <= _CAST_VELOCITY_HISTORY_WINDOW_S
                        ][-_CAST_VELOCITY_HISTORY_MAX:]
                        history = tuple(velocity for velocity, _stamp in pairs)
                        history_times = tuple(stamp for _velocity, stamp in pairs)
                    else:
                        history = ((inst_vx, inst_vy),)
                        history_times = (now,)
                    samples = self.vel_samples + 1
                else:
                    history = ((inst_vx, inst_vy),)
                    history_times = (now,)
                    samples = 1
                # Median of up to five recent displacement velocities, bounded
                # to a short time window.  The median is stable against a single
                # tracking jump while still reacting quickly when the fish
                # actually turns (dot <= 0).
                vx = float(statistics.median(v[0] for v in history))
                vy = float(statistics.median(v[1] for v in history))
            else:
                history = ()
                history_times = ()
                turn_streak = 0
                turn_reference = None
        else:
            history = ()
            history_times = ()
            turn_streak = 0
            turn_reference = None
        return _TrackedFish(
            x=fish.cx,
            y=fish.cy,
            area=max(self.area, int(fish.area_px)),
            is_gold=self.is_gold if preserve_metadata else (self.is_gold or fish.is_gold),
            source=self.source if preserve_metadata else fish.source,
            box=self.box if preserve_metadata else fish.box,
            conf=self.conf if preserve_metadata else _ai_conf_of(fish),
            last_seen_at=now,
            vx=vx,
            vy=vy,
            vel_samples=samples,
            first_live_snap=self.first_live_snap if preserve_metadata else False,
            first_snap_miss_streak=self.first_snap_miss_streak if preserve_metadata else 0,
            detection=fish,
            identity=object() if fish.is_gold and not self.is_gold and not preserve_metadata else self.identity,
            live_synced=self.live_synced if preserve_metadata else True,
            velocity_history=history,
            velocity_history_times=history_times,
            turn_streak=turn_streak,
            turn_reference=turn_reference,
            turn_detected=turn_detected,
        )

    def with_cleared_velocity(self) -> _TrackedFish:
        return replace(
            self,
            vx=0.0,
            vy=0.0,
            vel_samples=0,
            velocity_history=(),
            velocity_history_times=(),
            turn_streak=0,
            turn_reference=None,
            turn_detected=False,
        )

    def shifted(self, dx: float, dy: float) -> _TrackedFish:
        """Translate screen coordinates by an observed camera/background shift."""
        bx, by, bw, bh = self.box
        return replace(
            self,
            detection=None,
            x=self.x + dx,
            y=self.y + dy,
            box=(int(round(bx + dx)), int(round(by + dy)), bw, bh),
        )

    def after_scan(self, now: float) -> _TrackedFish:
        if now == self.last_seen_at:
            return self
        stale = replace(self, detection=None)
        return stale.with_cleared_velocity() if now - self.last_seen_at > 0.60 else stale

    @property
    def moving(self) -> bool:
        return self.detection is not None and self.vel_samples >= 2 and self.speed >= _CAST_MOVING_SPEED

    def lead_offset(self, *, enabled: bool) -> tuple[float, float]:
        if not enabled or not self.moving:
            return (0.0, 0.0)
        # One ordinary correction interval, bounded by the approach lead cap.
        horizon = min(0.30, _CAST_LEAD_MAX_PX / self.speed)
        return self.vx * horizon, self.vy * horizon

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class _AwaitingTarget:
    """No initial target was provided; waiting for the first aiming-camera fish scan."""


@dataclass(frozen=True)
class _ApproachTarget:
    """Closed-loop coarse-to-fine servoing toward a tracked fish target."""

    target: _TrackedFish
    clamped_streak: int = 0


@dataclass(frozen=True)
class _MicroProbing:
    """6-direction hex micro-probe around a dashed on-target candidate."""

    target: _TrackedFish
    anchor: tuple[float, float]
    scale: float
    step: int = 0
    stuck_steps: int = 0


_AimPhase = _AwaitingTarget | _ApproachTarget | _MicroProbing


def _phase_target(phase: _AimPhase) -> _TrackedFish | None:
    if isinstance(phase, (_ApproachTarget, _MicroProbing)):
        return phase.target
    return None


def _phase_first_live_snap(phase: _AimPhase) -> bool:
    if isinstance(phase, (_ApproachTarget, _MicroProbing)):
        return phase.target.first_live_snap
    return isinstance(phase, _AwaitingTarget)


@dataclass(frozen=True)
class _NudgeHit:
    ret: CastReticle
    frame: Frame
    rolled_back: bool


@dataclass(frozen=True)
class _NudgeSlipped:
    last_frame: Frame


_NudgeOutcome = _NudgeHit | _NudgeSlipped


def _accept_any_reticle(_ret: CastReticle) -> bool:
    return True
