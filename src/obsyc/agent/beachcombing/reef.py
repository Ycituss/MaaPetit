"""Coastal reef obstacle avoidance (corridor detour + APF) and safe perimeter orbiting for hidden lobsters."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from obsyc.agent.beachcombing_ai import SEG_DEEP_OCEAN, BeachDetection
from obsyc.agent.coastal_vision import PLAYER_SCREEN_CENTER
from obsyc.agent.img_types import Frame


@dataclass(frozen=True)
class ReefAvoidanceCommand:
    """Proactive hard collision-avoidance command around a close reef blocking the player corridor."""

    active: bool
    walk_keys: tuple[str, ...]
    yaw_deg: float
    detour_side: str | None = None  # "left" | "right" | None


def _side_deep_ratio(seg_mask: Frame | None, side: str) -> float:
    if seg_mask is None or seg_mask.ndim != 2 or seg_mask.size == 0:
        return 0.0
    h, w = seg_mask.shape
    if side == "left":
        patch = seg_mask[round(h * 0.42) : round(h * 0.80), round(w * 0.10) : round(w * 0.42)]
    else:
        patch = seg_mask[round(h * 0.42) : round(h * 0.80), round(w * 0.58) : round(w * 0.90)]
    return float(np.mean(patch == SEG_DEEP_OCEAN)) if patch.size else 0.0


def compute_reef_avoidance(
    reef_boxes: Sequence[tuple[float, float, float, float]],
    seg_mask: Frame | None,
    patrol_dir: str | None,
    *,
    feet_y: float = 540.0,
    forced_side: str | None = None,
    yaw_from_cruise_deg: float = 0.0,
) -> ReefAvoidanceCommand:
    """Return a clean detour (strafe + bounded outward yaw, or back-step when touching) if a reef blocks our lane.

    - Triggers whenever any reef rock (`class 14`) sits in the near collision corridor
      (`y2 >= 355` and horizontal overlap with player body lane `x in [525, 755]`).
    - Strongly favors the wide dry-sand side (and honors path-memory's `forced_side` so we never
      ping-pong left<->right on the same rock!), while capping outward yaw against `yaw_from_cruise_deg`
      so lateral strafe clears the boulder WITHOUT twisting the camera backward into CW<->CCW reversal!
    """
    if not reef_boxes:
        return ReefAvoidanceCommand(False, (), 0.0)

    blocking: list[tuple[float, float, float, float]] = []
    for box in reef_boxes:
        x1, y1, x2, y2 = box
        if y2 < 355.0 or y1 > feet_y + 70.0:
            continue
        if x1 <= 755.0 and x2 >= 525.0:
            blocking.append(box)

    if not blocking:
        return ReefAvoidanceCommand(False, (), 0.0)

    # Merge horizontal footprint of all close blocking rocks so we steer clear of clustered reefs.
    min_x1 = min(b[0] for b in blocking)
    max_x2 = max(b[2] for b in blocking)
    max_y2 = max(b[3] for b in blocking)
    cluster_cx = 0.5 * (min_x1 + max_x2)

    if forced_side in ("left", "right"):
        detour_side = forced_side
    else:
        left_space = max(0.0, min_x1)
        right_space = max(0.0, 1280.0 - max_x2)
        left_deep = _side_deep_ratio(seg_mask, "left")
        right_deep = _side_deep_ratio(seg_mask, "right")

        # Strongly prefer dry-sand side (wide walkable beach!) and penalize steering into deep ocean.
        sand_side = "left" if patrol_dir == "ccw" else ("right" if patrol_dir == "cw" else None)
        left_score = left_space - left_deep * 650.0 + (240.0 if sand_side == "left" else 0.0)
        right_score = right_space - right_deep * 650.0 + (240.0 if sand_side == "right" else 0.0)
        if cluster_cx > PLAYER_SCREEN_CENTER[0] + 45.0:
            left_score += 90.0
        elif cluster_cx < PLAYER_SCREEN_CENTER[0] - 45.0:
            right_score += 90.0
        detour_side = "left" if left_score >= right_score else "right"

    yaw_sign = -1.0 if detour_side == "left" else 1.0
    if max_y2 >= 500.0:
        walk_keys: tuple[str, ...] = ("backward", detour_side)
        raw_yaw = yaw_sign * 18.0
    elif max_y2 >= 435.0:
        walk_keys = (detour_side,)
        raw_yaw = yaw_sign * 15.0
    else:
        walk_keys = ("forward", detour_side)
        raw_yaw = yaw_sign * 12.0

    # Clamp outward yaw so dodging a boulder NEVER twists the camera > 48° off the shoreline heading!
    if abs(yaw_from_cruise_deg + raw_yaw) > 48.0 and (yaw_from_cruise_deg * raw_yaw > 0.0):
        rem = max(0.0, 48.0 - abs(yaw_from_cruise_deg))
        raw_yaw = math.copysign(rem, raw_yaw)

    return ReefAvoidanceCommand(True, walk_keys, raw_yaw, detour_side=detour_side)


def reef_apf_avoidance_deg(
    reef_boxes: Sequence[tuple[float, float, float, float]],
    *,
    feet_y: float = 540.0,
    preferred_side: float = 0.0,
    target_center: tuple[float, float] | None = None,
) -> float:
    """Artificial Potential Field (APF) tangential repulsion angle (deg) around nearby reef rocks."""
    if not reef_boxes:
        return 0.0
    repulse = 0.0
    chase_mode = target_center is not None
    for x1, y1, x2, y2 in reef_boxes:
        if y2 < 275.0 or y1 > feet_y + 60.0:
            continue
        if target_center is not None:
            # During active pursuit, only deflect around reefs that actually sit BETWEEN the player
            # and the target corridor; side rocks off the sightline must never whip camera off target!
            tx, ty = target_center
            if y2 <= ty + 12.0:
                continue
            denom = max(1.0, feet_y - ty)
            frac = max(0.0, min(1.0, (feet_y - min(feet_y, y2)) / denom))
            corridor_x = PLAYER_SCREEN_CENTER[0] + (tx - PLAYER_SCREEN_CENTER[0]) * frac
            if not (x1 - 58.0 <= corridor_x <= x2 + 58.0):
                continue
        cx = (x1 + x2) * 0.5
        half_w = max(20.0, (x2 - x1) * 0.5)
        dx = cx - PLAYER_SCREEN_CENTER[0]
        clearance = abs(dx) - (half_w + 92.0)
        if clearance >= 120.0:
            continue
        fwd_w = max(0.20, min(1.0, (y2 - 275.0) / max(1.0, feet_y - 275.0)))
        prox_w = max(0.0, min(1.0, (120.0 - clearance) / 120.0))
        strength = (26.0 if chase_mode else 38.0) * fwd_w * prox_w
        if abs(dx) >= 24.0:
            push_dir = -1.0 if dx > 0.0 else 1.0
        else:
            push_dir = 1.0 if preferred_side > 0.0 else (-1.0 if preferred_side < 0.0 else -1.0)
        repulse += push_dir * strength
    cap = 26.0 if chase_mode else 40.0
    return float(max(-cap, min(cap, repulse)))


@dataclass(frozen=True)
class ReefOrbitCommand:
    """Per-tick reef inspection command while peeking around a coastal rock for lobsters."""

    active: bool
    walk_keys: tuple[str, ...]
    yaw_deg: float
    done: bool = False


class ReefOrbiter:
    """Short bounded perimeter arc around a prominent coastal reef to spot hidden lobsters/langoustines.

    - Triggers only on medium-distance prominent reefs (`class 14`, `340 <= y2 <= 475`, `width >= 105`)
      with a strict cooldown (`16s` completed, `10s` even if interrupted by a chase!) so patrol NEVER
      re-orbits or wedges against the same boulder.
    - Never walks `"forward"` into a blocking reef: strafes cleanly outward until the rock is off
      the central corridor, peeking inward gently (`<= 24°` cumulative) to expose hidden lobsters.
    """

    def __init__(self, *, cooldown_s: float = 16.0, max_duration_s: float = 2.2) -> None:
        self.cooldown_s = float(cooldown_s)
        self.max_duration_s = float(max_duration_s)
        self._active = False
        self._started_at = 0.0
        self._cooldown_until = -999.0
        self._orbit_side = -1  # -1 = flank left, +1 = flank right
        self._accum_yaw_deg = 0.0
        self._ticks = 0
        self.orbits_started = 0

    @property
    def active(self) -> bool:
        return self._active

    def reset(self, now: float, *, apply_cooldown: bool = False) -> None:
        was_active = self._active
        self._active = False
        self._ticks = 0
        self._accum_yaw_deg = 0.0
        if apply_cooldown:
            self._cooldown_until = max(self._cooldown_until, now + self.cooldown_s)
        elif was_active:
            # Even when a chase interrupts an active orbit, enforce a cooldown so we NEVER
            # bounce back into 7 back-to-back orbits on the exact same boulder!
            self._cooldown_until = max(self._cooldown_until, now + min(10.0, self.cooldown_s))

    def pick_candidate(self, reefs: Sequence[BeachDetection]) -> BeachDetection | None:
        """Pick a nearby prominent coastal reef worth peeking around (exclude touching rocks)."""
        best: BeachDetection | None = None
        best_score = -1.0
        for r in reefs:
            if r.class_id != 14 or r.confidence < 0.45:
                continue
            x1, y1, x2, y2 = r.box
            w = x2 - x1
            cx = (x1 + x2) * 0.5
            # Do not start an inspection orbit on a rock already touching feet (`y2 > 480`);
            # `compute_reef_avoidance` handles close obstacle clearance first!
            if y2 < 340.0 or y2 > 480.0 or w < 105.0 or not (210.0 <= cx <= 1070.0):
                continue
            score = y2 + w * 0.4 - abs(cx - PLAYER_SCREEN_CENTER[0]) * 0.35
            if score > best_score:
                best_score = score
                best = r
        return best

    def maybe_start(
        self,
        reefs: Sequence[BeachDetection],
        seg_mask: Frame | None,
        patrol_dir: str | None,
        now: float,
    ) -> bool:
        """Start a short reef-inspection orbit if a prominent reef is nearby and off cooldown."""
        if self._active or now < self._cooldown_until or patrol_dir not in ("ccw", "cw"):
            return False
        reef = self.pick_candidate(reefs)
        if reef is None:
            return False
        pref = -1 if patrol_dir == "ccw" else 1
        side = pref
        left_deep = _side_deep_ratio(seg_mask, "left")
        right_deep = _side_deep_ratio(seg_mask, "right")
        if pref < 0 and left_deep > 0.25 and right_deep < 0.15:
            side = 1
        elif pref > 0 and right_deep > 0.25 and left_deep < 0.15:
            side = -1
        elif min(left_deep, right_deep) > 0.30:
            return False
        self._active = True
        self._started_at = now
        self._orbit_side = side
        self._accum_yaw_deg = 0.0
        self._ticks = 0
        self.orbits_started += 1
        return True

    def step(
        self,
        reefs: Sequence[BeachDetection],
        seg_mask: Frame | None,
        now: float,
    ) -> ReefOrbitCommand:
        """Emit one collision-safe flank-and-peek step around the reef."""
        if not self._active:
            return ReefOrbitCommand(False, (), 0.0, done=True)
        elapsed = now - self._started_at
        if seg_mask is not None and seg_mask.ndim == 2 and seg_mask.size > 0:
            h, w = seg_mask.shape
            fwd_deep = float(
                np.mean(seg_mask[round(h * 0.35) : round(h * 0.65), round(w * 0.38) : round(w * 0.62)] == SEG_DEEP_OCEAN)
            )
            if fwd_deep >= 0.28:
                self.reset(now, apply_cooldown=True)
                return ReefOrbitCommand(False, (), 0.0, done=True)
        if elapsed >= self.max_duration_s:
            unwind = max(-24.0, min(24.0, -self._accum_yaw_deg * 0.70))
            self.reset(now, apply_cooldown=True)
            return ReefOrbitCommand(False, (), unwind, done=True)

        self._ticks += 1
        strafe = "left" if self._orbit_side < 0 else "right"
        # Check if any reef directly blocks center forward lane -> NEVER walk forward into it!
        center_blocked = any(
            r.class_id == 14 and r.confidence >= 0.45 and r.box[3] >= 355.0 and r.box[0] <= 750.0 and r.box[2] >= 530.0
            for r in reefs
        )
        if center_blocked:
            # Pure lateral flank (NEVER forward into the boulder!) while keeping a gentle inward peek.
            peek_deg = (-self._orbit_side) * 4.5 if abs(self._accum_yaw_deg) < 20.0 else 0.0
            self._accum_yaw_deg += peek_deg
            return ReefOrbitCommand(True, (strafe,), peek_deg, done=False)

        reef = self.pick_candidate(reefs)
        if elapsed < self.max_duration_s * 0.55:
            # Safe side clearance: glide past while glancing gently inward (capped at 24° total).
            peek_deg = (-self._orbit_side) * 5.0 if abs(self._accum_yaw_deg) < 24.0 else 0.0
            walk_keys: tuple[str, ...] = ("forward", strafe)
        else:
            peek_deg = (-self._orbit_side) * 4.0 if (reef is not None and abs(self._accum_yaw_deg) < 32.0) else 0.0
            walk_keys = ("forward",)
        self._accum_yaw_deg += peek_deg
        return ReefOrbitCommand(True, walk_keys, peek_deg, done=False)
