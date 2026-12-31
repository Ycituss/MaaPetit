"""Dead-reckoning 2D coastal path memory, obstacle footprints, detour heading restore & loop escape."""
from __future__ import annotations

from collections import deque
from collections.abc import Collection
from dataclasses import dataclass
import math


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Signed shortest rotation (deg) to turn from `current_deg` to `target_deg`."""
    return _wrap_deg(target_deg - current_deg)


@dataclass(frozen=True)
class PathSample:
    """Single dead-reckoning trajectory point along the local coastal frame."""

    t: float
    x: float
    y: float
    heading_deg: float
    phase: str  # "patrol" | "chase" | "detour"


@dataclass(frozen=True)
class ObstacleMemory:
    """Remembered local reef/pier obstacle footprint so we never ping-pong around the same spot."""

    t: float
    x: float
    y: float
    kind: str         # "reef" | "pier" | "reversal"
    commit_side: str  # "left" | "right"
    radius: float = 2.8


class CoastalPathMemory:
    """Tracks local 2D odometry `(x, y, heading)`, cruising shoreline heading, and recent obstacles.

    Solves the two root causes of reef/pier ping-pong without needing external minimap coordinates:
    1) **Heading memory (`cruise_heading_deg` / `detour_entry_heading`)**: remembers the exact shoreline
       heading BEFORE a reef/pier detour so exiting a pier bypass or reef dodge restores the original
       heading cleanly instead of drifting 140° backward and triggering `check_reversed` into the same obstacle!
    2) **Spatial obstacle & loop memory (`samples`, `obstacles`)**: commits to ONE consistent detour side
       near a remembered boulder/pier and detects local looping (`high walked path length` with `tiny net
       displacement`, or repeated obstacle hits at the same `(x, y)` spot), triggering a clean sand-side bypass!
    """

    def __init__(
        self,
        *,
        max_samples: int = 360,
        obstacle_ttl_s: float = 45.0,
    ) -> None:
        self.x: float = 0.0
        self.y: float = 0.0
        self.heading_deg: float = 0.0
        self.cruise_heading_deg: float | None = None
        self._detour_entry_heading: float | None = None
        self._detour_grace_until: float = -999.0
        self._last_step_t: float | None = None
        self._last_loop_escape_at: float = -999.0
        self._obstacle_ttl_s = float(obstacle_ttl_s)
        self.samples: deque[PathSample] = deque(maxlen=max(32, int(max_samples)))
        self.obstacles: deque[ObstacleMemory] = deque(maxlen=48)
        self.total_distance: float = 0.0
        self.loop_escapes: int = 0

    def reset_reference(self) -> None:
        """Map navigation moves outside our odometry. Keep session totals, discard local bearings."""
        self.x = self.y = self.heading_deg = 0.0
        self.cruise_heading_deg = self._detour_entry_heading = None
        self._last_step_t = None
        self._detour_grace_until = self._last_loop_escape_at = -999.0
        self.samples.clear()
        self.obstacles.clear()

    def record_yaw(self, delta_deg: float) -> None:
        """Integrate every camera horizontal turn into continuous unwrapped/wrapped heading."""
        if not math.isfinite(delta_deg) or abs(delta_deg) < 1e-4:
            return
        self.heading_deg = _wrap_deg(self.heading_deg + float(delta_deg))

    def step_motion(
        self,
        held_keys: Collection[str],
        now: float,
        *,
        sprinting: bool = False,
        phase: str = "patrol",
    ) -> None:
        """Integrate dead-reckoning 2D position `(x, y)` from held WASD keys + current heading."""
        t = float(now)
        if self._last_step_t is None:
            self._last_step_t = t
            self.samples.append(PathSample(t, self.x, self.y, self.heading_deg, phase))
            return
        dt = max(0.0, min(0.6, t - self._last_step_t))
        self._last_step_t = t
        if dt <= 1e-4:
            return
        fwd = (1.0 if "forward" in held_keys else 0.0) - (1.0 if "backward" in held_keys else 0.0)
        strafe = (1.0 if "right" in held_keys else 0.0) - (1.0 if "left" in held_keys else 0.0)
        mag = math.hypot(fwd, strafe)
        if mag > 0.0:
            speed = 1.45 if sprinting else 1.0
            local_angle = math.atan2(strafe, fwd)  # 0=forward, +pi/2=right
            world_rad = math.radians(self.heading_deg) + local_angle
            dist = speed * dt
            self.x += math.sin(world_rad) * dist
            self.y += math.cos(world_rad) * dist
            self.total_distance += dist
        self.samples.append(PathSample(t, self.x, self.y, self.heading_deg, phase))
        self._prune_obstacles(t)

    def record_cruising_heading(self) -> None:
        """Update smoothed reference shoreline heading during clean unobstructed forward cruise."""
        if self.cruise_heading_deg is None:
            self.cruise_heading_deg = self.heading_deg
            return
        diff = _angle_diff_deg(self.heading_deg, self.cruise_heading_deg)
        self.cruise_heading_deg = _wrap_deg(self.cruise_heading_deg + 0.25 * diff)

    def begin_detour(self) -> float:
        """Save the shoreline heading right before starting a pier/reef detour."""
        ref = self.cruise_heading_deg if self.cruise_heading_deg is not None else self.heading_deg
        self._detour_entry_heading = ref
        return ref

    def detour_rejoin_yaw_deg(self, *, max_turn_deg: float = 95.0) -> float | None:
        """Return signed camera turn (deg) to restore pre-detour shoreline heading cleanly on exit."""
        ref = self._detour_entry_heading if self._detour_entry_heading is not None else self.cruise_heading_deg
        if ref is None:
            return None
        diff = _angle_diff_deg(ref, self.heading_deg)
        return float(max(-max_turn_deg, min(max_turn_deg, diff)))

    def finish_detour(self, now: float, *, grace_s: float = 2.8) -> None:
        """Arm a short post-detour anti-reversal grace window so oblique exit frames don't flip 180°."""
        self._detour_entry_heading = None
        self._detour_grace_until = max(self._detour_grace_until, float(now) + max(0.0, float(grace_s)))

    def detour_grace_active(self, now: float) -> bool:
        return float(now) < self._detour_grace_until

    def yaw_from_cruise(self) -> float:
        """Signed yaw offset (deg) of current heading relative to saved cruising shoreline heading."""
        if self.cruise_heading_deg is None:
            return 0.0
        return _angle_diff_deg(self.heading_deg, self.cruise_heading_deg)

    def _prune_obstacles(self, now: float) -> None:
        cutoff = float(now) - self._obstacle_ttl_s
        while self.obstacles and self.obstacles[0].t < cutoff:
            self.obstacles.popleft()

    def mark_obstacle(
        self,
        kind: str,
        *,
        commit_side: str,
        now: float,
        ahead_dist: float = 1.4,
    ) -> None:
        """Stamp an obstacle ahead of current pose so nearby ticks keep one consistent detour side."""
        t = float(now)
        self._prune_obstacles(t)
        rad = math.radians(self.heading_deg)
        ox = self.x + math.sin(rad) * float(ahead_dist)
        oy = self.y + math.cos(rad) * float(ahead_dist)
        self.obstacles.append(ObstacleMemory(t=t, x=ox, y=oy, kind=kind, commit_side=commit_side))

    def committed_side_near(self, now: float, *, kind: str = "reef", radius: float = 3.2) -> str | None:
        """If still within `radius` of a recently marked obstacle, return its committed detour side."""
        t = float(now)
        self._prune_obstacles(t)
        for obs in reversed(self.obstacles):
            if obs.kind != kind:
                continue
            if math.hypot(self.x - obs.x, self.y - obs.y) <= max(radius, obs.radius):
                return obs.commit_side
        return None

    def is_loop_trapped(
        self,
        now: float,
        *,
        window_s: float = 10.0,
        cooldown_s: float = 6.5,
    ) -> bool:
        """Detect looping in place around the same reef/pier from recorded 2D path + obstacle stamps.

        Triggers when EITHER:
        1) `>= 3` obstacle/reversal hits happened within `3.2` units of current `(x, y)` in the last `12s`, OR
        2) Over the last `window_s` seconds of patrol/detour, total walked path `>= 4.8` units while
           net displacement `< 1.9` units (classic walking back-and-forth around the same boulder!).
        """
        t = float(now)
        if (t - self._last_loop_escape_at) < cooldown_s:
            return False
        self._prune_obstacles(t)

        recent_hits = sum(
            1
            for obs in self.obstacles
            if (t - obs.t) <= 12.0 and math.hypot(self.x - obs.x, self.y - obs.y) <= 3.2
        )
        if recent_hits >= 3:
            return True

        pts = [s for s in self.samples if (t - s.t) <= window_s and s.phase in ("patrol", "detour")]
        if len(pts) < 6 or (pts[-1].t - pts[0].t) < min(5.0, window_s * 0.6):
            return False
        walked = 0.0
        for a, b in zip(pts, pts[1:]):
            walked += math.hypot(b.x - a.x, b.y - a.y)
        net = math.hypot(pts[-1].x - pts[0].x, pts[-1].y - pts[0].y)
        return walked >= 4.8 and net < 1.9

    def mark_loop_escape(self, now: float) -> None:
        """Record a committed loop-escape maneuver and clear stale nearby obstacle stamps."""
        t = float(now)
        self._last_loop_escape_at = t
        self.loop_escapes += 1
        self._detour_grace_until = max(self._detour_grace_until, t + 3.0)
        # Clear obstacles within the spot we are escaping so fresh ticks don't re-trigger immediately.
        kept = [obs for obs in self.obstacles if math.hypot(self.x - obs.x, self.y - obs.y) > 3.5]
        self.obstacles.clear()
        self.obstacles.extend(kept)
