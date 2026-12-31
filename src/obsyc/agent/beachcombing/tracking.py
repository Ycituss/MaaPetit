"""Target priority ranking, 2D Kalman Lead-Intercept tracking, and pitch-coupled chase steering."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math

import cv2
import numpy as np

from obsyc.agent.beachcombing_ai import BeachDetection
from obsyc.agent.coastal_vision import PLAYER_SCREEN_CENTER
from obsyc.agent.game_view import REFERENCE_SIZE
from obsyc.agent.img_types import Frame


LANGOUSTINE_FRONT = 6
CLAWED_FRONT = 8
CLAWED_RAISED = 9
LANGOUSTINE = frozenset((5, LANGOUSTINE_FRONT))
CLAWED_LOBSTER = frozenset((7, CLAWED_FRONT, CLAWED_RAISED))
SPINY_LOBSTER = 10
LOBSTERS = CLAWED_LOBSTER | LANGOUSTINE | {SPINY_LOBSTER}
LOBSTER_WARNINGS = frozenset((LANGOUSTINE_FRONT, CLAWED_RAISED))
SMALL_SEAFOOD = frozenset((0, 1, 2, 3, 4))  # shrimp, crab, hermit crab, urchin, shell
FLEEING_SMALL = frozenset((0, 1, 2))        # fast fleeing small seafood -> Lead Intercept
CRABS = frozenset((1, 2))                  # crab and hermit crab

# Acquisition, tracking and capture share the same species filter. Shells
# and urchins are stationary, so neither needs the fleeing-target lead.
PATROL_TARGETS = SMALL_SEAFOOD | LOBSTERS
_MIN_IOU = 0.25
_MAX_PROJECTION = REFERENCE_SIZE[0] / 3 + 30.0
_MAX_RESIDUAL = 125.0
_CATCH_RADIUS = 75.0
_PITCH_START_DISTANCE = 340.0
_OBLIQUE_FOCAL_X = 900.0  # ~70° horizontal FOV at 1280×720


def is_patrol_target(class_id: int) -> bool:
    return class_id in PATROL_TARGETS


def target_priority(class_id: int) -> int:
    """Lower tiers win, in order of 螯龙虾, 海螯虾, 龙虾, small seafood."""
    if class_id in CLAWED_LOBSTER:
        return 0
    if class_id in LANGOUSTINE:
        return 1
    if class_id == SPINY_LOBSTER:
        return 2
    if class_id in SMALL_SEAFOOD:
        return 3
    return 99


def select_priority_target(detections: Iterable[BeachDetection]) -> BeachDetection | None:
    """Select the highest-priority catchable seafood, nearest within tier."""
    return min(
        (d for d in detections if is_patrol_target(d.class_id)),
        key=lambda d: (target_priority(d.class_id), math.dist(d.center, PLAYER_SCREEN_CENTER), -d.confidence),
        default=None,
    )


def should_preempt_target(
    current: BeachDetection,
    detections: Iterable[BeachDetection],
    *,
    min_confidence: float = 0.25,
    in_arrival: bool = False,
    holding_sneak: bool = False,
) -> BeachDetection | None:
    """Return a strictly higher-priority target when mid-chase preemption is safe.

    Never preempt while already sneaking on a clawed lobster or right inside close Arrival catch range
    so we don't drop an almost-finished catch.
    """
    if holding_sneak or in_arrival:
        return None
    cur_tier = target_priority(current.class_id)
    if cur_tier <= 0:
        return None
    higher = [
        d
        for d in detections
        if is_patrol_target(d.class_id)
        and target_priority(d.class_id) < cur_tier
        and d.confidence >= min_confidence
        and d.center[1] >= 80.0
    ]
    if not higher:
        return None
    return select_priority_target(higher)


@dataclass
class PreemptDebouncer:
    """Require multi-frame spatial + species confirmation before preempting onto another species.

    Prevents single-frame YOLO class flickers (e.g. a crab/shrimp flashing as `class 6` or `9`
    for one frame) from hijacking an active pursuit or causing spurious stop/hold transitions.
    """

    min_hits: int = 2
    max_jump_px: float = 180.0
    _species_id: int | None = None
    _last_xy: tuple[float, float] = (0.0, 0.0)
    _hits: int = 0

    @property
    def pending(self) -> bool:
        return self._hits > 0

    def reset(self) -> None:
        self._species_id = None
        self._hits = 0

    def confirm(self, candidate: BeachDetection | None) -> BeachDetection | None:
        if candidate is None:
            self.reset()
            return None
        sp = _species(candidate.class_id)
        if self._species_id == sp and math.dist(candidate.center, self._last_xy) <= self.max_jump_px:
            self._hits += 1
        else:
            self._species_id = sp
            self._hits = 1
        self._last_xy = candidate.center
        if self._hits >= self.min_hits:
            self.reset()
            return candidate
        return None


def is_distant_clawed_side(target: BeachDetection, *, vertical_scale: float = 1.0) -> bool:
    """Side silhouettes in the far beach band need corroboration before taking priority."""
    return target.class_id == 7 and target.center[1] < 360.0 - 120.0 * vertical_scale


@dataclass
class ClawedLobsterLock:
    """One pursuit's positive sightings and bounded side-to-side search."""

    sightings: int = 0
    confirmed_at: float | None = None
    side_offset: int = 0
    excursions: int = 0
    sweep_used: bool = False
    peak_offset: int = 0
    returning: bool = False
    visible_streak: int = 0
    visible_since: float = 0.0
    next_side: str | None = None
    next_step_at: float = 0.0
    clear_prompts: int = 0
    # A lateral camera view changes the detector label without changing the
    # animal's attitude. This history belongs to just one tracked animal.
    front_seen: bool = False
    waiting_for_lower: bool = False
    lowered_frames: int = 0

    def observe_claws(self, target: BeachDetection | None, *, min_confidence: float) -> bool:
        """Remember frontal contact even after the raised claws come down."""
        if target is not None and target.class_id in (CLAWED_FRONT, CLAWED_RAISED):
            self.front_seen = True
        if target is not None and lobster_warning(target) == CLAWED_RAISED:
            self.front_seen = True
            self.waiting_for_lower = True
        if not self.waiting_for_lower:
            return False
        if (
            target is None or target.class_id not in (7, CLAWED_FRONT)
            or lobster_warning(target) is not None or target.confidence < min_confidence
        ):
            self.lowered_frames = 0
            return False
        self.lowered_frames += 1
        if self.lowered_frames < 3:
            return False
        self.lowered_frames = 0
        self.waiting_for_lower = False
        return True

    @property
    def confirmed(self) -> bool:
        return self.confirmed_at is not None

    @property
    def side_limit(self) -> int:
        return min(4, 2 + self.excursions)

    @property
    def search_exhausted(self) -> bool:
        # Count completed returns, not pulses. A blocked return may still
        # finish later, but we never start a fourth trip on a stale sighting.
        return self.excursions >= 3

    def observe(
        self, target: BeachDetection, now: float, *, min_confidence: float = 0.25, vertical_scale: float = 1.0,
    ) -> bool:
        """Require uninterrupted reliable sightings before holding through a loss."""
        if (
            target.class_id not in CLAWED_LOBSTER or target.warning_class_id is not None
            or target.confidence < min_confidence
        ):
            self.visible_streak = 0
            return False
        if not self.visible_streak:
            self.visible_since = now
        self.visible_streak += 1
        if self.confirmed:
            # A single glimpse between occlusions must not reset the origin every
            # time. If it vanishes again, come back before trying the other side.
            if self.visible_streak >= 3:
                self.side_offset = self.peak_offset = 0
                self.excursions = 0
                self.sweep_used = False
                self.returning = False
                self.next_step_at = 0.0
            elif self.side_offset:
                self.returning = True
            return False
        self.sightings = max(self.sightings, self.visible_streak)
        if self.visible_streak < 3:
            return False
        if is_distant_clawed_side(target, vertical_scale=vertical_scale) and now - self.visible_since < 0.40:
            return False
        self.confirmed_at = now
        self.sweep_used = False
        return True

    def directions(self, target_x: float) -> tuple[str, ...]:
        if self.search_exhausted:
            return ()
        if self.side_offset:
            outward, inward = ("left", "right") if self.side_offset < 0 else ("right", "left")
            # If the next step is blocked, turn back early. Never go farther out
            # after turning back, even if the return lane becomes blocked.
            return (inward,) if self.returning else (outward, inward)
        first = self.next_side or ("left" if target_x >= PLAYER_SCREEN_CENTER[0] else "right")
        return (first, "right" if first == "left" else "left")

    def stepped(self, side: str, now: float) -> None:
        before = abs(self.side_offset)
        if before == 0:
            self.next_side = "right" if side == "left" else "left"
        self.side_offset += -1 if side == "left" else 1
        distance = abs(self.side_offset)
        self.peak_offset = max(self.peak_offset, distance)
        if distance == 0:
            self.excursions += 1
        self.returning = distance > 0 and (distance < before or distance >= self.side_limit)
        # Each pulse gets a fresh observation. Pause longer only at the outside edge.
        self.next_step_at = now + (0.20 if distance >= self.side_limit else 0.0)

    @property
    def reacquire_radius(self) -> float:
        """Widen the same-species gate only after actual lateral movement, up to 270 px."""
        return 180.0 + max(0, self.peak_offset - 1) * 30.0


def occlusion_search_turn(misses: int, swept_deg: float) -> float:
    """Yaw before captures 5–12, measured toward the last escape direction.

    Extend the early look-back once, sweep across the last sight line to the opposite side,
    then recenter in two steps. Each new frame gets a different angle, even for a stationary target.
    """
    if misses == 4:
        return 10.0
    if 5 <= misses <= 9:
        return (-22.0 - swept_deg) / (10 - misses)
    if 10 <= misses <= 11:
        return -swept_deg / (12 - misses)
    return 0.0


def project_oblique_shift(
    yaw_deg: float, down_dy: int, *, vertical_scale: float = 1.0,
) -> tuple[float, float]:
    """Predict target pixel shift in an oblique 1280×720 camera view (+right, +down)."""
    clamped = max(-55.0, min(55.0, float(yaw_deg)))
    dx = -_OBLIQUE_FOCAL_X * math.tan(math.radians(clamped))
    dy = -0.23 * float(down_dy) * float(vertical_scale)
    return (dx, dy)


def target_overlaps_player(target: BeachDetection, *, vertical_scale: float = 1.0) -> bool:
    """Return True if the target box overlaps or hugs the character's torso/feet silhouette."""
    x1, y1, x2, y2 = target.box
    cx, cy = target.center
    ax1, ax2 = 575.0, 705.0
    ay1 = 360.0 + 75.0 * vertical_scale
    ay2 = 360.0 + 210.0 * vertical_scale
    if x1 <= ax2 and x2 >= ax1 and y1 <= ay2 and y2 >= ay1:
        return True
    return abs(cx - REFERENCE_SIZE[0] / 2) <= 135.0 and cy >= 360.0 + 95.0 * vertical_scale


def desired_overhead_pitch(
    target: BeachDetection, *, vertical_scale: float = 1.0, max_dy: int = 540, chase_dy: int = 0,
) -> int:
    """Progressive overhead camera lift (positive dy -> steeper top-down) only when target is close & centered."""
    if not is_patrol_target(target.class_id):
        return 0
    cx, cy = target.center
    if cy > 560.0 or abs(cx - REFERENCE_SIZE[0] / 2) > (360.0 if target.class_id in CLAWED_LOBSTER else 250.0):
        return 0
    if target_overlaps_player(target, vertical_scale=vertical_scale):
        return max_dy
    if target.class_id in LOBSTERS:
        # Start before the animal reaches the character's head. Undo the apparent upward
        # displacement caused by earlier pitch steps so the lift doesn't stall halfway.
        cy -= project_oblique_shift(0.0, chase_dy, vertical_scale=vertical_scale)[1]
        y_start = 360.0 - 210.0 * vertical_scale
        y_full = 360.0 + 20.0 * vertical_scale
    else:
        y_start = 360.0 - 100.0 * vertical_scale
        y_full = 360.0 + 70.0 * vertical_scale
    if cy <= y_start:
        return 0
    frac = min(1.0, max(0.0, (cy - y_start) / max(1.0, y_full - y_start)))
    return round(max_dy * frac)


def is_near_level_target(target: BeachDetection, *, vertical_scale: float = 1.0) -> bool:
    """Gate the first downward pitch by ground contact in the oblique view."""
    x, _ = target.center
    return (
        is_patrol_target(target.class_id)
        and abs(x - REFERENCE_SIZE[0] / 2) <= 240
        and target.box[3] >= REFERENCE_SIZE[1] / 2 + 90 * vertical_scale
    )


def _species(class_id: int) -> int:
    if class_id in CLAWED_LOBSTER:
        return 7
    if class_id in LANGOUSTINE:
        return 5
    return class_id


def _iou(a: BeachDetection, b: BeachDetection) -> float:
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    w = min(ax2, bx2) - max(ax1, bx1)
    h = min(ay2, by2) - max(ay1, by1)
    if w <= 0 or h <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - w * h
    return w * h / union


def lobster_warning(target: BeachDetection) -> int | None:
    """Read the observed warning pose independently of the identity used to rank the target."""
    return target.warning_class_id or (target.class_id if target.class_id in LOBSTER_WARNINGS else None)


def match_clawed_warning(
    previous: BeachDetection,
    detections: Iterable[BeachDetection],
    *,
    expected_shift: tuple[float, float] = (0.0, 0.0),
) -> BeachDetection | None:
    """Keep a clawed lobster locked when its box flickers to a front-facing langoustine.

    Require overlap at the last or camera-projected location. The wider motion gate for
    normal tracking could associate an unrelated langoustine with this lobster.
    """
    if previous.class_id not in CLAWED_LOBSTER:
        return None
    dx, dy = expected_shift
    x1, y1, x2, y2 = previous.box
    projected = BeachDetection(previous.class_id, previous.confidence, (x1 + dx, y1 + dy, x2 + dx, y2 + dy))
    best = None
    best_overlap = _MIN_IOU
    for det in detections:
        if det.class_id != LANGOUSTINE_FRONT:
            continue
        overlap = max(_iou(previous, det), _iou(projected, det))
        if overlap >= best_overlap:
            best_overlap = overlap
            best = BeachDetection(previous.class_id, det.confidence, det.box, warning_class_id=det.class_id)
    return best


def match_target(
    previous: BeachDetection,
    detections: Iterable[BeachDetection],
    *,
    expected_shift: tuple[float, float] = (0.0, 0.0),
) -> BeachDetection | None:
    """Track from the last hit using its expected screen motion in 1280×720 px (+right, +down)."""
    if not is_patrol_target(previous.class_id):
        return None
    species = _species(previous.class_id)
    x1, y1, x2, y2 = previous.box
    base_radius = min(_MAX_RESIDUAL, max(64.0, x2 - x1, y2 - y1))
    references = [(previous, base_radius)]
    strong_radius = base_radius
    dx, dy = expected_shift
    motion = math.hypot(dx, dy)
    if math.isfinite(motion) and motion > 0:
        projection = min(motion, _MAX_PROJECTION)
        scale = projection / motion
        dx, dy = dx * scale, dy * scale
        projected = BeachDetection(
            previous.class_id, previous.confidence, (x1 + dx, y1 + dy, x2 + dx, y2 + dy),
        )
        delay_radius = max(base_radius / 2, base_radius - projection)
        gain_error = 0.25 * projection
        strong_radius = max(base_radius, gain_error)
        residual = min(_MAX_RESIDUAL, base_radius + gain_error)
        references = [(previous, delay_radius), (projected, residual)]

    best = None
    best_key = None
    same_species: list[BeachDetection] = []
    for current in detections:
        if _species(current.class_id) != species:
            continue
        same_species.append(current)
        for reference, radius in references:
            overlap = _iou(reference, current)
            shift = math.dist(reference.center, current.center)
            if overlap < _MIN_IOU and shift > radius:
                continue
            priority = 0
            if reference is not previous:
                priority = 1 if overlap >= _MIN_IOU or shift <= strong_radius else -1
            key = (priority, overlap if overlap >= _MIN_IOU else 0.0, -shift, current.confidence)
            if best_key is None or key > best_key:
                best, best_key = current, key

    if best is None and math.isfinite(motion) and motion >= 40.0 and same_species:
        prev_cx, prev_cy = previous.center
        proj_cx, proj_cy = prev_cx + dx, prev_cy + dy
        best_dist = math.inf
        for current in same_species:
            cx, cy = current.center
            if abs(dx) >= 40.0 and (cx - prev_cx) * dx < -60.0:
                continue
            if abs(cy - prev_cy) > 220.0:
                continue
            d_proj = math.hypot(cx - proj_cx, cy - proj_cy)
            if d_proj <= 460.0 and d_proj < best_dist:
                best_dist = d_proj
                best = current
    return best


def match_crab_after_turn(
    previous: BeachDetection, detections: Iterable[BeachDetection], shift: tuple[float, float],
) -> BeachDetection | None:
    """Bridge a crab/hermit label change only at an isolated, projected sighting after a turn."""
    if previous.class_id not in CRABS or abs(shift[0]) < 60.0:
        return None
    crabs = [d for d in detections if d.class_id in CRABS]
    if len(crabs) != 1 or crabs[0].class_id == previous.class_id or crabs[0].confidence < 0.45:
        return None
    x, y = previous.center
    px = x + max(-_MAX_PROJECTION, min(_MAX_PROJECTION, shift[0]))
    cx, cy = crabs[0].center
    if abs(cy - y - shift[1]) > 46.0 or abs(cx - px) > 72.0:
        return None
    return crabs[0]


def track_crab_patch(
    reference: Frame, frame: Frame, previous: BeachDetection, shift: tuple[float, float],
) -> BeachDetection | None:
    """Locate a single distinctive crab between full detections. Never chain patch matches."""
    if reference is frame or reference.shape != frame.shape or previous.class_id not in CRABS:
        return None
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = map(round, previous.box)
    w, h = x1 - x0, y1 - y0
    if not (18 <= w <= 112 and 14 <= h <= 96 and 0 <= x0 and x1 <= width and 80 <= y0 and y1 <= height):
        return None
    patch = reference[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 10.0:
        return None
    # Allow a delayed render anywhere between the old and projected box.
    dx = round(max(-_MAX_PROJECTION, min(_MAX_PROJECTION, shift[0])))
    dy = round(shift[1])
    left, right = max(0, x0 + min(0, dx) - 110), min(width, x1 + max(0, dx) + 110)
    top, bottom = max(80, y0 + min(0, dy) - 72), min(height, y1 + max(0, dy) + 72)
    region = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(region, gray, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    if score < 0.84:
        return None
    scores[max(0, v - h // 2):v + h // 2 + 1, max(0, u - w // 2):u + w // 2 + 1] = -1
    if float(scores.max()) > score - 0.10:
        return None
    x, y = left + u, top + v
    if abs(x - x0) < 2 and abs(y - y0) < 2 and abs(dx) > 45:
        return None
    if float(cv2.absdiff(patch, frame[y:y + h, x:x + w]).mean()) > 22.0:
        return None
    return BeachDetection(previous.class_id, previous.confidence, (x, y, x + w, y + h))


def reacquire_fast_target(
    previous: BeachDetection,
    detections: Iterable[BeachDetection],
    *,
    max_radius: float = 380.0,
) -> BeachDetection | None:
    """Re-lock a fast-scuttling same-species target that outran `match_target`'s tight gate."""
    if not is_patrol_target(previous.class_id):
        return None
    species = _species(previous.class_id)
    px, py = previous.center
    best: BeachDetection | None = None
    best_dist = math.inf
    for current in detections:
        if _species(current.class_id) != species:
            continue
        dist = math.hypot(current.center[0] - px, current.center[1] - py)
        if dist <= max_radius and dist < best_dist:
            best_dist = dist
            best = current
    return best


def desired_pitch_up(target: BeachDetection, max_up_dy: int) -> int:
    """Cumulative camera lift from a high view as the target gets closer."""
    distance = math.dist(target.center, PLAYER_SCREEN_CENTER)
    fraction = (_PITCH_START_DISTANCE - distance) / (_PITCH_START_DISTANCE - _CATCH_RADIUS)
    return round(max(0, max_up_dy) * min(1.0, max(0.0, fraction)))


def in_catch_zone(target: BeachDetection) -> bool:
    """Conservative near-feet fallback when no tongs prompt is visible."""
    return is_patrol_target(target.class_id) and math.dist(target.center, PLAYER_SCREEN_CENTER) <= _CATCH_RADIUS


class TargetKalman2D:
    """Camera-decoupled 2D crab trajectory model (position, velocity, EMA acceleration & intercept).

    Decouples camera yaw/pitch frames from true target velocity so camera projection residual NEVER
    poisons `(vx, vy)` to `±650 px/s`. Estimates clean constant-acceleration motion `(x, y, vx, vy, ax, ay)`
    on camera-steady frames and classifies motion regime (`paused` | `closing` | `escaping`).
    """

    def __init__(self, x: float = 640.0, y: float = 360.0) -> None:
        self.state = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([25.0, 25.0, 25000.0, 25000.0])
        self._acc = np.zeros(2, dtype=np.float64)
        self._last_dt = 0.06
        self._steady_hits = 0

    @property
    def pos(self) -> tuple[float, float]:
        return (float(self.state[0]), float(self.state[1]))

    @property
    def vel(self) -> tuple[float, float]:
        return (float(self.state[2]), float(self.state[3]))

    @property
    def acc(self) -> tuple[float, float]:
        return (float(self._acc[0]), float(self._acc[1]))

    def reset(self, x: float, y: float) -> None:
        self.state[:] = (float(x), float(y), 0.0, 0.0)
        self.cov = np.diag([25.0, 25.0, 25000.0, 25000.0])
        self._acc[:] = 0.0
        self._steady_hits = 0

    def predict(
        self,
        dt: float,
        *,
        cam_shift: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float]:
        dt_c = max(0.01, min(0.25, float(dt)))
        self._last_dt = dt_c
        cdx, cdy = float(cam_shift[0]), float(cam_shift[1])
        if math.isfinite(cdx) and math.isfinite(cdy) and (abs(cdx) > 0.1 or abs(cdy) > 0.1):
            self.state[0] += max(-460.0, min(460.0, cdx))
            self.state[1] += max(-240.0, min(240.0, cdy))
            if abs(cdx) >= 45.0 or abs(cdy) >= 20.0:
                self.state[2] *= 0.80
                self.state[3] *= 0.80
                self._acc *= 0.50
        F = np.array(
            [
                [1.0, 0.0, dt_c, 0.0],
                [0.0, 1.0, 0.0, dt_c],
                [0.0, 0.0, 0.97, 0.0],
                [0.0, 0.0, 0.0, 0.97],
            ],
            dtype=np.float64,
        )
        q_pos = 24.0 * dt_c
        q_vel = 9000.0 * dt_c
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        self.state = F @ self.state
        self.cov = F @ self.cov @ F.T + Q
        return self.pos

    def update(
        self,
        meas_x: float,
        meas_y: float,
        *,
        cam_moved: bool = False,
        cam_turn_deg: float = 0.0,
        cam_pitch_dy: int = 0,
    ) -> tuple[float, float]:
        mx, my = float(meas_x), float(meas_y)
        big_turn = cam_moved or abs(cam_turn_deg) >= 8.5 or abs(cam_pitch_dy) >= 50
        if big_turn:
            # Violent camera rotation/pitch has large projection residual:
            # re-anchor position cleanly WITHOUT spiking velocity `(vx, vy)`!
            self.state[0] = mx
            self.state[1] = my
            self.state[2] *= 0.88
            self.state[3] *= 0.88
            self._acc *= 0.60
            self.cov[0, 0] = 25.0
            self.cov[1, 1] = 25.0
            self.cov[0, 2] = self.cov[2, 0] = 0.0
            self.cov[1, 3] = self.cov[3, 1] = 0.0
            return self.pos

        prev_vx, prev_vy = float(self.state[2]), float(self.state[3])
        z = np.array([mx, my], dtype=np.float64)
        # On moderate smooth tracking turns (< 16°), inflate measurement variance R proportionally
        # so velocity keeps tracking true crab motion continuously instead of collapsing to 0!
        turn_r = 20.0 + (abs(cam_turn_deg) * 18.0) ** 2 + (abs(cam_pitch_dy) * 0.6) ** 2
        R = np.diag([turn_r, turn_r])
        y_res = z - self.state[:2]
        S = self.cov[:2, :2] + R
        K = self.cov[:, :2] @ np.linalg.inv(S)
        self.state = self.state + K @ y_res
        self.state[2] = float(max(-520.0, min(520.0, self.state[2])))
        self.state[3] = float(max(-420.0, min(420.0, self.state[3])))
        I_KH = np.eye(4, dtype=np.float64)
        I_KH[:, :2] -= K
        self.cov = I_KH @ self.cov
        self._steady_hits += 1
        if self._steady_hits >= 2 and abs(cam_turn_deg) < 6.0 and abs(cam_pitch_dy) < 20:
            dt = max(0.02, self._last_dt)
            inst_ax = max(-900.0, min(900.0, (float(self.state[2]) - prev_vx) / dt))
            inst_ay = max(-900.0, min(900.0, (float(self.state[3]) - prev_vy) / dt))
            self._acc[0] = 0.30 * inst_ax + 0.70 * self._acc[0]
            self._acc[1] = 0.30 * inst_ay + 0.70 * self._acc[1]
        return self.pos

    def lead_point(self, lead_s: float = 0.25) -> tuple[float, float]:
        """Return constant-acceleration Lead-Intercept aim point `lead_s` seconds ahead."""
        t = max(0.0, min(0.35, float(lead_s)))
        lx = float(self.state[2]) * t + 0.5 * float(self._acc[0]) * t * t
        ly = float(self.state[3]) * t + 0.5 * float(self._acc[1]) * t * t
        lx = max(-95.0, min(95.0, lx))
        ly = max(-55.0, min(55.0, ly))
        px = max(20.0, min(REFERENCE_SIZE[0] - 20.0, float(self.state[0]) + lx))
        py = max(20.0, min(REFERENCE_SIZE[1] - 20.0, float(self.state[1]) + ly))
        return (px, py)

    def motion_state(self) -> tuple[float, float, str]:
        """Return `(speed_px_s, closing_vy_px_s, regime)` where regime is 'paused' | 'closing' | 'escaping'."""
        vx, vy = float(self.state[2]), float(self.state[3])
        speed = math.hypot(vx, vy)
        if speed < 42.0:
            return (speed, vy, "paused")
        if vy >= 20.0 and abs(vx) <= 180.0:
            return (speed, vy, "closing")
        return (speed, vy, "escaping")


def is_clamp_sweet_spot(
    target_xy: tuple[float, float],
    pred_clamp_xy: tuple[float, float],
    *,
    feet_y: float,
    vel_xy: tuple[float, float],
    prompt_streak: int,
    vertical_scale: float = 1.0,
    body_aligned: bool = True,
    body_aim_x: float = PLAYER_SCREEN_CENTER[0],
) -> bool:
    """Decide whether to fire the tongs clamp NOW vs align/close 1–2 extra frames onto the crab.

    The yellow tongs icon triggers in a 360° radius, while the actual tongs hitbox is a narrow forward
    cone along the character's facing direction (`body_aim_x`, shifted ±80px when holding W+A / W+D).
    - Fires immediately if `prompt_streak >= 3` (~0.18s max wait so the prompt never expires!), OR
    - Body is aligned (`body_aligned=True`) AND target is paused/slow (`speed < 45 px/s`) inside
      the character's frontal cone (`|x - body_aim_x| <= 80`, `ahead <= 215`), OR
    - Body is aligned (`body_aligned=True`) AND predicted `0.22s` impact point sits squarely inside
      the tongs capture pocket (`|pred_x - body_aim_x| <= 78` and `-20 <= pred_ahead <= 135`).
    """
    if prompt_streak >= 3:
        return True
    if not body_aligned:
        return False
    speed = math.hypot(float(vel_xy[0]), float(vel_xy[1]))
    scale = max(0.5, float(vertical_scale))
    raw_dx = abs(float(target_xy[0]) - float(body_aim_x))
    raw_ahead = (float(feet_y) - float(target_xy[1])) / scale
    if speed < 45.0:
        return raw_dx <= 80.0 and raw_ahead <= 215.0
    pred_dx = abs(float(pred_clamp_xy[0]) - float(body_aim_x))
    pred_ahead = (float(feet_y) - float(pred_clamp_xy[1])) / scale
    return pred_dx <= 78.0 and -20.0 <= pred_ahead <= 135.0


def quantize_wasd_8way(ground_bearing_deg: float) -> tuple[str, ...]:
    """Map continuous ground-plane bearing (-180..+180 deg, 0=ahead, +90=right) to exact 8-way WASD keys.

    - `|θ| <= 22.5°`            -> `("forward",)`             (W, 0°)
    - `22.5° < θ <= 67.5°`      -> `("forward", "right")`     (W+D, +45°)
    - `67.5° < θ <= 112.5°`     -> `("right",)`               (D, +90°)
    - `112.5° < θ <= 157.5°`    -> `("backward", "right")`    (S+D, +135°)
    - `|θ| > 157.5°`            -> `("backward",)`            (S, 180°)
    - Symmetric negative angles -> `W+A` (-45°), `A` (-90°), `S+A` (-135°).
    """
    deg = ((float(ground_bearing_deg) + 180.0) % 360.0) - 180.0
    if -22.5 <= deg <= 22.5:
        return ("forward",)
    if 22.5 < deg <= 67.5:
        return ("forward", "right")
    if 67.5 < deg <= 112.5:
        return ("right",)
    if 112.5 < deg <= 157.5:
        return ("backward", "right")
    if -67.5 <= deg < -22.5:
        return ("forward", "left")
    if -112.5 <= deg < -67.5:
        return ("left",)
    if -157.5 <= deg < -112.5:
        return ("backward", "left")
    return ("backward",)


@dataclass
class ChaseHeading:
    """Remember the approach line independently of temporary look-around turns and side steps."""

    keys: tuple[str, ...] = ("forward",)
    sweep_dx: int = 0
    sidestepped: bool = False

    def remember(self, keys: tuple[str, ...]) -> None:
        self.keys = keys
        self.sweep_dx = 0
        self.sidestepped = False

    def relative_bearing(self, scale: float) -> float:
        x = int("right" in self.keys) - int("left" in self.keys)
        y = int("forward" in self.keys) - int("backward" in self.keys)
        return math.degrees(math.atan2(x, y)) - self.sweep_dx / scale

    def realign(self, scale: float) -> tuple[int, tuple[str, ...]]:
        # WASD handles whole 45-degree sectors. Correct only the sub-sector error
        # with the camera, without reversing unrelated steering or patrol turns.
        bearing = self.relative_bearing(scale)
        correction = round((bearing - 45.0 * round(bearing / 45.0)) * scale)
        return correction, quantize_wasd_8way(bearing - correction / scale)


@dataclass(frozen=True)
class ChaseSteering:
    """Synchronized camera yaw + 8-directional WASD ground movement decision."""

    angle_deg: float
    ahead_px: float
    radial_px: float
    in_arrival: bool
    strafe_dir: str | None
    ground_bearing_deg: float = 0.0
    move_keys: tuple[str, ...] = ("forward",)


def compute_chase_steering(
    aim_xy: tuple[float, float],
    target_xy: tuple[float, float],
    *,
    feet_y: float,
    chase_dy: int,
    max_dy: int = 540,
    vertical_scale: float = 1.0,
    escape_dir: float = 0.0,
    last_angle: float = 0.0,
) -> ChaseSteering:
    """Aim the camera at the measured box. Only footwork uses the intercept point."""
    ax, ay = float(aim_xy[0]), float(aim_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    err_x = ax - PLAYER_SCREEN_CENTER[0]
    raw_err_x = tx - PLAYER_SCREEN_CENTER[0]
    ahead = (feet_y - ay) / max(0.5, float(vertical_scale))
    raw_ahead = (feet_y - ty) / max(0.5, float(vertical_scale))
    radial = math.hypot(raw_err_x, raw_ahead)

    topdown = max(0.0, min(1.0, float(chase_dy) / max(1.0, float(max_dy))))

    cam_angle = math.degrees(math.atan2(raw_err_x, 760.0))
    if raw_ahead < 180.0 and abs(raw_err_x) > 85.0:
        ground_angle = math.degrees(math.atan2(raw_err_x, max(95.0, raw_ahead * 1.45)))
        oblique_angle = 0.55 * ground_angle + 0.45 * cam_angle
    else:
        oblique_angle = cam_angle

    polar_angle = math.degrees(math.atan2(raw_err_x, max(95.0, raw_ahead * 1.15)))
    radial_damp = min(1.0, max(0.35, radial / 155.0))
    topdown_angle = polar_angle * (0.62 * radial_damp)

    angle = (1.0 - topdown) * oblique_angle + topdown * topdown_angle

    if raw_ahead < -18.0:
        turn_side = raw_err_x if abs(raw_err_x) >= 24.0 else (escape_dir or last_angle or 1.0)
        angle = math.copysign(38.0 if topdown < 0.6 else 28.0, turn_side)

    # True 360° ground-plane bearing for synchronized 8-way WASD (`W` / `W+D` / `D` / `S+D` / `S` / ...):
    # compensates oblique depth foreshortening (`1.45` oblique -> `1.0` top-down) so movement aligns with camera!
    y_foreshorten = 1.45 - 0.45 * topdown
    ground_bearing = math.degrees(math.atan2(err_x, ahead * y_foreshorten))
    move_keys = quantize_wasd_8way(ground_bearing)

    in_arrival = radial <= 155.0 and raw_ahead <= 135.0
    strafe_dir: str | None = None
    if in_arrival and -20.0 <= raw_ahead <= 135.0 and 38.0 <= abs(raw_err_x) <= 165.0:
        strafe_dir = "right" if raw_err_x > 0.0 else "left"

    return ChaseSteering(
        angle_deg=float(angle),
        ahead_px=float(raw_ahead),
        radial_px=float(radial),
        in_arrival=in_arrival,
        strafe_dir=strafe_dir,
        ground_bearing_deg=float(ground_bearing),
        move_keys=move_keys,
    )
