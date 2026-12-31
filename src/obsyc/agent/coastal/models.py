"""Coastal fishing models."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, overload

import cv2

from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import clamp_hs
from obsyc.agent.passive_poll import poll_passive_frame

if TYPE_CHECKING:
    from obsyc.agent.protocols import RuntimeProtocol


COAST_RED_LINE_ROI = (80, 100, 1120, 480)
PLAYER_SCREEN_CENTER = (640.0, 420.0)


@overload
def coastal_reference_frame(frame: Frame, horizontal_scale: float = 1.0) -> Frame: ...


@overload
def coastal_reference_frame(frame: None, horizontal_scale: float = 1.0) -> None: ...


def coastal_reference_frame(frame: Frame | None, horizontal_scale: float = 1.0) -> Frame | None:
    """Map a normalized capture to the centred 16:9 reference view used by coastal vision.

    On 21:9 the game renders a wider horizontal FOV while keeping the vertical FOV, so
    `normalize()` squeezes the full width into 1280 px. The central 16:9 band has the same
    vertical FOV and pixel scale as a native 16:9 capture; cropping that band and stretching
    it back to the normalized size gives the exact 16:9 reference view. Every calibrated
    ROI, template, AI model input and pixel threshold in coastal patrol then behaves
    identically to 16:9. Returns the input unchanged on 16:9 / 16:10 captures.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return frame
    if getattr(frame, "ndim", 0) not in (2, 3):
        return frame
    hs = clamp_hs(horizontal_scale)
    if hs >= 0.999:
        return frame
    h, w = frame.shape[:2]
    band_w = w * hs
    left = (w - band_w) * 0.5
    x0 = max(0, int(round(left)))
    x1 = min(w, int(round(left + band_w)))
    if x1 - x0 < 2:
        return frame
    interp = cv2.INTER_NEAREST if frame.ndim == 2 else cv2.INTER_LINEAR
    return cv2.resize(frame[:, x0:x1], (w, h), interpolation=interp)


@dataclass(frozen=True)
class CoastlineState:
    ocean_ratio: float
    ahead_x: float | None
    side_x: float | None
    steer_err_x: float | None  # >0: steer right, <0: steer left
    has_ahead_coast: bool
    front_ocean_ratio: float = 0.0  # deep-ocean fraction directly ahead (top-center band)
    inland_ocean_ratio: float = 0.0  # deep-ocean fraction on the inland half opposite the active ocean side


@dataclass(frozen=True)
class Contour2DPlan:
    """2D 距离场等高线纯追踪规划结果（以俯视画面角色脚下为原点）。"""

    bearing_deg: float  # [-180, +180]: >0 右转, <0 左转
    preview_bearing_deg: float  # 远处 280px 前瞻弯道偏角（用于提前降速/控奔跑）
    dist_to_lane_px: float  # 角色到等高线巡逻轨的最近欧氏距离（像素）
    player_ocean_dist_px: float  # 角色到最近深海/木码头边界的欧氏距离（像素）


@dataclass(frozen=True)
class FishShadow:
    cx: float
    cy: float
    area_px: int
    peak_contrast: float
    box: tuple[int, int, int, int]
    dist_to_player: float
    is_gold: bool = False
    source: str = "primary"
    # Steering metadata only. Never change the detector center, hit verification,
    # fish velocity or calibration samples to the displaced aiming point.
    bank_offset: tuple[int, int] | None = None
    lead_water: Frame | None = field(default=None, compare=False, repr=False)


ADAPTIVE_FISH_BRANCHES: tuple[str, ...] = (
    "primary",
    "day_neutral",
    "gold",
    "dusk_chroma",
    "night_rim",
    "ai_fish",
    "ai_gold",
)


FISH_TARGET_QUALITIES = ("all", "gold_priority", "gold_only")
RECAST_SEARCH_RADIUS_PX = 260.0
COASTAL_FISH_MAX_Y = 665


def normalize_fish_target_quality(raw: object) -> str:
    """Normalize fish quality policy to `"all" | "gold_priority" | "gold_only"`."""
    val = str(raw or "all").strip().lower()
    return val if val in FISH_TARGET_QUALITIES else "all"


def select_fish_shadows(
    fishes: list[FishShadow],
    target_quality: str = "all",
) -> list[FishShadow]:
    """Filter and prioritize detected fish shadows according to `target_quality`.

    - `"all"`: keep original distance/size ranking.
    - `"gold_priority"`: place gold-rimmed high-quality fish shadows ahead of ordinary
      ones while preserving relative ordering within each tier.
    - `"gold_only"`: keep only gold-rimmed high-quality fish shadows.
    """
    policy = normalize_fish_target_quality(target_quality)
    if not fishes or policy == "all":
        return list(fishes)
    if policy == "gold_only":
        return [f for f in fishes if f.is_gold]
    gold = [f for f in fishes if f.is_gold]
    normal = [f for f in fishes if not f.is_gold]
    return gold + normal


def match_fish_shadow(
    fishes: Iterable[FishShadow],
    xy: tuple[float, float],
    *,
    max_distance: float,
    is_gold: bool | None = None,
) -> FishShadow | None:
    """Find the closest compatible shadow within the expected screen displacement."""
    best = None
    best_distance = max_distance
    for fish in fishes:
        if is_gold is not None and fish.is_gold != is_gold:
            continue
        distance = math.hypot(fish.cx - xy[0], fish.cy - xy[1])
        if distance <= max_distance and (best is None or distance < best_distance):
            best, best_distance = fish, distance
    return best


@dataclass
class RouteRecast:
    """Track a cancelled target while normal route steering continues, without issuing input."""

    target: FishShadow
    start_walk: float
    started_at: float
    start_distance: float = field(init=False)
    ready: bool = False

    def __post_init__(self) -> None:
        self.start_distance = self.target.dist_to_player

    def expired(self, walk: float, now: float) -> bool:
        # The wall-clock bound also covers pivots or a blocked patrol with no walking.
        return walk - self.start_walk >= 1.6 or now - self.started_at >= 4.0

    def observe(self, fishes: Iterable[FishShadow], walk: float) -> FishShadow | None:
        # Track across frames including turns. A missed detection does not end the retry.
        fish = match_fish_shadow(
            fishes, (self.target.cx, self.target.cy), max_distance=145.0, is_gold=self.target.is_gold,
        )
        if fish is None:
            return None
        self.target = fish
        # Compare distances in the patrol view, never against coordinates from the cast camera.
        self.ready = walk - self.start_walk >= 0.10 and self.start_distance - fish.dist_to_player >= 15.0
        return fish if self.ready else None


def reacquire_nearby_fish(
    runtime: RuntimeProtocol,
    target: FishShadow,
    detect_candidates: Callable[[Frame], Iterable[FishShadow]],
    *,
    first_frame: Frame | None = None,
    search_radius_px: float = 145.0,
) -> tuple[FishShadow, Frame] | None:
    """Look for the previous fish in fresh frames from the same spot."""
    for attempt in range(3):
        if attempt:
            runtime.sleep(0.15)
        if runtime.stopped:
            return None
        frame = first_frame if attempt == 0 and first_frame is not None else runtime.capture()
        poll_passive_frame(runtime, frame)
        nearest = match_fish_shadow(
            detect_candidates(frame), (target.cx, target.cy),
            max_distance=search_radius_px, is_gold=target.is_gold,
        )
        if nearest is not None:
            return nearest, frame
    return None


@dataclass(frozen=True)
class CastReticle:
    state: str  # "hit" | "miss" | "red"
    cx: int
    cy: int
    score: float
    coverage: float
    transitions: int
    inner_bright: int


@dataclass(frozen=True)
class AimResult:
    status: str  # "hit_cast" | "fallback_cast" | "cancelled" | "stamina" | "stopped"
    frame: Frame | None
    drop_xy: tuple[int, int] | None = None
    cancel_reason: str | None = None  # e.g. "on_target_miss", "out_of_range", "no_reticle", "target_lost"
    target_source: str | None = None
    rejected_sources: tuple[str, ...] = ()
    aim_frame: Frame | None = None
    ring_diag: tuple[float, int, int] | None = None
    miss_frame: Frame | None = None
    miss_xy: tuple[int, int] | None = None
    red_frame: Frame | None = None
    red_xy: tuple[int, int] | None = None
    target_box: tuple[int, int, int, int] | None = None
    target_conf: float | None = None
    target_is_gold: bool = False
    #: perf_counter timestamp at the mouse release that actually cast this line (None for cancels).
    released_at: float | None = None
