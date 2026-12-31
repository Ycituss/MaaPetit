"""H-shaped 4-spot Galactic Bazaar bridge patrol auto-fishing for 《星布谷地》(Petit Planet).

Uses true 3-DOF metric visual localization (`BazaarBridgeLocalizer`: Bird's-Eye IPM +
CLAHE-SIFT + RANSAC rigid pose `(x, y, yaw_deg)` in unified bridge world coordinates)
to drive clean closed-loop waypoint navigation around the arched canal bridge:

Unified Bridge World Coordinates (Bird's-Eye ground units, ~70 px per meter):
- Origin `(0, 0)`: geometric center of the arched bridge deck.
- `+X`: East, `-X`: West; `+Y`: North (toward Wild Coffee), `-Y`: South (toward UNO plaza).
- `yaw_deg` in `[-180, 180]`: `0` = facing North, `+-180` = facing South.

H-Shaped 4-Spot Waypoint Loop:
- South Bank (`yaw = 0 deg`):
  SW Spot `(-255, -210)` <-> approach lane `y = -295` <-> SE Spot `(+225, -195)` (approach `x = +175`)
  -> South Entrance `(0, -300)` -> cross bridge -> North Exit `(0, +295)` -> pure in-place 180 deg turn
- North Bank (`yaw = 180 deg`):
  NE Spot `(+275, +235)` <-> approach lane `y = +295` <-> NW Spot `(-275, +225)`
  -> North Entrance `(0, +300)` -> cross bridge -> South Exit `(0, -295)` -> pure in-place 180 deg turn

Fishing & Safety:
- Narrow-canal 3D fish detector (`detect_bazaar_canal_fish`) calibrated to the near-half
  elliptical cast arc (`bazaar_cast_ellipse_ratio`) with closed-loop reticle aiming
  (`aim_and_cast_reticle`), real-time floating bobber escape retract (`detect_bazaar_bobber`),
  red-line reel guard, auto-equip rod (`Tab`), zero-hunger auto-eat (`Z`), and bag-full stop.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from typing import NotRequired, TypedDict, assert_never

from obsyc.custom_action import CustomAction

from obsyc.agent.img_types import Frame
from obsyc.agent import video_annotations
from obsyc.agent.bazaar_fishing_vision import (
    BAZAAR_RED_LINE_ROI,
    BazaarBridgeLocalizer,
    BazaarOtherCastCache,
    BazaarOtherCastHit,
    BazaarPose,
    analyze_bazaar_bridge,
    bazaar_cast_ellipse_ratio,
    bazaar_scene_motion,
    build_bazaar_other_cast_cache,
    detect_bazaar_bobber,
    detect_bazaar_canal_fish,
    detect_bazaar_other_player_cast,
    segment_bazaar_canal,
    world_delta_to_camera,
    wrap_angle_deg,
)
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.coastal_samples import CoastalSampleCollector, submit_aim_samples
from obsyc.agent.coastal_vision import (
    CastReticle,
    CoastalVision,
    FishShadow,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    RECAST_SEARCH_RADIUS_PX,
    reacquire_nearby_fish,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import DisplayProfile
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.fishing_shared import (
    CastCaught,
    CastDurationReached,
    CastEscaped,
    CastMiss,
    CastNetworkFailed,
    CastNetworkRecovered,
    CastReelOutcome,
    CastReelPolicy,
    CastStamina,
    CastStopped,
    FallbackEatBlocked,
    FallbackEatStopped,
    FallbackEatUnconfirmed,
    FishingModeConfig,
    StaminaExhausted,
    check_network_guard,
    ensure_stamina,
    fishing_summary_ending,
    finish_cast_and_reel,
    pitch_to_top_down,
    try_fallback_eat,
)
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.fishing_stop import format_stop_reason_tag
from obsyc.agent.fishing_vision import (
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    CENTER_TOAST_ROI,
    FishingVision,
    dismiss_fishing_blocking_popup,
    has_fishing_blocking_popup_cue,
    ensure_fishing_rod_equipped,
    format_harvest_summary,
)
from obsyc.agent.stamina import EatMetrics, FoodVision, dismiss_overeat_confirm
from obsyc.agent.game_keys import Binding
from obsyc.agent.navigation.beacon_nav import VK_LSHIFT, _is_sprinting
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.protocols import (
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.client_events import FishingCatchWatch
from obsyc.agent.task_control import active_clock, task_time


_MAX_CATCHES_PER_SPOT = 8
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)

class _SpotPlan(TypedDict):
    label: str
    side: str
    x: float
    y: float
    approach_x: NotRequired[float]


class _BankPlan(TypedDict):
    bank: str
    yaw: float
    approach_y: float
    entrance: tuple[float, float]
    cross_exit: tuple[float, float]
    opposite_yaw: float
    spots: tuple[_SpotPlan, ...]


# Canonical metric waypoints for the symmetric H-shaped 4-spot loop around the bridge.
_BANK_PLANS: tuple[_BankPlan, ...] = (
    {
        "bank": "南岸",
        "yaw": 0.0,
        "approach_y": -295.0,
        "entrance": (0.0, -300.0),
        "cross_exit": (0.0, 290.0),
        "opposite_yaw": 180.0,
        "spots": (
            {"label": "南岸西角", "side": "left", "x": -255.0, "y": -210.0},
            {"label": "南岸东角", "side": "right", "x": 225.0, "y": -195.0, "approach_x": 175.0},
        ),
    },
    {
        "bank": "北岸",
        "yaw": 180.0,
        "approach_y": 295.0,
        "entrance": (0.0, 300.0),
        "cross_exit": (0.0, -290.0),
        "opposite_yaw": 0.0,
        "spots": (
            {"label": "北岸东角", "side": "left", "x": 275.0, "y": 235.0},
            {"label": "北岸西角", "side": "right", "x": -275.0, "y": 225.0},
        ),
    },
)


class _Unset:
    pass


_UNSET = _Unset()


@dataclass(frozen=True)
class SpotDone:
    catches: int
    casts: int
    eats: int


@dataclass(frozen=True)
class SpotAvoided:
    catches: int
    casts: int
    eats: int


@dataclass(frozen=True)
class SpotStop:
    catches: int
    casts: int
    eats: int
    stop_reason: str = ""


@dataclass(frozen=True)
class SpotStopped:
    catches: int
    casts: int
    eats: int


@dataclass(frozen=True)
class SpotNetworkRecovered:
    catches: int
    casts: int
    eats: int


@dataclass(frozen=True)
class SpotNetworkFailed:
    catches: int
    casts: int
    eats: int
    message: str


SpotOutcome = (
    SpotDone
    | SpotAvoided
    | SpotStop
    | SpotStopped
    | SpotNetworkRecovered
    | SpotNetworkFailed
)


@dataclass(frozen=True)
class _AimCancelled:
    pass


@dataclass(frozen=True)
class _CastTargetLost:
    pass


@dataclass
class _SpotCounters:
    catches: int = 0
    casts: int = 0
    eats: int = 0

    def add_eats(self, count: int) -> None:
        self.eats += count

    def add_cast(self) -> None:
        self.casts += 1

    def add_catch(self) -> None:
        self.catches += 1

    def done(self) -> SpotDone:
        return SpotDone(self.catches, self.casts, self.eats)

    def avoided(self) -> SpotAvoided:
        return SpotAvoided(self.catches, self.casts, self.eats)

    def stop(self, reason: str = "") -> SpotStop:
        return SpotStop(self.catches, self.casts, self.eats, reason)

    def stopped(self) -> SpotStopped:
        return SpotStopped(self.catches, self.casts, self.eats)

    def network_recovered(self) -> SpotNetworkRecovered:
        return SpotNetworkRecovered(self.catches, self.casts, self.eats)

    def network_failed(self, message: str) -> SpotNetworkFailed:
        return SpotNetworkFailed(self.catches, self.casts, self.eats, message=message)


_BAZAAR_MODE_CONFIG = FishingModeConfig(
    mode_label="街市绕桥钓鱼",
    pitch_steps=7,
    pitch_dy=200,
    pitch_settle_s=0.10,
)

_BAZAAR_CAST_REEL_POLICY = CastReelPolicy(
    unconfirmed_cast_log_fmt="第 {cast_idx} 次抛竿未确认入水，继续巡逻。",
    escaped_retract_log_fmt="第 {cast_idx} 竿浮漂附近鱼影已游走，提前收竿重寻。",
    incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}），继续扫描。",
    red_line_bounds=BAZAAR_RED_LINE_ROI,
)



@agent_action("obsyc.bazaar_bridge_fishing")
class BazaarBridgeFishingAction(CustomAction):
    """Autonomous 3-DOF world-pose H-shaped fishing patrol around the Galactic Bazaar bridge."""

    def _hold_key_timed(
        self,
        adapter: ForegroundInput,
        binding_name: str,
        seconds: float,
    ) -> None:
        if seconds <= 0.0:
            return
        adapter.check()
        b = adapter.bindings.get(binding_name)
        adapter._down(b)
        try:
            adapter.wait(seconds, restore=False)
        finally:
            adapter._up(b)

    def _set_sprint(
        self,
        adapter: ForegroundInput,
        frame: Frame,
        now_t: float,
        last_sprint_tap: float,
        *,
        want_sprint: bool,
        vertical_scale: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> float:
        """Toggle LShift sprint on or off to match `want_sprint` using the bottom-right glow."""
        if (now_t - last_sprint_tap) < 1.1:
            return last_sprint_tap
        if _is_sprinting(
            frame, vertical_scale=vertical_scale, horizontal_scale=horizontal_scale
        ) == want_sprint:
            return last_sprint_tap
        adapter.check()
        adapter._down(_LSHIFT_BINDING)
        try:
            adapter.wait(0.04, restore=False)
        finally:
            adapter._up(_LSHIFT_BINDING)
        return now_t

    def _estimate_pose(
        self,
        runtime: Runtime,
        localizer: BazaarBridgeLocalizer,
        hint_xy: tuple[float, float] | None,
    ) -> tuple[BazaarPose | None, Frame]:
        img = runtime.capture()
        pose = localizer.estimate_pose(img, hint_xy=hint_xy)
        return (pose, img)

    def _acquire_initial_pose(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
    ) -> BazaarPose | None:
        """Localize the player in unified bridge world coordinates, sweeping up to 360 deg if needed."""
        pose, _ = self._estimate_pose(runtime, localizer, None)
        if pose is not None:
            return pose
        for _ in range(20):
            if runtime.stopped:
                return None
            adapter.check()
            _nav_ctrl.relative_camera(runtime.controller, 190, 0)
            runtime.sleep(0.09)
            pose, _ = self._estimate_pose(runtime, localizer, None)
            if pose is not None:
                pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=3, dy_step=180)
                pose2, _ = self._estimate_pose(runtime, localizer, (pose.x, pose.y))
                return pose2 or pose
        return None

    def _rotate_to_world_yaw(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        target_yaw_deg: float,
        hint_xy: tuple[float, float],
        *,
        tol_deg: float = 5.0,
        max_steps: int = 34,
    ) -> BazaarPose | None:
        """Pure in-place closed-loop camera rotation to `target_yaw_deg` (NEVER presses W/A/S/D).

        Directly measures exact world yaw from the Bird's-Eye bridge atlas so a 180-deg turn
        never stops early at 90/140 deg and never steps forward mid-rotation.

        All `relative_camera()` calls below pass `humanize=False`: this loop already paces and
        converges its own corrections each tick, and stacking humanized sub-stepping on top
        would slow convergence toward `target_yaw_deg`.
        """
        adapter.release()
        last_xy = hint_xy
        turn_sign = 1
        blind_ticks = 0
        squish_recovered = False
        last_pose: BazaarPose | None = None

        for _ in range(max_steps):
            if runtime.stopped:
                return None
            adapter.check()
            pose, frame = self._estimate_pose(runtime, localizer, last_xy)
            if pose is not None:
                last_pose = pose
                last_xy = (pose.x, pose.y)
                blind_ticks = 0
                err_deg = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(err_deg) <= tol_deg:
                    pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=2, dy_step=160)
                    final_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
                    return final_pose or pose
                # Choose shortest turn direction; when nearly 180 deg away, consistently turn CW (+1).
                if abs(err_deg) >= 165.0:
                    turn_sign = 1
                    dx = 240
                else:
                    turn_sign = 1 if err_deg >= 0.0 else -1
                    dx = int(max(-240, min(240, round(err_deg * 8.2))))
                    if abs(dx) < 18:
                        dx = 18 * turn_sign
                _nav_ctrl.relative_camera(runtime.controller, dx, 0, humanize=False)
                runtime.sleep(0.065 if abs(err_deg) > 25.0 else 0.10)
            else:
                blind_ticks += 1
                # If a building behind the player pushed the camera completely into the character's
                # head (zero bridge/water visible below y=85, only purple rail peeking at top edge),
                # take one short forward step toward the rail to restore normal camera distance.
                if not squish_recovered and blind_ticks >= 3:
                    st = analyze_bazaar_bridge(frame)
                    if (
                        not st.bridge_visible
                        and st.water_left_ratio < 0.03
                        and st.water_right_ratio < 0.03
                        and st.top_edge_bridge_px >= 2500
                    ):
                        squish_recovered = True
                        self._hold_key_timed(adapter, "forward", 0.50)
                        pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=3, dy_step=180)
                        continue
                _nav_ctrl.relative_camera(runtime.controller, turn_sign * 175, 0, humanize=False)
                runtime.sleep(0.065)

        pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=2, dy_step=160)
        final_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
        return final_pose or last_pose

    def _move_to_world_xy(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        target_x: float,
        target_y: float,
        target_yaw_deg: float,
        hint_xy: tuple[float, float],
        *,
        tol_x: float,
        tol_y: float,
        allow_sprint: bool = True,
        stop_on_bridge_exit: bool = False,
        max_seconds: float = 8.0,
    ) -> BazaarPose | None:
        """Closed-loop 2D metric waypoint navigation `(x, y) -> (target_x, target_y)` with yaw hold.

        Projects world displacement `(dx_w, dy_w)` into exact camera `(right, forward)` axes via
        measured `pose.yaw_deg`, continuously keeps camera yaw aligned to `target_yaw_deg`, and
        uses two-speed LShift sprint (sprint > 165 px, walk <= 145 px) for zero-overshoot arrival.

        The yaw-hold `relative_camera()` call passes `humanize=False`: it is a damped per-tick
        correction already paced by `last_yaw_at`, not a one-off turn.
        """
        adapter.release()
        last_xy = hint_xy
        start = task_time.monotonic()
        last_yaw_at = start
        last_sprint_tap = 0.0
        lost_ticks = 0
        held_x: str | None = None  # "left" | "right" | None
        held_y: str | None = None  # "forward" | "backward" | None
        last_prog_xy: tuple[float, float] | None = None
        last_prog_at = start
        dodges = 0
        last_pose: BazaarPose | None = None

        def _release_move_keys() -> None:
            nonlocal held_x, held_y
            if held_x is not None:
                adapter._up(adapter.bindings.get(held_x))
                held_x = None
            if held_y is not None:
                adapter._up(adapter.bindings.get(held_y))
                held_y = None

        try:
            while (task_time.monotonic() - start) < max_seconds and not runtime.stopped:
                adapter.check()
                pose, frame = self._estimate_pose(runtime, localizer, last_xy)
                now_m = task_time.monotonic()

                if pose is None:
                    lost_ticks += 1
                    # On the South-exit leg (facing South away from the bridge where the open
                    # South plaza ahead has no bridge mosaic), if we already crossed the bridge
                    # midpoint and the bridge/water just left the upper viewport, treat the exit
                    # stair landing as reached and hand off cleanly to the 180-deg turn!
                    if (
                        stop_on_bridge_exit
                        and last_pose is not None
                        and (
                            (target_y > 0.0 and last_pose.y > 40.0)
                            or (target_y < 0.0 and last_pose.y < -40.0)
                        )
                    ):
                        st_ex = analyze_bazaar_bridge(frame)
                        if (
                            not st_ex.bridge_visible
                            and st_ex.water_left_ratio < 0.04
                            and st_ex.water_right_ratio < 0.04
                        ):
                            _release_move_keys()
                            if _is_sprinting(
                                frame,
                                vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                                horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                            ):
                                self._set_sprint(
                                    adapter,
                                    frame,
                                    now_m,
                                    0.0,
                                    want_sprint=False,
                                    vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                                    horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                                )
                            return BazaarPose(
                                x=last_pose.x,
                                y=target_y,
                                yaw_deg=last_pose.yaw_deg,
                                inliers=last_pose.inliers,
                                keyframe="bridge_exit_handoff",
                            )
                    if lost_ticks == 2:
                        _release_move_keys()
                    if lost_ticks >= 7:
                        break
                    runtime.sleep(0.06)
                    continue

                lost_ticks = 0
                last_pose = pose
                last_xy = (pose.x, pose.y)

                dx_w = target_x - pose.x
                dy_w = target_y - pose.y
                dist = math.hypot(dx_w, dy_w)

                if abs(dx_w) <= tol_x and abs(dy_w) <= tol_y:
                    _release_move_keys()
                    if _is_sprinting(
                        frame,
                        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                        horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                    ):
                        self._set_sprint(
                            adapter,
                            frame,
                            now_m,
                            0.0,
                            want_sprint=False,
                            vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                            horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                        )
                    return pose

                # Track metric progress for obstacle/NPC dodge.
                if last_prog_xy is None or math.hypot(
                    pose.x - last_prog_xy[0], pose.y - last_prog_xy[1]
                ) >= 18.0:
                    last_prog_xy = (pose.x, pose.y)
                    last_prog_at = now_m
                elif (now_m - last_prog_at) >= 0.85 and (held_x is not None or held_y is not None):
                    _release_move_keys()
                    dodges += 1
                    if dodges > 2:
                        break
                    # Step briefly away from canal curb/railing or sidestep an NPC.
                    self._hold_key_timed(adapter, "backward", 0.32)
                    last_prog_xy = None
                    last_prog_at = task_time.monotonic()
                    continue

                # Continuous damped yaw hold using exact measured world yaw error.
                yaw_err = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(yaw_err) > 6.0 and (now_m - last_yaw_at) >= 0.22:
                    yaw_dx = int(max(-140, min(140, round(yaw_err * 6.5))))
                    if abs(yaw_dx) >= 16:
                        _nav_ctrl.relative_camera(runtime.controller, yaw_dx, 0, humanize=False)
                        last_yaw_at = now_m

                # Project world delta into current camera (right, forward) axes.
                move_right, move_fwd = world_delta_to_camera(dx_w, dy_w, pose.yaw_deg)
                deadband = 24.0 if dist > 90.0 else 16.0
                want_x = "right" if move_right > deadband else ("left" if move_right < -deadband else None)
                want_y = "forward" if move_fwd > deadband else ("backward" if move_fwd < -deadband else None)

                if want_x != held_x:
                    if held_x is not None:
                        adapter._up(adapter.bindings.get(held_x))
                    held_x = want_x
                    if held_x is not None:
                        adapter._down(adapter.bindings.get(held_x))
                if want_y != held_y:
                    if held_y is not None:
                        adapter._up(adapter.bindings.get(held_y))
                    held_y = want_y
                    if held_y is not None:
                        adapter._down(adapter.bindings.get(held_y))

                # Two-speed LShift sprint control: sprint far (>165), walk near (<=145).
                if allow_sprint and (now_m - start) >= 0.12 and (held_x is not None or held_y is not None):
                    if dist > 165.0:
                        last_sprint_tap = self._set_sprint(
                            adapter,
                            frame,
                            now_m,
                            last_sprint_tap,
                            want_sprint=True,
                            vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                            horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                        )
                    elif dist <= 145.0:
                        last_sprint_tap = self._set_sprint(
                            adapter,
                            frame,
                            now_m,
                            last_sprint_tap,
                            want_sprint=False,
                            vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                            horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                        )

                runtime.sleep(0.04 if dist <= 150.0 else 0.06)
        finally:
            _release_move_keys()

        runtime.sleep(0.06)
        end_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
        return end_pose or last_pose

    def _approach_curb(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        target_curb_y: float = 372.0,
        max_seconds: float = 1.25,
    ) -> None:
        """Walk gently flush up to the white stone curb so the character squares up facing the canal."""
        adapter.release()
        fwd_b = adapter.bindings.get("forward")
        start = task_time.monotonic()
        prev_frame = runtime.capture()
        st = analyze_bazaar_bridge(prev_frame)
        if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
            self._hold_key_timed(adapter, "forward", 0.14)
            runtime.sleep(0.08)
            return

        stall_ticks = 0
        adapter._down(fwd_b)
        try:
            while (task_time.monotonic() - start) < max_seconds and not runtime.stopped:
                adapter.check()
                runtime.sleep(0.07)
                frame = runtime.capture()
                st = analyze_bazaar_bridge(frame)
                if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
                    break
                if (task_time.monotonic() - start) >= 0.28:
                    if bazaar_scene_motion(prev_frame, frame) < 1.15:
                        stall_ticks += 1
                        if stall_ticks >= 3:
                            break
                    else:
                        stall_ticks = 0
                prev_frame = frame
        finally:
            adapter._up(fwd_b)
        runtime.sleep(0.08)

    def _micro_slide_for_fish(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        side: str,
        fish: FishShadow,
    ) -> None:
        """Take a tiny curb-side slide to center a far-lateral canal fish while preserving bridge anchor."""
        offset_x = fish.cx - 640.0
        if abs(offset_x) <= 165.0:
            return
        st = analyze_bazaar_bridge(runtime.capture())
        if not st.bridge_visible:
            return

        if offset_x < -165.0:
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x >= 1030:
                return
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x >= 445:
                return
            dur = min(0.45, max(0.18, abs(offset_x) / 860.0))
            self._hold_key_timed(adapter, "left", dur)
        else:
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x <= 370:
                return
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x <= 820:
                return
            dur = min(0.45, max(0.18, abs(offset_x) / 860.0))
            self._hold_key_timed(adapter, "right", dur)

        self._hold_key_timed(adapter, "forward", 0.16)
        runtime.sleep(0.10)

    def _finish_cast_and_reel(
        self,
        runtime: RuntimeProtocol,
        adapter: ForegroundInputProtocol,
        vision: FishingVisionProtocol,
        detector: DialogueDetectorProtocol,
        food_vision: FoodVisionProtocol,
        *,
        active_side: str,
        bite_timeout: float,
        reel_timeout: float,
        record_harvest: bool,
        cast_idx: int,
        detect_reticle: Callable[[Frame], CastReticle | None] | None = None,
        network_guard: NetworkReconnectGuard,
    ) -> CastReelOutcome:
        """Confirm cast and reel in, returning a typed `CastReelOutcome`."""
        never_close_streak = 0
        swimming_away_streak = 0
        late_empty_streak = 0
        min_fish_bobber_dist = 999.0
        prev_nearest_d: float | None = None
        last_escape_check_at: float | None = None

        def _reset_escape() -> None:
            nonlocal never_close_streak, swimming_away_streak, late_empty_streak
            never_close_streak = 0
            swimming_away_streak = 0
            late_empty_streak = 0

        def _check_bazaar_escape(frame: Frame, now_b: float, bite_start: float) -> bool:
            nonlocal never_close_streak, swimming_away_streak, late_empty_streak
            nonlocal min_fish_bobber_dist, prev_nearest_d, last_escape_check_at
            if last_escape_check_at is None:
                last_escape_check_at = bite_start
            # Real-time fish escape detection anchored to the actual floating red-white bobber.
            elapsed_b = now_b - bite_start
            if elapsed_b < 2.8 or (now_b - last_escape_check_at) < 0.25:
                return False
            last_escape_check_at = now_b
            water_b = segment_bazaar_canal(frame)
            bobber_xy = detect_bazaar_bobber(frame, water_mask=water_b)
            if bobber_xy is None:
                return False
            bx, by = bobber_xy
            video_annotations.publish_focus(video_annotations.Focus.FLOAT, (bx, by))
            live_fish = [
                f
                for f in detect_bazaar_canal_fish(frame, water_mask=water_b, active_side=active_side)
                if f.area_px >= 140
            ]
            nearest_d = min(math.hypot(f.cx - bx, f.cy - by) for f in live_fish) if live_fish else 999.0
            if nearest_d < min_fish_bobber_dist:
                min_fish_bobber_dist = nearest_d

            if min_fish_bobber_dist > 110.0 and nearest_d > 130.0:
                never_close_streak += 1
            else:
                never_close_streak = 0

            smooth_outward = (
                nearest_d < 500.0
                and prev_nearest_d is not None
                and abs(nearest_d - prev_nearest_d) <= 75.0
                and min_fish_bobber_dist <= 115.0
                and nearest_d > 135.0
                and (nearest_d - min_fish_bobber_dist) >= 32.0
            )
            if smooth_outward:
                swimming_away_streak += 1
            else:
                swimming_away_streak = 0

            if elapsed_b >= 8.5 and nearest_d > 135.0:
                late_empty_streak += 1
            else:
                late_empty_streak = 0

            if nearest_d < 500.0:
                prev_nearest_d = nearest_d

            return never_close_streak >= 5 or swimming_away_streak >= 4 or late_empty_streak >= 4

        return finish_cast_and_reel(
            runtime,
            adapter,
            vision,
            detector,
            food_vision,
            policy=_BAZAAR_CAST_REEL_POLICY,
            bite_timeout=bite_timeout,
            reel_timeout=reel_timeout,
            record_harvest=record_harvest,
            cast_idx=cast_idx,
            detect_reticle=detect_reticle,
            network_guard=network_guard,
            check_escape=_check_bazaar_escape,
            reset_escape=_reset_escape,
        )

    @staticmethod
    def _same_other_cast(
        a: BazaarOtherCastHit,
        b: BazaarOtherCastHit,
        *,
        max_dist_px: float = 120.0,
    ) -> bool:
        """Require same target kind and <= max_dist_px center drift across 2-frame competition checks."""
        return a.kind == b.kind and math.hypot(b.cx - a.cx, b.cy - a.cy) <= max_dist_px

    def _confirm_other_player_cast(
        self,
        runtime: Runtime,
        fishing_vision: FishingVision,
        frame: Frame,
        *,
        side: str,
    ) -> BazaarOtherCastHit | None:
        """Confirm another player has actively cast into our side of the canal across 2 frames."""
        if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame):
            return None
        hit1 = detect_bazaar_other_player_cast(frame, active_side=side)
        if hit1 is None:
            return None
        runtime.sleep(0.11)
        if runtime.stopped:
            return None
        frame2 = runtime.capture()
        if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame2):
            return None
        hit2 = detect_bazaar_other_player_cast(frame2, active_side=side)
        if hit2 is not None and self._same_other_cast(hit1, hit2):
            return hit2
        return None

    def _make_aim_competition_guard(
        self,
        runtime: Runtime,
        *,
        side: str,
    ) -> Callable[[Frame, CastReticle | None], str | None]:
        """Return a fast per-frame abort callback for `aim_and_cast_reticle` on a locked aim camera."""
        cache: BazaarOtherCastCache | None | _Unset = _UNSET

        def _guard(aim_frame: Frame, ret: CastReticle | None) -> str | None:
            nonlocal cache
            if isinstance(cache, _Unset):
                cache = build_bazaar_other_cast_cache(
                    aim_frame, active_side=side, aiming=True
                )
            if cache is None:
                return None
            ret_xy = (float(ret.cx), float(ret.cy)) if ret is not None else None
            hit1 = detect_bazaar_other_player_cast(
                aim_frame,
                active_side=side,
                exclude_reticle_xy=ret_xy,
                allow_line_check=ret is not None,
                cache=cache,
            )
            if hit1 is None:
                return None
            runtime.sleep(0.09)
            if runtime.stopped:
                return None
            confirm_frame = runtime.capture()
            hit2 = detect_bazaar_other_player_cast(
                confirm_frame,
                active_side=side,
                exclude_reticle_xy=ret_xy,
                allow_line_check=ret is not None,
                cache=cache,
            )
            if hit2 is not None and self._same_other_cast(hit1, hit2):
                return "other_player_cast"
            return None

        return _guard

    def _fish_current_spot(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        coastal_vision: CoastalVision,
        fishing_vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        sampler: CoastalSampleCollector,
        *,
        side: str,
        spot_label: str,
        max_catches: int,
        catches: int,
        casts: int,
        bite_timeout: float,
        reel_timeout: float,
        auto_eat: bool,
        record_harvest: bool,
        avoid_competition: bool = True,
        harvest_counts: Counter[str],
        stats: Counter[str],
        stats_tracker: FishingSessionTracker,
        network_guard: NetworkReconnectGuard,
        eat_metrics: EatMetrics | None = None,
        catch_watch: FishingCatchWatch | None = None,
    ) -> SpotOutcome:
        """Clear all reachable near-half canal fish at the current bridge corner spot."""
        now_active = active_clock()
        counters = _SpotCounters()
        skip_zones: list[tuple[float, float, float]] = []
        consecutive_misses = 0
        last_net_check_at = 0.0

        while not runtime.stopped:
            if max_catches > 0 and (catches + counters.catches) >= max_catches:
                return counters.stop()
            if counters.catches >= _MAX_CATCHES_PER_SPOT:
                runtime.log(f"{spot_label}已连钓 {counters.catches} 条，前往下一个桥角点位。", detail=True)
                return counters.done()

            adapter.check()
            frame = runtime.capture()
            now_spot = task_time.monotonic()
            if (now_spot - last_net_check_at) >= 1.0:
                last_net_check_at = now_spot
                spot_net = check_network_guard(
                    network_guard, runtime, frame, fishing_vision, adapter,
                )
                match spot_net:
                    case NetworkFatal(message=msg):
                        return counters.network_failed(msg)
                    case NetworkStopped():
                        return counters.stopped()
                    case NetworkRecovered():
                        return counters.network_recovered()
                    case NetworkOk():
                        pass
                    case _ as unreachable:
                        assert_never(unreachable)
            sampler.maybe_capture_lighting_shift(frame)
            if runtime.find_text(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                runtime.log("检测到「联机生机值已耗尽」，街市绕桥钓鱼安全停止。")
                return counters.stop("联机生机值已耗尽")

            d_hit = detector.detect(frame)
            if d_hit is not None:
                if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                    continue
                runtime.press_key("skip", post_delay=0.45)
                continue

            if (
                (fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame))
                or has_fishing_blocking_popup_cue(frame)
            ):
                cleared, _ = dismiss_fishing_blocking_popup(runtime, frame)
                if cleared:
                    continue

            stamina = ensure_stamina(
                runtime,
                adapter,
                food_vision,
                frame,
                auto_eat=auto_eat,
                mode=_BAZAAR_MODE_CONFIG,
                eat_metrics=eat_metrics,
                fishing_vision=fishing_vision,
                dialogue_detector=detector,
            )
            frame = stamina.frame
            if isinstance(stamina, StaminaExhausted):
                if runtime.stopped:
                    return counters.stopped()
                return counters.stop(stamina.stop_reason)
            counters.add_eats(stamina.eats_added)
            stats["eats"] += stamina.eats_added

            if catch_watch is not None and not runtime.stopped:
                catch_watch.patrol(now_active())

            if avoid_competition:
                other_hit = self._confirm_other_player_cast(
                    runtime, fishing_vision, frame, side=side
                )
                if other_hit is not None:
                    kind_cn = "浮漂" if other_hit.kind == "bobber" else "鱼线"
                    runtime.log(
                        f"{spot_label}检测到其他玩家已出竿（{kind_cn}），触发抢鱼回避，前往下一个点位。"
                    )
                    return counters.avoided()

            now_t = task_time.monotonic()
            skip_zones = [(sx, sy, exp) for sx, sy, exp in skip_zones if exp > now_t]
            target_frame = frame
            fishes1 = detect_bazaar_canal_fish(target_frame, active_side=side)
            if not fishes1:
                runtime.sleep(0.20)
                target_frame = runtime.capture()
                fishes1 = detect_bazaar_canal_fish(target_frame, active_side=side)

            def _depth_reachable(fish: FishShadow) -> bool:
                return bazaar_cast_ellipse_ratio(640.0, fish.cy) <= 1.12

            candidates = [
                f
                for f in fishes1
                if _depth_reachable(f)
                and f.dist_to_player <= 540.0
                and not any(math.hypot(f.cx - sx, f.cy - sy) <= 75.0 for sx, sy, _ in skip_zones)
            ]
            candidates.sort(
                key=lambda f: (
                    0 if f.is_gold else 1,
                    0 if bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.05 else 1,
                    bazaar_cast_ellipse_ratio(f.cx, f.cy),
                )
            )
            video_annotations.publish_fish(fishes1, candidates[0] if candidates else None, eligible=candidates)
            if not candidates:
                runtime.log(f"{spot_label}当前近半河道无可抛竿鱼影，切换下一个点位。", detail=True)
                return counters.done()

            target = candidates[0]
            if bazaar_cast_ellipse_ratio(target.cx, target.cy) > 0.95 and abs(target.cx - 640.0) > 165.0:
                self._micro_slide_for_fish(runtime, adapter, side, target)
                if runtime.stopped:
                    return counters.stopped()
                slide_frame = runtime.capture()
                if avoid_competition:
                    other_hit = self._confirm_other_player_cast(
                        runtime, fishing_vision, slide_frame, side=side
                    )
                    if other_hit is not None:
                        kind_cn = "浮漂" if other_hit.kind == "bobber" else "鱼线"
                        runtime.log(
                            f"{spot_label}检测到其他玩家已出竿（{kind_cn}），触发抢鱼回避，前往下一个点位。"
                        )
                        return counters.avoided()
                refreshed = detect_bazaar_canal_fish(slide_frame, active_side=side)
                refreshed = [
                    f
                    for f in refreshed
                    if _depth_reachable(f)
                    and bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.14
                    and not any(math.hypot(f.cx - sx, f.cy - sy) <= 75.0 for sx, sy, _ in skip_zones)
                ]
                if not refreshed:
                    continue
                target = refreshed[0]
                video_annotations.publish_fish(refreshed, target)
                target_frame = slide_frame
            elif bazaar_cast_ellipse_ratio(target.cx, target.cy) > 1.14:
                skip_zones.append((target.cx, target.cy, task_time.monotonic() + 10.0))
                continue

            if target.is_gold:
                gold_meta = {
                    "frame_kind": "pre_aim",
                    "target_xy": [round(float(target.cx), 1), round(float(target.cy), 1)],
                    "box": [int(v) for v in target.box],
                    "source": str(target.source),
                    "is_gold": True,
                    "spot": spot_label,
                    "side": side,
                }
                if target.source in ("ai_fish", "ai_gold"):
                    gold_meta["ai_conf"] = round(float(target.peak_contrast) / 100.0, 3)
                sampler.submit(target_frame, "bazaar_gold_fish", meta=gold_meta, priority=True)
            gold_tag = "金边高品质" if target.is_gold else ""
            runtime.log(
                f"{spot_label}锁定{gold_tag}运河鱼影（{int(target.cx)},{int(target.cy)}，面积 {target.area_px}），精准抛竿瞄准中……",
                detail=True,
            )
            def detect_canal_fish(image: Frame) -> list[FishShadow]:
                return detect_bazaar_canal_fish(image, active_side=side)

            def retry_candidates(image: Frame) -> Iterator[FishShadow]:
                now = task_time.monotonic()
                return (fish for fish in detect_canal_fish(image)
                        if bazaar_cast_ellipse_ratio(fish.cx, fish.cy) <= 1.14
                        and fish.dist_to_player <= 540.0
                        and not any(exp > now and math.hypot(fish.cx - sx, fish.cy - sy) <= 75.0
                                    for sx, sy, exp in skip_zones))

            bazaar_extra_meta = {"spot": spot_label, "side": side}
            exhausted_recoveries = 0
            recast_used = False
            loop_outcome: CastReelOutcome | _AimCancelled | _CastTargetLost
            while True:
                aim_res = aim_and_cast_reticle(
                    runtime,
                    adapter,
                    coastal_vision,
                    fishing_vision,
                    mode="strict",
                    initial_target=target,
                    ocean_side=side,
                    fish_detector=detect_canal_fish,
                    cancel_direction="down",
                    abort_check=(
                        self._make_aim_competition_guard(runtime, side=side)
                        if avoid_competition
                        else None
                    ),
                )
                if aim_res.status == "stopped" or runtime.stopped:
                    return counters.stopped()
                if aim_res.status == "cancelled":
                    loop_outcome = _AimCancelled()
                    break
                if aim_res.status == "stamina":
                    loop_outcome = CastStamina(frame=aim_res.frame)
                else:
                    loop_outcome = self._finish_cast_and_reel(
                        runtime,
                        adapter,
                        fishing_vision,
                        detector,
                        food_vision,
                        active_side=side,
                        bite_timeout=bite_timeout,
                        reel_timeout=reel_timeout,
                        record_harvest=record_harvest,
                        cast_idx=casts + counters.casts + 1,
                        detect_reticle=(
                            (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                            if coastal_vision.reticle_ready
                            else None
                        ),
                        network_guard=network_guard,
                    )
                if isinstance(loop_outcome, (CastNetworkFailed, CastNetworkRecovered)):
                    break
                if isinstance(loop_outcome, CastStamina):
                    eat_res = try_fallback_eat(
                        runtime,
                        food_vision,
                        loop_outcome.frame if loop_outcome.frame is not None else target_frame,
                        auto_eat=auto_eat,
                        exhausted_recoveries=exhausted_recoveries,
                        reason="抛竿时检测到角色没有力气",
                        mode=_BAZAAR_MODE_CONFIG,
                        eat_metrics=eat_metrics,
                        fishing_vision=fishing_vision,
                        adapter=adapter,
                        dialogue_detector=detector,
                    )
                    exhausted_recoveries = eat_res.next_recoveries
                    if isinstance(eat_res, FallbackEatStopped) or runtime.stopped:
                        return counters.stopped()
                    if isinstance(eat_res, (FallbackEatUnconfirmed, FallbackEatBlocked)):
                        return counters.stop(eat_res.stop_reason)
                    counters.add_eats(eat_res.eaten)
                    stats["eats"] += eat_res.eaten
                    runtime.log(f"{spot_label}体力已恢复，原地重新确认刚才的鱼影。", detail=True)
                    refreshed = reacquire_nearby_fish(runtime, target, retry_candidates)
                    if refreshed is None:
                        loop_outcome = _CastTargetLost()
                        break
                else:
                    counters.add_cast()
                    stats["casts"] += 1
                    if (
                        recast_used
                        or not isinstance(loop_outcome, (CastEscaped, CastMiss))
                        or loop_outcome.frame is None
                    ):
                        break
                    refreshed = reacquire_nearby_fish(
                        runtime, target, retry_candidates,
                        first_frame=loop_outcome.frame, search_radius_px=RECAST_SEARCH_RADIUS_PX,
                    )
                    if refreshed is None:
                        break
                    recast_used = True
                    consecutive_misses += 1
                    bite_tag = "escaped" if isinstance(loop_outcome, CastEscaped) else "miss"
                    stats["escaped" if isinstance(loop_outcome, CastEscaped) else "misses"] += 1
                    submit_aim_samples(
                        sampler,
                        aim_res,
                        pre_aim_frame=target_frame,
                        target=target,
                        bite_outcome=bite_tag,
                        extra_meta=bazaar_extra_meta,
                    )
                    sampler.submit(
                        loop_outcome.frame,
                        "bazaar_cast_escape",
                        meta={**bazaar_extra_meta, "bite_outcome": bite_tag},
                    )
                    runtime.log(f"{spot_label}收竿后重新找到附近鱼影，原地补抛。", detail=True)
                target, target_frame = refreshed
                if avoid_competition and self._confirm_other_player_cast(runtime, fishing_vision, target_frame, side=side):
                    runtime.log(f"{spot_label}补抛前检测到其他玩家已出竿，前往下一个点位。")
                    return counters.avoided()

            if isinstance(loop_outcome, CastStopped) or (runtime.stopped and not isinstance(loop_outcome, CastCaught)):
                return counters.stopped()
            if isinstance(loop_outcome, CastNetworkFailed):
                return counters.network_failed(loop_outcome.message)
            if isinstance(loop_outcome, CastNetworkRecovered):
                return counters.network_recovered()
            if isinstance(loop_outcome, _CastTargetLost):
                runtime.log(f"{spot_label}进食后附近未找到原鱼影，重新搜索运河。", detail=True)
                continue
            if isinstance(loop_outcome, _AimCancelled):
                if aim_res.cancel_reason == "other_player_cast":
                    runtime.log(
                        f"{spot_label}瞄准期间检测到其他玩家已出竿，放弃抛竿并前往下一个点位。"
                    )
                    return counters.avoided()
                stats["aim_cancels"] += 1
                stats[f"cancel:{aim_res.cancel_reason or 'timeout'}"] += 1
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=target_frame,
                    target=target,
                    extra_meta=bazaar_extra_meta,
                )
                sampler.submit(
                    aim_res.frame,
                    "bazaar_cast_escape",
                    meta={**bazaar_extra_meta, "cancel_reason": aim_res.cancel_reason or "timeout"},
                )
                skip_zones.append((target.cx, target.cy, task_time.monotonic() + 7.5))
                consecutive_misses += 1
                runtime.sleep(0.35)
                if consecutive_misses >= 3:
                    return counters.done()
                continue

            if isinstance(loop_outcome, CastCaught):
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=target_frame,
                    target=target,
                    bite_outcome="caught",
                    catch_name=loop_outcome.name,
                    catch_rarity=loop_outcome.rarity,
                    catch_badge_bgr=loop_outcome.badge_bgr,
                    extra_meta=bazaar_extra_meta,
                )
                counters.add_catch()
                if catch_watch is not None:
                    catch_watch.caught(now_active())
                stats["catches"] += 1
                if record_harvest and loop_outcome.name:
                    harvest_counts[loop_outcome.name] += 1
                if target.is_gold:
                    stats["gold_catches"] += 1
                stats_tracker.try_detect_account(runtime)
                stats_tracker.note_catch_rarity(loop_outcome.name, loop_outcome.rarity)
                if loop_outcome.is_radiant:
                    stats_tracker.note_catch_radiant(loop_outcome.name)
                if loop_outcome.is_new:
                    stats_tracker.note_new_catch()
                stats_tracker.note_last_catch(
                    loop_outcome.name,
                    rarity=loop_outcome.rarity,
                    is_radiant=loop_outcome.is_radiant,
                    cast_no=casts + counters.casts,
                )
                stats_tracker.sync(
                    timing=loop_outcome.timing,
                    casts=casts + counters.casts,
                    catches=catches + counters.catches,
                    fish=harvest_counts,
                )
                stats_tracker.flush(force=True)
                consecutive_misses = 0
                if loop_outcome.stopped or runtime.stopped:
                    return counters.stopped()
            else:
                bite_tag = (
                    "escaped"
                    if isinstance(loop_outcome, CastEscaped)
                    else ("duration_reached" if isinstance(loop_outcome, CastDurationReached) else "miss")
                )
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=target_frame,
                    target=target,
                    bite_outcome=bite_tag,
                    extra_meta=bazaar_extra_meta,
                )
                if isinstance(loop_outcome, CastEscaped):
                    stats["escaped"] += 1
                else:
                    stats["misses"] += 1
                if isinstance(loop_outcome, (CastEscaped, CastMiss)):
                    sampler.submit(
                        runtime.capture(),
                        "bazaar_cast_escape",
                        meta={**bazaar_extra_meta, "bite_outcome": bite_tag},
                    )
                consecutive_misses += 1
                if consecutive_misses >= 3:
                    return counters.done()

            runtime.sleep(0.35)
            pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=3, dy_step=160)

        return counters.stopped()

    def _navigate_to_spot(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        pose: BazaarPose,
        *,
        spot_x: float,
        spot_y: float,
        approach_y: float,
        bank_yaw: float,
        approach_x: float | None = None,
    ) -> BazaarPose | None:
        """Navigate cleanly to a bridge corner spot via the bank's obstacle-free approach lane."""
        # 1. Square camera to the bank's facing yaw first so all movement is clean & predictable.
        if abs(wrap_angle_deg(bank_yaw - pose.yaw_deg)) > 12.0:
            pose2 = self._rotate_to_world_yaw(
                runtime, adapter, localizer, bank_yaw, (pose.x, pose.y)
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        # 2. If moving horizontally across the bridge entrance, step back to the approach lane first
        #    so we cleanly bypass curved purple railings, corner planters, and the SE umbrella tent.
        lane_x = spot_x if approach_x is None else approach_x
        if abs(spot_x - pose.x) > 120.0:
            if abs(pose.y) < abs(approach_y) - 35.0:
                retreat_x = min(pose.x, 175.0) if (bank_yaw == 0.0 and pose.x > 175.0) else pose.x
                pose2 = self._move_to_world_xy(
                    runtime,
                    adapter,
                    localizer,
                    retreat_x,
                    approach_y,
                    bank_yaw,
                    (pose.x, pose.y),
                    tol_x=45.0 if retreat_x < pose.x else 90.0,
                    tol_y=36.0,
                    allow_sprint=False,
                    max_seconds=3.5,
                )
                if pose2 is None or runtime.stopped:
                    return None
                pose = pose2
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                lane_x,
                approach_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0,
                tol_y=45.0,
                allow_sprint=True,
                max_seconds=7.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        # 3. Advance to the stone curb at `(spot_x, spot_y)` and square up to the canal.
        if math.hypot(spot_x - pose.x, spot_y - pose.y) > 48.0:
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                spot_x,
                spot_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0,
                tol_y=40.0,
                allow_sprint=False,
                max_seconds=4.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        self._approach_curb(runtime, adapter)
        if runtime.stopped:
            return None
        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, bank_yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10
        )
        return pose2 or pose

    def _cross_bridge_to_opposite_bank(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        pose: BazaarPose,
        *,
        approach_y: float,
        entrance_xy: tuple[float, float],
        exit_xy: tuple[float, float],
        bank_yaw: float,
        opposite_yaw: float,
    ) -> BazaarPose | None:
        """Center at bridge entrance, walk straight to exact opposite exit, then turn 180 deg."""
        # 1. Back cleanly into approach lane (angling inward from SE to clear the umbrella tent),
        #    then center on bridge entrance `(0, +-300)`.
        if abs(pose.y) < abs(approach_y) - 35.0:
            retreat_x = min(pose.x, 175.0) if (bank_yaw == 0.0 and pose.x > 175.0) else pose.x
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                retreat_x,
                approach_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0 if retreat_x < pose.x else 90.0,
                tol_y=36.0,
                allow_sprint=False,
                max_seconds=3.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        pose2 = self._move_to_world_xy(
            runtime,
            adapter,
            localizer,
            entrance_xy[0],
            entrance_xy[1],
            bank_yaw,
            (pose.x, pose.y),
            tol_x=42.0,
            tol_y=45.0,
            allow_sprint=True,
            max_seconds=6.5,
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, bank_yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        # 2. Cross straight across the arched bridge to the exact opposite exit `(0, +-290)`.
        pose2 = self._move_to_world_xy(
            runtime,
            adapter,
            localizer,
            exit_xy[0],
            exit_xy[1],
            bank_yaw,
            (pose.x, pose.y),
            tol_x=75.0,
            tol_y=48.0,
            allow_sprint=True,
            stop_on_bridge_exit=True,
            max_seconds=6.5,
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        # 3. Pure in-place 180-deg camera turn (NEVER moves until facing opposite_yaw cleanly!).
        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, opposite_yaw, (pose.x, pose.y), tol_deg=5.0, max_steps=34
        )
        return pose2

    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision(
            fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        coastal_vision = CoastalVision()
        localizer = BazaarBridgeLocalizer()
        detector = DialogueDetector(
            vertical_scale_fn=lambda: runtime.capture_vertical_scale,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        food_vision = FoodVision(
            horizontal_scale_fn=lambda: getattr(runtime, "capture_horizontal_scale", 1.0)
        )
        sampler = CoastalSampleCollector(mode="bazaar", controller=runtime.controller)
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        max_catches = max(0, min(500, int(params.get("max_catches", 0))))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        avoid_competition = bool(params.get("avoid_competition", True))

        if not fishing_vision.bite_ready:
            runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动街市绕桥钓鱼。")
            return False
        if not coastal_vision.reticle_ready:
            runtime.log("缺少抛竿落点模板 resource/image/fishing/cast_bobber_*.png，无法启动街市绕桥钓鱼。")
            return False
        if not localizer.ready:
            runtime.log("缺少街市拱桥视觉定位图集 resource/data/bazaar_bridge_atlas.npz，无法启动街市绕桥钓鱼。")
            return False

        target_note = "无限循环" if max_catches == 0 else f"目标 {max_catches} 条"
        eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
        avoid_note = " + 抢鱼回避" if avoid_competition else ""
        runtime.log(
            f"开始星空街市绕桥自动钓鱼（{target_note}，拱桥三维位姿定位 H 形四点位循环{avoid_note}{eat_note}）……"
        )

        casts = 0
        catches = 0
        eats = 0
        crossings = 0
        avoided_spots = 0
        pose_lost_failure = False
        network_error_reason = ""
        spot_stop_reason = ""
        eat_metrics = EatMetrics()
        network_guard = NetworkReconnectGuard.from_context(context, params=params)
        harvest_counts: Counter[str] = Counter()
        spot_stats: Counter[str] = Counter()
        task_id = getattr(getattr(argv, "task_detail", None), "task_id", None)
        now_active = active_clock()
        catch_watch = FishingCatchWatch(task_id, now_active())
        stats_tracker = FishingSessionTracker(
            "bazaar_bridge",
            record_harvest=record_harvest,
            meta={
                "avoid_competition": avoid_competition,
                "obsyc_task_id": task_id,
            },
            clock=now_active,
        )

        def _summary(ending: str) -> str:
            ending = fishing_summary_ending(ending, spot_stop_reason)
            reason_tag = "" if ending == "已停止" else format_stop_reason_tag(spot_stop_reason)
            eat_summary = f"，自动进食 {eats} 次" if eats > 0 else ""
            cross_summary = f"，过桥切换 {crossings} 次" if crossings > 0 else ""
            avoid_summary = f"，抢鱼回避 {avoided_spots} 次" if avoided_spots > 0 else ""
            harvest_summary = (
                format_harvest_summary(harvest_counts, catches, fish_rarity=stats_tracker.fish_rarity)
                if record_harvest
                else ""
            )
            harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
            return (
                f"星空街市绕桥钓鱼{ending}{reason_tag}：共抛竿 {casts} 次，成功钓获 {catches} 条"
                f"{cross_summary}{avoid_summary}{eat_summary}{harvest_note}。"
            )

        try:
            startup_frame = runtime.capture()
            stats_tracker.try_detect_account(runtime, frame=startup_frame)
            startup_net = check_network_guard(
                network_guard, runtime, startup_frame, fishing_vision, adapter,
            )
            match startup_net:
                case NetworkFatal(message=msg):
                    network_error_reason = msg
                    return False
                case NetworkStopped():
                    return False
                case NetworkRecovered() | NetworkOk() if runtime.stopped:
                    return False
                case NetworkRecovered():
                    stats_tracker.try_detect_account(runtime)
                case NetworkOk():
                    pass
                case _ as unreachable:
                    assert_never(unreachable)

            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False

            pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            init_pose = self._acquire_initial_pose(runtime, adapter, localizer)
            if runtime.stopped:
                return False
            if init_pose is None:
                sampler.submit(runtime.capture(), "bazaar_pose_lost", meta={"frame_kind": "startup"}, priority=True)
                runtime.log("未能通过拱桥视觉定位当前位置，请站在星空街市蓝金色拱桥附近后重试。")
                return False
            pose = init_pose
            sampler.submit(runtime.capture(), "bazaar_startup", meta={"frame_kind": "startup"})

            # Pick initial bank and starting corner directly from true metric world coordinates.
            bank_idx = 0 if pose.y < 0.0 else 1
            first_plan = _BANK_PLANS[bank_idx]
            start_spot_idx = 0
            if (bank_idx == 0 and pose.x > 80.0) or (bank_idx == 1 and pose.x < -80.0):
                start_spot_idx = 1

            runtime.log(
                f"已精准定位当前位姿（X={pose.x:+.0f}, Y={pose.y:+.0f}, 偏角={pose.yaw_deg:+.1f}°，"
                f"基准={pose.keyframe}/{pose.inliers}点），从{first_plan['spots'][start_spot_idx]['label']}起跑。",
                detail=True,
            )

            while not runtime.stopped:
                if max_catches > 0 and catches >= max_catches:
                    break

                plan = _BANK_PLANS[bank_idx % 2]
                spots = plan["spots"]
                stop_patrol = False

                for spot_i in range(start_spot_idx, len(spots)):
                    spot = spots[spot_i]
                    runtime.log(f"前往 {spot['label']} 钓点……", detail=True)
                    nav_pose = self._navigate_to_spot(
                        runtime,
                        adapter,
                        localizer,
                        pose,
                        spot_x=spot["x"],
                        spot_y=spot["y"],
                        approach_y=plan["approach_y"],
                        bank_yaw=plan["yaw"],
                        approach_x=spot.get("approach_x"),
                    )
                    if runtime.stopped:
                        return False
                    if nav_pose is None:
                        def _reacquire_and_navigate() -> BazaarPose | None:
                            if runtime.stopped:
                                return None
                            recovered = self._acquire_initial_pose(runtime, adapter, localizer)
                            if recovered is None:
                                return None
                            return self._navigate_to_spot(
                                runtime,
                                adapter,
                                localizer,
                                recovered,
                                spot_x=spot["x"],
                                spot_y=spot["y"],
                                approach_y=plan["approach_y"],
                                bank_yaw=plan["yaw"],
                                approach_x=spot.get("approach_x"),
                            )

                        nav_net = check_network_guard(
                            network_guard, runtime, runtime.capture(), fishing_vision, adapter,
                            require_visual_hint=False,
                        )
                        match nav_net:
                            case NetworkFatal(message=msg):
                                network_error_reason = msg
                                stop_patrol = True
                                break
                            case NetworkStopped():
                                return False
                            case NetworkRecovered() | NetworkOk() if runtime.stopped:
                                return False
                            case NetworkRecovered():
                                if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                    return False
                                pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=7, dy_step=200)
                                nav_pose = _reacquire_and_navigate()
                            case NetworkOk():
                                if dismiss_fishing_blocking_popup(runtime)[0]:
                                    nav_pose = _reacquire_and_navigate()
                            case _ as unreachable:
                                assert_never(unreachable)
                    if nav_pose is None:
                        sampler.submit(runtime.capture(), "bazaar_pose_lost")
                        pose_lost_failure = True
                        runtime.log(f"前往 {spot['label']} 时丢失拱桥定位，街市绕桥钓鱼安全停止。")
                        stop_patrol = True
                        break
                    pose = nav_pose

                    spot_res = self._fish_current_spot(
                        runtime,
                        adapter,
                        coastal_vision,
                        fishing_vision,
                        detector,
                        food_vision,
                        sampler,
                        side=spot["side"],
                        spot_label=spot["label"],
                        max_catches=max_catches,
                        catches=catches,
                        casts=casts,
                        bite_timeout=bite_timeout,
                        reel_timeout=reel_timeout,
                        auto_eat=auto_eat,
                        record_harvest=record_harvest,
                        avoid_competition=avoid_competition,
                        harvest_counts=harvest_counts,
                        stats=spot_stats,
                        catch_watch=catch_watch,
                        eat_metrics=eat_metrics,
                        stats_tracker=stats_tracker,
                        network_guard=network_guard,
                    )
                    catches += spot_res.catches
                    casts += spot_res.casts
                    eats += spot_res.eats
                    if isinstance(spot_res, SpotAvoided):
                        avoided_spots += 1
                    if spot_res.catches > 0 or spot_res.casts > 0:
                        stats_tracker.try_detect_account(runtime)
                        stats_tracker.sync(
                            casts=casts,
                            catches=catches,
                            gold_catches=int(spot_stats["gold_catches"]),
                            eats=eats,
                            escaped=int(spot_stats["escaped"]),
                            timeouts=int(spot_stats["misses"]),
                            fish=harvest_counts,
                            meta={
                                "avoid_competition": avoid_competition,
                                "crossings": crossings,
                                "avoided_spots": avoided_spots,
                            },
                        )
                        stats_tracker.flush(force=True)
                    if isinstance(spot_res, SpotStopped):
                        return False
                    if isinstance(spot_res, SpotNetworkFailed):
                        network_error_reason = spot_res.message or "网络断线重连失败"
                        stop_patrol = True
                        break
                    if isinstance(spot_res, SpotNetworkRecovered):
                        if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                            return False
                        pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=7, dy_step=200)
                        re_pose = self._acquire_initial_pose(runtime, adapter, localizer)
                        if re_pose is not None:
                            pose = re_pose
                            continue
                        pose_lost_failure = True
                        runtime.log("断线重连后未能重新定位街市拱桥，街市绕桥钓鱼安全停止。")
                        stop_patrol = True
                        break
                    if isinstance(spot_res, SpotStop):
                        spot_stop_reason = spot_res.stop_reason
                        stop_patrol = True
                        break

                    # Refresh metric pose after fishing (in case micro-sliding shifted us along curb).
                    refreshed, _ = self._estimate_pose(runtime, localizer, (pose.x, pose.y))
                    if refreshed is not None:
                        pose = refreshed

                start_spot_idx = 0
                if stop_patrol or (max_catches > 0 and catches >= max_catches):
                    break

                runtime.log(f"{plan['bank']}两点位已巡检完毕，过桥并原地转满 180° 前往对岸……", detail=True)
                next_pose = self._cross_bridge_to_opposite_bank(
                    runtime,
                    adapter,
                    localizer,
                    pose,
                    approach_y=plan["approach_y"],
                    entrance_xy=plan["entrance"],
                    exit_xy=plan["cross_exit"],
                    bank_yaw=plan["yaw"],
                    opposite_yaw=plan["opposite_yaw"],
                )
                if runtime.stopped:
                    return False
                if next_pose is None:
                    cross_net = check_network_guard(
                        network_guard, runtime, runtime.capture(), fishing_vision, adapter,
                        require_visual_hint=False,
                    )
                    match cross_net:
                        case NetworkFatal(message=msg):
                            network_error_reason = msg
                            break
                        case NetworkStopped():
                            return False
                        case NetworkRecovered() | NetworkOk() if runtime.stopped:
                            return False
                        case NetworkRecovered():
                            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                return False
                            pitch_to_top_down(runtime, adapter, _BAZAAR_MODE_CONFIG, steps=7, dy_step=200)
                            if not runtime.stopped:
                                next_pose = self._acquire_initial_pose(runtime, adapter, localizer)
                        case NetworkOk():
                            if dismiss_fishing_blocking_popup(runtime)[0] and not runtime.stopped:
                                next_pose = self._acquire_initial_pose(runtime, adapter, localizer)
                        case _ as unreachable:
                            assert_never(unreachable)
                if next_pose is None:
                    sampler.submit(runtime.capture(), "bazaar_pose_lost")
                    pose_lost_failure = True
                    runtime.log("过桥或 180° 掉头后未能重新定位拱桥位姿，街市绕桥钓鱼安全停止。")
                    break
                pose = next_pose
                crossings += 1
                bank_idx += 1
        finally:
            # 手动停止会抛出 TaskStopped 跳出 `_fish_current_spot`，当前桥角的计数来不及累加，以 `spot_stats` 为准。
            casts = max(casts, int(spot_stats["casts"]))
            catches = max(catches, int(spot_stats["catches"]))
            eats = max(eats, int(spot_stats["eats"]))
            if (casts > 0 or catches > 0) and not runtime.stopped:
                stats_tracker.try_detect_account(runtime)
            stop_reason = (
                "手动停止" if runtime.stopped
                else network_error_reason or ("拱桥位姿丢失" if pose_lost_failure else spot_stop_reason)
            )
            stats_tracker.finish(
                status=(
                    "stopped"
                    if runtime.stopped
                    else ("interrupted" if (pose_lost_failure or network_error_reason or eat_metrics.blocked) else "completed")
                ),
                stop_reason=stop_reason,
                casts=casts,
                catches=catches,
                gold_catches=int(spot_stats["gold_catches"]),
                eats=eats,
                escaped=int(spot_stats["escaped"]),
                timeouts=int(spot_stats["misses"]),
                fish=harvest_counts,
                meta={
                    "avoid_competition": avoid_competition,
                    "crossings": crossings,
                    "avoided_spots": avoided_spots,
                },
            )
            from obsyc.agent.telemetry import record_task_metrics

            cancel_reasons = {
                k[7:]: int(v) for k, v in spot_stats.items() if k.startswith("cancel:") and v > 0
            }
            record_task_metrics(
                mode="bazaar_bridge",
                casts=casts,
                catches=catches,
                gold_catches=int(spot_stats["gold_catches"]),
                eats=eats,
                crossings=crossings,
                avoided_spots=avoided_spots,
                avoid_competition=avoid_competition,
                pose_lost=pose_lost_failure,
                aim_cancels=int(spot_stats["aim_cancels"]),
                cancel_reasons=cancel_reasons,
                escaped=int(spot_stats["escaped"]),
                misses=int(spot_stats["misses"]),
                stop_reason=(
                    eat_metrics.stop_code if eat_metrics.failure or stop_reason == "联机生机值已耗尽" else stop_reason
                ),
                **eat_metrics.summary(),
            )
            adapter.release()
            if runtime.stopped and casts > 0:
                runtime.log(_summary("已停止"), after_stop=True)

        if network_error_reason:
            return False

        runtime.log(_summary("结束"))
        return not (pose_lost_failure or eat_metrics.blocked)
