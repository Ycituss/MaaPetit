"""White-line route walked sideways: every tree on one side, the camera facing them, `A` / `D` along the line.

Selected by 「行走方式：侧向平移」 under the 白线路线 option (`line_walk="side"`, `tree_side` left / right). With the
camera facing the trees, the crowns are drawn above the trunks and never cover the chopping spots in front of the
character, and the road runs left-right through the feet row (#462, #604, #628).

Every step looks at one frame and does one thing, checked in this order:

    no road at the feet          -> wait and look again; a confirmed corner close ahead is walked to (the character
                                    hides the short leg between two corners); stop after a few steps
    camera yawed                 -> straighten it
    just turned                  -> the road at the feet must go on ahead, otherwise turn back and drop the corner
    off the road (up / down)     -> step back onto it
    next tile within +-25 px     -> step onto it, face the tree, chop, pick up, back onto the road
    tile ahead                   -> walk to it (only those before the next corner / end)
    corner reached               -> camera 90 deg, a new leg
    end reached                  -> done
    corner seen once close ahead -> walk to it and look again (a few frames at most; not if the road runs on past it)
    otherwise                    -> walk on

Positions come from how far the ground moved between frames while walking (`ground_shift`), corrected on the tiles
seen again (`LegTrack`). Whether a spot has a tree is not checked: a swing at an empty or already chopped spot only
costs a few seconds, and the swing snaps to the nearest choppable tree.

The pickup task walks the road the same way, without the tiles (`tree_chopping_pickup.SidePickup`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, assert_never

from obsyc.agent.action.assist.pickup_prompt import PickupDetector
from obsyc.agent.client_events import report_tree_count
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import RATIO_TOLERANCE
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import line_route as lr
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.stamina import FoodVision
from obsyc.agent.task_control import task_time
from obsyc.agent.tree_chopping import line as tl
from obsyc.agent.tree_chopping import side as sv
from obsyc.agent.tree_chopping.vision import TreeChoppingVision, ensure_axe_equipped
from obsyc.agent.ui_overlays import dismiss_blocking_popup

from . import tree_chopping as tc

# --- Movement ---------------------------------------------------------------------------------------------------
VERT_SPEED_INIT = 250.0  # `W` / `S` screen speed (unblocked `W` 0.57 s walked 121-129 px).
VERT_GLIDE_PX = 12.0
VERT_SPEED_RANGE = (140.0, 400.0)
QUARTER_TURN_S = 0.05
MIN_HOLD_FROM_REST_S = 0.16  # A very short press from rest often only turns the character.
TAP_S = 0.06  # Moves 0-15 px.
WATCH_MIN_HOLD_S = 0.2  # Presses this long or longer capture frames while held (to measure the ground shift).
WATCH_MIN_LEFT_S = 0.08  # Capture again only with this much of the press left (a capture takes 30-80 ms).
WATCH_INTERVAL_S = 0.1  # At most ten captures a second.
OPPOSITE = {"left": "right", "right": "left", "forward": "backward", "backward": "forward"}

# --- Decisions ----------------------------------------------------------------------------------------------------
YAW_TOL_DEG = 1.5
YAW_FLIP_GIVEUP = 3  # Straightening overshot this many times in a row: leave the camera for now.
YAW_ALIGN_DEG = 1.0
RAIL_TOL_PX = 22.0  # Road center this far from the feet: step back onto it.
RAIL_FLIP_TOL_PX = 40.0  # ...this far right after overshooting the other way (a step moves 30-40 px at least).
ALIGN_TOL_PX = 25.0  # Chop when the tile is this close (a shorter press to line up may only turn the character).
ALIGN_ACCEPT_PX = 30.0  # After a few tries, this close is good enough.
ALIGN_TRIES = 4
STUCK_MIN_S = 0.10  # A press this long...
STUCK_PX = 4.0  # ...moving less than this: blocked (farm edge, another player, a dropped item).
STUCK_TRIES = 2
STUCK_CHOP_PX = 50.0  # Blocked this close to a tile: chop there (the swing snaps to the nearest tree).
BACK_PX = 160.0  # Overshot tiles this close are walked back to (tiles are ~200 px apart).
WALK_CAP_PX = 320.0
CRUISE_PX = 220.0
UNSURE_LOOK_PX = 110.0  # A tile seen once: stop this far before it and look again.
CREEP_PX = 70.0
CORNER_TOL_PX = 22.0
CORNER_TRIES = 3
CORNER_LOOKS = 9  # Steps next to a corner, each overshooting it again: this is as close as it gets, turn.
BLIND_CORNER_PX = 320.0  # Road not read at the feet: a confirmed corner this close ahead is still walked to.
CORNER_NUDGE_PX = 35.0
CORNER_WALK_CAP_PX = 200.0
CORNER_SHORT_PX = 60.0  # A corner seen from afar: stop this far before it and look again.
END_NEAR_PX = 160.0
END_CONFIRM = 3
END_WAIT_MAX = 3  # Frames standing still to see the end again before moving on a bit.
PAST_END_PX = 200.0  # Nothing ahead, and the road was seen to end up to this far behind: it did end there.
UNSURE_LOOKS = 3  # Frames standing on a corner seen once to see it again before walking on.
TURN_VERIFY_FRAMES = 3
TURN_AHEAD_PX = 150.0  # After a turn the road at the feet goes on at least this far, or the turn was wrong.
LOST_STOP = 4
NO_TILE_STOP_PX = 3200.0  # 32 cells without a tile (longer than any tree-less connector): the route is done.
VO_MIN_R = 0.08
VO_TILE_DISAGREE_PX = 12.0
STEP_ON_PX = 60.0  # Chopping: one step toward the tile puts the road center this far below the feet.
STEP_ON_RANGE = (35.0, 95.0)
STEP_FIX_MIN_S = 0.22  # A correcting press after that step: at 0.16 s about half of them did not move at all in game.
STEP_FIX_MORE_S = 0.08  # A correction that did not move: the next one is this much longer.
RETURN_TOL_PX = 20.0
STEP_FIRST_S = 0.20  # First press toward a tile: ~50 px at most (moving or facing the tree), else spent turning.
LEARN_MIN_S = 0.35  # Only presses this long calibrate the walking speed...
LEARN_MIN_FRAC = 0.6  # ...and only when they moved this share of the estimate (not blocked).
LEARN_MAX_STEP = 0.15  # One calibration changes the speed by at most this share.
LAT_SPEED_RANGE = (120.0, 500.0)  # A / D screen speed the calibration stays within (300 px/s at the start).


@dataclass(frozen=True)
class SideRouteOptions:
    tree_side: str = "left"  # Trees on this side of the walking direction.
    chop_hits: int = tc.DEFAULT_CHOP_HITS
    chop_interval_s: float = tc.DEFAULT_CHOP_INTERVAL_S
    chop_hold_s: float = 0.0
    pickup_hold_s: float | None = tc.DEFAULT_PICKUP_HOLD_S
    pickup_on_move: bool = False
    auto_eat: bool = True
    max_trees: int = 0
    # The forward walk's safety stop: this many steps in a row without chopping (a route has no step limit).
    max_steps_without_tree: int = tc.DEFAULT_MAX_STEPS_WITHOUT_TREE

    @property
    def ahead(self) -> int:
        """+1: walking right on screen (trees on the left, `D`); -1: walking left (trees on the right, `A`)."""
        return -1 if self.tree_side == "right" else +1


def _hold(adapter: ForegroundInput, key: str, seconds: float) -> float:
    lr.hold_binding_timed(adapter, key, seconds)
    return float(seconds)


def _hold_watch(
    adapter: ForegroundInput, key: str, seconds: float, poll: Callable[[], None]
) -> tuple[float, bool]:
    """Hold `key` for `seconds`, calling `poll()` (a capture) while held.

    Returns (how long it was held, whether a pause cut the press short). Timed on the task clock, which stands still
    while the task is paused (game window not in front): the pause releases the key and bumps `adapter.generation`,
    so the press ends there instead of waiting out a rest that no longer moves the character. No capture is started
    when the rest of the press is shorter than the last capture took, so the press does not run long. The key is
    released however the press ends.
    """
    dur = float(seconds)
    if dur <= 0.0:
        return 0.0, False
    generation = adapter.generation
    t0 = task_time.monotonic()
    poll_s = 0.0
    with adapter.pressed(key):
        while adapter.generation == generation:
            left = dur - (task_time.monotonic() - t0)
            if left <= 0.0:
                break
            if left > max(WATCH_MIN_LEFT_S, poll_s + 0.02):
                adapter.check()
                tp = task_time.monotonic()
                poll()
                poll_s = task_time.monotonic() - tp
                rest = WATCH_INTERVAL_S - poll_s
                left = dur - (task_time.monotonic() - t0)
                if rest > 0.005 and left > 0.0 and adapter.generation == generation:
                    adapter.wait(min(rest, left), restore=False)
                continue
            adapter.wait(left, restore=False)
            break
        held = task_time.monotonic() - t0
    return held, bool(adapter.generation != generation)


@dataclass
class _LastMove:
    route_px: float  # Estimated travel along the route (signed).
    seconds: float
    turned: bool


_SIDE_YAW_LIGHT = tl.LineLight()
_SIDE_YAW_FALLBACK_LIGHTS: tuple[tl.LineLight, ...] = (
    tl.LineLight(dusk=True),
    tl.LineLight(soil_brown_v_max=int(round(tl.SUN_SOIL_V[0] + tl.SUN_SOIL_V[1]))),
)


def _estimate_side_route_yaw_deg(frame: Frame) -> float | None:
    """Any-angle road grid yaw (`(-45, 45]` deg) using explicit clock-free lights, ignoring global `tl._light`."""
    est = tl.estimate_route_yaw_deg(frame, light=_SIDE_YAW_LIGHT)
    if est is not None:
        return float(est)
    for fallback_light in _SIDE_YAW_FALLBACK_LIGHTS:
        est = tl.estimate_route_yaw_deg(frame, light=fallback_light)
        if est is not None:
            return float(est)
    return None


def _side_grid_skew(frame: Frame) -> float | None:
    """Continuous 4-fold grid skew `(-45, 45]` deg for closed-loop side-walk turns and grid alignment.

    Prefers the whole-road any-angle gradient estimator with explicit clock-free `LineLight` presets
    (works at intermediate turn angles where the feet-row horizontal road detector returns `None`,
    without depending on global `tree_chopping.line._light`), falling back to the feet-row slope.
    """
    est = _estimate_side_route_yaw_deg(frame)
    if est is not None:
        return est
    sight = sv.see(frame)
    if sight.road is not None:
        return sv.skew_from_side_slope(sight.road.k)
    return None


class _Mover:
    """Strafe along the line, step up / down, turn the camera. Signs: along the route + is forward; up / down + is
    `W` (away from the camera, toward the trees)."""

    def __init__(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ahead: int,
        yaw_calibration: lr.YawSensitivity | None = None,
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.ahead = ahead
        self.facing: str | None = None
        self.lat_speed = tc.STAND_LATERAL_PX_PER_S
        self.vert_speed = VERT_SPEED_INIT
        self.last: _LastMove | None = None
        self.watch: Callable[[], None] | None = None  # Called while a left / right press is held.
        self.interrupted = False  # The last press was cut short by a pause: its travel is unknown.
        self.yaw_cal = lr.YawSensitivity() if yaw_calibration is None else yaw_calibration

    @property
    def fwd_key(self) -> str:
        return "right" if self.ahead > 0 else "left"

    @property
    def back_key(self) -> str:
        return OPPOSITE[self.fwd_key]

    def hold(self, key: str, seconds: float) -> float:
        if self.watch is not None and seconds >= WATCH_MIN_HOLD_S and key in ("left", "right"):
            actual, self.interrupted = _hold_watch(self.adapter, key, float(seconds), self.watch)
        else:
            generation = getattr(self.adapter, "generation", 0)
            actual = float(_hold(self.adapter, key, float(seconds)))
            # The plain press waits out its time even when a pause released the key part way.
            self.interrupted = bool(getattr(self.adapter, "generation", 0) != generation)
        self.facing = key
        return actual

    def turn_cost(self, key: str) -> float:
        if self.facing is None or self.facing == key:
            return 0.0
        if OPPOSITE[key] == self.facing:
            return tc.BACKWARD_TURN_S if key in ("forward", "backward") else tc.REVERSE_TURN_S
        return QUARTER_TURN_S

    def settle(self, seconds: float = 0.10) -> None:
        self.runtime.sleep(seconds)

    def walk(self, route_px: float) -> float:
        """Walk `route_px` along the route (negative = back). Returns the estimated signed travel."""
        key = self.fwd_key if route_px >= 0 else self.back_key
        dist = abs(route_px)
        turn = self.turn_cost(key)
        glide = tc.STAND_LATERAL_GLIDE_PX
        if dist < glide:
            dur, moved = turn + TAP_S, min(dist, 12.0)
        else:
            dur = max(TAP_S, turn + tc.WALK_DEAD_S + (dist - glide) / self.lat_speed)
            moved = min(dist, glide + self.lat_speed * max(0.0, dur - tc.WALK_DEAD_S - turn))
        actual = self.hold(key, dur)
        if actual > dur + 0.02 and dist >= glide and not self.interrupted:
            moved += self.lat_speed * (actual - dur)
        signed = moved if route_px >= 0 else -moved
        self.last = _LastMove(signed, actual, turn > 0.0)
        return signed

    def vertical(self, px: float, *, lo: float = 0.06, hi: float = 0.7) -> tuple[float, bool]:
        """Walk `px` up (`W`) or down (`S`). Returns (seconds held, turned first)."""
        key = "forward" if px >= 0 else "backward"
        turn = self.turn_cost(key)
        dur = turn + tc.WALK_DEAD_S + max(0.0, abs(px) - VERT_GLIDE_PX) / self.vert_speed
        dur = max(lo, turn + MIN_HOLD_FROM_REST_S, min(hi, dur))
        return self.hold(key, dur), turn > 0.0

    def learn_vertical(self, commanded: float, moved: float) -> None:
        if abs(commanded) < 30.0 or moved * commanded <= 0:
            return
        ratio = max(0.5, min(2.0, abs(moved) / abs(commanded)))
        self.vert_speed = max(VERT_SPEED_RANGE[0], min(VERT_SPEED_RANGE[1], self.vert_speed * (0.5 + 0.5 * ratio)))

    def face_tree(self) -> bool:
        """Face away from the route (`W`). Returns whether a key was pressed."""
        if self.facing == "forward":
            return False
        self.hold("forward", TAP_S)
        return True

    def drag_yaw_deg(self, deg: float, *, damped: bool, ppd_override: float | None = None) -> int:
        if deg == 0.0:
            return 0
        ppd = self.yaw_cal.px_per_deg if self.yaw_cal.px_per_deg is not None else ppd_override
        if ppd is not None:
            gain = lr.YAW_ALIGN_DAMPING if damped else 1.0
            step_deg = max(-lr.YAW_TURN_STEP_MAX_DEG, min(lr.YAW_TURN_STEP_MAX_DEG, float(deg) * gain))
            dx = int(round(step_deg * ppd))
            if damped:
                cap = max(220, int(round(lr.YAW_TURN_STEP_MAX_DEG * ppd)))
                dx = max(-cap, min(cap, dx))
                min_dx = max(6, min(16, int(round(1.0 * ppd))))
                if abs(dx) < min_dx:
                    dx = min_dx if deg >= 0.0 else -min_dx
        else:
            dx = int(round(float(deg) * lr.YAW_UNSCALED_ALIGN_PX_PER_DEG))
            dx = max(-lr.YAW_PROBE_DX, min(lr.YAW_PROBE_DX, dx))
            if damped and abs(dx) < 12:
                dx = 12 if deg >= 0.0 else -12
        lr.drag_yaw(self.runtime, self.adapter, dx)
        self.runtime.sleep(lr.YAW_CAMERA_SETTLE_S)
        return dx

    def align_grid_yaw(self, *, max_iters: int = 6, tol_deg: float = 4.0) -> float | None:
        """Closed-loop grid yaw alignment (`(-45, 45]` deg) with online sensitivity adaptation."""
        return lr.align_camera_to_line(
            self.runtime,
            self.adapter,
            max_iters=max_iters,
            tol_deg=tol_deg,
            yaw_calibration=self.yaw_cal,
            skew_fn=_side_grid_skew,
        )

    def quarter_turn(self, k: int) -> None:
        """Camera `k * 90` deg (+1 right, -1 left) with closed-loop sensitivity adaptation, then pitched top-down."""
        lr.turn_quarter(
            self.runtime,
            self.adapter,
            int(k),
            yaw_calibration=self.yaw_cal,
            skew_fn=_side_grid_skew,
        )


class _Stop(Exception):
    def __init__(self, ok: bool, reason: str, message: str | None = None) -> None:
        super().__init__(reason)
        self.ok = ok
        self.reason = reason
        self.message = message


def clear_view(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    net_guard: NetworkReconnectGuard,
    frame: Frame,
) -> Frame | None:
    """The frame without a popup in front; `None`: the connection was just restored."""
    match net_guard.check_and_recover(runtime, frame, adapter=adapter, require_visual_hint=True):
        case NetworkOk():
            pass
        case NetworkRecovered():
            return None
        case NetworkFatal() | NetworkStopped():
            raise _Stop(False, "network_disconnected")
        case _ as unreachable:
            assert_never(unreachable)
    if (
        vision.tool_tab_ready
        and not vision.is_tool_visible(frame, runtime=runtime)
        and callable(getattr(runtime, "ocr", None))
    ):
        cleared, refreshed = dismiss_blocking_popup(runtime, frame)
        if cleared and refreshed is not None:
            return refreshed
    return frame


class _SideRoute:
    past_end_reasons: tuple[str, ...] = ("none",)  # What the road ahead reads as when its end was walked past.
    return_tries = 6

    def __init__(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: TreeChoppingVision,
        options: SideRouteOptions,
        *,
        food_vision: FoodVision | None = None,
        pickup_detector: PickupDetector | None = None,
        dialogue_detector: DialogueDetector | None = None,
        reconnect_guard: NetworkReconnectGuard | None = None,
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.vision = vision
        self.opt = options
        self.ahead = options.ahead
        scale_fn = lambda: getattr(runtime, "capture_horizontal_scale", 1.0)  # noqa: E731
        self.food_vision = food_vision or FoodVision(horizontal_scale_fn=scale_fn)
        self.pickup_detector = pickup_detector
        if self.pickup_detector is None and options.pickup_hold_s is not None:
            self.pickup_detector = PickupDetector(horizontal_scale_fn=scale_fn)
        self.dialogue_detector = dialogue_detector or DialogueDetector(
            horizontal_scale_fn=scale_fn,
            vertical_scale_fn=lambda: getattr(runtime, "capture_vertical_scale", 1.0),
        )
        self.net_guard = reconnect_guard or NetworkReconnectGuard()
        self.mover = _Mover(runtime, adapter, self.ahead)
        self.mover.watch = self._watch
        self.track = sv.LegTrack(self.ahead)
        self.sight: sv.SideSight | None = None
        self.trees = 0
        self.eaten = 0
        self.steps = 0
        self.chop_step = 0  # The step of the last chop.
        self.corners = 0
        # Ground shift while walking.
        self.prev: Frame | None = None
        self.prev_tiles: list[tuple[float, float]] | None = None
        self.vo_bad = 0
        self.vo_good = 0
        self.vo_good_px = 0.0
        self.vo_tile = 0  # Frames measured on the tiles (a screen prompt pulled the whole-frame shift to zero).
        self.walk_dir = 0
        self.walk_turn_s = 0.0
        self.walk_from: tuple[float, _LastMove | None] | None = None
        self.no_tile_px = 0.0  # Travel measured since a tile was last seen.
        self.walk_mark: tuple[sv.LegTrack | None, float] = (None, 0.0)  # Where that count last read `walked`.
        # Decision state.
        self.last_skew: float | None = None
        self.last_rail = 0.0
        self.yaw_flips = 0
        self.stuck = 0
        self.turn_d = 0.0
        self.end_waits = 0
        self.end_wait_kept = False  # This frame stood still to see the end again (so `end_waits` carries on).
        self.align_tries = 0
        self.corner_tries = 0
        self.pending_turn: tuple[sv.LegTrack, sv.EndRec, int] | None = None
        self.turn_bad = 0
        self.no_road = 0

    # --- Logging ------------------------------------------------------------------------------------------------
    def log(self, text: str, *, show: bool = False) -> None:
        self.runtime.log(text, detail=not show)

    # --- Looking ------------------------------------------------------------------------------------------------
    def capture(self) -> Frame:
        frame = self.runtime.capture()
        if frame is None:
            raise _Stop(False, "empty_frame", "没有拿到游戏画面，自动砍树停止。")
        return frame

    def _watch(self) -> None:
        """A capture while a direction key is held: measure the ground shift. A failed capture is skipped."""
        try:
            frame = self.runtime.capture(stop_on_bad_frame=False)
        except NavigationError:
            raise
        except Exception:
            if self.runtime.stopped:
                raise
            return
        if frame is not None:
            self.vo(frame, sv.see(frame))

    def vo(self, frame: Frame, sight: sv.SideSight | None = None) -> None:
        """Add how far the ground moved since the previous frame. Two measures: phase correlation on the whole frame,
        and the tiles beside the road. A screen-fixed prompt pulls the first toward zero; when the two disagree and the
        first is near zero or points the wrong way, the tiles win."""
        tiles = [] if sight is None else [(t.x, t.y) for t in sight.tiles_on(1) if t.kind == "full"]
        if self.prev is not None:
            try:
                dx, _dy, r = sv.ground_shift(self.prev, frame)
            except Exception:
                dx, r = 0.0, 0.0
            dt = sv.tile_shift(self.prev_tiles, tiles, self.walk_dir) if self.prev_tiles is not None else None
            if dt is not None and (r < VO_MIN_R or (abs(dx - dt) > VO_TILE_DISAGREE_PX
                                                     and (abs(dx) < VO_TILE_DISAGREE_PX or dx * self.walk_dir > 0))):
                dx, r = dt, 1.0
                self.vo_tile += 1
            if r >= VO_MIN_R:
                self.track.moved(-dx)
                self.vo_good += 1
                self.vo_good_px += abs(dx)
            else:
                self.vo_bad += 1
        self.prev = frame
        self.prev_tiles = tiles

    def break_vo(self) -> None:
        """The view did not just slide (camera turned, a step up / down, a helper moved): do not compare with it."""
        self.prev = None
        self.prev_tiles = None
        self.walk_from = None

    def look(self, frame: Frame | None = None) -> tuple[Frame, sv.SideSight]:
        frame = self.capture() if frame is None else frame
        self.sight = sv.see(frame)
        self.vo(frame, self.sight)
        self.walk_dir = 0
        return frame, self.sight

    def skew(self, sight: sv.SideSight | None) -> float | None:
        if sight is None or sight.road is None:
            return None
        return sv.skew_from_side_slope(sight.road.k)

    def align_yaw(self, max_iters: int = 5) -> sv.SideSight | None:
        sight = None
        prev_sk: float | None = None
        last_dx: int | None = None
        local_ppd: float | None = None
        yaw_cal = getattr(self.mover, "yaw_cal", None)
        for _ in range(max_iters):
            if self.runtime.stopped:
                break
            _, sight = self.look()
            sk = self.skew(sight)
            if sk is None:
                break
            if prev_sk is not None and last_dx is not None and isinstance(yaw_cal, lr.YawSensitivity):
                step_deg = lr.unwrap_yaw_step_deg(prev_sk, sk, last_dx)
                yaw_cal.record(last_dx, step_deg)
                if (
                    yaw_cal.px_per_deg is None
                    and float(last_dx) * step_deg > 0.0
                    and abs(step_deg) >= lr.YAW_LOCAL_SAMPLE_MIN_DEG
                ):
                    est = abs(float(last_dx)) / abs(step_deg)
                    if lr.YAW_MIN_PX_PER_DEG <= est <= lr.YAW_MAX_PX_PER_DEG:
                        local_ppd = est
            prev_sk = sk
            if abs(sk) <= YAW_ALIGN_DEG:
                break
            if isinstance(self.mover, _Mover):
                last_dx = self.mover.drag_yaw_deg(sk, damped=True, ppd_override=local_ppd)
            else:
                self.mover.drag_yaw_deg(sk, damped=True)
                last_dx = None
            self.break_vo()
        self.break_vo()
        return sight

    # --- Start --------------------------------------------------------------------------------------------------
    def equip(self) -> None:
        if not ensure_axe_equipped(self.runtime, self.adapter, self.vision):
            raise _Stop(False, "axe_equip_failed", "没能切换到斧头，自动砍树停止。")

    def startup(self) -> None:
        rt = self.runtime
        self.equip()
        lr.pitch_to_top_down(rt, self.adapter, steps=4, dy_step=180)
        frame = self.capture()
        viewport = getattr(rt, "viewport", None)
        if viewport is not None and float(getattr(viewport, "aspect_dev", 1.0)) > 1.0 + RATIO_TOLERANCE:
            # A 21:9 capture is squeezed into 1280x720: tiles and the road no longer have the sizes read here.
            raise _Stop(False, "unsupported_aspect", "侧向平移暂只支持 16:9 或 16:10 的游戏画面，请调整游戏窗口。")
        lr.ensure_walk_mode(rt, self.adapter, frame)
        tc._save_trace_snapshot("side_00_start", frame)
        sight = sv.see(frame)
        self.log(f"侧向平移启动画面：{self.sight_log(sight)}")
        for _ in range(4):
            if self._side_start_ok(sight):
                break
            if sv.forward_road(frame):
                # Still the forward view (the road runs up the screen from the feet): turn the camera to the trees.
                k = -1 if self.opt.tree_side == "left" else +1
                self.log(f"路朝屏幕上方延伸（镜头朝前），镜头向{'左' if k < 0 else '右'}转 90°，让树到屏幕上方。", show=True)
                self.mover.quarter_turn(k)
                break
            # Camera at an angle: straighten it on the road grid (+-45 deg), then look again (it may now face forward).
            yaw = _estimate_side_route_yaw_deg(frame)
            if yaw is None or abs(yaw) <= 4.0:
                break
            self.log(f"镜头与路网偏 {yaw:+.1f}°，先转正。")
            if isinstance(self.mover, _Mover):
                self.mover.align_grid_yaw(max_iters=6, tol_deg=4.0)
            else:
                self.mover.drag_yaw_deg(yaw, damped=False)
            frame = self.capture()
            sight = sv.see(frame)
        self.break_vo()
        sight = self.align_yaw(6)
        if sight is not None:
            self.track.observe(sight, 0)
        self._infer_start_tile()
        self.log(f"摆正后：{self.sight_log(sight)}")
        if sight is None or sight.road is None:
            raise _Stop(False, "no_start_line", (
                "侧向平移：脚下没认出横着的路（土-白线-土），停止。请站在路线起点的白线上，把镜头转到树在屏幕上方"
                f"（白线从角色脚下向屏幕{'右' if self.ahead > 0 else '左'}边延伸），再开始任务。"
            ))
        e = sight.road.end("right" if self.ahead > 0 else "left")
        if e.x is None or abs(e.x - sv.OX) < TURN_AHEAD_PX and e.reason == "stop":
            self.nothing_ahead(sight.road)

    def nothing_ahead(self, road: sv.SideRoad) -> None:
        """The road at the start does not go on the way to walk."""
        del road
        raise _Stop(False, "nothing_ahead", (
            f"侧向平移：脚下的路没有往屏幕{'右' if self.ahead > 0 else '左'}边延伸，"
            "请确认「行走方式」里树在哪一侧和镜头方向。"
        ))

    def _infer_start_tile(self) -> None:
        """The start tile is under the character: the nearest visible tiles on both sides two spacings apart (the
        row's own spacing) put one in between. Recorded so it is not walked back to later (a wrong guess costs one
        swing)."""
        tr = self.track
        us = sorted(r.u for r in tr.tiles)
        left = [u for u in us if u < tr.s - 60.0]
        right = [u for u in us if u > tr.s + 60.0]
        if not left or not right:
            return
        a, b = left[-1], right[0]
        gaps = [y - x for x, y in zip(us, us[1:]) if not (x == a and y == b)]
        if len(gaps) < 2:
            return
        p = float(sorted(gaps)[len(gaps) // 2])
        mid = (a + b) / 2.0
        if abs((b - a) - 2 * p) <= 0.15 * p and abs(mid - tr.s) <= 80.0:
            tr.tiles.append(sv.TileRec(mid, 2, kinds="i"))
            tr.tiles.sort(key=lambda r: r.u)
            self.log(f"起点脚下被角色挡住的地方，左右两块砖隔两个间距（{b - a:.0f}px / {p:.0f}px），记一块砖在 {mid - tr.s:+.0f}px。")

    def _side_start_ok(self, sight: sv.SideSight) -> bool:
        """Side view: a horizontal road at the feet that goes on ahead (not just a stub across the feet)."""
        if sight is None or sight.road is None or abs(sight.road.deg) > 14.0:
            return False
        e = sight.road.end("right" if self.ahead > 0 else "left")
        return e.x is not None and (e.reason == "edge" or abs(e.x - sv.OX) >= TURN_AHEAD_PX)

    @staticmethod
    def sight_log(sight: sv.SideSight | None) -> str:
        if sight is None or sight.road is None:
            return "路=无"
        r = sight.road

        def end(e: sv.RoadEnd) -> str:
            if e.x is None:
                return e.reason
            tag = {"edge": "边", "stop": "断", "hidden": "挡", "none": "无"}.get(e.reason, e.reason)
            return f"{e.x - sv.OX:+.0f}{tag}" + (("↑" if e.turn == "up" else "↓") if e.turn else "")

        tiles = ",".join(f"{t.x - sv.OX:+.0f}{'' if t.kind == 'full' else 'p'}" for t in sight.tiles_on(1)) or "-"
        return (f"路dy={r.dy:+.0f} 偏={r.deg:+.1f}° 左={end(r.left)} 右={end(r.right)}"
                + (f" 脚下竖路={'/'.join(r.feet_turn)}" if r.feet_turn else "") + f" 砖=[{tiles}] {sight.ms:.0f}ms")

    # --- Checks every step -----------------------------------------------------------------------------------------
    def clear_view(self, frame: Frame) -> Frame | None:
        shown = clear_view(self.runtime, self.adapter, self.vision, self.net_guard, frame)
        if shown is None:
            self.log("网络恢复后重新对正镜头。", show=True)
            lr.pitch_to_top_down(self.runtime, self.adapter, steps=4, dy_step=180)
            self._new_leg()
            self.align_yaw(6)
        return shown

    def guards(self, frame: Frame) -> Frame | None:
        rt = self.runtime
        shown = self.clear_view(frame)
        if shown is None:
            return None
        frame = shown
        if tc._has_vitality_exhausted_toast(rt, frame):
            raise _Stop(True, "vitality_exhausted", f"检测到「联机生机值已耗尽」提示，自动砍树停止（共 {self.trees} 处）。")
        ok, eaten, after = tc._ensure_stamina(
            rt, self.adapter, self.vision, self.food_vision, frame,
            auto_eat=self.opt.auto_eat, dialogue_detector=self.dialogue_detector,
        )
        self.eaten += int(eaten)
        if not ok:
            raise _Stop(True, "no_stamina", f"体力不足且没有可吃的食物，自动砍树停止（共 {self.trees} 处）。")
        return after

    def _new_leg(self) -> None:
        """Forget what was read and tried on the leg so far: the position on it is not known any more."""
        self.track = sv.LegTrack(self.ahead)
        self.walk_mark = (self.track, 0.0)
        self.pending_turn = None
        self.turn_bad = 0
        self.turn_d = 0.0
        self.no_road = 0
        self.last_skew = None
        self.yaw_flips = 0
        self.last_rail = 0.0
        self.stuck = 0
        self.align_tries = 0
        self.corner_tries = 0
        self.end_waits = 0
        self.break_vo()

    # --- Main loop ----------------------------------------------------------------------------------------------
    def run(self) -> tc.TreeChoppingResult:
        self.log(
            f"白线路线 · 侧向平移：树在前进方向{'左' if self.ahead > 0 else '右'}侧，按 {'D' if self.ahead > 0 else 'A'} 沿路走；"
            f"{tc.chop_plan_zh(self.opt.chop_hits, self.opt.chop_interval_s, self.opt.chop_hold_s)}。",
            show=True,
        )
        tc._reset_trace_sequence()
        try:
            self.startup()
            while not self.runtime.stopped:
                self.step()
                budget = self.opt.max_steps_without_tree
                if self.steps - self.chop_step >= budget:
                    # Logs the same message as the forward walk; the result is built below like every other stop.
                    tc._steps_without_tree_stop(self.runtime, budget, self.trees, self.steps, self.eaten)
                    raise _Stop(False, "steps_without_tree")
        except _Stop as stop:
            if stop.message:
                self.log(stop.message, show=True)
            return self._result(stop.ok, stop.reason)
        return self._result(False, "stopped")

    def _result(self, ok: bool, reason: str) -> tc.TreeChoppingResult:
        self.log(f"侧向平移结束：{reason}，砍了 {self.trees} 处，共 {self.steps} 步，吃了 {self.eaten} 次，"
                 f"走路速度 {self.mover.lat_speed:.0f} px/s。")
        return tc.TreeChoppingResult(ok, self.trees, self.steps, self.eaten, reason)

    def step(self) -> None:
        shot = self.capture()
        frame = self.guards(shot)
        if frame is None:
            self.break_vo()
            return
        if frame is not shot:
            self.break_vo()  # The view changed during the checks (ate, closed a popup).
        if self.opt.pickup_on_move and self.walk_from is not None:
            tc.pickup_on_walk_frame(self.runtime, self.adapter, self.pickup_detector, frame)
        self.steps += 1
        _, sight = self.look(frame)
        self._learn_speed()
        info = self.track.observe(sight, self.steps)
        self._count_walked()
        if any(t.last_step == self.steps for t in self.track.tiles):
            self.no_tile_px = 0.0
        elif self.no_tile_px > NO_TILE_STOP_PX:
            raise _Stop(True, "no_more_trees",
                        f"侧向平移：走了 {self.no_tile_px / 100:.0f} 格都没看到砍树点，按路线走完处理（共砍了 {self.trees} 处）。")
        tc._save_trace_step(self.steps, frame)
        decision = self.decide()
        fix = f" 校正{info['fix']:+.0f}" if info.get("fix") else ""
        self.log(f"#{self.steps:03d} {self.sight_log(self.sight)} | {self.track.summary()}{fix}"
                 f"{f' 平移量缺{self.vo_bad}帧' if self.vo_bad else ''}{f' 靠砖量{self.vo_tile}帧' if self.vo_tile else ''}"
                 f" → {decision}")

    def _learn_speed(self) -> None:
        """After a walk: frames whose shift could not be measured (open snow has no texture) are filled in at the
        measured frames' speed; with all frames measured, the walked distance calibrates the walking speed."""
        if self.walk_from is None:
            return
        s0, last = self.walk_from
        self.walk_from = None
        if last is None:
            return
        moved = abs(self.track.s - s0)
        if self.vo_bad:
            est = last.route_px * self.ahead
            sign = 1.0 if est >= 0 else -1.0
            if self.vo_good:
                add = min(self.vo_good_px / self.vo_good * self.vo_bad, max(0.0, abs(est) * 1.2 - moved))
            else:
                add = max(0.0, abs(est) - moved)
            if add > 0:
                self.track.moved(sign * add)
            return
        self.stuck = self.stuck + 1 if last.seconds >= STUCK_MIN_S and moved < STUCK_PX else 0
        if last.seconds < LEARN_MIN_S or moved < LEARN_MIN_FRAC * abs(last.route_px):
            return  # Blocked (snowball, dropped item): learning from it would make the next walk overshoot.
        # A walk that first turned the character (after a chop or a camera turn) counts without the turn.
        turn_s = self.walk_turn_s if last.turned else 0.0
        sample = (moved - tc.STAND_LATERAL_GLIDE_PX) / max(0.05, last.seconds - tc.WALK_DEAD_S - turn_s)
        old = self.mover.lat_speed
        new = 0.7 * old + 0.3 * sample
        new = max(old * (1 - LEARN_MAX_STEP), min(old * (1 + LEARN_MAX_STEP), new))
        self.mover.lat_speed = max(LAT_SPEED_RANGE[0], min(LAT_SPEED_RANGE[1], new))

    def _count_walked(self) -> None:
        """Add the travel measured since the last step (ground shift, not the walks asked for) to `no_tile_px`:
        blocked on a road without tiles, the character does not run up the count."""
        tr = self.track
        base = self.walk_mark[1] if self.walk_mark[0] is tr else 0.0
        self.no_tile_px += max(0.0, tr.walked - base)
        self.walk_mark = (tr, tr.walked)

    def walk(self, px: float) -> None:
        """Walk `px` along the screen (right positive). Forward walks stop short of a tile seen only once."""
        tr = self.track
        if px * self.ahead > 0:
            pend = [tr.fwd(r.u) for r in tr.tiles if r.n < 2 and not r.chopped and tr.fwd(r.u) > UNSURE_LOOK_PX + 40]
            if pend:
                px = self.ahead * min(abs(px), min(pend) - UNSURE_LOOK_PX)
        s0 = tr.s
        self.vo_bad = self.vo_good = self.vo_tile = 0
        self.vo_good_px = 0.0
        self.walk_dir = 1 if px > 0 else -1 if px < 0 else 0
        mv_key = self.mover.fwd_key if px * self.ahead >= 0 else self.mover.back_key
        self.walk_turn_s = self.mover.turn_cost(mv_key)
        self.mover.walk(px * self.ahead)
        if self.mover.interrupted:
            # Paused mid-press (the game window left the front): how far it went is unknown, so neither fill in
            # unmeasured frames nor calibrate from it; the next frame starts a fresh ground-shift comparison.
            self.break_vo()
            self.log("这一步按键途中任务暂停（游戏窗口不在前台），不用它估算位移、不拿它校准走路速度。")
        else:
            self.walk_from = (s0, self.mover.last)
        self.mover.settle(0.06)

    def next_tile(self, stop: sv.EndRec | None) -> sv.TileRec | None:
        return self.track.target(stop, BACK_PX)

    def at_end(self, left_px: float) -> str:
        """The road ends `left_px` ahead."""
        del left_px
        raise _Stop(True, "route_end", f"侧向平移：走到路线尽头，砍了 {self.trees} 处，完成。")

    def decide(self) -> str:
        self.end_wait_kept = False
        decision = self._decide()
        if not self.end_wait_kept:
            self.end_waits = 0
        return decision

    def _decide(self) -> str:
        sight = self.sight
        tr = self.track
        mv = self.mover
        road = sight.road if sight is not None else None
        # 0. No road at the feet.
        if sight is None or road is None:
            self.no_road += 1
            if self.pending_turn is not None:
                return self._verify_turn(False)
            # A confirmed corner close ahead: the character most likely hides the short leg up to it.
            stop = tr.stop_at()
            if stop is not None and stop.kind != "stop" and -60.0 <= tr.fwd(stop.u) <= BLIND_CORNER_PX \
                    and self.no_road <= LOST_STOP + 2:
                d = stop.u - tr.s
                if abs(d) <= 2 * CORNER_TOL_PX:
                    self.no_road = 0
                    return self.turn(stop)
                self.walk(d)
                return f"脚下的路看不清（多半被角色挡住），按记下的拐角走 {d * self.ahead:+.0f}px"
            if self.no_road >= LOST_STOP:
                raise _Stop(False, "line_lost",
                            f"侧向平移：连续 {self.no_road} 步认不出脚下的路，停止（共砍了 {self.trees} 处）。"
                            "请确认角色站在白线路上、镜头没被挡住。")
            mv.settle(0.2)
            return "脚下没认出路，停一下再看"
        self.no_road = 0

        # 1. Camera yawed. Overshooting back and forth (something skews the road's slope): halve; after three, leave it.
        sk = self.skew(sight)
        if sk is not None and abs(sk) > YAW_TOL_DEG:
            flip = self.last_skew is not None and sk * self.last_skew < 0
            self.yaw_flips = self.yaw_flips + 1 if flip else 0
            self.last_skew = sk
            if self.yaw_flips < YAW_FLIP_GIVEUP:
                mv.drag_yaw_deg(sk * (0.5 if flip else 1.0), damped=True)
                self.break_vo()
                return f"镜头偏 {sk:+.1f}°，回正{'（来回过头，减半）' if flip else ''}"
            self.yaw_flips = 0
            self.last_skew = None
        else:
            self.last_skew = None
            self.yaw_flips = 0

        # 2. Just turned: the road at the feet must go on ahead.
        if self.pending_turn is not None:
            e = road.end("right" if self.ahead > 0 else "left")
            ok = e.x is not None and abs(e.x - sv.OX) >= TURN_AHEAD_PX or e.reason == "edge"
            return self._verify_turn(ok)

        # 3. Off the road (looser right after overshooting the other way).
        tol = RAIL_TOL_PX if not (self.last_rail and self.last_rail * road.dy < 0) else RAIL_FLIP_TOL_PX
        if abs(road.dy) > tol:
            mv.vertical(-road.dy, hi=0.45)
            mv.settle(0.08)
            self.break_vo()
            self.last_rail = road.dy
            return f"路离脚 {road.dy:+.0f}px，上下回正"
        self.last_rail = 0.0

        # 4. Tiles.
        stop = tr.stop_at()
        tgt = self.next_tile(stop)
        if tgt is not None:
            d = tgt.u - tr.s
            if abs(d) <= ALIGN_TOL_PX or (self.align_tries >= ALIGN_TRIES and abs(d) <= ALIGN_ACCEPT_PX) \
                    or (self.stuck >= STUCK_TRIES and abs(d) <= STUCK_CHOP_PX):
                if self.stuck >= STUCK_TRIES and abs(d) > ALIGN_TOL_PX:
                    self.log(f"按了方向键走不动（被挡住），离砖 {d:+.0f}px，挥斧会自动对准最近的树，就在这里砍。")
                self.align_tries = 0
                self.stuck = 0
                return self.chop(tgt, d)
            if abs(d) <= 2 * ALIGN_ACCEPT_PX:
                self.align_tries += 1
                if self.align_tries > ALIGN_TRIES + 2:
                    tgt.chopped = True
                    self.align_tries = 0
                    self.log(f"对不准砖（{d:+.0f}px），跳过这一块。", show=True)
                    return f"对不准砖 {d:+.0f}px，跳过"
            self.walk(max(-WALK_CAP_PX, min(WALK_CAP_PX, d)))
            return f"走向砖 {d * self.ahead:+.0f}px"
        self.align_tries = 0

        # 5. Corner or end.
        if stop is not None:
            d = stop.u - tr.s
            if stop.kind == "stop":
                reason, far = tr.ahead_end(sight)
                goes_on = reason == "edge" or (far is not None and far > tr.fwd(stop.u) + sv.PASS_MARGIN_PX)
                if tr.fwd(stop.u) <= END_NEAR_PX and stop.seen >= END_CONFIRM and not goes_on:
                    return self.at_end(tr.fwd(stop.u))
                if goes_on and tr.fwd(stop.u) <= END_NEAR_PX:
                    # This frame sees the road running on past that end (a shadow across the road read as its end).
                    self.walk(CREEP_PX * self.ahead)
                    return f"记下的尽头 {tr.fwd(stop.u):+.0f}px，这一帧路还往前，慢慢走 {CREEP_PX:.0f}px"
                if tr.fwd(stop.u) > END_NEAR_PX - 40:
                    self.walk(max(-WALK_CAP_PX, min(WALK_CAP_PX, d - (END_NEAR_PX - 60) * self.ahead)))
                    return f"走近尽头 {tr.fwd(stop.u):+.0f}px"
                self.end_waits += 1
                if self.end_waits > END_WAIT_MAX:
                    # Several frames standing still and the end not seen again (most likely a corner right beside the box): move on a bit.
                    self.end_waits = 0
                    self.walk(CREEP_PX * self.ahead)
                    return f"尽头 {tr.fwd(stop.u):+.0f}px 连着几帧都没再看到，往前挪 {CREEP_PX:.0f}px 再看"
                self.end_wait_kept = True
                mv.settle(0.15)
                return f"尽头 {tr.fwd(stop.u):+.0f}px，再看一眼"
            # Blocked on the way, with the vertical road that way right at the feet: the corner is here.
            if self.stuck >= STUCK_TRIES and stop.kind in road.feet_turn and abs(d) <= 3 * CORNER_TOL_PX + 60:
                self.stuck = 0
                self.corner_tries = 0
                self.log("往拐角走时走不动了，脚下就是往那边拐的竖路，在这里转弯。")
                return self.turn(stop)
            # The vertical road at the feet places the corner better than the distance walked.
            fx = road.feet_x.get(stop.kind) if stop.kind in road.feet_turn else None
            if fx is not None and abs(d) <= 3 * CORNER_TOL_PX + 60:
                dx = fx - sv.OX
                if abs(dx) <= CORNER_TOL_PX or self.corner_tries >= CORNER_TRIES:
                    self.corner_tries = 0
                    return self.turn(stop)
                self.corner_tries += 1
                stop.u = tr.s + dx
                self.walk(dx)
                return f"脚下的竖路差 {dx * self.ahead:+.0f}px，对准拐角"
            if abs(d) <= 2 * CORNER_TOL_PX:
                stop.looks += 1
                if stop.looks > CORNER_LOOKS:
                    self.corner_tries = 0
                    return self.turn(stop)
            if abs(d) <= CORNER_TOL_PX:
                # There, but no vertical road at the feet yet (a corner seen from afar reads short): a bit further.
                if self.corner_tries >= CORNER_TRIES:
                    self.corner_tries = 0
                    return self.turn(stop)
                self.corner_tries += 1
                self.walk(CORNER_NUDGE_PX * self.ahead)
                return f"到了拐角，脚下还没看到往{'上' if stop.kind == 'up' else '下'}的路，再往前挪 {CORNER_NUDGE_PX:.0f}px"
            go = d - CORNER_SHORT_PX * self.ahead if abs(d) > 2 * CORNER_SHORT_PX else d
            self.walk(max(-CORNER_WALK_CAP_PX, min(CORNER_WALK_CAP_PX, go)))
            return f"走向{'上' if stop.kind == 'up' else '下'}拐的拐角 {d * self.ahead:+.0f}px"
        self.corner_tries = 0

        # 6. A corner seen once not far ahead: walk there and look again, not past it. One the road was seen running
        #    on past (overruled) is not walked back to, and one stood on for a few frames without seeing it again
        #    is left: walking on, a real corner is seen again and confirmed, a misread one is passed.
        unsure = [e for e in tr.ends if e.unsure and e.kind != "stop" and e.looks < UNSURE_LOOKS
                  and -150.0 <= tr.fwd(e.u) <= CRUISE_PX + 100.0]
        if unsure:
            e = min(unsure, key=lambda r: abs(tr.fwd(r.u)))
            d = e.u - tr.s
            if abs(d) <= CORNER_TOL_PX:
                e.looks += 1
                mv.settle(0.15)
                return (f"脚下像是{'上' if e.kind == 'up' else '下'}拐的拐角（只看到一次），"
                        f"停一下再看（{e.looks}/{UNSURE_LOOKS}）")
            self.walk(max(-WALK_CAP_PX, min(WALK_CAP_PX, d)))
            return f"走向只看到一次的拐角 {d * self.ahead:+.0f}px，再看一眼"

        # 7. Nothing ahead: walk on; slower when the road ahead is covered or broken not far off.
        reason, far = tr.ahead_end(sight)
        if far is None and reason in self.past_end_reasons and any(
            r.kind == "stop" and not r.overruled and -PAST_END_PX <= tr.fwd(r.u) <= -sv.BEHIND_OK_PX for r in tr.ends
        ):
            # Close to the last tree the end shows only once or twice before the character hides it.
            return self.at_end(0.0)
        if reason in ("hidden", "stop", "none") and (far is None or far < CRUISE_PX + 100):
            step = CREEP_PX if far is None or far < 160 else max(CREEP_PX, far - 120)
            self.walk(step * self.ahead)
            return f"前面的路{'被挡住' if reason == 'hidden' else '断开'}（{'-' if far is None else f'{far:.0f}px'}），慢慢走 {step:.0f}px"
        self.walk(CRUISE_PX * self.ahead)
        return f"往前走 {CRUISE_PX:.0f}px"

    # --- Turning ------------------------------------------------------------------------------------------------
    def turn(self, corner: sv.EndRec) -> str:
        k = (-1 if corner.kind == "up" else +1) * self.ahead
        self.corners += 1
        self.stuck = 0
        self.turn_d = corner.u - self.track.s
        self.log(f"第 {self.corners} 个拐角：路向屏幕{'上' if corner.kind == 'up' else '下'}方拐，镜头{'左' if k < 0 else '右'}转 90°。",
                 show=True)
        self.pending_turn = (self.track, corner, k)
        self.turn_bad = 0
        self.mover.quarter_turn(k)
        self._facing_after_turn(k)
        self.break_vo()
        self.track = sv.LegTrack(self.ahead)
        self.walk_mark = (self.track, 0.0)
        self.align_yaw(6)
        return f"转弯 k={k:+d}"

    def _facing_after_turn(self, k: int) -> None:
        """The camera turned 90 deg, so did the character's facing on screen: the next strafe turns it first."""
        cw = {"right": "forward", "forward": "left", "left": "backward", "backward": "right"}
        ccw = {v: key for key, v in cw.items()}
        f = self.mover.facing
        if f is not None:
            self.mover.facing = (cw if k > 0 else ccw)[f]

    def _verify_turn(self, ok: bool) -> str:
        if ok:
            self.pending_turn = None
            self.turn_bad = 0
            self.mover.settle(0.02)
            return "转弯后脚下的路往前延伸，转对了"
        self.turn_bad += 1
        if self.turn_bad < TURN_VERIFY_FRAMES:
            self.mover.settle(0.2)
            return "刚转完弯，脚下的路没往前延伸，再看一眼"
        assert self.pending_turn is not None
        old, corner, k = self.pending_turn
        self.pending_turn = None
        self.turn_bad = 0
        self.log(f"转弯后连续 {TURN_VERIFY_FRAMES} 帧脚下的路都没往前延伸：第 {self.corners} 个拐角是误认，镜头转回来。",
                 show=True)
        self.corners -= 1
        self.stuck = 0
        self.mover.quarter_turn(-k)
        self._facing_after_turn(-k)
        self.break_vo()
        if abs(self.turn_d) <= 2 * CORNER_TOL_PX + 20:
            old.veto(corner)  # Turned right on it and no road went on: that corner was misread.
        else:
            self.log(f"刚才转弯时离拐角还有 {self.turn_d * self.ahead:+.0f}px（不是在拐角上转的），拐角留着。")
        self.track = old
        self.walk_mark = (old, old.walked)
        self.align_yaw(6)
        return f"转回来 k={-k:+d}（拐角作废）"

    # --- Chopping -----------------------------------------------------------------------------------------------
    def chop(self, tile: sv.TileRec, d: float) -> str:
        mv = self.mover
        self.stuck = 0
        # One step toward the tile (the road's tree-side edge also reaches, but on the tile is surer). A standing
        # character first turns in place to the key's direction, then walks; a moving one changes direction at once.
        # After a long walk the step turned first and went ~20 px; right after a short press to line up the character
        # could still be moving, and the same press went 95 px or more, into the trunk, ending in the gap beside the
        # tile (in game: 9 of 75 chops, each one followed by a wrong tile count). So a short first press (~50 px at
        # most either way), then checked corrections: one too short is corrected, one too long is never made.
        actual = mv.hold("forward", STEP_FIRST_S)
        trail = [f"W{actual:.2f}"]
        frame = None
        fix_min = STEP_FIX_MIN_S
        last_off: float | None = None
        for i in range(3):  # Up to two corrections, each checked.
            mv.settle(0.12)
            frame = self.capture()
            sg = sv.see(frame)
            off = None if sg.road is None else sg.road.dy
            trail.append("-" if off is None else f"离路{off:.0f}")
            if off is None or STEP_ON_RANGE[0] <= off <= STEP_ON_RANGE[1] or i == 2:
                break
            if last_off is not None and abs(off - last_off) < 5.0:
                fix_min += STEP_FIX_MORE_S
            last_off = off
            d2, _ = mv.vertical(STEP_ON_PX - off, lo=fix_min, hi=0.40)
            trail.append(f"{'W' if off < STEP_ON_PX else 'S'}{d2:.2f}")
        if mv.face_tree():
            trail.append("W转身")
            mv.settle(0.08)
            frame = self.capture()
        tc._save_trace_snapshot("side_chop", frame)
        self.log(f"砍树（离砖 {d:+.0f}px）：{' → '.join(trail)}")
        outcome, eaten, _ = tc._execute_chop_and_pickup(
            self.runtime, self.adapter, self.vision, self.food_vision, self.pickup_detector, self.dialogue_detector,
            ref_frame=frame, grid=None, preset=None, forced_tree_dir="north", already_facing_tree=True,
            chop_hits=self.opt.chop_hits, chop_interval_s=self.opt.chop_interval_s,
            pickup_hold_s=self.opt.pickup_hold_s, auto_eat=self.opt.auto_eat, empty_tile_probe=None,
            chop_hold_s=self.opt.chop_hold_s,
        )
        self.eaten += int(eaten)
        mv.facing = "forward"
        tile.chopped = True
        self.stuck = 0
        self.break_vo()
        if outcome == "no_stamina":
            raise _Stop(True, "no_stamina", f"体力不足且没有可吃的食物，自动砍树停止（共 {self.trees} 处）。")
        if outcome == "vitality_exhausted":
            raise _Stop(True, "vitality_exhausted", f"检测到「联机生机值已耗尽」提示，自动砍树停止（共 {self.trees} 处）。")
        if outcome == "axe_lost":
            raise _Stop(False, "axe_equip_failed", "斧头被切走了，自动砍树停止。")
        if outcome == "stopped":
            raise _Stop(False, "stopped")
        self.trees += 1
        report_tree_count(self.trees)
        self.chop_step = self.steps
        detail = tc.chop_done_zh(self.opt.chop_hits, self.opt.chop_hold_s, self.opt.pickup_hold_s)
        self.log(f"已完成第 {self.trees} 处砍树点（{detail}）。", show=True)
        self.return_to_road()
        if self.opt.max_trees and self.trees >= self.opt.max_trees:
            raise _Stop(True, "max_trees_reached", f"已达到设定的砍树数量（{self.trees} 处），自动砍树完成。")
        return "砍树"

    def road_is_above(self, looks: int) -> bool:
        """The `looks`-th look without a road in sight: whether it is up the screen. After a chop it never is."""
        del looks
        return False

    def return_to_road(self) -> bool:
        mv = self.mover
        blind = 0
        trail: list[str] = []
        prev_dy = last_cmd = None
        skip_learn = False  # The last press turned the character first or was cut by a pause.
        for _ in range(self.return_tries):
            if self.runtime.stopped:
                return False
            frame = self.capture()
            sg = sv.see(frame)
            dy = None if sg.road is None else sg.road.dy
            trail.append("无路" if dy is None else f"{dy:+.0f}")
            if dy is not None and prev_dy is not None and last_cmd is not None and not skip_learn:
                mv.learn_vertical(last_cmd, prev_dy - dy)
            if dy is not None and abs(dy) <= RETURN_TOL_PX:
                self.log(f"回到路上（{' → '.join(trail)}）。")
                self.break_vo()
                return True
            if dy is None:
                blind += 1
                up = self.road_is_above(blind)
                mv.vertical(60.0 if up else -60.0, lo=0.18, hi=0.35)
                trail.append("W" if up else "S")
                prev_dy = last_cmd = None
            else:
                dur, turned = mv.vertical(-dy, hi=0.5)
                skip_learn = turned or mv.interrupted
                trail.append(f"{'W' if dy < 0 else 'S'}{dur:.2f}")
                prev_dy, last_cmd = dy, -dy
            mv.settle(0.12)
        self.log(f"回到路上失败（{' → '.join(trail)}）。", show=True)
        self.break_vo()
        return False


def run_side_route(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    *,
    tree_side: str = "left",
    chop_hits: int = tc.DEFAULT_CHOP_HITS,
    chop_interval_s: float = tc.DEFAULT_CHOP_INTERVAL_S,
    chop_hold_s: float = 0.0,
    pickup_hold_s: float | None = tc.DEFAULT_PICKUP_HOLD_S,
    pickup_on_move: bool = False,
    auto_eat: bool = True,
    max_trees: int = tc.DEFAULT_MAX_TREES,
    max_steps_without_tree: int = tc.DEFAULT_MAX_STEPS_WITHOUT_TREE,
    food_vision: FoodVision | None = None,
    pickup_detector: PickupDetector | None = None,
    dialogue_detector: DialogueDetector | None = None,
    reconnect_guard: NetworkReconnectGuard | None = None,
    **_forward_only: Any,
) -> tc.TreeChoppingResult:
    """Walk the white-line route sideways (see the module docstring). Settings of the forward walk that do not apply
    here (walking step, camera re-alignment, line detector, sun hours) are accepted and ignored."""
    options = SideRouteOptions(
        tree_side="right" if str(tree_side).strip().lower() == "right" else "left",
        chop_hits=max(1, int(chop_hits)),
        chop_interval_s=float(chop_interval_s),
        chop_hold_s=float(chop_hold_s),
        pickup_hold_s=pickup_hold_s,
        pickup_on_move=pickup_on_move,
        auto_eat=bool(auto_eat),
        max_trees=max(0, int(max_trees)),
        max_steps_without_tree=max(1, int(max_steps_without_tree)),
    )
    route = _SideRoute(
        runtime, adapter, vision, options,
        food_vision=food_vision, pickup_detector=pickup_detector,
        dialogue_detector=dialogue_detector, reconnect_guard=reconnect_guard,
    )
    try:
        return route.run()
    finally:
        adapter.release()
