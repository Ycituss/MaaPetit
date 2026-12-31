"""「拾取砍树掉落物」: walk the white line of an auto tree chopping route and pick up what lies beside it.

A task of its own, so that a walk that went wrong half way can go on: stand back on the line and start it again. How the
line is walked is set in the chopping task; this one has no settings.

- Right after a chopping run, in the same queue: the trees lie behind, so turn round and walk back.
- Started alone: walk the way the camera faces (sideways: against the way the chopping goes). Where the line ends right
  after the start, the drops lie the other way: turn round there.

Every walk goes one cell at a time, looks for the `[F] 拾取` prompt after each, and stops at the end of the line.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import os
import time
from typing import Any

import cv2
import numpy as np

from obsyc.custom_action import CustomAction

from obsyc.agent.action.assist.pickup_prompt import PickupDetector
from obsyc.agent.client_config import mxu_config, node_action_params
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import display_profile
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import get_inland_segmenter
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.line_contour import LineContour2DPlan, smooth_white_line_turnaround
from obsyc.agent.navigation.line_route import LineRouteNavigator, view_log
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.network_recovery import NetworkReconnectGuard
from obsyc.agent.registration import agent_action
from obsyc.agent.tree_chopping import side as sv
from obsyc.agent.tree_chopping.line import game_hour_now, observe_line_route, parse_sun_hours, set_line_segmenter
from obsyc.agent.tree_chopping.low_angle import (
    LOWANGLE_CANON_H,
    LOWANGLE_FEET_Y,
    BranchSide,
    LowAngleRouteView,
    backward_camera_turn_sign,
    observe_low_angle_route,
)
from obsyc.agent.tree_chopping.viewgen_ai import get_chop_viewgen_segmenter
from obsyc.agent.tree_chopping.vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    TreeChoppingVision,
    build_chop_hud_mask,
)
from obsyc.paths import app_root

from . import tree_chopping as tc
from . import tree_chopping_low_angle as low
from . import tree_chopping_side as side
from .tree_chopping_controls import ensure_walk_mode, hold_binding_timed

HOLD_SETTLE_S: float = 0.14
# A hold takes what lies in the 3x3 cells around the drop offered. If that one lay beside the line, drops on the other
# side are still there, but the character faces away from them now, and the game offers only what lies before it: waiting
# does not help. A tap of the key for that side turns the character there.
KEYS_AGAIN_S: float = 0.8  # After a hold it gets up first: live, the earliest taps after one hardly moved it.
OTHER_SIDE_TAP_S: float = tc.REVERSE_TURN_S  # Long enough to turn, too short to walk off the line.
PROMPT_SHOWS_S: float = 0.45  # Then wait this long for the prompt.
# The name of the drop offered shows above it, on a tag whose tip points at the drop.
DROP_NAME_ROI: tuple[int, int, int, int] = (440, 250, 390, 400)  # Around the character, up to the prompt.
DROP_NAME_TIP_PX: int = 18  # The tip is this far left of where the name ends, however long it is.
# The last this many looks together got on by fewer cells than this: blocked, or lost where the line goes.
BLOCKED_LOOKS: int = 30
BLOCKED_CELLS: float = 2.0
JUST_STARTED_CELLS: float = 3.0  # A chopping run stops up to 2.5 cells before the line's end.
# A line that closes on itself has no end. Nothing on the screen tells, but every lap goes round the same corners and is as
# long as the one before. (Where a line winds inward each lap is shorter, by 8 times the space between two windings, and
# trees stand there.) How long no drop has come says nothing: a route for over 400 trees is about 1000 cells long, with 120
# cells without a tree at one end, and started again the task may first walk along what is picked up already.
SAME_LAP_CELLS: float = 10.0  # So far apart equal laps can come out: live, lanes of 110 cells were reckoned as 109 to 119.
LONGEST_CELLS: float = 3000.0  # With a full bag it would go round forever.
# Holding `F` can walk the character over to the drop. One that cannot be picked up (a full bag, something in the way) would
# draw it back from every step on, forever. The third of the last holds to end at one spot raises the suspicion; it is
# sure when more holds right there change nothing either. Then walk on for a few looks without `F`, twice as many every
# time soon after.
ENDS_KEPT: int = 12
SPOT_HOLDS: int = 3
STAY_HOLDS: int = 3
PASS_LOOKS: int = 3
PASS_SOON_LOOKS: int = 20
SPOT_ALIKE_MIN: float = 0.22  # Views of one spot: above 0.3, even with leaves in the wind; of two: below 0.16.
SPOT_NEAR_PX: int = 16  # Drawn to the same drop again the character stops this close to where it did before...
SPOT_STILL_PX: int = 4  # ...and while it stands there the view moves no further than this (1280x720).

ROUND_CORNER_PX: float = 200.0  # Sideways: a corner this close by, fetching a drop may have led round it.
LOW_AT_END_CELLS: float = 0.3  # Low camera: closer to the line's end than this there is no walking up to it.

OTHER_WAY = "这一头就是白线尽头，掉头往另一头捡。"
ENDS: dict[str, str] = {
    "route_end": "已走到白线尽头",
    "no_more_drops": "路首尾相连，连着绕了两圈都没有掉落物",
    "too_long": f"走了 {LONGEST_CELLS:.0f} 格还没走完（多半是路首尾相连，又一直有捡不起来的掉落物，背包可能满了）",
    "blocked": f"连着 {BLOCKED_LOOKS} 步几乎没往前走（多半被挡住了，或认不准白线往哪走）",
    "line_lost": "看不到脚下的白线了",
    "no_start_line": "脚下没认出白线",
    "empty_frame": "没有拿到游戏画面",
    "network_disconnected": "网络断开，没能恢复",
}
# Where the camera has to face for the walk to go on with the rest of the line.
FACE: dict[str, str] = {
    "forward": "把镜头转到还没捡的那段白线朝屏幕上方",
    "side": "把镜头转到树在屏幕上方",
    "low_angle": "把镜头转到还没捡的那段白线从脚下伸向屏幕下方",
}
WAY_ZH: dict[str, str] = {"forward": "镜头朝前", "side": "侧向平移", "low_angle": "低俯角倒走白线"}


# --- Settings -----------------------------------------------------------------------------------------------------
def saved_walk(config: Mapping[str, Any], page_id: str | None) -> dict[str, Any]:
    """How 自动砍树 walks, as set in the client: what its options put into its params (`tasks/TreeChopping.json`).

    Of several chopping tasks: one on the page this task runs on before any other, a ticked one before the rest.
    """
    found = [
        (page.get("id") != page_id, not task.get("enabled"), task.get("optionValues") or {})
        for page in config.get("instances") or []
        for task in page.get("tasks") or []
        if task.get("taskName") == "tree_chopping"
    ]
    values = min(found, key=lambda f: f[:2])[2] if found else {}

    def chosen(option: str, default: str) -> str:
        return str((values.get(option) or {}).get("caseName") or default)

    def typed(option: str, *names: str) -> dict[str, Any]:
        entered = (values.get(option) or {}).get("values") or {}
        return {name: entered[name] for name in names if name in entered}

    route = {"route_style": chosen("TreeChopping_Route", tc.ROUTE_STYLE_LINE)}
    if route["route_style"] == tc.ROUTE_STYLE_LOW_ANGLE_BACKWARD:
        return {**route, **typed("TreeChopping_LowAnglePitchUp", "pitch_u")}
    if route["route_style"] != tc.ROUTE_STYLE_LINE:
        return dict(route)
    walk = chosen("TreeChopping_LineWalk", "forward")
    if walk.startswith("side_"):
        return {**route, "line_walk": "side", "tree_side": walk.removeprefix("side_")}
    return {**route, "line_walk": "forward", **typed("TreeChopping_SunHours", "sunrise", "sunset")}


def chopping_params(context) -> tuple[dict[str, Any], bool]:
    """The params of the chopping run before this task, or else what is set in the client. And whether it did run."""
    ran, tc.last_run = tc.last_run, None
    if ran is not None:
        return ran, True
    params = node_action_params(context, "Obsyc_TreeChopping")
    try:
        params = {**params, **saved_walk(mxu_config(app_root()) or {}, os.environ.get("OBSYC_DEBUG_INSTANCE"))}
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # Not readable: the task's defaults.
    return params, False


def walk_of(params: Mapping[str, Any]) -> str | None:
    """Which of the walks here (`WAY_ZH`) follows the line as the chopping does; `None`: it follows none."""
    style = str(params.get("route_style") or tc.DEFAULT_ROUTE_STYLE).strip().lower()
    if style == tc.ROUTE_STYLE_LOW_ANGLE_BACKWARD:
        return "low_angle"
    if style != tc.ROUTE_STYLE_LINE:
        return None
    return "side" if str(params.get("line_walk") or "").strip().lower() == "side" else "forward"


# --- Drops --------------------------------------------------------------------------------------------------------
def _offered_drop_x(runtime: Runtime, frame: Frame) -> float | None:
    """Screen x of the drop the `[F] 拾取` prompt is for."""
    for hit in runtime.ocr(roi=DROP_NAME_ROI, frame=frame, anchor="world"):
        x, _, w, h = hit.box
        if hit.score >= 0.6 and 16 <= h <= 34:
            return float(x + w - DROP_NAME_TIP_PX)
    return None


def _ground_detail(frame: Frame) -> list[tuple[Frame, Frame]]:
    """The ground left and right of the character (half size) in blocks: how each changes rightward and downward."""
    gray = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    right, down = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    for change in (right, down):
        change[build_chop_hud_mask(360, 640) > 0] = 0.0
        change[165:265, 410:] = 0.0  # The prompt.
    return [(right[y : y + 45, x : x + 155], down[y : y + 45, x : x + 155]) for y in range(100, 280, 45) for x in (115, 370)]


def _same_spot(a: list[tuple[Frame, Frame]], b: list[tuple[Frame, Frame]], within_px: int) -> bool:
    """Two `_ground_detail` were taken at one spot. (Rows of trees planted alike can look the same a few cells on.)

    The changes in both directions have to match: along itself a straight road looks the same everywhere. The median
    block decides, so that neither a notice that stays put on the screen nor something walking past does.
    """
    m = within_px // 2
    alike = [
        np.minimum(*(cv2.matchTemplate(q, p[m:-m, m:-m], cv2.TM_CCOEFF_NORMED) for p, q in zip(*blocks, strict=True)))
        for blocks in zip(a, b, strict=True)
    ]
    return float(np.median(alike, axis=0).max()) >= SPOT_ALIKE_MIN


class DropPickup:
    """The look for the `[F] 拾取` prompt after every step of a walk. Also ends a walk that gets nowhere."""

    def __init__(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        detector: PickupDetector,
        *,
        trees_both_sides: bool = True,
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.detector = detector
        self.holds = 0
        self.walked = 0.0  # Cells along the line.
        self._corners: list[tuple[int, float]] = []  # Since the last drop: which way the line turned, `walked` there.
        self._looks = 0
        self._last_look: Frame | None = None
        self._held = False  # The last look held `F`.
        self._held_at = 0.0  # When the last hold ended.
        self._trees_both_sides = trees_both_sides  # Left and right of the line, as seen on the screen.
        self._sides: set[int] = set()  # Those looked at since the last step (left -1, right 1).
        self._gone: deque[float] = deque(maxlen=BLOCKED_LOOKS)  # Cells got on in each of the last steps.
        self._ends: list[list[tuple[Frame, Frame]]] = []  # Where the last holds ended (`_ground_detail`).
        self._pass_looks = 0  # How long the last drop was passed by, and until which look.
        self._pass_until = 0

    @property
    def just_started(self) -> bool:
        """Hardly any of the line is walked yet: if it ends here, the rest lies the other way."""
        return self.walked < JUST_STARTED_CELLS

    def pick(self, frame: Frame, gone: float) -> bool:
        """Hold `F` if the prompt offers a drop here. `True`: held, get back onto the line and look again (holding it
        can walk the character over to the drop); `False`: nothing more to pick up here, walk on.

        `gone`: how many cells the walk reckons it got on along the line since the last look (backward: below 0).
        """
        self._looks += 1
        # Steps against something in the way are reckoned as well.
        gone = gone if tc._frame_ground_mad(self._last_look, frame) >= tc.STALL_MOTION_MAD_MIN else 0.0
        self._last_look = frame
        self.walked += gone
        from_drop = self._held
        self._held = self._looks > self._pass_until and self._hold(frame)
        if not self._held:
            self._sides.clear()
            if not from_drop:  # The step away from a drop does not count: one that stays draws the character back.
                self._gone.append(gone)
            self._check_progress()
            return False
        if self._drop_stays():
            soon = self._looks - self._pass_until <= PASS_SOON_LOOKS
            self._pass_looks = max(PASS_LOOKS, 2 * self._pass_looks if soon else 0)
            self._pass_until = self._looks + self._pass_looks
            self.runtime.log("这里的掉落物按了几次都捡不起来（背包满了或被挡住），先往前走。")
        return True

    def _check_progress(self) -> None:
        if len(self._gone) == BLOCKED_LOOKS and sum(self._gone) < BLOCKED_CELLS:
            raise side._Stop(False, "blocked")
        if self.walked >= LONGEST_CELLS:
            raise side._Stop(False, "too_long")

    def turned(self, quarter: int) -> None:
        """The walk followed the line round a corner: a quarter turn to the right (1) or to the left (-1). Ends the walk
        when the last two laps are the same and brought no drop: the line closes on itself, and nothing is left there."""
        self._corners.append((quarter, self.walked))
        turns, at = zip(*self._corners, strict=True)
        for n in range(4, (len(at) + 1) // 2):  # Corners in a lap.
            if abs(sum(turns[-n:])) == 4 and turns[-n:] == turns[-2 * n : -n]:
                lap, before = at[-1] - at[-1 - n], at[-1 - n] - at[-1 - 2 * n]
                if abs(lap - before) <= SAME_LAP_CELLS:
                    raise side._Stop(True, "no_more_drops")

    def _hold(self, frame: Frame) -> bool:
        if not tc.pickup_on_walk_frame(self.runtime, self.adapter, self.detector, frame, log_tag="沿线"):
            return False
        self._held_at = time.monotonic()
        self.holds += 1
        self._corners.clear()
        x = _offered_drop_x(self.runtime, frame) if self._trees_both_sides else None
        dx = 0.0 if x is None else x - PLAYER_TILE_CENTER_XY[0]
        self._sides |= {-1, 1} if abs(dx) < 0.5 * GRID_STEP_X else {-1 if dx < 0 else 1}
        self.runtime.sleep(HOLD_SETTLE_S)
        return True

    def face_other_side(self) -> None:
        """After holds for drops on one side of the line only: turn to the other side, for the next look to pick up there."""
        if len(self._sides) != 1 or self._looks < self._pass_until:
            return
        key, taken, other = ("left", "右", "左") if 1 in self._sides else ("right", "左", "右")
        self._sides = {-1, 1}
        if (lying := KEYS_AGAIN_S - (time.monotonic() - self._held_at)) > 0.0:
            self.runtime.sleep(lying)
        hold_binding_timed(self.adapter, key, OTHER_SIDE_TAP_S)
        tapped_at, waited, offered = time.monotonic(), 0.0, False
        while not offered and waited < PROMPT_SHOWS_S and not self.runtime.stopped:
            self.runtime.sleep(0.05)
            frame = self.runtime.capture()
            offered = frame is not None and tc._pickup_offered(self.runtime, self.detector, frame)
            waited = time.monotonic() - tapped_at
        self.runtime.log(
            f"捡了{taken}侧，轻点一下转向{other}侧：{waited:.2f}s 后{'出现「拾取」' if offered else '没有「拾取」，继续走'}。",
            detail=True,
        )

    def _drop_stays(self) -> bool:
        """After a hold: whether the drop cannot be picked up."""
        frame = self.runtime.capture()
        if frame is None:
            return False
        spot = _ground_detail(frame)
        self._ends = [*self._ends, spot][-ENDS_KEPT:]
        if sum(_same_spot(end, spot, SPOT_NEAR_PX) for end in self._ends) < SPOT_HOLDS:
            return False
        for _ in range(STAY_HOLDS):  # A pile gets smaller, or draws the character on to its next drop.
            if not self._hold(frame):
                return False
            frame = self.runtime.capture()
            if frame is None or not _same_spot(spot, _ground_detail(frame), SPOT_STILL_PX):
                return False
        return tc._pickup_offered(self.runtime, self.detector, frame)


# --- Facing forward -----------------------------------------------------------------------------------------------
def _walk_forward(
    runtime: Runtime,
    adapter: ForegroundInput,
    drops: DropPickup,
    next_frame: Callable[[], Frame | None],
    params: Mapping[str, Any],
    *,
    back: bool,
) -> None:
    """The camera faces along the line, `W` walks it. `back`: turn round first."""
    sunrise_h, sunset_h, _ = parse_sun_hours(params.get("sunrise"), params.get("sunset"))
    step_s = max(0.08, float(params.get("walk_step_s", tc.DEFAULT_WALK_STEP_S)))
    classic = str(params.get("line_detector") or "ai").strip().lower() == "cv"
    nav = LineRouteNavigator(
        observe=lambda frame: observe_line_route(frame, include_tiles=False),
        clock_hour_fn=lambda: game_hour_now(),
        sunrise_h=sunrise_h,
        sunset_h=sunset_h,
    )
    set_line_segmenter(None if classic else get_inland_segmenter())
    try:
        start = nav.startup(runtime, adapter, back=back)
        if not start.ok:
            raise side._Stop(False, start.reason or "no_start_line")
        if start.k_start == 2:
            nav.came_from = "north"  # The way it came lies ahead now: under a crown it is walked on, not taken for lost.
        while not runtime.stopped:
            probe, chain_before, light = nav.consume_step_context()
            frame = next_frame()
            if frame is None:
                nav.reset_after_activity(runtime, adapter)
                continue
            if drops.pick(frame, nav.pending_progress_px / GRID_STEP_Y):
                if nav.return_from_detour(runtime, adapter, first_turn_s=tc.REVERSE_TURN_S, log_tag="拾取后"):
                    drops.face_other_side()
                continue
            state = nav.observe_frame(runtime, adapter, frame, probe=probe, chain_before=chain_before, light=light)
            runtime.log(f"步{nav.grid_steps} 走了 {drops.walked:.1f} 格 {view_log(state.view)}", detail=True)
            missing = nav.handle_missing_line(runtime, adapter, state, walk_step_s=step_s)
            if missing == "lost":
                raise side._Stop(False, "line_lost")
            if missing != "ok" or nav.handle_off_line(runtime, adapter, state)[0]:
                continue
            step = nav.advance(
                runtime,
                adapter,
                state,
                walk_step_s=step_s,
                max_step_s=step_s,  # No long strides: look for drops after every cell.
                # Again only if the turn did not bring the line up ahead.
                loop_at_end=drops.just_started or nav.consecutive_turnarounds > 0,
            )
            if step.kind == "turned_around":
                runtime.log(OTHER_WAY)
            elif step.kind == "route_end":
                raise side._Stop(True, "route_end")
            elif step.quarter_turns:
                drops.turned(step.quarter_turns)
    finally:
        set_line_segmenter(None)
        nav.close()


# --- Sideways -----------------------------------------------------------------------------------------------------
class SidePickup(side._SideRoute):
    """The camera faces the trees, `A` / `D` walks the line: the chopping's walk the other way round, without the tiles."""

    past_end_reasons = ("none", "hidden", "stop")  # A drop may have been fetched from past the end.
    return_tries = 8

    def __init__(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: TreeChoppingVision,
        drops: DropPickup,
        net_guard: NetworkReconnectGuard,
        *,
        tree_side: str,
    ) -> None:
        # Walking the other way the trees are on the other hand.
        options = side.SideRouteOptions(tree_side="left" if tree_side == "right" else "right", pickup_hold_s=None)
        super().__init__(runtime, adapter, vision, options, reconnect_guard=net_guard)
        self.drops = drops
        self.last_stretch = False  # The walk up to the line's end is done: one more look, then it is over.
        self.looked_at: tuple[sv.LegTrack | None, float] = (None, 0.0)  # Where the last look for drops was.
        self.came_round: str | None = None  # The corner at this leg's start: the leg before runs up / down from it.
        self._new_leg()

    def walk_line(self) -> None:
        self.startup()
        while not self.runtime.stopped:
            self.step()

    def equip(self) -> None:
        pass  # Picking up takes no tool.

    def guards(self, frame: Frame) -> Frame | None:
        return self.clear_view(frame)  # Nor stamina.

    def _count_walked(self) -> None:
        pass  # A road without tiles is walked to its end all the same.

    def _new_leg(self) -> None:
        super()._new_leg()
        self.came_round = None
        # Within `START_IGNORE_PX` of where a leg begins a corner is the one just come round. This record begins in the
        # middle of the road: count from far back, so that no corner around here is ignored.
        self.track.s = 10 * sv.START_IGNORE_PX * self.ahead

    def _other_way(self) -> None:
        self.log(OTHER_WAY, show=True)
        self.ahead = self.mover.ahead = -self.ahead
        self.last_stretch = False
        self._new_leg()

    def nothing_ahead(self, road: sv.SideRoad) -> None:
        ahead, behind = (road.end(s) for s in (("right", "left") if self.ahead > 0 else ("left", "right")))
        corner = road.feet_turn or ahead.turn
        if not corner and behind.x is not None and abs(behind.x - sv.OX) >= side.TURN_AHEAD_PX:
            self._other_way()

    def walk(self, px: float) -> None:
        super().walk(max(-sv.PITCH_ROAD, min(sv.PITCH_ROAD, px)))

    def next_tile(self, stop: sv.EndRec | None) -> sv.TileRec | None:
        del stop
        return None

    def at_end(self, left_px: float) -> str:
        if left_px > side.CORNER_TOL_PX:
            # No tile leads up to the end, and the first trees' drops lie there.
            self.last_stretch = left_px <= sv.PITCH_ROAD
            self.walk(left_px * self.ahead)
            return f"走到尽头 {left_px:+.0f}px"
        if not self.drops.just_started:
            raise side._Stop(True, "route_end")
        self._other_way()
        return "掉头"

    def turn(self, corner: sv.EndRec) -> str:
        done = super().turn(corner)
        self.came_round = corner.kind  # Up the screen or down: seen from the new leg it is the same.
        return done

    def _verify_turn(self, ok: bool) -> str:
        if ok and self.pending_turn is not None:
            self.drops.turned(self.pending_turn[2])
        return super()._verify_turn(ok)

    def decide(self) -> str:
        return self._pick() or super().decide()

    def _pick(self) -> str | None:
        """What was done about a drop here; `None`: nothing to pick up, walk on."""
        frame = self.prev
        if frame is None or self.pending_turn is not None:
            return None
        before = frame, self.prev_tiles
        leg, at = self.looked_at
        gone_px = (self.track.s - at) * self.ahead if leg is self.track else 0.0
        self.looked_at = (self.track, self.track.s)
        if self.drops.pick(frame, gone_px / sv.PITCH_ROAD):
            self.mover.facing = None  # Toward the drop, wherever it lay.
            if not self.last_stretch:
                self.return_to_road()
                # Fetching it went along the road as well, by up to a cell or so: measured like a walk.
                self.prev, self.prev_tiles = before
                measured = self.vo_good
                self.look()
                if self.vo_good == measured:
                    self._new_leg()
            return "拾取"
        return self.at_end(0.0) if self.last_stretch else None

    def _leg_round_corner(self) -> str | None:
        """Whether the leg round a corner close by runs up or down the screen: led onto it by a drop, the character has
        the road walked so far on the other side."""
        tr = self.track
        near = [(abs(tr.fwd(r.u)), r.kind) for r in tr.ends if r.kind != "stop" and not r.overruled]
        if self.came_round is not None:
            near.append((abs(tr.s), self.came_round))
        dist, kind = min(near, default=(math.inf, None))
        return kind if dist <= ROUND_CORNER_PX else None

    def road_is_above(self, looks: int) -> bool:
        # The road shows from further off below the feet than above them: out of sight after a drop it is above, unless
        # the drop led onto the leg that runs up from a corner. Not there after two steps: the other way.
        return (self._leg_round_corner() != "up") != (looks > 2)


# --- Low camera ---------------------------------------------------------------------------------------------------
def _turn_around(runtime: Runtime, adapter: ForegroundInput, observe: Callable[[Any], LowAngleRouteView | None]) -> None:
    """Fishing's turn at the line's end, with the low camera: turn until the line just walked runs down from the feet."""

    def _plan(frame: Any) -> LineContour2DPlan:
        view = observe(frame)
        if view is None or view.rail_x is None:
            return LineContour2DPlan(found=False, at_dead_end=False)
        return LineContour2DPlan(
            found=True,
            at_dead_end=not view.bottom_continues and view.branch_side is None,
            bearing_deg=view.rail_angle_deg,
            reach_px=LOWANGLE_CANON_H - LOWANGLE_FEET_Y,
        )

    smooth_white_line_turnaround(
        runtime,
        adapter,
        plan_fn=_plan,
        camera_move_fn=lambda controller, dx, dy=0: low.relative_camera(controller, dx, dy, humanize=False),
        px_per_deg=low._QUARTER_TURN_TOTAL_DX / 90.0,
        restore_pitch=False,
    )


class _OnRail:
    """Keeps the feet on the line and the camera along it. Only so often between two steps: more swings to and fro."""

    def __init__(self, runtime: Runtime, adapter: ForegroundInput) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.stepped()

    def stepped(self) -> None:
        self._moves = self._last_move = 0
        self._turns = self._last_turn = 0

    def recenter(self, view: LowAngleRouteView, tol_px: float) -> bool:
        if self._moves >= low._MAX_CONSECUTIVE_RECENTERS:
            return False
        sign = low._recenter_on_rail(self.runtime, self.adapter, view, tol_px=tol_px, blocked_sign=-self._last_move)
        if sign != 0:
            self._moves, self._last_move = self._moves + 1, sign
        return sign != 0

    def straighten(self, view: LowAngleRouteView) -> bool:
        if self._turns >= low._MAX_CONSECUTIVE_YAW_TRIMS:
            return False
        want = -1 if view.rail_angle_deg > 0.0 else 1
        scale = 1.0 if self._last_turn in (0, want) else 0.5
        dx = low._trim_backward_yaw(self.runtime, self.adapter, view, gain_scale=scale)
        if dx != 0:
            self._turns, self._last_turn = self._turns + 1, 1 if dx > 0 else -1
        return dx != 0


def _walk_low_angle(
    runtime: Runtime,
    adapter: ForegroundInput,
    drops: DropPickup,
    next_frame: Callable[[], Frame | None],
    params: Mapping[str, Any],
    *,
    back: bool,
) -> None:
    """The low camera: the line runs from the feet down the screen, `S` walks it. `back`: turn round first."""
    seg = get_chop_viewgen_segmenter()
    if seg is None or not seg.ready:
        raise side._Stop(False, "model_unavailable", "未加载低俯角识别模型（resource/model/tree/chop_viewgen_seg.onnx），无法拾取。")
    pitch_u = params.get("pitch_u")
    pitch_u = low.parse_low_angle_pitch_u(params.get("pitch_up_dy") if pitch_u in (None, "") else pitch_u)
    step_s = max(0.12, float(params.get("walk_step_s", tc.DEFAULT_WALK_STEP_S)))
    rail = _OnRail(runtime, adapter)

    def observe(frame: Any) -> LowAngleRouteView | None:
        return observe_low_angle_route(frame, segmenter=seg)

    def on_line(*, turn: bool) -> bool:
        if turn:
            _turn_around(runtime, adapter, observe)
        view = low._return_to_rail(runtime, adapter, seg, None)
        return view is not None and view.has_line

    def step(cells: float) -> float:
        hold_binding_timed(adapter, "backward", max(0.12, step_s * cells))
        runtime.sleep(0.08)
        rail.stepped()
        return cells

    ensure_walk_mode(runtime, adapter, runtime.capture())
    pitch = low.lock_low_angle_pitch(runtime, adapter, pitch_u=pitch_u)
    if not back:
        hold_binding_timed(adapter, "backward", 0.12)  # Turn to face the camera.
        runtime.sleep(0.12)
    if not on_line(turn=back) and not on_line(turn=not back):
        raise side._Stop(False, "no_start_line")

    gone = 0.0  # Cells the last step went.
    lost = end_looks = 0
    end_left: float | None = None  # Cells from the feet to the line's end, if that is in sight.
    at_end = False  # The walk up to it is done: one more look, then it is over.
    corner: BranchSide | None = None  # To which side the line goes on at a corner in sight.
    while not runtime.stopped:
        frame = next_frame()
        if frame is None:
            pitch = low.lock_low_angle_pitch(runtime, adapter, pitch_u=pitch_u, pitch_controller=pitch)
            corner, gone = None, 0.0
            continue
        if end_left is not None:
            end_left -= gone
        held = drops.pick(frame, gone)
        gone = 0.0
        if held:
            if not at_end:
                seen = low._return_to_rail(runtime, adapter, seg, None)
                if seen is not None and seen.bottom_continues:
                    drops.face_other_side()
                elif seen is not None:
                    corner = corner or seen.branch_side
                    # Led round the corner by the drop: turned right away, as the next one can lead on along this leg,
                    # even past its end. Before the corner the rest of a pile comes first.
                    if seen.past_corner and corner is not None:
                        low._turn_at_corner(runtime, adapter, seg, seen, corner)
                        corner, end_looks = None, 0
            rail.stepped()
            continue

        view = None if at_end else observe(frame)
        if view is not None and view.has_line:
            lost = 0
            end_left = None
            if view.line_ends and view.line_y_bounds is not None:
                end_left = (view.line_y_bounds[1] - LOWANGLE_FEET_Y) / low._STEP_BACKWARD_PROGRESS_PX
            corner = view.branch_side if view.branch_y is not None and view.branch_y > low._CORNER_AHEAD_Y else None
            runtime.log(
                f"走了 {drops.walked:.1f} 格 rail={'-' if view.rail_x is None else f'{view.rail_x - low.LOWANGLE_FEET_X:+.0f}'} "
                f"偏角={view.rail_angle_deg:+.1f}° 下方={'有' if view.bottom_continues else '无'} "
                f"分叉={view.branch_side or '-'} 尽头={'-' if end_left is None else f'{end_left:.1f} 格'}",
                detail=True,
            )
        elif not at_end:
            lost += 1
            if end_left is not None and end_left <= 1.0:
                # Walked onto the line's end: the character hides it now. Look twice more to be sure.
                at_end = lost > 2
                runtime.sleep(0.12)
            elif lost <= 2:
                gone = step(1.0)  # Something in front of the line: past it.
            elif lost < low._MAX_CONSECUTIVE_LOST_FRAMES:
                runtime.sleep(0.12)
            else:
                raise side._Stop(False, "line_lost")
            continue

        if view is not None:
            # Seen from beside the road the next leg looks like a rail: at a corner the turn comes first.
            if not view.at_corner and rail.recenter(view, low._OFF_ROAD_RECENTER_PX):
                continue
            if view.branch_side is not None and view.at_corner:
                low._turn_at_corner(runtime, adapter, seg, view, view.branch_side)
                drops.turned(backward_camera_turn_sign(view.branch_side))
                corner, end_looks = None, 0
                rail.stepped()
                continue
            if not view.dead_end_likely:
                end_looks = 0
                if not rail.recenter(view, low._RAIL_LATERAL_TOL_PX) and not rail.straighten(view):
                    gone = step(1.0)
                continue
            end_looks += 1
            if end_looks < 2:
                runtime.sleep(0.14)
                continue
            if end_left is not None and end_left > LOW_AT_END_CELLS:
                # The end shows from up to two cells away, and the first trees' drops lie there: walk up to it.
                at_end = end_left <= 1.0
                gone = step(min(1.0, end_left))
                continue

        if not drops.just_started:
            raise side._Stop(True, "route_end")
        runtime.log(OTHER_WAY)
        on_line(turn=True)
        lost = end_looks = 0
        end_left, at_end, corner = None, False, None
        rail.stepped()


# --- The task -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PickupResult:
    succeeded: bool
    stop_reason: str
    holds: int = 0
    cells: float = 0.0


def run_pickup(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    detector: PickupDetector,
    net_guard: NetworkReconnectGuard,
    params: Mapping[str, Any],
    *,
    back: bool,
) -> PickupResult:
    """Walk the line as the chopping with these `params` does and pick up. `back`: that run has just walked here."""
    way = walk_of(params)
    if way is None:
        runtime.log(
            "自动砍树选的「路线方案」不走白线，没法沿路拾取。请在自动砍树里选"
            "「耕种土路 + 绿茵场白线」或「低俯角倒走白线」，并站在白线上再启动。"
        )
        return PickupResult(False, "no_white_line")
    if not detector.ready:
        runtime.log("拾取检测器不可用，没法识别「拾取」提示。")
        return PickupResult(False, "detector_unavailable")
    drops = DropPickup(runtime, adapter, detector, trees_both_sides=way != "side")
    frames = 0

    def next_frame() -> Frame | None:
        """`None`: the connection was just restored."""
        nonlocal frames
        frame = runtime.capture()
        if frame is None:
            raise side._Stop(False, "empty_frame")
        frames += 1
        tc._save_trace_step(frames, frame)
        return side.clear_view(runtime, adapter, vision, net_guard, frame)

    runtime.log(
        f"按自动砍树设置的「{WAY_ZH[way]}」沿白线走，"
        f"{'从刚砍完的地方往回捡' if back else '从脚下开始捡'}，走到白线尽头结束。"
    )
    tc._reset_trace_sequence()
    end = side._Stop(False, "stopped")
    try:
        if way == "side":
            tree_side = str(params.get("tree_side") or "").strip().lower()
            SidePickup(runtime, adapter, vision, drops, net_guard, tree_side=tree_side).walk_line()
        else:
            walk = _walk_forward if way == "forward" else _walk_low_angle
            walk(runtime, adapter, drops, next_frame, params, back=back)
    except side._Stop as stop:
        end = stop
    except NavigationError:
        if runtime.stopped:
            runtime.log(f"拾取已停止（长按拾取 {drops.holds} 次）。", after_stop=True)
        raise
    finally:
        adapter.release()
    if runtime.stopped:
        runtime.log(f"拾取已停止（长按拾取 {drops.holds} 次）。", after_stop=True)
        return PickupResult(False, "stopped", drops.holds, drops.walked)
    if end.reason not in ENDS:
        runtime.log(end.message or f"拾取停止（{end.reason}）。")
    elif end.ok:
        runtime.log(f"{ENDS[end.reason]}，拾取完成（长按拾取 {drops.holds} 次）。")
    else:
        runtime.log(
            f"{ENDS[end.reason]}，拾取停止（长按拾取 {drops.holds} 次）。"
            f"要接着捡：站回白线上，{FACE[way]}，再单独运行「拾取砍树掉落物」，会从脚下继续。"
        )
    return PickupResult(end.ok, end.reason, drops.holds, drops.walked)


@agent_action("obsyc.tree_chopping_pickup")
class TreeChoppingPickupAction(CustomAction):
    """CustomAction entry point of 「拾取砍树掉落物」."""

    def run(self, context, argv) -> bool:
        del argv
        runtime = Runtime(context)
        version = os.environ.get("PI_OBSYC_APP_VERSION", "").strip()[:32] or "未知"
        runtime.log(f"拾取砍树掉落物（版本 {version}）。")
        params, back = chopping_params(context)
        result = run_pickup(
            runtime,
            runtime._foreground_input(),
            TreeChoppingVision(profile=display_profile(context)),
            PickupDetector(horizontal_scale_fn=lambda: getattr(runtime, "capture_horizontal_scale", 1.0)),
            NetworkReconnectGuard.from_context(getattr(runtime, "context", context), params=params),
            params,
            back=back,
        )
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(
            route_style=str(params.get("route_style") or tc.DEFAULT_ROUTE_STYLE),
            line_walk=walk_of(params),
            pickup_holds=result.holds,
            pickup_cells=round(result.cells),
            stop_reason=result.stop_reason,
        )
        return result.succeeded
