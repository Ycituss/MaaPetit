"""White-line route loop for auto tree chopping: 耕种土路 with the 绿茵场 white line printed along its middle.

Delegates generic white-line navigation (startup alignment, yaw retrim, off-line recovery,
corner/Z-bend handling, canopy occlusion probing, sliding-window line-loss guard, and
dead-end confirmation) to `obsyc.agent.navigation.line_route.LineRouteNavigator`, while
owning tree-chopping-specific state: side task-tile tracking, chopped-tile memories,
进站挥斧, stamina/vitality guards, and trace snapshots.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import time
from dataclasses import dataclass
from typing import Any, assert_never

from obsyc.agent.action.assist.pickup_prompt import PickupDetector
from obsyc.agent.client_events import report_tree_count
from obsyc.agent.coastal_samples import CoastalSampleCollector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera
from obsyc.agent.navigation.line_route import (
    LineRouteNavigator,
    landmark_progress as _landmark_progress,
    light_zh as _light_zh,
    lighting_label_zh,
    track_corner as _track_corner,
    view_log as _view_log,
)
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.stamina import FoodVision
from obsyc.agent.tree_chopping.line import (
    GAME_DEFAULT_SUNRISE_H,
    GAME_DEFAULT_SUNSET_H,
    LineRouteView,
    TASK_AI_TRUST_AREA_PX,
    TASK_MIN_AREA_PX,
    TASK_SIDE_DX,
    game_hour_now,
    observe_line_route,
    observe_line_route as _default_observe_line_route,
    set_line_segmenter,
    set_tile_segmenter,
)
from obsyc.agent.tree_chopping.vision import (
    PLAYER_TILE_CENTER_XY,
    ForwardChopTile,
    TreeChoppingVision,
    ensure_axe_equipped,
)
from obsyc.agent.ui_overlays import dismiss_blocking_popup as dismiss_fishing_blocking_popup

from . import tree_chopping as tc
from .tree_chopping import TreeChoppingResult

# Task tiles seen on the way are tracked by the distance walked: at the feet row a tile can vanish under its
# own tree's crown on one side and the sprite on the other (12-12 00:37 run: of two same-row pairs only the
# west tile still read there; the east ones, seen twice on approach, were never chopped).
SEEN_TILE_MIN_HITS: int = 2
SEEN_TILE_MAX_MISSES: int = 3
# Under dense tall canopies (e.g. dragon blood trees, issue #762), chop tiles stay hidden while approaching
# or beside the feet (`dy <= SIDE_READY_BEHIND_DY_PX`), then pop into full view 1.5-3 tiles behind the feet
# (`dy = +100..+255 px`) where the camera looks steeply back under the canopy rim.
BEHIND_REVEAL_MAX_DY_PX: float = 260.0
BEHIND_REVEAL_MIN_AREA_PX: int = TASK_MIN_AREA_PX
BEHIND_REVEAL_MEMORY_GUARD_DY_PX: float = 85.0
BEHIND_REVEAL_LINE_MARGIN_PX: float = 35.0
BEHIND_REVEAL_TURN_MARGIN_PX: float = 20.0
BEHIND_REVEAL_MAX_BACK_S: float = 1.50
BEHIND_REVEAL_TWIN_ROW_TOL_PX: float = 45.0
BEHIND_REVEAL_CLEAR_MARGIN_PX: float = 40.0
ROUTE_END_CATCHUP_MAX: int = 4
ROUTE_END_READY_AHEAD_DY_PX: float = 45.0

__all__ = ["run_line_route", "_landmark_progress", "_track_corner"]


@dataclass
class _SeenTile:
    side: str
    pred_dx: float
    pred_dy: float
    hits: int = 1
    misses: int = 0


def _track_seen_tiles(
    seen: list[_SeenTile],
    fresh: list[ForwardChopTile],
    progress_px: float,
    chopped: list[tc._ChopMemory],
) -> None:
    """Move the never-chopped side tiles by the distance walked and re-anchor them on this frame's tiles."""
    match_px = tc.CHOP_MEMORY_MATCH_PX
    used: set[int] = set()
    kept: list[_SeenTile] = []
    for s in seen:
        s.pred_dy += float(progress_px)
        best, best_err = None, match_px
        for idx, t in enumerate(fresh):
            if idx in used or t.side != s.side:
                continue
            err = math.hypot(t.dx - s.pred_dx, t.dy - s.pred_dy)
            if err <= best_err:
                best, best_err = idx, err
        if best is not None:
            used.add(best)
            s.pred_dx, s.pred_dy = fresh[best].dx, fresh[best].dy
            s.hits += 1
            s.misses = 0
        else:
            s.misses += 1
        if s.misses > SEEN_TILE_MAX_MISSES or not -260.0 <= s.pred_dy <= tc.SIDE_READY_BEHIND_DY_PX:
            continue
        if any(math.hypot(m.pred_dx - s.pred_dx, m.pred_dy - s.pred_dy) <= match_px for m in chopped):
            continue
        kept.append(s)
    for idx, t in enumerate(fresh):
        if idx not in used and t.side in ("west", "east") and -260.0 <= t.dy <= tc.SIDE_READY_BEHIND_DY_PX:
            kept.append(_SeenTile(t.side, t.dx, t.dy))
    seen[:] = kept


def _trusted_tiles(
    fresh: list[ForwardChopTile],
    seen: list[_SeenTile],
    *,
    trust_min_area_px: int = TASK_MIN_AREA_PX,
) -> list[ForwardChopTile]:
    """Whole tiles, and pieces of one (a crown over it) only once seen on at least two frames.

    `_track_seen_tiles` has just re-anchored each track on the tile it matched, so a match is the same position.
    """
    out: list[ForwardChopTile] = []
    for t in fresh:
        if t.area_px >= trust_min_area_px or any(
            s.side == t.side
            and s.misses == 0
            and s.hits >= SEEN_TILE_MIN_HITS
            and abs(s.pred_dx - t.dx) < 1.0
            and abs(s.pred_dy - t.dy) < 1.0
            for s in seen
        ):
            out.append(t)
    return out


def _rotate_seen_tiles(seen: list[_SeenTile], quarter_turns: int) -> None:
    """Re-map tracked unchopped side tiles across a `k * 90 deg` corner turn so canopy-hidden tiles stay tracked."""
    k = int(quarter_turns)
    out: list[_SeenTile] = []
    for s in seen:
        gx = s.pred_dx
        gy = s.pred_dy / tc.GROUND_FORESHORTEN
        for _ in range(abs(k)):
            gx, gy = (gy, -gx) if k > 0 else (-gy, gx)
        pred_dy = gy * tc.GROUND_FORESHORTEN
        if TASK_SIDE_DX[0] <= abs(gx) <= TASK_SIDE_DX[1] and -260.0 <= pred_dy <= tc.SIDE_READY_BEHIND_DY_PX:
            side = "east" if gx > 0.0 else "west"
            out.append(_SeenTile(side=side, pred_dx=gx, pred_dy=pred_dy, hits=s.hits, misses=s.misses))
    seen[:] = out


def _confirm_untrusted_ready_tile(
    untrusted_ready: ForwardChopTile,
    confirm_view: LineRouteView,
    memories: list[tc._ChopMemory],
) -> ForwardChopTile | None:
    """Confirm a first-sight partial tile in place without re-running full `seen_tiles` tracking."""
    match_px = tc.CHOP_MEMORY_MATCH_PX
    cands = [
        t
        for t in confirm_view.side_tiles()
        if t.side == untrusted_ready.side
        and math.hypot(t.dx - untrusted_ready.dx, t.dy - untrusted_ready.dy) <= match_px
        and not any(math.hypot(m.pred_dx - t.dx, m.pred_dy - t.dy) <= match_px for m in memories)
    ]
    if not cands:
        return None
    return min(cands, key=lambda t: math.hypot(t.dx - untrusted_ready.dx, t.dy - untrusted_ready.dy))


def _hidden_ready_tile(seen: list[_SeenTile]) -> ForwardChopTile | None:
    """A tile seen on the way, hidden now, expected on the feet row: chop it where it should be."""
    ox, oy = PLAYER_TILE_CENTER_XY
    here = [
        s
        for s in seen
        if s.misses > 0
        and s.hits >= SEEN_TILE_MIN_HITS
        and -tc.SIDE_READY_DY_PX <= s.pred_dy <= tc.SIDE_READY_BEHIND_DY_PX
    ]
    if not here:
        return None
    s = min(here, key=lambda t: abs(t.pred_dy))
    cx, cy = float(ox) + s.pred_dx, float(oy) + s.pred_dy
    return ForwardChopTile((cx, cy), s.pred_dx, s.pred_dy, s.side, 0, int(cx) - 50, int(cx) + 50)


def _select_behind_revealed_tile(
    fresh: list[ForwardChopTile],
    memories: list[tc._ChopMemory],
    *,
    behind_px: float,
    leg_pos_px: float,
    cleared_up_to: dict[str, float] | None = None,
    turn_margin_px: float = BEHIND_REVEAL_TURN_MARGIN_PX,
) -> ForwardChopTile | None:
    """Pick the closest whole, unchopped side tile revealed behind the feet under a dense canopy (`#762`)."""
    cands: list[ForwardChopTile] = []
    for t in fresh:
        if t.side not in ("west", "east"):
            continue
        if t.area_px < BEHIND_REVEAL_MIN_AREA_PX:
            continue
        if not (tc.SIDE_READY_BEHIND_DY_PX < t.dy <= BEHIND_REVEAL_MAX_DY_PX):
            continue
        if behind_px < t.dy - BEHIND_REVEAL_LINE_MARGIN_PX:
            continue
        if leg_pos_px < t.dy + float(turn_margin_px):
            continue
        if cleared_up_to is not None and (leg_pos_px - t.dy) <= cleared_up_to.get(t.side, -1e9):
            continue
        if any(
            ((m.pred_dx < 0.0) if t.side == "west" else (m.pred_dx > 0.0))
            and abs(m.pred_dy - t.dy) <= BEHIND_REVEAL_MEMORY_GUARD_DY_PX
            for m in memories
        ):
            continue
        cands.append(t)
    if not cands:
        return None
    return min(cands, key=lambda t: (t.dy, abs(t.dx)))


def _filter_unchopped_tiles(
    tiles: Sequence[ForwardChopTile],
    memories: Sequence[tc._ChopMemory],
) -> list[ForwardChopTile]:
    """Return tiles not already covered by `memories`, without mutating `memories` or `seen_tiles`."""
    match_px = tc.CHOP_MEMORY_MATCH_PX
    return [
        t
        for t in tiles
        if not any(math.hypot(m.pred_dx - t.dx, m.pred_dy - t.dy) <= match_px for m in memories)
    ]


def _select_route_end_catchup_tile(
    fresh: list[ForwardChopTile],
    seen: list[_SeenTile],
    memories: list[tc._ChopMemory],
    *,
    behind_px: float,
    leg_pos_px: float,
    cleared_up_to: dict[str, float] | None = None,
    trust_min_area_px: int = TASK_MIN_AREA_PX,
) -> tuple[ForwardChopTile | None, bool]:
    """Select any unchopped tile beside/underfoot or revealed behind before declaring `route_end` (`#1692`).

    Returns `(tile, needs_backup)`. Reuses existing trust, memory, and per-side monotonic watermark guards
    so already-chopped or past-corner tiles are never revisited.
    """
    trusted = _trusted_tiles(fresh, seen, trust_min_area_px=trust_min_area_px)
    ready_cands = [
        t
        for t in trusted
        if t.side in ("west", "east")
        and -ROUTE_END_READY_AHEAD_DY_PX <= t.dy <= tc.SIDE_READY_BEHIND_DY_PX
    ]
    if ready_cands:
        return (min(ready_cands, key=lambda t: (abs(t.dy), abs(t.dx))), False)

    hidden = _hidden_ready_tile(seen)
    if hidden is not None:
        return (hidden, False)

    behind = _select_behind_revealed_tile(
        fresh,
        memories,
        behind_px=behind_px,
        leg_pos_px=leg_pos_px,
        cleared_up_to=cleared_up_to,
        turn_margin_px=0.0,
    )
    if behind is not None:
        return (behind, True)
    return (None, False)


@dataclass(frozen=True)
class _BehindBackupResult:
    ready_tile: ForwardChopTile | None
    frame: Frame
    rail_x: float | None
    facing_side: str | None
    leg_pos_px: float
    stopped: bool = False


def _backup_to_behind_tile(
    runtime: Runtime,
    adapter: ForegroundInput,
    nav: LineRouteNavigator,
    frame: Frame,
    view: LineRouteView,
    behind_tile: ForwardChopTile,
    fresh_tiles: list[ForwardChopTile],
    memories: list[tc._ChopMemory],
    seen_tiles: list[_SeenTile],
    leg_pos_px: float,
    behind_cleared: dict[str, float],
    *,
    observe: Callable[[Frame], LineRouteView],
    observe_line_only: Callable[[Frame], LineRouteView],
) -> _BehindBackupResult:
    """Back up along the white line to chop a canopy-hidden tile revealed behind the feet (`#762`)."""
    # Remember any whole opposite-side twin on the same row so chopping the first side
    # immediately chains into the second even if it ducks back under the canopy at `dy ≈ 0`.
    for twin in fresh_tiles:
        if (
            twin is behind_tile
            or twin.side not in ("west", "east")
            or twin.side == behind_tile.side
            or twin.area_px < BEHIND_REVEAL_MIN_AREA_PX
            or abs(twin.dy - behind_tile.dy) > BEHIND_REVEAL_TWIN_ROW_TOL_PX
        ):
            continue
        if (leg_pos_px - twin.dy) <= behind_cleared.get(twin.side, -1e9):
            continue
        if any(
            ((m.pred_dx < 0.0) if twin.side == "west" else (m.pred_dx > 0.0))
            and abs(m.pred_dy - twin.dy) <= BEHIND_REVEAL_MEMORY_GUARD_DY_PX
            for m in memories
        ):
            continue
        existing = next(
            (
                s
                for s in seen_tiles
                if s.side == twin.side
                and math.hypot(s.pred_dx - twin.dx, s.pred_dy - twin.dy) <= tc.CHOP_MEMORY_MATCH_PX
            ),
            None,
        )
        if existing is not None:
            existing.pred_dx, existing.pred_dy = twin.dx, twin.dy
            existing.hits = max(existing.hits, SEEN_TILE_MIN_HITS)
            existing.misses = 0
        else:
            seen_tiles.append(_SeenTile(twin.side, twin.dx, twin.dy, hits=SEEN_TILE_MIN_HITS, misses=0))

    walk_v = max(tc.WALK_SPEED_MIN_PX_S, float(nav.fwd_speed))
    back_dur = max(
        0.16,
        min(
            BEHIND_REVEAL_MAX_BACK_S,
            tc.BACKWARD_TURN_S + max(0.0, behind_tile.dy - 6.0) / walk_v,
        ),
    )
    expect_back_px = walk_v * max(0.0, back_dur - tc.BACKWARD_TURN_S)
    behind_tile_leg_pos = leg_pos_px - behind_tile.dy
    behind_cleared[behind_tile.side] = max(
        behind_cleared[behind_tile.side],
        behind_tile_leg_pos + BEHIND_REVEAL_CLEAR_MARGIN_PX,
    )
    runtime.log(
        f"{'左' if behind_tile.side == 'west' else '右'}侧身后 {behind_tile.dy:+.0f}px "
        "处从树冠下露出未砍任务点，沿白线短退补砍。",
        detail=True,
    )
    tc._hold_binding_timed(adapter, "backward", back_dur)
    if runtime.stopped:
        return _BehindBackupResult(None, frame, view.rail_x, None, leg_pos_px, stopped=True)
    runtime.sleep(0.08)
    if runtime.stopped:
        return _BehindBackupResult(None, frame, view.rail_x, None, leg_pos_px, stopped=True)
    settled = tc._capture_settled_view(runtime, None, None, observe=observe)
    nav.grid_steps += 1
    nav.end_confirmed = False
    nav.end_dy = None
    nav.corner = None
    nav.blind_probes = 0
    nav.back_steps = 0
    nav.walk_chain = 0
    nav.lateral_facing = None
    nav.speed_probe = None
    if settled is None:
        tc._shift_chop_memories(memories, 0.0, -expect_back_px)
        tc._shift_chop_memories(seen_tiles, 0.0, -expect_back_px)
        nav.note_backward_px(expect_back_px)
        return _BehindBackupResult(None, frame, view.rail_x, None, float(leg_pos_px - expect_back_px))

    settled_frame, settled_view = settled
    ox, oy = PLAYER_TILE_CENTER_XY
    expect_dy = behind_tile.dy - expect_back_px
    live_cands = [
        t
        for t in settled_view.side_tiles()
        if t.side == behind_tile.side and abs(t.dy - expect_dy) <= 65.0
    ]
    rail_shift_back = (
        settled_view.rail_x - view.rail_x
        if settled_view.rail_x is not None and view.rail_x is not None
        else 0.0
    )
    if live_cands:
        live_target = min(live_cands, key=lambda t: abs(t.dy - expect_dy))
        actual_back_px = behind_tile.dy - live_target.dy
        ready_tile = live_target
    else:
        actual_back_px = expect_back_px
        est_dx = behind_tile.dx + rail_shift_back
        est_cx, est_cy = float(ox) + est_dx, float(oy) + expect_dy
        ready_tile = ForwardChopTile(
            (est_cx, est_cy),
            est_dx,
            expect_dy,
            behind_tile.side,
            behind_tile.area_px,
            int(est_cx) - 50,
            int(est_cx) + 50,
        )
    tc._shift_chop_memories(memories, rail_shift_back, -actual_back_px)
    tc._shift_chop_memories(seen_tiles, rail_shift_back, -actual_back_px)
    nav.note_backward_px(actual_back_px)
    next_leg_pos = float(leg_pos_px - actual_back_px)
    nav.prev_rail_x = settled_view.rail_x
    cur_frame = settled_frame
    cur_rail_x = settled_view.rail_x
    cur_facing: str | None = None
    settled_line_px = int(getattr(settled_view, "line_px", 0))
    if settled_view.rail_x is None and settled_line_px < 100:
        return _BehindBackupResult(None, cur_frame, cur_rail_x, cur_facing, next_leg_pos)
    if settled_view.rail_x is not None and abs(settled_view.rail_x - float(ox)) >= tc.RAIL_OFF_ROAD_PX:
        re_rail, re_moved_side = tc._recenter_on_rail(
            runtime,
            adapter,
            None,
            None,
            min_offset_px=tc.RAIL_OFF_ROAD_PX,
            log_tag="退回补砍前",
            observe=observe_line_only,
        )
        if re_rail is not None:
            re_shift = re_rail - settled_view.rail_x
            tc._shift_chop_memories(memories, re_shift)
            tc._shift_chop_memories(seen_tiles, re_shift)
            rx, ry = ready_tile.center_xy
            ready_tile = ForwardChopTile(
                (rx + re_shift, ry),
                ready_tile.dx + re_shift,
                ready_tile.dy,
                ready_tile.side,
                ready_tile.area_px,
                ready_tile.x0 + int(round(re_shift)),
                ready_tile.x1 + int(round(re_shift)),
            )
            nav.prev_rail_x = re_rail
            cur_rail_x = re_rail
            cur_facing = re_moved_side
            re_frame = runtime.capture()
            if re_frame is not None:
                cur_frame = re_frame
    return _BehindBackupResult(ready_tile, cur_frame, cur_rail_x, cur_facing, next_leg_pos)


@dataclass(frozen=True)
class _ChopRunConfig:
    """Immutable per-run chopping dependencies shared across module-level route helpers."""

    vision: TreeChoppingVision
    food_vision: FoodVision
    pickup_detector: PickupDetector | None
    dialogue_detector: DialogueDetector | None
    chop_hits: int
    chop_interval_s: float
    chop_hold_s: float
    pickup_hold_s: float | None
    auto_eat: bool
    tree_cap: int
    trust_min_area: int
    observe: Callable[[Frame], LineRouteView]
    observe_line_only: Callable[[Frame], LineRouteView]


@dataclass
class _ChopRouteState:
    """Mutable per-run chopping counters and tile-tracking state."""

    memories: list[tc._ChopMemory]
    seen_tiles: list[_SeenTile]
    behind_cleared: dict[str, float]
    trees_chopped: int = 0
    food_eaten: int = 0
    leg_pos_px: float = 0.0
    last_tree_step: int = 0
    end_catchup_count: int = 0

    def reset_leg_tracking(self) -> None:
        self.leg_pos_px = 0.0
        self.behind_cleared = {"west": -1e9, "east": -1e9}
        self.end_catchup_count = 0


def _finish_tree_result(
    runtime: Runtime,
    nav: LineRouteNavigator,
    route: _ChopRouteState,
    *,
    tree_cap: int,
    outcome: str,
) -> TreeChoppingResult | None:
    """Return a terminal `TreeChoppingResult` if chopping hit vitality exhaustion or `max_trees`."""
    if outcome == "vitality_exhausted":
        runtime.log(f"检测到「联机生机值已耗尽」提示，自动砍树安全停止（共完成 {route.trees_chopped} 处砍树点）。")
        return TreeChoppingResult(True, route.trees_chopped, nav.grid_steps, route.food_eaten, "vitality_exhausted")
    if tree_cap > 0 and route.trees_chopped >= tree_cap:
        runtime.log(f"已达到设定砍树上限（{route.trees_chopped} 处），自动砍树完成。")
        return TreeChoppingResult(True, route.trees_chopped, nav.grid_steps, route.food_eaten, "max_trees_reached")
    return None


def _execute_and_record_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    nav: LineRouteNavigator,
    cfg: _ChopRunConfig,
    route: _ChopRouteState,
    target_tile: ForwardChopTile,
    target_frame: Frame,
    *,
    pre_rail_x: float | None,
    pre_facing: str | None,
    refresh_first: bool,
) -> tuple[TreeChoppingResult | None, bool]:
    """Run one side-spur chop, recenter on rail, and update memories/watermarks.

    Returns `(terminal_result, stopped)`.
    """
    outcome, eaten_spur, chopped_dx, chopped_dy = tc._execute_side_spur_chop_transaction(
        runtime,
        adapter,
        cfg.vision,
        cfg.food_vision,
        cfg.pickup_detector,
        cfg.dialogue_detector,
        preset=None,
        calibration=None,
        initial_tile=target_tile,
        initial_frame=target_frame,
        chop_hits=cfg.chop_hits,
        chop_interval_s=cfg.chop_interval_s,
        pickup_hold_s=cfg.pickup_hold_s,
        chop_hold_s=cfg.chop_hold_s,
        auto_eat=cfg.auto_eat,
        walk_speed_px_s=nav.fwd_speed,
        refresh_first=refresh_first,
        facing_side=pre_facing,
        observe=cfg.observe,
        line_observe=cfg.observe_line_only,
    )
    route.food_eaten += eaten_spur
    if outcome == "no_stamina":
        return (
            TreeChoppingResult.stamina_stop(cfg.food_vision, route.trees_chopped, nav.grid_steps, route.food_eaten),
            False,
        )
    if outcome == "axe_lost":
        return (
            TreeChoppingResult(False, route.trees_chopped, nav.grid_steps, route.food_eaten, "axe_equip_failed"),
            False,
        )
    if outcome == "stopped":
        return (None, True)
    if outcome != "no_tree":
        route.trees_chopped += 1
        report_tree_count(route.trees_chopped)
    final_rail, moved_side = tc._recenter_on_rail(
        runtime,
        adapter,
        None,
        None,
        first_turn_s=tc.REVERSE_TURN_S,
        log_tag="砍树后",
        observe=cfg.observe_line_only,
    )
    nav.lateral_facing = moved_side
    rail_shift = final_rail - pre_rail_x if final_rail is not None and pre_rail_x is not None else 0.0
    live_tile = tc._locate_chopped_tile(
        runtime, None, None, chopped_dx + rail_shift, chopped_dy, observe=cfg.observe
    )
    if live_tile is not None:
        shift_dy = live_tile.dy - target_tile.dy
        tc._shift_chop_memories(route.memories, live_tile.dx - target_tile.dx, shift_dy)
        tc._shift_chop_memories(route.seen_tiles, live_tile.dx - target_tile.dx, shift_dy)
        route.memories.append(tc._ChopMemory(pred_dx=live_tile.dx, pred_dy=live_tile.dy))
    else:
        shift_dy = chopped_dy - target_tile.dy
        tc._shift_chop_memories(route.memories, rail_shift, shift_dy)
        tc._shift_chop_memories(route.seen_tiles, rail_shift, shift_dy)
        route.memories.append(tc._ChopMemory(pred_dx=chopped_dx + rail_shift, pred_dy=chopped_dy))
    last = route.memories[-1]
    route.seen_tiles[:] = [
        s
        for s in route.seen_tiles
        if math.hypot(s.pred_dx - last.pred_dx, s.pred_dy - last.pred_dy) > tc.CHOP_MEMORY_MATCH_PX
    ]
    if nav.end_dy is not None:
        nav.end_dy = float(nav.end_dy + shift_dy)
    route.leg_pos_px = float(route.leg_pos_px + shift_dy)
    if target_tile.side in route.behind_cleared:
        route.behind_cleared[target_tile.side] = max(
            route.behind_cleared[target_tile.side],
            (route.leg_pos_px - last.pred_dy) + BEHIND_REVEAL_CLEAR_MARGIN_PX,
        )
    nav.prev_rail_x = final_rail
    nav.grid_steps += 1
    side_zh = "左侧 A" if target_tile.side == "west" else "右侧 D"
    if outcome == "no_tree":
        runtime.log(f"{side_zh[:2]}这块任务点旁没有树（挥第一斧时角色被带离了白线），已跳过并记住此处。")
        return (None, False)
    route.last_tree_step = nav.grid_steps
    runtime.log(
        f"已完成第 {route.trees_chopped} 处砍树点（{side_zh} 进站"
        f"{tc.chop_done_zh(cfg.chop_hits, cfg.chop_hold_s, cfg.pickup_hold_s)}）。"
    )
    return (_finish_tree_result(runtime, nav, route, tree_cap=cfg.tree_cap, outcome=outcome), False)


def _try_route_end_catchup(
    runtime: Runtime,
    adapter: ForegroundInput,
    nav: LineRouteNavigator,
    cfg: _ChopRunConfig,
    route: _ChopRouteState,
    frame: Frame,
    view: LineRouteView,
    fresh_tiles: list[ForwardChopTile],
    *,
    peeked: bool,
) -> tuple[bool, TreeChoppingResult | None, bool, Frame, LineRouteView]:
    """Before concluding `route_end`, chop any remaining unchopped beside/behind fresh tile (`#1692`).

    Returns `(acted, terminal_result, stopped, end_frame, end_view)`.
    """
    end_frame, end_view, end_fresh = frame, view, fresh_tiles
    if runtime.stopped or route.end_catchup_count >= ROUTE_END_CATCHUP_MAX:
        return (False, None, False, end_frame, end_view)
    if peeked:
        refreshed = runtime.capture()
        if refreshed is not None:
            end_frame = refreshed
            end_view = cfg.observe(end_frame)
            # Read-only filter against `memories`: never double-call `_track_seen_tiles`
            # on a stationary post-peek frame (would evict occluded tiles or boost 1-frame noise).
            end_fresh = _filter_unchopped_tiles(end_view.tiles, route.memories)
    catchup_tile, needs_backup = _select_route_end_catchup_tile(
        end_fresh,
        route.seen_tiles,
        route.memories,
        behind_px=end_view.behind_px,
        leg_pos_px=route.leg_pos_px,
        cleared_up_to=route.behind_cleared,
        trust_min_area_px=cfg.trust_min_area,
    )
    if catchup_tile is None:
        return (False, None, False, end_frame, end_view)
    route.end_catchup_count += 1
    if needs_backup:
        runtime.log("终点判定前检测到身后仍有未砍任务点，先短退补砍再确认终点。", detail=True)
        backup = _backup_to_behind_tile(
            runtime,
            adapter,
            nav,
            end_frame,
            end_view,
            catchup_tile,
            end_fresh,
            route.memories,
            route.seen_tiles,
            route.leg_pos_px,
            route.behind_cleared,
            observe=cfg.observe,
            observe_line_only=cfg.observe_line_only,
        )
        route.leg_pos_px = backup.leg_pos_px
        if backup.stopped:
            return (True, None, True, end_frame, end_view)
        if backup.ready_tile is None:
            return (True, None, False, end_frame, end_view)
        terminal, stopped_in_chop = _execute_and_record_chop(
            runtime,
            adapter,
            nav,
            cfg,
            route,
            backup.ready_tile,
            backup.frame,
            pre_rail_x=backup.rail_x,
            pre_facing=backup.facing_side,
            refresh_first=False,
        )
        return (True, terminal, stopped_in_chop, end_frame, end_view)
    runtime.log("终点判定前检测到脚下旁仍有未砍任务点，先补砍再确认终点。", detail=True)
    terminal, stopped_in_chop = _execute_and_record_chop(
        runtime,
        adapter,
        nav,
        cfg,
        route,
        catchup_tile,
        end_frame,
        pre_rail_x=end_view.rail_x,
        pre_facing=nav.lateral_facing,
        refresh_first=False,
    )
    return (True, terminal, stopped_in_chop, end_frame, end_view)


def run_line_route(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    *,
    chop_hits: int = tc.DEFAULT_CHOP_HITS,
    chop_interval_s: float = tc.DEFAULT_CHOP_INTERVAL_S,
    chop_hold_s: float = 0.0,
    pickup_hold_s: float | None = tc.DEFAULT_PICKUP_HOLD_S,
    pickup_on_move: bool = False,
    walk_step_s: float = tc.DEFAULT_WALK_STEP_S,
    auto_eat: bool = True,
    align_camera: bool = True,
    max_trees: int = tc.DEFAULT_MAX_TREES,
    max_steps_without_tree: int = tc.DEFAULT_MAX_STEPS_WITHOUT_TREE,
    food_vision: FoodVision | None = None,
    pickup_detector: PickupDetector | None = None,
    dialogue_detector: DialogueDetector | None = None,
    reconnect_guard: NetworkReconnectGuard | None = None,
    sunrise_h: float = GAME_DEFAULT_SUNRISE_H,
    sunset_h: float = GAME_DEFAULT_SUNSET_H,
    line_detector: str = "ai",
    line_segmenter: Any | None = None,
    tile_segmenter: Any | None = None,
) -> TreeChoppingResult:
    """Follow the white line from the start tile to the road's end, chopping beside every task tile once.

    `sunrise_h` / `sunset_h`: the player's in-game daylight setting (气象钟 → 日照, server time).
    """
    f_vision = (
        FoodVision(runtime=runtime)
        if food_vision is None
        else food_vision
    )
    scale_fn = lambda: getattr(runtime, "capture_horizontal_scale", 1.0)  # noqa: E731
    p_detector = pickup_detector
    if p_detector is None and pickup_hold_s is not None:
        p_detector = PickupDetector(horizontal_scale_fn=scale_fn)
    d_detector = (
        DialogueDetector(
            horizontal_scale_fn=scale_fn,
            vertical_scale_fn=lambda: getattr(runtime, "capture_vertical_scale", 1.0),
        ) if dialogue_detector is None else dialogue_detector
    )
    net_guard = NetworkReconnectGuard() if reconnect_guard is None else reconnect_guard

    req_detector = str(line_detector or "ai").strip().lower()
    if req_detector not in ("cv", "ai"):
        req_detector = "ai"
    active_detector = "cv"
    seg_backend = "cv"
    ai_seg: Any | None = None
    ai_tile_seg: Any | None = None
    if req_detector == "ai":
        if line_segmenter is not None:
            ai_seg = line_segmenter
        else:
            from obsyc.agent.inland_ai import get_inland_segmenter

            ai_seg = get_inland_segmenter()
        if ai_seg is not None:
            active_detector = "ai"
            seg_backend = str(getattr(ai_seg, "backend", "ai"))
        else:
            seg_backend = "ai_fallback_cv"
            runtime.log("AI 语义分割模型不可用，自动砍树白线识别已自动回退至经典视觉方案。")
        if tile_segmenter is not None:
            ai_tile_seg = tile_segmenter
        else:
            from obsyc.agent.tree_chopping.tile_ai import get_chop_tile_segmenter

            ai_tile_seg = get_chop_tile_segmenter()
        if ai_tile_seg is None:
            runtime.log("砍树点 AI 语义分割模型不可用，砍树点识别已自动回退至颜色规则方案。")

    observe_ms_samples: list[float] = []

    def _observe(frame: Frame):
        t0 = time.perf_counter()
        view = observe_line_route(frame)
        if len(observe_ms_samples) < 256:
            observe_ms_samples.append((time.perf_counter() - t0) * 1000.0)
        return view

    def _observe_line_only(frame: Frame):
        t0 = time.perf_counter()
        if observe_line_route is _default_observe_line_route:
            view = observe_line_route(frame, include_tiles=False)
        else:
            view = observe_line_route(frame)
        if len(observe_ms_samples) < 256:
            observe_ms_samples.append((time.perf_counter() - t0) * 1000.0)
        return view

    nav = LineRouteNavigator(
        observe=_observe,
        observe_line_only=_observe_line_only,
        camera_move_fn=lambda *args, **kwargs: relative_camera(*args, **kwargs),
        clock_hour_fn=lambda: game_hour_now(),
        sunrise_h=sunrise_h,
        sunset_h=sunset_h,
    )

    sampler = CoastalSampleCollector(mode="tree_chopping", controller=runtime.controller)
    cfg = _ChopRunConfig(
        vision=vision,
        food_vision=f_vision,
        pickup_detector=p_detector,
        dialogue_detector=d_detector,
        chop_hits=chop_hits,
        chop_interval_s=chop_interval_s,
        chop_hold_s=chop_hold_s,
        pickup_hold_s=pickup_hold_s,
        auto_eat=auto_eat,
        tree_cap=max(0, int(max_trees)),
        trust_min_area=TASK_AI_TRUST_AREA_PX if ai_tile_seg is not None else TASK_MIN_AREA_PX,
        observe=_observe,
        observe_line_only=_observe_line_only,
    )
    route = _ChopRouteState(
        memories=[],
        seen_tiles=[],
        behind_cleared={"west": -1e9, "east": -1e9},
    )

    set_line_segmenter(ai_seg)
    set_tile_segmenter(ai_tile_seg)
    try:
        if not ensure_axe_equipped(runtime, adapter, vision):
            return TreeChoppingResult(False, 0, 0, 0, "axe_equip_failed")

        start = nav.startup(
            runtime,
            adapter,
            align_camera=align_camera,
            missing_line_msg=(
                "未在角色脚下找到白线。白线路线需要：路面铺耕种土路，路中间印上「印花 → 绿茵场」白线，"
                "砍树点铺原始沙土路；请站在路线起点的白线上，并先把镜头转到白线朝屏幕上方延伸、"
                "前方一段不被树冠挡住，再启动。"
            ),
            no_camera_msg="白线没有朝屏幕上方延伸，且未开启自动转镜头：请把镜头转到路线朝前的方向再启动。",
            on_start_frame=lambda f: tc._save_trace_snapshot("00_start", f),
            on_aligned_frame=lambda f: tc._save_trace_snapshot("01_aligned", f),
        )
        if not start.ok or start.view is None:
            if start.reason == "empty_frame":
                runtime.log("未获取到游戏画面，自动砍树停止。")
            elif start.frame is not None:
                sampler.submit(
                    start.frame,
                    "tree_line_lost",
                    meta={
                        "frame_kind": "startup",
                        "reason": str(start.reason or "no_start_line"),
                        "line_detector": active_detector,
                        "seg_backend": seg_backend,
                    },
                    priority=True,
                )
            return TreeChoppingResult(False, 0, 0, 0, start.reason or "no_start_line")

        if start.frame is not None:
            sampler.submit(
                start.frame,
                "tree_startup",
                meta={
                    "frame_kind": "startup",
                    "lighting_hint": str(start.view.lighting),
                    "line_detector": active_detector,
                    "seg_backend": seg_backend,
                },
            )

        lighting_zh = lighting_label_zh(start.view.lighting)
        detector_zh = f"AI 语义分割({seg_backend})" if active_detector == "ai" else "经典视觉"
        runtime.log(
            f"自动砍树已启动（白线路线：耕种土路 + 绿茵场白线，{detector_zh}，{lighting_zh}，"
            f"{_light_zh(start.light, sunrise_h, sunset_h, now_hour=game_hour_now())}；"
            f"{tc.chop_plan_zh(chop_hits, chop_interval_s, chop_hold_s)}，{tc.pickup_plan_zh(pickup_hold_s)}）。"
        )

        loop_idx = 0
        tc._reset_trace_sequence()
        step_budget = max(1, int(max_steps_without_tree))

        while nav.grid_steps - route.last_tree_step < step_budget and not runtime.stopped:
            t_loop = time.perf_counter()
            probe, chain_before, light = nav.consume_step_context()
            frame = runtime.capture()
            if frame is None:
                return TreeChoppingResult(False, route.trees_chopped, nav.grid_steps, route.food_eaten, "empty_frame")

            rec_res = net_guard.check_and_recover(runtime, frame, adapter=adapter, require_visual_hint=True)
            match rec_res:
                case NetworkOk():
                    pass
                case NetworkRecovered():
                    nav.reset_after_activity(runtime, adapter, align_camera=align_camera)
                    route.reset_leg_tracking()
                    continue
                case NetworkFatal() | NetworkStopped():
                    return TreeChoppingResult(
                        False, route.trees_chopped, nav.grid_steps, route.food_eaten, "network_disconnected"
                    )
                case _ as unreachable:
                    assert_never(unreachable)

            if (
                vision.tool_tab_ready
                and not vision.is_tool_visible(frame, runtime=runtime)
                and callable(getattr(runtime, "ocr", None))
            ):
                cleared, refreshed = dismiss_fishing_blocking_popup(runtime, frame)
                if cleared and refreshed is not None:
                    frame = refreshed

            if tc._has_vitality_exhausted_toast(runtime, frame):
                runtime.log(
                    f"检测到「联机生机值已耗尽」提示，自动砍树安全停止（共完成 {route.trees_chopped} 处砍树点）。"
                )
                return TreeChoppingResult(
                    True, route.trees_chopped, nav.grid_steps, route.food_eaten, "vitality_exhausted"
                )

            ok_stam, eaten_now, frame = tc._ensure_stamina(
                runtime, adapter, vision, f_vision, frame, auto_eat=auto_eat, dialogue_detector=d_detector
            )
            route.food_eaten += eaten_now
            if not ok_stam:
                return TreeChoppingResult.stamina_stop(
                    f_vision, route.trees_chopped, nav.grid_steps, route.food_eaten
                )
            if frame is None:
                continue

            if pickup_on_move and chain_before and not eaten_now:
                tc.pickup_on_walk_frame(runtime, adapter, p_detector, frame)

            state = nav.observe_frame(
                runtime,
                adapter,
                frame,
                probe=probe,
                chain_before=chain_before,
                light=light,
                align_camera=align_camera,
            )
            frame = state.frame
            view = state.view

            rail_followed = 0.0
            if state.rail_shift is not None:
                if tc._follow_road_shift(route.memories, list(view.tiles), state.progress_px, state.rail_shift):
                    rail_followed = state.rail_shift
            fresh_tiles = tc._track_chop_memories(route.memories, list(view.tiles), state.progress_px)
            _track_seen_tiles(route.seen_tiles, fresh_tiles, state.progress_px, route.memories)
            route.leg_pos_px = float(route.leg_pos_px + state.progress_px)

            loop_idx += 1
            tc._save_trace_step(loop_idx, frame)
            corner_log = (
                "-"
                if nav.corner is None
                else f"{nav.corner.side[0].upper()}{'J' if nav.corner.jog else ''}{nav.corner.dy:+.0f}"
            )
            runtime.log(
                f"#{loop_idx:03d} 步{nav.grid_steps} {_view_log(view)} "
                f"终点dy={'-' if nav.end_dy is None else f'{nav.end_dy:+.0f}'} "
                f"拐角={corner_log} "
                f"新砖={[(t.side, round(t.dx), round(t.dy)) for t in fresh_tiles]} 记忆={len(route.memories)} "
                f"速度={nav.fwd_speed:.0f}{f' 记忆随路平移={rail_followed:+.0f}' if rail_followed else ''} "
                f"感知={(time.perf_counter() - t_loop) * 1000.0:.0f}ms",
                detail=True,
            )

            # 0. Missing leg under feet.
            miss_res = nav.handle_missing_line(runtime, adapter, state, walk_step_s=walk_step_s)
            if miss_res == "lost":
                tc._save_trace_snapshot("03_route_end", frame)
                sampler.submit(
                    frame,
                    "tree_line_lost",
                    meta={
                        "frame_kind": "patrol",
                        "grid_steps": nav.grid_steps,
                        "trees_chopped": route.trees_chopped,
                        "line_detector": active_detector,
                        "seg_backend": seg_backend,
                    },
                    priority=True,
                )
                runtime.log(
                    f"看不到脚下的白线，自动砍树停止（共完成 {route.trees_chopped} 处砍树点）。"
                    "请检查白线是否连续、有没有被物件挡住。"
                )
                return TreeChoppingResult(False, route.trees_chopped, nav.grid_steps, route.food_eaten, "line_lost")
            if miss_res != "ok":
                continue

            # 1. Off the line: recenter before deciding anything else.
            recentered, shift_dx = nav.handle_off_line(runtime, adapter, state)
            if recentered:
                if shift_dx:
                    tc._shift_chop_memories(route.memories, shift_dx)
                    tc._shift_chop_memories(route.seen_tiles, shift_dx)
                continue

            # 2. Never-chopped task tile beside the current row: 进站.
            # With AI chop-tile segmentation, medium exposed corners (>= TASK_AI_TRUST_AREA_PX) are trusted in
            # one frame; smaller corners (and CV pieces) are confirmed in place when first spotted at feet row
            # instead of walking past and missing them forever.
            ready_tile, _ = tc._select_ready_side_tile(
                _trusted_tiles(fresh_tiles, route.seen_tiles, trust_min_area_px=cfg.trust_min_area)
            )
            untrusted_ready, approach_dy = tc._select_ready_side_tile(fresh_tiles)
            if ready_tile is None and untrusted_ready is not None and not runtime.stopped:
                runtime.sleep(0.06)
                if runtime.stopped:
                    break
                confirm_frame = runtime.capture()
                if confirm_frame is not None:
                    confirm_view = _observe(confirm_frame)
                    confirmed = _confirm_untrusted_ready_tile(untrusted_ready, confirm_view, route.memories)
                    if confirmed is not None:
                        ready_tile = confirmed
                        frame = confirm_frame
                        view = confirm_view
            for s in route.seen_tiles:
                if (
                    s.misses > 0
                    and s.hits >= SEEN_TILE_MIN_HITS
                    and (-tc.SIDE_APPROACH_DY_PX <= s.pred_dy < -tc.SIDE_READY_DY_PX)
                ):
                    approach_dy = s.pred_dy if approach_dy is None else max(approach_dy, s.pred_dy)
            backed_for_behind = False
            pre_chop_rail_x = view.rail_x
            pre_chop_facing = None if state.chain_before >= 1 else nav.lateral_facing
            if ready_tile is None:
                ready_tile = _hidden_ready_tile(route.seen_tiles)
                if ready_tile is not None:
                    runtime.log(
                        f"{'左' if ready_tile.side == 'west' else '右'}侧任务点此刻被树冠或角色挡住，"
                        "按之前看到的位置进站。",
                        detail=True,
                    )
            if ready_tile is None and ai_tile_seg is not None and not runtime.stopped:
                behind_tile = _select_behind_revealed_tile(
                    fresh_tiles,
                    route.memories,
                    behind_px=view.behind_px,
                    leg_pos_px=route.leg_pos_px,
                    cleared_up_to=route.behind_cleared,
                )
                if behind_tile is not None:
                    backup = _backup_to_behind_tile(
                        runtime,
                        adapter,
                        nav,
                        frame,
                        view,
                        behind_tile,
                        fresh_tiles,
                        route.memories,
                        route.seen_tiles,
                        route.leg_pos_px,
                        route.behind_cleared,
                        observe=_observe,
                        observe_line_only=_observe_line_only,
                    )
                    route.leg_pos_px = backup.leg_pos_px
                    if backup.stopped:
                        break
                    if backup.ready_tile is None:
                        continue
                    ready_tile = backup.ready_tile
                    frame = backup.frame
                    pre_chop_rail_x = backup.rail_x
                    pre_chop_facing = backup.facing_side
                    backed_for_behind = True
            if ready_tile is not None:
                terminal, stopped_in_chop = _execute_and_record_chop(
                    runtime,
                    adapter,
                    nav,
                    cfg,
                    route,
                    ready_tile,
                    frame,
                    pre_rail_x=pre_chop_rail_x,
                    pre_facing=pre_chop_facing,
                    refresh_first=False if backed_for_behind else state.chain_before >= 1,
                )
                if terminal is not None:
                    return terminal
                if stopped_in_chop:
                    break
                continue

            # 3-5. Advance along the white line (corner / walk / end probe).
            extra_targets = (approach_dy,) if approach_dy is not None else ()
            steps_before_advance = nav.grid_steps
            adv = nav.advance(
                runtime,
                adapter,
                state,
                align_camera=align_camera,
                walk_step_s=walk_step_s,
                extra_targets=extra_targets,
                loop_at_end=False,
            )
            if adv.kind == "jog_reverted":
                if adv.lateral_shift_px:
                    tc._shift_chop_memories(route.memories, adv.lateral_shift_px)
                    tc._shift_chop_memories(route.seen_tiles, adv.lateral_shift_px)
                continue
            if adv.kind == "jog":
                tc._shift_chop_memories(route.memories, adv.lateral_shift_px)
                tc._shift_chop_memories(route.seen_tiles, adv.lateral_shift_px)
                route.reset_leg_tracking()
                continue
            if adv.kind in ("turned_corner", "peek_turned"):
                if adv.kind == "turned_corner" and adv.lateral_shift_px:
                    tc._shift_chop_memories(route.memories, adv.lateral_shift_px)
                    tc._shift_chop_memories(route.seen_tiles, adv.lateral_shift_px)
                tc._rotate_chop_memories(route.memories, adv.quarter_turns)
                _rotate_seen_tiles(route.seen_tiles, adv.quarter_turns)
                if adv.kind == "peek_turned" and adv.lateral_shift_px:
                    tc._shift_chop_memories(route.memories, adv.lateral_shift_px)
                    tc._shift_chop_memories(route.seen_tiles, adv.lateral_shift_px)
                route.reset_leg_tracking()
                continue
            if adv.kind == "corner_needs_camera":
                runtime.log("白线在此转弯，但未开启自动转镜头，自动砍树停止。")
                return TreeChoppingResult(
                    False, route.trees_chopped, nav.grid_steps, route.food_eaten, "corner_needs_camera"
                )
            if adv.kind == "route_end":
                acted, terminal, stopped_in_end, end_frame, end_view = _try_route_end_catchup(
                    runtime,
                    adapter,
                    nav,
                    cfg,
                    route,
                    frame,
                    view,
                    fresh_tiles,
                    peeked=nav.grid_steps != steps_before_advance,
                )
                if terminal is not None:
                    return terminal
                if stopped_in_end:
                    break
                if acted:
                    continue
                tc._save_trace_snapshot("03_route_end", end_frame)
                runtime.log(f"终点判定：{_view_log(end_view)}", detail=True)
                runtime.log(f"已沿白线走到路线终点，自动砍树完成（共完成 {route.trees_chopped} 处砍树点）。")
                return TreeChoppingResult(True, route.trees_chopped, nav.grid_steps, route.food_eaten, "route_end")

        if runtime.stopped:
            return TreeChoppingResult(False, route.trees_chopped, nav.grid_steps, route.food_eaten, "stopped")
        return tc._steps_without_tree_stop(runtime, step_budget, route.trees_chopped, nav.grid_steps, route.food_eaten)
    except tc.NavigationError:
        if runtime.stopped:
            tc._log_stopped_summary(runtime, route.trees_chopped)
        raise
    finally:
        set_line_segmenter(None)
        set_tile_segmenter(None)
        nav.close()
        adapter.release()
        from obsyc.agent.telemetry import record_task_metrics

        obs_p50: float | None = None
        if observe_ms_samples:
            ordered = sorted(observe_ms_samples)
            obs_p50 = round(ordered[len(ordered) // 2], 1)
        record_task_metrics(
            line_detector=req_detector,
            seg_backend=seg_backend,
            observe_ms_p50=obs_p50,
        )
