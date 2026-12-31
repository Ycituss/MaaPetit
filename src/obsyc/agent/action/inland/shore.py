from __future__ import annotations

import math
import cv2
import numpy as np
import numpy.typing as npt
from collections.abc import Callable
from typing import Literal
from obsyc.agent import video_annotations
from obsyc.agent.coastal_vision import FishShadow, match_fish_shadow
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    SkipZone,
    filter_castable_inland_fishes,
    shift_skip_zones,
)
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.line_contour import LineContour2DPlan
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY
from obsyc.agent.passive_poll import poll_passive_frame
from .settings import (
    SHORE_APPROACH_MAX_PULSES,
    SHORE_APPROACH_FIRST_PULSE_S,
    SHORE_APPROACH_PULSE_S,
    SHORE_APPROACH_MIN_PULSE_S,
    SHORE_FACE_TURN_PULSE_S,
    SHORE_APPROACH_TURN_OVERHEAD_S,
    SHORE_APPROACH_STEP_OVERHEAD_S,
    SHORE_APPROACH_WALK_PX_PER_S,
    SHORE_APPROACH_SETTLE_S,
    SHORE_AIRWALL_STALL_PX,
    SHORE_AIRWALL_CONFIRM_STREAK,
    SHORE_ALREADY_AT_EDGE_PX,
    SHORE_EDGE_TARGET_PX,
    SHORE_EDGE_TOUCH_PX,
    SHORE_APPROACH_MAX_DISPLACEMENT_PX,
    SHORE_APPROACH_MAX_LINE_DIST_PX,
    SHORE_APPROACH_CLOSE_FISH_PX,
    SHORE_RETURN_FIRST_PULSE_S,
    SHORE_RETURN_PULSE_S,
    SHORE_RETURN_MAX_FIRST_PULSE_S,
    SHORE_RETURN_DONE_LINE_DIST_PX,
    _SHORE_FORESHORTENING_Y,
    _OPPOSITE_MOVE_KEY,
)
from .state import _ShoreApproachResult


def _measure_bank_motion(prev_frame: Frame, cur_frame: Frame) -> tuple[float, float] | None:
    """Measure background motion in 1280x720 px via FB-checked sparse LK optical flow.

    Unlike phase correlation with a fixed center player mask (which locks onto the
    mask edges or vertical white-line/shore stripes during fast sprints and reports
    near-zero shift), sparse corner tracking outside the player box tracks perspective
    walking/sprinting reliably while still reading < 1 px when stuck on an air wall.
    Returns ``None`` when too few consistent background corners are tracked.
    """
    if prev_frame.ndim < 2 or cur_frame.ndim < 2 or prev_frame.shape[:2] != cur_frame.shape[:2]:
        return None
    g1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g2 = cv2.cvtColor(cur_frame, cv2.COLOR_BGR2GRAY) if cur_frame.ndim == 3 else cur_frame
    s1 = cv2.resize(g1, (480, 270), interpolation=cv2.INTER_AREA)
    s2 = cv2.resize(g2, (480, 270), interpolation=cv2.INTER_AREA)
    mask = np.zeros((270, 480), dtype=np.uint8)
    mask[45:225, 75:405] = 255
    mask[112:195, 202:278] = 0  # exclude player sprite and immediate shadow
    pts = cv2.goodFeaturesToTrack(s1, maxCorners=80, qualityLevel=0.02, minDistance=12, mask=mask)
    if pts is None or len(pts) < 6:
        return None
    p2, st, _ = cv2.calcOpticalFlowPyrLK(s1, s2, pts, np.empty_like(pts), winSize=(21, 21), maxLevel=3)
    if p2 is None or st is None:
        return None
    p1_back, st_back, _ = cv2.calcOpticalFlowPyrLK(s2, s1, p2, np.empty_like(p2), winSize=(21, 21), maxLevel=3)
    if p1_back is None or st_back is None:
        return None
    fb_err = np.linalg.norm(pts - p1_back, axis=2).ravel()
    good = (st.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < 1.5)
    if int(good.sum()) < 5:
        return None
    d = (p2[good, 0] - pts[good, 0]) * (1280.0 / 480.0)
    med = np.median(d, axis=0)
    # Forward walking under 3D perspective spreads flow magnitude radially, so scale inlier tolerance.
    tol = max(6.0, 0.55 * float(math.hypot(float(med[0]), float(med[1]))))
    inliers = np.linalg.norm(d - med, axis=1) <= tol
    if int(inliers.sum()) < max(4, int(good.sum()) // 2):
        return None
    med = np.median(d[inliers], axis=0)
    return (float(med[0]), float(med[1]))


def _measure_ground_shift_px(prev_frame: Frame, cur_frame: Frame) -> tuple[float, float]:
    """Measure signed world shift `(dx, dy)` in 1280×720 px via phase correlation (excluding HUD & player)."""
    return _measure_ground_shift(prev_frame, cur_frame) or (0.0, 0.0)


def _measure_ground_shift(prev_frame: Frame, cur_frame: Frame) -> tuple[float, float] | None:
    """Like `_measure_ground_shift_px`, but `None` when the correlation is too weak to tell.

    Night, snow and sprint motion blur can all drop the response. That is no
    evidence of standing still, so stall checks must not read it as zero.
    """
    if prev_frame.ndim < 2 or cur_frame.ndim < 2 or prev_frame.shape[:2] != cur_frame.shape[:2]:
        return None
    h, w = prev_frame.shape[:2]
    y0, y1 = int(round(h * 120.0 / 720.0)), int(round(h * 600.0 / 720.0))
    x0, x1 = int(round(w * 200.0 / 1280.0)), int(round(w * 1080.0 / 1280.0))
    if y1 <= y0 + 20 or x1 <= x0 + 20:
        return None

    def _prep(img: Frame) -> npt.NDArray[np.float32]:
        crop = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        small = cv2.resize(gray, (440, 240), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Mask out the center player body so running-in-place leg/hair animation doesn't read as motion.
        med = float(np.median(small))
        small[92:182, 182:258] = med
        return small

    p1 = _prep(prev_frame)
    p2 = _prep(cur_frame)
    win = cv2.createHanningWindow((440, 240), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(p1, p2, window=win)
    if not (math.isfinite(sx) and math.isfinite(sy)) or response < 0.05:
        return None
    scale_x = float(x1 - x0) / 440.0 * (1280.0 / max(1, w))
    scale_y = float(y1 - y0) / 240.0 * (720.0 / max(1, h))
    return (float(sx) * scale_x, float(sy) * scale_y)


def _hold_keys_pulse(adapter: ForegroundInput, keys: tuple[str, ...], duration_s: float) -> None:
    """Simultaneously hold 1–2 logical movement bindings for `duration_s`, always releasing cleanly."""
    from .. import inland_lake_fishing as action

    if not keys or duration_s <= 0.0:
        return
    adapter.check()
    bindings = [adapter.bindings.get(k) for k in keys]
    held: list[Binding] = []
    try:
        for b in bindings:
            adapter._down(b)
            held.append(b)
        adapter.wait(duration_s, restore=False)
    finally:
        for b in reversed(held):
            action.release_binding(adapter, b)


def _choose_shore_approach_keys(
    target: FishShadow,
    water_mask: Frame | None = None,
) -> tuple[str, ...]:
    """Choose logical W/A/S/D key(s) pointing from player `(640, 450)` toward the nearest water edge of `target`."""
    aim_x, aim_y = float(target.cx), float(target.cy)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        h, w = water_mask.shape[:2]
        for i in range(1, 25):
            t = i / 25.0
            rx = 640.0 + (aim_x - 640.0) * t
            ry = 450.0 + (aim_y - 450.0) * t
            ix = max(0, min(w - 1, int(round(rx * w / 1280.0))))
            iy = max(0, min(h - 1, int(round(ry * h / 720.0))))
            if water_mask[iy, ix] > 0:
                aim_x, aim_y = rx, ry
                break

    dx = aim_x - 640.0
    dy = aim_y - 450.0
    keys: list[str] = []
    if dx < -65.0:
        keys.append("left")
    elif dx > 65.0:
        keys.append("right")
    if dy < -125.0:
        # When stepping sideways already reaches the adjacent bank, avoid stepping forward
        # prematurely so lower/beside fish do not scroll off the bottom of the frame.
        if (not keys) or (dy < -165.0 and abs(dy) > abs(dx) * 0.75):
            keys.append("forward")
    elif dy > 105.0:
        keys.append("backward")
    if not keys:
        if abs(dx) >= abs(dy):
            keys.append("left" if dx < 0.0 else "right")
        else:
            keys.append("forward" if dy <= 0.0 else "backward")
    return tuple(keys)


def _measure_shore_distance_px(
    target_xy: tuple[float, float],
    water_mask: Frame | None,
    *,
    player_xy: tuple[float, float] = (640.0, 450.0),
) -> float | None:
    """Measure 1280×720 pixel distance from `player_xy` to the first water pixel along the ray to `target_xy`."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    total = math.hypot(tx - px, (ty - py) / _SHORE_FORESHORTENING_Y)
    if total < 1.0:
        return 0.0
    for i in range(1, 33):
        t = i / 32.0
        rx = px + (tx - px) * t
        ry = py + (ty - py) * t
        ix = max(0, min(w - 1, int(round(rx * w / 1280.0))))
        iy = max(0, min(h - 1, int(round(ry * h / 720.0))))
        if water_mask[iy, ix] > 0:
            return total * t
    return None


def _shore_move_dir_unit(keys: tuple[str, ...]) -> tuple[float, float]:
    """Unit ground-plane movement vector `(vx, vy)` for logical movement `keys` (e.g. `left -> (-1, 0)`)."""
    vx = 0.0
    vy = 0.0
    for k in keys:
        if k == "left":
            vx -= 1.0
        elif k == "right":
            vx += 1.0
        elif k == "forward":
            vy -= 1.0
        elif k == "backward":
            vy += 1.0
    norm = math.hypot(vx, vy)
    return (vx / norm, vy / norm) if norm > 1e-6 else (0.0, 0.0)


def _measure_shore_distance_along_keys(
    keys: tuple[str, ...],
    water_mask: Frame | None,
    *,
    player_xy: tuple[float, float] = (640.0, 450.0),
    max_ray_px: float = 320.0,
) -> float | None:
    """Measure ground-plane distance (1280×720 px) from `player_xy` to first water along the walking direction."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    vx, vy = _shore_move_dir_unit(keys)
    if vx == 0.0 and vy == 0.0:
        return None
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    for i in range(1, 33):
        dist = max_ray_px * (i / 32.0)
        dx = vx * dist
        dy = vy * dist * _SHORE_FORESHORTENING_Y
        rx = px + dx
        ry = py + dy
        if rx < 0.0 or rx >= 1280.0 or ry < 0.0 or ry >= 720.0:
            break
        ix = max(0, min(w - 1, int(round(rx * w / 1280.0))))
        iy = max(0, min(h - 1, int(round(ry * h / 720.0))))
        if water_mask[iy, ix] > 0:
            return dist
    return None


def _effective_shore_distance_px(
    target_xy: tuple[float, float],
    keys: tuple[str, ...],
    water_mask: Frame | None,
) -> float | None:
    """Closest water distance considering both the actual walking direction and the ray toward the fish."""
    ray_dist = _measure_shore_distance_px(target_xy, water_mask)
    dir_dist = _measure_shore_distance_along_keys(keys, water_mask)
    if ray_dist is None:
        return dir_dist
    if dir_dist is None:
        return ray_dist
    return min(ray_dist, dir_dist)


def _estimate_shore_pulse_s(shore_dist_px: float | None, *, pulse_idx: int) -> float:
    """Estimate hold duration from measured distance to water edge to avoid long air-wall grinding."""
    cap = SHORE_APPROACH_FIRST_PULSE_S if pulse_idx == 0 else SHORE_APPROACH_PULSE_S
    if shore_dist_px is None:
        return cap
    gap_px = max(0.0, float(shore_dist_px) - SHORE_EDGE_TARGET_PX)
    overhead = SHORE_APPROACH_TURN_OVERHEAD_S if pulse_idx == 0 else SHORE_APPROACH_STEP_OVERHEAD_S
    return max(SHORE_APPROACH_MIN_PULSE_S, min(cap, overhead + gap_px / SHORE_APPROACH_WALK_PX_PER_S))


def _show_approach(keys: tuple[str, ...], duration: float) -> None:
    if video_annotations.listening():
        x, y = PLAYER_TILE_CENTER_XY
        dx, dy = _shore_move_dir_unit(keys)
        video_annotations.publish_focus(
            video_annotations.Focus.APPROACH, (x, y), (x + 135 * dx, y + 135 * dy), duration_ms=duration * 1000,
        )


def _approach_water_bank_side(
    runtime: Runtime,
    adapter: ForegroundInput,
    target: FishShadow,
    frame: Frame,
    *,
    water_side: int,
    detect_fish: FishDetectorFn,
    target_quality: str,
    skip_zones: list[SkipZone],
    water_mask: Frame | None = None,
    bank_aware: bool = False,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
) -> _ShoreApproachResult:
    """Water-edge patrol: after choosing a fish, strafe D/A toward the pond side until the bank air-wall.

    The water-edge route keeps the character ~50 px inland of the bank. Strafing sideways toward
    the water (``right`` when water is on the right, ``left`` when on the left) moves the character
    up to the shoreline air-wall before aiming, so the cast reticle lands in the water instead of
    appearing over the bank grass.
    """
    from .. import inland_lake_fishing as action

    side = int(water_side)
    if side == 0:
        side = 1 if float(target.cx) >= 640.0 else -1
    keys = ("right",) if side > 0 else ("left",)
    side_zh = "右" if side > 0 else "左"
    key_zh = "D" if side > 0 else "A"

    prev_frame = frame.copy()
    exp_x, exp_y = float(target.cx), float(target.cy)
    cum_dx = 0.0
    cum_dy = 0.0
    moved_pulses = 0
    stall_streak = 0
    hit_airwall = False
    cur_water_mask = water_mask

    for pulse_idx in range(SHORE_APPROACH_MAX_PULSES):
        if runtime.stopped:
            return _ShoreApproachResult(
                None, prev_frame, keys, moved_pulses, cum_dx, cum_dy, hit_airwall, water_mask=cur_water_mask
            )
        dur = SHORE_APPROACH_FIRST_PULSE_S if pulse_idx == 0 else SHORE_APPROACH_PULSE_S
        _show_approach(keys, dur)
        action._hold_keys_pulse(adapter, keys, dur)
        runtime.sleep(SHORE_APPROACH_SETTLE_S)
        cur_frame = runtime.capture()
        if cur_frame is None:
            break
        # Walking keys were released before the capture; approve a whitelisted
        # visit request now instead of missing it during the approach walk.
        poll_passive_frame(runtime, cur_frame)
        sdx, sdy = action._measure_ground_shift_px(prev_frame, cur_frame)
        step_dist = math.hypot(sdx, sdy)
        prev_frame = cur_frame.copy()
        cum_dx += sdx
        cum_dy += sdy
        exp_x += sdx
        exp_y += sdy
        if step_dist < SHORE_AIRWALL_STALL_PX:
            stall_streak += 1
            if stall_streak >= SHORE_AIRWALL_CONFIRM_STREAK:
                hit_airwall = True
                break
            continue
        stall_streak = 0
        moved_pulses += 1
        if math.hypot(cum_dx, cum_dy) >= SHORE_APPROACH_MAX_DISPLACEMENT_PX:
            break

    if moved_pulses > 0 or hit_airwall:
        if moved_pulses > 0 and not hit_airwall:
            runtime.sleep(0.08)
            settled = runtime.capture()
            if settled is not None:
                prev_frame = settled
        if cum_dx != 0.0 or cum_dy != 0.0:
            skip_zones[:] = shift_skip_zones(
                skip_zones, shift_dx=cum_dx, shift_dy=cum_dy, now=action.task_time.monotonic()
            )
        if segment_frame is not None:
            seg_now = segment_frame(prev_frame)
            if seg_now is not None and seg_now.water_px >= 2000:
                cur_water_mask = seg_now.water_mask
        wall_note = "已贴近水边空气墙" if hit_airwall else f"已向河岸靠近 {moved_pulses} 步"
        runtime.log(
            f"【水岸靠岸】选鱼后按 {key_zh}（河岸在人物{side_zh}侧）横向靠近河岸：{wall_note}"
            f"（累计位移 {int(round(math.hypot(cum_dx, cum_dy)))}px），准备瞄准抛竿。",
            detail=True,
        )

    detected_fishes = (
        detect_fish_with_water(prev_frame, cur_water_mask)
        if (detect_fish_with_water is not None and cur_water_mask is not None)
        else detect_fish(prev_frame)
    )
    fishes = filter_castable_inland_fishes(
        detected_fishes,
        target_quality=target_quality,
        skip_zones=skip_zones,
        now=action.task_time.monotonic(),
        water_mask=cur_water_mask,
        bank_aware=bank_aware,
    )
    matched = match_fish_shadow(fishes, (exp_x, exp_y), max_distance=185.0, is_gold=target.is_gold)
    if matched is None and fishes:
        ready = [f for f in fishes if action.is_ready_to_cast_inland(f)]
        matched = ready[0] if ready else fishes[0]
    video_annotations.publish_fish(detected_fishes, matched, eligible=fishes)
    return _ShoreApproachResult(
        matched, prev_frame, keys, moved_pulses, cum_dx, cum_dy, hit_airwall, water_mask=cur_water_mask
    )


def _approach_shore_airwall(
    runtime: Runtime,
    adapter: ForegroundInput,
    target: FishShadow,
    frame: Frame,
    *,
    detect_fish: FishDetectorFn,
    plan_line_fn: PlanLineFn,
    target_quality: str,
    skip_zones: list[SkipZone],
    water_mask: Frame | None = None,
    bank_aware: bool = False,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    plan_line_with_seg: Callable[[Frame, InlandSegResult | None], LineContour2DPlan] | None = None,
) -> _ShoreApproachResult:
    """Walk toward the fish/water until reaching the shoreline edge, avoiding unnecessary air-wall grinding."""
    from .. import inland_lake_fishing as action

    keys = _choose_shore_approach_keys(target, water_mask=water_mask)
    init_shore_dist = action._effective_shore_distance_px((target.cx, target.cy), keys, water_mask)
    already_at_edge = init_shore_dist is not None and init_shore_dist <= SHORE_ALREADY_AT_EDGE_PX
    already_close_no_mask = init_shore_dist is None and target.dist_to_player <= SHORE_APPROACH_CLOSE_FISH_PX
    if already_at_edge or already_close_no_mask:
        if any(k in ("left", "right", "backward") for k in keys):
            _show_approach(keys, SHORE_FACE_TURN_PULSE_S)
            action._hold_keys_pulse(adapter, keys, SHORE_FACE_TURN_PULSE_S)
            runtime.sleep(SHORE_APPROACH_SETTLE_S)
            turned_frame = runtime.capture()
            if turned_frame is not None:
                dx, dy = action._measure_ground_shift_px(frame, turned_frame)
                if dx != 0.0 or dy != 0.0:
                    skip_zones[:] = shift_skip_zones(
                        skip_zones, shift_dx=dx, shift_dy=dy, now=action.task_time.monotonic()
                    )
                frame = turned_frame
                if segment_frame is not None:
                    seg_turned = segment_frame(frame)
                    water_mask = (
                        seg_turned.water_mask
                        if (seg_turned is not None and seg_turned.water_px >= 2000)
                        else None
                    )
                runtime.log("已贴近水边，轻点朝水面转身后再抛竿。", detail=True)
                detected = (
                    detect_fish_with_water(frame, water_mask)
                    if (detect_fish_with_water is not None and water_mask is not None)
                    else detect_fish(frame)
                )
                fishes = filter_castable_inland_fishes(
                    detected,
                    target_quality=target_quality,
                    skip_zones=skip_zones,
                    now=action.task_time.monotonic(),
                    water_mask=water_mask,
                    bank_aware=bank_aware,
                )
                matched = match_fish_shadow(
                    fishes,
                    (float(target.cx) + dx, float(target.cy) + dy),
                    max_distance=185.0,
                    is_gold=target.is_gold,
                )
                video_annotations.publish_fish(detected, matched, eligible=fishes)
                if matched is not None:
                    target = matched
                return _ShoreApproachResult(
                    target, frame, keys, 0, dx, dy, already_at_edge, water_mask=water_mask
                )
        return _ShoreApproachResult(target, frame, (), 0, 0.0, 0.0, already_at_edge, water_mask=water_mask)

    dir_vx, dir_vy = _shore_move_dir_unit(keys)
    # Screen ground shift is opposite to the character's walking direction.
    exp_ux, exp_uy = -dir_vx, -dir_vy
    prev_frame = frame.copy()
    exp_x, exp_y = float(target.cx), float(target.cy)
    cum_dx = 0.0
    cum_dy = 0.0
    moved_pulses = 0
    stall_streak = 0
    hit_airwall = False
    last_step_dist = 0.0
    cur_shore_dist = init_shore_dist
    cur_water_mask = water_mask
    last_seg_now: InlandSegResult | None = None

    for pulse_idx in range(SHORE_APPROACH_MAX_PULSES):
        if runtime.stopped:
            return _ShoreApproachResult(
                None, prev_frame, keys, moved_pulses, cum_dx, cum_dy, hit_airwall, water_mask=cur_water_mask
            )
        dur = _estimate_shore_pulse_s(cur_shore_dist, pulse_idx=pulse_idx)
        _show_approach(keys, dur)
        action._hold_keys_pulse(adapter, keys, dur)
        runtime.sleep(SHORE_APPROACH_SETTLE_S)
        cur_frame = runtime.capture()
        if cur_frame is None:
            break
        poll_passive_frame(runtime, cur_frame)
        sdx, sdy = action._measure_ground_shift_px(prev_frame, cur_frame)
        step_dist = math.hypot(sdx, sdy)
        forward_shift = sdx * exp_ux + sdy * exp_uy / _SHORE_FORESHORTENING_Y
        prev_frame = cur_frame.copy()
        cum_dx += sdx
        cum_dy += sdy
        exp_x += sdx
        exp_y += sdy
        last_step_dist = step_dist

        seg_now: InlandSegResult | None = None
        last_seg_now = None
        cur_water_mask = None
        cur_shore_dist = None
        if segment_frame is not None:
            seg_now = segment_frame(cur_frame)
            last_seg_now = seg_now
            if seg_now is not None and seg_now.water_px >= 2000:
                cur_water_mask = seg_now.water_mask
                cur_shore_dist = action._effective_shore_distance_px((exp_x, exp_y), keys, cur_water_mask)

        stalled = step_dist < SHORE_AIRWALL_STALL_PX or forward_shift < SHORE_AIRWALL_STALL_PX
        if stalled:
            stall_streak += 1
            near_edge_stall = cur_shore_dist is not None and cur_shore_dist <= SHORE_EDGE_TOUCH_PX
            # Once the character has already taken a step (or is already verified right beside water),
            # a single stalled pulse confirms the air-wall — no need to grind into it a second time.
            # On pulse 0 away from water (or without segmentation), keep a confirming pulse because
            # pulse 0 can spend its duration turning the character 90° toward the pond.
            if moved_pulses >= 1 or stall_streak >= SHORE_AIRWALL_CONFIRM_STREAK or near_edge_stall:
                hit_airwall = True
                break
            continue

        stall_streak = 0
        moved_pulses += 1
        if cur_shore_dist is not None and cur_shore_dist <= SHORE_ALREADY_AT_EDGE_PX:
            hit_airwall = True
            break
        plan = plan_line_with_seg(cur_frame, seg_now) if plan_line_with_seg is not None else plan_line_fn(cur_frame)
        if not plan.found or plan.dist_to_line_px > SHORE_APPROACH_MAX_LINE_DIST_PX:
            break
        if math.hypot(cum_dx, cum_dy) >= SHORE_APPROACH_MAX_DISPLACEMENT_PX:
            break
        if cur_water_mask is None and math.hypot(exp_x - 640.0, exp_y - 450.0) <= SHORE_APPROACH_CLOSE_FISH_PX:
            break

    if moved_pulses > 0 or hit_airwall or cum_dx != 0.0 or cum_dy != 0.0:
        if last_step_dist >= SHORE_AIRWALL_STALL_PX and not isinstance(last_seg_now, InlandSegResult):
            runtime.sleep(0.06)
            settled = runtime.capture()
            if settled is not None:
                dx, dy = action._measure_ground_shift_px(prev_frame, settled)
                cum_dx += dx
                cum_dy += dy
                exp_x += dx
                exp_y += dy
                prev_frame = settled
                if segment_frame is not None:
                    settled_seg = segment_frame(prev_frame)
                    cur_water_mask = (
                        settled_seg.water_mask
                        if (settled_seg is not None and settled_seg.water_px >= 2000)
                        else None
                    )
                else:
                    cur_water_mask = None
        if cum_dx != 0.0 or cum_dy != 0.0:
            skip_zones[:] = shift_skip_zones(
                skip_zones, shift_dx=cum_dx, shift_dy=cum_dy, now=action.task_time.monotonic()
            )
        wall_note = "已贴近水边空气墙" if hit_airwall else f"已向水边靠拢 {moved_pulses} 步"
        runtime.log(f"{wall_note}（累计位移 {int(round(math.hypot(cum_dx, cum_dy)))}px），准备瞄准抛竿。", detail=True)

    detected_fishes = (
        detect_fish_with_water(prev_frame, cur_water_mask)
        if (detect_fish_with_water is not None and cur_water_mask is not None)
        else detect_fish(prev_frame)
    )
    fishes = filter_castable_inland_fishes(
        detected_fishes,
        target_quality=target_quality,
        skip_zones=skip_zones,
        now=action.task_time.monotonic(),
        water_mask=cur_water_mask,
        bank_aware=bank_aware,
    )
    matched = match_fish_shadow(fishes, (exp_x, exp_y), max_distance=185.0, is_gold=target.is_gold)
    if matched is not None and action.is_fish_separated_by_land_barrier(
        matched, cur_water_mask, bank_aware=bank_aware
    ):
        alt_ready = [
            f
            for f in fishes
            if f is not matched
            and action.is_ready_to_cast_inland(f, water_mask=cur_water_mask, bank_aware=bank_aware)
        ]
        if alt_ready:
            matched = alt_ready[0]
        else:
            alt_unblocked = [
                f
                for f in fishes
                if f is not matched
                and not action.is_fish_separated_by_land_barrier(f, cur_water_mask, bank_aware=bank_aware)
            ]
            if alt_unblocked:
                matched = alt_unblocked[0]
    if matched is None and fishes:
        ready = [f for f in fishes if action.is_ready_to_cast_inland(f, water_mask=cur_water_mask, bank_aware=bank_aware)]
        if ready:
            matched = ready[0]
        else:
            unblocked = [
                f for f in fishes if not action.is_fish_separated_by_land_barrier(f, cur_water_mask, bank_aware=bank_aware)
            ]
            matched = unblocked[0] if unblocked else fishes[0]
    video_annotations.publish_fish(detected_fishes, matched, eligible=fishes)
    return _ShoreApproachResult(
        matched, prev_frame, keys, moved_pulses, cum_dx, cum_dy, hit_airwall, water_mask=cur_water_mask
    )


def _return_to_white_line(
    runtime: Runtime,
    adapter: ForegroundInput,
    approach: _ShoreApproachResult,
    *,
    plan_line_fn: PlanLineFn,
    skip_zones: list[SkipZone],
    observation: tuple[Frame, LineContour2DPlan] | None = None,
    initial_frame: Frame | None = None,
    initial_seg: InlandSegResult | None = None,
    plan_line_with_seg: Callable[[Frame, InlandSegResult | None], LineContour2DPlan] | None = None,
    allow_cv_fallback: bool = True,
    done_line_dist_px: float = SHORE_RETURN_DONE_LINE_DIST_PX,
) -> None:
    """Step cleanly back toward the white line after leaving it to fish from the shoreline air-wall."""
    from .. import inland_lake_fishing as action

    if (
        runtime.stopped
        or not approach.keys
        or (approach.moved_pulses <= 0 and math.hypot(approach.cum_dx, approach.cum_dy) < 15.0)
    ):
        return
    if observation is None:
        frame = initial_frame if initial_frame is not None else runtime.capture()
        if frame is None:
            return
        if initial_frame is not None and initial_seg is not None and plan_line_with_seg is not None:
            plan = plan_line_with_seg(frame, initial_seg)
            if allow_cv_fallback and (not plan.found or plan.at_dead_end):
                plan = plan_line_fn(frame)
        else:
            plan = plan_line_fn(frame)
    else:
        frame, plan = observation
    if plan.found and plan.dist_to_line_px <= float(done_line_dist_px):
        return

    back_keys = tuple(_OPPOSITE_MOVE_KEY[k] for k in approach.keys if k in _OPPOSITE_MOVE_KEY)
    if not back_keys:
        return
    back_vx, back_vy = _shore_move_dir_unit(back_keys)
    # Tangential sliding along a bank does not have to be undone by walking inland.
    away_px = approach.cum_dx * back_vx + approach.cum_dy * back_vy / _SHORE_FORESHORTENING_Y
    first_dur = (
        max(
            SHORE_APPROACH_MIN_PULSE_S,
            min(SHORE_RETURN_MAX_FIRST_PULSE_S, SHORE_APPROACH_TURN_OVERHEAD_S + away_px / SHORE_APPROACH_WALK_PX_PER_S),
        )
        if away_px >= 15.0
        else SHORE_RETURN_FIRST_PULSE_S
    )
    exp_ux, exp_uy = -back_vx, -back_vy
    return_budget_px = max(
        35.0,
        (away_px if away_px >= 15.0 else math.hypot(approach.cum_dx, approach.cum_dy)) + 20.0,
    )
    max_pulses = (
        1
        if 0.0 < away_px <= 45.0
        else min(SHORE_APPROACH_MAX_PULSES + 1, max(2, approach.moved_pulses + 2))
    )
    prev_frame = frame.copy()
    cum_dx = 0.0
    cum_dy = 0.0
    returned_px = 0.0
    moved_back = 0
    stall_streak = 0
    for pulse_idx in range(max_pulses):
        if runtime.stopped:
            break
        dur = first_dur if pulse_idx == 0 else SHORE_RETURN_PULSE_S
        action._hold_keys_pulse(adapter, back_keys, dur)
        runtime.sleep(SHORE_APPROACH_SETTLE_S)
        nxt = runtime.capture()
        if nxt is None:
            break
        poll_passive_frame(runtime, nxt)
        sdx, sdy = action._measure_ground_shift_px(prev_frame, nxt)
        prev_frame = nxt.copy()
        cum_dx += sdx
        cum_dy += sdy
        nxt_plan = plan_line_fn(nxt)
        if nxt_plan.found and nxt_plan.dist_to_line_px <= float(done_line_dist_px):
            break
        step_dist = math.hypot(sdx, sdy)
        fwd_shift = sdx * exp_ux + sdy * exp_uy / _SHORE_FORESHORTENING_Y
        returned_px += max(0.0, fwd_shift)
        if returned_px >= return_budget_px:
            break
        if step_dist < SHORE_AIRWALL_STALL_PX or fwd_shift < SHORE_AIRWALL_STALL_PX:
            stall_streak += 1
            if moved_back >= 1 or stall_streak >= SHORE_AIRWALL_CONFIRM_STREAK:
                break
        else:
            stall_streak = 0
            moved_back += 1
    if cum_dx != 0.0 or cum_dy != 0.0:
        skip_zones[:] = shift_skip_zones(
            skip_zones, shift_dx=cum_dx, shift_dy=cum_dy, now=action.task_time.monotonic()
        )


FishDetectorFn = Callable[[Frame], list[FishShadow]]
PlanLineFn = Callable[[Frame], LineContour2DPlan]
RouteEndMode = Literal["turnaround", "stop"]
