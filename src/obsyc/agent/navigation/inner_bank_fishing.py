"""Track passing schools and position the player along the segmented pond's inner bank."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.coastal_vision import FishShadow, match_fish_shadow, select_fish_shadows
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    INLAND_FISH_MAX_DIST_PX, INLAND_FISH_MIN_Y, SkipZone, is_fish_separated_by_land_barrier, shift_skip_zones,
)
from obsyc.agent.navigation.inner_bank import CoastalSwim, InnerBankRoute, coastal_background_shift, match_on_bank
from obsyc.agent.navigation.inner_bank_cast import (
    POND_TRACK_DISTANCE, POND_WALK_PX_PER_SEC, BankPosition, bank_cast_in_range, bank_position, bank_targets, scan_behind,
)
from obsyc.agent.task_control import task_time
from obsyc.agent.passive_poll import poll_passive_frame

if TYPE_CHECKING:
    from obsyc.agent.daily.runtime import Runtime

Move = Callable[[tuple[str, ...], float], None]
Detect = Callable[[Frame, Frame | None], list[FishShadow]]
Segment = Callable[[Frame], InlandSegResult | None]


def eligible_shadows(
    raw: list[FishShadow], quality: str, zones: list[SkipZone], now: float, *, tracking: bool = False,
) -> list[FishShadow]:
    limit = POND_TRACK_DISTANCE if tracking else INLAND_FISH_MAX_DIST_PX
    return [
        f for f in select_fish_shadows(raw, quality)
        if f.cy >= INLAND_FISH_MIN_Y and f.dist_to_player <= limit
        and not any(exp > now and math.hypot(f.cx-x, f.cy-y) <= 32 for x, y, exp in zones)
    ]


def fish_edge_gap(fish: FishShadow, xy: tuple[int, int]) -> float:
    """Shortest distance to the fish box, including the end facing the float."""
    x, y, w, h = fish.box
    return math.hypot(max(x-xy[0], xy[0]-x-w, 0), max(y-xy[1], xy[1]-y-h, 0))


def _landmark_shift(before: Frame, after: Frame, water: Frame) -> tuple[float, float] | None:
    """Follow dry landmarks when the larger camera estimate has low confidence."""
    if before.ndim != 3 or before.shape != after.shape or before.shape[:2] != (720, 1280):
        return None
    valid = np.zeros((720, 1280), np.uint8)
    valid[124:580, 128:1140] = 255
    valid[125:238, :320] = 0
    valid[250:545, 524:756] = 0
    valid[water > 0] = 0
    prev, fresh = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (before, after))
    seeds = cv2.goodFeaturesToTrack(prev, 96, 0.005, 14, mask=valid, blockSize=7)
    if seeds is None or len(seeds) < 6:
        return None
    new, found, err = cv2.calcOpticalFlowPyrLK(prev, fresh, seeds, np.empty_like(seeds), winSize=(27, 27), maxLevel=4)
    if new is None or found is None or err is None:
        return None
    old, back, _ = cv2.calcOpticalFlowPyrLK(fresh, prev, new, np.empty_like(new), winSize=(27, 27), maxLevel=4)
    if old is None or back is None:
        return None
    good = ((found.ravel() > 0) & (back.ravel() > 0) & (err.ravel() < 16)
            & (np.linalg.norm((old-seeds).reshape(-1, 2), axis=1) < 3))
    displacements = (new-seeds).reshape(-1, 2)[good]
    if len(displacements) < 5:
        return None
    median = np.median(displacements, axis=0)
    inliers = np.linalg.norm(displacements-median, axis=1) < 24
    if np.count_nonzero(inliers) < max(5, len(displacements)*0.55):
        return None
    dx, dy = np.median(displacements[inliers], axis=0)
    return float(dx), float(dy)


def _pond_cast_pan(before: Frame, after: Frame) -> tuple[int, int] | None:
    """Estimate large pans by matching the grass/water boundary around the player."""
    if before.shape != after.shape or before.shape != (720, 1280, 3):
        return None

    def bank(img: Frame) -> Frame:
        b, g, _ = cv2.split(cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA))
        return cv2.GaussianBlur(cv2.subtract(g, b), (3, 3), 0.8)

    patch = bank(before)[60:120, 90:225]
    if patch.std() < 9:
        return None
    scores = cv2.matchTemplate(bank(after), patch, cv2.TM_CCOEFF_NORMED)
    _, high, _, (x, y) = cv2.minMaxLoc(scores)
    dx, dy = 4*(x-90), 4*(y-60)
    if high < 0.73 or math.hypot(dx, dy) < 65:
        return None
    # A plain straight edge can slide along its tangent. Reject ambiguous peaks.
    scores[max(0, y-12):y+13, max(0, x-12):x+13] = -1
    if cv2.minMaxLoc(scores)[1] > high - 0.035:
        return None
    return dx, dy


FishScan = Callable[[Frame], list[FishShadow]]


def paired_bank_scan(
    frame: Frame, target: FishShadow, partner: FishShadow | None,
) -> Callable[[FishScan], FishScan]:
    """Keep the patrol choice through a two-shadow camera pan on rod lift."""
    armed = True

    def wrap(scan: FishScan) -> FishScan:
        nonlocal armed
        if not armed:
            return scan  # a recast has its own target and camera
        armed = False
        current, other = target, partner
        paired = False
        decided = False

        def detect(image: Frame) -> list[FishShadow]:
            nonlocal current, other, paired, decided
            hits = scan(image)
            # Predictive aim can sample the pre-lift frame for velocity first.
            if image is frame or not hits or (decided and not paired):
                return hits
            decided = True
            pair = [f for f in hits if f.is_gold == current.is_gold and f.source == current.source]
            if len(pair) != 2:
                if paired and len(pair) == 1 and other is not None:
                    fish = pair[0]
                    # The ring can briefly hide our fish and leave only its neighbour.
                    gap = math.hypot(fish.cx - other.cx, fish.cy - other.cy)
                    span = math.hypot(current.cx - other.cx, current.cy - other.cy)
                    if gap < 0.75 * span and gap + 35 < math.hypot(fish.cx - current.cx, fish.cy - current.cy):
                        return [f for f in hits if f is not fish]
                    current = fish
                return hits

            chosen, neighbour = pair
            # A camera translation cancels in the vector between two fish.
            # Test both assignments without relying on detector order.
            if other is not None:
                dx, dy = current.cx - other.cx, current.cy - other.cy
                if (chosen.cx - neighbour.cx) * dx + (chosen.cy - neighbour.cy) * dy < 0:
                    chosen, neighbour = neighbour, chosen
                residual = math.hypot(chosen.cx - neighbour.cx - dx, chosen.cy - neighbour.cy - dy)
                span = math.hypot(dx, dy)
                if span < 50 or residual > 0.6 * span:
                    return hits
            else:
                # The second fish may only enter the view as the rod lifts.
                pan = _pond_cast_pan(frame, image)
                if pan is None:
                    return hits
                expected = current.cx + pan[0], current.cy + pan[1]
                chosen, neighbour = sorted(pair, key=lambda f: math.dist(expected, (f.cx, f.cy)))
                if math.dist(expected, (chosen.cx, chosen.cy)) > 85:
                    return hits
            current, other, paired = chosen, neighbour, True
            return [f for f in hits if f is not neighbour]

        return detect

    return wrap


def _show_stance(step: BankPosition | None, fish: FishShadow) -> None:
    """Retain the walked arc and mark the casting station with the arrow's start dot."""
    if step is None or not step.path:
        video_annotations.publish("path", ())
        return
    path = step.path
    # Keep the end of long arcs when downsampling for the preview channel.
    stride = max(1, math.ceil((len(path) - 1) / 23))
    video_annotations.publish("path", (path[-1], (fish.cx, fish.cy)), details=path[:-1:stride] + path[-1:])


def confirm_ring_school(
    runtime: Runtime, move: Move, ring: InnerBankRoute,
    previous: list[FishShadow], *, moving: bool,
    initial_frame: Frame | None = None,
    segment: Segment,
    detect: Detect,
    quality: str, skip_zones: list[SkipZone],
) -> tuple[FishShadow, Frame, Frame] | None:
    """Stop, match against the newly visible pool and recover a passed fish once."""
    direction = 1 if moving else 0
    backed = False
    locked = previous[:1]
    recoverable = bool(locked and ring.sightings.can_recheck(locked[0], moving=moving))
    ring.swim = CoastalSwim()
    if initial_frame is not None and locked and initial_frame.ndim == 3:
        ring.swim.observe(initial_frame, locked[0].cx, locked[0].cy, task_time.monotonic())
    for attempt in range(3):
        if runtime.stopped:
            break
        runtime.sleep(0.045 if moving and attempt == 0 else 0.02)
        if runtime.stopped:
            break
        frame = runtime.capture()
        if frame is None:
            break
        # The walk pulse has ended, so Alt+click is safe while the ring re-acquires.
        poll_passive_frame(runtime, frame)
        sr = segment(frame)
        if sr is None or sr.water_px < 2000:
            continue
        water = sr.water_mask
        raw = detect(frame, water)
        eligible = eligible_shadows(raw, quality, skip_zones, task_time.monotonic(), tracking=True)
        tracked = bank_targets(eligible, water, side=ring.side, quality=quality, tracking=True)
        # A brief step outside acquisition range can keep an existing lock,
        # never introduce a distant new target or relax the release radius.
        ready = [f for f in tracked if f.dist_to_player <= INLAND_FISH_MAX_DIST_PX or
                 match_on_bank(locked, [f], direction=direction) is not None]
        # Braking through a corner can displace both schools. Among valid
        # matches retain the shoreline order from this frame. The closest
        # screen position to the old box can belong to the next school.
        if direction > 0:
            target = next((f for f in ready if match_on_bank(locked, [f], direction=direction) is not None), None)
        else:
            target = match_on_bank(locked, ready, direction=direction)
        # A different fish persisting ahead for two frames does not confirm
        # the vanished trailing school. Give that school its one look back.
        returning = recoverable and not backed
        if target is None and attempt and not returning:
            target = match_on_bank(previous, ready, direction=0)
        if target is not None:
            ring.sightings.observe(raw, target, task_time.monotonic(), quality)
            if frame.ndim == 3:
                ring.swim.observe(frame, target.cx, target.cy, task_time.monotonic())
        video_annotations.publish_fish(raw, target, eligible=ready)
        if target is None:
            if attempt >= 1 and (not ready or returning):
                break
            previous = ready
            continue
        # The first observation after braking can already be behind the player.
        # The return step must always be followed by a new image and a new match.
        if not backed and attempt < 2 and not runtime.stopped and target.cy >= 540:
            step = bank_position(target, water, ring.side)
            if step is None or "backward" not in step.keys:
                return target, frame, water
            seconds = ring.backstep(target, task_time.monotonic())
            if seconds:
                seconds = min(seconds, step.length / 250 + 0.055)
                runtime.log(f"鱼影已到身后，沿内岸回退 {seconds:.2f} 秒后复核。", detail=True)
                _show_stance(step, target)
                move(step.keys, seconds)
                video_annotations.publish("path", ())
                previous, direction, backed = [target], -1, True
                locked = previous
                continue
        return (target, frame, water)
    if recoverable and not backed and not runtime.stopped:
        ring.sightings.remember_passed(locked[0], task_time.monotonic(), moving=moving)
    return None


def _ring_face_keys(fish: FishShadow) -> tuple[str, ...]:
    """Turn the rod toward the actual fish, independent of the last walking key."""
    dx, dy = fish.cx - 640, fish.cy - 450
    if abs(dx) + abs(dy) < 35:
        return ()
    horizontal = "left" if dx < 0 else "right"
    vertical = "forward" if dy < 0 else "backward"
    if abs(dy) <= 0.5 * abs(dx):
        return (horizontal,)
    if abs(dx) <= 0.5 * abs(dy):
        return (vertical,)
    return vertical, horizontal


def position_ring_cast(
    runtime: Runtime, move: Move, target: FishShadow, frame: Frame, *,
    ring: InnerBankRoute, segment: Segment, water: Frame | None,
    detect: Detect, target_quality: str, skip_zones: list[SkipZone], expired: Callable[[], bool],
    ground_shift: Callable[[Frame, Frame], tuple[float, float]], swim: CoastalSwim | None = None,
) -> tuple[FishShadow, Frame, Frame] | None:
    """Walk the inner bank, then identify the same fish after the camera settles."""
    if water is None:
        sr = segment(frame)
        if sr is None or sr.water_px < 2000:
            return None
        water = sr.water_mask
    if swim is None or swim.frame is not frame:
        swim = CoastalSwim(frame, (target.cx, target.cy), task_time.monotonic())
    side = ring.side
    last_step: BankPosition | None = None
    returning = task_time.monotonic() - ring.last_reverse < 2.0
    # Up to three strides and, if needed, one turn. Every input is followed
    # by the same fresh-frame identity and barrier checks before casting.
    strides_left = 3
    while True:
        if runtime.stopped or expired():
            return None
        # Discount a single measurement while the camera is still braking.
        weight = min(1.0 if swim.samples >= 2 else 0.45, 90.0 / max(1.0, math.hypot(swim.vx, swim.vy)))
        velocity = (swim.vx * weight, swim.vy * weight)
        step = bank_position(target, water, side, velocity=velocity) if strides_left else None
        if step is not None and last_step is not None:
            along = last_step.dx * step.dx + last_step.dy * step.dy
            if step.length < 48 or (along < 0 and step.length < 95 and bank_cast_in_range(target, water)):
                step = None
        _show_stance(step, target)
        if step is None or not step.keys:
            if not bank_cast_in_range(target, water):
                return None
            facing = _ring_face_keys(target)
            if not facing or (last_step is not None and facing == last_step.keys):
                break
            step = BankPosition((), facing)
            duration = 0.14 if returning else 0.075
        else:
            returning = "backward" in step.keys
            duration = min(0.56, step.length / POND_WALK_PX_PER_SEC + 0.04)
            ax, ay = step.path[-1]
            runtime.log(
                f"沿岸对齐鱼影，目标站位 ({ax},{ay})，{'+'.join(step.keys)} {duration:.2f} 秒。", detail=True,
            )
        old_water = water
        move(step.keys, duration)
        video_annotations.publish("path", ())
        matched = None
        dx, dy = 0.0, 0.0
        shift_known = False
        for _ in range(2):
            runtime.sleep(0.04)
            if runtime.stopped or expired():
                return None
            fresh = runtime.capture()
            if fresh is None:
                continue
            poll_passive_frame(runtime, fresh)
            sr = segment(fresh)
            if sr is None or sr.water_px < 2000:
                continue
            water = sr.water_mask
            shift = coastal_background_shift(frame, fresh, (target.cx, target.cy))
            dx, dy = shift if shift is not None else ground_shift(frame, fresh)
            shift_known = shift is not None or math.hypot(dx, dy) >= 4
            if -(dx*step.dx + dy*step.dy) < 24*step.length:
                landmarks = _landmark_shift(frame, fresh, old_water)
                if landmarks is not None:
                    dx, dy = landmarks
                    shift_known = True
            candidates = [
                f for f in select_fish_shadows(detect(fresh, water), target_quality)
                if f.source == target.source and 0.32*target.area_px <= f.area_px <= 3*target.area_px
                and f.dist_to_player <= POND_TRACK_DISTANCE and not is_fish_separated_by_land_barrier(f, water)
            ]
            matched = match_fish_shadow(
                candidates, (target.cx+dx, target.cy+dy), max_distance=105, is_gold=target.is_gold,
            )
            if -(dx*step.dx + dy*step.dy) < 24*step.length:
                # A featureless bank can leave the camera estimate at zero
                # after a full stride. Use the command only to associate one
                # visible fish, never to measure motion or move skip zones.
                expected = (target.cx-step.dx + velocity[0]*duration,
                            target.cy-step.dy + velocity[1]*duration)
                expected_px = round(expected[0]), round(expected[1])
                nearby = [
                    f for f in candidates
                    if f.is_gold == target.is_gold and .5*target.area_px <= f.area_px <= 2*target.area_px
                    and (math.dist((f.cx, f.cy), expected) <= 60 or
                         (math.dist((f.cx, f.cy), expected) <= 105 and fish_edge_gap(f, expected_px) <= 12))
                ]
                # A second fish can move into the old screen box during the
                # stride. Prefer the unique size-compatible match along the
                # commanded step if it also comes first on the current bank.
                if len(nearby) == 1 and nearby[0] is not matched and (
                    matched is None or bank_targets(
                        [matched, nearby[0]], water, side=side, quality=target_quality, tracking=True,
                    )[:1] == nearby
                ):
                    matched = nearby[0]
                    shift_known = False
            video_annotations.publish_fish(candidates, matched, eligible=candidates)
            if matched is not None:
                swim.observe_shifted(fresh, matched.cx, matched.cy, task_time.monotonic(),
                                     (dx, dy) if shift_known else None)
                ring.sightings.observe(candidates, matched, task_time.monotonic(), target_quality)
                frame, target = fresh, matched
                break
        if shift_known:
            skip_zones[:] = shift_skip_zones(skip_zones, shift_dx=dx, shift_dy=dy, now=task_time.monotonic())
        if matched is None:
            return None
        if not step.length:
            if video_annotations.listening():
                _show_stance(bank_position(target, water, side), target)
            break
        strides_left -= 1
        progress = -(dx * step.dx + dy * step.dy) / step.length
        if progress < 24:
            # No usable camera match is not evidence of a collision. Even
            # after an actual short stride check the remaining path once.
            if shift_known and last_step is not None:
                strides_left = 0
            runtime.log("岸边位移较小，按新画面复核站位。" if shift_known else
                        "背景匹配不足，按新岸线和鱼影复核站位。", detail=True)
        last_step = step
    if runtime.stopped or expired() or not bank_cast_in_range(target, water):
        return None
    return target, frame, water


def recent_sighting(
    ring: InnerBankRoute, water: Frame, now: float, ready: list[FishShadow],
) -> BankPosition | None:
    """Expose the trailing water once, then scan again before choosing a target."""
    lost_lock = ring.sightings.lost_lock
    last = ring.sightings.take(now)
    if last is None or (not lost_lock and last.cy < 510) or now - ring.last_reverse < 4:
        return None
    if ready:
        if lost_lock and match_on_bank([last], ready, direction=0) is not None:
            return None
        if not lost_lock and any(f.cy >= 400 for f in ready):
            return None
    step = scan_behind(water, ring.side)
    if step is None:
        return None
    return step
