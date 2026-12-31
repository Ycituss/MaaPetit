"""Carry short fish tracks across patrol, shore approach and the first aiming frame."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from obsyc.agent.adaptive_flick import scene_sample, scene_transform
from obsyc.agent.flick_calibration import POND_MAX_INTERVAL, POND_MAX_SPEED, FlickTrial, XY
from obsyc.agent.img_types import Frame
from obsyc.agent.pond_response import PondResponse

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import FishShadow


@dataclass
class _Track:
    xy: XY
    gold: bool
    velocity: XY | None = None
    swimming_s: float = 0.0
    resting_s: float = 0.0
    source: XY | None = None


def _settled_translation(before: Frame, after: Frame) -> Frame | None:
    """Two independent banks must agree, even when there are too few corners for flow."""
    shifts = []
    for x in (64, 384):
        # Keep the player, quest list and action buttons out of both templates.
        roi = before[165:280, x:x + 192]
        if np.std(roi) < 3.5:
            continue
        search = after[137:308, x - 36:x + 228]
        score = cv2.matchTemplate(search, roi, cv2.TM_CCOEFF_NORMED)
        _, value, _, (u, v) = cv2.minMaxLoc(score)
        if value >= 0.75:
            shifts.append((u - 36, v - 28))
    if len(shifts) != 2 or math.dist(*shifts) > 2.0:
        return None
    dx, dy = np.mean(shifts, axis=0)
    return np.array([[1., 0., dx], [0., 1., dy]])


class PondPatrol:
    """Only the last grayscale frame and the current observations are retained."""

    def __init__(self, min_speed: float) -> None:
        self.min_speed = min_speed
        self.scene: Frame | None = None
        self.at = 0.0
        self.tracks: list[_Track] = []
        self.response = PondResponse()

    def _project(self, scene: Frame, dt: float, *, zoom: bool = False) -> list[_Track]:
        if self.scene is None or not 0.04 <= dt <= POND_MAX_INTERVAL:
            return []
        points = [(round(t.xy[0]), round(t.xy[1])) for t in self.tracks]
        matrix = scene_transform(self.scene, scene, points, patrol=True, zoom=zoom)
        if matrix is None and not zoom:
            matrix = _settled_translation(self.scene, scene)
        if matrix is None:
            return []
        projected = []
        for t in self.tracks:
            x, y = matrix @ (*t.xy, 2.0)
            velocity = None
            if t.velocity is not None:
                vx, vy = matrix[:, :2] @ t.velocity
                velocity = float(vx), float(vy)
            projected.append(_Track((float(x), float(y)), t.gold, velocity, t.swimming_s, t.resting_s, t.xy))
        return projected

    @staticmethod
    def _match(old: list[_Track], fishes: list[FishShadow], fish: FishShadow, dt: float) -> _Track | None:
        # Only a one-to-one association may supply velocity. Ambiguity does
        # not change which fish the ordinary steering logic can aim at.
        radius = POND_MAX_SPEED * dt
        matches = [t for t in old if math.dist(t.xy, (fish.cx, fish.cy)) <= radius]
        if len(matches) != 1 or matches[0].gold != fish.is_gold:
            return None
        t = matches[0]
        return t if sum(math.dist(t.xy, (f.cx, f.cy)) <= radius for f in fishes) == 1 else None

    def prepare(self, frame: Frame, detect: Callable[[Frame], list[FishShadow]], now: float) -> None:
        """Use the last unzoomed capture while waiting for the aiming UI to open."""
        if self.scene is None or now - self.at < 0.04 or np.array_equal(scene_sample(frame), self.scene):
            return
        self.observe(frame, detect(frame), now, settled=True)

    def observe(self, frame: Frame, fishes: list[FishShadow], now: float, *, settled: bool = False) -> None:
        if not fishes:
            self.scene, self.tracks = None, []
            return
        scene = scene_sample(frame)
        # Shore approach may scan the same confirmation capture again.
        if self.scene is not None and np.array_equal(scene, self.scene):
            if [(f.cx, f.cy, f.is_gold) for f in fishes] == [(*t.xy, t.gold) for t in self.tracks]:
                return
        dt = now - self.at
        old = self._project(scene, dt)
        if settled and not old:
            # Do not replace a measured patrol trajectory with an unregistered frame.
            return
        self.scene, self.at, self.tracks = scene, now, []
        for f in fishes:
            current = _Track((f.cx, f.cy), f.is_gold)
            self.tracks.append(current)
            prev = self._match(old, fishes, f, dt)
            if prev is None:
                continue
            if settled:
                current.source = prev.source
            vx, vy = (f.cx - prev.xy[0]) / dt, (f.cy - prev.xy[1]) / dt
            if math.hypot(vx, vy) < self.min_speed:
                current.resting_s = prev.resting_s + dt
            else:
                continuing = prev.velocity is not None and vx * prev.velocity[0] + vy * prev.velocity[1] > 0
                if settled and prev.velocity is not None and not continuing:
                    continue
                if continuing and prev.velocity is not None:
                    # Average displacement over elapsed time, so a very short
                    # last frame does not amplify a one-pixel center wobble.
                    weight = min(prev.swimming_s, POND_MAX_INTERVAL)
                    vx = (vx * dt + prev.velocity[0] * weight) / (dt + weight)
                    vy = (vy * dt + prev.velocity[1] * weight) / (dt + weight)
                current.velocity = vx, vy
                current.swimming_s = prev.swimming_s + dt if continuing else dt

    def handoff(
        self, trial: FlickTrial, frame: Frame, fishes: list[FishShadow], initial: FishShadow,
        live: FishShadow, now: float, max_lead: float, *, snap_radius: float | None = None,
    ) -> str:
        """Seed only the predictor. Calibration still starts with a real ring and fish."""
        motion = trial.pond_motion
        dt = now - self.at
        if motion is None or motion.last is None or not 0.04 <= dt <= max(POND_MAX_INTERVAL, self.response.delay(0)):
            return "观测中断或过期"
        anchor = initial.cx, initial.cy
        selected = [t for t in self.tracks if (t.source or t.xy) == anchor and t.gold == initial.is_gold]
        if len(selected) != 1 or live.is_gold != initial.is_gold:
            return "停步复核未匹配原鱼影"
        target = selected[0]
        unique = len(self.tracks) == len(fishes) == 1 and fishes[0] is live
        if target.source is not None and snap_radius is not None:
            # Ignore other schools outside the aiming engine's full zoom
            # search radius. Never infer a velocity across competing matches.
            candidates = [f for f in fishes if f.is_gold == target.gold
                          and math.dist(target.xy, (f.cx, f.cy)) <= snap_radius]
            origins = [t for t in self.tracks if t.gold == live.is_gold
                       and math.dist(t.xy, (live.cx, live.cy)) <= snap_radius]
            unique = (len(candidates) == len(origins) == 1 and candidates[0] is live and origins[0] is target)
        if target.source is not None and unique:
            if target.velocity is None:
                motion.resting_s = target.resting_s
                return "停步复核静止或转向"
            motion.carry(target.velocity, target.swimming_s, dt, max_lead)
            vx, vy = target.velocity
            return f"停步测速 ({vx:.1f},{vy:.1f})px/s，预判 {motion.horizon:.3f}s"
        projected = self._project(scene_sample(frame), dt, zoom=True)
        if not projected:
            # During the rod zoom the translation can be unobservable. Only
            # transfer a measured patrol heading for a single unambiguous fish.
            # Never use the jump between views to estimate swimming speed.
            if unique and target.velocity is not None:
                motion.carry(target.velocity, target.swimming_s, dt, max_lead)
                return f"沿用巡逻方向，间隔 {dt:.3f}s，预判 {motion.horizon:.3f}s"
            return "镜头位移无法确认"
        prev = self._match(projected, fishes, live, dt)
        if prev is None or not any(
            new is prev and old is target
            for old, new in zip(self.tracks, projected)
        ):
            return "鱼影匹配不唯一或已换鱼"
        motion.swimming_s, motion.resting_s = prev.swimming_s, prev.resting_s
        if target.source is not None and prev.velocity is not None:
            motion.carry(prev.velocity, prev.swimming_s, dt, max_lead)
            return f"停步测速并跨镜头匹配，预判 {motion.horizon:.3f}s"
        motion.advance(trial, prev.xy, (live.cx, live.cy), dt, min_speed=self.min_speed,
                       max_lead=max_lead, patrol_velocity=prev.velocity, opening=True)
        return (f"间隔 {dt:.3f}s，镜头位移 ({prev.xy[0]-initial.cx:.1f},{prev.xy[1]-initial.cy:.1f})，"
                f"游动 {motion.swimming_s:.2f}s，停留 {motion.resting_s:.2f}s")
