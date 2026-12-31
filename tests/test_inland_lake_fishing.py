from __future__ import annotations

from collections.abc import Callable
import contextlib
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from obsyc.agent.action import cast_aim_mapping
from obsyc.agent.action import inland_lake_fishing as ilf
from obsyc.agent.action.inland_lake_fishing import (
    InlandLakeFishingAction,
    run_inland_lake_fishing,
)
from obsyc.agent.coastal_ai import FishDetection
from obsyc.agent.coastal_vision import (
    COASTAL_CAST_STRATEGY_SPECS,
    DEFAULT_COASTAL_CAST_STRATEGY,
    DEFAULT_INLAND_CAST_STRATEGY,
    INLAND_CAST_STRATEGY_SPECS,
    AimResult,
    CastReticle,
    CoastalAdaptiveTracker,
    FishShadow,
    aim_and_cast_reticle,
)
from obsyc.agent.daily.runtime import FULL_ROI, OCRHit, PopupCooldowns
from obsyc.agent.fishing_shared import CastCaught, CastEscaped, CastMiss, StaminaReady
from obsyc.agent.fishing_stats import VALID_MODES, FishingSessionTracker
from obsyc.agent.fishing_stop import parse_fishing_stop_policy
from obsyc.agent.game_keys import GameKeys
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.fishing_vision import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    radiant_screenshot_dir,
)
from obsyc.agent.inland_ai import (
    InlandSegResult,
    _gate_cv_components_by_neural_seed,
    extract_soil_guided_white_line,
    extract_soil_sandwich_white_line,
)
from obsyc.agent.inland_fishing_vision import (
    detect_inland_bobber,
    detect_inland_bobber_ripple,
    detect_inland_fish_shadows,
    filter_castable_inland_fishes,
    infer_cancel_hint,
    inland_cancel_cooldown_s,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    shift_skip_zones,
)
from obsyc.agent.navigation.line_contour import (
    LineContour2DPlan,
    plan_white_line_contour_2d,
    should_white_line_sprint,
    white_line_corner_ahead_px,
    white_line_corner_leg_slope,
    white_line_pivot_dx,
    white_line_steer_step,
)
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY

from .test_tree_chopping import _VirtualTileWorld

ROOT = Path(__file__).resolve().parents[1]
OX, OY = PLAYER_TILE_CENTER_XY


def _corner_mask(ahead: float, *, side: int = -1, turn_deg: float = 90.0) -> np.ndarray:
    """Line mask of a route turning `turn_deg` to `side` at a corner `ahead` px up the screen from the feet."""
    import cv2

    mask = np.zeros((720, 1280), dtype=np.uint8)
    vx, vy = float(OX), float(OY) - ahead
    cv2.line(mask, (OX, 719), (int(vx), int(vy)), 255, 18)
    ux, uy = side * math.sin(math.radians(turn_deg)), -math.cos(math.radians(turn_deg)) * 0.75
    cv2.line(mask, (int(vx), int(vy)), (int(vx + ux * 900), int(vy + uy * 900)), 255, 18)
    return mask


def _corner_plan(ahead: float, *, slope: float = 0.0, far_drop: float = 0.0) -> LineContour2DPlan:
    """Plan for a left 90 deg corner `ahead` px up the screen, as the planner sees it (within a few px and deg).

    The look-ahead points are 185 / 285 px from a point 24 px above the feet, the leg walked straight up from
    there and the next one across the screen, at `slope` on screen (a corner some way off a right angle). The far
    point lies `far_drop` px lower (pulled off the line by pale ground beside it).
    """

    def _point(arc: float) -> tuple[float, float]:
        up = ahead - 24.0
        if up >= arc:
            return (float(OX), float(OY) - 24.0 - arc)
        x = OX - math.sqrt(arc * arc - max(0.0, up) ** 2)
        return (x, float(OY) - ahead + (x - OX) * slope)

    def _bearing(xy: tuple[float, float]) -> float:
        return math.degrees(math.atan2(xy[0] - OX, (OY - xy[1]) / 0.75))

    near, far = _point(185.0), _point(285.0)
    far = (far[0], far[1] + far_drop)
    return LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=_bearing(near),
        preview_bearing_deg=_bearing(far),
        seed_xy=(float(OX), float(OY) - 170.0),
        target_xy=near,
        preview_xy=far,
        dist_to_line_px=8.0,
        reach_px=500.0,
        rear_px=1200,
        mask_px=12000,
    )


class _CornerWalk:
    """Walking up to the left corner of `_corner_plan`, `ahead` px up the screen, its next leg at `leg_slope`.

    Held `W` walks `px_per_s`, letting go glides on `glide_px`, and while `W` stays held between steps the
    character walks on `lag_px` after the frame is taken, before the step acts on it. Steps come 0.33 s apart, or
    farther after `pause`; `lose_next_tap` is the share of the next tap the character does not take,
    `misread_next` puts the corner that many px off in the next frame only, and `drop_far_next` the far
    look-ahead point that many px lower.
    """

    def __init__(
        self,
        ahead: float,
        *,
        px_per_s: float = 300.0,
        glide_px: float = 12.0,
        lag_px: float = 45.0,
        leg_slope: float = 0.0,
    ) -> None:
        self.ahead = float(ahead)
        self.px_per_s = float(px_per_s)
        self.glide_px = float(glide_px)
        self.lag_px = float(lag_px)
        self.leg_slope = float(leg_slope)
        self.held = False
        self.moved_held = False
        self.lose_next_tap = 0.0
        self.misread_next = 0.0
        self.drop_far_next = 0.0
        self.t = 0.0
        self.cam: list[int] = []
        # Per step: `W` held when the frame was taken, the corner as read from it, seconds walked, camera moves, status.
        self.steps: list[tuple[bool, float | None, float, int, str]] = []
        self._walked_s = 0.0
        self.runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        self.adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57)),
            check=lambda: None,
            foreground=lambda: True,
            _down=self._down,
            release_key=self._up,
            wait=self._wait,
        )
        self.patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: self.cam.append(int(dx)))

    def _down(self, _binding: object) -> None:
        if not self.held:
            self.moved_held = False
        self.held = True

    def _up(self, _code: int) -> None:
        if self.held and self.moved_held:
            self.ahead -= self.glide_px
        self.held = False

    def _wait(self, seconds: float, restore: bool = False) -> None:
        del restore
        if self.held:
            moved = self.px_per_s * seconds * (1.0 - self.lose_next_tap)
            self.lose_next_tap = 0.0
            self.ahead -= moved
            self.moved_held = self.moved_held or moved > 0.0
            self._walked_s += seconds

    def pause(self, seconds: float) -> None:
        self.t += float(seconds)

    def step(self) -> str:
        plan = _corner_plan(self.ahead + self.misread_next, slope=self.leg_slope, far_drop=self.drop_far_next)
        self.misread_next = self.drop_far_next = 0.0
        held = self.held
        if held:
            self.ahead -= self.lag_px
            self.moved_held = True
        self._walked_s = 0.0
        sent = len(self.cam)
        status, _ = self.patrol.step(
            self.runtime,
            self.adapter,
            np.zeros((720, 1280, 3), dtype=np.uint8),
            plan,
            now=self.t,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        self.t += 0.33
        self.steps.append((held, white_line_corner_ahead_px(plan), self._walked_s, len(self.cam) - sent, status))
        return status


class _DummyFishingVision:
    bite_ready = True
    tool_tab_ready = False
    rod_action_ready = False

    def is_tool_visible(self, _frame, _runtime=None, **_kw) -> bool:
        return True

    def is_fishing_rod_equipped(self, _frame, _runtime=None) -> bool:
        return True


class _DummyCoastalVision:
    reticle_ready = True


class _DummyFoodVision:
    ready = False


class _DummyDialogueDetector:
    def detect(self, _frame):
        return None


class _DummyNetworkGuard:
    def check_and_recover(self, _runtime, frame, **_kwargs):
        from obsyc.agent.network_recovery import NetworkOk

        return NetworkOk(frame=frame)


class _FakeFishAI:
    def __init__(self, detections: list[FishDetection]) -> None:
        self.detections = detections
        self.calls: list[dict[str, object]] = []

    def detect(self, bgr, **kwargs) -> list[FishDetection]:
        self.calls.append({"shape": bgr.shape, **kwargs})
        hud = kwargs.get("hud_mask")
        out: list[FishDetection] = []
        for det in self.detections:
            ix, iy = int(round(det.cx)), int(round(det.cy))
            if hud is not None and hud[iy, ix] > 0:
                continue
            out.append(det)
        return out


class InlandFishingVisionTests(unittest.TestCase):
    def test_direct_shore_reach_accounts_for_depth_and_both_sides(self) -> None:
        for side in (-1, 1):
            x = 640 + side * 271
            for y, ready in ((228, False), (270, True)):
                fish = FishShadow(x, y, 900, 75, (x - 30, y - 20, 60, 40), math.hypot(271, y - 420))
                with self.subTest(x=x, y=y):
                    self.assertTrue(is_ready_to_cast_inland(fish, at_shore=True))
                    self.assertEqual(is_ready_to_cast_inland(fish, at_shore=True, direct_cast=True), ready)
        # A larger screen distance along the bank is still in reach.
        side_fish = FishShadow(986, 601, 900, 75, (956, 581, 60, 40), 390)
        self.assertTrue(is_ready_to_cast_inland(side_fish, at_shore=True, direct_cast=True))

    def test_direct_reach_preserves_last_chance_to_approach_an_outside_corner(self) -> None:
        fish = FishShadow(832, 185, 900, 75, (802, 165, 60, 40), 305)
        water = np.full((720, 1280), 255, dtype=np.uint8)
        for turn, ready in ((-90, True), (90, False)):
            self.assertEqual(is_ready_to_cast_inland(
                fish, water_mask=water, direct_cast=True, approach_shore=True, corner_turn_deg=turn,
            ), ready)

    def test_detect_inland_fish_runs_without_ocean_mask_and_excludes_player_and_line(self) -> None:
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -6, -1)},
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            route_style="line",
        )
        frame = world.capture()
        fake_ai = _FakeFishAI(
            [
                # Real lake fish on the left side -> kept.
                FishDetection(cx=340.0, cy=320.0, box=(310, 300, 60, 40), area_px=1320, confidence=0.72, is_gold=False, dist_to_player=316.2),
                # False positive right on the player's body -> masked out.
                FishDetection(cx=640.0, cy=410.0, box=(620, 390, 40, 40), area_px=880, confidence=0.80, is_gold=False, dist_to_player=10.0),
                # False positive right on the white line ahead -> masked out.
                FishDetection(cx=float(OX), cy=220.0, box=(OX - 15, 205, 30, 30), area_px=495, confidence=0.65, is_gold=False, dist_to_player=200.0),
            ]
        )
        with patch("obsyc.agent.inland_fishing_vision.get_fish_detector", return_value=fake_ai):
            found = detect_inland_fish_shadows(frame, use_inland_seg=False)

        self.assertEqual(len(fake_ai.calls), 1)
        self.assertIsNone(fake_ai.calls[0]["water_mask"])
        self.assertEqual([(round(f.cx), round(f.cy)) for f in found], [(340, 320)])

        # Also verify white aiming reticle / fishing line pixels INSIDE water_mask are NOT masked as route line,
        # and warm olive sunset water automatically triggers the daylight-normalized dual pass.
        sunset_frame = np.full((720, 1280, 3), (35, 67, 64), dtype=np.uint8)
        import cv2
        cv2.circle(sunset_frame, (860, 360), 28, (245, 245, 245), 3)  # bright white reticle ring on water
        wm = np.zeros((720, 1280), dtype=np.uint8)
        wm[150:650, 700:1200] = 255
        dual_calls: list[float] = []

        class _SunsetFishAI:
            def detect(self, bgr, **kwargs):
                mean_b = float(bgr[300:420, 800:920, 0].mean())
                dual_calls.append(mean_b)
                hud = kwargs.get("hud_mask")
                # Verify reticle center in water is NOT masked out!
                assert hud is None or hud[360, 860] == 0
                # Simulate sunset fish only being detected on the daylight-normalized pass (higher blue channel).
                if mean_b > 80.0:
                    return [
                        FishDetection(
                            cx=860.0, cy=360.0, box=(835, 340, 50, 40), area_px=1000,
                            confidence=0.88, is_gold=False, dist_to_player=228.0,
                        )
                    ]
                return []

        with patch("obsyc.agent.inland_fishing_vision.get_fish_detector", return_value=_SunsetFishAI()):
            sunset_found = detect_inland_fish_shadows(sunset_frame, water_mask=wm)
        self.assertEqual(len(dual_calls), 2)
        self.assertGreater(dual_calls[1], dual_calls[0] + 40.0)
        self.assertEqual([(round(f.cx), round(f.cy)) for f in sunset_found], [(860, 360)])

    def test_land_barrier_detects_grass_bridge_and_wide_peninsula_but_allows_adjacent_pond(self) -> None:
        # 1. Adjacent pond right next to player on the right (x >= 710): reachable!
        adj_mask = np.zeros((720, 1280), dtype=np.uint8)
        adj_mask[180:600, 710:1220] = 255
        adj_fish = FishShadow(
            cx=920.0, cy=420.0, area_px=900, peak_contrast=75.0,
            box=(890, 400, 60, 40), dist_to_player=280.0, is_gold=False, source="ai_fish",
        )
        self.assertFalse(is_fish_separated_by_land_barrier(adj_fish, adj_mask))
        self.assertTrue(is_ready_to_cast_inland(adj_fish, water_mask=adj_mask))

        # 2. Grass land bridge separating south pond (y=360..600) and north pond (y=120..260).
        bridge_mask = np.zeros((720, 1280), dtype=np.uint8)
        bridge_mask[360:600, 710:1200] = 255
        bridge_mask[120:260, 710:1200] = 255
        north_fish = FishShadow(
            cx=900.0, cy=210.0, area_px=900, peak_contrast=75.0,
            box=(870, 190, 60, 40), dist_to_player=354.0, is_gold=False, source="ai_fish",
        )
        self.assertTrue(is_fish_separated_by_land_barrier(north_fish, bridge_mask))
        self.assertFalse(is_ready_to_cast_inland(north_fish, water_mask=bridge_mask))

        # 3. Wide grass peninsula (> 180px of solid land before water ahead-right).
        peninsula_mask = np.zeros((720, 1280), dtype=np.uint8)
        peninsula_mask[80:230, 720:1200] = 255
        self.assertTrue(is_fish_separated_by_land_barrier(north_fish, peninsula_mask))
        self.assertFalse(is_ready_to_cast_inland(north_fish, water_mask=peninsula_mask))

    def test_aim_unhides_reticle_upward_when_occluded_by_grass_edge(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
        moves: list[tuple[int, int]] = []
        calls = [0]

        def _fake_move(_ctrl, dx: int, dy: int = 0, **_kw) -> bool:
            moves.append((int(dx), int(dy)))
            return True

        def _fake_detect(_coastal, _rt, _img, **_kw):
            calls[0] += 1
            # Hidden beneath grass lip until first upward nudge pulls it into view!
            if not any(dy < 0 for _, dy in moves):
                return None
            return CastReticle(
                cx=820, cy=360, state="hit", score=0.95, coverage=0.95, transitions=0, inner_bright=0.85,
            )

        target = FishShadow(
            cx=820.0, cy=360.0, area_px=900, peak_contrast=75.0,
            box=(790, 340, 60, 40), dist_to_player=190.0, is_gold=False, source="ai_fish",
        )
        with (
            patch.object(world, "capture", return_value=frame),
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_fake_move),
            patch("obsyc.agent.coastal_vision.detect_runtime_reticle", side_effect=_fake_detect),
            patch("obsyc.agent.fishing_vision.set_left_hold"),
        ):
            res = aim_and_cast_reticle(
                world,
                world,
                _DummyCoastalVision(),
                _DummyFishingVision(),
                mode="strict",
                initial_target=target,
                ocean_side="right",
                fish_detector=lambda _f: [target],
                unhide_upward_on_miss=True,
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertTrue(any(dx == 0 and dy < 0 for dx, dy in moves))

    def test_aim_direct_first_move_works_for_straight_ahead_inland_target(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = FishShadow(
            cx=640.0, cy=180.0, area_px=900, peak_contrast=75.0,
            box=(610, 160, 60, 40), dist_to_player=240.0, is_gold=False, source="ai_fish",
        )
        ocean_side, cancel_dir = infer_cancel_hint(target)
        self.assertEqual((ocean_side, cancel_dir), (None, "down"))

        for enabled in (True, False):
            with self.subTest(direct_first_move=enabled):
                world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
                tracker = CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4.0, 4.0)
                moves: list[tuple[int, int]] = []
                rings = iter([
                    CastReticle("miss", 640, 500, 0.9, 0.4, 8, 50),
                    CastReticle("hit", 640, 180, 0.95, 0.97, 0, 195),
                ])

                def _fake_move(_ctrl, dx: int, dy: int = 0, **_kw) -> bool:
                    moves.append((int(dx), int(dy)))
                    return True

                with (
                    patch.object(world, "capture", return_value=frame),
                    patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_fake_move),
                    patch(
                        "obsyc.agent.coastal_vision.detect_runtime_reticle",
                        side_effect=lambda *_a, **_kw: next(rings),
                    ),
                    patch("obsyc.agent.fishing_vision.set_left_hold"),
                ):
                    res = aim_and_cast_reticle(
                        world,
                        world,
                        _DummyCoastalVision(),
                        _DummyFishingVision(),
                        mode="strict",
                        initial_target=target,
                        ocean_side=ocean_side,
                        cancel_direction=cancel_dir,
                        tracker=tracker,
                        fish_detector=lambda _f: [target],
                        direct_first_move=enabled,
                        unhide_upward_on_miss=True,
                    )

                self.assertEqual(res.status, "hit_cast")
                total_dy = sum(dy for _, dy in moves)
                if enabled:
                    self.assertLessEqual(total_dy, -900)
                    self.assertTrue(any("瞄准[首段直达]" in msg for msg in world.logs))
                else:
                    self.assertGreaterEqual(total_dy, -320)
                    self.assertFalse(any("瞄准[首段直达]" in msg for msg in world.logs))

    def test_filter_castable_quality_skip_zones_and_cancel_hint(self) -> None:
        normal_left = FishShadow(cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0, box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish")
        gold_right = FishShadow(cx=900.0, cy=300.0, area_px=1000, peak_contrast=74.0, box=(870, 280, 60, 40), dist_to_player=286.0, is_gold=True, source="ai_gold")
        far_ahead = FishShadow(cx=640.0, cy=140.0, area_px=800, peak_contrast=55.0, box=(620, 125, 40, 30), dist_to_player=280.0, is_gold=False, source="ai_fish")
        too_far = FishShadow(cx=90.0, cy=300.0, area_px=800, peak_contrast=60.0, box=(70, 280, 40, 40), dist_to_player=564.0, is_gold=False, source="ai_fish")

        self.assertEqual(
            [f.is_gold for f in filter_castable_inland_fishes([normal_left, gold_right, too_far], target_quality="gold_priority")],
            [True, False],
        )
        self.assertEqual(
            len(filter_castable_inland_fishes([normal_left, gold_right], target_quality="gold_only")),
            1,
        )
        self.assertEqual(
            len(filter_castable_inland_fishes([normal_left], skip_zones=[(355.0, 345.0, 100.0)], now=50.0)),
            0,
        )
        self.assertTrue(is_ready_to_cast_inland(normal_left))
        self.assertFalse(is_ready_to_cast_inland(far_ahead))
        # Asymmetric vertical band: high-up sunken pond fish (y=215) stays rejected, while
        # lower-half fish (y=659, dist=463) are reachable via downward camera pan!
        sunken_high = FishShadow(cx=840.0, cy=215.0, area_px=900, peak_contrast=70.0, box=(810, 195, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish")
        lower_reachable = FishShadow(cx=1036.0, cy=710.0, area_px=1200, peak_contrast=68.0, box=(980, 650, 112, 70), dist_to_player=491.0, is_gold=False, source="ai_fish")
        lower_too_far = FishShadow(cx=1110.0, cy=700.0, area_px=1200, peak_contrast=68.0, box=(1060, 650, 100, 70), dist_to_player=547.0, is_gold=False, source="ai_fish")
        self.assertFalse(is_ready_to_cast_inland(sunken_high))
        self.assertTrue(is_ready_to_cast_inland(lower_reachable))
        self.assertFalse(is_ready_to_cast_inland(lower_too_far))
        self.assertEqual(infer_cancel_hint(normal_left), ("left", None))
        self.assertEqual(infer_cancel_hint(gold_right), ("right", None))
        self.assertEqual(infer_cancel_hint(far_ahead), (None, "down"))
        self.assertGreaterEqual(inland_cancel_cooldown_s("out_of_range"), 2.0)
        self.assertGreaterEqual(inland_cancel_cooldown_s("no_reticle"), 1.0)

        shifted = shift_skip_zones([(350.0, 300.0, 100.0), (200.0, 200.0, 10.0)], shift_dx=10.0, shift_dy=80.0, now=50.0)
        self.assertEqual(shifted, [(360.0, 380.0, 100.0)])

    def test_filter_castable_uses_reach_envelope_and_pond_water(self) -> None:
        normal_left = FishShadow(
            cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0,
            box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
        )
        far_above = FishShadow(
            cx=640.0, cy=200.0, area_px=900, peak_contrast=62.0,
            box=(610, 180, 60, 40), dist_to_player=450.0, is_gold=False, source="ai_fish",
        )
        water = np.full((720, 1280), 255, dtype=np.uint8)
        self.assertEqual(
            filter_castable_inland_fishes([normal_left], water_mask=water),
            [normal_left],
        )
        self.assertEqual(
            filter_castable_inland_fishes([far_above], water_mask=water),
            [],
        )
        sparse = np.zeros((720, 1280), dtype=np.uint8)
        self.assertEqual(
            filter_castable_inland_fishes([normal_left], water_mask=sparse),
            [],
        )

    def test_confirm_inland_fish_passes_confirmation_mask_and_bank_awareness(self) -> None:
        from ._fishing_fakes import FakeRuntime

        fish = FishShadow(
            cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0,
            box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full((720, 1280), 255, dtype=np.uint8)

        def segment(_frame):
            return InlandSegResult(
                white_line_mask=water * 0,
                water_mask=water,
                white_line_px=0,
                water_px=water.size,
            )

        def sparse_segment(_frame):
            sparse = np.zeros((720, 1280), dtype=np.uint8)
            return InlandSegResult(
                white_line_mask=sparse,
                water_mask=sparse,
                white_line_px=0,
                water_px=2000,
            )

        def confirm(segment_frame, *, bank_aware: bool = False):
            return ilf._confirm_inland_fish(
                FakeRuntime(frames=[frame]),
                fish,
                lambda _frame: [fish],
                target_quality="all",
                skip_zones=[],
                segment_frame=segment_frame,
                bank_aware=bank_aware,
            )

        with patch(
            "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
            return_value=False,
        ):
            accepted = confirm(segment)
            rejected_water = confirm(sparse_segment)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted[0], fish)
        self.assertIsNone(rejected_water)

        with patch(
            "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
            side_effect=lambda _fish, _mask, *, bank_aware=False: bank_aware,
        ):
            rejected_bank = confirm(segment, bank_aware=True)
        self.assertIsNone(rejected_bank)

    def test_confirm_inland_fish_reuses_confirmation_mask_in_water_aware_detector(self) -> None:
        from ._fishing_fakes import FakeRuntime

        fish = FishShadow(
            cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0,
            box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full((720, 1280), 255, dtype=np.uint8)
        mask_calls: list[object] = []
        plain_calls: list[object] = []

        def segment(_frame):
            return InlandSegResult(
                white_line_mask=water * 0,
                water_mask=water,
                white_line_px=0,
                water_px=water.size,
            )

        def detect_with_water(_frame, water_mask):
            mask_calls.append(water_mask)
            return [fish]

        def detect_plain(_frame):
            plain_calls.append(_frame)
            return [fish]

        with patch(
            "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
            return_value=False,
        ):
            accepted = ilf._confirm_inland_fish(
                FakeRuntime(frames=[frame]),
                fish,
                detect_plain,
                target_quality="all",
                skip_zones=[],
                segment_frame=segment,
                detect_fish_with_water=detect_with_water,
            )
            no_mask = ilf._confirm_inland_fish(
                FakeRuntime(frames=[frame]),
                fish,
                detect_plain,
                target_quality="all",
                skip_zones=[],
                segment_frame=lambda _frame: None,
                detect_fish_with_water=detect_with_water,
            )
        self.assertIsNotNone(accepted)
        self.assertIsNotNone(no_mask)
        self.assertIs(accepted[0], fish)
        self.assertIs(no_mask[0], fish)
        self.assertEqual(len(mask_calls), 1)
        self.assertIs(mask_calls[0], water)
        self.assertEqual(len(plain_calls), 1)

    def test_bottom_to_top_fish_ordering_and_lateral_shore_approach(self) -> None:
        ahead_fish = FishShadow(
            cx=470.0, cy=290.0, area_px=900, peak_contrast=70.0,
            box=(440, 270, 60, 40), dist_to_player=214.0, is_gold=False, source="ai_fish",
        )
        lower_side_fish = FishShadow(
            cx=420.0, cy=510.0, area_px=900, peak_contrast=70.0,
            box=(390, 490, 60, 40), dist_to_player=238.0, is_gold=False, source="ai_fish",
        )
        same_band_far_fish = FishShadow(
            cx=230.0, cy=525.0, area_px=900, peak_contrast=70.0,
            box=(200, 505, 60, 40), dist_to_player=423.0, is_gold=False, source="ai_fish",
        )
        ordered = filter_castable_inland_fishes([ahead_fish, same_band_far_fish, lower_side_fish], target_quality="all")
        self.assertEqual([round(f.cy) for f in ordered], [510, 525, 290])

        # Side-ahead target should step purely sideways instead of walking forward past lower fish.
        self.assertEqual(ilf._choose_shore_approach_keys(ahead_fish), ("left",))
        far_ahead_center = FishShadow(
            cx=650.0, cy=240.0, area_px=900, peak_contrast=70.0,
            box=(620, 220, 60, 40), dist_to_player=180.0, is_gold=False, source="ai_fish",
        )
        self.assertEqual(ilf._choose_shore_approach_keys(far_ahead_center), ("forward",))

    def test_sprint_and_steering_rules_for_white_line_contour(self) -> None:
        straight = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=3.0, preview_bearing_deg=5.0,
            dist_to_line_px=12.0, reach_px=310.0, rear_px=1200, mask_px=12000,
        )
        bending = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=24.0, preview_bearing_deg=36.0,
            dist_to_line_px=20.0, reach_px=320.0, rear_px=1200, mask_px=12000,
        )
        near_end = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=2.0, preview_bearing_deg=2.0,
            dist_to_line_px=10.0, reach_px=150.0, rear_px=1200, mask_px=12000,
        )
        self.assertTrue(should_white_line_sprint(walking=True, plan=straight, straight_ticks=4))
        self.assertFalse(should_white_line_sprint(walking=True, plan=straight, straight_ticks=4, has_fish_candidate=True))
        self.assertFalse(should_white_line_sprint(walking=True, plan=bending, straight_ticks=4))
        self.assertFalse(should_white_line_sprint(walking=True, plan=near_end, straight_ticks=4))
        self.assertEqual(white_line_steer_step(2.0, 0.0), (False, 0))
        need_pivot, dx = white_line_steer_step(75.0, 20.0)
        self.assertTrue(need_pivot)
        self.assertGreater(dx, 200)

    def test_soil_sandwich_white_line_extracts_zbend_and_rejects_black_and_water(self) -> None:
        # Pure black frame must emit zero pixels.
        blk = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(extract_soil_sandwich_white_line(blk))), 0)

        # Synthetic 90-degree Z-bend brown soil road on green grass with a bright white line in the middle,
        # plus an adjacent water pond containing a bright white aiming circle that must be ignored.
        frame = np.full((720, 1280, 3), (45, 130, 55), dtype=np.uint8)  # green grass (BGR)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[180:600, 740:1200] = 255
        frame[water > 0] = (120, 115, 65)  # pond water
        import cv2

        # Bright reticle over water (must NOT be labeled as white line!)
        cv2.circle(frame, (920, 360), 32, (240, 245, 245), 3)

        # L/Z-bend tilled brown soil corridor + 18px white center line on the left side of the pond
        pts = np.array([(340, 680), (340, 480), (490, 480), (490, 220), (340, 220), (340, 80)], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (35, 80, 145), 76)  # warm brown tilled soil (BGR)
        cv2.polylines(frame, [pts], False, (225, 232, 238), 16)  # white route ribbon

        wl = extract_soil_sandwich_white_line(frame, water_mask=water)
        self.assertGreater(int(np.count_nonzero(wl)), 5000)
        # Both vertical and horizontal corner segments must be recovered
        self.assertGreater(int(np.count_nonzero(wl[465:495, 380:460])), 200)
        self.assertGreater(int(np.count_nonzero(wl[205:235, 380:460])), 200)
        # Zero leakage into water/reticle
        self.assertEqual(int(np.count_nonzero(wl[water > 0])), 0)

    def test_preferred_side_sign_prevents_horizontal_zbend_oscillation(self) -> None:
        # Symmetric horizontal line passing across the player's feet (split by player sprite mask into
        # left & right arms) where the left arm is slightly closer to the forward anchor point.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        line_mask = np.zeros((720, 1280), dtype=np.uint8)
        # Left arm slightly higher/closer to (640, 426), right arm slightly lower/further
        line_mask[395:415, 220:565] = 255
        line_mask[415:435, 725:1060] = 255
        neutral = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=0)
        locked_right = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=1)
        locked_left = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=-1)
        self.assertTrue(neutral.found)
        self.assertTrue(locked_right.found)
        self.assertTrue(locked_left.found)
        self.assertLess(neutral.bearing_deg, -45.0)
        self.assertGreater(locked_right.bearing_deg, 45.0)
        self.assertLess(locked_left.bearing_deg, -45.0)

    def test_soil_guided_white_line_recovers_cool_blue_night_track_and_rejects_waterfall(self) -> None:
        import cv2

        # Large-water night scene (60% pond + bright cyan waterfall foam) where global grass percentiles fail.
        frame = np.full((720, 1280, 3), (42, 92, 48), dtype=np.uint8)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[:420, :] = 255
        frame[water > 0] = (110, 95, 45)
        # Bright cyan-white waterfall edge along the upper pond cliff (must yield 0 pixels!)
        cv2.line(frame, (120, 390), (1160, 390), (255, 200, 115), 22)

        # Bottom tilled soil corner + cool-blue night white line (HSV S ~ 105, BGR=(226, 175, 135))
        pts = np.array([(460, 710), (540, 580), (960, 680)], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (78, 66, 72), 76)  # dark night charcoal-brown soil
        cv2.polylines(frame, [pts], False, (226, 175, 135), 16)  # cool-blue night white line

        soil_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.polylines(soil_mask, [pts], False, 255, 76)
        # Carve out the centerline as neural tilled_soil (class 3) sits beside white_line (class 1)
        cv2.polylines(soil_mask, [pts], False, 0, 16)

        wl = extract_soil_guided_white_line(frame, soil_mask, water_mask=water)
        self.assertGreater(int(np.count_nonzero(wl[540:, :])), 3000)
        self.assertEqual(int(np.count_nonzero(wl[:440, :])), 0)

    def test_offtrack_reacquire_recovers_overshot_corner_but_preserves_true_dead_end(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Case 1: Player overshot onto grass (~160 px above a 90-deg corner track below feet)
        corner_mask = np.zeros((720, 1280), dtype=np.uint8)
        pts = np.array([(480, 710), (560, 595), (980, 690)], dtype=np.int32)
        cv2.polylines(corner_mask, [pts], False, 255, 18)
        plan_reacq = plan_white_line_contour_2d(frame, seg_white_line_mask=corner_mask)
        self.assertTrue(plan_reacq.found)
        self.assertFalse(plan_reacq.at_dead_end)
        self.assertGreater(plan_reacq.bearing_deg, 60.0)
        self.assertGreater(plan_reacq.dist_to_line_px, 100.0)

        # Case 2: True straight dead-end (narrow vertical tail directly under feet, nothing ahead)
        dead_end_mask = np.zeros((720, 1280), dtype=np.uint8)
        dead_end_mask[465:710, 631:649] = 255
        plan_end = plan_white_line_contour_2d(frame, seg_white_line_mask=dead_end_mask)
        self.assertFalse(plan_end.found)
        self.assertTrue(plan_end.at_dead_end)

    def test_pivot_lock_does_not_force_180_uturn_on_zbend_or_overshoot(self) -> None:
        from types import SimpleNamespace
        from obsyc.agent.action.inland_lake_fishing import _ContinuousLinePatrol
        from obsyc.agent.navigation.line_contour import LineContour2DPlan

        cam_moves: list[int] = []
        patrol = _ContinuousLinePatrol(
            plan_fn=lambda _f: LineContour2DPlan(found=False, at_dead_end=False),
            camera_move_fn=lambda _c, dx, _dy=0: cam_moves.append(int(dx)),
        )
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: None, log=lambda *_a, **_kw: None)
        adapter = SimpleNamespace(
            foreground=lambda: True,
            bindings={},
            wait=lambda *_a, **_kw: None,
            _down=lambda *_a, **_kw: None,
            _up=lambda *_a, **_kw: None,
        )
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Tick 1: sharp left corner (-82 deg) locks left (-1)
        p_left = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=-82.0, preview_bearing_deg=-82.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_left, now=1.0, align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False)
        self.assertLess(cam_moves[-1], 0)
        # Tick 2: symmetric horizontal opposite arm (+82 deg) stays monotonic left (anti-oscillation)
        p_sym = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=82.0, preview_bearing_deg=82.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_sym, now=1.2, align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False)
        self.assertLess(cam_moves[-1], 0)
        # Tick 3: after corner completes, a Z-bend / overshoot arm at +65 deg (< 75 deg) MUST unlock and turn right (NOT keep spinning left 180°!)
        p_zbend = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=65.0, preview_bearing_deg=65.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_zbend, now=1.4, align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False)
        self.assertGreater(cam_moves[-1], 0)

    def test_symmetric_horizontal_corner_keeps_full_monotonic_step_without_damped_wiggle(self) -> None:
        from types import SimpleNamespace
        from obsyc.agent.action.inland_lake_fishing import _ContinuousLinePatrol
        from obsyc.agent.navigation.line_contour import LineContour2DPlan

        cam_moves: list[int] = []
        patrol = _ContinuousLinePatrol(
            plan_fn=lambda _f: LineContour2DPlan(found=False, at_dead_end=False),
            camera_move_fn=lambda _c, dx, _dy=0: cam_moves.append(int(dx)),
        )
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: None, log=lambda *_a, **_kw: None)
        adapter = SimpleNamespace(
            foreground=lambda: True,
            bindings={},
            wait=lambda *_a, **_kw: None,
            _down=lambda *_a, **_kw: None,
            _up=lambda *_a, **_kw: None,
        )
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Alternating symmetric horizontal arms (+85 / -85 deg) must keep turning right at full step (>=160px),
        # never damping down to 12px micro-wiggles (3 uncalibrated ticks = 900px budget).
        for idx, deg in enumerate((85.0, -85.0, 84.0)):
            plan = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=deg, preview_bearing_deg=deg, reach_px=180.0)
            patrol.step(
                runtime, adapter, blank, plan, now=1.0 + idx * 0.2,
                align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False,
            )
        self.assertEqual(len(cam_moves), 3)
        self.assertTrue(all(dx >= 160 for dx in cam_moves), f"expected full monotonic right turns, got {cam_moves}")

        # Calibrated low-sensitivity camera (20 px/deg) needs >900px cumulative turn to clear 90 deg.
        cal_moves: list[int] = []
        patrol_cal = _ContinuousLinePatrol(
            plan_fn=lambda _f: LineContour2DPlan(found=False, at_dead_end=False),
            camera_move_fn=lambda _c, dx, _dy=0: cal_moves.append(int(dx)),
        )
        patrol_cal._cam_px_per_deg_samples = [20.0, 20.0, 20.0]
        for idx, deg in enumerate((85.0, -85.0, -84.0, -83.0)):
            plan = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=deg, preview_bearing_deg=deg, reach_px=180.0)
            patrol_cal.step(
                runtime, adapter, blank, plan, now=1.0 + idx * 0.2,
                align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False,
            )
        self.assertEqual(len(cal_moves), 4)
        self.assertTrue(all(dx >= 160 for dx in cal_moves), f"calibrated low-sens camera flipped early: {cal_moves}")

        # Same symmetry during startup alignment must not damp away the pivot_lock_sign guard.
        start_moves: list[int] = []
        seq = iter((86.0, -86.0, 83.0, -81.0, 12.0))

        def _plan(_f):
            deg = next(seq, 12.0)
            return LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=deg, preview_bearing_deg=deg, reach_px=180.0)

        patrol2 = _ContinuousLinePatrol(
            plan_fn=_plan,
            camera_move_fn=lambda _c, dx, _dy=0: start_moves.append(int(dx)),
        )
        rt2 = SimpleNamespace(
            stopped=False, controller=object(), sleep=lambda _s: None,
            log=lambda *_a, **_kw: None, capture=lambda: blank,
        )
        with patch.object(ilf, "pitch_to_top_down"), patch.object(ilf, "ensure_walk_mode"):
            ok, reason, _, _ = patrol2.startup(rt2, adapter, align_camera=True)  # type: ignore[arg-type]
        self.assertTrue(ok, reason)
        self.assertEqual(len(start_moves), 4)
        self.assertTrue(all(dx >= 160 for dx in start_moves), f"startup wiggled on symmetric line: {start_moves}")

    def test_issue_497_cv_spatial_gating_drops_disconnected_bridge_island_and_keeps_connected_corner(self) -> None:
        wl_nn = np.zeros((720, 1280), dtype=np.uint8)
        wl_nn[300:680, 632:648] = 255  # true neural white line along shore
        wl_cv = np.zeros((720, 1280), dtype=np.uint8)
        # Connected 90-deg corner extension touching wl_nn (must be kept!)
        wl_cv[300:316, 640:840] = 255
        # Standalone wooden teak bridge island far from wl_nn (must be dropped!)
        wl_cv[220:360, 200:240] = 255

        gated = _gate_cv_components_by_neural_seed(wl_cv, wl_nn)
        self.assertGreater(int(np.count_nonzero(gated[295:320, 660:830])), 1500)
        self.assertEqual(int(np.count_nonzero(gated[215:365, 195:245])), 0)

    def test_issue_497_short_forward_corner_stub_turns_into_side_arm_instead_of_false_dead_end(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Rear vertical tail behind player feet (triggers rear_px >= 900)
        mask[465:700, 632:648] = 255
        # Tiny (<52 px) corner stub just ahead of feet so best_comp is NOT None
        mask[395:425, 632:658] = 255
        # Continuing 90-deg right side arm right beside/just behind feet
        mask[445:465, 730:920] = 255

        plan = plan_white_line_contour_2d(frame, seg_white_line_mask=mask)
        self.assertTrue(plan.found)
        self.assertFalse(plan.at_dead_end)
        self.assertGreater(plan.bearing_deg, 60.0)

    def test_issue_619_outfit_around_player_is_not_read_as_line_ahead(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Hat brim and hair sticking out of the sprite box, which the CV detector reads as pale ribbon.
        outfit = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(outfit, (637, 330), (58, 26), 0, 0, 360, 255, 9)
        cv2.ellipse(outfit, (600, 365), (10, 30), 0, 0, 360, 255, -1)
        cv2.ellipse(outfit, (684, 365), (10, 30), 0, 0, 360, 255, -1)

        # Walked past a corner: the route only runs behind the feet, so there is nothing ahead.
        corner = outfit.copy()
        cv2.polylines(corner, [np.array([(500, 630), (650, 515), (815, 640)], np.int32)], False, 255, 18)
        plan = plan_white_line_contour_2d(frame, line_mask=corner)
        self.assertFalse(plan.found)
        self.assertTrue(plan.at_dead_end)

        # The same outfit on a straight route still follows the route straight ahead.
        straight = outfit.copy()
        straight[0:710, 631:649] = 255
        plan = plan_white_line_contour_2d(frame, line_mask=straight)
        self.assertTrue(plan.found)
        self.assertFalse(plan.at_dead_end)
        self.assertLess(abs(plan.bearing_deg), 6.0)
        self.assertGreater(plan.reach_px, 300.0)
        self.assertLess(plan.dist_to_line_px, 20.0)

    def test_issue_619_line_beside_body_does_not_turn_into_a_sideways_fragment(self) -> None:
        import math

        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for offset_px, tilt_deg in ((-60.0, 25.0), (60.0, -25.0), (45.0, -12.0)):
            # A straight line passing beside the feet and slanting across the character: the sprite box
            # cuts it, leaving a short piece that ends at the feet next to the real line ahead.
            mask = np.zeros((720, 1280), dtype=np.uint8)
            ux, uy = math.sin(math.radians(tilt_deg)), -math.cos(math.radians(tilt_deg))
            x0, y0 = 640.0 + offset_px, 450.0
            cv2.line(
                mask,
                (int(round(x0 - ux * 2000)), int(round(y0 - uy * 2000))),
                (int(round(x0 + ux * 2000)), int(round(y0 + uy * 2000))),
                255,
                18,
            )
            with self.subTest(offset_px=offset_px, tilt_deg=tilt_deg):
                plan = plan_white_line_contour_2d(frame, line_mask=mask)
                self.assertTrue(plan.found)
                self.assertFalse(plan.at_dead_end)
                self.assertLess(abs(plan.bearing_deg), 20.0)
                self.assertGreater(plan.reach_px, 300.0)

    def test_issue_619_turn_in_place_step_stays_below_one_full_correction(self) -> None:
        # Even at a low mouse sensitivity (~8 px/deg) one step never turns past the bearing it aims at.
        for bearing in (-170.0, -95.0, -60.0, 60.0, 95.0, 170.0):
            dx = white_line_pivot_dx(bearing)
            self.assertEqual(dx > 0, bearing > 0)
            self.assertLessEqual(abs(dx), abs(bearing) * 8.0)
        self.assertEqual(abs(white_line_pivot_dx(3.0)), 40)
        need_pivot, dx = white_line_steer_step(-80.0, 0.0)
        self.assertTrue(need_pivot)
        self.assertEqual(dx, white_line_pivot_dx(-80.0))

    def test_issue_619_corner_ahead_is_where_the_next_leg_crosses_the_way_ahead(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for turn_deg in (90.0, 75.0, 60.0):
            for side in (-1, 1):
                for ahead in (190.0, 140.0, 90.0, 40.0, 15.0, 0.0, -15.0):
                    with self.subTest(turn_deg=turn_deg, side=side, ahead=ahead):
                        mask = _corner_mask(ahead, side=side, turn_deg=turn_deg)
                        seen = white_line_corner_ahead_px(plan_white_line_contour_2d(frame, line_mask=mask))
                        assert seen is not None
                        self.assertAlmostEqual(seen, ahead, delta=8.0)
        # A gentle bend is steered round as before, and a straight line has no corner.
        for ahead in (190.0, 90.0, 15.0):
            plan = plan_white_line_contour_2d(frame, line_mask=_corner_mask(ahead, turn_deg=45.0))
            self.assertIsNone(white_line_corner_ahead_px(plan))
        straight = np.zeros((720, 1280), dtype=np.uint8)
        straight[:, 631:649] = 255
        self.assertIsNone(white_line_corner_ahead_px(plan_white_line_contour_2d(frame, line_mask=straight)))

        def _seen(near: tuple[float, float], far: tuple[float, float]) -> float | None:
            plan = LineContour2DPlan(found=True, at_dead_end=False, target_xy=near, preview_xy=far)
            return white_line_corner_ahead_px(plan)

        # Look-ahead points from an in-game left corner (live 12-15 run), 114 px and 52 px before it, and with the
        # next leg read tilted a little on screen: read where it meets the way ahead.
        for near, far, ahead in (
            ((489.0, 336.0), (389.0, 336.0), 114.0),
            ((459.0, 398.0), (359.0, 398.0), 52.0),
            ((470.0, 368.0), (373.0, 362.0), 71.5),
        ):
            seen = _seen(near, far)
            assert seen is not None
            self.assertAlmostEqual(seen, ahead, delta=1.0)
        # Or through the near point at a slope given for it (one read over several frames).
        tilted = LineContour2DPlan(found=True, at_dead_end=False, target_xy=(470.0, 368.0), preview_xy=(373.0, 362.0))
        leg_slope = white_line_corner_leg_slope(tilted)
        assert leg_slope is not None
        self.assertAlmostEqual(leg_slope, 6.0 / 97.0)
        self.assertAlmostEqual(white_line_corner_ahead_px(tilted, leg_slope=0.0), 82.0)
        self.assertAlmostEqual(white_line_corner_ahead_px(tilted, leg_slope=leg_slope), 71.5, delta=1.0)
        # Only the far point has reached the next leg; the near one is still on the leg walked.
        self.assertIsNone(_seen((663.0, 240.0), (561.0, 228.0)))
        # The planner's side-arm guesses put both points together.
        self.assertIsNone(_seen((820.0, 462.0), (820.0, 462.0)))
        together = LineContour2DPlan(found=True, at_dead_end=False, target_xy=(820.0, 462.0), preview_xy=(820.0, 462.0))
        self.assertIsNone(white_line_corner_leg_slope(together))
        self.assertIsNone(white_line_corner_ahead_px(together, leg_slope=0.0))

    def test_issue_619_short_last_leg_after_a_corner_ends_instead_of_turning_back(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Walking the last leg of a route ~1.2 tiles past a corner: the line ends ~215 px ahead, and the leg it came
        # along crosses 92 px behind the feet.
        behind = np.zeros((720, 1280), dtype=np.uint8)
        behind[450:551, 631:649] = 255
        behind[533:551, 640:1280] = 255
        line = behind.copy()
        line[235:451, 631:649] = 255
        plan = plan_white_line_contour_2d(frame, line_mask=line)
        self.assertFalse(plan.found)
        self.assertTrue(plan.at_dead_end)
        # Without the line ahead it overshot that corner: turn onto the leg beside the feet as before.
        plan = plan_white_line_contour_2d(frame, line_mask=behind)
        self.assertTrue(plan.found)
        self.assertGreater(plan.bearing_deg, 60.0)

    def test_issue_619_off_the_line_something_pale_above_the_character_does_not_end_the_route(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # No line under the feet, and something pale (an outfit part) ~30 px out of the top of the character's zone.
        stub = np.zeros((720, 1280), dtype=np.uint8)
        stub[250:300, 631:649] = 255
        # The line it left runs off behind it to one side: turn back onto it instead of ending the route there.
        for side, cols in ((1, slice(850, 1150)), (-1, slice(130, 430))):
            with self.subTest(side=side):
                mask = stub.copy()
                mask[480:498, cols] = 255
                plan = plan_white_line_contour_2d(frame, line_mask=mask)
                self.assertTrue(plan.found)
                self.assertGreater(plan.bearing_deg * side, 60.0)
        # Nothing else in view: the line ends there.
        plan = plan_white_line_contour_2d(frame, line_mask=stub)
        self.assertFalse(plan.found)
        self.assertTrue(plan.at_dead_end)


class _TimedPatrolWorld(_VirtualTileWorld):
    """Advance cancellation cooldowns with the simulated route, independent of frame processing time."""

    elapsed_s = 0.0

    def sleep(self, seconds: float) -> None:
        self.elapsed_s += seconds

    def wait(self, seconds: float, restore: bool = False) -> None:
        super().wait(seconds, restore=restore)
        self.elapsed_s += seconds


def _run_world(
    world: _VirtualTileWorld,
    *,
    params: dict[str, object],
    fish_detector_fn,
    aim_side_effect,
    reel_side_effect=None,
    on_camera: Callable[[int], None] | None = None,
    plan_line_fn=plan_white_line_contour_2d,
):
    def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw):
        del dy
        if dx != 0:
            if on_camera is not None:
                on_camera(int(dx))
            world.camera_yaw_deg += float(dx) / 17.2
        return True

    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
        stack = contextlib.ExitStack()
        with stack:
            if isinstance(world, _TimedPatrolWorld):
                stack.enter_context(patch.object(ilf.task_time, "monotonic", lambda: world.elapsed_s))
            stack.enter_context(patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam))
            stack.enter_context(patch("obsyc.agent.action.inland_lake_fishing.relative_camera", side_effect=_rot_cam))
            stack.enter_context(patch("obsyc.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=True))
            stack.enter_context(patch("obsyc.agent.action.inland_lake_fishing.aim_and_cast_reticle", side_effect=aim_side_effect))
            if reel_side_effect is not None:
                stack.enter_context(
                    patch("obsyc.agent.action.inland_lake_fishing.finish_cast_and_reel", side_effect=reel_side_effect)
                )
            return run_inland_lake_fishing(
                world,
                world,
                dict(params),
                fishing_vision=_DummyFishingVision(),
                coastal_vision=_DummyCoastalVision(),
                food_vision=_DummyFoodVision(),
                dialogue_detector=_DummyDialogueDetector(),
                network_guard=_DummyNetworkGuard(),
                fish_detector_fn=fish_detector_fn,
                plan_line_fn=plan_line_fn,
                stats_tracker=tracker,
            )


def test_patrol_jump_option_defaults_off():
    fishing = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
    options = next(t["option"] for t in fishing["task"] if t["name"] == "fishing_inland_lake")
    assert options[options.index("InlandLakeFishing_EnableSprint") + 1] == "InlandLakeFishing_AutoJump"
    option = fishing["option"]["InlandLakeFishing_AutoJump"]
    assert option["default_case"] == "No"
    assert {
        case["name"]: case["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["auto_jump"]
        for case in option["cases"]
    } == {"Yes": True, "No": False}


def _jump_world():
    world = _TimedPatrolWorld(
        {(0, y): "path" for y in range(0, -10, -1)}, start_xy=(0.0, -1.0),
        axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
    )
    world.bindings = GameKeys(values={"jump": "J"})
    return world


@pytest.mark.parametrize("params", [
    {}, {"auto_jump": False}, {"auto_jump": True, "patrol_strategy": "white_line_legacy"},
    {"auto_jump": True, "patrol_strategy": "water_edge"},
])
def test_patrol_jump_skips_detector_unless_enabled_on_white_line(params):
    with patch("obsyc.agent.action.inland.patrol.has_jump_prompt") as detector:
        result = _run_world(
            _jump_world(), params={"max_grid_steps": 2, **params},
            fish_detector_fn=lambda _: [], aim_side_effect=AssertionError,
        )
    assert result.succeeded
    detector.assert_not_called()


@pytest.mark.parametrize("rejoin", [True, False])
def test_patrol_jump_at_dead_end_resumes_or_falls_back_to_stop(rejoin):
    from .test_jump_vision import _add_prompt

    world = _jump_world()
    straight = LineContour2DPlan(found=True, at_dead_end=False, reach_px=350)
    end = LineContour2DPlan(found=False, at_dead_end=True)
    capture = world.capture
    original_down = world._down
    jumps = []
    fish_scans = []
    route_scans = []

    def frame_with_prompt():
        frame = capture()
        _add_prompt(frame)
        return frame

    def press(binding):
        if binding.code == ord("J"):
            assert ord("W") in world._active_key_codes
            jumps.append(world.elapsed_s)
        original_down(binding)

    def plan(_frame):
        route_scans.append(world.elapsed_s)
        if len(route_scans) == 1:  # Lock the route at startup, then encounter a ledge.
            return straight
        if jumps and rejoin and world.elapsed_s - jumps[0] < 2.2:
            return straight
        return end

    def detect(_frame):
        fish_scans.append(world.elapsed_s)
        return []

    with patch.object(world, "capture", frame_with_prompt), patch.object(world, "_down", press):
        result = _run_world(
            world, params={"auto_jump": True, "route_end_mode": "stop", "max_grid_steps": 30},
            fish_detector_fn=detect, aim_side_effect=AssertionError, plan_line_fn=plan,
        )
    assert result.succeeded and result.stop_reason == "到达路线终点"
    assert len(jumps) == 1
    assert route_scans[2] - jumps[0] >= 1.0
    assert fish_scans[1] - jumps[0] >= (1.0 if rejoin else 2.5)
    assert any("已重新识别前方白线" in msg for msg in world.logs) == rejoin
    assert any("未能接续白线" in msg for msg in world.logs) != rejoin
    assert not world._active_key_codes


@pytest.mark.parametrize("reach_px", [267.02, 180.0])
def test_patrol_jump_retries_once_per_persistent_prompt_on_straight_line(reach_px):
    world = _jump_world()
    straight = LineContour2DPlan(
        found=True, at_dead_end=False, bearing_deg=-4.92, preview_bearing_deg=-3.79,
        line_heading_deg=-0.51, signed_lateral_px=-21.38, reach_px=reach_px,
    )
    original_down = world._down
    jumps = []

    def press(binding):
        if binding.code == ord("J"):
            assert ord("W") in world._active_key_codes
            jumps.append(world.elapsed_s)
        original_down(binding)

    def visible(_frame, **_kwargs):
        return not 7.0 <= world.elapsed_s < 8.0

    with patch("obsyc.agent.action.inland.patrol.has_jump_prompt", visible), patch.object(world, "_down", press):
        result = _run_world(
            world, params={"auto_jump": True, "max_grid_steps": 55},
            fish_detector_fn=lambda _: [], aim_side_effect=AssertionError, plan_line_fn=lambda _: straight,
        )
    assert result.succeeded
    assert len(jumps) == 4
    assert jumps[1] < 7.0 and jumps[2] >= 8.0
    assert jumps[1] - jumps[0] >= 2.5 and jumps[3] - jumps[2] >= 2.5
    assert sum("已补跳一次" in msg for msg in world.logs) == 2
    assert not world._active_key_codes


@pytest.mark.parametrize("end_mode", ["stop", "turnaround"])
def test_patrol_jump_flicker_during_failed_rejoin_preserves_end_action(end_mode):
    world = _jump_world()
    straight = LineContour2DPlan(found=True, at_dead_end=False, reach_px=350)
    end = LineContour2DPlan(found=False, at_dead_end=True)
    jumps = []
    original_down = world._down

    def press(binding):
        if binding.code == ord("J"):
            jumps.append(world.elapsed_s)
        original_down(binding)

    def turned():
        return any("180°" in msg for msg in world.logs)

    def visible(_frame, **_kwargs):
        return not turned() and not (jumps and 1.0 < world.elapsed_s - jumps[-1] < 1.5)

    def plan(_frame):
        return straight if not jumps or turned() else end

    with patch("obsyc.agent.action.inland.patrol.has_jump_prompt", visible), patch.object(world, "_down", press):
        result = _run_world(
            world, params={"auto_jump": True, "max_grid_steps": 12, "route_end_mode": end_mode},
            fish_detector_fn=lambda _: [], aim_side_effect=AssertionError, plan_line_fn=plan,
        )
    assert result.succeeded and len(jumps) == 1
    assert turned() == (end_mode == "turnaround")
    assert result.stop_reason == ("到达路线终点" if end_mode == "stop" else "max_steps_reached")
    assert not world._active_key_codes


def test_patrol_jump_finishes_landing_before_pending_star_order():
    world = _jump_world()
    straight = LineContour2DPlan(found=True, at_dead_end=False, reach_px=350)
    checks = []

    def pending():
        return not checks and any("已尝试跳跃" in msg for msg in world.logs)

    def check(*_args):
        assert any("已重新识别前方白线" in msg for msg in world.logs)
        assert not world._active_key_codes
        checks.append(world.elapsed_s)
        return False

    with (
        patch("obsyc.agent.action.inland.patrol.has_jump_prompt", return_value=True),
        patch.object(ilf.star_orders, "pending", pending),
        patch.object(ilf.star_orders, "check", check),
        patch.object(ilf, "is_idle_hud", return_value=True),
    ):
        result = _run_world(
            world, params={"auto_jump": True, "max_grid_steps": 5},
            fish_detector_fn=lambda _: [], aim_side_effect=AssertionError, plan_line_fn=lambda _: straight,
        )
    assert result.succeeded and len(checks) == 1


def test_patrol_jump_prompt_rearms_only_after_consecutive_misses_and_cooldown():
    world = _jump_world()
    world.capture_horizontal_scale = 0.95
    world.capture_vertical_scale = 0.9
    jump = ilf._PatrolJump(world)
    frame = world.capture()
    with patch("obsyc.agent.action.inland.patrol.has_jump_prompt") as detector:
        detector.return_value = True
        assert jump.observe(world, world, frame, 0.0)
        detector.assert_called_once_with(frame, vertical_scale=0.9, horizontal_scale=0.95)
        jump.consumed = True
        jump.recovering = True
        jump.throttle.last_jump_at = 0.0
        detector.return_value = False
        for t in (0.5, 0.8, 1.0, 1.1):
            assert not jump.observe(world, world, frame, t)
        assert jump.consumed
        jump.recovering = False
        jump.last_advance_at = 1.1
        world.generation += 1
        jump.observe(world, world, frame, 1.2)
        assert jump.consumed
        jump.last_advance_at = 1.2
        jump.observe(world, world, frame, 1.3)
        jump.interrupt()
        jump.last_advance_at = 1.3
        jump.observe(world, world, frame, 1.4)
        assert jump.consumed
        jump.last_advance_at = 1.4
        jump.observe(world, world, frame, 1.5)
        assert not jump.consumed
        assert not jump.throttle.can_jump(1.4)
        assert jump.throttle.can_jump(1.5)


@pytest.mark.parametrize("at_dead_end", [True, False], ids=["dead-end", "lost-line"])
def test_patrol_jump_after_corner_at_ledge(at_dead_end):
    world = _jump_world()
    patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda *_args: True)
    patrol.jump = ilf._PatrolJump(world)
    frame = world.capture()

    def step(plan, now):
        status, _ = patrol.step(
            world, world, frame, plan, now=now, align_camera=True, loop_at_end=True,
            has_fish_candidate=False, enable_sprint=False, jump_prompt=True,
        )
        return status

    assert step(_corner_plan(10), 0.0) == "pivoted"
    assert patrol.at_corner and patrol._corner_turn_deg is not None
    assert step(LineContour2DPlan(found=False, at_dead_end=at_dead_end), 0.2) == "pivoted"
    assert not patrol.at_corner and patrol._corner_turn_deg is None
    assert step(LineContour2DPlan(found=False, at_dead_end=True), 0.4) == "jumped"
    assert not world._active_key_codes


def test_patrol_jump_prioritizes_fish_and_only_crosses_short_straight_gaps():
    world = _jump_world()
    patrol = ilf._ContinuousLinePatrol()
    patrol.jump = ilf._PatrolJump(world)
    straight = LineContour2DPlan(found=True, at_dead_end=False, reach_px=350)
    lost = LineContour2DPlan(found=False, at_dead_end=False)
    assert not patrol._can_jump_on_route(lost)
    assert not patrol._can_jump_on_route(_corner_plan(120))
    assert patrol._can_jump_on_route(straight)
    patrol.pivoting = True
    assert not patrol._can_jump_on_route(straight)
    patrol.pivoting = False
    kwargs = dict(align_camera=False, loop_at_end=True, enable_sprint=False, jump_prompt=True)
    status, _ = patrol.step(world, world, world.capture(), straight, now=0, has_fish_candidate=True, **kwargs)
    assert status == "moved"
    patrol.missing_ticks = ilf.BLIND_WALK_TICKS
    assert not patrol._can_jump_on_route(lost)
    patrol.missing_ticks = 0
    status, _ = patrol.step(world, world, world.capture(), lost, now=0.2, has_fish_candidate=False, **kwargs)
    assert status == "jumped"
    assert not world._active_key_codes


@pytest.mark.parametrize("interruption", ["sleep", "wait"])
def test_patrol_jump_releases_keys_when_stopped(interruption):
    world = _jump_world()
    patrol = ilf._ContinuousLinePatrol()
    with patch.object(world, interruption, side_effect=TaskStopped("stop")):
        patrol.jump = ilf._PatrolJump(world)
        with pytest.raises(TaskStopped):
            patrol.step(
                world, world, world.capture(), LineContour2DPlan(found=True, at_dead_end=False, reach_px=350),
                now=0, align_camera=True, loop_at_end=True, has_fish_candidate=False,
                enable_sprint=False, jump_prompt=True,
            )
    assert not world._active_key_codes


def _fish_on_short_route(
    params: dict[str, object],
    *outcomes: CastCaught | CastMiss,
    controller=None,
    stop_runtime_on_reel: bool = False,
):
    """Run a straight patrol with one visible school until the scripted outcomes run out."""
    world = _VirtualTileWorld(
        {(0, y): "path" for y in range(0, -5, -1)},
        start_xy=(0.0, 0.0),
        axe_equipped=True,
        enable_camera_yaw=True,
        camera_yaw_deg=0.0,
        route_style="line",
    )
    if controller is not None:
        world.controller = controller
    aim_calls = []
    reel_calls = []
    pending = outcomes or (CastCaught(name="鲤鱼", rarity="blue"),)

    def detect(_frame):
        if len(reel_calls) >= len(pending) or not -2.5 <= world.wy <= -0.8:
            return []
        return [FishShadow(
            cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
            box=(330, 340, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish",
        )]

    def aim(*_args, **kwargs):
        aim_calls.append(kwargs)
        target = kwargs["initial_target"]
        return AimResult("hit_cast", world.capture(), drop_xy=(int(target.cx), int(target.cy)), released_at=123.5)

    def reel(*_args, **kwargs):
        reel_calls.append(kwargs)
        if stop_runtime_on_reel:
            world.stopped = True
        return pending[len(reel_calls) - 1]

    result = _run_world(
        world,
        params={
            "route_end_mode": "stop",
            "max_grid_steps": 40,
            "no_catch_stop_minutes": 0,
            "approach_shore": False,
            **params,
        },
        fish_detector_fn=detect,
        aim_side_effect=aim,
        reel_side_effect=reel,
    )
    if not stop_runtime_on_reel and not any(c.stopped for c in pending):
        assert result.succeeded
        assert result.casts == len(pending)
        assert result.catches == sum(isinstance(outcome, CastCaught) for outcome in pending)
    return world.logs, aim_calls, reel_calls


def test_line_snapped_cast_is_counted_as_after_bite_miss_not_catch():
    _, _, [reel] = _fish_on_short_route({}, CastMiss(after_bite=True, cause="line_snapped"))
    assert reel["require_catch_evidence"]


@pytest.mark.parametrize(("strategy", "direct", "label"), [
    (None, True, "预判快瞄"),
    ("predictive_flick", True, "预判快瞄"),
    ("flick_cast", True, "直推快瞄"),
    ("adaptive_flick", True, "甩狙 2.0"),
    ("center_recheck", False, "落点复核微调"),
])
def test_cast_strategy_option_forwards_direct_first_move_and_logs(strategy, direct, label):
    params = {"motion_lead": True}
    if strategy is not None:
        params["cast_strategy"] = strategy
    logs, [aim], _ = _fish_on_short_route(params)
    adaptive = strategy == "adaptive_flick"
    assert aim["direct_first_move"] == direct
    assert aim["motion_lead"] == adaptive
    assert aim["adaptive_mode"] == ("pond" if adaptive else None)
    assert aim["verify_fish_before_release"]
    assert aim["predictive_lead"] == (not adaptive)
    assert any(f"抛竿策略：{label}" in msg for msg in logs)


class _BrokenController:
    @property
    def info(self):
        raise TypeError("unexpected controller")


@pytest.mark.parametrize(("controller", "source", "pid"), [
    pytest.param(SimpleNamespace(info={"type": "win32", "hwnd": 4321}), "process", 9876, id="window"),
    pytest.param(SimpleNamespace(info={}), "system", None, id="system-loopback"),
    pytest.param(_BrokenController(), "process", None, id="broken-controller"),
])
def test_knock_gate_uses_audio_source_and_release_time(controller, source, pid):
    # Only audio capture and OS lookup are simulated. Exercise the real gate
    # with two knocks bracketing the landing delay after release at t=123.5.
    with (
        patch("obsyc.agent.game_audio.window_process_id", return_value=9876) as lookup,
        patch.object(ilf, "KnockMonitor") as create_monitor,
    ):
        monitor = create_monitor.return_value
        monitor.source = source
        monitor.running = False
        monitor.start.side_effect = lambda **kw: setattr(monitor, "running", True)
        logs, _, [reel] = _fish_on_short_route(
            {"knock_sound_gate": True, "knock_silence_seconds": 9}, controller=controller,
        )
    if pid is not None:
        lookup.assert_called_once_with(4321)
    create_monitor.assert_called_once_with(pid)
    monitor.stop.assert_called()
    gate = reel["knock_gate"]
    assert isinstance(gate, ilf.KnockGate)
    assert gate.silence_seconds == 9.0
    landing = 123.5 + gate.landing_delay
    monitor.events.return_value = [landing - 0.01, landing]
    assert gate.knocks() == 1
    assert any("碰钩声检测已启用" in msg for msg in logs)
    if source == "process":
        assert any("游戏进程音频" in msg for msg in logs)
        assert not any("系统回环" in msg for msg in logs)
    else:
        assert any("系统回环音频" in msg for msg in logs)
        assert any("可能干扰碰钩识别" in msg for msg in logs)


@pytest.mark.parametrize(("error", "message", "reason"), [
    (None, "回退为纯视觉", "no output device"),
    (OSError("audio service down"), "初始化失败", "audio service down"),
])
def test_knock_capture_failure_keeps_fishing_without_gate(error, message, reason):
    with patch.object(ilf, "KnockMonitor") as create_monitor, patch.object(ilf, "KnockGate") as gate:
        monitor = create_monitor.return_value
        monitor.running = False
        monitor.failure_reason = "no output device"
        monitor.start.side_effect = error
        logs, _, [reel] = _fish_on_short_route({"knock_sound_gate": True})
    gate.assert_not_called()
    monitor.stop.assert_called()
    assert reel["knock_gate"] is None
    assert any(message in msg and reason in msg for msg in logs)


def test_task_stopped_is_re_raised_and_monitor_stopped():
    # The outer patrol converts exceptions to a task result. Check propagation
    # here so a user stop can never silently switch to visual-only fishing.
    logs = []
    runtime = SimpleNamespace(stopped=False, controller=object(), log=lambda msg, **kw: logs.append(msg))
    with patch.object(ilf, "KnockMonitor") as create_monitor:
        monitor = create_monitor.return_value
        monitor.start.side_effect = ilf.TaskStopped("用户停止")
        with pytest.raises(ilf.TaskStopped):
            ilf._setup_knock_gate(runtime, 9.0)
    monitor.stop.assert_called()
    assert not any("回退为纯视觉" in msg for msg in logs)


class InlandLakeFishingLoopTests(unittest.TestCase):
    def test_patrol_keeps_specific_food_stop_reason(self) -> None:
        from ._fishing_fakes import FakeForegroundInput, FakeRuntime, make_blank_frame

        frame = make_blank_frame()
        counters = ilf._SessionCounters()
        failed = ilf.StaminaExhausted(frame, "快捷栏未配置食物")
        with patch.object(ilf, "ensure_stamina", return_value=failed):
            status, _ = ilf._guard_patrol_frame(
                FakeRuntime(), FakeForegroundInput(), ilf._ContinuousLinePatrol(), frame,
                f_vision=_DummyFishingVision(), fd_vision=_DummyFoodVision(),
                detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(), counters=counters,
                skip_zones=[], auto_eat=True,
            )
        self.assertEqual((status, counters.stop_reason), ("stop", failed.stop_reason))

    def test_eat_releases_walk_and_ignores_lingering_zero_only_briefly(self) -> None:
        from ._fishing_fakes import FakeForegroundInput, FakeRuntime, make_blank_frame

        frame = make_blank_frame()
        patrol = ilf._ContinuousLinePatrol()
        patrol.walking = True
        counters = ilf._SessionCounters()
        runtime = FakeRuntime()
        adapter = FakeForegroundInput()
        with (
            patch("obsyc.agent.stamina.engine.perform_safe_eat", return_value=(True, 0, frame)) as check,
            patch.object(ilf.task_time, "monotonic") as clock,
        ):
            for now, calls in ((1.0, 1), (2.0, 1), (6.1, 2)):
                clock.return_value = now
                status, _ = ilf._guard_patrol_frame(
                    runtime, adapter, patrol, frame, f_vision=_DummyFishingVision(),
                    fd_vision=SimpleNamespace(ready=True, eat_rejected=lambda _: False,
                                              inspect=lambda _: SimpleNamespace(hud_visible=True, hunger_zero=True)),
                    detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(), counters=counters,
                    skip_zones=[], auto_eat=True,
                )
                self.assertEqual(status, "ok")
                self.assertFalse(patrol.walking)
                self.assertEqual(check.call_count, calls)
        self.assertEqual(counters.eats, 0)

    def test_independent_strategy_missing_cache_falls_back_without_stopping(self) -> None:
        cells = {(0, y): "path" for y in range(0, -4, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        world.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"OBSYC_DATA_DIR": cache_dir}),
            patch(
                "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2"
            ) as independent_aim,
            patch(
                "obsyc.agent.action.cast_aim_mapping.run_cast_aim_calibration",
                return_value=SimpleNamespace(succeeded=False, result=None),
            ),
            patch(
                "obsyc.agent.action.cast_aim_mapping._apply_builtin_cast_aim",
                wraps=cast_aim_mapping._apply_builtin_cast_aim,
            ) as fallback_apply_aim,
        ):
            res = _run_world(
                world,
                params={
                    "route_end_mode": "stop",
                    "max_grid_steps": 10,
                    "no_catch_stop_minutes": 0,
                    "cast_strategy": "independent_reticle",
                },
                fish_detector_fn=lambda _frame: [],
                aim_side_effect=lambda *_a, **_kw: self.fail(
                    "there is no fish to aim at in this route test"
                ),
            )
            # A failed measurement still seeds the built-in fallback for this
            # run, but that memory default must not masquerade as a measured cache.
            fallback_apply_aim.assert_called_once()
            cache_root = os.path.join(cache_dir, "config", "cast_aim_v2")
            self.assertFalse(os.path.exists(cache_root))
        self.assertTrue(res.succeeded)
        independent_aim.assert_not_called()

    def test_independent_strategy_with_cache_dispatches_v2(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        world.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        calls: list[dict[str, object]] = []
        caught = [False]

        def detect_fish(_frame) -> list[FishShadow]:
            if caught[0]:
                return []
            if -2.5 <= world.wy <= -0.8:
                return [
                    FishShadow(
                        cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
                        box=(330, 340, 60, 40), dist_to_player=286.0,
                        is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def fake_v2(*_args, **kwargs) -> AimResult:
            calls.append(kwargs)
            return AimResult("hit_cast", world.capture(), drop_xy=(360, 360))

        def fake_reel(*_args, **_kwargs):
            caught[0] = True
            return CastCaught(name="鲤鱼", rarity="blue")

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"OBSYC_DATA_DIR": cache_dir}),
            patch(
                "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
                side_effect=fake_v2,
            ) as independent_aim,
            patch.object(ilf._PondAimWindow, "timeout", return_value=3.25) as timeout_window,
            patch.object(ilf._PondAimWindow, "observe") as observe_window,
        ):
            root = Path(cache_dir) / "config" / "cast_aim_v2"
            root.mkdir(parents=True)
            (root / "pond-1280x720.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "observer": "cast_reticle_v1",
                        "mode": "pond",
                        "content_size": [1280, 720],
                        "x": 4.0,
                        "y": 4.0,
                        "observed": [True, True],
                        "needs_local": False,
                    }
                ),
                encoding="utf-8",
            )
            result = _run_world(
                world,
                params={
                    "route_end_mode": "stop",
                    "max_grid_steps": 40,
                    "no_catch_stop_minutes": 0,
                    "approach_shore": False,
                    "cast_strategy": "independent_reticle",
                },
                fish_detector_fn=detect_fish,
                aim_side_effect=lambda *_a, **_kw: self.fail(
                    "legacy aim must not run for the independent strategy"
                ),
                reel_side_effect=fake_reel,
            )
        self.assertTrue(result.succeeded)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["calibration_mode"], "pond")
        self.assertTrue(calls[0]["direct_first_move"])
        self.assertEqual(calls[0]["timeout_s"], 3.25)
        timeout_window.assert_called_once()
        observe_window.assert_called_once()
        independent_aim.assert_called_once()
        self.assertEqual(observe_window.call_args.args[1].status, "hit_cast")
        self.assertGreaterEqual(observe_window.call_args.args[2], 0.0)

    def test_follows_l_shaped_white_line_fishes_both_legs_and_stops_at_end(self) -> None:
        cells = {
            **{(0, y): "path" for y in range(0, -6, -1)},
            **{(x, -5): "path" for x in range(1, 5)},
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        caught_spots: set[str] = set()
        aim_calls: list[dict[str, object]] = []

        def _detect_fish(_frame) -> list[FishShadow]:
            # Spawn one fish on leg 1 (left side) around y=-2..-3, and one on leg 2 (right side) around x=2..3.
            if "leg1" not in caught_spots and -2.5 <= world.wx <= 0.8 and -3.6 <= world.wy <= -1.4:
                return [
                    FishShadow(
                        cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
                        box=(330, 340, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish",
                    )
                ]
            if "leg2" not in caught_spots and world.wx >= 1.5 and -5.8 <= world.wy <= -2.5:
                return [
                    FishShadow(
                        cx=910.0, cy=350.0, area_px=1100, peak_contrast=81.0,
                        box=(880, 330, 60, 40), dist_to_player=279.0, is_gold=True, source="ai_gold",
                    )
                ]
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            aim_calls.append(kwargs)
            return AimResult("hit_cast", world.capture(), drop_xy=(int(kwargs["initial_target"].cx), int(kwargs["initial_target"].cy)))

        def _fake_reel(*_args, **_kwargs):
            self.assertFalse(_kwargs["bite_probe"].fast)  # Existing configs omit fast_bite.
            if "leg1" not in caught_spots and world.wx < 1.0:
                caught_spots.add("leg1")
                return CastCaught(name="鲤鱼", rarity="blue")
            caught_spots.add("leg2")
            return CastCaught(name="锦鲤", rarity="gold", is_new=True)

        result = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 80, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_fish,
            aim_side_effect=_fake_aim,
            reel_side_effect=_fake_reel,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertEqual(result.catches, 2)
        self.assertEqual(result.casts, 2)
        self.assertEqual(caught_spots, {"leg1", "leg2"})
        # First fish was on the left -> cancel hint ocean_side="left"; second on the right -> "right".
        self.assertEqual(aim_calls[0]["ocean_side"], "left")
        self.assertEqual(aim_calls[1]["ocean_side"], "right")

    def test_issue_619_l_shaped_white_line_turns_at_the_corner_and_walks_the_next_leg_on_the_line(self) -> None:
        cells = {
            **{(0, y): "path" for y in range(0, -6, -1)},
            **{(x, -5): "path" for x in range(1, 7)},
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        moves: list[tuple[float, float, int]] = []
        result = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 80, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _frame: [],
            aim_side_effect=None,
            on_camera=lambda dx: moves.append((world.wx, world.wy, dx)),
        )

        self.assertEqual(result.stop_reason, "到达路线终点")
        # The corner is at (0, -5). The first turn-in-place step comes within a quarter tile of it, after camera moves
        # of no more than small corrections on the way (it used to steer round from ~2.4 tiles before it).
        turn = next(i for i, (_, _, dx) in enumerate(moves) if abs(dx) >= 100)
        wx, wy, _ = moves[turn]
        self.assertLessEqual(math.hypot(wx, wy + 5.0), 0.25)
        self.assertTrue(all(abs(dx) < 60 for _, _, dx in moves[:turn]))
        # Then along the next leg on its line (to where its end comes in view), not on the grass outside it.
        self.assertGreater(world.wx, 4.0)
        self.assertLessEqual(abs(world.wy + 5.0), 0.25)

    def test_auto_radiant_screenshot_option_forwards_directory_uid_mask_and_invalid_dir(self) -> None:
        def _run_case(params, *, bad_dir_error=False):
            ctx = (
                patch.object(ilf, "radiant_screenshot_dir", side_effect=ValueError("bad path"))
                if bad_dir_error else contextlib.nullcontext()
            )
            name = "鲤鱼" if params.get("record_harvest", True) else None
            with ctx:
                logs, _, calls = _fish_on_short_route(params, CastCaught(name=name, rarity="blue", is_radiant=True))
            return calls, logs

        # 1. Disabled by default: screenshot_dir is None, UID mask defaults to True.
        calls, _ = _run_case({})
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["screenshot_dir"])
        self.assertTrue(calls[0]["mask_screenshot_uid"])
        self.assertFalse(calls[0]["mask_phone_uid"])

        # 2. Enabled with blank path: resolves to default radiant screenshot dir.
        calls, _ = _run_case({"auto_radiant_screenshot": True, "radiant_screenshot_dir": "  "})
        self.assertEqual(calls[0]["screenshot_dir"], radiant_screenshot_dir(""))
        self.assertTrue(calls[0]["mask_screenshot_uid"])

        # 3. Enabled with custom path, UID mask off, and harvest recording off.
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = Path(tmpdir) / "pond_radiant"
            calls, _ = _run_case({
                "auto_radiant_screenshot": True,
                "radiant_screenshot_dir": str(custom_dir),
                "radiant_screenshot_mask_uid": False,
                "record_harvest": False,
            })
            self.assertEqual(calls[0]["screenshot_dir"], custom_dir)
            self.assertFalse(calls[0]["mask_screenshot_uid"])
            self.assertFalse(calls[0]["record_harvest"])

        # 4. Invalid directory logs warning and keeps fishing without screenshots.
        calls, logs = _run_case({"auto_radiant_screenshot": True, "radiant_screenshot_dir": "bad"}, bad_dir_error=True)
        self.assertIsNone(calls[0]["screenshot_dir"])
        self.assertTrue(any("焕彩截图目录无效，本次不保存截图" in msg for msg in logs))

    def test_radiant_catch_event_emitted_without_screenshot_or_harvest(self) -> None:
        def _run_case(outcomes, *, stop_runtime_on_reel=False):
            pending = [outcomes] if isinstance(outcomes, CastCaught) else outcomes
            with patch.object(ilf, "emit_radiant_catch") as emit:
                _, _, calls = _fish_on_short_route(
                    {"record_harvest": False}, *pending, stop_runtime_on_reel=stop_runtime_on_reel,
                )
            return calls, emit

        # Species-name tracking off returns CastCaught(name=None, is_radiant=True).
        calls, emit = _run_case(CastCaught(name=None, is_radiant=True))
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["detect_radiant"])
        self.assertFalse(calls[0]["record_harvest"])
        self.assertIsNone(calls[0]["screenshot_dir"])
        emit.assert_called_once_with(mode="inland_lake", route=None, fish_name=None, cast_index=1)

        _, emit = _run_case(CastCaught(name=None))
        emit.assert_not_called()

        _, emit = _run_case(CastCaught(name=None, is_radiant=True, stopped=True))
        emit.assert_not_called()

        _, emit = _run_case(CastCaught(name=None, is_radiant=True), stop_runtime_on_reel=True)
        emit.assert_not_called()

        calls, emit = _run_case([
            CastCaught(name=None, is_radiant=True),
            CastCaught(name=None, is_radiant=True),
        ])
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [call.kwargs for call in emit.call_args_list],
            [
                {"mode": "inland_lake", "route": None, "fish_name": None, "cast_index": 1},
                {"mode": "inland_lake", "route": None, "fish_name": None, "cast_index": 2},
            ],
        )

    def test_dead_end_turnaround_mode_rotates_180_and_catches_on_return_pass(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -1.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        turned_180 = False

        def _detect_fish(_frame) -> list[FishShadow]:
            nonlocal turned_180
            if abs((world.camera_yaw_deg % 360.0) - 180.0) < 25.0:
                turned_180 = True
            # Only spawn a fish AFTER the character has turned 180° at the dead end and started walking back!
            if turned_180 and -3.5 <= world.wy <= -1.0:
                return [
                    FishShadow(
                        cx=380.0, cy=360.0, area_px=900, peak_contrast=68.0,
                        box=(350, 340, 60, 40), dist_to_player=266.0, is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            return AimResult("hit_cast", world.capture(), drop_xy=(380, 360))

        def _fake_reel(*_args, **_kwargs):
            return CastCaught(name="鲈鱼")

        result = _run_world(
            world,
            params={"route_end_mode": "turnaround", "max_catches": 1, "max_grid_steps": 80, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_fish,
            aim_side_effect=_fake_aim,
            reel_side_effect=_fake_reel,
        )

        self.assertTrue(result.succeeded)
        self.assertTrue(turned_180)
        self.assertEqual(result.catches, 1)

    def test_out_of_range_walks_line_then_recasts_once(self) -> None:
        for strategy in ("center_recheck", "flick_cast"):
            for second_result in ("hit_cast", "cancelled"):
                with self.subTest(strategy=strategy, second_result=second_result):
                    world = _TimedPatrolWorld(
                        {(0, y): "path" for y in range(0, -8, -1)}, start_xy=(0.0, -1.0),
                        axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
                    )
                    aimed = []

                    def detect(_frame):
                        y = 265.0 + (-1.0 - world.wy) * 75.0
                        if y > 550:
                            return []
                        return [FishShadow(840, y, 800, 52, (815, int(y) - 20, 50, 40),
                                           (200 ** 2 + (y - 420) ** 2) ** 0.5)]

                    def aim(*_args, initial_target, **_kw):
                        self.assertEqual(
                            _kw["direct_first_move"],
                            strategy in ("flick_cast", "independent_reticle"),
                        )
                        aimed.append(initial_target)
                        if len(aimed) == 1 or second_result == "cancelled":
                            return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
                        return AimResult("hit_cast", world.capture(), drop_xy=(840, 320))

                    with patch.object(_DummyFishingVision, "tool_tab_ready", True):
                        result = _run_world(
                            world, params={"route_end_mode": "stop", "max_catches": 1, "max_grid_steps": 50,
                                           "cast_strategy": strategy, "approach_shore": False, "enable_sprint": False},
                            fish_detector_fn=detect, aim_side_effect=aim,
                            reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                        )
                    self.assertEqual(len(aimed), 2, aimed)
                    self.assertGreater(aimed[1].cy, aimed[0].cy)
                    self.assertLess(aimed[1].dist_to_player, aimed[0].dist_to_player)
                    self.assertEqual(result.catches, int(second_result == "hit_cast"))
                    self.assertEqual(result.casts, result.catches)

    def test_caught_school_resumes_forward_from_bank_but_land_barrier_recovers(self) -> None:
        fish = FishShadow(920, 350, 800, 52, (895, 330, 50, 40), 300)
        for barrier in (False, True):
            world = _VirtualTileWorld(
                {(0, y): "path" for y in range(0, -9, -1)}, start_xy=(1, -2),
                axe_equipped=True, route_style="line",
            )
            frame = world.capture()
            approach = ilf._ShoreApproachResult(fish, frame, ("right",), 1, -100, 0, True)
            patrol = ilf._ContinuousLinePatrol()
            with (
                self.subTest(barrier=barrier),
                patch.object(ilf, "_approach_shore_airwall", return_value=approach),
                patch.object(ilf, "is_fish_separated_by_land_barrier", return_value=barrier),
                patch.object(ilf, "_fish_confirmed_target", return_value=ilf._FishAttemptOutcome("caught")) as cast,
                patch.object(patrol, "restore_pitch_quick"),
                patch.object(ilf, "_return_to_white_line", wraps=ilf._return_to_white_line) as recover,
            ):
                ilf._run_confirmed_school_session(
                    world, world, patrol, initial_target=fish, initial_frame=frame, water_mask=None,
                    approach_shore=True, segment_frame=lambda _: None, plan_frame=plan_white_line_contour_2d,
                    detect_fish=lambda _: [], detect_fish_with_water=lambda *_: [], c_vision=None, f_vision=None,
                    detector=None, fd_vision=None, adaptive_tracker=None, net_guard=None, tracker=None,
                    stop_ctrl=SimpleNamespace(check=lambda _: None, timed_stop=lambda: None),
                    harvest_counts=None, counters=ilf._SessionCounters(), skip_zones=[], target_quality="all",
                    verify_fish_before_release=True, predictive_lead=False, direct_first_move=False,
                    bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
                    footprints_vision=None, footprints_state=None,
                )
                self.assertEqual(cast.called, not barrier)
                self.assertEqual(recover.called, barrier)
                if barrier:
                    self.assertLess(world.wx, 1)
                else:
                    # After the catch the player stays on the bank; the next patrol step walks on from there.
                    self.assertFalse(patrol.walking)
                    self.assertEqual((world.wx, world.wy), (1, -2))
                patrol.close(world)

    def test_confirmed_session_passes_bank_aware_to_both_approach_flows(self) -> None:
        fish = FishShadow(
            cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0,
            box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for bank_side, approach_name in (
            (0, "_approach_shore_airwall"),
            (1, "_approach_water_bank_side"),
        ):
            with self.subTest(bank_side=bank_side):
                world = _VirtualTileWorld(
                    {(0, y): "path" for y in range(0, -6, -1)}, start_xy=(0, -2),
                    axe_equipped=True, route_style="line",
                )
                approach = ilf._ShoreApproachResult(fish, frame, ("right",), 1, 40.0, 0.0, True)
                patrol = ilf._ContinuousLinePatrol()
                with (
                    patch.object(ilf, approach_name, return_value=approach) as approach_fn,
                    patch.object(ilf, "is_fish_separated_by_land_barrier", return_value=False),
                    patch.object(
                        ilf, "_fish_confirmed_target", return_value=ilf._FishAttemptOutcome("stop")
                    ),
                ):
                    result = ilf._run_confirmed_school_session(
                        world, world, patrol, initial_target=fish, initial_frame=frame, water_mask=None,
                        approach_shore=bank_side == 0, water_bank_side=bank_side,
                        segment_frame=lambda _: None, plan_frame=plan_white_line_contour_2d,
                        detect_fish=lambda _: [], detect_fish_with_water=lambda *_: [],
                        c_vision=None, f_vision=None, detector=None, fd_vision=None,
                        adaptive_tracker=None, net_guard=None, tracker=None,
                        stop_ctrl=SimpleNamespace(check=lambda _: None, timed_stop=lambda: None),
                        harvest_counts=None, counters=ilf._SessionCounters(), skip_zones=[],
                        target_quality="all", verify_fish_before_release=True,
                        predictive_lead=False, direct_first_move=False,
                        bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
                        footprints_vision=None, footprints_state=None,
                        cast_strategy_key="adaptive_flick",
                    )
                    patrol.close(world)
                self.assertIs(approach_fn.call_args.kwargs["bank_aware"], True)
                self.assertEqual(result[0], "stop")

    def test_range_retry_reuses_white_line_and_shore_approach(self) -> None:
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -8, -1)}, start_xy=(0.0, -1.0),
            axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
        )
        aimed = []
        fish = FishShadow(810, 260, 800, 52, (785, 240, 50, 40), 233)
        closer = FishShadow(815, 330, 800, 52, (790, 310, 50, 40), 198)

        def aim(*_args, initial_target, **_kw):
            aimed.append(initial_target)
            if len(aimed) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
            return AimResult("hit_cast", world.capture(), drop_xy=(815, 330))

        def detect(_frame):
            if not aimed:
                return [fish]
            if world.wy > -1.1:
                return []  # briefly hidden while returning to the line
            return [closer]

        def at_bank(_rt, _ad, target, frame, **_kw):
            return ilf._ShoreApproachResult(target, frame, ("right",), 1, -25, 0, True)

        with (
            patch.object(ilf, "_approach_shore_airwall", side_effect=at_bank) as shore,
            patch.object(ilf, "_return_to_white_line") as back,
        ):
            result = _run_world(
                world, params={"route_end_mode": "stop", "max_catches": 1, "max_grid_steps": 50},
                fish_detector_fn=detect, aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
            )
        self.assertEqual(aimed, [fish, closer])
        self.assertEqual(result.catches, 1)
        self.assertEqual(shore.call_count, 2)
        self.assertEqual(back.call_count, 2)

    def test_range_retry_does_not_self_switch_shifted_target_but_switches_distinct_fish(self) -> None:
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -8, -1)}, start_xy=(0.0, -1.0),
            axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
        )
        aimed: list[FishShadow] = []
        fish = FishShadow(810, 260, 800, 52, (785, 240, 50, 40), 233)
        # Shifted 120px (>110px skip radius, <=145px RouteRecast match) with only 8px drop (<15px ready).
        shifted_same = FishShadow(810, 380, 800, 52, (785, 360, 50, 40), 225)
        distinct_fish = FishShadow(450, 380, 800, 52, (425, 360, 50, 40), 195)
        scan_ticks = [0]

        def aim(*_args, initial_target, **_kw):
            aimed.append(initial_target)
            if len(aimed) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
            return AimResult("hit_cast", world.capture(), drop_xy=(450, 380))

        def detect(_frame):
            if not aimed:
                return [fish]
            scan_ticks[0] += 1
            if scan_ticks[0] <= 2:
                return [shifted_same]
            return [shifted_same, distinct_fish]

        def at_bank(_rt, _ad, target, frame, **_kw):
            return ilf._ShoreApproachResult(target, frame, ("right",), 1, -25, 0, True)

        with (
            patch.object(ilf, "_approach_shore_airwall", side_effect=at_bank),
            patch.object(ilf, "_return_to_white_line"),
        ):
            result = _run_world(
                world, params={"route_end_mode": "stop", "max_catches": 1, "max_grid_steps": 50},
                fish_detector_fn=detect, aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
            )
        self.assertEqual(result.catches, 1)
        self.assertEqual(aimed, [fish, distinct_fish])

    def test_vitality_ocr_timer_resets_only_on_cancel_or_miss_not_normal_catch(self) -> None:
        from obsyc.agent.fishing_shared import CastMiss

        fish = FishShadow(810, 330, 800, 52, (785, 310, 50, 40), 198)
        for scenario, aim_fn, reel_fn, exp_reset in (
            ("caught", lambda *_a, **_kw: AimResult("hit_cast", _a[0].capture(), drop_xy=(810, 330)), lambda *_a, **_kw: CastCaught(name="鲤鱼"), False),
            ("cancelled", lambda *_a, **_kw: AimResult("cancelled", _a[0].capture(), cancel_reason="on_target_miss"), None, True),
            ("miss", lambda *_a, **_kw: AimResult("hit_cast", _a[0].capture(), drop_xy=(810, 330)), lambda *_a, **_kw: CastMiss(), True),
        ):
            with self.subTest(scenario=scenario):
                world = _VirtualTileWorld(
                    {(0, y): "path" for y in range(0, -5, -1)}, start_xy=(0.0, -1.0),
                    axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
                )
                detect_calls = [0]
                vitality_at_guard: list[float] = []
                orig_guard = ilf._guard_patrol_frame

                def _spy_guard(*a, **kw):
                    vitality_at_guard.append(float(kw["popup_state"].next_vitality_check_at))
                    return orig_guard(*a, **kw)

                def _detect(_f):
                    detect_calls[0] += 1
                    if detect_calls[0] <= 2:
                        return [fish]
                    return []

                with (
                    patch.object(ilf, "_guard_patrol_frame", side_effect=_spy_guard),
                    patch.object(ilf, "_approach_shore_airwall", side_effect=lambda _rt, _ad, t, f, **_kw: ilf._ShoreApproachResult(t, f, (), 0, 0, 0, False)),
                ):
                    _run_world(
                        world, params={"route_end_mode": "stop", "max_catches": 2, "max_grid_steps": 6},
                        fish_detector_fn=_detect, aim_side_effect=aim_fn, reel_side_effect=reel_fn,
                    )
                # First patrol tick sees 0.0 (initial check); subsequent ticks see >0 unless reset to 0.0 after cancel/miss.
                post_initial = vitality_at_guard[1:]
                self.assertTrue(len(post_initial) >= 1)
                self.assertEqual(any(v == 0.0 for v in post_initial), exp_reset)

    def test_cancelled_false_positive_is_skipped_and_walk_continues_to_end(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _TimedPatrolWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        aim_count = 0

        def _detect_static_rock(_frame) -> list[FishShadow]:
            # A rock at world (x=+2.2, y=-2.0) projects onto screen based on player's wy.
            screen_y = float(OY) + (-2.0 - world.wy) * 75.0
            if 120.0 <= screen_y <= 600.0:
                return [
                    FishShadow(
                        cx=860.0, cy=screen_y, area_px=800, peak_contrast=52.0,
                        box=(835, int(screen_y) - 20, 50, 40),
                        dist_to_player=((860.0 - 640.0) ** 2 + (screen_y - 420.0) ** 2) ** 0.5,
                        is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _cancel_aim(_rt, _ad, _cv, _fv, **_kwargs) -> AimResult:
            nonlocal aim_count
            aim_count += 1
            return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")

        result = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 50, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_static_rock,
            aim_side_effect=_cancel_aim,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertEqual(result.catches, 0)
        # Skip zone shifts with walking so the static rock is attempted only once, not on every step!
        self.assertEqual(aim_count, 1)

    def test_staircase_diagonal_white_line_glides_smoothly_to_end(self) -> None:
        # 3-step diagonal shoreline staircase matching the real lakeside layout.
        cells = {
            (0, 0): "path",
            (0, -1): "path",
            (1, -1): "path",
            (1, -2): "path",
            (2, -2): "path",
            (2, -3): "path",
            (3, -3): "path",
            (3, -4): "path",
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        first_plan = plan_white_line_contour_2d(world.capture())
        self.assertTrue(first_plan.found)
        self.assertGreater(first_plan.bearing_deg, 10.0)
        self.assertLess(first_plan.bearing_deg, 65.0)

        result = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 60, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=lambda *_a, **_kw: AimResult("cancelled", None),
        )
        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertGreaterEqual(world.wx, 2.0)
        self.assertLessEqual(world.wy, -2.5)

    def test_direct_chain_defers_distant_fish_without_skipping_the_school(self) -> None:
        from ._fishing_fakes import FakeRuntime

        first = FishShadow(986, 601, 900, 75, (956, 581, 60, 40), 390)
        far = FishShadow(911, 228, 900, 75, (881, 208, 60, 40), 332, is_gold=True)
        close = FishShadow(911, 273, 900, 75, (881, 253, 60, 40), 308, is_gold=True)
        other = FishShadow(810, 344, 900, 75, (780, 324, 60, 40), 186)
        for strategy, scan, confirmed, expected in (
            ("predictive_flick", [far], [far], [first]),
            ("predictive_flick", [close], [far], [first]),
            ("predictive_flick", [far, other], [far, other], [first, other]),
            ("predictive_flick", [close], [close], [first, close]),
            ("flick_cast", [far], [far], [first, far]),
            ("adaptive_flick", [far], [far], [first, far]),
        ):
            runtime = FakeRuntime()
            counters = ilf._SessionCounters()
            zones = []
            resumed = []
            patrol = SimpleNamespace(
                restore_pitch_quick=lambda *_: None, legacy_white_line=False,
                resume_from_shore=lambda *_, **_kw: resumed.append(True),
            )
            shore = ilf._ShoreApproachResult(first, runtime.frames[0], ("right",), 0, 0, 0, True)
            with (
                self.subTest(strategy=strategy, scan=scan, confirmed=confirmed),
                patch.object(ilf, "MAX_CHAINED_SCHOOL_CATCHES", 2),
                patch.object(ilf, "_approach_shore_airwall", return_value=shore),
                patch.object(ilf, "_fish_confirmed_target", return_value=ilf._FishAttemptOutcome("caught")) as cast,
            ):
                status = ilf._run_confirmed_school_session(
                    runtime, None, patrol, initial_target=first, initial_frame=runtime.frames[0],
                    water_mask=None, approach_shore=True, segment_frame=lambda _: None, plan_frame=None,
                    detect_fish=lambda _: confirmed, detect_fish_with_water=lambda *_: scan,
                    c_vision=None, f_vision=None, detector=None, fd_vision=None, adaptive_tracker=None,
                    stop_ctrl=SimpleNamespace(check=lambda _: None, timed_stop=lambda: None),
                    net_guard=None, tracker=None, harvest_counts=None, counters=counters, skip_zones=zones,
                    target_quality="gold_priority", verify_fish_before_release=True, predictive_lead=False,
                    bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
                    footprints_vision=None, footprints_state=None, cast_strategy_key=strategy,
                )
                self.assertEqual([call.kwargs["target"] for call in cast.call_args_list], expected)
                self.assertEqual(status, ("continue", 0.0))
                self.assertEqual(resumed, [True])
                self.assertIsNone(counters.range_retry)
                self.assertEqual(zones, [])

    def test_chain_rechecks_a_second_frame_and_stops_scanning_at_the_limit(self) -> None:
        from ._fishing_fakes import FakeRuntime

        fish = FishShadow(
            cx=380, cy=330, area_px=900, peak_contrast=75, box=(350, 310, 60, 40),
            dist_to_player=275, is_gold=False, source="ai_fish",
        )
        for flick, scan, delay in ((False, 0.025, 0.020), (False, 0.150, 0.015), (True, 0.025, 0.020), (True, 0.150, 0.015)):
            runtime = FakeRuntime()
            with (
                self.subTest(flick=flick, scan=scan),
                patch.object(ilf, "MAX_CHAINED_SCHOOL_CATCHES", 2),
                patch.object(ilf, "task_time") as clock,
                patch.object(ilf, "_fish_confirmed_target", return_value=ilf._FishAttemptOutcome("caught")) as cast,
                patch.object(runtime, "capture", wraps=runtime.capture) as capture,
            ):
                clock.monotonic.return_value = 1.0

                def detect(_frame, _water):
                    clock.monotonic.return_value += scan
                    return [fish]

                ilf._run_confirmed_school_session(
                    runtime, None, SimpleNamespace(restore_pitch_quick=lambda *_: None),
                    initial_target=fish, initial_frame=runtime.frames[0], water_mask=None, approach_shore=False,
                    segment_frame=lambda _: None, plan_frame=None, detect_fish=lambda _: [fish],
                    detect_fish_with_water=detect, c_vision=None, f_vision=None, detector=None, fd_vision=None,
                    adaptive_tracker=None, stop_ctrl=SimpleNamespace(check=lambda _: None, timed_stop=lambda: None),
                    net_guard=None, tracker=None, harvest_counts=None, counters=ilf._SessionCounters(), skip_zones=[],
                    target_quality="all", verify_fish_before_release=True, predictive_lead=False, direct_first_move=flick,
                    bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
                    footprints_vision=None, footprints_state=None,
                )
                self.assertEqual(cast.call_count, 2)
                self.assertEqual(capture.call_count, 2)
                self.assertEqual(len(runtime.sleeps), 1)
                self.assertAlmostEqual(runtime.sleeps[0], delay)

    def test_school_session_confirmations_share_segmentation_with_water_detector(self) -> None:
        from ._fishing_fakes import FakeRuntime

        fish = FishShadow(
            cx=380, cy=330, area_px=900, peak_contrast=75, box=(350, 310, 60, 40),
            dist_to_player=275, is_gold=False, source="ai_fish",
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full((720, 1280), 255, dtype=np.uint8)
        segment_frames: list[object] = []
        escape_masks: list[object] = []
        confirm_masks: list[object] = []
        plain_frames: list[object] = []

        def segment(img):
            segment_frames.append(img)
            return InlandSegResult(
                white_line_mask=water * 0,
                water_mask=water,
                white_line_px=0,
                water_px=water.size,
            )

        def detect_fish_with_water(_img, water_mask):
            escape_masks.append(water_mask)
            return [fish]

        def detect_patrol_fish_with_water(_img, water_mask):
            confirm_masks.append(water_mask)
            return [fish]

        def detect_plain(img):
            plain_frames.append(img)
            segment(img)  # Simulate the default detector segmenting the frame internally.
            return [fish]

        runtime = FakeRuntime(frames=[frame])
        with (
            patch.object(ilf, "MAX_CHAINED_SCHOOL_CATCHES", 2),
            patch.object(
                ilf,
                "_fish_confirmed_target",
                side_effect=[
                    ilf._FishAttemptOutcome("cancelled", cancel_reason="on_target_miss"),
                    ilf._FishAttemptOutcome("caught"),
                    ilf._FishAttemptOutcome("caught"),
                ],
            ) as cast,
        ):
            ilf._run_confirmed_school_session(
                runtime, None, SimpleNamespace(restore_pitch_quick=lambda *_: None),
                initial_target=fish, initial_frame=runtime.frames[0], water_mask=None, approach_shore=False,
                segment_frame=segment, plan_frame=None, detect_fish=detect_plain,
                detect_fish_with_water=detect_fish_with_water,
                detect_patrol_fish_with_water=detect_patrol_fish_with_water,
                c_vision=None, f_vision=None, detector=None, fd_vision=None,
                adaptive_tracker=None, stop_ctrl=SimpleNamespace(check=lambda _: None, timed_stop=lambda: None),
                net_guard=None, tracker=None, harvest_counts=None, counters=ilf._SessionCounters(), skip_zones=[],
                target_quality="all", verify_fish_before_release=True, predictive_lead=False, direct_first_move=False,
                bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
                footprints_vision=None, footprints_state=None,
            )
        self.assertEqual(cast.call_count, 3)
        self.assertEqual(plain_frames, [])
        self.assertEqual(len(segment_frames), 4)
        self.assertEqual(len(confirm_masks), 2)
        self.assertTrue(all(mask is water for mask in confirm_masks))
        self.assertEqual(len(escape_masks), 2)
        self.assertTrue(all(mask is water for mask in escape_masks))

    def test_confirmed_target_retry_candidates_pass_water_mask_and_bank_awareness(self) -> None:
        from ._fishing_fakes import FakeRuntime

        fish = FishShadow(
            cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0,
            box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full((720, 1280), 255, dtype=np.uint8)
        segment_calls: list[object] = []
        seen_masks: list[object] = []
        retry_results: list[list[FishShadow]] = []

        def segment(_frame):
            segment_calls.append(_frame)
            return InlandSegResult(
                white_line_mask=water * 0,
                water_mask=water,
                white_line_px=0,
                water_px=water.size,
            )

        def detect_retry(_frame, mask):
            seen_masks.append(mask)
            return [fish]

        def aim(*_args, **_kwargs):
            return AimResult("hit_cast", frame, drop_xy=(int(fish.cx), int(fish.cy)))

        def retry(_runtime, _target, candidates, **_kwargs):
            retry_results.append(candidates(frame))
            return None

        stats = SimpleNamespace(
            try_detect_account=lambda *a, **k: None,
            sync=lambda *a, **k: None,
            flush=lambda *a, **k: None,
        )
        runtime = FakeRuntime(frames=[frame])
        with (
            patch.object(ilf, "aim_and_cast_reticle", side_effect=aim),
            patch.object(ilf, "finish_cast_and_reel", return_value=CastMiss(frame=frame)),
            patch.object(ilf, "reacquire_nearby_fish", side_effect=retry),
            patch(
                "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
                side_effect=lambda _fish, _mask, *, bank_aware=False: bank_aware,
            ),
        ):
            result = ilf._fish_confirmed_target(
                runtime,
                None,
                SimpleNamespace(reticle_ready=False),
                None,
                None,
                None,
                SimpleNamespace(adaptive_profile=None),
                SimpleNamespace(timed_stop=lambda: None),
                None,
                stats,
                ilf.Counter(),
                ilf._SessionCounters(),
                [],
                target=fish,
                target_frame=frame,
                detect_fish=lambda _frame: [fish],
                segment_frame=segment,
                detect_fish_with_water=detect_retry,
                target_quality="all",
                verify_fish_before_release=False,
                predictive_lead=False,
                bite_timeout=1.0,
                reel_timeout=1.0,
                auto_eat=False,
                record_harvest=False,
                footprints_vision=None,
                footprints_state=None,
                cast_strategy_key="adaptive_flick",
            )
        self.assertEqual(result.status, "miss")
        self.assertEqual(len(segment_calls), 1)
        self.assertEqual(len(seen_masks), 1)
        self.assertIs(seen_masks[0], water)
        self.assertEqual(retry_results, [[]])

    def test_nearby_school_chaining_catches_two_fish_without_resuming_walk(self) -> None:
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        remaining_school = [
            FishShadow(cx=380.0, cy=330.0, area_px=900, peak_contrast=75.0, box=(350, 310, 60, 40), dist_to_player=275.0, is_gold=False, source="ai_fish"),
            FishShadow(cx=430.0, cy=300.0, area_px=920, peak_contrast=78.0, box=(400, 280, 60, 40), dist_to_player=242.0, is_gold=True, source="ai_gold"),
        ]
        wy_at_casts: list[float] = []

        def _detect_school(_frame) -> list[FishShadow]:
            if world.wy <= -0.8 and remaining_school:
                return list(remaining_school)
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            wy_at_casts.append(world.wy)
            t = kwargs["initial_target"]
            return AimResult("hit_cast", world.capture(), drop_xy=(int(t.cx), int(t.cy)))

        probes = []

        def _fake_reel(*_args, **_kwargs):
            probe = _kwargs["bite_probe"]
            self.assertTrue(probe.fast)
            self.assertEqual(probe.center, (int(remaining_school[0].cx), int(remaining_school[0].cy)))
            probes.append(probe)
            remaining_school.pop(0)
            return CastCaught(name="鲫鱼")

        result = _run_world(
            world,
            params={"route_end_mode": "stop", "max_catches": 2, "max_grid_steps": 50,
                    "no_catch_stop_minutes": 0, "fast_bite": True},
            fish_detector_fn=_detect_school,
            aim_side_effect=_fake_aim,
            reel_side_effect=_fake_reel,
        )
        self.assertTrue(result.succeeded)
        self.assertEqual(result.catches, 2)
        self.assertEqual(len(wy_at_casts), 2)
        self.assertIsNot(probes[0], probes[1])
        # Both catches happened at the exact same spot via school chaining!
        self.assertAlmostEqual(wy_at_casts[0], wy_at_casts[1], places=3)

    def test_approach_shore_airwall_stops_on_stall_and_returns_to_white_line(self) -> None:
        # 1. Verify air-wall stall stops immediately after 1 pulse when frame stops shifting.
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        static_frame = world.capture()
        fish = FishShadow(
            cx=340.0, cy=360.0, area_px=900, peak_contrast=74.0,
            box=(310, 340, 60, 40), dist_to_player=316.0, is_gold=False, source="ai_fish",
        )
        with patch.object(world, "capture", return_value=static_frame):
            res = ilf._approach_shore_airwall(
                world,
                world,
                fish,
                static_frame,
                detect_fish=lambda _f: [fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
            )
        self.assertTrue(res.hit_airwall)
        self.assertEqual(res.moved_pulses, 0)
        self.assertEqual(res.keys, ("left",))
        self.assertIsNotNone(res.target)

        # 2. Verify free shore step moves left off the white line and `_return_to_white_line` steps back.
        world2 = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        res2 = ilf._approach_shore_airwall(
            world2,
            world2,
            fish,
            world2.capture(),
            detect_fish=lambda _f: [fish],
            plan_line_fn=plan_white_line_contour_2d,
            target_quality="all",
            skip_zones=[],
        )
        self.assertGreater(res2.moved_pulses, 0)
        self.assertLess(world2.wx, -0.3)
        ilf._return_to_white_line(
            world2,
            world2,
            res2,
            plan_line_fn=plan_white_line_contour_2d,
            skip_zones=[],
        )
        self.assertGreater(world2.wx, -0.5)

        # 3. Verify a single turn-in-place zero-shift pulse (pulse 0) does NOT falsely abort shore approach.
        world3 = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        pulse_shifts = iter([(0.0, 0.0), (55.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
        with patch.object(ilf, "_measure_ground_shift_px", side_effect=lambda _a, _b: next(pulse_shifts, (0.0, 0.0))):
            res3 = ilf._approach_shore_airwall(
                world3,
                world3,
                fish,
                world3.capture(),
                detect_fish=lambda _f: [fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
            )
        self.assertTrue(res3.hit_airwall)
        self.assertEqual(res3.moved_pulses, 1)
        self.assertGreaterEqual(abs(res3.cum_dx), 50.0)

    def test_bobber_ripple_requires_visible_water_not_cap_or_glare(self) -> None:
        import cv2

        for scale in (1, 2):
            center = (160 * scale, 180 * scale)
            frame = np.zeros((720 * scale, 320 * scale, 3), dtype=np.uint8)
            water = np.full((720, 320), 255, dtype=np.uint8)
            cv2.circle(frame, center, 12 * scale, (255, 255, 255), -1)
            self.assertFalse(detect_inland_bobber_ripple(frame, water, center))
            cv2.circle(frame, center, 30 * scale, (210, 220, 225), 5 * scale)
            self.assertTrue(detect_inland_bobber_ripple(frame, water, center))
            self.assertFalse(detect_inland_bobber_ripple(frame, water * 0, center))
            self.assertFalse(detect_inland_bobber_ripple(frame, None, center))
            frame.fill(220)
            self.assertFalse(detect_inland_bobber_ripple(frame, water, center))

    def test_bobber_ripple_preempts_escape_only_for_current_cast(self) -> None:
        import cv2

        center = (850, 350)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        cv2.circle(frame, center, 10, (225, 225, 225), 2)
        cv2.circle(frame, center, 7, (50, 75, 195), -1)
        ripple = frame.copy()
        cv2.circle(ripple, center, 30, (220, 220, 220), 5)
        far = FishShadow(cx=1060.0, cy=350.0, area_px=900, peak_contrast=75.0, box=(1020, 325, 80, 50),
                         dist_to_player=420.0, is_gold=False, source="ai_fish")
        for at in (1.5, 3.5, None):
            with self.subTest(ripple_at=at):
                check, reset = ilf._make_inland_escape_checker(lambda _: [far], center, segment_frame=lambda _: seg)
                self.assertFalse(check(ripple, 0.25, 0.0))  # initial splash
                for t in (1.5, 2.7, 3.1, 3.5, 3.6):
                    cur = (ripple if t == at else frame).copy()
                    cur[300:312, 830:842] = int(t * 20) % 250
                    self.assertEqual(check(cur, t, 0.0), at is None and t == 3.6)
                if at is not None:
                    reset()  # clearing a popup does not start a new cast
                    for t in (7.6, 8.0, 8.4, 12.0, 13.0, 14.0):
                        cur = frame.copy()
                        cur[300:312, 830:842] = int(t * 10) % 250
                        self.assertFalse(check(cur, t, 0.0))

    def test_landing_ring_must_clear_before_new_ripple_protects_cast(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        center = (850, 350)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        far = FishShadow(1060, 350, 900, 75, (1020, 325, 80, 50), 420)
        for flick in (False, True):
            for case in ("splash", "lingering", "new_ring"):
                with (
                    self.subTest(flick=flick, case=case),
                    patch.object(ilf, "detect_inland_bobber", return_value=center),
                    patch.object(ilf, "detect_inland_bobber_ripple") as ripple,
                ):
                    check, reset = ilf._make_inland_escape_checker(
                        lambda _: [far], center, flick=flick, segment_frame=lambda _: seg,
                    )
                    for t in (1.0, 1.4, 1.8, 2.1, 2.5, 2.9, 3.3, 3.7, 3.8):
                        frame[300:312, 830:842] += 1
                        ripple.return_value = t <= 1.8 or case == "lingering" or (case == "new_ring" and t == 3.3)
                        if t == 2.1:
                            reset()  # A popup does not turn a landing ring into a new one.
                        escaped = check(frame, t, 0.0)
                        if escaped:
                            break
                    self.assertEqual(escaped, case != "new_ring")
                    if escaped:
                        self.assertEqual(t, 3.8)

    def test_direct_pond_rechecks_departure_after_overlapping_splash(self) -> None:
        center = (850, 350)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        far = FishShadow(1060, 350, 900, 75, (1020, 325, 80, 50), 420)
        close = FishShadow(880, 350, 900, 65, (840, 325, 80, 50), 250)
        for scenario in ("away", "still_near", "hidden", "persistent_ring", "other_strategy"):
            with (
                self.subTest(scenario=scenario),
                patch.object(ilf, "detect_inland_bobber", return_value=center),
                patch.object(ilf, "detect_inland_bobber_ripple") as ripple,
            ):
                fish = [close]
                check, _ = ilf._make_inland_escape_checker(
                    lambda _: fish, center, flick=True, segment_frame=lambda _: seg,
                    resume_after_ripple=scenario != "other_strategy",
                )
                for t in (1.0, 1.5, 2.7, 3.1, 3.5, 3.9, 4.0, 7.6, 8.0, 8.4, 8.5):
                    frame[300:312, 830:842] += 1
                    ripple.return_value = t <= 2.7 or scenario == "persistent_ring"
                    if t > 2.7 and scenario != "still_near":
                        fish = [] if scenario == "hidden" else [far]
                    escaped = check(frame, t, 0.0)
                    if escaped:
                        break
                self.assertEqual(escaped, scenario in ("away", "persistent_ring"))
                if escaped:
                    self.assertEqual(t, 8.5 if scenario == "persistent_ring" else 4.0)

    def test_early_contact_before_two_seconds_or_overlapping_splash(self) -> None:
        center = (850, 350)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        far = FishShadow(1060, 350, 900, 75, (1020, 325, 80, 50), 420)
        close = FishShadow(880, 350, 900, 65, (840, 325, 80, 50), 250)
        for flick in (False, True):
            for case in ("second", "late_first", "overlap"):
                with (
                    self.subTest(flick=flick, case=case),
                    patch.object(ilf, "detect_inland_bobber", return_value=center),
                    patch.object(ilf, "detect_inland_bobber_ripple") as ripple,
                ):
                    check, _ = ilf._make_inland_escape_checker(
                        lambda _: [close] if case == "overlap" and t == 2.7 else [far],
                        center, flick=flick, segment_frame=lambda _: seg,
                    )
                    for t in (1.0, 1.3, 1.6, 2.1, 2.7, 3.1, 3.5, 3.9, 4.3):
                        frame[300:312, 830:842] += 1
                        ripple.return_value = (
                            (case == "second" and t in (1.0, 1.6))
                            or (case == "late_first" and t == 1.6)
                            or (case == "overlap" and t <= 2.7)
                        )
                        self.assertFalse(check(frame, t, 0.0))

    def test_flick_cyan_arcs_between_checks_and_rejects_distant_float(self) -> None:
        import cv2

        center = (573, 328)
        frame = np.full((720, 1280, 3), (98, 80, 34), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        line = frame.copy()
        cv2.line(line, (530, 357), center, (250, 192, 100), 2)
        self.assertFalse(detect_inland_bobber_ripple(line, water, center))
        ring = line.copy()
        cv2.ellipse(ring, (573, 314), (18, 13), 0, 10, 310, (250, 192, 100), 1)
        self.assertTrue(detect_inland_bobber_ripple(ring, water, center))
        self.assertFalse(detect_inland_bobber_ripple(ring, water * 0, center))
        near = FishShadow(580, 330, 900, 75, (540, 305, 80, 50), 150)
        far = FishShadow(900, 350, 900, 75, (860, 325, 80, 50), 420)
        for flick in (False, True):
            for contact in (True, False):
                with self.subTest(flick=flick, contact=contact), patch.object(ilf, "detect_inland_bobber", return_value=(706, 369)):
                    check, _ = ilf._make_inland_escape_checker(
                        lambda _: [far if contact else near], center, flick=flick, segment_frame=lambda _: seg,
                    )
                    for tick in (1.0, 1.4, 2.7, 3.1, 3.2, 3.5, 3.9, 4.3):
                        frame[300:312, 830:842] += 1
                        self.assertFalse(check(ring if contact and tick == 3.2 else frame, tick, 0.0))

    def test_flick_window_learns_from_six_ordinary_hits_and_resets_on_cancel(self) -> None:
        from dataclasses import replace

        window = ilf._PondAimWindow()
        fish = FishShadow(850, 350, 900, 75, (810, 325, 80, 50), 270)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        hit = AimResult("hit_cast", frame, (850, 350), target_box=fish.box)
        for sec in (1.1, 1.8, 2.4, 1.7, 2.0):
            self.assertEqual(window.timeout(fish), 4.5)
            window.observe(fish, hit, sec)
        self.assertEqual(window.timeout(fish), 4.5)
        window.observe(fish, hit, 1.5)
        self.assertAlmostEqual(window.timeout(fish), 3.9)
        for target in (replace(fish, is_gold=True), replace(fish, cy=500), replace(fish, dist_to_player=425)):
            self.assertEqual(window.timeout(target), 4.5)
        moved = replace(hit, target_box=(950, 325, 80, 50))
        self.assertEqual(window.observe(fish, moved, 1.5), "moving")
        self.assertEqual(window.timeout(fish), 4.5)
        window.observe(fish, hit, 1.5)
        window.observe(fish, AimResult("cancelled", frame, None, cancel_reason="out_of_range"), 3.4)
        self.assertEqual(window.timeout(fish), 4.5)

    def test_flick_escape_counts_only_new_frames_and_rechecks_before_returning(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        far = FishShadow(1060, 350, 900, 75, (1020, 325, 80, 50), 420)
        for flick in (False, True):
            for gold in (False, True):
                with self.subTest(flick=flick, gold=gold):
                    check, reset = ilf._make_inland_escape_checker(lambda _: [far], (850, 350), flick=flick, gold_target=gold)
                    self.assertFalse(check(frame, 2.7, 0.0))
                    for t in (3.1, 3.5, 3.9):
                        self.assertFalse(check(frame.copy(), t, 0.0))
                    for tick in range(2 + int(gold)):
                        frame[300:310, 830:840] += 1
                        self.assertFalse(check(frame, 4.4 + tick * 0.4, 0.0))
                    self.assertFalse(check(frame, 5.4, 0.0))
                    frame[300:310, 830:840] += 1
                    self.assertTrue(check(frame, 5.45, 0.0))
                    reset()
                    self.assertFalse(check(frame, 6.0, 0.0))

    def test_flick_recheck_only_accepts_weak_shadow_near_bobber(self) -> None:
        from dataclasses import replace

        center = (850, 350)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        far = FishShadow(1060, 350, 900, 75, (1020, 325, 80, 50), 420)
        for flick in (False, True):
            for dx in (20, 180):
                with (
                    self.subTest(flick=flick, dx=dx),
                    patch.object(ilf, "detect_inland_bobber", return_value=center) as bobber,
                    patch.object(
                        ilf,
                        "detect_inland_fish_shadows",
                        return_value=[far, replace(far, cx=850 + dx, peak_contrast=18)],
                    ) as weak,
                ):
                    # Mirror run_inland_lake_fishing: detect_fish is a wrapper closure, not detect_inland_fish_shadows.
                    check, _ = ilf._make_inland_escape_checker(
                        lambda img: weak(img),
                        center,
                        flick=flick,
                        segment_frame=lambda _: seg,
                        detect_fish_with_water=lambda *_: [far],
                        detect_weak_fish=lambda img, wm: weak(
                            img,
                            water_mask=wm,
                            mask_route_line=False,
                            use_inland_seg=False,
                            conf_fish=ilf.ESCAPE_WEAK_RECHECK_CONF_FISH,
                        ),
                    )
                    for t in (1.1, 1.5, 2.7, 3.1, 3.5):
                        frame[300:310, 830:840] += 1
                        self.assertFalse(check(frame, t, 0.0))
                    self.assertEqual(bobber.call_count, 2)
                    weak.assert_not_called()
                    frame[300:310, 830:840] += 1
                    self.assertEqual(check(frame, 3.56, 0.0), dx == 180)
                    self.assertEqual(weak.call_count, 1)
                    self.assertEqual(weak.call_args.kwargs.get("conf_fish"), ilf.ESCAPE_WEAK_RECHECK_CONF_FISH)
                    self.assertIs(weak.call_args.kwargs.get("mask_route_line"), False)
                    self.assertIs(weak.call_args.kwargs.get("use_inland_seg"), False)

    def test_run_inland_lake_fishing_wires_weak_recheck_callback(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        wl = np.zeros(frame.shape[:2], dtype=np.uint8)
        wl[100:520, 628:652] = 255
        seg_res = InlandSegResult(
            white_line_mask=wl,
            water_mask=water,
            white_line_px=int(np.count_nonzero(wl)),
            water_px=water.size,
        )
        fake_seg = SimpleNamespace(backend="onnxruntime", segment=lambda *_a, **_kw: seg_res)
        fish = FishShadow(820, 340, 900, 75, (780, 315, 80, 50), 260)
        captured_weak: list[object] = []

        def _fake_school(*_a: object, **kw: object) -> tuple[str, float]:
            captured_weak.append(kw.get("detect_weak_fish"))
            return ("stop", 0.0)

        class _MinimalRuntime:
            display_profile = ilf.DisplayProfile.WINDOWED
            capture_horizontal_scale = 1.0
            capture_vertical_scale = 1.0
            stopped = False
            controller = object()

            def capture(self) -> np.ndarray:
                return frame

            def sleep(self, _s: float) -> None:
                return None

            def log(self, _msg: str, **_kw: object) -> None:
                return None

            def find_text(self, *_a: object, **_kw: object) -> None:
                return None

        class _MinimalAdapter:
            bindings = SimpleNamespace(get=lambda _k: SimpleNamespace(kind="key", code=87))

            def check(self) -> None:
                return None

            def foreground(self) -> bool:
                return False

            def _down(self, _b: object) -> None:
                return None

            def release_key(self, _code: int) -> None:
                return None

            def wait(self, _s: float, **_kw: object) -> None:
                return None

            def release(self) -> None:
                return None

        fake_tracker = SimpleNamespace(
            try_detect_account=lambda *_a, **_kw: None,
            finish=lambda **_kw: True,
            fish_rarity={},
            account_key="default",
        )
        with (
            patch.object(ilf, "get_inland_segmenter", return_value=fake_seg),
            patch.object(ilf, "get_fish_detector", return_value=object()),
            patch.object(ilf, "detect_inland_fish_shadows", return_value=[fish]) as mock_det,
            patch.object(ilf, "is_ready_to_cast_inland", return_value=True),
            patch.object(ilf, "_confirm_inland_fish", return_value=(fish, frame)),
            patch.object(ilf, "_run_confirmed_school_session", side_effect=_fake_school),
            patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(ilf, "_clear_startup_blocking_popup", return_value=False),
            patch.object(ilf, "ensure_walk_mode", return_value=None),
            patch.object(ilf, "pitch_to_top_down", return_value=None),
            patch.object(ilf, "relative_camera", return_value=None),
            patch.object(ilf, "FishingSessionTracker", return_value=fake_tracker),
            patch.object(ilf, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *_a, **_kw: False)),
            patch("obsyc.agent.telemetry.record_task_metrics"),
        ):
            ilf.run_inland_lake_fishing(
                _MinimalRuntime(),  # type: ignore[arg-type]
                _MinimalAdapter(),  # type: ignore[arg-type]
                {"cast_strategy": "flick_direct", "auto_eat": False},
                plan_line_fn=ilf.plan_white_line_contour_2d,
                fishing_vision=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False),  # type: ignore[arg-type]
                coastal_vision=SimpleNamespace(reticle_ready=True),  # type: ignore[arg-type]
                food_vision=SimpleNamespace(ready=False),  # type: ignore[arg-type]
                dialogue_detector=SimpleNamespace(detect=lambda _f: None),  # type: ignore[arg-type]
                network_guard=SimpleNamespace(check_and_recover=lambda _rt, f, **_kw: ilf.NetworkOk(frame=f)),  # type: ignore[arg-type]
            )
            self.assertEqual(len(captured_weak), 1)
            weak_fn = captured_weak[0]
            self.assertTrue(callable(weak_fn))
            mock_det.reset_mock()
            weak_fn(frame, water)  # type: ignore[operator]
            mock_det.assert_called_once()
            self.assertEqual(mock_det.call_args.kwargs.get("conf_fish"), ilf.ESCAPE_WEAK_RECHECK_CONF_FISH)
            self.assertIs(mock_det.call_args.kwargs.get("mask_route_line"), False)
            self.assertIs(mock_det.call_args.kwargs.get("use_inland_seg"), False)
            self.assertIs(mock_det.call_args.kwargs.get("inland_segmenter"), fake_seg)

    def test_main_patrol_confirmation_segments_settled_frame_only_once(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        wl = np.zeros(frame.shape[:2], dtype=np.uint8)
        wl[100:520, 628:652] = 255
        seg_res = InlandSegResult(
            white_line_mask=wl,
            water_mask=water,
            white_line_px=int(np.count_nonzero(wl)),
            water_px=water.size,
        )
        refine_flags: list[bool] = []

        class _CountingSegmenter:
            backend = "onnxruntime"

            def segment(self, _bgr: np.ndarray, *, refine_white_line_cv: bool = True) -> InlandSegResult:
                refine_flags.append(refine_white_line_cv)
                return seg_res

        fake_seg = _CountingSegmenter()
        fish = FishShadow(820, 340, 900, 75, (780, 315, 80, 50), 260)
        school_water: list[object] = []

        def _fake_school(*_a: object, **kw: object) -> tuple[str, float]:
            school_water.append(kw.get("water_mask"))
            return ("stop", 0.0)

        class _MinimalRuntime:
            display_profile = ilf.DisplayProfile.WINDOWED
            capture_horizontal_scale = 1.0
            capture_vertical_scale = 1.0
            stopped = False
            controller = object()

            def capture(self) -> np.ndarray:
                return frame

            def sleep(self, _s: float) -> None:
                return None

            def log(self, _msg: str, **_kw: object) -> None:
                return None

            def find_text(self, *_a: object, **_kw: object) -> None:
                return None

        class _MinimalAdapter:
            bindings = SimpleNamespace(get=lambda _k: SimpleNamespace(kind="key", code=87))

            def check(self) -> None:
                return None

            def foreground(self) -> bool:
                return False

            def _down(self, _b: object) -> None:
                return None

            def release_key(self, _code: int) -> None:
                return None

            def wait(self, _s: float, **_kw: object) -> None:
                return None

            def release(self) -> None:
                return None

        fake_tracker = SimpleNamespace(
            try_detect_account=lambda *_a, **_kw: None,
            finish=lambda **_kw: True,
            fish_rarity={},
            account_key="default",
        )
        original_confirm = ilf._confirm_inland_fish
        confirmation_refine_flags: list[list[bool]] = []

        def _spy_confirm(*args: object, **kwargs: object):
            start = len(refine_flags)
            result = original_confirm(*args, **kwargs)  # type: ignore[arg-type]
            confirmation_refine_flags.append(refine_flags[start:])
            return result

        with (
            patch.object(ilf, "get_inland_segmenter", return_value=fake_seg),
            patch.object(ilf, "get_fish_detector", return_value=object()),
            patch.object(ilf, "detect_inland_fish_shadows", return_value=[fish]),
            patch.object(ilf, "is_ready_to_cast_inland", return_value=True),
            patch.object(ilf, "_confirm_inland_fish", side_effect=_spy_confirm),
            patch.object(ilf, "_run_confirmed_school_session", side_effect=_fake_school),
            patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(ilf, "_clear_startup_blocking_popup", return_value=False),
            patch.object(ilf, "ensure_walk_mode", return_value=None),
            patch.object(ilf, "pitch_to_top_down", return_value=None),
            patch.object(ilf, "relative_camera", return_value=None),
            patch.object(ilf, "FishingSessionTracker", return_value=fake_tracker),
            patch.object(ilf, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *_a, **_kw: False)),
            patch("obsyc.agent.telemetry.record_task_metrics"),
        ):
            ilf.run_inland_lake_fishing(
                _MinimalRuntime(),  # type: ignore[arg-type]
                _MinimalAdapter(),  # type: ignore[arg-type]
                {"cast_strategy": "flick_direct", "auto_eat": False},
                plan_line_fn=ilf.plan_white_line_contour_2d,
                fishing_vision=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False),  # type: ignore[arg-type]
                coastal_vision=SimpleNamespace(reticle_ready=True),  # type: ignore[arg-type]
                food_vision=SimpleNamespace(ready=False),  # type: ignore[arg-type]
                dialogue_detector=SimpleNamespace(detect=lambda _f: None),  # type: ignore[arg-type]
                network_guard=SimpleNamespace(check_and_recover=lambda _rt, f, **_kw: ilf.NetworkOk(frame=f)),  # type: ignore[arg-type]
            )
        self.assertEqual(len(confirmation_refine_flags), 1)
        # The settled frame must use `segment_water_only` (refine_white_line_cv=False) once.
        self.assertEqual(confirmation_refine_flags[0].count(False), 1)
        self.assertEqual(len(school_water), 1)
        self.assertIs(school_water[0], water)

    def test_grazed_cast_escape_checker_triggers_fast_and_recasts_once(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        drop_xy = (850, 400)

        def _tick_frame(base: np.ndarray, step: int) -> np.ndarray:
            out = base.copy()
            out[220:230, 220:230] = step % 250
            return out

        # 1. Fish visibly grazed and swimming away (144px -> 150px -> 157px) triggers fast escape after 1-frame recheck (~3.6s).
        drifting_seq = iter([
            [FishShadow(cx=992.0, cy=425.0, area_px=900, peak_contrast=75.0, box=(950, 400, 80, 50), dist_to_player=352.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=980.0, cy=475.0, area_px=900, peak_contrast=75.0, box=(940, 450, 80, 50), dist_to_player=340.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=955.0, cy=517.0, area_px=900, peak_contrast=75.0, box=(915, 492, 80, 50), dist_to_player=329.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=950.0, cy=525.0, area_px=900, peak_contrast=75.0, box=(910, 500, 80, 50), dist_to_player=325.0, is_gold=False, source="ai_fish")],
        ])
        chk, _ = ilf._make_inland_escape_checker(lambda _f: next(drifting_seq), drop_xy)
        self.assertFalse(chk(_tick_frame(frame, 1), 102.7, 100.0))
        self.assertFalse(chk(_tick_frame(frame, 2), 103.1, 100.0))
        self.assertFalse(chk(_tick_frame(frame, 3), 103.5, 100.0))
        self.assertTrue(chk(_tick_frame(frame, 4), 103.56, 100.0))

        # 2. Fish actively swimming closer toward bobber (155px -> 130px -> 105px) must NOT falsely escape.
        approaching_seq = iter([
            [FishShadow(cx=1005.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(965, 375, 80, 50), dist_to_player=365.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=980.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(940, 375, 80, 50), dist_to_player=340.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=955.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(915, 375, 80, 50), dist_to_player=315.0, is_gold=False, source="ai_fish")],
        ])
        chk2, _ = ilf._make_inland_escape_checker(lambda _f: next(approaching_seq), drop_xy)
        self.assertFalse(chk2(_tick_frame(frame, 1), 102.7, 100.0))
        self.assertFalse(chk2(_tick_frame(frame, 2), 103.1, 100.0))
        self.assertFalse(chk2(_tick_frame(frame, 3), 103.5, 100.0))

        # 3. Empty detection frame respects extended grace period (11.5s + 5 streaks + 1 recheck frame) so biting fish aren't yanked early,
        #    and skips empty retraction completely if water segmentation collapsed.
        chk3, _ = ilf._make_inland_escape_checker(lambda _f: [], drop_xy)
        self.assertFalse(chk3(_tick_frame(frame, 1), 105.5, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 2), 110.0, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 3), 111.6, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 4), 112.0, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 5), 112.4, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 6), 112.8, 100.0))
        self.assertFalse(chk3(_tick_frame(frame, 7), 113.2, 100.0))
        self.assertTrue(chk3(_tick_frame(frame, 8), 113.26, 100.0))

        collapsed_seg = InlandSegResult(
            white_line_mask=np.zeros((720, 1280), dtype=np.uint8),
            water_mask=np.zeros((720, 1280), dtype=np.uint8),
            white_line_px=0,
            water_px=3000,
        )
        chk_col, _ = ilf._make_inland_escape_checker(
            lambda _f: [],
            drop_xy,
            segment_frame=lambda _f: collapsed_seg,
            detect_fish_with_water=lambda _f, _w: [],
        )
        for idx, t in enumerate((112.0, 112.5, 113.0, 113.5, 114.0, 114.5), start=1):
            self.assertFalse(chk_col(_tick_frame(frame, idx), t, 100.0))

        # 4. A drifted drop_xy within the bobber protection radius is overridden by the real floating bobber
        #    in water_mask after 2 static frames, while a pinkish sleeve cuff on the shore edge is rejected.
        bobber_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bobber_frame[180:600, 620:1150] = (90, 120, 50)  # green pond water
        wm = np.zeros((720, 1280), dtype=np.uint8)
        wm[180:600, 620:1150] = 255
        import cv2
        # Sleeve cuff on left bank edge (x=622, water only on right side) -> rejected!
        sleeve_only = bobber_frame.copy()
        cv2.circle(sleeve_only, (622, 360), 14, (225, 225, 225), 2)
        cv2.circle(sleeve_only, (622, 360), 7, (50, 75, 195), -1)
        self.assertIsNone(detect_inland_bobber(sleeve_only, wm))
        # Draw white water ripple + red bobber cap surrounded by water at (748, 332) -> detected!
        cv2.circle(bobber_frame, (748, 332), 14, (225, 225, 225), 2)
        cv2.circle(bobber_frame, (748, 332), 7, (50, 75, 195), -1)
        self.assertIsNotNone(detect_inland_bobber(bobber_frame, wm))
        self.assertIsNone(detect_inland_bobber(frame, wm))

        fake_seg = InlandSegResult(
            white_line_mask=np.zeros((720, 1280), dtype=np.uint8),
            water_mask=wm,
            white_line_px=0,
            water_px=int(np.count_nonzero(wm)),
        )
        far_fish = [FishShadow(cx=960.0, cy=360.0, area_px=2000, peak_contrast=87.0, box=(920, 340, 80, 40), dist_to_player=360.0, is_gold=False, source="ai_fish")]
        probe = ilf.BiteProbe(True, (848, 342))
        chk_bob, _ = ilf._make_inland_escape_checker(
            lambda _f: far_fish,
            (848, 342),  # drifted ~100px toward far_fish (within 125px bobber guard radius)
            bite_probe=probe,
            segment_frame=lambda _f: fake_seg,
            detect_fish_with_water=lambda _f, _w: far_fish,
        )
        # Check 1 records pending bobber (still on drop_xy); Check 2 confirms static bobber -> switches to (748, 332);
        # Checks 2, 3, 4 + recheck frame see far_fish 214px away from real bobber -> triggers escape!
        self.assertFalse(chk_bob(_tick_frame(bobber_frame, 1), 102.7, 100.0))
        self.assertEqual(probe.center, (848, 342))
        self.assertFalse(chk_bob(_tick_frame(bobber_frame, 2), 103.1, 100.0))
        self.assertEqual(probe.center, detect_inland_bobber(bobber_frame, wm))
        self.assertFalse(chk_bob(_tick_frame(bobber_frame, 3), 103.5, 100.0))
        self.assertFalse(chk_bob(_tick_frame(bobber_frame, 4), 103.9, 100.0))
        self.assertTrue(chk_bob(_tick_frame(bobber_frame, 5), 103.96, 100.0))

        # 5. Stale fish lingering at 90px away retracts after ESCAPE_STALE_CHECK_AFTER_S (7.5s) + 1 recheck frame.
        lingering = [FishShadow(cx=940.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(910, 380, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish")]
        chk_stale, _ = ilf._make_inland_escape_checker(lambda _f: lingering, drop_xy)
        self.assertFalse(chk_stale(_tick_frame(frame, 1), 103.0, 100.0))
        self.assertFalse(chk_stale(_tick_frame(frame, 2), 107.6, 100.0))
        self.assertFalse(chk_stale(_tick_frame(frame, 3), 108.0, 100.0))
        self.assertFalse(chk_stale(_tick_frame(frame, 4), 108.4, 100.0))
        self.assertTrue(chk_stale(_tick_frame(frame, 5), 108.46, 100.0))

        # 6. End-to-end: CastEscaped triggers an immediate recast and catches on the 2nd cast.
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        cast_count = [0]
        caught_once = [False]

        def _detect(_f) -> list[FishShadow]:
            if caught_once[0]:
                return []
            if -2.5 <= world.wy <= -0.8:
                # Fish swam ~120px away after grazed cast but remains inside recast search radius.
                cx = 920.0 if cast_count[0] == 0 else 960.0
                cy = 360.0 if cast_count[0] == 0 else 440.0
                return [
                    FishShadow(
                        cx=cx, cy=cy, area_px=950, peak_contrast=74.0,
                        box=(int(cx - 30), int(cy - 20), 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _fake_reel(*_a, **_kw):
            cast_count[0] += 1
            if cast_count[0] == 1:
                return CastEscaped(frame=None)
            snapshot = save.call_args.kwargs
            self.assertEqual(snapshot["status"], "running")
            self.assertEqual((snapshot["casts"], snapshot["catches"]), (1, 0))
            self.assertEqual((snapshot["escaped"], snapshot["timeouts"]), (1, 0))
            caught_once[0] = True
            return CastCaught(name="青鱼", rarity="green")

        with patch("obsyc.agent.fishing_stats.try_upsert_fishing_session", return_value=True) as save:
            res = _run_world(
                world,
                params={"route_end_mode": "stop", "max_grid_steps": 50, "approach_shore": False},
                fish_detector_fn=_detect,
                aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", world.capture(), drop_xy=(850, 400)),
                reel_side_effect=_fake_reel,
            )
        self.assertEqual(save.call_args.kwargs["escaped"], 1)
        self.assertEqual(save.call_args.kwargs["timeouts"], 0)
        self.assertTrue(res.succeeded)
        self.assertEqual(res.casts, 2)
        self.assertEqual(res.catches, 1)

    def test_no_start_line_stops_cleanly(self) -> None:
        world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
        result = _run_world(
            world,
            params={"route_end_mode": "stop"},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=lambda *_a, **_kw: AimResult("cancelled", None),
        )
        self.assertFalse(result.succeeded)
        self.assertEqual(result.stop_reason, "no_start_line")

    def test_task_pipeline_and_action_wiring(self) -> None:
        fishing_cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        zh_i18n = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en_i18n = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        tasks_by_name = {t["name"]: t for t in fishing_cfg["task"]}
        self.assertIn("fishing_inland_lake", tasks_by_name)
        self.assertEqual(tasks_by_name["fishing_inland_lake"]["entry"], "Obsyc_InlandLakeFishing")
        self.assertIn("InlandLakeFishing_CastStrategy", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_IntervalNotify", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_EnableSprint", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_SunHours", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_AutoRadiantScreenshot", tasks_by_name["fishing_inland_lake"]["option"])

        notify_opt = fishing_cfg["option"]["InlandLakeFishing_IntervalNotify"]
        self.assertEqual(notify_opt["type"], "switch")
        self.assertEqual(notify_opt["default_case"], "No")
        notify_cases = {c["name"]: c for c in notify_opt["cases"]}
        self.assertEqual(notify_cases["Yes"]["option"], ["InlandLakeFishing_IntervalMinutes"])
        minutes_opt = fishing_cfg["option"]["InlandLakeFishing_IntervalMinutes"]
        self.assertEqual(minutes_opt["type"], "input")
        self.assertEqual(minutes_opt["inputs"][0]["name"], "minutes")
        self.assertEqual(minutes_opt["inputs"][0]["default"], "30")
        self.assertEqual(minutes_opt["inputs"][0]["verify"], "^[1-9][0-9]{0,3}$")
        for ref in (
            notify_opt["label"],
            notify_opt["description"],
            minutes_opt["label"],
            minutes_opt["inputs"][0]["label"],
            minutes_opt["inputs"][0]["pattern_msg"],
        ):
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        sprint_opt = fishing_cfg["option"]["InlandLakeFishing_EnableSprint"]
        self.assertEqual(sprint_opt["type"], "switch")
        self.assertEqual(sprint_opt["default_case"], "Yes")
        sprint_cases = {c["name"]: c for c in sprint_opt["cases"]}
        self.assertIs(
            sprint_cases["Yes"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["enable_sprint"],
            True,
        )
        self.assertIs(
            sprint_cases["No"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["enable_sprint"],
            False,
        )
        for ref in (sprint_opt["label"], sprint_opt["description"]):
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        shot_opt = fishing_cfg["option"]["InlandLakeFishing_AutoRadiantScreenshot"]
        self.assertEqual(shot_opt["type"], "switch")
        self.assertEqual(shot_opt["default_case"], "No")
        shot_cases = {c["name"]: c for c in shot_opt["cases"]}
        self.assertEqual(
            shot_cases["Yes"]["option"],
            ["InlandLakeFishing_RadiantScreenshotDir", "InlandLakeFishing_RadiantScreenshotMaskUid"],
        )
        self.assertIs(
            shot_cases["Yes"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["auto_radiant_screenshot"],
            True,
        )
        self.assertIs(
            shot_cases["No"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["auto_radiant_screenshot"],
            False,
        )

        dir_opt = fishing_cfg["option"]["InlandLakeFishing_RadiantScreenshotDir"]
        self.assertEqual(dir_opt["type"], "input")
        self.assertEqual(dir_opt["inputs"][0]["input_type"], "directory")
        self.assertEqual(dir_opt["inputs"][0]["placeholder"], "screenshots/fishing")
        self.assertEqual(
            dir_opt["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_dir"],
            "{directory}",
        )

        mask_opt = fishing_cfg["option"]["InlandLakeFishing_RadiantScreenshotMaskUid"]
        self.assertEqual(mask_opt["type"], "switch")
        self.assertEqual(mask_opt["default_case"], "Yes")
        mask_cases = {c["name"]: c for c in mask_opt["cases"]}
        self.assertIs(
            mask_cases["Yes"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_mask_uid"],
            True,
        )
        self.assertIs(
            mask_cases["No"]["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_mask_uid"],
            False,
        )

        for opt in (shot_opt, dir_opt, mask_opt):
            for ref in (opt["label"], opt["description"]):
                self.assertTrue(ref.startswith("$"))
                key = ref[1:]
                self.assertIn(key, zh_i18n)
                self.assertIn(key, en_i18n)

        cast_opt = fishing_cfg["option"]["InlandLakeFishing_CastStrategy"]
        self.assertEqual(cast_opt["type"], "select")
        self.assertEqual(cast_opt["default_case"], DEFAULT_INLAND_CAST_STRATEGY)
        case_names: list[str] = []
        i18n_refs = [cast_opt["label"], cast_opt["description"]]
        for case in cast_opt["cases"]:
            name = case["name"]
            case_names.append(name)
            self.assertIn(name, INLAND_CAST_STRATEGY_SPECS)
            override = case["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]
            self.assertEqual(override["cast_strategy"], name)
            i18n_refs.append(case["label"])
        self.assertEqual(case_names, list(INLAND_CAST_STRATEGY_SPECS))
        for ref in i18n_refs:
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        from obsyc.agent.inland_ai import DEFAULT_INLAND_LINE_MODEL, INLAND_LINE_MODEL_KEYS

        line_model_opt = fishing_cfg["option"]["InlandLakeFishing_LineModel"]
        self.assertEqual(line_model_opt["type"], "select")
        self.assertEqual(line_model_opt["default_case"], DEFAULT_INLAND_LINE_MODEL)
        lm_names = [c["name"] for c in line_model_opt["cases"]]
        self.assertEqual(lm_names, list(INLAND_LINE_MODEL_KEYS))
        lm_i18n_refs = [line_model_opt["label"], line_model_opt["description"]]
        for case in line_model_opt["cases"]:
            override = case["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]
            self.assertEqual(override["line_model"], case["name"])
            lm_i18n_refs.append(case["label"])
        for ref in lm_i18n_refs:
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        common_pipe = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        self.assertIn("Obsyc_InlandLakeFishing", common_pipe)
        param = common_pipe["Obsyc_InlandLakeFishing"]["custom_action_param"]
        self.assertEqual(common_pipe["Obsyc_InlandLakeFishing"]["custom_action"], "obsyc.inland_lake_fishing")
        self.assertEqual(param["cast_strategy"], DEFAULT_INLAND_CAST_STRATEGY)
        self.assertEqual(param["line_model"], DEFAULT_INLAND_LINE_MODEL)
        self.assertIs(param["enable_sprint"], True)
        self.assertEqual((param["sunrise"], param["sunset"]), ("07:00", "16:00"))

        main_src = (ROOT / "src" / "obsyc" / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("import obsyc.agent.action.inland_lake_fishing", main_src)
        self.assertTrue(issubclass(InlandLakeFishingAction, object))
        self.assertEqual(ilf._normalize_route_end_mode("stop"), "stop")
        self.assertEqual(ilf._normalize_route_end_mode("anything_else"), "turnaround")
        self.assertIn("inland_lake", VALID_MODES)
        stop_pol = parse_fishing_stop_policy({"max_catches": 12}, mode="inland_lake")
        self.assertEqual(stop_pol.mode, "inland_lake")
        self.assertEqual(stop_pol.effective_target_catches, 12)

    def test_patrol_step_respects_enable_sprint_flag(self) -> None:
        straight_plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=2.0,
            preview_bearing_deg=4.0,
            dist_to_line_px=10.0,
            reach_px=320.0,
            rear_px=1200,
            mask_px=12000,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key")),
            check=lambda: None,
            _down=lambda _b: None,
            wait=lambda _s, restore=False: None,
        )

        def _collect_sprint_wants(enable_sprint: bool) -> list[bool]:
            patrol = ilf._ContinuousLinePatrol(plan_fn=lambda _img: straight_plan)
            wants: list[bool] = []

            def _fake_sync(_rt, _ad, _fr, _now, *, want: bool) -> bool:
                wants.append(want)
                patrol.currently_sprinting = want
                return False

            patrol.sync_sprint = _fake_sync  # type: ignore[method-assign]
            for tick in range(5):
                status, _ = patrol.step(
                    runtime,
                    adapter,
                    frame,
                    straight_plan,
                    now=float(tick),
                    align_camera=False,
                    loop_at_end=True,
                    has_fish_candidate=False,
                    enable_sprint=enable_sprint,
                )
                self.assertEqual(status, "moved")
            return wants

        self.assertEqual(_collect_sprint_wants(False), [False, False, False, False, False])
        self.assertTrue(any(_collect_sprint_wants(True)))

    def test_issue_619_patrol_lets_go_before_bends_and_looks_toward_them_when_lost(self) -> None:
        def _plan(bearing: float, preview: float) -> LineContour2DPlan:
            return LineContour2DPlan(
                found=True,
                at_dead_end=False,
                bearing_deg=bearing,
                preview_bearing_deg=preview,
                dist_to_line_px=10.0,
                reach_px=400.0,
                rear_px=1200,
                mask_px=12000,
            )

        lost = LineContour2DPlan(found=False, at_dead_end=False, rear_px=1200, mask_px=12000)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        keys: list[str] = []
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda _b: keys.append("down"),
            release_key=lambda _code: keys.append("up"),
            wait=lambda _s, restore=False: None,
        )
        cam: list[int] = []

        def _step(patrol: ilf._ContinuousLinePatrol, plan: LineContour2DPlan) -> str:
            status, _ = patrol.step(
                runtime,
                adapter,
                frame,
                plan,
                now=0.0,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            return status

        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        # A clear straight keeps forward held between frames.
        self.assertEqual(_step(patrol, _plan(2.0, 3.0)), "moved")
        self.assertTrue(patrol.walking)
        # A bend coming up: one pulse, then let go, so the next frame is not taken while overshooting it.
        self.assertEqual(_step(patrol, _plan(6.0, 40.0)), "moved")
        self.assertFalse(patrol.walking)
        # Lost right after that bend: no blind walk off the route, look round toward the bend instead.
        keys.clear()
        self.assertEqual(_step(patrol, lost), "pivoted")
        self.assertNotIn("down", keys)
        self.assertGreater(cam[-1], 0)

        # A brief dropout on a long straight walks on blind for a pulse, then starts looking.
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        _step(patrol, _plan(1.0, 2.0))
        self.assertEqual(_step(patrol, lost), "moved")
        self.assertFalse(patrol.walking)
        self.assertEqual(_step(patrol, lost), "moved")
        self.assertEqual(_step(patrol, lost), "pivoted")
        self.assertFalse(patrol.walking)

    def test_issue_619_turn_in_place_finishes_the_corner_before_walking(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        keys: list[str] = []
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda _b: keys.append("down"),
            release_key=lambda _code: keys.append("up"),
            wait=lambda _s, restore=False: None,
        )
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))

        def _step(bearing: float) -> str:
            plan = LineContour2DPlan(
                found=True,
                at_dead_end=False,
                bearing_deg=bearing,
                preview_bearing_deg=bearing,
                dist_to_line_px=10.0,
                reach_px=500.0,
                rear_px=1200,
                mask_px=12000,
            )
            status, _ = patrol.step(
                runtime,
                adapter,
                frame,
                plan,
                now=0.0,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            return status

        # Bearings of one in-game left corner: it used to walk off at -17 deg, ~70 deg into the turn.
        for bearing in (-82.7, -65.9, -53.0, -35.5, -23.2, -17.3, -11.0):
            self.assertEqual(_step(bearing), "pivoted")
            self.assertLess(cam[-1], 0)
        self.assertNotIn("down", keys)
        # Lined up with the new leg: walk on.
        self.assertEqual(_step(-2.0), "moved")
        self.assertIn("down", keys)

    def _corner_rig(self) -> tuple[Callable[..., str], Callable[..., list[list[int]]]]:
        """`step(patrol, bearing)`, and `turn(patrol, cam, bearing, px_per_deg)` through one corner standing still.

        Both take `now=` (seconds, default 0): steps further apart than `CORNER_PAUSE_S` had a pause between them.
        """
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda _b: None,
            release_key=lambda _code: None,
            wait=lambda _s, restore=False: None,
        )

        def step(patrol: ilf._ContinuousLinePatrol, bearing: float, now: float = 0.0) -> str:
            plan = LineContour2DPlan(
                found=True,
                at_dead_end=False,
                bearing_deg=bearing,
                preview_bearing_deg=bearing,
                dist_to_line_px=10.0,
                reach_px=500.0,
                rear_px=1200,
                mask_px=12000,
            )
            status, _ = patrol.step(
                runtime,
                adapter,
                frame,
                plan,
                now=now,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            return status

        def turn(
            patrol: ilf._ContinuousLinePatrol, cam: list[int], bearing: float, px_per_deg: float, now: float = 0.0
        ) -> list[list[int]]:
            """Camera moves of each turn-in-place step, until it walks on."""
            steps: list[list[int]] = []
            for _ in range(20):
                sent = len(cam)
                if step(patrol, bearing, now) != "pivoted":
                    return steps
                steps.append(cam[sent:])
                bearing -= sum(cam[sent:]) / px_per_deg  # standing still: the bearing moves with the camera only
            self.fail("still turning in place after 20 steps")

        return step, turn

    def test_issue_619_walking_steer_scales_with_the_camera_measured_while_turning_in_place(self) -> None:
        step, turn = self._corner_rig()

        def _patrol(px_per_deg: float | None, corners: int = 1) -> tuple[ilf._ContinuousLinePatrol, list[int]]:
            cam: list[int] = []
            patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
            for _ in range(corners if px_per_deg is not None else 0):
                turn(patrol, cam, -80.0, px_per_deg)
            self.assertEqual(step(patrol, -2.0), "moved")  # on the new leg
            return patrol, cam

        # A camera needing ~20 px per degree (seen in game): one corner measures it, the walk then steers ~2.4x harder.
        patrol, cam = _patrol(19.6)
        self.assertAlmostEqual(patrol.cam_px_per_deg or 0.0, 19.6, delta=0.5)
        self.assertEqual(step(patrol, -12.0), "moved")
        self.assertLessEqual(cam[-1], -70)
        # Before any turn in place: the walking steer is unchanged.
        patrol, cam = _patrol(None)
        self.assertIsNone(patrol.cam_px_per_deg)
        self.assertEqual(step(patrol, -12.0), "moved")
        self.assertEqual(cam[-1], -30)
        # A camera at least as sensitive as the reference: never steer softer than before.
        patrol, cam = _patrol(6.0, corners=3)
        self.assertAlmostEqual(patrol.cam_px_per_deg or 0.0, 6.0, delta=0.3)
        self.assertEqual(step(patrol, -12.0), "moved")
        self.assertEqual(cam[-1], -30)

    def test_issue_619_turn_in_place_covers_most_of_the_corner_at_once_when_the_camera_is_measured(self) -> None:
        step, turn = self._corner_rig()
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        # The first corner of a run measures the camera with the usual small steps.
        first = turn(patrol, cam, -82.0, 19.6)
        self.assertGreaterEqual(len(first), 5)
        self.assertEqual(step(patrol, -2.0), "moved")
        # Later corners: one usual step, then 90% of the rest in one move, then a measured step finishes the turn.
        later = turn(patrol, cam, -82.0, 19.6)
        self.assertEqual(len(later), 3)
        self.assertEqual(later[0], [-300])
        left_after_first = 82.0 - 300 / 19.6
        self.assertAlmostEqual(sum(later[1]), -0.9 * left_after_first * 19.6, delta=3)
        left_after_big = left_after_first - abs(sum(later[1])) / 19.6
        self.assertAlmostEqual(sum(later[2]), -0.9 * left_after_big * 19.6, delta=3)
        # Sent in pieces no larger than the usual steps.
        self.assertGreater(len(later[1]), 1)
        self.assertTrue(all(abs(move) <= 300 for moves in later for move in moves))
        # It sets off within 3 deg of the point ahead on the line, not 5-6 deg short of it.
        set_off = -82.0 - sum(sum(moves) for moves in later) / 19.6
        self.assertLessEqual(abs(set_off), 3.0)

    def test_issue_619_one_misread_frame_only_turns_the_usual_step(self) -> None:
        step, turn = self._corner_rig()
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        turn(patrol, cam, -82.0, 19.6)
        self.assertIsNotNone(patrol.cam_px_per_deg)
        self.assertEqual(step(patrol, -2.0), "moved")
        # Something pale read as a corner on one frame only: the usual step, not the big turn.
        sent = len(cam)
        self.assertEqual(step(patrol, 75.0), "pivoted")
        self.assertEqual(cam[sent:], [300])
        # The line is where it was; turning back to it takes the usual steps too.
        back = turn(patrol, cam, -2.0 - 300 / 19.6, 19.6)
        self.assertTrue(back)
        self.assertTrue(all(len(moves) == 1 and -300 <= moves[0] < 0 for moves in back))

    def test_issue_619_a_pause_mid_turn_is_not_taken_for_the_turn_step_before_it(self) -> None:
        step, turn = self._corner_rig()
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        turn(patrol, cam, -82.0, 19.6)
        self.assertEqual(step(patrol, -2.0), "moved")
        # Fishing (`CORNER_PAUSE_S`) just after the first step of a corner, and the camera has moved meanwhile: the
        # next step is the usual one again, not the big turn that the step before the pause would lead to.
        self.assertEqual(step(patrol, -82.0, now=10.0), "pivoted")
        sent = len(cam)
        self.assertEqual(step(patrol, -70.0, now=20.0), "pivoted")
        self.assertEqual(cam[sent:], [-300])
        sent = len(cam)
        self.assertEqual(step(patrol, -70.0 + 300 / 19.6, now=20.0), "pivoted")
        self.assertLess(sum(cam[sent:]), -300)
        # Fishing again just after that big turn: the bearing then is not the big turn's doing, and the first step
        # after it is not measured either (the character may still be settling). It still ends the turn standing.
        samples = len(patrol._cam_px_per_deg_samples)
        rest = turn(patrol, cam, -30.0, 19.6, now=30.0)
        self.assertTrue(rest)
        self.assertEqual(rest[0], [-300])
        self.assertEqual(len(patrol._cam_px_per_deg_samples), samples + len(rest) - 1)
        self.assertTrue(all(abs(sample - 19.6) < 0.5 for sample in patrol._cam_px_per_deg_samples))

    def test_issue_619_walks_on_to_a_sharp_corner_and_turns_there(self) -> None:
        # Walking along at ~80 px a frame; the corner comes into view between two frames.
        walk = _CornerWalk(375.0)
        for _ in range(20):
            if walk.step() == "pivoted":
                break
        else:
            self.fail("never turned in place")
        # It turns in place at the corner, not 40-70 px short of it, and does not steer toward the next leg first.
        self.assertLessEqual(abs(walk.ahead), 20.0)
        self.assertEqual([moves for *_, moves, _ in walk.steps[:-1]], [0] * (len(walk.steps) - 1))
        self.assertLess(walk.cam[-1], 0)
        # The frame that first showed the corner was taken walking: let go there, then step on from a standstill.
        first = next(i for i, (_, seen, *_) in enumerate(walk.steps) if seen is not None and seen <= 200.0)
        held, _, walked_s, _, status = walk.steps[first]
        self.assertTrue(held)
        self.assertEqual((walked_s, status), (0.0, "moved"))
        self.assertTrue(any(walked_s > 0.0 for _, _, walked_s, *_ in walk.steps[first + 1 : -1]))

    def test_issue_619_walking_on_to_a_corner_gives_way_to_turning_as_before(self) -> None:
        # Held up (something in the way): `CORNER_STALL_TAPS` taps in a row without progress, so it turns from where
        # it stands.
        walk = _CornerWalk(60.0, px_per_s=0.0, glide_px=0.0)
        self.assertEqual([walk.step(), walk.step()], ["moved", "moved"])
        self.assertEqual(walk.cam, [])
        self.assertTrue(walk.patrol.walk_seconds > 0.0 and not walk.held)
        self.assertEqual(walk.step(), "pivoted")
        self.assertLess(walk.cam[-1], 0)
        # Held up just after a pause (`CORNER_PAUSE_S`): the first tap after it does not count, the next ones do.
        walk = _CornerWalk(60.0, px_per_s=0.0, glide_px=0.0)
        self.assertEqual(walk.step(), "moved")
        walk.pause(10.0)
        self.assertEqual([walk.step() for _ in range(4)], ["moved", "moved", "moved", "pivoted"])
        # Barely moving (a little more than `CORNER_MIN_PROGRESS_PX` a tap): after a few taps it goes back to the
        # usual steering.
        walk = _CornerWalk(150.0, px_per_s=40.0, glide_px=0.0)
        for _ in range(ilf.CORNER_MAX_STEPS):
            self.assertEqual(walk.step(), "moved")
        self.assertEqual(walk.cam, [])
        walk.step()
        self.assertLess(walk.cam[-1], 0)

    def _walk_to_the_turn(self, walk: _CornerWalk) -> None:
        for _ in range(ilf.CORNER_MAX_STEPS + 1):
            if walk.step() == "pivoted":
                return
        self.fail("never turned in place")

    def test_issue_619_a_single_tap_without_progress_is_tapped_on_from_the_new_reading(self) -> None:
        # One frame read the next leg tilted and the corner ~50 px nearer than it was: the short tap read from it got
        # no nearer by the next frame, and it turned 49 px short of the corner.
        misread = _CornerWalk(110.0)
        misread.misread_next = -60.0
        self._walk_to_the_turn(misread)
        # The character did not take a tap, twice but not in a row.
        lost = _CornerWalk(190.0)
        for share in (1.0, 0.0, 1.0):
            lost.lose_next_tap = share
            self.assertEqual(lost.step(), "moved")
        self._walk_to_the_turn(lost)
        for walk in (misread, lost):
            # Tapped on to the corner, not steering toward the next leg first.
            self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)
            self.assertEqual([moves for *_, moves, _ in walk.steps[:-1]], [0] * (len(walk.steps) - 1))

    def test_issue_619_a_look_ahead_point_pulled_off_the_line_does_not_move_the_corner(self) -> None:
        # Pale ground beside the line pulled the far point ~15 px off it in one frame: the next leg read tilted and
        # the corner ~28 px off. Read farther, one more tap from 12-38 px went up to 48 px past it; read nearer, it
        # turned up to 55 px short.
        past = _CornerWalk(120.0)
        self.assertEqual(past.step(), "moved")
        past.drop_far_next = 15.0
        short = _CornerWalk(150.0)
        self.assertEqual(short.step(), "moved")
        short.drop_far_next = -15.0
        for walk in (past, short):
            self._walk_to_the_turn(walk)
            self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)
            self.assertEqual([moves for *_, moves, _ in walk.steps[:-1]], [0] * (len(walk.steps) - 1))
        # Nor does that frame make the tap before it look slow.
        self.assertGreaterEqual(past.patrol._corner_tap_px_per_s, ilf.CORNER_TAP_PX_PER_S)

    def test_issue_619_a_next_leg_tilted_in_every_frame_is_still_walked_to(self) -> None:
        # A corner some way off a right angle reads tilted frame after frame: that tilt is the leg's.
        for slope in (-0.3, 0.3):
            with self.subTest(slope=slope):
                walk = _CornerWalk(150.0, leg_slope=slope)
                self._walk_to_the_turn(walk)
                self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)
                self.assertEqual([moves for *_, moves, _ in walk.steps[:-1]], [0] * (len(walk.steps) - 1))
        # Fishing may turn the camera: the slope read before a pause says nothing about the frames after it.
        for start, slope in ((190.0, 0.3), (200.0, -0.3)):
            with self.subTest(start=start, slope_after_pause=slope):
                walk = _CornerWalk(start, px_per_s=120.0)
                self.assertEqual([walk.step() for _ in range(3)], ["moved"] * 3)
                walk.pause(10.0)
                walk.leg_slope = slope
                self._walk_to_the_turn(walk)
                self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)

    def test_issue_619_a_long_way_to_the_corner_is_walked_in_short_taps(self) -> None:
        # ~100 px short with the speed learned low (from a tap lost after reeling in): one long tap walked 35-55 px
        # past the corner. Taps of at most `CORNER_TAP_MAX_S` measure the rest again on the way.
        for ahead in (90.0, 104.0, 130.0, 150.0):
            with self.subTest(ahead=ahead):
                walk = _CornerWalk(ahead)
                walk.patrol._corner_tap_px_per_s = 216.0
                self._walk_to_the_turn(walk)
                self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)
                self.assertTrue(all(walked_s <= ilf.CORNER_TAP_MAX_S for _, _, walked_s, *_ in walk.steps))

    def test_issue_619_turns_where_it_stands_rather_than_tap_on_past_the_corner(self) -> None:
        # The shortest tap goes ~40-55 px with its glide: from 17-23 px one more ended 23-33 px past the corner.
        for ahead in (18.0, 22.0, 25.0):
            with self.subTest(ahead=ahead):
                walk = _CornerWalk(ahead)
                self.assertEqual(walk.step(), "pivoted")
                self.assertEqual((walk.patrol.walk_seconds, walk.ahead), (0.0, ahead))
        # A little farther, one short tap still gets closer.
        walk = _CornerWalk(40.0)
        self.assertEqual([walk.step(), walk.step()], ["moved", "pivoted"])
        self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)

    def test_issue_619_a_tap_lost_after_reeling_in_neither_ends_the_walk_nor_slows_the_next(self) -> None:
        # Just after a cast the character may not take the first tap, in whole or in part. Taken as held up, it
        # turned 22-32 px short of the corner; taken as a slow walk, the next tap went 22 px past it.
        for lost in (1.0, 0.6):
            with self.subTest(lost=lost):
                walk = _CornerWalk(150.0)
                self.assertEqual(walk.step(), "moved")
                walk.pause(10.0)
                walk.lose_next_tap = lost
                self._walk_to_the_turn(walk)
                self.assertLessEqual(abs(walk.ahead), ilf.CORNER_ARRIVED_PX)
                self.assertGreaterEqual(walk.patrol._corner_tap_px_per_s, ilf.CORNER_TAP_PX_PER_S)

    def _make_bidirectional_corner_walk(
        self,
        ahead: float,
        *,
        px_per_s: float = 300.0,
        glide_px: float = 12.0,
        min_forward_step_px: float = 0.0,
        back_px_per_s: float = 300.0,
        back_turn_s: float = ilf.CORNER_BACK_TURN_S,
        back_fixed_px: float | None = None,
        lag_px: float = 45.0,
        patrol: ilf._ContinuousLinePatrol | None = None,
    ) -> SimpleNamespace:
        """Bidirectional corner-approach harness tracking `forward` (`W`) and `backward` (`S`) taps."""
        state: dict[str, Any] = {
            "ahead": float(ahead),
            "held_key": None,
            "moved_held": False,
            "facing_back": False,
            "t": 0.0,
            "cam": [],
            "key_holds": [],
            "moved_px": [],
            "logs": [],
            "override_plan": None,
        }
        code_to_name = {0x57: "forward", 0x53: "backward", 0x41: "left", 0x44: "right"}
        name_to_code = {v: k for k, v in code_to_name.items()}

        def _down(binding: object) -> None:
            name = code_to_name.get(int(getattr(binding, "code", 0)), "forward")
            if state["held_key"] != name:
                state["moved_held"] = False
            state["held_key"] = name

        def _up(code: int) -> None:
            name = code_to_name.get(int(code), "forward")
            if state["held_key"] == name:
                if state["moved_held"] and name == "forward" and min_forward_step_px <= 0.0:
                    state["ahead"] -= glide_px
                state["held_key"] = None

        def _wait(seconds: float, restore: bool = False) -> None:
            del restore
            key = state["held_key"]
            if key is None:
                return
            dur = float(seconds)
            state["key_holds"].append((key, dur))
            if key == "forward":
                state["facing_back"] = False
                if min_forward_step_px > 0.0:
                    moved = max(min_forward_step_px, px_per_s * dur + glide_px)
                else:
                    moved = px_per_s * dur
                state["ahead"] -= moved
                state["moved_held"] = state["moved_held"] or moved > 0.0
            elif key == "backward":
                if back_fixed_px is not None:
                    moved = float(back_fixed_px)
                else:
                    eff_s = max(0.0, dur - (0.0 if state["facing_back"] else back_turn_s))
                    moved = back_px_per_s * eff_s
                state["facing_back"] = True
                state["ahead"] += moved
                state["moved_held"] = state["moved_held"] or moved > 0.0

        runtime = SimpleNamespace(
            stopped=False,
            controller=None,
            log=lambda msg, **_kw: state["logs"].append(str(msg)),
            sleep=lambda *_a, **_kw: None,
        )
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(
                get=lambda name: SimpleNamespace(kind="key", code=name_to_code.get(str(name), 0x57))
            ),
            check=lambda: None,
            foreground=lambda: True,
            _down=_down,
            release_key=_up,
            wait=_wait,
        )
        ctrl = (
            ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: state["cam"].append(int(dx)))
            if patrol is None
            else patrol
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _step(plan: LineContour2DPlan | None = None, *, dt: float = 0.33) -> str:
            cur_plan = plan if plan is not None else state["override_plan"]
            if cur_plan is None:
                cur_plan = _corner_plan(state["ahead"])
            if state["held_key"] == "forward":
                state["ahead"] -= lag_px
                state["moved_held"] = True
            status, moved_px = ctrl.step(
                runtime,
                adapter,
                frame,
                cur_plan,
                now=state["t"],
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            state["moved_px"].append(float(moved_px))
            state["t"] += float(dt)
            return status

        return SimpleNamespace(
            state=state,
            patrol=ctrl,
            runtime=runtime,
            adapter=adapter,
            step=_step,
            pause=lambda s: state.__setitem__("t", state["t"] + float(s)),
        )

    def test_issue_1482_corner_danger_zone_26_to_50px_prevents_overshoot_and_recovers(self) -> None:
        # 1. Nominal physics across the entire 26..50 px danger zone: glide-compensated short taps stay
        #    within the white-line vertex window instead of shooting onto outer grass and blindly turning.
        for start_ahead in (26.0, 30.0, 35.0, 40.0, 45.0, 50.0):
            with self.subTest(nominal_ahead=start_ahead):
                walk = self._make_bidirectional_corner_walk(start_ahead)
                statuses = [walk.step() for _ in range(4)]
                self.assertIn("pivoted", statuses)
                self.assertGreaterEqual(walk.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
                self.assertLessEqual(walk.state["ahead"], ilf.CORNER_ARRIVED_PX)
                self.assertEqual([k for k, _ in walk.state["key_holds"] if k == "backward"], [])

        # 2. Heavy-step #1482 physics where any standing W tap moves 52 px:
        #    Corner #1 from 28 px overshoots to -24 px, MUST recover backward before pivoting, and learns
        #    the real minimum tap floor (`_corner_min_tap_px`).
        cam_shared: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam_shared.append(int(dx)))
        walk1 = self._make_bidirectional_corner_walk(28.0, min_forward_step_px=52.0, patrol=patrol)
        self.assertEqual(walk1.step(), "moved")
        self.assertAlmostEqual(walk1.state["ahead"], -24.0, delta=0.1)
        # Next tick MUST NOT pivot at -24 px; it takes a bounded backward tap first.
        self.assertEqual(walk1.step(), "moved")
        self.assertEqual(cam_shared, [])
        self.assertEqual([k for k, _ in walk1.state["key_holds"]], ["forward", "backward"])
        self.assertGreaterEqual(walk1.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
        self.assertTrue(patrol._bank_rejoin)
        self.assertEqual(walk1.step(), "pivoted")
        self.assertTrue(patrol.at_corner)
        self.assertEqual(len(cam_shared), 1)
        assert patrol._corner_min_tap_px is not None
        self.assertAlmostEqual(patrol._corner_min_tap_px, 52.0, delta=0.5)

        #    Corner #2 on the same session (after leaving the first pivot): knowing min tap is ~52 px,
        #    ahead in 28..32 px refuses to issue an overshooting forward tap and turns cleanly on-line.
        patrol.pivoting = False
        patrol._reset_corner_approach()
        for next_ahead in (28.0, 32.0):
            with self.subTest(learned_ahead=next_ahead):
                cam_shared.clear()
                walk2 = self._make_bidirectional_corner_walk(next_ahead, min_forward_step_px=52.0, patrol=patrol)
                self.assertEqual(walk2.step(), "pivoted")
                self.assertEqual(walk2.state["key_holds"], [])
                self.assertAlmostEqual(walk2.state["ahead"], next_ahead, delta=1e-6)
                self.assertEqual(len(cam_shared), 1)
                patrol.pivoting = False
                patrol._reset_corner_approach()

        # 3. Still holding W when entering `ahead <= CORNER_ARRIVED_PX`: stops walking to settle first
        #    instead of blindly pivoting while gliding past the corner, then backs up once settled.
        walk3 = self._make_bidirectional_corner_walk(20.0, lag_px=45.0, glide_px=12.0)
        walk3.patrol.start_walk(walk3.adapter)
        self.assertEqual(walk3.step(), "moved")
        self.assertEqual(walk3.state["cam"], [])
        self.assertFalse(walk3.patrol.walking)
        self.assertAlmostEqual(walk3.state["ahead"], -37.0, delta=0.1)
        self.assertEqual(walk3.step(), "moved")
        self.assertEqual([k for k, _ in walk3.state["key_holds"]], ["backward"])
        self.assertGreaterEqual(walk3.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
        self.assertEqual(walk3.step(), "pivoted")

    def test_issue_1482_overshot_corner_reverse_recovery_is_bounded_and_never_oscillates(self) -> None:
        # 1. Already overshot past the corner (`ahead = -30 px`): backs up toward the vertex before turning.
        walk = self._make_bidirectional_corner_walk(-30.0)
        self.assertEqual(walk.step(), "moved")
        self.assertEqual(walk.state["cam"], [])
        self.assertEqual([k for k, _ in walk.state["key_holds"]], ["backward"])
        self.assertGreaterEqual(walk.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
        self.assertTrue(walk.patrol._bank_rejoin)
        self.assertEqual(walk.step(), "pivoted")
        self.assertEqual(len(walk.state["cam"]), 1)

        # 2. Anti-oscillation: if the backward tap pulls back to `+30 px` (> `CORNER_ARRIVED_PX`),
        #    the next tick MUST pivot immediately instead of issuing another forward tap.
        anti_osc = self._make_bidirectional_corner_walk(-28.0, back_fixed_px=58.0)
        self.assertEqual(anti_osc.step(), "moved")
        self.assertAlmostEqual(anti_osc.state["ahead"], 30.0, delta=0.1)
        self.assertEqual(anti_osc.step(), "pivoted")
        self.assertEqual([k for k, _ in anti_osc.state["key_holds"]], ["backward"])
        self.assertEqual(len(anti_osc.state["cam"]), 1)

        # 3. Hard cap when blocked behind: executes at most `CORNER_MAX_BACK_STEPS` backward taps,
        #    then pivots and flags `_bank_rejoin` so lateral trim recovers on the new leg.
        blocked = self._make_bidirectional_corner_walk(-35.0, back_px_per_s=0.0)
        statuses = [blocked.step() for _ in range(ilf.CORNER_MAX_BACK_STEPS + 1)]
        self.assertEqual(statuses, ["moved"] * ilf.CORNER_MAX_BACK_STEPS + ["pivoted"])
        self.assertEqual(
            [k for k, _ in blocked.state["key_holds"]],
            ["backward"] * ilf.CORNER_MAX_BACK_STEPS,
        )
        self.assertTrue(blocked.patrol._bank_rejoin)
        self.assertEqual(len(blocked.state["cam"]), 1)

        # 4. Deep overshoot into synthetic ±92° side-arm plan right after a corner tap: backs up until
        #    the corner leg returns above `rear_y`, or stops cleanly after `CORNER_MAX_BACK_STEPS`.
        side_arm = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=-92.0,
            preview_bearing_deg=-92.0,
            seed_xy=(545.0, 474.0),
            target_xy=(460.0, 462.0),
            preview_xy=(460.0, 462.0),
            dist_to_line_px=95.0,
            reach_px=180.0,
        )
        deep = self._make_bidirectional_corner_walk(28.0, min_forward_step_px=70.0)
        self.assertEqual(deep.step(), "moved")  # forward tap overshoots to -42 px
        self.assertEqual(deep.step(side_arm), "moved")  # synthetic -92° side-arm triggers backward recovery
        self.assertEqual([k for k, _ in deep.state["key_holds"]], ["forward", "backward"])
        self.assertEqual(deep.step(_corner_plan(-5.0)), "pivoted")  # back on corner leg -> turns cleanly

        #    If the synthetic side-arm persists (blocked behind), reverse budget still caps strictly.
        deep_blocked = self._make_bidirectional_corner_walk(28.0, min_forward_step_px=70.0, back_px_per_s=0.0)
        self.assertEqual(deep_blocked.step(), "moved")
        side_statuses = [deep_blocked.step(side_arm) for _ in range(ilf.CORNER_MAX_BACK_STEPS + 1)]
        self.assertEqual(side_statuses, ["moved"] * ilf.CORNER_MAX_BACK_STEPS + ["pivoted"])
        self.assertEqual(
            [k for k, _ in deep_blocked.state["key_holds"]],
            ["forward"] + ["backward"] * ilf.CORNER_MAX_BACK_STEPS,
        )

    def test_issue_1057_post_pause_corner_recovery_bank_rejoin_and_terrace_jump_interop(self) -> None:
        # 1. Pausing to fish near a 90° corner leaves stale pre-pause skip/step/stall counters and
        #    can drop the character past the corner (`ahead = -26 px`): post-pause clears stale state,
        #    backs up onto the vertex, and turns cleanly.
        walk = self._make_bidirectional_corner_walk(80.0)
        self.assertEqual(walk.step(), "moved")
        walk.patrol._corner_skip = True
        walk.patrol._corner_steps = ilf.CORNER_MAX_STEPS
        walk.patrol._corner_stalls = 1
        walk.pause(15.0)
        walk.state["ahead"] = -26.0
        self.assertEqual(walk.step(), "moved")
        self.assertTrue(walk.patrol._after_pause)
        self.assertEqual(walk.state["key_holds"][-1][0], "backward")
        self.assertGreaterEqual(walk.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
        self.assertEqual(walk.step(), "pivoted")
        self.assertEqual(len(walk.state["cam"]), 1)

        # 2. Post-pause landing in the 26..50 px danger zone approaches cleanly without overshooting.
        walk_mid = self._make_bidirectional_corner_walk(90.0)
        self.assertEqual(walk_mid.step(), "moved")
        walk_mid.pause(15.0)
        walk_mid.state["ahead"] = 30.0
        self.assertEqual(walk_mid.step(), "moved")
        self.assertGreaterEqual(walk_mid.state["ahead"], -ilf.CORNER_OVERSHOOT_BACK_PX)
        self.assertEqual(walk_mid.step(), "pivoted")

        # 3. Returning from shore fishing right at a 90° corner arms `_bank_rejoin` so lateral trim
        #    pulls the character back onto the white line after the turn instead of holding bank slack.
        world = _VirtualTileWorld({}, start_xy=(1.0, -2.0), axe_equipped=True, route_style="line")
        patrol = ilf._ContinuousLinePatrol()
        corner_obs = _corner_plan(10.0)
        approach = ilf._ShoreApproachResult(None, world.capture(), ("right",), 1, -90.0, 0.0, True)
        plans = iter((corner_obs, replace(corner_obs, dist_to_line_px=20.0)))
        patrol.resume_from_shore(world, world, approach, lambda _: next(plans), [])
        self.assertTrue(patrol._bank_rejoin)

        # 4. #1630 terrace-jump interop: jump is suppressed during corner backward recovery, and
        #    re-enabled once dead-end / lost-line resets corner state after the turn.
        jump_world = _jump_world()
        j_patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda *_args: True)
        j_patrol.jump = ilf._PatrolJump(jump_world)
        j_frame = jump_world.capture()
        status, _ = j_patrol.step(
            jump_world, jump_world, j_frame, _corner_plan(-28.0), now=0.0,
            align_camera=True, loop_at_end=True, has_fish_candidate=False,
            enable_sprint=False, jump_prompt=True,
        )
        self.assertEqual(status, "moved")
        self.assertEqual(j_patrol._corner_back_steps, 1)
        self.assertFalse(j_patrol._can_jump_on_route(LineContour2DPlan(found=True, at_dead_end=False, reach_px=350.0)))
        status_dead, _ = j_patrol.step(
            jump_world, jump_world, j_frame, LineContour2DPlan(found=False, at_dead_end=True), now=0.2,
            align_camera=True, loop_at_end=True, has_fish_candidate=False,
            enable_sprint=False, jump_prompt=True,
        )
        self.assertEqual(status_dead, "pivoted")
        self.assertEqual(j_patrol._corner_back_steps, 0)
        status_jump, _ = j_patrol.step(
            jump_world, jump_world, j_frame, LineContour2DPlan(found=False, at_dead_end=True), now=0.4,
            align_camera=True, loop_at_end=True, has_fish_candidate=False,
            enable_sprint=False, jump_prompt=True,
        )
        self.assertEqual(status_jump, "jumped")

    def test_issue_1482_closed_loop_rectangle_with_glide_traverses_corners_cleanly(self) -> None:
        # Closed 6x6 white-line rectangle with realistic forward release glide (~21 px) and reverse turn dead-time:
        # patrol must round all 90° corners without overshooting onto outer grass or losing the white line.
        cells: dict[tuple[int, int], str] = {}
        for y in range(0, -7, -1):
            cells[(0, y)] = "path"
            cells[(6, y)] = "path"
        for x in range(0, 7):
            cells[(x, 0)] = "path"
            cells[(x, -6)] = "path"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -1.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            forward_glide_cells=0.28,
            # `_VirtualTileWorld` scales `turn_dead_s` by 2x on 180 deg reversals (2 * 0.0675 = 0.135 s).
            turn_dead_s=ilf.CORNER_BACK_TURN_S * 0.5,
            route_style="line",
        )
        max_off_rect = 0.0
        visited_sides: set[str] = set()

        def _track(_frame: np.ndarray) -> list[FishShadow]:
            nonlocal max_off_rect
            dist_to_rect = min(
                abs(world.wx - 0.0) if -6.5 <= world.wy <= 0.5 else 9.0,
                abs(world.wx - 6.0) if -6.5 <= world.wy <= 0.5 else 9.0,
                abs(world.wy - 0.0) if -0.5 <= world.wx <= 6.5 else 9.0,
                abs(world.wy + 6.0) if -0.5 <= world.wx <= 6.5 else 9.0,
            )
            max_off_rect = max(max_off_rect, dist_to_rect)
            if world.wy <= -5.5 and 1.5 <= world.wx <= 4.5:
                visited_sides.add("top")
            elif world.wx >= 5.5 and -4.5 <= world.wy <= -1.5:
                visited_sides.add("right")
            elif world.wy >= -0.5 and 1.5 <= world.wx <= 4.5:
                visited_sides.add("bottom")
            elif world.wx <= 0.5 and -4.5 <= world.wy <= -1.5:
                visited_sides.add("left")
            return []

        res = _run_world(
            world,
            params={"route_end_mode": "turnaround", "max_grid_steps": 130, "no_catch_stop_minutes": 0},
            fish_detector_fn=_track,
            aim_side_effect=None,
        )
        self.assertTrue(res.succeeded, res)
        self.assertEqual(res.stop_reason, "max_steps_reached")
        self.assertEqual(visited_sides, {"left", "top", "right", "bottom"})
        self.assertLessEqual(max_off_rect, 0.55)

    def test_issue_1482_review_guards_min_tap_self_heal_slow_ticks_side_arm_and_cleanup(self) -> None:
        # (a) Blocker 1: noisy 0.08 s tap is clamped to `CORNER_MIN_TAP_MAX_PX`, synthetic `overshot_side_arm`
        #     does NOT poison `_corner_min_tap_px`, and a longer tap with smaller `moved` self-heals downward.
        patrol = ilf._ContinuousLinePatrol()
        patrol._learn_corner_tap(160.0, ilf.CORNER_TAP_MIN_S)
        assert patrol._corner_min_tap_px is not None
        self.assertAlmostEqual(patrol._corner_min_tap_px, ilf.CORNER_MIN_TAP_MAX_PX, delta=1e-6)
        patrol._learn_corner_tap(40.0, 0.14)
        self.assertAlmostEqual(patrol._corner_min_tap_px, 0.5 * (ilf.CORNER_MIN_TAP_MAX_PX + 40.0), delta=1e-6)

        side_arm_behind = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=-92.0,
            preview_bearing_deg=-92.0,
            seed_xy=(545.0, 474.0),
            target_xy=(460.0, 462.0),
            preview_xy=(460.0, 462.0),
            dist_to_line_px=95.0,
            reach_px=180.0,
        )
        deep = self._make_bidirectional_corner_walk(28.0, min_forward_step_px=70.0)
        self.assertEqual(deep.step(), "moved")
        self.assertEqual(deep.step(side_arm_behind), "moved")
        self.assertIsNone(deep.patrol._corner_min_tap_px)

        # (b) Blocker 2: slow ticks (> CORNER_PAUSE_S wall spacing, both within step-cost margin and
        #     consecutive extreme slow ticks) still enforce `CORNER_MAX_BACK_STEPS` and anti-oscillation.
        slow_blocked = self._make_bidirectional_corner_walk(-35.0, back_px_per_s=0.0)
        slow_statuses = [slow_blocked.step(dt=1.10) for _ in range(ilf.CORNER_MAX_BACK_STEPS + 1)]
        self.assertEqual(slow_statuses, ["moved"] * ilf.CORNER_MAX_BACK_STEPS + ["pivoted"])
        self.assertFalse(slow_blocked.patrol._after_pause)

        extreme_slow_blocked = self._make_bidirectional_corner_walk(-35.0, back_px_per_s=0.0)
        ext_statuses = [extreme_slow_blocked.step(dt=1.80) for _ in range(ilf.CORNER_MAX_BACK_STEPS + 3)]
        self.assertIn("pivoted", ext_statuses)
        self.assertLessEqual(
            sum(1 for k, _ in extreme_slow_blocked.state["key_holds"] if k == "backward"),
            ilf.CORNER_MAX_BACK_STEPS + 1,
        )

        extreme_anti_osc = self._make_bidirectional_corner_walk(-28.0, min_forward_step_px=58.0, back_fixed_px=58.0)
        osc_statuses = [extreme_anti_osc.step(dt=1.80) for _ in range(6)]
        self.assertIn("pivoted", osc_statuses)
        first_pivot = osc_statuses.index("pivoted")
        self.assertLessEqual(first_pivot, 3)

        # (c) Blocker 3: stale pre-pause `_corner_last_tap` does NOT trigger `overshot_side_arm`,
        #     `resume_from_shore` clears `_corner_last_tap`, and a synthetic ±95° ribbon AHEAD of the
        #     player (`target_xy[1] < PLAYER_TILE_CENTER_XY[1]`) never triggers backward `S`.
        stale_side = self._make_bidirectional_corner_walk(80.0)
        self.assertEqual(stale_side.step(), "moved")
        stale_side.pause(15.0)
        self.assertEqual(stale_side.step(side_arm_behind), "pivoted")
        self.assertEqual([k for k, _ in stale_side.state["key_holds"] if k == "backward"], [])

        ahead_reacquire = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=95.0,
            preview_bearing_deg=95.0,
            seed_xy=(760.0, 320.0),
            target_xy=(820.0, 320.0),
            preview_xy=(820.0, 320.0),
            dist_to_line_px=150.0,
            reach_px=180.0,
        )
        ahead_walk = self._make_bidirectional_corner_walk(40.0)
        self.assertEqual(ahead_walk.step(), "moved")
        self.assertEqual(ahead_walk.step(ahead_reacquire), "pivoted")
        self.assertEqual([k for k, _ in ahead_walk.state["key_holds"] if k == "backward"], [])

        world = _VirtualTileWorld({}, start_xy=(1.0, -2.0), axe_equipped=True, route_style="line")
        shore_patrol = ilf._ContinuousLinePatrol()
        shore_patrol._corner_last_tap = (40.0, 0.12, 1.0, False)
        corner_obs = _corner_plan(10.0)
        approach = ilf._ShoreApproachResult(None, world.capture(), ("right",), 1, -90.0, 0.0, True)
        plans = iter((corner_obs, replace(corner_obs, dist_to_line_px=20.0)))
        shore_patrol.resume_from_shore(world, world, approach, lambda _: next(plans), [])
        self.assertIsNone(shore_patrol._corner_last_tap)

        # (d) Blocker 4 + signed `moved_px`: `_corner_back_steps` clears on `ahead > CORNER_MAX_AHEAD_PX`
        #     and on non-pivot forward-walk exit; reversing returns negative `moved_px` shifting skip zones up.
        back_walk = self._make_bidirectional_corner_walk(-30.0)
        self.assertEqual(back_walk.step(), "moved")
        self.assertEqual(back_walk.patrol._corner_back_steps, 1)
        rev_px = back_walk.state["moved_px"][-1]
        self.assertLess(rev_px, 0.0)
        shifted = ilf.shift_skip_zones([(640.0, 300.0, 100.0)], shift_dy=rev_px, now=1.0)
        self.assertEqual(len(shifted), 1)
        self.assertLess(shifted[0][1], 300.0)

        far_corner = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=-42.0,
            preview_bearing_deg=-52.0,
            target_xy=(460.0, float(OY) - 215.0),
            preview_xy=(360.0, float(OY) - 215.0),
            dist_to_line_px=12.0,
            reach_px=400.0,
        )
        self.assertEqual(back_walk.step(far_corner), "moved")
        self.assertEqual(back_walk.patrol._corner_back_steps, 0)

        back_walk2 = self._make_bidirectional_corner_walk(-30.0)
        self.assertEqual(back_walk2.step(), "moved")
        self.assertEqual(back_walk2.patrol._corner_back_steps, 1)
        # Non-pivot exit: `_approach_corner` sets `at_corner=True` while keeping `_corner_back_steps=1`,
        # then `bearing_deg=2.0 <= PIVOT_EXIT_DEG` exits directly into normal walking and must clear it.
        corner_aligned = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=2.0,
            preview_bearing_deg=2.0,
            target_xy=(460.0, float(OY)),
            preview_xy=(360.0, float(OY)),
            dist_to_line_px=4.0,
            reach_px=350.0,
        )
        self.assertEqual(back_walk2.step(corner_aligned), "moved")
        self.assertEqual(back_walk2.patrol._corner_back_steps, 0)
        self.assertFalse(back_walk2.patrol.at_corner)
        self.assertIsNone(back_walk2.patrol._corner_turn_deg)
        straight_small = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=2.0,
            preview_bearing_deg=2.0,
            target_xy=(float(OX), float(OY) - 185.0),
            preview_xy=(float(OX), float(OY) - 285.0),
            dist_to_line_px=4.0,
            reach_px=350.0,
        )
        self.assertTrue(back_walk2.patrol._can_jump_on_route(straight_small))


class _PopupVisionStub:
    """Configurable HUD vision stub supporting opaque and blurred-rod-occluded modal frames."""

    bite_ready = True
    tool_tab_ready = True
    rod_action_ready = True

    def __init__(
        self,
        *,
        idle_frames: set[int] | None = None,
        blurred_frames: set[int] | None = None,
    ) -> None:
        self._idle_ids: set[int] = set() if idle_frames is None else set(idle_frames)
        self._blurred_ids: set[int] = set() if blurred_frames is None else set(blurred_frames)

    def is_tool_visible(self, frame, _runtime=None, **_kw) -> bool:
        fid = id(frame)
        return fid in self._idle_ids or fid in self._blurred_ids

    def is_fishing_rod_equipped(self, frame, _runtime=None) -> bool:
        return id(frame) in self._idle_ids

    def is_fishing_rod_active(self, _frame, _runtime=None) -> bool:
        return False


class _PopupReplayRuntime:
    """Minimal replay runtime driving real `dismiss_fishing_blocking_popup` & `recover_unknown_fishing_overlay`."""

    stopped = False
    capture_vertical_scale = 1.0
    controller = None

    def __init__(self, frame_fn, ocr_fn, on_click=None) -> None:
        self.popup_cooldowns = PopupCooldowns()
        self._frame_fn = frame_fn
        self._ocr_fn = ocr_fn
        self._on_click = on_click
        self.clicks: list[tuple[int, int, bool]] = []
        self.keys: list[object] = []
        self.logs: list[str] = []
        self.diagnostics: list[tuple[str, str]] = []
        self.sleeps: list[float] = []

    def capture(self):
        return self._frame_fn()

    def ocr(self, *, roi, frame):
        return self._ocr_fn(roi=roi, frame=frame)

    def find_text(self, *_a, **_kw):
        return None

    def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
        del post_delay
        self.clicks.append((int(x), int(y), bool(hold_alt)))
        if self._on_click is not None:
            self._on_click(int(x), int(y), bool(hold_alt))
        return True

    def press_key(self, key, *, post_delay: float = 0.0) -> None:
        del post_delay
        self.keys.append(key)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def log(self, message: str, **_kwargs) -> None:
        self.logs.append(message)

    def diagnostic(self, event: str, detail: str = "") -> None:
        self.diagnostics.append((event, detail))


class _PopupAdapterStub:
    def __init__(self) -> None:
        self.bindings = SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57))
        self.released = 0

    def foreground(self) -> bool:
        return True

    def check(self) -> None:
        return None

    def _down(self, _b) -> None:
        return None

    def _up(self, _b) -> None:
        self.released += 1

    def release_key(self, _code: int) -> None:
        self.released += 1

    def release_mouse(self, _code: int) -> None:
        self.released += 1

    def wait(self, _s: float, restore: bool = False) -> None:
        del restore

    def release(self) -> None:
        self.released += 1


class InlandLakeBlockingPopupTests(unittest.TestCase):
    def test_patrol_jump_waits_for_idle_hud_before_allowing_retraction(self) -> None:
        # During a ledge jump the Tab badge can vanish and the rod can match its cast slot.
        hidden = np.zeros((720, 1280, 3), dtype=np.uint8)
        idle = hidden.copy()
        runtime = _PopupReplayRuntime(lambda: hidden, lambda **_kw: [])
        adapter = _PopupAdapterStub()
        vision = _PopupVisionStub(idle_frames={id(idle)})
        patrol = self._make_patrol([])
        patrol.walking = False
        patrol.jump = ilf._PatrolJump(runtime)
        patrol.jump.throttle.last_jump_at = 0.0
        patrol.jump.recovering = True
        state = ilf._PatrolPopupState()

        def guard(frame):
            return ilf._guard_patrol_frame(
                runtime, adapter, patrol, frame, f_vision=vision, fd_vision=_DummyFoodVision(),
                detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(),
                counters=ilf._SessionCounters(), skip_zones=[], auto_eat=False, popup_state=state,
            )[0]

        with (
            patch.object(ilf.task_time, "monotonic") as clock,
            patch.object(vision, "is_fishing_rod_active", return_value=True),
            patch.object(ilf, "has_fishing_blocking_popup_cue", return_value=False) as popup,
            patch.object(ilf, "dismiss_fishing_blocking_popup", return_value=(False, hidden)),
            patch("obsyc.agent.action.inland.overlays.retract_cast_and_wait") as retract,
        ):
            for elapsed in (0.45, 1.5, 1.7):
                clock.return_value = elapsed
                self.assertEqual(guard(hidden), "continue")
                retract.assert_not_called()
            popup.return_value = True
            self.assertEqual(guard(hidden), "continue")
            retract.assert_not_called()
            popup.return_value = False
            for elapsed in (1.9, 2.1):
                clock.return_value = elapsed
                self.assertEqual(guard(idle), "ok")
                self.assertTrue(patrol.wait_for_landing(runtime, idle, elapsed))
            self.assertFalse(patrol.jump.recovering)
            self.assertEqual(guard(hidden), "continue")
            retract.assert_called_once()

            # A second jump with a persistently missing HUD must reach bounded overlay recovery.
            patrol.jump.throttle.last_jump_at = 3.0
            patrol.jump.recovering = True
            clock.return_value = 6.0
            with patch("obsyc.agent.action.inland.overlays.recover_unknown_fishing_overlay",
                       side_effect=lambda _rt, img, *, is_blocked: not is_blocked(img)):
                for _ in range(11):
                    self.assertEqual(guard(hidden), "continue")
                self.assertEqual(guard(hidden), "overlay_blocked")
            retract.assert_called_once()

    def _make_patrol(self, pitch_calls: list[int]) -> ilf._ContinuousLinePatrol:
        patrol = ilf._ContinuousLinePatrol(
            plan_fn=lambda _img: LineContour2DPlan(
                found=True,
                at_dead_end=False,
                bearing_deg=0.0,
                preview_bearing_deg=0.0,
                dist_to_line_px=0.0,
                reach_px=300.0,
                rear_px=800,
                mask_px=8000,
            ),
            camera_move_fn=lambda *_a, **_kw: True,
        )
        patrol.walking = True
        patrol.missing_ticks = 5

        def _fake_restore(_rt, _ad) -> None:
            pitch_calls.append(1)

        patrol.restore_pitch_quick = _fake_restore  # type: ignore[method-assign]
        patrol.sync_sprint = lambda *_a, **_kw: False  # type: ignore[method-assign]
        return patrol

    def test_line_loss_retries_only_after_confirmed_popup_clearance(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(stopped=False, capture=lambda: frame, ocr=lambda **_: [])
        for cue, cleared, remains, expected in (
            (False, True, False, False), (True, False, False, False),
            (True, True, True, False), (True, True, False, True),
        ):
            with self.subTest(cue=cue, cleared=cleared, remains=remains):
                with patch.object(ilf, "has_fishing_blocking_popup_cue", side_effect=[cue, remains]), patch.object(
                    ilf, "dismiss_fishing_blocking_popup", return_value=(cleared, frame)
                ) as dismiss:
                    vision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
                    self.assertEqual(ilf._clear_line_loss_popup(rt, vision), expected)
                    self.assertEqual(dismiss.call_count, int(cue))

    def test_line_loss_can_retry_during_normal_popup_cooldown(self) -> None:
        clean = np.zeros((720, 1280, 3), dtype=np.uint8)
        vision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        for guide in (True, False):
            with self.subTest(guide=guide), patch("obsyc.agent.ui_overlays.time.monotonic", return_value=100.0):
                blocked = np.full_like(clean, (25, 50, 60))
                if guide:
                    blocked[565:615, 535:746] = (217, 250, 255)
                    hits = [OCRHit("知道了", (535, 565, 211, 50))]
                else:
                    hits = [OCRHit("获得物品", (500, 130, 160, 30)), OCRHit("点击屏幕继续", (500, 600, 180, 30))]
                rt = _PopupReplayRuntime(
                    lambda: clean if len(rt.clicks) > 1 else blocked,
                    lambda *, roi, frame: hits if frame is blocked else [],
                )
                with patch.object(rt, "diagnostic"):
                    self.assertFalse(ilf.dismiss_fishing_blocking_popup(rt, blocked, max_steps=1)[0])
                    self.assertFalse(ilf.dismiss_fishing_blocking_popup(rt, blocked)[0])
                    self.assertEqual(len(rt.clicks), 1)
                    self.assertTrue(ilf._clear_line_loss_popup(rt, vision))
                    self.assertEqual(len(rt.clicks), 2)
                    self.assertFalse(ilf.dismiss_fishing_blocking_popup(rt, blocked)[0])
                    self.assertEqual(len(rt.clicks), 2)

    def test_line_loss_requires_unobstructed_hud_when_available(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(stopped=False, capture=lambda: frame, log=lambda *args, **kw: None)
        vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=True)
        for idle, blurred, expected in ((False, False, False), (True, True, False), (True, False, True)):
            with (
                self.subTest(idle=idle, blurred=blurred),
                patch.object(ilf, "has_fishing_blocking_popup_cue", side_effect=[True, False]),
                patch.object(ilf, "dismiss_fishing_blocking_popup", return_value=(True, frame)),
                patch.object(ilf, "is_idle_hud", return_value=idle),
                patch.object(ilf, "_is_blurred_rod_occluded", return_value=blurred),
            ):
                self.assertEqual(ilf._clear_line_loss_popup(rt, vision), expected)

    def test_line_loss_checks_only_verified_reward_layers(self) -> None:
        blocked = np.zeros((720, 1280, 3), dtype=np.uint8)
        clean = np.ones_like(blocked)
        for title, prompt, expected in (
            ("种星月卡每日福利", "点击任意处领取奖励", True),
            ("获得物品", "点击屏幕继续", True),
            ("立即充值", "点击屏幕继续", False),
            ("", "点击屏幕继续", False),
            ("", "知道了", False),
        ):
            with self.subTest(title=title, prompt=prompt):
                clicks = []
                hits = [OCRHit(title, (500, 130, 160, 30)), OCRHit(prompt, (500, 600, 180, 30))]
                rt = SimpleNamespace(
                    stopped=False, capture=lambda: clean if clicks else blocked,
                    ocr=lambda *, roi, frame: hits if frame is blocked else [],
                    click=lambda *xy, **kw: clicks.append(xy) is None, log=lambda *a, **kw: None,
                )
                vision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
                self.assertEqual(ilf._clear_line_loss_popup(rt, vision), expected)
                self.assertEqual(clicks, [(160, 540)] if expected else [])

    def test_patrol_guard_dismisses_monthly_and_season_cards_with_defer_flag(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        reward_frame = np.full((720, 1280, 3), 48, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["card"]

        card_modal = [
            OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
            OCRHit("季卡每日赠礼", (690, 220, 180, 30)),
        ]
        card_prompt = [OCRHit("点击任意处领取奖励", (520, 620, 220, 30))]
        reward_modal = [OCRHit("获得物品", (550, 180, 160, 35))]
        reward_prompt = [OCRHit("点击屏幕继续", (555, 640, 170, 32))]

        def _ocr(*, roi, frame):
            if frame is card_frame:
                return {
                    BLOCKING_MODAL_ROI: card_modal,
                    BLOCKING_PROMPT_ROI: card_prompt,
                    FULL_ROI: card_modal + card_prompt,
                }.get(roi, [])
            if frame is reward_frame:
                return {
                    BLOCKING_MODAL_ROI: reward_modal,
                    BLOCKING_PROMPT_ROI: reward_prompt,
                    FULL_ROI: reward_modal + reward_prompt,
                }.get(roi, [])
            return []

        def _on_click(_x: int, _y: int, _hold_alt: bool) -> None:
            if stage[0] == "card":
                stage[0] = "reward"
            elif stage[0] == "reward":
                stage[0] = "idle"

        def _capture():
            return {"card": card_frame, "reward": reward_frame, "idle": idle_frame}[stage[0]]

        rt = _PopupReplayRuntime(_capture, _ocr, on_click=_on_click)
        adapter = _PopupAdapterStub()
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        popup_state = ilf._PatrolPopupState()

        status, out_frame = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            patrol,
            card_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=counters,
            skip_zones=[],
            auto_eat=False,
            popup_state=popup_state,
        )

        self.assertEqual(status, "continue")
        self.assertIs(out_frame, idle_frame)
        self.assertFalse(patrol.walking)
        self.assertEqual(patrol.missing_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)
        # Both the card and the item reward must stay outside the item grid.
        self.assertEqual(rt.clicks, [(160, 540, False), (160, 540, False)])

    def test_patrol_guard_recovers_stacked_guide_over_monthly_card_via_unknown_overlay(self) -> None:
        stacked_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        card_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["stacked"]

        title = OCRHit("种星月卡每日福利", (460, 220, 210, 30))
        claim = OCRHit("点击空白处领取奖励", (520, 620, 220, 30))
        skip_btn = OCRHit("跳过", (1110, 642, 48, 25))

        def _ocr(*, roi, frame):
            if frame is stacked_frame:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim, skip_btn],
                }.get(roi, [])
            if frame is card_frame:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        def _on_click(x: int, y: int, hold_alt: bool) -> None:
            if stage[0] == "stacked" and (x, y) == (1134, 654) and hold_alt:
                stage[0] = "card"
            elif stage[0] == "card" and hold_alt:
                stage[0] = "idle"

        def _capture():
            return {"stacked": stacked_frame, "card": card_frame, "idle": idle_frame}[stage[0]]

        force_ocr_calls: list[bool] = []

        class _TrackingNetGuard:
            def check_and_recover(self, _rt, frame, **kwargs):
                from obsyc.agent.network_recovery import NetworkOk

                if kwargs.get("force_ocr"):
                    force_ocr_calls.append(True)
                return NetworkOk(frame=frame)

        rt = _PopupReplayRuntime(_capture, _ocr, on_click=_on_click)
        adapter = _PopupAdapterStub()
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        popup_state = ilf._PatrolPopupState()

        # Ticks 1..11 defer stacked guide cleanly without walking/losing line or clicking monthly card early.
        for tick in range(1, 12):
            status, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                patrol,
                stacked_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
                counters=counters,
                skip_zones=[],
                auto_eat=False,
                popup_state=popup_state,
            )
            self.assertEqual(status, "continue")
            self.assertEqual(popup_state.hidden_hud_miss_streak, tick)
            self.assertEqual(rt.clicks, [])

        # Tick 12 escalates to force-OCR network check + recover_unknown_fishing_overlay: skips guide then claims card.
        status, out_frame = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            patrol,
            stacked_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
            counters=counters,
            skip_zones=[],
            auto_eat=False,
            popup_state=popup_state,
        )
        self.assertEqual(status, "continue")
        self.assertIs(out_frame, idle_frame)
        self.assertEqual(force_ocr_calls, [True])
        self.assertEqual(rt.diagnostics, [("inland_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")])
        self.assertEqual(rt.clicks, [(1134, 654, True), (160, 540, True)])
        self.assertEqual(popup_state.hidden_hud_miss_streak, 0)
        self.assertEqual(patrol.missing_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)

    def test_patrol_guard_detects_translucent_blurred_monthly_card_and_stacked_guide(self) -> None:
        # Case A: Translucent monthly/season card where Tab remains visible (`is_idle_hud=True`)
        # while the crisp rod icon disappears (`is_fishing_rod_equipped=False`).
        blur_card = np.full((720, 1280, 3), 36, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["blur"]
        title = OCRHit("季卡每日赠礼", (490, 220, 180, 30))
        claim = OCRHit("点击空白处领取奖励", (520, 620, 220, 30))

        def _ocr_a(*, roi, frame):
            if frame is blur_card:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        rt_a = _PopupReplayRuntime(
            lambda: blur_card if stage[0] == "blur" else idle_frame,
            _ocr_a,
            on_click=lambda *_a: stage.__setitem__(0, "idle"),
        )
        pitch_a: list[int] = []
        patrol_a = self._make_patrol(pitch_a)
        vision_a = _PopupVisionStub(idle_frames={id(idle_frame)}, blurred_frames={id(blur_card)})
        state_a = ilf._PatrolPopupState()
        for expected_streak in (1, 2, 3):
            st, _ = ilf._guard_patrol_frame(
                rt_a,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol_a,
                blur_card,
                f_vision=vision_a,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=ilf._SessionCounters(),
                skip_zones=[],
                auto_eat=False,
                popup_state=state_a,
            )
            self.assertEqual(st, "ok")
            self.assertEqual(state_a.blurred_rod_occluded_streak, expected_streak)
            self.assertEqual(rt_a.clicks, [])

        # 4th consecutive blurred-occluded frame triggers dismissal and restores pitch.
        st, out = ilf._guard_patrol_frame(
            rt_a,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            patrol_a,
            blur_card,
            f_vision=vision_a,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_a,
        )
        self.assertEqual(st, "continue")
        self.assertIs(out, idle_frame)
        self.assertEqual(rt_a.clicks, [(160, 540, False)])
        self.assertEqual(state_a.blurred_rod_occluded_streak, 0)
        self.assertEqual(len(pitch_a), 1)

        # Case B: Translucent monthly card WITH stacked Skip guide escalates to full-screen recovery.
        blur_stacked = np.full((720, 1280, 3), 38, dtype=np.uint8)
        skip_btn = OCRHit("跳过", (1110, 642, 48, 25))
        stage_b = ["stacked"]

        def _ocr_b(*, roi, frame):
            if frame is blur_stacked:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim, skip_btn],
                }.get(roi, [])
            if frame is blur_card:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        def _on_click_b(x: int, y: int, hold_alt: bool) -> None:
            if stage_b[0] == "stacked" and (x, y) == (1134, 654) and hold_alt:
                stage_b[0] = "card"
            elif stage_b[0] == "card" and hold_alt:
                stage_b[0] = "idle"

        rt_b = _PopupReplayRuntime(
            lambda: {"stacked": blur_stacked, "card": blur_card, "idle": idle_frame}[stage_b[0]],
            _ocr_b,
            on_click=_on_click_b,
        )
        vision_b = _PopupVisionStub(
            idle_frames={id(idle_frame)},
            blurred_frames={id(blur_stacked), id(blur_card)},
        )
        state_b = ilf._PatrolPopupState(blurred_rod_occluded_streak=3)
        st_b, out_b = ilf._guard_patrol_frame(
            rt_b,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            self._make_patrol([]),
            blur_stacked,
            f_vision=vision_b,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_b,
        )
        self.assertEqual(st_b, "continue")
        self.assertIs(out_b, idle_frame)
        self.assertEqual(rt_b.clicks, [(1134, 654, True), (160, 540, True)])

        # Case C: No modal text (e.g. player simply unequipped rod) never clicks and never aborts.
        rt_c = _PopupReplayRuntime(lambda: blur_card, lambda **_: [])
        state_c = ilf._PatrolPopupState(blurred_rod_occluded_streak=3)
        st_c, _ = ilf._guard_patrol_frame(
            rt_c,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            self._make_patrol([]),
            blur_card,
            f_vision=vision_a,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_c,
        )
        self.assertEqual(st_c, "ok")
        self.assertEqual(rt_c.clicks, [])
        self.assertGreater(state_c.next_blurred_recovery_at, 0.0)

    def test_patrol_guard_dialogue_false_positive_escalates_to_daily_card_dismissal(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cleared_flag = [False]
        title = OCRHit("种星月卡每日福利", (460, 220, 210, 30))
        claim = OCRHit("点击任意处领取奖励", (520, 620, 220, 30))

        class _WarmModalDetector:
            def detect(self, frame):
                if frame is card_frame:
                    return SimpleNamespace(kind="dialogue")
                return None

        rt = _PopupReplayRuntime(
            lambda: idle_frame if cleared_flag[0] else card_frame,
            lambda *, roi, frame: (
                {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
                if frame is card_frame
                else []
            ),
            on_click=lambda *_a: cleared_flag.__setitem__(0, True),
        )
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        state = ilf._PatrolPopupState()

        # First 2 ticks press skip; 3rd tick escalates to blocking-popup dismissal and claims the card.
        for expected_skips in (1, 2):
            st, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol,
                card_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_WarmModalDetector(),  # type: ignore[arg-type]
                net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=ilf._SessionCounters(),
                skip_zones=[],
                auto_eat=False,
                popup_state=state,
            )
            self.assertEqual(st, "continue")
            self.assertEqual(len(rt.keys), expected_skips)
            self.assertEqual(rt.clicks, [])

        st, out = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            patrol,
            card_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_WarmModalDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state,
        )
        self.assertEqual(st, "continue")
        self.assertIs(out, idle_frame)
        self.assertEqual(len(rt.keys), 2)
        self.assertEqual(rt.clicks, [(160, 540, False)])
        self.assertEqual(state.consecutive_skip_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)

    def test_unrecoverable_unsafe_overlay_stops_cleanly_as_overlay_blocked(self) -> None:
        cells = {(0, y): "path" for y in range(0, -4, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        blocked_frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
        capture_idx = [0]
        world_capture = world.capture
        clicks: list[tuple[int, int, bool]] = []

        def _capture():
            capture_idx[0] += 1
            # Let startup see the clean white line, then show an unsafe payment overlay during patrol.
            if capture_idx[0] <= 2:
                return world_capture()
            return blocked_frame

        def _ocr(*, roi, frame):
            del roi
            if frame is blocked_frame:
                return [
                    OCRHit("种星月卡每日福利", (460, 220, 210, 30)),
                    OCRHit("立即续费", (560, 560, 160, 36)),
                    OCRHit("支付", (560, 620, 120, 36)),
                ]
            return []

        world.capture = _capture  # type: ignore[method-assign]
        world.ocr = _ocr  # type: ignore[attr-defined]
        world.click = lambda x, y, **kw: (clicks.append((int(x), int(y), bool(kw.get("hold_alt", False)))), True)[1]  # type: ignore[attr-defined]
        world.sleep = lambda _s: None  # type: ignore[method-assign]

        class _LiveVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, frame, *_a, **_kw) -> bool:
                return frame is not blocked_frame

            def is_fishing_rod_equipped(self, frame, *_a, **_kw) -> bool:
                return frame is not blocked_frame

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
                patch("obsyc.agent.action.inland_lake_fishing.relative_camera", return_value=True),
                patch("obsyc.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=True),
            ):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 30, "no_catch_stop_minutes": 0},
                    fishing_vision=_LiveVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

            self.assertFalse(res.succeeded)
            self.assertEqual(res.stop_reason, "overlay_blocked")
            self.assertEqual(clicks, [])
            self.assertTrue(any("页面被阻挡,无法继续运行" in msg for msg in world.logs))

    def test_run_inland_lake_fishing_clears_startup_season_card_before_line_scan(self) -> None:
        cells = {(0, y): "path" for y in range(0, -4, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        card_active = [True]
        world_capture = world.capture
        clicks: list[tuple[int, int, bool]] = []
        equip_calls = [0]

        def _capture():
            return card_frame if card_active[0] else world_capture()

        def _ocr(*, roi, frame):
            if frame is not card_frame:
                return []
            title = OCRHit("季卡每日赠礼", (490, 220, 180, 30))
            claim = OCRHit("点击任意处领取奖励", (520, 620, 220, 30))
            return {
                BLOCKING_MODAL_ROI: [title],
                BLOCKING_PROMPT_ROI: [claim],
                FULL_ROI: [title, claim],
            }.get(roi, [])

        def _click(x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
            del post_delay
            clicks.append((int(x), int(y), bool(hold_alt)))
            card_active[0] = False
            return True

        def _equip(*_a, **_kw) -> bool:
            equip_calls[0] += 1
            return not card_active[0]

        world.capture = _capture  # type: ignore[method-assign]
        world.ocr = _ocr  # type: ignore[attr-defined]
        world.click = _click  # type: ignore[attr-defined]
        world.sleep = lambda _s: None  # type: ignore[method-assign]

        class _StartupVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, frame, *_a, **_kw) -> bool:
                return frame is not card_frame

            def is_fishing_rod_equipped(self, frame, *_a, **_kw) -> bool:
                return frame is not card_frame

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw):
            del dy
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
                patch("obsyc.agent.action.inland_lake_fishing.relative_camera", side_effect=_rot_cam),
                patch("obsyc.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", side_effect=_equip),
            ):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 40, "no_catch_stop_minutes": 0},
                    fishing_vision=_StartupVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "到达路线终点")
        self.assertEqual(equip_calls[0], 2)
        self.assertEqual(clicks, [(160, 540, False)])

    def test_startup_rod_equip_failure_on_unobstructed_hud_skips_blurred_ocr(self) -> None:
        cells = {(0, y): "path" for y in range(0, -3, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        ocr_calls = [0]
        sleeps: list[float] = []

        def _ocr(*_a, **_kw):
            ocr_calls[0] += 1
            return []

        world.ocr = _ocr  # type: ignore[attr-defined]
        world.sleep = lambda s: sleeps.append(float(s))  # type: ignore[method-assign]

        class _AxeEquippedVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, _frame, *_a, **_kw) -> bool:
                return True

            def is_fishing_rod_equipped(self, _frame, *_a, **_kw) -> bool:
                return False

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with patch("obsyc.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=False):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 20, "no_catch_stop_minutes": 0},
                    fishing_vision=_AxeEquippedVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

        self.assertFalse(res.succeeded)
        self.assertEqual(res.stop_reason, "rod_equip_failed")
        self.assertEqual(ocr_calls[0], 0)
        self.assertEqual(sleeps, [])

    def test_patrol_guard_dialogue_false_positive_throttles_ocr_and_converges_to_overlay_blocked(self) -> None:
        risky_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        risky_hits = [
            OCRHit("种星月卡每日福利", (460, 220, 210, 30)),
            OCRHit("立即续费", (560, 560, 160, 36)),
            OCRHit("支付", (560, 620, 120, 36)),
        ]
        dismiss_ticks: list[int] = []
        force_ocr_calls: list[bool] = []

        class _StickyWarmDetector:
            def detect(self, frame):
                return SimpleNamespace(kind="dialogue") if frame is risky_frame else None

        class _TrackingNetGuard:
            def check_and_recover(self, _rt, frame, **kwargs):
                from obsyc.agent.network_recovery import NetworkOk

                if kwargs.get("force_ocr"):
                    force_ocr_calls.append(True)
                return NetworkOk(frame=frame)

        rt = _PopupReplayRuntime(
            lambda: risky_frame,
            lambda *, roi, frame: risky_hits if frame is risky_frame else [],
        )
        patrol = self._make_patrol([])
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        state = ilf._PatrolPopupState()

        orig_dismiss = ilf.dismiss_fishing_blocking_popup

        def _spy_dismiss(runtime, frame=None, **kwargs):
            dismiss_ticks.append(state.consecutive_skip_ticks)
            return orig_dismiss(runtime, frame, **kwargs)

        with patch.object(ilf, "dismiss_fishing_blocking_popup", side_effect=_spy_dismiss):
            for tick in range(1, 12):
                st, _ = ilf._guard_patrol_frame(
                    rt,  # type: ignore[arg-type]
                    _PopupAdapterStub(),  # type: ignore[arg-type]
                    patrol,
                    risky_frame,
                    f_vision=vision,  # type: ignore[arg-type]
                    fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    detector=_StickyWarmDetector(),  # type: ignore[arg-type]
                    net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
                    counters=counters,
                    skip_zones=[],
                    auto_eat=False,
                    popup_state=state,
                )
                self.assertEqual(st, "continue")
                self.assertEqual(rt.clicks, [])
                self.assertEqual(len(rt.keys), tick)

            # 12th consecutive tick converges to `overlay_blocked` instead of looping `skip` forever.
            st, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol,
                risky_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_StickyWarmDetector(),  # type: ignore[arg-type]
                net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
                counters=counters,
                skip_zones=[],
                auto_eat=False,
                popup_state=state,
            )

        self.assertEqual(st, "overlay_blocked")
        self.assertEqual(dismiss_ticks, [3, 6, 9, 12])
        self.assertEqual(force_ocr_calls, [True])
        self.assertEqual(rt.clicks, [])
        self.assertEqual(counters.stop_reason, "页面被阻挡,无法继续运行")
        self.assertEqual(counters.telemetry_stop_reason, "overlay_blocked")
        self.assertEqual(rt.diagnostics, [("inland_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")])


class InlandLineModelSwitchTests(unittest.TestCase):
    def test_normalize_inland_line_model(self) -> None:
        from obsyc.agent.inland_ai import normalize_inland_line_model

        self.assertEqual(normalize_inland_line_model(None), "v7")
        self.assertEqual(normalize_inland_line_model(""), "v7")
        self.assertEqual(normalize_inland_line_model("v7"), "v7")
        self.assertEqual(normalize_inland_line_model("V6"), "v6")
        self.assertEqual(normalize_inland_line_model("V4"), "v4")
        self.assertEqual(normalize_inland_line_model("unknown"), "v7")

    def test_plan_white_line_contour_fuse_cv_flag(self) -> None:
        from obsyc.agent.navigation import line_contour as lc

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_seg = np.zeros((720, 1280), dtype=np.uint8)
        cv_line = np.zeros((720, 1280), dtype=np.uint8)
        cv_line[120:410, 628:652] = 255

        with patch.object(lc, "detect_route_line", return_value=cv_line) as mock_cv:
            plan_ai_only = lc.plan_white_line_contour_2d(
                frame,
                seg_white_line_mask=empty_seg,
                fuse_cv_white_line=False,
            )
            self.assertFalse(plan_ai_only.found)
            mock_cv.assert_not_called()

            plan_fused = lc.plan_white_line_contour_2d(
                frame,
                seg_white_line_mask=empty_seg,
                fuse_cv_white_line=True,
            )
            self.assertTrue(plan_fused.found)
            mock_cv.assert_called_once()

    def test_v4_model_selection_fusion_and_fallback_telemetry(self) -> None:
        from obsyc.agent.inland_ai import InlandSegResult

        class _FakeSeg:
            def __init__(self, backend: str = "onnxruntime") -> None:
                self.backend = backend
                self.calls = 0

            def segment(self, bgr: np.ndarray, *, refine_white_line_cv: bool = True) -> InlandSegResult:
                self.calls += 1
                wl = np.zeros(bgr.shape[:2], dtype=np.uint8)
                wl[100:520, 628:652] = 255
                wa = np.zeros(bgr.shape[:2], dtype=np.uint8)
                return InlandSegResult(
                    white_line_mask=wl,
                    water_mask=wa,
                    white_line_px=int(np.count_nonzero(wl)),
                    water_px=0,
                )

        fake_v4 = _FakeSeg("onnxruntime")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _MinimalRuntime:
            display_profile = ilf.DisplayProfile.WINDOWED
            capture_horizontal_scale = 1.0
            capture_vertical_scale = 1.0
            stopped = False
            controller = object()

            def __init__(self) -> None:
                self.logs: list[str] = []

            def capture(self) -> np.ndarray:
                return frame

            def sleep(self, _s: float) -> None:
                return None

            def log(self, msg: str, **_kw: object) -> None:
                self.logs.append(msg)

            def find_text(self, *_a: object, **_kw: object) -> None:
                return None

        class _MinimalAdapter:
            bindings = SimpleNamespace(get=lambda _k: SimpleNamespace(kind="key", code=87))

            def check(self) -> None:
                return None

            def foreground(self) -> bool:
                return False

            def _down(self, _b: object) -> None:
                return None

            def release_key(self, _code: int) -> None:
                return None

            def wait(self, _s: float, **_kw: object) -> None:
                return None

            def release(self) -> None:
                return None

        recorded_metrics: list[dict[str, object]] = []
        fuse_flags: list[bool] = []
        orig_plan = ilf.plan_white_line_contour_2d

        def _spy_plan(*args: object, **kwargs: object):
            fuse_flags.append(bool(kwargs.get("fuse_cv_white_line", False)))
            return orig_plan(*args, **kwargs)  # type: ignore[arg-type]

        rt = _MinimalRuntime()
        fake_tracker = SimpleNamespace(
            try_detect_account=lambda *_a, **_kw: None,
            finish=lambda **_kw: True,
            fish_rarity={},
            account_key="default",
        )
        with (
            patch.object(ilf, "get_inland_segmenter", side_effect=lambda model="v6": fake_v4 if model == "v4" else None) as mock_get_seg,
            patch.object(ilf, "get_fish_detector", return_value=object()),
            patch.object(ilf, "detect_inland_fish_shadows", return_value=[]) as mock_det,
            patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(ilf, "_clear_startup_blocking_popup", return_value=False),
            patch.object(ilf, "ensure_walk_mode", return_value=None),
            patch.object(ilf, "pitch_to_top_down", return_value=None),
            patch.object(ilf, "relative_camera", return_value=None),
            patch.object(ilf, "plan_white_line_contour_2d", side_effect=_spy_plan),
            patch.object(ilf, "FishingSessionTracker", return_value=fake_tracker),
            patch.object(ilf, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *_a, **_kw: False)),
            patch("obsyc.agent.telemetry.record_task_metrics", side_effect=lambda **kw: recorded_metrics.append(kw)),
        ):
            res = ilf.run_inland_lake_fishing(
                rt,  # type: ignore[arg-type]
                _MinimalAdapter(),  # type: ignore[arg-type]
                {"line_model": "v4", "max_grid_steps": 1, "auto_eat": False},
                plan_line_fn=ilf.plan_white_line_contour_2d,
                fishing_vision=SimpleNamespace(
                    bite_ready=True,
                    tool_tab_ready=False,
                    rod_action_ready=False,
                ),  # type: ignore[arg-type]
                coastal_vision=SimpleNamespace(reticle_ready=True),  # type: ignore[arg-type]
                food_vision=SimpleNamespace(ready=False),  # type: ignore[arg-type]
                dialogue_detector=SimpleNamespace(detect=lambda _f: None),  # type: ignore[arg-type]
                network_guard=SimpleNamespace(check_and_recover=lambda _rt, f, **_kw: ilf.NetworkOk(frame=f)),  # type: ignore[arg-type]
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "max_steps_reached")
        mock_get_seg.assert_called_once_with("v4")
        self.assertTrue(fuse_flags and all(fuse_flags))
        self.assertGreaterEqual(fake_v4.calls, 1)
        self.assertTrue(any(call.kwargs.get("inland_segmenter") is fake_v4 for call in mock_det.call_args_list))
        self.assertEqual(len(recorded_metrics), 1)
        m = recorded_metrics[0]
        self.assertEqual(m["line_model"], "v4")
        self.assertEqual(m["seg_backend"], "onnxruntime")
        self.assertIn("seg_ms_p50", m)
        self.assertIn("seg_ms_p95", m)

        # Fallback to v7 when v4 or v6 is unavailable
        fake_v7 = _FakeSeg("onnxruntime")
        rt_fb = _MinimalRuntime()
        with patch.object(
            ilf,
            "get_inland_segmenter",
            side_effect=lambda model="v7": fake_v7 if model == "v7" else None,
        ):
            seg, active_model, backend = ilf._resolve_inland_segmenter(
                "v4",
                inland_segmenter=None,
                fish_detector_fn=None,
                runtime=rt_fb,  # type: ignore[arg-type]
            )
        self.assertIs(seg, fake_v7)
        self.assertEqual(active_model, "v4_fallback_v7")
        self.assertEqual(backend, "onnxruntime")
        self.assertTrue(any("自动回退" in line for line in rt_fb.logs))

        rt_fb_v6 = _MinimalRuntime()
        with patch.object(
            ilf,
            "get_inland_segmenter",
            side_effect=lambda model="v7": fake_v7 if model == "v7" else None,
        ):
            seg6, active6, backend6 = ilf._resolve_inland_segmenter(
                "v6",
                inland_segmenter=None,
                fish_detector_fn=None,
                runtime=rt_fb_v6,  # type: ignore[arg-type]
            )
        self.assertIs(seg6, fake_v7)
        self.assertEqual(active6, "v6_fallback_v7")
        self.assertEqual(backend6, "onnxruntime")
        self.assertTrue(any("自动回退" in line for line in rt_fb_v6.logs))


class InlandPatrolOscillationRegressionTests(unittest.TestCase):
    """Closed-loop regression guards for left-right head oscillation root causes."""

    def test_high_sensitivity_mouse_corner_and_startup_converge_without_oscillation(self) -> None:
        from obsyc.agent.navigation.line_contour import LineContour2DPlan

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        adapter = _PopupAdapterStub()

        for ppd in (2.5, 3.0):
            with self.subTest(ppd=ppd):
                # 1. Closed-loop 90-deg corner at high mouse sensitivity (ppd < 3.25)
                cam: list[int] = []
                patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
                rt = _PopupReplayRuntime(lambda: frame, lambda **_kw: [])
                bearing = 75.0
                pivots = 0
                moved = False
                for t in range(18):
                    plan = LineContour2DPlan(
                        found=True,
                        at_dead_end=False,
                        target_xy=(640.0 + bearing * 2.0, 260.0),
                        preview_xy=(640.0 + bearing * 2.0, 160.0),
                        bearing_deg=bearing,
                        preview_bearing_deg=bearing,
                        dist_to_line_px=12.0,
                        reach_px=260.0,
                    )
                    sent = len(cam)
                    status, _ = patrol.step(
                        rt,  # type: ignore[arg-type]
                        adapter,  # type: ignore[arg-type]
                        frame,
                        plan,
                        now=float(t) * 0.25,
                        align_camera=True,
                        loop_at_end=True,
                        has_fish_candidate=False,
                        enable_sprint=False,
                    )
                    if status == "moved":
                        moved = True
                        break
                    self.assertEqual(status, "pivoted")
                    pivots += 1
                    bearing -= sum(cam[sent:]) / ppd
                self.assertTrue(moved, f"ppd={ppd} never exited pivoting (cam={cam})")
                self.assertLessEqual(pivots, 12)
                self.assertLessEqual(abs(bearing), 22.0)

                # 2. Startup scan at high mouse sensitivity (ppd=2.5 / 3.0) converges quickly
                start_cam: list[int] = []
                state = {"bearing": 55.0}

                def _startup_cam(_c: object, dx: int, dy: int = 0) -> None:
                    if dx != 0 and dy == 0:
                        start_cam.append(int(dx))
                        state["bearing"] -= float(dx) / ppd

                def _startup_plan(_f: np.ndarray) -> LineContour2DPlan:
                    b = state["bearing"]
                    return LineContour2DPlan(
                        found=True,
                        at_dead_end=False,
                        target_xy=(640.0 + b * 2.0, 260.0),
                        preview_xy=(640.0 + b * 2.0, 160.0),
                        bearing_deg=b,
                        preview_bearing_deg=b,
                        dist_to_line_px=10.0,
                        reach_px=220.0,
                    )

                patrol_s = ilf._ContinuousLinePatrol(plan_fn=_startup_plan, camera_move_fn=_startup_cam)
                rt_s = _PopupReplayRuntime(lambda: frame, lambda **_kw: [])
                with patch.object(ilf, "ensure_walk_mode", return_value=None):
                    ok, reason, _, _ = patrol_s.startup(
                        rt_s,  # type: ignore[arg-type]
                        adapter,  # type: ignore[arg-type]
                        align_camera=True,
                    )
                self.assertTrue(ok, f"startup failed at ppd={ppd}: reason={reason}")
                self.assertLessEqual(len(start_cam), 8, f"startup oscillated at ppd={ppd}: cam={start_cam}")

    def test_parallel_lines_near_dead_end_does_not_ping_pong(self) -> None:
        from obsyc.agent.navigation.line_contour import plan_white_line_contour_2d

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Current leg passes under player (640, 450) and ends ~32px past outfit zone top (y=282 -> y=250).
        mask[250:700, 632:648] = 255
        # Parallel opposite-bank line 315px to the right (x=955), within _MAX_ATTACH_DIST_PX (380px).
        mask[120:680, 947:963] = 255

        plan = plan_white_line_contour_2d(frame, seg_white_line_mask=mask)
        self.assertFalse(plan.found)
        self.assertTrue(plan.at_dead_end)

    def test_camera_calibration_ignores_synthetic_bearings_and_dist_jumps(self) -> None:
        patrol = ilf._ContinuousLinePatrol()
        # Synthetic ±92° / ±95° bearings from overshot/offtrack reacquire must be ignored.
        for _ in range(5):
            patrol._calibrate_camera((200, 92.0, 20.0, True), 75.0, 20.0)
            patrol._calibrate_camera((200, 60.0, 20.0, True), -95.0, 20.0)
        self.assertEqual(patrol._cam_px_per_deg_samples, [])

        # U-bend target jump (dist jumps by >60px) must not pollute calibration.
        for _ in range(5):
            patrol._calibrate_camera((200, 50.0, 15.0, True), 38.0, 140.0)
        self.assertEqual(patrol._cam_px_per_deg_samples, [])

        # High-sensitivity valid standing turn (ppd=2.5, dx=50, turned=-20deg) IS accepted.
        for _ in range(3):
            patrol._calibrate_camera((50, 15.0, 12.0, True), -5.0, 14.0)
        self.assertIsNotNone(patrol.cam_px_per_deg)
        self.assertAlmostEqual(patrol.cam_px_per_deg or 0.0, 2.5, delta=0.1)

    def test_missing_line_progressive_sweep_and_edge_flash_hysteresis_converge(self) -> None:
        from obsyc.agent.navigation.line_contour import LineContour2DPlan

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        adapter = _PopupAdapterStub()
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        rt = _PopupReplayRuntime(lambda: frame, lambda **_kw: [])

        # 1. Verify progressive one-sided sector sweep (first two steps go same direction, not +110/-140 ping-pong)
        empty = LineContour2DPlan(found=False, at_dead_end=False)
        for t in range(3):
            st, _ = patrol.step(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                frame,
                empty,
                now=float(t) * 0.25,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            self.assertEqual(st, "pivoted")
        self.assertEqual(len(cam), 3)
        self.assertGreater(cam[0], 0)
        self.assertGreater(cam[1], 0)
        self.assertLess(cam[2], 0)

        # 2. 3 empty + 1 noisy high-bearing edge flash must converge to `line_lost` instead of looping forever.
        patrol2 = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: None)
        flash = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            target_xy=(980.0, 420.0),
            preview_xy=(1020.0, 410.0),
            bearing_deg=72.0,
            preview_bearing_deg=75.0,
            dist_to_line_px=260.0,
            reach_px=90.0,
        )
        hit_lost = False
        for t in range(30):
            plan = flash if (t % 4 == 3) else empty
            st, _ = patrol2.step(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                frame,
                plan,
                now=float(t) * 0.25,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            if st == "line_lost":
                hit_lost = True
                break
        self.assertTrue(hit_lost, "3-empty + 1-edge-flash loop never terminated as line_lost")

    def test_smooth_turnaround_scales_with_measured_px_per_deg(self) -> None:
        from obsyc.agent.navigation.line_contour import LineContour2DPlan, smooth_white_line_turnaround

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        adapter = _PopupAdapterStub()

        for ppd in (4.0, 25.0):
            with self.subTest(ppd=ppd):
                state = {"angle": 0.0}
                rt = _PopupReplayRuntime(lambda: frame, lambda **_kw: [])

                def _cam(_c: object, dx: int, dy: int = 0) -> None:
                    if dy == 0:
                        state["angle"] += float(dx) / ppd

                def _plan(_f: np.ndarray) -> LineContour2DPlan:
                    # Reverse line lies at 180 deg (+/- 24 deg lock window).
                    diff = ((180.0 - state["angle"] + 180.0) % 360.0) - 180.0
                    if abs(diff) <= 45.0:
                        return LineContour2DPlan(
                            found=True,
                            at_dead_end=False,
                            target_xy=(640.0, 220.0),
                            preview_xy=(640.0, 140.0),
                            bearing_deg=diff,
                            preview_bearing_deg=diff,
                            dist_to_line_px=8.0,
                            reach_px=240.0,
                        )
                    return LineContour2DPlan(found=False, at_dead_end=False)

                ok = smooth_white_line_turnaround(
                    rt,  # type: ignore[arg-type]
                    adapter,  # type: ignore[arg-type]
                    plan_fn=_plan,
                    camera_move_fn=_cam,
                    turn_sign=1,
                    px_per_deg=ppd,
                )
                self.assertTrue(ok)
                self.assertAlmostEqual(state["angle"], 180.0, delta=28.0)

    def test_vitality_ocr_is_throttled_during_continuous_walking(self) -> None:
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        find_calls = 0

        rt = _PopupReplayRuntime(lambda: idle_frame, lambda **_kw: [])

        def _find_text(*_a: object, **_kw: object) -> None:
            nonlocal find_calls
            find_calls += 1
            return None

        patrol = ilf._ContinuousLinePatrol()
        patrol.walking = True
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        state = ilf._PatrolPopupState()

        # 5 rapid patrol ticks within 0.5s while walking: vitality OCR runs only once!
        mono = [100.0]
        with (
            patch.object(ilf.task_time, "monotonic", side_effect=lambda: mono[0]),
            patch.object(rt, "find_text", side_effect=_find_text),
        ):
            for _ in range(5):
                st, _ = ilf._guard_patrol_frame(
                    rt,  # type: ignore[arg-type]
                    _PopupAdapterStub(),  # type: ignore[arg-type]
                    patrol,
                    idle_frame,
                    f_vision=vision,  # type: ignore[arg-type]
                    fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    counters=counters,
                    skip_zones=[],
                    auto_eat=False,
                    popup_state=state,
                )
                self.assertEqual(st, "ok")
                mono[0] += 0.1
            self.assertEqual(find_calls, 1)

            # After VITALITY_OCR_INTERVAL_S elapses, it checks again.
            mono[0] += ilf.VITALITY_OCR_INTERVAL_S + 0.1
            st, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol,
                idle_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=counters,
                skip_zones=[],
                auto_eat=False,
                popup_state=state,
            )
            self.assertEqual(st, "ok")
            self.assertEqual(find_calls, 2)

            # A center toast pill triggers vitality OCR immediately (after cooldown), even before VITALITY_OCR_INTERVAL_S.
            fd_pill = _DummyFoodVision()
            fd_pill.has_center_toast_pill = lambda _f: True  # type: ignore[attr-defined]
            mono[0] += 0.2  # within VITALITY_PILL_OCR_COOLDOWN_S -> still throttled
            st, _ = ilf._guard_patrol_frame(
                rt, _PopupAdapterStub(), patrol, idle_frame, f_vision=vision, fd_vision=fd_pill,  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=counters, skip_zones=[], auto_eat=False, popup_state=state,
            )
            self.assertEqual((st, find_calls), ("ok", 2))
            mono[0] += ilf.VITALITY_PILL_OCR_COOLDOWN_S + 0.1
            st, _ = ilf._guard_patrol_frame(
                rt, _PopupAdapterStub(), patrol, idle_frame, f_vision=vision, fd_vision=fd_pill,  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=counters, skip_zones=[], auto_eat=False, popup_state=state,
            )
            self.assertEqual((st, find_calls), ("ok", 3))

    def test_bank_rejoin_moves_forward_and_inward_without_turning_on_straight_and_stair_routes(self) -> None:
        import cv2

        for side in (-1, 1):
            for stair in (False, True):
                for distance, rejoin in [(d, r) for d in (80, 120) for r in (False, True)]:
                    with self.subTest(side=side, stair=stair, distance=distance, rejoin=rejoin):
                        world = _VirtualTileWorld(
                            {(0, y): "path" for y in range(0, -9, -1)},
                            start_xy=(side * distance / 100, -2.0), axe_equipped=True, route_style="line",
                        )
                        mask = np.zeros((720, 1280), dtype=np.uint8)
                        x = OX - side * distance
                        points = (
                            [(x + (35 if i % 2 else -35), 715 - i * 53) for i in range(16)]
                            if stair else [(x, 719), (x, 0)]
                        )
                        cv2.polylines(mask, [np.array(points, dtype=np.int32)], False, 255, 18)
                        frame = world.capture()
                        plan = plan_white_line_contour_2d(frame, line_mask=mask)
                        approach = ilf._ShoreApproachResult(
                            None, frame, ("right" if side > 0 else "left",), 1, -side * distance, 0, True,
                        )
                        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda *_: self.fail("unexpected yaw"))
                        # A stall on the bank sets this; otherwise the player stays between line and water.
                        patrol._bank_rejoin = rejoin
                        zones = [(300.0, 240.0, float("inf"))]
                        with patch.object(ilf, "_measure_ground_shift_px", return_value=(side * 48, 36)):
                            patrol.resume_from_shore(world, world, approach, lambda _: plan, zones)
                        if not rejoin:
                            self.assertEqual(world.key_holds, [])
                            self.assertEqual((world.wx, world.wy), (side * distance / 100, -2.0))
                            self.assertEqual(zones, [(300.0, 240.0, float("inf"))])
                            patrol.close(world)
                            continue
                        self.assertLess(world.wy, -2.0)
                        self.assertLess(abs(world.wx), distance / 100)
                        self.assertTrue(patrol.walking)
                        self.assertGreater(patrol.walk_seconds, 0)
                        self.assertEqual(zones, [(300 + side * 48, 276, float("inf"))])
                        self.assertEqual({code for code, _ in world.key_holds}, {ord("W"), ord("A" if side > 0 else "D")})
                        # Only forward remains held during the following frame.
                        x_after = world.wx
                        world.wait(0.12)
                        self.assertEqual(world.wx, x_after)
                        patrol.close(world)

    def test_bank_rejoin_recovers_before_lost_line_end_corner_or_excessive_offset(self) -> None:
        from dataclasses import replace

        base = LineContour2DPlan(
            found=True, at_dead_end=False, target_xy=(540, 300), preview_xy=(540, 200),
            dist_to_line_px=100, reach_px=400,
        )
        for plan in (
            replace(base, found=False), replace(base, at_dead_end=True), replace(base, reach_px=120),
            replace(base, dist_to_line_px=200), replace(base, target_xy=(540, 405), preview_xy=(440, 405)),
            replace(base, target_xy=(740, 300), preview_xy=(740, 200)),
        ):
            with self.subTest(plan=plan):
                world = _VirtualTileWorld({}, start_xy=(1, -2), axe_equipped=True, route_style="line")
                patrol = ilf._ContinuousLinePatrol()
                approach = ilf._ShoreApproachResult(None, world.capture(), ("right",), 1, -100, 0, True)
                plans = iter((plan, replace(base, dist_to_line_px=20)))
                patrol.resume_from_shore(world, world, approach, lambda _: next(plans), [])
                self.assertLess(world.wx, 1)
                self.assertEqual(world.wy, -2)
                self.assertFalse(patrol.walking)

    def test_shore_rays_use_the_same_ground_distance_for_both_aspect_ratios(self) -> None:
        for width in (1280, 1152):
            mask = np.zeros((720, width), dtype=np.uint8)
            mask[:361, :] = 255
            toward_fish = ilf._measure_shore_distance_px((640, 210), mask)
            forward = ilf._measure_shore_distance_along_keys(("forward",), mask)
            self.assertEqual(toward_fish, 120)
            self.assertEqual(forward, toward_fish)

    def test_far_preview_on_following_leg_does_not_veto_real_corner(self) -> None:
        from dataclasses import replace

        plan = replace(_corner_plan(125), far_preview_xy=(OX - 170, OY - 215), reach_px=450)
        self.assertAlmostEqual(white_line_corner_ahead_px(plan), 125)

    def test_staircase_corridor_classification_distinguishes_staircases_from_true_l_and_big_z_corners(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _draw(pts: list[tuple[int, int]]) -> np.ndarray:
            mask = np.zeros((720, 1280), dtype=np.uint8)
            cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, 18)
            return mask

        def _rot(pts: list[tuple[int, int]], yaw_deg: float) -> list[tuple[int, int]]:
            rad = math.radians(-yaw_deg)
            c, s = math.cos(rad), math.sin(rad)
            out: list[tuple[int, int]] = []
            for x, y in pts:
                gx = x - OX
                gy = (OY - y) / 0.75
                rx = gx * c + gy * s
                ry = -gx * s + gy * c
                out.append((int(round(OX + rx)), int(round(OY - ry * 0.75))))
            return out

        s11: list[tuple[int, int]] = []
        x, y = OX - 300, OY + 225
        for _ in range(10):
            s11.append((x, y))
            y -= 75
            s11.append((x, y))
            x += 100

        for yaw_deg, expected_corr in ((0.0, 40.0), (45.0, -7.0)):
            with self.subTest(stair="1x1", yaw_deg=yaw_deg):
                plan = plan_white_line_contour_2d(frame, line_mask=_draw(_rot(s11, yaw_deg)))
                self.assertTrue(plan.found)
                self.assertTrue(plan.staircase_like)
                assert plan.corridor_bearing_deg is not None
                self.assertAlmostEqual(plan.corridor_bearing_deg, expected_corr, delta=12.0)
                self.assertIsNone(white_line_corner_ahead_px(plan))

        # True 90-deg / 60-deg L-corners and 3-tile Z-bends must remain non-staircase corners (zero regression).
        for ahead in (140.0, 80.0, 20.0):
            with self.subTest(l_corner_ahead=ahead):
                plan = plan_white_line_contour_2d(frame, line_mask=_corner_mask(ahead, side=1, turn_deg=90.0))
                self.assertFalse(plan.staircase_like)
                seen = white_line_corner_ahead_px(plan)
                assert seen is not None
                self.assertAlmostEqual(seen, ahead, delta=8.0)

        zbend_big = [(OX, 719), (OX, OY - 80), (OX + 300, OY - 80), (OX + 300, OY - 380)]
        z_plan = plan_white_line_contour_2d(frame, line_mask=_draw(zbend_big))
        self.assertFalse(z_plan.staircase_like)
        z_ahead = white_line_corner_ahead_px(z_plan)
        assert z_ahead is not None
        self.assertAlmostEqual(z_ahead, 80.0, delta=8.0)

        straight = np.zeros((720, 1280), dtype=np.uint8)
        straight[:, OX - 9 : OX + 9] = 255
        self.assertFalse(plan_white_line_contour_2d(frame, line_mask=straight).staircase_like)

    def test_staircase_patrol_aligns_directly_and_walks_continuously_without_careful_braking(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda _b: None,
            release_key=lambda _code: None,
            wait=lambda _s, restore=False: None,
        )
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        patrol._cam_px_per_deg_samples = [18.0, 18.0, 18.0]

        # 1. Entering a 42-deg staircase with calibrated camera turns directly toward the corridor trend in one move.
        enter_plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=48.0,
            preview_bearing_deg=39.0,
            dist_to_line_px=18.0,
            reach_px=420.0,
            rear_px=1200,
            mask_px=12000,
            corridor_bearing_deg=42.0,
            staircase_like=True,
        )
        status, _ = patrol.step(
            runtime,
            adapter,
            frame,
            enter_plan,
            now=1.0,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        self.assertEqual(status, "pivoted")
        self.assertAlmostEqual(sum(cam), round(42.0 * ilf.STAIRCASE_DIRECT_TURN_FRACTION * 18.0), delta=5)

        # 2. Once aligned onto the staircase, zig-zag instantaneous bearings (> CAREFUL thresholds) do NOT release W
        # or jitter the camera while the corridor trend stays inside the deadband.
        cam.clear()
        aligned_plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=24.0,
            preview_bearing_deg=34.0,
            dist_to_line_px=25.0,
            reach_px=380.0,
            rear_px=1200,
            mask_px=12000,
            corridor_bearing_deg=4.5,
            staircase_like=True,
        )
        for i in range(4):
            status, _ = patrol.step(
                runtime,
                adapter,
                frame,
                aligned_plan,
                now=1.3 + i * 0.15,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=False,
            )
            self.assertEqual(status, "moved")
            self.assertTrue(patrol.walking)
        self.assertEqual(cam, [])
        self.assertTrue(should_white_line_sprint(walking=True, plan=aligned_plan, straight_ticks=patrol.straight_ticks))

    def test_straight_to_long_staircase_to_straight_glides_continuously_without_corner_stops(self) -> None:
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -3, -1)}
        x, y = 0, -2
        for _ in range(5):
            x += 1
            cells[(x, y)] = "path"
            y -= 1
            cells[(x, y)] = "path"
        for k in range(1, 4):
            cells[(x, y - k)] = "path"

        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        res = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 120, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=None,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "到达路线终点")
        self.assertGreaterEqual(world.wx, 4.0)
        self.assertLessEqual(world.wy, -6.5)
        self.assertFalse(any("先走到拐点再原地转向" in msg for msg in world.logs))

    def test_shore_approach_uses_walking_direction_stops_on_water_edge_and_rejects_oblique_slide(self) -> None:
        cells = {(0, y): "path" for y in range(0, -6, -1)}

        # 1. Player is already right next to the right bank (80 px), even though the oblique ray to the fish
        # reaches water at > 140 px -> 0 approach steps, but still performs one brief facing turn tap toward the water.
        wm_close = np.zeros((720, 1280), dtype=np.uint8)
        wm_close[140:620, 720:1240] = 255  # 80 px to the right of player (640, 450)
        oblique_fish = FishShadow(
            cx=820.0, cy=220.0, area_px=900, peak_contrast=74.0,
            box=(790, 200, 60, 40), dist_to_player=292.0, is_gold=False, source="ai_fish",
        )
        world1 = _VirtualTileWorld(cells, start_xy=(0.0, -2.0), axe_equipped=True, route_style="line")
        frame1 = world1.capture()
        turn_taps: list[tuple[tuple[str, ...], float]] = []
        orig_hold_fn = ilf._hold_keys_pulse

        def _rec_turn(ad, ks, dur: float) -> None:
            turn_taps.append((ks, dur))
            orig_hold_fn(ad, ks, dur)

        with patch.object(ilf, "_hold_keys_pulse", side_effect=_rec_turn):
            res1 = ilf._approach_shore_airwall(
                world1,
                world1,
                oblique_fish,
                frame1,
                detect_fish=lambda _f: [oblique_fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
                water_mask=wm_close,
            )
        self.assertTrue(res1.hit_airwall)
        self.assertEqual(res1.moved_pulses, 0)
        self.assertIs(res1.water_mask, wm_close)
        self.assertEqual(len(turn_taps), 1)
        self.assertIn("right", turn_taps[0][0])
        self.assertAlmostEqual(turn_taps[0][1], ilf.SHORE_FACE_TURN_PULSE_S)

        # 1b. Already at edge AND target is straight ahead -> 0 turn taps needed.
        wm_front = np.zeros((720, 1280), dtype=np.uint8)
        wm_front[120:390, 480:800] = 255  # 60 px straight ahead of player (640, 450)
        front_fish = FishShadow(
            cx=650.0, cy=250.0, area_px=900, peak_contrast=74.0,
            box=(620, 230, 60, 40), dist_to_player=200.0, is_gold=False, source="ai_fish",
        )
        front_taps: list[tuple[tuple[str, ...], float]] = []
        with patch.object(ilf, "_hold_keys_pulse", side_effect=lambda ad, ks, dur: front_taps.append((ks, dur))):
            res1b = ilf._approach_shore_airwall(
                world1,
                world1,
                front_fish,
                frame1,
                detect_fish=lambda _f: [front_fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
                water_mask=wm_front,
            )
        self.assertTrue(res1b.hit_airwall)
        self.assertEqual(res1b.moved_pulses, 0)
        self.assertEqual(front_taps, [])

        # 2. One step reaches the water edge (150 px -> 80 px): stops immediately after 1 step with 0 wall-grind pulses.
        wm_far = np.zeros((720, 1280), dtype=np.uint8)
        wm_far[140:620, 790:1240] = 255  # 150 px to the right
        seg_calls = 0

        def _seg_once(_f: np.ndarray) -> InlandSegResult:
            nonlocal seg_calls
            seg_calls += 1
            return InlandSegResult(
                white_line_mask=np.zeros((720, 1280), dtype=np.uint8),
                water_mask=wm_close,
                white_line_px=0,
                water_px=int(np.count_nonzero(wm_close)),
            )

        world2 = _VirtualTileWorld(cells, start_xy=(0.0, -2.0), axe_equipped=True, route_style="line")
        pulses_held: list[float] = []
        orig_hold = ilf._hold_keys_pulse

        def _rec_hold(ad, ks, dur: float) -> None:
            pulses_held.append(dur)
            orig_hold(ad, ks, dur)

        right_fish = FishShadow(
            cx=960.0, cy=410.0, area_px=900, peak_contrast=74.0,
            box=(930, 390, 60, 40), dist_to_player=322.0, is_gold=False, source="ai_fish",
        )
        with (
            patch.object(ilf, "_hold_keys_pulse", side_effect=_rec_hold),
            patch.object(ilf, "_measure_ground_shift_px", return_value=(-68.0, 0.0)),
        ):
            res2 = ilf._approach_shore_airwall(
                world2,
                world2,
                right_fish,
                world2.capture(),
                detect_fish=lambda _f: [right_fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
                water_mask=wm_far,
                segment_frame=_seg_once,
            )
        self.assertTrue(res2.hit_airwall)
        self.assertEqual(res2.moved_pulses, 1)
        self.assertEqual(len(pulses_held), 1)
        self.assertIsNotNone(res2.water_mask)

        # 3. Oblique shoreline air-wall slide: pressing left expects ground +x shift, so tangential slide (2, 22)
        # has forward progress 2 px < SHORE_AIRWALL_STALL_PX and stops after 1 confirming stall (not 5 pulses).
        left_fish = FishShadow(
            cx=340.0, cy=360.0, area_px=900, peak_contrast=74.0,
            box=(310, 340, 60, 40), dist_to_player=316.0, is_gold=False, source="ai_fish",
        )
        world3 = _VirtualTileWorld(cells, start_xy=(0.0, -2.0), axe_equipped=True, route_style="line")
        slide_shifts = iter([(60.0, 0.0), (2.0, 22.0), (1.0, 20.0)])
        slide_pulses = 0

        def _count_hold(ad, ks, dur: float) -> None:
            nonlocal slide_pulses
            slide_pulses += 1
            orig_hold(ad, ks, dur)

        with (
            patch.object(ilf, "_hold_keys_pulse", side_effect=_count_hold),
            patch.object(ilf, "_measure_ground_shift_px", side_effect=lambda _a, _b: next(slide_shifts, (0.0, 0.0))),
        ):
            res3 = ilf._approach_shore_airwall(
                world3,
                world3,
                left_fish,
                world3.capture(),
                detect_fish=lambda _f: [left_fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
            )
        self.assertTrue(res3.hit_airwall)
        self.assertEqual(res3.moved_pulses, 1)
        self.assertEqual(slide_pulses, 2)

    def test_decoupled_heading_keeps_camera_parallel_and_uses_ad_trim_when_offset_on_bank(self) -> None:
        cells = {(0, y): "path" for y in range(0, -8, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.9, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        cam_moves: list[int] = []
        res = _run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 80, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=None,
            on_camera=lambda dx: cam_moves.append(int(dx)),
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "到达路线终点")
        # White line is vertical (heading ~0°): camera must NOT twist toward the line and overshoot;
        # A/D lateral trim slides the player smoothly back onto the line while walking parallel.
        self.assertEqual(cam_moves, [])
        self.assertAlmostEqual(world.camera_yaw_deg, 0.0, delta=0.5)
        self.assertLessEqual(abs(world.wx), 0.18)
        self.assertLessEqual(world.wy, -5.0)

    def test_confirmed_right_angle_corner_turns_90_degrees_in_one_step_when_calibrated(self) -> None:
        cells = {
            **{(0, y): "path" for y in range(0, -6, -1)},
            **{(x, -5): "path" for x in range(1, 7)},
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        pivots = 0
        orig_step = ilf._ContinuousLinePatrol.step

        def _calibrated_step(patrol_self, runtime, adapter, frame, plan, **kw):
            nonlocal pivots
            if not patrol_self._cam_px_per_deg_samples:
                patrol_self._cam_px_per_deg_samples = [17.2, 17.2, 17.2]
            out = orig_step(patrol_self, runtime, adapter, frame, plan, **kw)
            if out[0] == "pivoted":
                pivots += 1
            return out

        with patch.object(ilf._ContinuousLinePatrol, "step", _calibrated_step):
            res = _run_world(
                world,
                params={"route_end_mode": "stop", "max_grid_steps": 80, "no_catch_stop_minutes": 0},
                fish_detector_fn=lambda _f: [],
                aim_side_effect=None,
            )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "到达路线终点")
        self.assertEqual(pivots, 1)
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=4.0)
        self.assertGreater(world.wx, 4.0)
        self.assertLessEqual(abs(world.wy + 5.0), 0.18)

    def test_staircase_offset_keeps_camera_diagonal_and_recenters_with_ad_without_yaw_drift(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        s11: list[tuple[int, int]] = []
        x, y = OX - 300, OY + 225
        for _ in range(10):
            s11.append((x, y))
            y -= 75
            s11.append((x, y))
            x += 100
        rad = math.radians(-45.0)
        c, s = math.cos(rad), math.sin(rad)
        shifted_pts = [
            (
                int(round(OX + ((px - OX) * c + ((OY - py) / 0.75) * s - 80.0))),
                int(round(OY - (-(px - OX) * s + ((OY - py) / 0.75) * c) * 0.75)),
            )
            for px, py in s11
        ]
        mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.polylines(mask, [np.array(shifted_pts, dtype=np.int32)], False, 255, 18)
        plan = plan_white_line_contour_2d(frame, line_mask=mask)
        self.assertTrue(plan.found)
        self.assertTrue(plan.staircase_like)
        assert plan.line_heading_deg is not None
        self.assertLessEqual(abs(plan.line_heading_deg), 6.0)
        self.assertLessEqual(plan.signed_lateral_px, -65.0)

        # Patrol step holds W + overlays left (A) without rotating camera yaw.
        cam: list[int] = []
        pressed_keys: list[str] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda name: SimpleNamespace(kind="key", code=name)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda b: pressed_keys.append(str(b.code)),
            release_key=lambda _code: None,
            wait=lambda _s, restore=False: None,
        )
        status, _ = patrol.step(
            runtime,
            adapter,
            frame,
            plan,
            now=1.0,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        self.assertEqual(status, "moved")
        self.assertTrue(patrol.walking)
        self.assertEqual(cam, [])
        self.assertIn("left", pressed_keys)

    def test_bank_side_offset_is_kept_until_the_walk_stalls(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []
        rt = SimpleNamespace(log=lambda message, **_kw: logs.append(str(message)))
        bank = LineContour2DPlan(found=True, at_dead_end=False, line_heading_deg=0.0,
                                 signed_lateral_px=-150.0, water_side=1)
        patrol = ilf._ContinuousLinePatrol()
        # Line on the left, water on the right: the player is on the bank, so no strafing back.
        self.assertTrue(patrol._bank_slack(rt, frame, bank, None))  # type: ignore[arg-type]
        # Water beyond the line, an unknown water side, water blocking ahead, or too far from the line: rejoin as before.
        for plan in (replace(bank, water_side=-1), replace(bank, water_side=0),
                     replace(bank, water_ahead=True),
                     replace(bank, signed_lateral_px=-ilf.BANK_SLACK_MAX_LATERAL_PX - 1)):
            self.assertFalse(patrol._bank_slack(rt, frame, plan, None))  # type: ignore[arg-type]
        with patch.object(ilf, "_measure_bank_motion", return_value=(0.0, 30.0)):
            self.assertTrue(patrol._bank_slack(rt, frame, bank, frame))  # type: ignore[arg-type]
        # Night, snow or sprint blur can make the frame pair unreadable: not a stall.
        with patch.object(ilf, "_measure_bank_motion", return_value=None):
            for _ in range(3):
                self.assertTrue(patrol._bank_slack(rt, frame, bank, frame))  # type: ignore[arg-type]
        self.assertFalse(any("前进受阻" in line for line in logs), logs)
        # Already on the line: nothing to trim, and no stall check.
        with patch.object(ilf, "_measure_bank_motion", return_value=(0.0, 0.0)):
            for _ in range(3):
                self.assertFalse(patrol._bank_slack(rt, frame, replace(bank, signed_lateral_px=-10.0), frame))  # type: ignore[arg-type]
        self.assertFalse(patrol._bank_rejoin)
        with patch.object(ilf, "_measure_bank_motion", return_value=(0.0, 2.0)):
            self.assertTrue(patrol._bank_slack(rt, frame, bank, frame))  # type: ignore[arg-type]
            self.assertFalse(patrol._bank_slack(rt, frame, bank, frame))  # type: ignore[arg-type]
        self.assertTrue(any("前进受阻" in line for line in logs), logs)
        # Once stalled, keep returning until the player is back on the line.
        self.assertFalse(patrol._bank_slack(rt, frame, replace(bank, signed_lateral_px=-60.0), None))  # type: ignore[arg-type]
        self.assertFalse(patrol._bank_slack(rt, frame, replace(bank, signed_lateral_px=-10.0), None))  # type: ignore[arg-type]
        self.assertTrue(patrol._bank_slack(rt, frame, bank, None))  # type: ignore[arg-type]
        self.assertEqual(patrol._compute_lateral_trim(0.0, on_staircase=False, tick_s=0.2,
                                                      careful=False, from_rest=False)[0], None)

    def test_measure_bank_motion_tracks_fast_vertical_shift_past_static_player(self) -> None:
        rng = np.random.default_rng(7)
        bg = np.full((720, 1280, 3), 180, dtype=np.uint8)
        # Scattered snow/grass patches + bright vertical white line.
        for _ in range(180):
            x, y = int(rng.integers(200, 1080)), int(rng.integers(0, 720))
            bg[max(0, y - 6) : y + 6, max(0, x - 6) : x + 6] = int(rng.integers(40, 120))
        bg[:, 480:496] = 250
        f1 = bg.copy()
        f2 = np.roll(bg, 56, axis=0)
        # Stationary player sprite in the middle (must not pull motion estimate to 0).
        for f in (f1, f2):
            f[320:480, 590:690] = (30, 30, 30)
        moved = ilf._measure_bank_motion(f1, f2)
        self.assertIsNotNone(moved)
        assert moved is not None
        self.assertGreater(math.hypot(*moved), 45.0)
        still = ilf._measure_bank_motion(f1, f1.copy())
        self.assertIsNotNone(still)
        assert still is not None
        self.assertLess(math.hypot(*still), 1.0)
        self.assertIsNone(ilf._measure_bank_motion(np.zeros_like(f1), np.zeros_like(f1)))

    def test_detect_water_ahead_blocks_bank_slack_only_when_river_is_in_front(self) -> None:
        # Parallel shore on the right (x >= 700 in 1280x720): clear straight ahead.
        wm = np.zeros((288, 480), dtype=np.uint8)
        wm[:, int(round(700 * 480 / 1280)) :] = 255
        self.assertFalse(ilf.detect_water_ahead(wm))
        # Pond corner curving in front of player (y in 250..410, x >= 580): blocked ahead.
        wm[int(round(250 * 288 / 720)) : int(round(410 * 288 / 720)), int(round(580 * 480 / 1280)) :] = 255
        self.assertTrue(ilf.detect_water_ahead(wm))
        self.assertFalse(ilf.detect_water_ahead(None))

    def test_predictive_cast_band_fills_mid_lower_sides_and_uses_full_ellipse_at_shore(self) -> None:
        side_mid = FishShadow(1140.0, 420.0, 900, 75.0, (1110, 400, 60, 40), 500.0)
        far_edge = FishShadow(1230.0, 520.0, 900, 75.0, (1200, 500, 60, 40), math.hypot(590.0, 100.0))
        far_top = FishShadow(911.0, 228.0, 900, 75.0, (881, 208, 60, 40), 332.0)

        # Far mid-lower edge fish passes predictive filter but stays outside legacy 560px circle.
        self.assertEqual(filter_castable_inland_fishes([far_edge], direct_cast=True), [far_edge])
        self.assertEqual(filter_castable_inland_fishes([far_edge], direct_cast=False), [])

        # Patrol with shore approach fills mid-lower sides edge-to-edge; legacy clips at 395px.
        self.assertTrue(is_ready_to_cast_inland(side_mid, approach_shore=True, direct_cast=True))
        self.assertTrue(is_ready_to_cast_inland(far_edge, approach_shore=True, direct_cast=True))
        self.assertFalse(is_ready_to_cast_inland(side_mid, approach_shore=True, direct_cast=False))

        # At shore (no sideways step), full dual-bank outer arc applies: side_mid passes, far_top fails.
        self.assertTrue(is_ready_to_cast_inland(side_mid, at_shore=True, direct_cast=True))
        self.assertFalse(is_ready_to_cast_inland(side_mid, at_shore=True, direct_cast=False))
        self.assertFalse(is_ready_to_cast_inland(far_top, at_shore=True, direct_cast=True))

        # A/B split: begin_flick(..., pond_motion=False) leaves pond_motion disabled for classic flick_cast.
        tracker = CoastalAdaptiveTracker()
        rt = SimpleNamespace(log=lambda *a, **kw: None)
        tracker.begin_flick(rt, "pond", pond_motion=False)  # type: ignore[arg-type]
        self.assertIsNone(tracker._flick_trial.pond_motion)  # type: ignore[union-attr]
        tracker.begin_flick(rt, "pond", pond_motion=True)  # type: ignore[arg-type]
        self.assertIsNotNone(tracker._flick_trial.pond_motion)  # type: ignore[union-attr]

    def test_resume_from_shore_skips_tiny_offset_and_return_caps_at_away_distance(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        angled_stair = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=-30.0,
            preview_bearing_deg=-34.0,
            seed_xy=(568.0, 364.0),
            target_xy=(518.0, 294.0),
            preview_xy=(452.0, 237.0),
            dist_to_line_px=78.0,
            reach_px=540.0,
            corridor_bearing_deg=-50.0,
            staircase_like=True,
            line_heading_deg=-50.0,
            signed_lateral_px=84.0,
        )
        # 1. Tiny 18px approach right before an angled staircase: resume_from_shore must NOT walk left off-line.
        world = _VirtualTileWorld({}, start_xy=(0.18, -2.0), axe_equipped=True, route_style="line")
        patrol = ilf._ContinuousLinePatrol()
        tiny_approach = ilf._ShoreApproachResult(None, frame, ("right",), 1, -18.0, 0.0, True)
        patrol.resume_from_shore(world, world, tiny_approach, lambda _: angled_stair, [])
        self.assertEqual(world.key_holds, [])
        self.assertAlmostEqual(world.wx, 0.18, delta=1e-6)

        # 2. Larger 60px approach with persistent dist_to_line_px=78px (bend ahead): _return_to_white_line
        # must cap total return displacement at ~away_px + 20px instead of pulsing 3+ times into grass.
        pulses: list[float] = []
        rt = SimpleNamespace(stopped=False, capture=lambda: frame, sleep=lambda _s: None)
        ad = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda name: SimpleNamespace(kind="key", code=name)),
            check=lambda: None,
            _down=lambda _b: None,
            release_key=lambda _code: None,
            wait=lambda s, restore=False: pulses.append(float(s)),
        )
        med_approach = ilf._ShoreApproachResult(None, frame, ("right",), 2, -60.0, 0.0, True)
        with patch.object(ilf, "_measure_ground_shift_px", return_value=(45.0, 0.0)):
            ilf._return_to_white_line(
                rt,  # type: ignore[arg-type]
                ad,  # type: ignore[arg-type]
                med_approach,
                plan_line_fn=lambda _: angled_stair,
                skip_zones=[],
                observation=(frame, angled_stair),
            )
        # 45px per pulse reaches budget (60+20=80px) in 2 pulses instead of looping all 4 pulses.
        self.assertLessEqual(len(pulses), 2)

    def test_vitality_ocr_is_throttled_during_pivoting(self) -> None:
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        find_calls = 0
        rt = _PopupReplayRuntime(lambda: idle_frame, lambda **_kw: [])

        def _find_text(*_a: object, **_kw: object) -> None:
            nonlocal find_calls
            find_calls += 1
            return None

        patrol = ilf._ContinuousLinePatrol()
        patrol.walking = False
        patrol.pivoting = True
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        state = ilf._PatrolPopupState()
        mono = [100.0]
        with (
            patch.object(ilf.task_time, "monotonic", side_effect=lambda: mono[0]),
            patch.object(rt, "find_text", side_effect=_find_text),
        ):
            for _ in range(6):
                st, _ = ilf._guard_patrol_frame(
                    rt,  # type: ignore[arg-type]
                    _PopupAdapterStub(),  # type: ignore[arg-type]
                    patrol,
                    idle_frame,
                    f_vision=vision,  # type: ignore[arg-type]
                    fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    counters=counters,
                    skip_zones=[],
                    auto_eat=False,
                    popup_state=state,
                )
                self.assertEqual(st, "ok")
                mono[0] += 0.15
            self.assertEqual(find_calls, 1)

    def test_staircase_direct_turn_after_pause_and_flip_escape(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam: list[int] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, _dy=0: cam.append(int(dx)))
        patrol._cam_px_per_deg_samples = [11.0, 11.0, 11.0]
        patrol._last_step_at = 1.0  # Simulate > CORNER_PAUSE_S pause after fishing.
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda name: SimpleNamespace(kind="key", code=name)),
            check=lambda: None,
            foreground=lambda: True,
            _down=lambda _b: None,
            release_key=lambda _code: None,
            wait=lambda _s, restore=False: None,
        )
        stair_plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=-30.0,
            preview_bearing_deg=-34.0,
            dist_to_line_px=40.0,
            reach_px=520.0,
            corridor_bearing_deg=-50.0,
            staircase_like=True,
            line_heading_deg=-50.0,
            signed_lateral_px=20.0,
        )
        status, _ = patrol.step(
            runtime, adapter, frame, stair_plan,
            now=10.0, align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False,
        )
        self.assertEqual(status, "pivoted")
        # Direct calibrated sweep (~-50 * 0.92 * 11 = -506 px) fires immediately even after a fishing pause.
        self.assertLessEqual(sum(cam), -450)

        # Next tick oscillates slightly (+10 deg) past zero: single small flip breaks out into walking.
        cam.clear()
        small_flip = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=10.0,
            preview_bearing_deg=10.0,
            dist_to_line_px=20.0,
            reach_px=520.0,
            corridor_bearing_deg=10.0,
            staircase_like=True,
            line_heading_deg=10.0,
            signed_lateral_px=10.0,
        )
        status2, _ = patrol.step(
            runtime, adapter, frame, small_flip,
            now=10.2, align_camera=True, loop_at_end=True, has_fish_candidate=False, enable_sprint=False,
        )
        self.assertEqual(status2, "moved")
        self.assertFalse(patrol.pivoting)

    def test_corner_departure_rescues_outside_pond_fish_and_chains_at_shore(self) -> None:
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[60:520, 100:540] = 255  # Adjacent pond on the left (100px from white line at x=640)
        left_corner_fish = FishShadow(
            cx=254.0, cy=227.0, area_px=1400, peak_contrast=89.0,
            box=(224, 197, 60, 60), dist_to_player=431.0,
        )
        # Normal straight-line patrol waits to get closer.
        self.assertFalse(is_ready_to_cast_inland(left_corner_fish, water_mask=water))
        # Turning RIGHT (+45 deg) away from the left pond rescues the fish before the camera swings away.
        self.assertTrue(
            is_ready_to_cast_inland(left_corner_fish, water_mask=water, corner_turn_deg=45.0, approach_shore=True)
        )
        # Turning LEFT (-45 deg) toward the fish does NOT need early rescue; walking brings us closer.
        self.assertFalse(
            is_ready_to_cast_inland(left_corner_fish, water_mask=water, corner_turn_deg=-45.0, approach_shore=True)
        )
        # Without shore approach, do not widen cast distance.
        self.assertFalse(
            is_ready_to_cast_inland(left_corner_fish, water_mask=water, corner_turn_deg=45.0, approach_shore=False)
        )
        # Standing already at shore chains a close upper-pond fish (cy=210, dist=310).
        high_near_fish = FishShadow(
            cx=430.0, cy=210.0, area_px=1200, peak_contrast=88.0,
            box=(400, 185, 60, 50), dist_to_player=310.0,
        )
        self.assertFalse(is_ready_to_cast_inland(high_near_fish, water_mask=water))
        self.assertTrue(is_ready_to_cast_inland(high_near_fish, water_mask=water, at_shore=True))
        # Tightened top-edge corner (>=175) & at-shore chain (<=335, >=200) reject out-of-range far fish.
        top_edge_corner = FishShadow(cx=254.0, cy=152.0, area_px=1200, peak_contrast=88.0, box=(224, 127, 60, 50), dist_to_player=363.0)
        self.assertFalse(is_ready_to_cast_inland(top_edge_corner, water_mask=water, corner_turn_deg=45.0, approach_shore=True))
        far_chain_fish = FishShadow(cx=340.0, cy=225.0, area_px=1200, peak_contrast=88.0, box=(310, 200, 60, 50), dist_to_player=365.0)
        self.assertFalse(is_ready_to_cast_inland(far_chain_fish, water_mask=water, at_shore=True))

    def test_preferred_side_sign_never_lets_rear_arm_hijack_forward_leg(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Character stands 80px left of a dead-straight vertical road going up ahead (bearing ~ +18 deg),
        # with the previous staircase leg trailing off behind-left (bearing ~ -100 deg).
        cv2.line(mask, (OX + 80, 0), (OX + 80, OY + 10), 255, 18)
        cv2.polylines(
            mask,
            [np.array([(OX + 80, OY + 10), (OX - 40, OY + 40), (OX - 160, OY + 85), (OX - 320, OY + 120)], dtype=np.int32)],
            False,
            255,
            18,
        )
        plan = plan_white_line_contour_2d(frame, line_mask=mask, preferred_side_sign=-1)
        self.assertTrue(plan.found)
        self.assertGreater(plan.bearing_deg, 0.0)
        self.assertLess(abs(plan.bearing_deg), 35.0)
        self.assertIsNotNone(plan.line_heading_deg)
        assert plan.line_heading_deg is not None
        self.assertLess(abs(plan.line_heading_deg), 10.0)


class InlandPipelineTests(unittest.TestCase):
    def test_pipeline_optimizations_vitality_pitch_seed_confirm_post_ripple_and_telemetry(self) -> None:
        from collections import Counter
        from obsyc.agent import telemetry as telemetry_mod
        from obsyc.agent.fishing_shared import CastCaught, CastEscaped
        from obsyc.agent.time_budget import TimeBudget

        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full((720, 1280), 255, dtype=np.uint8)
        seg_ok = InlandSegResult(np.zeros_like(water), water, 0, water.size)
        target = FishShadow(590.0, 404.0, 400, 75.0, (570, 389, 40, 30), 80.0, False, "ai_fish")
        far_f = FishShadow(1060.0, 350.0, 900, 75.0, (1020, 325, 80, 50), 420.0, False, "ai_fish")

        def _rt(cap=None, *, sleep=None, log=None):
            return SimpleNamespace(
                stopped=False, controller=object(), capture_vertical_scale=1.0,
                capture=cap or (lambda: f0), sleep=sleep or (lambda _s: None),
                log=log or (lambda *_a, **_kw: None), find_text=lambda *_a, **_kw: None,
            )

        # 1. Constants & 2-step fast restore_pitch_quick.
        self.assertEqual(
            (ilf.VITALITY_OCR_INTERVAL_S, ilf.SHORE_APPROACH_SETTLE_S, ilf.MAX_CHAINED_SCHOOL_CATCHES, ilf.PIVOT_SETTLE_S, ilf.PIVOT_ONE_SHOT_SETTLE_S, ilf.FLICK_CHAIN_INTERVAL_S, ilf.FLICK_CHAIN_MIN_WAIT_S),
            (30.0, 0.055, 8, 0.065, 0.10, 0.045, 0.015),
        )
        q_moves, q_sleeps = [], []
        ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, dy: q_moves.append((dx, dy)) or True).restore_pitch_quick(_rt(sleep=q_sleeps.append), _PopupAdapterStub())  # type: ignore[arg-type]
        self.assertEqual((q_moves, q_sleeps), ([(0, 270), (0, 270)], [0.015, 0.015, 0.025]))

        # 2. _approach_shore_airwall skips redundant 60ms settle+recapture when seg_now is valid;
        # _approach_water_bank_side skips 80ms settle on hit_airwall; resume_from_shore reuses initial_frame.
        ap_caps, ap_sleeps, seg_cnt = [0], [], [0]
        plan_ok = LineContour2DPlan(found=True, bearing_deg=0.0, preview_bearing_deg=0.0, dist_to_line_px=90.0, reach_px=300.0, rear_px=1000, mask_px=5000, at_dead_end=False)
        with (
            patch.object(ilf, "_hold_keys_pulse"),
            patch.object(ilf, "_measure_ground_shift_px", return_value=(40.0, 0.0)),
            patch.object(ilf, "_effective_shore_distance_px", side_effect=[180.0, 80.0]),
        ):
            ilf._approach_shore_airwall(
                _rt(lambda: (ap_caps.__setitem__(0, ap_caps[0] + 1), f0)[1], sleep=ap_sleeps.append),  # type: ignore[arg-type]
                _PopupAdapterStub(), target, f0, detect_fish=lambda _f: [target],  # type: ignore[arg-type]
                plan_line_fn=lambda _f: plan_ok, target_quality="all", skip_zones=[],
                water_mask=water, segment_frame=lambda _f: (seg_cnt.__setitem__(0, seg_cnt[0] + 1), seg_ok)[1],
                detect_fish_with_water=lambda _f, _w: [target],
            )
        self.assertEqual((ap_caps[0], seg_cnt[0], ap_sleeps), (1, 1, [ilf.SHORE_APPROACH_SETTLE_S]))

        wb_sleeps = []
        with patch.object(ilf, "_hold_keys_pulse"), patch.object(ilf, "_measure_ground_shift_px", return_value=(0.0, 0.0)):
            ilf._approach_water_bank_side(
                _rt(sleep=wb_sleeps.append), _PopupAdapterStub(), target, f0, water_side=1,  # type: ignore[arg-type]
                detect_fish=lambda _f: [target], target_quality="all", skip_zones=[], water_mask=water,
            )
        self.assertEqual(wb_sleeps, [ilf.SHORE_APPROACH_SETTLE_S, ilf.SHORE_APPROACH_SETTLE_S])

        rs_caps, rs_seg_used, rs_fb = [0], [0], [0]
        ap_res = ilf._ShoreApproachResult(target, f0, ("left",), 1, 20.0, 0.0, True, water_mask=water)
        ilf._ContinuousLinePatrol().resume_from_shore(
            _rt(lambda: (rs_caps.__setitem__(0, rs_caps[0] + 1), f0)[1]), _PopupAdapterStub(),  # type: ignore[arg-type]
            ap_res, lambda _f: self.fail("should reuse initial_seg"), [],
            initial_frame=f0, initial_seg=seg_ok,
            plan_line_with_seg=lambda _f, s: (rs_seg_used.__setitem__(0, rs_seg_used[0] + int(s is seg_ok)), plan_ok)[1],
        )
        # F1 + R2: white-line mode falls back to full CV plan_line_fn on broken initial_seg,
        # while water_edge mode (allow_cv_fallback=False / water_edge_mode=True) never double-calls _plan_frame.
        plan_broken = LineContour2DPlan(found=False, bearing_deg=0.0, preview_bearing_deg=0.0, dist_to_line_px=999.0, reach_px=0.0, rear_px=0, mask_px=0, at_dead_end=False)
        ilf._ContinuousLinePatrol().resume_from_shore(
            _rt(), _PopupAdapterStub(), ap_res,  # type: ignore[arg-type]
            lambda _f: (rs_fb.__setitem__(0, rs_fb[0] + 1), plan_ok)[1], [],
            initial_frame=f0, initial_seg=seg_ok, plan_line_with_seg=lambda _f, _s: plan_broken,
        )
        we_fb = [0]
        patrol_we = ilf._ContinuousLinePatrol()
        patrol_we.water_edge_mode = True
        with patch.object(ilf, "_return_to_white_line") as ret_mock:
            patrol_we.resume_from_shore(
                _rt(), _PopupAdapterStub(), ap_res,  # type: ignore[arg-type]
                lambda _f: (we_fb.__setitem__(0, we_fb[0] + 1), plan_ok)[1], [],
                initial_frame=f0, initial_seg=seg_ok, plan_line_with_seg=lambda _f, _s: plan_broken,
            )
            self.assertEqual(ret_mock.call_count, 1)
        f1_ret = np.full((720, 1280, 3), 33, dtype=np.uint8)
        with patch.object(ilf, "_hold_keys_pulse"):
            ilf._return_to_white_line(
                _rt(lambda: f1_ret), _PopupAdapterStub(), ap_res,  # type: ignore[arg-type]
                plan_line_fn=lambda img: (we_fb.__setitem__(0, we_fb[0] + int(img is f0)), plan_ok)[1],
                skip_zones=[], initial_frame=f0, initial_seg=seg_ok,
                plan_line_with_seg=lambda _f, _s: plan_broken, allow_cv_fallback=False,
            )
        self.assertEqual((rs_caps[0], rs_seg_used[0], rs_fb[0], we_fb[0]), (0, 1, 1, 0))

        # 2b. Round 24 F2: _approach_shore_airwall forwards bank_aware=True to land-barrier & readiness checks.
        ba_calls: list[tuple[str, bool]] = []
        alt_fish = FishShadow(400.0, 404.0, 400, 75.0, (380, 389, 40, 30), 240.0, False, "ai_fish")
        with (
            patch.object(ilf, "_hold_keys_pulse"),
            patch.object(ilf, "_measure_ground_shift_px", return_value=(40.0, 0.0)),
            patch.object(ilf, "_effective_shore_distance_px", side_effect=[180.0, 80.0]),
            patch.object(ilf, "is_fish_separated_by_land_barrier", side_effect=lambda _f, _w, *, bank_aware=False: (ba_calls.append(("barrier", bank_aware)), True)[1]),
            patch.object(ilf, "is_ready_to_cast_inland", side_effect=lambda _f, **_kw: (ba_calls.append(("ready", bool(_kw.get("bank_aware", False)))), True)[1]),
        ):
            ap_ba = ilf._approach_shore_airwall(
                _rt(), _PopupAdapterStub(), target, f0, detect_fish=lambda _f: [target, alt_fish],  # type: ignore[arg-type]
                plan_line_fn=lambda _f: plan_ok, target_quality="all", skip_zones=[],
                water_mask=water, segment_frame=lambda _f: seg_ok,
                detect_fish_with_water=lambda _f, _w: [target, alt_fish], bank_aware=True,
            )
        self.assertEqual((ap_ba.target, ba_calls), (alt_fish, [("barrier", True), ("ready", True)]))

        # 3. _make_locked_aim_fish_detector seeded water mask reuses on diff<=6.0 and refreshes on diff>6.0.
        seg_aim = [0]
        with patch.object(ilf, "detect_inland_fish_shadows", return_value=[]):
            det_s = ilf._make_locked_aim_fish_detector(
                lambda _i: (seg_aim.__setitem__(0, seg_aim[0] + 1), seg_ok)[1],
                seed_frame=f0, seed_water_mask=water,
            )
            det_s(f0)
            self.assertEqual(seg_aim[0], 0)
            det_s(np.full((720, 1280, 3), 20, dtype=np.uint8))
            self.assertEqual(seg_aim[0], 1)

        # 4. _confirm_inland_fish elapsed-aware stationary vs walking wait (including stopped_at deduction after sprint exit).
        with patch.object(ilf.task_time, "monotonic", return_value=10.03):
            sl_stat, sl_walk, sl_walk_deduct = [], [], []
            ilf._confirm_inland_fish(_rt(sleep=sl_stat.append), target, lambda _f: [target], target_quality="all", skip_zones=[], frame_at=10.0, was_walking=False)  # type: ignore[arg-type]
            ilf._confirm_inland_fish(_rt(sleep=sl_walk.append), target, lambda _f: [target], target_quality="all", skip_zones=[], frame_at=10.0, was_walking=True)  # type: ignore[arg-type]
            ilf._confirm_inland_fish(_rt(sleep=sl_walk_deduct.append), target, lambda _f: [target], target_quality="all", skip_zones=[], frame_at=9.95, was_walking=True, stopped_at=9.99)  # type: ignore[arg-type]
        self.assertEqual((round(sl_stat[0], 3), round(sl_walk[0], 3), round(sl_walk_deduct[0], 3)), (0.015, 0.045, 0.015))

        # 5. Post-ripple >=12.5s away check + frame-bound non-due brief ripple reset + flick 65px bobber guard.
        for mode_p, exp_ret in (("away", True), ("ripple", False), ("gold", False), ("weak", False)):
            r_it = iter([True, True, True] if mode_p == "ripple" else [True, False, False, False, False, False])
            weak_fn = (lambda _f, _w: [FishShadow(680, 350, 300, 18.0, (660, 330, 40, 40), 120)]) if mode_p == "weak" else None
            with patch.object(ilf, "detect_inland_bobber_ripple", side_effect=lambda *_a: next(r_it, mode_p == "ripple")):
                chk_p, _ = ilf._make_inland_escape_checker(
                    lambda _f: [far_f], (674, 345), segment_frame=lambda _f: seg_ok,
                    detect_fish_with_water=lambda _f, _w: [far_f], detect_weak_fish=weak_fn,
                    gold_target=(mode_p == "gold"),
                )
                self.assertFalse(chk_p(np.full((720, 1280, 3), 10, dtype=np.uint8), 1.5, 0.0))
                fired = any(chk_p(np.full((720, 1280, 3), (i + 2) * 17, dtype=np.uint8), 12.6 + i * 0.7, 0.0) for i in range(5))
            self.assertEqual(fired, exp_ret)

        brief_seen: list[int] = []
        def _frame_bound_ripple(img, _w, _c):
            v = int(img[0, 0, 0])
            brief_seen.append(v)
            return v in (10, 99)
        with patch.object(ilf, "detect_inland_bobber_ripple", side_effect=_frame_bound_ripple):
            chk_br, _ = ilf._make_inland_escape_checker(
                lambda _f: [far_f], (674, 345), segment_frame=lambda _f: seg_ok, detect_fish_with_water=lambda _f, _w: [far_f],
            )
            self.assertFalse(chk_br(np.full((720, 1280, 3), 10, dtype=np.uint8), 1.5, 0.0))
            for val, tb in ((20, 12.6), (30, 13.3), (99, 13.5), (40, 14.0), (50, 14.7)):
                self.assertFalse(chk_br(np.full((720, 1280, 3), val, dtype=np.uint8), tb, 0.0))
        self.assertIn(99, brief_seen)  # Proves non-due 13.5s frame actually ran lightweight ripple check

        bob_logs: list[str] = []
        near_f = FishShadow(680.0, 350.0, 400, 75.0, (660, 335, 40, 30), 120.0, False, "ai_fish")
        with (
            patch.object(ilf, "detect_inland_bobber", return_value=(581, 371)),
            patch.object(ilf, "detect_inland_bobber_ripple", return_value=False),
        ):
            chk_b, _ = ilf._make_inland_escape_checker(lambda _f: [near_f], (674, 345), segment_frame=lambda _f: seg_ok, detect_fish_with_water=lambda _f, _w: [near_f], runtime=_rt(log=lambda m, **_kw: bob_logs.append(m)), flick=True)  # type: ignore[arg-type]
            self.assertFalse(any(chk_b(np.full((720, 1280, 3), i * 15, dtype=np.uint8), 3.0 + i * 0.5, 0.0) for i in range(6)))
        self.assertTrue(any("超出落点" in m for m in bob_logs))

        # 6. Post-catch footprints capture guard, gold_target propagation, water source-frame pairing, strict recast.
        f_alt = np.full((720, 1280, 3), 40, dtype=np.uint8)
        stats_fp = SimpleNamespace(account_key="acct1", try_detect_account=lambda *_a, **_kw: None, record_catch=lambda *_a, **_kw: None, sync=lambda *_a, **_kw: None, flush=lambda *_a, **_kw: None)
        for ready, sched, periodic, due, cd, exp_cap in (
            (False, False, False, False, 0.0, 0),
            (True, True, False, False, 0.0, 0),
            (True, False, True, False, 0.0, 0),
            (True, False, True, True, 0.0, 1),
            (True, False, False, False, 999.0, 0),
            (True, False, False, False, 0.0, 1),
        ):
            fp_caps, fp_claims, seen_gold, seen_seed = [0], [0], [], []
            with (
                patch.object(ilf.task_time, "monotonic", return_value=10.0),
                patch.object(ilf, "aim_and_cast_reticle", return_value=AimResult("hit_cast", f0, (590, 404), target_is_gold=True)),
                patch.object(ilf, "_make_inland_escape_checker", side_effect=lambda *_a, **kw: (seen_gold.append(kw.get("gold_target")), (lambda *_x: False, lambda: None))[1]),
                patch.object(ilf, "finish_cast_and_reel", return_value=CastCaught(name="鲤鱼")),
                patch.object(ilf, "is_scheduled_footprints_claim_due", return_value=due),
                patch.object(ilf, "maybe_claim_hud_footprints", side_effect=lambda *_a, **_kw: fp_claims.__setitem__(0, fp_claims[0] + 1)),
            ):
                ilf._fish_confirmed_target(
                    _rt(lambda: (fp_caps.__setitem__(0, fp_caps[0] + 1), f0)[1]), _PopupAdapterStub(), SimpleNamespace(reticle_ready=False), None, None, None, CoastalAdaptiveTracker(), SimpleNamespace(timed_stop=lambda: None, note_catch=lambda: None, check=lambda _: None), None, stats_fp,  # type: ignore[arg-type]
                    Counter(), ilf._SessionCounters(), [], target=target, target_frame=f0, detect_fish=lambda _f: [],
                    target_quality="all", verify_fish_before_release=True, predictive_lead=False, direct_first_move=True,
                    bite_timeout=20.0, reel_timeout=12.0, auto_eat=True, record_harvest=False,
                    footprints_vision=SimpleNamespace(ready=ready), footprints_state=SimpleNamespace(is_scheduled_mode=sched, is_periodic_mode=periodic, cooldown_until=cd),  # type: ignore[arg-type]
                    target_water_mask=water, target_water_frame=f_alt,
                    make_locked_aim_detector=lambda sf, sw: (seen_seed.append((sf, sw)), (lambda _img: []))[1],
                )
            self.assertEqual((fp_caps[0], fp_claims[0], seen_gold, seen_seed[0][0] is f_alt and seen_seed[0][1] is water), (exp_cap, exp_cap, [True], True))
        # Pond startup log formats periodic 60m and 30m labels cleanly.
        from obsyc.agent.claim_assist import HudFootprintsClaimState
        for interval, expected_label in ((60, "每小时整点周期领足迹"), (30, "每半小时周期领足迹")):
            fp_state = HudFootprintsClaimState.from_params(
                {"auto_claim_footprints_mode": "periodic", "auto_claim_footprints_interval_minutes": interval}
            )
            log_line = ilf._format_inland_startup_log(
                ilf.FishingStopPolicy(mode="inland_lake"),
                cast_strategy_label="预判快瞄",
                target_quality="all",
                route_end_mode="turnaround",
                enable_sprint=True,
                footprints_vision=SimpleNamespace(ready=True),  # type: ignore[arg-type]
                footprints_state=fp_state,
                seg_label="v7",
                light_desc="白天",
            )
            self.assertIn(expected_label, log_line)

        # Escape recast excludes same-spot (<30px), uses strict detector, and forwards at_shore/bank_aware.
        same_spot = FishShadow(588.0, 400.0, 400, 75.0, (568, 385, 40, 30), 80.0, False, "ai_fish")
        strict_calls, loose_calls, ready_flags = [0], [0], []
        orig_ready_inland = ilf.is_ready_to_cast_inland

        def _spy_ready(*a, **kw):
            ready_flags.append((kw.get("at_shore"), kw.get("bank_aware")))
            return orig_ready_inland(*a, **kw)

        with (
            patch.object(ilf, "aim_and_cast_reticle", return_value=AimResult("hit_cast", f0, (590, 404))),
            patch.object(ilf, "finish_cast_and_reel", return_value=CastEscaped(frame=f0)),
            patch.object(ilf, "is_ready_to_cast_inland", side_effect=_spy_ready),
        ):
            out_esc = ilf._fish_confirmed_target(
                _rt(), _PopupAdapterStub(), SimpleNamespace(reticle_ready=False), None, None, None, CoastalAdaptiveTracker(), SimpleNamespace(timed_stop=lambda: None, note_catch=lambda: None), None, stats_fp,  # type: ignore[arg-type]
                Counter(), ilf._SessionCounters(), [], target=target, target_frame=f0, detect_fish=lambda _f: [same_spot],
                segment_frame=lambda _f: seg_ok, detect_fish_with_water=lambda _f, _w: (loose_calls.__setitem__(0, loose_calls[0] + 1), [same_spot])[1],
                detect_fish_strict_with_water=lambda _f, _w: (strict_calls.__setitem__(0, strict_calls[0] + 1), [same_spot])[1],
                target_quality="all", verify_fish_before_release=True, predictive_lead=False, direct_first_move=False,
                bite_timeout=20.0, reel_timeout=12.0, auto_eat=True, record_harvest=False, footprints_vision=None, footprints_state=None,  # type: ignore[arg-type]
                at_shore=True, bank_aware=True,
            )
        self.assertEqual((out_esc.status, loose_calls[0], strict_calls[0] >= 1, (True, True) in ready_flags), ("miss", 0, True, True))

        # 7. _emit_inland_telemetry preserves both bite_perf and phase_detail under MAX_DICT_KEYS (64)
        #    and stays well under MAX_EVENT_BYTES (4096) even on worst-case runs.
        budget = TimeBudget(clock=lambda: 0.0)
        for k, v in (("seg", 0.03), ("patrol", 4.2), ("approach", 1.5), ("aim", 2.4), ("cast", 0.5), ("bite_wait", 5.0), ("reel", 8.5), ("settle", 1.2), ("eat", 0.4), ("seg_in_aim", 0.06), ("guard", 0.3), ("patrol_scan", 0.9), ("confirm", 0.4), ("pitch", 0.2), ("retract", 0.6)):
            budget.add(k, v)
        budget.increment_count("aim_tick", 12)
        with telemetry_mod.telemetry_scope() as bag_normal:
            ilf._emit_inland_telemetry(
                ilf._SessionCounters(), runtime=_rt(), patrol=ilf._ContinuousLinePatrol(), budget=budget,  # type: ignore[arg-type]
                target_quality="all", cast_strategy_key="flick_cast", route_end_mode="turnaround",
                enable_sprint=True, line_model="v7", seg_backend="onnxruntime",
            )
        san_normal = telemetry_mod._sanitize_value(bag_normal)
        self.assertTrue(isinstance(san_normal, dict) and len(bag_normal) <= telemetry_mod.MAX_DICT_KEYS and set(san_normal) == set(bag_normal))
        self.assertNotIn("bite_perf", san_normal)
        self.assertEqual(san_normal["phase_detail"], {"cast_s": 0.5, "bite_wait_s": 5.0, "reel_s": 8.5, "settle_s": 1.2, "seg_in_aim_s": 0.06, "guard_s": 0.3, "patrol_scan_s": 0.9, "confirm_s": 0.4, "pitch_s": 0.2, "retract_s": 0.6, "aim_ticks": 12})

        from obsyc.agent.fishing_vision import ReelResult

        c_full = ilf._SessionCounters(hud_recheck_false_stops=2, miss_causes=Counter({"escaped": 1}))
        c_full.eat_metrics.counts["ok"] = 2
        probe_sample = ilf.BiteProbe(True, (500, 400), session=c_full.bite_stats)
        probe_sample._intervals.append(0.033)
        probe_sample._costs.append(0.008)
        probe_sample._local = 1
        probe_sample._hit_source = "局部"
        probe_sample._hit_at = 1.000
        c_full.bite_stats.record_cast(
            probe_sample,
            reel=ReelResult("caught", 0, True, first_hold_at=1.025),
            reel_s=4.5,
        )
        with telemetry_mod.telemetry_scope() as bag_full:
            ilf._emit_inland_telemetry(
                c_full, runtime=_rt(), patrol=ilf._ContinuousLinePatrol(), budget=budget,  # type: ignore[arg-type]
                target_quality="all", cast_strategy_key="independent_reticle", route_end_mode="turnaround",
                enable_sprint=True, line_model="v7", seg_backend="onnxruntime",
                knock_sound_requested=True, knock_sound_active=True,
                cast_aim_status={"source": "learned", "cal_s": 1.2},
                patrol_strategy="water_edge", water_plan_state={"plan_ticks": 10, "fallback_ticks": 2},
            )
        san_full = telemetry_mod._sanitize_value(bag_full)
        self.assertIsInstance(san_full, dict)
        assert isinstance(san_full, dict)
        self.assertGreater(len(bag_full), 32)
        self.assertLessEqual(len(bag_full), telemetry_mod.MAX_DICT_KEYS)
        self.assertEqual(set(san_full), set(bag_full))
        self.assertIn("phase_detail", san_full)
        self.assertIn("bite_perf", san_full)
        self.assertEqual(san_full["bite_perf"]["fast"], True)
        self.assertEqual(san_full["bite_perf"]["casts"], 1)
        self.assertEqual(san_full["bite_perf"]["hit_local"], 1)
        self.assertEqual(san_full["bite_perf"]["reel_n"], 1)
        self.assertEqual(san_full["bite_perf"]["reel_abn"], 0)
        for req_k in ("miss_causes", "knock_sound_active", "water_edge_fallback_ratio", "water_edge_fallback_ticks"):
            self.assertIn(req_k, san_full)
        self.assertLess(
            len(json.dumps(san_full, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
            telemetry_mod.MAX_EVENT_BYTES,
        )


if __name__ == "__main__":
    unittest.main()
