from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from obsyc.agent.action import inland_lake_fishing as ilf
from obsyc.agent.navigation.line_contour import LineContour2DPlan
from obsyc.agent.navigation import water_edge as we
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY

ROOT = Path(__file__).resolve().parents[1]


class InlandPatrolStrategyOptionTests(unittest.TestCase):
    def test_option_is_optional_and_defaults_to_official(self) -> None:
        fishing = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        task = next(t for t in fishing["task"] if t["name"] == "fishing_inland_lake")
        option = fishing["option"]["InlandLakeFishing_PatrolStrategy"]
        self.assertEqual(option["type"], "select")
        self.assertEqual(option["default_case"], "white_line")
        self.assertEqual(
            [c["name"] for c in option["cases"]],
            ["white_line", "white_line_legacy", "water_edge", "inner_bank"],
        )
        self.assertEqual(
            {
                c["name"]: c["pipeline_override"]["Obsyc_InlandLakeFishing"]["custom_action_param"]["patrol_strategy"]
                for c in option["cases"]
            },
            {
                "white_line": "white_line",
                "white_line_legacy": "white_line_legacy",
                "water_edge": "water_edge",
                "inner_bank": "inner_bank",
            },
        )
        # The selector sits directly above the cast-strategy selector in the task panel.
        self.assertEqual(
            task["option"][task["option"].index("InlandLakeFishing_PatrolStrategy") + 1],
            "InlandLakeFishing_CastStrategy",
        )

    def test_option_labels_are_localized(self) -> None:
        for lang in ("zh_cn", "en_us"):
            data = json.loads((ROOT / f"resource/i18n/{lang}.json").read_text(encoding="utf-8"))
            for suffix in (
                "label",
                "description",
                "case.white_line",
                "case.white_line_legacy",
                "case.water_edge",
                "case.inner_bank",
            ):
                key = f"option.InlandLakeFishing_PatrolStrategy.{suffix}"
                self.assertIn(key, data)
                self.assertTrue(str(data[key]).strip())

    def test_strategy_normalization(self) -> None:
        self.assertEqual(ilf._normalize_patrol_strategy(None), "white_line")
        self.assertEqual(ilf._normalize_patrol_strategy("official"), "white_line")
        self.assertEqual(ilf._normalize_patrol_strategy("white_line"), "white_line")
        self.assertEqual(ilf._normalize_patrol_strategy("white_line_legacy"), "white_line_legacy")
        self.assertEqual(ilf._normalize_patrol_strategy("white-line-legacy"), "white_line_legacy")
        self.assertEqual(ilf._normalize_patrol_strategy("water_edge"), "water_edge")
        self.assertEqual(ilf._normalize_patrol_strategy("water-edge"), "water_edge")
        self.assertEqual(ilf._normalize_patrol_strategy("inner_bank"), "inner_bank")
        self.assertEqual(ilf._normalize_patrol_strategy("inner-bank"), "inner_bank")
        self.assertEqual(ilf._normalize_patrol_strategy("unknown"), "white_line")

    def test_legacy_white_line_bypasses_corridor_heading_and_corner_rescue(self) -> None:
        from types import SimpleNamespace

        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda *_a, **_kw: True)
        patrol.legacy_white_line = True
        runtime = SimpleNamespace(
            stopped=False,
            controller=object(),
            sleep=lambda _s: None,
            log=lambda *_a, **_kw: None,
        )
        pressed: list[str] = []
        adapter = SimpleNamespace(
            bindings={"forward": "w", "left": "a", "right": "d"},
            check=lambda: None,
            _down=lambda k: pressed.append(f"down:{k}"),
            _up=lambda k: pressed.append(f"up:{k}"),
            key_down=lambda k: pressed.append(f"down:{k}"),
            key_up=lambda k: pressed.append(f"up:{k}"),
            wait=lambda _s, restore=False: None,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=4.0,
            preview_bearing_deg=5.0,
            dist_to_line_px=20.0,
            reach_px=300.0,
            line_heading_deg=35.0,
            signed_lateral_px=50.0,
            staircase_like=True,
        )
        status, _ = patrol.step(
            runtime,
            adapter,
            frame,
            plan,
            now=10.0,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        # In legacy mode, staircase/heading alignment (35 deg) and A/D lateral strafe are bypassed.
        self.assertEqual(status, "moved")
        self.assertNotIn("down:a", pressed)
        self.assertNotIn("down:d", pressed)
        self.assertAlmostEqual(patrol.last_bearing_deg, 4.0)

        # Corner fish rescue is skipped when allow_corner_rescue=False.
        plan_called = False

        def _fail_if_called(_img, _seg):
            nonlocal plan_called
            plan_called = True
            return plan

        with mock.patch.object(ilf, "is_ready_to_cast_inland", return_value=False):
            ready, used_plan = ilf._select_ready_inland_fishes(
                [mock.MagicMock()],
                frame=frame,
                seg_res=None,
                water_mask=np.ones((720, 1280), dtype=np.uint8) * 255,
                approach_shore=True,
                allow_corner_rescue=False,
                plan_frame=_fail_if_called,
            )
        self.assertEqual(ready, [])
        self.assertIsNone(used_plan)
        self.assertFalse(plan_called)


class InlandWaterEdgePlannerTests(unittest.TestCase):
    @staticmethod
    def _pond_mask() -> np.ndarray:
        mask = np.zeros((720, 1280), dtype=np.uint8)
        mask[120:420, 280:1000] = 255
        return mask

    def test_builds_ribbon_and_plan_without_white_line(self) -> None:
        water = self._pond_mask()
        ribbon = we.build_water_edge_ribbon((720, 1280, 3), water)
        self.assertIsNotNone(ribbon)
        assert ribbon is not None
        self.assertGreater(int(np.count_nonzero(ribbon)), 1000)

        plan = we.plan_water_edge_contour_2d(np.zeros((720, 1280, 3), dtype=np.uint8), water)
        self.assertTrue(plan.found)
        self.assertFalse(plan.at_dead_end)
        self.assertGreater(plan.reach_px, 100.0)
        self.assertGreater(plan.mask_px, 1000)

    def test_missing_or_tiny_water_is_not_found(self) -> None:
        empty = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(we.plan_water_edge_contour_2d(empty, None).found)
        tiny = np.zeros((720, 1280), dtype=np.uint8)
        tiny[300:310, 640:650] = 255
        self.assertFalse(we.plan_water_edge_contour_2d(empty, tiny).found)
        self.assertIsNone(we.build_water_edge_ribbon((720, 1280, 3), None))

    def test_detects_water_side(self) -> None:
        right = np.zeros((720, 1280), dtype=np.uint8)
        right[150:700, 760:1240] = 255
        left = np.zeros((720, 1280), dtype=np.uint8)
        left[150:700, 40:520] = 255
        player = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        self.assertEqual(we.detect_water_side(right, player, (0.0, -1.0)), 1)
        self.assertEqual(we.detect_water_side(left, player, (0.0, -1.0)), -1)
        self.assertEqual(we.detect_water_side(None, player), 0)


class InlandWaterEdgePatrolTests(unittest.TestCase):
    def test_patrol_defaults_to_official_mode(self) -> None:
        patrol = ilf._ContinuousLinePatrol()
        self.assertFalse(patrol.water_edge_mode)
        self.assertFalse(patrol.using_white_fallback)


class InlandWaterBankApproachTests(unittest.TestCase):
    @staticmethod
    def _target(cx: float = 760.0, cy: float = 300.0) -> ilf.FishShadow:
        return ilf.FishShadow(
            cx=cx,
            cy=cy,
            area_px=2000,
            peak_contrast=100.0,
            box=(int(cx) - 10, int(cy) - 5, 20, 10),
            dist_to_player=200.0,
        )

    def _run_approach(self, *, water_side: int, cx: float = 760.0):
        runtime = mock.Mock()
        runtime.stopped = False
        runtime.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []
        runtime.log.side_effect = lambda msg, **kw: logs.append(msg)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        held: list[tuple[tuple[str, ...], float]] = []

        def fake_hold(adapter, keys, duration_s):
            held.append((tuple(keys), float(duration_s)))

        with (
            mock.patch.object(ilf, "_hold_keys_pulse", side_effect=fake_hold),
            mock.patch.object(ilf, "_measure_ground_shift_px", side_effect=[(40.0, 0.0), (0.0, 0.0), (0.0, 0.0)]),
        ):
            res = ilf._approach_water_bank_side(
                runtime,
                mock.Mock(),
                self._target(cx),
                frame,
                water_side=water_side,
                detect_fish=lambda img: [],
                target_quality="all",
                skip_zones=[],
            )
        return res, held, logs

    def test_right_bank_presses_d_until_air_wall(self) -> None:
        res, held, logs = self._run_approach(water_side=1)
        self.assertEqual(res.keys, ("right",))
        self.assertTrue(held and all(keys == ("right",) for keys, _ in held))
        self.assertTrue(res.hit_airwall)
        self.assertEqual(res.moved_pulses, 1)
        self.assertTrue(any("按 D" in line and "右侧" in line for line in logs))

    def test_left_bank_presses_a_until_air_wall(self) -> None:
        res, held, logs = self._run_approach(water_side=-1, cx=520.0)
        self.assertEqual(res.keys, ("left",))
        self.assertTrue(held and all(keys == ("left",) for keys, _ in held))
        self.assertTrue(res.hit_airwall)
        self.assertTrue(any("按 A" in line and "左侧" in line for line in logs))

    def test_unknown_side_falls_back_to_fish_screen_side(self) -> None:
        res_right, _, _ = self._run_approach(water_side=0, cx=760.0)
        res_left, _, _ = self._run_approach(water_side=0, cx=520.0)
        self.assertEqual(res_right.keys, ("right",))
        self.assertEqual(res_left.keys, ("left",))

    @staticmethod
    def _filterable_fish(cx: float = 350.0, cy: float = 340.0) -> ilf.FishShadow:
        return ilf.FishShadow(
            cx=cx,
            cy=cy,
            area_px=900,
            peak_contrast=62.0,
            box=(int(cx) - 30, int(cy) - 20, 60, 40),
            dist_to_player=300.0,
            is_gold=False,
            source="ai_fish",
        )

    def test_approach_water_bank_side_refilters_with_bank_policy(self) -> None:
        runtime = mock.Mock()
        runtime.stopped = False
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime.capture.return_value = frame
        fish = self._filterable_fish()

        def run(*, bank_aware: bool):
            with (
                mock.patch.object(ilf, "_hold_keys_pulse"),
                mock.patch.object(
                    ilf, "_measure_ground_shift_px", side_effect=[(40.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
                ),
                mock.patch(
                    "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
                    side_effect=lambda _fish, _mask, *, bank_aware=False: bank_aware,
                ),
            ):
                return ilf._approach_water_bank_side(
                    runtime,
                    mock.Mock(),
                    fish,
                    frame,
                    water_side=1,
                    detect_fish=lambda _img: [fish],
                    target_quality="all",
                    skip_zones=[],
                    bank_aware=bank_aware,
                )

        blocked = run(bank_aware=True)
        self.assertIsNone(blocked.target)
        allowed = run(bank_aware=False)
        self.assertIsNotNone(allowed.target)
        self.assertEqual(allowed.target, fish)

    def test_approach_shore_airwall_refilters_with_bank_policy(self) -> None:
        runtime = mock.Mock()
        runtime.stopped = False
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime.capture.return_value = frame
        fish = self._filterable_fish()
        plan = mock.Mock(found=False, dist_to_line_px=999.0)

        def run(*, bank_aware: bool):
            with (
                mock.patch.object(ilf, "_hold_keys_pulse"),
                mock.patch.object(ilf, "_measure_ground_shift_px", return_value=(60.0, 0.0)),
                mock.patch(
                    "obsyc.agent.inland_fishing_vision.is_fish_separated_by_land_barrier",
                    side_effect=lambda _fish, _mask, *, bank_aware=False: bank_aware,
                ),
            ):
                return ilf._approach_shore_airwall(
                    runtime,
                    mock.Mock(),
                    fish,
                    frame,
                    detect_fish=lambda _img: [fish],
                    plan_line_fn=lambda _frame: plan,
                    target_quality="all",
                    skip_zones=[],
                    bank_aware=bank_aware,
                )

        blocked = run(bank_aware=True)
        self.assertIsNone(blocked.target)
        allowed = run(bank_aware=False)
        self.assertIsNotNone(allowed.target)
        self.assertEqual(allowed.target, fish)

    def test_return_uses_water_edge_done_threshold(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=0.0,
            preview_bearing_deg=0.0,
            seed_xy=(640, 450),
            target_xy=(640, 300),
            preview_xy=(640, 200),
            dist_to_line_px=40.0,
            reach_px=200.0,
            rear_px=50.0,
            mask_px=900,
        )
        runtime = mock.Mock()
        runtime.stopped = False
        runtime.capture.return_value = frame
        approach = ilf._ShoreApproachResult(self._target(), frame, ("right",), 1, 40.0, 0.0, False)
        held: list[tuple[str, ...]] = []
        with (
            mock.patch.object(ilf, "_hold_keys_pulse", side_effect=lambda adapter, keys, dur: held.append(tuple(keys))),
            mock.patch.object(ilf, "_measure_ground_shift_px", return_value=(0.0, 0.0)),
        ):
            ilf._return_to_white_line(
                runtime, mock.Mock(), approach, plan_line_fn=lambda img: plan, skip_zones=[]
            )
            self.assertEqual(held, [])
            ilf._return_to_white_line(
                runtime,
                mock.Mock(),
                approach,
                plan_line_fn=lambda img: plan,
                skip_zones=[],
                done_line_dist_px=ilf.WATER_BANK_RETURN_DONE_LINE_DIST_PX,
            )
            self.assertTrue(held)
            self.assertTrue(all(keys == ("left",) for keys in held))


if __name__ == "__main__":
    unittest.main()
