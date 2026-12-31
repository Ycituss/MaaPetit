"""Focused offline regression tests for fishing input, popup, eat, beacon, and aim hardening."""
from __future__ import annotations

from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent.action import bazaar_bridge_fishing as bf_mod
from obsyc.agent.action import cast_aim_mapping
from obsyc.agent.action import coastal_fishing as cf_mod
from obsyc.agent.action.coastal_patrol import casting as casting_mod, pier as pier_mod
from obsyc.agent.action import inland_lake_fishing as il_mod
from obsyc.agent.bazaar_fishing_vision import BazaarOtherCastHit
from obsyc.agent.cast_aim_prediction import MovingSpeedStore
from obsyc.agent.coastal_ai import FishDetection
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.coastal_vision import CastReticle, FishShadow, _has_nearby_bullseye_beacon, _split_reticle_move
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent import fishing_shared as fsh_mod
from obsyc.agent import fishing_stats as fs_mod
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.fishing_vision import (
    BITE_SEARCH_ROI,
    FishingVision,
    _is_map_blocking,
    detect_incoming_call_popup,
    dismiss_fishing_blocking_popup,
    is_map_overlay_frame,
)
from obsyc.agent.stamina import engine as food_mod
from obsyc.agent.stamina.vision import FoodStatus
from obsyc.agent.game_keys import Binding, GameKeys
from obsyc.agent.game_view import DisplayProfile
from obsyc.agent.navigation.beacon_nav import MAP_CLOSE_PT, MAP_HEADER_ROI, MAP_TABS_ROI, VK_M, _is_map_open
from obsyc.agent.navigation.controller import Win32ForegroundInput, swipe_controller
from obsyc.agent.task_control import TaskStopped


def _draw_bullseye_beacon(bgr: np.ndarray, cx: int, cy: int, outer_r: int = 16) -> None:
    """Draw a synthetic 3-layer concentric cyan bullseye `◎` (white -> dark -> bright cyan)."""
    cv2.circle(bgr, (cx, cy), outer_r, (245, 225, 25), -1)
    cv2.circle(bgr, (cx, cy), max(5, int(round(outer_r * 0.56))), (55, 52, 48), -1)
    cv2.circle(bgr, (cx, cy), max(2, int(round(outer_r * 0.22))), (245, 245, 245), -1)


def _make_map_overlay_frame(
    bar_bgr: tuple[int, int, int] = (59, 64, 65),
    *,
    checkerboard: bool = False,
) -> np.ndarray:
    frame = np.full((720, 1280, 3), (120, 140, 90), dtype=np.uint8)
    frame[650:715, 80:1120] = bar_bgr
    if checkerboard:
        yy, xx = np.indices((65, 1040))
        odd = ((yy + xx) & 1) == 1
        patch = frame[650:715, 80:1120].astype(np.int16)
        patch[odd] = np.clip(patch[odd] + 3, 0, 255)
        frame[650:715, 80:1120] = patch.astype(np.uint8)
    return frame


def _make_incoming_call_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    base = np.full((720, 1280, 3), (100, 90, 40), dtype=np.uint8)
    base[120:202, 884:1237] = (232, 240, 246)
    cv2.circle(base, (1146, 160), 18, (60, 68, 232), -1)
    cv2.circle(base, (1204, 160), 18, (60, 196, 120), -1)
    if (width, height) != (1280, 720):
        return cv2.resize(base, (width, height), interpolation=cv2.INTER_LINEAR)
    return base


def _make_stub_runtime(*, find_text_fn=None, clock: list[float] | None = None):
    def _sleep(seconds: float) -> None:
        if clock is not None:
            clock[0] += max(0.0, float(seconds))

    return SimpleNamespace(
        stopped=False,
        controller=object(),
        capture_vertical_scale=1.0,
        capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        sleep=_sleep,
        find_text=find_text_fn or (lambda *a, **kw: None),
        log=lambda *a, **kw: None,
    )


class TestFishingVisionHardening(unittest.TestCase):
    def test_detect_bite_uses_single_inter_area_resize_even_on_pyramid_fallback(self) -> None:
        vision = FishingVision()
        self.assertTrue(vision.bite_ready)
        rx, ry, rw, rh = BITE_SEARCH_ROI
        frame = np.full((720, 1280, 3), (90, 200, 240), dtype=np.uint8)
        frame[ry : ry + rh, rx : rx + rw] = (90, 200, 240)
        tpl_1x = next(t for sc, t in vision._bite_templates if abs(sc - 1.0) < 1e-6)
        th, tw = tpl_1x.shape[:2]
        frame[260 : 260 + th, 520 : 520 + tw] = tpl_1x

        resize_calls: list[tuple[tuple[int, int], int]] = []
        real_resize = cv2.resize

        def _spy_resize(src, dsize, *args, **kwargs):
            interp = kwargs.get("interpolation", args[2] if len(args) >= 3 else cv2.INTER_LINEAR)
            resize_calls.append((tuple(dsize), int(interp)))
            return real_resize(src, dsize, *args, **kwargs)

        with patch.object(fv_mod.cv2, "resize", side_effect=_spy_resize):
            hit = vision.detect_bite(frame)

        self.assertEqual(len(resize_calls), 1)
        self.assertEqual(resize_calls[0][1], cv2.INTER_AREA)
        self.assertEqual(resize_calls[0][0], (rw // 2, rh // 2))
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertLessEqual(abs(hit.box[0] - 520), 2)
        self.assertLessEqual(abs(hit.box[1] - 260), 2)

    def test_detect_incoming_call_popup_720p_1080p_and_negatives(self) -> None:
        pt_720 = detect_incoming_call_popup(_make_incoming_call_frame(1280, 720))
        self.assertIsNotNone(pt_720)
        assert pt_720 is not None
        self.assertLessEqual(abs(pt_720[0] - 1146), 2)
        self.assertLessEqual(abs(pt_720[1] - 160), 2)

        pt_1080 = detect_incoming_call_popup(_make_incoming_call_frame(1920, 1080))
        self.assertIsNotNone(pt_1080)
        assert pt_1080 is not None
        self.assertLessEqual(abs(pt_1080[0] - 1146), 3)
        self.assertLessEqual(abs(pt_1080[1] - 160), 3)

        no_green = _make_incoming_call_frame(1280, 720)
        cv2.circle(no_green, (1204, 160), 22, (232, 240, 246), -1)
        self.assertIsNone(detect_incoming_call_popup(no_green))

        dark_bg = np.full((720, 1280, 3), (30, 30, 30), dtype=np.uint8)
        cv2.circle(dark_bg, (1146, 160), 18, (60, 68, 232), -1)
        cv2.circle(dark_bg, (1204, 160), 18, (60, 196, 120), -1)
        self.assertIsNone(detect_incoming_call_popup(dark_bg))

        self.assertIsNone(detect_incoming_call_popup(np.zeros((80, 100, 3), dtype=np.uint8)))

    def test_map_overlay_self_contained_and_blocking_guard(self) -> None:
        src = Path(fv_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("river_vision", src)

        valid_map = _make_map_overlay_frame((59, 64, 65))
        self.assertTrue(is_map_overlay_frame(valid_map))
        self.assertFalse(is_map_overlay_frame(_make_map_overlay_frame((66, 65, 60))))
        self.assertFalse(is_map_overlay_frame(_make_map_overlay_frame((59, 64, 65), checkerboard=True)))

        rt_ocr_false = SimpleNamespace(find_text=lambda *a, **kw: None)
        self.assertFalse(_is_map_blocking(rt_ocr_false, valid_map))
        rt_ocr_true = SimpleNamespace(
            find_text=lambda pats, **kw: SimpleNamespace(text="区域负荷显示") if "区域负荷显示" in pats else None,
            stopped=False,
            click=lambda *a, **kw: self.fail("must not click while map overlay is open"),
            ocr=lambda *a, **kw: self.fail("must not OCR reward popup while map overlay is open"),
            log=lambda *a, **kw: None,
        )
        self.assertTrue(_is_map_blocking(rt_ocr_true, valid_map))
        cleared, _ = dismiss_fishing_blocking_popup(rt_ocr_true, valid_map)
        self.assertFalse(cleared)


class TestBullseyeBeaconFilter(unittest.TestCase):
    def test_has_nearby_bullseye_beacon_direct(self) -> None:
        bgr = np.full((300, 300, 3), (170, 120, 20), dtype=np.uint8)
        _draw_bullseye_beacon(bgr, 120, 120, outer_r=16)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        self.assertTrue(_has_nearby_bullseye_beacon(hh, ss, vv, 148.0, 120.0))
        self.assertFalse(_has_nearby_bullseye_beacon(hh, ss, vv, 240.0, 240.0))

        no_cyan = np.full((300, 300, 3), (170, 120, 20), dtype=np.uint8)
        cv2.circle(no_cyan, (120, 120), 9, (55, 52, 48), -1)
        cv2.circle(no_cyan, (120, 120), 3, (245, 245, 245), -1)
        hsv2 = cv2.cvtColor(no_cyan, cv2.COLOR_BGR2HSV)
        self.assertFalse(_has_nearby_bullseye_beacon(hsv2[:, :, 0], hsv2[:, :, 1], hsv2[:, :, 2], 148.0, 120.0))

    def test_detect_fish_shadows_filters_compact_ai_gold_arrow_but_keeps_real_fish(self) -> None:
        frame = np.full((720, 1280, 3), (175, 125, 20), dtype=np.uint8)
        _draw_bullseye_beacon(frame, 420, 300, outer_r=16)
        ocean = np.full((720, 1280), 255, dtype=np.uint8)

        fake_hits = [
            # Compact yellow off-screen arrow next to beacon -> filtered
            FishDetection(cx=448.0, cy=300.0, box=(436, 288, 24, 24), area_px=317, confidence=0.82, is_gold=True, dist_to_player=220.0),
            # Real large gold fish swimming near beacon -> kept by compact-size guard (span > 45px)
            FishDetection(cx=452.0, cy=325.0, box=(420, 308, 64, 34), area_px=1196, confidence=0.91, is_gold=True, dist_to_player=210.0),
            # Real dark fish next to beacon -> kept
            FishDetection(cx=446.0, cy=312.0, box=(426, 298, 40, 28), area_px=616, confidence=0.79, is_gold=False, dist_to_player=215.0),
            # Real distant gold fish -> kept
            FishDetection(cx=860.0, cy=300.0, box=(835, 284, 50, 32), area_px=880, confidence=0.88, is_gold=True, dist_to_player=250.0),
        ]
        fake_ai = SimpleNamespace(detect=lambda *a, **kw: fake_hits)
        with patch.object(cv_mod, "get_fish_detector", return_value=fake_ai):
            out = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=True, tracker=cv_mod.CoastalAdaptiveTracker())

        self.assertEqual(len(out), 3)
        self.assertEqual(
            [(round(f.cx), f.is_gold, f.source) for f in out],
            [(452, True, "ai_gold"), (446, False, "ai_fish"), (860, True, "ai_gold")],
        )

    def test_detect_fish_shadows_filters_cv_gold_arrow_near_beacon(self) -> None:
        frame = np.full((720, 1280, 3), (175, 115, 20), dtype=np.uint8)
        ocean = np.full((720, 1280), 255, dtype=np.uint8)
        _draw_bullseye_beacon(frame, 420, 300, outer_r=16)
        cv2.circle(frame, (450, 300), 6, (152, 214, 218), -1)
        cv2.ellipse(frame, (860, 300), (14, 7), 0, 0, 360, (152, 214, 218), -1)

        out = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        gold_hits = [f for f in out if f.is_gold]
        self.assertTrue(any(abs(f.cx - 860) < 20 for f in gold_hits))
        self.assertFalse(any(abs(f.cx - 450) < 25 for f in gold_hits))


class TestAimMicroProbeAndCancelPull(unittest.TestCase):
    def test_split_reticle_move_caps_vertical_chunk(self) -> None:
        self.assertEqual(_split_reticle_move(0, 0), [])
        self.assertEqual(_split_reticle_move(180, 240), [(180, 240)])
        chunks = _split_reticle_move(400, 480, max_dy_chunk=260)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(sum(c[0] for c in chunks), 400)
        self.assertEqual(sum(c[1] for c in chunks), 480)
        self.assertTrue(all(abs(c[1]) <= 260 for c in chunks))

    def test_probe_anchor_hex_sweep_scales_large_fish_and_exits_on_swim(self) -> None:
        large_fish = FishShadow(400.0, 300.0, area_px=600, peak_contrast=40.0, box=(370, 280, 60, 40), dist_to_player=200.0, is_gold=False, source="primary")
        moves: list[tuple[int, int]] = []
        rets = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 457, 300, 0.9, 0.4, 8, 50),
            CastReticle("hit", 438, 257, 0.96, 0.96, 0, 120),
        ])
        clock = [0.0]
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None))
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                coastal,
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=large_fish,
                ocean_side="left",
                fish_detector=lambda _f: [large_fish],
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertGreaterEqual(moves[0][0], 175)
        self.assertEqual(moves[0][1], 0)
        self.assertLess(moves[1][0], 0)
        self.assertLess(moves[1][1], 0)

        swam_fish = FishShadow(400.0, 360.0, area_px=220, peak_contrast=40.0, box=(385, 350, 30, 20), dist_to_player=200.0, is_gold=False, source="primary")
        start_fish = FishShadow(400.0, 300.0, area_px=220, peak_contrast=40.0, box=(385, 290, 30, 20), dist_to_player=200.0, is_gold=False, source="primary")
        det_seq = iter([[start_fish], [swam_fish], [swam_fish]])
        swim_moves: list[tuple[int, int]] = []
        swim_rets = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 442, 300, 0.9, 0.4, 8, 50),
            CastReticle("hit", 400, 360, 0.96, 0.96, 0, 120),
        ])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: swim_moves.append((dx, dy)) or True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res_swim = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(swim_rets, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=start_fish,
                ocean_side="left",
                fish_detector=lambda _f: next(det_seq, [swam_fish]),
            )
        self.assertEqual(res_swim.status, "hit_cast")
        self.assertGreater(swim_moves[1][1], 0)

    def test_probe_stuck_three_steps_cancels_out_of_range_and_splits_wading_pull(self) -> None:
        fish = FishShadow(400.0, 300.0, area_px=200, peak_contrast=35.0, box=(385, 290, 30, 20), dist_to_player=220.0, is_gold=False, source="primary")
        moves: list[tuple[int, int]] = []
        rets = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 401, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 401, 301, 0.9, 0.4, 8, 50),
            CastReticle("miss", 402, 301, 0.9, 0.4, 8, 50),
            CastReticle("red", 1020, 620, 0.2, 0.7, 0, 400),
        ])
        clock = [0.0]
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None))
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy)) or True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                coastal,
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=fish,
                ocean_side="left",
                fish_detector=lambda _f: [fish],
            )
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "out_of_range")
        self.assertEqual(res.red_xy, (1020, 620))
        self.assertTrue(all(abs(dy) <= 260 for _, dy in moves))

    def test_coastal_aim_tracks_shifted_original_below_patrol_search_band(self) -> None:
        original = FishShadow(194, 455, 1200, 92.0, (168, 436, 52, 38), 447, source="ai_fish")
        shifted = FishShadow(230, 590, 1300, 92.0, (204, 570, 52, 40), 444, source="ai_fish")
        other = FishShadow(640, 329, 1200, 91.0, (614, 311, 52, 38), 91, source="ai_fish")
        rets = iter([
            CastReticle("miss", 640, 335, 0.9, 0.4, 8, 50),
            CastReticle("hit", 238, 593, 0.96, 0.96, 0, 120),
        ])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.full((720, 1280), 255, np.uint8)),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[other, shifted]) as detect,
        ):
            result = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict", initial_target=original, ocean_side="left",
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(result.target_box, shifted.box)
        self.assertLess(move.call_args_list[0].args[1], 0)
        self.assertGreater(move.call_args_list[0].args[2], 0)
        self.assertGreaterEqual(detect.call_args_list[0].kwargs["max_y"], shifted.cy)
        self.assertIsNone(detect.call_args_list[0].kwargs["exclude_xy"])

    def test_coastal_release_rechecks_and_reaims_without_releasing(self) -> None:
        initial = FishShadow(575, 285, 500, 90.0, (560, 275, 30, 20), 160, source="ai_fish")
        near = FishShadow(598, 288, 500, 90.0, (583, 278, 30, 20), 160, source="ai_fish")
        moved = FishShadow(730, 295, 500, 90.0, (715, 285, 30, 20), 160, source="ai_fish")
        gold = FishShadow(598, 288, 500, 90.0, near.box, 160, is_gold=True, source="ai_gold")
        preview = CastReticle("hit", 575, 285, 0.95, 0.85, 0, 120)
        solid = CastReticle("hit", 582, 288, 0.95, 0.85, 0, 120)
        dashed = CastReticle("miss", 582, 288, 0.95, 0.40, 8, 50)
        moved_solid = CastReticle("hit", 722, 295, 0.95, 0.85, 0, 120)
        for first_recheck, fish, policy, retry_ret, retry_fish in (
            (solid, [near], "all", None, []),
            (solid, [], "all", None, []),  # Ring glow can hide an otherwise valid fish.
            (solid, [moved], "all", moved_solid, [moved]),
            (dashed, [moved], "all", moved_solid, [moved]),
            (dashed, [], "all", solid, [near]),
            (solid, [near], "gold_only", solid, [gold]),
        ):
            with self.subTest(ret=first_recheck.state, fish=fish, policy=policy, retry=retry_ret):
                frames = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(5)]
                sequence = iter([preview, first_recheck, retry_ret, retry_ret])
                runtime = _make_stub_runtime()
                runtime.capture = Mock(side_effect=frames)
                events = []
                with (
                    patch("obsyc.agent.navigation.controller.relative_camera",
                          side_effect=lambda _ctrl, dx, dy, **_kw: events.append((dx, dy)) or True),
                    patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, held, **_kw: events.append(held)),
                    patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((2, 2), dtype=np.uint8)),
                    patch.object(cv_mod, "detect_fish_shadows", side_effect=[fish, retry_fish]) as detect,
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        runtime,
                        SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(sequence)),
                        SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                        mode="strict", initial_target=gold if policy == "gold_only" else initial,
                        ocean_side="left", target_quality=policy, verify_fish_before_release=True,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertIs(detect.call_args_list[0].args[0], frames[2])
                self.assertIsNone(detect.call_args_list[0].kwargs["exclude_xy"])
                self.assertIs(events[0], True)
                self.assertIs(events[-1], False)
                if retry_ret is not None:
                    self.assertTrue(events[1:-1])
                    self.assertTrue(all(isinstance(move, tuple) for move in events[1:-1]))
                    if retry_ret is moved_solid:
                        self.assertGreater(events[1][0], 0)
                else:
                    self.assertEqual(events, [True, False])
                final = retry_ret or first_recheck
                self.assertEqual(result.drop_xy, (final.cx, final.cy))
                self.assertEqual(result.target_is_gold, policy == "gold_only")
                self.assertIs(result.aim_frame, frames[4 if retry_ret is not None else 2])

    def test_coastal_release_nudges_once_then_waits_for_solid_ring(self) -> None:
        fish = FishShadow(460, 300, 500, 90.0, (445, 290, 30, 20), 160, source="ai_fish")
        shifted = FishShadow(500, 300, 500, 90.0, (485, 290, 30, 20), 160, source="ai_fish")
        original = CastReticle("hit", 400, 300, 0.95, 0.85, 0, 120)
        mid = CastReticle("hit", 420, 300, 0.95, 0.85, 0, 120)
        centered = CastReticle("hit", 448, 300, 0.95, 0.85, 0, 120)
        dashed = CastReticle("miss", 420, 300, 0.95, 0.40, 8, 50)
        relocked = CastReticle("hit", 485, 300, 0.95, 0.85, 0, 120)
        # The center nudge is capped at one.  Cases 2 and 4 still make two
        # camera moves: the single nudge plus a later aim/tracking correction
        # (the 40px unsafe-release guard, or a re-lock after a dashed ring).
        for reticles, detections, final, expected_moves, expected_nudges in (
            ([original, original, centered, centered], [[fish], [fish]], centered, 1, 1),
            ([original, original, mid, mid, centered, centered], [[fish], [fish], [fish]], centered, 2, 1),
            ([original, original, mid, mid], [[fish], []], mid, 1, 1),
            ([original, original, dashed, relocked, relocked], [[fish], [shifted], [shifted]], relocked, 2, 1),
        ):
            with self.subTest(reticles=reticles, detections=detections):
                runtime = _make_stub_runtime()
                runtime.capture = Mock(side_effect=[np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(len(reticles) + 1)])
                logs: list[str] = []
                runtime.log = lambda message, **kw: logs.append(str(message))
                events = []
                with (
                    patch("obsyc.agent.navigation.controller.relative_camera",
                          side_effect=lambda _ctrl, dx, dy, **_kw: events.append((dx, dy)) or True),
                    patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, held, **_kw: events.append(held)),
                ):
                    result = cv_mod.aim_and_cast_reticle(
                        runtime,
                        SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=Mock(side_effect=reticles)),
                        SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                        mode="strict", initial_target=fish, ocean_side="left",
                        fish_detector=Mock(side_effect=detections), verify_fish_before_release=True,
                        predictive_lead=False,
                    )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(result.drop_xy, (final.cx, final.cy))
                self.assertIs(events[0], True)
                self.assertIs(events[-1], False)
                self.assertEqual(sum("抛竿前收心" in line for line in logs), expected_nudges)
                self.assertEqual(len(events[1:-1]), expected_moves)
                self.assertTrue(all(dx > 0 and dy == 0 for dx, dy in events[1:-1]))

    def test_coastal_aim_recenters_a_wide_solid_ring_before_releasing(self) -> None:
        fish = FishShadow(230, 590, 1300, 92.0, (204, 570, 52, 40), 444, source="ai_fish")
        rets = iter([
            CastReticle("miss", 360, 590, 0.9, 0.4, 8, 50),
            CastReticle("hit", 320, 590, 0.96, 0.96, 0, 120),
            CastReticle("hit", 278, 590, 0.96, 0.96, 0, 120),
        ])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict", initial_target=fish, ocean_side="left",
                fish_detector=lambda _f: [fish],
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(result.drop_xy, (278, 590))
        self.assertLess(move.call_args_list[-1].args[1], 0)

    def test_coastal_aim_casts_immediately_on_shifted_solid_ring_even_when_fish_occluded(self) -> None:
        # Regression for Issue #136: holding LMB pans/zooms the aiming camera by ~160 px
        # and the bright white solid reticle hides a faint sunset/dusk fish shadow.
        # In ordinary (`all`) mode, a confirmed solid ring must cast immediately instead
        # of being rejected against stale pre-aim coordinates and aborted as `target_lost`.
        pre_aim = FishShadow(441, 198, 1543, 35.0, (418, 168, 46, 61), 298, source="ai_fish")
        solid_on_shifted = CastReticle("hit", 575, 286, 0.92, 0.75, 2, 181)
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: solid_on_shifted),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=pre_aim,
                ocean_side="left",
                fish_detector=lambda _f: [],
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(result.drop_xy, (575, 286))
        self.assertEqual(move.call_count, 0)

    def test_coastal_aim_keeps_steering_when_faint_dusk_fish_temporarily_undetected(self) -> None:
        # When a faint dusk fish temporarily drops below detector confidence during aiming,
        # the reticle must keep steering toward the last known target coordinates rather than
        # freezing in place and aborting as `target_lost`.
        pre_aim = FishShadow(441, 198, 1543, 35.0, (418, 168, 46, 61), 298, source="ai_fish")
        rets = iter([
            CastReticle("miss", 620, 310, 0.9, 0.4, 8, 50),
            CastReticle("miss", 520, 250, 0.9, 0.4, 8, 50),
            CastReticle("miss", 470, 220, 0.9, 0.4, 8, 50),
            CastReticle("hit", 450, 205, 0.94, 0.92, 2, 160),
        ])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=pre_aim,
                ocean_side="left",
                fish_detector=lambda _f: [],
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(result.drop_xy, (450, 205))
        self.assertGreaterEqual(move.call_count, 3)

    def test_coastal_aim_gold_only_refuses_distant_solid_ring_on_ordinary_fish(self) -> None:
        original = FishShadow(194, 424, 1200, 92.0, (168, 407, 52, 34), 446, is_gold=True, source="ai_gold")
        other = FishShadow(640, 329, 1200, 91.0, (614, 311, 52, 38), 91, is_gold=False, source="ai_fish")
        solid = CastReticle("hit", 640, 330, 0.96, 0.96, 0, 120)
        clock = [0.0]
        rets = iter([solid] * 4 + [CastReticle("red", 980, 580, 0.95, 0.72, 0, 110)])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            result = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(rets, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=original,
                ocean_side="left",
                target_quality="gold_only",
                fish_detector=lambda _f: [other],
            )
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.red_xy, (980, 580))

    def test_accept_cancel_pull_hit_policies(self) -> None:
        fish = FishShadow(400.0, 300.0, area_px=200, peak_contrast=35.0, box=(385, 290, 30, 20), dist_to_player=220.0, is_gold=False, source="night_rim")
        hex_misses = [
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 442, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 428, 268, 0.9, 0.4, 8, 50),
            CastReticle("miss", 372, 268, 0.9, 0.4, 8, 50),
            CastReticle("miss", 358, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 372, 332, 0.9, 0.4, 8, 50),
            CastReticle("miss", 428, 332, 0.9, 0.4, 8, 50),
        ]

        clock = [0.0]
        seq_far = iter([*hex_misses, CastReticle("hit", 680, 420, 0.95, 0.95, 0, 120), CastReticle("red", 980, 620, 0.2, 0.7, 0, 400)])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res_far = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(seq_far, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=fish,
                ocean_side="left",
                fish_detector=lambda _f: [fish],
            )
        self.assertEqual(res_far.status, "cancelled")
        self.assertEqual(res_far.cancel_reason, "on_target_miss")

        seq_near = iter([*hex_misses, CastReticle("hit", 460, 320, 0.95, 0.95, 0, 120)])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res_near = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(seq_near, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=fish,
                ocean_side="left",
                fish_detector=lambda _f: [fish],
            )
        self.assertEqual(res_near.status, "hit_cast")
        self.assertEqual(res_near.rejected_sources, ("night_rim",))
        self.assertIsNone(res_near.target_source)

        gold_fish = FishShadow(400.0, 300.0, area_px=200, peak_contrast=35.0, box=(385, 290, 30, 20), dist_to_player=220.0, is_gold=True, source="ai_gold")
        seq_gold = iter([*hex_misses, CastReticle("hit", 440, 310, 0.95, 0.95, 0, 120), CastReticle("red", 980, 620, 0.2, 0.7, 0, 400)])
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res_gold = cv_mod.aim_and_cast_reticle(
                _make_stub_runtime(clock=clock),
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(seq_gold, None)),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                mode="strict",
                initial_target=gold_fish,
                ocean_side="left",
                target_quality="gold_only",
                fish_detector=lambda _f: [gold_fish],
            )
        self.assertEqual(res_gold.status, "cancelled")


class TestCoastalFishingSafety(unittest.TestCase):
    def test_bypass_pier_obstacle_finally_calls_adapter_release_when_up_raises(self) -> None:
        action = cf_mod.CoastalFishingAction()
        release_calls = 0

        class _BoomAdapter:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D"}

            def release(self):
                nonlocal release_calls
                release_calls += 1

            def _down(self, _k):
                pass

            def _up(self, _k):
                raise RuntimeError("key up io failure")

        rt = _make_stub_runtime()
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        pier = np.zeros((720, 1280), dtype=np.uint8)
        pier[40:220, :760] = 255
        call_n = 0

        def _seg(_f, tracker=None):
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                return (ocean, pier)
            rt.stopped = True
            return (ocean, np.zeros_like(pier))

        with (
            patch.object(pier_mod, "segment_coastal_scene", side_effect=_seg),
            patch.object(pier_mod, "coastal_scene_motion", return_value=5.0),
        ):
            with self.assertRaises(RuntimeError):
                action._bypass_pier_obstacle(rt, _BoomAdapter(), "left", tracker=cf_mod.CoastalAdaptiveTracker(), desired_offset_px=140.0, init_frame=np.zeros((720, 1280, 3), dtype=np.uint8), init_ocean=np.zeros((720, 1280), dtype=np.uint8))

        self.assertEqual(release_calls, 2)

    def test_english_map_ocr_respects_header_and_tab_regions(self) -> None:
        frame = _make_map_overlay_frame()
        for region, label in ((MAP_HEADER_ROI, "Display Area Load"), (MAP_TABS_ROI, "Facilities")):
            with self.subTest(label=label):
                runtime = SimpleNamespace(
                    find_text=lambda patterns, *, roi, frame: label if roi == region and label in patterns else None,
                )
                self.assertTrue(_is_map_open(runtime, frame))

    def test_dismiss_stuck_map_overlay_prefers_vk_m_and_rechecks_ocr_before_click(self) -> None:
        map_frame = _make_map_overlay_frame()
        closed_frame = np.full((720, 1280, 3), (80, 120, 160), dtype=np.uint8)

        keys: list[int] = []
        clicks: list[tuple[int, int]] = []
        rt_ok = SimpleNamespace(
            stopped=False,
            find_text=lambda pats, frame=None, **kw: SimpleNamespace(text="区域负荷") if (frame is map_frame and "区域负荷" in pats) else None,
            press_key=lambda k, **kw: keys.append(k) or True,
            capture=lambda: closed_frame,
            click=lambda x, y, **kw: clicks.append((x, y)) or True,
            log=lambda *a, **kw: None,
        )
        self.assertTrue(cf_mod.CoastalFishingAction._dismiss_stuck_map_overlay(rt_ok, map_frame))
        self.assertEqual(keys, [VK_M])
        self.assertEqual(clicks, [])

        keys.clear()
        clicks.clear()
        rt_stuck = SimpleNamespace(
            stopped=False,
            find_text=lambda pats, frame=None, **kw: SimpleNamespace(text="友邻") if "友邻" in pats else None,
            press_key=lambda k, **kw: keys.append(k) or True,
            capture=lambda: map_frame,
            click=lambda x, y, **kw: clicks.append((x, y)) or True,
            log=lambda *a, **kw: None,
        )
        self.assertTrue(cf_mod.CoastalFishingAction._dismiss_stuck_map_overlay(rt_stuck, map_frame))
        self.assertEqual(keys, [VK_M])
        self.assertEqual(clicks, [MAP_CLOSE_PT])


class TestInputEatAndCompetitionHardening(unittest.TestCase):
    def test_runtime_click_hold_alt_releases_key_on_success_and_error(self) -> None:
        events: list[tuple[str, object]] = []

        def _job(ok: bool = True, boom: bool = False):
            def _wait():
                if boom:
                    raise RuntimeError("click failed")
                return SimpleNamespace(succeeded=ok)
            return SimpleNamespace(wait=_wait)

        def _make_rt(*, click_boom: bool = False, up_boom: bool = False, cursor_code: int | None = None):
            rt = Runtime.__new__(Runtime)
            rt._foreground_guard = lambda: None
            rt._use_background_input = lambda: False
            rt.sleep = lambda _s: None
            rt.game_keys = (
                SimpleNamespace(get=lambda name: Binding("key", cursor_code))
                if cursor_code is not None
                else GameKeys()
            )
            rt.controller = SimpleNamespace(
                post_key_down=lambda vk: events.append(("down", vk)) or _job(),
                post_key_up=lambda vk: events.append(("up", vk)) or _job(boom=up_boom),
                post_click=lambda x, y: events.append(("click", (x, y))) or _job(boom=click_boom),
            )
            return rt

        self.assertTrue(_make_rt().click(1146, 160, post_delay=0.0, hold_alt=True))
        self.assertEqual(events, [("down", 0x12), ("click", (1146, 160)), ("up", 0x12)])

        events.clear()
        with self.assertRaisesRegex(RuntimeError, "click failed"):
            _make_rt(click_boom=True, up_boom=True, cursor_code=0xA4).click(1146, 160, post_delay=0.0, hold_alt=True)
        self.assertEqual(events, [("down", 0xA4), ("click", (1146, 160)), ("up", 0xA4)])

    def test_bg_left_up_retry_and_retention(self) -> None:
        results = iter([0, 1])
        fi = Win32ForegroundInput.__new__(Win32ForegroundInput)
        fi.hwnd = 1234
        fi._bg_left_held = True
        fi._bg_left_lparam = 0x00100020
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: 1,
            PostMessageW=lambda *_a: next(results),
        )
        self.assertTrue(fi.bg_left_up())
        self.assertFalse(fi._bg_left_held)
        self.assertEqual(fi._bg_left_lparam, 0)

        fi._bg_left_held = True
        fi._bg_left_lparam = 0x00300040
        fi.user32 = SimpleNamespace(IsWindow=lambda _h: 1, PostMessageW=lambda *_a: 0)
        self.assertFalse(fi.bg_left_up())
        self.assertTrue(fi._bg_left_held)
        self.assertEqual(fi._bg_left_lparam, 0x00300040)

        fi.user32 = SimpleNamespace(IsWindow=lambda _h: 0, PostMessageW=lambda *_a: self.fail("should not post"))
        self.assertTrue(fi.bg_left_up())
        self.assertFalse(fi._bg_left_held)

    def test_swipe_controller_releases_idempotently_when_touch_down_reports_false(self) -> None:
        ups: list[int] = []
        ctrl = SimpleNamespace(
            post_touch_move=lambda *_a: SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True)),
            post_touch_down=lambda *_a: SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=False)),
            post_touch_up=lambda c: ups.append(c) or SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True)),
        )
        ok = swipe_controller(ctrl, (200, 300), (400, 300), duration_ms=100, end_hold_ms=100, sleep_fn=lambda _s: True)
        self.assertFalse(ok)
        self.assertEqual(ups, [0])

    def test_perform_safe_eat_waits_for_overeat_stale_toast_fade_without_double_z(self) -> None:
        frames = iter(["modal", "hud_toast", "hud_clear"])
        keys: list[int] = []
        clock = [0.0]

        def _sleep(s: float) -> None:
            clock[0] += s

        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: next(frames, "hud_clear"),
            sleep=_sleep,
            press_key=lambda k, **kw: keys.append(k) or True,
            click_box=lambda _b, **kw: True,
            ocr=lambda frame=None, **kw: (
                [SimpleNamespace(text="现在还不是很饿", box=(400, 560, 180, 40)), SimpleNamespace(text="取消", box=(860, 410, 88, 46))]
                if frame == "modal"
                else []
            ),
            log=lambda *a, **kw: None,
        )
        fv = SimpleNamespace(
            is_hud_visible=lambda f: f != "modal",
            inspect=lambda f: FoodStatus(
                hud_visible=(f != "modal"),
                hunger_zero=False,
                food_configured=True,
                low_stamina_toast=(f == "hud_toast"),
            ),
        )
        with patch.object(food_mod.task_time, "monotonic", side_effect=lambda: clock[0]):
            ok, eaten, latest = food_mod.perform_safe_eat(
                rt,
                fv,
                "hud_toast",
                max_attempts=2,
                poll_interval_s=0.25,
                stamina_toast_active_fn=lambda f: f == "hud_toast",
            )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(latest, "hud_clear")
        self.assertEqual(keys, ["food"])

    def test_fallback_eat_wires_stamina_toast_callback_across_actions(self) -> None:
        rt = _make_stub_runtime(find_text_fn=lambda *a, **kw: SimpleNamespace(text="没有力气"))
        fv = SimpleNamespace(ready=False)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        fishing_v = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        adapter = SimpleNamespace(release=lambda: None)
        detector = SimpleNamespace(detect=lambda _f: None)
        captured: list[object] = []

        def _fake_eat(_rt, _fv, _ref, **kw):
            cb = kw.get("stamina_toast_active_fn")
            captured.append(cb)
            self.assertTrue(callable(cb))
            assert cb is not None
            self.assertTrue(cb(np.zeros((10, 10, 3), dtype=np.uint8)))
            return (True, 1, None)

        with patch.object(food_mod, "perform_safe_eat", side_effect=_fake_eat):
            for mod, mode_cfg in (
                (il_mod, il_mod._INLAND_MODE_CONFIG),
                (bf_mod, bf_mod._BAZAAR_MODE_CONFIG),
                (cf_mod, cf_mod._COASTAL_MODE_CONFIG),
            ):
                mod.try_fallback_eat(
                    rt,
                    fv,
                    frame,
                    auto_eat=True,
                    exhausted_recoveries=0,
                    reason="low",
                    mode=mode_cfg,
                    fishing_vision=fishing_v,
                    adapter=adapter,
                    dialogue_detector=detector,
                )
        self.assertEqual(len(captured), 3)

    def test_bazaar_same_other_cast_two_frame_dedup(self) -> None:
        a = BazaarOtherCastHit(kind="bobber", cx=500.0, cy=300.0, strength=0.9)
        b_near = BazaarOtherCastHit(kind="bobber", cx=560.0, cy=340.0, strength=0.88)
        b_far = BazaarOtherCastHit(kind="bobber", cx=700.0, cy=300.0, strength=0.88)
        b_diff_kind = BazaarOtherCastHit(kind="line", cx=505.0, cy=302.0, strength=0.88)

        action = bf_mod.BazaarBridgeFishingAction()
        self.assertTrue(action._same_other_cast(a, b_near))
        self.assertFalse(action._same_other_cast(a, b_far))
        self.assertFalse(action._same_other_cast(a, b_diff_kind))

        rt = _make_stub_runtime()
        fv = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with patch.object(bf_mod, "detect_bazaar_other_player_cast", side_effect=[a, b_far]):
            self.assertIsNone(action._confirm_other_player_cast(rt, fv, np.zeros((10, 10, 3), dtype=np.uint8), side="near"))
        with patch.object(bf_mod, "detect_bazaar_other_player_cast", side_effect=[a, b_near]):
            self.assertEqual(action._confirm_other_player_cast(rt, fv, np.zeros((10, 10, 3), dtype=np.uint8), side="near"), b_near)


class TestFishingStaminaRetry(unittest.TestCase):
    def test_bazaar_retries_the_interrupted_fish_without_counting_a_miss(self) -> None:
        first = FishShadow(640.0, 260.0, 500, 40.0, (620, 245, 40, 30), 130.0)
        moved = FishShadow(665.0, 270.0, 490, 40.0, (645, 255, 40, 30), 140.0)
        other = FishShadow(720.0, 310.0, 500, 60.0, (700, 295, 40, 30), 170.0, is_gold=True)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        for failure in ("aim", "confirm", "bite"):
            with self.subTest(failure=failure):
                action = bf_mod.BazaarBridgeFishingAction()
                attempts: list[FishShadow] = []
                meals: list[bool] = []
                tired = False
                dialogue_open = False
                now = 0.0
                cast_started = 0.0

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                def find_text(keywords, **_kwargs):
                    toast_up = tired and (failure != "bite" or now - cast_started >= 1.9)
                    return object() if toast_up and keywords == fv_mod.NO_STAMINA_KEYWORDS else None

                def aim(*_args, initial_target, **_kwargs):
                    nonlocal tired, cast_started
                    attempts.append(initial_target)
                    cast_started = now
                    tired = len(attempts) == 1
                    if tired and failure == "aim":
                        return cv_mod.AimResult("stamina", frame)
                    return cv_mod.AimResult("hit_cast", frame, (640, 260))

                def eat(*_args, pre_eat_ready_fn, pre_eat_settle_s, **_kwargs):
                    nonlocal tired, dialogue_open
                    meals.append(True)
                    tired = False
                    self.assertEqual(pre_eat_settle_s, 0.35)
                    dialogue_open = True
                    self.assertFalse(pre_eat_ready_fn(frame))
                    dialogue_open = False
                    self.assertTrue(pre_eat_ready_fn(frame))
                    return (True, 1, frame)

                real_finish = action._finish_cast_and_reel

                def finish(*args, **kwargs):
                    if len(attempts) == 1:
                        return real_finish(*args, **kwargs)
                    return fsh_mod.CastCaught()

                def detect(*_args, **_kwargs):
                    return [other, moved] if meals else [first]

                runtime = _make_stub_runtime(find_text_fn=find_text)
                runtime.capture = lambda: frame
                runtime.sleep = sleep
                adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
                vision = SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=lambda _frame: not tired or (failure == "bite" and now - cast_started >= 1.9),
                    detect_bite=lambda _frame: None,
                )
                detector = SimpleNamespace(detect=lambda _frame: object() if dialogue_open else None)
                food = SimpleNamespace(ready=False)
                reticle = SimpleNamespace(reticle_ready=False)
                sampler = SimpleNamespace(maybe_capture_lighting_shift=lambda _frame: None,
                                          submit=lambda *_a, **_kw: None)
                stats = Counter()
                stats_tracker = SimpleNamespace(
                    new_catches=0,
                    try_detect_account=lambda *_a, **_kw: "default",
                    note_catch_rarity=lambda *_a, **_kw: None,
                    note_catch_radiant=lambda *_a, **_kw: None,
                    note_last_catch=lambda *_a, **_kw: None,
                    sync=lambda *_a, **_kw: None,
                    flush=lambda *_a, **_kw: False,
                )
                network_guard = SimpleNamespace(
                    check_and_recover=lambda *_a, **_kw: bf_mod.NetworkOk(
                        frame=np.zeros((1, 1, 3), dtype=np.uint8)
                    ),
                )

                with (
                    patch.object(bf_mod, "detect_bazaar_canal_fish", side_effect=detect),
                    patch.object(bf_mod, "aim_and_cast_reticle", side_effect=aim),
                    patch.object(food_mod, "perform_safe_eat", side_effect=eat),
                    patch.object(
                        fv_mod, "retract_if_line_still_active", wraps=fv_mod.retract_if_line_still_active,
                    ) as retract_guard,
                    patch.object(bf_mod.task_time, "monotonic", side_effect=lambda: now),
                    patch.object(action, "_finish_cast_and_reel", side_effect=finish),
                    patch.object(bf_mod, "pitch_to_top_down"),
                ):
                    outcome = action._fish_current_spot(
                        runtime, adapter, reticle, vision, detector, food, sampler,
                        side="north", spot_label="测试桥角", max_catches=1, catches=0, casts=0,
                        bite_timeout=10.0, reel_timeout=10.0, auto_eat=True,
                        record_harvest=False, avoid_competition=False,
                        harvest_counts=Counter(), stats=stats,
                        stats_tracker=stats_tracker, network_guard=network_guard,
                    )

                self.assertEqual(attempts, [first, moved])
                self.assertEqual(meals, [True])
                retract_guard.assert_called_once_with(
                    runtime, adapter, vision, frame, retract_fn=fv_mod.retract_cast_and_wait,
                )
                self.assertEqual(outcome, bf_mod.SpotStop(1, 1, 1))
                self.assertEqual(stats["misses"], 0)

    def test_coastal_cast_wait_reports_exhaustion_separately_from_a_miss(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        def find_text(keywords, **_kwargs):
            return object() if now >= 1.9 and keywords == fv_mod.NO_STAMINA_KEYWORDS else None

        runtime = _make_stub_runtime(find_text_fn=find_text)
        runtime.capture = lambda: frame
        runtime.sleep = sleep
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _frame: now >= 1.9,
            detect_bite=lambda _frame: None,
        )
        with patch.object(cf_mod.task_time, "monotonic", side_effect=lambda: now):
            res = cf_mod.CoastalFishingAction()._finish_cast_and_reel(
                runtime, SimpleNamespace(), vision, SimpleNamespace(detect=lambda _frame: None),
                SimpleNamespace(ready=False), bite_timeout=10.0, reel_timeout=10.0,
                record_harvest=False, cast_idx=1,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                network_guard=cf_mod.NetworkReconnectGuard(),
            )
        self.assertIsInstance(res, fsh_mod.CastStamina)
        assert isinstance(res, fsh_mod.CastStamina)
        self.assertIs(res.frame, frame)

    def test_unconfirmed_cast_only_checks_stamina_before_resuming_patrol(self) -> None:
        for action, extra in (
            (cf_mod.CoastalFishingAction(), {"tracker": cf_mod.CoastalAdaptiveTracker(), "network_guard": cf_mod.NetworkReconnectGuard()}),
            (bf_mod.BazaarBridgeFishingAction(), {"active_side": "left", "network_guard": cf_mod.NetworkReconnectGuard()}),
        ):
            with self.subTest(action=type(action).__name__):
                now = 0.0

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                find_text = Mock(return_value=None)
                runtime = _make_stub_runtime(find_text_fn=find_text)
                runtime.sleep = sleep
                runtime.log = Mock()
                vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _frame: True)
                with patch.object(cf_mod.task_time, "monotonic", side_effect=lambda: now):
                    result = action._finish_cast_and_reel(
                        runtime, SimpleNamespace(), vision, SimpleNamespace(), SimpleNamespace(),
                        bite_timeout=10.0, reel_timeout=10.0, record_harvest=False,
                        cast_idx=1, **extra,
                    )

                self.assertEqual(result, fsh_mod.CastMiss())
                self.assertEqual(find_text.call_count, 1)
                self.assertEqual(find_text.call_args.args, (fv_mod.NO_STAMINA_KEYWORDS,))
                self.assertIn("未确认入水", runtime.log.call_args.args[0])

    def test_reacquiring_a_missing_fish_does_not_fall_back_to_an_unrelated_target(self) -> None:
        original = FishShadow(640.0, 260.0, 500, 40.0, (620, 245, 40, 30), 130.0)
        distant = FishShadow(850.0, 300.0, 500, 40.0, (830, 285, 40, 30), 230.0)
        other_quality = FishShadow(650.0, 265.0, 500, 60.0, (630, 250, 40, 30), 140.0, is_gold=True)
        runtime = _make_stub_runtime()
        with patch.object(runtime, "capture", wraps=runtime.capture) as capture:
            result = cv_mod.reacquire_nearby_fish(runtime, original, lambda _frame: [distant, other_quality])
        self.assertIsNone(result)
        self.assertEqual(capture.call_count, 3)


class TestFishingRecastAfterRetraction(unittest.TestCase):
    def test_bazaar_recasts_at_the_moved_fish_before_resuming_patrol(self) -> None:
        first = FishShadow(495.0, 260.0, 500, 40.0, (475, 245, 40, 30), 180.0)
        moved = FishShadow(700.0, 300.0, 490, 40.0, (680, 285, 40, 30), 156.0)
        other = FishShadow(530.0, 270.0, 520, 64.0, (510, 255, 40, 30), 160.0, is_gold=True)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        for reason in ("escape", "timeout", "repeated_timeout"):
            with self.subTest(reason=reason):
                action = bf_mod.BazaarBridgeFishingAction()
                targets: list[FishShadow] = []
                events = []
                cast_active = False
                retracted = False
                elapsed = 0.0

                def sleep(seconds):
                    nonlocal elapsed
                    elapsed += seconds

                def aim(*_args, initial_target, **_kwargs):
                    nonlocal cast_active
                    self.assertLess(len(targets), 2, "Only one in-place recast is allowed.")
                    targets.append(initial_target)
                    events.append("aim")
                    cast_active = True
                    return cv_mod.AimResult("hit_cast", frame, (495, 260))

                def retract(*_args, **_kwargs):
                    nonlocal cast_active, retracted
                    events.append("retract")
                    cast_active = False
                    retracted = True
                    return True

                def detect(*_args, **_kwargs):
                    if retracted:
                        return [other, moved]
                    return [moved] if cast_active else [first]

                real_finish = action._finish_cast_and_reel

                def finish(*args, **kwargs):
                    if len(targets) == 1 or reason == "repeated_timeout":
                        return real_finish(*args, **kwargs)
                    return fsh_mod.CastCaught()

                def resume_patrol(*_args, **_kwargs):
                    events.append("pitch")
                    if reason == "repeated_timeout":
                        runtime.stopped = True

                runtime = _make_stub_runtime()
                runtime.capture = lambda: frame
                runtime.sleep = sleep
                adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
                vision = SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=lambda _image: not cast_active,
                    detect_bite=lambda _image: None,
                )
                sampler = SimpleNamespace(
                    maybe_capture_lighting_shift=lambda _image: None,
                    submit=lambda *_a, **_kw: None,
                )
                stats = Counter()
                stats_tracker = SimpleNamespace(
                    new_catches=0,
                    try_detect_account=lambda *_a, **_kw: "default",
                    note_catch_rarity=lambda *_a, **_kw: None,
                    note_catch_radiant=lambda *_a, **_kw: None,
                    note_last_catch=lambda *_a, **_kw: None,
                    sync=lambda *_a, **_kw: None,
                    flush=lambda *_a, **_kw: False,
                )
                network_guard = SimpleNamespace(
                    check_and_recover=lambda *_a, **_kw: bf_mod.NetworkOk(
                        frame=np.zeros((1, 1, 3), dtype=np.uint8)
                    ),
                )
                with (
                    patch.object(bf_mod.task_time, "monotonic", side_effect=lambda: elapsed),
                    patch.object(bf_mod, "aim_and_cast_reticle", side_effect=aim),
                    patch.object(bf_mod, "detect_bazaar_canal_fish", side_effect=detect),
                    patch.object(bf_mod, "segment_bazaar_canal", return_value=frame[:, :, 0]),
                    patch.object(bf_mod, "detect_bazaar_bobber",
                                 return_value=(495, 260) if reason == "escape" else None),
                    patch.object(fv_mod, "retract_cast_and_wait", side_effect=retract),
                    patch.object(action, "_finish_cast_and_reel", side_effect=finish),
                    patch.object(bf_mod, "pitch_to_top_down", side_effect=resume_patrol),
                ):
                    outcome = action._fish_current_spot(
                        runtime, adapter, SimpleNamespace(reticle_ready=False), vision,
                        SimpleNamespace(detect=lambda _image: None), SimpleNamespace(ready=False), sampler,
                        side="north", spot_label="测试桥角", max_catches=1, catches=0, casts=0,
                        bite_timeout=8.0, reel_timeout=15.0, auto_eat=True, record_harvest=False,
                        avoid_competition=False, harvest_counts=Counter(), stats=stats,
                        stats_tracker=stats_tracker, network_guard=network_guard,
                    )

                self.assertEqual(targets, [first, moved])
                self.assertEqual(events[:3], ["aim", "retract", "aim"])
                if reason == "repeated_timeout":
                    self.assertEqual(events, ["aim", "retract", "aim", "retract", "pitch"])
                    self.assertEqual(outcome, bf_mod.SpotStopped(0, 2, 0))
                    self.assertEqual(stats["misses"], 2)
                else:
                    self.assertEqual(outcome, bf_mod.SpotStop(1, 2, 0))
                    self.assertEqual(stats["escaped"], int(reason == "escape"))
                    self.assertEqual(stats["misses"], int(reason == "timeout"))

    def test_coastal_timeout_requires_visible_idle_hud_for_a_recast(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for reverted, idle in ((True, True), (True, False), (False, False)):
            with self.subTest(reverted=reverted, idle=idle):
                now = 0.0
                tool_visible = False

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                def retract(*_args, **_kwargs):
                    nonlocal tool_visible
                    tool_visible = idle
                    return reverted

                runtime = _make_stub_runtime()
                runtime.sleep = sleep
                runtime.capture = lambda: frame
                vision = SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=lambda _frame: tool_visible,
                    detect_bite=lambda _frame: None,
                )
                with (
                    patch.object(cf_mod.task_time, "monotonic", side_effect=lambda: now),
                    patch.object(fv_mod, "retract_cast_and_wait", side_effect=retract) as take_in_line,
                ):
                    res = cf_mod.CoastalFishingAction()._finish_cast_and_reel(
                        runtime, SimpleNamespace(), vision, SimpleNamespace(detect=lambda _frame: None),
                        SimpleNamespace(ready=False), bite_timeout=8.0, reel_timeout=15.0,
                        record_harvest=False, cast_idx=1,
                        tracker=cf_mod.CoastalAdaptiveTracker(),
                        network_guard=cf_mod.NetworkReconnectGuard(),
                    )
                take_in_line.assert_called_once()
                self.assertIsInstance(res, fsh_mod.CastMiss)
                assert isinstance(res, fsh_mod.CastMiss)
                self.assertIs(res.frame, frame if reverted and idle else None)


class TestManualStopSummary(unittest.TestCase):
    """每个用例都是钓到两条沙丁鱼，第三竿等咬钩时手动停止。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ledger_root = patch.object(fs_mod, "ROOT", Path(tmp.name))
        ledger_root.start()
        self.addCleanup(ledger_root.stop)

        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.summaries: list[str] = []
        self._caught_count = 0
        adapter = SimpleNamespace(
            bindings=GameKeys(), capture_requires_foreground=False, foreground=lambda: False, check=lambda: None,
            release=lambda: None, release_key=lambda _code: None,
            _down=lambda _binding: None, _up=lambda _binding: None,
        )
        self.runtime = _make_stub_runtime()
        self.runtime.display_profile = DisplayProfile.WINDOWED
        self.runtime.capture = lambda: self.frame
        self.runtime.sleep = self._sleep
        self.runtime.log = lambda text, after_stop=False, **_kw: self.summaries.append(text) if after_stop else None
        self.runtime._foreground_input = lambda: adapter

    def _sleep(self, _seconds: float) -> None:
        if self.runtime.stopped:
            raise TaskStopped("任务已停止。")

    def _finish_cast(self, *_args, **_kwargs):
        if self._caught_count == 2:
            self.runtime.stopped = True
            self.runtime.sleep(0.06)
        self._caught_count += 1
        return fsh_mod.CastCaught(name="沙丁鱼")

    def _run_until_stopped(
        self, module, action, params: dict, *, expected_catches: int = 2, **stubs
    ) -> dict:
        stubs = {
            "Runtime": lambda _context: self.runtime,
            "FishingVision": lambda **_kw: SimpleNamespace(
                bite_ready=True, tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda *_a, **_k: True,
            ),
            "CoastalVision": lambda: SimpleNamespace(reticle_ready=True),
            "DialogueDetector": lambda **_kw: SimpleNamespace(detect=lambda _frame: None),
            "FoodVision": lambda **_kw: SimpleNamespace(ready=False),
            "CoastalSampleCollector": lambda **_kw: SimpleNamespace(
                submit=lambda *_a, **_k: None, maybe_capture_lighting_shift=lambda _frame: None,
            ),
            "ensure_fishing_rod_equipped": lambda *_a, **_kw: True,
            **stubs,
        }
        argv = SimpleNamespace(node_name="test", custom_action_param=json.dumps(params))
        casting_patch = (
            patch.object(casting_mod, "detect_fish_shadows", stubs["detect_fish_shadows"])
            if module is cf_mod else contextlib.nullcontext()
        )
        with (
            patch.multiple(module, **stubs),
            casting_patch,
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
        ):
            self.assertFalse(action.run(object(), argv))
        ledger = json.loads(fs_mod.stats_path().read_text(encoding="utf-8"))
        (day,) = ledger["days"].values()
        (session,) = day["sessions"]
        self.assertEqual(session["status"], "stopped")
        self.assertEqual(session["catches"], expected_catches)
        if expected_catches:
            self.assertEqual(session["fish"], {"沙丁鱼": expected_catches})
        return session

    def test_log_after_stop_goes_to_agent_stdout(self) -> None:
        run_task = Mock()
        runtime = Runtime.__new__(Runtime)
        runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=True), run_task=run_task)
        out = io.StringIO()
        with patch("obsyc.agent.daily.runtime.write_message", return_value=True), contextlib.redirect_stdout(out):
            runtime.log("普通日志")
            runtime.log("渔获汇总", after_stop=True)
        self.assertEqual(out.getvalue(), "渔获汇总\n")
        run_task.assert_not_called()

    def test_coastal_stop_logs_catch_summary(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()
        action._verify_fish_multi_angle = lambda *_a, **_kw: (fish, 0)
        action._finish_cast_and_reel = self._finish_cast
        self._run_until_stopped(
            cf_mod, action, {},
            pitch_to_top_down=lambda *_a, **_kw: None,
            segment_open_ocean=lambda *_a, **_kw: no_sea,
            segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
            detect_ocean_side=lambda *_a, **_kw: "left",
            detect_fish_shadows=lambda *_a, **_kw: [fish],
            aim_and_cast_reticle=lambda *_a, **_kw: cv_mod.AimResult("hit_cast", self.frame, (640, 300)),
        )
        self.assertEqual(
            self.summaries, ["海岸巡逻自动钓鱼已停止：共抛竿 2 次，完成收竿 2 次；渔获统计：沙丁鱼 ×2。"]
        )

    def test_coastal_independent_strategy_with_cache_dispatches_v2(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()
        action._finish_cast_and_reel = self._finish_cast
        calls: list[dict[str, object]] = []
        self.runtime.frame_viewport = SimpleNamespace(content_size=(1280, 720))

        def fake_v2(*_args, **kwargs) -> cv_mod.AimResult:
            calls.append(kwargs)
            return cv_mod.AimResult("hit_cast", self.frame, (640, 300))

        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"OBSYC_DATA_DIR": cache_dir}
        ):
            root = Path(cache_dir) / "config" / "cast_aim_v2"
            root.mkdir(parents=True)
            (root / "coastal-1280x720.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "observer": "cast_reticle_v1",
                        "mode": "coastal",
                        "content_size": [1280, 720],
                        "x": 4.0,
                        "y": 4.0,
                        "observed": [True, True],
                        "needs_local": False,
                    }
                ),
                encoding="utf-8",
            )
            with patch(
                "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
                side_effect=fake_v2,
            ):
                self._run_until_stopped(
                    cf_mod,
                    action,
                    {"cast_strategy": "independent_reticle"},
                    pitch_to_top_down=lambda *_a, **_kw: None,
                    segment_open_ocean=lambda *_a, **_kw: no_sea,
                    segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
                    detect_ocean_side=lambda *_a, **_kw: "left",
                    detect_fish_shadows=lambda *_a, **_kw: [fish],
                    aim_and_cast_reticle=lambda *_a, **_kw: self.fail(
                        "legacy aim must not run for the independent strategy"
                    ),
                )
        self.assertTrue(calls)
        self.assertEqual(calls[0]["calibration_mode"], "coastal")

    def test_coastal_independent_strategy_without_cache_uses_fallback_and_continues_to_aim(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()
        self.runtime.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        stubs = {
            "Runtime": lambda _context: self.runtime,
            "FishingVision": lambda **_kw: SimpleNamespace(
                bite_ready=True, tool_tab_ready=True, rod_action_ready=False,
                is_tool_visible=lambda *_a, **_k: True,
            ),
            "CoastalVision": lambda: SimpleNamespace(reticle_ready=True),
            "DialogueDetector": lambda **_kw: SimpleNamespace(detect=lambda _frame: None),
            "FoodVision": lambda **_kw: SimpleNamespace(ready=False),
            "CoastalSampleCollector": lambda **_kw: SimpleNamespace(
                submit=lambda *_a, **_k: None,
                maybe_capture_lighting_shift=lambda _frame: None,
            ),
            "ensure_fishing_rod_equipped": lambda *_a, **_kw: True,
            "pitch_to_top_down": lambda *_a, **_kw: None,
            "segment_open_ocean": lambda *_a, **_kw: no_sea,
            "segment_coastal_scene": lambda *_a, **_kw: (no_sea, no_sea),
            "detect_ocean_side": lambda *_a, **_kw: "left",
            "detect_fish_shadows": lambda *_a, **_kw: [fish],
            "aim_and_cast_reticle": lambda *_a, **_kw: self.fail(
                "legacy aim must not run for the independent strategy"
            ),
        }
        argv = SimpleNamespace(
            node_name="test",
            custom_action_param=json.dumps({"cast_strategy": "independent_reticle"}),
        )
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(os.environ, {"OBSYC_DATA_DIR": cache_dir}),
            patch.multiple(cf_mod, **stubs),
            patch.object(casting_mod, "detect_fish_shadows", stubs["detect_fish_shadows"]),
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(
                cast_aim_mapping,
                "ensure_cast_aim_ready",
                wraps=cast_aim_mapping.ensure_cast_aim_ready,
            ) as ensure_spy,
            patch(
                "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
                return_value=cv_mod.AimResult("stopped", None),
            ) as independent_aim,
        ):
            self.assertFalse(action.run(object(), argv))
            ensure_spy.assert_called_once()
            ensure_call = ensure_spy.call_args.kwargs
            self.assertEqual(ensure_call["mode"], "coastal")
            tracker = ensure_call["tracker"]
            self.assertIsNotNone(tracker)
            # The automatic measurement fails with these stubbed vision objects;
            # the same startup must still seed the in-memory built-in fallback
            # before aim, without persisting an observed-looking cache.
            self.assertIsNotNone(tracker.reticle_gain)
            cache_root = Path(cache_dir) / "config" / "cast_aim_v2"
            self.assertFalse((cache_root / "coastal-1280x720.json").exists())
            self.assertFalse((cache_root / "reach-coastal-1280x720.json").exists())
            self.assertFalse((cache_root / "local-coastal-1280x720.json").exists())
            independent_aim.assert_called_once()
            independent_kwargs = independent_aim.call_args.kwargs
            self.assertEqual(independent_kwargs["calibration_mode"], "coastal")
            self.assertIs(independent_kwargs["initial_target"], fish)
            self.assertIs(independent_kwargs["session_tracker"], tracker)

    def test_coastal_caught_advances_speed_band_and_persists_it(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()
        caught = 0

        def finish_three_caught(*_args, **_kwargs):
            nonlocal caught
            caught += 1
            if caught == 3:
                self.runtime.stopped = True
            return fsh_mod.CastCaught(name="沙丁鱼")

        action._finish_cast_and_reel = finish_three_caught
        self.runtime.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        trackers: list[cv_mod.CoastalAdaptiveTracker] = []

        def fake_v2(*_args, **kwargs) -> cv_mod.AimResult:
            tracker = kwargs["session_tracker"]
            if not trackers:
                self.assertTrue(
                    tracker.attach_moving_speed_store(
                        MovingSpeedStore("coastal", (1280, 720), sector="up")
                    )
                )
            trackers.append(tracker)
            tracker.note_release_attempt(35.0, 0.0, "direct")
            return cv_mod.AimResult("hit_cast", self.frame, (640, 300))

        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"OBSYC_DATA_DIR": cache_dir}
        ), patch(
            "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
            side_effect=fake_v2,
        ):
            self._run_until_stopped(
                cf_mod,
                action,
                {"cast_strategy": "independent_reticle"},
                expected_catches=3,
                pitch_to_top_down=lambda *_a, **_kw: None,
                segment_open_ocean=lambda *_a, **_kw: no_sea,
                segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
                detect_ocean_side=lambda *_a, **_kw: "left",
                detect_fish_shadows=lambda *_a, **_kw: [fish],
            )
            self.assertEqual(trackers[0].moving_speed_range.direct_max_speed_px_s, 40.0)
            self.assertEqual(trackers[0].moving_speed_range.predict_max_speed_px_s, 95.0)
            loaded = MovingSpeedStore("coastal", (1280, 720), sector="up").load()
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.direct_max_speed_px_s, 40.0)
            self.assertEqual(loaded.predict_max_speed_px_s, 95.0)

    def test_coastal_escape_does_not_train_speed_band_and_clears_attempt(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()

        def finish_with_escape(*_args, **_kwargs):
            self.runtime.stopped = True
            return fsh_mod.CastEscaped(frame=self.frame)

        action._finish_cast_and_reel = finish_with_escape
        self.runtime.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        trackers: list[cv_mod.CoastalAdaptiveTracker] = []

        def fake_v2(*_args, **kwargs) -> cv_mod.AimResult:
            tracker = kwargs["session_tracker"]
            if not trackers:
                self.assertTrue(
                    tracker.attach_moving_speed_store(
                        MovingSpeedStore("coastal", (1280, 720), sector="up")
                    )
                )
            trackers.append(tracker)
            tracker.note_release_attempt(80.0, 0.0, "predict")
            return cv_mod.AimResult("hit_cast", self.frame, (640, 300))

        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"OBSYC_DATA_DIR": cache_dir}
        ), patch(
            "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
            side_effect=fake_v2,
        ):
            self._run_until_stopped(
                cf_mod,
                action,
                {"cast_strategy": "independent_reticle"},
                expected_catches=0,
                pitch_to_top_down=lambda *_a, **_kw: None,
                segment_open_ocean=lambda *_a, **_kw: no_sea,
                segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
                detect_ocean_side=lambda *_a, **_kw: "left",
                detect_fish_shadows=lambda *_a, **_kw: [fish],
            )
            self.assertEqual(trackers[0].moving_speed_range.direct_max_speed_px_s, 38.0)
            self.assertEqual(trackers[0].moving_speed_range.predict_max_speed_px_s, 95.0)
            self.assertIsNone(trackers[0]._last_release_attempt)
            self.assertIsNone(MovingSpeedStore("coastal", (1280, 720), sector="up").load())

    def test_coastal_empty_miss_discards_attempt_without_changing_speed_bands(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        action = cf_mod.CoastalFishingAction()

        def finish_with_empty_miss(*_args, **_kwargs):
            self.runtime.stopped = True
            return fsh_mod.CastMiss(frame=self.frame)

        action._finish_cast_and_reel = finish_with_empty_miss
        self.runtime.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        trackers: list[cv_mod.CoastalAdaptiveTracker] = []

        def fake_v2(*_args, **kwargs) -> cv_mod.AimResult:
            tracker = kwargs["session_tracker"]
            if not trackers:
                self.assertTrue(
                    tracker.attach_moving_speed_store(
                        MovingSpeedStore("coastal", (1280, 720), sector="up")
                    )
                )
            trackers.append(tracker)
            tracker.note_release_attempt(80.0, 0.0, "predict")
            return cv_mod.AimResult("hit_cast", self.frame, (640, 300))

        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"OBSYC_DATA_DIR": cache_dir}
        ), patch(
            "obsyc.agent.cast_aim_entry.aim_and_cast_reticle_v2",
            side_effect=fake_v2,
        ):
            self._run_until_stopped(
                cf_mod,
                action,
                {"cast_strategy": "independent_reticle"},
                expected_catches=0,
                pitch_to_top_down=lambda *_a, **_kw: None,
                segment_open_ocean=lambda *_a, **_kw: no_sea,
                segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
                detect_ocean_side=lambda *_a, **_kw: "left",
                detect_fish_shadows=lambda *_a, **_kw: [fish],
            )
            tracker = trackers[0]
            self.assertEqual(tracker.moving_speed_range.direct_max_speed_px_s, 38.0)
            self.assertEqual(tracker.moving_speed_range.predict_max_speed_px_s, 95.0)
            self.assertIsNone(tracker._last_release_attempt)
            self.assertFalse(
                (Path(cache_dir) / "config" / "cast_aim_v2" / "speed-coastal-1280x720-up.json").exists()
            )

    def test_coastal_range_retry_center_recheck(self) -> None:
        self._check_coastal_range_retry("center_recheck")

    def test_coastal_range_retry_flick_cast(self) -> None:
        self._check_coastal_range_retry("flick_cast")

    def test_coastal_range_retry_adaptive_flick(self) -> None:
        self._check_coastal_range_retry("adaptive_flick")

    def _check_coastal_range_retry(self, strategy: str) -> None:
        fish = FishShadow(410, 190, 500, 40, (390, 175, 40, 30), 325)
        verified = FishShadow(460, 210, 500, 40, (440, 195, 40, 30), 277)
        closer = FishShadow(410, 270, 500, 40, (390, 255, 40, 30), 275)
        sea = np.zeros((720, 1280), dtype=np.uint8)
        sea[:, :560] = 255
        action = cf_mod.CoastalFishingAction()
        action._finish_cast_and_reel = self._finish_cast
        aimed = []
        cooldowns = []
        walked = []
        adapter = self.runtime._foreground_input()
        adapter._down = lambda binding: walked.append(binding)
        clock = [0.0]

        def now():
            clock[0] += 0.03
            return clock[0]

        def detect(*_a, **_kw):
            if len(aimed) == 1 and walked:
                return [closer]
            return [fish]

        def verify(_rt, _ad, _side, target, **_kw):
            return (closer if target == closer else verified, -65)

        def aim(*_a, initial_target, **_kw):
            self.assertEqual(_kw["direct_first_move"], strategy != "center_recheck")
            self.assertEqual(_kw["motion_lead"], strategy == "adaptive_flick")
            self.assertEqual(_kw["adaptive_mode"], "coastal" if strategy == "adaptive_flick" else None)
            aimed.append(initial_target)
            if len(aimed) <= 2:
                return cv_mod.AimResult("cancelled", self.frame, cancel_reason="out_of_range")
            if len(aimed) == 3:
                return cv_mod.AimResult("cancelled", self.frame, cancel_reason="timeout")
            return cv_mod.AimResult("hit_cast", self.frame, (410, 190))

        action._verify_fish_multi_angle = verify
        with patch.object(cf_mod.task_time, "monotonic", side_effect=now):
            self._run_until_stopped(
                cf_mod, action, {"cast_strategy": strategy, "motion_lead": True},
                pitch_to_top_down=lambda *_a, **_kw: None,
                segment_open_ocean=lambda *_a, **_kw: sea,
                segment_coastal_scene=lambda *_a, **_kw: (sea, None),
                detect_ocean_side=lambda *_a, **_kw: "left",
                detect_fish_shadows=detect,
                _cancel_fish_cooldown_s=lambda reason: cooldowns.append(reason) or 0.0,
                aim_and_cast_reticle=aim,
            )
        self.assertTrue(walked)
        self.assertEqual(aimed[:4], [verified, closer, verified, verified])
        self.assertEqual(cooldowns, ["out_of_range", "timeout"])
        self.assertIn("共抛竿 2 次", self.summaries[0])

    def test_coastal_patrol_verifies_lower_fish_before_aiming(self) -> None:
        lower_fish = FishShadow(194, 610, 1300, 92.0, (168, 590, 52, 40), 485, source="ai_fish")
        too_far = FishShadow(105, 612, 1500, 94.0, (79, 592, 52, 40), 568, source="ai_fish")
        sea = np.zeros((720, 1280), dtype=np.uint8)
        sea[:, :560] = 255
        action = cf_mod.CoastalFishingAction()
        action._finish_cast_and_reel = self._finish_cast
        detector_calls = 0
        aimed = []

        def detect(_frame, *, max_y=575, **_kw):
            nonlocal detector_calls
            detector_calls += 1
            if detector_calls > 14:
                self.fail("Coastal patrol passed the reachable lower fish without casting")
            return [fish for fish in (too_far, lower_fish) if fish.cy <= max_y]

        def aim(*_a, initial_target, **_kw):
            aimed.append(initial_target)
            return cv_mod.AimResult("hit_cast", self.frame, (194, 610))

        self._run_until_stopped(
            cf_mod, action, {},
            pitch_to_top_down=lambda *_a, **_kw: None,
            segment_open_ocean=lambda *_a, **_kw: sea,
            segment_coastal_scene=lambda *_a, **_kw: (sea, None),
            detect_ocean_side=lambda *_a, **_kw: "left",
            detect_fish_shadows=detect,
            aim_and_cast_reticle=aim,
        )
        self.assertEqual(set(aimed), {lower_fish})

    def test_coastal_patrol_dismisses_friend_summary_popup_even_when_tab_blurred_true(self) -> None:
        fish = FishShadow(640.0, 300.0, 500, 40.0, (620, 285, 40, 30), 150.0)
        no_sea = np.zeros((720, 1280), dtype=np.uint8)
        popup_state = {"active": False, "dismissed": 0, "pitches": 0}
        action = cf_mod.CoastalFishingAction()

        def _pitch(*_a, **_kw) -> None:
            popup_state["pitches"] += 1

        def _finish(*args, **kwargs):
            res = self._finish_cast(*args, **kwargs)
            if self._caught_count == 1 and popup_state["dismissed"] == 0:
                popup_state["active"] = True
            return res

        def _dismiss(_rt, _frame=None, *, defer_monthly_card_with_skip=False):
            popup_state["dismissed"] += 1
            popup_state["active"] = False
            return (True, self.frame)

        action._verify_fish_multi_angle = lambda *_a, **_kw: (fish, 0)
        action._finish_cast_and_reel = _finish
        # Note: `_run_until_stopped` stubs `is_tool_visible` -> True, proving the social popup check
        # still intercepts and clears the modal even if backdrop-blurred Tab passes template threshold.
        self._run_until_stopped(
            cf_mod, action, {},
            pitch_to_top_down=_pitch,
            has_fishing_blocking_popup_cue=lambda _f: popup_state["active"],
            dismiss_fishing_blocking_popup=_dismiss,
            segment_open_ocean=lambda *_a, **_kw: no_sea,
            segment_coastal_scene=lambda *_a, **_kw: (no_sea, no_sea),
            detect_ocean_side=lambda *_a, **_kw: "left",
            detect_fish_shadows=lambda *_a, **_kw: [fish],
            aim_and_cast_reticle=lambda *_a, **_kw: cv_mod.AimResult("hit_cast", self.frame, (640, 300)),
        )
        self.assertEqual(popup_state["dismissed"], 1)
        # Startup pitch + post-catch 1 pitch + post-popup recovery pitch + post-catch 2 pitch >= 4.
        self.assertGreaterEqual(popup_state["pitches"], 4)

    def test_bazaar_stop_at_first_corner_keeps_its_catches(self) -> None:
        fish = FishShadow(640.0, 260.0, 500, 40.0, (620, 245, 40, 30), 130.0)
        pose = SimpleNamespace(x=-255.0, y=-210.0, yaw_deg=0.0, keyframe="test", inliers=40)
        action = bf_mod.BazaarBridgeFishingAction()
        action._acquire_initial_pose = lambda *_a, **_kw: pose
        action._navigate_to_spot = lambda *_a, **_kw: pose
        action._finish_cast_and_reel = self._finish_cast
        session = self._run_until_stopped(
            bf_mod, action, {"avoid_competition": False},
            pitch_to_top_down=lambda *_a, **_kw: None,
            BazaarBridgeLocalizer=lambda: SimpleNamespace(ready=True),
            detect_bazaar_canal_fish=lambda *_a, **_kw: [fish],
            aim_and_cast_reticle=lambda *_a, **_kw: cv_mod.AimResult("hit_cast", self.frame, (640, 260)),
        )
        self.assertEqual(session["casts"], 2)
        self.assertEqual(
            self.summaries, ["星空街市绕桥钓鱼已停止：共抛竿 2 次，成功钓获 2 条；渔获统计：沙丁鱼 ×2。"]
        )


if __name__ == "__main__":
    unittest.main()
