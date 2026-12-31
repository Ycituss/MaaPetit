"""PR #44 海岸巡逻增强与评审修复专项回归测试（基于 v0.1.18）。"""
from __future__ import annotations

import ast
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from obsyc.agent.action import coastal_fishing as cf_mod
from obsyc.agent.action.coastal_patrol import (
    casting as casting_mod,
    scan as scan_mod,
    turn as turn_mod,
)
from obsyc.agent.coastal_ai import PierAbsent
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.game_keys import Binding
from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.navigation import beacon_nav as bn_mod
from obsyc.agent.navigation import controller as nav_ctrl
from obsyc.agent.navigation import map_return as mr_mod
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.navigation.smooth_turn import SmoothTurnConfig, SmoothTurnServo


def _draw_sprint_button(
    bg_bgr: tuple[int, int, int],
    *,
    with_glow: bool,
    glow_bgr: tuple[int, int, int] = (20, 210, 250),
) -> np.ndarray:
    """在 1280×720 画面右下角绘制带白色小人剪影的奔跑按钮（可选径向暖金光晕）。"""
    rx, ry, rw, rh = bn_mod.SPRINT_GLOW_ROI
    im = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
    cx, cy = rx + rw // 2, ry + rh // 2
    if with_glow:
        cv2.circle(im, (cx, cy), 17, glow_bgr, thickness=6)
        cv2.circle(im, (cx, cy), 11, (45, 50, 58), thickness=-1)
    else:
        dim = tuple(int(c * 0.88) for c in bg_bgr)
        cv2.circle(im, (cx, cy), 16, dim, thickness=-1)
    cv2.circle(im, (cx, cy - 4), 3, (245, 245, 245), thickness=-1)
    cv2.line(im, (cx, cy - 1), (cx - 4, cy + 7), (245, 245, 245), 2)
    cv2.line(im, (cx, cy - 1), (cx + 5, cy + 6), (245, 245, 245), 2)
    return im


def _draw_map_arrow(frame: np.ndarray, cx: int, cy: int, direction: str = "north") -> None:
    """在 M 地图视口内绘制指向指定罗盘主方向的亮橙色等腰三角朝向箭头。"""
    offsets = {
        "north": [[0, -14], [-9, 10], [9, 10]],
        "east": [[14, 0], [-10, -9], [-10, 9]],
        "south": [[0, 14], [-9, -10], [9, -10]],
        "west": [[-14, 0], [10, -9], [10, 9]],
    }[direction]
    pts = np.array([[cx + ox, cy + oy] for ox, oy in offsets], dtype=np.int32)
    cv2.fillConvexPoly(frame, pts, (10, 125, 250))


class _FakeSprintAdapter:
    def __init__(self, *, is_fg: bool = True, allow_bg: bool = False) -> None:
        self.is_fg, self.allow_bg = is_fg, allow_bg
        self.bindings = {"sprint": Binding("key", 160)}
        self.events: list[tuple[str, object]] = []

    def foreground(self) -> bool: return self.is_fg
    def allow_background_input(self) -> bool: return self.allow_bg
    def click_window_key(self, vk: int, seconds: float = 0.04) -> None: self.events.append(("bg_key", (vk, seconds)))
    def _down(self, b: object) -> None: self.events.append(("down", b))
    def _up(self, b: object) -> None: self.events.append(("up", b))
    def release_key(self, code: int) -> None: self.events.append(("up", Binding("key", code)))


class _FakeTurnAdapter:
    def __init__(self) -> None:
        self.bindings = {
            "forward": Binding("key", ord("W")),
            "backward": Binding("key", ord("S")),
            "left": Binding("key", ord("A")),
            "right": Binding("key", ord("D")),
        }
        self.events: list[tuple[str, object]] = []

    def foreground(self) -> bool: return False
    def release(self) -> None: self.events.append(("release", None))
    def release_key(self, code: int) -> None: self.events.append(("release_key", code))
    def check(self) -> None: pass
    def _down(self, b: object) -> None: self.events.append(("down", b))
    def _up(self, b: object) -> None: self.events.append(("up", b))
    def wait(self, sec: float, restore: bool = False) -> None: self.events.append(("wait", round(sec, 3)))


class TestSprintDetectionAndControl(unittest.TestCase):
    """1. 奔跑光晕检测防亮金沙滩透底 + 1.8s 冷却不阻塞刹车。"""

    def test_is_sprinting_distinguishes_real_glow_from_bright_gold_sand(self) -> None:
        self.assertTrue(bn_mod._is_sprinting(_draw_sprint_button((48, 52, 58), with_glow=True)))
        self.assertTrue(
            bn_mod._is_sprinting(
                _draw_sprint_button((105, 175, 210), with_glow=True, glow_bgr=(15, 215, 255))
            )
        )
        self.assertFalse(bn_mod._is_sprinting(_draw_sprint_button((48, 52, 58), with_glow=False)))

        # 整片均匀亮金沙滩与半透明按钮透底必须判 False。
        uniform_sand = np.full((720, 1280, 3), (75, 195, 240), dtype=np.uint8)
        self.assertFalse(bn_mod._is_sprinting(uniform_sand))
        self.assertFalse(bn_mod._is_sprinting(_draw_sprint_button((75, 195, 240), with_glow=False)))

        # 仅 ROI 内涂满均匀纯金（缺乏小人/边框对比度）也必须判 False。
        flat_roi = np.zeros((720, 1280, 3), dtype=np.uint8)
        rx, ry, rw, rh = bn_mod.SPRINT_GLOW_ROI
        flat_roi[ry : ry + rh, rx : rx + rw] = (20, 210, 250)
        self.assertFalse(bn_mod._is_sprinting(flat_roi))

        # 斜向海沙交界（外圈一半蓝海、一半亮金沙滩，按钮落在亮金沙滩上未开奔跑）必须判 False。
        diag = _draw_sprint_button((75, 195, 240), with_glow=False)
        diag[:, : rx - 1] = (195, 130, 30)
        self.assertFalse(bn_mod._is_sprinting(diag))

        # 空帧与小图边界保护。
        self.assertFalse(bn_mod._is_sprinting(np.zeros((100, 100, 3), dtype=np.uint8)))
        self.assertFalse(cf_mod._safe_is_sprinting(np.zeros((0, 0, 3), dtype=np.uint8)))

    def test_ensure_patrol_sprint_cooldown_only_blocks_enable_not_brake(self) -> None:
        sig = inspect.signature(cf_mod._ensure_patrol_sprint)
        self.assertAlmostEqual(sig.parameters["stop_debounce_s"].default, 0.40)
        rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ad = _FakeSprintAdapter()
        noop = lambda _s: None
        # t=10.0 开启成功；t=10.8 再次开启被 1.8s 冷却拦截。
        t1 = cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.0, last_toggle_at=-999.0, want_sprint=True, is_sprinting_fn=lambda _f: False, sleep_fn=noop)
        self.assertEqual((t1, [op for op, _ in ad.events]), (10.0, ["down", "up"]))
        ad.events.clear()
        self.assertEqual(cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.8, last_toggle_at=t1, want_sprint=True, is_sprinting_fn=lambda _f: False, sleep_fn=noop), t1)
        self.assertEqual(ad.events, [])
        # t=10.03（刚加速 0.03s）带独立 last_stop_at 遇鱼刹车 -> 立即放行！
        t_stop = cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.03, last_toggle_at=t1, last_stop_at=-999.0, want_sprint=False, is_sprinting_fn=lambda _f: True, sleep_fn=noop)
        self.assertEqual((t_stop, [op for op, _ in ad.events]), (10.03, ["down", "up"]))
        # t=10.35 连续重复刹车脉冲（dt=0.32 < 0.40s）被防抖拦截；t=10.45（dt=0.42 >= 0.40s）放行。
        ad.events.clear()
        self.assertEqual(cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.35, last_toggle_at=t_stop, last_stop_at=t_stop, want_sprint=False, is_sprinting_fn=lambda _f: True, sleep_fn=noop), t_stop)
        self.assertEqual(ad.events, [])
        t_stop2 = cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.45, last_toggle_at=t_stop, last_stop_at=t_stop, want_sprint=False, is_sprinting_fn=lambda _f: True, sleep_fn=noop)
        self.assertEqual((t_stop2, [op for op, _ in ad.events]), (10.45, ["down", "up"]))
        # 未传 last_stop_at 时，t=10.5（< 1.8s 且 >= 0.40s）同样立即放行刹车。
        ad.events.clear()
        self.assertEqual(cf_mod._ensure_patrol_sprint(rt, ad, frame, now=10.5, last_toggle_at=10.0, want_sprint=False, is_sprinting_fn=lambda _f: True, sleep_fn=noop), 10.5)
        self.assertEqual(len(ad.events), 2)

    def test_ensure_patrol_sprint_releases_shift_on_exception_and_hysteresis(self) -> None:
        rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
        frame, ad = np.zeros((720, 1280, 3), dtype=np.uint8), _FakeSprintAdapter()
        def _boom(_s: float) -> None: raise RuntimeError("sleep interrupted")
        with self.assertRaises(RuntimeError):
            cf_mod._ensure_patrol_sprint(rt, ad, frame, now=5.0, last_toggle_at=-999.0, want_sprint=True, is_sprinting_fn=lambda _f: False, sleep_fn=_boom)
        self.assertEqual([op for op, _ in ad.events], ["down", "up"])
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=110.0, ocean_ratio=0.25, currently_sprinting=False))
        self.assertTrue(cf_mod._should_patrol_sprint(walking=True, err_x=110.0, ocean_ratio=0.25, currently_sprinting=True))
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=20.0, ocean_ratio=0.25, currently_sprinting=False, straight_patrol_ticks=2))
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=20.0, ocean_ratio=0.25, has_fish_candidate=True))
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=20.0, ocean_ratio=0.25, pier_seen_ticks=1))
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=20.0, ocean_ratio=0.25, stall_ticks=1))
        self.assertFalse(cf_mod._should_patrol_sprint(walking=True, err_x=20.0, ocean_ratio=0.25, turn_in_place=True))

    def test_ensure_patrol_sprint_uses_release_key_on_focus_loss_and_skips_unfocused(self) -> None:
        rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 失焦时即使桩对象存在 allow_background_input / click_window_key 也必须直接跳过，绝不走后台死分支。
        ad_bg = _FakeSprintAdapter(is_fg=False, allow_bg=True)
        res = cf_mod._ensure_patrol_sprint(rt, ad_bg, frame, now=12.0, last_toggle_at=3.0, want_sprint=True, is_sprinting_fn=lambda _f: False, sleep_fn=lambda _s: None)
        self.assertEqual(res, 3.0)
        self.assertEqual(ad_bg.events, [])

        # 提供 release_key 时 finally 必须优先调 release_key(code)，避免失焦/停止时 _up() 调 check() 抛错卡键。
        class _FocusLossAdapter:
            def __init__(self) -> None:
                self.bindings = {"sprint": Binding("key", 160)}
                self.events: list[tuple[str, object]] = []
            def foreground(self) -> bool: return True
            def _down(self, b: object) -> None: self.events.append(("down", b.code))
            def _up(self, _b: object) -> None: raise NavigationError("lost focus in _up")
            def release_key(self, code: int) -> None: self.events.append(("release_key", code))

        ad_fg = _FocusLossAdapter()
        t_ok = cf_mod._ensure_patrol_sprint(rt, ad_fg, frame, now=15.0, last_toggle_at=-999.0, want_sprint=True, is_sprinting_fn=lambda _f: False, sleep_fn=lambda _s: None)
        self.assertEqual((t_ok, ad_fg.events), (15.0, [("down", 160), ("release_key", 160)]))
        ad_fg.events.clear()
        with self.assertRaises(RuntimeError):
            cf_mod._ensure_patrol_sprint(rt, ad_fg, frame, now=20.0, last_toggle_at=-999.0, want_sprint=False, is_sprinting_fn=lambda _f: True, sleep_fn=lambda _s: (_ for _ in ()).throw(RuntimeError("stop")))
        self.assertEqual(ad_fg.events, [("down", 160), ("release_key", 160)])

    def test_sprint_sync_skips_stale_frame_and_brakes_on_fresh_capture(self) -> None:
        stale_on = _draw_sprint_button((48, 52, 58), with_glow=True)
        fresh_off = _draw_sprint_button((48, 52, 58), with_glow=False)
        fresh_on = _draw_sprint_button((48, 52, 58), with_glow=True)
        cap_box = {"f": fresh_off}
        rt = SimpleNamespace(stopped=False, capture=lambda: cap_box["f"], log=lambda *a, **kw: None)
        ad = _FakeSprintAdapter()
        syncer = cf_mod._PatrolSprintSync(rt, ad)
        self.assertTrue(syncer.sync(stale_on, 10.0, want=False, sleep_fn=lambda _s: None))
        # 15s 后（远大于 0.12s）再次传入同一旧帧对象 -> 绝不反相二次按 Shift。
        self.assertFalse(syncer.sync(stale_on, 25.0, want=False, sleep_fn=lambda _s: None))
        self.assertEqual(len(ad.events), 2)
        # 实时抓到已退跑新帧 -> 不按；实时抓到仍在奔跑的新帧 -> 立刻刹车；重复传该新帧 -> 跳过。
        self.assertFalse(syncer.brake_live(25.5, sleep_fn=lambda _s: None))
        self.assertEqual(len(ad.events), 2)
        cap_box["f"] = fresh_on
        self.assertTrue(syncer.brake_live(26.0, sleep_fn=lambda _s: None))
        self.assertEqual(len(ad.events), 4)
        self.assertFalse(syncer.sync(fresh_on, 40.0, want=False, sleep_fn=lambda _s: None))
        self.assertEqual(len(ad.events), 4)


class TestNoProactiveBoulderWallPolling(unittest.TestCase):
    """2. 巡逻主循环不再主动轮询岩壁预判，且 dead boulder-wall 辅助已清理。"""

    def test_patrol_loop_removes_boulder_wall_polling_and_dead_helpers(self) -> None:
        self.assertFalse(hasattr(cv_mod, "has_ahead_boulder_wall"))
        self.assertFalse(hasattr(cf_mod, "has_ahead_boulder_wall"))
        self.assertFalse(hasattr(cf_mod.CoastalFishingAction, "_resolve_boulder_wall_obstacle"))
        src = Path(cf_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        for forbidden in (
            "has_ahead_boulder_wall",
            "fast_wall_streak",
            "post_turn_wall_cooldown_until",
            "proactive_boulder_turn",
            "_resolve_boulder_wall_obstacle",
            "allow_background_input",
            "click_window_key",
        ):
            self.assertNotIn(forbidden, names)


class TestSmoothTurnStallStreakAndBackoff(unittest.TestCase):
    """3. 9s quick_stall_streak 递增（>=1 跳过平滑掉头且不二次递增）+ 掉头前运动守护后退。"""

    def test_next_streak_and_try_smooth_turn_skips_when_consecutive_stall(self) -> None:
        self.assertEqual(cf_mod._next_quick_stall_streak(20.0, -999.0, 0), 0)
        self.assertEqual(cf_mod._next_quick_stall_streak(29.0, 20.0, 0), 1)  # 恰好 9.0s 触发递增
        self.assertEqual(cf_mod._next_quick_stall_streak(29.01, 20.0, 2), 0)  # 超出 9.0s 归零
        self.assertEqual(cf_mod._next_quick_stall_streak(33.0, 29.0, 1), 2)
        self.assertEqual(cf_mod._next_quick_stall_streak(36.0, 33.0, 2), 3)
        self.assertEqual(cf_mod._next_quick_stall_streak(38.0, 36.0, 3), 3)  # 封顶 3

        action = cf_mod.CoastalFishingAction()
        rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
        ad = _FakeTurnAdapter()
        order: list[tuple[str, object]] = []

        def _fake_walk(_rt, _ad, keys, dur, **_kw):
            order.append(("backoff", (keys, float(dur))))
            return "done"

        def _fake_smooth(_rt, _ad, _side, **kw):
            order.append(("smooth", kw.get("close_to_rock")))
            return ("right", True)

        # 首次卡阻（next_streak==0）：先执行 >=0.45s 运动守护后退，再平滑掉头（close_to_rock=False 不重复退）。
        with patch.object(action, "_walk_guarded", side_effect=_fake_walk), patch.object(action, "_smooth_turn_around", side_effect=_fake_smooth):
            out = action._try_smooth_turn_with_streak(
                rt, ad, "left", desired_offset_px=45.0, walk_time=20.0, last_turnaround_walk=-999.0, quick_stall_streak=0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(out, ("smooth_turned", "right", 0))
        self.assertEqual(order[0][0], "backoff")
        self.assertEqual(order[0][1][0], ("backward",))
        self.assertGreaterEqual(order[0][1][1], 0.45)
        self.assertLessEqual(order[0][1][1], 0.50)
        self.assertEqual(order[1], ("smooth", False))

        # 9s 内再次卡阻（next_streak==1）：跳过后退和平滑掉头，直接返回 fallback 交给 _do_turnaround。
        order.clear()
        with patch.object(action, "_walk_guarded", side_effect=_fake_walk), patch.object(action, "_smooth_turn_around", side_effect=_fake_smooth):
            out2 = action._try_smooth_turn_with_streak(
                rt, ad, "right", desired_offset_px=45.0, walk_time=25.0, last_turnaround_walk=20.0, quick_stall_streak=0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(out2, ("fallback", "right", 1))
        self.assertEqual(order, [])

    def test_run_loop_escalates_recovery_level_once_without_double_increment(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        ocean[:, :400] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)
        clock = {"t": 100.0}
        recovery_levels: list[int] = []
        backoff_durs: list[float] = []
        smooth_calls = {"n": 0}
        tick = {"n": 0}

        class _Clock:
            @staticmethod
            def monotonic() -> float:
                return clock["t"]

        def _fake_sleep(dt: float) -> None:
            clock["t"] += float(dt)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_fake_sleep,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
            ocr=lambda *a, **kw: (),
            _foreground_input=lambda: _FakeTurnAdapter(),
        )

        # 连续 3 次在 9s 步行窗口内触发急弯死角（turn_in_place_ticks>=10）：
        # 第 1 次走 0.48s 守护后退 + 平滑掉头；第 2/3 次（walk_time 差 <= 9s）跳过平滑直走 _turn_around(1 -> 2)。
        def _fake_analyze(_f, side, **_kw):
            tick["n"] += 1
            return SimpleNamespace(
                ocean_ratio=0.30,
                front_ocean_ratio=0.05,
                ahead_x=None,
                side_x=None,
                steer_err_x=250.0 if side == "left" else -250.0,
                has_ahead_coast=True,
                inland_ocean_ratio=0.0,
            )

        def _fake_walk(_rt, _ad, keys, dur, **_kw):
            if keys == ("backward",):
                backoff_durs.append(float(dur))
            return "done"

        def _fake_smooth(_rt, _ad, side, **_kw):
            smooth_calls["n"] += 1
            clock["t"] += 0.5
            return ("right" if side == "left" else "left", True)

        def _fake_turn_around(_rt, _ad, side, *, recovery_level: int = 0, **_kw):
            recovery_levels.append(int(recovery_level))
            action._last_turnaround_found_coast = True
            if len(recovery_levels) >= 2:
                rt.stopped = True
            return "right" if side == "left" else "left"

        fake_argv = SimpleNamespace(node_name="coastal_fishing", custom_action_param=json.dumps({}))
        patches = (
            patch.object(cf_mod, "task_time", _Clock),
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=MagicMock()),
            patch.object(cf_mod, "FishingSessionTracker", return_value=SimpleNamespace(finish=lambda *a, **kw: None, try_detect_account=lambda *a, **kw: "default", fish_rarity={})),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(cf_mod, "dismiss_fishing_blocking_popup", return_value=(False, None)),
            patch.object(cf_mod, "detect_incoming_call_popup", return_value=None),
            patch.object(casting_mod, "is_map_overlay_frame", return_value=False),
            patch.object(cf_mod, "is_cast_line_active", return_value=False),
            patch.object(cf_mod, "segment_open_ocean", return_value=ocean),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(ocean, empty)),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_ocean_side", return_value="left"),
            patch.object(cf_mod, "detect_fish_shadows", return_value=[]),
            patch.object(cf_mod, "select_fish_shadows", return_value=[]),
            patch.object(cf_mod, "analyze_pier_obstacle", return_value=PierAbsent()),
            patch.object(cf_mod, "analyze_coastline", side_effect=_fake_analyze),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(action, "_walk_guarded", side_effect=_fake_walk),
            patch.object(action, "_smooth_turn_around", side_effect=_fake_smooth),
            patch.object(action, "_turn_around", side_effect=_fake_turn_around),
            patch("obsyc.agent.telemetry.record_task_metrics"),
        )
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            action.run(object(), fake_argv)

        self.assertEqual(smooth_calls["n"], 1)
        self.assertEqual(len(backoff_durs), 1)
        self.assertGreaterEqual(backoff_durs[0], 0.45)
        self.assertLessEqual(backoff_durs[0], 0.50)
        # 严格递增 1 -> 2，证明未在 _do_turnaround 中重复递增成 2 -> 3。
        self.assertEqual(recovery_levels, [1, 2])

    def test_smooth_turn_backoff_stops_on_runtime_stopped_and_releases_key_on_error(self) -> None:
        self.assertGreaterEqual(SmoothTurnConfig().backoff_s, 0.45)
        self.assertLessEqual(SmoothTurnConfig().backoff_s, 0.50)
        action = cf_mod.CoastalFishingAction()
        rt = SimpleNamespace(stopped=False, controller=object(), capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8), sleep=lambda _s: None, log=lambda *a, **kw: None)
        ad = _FakeTurnAdapter()
        yaws: list[int] = []

        def _stop_during_back(*_a, **_kw):
            rt.stopped = True
            return "stopped"

        with patch.object(action, "_walk_guarded", side_effect=_stop_during_back) as m_wg, patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append(dx)):
            self.assertEqual(action._smooth_turn_around(rt, ad, "left", desired_offset_px=45.0, close_to_rock=True, tracker=cf_mod.CoastalAdaptiveTracker()), ("left", False))
        m_wg.assert_called_once()
        self.assertEqual(yaws, [])

        # _walk_guarded 内部 _up() 失焦抛错时，兜底调用 release_key(back.code) 防止 S 键卡住。
        released: list[int] = []
        ad_err = SimpleNamespace(bindings={"backward": Binding("key", 83)}, release_key=lambda c: released.append(c))
        rt_live = SimpleNamespace(stopped=False)
        with patch.object(action, "_walk_guarded", side_effect=NavigationError("focus lost")):
            with self.assertRaises(NavigationError):
                action._backoff_before_smooth_turn(rt_live, ad_err, "left", duration_s=0.48, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual(released, [83])


class TestSmoothTurnUnwindAndVerify(unittest.TestCase):
    """4. SmoothTurnServo / _smooth_turn_around 回正 net_yaw_dx、压俯角严格复核与白浪外扩。"""

    def test_servo_tracks_signed_net_yaw_dx_and_clears_locked_side_on_invalidate(self) -> None:
        servo = SmoothTurnServo("left", SmoothTurnConfig(min_turn_dx=200, converge_start_dx=180, max_total_dx=600))
        self.assertEqual(servo.locked_side, "")
        sent: list[int] = []
        t = 0.0
        for _ in range(3):
            st = servo.step(now=t)
            sent.append(st.yaw_dx)
            self.assertEqual(st.net_yaw_dx, sum(sent))
            t += 0.1
        # 触发一次反向微修（left -> turn_sign=-1，steer_err_x > 0 为过头）。
        st_rev = servo.step(now=t, obs_side="right", oc_px=50_000, has_ahead_coast=True, steer_err_x=160.0)
        self.assertGreater(st_rev.yaw_dx, 0)
        sent.append(st_rev.yaw_dx)
        self.assertEqual(servo.net_yaw_dx, sum(sent))
        self.assertEqual(st_rev.net_yaw_dx, sum(sent))

        # 锁定后压俯角复核失败 -> invalidate_lock 必须清空 locked_side 并保留 net_yaw_dx。
        st_lock = servo.step(now=t + 0.1, obs_side="right", oc_px=60_000, has_ahead_coast=True, steer_err_x=20.0)
        self.assertEqual(st_lock.action, "locked")
        self.assertEqual(servo.locked_side, "right")
        st_inv = servo.invalidate_lock("post_pitch_low_ocean")
        self.assertEqual(st_inv.action, "fallback")
        self.assertEqual(st_inv.target_side, "")
        self.assertEqual(servo.locked_side, "")
        self.assertEqual(st_inv.net_yaw_dx, sum(sent))

    def test_smooth_turn_post_pitch_trims_inland_on_curved_cove(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Ocean on right side (new_side="right" when turning from "left"):
        # First post-pitch frame has curved cove extending into ahead corridor (`ahead_water=0.38 > 0.25`);
        # after 1 inland trim (-120 dx), ahead corridor clears to 0.08 -> smooth turn succeeds on first try!
        oc_curved = np.zeros((720, 1280), dtype=np.uint8)
        oc_curved[:, 560:] = 255
        oc_clear = np.zeros((720, 1280), dtype=np.uint8)
        oc_clear[:, 860:] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)

        rt = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: None, log=lambda *a, **kw: None)
        ad = _FakeTurnAdapter()
        yaws: list[int] = []
        post_pitch_step = {"pitched": False, "n": 0}

        def _fake_pitch(*_a, **_kw) -> None:
            post_pitch_step["pitched"] = True

        def _seg_fn(*_a, **_kw):
            if not post_pitch_step["pitched"]:
                return (oc_clear, empty)
            post_pitch_step["n"] += 1
            return (oc_curved, empty) if post_pitch_step["n"] == 1 else (oc_clear, empty)

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append(dx)),
            patch.object(turn_mod, "segment_coastal_scene", side_effect=_seg_fn),
            patch.object(turn_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(turn_mod, "detect_ocean_side", return_value="right"),
            patch.object(turn_mod, "pitch_to_top_down", side_effect=_fake_pitch),
        ):
            side, ok = action._smooth_turn_around(
                rt,
                ad,
                "left",
                desired_offset_px=45.0,
                close_to_rock=False,
                config=SmoothTurnConfig(min_turn_dx=100, converge_start_dx=80, max_total_dx=900, min_ocean_px=10000),
                step_sleep_s=0.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertTrue(ok)
        self.assertEqual(side, "right")
        self.assertIn(-120, yaws)
        self.assertEqual(action._last_smooth_turn_net_yaw_dx, sum(yaws))

        # Sub-case B: post-pitch faces too far INLAND (`steer_err_x = +260 > +215` for new_side="right") ->
        # must trim SEAWARD (+120 dx), NOT further inland (-120 dx), and keep net_yaw_dx in sync!
        yaws.clear()
        post_pitch_step["pitched"] = False
        post_pitch_step["n"] = 0
        oc_inland = np.zeros((720, 1280), dtype=np.uint8)
        oc_inland[:, 1000:] = 255  # far right edge (~1000 - (640 + 45) = +315 > +215, ahead_water=0)

        def _seg_inland(*_a, **_kw):
            if not post_pitch_step["pitched"]:
                return (oc_clear, empty)
            post_pitch_step["n"] += 1
            return (oc_inland, empty) if post_pitch_step["n"] == 1 else (oc_clear, empty)

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append(dx)),
            patch.object(turn_mod, "segment_coastal_scene", side_effect=_seg_inland),
            patch.object(turn_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(turn_mod, "detect_ocean_side", return_value="right"),
            patch.object(turn_mod, "pitch_to_top_down", side_effect=_fake_pitch),
        ):
            side_b, ok_b = action._smooth_turn_around(
                rt,
                ad,
                "left",
                desired_offset_px=45.0,
                close_to_rock=False,
                config=SmoothTurnConfig(min_turn_dx=100, converge_start_dx=80, max_total_dx=900, min_ocean_px=10000),
                step_sleep_s=0.0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertTrue(ok_b)
        self.assertEqual(side_b, "right")
        self.assertIn(120, yaws)
        self.assertEqual(action._last_smooth_turn_net_yaw_dx, sum(yaws))

    def test_smooth_turn_unwinds_exact_yaw_on_timeout_and_low_post_pitch_ocean(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        full_right_oc = np.zeros((720, 1280), dtype=np.uint8)
        full_right_oc[:, 700:] = 255  # 右侧真实海岸：前向走廊 [540:740] 水比 = 40/200 = 0.20 <= 0.28
        tiny_oc = np.zeros((720, 1280), dtype=np.uint8)
        tiny_oc[:100, 1180:] = 255  # 10_000 px (< min_ocean_px & < 4%)

        # Case A：全程未见海面导致超预算 fallback -> 必须精确回正（sum(dx) == 0）。
        yaw_log: list[int] = []
        rt = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: None, log=lambda *a, **kw: None)
        cfg = SmoothTurnConfig(min_turn_dx=200, converge_start_dx=180, max_total_dx=420, max_duration_s=10.0)
        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaw_log.append(dx) if dx else None),
            patch.object(turn_mod, "segment_coastal_scene", return_value=(empty_oc, empty_oc)),
            patch.object(turn_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(turn_mod, "analyze_coastline", return_value=SimpleNamespace(has_ahead_coast=False, steer_err_x=None, inland_ocean_ratio=0.0)),
        ):
            side, ok = action._smooth_turn_around(rt, _FakeTurnAdapter(), "left", desired_offset_px=45.0, config=cfg, step_sleep_s=0.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side, ok), ("left", False))
        self.assertLess(action._last_smooth_turn_net_yaw_dx, 0)
        self.assertEqual(sum(yaw_log), 0)

        # Case B：主循环锁定但压俯角复核海面像素不足 -> 绝不静默误报成功，且精确回正（sum(dx) == 0）。
        yaw_log.clear()
        cap_calls = {"n": 0}

        def _seg_low_post(_f, **_kw):
            cap_calls["n"] += 1
            return (full_right_oc, empty_oc) if cap_calls["n"] == 1 else (tiny_oc, empty_oc)

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaw_log.append(dx) if dx else None),
            patch.object(turn_mod, "segment_coastal_scene", side_effect=_seg_low_post),
            patch.object(turn_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(turn_mod, "detect_ocean_side", return_value="right"),
            patch.object(
                turn_mod,
                "analyze_coastline",
                return_value=SimpleNamespace(ocean_ratio=0.25, has_ahead_coast=True, steer_err_x=15.0, inland_ocean_ratio=0.0),
            ),
            patch.object(turn_mod, "pitch_to_top_down"),
        ):
            side2, ok2 = action._smooth_turn_around(rt, _FakeTurnAdapter(), "left", desired_offset_px=45.0, config=cfg, step_sleep_s=0.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side2, ok2), ("left", False))
        self.assertEqual(sum(yaw_log), 0)

        # Case C：原始深海掩码为空，依赖 extend_ocean_with_surf 补足晴天白浪后成功锁定并复核通过。
        yaw_log.clear()
        surf_calls = {"n": 0}

        def _ext_surf(_f, _raw, **_kw):
            surf_calls["n"] += 1
            return full_right_oc

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaw_log.append(dx) if dx else None),
            patch.object(turn_mod, "segment_coastal_scene", return_value=(empty_oc, empty_oc)),
            patch.object(turn_mod, "extend_ocean_with_surf", side_effect=_ext_surf),
            patch.object(turn_mod, "detect_ocean_side", return_value="right"),
            patch.object(
                turn_mod,
                "analyze_coastline",
                return_value=SimpleNamespace(ocean_ratio=0.25, has_ahead_coast=True, steer_err_x=10.0, inland_ocean_ratio=0.0),
            ),
            patch.object(turn_mod, "pitch_to_top_down"),
        ):
            side3, ok3 = action._smooth_turn_around(rt, _FakeTurnAdapter(), "left", desired_offset_px=45.0, config=cfg, step_sleep_s=0.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side3, ok3), ("right", True))
        self.assertGreaterEqual(surf_calls["n"], 2)  # 观测 + 压俯角复核均调用了 extend_ocean_with_surf
        self.assertEqual(sum(yaw_log), action._last_smooth_turn_net_yaw_dx)

    def test_smooth_turn_post_pitch_verify_rejects_bad_coast_geometry(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        good_oc = np.zeros((720, 1280), dtype=np.uint8)
        good_oc[:, 700:] = 255  # ahead_water = 0.20 <= 0.28
        wide_ahead_oc = np.zeros((720, 1280), dtype=np.uint8)
        wide_ahead_oc[:, 660:] = 255  # ahead_water = 80/200 = 0.40 > 0.28
        cfg = SmoothTurnConfig(min_turn_dx=200, converge_start_dx=180, max_total_dx=420, max_duration_s=10.0)
        rt = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: None, log=lambda *a, **kw: None)

        bad_cases = (
            ("no_ahead_coast", good_oc, SimpleNamespace(ocean_ratio=0.25, has_ahead_coast=False, steer_err_x=10.0, inland_ocean_ratio=0.0)),
            ("high_inland_ratio", good_oc, SimpleNamespace(ocean_ratio=0.25, has_ahead_coast=True, steer_err_x=10.0, inland_ocean_ratio=cfg.max_inland_ocean_ratio)),
            ("high_ahead_water", wide_ahead_oc, SimpleNamespace(ocean_ratio=0.25, has_ahead_coast=True, steer_err_x=10.0, inland_ocean_ratio=0.0)),
            ("far_inland_err", good_oc, SimpleNamespace(has_ahead_coast=True, steer_err_x=-302.0, inland_ocean_ratio=0.0, ocean_ratio=0.045)),
        )
        for tag, post_oc, post_coast in bad_cases:
            yaw_log: list[int] = []
            seg_n = {"n": 0}
            ana_n = {"n": 0}

            def _seg(_f, _post=post_oc, **_kw):
                seg_n["n"] += 1
                return (good_oc, empty_oc) if seg_n["n"] == 1 else (_post, empty_oc)

            def _ana(_f, _side, _pc=post_coast, **_kw):
                ana_n["n"] += 1
                return SimpleNamespace(has_ahead_coast=True, steer_err_x=10.0, inland_ocean_ratio=0.0) if ana_n["n"] == 1 else _pc

            with (
                patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaw_log.append(dx) if dx else None),
                patch.object(turn_mod, "segment_coastal_scene", side_effect=_seg),
                patch.object(turn_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
                patch.object(turn_mod, "detect_ocean_side", return_value="right"),
                patch.object(turn_mod, "analyze_coastline", side_effect=_ana),
                patch.object(turn_mod, "pitch_to_top_down"),
            ):
                side, ok = action._smooth_turn_around(rt, _FakeTurnAdapter(), "left", desired_offset_px=45.0, config=cfg, step_sleep_s=0.0, tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertEqual((side, ok), ("left", False), tag)
            self.assertGreaterEqual(ana_n["n"], 2, tag)
            self.assertEqual(sum(yaw_log), 0, tag)


class TestMapReturnAndCancelTracking(unittest.TestCase):
    """5. 大地图定位复用开图、多环撞边早停、360° 环海方位、必取消追踪、下视野双帧与开局内陆保护。"""

    def test_locate_keeps_map_open_by_default_and_stops_early_on_edge_mad(self) -> None:
        base_map = np.full((720, 1280, 3), (95, 145, 95), dtype=np.uint8)
        _draw_map_arrow(base_map, 520, 290)
        keys: list[int] = []; clicks: list[tuple[int, int]] = []
        is_open = lambda kw, roi=None, frame=None: (950, 40) if ("区域负荷" in str(kw) or "友邻" in str(kw)) else None
        rt = SimpleNamespace(stopped=False, capture=lambda: base_map, find_text=is_open, press_key=lambda k, post_delay=0.0: keys.append(k), click=lambda x, y, post_delay=0.0: clicks.append((x, y)), swipe=lambda *a, **kw: False, ocr=lambda roi=None, frame=None: (), log=lambda *a, **kw: None)
        with patch.object(bn_mod, "open_map", return_value=True):
            res = mr_mod.locate_player_on_map_4way(rt)
        self.assertTrue(res["found"] and res["map_open"] and res["frame"] is not None)
        self.assertEqual((keys, clicks), ([], []))
        # 全静止无玩家地图：MAD == 0 < 1.5，4 个方向各撞边 1 次即早停，绝不空耗 16 步。
        static_land = np.full((720, 1280, 3), (95, 145, 95), dtype=np.uint8)
        swipes_seen: list[tuple[int, int, int, int]] = []
        rt_static = SimpleNamespace(stopped=False, capture=lambda: static_land, find_text=is_open, press_key=lambda k, post_delay=0.0: keys.append(k), click=lambda x, y, post_delay=0.0: clicks.append((x, y)), swipe=lambda x1, y1, x2, y2, **kw: swipes_seen.append((x1, y1, x2, y2)), ocr=lambda roi=None, frame=None: (), log=lambda *a, **kw: None)
        res_s = mr_mod.locate_player_on_map_4way(rt_static, max_swipes=16)
        self.assertFalse(res_s["found"])
        self.assertEqual((len(res_s["swipes"]), len(swipes_seen)), (4, 4))

    def test_locate_multistep_spiral_covers_expanded_map(self) -> None:
        # 构造 2D 网格地图：玩家位于 (0, -2)（远离原点需多步螺旋才能到达）。
        state = {"x": 0, "y": 0}
        frames: dict[tuple[int, int], np.ndarray] = {}

        def _tile(gx: int, gy: int) -> np.ndarray:
            key = (gx, gy)
            if key not in frames:
                im = np.full((720, 1280, 3), (80 + (gx * 25) % 80, 125 + (gy * 25) % 80, 90), dtype=np.uint8)
                cv2.rectangle(im, (300 + gx * 40, 180 + gy * 30), (380 + gx * 40, 250 + gy * 30), (140, 160, 110), -1)
                if key == (1, -1):
                    _draw_map_arrow(im, 600, 260)
                frames[key] = im
            return frames[key]

        def _swipe(x1: int, y1: int, x2: int, y2: int, **_kw) -> None:
            dx = -1 if x2 > x1 else (1 if x2 < x1 else 0)
            dy = -1 if y2 > y1 else (1 if y2 < y1 else 0)
            state["x"] = max(-2, min(2, state["x"] + dx))
            state["y"] = max(-2, min(2, state["y"] + dy))

        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: _tile(state["x"], state["y"]),
            find_text=lambda kw, roi=None, frame=None: (950, 40) if ("区域负荷" in str(kw) or "友邻" in str(kw)) else None,
            press_key=lambda *a, **kw: None,
            click=lambda *a, **kw: None,
            swipe=_swipe,
            ocr=lambda roi=None, frame=None: (),
            log=lambda *a, **kw: None,
        )
        res = mr_mod.locate_player_on_map_4way(rt, max_swipes=16)
        self.assertTrue(res["found"])
        self.assertGreater(len(res["swipes"]), 4)
        self.assertTrue(res["map_open"])

    def test_find_nearest_map_coast_bearing_360_and_ignores_inland_lake(self) -> None:
        rx, ry, rw, rh = mr_mod.MAP_VIEWPORT_ROI
        ocean_bgr = (210, 150, 50)
        land_bgr = (92, 152, 96)
        px, py = rx + rw // 2, ry + rh // 2

        def _base_with_lake() -> np.ndarray:
            im = np.full((720, 1280, 3), land_bgr, dtype=np.uint8)
            # 在玩家紧邻处画一个被陆地完全包围的内陆小湖，必须被忽略！
            cv2.circle(im, (px + 45, py), 24, ocean_bgr, thickness=-1)
            return im

        # 纯内陆 + 内陆小湖 -> 返回 None。
        self.assertIsNone(mr_mod.find_nearest_map_coast_bearing(_base_with_lake(), (px, py)))

        # 东/南/西/北 四个方向外海分别连通视口对应边界。
        for expected_dir, expected_deg, painter in (
            ("east", 90.0, lambda im: cv2.rectangle(im, (rx + rw - 110, ry), (rx + rw, ry + rh), ocean_bgr, -1)),
            ("south", 180.0, lambda im: cv2.rectangle(im, (rx + 420, ry + rh - 90), (rx + rw, ry + rh), ocean_bgr, -1)),
            ("west", 270.0, lambda im: cv2.rectangle(im, (rx, ry + 110), (rx + 120, ry + rh - 60), ocean_bgr, -1)),
            ("north", 0.0, lambda im: cv2.rectangle(im, (rx + 260, ry), (rx + rw, ry + 85), ocean_bgr, -1)),
        ):
            im = _base_with_lake()
            painter(im)
            info = mr_mod.find_nearest_map_coast_bearing(im, (px, py))
            self.assertIsNotNone(info, expected_dir)
            self.assertEqual(info["direction"], expected_dir)
            diff = abs((info["bearing_deg"] - expected_deg + 180.0) % 360.0 - 180.0)
            self.assertLessEqual(diff, 25.0, (expected_dir, info))
            # 距离必须远大于紧邻的内陆小湖（45 - 24 = 21px）。
            self.assertGreater(info["distance_px"], 100.0, (expected_dir, info))

    def test_cancel_map_tracking_and_return_reuses_open_map_and_always_cancels(self) -> None:
        map_state = {"open": True, "canceled": False}
        pressed: list[int] = []; clicked: list[tuple[int, int]] = []
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        def _find_text(kw, roi=None, frame=None):
            if roi in (bn_mod.MAP_HEADER_ROI, bn_mod.MAP_TABS_ROI): return (950, 40) if map_state["open"] else None
            if roi == bn_mod.MAP_TRACK_BTN_ROI and "取消寻找" in str(kw) and not map_state["canceled"]:
                return OCRHit("取消寻找", (1105, 513, 60, 28), 0.98)
            return None
        def _click(x: int, y: int, post_delay: float = 0.0) -> None:
            clicked.append((x, y))
            if (x, y) == (1135, 527): map_state["canceled"] = True
        def _press(k: int, post_delay: float = 0.0) -> None:
            pressed.append(k)
            if k == bn_mod.VK_M: map_state["open"] = False
        rt_c = SimpleNamespace(stopped=False, capture=lambda: dummy, find_text=_find_text, click=_click, click_text=lambda *a, **kw: None, press_key=_press)
        self.assertTrue(bn_mod.cancel_map_tracking(rt_c, target_name="艾莎莎尼", map_already_open=True))
        self.assertTrue(map_state["canceled"] and bn_mod.VK_M in pressed and (1135, 527) in clicked)

        # 远于 260px 的同屏外海 -> 复用已开地图 (map_already_open=True) 且提前见海/异常均必调 cancel_map_tracking。
        map_frame = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        rx, ry, rw, rh = mr_mod.MAP_VIEWPORT_ROI
        cv2.rectangle(map_frame, (rx + rw - 100, ry), (rx + rw, ry + rh), (210, 150, 50), -1)
        _draw_map_arrow(map_frame, 560, 260)
        ocean_left = np.zeros((720, 1280), dtype=np.uint8); ocean_left[:, :500] = 255
        logs: list[str] = []; start_kwargs: list[dict] = []; cancel_calls: list[str | None] = []
        rt_r = SimpleNamespace(stopped=False, controller=object(), capture=lambda: map_frame, sleep=lambda _s: None, log=lambda msg, **_kw: logs.append(str(msg)), find_text=lambda kw, roi=None, frame=None: (950, 40) if "区域负荷" in str(kw) else None, press_key=lambda *a, **kw: None, click=lambda *a, **kw: None, ocr=lambda *a, **kw: ())

        class _EarlyStopNav:
            def __init__(self, _rt) -> None: pass
            def navigate_to(self, target_name: str, *, timeout_s: float = 65.0, arrival_check_fn=None) -> bool:
                dark_sea = np.full((720, 1280, 3), (185, 115, 25), dtype=np.uint8)
                assert arrival_check_fn(dark_sea) is False and arrival_check_fn(dark_sea) is True
                return True

        with patch.object(bn_mod, "start_map_tracking", side_effect=lambda _r, _t, **kw: start_kwargs.append(kw) or True), patch.object(bn_mod, "cancel_map_tracking", side_effect=lambda _r, **kw: cancel_calls.append(kw.get("target_name")) or True), patch.object(bn_mod, "BeaconNavigator", _EarlyStopNav), patch.object(mr_mod, "relative_camera"), patch("obsyc.agent.coastal_vision.extend_ocean_with_surf", side_effect=lambda _f, oc: oc), patch("obsyc.agent.coastal_vision.detect_ocean_side", return_value="left"):
            side, ok, _ = mr_mod.return_to_coast_via_map(
                rt_r, _FakeTurnAdapter(), segment_fn=lambda _f: ocean_left, allow_npc_fallback=True
            )
        self.assertEqual((side, ok, start_kwargs, cancel_calls), ("left", True, [{"map_already_open": True}], ["艾莎莎尼"]))
        self.assertTrue(any("最近环海位于东侧" in m for m in logs))

        cancel_calls.clear()
        class _ErrNav:
            def __init__(self, _rt) -> None: pass
            def navigate_to(self, *a, **kw) -> bool: raise NavigationError("lost beacon")
        with patch.object(bn_mod, "start_map_tracking", return_value=True), patch.object(bn_mod, "cancel_map_tracking", side_effect=lambda _r, **kw: cancel_calls.append(kw.get("target_name")) or True), patch.object(bn_mod, "BeaconNavigator", _ErrNav):
            side_e, ok_e, _ = mr_mod.return_to_coast_via_map(
                rt_r, _FakeTurnAdapter(), segment_fn=lambda _f: ocean_left, allow_npc_fallback=True
            )
        self.assertEqual((side_e, ok_e, cancel_calls), (None, False, ["艾莎莎尼"]))

    def test_coast_visible_checker_rejects_upper_sky_and_requires_two_frames(self) -> None:
        upper_only = np.zeros((720, 1280), dtype=np.uint8)
        upper_only[:340, :] = 255  # 仅上半屏（蓝天/远海）
        lower_sea = np.zeros((720, 1280), dtype=np.uint8)
        lower_sea[380:, :] = 255
        deep_sea_bgr = np.full((720, 1280, 3), (185, 115, 25), dtype=np.uint8)
        bright_sky_bgr = np.full((720, 1280, 3), (250, 232, 200), dtype=np.uint8)  # H≈105, S≈51, V=250

        mask_box = {"m": upper_only}
        chk = mr_mod.make_coast_visible_checker(lambda _f: mask_box["m"])
        self.assertFalse(chk(deep_sea_bgr))
        self.assertFalse(chk(deep_sea_bgr))

        # 下半屏高亮度浅天蓝误检 -> 被去天蓝规则过滤。
        mask_box["m"] = lower_sea
        self.assertFalse(chk(bright_sky_bgr))
        self.assertFalse(chk(bright_sky_bgr))

        # 真实下视野深海：单帧 False，被天空打断后重置，连续 2 帧才 True。
        self.assertFalse(chk(deep_sea_bgr))
        mask_box["m"] = upper_only
        self.assertFalse(chk(deep_sea_bgr))
        mask_box["m"] = lower_sea
        self.assertFalse(chk(deep_sea_bgr))
        self.assertTrue(chk(deep_sea_bgr))

    def test_startup_pier_recovery_failure_and_mid_patrol_map_policy(self) -> None:
        action = cf_mod.CoastalFishingAction()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        logs: list[str] = []

        fake_rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: blank,
            sleep=lambda _s: None,
            ocr=lambda *_a, **_kw: (),
            log=lambda msg, **_kw: logs.append(str(msg)),
            _foreground_input=lambda: _FakeTurnAdapter(),
        )
        fake_argv = SimpleNamespace(node_name="coastal_fishing", custom_action_param=json.dumps({}))
        with (
            patch.object(cf_mod, "Runtime", return_value=fake_rt),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=MagicMock()),
            patch.object(cf_mod, "FishingSessionTracker", return_value=SimpleNamespace(finish=lambda *a, **kw: None, try_detect_account=lambda *a, **kw: "default", fish_rarity={})),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(cf_mod, "pitch_to_top_down"),
            patch.object(scan_mod, "pitch_to_top_down"),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod, "segment_open_ocean", return_value=empty_oc),
            patch.object(cf_mod, "detect_ocean_side", return_value=None),
            patch.object(cf_mod, "return_to_coast_via_map") as m_map_ret,
            patch.object(cf_mod, "recover_position", return_value=False) as recover,
            patch("obsyc.agent.telemetry.record_task_metrics"),
        ):
            for params in ({}, {"auto_recover": False}, {"auto_recover": "false"},
                           {"patrol_only": True, "auto_recover": True}):
                fake_argv.custom_action_param = json.dumps(params)
                action.run(object(), fake_argv)
                recover.assert_not_called()
            self.assertTrue(any("附近未检测到海岸" in m for m in logs))
            fake_argv.custom_action_param = json.dumps({"auto_recover": True})
            ok = action.run(object(), fake_argv)
        self.assertFalse(bool(getattr(ok, "success", ok)))
        m_map_ret.assert_not_called()
        recover.assert_called_once()
        self.assertTrue(any("码头自动脱离失败" in m for m in logs))

        # 巡逻中途丢海（allow_map_return=True）触发返海；allow_map_return=False 不触发。
        rt_mid = SimpleNamespace(stopped=False, controller=object(), capture=lambda: blank, sleep=lambda _s: None, log=lambda *a, **kw: None)
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(scan_mod, "segment_coastal_scene", return_value=(empty_oc, empty_oc)),
            patch.object(scan_mod, "return_to_coast_via_map", return_value=("right", True, "小渔")) as m_ret,
        ):
            side, rec_ok = action._reacquire_lost_coast(rt_mid, _FakeTurnAdapter(), "left", desired_offset_px=45.0, allow_map_return=True, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side, rec_ok), ("right", True))
        m_ret.assert_called_once()
        self.assertEqual(action._cached_player_name, "小渔")
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(scan_mod, "segment_coastal_scene", return_value=(empty_oc, empty_oc)),
            patch.object(action, "_walk_guarded", return_value="done"),
            patch.object(scan_mod, "return_to_coast_via_map") as m_skip,
        ):
            self.assertEqual(
                action._reacquire_lost_coast(rt_mid, _FakeTurnAdapter(), "left", desired_offset_px=45.0, allow_map_return=False, tracker=cf_mod.CoastalAdaptiveTracker()),
                (None, False),
            )
            m_skip.assert_not_called()

    def test_mid_patrol_resets_only_after_scans_and_map_fail(self) -> None:
        action = cf_mod.CoastalFishingAction()
        action._cached_player_name = None
        rt = SimpleNamespace(stopped=False)
        for scan_side, map_side, reset_side, expected in (
            ("left", None, None, ["scan"]),
            (None, "right", None, ["scan", "scan", "map"]),
            (None, None, "left", ["scan", "scan", "map", "reset"]),
            (None, None, None, ["scan", "scan", "map", "reset"]),
        ):
            with self.subTest(expected=expected, reset_side=reset_side):
                events = []

                def scan(*args, **kwargs):
                    events.append("scan")
                    return scan_side, scan_side is not None, None

                def map_return(*args, **kwargs):
                    events.append("map")
                    return map_side, map_side is not None, None

                def recover():
                    events.append("reset")
                    return reset_side

                with patch.object(action, "_scan_360_in_place", side_effect=scan), patch.object(
                    scan_mod, "return_to_coast_via_map", side_effect=map_return
                ):
                    side, ok = action._reacquire_lost_coast(
                        rt, _FakeTurnAdapter(), "right", desired_offset_px=45.0,
                        tracker=cf_mod.CoastalAdaptiveTracker(), pier_recovery=recover,
                    )
                self.assertEqual(events, expected)
                self.assertEqual(side, scan_side or map_side or reset_side)
                self.assertEqual(ok, side is not None)

    def test_expiry_during_map_return_skips_pier_visit(self) -> None:
        action = cf_mod.CoastalFishingAction()
        action._cached_player_name = None
        recover = MagicMock()
        with patch.object(action, "_scan_360_in_place", return_value=(None, False, None)), patch.object(
            scan_mod, "return_to_coast_via_map", return_value=(None, False, None)
        ) as map_return:
            result = action._reacquire_lost_coast(
                SimpleNamespace(stopped=False), _FakeTurnAdapter(), "left", desired_offset_px=45.0,
                tracker=cf_mod.CoastalAdaptiveTracker(), pier_recovery=recover,
                stop_pending=lambda: map_return.called,
            )
        self.assertEqual(result, (None, False))
        map_return.assert_called_once()
        recover.assert_not_called()

    def test_heading_4dirs_and_near_coast_direct_walk_with_fallback(self) -> None:
        for direction, exp_deg in (("north", 0.0), ("east", 90.0), ("south", 180.0), ("west", 270.0)):
            im = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
            _draw_map_arrow(im, 540, 260, direction)
            hdg = mr_mod.estimate_map_player_heading_deg(im, (540, 260))
            self.assertIsNotNone(hdg, direction)
            diff = abs((hdg - exp_deg + 180.0) % 360.0 - 180.0)
            self.assertLessEqual(diff, 5.0, (direction, hdg))

        rx, ry, rw, rh = mr_mod.MAP_VIEWPORT_ROI
        near_map = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        cv2.rectangle(near_map, (rx + rw - 120, ry), (rx + rw, ry + rh), (210, 150, 50), -1)
        _draw_map_arrow(near_map, rx + rw - 260, 260, "north")  # 距东岸 ~140px <= 260px，朝北需右转 +90°
        sea_f = np.full((720, 1280, 3), (185, 115, 25), dtype=np.uint8)
        sea_oc = np.zeros((720, 1280), dtype=np.uint8); sea_oc[360:, :640] = 255
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        st = {"open": True, "step": 0}
        yaws: list[int] = []

        def _cap_ok():
            if st["open"]: return near_map
            st["step"] += 1
            return sea_f if st["step"] >= 2 else np.full((720, 1280, 3), (70 + st["step"] * 10, 90, 80), dtype=np.uint8)

        rt_ok = SimpleNamespace(
            stopped=False, controller=object(), capture=_cap_ok, sleep=lambda _s: None, log=lambda *a, **kw: None,
            find_text=lambda kw, roi=None, frame=None: (950, 40) if st["open"] and "区域负荷" in str(kw) else None,
            press_key=lambda k, post_delay=0.0: st.__setitem__("open", False) if k == bn_mod.VK_M else None,
            click=lambda *a, **kw: None, ocr=lambda *a, **kw: (),
        )
        ad_ok = _FakeTurnAdapter()
        with (
            patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append(dx) if dx else None),
            patch.object(bn_mod, "start_map_tracking") as m_start,
            patch.object(bn_mod, "cancel_map_tracking") as m_cancel,
            patch("obsyc.agent.coastal_vision.extend_ocean_with_surf", side_effect=lambda _f, oc: oc),
            patch("obsyc.agent.coastal_vision.detect_ocean_side", return_value="left"),
        ):
            res = mr_mod.return_to_coast_via_map(rt_ok, ad_ok, segment_fn=lambda f: sea_oc if f is sea_f else empty_oc)
        self.assertEqual(res[:2], ("left", True))
        self.assertGreater(sum(yaws), 500)  # 右转约 +90° (+720px)
        m_start.assert_not_called(); m_cancel.assert_not_called()
        self.assertEqual(sum(1 for op, _ in ad_ok.events if op == "down"), sum(1 for op, _ in ad_ok.events if op == "up"))

        # 默认关闭 NPC 回退：直行卡阻或全屏陆地腹地均不得追踪「艾莎莎尼」，并安全关图返回本地找海。
        st2 = {"open": True}
        static_3d = np.full((720, 1280, 3), (85, 85, 85), dtype=np.uint8)
        rt_blk = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: near_map if st2["open"] else static_3d,
            sleep=lambda _s: None, log=lambda *a, **kw: None,
            find_text=lambda kw, roi=None, frame=None: (950, 40) if st2["open"] and "区域负荷" in str(kw) else None,
            press_key=lambda k, post_delay=0.0: st2.__setitem__("open", False) if k == bn_mod.VK_M else None,
            click=lambda *a, **kw: None, ocr=lambda *a, **kw: (),
        )
        with (
            patch.object(mr_mod, "relative_camera"),
            patch.object(bn_mod, "start_map_tracking", return_value=False) as m_fb_default,
        ):
            res_default = mr_mod.return_to_coast_via_map(rt_blk, _FakeTurnAdapter(), segment_fn=lambda _f: empty_oc)
        self.assertEqual(res_default[:2], (None, False))
        m_fb_default.assert_not_called()

        # 显式开启 allow_npc_fallback=True 时仍保留旧回退契约：卡阻早停 -> map_already_open=False；腹地 -> True。
        st2["open"] = True
        with (
            patch.object(mr_mod, "relative_camera"),
            patch.object(bn_mod, "start_map_tracking", return_value=False) as m_fb,
        ):
            mr_mod.return_to_coast_via_map(
                rt_blk, _FakeTurnAdapter(), segment_fn=lambda _f: empty_oc, allow_npc_fallback=True
            )
        m_fb.assert_called_once_with(rt_blk, "艾莎莎尼", map_already_open=False)

        inland_map = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        _draw_map_arrow(inland_map, 540, 260, "north")
        inland_st = {"open": True}
        rt_in = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: inland_map, sleep=lambda _s: None, log=lambda *a, **kw: None,
            find_text=lambda kw, roi=None, frame=None: (950, 40) if inland_st["open"] and "区域负荷" in str(kw) else None,
            press_key=lambda k, post_delay=0.0: inland_st.__setitem__("open", False) if k == bn_mod.VK_M else None,
            click=lambda *a, **kw: None, ocr=lambda *a, **kw: (),
        )
        with patch.object(bn_mod, "start_map_tracking", return_value=False) as m_in_default:
            res_in = mr_mod.return_to_coast_via_map(rt_in, _FakeTurnAdapter(), segment_fn=lambda _f: empty_oc)
        self.assertEqual(res_in[:2], (None, False))
        self.assertFalse(inland_st["open"])
        m_in_default.assert_not_called()

        inland_st["open"] = True
        with patch.object(bn_mod, "start_map_tracking", return_value=False) as m_in:
            mr_mod.return_to_coast_via_map(
                rt_in, _FakeTurnAdapter(), segment_fn=lambda _f: empty_oc, allow_npc_fallback=True
            )
        m_in.assert_called_once_with(rt_in, "艾莎莎尼", map_already_open=True)

    def test_cancel_tracking_slot_fallback_and_start_close_fail_cleanup(self) -> None:
        # 1) 按名选人 OCR 漏字时，cancel_map_tracking 回退遍历 MAP_PORTRAIT_XS 命中第 2 槽位取消按钮。
        frame = np.full((720, 1280, 3), (40, 40, 40), dtype=np.uint8)
        for sx in bn_mod.MAP_PORTRAIT_XS[:2]:
            frame[bn_mod.MAP_PORTRAIT_Y - 16 : bn_mod.MAP_PORTRAIT_Y + 16, sx - 16 : sx + 16] = (200, 160, 120)
        st = {"open": True, "sel_x": 0, "canceled": False}

        def _ft(kw, roi=None, frame=None):
            if roi in (bn_mod.MAP_HEADER_ROI, bn_mod.MAP_TABS_ROI):
                return (950, 40) if st["open"] else None
            if roi == bn_mod.MAP_TRACK_BTN_ROI and "取消寻找" in str(kw) and st["sel_x"] == bn_mod.MAP_PORTRAIT_XS[1] and not st["canceled"]:
                return OCRHit("取消寻找", (1105, 513, 60, 28), 0.98)
            return None  # MAP_SELECTED_NAME_ROI 故意漏字返 None

        def _ck(x: int, y: int, post_delay: float = 0.0) -> None:
            if y == bn_mod.MAP_PORTRAIT_Y: st["sel_x"] = x
            elif (x, y) == (1135, 527): st["canceled"] = True

        rt = SimpleNamespace(
            stopped=False, capture=lambda: frame, find_text=_ft, click=_ck,
            click_text=lambda *a, **kw: None,
            press_key=lambda k, post_delay=0.0: st.__setitem__("open", False) if k == bn_mod.VK_M else None,
            log=lambda *a, **kw: None,
        )
        with patch.object(bn_mod, "_load_bgr", return_value=None):
            self.assertTrue(bn_mod.cancel_map_tracking(rt, target_name="艾莎莎尼", map_already_open=True))
        self.assertTrue(st["canceled"] and not st["open"])

        # 2) _select_map_target 模板误点邻近居民（仅出现「寻找友邻」但无目标名）必须拒绝。
        rt_tpl = SimpleNamespace(
            stopped=False, capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            find_text=lambda kw, roi=None, frame=None: (1135, 527) if roi == bn_mod.MAP_TRACK_BTN_ROI else None,
            click=lambda *a, **kw: None,
            click_text=lambda *a, **kw: None,
        )
        with (
            patch.object(bn_mod, "_load_bgr", return_value=np.zeros((20, 20, 3), dtype=np.uint8)),
            patch.object(bn_mod, "_match_template", return_value=(107, 628, 0.90)),
        ):
            self.assertFalse(bn_mod._select_map_target(rt_tpl, "艾莎莎尼"))

        # 3) start_map_tracking 点击追踪后关图失败 -> 必调 cancel_map_tracking 清理青色信标并返 False。
        rt_cf = SimpleNamespace(
            stopped=False, capture=lambda: frame, click=lambda *a, **kw: None,
            click_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: None, log=lambda *a, **kw: None,
            find_text=lambda kw, roi=None, frame=None: (950, 40) if roi == bn_mod.MAP_HEADER_ROI else None,
        )
        with (
            patch.object(bn_mod, "_select_map_target", return_value=True),
            patch.object(bn_mod, "_close_map_safe", return_value=False),
            patch.object(bn_mod, "cancel_map_tracking", return_value=True) as m_clean,
        ):
            self.assertFalse(bn_mod.start_map_tracking(rt_cf, "艾莎莎尼", map_already_open=True))
        m_clean.assert_called_once_with(rt_cf, target_name="艾莎莎尼", category="友邻", map_already_open=True)

    def test_direct_walk_limit_px_per_deg_and_12_step_arrival_sweep(self) -> None:
        # 1) 无反馈直走上限收紧至 [3.5, 4.0]s（3.8s），且实际步进总时长 <= 4.0s。
        self.assertGreaterEqual(mr_mod.DIRECT_WALK_MAX_S, 3.5)
        self.assertLessEqual(mr_mod.DIRECT_WALK_MAX_S, 4.0)
        step_idx = {"n": 0}
        slept_walk: list[float] = []
        yaws_default: list[int] = []

        def _moving_frame():
            step_idx["n"] += 1
            val = (step_idx["n"] * 37) % 255
            return np.full((720, 1280, 3), val, dtype=np.uint8)

        rt_w = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=_moving_frame,
            sleep=lambda s: slept_walk.append(float(s)),
        )
        ad_w = _FakeTurnAdapter()
        with patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws_default.append(dx) if dx else None):
            arrived = mr_mod._walk_toward_map_bearing(
                rt_w, ad_w, delta_deg=90.0, coast_visible_fn=lambda _f: False
            )
        self.assertFalse(arrived)
        walk_s = sum(s for s in slept_walk if abs(s - mr_mod.DIRECT_WALK_STEP_S) < 1e-6)
        self.assertLessEqual(walk_s, 4.0)
        self.assertEqual(sum(yaws_default), 720)  # 默认 8.0 px/deg * 90°
        self.assertEqual(sum(1 for op, _ in ad_w.events if op == "down"), sum(1 for op, _ in ad_w.events if op == "up"))

        # 2) 可选 px_per_deg 生效，非法值自动回退 YAW_PX_PER_DEG；_reacquire_lost_coast 有效时透传。
        yaws_cal: list[int] = []
        with patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws_cal.append(dx) if dx else None):
            mr_mod._walk_toward_map_bearing(
                rt_w, _FakeTurnAdapter(), delta_deg=90.0, coast_visible_fn=lambda _f: True, px_per_deg=10.0
            )
        self.assertEqual(sum(yaws_cal), 900)
        yaws_bad: list[int] = []
        with patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws_bad.append(dx) if dx else None):
            mr_mod._walk_toward_map_bearing(
                rt_w, _FakeTurnAdapter(), delta_deg=90.0, coast_visible_fn=lambda _f: True, px_per_deg=float("nan")
            )
        self.assertEqual(sum(yaws_bad), 720)

        action = cf_mod.CoastalFishingAction()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        rt_pass = SimpleNamespace(stopped=False, controller=object(), capture=lambda: blank, sleep=lambda _s: None, log=lambda *a, **kw: None)
        tracker_cal = SimpleNamespace(px_per_deg=9.5)
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(scan_mod, "segment_coastal_scene", return_value=(empty_oc, empty_oc)),
            patch.object(scan_mod, "return_to_coast_via_map", return_value=("left", True, None)) as m_pass,
        ):
            action._reacquire_lost_coast(rt_pass, _FakeTurnAdapter(), "left", desired_offset_px=45.0, tracker=tracker_cal, allow_map_return=True)
        self.assertEqual(m_pass.call_args.kwargs.get("px_per_deg"), 9.5)

        # 3) 到岸后扫海放宽至 12 步（~360°）：第 11 次采样（超旧 7 步）可命中，全 miss 恰好 12 检 / 11 转。
        self.assertEqual(mr_mod.ARRIVAL_SCAN_STEPS, 12)
        inland_map = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        _draw_map_arrow(inland_map, 540, 260, "north")

        class _InstantNav:
            def __init__(self, _rt) -> None: pass
            def navigate_to(self, *a, **kw) -> bool: return True

        def _run_sweep(hit_at: int | None):
            seen = {"n": 0}
            sweep_yaws: list[int] = []
            rt_s = SimpleNamespace(
                stopped=False, controller=object(), capture=lambda: inland_map, sleep=lambda _s: None,
                log=lambda *a, **kw: None, find_text=lambda kw, roi=None, frame=None: (950, 40) if "区域负荷" in str(kw) else None,
                press_key=lambda *a, **kw: None, click=lambda *a, **kw: None, ocr=lambda *a, **kw: (),
            )
            def _det(_f, **_kw):
                seen["n"] += 1
                return "right" if (hit_at is not None and seen["n"] == hit_at) else None
            with (
                patch.object(bn_mod, "start_map_tracking", return_value=True),
                patch.object(bn_mod, "cancel_map_tracking", return_value=True),
                patch.object(bn_mod, "BeaconNavigator", _InstantNav),
                patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: sweep_yaws.append(dx) if dx else None),
                patch("obsyc.agent.coastal_vision.extend_ocean_with_surf", side_effect=lambda _f, oc: oc),
                patch("obsyc.agent.coastal_vision.detect_ocean_side", side_effect=_det),
            ):
                res = mr_mod.return_to_coast_via_map(
                    rt_s, _FakeTurnAdapter(), segment_fn=lambda _f: empty_oc, allow_npc_fallback=True
                )
            return res[:2], seen["n"], sweep_yaws

        # 第 11 步命中（~300°）提前返回；全未命中扫满 12 步（11 次 × 240px = 2640px，覆盖 0°..330° 满圈）。
        res_hit, n_hit, y_hit = _run_sweep(hit_at=11)
        self.assertEqual((res_hit, n_hit, len(y_hit)), (("right", True), 11, 10))
        res_early, n_early, y_early = _run_sweep(hit_at=3)
        self.assertEqual((res_early, n_early, len(y_early)), (("right", True), 3, 2))
        res_miss, n_miss, y_miss = _run_sweep(hit_at=None)
        self.assertEqual((res_miss, n_miss, len(y_miss)), ((None, False), 12, 11))
        self.assertEqual(sum(abs(x) for x in y_miss), 11 * 240)

    def test_npc_fallback_unexpected_error_cancels_tracking_without_reclosing_map(self) -> None:
        inland_map = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        _draw_map_arrow(inland_map, 540, 260, "north")
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        ad = _FakeTurnAdapter()
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: inland_map,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            find_text=lambda kw, roi=None, frame=None: (950, 40) if "区域负荷" in str(kw) else None,
            press_key=lambda *a, **kw: None,
            click=lambda *a, **kw: None,
            ocr=lambda *a, **kw: (),
        )

        class _CrashNav:
            def __init__(self, _rt) -> None:
                pass

            def navigate_to(self, *a, **kw) -> bool:
                ad.events.clear()
                raise RuntimeError("unexpected cv2 failure")

        with (
            patch.object(bn_mod, "start_map_tracking", return_value=True) as m_start,
            patch.object(bn_mod, "cancel_map_tracking", return_value=True) as m_cancel,
            patch.object(mr_mod, "_close_map_safely", return_value=True) as m_close,
            patch.object(bn_mod, "BeaconNavigator", _CrashNav),
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected cv2 failure"):
                mr_mod.return_to_coast_via_map(
                    rt, ad, segment_fn=lambda _f: empty_oc, allow_npc_fallback=True
                )

        m_start.assert_called_once_with(rt, "艾莎莎尼", map_already_open=True)
        m_cancel.assert_called_once_with(rt, target_name="艾莎莎尼")
        m_close.assert_not_called()
        self.assertIn(("release", None), ad.events)


class TestSmoothTurnFallbackReason(unittest.TestCase):
    def test_repeated_fallback_step_preserves_reason(self) -> None:
        servo = SmoothTurnServo("left")
        first = servo.invalidate_lock("post_pitch_verify_failed")
        self.assertEqual(first.reason, "post_pitch_verify_failed")
        second = servo.step(now=0.0)
        self.assertEqual(second.reason, "post_pitch_verify_failed")

    def test_rollback_fallback_reason_persists_on_repeated_step(self) -> None:
        servo = SmoothTurnServo("left")
        servo.best_any = (1.0, 0, "left")
        first = servo._enter_rollback()
        self.assertEqual(first.reason, "no_target_side_ocean")
        second = servo.step(now=0.0)
        self.assertEqual(second.reason, "no_target_side_ocean")

if __name__ == "__main__":
    unittest.main()
