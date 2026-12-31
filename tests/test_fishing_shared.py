from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import inspect
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from obsyc.custom_action import CustomAction
import numpy as np

from obsyc.agent import fishing_shared as fs
from obsyc.agent import fishing_vision as fv
from obsyc.agent.stamina import engine as food_v
from obsyc.agent import protocols as agent_protocols
from obsyc.agent.action import bazaar_bridge_fishing as bf_mod
from obsyc.agent.action import coastal_fishing as cf_mod
from obsyc.agent.fishing_vision import NO_STAMINA_KEYWORDS
from obsyc.agent.navigation import controller as nav_ctrl
from obsyc.agent.network_recovery import NetworkFatal, NetworkOk
from tests._fishing_fakes import (
    FakeCoastalVision,
    FakeDialogueDetector,
    FakeFishingVision,
    FakeFoodVision,
    FakeForegroundInput,
    FakeRuntime,
    make_blank_frame,
)


class _FakeRuntime:
    def __init__(self, frames=None, *, texts=None, stop_after: int | None = None):
        self._frames = list(frames or ["f0"])
        self._idx = 0
        self._texts = dict(texts or {})
        self._stop_after = stop_after
        self.stopped = False
        self.logs: list[str] = []
        self.sleeps: list[float] = []
        self.controller = object()

    def capture(self):
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
        else:
            frame = self._frames[-1]
        if self._stop_after is not None and self._idx >= self._stop_after:
            self.stopped = True
        return frame

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)

    def log(self, msg: str, **_kw) -> None:
        self.logs.append(msg)

    def find_text(self, keywords, *, roi=None, frame=None, ignore_case=True):
        if not self._texts or isinstance(frame, np.ndarray):
            return None
        matched = self._texts.get(frame)
        if matched is None:
            return None
        for kw in keywords:
            if kw in matched:
                return SimpleNamespace(text=matched)
        return None


class _FakeAdapter:
    def __init__(self):
        self.checked = 0
        self.released = 0

    def check(self) -> None:
        self.checked += 1

    def release(self) -> None:
        self.released += 1


class _FakeFoodVision:
    def __init__(self, *, ready: bool = True, hud_visible: bool = True, hunger_zero: bool = True, food_configured: bool = True):
        self.ready = ready
        self._state = SimpleNamespace(
            hud_visible=hud_visible,
            hunger_zero=hunger_zero,
            food_configured=food_configured, low_stamina_toast=False,
        )

    def is_hud_visible(self, _frame): return self._state.hud_visible

    def inspect(self, _frame):
        return self._state

    def eat_rejected(self, _frame):
        return False


class _FakeClock:
    def __init__(self, step: float = 0.2):
        self.t = 0.0
        self.step = step

    def monotonic(self) -> float:
        cur = self.t
        self.t += self.step
        return cur


class FishingSharedTests(unittest.TestCase):
    def test_narrow_protocols_exported_and_runtime_hooks_removed(self) -> None:
        for proto_name in (
            "RuntimeProtocol",
            "ForegroundInputProtocol",
            "FishingVisionProtocol",
            "CoastalVisionProtocol",
            "FoodVisionProtocol",
            "DialogueDetectorProtocol",
        ):
            self.assertTrue(hasattr(agent_protocols, proto_name), proto_name)
            self.assertTrue(hasattr(fs, proto_name), proto_name)
            self.assertIs(getattr(fs, proto_name), getattr(agent_protocols, proto_name))
        for removed in ("FishingRuntimeHooks", "DEFAULT_HOOKS", "_resolve_hooks"):
            self.assertFalse(hasattr(fs, removed), f"fishing_shared must not expose {removed}")
        for mod in (cf_mod, bf_mod):
            self.assertFalse(hasattr(mod, "_runtime_hooks"), mod.__name__)
            self.assertFalse(hasattr(mod, "FishingRuntimeHooks"), mod.__name__)
        # Typed fakes work directly against shared helpers without hooks.
        frame = make_blank_frame(4, 4)
        self.assertFalse(fs.is_zero_hunger(FakeFoodVision(ready=False), frame))
        self.assertIsNotNone(FakeCoastalVision().reticle_ready)
        self.assertIsNone(FakeDialogueDetector().detect(frame))
        self.assertIsInstance(FakeFishingVision().bite_ready, bool)
        self.assertIsInstance(FakeForegroundInput().alive, bool)
        self.assertIsInstance(FakeRuntime().stopped, bool)

    def test_is_zero_hunger_checks_ready_and_hud(self) -> None:
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(ready=False), "f"))
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(hud_visible=False, hunger_zero=True), "f"))
        self.assertFalse(fs.is_zero_hunger(_FakeFoodVision(hud_visible=True, hunger_zero=False), "f"))
        self.assertTrue(fs.is_zero_hunger(_FakeFoodVision(hud_visible=True, hunger_zero=True), "f"))

    def test_pitch_to_top_down_moves_camera_and_respects_stop(self) -> None:
        mode = fs.FishingModeConfig(mode_label="测试模式", pitch_steps=3, pitch_dy=200, pitch_settle_s=0.1)
        rt = FakeRuntime()
        ad = FakeForegroundInput()
        moves: list[tuple[int, int]] = []
        with patch.object(
            nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: moves.append((dx, dy))
        ):
            fs.pitch_to_top_down(rt, ad, mode)
        self.assertEqual(ad.checks, 1)
        self.assertEqual(moves, [(0, 200), (0, 200), (0, 200)])
        self.assertEqual(rt.sleeps, [0.03, 0.03, 0.03, 0.1])

        rt2 = FakeRuntime()
        moves2: list[tuple[int, int]] = []

        def _stop_on_second(_c, dx, dy, **_kw):
            moves2.append((dx, dy))
            if len(moves2) == 2:
                rt2.stopped = True

        with patch.object(nav_ctrl, "relative_camera", side_effect=_stop_on_second):
            fs.pitch_to_top_down(
                rt2,
                FakeForegroundInput(),
                mode,
                steps=5,
                dy_step=180,
                settle_s=0.12,
            )
        self.assertEqual(len(moves2), 2)

    def test_ensure_stamina_branches(self) -> None:
        stub_vision = FakeFishingVision(tool_tab_ready=False, rod_action_ready=False)
        coastal_mode = fs.FishingModeConfig(mode_label="海岸巡逻钓鱼")
        bazaar_mode = fs.FishingModeConfig(mode_label="街市绕桥钓鱼")

        rt = _FakeRuntime()
        ad = _FakeAdapter()
        res_ok = fs.ensure_stamina(
            rt, ad, _FakeFoodVision(hunger_zero=False), "f0", auto_eat=True, mode=coastal_mode,
            fishing_vision=stub_vision,
        )
        self.assertEqual(res_ok, fs.StaminaReady(frame="f0", eats_added=0, released=False))
        self.assertEqual(ad.released, 0)

        rt_no_auto = _FakeRuntime()
        ad_no_auto = _FakeAdapter()
        res_no_auto = fs.ensure_stamina(
            rt_no_auto, ad_no_auto, _FakeFoodVision(hunger_zero=True), "f0", auto_eat=False, mode=bazaar_mode,
            fishing_vision=stub_vision,
        )
        self.assertEqual(res_no_auto.stop_reason, "未开启自动吃食物")
        self.assertEqual(ad_no_auto.released, 1)
        self.assertTrue(any("街市绕桥钓鱼" in m for m in rt_no_auto.logs))

        rt_no_cfg = _FakeRuntime()
        food = _FakeFoodVision(food_configured=False)
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt_no_cfg._frames = [blank]
        res_no_cfg = fs.ensure_stamina(
            rt_no_cfg, _FakeAdapter(), food, blank, auto_eat=True, mode=coastal_mode, fishing_vision=stub_vision,
        )
        self.assertEqual(res_no_cfg.stop_reason, "快捷栏未配置食物")
        self.assertEqual(rt_no_cfg.sleeps, [0.35])
        with patch.object(fv, "retract_if_line_still_active", return_value=blank):
            fallback = fs.try_fallback_eat(
                rt_no_cfg, food, blank, auto_eat=True, exhausted_recoveries=0, reason="没有力气",
                mode=coastal_mode, fishing_vision=stub_vision,
            )
        self.assertEqual(fallback, fs.FallbackEatBlocked(0, "快捷栏未配置食物"))
        self.assertEqual(rt_no_cfg.sleeps, [0.35, 0.35])

        rt_eat = _FakeRuntime()
        with patch.object(food_v, "perform_safe_eat", side_effect=lambda *_a, **_kw: (True, 1, "f_after")):
            res_ate = fs.ensure_stamina(
                rt_eat, _FakeAdapter(), _FakeFoodVision(), "f0", auto_eat=True, mode=coastal_mode,
                fishing_vision=stub_vision,
            )
        self.assertEqual(res_ate, fs.StaminaReady(frame="f_after", eats_added=1, released=True))

        rt_fail = _FakeRuntime()
        with patch.object(food_v, "perform_safe_eat", side_effect=lambda *_a, **_kw: (False, 0, "f_fail")):
            res_fail = fs.ensure_stamina(
                rt_fail, _FakeAdapter(), _FakeFoodVision(), "f0", auto_eat=True, mode=coastal_mode,
                fishing_vision=stub_vision,
            )
        self.assertIsInstance(res_fail, fs.StaminaBlocked)
        self.assertEqual(res_fail.stop_reason, "进食后未能确认体力恢复")
        self.assertFalse(any("连续 2 次按 Z" in m for m in rt_fail.logs))
        self.assertTrue(any("未能确认体力恢复" in m for m in rt_fail.logs))

    def test_try_fallback_eat_returns_typed_outcomes_without_embedding_stop_policy(self) -> None:
        self.assertNotIn("continue_on_unconfirmed", inspect.signature(fs.try_fallback_eat).parameters)
        mode = fs.FishingModeConfig(mode_label="海岸巡逻钓鱼")
        events: list[str] = []

        def _retract(_rt, _ad, _fv, ref, **_kw):
            events.append("retract")
            return ref

        def _eat_unconfirmed(*_a, **_kw):
            self.assertEqual(_kw["max_attempts"], 2)
            self.assertEqual(_kw["pre_eat_settle_s"], 0.35)
            self.assertEqual(_kw["pre_eat_timeout_s"], 5.2)
            self.assertTrue(callable(_kw["eat_rejected_fn"]))
            events.append("eat")
            return (False, 0, None)

        stub_vision = FakeFishingVision(tool_tab_ready=False, rod_action_ready=False)
        rt = _FakeRuntime()
        ad = _FakeAdapter()
        with (
            patch.object(fv, "retract_if_line_still_active", side_effect=_retract),
            patch.object(food_v, "perform_safe_eat", side_effect=_eat_unconfirmed),
        ):
            res_unconf = fs.try_fallback_eat(
                rt, _FakeFoodVision(), "f0",
                auto_eat=True, exhausted_recoveries=0, reason="low", mode=mode,
                fishing_vision=stub_vision, adapter=ad,
            )
        self.assertEqual(events, ["retract", "eat"])
        self.assertEqual(ad.released, 1)
        self.assertEqual(res_unconf, fs.FallbackEatUnconfirmed(eaten=0, next_recoveries=1, stop_reason="进食后未能确认体力恢复"))
        self.assertIn("进食后未能确认体力恢复", rt.logs[-1])

        rt_rec = _FakeRuntime()
        with (
            patch.object(fv, "retract_if_line_still_active", side_effect=lambda _rt, _ad, _fv, ref, **_kw: ref),
            patch.object(food_v, "perform_safe_eat", side_effect=lambda *_a, **_kw: (True, 1, None)),
        ):
            res_rec = fs.try_fallback_eat(
                rt_rec, _FakeFoodVision(), "f0",
                auto_eat=True, exhausted_recoveries=0, reason="low", mode=mode,
                fishing_vision=stub_vision,
            )
        self.assertEqual(res_rec, fs.FallbackEatRecovered(eaten=1, next_recoveries=1))

        rt_blocked = _FakeRuntime()
        res_blocked = fs.try_fallback_eat(
            rt_blocked, _FakeFoodVision(), "f0",
            auto_eat=False, exhausted_recoveries=0, reason="没有力气", mode=mode,
            fishing_vision=stub_vision,
        )
        self.assertEqual(res_blocked, fs.FallbackEatBlocked(next_recoveries=0, stop_reason="未开启自动吃食物"))
        self.assertTrue(any("安全停止" in m for m in rt_blocked.logs))

        rt_stopped = _FakeRuntime()

        def _eat_and_stop(*_a, **_kw):
            rt_stopped.stopped = True
            return (False, 0, None)

        with (
            patch.object(fv, "retract_if_line_still_active", side_effect=lambda _rt, _ad, _fv, ref, **_kw: ref),
            patch.object(food_v, "perform_safe_eat", side_effect=_eat_and_stop),
        ):
            res_stopped = fs.try_fallback_eat(
                rt_stopped, _FakeFoodVision(), "f0",
                auto_eat=True, exhausted_recoveries=0, reason="low", mode=mode,
                fishing_vision=stub_vision,
            )
        self.assertEqual(res_stopped, fs.FallbackEatStopped(next_recoveries=1))

    def test_confirm_cast_entered_statuses(self) -> None:
        vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda f: f == "tab_on")
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            rt_ok = _FakeRuntime(["tab_on", "tab_off"])
            ok = fs.confirm_cast_entered(rt_ok, vision)
            self.assertEqual(ok, fs.CastConfirmed(frame="tab_off"))
            self.assertEqual(rt_ok.sleeps, [0.05, 0.05])

        stamina_kw = NO_STAMINA_KEYWORDS[0]
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            stam = fs.confirm_cast_entered(
                _FakeRuntime(["tab_on", "tab_off"], texts={"tab_off": stamina_kw}), vision,
            )
            self.assertEqual(stam, fs.CastConfirmStamina(frame="tab_off"))

        # Fast-path skips stamina OCR only when food_vision is fully ready (ready + toast_ready)
        # AND neither stamina alerts nor a language-agnostic center toast pill are active.
        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic):
            rt_fast = _FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw})
            fv_ok = _FakeFoodVision(hunger_zero=False)
            fv_ok.toast_ready = True
            self.assertEqual(
                fs.confirm_cast_entered(rt_fast, vision, food_vision=fv_ok),
                fs.CastConfirmed(frame="tab_off"),
            )
            self.assertEqual(rt_fast.sleeps, [0.05])
            fv_no_toast = _FakeFoodVision(hunger_zero=False)
            fv_no_toast.toast_ready = False
            self.assertEqual(
                fs.confirm_cast_entered(_FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), vision, food_vision=fv_no_toast),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            v_rod = SimpleNamespace(
                tool_tab_ready=True, rod_action_ready=True,
                is_tool_visible=lambda _f: False, is_fishing_rod_active=lambda _f: True,
            )
            # food_vision=None must not bypass OCR even when rod icon looks active.
            self.assertEqual(
                fs.confirm_cast_entered(_FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            # ready=False with toast_ready=True cannot inspect toast inside FoodVision -> must run OCR.
            fv_unready = _FakeFoodVision(ready=False, hunger_zero=False)
            fv_unready.toast_ready = True
            self.assertEqual(
                fs.confirm_cast_entered(_FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod, food_vision=fv_unready),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            # ready=True + toast_ready=True + active rod skips OCR when no toast pill or alert is present.
            fv_rod_ok = _FakeFoodVision(hud_visible=False, hunger_zero=False)
            fv_rod_ok.toast_ready = True
            self.assertEqual(
                fs.confirm_cast_entered(_FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod, food_vision=fv_rod_ok),
                fs.CastConfirmed(frame="tab_off"),
            )
            self.assertEqual(
                fs.confirm_cast_entered(
                    _FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod,
                    food_vision=fv_no_toast,
                ),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            self.assertEqual(
                fs.confirm_cast_entered(
                    _FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod,
                    food_vision=_FakeFoodVision(hunger_zero=True),
                ),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            fv_toast = _FakeFoodVision(hud_visible=False, hunger_zero=False)
            fv_toast._state.low_stamina_toast = True
            self.assertEqual(
                fs.confirm_cast_entered(
                    _FakeRuntime(["tab_off"], texts={"tab_off": stamina_kw}), v_rod, food_vision=fv_toast,
                ),
                fs.CastConfirmStamina(frame="tab_off"),
            )
            # Language-agnostic toast pill precheck catches English low-stamina toast even when
            # FoodVision is ready + toast_ready (zh-CN template misses English text).
            import cv2
            import numpy as np
            from obsyc.agent.stamina.vision import FoodVision

            fv_real = FoodVision()
            bright_frame = np.full((720, 1280, 3), 210, dtype=np.uint8)
            black_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            en_toast_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
            en_toast_frame[162:208, 410:872] = (55, 55, 58)
            cv2.putText(
                en_toast_frame,
                "You can't use tools when you're out of Strength.",
                (422, 192),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            self.assertFalse(fv_real.has_center_toast_pill(bright_frame))
            self.assertFalse(fv_real.has_center_toast_pill(black_frame))
            self.assertTrue(fv_real.has_center_toast_pill(en_toast_frame))

            fv_en = SimpleNamespace(
                ready=True,
                toast_ready=True,
                inspect=lambda _f: SimpleNamespace(hud_visible=True, hunger_zero=False, low_stamina_toast=False),
                has_center_toast_pill=fv_real.has_center_toast_pill,
            )
            rt_en = SimpleNamespace(
                stopped=False,
                sleep=lambda _s: None,
                capture=lambda: en_toast_frame,
                find_text=lambda kws, **_kw: object() if any("out of strength" in k.lower() for k in kws) else None,
            )
            v_en = SimpleNamespace(tool_tab_ready=True, rod_action_ready=True, is_tool_visible=lambda _f: False, is_fishing_rod_active=lambda _f: True)
            self.assertEqual(
                fs.confirm_cast_entered(rt_en, v_en, food_vision=fv_en),  # type: ignore[arg-type]
                fs.CastConfirmStamina(frame=en_toast_frame),
            )

        with patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(1.2).monotonic):
            unconf = fs.confirm_cast_entered(
                _FakeRuntime(["tab_on", "tab_on", "tab_on"]), vision,
            )
            self.assertEqual(unconf, fs.CastUnconfirmed(frame="tab_on"))

        rt_stopped = _FakeRuntime(["tab_on"])
        rt_stopped.stopped = True
        self.assertEqual(fs.confirm_cast_entered(rt_stopped, vision), fs.CastConfirmStopped())

    def test_confirm_cast_entered_short_circuits_when_tool_tab_not_ready(self) -> None:
        rt = _FakeRuntime(["f_init", "f_next"])
        vision = SimpleNamespace(
            tool_tab_ready=False,
            is_tool_visible=lambda _f: self.fail("should not inspect tool tab when tool_tab_ready is False"),
        )
        res = fs.confirm_cast_entered(rt, vision, initial_frame="f_pre")
        self.assertEqual(res, fs.CastConfirmed(frame="f_pre"))
        self.assertEqual(rt.sleeps, [])
        self.assertEqual(rt._idx, 0)

    def test_wait_for_bite_popup_reset_and_escape(self) -> None:
        reset_calls = [0]
        popup_calls = [0]
        bite_hit = SimpleNamespace(scale=1.0)
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,
            detect_bite=lambda f: bite_hit if f == "bite" else None,
        )
        detector = SimpleNamespace(detect=lambda _f: None)

        def _dismiss(_rt, _f):
            popup_calls[0] += 1
            return (True, "after_popup")

        with (
            patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.7).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", side_effect=lambda f: f == "social"),
            patch.object(fv, "dismiss_fishing_blocking_popup", side_effect=_dismiss),
        ):
            res = fs.wait_for_bite(
                _FakeRuntime(["f1", "social", "bite"]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame="f0",
                bite_timeout=20.0,
                reset_escape=lambda: reset_calls.__setitem__(0, reset_calls[0] + 1),
            )
        self.assertEqual(res, fs.BiteDetected(hit=bite_hit, frame="bite"))
        self.assertEqual(popup_calls[0], 1)
        self.assertEqual(reset_calls[0], 1)

        with (
            patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.5).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", return_value=False),
        ):
            esc = fs.wait_for_bite(
                _FakeRuntime(["f1", "f2"]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame="f0",
                bite_timeout=20.0,
                check_escape=lambda f, _now, _start: f == "f2",
            )
        self.assertEqual(esc, fs.BiteEscaped(frame="f2"))

    def test_wait_for_bite_tab_return_stamina_and_network_guard(self) -> None:
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: True,
            detect_bite=lambda _f: None,
        )
        detector = SimpleNamespace(detect=lambda _f: None)
        rt_tab = _FakeRuntime(["f1", "f2", "f3", "f4", "f5"])
        with (
            patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(1.0).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", return_value=False),
        ):
            res = fs.wait_for_bite(
                rt_tab,
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=True, hud_visible=True, hunger_zero=True),
                initial_frame="f0",
                bite_timeout=10.0,
            )
        self.assertIsInstance(res, fs.BiteStamina)
        self.assertLessEqual(rt_tab._idx, 4)

        net_frame = np.zeros((1, 1, 3), dtype=np.uint8)
        guard = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: NetworkFatal(
                reason="reconnect_timeout", message="断线超时", frame=net_frame
            )
        )
        with (
            patch.object(fs.task_time, "monotonic", side_effect=_FakeClock(0.6).monotonic),
            patch.object(fv, "has_fishing_blocking_popup_cue", return_value=False),
        ):
            net_res = fs.wait_for_bite(
                _FakeRuntime([net_frame, net_frame, net_frame]),
                _FakeAdapter(),
                vision,
                detector,
                _FakeFoodVision(ready=False),
                initial_frame=net_frame,
                bite_timeout=20.0,
                network_guard=guard,
            )
        self.assertIsInstance(net_res, fs.BiteNetworkFailed)
        assert isinstance(net_res, fs.BiteNetworkFailed)
        self.assertEqual(net_res.message, "断线超时")

    def test_settle_catch_outcome_returns_typed_results_without_mutating_external_counters(self) -> None:
        rt = _FakeRuntime()
        vision = FakeFishingVision()
        detector = FakeDialogueDetector()
        res_inc = fs.settle_catch_outcome(
            rt, vision, detector, reel_outcome="timeout", cast_idx=2, red_pauses=1,
            record_harvest=True,
            incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}）。",
        )
        self.assertEqual(res_inc, fs.CastMiss(stopped=False))
        self.assertTrue(res_inc.after_bite)
        self.assertEqual(res_inc.cause, "reel_incomplete")
        self.assertTrue(any("收线未完成" in m for m in rt.logs))

        res_unconfirmed = fs.settle_catch_outcome(
            rt, vision, detector, reel_outcome="line_snapped", cast_idx=3, red_pauses=0,
            record_harvest=True,
            incomplete_reel_log_fmt="不应使用通用收线未完成日志",
        )
        self.assertEqual(res_unconfirmed, fs.CastMiss(after_bite=True, cause="line_snapped"))
        self.assertTrue(res_unconfirmed.after_bite)
        self.assertEqual(res_unconfirmed.cause, "line_snapped")
        self.assertTrue(any("断线跑鱼" in m for m in rt.logs))

        seen_recognize_name: list[bool] = []

        def _fake_finish_dialogue(*_a, recognize_name=False, **_kw):
            seen_recognize_name.append(recognize_name)
            return SimpleNamespace(name="蓝鳍鱼", is_radiant=True, has_new_cue=True)

        with (
            patch.object(fv, "inspect_catch_toast_rarity", return_value=("rare", (10, 20, 30))),
            patch.object(fv, "finish_catch_dialogue", side_effect=_fake_finish_dialogue),
        ):
            res_new = fs.settle_catch_outcome(
                rt, vision, detector, reel_outcome="new_catch", cast_idx=3, red_pauses=2,
                record_harvest=True, new_catch_log_suffix="，自动关闭气泡",
            )
        self.assertEqual(seen_recognize_name, [True])
        self.assertEqual(
            res_new,
            fs.CastCaught(
                name="蓝鳍鱼",
                rarity="rare",
                badge_bgr=(10, 20, 30),
                is_radiant=True,
                is_new=True,
                stopped=False,
            ),
        )
        self.assertTrue(any("自动关闭气泡" in m for m in rt.logs))

    def test_settle_catch_outcome_preserves_caught_and_marks_stopped_during_settlement(self) -> None:
        vision = FakeFishingVision()
        detector = FakeDialogueDetector()

        # Normal catch: stop triggered during OCR settlement.
        rt_norm = _FakeRuntime()

        def _recognize_and_stop(*_a, **_kw):
            rt_norm.stopped = True
            return SimpleNamespace(name="星光鱼", is_radiant=False)

        with (
            patch.object(fv, "inspect_catch_toast_rarity", return_value=("common", (1, 2, 3))),
            patch.object(fv, "recognize_catch_info", side_effect=_recognize_and_stop),
        ):
            res_norm = fs.settle_catch_outcome(
                rt_norm, vision, detector, reel_outcome="caught", cast_idx=1, red_pauses=0,
                record_harvest=True, toast_frames=("f_t",),
            )
        self.assertEqual(
            res_norm,
            fs.CastCaught(
                name="星光鱼",
                rarity="common",
                badge_bgr=(1, 2, 3),
                is_radiant=False,
                is_new=False,
                stopped=True,
            ),
        )

        # New-species catch: stop triggered during dialogue dismissal.
        rt_new = _FakeRuntime()

        def _finish_dialogue_and_stop(*_a, **_kw):
            rt_new.stopped = True
            return SimpleNamespace(name="蓝鳍鱼", is_radiant=True, has_new_cue=True)

        with (
            patch.object(fv, "inspect_catch_toast_rarity", return_value=("rare", (10, 20, 30))),
            patch.object(fv, "finish_catch_dialogue", side_effect=_finish_dialogue_and_stop),
        ):
            res_new = fs.settle_catch_outcome(
                rt_new, vision, detector, reel_outcome="new_catch", cast_idx=2, red_pauses=1,
                record_harvest=True, toast_frames=("f_t",),
            )
        self.assertEqual(
            res_new,
            fs.CastCaught(
                name="蓝鳍鱼",
                rarity="rare",
                badge_bgr=(10, 20, 30),
                is_radiant=True,
                is_new=True,
                stopped=True,
            ),
        )

    def test_settle_catch_outcome_radiant_requires_new_cue_for_is_new(self) -> None:
        vision = FakeFishingVision()
        detector = FakeDialogueDetector()
        cases = (
            ("radiant_existing", fv.CatchOcrResult(name="红鲑", is_radiant=True, has_new_cue=False), False, "焕彩渔获气泡"),
            ("non_radiant_ocr_miss", fv.CatchOcrResult(), True, "新图鉴/渔获气泡"),
            ("radiant_first_time", fv.CatchOcrResult(name="红鲑", is_radiant=True, has_new_cue=True), True, "新图鉴/渔获气泡"),
        )
        for label, ocr_res, expected_is_new, expected_log in cases:
            with self.subTest(case=label):
                rt = _FakeRuntime()
                with (
                    patch.object(fv, "inspect_catch_toast_rarity", return_value=("purple", (1, 2, 3))),
                    patch.object(fv, "finish_catch_dialogue", return_value=ocr_res),
                ):
                    res = fs.settle_catch_outcome(
                        rt, vision, detector, reel_outcome="new_catch", cast_idx=1, red_pauses=0,
                        record_harvest=True, detect_radiant=True,
                    )
                self.assertEqual(res.is_new, expected_is_new)
                self.assertEqual(res.is_radiant, ocr_res.is_radiant)
                self.assertTrue(any(expected_log in msg for msg in rt.logs))

    def test_actions_inherit_directly_from_custom_action_without_side_channels_or_shims(self) -> None:
        self.assertFalse(hasattr(fs, "BaseFishingAction"))
        self.assertFalse(hasattr(fs, "FishingRuntimeHooks"))
        self.assertFalse(hasattr(fs, "DEFAULT_HOOKS"))
        self.assertFalse(hasattr(fs, "_resolve_hooks"))
        self.assertFalse(hasattr(fs, "record_catch_info"))
        self.assertNotIn("harvest_counts", inspect.signature(fv.finish_catch_dialogue).parameters)
        self.assertNotIn("harvest_counts", inspect.signature(fs.settle_catch_outcome).parameters)
        self.assertNotIn("harvest_counts", inspect.signature(fs.finish_cast_and_reel).parameters)

        forbidden_attrs = (
            "_last_catch_info",
            "_last_catch_radiant",
            "_last_catch_new",
            "_last_catch_stopped",
            "_last_network_error",
            "_last_ensure_stamina_released",
            "_try_fallback_eat",
            "_ensure_stamina",
            "_pitch_to_top_down",
        )
        for mod, action_cls in (
            (cf_mod, cf_mod.CoastalFishingAction),
            (bf_mod, bf_mod.BazaarBridgeFishingAction),
        ):
            self.assertEqual(action_cls.__bases__, (CustomAction,), action_cls.__name__)
            instance = action_cls()
            for attr in forbidden_attrs:
                self.assertFalse(hasattr(instance, attr), f"{action_cls.__name__} must not define {attr}")
            self.assertFalse(hasattr(mod, "_runtime_hooks"), mod.__name__)

    def test_coastal_first_cast_stop_during_settlement_binds_aim_extra_meta(self) -> None:
        from obsyc.agent.game_keys import GameKeys

        class _CoastalFakeAdapter(_FakeAdapter):
            capture_requires_foreground = False
            bindings = GameKeys()

            def foreground(self) -> bool:
                return True

            def check(self) -> None:
                pass

            def wait(self, _sec: float, *, restore: bool = False) -> None:
                pass

            def _down(self, _binding) -> None:
                pass

            def _up(self, _binding) -> None:
                pass

        class _CoastalFakeRuntime(_FakeRuntime):
            display_profile = cf_mod.DisplayProfile.WINDOWED
            capture_vertical_scale = 1.0

            def __init__(self, frame):
                super().__init__([frame])
                self._adapter = _CoastalFakeAdapter()

            def _foreground_input(self):
                return self._adapter

            def diagnostic(self, *_a, **_kw) -> None:
                pass

            def press_key(self, *_a, **_kw) -> None:
                pass

            def find_text(self, *_a, **_kw):
                return None

        class _CoastalFakeStatsTracker:
            def __init__(self, *_a, **_kw):
                self.fish_rarity: dict[str, str] = {}
                self.new_catches = 0
                self.rarities: list[tuple[str | None, str | None]] = []
                self.last_catches: list[tuple[str | None, dict]] = []
                self.synced: list[dict] = []
                self.flushed = 0
                self.finished: dict | None = None

            def note_catch_rarity(self, name, rarity) -> None:
                self.rarities.append((name, rarity))
                if name and rarity:
                    self.fish_rarity[name] = rarity

            def try_detect_account(self, *_a, **_kw) -> str:
                return "default"

            def note_catch_radiant(self, _name) -> None:
                pass

            def note_new_catch(self) -> None:
                self.new_catches += 1

            def note_last_catch(self, name, **kw) -> None:
                self.last_catches.append((name, kw))

            def sync(self, **kw) -> None:
                self.synced.append({**kw, "fish": Counter(kw["fish"])})

            def flush(self, *, force: bool = False) -> None:
                if force:
                    self.flushed += 1

            def finish(self, **kw) -> None:
                self.finished = {**kw, "fish": Counter(kw["fish"])}

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dummy_mask = np.zeros((720, 1280), dtype=np.uint8)
        rt = _CoastalFakeRuntime(dummy_frame)
        tracker = _CoastalFakeStatsTracker()
        action = cf_mod.CoastalFishingAction()
        expected_fish = "星斑鱼"
        fish = SimpleNamespace(
            cx=500.0,
            cy=300.0,
            dist_to_player=320.0,
            area_px=900,
            is_gold=False,
            box=(480, 280, 520, 320),
            source="ai_fish",
            peak_contrast=85.0,
        )
        adaptive_tracker = SimpleNamespace(
            last_ocean_mode="ai_seg",
            fallback_streak=0,
            ema_v=0.0,
            record_patrol_tick=lambda *_a, **_kw: None,
            record_verify_result=lambda **_kw: None,
            record_aim_outcome=lambda *_a, **_kw: None,
            begin_flick=lambda *_a, **_kw: None,
            finish_flick=lambda *_a, **_kw: None,
        )
        sampler = SimpleNamespace(
            submit=lambda *_a, **_kw: None,
            maybe_capture_lighting_shift=lambda _f: None,
            finish=lambda: None,
        )
        aim_res = SimpleNamespace(status="hit_cast", drop_xy=(500.0, 300.0), cancel_reason=None, frame=None)
        net_ok = NetworkOk(frame=dummy_frame)
        net_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: net_ok)
        submitted_samples: list[dict] = []

        def _fake_submit_aim_samples(*_a, **kw):
            submitted_samples.append(kw)

        def _fake_finish_cast_and_reel(*_a, **_kw):
            rt.stopped = True
            return fs.CastCaught(
                name=expected_fish,
                rarity="rare",
                badge_bgr=(10, 20, 30),
                is_radiant=False,
                is_new=True,
                stopped=True,
            )

        argv = SimpleNamespace(
            node_name="CoastalFishing",
            custom_action_param=json.dumps(
                {
                    "max_casts": 5,
                    "auto_eat": False,
                    "auto_claim_footprints": False,
                    "record_harvest": True,
                    "target_quality": "all",
                }
            ),
        )
        with ExitStack() as stack:
            for cm in (
                patch.object(cf_mod, "Runtime", return_value=rt),
                patch.object(cf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)),
                patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
                patch.object(cf_mod, "CoastalAdaptiveTracker", return_value=adaptive_tracker),
                patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                patch.object(cf_mod, "CoastalSampleCollector", return_value=sampler),
                patch.object(cf_mod.NetworkReconnectGuard, "from_context", return_value=net_guard),
                patch.object(cf_mod, "FishingSessionTracker", return_value=tracker),
                patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                patch.object(cf_mod, "has_fishing_blocking_popup_cue", return_value=False),
                patch.object(cf_mod, "detect_incoming_call_popup", return_value=None),
                patch.object(cf_mod, "segment_open_ocean", return_value=dummy_mask),
                patch.object(cf_mod, "detect_ocean_side", return_value="right"),
                patch.object(cf_mod, "segment_coastal_scene", return_value=(dummy_mask, None)),
                patch.object(cf_mod, "extend_ocean_with_surf", return_value=dummy_mask),
                patch.object(cf_mod, "detect_fish_shadows", return_value=[fish]),
                patch.object(cf_mod, "select_fish_shadows", return_value=[fish]),
                patch.object(cf_mod, "aim_and_cast_reticle", return_value=aim_res),
                patch.object(cf_mod, "submit_aim_samples", side_effect=_fake_submit_aim_samples),
                patch.object(cf_mod, "pitch_to_top_down"),
                patch.object(action, "_verify_fish_multi_angle", return_value=(fish, 0)),
                patch.object(action, "_finish_cast_and_reel", side_effect=_fake_finish_cast_and_reel),
                patch.object(cf_mod, "ensure_stamina", return_value=fs.StaminaReady(frame=dummy_frame)),
                patch.object(nav_ctrl, "relative_camera"),
                patch("obsyc.agent.telemetry.record_task_metrics"),
            ):
                stack.enter_context(cm)
            result = action.run(object(), argv)

        self.assertFalse(result)
        self.assertEqual(len(submitted_samples), 1)
        self.assertEqual(
            submitted_samples[0]["extra_meta"],
            {
                "target_quality": "all",
                "cast_strategy": "flick_cast",
                "ocean_side": "right",
                "ocean_mode": "ai_seg",
            },
        )
        self.assertEqual(submitted_samples[0]["bite_outcome"], "caught")
        self.assertEqual(submitted_samples[0]["catch_name"], expected_fish)
        self.assertEqual(len(tracker.synced), 1)
        self.assertEqual(tracker.synced[0]["casts"], 1)
        self.assertEqual(tracker.synced[0]["catches"], 1)
        self.assertEqual(dict(tracker.synced[0]["fish"]), {expected_fish: 1})
        self.assertEqual(tracker.flushed, 1)
        self.assertEqual(tracker.new_catches, 1)
        self.assertEqual(len(tracker.last_catches), 1)
        self.assertEqual(tracker.last_catches[0][0], expected_fish)
        self.assertIsNotNone(tracker.finished)
        self.assertEqual(tracker.finished["status"], "stopped")
        self.assertEqual(tracker.finished["catches"], 1)
        self.assertEqual(dict(tracker.finished["fish"]), {expected_fish: 1})

    def test_bazaar_spot_stop_during_settlement_commits_atomically_and_propagates_network_error(self) -> None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = SimpleNamespace(
            cx=640.0,
            cy=260.0,
            dist_to_player=130.0,
            area_px=500,
            is_gold=False,
            box=(620, 245, 40, 30),
            source="cv",
            peak_contrast=50.0,
        )
        rt = _FakeRuntime([dummy_frame])
        ad = _FakeAdapter()
        stats = Counter()
        harvest_counts: Counter[str] = Counter()
        synced: list[dict] = []
        stats_tracker = SimpleNamespace(
            note_new_catch=Mock(),
            try_detect_account=lambda *_a, **_kw: "default",
            note_catch_rarity=lambda *_a, **_kw: None,
            note_catch_radiant=lambda *_a, **_kw: None,
            note_last_catch=lambda *_a, **_kw: None,
            sync=lambda **kw: synced.append({**kw, "fish": Counter(kw["fish"])}),
            flush=lambda *_a, **_kw: None,
        )
        net_ok = NetworkOk(frame=dummy_frame)
        net_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: net_ok)
        action = bf_mod.BazaarBridgeFishingAction()

        watch = bf_mod.FishingCatchWatch(53, 0.0)

        def _finish_and_stop(*_a, **_kw):
            rt.stopped = True
            blocking.side_effect = AssertionError("a confirmed catch must not wait on task control")
            return fs.CastCaught(
                name="月光鱼",
                rarity="gold",
                badge_bgr=(0, 215, 255),
                is_radiant=True,
                is_new=True,
                stopped=True,
            )

        with (
            patch.object(bf_mod, "detect_bazaar_canal_fish", return_value=[fish]),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                return_value=SimpleNamespace(status="hit_cast", drop_xy=(640, 260), cancel_reason=None, frame=dummy_frame),
            ),
            patch.object(bf_mod, "submit_aim_samples"),
            patch.object(action, "_finish_cast_and_reel", side_effect=_finish_and_stop),
            patch("obsyc.agent.client_events._write_event_line") as emit,
            patch.object(bf_mod, "active_clock", return_value=lambda: 301.0),
            patch.object(bf_mod.task_time, "monotonic", return_value=301.0) as blocking,
        ):
            spot_res = action._fish_current_spot(
                rt, ad, SimpleNamespace(reticle_ready=False),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                SimpleNamespace(detect=lambda _f: None),
                _FakeFoodVision(ready=False),
                SimpleNamespace(maybe_capture_lighting_shift=lambda _f: None, submit=lambda *_a, **_kw: None),
                side="north", spot_label="北岸西角", max_catches=5, catches=0, casts=0,
                bite_timeout=10.0, reel_timeout=10.0, auto_eat=False, record_harvest=True,
                avoid_competition=False, harvest_counts=harvest_counts, stats=stats,
                stats_tracker=stats_tracker, network_guard=net_guard, catch_watch=watch,
            )

        self.assertEqual(
            [json.loads(call.args[0].removeprefix("__OBSYC_FISHING_NO_CATCH_V2__"))
             for call in emit.call_args_list],
            [{"task": 53, "cycle": 1, "active": active} for active in (True, False)],
        )
        self.assertEqual(spot_res, bf_mod.SpotStopped(catches=1, casts=1, eats=0))
        self.assertEqual(dict(harvest_counts), {"月光鱼": 1})
        stats_tracker.note_new_catch.assert_called_once_with()
        self.assertEqual(len(synced), 1)
        self.assertEqual(dict(synced[0]["fish"]), {"月光鱼": 1})

        # Fatal network error inside _finish_cast_and_reel flows directly through SpotNetworkFailed.message.
        rt_net = _FakeRuntime([dummy_frame])
        with (
            patch.object(bf_mod, "detect_bazaar_canal_fish", return_value=[fish]),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                return_value=SimpleNamespace(status="hit_cast", drop_xy=(640, 260), cancel_reason=None, frame=dummy_frame),
            ),
            patch.object(
                action,
                "_finish_cast_and_reel",
                return_value=fs.CastNetworkFailed(message="重连超时 60s"),
            ),
        ):
            net_spot_res = action._fish_current_spot(
                rt_net, _FakeAdapter(), SimpleNamespace(reticle_ready=False),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                SimpleNamespace(detect=lambda _f: None),
                _FakeFoodVision(ready=False),
                SimpleNamespace(maybe_capture_lighting_shift=lambda _f: None, submit=lambda *_a, **_kw: None),
                side="north", spot_label="北岸西角", max_catches=5, catches=0, casts=0,
                bite_timeout=10.0, reel_timeout=10.0, auto_eat=False, record_harvest=False,
                avoid_competition=False, harvest_counts=Counter(), stats=Counter(),
                stats_tracker=stats_tracker, network_guard=net_guard,
            )

        self.assertEqual(net_spot_res, bf_mod.SpotNetworkFailed(catches=0, casts=0, eats=0, message="重连超时 60s"))

    def test_bazaar_fallback_eat_unconfirmed_logs_and_stops(self) -> None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = SimpleNamespace(
            cx=640.0, cy=260.0, dist_to_player=130.0, area_px=500,
            is_gold=False, box=(620, 245, 40, 30), source="cv", peak_contrast=50.0,
        )
        rt = _FakeRuntime([dummy_frame])
        stats_tracker = SimpleNamespace(
            note_new_catch=Mock(), try_detect_account=lambda *_a, **_kw: "default",
            note_catch_rarity=lambda *_a, **_kw: None, note_catch_radiant=lambda *_a, **_kw: None,
            note_last_catch=lambda *_a, **_kw: None, sync=lambda **_kw: None, flush=lambda *_a, **_kw: None,
        )
        net_guard = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: NetworkOk(frame=dummy_frame)
        )
        action = bf_mod.BazaarBridgeFishingAction()
        with (
            patch.object(bf_mod, "detect_bazaar_canal_fish", return_value=[fish]),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                return_value=SimpleNamespace(status="stamina", drop_xy=None, cancel_reason=None, frame=dummy_frame),
            ),
            patch.object(
                bf_mod,
                "try_fallback_eat",
                return_value=fs.FallbackEatUnconfirmed(eaten=0, next_recoveries=1, stop_reason="进食后未能确认体力恢复"),
            ),
        ):
            spot_res = action._fish_current_spot(
                rt, _FakeAdapter(), SimpleNamespace(reticle_ready=False),
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                SimpleNamespace(detect=lambda _f: None),
                _FakeFoodVision(ready=False),
                SimpleNamespace(maybe_capture_lighting_shift=lambda _f: None, submit=lambda *_a, **_kw: None),
                side="north", spot_label="北岸西角", max_catches=5, catches=0, casts=0,
                bite_timeout=10.0, reel_timeout=10.0, auto_eat=True, record_harvest=False,
                avoid_competition=False, harvest_counts=Counter(), stats=Counter(),
                stats_tracker=stats_tracker, network_guard=net_guard,
            )

        self.assertEqual(spot_res, bf_mod.SpotStop(catches=0, casts=0, eats=0, stop_reason="进食后未能确认体力恢复"))


if __name__ == "__main__":
    unittest.main()
