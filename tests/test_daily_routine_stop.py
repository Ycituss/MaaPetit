"""Regression tests for stop and window-close handling in DailyRoutineAction & daily modules."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from types import SimpleNamespace
from typing import Any, cast
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from obsyc.agent import registration as reg_mod
from obsyc.agent.action import daily_tasks
from obsyc.agent.daily import modules as daily_modules
from obsyc.agent.daily import t1_modules
from obsyc.agent.daily.catalog import ModuleResult
from obsyc.agent.daily.runtime import OCRHit, Runtime
from obsyc.agent.daily.ui import GameUI, ensure_main_hud_on_exit
from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
from obsyc.agent.task_control import TaskStopped


class _FakeTasker:
    def __init__(self, *, stopping: bool = False) -> None:
        self.stopping = stopping
        self.controller = None
        self.post_stop_calls = 0
        self._handle = id(self)

    def post_stop(self) -> None:
        self.post_stop_calls += 1
        self.stopping = True


def _make_context(*, stopping: bool = False) -> SimpleNamespace:
    tasker = _FakeTasker(stopping=stopping)
    return SimpleNamespace(
        tasker=tasker,
        get_node_data=lambda _name: {},
        run_task=lambda *_args, **_kwargs: None,
        run_recognition=lambda *_args, **_kwargs: None,
    )


def _make_argv(params: dict[str, object], node_name: str = "Obsyc_DailyRoutine") -> SimpleNamespace:
    return SimpleNamespace(
        custom_action_param=json.dumps(params, ensure_ascii=False),
        node_name=node_name,
        task_detail=SimpleNamespace(task_id=777),
    )


class _FakeDailyRuntime:
    """Lightweight runtime double compatible with DailyRoutineAction and real daily modules."""

    def __init__(self, *, stopped: bool = False) -> None:
        self.stopped = stopped
        self.logs: list[str] = []
        self.diagnostics: list[tuple[str, str]] = []
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.keys: list[str | int] = []
        self.captures = 0
        self.ensure_main_hud_calls = 0
        self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.ocr_fn: Callable[..., list[OCRHit]] = lambda **_kw: []
        self.find_text_fn: Callable[..., OCRHit | None] = lambda _patterns, **_kw: None
        self.click_text_fn: Callable[..., OCRHit | None] = lambda _patterns, **_kw: None
        self.open_phone_app_fn: Callable[..., bool] = lambda _app_id, **_kw: True
        self.claim_visible_rewards_fn: Callable[..., int] = lambda **_kw: 0
        self.dismiss_popups_fn: Callable[..., int] = lambda **_kw: 0
        self.ensure_main_hud_fn: Callable[..., bool] = lambda **_kw: True
        self.ui = SimpleNamespace(
            ensure_main_hud=self._ensure_main_hud,
            open_phone_app=lambda app_id, **kw: self.open_phone_app_fn(app_id, **kw),
            claim_visible_rewards=lambda **kw: self.claim_visible_rewards_fn(**kw),
            dismiss_popups=lambda **kw: self.dismiss_popups_fn(**kw),
            close_page=lambda _steps=1: None,
        )

    def as_runtime(self) -> Runtime:
        return cast(Runtime, self)

    def _ensure_main_hud(self, **kw) -> bool:
        self.ensure_main_hud_calls += 1
        return bool(self.ensure_main_hud_fn(**kw))

    def log(self, text: str, *, detail: bool = False, after_stop: bool = False, kind=None) -> None:
        del detail, after_stop, kind
        self.logs.append(text)

    def diagnostic(self, category: str, reason: str, image=None, details=None) -> None:
        del image, details
        self.diagnostics.append((category, reason))

    def capture(self, **_kw):
        self.captures += 1
        return self._frame

    def ocr(self, **kw):
        return self.ocr_fn(**kw)

    def find_text(self, patterns, **kw):
        return self.find_text_fn(patterns, **kw)

    def click_text(self, patterns, **kw):
        return self.click_text_fn(patterns, **kw)

    def click_box(self, box, **_kw) -> bool:
        x, y, w, h = box
        self.clicks.append((x + w // 2, y + h // 2))
        return True

    def click(self, x: int, y: int, **_kw) -> bool:
        self.clicks.append((x, y))
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_kw) -> bool:
        self.swipes.append((x1, y1, x2, y2))
        return True

    def press_key(self, target: str | int, **_kw) -> bool:
        self.keys.append(target)
        return True

    def sleep(self, _seconds: float) -> None:
        return None


class TestDailyRoutineStopHandling(unittest.TestCase):
    def _run_routine(
        self,
        registry: Mapping[str, tuple[str, Callable[..., Any]]],
        *,
        modules: list[str],
        runtime: _FakeDailyRuntime,
        check_main_ui: bool = False,
        stopping: bool = False,
    ):
        context = _make_context(stopping=stopping)
        argv = _make_argv({"check_main_ui": check_main_ui, "modules": modules})
        recorded: list[tuple[str, str, str]] = []
        metrics_calls: list[dict[str, int]] = []

        def fake_record(module_id: str, status: str, summary: str, *, day_key: str | None = None) -> None:
            del day_key
            recorded.append((module_id, status, summary))

        with (
            patch.object(daily_tasks, "Executors", return_value=runtime),
            patch.object(daily_tasks, "MODULE_REGISTRY", registry),
            patch.object(daily_tasks, "record_module_result", side_effect=fake_record),
            patch.object(daily_tasks, "record_task_metrics", side_effect=lambda **kw: metrics_calls.append(kw)),
            patch.object(daily_tasks, "server_day_key", return_value="2026-12-21"),
            patch.object(reg_mod, "emit_event") as emit_event,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch.object(reg_mod.traceback, "print_exc"),
            patch("obsyc.agent.task_control.FailureEvidence.save") as evidence_save,
        ):
            result = daily_tasks.DailyRoutineAction().run(cast(Any, context), cast(Any, argv))

        outcome = emit_event.call_args.args[1]["outcome"] if emit_event.called else None
        return result, context, recorded, metrics_calls, evidence_save, outcome

    def test_task_stopped_rethrows_without_failed_persistence_diagnostic_or_continuation(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def mod_ok(_rt, _cfg):
            called.append("vip_card")
            return ModuleResult("种星月卡", "done", "已完成")

        def mod_stop(rt, _cfg):
            called.append("activity_center")
            rt.stopped = True
            raise TaskStopped("任务已停止。")

        def mod_after(_rt, _cfg):
            called.append("daily_shop")
            return ModuleResult("每日免费项与星锚", "done", "不应执行")

        registry = {
            "vip_card": ("种星月卡", mod_ok),
            "activity_center": ("活动中心签到", mod_stop),
            "daily_shop": ("每日免费项与星锚", mod_after),
        }

        result, context, recorded, metrics_calls, evidence_save, outcome = self._run_routine(
            registry,
            modules=["vip_card", "activity_center", "daily_shop"],
            runtime=runtime,
        )

        self.assertFalse(result)
        self.assertEqual(called, ["vip_card", "activity_center"])
        self.assertEqual(recorded, [("vip_card", "done", "已完成")])
        self.assertEqual(runtime.diagnostics, [])
        evidence_save.assert_not_called()
        self.assertEqual(outcome, "stopped")
        self.assertEqual(context.tasker.post_stop_calls, 1)
        self.assertEqual(metrics_calls, [{"done": 1, "skipped": 0, "warn": 0, "total": 3}])

        # Verify unwrapped run() genuinely re-raises TaskStopped rather than swallowing it.
        runtime2 = _FakeDailyRuntime()
        with (
            patch.object(daily_tasks, "Executors", return_value=runtime2),
            patch.object(daily_tasks, "MODULE_REGISTRY", registry),
            patch.object(daily_tasks, "record_module_result") as rec2,
            patch.object(daily_tasks, "record_task_metrics"),
            patch.object(daily_tasks, "server_day_key", return_value="2026-12-21"),
            self.assertRaises(TaskStopped),
        ):
            raw_run = getattr(daily_tasks.DailyRoutineAction.run, "__wrapped__")
            raw_run(
                daily_tasks.DailyRoutineAction(),
                _make_context(),
                _make_argv({"check_main_ui": False, "modules": ["activity_center", "daily_shop"]}),
            )
        rec2.assert_not_called()
        self.assertEqual(runtime2.diagnostics, [])

    def test_game_window_closed_rethrows_without_failed_persistence_daily_diagnostic_or_continuation(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def mod_closed(_rt, _cfg):
            called.append("activity_center")
            raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")

        def mod_after(_rt, _cfg):
            called.append("daily_shop")
            return ModuleResult("每日免费项与星锚", "done", "不应执行")

        registry = {
            "activity_center": ("活动中心签到", mod_closed),
            "daily_shop": ("每日免费项与星锚", mod_after),
        }

        result, context, recorded, metrics_calls, _evidence_save, _outcome = self._run_routine(
            registry,
            modules=["activity_center", "daily_shop"],
            runtime=runtime,
        )

        self.assertFalse(result)
        self.assertEqual(called, ["activity_center"])
        self.assertEqual(recorded, [])
        self.assertEqual(runtime.diagnostics, [])
        self.assertEqual(context.tasker.post_stop_calls, 1)
        self.assertEqual(metrics_calls, [{"done": 0, "skipped": 0, "warn": 0, "total": 2}])
        self.assertTrue(any("游戏窗口已关闭" in line for line in runtime.logs))

        # Verify unwrapped run() re-raises GameWindowClosed directly without recording failure/diagnostic.
        runtime2 = _FakeDailyRuntime()
        with (
            patch.object(daily_tasks, "Executors", return_value=runtime2),
            patch.object(daily_tasks, "MODULE_REGISTRY", registry),
            patch.object(daily_tasks, "record_module_result") as rec2,
            patch.object(daily_tasks, "record_task_metrics"),
            patch.object(daily_tasks, "server_day_key", return_value="2026-12-21"),
            self.assertRaises(GameWindowClosed),
        ):
            raw_run = getattr(daily_tasks.DailyRoutineAction.run, "__wrapped__")
            raw_run(
                daily_tasks.DailyRoutineAction(),
                _make_context(),
                _make_argv({"check_main_ui": False, "modules": ["activity_center", "daily_shop"]}),
            )
        rec2.assert_not_called()
        self.assertEqual(runtime2.diagnostics, [])

    def test_navigation_error_after_stop_is_treated_as_stop_not_module_failure(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def mod_nav_after_stop(rt, _cfg):
            called.append("activity_center")
            rt.stopped = True
            raise NavigationError("停止后按键发送失败")

        def mod_after(_rt, _cfg):
            called.append("daily_shop")
            return ModuleResult("每日免费项与星锚", "done", "不应执行")

        registry = {
            "activity_center": ("活动中心签到", mod_nav_after_stop),
            "daily_shop": ("每日免费项与星锚", mod_after),
        }

        result, context, recorded, metrics_calls, evidence_save, outcome = self._run_routine(
            registry,
            modules=["activity_center", "daily_shop"],
            runtime=runtime,
        )

        self.assertFalse(result)
        self.assertEqual(called, ["activity_center"])
        self.assertEqual(recorded, [])
        self.assertEqual(runtime.diagnostics, [])
        evidence_save.assert_not_called()
        self.assertEqual(outcome, "stopped")
        self.assertEqual(context.tasker.post_stop_calls, 1)
        self.assertEqual(metrics_calls, [{"done": 0, "skipped": 0, "warn": 0, "total": 2}])

    def test_module_breaking_on_runtime_stopped_and_returning_done_is_not_persisted(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def mod_early_done(rt, _cfg):
            called.append("activity_center")
            rt.stopped = True
            # Even if a module mistakenly returns status="done" after breaking on runtime.stopped,
            # DailyRoutineAction must not persist it as completed or continue to later modules.
            return ModuleResult("活动中心签到", "done", "扫描活动页签 1 个，领取奖励 0 次")

        def mod_after(_rt, _cfg):
            called.append("daily_shop")
            return ModuleResult("每日免费项与星锚", "done", "不应执行")

        registry = {
            "activity_center": ("活动中心签到", mod_early_done),
            "daily_shop": ("每日免费项与星锚", mod_after),
        }

        result, context, recorded, metrics_calls, evidence_save, outcome = self._run_routine(
            registry,
            modules=["activity_center", "daily_shop"],
            runtime=runtime,
        )

        self.assertFalse(result)
        self.assertEqual(called, ["activity_center"])
        self.assertEqual(recorded, [])
        self.assertEqual(runtime.diagnostics, [])
        evidence_save.assert_not_called()
        self.assertEqual(outcome, "stopped")
        self.assertEqual(context.tasker.post_stop_calls, 1)
        self.assertEqual(metrics_calls, [{"done": 0, "skipped": 0, "warn": 0, "total": 2}])

    def test_genuine_runtime_error_persists_failed_captures_diagnostic_and_continues(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def mod_boom(_rt, _cfg):
            called.append("activity_center")
            raise RuntimeError("OCR 识别超时")

        def mod_ok(_rt, _cfg):
            called.append("daily_shop")
            return ModuleResult("每日免费项与星锚", "done", "领取免费项 1 次")

        registry = {
            "activity_center": ("活动中心签到", mod_boom),
            "daily_shop": ("每日免费项与星锚", mod_ok),
        }

        result, context, recorded, metrics_calls, evidence_save, outcome = self._run_routine(
            registry,
            modules=["activity_center", "daily_shop"],
            runtime=runtime,
        )

        self.assertTrue(result)
        self.assertEqual(called, ["activity_center", "daily_shop"])
        self.assertEqual(
            recorded,
            [
                ("activity_center", "failed", "OCR 识别超时"),
                ("daily_shop", "done", "领取免费项 1 次"),
            ],
        )
        self.assertEqual(runtime.diagnostics, [("daily_activity_center", "OCR 识别超时")])
        evidence_save.assert_not_called()
        self.assertEqual(outcome, "completed")
        self.assertEqual(context.tasker.post_stop_calls, 0)
        self.assertEqual(metrics_calls, [{"done": 1, "skipped": 0, "warn": 1, "total": 2}])

    def test_stop_during_check_main_ui_aborts_before_running_modules(self) -> None:
        runtime = _FakeDailyRuntime()
        called: list[str] = []

        def stop_in_hud(**_kw) -> bool:
            runtime.stopped = True
            return False

        runtime.ensure_main_hud_fn = stop_in_hud

        def mod_after(_rt, _cfg):
            called.append("vip_card")
            return ModuleResult("种星月卡", "done", "不应执行")

        registry = {"vip_card": ("种星月卡", mod_after)}
        result, _context, recorded, metrics_calls, evidence_save, outcome = self._run_routine(
            registry,
            modules=["vip_card"],
            runtime=runtime,
            check_main_ui=True,
        )

        self.assertFalse(result)
        self.assertEqual(called, [])
        self.assertEqual(recorded, [])
        evidence_save.assert_not_called()
        self.assertEqual(outcome, "stopped")
        self.assertEqual(metrics_calls, [{"done": 0, "skipped": 0, "warn": 0, "total": 1}])

    def test_daily_module_action_does_not_persist_done_when_stopped(self) -> None:
        runtime = _FakeDailyRuntime()

        def mod_early_done(rt, _cfg):
            rt.stopped = True
            return ModuleResult("今日菜市查价/出货", "done", "中断前误报完成")

        registry = {"crop_market": ("今日菜市查价/出货", mod_early_done)}
        context = _make_context()
        argv = _make_argv({"module": "crop_market"}, node_name="Obsyc_CropMarket")
        with (
            patch.object(daily_tasks, "Executors", return_value=runtime),
            patch.object(daily_tasks, "MODULE_REGISTRY", registry),
            patch.object(daily_tasks, "record_module_result") as rec,
            patch.object(daily_tasks, "server_day_key", return_value="2026-12-21"),
            patch.object(reg_mod, "emit_event") as emit_event,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch("obsyc.agent.task_control.FailureEvidence.save") as evidence_save,
        ):
            result = daily_tasks.DailyModuleAction().run(cast(Any, context), cast(Any, argv))

        self.assertFalse(result)
        rec.assert_not_called()
        evidence_save.assert_not_called()
        self.assertEqual(emit_event.call_args.args[1]["outcome"], "stopped")


class TestDailyModulesStopBehavior(unittest.TestCase):
    def test_game_ui_helpers_short_circuit_when_stopped(self) -> None:
        runtime = _FakeDailyRuntime(stopped=True)
        ui = GameUI(runtime.as_runtime())

        self.assertFalse(ui.ensure_main_hud(max_escapes=4))
        self.assertFalse(ui.open_phone())
        self.assertFalse(ui.open_phone_app("activity_center"))
        self.assertEqual(runtime.captures, 0)
        self.assertEqual(runtime.keys, [])
        self.assertEqual(runtime.clicks, [])
        self.assertEqual(runtime.swipes, [])

    def test_ensure_main_hud_on_exit_skips_only_when_stopped_or_window_closed(self) -> None:
        # Normal completion -> calls ensure_main_hud.
        rt_ok = _FakeDailyRuntime()
        with ensure_main_hud_on_exit(rt_ok.as_runtime(), max_escapes=4):
            pass
        self.assertEqual(rt_ok.ensure_main_hud_calls, 1)

        # Recoverable RuntimeError -> still calls ensure_main_hud.
        rt_err = _FakeDailyRuntime()
        with self.assertRaises(RuntimeError):
            with ensure_main_hud_on_exit(rt_err.as_runtime(), max_escapes=4):
                raise RuntimeError("recoverable")
        self.assertEqual(rt_err.ensure_main_hud_calls, 1)

        # runtime.stopped flipped -> skips ensure_main_hud.
        rt_stop_flag = _FakeDailyRuntime()
        with ensure_main_hud_on_exit(rt_stop_flag.as_runtime(), max_escapes=4):
            rt_stop_flag.stopped = True
        self.assertEqual(rt_stop_flag.ensure_main_hud_calls, 0)

        # TaskStopped -> skips ensure_main_hud and re-raises.
        rt_ts = _FakeDailyRuntime()
        with self.assertRaises(TaskStopped):
            with ensure_main_hud_on_exit(rt_ts.as_runtime(), max_escapes=4):
                raise TaskStopped("stopped")
        self.assertEqual(rt_ts.ensure_main_hud_calls, 0)

        # GameWindowClosed -> skips ensure_main_hud and re-raises.
        rt_closed = _FakeDailyRuntime()
        with self.assertRaises(GameWindowClosed):
            with ensure_main_hud_on_exit(rt_closed.as_runtime(), max_escapes=4):
                raise GameWindowClosed("closed")
        self.assertEqual(rt_closed.ensure_main_hud_calls, 0)

    def test_activity_center_stop_mid_loop_returns_stopped_and_skips_swipe_and_hud_return(self) -> None:
        runtime = _FakeDailyRuntime()
        tab_hit = OCRHit(text="暖冬集雪签", box=(20, 120, 140, 36), score=0.98)
        runtime.ocr_fn = lambda **_kw: [tab_hit]

        def stop_on_claim(**_kw) -> int:
            runtime.stopped = True
            return 1

        runtime.claim_visible_rewards_fn = stop_on_claim
        res = daily_modules.run_activity_center(runtime.as_runtime(), {})

        self.assertEqual(res.status, "stopped")
        self.assertEqual(runtime.swipes, [])
        self.assertEqual(runtime.ensure_main_hud_calls, 0)
        self.assertEqual(runtime.diagnostics, [])

    def test_little_corner_stop_mid_browse_skips_post_loop_claim_and_returns_stopped(self) -> None:
        runtime = _FakeDailyRuntime()
        claim_calls = 0

        def stop_on_first_like(_patterns, **_kw):
            runtime.stopped = True
            return None

        def count_claims(**_kw) -> int:
            nonlocal claim_calls
            claim_calls += 1
            return 0

        runtime.click_text_fn = stop_on_first_like
        runtime.claim_visible_rewards_fn = count_claims

        res = daily_modules.run_little_corner(runtime.as_runtime(), {"little_corner_browse_count": 5})

        self.assertEqual(res.status, "stopped")
        self.assertEqual(claim_calls, 0)
        self.assertEqual(runtime.swipes, [])
        self.assertEqual(runtime.ensure_main_hud_calls, 0)

    def test_phone_entry_modules_do_not_capture_diagnostic_when_open_fails_due_to_stop(self) -> None:
        for mod_id, runner in (
            ("activity_center", daily_modules.run_activity_center),
            ("lemi_footprints", daily_modules.run_lemi_footprints),
            ("little_corner", daily_modules.run_little_corner),
            ("daily_shop", daily_modules.run_daily_shop_freebies),
            ("star_express", t1_modules.run_star_express),
        ):
            with self.subTest(module_id=mod_id):
                runtime = _FakeDailyRuntime()

                def stop_during_open(_app_id, **_kw) -> bool:
                    runtime.stopped = True
                    return False

                runtime.open_phone_app_fn = stop_during_open
                res = runner(runtime.as_runtime(), {})
                self.assertEqual(res.status, "stopped")
                self.assertEqual(runtime.diagnostics, [])

    def test_all_registered_modules_return_stopped_when_already_stopped(self) -> None:
        for mod_id, (_label, runner) in daily_modules.MODULE_REGISTRY.items():
            with self.subTest(module_id=mod_id):
                runtime = _FakeDailyRuntime(stopped=True)
                res = runner(runtime.as_runtime(), {})
                self.assertEqual(res.status, "stopped")
                self.assertEqual(runtime.diagnostics, [])
                self.assertEqual(runtime.ensure_main_hud_calls, 0)

    def test_t1_modules_mid_loop_stop_returns_stopped_never_done(self) -> None:
        # 1) run_lemi_footprints stops during tab loop
        rt_lemi = _FakeDailyRuntime()

        def lemi_click(_patterns, **_kw):
            rt_lemi.stopped = True
            return OCRHit("每日足迹", (10, 10, 80, 30), 0.99)

        rt_lemi.click_text_fn = lemi_click
        self.assertEqual(daily_modules.run_lemi_footprints(rt_lemi.as_runtime(), {}).status, "stopped")
        self.assertEqual(rt_lemi.ensure_main_hud_calls, 0)

        # 2) run_daily_shop_freebies stops during tab loop
        rt_shop = _FakeDailyRuntime()
        rt_shop.click_text_fn = lambda _p, **_kw: setattr(rt_shop, "stopped", True) or None
        self.assertEqual(
            daily_modules.run_daily_shop_freebies(rt_shop.as_runtime(), {"buy_star_anchors": 2}).status, "stopped"
        )
        self.assertEqual(rt_shop.ensure_main_hud_calls, 0)

        # 3) run_letter_box stops during dismiss_popups before delete_read
        rt_mail = _FakeDailyRuntime()
        mail_clicks: list[tuple[str, ...]] = []

        def mail_click(patterns, **_kw):
            mail_clicks.append(tuple(patterns))
            return OCRHit(patterns[0], (10, 10, 80, 30), 0.99)

        rt_mail.click_text_fn = mail_click
        rt_mail.dismiss_popups_fn = lambda **_kw: setattr(rt_mail, "stopped", True) or 1
        self.assertEqual(
            daily_modules.run_letter_box(rt_mail.as_runtime(), {"delete_read_mail": True}).status, "stopped"
        )
        self.assertFalse(any("删除已读" in p for p in mail_clicks))
        self.assertEqual(rt_mail.ensure_main_hud_calls, 0)

        # 4) run_vip_card stops during dismiss_popups
        rt_vip = _FakeDailyRuntime()
        rt_vip.dismiss_popups_fn = lambda **_kw: setattr(rt_vip, "stopped", True) or 0
        self.assertEqual(daily_modules.run_vip_card(rt_vip.as_runtime(), {}).status, "stopped")

        # 5) run_star_express stops during order loop
        rt_se = _FakeDailyRuntime()

        def se_click(patterns, **_kw):
            if "接单" in patterns:
                rt_se.stopped = True
                return OCRHit("接单", (200, 200, 80, 30), 0.99)
            return None

        rt_se.click_text_fn = se_click
        self.assertEqual(
            t1_modules.run_star_express(rt_se.as_runtime(), {"star_express_max_orders": 3}).status, "stopped"
        )
        self.assertEqual(rt_se.ensure_main_hud_calls, 0)

        # 6) run_crop_market stops while selling crops
        rt_crop = _FakeDailyRuntime()
        rt_crop.ocr_fn = lambda **_kw: [
            OCRHit("小麦 180%", (100, 100, 120, 30), 0.99),
            OCRHit("番茄 200%", (100, 180, 120, 30), 0.99),
        ]

        def crop_click(patterns, **_kw):
            if "今日菜市" in patterns:
                return OCRHit("今日菜市", (10, 10, 80, 30), 0.99)
            rt_crop.stopped = True
            return None

        rt_crop.click_text_fn = crop_click
        self.assertEqual(
            t1_modules.run_crop_market(rt_crop.as_runtime(), {"crop_market_min_ratio": 150}).status, "stopped"
        )
        self.assertEqual(rt_crop.ensure_main_hud_calls, 0)

        # 7) run_scarecrow_delegation stops during loop
        rt_scare = _FakeDailyRuntime()
        rt_scare.find_text_fn = lambda _p, **_kw: OCRHit("守耕稻草人", (10, 10, 80, 30), 0.99)

        def scare_click(patterns, **_kw):
            if "田地管理" in patterns:
                return OCRHit("田地管理", (10, 10, 80, 30), 0.99)
            rt_scare.stopped = True
            return None

        rt_scare.click_text_fn = scare_click
        self.assertEqual(t1_modules.run_scarecrow_delegation(rt_scare.as_runtime(), {}).status, "stopped")
        self.assertEqual(rt_scare.ensure_main_hud_calls, 0)

        # 8) run_galactic_bazaar stops during dismiss_popups
        rt_baz = _FakeDailyRuntime()
        rt_baz.find_text_fn = lambda _p, **_kw: OCRHit("星空街市", (10, 10, 80, 30), 0.99)
        rt_baz.dismiss_popups_fn = lambda **_kw: setattr(rt_baz, "stopped", True) or 0
        baz_click = MagicMock(return_value=None)
        rt_baz.click_text_fn = baz_click
        self.assertEqual(
            t1_modules.run_galactic_bazaar(rt_baz.as_runtime(), {"bazaar_auto_chat": True}).status, "stopped"
        )
        baz_click.assert_not_called()
        self.assertEqual(rt_baz.ensure_main_hud_calls, 0)

        # 9) run_footprint_router stops during quick_photo dispatch
        rt_fp = _FakeDailyRuntime()
        rt_fp.ocr_fn = lambda **_kw: [OCRHit("摄影达人", (100, 100, 100, 30), 0.99)]
        rt_fp.click_text_fn = lambda _p, **_kw: setattr(rt_fp, "stopped", True) or None
        self.assertEqual(t1_modules.run_footprint_router(rt_fp.as_runtime(), {}).status, "stopped")

        # 10) run_rebel_open_stone stops during stone loop
        rt_rebel = _FakeDailyRuntime()
        rt_rebel.find_text_fn = lambda p, **_kw: (
            OCRHit("热贝尔", (10, 10, 80, 30), 0.99) if "热贝尔" in p else None
        )
        rt_rebel.click_text_fn = lambda _p, **_kw: setattr(rt_rebel, "stopped", True) or None
        self.assertEqual(t1_modules.run_rebel_open_stone(rt_rebel.as_runtime(), {}).status, "stopped")
        self.assertEqual(rt_rebel.ensure_main_hud_calls, 0)

        # 11) run_npc_daily_social stops during chat popup dismiss before gift
        rt_npc = _FakeDailyRuntime()
        rt_npc.ocr_fn = lambda **_kw: [
            OCRHit("绵朵莉", (100, 100, 80, 30), 0.99),
            OCRHit("聊一聊", (100, 200, 80, 30), 0.99),
        ]
        npc_clicks: list[tuple[str, ...]] = []

        def npc_click(patterns, **_kw):
            npc_clicks.append(tuple(patterns))
            return OCRHit(patterns[0], (100, 200, 80, 30), 0.99)

        rt_npc.click_text_fn = npc_click
        rt_npc.dismiss_popups_fn = lambda **_kw: setattr(rt_npc, "stopped", True) or 1
        self.assertEqual(
            t1_modules.run_npc_daily_social(rt_npc.as_runtime(), {"npc_gift_enabled": True}).status, "stopped"
        )
        self.assertFalse(any("送礼" in p for p in npc_clicks))
        self.assertEqual(rt_npc.ensure_main_hud_calls, 0)

        # 12) run_luca_tree_check stops during dismiss_popups
        rt_luca = _FakeDailyRuntime()
        rt_luca.find_text_fn = lambda p, **_kw: (
            OCRHit("浇灌露卡树", (10, 10, 80, 30), 0.99) if "浇灌露卡树" in p else None
        )
        rt_luca.click_text_fn = lambda _p, **_kw: OCRHit("浇灌露卡树", (10, 10, 80, 30), 0.99)
        rt_luca.dismiss_popups_fn = lambda **_kw: setattr(rt_luca, "stopped", True) or 1
        self.assertEqual(t1_modules.run_luca_tree_check(rt_luca.as_runtime(), {}).status, "stopped")
        self.assertEqual(rt_luca.ensure_main_hud_calls, 0)

    def test_end_to_end_real_module_interrupted_in_daily_routine_never_persists_done(self) -> None:
        runtime = _FakeDailyRuntime()
        runtime.ocr_fn = lambda **_kw: [OCRHit("暖冬集雪签", (20, 120, 140, 36), 0.98)]

        def stop_during_claim(**_kw) -> int:
            runtime.stopped = True
            return 0

        runtime.claim_visible_rewards_fn = stop_during_claim
        next_called = False

        def next_mod(_rt, _cfg):
            nonlocal next_called
            next_called = True
            return ModuleResult("每日免费项与星锚", "done", "不应执行")

        registry = {
            "activity_center": ("活动中心签到", daily_modules.run_activity_center),
            "daily_shop": ("每日免费项与星锚", next_mod),
        }
        context = _make_context()
        argv = _make_argv({"check_main_ui": False, "modules": ["activity_center", "daily_shop"]})

        with (
            patch.object(daily_tasks, "Executors", return_value=runtime),
            patch.object(daily_tasks, "MODULE_REGISTRY", registry),
            patch.object(daily_tasks, "record_module_result") as rec,
            patch.object(daily_tasks, "record_task_metrics"),
            patch.object(daily_tasks, "server_day_key", return_value="2026-12-21"),
            patch.object(reg_mod, "emit_event") as emit_event,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch("obsyc.agent.task_control.FailureEvidence.save") as evidence_save,
        ):
            result = daily_tasks.DailyRoutineAction().run(cast(Any, context), cast(Any, argv))

        self.assertFalse(result)
        self.assertFalse(next_called)
        rec.assert_not_called()
        evidence_save.assert_not_called()
        self.assertEqual(runtime.diagnostics, [])
        self.assertEqual(emit_event.call_args.args[1]["outcome"], "stopped")


if __name__ == "__main__":
    unittest.main()
