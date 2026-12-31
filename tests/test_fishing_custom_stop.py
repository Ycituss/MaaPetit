from __future__ import annotations

from contextlib import ExitStack
import json
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent import fishing_shared as fs_mod
from obsyc.agent import fishing_stop
from obsyc.agent import fishing_vision as fv_mod
from obsyc import mcp as mcp_server
from obsyc.agent import task_control
from obsyc.agent.action import auto_recovery, coastal_fishing as cf_mod
from obsyc.agent.action.coastal_patrol import scan as scan_mod
from obsyc.agent.game_view import DisplayProfile
from obsyc.agent.navigation import controller as nav_ctrl

ROOT = Path(__file__).resolve().parents[1]


class _FakeClock:
    """Deterministic active clock simulating task_time.monotonic() with focus-loss pauses."""

    def __init__(self, start: float = 100.0) -> None:
        self.wall = start
        self.paused = 0.0

    def advance_active(self, seconds: float) -> None:
        self.wall += seconds

    def advance_paused(self, seconds: float) -> None:
        self.wall += seconds
        self.paused += seconds

    def monotonic(self) -> float:
        return self.wall - self.paused


class _FakeAdapter:
    capture_requires_foreground = False
    bindings = {"forward": SimpleNamespace(kind="key", code=87)}

    def __init__(self) -> None:
        self.released = 0
        self.up_calls: list[object] = []
        self.events: list[str] = []

    def check(self) -> None:
        pass

    def wait(self, _seconds: float, *, restore: bool = False) -> None:
        pass

    def release(self) -> None:
        self.released += 1
        self.events.append("release")

    def release_key(self, code: int) -> None:
        self.up_calls.append(code)

    def _down(self, binding) -> None:
        pass

    def _up(self, binding) -> None:
        self.up_calls.append(binding)

    def window_alive(self) -> bool:
        return True

    def foreground(self) -> bool:
        return True

    def capturable(self) -> bool:
        return True


class _FakeRuntime:
    display_profile = DisplayProfile.WINDOWED
    capture_vertical_scale = 1.0

    def __init__(
        self,
        adapter: _FakeAdapter,
        *,
        clock: _FakeClock | None = None,
        find_text_fn=None,
    ) -> None:
        self._adapter = adapter
        self.clock = clock
        self._find_text_fn = find_text_fn
        self.stopped = False
        self.logs: list[str] = []
        self.diagnostics: list[tuple[str, str]] = []
        self.controller = SimpleNamespace()
        self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _foreground_input(self) -> _FakeAdapter:
        return self._adapter

    def capture(self):
        return self._frame

    def sleep(self, seconds: float) -> None:
        if self.clock is not None and seconds > 0:
            self.clock.advance_active(seconds)

    def press_key(self, _key: str, *, post_delay: float = 0.0) -> None:
        if self.clock is not None and post_delay > 0:
            self.clock.advance_active(post_delay)

    def ocr(self, *, roi=None, frame=None):
        return []

    def find_text(self, keywords, *, roi=None, frame=None, ignore_case=False):
        if self._find_text_fn is not None:
            return self._find_text_fn(keywords, roi=roi, frame=frame)
        return None

    def log(self, text: str, *, detail: bool = False, ui_text=None, after_stop: bool = False) -> None:
        self.logs.append(text)

    def diagnostic(self, kind: str, msg: str) -> None:
        self.diagnostics.append((kind, msg))


class _FakeStatsTracker:
    fish_rarity: dict[str, str] = {}

    def __init__(self, mode: str, *, record_harvest: bool = True, meta=None, clock=None) -> None:
        self.mode = mode
        self.record_harvest = record_harvest
        self.clock = clock
        self.new_catches = 0
        self.finished_kwargs: dict | None = None
        self.meta = meta
        self.progress: list[tuple[int, int, int, int]] = []

    def record_catch(self, *args, **kwargs) -> None:
        pass

    def note_catch_rarity(self, *args, **kwargs) -> None:
        pass

    def note_catch_radiant(self, *args, **kwargs) -> None:
        pass

    def note_last_catch(self, *args, **kwargs) -> None:
        pass

    def sync(self, *args, **kwargs) -> None:
        self.snapshot = (kwargs["casts"], kwargs["catches"], kwargs["escaped"], kwargs["timeouts"])

    def flush(self, *, force: bool = False) -> None:
        self.progress.append(self.snapshot)

    def finish(self, **kwargs) -> None:
        self.finished_kwargs = kwargs

    def try_detect_account(self, *args, **kwargs) -> str:
        return "default"


class _FakeSampler:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def submit(self, *args, **kwargs) -> None:
        pass

    def maybe_capture_lighting_shift(self, *args, **kwargs) -> None:
        pass


class _FakeFishingVision:
    bite_ready = True
    tool_tab_ready = True
    rod_action_ready = True

    def __init__(self, *args, bite_fn=None, tool_visible_fn=None, **kwargs) -> None:
        self._bite_fn = bite_fn
        self._tool_visible_fn = tool_visible_fn

    def is_tool_visible(self, frame, *args, **kwargs) -> bool:
        if self._tool_visible_fn is not None:
            return bool(self._tool_visible_fn(frame))
        return False

    def is_fishing_rod_equipped(self, _frame) -> bool:
        return False

    def is_fishing_rod_active(self, _frame) -> bool:
        return True

    def detect_bite(self, frame):
        if self._bite_fn is not None:
            return self._bite_fn(frame)
        return SimpleNamespace(scale=1.0, cc_score=0.9, sq_score=0.1)


class _FakeCoastalVision:
    reticle_ready = True


class _FakeFoodVision:
    ready = False


class _FakeDialogueDetector:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def detect(self, _frame):
        return None


class FishingStopPolicyUnitTests(unittest.TestCase):
    def test_parse_legacy_and_custom_policies(self) -> None:
        legacy = fishing_stop.parse_fishing_stop_policy({"max_catches": 50}, mode="coastal")
        self.assertFalse(legacy.custom_enabled)
        self.assertEqual(legacy.effective_target_catches, 50)

        custom = fishing_stop.parse_fishing_stop_policy(
            {
                "max_catches": 20,
                "custom_stop": True,
                "custom_target_catches": "13",
                "custom_max_duration_minutes": "25",
            },
            mode="inland_lake",
        )
        self.assertTrue(custom.custom_enabled)
        self.assertEqual(custom.effective_target_catches, 13)
        self.assertEqual(custom.max_duration_minutes, 25)
        self.assertFalse(custom.is_invalid_custom)

        invalid_custom = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": "", "custom_max_duration_minutes": 0},
            mode="coastal",
        )
        self.assertTrue(invalid_custom.is_invalid_custom)

        bool_rejected = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": True, "custom_max_duration_minutes": False},
            mode="inland_lake",
        )
        self.assertTrue(bool_rejected.is_invalid_custom)

        patrol_only = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": 10, "custom_max_duration_minutes": 5},
            mode="coastal",
            patrol_only=True,
        )
        self.assertFalse(patrol_only.custom_enabled)
        self.assertFalse(patrol_only.is_invalid_custom)
        self.assertEqual(patrol_only.effective_target_catches, 0)

    def test_controller_excludes_focus_loss_pause_and_supports_readonly_elapsed(self) -> None:
        clock = _FakeClock(start=500.0)
        policy = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": 0, "custom_max_duration_minutes": 25},
            mode="inland_lake",
        )
        ctrl = fishing_stop.FishingStopController(policy, now_fn=clock.monotonic)
        ctrl.start()

        # Active 10 minutes
        clock.advance_active(10 * 60)
        self.assertIsNone(ctrl.check(0))

        # Focus-lost pause 5 minutes: must NOT count toward 25-minute limit
        clock.advance_paused(5 * 60)
        self.assertAlmostEqual(ctrl.elapsed_seconds(), 600.0)
        self.assertIsNone(ctrl.check(0))

        # Active another 14m59s -> still running
        clock.advance_active(14 * 60 + 59)
        self.assertIsNone(ctrl.check(0))

        # Active 1 more second -> reaches 25 minutes
        clock.advance_active(1)
        self.assertEqual(ctrl.check(0), "已达到 25 分钟")


class CoastalFishingCustomStopTests(unittest.TestCase):
    def _run_coastal(
        self,
        params: dict,
        *,
        clock: _FakeClock,
        ocean_side=None,
        incoming_call=None,
        lost_coast=False,
        outcomes: list[str],
        per_outcome_active_s: float = 0.0,
        pause_after_outcome: dict[int, float] | None = None,
        pitch_calls: list[dict] | None = None,
    ):
        adapter = _FakeAdapter()
        runtime = _FakeRuntime(adapter, clock=clock)
        stats_holder: list[_FakeStatsTracker] = []
        action = cf_mod.CoastalFishingAction()
        call_idx = 0

        def _make_stats(mode, *, record_harvest=True, meta=None, clock=None):
            st = _FakeStatsTracker(mode, record_harvest=record_harvest, meta=meta, clock=clock)
            stats_holder.append(st)
            return st

        fish_shadow = SimpleNamespace(
            cx=640.0,
            cy=360.0,
            dist_to_player=200.0,
            area_px=120,
            box=(620, 340, 40, 40),
            source="cv",
            is_gold=False,
            peak_contrast=50.0,
        )

        def _fake_finish_cast_and_reel(*args, **kwargs):
            nonlocal call_idx
            outcome = outcomes[min(call_idx, len(outcomes) - 1)]
            call_idx += 1
            if per_outcome_active_s > 0:
                clock.advance_active(per_outcome_active_s)
            if pause_after_outcome and call_idx in pause_after_outcome:
                clock.advance_paused(pause_after_outcome[call_idx])
            if outcome == "duration_reached":
                return fs_mod.CastDurationReached()
            if outcome == "caught":
                return fs_mod.CastCaught()
            if outcome == "escaped":
                return fs_mod.CastEscaped()
            return fs_mod.CastMiss()

        fake_task_time = SimpleNamespace(monotonic=clock.monotonic, sleep=lambda s: clock.advance_active(s))
        fake_aim_res = SimpleNamespace(status="hit_cast", drop_xy=(640, 360), cancel_reason=None, frame=None, rejected_sources=(), target_is_gold=False, target_source="cv", target_box=None, target_conf=None)

        ocean = np.zeros((720, 1280), dtype=np.uint8)
        if not lost_coast:
            ocean[:, 640:] = 255
        coast = cf_mod.analyze_coastline(runtime._frame, "right", ocean_mask=ocean)
        contour = cf_mod.plan_coastal_contour_2d(ocean, "right")
        patches = [
            patch.object(cf_mod, "Runtime", return_value=runtime),
            patch.object(cf_mod, "FishingVision", return_value=_FakeFishingVision(tool_visible_fn=lambda _f: True)),
            patch.object(cf_mod, "CoastalVision", return_value=_FakeCoastalVision()),
            patch.object(cf_mod, "DialogueDetector", return_value=_FakeDialogueDetector()),
            patch.object(cf_mod, "FoodVision", return_value=_FakeFoodVision()),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=_FakeSampler()),
            patch.object(cf_mod, "FishingSessionTracker", side_effect=_make_stats),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            patch.object(cf_mod, "detect_ocean_side", side_effect=ocean_side, return_value="right"),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(ocean, None)),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "analyze_coastline", return_value=coast),
            patch.object(cf_mod, "plan_coastal_contour_2d", return_value=contour),
            patch.object(cf_mod, "has_fishing_blocking_popup_cue", return_value=False),
            patch.object(cf_mod, "detect_fish_shadows", return_value=[] if lost_coast else [fish_shadow]),
            patch.object(cf_mod, "select_fish_shadows", side_effect=lambda fishes, **_kw: fishes),
            patch.object(cf_mod, "detect_incoming_call_popup", side_effect=incoming_call, return_value=None),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(cf_mod, "aim_and_cast_reticle", return_value=fake_aim_res),
            patch.object(cf_mod, "submit_aim_samples", lambda *a, **kw: None),
            patch.object(nav_ctrl, "relative_camera", lambda *a, **kw: None),
            patch.object(cf_mod, "task_time", fake_task_time),
            patch.object(fishing_stop, "task_time", fake_task_time),
            patch.object(fishing_stop, "active_clock", return_value=clock.monotonic),
            patch.object(
                cf_mod,
                "pitch_to_top_down",
                (lambda *a, **kw: pitch_calls.append(dict(kw))) if pitch_calls is not None else (lambda *a, **kw: None),
            ),
            patch.object(action, "_verify_fish_multi_angle", return_value=(fish_shadow, 0)),
            patch.object(action, "_finish_cast_and_reel", side_effect=_fake_finish_cast_and_reel),
            patch.object(cf_mod, "ensure_stamina", return_value=fs_mod.StaminaReady(frame=runtime._frame)),
            patch("obsyc.agent.telemetry.record_task_metrics", lambda **kw: None),
        ]
        with ExitStack() as stack:
            for ctx in patches:
                stack.enter_context(ctx)
            argv = SimpleNamespace(custom_action_param=json.dumps(params), node_name="Obsyc_CoastalFishing", task_detail=SimpleNamespace(task_id=101))
            result = action.run(SimpleNamespace(), argv)

        return result, runtime, adapter, stats_holder[0] if stats_holder else None

    def test_coastal_star_visit_returns_and_resumes_fishing(self) -> None:
        for platform in ("win32", "darwin"):
            with self.subTest(platform=platform):
                self._check_star_recovery(platform)

    def _check_star_recovery(self, platform: str) -> None:
        with (
            patch.object(auto_recovery.sys, "platform", platform),
            patch.object(auto_recovery, "visit_by_star_code", return_value=True) as visit,
            patch.object(auto_recovery, "request_recovery_planet_visit") as friends,
            patch.object(auto_recovery, "return_to_own_planet", return_value=True) as home,
            patch.object(auto_recovery, "relative_camera", return_value=True) as camera,
            patch.object(_FakeRuntime, "hold_key", create=True, return_value=True) as move,
            patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
        ):
            result, runtime, _, stats = self._run_coastal(
                {"auto_recover": True, "use_star_code": True, "star_code": " abcd1234 ", "max_catches": 1},
                clock=_FakeClock(), ocean_side=[None, "right", "right"], outcomes=["caught"],
            )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 1)
        visit.assert_called_once()
        self.assertEqual(visit.call_args.args, (runtime, "ABCD1234"))
        home.assert_called_once_with(runtime, expired=visit.call_args.kwargs["expired"])
        move.assert_called_with("forward", 1.0)
        self.assertEqual(camera.call_count, 3)
        friends.assert_not_called()
        self.assertNotIn("ABCD1234", str(runtime.logs).upper())

    def test_failed_coastal_star_visit_never_switches_to_friends(self) -> None:
        for lost in (True, False):
            with (
                self.subTest(lost_coast=lost),
                patch.object(auto_recovery.sys, "platform", "win32"),
                patch.object(auto_recovery, "visit_by_star_code", return_value=False) as visit,
                patch.object(auto_recovery, "request_recovery_planet_visit") as friends,
                patch.object(auto_recovery, "return_to_own_planet") as home,
                patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
                patch.object(cf_mod.CoastalFishingAction, "_walk_guarded", return_value="stalled"),
                patch.object(scan_mod, "return_to_coast_via_map", return_value=(None, False, None)),
            ):
                result, runtime, _, stats = self._run_coastal(
                    {"auto_recover": True, "use_star_code": True, "star_code": "ABCD1234",
                     "no_catch_stop_minutes": 0 if lost else 1},
                    clock=_FakeClock(), lost_coast=lost, outcomes=["miss"], per_outcome_active_s=61,
                )
                self.assertFalse(result)
                visit.assert_called_once()
                friends.assert_not_called()
                home.assert_not_called()
                self.assertEqual(stats.finished_kwargs["stop_reason"], "码头自动脱离失败")
                self.assertNotIn("ABCD1234", str(runtime.logs))

    def test_coastal_validates_only_active_star_code_before_fishing(self) -> None:
        for platform, code in (("win32", ""), ("win32", "12345678"), ("linux", "ABCD1234")):
            with self.subTest(platform=platform, code=code), patch.object(auto_recovery.sys, "platform", platform):
                result, runtime, _, stats = self._run_coastal(
                    {"auto_recover": True, "use_star_code": True, "star_code": code},
                    clock=_FakeClock(), outcomes=[],
                )
                self.assertFalse(result)
                self.assertIsNone(stats)
                self.assertIn("星空码", str(runtime.logs))
        result, _, _, _ = self._run_coastal(
            {"auto_recover": False, "use_star_code": True, "star_code": "", "max_catches": 1},
            clock=_FakeClock(), outcomes=["caught"],
        )
        self.assertTrue(result)

    def test_pier_restarts_patrol_after_a_transient_miss_and_uses_map_as_last_resort(self) -> None:
        miss = (None, False, None)
        hit = ("right", True, None)
        for initial, sweeps, map_side, expected_catches in (
            (["left", "left"], [], None, 1),
            (["left", None], [hit], None, 1),
            ([None], [miss, hit], None, 1),
            ([None], [miss, miss], "left", 1),
            (["left", None], [miss, miss], None, 0),
        ):
            with (
                self.subTest(initial=initial, sweeps=sweeps, map_side=map_side),
                patch.object(cf_mod, "recover_position", return_value=True) as recover,
                patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", side_effect=[miss, miss, *sweeps]) as scan,
                patch.object(cf_mod, "return_to_coast_via_map", return_value=(map_side, bool(map_side), None)) as map_return,
            ):
                result, runtime, _, stats = self._run_coastal(
                    {"max_catches": 1, "auto_recover": True}, clock=_FakeClock(), outcomes=["caught"],
                    ocean_side=[None, *initial],
                )
                recover.assert_called_once()
                self.assertTrue(recover.call_args.kwargs["for_fishing"])
                self.assertIsNone(recover.call_args.kwargs["star_code"])
                self.assertEqual([c.kwargs["raised"] for c in scan.call_args_list],
                                 [False, True] + [False, True][:len(sweeps)])
                self.assertEqual(map_return.call_count, int(sweeps == [miss, miss]))
                self.assertTrue(any("重新进入海岸巡逻" in line for line in runtime.logs))
                self.assertEqual(stats.finished_kwargs["catches"], expected_catches)
                self.assertEqual(bool(getattr(result, "success", result)), bool(expected_catches))
                if not expected_catches:
                    self.assertEqual(stats.finished_kwargs["status"], "interrupted")

    def test_incoming_call_on_the_beach_is_handled_before_rescanning(self) -> None:
        miss = (None, False, None)
        calls = iter([None, (1146, 160)])
        with (
            patch.object(cf_mod, "recover_position", return_value=True) as recover,
            patch.object(_FakeRuntime, "click", create=True, return_value=True) as click,
            patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place",
                         side_effect=[miss, miss, ("right", True, None)]),
        ):
            _, _, _, stats = self._run_coastal(
                {"max_catches": 1, "auto_recover": True}, clock=_FakeClock(), outcomes=["caught"],
                ocean_side=[None, None], incoming_call=lambda frame: next(calls, None),
            )
        click.assert_called_once_with(1146, 160, post_delay=0.45, hold_alt=True)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["catches"], 1)

    def test_coastal_catch_limit_wins_over_duration(self) -> None:
        clock = _FakeClock()
        result, runtime, adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=50.0,
        )
        self.assertTrue(result)
        self.assertGreaterEqual(adapter.released, 1)
        self.assertEqual(stats.finished_kwargs["catches"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 20 条")
        self.assertTrue(any("已钓够 20 条" in line for line in runtime.logs))

    def test_coastal_duration_wins_over_catch_limit_and_logs_actual_catches(self) -> None:
        clock = _FakeClock()
        result, runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=150.0,
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 12)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 30 分钟")
        summary_logs = [line for line in runtime.logs if "海岸巡逻自动钓鱼结束" in line]
        self.assertTrue(any("已达到 30 分钟" in line and "完成收竿 12 次" in line for line in summary_logs))

    def test_coastal_catches_only_excludes_misses_and_escapes(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 13,
                "custom_max_duration_minutes": 0,
            },
            clock=clock,
            outcomes=["miss", "escaped", "caught"] * 15,
        )
        self.assertTrue(result)
        self.assertEqual(stats.meta["obsyc_task_id"], 101)
        self.assertEqual(stats.progress[:3], [(1, 0, 0, 1), (2, 0, 1, 1), (3, 1, 1, 1)])
        self.assertEqual(stats.finished_kwargs["catches"], 13)
        self.assertGreater(stats.finished_kwargs["casts"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 13 条")

    def test_coastal_duration_only_excludes_focus_loss_pause(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 0,
                "custom_max_duration_minutes": 25,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=300.0,
            pause_after_outcome={2: 300.0},
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 5)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 25 分钟")

    def test_coastal_default_stops_with_error_after_five_minutes_without_catches(self) -> None:
        result, runtime, adapter, stats = self._run_coastal(
            {"record_harvest": False}, clock=_FakeClock(),
            outcomes=["miss", "escaped"], per_outcome_active_s=100.0,
        )
        self.assertFalse(result)
        self.assertGreaterEqual(adapter.released, 1)
        self.assertEqual(stats.finished_kwargs["casts"], 3)
        self.assertEqual(stats.finished_kwargs["catches"], 0)
        self.assertEqual(stats.finished_kwargs["status"], "interrupted")
        self.assertEqual(stats.finished_kwargs["stop_reason"], "连续 5 分钟未有鱼获")
        self.assertTrue(any("异常停止：连续 5 分钟未有鱼获" in log for log in runtime.logs))

    def test_unlimited_patrol_reports_failed_coast_search_as_interrupted(self) -> None:
        with (
            patch.object(cf_mod.CoastalFishingAction, "_walk_guarded", return_value="stalled"),
            patch.object(cf_mod.CoastalFishingAction, "_reacquire_lost_coast", return_value=(None, False)),
        ):
            result, runtime, _, stats = self._run_coastal(
                {"auto_recover": False, "no_catch_stop_minutes": 0},
                clock=_FakeClock(), outcomes=[], lost_coast=True,
            )
        self.assertEqual(stats.finished_kwargs["status"], "interrupted")
        self.assertIn("海岸巡逻安全停止", stats.finished_kwargs["stop_reason"])
        self.assertIn(stats.finished_kwargs["stop_reason"], runtime.logs)
        self.assertFalse(result)

    def test_repeated_coast_loss_is_bounded_even_without_a_no_catch_timer(self) -> None:
        for minutes in (0, 5):
            clock = _FakeClock()

            def visit(*args, **kwargs):
                clock.advance_active(70)
                return recover.call_count == 1  # Also bound the test if the guard regresses.

            with (
                self.subTest(minutes=minutes),
                patch.object(cf_mod, "recover_position", side_effect=visit) as recover,
                patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
                patch.object(cf_mod.CoastalFishingAction, "_walk_guarded", return_value="stalled"),
                patch.object(cf_mod, "return_to_coast_via_map", return_value=(None, False, None)) as map_return,
                patch.object(scan_mod, "return_to_coast_via_map", map_return),
            ):
                result, runtime, _, stats = self._run_coastal(
                    {"auto_recover": True, "no_catch_stop_minutes": minutes},
                    clock=clock, outcomes=[], lost_coast=True,
                )
                self.assertFalse(result)
                self.assertEqual(map_return.call_count, 2)
                recover.assert_called_once()
                self.assertEqual(stats.finished_kwargs["status"], "interrupted")
                self.assertIn("已复位一次", stats.finished_kwargs["stop_reason"])
                self.assertFalse(any("暂未确认可抛竿鱼影" in msg for msg in runtime.logs))

    def test_startup_and_timeout_share_one_recovery_until_a_catch(self) -> None:
        with (
            patch.object(cf_mod, "recover_position", side_effect=[True, False]) as recover,
            patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
        ):
            result, _, _, stats = self._run_coastal(
                {"auto_recover": True, "no_catch_stop_minutes": 1}, clock=_FakeClock(),
                ocean_side=[None, "right", "right"], outcomes=["miss"], per_outcome_active_s=61,
            )
        self.assertFalse(result)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["stop_reason"], "连续 1 分钟未有鱼获")

    def test_duration_wins_when_startup_recovery_or_cast_spans_both_deadlines(self) -> None:
        for startup in (True, False):
            clock = _FakeClock()

            def visit(runtime, *, expired, **kwargs):
                clock.advance_active(125)
                self.assertTrue(expired())
                return False

            with (
                self.subTest(startup=startup),
                patch.object(cf_mod, "recover_position", side_effect=visit) as recover,
                patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
            ):
                result, runtime, _, stats = self._run_coastal(
                    {"auto_recover": True, "no_catch_stop_minutes": 1,
                     "custom_stop": True, "custom_max_duration_minutes": 2},
                    clock=clock, ocean_side=[None] if startup else None,
                    outcomes=["duration_reached"], per_outcome_active_s=125,
                )
                self.assertTrue(result)
                self.assertEqual(recover.call_count, int(startup))
                self.assertEqual(stats.finished_kwargs["status"], "completed")
                self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 2 分钟")
                self.assertFalse(any("异常停止" in msg for msg in runtime.logs))

    def test_coastal_five_minute_alert_only_during_live_patrol(self) -> None:
        for params, outcomes, recovered, seconds, expected in (
            ({"auto_recover": False}, ["miss"], False, 301, []),
            ({"auto_recover": True}, ["miss"], False, 301, []),
            ({"auto_recover": True, "max_catches": 1}, ["miss", "caught"], True, 301, [True, False]),
            ({"custom_stop": True, "custom_max_duration_minutes": 5}, ["miss"], False, 301, []),
            ({"no_catch_stop_minutes": 0, "max_catches": 1}, ["miss", "caught"], False, 100, []),
            ({"no_catch_stop_minutes": 8, "max_catches": 1}, ["miss", "caught"], False, 301, [True, False]),
            ({"no_catch_stop_minutes": 0, "max_catches": 2},
             ["miss", "miss", "caught", "miss", "caught"], False, 301, [True, False, True, False]),
        ):
            with self.subTest(params=params), patch("obsyc.agent.client_events._write_event_line") as emit:
                def visit(*args, **kwargs):
                    emit.assert_not_called()
                    return recovered

                with patch.object(cf_mod, "recover_position", side_effect=visit):
                    self._run_coastal(params, clock=_FakeClock(), outcomes=outcomes,
                                      per_outcome_active_s=seconds, pause_after_outcome={1: 600})
                self.assertEqual(
                    [call.args[0] for call in emit.call_args_list],
                    ["__OBSYC_FISHING_NO_CATCH_V2__" + json.dumps(
                        {"task": 101, "cycle": i // 2 + 1, "active": active}
                    ) for i, active in enumerate(expected)],
                )

    def test_stop_and_alert_share_a_single_patrol_timestamp(self) -> None:
        policy = fishing_stop.parse_fishing_stop_policy({}, mode="coastal")
        ticks = iter([0.0, 299.999, 300.0])
        controller = fishing_stop.FishingStopController(policy, now_fn=lambda: next(ticks))
        controller.start(101)
        with patch("obsyc.agent.client_events._write_event_line") as emit:
            controller.patrol()
            controller.patrol()
            emit.assert_not_called()

    def test_pond_alert_does_not_wait_on_a_confirmed_catch(self) -> None:
        policy = fishing_stop.parse_fishing_stop_policy({"no_catch_stop_minutes": 0}, mode="inland_lake")
        clock = _FakeClock()
        with (
            patch.object(fishing_stop, "active_clock", return_value=clock.monotonic),
            patch.object(fishing_stop.task_time, "monotonic", side_effect=[0.0]) as blocking,
        ):
            controller = fishing_stop.FishingStopController(policy)
            controller.start(32)
            controller.patrol()
            controller.note_catch()
            blocking.assert_called_once_with()

    def test_pond_watch_follows_catches_and_respects_deadlines(self) -> None:
        for minutes in (0, 5, 10):
            clock = _FakeClock()
            policy = fishing_stop.parse_fishing_stop_policy({"no_catch_stop_minutes": minutes}, mode="inland_lake")
            controller = fishing_stop.FishingStopController(policy, now_fn=clock.monotonic)
            controller.start(32)
            with self.subTest(minutes=minutes), patch("obsyc.agent.client_events._write_event_line") as emit:
                clock.advance_active(300)
                controller.patrol()
                if minutes == 5:
                    emit.assert_not_called()
                    continue
                controller.note_catch()
                clock.advance_paused(600)
                controller.patrol()
                clock.advance_active(300)
                controller.patrol()
                self.assertEqual(
                    [json.loads(call.args[0].removeprefix("__OBSYC_FISHING_NO_CATCH_V2__"))
                     for call in emit.call_args_list],
                    [{"task": 32, "cycle": n, "active": active}
                     for n, active in [(1, True), (1, False), (2, True)]],
                )

    def test_alert_uses_product_minutes_and_resets_only_on_a_catch(self) -> None:
        with patch("obsyc.agent.client_events.NO_CATCH_MINUTES", 2), patch(
            "obsyc.agent.client_events._write_event_line"
        ) as emit:
            watch = fishing_stop.FishingCatchWatch(101, 0)
            watch.patrol(119)
            emit.assert_not_called()
            watch.patrol(120)
            watch.patrol(240)
            watch.caught(241)
            watch.patrol(360)
            self.assertEqual(emit.call_count, 2)
            watch.patrol(361)
            self.assertEqual(
                [json.loads(call.args[0].removeprefix("__OBSYC_FISHING_NO_CATCH_V2__"))
                 for call in emit.call_args_list],
                [{"task": 101, "cycle": cycle, "active": active}
                 for cycle, active in [(1, True), (1, False), (2, True)]],
            )

    def test_coastal_alert_boundary_and_missing_task(self) -> None:
        with patch("obsyc.agent.client_events._write_event_line") as emit:
            fishing_stop.FishingCatchWatch(None, 0).patrol(300)
            watch = fishing_stop.FishingCatchWatch(101, 10)
            watch.patrol(309.99)
            emit.assert_not_called()
            for _ in range(10):
                watch.patrol(310)
            emit.assert_called_once()

    def test_no_catch_recovery_restarts_timer_at_shore_and_preserves_catches(self) -> None:
        clock = _FakeClock()

        def visit(runtime, *, expired, **kwargs):
            clock.advance_active(350)
            self.assertFalse(expired())
            return True

        with patch.object(cf_mod, "recover_position", side_effect=visit) as recover:
            result, runtime, _, stats = self._run_coastal(
                {"auto_recover": True, "max_catches": 2}, clock=clock,
                outcomes=["caught", "miss", "miss", "duration_reached", "miss", "caught"],
                per_outcome_active_s=100,
            )
        self.assertTrue(result)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["catches"], 2)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 2 条")
        self.assertTrue(any("无鱼获计时已重置" in msg for msg in runtime.logs))
        self.assertFalse(any("异常停止" in msg for msg in runtime.logs))

    def test_no_catch_recovery_is_limited_to_once_until_a_real_catch(self) -> None:
        for outcomes, visits in ((["miss"], 1), (["miss", "caught", "escaped"], 2)):
            with self.subTest(outcomes=outcomes), patch.object(
                cf_mod, "recover_position", return_value=True,
            ) as recover:
                result, _, _, stats = self._run_coastal(
                    {"auto_recover": True, "no_catch_stop_minutes": 1}, clock=_FakeClock(),
                    outcomes=outcomes, per_outcome_active_s=61,
                )
                self.assertFalse(result)
                self.assertEqual(recover.call_count, visits)
                self.assertEqual(stats.finished_kwargs["status"], "interrupted")
                self.assertEqual(stats.finished_kwargs["stop_reason"], "连续 1 分钟未有鱼获")

    def test_no_catch_timeout_during_startup_visit_does_not_request_another_visit(self) -> None:
        clock = _FakeClock()

        def visit(runtime, *, expired, **kwargs):
            clock.advance_active(62)
            self.assertFalse(expired())
            return True

        with (
            patch.object(cf_mod, "recover_position", side_effect=visit) as recover,
            patch.object(cf_mod.CoastalFishingAction, "_scan_360_in_place", return_value=(None, False, None)),
        ):
            result, _, _, stats = self._run_coastal(
                {"auto_recover": True, "no_catch_stop_minutes": 1}, clock=clock,
                outcomes=["miss"], per_outcome_active_s=61, ocean_side=[None, "right", "right"],
            )
        self.assertFalse(result)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["casts"], 1)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "连续 1 分钟未有鱼获")

    def test_manual_stop_during_no_catch_recovery_does_not_resume_patrol(self) -> None:
        def stop(runtime, **kwargs):
            runtime.stopped = True
            return False

        with patch.object(cf_mod, "recover_position", side_effect=stop) as recover:
            result, _, _, stats = self._run_coastal(
                {"auto_recover": True}, clock=_FakeClock(), outcomes=["miss"], per_outcome_active_s=301,
            )
        self.assertFalse(result)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["casts"], 1)
        self.assertEqual(stats.finished_kwargs["status"], "stopped")

    def test_no_catch_recovery_failure_stops_immediately(self) -> None:
        with patch.object(cf_mod, "recover_position", return_value=False) as recover:
            result, _, _, stats = self._run_coastal(
                {"auto_recover": True}, clock=_FakeClock(), outcomes=["miss"], per_outcome_active_s=301,
            )
        self.assertFalse(result)
        recover.assert_called_once()
        self.assertEqual(stats.finished_kwargs["stop_reason"], "码头自动脱离失败")

    def test_no_catch_recovery_respects_total_duration_before_and_during_visit(self) -> None:
        for minutes, visits in ((1, 0), (2, 1)):
            clock = _FakeClock()

            def visit(runtime, *, expired, **kwargs):
                clock.advance_active(61)
                self.assertTrue(expired())
                return False

            with self.subTest(minutes=minutes), patch.object(cf_mod, "recover_position", side_effect=visit) as recover:
                result, _, _, stats = self._run_coastal(
                    {"auto_recover": True, "no_catch_stop_minutes": 1,
                     "custom_stop": True, "custom_max_duration_minutes": minutes},
                    clock=clock, outcomes=["miss"], per_outcome_active_s=61,
                )
                self.assertTrue(result)
                self.assertEqual(recover.call_count, visits)
                self.assertEqual(stats.finished_kwargs["stop_reason"], f"已达到 {minutes} 分钟")

    def test_coastal_successful_catch_resets_timer_without_fish_name_tracking(self) -> None:
        result, _runtime, _adapter, stats = self._run_coastal(
            {"max_catches": 2, "record_harvest": False}, clock=_FakeClock(),
            outcomes=["miss", "caught", "miss", "caught"], per_outcome_active_s=80.0,
            pause_after_outcome={1: 3600.0},
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 2)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 2 条")

    def test_no_catch_limit_can_be_disabled_or_skipped_on_patrol_only(self) -> None:
        clock = _FakeClock()
        for mode, params, patrol_only in (
            ("coastal", {"no_catch_stop_minutes": "0"}, False),
            ("coastal", {"no_catch_stop_minutes": "1"}, True),
        ):
            with self.subTest(mode=mode, params=params, patrol_only=patrol_only):
                policy = fishing_stop.parse_fishing_stop_policy(params, mode=mode, patrol_only=patrol_only)
                controller = fishing_stop.FishingStopController(policy, now_fn=clock.monotonic)
                controller.start()
                clock.advance_active(3600.0)
                self.assertIsNone(controller.timed_stop())

    def test_coastal_no_catch_and_duration_use_the_earlier_deadline(self) -> None:
        for no_catch_minutes, duration_minutes, expected in (
            (1, 2, "no_catch_reached"), (2, 1, "duration_reached"),
        ):
            with self.subTest(no_catch_minutes=no_catch_minutes):
                clock = _FakeClock()
                policy = fishing_stop.parse_fishing_stop_policy({
                    "no_catch_stop_minutes": no_catch_minutes, "custom_stop": True,
                    "custom_max_duration_minutes": duration_minutes,
                }, mode="coastal")
                controller = fishing_stop.FishingStopController(policy, now_fn=clock.monotonic)
                controller.start()
                clock.advance_active(59.9)
                self.assertIsNone(controller.timed_stop())
                clock.advance_paused(120.0)
                self.assertIsNone(controller.timed_stop())
                clock.advance_active(61.0)
                self.assertEqual(controller.timed_stop(), expected)

    def test_no_catch_reason_label_settles_with_structured_code(self) -> None:
        policy = fishing_stop.parse_fishing_stop_policy({"no_catch_stop_minutes": 5}, mode="coastal")
        controller = fishing_stop.FishingStopController(policy, now_fn=lambda: 0.0)
        label = controller.no_catch_reason_label()
        self.assertEqual(label, "连续 5 分钟未有鱼获")
        self.assertEqual(
            fishing_stop.settled_reason("completed", label),
            {"reason_code": "no_catch", "reason_value": 5},
        )
        self.assertEqual(
            fishing_stop.settled_reason("stopped", label),
            {"reason_code": "no_catch", "reason_value": 5},
        )
        self.assertEqual(
            fishing_stop.settled_reason("failed", label),
            {"reason_code": "unknown"},
        )

    def test_coastal_legacy_max_catches_preserved(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {"max_catches": 2, "record_harvest": False},
            clock=clock,
            outcomes=["caught"],
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 2)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 2 条")

    def test_coastal_scheduled_footprints_wiring_and_patrol_idle_trigger(self) -> None:
        import sys
        from obsyc.agent.claim_assist import HudFootprintsClaimResult

        clock = _FakeClock()
        seen_calls: list[tuple[str, str, str | None]] = []
        due_checks = 0

        def _fake_due(state, **_kw):
            nonlocal due_checks
            due_checks += 1
            return due_checks == 1

        def _fake_claim(runtime, frame, vision, state, **kwargs):
            seen_calls.append((state.mode, state.scheduled_time, kwargs.get("account_key")))
            if len(seen_calls) == 2:
                return HudFootprintsClaimResult(
                    triggered=True, claimed_perm=1, claimed_daily=1, returned_to_hud=True, reason="claimed"
                )
            return HudFootprintsClaimResult(triggered=False, reason="not_due")

        orig_make_stats = _FakeStatsTracker

        class _AcctStatsTracker(orig_make_stats):
            account_key = "CN:888888"

        pitch_calls: list[dict] = []
        with (
            patch.object(cf_mod, "CollectionAssistVision", return_value=SimpleNamespace(ready=True, badge_template=None)),
            patch.object(cf_mod, "is_scheduled_footprints_claim_due", side_effect=_fake_due),
            patch.object(cf_mod, "maybe_claim_hud_footprints", side_effect=_fake_claim),
            patch.object(sys.modules[__name__], "_FakeStatsTracker", _AcctStatsTracker),
        ):
            result, runtime, _adapter, stats = self._run_coastal(
                {
                    "max_catches": 1,
                    "record_harvest": False,
                    "auto_claim_footprints": True,
                    "auto_claim_footprints_mode": "scheduled",
                    "auto_claim_footprints_time": "05:50",
                },
                clock=clock,
                outcomes=["caught"],
                pitch_calls=pitch_calls,
            )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 1)
        # Startup check + patrol idle scheduled trigger both receive scheduled state & detected account key.
        self.assertGreaterEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0], ("scheduled", "05:50", "CN:888888"))
        self.assertEqual(seen_calls[1], ("scheduled", "05:50", "CN:888888"))
        self.assertTrue(any("每日 05:50 定时领足迹" in msg for msg in runtime.logs))
        # Patrol idle scheduled trigger restores top-down pitch (startup + patrol trigger).
        self.assertGreaterEqual(len(pitch_calls), 2)

    def test_coastal_idle_orders_run_before_due_footprints(self):
        from obsyc.agent.claim_assist import HudFootprintsClaimResult
        events = []
        def claim(*_args, **_kwargs):
            events.append("footprints")
            return HudFootprintsClaimResult(triggered=False)
        with (
            patch.object(cf_mod, "CollectionAssistVision", return_value=SimpleNamespace(ready=True)),
            patch.object(cf_mod, "is_scheduled_footprints_claim_due", return_value=True),
            patch.object(cf_mod, "maybe_claim_hud_footprints", side_effect=claim),
            patch.object(cf_mod.star_orders, "pending", side_effect=lambda: "order" not in events),
            patch.object(cf_mod.star_orders, "check", side_effect=lambda *_: events.append("order") or True),
        ):
            self._run_coastal({"max_catches": 1, "auto_claim_footprints": True,
                               "auto_claim_footprints_mode": "periodic"},
                              clock=_FakeClock(), outcomes=["caught"])
        # One setup check before patrol, then both actions become due together.
        self.assertEqual(events[:3], ["footprints", "order", "footprints"])

    def test_periodic_footprints_mode_wired_into_coastal_startup_and_patrol_idle(self):
        import sys
        from obsyc.agent.action import coastal_fishing as cf_mod
        from obsyc.agent.claim_assist import HudFootprintsClaimResult

        clock = _FakeClock()
        seen_calls: list[tuple[str, int, str | None]] = []
        due_checks = 0

        def _fake_due(state, **_kw):
            nonlocal due_checks
            due_checks += 1
            return due_checks == 1

        def _fake_claim(runtime, frame, vision, state, **kwargs):
            seen_calls.append(
                (state.mode, state.normalized_periodic_interval_minutes, kwargs.get("account_key"))
            )
            if len(seen_calls) == 2:
                return HudFootprintsClaimResult(
                    triggered=True, claimed_perm=1, claimed_daily=0, returned_to_hud=True, reason="claimed"
                )
            return HudFootprintsClaimResult(triggered=False, reason="not_due")

        orig_make_stats = _FakeStatsTracker

        class _AcctStatsTracker(orig_make_stats):
            account_key = "CN:777777"

        pitch_calls: list[dict] = []
        with (
            patch.object(cf_mod, "CollectionAssistVision", return_value=SimpleNamespace(ready=True, badge_template=None)),
            patch.object(cf_mod, "is_scheduled_footprints_claim_due", side_effect=_fake_due),
            patch.object(cf_mod, "maybe_claim_hud_footprints", side_effect=_fake_claim),
            patch.object(sys.modules[__name__], "_FakeStatsTracker", _AcctStatsTracker),
        ):
            result, runtime, _adapter, stats = self._run_coastal(
                {
                    "max_catches": 1,
                    "record_harvest": False,
                    "auto_claim_footprints": True,
                    "auto_claim_footprints_mode": "periodic",
                    "auto_claim_footprints_interval_minutes": 30,
                },
                clock=clock,
                outcomes=["caught"],
                pitch_calls=pitch_calls,
            )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 1)
        self.assertGreaterEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0], ("periodic", 30, "CN:777777"))
        self.assertEqual(seen_calls[1], ("periodic", 30, "CN:777777"))
        self.assertTrue(any("每半小时周期领足迹" in msg for msg in runtime.logs))
        self.assertGreaterEqual(len(pitch_calls), 2)


class FishingCustomStopScheobsycndMcpTests(unittest.TestCase):
    def test_no_catch_alert_is_opt_in_for_each_fishing_task(self):
        manifest = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        ponds = json.loads((ROOT / "tasks/PondRoute.json").read_text(encoding="utf-8"))
        key = "SharedFishing_NoCatchNotify"
        option = manifest["option"][key]
        self.assertTrue(option["advanced"])
        tasks = {task["name"]: task.get("option", []) for task in manifest["task"] + ponds["task"]}
        for name, interval in (
            ("fishing_coastal", "CoastalFishing_IntervalNotify"),
            ("fishing_inland_lake", "InlandLakeFishing_IntervalNotify"),
            ("six_fishing", "SixFishing_IntervalNotify"),
        ):
            self.assertEqual(tasks[name].index(key), tasks[name].index(interval) + 1)
        self.assertEqual(option["type"], "switch")
        self.assertEqual(option["default_case"], "No")
        self.assertEqual(
            {name for name, options in tasks.items() if key in options},
            {"fishing_coastal", "fishing_inland_lake", "fishing_bazaar_bridge", "six_fishing"},
        )
        for path in (ROOT / "resource/i18n").glob("*.json"):
            labels = json.loads(path.read_text(encoding="utf-8"))
            for field in ("label", "description"):
                self.assertTrue(labels[option[field].removeprefix("$")], path.name)

    def test_only_pond_and_coastal_expose_custom_stop_options(self) -> None:
        data = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        tasks = {t["name"]: t for t in data["task"]}
        self.assertIn("InlandLakeFishing_CustomStop", tasks["fishing_inland_lake"]["option"])
        self.assertIn("CoastalFishing_CustomStop", tasks["fishing_coastal"]["option"])
        self.assertNotIn("CoastalFishing_CustomStop", tasks["fishing_bazaar_bridge"]["option"])
        self.assertFalse(any("CustomStop" in opt for opt in tasks["fishing_bazaar_bridge"]["option"]))

    def test_friend_visits_are_opt_in_and_only_available_for_coastal_fishing(self) -> None:
        data = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        key = "CoastalFishing_AutoRecover"
        self.assertEqual([t["name"] for t in data["task"] if key in t.get("option", [])], ["fishing_coastal"])
        option = data["option"][key]
        self.assertEqual(option["default_case"], "No")
        self.assertEqual({
            c["name"]: c["pipeline_override"]["Obsyc_CoastalFishing"]["custom_action_param"]
            for c in option["cases"]
        }, {"Yes": {"auto_recover": True}, "No": {"auto_recover": False}})
        cases = {c["name"]: c for c in option["cases"]}
        self.assertNotIn("option", cases["No"])
        switch = data["option"][cases["Yes"]["option"][0]]
        self.assertEqual(switch["default_case"], "No")
        choices = {c["name"]: c for c in switch["cases"]}
        self.assertNotIn("option", choices["No"])
        for name, case in choices.items():
            params = case["pipeline_override"]["Obsyc_CoastalFishing"]["custom_action_param"]
            self.assertEqual(params, {"use_star_code": name == "Yes"})
        self.assertEqual(choices["Yes"]["option"], ["CoastalFishing_StarCode"])
        code = data["option"]["CoastalFishing_StarCode"]
        self.assertEqual(code["type"], "input")
        self.assertTrue(code["inputs"][0]["password"])
        self.assertEqual(code["inputs"][0]["default"], "")
        self.assertEqual(code["pipeline_override"]["Obsyc_CoastalFishing"]["custom_action_param"],
                         {"star_code": "{star_code}"})

    def test_only_coastal_exposes_the_no_catch_timeout_option(self) -> None:
        data = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        key = "CoastalFishing_NoCatchStop"
        self.assertEqual([task["name"] for task in data["task"] if key in task.get("option", [])], ["fishing_coastal"])
        option = data["option"][key]
        self.assertEqual(option["inputs"][0]["default"], "5")
        self.assertEqual(option["pipeline_override"]["Obsyc_CoastalFishing"]["custom_action_param"],
                         {"no_catch_stop_minutes": "{minutes}"})

    def test_mcp_checked_value_validates_custom_stop_limits(self) -> None:
        interface = mcp_server.load_interface()
        defn = interface["options"]["CoastalFishing_CustomStopLimits"]
        self.assertEqual(defn.get("min_filled"), 1)
        self.assertTrue(defn.get("min_filled_msg") and not str(defn["min_filled_msg"]).startswith("$"))

        # Single field filled -> valid
        val1 = mcp_server.checked_value(
            "CoastalFishing_CustomStopLimits",
            defn,
            {"target_catches": "13", "max_duration_minutes": ""},
        )
        self.assertEqual(val1, {"type": "input", "values": {"target_catches": "13", "max_duration_minutes": ""}})

        # Both fields filled -> valid
        val2 = mcp_server.checked_value(
            "CoastalFishing_CustomStopLimits",
            defn,
            {"target_catches": "20", "max_duration_minutes": "30"},
        )
        self.assertEqual(val2, {"type": "input", "values": {"target_catches": "20", "max_duration_minutes": "30"}})

        # Both empty -> rejected
        with self.assertRaises(mcp_server.ToolError):
            mcp_server.checked_value(
                "CoastalFishing_CustomStopLimits",
                defn,
                {"target_catches": "", "max_duration_minutes": ""},
            )

        # Invalid positive integer values -> rejected
        for bad in ("0", "-5", "1.5", "abc"):
            with self.assertRaises(mcp_server.ToolError):
                mcp_server.checked_value(
                    "CoastalFishing_CustomStopLimits",
                    defn,
                    {"target_catches": bad, "max_duration_minutes": "30"},
                )

        # Existing required verify input without min_filled (StartGameTimeout) must STILL reject empty string
        start_timeout_def = interface["options"]["StartGameTimeout"]
        with self.assertRaises(mcp_server.ToolError):
            mcp_server.checked_value("StartGameTimeout", start_timeout_def, {"seconds": ""})


if __name__ == "__main__":
    unittest.main()
