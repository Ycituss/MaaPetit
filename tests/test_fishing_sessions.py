"""Session lifecycle, interruption, elapsed time and game-day boundaries."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pytest

from obsyc.agent import fish_rarity as fr_mod
from obsyc.agent import fishing_stats as fs_mod
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent import task_control as tc_mod
from obsyc.agent.stats_sessions import reconcile_running_sessions


class FishingStatsLedgerTests(unittest.TestCase):
    def test_tracker_persists_host_run_only_with_a_native_task_id(self) -> None:
        cases = [
            ('{"schema_version":1,"id":"run-a"}', 7, "run-a"),
            ('{"schema_version":1,"id":"run-b"}', 7, "run-b"),
            ('{"schema_version":1,"id":"run-a"}', None, None),
            ('{"schema_version":2,"id":"run-a"}', 7, None),
            ('malformed', 7, None),
        ]
        for plan, native_id, expected in cases:
            with self.subTest(plan=plan, native_id=native_id), tempfile.TemporaryDirectory() as directory:
                with patch.dict("os.environ", {"PI_OBSYC_RUN_PLAN": plan, "PI_OBSYC_FISHING_STATS": "1"}):
                    tracker = fs_mod.FishingSessionTracker(
                        "coastal", root=Path(directory),
                        meta={"obsyc_task_id": native_id, "obsyc_run_id": "untrusted"},
                    )
                    tracker.sync(casts=1)
                    self.assertTrue(tracker.flush(force=True))
                    tracker.sync(meta={f"diagnostic_{i}": i for i in range(24)})
                    self.assertTrue(tracker.finish(meta={
                        " obsyc_task_id ": 99,
                        "obsyc_run_id": "foreign-run",
                    }))
                ledger = json.loads(fs_mod.stats_path(Path(directory), "default").read_text(encoding="utf-8"))
                [entry] = ledger["days"][tracker.day_key]["sessions"]
                self.assertEqual(entry.get("meta", {}).get("obsyc_run_id"), expected)
                self.assertEqual(entry.get("meta", {}).get("obsyc_task_id"), native_id)

    def test_live_upsert_and_totals_recomputation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker(
                "coastal",
                record_harvest=True,
                meta={"target_quality": "gold_priority"},
                root=root,
                min_flush_interval_s=0.0,
            )
            tracker.record_catch("红衫鱼", is_gold=False, casts=1, red_pauses=0)
            tracker.record_catch("沙丁鱼", is_gold=True, is_new=True, casts=2, red_pauses=2)
            tracker.record_catch(None, is_gold=False, casts=3, red_pauses=1)
            tracker.finish(
                status="completed",
                casts=4,
                eats=1,
                escaped=1,
                timeouts=0,
                meta={"turnarounds": 2},
            )

            path = fs_mod.stats_path(root)
            self.assertTrue(path.is_file())
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(len(doc["days"]), 1)

            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(len(day_doc["sessions"]), 1)
            session = day_doc["sessions"][0]
            self.assertEqual(session["status"], "completed")
            self.assertEqual(session["casts"], 4)
            self.assertEqual(session["catches"], 3)
            self.assertEqual(session["gold_catches"], 1)
            self.assertEqual(session["new_catches"], 1)
            self.assertEqual(session["unidentified_catches"], 1)
            self.assertEqual(session["fish"], {"红衫鱼": 1, "沙丁鱼": 1})

            totals = doc["totals"]
            self.assertEqual(totals["total_catches"], 3)
            self.assertEqual(totals["total_gold_catches"], 1)
            self.assertEqual(totals["total_unidentified_catches"], 1)
            self.assertEqual(totals["fish"]["红衫鱼"]["count"], 1)
            self.assertEqual(totals["by_mode"]["coastal"]["catches"], 3)

    def test_confirmed_catch_limit_is_stored_separately_from_the_local_label(self) -> None:
        from obsyc.agent.fishing_stop import FishingStopController, FishingStopPolicy

        policy = FishingStopPolicy("coastal", custom_enabled=True, target_catches=3)
        reason = FishingStopController(policy, now_fn=lambda: 0).catch_reason(3)
        assert reason is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker("coastal", root=root)
            tracker.finish(status="completed", casts=4, catches=3, stop_reason=reason)
            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            session = next(iter(doc["days"].values()))["sessions"][0]
            self.assertEqual(session["reason_code"], "catch_limit")
            self.assertEqual(session["reason_value"], 3)
            self.assertEqual(session["stop_reason"], "已钓够 3 条")

    def test_only_a_confirmed_duration_limit_produces_a_numeric_reason(self) -> None:
        from obsyc.agent.fishing_stop import FishingStopController, FishingStopPolicy

        clock = [0.0]
        policy = FishingStopPolicy("inland_lake", custom_enabled=True, max_duration_minutes=2)
        control = FishingStopController(policy, now_fn=lambda: clock[0])
        control.start()
        pending = control.duration_reason_label()
        clock[0] = 120.0
        reached = control.check(0)
        assert reached is not None
        for reason, status, code in [
            (pending, "completed", "unknown"),
            (reached, "completed", "time_limit"),
            (reached, "interrupted", "unknown"),
            ("已钓够 12 条", "completed", "unknown"),
            ("手动停止", "stopped", "manual"),
            ("体力耗尽", "completed", "stamina"),
            ("快捷栏已无食物", "completed", "food_depleted"),
            ("快捷栏未配置食物", "completed", "food_unassigned"),
            ("快捷栏已无食物", "interrupted", "unknown"),
            ("快捷栏未配置食物：本地诊断", "completed", "unknown"),
            ("联机生机值已耗尽", "completed", "coop_energy"),
            ("private local diagnostic", "failed", "unknown"),
        ]:
            with self.subTest(reason=reason, status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tracker = fs_mod.FishingSessionTracker("inland_lake", root=root)
                tracker.finish(status=status, casts=2, catches=1, stop_reason=reason)
                doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
                session = next(iter(doc["days"].values()))["sessions"][0]
                self.assertEqual(session["reason_code"], code)
                self.assertEqual(session.get("reason_value"), 2 if code == "time_limit" else None)
                self.assertEqual(session["stop_reason"], str(reason))

    def test_empty_session_is_not_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker("assist", root=root)
            self.assertFalse(tracker.finish(status="completed", casts=0, catches=0))
            self.assertFalse(fs_mod.stats_path(root).exists())

    def test_purple_and_gold_fish_rarity_tracking_and_summary(self) -> None:
        from collections import Counter

        # Known species & OCR aliases resolve cleanly; ordinary species ignore false glare hints.
        self.assertEqual(fr_mod.resolve_fish_rarity("青衣鱼"), "gold")
        self.assertEqual(fr_mod.resolve_fish_rarity("月亮鱼"), "gold")
        self.assertEqual(fr_mod.resolve_fish_rarity("东星斑"), "purple")
        self.assertEqual(fr_mod.resolve_fish_rarity("赤紅"), "purple")
        self.assertEqual(fr_mod.resolve_fish_rarity("虎河豚"), "purple")
        self.assertIsNone(fr_mod.resolve_fish_rarity("沙丁鱼", observed_rarity="gold"))
        self.assertIsNone(fr_mod.resolve_fish_rarity("鮭鱼", observed_rarity="purple"))
        # Unknown future species honor runtime toast-badge rarity.
        self.assertEqual(fr_mod.resolve_fish_rarity("星海幻鲸", observed_rarity="gold"), "gold")
        self.assertEqual(fr_mod.resolve_fish_rarity("星海紫鳐", observed_rarity="purple"), "purple")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker(
                "coastal",
                record_harvest=True,
                root=root,
                min_flush_interval_s=0.0,
            )
            tracker.record_catch("沙丁鱼", rarity="normal", casts=1)
            tracker.record_catch("东星斑", rarity="purple", casts=2)
            tracker.record_catch("赤紅", casts=3)
            tracker.record_catch("青衣鱼", is_gold=True, rarity="gold", casts=4)
            tracker.record_catch("星海幻鲸", rarity="gold", casts=5)
            tracker.record_catch(None, rarity="purple", casts=6)
            tracker.finish(status="completed", casts=6)

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = next(iter(doc["days"].values()))
            session = day_doc["sessions"][0]
            self.assertEqual(session["purple_catches"], 3)
            self.assertEqual(session["gold_rarity_catches"], 2)
            self.assertEqual(
                session["fish_rarity"],
                {"东星斑": "purple", "赤紅": "purple", "青衣鱼": "gold", "星海幻鲸": "gold"},
            )
            self.assertEqual(day_doc["summary"]["purple_catches"], 3)
            self.assertEqual(day_doc["summary"]["gold_rarity_catches"], 2)
            self.assertEqual(doc["totals"]["total_purple_catches"], 3)
            self.assertEqual(doc["totals"]["total_gold_rarity_catches"], 2)
            self.assertEqual(doc["totals"]["fish"]["青衣鱼"]["rarity"], "gold")
            self.assertEqual(doc["totals"]["fish"]["东星斑"]["rarity"], "purple")
            self.assertEqual(doc["totals"]["fish"]["星海幻鲸"]["rarity"], "gold")
            self.assertNotIn("rarity", doc["totals"]["fish"]["沙丁鱼"])

            summary = fv_mod.format_harvest_summary(
                Counter({"沙丁鱼": 5, "东星斑": 2, "青衣鱼": 1, "星海幻鲸": 1}),
                total_catches=9,
                fish_rarity=tracker.fish_rarity,
            )
            self.assertIn("青衣鱼[金] ×1", summary)
            self.assertIn("星海幻鲸[金] ×1", summary)
            self.assertIn("东星斑[紫] ×2", summary)
            self.assertIn("沙丁鱼 ×5", summary)
            self.assertLess(summary.index("青衣鱼[金]"), summary.index("东星斑[紫]"))
            self.assertLess(summary.index("东星斑[紫]"), summary.index("沙丁鱼"))

    def test_python_and_typescript_fish_rarity_catalogs_stay_in_sync(self) -> None:
        import re

        ts_path = Path(__file__).resolve().parents[1] / "client" / "src" / "utils" / "fishRarity.ts"
        ts_src = ts_path.read_text(encoding="utf-8")

        def _extract_set(const_name: str) -> set[str]:
            match = re.search(rf"const {const_name} = new Set<string>\(\[(.*?)\]\);", ts_src, re.S)
            self.assertIsNotNone(match, f"Missing {const_name} in fishRarity.ts")
            assert match is not None
            return set(re.findall(r"'([^']+)'", match.group(1)))

        self.assertEqual(_extract_set("GOLD_FISH_NAMES"), set(fr_mod.GOLD_FISH_NAMES))
        self.assertEqual(_extract_set("PURPLE_FISH_NAMES"), set(fr_mod.PURPLE_FISH_NAMES))
        self.assertEqual(_extract_set("NORMAL_FISH_NAMES"), set(fr_mod.NORMAL_FISH_NAMES))
        self.assertFalse(fr_mod.GOLD_FISH_NAMES & fr_mod.PURPLE_FISH_NAMES)
        self.assertFalse(fr_mod.GOLD_FISH_NAMES & fr_mod.NORMAL_FISH_NAMES)
        self.assertFalse(fr_mod.PURPLE_FISH_NAMES & fr_mod.NORMAL_FISH_NAMES)
        self.assertGreaterEqual(len(fr_mod.ALL_KNOWN_FISH_NAMES), 184)

    def test_radiant_catch_tracking_and_totals_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker(
                "spot",
                record_harvest=True,
                root=root,
                min_flush_interval_s=0.0,
            )
            tracker.record_catch("青鱼", is_new=True, is_radiant=True, casts=1)
            tracker.record_catch("青鱼", casts=2)
            tracker.record_catch("东星斑", is_gold=True, is_radiant=True, casts=3)
            tracker.record_catch(None, is_radiant=True, casts=4)
            tracker.finish(status="completed", casts=4)

            # Second session via coastal sync + note_catch_radiant.
            tracker2 = fs_mod.FishingSessionTracker(
                "coastal",
                record_harvest=True,
                root=root,
                min_flush_interval_s=0.0,
            )
            tracker2.note_catch_radiant("青鱼")
            tracker2.finish(status="completed", casts=2, catches=1, fish={"青鱼": 1})

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(day_doc["summary"]["radiant_catches"], 4)
            self.assertEqual(day_doc["radiant_fish"], {"青鱼": 2, "东星斑": 1})
            self.assertEqual(doc["totals"]["total_radiant_catches"], 4)
            self.assertEqual(doc["totals"]["fish"]["青鱼"]["count"], 3)
            self.assertEqual(doc["totals"]["fish"]["青鱼"]["radiant_count"], 2)
            self.assertEqual(doc["totals"]["fish"]["东星斑"]["radiant_count"], 1)
            self.assertEqual(doc["totals"]["by_mode"]["spot"]["radiant_catches"], 3)
            self.assertEqual(doc["totals"]["by_mode"]["coastal"]["radiant_catches"], 1)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.on_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep()


class _FakeWindow:
    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock
        self.foreground = False
        self.minimized = False
        self.closed_at: float | None = None

    def IsWindow(self, hwnd) -> bool:  # noqa: N802 - mirrors the Win32 name
        return self.closed_at is None or self.clock.now < self.closed_at


class _FakeTasker:
    def __init__(self) -> None:
        self.stopping = False
        self.post_stop_calls = 0

    def post_stop(self) -> None:
        self.post_stop_calls += 1


class _FakeContext:
    def __init__(self) -> None:
        self.tasker = _FakeTasker()

    def run_task(self, *args, **kwargs) -> None:
        pass

    def get_node_data(self, name: str) -> dict:
        return {}


class _FakeAdapter:
    capture_requires_foreground = False

    def __init__(self, window: _FakeWindow, context: _FakeContext) -> None:
        self.user32 = window
        self.context = context
        self.hwnd = 1
        self.controller = None

    def foreground(self) -> bool:
        return self.user32.foreground

    def minimized(self) -> bool:
        return self.user32.minimized

    def window_alive(self) -> bool:
        return self.user32.IsWindow(self.hwnd)

    def foreground_window_info(self) -> dict[str, object]:
        return {}

    def stopped(self) -> bool:
        return self.context.tasker.stopping


class ForegroundSessionClockTests(unittest.TestCase):
    @contextmanager
    def _fake_time(self, clock: _FakeClock):
        with patch.object(tc_mod.wall_time, "monotonic", clock.monotonic), \
                patch.object(tc_mod.wall_time, "sleep", clock.sleep):
            yield

    def _session(self):
        context = _FakeContext()
        session = tc_mod.ForegroundSession(context)
        session.mark_started()
        return context, session

    def test_foreground_pause_is_excluded_from_active_seconds(self) -> None:
        clock = _FakeClock()
        context, session = self._session()
        window = _FakeWindow(clock)
        adapter = _FakeAdapter(window, context)
        clock.now = 10.0
        window.foreground = False
        clock.on_sleep = lambda: setattr(window, "foreground", clock.now >= 70)

        with self._fake_time(clock):
            wall_start = clock.now
            session.wait(adapter)
            paused = session.paused_seconds
            clock.now = 80.0
            active = session.active_seconds()

        self.assertFalse(session.waiting)
        self.assertAlmostEqual(paused, 60.2, delta=0.5)
        self.assertAlmostEqual(clock.now-wall_start, 70.0, delta=0.5)
        self.assertAlmostEqual(active, 20.0, delta=0.5)

    def test_live_snapshot_during_pause_is_continuous(self) -> None:
        clock = _FakeClock()
        _, session = self._session()
        clock.now = 10.0
        with self._fake_time(clock):
            self.assertIsNotNone(session.begin_pause())
            self.assertIsNone(session.begin_pause())
            clock.now = 70.0
            self.assertEqual(session.active_seconds(), 10.0)
            self.assertTrue(session.waiting)
            session.end_pause()
            self.assertAlmostEqual(session.paused_seconds, 60.0)
            self.assertEqual(session.active_seconds(), 10.0)
            self.assertFalse(session.waiting)
            clock.now = 80.0
            self.assertEqual(session.active_seconds(), 20.0)

    def test_multiple_pauses_accumulate_once_each(self) -> None:
        clock = _FakeClock()
        _, session = self._session()
        with self._fake_time(clock):
            clock.now = 5.0
            session.begin_pause()
            clock.now = 15.0
            session.end_pause()
            clock.now = 25.0
            session.begin_pause()
            clock.now = 35.0
            session.end_pause()
            self.assertAlmostEqual(session.paused_seconds, 20.0)
            clock.now = 40.0
            self.assertEqual(session.active_seconds(), 20.0)

    def test_stop_during_pause_settles_interval(self) -> None:
        clock = _FakeClock()
        context, session = self._session()
        window = _FakeWindow(clock)
        window.foreground = False
        adapter = _FakeAdapter(window, context)
        clock.on_sleep = lambda: setattr(context.tasker, "stopping", clock.now >= 5)

        with self._fake_time(clock):
            with self.assertRaises(tc_mod.TaskStopped):
                session.wait(adapter)
            self.assertAlmostEqual(session.active_seconds(), clock.now-session.paused_seconds)

        self.assertFalse(session.waiting)
        self.assertGreaterEqual(session.paused_seconds, 5.0)

    def test_window_close_during_pause_settles_and_stops_queue(self) -> None:
        clock = _FakeClock()
        context, session = self._session()
        window = _FakeWindow(clock)
        window.foreground = False
        window.closed_at = 5.0
        adapter = _FakeAdapter(window, context)

        with self._fake_time(clock), self.assertRaises(tc_mod.GameWindowClosed):
            session.wait(adapter)

        self.assertFalse(session.waiting)
        self.assertGreaterEqual(session.paused_seconds, 5.0)
        self.assertEqual(context.tasker.post_stop_calls, 1)

    def test_background_minimized_waits_pause_but_focus_loss_does_not(self) -> None:
        clock = _FakeClock()
        context, session = self._session()
        window = _FakeWindow(clock)
        window.minimized = True
        adapter = _FakeAdapter(window, context)
        clock.on_sleep = lambda: setattr(window, "minimized", clock.now < 30)

        with self._fake_time(clock):
            session.wait(adapter, allow_background=True)
            paused = session.paused_seconds
            window.minimized = False
            window.foreground = False
            session.wait(adapter, allow_background=True)

        self.assertAlmostEqual(paused, 30.08, delta=0.3)
        self.assertAlmostEqual(session.paused_seconds, paused)
        self.assertFalse(session.waiting)

    def test_active_clock_falls_back_without_session(self) -> None:
        with patch.object(tc_mod, "active_session", return_value=None):
            self.assertIs(tc_mod.active_clock(), tc_mod.wall_time.monotonic)
        session = tc_mod.ForegroundSession(_FakeContext())
        with patch.object(tc_mod, "active_session", return_value=session):
            self.assertIs(tc_mod.active_clock().__self__, session)


class FishingStatsPauseClockTests(unittest.TestCase):
    def test_duration_uses_injected_clock_baseline(self) -> None:
        clock = _FakeClock()
        clock.now = 100.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker(
                "spot", root=root, min_flush_interval_s=0.0, clock=clock.monotonic,
            )
            clock.now = 130.0
            tracker.record_catch("红衫鱼", casts=1)
            session = next(iter(json.loads(
                fs_mod.stats_path(root).read_text(encoding="utf-8"))["days"].values()
            ))["sessions"][0]
            self.assertEqual(session["duration_secs"], 30)

            clock.now = 145.0
            self.assertTrue(tracker.finish(status="completed", casts=1, catches=1))
            session = next(iter(json.loads(
                fs_mod.stats_path(root).read_text(encoding="utf-8"))["days"].values()
            ))["sessions"][0]
            self.assertEqual(session["duration_secs"], 45)

    def test_live_flush_and_finish_exclude_pause(self) -> None:
        clock = _FakeClock()
        _, session = ForegroundSessionClockTests()._session()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(tc_mod.wall_time, "monotonic", clock.monotonic):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal", root=root, min_flush_interval_s=0.0,
                    clock=session.active_seconds,
                )
                clock.now = 10.0
                tracker.record_catch("沙丁鱼", casts=1)
                session.begin_pause()
                clock.now = 70.0
                tracker.flush(force=True)
                mid_doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
                mid_session = next(iter(mid_doc["days"].values()))["sessions"][0]
                self.assertEqual(mid_session["duration_secs"], 10)
                session.end_pause()
                clock.now = 80.0
                self.assertTrue(tracker.finish(status="completed", casts=1, catches=1))
                self.assertFalse(tracker.finish(status="completed"))

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(len(day_doc["sessions"]), 1)
            self.assertEqual(day_doc["sessions"][0]["duration_secs"], 20)

    def test_hourly_buckets_and_last_catch_aggregation(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 100.0
        current_dt = [datetime(2026, 12, 10, 10, 50, 0, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal", root=root, min_flush_interval_s=0.0, clock=clock.monotonic,
                )
                # 10 minutes active in 10:00 hour -> 10:50..11:00, plus 5 minutes in 11:00 -> 11:05
                clock.now = 700.0
                current_dt[0] = datetime(2026, 12, 10, 11, 0, 0, tzinfo=tz)
                tracker.record_catch("黄脚立", casts=10)

                clock.now = 1000.0
                current_dt[0] = datetime(2026, 12, 10, 11, 5, 0, tzinfo=tz)
                tracker.note_last_catch("彩虹仙女龙鱼", rarity="gold", is_radiant=True, cast_no=11)
                tracker.sync(casts=11, catches=2, fish={"黄脚立": 1, "彩虹仙女龙鱼": 1})
                tracker.flush(force=True)

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = doc["days"]["2026-12-10"]
            self.assertEqual(day_doc["hourly"]["10"]["active_secs"], 600)
            self.assertEqual(day_doc["hourly"]["11"]["catches"], 2)
            self.assertEqual(day_doc["hourly"]["11"]["active_secs"], 300)
            self.assertEqual(day_doc["last_catch"]["name"], "彩虹仙女龙鱼")
            self.assertEqual(day_doc["last_catch"]["rarity"], "gold")
            self.assertTrue(day_doc["last_catch"]["radiant"])
            self.assertEqual(day_doc["last_catch"]["cast_no"], 11)


@pytest.mark.parametrize(
    ("previous_day", "previous_mode", "status"),
    [
        pytest.param("2026-04-17", "coastal", "running", id="same-day"),
        pytest.param("2026-04-16", "spot", "running", id="cross-day"),
        pytest.param("2026-04-17", "coastal", "completed", id="already-completed"),
    ],
)
def test_new_session_interrupts_stale_run(tmp_path, previous_day, previous_mode, status) -> None:
    path = fs_mod.stats_path(tmp_path)
    fs_mod.upsert_fishing_session(
        session_id="crash-1",
        mode=previous_mode,
        started_at=f"{previous_day}T10:00:00+08:00",
        day_key=previous_day,
        casts=12,
        catches=10,
        duration_secs=300,
        status="running",
        fish={"沙丁鱼": 10},
        root=tmp_path,
    )
    before = json.loads(path.read_text(encoding="utf-8"))
    last_update = before["days"][previous_day]["sessions"][0]["updated_at"]
    assert last_update
    ended_at = "2026-04-17T12:30:00+08:00" if status == "completed" else None
    fs_mod.upsert_fishing_session(
        session_id="new-2",
        mode="coastal",
        started_at="2026-04-17T12:00:00+08:00",
        ended_at=ended_at,
        day_key="2026-04-17",
        casts=5,
        catches=5,
        duration_secs=1800 if ended_at else 120,
        status=status,
        fish={"红衫鱼": 5},
        root=tmp_path,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    old = doc["days"][previous_day]["sessions"][0]
    new = doc["days"]["2026-04-17"]["sessions"][-1]
    assert old["session_id"] == "crash-1"
    assert old["status"] == "interrupted"
    assert old["ended_at"] == last_update
    assert new["session_id"] == "new-2"
    assert new["status"] == status
    assert new["ended_at"] == ended_at
    assert sum(len(day["sessions"]) for day in doc["days"].values()) == 2
    assert doc["totals"]["total_sessions"] == 2
    assert doc["totals"]["completed_sessions"] == int(status == "completed")


class StaleRunningSessionReconciliationTests(unittest.TestCase):
    def test_new_host_session_interrupts_stale_unowned_assist(self) -> None:
        stale = {"mode": "assist", "status": "running", "started_at": "2026-12-16T09:00:00+08:00"}
        hosted = {
            "session_id": "hosted", "mode": "coastal", "status": "running",
            "started_at": "2026-12-16T10:00:00+08:00", "meta": {"obsyc_run_id": "run-a"},
        }
        days = {"2026-12-16": {"sessions": [stale, hosted]}}
        self.assertEqual(
            reconcile_running_sessions(days, active_session_key=("2026-12-16", "hosted")),
            {"2026-12-16"},
        )
        self.assertEqual(stale["status"], "interrupted")
        self.assertEqual(stale["ended_at"], stale["started_at"])
        self.assertEqual(hosted["status"], "running")

    def test_concurrent_run_flushes_keep_both_sessions_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for run in ("run-a", "run-b"):
                plan = json.dumps({"schema_version": 1, "id": run})
                with patch.dict("os.environ", {"PI_OBSYC_RUN_PLAN": plan, "PI_OBSYC_FISHING_STATS": "1"}):
                    tracker = fs_mod.FishingSessionTracker("coastal", root=root, meta={"obsyc_task_id": 7})
                    tracker.sync(casts=1)
                    self.assertTrue(tracker.flush(force=True))
            ledger = json.loads(fs_mod.stats_path(root, "default").read_text(encoding="utf-8"))
            entries = [entry for day in ledger["days"].values() for entry in day["sessions"]]
            self.assertEqual({entry["meta"]["obsyc_run_id"]: entry["status"] for entry in entries}, {
                "run-a": "running",
                "run-b": "running",
            })

    def test_repeated_flushes_keep_single_active_session_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker(
                "coastal",
                record_harvest=True,
                root=root,
                min_flush_interval_s=0.0,
            )
            tracker.record_catch("沙丁鱼", casts=1)
            tracker.flush(force=True)
            tracker.record_catch("红衫鱼", casts=2)
            tracker.flush(force=True)

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(len(day_doc["sessions"]), 1)
            self.assertEqual(day_doc["sessions"][0]["status"], "running")
            self.assertIsNone(day_doc["sessions"][0]["ended_at"])

    def test_legacy_migration_reconciles_stale_running_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fs_mod.upsert_fishing_session(
                session_id="legacy-crash",
                mode="spot",
                started_at="2026-04-15T20:00:00+08:00",
                day_key="2026-04-15",
                casts=10,
                catches=9,
                duration_secs=300,
                status="running",
                root=root,
                account_key="default",
            )
            # Newer UID session triggers legacy merge.
            fs_mod.upsert_fishing_session(
                session_id="uid-completed",
                mode="coastal",
                started_at="2026-04-16T09:00:00+08:00",
                ended_at="2026-04-16T09:30:00+08:00",
                day_key="2026-04-16",
                casts=20,
                catches=19,
                duration_secs=1800,
                status="completed",
                root=root,
                account_key="CN:100000001",
            )

            doc = json.loads(fs_mod.stats_path(root, "CN:100000001").read_text(encoding="utf-8"))
            self.assertEqual(doc["days"]["2026-04-15"]["sessions"][0]["status"], "interrupted")
            self.assertIsNotNone(doc["days"]["2026-04-15"]["sessions"][0]["ended_at"])
            self.assertEqual(doc["days"]["2026-04-16"]["sessions"][0]["status"], "completed")


class FishingStatsGameDayRolloverTests(unittest.TestCase):
    def test_record_catch_crossing_0600_keeps_one_fish_on_one_game_day(self) -> None:
        from datetime import datetime, timedelta, timezone

        reset = datetime(2026, 12, 15, 6, tzinfo=timezone(timedelta(hours=8)))
        before = reset - timedelta(microseconds=1)
        after = reset + timedelta(microseconds=9)
        for radiant in (False, True):
            with self.subTest(radiant=radiant), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                start = reset - timedelta(seconds=2)
                with patch.object(fs_mod.FishingSessionTracker, "_now_dt", return_value=start):
                    tracker = fs_mod.FishingSessionTracker("inland_lake", root=root)
                # Only the first read during this catch is before the reset.
                times = iter([before])
                with patch.object(tracker, "_now_dt", side_effect=lambda: next(times, after)):
                    tracker.record_catch("测试鱼", rarity="gold", is_radiant=radiant, casts=1)
                    tracker.record_catch("沙丁鱼", casts=2)
                    tracker.finish()

                doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
                old, new = doc["days"]["2026-12-14"], doc["days"]["2026-12-15"]
                for day, hour in ((old, "05"), (new, "06")):
                    self.assertEqual(day["summary"]["catches"], 1)
                    self.assertEqual(day["summary"]["casts"], 1)
                    self.assertEqual(day["hourly"][hour]["catches"], 1)
                self.assertEqual(old["fish"], {"测试鱼": 1})
                self.assertEqual(old["fish_rarity"], {"测试鱼": "gold"})
                self.assertEqual(old.get("radiant_fish", {}), {"测试鱼": 1} if radiant else {})
                self.assertEqual(old["summary"]["gold_rarity_catches"], 1)
                self.assertEqual(old["summary"]["radiant_catches"], int(radiant))
                self.assertEqual(old["last_catch"]["time"], before.isoformat(timespec="seconds"))
                self.assertEqual(old["last_catch"]["name"], "测试鱼")
                self.assertEqual(new["fish"], {"沙丁鱼": 1})
                self.assertEqual(new["summary"]["gold_rarity_catches"], 0)
                self.assertEqual(new["summary"]["radiant_catches"], 0)
                self.assertEqual(new["last_catch"]["cast_no"], 1)

    def test_a_failed_cross_day_close_keeps_the_old_slice_until_it_is_written(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        # 05:59:40 on game day 2026-12-14 (06:00 reset).
        current_dt = [datetime(2026, 12, 15, 5, 59, 40, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal",
                    root=root,
                    min_flush_interval_s=0.0,
                    clock=clock.monotonic,
                    account_key="CN:123456789",
                )
                tracker.sync(casts=10, catches=8, fish={"沙丁鱼": 8})
                self.assertTrue(tracker.flush(force=True))
                old_day, old_session = tracker.day_key, tracker.session_id

                # Cross 06:00 while the disk write fails twice in a row.
                clock.now = 30.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 10, tzinfo=tz)
                with patch.object(fs_mod, "try_upsert_fishing_session", return_value=False):
                    self.assertFalse(tracker.flush(force=True))
                    self.assertFalse(tracker.flush(force=True))

                self.assertEqual(tracker.day_key, old_day)
                self.assertEqual(tracker.session_id, old_session)
                doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
                self.assertNotIn("06", doc["days"][old_day].get("hourly", {}))
                self.assertEqual(doc["days"][old_day]["sessions"][0]["status"], "running")

                # The next flush writes the old day first without double-counting pre-06:00 seconds,
                # and only then rotates to the new game day.
                tracker.flush(force=True)
                self.assertNotEqual(tracker.day_key, old_day)
                doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
                self.assertEqual(doc["days"][old_day]["sessions"][0]["status"], "completed")
                self.assertEqual(doc["days"][old_day]["sessions"][0]["stop_reason"], "跨日切换")
                self.assertEqual(doc["days"][old_day]["sessions"][0]["duration_secs"], 20)
                self.assertEqual(doc["days"][old_day]["hourly"]["05"]["active_secs"], 20)
                self.assertNotIn("06", doc["days"][old_day].get("hourly", {}))

    def test_failed_cross_day_close_blocks_finish_and_hourly_leak(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        current_dt = [datetime(2026, 12, 15, 5, 59, 40, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal",
                    root=root,
                    min_flush_interval_s=0.0,
                    clock=clock.monotonic,
                    account_key="CN:123456789",
                )
                tracker.sync(casts=10, catches=8, fish={"沙丁鱼": 8})
                self.assertTrue(tracker.flush(force=True))
                old_day = tracker.day_key

                clock.now = 30.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 10, tzinfo=tz)
                with patch.object(fs_mod, "try_upsert_fishing_session", return_value=False):
                    tracker.note_last_catch("金枪鱼", rarity="gold")
                    self.assertEqual(tracker._hourly_active_secs, {})
                    self.assertFalse(
                        tracker.finish(
                            status="completed",
                            casts=11,
                            catches=9,
                            fish={"沙丁鱼": 8, "金枪鱼": 1},
                        )
                    )

                doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
                self.assertEqual(doc["days"][old_day]["summary"]["catches"], 8)
                self.assertNotIn("06", doc["days"][old_day].get("hourly", {}))

    def test_coastal_sync_rolls_over_at_0600_without_duplicating_catches(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        # 2026-12-15 00:54+08:00 belongs to game day 2026-12-14 (06:00 reset).
        current_dt = [datetime(2026, 12, 15, 0, 54, 0, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal",
                    root=root,
                    min_flush_interval_s=0.0,
                    clock=clock.monotonic,
                    account_key="CN:123456789",
                )
                self.assertEqual(tracker.day_key, "2026-12-14")

                # Pre-06:00 progress: 468 catches (500 casts) by 05:59:40.
                clock.now = 18340.0
                current_dt[0] = datetime(2026, 12, 15, 5, 59, 40, tzinfo=tz)
                tracker.note_catch_rarity("星海幻鲸", "gold")
                tracker.note_last_catch("星海幻鲸", rarity="gold", is_radiant=False, cast_no=500)
                tracker.sync(
                    casts=500,
                    catches=468,
                    gold_catches=12,
                    eats=5,
                    escaped=20,
                    timeouts=12,
                    fish={"沙丁鱼": 467, "星海幻鲸": 1},
                )
                self.assertTrue(tracker.flush(force=True))

                # Cross 06:00 boundary at 06:00:10 (20s in 05:xx of 12-14, 10s in 06:xx of 12-15).
                clock.now = 18370.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 10, tzinfo=tz)
                tracker.note_catch_rarity("彩虹仙女龙鱼", "gold")
                tracker.note_catch_radiant("彩虹仙女龙鱼")
                tracker.note_new_catch()
                tracker.note_last_catch("彩虹仙女龙鱼", rarity="gold", is_radiant=True, cast_no=501)
                tracker.sync(
                    casts=501,
                    catches=469,
                    gold_catches=13,
                    eats=5,
                    escaped=20,
                    timeouts=12,
                    fish={"沙丁鱼": 467, "星海幻鲸": 1, "彩虹仙女龙鱼": 1},
                )
                self.assertTrue(tracker.flush(force=True))

                # Live ledger immediately shows 2026-12-15 as running so overlay updates.
                mid_doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
                self.assertEqual(mid_doc["days"]["2026-12-14"]["summary"]["catches"], 468)
                self.assertEqual(mid_doc["days"]["2026-12-14"]["sessions"][0]["status"], "completed")
                self.assertEqual(mid_doc["days"]["2026-12-14"]["sessions"][0]["stop_reason"], "跨日切换")
                self.assertEqual(mid_doc["days"]["2026-12-14"]["sessions"][0]["ended_at"], "2026-12-15T06:00:00+08:00")
                self.assertNotIn("06", mid_doc["days"]["2026-12-14"].get("hourly", {}))
                self.assertEqual(mid_doc["days"]["2026-12-15"]["summary"]["catches"], 1)
                self.assertEqual(mid_doc["days"]["2026-12-15"]["sessions"][0]["status"], "running")
                self.assertEqual(mid_doc["days"]["2026-12-15"]["sessions"][0]["started_at"], "2026-12-15T06:00:00+08:00")
                self.assertEqual(mid_doc["days"]["2026-12-15"]["last_catch"]["cast_no"], 1)
                self.assertEqual(mid_doc["days"]["2026-12-15"]["hourly"]["06"]["active_secs"], 10)
                self.assertEqual(mid_doc["days"]["2026-12-15"]["hourly"]["06"]["catches"], 1)

                # Continue until 10:26 (total 883 catches -> 415 on 2026-12-15) and finish.
                clock.now = 34320.0
                current_dt[0] = datetime(2026, 12, 15, 10, 26, 0, tzinfo=tz)
                tracker.finish(
                    status="completed",
                    casts=950,
                    catches=883,
                    gold_catches=25,
                    eats=9,
                    escaped=35,
                    timeouts=22,
                    fish={"沙丁鱼": 881, "星海幻鲸": 1, "彩虹仙女龙鱼": 1},
                )

            doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
            day14 = doc["days"]["2026-12-14"]
            day15 = doc["days"]["2026-12-15"]
            self.assertEqual(day14["summary"]["catches"], 468)
            self.assertEqual(day14["summary"]["casts"], 500)
            self.assertEqual(day14["fish"], {"沙丁鱼": 467, "星海幻鲸": 1})
            self.assertEqual(day14["sessions"][0]["duration_secs"], 18360)

            self.assertEqual(day15["summary"]["catches"], 415)
            self.assertEqual(day15["summary"]["casts"], 450)
            self.assertEqual(day15["summary"]["gold_catches"], 13)
            self.assertEqual(day15["summary"]["radiant_catches"], 1)
            self.assertEqual(day15["summary"]["new_catches"], 1)
            self.assertEqual(day15["fish"], {"沙丁鱼": 414, "彩虹仙女龙鱼": 1})
            self.assertNotIn("星海幻鲸", day15.get("fish_rarity", {}))
            self.assertEqual(day15["sessions"][0]["duration_secs"], 15960)

            # Whole-task rarity hints stay intact for final summary logging.
            self.assertEqual(tracker.fish_rarity.get("星海幻鲸"), "gold")
            self.assertEqual(tracker.fish_rarity.get("彩虹仙女龙鱼"), "gold")

            # Lifetime totals conserve every fish and cast with zero duplication.
            self.assertEqual(doc["totals"]["total_catches"], 883)
            self.assertEqual(doc["totals"]["total_casts"], 950)
            self.assertEqual(doc["totals"]["active_days"], 2)

    def test_inland_lake_record_catch_and_finish_across_two_game_days(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        current_dt = [datetime(2026, 12, 15, 5, 50, 0, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "inland_lake", root=root, min_flush_interval_s=0.0, clock=clock.monotonic,
                )
                # Day 1 (2026-12-14): 2 catches
                clock.now = 60.0
                current_dt[0] = datetime(2026, 12, 15, 5, 51, 0, tzinfo=tz)
                tracker.record_catch("沙丁鱼", is_gold=True, casts=1)
                clock.now = 120.0
                current_dt[0] = datetime(2026, 12, 15, 5, 52, 0, tzinfo=tz)
                tracker.record_catch("黄脚立", casts=2)

                # Day 2 (2026-12-15): 2 catches of overlapping species
                clock.now = 900.0
                current_dt[0] = datetime(2026, 12, 15, 6, 5, 0, tzinfo=tz)
                tracker.record_catch("沙丁鱼", casts=3)
                clock.now = 960.0
                current_dt[0] = datetime(2026, 12, 15, 6, 6, 0, tzinfo=tz)
                tracker.record_catch("沙丁鱼", is_gold=True, casts=4)

                # Day 3 (2026-12-16): 1 catch + cumulative finish
                clock.now = 87300.0
                current_dt[0] = datetime(2026, 12, 16, 6, 5, 0, tzinfo=tz)
                tracker.record_catch("沙丁鱼", casts=5)
                tracker.finish(
                    status="completed",
                    casts=5,
                    catches=5,
                    gold_catches=2,
                    fish={"沙丁鱼": 4, "黄脚立": 1},
                )

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            self.assertEqual(doc["days"]["2026-12-14"]["fish"], {"沙丁鱼": 1, "黄脚立": 1})
            self.assertEqual(doc["days"]["2026-12-15"]["fish"], {"沙丁鱼": 2})
            self.assertEqual(doc["days"]["2026-12-16"]["fish"], {"沙丁鱼": 1})
            self.assertEqual(doc["days"]["2026-12-16"]["last_catch"]["cast_no"], 1)
            self.assertEqual(doc["totals"]["total_catches"], 5)
            self.assertEqual(doc["totals"]["total_casts"], 5)
            self.assertEqual(doc["totals"]["total_gold_catches"], 2)

    def test_finish_after_0600_without_new_activity_and_zero_cast_pre_0600_start(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        current_dt = [datetime(2026, 12, 15, 5, 55, 0, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "coastal", root=root, min_flush_interval_s=0.0, clock=clock.monotonic,
                )
                clock.now = 240.0
                current_dt[0] = datetime(2026, 12, 15, 5, 59, 0, tzinfo=tz)
                tracker.sync(casts=3, catches=2, fish={"沙丁鱼": 2})
                tracker.flush(force=True)

                # Stopped at 06:05 with no new casts/catches after 05:59:
                # must finalize 2026-12-14 at 06:00:00 and NOT create an empty 2026-12-15 session.
                clock.now = 600.0
                current_dt[0] = datetime(2026, 12, 15, 6, 5, 0, tzinfo=tz)
                tracker.finish(status="stopped", stop_reason="手动停止", casts=3, catches=2, fish={"沙丁鱼": 2})

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            self.assertEqual(list(doc["days"].keys()), ["2026-12-14"])
            session = doc["days"]["2026-12-14"]["sessions"][0]
            self.assertEqual(session["ended_at"], "2026-12-15T06:00:00+08:00")
            self.assertEqual(session["duration_secs"], 300)
            self.assertNotIn("06", doc["days"]["2026-12-14"].get("hourly", {}))

        # Starting at 05:59:50 with 0 casts and first cast at 06:00:05 creates only 2026-12-15.
        clock.now = 0.0
        current_dt[0] = datetime(2026, 12, 15, 5, 59, 50, tzinfo=tz)
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker2 = fs_mod.FishingSessionTracker(
                    "coastal", root=root2, min_flush_interval_s=0.0, clock=clock.monotonic,
                )
                clock.now = 15.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 5, tzinfo=tz)
                tracker2.record_catch("沙丁鱼", casts=1)
                tracker2.finish(status="completed", casts=1, catches=1, fish={"沙丁鱼": 1})

            doc2 = json.loads(fs_mod.stats_path(root2).read_text(encoding="utf-8"))
            self.assertEqual(list(doc2["days"].keys()), ["2026-12-15"])
            self.assertEqual(doc2["days"]["2026-12-15"]["summary"]["catches"], 1)

    def test_backward_clock_jump_and_upgrade_recent_catch_stay_consistent(self) -> None:
        from datetime import datetime, timedelta, timezone

        tz = timezone(timedelta(hours=8))
        clock = _FakeClock()
        clock.now = 0.0
        current_dt = [datetime(2026, 12, 15, 5, 59, 59, tzinfo=tz)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(fs_mod.FishingSessionTracker, "_now_dt", lambda _self: current_dt[0]):
                tracker = fs_mod.FishingSessionTracker(
                    "assist", root=root, min_flush_interval_s=0.0, clock=clock.monotonic,
                )
                clock.now = 1.0
                tracker.record_catch("蓝唐王鱼", casts=1)

                # Toast caught at 05:59:59, radiant dialogue finishes at 06:00:01 -> stays on 2026-12-14.
                clock.now = 3.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 1, tzinfo=tz)
                self.assertTrue(tracker.upgrade_recent_catch("蓝唐王鱼", is_radiant=True, is_new=True))
                self.assertEqual(tracker.day_key, "2026-12-14")

                # Next catch at 06:00:10 rolls over to 2026-12-15.
                clock.now = 12.0
                current_dt[0] = datetime(2026, 12, 15, 6, 0, 10, tzinfo=tz)
                tracker.record_catch("沙丁鱼", casts=2)
                self.assertEqual(tracker.day_key, "2026-12-15")

                # Backward NTP clock jump to 05:59:58 must NOT roll backwards to 2026-12-14.
                clock.now = 15.0
                current_dt[0] = datetime(2026, 12, 15, 5, 59, 58, tzinfo=tz)
                tracker.record_catch("黄脚立", casts=3)
                self.assertEqual(tracker.day_key, "2026-12-15")

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            self.assertEqual(doc["days"]["2026-12-14"]["summary"]["radiant_catches"], 1)
            self.assertEqual(doc["days"]["2026-12-14"]["summary"]["new_catches"], 1)
            self.assertEqual(doc["days"]["2026-12-15"]["summary"]["catches"], 2)
