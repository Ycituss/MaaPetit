"""Offline regression tests for lightweight PII-free structured JSON telemetry."""
from __future__ import annotations

from contextvars import Context
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent import coastal_samples, diagnostics, task_video
from obsyc.agent import fishing_shared as fs_mod
from obsyc.agent import telemetry as tm
from obsyc.agent.diagnostics import diagnostic_image, game_areas
from obsyc.agent.game_view import parse_game_frame
from obsyc.agent.task_control import task_session

# A picture (width, height) and the part of it the game fills (left, top, width, height).
BARS = (
    ((1280, 800), (0, 40, 1280, 720)),  # bars above and below
    ((2560, 1600), (0, 80, 2560, 1440)),
    ((1720, 720), (220, 0, 1280, 720)),  # bars at the sides
    ((3440, 1440), (440, 0, 2560, 1440)),
    ((3440, 1440), (568, 0, 2304, 1440)),
    ((1920, 1080), (96, 0, 1728, 1080)),
    ((1280, 748), (0, 28, 1280, 720)),  # the title bar of a macOS window
)


def screen(width, height, *, uid):
    """A drawn game screen with the phone open, with or without the UID in its two places.

    Distances are in 1280x720 pixels, measured on recordings of the game at 16:9, 16:10 and 21:9.
    """
    scale = min(width / 1280, height / 720)
    frame = np.full((height, width, 3), (90, 140, 70), dtype=np.uint8)

    def fill(left, top, right, bottom, colour):
        frame[math.floor(top):math.ceil(bottom), math.floor(left):math.ceil(right)] = colour

    middle = height / 2
    fill(96 * scale, middle - 303 * scale, 502 * scale, middle + 303 * scale, (212, 234, 236))
    fill(124 * scale, middle - 235 * scale, 193 * scale, middle - 213 * scale, (60, 80, 90))  # the name
    if uid:
        aside = 12 if width / height < 1.7 else 0  # the phone sits a little further right at 16:10
        fill((147 + aside) * scale, middle - 209.5 * scale, (253 + aside) * scale, middle - 194.5 * scale, (0, 0, 255))
        fill(width - 133 * scale, height - 13 * scale, width - 36 * scale, height - 4 * scale, (0, 0, 255))
    return frame


def barred(size, area, *, uid, over_bar=0):
    """The game in one ``area`` of a picture, black around it. ``over_bar`` is the brightness of
    another window that lies over the first of the bars."""
    (width, height), (left, top, w, h) = size, area
    picture = np.zeros((height, width, 3), dtype=np.uint8)
    picture[:, :max(0, left - 6)] = over_bar
    picture[:max(0, top - 3), :] = over_bar
    picture[top:top+h, left:left+w] = screen(w, h, uid=uid)
    return picture


class TestDiagnosticUidMask(unittest.TestCase):
    def test_full_frame_masks_only_the_places_of_the_uid(self) -> None:
        # The host (`diagnostic_images.rs`) and the client (`feedbackImages.test.ts`) read the same table.
        table = Path(__file__).with_name("fixtures") / "uid_boxes.json"
        for case in json.loads(table.read_text(encoding="utf-8")):
            width, height = case["size"]
            with self.subTest(width=width, height=height):
                self.assertEqual([list(area) for area in game_areas(width, height)], [part["area"] for part in case["parts"]])
                frame = np.full((height, width, 3), 255, dtype=np.uint8)
                image, boxes = diagnostic_image(frame)
                self.assertEqual(boxes, [part[place] for part in case["parts"] for place in ("corner", "phone")])
                expected = frame.copy()
                for x, y, w, h in boxes:
                    expected[y:y+h, x:x+w] = 0
                np.testing.assert_array_equal(image, expected)
                self.assertTrue((frame == 255).all())

    def test_no_trace_of_the_uid_is_left_with_the_phone_open(self) -> None:
        for width, height in (
            (1280, 720), (1920, 1080), (1152, 720), (1920, 1200), (2560, 1600), (2560, 1080), (3440, 1440), (3840, 1600),
        ):
            shown, hidden = screen(width, height, uid=True), screen(width, height, uid=False)
            view = parse_game_frame(shown)[0]
            # Tasks see the picture squeezed to 1280x720; ObsycFramework and the player save it as it is.
            for kind, squeeze in (("as captured", lambda frame: frame), ("squeezed", view.normalize)):
                with self.subTest(width=width, height=height, kind=kind):
                    self.assertTrue((squeeze(shown) != squeeze(hidden)).any())
                    np.testing.assert_array_equal(
                        diagnostic_image(squeeze(shown))[0], diagnostic_image(squeeze(hidden))[0])

    def test_no_trace_of_the_uid_is_left_between_bars(self) -> None:
        for size, area in BARS:
            with self.subTest(size=size, area=area):
                shown, hidden = barred(size, area, uid=True), barred(size, area, uid=False)
                view = parse_game_frame(shown)[0]
                self.assertEqual((view.left, view.top, *view.content_size), area)
                self.assertTrue((shown != hidden).any())
                np.testing.assert_array_equal(diagnostic_image(shown)[0], diagnostic_image(hidden)[0])

    def test_no_trace_of_the_uid_is_left_between_bars_the_parser_misses(self) -> None:
        for size, area in BARS:
            shown, hidden = (barred(size, area, uid=uid, over_bar=200) for uid in (True, False))
            view = parse_game_frame(shown)[0]
            self.assertEqual((view.left, view.top, *view.content_size), (0, 0, *size))
            # The task gets the bars squeezed to 1280x720 along with the game.
            for kind, squeeze in (("as captured", lambda frame: frame), ("squeezed", view.normalize)):
                with self.subTest(size=size, area=area, kind=kind):
                    self.assertTrue((squeeze(shown) != squeeze(hidden)).any())
                    np.testing.assert_array_equal(
                        diagnostic_image(squeeze(shown), capture_size=size)[0],
                        diagnostic_image(squeeze(hidden), capture_size=size)[0])
            with self.subTest(size=size, area=area, kind="task video"):
                np.testing.assert_array_equal(
                    task_video.render(shown, 1, 0, {}), task_video.render(hidden, 1, 0, {}))

    def test_pictures_that_are_sent_hide_the_uid_when_the_parser_misses_the_bars(self) -> None:
        class Thread:  # at once, and without the running task, like a real one
            def __init__(self, target, args=(), kwargs=None, **_other):
                self.start = lambda: Context().run(target, *args, **(kwargs or {}))

        def uid_pixels(jpeg):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).astype(int)
            return np.count_nonzero(image[..., 2] - image[..., 1] > 40)

        context = SimpleNamespace(tasker=SimpleNamespace(stopping=True), get_node_data=lambda _name: None)
        for size, area in BARS:
            with (self.subTest(size=size, area=area), tempfile.TemporaryDirectory() as folder,
                  task_session(context, 1) as session):
                viewport, raw = session.parse_frame(barred(size, area, uid=True, over_bar=200))
                frame = viewport.normalize(raw)
                session.evidence.remember_frame(frame, session.generation)
                with (patch.object(diagnostics, "data_directory", return_value=Path(folder)),
                      patch.object(diagnostics, "write_message")):
                    saved = session.evidence.save("failed", "reason")
                failure = (Path(folder) / "debug" / saved["image"]).read_bytes()
                sampler = coastal_samples.CoastalSampleCollector(enabled=True, quota_path=Path(folder) / "quota.json")
                with (patch.object(coastal_samples, "collect_environment_metadata", return_value={}),
                      patch.object(coastal_samples.threading, "Thread", Thread),
                      patch.object(coastal_samples.urllib.request, "Request") as request,
                      patch.object(coastal_samples.urllib.request, "urlopen")):
                    self.assertTrue(sampler.submit(frame, "startup_ocean", priority=True))
                sample = request.call_args.kwargs["data"]
                self.assertGreater(uid_pixels(cv2.imencode(".jpg", frame)[1].tobytes()), 0)
                self.assertEqual([uid_pixels(failure), uid_pixels(sample)], [0, 0])

    def test_picture_taken_with_the_phone_closed_masks_only_the_corner(self) -> None:
        frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        image, boxes = diagnostic_image(frame, phone_closed=True)
        self.assertEqual(boxes, [[1140, 700, 140, 20]])
        self.assertEqual(np.count_nonzero(image == 0), 140 * 20 * 3)

    def test_small_crop_skips_uid_mask(self) -> None:
        card = np.full((80, 160, 3), 255, dtype=np.uint8)
        image, boxes = diagnostic_image(card, full_frame=False)
        self.assertEqual(boxes, [])
        np.testing.assert_array_equal(image, card)


class TestStructuredTelemetry(unittest.TestCase):
    def test_url_derivation_and_opt_in_gates(self) -> None:
        base_env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_TELEMETRY_URL": "",
        }
        with patch.dict(os.environ, base_env, clear=False):
            self.assertEqual(
                tm.resolve_telemetry_url(),
                "https://127.0.0.1/disabled-telemetry",
            )
            self.assertTrue(tm.telemetry_enabled())

        with patch.dict(os.environ, {**base_env, "PI_OBSYC_DEV_MODE": "1"}, clear=False):
            self.assertFalse(tm.telemetry_enabled())

        with patch.dict(os.environ, {**base_env, "PI_OBSYC_COASTAL_SAMPLES": "0"}, clear=False):
            self.assertFalse(tm.telemetry_enabled())

        # Independent PI_OBSYC_USAGE_TELEMETRY overrides legacy PI_OBSYC_COASTAL_SAMPLES.
        with patch.dict(
            os.environ,
            {**base_env, "PI_OBSYC_COASTAL_SAMPLES": "0", "PI_OBSYC_USAGE_TELEMETRY": "1"},
            clear=False,
        ):
            self.assertTrue(tm.telemetry_enabled())

        with patch.dict(
            os.environ,
            {**base_env, "PI_OBSYC_COASTAL_SAMPLES": "1", "PI_OBSYC_USAGE_TELEMETRY": "0"},
            clear=False,
        ):
            self.assertFalse(tm.telemetry_enabled())

    def test_sanitization_redacts_paths_and_bounds_depth(self) -> None:
        raw = {
            "action": "obsyc.coastal_fishing",
            "bad_path": r"C:\Users\alice\Desktop\secret.png",
            "unc_path": r"\\server\share\file",
            "long_str": "x" * 120,
            "nan_val": float("nan"),
            "metrics": {"casts": 12, "catches": 9, "ratio": 0.751234},
        }
        clean = tm._sanitize_value(raw)
        self.assertEqual(clean["action"], "obsyc.coastal_fishing")
        self.assertEqual(clean["bad_path"], "<redacted>")
        self.assertEqual(clean["unc_path"], "<redacted>")
        self.assertEqual(len(clean["long_str"]), 64)
        self.assertNotIn("nan_val", clean)
        self.assertEqual(clean["metrics"]["ratio"], 0.751)

    def test_sanitization_redacts_long_paths_posix_paths_and_path_objects(self) -> None:
        raw = {
            "long_win_path": r"C:\Users\very_long_username_account\AppData\Local\Programs\Obsyc\logs\agent.log",
            "long_fwd_win_path": "D:/Users/very_long_username_account/Games/PetitPlanet/screenshots/capture.png",
            "long_unc_path": r"\\internal-fileserver\shared-folder\very_long_username\Obsyc\config.json",
            "linux_home_path": "/home/very_long_username_account/.local/share/Obsyc/logs/runtime.log",
            "macos_long_path": "/Users/very_long_username_account/Library/Application Support/Obsyc/app.log",
            "tilde_path": "~/Documents/Obsyc/very_long_private_diagnostics_archive.zip",
            "embedded_err": r"PermissionError: cannot open C:\Users\alice\AppData\Local\Temp\debug.json",
            "file_uri": "file:///home/alice/Obsyc/config.json",
            "path_obj": Path(r"C:\Users\alice\Desktop\secret.png"),
            "rel_path_obj": Path("config/mxu-Obsyc.json"),
            "exc_obj": RuntimeError(r"failed reading C:\Users\alice\secret.txt"),
            "safe_label": "cancel:no_reticle",
            "safe_aspect": "16:9",
            "safe_long": "a" * 80,
        }
        clean = tm._sanitize_value(raw)
        for key in (
            "long_win_path",
            "long_fwd_win_path",
            "long_unc_path",
            "linux_home_path",
            "macos_long_path",
            "tilde_path",
            "embedded_err",
            "file_uri",
            "path_obj",
            "rel_path_obj",
            "exc_obj",
        ):
            with self.subTest(key=key):
                self.assertEqual(clean[key], "<redacted>")
        self.assertEqual(clean["safe_label"], "cancel:no_reticle")
        self.assertEqual(clean["safe_aspect"], "16:9")
        self.assertEqual(clean["safe_long"], "a" * 64)

    def test_sanitization_dict_key_limit_allows_64_keys(self) -> None:
        raw_48 = {f"k{i}": i for i in range(48)}
        clean_48 = tm._sanitize_value(raw_48)
        self.assertIsInstance(clean_48, dict)
        assert isinstance(clean_48, dict)
        self.assertEqual(len(clean_48), 48)
        self.assertEqual(set(clean_48), set(raw_48))

        raw_70 = {f"k{i}": i for i in range(70)}
        clean_70 = tm._sanitize_value(raw_70)
        self.assertIsInstance(clean_70, dict)
        assert isinstance(clean_70, dict)
        self.assertEqual(len(clean_70), tm.MAX_DICT_KEYS)
        self.assertEqual(tm.MAX_DICT_KEYS, 64)

    def test_aspect_classification_and_perf_summary(self) -> None:
        self.assertEqual(tm._classify_aspect(1280, 720), "16:9")
        self.assertEqual(tm._classify_aspect(1152, 720), "16:10")
        self.assertEqual(tm._classify_aspect(1720, 720), "21:9+")
        self.assertEqual(tm._classify_aspect(960, 720), "4:3")

        # get_perf_summary reads process-wide ring buffers; earlier tests that
        # exercise the real capture path leave near-zero samples behind, which
        # can drag the median to 0.0. Clear them so this assertion does not
        # depend on test execution order.
        with tm._PERF_LOCK:
            tm._CAPTURE_MS.clear()
            tm._OCR_MS.clear()

        for ms in (12.0, 15.0, 18.0, 22.0, 40.0):
            tm.record_perf_sample("capture", ms, frame_wh=(1280, 720))
        tm.record_perf_sample("ocr", 85.0)
        perf = tm.get_perf_summary()
        self.assertEqual(perf["frame_wh"], [1280, 720])
        self.assertEqual(perf["aspect"], "16:9")
        self.assertGreater(perf["capture_ms_p50"], 0.0)
        self.assertGreaterEqual(perf["capture_ms_p95"], perf["capture_ms_p50"])
        self.assertGreater(perf["ocr_ms_p50"], 0.0)

    def test_telemetry_scope_and_daily_quota_env_once(self) -> None:
        with tm.telemetry_scope() as bag:
            tm.record_task_metrics(casts=5, catches=4, empty=None)
            self.assertEqual(bag, {"casts": 5, "catches": 4})

        posted: list[tuple[str, bytes]] = []

        def _fake_post(url, body, version, client_id):
            posted.append((url, body))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_APP_VERSION": "0.1.12",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "telemetry_quota.json"
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "_ENV_SENT_VERSION", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False, "gfx": {"preset": 2, "res": [1920, 1080]}}),
            ):
                self.assertTrue(
                    tm.emit_event(
                        "task_summary",
                        {"action": "obsyc.fishing", "outcome": "completed"},
                        quota_path=qpath,
                        fallback_client_id_path=None,
                    )
                )
                self.assertFalse(
                    tm.emit_event("invalid_kind", {"x": 1}, quota_path=qpath, fallback_client_id_path=None)
                )
                self.assertTrue(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
                # Second call same day must be skipped.
                self.assertFalse(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
            self.assertEqual(len(posted), 2)

    def test_bazaar_spot_stats_records_cancels_and_gold_without_breaking_signature(self):
        from collections import Counter
        from types import SimpleNamespace
        import numpy as np
        from obsyc.agent.action import bazaar_bridge_fishing as bf_mod
        from obsyc.agent import coastal_vision as cv_mod

        action = bf_mod.BazaarBridgeFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
        coastal = SimpleNamespace(reticle_ready=True)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False, is_tool_visible=lambda _f: True)
        detector = SimpleNamespace(detect=lambda _f: None)
        food_v = SimpleNamespace(ready=False)
        sampler = SimpleNamespace(
            maybe_capture_lighting_shift=lambda _f: None,
            submit=lambda *a, **kw: None,
        )
        fish1 = cv_mod.FishShadow(
            cx=640.0,
            cy=260.0,
            area_px=600,
            peak_contrast=24.0,
            box=(620, 240, 40, 40),
            dist_to_player=140.0,
            is_gold=False,
            source="primary",
        )
        fish2 = cv_mod.FishShadow(
            cx=520.0,
            cy=260.0,
            area_px=600,
            peak_contrast=24.0,
            box=(500, 240, 40, 40),
            dist_to_player=160.0,
            is_gold=True,
            source="gold",
        )
        aim_seq = iter([
            cv_mod.AimResult("cancelled", frame, cancel_reason="no_reticle"),
            cv_mod.AimResult("hit_cast", frame, drop_xy=(520, 260)),
        ])
        fish_calls = iter([[fish1], [fish2], []])
        stats: Counter[str] = Counter()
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
            check_and_recover=lambda *_a, **_kw: bf_mod.NetworkOk(frame=frame),
        )
        with (
            patch.object(bf_mod, "detect_bazaar_canal_fish", side_effect=lambda *a, **kw: next(fish_calls, [])),
            patch.object(bf_mod, "aim_and_cast_reticle", side_effect=lambda *a, **kw: next(aim_seq)),
            patch.object(action, "_finish_cast_and_reel", return_value=bf_mod.CastCaught()),
            patch.object(bf_mod, "pitch_to_top_down", return_value=None),
            patch.object(bf_mod, "ensure_stamina", return_value=fs_mod.StaminaReady(frame=frame)),
        ):
            spot_res = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_v,
                sampler,
                side="north",
                spot_label="测试点位",
                max_catches=10,
                catches=0,
                casts=0,
                bite_timeout=10.0,
                reel_timeout=10.0,
                auto_eat=False,
                record_harvest=False,
                avoid_competition=False,
                harvest_counts=Counter(),
                stats=stats,
                stats_tracker=stats_tracker,
                network_guard=network_guard,
            )
        self.assertEqual(spot_res, bf_mod.SpotDone(1, 1, 0))
        self.assertEqual(stats["aim_cancels"], 1)
        self.assertEqual(stats["cancel:no_reticle"], 1)
        self.assertEqual(stats["gold_catches"], 1)

    def test_silent_helper_actions_never_emit_task_summary(self):
        from obsyc.agent import registration as reg_mod

        for helper_action in (
            "LogMessageAction",
            "InspectUIAction",
            "PressConfiguredKeyAction",
            "obsyc.daily_config",
            "obsyc.feature_settings",
            "obsyc.game_key",
        ):
            self.assertIn(helper_action, reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("obsyc.shop_item_scan", reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("obsyc.coastal_fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("obsyc.bazaar_bridge_fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("obsyc.fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)

    def test_navigation_errors_after_stop_count_as_stopped(self) -> None:
        from types import SimpleNamespace

        from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
        from obsyc.agent import registration as reg_mod
        from obsyc.agent.task_control import active_session

        def outcome_of(error: Exception | None, *, stopping: bool, asked: bool = False) -> tuple[str, bool]:
            """``asked``: the session was asked right before the stop, and keeps that answer for a moment.
            No ``error``: the action returns False."""
            token = reg_mod._LOCAL_REGISTRATION.set(True)
            try:
                @reg_mod.agent_action("test.stop_outcome")
                class Probe:
                    def run(self, _context, _argv):
                        session = active_session()
                        if asked and session is not None:
                            session.stopped()
                        tasker.stopping = stopping
                        if error is not None:
                            raise error
                        return False
            finally:
                reg_mod._LOCAL_REGISTRATION.reset(token)
                reg_mod._ACTION_TYPES.pop("test.stop_outcome", None)

            tasker = SimpleNamespace(stopping=stopping and not asked, controller=None)
            context = SimpleNamespace(
                tasker=tasker,
                run_task=lambda *_a: None,
                get_node_data=lambda _name: None,
            )
            with (
                patch.object(reg_mod, "emit_event") as emit,
                patch.object(reg_mod, "emit_env_profile_once"),
                patch.object(reg_mod.traceback, "print_exc") as print_exc,
                patch("obsyc.agent.task_control.FailureEvidence.save") as save,
            ):
                self.assertFalse(Probe().run(context, SimpleNamespace(node_name="test")))
            if error is not None:
                self.assertEqual(print_exc.called, save.called)
            return (emit.call_args.args[1]["outcome"], save.called)

        self.assertEqual(outcome_of(NavigationError("已停止导航。"), stopping=True), ("stopped", False))
        # 停止前一刻刚查过停止状态，留着的答案还是「没停」。
        self.assertEqual(outcome_of(NavigationError("未获取到游戏画面。"), stopping=True, asked=True), ("stopped", False))
        self.assertEqual(outcome_of(None, stopping=True, asked=True), ("stopped", False))
        self.assertEqual(outcome_of(None, stopping=False, asked=True), ("failed", True))
        # 未停止时的失败、游戏窗口被关闭和程序错误仍按异常处理。
        self.assertEqual(outcome_of(NavigationError("按键释放失败。"), stopping=False), ("exception", True))
        self.assertEqual(outcome_of(GameWindowClosed("游戏窗口已经关闭。"), stopping=True), ("exception", True))
        self.assertEqual(outcome_of(KeyError("bug"), stopping=True), ("exception", True))

    def test_daily_quotas_reset_on_app_version_change_preserving_client_id(self) -> None:
        import datetime
        import json
        from obsyc.agent import coastal_samples as cs

        today = datetime.date.today().isoformat()
        legacy_cid = "a1b2c3d4e5f6"

        with tempfile.TemporaryDirectory() as td:
            tq_path = Path(td) / "telemetry_quota.json"
            sq_path = Path(td) / "coastal_sample_quota.json"

            # Legacy v0.1.12 quota files (no "version" key) already exhausted today.
            tq_path.write_text(
                json.dumps({"date": today, "count": tm.DAILY_EVENT_LIMIT, "env_sent": True, "client_id": legacy_cid}),
                encoding="utf-8",
            )
            sq_path.write_text(
                json.dumps({"date": today, "count": cs.DAILY_SAMPLE_LIMIT, "client_id": legacy_cid}),
                encoding="utf-8",
            )

            # Upgrading to 0.1.13 resets both quotas immediately while keeping client_id.
            cid_t = tm._TELEMETRY_QUOTA.reserve(
                tq_path,
                version="0.1.13",
                limit=tm.DAILY_EVENT_LIMIT,
                mark_once=True,
                fallback_client_id_path=None,
            )
            cid_s = cs._SAMPLE_QUOTA.reserve(sq_path, version="0.1.13", limit=cs.DAILY_SAMPLE_LIMIT)
            self.assertEqual(cid_t, legacy_cid)
            self.assertEqual(cid_s, legacy_cid)

            # Same version on the same day keeps counting and enforces env_sent + daily cap.
            self.assertIsNone(
                tm._TELEMETRY_QUOTA.reserve(
                    tq_path,
                    version="0.1.13",
                    limit=tm.DAILY_EVENT_LIMIT,
                    mark_once=True,
                    fallback_client_id_path=None,
                )
            )
            for _ in range(tm.DAILY_EVENT_LIMIT - 1):
                self.assertEqual(
                    tm._TELEMETRY_QUOTA.reserve(
                        tq_path,
                        version="0.1.13",
                        limit=tm.DAILY_EVENT_LIMIT,
                        fallback_client_id_path=None,
                    ),
                    legacy_cid,
                )
            self.assertIsNone(
                tm._TELEMETRY_QUOTA.reserve(
                    tq_path,
                    version="0.1.13",
                    limit=tm.DAILY_EVENT_LIMIT,
                    fallback_client_id_path=None,
                )
            )

            for _ in range(cs.DAILY_SAMPLE_LIMIT - 1):
                self.assertEqual(
                    cs._SAMPLE_QUOTA.reserve(sq_path, version="0.1.13", limit=cs.DAILY_SAMPLE_LIMIT),
                    legacy_cid,
                )
            self.assertIsNone(cs._SAMPLE_QUOTA.reserve(sq_path, version="0.1.13", limit=cs.DAILY_SAMPLE_LIMIT))

            # Upgrading again to 0.1.14 resets both quotas again and still preserves client_id.
            self.assertEqual(
                tm._TELEMETRY_QUOTA.reserve(
                    tq_path,
                    version="0.1.14",
                    limit=tm.DAILY_EVENT_LIMIT,
                    mark_once=True,
                    fallback_client_id_path=None,
                ),
                legacy_cid,
            )
            self.assertEqual(
                cs._SAMPLE_QUOTA.reserve(sq_path, version="0.1.14", limit=cs.DAILY_SAMPLE_LIMIT),
                legacy_cid,
            )

            tq_saved = json.loads(tq_path.read_text(encoding="utf-8"))
            sq_saved = json.loads(sq_path.read_text(encoding="utf-8"))
            self.assertEqual((tq_saved["version"], tq_saved["count"], tq_saved["client_id"]), ("0.1.14", 1, legacy_cid))
            self.assertEqual((sq_saved["version"], sq_saved["count"], sq_saved["client_id"]), ("0.1.14", 1, legacy_cid))

    def test_emit_env_profile_once_reemits_after_version_bump(self) -> None:
        posted: list[str] = []

        def _fake_post(url, body, version, client_id):
            posted.append(version)

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        base_env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "telemetry_quota.json"
            with (
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "_ENV_SENT_VERSION", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False}),
            ):
                with patch.dict(os.environ, {**base_env, "PI_OBSYC_APP_VERSION": "0.1.12"}, clear=False):
                    self.assertTrue(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
                    self.assertFalse(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
                with patch.dict(os.environ, {**base_env, "PI_OBSYC_APP_VERSION": "0.1.13"}, clear=False):
                    self.assertTrue(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
                    self.assertFalse(tm.emit_env_profile_once(quota_path=qpath, fallback_client_id_path=None))
        self.assertEqual(posted, ["0.1.12", "0.1.13"])

    def test_coastal_sample_priority_quota_reserves_high_value_slots(self) -> None:
        import numpy as np
        from obsyc.agent import coastal_samples as cs

        uploaded: list[tuple[str, dict | None]] = []

        def _fake_upload(url, frame, event, lighting, version, client_id, meta, env_cache):
            uploaded.append((event, meta))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        # Bright daytime frame (mean_v ~ 160 -> day_bright).
        day_frame = np.full((720, 1280, 3), (170, 160, 150), dtype=np.uint8)
        env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_APP_VERSION": "0.1.17",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "coastal_sample_quota.json"
            # Use a fixed midday hour (14:00) so routine daytime events are non-priority.
            real_is_priority = cs._is_priority_sample
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(cs, "_upload_masked_frame", side_effect=_fake_upload),
                patch.object(cs.threading, "Thread", _SyncThread),
                patch.object(cs, "collect_environment_metadata", return_value={"hdr": False}),
                patch.object(
                    cs,
                    "_is_priority_sample",
                    side_effect=lambda ev, lt, **kw: real_is_priority(ev, lt, hour=14, **kw),
                ),
                patch.object(cs, "_sample_roll", return_value=0.0),
            ):
                # Fill all routine slots (DAILY_ROUTINE_LIMIT = 2) across runs.
                for i in range(cs.DAILY_ROUTINE_LIMIT):
                    c = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                    self.assertTrue(
                        c.submit(
                            day_frame,
                            "startup_ocean",
                            meta={"frame_kind": "startup", "ai_conf": 0.90},
                        ),
                        f"routine slot {i} should succeed",
                    )

                # Next routine daytime event must be blocked to preserve high-value slots.
                c_routine = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertFalse(c_routine.submit(day_frame, "startup_ocean", meta={"frame_kind": "startup"}))
                # Relaxed routine events (reticle_solid / pier_bypass_ok) also yield once routine quota is full.
                self.assertFalse(
                    c_routine.submit(
                        day_frame,
                        "reticle_hit",
                        meta={"frame_kind": "reticle_solid", "reticle": {"state": "hit", "xy": [640, 320]}},
                    )
                )
                self.assertFalse(
                    c_routine.submit(
                        day_frame,
                        "turnaround",
                        meta={"sub_event": "pier_bypass_ok", "frame_kind": "patrol"},
                    )
                )

                # High-value events must still succeed using the reserved slots (3..DAILY_SAMPLE_LIMIT).
                c_prio = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "reticle_hit",
                        meta={"frame_kind": "pre_aim", "ai_conf": 0.36, "bite_outcome": "caught"},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "reticle_miss",
                        meta={"frame_kind": "reticle_miss", "reticle": {"state": "miss", "xy": [640, 320]}},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "turnaround",
                        meta={"sub_event": "pier_bypass_blocked", "frame_kind": "patrol"},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "lighting_shift",
                        meta={"sub_event": "no_fish_patrol", "frame_kind": "patrol"},
                    )
                )
                # A priority patrol event & new inland/tree fault events use reserved slots.
                c_patrol = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertTrue(
                    c_patrol.submit(day_frame, "startup_ocean", meta={"sub_event": "no_fish_patrol"})
                )
                c_inland = cs.CoastalSampleCollector(mode="inland_lake", quota_path=qpath)
                self.assertTrue(
                    c_inland.submit(day_frame, "inland_line_lost", meta={"frame_kind": "line_lost"})
                )

                # Saturated coastal routine events are probabilistically downsampled when roll >= 0.25,
                # while new scene startup (inland_startup) keeps 100% rate.
                qpath2 = Path(td) / "quota_downsample.json"
                with patch.object(cs, "_sample_roll", return_value=0.9):
                    c_ds = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath2)
                    self.assertFalse(
                        c_ds.submit(day_frame, "startup_ocean", meta={"frame_kind": "startup", "ai_conf": 0.90})
                    )
                    c_new = cs.CoastalSampleCollector(mode="inland_lake", quota_path=qpath2)
                    self.assertTrue(
                        c_new.submit(day_frame, "inland_startup", meta={"frame_kind": "startup"})
                    )

        self.assertEqual(len(uploaded), cs.DAILY_ROUTINE_LIMIT + 7)
        self.assertTrue(all(ev in cs._VALID_EVENTS for ev, _ in uploaded))
        self.assertEqual(uploaded[-3][1]["mode"], "coastal")
        self.assertTrue(uploaded[-3][1]["priority"])
        self.assertEqual(uploaded[-2][0], "inland_line_lost")
        self.assertTrue(uploaded[-2][1]["priority"])
        self.assertEqual(uploaded[-1][0], "inland_startup")

    def test_coastal_range_miss_keeps_pre_aim_target_and_observed_reticle_separate(self) -> None:
        from unittest.mock import Mock

        from obsyc.agent.coastal_samples import submit_aim_samples
        from obsyc.agent.coastal_vision import AimResult, FishShadow

        sampler = Mock()
        pre = np.zeros((72, 128, 3), dtype=np.uint8)
        miss = np.full_like(pre, 50)
        after_cancel = np.full_like(pre, 100)
        target = FishShadow(100, 25, 60, 81.5, (95, 22, 10, 6), 40, source="ai_fish")
        result = AimResult(
            "cancelled", after_cancel, cancel_reason="out_of_range",
            miss_frame=miss, miss_xy=(92, 32), target_box=(106, 28, 10, 6),
        )

        submit_aim_samples(sampler, result, pre_aim_frame=pre, target=target)
        sampler.submit.assert_not_called()
        submit_aim_samples(sampler, result, pre_aim_frame=pre, target=target, collect_out_of_range=True)
        before, during = sampler.submit.call_args_list
        for sample in (before, during):
            self.assertEqual(sample.args[1], "reticle_miss")
            self.assertEqual(sample.kwargs["meta"]["cancel_reason"], "out_of_range")
        self.assertIs(before.args[0], pre)
        self.assertEqual(before.kwargs["meta"]["frame_kind"], "pre_aim")
        self.assertEqual(before.kwargs["meta"]["box"], list(target.box))
        self.assertEqual(before.kwargs["meta"]["ai_conf"], 0.815)
        self.assertIs(during.args[0], miss)
        self.assertEqual(during.kwargs["meta"]["reticle"], {"state": "miss", "xy": [92, 32]})

        # A missing reticle observation must not substitute a post-cancel frame.
        sampler.reset_mock()
        result = AimResult("cancelled", after_cancel, cancel_reason="out_of_range")
        submit_aim_samples(sampler, result, pre_aim_frame=pre, target=target, collect_out_of_range=True)
        sampler.submit.assert_called_once()
        self.assertIs(sampler.submit.call_args.args[0], pre)

    def test_submit_aim_samples_captures_all_reticle_states_and_metadata(self) -> None:
        import numpy as np
        from obsyc.agent import coastal_samples as cs
        from obsyc.agent import coastal_vision as cv_mod

        calls: list[tuple[str, dict | None, bool | None]] = []

        class _RecSampler:
            def submit(self, frame, event, *, meta=None, priority=None):
                self.last_frame = frame
                calls.append((event, meta, priority))
                return True

        sampler = _RecSampler()
        f_pre = np.zeros((720, 1280, 3), dtype=np.uint8)
        f_hit = np.full((720, 1280, 3), 10, dtype=np.uint8)
        f_miss = np.full((720, 1280, 3), 20, dtype=np.uint8)
        f_red = np.full((720, 1280, 3), 30, dtype=np.uint8)
        fish = cv_mod.FishShadow(
            cx=510.0,
            cy=280.0,
            area_px=900,
            peak_contrast=41.2,
            box=(480, 260, 60, 40),
            dist_to_player=190.0,
            is_gold=False,
            source="ai_fish",
        )

        # 1) Solid hit_cast emits both pre_aim and reticle_solid with ai_conf + bite_outcome.
        hit_res = cv_mod.AimResult(
            "hit_cast",
            f_hit,
            drop_xy=(512, 282),
            target_source="ai_fish",
            aim_frame=f_hit,
            ring_diag=(0.82, 4, 210),
        )
        cs.submit_aim_samples(
            sampler,
            hit_res,
            pre_aim_frame=f_pre,
            target=fish,
            bite_outcome="caught",
            extra_meta={"ocean_side": "left"},
        )
        self.assertEqual([c[0] for c in calls], ["reticle_hit", "reticle_hit"])
        self.assertEqual(calls[0][1]["frame_kind"], "pre_aim")
        self.assertAlmostEqual(calls[0][1]["ai_conf"], 0.412, places=3)
        self.assertEqual(calls[0][1]["bite_outcome"], "caught")
        self.assertEqual(calls[1][1]["frame_kind"], "reticle_solid")
        self.assertEqual(calls[1][1]["reticle"]["state"], "hit")
        self.assertEqual(calls[1][1]["reticle"]["xy"], [512, 282])
        self.assertIsNone(calls[1][2])

        # 2) Cancelled on_target_miss with dry-land red cancel emits pre_aim + reticle_miss + reticle_red.
        calls.clear()
        miss_res = cv_mod.AimResult(
            "cancelled",
            f_red,
            drop_xy=(510, 280),
            cancel_reason="on_target_miss",
            target_source="ai_fish",
            aim_frame=f_miss,
            miss_frame=f_miss,
            miss_xy=(510, 280),
            red_frame=f_red,
            red_xy=(760, 440),
        )
        cs.submit_aim_samples(sampler, miss_res, pre_aim_frame=f_pre, target=fish)
        self.assertEqual([c[0] for c in calls], ["reticle_miss", "reticle_miss", "reticle_timeout"])
        self.assertEqual([c[1]["frame_kind"] for c in calls], ["pre_aim", "reticle_miss", "reticle_red"])
        self.assertEqual(calls[1][1]["reticle"], {"state": "miss", "xy": [510, 280]})
        self.assertEqual(calls[2][1]["reticle"], {"state": "red", "xy": [760, 440]})

        # 3) Saturated coastal lighting (day_bright / sunset_warm / night_bright) is routine;
        # truly scarce night_dark and new inland/tree failure buckets stay high-priority.
        self.assertFalse(cs._is_priority_sample("startup_ocean", "day_bright", hour=6))
        self.assertFalse(cs._is_priority_sample("startup_ocean", "day_bright", hour=14))
        self.assertFalse(cs._is_priority_sample("startup_ocean", "sunset_warm", hour=14))
        self.assertTrue(cs._is_priority_sample("startup_ocean", "night_dark", hour=22))
        self.assertTrue(cs._is_priority_sample("inland_line_lost", "day_bright"))
        self.assertTrue(cs._is_priority_sample("inland_reticle_miss", "day_bright"))
        self.assertTrue(cs._is_priority_sample("tree_line_lost", "day_bright"))
        self.assertFalse(cs._is_priority_sample("inland_startup", "day_bright"))
        self.assertEqual(cs._routine_sample_rate("startup_ocean", "day_bright", is_priority=False), 0.25)
        self.assertEqual(cs._routine_sample_rate("inland_startup", "day_bright", is_priority=False), 1.0)
        self.assertEqual(cs._routine_sample_rate("startup_ocean", "night_dark", is_priority=True), 1.0)

    def test_upload_metadata_never_clobbers_scene_info(self) -> None:
        import cv2
        import numpy as np
        from obsyc.agent import coastal_samples as cs

        captured_jpeg: list[bytes] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, _n=0):
                return b"ok"

        def _fake_urlopen(req, timeout=0):
            captured_jpeg.append(req.data)
            return _FakeResp()

        frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        with patch.object(cs.urllib.request, "urlopen", side_effect=_fake_urlopen):
            cs._upload_masked_frame(
                "https://127.0.0.1/disabled-samples",
                frame,
                "reticle_hit",
                "day_bright",
                "0.1.17",
                "abcdef123456",
                meta={"mode": "bazaar", "scene": "should_not_overwrite", "ai_conf": 0.41, "bite_outcome": "caught"},
                env_cache={"hdr": False},
            )
        self.assertEqual(len(captured_jpeg), 1)
        parsed = cs.read_sample_metadata(captured_jpeg[0])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["mode"], "bazaar")
        self.assertIsInstance(parsed["scene"], dict)
        self.assertEqual(parsed["ai_conf"], 0.41)
        self.assertEqual(parsed["bite_outcome"], "caught")

    def test_catch_toast_rarity_and_gold_mismatch_telemetry_priority(self) -> None:
        import cv2
        import numpy as np
        from obsyc.agent import coastal_samples as cs
        from obsyc.agent import coastal_vision as cv_mod
        from obsyc.agent import fishing_vision as fv_mod

        def _make_badge_frame(bgr: tuple[int, int, int]) -> np.ndarray:
            frame = np.full((720, 1280, 3), (40, 40, 40), dtype=np.uint8)
            cv2.circle(frame, (43, 411), 20, bgr, -1)
            return frame

        r_gold, bgr_gold = fv_mod.classify_catch_toast_rarity(_make_badge_frame((60, 166, 207)))
        r_purple, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((165, 133, 159)))
        r_blue, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((210, 150, 70)))
        r_green, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((90, 175, 85)))
        r_norm, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((198, 203, 203)))
        self.assertEqual(r_gold, "gold")
        self.assertEqual(bgr_gold, (60, 166, 207))
        self.assertEqual(r_purple, "purple")
        self.assertEqual(r_blue, "blue")
        self.assertEqual(r_green, "green")
        self.assertEqual(r_norm, "normal")

        calls: list[tuple[str, dict, bool | None]] = []

        class _Recorder:
            def submit(self, frame, event, meta=None, *, priority=None):
                calls.append((event, dict(meta or {}), priority))
                return True

        f_pre = np.zeros((720, 1280, 3), dtype=np.uint8)
        f_aim = np.zeros((720, 1280, 3), dtype=np.uint8)
        gold_target = cv_mod.FishShadow(500.0, 260.0, 820, 72.0, (470, 240, 60, 40), 220.0, True, "ai_gold")
        hit_res = cv_mod.AimResult(
            "hit_cast",
            f_aim,
            (504, 262),
            target_source="ai_gold",
            aim_frame=f_aim,
            ring_diag=(0.95, 2, 190),
            target_is_gold=True,
        )
        # Predicted gold, but actually caught a green/normal fish -> gold_mismatch=True & priority=True on pre_aim!
        cs.submit_aim_samples(
            _Recorder(),
            hit_res,
            pre_aim_frame=f_pre,
            target=gold_target,
            bite_outcome="caught",
            catch_name="沙丁鱼",
            catch_rarity="green",
            catch_badge_bgr=(90, 175, 85),
        )
        pre_call = [c for c in calls if c[1].get("frame_kind") == "pre_aim"][0]
        self.assertEqual(pre_call[1]["catch_name"], "沙丁鱼")
        self.assertEqual(pre_call[1]["catch_rarity"], "green")
        self.assertIs(pre_call[1]["catch_is_rare"], False)
        self.assertIs(pre_call[1]["gold_mismatch"], True)
        self.assertEqual(pre_call[1]["catch_badge_bgr"], [90, 175, 85])
        self.assertTrue(pre_call[2])
        self.assertTrue(cs._is_priority_sample("reticle_hit", "day_bright", meta=pre_call[1], hour=14))

        # Predicted gold and actually caught purple/gold -> no mismatch!
        calls.clear()
        cs.submit_aim_samples(
            _Recorder(),
            hit_res,
            pre_aim_frame=f_pre,
            target=gold_target,
            bite_outcome="caught",
            catch_name="大白鲨",
            catch_rarity="purple",
            catch_badge_bgr=(165, 133, 159),
        )
        pre_ok = [c for c in calls if c[1].get("frame_kind") == "pre_aim"][0]
        self.assertIs(pre_ok[1]["catch_is_rare"], True)
        self.assertNotIn("gold_mismatch", pre_ok[1])
        self.assertIsNone(pre_ok[2])

    def test_coastal_fishing_records_cast_strategy_in_task_metrics(self) -> None:
        from types import SimpleNamespace
        from obsyc.agent import registration as reg_mod
        from obsyc.agent.action import coastal_fishing as cf_mod

        for raw_param, expected_strategy in (
            ({}, "flick_cast"),
            ({"cast_strategy": "flick_cast"}, "flick_cast"),
            ({"cast_strategy": "classic"}, "flick_cast"),
            ({"cast_strategy": "center_recheck"}, "center_recheck"),
            ({"cast_strategy": "unknown_value"}, "flick_cast"),
        ):
            with self.subTest(raw_param=raw_param):
                adapter = SimpleNamespace(
                    bindings={"forward": "w"},
                    check=lambda: None,
                    release=lambda: None,
                    window_alive=lambda: True,
                    foreground=lambda: True,
                    capture_requires_foreground=False,
                )
                runtime = SimpleNamespace(
                    stopped=True,
                    controller=None,
                    display_profile=cf_mod.DisplayProfile.WINDOWED,
                    capture_vertical_scale=1.0,
                    _foreground_input=lambda: adapter,
                    log=lambda *a, **kw: None,
                )
                fake_fishing_vision = SimpleNamespace(bite_ready=True)
                fake_coastal_vision = SimpleNamespace(reticle_ready=True)
                fake_tracker = SimpleNamespace(
                    finish=lambda **kw: True,
                    fish_rarity={},
                    try_detect_account=lambda *_a, **_kw: "default",
                )
                context = SimpleNamespace(
                    tasker=SimpleNamespace(stopping=False, controller=None),
                    get_node_data=lambda _name: None,
                )
                argv = SimpleNamespace(node_name="Obsyc_CoastalFishing", custom_action_param=raw_param)

                with (
                    patch.object(reg_mod, "emit_event") as emit,
                    patch.object(reg_mod, "emit_env_profile_once"),
                    patch("obsyc.agent.navigation.controller.ForegroundInput", return_value=adapter),
                    patch.object(cf_mod, "Runtime", return_value=runtime),
                    patch.object(cf_mod, "FishingVision", return_value=fake_fishing_vision),
                    patch.object(cf_mod, "CoastalVision", return_value=fake_coastal_vision),
                    patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace()),
                    patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                    patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace()),
                    patch.object(cf_mod, "FishingSessionTracker", return_value=fake_tracker),
                    patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
                ):
                    ok = cf_mod.CoastalFishingAction().run(context=context, argv=argv)

                self.assertFalse(ok)
                self.assertTrue(emit.called)
                kind, payload = emit.call_args.args
                self.assertEqual(kind, "task_summary")
                metrics = payload.get("metrics") or {}
                self.assertEqual(metrics.get("mode"), "coastal")
                self.assertEqual(metrics.get("cast_strategy"), expected_strategy)
                self.assertEqual(metrics.get("stop_reason"), "manual")
                self.assertEqual(metrics.get("auto_recoveries"), 0)
                self.assertEqual(metrics.get("auto_recovery_ok"), 0)
                self.assertIs(metrics.get("always_sprint"), False)


    def test_lighting_baseline_and_shift_detection(self) -> None:
        from obsyc.agent import coastal_samples as cs

        uploaded: list[tuple[str, dict | None]] = []

        def _fake_upload(url, frame, event, lighting, version, client_id, meta, env_cache):
            uploaded.append((event, meta))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        frame = np.full((180, 320, 3), 120, dtype=np.uint8)
        clock = [100.0]
        metrics = [("day_bright", 150.0, 4.0)]
        env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_APP_VERSION": "0.1.17",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "coastal_sample_quota.json"
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(cs, "_upload_masked_frame", side_effect=_fake_upload),
                patch.object(cs.threading, "Thread", _SyncThread),
                patch.object(cs, "collect_environment_metadata", return_value={"hdr": False}),
                patch.object(cs.time, "monotonic", side_effect=lambda: clock[0]),
                patch.object(cs, "_scene_lighting_metrics", side_effect=lambda _f: metrics[0]),
            ):
                c = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertIsNone(c._lighting_baseline)

                # no_fish_patrol must not populate lighting baseline
                self.assertTrue(c.submit(frame, "lighting_shift", meta={"sub_event": "no_fish_patrol"}))
                self.assertIsNone(c._lighting_baseline)

                # First check at t=100.0 (>= 60s) captures baseline when baseline is None
                self.assertTrue(c.maybe_capture_lighting_shift(frame))
                self.assertEqual(c._lighting_baseline, cs._LightingBaseline("day_bright", 150.0, 4.0))

                # Within 60s check throttle -> skipped
                clock[0] = 130.0
                self.assertFalse(c.maybe_capture_lighting_shift(frame))

                # Past 60s check throttle, within 1800s interval -> skipped even if lighting changes
                clock[0] = 500.0
                metrics[0] = ("night_dark", 50.0, 0.0)
                self.assertFalse(c.maybe_capture_lighting_shift(frame))

                # Past 1800s interval, no shift -> skipped
                clock[0] = 2000.0
                metrics[0] = ("day_bright", 160.0, 10.0)
                self.assertFalse(c.maybe_capture_lighting_shift(frame))

                # Per-run lighting_shift cap is now 1, so second shift on the same collector is throttled;
                # verify mean_v, warm_diff, and bucket shift triggers on fresh collectors.
                c_v = cs.CoastalSampleCollector(mode="coastal", quota_path=Path(td) / "quota_v.json")
                c_v._lighting_baseline = cs._LightingBaseline("day_bright", 150.0, 4.0)
                c_v._last_climate_at = 100.0
                clock[0] = 2000.0
                metrics[0] = ("day_bright", 172.0, 4.0)
                self.assertTrue(c_v.maybe_capture_lighting_shift(frame))
                self.assertEqual(c_v._lighting_baseline, cs._LightingBaseline("day_bright", 172.0, 4.0))

                c_w = cs.CoastalSampleCollector(mode="coastal", quota_path=Path(td) / "quota_w.json")
                c_w._lighting_baseline = cs._LightingBaseline("day_bright", 172.0, 4.0)
                c_w._last_climate_at = 100.0
                clock[0] = 2100.0
                metrics[0] = ("day_bright", 172.0, 22.0)
                self.assertTrue(c_w.maybe_capture_lighting_shift(frame))
                self.assertEqual(c_w._lighting_baseline, cs._LightingBaseline("day_bright", 172.0, 22.0))

                # Bucket shift & quota-exhausted guard
                c2 = cs.CoastalSampleCollector(mode="coastal", quota_path=Path(td) / "quota_bucket.json")
                c2._lighting_baseline = cs._LightingBaseline("day_bright", 172.0, 22.0)
                c2._last_climate_at = 100.0
                clock[0] = 4100.0
                metrics[0] = ("sunset_warm", 172.0, 22.0)
                self.assertTrue(c2.maybe_capture_lighting_shift(frame))
                self.assertEqual(c2._lighting_baseline, cs._LightingBaseline("sunset_warm", 172.0, 22.0))

                c3 = cs.CoastalSampleCollector(mode="coastal", quota_path=Path(td) / "quota_exhausted.json")
                c3._lighting_baseline = cs._LightingBaseline("sunset_warm", 172.0, 22.0)
                c3._last_climate_at = 100.0
                clock[0] = 5100.0
                metrics[0] = ("night_dark", 172.0, 22.0)
                with patch.object(cs._SAMPLE_QUOTA, "reserve", return_value=None) as mock_reserve:
                    self.assertFalse(c3.maybe_capture_lighting_shift(frame))
                mock_reserve.assert_called_once()
                self.assertEqual(c3._lighting_baseline, cs._LightingBaseline("sunset_warm", 172.0, 22.0))


    def test_telemetry_reuses_sample_client_id_via_dynamic_default_fallback(self) -> None:
        import json
        from obsyc.agent import telemetry as tm

        posted: list[tuple[str, bytes, str, str]] = []

        def _fake_post(url: str, body: bytes, version: str, client_id: str) -> None:
            posted.append((url, body, version, client_id))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        sample_cid = "a1b2c3d4e5f6"
        env = {
            "PI_OBSYC_COASTAL_SAMPLES": "1",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_APP_VERSION": "0.1.18",
        }
        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "coastal_sample_quota.json"
            tq = Path(td) / "telemetry_quota.json"
            tq_isolated = Path(td) / "telemetry_quota_isolated.json"
            sq.write_text(
                json.dumps({"date": "2026-12-11", "version": "0.1.18", "count": 1, "client_id": sample_cid}),
                encoding="utf-8",
            )
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(tm, "_SAMPLE_QUOTA_FILE", sq),
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "_ENV_SENT_VERSION", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False}),
            ):
                # Default sentinel dynamically resolves patched _SAMPLE_QUOTA_FILE and reuses sample_cid
                self.assertTrue(tm.emit_env_profile_once(quota_path=tq))
                self.assertTrue(
                    tm.emit_event(
                        "task_summary",
                        {"action": "obsyc.fishing", "outcome": "completed"},
                        quota_path=tq,
                    )
                )
                # Explicit None still disables fallback reuse
                self.assertTrue(
                    tm.emit_event(
                        "task_summary",
                        {"action": "obsyc.fishing", "outcome": "completed"},
                        quota_path=tq_isolated,
                        fallback_client_id_path=None,
                    )
                )

            self.assertEqual(len(posted), 3)
            self.assertEqual(posted[0][3], sample_cid)
            self.assertEqual(posted[1][3], sample_cid)
            self.assertEqual(json.loads(posted[0][1].decode("utf-8"))["client"], sample_cid)
            self.assertEqual(json.loads(posted[1][1].decode("utf-8"))["client"], sample_cid)
            self.assertNotEqual(posted[2][3], sample_cid)
            saved_tq = json.loads(tq.read_text(encoding="utf-8"))
            self.assertEqual((saved_tq["client_id"], saved_tq["count"], saved_tq["env_sent"]), (sample_cid, 2, True))

    def test_env_profile_includes_os_and_ort_provider(self) -> None:
        import json

        posted: list[dict] = []

        def _fake_post(url: str, body: bytes, version: str, client_id: str) -> None:
            posted.append(json.loads(body.decode("utf-8")))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        env = {
            "PI_OBSYC_USAGE_TELEMETRY": "1",
            "PI_OBSYC_COASTAL_SAMPLES": "0",
            "PI_OBSYC_DEV_MODE": "0",
            "PI_OBSYC_COASTAL_UPLOAD_URL": "https://127.0.0.1/disabled-samples",
            "PI_OBSYC_APP_VERSION": "0.2.6-beta.4",
        }
        with tempfile.TemporaryDirectory() as td:
            tq = Path(td) / "telemetry_quota.json"
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "_ENV_SENT_VERSION", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False}),
            ):
                self.assertTrue(tm.emit_env_profile_once(quota_path=tq, fallback_client_id_path=None))
        self.assertEqual(len(posted), 1)
        data = posted[0]["data"]
        self.assertIn(data["os"], ("windows", "linux", "macos"))
        self.assertIn(
            data["ort_provider"],
            ("dml", "coreml", "dml_fallback_cpu", "cpu", "dml_requested", "cpu_default", "unknown"),
        )
        self.assertGreaterEqual(tm.DAILY_EVENT_LIMIT, 40)
        if os.cpu_count():
            self.assertGreater(int(data.get("cpu_cores", 0)), 0)
        if os.name == "nt":
            self.assertTrue(str(data.get("os_major", "")).startswith("win"))

    def test_inland_tree_and_auto_recovery_record_task_metrics(self) -> None:
        from types import SimpleNamespace
        from obsyc.agent import registration as reg_mod
        from obsyc.agent.action import auto_recovery as ar_mod
        from obsyc.agent.action import inland_lake_fishing as il_mod
        from obsyc.agent.action import tree_chopping as tc_mod

        context = SimpleNamespace(
            tasker=SimpleNamespace(stopping=False, controller=None),
            get_node_data=lambda _name: None,
        )
        # 1) AutoRecovery records failed_stage + step_count
        with (
            patch.object(reg_mod, "emit_event") as emit,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch.object(ar_mod, "Runtime", return_value=SimpleNamespace(log=lambda *a, **kw: None)),
            patch.object(ar_mod, "request_recovery_planet_visit", return_value=False),
        ):
            argv = SimpleNamespace(node_name="Obsyc_AutoRecovery", custom_action_param={})
            ok = ar_mod.AutoRecoveryAction().run(context=context, argv=argv)
        self.assertFalse(ok)
        self.assertEqual(emit.call_args.args[1]["metrics"]["failed_stage"], "visit_request")

        # 2) TreeChoppingAction records route_style / trees_chopped / stop_reason
        fake_tc_res = tc_mod.TreeChoppingResult(True, 7, 42, 1, "route_end")
        with (
            patch.object(reg_mod, "emit_event") as emit,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch.object(tc_mod, "Runtime", return_value=SimpleNamespace(log=lambda *a, **kw: None, _foreground_input=lambda: object())),
            patch.object(tc_mod, "display_profile", return_value=None),
            patch.object(tc_mod, "TreeChoppingVision", return_value=object()),
            patch.object(tc_mod, "DialogueDetector", return_value=object()),
            patch.object(tc_mod, "NetworkReconnectGuard", SimpleNamespace(from_context=lambda *a, **kw: object())),
            patch.object(tc_mod, "run_tree_chopping_loop", return_value=fake_tc_res),
        ):
            argv = SimpleNamespace(node_name="Obsyc_TreeChopping", custom_action_param={"route_style": "line"})
            ok = tc_mod.TreeChoppingAction().run(context=context, argv=argv)
        self.assertTrue(ok)
        tc_m = emit.call_args.args[1]["metrics"]
        self.assertEqual((tc_m["route_style"], tc_m["trees_chopped"], tc_m["grid_steps"], tc_m["stop_reason"]), ("line", 7, 42, "route_end"))

        # 3) InlandLakeFishingAction records mode="inland_lake" + stop_reason when rod equip fails
        adapter = SimpleNamespace(release=lambda: None, bindings={"forward": "w"})
        runtime = SimpleNamespace(
            stopped=False,
            controller=None,
            display_profile=il_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            _foreground_input=lambda: adapter,
            log=lambda *a, **kw: None,
        )
        fake_tracker = SimpleNamespace(finish=lambda **kw: True, fish_rarity={})
        with (
            patch.object(reg_mod, "emit_event") as emit,
            patch.object(reg_mod, "emit_env_profile_once"),
            patch.object(il_mod, "Runtime", return_value=runtime),
            patch.object(il_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True)),
            patch.object(il_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(il_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(il_mod, "DialogueDetector", return_value=object()),
            patch.object(il_mod, "NetworkReconnectGuard", SimpleNamespace(from_context=lambda *a, **kw: object())),
            patch.object(il_mod, "get_inland_segmenter", return_value=None),
            patch.object(il_mod, "get_fish_detector", return_value=object()),
            patch.object(il_mod, "FishingSessionTracker", return_value=fake_tracker),
            patch.object(il_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: False)),
            patch.object(il_mod, "ensure_fishing_rod_equipped", return_value=False),
        ):
            argv = SimpleNamespace(node_name="Obsyc_InlandLakeFishing", custom_action_param={})
            ok = il_mod.InlandLakeFishingAction().run(context=context, argv=argv)
        self.assertFalse(ok)
        il_m = emit.call_args.args[1]["metrics"]
        self.assertEqual(il_m["mode"], "inland_lake")
        self.assertEqual(il_m["stop_reason"], "rod_equip_failed")
        self.assertEqual(il_m["patrol_strategy"], "white_line")
        self.assertFalse(il_m["knock_sound_gate"])
        self.assertEqual(il_m["line_model"], "cv")
        self.assertEqual(il_m["seg_backend"], "cv")

    def test_inland_telemetry_reports_strategy_dimensions_and_fallback_ratio(self) -> None:
        from collections import Counter
        from types import SimpleNamespace
        from obsyc.agent.action import inland_lake_fishing as il_mod
        from obsyc.agent.time_budget import TimeBudget

        budget = TimeBudget()
        budget.add("patrol", 42.3)
        budget.add("aim", 18.6)
        budget.add("bite_wait", 55.0)
        budget.add("settle", 12.4)
        budget.add("reel", 31.2)
        counters = il_mod._SessionCounters(
            casts=12,
            catches=10,
            misses=2,
            miss_causes=Counter({"no_knock": 1, "bite_timeout": 1}),
        )
        runtime = SimpleNamespace(stopped=False)
        patrol = SimpleNamespace(grid_steps=15)

        with tm.telemetry_scope() as bag:
            il_mod._emit_inland_telemetry(
                counters,
                runtime=runtime,
                patrol=patrol,
                budget=budget,
                target_quality="all",
                cast_strategy_key="independent_reticle",
                patrol_strategy="water_edge",
                route_end_mode="turnaround",
                enable_sprint=True,
                line_model="v4",
                seg_backend="onnx",
                cast_aim_adaptive_predict=True,
                cast_aim_status={"source": "calibrated", "cal_s": 14.7},
                knock_sound_requested=True,
                knock_sound_active=True,
                water_plan_state={"plan_ticks": 40, "fallback_ticks": 6},
            )

        self.assertEqual(bag["patrol_strategy"], "water_edge")
        self.assertEqual(bag["cast_strategy"], "independent_reticle")
        self.assertTrue(bag["cast_aim_adaptive_predict"])
        self.assertEqual(bag["cast_aim_source"], "calibrated")
        self.assertEqual(bag["cast_aim_cal_s"], 14.7)
        self.assertTrue(bag["knock_sound_gate"])
        self.assertTrue(bag["knock_sound_active"])
        self.assertEqual(bag["water_edge_fallback_ratio"], 0.15)
        self.assertEqual(bag["water_edge_fallback_ticks"], 6)
        self.assertEqual(bag["reel_s"], 31.2)
        self.assertEqual(bag["miss_causes"], {"no_knock": 1, "bite_timeout": 1})
        self.assertNotIn("motion_lead", bag)

        with tm.telemetry_scope() as bag2:
            il_mod._emit_inland_telemetry(
                il_mod._SessionCounters(),
                runtime=runtime,
                patrol=patrol,
                budget=None,
                target_quality="gold_priority",
                cast_strategy_key="adaptive_flick",
                patrol_strategy="inner_bank",
                route_end_mode="turnaround",
                enable_sprint=False,
                line_model="v4",
                seg_backend="onnx",
                motion_lead=True,
                knock_sound_requested=False,
                water_plan_state={"plan_ticks": 10, "fallback_ticks": 2},
            )
        self.assertEqual(bag2["patrol_strategy"], "inner_bank")
        self.assertTrue(bag2["motion_lead"])
        self.assertFalse(bag2["knock_sound_gate"])
        self.assertNotIn("knock_sound_active", bag2)
        self.assertNotIn("water_edge_fallback_ratio", bag2)
        self.assertNotIn("cast_aim_source", bag2)

    def test_coastal_telemetry_extra_and_tracker_meta(self) -> None:
        from obsyc.agent.action import coastal_fishing as cf_mod
        from obsyc.agent.action import inland_lake_fishing as il_mod
        from obsyc.agent.time_budget import TimeBudget

        budget = TimeBudget()
        budget.add("bite_wait", 40.0)
        budget.add("settle", 8.5)
        budget.add("reel", 25.4)
        budget.add("eat", 6.2)
        budget.add("verify", 4.1)
        budget.add("pier", 11.3)

        extra = cf_mod._build_coastal_telemetry_extra(
            budget=budget,
            aim_s=19.84,
            cast_strategy_key="independent_reticle",
            motion_lead=False,
            cast_aim_adaptive_predict=True,
            cast_aim_status={"source": "cache"},
        )
        self.assertEqual(extra["aim_s"], 19.8)
        self.assertEqual(extra["bite_s"], 48.5)
        self.assertEqual(extra["reel_s"], 25.4)
        self.assertEqual(extra["eat_s"], 6.2)
        self.assertEqual(extra["verify_s"], 4.1)
        self.assertEqual(extra["pier_s"], 11.3)
        self.assertTrue(extra["cast_aim_adaptive_predict"])
        self.assertEqual(extra["cast_aim_source"], "cache")
        self.assertNotIn("cast_aim_cal_s", extra)
        self.assertNotIn("motion_lead", extra)

        flick_extra = cf_mod._build_coastal_telemetry_extra(
            budget=None,
            aim_s=0.0,
            cast_strategy_key="adaptive_flick",
            motion_lead=True,
            cast_aim_adaptive_predict=False,
            cast_aim_status={},
        )
        self.assertEqual(flick_extra, {"motion_lead": True})

        cf_meta = cf_mod._build_coastal_tracker_meta(
            target_quality="all",
            cast_strategy_key="adaptive_flick",
            obsyc_task_id=42,
            motion_lead=True,
            adaptive_predict=False,
        )
        self.assertTrue(cf_meta["motion_lead"])
        self.assertNotIn("cast_aim_adaptive_predict", cf_meta)

        il_meta = il_mod._build_inland_tracker_meta(
            target_quality="all",
            cast_strategy_key="independent_reticle",
            route_end_mode="turnaround",
            patrol_strategy="water_edge",
            active_line_model="v4",
            patrol_profile="line_contour_2d",
            obsyc_task_id=7,
            knock_sound_gate=True,
            motion_lead=False,
            adaptive_predict=True,
        )
        self.assertEqual(il_meta["patrol_strategy"], "water_edge")
        self.assertTrue(il_meta["knock_sound_gate"])
        self.assertTrue(il_meta["cast_aim_adaptive_predict"])
        self.assertNotIn("motion_lead", il_meta)

    def test_ensure_cast_aim_ready_records_calibration_source(self) -> None:
        from types import SimpleNamespace
        from obsyc.agent.action import cast_aim_mapping as mapping
        from obsyc.agent.cast_aim_calibration import CastAimGainStore
        from obsyc.agent.coastal_vision import CoastalAdaptiveTracker

        runtime = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *_a, **_kw: None,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            # 1) auto_calibrate=False -> builtin with no cal_s
            st_builtin: dict[str, object] = {}
            self.assertTrue(
                mapping.ensure_cast_aim_ready(
                    runtime,
                    None,
                    None,
                    None,
                    mode="pond",
                    tracker=CoastalAdaptiveTracker(),
                    auto_calibrate=False,
                    status_out=st_builtin,
                )
            )
            self.assertEqual(st_builtin, {"source": "builtin"})

            # 2) auto_calibrate=True & failed -> calibration_fallback with cal_s
            st_fb: dict[str, object] = {}
            clock = iter([100.0, 112.4])
            with (
                patch.object(mapping, "run_cast_aim_calibration", return_value=SimpleNamespace(succeeded=False, result=None)),
                patch.object(mapping.task_time, "monotonic", side_effect=lambda: next(clock)),
            ):
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime,
                        None,
                        None,
                        None,
                        mode="pond",
                        tracker=CoastalAdaptiveTracker(),
                        auto_calibrate=True,
                        status_out=st_fb,
                    )
                )
            self.assertEqual(st_fb, {"source": "calibration_fallback", "cal_s": 12.4})

            # 3) auto_calibrate=True & succeeded -> calibrated with cal_s
            st_cal: dict[str, object] = {}
            clock2 = iter([200.0, 218.2])
            with (
                patch.object(mapping, "run_cast_aim_calibration", return_value=SimpleNamespace(succeeded=True, result=None)),
                patch.object(mapping.task_time, "monotonic", side_effect=lambda: next(clock2)),
            ):
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime,
                        None,
                        None,
                        None,
                        mode="pond",
                        tracker=CoastalAdaptiveTracker(),
                        auto_calibrate=True,
                        status_out=st_cal,
                    )
                )
            self.assertEqual(st_cal, {"source": "calibrated", "cal_s": 18.2})

            # 4) complete cache -> cache with no cal_s
            CastAimGainStore("pond", (1280, 720)).save((5.5, 7.0))
            st_cache: dict[str, object] = {}
            self.assertTrue(
                mapping.ensure_cast_aim_ready(
                    runtime,
                    None,
                    None,
                    None,
                    mode="pond",
                    tracker=CoastalAdaptiveTracker(),
                    auto_calibrate=True,
                    status_out=st_cache,
                )
            )
            self.assertEqual(st_cache, {"source": "cache"})


if __name__ == "__main__":
    unittest.main()
