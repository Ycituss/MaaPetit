"""Offline tests for the pond auto-fishing whitelisted planet-visit approval feature."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent.action import inland_lake_fishing as ilf
from obsyc.agent.action.inland import overlays as ov
from obsyc.agent import fishing_shared as fs
from obsyc.agent.stamina import StaminaReady
from obsyc.agent.passive_poll import has_passive_frame_poll, poll_passive_frame
from obsyc.agent.visit_request import (
    VisitRequest,
    detect_visit_request,
    has_visit_whitelist,
    match_visit_whitelist,
    normalize_visit_nickname,
    parse_visit_whitelist,
    read_visit_request_nickname,
)


def _request_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Synthetic 1280x720 frame reproducing the measured cream capsule and buttons."""
    frame = np.full((height, width, 3), (90, 140, 80), dtype=np.uint8)
    sx, sy = width / 1280.0, height / 720.0
    left = int(round(873 * sx))
    right = int(round(1277 * sx))
    top = int(round(147 * sy))
    bottom = int(round(253 * sy))
    cv2.rectangle(frame, (left, top), (right, bottom), (214, 233, 232), -1)
    radius_x = max(3, int(round(30 * sx)))
    radius_y = max(3, int(round(30 * sy)))
    cv2.ellipse(
        frame, (int(round(1163 * sx)), int(round(200 * sy))), (radius_x, radius_y),
        0, 0, 360, (184, 175, 163), -1,
    )
    cv2.ellipse(
        frame, (int(round(1237 * sx)), int(round(200 * sy))), (radius_x, radius_y),
        0, 0, 360, (92, 192, 226), -1,
    )
    return frame


def _clean_frame() -> np.ndarray:
    return np.full((720, 1280, 3), (90, 140, 80), dtype=np.uint8)


class VisitRequestDetectionTests(unittest.TestCase):
    def test_detects_buttons_and_nickname_box(self) -> None:
        frame = _request_frame()
        request = detect_visit_request(frame)
        self.assertIsNotNone(request)
        assert request is not None
        self.assertLessEqual(abs(request.accept_point[0] - 1237), 3)
        self.assertLessEqual(abs(request.accept_point[1] - 200), 3)
        self.assertLessEqual(abs(request.decline_point[0] - 1163), 3)
        self.assertLessEqual(abs(request.decline_point[1] - 200), 3)
        x, y, w, h = request.nickname_box
        self.assertGreater(w, 30)
        self.assertGreater(h, 5)
        self.assertTrue(0 <= x < 1280 and 0 <= y < 720)

    def test_no_popup_or_blank_frame_returns_none(self) -> None:
        self.assertIsNone(detect_visit_request(_clean_frame()))
        self.assertIsNone(detect_visit_request(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(detect_visit_request(np.zeros((40, 40, 3), dtype=np.uint8)))

    def test_incoming_friend_call_is_not_a_visit_request(self) -> None:
        frame = np.full((720, 1280, 3), (100, 90, 40), dtype=np.uint8)
        frame[120:202, 884:1237] = (232, 240, 246)
        cv2.circle(frame, (1146, 160), 18, (60, 68, 232), -1)
        cv2.circle(frame, (1204, 160), 18, (60, 196, 120), -1)
        self.assertIsNone(detect_visit_request(frame))

    def test_nickname_box_uses_measured_disk_width_at_16_10(self) -> None:
        # A 16:10 normalized frame has full-width buttons and compressed height:
        # the crop must follow the measured button width, not scale by diameter twice.
        frame = np.full((720, 1280, 3), (90, 140, 80), dtype=np.uint8)
        cv2.rectangle(frame, (900, 150), (1276, 250), (214, 233, 232), -1)
        cv2.ellipse(frame, (1120, 200), (34, 27), 0, 0, 360, (184, 175, 163), -1)
        cv2.ellipse(frame, (1220, 200), (34, 27), 0, 0, 360, (92, 192, 226), -1)
        request = detect_visit_request(frame)
        self.assertIsNotNone(request)
        assert request is not None
        x, _y, w, _h = request.nickname_box
        grey_cx = request.decline_point[0]
        # The measured button width is ~68 px; the old double-scaled formula
        # would pull the left edge another ~10% to the right.
        self.assertLessEqual(abs((grey_cx - x) - 3.6 * 68), 5)
        self.assertGreater(w, 150)

    def test_nickname_box_scales_with_frame_1080p(self) -> None:
        frame = _request_frame(1920, 1080)
        request = detect_visit_request(frame)
        self.assertIsNotNone(request)
        assert request is not None
        x, y, w, h = request.nickname_box
        self.assertGreater(w, 60)
        self.assertGreater(h, 8)
        self.assertTrue(0 <= x < 1920 and 0 <= y < 1080)

    def test_ultrawide_normalized_capsule_is_still_detected(self) -> None:
        # On ultrawide the normalized frame squeezes the right-anchored capsule horizontally.
        frame = _clean_frame()
        cv2.rectangle(frame, (975, 163), (1278, 266), (214, 233, 232), -1)
        cv2.ellipse(frame, (1191, 214), (22, 29), 0, 0, 360, (184, 175, 163), -1)
        cv2.ellipse(frame, (1247, 214), (22, 29), 0, 0, 360, (92, 192, 226), -1)
        request = detect_visit_request(frame)
        self.assertIsNotNone(request)
        assert request is not None
        self.assertGreater(request.accept_point[0], 1200)
        self.assertLess(request.capsule_box[2], 404)


class VisitWhitelistTests(unittest.TestCase):
    def test_parse_separators_dedup_and_normalize(self) -> None:
        parsed = parse_visit_whitelist("小明; TestUser；小明;； alice ;  bob")
        self.assertEqual(parsed, ("小明", "testuser", "alice", "bob"))
        self.assertEqual(parse_visit_whitelist(""), ())
        self.assertEqual(parse_visit_whitelist(None), ())

    def test_only_semicolons_split_nicknames(self) -> None:
        self.assertEqual(parse_visit_whitelist("   "), ())
        self.assertEqual(parse_visit_whitelist(" ; ； "), ())
        self.assertEqual(parse_visit_whitelist("小明,TestUser Alice"), ("小明,testuseralice",))
        self.assertEqual(parse_visit_whitelist("小明、TestUser"), ("小明、testuser",))

    def test_has_whitelist_ignores_separators_only(self) -> None:
        self.assertFalse(has_visit_whitelist(""))
        self.assertFalse(has_visit_whitelist(" ; ； "))
        self.assertTrue(has_visit_whitelist("小明;TestUser"))
        self.assertTrue(has_visit_whitelist(" ; 小明 "))

    def test_exact_match_only_and_empty_warns_never_approves(self) -> None:
        self.assertTrue(match_visit_whitelist("小明", "小明;TestUser"))
        self.assertTrue(match_visit_whitelist("TestUser", "小明;testuser"))
        self.assertFalse(match_visit_whitelist("小明2", "小明"))
        self.assertFalse(match_visit_whitelist("", "小明"))
        self.assertFalse(match_visit_whitelist("小明", ""))
        self.assertEqual(normalize_visit_nickname(" TestUser "), "testuser")


class VisitNicknameReadTests(unittest.TestCase):
    def _frame(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (90, 140, 80), dtype=np.uint8)
        frame[168:193, 950:1070] = (255, 255, 255)
        cv2.putText(frame, "TEST", (960, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        return frame

    def test_reads_nickname_from_crop_and_normalizes(self) -> None:
        from obsyc.agent import local_ocr

        request = VisitRequest(
            capsule_box=(873, 147, 404, 106),
            accept_point=(1237, 200),
            decline_point=(1163, 200),
            nickname_box=(950, 168, 120, 25),
        )
        with patch.object(local_ocr, "read_line_label", return_value="Test User") as reader:
            nickname = read_visit_request_nickname(self._frame(), request)
        self.assertEqual(nickname, "testuser")
        reader.assert_called_once()
        crop = reader.call_args.args[0]
        self.assertEqual(crop.shape[:2], (25, 120))

    def test_unreadable_nickname_returns_empty_string(self) -> None:
        from obsyc.agent import local_ocr

        request = VisitRequest(
            capsule_box=(873, 147, 404, 106),
            accept_point=(1237, 200),
            decline_point=(1163, 200),
            nickname_box=(950, 168, 120, 25),
        )
        with patch.object(local_ocr, "read_line_label", return_value=""):
            self.assertEqual(read_visit_request_nickname(self._frame(), request), "")
        tiny = VisitRequest((0, 0, 1, 1), (0, 0), (0, 0), (0, 0, 1, 1))
        self.assertEqual(read_visit_request_nickname(self._frame(), tiny), "")


class _GuardRuntimeStub:
    stopped = False
    capture_vertical_scale = 1.0
    controller = None

    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.clicks: list[tuple[int, int, bool]] = []
        self.logs: list[str] = []
        self.sleeps: list[float] = []

    def capture(self) -> np.ndarray:
        return self._frame

    def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
        del post_delay
        self.clicks.append((int(x), int(y), bool(hold_alt)))
        return True

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def press_key(self, _key, *, post_delay: float = 0.0) -> bool:
        del post_delay
        return True

    def log(self, message: str, **_kwargs) -> None:
        self.logs.append(message)

    def find_text(self, *_a, **_kw):
        return None

    def ocr(self, **_kw):
        return []


class _AdapterStub:
    def __init__(self) -> None:
        self.bindings = SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57))

    def foreground(self) -> bool:
        return True

    def release_key(self, _code: int) -> None:
        return None

    def release_mouse(self, _code: int) -> None:
        return None


class _VisionStub:
    bite_ready = True
    tool_tab_ready = False
    rod_action_ready = False

    def is_tool_visible(self, *_a, **_kw) -> bool:
        return True

    def is_fishing_rod_equipped(self, *_a, **_kw) -> bool:
        return True


class _DialogueStub:
    def detect(self, _frame):
        return None


class _NetworkStub:
    def check_and_recover(self, _runtime, frame, **_kwargs):
        from obsyc.agent.network_recovery import NetworkOk

        return NetworkOk(frame=frame)


class PatrolVisitApprovalGuardTests(unittest.TestCase):
    def _run(
        self, runtime, frame, state, *, auto_accept=True, whitelist="小明",
        now=100.0, nickname="小明", request=VisitRequest(
            capsule_box=(873, 147, 404, 106),
            accept_point=(1237, 200),
            decline_point=(1163, 200),
            nickname_box=(950, 168, 120, 25),
        ),
    ):
        adapter = _AdapterStub()
        patrol = SimpleNamespace(
            walking=True,
            jump=None,
            stop_walk=lambda _ad: None,
            sync_sprint=lambda *_a, **_kw: False,
            restore_pitch_quick=lambda *_a, **_kw: None,
        )
        with (
            patch.object(ov, "detect_visit_request", return_value=request),
            patch.object(ov, "read_visit_request_nickname", return_value=nickname),
            patch.object(ilf.task_time, "monotonic", return_value=now),
            patch.object(ilf, "ensure_stamina", return_value=StaminaReady(frame=frame)),
        ):
            return ov._guard_patrol_frame(
                runtime, adapter, patrol, frame,
                f_vision=_VisionStub(), fd_vision=SimpleNamespace(ready=False),
                detector=_DialogueStub(), net_guard=_NetworkStub(),
                counters=ilf._SessionCounters(), skip_zones=[], auto_eat=False,
                popup_state=state, auto_accept_visit=auto_accept, visit_whitelist=whitelist,
            )

    def test_requires_two_fresh_matching_reads_before_alt_click(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        status, _ = self._run(runtime, runtime._frame, state, now=100.0)
        self.assertEqual(status, "ok")
        self.assertEqual(runtime.clicks, [])
        self.assertEqual(state.visit_request_nickname, "小明")
        status, _ = self._run(runtime, runtime._frame, state, now=101.2)
        self.assertEqual(status, "continue")
        self.assertEqual(runtime.clicks, [(1237, 200, True)])

    def test_clicked_popup_is_not_approved_twice_while_it_lingers(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        self._run(runtime, runtime._frame, state, now=100.0)
        self._run(runtime, runtime._frame, state, now=101.2)
        self.assertEqual(runtime.clicks, [(1237, 200, True)])
        self._run(runtime, runtime._frame, state, now=102.4)
        self._run(runtime, runtime._frame, state, now=103.6)
        self.assertEqual(runtime.clicks, [(1237, 200, True)])

    def test_unreadable_nickname_never_clicks(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        for now in (100.0, 101.2, 102.4):
            status, _ = self._run(runtime, runtime._frame, state, now=now, nickname="")
            self.assertEqual(status, "ok")
            self.assertEqual(state.visit_request_nickname, "")
        self.assertEqual(runtime.clicks, [])

    def test_pending_confirmation_expires_when_popup_vanishes(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        self._run(runtime, runtime._frame, state, now=100.0)
        self.assertEqual(state.visit_request_nickname, "小明")
        self._run(runtime, runtime._frame, state, now=101.2, request=None)
        self.assertEqual(state.visit_request_nickname, "")
        self.assertEqual(runtime.clicks, [])

    def test_non_whitelisted_request_never_clicks(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        for now in (100.0, 101.2, 102.4):
            status, _ = self._run(runtime, runtime._frame, state, now=now, nickname="陌生人")
            self.assertEqual(status, "ok")
        self.assertEqual(runtime.clicks, [])

    def test_disabled_option_never_checks_or_clicks(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        with patch.object(ov, "detect_visit_request") as detect:
            self._run(runtime, runtime._frame, state, auto_accept=False, now=100.0)
            detect.assert_not_called()
        self.assertEqual(runtime.clicks, [])

    def test_empty_whitelist_never_even_checks_the_popup(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        for whitelist in ("", " ", " ; ；", ";", "；"):
            with patch.object(ov, "_handle_visit_request", wraps=ov._handle_visit_request) as handled:
                self._run(runtime, runtime._frame, state, whitelist=whitelist, now=100.0)
                handled.assert_not_called()
            self.assertEqual(runtime.clicks, [])

    def test_new_request_with_different_nickname_resets_confirmation(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        self._run(runtime, runtime._frame, state, now=100.0, nickname="小明")
        status, _ = self._run(
            runtime, runtime._frame, state, whitelist="TestUser", now=101.2, nickname="TestUser",
        )
        self.assertEqual(status, "ok")
        self.assertEqual(runtime.clicks, [])
        status, _ = self._run(
            runtime, runtime._frame, state, whitelist="TestUser", now=102.4, nickname="TestUser",
        )
        self.assertEqual(status, "continue")
        self.assertEqual(runtime.clicks, [(1237, 200, True)])


class VisitRequestPhaseHookTests(unittest.TestCase):
    """The watcher is attached per pond run and reused from LMB-free capture points."""

    def test_no_watcher_is_a_silent_noop(self) -> None:
        self.assertFalse(has_passive_frame_poll(SimpleNamespace()))
        self.assertFalse(
            poll_passive_frame(SimpleNamespace(passive_frame_poll="not callable"), _clean_frame()),
        )

    def test_passive_watcher_receives_the_frame_and_reports_handled(self) -> None:
        calls: list[object] = []
        frame = _clean_frame()

        def watcher(img):
            calls.append(img)
            return True

        runtime = SimpleNamespace(passive_frame_poll=watcher)
        self.assertTrue(poll_passive_frame(runtime, frame))
        self.assertEqual(calls, [frame])

    def test_runtime_poll_passive_frame_defaults_to_false(self) -> None:
        from obsyc.agent.daily.runtime import Runtime

        runtime = Runtime.__new__(Runtime)
        runtime.passive_frame_poll = None
        self.assertFalse(runtime.poll_passive_frame(_clean_frame()))

        calls: list[object] = []
        runtime.passive_frame_poll = lambda frame: calls.append(frame) or True
        self.assertTrue(runtime.poll_passive_frame(_clean_frame()))
        self.assertEqual(len(calls), 1)

    def test_request_seen_while_lmb_is_held_clicks_at_the_next_safe_frame(self) -> None:
        runtime = _GuardRuntimeStub(_request_frame())
        state = ilf._PatrolPopupState()
        with (
            patch.object(ov, "detect_visit_request", return_value=VisitRequest(
                capsule_box=(873, 147, 404, 106),
                accept_point=(1237, 200),
                decline_point=(1163, 200),
                nickname_box=(950, 168, 120, 25),
            )),
            patch.object(ov, "read_visit_request_nickname", return_value="小明"),
        ):
            first = ov._handle_visit_request(
                runtime, runtime._frame, state,
                auto_accept_visit=True, visit_whitelist="小明", now=100.0,
            )
            second = ov._handle_visit_request(
                runtime, runtime._frame, state,
                auto_accept_visit=True, visit_whitelist="小明", now=101.2,
            )
            self.assertEqual((first, second), ("pending", "clicked"))
            self.assertEqual(runtime.clicks, [(1237, 200, True)])
            latched = ov._handle_visit_request(
                runtime, runtime._frame, state,
                auto_accept_visit=True, visit_whitelist="小明", now=103.6,
            )
            self.assertEqual(latched, "latched")
            self.assertEqual(runtime.clicks, [(1237, 200, True)])

    def test_wait_for_bite_polls_the_watcher_and_continues_after_approval(self) -> None:
        first, second = _clean_frame(), _clean_frame()
        runtime = SimpleNamespace(
            stopped=False,
            frames=[first, second],
            sleeps=[],
            logs=[],
        )
        runtime.capture = lambda: runtime.frames.pop(0) if runtime.frames else second
        runtime.sleep = runtime.sleeps.append
        runtime.log = lambda *a, **kw: runtime.logs.append(a)
        calls: list[bool] = []

        def watcher(img):
            calls.append(True)
            # The first (pre-click) frame must not also be treated as a bite frame.
            return len(calls) == 1

        runtime.passive_frame_poll = watcher
        bite = SimpleNamespace(scale=1.0)
        vision = SimpleNamespace(
            tool_tab_ready=False,
            rod_action_ready=False,
            detect_bite=lambda img: bite if img is second else None,
        )
        detector = SimpleNamespace(detect=lambda _img: None)
        result = fs.wait_for_bite(
            runtime, _AdapterStub(), vision, detector, SimpleNamespace(ready=False),
            initial_frame=first, bite_timeout=20.0,
        )
        # The watcher ran after the first frame's bite check; that frame requested a
        # click, so the watcher's next frame (not the pre-click one) saw the bite.
        self.assertEqual(calls, [True])
        self.assertIsInstance(result, fs.BiteDetected)
        self.assertIs(result.frame, second)


class VisitOptionWiringTests(unittest.TestCase):
    def _fishing(self) -> dict:
        path = Path(__file__).resolve().parents[1] / "tasks" / "Fishing.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_switch_is_task_option_default_off_and_opens_whitelist(self) -> None:
        config = self._fishing()
        task = next(item for item in config["task"] if item["name"] == "fishing_inland_lake")
        self.assertIn("InlandLakeFishing_AutoAcceptVisit", task["option"])
        self.assertNotIn("InlandLakeFishing_VisitWhitelist", task["option"])
        switch = config["option"]["InlandLakeFishing_AutoAcceptVisit"]
        self.assertEqual(switch["default_case"], "No")
        cases = {case["name"]: case for case in switch["cases"]}
        self.assertEqual(cases["Yes"]["option"], ["InlandLakeFishing_VisitWhitelist"])
        self.assertIs(
            cases["Yes"]["pipeline_override"]["Obsyc_InlandLakeFishing"]
            ["custom_action_param"]["auto_accept_visit"],
            True,
        )
        self.assertIs(
            cases["No"]["pipeline_override"]["Obsyc_InlandLakeFishing"]
            ["custom_action_param"]["auto_accept_visit"],
            False,
        )

    def test_whitelist_input_forwards_keywords(self) -> None:
        option = self._fishing()["option"]["InlandLakeFishing_VisitWhitelist"]
        self.assertEqual(option["inputs"][0]["name"], "keywords")
        self.assertEqual(
            option["pipeline_override"]["Obsyc_InlandLakeFishing"]
            ["custom_action_param"]["visit_whitelist"],
            "{keywords}",
        )
        self.assertEqual(
            option["inputs"][0]["placeholder"],
            "$option.InlandLakeFishing_VisitWhitelist.input.keywords.placeholder",
        )

    def test_whitelist_has_one_help_tip_and_placeholder(self) -> None:
        option = self._fishing()["option"]["InlandLakeFishing_VisitWhitelist"]
        self.assertNotIn("description", option["inputs"][0])
        self.assertTrue(option.get("description"))
        root = Path(__file__).resolve().parents[1] / "resource" / "i18n"
        for locale in ("zh_cn.json", "en_us.json"):
            strings = json.loads((root / locale).read_text(encoding="utf-8"))
            with self.subTest(locale=locale):
                self.assertIn(
                    "option.InlandLakeFishing_VisitWhitelist.input.keywords.placeholder", strings
                )
                self.assertNotIn(
                    "option.InlandLakeFishing_VisitWhitelist.input.keywords.description", strings
                )

    def test_both_locales_define_every_new_option_string(self) -> None:
        root = Path(__file__).resolve().parents[1] / "resource" / "i18n"
        keys = {
            "option.InlandLakeFishing_AutoAcceptVisit.label",
            "option.InlandLakeFishing_AutoAcceptVisit.description",
            "option.InlandLakeFishing_VisitWhitelist.label",
            "option.InlandLakeFishing_VisitWhitelist.description",
            "option.InlandLakeFishing_VisitWhitelist.input.keywords.label",
            "option.InlandLakeFishing_VisitWhitelist.input.keywords.placeholder",
        }
        for locale in ("zh_cn.json", "en_us.json"):
            strings = json.loads((root / locale).read_text(encoding="utf-8"))
            with self.subTest(locale=locale):
                self.assertTrue(keys <= strings.keys())


if __name__ == "__main__":
    unittest.main()
