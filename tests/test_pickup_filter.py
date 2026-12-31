"""Offline regression tests for resident auto-pickup sub-toggles & blacklist/whitelist filtering."""
from __future__ import annotations

import unittest

import numpy as np

from obsyc.agent.action.assist.kinds.pickup import Pickup
from obsyc.agent.action.assist.pickup_prompt import (
    DEFAULT_PICKUP_EXACT_LABELS,
    HOLD_SECONDS,
    PICKUP_LABEL_HARVEST,
    PICKUP_LABEL_OPEN,
    PICKUP_LABEL_PICK,
    PICKUP_LABEL_SNOWBALL,
    PickupDetector,
    parse_pickup_keywords,
)
from obsyc.agent.daily.runtime import OCRHit


class _FakeRuntime:
    def __init__(self, hits: list[OCRHit]) -> None:
        self._hits = hits
        self.ocr_calls = 0

    def ocr(self, *, roi=None, frame=None):  # noqa: ANN001, ANN201
        self.ocr_calls += 1
        return list(self._hits)


def _draw_f_and_pickup_frame(
    detector: PickupDetector,
    *,
    bg_bgr: tuple[int, int, int] = (51, 136, 72),
    include_pickup_tpl: bool = True,
    trailing_text_ink: bool = False,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
    f_tpl = detector._f_tpl
    p_tpl = detector._pickup_tpl
    assert f_tpl is not None and p_tpl is not None
    canvas[437 : 437 + f_tpl.shape[0], 842 : 842 + f_tpl.shape[1]] = f_tpl
    if include_pickup_tpl:
        canvas[428 : 428 + p_tpl.shape[0], 881 : 881 + p_tpl.shape[1]] = p_tpl
        if trailing_text_ink:
            # Extend charcoal pill background to the right of `拾取` and paint cream text strokes.
            canvas[429 : 428 + p_tpl.shape[0] - 1, 939:1005] = (43, 46, 54)
            canvas[436:454, 946:960] = (205, 220, 225)
    return canvas


class TestPickupFilter(unittest.TestCase):
    def test_parse_pickup_keywords_delimiters_and_dedup(self) -> None:
        parsed = parse_pickup_keywords("拾取雪球, 采摘、拾取雪球； 清扫  打开")
        self.assertEqual(parsed, ("拾取雪球", "采摘", "清扫", "打开"))
        self.assertEqual(parse_pickup_keywords(""), ())
        self.assertEqual(parse_pickup_keywords(None), ())

    def test_default_exact_pick_rejects_snowball_harvest_and_non_pickup(self) -> None:
        detector = PickupDetector(exact_labels=DEFAULT_PICKUP_EXACT_LABELS)
        self.assertTrue(detector.is_whitelisted("拾取"))
        self.assertFalse(detector.is_whitelisted("拾取雪球"))
        self.assertFalse(detector.is_whitelisted("拾取 · 雪球"))
        self.assertFalse(detector.is_whitelisted("拾取铃铛"))
        self.assertFalse(detector.is_whitelisted("采摘"))
        self.assertFalse(detector.is_whitelisted("（长按）抱收"))
        self.assertFalse(detector.is_whitelisted("打开"))
        self.assertFalse(detector.is_whitelisted("交谈"))
        self.assertFalse(detector.is_whitelisted("坐下"))
        self.assertFalse(detector.is_whitelisted("查看"))

    def test_sub_toggles_enable_harvest_and_snowball_independently(self) -> None:
        harvest_only = PickupDetector(exact_labels=(PICKUP_LABEL_HARVEST,))
        self.assertFalse(harvest_only.is_whitelisted("拾取"))
        self.assertTrue(harvest_only.is_whitelisted("采摘"))
        self.assertFalse(harvest_only.is_whitelisted("拾取雪球"))

        with_snowball = PickupDetector(
            exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_SNOWBALL),
        )
        self.assertTrue(with_snowball.is_whitelisted("拾取"))
        self.assertTrue(with_snowball.is_whitelisted("拾取雪球"))
        self.assertTrue(with_snowball.is_whitelisted("拾取 · 雪球"))
        self.assertFalse(with_snowball.is_whitelisted("采摘"))
        self.assertFalse(with_snowball.is_whitelisted("打开"))

        with_open = PickupDetector(
            exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_OPEN),
        )
        self.assertTrue(with_open.is_whitelisted("打开"))
        self.assertFalse(with_open.is_whitelisted("打开冰箱"))
        self.assertFalse(with_open.is_whitelisted("打开衣柜"))
        self.assertFalse(with_open.is_whitelisted("采摘"))

        with_open_blocked = PickupDetector(
            exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_OPEN),
            blacklist="打开",
        )
        self.assertFalse(with_open_blocked.is_whitelisted("打开"))
        self.assertTrue(with_open_blocked.is_whitelisted("拾取"))

    def test_blacklist_overrides_sub_toggles_and_whitelist(self) -> None:
        detector = PickupDetector(
            exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_HARVEST),
            blacklist="拾取, 打开冰箱",
            extra_whitelist="打开, 拾取铃铛",
        )
        self.assertFalse(detector.is_whitelisted("拾取"))
        self.assertFalse(detector.is_whitelisted("拾取铃铛"))
        self.assertTrue(detector.is_whitelisted("采摘"))
        self.assertTrue(detector.is_whitelisted("打开"))
        self.assertFalse(detector.is_whitelisted("打开冰箱"))

    def test_interact_f_template_is_background_invariant_and_respects_pick_toggle(self) -> None:
        detector = PickupDetector(exact_labels=(PICKUP_LABEL_PICK,))
        self.assertIsNotNone(detector._f_tpl)
        self.assertIsNotNone(detector._pickup_tpl)
        f_tpl = detector._f_tpl
        # Every pixel of interact_f.png must be pure charcoal keycap or cream "F" (no green grass rim).
        g_minus_r = f_tpl[:, :, 1].astype(np.int16) - f_tpl[:, :, 2].astype(np.int16)
        self.assertLessEqual(int(g_minus_r.max()), 5)

        for bg_bgr in ((215, 225, 222), (51, 136, 72), (22, 24, 34), (250, 250, 250)):
            canvas = _draw_f_and_pickup_frame(detector, bg_bgr=bg_bgr)
            hit = detector.detect(canvas)
            self.assertIsNotNone(hit, f"expected pickup hit on background {bg_bgr}")
            self.assertEqual(hit.kind, "template")
            self.assertEqual(hit.label, PICKUP_LABEL_PICK)

        # Turning off standard pickup suppresses the fast template path.
        detector.configure_filter(exact_labels=(PICKUP_LABEL_HARVEST,))
        canvas = _draw_f_and_pickup_frame(detector)
        self.assertIsNone(detector.detect(canvas))

    def test_trailing_pill_text_skips_fast_path_and_blocks_split_snowball_ocr(self) -> None:
        detector = PickupDetector(exact_labels=(PICKUP_LABEL_PICK,))
        canvas = _draw_f_and_pickup_frame(detector, trailing_text_ink=True)
        # Even with empty blacklist and split OCR tokens ["拾取", "雪球"], must not trigger as bare "拾取".
        rt_split = _FakeRuntime([
            OCRHit("拾取", (882, 434, 38, 22)),
            OCRHit("雪球", (922, 434, 38, 22)),
        ])
        self.assertIsNone(detector.detect(canvas, runtime=rt_split))
        self.assertEqual(rt_split.ocr_calls, 1)

        # Enabling snowball sub-toggle accepts the exact combined label.
        detector.configure_filter(exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_SNOWBALL))
        hit = detector.detect(canvas, runtime=rt_split)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.kind, "ocr")
        self.assertEqual(hit.label, PICKUP_LABEL_SNOWBALL)

    def test_ocr_extracts_harvest_ignoring_distant_background_text(self) -> None:
        detector = PickupDetector(exact_labels=(PICKUP_LABEL_HARVEST,))
        canvas = _draw_f_and_pickup_frame(detector, include_pickup_tpl=False)
        rt = _FakeRuntime([
            OCRHit("采摘", (882, 434, 38, 22)),
            OCRHit("莫白", (1010, 434, 36, 22)),
        ])
        hit = detector.detect(canvas, runtime=rt)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.kind, "ocr")
        self.assertEqual(hit.label, PICKUP_LABEL_HARVEST)

    def test_ocr_extracts_exact_open_for_chest_and_rejects_compound_furniture_prompt(self) -> None:
        detector = PickupDetector(exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_OPEN))
        canvas = _draw_f_and_pickup_frame(detector, include_pickup_tpl=False)

        rt_chest = _FakeRuntime([
            OCRHit("打开", (882, 434, 38, 22)),
            OCRHit("莫白", (1010, 434, 36, 22)),
        ])
        hit = detector.detect(canvas, runtime=rt_chest)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.kind, "ocr")
        self.assertEqual(hit.label, PICKUP_LABEL_OPEN)

        # Compound prompt `[F] 打开冰箱` must NOT match exact-only `AssistPickupAllowOpen`.
        rt_fridge = _FakeRuntime([
            OCRHit("打开", (882, 434, 38, 22)),
            OCRHit("冰箱", (922, 434, 38, 22)),
        ])
        self.assertIsNone(detector.detect(canvas, runtime=rt_fridge))

    def test_pickup_filter_config_and_exploration_schema_wire_allow_open(self) -> None:
        import json
        from pathlib import Path
        from unittest import mock

        def looks_for(chosen: dict[str, object]) -> tuple[tuple[str, ...], ...]:
            hands = mock.Mock(settings=lambda _node: chosen, capture_horizontal_scale=1.0)
            detector = Pickup(mock.Mock(hands=hands)).detector
            return detector.exact_labels, detector.blacklist, detector.extra_whitelist

        self.assertEqual(looks_for({}), ((PICKUP_LABEL_PICK,), (), ()))
        self.assertEqual(looks_for({"allow_pick": True, "allow_open": True})[0], (PICKUP_LABEL_PICK, PICKUP_LABEL_OPEN))

        root = Path(__file__).resolve().parents[1]
        tasks = json.loads((root / "tasks" / "Exploration.json").read_text(encoding="utf-8-sig"))
        pipeline = json.loads((root / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8-sig"))
        self.assertIn("AssistPickupAllowOpen", tasks["global_option"])
        self.assertIn("AssistPickupAllowOpen", tasks["option"])
        self.assertEqual(tasks["option"]["AssistPickupAllowOpen"]["default_case"], "No")
        pickup_setting = next(s for s in tasks["setting"] if s["name"] == "pickup_assist")
        self.assertIn("AssistPickupAllowOpen", pickup_setting["option"])
        self.assertIn("allow_open", pipeline["Obsyc_Assist_PickupFilter"]["custom_action_param"])
        self.assertFalse(pipeline["Obsyc_Assist_PickupFilter"]["custom_action_param"]["allow_open"])




class TestPickupModes(unittest.TestCase):
    """Tests for scene-selectable auto-pickup modes (tap / hold / step_forward)."""

    def _make_pickup(
        self,
        mode_param: str | None = None,
        *,
        down_ok: bool = True,
        down_wait_error: Exception | None = None,
        up_ok: bool = True,
        up_wait_error: Exception | None = None,
        linux: bool = False,
    ):
        import types
        from unittest import mock
        from obsyc.agent.action.assist.hands import Hands
        from obsyc.agent.game_keys import GameKeys
        from obsyc.agent.navigation.controller import (
            LinuxForegroundInput,
            Win32ForegroundInput,
        )

        now = [0.0]
        events: list[tuple[float, str, int]] = []

        class _Job:
            def __init__(self, ok: bool = True, err: Exception | None = None) -> None:
                self.succeeded = ok
                self._err = err

            def wait(self):
                if self._err is not None:
                    raise self._err
                return self

        class _Ctrl:
            def post_click_key(self, code: int):
                events.append((now[0], "click", code))
                return _Job(True)

            def post_key_down(self, code: int):
                events.append((now[0], "down", code))
                return _Job(down_ok, down_wait_error)

            def post_key_up(self, code: int):
                events.append((now[0], "up", code))
                return _Job(up_ok, up_wait_error)

        ctrl = _Ctrl()
        hands = object.__new__(Hands)
        hands.context = mock.Mock()
        hands.context.tasker.stopping = False
        hands.controller = ctrl
        hands.game_keys = GameKeys()

        def fake_pause(sec: float) -> None:
            now[0] += sec

        hands.pause = fake_pause

        # Use real platform release_key so held-tracking, focus-loss
        # force_key_up, and post_key_up fallback are exercised verbatim.
        adapter_cls = LinuxForegroundInput if linux else Win32ForegroundInput
        adapter = object.__new__(adapter_cls)
        adapter.controller = ctrl
        adapter.held = set()
        adapter.buttons = set()
        fg_state = [True]
        adapter.foreground = lambda: fg_state[0]
        adapter.click_mouse = mock.Mock(return_value=True)
        adapter.force_key_up = lambda code: events.append((now[0], "force_up", code))
        adapter.release_key = types.MethodType(adapter_cls.release_key, adapter)
        hands._foreground_input = lambda: adapter

        hands.settings = lambda _node: {} if mode_param is None else {"mode": mode_param}
        return Pickup(mock.Mock(hands=hands)), hands, adapter, events, now, fg_state

    def test_pickup_mode_parsing_and_fallback(self) -> None:
        for raw, expected in [
            (None, "tap"),
            ("tap", "tap"),
            ("hold", "hold"),
            ("step_forward", "step_forward"),
            ("HOLD", "hold"),
            ("  Step_Forward  ", "step_forward"),
            ("invalid_mode", "tap"),
        ]:
            self.assertEqual(self._make_pickup(raw)[0].mode, expected)

    def test_trigger_pickup_tap_mode(self) -> None:
        pickup, hands, _, events, _, _ = self._make_pickup("tap")
        f_code = hands.game_keys.get("interact").code
        self.assertTrue(pickup.press())
        self.assertEqual([(op, code) for _, op, code in events], [("click", f_code)])

    def test_trigger_pickup_hold_mode_presses_and_releases(self) -> None:
        from unittest import mock

        pickup, hands, adapter, events, now, _ = self._make_pickup("hold")
        f_code = hands.game_keys.get("interact").code
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(pickup.press())
        self.assertEqual([(op, code) for _, op, code in events], [("down", f_code), ("up", f_code)])
        hold_elapsed = events[1][0] - events[0][0]
        self.assertGreaterEqual(hold_elapsed, 0.60)
        self.assertAlmostEqual(hold_elapsed, 0.65, delta=0.06)
        self.assertEqual(adapter.held, set())

    def test_hold_binding_releases_on_down_wait_error_and_up_failures(self) -> None:
        from unittest import mock

        # 1) post_key_down().wait() raises -> finally still releases via release_key and clears held
        pickup, hands, adapter, events, now, _ = self._make_pickup(
            "hold", down_wait_error=RuntimeError("down wait failed")
        )
        f_code = hands.game_keys.get("interact").code
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            with self.assertRaises(RuntimeError):
                pickup.press()
        self.assertEqual([(op, code) for _, op, code in events], [("down", f_code), ("up", f_code)])
        self.assertEqual(adapter.held, set())

        # 2) post_key_down().wait().succeeded is False -> returns False and releases/clears held
        pickup, hands, adapter, events, now, _ = self._make_pickup("hold", down_ok=False)
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertFalse(pickup.press())
        self.assertEqual([(op, code) for _, op, code in events], [("down", f_code), ("up", f_code)])
        self.assertEqual(adapter.held, set())

        # 3) post_key_up returns succeeded=False -> falls back to force_key_up
        pickup, hands, adapter, events, now, _ = self._make_pickup("hold", up_ok=False)
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(pickup.press())
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code), ("force_up", f_code)],
        )
        self.assertEqual(adapter.held, set())

        # 4) post_key_up().wait() raises RuntimeError -> falls back to force_key_up
        pickup, hands, adapter, events, now, _ = self._make_pickup(
            "hold", up_wait_error=RuntimeError("up failed")
        )
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(pickup.press())
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code), ("force_up", f_code)],
        )
        self.assertEqual(adapter.held, set())

    def test_hold_binding_aborts_on_focus_loss_without_refocus_and_on_stop(self) -> None:
        from unittest import mock

        # Focus loss during hold: abort early, skip post_key_up (no Seize refocus), use force_key_up
        pickup, hands, adapter, events, now, fg_state = self._make_pickup("hold")
        f_code = hands.game_keys.get("interact").code

        def lose_focus_on_pause(sec: float) -> None:
            now[0] += sec
            fg_state[0] = False

        hands.pause = lose_focus_on_pause
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(pickup.press())
        self.assertLess(now[0], HOLD_SECONDS)
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("force_up", f_code)],
        )
        self.assertEqual(adapter.held, set())

        # Stop requested during hold: abort early and release cleanly
        pickup, hands, adapter, events, now, _ = self._make_pickup("hold")

        def stop_on_pause(sec: float) -> None:
            now[0] += sec
            hands.context.tasker.stopping = True

        hands.pause = stop_on_pause
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(pickup.press())
        self.assertLess(now[0], HOLD_SECONDS)
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code)],
        )
        self.assertEqual(adapter.held, set())

    def test_trigger_pickup_step_forward_timing_and_modifier_guard(self) -> None:
        from unittest import mock
        from obsyc.agent import mouse_guard

        pickup, hands, adapter, events, now, _ = self._make_pickup("step_forward")
        f_code = hands.game_keys.get("interact").code
        w_code = hands.game_keys.get("forward").code

        def _fake_apis(pressed_vks: set[int]):
            u32 = mock.Mock()
            u32.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk in pressed_vks else 0
            return (u32, mock.Mock())

        # 1) No keys held: verify hold F -> hold W -> settle -> hold F timing
        with mock.patch("time.monotonic", side_effect=lambda: now[0]), \
             mock.patch.object(mouse_guard, "_apis", return_value=_fake_apis(set())):
            self.assertTrue(pickup.press())
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [
                ("down", f_code), ("up", f_code),
                ("down", w_code), ("up", w_code),
                ("down", f_code), ("up", f_code),
            ],
        )
        t_f1_down, t_f1_up = events[0][0], events[1][0]
        t_w_down, t_w_up = events[2][0], events[3][0]
        t_f2_down, t_f2_up = events[4][0], events[5][0]
        self.assertGreaterEqual(t_f1_up - t_f1_down, 0.60)
        self.assertAlmostEqual(t_f1_up - t_f1_down, 0.65, delta=0.06)
        self.assertGreaterEqual(t_w_up - t_w_down, 0.20)
        self.assertAlmostEqual(t_w_up - t_w_down, 0.22, delta=0.05)
        self.assertGreaterEqual(t_f2_down - t_w_up, 0.05)
        self.assertAlmostEqual(t_f2_down - t_w_up, 0.06, delta=0.02)
        self.assertGreaterEqual(t_f2_up - t_f2_down, 0.60)
        self.assertAlmostEqual(t_f2_up - t_f2_down, 0.65, delta=0.06)
        self.assertEqual(adapter.held, set())

        # 2) W alone, Shift+W, Ctrl+W: must NOT inject/release W, still hold F
        for pressed in ({w_code}, {0x10, w_code}, {0x11, w_code}):
            events.clear()
            with mock.patch("time.monotonic", side_effect=lambda: now[0]), \
                 mock.patch.object(mouse_guard, "_apis", return_value=_fake_apis(pressed)):
                self.assertTrue(pickup.press())
            self.assertEqual(
                [(op, code) for _, op, code in events],
                [("down", f_code), ("up", f_code), ("down", f_code), ("up", f_code)],
            )

        # 3) Unprobeable platform (e.g. Linux where _apis() returns None): conservative skip of W
        events.clear()
        with mock.patch("time.monotonic", side_effect=lambda: now[0]), \
             mock.patch.object(mouse_guard, "_apis", return_value=None):
            self.assertTrue(pickup.press())
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code), ("down", f_code), ("up", f_code)],
        )

    def test_hold_binding_linux_release_failure_retries_keeps_held_and_raises(self) -> None:
        from unittest import mock
        from obsyc.agent.navigation.controller import NavigationError

        # 1) Linux post_key_up returns succeeded=False -> retries once, keeps key in held, raises
        pickup, hands, adapter, events, now, _ = self._make_pickup("hold", up_ok=False, linux=True)
        f_code = hands.game_keys.get("interact").code
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            with self.assertRaises(NavigationError):
                pickup.press()
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code), ("up", f_code)],
        )
        self.assertIn(f_code, adapter.held)

        # 2) Linux post_key_up().wait() raises RuntimeError -> retries once, keeps key in held, raises
        pickup, hands, adapter, events, now, _ = self._make_pickup(
            "hold", up_wait_error=RuntimeError("linux uinput error"), linux=True
        )
        with mock.patch("time.monotonic", side_effect=lambda: now[0]):
            with self.assertRaises(NavigationError):
                pickup.press()
        self.assertEqual(
            [(op, code) for _, op, code in events],
            [("down", f_code), ("up", f_code), ("up", f_code)],
        )
        self.assertIn(f_code, adapter.held)

if __name__ == "__main__":
    unittest.main()
