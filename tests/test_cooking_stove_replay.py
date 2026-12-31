"""自动做菜: whole cooking runs on the stove macros, frame by frame.

These scenarios come from the earlier auto-cook loop (``test_cooking_vision``, 854ebd5e). Two of them
behave differently on purpose and have tests of their own in ``test_cooking_auto_cook``: the Esc
after a missed skip (#687, ``UpstreamFixesTest``) and the picture each parking move is aimed from
(``ParkAfterAdjustingTest``).
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent.cooking.after_start import SAFE_CONTINUE_CLICK, CookingSkipController
from obsyc.agent.cooking.vision import normalize_cook_max_quality
from obsyc.agent.cooking.vision.slots import (
    SLOT_SWATCH_BLUE_BGR,
    SLOT_SWATCH_GOLD_BGR,
    SLOT_SWATCH_NORMAL_BGR,
    SLOT_SWATCH_PURPLE_BGR,
)
from obsyc.agent.cooking.stove.l3.cook import CookRules
from obsyc.agent.cooking.stove.l3.cook_policy import slot_block_message
from obsyc.agent.cooking.stove.l3.cook_round import _FeastPicture
from obsyc.agent.layers.l1 import Observation
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from tests.cooking_stove_screens import (
    FakeStoveRuntime,
    StallScreens,
    StoveScreens,
    cook_loop,
    draw_hq_modal,
    draw_quantity_bar,
    draw_slot,
    paste_rgba,
    stove_vision,
)


class StoveReplayTest(StoveScreens, unittest.TestCase):
    """Rounds, quality limits, the quality dialog, the batch bar and when the run stops."""

    def test_english_cooking_cycle_and_quality_guard(self) -> None:
        menu = np.zeros((720, 1280, 3), dtype=np.uint8)
        menu[652:684, 1118:1190] = self.english_start
        draw_slot(menu, 1206, 322, tuple(map(int, SLOT_SWATCH_NORMAL_BGR)))
        blocked = menu.copy()
        draw_slot(blocked, 1206, 415, tuple(map(int, SLOT_SWATCH_PURPLE_BGR)))
        reward = np.zeros_like(menu)
        reward[158:188, 539:744] = self.english_title
        reward[649:670, 564:716] = self.english_prompt
        cv2.circle(reward, (640, 173), 17, (255, 255, 255), -1)
        self.assertIsNotNone(self.vision.detect_reward(reward))
        rt = FakeStoveRuntime([menu, menu, menu, self._make_skip_screen(), reward, blocked, blocked])
        tick = iter(i / 2 for i in range(100))
        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: next(tick)):
            result = cook_loop(rt, self.vision, max_rounds=2)
        self.assertEqual((result.rounds, result.stop_reason), (1, "purple_slot"))
        self.assertEqual(rt.clicks, [(1154, 668), (590, 660)])
        self.assertEqual(rt.keys, [27])

    def test_white_only_quality_allows_normal_and_blocks_blue_or_higher(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        blue_bgr = tuple(int(c) for c in SLOT_SWATCH_BLUE_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        gold_bgr = tuple(int(c) for c in SLOT_SWATCH_GOLD_BGR)

        self.assertEqual(normalize_cook_max_quality("white"), "white")
        self.assertEqual(normalize_cook_max_quality(None), "blue")
        self.assertEqual(normalize_cook_max_quality("mythic"), "blue")

        rep_ok = self.vision.inspect_slots(
            self._make_main_screen([normal_bgr, normal_bgr]),
            max_quality="white",
        )
        self.assertTrue(rep_ok.allowed)
        self.assertEqual(rep_ok.blocked_reason, "")
        self.assertEqual(rep_ok.max_quality, "white")

        for color_bgr, expected_reason in (
            (blue_bgr, "blue_slot"),
            (purple_bgr, "purple_slot"),
            (gold_bgr, "gold_slot"),
            ((80, 180, 80), "unknown_slot"),
        ):
            rep_blk = self.vision.inspect_slots(
                self._make_main_screen([normal_bgr, color_bgr]),
                max_quality="white",
            )
            self.assertFalse(rep_blk.allowed)
            self.assertEqual(rep_blk.blocked_reason, expected_reason)

        msg = slot_block_message("blue_slot", "white")
        self.assertIn("蓝色（优质）", msg)
        self.assertIn("仅白色（普通）", msg)

        f_normal = self._make_main_screen([normal_bgr, normal_bgr])
        f_blue = self._make_main_screen([normal_bgr, blue_bgr])
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()
        rt = FakeStoveRuntime([f_normal, f_normal, f_normal, f_skip, f_reward, f_blue, f_blue])
        res = cook_loop(
            rt,
            self.vision,
            max_quality="white",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "blue_slot")
        cook_clicks = [c for c in rt.clicks if c[0] > 1050]
        self.assertEqual(len(cook_clicks), 1)

    def test_miracle_feast_screenshot_holds_stage2_and_saves_once(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        menu = self._make_main_screen([normal, normal])
        skip = self._make_skip_screen()
        showcase = self._make_feast()
        screenshot = np.full_like(menu, 120)
        reward = self._make_reward_screen()

        for enabled, mask_uid in ((False, None), (True, None), (True, False)):
            with self.subTest(enabled=enabled, mask_uid=mask_uid), TemporaryDirectory() as tmp:
                # Keep the stage-2 result visible over two polls to exercise the once-per-round latch.
                # The skip glyph persists during the transition. A second Esc would dismiss the result.
                frames = [menu, menu, menu, skip, skip, showcase, showcase, screenshot, showcase, reward, menu]
                rt = FakeStoveRuntime(frames)
                sleeps = []
                rt.sleep = sleeps.append
                directory = Path(tmp) / "nested"
                tick = iter(i / 5 for i in range(100))
                mask_override = {} if mask_uid is None else {"miracle_feast_screenshot_mask_uid": mask_uid}
                with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=tick):
                    result = cook_loop(rt, self.vision, max_rounds=1,
                        miracle_feast_screenshot_dir=directory if enabled else None,
                        settle_sec=0.0, double_check_sec=0.0, poll_sec=0.0, **mask_override)
                self.assertEqual(result.rounds, 1)
                self.assertIn(SAFE_CONTINUE_CLICK, rt.clicks)
                if enabled:
                    self.assertEqual(rt.keys, [27])
                files = list(directory.glob("*.png"))
                self.assertEqual(len(files), int(enabled))
                self.assertEqual(sleeps.count(1.5), int(enabled))
                if enabled:
                    saved = cv2.imdecode(np.fromfile(files[0], np.uint8), cv2.IMREAD_COLOR)
                    np.testing.assert_array_equal(saved[:600], screenshot[:600])
                    if mask_uid is False:
                        np.testing.assert_array_equal(saved, screenshot)
                    else:
                        self.assertFalse(saved[-1, -1].any())

    def _showcase(self, runtime: FakeStoveRuntime, directory: Path):
        """What a round does with one picture of the result page."""
        cook = SimpleNamespace(stove=stove_vision(RuntimeOps(runtime), self.vision), rules=CookRules(screenshots=directory))
        kept = _FeastPicture(cook)
        return lambda picture: kept.holds(Observation(picture))

    def test_waiting_for_the_result_title_is_bounded(self) -> None:
        blank = np.zeros((720, 1280, 3), np.uint8)
        for title_comes in (False, True):
            with self.subTest(title_comes=title_comes), TemporaryDirectory() as tmp:
                runtime = FakeStoveRuntime([blank])
                runtime.sleep = Mock()
                look = self._showcase(runtime, Path(tmp))
                with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=[0.0, 1.2, 2.0]):
                    self.assertTrue(look(blank))
                    self.assertEqual(look(self._make_feast() if title_comes else blank), title_comes)
                    self.assertFalse(look(blank))
                self.assertEqual(len(list(Path(tmp).glob("*.png"))), int(title_comes))

    def test_a_miracle_feast_is_kept_at_the_size_of_the_game_or_else_as_seen(self) -> None:
        before = self._make_feast()
        after = np.full_like(before, 82)
        for success, bar in ((True, 0), (True, 60), (False, 0)):
            with self.subTest(success=success, bar=bar), TemporaryDirectory() as tmp:
                raw = np.zeros((1200, 1920, 3), np.uint8)
                content = raw[bar:1200 - bar]
                content[:] = 154
                runtime = FakeStoveRuntime([after])
                runtime.sleep = Mock()
                runtime.controller = Mock(resolution=(1920, 1200), cached_image=raw)

                def capture(runtime=runtime, succeeded=success):
                    runtime.sleep.assert_called_once_with(1.5)
                    return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=succeeded))

                runtime.controller.post_screencap.side_effect = capture
                look = self._showcase(runtime, Path(tmp))
                self.assertTrue(look(before))
                self.assertFalse(look(before))
                runtime.controller.post_screencap.assert_called_once()
                path, = Path(tmp).glob("*.png")
                saved = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                expected = (content if success else after).copy()
                uid_h, uid_w = (30, 210) if success else (20, 140)
                expected[-uid_h:, -uid_w:] = 0
                np.testing.assert_array_equal(saved, expected)

    def test_a_miracle_feast_that_cannot_be_kept_does_not_end_the_run(self) -> None:
        picture = self._make_feast()
        runtime = FakeStoveRuntime([picture])
        look = self._showcase(runtime, Path("unused"))
        with patch("obsyc.agent.diagnostics.save_image", side_effect=OSError("disk full")) as save:
            self.assertTrue(look(picture))
            self.assertFalse(look(picture))
        save.assert_called_once()
        self.assertTrue(any("截图保存失败" in text for text in runtime.logs))

    def test_backpack_full_toast_stops_before_skip_or_reclick(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        menu = self._make_main_screen([normal, normal])
        skip = self._make_skip_screen()
        for words in (("背包已满，请先清理背包",), ("背 包 已", "滿，請先清理背包"), ("Inventory is full",)):
            with self.subTest(words=words):
                rt = FakeStoveRuntime([menu, menu, menu, skip, menu])
                rt.ocr = Mock(return_value=[SimpleNamespace(text=word) for word in words])
                result = cook_loop(rt, self.vision, max_rounds=1, auto_max_batch=False)
                self.assertTrue(result.succeeded)
                self.assertEqual((result.rounds, result.stop_reason), (0, "backpack_full"))
                self.assertEqual(len(rt.clicks), 1)
                self.assertEqual(rt.keys, [])
                self.assertTrue(any("清理背包" in msg for msg in rt.logs))

    def test_unlimited_cooking_continues_after_consecutive_missing_rewards(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        menu = self._make_main_screen([normal, normal])
        end = self._make_main_screen([], enabled=False, button_variant="insufficient")
        batch = [menu] * 3 + [self._make_skip_screen()]
        rt = FakeStoveRuntime(batch * 3 + [self._make_reward_screen(), end, end])
        result = cook_loop(rt, self.vision, max_rounds=0, auto_max_batch=False)
        self.assertEqual((result.rounds, result.stop_reason), (3, "ingredients_exhausted"))
        self.assertEqual(sum(x > 1050 for x, _ in rt.clicks), 3)

    def test_limited_cooking_counts_menu_returns_without_reward_banner(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        menu = self._make_main_screen([normal, normal])
        batch = [menu] * 3 + [self._make_skip_screen()]
        for limit in (1, 5):
            with self.subTest(limit=limit):
                rt = FakeStoveRuntime(batch * limit + [menu])
                result = cook_loop(rt, self.vision, max_rounds=limit, auto_max_batch=False)
                self.assertEqual((result.rounds, result.stop_reason), (limit, "max_rounds_reached"))
                self.assertEqual(len(rt.clicks), limit)

    def test_missing_reward_keeps_quality_and_backpack_guards(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        purple = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        menu = self._make_main_screen([normal, normal])
        blocked = self._make_main_screen([purple, purple])
        toast = self._make_skip_screen()
        first_miss = [menu] * 3 + [self._make_skip_screen(), menu]
        for tail, reason, starts in (([blocked], "purple_slot", 1), ([menu, menu, toast, blocked], "backpack_full", 2)):
            with self.subTest(reason=reason):
                rt = FakeStoveRuntime(first_miss + tail)
                rt.ocr = Mock(side_effect=lambda *, roi, frame: (
                    [SimpleNamespace(text="背包已满，请先清理背包")] if frame is toast else []
                ))
                result = cook_loop(rt, self.vision, max_rounds=0, auto_max_batch=False)
                self.assertEqual((result.rounds, result.stop_reason), (1, reason))
                self.assertEqual(sum(x > 1050 for x, _ in rt.clicks), starts)
                self.assertEqual(rt.keys, [27])

    def test_backpack_toast_after_hq_confirmation_and_late_menu_return(self) -> None:
        purple = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        menu = self._make_main_screen([purple, purple], button_variant="hq")
        modal = np.zeros_like(menu)
        draw_hq_modal(modal, self.hq_title_bgr, self.hq_cancel_bgr)
        skip = self._make_skip_screen()
        for toast in (skip, menu):
            with self.subTest(on_return=toast is menu):
                rt = FakeStoveRuntime([menu, menu, menu, modal, skip, menu])
                rt.ocr = Mock(side_effect=lambda *, roi, frame: (
                    [SimpleNamespace(text="背包已满，请先清理背包")] if frame is toast else []
                ))
                result = cook_loop(rt, self.vision, max_rounds=1, max_quality="purple")
                self.assertEqual(result.hq_confirms, 1)
                self.assertEqual((result.rounds, result.stop_reason), (0, "backpack_full"))

    def test_unrelated_notification_does_not_block_a_real_reward(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        menu = self._make_main_screen([normal, normal])
        rt = FakeStoveRuntime([menu] * 3 + [self._make_skip_screen(), self._make_reward_screen(), menu])
        rt.ocr = Mock(return_value=[SimpleNamespace(text="力气已满"), SimpleNamespace(text="背包")])
        result = cook_loop(rt, self.vision, max_rounds=1)
        self.assertEqual((result.rounds, result.stop_reason), (1, "max_rounds_reached"))

    def test_auto_cook_loop_cooks_normal_then_halts_on_purple_slot(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_normal = self._make_main_screen([normal_bgr, normal_bgr])
        f_purple = self._make_main_screen([normal_bgr, purple_bgr])
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()

        # Pre-flight + 2 settled normal frames -> click -> skip -> reward -> back to purple main -> halt.
        rt = FakeStoveRuntime([f_normal, f_normal, f_normal, f_skip, f_reward, f_purple, f_purple])
        res = cook_loop(
            rt,
            self.vision,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "purple_slot")
        # 1 click on `开始烹饪` (+ optional safe-continue clicks on reward), Esc ONLY on explicit Stage 1 skip.
        self.assertGreaterEqual(len(rt.clicks), 1)
        self.assertGreater(rt.clicks[0][0], 1050)
        self.assertEqual(rt.keys, [27])
        self.assertGreaterEqual(res.esc_presses, 1)

    def test_auto_cook_recovers_only_after_two_clear_frames(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        ok = self._make_main_screen([normal, normal])
        unclear = self._make_main_screen([normal, (80, 180, 80)])
        plus = ok.copy()
        draw_quantity_bar(plus, plus_enabled=True)
        for checks, plus_clicks in (([unclear], 0), ([ok, unclear], 0), ([plus, unclear], 1)):
            with self.subTest(plus_clicks=plus_clicks, frames=len(checks)):
                rt = FakeStoveRuntime([ok, *checks, ok, ok, self._make_skip_screen(), self._make_reward_screen(), ok])
                rt.diagnostic = Mock()
                result = cook_loop(rt, self.vision, max_quality="white", max_rounds=1, double_check_sec=0)
                self.assertEqual(result.rounds, 1)
                self.assertEqual(result.quantity_clicks, plus_clicks)
                rt.diagnostic.assert_not_called()

    def test_auto_cook_unknown_resets_confirmation_and_rechecks_guards(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        ok = self._make_main_screen([normal, normal])
        unclear = self._make_main_screen([normal, (80, 180, 80)])
        rare = self._make_main_screen([normal, tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)])
        modal = np.zeros_like(ok)
        draw_hq_modal(modal, self.hq_title_bgr, self.hq_cancel_bgr)
        disabled = self._make_main_screen([], enabled=False, button_variant="insufficient")
        for last, reason in ((rare, "purple_slot"), (modal, "hq_warning_modal"), (disabled, "ingredients_exhausted")):
            with self.subTest(reason=reason):
                rt = FakeStoveRuntime([ok, ok, unclear, ok, last, ok])
                result = cook_loop(rt, self.vision, double_check_sec=0)
                self.assertEqual(result.stop_reason, reason)
                self.assertEqual(len(rt.clicks), int(reason == "hq_warning_modal"))
                self.assertEqual(result.hq_cancels, len(rt.clicks))

    def test_auto_cook_never_bypasses_unreadable_or_disappearing_slot(self) -> None:
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        ok = self._make_main_screen([normal, normal])
        unclear = self._make_main_screen([normal, (80, 180, 80)])
        for last in (unclear, self._make_main_screen([normal])):
            rt = FakeStoveRuntime([ok, unclear, last])
            rt.diagnostic = Mock()
            result = cook_loop(rt, self.vision, max_quality="gold", double_check_sec=0)
            self.assertEqual(result.stop_reason, "unknown_slot")
            self.assertEqual(rt.clicks, [])
            self.assertEqual(rt._idx, 4)  # preflight + initial check + two retries
            rt.diagnostic.assert_called_once()
            self.assertIs(rt.diagnostic.call_args.kwargs["image"], last)

    def test_auto_cook_loop_cancels_hq_warning_modal_and_stops(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_normal = self._make_main_screen([normal_bgr, normal_bgr])
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)

        # Even if slots looked normal (e.g. mixed normal+purple stack), modal net catches it & clicks Cancel.
        rt = FakeStoveRuntime([f_normal, f_normal, f_normal, f_modal, f_normal])
        res = cook_loop(
            rt,
            self.vision,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 0)
        self.assertEqual(res.stop_reason, "hq_warning_modal")
        self.assertEqual(res.hq_cancels, 1)
        self.assertEqual(len(rt.clicks), 2)
        # First click: Start Cook button; Second click: Cancel button on left side of modal.
        self.assertGreater(rt.clicks[0][0], 1050)
        self.assertTrue(500 <= rt.clicks[1][0] <= 560)
        self.assertTrue(565 <= rt.clicks[1][1] <= 610)
        self.assertEqual(rt.keys, [])
        self.assertEqual(res.hq_confirms, 0)

    def test_auto_cook_loop_purple_cap_confirms_hq_modal_and_stops_on_gold(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        gold_bgr = tuple(int(c) for c in SLOT_SWATCH_GOLD_BGR)
        f_purple = self._make_main_screen([normal_bgr, purple_bgr])
        f_gold = self._make_main_screen([normal_bgr, gold_bgr])
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()

        rt = FakeStoveRuntime([f_purple, f_purple, f_purple, f_modal, f_skip, f_reward, f_gold, f_gold])
        res = cook_loop(
            rt,
            self.vision,
            max_quality="purple",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "gold_slot")
        self.assertEqual(res.hq_confirms, 1)
        self.assertEqual(res.hq_cancels, 0)
        # First click: main Start Cook button; Second click: right Confirm button on HQ modal.
        self.assertGreaterEqual(len(rt.clicks), 2)
        self.assertGreater(rt.clicks[0][0], 1050)
        self.assertTrue(730 <= rt.clicks[1][0] <= 775)
        self.assertTrue(570 <= rt.clicks[1][1] <= 605)
        self.assertEqual(rt.keys, [27])

    def test_auto_cook_loop_gold_cap_cooks_gold_and_cancels_if_modal_stuck(self) -> None:
        gold_bgr = tuple(int(c) for c in SLOT_SWATCH_GOLD_BGR)
        f_gold = self._make_main_screen([gold_bgr, gold_bgr])
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()

        rt = FakeStoveRuntime([f_gold, f_gold, f_gold, f_modal, f_skip, f_reward, f_gold])
        res = cook_loop(
            rt,
            self.vision,
            max_rounds=1,
            max_quality="gold",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "max_rounds_reached")
        self.assertEqual(res.hq_confirms, 1)
        self.assertEqual(res.hq_cancels, 0)

        # If the HQ confirmation modal refuses to close after retries, cancel and stop cleanly.
        rt_stuck = FakeStoveRuntime([f_gold, f_gold, f_gold, f_modal, f_modal, f_modal, f_gold])
        res_stuck = cook_loop(
            rt_stuck,
            self.vision,
            max_quality="gold",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
        )
        self.assertTrue(res_stuck.succeeded)
        self.assertEqual(res_stuck.rounds, 0)
        self.assertEqual(res_stuck.stop_reason, "hq_confirm_no_response")
        self.assertEqual(res_stuck.hq_confirms, 2)
        self.assertEqual(res_stuck.hq_cancels, 1)
        # Last click must be the left Cancel button.
        self.assertTrue(510 <= rt_stuck.clicks[-1][0] <= 550)

    def test_auto_cook_loop_starts_on_hq_tinted_button_and_stops_immediately_on_insufficient_btn(self) -> None:
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_hq_purple = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        f_insufficient = self._make_main_screen([], enabled=False, button_variant="insufficient")
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()

        # Native-purple recipe (no HQ modal) with HQ-tinted Start button -> cooks 1 round -> returns to `食材不足` ->
        # counts the completed round and stops immediately as `ingredients_exhausted` without waiting for round timeout.
        rt = FakeStoveRuntime([f_hq_purple, f_hq_purple, f_hq_purple, f_skip, f_reward, f_insufficient, f_insufficient])
        res = cook_loop(
            rt,
            self.vision,
            max_quality="purple",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "ingredients_exhausted")
        self.assertEqual(res.hq_cancels, 0)
        self.assertEqual(res.hq_confirms, 0)
        self.assertGreater(rt.clicks[0][0], 1050)
        self.assertEqual(rt.keys, [27])

        # Resident assist skip controller also disarms Stage 2 immediately when `食材不足` returns.
        ctrl = CookingSkipController(self.vision)
        ctrl.arm(0.9)
        ctrl.on_acted(ctrl.step(f_skip, 1.0), 1.05)
        d_ins = ctrl.step(f_insufficient, 1.3)
        self.assertEqual((d_ins.action, d_ins.kind), ("none", "done"))
        self.assertFalse(ctrl.active)

    def test_auto_cook_loop_accelerates_arbitrary_stage2_frame(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_normal = self._make_main_screen([normal_bgr, normal_bgr])
        f_purple = self._make_main_screen([normal_bgr, purple_bgr])
        f_skip = self._make_skip_screen()
        f_stage2_any = np.full((720, 1280, 3), (110, 95, 80), dtype=np.uint8)
        f_reward = self._make_reward_screen()

        # Advance time via sleep_sec=0.07? Keep fast by passing zero-cooldown runtime check:
        # Use a short real poll_sec only on the stage2 frame via a custom runtime double.
        class _TimedFakeRuntime(FakeStoveRuntime):
            def __init__(self, frames: list[np.ndarray]):
                super().__init__(frames)
                self.clock = 100.0

        from unittest.mock import patch

        rt = _TimedFakeRuntime([f_normal, f_normal, f_normal, f_skip, f_stage2_any, f_stage2_any, f_reward, f_purple, f_purple])

        def _fake_monotonic() -> float:
            rt.clock += 0.25
            return rt.clock

        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_fake_monotonic):
            res = cook_loop(
                rt,
                self.vision,
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
            )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "purple_slot")
        # 1 Esc on explicit Stage 1 skip; Stage 2 (2x) + Stage 3 reward (1x) use safe neutral clicks, never blind Esc!
        self.assertEqual(res.esc_presses, 4)
        self.assertEqual(rt.keys, [27])
        self.assertEqual(len(rt.clicks), 4)
        self.assertGreater(rt.clicks[0][0], 1050)
        for pt in rt.clicks[1:]:
            self.assertEqual(pt, (590, 660))

    def test_auto_cook_purple_multi_round_survives_hq_modal_fade_in_and_out(self) -> None:
        """Regression for Issue #213: dimmed background Start button during HQ modal fade must not false-abort."""
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_purple = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        f_fade_in_1 = self._make_modal_fade_frame(f_purple, scrim_darkness=0.35, modal_alpha=0.40, modal_scale=0.92)
        f_fade_in_2 = self._make_modal_fade_frame(f_purple, scrim_darkness=0.55, modal_alpha=0.70, modal_scale=0.96)
        f_modal = self._make_modal_fade_frame(f_purple, scrim_darkness=0.65, modal_alpha=1.0, modal_scale=1.0)
        f_fade_out = self._make_modal_fade_frame(f_purple, scrim_darkness=0.45, modal_alpha=0.50, modal_scale=0.95)
        f_reward_fade_back = np.clip(f_purple.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()
        f_ins = self._make_main_screen([], enabled=False, button_variant="insufficient")

        # Sanity-check our synthetic fade frames actually reproduce the pre-fix dead zone.
        self.assertIsNone(self.vision.detect_high_quality_warning(f_fade_in_1, allow_structural_fallback=True))
        self.assertIsNone(self.vision.detect_high_quality_warning(f_fade_in_2, allow_structural_fallback=True))
        self.assertIsNotNone(self.vision.detect_high_quality_warning(f_modal, allow_structural_fallback=True))

        rt = FakeStoveRuntime(
            [
                # Preflight + Round 1 Layer 1 (2 settled frames)
                f_purple,
                f_purple,
                f_purple,
                # Round 1 post-click: modal fade-in (2 dimmed frames) -> full modal -> fade-out -> skip -> reward -> back
                f_fade_in_1,
                f_fade_in_2,
                f_modal,
                f_fade_out,
                f_skip,
                f_reward,
                f_purple,
                # Round 2 Layer 1: 1 dimmed reward-fade frame -> settle retry recovers bright frame -> frame2
                f_reward_fade_back,
                f_purple,
                f_purple,
                # Round 2 post-click: modal fade-in -> full modal -> fade-out -> skip -> reward -> back to `食材不足`
                f_fade_in_1,
                f_fade_in_2,
                f_modal,
                f_fade_out,
                f_skip,
                f_reward,
                f_ins,
                # Round 3 Layer 1: stops cleanly on `食材不足`
                f_ins,
            ]
        )
        res = cook_loop(
            rt,
            self.vision,
            max_rounds=5,
            max_quality="purple",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 2)
        self.assertEqual(res.hq_confirms, 2)
        self.assertEqual(res.hq_cancels, 0)
        self.assertEqual(res.stop_reason, "ingredients_exhausted")

    def test_auto_cook_blue_waits_past_modal_fade_in_and_clicks_cancel(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_normal = self._make_main_screen([normal_bgr, normal_bgr])
        f_fade_in = self._make_modal_fade_frame(f_normal, scrim_darkness=0.45, modal_alpha=0.50, modal_scale=0.94)
        f_modal = self._make_modal_fade_frame(f_normal, scrim_darkness=0.65, modal_alpha=1.0, modal_scale=1.0)

        rt = FakeStoveRuntime([f_normal, f_normal, f_normal, f_fade_in, f_modal, f_normal])
        res = cook_loop(
            rt,
            self.vision,
            max_quality="blue",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 0)
        self.assertEqual(res.stop_reason, "hq_warning_modal")
        self.assertEqual(res.hq_cancels, 1)
        self.assertEqual(len(rt.clicks), 2)
        self.assertTrue(500 <= rt.clicks[1][0] <= 560)

    def test_auto_cook_post_click_genuine_insufficient_and_stuck_dim_stop_cleanly(self) -> None:
        from unittest.mock import patch

        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_purple = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        f_ins = self._make_main_screen([], enabled=False, button_variant="insufficient")
        f_scrim = self._make_modal_fade_frame(f_purple, scrim_darkness=0.45, modal_alpha=0.40, modal_scale=0.93)

        # 1. Genuine `食材不足` after clicking stops after 2 confirmation frames.
        rt_ins = FakeStoveRuntime([f_purple, f_purple, f_purple, f_ins, f_ins])
        res_ins = cook_loop(
            rt_ins,
            self.vision,
            max_quality="purple",
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
        )
        self.assertTrue(res_ins.succeeded)
        self.assertEqual(res_ins.rounds, 0)
        self.assertEqual(res_ins.stop_reason, "ingredients_exhausted")

        # 2. Permanently dimmed screen with no HQ modal or cutscene times out safely without retrying clicks.
        clock = {"t": 100.0}

        def _tick() -> float:
            clock["t"] += 0.5
            return clock["t"]

        rt_dim = FakeStoveRuntime([f_purple, f_purple, f_purple, f_scrim])
        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_tick):
            res_dim = cook_loop(
                rt_dim,
                self.vision,
                max_quality="purple",
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
                post_click_timeout_sec=2.0,
                retry_after_sec=1.0,
            )
        self.assertTrue(res_dim.succeeded)
        self.assertEqual(res_dim.rounds, 0)
        self.assertEqual(res_dim.stop_reason, "cook_start_no_response")
        # Must NEVER click blindly a second time through a dimmed overlay.
        self.assertEqual(len(rt_dim.clicks), 1)

    def test_auto_cook_loop_maximizes_batch_each_round_and_rechecks_slots(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_p_plus = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        plus_pt = draw_quantity_bar(f_p_plus, plus_enabled=True)
        f_p_max = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        draw_quantity_bar(f_p_max, plus_enabled=False)
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()
        f_ins = self._make_main_screen([], enabled=False, button_variant="insufficient")

        # Round 1: starts at 1 -> clicks `+` 4 times (1->2->3->4->5 MAX) -> clicks Start -> confirms HQ -> finishes.
        # Round 2: game resets qty to 1 with only 3 portions left -> clicks `+` 2 times (1->2->3 MAX) -> cooks -> ends.
        rt = FakeStoveRuntime(
            [
                # Preflight
                f_p_plus,
                # Round 1: frame1(qty=1) -> +x4 -> frame1(qty=5 MAX) -> frame2(qty=5 MAX)
                f_p_plus,
                f_p_plus,
                f_p_plus,
                f_p_plus,
                f_p_max,
                f_p_max,
                # Round 1 post-click: HQ modal -> skip -> reward -> back to main (game resets to qty=1)
                f_modal,
                f_skip,
                f_reward,
                f_p_plus,
                # Round 2: frame1(qty=1) -> +x2 -> frame1(qty=3 MAX) -> frame2(qty=3 MAX)
                f_p_plus,
                f_p_plus,
                f_p_max,
                f_p_max,
                # Round 2 post-click: HQ modal -> skip -> reward -> insufficient
                f_modal,
                f_skip,
                f_reward,
                f_ins,
                # Round 3: insufficient
                f_ins,
            ]
        )
        res = cook_loop(
            rt,
            self.vision,
            max_rounds=5,
            max_quality="purple",
            auto_max_batch=True,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
            quantity_click_delay_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 2)
        self.assertEqual(res.hq_confirms, 2)
        self.assertEqual(res.quantity_clicks, 6)
        self.assertEqual(res.stop_reason, "ingredients_exhausted")

        # Verify first 4 clicks are `+` before the first `开始烹饪` click.
        for pt in rt.clicks[:4]:
            self.assertLessEqual(abs(pt[0] - plus_pt[0]), 2)
            self.assertLessEqual(abs(pt[1] - plus_pt[1]), 2)
        self.assertGreater(rt.clicks[4][0], 1050)

        # Safety: if raising quantity pulls a purple slot into a `blue`-capped run, abort before clicking Start!
        f_n_plus = self._make_main_screen([normal_bgr, normal_bgr])
        draw_quantity_bar(f_n_plus, plus_enabled=True)
        rt_block = FakeStoveRuntime([f_n_plus, f_n_plus, f_p_max])
        res_block = cook_loop(
            rt_block,
            self.vision,
            max_quality="blue",
            auto_max_batch=True,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            quantity_click_delay_sec=0.0,
        )
        self.assertTrue(res_block.succeeded)
        self.assertEqual(res_block.rounds, 0)
        self.assertEqual(res_block.quantity_clicks, 1)
        self.assertEqual(res_block.stop_reason, "purple_slot")
        # Clicked `+` once, never clicked `开始烹饪`.
        self.assertEqual(len(rt_block.clicks), 1)
        self.assertLess(rt_block.clicks[0][0], 1020)

        # Opt-out (`auto_max_batch=False`): never touches `+` even when active.
        rt_off = FakeStoveRuntime([f_p_plus, f_p_plus, f_p_plus, f_modal, f_skip, f_reward, f_p_plus])
        res_off = cook_loop(
            rt_off,
            self.vision,
            max_rounds=1,
            max_quality="purple",
            auto_max_batch=False,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
            quantity_click_delay_sec=0.0,
        )
        self.assertTrue(res_off.succeeded)
        self.assertEqual(res_off.rounds, 1)
        self.assertEqual(res_off.quantity_clicks, 0)
        self.assertGreater(rt_off.clicks[0][0], 1050)

    def test_auto_cook_plus_fallback_parks_cursor_to_avoid_occlusion(self) -> None:
        """Regression for Issue #666: fallback `+` clicks must move the cursor off `+` before capturing."""
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_base_plus = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        plus_pt = draw_quantity_bar(f_base_plus, plus_enabled=True)
        f_base_max = self._make_main_screen([purple_bgr, purple_bgr], button_variant="hq")
        draw_quantity_bar(f_base_max, plus_enabled=False)
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)
        f_skip = self._make_skip_screen()
        f_reward = self._make_reward_screen()
        f_ins = self._make_main_screen([], enabled=False, button_variant="insufficient")

        class _CursorOccludingRuntime:
            """Renders an opaque cursor on `+` whenever the pointer remains over `+`."""

            def __init__(self) -> None:
                self.stopped = False
                self.qty = 1
                self.cursor = (640, 360)
                self.phase = "main"
                self.clicks: list[tuple[int, int]] = []
                self.moves: list[tuple[int, int]] = []
                self.keys: list[int] = []
                self.logs: list[str] = []

            def ocr(self, *, roi, frame):
                return []

            def capture(self) -> np.ndarray:
                if self.phase == "modal":
                    return f_modal
                if self.phase == "skip":
                    self.phase = "reward"
                    return f_skip
                if self.phase == "reward":
                    self.phase = "done"
                    return f_reward
                if self.phase == "done":
                    return f_ins
                frame = (f_base_plus if self.qty < 5 else f_base_max).copy()
                # Draw a realistic top-left-hotspot in-game cursor extending down-right from `self.cursor`.
                cx, cy = self.cursor
                cv2.rectangle(frame, (cx, cy), (cx + 26, cy + 28), (40, 160, 230), -1)
                return frame

            def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.cursor = (int(x), int(y))
                self.clicks.append(self.cursor)
                if self.phase == "main" and abs(x - plus_pt[0]) <= 18 and abs(y - plus_pt[1]) <= 18:
                    self.qty = min(5, self.qty + 1)
                elif self.phase == "main" and x > 1050:
                    self.phase = "modal"
                elif self.phase == "modal":
                    self.phase = "skip"
                return True

            def move(self, x: int, y: int) -> bool:
                self.cursor = (int(x), int(y))
                self.moves.append(self.cursor)
                return True

            def press_key(self, target, *, post_delay: float = 0.0) -> bool:
                del post_delay
                self.keys.append(int(target))
                return True

            def sleep(self, seconds: float) -> None:
                del seconds

            def log(self, text: str, *, detail: bool = False, ui_text=None) -> None:
                del detail, ui_text
                self.logs.append(text)

        rt = _CursorOccludingRuntime()
        res = cook_loop(
            rt,
            self.vision,
            max_rounds=1,
            max_quality="purple",
            auto_max_batch=True,
            settle_sec=0.0,
            double_check_sec=0.0,
            poll_sec=0.0,
            hq_confirm_retry_sec=0.0,
            quantity_click_delay_sec=0.0,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(rt.qty, 5)
        self.assertEqual(res.quantity_clicks, 4)
        self.assertEqual(len(rt.moves), 4)
        for mx, my in rt.moves:
            self.assertLess(mx, plus_pt[0] - 60)
            self.assertEqual(my, plus_pt[1])


class StallReplayTest(StallScreens, unittest.TestCase):
    """The run goes on when the cutscene's skip or the reward's title is missed."""

    def test_auto_cook_dismisses_title_only_reward_after_fade_hold_when_skip_misses(self) -> None:
        """If `点击屏幕继续` stays faded after Stage 1 missed, golden `获得物品` still recovers after hold."""
        f_menu = self._make_main_16x9()
        f_cutscene = np.full((720, 1280, 3), (85, 110, 130), dtype=np.uint8)
        f_reward_title_only = self._make_reward_16x9(with_continue=False)

        # Resident assist (`allow_standalone_reward=False`) must continue ignoring title-only reward in idle.
        resident_ctrl = CookingSkipController(self.vision_16x9, require_menu_gate=True)
        resident_ctrl.arm(0.0)
        self.assertEqual(resident_ctrl.step(f_reward_title_only, 1.0).action, "none")
        self.assertEqual(resident_ctrl.step(f_reward_title_only, 2.5).action, "none")

        class _ClockedRuntime(FakeStoveRuntime):
            def __init__(self, frames: list[np.ndarray]):
                super().__init__(frames)
                self.clock = 200.0

        # Cutscene passes >8s, then golden title holds across >=0.7s before clicking continue.
        frames = [f_menu, f_menu, f_menu] + [f_cutscene] * 10 + [f_reward_title_only, f_reward_title_only, f_reward_title_only, f_menu]
        rt = _ClockedRuntime(frames)

        def _fake_monotonic() -> float:
            rt.clock += 1.0
            return rt.clock

        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_fake_monotonic):
            res = cook_loop(
                rt,
                self.vision_16x9,
                max_rounds=1,
                auto_max_batch=False,
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.stop_reason, "max_rounds_reached")
        self.assertEqual(rt.clicks[-1], (590, 660))

    def test_auto_cook_caps_deadline_on_unclosable_reward_screen(self) -> None:
        """Repeated reward dismissals must still hit a hard timeout if the screen never closes."""
        f_menu = self._make_main_16x9()
        f_reward = self._make_reward_16x9(with_continue=True)

        class _ClockedRuntime(FakeStoveRuntime):
            def __init__(self, frames: list[np.ndarray]):
                super().__init__(frames)
                self.clock = 300.0

        rt = _ClockedRuntime([f_menu, f_menu, f_menu, f_reward])

        def _fake_monotonic() -> float:
            rt.clock += 1.0
            return rt.clock

        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_fake_monotonic):
            res = cook_loop(
                rt,
                self.vision_16x9,
                max_rounds=1,
                auto_max_batch=False,
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
                round_clear_timeout_sec=10.0,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.rounds, 0)
        self.assertEqual(res.stop_reason, "round_timeout")

    def test_auto_cook_caps_deadline_on_unclosable_skip_screen(self) -> None:
        """Continuous `[Esc] 跳过` hits must still hit hard deadlines in both preflight and round loops."""
        f_menu = self._make_main_16x9()
        f_skip = np.full((720, 1280, 3), (60, 70, 80), dtype=np.uint8)
        paste_rgba(f_skip, self.esc_rgba, 1127, 31)
        paste_rgba(f_skip, self.ico_rgba, 1229, 30)

        class _ClockedRuntime(FakeStoveRuntime):
            def __init__(self, frames: list[np.ndarray]):
                super().__init__(frames)
                self.clock = 400.0

        # Case 1: stuck skip screen during round loop hits hard `round_timeout`.
        rt_round = _ClockedRuntime([f_menu, f_menu, f_menu, f_skip])

        def _tick_round() -> float:
            rt_round.clock += 1.0
            return rt_round.clock

        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_tick_round):
            res_round = cook_loop(
                rt_round,
                self.vision_16x9,
                max_rounds=1,
                auto_max_batch=False,
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
                round_clear_timeout_sec=10.0,
            )

        self.assertTrue(res_round.succeeded)
        self.assertEqual(res_round.rounds, 0)
        self.assertEqual(res_round.stop_reason, "round_timeout")
        self.assertGreater(res_round.esc_presses, 0)

        # Case 2: stuck skip screen during preflight hits hard `cooking_ui_not_found`.
        rt_preflight = _ClockedRuntime([f_skip])

        def _tick_preflight() -> float:
            rt_preflight.clock += 1.0
            return rt_preflight.clock

        with patch("obsyc.agent.task_control.task_time.monotonic", side_effect=_tick_preflight):
            res_preflight = cook_loop(
                rt_preflight,
                self.vision_16x9,
                max_rounds=1,
                auto_max_batch=False,
                settle_sec=0.0,
                double_check_sec=0.0,
                poll_sec=0.0,
                start_wait_sec=3.0,
            )

        self.assertFalse(res_preflight.succeeded)
        self.assertEqual(res_preflight.stop_reason, "cooking_ui_not_found")
        self.assertGreater(res_preflight.esc_presses, 0)
