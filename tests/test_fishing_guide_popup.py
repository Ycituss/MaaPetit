"""Regression tests for the feature-guide dialogs that interrupt AFK fishing (e.g. 「什么是「印象灯塔」？」)."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from obsyc.agent.daily.runtime import FULL_ROI, OCRHit
from obsyc.agent.fishing_vision import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    GUIDE_CONFIRM_BUTTON_POINT,
    _matches_blocking_overlay_texts,
    detect_guide_confirm_popup,
    dismiss_fishing_blocking_popup,
    has_fishing_blocking_popup_cue,
    has_fishing_guide_popup,
    recover_unknown_fishing_overlay,
)

# Measured on a real 16:10 fullscreen capture: pill spans x 535..746, y 565..615 in 1280x720.
_PILL_BOX = (535, 565, 211, 50)
_PILL_BGR = (217, 250, 255)
_DIM_BGR = (25, 50, 60)


def _guide_frame(*, backdrop: tuple[int, int, int] = _DIM_BGR, pill: tuple[int, int, int, int] = _PILL_BOX) -> np.ndarray:
    frame = np.full((720, 1280, 3), backdrop, dtype=np.uint8)
    x, y, w, h = pill
    cv2.rectangle(frame, (x, y), (x + w, y + h), _PILL_BGR, -1)
    return frame


@dataclass(frozen=True)
class _Hit:
    text: str
    box: tuple[int, int, int, int]


class _Replay:
    """Minimal runtime replay: the guide dialog stays until its acknowledgement pill is clicked."""

    stopped = False

    def __init__(self, *, button="学会了", title="什么是「印象灯塔」？", body="「印象灯塔」记录了星球的社交印象。",
                 keep_visible=False, button_box=_PILL_BOX):
        self.popup = _guide_frame()
        self.closed = np.full((720, 1280, 3), (120, 150, 170), dtype=np.uint8)
        self.button = button
        self.title = title
        self.body = body
        self.keep_visible = keep_visible
        self.button_box = button_box
        self.clicks: list[tuple[int, int, bool]] = []
        self.keys: list[object] = []
        self.logs: list[str] = []

    def ocr(self, *, roi, frame):
        if frame is not self.popup:
            return []
        hits: list[_Hit] = []
        if roi == BLOCKING_MODAL_ROI:
            hits.append(_Hit(self.title, (440, 425, 400, 30)))
            hits.append(_Hit(self.body, (300, 470, 680, 60)))
        if roi == BLOCKING_PROMPT_ROI:
            hits.append(_Hit(self.button, self.button_box))
        return [h for h in hits if h.text]

    def click(self, x, y, *, post_delay=0.0, hold_alt=False):
        self.clicks.append((x, y, hold_alt))
        return True

    def press_key(self, key, *, post_delay=0.0):
        self.keys.append(key)

    def capture(self):
        return self.popup if self.keep_visible or not self.clicks else self.closed

    def sleep(self, seconds):
        pass

    def log(self, message, **kwargs):
        self.logs.append(message)


class GuideConfirmClassifierTests(unittest.TestCase):
    def test_acknowledgement_pill_is_classified_as_guide_confirm(self) -> None:
        for button in ("学会了", "知道了", "我知道了", "明白了", "好的", "Got it"):
            with self.subTest(button=button):
                self.assertEqual(
                    _matches_blocking_overlay_texts(["什么是「印象灯塔」？", button]),
                    "guide_confirm",
                )

    def test_ocr_noise_around_the_pill_label_still_matches(self) -> None:
        for button in (" 学会了 ", "学会了。", "「学会了」"):
            with self.subTest(button=button):
                self.assertEqual(_matches_blocking_overlay_texts([button]), "guide_confirm")

    def test_pill_keyword_inside_body_text_is_not_a_match(self) -> None:
        # Only a whole OCR line may match; a sentence containing the keyword must never click.
        self.assertIsNone(_matches_blocking_overlay_texts(["学会了之后可以前往印象灯塔"]))
        self.assertIsNone(_matches_blocking_overlay_texts(["知道了这件事的来龙去脉"]))

    def test_unsafe_dialogs_next_to_an_acknowledgement_pill_are_rejected(self) -> None:
        for texts in (
            ["购买月卡", "好的"],
            ["续费提醒", "知道了"],
            ["确定退出游戏吗？", "好的"],
            ["取消", "好的"],
            ["分解后不可恢复", "明白了"],
        ):
            with self.subTest(texts=texts):
                self.assertIsNone(_matches_blocking_overlay_texts(texts))

    def test_existing_overlay_kinds_are_unaffected(self) -> None:
        self.assertEqual(
            _matches_blocking_overlay_texts(["种星月卡每日福利", "点击任意处领取奖励"]),
            "monthly_card",
        )
        self.assertEqual(_matches_blocking_overlay_texts(["好友互动总结"]), "friend_summary")


class GuideConfirmDetectorTests(unittest.TestCase):
    def test_detector_locates_the_pill_on_the_measured_capture(self) -> None:
        xy = detect_guide_confirm_popup(_guide_frame())
        self.assertIsNotNone(xy)
        self.assertAlmostEqual(xy[0], GUIDE_CONFIRM_BUTTON_POINT[0], delta=4)
        self.assertAlmostEqual(xy[1], GUIDE_CONFIRM_BUTTON_POINT[1], delta=4)
        self.assertTrue(has_fishing_guide_popup(_guide_frame()))

    def test_detector_is_resolution_independent(self) -> None:
        frame = _guide_frame()
        for size in ((1920, 1080), (2560, 1440), (1280, 800)):
            with self.subTest(size=size):
                scaled = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
                xy = detect_guide_confirm_popup(scaled)
                self.assertIsNotNone(xy)
                self.assertAlmostEqual(xy[0], 640, delta=12)

    def test_bright_scenery_never_triggers_the_detector(self) -> None:
        self.assertIsNone(detect_guide_confirm_popup(np.full((720, 1280, 3), (200, 220, 235), np.uint8)))
        self.assertIsNone(detect_guide_confirm_popup(np.zeros((720, 1280, 3), np.uint8)))
        self.assertIsNone(detect_guide_confirm_popup(np.zeros((40, 60, 3), np.uint8)))

    def test_pill_on_bright_backdrop_and_off_center_pills_are_rejected(self) -> None:
        self.assertIsNone(detect_guide_confirm_popup(_guide_frame(backdrop=(180, 200, 190))))
        self.assertIsNone(detect_guide_confirm_popup(_guide_frame(pill=(100, 565, 211, 50))))
        # A tall bright panel is not an acknowledgement pill.
        self.assertIsNone(detect_guide_confirm_popup(_guide_frame(pill=(535, 420, 211, 190))))

    def test_broad_gate_keeps_social_popups_and_adds_guide_popups(self) -> None:
        self.assertTrue(has_fishing_blocking_popup_cue(_guide_frame()))
        grass = np.full((720, 1280, 3), (120, 145, 70), dtype=np.uint8)
        self.assertFalse(has_fishing_blocking_popup_cue(grass))


class GuideConfirmDismissTests(unittest.TestCase):
    def test_guide_dialog_is_confirmed_and_reported_dismissed(self) -> None:
        runtime = _Replay()
        cleared, newest = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertTrue(cleared)
        self.assertIs(newest, runtime.closed)
        self.assertEqual(runtime.clicks, [(*GUIDE_CONFIRM_BUTTON_POINT, False)])
        self.assertTrue(any("功能引导弹窗" in m for m in runtime.logs))

    def test_pill_is_clicked_at_its_ocr_box_center(self) -> None:
        runtime = _Replay(button_box=(560, 570, 160, 44))
        cleared, _ = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertTrue(cleared)
        self.assertEqual(runtime.clicks, [(640, 592, False)])

    def test_guide_still_visible_after_ocr_dropout_is_not_cleared(self) -> None:
        runtime = _Replay(keep_visible=True)
        original = runtime.ocr
        runtime.ocr = lambda **kwargs: [] if runtime.clicks else original(**kwargs)
        cleared, _ = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertFalse(cleared)
        self.assertEqual(len(runtime.clicks), 1)
        self.assertFalse(runtime.keys)

    def test_guide_requires_matching_visual_and_ocr_boxes(self) -> None:
        for visual, box in ((False, _PILL_BOX), (True, (680, 550, 210, 46)), (True, (600, 540, 0, 0))):
            with self.subTest(visual=visual, box=box):
                runtime = _Replay(button="知道了", button_box=box)
                if not visual:
                    runtime.popup[:] = _DIM_BGR
                self.assertFalse(dismiss_fishing_blocking_popup(runtime, runtime.popup)[0])
                self.assertFalse(runtime.clicks or runtime.keys)

    def test_guide_reappears_during_verification_without_second_click(self) -> None:
        runtime = _Replay()
        runtime.capture = Mock(side_effect=[runtime.closed, runtime.popup])
        cleared, latest = dismiss_fishing_blocking_popup(runtime, runtime.popup, max_steps=1)
        self.assertFalse(cleared)
        self.assertIs(latest, runtime.popup)
        self.assertEqual(len(runtime.clicks), 1)
        self.assertFalse(runtime.keys)

    def test_reappearance_on_second_check_revalidates_and_escalates(self) -> None:
        runtime = _Replay()
        runtime.capture = Mock(side_effect=[runtime.closed, runtime.popup] * 2 + [runtime.closed] * 2)
        cleared, latest = dismiss_fishing_blocking_popup(runtime, runtime.popup, max_steps=3)
        self.assertTrue(cleared)
        self.assertIs(latest, runtime.closed)
        self.assertEqual(runtime.clicks, [(*GUIDE_CONFIRM_BUTTON_POINT, False), (*GUIDE_CONFIRM_BUTTON_POINT, True)])
        self.assertEqual(len(runtime.keys), 1)

    def test_stop_during_second_check_prevents_capture(self) -> None:
        runtime = _Replay()
        runtime.sleep = lambda _: setattr(runtime, "stopped", True)
        runtime.capture = Mock(return_value=runtime.closed)
        self.assertFalse(dismiss_fishing_blocking_popup(runtime, runtime.popup, max_steps=1)[0])
        runtime.capture.assert_called_once()

    def test_unreadable_pill_text_never_clicks(self) -> None:
        runtime = _Replay(button="")
        cleared, _ = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertFalse(cleared)
        self.assertEqual(runtime.clicks, [])
        self.assertTrue(any("未识别到安全的确认按钮文字" in m for m in runtime.logs))

    def test_unsafe_dialog_is_never_clicked(self) -> None:
        runtime = _Replay(title="确定退出游戏吗？", body="退出后将无法继续挂机")
        cleared, _ = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertFalse(cleared)
        self.assertEqual(runtime.clicks, [])

    def test_stuck_dialog_escalates_to_alt_click_then_escape(self) -> None:
        runtime = _Replay(keep_visible=True)
        cleared, newest = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertFalse(cleared)
        self.assertIs(newest, runtime.popup)
        self.assertEqual(runtime.clicks[:2], [(*GUIDE_CONFIRM_BUTTON_POINT, False),
                                              (*GUIDE_CONFIRM_BUTTON_POINT, True)])
        self.assertTrue(runtime.keys)


class UnknownFishingOverlayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.blocked = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.idle = np.ones_like(self.blocked)
        self.box = (1110, 642, 48, 25)
        self.runtime = SimpleNamespace(
            stopped=False, ocr=Mock(return_value=[]), click=Mock(return_value=True),
            sleep=Mock(), capture=Mock(return_value=self.blocked),
        )

    def recover(self) -> bool:
        return recover_unknown_fishing_overlay(
            self.runtime, self.blocked, is_blocked=lambda frame: frame is not self.idle,
        )

    def test_guide_can_advance_and_recover_on_the_fifth_click(self) -> None:
        self.runtime.ocr.side_effect = [
            [OCRHit(label, self.box)] for label in ("下一个", "下一步", "继续", "Next", "Skip")
        ]
        self.runtime.capture.side_effect = [self.blocked] * 4 + [self.idle]
        self.assertTrue(self.recover())
        self.assertEqual(self.runtime.click.call_count, 5)
        self.runtime.click.assert_called_with(1134, 654, post_delay=0.45, hold_alt=True)
        self.assertEqual(self.runtime.ocr.call_args.kwargs["roi"], FULL_ROI)

    def test_daily_card_prompt_handles_single_double_and_missing_titles(self) -> None:
        for titles, prompt in (
            (["种星月卡每日福利", "季卡每日赠礼"], "点击任意处领取奖励"),
            (["季卡每日赠礼"], "点击空白处领取奖励。"),
            (["种星月卡每日福利"], "点击空白处领取"),
            ([], "点击任意处领取奖励"),
        ):
            with self.subTest(titles=titles, prompt=prompt):
                self.runtime.click.reset_mock()
                self.runtime.ocr.return_value = [
                    *(OCRHit(title, (380 + i * 300, 230, 180, 30)) for i, title in enumerate(titles)),
                    OCRHit(prompt, (530, 620, 200, 30)),
                ]
                self.runtime.capture.return_value = self.idle
                self.assertTrue(self.recover())
                self.runtime.click.assert_called_once_with(160, 540, post_delay=0.45, hold_alt=True)

    def test_daily_card_rechecks_before_dismissing_item_reward(self) -> None:
        reward = np.full_like(self.blocked, 20)
        for prompt in ("点击屏幕继续", "点击空白处继续", "点击空白处关闭", "点击任意处继续", "继续"):
            with self.subTest(prompt=prompt):
                self.runtime.click.reset_mock()
                self.runtime.ocr.side_effect = [
                    [OCRHit("季卡每日赠礼", (520, 220, 180, 30))],
                    [OCRHit("获得物品", (550, 180, 160, 35)), OCRHit(prompt, (555, 640, 170, 32))],
                ]
                self.runtime.capture.side_effect = [reward, self.idle]
                self.assertTrue(self.recover())
                self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (160, 540)])
                self.assertIs(self.runtime.ocr.call_args.kwargs["frame"], reward)

    def test_reward_detail_then_item_grid_are_closed_on_separate_frames(self) -> None:
        self.runtime.log = Mock()
        card = [OCRHit("季卡每日赠礼", (500, 180, 200, 30))]
        owned = OCRHit("持有 7", (845, 275, 58, 24))
        reward = [OCRHit("获得物品", (560, 160, 160, 30))]
        detail_frame = np.full_like(self.blocked, 10)
        grid_frame = np.full_like(self.blocked, 20)
        for detail in ([owned], [*reward, owned]):
            with self.subTest(detail=detail):
                self.runtime.click.reset_mock()
                self.runtime.ocr.side_effect = [card, detail, reward]
                self.runtime.capture.side_effect = [detail_frame, grid_frame, self.idle]
                self.assertTrue(self.recover())
                self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540)] * 3)
                self.assertEqual(self.runtime.capture.call_count, 3)
                self.runtime.capture.reset_mock()

    def test_owned_is_not_a_global_trigger_or_permission_to_click_unsafe_screens(self) -> None:
        self.runtime.log = Mock()
        owned = OCRHit("持有", (836, 276, 60, 25))
        self.runtime.ocr.return_value = [owned]
        self.assertFalse(self.recover())
        self.runtime.click.assert_not_called()
        card = [OCRHit("种星月卡每日福利", (500, 180, 220, 30))]
        for hits in ([OCRHit("持有7", (350, 276, 60, 25))], [OCRHit("持有", owned.box, 0.4)],
                     [OCRHit("持有物品", owned.box)], [owned, OCRHit("立即购买", self.box)],
                     [owned, OCRHit("支付", self.box)], [owned, OCRHit("跳过", self.box)]):
            with self.subTest(hits=hits):
                self.runtime.click.reset_mock()
                self.runtime.ocr.side_effect = [card, hits]
                self.assertFalse(self.recover())
                self.runtime.click.assert_called_once_with(160, 540, post_delay=0.45, hold_alt=True)

    def test_detail_retry_is_bounded_and_never_reports_a_stuck_detail_as_closed(self) -> None:
        self.runtime.log = Mock()
        item = [OCRHit("持有7", (845, 275, 58, 24))]
        self.runtime.ocr.side_effect = [[OCRHit("获得物品", (560, 160, 160, 30))], item, item, item]
        self.assertFalse(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540)] * 3)

    def test_daily_module_closes_item_details_and_reward_after_card(self) -> None:
        from obsyc.agent.daily.modules import run_vip_card

        self.runtime.log = Mock()
        self.runtime.ocr.side_effect = [
            [OCRHit("季卡每日赠礼", (500, 180, 200, 30))],
            [OCRHit("持有7", (845, 275, 58, 24))],
            [OCRHit("获得物品", (560, 160, 160, 30))], [],
        ]
        res = run_vip_card(self.runtime, {})
        self.assertEqual(res.status, "done")
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540)] * 3)
        self.assertEqual(self.runtime.capture.call_count, 4)

    def test_daily_module_falls_back_on_unclicked_vip_screen_and_stops_on_risk_or_stuck(self) -> None:
        from obsyc.agent.daily.modules import run_vip_card

        self.runtime.log = Mock()
        self.runtime.ui = SimpleNamespace(
            claim_visible_rewards=Mock(return_value=1),
            dismiss_popups=Mock(return_value=0),
        )
        # Loose VIP card screen without strict daily-card banner falls back to button claim.
        self.runtime.ocr.return_value = [
            OCRHit("种星月卡", (500, 180, 140, 30)),
            OCRHit("立即领取", (560, 520, 140, 34)),
        ]
        res = run_vip_card(self.runtime, {})
        self.assertEqual(res.status, "done")
        self.runtime.click.assert_not_called()
        self.runtime.ui.claim_visible_rewards.assert_called_once()

        # Risky screen must stop immediately without falling back to button claim.
        self.runtime.ui.claim_visible_rewards.reset_mock()
        self.runtime.ocr.return_value = [
            OCRHit("种星月卡每日福利", (480, 180, 220, 30)),
            OCRHit("立即续费", self.box),
        ]
        res_risk = run_vip_card(self.runtime, {})
        self.assertEqual(res_risk.status, "not_found")
        self.runtime.click.assert_not_called()
        self.runtime.ui.claim_visible_rewards.assert_not_called()

        # Stuck card after blank clicks must report not_found without falling back.
        self.runtime.ocr.return_value = [OCRHit("季卡每日赠礼", (500, 180, 200, 30))]
        res_stuck = run_vip_card(self.runtime, {})
        self.assertEqual(res_stuck.status, "not_found")
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (160, 540)])
        self.runtime.ui.claim_visible_rewards.assert_not_called()

    def test_reward_recovery_waits_out_transition_frame_and_hands_off_underlying_guide(self) -> None:
        card = [OCRHit("季卡每日赠礼", (500, 180, 200, 30))]
        reward = [OCRHit("获得物品", (560, 160, 160, 30))]
        transition = np.full_like(self.blocked, 12)
        reward_frame = np.full_like(self.blocked, 24)

        self.runtime.ocr.side_effect = [card, [], reward]
        self.runtime.capture.side_effect = [transition, reward_frame, self.idle]
        self.assertTrue(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (160, 540)])
        self.runtime.sleep.assert_called_once_with(0.45)

        self.runtime.click.reset_mock()
        self.runtime.sleep.reset_mock()
        guide_frame = np.full_like(self.blocked, 30)
        self.runtime.ocr.side_effect = [card, [OCRHit("Skip", self.box)]]
        self.runtime.capture.side_effect = [guide_frame, self.idle]
        self.assertTrue(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (1134, 654)])

    def test_blocking_popup_continues_to_guide_confirm_after_reward_layers(self) -> None:
        self.runtime.log = Mock()
        card = [OCRHit("季卡每日赠礼", (500, 180, 200, 30))]
        guide = [OCRHit("知道了", (560, 575, 160, 32))]
        guide_frame = _guide_frame()

        def ocr(*, roi, frame):
            if frame is self.idle:
                return []
            if frame is guide_frame:
                return guide if roi in (BLOCKING_PROMPT_ROI, FULL_ROI) else []
            return card if roi in (BLOCKING_MODAL_ROI, FULL_ROI) else []

        self.runtime.ocr.side_effect = ocr
        self.runtime.capture.side_effect = [guide_frame, self.idle, self.idle]
        cleared, latest = dismiss_fishing_blocking_popup(self.runtime, self.blocked)
        self.assertTrue(cleared)
        self.assertIs(latest, self.idle)
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (640, 591)])

    def test_reward_item_detail_roi_scales_for_ultrawide_panels(self) -> None:
        self.runtime.log = Mock()
        self.runtime.capture_horizontal_scale = 0.744
        card = [OCRHit("季卡每日赠礼", (500, 180, 200, 30))]
        # On 21:9, centred panel x=755 compresses toward 640 -> ~726, left of the 16:9 ROI (740).
        owned_uw = [OCRHit("持有 7", (700, 275, 52, 24))]
        reward = [OCRHit("获得物品", (560, 160, 160, 30))]
        detail_frame = np.full_like(self.blocked, 10)
        grid_frame = np.full_like(self.blocked, 20)
        self.runtime.ocr.side_effect = [card, owned_uw, reward]
        self.runtime.capture.side_effect = [detail_frame, grid_frame, self.idle]
        self.assertTrue(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540)] * 3)

    def test_coastal_card_variants_recheck_the_last_click(self) -> None:
        self.runtime.log = Mock()
        self.runtime.capture.return_value = self.idle
        for titles, prompt in (
            (["PLANET NURTURING PASS", "Daily Rewards"], "Click anywhere to claim"),
            (["种星月卡每日福利", "剩余3天可前往续费"], "点击空白处领取奖励"),
            (["种星月卡", "每日福利"], ""),
            (["每日福利领取"], ""),
            (["Loomix Co. 季卡 每日赠礼"], ""),
            ([], "点击任意处 领取奖励"),
            ([], "点击领取奖励"),
            ([], "领取今日奖励"),
        ):
            with self.subTest(titles=titles, prompt=prompt):
                self.runtime.click.reset_mock()
                modal = [OCRHit(label, (440, 160 + i * 60, 300, 32)) for i, label in enumerate(titles)]
                bottom = [OCRHit(prompt, (510, 620, 240, 30))] if prompt else []

                def ocr(*, roi, frame):
                    if frame is self.idle:
                        return []
                    return {BLOCKING_MODAL_ROI: modal, BLOCKING_PROMPT_ROI: bottom, FULL_ROI: modal + bottom}.get(roi, [])

                self.runtime.ocr.side_effect = ocr
                cleared, latest = dismiss_fishing_blocking_popup(
                    self.runtime, self.blocked, defer_monthly_card_with_skip=True, max_steps=1,
                )
                self.assertTrue(cleared)
                self.assertIs(latest, self.idle)
                self.runtime.click.assert_called_once()
                self.assertEqual(self.runtime.click.call_args.args, (160, 540))
                self.assertIs(self.runtime.ocr.call_args.kwargs["frame"], self.idle)

    def test_last_click_does_not_clear_a_stuck_card(self) -> None:
        self.runtime.log = Mock()
        self.runtime.ocr.return_value = [OCRHit("点击空白处领取奖励", (510, 620, 240, 30))]
        cleared, _ = dismiss_fishing_blocking_popup(
            self.runtime, self.blocked, defer_monthly_card_with_skip=True, max_steps=1,
        )
        self.assertFalse(cleared)
        self.runtime.click.assert_called_once()

    def test_english_claim_after_stacked_guide(self) -> None:
        card = [OCRHit("Planet Nurturing Pass", (410, 170, 320, 30)),
                OCRHit("Daily Rewards", (480, 260, 200, 30)), OCRHit("Tap anywhere to collect", (490, 630, 280, 30))]
        self.runtime.ocr.side_effect = [[*card, OCRHit("Skip", self.box)], card]
        self.runtime.capture.side_effect = [self.blocked, self.idle]
        self.assertTrue(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(1134, 654), (160, 540)])

    def test_renewal_reminder_requires_title_and_prompt_and_never_overrides_risk(self) -> None:
        title = OCRHit("种星月卡每日福利", (480, 220, 210, 30))
        prompt = OCRHit("点击空白处领取奖励", (510, 620, 240, 30))
        reminder = OCRHit("剩余 3 天可前往续费", (450, 340, 300, 30))
        for hits in ([title, reminder], [prompt, reminder], [title, prompt, OCRHit("立即续费", self.box)],
                     [title, prompt, reminder, OCRHit("支 付", self.box)],
                     [title, prompt, reminder, OCRHit("兑换", self.box)],
                     [title, prompt, reminder, OCRHit("购买", self.box)]):
            with self.subTest(hits=hits):
                self.runtime.ocr.return_value = hits
                self.assertFalse(self.recover())
                self.runtime.click.assert_not_called()
        self.runtime.ocr.return_value = [title, reminder, prompt]
        self.runtime.capture.return_value = self.idle
        self.assertTrue(self.recover())
        self.runtime.click.assert_called_once_with(160, 540, post_delay=0.45, hold_alt=True)

    def test_daily_card_retry_is_bounded_and_requires_fresh_safe_evidence(self) -> None:
        claim = OCRHit("点击空白处领取奖励", (540, 637, 200, 28))
        self.runtime.ocr.return_value = [claim]
        self.assertFalse(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (160, 540)])
        self.runtime.click.reset_mock()
        self.assertFalse(self.recover())
        self.runtime.click.assert_not_called()  # An exhausted card cannot restart immediately.

    def test_card_retry_stops_on_new_purchase_evidence(self) -> None:
        claim = OCRHit("点击空白处领取奖励", (540, 637, 200, 28))
        self.runtime.ocr.side_effect = [[claim]] + [[claim, OCRHit("立即购买", self.box)]] * 4
        self.assertFalse(self.recover())
        self.runtime.click.assert_called_once_with(160, 540, post_delay=0.45, hold_alt=True)

    def test_daily_card_rejects_ambiguous_unrelated_and_unsafe_text(self) -> None:
        box = (540, 640, 200, 28)
        claim = OCRHit("点击任意处领取奖励", box)
        title = OCRHit("季卡每日赠礼", (420, 220, 160, 25))
        for hits in (
            [OCRHit("季卡", self.box)], [OCRHit("领取奖励", box)],
            [OCRHit("说明：点击任意处领取奖励后继续", box)],
            [OCRHit(claim.text, box, 0.4)], [OCRHit(claim.text, (510, 220, 200, 28))],
            [claim, OCRHit("点击空白处领取奖励", (545, 580, 200, 28))],
            [title, OCRHit("跳过", self.box, 0.3), claim],
            [title, claim, OCRHit("兑换", self.box)], [claim, OCRHit("充值", self.box)],
            [title, OCRHit("立即续费", self.box)], [claim, OCRHit("支付", self.box)],
            [claim, OCRHit("抽奖", self.box)], [claim, OCRHit("退出游戏", self.box)],
        ):
            with self.subTest(hits=hits):
                self.runtime.ocr.return_value = hits
                self.assertFalse(self.recover())
                self.runtime.click.assert_not_called()

    def test_coastal_daily_card_clicks_blank_and_rejects_full_screen_risks(self) -> None:
        claim = OCRHit("点击任意处领取奖励", (510, 628, 200, 30))
        title = OCRHit("季卡每日赠礼", (430, 240, 200, 30))
        self.runtime.log = Mock()
        self.runtime.capture.return_value = self.idle
        for risky in (True, False):
            def ocr(*, roi, frame):
                if frame is self.idle:
                    return []
                if roi == BLOCKING_PROMPT_ROI:
                    return [claim]
                if roi == BLOCKING_MODAL_ROI:
                    return [title]
                if roi == FULL_ROI:
                    return [title, claim, OCRHit("兑换", self.box)] if risky else [title, claim]
                return []

            self.runtime.ocr.side_effect = ocr
            cleared, _ = dismiss_fishing_blocking_popup(
                self.runtime, self.blocked, defer_monthly_card_with_skip=True,
            )
            self.assertEqual(cleared, not risky)
            if risky:
                self.runtime.click.assert_not_called()
            else:
                self.runtime.click.assert_called_once_with(160, 540, post_delay=0.75, hold_alt=False)

    def test_coastal_card_that_stays_visible_is_not_reported_as_cleared(self) -> None:
        self.runtime.log = Mock()
        self.runtime.ocr.return_value = [OCRHit("点击任意处领取奖励", (520, 620, 200, 30))]
        cleared, latest = dismiss_fishing_blocking_popup(
            self.runtime, self.blocked, defer_monthly_card_with_skip=True,
        )
        self.assertFalse(cleared)
        self.assertIs(latest, self.blocked)
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(160, 540), (160, 540)])
        self.assertEqual(self.runtime.capture.call_count, 2)

    def test_title_does_not_override_an_ambiguous_claim_prompt(self) -> None:
        self.runtime.ocr.return_value = [
            OCRHit("季卡每日赠礼", (540, 220, 180, 25)),
            OCRHit("点击任意处领取奖励", (530, 640, 200, 28)),
            OCRHit("点击空白处领取奖励", (530, 580, 200, 28)),
        ]
        self.assertFalse(self.recover())
        self.runtime.click.assert_not_called()

    def test_spaced_skip_defers_claim_even_when_skip_is_unreadable(self) -> None:
        self.runtime.log = Mock()
        card = [OCRHit("种星月卡每日福利", (450, 220, 200, 30)), OCRHit("点击空白处领取奖励", (520, 620, 200, 30))]
        for skip, valid in (
            (OCRHit("跳 过", self.box), True),
            (OCRHit("S kip", self.box), True),
            (OCRHit("跳 过", self.box, 0.3), False),
            (OCRHit("跳 过", (440, 180, 60, 25)), False),
        ):
            with self.subTest(skip=skip):
                self.runtime.click.reset_mock()
                self.runtime.ocr.return_value = [*card, skip]
                cleared, _ = dismiss_fishing_blocking_popup(
                    self.runtime, self.blocked, defer_monthly_card_with_skip=True,
                )
                self.assertFalse(cleared)
                self.runtime.click.assert_not_called()
                self.assertFalse(self.recover())
                self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(1134, 654)] * 5 if valid else [])

    def test_renewal_hint_under_guide_requires_verified_card_before_skip(self) -> None:
        title = OCRHit("种星月卡每日福利", (450, 220, 200, 30))
        hint = OCRHit("剩余3天可前往续费", (450, 320, 250, 30))
        claim = OCRHit("点击空白处领取奖励", (520, 620, 200, 30))
        skip = OCRHit("跳过", self.box)
        card = [title, hint, claim]
        for hits in ([title, hint], [hint, claim], [*card, OCRHit("立即续费", self.box)],
                     [*card, OCRHit("支付", self.box)], [title, hint, OCRHit(claim.text, claim.box, 0.4)]):
            with self.subTest(hits=hits):
                self.runtime.ocr.return_value = [*hits, skip]
                self.assertFalse(self.recover())
                self.runtime.click.assert_not_called()
        self.runtime.ocr.side_effect = [[*card, skip], card]
        self.runtime.capture.side_effect = [np.full_like(self.blocked, 20), self.idle]
        self.assertTrue(self.recover())
        self.assertEqual([c.args for c in self.runtime.click.call_args_list], [(1134, 654), (160, 540)])

    def test_risk_after_claim_is_not_a_success_even_outside_modal(self) -> None:
        self.runtime.log = Mock()
        after = np.full_like(self.blocked, 20)
        self.runtime.capture.return_value = after
        claim = OCRHit("点击空白处领取奖励", (520, 620, 200, 30))
        for steps in (1, 6):
            for risk in ("支付", "立即续费", "Purchase"):
                with self.subTest(steps=steps, risk=risk):
                    self.runtime.click.reset_mock()

                    def ocr(*, roi, frame):
                        if frame is after:
                            return [OCRHit(risk, self.box)] if roi == FULL_ROI else []
                        return [claim] if roi in (BLOCKING_PROMPT_ROI, FULL_ROI) else []

                    self.runtime.ocr.side_effect = ocr
                    cleared, latest = dismiss_fishing_blocking_popup(
                        self.runtime, self.blocked, max_steps=steps, defer_monthly_card_with_skip=True,
                    )
                    self.assertFalse(cleared)
                    self.assertIs(latest, after)
                    self.runtime.click.assert_called_once_with(160, 540, post_delay=0.75, hold_alt=False)

    def test_stacked_guide_is_skipped_before_claiming_monthly_card(self) -> None:
        monthly = np.full_like(self.blocked, 20)
        title = OCRHit("种星月卡每日福利", (630, 270, 160, 25))
        skip = OCRHit("跳过", self.box)
        claim = OCRHit("点击任意处领取奖励", (540, 675, 200, 25))
        ordinary_continue = OCRHit("继续", (600, 564, 55, 26))

        def ocr(*, roi, frame):
            if roi == BLOCKING_MODAL_ROI:
                return [title]
            if roi == BLOCKING_PROMPT_ROI:
                return [claim]
            return [title, claim, skip, ordinary_continue] if frame is self.blocked else [title, claim]

        self.runtime.ocr.side_effect = ocr
        cleared, frame = dismiss_fishing_blocking_popup(
            self.runtime, self.blocked, defer_monthly_card_with_skip=True,
        )
        self.assertFalse(cleared)
        self.assertIs(frame, self.blocked)
        self.runtime.click.assert_not_called()

        self.runtime.capture.side_effect = [monthly, self.idle]
        self.assertTrue(self.recover())
        self.assertEqual(
            [call.args for call in self.runtime.click.call_args_list],
            [(1134, 654), (160, 540)],
        )

    def test_monthly_card_is_never_clicked_while_skip_remains_visible(self) -> None:
        self.runtime.ocr.return_value = [
            OCRHit("种星月卡每日福利", (630, 270, 160, 25)), OCRHit("Skip", self.box),
        ]
        self.assertFalse(self.recover())
        self.assertEqual([call.args for call in self.runtime.click.call_args_list], [(1134, 654)] * 5)

    def test_click_blank_to_close_uses_the_confirmed_prompt_position(self) -> None:
        self.runtime.ocr.return_value = [OCRHit("点击空白处关闭。", (540, 638, 200, 26))]
        self.runtime.capture.return_value = self.idle
        self.assertTrue(self.recover())
        self.runtime.click.assert_called_once_with(640, 651, post_delay=0.45, hold_alt=True)
        self.runtime.capture.assert_called_once_with()

    def test_unresolved_overlay_stops_after_five_attempts(self) -> None:
        self.runtime.ocr.return_value = [OCRHit("跳过", self.box)]
        self.assertFalse(self.recover())
        self.assertEqual(self.runtime.click.call_count, 5)
        self.assertEqual(self.runtime.capture.call_count, 5)

    def test_unsafe_or_ambiguous_words_are_never_clicked(self) -> None:
        skip = OCRHit("跳过", self.box)
        close_prompt = OCRHit("点击空白处关闭", (540, 638, 200, 26))
        for hits in (
            [], [OCRHit("点击继续下一步", self.box)], [OCRHit("Skip", self.box, 0.4)],
            [OCRHit("说明：点击空白处关闭后继续", close_prompt.box)],
            [close_prompt, OCRHit("支付", (540, 110, 80, 25))],
            [close_prompt, skip],
            [skip, OCRHit("支付", (540, 110, 80, 25))],
            [skip, OCRHit("Delete items", (540, 110, 80, 25))],
            [skip, OCRHit("继续", (620, 550, 60, 25))],
        ):
            with self.subTest(hits=hits):
                self.runtime.ocr.return_value = hits
                self.runtime.ocr.reset_mock()
                self.assertFalse(self.recover())
                self.assertEqual(self.runtime.ocr.call_count, 5)
                self.runtime.click.assert_not_called()

    def test_manual_stop_after_ocr_prevents_clicking(self) -> None:
        def stop_during_ocr(**_):
            self.runtime.stopped = True
            return [OCRHit("跳过", self.box)]

        self.runtime.ocr.side_effect = stop_during_ocr
        self.assertFalse(self.recover())
        self.runtime.click.assert_not_called()
        self.runtime.capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
