"""Regression tests for monthly/season pass combined popups and startup overlay guards in ui_overlays."""
from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

from obsyc.agent.daily.runtime import FULL_ROI, OCRHit
from obsyc.agent.ui_overlays import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    REWARD_BLANK_POINT,
    _matches_blocking_overlay_texts,
    dismiss_blocking_popup,
    dismiss_startup_reward_popup,
    has_startup_unsafe_overlay_text,
    recover_pre_eat_daily_card,
    try_dismiss_daily_reward_popup,
)


def _hit_inside_roi(hit: OCRHit, roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    bx, by, bw, bh = hit.box
    return bx >= rx and by >= ry and (bx + bw) <= (rx + rw) and (by + bh) <= (ry + rh)


class _OverlayReplayRuntime:
    capture_vertical_scale = 1.0
    capture_horizontal_scale = 1.0

    def __init__(self, frames: list[np.ndarray], ocr_map: dict[int, list[OCRHit]]):
        self._frames = list(frames)
        self._ocr_map = ocr_map
        self.stopped = False
        self.clicks: list[tuple[int, int, bool]] = []
        self.logs: list[str] = []

    def capture(self) -> np.ndarray:
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]

    def sleep(self, _seconds: float) -> None:
        return None

    def log(self, text: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(text)

    def diagnostic(self, *_args, **_kwargs):
        return None

    def click(self, x: int, y: int, *, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        del post_delay
        self.clicks.append((x, y, hold_alt))
        return True

    def press_key(self, *_args, **_kwargs) -> bool:
        return True

    def ocr(self, *, roi=FULL_ROI, frame=None) -> list[OCRHit]:
        rx, ry, rw, rh = (int(v) for v in roi)
        hits = self._ocr_map.get(id(frame), ())
        return [h for h in hits if _hit_inside_roi(h, (rx, ry, rw, rh))]


class TestMonthlyAndSeasonPassOverlayCoverage(unittest.TestCase):
    def test_classifier_supports_season_pass_variants_en_and_vi(self) -> None:
        for texts in (
            ["种星月卡每日福利", "季卡每日赠礼", "点击任意处领取奖励"],
            ["季卡每日福利", "点击空白处领取奖励"],
            ["季卡", "15天", "每日赠礼"],
            ["Season Pass Daily Gift", "Tap anywhere to collect"],
            ["Season Pass", "Daily Rewards", "Click anywhere to claim"],
            ["Quà Mỗi Ngày Thẻ Mùa", "Nhấn vào chỗ bất kỳ để nhận thưởng"],
            ["Phúc Li Mi Ngày Thė", "Tháng Uom Sao", "Nhn vào ch bt k đ nhân thưng"],
        ):
            with self.subTest(texts=texts):
                self.assertEqual(_matches_blocking_overlay_texts(texts), "monthly_card")

        # Forbidden variants stay rejected across CN / EN / VI.
        for bad in (
            ["Season Pass Daily Gift", "Renew", "Tap anywhere to collect"],
            ["Season Pass Daily Gift", "Buy", "Tap anywhere to collect"],
            ["Quà Mỗi Ngày Thẻ Mua", "Nhấn vào chỗ bất kỳ để nhận thưởng"],
            ["Quà Mỗi Ngày Thẻ Mùa", "Gia hạn", "Nhấn vào chỗ bất kỳ để nhận thưởng"],
            ["季卡", "立即购买", "点击任意处领取奖励"],
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(_matches_blocking_overlay_texts(bad))

    def test_side_by_side_dual_pass_and_right_hud_behind_modal_dismiss_cleanly(self) -> None:
        # Real-world #1032 / #1055 case: translucent monthly+season pass popup over main HUD where
        # full-frame OCR also sees top-right HUD icons (活动中心 / 星海唤舟 / 络米足迹 at x >= 840)
        # AND right-side season pass title extends past old x=1080 into x=958..1158.
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        reward_frame = np.full((720, 1280, 3), 48, dtype=np.uint8)
        hud_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        right_hud = [
            OCRHit("活动中心", (860, 42, 80, 24)),
            OCRHit("星海唤舟", (950, 42, 80, 24)),
            OCRHit("络米足迹", (1050, 42, 80, 24)),
        ]
        ocr_map = {
            id(card_frame): [
                *right_hud,
                OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
                OCRHit("季卡每日赠礼", (960, 240, 180, 28)),
                OCRHit("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            id(reward_frame): [
                *right_hud,
                OCRHit("获得物品", (555, 180, 170, 34)),
                OCRHit("点击屏幕继续", (555, 650, 170, 28)),
            ],
            id(hud_frame): right_hud,
        }

        # 1. dismiss_blocking_popup (fishing patrol / #1032 path)
        rt_patrol = _OverlayReplayRuntime([reward_frame, hud_frame], ocr_map)
        cleared, latest = dismiss_blocking_popup(rt_patrol, card_frame, defer_monthly_card_with_skip=True)
        self.assertTrue(cleared)
        self.assertIs(latest, hud_frame)
        self.assertEqual(rt_patrol.clicks, [(*REWARD_BLANK_POINT, False), (*REWARD_BLANK_POINT, False)])

        # 2. recover_pre_eat_daily_card (stamina recovery path)
        rt_eat = _OverlayReplayRuntime([reward_frame, hud_frame], ocr_map)
        self.assertTrue(recover_pre_eat_daily_card(rt_eat, card_frame))
        self.assertEqual(rt_eat.clicks, [(*REWARD_BLANK_POINT, False), (*REWARD_BLANK_POINT, False)])

        # 3. try_dismiss_daily_reward_popup (daily vip_card module path)
        rt_daily = _OverlayReplayRuntime([reward_frame, hud_frame], ocr_map)
        status = try_dismiss_daily_reward_popup(rt_daily, card_frame, ocr_map[id(card_frame)])
        self.assertEqual(status, "cleared")
        self.assertEqual(rt_daily.clicks, [(*REWARD_BLANK_POINT, False), (*REWARD_BLANK_POINT, False)])

    def test_split_and_merged_season_monthly_titles_work_in_named_pass_recovery(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        hud_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cases = (
            [OCRHit("种星月卡每日福利 季卡每日赠礼", (360, 220, 560, 30)), OCRHit("点击任意处领取奖励", (567, 682, 146, 17))],
            [OCRHit("季卡", (828, 240, 70, 26)), OCRHit("每日赠礼", (828, 272, 110, 26)), OCRHit("点击任意处领取奖励", (567, 682, 146, 17))],
            [OCRHit("季卡每日福利", (828, 271, 143, 27)), OCRHit("点击任意处领取奖励", (567, 682, 146, 17))],
            [OCRHit("Season Pass", (800, 220, 160, 28)), OCRHit("Daily Gift", (800, 255, 140, 26)), OCRHit("Tap anywhere to collect", (500, 660, 260, 26))],
        )
        for hits in cases:
            with self.subTest(hits=[h.text for h in hits]):
                rt = _OverlayReplayRuntime([hud_frame], {id(card_frame): hits, id(hud_frame): []})
                self.assertTrue(recover_pre_eat_daily_card(rt, card_frame))
                self.assertEqual(rt.clicks, [(*REWARD_BLANK_POINT, False)])

    def test_dismiss_blocking_popup_handles_vietnamese_and_english_season_pass(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        hud_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cases = (
            [
                OCRHit("Season Pass Daily Gift", (780, 230, 280, 28)),
                OCRHit("Tap anywhere to collect", (500, 660, 260, 26)),
            ],
            [
                OCRHit("Quà Mồi Ngày Thė", (958, 238, 199, 22)),
                OCRHit("Mùa", (1106, 258, 52, 23)),
                OCRHit("Nhn vào ch bt k đ nhân thưng", (516, 696, 368, 23)),
            ],
        )
        for hits in cases:
            with self.subTest(hits=[h.text for h in hits]):
                rt = _OverlayReplayRuntime([hud_frame], {id(card_frame): hits, id(hud_frame): []})
                cleared, latest = dismiss_blocking_popup(rt, card_frame, defer_monthly_card_with_skip=True)
                self.assertTrue(cleared)
                self.assertIs(latest, hud_frame)
                self.assertEqual(rt.clicks, [(*REWARD_BLANK_POINT, False)])

    def test_startup_unsafe_text_guard_allows_welcome_toast_and_blocks_login_privacy_title(self) -> None:
        self.assertFalse(has_startup_unsafe_overlay_text(["欢迎进入游戏", "种星月卡每日福利", "点击任意处领取奖励"]))
        self.assertFalse(has_startup_unsafe_overlay_text(["每日登录奖励", "获得物品", "点击屏幕继续"]))
        for unsafe in (
            ["验证码", "点击继续"],
            ["密码登录"],
            ["扫码登录"],
            ["用户协议与隐私政策"],
            ["发现新版本", "资源更新"],
            ["• 进入游戏 •"],
            ["点击屏幕进入游戏"],
            ["Privacy Policy", "Tap anywhere to continue"],
            ["Verification Code"],
        ):
            with self.subTest(unsafe=unsafe):
                self.assertTrue(has_startup_unsafe_overlay_text(unsafe))

    def test_dismiss_startup_reward_popup_supplements_missing_prompt_from_prompt_roi(self) -> None:
        # Simulate full-frame OCR dropping the tiny 17px bottom prompt on a renewal-reminder card
        # while cropped BLOCKING_PROMPT_ROI detects it cleanly.
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        hud_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        full_hits = [
            OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
            OCRHit("剩余3天可前往续费", (360, 340, 240, 28)),
        ]
        prompt_hits = [OCRHit("点击任意处领取奖励", (567, 682, 146, 17))]
        clicks: list[tuple[int, int, bool]] = []
        seen_rois: list[tuple[int, int, int, int]] = []

        def _ocr(*, roi=FULL_ROI, frame=None):
            seen_rois.append(tuple(roi))
            if frame is hud_frame:
                return []
            if tuple(roi) == BLOCKING_PROMPT_ROI:
                return prompt_hits
            return full_hits

        rt = Mock(
            stopped=False,
            capture_vertical_scale=1.0,
            capture_horizontal_scale=1.0,
            capture=Mock(return_value=hud_frame),
            ocr=Mock(side_effect=_ocr),
            click=Mock(side_effect=lambda x, y, *, post_delay=0.45, hold_alt=False: clicks.append((x, y, hold_alt)) is None),
            log=Mock(),
            diagnostic=Mock(),
        )
        status, latest = dismiss_startup_reward_popup(rt, card_frame, clicked_enter=True)
        self.assertEqual(status, "cleared")
        self.assertIs(latest, hud_frame)
        self.assertIn(BLOCKING_PROMPT_ROI, seen_rois)
        self.assertEqual(clicks, [(*REWARD_BLANK_POINT, False)])


if __name__ == "__main__":
    unittest.main()
