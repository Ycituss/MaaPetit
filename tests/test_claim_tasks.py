"""Offline Protocol-fake unit tests for unified claim_assist & claim_tasks flows."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import unittest
from unittest import mock

import numpy as np
import pytest

from obsyc.agent.action import claim_tasks
from obsyc.agent.claim_assist import (
    ENCYCLOPEDIA_HEADER_ROI,
    ENCYCLOPEDIA_RETURN_PT,
    ENCYCLOPEDIA_SETTLE_CONFIRM_ROI,
    ENCYCLOPEDIA_SETTLE_SKIP_ROI,
    ENCYCLOPEDIA_SETTLE_TEXT_ROI,
    FOOTPRINTS_CARDS_ROI,
    FOOTPRINTS_DAILY_HINT_ROI,
    FOOTPRINTS_DAILY_REWARD_ROI,
    FOOTPRINTS_HEADER_ROI,
    FOOTPRINTS_SCROLL_DURATION_MS,
    FOOTPRINTS_SCROLL_END,
    FOOTPRINTS_SCROLL_END_HOLD_MS,
    FOOTPRINTS_SCROLL_POST_DELAY,
    FOOTPRINTS_SCROLL_PT,
    FOOTPRINTS_SCROLL_START,
    FOOTPRINTS_SCROLL_WHEEL_DELTA,
    FOOTPRINTS_SCROLL_WHEEL_STEPS,
    FOOTPRINTS_TOP_TABS_ROI,
    _ClaimDriver,
    _FOOTPRINTS_SCROLL,
    _load_bgr_cached,
    load_resource_bgr,
)
from obsyc.agent.shared.reward_page import PROMPTS_ROI
from obsyc.agent.shared.world_hud import NAMES_ROI

from tests._reads import read_in_place


@pytest.fixture(autouse=True)
def _stand_ins_read_in_place(monkeypatch):
    read_in_place(monkeypatch)


@dataclass(frozen=True)
class _FakeHit:
    text: str
    box: tuple[int, int, int, int]


@dataclass
class _FakeClaimRuntime:
    """Narrow Protocol-compatible test double for standalone daily claim actions (zero monkeypatching)."""

    screen: str = "main_hud"
    background: bool = False
    stopped: bool = False
    frame_factory: Callable[[str], np.ndarray | None] | None = None
    ocr_handler: Callable[[str, tuple[str, ...], tuple[int, int, int, int] | None, bool], _FakeHit | None] | None = None
    on_click: Callable[[str, int, int], str | None] | None = None
    on_key: Callable[[str, int], str | None] | None = None
    scroll_result: bool = True

    clicks: list[tuple[int, int]] = field(default_factory=list)
    keys: list[int] = field(default_factory=list)
    scrolls: list[tuple[int, int, int, int, float]] = field(default_factory=list)
    swipes: list[tuple[int, int, int, int, int, int, float]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)

    def _use_background_input(self) -> bool:
        return self.background

    def capture(self) -> np.ndarray | None:
        if self.frame_factory is not None:
            return self.frame_factory(self.screen)
        return np.full((720, 1280, 3), (50, 55, 60), dtype=np.uint8)

    def find_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: tuple[int, int, int, int] | None = None,
        frame: np.ndarray | None = None,
        exact: bool = False,
    ) -> _FakeHit | None:
        del frame
        kws = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        if self.ocr_handler is not None:
            return self.ocr_handler(self.screen, kws, roi, exact)
        return None

    def wait_for_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: tuple[int, int, int, int] | None = None,
        timeout: float = 4.0,
        exact: bool = False,
    ) -> _FakeHit | None:
        del timeout
        return self.find_text(patterns, roi=roi, frame=self.capture(), exact=exact)

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.clicks.append((x, y))
        if self.on_click is not None:
            nxt = self.on_click(self.screen, x, y)
            if nxt is not None:
                self.screen = nxt
        return True

    def click_box(self, box: tuple[int, int, int, int], *, post_delay: float = 0.0) -> bool:
        x, y, w, h = box
        return self.click(x + w // 2, y + h // 2, post_delay=post_delay)

    def click_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: tuple[int, int, int, int] | None = None,
        post_delay: float = 0.0,
        exact: bool = False,
    ) -> _FakeHit | None:
        hit = self.find_text(patterns, roi=roi, frame=self.capture(), exact=exact)
        if hit is not None:
            self.click_box(hit.box, post_delay=post_delay)
        return hit

    def press_key(self, target: int | str, *, post_delay: float = 0.0, allow_brief_focus: bool = False) -> bool:
        del post_delay, allow_brief_focus
        code = int(target) if isinstance(target, int) else ord(target)
        self.keys.append(code)
        if self.on_key is not None:
            nxt = self.on_key(self.screen, code)
            if nxt is not None:
                self.screen = nxt
        return True

    def scroll(self, x: int, y: int, *, dy: int = -120, steps: int = 1, post_delay: float = 0.0) -> bool:
        self.scrolls.append((x, y, dy, steps, post_delay))
        return self.scroll_result

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 160,
        end_hold_ms: int = 300,
        post_delay: float = 0.0,
    ) -> bool:
        self.swipes.append((x1, y1, x2, y2, duration_ms, end_hold_ms, post_delay))
        return True

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def log(self, message: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(message)


class TestClaimAssistInfrastructure(unittest.TestCase):
    def test_load_resource_bgr_caches_readonly_templates(self) -> None:
        _load_bgr_cached.cache_clear()
        tpl1 = load_resource_bgr("ui/gift_badge.png")
        tpl2 = load_resource_bgr("ui/gift_badge.png")
        self.assertIsNotNone(tpl1)
        self.assertIs(tpl1, tpl2)
        assert tpl1 is not None
        self.assertEqual(tpl1.ndim, 3)
        self.assertFalse(tpl1.flags.writeable)
        self.assertGreaterEqual(_load_bgr_cached.cache_info().hits, 1)
        self.assertIsNone(load_resource_bgr("ui/__does_not_exist__.png"))

    def test_claim_driver_uses_runtime_defaults_and_scroll_fallback(self) -> None:
        rt = _FakeClaimRuntime(scroll_result=False)
        driver = _ClaimDriver.from_runtime(rt)
        driver.click_box((100, 200, 40, 20), 0.5)
        self.assertEqual(rt.clicks, [(120, 210)])

        driver.scroll_viewport(_FOOTPRINTS_SCROLL)
        self.assertEqual(
            rt.scrolls,
            [
                (
                    FOOTPRINTS_SCROLL_PT[0],
                    FOOTPRINTS_SCROLL_PT[1],
                    FOOTPRINTS_SCROLL_WHEEL_DELTA,
                    FOOTPRINTS_SCROLL_WHEEL_STEPS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            ],
        )
        self.assertEqual(
            rt.swipes,
            [
                (
                    FOOTPRINTS_SCROLL_START[0],
                    FOOTPRINTS_SCROLL_START[1],
                    FOOTPRINTS_SCROLL_END[0],
                    FOOTPRINTS_SCROLL_END[1],
                    FOOTPRINTS_SCROLL_DURATION_MS,
                    FOOTPRINTS_SCROLL_END_HOLD_MS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            ],
        )

    def test_claim_driver_tolerates_minimal_runtime_without_log_or_sleep(self) -> None:
        class _MinimalRuntime:
            stopped = False

            def find_text(self, *_a, **_kw):
                return None

        driver = _ClaimDriver.from_runtime(
            _MinimalRuntime(),
            capture_fn=lambda: None,
            click_fn=lambda *_a: True,
        )
        driver.log("safe no-op")
        self.assertTrue(driver.sleep(0.1))
        self.assertFalse(driver.stopped())


class TestJapaneseClaims(unittest.TestCase):
    def test_mail_tabs_and_claim_all_use_recognized_positions(self) -> None:
        def ocr(screen, kws, roi, exact):
            if screen == "hud":
                return _FakeHit("バッグ", (1190, 40, 60, 20)) if "バッグ" in kws else None
            for text, box in (
                ("パフポスト", (40, 20, 100, 20)),
                ("日常", (100, 70, 40, 20)),
                ("システム", (280, 70, 80, 20)),
                ("一括受取", (260, 640, 80, 20)),
            ):
                if text in kws:
                    return _FakeHit(text, box)
            return None

        rt = _FakeClaimRuntime(screen="mail", ocr_handler=ocr, on_key=lambda _, key: "hud" if key == 27 else None)
        self.assertTrue(claim_tasks.ClaimMailAction()._run_with_runtime(rt))
        self.assertEqual(rt.clicks, [(120, 80), (300, 650), (320, 80), (300, 650)])

    def test_event_claims_require_exact_japanese_labels(self) -> None:
        unsafe = [_FakeHit(label, (350, 120, 100, 20)) for label in (
            "購入して受け取る", "交換して一括受取", "受取済み", "報酬受取条件", "购买领取",
        )]
        for label in ("受け取る", "一括受取", "報酬を受け取る", "领取全部"):
            with self.subTest(label=label):
                rt = mock.Mock(stopped=False)
                rt.ocr.side_effect = [[*unsafe, _FakeHit(label, (800, 530, 120, 30))], unsafe]
                with mock.patch.object(claim_tasks, "dismiss_reward_popup"):
                    self.assertEqual(claim_tasks.ClaimEventsAction()._claim_safe_buttons(rt), 1)
                rt.click_box.assert_called_once_with((800, 530, 120, 30), post_delay=0.8)

    def test_footprints_permanent_tab_identifies_open_page(self) -> None:
        def ocr(screen, kws, roi, exact):
            if roi == FOOTPRINTS_HEADER_ROI and "常設" in kws:
                return _FakeHit("常設", (116, 25, 41, 21))
            return None

        rt = _FakeClaimRuntime(ocr_handler=ocr)
        with mock.patch.object(claim_tasks, "claim_footprints_current_page", return_value=(0, 0)) as claim, \
                mock.patch.object(claim_tasks, "_finish_phone_subpage"):
            self.assertTrue(claim_tasks.ClaimFootprintsAction()._run_with_runtime(rt))
        claim.assert_called_once()
        self.assertEqual(rt.keys, [])
        self.assertEqual(rt.clicks, [])

    def test_encyclopedia_value_page_is_not_the_main_desk(self) -> None:
        def ocr(screen, kws, roi, exact):
            if roi == ENCYCLOPEDIA_HEADER_ROI and any(word in screen for word in kws):
                return _FakeHit(screen, (50, 20, 150, 25))
            return None

        for title, main, value in (
            ("万象フォリオ", True, False),
            ("万象フォリオ値", False, True),
            ("万象フォリオ 収集値", False, True),
            ("収集値", False, False),
        ):
            with self.subTest(title=title):
                rt = _FakeClaimRuntime(screen=title, ocr_handler=ocr)
                frame = rt.capture()
                self.assertEqual(claim_tasks.is_encyclopedia_main_header(rt, frame), main)
                self.assertEqual(claim_tasks.is_encyclopedia_value_header(rt, frame), value)


class TestClaimTasksUnifiedActions(unittest.TestCase):
    def test_claim_footprints_action_delegates_permanent_and_daily_orbit_to_shared_engine(self) -> None:
        badge_tpl = load_resource_bgr("ui/gift_badge.png")
        if badge_tpl is None:
            self.skipTest("gift_badge template missing")
        th, tw = badge_tpl.shape[:2]

        blank = np.full((720, 1280, 3), (45, 50, 55), dtype=np.uint8)
        daily_badged = blank.copy()
        bx, by = FOOTPRINTS_DAILY_REWARD_ROI[0] + 180, FOOTPRINTS_DAILY_REWARD_ROI[1] + 60
        daily_badged[by : by + th, bx : bx + tw] = badge_tpl

        state = {"perm_left": 2, "daily_left": 1}

        def _frame(screen: str) -> np.ndarray:
            if screen == "fp_daily" and state["daily_left"] > 0:
                return daily_badged
            return blank

        def _ocr(
            screen: str,
            kws: tuple[str, ...],
            roi: tuple[int, int, int, int] | None,
            exact: bool,
        ) -> _FakeHit | None:
            del exact
            if screen == "main_hud" and roi == NAMES_ROI and "星湾" in kws:
                return _FakeHit("星湾", (1020, 20, 60, 24))
            if screen in ("fp_daily", "fp_perm") and roi == FOOTPRINTS_HEADER_ROI and "足迹手册" in kws:
                return _FakeHit("足迹手册", (40, 20, 120, 36))
            if screen == "fp_daily" and roi == FOOTPRINTS_DAILY_HINT_ROI and "每日足迹行为" in kws:
                return _FakeHit("每日足迹行为", (60, 200, 160, 30))
            if screen == "fp_daily" and roi == FOOTPRINTS_TOP_TABS_ROI and "常驻" in kws:
                return _FakeHit("常驻", (120, 20, 60, 30))
            if screen in ("fp_perm", "fp_daily") and roi == FOOTPRINTS_TOP_TABS_ROI and "每日" in kws:
                return _FakeHit("每日", (260, 20, 60, 30))
            if screen == "fp_perm" and roi == FOOTPRINTS_CARDS_ROI and "领取" in kws and state["perm_left"] > 0:
                return _FakeHit("领取", (900, 260, 80, 36))
            if screen == "reward_popup" and roi == PROMPTS_ROI and "点击屏幕继续" in kws:
                return _FakeHit("点击屏幕继续", (580, 650, 120, 24))
            return None

        prev_before_popup = ["fp_perm"]

        def _click(screen: str, x: int, y: int) -> str | None:
            if screen == "fp_daily" and 120 <= x <= 180 and 20 <= y <= 50:
                return "fp_perm"
            if screen == "fp_perm" and 260 <= x <= 320 and 20 <= y <= 50:
                return "fp_daily"
            if screen == "fp_perm" and 900 <= x <= 980 and 260 <= y <= 296 and state["perm_left"] > 0:
                state["perm_left"] -= 1
                prev_before_popup[0] = "fp_perm"
                return "reward_popup"
            if screen == "fp_daily" and x >= 860 and y >= 400 and state["daily_left"] > 0:
                state["daily_left"] -= 1
                prev_before_popup[0] = "fp_daily"
                return "reward_popup"
            if screen == "reward_popup":
                return prev_before_popup[0]
            return None

        def _key(screen: str, code: int) -> str | None:
            if screen == "main_hud" and code == ord("L"):
                # Simulate landing directly on 「每日」 so permanent-tab switch is also exercised.
                return "fp_daily"
            if screen in ("fp_perm", "fp_daily") and code == 27:
                return "main_hud"
            return None

        rt = _FakeClaimRuntime(
            screen="main_hud",
            frame_factory=_frame,
            ocr_handler=_ocr,
            on_click=_click,
            on_key=_key,
        )
        ok = claim_tasks.ClaimFootprintsAction()._run_with_runtime(rt)
        self.assertTrue(ok)
        self.assertEqual(rt.screen, "main_hud")
        self.assertEqual(state["perm_left"], 0)
        self.assertEqual(state["daily_left"], 0)
        self.assertIn(ord("L"), rt.keys)
        self.assertTrue(any("常驻 2 项，每日绕圈 1 次" in msg for msg in rt.logs))

    def test_claim_footprints_action_stops_immediately_without_closing_when_stopped(self) -> None:
        rt = _FakeClaimRuntime(screen="fp_perm")

        def _ocr(
            screen: str,
            kws: tuple[str, ...],
            roi: tuple[int, int, int, int] | None,
            exact: bool,
        ) -> _FakeHit | None:
            del exact
            if screen == "fp_perm" and roi == FOOTPRINTS_HEADER_ROI and "足迹手册" in kws:
                return _FakeHit("足迹手册", (40, 20, 120, 36))
            if screen == "fp_perm" and roi == FOOTPRINTS_CARDS_ROI and "领取" in kws:
                rt.stopped = True
                return None
            return None

        rt.ocr_handler = _ocr
        ok = claim_tasks.ClaimFootprintsAction()._run_with_runtime(rt)
        self.assertFalse(ok)
        self.assertEqual(rt.keys, [])
        self.assertFalse(any("完成" in msg for msg in rt.logs))

    def test_claim_encyclopedia_action_claims_open_value_page_then_main_desk_category(self) -> None:
        badge_tpl = load_resource_bgr("ui/gift_badge.png")
        if badge_tpl is None:
            self.skipTest("gift_badge template missing")
        th, tw = badge_tpl.shape[:2]

        blank = np.full((720, 1280, 3), (45, 50, 55), dtype=np.uint8)
        main_with_plant_badge = blank.copy()
        px, py = 615, 200  # Top-right of 植物 (584, 238)
        main_with_plant_badge[py : py + th, px : px + tw] = badge_tpl

        # Category frame with expanded dark-brown bar + 1 badge inside milestone bar ROI.
        cat_with_bar_badge = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        bx, by = 520, 628
        cat_with_bar_badge[by : by + th, bx : bx + tw] = badge_tpl

        state = {"value_left": 1, "plant_left": 1}

        def _frame(screen: str) -> np.ndarray:
            if screen == "enc_main" and state["plant_left"] > 0:
                return main_with_plant_badge
            if screen == "enc_plant" and state["plant_left"] > 0:
                return cat_with_bar_badge
            return blank

        def _ocr(
            screen: str,
            kws: tuple[str, ...],
            roi: tuple[int, int, int, int] | None,
            exact: bool,
        ) -> _FakeHit | None:
            del exact
            if screen == "enc_value" and roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                return _FakeHit("万象收藏值", (40, 20, 120, 30))
            if screen == "enc_main" and roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                return _FakeHit("万象收藏", (40, 20, 100, 30))
            if screen == "enc_value" and "领取" in kws and state["value_left"] > 0:
                return _FakeHit("领取", (900, 520, 60, 30))
            if screen == "enc_value_confirm" and roi == ENCYCLOPEDIA_SETTLE_CONFIRM_ROI and "确认" in kws:
                return _FakeHit("确认", (1000, 640, 80, 36))
            if screen == "main_hud" and roi == NAMES_ROI and "星湾" in kws:
                return _FakeHit("星湾", (1020, 20, 60, 24))
            return None

        def _click(screen: str, x: int, y: int) -> str | None:
            if screen == "enc_value" and 900 <= x <= 960 and 520 <= y <= 550 and state["value_left"] > 0:
                state["value_left"] -= 1
                return "enc_value"
            if screen in ("enc_value", "enc_plant") and (x, y) == ENCYCLOPEDIA_RETURN_PT:
                return "enc_main"
            if screen == "enc_main" and (x, y) == (584, 238):
                return "enc_plant"
            if screen == "enc_plant" and 480 <= x <= 530 and 630 <= y <= 680 and state["plant_left"] > 0:
                state["plant_left"] -= 1
                return "enc_plant"
            return None

        def _key(screen: str, code: int) -> str | None:
            if screen == "enc_main" and code == 27:
                return "main_hud"
            return None

        rt = _FakeClaimRuntime(
            screen="enc_value",
            frame_factory=_frame,
            ocr_handler=_ocr,
            on_click=_click,
            on_key=_key,
        )
        ok = claim_tasks.ClaimEncyclopediaAction()._run_with_runtime(rt)
        self.assertTrue(ok)
        self.assertEqual(rt.screen, "main_hud")
        self.assertEqual(state["value_left"], 0)
        self.assertEqual(state["plant_left"], 0)
        self.assertIn((584, 238), rt.clicks)
        self.assertTrue(any("共领取 2 项收藏奖励" in msg for msg in rt.logs))

    def test_claim_encyclopedia_background_clicks_skip_on_record_card_without_stealing_focus(self) -> None:
        badge_tpl = load_resource_bgr("ui/gift_badge.png")
        if badge_tpl is None:
            self.skipTest("gift_badge template missing")
        th, tw = badge_tpl.shape[:2]

        blank = np.full((720, 1280, 3), (45, 50, 55), dtype=np.uint8)
        main_with_value_badge = blank.copy()
        vx, vy = 165, 615  # Top-right of 当前收藏值 (147, 655)
        main_with_value_badge[vy : vy + th, vx : vx + tw] = badge_tpl

        splash_a = np.full((720, 1280, 3), (60, 180, 220), dtype=np.uint8)
        splash_b = splash_a.copy()
        splash_b[520:640, 580:700] = (180, 245, 255)
        splash_tick = [0]
        state = {"value_left": 1}

        def _frame(screen: str) -> np.ndarray:
            if screen == "enc_main" and state["value_left"] > 0:
                return main_with_value_badge
            if screen == "p1_splash":
                splash_tick[0] += 1
                return splash_a if splash_tick[0] % 2 == 1 else splash_b
            return blank

        def _ocr(
            screen: str,
            kws: tuple[str, ...],
            roi: tuple[int, int, int, int] | None,
            exact: bool,
        ) -> _FakeHit | None:
            if screen == "enc_main" and roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                return _FakeHit("万象收藏", (60, 23, 89, 23))
            if screen == "p1_splash" and roi == ENCYCLOPEDIA_SETTLE_TEXT_ROI and "新的万象记录" in kws:
                return _FakeHit("有79条新的万象记录", (430, 262, 416, 45))
            if screen == "p2_card" and roi == ENCYCLOPEDIA_SETTLE_SKIP_ROI and "跳过" in kws:
                return _FakeHit("跳过", (1177, 22, 75, 24))
            if screen == "p3_value" and roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                return _FakeHit("万象收藏值", (68, 21, 113, 27))
            if screen == "p3_value" and "领取" in kws and exact and state["value_left"] > 0:
                return _FakeHit("领取", (605, 524, 70, 27))
            if screen == "phone" and roi == claim_tasks.PHONE_APPS_ROI and "万象收藏" in kws:
                return _FakeHit("万象收藏", (200, 300, 80, 30))
            return None

        def _click(screen: str, x: int, y: int) -> str | None:
            if screen == "enc_main" and (x, y) == (147, 655):
                return "p1_splash"
            if screen == "p1_splash" and (x, y) == (640, 660):
                return "p2_card"
            if screen == "p2_card" and 1177 <= x <= 1252 and 22 <= y <= 46:
                return "p3_value"
            if screen == "p3_value" and 605 <= x <= 675 and 524 <= y <= 551 and state["value_left"] > 0:
                state["value_left"] -= 1
                return "p3_value"
            if screen == "p3_value" and (x, y) == ENCYCLOPEDIA_RETURN_PT:
                return "enc_main"
            if screen == "enc_main" and (x, y) == claim_tasks.CLOSE_X_FALLBACK:
                return "phone"
            return None

        rt = _FakeClaimRuntime(
            screen="enc_main",
            background=True,
            frame_factory=_frame,
            ocr_handler=_ocr,
            on_click=_click,
        )
        ok = claim_tasks.ClaimEncyclopediaAction()._run_with_runtime(rt)
        self.assertTrue(ok)
        self.assertEqual(rt.screen, "phone")
        self.assertEqual(state["value_left"], 0)
        # In background mode, skip & return click buttons directly instead of pressing Esc.
        self.assertEqual(rt.keys, [])
        self.assertIn((147, 655), rt.clicks)
        self.assertIn((640, 660), rt.clicks)
        self.assertIn((1214, 34), rt.clicks)
        self.assertIn((640, 537), rt.clicks)
        self.assertTrue(any("共领取 1 项收藏奖励" in msg for msg in rt.logs))

    def test_claim_mail_action_uses_shared_popup_dismiss_and_optional_delete_read(self) -> None:
        popups = {"active": False}

        def _ocr(
            screen: str,
            kws: tuple[str, ...],
            roi: tuple[int, int, int, int] | None,
            exact: bool,
        ) -> _FakeHit | None:
            del exact
            if popups["active"] and roi == PROMPTS_ROI and "点击屏幕继续" in kws:
                return _FakeHit("点击屏幕继续", (580, 650, 120, 24))
            if screen == "mail" and roi == (20, 15, 480, 120) and "飞件箱" in kws and not popups["active"]:
                return _FakeHit("飞件箱", (40, 25, 90, 32))
            if screen == "mail" and roi == claim_tasks.MAIL_TABS_ROI:
                if "日常飞件" in kws:
                    return _FakeHit("日常飞件", (110, 75, 80, 30))
                if "系统飞件" in kws:
                    return _FakeHit("系统飞件", (295, 75, 80, 30))
            if screen == "mail" and roi == claim_tasks.MAIL_CLAIM_ALL_ROI and "领取全部" in kws:
                return _FakeHit("领取全部", (280, 645, 90, 32))
            if screen == "mail" and roi == claim_tasks.MAIL_DELETE_READ_ROI and "删除已读" in kws:
                return _FakeHit("删除已读", (80, 645, 90, 32))
            if screen == "mail" and roi == (380, 320, 520, 260) and "确认" in kws:
                return _FakeHit("确认", (600, 440, 80, 32))
            if screen == "main_hud" and roi == NAMES_ROI and "星湾" in kws:
                return _FakeHit("星湾", (1020, 20, 60, 24))
            return None

        def _click(screen: str, x: int, y: int) -> str | None:
            if popups["active"] and (x, y) == (640, 675):
                popups["active"] = False
                return screen
            if screen == "mail" and 280 <= x <= 370 and 645 <= y <= 677:
                popups["active"] = True
            return None

        def _key(screen: str, code: int) -> str | None:
            if screen == "mail" and code == 27:
                return "main_hud"
            return None

        rt = _FakeClaimRuntime(screen="mail", ocr_handler=_ocr, on_click=_click, on_key=_key)
        ok = claim_tasks.ClaimMailAction()._run_with_runtime(rt, delete_read=True)
        self.assertTrue(ok)
        self.assertEqual(rt.screen, "main_hud")
        self.assertFalse(popups["active"])
        self.assertEqual(rt.clicks.count((640, 675)), 2)
        self.assertTrue(any("并清理已读" in msg for msg in rt.logs))

    def test_vision_helpers_guard_none_and_undersized_frames(self) -> None:
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        rt = _FakeClaimRuntime()
        self.assertIsNone(claim_tasks._match_template_center(None, tiny, (0, 0, 10, 10)))
        self.assertIsNone(claim_tasks._match_template_center(tiny, tiny, (0, 0, 50, 50)))
        self.assertFalse(claim_tasks._is_main_hud(rt, None))
        self.assertFalse(claim_tasks._is_phone_open(rt, None))
        self.assertFalse(claim_tasks._is_card_claimed(None, 500, 500))
        self.assertFalse(claim_tasks._has_red_dot(None, (0, 0, 20, 20)))
        self.assertFalse(claim_tasks._has_redeem_inline_error(None))
        self.assertFalse(claim_tasks._has_redeem_inline_error(tiny))


class _FakeClock:
    """可手动推进的单调时钟，用来离线验证 #363 的渲染宽限期。"""

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class TestEnsurePhoneOpenRenderGrace(unittest.TestCase):
    """#363：手机面板弹出后的空白加载帧不能被当成残留子页面关掉。"""

    def _runtime(self, clock: _FakeClock, *, stop_at: float | None = None) -> _FakeClaimRuntime:
        rt = _FakeClaimRuntime(background=True)

        def fake_sleep(seconds: float) -> None:
            rt.sleeps.append(seconds)
            clock.advance(seconds)
            if stop_at is not None and clock.t >= stop_at:
                rt.stopped = True

        rt.sleep = fake_sleep  # type: ignore[method-assign]
        return rt

    def test_background_blank_frame_is_waited_out_instead_of_closed(self) -> None:
        clock = _FakeClock()
        rt = self._runtime(clock)
        # 主界面只在前 0.05s 成立：按下 Esc 后画面就是空白加载帧，1.2s 后才渲染出手机内容。
        patches = (
            mock.patch.object(claim_tasks, "task_time", clock),
            mock.patch.object(claim_tasks, "_is_phone_open", lambda _rt, _f: clock.t >= 1.2),
            mock.patch.object(claim_tasks, "_is_main_hud", lambda _rt, _f: clock.t < 0.05),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        ok = claim_tasks._ensure_phone_open(rt)

        self.assertTrue(ok, "空白帧渲染完成前不应放弃/关闭手机")
        # 只按了一次 Esc：宽限期内没有再次发 Esc，也没有点关闭。
        self.assertEqual(rt.keys, [27])
        self.assertEqual(rt.clicks, [])
        self.assertGreaterEqual(clock.t, 1.2)
        self.assertLess(clock.t, claim_tasks.PHONE_RENDER_GRACE_S)

    def test_stop_during_render_grace_aborts_immediately(self) -> None:
        clock = _FakeClock()
        rt = self._runtime(clock, stop_at=0.5)
        patches = (
            mock.patch.object(claim_tasks, "task_time", clock),
            mock.patch.object(claim_tasks, "_is_phone_open", lambda _rt, _f: False),
            mock.patch.object(claim_tasks, "_is_main_hud", lambda _rt, _f: clock.t < 0.05),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        ok = claim_tasks._ensure_phone_open(rt)

        self.assertFalse(ok)
        self.assertEqual(rt.keys, [27])
        self.assertEqual(rt.clicks, [])
        # 停止后应立刻退出，不会把 3 秒宽限期走完。
        self.assertLess(clock.t, claim_tasks.PHONE_RENDER_GRACE_S)


if __name__ == "__main__":
    unittest.main()
