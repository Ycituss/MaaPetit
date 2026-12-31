"""Offline unit tests for resident assist performance optimizations & Footprints/Omnidex auto-claim."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from obsyc.agent.claim_assist import (
    _get_badge_matcher,
    CollectionAssistVision,
    ENCYCLOPEDIA_CAPSULE_ROI,
    ENCYCLOPEDIA_HEADER_ROI,
    ENCYCLOPEDIA_MAIN_BADGE_ROI,
    ENCYCLOPEDIA_MILESTONE_BAR_ROI,
    ENCYCLOPEDIA_RETURN_PT,
    ENCYCLOPEDIA_SCROLL_POST_DELAY,
    ENCYCLOPEDIA_SCROLL_PT,
    ENCYCLOPEDIA_SCROLL_WHEEL_DELTA,
    ENCYCLOPEDIA_SCROLL_WHEEL_STEPS,
    ENCYCLOPEDIA_SETTLE_CARD_ROI,
    ENCYCLOPEDIA_SETTLE_SKIP_PT,
    ENCYCLOPEDIA_SETTLE_SKIP_ROI,
    FOOTPRINTS_CARDS_ROI,
    FOOTPRINTS_HEADER_KEYWORDS,
    FOOTPRINTS_HEADER_ROI,
    FOOTPRINTS_SCROLL_DURATION_MS,
    FOOTPRINTS_SCROLL_END,
    FOOTPRINTS_SCROLL_END_HOLD_MS,
    FOOTPRINTS_SCROLL_POST_DELAY,
    FOOTPRINTS_SCROLL_PT,
    FOOTPRINTS_SCROLL_START,
    FOOTPRINTS_SCROLL_WHEEL_DELTA,
    FOOTPRINTS_SCROLL_WHEEL_STEPS,
    FOOTPRINTS_SIDEBAR_ROI,
    claim_encyclopedia_category_page,
    claim_encyclopedia_collection_value_page,
    claim_encyclopedia_main_page,
    claim_footprints_current_page,
    encyclopedia_main_target,
    find_encyclopedia_group_gifts,
    find_gift_badges_roi,
    is_encyclopedia_bar_expanded,
    is_encyclopedia_main_header,
    is_encyclopedia_value_header,
)
from obsyc.agent.game_view import GameViewport, anchor_roi, hud_x, panel_x
from obsyc.agent.navigation.controller import scroll_controller, swipe_controller
from obsyc.agent.scheduling import PeriodicSchedule
from obsyc.agent.shared.reward_page import PROMPTS_ROI
from obsyc.agent.shared.world_hud import NAMES_ROI
from obsyc.agent.tongs_vision import BugNetVision, TongsVision, extract_yellow_catch_candidates

from tests._reads import read_in_place

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _stand_ins_read_in_place(monkeypatch):
    read_in_place(monkeypatch)


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


class TestResidentAssistSchedulingAndPerf(unittest.TestCase):
    def test_periodic_schedule_coalesces_nearby_deadlines(self) -> None:
        sched = PeriodicSchedule(
            {"fast": 0.10, "med": 0.20, "slow": 0.60},
            {"fast": 0.50, "med": 0.50, "slow": 1.00},
            now=0.0,
        )
        # Initial tick: all due at t=0.
        self.assertEqual(set(sched.due(0.0, coalesce_window=0.035)), {"fast", "med", "slow"})
        for name in ("fast", "med", "slow"):
            sched.checked(name, 0.0, acted=False)

        # Before earliest deadline (0.10): must never fire early even with coalesce_window.
        self.assertEqual(sched.due(0.08, coalesce_window=0.035), [])

        # Simulate slight drift on med (deadline 0.12) when fast is due at 0.10:
        sched.next_check["med"] = 0.125
        due = set(sched.due(0.10, coalesce_window=0.035))
        self.assertEqual(due, {"fast", "med"})
        # Coalesced check advances beyond its original deadline cleanly.
        sched.checked("fast", 0.10, acted=False)
        sched.checked("med", 0.10, acted=False)
        self.assertAlmostEqual(sched.next_check["fast"], 0.20, places=6)
        self.assertAlmostEqual(sched.next_check["med"], 0.20, places=6)

    def test_shared_yellow_candidates_detect_tongs_and_bug_net(self) -> None:
        tongs = TongsVision()
        bug = BugNetVision()
        if not tongs.ready or not bug.ready:
            self.skipTest("tongs/bug templates missing")

        # Dark blue frame -> zero yellow candidates -> zero masked matchTemplate work.
        blank = np.full((720, 1280, 3), (90, 50, 20), dtype=np.uint8)
        self.assertEqual(extract_yellow_catch_candidates(blank), [])
        self.assertIsNone(tongs.detect(blank, candidates=[]))
        self.assertIsNone(bug.detect(blank, candidates=[]))

        # Paste real tongs catch icon inside CATCH_SEARCH_ROI.
        tpl_dir = ROOT / "resource" / "image" / "exploration"
        tongs_rgba = cv2.imdecode(
            np.fromfile(str(tpl_dir / "tongs_catch_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        frame = np.full((720, 1280, 3), (110, 90, 75), dtype=np.uint8)
        _paste_rgba(frame, tongs_rgba, 620, 280)
        cands = extract_yellow_catch_candidates(frame)
        self.assertTrue(len(cands) >= 1)
        hit = tongs.detect(frame, candidates=cands)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertGreaterEqual(hit.icon_score, 0.82)
        # Cross-tool icon must stay rejected.
        self.assertIsNone(bug.detect(frame, candidates=cands))


class TestResidentCollectionClaimAssist(unittest.TestCase):
    def test_badge_detection_uses_current_horizontal_scale(self):
        from obsyc.agent.vision import anisotropic_scale

        tpl = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "ui" / "gift_badge.png"), np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(tpl)
        scale = 0.5
        squeezed = anisotropic_scale(tpl, scale_x=scale)
        frame = np.full((720, 1280, 3), (232, 244, 245), dtype=np.uint8)
        x, y = 200, 100
        frame[y:y + squeezed.shape[0], x:x + squeezed.shape[1]] = squeezed
        roi = (180, 80, 80, 60)
        self.assertEqual(find_gift_badges_roi(frame, tpl, roi, threshold=0.72), [])
        hits = find_gift_badges_roi(
            frame, tpl, roi, threshold=0.72, horizontal_scale=scale,
        )
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0][0], x + squeezed.shape[1] / 2, delta=3)
        self.assertAlmostEqual(hits[0][1], y + squeezed.shape[0] / 2, delta=3)

    def test_badge_matcher_is_cached_per_horizontal_scale_and_stays_small(self):
        tpl = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "ui" / "gift_badge.png"), np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(tpl)
        normal = _get_badge_matcher(tpl, 1.0)
        ultrawide = _get_badge_matcher(tpl, 0.744)
        self.assertIs(normal, _get_badge_matcher(tpl, 1.0))
        self.assertIs(ultrawide, _get_badge_matcher(tpl, 0.744))
        self.assertIsNot(normal, ultrawide)
        # The old fixed ladder built 11 cores and 40 variants for every scale.
        self.assertLessEqual(len(ultrawide[0]), 6)
        self.assertLessEqual(len(ultrawide[1]), 24)
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CollectionAssistVision()

    def test_gift_badge_pre_screen_for_footprints_and_encyclopedia(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Blank frame: zero cues.
        blank = np.full((720, 1280, 3), (60, 70, 80), dtype=np.uint8)
        badges_blank = self.vision.scan_gift_badges(blank)
        self.assertEqual(badges_blank, [])
        self.assertFalse(self.vision.has_footprints_cue(blank, badges=badges_blank))
        self.assertFalse(self.vision.has_encyclopedia_cue(blank, badges=badges_blank))

        # Paste gift badge into Footprints sidebar ROI.
        fp_frame = blank.copy()
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 50
        fp_frame[sy : sy + th, sx : sx + tw] = tpl
        fp_badges = self.vision.scan_gift_badges(fp_frame)
        self.assertTrue(len(fp_badges) >= 1)
        self.assertTrue(self.vision.has_footprints_cue(fp_frame, badges=fp_badges))

        # Paste gift badge near Omnidex "植物" (584, 238) top-right corner.
        enc_frame = blank.copy()
        ex, ey = 615, 200
        enc_frame[ey : ey + th, ex : ex + tw] = tpl
        enc_badges = self.vision.scan_gift_badges(enc_frame)
        self.assertTrue(len(enc_badges) >= 1)
        self.assertTrue(self.vision.has_encyclopedia_cue(enc_frame, badges=enc_badges))
        name, tx, ty = encyclopedia_main_target(ex + tw // 2, ey + th // 2)
        self.assertEqual(name, "植物")
        self.assertEqual((tx, ty), (584, 238))

    def test_resident_footprints_claims_visible_cards_without_closing_page(self) -> None:
        blank = np.full((720, 1280, 3), (50, 50, 50), dtype=np.uint8)
        clicks: list[tuple[int, int]] = []
        remaining_cards = [2]

        class _FakeRuntime:
            stopped = False

            def log(self, _msg, **_kw):
                pass

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                if roi == FOOTPRINTS_CARDS_ROI and "领取" in ((keywords,) if isinstance(keywords, str) else keywords) and remaining_cards[0] > 0:
                    return SimpleNamespace(text="领取", box=(900, 240, 80, 36))
                return None

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if 900 <= x <= 980 and 240 <= y <= 276 and remaining_cards[0] > 0:
                remaining_cards[0] -= 1
            return True

        perm, daily = claim_footprints_current_page(
            _FakeRuntime(),
            None,
            resident_mode=True,
            capture_fn=lambda: blank,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(perm, 2)
        self.assertEqual(daily, 0)
        # Never clicked the top-right close X (1222, 40).
        self.assertNotIn((1222, 40), clicks)

    def test_resident_encyclopedia_category_stays_on_page(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Build an expanded milestone bar frame with 1 orange gift badge on the bar.
        frame_with_badge = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        bx, by = 520, 628
        frame_with_badge[by : by + th, bx : bx + tw] = tpl
        frame_clean = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)

        clicks: list[tuple[int, int]] = []
        claimed_flag = [False]

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, frame, exact
                return None

        def _capture():
            return frame_clean if claimed_flag[0] else frame_with_badge

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if 480 <= x <= 530 and 630 <= y <= 680:
                claimed_flag[0] = True
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        # Must NOT click top-right return arrow when running in category resident mode.
        self.assertNotIn(ENCYCLOPEDIA_RETURN_PT, clicks)

    def test_encyclopedia_skips_unbadged_capsule_and_switches_directly_to_badged_second_tab(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Tab 1 active (no badge on bottom-left capsule, bright light cream page -> bar collapsed),
        # Tab 2 carries an orange gift badge in ENCYCLOPEDIA_TOP_PILL_ROI.
        tab1_frame = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_bx, tab2_by = 650, 16
        tab1_frame[tab2_by : tab2_by + th, tab2_bx : tab2_bx + tw] = tpl

        # Tab 2 after clicking: bottom-left capsule carries an orange gift badge.
        tab2_collapsed = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        cap_bx, cap_by = 250, 620
        tab2_collapsed[cap_by : cap_by + th, cap_bx : cap_bx + tw] = tpl

        # Tab 2 after expanding bottom bar (dark brown strip at y=640..688, x=380..1160) with 1 milestone badge.
        tab2_expanded = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_expanded[640:688, 380:1160] = (35, 45, 55)
        bar_bx, bar_by = 520, 628
        tab2_expanded[bar_by : bar_by + th, bar_bx : bar_bx + tw] = tpl

        # Tab 2 after claiming milestone: expanded dark bar, zero badges remaining.
        tab2_done = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
        tab2_done[640:688, 380:1160] = (35, 45, 55)

        stage = ["tab1"]
        clicks: list[tuple[int, int]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if keywords == "收集度":
                    return SimpleNamespace(text="水生生物收集度", box=(90, 635, 160, 40))
                return None

        def _capture():
            return {
                "tab1": tab1_frame,
                "tab2_collapsed": tab2_collapsed,
                "tab2_expanded": tab2_expanded,
                "tab2_done": tab2_done,
            }[stage[0]]

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if stage[0] == "tab1" and 620 <= x <= 670 and 30 <= y <= 65:
                stage[0] = "tab2_collapsed"
            elif stage[0] == "tab2_collapsed" and 140 <= x <= 220 and 630 <= y <= 680:
                stage[0] = "tab2_expanded"
            elif stage[0] == "tab2_expanded" and 480 <= x <= 530 and 630 <= y <= 680:
                stage[0] = "tab2_done"
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        # First click MUST switch straight to Tab 2 without needlessly expanding Tab 1's empty capsule.
        self.assertEqual(len(clicks), 3)
        self.assertTrue(620 <= clicks[0][0] <= 670 and 30 <= clicks[0][1] <= 65, f"unexpected first click: {clicks}")
        self.assertEqual(clicks[1], (180, 656))
        self.assertTrue(480 <= clicks[2][0] <= 530 and 630 <= clicks[2][1] <= 680)

    def test_collection_value_page_distinguishes_header_skips_claimed_and_returns_to_main(self) -> None:
        blank = np.full((720, 1280, 3), (200, 180, 110), dtype=np.uint8)
        state = ["value_claimable"]
        clicks: list[tuple[int, int]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    text = "万象收藏" if state[0] == "main" else "万象收藏值"
                    kws = (keywords,) if isinstance(keywords, str) else keywords
                    for kw in kws:
                        if (text == kw) if exact else (kw in text):
                            return SimpleNamespace(text=text, box=(70, 22, 130, 32))
                    return None
                if state[0] == "value_claimable":
                    # One claimable button ("领取") alongside already-claimed ("已领取").
                    if isinstance(keywords, tuple) and "领取" in keywords:
                        return SimpleNamespace(text="领取", box=(590, 540, 100, 44))
                elif state[0] == "value_done":
                    # Only "已领取" remains -> exact=True must NOT match!
                    if not exact and isinstance(keywords, tuple) and "领取" in keywords:
                        return SimpleNamespace(text="已领取", box=(590, 540, 100, 44))
                return None

        rt = _FakeRuntime()
        self.assertFalse(is_encyclopedia_main_header(rt, blank))
        self.assertTrue(is_encyclopedia_value_header(rt, blank))

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if state[0] == "value_claimable" and 590 <= x <= 690 and 540 <= y <= 584:
                state[0] = "value_done"
            elif state[0] == "value_done" and (x, y) == ENCYCLOPEDIA_RETURN_PT:
                state[0] = "main"
            return True

        got = claim_encyclopedia_collection_value_page(
            rt,
            None,
            return_to_main=True,
            capture_fn=lambda: blank,
            click_fn=_click,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(state[0], "main")
        self.assertEqual(clicks[-1], ENCYCLOPEDIA_RETURN_PT)
        self.assertTrue(is_encyclopedia_main_header(rt, blank))

    def test_collection_value_page_waits_through_new_record_tally_and_clicks_confirm(self) -> None:
        from obsyc.agent.claim_assist import (
            ENCYCLOPEDIA_SETTLE_CONFIRM_ROI,
            ENCYCLOPEDIA_SETTLE_TEXT_ROI,
        )

        # Build localized progress-bar animation frames (bar at y=155..180 filling across screen)
        # so full-frame mean diff stays < 1.0 while localized pixel change detects animation.
        base_settle = np.full((720, 1280, 3), (225, 240, 238), dtype=np.uint8)
        base_settle[0:160, :] = (15, 138, 200)
        anim_frames = []
        for bar_x in (200, 340, 500, 680, 860):
            f = base_settle.copy()
            f[155:180, 120:bar_x] = (60, 225, 155)
            anim_frames.append(f)

        # Timeline:
        # 0-1: intro splash ("有64条新的万象记录" / "其中包含14条稀有记录")
        # 2-6: progress bar filling animation (no "确认" yet)
        # 7: settlement breakdown ready with bottom-right "确认" button
        # 8: slide-in transition ("得心应手的记录员", before "万象收藏值" settles)
        # 9: "万象收藏值" milestone page with claimable "领取"
        # 10: reward popup ("点击屏幕继续")
        # 11: "万象收藏值" page with only "已领取" left
        # 12: returned to "万象收藏" main desk
        stage = ["splash_0"]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        logs: list[str] = []

        def _capture():
            st = stage[0]
            if st == "splash_0":
                return base_settle
            if st == "splash_1":
                return base_settle
            if st.startswith("anim_"):
                idx = int(st.split("_")[1])
                return anim_frames[idx]
            return anim_frames[-1]

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            transitions = {
                "splash_0": "splash_1",
                "splash_1": "anim_0",
                "anim_0": "anim_1",
                "anim_1": "anim_2",
                "anim_2": "anim_3",
                "anim_3": "anim_4",
                "anim_4": "confirm",
                "slide_in": "value_claimable",
            }
            if stage[0] in transitions:
                stage[0] = transitions[stage[0]]
            return True

        class _FakeRuntime:
            stopped = False

            def log(self, msg: str, **_kw):
                logs.append(msg)

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                st = stage[0]
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    if st == "main":
                        text = "万象收藏"
                    elif st in ("value_claimable", "value_done"):
                        text = "万象收藏值"
                    elif st == "slide_in":
                        text = "得心应手的记录员"
                    else:
                        return None
                    for kw in kws:
                        if (text == kw) if exact else (kw in text):
                            return SimpleNamespace(text=text, box=(72, 29, 107, 23))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_CONFIRM_ROI and st == "confirm":
                    if "确认" in kws:
                        return SimpleNamespace(text="确认", box=(1010, 650, 52, 26))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_TEXT_ROI and st in ("splash_0", "splash_1"):
                    for kw in kws:
                        if kw in "有64条新的万象记录":
                            return SimpleNamespace(text="有64条新的万象记录", box=(433, 256, 411, 42))
                    return None
                if roi == PROMPTS_ROI and st == "reward_popup":
                    for kw in kws:
                        if kw in "点击屏幕继续":
                            return SimpleNamespace(text="点击屏幕继续", box=(588, 647, 102, 22))
                    return None
                if st == "value_claimable" and "领取" in kws:
                    return SimpleNamespace(text="领取", box=(926, 543, 50, 30))
                if st == "value_done" and not exact and "领取" in kws:
                    return SimpleNamespace(text="已领取", box=(915, 543, 71, 28))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            clicks.append((x, y))
            st = stage[0]
            if st == "confirm" and 930 <= x <= 1140 and 635 <= y <= 690:
                stage[0] = "slide_in"
            elif st == "value_claimable" and 920 <= x <= 985 and 540 <= y <= 580:
                stage[0] = "reward_popup"
            elif st == "reward_popup":
                stage[0] = "value_done"
            elif st == "value_done" and (x, y) == ENCYCLOPEDIA_RETURN_PT:
                stage[0] = "main"
            return True

        got = claim_encyclopedia_collection_value_page(
            _FakeRuntime(),
            None,
            return_to_main=True,
            capture_fn=_capture,
            click_fn=_click,
            sleep_fn=_sleep,
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(stage[0], "main")
        # Must click confirm first, then claim, then dismiss reward popup, then return (never return early!).
        self.assertEqual(clicks[0], (1036, 663))
        self.assertEqual(clicks[1], (951, 558))
        self.assertEqual(clicks[2], (640, 675))
        self.assertEqual(clicks[3], ENCYCLOPEDIA_RETURN_PT)
        self.assertEqual(len(clicks), 4)
        self.assertTrue(any("确认" in msg for msg in logs))

    def test_collection_value_settle_confirm_clicked_and_ultrawide_return_uses_hud_anchor(self) -> None:
        """The return X is edge-anchored: on 21:9 it lands at hud_x(1222) = 1237, not 1222."""
        frame = np.full((720, 1280, 3), (225, 240, 238), dtype=np.uint8)
        viewport = GameViewport((3440, 1440), 0, 1440)
        state = ["confirm"]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []

        class _UltrawideRuntime:
            stopped = False
            frame_viewport = viewport

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if state[0] == "confirm" and "确认" in kws and roi is not None:
                    return SimpleNamespace(text="确认", box=(1010, 650, 52, 26))
                if state[0] == "value_done" and roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                    return SimpleNamespace(text="万象收藏值", box=(72, 29, 107, 23))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += delay
            clicks.append((x, y))
            if state[0] == "confirm" and (x, y) == (1036, 663):
                state[0] = "value_done"
            return True

        got = claim_encyclopedia_collection_value_page(
            _UltrawideRuntime(),
            None,
            return_to_main=True,
            capture_fn=lambda: frame,
            click_fn=_click,
            sleep_fn=lambda s: (clock.__setitem__(0, clock[0] + s), True)[1],
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 0)
        # Detected confirm box -> its own centre; the return X goes through the HUD anchor.
        self.assertEqual(clicks[0], (1036, 663))
        self.assertEqual(clicks[-1], (viewport.hud_x(ENCYCLOPEDIA_RETURN_PT[0]), ENCYCLOPEDIA_RETURN_PT[1]))
        self.assertGreater(clicks[-1][0], ENCYCLOPEDIA_RETURN_PT[0])

        # Static unrecognized screen (no header, no splash, no confirm): exits promptly without hanging.
        static_clock = [0.0]

        class _EmptyRuntime:
            stopped = False

            def find_text(self, *_a, **_kw):
                return None

        got_empty = claim_encyclopedia_collection_value_page(
            _EmptyRuntime(),
            None,
            return_to_main=False,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            sleep_fn=lambda s: (static_clock.__setitem__(0, static_clock[0] + s), True)[1],
            now_fn=lambda: static_clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got_empty, 0)
        self.assertLessEqual(static_clock[0], 2.5)

    def test_collection_value_page_advances_animated_splash_skips_record_card_with_esc_and_claims_multiple_milestones(
        self,
    ) -> None:
        from obsyc.agent.claim_assist import (
            ENCYCLOPEDIA_SETTLE_CARD_ROI,
            ENCYCLOPEDIA_SETTLE_SKIP_ROI,
            ENCYCLOPEDIA_SETTLE_TEXT_ROI,
        )

        # Simulate p1 with continuously glowing bottom particles (>300 changed pixels every poll),
        # which previously kept _frame_animating True forever and blocked clicking until 15s timeout.
        splash_a = np.full((720, 1280, 3), (60, 180, 220), dtype=np.uint8)
        splash_b = splash_a.copy()
        splash_b[520:640, 580:700] = (180, 245, 255)
        card_frame = np.full((720, 1280, 3), (75, 195, 230), dtype=np.uint8)
        value_frame = np.full((720, 1280, 3), (85, 200, 235), dtype=np.uint8)

        stage = ["p1"]
        splash_tick = [0]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        keys: list[int] = []
        logs: list[str] = []

        def _capture():
            st = stage[0]
            if st == "p1":
                splash_tick[0] += 1
                return splash_a if splash_tick[0] % 2 == 1 else splash_b
            if st == "p2":
                return card_frame
            return value_frame

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            if stage[0] == "p3_sliding":
                stage[0] = "p3_claim_2"
            return True

        class _FlowRuntime:
            stopped = False

            def log(self, msg: str, **_kw):
                logs.append(msg)

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                st = stage[0]
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    if st == "p4_main":
                        text = "万象收藏"
                    elif st in ("p3_claim_1", "p3_sliding", "p3_claim_2", "p3_done"):
                        text = "万象收藏值"
                    else:
                        return None
                    for kw in kws:
                        if (text == kw) if exact else (kw in text):
                            return SimpleNamespace(text=text, box=(68, 21, 113, 27))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_TEXT_ROI and st == "p1":
                    for kw in kws:
                        if kw in "有79条新的万象记录":
                            return SimpleNamespace(text="有79条新的万象记录", box=(430, 262, 416, 45))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_SKIP_ROI and st == "p2":
                    for kw in kws:
                        if kw in "跳过":
                            return SimpleNamespace(text="跳过", box=(1177, 22, 75, 24))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_CARD_ROI and st == "p2":
                    for kw in kws:
                        if kw in "总计收藏值":
                            return SimpleNamespace(text="总计收藏值", box=(637, 401, 133, 31))
                    return None
                if roi == PROMPTS_ROI and st in ("reward_1", "reward_2"):
                    for kw in kws:
                        if kw in "点击屏幕继续":
                            return SimpleNamespace(text="点击屏幕继续", box=(588, 647, 102, 22))
                    return None
                if st in ("p3_claim_1", "p3_claim_2") and "领取" in kws and exact:
                    return SimpleNamespace(text="领取", box=(605, 524, 70, 27))
                if st == "p3_done" and "领取" in kws and not exact:
                    return SimpleNamespace(text="已领取", box=(277, 524, 71, 27))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            clicks.append((x, y))
            st = stage[0]
            if st == "p1":
                stage[0] = "p2"
            elif st == "p3_claim_1" and 590 <= x <= 690 and 515 <= y <= 560:
                stage[0] = "reward_1"
            elif st == "reward_1":
                stage[0] = "p3_sliding"
            elif st == "p3_claim_2" and 590 <= x <= 690 and 515 <= y <= 560:
                stage[0] = "reward_2"
            elif st == "reward_2":
                stage[0] = "p3_done"
            return True

        def _press_key(code: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            keys.append(code)
            if code == 27 and stage[0] == "p2":
                stage[0] = "p3_claim_1"
            elif code == 27 and stage[0] == "p3_done":
                stage[0] = "p4_main"
            return True

        got = claim_encyclopedia_collection_value_page(
            _FlowRuntime(),
            None,
            return_to_main=True,
            capture_fn=_capture,
            click_fn=_click,
            press_key_fn=_press_key,
            sleep_fn=_sleep,
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 2)
        self.assertEqual(stage[0], "p4_main")
        self.assertEqual(keys, [27, 27])
        # p1 advance click + 2 centered claims + 2 reward dismissals
        self.assertEqual(clicks[0], (640, 660))
        self.assertEqual(clicks[1], (640, 537))
        self.assertEqual(clicks[2], (640, 675))
        self.assertEqual(clicks[3], (640, 537))
        self.assertEqual(clicks[4], (640, 675))
        self.assertLess(clock[0], 8.0)
        self.assertTrue(any("Esc" in msg for msg in logs))

    def test_collection_value_page_skips_record_card_via_click_fallback_and_ultrawide_return(self) -> None:
        """Without key input, the record card falls back to the top-right skip point.

        Both the skip fallback and the return X are HUD-anchored, so on 21:9 they shift
        outwards to hud_x(1195) and hud_x(1222) instead of staying at their 16:9 x.
        """
        frame = np.full((720, 1280, 3), (85, 200, 235), dtype=np.uint8)
        viewport = GameViewport((3440, 1440), 0, 1440)
        stage = ["card_with_skip"]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        skip_pt = (viewport.hud_x(ENCYCLOPEDIA_SETTLE_SKIP_PT[0]), ENCYCLOPEDIA_SETTLE_SKIP_PT[1])
        return_pt = (viewport.hud_x(ENCYCLOPEDIA_RETURN_PT[0]), ENCYCLOPEDIA_RETURN_PT[1])

        class _UltrawideCardRuntime:
            stopped = False
            frame_viewport = viewport

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                st = stage[0]
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    if st == "value_done":
                        return SimpleNamespace(text="万象收藏值", box=(68, 21, 113, 27))
                    if st == "main":
                        return SimpleNamespace(text="万象收藏", box=(60, 23, 89, 23))
                    return None
                if st == "card_with_skip" and "跳过" in kws and roi == ENCYCLOPEDIA_SETTLE_SKIP_ROI:
                    return SimpleNamespace(text="跳过", box=(1085, 22, 75, 24))
                if st == "card_only" and "总计收藏值" in kws and roi == ENCYCLOPEDIA_SETTLE_CARD_ROI:
                    return SimpleNamespace(text="总计收藏值", box=(700, 350, 133, 31))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += delay
            clicks.append((x, y))
            if stage[0] == "card_with_skip" and (x, y) == (1122, 34):
                stage[0] = "card_only"
            elif stage[0] == "card_only" and (x, y) == skip_pt:
                stage[0] = "value_done"
            elif stage[0] == "value_done" and (x, y) == return_pt:
                stage[0] = "main"
            return True

        got = claim_encyclopedia_collection_value_page(
            _UltrawideCardRuntime(),
            None,
            return_to_main=True,
            capture_fn=lambda: frame,
            click_fn=_click,
            sleep_fn=lambda s: (clock.__setitem__(0, clock[0] + s), True)[1],
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 0)
        self.assertEqual(stage[0], "main")
        self.assertEqual(clicks, [(1122, 34), skip_pt, return_pt])

    def test_collection_value_page_waits_for_milestone_cards_after_header_appears(self) -> None:
        from obsyc.agent.claim_assist import (
            ENCYCLOPEDIA_SETTLE_SKIP_ROI,
        )

        # Reproduce real log where 万象收藏值 header & subtitle appear immediately after Esc skips
        # the per-record breakdown, while milestone cards and the 领取 button fade/slide in ~0.7s later.
        card_screen = np.full((720, 1280, 3), (75, 195, 230), dtype=np.uint8)
        header_only_0 = np.full((720, 1280, 3), (120, 195, 235), dtype=np.uint8)
        header_only_1 = header_only_0.copy()
        header_only_1[260:600, 480:780] = (90, 150, 190)  # cards fading in
        cards_ready = header_only_0.copy()
        cards_ready[260:600, 480:780] = (50, 60, 75)  # 5800 milestone card rendered

        stage = ["record_card"]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        keys: list[int] = []

        def _capture():
            st = stage[0]
            if st == "record_card":
                return card_screen
            if st == "header_only_0":
                return header_only_0
            if st == "header_only_1":
                return header_only_1
            return cards_ready

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            if stage[0] == "header_only_0":
                stage[0] = "header_only_1"
            elif stage[0] == "header_only_1":
                stage[0] = "value_claimable"
            return True

        class _DelayedCardsRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                st = stage[0]
                if roi == ENCYCLOPEDIA_HEADER_ROI:
                    if st == "main":
                        text = "万象收藏"
                    elif st in ("header_only_0", "header_only_1", "value_claimable", "value_done"):
                        text = "万象收藏值"
                    else:
                        return None
                    for kw in kws:
                        if (text == kw) if exact else (kw in text):
                            return SimpleNamespace(text=text, box=(73, 29, 106, 24))
                    return None
                if roi == ENCYCLOPEDIA_SETTLE_SKIP_ROI and st == "record_card":
                    if "跳过" in kws:
                        return SimpleNamespace(text="跳过", box=(1167, 25, 84, 27))
                    return None
                if roi == PROMPTS_ROI and st == "reward_popup":
                    for kw in kws:
                        if kw in "点击屏幕继续":
                            return SimpleNamespace(text="点击屏幕继续", box=(588, 647, 102, 22))
                    return None
                if st == "value_claimable" and "领取" in kws and exact:
                    return SimpleNamespace(text="领取", box=(599, 542, 52, 31))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            clicks.append((x, y))
            if stage[0] == "value_claimable" and 590 <= x <= 660 and 535 <= y <= 580:
                stage[0] = "reward_popup"
            elif stage[0] == "reward_popup":
                stage[0] = "value_done"
            return True

        def _press_key(code: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            keys.append(code)
            if code == 27 and stage[0] == "record_card":
                stage[0] = "header_only_0"
            elif code == 27 and stage[0] == "value_done":
                stage[0] = "main"
            return True

        got = claim_encyclopedia_collection_value_page(
            _DelayedCardsRuntime(),
            None,
            return_to_main=True,
            capture_fn=_capture,
            click_fn=_click,
            press_key_fn=_press_key,
            sleep_fn=_sleep,
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(stage[0], "main")
        self.assertEqual(keys, [27, 27])
        self.assertEqual(clicks, [(625, 557), (640, 675)])

    def _phone_with_badge(self):
        # Use the same template loader as the live detector, including non-ASCII paths.
        badge_tpl = self.vision.badge_template
        assert badge_tpl is not None
        phone_screen = np.full((720, 1280, 3), (235, 240, 245), dtype=np.uint8)
        bh, bw = badge_tpl.shape[:2]
        phone_screen[284 : 284 + bh, 177 : 177 + bw] = badge_tpl
        return badge_tpl, phone_screen

    def test_collection_value_page_stops_without_clicking_badges_when_user_leaves_to_phone(self) -> None:
        # Place a real orange gift badge on a non-encyclopedia screen (e.g. Phone menu) and verify
        # leaving 万象收藏值 aborts cleanly without clicking the badge or sending Esc.
        badge_tpl, phone_screen = self._phone_with_badge()

        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        keys: list[int] = []

        class _PhoneRuntime:
            stopped = False

            def find_text(self, *_a, **_kw):
                return None

        got = claim_encyclopedia_collection_value_page(
            _PhoneRuntime(),
            badge_tpl,
            return_to_main=True,
            capture_fn=lambda: phone_screen,
            click_fn=lambda x, y, d: (clicks.append((x, y)), True)[1],
            press_key_fn=lambda k, d: (keys.append(k), True)[1],
            sleep_fn=lambda s: (clock.__setitem__(0, clock[0] + s), True)[1],
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 0)
        self.assertEqual(clicks, [])
        self.assertEqual(keys, [])

    def test_collection_value_page_does_not_click_phone_badge_after_leaving_post_claim(self) -> None:
        # Reproduce real log (19:32:55-19:32:58): after claiming one milestone on 万象收藏值,
        # user exits to the Phone menu while post_claim_settle_left > 0. Must not click the
        # Phone's orange gift badge or double-count claimed.
        value_screen = np.full((720, 1280, 3), (120, 195, 235), dtype=np.uint8)
        badge_tpl, phone_screen = self._phone_with_badge()

        stage = ["value_claimable"]
        clock = [0.0]
        clicks: list[tuple[int, int]] = []
        keys: list[int] = []

        class _PostClaimLeaveRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if stage[0] != "value_claimable":
                    return None
                if roi == ENCYCLOPEDIA_HEADER_ROI and "万象收藏" in kws:
                    return SimpleNamespace(text="万象收藏值", box=(73, 29, 106, 24))
                if "领取" in kws and exact:
                    return SimpleNamespace(text="领取", box=(599, 542, 52, 31))
                return None

        def _click(x: int, y: int, delay: float) -> bool:
            clock[0] += max(0.0, float(delay))
            clicks.append((x, y))
            if stage[0] == "value_claimable" and 590 <= x <= 660 and 535 <= y <= 580:
                stage[0] = "phone"
            return True

        got = claim_encyclopedia_collection_value_page(
            _PostClaimLeaveRuntime(),
            badge_tpl,
            return_to_main=True,
            capture_fn=lambda: value_screen if stage[0] == "value_claimable" else phone_screen,
            click_fn=_click,
            press_key_fn=lambda k, d: (keys.append(k), True)[1],
            sleep_fn=lambda s: (clock.__setitem__(0, clock[0] + s), True)[1],
            now_fn=lambda: clock[0],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(clicks, [(625, 557)])
        self.assertEqual(keys, [])

    def test_footprints_and_encyclopedia_options_wired(self) -> None:
        exp_opts = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8"))
        exp_pipe = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8"))
        for opt_key, node_key in (
            ("AssistFootprints", "Obsyc_Assist_Footprints"),
            ("AssistEncyclopedia", "Obsyc_Assist_Encyclopedia"),
        ):
            self.assertIn(opt_key, exp_opts["option"])
            self.assertEqual(exp_opts["option"][opt_key]["default_case"], "No")
            self.assertIn(node_key, exp_pipe)
            self.assertEqual(exp_pipe[node_key]["custom_action_param"], {"value": False})

    def test_rhythm_audio_option_wired(self) -> None:
        exp_opts = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8"))
        exp_pipe = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8"))
        self.assertIn("AssistRhythmAudio", exp_opts["global_option"])
        rhythm_setting = next(s for s in exp_opts["setting"] if s["name"] == "rhythm_assist")
        self.assertEqual(rhythm_setting["option"], ["AssistRhythmAudio", "AssistRhythmFreePress"])
        option = exp_opts["option"]["AssistRhythmAudio"]
        self.assertEqual(option["default_case"], "Yes")
        values = {
            case["name"]: case["pipeline_override"]["Obsyc_Assist_Rhythm_Audio"]["custom_action_param"]["value"]
            for case in option["cases"]
        }
        self.assertEqual(values, {"Yes": True, "No": False})
        self.assertEqual(exp_pipe["Obsyc_Assist_Rhythm_Audio"]["custom_action_param"], {"value": True})

    def test_rhythm_free_press_option_wired_and_off_by_default(self) -> None:
        exp_opts = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8"))
        exp_pipe = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8"))
        self.assertIn("AssistRhythmFreePress", exp_opts["global_option"])
        option = exp_opts["option"]["AssistRhythmFreePress"]
        self.assertEqual(option["type"], "switch")
        self.assertEqual(option["default_case"], "No")
        values = {
            case["name"]: case["pipeline_override"]["Obsyc_Assist_Rhythm_FreePress"]["custom_action_param"]["value"]
            for case in option["cases"]
        }
        self.assertEqual(values, {"Yes": True, "No": False})
        self.assertEqual(exp_pipe["Obsyc_Assist_Rhythm_FreePress"]["custom_action_param"], {"value": False})

    def test_swipe_controller_fast_ease_out_and_end_hold_suppresses_scrollrect_inertia(self) -> None:
        import math

        clock = [0.0]
        events: list[tuple[str, float, int | None, int | None]] = []

        class _FakeJob:
            def __init__(self, succeeded: bool = True):
                self.succeeded = succeeded

            def wait(self):
                return self

        class _FakeController:
            def post_touch_down(self, x: int, y: int, contact: int = 0):
                del contact
                events.append(("down", clock[0], x, y))
                return _FakeJob(True)

            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del contact
                events.append(("move", clock[0], x, y))
                return _FakeJob(True)

            def post_touch_up(self, contact: int = 0):
                del contact
                events.append(("up", clock[0], None, None))
                return _FakeJob(True)

            def post_swipe(self, *_a):
                raise AssertionError("inertia-free drag should use touch_down/move/up with end_hold")

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        ok = swipe_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_START,
            FOOTPRINTS_SCROLL_END,
            duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
            end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS,
            now_fn=lambda: clock[0],
            sleep_fn=_sleep,
        )
        self.assertTrue(ok)
        self.assertEqual(events[0][0], "move")  # hover start point before press
        self.assertEqual(events[1][0], "down")
        self.assertEqual((events[1][2], events[1][3]), FOOTPRINTS_SCROLL_START)
        self.assertEqual(events[-1][0], "up")

        down_t = events[1][1]
        drag_moves = [ev for ev in events if ev[0] == "move" and ev[1] > down_t]
        self.assertGreaterEqual(len(drag_moves), 6)
        self.assertEqual((drag_moves[-1][2], drag_moves[-1][3]), FOOTPRINTS_SCROLL_END)

        # Drag finishes rapidly (~duration_ms + priming) and holds stationary for >= end_hold_ms before up.
        last_move_t = drag_moves[-1][1]
        up_t = events[-1][1]
        self.assertLessEqual(last_move_t - down_t, 0.22)
        self.assertGreaterEqual(up_t - last_move_t, (FOOTPRINTS_SCROLL_END_HOLD_MS - 10) / 1000.0)

        # Simulate Unity ScrollRect velocity integration (m_Velocity = Lerp(v, v_new, dt*10), decel=0.135) at 60 FPS.
        dt = 1.0 / 60.0
        sim_t = down_t
        ptr_y = float(FOOTPRINTS_SCROLL_START[1])
        dragging = False
        anchor_y = ptr_y
        content = 0.0
        prev_content = 0.0
        vel = 0.0
        ev_idx = 1
        while sim_t < up_t:
            sim_t += dt
            while ev_idx + 1 < len(events) and events[ev_idx + 1][1] <= sim_t:
                ev_idx += 1
                if events[ev_idx][3] is not None:
                    ptr_y = float(events[ev_idx][3])
            if not dragging and abs(ptr_y - FOOTPRINTS_SCROLL_START[1]) >= 10.0:
                dragging = True
                anchor_y = ptr_y
            if dragging:
                content = ptr_y - anchor_y
                new_vel = (content - prev_content) / dt
                vel += (new_vel - vel) * min(1.0, dt * 10.0)
                prev_content = content
        post_release_drift = abs(vel) / (-math.log(0.135))
        # Must scroll nearly the full requested distance while keeping inertial drift minimal (< 25 px).
        self.assertGreaterEqual(abs(content), 260.0)
        self.assertLess(post_release_drift, 25.0)

    def test_swipe_controller_releases_via_fallback_without_refocus_on_focus_loss(self) -> None:
        clock = [0.0]
        focused = [True]
        up_calls: list[str] = []

        class _FakeJob:
            succeeded = True

            def wait(self):
                return self

        class _FakeController:
            def __init__(self) -> None:
                self.moves = 0

            def post_touch_down(self, x: int, y: int, contact: int = 0):
                del x, y, contact
                return _FakeJob()

            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del x, y, contact
                self.moves += 1
                if self.moves >= 4:
                    focused[0] = False
                return _FakeJob()

            def post_touch_up(self, contact: int = 0):
                del contact
                up_calls.append("controller_up")
                return _FakeJob()

        def _sleep(sec: float) -> bool:
            clock[0] += max(0.0, float(sec))
            return True

        ok = swipe_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_START,
            FOOTPRINTS_SCROLL_END,
            duration_ms=FOOTPRINTS_SCROLL_DURATION_MS,
            end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS,
            ready=lambda: focused[0],
            now_fn=lambda: clock[0],
            sleep_fn=_sleep,
            release_fallback=lambda: up_calls.append("fallback_up"),
        )
        self.assertFalse(ok)
        self.assertEqual(up_calls, ["fallback_up"])

    def test_scroll_controller_hovers_viewport_and_sends_stepped_wheel_ticks(self) -> None:
        calls: list[tuple[str, int, int]] = []

        class _FakeJob:
            succeeded = True

            def wait(self):
                return self

        class _FakeController:
            def post_touch_move(self, x: int, y: int, contact: int = 0):
                del contact
                calls.append(("move", x, y))
                return _FakeJob()

            def post_scroll(self, dx: int, dy: int):
                calls.append(("scroll", dx, dy))
                return _FakeJob()

        ok = scroll_controller(
            _FakeController(),
            FOOTPRINTS_SCROLL_PT[0],
            FOOTPRINTS_SCROLL_PT[1],
            0,
            FOOTPRINTS_SCROLL_WHEEL_DELTA,
            steps=FOOTPRINTS_SCROLL_WHEEL_STEPS,
            sleep_fn=lambda _s: True,
        )
        self.assertTrue(ok)
        self.assertEqual(calls[0], ("move", FOOTPRINTS_SCROLL_PT[0], FOOTPRINTS_SCROLL_PT[1]))
        self.assertEqual(
            calls[1:],
            [("scroll", 0, FOOTPRINTS_SCROLL_WHEEL_DELTA)] * FOOTPRINTS_SCROLL_WHEEL_STEPS,
        )

    def test_footprints_prefers_wheel_scroll_and_falls_back_to_fast_swipe(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Frame with a sidebar badge and no visible 领取 / jump button -> triggers Footprints scroll.
        frame = np.full((720, 1280, 3), (50, 55, 60), dtype=np.uint8)
        sx, sy = FOOTPRINTS_SIDEBAR_ROI[0] + 20, FOOTPRINTS_SIDEBAR_ROI[1] + 80
        frame[sy : sy + th, sx : sx + tw] = tpl
        scrolls: list[tuple[int, int, int, int, float]] = []
        swipes: list[tuple[int, int, int, int, int, float]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                if roi == FOOTPRINTS_HEADER_ROI and keywords == FOOTPRINTS_HEADER_KEYWORDS:
                    return SimpleNamespace(text="足迹手册", box=(40, 20, 120, 40))
                return None

        # Case 1: wheel scroll succeeds -> swipe fallback is never invoked.
        claim_footprints_current_page(
            _FakeRuntime(),
            tpl,
            resident_mode=True,
            max_rounds=3,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            scroll_fn=lambda x, y, dy, st, delay: (scrolls.append((x, y, dy, st, delay)), True)[1],
            swipe_fn=lambda x1, y1, x2, y2, dur, delay: (swipes.append((x1, y1, x2, y2, dur, delay)), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertGreaterEqual(len(scrolls), 1)
        self.assertEqual(
            scrolls[0],
            (
                FOOTPRINTS_SCROLL_PT[0],
                FOOTPRINTS_SCROLL_PT[1],
                FOOTPRINTS_SCROLL_WHEEL_DELTA,
                FOOTPRINTS_SCROLL_WHEEL_STEPS,
                FOOTPRINTS_SCROLL_POST_DELAY,
            ),
        )
        self.assertEqual(swipes, [])

        # Case 2: wheel scroll returns False -> falls back to fast upward drag.
        claim_footprints_current_page(
            _FakeRuntime(),
            tpl,
            resident_mode=True,
            max_rounds=3,
            capture_fn=lambda: frame,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *_a: False,
            swipe_fn=lambda x1, y1, x2, y2, dur, delay: (swipes.append((x1, y1, x2, y2, dur, delay)), True)[1],
            sleep_fn=lambda _s: True,
            is_stopped=lambda: False,
        )
        self.assertGreaterEqual(len(swipes), 1)
        self.assertEqual(
            swipes[0],
            (
                FOOTPRINTS_SCROLL_START[0],
                FOOTPRINTS_SCROLL_START[1],
                FOOTPRINTS_SCROLL_END[0],
                FOOTPRINTS_SCROLL_END[1],
                FOOTPRINTS_SCROLL_DURATION_MS,
                FOOTPRINTS_SCROLL_POST_DELAY,
            ),
        )

    def test_encyclopedia_scrolls_long_grid_to_bottom_and_claims_left_column_card(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Build a 7-page scrollable grid (e.g. 服饰 -> 套装 1/37) where:
        # - Active selected sub-tab (x ~= 430) carries an orange gift badge in ENCYCLOPEDIA_TOP_PILL_ROI.
        # - Pages 0..5 have distinct grid content (changing on every scroll) and no unoccluded badges.
        # - Page 6 (beyond old scroll_steps < 4 cap) brings a left-column card badge (x=236, y=360) into view.
        def _make_page(idx: int, *, show_top_badge: bool = True, show_left_card_badge: bool = False) -> np.ndarray:
            img = np.full((720, 1280, 3), (225, 240, 235), dtype=np.uint8)
            # Active selected yellow tab circle at x=416..444, y=45..63 (BGR bright yellow).
            img[45:63, 416:444] = (60, 220, 245)
            if show_top_badge:
                # Top-tab badge center at (448, 28) -> tab_x = 430.
                img[18 : 18 + th, 438 : 438 + tw] = tpl
            # Distinct page stripe inside ENCYCLOPEDIA_SCROLL_DIFF_ROI so frame_changed detects each scroll.
            stripe_y = 140 + (idx % 6) * 65
            img[stripe_y : stripe_y + 45, 100:1150] = (170 + (idx * 11) % 60, 190, 200)
            if show_left_card_badge:
                # Left-column card top-right gift badge (Col 1, x ~= 246, y ~= 370).
                img[360 : 360 + th, 236 : 236 + tw] = tpl
            return img

        page_idx = [0]
        claimed_card = [False]
        clicks: list[tuple[int, int]] = []
        scrolls: list[tuple[int, int, int, int, float]] = []
        swipes: list[tuple[int, int, int, int, int, float]] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del keywords, roi, frame, exact
                return None

        def _capture():
            if claimed_card[0]:
                return _make_page(page_idx[0], show_top_badge=False, show_left_card_badge=False)
            return _make_page(page_idx[0], show_top_badge=True, show_left_card_badge=(page_idx[0] >= 6))

        def _scroll(x: int, y: int, dy: int, st: int, delay: float) -> bool:
            scrolls.append((x, y, dy, st, delay))
            page_idx[0] = min(6, page_idx[0] + 1)
            return True

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if page_idx[0] >= 6 and 210 <= x <= 255 and 360 <= y <= 410:
                claimed_card[0] = True
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            scroll_fn=_scroll,
            swipe_fn=lambda *a: (swipes.append(a), True)[1],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(len(scrolls), 6)
        self.assertEqual(
            scrolls[0],
            (
                ENCYCLOPEDIA_SCROLL_PT[0],
                ENCYCLOPEDIA_SCROLL_PT[1],
                ENCYCLOPEDIA_SCROLL_WHEEL_DELTA,
                ENCYCLOPEDIA_SCROLL_WHEEL_STEPS,
                ENCYCLOPEDIA_SCROLL_POST_DELAY,
            ),
        )
        self.assertEqual(swipes, [])
        self.assertEqual(len(clicks), 1)
        # Must click safely inside Col-1 card (NOT clamped to x >= 1080!).
        self.assertTrue(210 <= clicks[0][0] <= 255 and 360 <= clicks[0][1] <= 410, f"unexpected click: {clicks}")

        # Verify early termination once bottom is reached and content stops changing.
        scrolls_stuck: list[tuple[int, int, int, int, float]] = []
        static_page = _make_page(6, show_top_badge=True, show_left_card_badge=False)
        got_stuck = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: static_page,
            click_fn=lambda *_a: True,
            scroll_fn=lambda *a: (scrolls_stuck.append(a), True)[1],
            swipe_fn=lambda *_a: True,
            is_stopped=lambda: False,
        )
        self.assertEqual(got_stuck, 0)
        self.assertEqual(len(scrolls_stuck), 1)

    @staticmethod
    def _paste_circular_badge(
        canvas: np.ndarray,
        tpl: np.ndarray,
        cx: int,
        cy: int,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> None:
        """Paste only the circular orange gift-badge foreground (without `gift_badge.png`'s outer corners)."""
        th, tw = tpl.shape[:2]
        bw = max(12, int(round(tw * scale_x)))
        bh = max(12, int(round(th * scale_y)))
        interp = cv2.INTER_AREA if (bw <= tw and bh <= th) else cv2.INTER_LINEAR
        resized = tpl if (bw, bh) == (tw, th) else cv2.resize(tpl, (bw, bh), interpolation=interp)
        yy, xx = np.mgrid[0:bh, 0:bw]
        mx, my = (bw - 1) / 2.0, (bh - 1) / 2.0
        mask = (((xx - mx) / (bw * 0.46)) ** 2 + ((yy - my) / (bh * 0.46)) ** 2) <= 1.0
        x0 = cx - bw // 2
        y0 = cy - bh // 2
        dst = canvas[y0 : y0 + bh, x0 : x0 + bw]
        dst[mask] = resized[mask]

    def test_encyclopedia_16x10_squashed_milestone_and_capsule_badges_on_bright_gold_background(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None

        # Simulate a 2560x1600 (16:10) screen captured via ObsycFramework 1152x720 and normalized to 1280x720:
        # - Bright cream background above y=640, dark milestone track with bright golden ticket + stripes below.
        # - Circular gift badge at (747, 640) is vertically compressed by 0.9x (20x18) with bright cream/gold corners.
        hi_res = np.full((1600, 2560, 3), (218, 239, 243), dtype=np.uint8)
        hi_res[1422:1530, 620:2400] = (38, 48, 58)
        # Golden progress bar stripes + golden milestone ticket at normalized x=700..752, y=633..674.
        hi_res[1430:1510, 640:1510] = (65, 205, 248)
        hi_res[1406:1498, 1400:1506] = (95, 220, 252)
        self._paste_circular_badge(hi_res, tpl, int(round(747 * 2.0)), int(round(640 * 1600 / 720.0)), scale_x=2.0, scale_y=2.0)

        # Wide 7-char collapsed capsule badge position near x=332 (e.g. "水生生物收集度" right edge).
        hi_collapsed = np.full((1600, 2560, 3), (218, 239, 243), dtype=np.uint8)
        hi_collapsed[1405:1525, 160:670] = (42, 52, 62)
        self._paste_circular_badge(
            hi_collapsed, tpl, int(round(332 * 2.0)), int(round(636 * 1600 / 720.0)), scale_x=2.0, scale_y=2.0
        )

        # Non-badge orange distractors: solid orange circle (no white gift bow) + golden-orange fish card patch.
        cv2.circle(hi_res, (1080, 760), 20, (35, 130, 245), -1)
        hi_res[680:780, 1280:1420] = (55, 165, 242)

        norm_expanded = cv2.resize(
            cv2.resize(hi_res, (1152, 720), interpolation=cv2.INTER_LINEAR),
            (1280, 720),
            interpolation=cv2.INTER_LINEAR,
        )
        norm_collapsed = cv2.resize(
            cv2.resize(hi_collapsed, (1152, 720), interpolation=cv2.INTER_LINEAR),
            (1280, 720),
            interpolation=cv2.INTER_LINEAR,
        )

        bar_hits = find_gift_badges_roi(norm_expanded, tpl, ENCYCLOPEDIA_MILESTONE_BAR_ROI, threshold=0.76)
        self.assertEqual(len(bar_hits), 1, f"expected 16:10 milestone badge hit, got {bar_hits}")
        self.assertAlmostEqual(bar_hits[0][0], 747, delta=3)
        self.assertAlmostEqual(bar_hits[0][1], 640, delta=3)

        # Distractors in the content area must produce zero false positives.
        all_hits = self.vision.scan_gift_badges(norm_expanded, threshold=0.76)
        self.assertEqual(len(all_hits), 1, f"expected zero false positives from orange distractors, got {all_hits}")

        cap_hits = find_gift_badges_roi(norm_collapsed, tpl, ENCYCLOPEDIA_CAPSULE_ROI, threshold=0.76)
        self.assertEqual(len(cap_hits), 1, f"expected wide 收集度 capsule badge hit, got {cap_hits}")
        self.assertAlmostEqual(cap_hits[0][0], 332, delta=3)

    def test_encyclopedia_waits_for_milestone_bar_slide_out_and_caps_stuck_milestone_retries(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None

        # 1. Collapsed page: active top sub-tab badge + collapsed 收集度 capsule badge (16:10 0.9y).
        collapsed = np.full((720, 1280, 3), (218, 239, 243), dtype=np.uint8)
        collapsed[45:63, 569:597] = (60, 220, 245)
        self._paste_circular_badge(collapsed, tpl, 601, 24, scale_x=1.0, scale_y=0.9)
        self._paste_circular_badge(collapsed, tpl, 330, 636, scale_x=1.0, scale_y=0.9)

        # 2. Mid-slide frame 1: bar only partially slid out (not yet dark across 380..1160).
        sliding_1 = np.full((720, 1280, 3), (218, 239, 243), dtype=np.uint8)
        sliding_1[45:63, 569:597] = (60, 220, 245)
        self._paste_circular_badge(sliding_1, tpl, 601, 24, scale_x=1.0, scale_y=0.9)
        sliding_1[640:688, 300:620] = (38, 48, 58)

        # 3. Mid-slide frame 2: bar dark across 380..1160, milestone tickets still sliding into place (no badge yet).
        sliding_2 = np.full((720, 1280, 3), (218, 239, 243), dtype=np.uint8)
        sliding_2[45:63, 569:597] = (60, 220, 245)
        self._paste_circular_badge(sliding_2, tpl, 601, 24, scale_x=1.0, scale_y=0.9)
        sliding_2[640:688, 300:1180] = (38, 48, 58)

        # 4. Settled expanded bar: 16:10 squashed milestone badge over bright cream + golden ticket at (747, 640).
        settled = sliding_2.copy()
        settled[633:674, 700:752] = (85, 215, 250)
        self._paste_circular_badge(settled, tpl, 747, 640, scale_x=1.0, scale_y=0.9)

        # 5. Post-claim clean bar (top badge & milestone badge both cleared).
        done = np.full((720, 1280, 3), (218, 239, 243), dtype=np.uint8)
        done[45:63, 569:597] = (60, 220, 245)
        done[640:688, 300:1180] = (38, 48, 58)

        state = ["collapsed"]
        clicks: list[tuple[int, int]] = []
        scrolls: list[tuple[int, int, int, int, float]] = []
        sleeps: list[float] = []

        class _FakeRuntime:
            stopped = False

            def find_text(self, *_a, **_kw):
                return None

        def _capture():
            return {
                "collapsed": collapsed,
                "sliding_1": sliding_1,
                "sliding_2": sliding_2,
                "settled": settled,
                "done": done,
            }[state[0]]

        def _sleep(sec: float) -> bool:
            sleeps.append(round(sec, 2))
            if state[0] == "sliding_1":
                state[0] = "sliding_2"
            elif state[0] == "sliding_2":
                state[0] = "settled"
            return True

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if state[0] == "collapsed" and (x, y) == (180, 656):
                state[0] = "sliding_1"
            elif state[0] == "settled" and 700 <= x <= 752 and 633 <= y <= 674:
                state[0] = "done"
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            scroll_fn=lambda *a: (scrolls.append(a), True)[1],
            sleep_fn=_sleep,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(state[0], "done")
        self.assertEqual(scrolls, [], "must claim settled milestone bar before scrolling content")
        self.assertEqual(sleeps, [0.25, 0.25])
        self.assertEqual(clicks[0], (180, 656))
        self.assertTrue(700 <= clicks[1][0] <= 752 and 633 <= clicks[1][1] <= 674, f"unexpected clicks: {clicks}")

        # Stuck milestone badge (clicks ignored by game): must cap at 2 clicks and never spin 50 loops.
        stuck_clicks: list[tuple[int, int]] = []
        stuck_frame = settled.copy()
        stuck_frame[10:38, 585:618] = (218, 239, 243)  # remove top badge so no scroll fallback needed
        got_stuck = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: stuck_frame,
            click_fn=lambda x, y, _d: (stuck_clicks.append((x, y)), True)[1],
            is_stopped=lambda: False,
        )
        self.assertEqual(got_stuck, 1)
        self.assertEqual(len(stuck_clicks), 2)

    def test_encyclopedia_group_gift_jump_and_claim_without_expanding_empty_milestone_bar(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # Page 1: active top sub-tab badge + unbadged 收集度 capsule + floating right-side jump gift (~40x40)
        # + dark charcoal incomplete chest (must be ignored) + orange distractor circle (must be ignored).
        page_jump = np.full((720, 1280, 3), (232, 244, 245), dtype=np.uint8)
        page_jump[45:63, 686:714] = (60, 220, 245)  # selected yellow tab
        self._paste_circular_badge(page_jump, tpl, 718, 24, scale_x=1.0, scale_y=1.0)
        page_jump[140:260, 100:1050] = (205, 220, 215)  # distinct page-1 content stripe
        cv2.circle(page_jump, (1156, 102), 19, (45, 50, 58), -1)  # dark charcoal incomplete group chest
        cv2.circle(page_jump, (460, 400), 22, (35, 130, 245), -1)  # solid orange distractor
        self._paste_circular_badge(page_jump, tpl, 1161, 582, scale_x=2.0, scale_y=2.0)

        # Page 2 (after clicking floating jump button): completed per-group chest (~38x38 orange gift + '!' + gold bar).
        page_chest = np.full((720, 1280, 3), (232, 244, 245), dtype=np.uint8)
        page_chest[45:63, 686:714] = (60, 220, 245)
        self._paste_circular_badge(page_chest, tpl, 718, 24, scale_x=1.0, scale_y=1.0)
        page_chest[420:540, 100:1050] = (175, 200, 195)  # distinct page-2 content stripe (causes frame_changed)
        page_chest[378:389, 1143:1182] = (75, 210, 250)  # golden completion bar below chest
        self._paste_circular_badge(page_chest, tpl, 1162, 361, scale_x=1.9, scale_y=1.9)
        cv2.circle(page_chest, (1181, 349), 8, (45, 125, 245), -1)  # orange '!' corner badge

        # Clean page after claiming the group reward (no top badge, no orange chest).
        page_done = np.full((720, 1280, 3), (232, 244, 245), dtype=np.uint8)
        page_done[45:63, 686:714] = (60, 220, 245)
        page_done[420:540, 100:1050] = (175, 200, 195)

        # Standalone detector checks (including 16:10 0.9y squeeze & non-confusion with 20x20 corner badges).
        self.assertEqual(len(find_encyclopedia_group_gifts(page_jump, tpl)), 1)
        self.assertEqual(len(find_encyclopedia_group_gifts(page_chest, tpl)), 1)
        self.assertEqual(find_encyclopedia_group_gifts(page_done, tpl), [])

        # A small 20x20 corner badge in the right column must NOT trigger the large group-gift detector.
        small_in_right = page_done.copy()
        small_in_right[220 : 220 + th, 1145 : 1145 + tw] = tpl
        self.assertEqual(find_encyclopedia_group_gifts(small_in_right, tpl), [])
        self.assertEqual(len(find_gift_badges_roi(small_in_right, tpl, (1100, 82, 130, 540))), 1)

        # Standalone right-column group chest triggers resident pre-screen even without a top-tab badge.
        chest_only = page_chest.copy()
        chest_only[0:76, 340:940] = (180, 225, 160)
        self.assertTrue(self.vision.has_encyclopedia_cue(chest_only))
        self.assertFalse(self.vision.has_encyclopedia_cue(page_done))

        # End-to-end category claim: jump button -> group chest -> reward popup -> done (never expands 收集度).
        stage = ["jump"]
        clicks: list[tuple[int, int]] = []
        scrolls: list[tuple[int, int, int, int, float]] = []
        popup_frame = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)

        class _FakeRuntime:
            stopped = False

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del frame, exact
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if stage[0] == "popup" and roi == PROMPTS_ROI and "点击屏幕继续" in kws:
                    return SimpleNamespace(text="点击屏幕继续", box=(560, 640, 160, 30))
                if stage[0] == "jump" and roi == ENCYCLOPEDIA_CAPSULE_ROI and "收集度" in kws:
                    return SimpleNamespace(text="海岸生物收集度", box=(100, 635, 160, 35))
                return None

        def _capture():
            return {
                "jump": page_jump,
                "chest": page_chest,
                "popup": popup_frame,
                "done": page_done,
            }[stage[0]]

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            if stage[0] == "jump" and abs(x - 1161) <= 8 and abs(y - 582) <= 8:
                stage[0] = "chest"
            elif stage[0] == "chest" and abs(x - 1162) <= 8 and abs(y - 361) <= 8:
                stage[0] = "popup"
            elif stage[0] == "popup":
                stage[0] = "done"
            return True

        got = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=_capture,
            click_fn=_click,
            scroll_fn=lambda *a: (scrolls.append(a), True)[1],
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 1)
        self.assertEqual(stage[0], "done")
        self.assertEqual(scrolls, [])
        self.assertNotIn((180, 656), clicks, "must not expand empty 收集度 bar when jump/group gift exists")
        self.assertEqual(len(clicks), 3)
        self.assertAlmostEqual(clicks[0][0], 1161, delta=5)
        self.assertAlmostEqual(clicks[0][1], 582, delta=5)
        self.assertAlmostEqual(clicks[1][0], 1162, delta=5)
        self.assertAlmostEqual(clicks[1][1], 361, delta=5)

        # 16:10 vertically compressed (0.9y) group chest claimed in-place (no modal) & stuck-icon retry guard.
        chest_16x10 = page_done.copy()
        self._paste_circular_badge(chest_16x10, tpl, 1162, 330, scale_x=1.9, scale_y=1.9 * 0.9)
        claimed_inplace = [False]
        inplace_clicks: list[tuple[int, int]] = []

        def _click_inplace(x: int, y: int, _d: float) -> bool:
            inplace_clicks.append((x, y))
            if abs(x - 1162) <= 8 and abs(y - 330) <= 8:
                claimed_inplace[0] = True
            return True

        got_inplace = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: page_done if claimed_inplace[0] else chest_16x10,
            click_fn=_click_inplace,
            is_stopped=lambda: False,
        )
        self.assertEqual(got_inplace, 1)
        self.assertEqual(len(inplace_clicks), 1)

        stuck_clicks: list[tuple[int, int]] = []
        got_stuck_group = claim_encyclopedia_category_page(
            _FakeRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: chest_16x10,
            click_fn=lambda x, y, _d: (stuck_clicks.append((x, y)), True)[1],
            is_stopped=lambda: False,
        )
        self.assertEqual(got_stuck_group, 0)
        self.assertEqual(len(stuck_clicks), 1)

    @staticmethod
    def _natural_ultrawide_page(scale: float, color: tuple[int, int, int] = (225, 240, 238)) -> np.ndarray:
        """Create a height-scaled 21:9 natural UI canvas (width = 1280/scale, height 720)."""
        return np.full((720, int(round(1280 / scale)), 3), color, dtype=np.uint8)

    @staticmethod
    def _squeeze_ultrawide_page(natural: np.ndarray, scale: float) -> np.ndarray:
        """Normalize a full-width natural 21:9 page into the 1280x720 frame (horizontal squeeze only)."""
        return cv2.resize(
            natural, (int(round(natural.shape[1] * scale)), natural.shape[0]), interpolation=cv2.INTER_AREA
        )

    def test_encyclopedia_ultrawide_full_width_main_targets_group_gifts_and_capsule(self) -> None:
        """21:9 万象收藏 is a full-width height-scaled UI: left/right controls are HUD-anchored, grid spans 8 columns."""
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        vp = GameViewport((5120, 2160), 0, 2160)
        scale = vp.horizontal_scale
        natural_w = int(round(1280 / scale))

        # 1. Main desk badge on 家具 (258, 478): left-anchored -> click lands on hud_x(258), not raw 258.
        page = self._natural_ultrawide_page(scale)
        self._paste_circular_badge(page, tpl, 280, 452)
        main_frame = self._squeeze_ultrawide_page(page, scale)
        hits = find_gift_badges_roi(
            main_frame, tpl, anchor_roi(ENCYCLOPEDIA_MAIN_BADGE_ROI, scale), threshold=0.76,
            horizontal_scale=scale,
        )
        self.assertEqual(len(hits), 1)
        name, tx, ty = encyclopedia_main_target(hits[0][0], hits[0][1], scale)
        self.assertEqual(name, "家具")
        self.assertEqual((tx, ty), (vp.hud_x(258), 478))

        clicks: list[tuple[int, int]] = []
        state = ["main"]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _UltrawideMainRuntime:
            stopped = False
            frame_viewport = vp

            def find_text(self, keywords, *, roi=None, frame=None, exact=False):
                del roi, frame, exact
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if state[0] == "main" and "万象收藏" in kws:
                    return SimpleNamespace(text="万象收藏", box=(40, 20, 100, 30))
                return None

        def _click(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            state[0] = "other"
            return True

        claimed = claim_encyclopedia_main_page(
            _UltrawideMainRuntime(),
            tpl,
            resident_mode=True,
            capture_fn=lambda: main_frame if state[0] == "main" else blank,
            click_fn=_click,
            is_stopped=lambda: False,
        )
        self.assertEqual(claimed, 0)
        self.assertEqual(clicks[0], (vp.hud_x(258), 478))
        self.assertTrue(
            all(
                pt == (vp.hud_x(ENCYCLOPEDIA_RETURN_PT[0]), ENCYCLOPEDIA_RETURN_PT[1])
                for pt in clicks[1:]
            ),
            f"return X must use the HUD anchor, got {clicks}",
        )

        # 2. Right-column group chest is right-edge pinned: natural x = 1707 - (1280 - 1162).
        chest_x = natural_w - (1280 - 1162)
        page_chest = self._natural_ultrawide_page(scale, (232, 244, 245))
        self._paste_circular_badge(page_chest, tpl, chest_x, 361, scale_x=1.9, scale_y=1.9)
        chest_frame = self._squeeze_ultrawide_page(page_chest, scale)
        self.assertEqual(find_encyclopedia_group_gifts(chest_frame, tpl), [])
        gifts = find_encyclopedia_group_gifts(chest_frame, tpl, horizontal_scale=scale)
        self.assertEqual(len(gifts), 1)
        self.assertAlmostEqual(gifts[0][0], round(chest_x * scale), delta=5)
        self.assertAlmostEqual(gifts[0][1], 361, delta=4)

        # 3. Collapsed 收集度 capsule stays left-anchored (x~=76..282 natural); anchor union sees its badge.
        page_capsule = self._natural_ultrawide_page(scale, (218, 239, 243))
        self._paste_circular_badge(page_capsule, tpl, 332, 636)
        capsule_frame = self._squeeze_ultrawide_page(page_capsule, scale)
        self.assertEqual(
            len(find_gift_badges_roi(
                capsule_frame, tpl, anchor_roi(ENCYCLOPEDIA_CAPSULE_ROI, scale), threshold=0.76,
                horizontal_scale=scale,
            )),
            1,
        )

        # 4. Milestone bar expanded check samples the centre region covered by both full-width and banded bars.
        page_bar = self._natural_ultrawide_page(scale, (218, 239, 243))
        page_bar[640:688, 380 : natural_w - 120] = (38, 48, 58)
        bar_frame = self._squeeze_ultrawide_page(page_bar, scale)
        self.assertTrue(is_encyclopedia_bar_expanded(bar_frame, scale))
        self.assertFalse(is_encyclopedia_bar_expanded(capsule_frame, scale))

        # 5. Resident zero-OCR pre-screen sees all three 21:9 cues.
        vision_uw = CollectionAssistVision(horizontal_scale_fn=lambda: scale)
        self.assertTrue(vision_uw.has_encyclopedia_cue(main_frame))
        self.assertTrue(vision_uw.has_encyclopedia_cue(chest_frame))
        self.assertTrue(vision_uw.has_encyclopedia_cue(capsule_frame))

    def test_encyclopedia_category_page_ultrawide_clicks_hud_capsule_and_right_gift(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        vp = GameViewport((5120, 2160), 0, 2160)
        scale = vp.horizontal_scale
        natural_w = int(round(1280 / scale))
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Collapsed 收集度 capsule with badge (left-anchored) -> click expands via hud_x(180).
        page_capsule = self._natural_ultrawide_page(scale, (218, 239, 243))
        self._paste_circular_badge(page_capsule, tpl, 332, 636)
        capsule_frame = self._squeeze_ultrawide_page(page_capsule, scale)

        state = ["capsule"]
        clicks: list[tuple[int, int]] = []

        class _UltrawideCategoryRuntime:
            stopped = False
            frame_viewport = vp

            def find_text(self, *_a, **_kw):
                return None

        def _click_capsule(x: int, y: int, _delay: float) -> bool:
            clicks.append((x, y))
            state[0] = "done"
            return True

        got = claim_encyclopedia_category_page(
            _UltrawideCategoryRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: capsule_frame if state[0] == "capsule" else blank,
            click_fn=_click_capsule,
            is_stopped=lambda: False,
        )
        self.assertEqual(got, 0)
        self.assertEqual(clicks, [(vp.hud_x(180), 656)])

        # Floating right-column jump gift (right-edge pinned) -> clicked at its squeezed centre.
        jump_x = natural_w - (1280 - 1161)
        page_jump = self._natural_ultrawide_page(scale, (232, 244, 245))
        self._paste_circular_badge(page_jump, tpl, jump_x, 582, scale_x=2.0, scale_y=2.0)
        jump_frame = self._squeeze_ultrawide_page(page_jump, scale)
        page_jump_done = self._natural_ultrawide_page(scale, (232, 244, 245))
        jump_done_frame = self._squeeze_ultrawide_page(page_jump_done, scale)

        state2 = ["jump"]
        clicks2: list[tuple[int, int]] = []

        def _click_jump(x: int, y: int, _delay: float) -> bool:
            clicks2.append((x, y))
            state2[0] = "done"
            return True

        got_jump = claim_encyclopedia_category_page(
            _UltrawideCategoryRuntime(),
            tpl,
            return_to_main=False,
            capture_fn=lambda: jump_frame if state2[0] == "jump" else jump_done_frame,
            click_fn=_click_jump,
            is_stopped=lambda: False,
        )
        self.assertEqual(got_jump, 1)
        self.assertEqual(len(clicks2), 1)
        self.assertAlmostEqual(clicks2[0][0], round(jump_x * scale), delta=5)
        self.assertAlmostEqual(clicks2[0][1], 582, delta=4)

    def test_encyclopedia_main_target_keeps_vertical_axis_unscaled_on_ultrawide(self) -> None:
        """Only x is squeezed on 21:9: vertical tolerance, natural-pixel distance and fallback dy must stay unscaled."""
        vp = GameViewport((5120, 2160), 0, 2160)
        scale = vp.horizontal_scale

        # Badge 120 natural px above 当前收藏值 (147, 655): within the 150px natural tolerance but
        # beyond the old 150*scale=112.5px scaled limit, so it must still resolve to the button.
        name, tx, ty = encyclopedia_main_target(vp.hud_x(157), 535, scale)
        self.assertEqual((name, tx, ty), ("当前收藏值", vp.hud_x(147), 655))

        # Fallback click keeps the full 30px vertical offset (no horizontal_scale on y).
        name, tx, ty = encyclopedia_main_target(600, 40, scale)
        self.assertEqual(name, "分类")
        self.assertEqual(ty, 70)

    def test_has_encyclopedia_cue_accepts_explicit_horizontal_scale(self) -> None:
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        vp = GameViewport((5120, 2160), 0, 2160)
        scale = vp.horizontal_scale
        page = self._natural_ultrawide_page(scale, (232, 244, 245))
        self._paste_circular_badge(page, tpl, int(round(1280 / scale)) - (1280 - 1162), 361, scale_x=1.9, scale_y=1.9)
        chest_frame = self._squeeze_ultrawide_page(page, scale)
        # Vision without an injected scale fn still honours the explicit parameter (symmetry with has_footprints_cue).
        self.assertFalse(self.vision.has_encyclopedia_cue(chest_frame))
        self.assertTrue(self.vision.has_encyclopedia_cue(chest_frame, horizontal_scale=scale))

    def test_footprints_sidebar_cue_covers_every_anchor(self) -> None:
        """A badge at any of the three plausible layouts must still be seen."""
        if not self.vision.ready:
            self.skipTest("gift_badge template missing")
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]
        scale = 0.7442  # 3440x1440
        ref_x = FOOTPRINTS_SIDEBAR_ROI[0] + 20
        sy = FOOTPRINTS_SIDEBAR_ROI[1] + 50
        for sx in (ref_x, panel_x(ref_x, scale), hud_x(ref_x, scale)):
            frame = np.full((720, 1280, 3), (60, 70, 80), dtype=np.uint8)
            frame[sy : sy + th, sx : sx + tw] = tpl
            badges = self.vision.scan_gift_badges(frame)
            self.assertTrue(badges, f"badge not detected at x={sx}")
            self.assertTrue(
                self.vision.has_footprints_cue(frame, badges=badges, horizontal_scale=scale),
                f"anchor-union ROI missed badge at x={sx}",
            )


def _scale_bounce(frame: np.ndarray, scale: float) -> np.ndarray:
    # Simulate Unity closing bubble spring-bounce around bottom-center pivot (640, 685).
    cx, cy = 640.0, 685.0
    mat = np.array(
        [
            [scale, 0.0, cx * (1.0 - scale)],
            [0.0, scale, cy * (1.0 - scale)],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(frame, mat, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class TestDialogueOnPictures(unittest.TestCase):
    def test_dialogue_detector_include_waiting_preserves_default_and_reports_dots(self) -> None:
        from obsyc.agent.shared.dialogue import DialogueDetector, QUOTE_ROI

        detector = DialogueDetector()
        if not detector.ready or detector._quote_template is None:
            self.skipTest("dialogue templates missing")

        # Build a valid warm-cream dialogue bubble with quote watermark, ink text, and 3 waiting dots.
        frame = np.full((720, 1280, 3), (212, 234, 236), dtype=np.uint8)
        frame[570:595, 420:760] = (55, 65, 80)  # dialogue ink
        _, q_bgr, q_alpha = detector._quote_template
        qx, qy, _, _ = QUOTE_ROI
        qh, qw = q_bgr.shape[:2]
        alpha = q_alpha[:, :, None].astype(np.float32) / 255.0
        dst = frame[qy : qy + qh, qx : qx + qw].astype(np.float32)
        frame[qy : qy + qh, qx : qx + qw] = np.clip(q_bgr.astype(np.float32) * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)
        # Draw 3 aligned golden waiting dots in y=666..688, x=610..672.
        for dx in (616, 636, 656):
            frame[672:682, dx : dx + 10] = (90, 190, 235)

        self.assertIsNone(detector.detect(frame))
        hit = detector.detect(frame, include_waiting=True)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "waiting")

    def test_choice_pills_separate_from_dark_shaded_wall_and_protect_shop_menu(self) -> None:
        from obsyc.agent.action.assist.kinds.dialogue import match_dialogue_choice_blacklist
        from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST
        from obsyc.agent.shared.dialogue import DialogueDetector, QUOTE_ROI

        detector = DialogueDetector()
        if not detector.ready or detector._quote_template is None:
            self.skipTest("dialogue templates missing")

        # Simulate Glenn's Goods: dark shaded wall behind top two pills (both ±10 dark background
        # AND a narrow 6px vertical iso-contour ribbon within ±4 of [42, 46, 53] bridging pills 1-2).
        frame = np.full((720, 1280, 3), (48, 56, 63), dtype=np.uint8)
        frame[200:405, 898:904] = (43, 47, 54)  # thin vertical wall shadow ribbon crossing pill 1 & 2
        frame[405:490, 820:1120] = (46, 58, 78)  # lighter counter behind pill 3
        # Valid dialogue bubble + quote watermark
        frame[520:695, 340:950] = (212, 234, 236)
        frame[570:595, 420:760] = (55, 65, 80)
        _, q_bgr, q_alpha = detector._quote_template
        qx, qy, _, _ = QUOTE_ROI
        qh, qw = q_bgr.shape[:2]
        alpha = q_alpha[:, :, None].astype(np.float32) / 255.0
        dst = frame[qy : qy + qh, qx : qx + qw].astype(np.float32)
        frame[qy : qy + qh, qx : qx + qw] = np.clip(
            q_bgr.astype(np.float32) * alpha + dst * (1.0 - alpha), 0, 255
        ).astype(np.uint8)

        # Draw 3 stacked charcoal choice pills (like 我想买点什么 / 我要卖东西 / 下次再来……).
        for y0 in (296, 353, 410):
            frame[y0 : y0 + 47, 867:1035] = (42, 46, 53)
            frame[y0 + 16 : y0 + 30, 888:995] = (232, 236, 238)

        hit = detector.detect(frame, include_waiting=True)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "choice")
        self.assertEqual(hit.choice_count, 3)
        self.assertEqual(len(hit.choice_boxes), 3)
        # Topmost pill must remain first, never skipped so only bottom pill remains.
        self.assertLess(hit.choice_boxes[0][1], hit.choice_boxes[1][1])
        self.assertLess(hit.choice_boxes[1][1], hit.choice_boxes[2][1])

        # Default NPC/shop menu blacklist must protect Glenn's Goods options.
        for label in ("我想买点什么。", "我要卖东西。", "下次再来……"):
            self.assertIsNotNone(
                match_dialogue_choice_blacklist([label], DEFAULT_DIALOGUE_CHOICE_BLACKLIST),
                f"expected shop option {label!r} to be protected",
            )

    def test_dialogue_detector_suppresses_overworld_f_interact_prompt_during_closing_bubble(self) -> None:
        from obsyc.agent.action.assist.pickup_prompt import INTERACT_F_ROI, PICKUP_PILL_X
        from obsyc.agent.shared.dialogue import DialogueDetector, QUOTE_ROI

        detector = DialogueDetector()
        if not detector.ready or detector._quote_template is None or detector._interact_f_template is None:
            self.skipTest("dialogue or interact_f templates missing")

        # Build a fading farewell bubble at the bottom with quote watermark + ink text,
        # while the overworld `[F] 伊佐奇` interact prompt has already reappeared on the right.
        for v_scale in (1.0, 0.9):
            frame = np.full((720, 1280, 3), (75, 110, 95), dtype=np.uint8)
            frame[520:695, 340:950] = (212, 234, 236)
            frame[570:595, 420:760] = (55, 65, 80)
            quote_tpl, _, _ = detector._templates_for_scale(v_scale)
            assert quote_tpl is not None
            _, q_bgr, q_alpha = quote_tpl
            from obsyc.agent.game_view import scale_bottom_anchored_roi

            qx, qy, _, _ = scale_bottom_anchored_roi(QUOTE_ROI, v_scale, pad_y=4)
            qh, qw = q_bgr.shape[:2]
            alpha = q_alpha[:, :, None].astype(np.float32) / 255.0
            dst = frame[qy + 4 : qy + 4 + qh, qx : qx + qw].astype(np.float32)
            frame[qy + 4 : qy + 4 + qh, qx : qx + qw] = np.clip(
                q_bgr.astype(np.float32) * alpha + dst * (1.0 - alpha), 0, 255
            ).astype(np.uint8)

            # Draw the charcoal `[F] 伊佐奇` interact pill inside CHOICE_ROI.
            frame[418:456, PICKUP_PILL_X : PICKUP_PILL_X + 185] = (42, 46, 53)
            frame[428:446, PICKUP_PILL_X + 26 : PICKUP_PILL_X + 96] = (235, 235, 235)

            # Without the `[F]` badge, the pill is detected as a normal dialogue choice.
            hit_no_f = detector.detect(frame, include_waiting=True, vertical_scale=v_scale)
            self.assertIsNotNone(hit_no_f)
            assert hit_no_f is not None
            self.assertEqual(hit_no_f.kind, "choice")

            # Paste the scaled `[F]` keycap badge inside INTERACT_F_ROI: must suppress BOTH
            # fake choice clicking AND fake typing/teardrop F presses!
            f_tpl = detector._interact_f_for_scale(v_scale)
            assert f_tpl is not None
            fh, fw = f_tpl.shape[:2]
            fx = INTERACT_F_ROI[0] + 12
            fy = 430
            frame[fy : fy + fh, fx : fx + fw] = f_tpl
            self.assertIsNone(
                detector.detect(frame, include_waiting=True, vertical_scale=v_scale),
                f"expected overworld [F] prompt to suppress dialogue detection at v_scale={v_scale}",
            )

    def test_unpacked_neighbor_and_functional_dialogue_blacklist_coverage(self) -> None:
        from obsyc.agent.action.assist.kinds.dialogue import match_dialogue_choice_blacklist
        from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST

        # Every neighbor/functional menu variant observed in Issue #139 and unpacked game tables must be blocked.
        protected_menus = (
            ["我有事找你。", "下次聊。"],
            ["有点事找你。", "回见。"],
            ["找你有点事。", "晚点再聊。"],
            ["和你聊聊。", "想送你礼物！", "一起聚餐吧！", "现在没事了……"],
            ["聊点什么吗？", "这礼物，请收下！", "起聚餐吧!", "我想好再找你……"],
            ["我们聊天吧？", "有礼物送你！", "送你礼物！", "还是下次再说吧……"],
            ["查看指南", "开始游戏"],
            ["请原地等我一下。", "走吧！跟紧我。", "先在这里自由活动吧！", "我还有事，先玩到这？"],
            ["占卜一下！", "想要兑换玩偶！", "斗虫对战，开始！", "今日猜个石", "切磋一下咏春吧。"],
            ["我要捐赠生物！", "我随便逛逛……"],
            ["出发，去星海旅行！", "去星空街市，逛街！", "拜访好友的星球。"],
            ["今日菜市", "我想买点", "我要卖闲置", "高价收购家具？"],
            ["确认搬迁计划", "让我再想想"],
            ["便宜一点吧。", "抱歉，还是算了。"],
        )
        for menu in protected_menus:
            self.assertIsNotNone(
                match_dialogue_choice_blacklist(menu, DEFAULT_DIALOGUE_CHOICE_BLACKLIST),
                f"expected protected menu to be blocked: {menu}",
            )

        # Ordinary story dialogue choices must remain unaffected.
        safe_story_menus = (
            ["好的"],
            ["找到问题根源，解决它。", "会钓到的，赐予你运气。"],
            ["很健康！", "很疲惫。"],
            ["需要帮忙么？", "我可以帮你！"],
            ["这是温泉药浴水。"],
        )
        for menu in safe_story_menus:
            self.assertIsNone(
                match_dialogue_choice_blacklist(menu, DEFAULT_DIALOGUE_CHOICE_BLACKLIST),
                f"normal story choice should not be blocked: {menu}",
            )

    def test_dialogue_detector_suppresses_fading_stacked_and_unscaled_16x10_interact_f(self) -> None:
        from obsyc.agent.action.assist.pickup_prompt import PICKUP_PILL_X
        from obsyc.agent.shared.dialogue import DialogueDetector, QUOTE_ROI
        from obsyc.agent.game_view import scale_bottom_anchored_roi

        detector = DialogueDetector()
        if not detector.ready or detector._quote_template is None or detector._interact_f_template is None:
            self.skipTest("dialogue or interact_f templates missing")

        def _base_closing_frame(bg_bgr: tuple[int, int, int], v_scale: float) -> np.ndarray:
            frame = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
            frame[520:695, 340:950] = (212, 234, 236)
            frame[570:595, 420:760] = (55, 65, 80)
            quote_tpl, _, _ = detector._templates_for_scale(v_scale)
            assert quote_tpl is not None
            _, q_bgr, q_alpha = quote_tpl
            qx, qy, _, _ = scale_bottom_anchored_roi(QUOTE_ROI, v_scale, pad_y=4)
            qh, qw = q_bgr.shape[:2]
            alpha = q_alpha[:, :, None].astype(np.float32) / 255.0
            dst = frame[qy + 4 : qy + 4 + qh, qx : qx + qw].astype(np.float32)
            frame[qy + 4 : qy + 4 + qh, qx : qx + qw] = np.clip(
                q_bgr.astype(np.float32) * alpha + dst * (1.0 - alpha), 0, 255
            ).astype(np.uint8)
            # Charcoal `[F] 艾莎莎尼` pill inside CHOICE_ROI
            frame[418:456, PICKUP_PILL_X : PICKUP_PILL_X + 185] = (42, 46, 53)
            frame[428:446, PICKUP_PILL_X + 26 : PICKUP_PILL_X + 96] = (235, 235, 235)
            return frame

        raw_f = detector._interact_f_template
        fh, fw = raw_f.shape[:2]

        # 1. Fading-in `[F]` at 60% opacity over bright sky must suppress detection.
        sky_frame = _base_closing_frame((210, 200, 180), 1.0)
        patch = sky_frame[430 : 430 + fh, 842 : 842 + fw].astype(np.float32)
        sky_frame[430 : 430 + fh, 842 : 842 + fw] = np.clip(
            raw_f.astype(np.float32) * 0.60 + patch * 0.40, 0, 255
        ).astype(np.uint8)
        self.assertIsNone(detector.detect(sky_frame, include_waiting=True, vertical_scale=1.0))

        # 2. Stacked `[F]` prompt higher up inside CHOICE_ROI (y=260, above INTERACT_F_ROI y=340).
        stacked_frame = _base_closing_frame((75, 110, 95), 1.0)
        stacked_frame[260 : 260 + fh, 842 : 842 + fw] = raw_f
        self.assertIsNone(detector.detect(stacked_frame, include_waiting=True, vertical_scale=1.0))

        # 3. Native 16:10 (`vertical_scale=0.9`) with an unscaled `[F]` badge (as observed in v0.2.4 logs).
        unscaled_16x10 = _base_closing_frame((75, 110, 95), 0.9)
        unscaled_16x10[430 : 430 + fh, 842 : 842 + fw] = raw_f
        self.assertIsNone(detector.detect(unscaled_16x10, include_waiting=True, vertical_scale=0.9))

    def test_bubble_text_sig_is_fade_invariant_yet_detects_typing_and_colored_text(self) -> None:
        from obsyc.agent.action.assist.bubble_text import is_other_text, read_bubble

        split_bg = np.full((720, 1280, 3), (40, 50, 45), dtype=np.float32)
        split_bg[:, 640:] = (200, 215, 220)

        def _thin_text_frame(n_chars: int, *, color: tuple[int, int, int] = (55, 65, 80), alpha: float = 1.0) -> np.ndarray:
            bubble = split_bg.copy()
            bubble[520:685, 350:938] = (212, 234, 236)
            for i in range(n_chars):
                x0 = 400 + i * 20
                bubble[570:588, x0 : x0 + 2] = color
                bubble[570:572, x0 : x0 + 14] = color
                bubble[578:580, x0 : x0 + 14] = color
                bubble[570:588, x0 + 12 : x0 + 14] = color
            return np.clip(bubble * alpha + split_bg * (1.0 - alpha), 0, 255).astype(np.uint8)

        sig_10 = read_bubble(_thin_text_frame(10, alpha=1.0))
        for fade_alpha in (0.97, 0.94, 0.90, 0.85):
            sig_fade = read_bubble(_thin_text_frame(10, alpha=fade_alpha))
            self.assertFalse(
                is_other_text(sig_10, sig_fade),
                f"alpha fade {fade_alpha} must not look like changed dialogue text",
            )

        for color in ((55, 65, 80), (80, 175, 95), (60, 175, 225), (145, 165, 180)):
            sig_partial = read_bubble(_thin_text_frame(6, color=color, alpha=1.0))
            sig_partial_fade = read_bubble(_thin_text_frame(6, color=color, alpha=0.90))
            sig_full = read_bubble(_thin_text_frame(10, color=color, alpha=1.0))
            self.assertFalse(is_other_text(sig_partial, sig_partial_fade))
            self.assertTrue(is_other_text(sig_partial, sig_full))

    def test_bubble_text_sig_tolerates_closing_bounce_scale_yet_detects_new_text(self) -> None:
        from obsyc.agent.action.assist.bubble_text import is_other_text, read_bubble

        def _render_multiline(line_counts: tuple[int, ...], *, glyph_offset: int = 0) -> np.ndarray:
            frame = np.full((720, 1280, 3), (60, 85, 72), dtype=np.uint8)
            frame[520:685, 350:938] = (212, 234, 236)
            for row, count in enumerate(line_counts):
                y = 555 + row * 32
                for i in range(count):
                    x = 390 + i * 20
                    kind = (i + row + glyph_offset) % 3
                    if kind == 0:
                        frame[y : y + 18, x : x + 2] = (55, 65, 80)
                        frame[y : y + 2, x : x + 14] = (55, 65, 80)
                        frame[y + 16 : y + 18, x : x + 14] = (55, 65, 80)
                        frame[y : y + 18, x + 12 : x + 14] = (55, 65, 80)
                    elif kind == 1:
                        frame[y : y + 18, x + 6 : x + 8] = (55, 65, 80)
                        frame[y + 8 : y + 10, x : x + 14] = (55, 65, 80)
                    else:
                        frame[y : y + 18, x : x + 3] = (55, 65, 80)
                        frame[y + 15 : y + 18, x : x + 14] = (55, 65, 80)
            return frame

        base_3line = _render_multiline((16, 16, 12))
        sig_base = read_bubble(base_3line)
        for bounce_scale in (1.012, 1.024, 1.032):
            bounced = _scale_bounce(base_3line, bounce_scale)
            sig_bounced = read_bubble(bounced)
            self.assertFalse(
                is_other_text(sig_base, sig_bounced),
                f"closing bounce scale {bounce_scale} must still match the same dialogue line",
            )

        # Typing more characters on line 3 or replacing the line with different text must still count as changed.
        sig_line3_typed = read_bubble(_render_multiline((16, 16, 15)))
        sig_diff_page = read_bubble(_render_multiline((16, 16, 12), glyph_offset=1))
        self.assertTrue(is_other_text(sig_base, sig_line3_typed))
        self.assertTrue(is_other_text(sig_base, sig_diff_page))

        # Single-line typing (+1 char) must also be detected immediately.
        sig_1l_10 = read_bubble(_render_multiline((10,)))
        sig_1l_11 = read_bubble(_render_multiline((11,)))
        self.assertTrue(is_other_text(sig_1l_10, sig_1l_11))

class _HudFootprintsCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CollectionAssistVision()

    def _frame_with_hud_badge(self, bx: int, by: int, *, width: int = 1280) -> np.ndarray:
        frame = np.full((720, width, 3), (95, 75, 45), dtype=np.uint8)
        tpl = self.vision.badge_template
        assert tpl is not None
        th, tw = tpl.shape[:2]
        x0 = bx - tw // 2
        y0 = by - th // 2
        frame[y0 : y0 + th, x0 : x0 + tw] = tpl
        return frame

    def _make_stub_runtime(
        self,
        *,
        hud_clean: np.ndarray,
        fp_screen: np.ndarray,
        use_bg: bool = False,
        can_open: bool = True,
        can_close: bool = True,
    ):
        class _StubRuntime:
            def __init__(self) -> None:
                self.stopped = False
                self.in_fp = False
                self.keys: list[int] = []
                self.clicks: list[tuple[int, int]] = []
                self.logs: list[str] = []

            def _use_background_input(self) -> bool:
                return use_bg

            def capture(self):
                return fp_screen if self.in_fp else hud_clean

            def sleep(self, seconds):
                pass

            def press_key(self, vk, post_delay=0.0):
                self.keys.append(vk)
                if vk == ord("L") and can_open:
                    self.in_fp = True
                elif vk == 27 and can_close:
                    self.in_fp = False
                return True

            def click(self, x, y, post_delay=0.0):
                self.clicks.append((x, y))
                if not self.in_fp and can_open and x >= 880 and y <= 100:
                    self.in_fp = True
                elif self.in_fp and can_close and x >= 1150 and y <= 100:
                    self.in_fp = False
                return True

            def find_text(self, keywords, roi=None, frame=None, exact=False):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if frame is fp_screen:
                    if any("足迹手册" in k for k in kws):
                        return SimpleNamespace(text="足迹手册", box=(40, 25, 120, 35))
                    return None
                if any("络米足迹" in k or "足迹" in k for k in kws) and roi and roi[0] >= 800:
                    return SimpleNamespace(text="络米足迹", box=(1060, 46, 68, 22))
                return None

            def wait_for_text(self, keywords, roi=None, timeout=2.0):
                return self.find_text(keywords, roi=roi, frame=self.capture())

            def log(self, msg: str, detail: bool = False):
                self.logs.append(msg)

        return _StubRuntime()


class TestHudFootprintsAutoClaim(_HudFootprintsCase):
    def test_hud_badge_zero_ocr_when_absent_and_rejects_non_footprints(self) -> None:
        from obsyc.agent.claim_assist import find_hud_footprints_badge

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        ocr_calls = 0

        class _FakeRuntime:
            def find_text(self, keywords, roi=None, frame=None, exact=False):
                nonlocal ocr_calls
                ocr_calls += 1
                if roi and roi[0] >= 1100:
                    return SimpleNamespace(text="街市导览", box=(roi[0], roi[1], 60, 20))
                return SimpleNamespace(text="活动中心", box=(roi[0], roi[1], 60, 20))

        # 1. No badge on HUD -> zero OCR calls!
        blank = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        self.assertIsNone(find_hud_footprints_badge(_FakeRuntime(), blank, self.vision.badge_template))
        self.assertEqual(ocr_calls, 0)

        # 2. Badge on Bazaar 「街市导览」 (x=1180) or 「活动中心」 (x=965) -> strictly rejected.
        bazaar_frame = self._frame_with_hud_badge(1180, 17)
        self.assertIsNone(find_hud_footprints_badge(_FakeRuntime(), bazaar_frame, self.vision.badge_template))
        self.assertGreaterEqual(ocr_calls, 1)

        activity_frame = self._frame_with_hud_badge(965, 17)
        self.assertIsNone(find_hud_footprints_badge(_FakeRuntime(), activity_frame, self.vision.badge_template))

    def test_hud_badge_detects_standard_and_shifted_footprints_slot(self) -> None:
        from obsyc.agent.claim_assist import find_hud_footprints_badge

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        class _FootprintsRuntime:
            def __init__(self, target_x: int) -> None:
                self.target_x = target_x

            def find_text(self, keywords, roi=None, frame=None, exact=False):
                if roi is None:
                    return None
                cx = roi[0] + roi[2] // 2
                if abs(cx - (self.target_x - 22)) <= 24:
                    return SimpleNamespace(text="络米足迹", box=(roi[0], roi[1], 60, 20))
                return None

        # Standard island layout (x=1180) and shifted layout with 星球建设 unlocked (x=1108).
        for badge_x in (1180, 1108):
            frame = self._frame_with_hud_badge(badge_x, 17)
            pt = find_hud_footprints_badge(_FootprintsRuntime(badge_x), frame, self.vision.badge_template)
            self.assertIsNotNone(pt, f"expected match for badge_x={badge_x}")
            assert pt is not None
            self.assertAlmostEqual(pt[0], badge_x - 24, delta=4)
            self.assertAlmostEqual(pt[1], 39, delta=4)

    def test_maybe_claim_hud_footprints_claims_closes_and_respects_cooldowns(self) -> None:
        from obsyc.agent.claim_assist import HudFootprintsClaimState, maybe_claim_hud_footprints

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)

        class _StubAdapter:
            def __init__(self) -> None:
                self.released = 0

            def release(self) -> None:
                self.released += 1

        class _StubRuntime:
            def __init__(self) -> None:
                self.stopped = False
                self.in_fp = False
                self.keys: list[int] = []
                self.clicks: list[tuple[int, int]] = []
                self.logs: list[str] = []

            def _use_background_input(self) -> bool:
                return False

            def capture(self):
                return fp_screen if self.in_fp else hud_clean

            def sleep(self, seconds):
                pass

            def press_key(self, vk, post_delay=0.0):
                self.keys.append(vk)
                if vk == ord("L"):
                    self.in_fp = True
                elif vk == 27:
                    self.in_fp = False
                return True

            def click(self, x, y, post_delay=0.0):
                self.clicks.append((x, y))
                return True

            def find_text(self, keywords, roi=None, frame=None, exact=False):
                kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
                if frame is fp_screen:
                    if any("足迹手册" in k for k in kws):
                        return SimpleNamespace(text="足迹手册", box=(40, 25, 120, 35))
                    return None
                if any("络米足迹" in k or "足迹" in k for k in kws) and roi and roi[0] >= 800:
                    return SimpleNamespace(text="络米足迹", box=(roi[0], roi[1], 60, 20))
                return None

            def wait_for_text(self, keywords, roi=None, timeout=2.0):
                return self.find_text(keywords, roi=roi, frame=self.capture())

            def log(self, msg: str, detail: bool = False):
                self.logs.append(msg)

        now = [100.0]
        state = HudFootprintsClaimState()
        rt = _StubRuntime()
        adapter = _StubAdapter()

        # 1. Happy path: opens with L, claims 2 perm + 1 daily, closes with Esc, enters 25s cooldown.
        with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(2, 1)):
            res = maybe_claim_hud_footprints(
                rt,
                hud_badged,
                self.vision,
                state,
                adapter=adapter,
                now_fn=lambda: now[0],
            )
        self.assertTrue(res.triggered)
        self.assertEqual(res.claimed_perm, 2)
        self.assertEqual(res.claimed_daily, 1)
        self.assertTrue(res.returned_to_hud)
        self.assertEqual(adapter.released, 1)
        self.assertEqual(rt.keys, [ord("L"), 27])
        self.assertEqual(state.total_claimed, 3)

        # 2. Immediate re-check inside cooldown is skipped without opening UI.
        now[0] = 110.0
        res_cd = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, now_fn=lambda: now[0])
        self.assertFalse(res_cd.triggered)
        self.assertEqual(res_cd.reason, "cooldown")

        # 3. After cooldown expires, 0-claim result sets a long 300s anti-loop cooldown.
        now[0] = 130.0
        with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 0)):
            res_zero = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, now_fn=lambda: now[0])
        self.assertTrue(res_zero.triggered)
        self.assertEqual(res_zero.reason, "nothing_claimed")
        self.assertGreaterEqual(state.cooldown_until, 429.0)

    def test_footprints_exit_waits_on_ocr_miss_and_only_clicks_x_on_confirmed_page(self) -> None:
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_HEADER_ROI,
            FOOTPRINTS_HUD_CLOSE_X_FALLBACK,
            _close_footprints_to_main_hud,
        )

        for states, expected_keys, expected_clicks, returned in (
            (("page", "unknown", "unknown", "hud"), [27], [], True),
            (("page", "unknown", "page", "hud"), [27], [], True),
            (("reward", "page", "page", "page", "hud"), [27], [(640, 675), FOOTPRINTS_HUD_CLOSE_X_FALLBACK], True),
            (("page", "unknown"), [27], [], False),
            (("unknown",), [], [], False),
        ):
            with self.subTest(states=states):
                frames = iter(states)
                state = "unknown"
                keys = []
                clicks = []

                def capture():
                    nonlocal state
                    state = next(frames, "unknown")
                    return np.zeros((720, 1280, 3), dtype=np.uint8)

                def find_text(_keywords, *, roi, frame):
                    text = {
                        ("page", FOOTPRINTS_HEADER_ROI): "足迹手册",
                        ("hud", NAMES_ROI): "背包",
                        ("reward", PROMPTS_ROI): "点击屏幕继续",
                    }.get((state, roi))
                    return SimpleNamespace(text=text) if text else None

                runtime = SimpleNamespace(
                    stopped=False,
                    capture=capture,
                    find_text=find_text,
                    press_key=lambda key, **_: keys.append(key),
                    click=lambda x, y, **_: clicks.append((x, y)),
                    sleep=lambda _seconds: None,
                )
                self.assertEqual(_close_footprints_to_main_hud(runtime), returned)
                self.assertEqual(keys, expected_keys)
                self.assertEqual(clicks, expected_clicks)

    def test_fishing_task_options_default_auto_claim_footprints_off(self) -> None:
        cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        opts = cfg["option"]
        for opt_name in ("InlandLakeFishing_AutoClaimFootprints", "CoastalFishing_AutoClaimFootprints"):
            self.assertIn(opt_name, opts)
            self.assertEqual(opts[opt_name]["type"], "switch")
            self.assertEqual(opts[opt_name]["default_case"], "No")
        tasks = {t["name"]: t for t in cfg["task"]}
        self.assertIn("InlandLakeFishing_AutoClaimFootprints", tasks["fishing_inland_lake"]["option"])
        self.assertIn("CoastalFishing_AutoClaimFootprints", tasks["fishing_coastal"]["option"])


@pytest.mark.parametrize("raw, expected", [
    (None, (5, 50, True)),
    ("", (5, 50, True)),
    ("   ", (5, 50, True)),
    ("05:50", (5, 50, True)),
    ("5:50", (5, 50, True)),
    (" 23:45 ", (23, 45, True)),
    ("00:00", (0, 0, True)),
    ("06:00", (6, 0, True)),
    ("05：50", (5, 50, True)),
    ("24:00", (5, 50, False)),
    ("05:60", (5, 50, False)),
    ("5:5", (5, 50, False)),
    ("abc", (5, 50, False)),
    (123, (5, 50, False)),
    (True, (5, 50, False)),
])
def test_parse_footprints_claim_time(raw, expected):
    from obsyc.agent.claim_assist import parse_footprints_claim_time

    assert parse_footprints_claim_time(raw) == expected


class TestHudFootprintsScheduledClaim(_HudFootprintsCase):
    def test_parse_mode_and_time_with_invalid_fallback(self) -> None:
        from obsyc.agent.claim_assist import (
            DEFAULT_FOOTPRINTS_CLAIM_TIME,
            FOOTPRINTS_CLAIM_MODE_REALTIME,
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            HudFootprintsClaimState,
            normalize_footprints_claim_mode,
            warn_if_invalid_scheduled_footprints_time,
        )

        self.assertEqual(normalize_footprints_claim_mode(None), FOOTPRINTS_CLAIM_MODE_REALTIME)
        self.assertEqual(normalize_footprints_claim_mode(""), FOOTPRINTS_CLAIM_MODE_REALTIME)
        self.assertEqual(normalize_footprints_claim_mode("unknown"), FOOTPRINTS_CLAIM_MODE_REALTIME)
        self.assertEqual(normalize_footprints_claim_mode("scheduled"), FOOTPRINTS_CLAIM_MODE_SCHEDULED)
        self.assertEqual(normalize_footprints_claim_mode(" SCHEDULED "), FOOTPRINTS_CLAIM_MODE_SCHEDULED)

        legacy_state = HudFootprintsClaimState.from_params({"auto_claim_footprints": True})
        self.assertEqual(legacy_state.mode, FOOTPRINTS_CLAIM_MODE_REALTIME)
        self.assertEqual(legacy_state.scheduled_time, DEFAULT_FOOTPRINTS_CLAIM_TIME)
        self.assertFalse(legacy_state.is_scheduled_mode)

        bad_state = HudFootprintsClaimState.from_params(
            {"auto_claim_footprints_mode": "scheduled", "auto_claim_footprints_time": "25:99"}
        )
        self.assertTrue(bad_state.is_scheduled_mode)
        self.assertEqual(bad_state.normalized_scheduled_time, DEFAULT_FOOTPRINTS_CLAIM_TIME)
        logs: list[str] = []
        rt = SimpleNamespace(log=lambda msg, detail=False: logs.append(msg))
        self.assertEqual(warn_if_invalid_scheduled_footprints_time(rt, bad_state), (5, 50))
        self.assertEqual(warn_if_invalid_scheduled_footprints_time(rt, bad_state), (5, 50))
        self.assertEqual(len(logs), 1)
        self.assertIn("25:99", logs[0])
        self.assertIn(DEFAULT_FOOTPRINTS_CLAIM_TIME, logs[0])

    def test_scheduled_trigger_mapping_across_midnight_and_daily_reset(self) -> None:
        from datetime import datetime, timezone
        from obsyc.agent.claim_assist import scheduled_claim_trigger_at
        from obsyc.agent.daily.clock import SERVER_TIMEZONE, server_day_key

        # Default 05:50 on game day 2026-04-10 (2026-04-10 06:00 .. 2026-04-11 05:59:59).
        t_evening = datetime(2026, 4, 10, 22, 0, 0, tzinfo=SERVER_TIMEZONE)
        t_before = datetime(2026, 4, 11, 5, 49, 59, tzinfo=SERVER_TIMEZONE)
        t_exact = datetime(2026, 4, 11, 5, 50, 0, tzinfo=SERVER_TIMEZONE)
        t_late = datetime(2026, 4, 11, 5, 55, 0, tzinfo=SERVER_TIMEZONE)
        t_reset = datetime(2026, 4, 11, 6, 0, 0, tzinfo=SERVER_TIMEZONE)

        expected_apr10_trigger = datetime(2026, 4, 11, 5, 50, 0, tzinfo=SERVER_TIMEZONE)
        self.assertEqual(scheduled_claim_trigger_at(5, 50, t_evening), expected_apr10_trigger)
        self.assertLess(t_evening, expected_apr10_trigger)
        self.assertEqual(scheduled_claim_trigger_at(5, 50, t_before), expected_apr10_trigger)
        self.assertLess(t_before, expected_apr10_trigger)
        self.assertEqual(scheduled_claim_trigger_at(5, 50, t_exact), expected_apr10_trigger)
        self.assertGreaterEqual(t_exact, expected_apr10_trigger)
        self.assertEqual(scheduled_claim_trigger_at(5, 50, t_late), expected_apr10_trigger)
        self.assertGreaterEqual(t_late, expected_apr10_trigger)

        # At 06:00 the game day advances to 2026-04-11, pushing trigger to 2026-04-12 05:50.
        self.assertEqual(server_day_key(t_reset), "2026-04-11")
        self.assertEqual(
            scheduled_claim_trigger_at(5, 50, t_reset),
            datetime(2026, 4, 12, 5, 50, 0, tzinfo=SERVER_TIMEZONE),
        )

        # Evening target 23:50 belongs to the calendar day of server_day_start; 01:00 next morning is catch-up eligible.
        t_2350 = datetime(2026, 4, 10, 23, 50, 0, tzinfo=SERVER_TIMEZONE)
        t_0100 = datetime(2026, 4, 11, 1, 0, 0, tzinfo=SERVER_TIMEZONE)
        self.assertEqual(scheduled_claim_trigger_at(23, 50, t_evening), t_2350)
        self.assertEqual(scheduled_claim_trigger_at(23, 50, t_0100), t_2350)
        self.assertGreaterEqual(t_0100, t_2350)

        # UTC input converts cleanly to UTC+8 (21:50Z == next day 05:50+08:00).
        t_utc = datetime(2026, 4, 10, 21, 50, 0, tzinfo=timezone.utc)
        self.assertEqual(scheduled_claim_trigger_at(5, 50, t_utc), expected_apr10_trigger)

    def test_scheduled_claim_waits_claims_once_persists_per_account_and_resets_at_0600(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.account_state import load_account_state
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            FOOTPRINTS_SCHEDULED_STATE_KEY,
            HudFootprintsClaimState,
            is_scheduled_footprints_claim_due,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        rt = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
        cur_dt = datetime(2026, 4, 10, 22, 0, 0, tzinfo=SERVER_TIMEZONE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="05:50")

            timing = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_dt,
                account_key="CN:1001",
                state_root=root,
            )
            is_due = partial(is_scheduled_footprints_claim_due, **timing)
            claim = partial(maybe_claim_hud_footprints, rt, **timing)

            # 1. Before 05:50 (even with bright badge): skipped without opening UI.
            self.assertFalse(is_due(state))
            res_early = claim(hud_badged, self.vision, state)
            self.assertFalse(res_early.triggered)
            self.assertEqual(res_early.reason, "not_due")
            self.assertEqual(rt.keys, [])

            # 2. At 05:50 (even without badge): opens Footprints, claims, closes, persists for CN:1001.
            cur_dt = datetime(2026, 4, 11, 5, 50, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_due(state))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(2, 1)):
                res_due = claim(hud_clean, self.vision, state)
            self.assertTrue(res_due.triggered)
            self.assertEqual(res_due.reason, "claimed")
            self.assertEqual(res_due.total_claimed, 3)
            self.assertTrue(res_due.returned_to_hud)
            self.assertEqual(rt.keys, [ord("L"), 27])

            persisted = load_account_state(root)
            self.assertNotIn("tasks", persisted)
            self.assertIn("2026-04-10", persisted["accounts"]["CN:1001"][FOOTPRINTS_SCHEDULED_STATE_KEY])

            # 3. Task restart / mode switch on same game day & same account -> skipped via persisted state.
            cur_dt = datetime(2026, 4, 11, 5, 55, 0, tzinfo=SERVER_TIMEZONE)
            restarted_state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="05:50")
            self.assertFalse(is_due(restarted_state))
            res_dup = claim(hud_badged, self.vision, restarted_state)
            self.assertFalse(res_dup.triggered)
            self.assertEqual(res_dup.reason, "already_claimed_today")
            self.assertEqual(len(rt.keys), 2)

            # 4. Different account (CN:2002) on same game day -> isolated and still claims once.
            acct_b_state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="05:50")
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 0)):
                res_b = claim(hud_clean, self.vision, acct_b_state, account_key="CN:2002")
            self.assertTrue(res_b.triggered)
            self.assertEqual(res_b.reason, "claimed")

            # 5. Daily reset at 06:00 -> not due yet; next day late start 05:52 catch-up claims cleanly.
            cur_dt = datetime(2026, 4, 11, 6, 0, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_due(state))
            cur_dt = datetime(2026, 4, 12, 5, 52, 0, tzinfo=SERVER_TIMEZONE)
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 2)):
                res_next = claim(hud_clean, self.vision, state)
            self.assertTrue(res_next.triggered)
            self.assertEqual(res_next.reason, "claimed")
            self.assertEqual(res_next.claimed_daily, 2)

    def test_scheduled_claim_zero_rewards_marks_done_and_prunes_stale_days(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.account_state import load_account_state, save_account_state
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            FOOTPRINTS_SCHEDULED_STATE_KEY,
            HudFootprintsClaimState,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import MAX_RETAINED_DAYS, SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        rt = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
        cur_dt = datetime(2026, 4, 11, 5, 51, 0, tzinfo=SERVER_TIMEZONE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale_days = {f"2026-03-{d:02d}": {"status": "done"} for d in range(1, 17)}
            save_account_state(
                {
                    "current_uid": "CN:999999",
                    "accounts": {
                        "CN:999999": {
                            "redeemed_codes": ["TESTCODE"],
                            FOOTPRINTS_SCHEDULED_STATE_KEY: stale_days,
                        }
                    },
                },
                root,
            )

            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="05:50")
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 0)):
                res = maybe_claim_hud_footprints(
                    rt,
                    hud_clean,
                    self.vision,
                    state,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    state_root=root,
                )
            self.assertTrue(res.triggered)
            self.assertEqual(res.reason, "nothing_claimed")
            self.assertTrue(res.returned_to_hud)

            # Confirmed 0-claim marks today done and won't re-open on same game day.
            res2 = maybe_claim_hud_footprints(
                rt,
                hud_clean,
                self.vision,
                state,
                now_fn=lambda: 500.0,
                server_now_fn=lambda: cur_dt,
                state_root=root,
            )
            self.assertFalse(res2.triggered)
            self.assertEqual(res2.reason, "already_claimed_today")

            saved = load_account_state(root)
            bucket = saved["accounts"]["CN:999999"]
            self.assertEqual(bucket["redeemed_codes"], ["TESTCODE"])
            records = bucket[FOOTPRINTS_SCHEDULED_STATE_KEY]
            self.assertEqual(len(records), MAX_RETAINED_DAYS)
            self.assertIn("2026-04-10", records)
            self.assertNotIn("2026-03-01", records)

    def test_scheduled_claim_open_and_close_failures_retry_with_cooldown_and_cap(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            HudFootprintsClaimState,
            is_scheduled_footprints_claimed_today,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        cur_dt = [datetime(2026, 4, 11, 5, 50, 0, tzinfo=SERVER_TIMEZONE)]
        mono = [100.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Open failure: does not mark done, enforces cooldown, caps at scheduled_max_retries=2.
            rt_fail_open = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen, can_open=False)
            state_open = HudFootprintsClaimState(
                mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED,
                scheduled_time="05:50",
                scheduled_max_retries=2,
                scheduled_retry_cooldown_s=60.0,
            )
            for now, triggered, reason in (
                (100.0, True, "open_failed"),
                (120.0, False, "retry_cooldown"),
                (170.0, True, "open_failed"),
                (300.0, False, "retry_exhausted"),
            ):
                with self.subTest(now=now, reason=reason):
                    mono[0] = now
                    result = maybe_claim_hud_footprints(
                        rt_fail_open, hud_clean, self.vision, state_open,
                        now_fn=lambda: mono[0],
                        server_now_fn=lambda: cur_dt[0],
                        account_key="CN:1001",
                        state_root=root,
                    )
                    self.assertEqual(result.triggered, triggered)
                    self.assertEqual(result.reason, reason)
                    self.assertFalse(
                        is_scheduled_footprints_claimed_today(
                            day_key="2026-04-10", account_key="CN:1001", root=root
                        )
                    )

            # 2. Close failure: does not mark done, retries after cooldown and completes once close succeeds.
            rt_fail_close = self._make_stub_runtime(
                hud_clean=hud_clean, fp_screen=fp_screen, can_open=True, can_close=False
            )
            state_close = HudFootprintsClaimState(
                mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED,
                scheduled_time="05:50",
                scheduled_max_retries=2,
                scheduled_retry_cooldown_s=60.0,
            )
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 0)):
                rc1 = maybe_claim_hud_footprints(
                    rt_fail_close,
                    hud_clean,
                    self.vision,
                    state_close,
                    now_fn=lambda: mono[0],
                    server_now_fn=lambda: cur_dt[0],
                    account_key="CN:2002",
                    state_root=root,
                )
            self.assertTrue(rc1.triggered)
            self.assertFalse(rc1.returned_to_hud)
            self.assertEqual(rc1.reason, "close_failed")
            self.assertFalse(
                is_scheduled_footprints_claimed_today(
                    day_key="2026-04-10", account_key="CN:2002", root=root
                )
            )

            mono[0] = 400.0
            rt_ok = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 1)):
                rc2 = maybe_claim_hud_footprints(
                    rt_ok,
                    hud_clean,
                    self.vision,
                    state_close,
                    now_fn=lambda: mono[0],
                    server_now_fn=lambda: cur_dt[0],
                    account_key="CN:2002",
                    state_root=root,
                )
            self.assertTrue(rc2.triggered)
            self.assertTrue(rc2.returned_to_hud)
            self.assertEqual(rc2.reason, "claimed")
            self.assertTrue(
                is_scheduled_footprints_claimed_today(
                    day_key="2026-04-10", account_key="CN:2002", root=root
                )
            )

    def test_scheduled_claim_background_input_uses_hud_ocr_entry_without_badge(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            HudFootprintsClaimState,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        rt_bg = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen, use_bg=True)
        cur_dt = datetime(2026, 4, 11, 5, 50, 0, tzinfo=SERVER_TIMEZONE)

        with tempfile.TemporaryDirectory() as tmp:
            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="05:50")
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 1)):
                res = maybe_claim_hud_footprints(
                    rt_bg,
                    hud_clean,
                    self.vision,
                    state,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    account_key="CN:3003",
                    state_root=Path(tmp),
                )
            self.assertTrue(res.triggered)
            self.assertEqual(res.reason, "claimed")
            self.assertEqual(res.total_claimed, 2)
            # In background input mode, hotkey L is skipped and OCR entry click is used instead.
            self.assertNotIn(ord("L"), rt_bg.keys)
            self.assertTrue(rt_bg.clicks)

    def test_scheduled_claim_options_schema_mcp_and_i18n_parity(self) -> None:
        from obsyc import mcp as mcp_server

        cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        opts = cfg["option"]

        for prefix, entry in (
            ("CoastalFishing", "Obsyc_CoastalFishing"),
            ("InlandLakeFishing", "Obsyc_InlandLakeFishing"),
        ):
            sw = opts[f"{prefix}_AutoClaimFootprints"]
            self.assertEqual(sw["type"], "switch")
            self.assertEqual(sw["default_case"], "No")
            yes_case = next(c for c in sw["cases"] if c["name"] == "Yes")
            self.assertEqual(yes_case["option"], [f"{prefix}_AutoClaimFootprintsMode"])

            mode_opt = opts[f"{prefix}_AutoClaimFootprintsMode"]
            self.assertEqual(mode_opt["type"], "select")
            self.assertEqual(mode_opt["default_case"], "realtime")
            sched_case = next(c for c in mode_opt["cases"] if c["name"] == "scheduled")
            self.assertEqual(sched_case["option"], [f"{prefix}_AutoClaimFootprintsTime"])
            self.assertEqual(
                sched_case["pipeline_override"][entry]["custom_action_param"],
                {"auto_claim_footprints_mode": "scheduled"},
            )

            time_opt = opts[f"{prefix}_AutoClaimFootprintsTime"]
            self.assertEqual(time_opt["type"], "input")
            inp = time_opt["inputs"][0]
            self.assertEqual(inp["name"], "time")
            self.assertEqual(inp["default"], "05:50")
            self.assertEqual(inp["input_type"], "time")
            self.assertEqual(
                time_opt["pipeline_override"][entry]["custom_action_param"],
                {"auto_claim_footprints_time": "{time}"},
            )

            for raw_key in (
                mode_opt["label"],
                mode_opt["description"],
                *(c["label"] for c in mode_opt["cases"]),
                time_opt["label"],
                time_opt["description"],
                inp["label"],
                inp["pattern_msg"],
            ):
                self.assertTrue(raw_key.startswith("$"))
                i18n_key = raw_key[1:]
                self.assertTrue(zh.get(i18n_key), f"Missing zh_cn i18n key: {i18n_key}")
                self.assertTrue(en.get(i18n_key), f"Missing en_us i18n key: {i18n_key}")

        interface = mcp_server.load_interface()
        mode_def = interface["options"]["CoastalFishing_AutoClaimFootprintsMode"]
        time_def = interface["options"]["CoastalFishing_AutoClaimFootprintsTime"]
        self.assertEqual(
            mcp_server.checked_value("CoastalFishing_AutoClaimFootprintsMode", mode_def, "scheduled"),
            {"type": "select", "caseName": "scheduled"},
        )
        self.assertEqual(
            mcp_server.checked_value("CoastalFishing_AutoClaimFootprintsTime", time_def, {"time": "05:50"}),
            {"type": "input", "values": {"time": "05:50"}},
        )
        self.assertEqual(
            mcp_server.checked_value("CoastalFishing_AutoClaimFootprintsTime", time_def, {"time": "23:50"}),
            {"type": "input", "values": {"time": "23:50"}},
        )
        for bad_time in ("", "24:00", "05:60", "5:5", "abc"):
            with self.assertRaises(mcp_server.ToolError):
                mcp_server.checked_value(
                    "CoastalFishing_AutoClaimFootprintsTime", time_def, {"time": bad_time}
                )


@pytest.mark.parametrize("raw, expected", [
    (None, 60),
    ("", 60),
    (60, 60),
    (30, 30),
    (60.0, 60),
    (30.0, 30),
    ("60", 60),
    ("30", 30),
    ("60m", 60),
    ("30m", 30),
    ("hourly", 60),
    ("half_hourly", 30),
    (" HALF_HOURLY ", 30),
    (45, 60),
    (15, 60),
    ("invalid", 60),
    (True, 60),
    (False, 60),
])
def test_normalize_footprints_periodic_interval(raw, expected):
    from obsyc.agent.claim_assist import normalize_footprints_periodic_interval

    assert normalize_footprints_periodic_interval(raw) == expected


@pytest.mark.parametrize("started, interval, expected_next", [
    # 20:17 startup: aligns forward to 21:00 (60m) or 20:30 (30m), never past 20:00.
    ((2026, 12, 20, 20, 17, 0), 60, (2026, 12, 20, 21, 0, 0)),
    ((2026, 12, 20, 20, 17, 0), 30, (2026, 12, 20, 20, 30, 0)),
    # Exact boundary second :00 matches current boundary; :01 advances to next boundary.
    ((2026, 12, 20, 21, 0, 0), 60, (2026, 12, 20, 21, 0, 0)),
    ((2026, 12, 20, 21, 0, 1), 60, (2026, 12, 20, 22, 0, 0)),
    ((2026, 12, 20, 20, 30, 0), 30, (2026, 12, 20, 20, 30, 0)),
    ((2026, 12, 20, 20, 30, 1), 30, (2026, 12, 20, 21, 0, 0)),
    # Midnight rollover inside the same game day.
    ((2026, 12, 20, 23, 45, 0), 60, (2026, 12, 21, 0, 0, 0)),
    ((2026, 12, 20, 23, 45, 0), 30, (2026, 12, 21, 0, 0, 0)),
    # 05:35 startup hits the 05:50 pre-reset final catch-up slot in both 60m and 30m modes.
    ((2026, 12, 21, 5, 35, 0), 60, (2026, 12, 21, 5, 50, 0)),
    ((2026, 12, 21, 5, 35, 0), 30, (2026, 12, 21, 5, 50, 0)),
    ((2026, 12, 21, 5, 50, 0), 60, (2026, 12, 21, 5, 50, 0)),
    ((2026, 12, 21, 5, 50, 1), 30, (2026, 12, 21, 6, 0, 0)),
    ((2026, 12, 21, 6, 0, 0), 60, (2026, 12, 21, 6, 0, 0)),
])
def test_periodic_footprints_first_due_alignment(started, interval, expected_next):
    from datetime import datetime
    from obsyc.agent.claim_assist import periodic_next_slot_after
    from obsyc.agent.daily.clock import SERVER_TIMEZONE

    cur = datetime(*started, tzinfo=SERVER_TIMEZONE)
    expected = datetime(*expected_next, tzinfo=SERVER_TIMEZONE)
    assert periodic_next_slot_after(cur, interval, inclusive=True) == expected


class TestHudFootprintsPeriodicClaim(_HudFootprintsCase):
    def test_periodic_mode_params_and_backward_compatibility(self) -> None:
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            FOOTPRINTS_CLAIM_MODE_REALTIME,
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            HudFootprintsClaimState,
            normalize_footprints_claim_mode,
        )

        self.assertEqual(normalize_footprints_claim_mode("periodic"), FOOTPRINTS_CLAIM_MODE_PERIODIC)
        self.assertEqual(normalize_footprints_claim_mode(" PERIODIC "), FOOTPRINTS_CLAIM_MODE_PERIODIC)
        self.assertEqual(normalize_footprints_claim_mode("scheduled"), FOOTPRINTS_CLAIM_MODE_SCHEDULED)
        self.assertEqual(normalize_footprints_claim_mode(None), FOOTPRINTS_CLAIM_MODE_REALTIME)

        default_periodic = HudFootprintsClaimState.from_params({"auto_claim_footprints_mode": "periodic"})
        self.assertTrue(default_periodic.is_periodic_mode)
        self.assertFalse(default_periodic.is_scheduled_mode)
        self.assertEqual(default_periodic.normalized_periodic_interval_minutes, 60)

        half_hour_state = HudFootprintsClaimState.from_params(
            {
                "auto_claim_footprints_mode": "periodic",
                "auto_claim_footprints_interval_minutes": 30,
            }
        )
        self.assertTrue(half_hour_state.is_periodic_mode)
        self.assertEqual(half_hour_state.normalized_periodic_interval_minutes, 30)

        legacy = HudFootprintsClaimState.from_params({"auto_claim_footprints": True})
        self.assertEqual(legacy.mode, FOOTPRINTS_CLAIM_MODE_REALTIME)
        self.assertFalse(legacy.is_periodic_mode)
        self.assertFalse(legacy.is_scheduled_mode)

    def test_periodic_2017_startup_alignment_and_missed_multi_slot_coalescing(self) -> None:
        from datetime import datetime, timezone
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            HudFootprintsClaimState,
            is_scheduled_footprints_claim_due,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Hourly (60m): start at 20:17 -> 20:00 must NOT trigger; first due is 21:00.
            rt_60 = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            cur_60 = datetime(2026, 12, 20, 20, 17, 0, tzinfo=SERVER_TIMEZONE)
            state_60 = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=60)
            timing_60 = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_60,
                account_key="CN:1001",
                state_root=root,
            )

            self.assertFalse(is_scheduled_footprints_claim_due(state_60, **timing_60))
            res_start = maybe_claim_hud_footprints(rt_60, hud_badged, self.vision, state_60, **timing_60)
            self.assertFalse(res_start.triggered)
            self.assertEqual(res_start.reason, "not_due")
            self.assertEqual(rt_60.keys, [])

            cur_60 = datetime(2026, 12, 20, 20, 59, 59, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state_60, **timing_60))

            # Miss BOTH 21:00 and 22:00 while busy; first idle window at 22:08 claims ONCE and advances to 22:00.
            cur_60 = datetime(2026, 12, 20, 22, 8, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state_60, **timing_60))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(2, 1)) as claim_mock:
                res_coalesced = maybe_claim_hud_footprints(rt_60, hud_badged, self.vision, state_60, **timing_60)
            self.assertTrue(res_coalesced.triggered)
            self.assertEqual(res_coalesced.reason, "claimed")
            self.assertEqual(res_coalesced.total_claimed, 3)
            self.assertEqual(claim_mock.call_count, 1)

            # Still in 22:00 slot (22:09, 22:59) -> must NOT claim a second time for missed 21:00.
            cur_60 = datetime(2026, 12, 20, 22, 9, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state_60, **timing_60))
            res_again = maybe_claim_hud_footprints(rt_60, hud_badged, self.vision, state_60, **timing_60)
            self.assertFalse(res_again.triggered)
            self.assertEqual(res_again.reason, "already_claimed_slot")

            # Next due boundary is 23:00 (verified with UTC input: 15:00Z == 23:00+08:00).
            cur_60 = datetime(2026, 12, 20, 15, 0, 0, tzinfo=timezone.utc)
            self.assertTrue(is_scheduled_footprints_claim_due(state_60, **timing_60))

            # 2. Half-hourly (30m): start at 20:17 -> first due is 20:30, then 21:00.
            rt_30 = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            cur_30 = datetime(2026, 12, 20, 20, 17, 0, tzinfo=SERVER_TIMEZONE)
            state_30 = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=30)
            timing_30 = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_30,
                account_key="CN:2002",
                state_root=root,
            )

            self.assertFalse(is_scheduled_footprints_claim_due(state_30, **timing_30))
            cur_30 = datetime(2026, 12, 20, 20, 29, 59, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state_30, **timing_30))

            cur_30 = datetime(2026, 12, 20, 20, 30, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state_30, **timing_30))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 0)):
                res_2030 = maybe_claim_hud_footprints(rt_30, hud_badged, self.vision, state_30, **timing_30)
            self.assertTrue(res_2030.triggered)
            self.assertEqual(res_2030.reason, "claimed")

            cur_30 = datetime(2026, 12, 20, 20, 45, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state_30, **timing_30))

            cur_30 = datetime(2026, 12, 20, 21, 0, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state_30, **timing_30))

    def test_periodic_no_badge_skips_opening_and_template_none_degrades_gracefully(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            HudFootprintsClaimState,
            is_periodic_footprints_slot_handled,
            is_scheduled_footprints_claim_due,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            cur_dt = datetime(2026, 12, 20, 20, 17, 0, tzinfo=SERVER_TIMEZONE)
            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=60)
            timing = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_dt,
                account_key="CN:3001",
                state_root=root,
            )

            # Anchor at 20:17, advance to 21:00 with NO gift badge -> does NOT open Footprints, marks slot handled.
            self.assertFalse(is_scheduled_footprints_claim_due(state, **timing))
            cur_dt = datetime(2026, 12, 20, 21, 0, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state, **timing))
            res_no_badge = maybe_claim_hud_footprints(rt, hud_clean, self.vision, state, **timing)
            self.assertFalse(res_no_badge.triggered)
            self.assertEqual(res_no_badge.reason, "no_badge")
            self.assertTrue(res_no_badge.returned_to_hud)
            self.assertEqual(rt.keys, [])
            self.assertEqual(rt.clicks, [])
            self.assertTrue(
                is_periodic_footprints_slot_handled(
                    slot_key="2026-12-20T21:00",
                    day_key="2026-12-20",
                    account_key="CN:3001",
                    root=root,
                )
            )

            # Even if a badge appears mid-period at 21:05, wait until next boundary (22:00).
            cur_dt = datetime(2026, 12, 20, 21, 5, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state, **timing))
            res_mid = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, **timing)
            self.assertFalse(res_mid.triggered)
            self.assertEqual(res_mid.reason, "already_claimed_slot")
            self.assertEqual(rt.keys, [])

            # At 22:00 with gift badge -> opens Footprints, claims, closes cleanly.
            cur_dt = datetime(2026, 12, 20, 22, 0, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state, **timing))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 1)):
                res_2200 = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, **timing)
            self.assertTrue(res_2200.triggered)
            self.assertEqual(res_2200.reason, "claimed")
            self.assertEqual(res_2200.total_claimed, 2)
            self.assertEqual(rt.keys, [ord("L"), 27])

            # Degraded fallback: if vision.badge_template is None (template unavailable), opens directly when due.
            rt_deg = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            cur_dt = datetime(2026, 12, 20, 23, 0, 0, tzinfo=SERVER_TIMEZONE)
            degraded_vision = SimpleNamespace(ready=True, badge_template=None)
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 1)):
                res_deg = maybe_claim_hud_footprints(rt_deg, hud_clean, degraded_vision, state, **timing)  # type: ignore[arg-type]
            self.assertTrue(res_deg.triggered)
            self.assertEqual(res_deg.reason, "claimed")
            self.assertEqual(rt_deg.keys, [ord("L"), 27])

    def test_periodic_persists_per_account_dedups_restart_and_isolates_scheduled(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.account_state import load_account_state, save_account_state
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            FOOTPRINTS_CLAIM_MODE_SCHEDULED,
            FOOTPRINTS_PERIODIC_STATE_KEY,
            FOOTPRINTS_SCHEDULED_STATE_KEY,
            HudFootprintsClaimState,
            is_scheduled_footprints_claim_due,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import MAX_RETAINED_DAYS, SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        rt = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
        cur_dt = datetime(2026, 12, 20, 21, 0, 0, tzinfo=SERVER_TIMEZONE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale_days = {f"2026-11-{d:02d}": {"status": "done", "last_slot_key": f"2026-11-{d:02d}T21:00"} for d in range(1, 17)}
            save_account_state(
                {
                    "current_uid": "CN:1001",
                    "accounts": {
                        "CN:1001": {
                            FOOTPRINTS_SCHEDULED_STATE_KEY: {"2026-12-20": {"status": "done"}},
                            FOOTPRINTS_PERIODIC_STATE_KEY: stale_days,
                        }
                    },
                },
                root,
            )

            # Exact boundary 21:00:00 triggers for CN:1001 despite scheduled key already present.
            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=60)
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 0)):
                res = maybe_claim_hud_footprints(
                    rt, hud_badged, self.vision, state,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    account_key="CN:1001",
                    state_root=root,
                )
            self.assertTrue(res.triggered)
            self.assertEqual(res.reason, "claimed")

            # Restarted task on the same account & same 21:00 slot -> deduplicated via account_state.json.
            restarted = HudFootprintsClaimState(
                mode=FOOTPRINTS_CLAIM_MODE_PERIODIC,
                periodic_interval_minutes=60,
                periodic_started_at=datetime(2026, 12, 20, 20, 17, 0, tzinfo=SERVER_TIMEZONE),
            )
            cur_dt = datetime(2026, 12, 20, 21, 5, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(
                is_scheduled_footprints_claim_due(
                    restarted,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    account_key="CN:1001",
                    state_root=root,
                )
            )
            res_dup = maybe_claim_hud_footprints(
                rt, hud_badged, self.vision, restarted,
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_dt,
                account_key="CN:1001",
                state_root=root,
            )
            self.assertFalse(res_dup.triggered)
            self.assertEqual(res_dup.reason, "already_claimed_slot")

            # Different account (CN:2002) at same 21:00 slot is isolated and claims normally.
            acct_b = HudFootprintsClaimState(
                mode=FOOTPRINTS_CLAIM_MODE_PERIODIC,
                periodic_interval_minutes=60,
                periodic_started_at=datetime(2026, 12, 20, 20, 17, 0, tzinfo=SERVER_TIMEZONE),
            )
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 1)):
                res_b = maybe_claim_hud_footprints(
                    rt, hud_badged, self.vision, acct_b,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    account_key="CN:2002",
                    state_root=root,
                )
            self.assertTrue(res_b.triggered)
            self.assertEqual(res_b.reason, "claimed")

            # Scheduled state stays intact and periodic records prune to MAX_RETAINED_DAYS.
            saved = load_account_state(root)
            bucket = saved["accounts"]["CN:1001"]
            self.assertEqual(bucket[FOOTPRINTS_SCHEDULED_STATE_KEY], {"2026-12-20": {"status": "done"}})
            periodic_records = bucket[FOOTPRINTS_PERIODIC_STATE_KEY]
            self.assertEqual(len(periodic_records), MAX_RETAINED_DAYS)
            self.assertEqual(periodic_records["2026-12-20"]["last_slot_key"], "2026-12-20T21:00")
            self.assertNotIn("2026-11-01", periodic_records)

            # Scheduled mode still respects its own persisted record without interference.
            sched_state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_SCHEDULED, scheduled_time="20:00")
            self.assertFalse(
                is_scheduled_footprints_claim_due(
                    sched_state,
                    now_fn=lambda: 100.0,
                    server_now_fn=lambda: cur_dt,
                    account_key="CN:1001",
                    state_root=root,
                )
            )

    def test_periodic_0550_pre_reset_catchup_and_0600_new_game_day(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            HudFootprintsClaimState,
            is_scheduled_footprints_claim_due,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Half-hourly session active since 05:10 -> claims 05:30, then STILL triggers 05:50 catch-up,
            #    then rolls cleanly into the new game day at 06:00.
            rt = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            cur_dt = datetime(2026, 12, 21, 5, 10, 0, tzinfo=SERVER_TIMEZONE)
            state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=30)
            timing = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_dt,
                account_key="CN:4001",
                state_root=root,
            )

            self.assertFalse(is_scheduled_footprints_claim_due(state, **timing))

            cur_dt = datetime(2026, 12, 21, 5, 30, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state, **timing))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 0)):
                res_0530 = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, **timing)
            self.assertTrue(res_0530.triggered)
            self.assertEqual(res_0530.reason, "claimed")

            cur_dt = datetime(2026, 12, 21, 5, 49, 59, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state, **timing))

            # At 05:50, pre-reset final catch-up triggers even though 05:30 already ran!
            cur_dt = datetime(2026, 12, 21, 5, 50, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state, **timing))
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(0, 2)):
                res_0550 = maybe_claim_hud_footprints(rt, hud_badged, self.vision, state, **timing)
            self.assertTrue(res_0550.triggered)
            self.assertEqual(res_0550.reason, "claimed")
            self.assertEqual(res_0550.claimed_daily, 2)

            # 05:55 -> already done for 05:50.
            cur_dt = datetime(2026, 12, 21, 5, 55, 0, tzinfo=SERVER_TIMEZONE)
            self.assertFalse(is_scheduled_footprints_claim_due(state, **timing))

            # 06:00 -> daily reset advances game day; 06:00 slot becomes due cleanly.
            cur_dt = datetime(2026, 12, 21, 6, 0, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(state, **timing))
            res_0600 = maybe_claim_hud_footprints(rt, hud_clean, self.vision, state, **timing)
            self.assertFalse(res_0600.triggered)
            self.assertEqual(res_0600.reason, "no_badge")

            # 2. Task started at 05:35 -> first due boundary is 05:50 (not 06:00).
            cur_0535 = datetime(2026, 12, 21, 5, 35, 0, tzinfo=SERVER_TIMEZONE)
            late_state = HudFootprintsClaimState(mode=FOOTPRINTS_CLAIM_MODE_PERIODIC, periodic_interval_minutes=60)
            late_timing = dict(
                now_fn=lambda: 100.0,
                server_now_fn=lambda: cur_0535,
                account_key="CN:4002",
                state_root=root,
            )
            self.assertFalse(is_scheduled_footprints_claim_due(late_state, **late_timing))
            cur_0535 = datetime(2026, 12, 21, 5, 50, 0, tzinfo=SERVER_TIMEZONE)
            self.assertTrue(is_scheduled_footprints_claim_due(late_state, **late_timing))

    def test_periodic_failures_retry_with_cooldown_and_reset_on_next_slot(self) -> None:
        from datetime import datetime
        import tempfile
        from obsyc.agent.claim_assist import (
            FOOTPRINTS_CLAIM_MODE_PERIODIC,
            HudFootprintsClaimState,
            is_periodic_footprints_slot_handled,
            maybe_claim_hud_footprints,
        )
        from obsyc.agent.daily.clock import SERVER_TIMEZONE

        if not self.vision.ready:
            self.skipTest("gift_badge.png template missing")

        hud_badged = self._frame_with_hud_badge(1108, 17)
        hud_clean = np.full((720, 1280, 3), (95, 75, 45), dtype=np.uint8)
        fp_screen = np.full((720, 1280, 3), (230, 235, 240), dtype=np.uint8)
        cur_dt = [datetime(2026, 12, 20, 21, 0, 0, tzinfo=SERVER_TIMEZONE)]
        mono = [100.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt_fail = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen, can_open=False)
            state = HudFootprintsClaimState(
                mode=FOOTPRINTS_CLAIM_MODE_PERIODIC,
                periodic_interval_minutes=60,
                scheduled_max_retries=2,
                scheduled_retry_cooldown_s=60.0,
            )
            for now, triggered, reason in (
                (100.0, True, "open_failed"),
                (120.0, False, "retry_cooldown"),
                (170.0, True, "open_failed"),
                (300.0, False, "retry_exhausted"),
            ):
                with self.subTest(now=now, reason=reason):
                    mono[0] = now
                    res = maybe_claim_hud_footprints(
                        rt_fail, hud_badged, self.vision, state,
                        now_fn=lambda: mono[0],
                        server_now_fn=lambda: cur_dt[0],
                        account_key="CN:5001",
                        state_root=root,
                    )
                    self.assertEqual(res.triggered, triggered)
                    self.assertEqual(res.reason, reason)
                    self.assertFalse(
                        is_periodic_footprints_slot_handled(
                            slot_key="2026-12-20T21:00",
                            day_key="2026-12-20",
                            account_key="CN:5001",
                            root=root,
                        )
                    )

            # Next periodic boundary (22:00) resets retry counter and succeeds cleanly.
            cur_dt[0] = datetime(2026, 12, 20, 22, 0, 0, tzinfo=SERVER_TIMEZONE)
            mono[0] = 310.0
            rt_ok = self._make_stub_runtime(hud_clean=hud_clean, fp_screen=fp_screen)
            with patch("obsyc.agent.claim_assist.claim_footprints_current_page", return_value=(1, 1)):
                res_next = maybe_claim_hud_footprints(
                    rt_ok, hud_badged, self.vision, state,
                    now_fn=lambda: mono[0],
                    server_now_fn=lambda: cur_dt[0],
                    account_key="CN:5001",
                    state_root=root,
                )
            self.assertTrue(res_next.triggered)
            self.assertEqual(res_next.reason, "claimed")
            self.assertTrue(
                is_periodic_footprints_slot_handled(
                    slot_key="2026-12-20T22:00",
                    day_key="2026-12-20",
                    account_key="CN:5001",
                    root=root,
                )
            )

    def test_periodic_claim_options_schema_pipeline_mcp_and_i18n_parity(self) -> None:
        from obsyc import mcp as mcp_server

        cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        locales = {
            code: json.loads((ROOT / "resource" / "i18n" / f"{code}.json").read_text(encoding="utf-8"))
            for code in ("zh_cn", "zh_tw", "en_us", "ja_jp", "ko_kr", "vi_vn")
        }
        opts = cfg["option"]

        for prefix, entry in (
            ("CoastalFishing", "Obsyc_CoastalFishing"),
            ("InlandLakeFishing", "Obsyc_InlandLakeFishing"),
        ):
            self.assertEqual(
                pipeline[entry]["custom_action_param"]["auto_claim_footprints_interval_minutes"],
                60,
            )
            mode_opt = opts[f"{prefix}_AutoClaimFootprintsMode"]
            self.assertEqual(mode_opt["default_case"], "realtime")
            periodic_case = next(c for c in mode_opt["cases"] if c["name"] == "periodic")
            self.assertEqual(periodic_case["option"], [f"{prefix}_AutoClaimFootprintsInterval"])
            self.assertEqual(
                periodic_case["pipeline_override"][entry]["custom_action_param"],
                {"auto_claim_footprints_mode": "periodic"},
            )

            interval_opt = opts[f"{prefix}_AutoClaimFootprintsInterval"]
            self.assertEqual(interval_opt["type"], "select")
            self.assertEqual(interval_opt["default_case"], "hourly")
            cases = {c["name"]: c for c in interval_opt["cases"]}
            self.assertEqual(
                cases["hourly"]["pipeline_override"][entry]["custom_action_param"],
                {"auto_claim_footprints_interval_minutes": 60},
            )
            self.assertEqual(
                cases["half_hourly"]["pipeline_override"][entry]["custom_action_param"],
                {"auto_claim_footprints_interval_minutes": 30},
            )

            for raw_key in (
                periodic_case["label"],
                interval_opt["label"],
                interval_opt["description"],
                *(c["label"] for c in interval_opt["cases"]),
            ):
                self.assertTrue(raw_key.startswith("$"))
                i18n_key = raw_key[1:]
                for code, table in locales.items():
                    self.assertTrue(table.get(i18n_key), f"Missing {code} i18n key: {i18n_key}")

        interface = mcp_server.load_interface()
        for prefix in ("CoastalFishing", "InlandLakeFishing"):
            mode_def = interface["options"][f"{prefix}_AutoClaimFootprintsMode"]
            interval_def = interface["options"][f"{prefix}_AutoClaimFootprintsInterval"]
            self.assertEqual(
                mcp_server.checked_value(f"{prefix}_AutoClaimFootprintsMode", mode_def, "periodic"),
                {"type": "select", "caseName": "periodic"},
            )
            self.assertEqual(
                mcp_server.checked_value(f"{prefix}_AutoClaimFootprintsInterval", interval_def, "hourly"),
                {"type": "select", "caseName": "hourly"},
            )
            self.assertEqual(
                mcp_server.checked_value(f"{prefix}_AutoClaimFootprintsInterval", interval_def, "half_hourly"),
                {"type": "select", "caseName": "half_hourly"},
            )
            with self.assertRaises(mcp_server.ToolError):
                mcp_server.checked_value(f"{prefix}_AutoClaimFootprintsInterval", interval_def, "15m")


if __name__ == "__main__":
    unittest.main()
