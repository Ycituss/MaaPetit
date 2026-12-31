"""Offline unit tests for resident cooking assist vision (`agent/cooking/vision`)."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from obsyc.agent.cooking.after_start import CookingSkipController
from obsyc.agent.cooking.vision import CookingVision, normalize_cook_max_quality
from obsyc.agent.cooking.vision.slots import (
    SLOT_SWATCH_BLUE_BGR,
    SLOT_SWATCH_GOLD_BGR,
    SLOT_SWATCH_NORMAL_BGR,
    SLOT_SWATCH_PURPLE_BGR,
)

ROOT = Path(__file__).resolve().parents[1]


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


def _draw_slot(canvas: np.ndarray, cx: int, cy: int, bg_bgr: tuple[int, int, int]) -> None:
    """Draw a synthetic right-column circular ingredient slot with cream rim and colored interior."""
    cv2.circle(canvas, (cx, cy), 36, (230, 244, 246), -1)
    cv2.circle(canvas, (cx, cy), 31, bg_bgr, -1)
    # Paint an arbitrary colorful icon in the center + top-right swap + bottom-right count badge.
    cv2.circle(canvas, (cx, cy), 17, (190, 110, 40), -1)
    cv2.circle(canvas, (cx + 22, cy - 22), 10, (55, 58, 60), -1)
    cv2.rectangle(canvas, (cx + 4, cy + 16), (cx + 36, cy + 34), (242, 244, 238), -1)


def _draw_hq_modal(canvas: np.ndarray, title_bgr: np.ndarray, cancel_bgr: np.ndarray) -> None:
    """Draw a synthetic high-quality ingredient confirmation modal."""
    canvas[:] = (40, 42, 44)
    cv2.rectangle(canvas, (224, 128), (1058, 194), (61, 65, 67), -1)
    cv2.rectangle(canvas, (224, 194), (1058, 624), (212, 234, 236), -1)
    cv2.rectangle(canvas, (424, 563), (634, 613), (42, 46, 53), -1)
    cv2.rectangle(canvas, (648, 563), (858, 613), (42, 46, 53), -1)
    th, tw = title_bgr.shape[:2]
    canvas[132 : 132 + th, 456 : 456 + tw] = title_bgr
    ch, cw = cancel_bgr.shape[:2]
    canvas[568 : 568 + ch, 430 : 430 + cw] = cancel_bgr


def _draw_quantity_bar(
    canvas: np.ndarray,
    *,
    plus_enabled: bool,
    btn_left: int = 1052,
    btn_cy: int = 668,
    radius_y: int = 17,
    knob_offset: int | None = None,
    draw_fill_bar: bool = False,
    fill_bar_half_h: int = 9,
    draw_floating_bubble: bool = False,
) -> tuple[int, int]:
    """Draw a synthetic cooking quantity slider capsule with active or dimmed `+` button."""
    cx = btn_left - 66
    cy = btn_cy + 1
    # Dark capsule background behind slider + buttons
    cv2.rectangle(canvas, (cx - 255, cy - 22), (cx + 28, cy + 22), (48, 52, 56), -1)
    if knob_offset is not None:
        track_left = cx - 190
        track_right = cx - 37
        knob_cx = cx - knob_offset
        # Dark slider groove (~19 px in 16:10, up to ~21 px in 16:9)
        cv2.rectangle(canvas, (track_left, cy - fill_bar_half_h), (track_right, cy + fill_bar_half_h), (28, 34, 33), -1)
        if draw_fill_bar and knob_cx > track_left:
            cv2.rectangle(canvas, (track_left, cy - fill_bar_half_h), (knob_cx, cy + fill_bar_half_h), (87, 205, 251), -1)
        if draw_floating_bubble:
            # Floating quantity badge (~30 px above knob center)
            cv2.rectangle(canvas, (knob_cx - 22, cy - 38), (knob_cx + 22, cy - 21), (87, 205, 251), -1)
            cv2.rectangle(canvas, (knob_cx - 2, cy - 35), (knob_cx + 2, cy - 24), (45, 55, 65), -1)
        # Orange circular slider knob (outer golden ring + inner amber core)
        cv2.ellipse(canvas, (knob_cx, cy), (17, radius_y), 0, 0, 360, (87, 205, 251), -1)
        cv2.ellipse(canvas, (knob_cx, cy), (7, max(4, radius_y - 10)), 0, 0, 360, (52, 160, 211), -1)
    if plus_enabled:
        cv2.ellipse(canvas, (cx, cy), (17, radius_y), 0, 0, 360, (238, 246, 248), -1)
        cross_color = (72, 78, 86)
    else:
        cv2.ellipse(canvas, (cx, cy), (17, radius_y), 0, 0, 360, (54, 60, 66), -1)
        cross_color = (88, 94, 98)
    cv2.rectangle(canvas, (cx - 6, cy - 2), (cx + 6, cy + 2), cross_color, -1)
    cv2.rectangle(canvas, (cx - 2, cy - 6), (cx + 2, cy + 6), cross_color, -1)
    return (cx, cy)


class TestCookingVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CookingVision()
        cls.tpl_dir = ROOT / "resource" / "image" / "cooking"
        def template(name: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
            path = cls.tpl_dir / f"cook_{name}.png"
            return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)

        cls.esc_rgba = template("skip_esc", cv2.IMREAD_UNCHANGED)
        cls.ico_rgba = template("skip_icon", cv2.IMREAD_UNCHANGED)
        cls.title_bgr = template("reward_title")
        cls.cont_bgr = template("reward_continue")
        cls.start_btn_bgr = template("start_btn")
        cls.start_btn_hq_bgr = template("start_btn_hq")
        cls.insufficient_btn_bgr = template("insufficient_btn")
        cls.explore_btn_bgr = template("explore_btn")
        cls.hq_title_bgr = template("hq_title")
        cls.hq_cancel_bgr = template("hq_cancel")
        cls.english_start = template("start_btn_en")
        cls.english_title = template("reward_title_en")
        cls.english_prompt = template("reward_continue_en")
        cls.english_explore = template("explore_btn_en")

    def test_disabled_fork_with_localized_label_and_bright_lookalike(self) -> None:
        frame = self._make_main_screen([], button_variant="insufficient")
        frame[647:689, 1082:1232] = (60, 75, 92)
        cv2.putText(frame, "Not Enough", (1090, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 210, 220), 2)
        button = self.vision.detect_cook_button(frame)
        assert button is not None
        self.assertEqual(button.kind, "insufficient")
        self.assertFalse(button.enabled)
        frame[647:689, 1052:1082] = cv2.add(frame[647:689, 1052:1082], (70, 70, 70, 0))
        self.assertIsNone(self.vision.detect_cook_button(frame))

    def test_ultrawide_english_reward_with_obscured_title(self) -> None:
        from obsyc.agent.game_view import panel_x
        from obsyc.agent.vision import anisotropic_scale

        scale = 0.75
        vision = CookingVision(horizontal_scale_fn=lambda: scale)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for template, x, y in ((self.english_title, 539, 158), (self.english_prompt, 564, 649)):
            scaled = anisotropic_scale(template, scale_x=scale)
            left = panel_x(x, scale)
            frame[y : y + scaled.shape[0], left : left + scaled.shape[1]] = scaled
        cv2.circle(frame, (640, 173), 15, (255, 255, 255), -1)
        self.assertIsNotNone(vision.detect_reward_title(frame))
        hit = vision.detect_reward(frame)
        assert hit is not None
        self.assertEqual(hit.click_point, (640, 659))

    def test_english_title_does_not_pair_with_chinese_prompt(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[158:188, 539:744] = self.english_title
        frame[649:670, 590:692] = self.cont_bgr
        self.assertIsNotNone(self.vision.detect_reward_title(frame))
        self.assertIsNone(self.vision.detect_reward(frame))

    def test_discover_recipe_arms_skip_without_enabling_cook(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[655:681, 1082:1226] = self.english_explore
        self.assertIsNone(self.vision.detect_cook_button(frame))
        self.assertEqual(CookingSkipController(self.vision).step(frame, 1.0).kind, "cook_menu")

    def test_templates_loaded_and_ready(self) -> None:
        self.assertTrue(self.vision.skip_ready)
        self.assertTrue(self.vision.reward_ready)
        self.assertTrue(self.vision.ready)
        self.assertTrue(self.vision.auto_cook_ready)

    def test_skip_detection_across_backgrounds(self) -> None:
        for bg_bgr in ((250, 250, 250), (15, 20, 28), (50, 110, 230), (45, 130, 65)):
            frame = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
            _paste_rgba(frame, self.esc_rgba, 1127, 31)
            _paste_rgba(frame, self.ico_rgba, 1229, 30)
            hit = self.vision.detect_skip(frame)
            self.assertIsNotNone(hit, f"expected skip hit over bg={bg_bgr}")
            assert hit is not None
            self.assertEqual(hit.kind, "skip")
            self.assertTrue(1165 <= hit.click_point[0] <= 1235)
            self.assertTrue(28 <= hit.click_point[1] <= 55)

    def test_skip_rejects_misaligned_or_single_element(self) -> None:
        # Esc badge alone without ⏭ icon must not trigger.
        frame = np.full((720, 1280, 3), (180, 130, 90), dtype=np.uint8)
        _paste_rgba(frame, self.esc_rgba, 1127, 31)
        self.assertIsNone(self.vision.detect_skip(frame))

        # Misaligned vertical offset must not trigger.
        _paste_rgba(frame, self.ico_rgba, 1229, 50)
        self.assertIsNone(self.vision.detect_skip(frame))

    def test_reward_detection_with_sparkle_and_faded_prompt(self) -> None:
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        # Simulate dimmed breathing opacity (~40%) on `点击屏幕继续`.
        bg_patch = frame[649 : 649 + ch, 590 : 590 + cw].astype(np.float32)
        faded = np.clip(bg_patch * 0.60 + self.cont_bgr.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
        frame[649 : 649 + ch, 590 : 590 + cw] = faded
        # Simulate a bright golden sparkle overlapping the middle character ('物').
        cv2.circle(frame, (654, 173), 9, (220, 250, 255), -1)

        hit = self.vision.detect_reward(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "reward")
        self.assertTrue(625 <= hit.click_point[0] <= 660)
        self.assertTrue(648 <= hit.click_point[1] <= 672)

    def test_reward_rejects_monochrome_title_or_missing_continue(self) -> None:
        # Title without `点击屏幕继续` must not trigger.
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        self.assertIsNone(self.vision.detect_reward(frame))

        # Grayscale (non-gold) title + continue must not trigger.
        gray_title = cv2.cvtColor(cv2.cvtColor(self.title_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        frame[158 : 158 + th, 615 : 615 + tw] = gray_title
        frame[649 : 649 + ch, 590 : 590 + cw] = self.cont_bgr
        self.assertIsNone(self.vision.detect_reward(frame))

    def test_blank_and_invalid_frames_safe(self) -> None:
        for invalid in (
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.uint8),
            np.full((720, 1280, 3), 255, dtype=np.uint8),
        ):
            self.assertIsNone(self.vision.detect_skip(invalid))
            self.assertIsNone(self.vision.detect_reward(invalid))

    def test_assist_cooking_option_and_pipeline_wired(self) -> None:
        tasks = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8-sig"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8-sig"))
        self.assertIn("AssistCooking", tasks["option"])
        self.assertIn("Obsyc_Assist_Cooking", pipeline)
        self.assertEqual(tasks["option"]["AssistCooking"]["default_case"], "No")

    def _make_main_screen(
        self,
        slot_colors: list[tuple[int, int, int]],
        *,
        enabled: bool = True,
        y_positions: list[int] | None = None,
        button_variant: str = "normal",
    ) -> np.ndarray:
        frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        if button_variant == "hq":
            btn = self.start_btn_hq_bgr.copy()
        elif button_variant == "insufficient":
            btn = self.insufficient_btn_bgr.copy()
        else:
            btn = self.start_btn_bgr.copy()
        if not enabled and button_variant != "insufficient":
            gray = cv2.cvtColor(btn, cv2.COLOR_BGR2GRAY)
            btn = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bh, bw = btn.shape[:2]
        frame[647 : 647 + bh, 1052 : 1052 + bw] = btn
        ys = y_positions if y_positions is not None else [322 + 93 * i for i in range(len(slot_colors))]
        for cy, color in zip(ys, slot_colors, strict=True):
            _draw_slot(frame, 1206, cy, color)
        return frame

    def _make_skip_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (60, 80, 100), dtype=np.uint8)
        _paste_rgba(frame, self.esc_rgba, 1127, 31)
        _paste_rgba(frame, self.ico_rgba, 1229, 30)
        return frame

    def _make_reward_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        frame[649 : 649 + ch, 590 : 590 + cw] = self.cont_bgr
        return frame

    def test_cook_start_button_active_vs_disabled(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        active = self._make_main_screen([normal_bgr, normal_bgr], enabled=True)
        hit = self.vision.detect_cook_button(active)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit.enabled)
        self.assertTrue(1100 <= hit.click_point[0] <= 1185)
        self.assertTrue(650 <= hit.click_point[1] <= 685)

        disabled = self._make_main_screen([normal_bgr, normal_bgr], enabled=False)
        hit_dis = self.vision.detect_cook_button(disabled)
        self.assertIsNotNone(hit_dis)
        assert hit_dis is not None
        self.assertFalse(hit_dis.enabled)

        # HQ-tinted pale-yellow + orange-text `开始烹饪` button (shown when purple/gold slots are loaded).
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        hq_active = self._make_main_screen([purple_bgr, purple_bgr], enabled=True, button_variant="hq")
        hit_hq = self.vision.detect_cook_button(hq_active)
        self.assertIsNotNone(hit_hq)
        assert hit_hq is not None
        self.assertTrue(hit_hq.enabled)
        self.assertGreaterEqual(hit_hq.score, 0.95)

        # Dark-grey `食材不足` button must be recognized as disabled (never clickable).
        ins_frame = self._make_main_screen([], enabled=False, button_variant="insufficient")
        hit_ins = self.vision.detect_cook_button(ins_frame)
        self.assertIsNotNone(hit_ins)
        assert hit_ins is not None
        self.assertFalse(hit_ins.enabled)
        self.assertGreaterEqual(hit_ins.score, 0.95)

    def test_slot_rarity_inspection_fail_closed_for_2_and_3_slots(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        blue_bgr = tuple(int(c) for c in SLOT_SWATCH_BLUE_BGR)
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        gold_bgr = tuple(int(c) for c in SLOT_SWATCH_GOLD_BGR)

        rep_2n = self.vision.inspect_slots(self._make_main_screen([normal_bgr, normal_bgr]))
        self.assertTrue(rep_2n.allowed)
        self.assertEqual([s.rarity for s in rep_2n.slots], ["normal", "normal"])

        rep_2b = self.vision.inspect_slots(self._make_main_screen([blue_bgr, blue_bgr]))
        self.assertTrue(rep_2b.allowed)
        self.assertEqual([s.rarity for s in rep_2b.slots], ["blue", "blue"])

        rep_nb = self.vision.inspect_slots(self._make_main_screen([normal_bgr, blue_bgr]))
        self.assertTrue(rep_nb.allowed)
        self.assertEqual([s.rarity for s in rep_nb.slots], ["normal", "blue"])

        rep_3n = self.vision.inspect_slots(
            self._make_main_screen([normal_bgr, blue_bgr, normal_bgr], y_positions=[276, 369, 462])
        )
        self.assertTrue(rep_3n.allowed)
        self.assertEqual([s.rarity for s in rep_3n.slots], ["normal", "blue", "normal"])

        rep_np = self.vision.inspect_slots(self._make_main_screen([normal_bgr, purple_bgr]))
        self.assertFalse(rep_np.allowed)
        self.assertEqual(rep_np.blocked_reason, "purple_slot")
        self.assertEqual([s.rarity for s in rep_np.slots], ["normal", "purple"])

        rep_bp = self.vision.inspect_slots(self._make_main_screen([blue_bgr, purple_bgr]))
        self.assertFalse(rep_bp.allowed)
        self.assertEqual(rep_bp.blocked_reason, "purple_slot")
        self.assertEqual([s.rarity for s in rep_bp.slots], ["blue", "purple"])

        rep_ng = self.vision.inspect_slots(self._make_main_screen([gold_bgr, blue_bgr]))
        self.assertFalse(rep_ng.allowed)
        self.assertEqual(rep_ng.blocked_reason, "gold_slot")

        rep_unk = self.vision.inspect_slots(self._make_main_screen([normal_bgr, (80, 180, 80)]))
        self.assertFalse(rep_unk.allowed)
        self.assertEqual(rep_unk.blocked_reason, "unknown_slot")

        rep_none = self.vision.inspect_slots(self._make_main_screen([]))
        self.assertFalse(rep_none.allowed)
        self.assertEqual(rep_none.blocked_reason, "no_slots")

        # Purple-and-below allows normal/blue/purple, blocks gold/unknown/no_slots.
        rep_p_ok = self.vision.inspect_slots(
            self._make_main_screen([blue_bgr, purple_bgr]),
            max_quality="purple",
        )
        self.assertTrue(rep_p_ok.allowed)
        self.assertEqual(rep_p_ok.blocked_reason, "")
        self.assertEqual(rep_p_ok.max_quality, "purple")

        rep_p_gold = self.vision.inspect_slots(
            self._make_main_screen([purple_bgr, gold_bgr]),
            max_quality="purple",
        )
        self.assertFalse(rep_p_gold.allowed)
        self.assertEqual(rep_p_gold.blocked_reason, "gold_slot")

        rep_p_unk = self.vision.inspect_slots(
            self._make_main_screen([purple_bgr, (80, 180, 80)]),
            max_quality="purple",
        )
        self.assertFalse(rep_p_unk.allowed)
        self.assertEqual(rep_p_unk.blocked_reason, "unknown_slot")

        # Gold-and-below allows all known rarities, still fails closed on unknown/no_slots.
        rep_g_ok = self.vision.inspect_slots(
            self._make_main_screen([normal_bgr, purple_bgr, gold_bgr], y_positions=[276, 369, 462]),
            max_quality="gold",
        )
        self.assertTrue(rep_g_ok.allowed)
        self.assertEqual([s.rarity for s in rep_g_ok.slots], ["normal", "purple", "gold"])

        rep_g_unk = self.vision.inspect_slots(
            self._make_main_screen([gold_bgr, (80, 180, 80)]),
            max_quality="gold",
        )
        self.assertFalse(rep_g_unk.allowed)
        self.assertEqual(rep_g_unk.blocked_reason, "unknown_slot")

        # Invalid/unknown quality parameter falls back fail-closed to `blue`.
        self.assertEqual(normalize_cook_max_quality(None), "blue")
        self.assertEqual(normalize_cook_max_quality("mythic"), "blue")
        rep_invalid = self.vision.inspect_slots(
            self._make_main_screen([normal_bgr, purple_bgr]),
            max_quality="invalid",
        )
        self.assertFalse(rep_invalid.allowed)
        self.assertEqual(rep_invalid.blocked_reason, "purple_slot")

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

    def test_high_quality_warning_modal_detection(self) -> None:
        modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        _draw_hq_modal(modal, self.hq_title_bgr, self.hq_cancel_bgr)
        hit = self.vision.detect_high_quality_warning(modal)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit.structural_match)
        self.assertGreaterEqual(hit.title_score, 0.95)
        self.assertGreaterEqual(hit.cancel_score, 0.95)
        self.assertTrue(510 <= hit.cancel_point[0] <= 550)
        self.assertTrue(570 <= hit.cancel_point[1] <= 605)
        self.assertTrue(730 <= hit.confirm_point[0] <= 775)
        self.assertTrue(570 <= hit.confirm_point[1] <= 605)

        # 21:9: the modal stays inside the centred 16:9 band, so both buttons and the
        # inferred confirm offset must follow the same horizontal squeeze.
        from obsyc.agent.game_view import panel_x
        from obsyc.agent.vision import anisotropic_scale

        scale = 0.75
        ultrawide = CookingVision(horizontal_scale_fn=lambda: scale)
        squeezed = np.zeros((720, 1280, 3), dtype=np.uint8)
        squeezed[:] = (40, 42, 44)
        px = lambda x: panel_x(x, scale)  # noqa: E731
        cv2.rectangle(squeezed, (px(224), 128), (px(1058), 194), (61, 65, 67), -1)
        cv2.rectangle(squeezed, (px(224), 194), (px(1058), 624), (212, 234, 236), -1)
        cv2.rectangle(squeezed, (px(424), 563), (px(634), 613), (42, 46, 53), -1)
        cv2.rectangle(squeezed, (px(648), 563), (px(858), 613), (42, 46, 53), -1)
        title = anisotropic_scale(self.hq_title_bgr, scale_x=scale)
        cancel = anisotropic_scale(self.hq_cancel_bgr, scale_x=scale)
        squeezed[132:132 + title.shape[0], px(456):px(456) + title.shape[1]] = title
        squeezed[568:568 + cancel.shape[0], px(430):px(430) + cancel.shape[1]] = cancel
        hit = ultrawide.detect_high_quality_warning(squeezed)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertAlmostEqual(hit.confirm_point[0], panel_x(753, scale), delta=6)
        self.assertLess(hit.confirm_point[0], 760)

        # Normal cooking main screen must never trigger HQ warning even with structural fallback enabled.
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        main_frame = self._make_main_screen([normal_bgr, normal_bgr])
        self.assertIsNone(self.vision.detect_high_quality_warning(main_frame, allow_structural_fallback=True))

    def test_english_warning_and_missing_ingredients(self) -> None:
        def template(name: str) -> np.ndarray:
            path = self.tpl_dir / f"cook_{name}_en.png"
            return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[130:162, 458:822] = template("hq_title")
        frame[568:608, 429:627] = template("hq_cancel")
        warning = self.vision.detect_high_quality_warning(frame)
        self.assertIsNotNone(warning)
        self.assertEqual(warning.cancel_point, (528, 588))
        self.assertEqual(warning.confirm_point, (752, 588))
        frame.fill(0)
        frame[647:689, 1054:1234] = template("insufficient_btn")
        button = self.vision.detect_cook_button(frame)
        self.assertEqual(button.kind, "insufficient")
        self.assertFalse(button.enabled)

    def test_english_result_titles(self) -> None:
        for name, x in (("perfect", 42), ("miracle_feast", 88)):
            with self.subTest(name=name):
                frame = np.zeros((720, 1280, 3), np.uint8)
                path = self.tpl_dir / f"cook_{name}_en.png"
                frame[35:70, x:304] = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(self.vision.detect_result_title(frame), name)

    def _make_feast(self) -> np.ndarray:
        frame = np.zeros((720, 1280, 3), np.uint8)
        path = self.tpl_dir / "cook_miracle_fork.png"
        frame[27:72, 46:72] = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return frame

    def test_miracle_fork_tracks_left_hud_and_ignores_icons_outside_banner(self) -> None:
        frame = self._make_feast()
        self.assertIsNone(self.vision.detect_result_title(np.roll(frame, 500, axis=0)))
        for sx, sy in ((0.75, 1.0), (1.0, 0.9)):
            with self.subTest(sx=sx, sy=sy):
                vision = CookingVision(horizontal_scale_fn=lambda x=sx: x, vertical_scale_fn=lambda y=sy: y)
                squeezed = cv2.resize(frame, None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
                canvas = np.zeros_like(frame)
                h, w = squeezed.shape[:2]
                canvas[:h, :w] = squeezed
                self.assertEqual(vision.detect_result_title(canvas), "miracle_feast")

    def test_auto_cook_task_config_and_pipeline_wired(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8-sig"))
        cooking_cfg = json.loads((ROOT / "tasks" / "Cooking.json").read_text(encoding="utf-8-sig"))
        common = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8-sig"))
        zh_i18n = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8-sig"))
        en_i18n = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8-sig"))

        self.assertIn("tasks/Cooking.json", interface["import"])
        task_map = {t["name"]: t for t in cooking_cfg["task"]}
        self.assertIn("auto_cook", task_map)
        self.assertIn("AutoCook_MaxQuality", cooking_cfg["option"])
        self.assertIn("AutoCook_MaxBatch", cooking_cfg["option"])
        self.assertIn("AutoCook_MaxRounds", cooking_cfg["option"])
        self.assertIn("AutoCook_MaxQuality", task_map["auto_cook"]["option"])
        self.assertIn("AutoCook_MaxBatch", task_map["auto_cook"]["option"])
        self.assertEqual(cooking_cfg["option"]["AutoCook_MaxQuality"]["default_case"], "blue")
        self.assertEqual(cooking_cfg["option"]["AutoCook_MaxBatch"]["default_case"], "Yes")
        quality_cases = [c["name"] for c in cooking_cfg["option"]["AutoCook_MaxQuality"]["cases"]]
        self.assertEqual(quality_cases, ["white", "blue", "purple", "gold"])
        self.assertIn("Obsyc_AutoCook", common)
        self.assertEqual(common["Obsyc_AutoCook"]["custom_action"], "obsyc.next.auto_cook")
        self.assertEqual(common["Obsyc_AutoCook"]["custom_action_param"]["max_quality"], "blue")
        self.assertTrue(common["Obsyc_AutoCook"]["custom_action_param"]["auto_max_batch"])
        self.assertIn("option.AutoCook_MaxBatch.label", zh_i18n)
        self.assertIn("option.AutoCook_MaxBatch.label", en_i18n)
        self.assertEqual(zh_i18n["task.auto_cook.label"], "自动做菜")
        self.assertNotIn("安全", zh_i18n["task.auto_cook.label"])
        self.assertEqual(en_i18n["task.auto_cook.label"], "Auto-Cooking")
        self.assertNotIn("Safe", en_i18n["task.auto_cook.label"])

    def test_custom_cooking_rounds_only_override_the_custom_case(self) -> None:
        options = json.loads((ROOT / "tasks/Cooking.json").read_text(encoding="utf-8"))["option"]
        rounds = options["AutoCook_MaxRounds"]
        self.assertEqual(rounds["default_case"], "unlimited")
        cases = {case["name"]: case for case in rounds["cases"]}
        for name, count in (("unlimited", 0), ("5", 5), ("10", 10), ("20", 20), ("50", 50)):
            self.assertNotIn("AutoCook_CustomRounds", cases[name].get("option", []))
            node = cases[name]["pipeline_override"]["Obsyc_AutoCook"]
            self.assertEqual(node["custom_action_param"]["max_rounds"], count)
        self.assertEqual(cases["custom"]["option"], ["AutoCook_CustomRounds"])
        custom = options["AutoCook_CustomRounds"]
        field, = custom["inputs"]
        self.assertEqual(custom.get("min_filled"), 1)
        self.assertEqual(custom["min_filled_msg"], field["pattern_msg"])
        self.assertEqual(field["label"], custom["label"])
        self.assertEqual(field["pipeline_type"], "int")
        params = custom["pipeline_override"]["Obsyc_AutoCook"]["custom_action_param"]
        self.assertEqual(params, {"max_rounds": "{" + field["name"] + "}"})
        for value in (field["default"], "1", "7", "123", "999"):
            self.assertIsNotNone(re.fullmatch(field["verify"], value))
        for value in ("", "0", "-1", "1.5", "1000", "abc"):
            self.assertIsNone(re.fullmatch(field["verify"], value))

    def test_skip_controller_spams_any_stage2_and_stops_cleanly_at_reward(self) -> None:
        ctrl = CookingSkipController(self.vision)
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_menu = self._make_main_screen([normal_bgr, normal_bgr], enabled=True)
        f_skip = self._make_skip_screen()
        f_stage2_unknown = np.full((720, 1280, 3), (88, 145, 92), dtype=np.uint8)
        f_reward_fade = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        f_reward_fade[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        f_reward = self._make_reward_screen()

        # Without seeing the cooking menu first, even a `[Esc] 跳过` cutscene must be ignored!
        self.assertEqual(ctrl.step(f_stage2_unknown, 1.0).action, "none")
        self.assertEqual(ctrl.step(f_skip, 1.05).action, "none")
        self.assertEqual(ctrl.step(f_reward, 1.1).action, "none")
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.is_menu_armed(1.1))

        # Seeing the cooking recipe screen (`开始烹饪`) arms Stage 1 entry without pressing Esc.
        d_menu = ctrl.step(f_menu, 1.5)
        self.assertEqual((d_menu.action, d_menu.kind), ("none", "cook_menu"))
        self.assertTrue(ctrl.is_menu_armed(1.5))

        # Stage 1 skip now triggers and arms Stage 2.
        d_skip = ctrl.step(f_skip, 2.0)
        self.assertEqual((d_skip.action, d_skip.kind), ("esc", "skip"))
        ctrl.on_acted(d_skip, 2.05)
        self.assertEqual(ctrl.phase, "stage2")

        # Stage 2 spams Esc unconditionally on ANY unrecognized frame (failure / great success / any lighting).
        d_s2_fg = ctrl.step(f_stage2_unknown, 2.3, foreground=True)
        self.assertEqual((d_s2_fg.action, d_s2_fg.kind), ("esc", "stage2"))
        self.assertAlmostEqual(d_s2_fg.cooldown, ctrl.stage2_cooldown)
        ctrl.on_acted(d_s2_fg, 2.36)
        self.assertEqual(ctrl.phase, "stage2")

        d_s2_bg = ctrl.step(f_stage2_unknown, 2.6, foreground=False)
        self.assertEqual((d_s2_bg.action, d_s2_bg.kind), ("esc", "stage2"))
        self.assertAlmostEqual(d_s2_bg.cooldown, ctrl.stage2_bg_cooldown)

        # Golden `获得物品` banner fading in pauses blind Esc before `点击屏幕继续` arrives.
        d_fade = ctrl.step(f_reward_fade, 2.8)
        self.assertEqual((d_fade.action, d_fade.kind), ("none", "reward_fade"))

        # Full Stage 3 reward presses Esc once and transitions to reward_closing.
        d_rew = ctrl.step(f_reward, 3.0)
        self.assertEqual((d_rew.action, d_rew.kind), ("esc", "reward"))
        ctrl.on_acted(d_rew, 3.05)
        self.assertEqual(ctrl.phase, "reward_closing")

        # After reward closes, never revert to blind Stage 2 Esc spam, and disarm after 2 misses.
        d_after1 = ctrl.step(f_stage2_unknown, 3.5)
        self.assertEqual((d_after1.action, d_after1.kind), ("none", "reward_closing"))
        d_after2 = ctrl.step(f_stage2_unknown, 3.6)
        self.assertEqual((d_after2.action, d_after2.kind), ("none", "done"))
        self.assertFalse(ctrl.active)
        # Back-to-back dish right after reward still has the menu gate warm (until 3D HUD clears it).
        self.assertTrue(ctrl.is_menu_armed(3.7))
        d_skip2 = ctrl.step(f_skip, 3.8)
        self.assertEqual((d_skip2.action, d_skip2.kind), ("esc", "skip"))

    def test_skip_controller_menu_gate_blocks_non_cooking_cutscenes(self) -> None:
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_menu = self._make_main_screen([normal_bgr, normal_bgr], enabled=True)
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        _draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)
        f_skip = self._make_skip_screen()
        f_world = np.full((720, 1280, 3), (90, 120, 80), dtype=np.uint8)

        # 1. Leaving the cooking menu to 3D HUD (`tab_visible=True`) immediately clears the gate.
        ctrl = CookingSkipController(self.vision, cook_menu_arm_window=8.0)
        ctrl.step(f_menu, 10.0)
        self.assertTrue(ctrl.is_menu_armed(10.5))
        ctrl.step(f_world, 11.0, tab_visible=True)
        self.assertFalse(ctrl.is_menu_armed(11.1))
        self.assertEqual(ctrl.step(f_skip, 11.2).action, "none")

        # 2. Menu gate expires cleanly after `cook_menu_arm_window` even without Tab HUD.
        ctrl = CookingSkipController(self.vision, cook_menu_arm_window=3.0)
        ctrl.step(f_menu, 20.0)
        self.assertTrue(ctrl.is_menu_armed(22.9))
        self.assertEqual(ctrl.step(f_skip, 23.1).action, "none")
        self.assertFalse(ctrl.is_menu_armed(23.1))

        # 3. Manual player pausing on the HQ confirm modal keeps the menu gate warm without pressing Esc.
        ctrl = CookingSkipController(self.vision, cook_menu_arm_window=3.0)
        ctrl.step(f_menu, 30.0)
        d_hq = ctrl.step(f_modal, 32.0)
        self.assertEqual((d_hq.action, d_hq.kind), ("none", "cook_menu"))
        d_skip = ctrl.step(f_skip, 34.0)
        self.assertEqual((d_skip.action, d_skip.kind), ("esc", "skip"))

    def test_skip_controller_safety_guards_disarm_stage2_without_esc(self) -> None:
        f_skip = self._make_skip_screen()
        f_stage2 = np.full((720, 1280, 3), (70, 90, 110), dtype=np.uint8)
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_menu_enabled = self._make_main_screen([normal_bgr, normal_bgr], enabled=True)
        f_menu_disabled = self._make_main_screen([normal_bgr, normal_bgr], enabled=False)
        f_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        _draw_hq_modal(f_modal, self.hq_title_bgr, self.hq_cancel_bgr)

        # 1. Cooking recipe menu (enabled or disabled) disarms Stage 2 without pressing Esc,
        #    while keeping the cooking-menu gate armed for the next dish.
        for menu_frame in (f_menu_enabled, f_menu_disabled):
            ctrl = CookingSkipController(self.vision)
            ctrl.arm(0.9)
            d = ctrl.step(f_skip, 1.0)
            ctrl.on_acted(d, 1.05)
            d_menu = ctrl.step(menu_frame, 1.3)
            self.assertEqual((d_menu.action, d_menu.kind), ("none", "done"))
            self.assertFalse(ctrl.active)
            self.assertTrue(ctrl.is_menu_armed(1.4))

        # 2. Returning to 3D HUD (Tab visible) disarms BOTH Stage 2 and menu gate.
        ctrl = CookingSkipController(self.vision)
        ctrl.arm(0.9)
        ctrl.on_acted(ctrl.step(f_skip, 1.0), 1.05)
        d_tab = ctrl.step(f_stage2, 1.3, tab_visible=True)
        self.assertEqual((d_tab.action, d_tab.kind), ("none", "done"))
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.is_menu_armed(1.4))

        # 3. HQ warning modal disarms Stage 2 immediately.
        ctrl = CookingSkipController(self.vision)
        ctrl.arm(0.9)
        ctrl.on_acted(ctrl.step(f_skip, 1.0), 1.05)
        d_hq = ctrl.step(f_modal, 1.3)
        self.assertEqual((d_hq.action, d_hq.kind), ("none", "done"))
        self.assertFalse(ctrl.active)

        # 4. Active dialogue suppresses Esc.
        ctrl = CookingSkipController(self.vision)
        ctrl.arm(0.9)
        ctrl.on_acted(ctrl.step(f_skip, 1.0), 1.05)
        d_dlg = ctrl.step(f_stage2, 1.3, dialogue_active=True)
        self.assertEqual(d_dlg.action, "none")

        # 5. Stage 2 blind Esc does not extend the post-skip timeout window.
        ctrl = CookingSkipController(self.vision, post_skip_window=2.0)
        ctrl.arm(9.9)
        ctrl.on_acted(ctrl.step(f_skip, 10.0), 10.0)
        d_mid = ctrl.step(f_stage2, 11.5)
        self.assertEqual((d_mid.action, d_mid.kind), ("esc", "stage2"))
        ctrl.on_acted(d_mid, 11.5)
        d_exp = ctrl.step(f_stage2, 12.1)
        self.assertEqual((d_exp.action, d_exp.kind), ("none", "done"))
        self.assertFalse(ctrl.active)

        # 6. Reward retry cap stops cleanly instead of looping forever.
        ctrl = CookingSkipController(self.vision, max_reward_presses=2)
        ctrl.arm(0.9)
        f_reward = self._make_reward_screen()
        ctrl.on_acted(ctrl.step(f_skip, 1.0), 1.0)
        for t in (1.5, 2.0):
            dr = ctrl.step(f_reward, t)
            self.assertEqual((dr.action, dr.kind), ("esc", "reward"))
            ctrl.on_acted(dr, t)
        d_cap = ctrl.step(f_reward, 2.5)
        self.assertEqual((d_cap.action, d_cap.kind), ("none", "done"))
        self.assertFalse(ctrl.active)

    def test_resident_click_point_restore_cursor_foreground_and_background(self) -> None:
        from types import SimpleNamespace

        from obsyc.agent.cooking.after_start import SAFE_CONTINUE_CLICK
        from obsyc.agent.action.assist.hands import Hands
        from obsyc.agent.game_view import REFERENCE_VIEWPORT

        hands = Hands.__new__(Hands)
        hands._input_viewport = lambda: REFERENCE_VIEWPORT  # type: ignore[method-assign]
        hands.pause = lambda s: True  # type: ignore[method-assign]

        fg_clicks: list[tuple[int, int]] = []
        hands.controller = SimpleNamespace(
            post_click=lambda x, y: (
                fg_clicks.append((x, y)) or SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))
            )
        )

        restored: list[tuple[int, int]] = []

        class _FakeUser32:
            def GetCursorPos(self, pt_ptr) -> int:
                pt_ptr._obj.x = 1142
                pt_ptr._obj.y = 668
                return 1

            def SetCursorPos(self, x: int, y: int) -> int:
                restored.append((x, y))
                return 1

        from obsyc.agent.navigation.controller import Win32ForegroundInput

        bg_calls: list[tuple[int, int]] = []
        adapter = Win32ForegroundInput.__new__(Win32ForegroundInput)
        adapter.user32 = _FakeUser32()
        adapter.click_window_pos = lambda x, y, pause, seconds, ref_size: (bg_calls.append((x, y)) or True)
        hands._foreground_input = lambda: adapter  # type: ignore[method-assign]

        self.assertTrue(hands.click_and_give_back_the_cursor(SAFE_CONTINUE_CLICK, True))
        self.assertEqual(fg_clicks, [SAFE_CONTINUE_CLICK])
        self.assertEqual(restored, [(1142, 668)])

        self.assertTrue(hands.click_and_give_back_the_cursor(SAFE_CONTINUE_CLICK, False))
        self.assertEqual(bg_calls, [SAFE_CONTINUE_CLICK])

    def test_explore_button_arms_stage1_and_stops_stage2_without_stage3_reward(self) -> None:
        self.assertTrue(self.vision.explore_ready)

        def _make_explore_screen(*, disabled: bool = False) -> np.ndarray:
            frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
            btn = self.explore_btn_bgr.copy()
            if disabled:
                gray = cv2.cvtColor(btn, cv2.COLOR_BGR2GRAY)
                btn = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            bh, bw = btn.shape[:2]
            frame[647 : 647 + bh, 1046 : 1046 + bw] = btn
            return frame

        f_explore = _make_explore_screen(disabled=False)
        f_explore_disabled = _make_explore_screen(disabled=True)
        normal_bgr = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        f_start = self._make_main_screen([normal_bgr, normal_bgr], enabled=True)
        f_skip = self._make_skip_screen()
        f_stage2 = np.full((720, 1280, 3), (95, 115, 105), dtype=np.uint8)

        # Clean separation: `探索菜肴` matches explore detector (both active & greyed) and NEVER cook-start.
        ehit = self.vision.detect_explore_button(f_explore)
        self.assertIsNotNone(ehit)
        assert ehit is not None
        self.assertEqual(ehit.kind, "explore_menu")
        self.assertGreaterEqual(ehit.primary_score, 0.95)
        self.assertIsNotNone(self.vision.detect_explore_button(f_explore_disabled))
        self.assertIsNone(self.vision.detect_cook_button(f_explore))
        self.assertIsNone(self.vision.detect_explore_button(f_start))

        # 2-stage exploration flow (no Stage 3 `获得物品`):
        # 1) Seeing `探索菜肴` arms Stage 1 without clicking.
        ctrl = CookingSkipController(self.vision)
        d_menu = ctrl.step(f_explore, 1.0)
        self.assertEqual((d_menu.action, d_menu.kind), ("none", "cook_menu"))
        self.assertTrue(ctrl.is_menu_armed(1.0))

        # 2) Stage 1 skip fires Esc and enters Stage 2.
        d_skip = ctrl.step(f_skip, 1.4)
        self.assertEqual((d_skip.action, d_skip.kind), ("esc", "skip"))
        ctrl.on_acted(d_skip, 1.45)
        self.assertEqual(ctrl.phase, "stage2")

        # 3) Stage 2 clicks to accelerate dish showcase / exploration animation.
        d_s2 = ctrl.step(f_stage2, 1.7)
        self.assertEqual((d_s2.action, d_s2.kind), ("esc", "stage2"))
        ctrl.on_acted(d_s2, 1.75)

        # 4) Returns directly to `探索菜肴` with NO Stage 3 reward -> immediately stops rapid clicking!
        d_done = ctrl.step(f_explore, 2.0)
        self.assertEqual((d_done.action, d_done.kind), ("none", "done"))
        self.assertEqual(ctrl.phase, "idle")
        self.assertFalse(ctrl.active)
        self.assertTrue(ctrl.is_menu_armed(2.0))

        # Subsequent ticks on `探索菜肴` remain idle/armed (zero stray clicks).
        d_idle = ctrl.step(f_explore_disabled, 2.2)
        self.assertEqual((d_idle.action, d_idle.kind), ("none", "cook_menu"))
        self.assertFalse(ctrl.active)

    def _make_modal_fade_frame(
        self,
        base_frame: np.ndarray,
        *,
        scrim_darkness: float,
        modal_alpha: float,
        modal_scale: float = 1.0,
    ) -> np.ndarray:
        """Blend a centered HQ confirmation modal + dark scrim over `base_frame` at a given fade progress."""
        scrim_color = np.array((25.0, 28.0, 32.0), dtype=np.float32)
        dimmed = np.clip(
            base_frame.astype(np.float32) * (1.0 - scrim_darkness) + scrim_color * scrim_darkness,
            0,
            255,
        )
        card = np.zeros_like(base_frame, dtype=np.float32)
        mask = np.zeros(base_frame.shape[:2], dtype=np.float32)
        cv2.rectangle(card, (224, 128), (1058, 194), (61, 65, 67), -1)
        cv2.rectangle(card, (224, 194), (1058, 624), (212, 234, 236), -1)
        cv2.rectangle(card, (424, 563), (634, 613), (42, 46, 53), -1)
        cv2.rectangle(card, (648, 563), (858, 613), (42, 46, 53), -1)
        th, tw = self.hq_title_bgr.shape[:2]
        card[132 : 132 + th, 456 : 456 + tw] = self.hq_title_bgr
        ch, cw = self.hq_cancel_bgr.shape[:2]
        card[568 : 568 + ch, 430 : 430 + cw] = self.hq_cancel_bgr
        cv2.rectangle(mask, (224, 128), (1058, 624), 1.0, -1)
        if abs(modal_scale - 1.0) > 1e-4:
            mat = cv2.getRotationMatrix2D((640.0, 376.0), 0.0, modal_scale)
            card = cv2.warpAffine(card, mat, (1280, 720))
            mask = cv2.warpAffine(mask, mat, (1280, 720))
        alpha = (mask * modal_alpha)[:, :, None]
        return np.clip(card * alpha + dimmed * (1.0 - alpha), 0, 255).astype(np.uint8)

    def test_cook_button_dimmed_vs_hover_vs_disabled_and_insufficient(self) -> None:
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        f_hq = self._make_main_screen([purple_bgr, purple_bgr], enabled=True, button_variant="hq")

        # Normal bright HQ-tinted start button.
        hit_bright = self.vision.detect_cook_button(f_hq)
        self.assertIsNotNone(hit_bright)
        assert hit_bright is not None
        self.assertTrue(hit_bright.enabled)
        self.assertFalse(hit_bright.dimmed)
        self.assertEqual(hit_bright.kind, "start_hq")

        # Slight white hover highlight (+20%) on pale-yellow HQ button must remain enabled.
        f_hover = f_hq.copy()
        bh, bw = self.start_btn_hq_bgr.shape[:2]
        btn_patch = f_hover[647 : 647 + bh, 1052 : 1052 + bw].astype(np.float32)
        f_hover[647 : 647 + bh, 1052 : 1052 + bw] = np.clip(btn_patch * 0.80 + 255.0 * 0.20, 0, 255).astype(np.uint8)
        hit_hover = self.vision.detect_cook_button(f_hover)
        self.assertIsNotNone(hit_hover)
        assert hit_hover is not None
        self.assertTrue(hit_hover.enabled)
        self.assertFalse(hit_hover.dimmed)

        # Dark scrim (modal fade-in) dims the button: enabled=False (safe in Layer 1) AND dimmed=True.
        f_scrim = self._make_modal_fade_frame(f_hq, scrim_darkness=0.45, modal_alpha=0.50, modal_scale=0.94)
        self.assertIsNone(self.vision.detect_high_quality_warning(f_scrim, allow_structural_fallback=True))
        hit_dim = self.vision.detect_cook_button(f_scrim)
        self.assertIsNotNone(hit_dim)
        assert hit_dim is not None
        self.assertFalse(hit_dim.enabled)
        self.assertTrue(hit_dim.dimmed)
        self.assertEqual(hit_dim.kind, "start_hq")

        # Desaturated greyed-out `开始烹饪` and `食材不足` are NOT dimmed.
        f_grey = self._make_main_screen([purple_bgr, purple_bgr], enabled=False, button_variant="hq")
        hit_grey = self.vision.detect_cook_button(f_grey)
        self.assertIsNotNone(hit_grey)
        assert hit_grey is not None
        self.assertFalse(hit_grey.enabled)
        self.assertFalse(hit_grey.dimmed)

        f_ins = self._make_main_screen([], enabled=False, button_variant="insufficient")
        hit_ins = self.vision.detect_cook_button(f_ins)
        self.assertIsNotNone(hit_ins)
        assert hit_ins is not None
        self.assertFalse(hit_ins.enabled)
        self.assertFalse(hit_ins.dimmed)
        self.assertEqual(hit_ins.kind, "insufficient")

    def test_english_quantity_controls_are_independent_of_label_width(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[652:684, 1118:1190] = self.english_start
        x, y = _draw_quantity_bar(frame, plus_enabled=True, knob_offset=187)
        plus = self.vision.detect_quantity_plus_button(frame)
        self.assertIsNotNone(plus)
        assert plus is not None
        self.assertEqual(plus.click_point, (x, y))
        self.assertIsNotNone(self.vision.detect_quantity_slider_knob(frame))
        _draw_quantity_bar(frame, plus_enabled=False)
        self.assertIsNone(self.vision.detect_quantity_plus_button(frame))

    def test_quantity_plus_button_detection_active_vs_dimmed_and_aspect_ratios(self) -> None:
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)
        # 1. Standard 16:9 active `+` circle vs dimmed MAX `+`.
        f_active = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        expected_pt = _draw_quantity_bar(f_active, plus_enabled=True, radius_y=17)
        plus = self.vision.detect_quantity_plus_button(f_active)
        self.assertIsNotNone(plus)
        assert plus is not None
        self.assertLessEqual(abs(plus.click_point[0] - expected_pt[0]), 2)
        self.assertLessEqual(abs(plus.click_point[1] - expected_pt[1]), 2)
        self.assertGreaterEqual(plus.contrast, 100.0)

        # 2. 16:10 vertically compressed circle (radius_y=15) also detected cleanly.
        f_16_10 = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        _draw_quantity_bar(f_16_10, plus_enabled=True, radius_y=15)
        self.assertIsNotNone(self.vision.detect_quantity_plus_button(f_16_10))

        # 3. Dimmed `+` (at 5x MAX or craftable cap) must return None.
        f_max = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        _draw_quantity_bar(f_max, plus_enabled=False)
        self.assertIsNone(self.vision.detect_quantity_plus_button(f_max))

        # 4. Plain white disc without dark `+` cross must not false-trigger.
        f_blank_disc = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        cv2.circle(f_blank_disc, expected_pt, 16, (245, 245, 245), -1)
        self.assertIsNone(self.vision.detect_quantity_plus_button(f_blank_disc))

        # 5. Disabled `开始烹饪` button suppresses `+` detection.
        f_disabled = self._make_main_screen([purple_bgr, purple_bgr], enabled=False)
        _draw_quantity_bar(f_disabled, plus_enabled=True)
        self.assertIsNone(self.vision.detect_quantity_plus_button(f_disabled))

    def test_quantity_slider_knob_detection_ignores_bubble_and_fill_bar(self) -> None:
        purple_bgr = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)

        # 1. Qty=1 at left end with floating number bubble ~30 px above knob.
        f_left = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        plus_pt = _draw_quantity_bar(
            f_left,
            plus_enabled=True,
            knob_offset=187,
            draw_floating_bubble=True,
        )
        plus = self.vision.detect_quantity_plus_button(f_left)
        knob = self.vision.detect_quantity_slider_knob(f_left)
        self.assertIsNotNone(plus)
        self.assertIsNotNone(knob)
        assert plus is not None and knob is not None
        self.assertLessEqual(abs(knob.center[0] - (plus_pt[0] - 187)), 2)
        self.assertLessEqual(abs(knob.center[1] - plus_pt[1]), 2)
        self.assertLess(knob.drag_end[0], plus.box[0])
        self.assertEqual(knob.drag_end[1], plus.click_point[1])

        # 2. Qty=3 mid-track with an attached orange fill bar to the left (both 19 px and 21 px tall).
        for fill_half_h in (9, 10):
            f_mid = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
            _draw_quantity_bar(
                f_mid,
                plus_enabled=True,
                knob_offset=105,
                draw_fill_bar=True,
                fill_bar_half_h=fill_half_h,
                draw_floating_bubble=True,
            )
            knob_mid = self.vision.detect_quantity_slider_knob(f_mid)
            self.assertIsNotNone(knob_mid)
            assert knob_mid is not None
            self.assertLessEqual(abs(knob_mid.center[0] - (plus_pt[0] - 105)), 2)
            self.assertLessEqual(abs(knob_mid.center[1] - plus_pt[1]), 2)

        # 3. 16:10 vertically compressed knob (radius_y=15) also detected cleanly.
        f_16_10 = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        _draw_quantity_bar(
            f_16_10,
            plus_enabled=True,
            radius_y=15,
            knob_offset=187,
            draw_floating_bubble=True,
        )
        self.assertIsNotNone(self.vision.detect_quantity_slider_knob(f_16_10))

        # 4. Dimmed `+` (MAX) or disabled `开始烹饪` or missing knob returns None.
        f_max = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        _draw_quantity_bar(f_max, plus_enabled=False, knob_offset=37)
        self.assertIsNone(self.vision.detect_quantity_slider_knob(f_max))

        f_no_knob = self._make_main_screen([purple_bgr, purple_bgr], enabled=True)
        _draw_quantity_bar(f_no_knob, plus_enabled=True)
        self.assertIsNone(self.vision.detect_quantity_slider_knob(f_no_knob))


class TestCookingSkipMasksOnUltrawide(unittest.TestCase):
    """Esc/icon masks must be resized with their templates on a squeezed frame."""

    SCALE = 0.7442  # 3440x1440

    def test_detect_skip_does_not_crash_with_a_squeezed_template(self):
        vision = CookingVision(horizontal_scale_fn=lambda: self.SCALE)
        self.assertTrue(vision.skip_ready)
        frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        # Before the fix this raised cv2.error: template size != mask size.
        self.assertIsNone(vision.detect_skip(frame))
        skip = vision._scaled_skip()
        self.assertEqual(skip.esc_bgr.shape[:2], skip.esc_mask3.shape[:2])
        self.assertEqual(skip.icon_gray.shape[:2], skip.icon_alpha.shape[:2])
        if skip.icon_fill_mask is not None:
            self.assertEqual(skip.icon_fill_mask.shape, skip.icon_gray.shape[:2])
            self.assertEqual(skip.icon_outline_mask.shape, skip.icon_gray.shape[:2])

    def test_skip_is_detected_on_a_squeezed_hud(self):
        """The ESC prompt is HUD-anchored: position and template both scale horizontally."""
        from obsyc.agent.game_view import hud_x
        from obsyc.agent.vision import anisotropic_scale

        vision = CookingVision(horizontal_scale_fn=lambda: self.SCALE)
        tpl_dir = ROOT / "resource" / "image" / "cooking"
        esc = cv2.imdecode(
            np.fromfile(str(tpl_dir / "cook_skip_esc.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        icon = cv2.imdecode(
            np.fromfile(str(tpl_dir / "cook_skip_icon.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        frame = np.full((720, 1280, 3), (45, 130, 65), dtype=np.uint8)
        _paste_rgba(frame, anisotropic_scale(esc, scale_x=self.SCALE), hud_x(1127, self.SCALE), 31)
        _paste_rgba(frame, anisotropic_scale(icon, scale_x=self.SCALE), hud_x(1229, self.SCALE), 30)
        hit = vision.detect_skip(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "skip")
        # A detector that ignores the squeeze cannot match either element.
        self.assertIsNone(CookingVision().detect_skip(frame))

    def test_menu_gate_arms_from_right_edge_button_then_allows_esc(self):
        """Assist cooking never reached ESC because the bottom-right button was mapped as centred."""
        from obsyc.agent.game_view import hud_x
        from obsyc.agent.vision import anisotropic_scale

        vision = CookingVision(horizontal_scale_fn=lambda: self.SCALE)
        template = cv2.imdecode(
            np.fromfile(
                str(ROOT / "resource" / "image" / "cooking" / "cook_start_btn.png"),
                dtype=np.uint8,
            ),
            cv2.IMREAD_COLOR,
        )
        cook_frame = np.full((720, 1280, 3), (210, 214, 218), dtype=np.uint8)
        squeezed = anisotropic_scale(template, scale_x=self.SCALE)
        cook_frame[658 : 658 + squeezed.shape[0], hud_x(1058, self.SCALE) : hud_x(1058, self.SCALE) + squeezed.shape[1]] = squeezed
        self.assertIsNotNone(vision.detect_cook_button(cook_frame))

        tpl_dir = ROOT / "resource" / "image" / "cooking"
        esc = cv2.imdecode(np.fromfile(str(tpl_dir / "cook_skip_esc.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        icon = cv2.imdecode(np.fromfile(str(tpl_dir / "cook_skip_icon.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        skip_frame = np.full((720, 1280, 3), (45, 130, 65), dtype=np.uint8)
        _paste_rgba(skip_frame, anisotropic_scale(esc, scale_x=self.SCALE), hud_x(1127, self.SCALE), 31)
        _paste_rgba(skip_frame, anisotropic_scale(icon, scale_x=self.SCALE), hud_x(1229, self.SCALE), 30)

        ctrl = CookingSkipController(vision, require_menu_gate=True)
        armed = ctrl.step(cook_frame, 1.0)
        self.assertEqual(armed.kind, "cook_menu")
        decision = ctrl.step(skip_frame, 1.2)
        self.assertEqual((decision.action, decision.kind), ("esc", "skip"))


class TestIngredientSlotsOnUltrawide(unittest.TestCase):
    """Right-column slots are edge-anchored and become squeezed ellipses on 21:9."""

    SCALE = 0.75  # 5120x2160 normalized into 1280x720

    def _make_frame(self, colors: list[tuple[int, int, int]]) -> np.ndarray:
        from obsyc.agent.game_view import hud_x

        frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        cx = hud_x(1206, self.SCALE)
        outer = (round(36 * self.SCALE), 36)
        inner = (round(31 * self.SCALE), 31)
        for idx, color in enumerate(colors):
            cy = 322 + 93 * idx
            cv2.ellipse(frame, (cx, cy), outer, 0, 0, 360, (230, 244, 246), -1)
            cv2.ellipse(frame, (cx, cy), inner, 0, 0, 360, color, -1)
            cv2.circle(frame, (cx, cy), round(17 * self.SCALE), (190, 110, 40), -1)
        return frame

    def test_squeezed_edge_slots_are_discovered_and_classified(self) -> None:
        vision = CookingVision(horizontal_scale_fn=lambda: self.SCALE)
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        blue = tuple(int(c) for c in SLOT_SWATCH_BLUE_BGR)
        purple = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)

        report = vision.inspect_slots(self._make_frame([normal, blue]))
        self.assertTrue(report.allowed, report.blocked_reason)
        self.assertEqual([slot.rarity for slot in report.slots], ["normal", "blue"])

        blocked = vision.inspect_slots(self._make_frame([normal, purple]))
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.blocked_reason, "purple_slot")

        # A 16:9 detector with no squeeze cannot find these edge-anchored ellipses.
        self.assertEqual(CookingVision().inspect_slots(self._make_frame([normal, blue])).blocked_reason, "no_slots")


class TestQuantityPlusOnUltrawide(unittest.TestCase):
    """Quantity `+` detection across 16:9, 21:9, 32:9, and 16:10 display scales."""

    @classmethod
    def setUpClass(cls) -> None:
        tpl_path = ROOT / "resource" / "image" / "cooking" / "cook_start_btn.png"
        cls.start_btn_bgr = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)

    def _make_scaled_frame(
        self,
        *,
        sx: float,
        sy: float,
        plus_enabled: bool = True,
        blank_white_disc: bool = False,
    ) -> tuple[np.ndarray, tuple[int, int]]:
        from obsyc.agent.game_view import hud_x

        base = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        bh, bw = self.start_btn_bgr.shape[:2]
        base[647 : 647 + bh, 1052 : 1052 + bw] = self.start_btn_bgr
        cx_ref, cy_ref = _draw_quantity_bar(base, plus_enabled=plus_enabled, knob_offset=187)
        if blank_white_disc:
            cv2.circle(base, (cx_ref, cy_ref), 17, (245, 245, 245), -1)

        if sx == 1.0 and sy == 1.0:
            return base, (cx_ref, cy_ref)

        # Right-bottom edge-anchored HUD transform matching `GameViewport.normalize()`.
        matrix = np.array(
            [[sx, 0.0, 1280.0 * (1.0 - sx)], [0.0, sy, 720.0 * (1.0 - sy)]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            base,
            matrix,
            (1280, 720),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_REPLICATE,
        )
        expected = (hud_x(cx_ref, sx), round(720.0 - (720.0 - cy_ref) * sy))
        return warped, expected

    def test_quantity_plus_detected_across_aspect_ratios_and_rejects_noise(self) -> None:
        cases = (
            ("16:9", 1.0, 1.0),
            ("21:9", 0.744, 1.0),
            ("32:9", 0.50, 1.0),
            ("16:10", 1.0, 0.90),
        )
        for label, sx, sy in cases:
            with self.subTest(aspect=label, sx=sx, sy=sy):
                vision = CookingVision(
                    horizontal_scale_fn=lambda s=sx: s,
                    vertical_scale_fn=lambda s=sy: s,
                )
                active, expected = self._make_scaled_frame(sx=sx, sy=sy, plus_enabled=True)
                plus = vision.detect_quantity_plus_button(active)
                self.assertIsNotNone(plus, f"expected active `+` hit for {label}")
                assert plus is not None
                self.assertLessEqual(abs(plus.click_point[0] - expected[0]), 2)
                self.assertLessEqual(abs(plus.click_point[1] - expected[1]), 2)
                bx, by, bw, bh = plus.box
                self.assertTrue(bx <= plus.click_point[0] <= bx + bw)
                self.assertTrue(by <= plus.click_point[1] <= by + bh)
                self.assertGreaterEqual(plus.contrast, 45.0)

                dimmed, _ = self._make_scaled_frame(sx=sx, sy=sy, plus_enabled=False)
                self.assertIsNone(vision.detect_quantity_plus_button(dimmed))

                noise, _ = self._make_scaled_frame(sx=sx, sy=sy, plus_enabled=True, blank_white_disc=True)
                self.assertIsNone(vision.detect_quantity_plus_button(noise))


class TestCookingOn16x10(unittest.TestCase):
    """Regressions for the 16:10 vertical squeeze."""

    SCALE_Y = 0.9  # 1152x720 (e.g. 2560x1600 16:10 fullscreen) normalized to 1280x720

    @classmethod
    def setUpClass(cls) -> None:
        cls.vision_16x9 = CookingVision()
        cls.tpl_dir = ROOT / "resource" / "image" / "cooking"
        cls.esc_rgba = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_skip_esc.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.ico_rgba = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_skip_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.title_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_reward_title.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.cont_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_reward_continue.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.start_btn_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_start_btn.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.hq_title_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_hq_title.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.hq_cancel_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "cook_hq_cancel.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

    def test_skip_detected_over_bright_snow_on_16x10(self) -> None:
        """16:10 vertical squeeze (0.9y) must scale `[Esc]` & `⏭` templates/masks so bright sky/snow still matches."""
        from obsyc.agent.vision import anisotropic_scale

        vision_16x10 = CookingVision(vertical_scale_fn=lambda: self.SCALE_Y)
        skip = vision_16x10._scaled_skip()
        assert skip is not None
        self.assertEqual(skip.esc_bgr.shape[:2], skip.esc_mask3.shape[:2])
        self.assertEqual(skip.icon_gray.shape[:2], skip.icon_alpha.shape[:2])
        if skip.icon_fill_mask is not None and skip.icon_outline_mask is not None:
            self.assertEqual(skip.icon_fill_mask.shape, skip.icon_gray.shape[:2])
            self.assertEqual(skip.icon_outline_mask.shape, skip.icon_gray.shape[:2])

        for bg_bgr in ((235, 235, 230), (255, 255, 255), (110, 120, 130), (35, 45, 60)):
            frame = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
            _paste_rgba(frame, anisotropic_scale(self.esc_rgba, scale_y=self.SCALE_Y), 1127, round(31 * self.SCALE_Y))
            _paste_rgba(frame, anisotropic_scale(self.ico_rgba, scale_y=self.SCALE_Y), 1229, round(30 * self.SCALE_Y))
            hit = vision_16x10.detect_skip(frame)
            self.assertIsNotNone(hit, f"expected 16:10 skip hit over bg={bg_bgr}")
            assert hit is not None
            self.assertEqual(hit.kind, "skip")
            if bg_bgr == (235, 235, 230):
                # Without vertical scaling, the taller 16:9 template spills onto bright snow and misses.
                self.assertIsNone(self.vision_16x9.detect_skip(frame))

    def test_reward_and_start_button_detected_on_16x10(self) -> None:
        from obsyc.agent.vision import anisotropic_scale

        vision_16x10 = CookingVision(vertical_scale_fn=lambda: self.SCALE_Y)
        t9 = anisotropic_scale(self.title_bgr, scale_y=self.SCALE_Y)
        c9 = anisotropic_scale(self.cont_bgr, scale_y=self.SCALE_Y)
        # Test both center-anchored and bottom-anchored `点击屏幕继续` positions on 16:10.
        for cont_y in (round(360 + (649 - 360) * self.SCALE_Y), round(720 - (720 - 649) * self.SCALE_Y)):
            frame = np.full((720, 1280, 3), (45, 60, 68), dtype=np.uint8)
            title_y = round(360 + (158 - 360) * self.SCALE_Y)
            frame[title_y : title_y + t9.shape[0], 615 : 615 + t9.shape[1]] = t9
            frame[cont_y : cont_y + c9.shape[0], 590 : 590 + c9.shape[1]] = c9
            hit = vision_16x10.detect_reward(frame)
            self.assertIsNotNone(hit, f"expected 16:10 reward hit at cont_y={cont_y}")

        # `开始烹饪` vertically squashed over a high-contrast dark background.
        b9 = anisotropic_scale(self.start_btn_bgr, scale_y=self.SCALE_Y)
        btn_frame = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        btn_y = round(720 - (720 - 658) * self.SCALE_Y)
        btn_frame[btn_y : btn_y + b9.shape[0], 1058 : 1058 + b9.shape[1]] = b9
        btn = vision_16x10.detect_cook_button(btn_frame)
        self.assertIsNotNone(btn)
        assert btn is not None
        self.assertTrue(btn.enabled)

    def test_squeezed_vertical_slots_and_hq_modal_on_16x10(self) -> None:
        from obsyc.agent.vision import anisotropic_scale

        vision_16x10 = CookingVision(vertical_scale_fn=lambda: self.SCALE_Y)
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        blue = tuple(int(c) for c in SLOT_SWATCH_BLUE_BGR)
        purple = tuple(int(c) for c in SLOT_SWATCH_PURPLE_BGR)

        def _make_16x10_slots(colors: list[tuple[int, int, int]]) -> np.ndarray:
            frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
            for idx, color in enumerate(colors):
                cy = 322 + round(93 * self.SCALE_Y) * idx
                cv2.ellipse(frame, (1206, cy), (36, round(36 * self.SCALE_Y)), 0, 0, 360, (230, 244, 246), -1)
                cv2.ellipse(frame, (1206, cy), (31, round(31 * self.SCALE_Y)), 0, 0, 360, color, -1)
                cv2.ellipse(frame, (1206, cy), (17, round(17 * self.SCALE_Y)), 0, 0, 360, (190, 110, 40), -1)
            return frame

        rep_ok = vision_16x10.inspect_slots(_make_16x10_slots([normal, blue]), max_quality="blue")
        self.assertTrue(rep_ok.allowed, rep_ok.blocked_reason)
        self.assertEqual([s.rarity for s in rep_ok.slots], ["normal", "blue"])

        rep_block = vision_16x10.inspect_slots(_make_16x10_slots([normal, purple]), max_quality="blue")
        self.assertFalse(rep_block.allowed)
        self.assertEqual(rep_block.blocked_reason, "purple_slot")

        # Centered 16:10 HQ confirmation modal.
        modal_16x9 = np.zeros((720, 1280, 3), dtype=np.uint8)
        _draw_hq_modal(modal_16x9, self.hq_title_bgr, self.hq_cancel_bgr)
        squashed_modal = anisotropic_scale(modal_16x9, scale_y=self.SCALE_Y)
        modal_16x10 = np.full((720, 1280, 3), (40, 42, 44), dtype=np.uint8)
        y_off = (720 - squashed_modal.shape[0]) // 2
        modal_16x10[y_off : y_off + squashed_modal.shape[0], :] = squashed_modal
        hq_hit = vision_16x10.detect_high_quality_warning(modal_16x10, allow_structural_fallback=True)
        self.assertIsNotNone(hq_hit)
        assert hq_hit is not None
        self.assertTrue(hq_hit.structural_match)


if __name__ == "__main__":
    unittest.main()
