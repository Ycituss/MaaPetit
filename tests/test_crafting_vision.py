"""Offline unit tests for resident crafting assist vision (`src/obsyc/agent/action/assist/crafting_vision.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from obsyc.agent.action.assist.crafting_vision import CraftingSkipController, CraftingVision

ROOT = Path(__file__).resolve().parents[1]


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


class TestCraftingVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = CraftingVision()
        cls.tpl_dir = ROOT / "resource" / "image" / "exploration"
        cooking_dir = ROOT / "resource" / "image" / "cooking"
        cls.esc_rgba = cv2.imdecode(
            np.fromfile(str(cooking_dir / "cook_skip_esc.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.ico_rgba = cv2.imdecode(
            np.fromfile(str(cooking_dir / "cook_skip_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        cls.confirm_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "craft_confirm_btn.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.done_title_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "craft_done_title.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        cls.continue_bgr = cv2.imdecode(
            np.fromfile(str(cls.tpl_dir / "craft_continue_btn.png"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

    def _make_detail_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (217, 238, 240), dtype=np.uint8)
        h, w = self.confirm_bgr.shape[:2]
        frame[647 : 647 + h, 1021 : 1021 + w] = self.confirm_bgr
        return frame

    def _make_skip_screen(self, bg_bgr: tuple[int, int, int] = (70, 95, 115)) -> np.ndarray:
        frame = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
        _paste_rgba(frame, self.esc_rgba, 1127, 31)
        _paste_rgba(frame, self.ico_rgba, 1229, 30)
        return frame

    def _make_complete_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (211, 232, 234), dtype=np.uint8)
        th, tw = self.done_title_bgr.shape[:2]
        ch, cw = self.continue_bgr.shape[:2]
        frame[96 : 96 + th, 127 : 127 + tw] = self.done_title_bgr
        frame[621 : 621 + ch, 761 : 761 + cw] = self.continue_bgr
        return frame

    def test_templates_loaded_and_ready(self) -> None:
        self.assertTrue(self.vision.skip_ready)
        self.assertTrue(self.vision.confirm_ready)
        self.assertTrue(self.vision.complete_ready)
        self.assertTrue(self.vision.ready)

    def test_confirm_button_detection_and_guards(self) -> None:
        frame = self._make_detail_screen()
        hit = self.vision.detect_confirm_button(frame)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "confirm")
        self.assertGreaterEqual(hit.primary_score, 0.95)
        self.assertTrue(1040 <= hit.click_point[0] <= 1100)
        self.assertTrue(650 <= hit.click_point[1] <= 680)

        # Bright inverted patch must fail dark-pill verification.
        bright = np.full((720, 1280, 3), (235, 235, 235), dtype=np.uint8)
        h, w = self.confirm_bgr.shape[:2]
        bright[647 : 647 + h, 1021 : 1021 + w] = np.clip(self.confirm_bgr.astype(np.int16) + 120, 0, 255).astype(
            np.uint8
        )
        self.assertIsNone(self.vision.detect_confirm_button(bright))

    def test_skip_detection_across_backgrounds(self) -> None:
        for bg_bgr in ((250, 250, 250), (18, 24, 32), (80, 145, 210), (50, 130, 70)):
            hit = self.vision.detect_skip(self._make_skip_screen(bg_bgr))
            self.assertIsNotNone(hit, f"expected skip hit over bg={bg_bgr}")
            assert hit is not None
            self.assertEqual(hit.kind, "skip")

    def test_complete_detection_requires_both_gold_title_and_continue_button(self) -> None:
        full = self._make_complete_screen()
        hit = self.vision.detect_complete(full)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.kind, "complete")
        self.assertGreaterEqual(hit.primary_score, 0.95)
        self.assertGreaterEqual(hit.secondary_score, 0.95)
        self.assertTrue(780 <= hit.click_point[0] <= 840)
        self.assertTrue(625 <= hit.click_point[1] <= 655)

        # Title alone without `继续制作` must not match.
        title_only = np.full((720, 1280, 3), (211, 232, 234), dtype=np.uint8)
        th, tw = self.done_title_bgr.shape[:2]
        title_only[96 : 96 + th, 127 : 127 + tw] = self.done_title_bgr
        self.assertIsNone(self.vision.detect_complete(title_only))

        # `继续制作` alone without `制作完成` banner must not match.
        cont_only = np.full((720, 1280, 3), (211, 232, 234), dtype=np.uint8)
        ch, cw = self.continue_bgr.shape[:2]
        cont_only[621 : 621 + ch, 761 : 761 + cw] = self.continue_bgr
        self.assertIsNone(self.vision.detect_complete(cont_only))

        # Monochrome (non-gold) `制作完成` banner must be rejected.
        gray_title = cv2.cvtColor(cv2.cvtColor(self.done_title_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        mono = self._make_complete_screen()
        mono[96 : 96 + th, 127 : 127 + tw] = gray_title
        self.assertIsNone(self.vision.detect_complete(mono))

    def test_blank_and_invalid_frames_safe(self) -> None:
        for bad in (
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.uint8),
            np.full((720, 1280, 3), 255, dtype=np.uint8),
        ):
            self.assertIsNone(self.vision.detect_confirm_button(bad))
            self.assertIsNone(self.vision.detect_skip(bad))
            self.assertIsNone(self.vision.detect_complete(bad))

    def test_controller_happy_path_and_strict_menu_gate(self) -> None:
        ctrl = CraftingSkipController(self.vision)
        f_detail = self._make_detail_screen()
        f_skip = self._make_skip_screen()
        f_complete = self._make_complete_screen()
        f_list = np.full((720, 1280, 3), (210, 228, 232), dtype=np.uint8)

        # 1. Without seeing the crafting detail screen first, unrelated `[Esc] 跳过` and
        #    completion frames must NEVER trigger any input.
        self.assertEqual(ctrl.step(f_skip, 1.0).action, "none")
        self.assertEqual(ctrl.step(f_complete, 1.2).action, "none")
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.is_menu_armed(1.2))

        # 2. Observing `确认制作` arms Stage 1 without pressing anything.
        d_menu = ctrl.step(f_detail, 2.0)
        self.assertEqual((d_menu.action, d_menu.kind), ("none", "craft_menu"))
        self.assertTrue(ctrl.is_menu_armed(2.0))

        # 3. Cutscene `[Esc] 跳过` triggers Esc and moves to `post_skip`.
        d_skip = ctrl.step(f_skip, 2.4)
        self.assertEqual((d_skip.action, d_skip.kind), ("esc", "skip"))
        ctrl.on_acted(d_skip, 2.45)
        self.assertEqual(ctrl.phase, "post_skip")

        # 4. Transition frames between cutscene and `制作完成` wait quietly (no blind Esc spam).
        d_wait = ctrl.step(f_list, 2.6)
        self.assertEqual((d_wait.action, d_wait.kind), ("none", "post_skip"))

        # 5. `制作完成` + `继续制作` clicks `继续制作` and moves to `complete_closing`.
        d_cont = ctrl.step(f_complete, 2.9)
        self.assertEqual((d_cont.action, d_cont.kind), ("click", "continue"))
        self.assertIsNotNone(d_cont.click_point)
        assert d_cont.click_point is not None
        self.assertTrue(780 <= d_cont.click_point[0] <= 840)
        self.assertTrue(625 <= d_cont.click_point[1] <= 655)
        ctrl.on_acted(d_cont, 2.95)
        self.assertEqual(ctrl.phase, "complete_closing")

        # 6. Returning to the crafting list disarms BOTH sequence AND menu gate after 2 misses,
        #    so immediately exiting the workbench into another cutscene is completely safe.
        d_after1 = ctrl.step(f_list, 3.4)
        self.assertEqual((d_after1.action, d_after1.kind), ("none", "complete_closing"))
        d_after2 = ctrl.step(f_list, 3.5)
        self.assertEqual((d_after2.action, d_after2.kind), ("none", "done"))
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.is_menu_armed(3.6))
        self.assertEqual(ctrl.step(f_skip, 3.7).action, "none")

    def test_controller_handles_manual_fast_esc_and_safety_guards(self) -> None:
        f_detail = self._make_detail_screen()
        f_skip = self._make_skip_screen()
        f_complete = self._make_complete_screen()
        f_world = np.full((720, 1280, 3), (90, 120, 80), dtype=np.uint8)

        # 1. Manual Esc on cutscene (skipping Stage 1) still auto-clicks `继续制作` while armed.
        ctrl = CraftingSkipController(self.vision)
        ctrl.step(f_detail, 10.0)
        d_cont = ctrl.step(f_complete, 11.2)
        self.assertEqual((d_cont.action, d_cont.kind), ("click", "continue"))

        # 2. Returning to 3D world HUD (`tab_visible=True`) immediately clears the gate.
        ctrl = CraftingSkipController(self.vision, craft_menu_arm_window=10.0)
        ctrl.step(f_detail, 20.0)
        self.assertTrue(ctrl.is_menu_armed(20.5))
        ctrl.step(f_world, 21.0, tab_visible=True)
        self.assertFalse(ctrl.is_menu_armed(21.1))
        self.assertEqual(ctrl.step(f_skip, 21.2).action, "none")

        # 3. Menu gate expires cleanly after `craft_menu_arm_window`.
        ctrl = CraftingSkipController(self.vision, craft_menu_arm_window=3.0)
        ctrl.step(f_detail, 30.0)
        self.assertTrue(ctrl.is_menu_armed(32.9))
        self.assertEqual(ctrl.step(f_skip, 33.1).action, "none")
        self.assertFalse(ctrl.is_menu_armed(33.1))

        # 4. Active dialogue suppresses Esc/click.
        ctrl = CraftingSkipController(self.vision)
        ctrl.step(f_detail, 40.0)
        self.assertEqual(ctrl.step(f_skip, 40.5, dialogue_active=True).action, "none")

        # 5. Continue click retry cap stops cleanly instead of looping forever.
        ctrl = CraftingSkipController(self.vision, max_continue_presses=2)
        ctrl.step(f_detail, 50.0)
        for t in (51.0, 51.5):
            dc = ctrl.step(f_complete, t)
            self.assertEqual((dc.action, dc.kind), ("click", "continue"))
            ctrl.on_acted(dc, t)
        d_cap = ctrl.step(f_complete, 52.0)
        self.assertEqual((d_cap.action, d_cap.kind), ("none", "done"))
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.is_menu_armed(52.1))

    def test_assist_crafting_option_pipeline_and_i18n_wired(self) -> None:
        tasks = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8-sig"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8-sig"))
        zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8-sig"))
        en = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8-sig"))

        self.assertIn("AssistCrafting", tasks["option"])
        self.assertEqual(tasks["option"]["AssistCrafting"]["default_case"], "No")
        self.assertIn("Obsyc_Assist_Crafting", pipeline)
        self.assertIs(pipeline["Obsyc_Assist_Crafting"]["custom_action_param"]["value"], False)
        self.assertIn("option.AssistCrafting.label", zh)
        self.assertIn("option.AssistCrafting.description", zh)
        self.assertIn("option.AssistCrafting.label", en)
        self.assertIn("option.AssistCrafting.description", en)


class TestCraftingUltrawideAnchors(unittest.TestCase):
    """The confirm button is right-edge anchored; missing it blocks the ESC skip gate."""

    SCALE = 0.75  # 5120x2160

    def test_right_edge_confirm_arms_skip(self) -> None:
        from obsyc.agent.game_view import hud_x
        from obsyc.agent.vision import anisotropic_scale

        vision = CraftingVision(horizontal_scale_fn=lambda: self.SCALE)
        confirm = cv2.imdecode(
            np.fromfile(
                str(ROOT / "resource" / "image" / "exploration" / "craft_confirm_btn.png"),
                dtype=np.uint8,
            ),
            cv2.IMREAD_COLOR,
        )
        squeezed = anisotropic_scale(confirm, scale_x=self.SCALE)
        detail = np.full((720, 1280, 3), (217, 238, 240), dtype=np.uint8)
        x0 = hud_x(1021, self.SCALE)
        detail[647 : 647 + squeezed.shape[0], x0 : x0 + squeezed.shape[1]] = squeezed
        self.assertIsNotNone(vision.detect_confirm_button(detail))

        esc = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "cooking" / "cook_skip_esc.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        icon = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "cooking" / "cook_skip_icon.png"), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        skip = np.full((720, 1280, 3), (70, 95, 115), dtype=np.uint8)
        _paste_rgba(skip, anisotropic_scale(esc, scale_x=self.SCALE), hud_x(1127, self.SCALE), 31)
        _paste_rgba(skip, anisotropic_scale(icon, scale_x=self.SCALE), hud_x(1229, self.SCALE), 30)

        ctrl = CraftingSkipController(vision, require_menu_gate=True)
        self.assertEqual(ctrl.step(detail, 1.0).kind, "craft_menu")
        decision = ctrl.step(skip, 1.2)
        self.assertEqual((decision.action, decision.kind), ("esc", "skip"))


if __name__ == "__main__":
    unittest.main()
