from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent import task_control
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.action.assist.bubble_text import is_other_text, read_bubble
from obsyc.agent.action.assist.hands import Hands
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import (
    DisplayProfile,
    GameFrameSizeError,
    GameViewport,
    anchor_roi,
    click_hud,
    click_panel,
    hud_roi,
    hud_x,
    panel_roi,
    panel_x,
    parse_game_frame,
    require_game_frame,
    scale_bottom_anchored_roi,
)
from obsyc.agent.jump_vision import has_jump_prompt
from obsyc.agent.shared.dialogue import ARROW_ROI, DialogueDetector, QUOTE_ROI
from obsyc.agent.vision import anisotropic_scale, prepared_template

ROOT = Path(__file__).resolve().parents[1]


def _viewport_for_hs(horizontal_scale: float) -> GameViewport:
    """Build a viewport whose residual horizontal squeeze matches the given scale."""
    return GameViewport((round(2560 / horizontal_scale), 1440), 0, 1440)


class TestDisplayProfiles(unittest.TestCase):
    def setUp(self):
        manifest = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        self.option = manifest["option"]["GameDisplayProfile"]
        self.assertIn("GameDisplayProfile", manifest["global_option"])

    def make_context(self, capture, profile):
        job = Mock(succeeded=True)
        job.wait.return_value = job
        controller = SimpleNamespace(
            post_screencap=Mock(return_value=job),
            cached_image=capture,
            post_click=Mock(return_value=job),
        )
        if profile is None:
            nodes = {}
        else:
            case = next(item for item in self.option["cases"] if item["name"] == profile)
            nodes = {
                name: {"action": {"type": "Custom", "param": override}}
                for name, override in case["pipeline_override"].items()
            }
        return SimpleNamespace(
            get_node_data=nodes.get,
            tasker=SimpleNamespace(controller=controller, stopping=False),
        )

    def test_empty_capture_retries_once_only_when_enabled(self):
        from obsyc.agent.navigation.models import NavigationError

        for enabled, attempts in ((False, 1), (True, 2)):
            context = self.make_context(np.empty((0, 0, 3), dtype=np.uint8), None)
            runtime = Runtime(context)
            runtime.retry_empty_capture = enabled
            runtime.sleep = Mock()
            with self.assertRaisesRegex(NavigationError, "未获取到游戏画面"):
                runtime.capture()
            self.assertEqual(context.tasker.controller.post_screencap.call_count, attempts)

    def test_a_capture_cancelled_by_a_stop_is_a_stop_not_a_missing_picture(self):
        """Real run 2026-12-28: asked for a stop 14 ms before it came, the session still said no when
        the cancelled screenshot came back empty, and the stop was reported as 未获取到游戏画面."""
        from obsyc.agent.navigation.models import NavigationError

        for stops in (True, False):
            context = self.make_context(np.zeros((720, 1280, 3), dtype=np.uint8), None)
            context.run_task = Mock()
            tasker = context.tasker

            def cancelled(tasker=tasker, stops=stops):
                tasker.stopping = stops
                return Mock(succeeded=False)

            tasker.controller.post_screencap.side_effect = cancelled
            with task_control.task_session(context, 1) as session:
                runtime = Runtime(context)
                with patch.object(session, "wait", side_effect=lambda session=session, **_kwargs: session.stopped()), \
                        self.assertRaises(NavigationError) as raised:
                    runtime.capture()
            self.assertEqual(isinstance(raised.exception, task_control.TaskStopped), stops, raised.exception)

    def test_failed_capture_ignores_stale_cache_and_retries(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        context = self.make_context(frame, None)
        controller = context.tasker.controller
        controller.post_screencap.side_effect = [Mock(succeeded=False), Mock(succeeded=True)]
        runtime = Runtime(context)
        runtime.retry_empty_capture = True
        runtime.sleep = Mock()
        self.assertEqual(runtime.capture().shape, frame.shape)
        runtime.sleep.assert_called_once_with(0.05)
        self.assertEqual(controller.post_screencap.call_count, 2)

    def test_module_click_helpers_delegate_to_runtime_when_available(self):
        runtime = SimpleNamespace(
            _click_capture=object(),
            click_panel=Mock(return_value=True),
            click_hud=Mock(return_value=True),
            click=Mock(return_value=True),
        )
        self.assertTrue(click_panel(runtime, 368, 128, post_delay=0.2))
        self.assertTrue(click_hud(runtime, 1127, 31, post_delay=0.2))
        runtime.click_panel.assert_called_once_with(368, 128, post_delay=0.2)
        runtime.click_hud.assert_called_once_with(1127, 31, post_delay=0.2)
        runtime.click.assert_not_called()

    def test_default_keeps_reference_and_auto_detects_16x10(self):
        self.assertEqual(self.option["default_case"], DisplayProfile.WINDOWED)
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        runtime = Runtime(self.make_context(frame, profile=None))
        self.assertIs(runtime.capture(), frame)
        runtime.click(640, 620, post_delay=0)
        runtime.controller.post_click.assert_called_once_with(640, 620)
        self.assertEqual(runtime.display_profile, DisplayProfile.WINDOWED)

        # A 16:10 capture under the default option is now classified from the frame
        # itself instead of aborting the task with a hint.
        runtime.controller.cached_image = np.full((720, 1152, 3), 60, dtype=np.uint8)
        self.assertEqual(runtime.capture().shape, (720, 1280, 3))
        # The configured option stays authoritative for the agent; only the geometry
        # inferred from this frame changes. The client writes the option at connect / flow start.
        self.assertEqual(runtime.display_profile, DisplayProfile.WINDOWED)
        self.assertEqual(runtime.frame_viewport.detected_profile, DisplayProfile.FULLSCREEN)
        self.assertAlmostEqual(runtime.capture_vertical_scale, 0.9, places=3)

    def test_fullscreen_normalizes_native_capture_and_inverse_maps_click(self):
        capture = np.full((720, 1152, 3), 60, dtype=np.uint8)
        runtime = Runtime(self.make_context(capture, profile=DisplayProfile.FULLSCREEN))
        self.assertEqual(runtime.capture().shape, (720, 1280, 3))
        self.assertAlmostEqual(runtime.capture_vertical_scale, 0.9)
        runtime.click(640, 620, post_delay=0)
        runtime.controller.post_click.assert_called_once_with(576, 620)

    def test_fullscreen_letterbox_resident_click_keeps_content_offset(self):
        capture = np.zeros((800, 1280, 3), dtype=np.uint8)
        capture[40:760] = 60
        hands = Hands(self.make_context(capture, profile=DisplayProfile.FULLSCREEN))
        frame = hands.take_picture()
        self.assertIsNotNone(frame)
        self.assertTrue(np.all(frame == 60))
        self.assertEqual(hands.capture_vertical_scale, 1)
        adapter = SimpleNamespace(click_window_pos=Mock(return_value=True))
        hands._foreground_input = lambda: adapter
        self.assertTrue(hands.click_at((640, 620), False))
        adapter.click_window_pos.assert_called_once_with(
            640, 660, hands.pause, seconds=0.05, ref_size=(1280, 800),
        )

    def test_fullscreen_letterbox_tolerates_corner_and_center_hud_overlay(self):
        for hud_slice in (slice(0, 220), slice(930, 1152), slice(450, 680)):
            capture = np.zeros((720, 1152, 3), dtype=np.uint8)
            capture[36:684] = 80
            # Simulate bright GPU/FPS HUD text drawn over part of the top letterbox bar.
            capture[4:30, hud_slice] = 220
            viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
            self.assertEqual(viewport.top, 36)
            self.assertEqual(viewport.height, 648)
            self.assertAlmostEqual(viewport.vertical_scale, 1.0)

    def test_fullscreen_letterbox_rejects_wide_or_scattered_bright_content_in_bars(self):
        # Wide bright region (>30% width) in the top bar must stay native 16:10.
        wide_top = np.zeros((720, 1152, 3), dtype=np.uint8)
        wide_top[36:684] = 80
        wide_top[0:35, 0:460] = 180
        vp_wide = require_game_frame(wide_top, DisplayProfile.FULLSCREEN)
        self.assertEqual(vp_wide.top, 0)
        self.assertEqual(vp_wide.height, 720)
        self.assertAlmostEqual(vp_wide.vertical_scale, 0.9)

        # Scattered bright markers across the entire top bar must not pass as a letterbox bar.
        scattered = np.zeros((720, 1152, 3), dtype=np.uint8)
        scattered[36:684] = 80
        for x in range(40, 1120, 120):
            scattered[10:24, x : x + 24] = 200
        vp_scattered = require_game_frame(scattered, DisplayProfile.FULLSCREEN)
        self.assertEqual(vp_scattered.top, 0)
        self.assertEqual(vp_scattered.height, 720)
        self.assertAlmostEqual(vp_scattered.vertical_scale, 0.9)

    def test_fullscreen_accepts_reference_capture_and_rejects_unrelated_aspect(self):
        reference_frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        self.assertIs(require_game_frame(reference_frame, DisplayProfile.FULLSCREEN).normalize(reference_frame),
                      reference_frame)
        with self.assertRaises(GameFrameSizeError):
            require_game_frame(np.zeros((720, 960, 3), dtype=np.uint8), DisplayProfile.FULLSCREEN)

    def test_jump_prompt_near_bottom_of_fullscreen_search_region(self):
        frame = np.full((720, 1280, 3), (46, 92, 117), dtype=np.uint8)
        cv2.circle(frame, (1220, 502), 27, (51, 191, 242), -1)
        self.assertTrue(has_jump_prompt(frame))
        capture = cv2.warpAffine(
            frame, np.float32([[2, 0, 0], [0, 2, 160]]), (2560, 1600),
            borderMode=cv2.BORDER_REPLICATE,
        )
        viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
        self.assertTrue(has_jump_prompt(viewport.normalize(capture), vertical_scale=viewport.vertical_scale))
        frame[:] = (46, 92, 117)
        self.assertFalse(has_jump_prompt(frame, vertical_scale=viewport.vertical_scale))

    @staticmethod
    def _compose_dialogue_16x9(
        detector: DialogueDetector,
        *,
        arrow_name: str | None = None,
        waiting_dots: bool = False,
        choice_pill: bool = False,
    ) -> np.ndarray:
        frame = np.full((720, 1280, 3), (60, 90, 70), dtype=np.uint8)
        frame[520:685, 350:938] = (212, 234, 236)
        frame[570:595, 420:760] = (55, 65, 80)

        def _paste(tpl: tuple[str, np.ndarray, np.ndarray], x: int, y: int) -> None:
            _, bgr, alpha = tpl
            th, tw = bgr.shape[:2]
            af = (alpha.astype(np.float32) / 255.0)[:, :, None]
            dst = frame[y : y + th, x : x + tw].astype(np.float32)
            frame[y : y + th, x : x + tw] = np.clip(bgr.astype(np.float32) * af + dst * (1.0 - af), 0, 255).astype(np.uint8)

        assert detector._quote_template is not None
        qx, qy, _, _ = QUOTE_ROI
        _paste(detector._quote_template, qx + 16, qy + 10)
        if arrow_name is not None:
            tpl = next(item for item in detector._arrow_templates if item[0] == arrow_name)
            ax, ay, _, _ = ARROW_ROI
            _paste(tpl, ax + 14, ay + 11)
        if waiting_dots:
            for dx in (616, 636, 656):
                frame[672:682, dx : dx + 10] = (90, 190, 235)
        if choice_pill:
            # 32px tall charcoal choice pill shrinks to ~29px in 16:10 native (0.9x).
            frame[320:352, 920:1120] = (42, 46, 53)
            frame[330:342, 950:1030] = (235, 235, 235)
        return frame

    @staticmethod
    def _to_native_16x10_capture(frame_16x9: np.ndarray) -> np.ndarray:
        """Simulate Unity MatchWidth (0.9x) bottom-anchored UI inside native 1152x720."""
        ui_h = round(frame_16x9.shape[0] * 0.9)
        ui = cv2.resize(frame_16x9, (1152, ui_h), interpolation=cv2.INTER_AREA)
        raw = np.full((720, 1152, 3), (60, 90, 70), dtype=np.uint8)
        raw[720 - ui_h : 720, :] = ui
        return raw

    def test_dialogue_detector_handles_native_16x10_fullscreen_states(self):
        detector_base = DialogueDetector()
        if not detector_base.ready or detector_base._quote_template is None:
            self.skipTest("dialogue templates missing")

        # Typing (new-fish bubble), teardrop (cream & gold), waiting dots, and choice pill.
        cases = [
            ("typing", dict()),
            ("teardrop", dict(arrow_name="continue_cream.png")),
            ("teardrop", dict(arrow_name="continue_gold.png")),
            ("waiting", dict(waiting_dots=True)),
            ("choice", dict(choice_pill=True)),
        ]
        for expected_kind, kwargs in cases:
            frame_16x9 = self._compose_dialogue_16x9(detector_base, **kwargs)
            raw_16x10 = self._to_native_16x10_capture(frame_16x9)
            runtime = Runtime(self.make_context(raw_16x10, profile=DisplayProfile.FULLSCREEN))
            norm_16x10 = runtime.capture()
            self.assertAlmostEqual(runtime.capture_vertical_scale, 0.9)

            detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
            hit = detector.detect(norm_16x10, include_waiting=True)
            self.assertIsNotNone(hit, f"expected {expected_kind} hit in native 16:10")
            assert hit is not None
            self.assertEqual(hit.kind, expected_kind)
            if expected_kind == "waiting":
                self.assertIsNone(detector.detect(norm_16x10, include_waiting=False))

    def test_ultrawide_viewport_reports_horizontal_squeeze_only(self):
        self.assertIn("Ultrawide", [case["name"] for case in self.option["cases"]])
        for size, expected in (
            ((3440, 1440), 1280 / 3440 * 1440 / 720),
            ((2560, 1080), 1280 / 2560 * 1080 / 720),
        ):
            viewport = require_game_frame(
                np.full((size[1], size[0], 3), 60, dtype=np.uint8), DisplayProfile.ULTRAWIDE,
            )
            self.assertAlmostEqual(viewport.horizontal_scale, expected, places=3)
            self.assertAlmostEqual(viewport.vertical_scale, 1.0, places=6)
            self.assertTrue(viewport.is_ultrawide)

    def test_ultrawide_normalizes_and_keeps_edge_and_center_clicks(self):
        capture = np.full((1440, 3440, 3), 60, dtype=np.uint8)
        runtime = Runtime(self.make_context(capture, profile=DisplayProfile.ULTRAWIDE))
        self.assertEqual(runtime.capture().shape, (720, 1280, 3))
        self.assertAlmostEqual(runtime.capture_horizontal_scale, 1280 / 3440 * 1440 / 720, places=3)
        # Left edge, center and right edge all map onto the full ultrawide frame.
        runtime.click(4, 360, post_delay=0)
        runtime.click(640, 360, post_delay=0)
        runtime.click(1275, 360, post_delay=0)
        clicks = [call.args for call in runtime.controller.post_click.call_args_list]
        self.assertEqual(clicks[0], (11, 720))
        self.assertEqual(clicks[1], (1720, 720))
        self.assertEqual(clicks[2], (3427, 720))

    def test_ultrawide_round_trips_reference_coordinates(self):
        viewport = require_game_frame(
            np.full((1440, 3440, 3), 60, dtype=np.uint8), DisplayProfile.ULTRAWIDE,
        )
        for point in ((0, 0), (640, 360), (1279, 719), (1150, 24)):
            self.assertEqual(viewport.to_reference(*viewport.to_capture(*point)), point)

    def test_pillarboxed_16x9_inside_wide_window_is_cropped(self):
        capture = np.zeros((1440, 3440, 3), dtype=np.uint8)
        capture[:, 440:3000] = 60
        for profile in (DisplayProfile.WINDOWED, DisplayProfile.ULTRAWIDE):
            viewport, content = parse_game_frame(capture, profile)
            self.assertEqual(viewport.content_size, (2560, 1440))
            self.assertEqual(viewport.left, 440)
            self.assertEqual(viewport.frame_size, (3440, 1440))
            self.assertAlmostEqual(viewport.horizontal_scale, 1.0, places=6)
            # The frame is returned untouched; normalize() performs the only crop.
            self.assertEqual(content.shape, capture.shape)
            normalized = viewport.normalize(content)
            self.assertEqual(normalized.shape[:2], (720, 1280))
            np.testing.assert_array_equal(normalized[0, 0], capture[0, 440])
            np.testing.assert_array_equal(normalized[0, -1], capture[0, 2999])
            self.assertEqual(viewport.to_capture(0, 0), (440, 0))
            self.assertEqual(viewport.to_capture(1279, 719), (2998, 1438))
            self.assertEqual(viewport.to_reference(440, 0), (0, 0))
            self.assertEqual(viewport.to_reference(2998, 1438), (1279, 719))

    def test_pillarboxed_runtime_capture_uses_one_crop_and_raw_frame_size(self):
        capture = np.zeros((1440, 3440, 3), dtype=np.uint8)
        capture[:, 440:3000] = 60
        runtime = Runtime(self.make_context(capture, profile=DisplayProfile.WINDOWED))
        frame = runtime.capture()
        self.assertEqual(frame.shape, (720, 1280, 3))
        np.testing.assert_array_equal(frame, np.full((720, 1280, 3), 60, dtype=np.uint8))
        viewport = runtime.frame_viewport
        self.assertEqual(viewport.frame_size, (3440, 1440))
        self.assertEqual(viewport.to_capture(0, 0), (440, 0))
        self.assertEqual(viewport.to_capture(1279, 719), (2998, 1438))

    def test_macos_windowed_titlebar_is_cropped_and_click_mapped(self):
        # 1280x720 game client + 32pt macOS titlebar -> 1280x752, normalized to 1226x720.
        # Cover both dark and light themes with left traffic-light dots, top border
        # highlight, bottom separator, and centered "Petit Planet" title text.
        import cv2

        for bg, fg, border in ((34, 235, 90), (242, 30, 190)):
            capture = np.full((720, 1226, 3), 120, dtype=np.uint8)
            capture[:30, :] = bg
            capture[0, :] = border
            capture[29, :] = border
            # Left traffic-light buttons (red, yellow, green)
            capture[10:20, 14:24] = (60, 60, 240)
            capture[10:20, 34:44] = (60, 200, 240)
            capture[10:20, 54:64] = (80, 200, 80)
            # Centered title text inside [35%, 65%]
            cv2.putText(
                capture, "Petit Planet", (540, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (fg, fg, fg), 2, cv2.LINE_AA,
            )
            capture[30:, :] = np.arange(1226, dtype=np.uint8)[None, :, None]
            viewport, content = parse_game_frame(capture, DisplayProfile.WINDOWED)
            self.assertEqual(viewport.frame_size, (1226, 720))
            self.assertEqual(viewport.top, 30)
            self.assertEqual(viewport.content_size, (1226, 690))
            self.assertEqual(viewport.detected_profile, DisplayProfile.WINDOWED)
            normalized = viewport.normalize(content)
            self.assertEqual(normalized.shape[:2], (720, 1280))
            self.assertEqual(viewport.to_capture(0, 0), (0, 30))
            self.assertEqual(viewport.to_capture(1279, 719), (1225, 719))
            self.assertEqual(viewport.to_reference(0, 30), (0, 0))

    def test_non_uniform_top_scene_is_not_mistaken_for_titlebar(self):
        # Textured top scene in [0.96, 0.985] stays uncropped as plain 16:9.
        rng = np.random.default_rng(7)
        textured_1240 = rng.integers(0, 256, size=(720, 1240, 3), dtype=np.uint8)
        viewport, _ = parse_game_frame(textured_1240, DisplayProfile.WINDOWED)
        self.assertEqual(viewport.top, 0)
        self.assertEqual(viewport.content_size, (1240, 720))

        # Textured 1226x720 (outside 16:9 tolerance) must reject with GameFrameSizeError.
        textured_1226 = rng.integers(0, 256, size=(720, 1226, 3), dtype=np.uint8)
        with self.assertRaises(GameFrameSizeError):
            parse_game_frame(textured_1226, DisplayProfile.WINDOWED)

    def test_dark_scene_edges_are_not_mistaken_for_pillarbox(self):
        for bar in (500, 760):
            capture = np.full((1440, 3440, 3), 60, dtype=np.uint8)
            capture[:, :bar] = 0
            capture[:, 3440 - bar:] = 0
            viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
            self.assertEqual(viewport.left, 0)
            self.assertEqual(viewport.content_size, (3440, 1440))

    def test_one_sided_dark_region_is_scene_content_not_pillarbox(self):
        capture = np.full((1440, 3440, 3), 60, dtype=np.uint8)
        capture[:, :600] = 0
        viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
        self.assertEqual(viewport.left, 0)
        self.assertEqual(viewport.content_size, (3440, 1440))

    def test_ultrawide_is_auto_detected_under_windowed(self):
        """The configured option is a hint: the frame's own aspect decides the geometry."""
        viewport = require_game_frame(
            np.full((1440, 3440, 3), 60, dtype=np.uint8), DisplayProfile.WINDOWED,
        )
        self.assertTrue(viewport.is_ultrawide)
        self.assertEqual(viewport.detected_profile, DisplayProfile.ULTRAWIDE)

    def test_super_ultrawide_reports_an_actionable_message(self):
        """32:9 and wider stay unsupported, and say so instead of silently mis-clicking."""
        for size in ((5120, 1440), (3840, 1080)):
            with self.assertRaisesRegex(GameFrameSizeError, "32:9"):
                require_game_frame(
                    np.full((size[1], size[0], 3), 60, dtype=np.uint8), DisplayProfile.ULTRAWIDE,
                )

    def test_anisotropic_scale_squeezes_only_width(self):
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        squashed = anisotropic_scale(image, 1.0, 0.7442)
        self.assertEqual(squashed.shape[:2], (40, round(60 * 0.7442)))
        self.assertIs(anisotropic_scale(image), image)

    def test_fishing_bite_templates_follow_horizontal_squeeze(self):
        plain = fv_mod.FishingVision()
        squeezed = fv_mod.FishingVision(horizontal_scale_fn=lambda: 0.75)
        squeezed._sync_horizontal_scale()
        self.assertTrue(plain._bite_templates)
        self.assertEqual(len(plain._bite_templates), len(squeezed._bite_templates))
        for (scale, plain_tpl), (squeezed_scale, squeezed_tpl) in zip(
            plain._bite_templates, squeezed._bite_templates
        ):
            self.assertEqual(scale, squeezed_scale)
            self.assertEqual(plain_tpl.shape[0], squeezed_tpl.shape[0])
        self.assertLess(
            max(tpl.shape[1] for _, tpl in squeezed._bite_templates),
            max(tpl.shape[1] for _, tpl in plain._bite_templates),
        )

    def test_template_scale_x_recovers_horizontally_squashed_glyph(self):
        glyph = np.zeros((40, 60, 3), dtype=np.uint8)
        glyph[:, :] = (30, 30, 30)
        cv2.rectangle(glyph, (4, 4), (55, 35), (240, 240, 240), -1)
        cv2.circle(glyph, (30, 20), 9, (30, 30, 30), -1)
        squashed = cv2.resize(glyph, (round(60 * 0.7442), 40), interpolation=cv2.INTER_AREA)
        frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
        frame[300:340, 1100:1100 + squashed.shape[1]] = squashed
        crop = frame[290:350, 1090:1160]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "glyph.png"
            self.assertTrue(cv2.imwrite(str(path), glyph))
            exact = prepared_template(path).image
            shrunk = prepared_template(path, scale_x=0.7442).image
            self.assertEqual(shrunk.shape[1], round(60 * 0.7442))
            score_exact = float(cv2.matchTemplate(crop, exact, cv2.TM_CCOEFF_NORMED).max())
            score_shrunk = float(cv2.matchTemplate(crop, shrunk, cv2.TM_CCOEFF_NORMED).max())
        self.assertGreater(score_shrunk, 0.9)
        self.assertGreater(score_shrunk, score_exact + 0.05)

    def test_recognize_catch_info_scales_dialogue_roi_only_for_non_unit_vertical_scale(self):
        seen_rois: list[tuple[int, int, int, int]] = []
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _fake_ocr(*, roi, frame=None):
            seen_rois.append(tuple(roi))
            return [SimpleNamespace(text="第一次钓到了薄荷炫彩灯鱼。", box=(400, 580, 300, 24), score=0.95)]

        rt_16x9 = SimpleNamespace(capture_vertical_scale=1.0, ocr=_fake_ocr)
        info_16x9 = fv_mod.recognize_catch_info(rt_16x9, dialogue_frame=dummy_frame, live_fallback=False)
        self.assertEqual(info_16x9.name, "薄荷炫彩灯鱼")
        self.assertEqual(seen_rois[-1], fv_mod.DIALOGUE_TEXT_ROI)

        rt_16x10 = SimpleNamespace(capture_vertical_scale=0.9, ocr=_fake_ocr)
        info_16x10 = fv_mod.recognize_catch_info(rt_16x10, dialogue_frame=dummy_frame, live_fallback=False)
        self.assertEqual(info_16x10.name, "薄荷炫彩灯鱼")
        self.assertEqual(seen_rois[-1], scale_bottom_anchored_roi(fv_mod.DIALOGUE_TEXT_ROI, 0.9, pad_y=4))
        self.assertGreater(seen_rois[-1][1], fv_mod.DIALOGUE_TEXT_ROI[1])


if __name__ == "__main__":
    unittest.main()

class TestUltrawideAnchorMapping(unittest.TestCase):
    """Panels sit in the centred 16:9 band; HUD keeps its distance to the screen edge."""

    H_SCALE = 0.7442  # 3440x1440

    def test_panel_points_move_towards_the_centre(self):
        self.assertEqual(panel_x(640, self.H_SCALE), 640)
        self.assertEqual(panel_x(830, self.H_SCALE), 781)
        self.assertEqual(panel_x(326, self.H_SCALE), 406)
        # Symmetric around the centre.
        self.assertAlmostEqual(panel_x(0, self.H_SCALE) - 640, 640 - panel_x(1280, self.H_SCALE), delta=1)

    def test_hud_points_move_towards_the_nearest_edge(self):
        self.assertEqual(hud_x(0, self.H_SCALE), 0)
        self.assertEqual(hud_x(1280, self.H_SCALE), 1280)
        self.assertEqual(hud_x(1202, self.H_SCALE), 1222)
        self.assertEqual(hud_x(1222, self.H_SCALE), 1237)

    def test_mapping_is_identity_at_16x9(self):
        for x in (0, 326, 640, 830, 1222, 1280):
            self.assertEqual(panel_x(x, 1.0), x)
            self.assertEqual(hud_x(x, 1.0), x)

    def test_anchor_roi_covers_every_interpretation(self):
        # A tight panel ROI: the raw and HUD readings both miss part of the target, so the
        # union must span from the HUD reading to the panel reading.
        left, _y, width, _h = anchor_roi((830, 340, 50, 180), self.H_SCALE)
        self.assertLessEqual(left, panel_x(830, self.H_SCALE))
        self.assertGreaterEqual(left + width, panel_x(880, self.H_SCALE))
        # A generous edge ROI stays generous.
        self.assertEqual(anchor_roi((0, 0, 1280, 720), self.H_SCALE), (0, 0, 1280, 720))

    def test_panel_and_hud_roi_disagree_but_anchor_roi_is_a_superset(self):
        roi = (1202, 640, 44, 55)
        panel = panel_roi(roi, self.H_SCALE)
        hud = hud_roi(roi, self.H_SCALE)
        self.assertNotEqual(panel[0], hud[0])
        merged = anchor_roi(roi, self.H_SCALE)
        for candidate in (roi, panel, hud):
            self.assertLessEqual(merged[0], candidate[0])
            self.assertGreaterEqual(merged[0] + merged[2], candidate[0] + candidate[2])

    def test_hardcoded_clicks_use_the_right_anchor(self):
        clicks: list[tuple[int, int]] = []

        class _Runtime:
            frame_viewport = None

            def click(self, x, y, *, post_delay=0.45):
                clicks.append((x, y))
                return True

        runtime = _Runtime()
        runtime.frame_viewport = require_game_frame(
            np.full((1440, 3440, 3), 60, dtype=np.uint8), DisplayProfile.ULTRAWIDE,
        )
        # The phone's mail icon: centred panel, so it sits at 1176 in the capture, not 989.
        self.assertTrue(click_panel(runtime, 368, 615))
        self.assertEqual(clicks[-1], (panel_x(368, runtime.frame_viewport.horizontal_scale), 615))
        # The top-right close X: edge-anchored, so it moves outwards.
        self.assertTrue(click_hud(runtime, 1222, 40))
        self.assertEqual(clicks[-1], (hud_x(1222, runtime.frame_viewport.horizontal_scale), 40))

    def test_search_roi_expands_only_on_ultrawide(self):
        runtime = Runtime.__new__(Runtime)
        runtime.frame_viewport = require_game_frame(
            np.full((1440, 3440, 3), 60, dtype=np.uint8), DisplayProfile.ULTRAWIDE,
        )
        expanded = runtime._search_roi((830, 340, 50, 180), "auto")
        self.assertLess(expanded[0], 830)
        self.assertEqual(runtime._search_roi((830, 340, 50, 180), "world"), [830, 340, 50, 180])

        runtime.frame_viewport = None
        self.assertEqual(runtime._search_roi((830, 340, 50, 180), "auto"), [830, 340, 50, 180])


class TestDisplayConfigIsReadOnly(unittest.TestCase):
    """The agent reads the option the app saved; it never rewrites it during recognition."""

    def test_capture_does_not_adopt_or_persist_a_different_profile(self):
        manifest = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        option = manifest["option"]["GameDisplayProfile"]
        case = next(item for item in option["cases"] if item["name"] == DisplayProfile.WINDOWED)
        nodes = {
            name: {"action": {"type": "Custom", "param": override}}
            for name, override in case["pipeline_override"].items()
        }
        capture = np.full((1440, 3440, 3), 60, dtype=np.uint8)
        job = Mock(succeeded=True)
        job.wait.return_value = job
        context = SimpleNamespace(
            get_node_data=nodes.get,
            tasker=SimpleNamespace(
                controller=SimpleNamespace(
                    post_screencap=Mock(return_value=job),
                    cached_image=capture,
                    post_click=Mock(return_value=job),
                ),
                stopping=False,
            ),
        )
        runtime = Runtime(context)
        runtime.capture()
        self.assertEqual(runtime.display_profile, DisplayProfile.WINDOWED)
        self.assertEqual(runtime.frame_viewport.detected_profile, DisplayProfile.ULTRAWIDE)
        self.assertFalse(hasattr(runtime, "_sync_display_profile"))

class TestUltrawideEndToEnd(unittest.TestCase):
    """Render reference UI into a 21:9 capture using its real anchor.

    The bottom-right cooking controls are pinned to the right screen edge, not to a
    centred 16:9 band. A detector that maps them as a centred panel looks ~160px too
    far left and never sees the button.
    """

    UI_SCALE = 2.0  # 3440x1440
    WIDTH = 3440

    def _capture_from_reference(self, reference: np.ndarray) -> np.ndarray:
        """World/centre content test helper: paste the reference into the centred band."""
        band = round(1280 * self.UI_SCALE)
        left = (self.WIDTH - band) // 2
        capture = np.full((1440, self.WIDTH, 3), (40, 44, 48), dtype=np.uint8)
        capture[:, left:left + band] = cv2.resize(
            reference, (band, 1440), interpolation=cv2.INTER_CUBIC
        )
        return capture

    def _capture_right_edge(self, reference_patch: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """Paste a reference patch at its distance from the right edge, scaled by height."""
        capture = np.full((1440, self.WIDTH, 3), (40, 44, 48), dtype=np.uint8)
        patch = cv2.resize(
            reference_patch,
            (round(reference_patch.shape[1] * self.UI_SCALE),
             round(reference_patch.shape[0] * self.UI_SCALE)),
            interpolation=cv2.INTER_CUBIC,
        )
        right = round(self.WIDTH - (1280 - (x0 + reference_patch.shape[1])) * self.UI_SCALE)
        left = right - patch.shape[1]
        top = round(y0 * self.UI_SCALE)
        capture[top:top + patch.shape[0], left:right] = patch
        return capture

    def test_cook_start_button_is_detected_and_clicked_at_the_right_pixel(self):
        from obsyc.agent.cooking.vision import CookingVision
        from obsyc.agent.cooking.vision.buttons import COOK_START_BTN_ROI

        template = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "cooking" / "cook_start_btn.png"), np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(template)
        bx, by, bw, bh = COOK_START_BTN_ROI
        x0 = bx + (bw - template.shape[1]) // 2
        y0 = by + (bh - template.shape[0]) // 2
        true_centre = (x0 + template.shape[1] // 2, y0 + template.shape[0] // 2)

        capture = self._capture_right_edge(template, x0, y0)
        viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
        normalized = viewport.normalize(capture)

        # Without squeeze compensation the squeezed glyph no longer matches.
        self.assertIsNone(CookingVision(horizontal_scale_fn=lambda: 1.0).detect_cook_button(normalized))

        hit = CookingVision(
            horizontal_scale_fn=lambda: viewport.horizontal_scale
        ).detect_cook_button(normalized)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.kind, "start")
        self.assertTrue(hit.enabled)
        self.assertGreater(hit.score, 0.9)
        # The click maps back onto the button in the real capture, to the pixel.
        expected = (
            self.WIDTH - (1280 - true_centre[0]) * self.UI_SCALE,
            true_centre[1] * self.UI_SCALE,
        )
        clicked = viewport.to_capture(*hit.click_point)
        self.assertAlmostEqual(clicked[0], expected[0], delta=2)
        self.assertAlmostEqual(clicked[1], expected[1], delta=2)

    def test_idle_rod_icon_is_matched_inside_the_mapped_hud_roi(self):
        from obsyc.agent.fishing_vision import (
            FishingVision, ROD_ACTION_CC_THRESHOLD, ROD_ACTION_ROI,
        )

        icon = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "fishing" / "rod_action_icon.png"), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        self.assertIsNotNone(icon)
        rx, ry, rw, rh = ROD_ACTION_ROI
        x0 = rx + (rw - icon.shape[1]) // 2
        y0 = ry + (rh - icon.shape[0]) // 2
        capture = self._capture_right_edge(np.repeat(icon[:, :, None], 3, axis=2), x0, y0)
        viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
        normalized = viewport.normalize(capture)

        scaled = FishingVision(horizontal_scale_fn=lambda: viewport.horizontal_scale)
        self.assertGreaterEqual(scaled.rod_action_score(normalized), ROD_ACTION_CC_THRESHOLD)
        # Without the ROI/ template squeeze the icon sits outside the raw 16:9 ROI.
        unscaled = FishingVision(horizontal_scale_fn=lambda: 1.0)
        self.assertLess(unscaled.rod_action_score(normalized), ROD_ACTION_CC_THRESHOLD)

    def test_pickup_prompt_is_found_in_the_centred_band(self):
        from obsyc.agent.action.assist.pickup_prompt import INTERACT_F_ROI, PICKUP_PILL_X, PICKUP_PILL_W, PickupDetector

        f_tpl = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "exploration" / "interact_f.png"), np.uint8),
            cv2.IMREAD_COLOR,
        )
        pill_tpl = cv2.imdecode(
            np.fromfile(str(ROOT / "resource" / "image" / "exploration" / "pickup_text.png"), np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(f_tpl)
        self.assertIsNotNone(pill_tpl)
        reference = np.full((720, 1280, 3), (46, 92, 117), dtype=np.uint8)
        fx, fy0, _fw, _fh = INTERACT_F_ROI
        reference[360:360 + f_tpl.shape[0], fx:fx + f_tpl.shape[1]] = f_tpl
        # The pill is matched in a band around the `[F]` badge's detected centre.
        pill_y = fy0 + 20 + f_tpl.shape[0] // 2 - 17
        reference[pill_y:pill_y + pill_tpl.shape[0], PICKUP_PILL_X:PICKUP_PILL_X + pill_tpl.shape[1]] = pill_tpl
        del PICKUP_PILL_W

        baseline = PickupDetector(horizontal_scale_fn=lambda: 1.0)
        self.assertIsNotNone(baseline.detect(reference))

        capture = self._capture_from_reference(reference)
        viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
        normalized = viewport.normalize(capture)
        squeezed = PickupDetector(horizontal_scale_fn=lambda: viewport.horizontal_scale)
        hit = squeezed.detect(normalized)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.label, "拾取")

    def test_new_fish_dialogue_bubble_is_detected_in_the_centred_band(self):
        """The cream new-catch bubble is a centred panel: 21:9 squeezes it towards the centre."""
        base = DialogueDetector()
        if not base.ready or base._quote_template is None:
            self.skipTest("dialogue templates missing")
        cases = [
            ("typing", dict()),
            ("teardrop", dict(arrow_name="continue_cream.png")),
            ("waiting", dict(waiting_dots=True)),
            ("choice", dict(choice_pill=True)),
        ]
        for expected_kind, kwargs in cases:
            frame_16x9 = TestDisplayProfiles._compose_dialogue_16x9(base, **kwargs)
            capture = self._capture_from_reference(frame_16x9)
            viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
            normalized = viewport.normalize(capture)
            detector = DialogueDetector(
                vertical_scale_fn=lambda: viewport.vertical_scale,
                horizontal_scale_fn=lambda: viewport.horizontal_scale,
            )
            hit = detector.detect(normalized, include_waiting=True)
            self.assertIsNotNone(hit, f"expected {expected_kind} hit on 21:9")
            assert hit is not None
            self.assertEqual(hit.kind, expected_kind)
            if expected_kind == "waiting":
                self.assertIsNone(detector.detect(normalized, include_waiting=False))
            self.assertTrue(detector.has_bubble_body(normalized))

    def test_catch_dialogue_ocr_uses_the_centred_panel_roi_on_ultrawide(self):
        h_scale = 0.7442
        seen: list[tuple[tuple[int, int, int, int], str]] = []

        def ocr(*, roi, frame=None, anchor="auto"):
            del frame
            seen.append((tuple(roi), anchor))
            rx, ry, _rw, _rh = roi
            return [SimpleNamespace(text="第一次钓到了薄荷炫彩灯鱼。", box=(rx + 20, ry + 10, 260, 24), score=0.95)]

        runtime = SimpleNamespace(
            capture_vertical_scale=1.0,
            capture_horizontal_scale=h_scale,
            frame_viewport=_viewport_for_hs(h_scale),
            ocr=ocr,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        info = fv_mod.recognize_catch_info(runtime, dialogue_frame=frame, live_fallback=False)
        self.assertEqual(info.name, "薄荷炫彩灯鱼")
        expected_roi = panel_roi(
            scale_bottom_anchored_roi(fv_mod.DIALOGUE_TEXT_ROI, 1.0, pad_y=4),
            h_scale,
        )
        self.assertEqual(seen[-1], (expected_roi, "world"))

    def test_catch_toast_score_and_rarity_use_hud_anchor_on_ultrawide(self):
        ref = np.full((720, 1280, 3), 180, dtype=np.uint8)
        ref[388:434, 66:260] = (35, 35, 35)
        for row in range(400, 422, 2):
            ref[row, 72:160] = (248, 248, 248)
        cv2.circle(ref, (43, 411), 20, (60, 166, 207), -1)
        cv2.circle(ref, (43, 411), 20, (250, 250, 250), 2)
        cv2.circle(ref, (43, 411), 10, (20, 20, 20), 2)
        cv2.line(ref, (35, 405), (51, 417), (255, 255, 255), 2)
        cv2.line(ref, (51, 405), (35, 417), (255, 255, 255), 2)
        self.assertGreater(fv_mod.score_catch_toast_frame(ref), 0.0)
        self.assertEqual(fv_mod.classify_catch_toast_rarity(ref)[0], "gold")

        # Left-side toast keeps its distance to the left screen edge on 21:9.
        patch = ref[370:470, 0:320]
        big = cv2.resize(
            patch,
            (round(320 * self.UI_SCALE), round(100 * self.UI_SCALE)),
            interpolation=cv2.INTER_CUBIC,
        )
        capture = np.full((1440, self.WIDTH, 3), 180, dtype=np.uint8)
        top = round(370 * self.UI_SCALE)
        capture[top:top + big.shape[0], 0:big.shape[1]] = big
        viewport, _ = parse_game_frame(capture, DisplayProfile.ULTRAWIDE)
        normalized = viewport.normalize(capture)
        self.assertNotEqual(fv_mod.classify_catch_toast_rarity(normalized)[0], "gold")
        self.assertGreater(
            fv_mod.score_catch_toast_frame(normalized, horizontal_scale=viewport.horizontal_scale),
            0.0,
        )
        self.assertEqual(
            fv_mod.classify_catch_toast_rarity(normalized, horizontal_scale=viewport.horizontal_scale)[0],
            "gold",
        )





class TestCoastalPatrolUltrawide(unittest.TestCase):
    """21:9 coastal patrol maps the centred 16:9 band back to the reference view."""

    H_SCALE = 1280 / 3440 * 1440 / 720  # 3440x1440 normalized squeeze

    def _squeeze(self, reference: np.ndarray, *, side_bgr: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
        h, w = reference.shape[:2]
        band_w = max(1, int(round(w * self.H_SCALE)))
        x0 = (w - band_w) // 2
        frame = np.empty_like(reference)
        frame[:, :] = side_bgr
        frame[:, x0:x0 + band_w] = cv2.resize(reference, (band_w, h), interpolation=cv2.INTER_AREA)
        return frame

    @staticmethod
    def _textured_reference() -> np.ndarray:
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
        return cv2.resize(base, (1280, 720), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _smooth_reference() -> np.ndarray:
        yy, xx = np.mgrid[0:720, 0:1280]
        ref = np.zeros((720, 1280, 3), dtype=np.uint8)
        ref[:, :, 0] = (80 + 60 * np.sin(xx / 90.0)).astype(np.uint8)
        ref[:, :, 1] = (100 + 50 * np.cos(yy / 70.0)).astype(np.uint8)
        ref[:, :, 2] = (120 + 40 * np.sin((xx + yy) / 120.0)).astype(np.uint8)
        cv2.rectangle(ref, (200, 180), (520, 520), (30, 90, 150), -1)
        cv2.circle(ref, (900, 360), 140, (200, 180, 120), -1)
        return ref

    def test_coastal_reference_frame_restores_the_centred_16x9_band(self) -> None:
        from obsyc.agent.coastal_vision import coastal_reference_frame

        reference = self._smooth_reference()
        squeezed = self._squeeze(reference)
        restored = coastal_reference_frame(squeezed, self.H_SCALE)
        assert restored is not None
        self.assertEqual(restored.shape, (720, 1280, 3))
        self.assertLess(float(np.mean(np.abs(restored.astype(np.float32) - reference.astype(np.float32)))), 1.0)
        self.assertNotEqual(tuple(int(v) for v in restored[0, 0]), (0, 0, 255))
        self.assertIs(coastal_reference_frame(squeezed, 1.0), squeezed)
        self.assertIsNone(coastal_reference_frame(None, self.H_SCALE))

    def test_coastal_vision_segmentation_and_offline_detectors_use_reference_view_on_ultrawide(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        # Ocean on the left half, sand on the right half (reference view coordinates).
        scene = np.zeros((720, 1280, 3), dtype=np.uint8)
        scene[:, :640] = (150, 110, 40)
        scene[:, 640:] = (120, 170, 210)
        squeezed_scene = self._squeeze(scene)

        mask_ref = cv_mod.segment_open_ocean(scene, use_ai=False)
        mask_sq = cv_mod.segment_open_ocean(squeezed_scene, use_ai=False, horizontal_scale=self.H_SCALE)
        self.assertEqual(mask_sq.shape, (720, 1280))
        self.assertGreater(int(np.count_nonzero(mask_sq)), 400000)
        self.assertLess(float(np.mean(mask_sq != mask_ref)), 0.01)
        # The ocean occupies the left half of the reference view, not a squeezed 476px band.
        self.assertGreater(float(np.mean(mask_sq[:, :500] > 0)), 0.9)
        self.assertLess(float(np.mean(mask_sq[:, 800:] > 0)), 0.1)

        surf_ref = cv_mod.extend_ocean_with_surf(scene, mask_ref)
        surf_sq = cv_mod.extend_ocean_with_surf(squeezed_scene, mask_sq, horizontal_scale=self.H_SCALE)
        self.assertLess(float(np.mean(surf_sq != surf_ref)), 0.01)

        # Scene motion and shore ORB features match the reference view exactly.
        prev = self._textured_reference()
        curr = np.roll(prev, 12, axis=0)
        prev_sq, curr_sq = self._squeeze(prev), self._squeeze(curr)
        restored_prev = cv_mod.coastal_reference_frame(prev_sq, self.H_SCALE)
        restored_curr = cv_mod.coastal_reference_frame(curr_sq, self.H_SCALE)
        self.assertEqual(
            round(
                cv_mod.coastal_scene_motion(
                    prev_sq, curr_sq, ocean_side="left", ocean_mask=mask_ref, horizontal_scale=self.H_SCALE,
                ),
                6,
            ),
            round(
                cv_mod.coastal_scene_motion(
                    restored_prev, restored_curr, ocean_side="left", ocean_mask=mask_ref,
                ),
                6,
            ),
        )
        feat_sq = cv_mod.extract_shore_features(prev_sq, ocean_mask=mask_ref, horizontal_scale=self.H_SCALE)
        feat_ref = cv_mod.extract_shore_features(restored_prev, ocean_mask=mask_ref)
        self.assertGreater(len(feat_sq.keypoints), 50)
        self.assertEqual(len(feat_sq.keypoints), len(feat_ref.keypoints))
        assert feat_sq.descriptors is not None and feat_ref.descriptors is not None
        self.assertTrue(np.array_equal(feat_sq.descriptors, feat_ref.descriptors))

        class _RecordingFishDetector:
            def __init__(self) -> None:
                self.seen: np.ndarray | None = None

            def detect(self, bgr: np.ndarray, **_kwargs: object) -> list[object]:
                self.seen = bgr.copy()
                return []

        fish_ai = _RecordingFishDetector()
        with unittest.mock.patch.object(cv_mod, "get_fish_detector", return_value=fish_ai):
            cv_mod.detect_fish_shadows(
                squeezed_scene,
                ocean_mask=mask_ref,
                tracker=cv_mod.CoastalAdaptiveTracker(),
                horizontal_scale=self.H_SCALE,
            )
        assert fish_ai.seen is not None
        self.assertTrue(np.array_equal(fish_ai.seen, cv_mod.coastal_reference_frame(squeezed_scene, self.H_SCALE)))

        # Cast reticle rendered in the reference view is found at the same reference coords.
        reticle_frame = np.full((720, 1280, 3), (78, 105, 134), dtype=np.uint8)
        color = (25, 15, 242)
        cv2.ellipse(reticle_frame, (220, 630), (44, 36), 0, 0, 360, color, 5)
        cv2.line(reticle_frame, (215, 626), (225, 634), color, 2)
        cv2.line(reticle_frame, (225, 626), (215, 634), color, 2)
        vision = cv_mod.CoastalVision()
        found = vision.detect_cast_reticle(self._squeeze(reticle_frame), horizontal_scale=self.H_SCALE)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.state, "red")
        self.assertAlmostEqual(found.cx, 220, delta=4)
        self.assertAlmostEqual(found.cy, 630, delta=4)

        class _RecordingCoastal:
            def __init__(self) -> None:
                self.kwargs: dict[str, object] = {}

            def detect_cast_reticle(self, _bgr: np.ndarray, **kwargs: object) -> None:
                self.kwargs = kwargs
                return None

        recorder = _RecordingCoastal()
        runtime = SimpleNamespace(capture_vertical_scale=1.0)
        cv_mod.detect_runtime_reticle(
            recorder, runtime, self._squeeze(reticle_frame), horizontal_scale=self.H_SCALE,
        )
        self.assertAlmostEqual(float(recorder.kwargs["horizontal_scale"]), self.H_SCALE, places=6)

    def test_aim_and_cast_reticle_forwards_ultrawide_scale_and_reference_coords(self) -> None:
        from obsyc.agent import coastal_vision as cv_mod

        frame = self._squeeze(self._textured_reference())
        clock = [0.0]

        class _RecordingCoastal:
            def __init__(self) -> None:
                self.kwargs: dict[str, object] = {}

            def detect_cast_reticle(self, _bgr: np.ndarray, **kwargs: object):
                self.kwargs = kwargs
                return cv_mod.CastReticle("hit", 400, 300, 0.95, 0.97, 0, 195)

        coastal = _RecordingCoastal()
        fish = cv_mod.FishShadow(400, 300, 400, 82, (380, 285, 40, 30), 180, False, "ai_fish")
        runtime = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture_horizontal_scale=self.H_SCALE,
            capture=lambda: frame,
            sleep=lambda sec: clock.__setitem__(0, clock[0] + sec),
            find_text=lambda *_a, **_kw: None,
            log=lambda *_a, **_kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        with (
            unittest.mock.patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            unittest.mock.patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
            unittest.mock.patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = cv_mod.aim_and_cast_reticle(
                runtime,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=fish,
                ocean_side="left",
                fish_detector=lambda _f: [fish],
                horizontal_scale=self.H_SCALE,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(result.drop_xy, (400, 300))
        self.assertAlmostEqual(float(coastal.kwargs["horizontal_scale"]), self.H_SCALE, places=6)

    def test_coastal_fishing_walk_forwards_ultrawide_scale_to_vision(self) -> None:
        from obsyc.agent.action import coastal_fishing as cf_mod
        from obsyc.agent.action.coastal_patrol import movement as movement_mod
        from obsyc.agent.game_keys import Binding

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        adapter = SimpleNamespace(
            bindings={"forward": Binding("key", ord("W"))},
            _down=lambda _b: None,
            _up=lambda _b: None,
        )
        for hs, expect_kwarg in ((self.H_SCALE, True), (1.0, False)):
            with self.subTest(horizontal_scale=hs):
                runtime = SimpleNamespace(
                    stopped=False,
                    capture_horizontal_scale=hs,
                    frame_viewport=_viewport_for_hs(hs),
                    capture=lambda: frame,
                    sleep=lambda _s: None,
                    log=lambda *_a, **_kw: None,
                )
                calls: dict[str, list[dict[str, object]]] = {}

                def _record(name: str, result: object):
                    def _fn(*_a, **kwargs: object) -> object:
                        calls.setdefault(name, []).append(kwargs)
                        return result

                    return _fn

                with (
                    unittest.mock.patch.object(movement_mod, "segment_coastal_scene", side_effect=_record("seg", (mask, None))),
                    unittest.mock.patch.object(movement_mod, "extend_ocean_with_surf", side_effect=_record("ext", mask)),
                    unittest.mock.patch.object(movement_mod, "coastal_scene_motion", side_effect=_record("mot", 12.0)),
                ):
                    result = cf_mod.CoastalFishingAction._walk_guarded(
                        runtime,
                        adapter,
                        ("forward",),
                        0.05,
                        ocean_side="left",
                        stop_on_shore_lane=True,
                        min_ocean_ratio=0.0,
                        step_s=0.05,
                        tracker=cf_mod.CoastalAdaptiveTracker(),
                    )
                self.assertEqual(result, "done")
                for name in ("seg", "ext", "mot"):
                    self.assertTrue(calls.get(name))
                    recorded = calls[name][0]
                    if expect_kwarg:
                        self.assertAlmostEqual(float(recorded["horizontal_scale"]), self.H_SCALE, places=6)
                    else:
                        self.assertNotIn("horizontal_scale", recorded)

    def test_coastal_fishing_reads_ultrawide_scale_only_after_first_capture(self) -> None:
        """Runtime starts with no viewport; the first 21:9 capture must flip the scale for vision."""
        from obsyc.agent.action import coastal_fishing as cf_mod
        from obsyc.agent.action.coastal_patrol import movement as movement_mod
        from obsyc.agent.game_keys import Binding

        hs = self.H_SCALE
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        adapter = SimpleNamespace(
            bindings={"forward": Binding("key", ord("W"))},
            _down=lambda _b: None,
            _up=lambda _b: None,
        )

        class _Runtime:
            stopped = False
            capture_horizontal_scale = 1.0
            frame_viewport = None

            def capture(self):
                if self.frame_viewport is None:
                    self.frame_viewport = _viewport_for_hs(hs)
                    self.capture_horizontal_scale = hs
                return frame

            def sleep(self, _s: float) -> None:
                return None

            def log(self, *_a: object, **_kw: object) -> None:
                return None

        runtime = _Runtime()
        recorded: list[dict[str, object]] = []

        def _record(*_a: object, **kwargs: object) -> tuple[np.ndarray, None]:
            recorded.append(kwargs)
            return (mask, None)

        with unittest.mock.patch.object(movement_mod, "segment_coastal_scene", side_effect=_record):
            result = cf_mod.CoastalFishingAction._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                0.05,
                ocean_side="left",
                stop_on_shore_lane=True,
                min_ocean_ratio=0.0,
                step_s=0.05,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(result, "done")
        self.assertTrue(recorded)
        self.assertAlmostEqual(float(recorded[0]["horizontal_scale"]), hs, places=6)

    def test_coastal_pier_pose_forwards_ultrawide_scale_to_bev_extractor(self) -> None:
        from obsyc.agent import coastal_pier_pose as pp_mod

        localizer = pp_mod.CoastalPierLocalizer()
        localizer._atlas = pp_mod._LoadedPierAtlas(
            h_ipm=np.eye(3, dtype=np.float32),
            p_be=(0.0, 0.0),
            bev_size=(1280, 720),
            keyframes=(),
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with unittest.mock.patch.object(localizer, "_extract_bev_features", return_value=None) as extract:
            pose, anchor = localizer.estimate_pose_tracked(
                frame, ocean_side="left", horizontal_scale=self.H_SCALE,
            )
        self.assertEqual((pose, anchor), (None, None))
        self.assertAlmostEqual(float(extract.call_args.kwargs["horizontal_scale"]), self.H_SCALE, places=6)

        with unittest.mock.patch.object(localizer, "estimate_pose_tracked", return_value=(None, None)) as tracked:
            localizer.estimate_pose(frame, ocean_side="left", horizontal_scale=self.H_SCALE)
        self.assertAlmostEqual(float(tracked.call_args.kwargs["horizontal_scale"]), self.H_SCALE, places=6)

    def test_map_return_coast_checker_and_sweep_use_ultrawide_reference_view(self) -> None:
        from obsyc.agent.navigation import map_return as mr_mod

        reference = np.zeros((720, 1280, 3), dtype=np.uint8)
        reference[:, :640] = (150, 110, 40)
        reference[:, 640:] = (120, 170, 210)
        # Bright sky-like side bars that would falsely filter the ocean mask if not cropped out.
        squeezed = self._squeeze(reference, side_bgr=(235, 210, 180))
        mask = np.zeros((720, 1280), dtype=np.uint8)
        mask[:, :640] = 255

        aligned = mr_mod.make_coast_visible_checker(
            lambda _f: mask,
            min_lower_ratio=0.45,
            confirm_frames=1,
            horizontal_scale=self.H_SCALE,
        )
        unaligned = mr_mod.make_coast_visible_checker(
            lambda _f: mask,
            min_lower_ratio=0.45,
            confirm_frames=1,
        )
        self.assertTrue(aligned(squeezed))
        self.assertFalse(unaligned(squeezed))

        calls: list[dict[str, object]] = []
        runtime = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: squeezed,
            sleep=lambda _s: None,
        )
        with (
            unittest.mock.patch.object(mr_mod, "relative_camera"),
            unittest.mock.patch(
                "obsyc.agent.coastal_vision.extend_ocean_with_surf",
                side_effect=lambda *_a, **kwargs: (calls.append(kwargs), mask)[1],
            ),
            unittest.mock.patch("obsyc.agent.coastal_vision.detect_ocean_side", return_value="left"),
        ):
            side = mr_mod._scan_arrival_ocean_side(
                runtime,
                ocean_fn=lambda _f: mask,
                bearing=None,
                delta_deg=None,
                px_per_deg=None,
                horizontal_scale=self.H_SCALE,
            )
        self.assertEqual(side, "left")
        self.assertTrue(calls)
        self.assertAlmostEqual(float(calls[0]["horizontal_scale"]), self.H_SCALE, places=6)


class TestRadiantHarvestUltrawide(unittest.TestCase):
    """21:9 resident harvest radiant/toast recognition maps HUD and panel ROIs correctly."""

    H_SCALE = 1280 / 3440 * 1440 / 720

    def _squeeze_hud_left(self, reference: np.ndarray) -> np.ndarray:
        h, w = reference.shape[:2]
        band_w = max(1, int(round(w * self.H_SCALE)))
        frame = np.full((h, w, 3), 180, dtype=np.uint8)
        frame[:, :band_w] = cv2.resize(reference, (band_w, h), interpolation=cv2.INTER_AREA)
        return frame

    def _squeeze_centre(self, reference: np.ndarray) -> np.ndarray:
        h, w = reference.shape[:2]
        band_w = max(1, int(round(w * self.H_SCALE)))
        x0 = (w - band_w) // 2
        frame = np.full((h, w, 3), (60, 90, 70), dtype=np.uint8)
        frame[:, x0 : x0 + band_w] = cv2.resize(reference, (band_w, h), interpolation=cv2.INTER_AREA)
        return frame

    @staticmethod
    def _toast_frame() -> np.ndarray:
        frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
        frame[388:434, 66:260] = (35, 35, 35)
        for row in range(400, 422, 2):
            frame[row, 72:160] = (248, 248, 248)
        cv2.circle(frame, (43, 411), 20, (200, 120, 190), -1)
        cv2.circle(frame, (43, 411), 20, (250, 250, 250), 2)
        cv2.circle(frame, (43, 411), 10, (20, 20, 20), 2)
        cv2.line(frame, (35, 405), (51, 417), (255, 255, 255), 2)
        cv2.line(frame, (51, 405), (35, 417), (255, 255, 255), 2)
        return frame

    def test_friend_toast_pixel_filter_survives_ultrawide_squeeze(self) -> None:
        from obsyc.agent.fishing_vision import is_friend_catch_toast
        from tests.test_harvest_stats import _make_friend_toast_frame, _make_toast_frame

        friend_ref = _make_friend_toast_frame(text_variant=0, bottom_friend=True, upper_row=False)
        self_ref = _make_toast_frame(text_variant=0, upper_row=False)
        friend_squeezed = self._squeeze_hud_left(friend_ref)
        self_squeezed = self._squeeze_hud_left(self_ref)

        self.assertTrue(is_friend_catch_toast(friend_ref, center_y=411))
        self.assertFalse(is_friend_catch_toast(self_squeezed, horizontal_scale=self.H_SCALE))
        self.assertTrue(
            is_friend_catch_toast(friend_squeezed, center_y=411, horizontal_scale=self.H_SCALE)
        )

    def test_friend_subline_check_uses_mapped_hud_roi_on_ultrawide(self) -> None:
        from obsyc.agent.fishing_vision import (
            CATCH_TOAST_BOTTOM_ROW_MIN_Y,
            CATCH_TOAST_ROI,
            CATCH_TOAST_BOTTOM_BADGE_CY,
            has_friend_subline_in_toast_slot,
        )
        from obsyc.agent.game_view import hud_roi

        hs = self.H_SCALE
        mapped_roi = hud_roi(CATCH_TOAST_ROI, hs)
        # Short friend sub-line at squeezed x=52 (centre 57) is left of the reference ROI x=64.
        hits = [
            SimpleNamespace(text="草莓蟹", box=(52, 394, 10, 15), score=0.96),
            SimpleNamespace(text="AdminFriend", box=(52, 416, 10, 10), score=0.45),
        ]
        kwargs = dict(
            slot_y_min=CATCH_TOAST_BOTTOM_ROW_MIN_Y,
            slot_y_max=460,
            slot_cy=CATCH_TOAST_BOTTOM_BADGE_CY,
        )
        self.assertTrue(has_friend_subline_in_toast_slot(hits, roi=mapped_roi, **kwargs))
        self.assertFalse(has_friend_subline_in_toast_slot(hits, roi=CATCH_TOAST_ROI, **kwargs))

    def test_harvest_toast_radiant_and_rarity_are_detected_on_ultrawide(self) -> None:
        from obsyc.agent.action.assist.harvest_vision import ResidentHarvestWatcher, _compute_toast_text_mask
        from obsyc.agent.fishing_vision import CATCH_TOAST_STACK_ROI

        frame = self._toast_frame()
        squeezed = self._squeeze_hud_left(frame)

        class _Hit:
            def __init__(self, text: str, box: tuple[int, int, int, int], score: float = 0.99) -> None:
                self.text = text
                self.box = box
                self.score = score

        hs = self.H_SCALE

        class _Runtime:
            capture_vertical_scale = 1.0
            frame_viewport = _viewport_for_hs(hs)

            def __init__(self) -> None:
                self.capture_horizontal_scale = hs
                self.calls: list[tuple[tuple[int, int, int, int], str]] = []

            def ocr(self, *, roi, frame=None, anchor="auto"):
                del frame
                self.calls.append((tuple(int(v) for v in roi), anchor))
                # OCR boxes are reported in normalized 1280x720 coordinates.
                return [_Hit("草莓蟹（焕彩）", (52, 398, 90, 24))]

        runtime = _Runtime()
        watcher = ResidentHarvestWatcher()
        observations = watcher.observe_toast(runtime, squeezed, 1.0)
        self.assertEqual(len(observations), 1)
        obs = observations[0]
        self.assertEqual(obs.name, "草莓蟹")
        self.assertTrue(obs.is_radiant)
        # Rarity survives the 21:9 squeeze instead of degrading to "unknown".
        self.assertEqual(obs.rarity, "purple")
        self.assertEqual(runtime.calls, [(tuple(CATCH_TOAST_STACK_ROI), "hud")])
        mask = _compute_toast_text_mask(squeezed, horizontal_scale=self.H_SCALE)
        assert mask is not None
        self.assertGreater(int(np.count_nonzero(mask)), 0)

    def test_harvest_dialogue_radiant_uses_centred_panel_roi_on_ultrawide(self) -> None:
        from obsyc.agent.action.assist.harvest_vision import ResidentHarvestWatcher
        from obsyc.agent.fishing_vision import DIALOGUE_TEXT_ROI

        class _Hit:
            def __init__(self, text: str, box: tuple[int, int, int, int], score: float = 0.99) -> None:
                self.text = text
                self.box = box
                self.score = score

        expected_roi = panel_roi(
            scale_bottom_anchored_roi(DIALOGUE_TEXT_ROI, 1.0, pad_y=4),
            self.H_SCALE,
        )

        hs = self.H_SCALE

        class _Runtime:
            capture_vertical_scale = 1.0
            capture_horizontal_scale = hs
            frame_viewport = _viewport_for_hs(hs)

            def __init__(self) -> None:
                self.calls: list[tuple[tuple[int, int, int, int], str]] = []

            def ocr(self, *, roi, frame=None, anchor="auto"):
                del frame
                self.calls.append((tuple(int(v) for v in roi), anchor))
                return [_Hit("钓到了难得一见的月亮鱼的焕彩个体！", (439, 560, 300, 30))]

        runtime = _Runtime()
        watcher = ResidentHarvestWatcher()
        event = watcher.observe_dialogue(runtime, np.zeros((720, 1280, 3), dtype=np.uint8), 1.0)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.observation.name, "月亮鱼")
        self.assertTrue(event.observation.is_radiant)
        self.assertEqual(event.observation.source, "dialogue")
        self.assertEqual(runtime.calls, [(expected_roi, "world")])

    def test_bubble_text_sig_uses_centred_panel_roi_on_ultrawide(self) -> None:
        def _bubble(rows: list[tuple[int, int]]) -> np.ndarray:
            frame = np.full((720, 1280, 3), (60, 90, 70), dtype=np.uint8)
            frame[520:685, 350:938] = (212, 234, 236)
            for idx, (x0, x1) in enumerate(rows):
                y = 570 + idx * 28
                frame[y : y + 14, x0:x1] = (55, 65, 80)
            return frame

        one_line = _bubble([(420, 760)])
        two_lines = _bubble([(420, 640), (640, 780)])
        ref_sig = read_bubble(one_line, 1.0)
        sq_one = self._squeeze_centre(one_line)
        sq_two = self._squeeze_centre(two_lines)
        sig_one = read_bubble(sq_one, 1.0, horizontal_scale=self.H_SCALE)
        sig_two = read_bubble(sq_two, 1.0, horizontal_scale=self.H_SCALE)
        # Without panel mapping the side world bars dominate the ink bbox (full 530x128 ROI).
        unmapped = read_bubble(sq_one, 1.0)
        assert ref_sig is not None and sig_one is not None and sig_two is not None and unmapped is not None
        self.assertEqual((unmapped.width, unmapped.height), (530, 128))
        self.assertAlmostEqual(sig_one.width, ref_sig.width * self.H_SCALE, delta=4)
        self.assertEqual(sig_one.height, ref_sig.height)
        self.assertTrue(is_other_text(sig_one, sig_two))
        self.assertFalse(is_other_text(sig_one, sig_one))
