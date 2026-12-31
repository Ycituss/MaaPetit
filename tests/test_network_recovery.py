from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.daily.ui import GameUI
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.game_view import GameViewport, hud_roi, panel_x
from obsyc.agent.network_recovery import (
    NETWORK_MODAL_ROI,
    NETWORK_RECONNECT_NODE,
    NetworkFatal,
    NetworkHandback,
    NetworkOk,
    NetworkReconnectConfig,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
    POPUP_DISMISS_ROI,
    RIGHT_RECONNECT_FALLBACK_XY,
    TITLE_BTN_ROI,
    CENTER_DIALOG_ROI,
    _is_main_world_ready,
    classify_network_disconnect_hits,
    detect_center_prompt_modal,
    detect_network_disconnect_modal,
    load_network_reconnect_config,
    network_reconnect_override_from_mxu_config,
)
from obsyc.agent.shared.world_hud import NAMES_ROI

from tests._reads import read_in_place

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _stand_ins_read_in_place(monkeypatch):
    read_in_place(monkeypatch)

_DISCONNECT_OCR: dict[tuple[int, int, int, int], list[OCRHit]] = {
    NETWORK_MODAL_ROI: [
        OCRHit("提示", (610, 180, 60, 28)),
        OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
        OCRHit("退出游戏", (485, 440, 110, 28)),
        OCRHit("重新连接", (700, 440, 110, 28)),
    ]
}


def _synth_network_modal_frame(
    *,
    brightness: float = 1.0,
    vertical_scale: float = 1.0,
    horizontal_scale: float = 1.0,
    single_button: bool = False,
    modal_x_bounds: tuple[int, int] = (372, 908),
) -> np.ndarray:
    """Synthesize a 1280x720 normalized frame matching the in-game centered network disconnect modal."""
    frame = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)
    # Ocean & beach background bands
    frame[:220, :] = (210, 165, 95)
    frame[220:, :420] = (155, 165, 105)
    # Modal rounded box (cream body + dark charcoal header + dark bottom button pills)
    mx1, mx2 = modal_x_bounds
    frame[168:502, mx1:mx2] = (214, 235, 237)
    frame[168:215, mx1:mx2] = (76, 81, 80)
    # Simulated centered white title text & dark body text
    frame[186:202, 615:665] = (240, 240, 240)
    frame[322:342, 490:790] = (65, 70, 72)
    if single_button:
        frame[429:479, 535:745] = (55, 62, 68)
    else:
        frame[429:479, 423:632] = (55, 62, 68)
        frame[429:479, 647:856] = (55, 62, 68)
    if brightness != 1.0:
        frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    if horizontal_scale < 0.999:
        # Mirror GameViewport.normalize on ultrawide: the 16:9 UI band sits centred inside
        # a wider scenery canvas, then the full frame is horizontally squeezed into 1280x720.
        raw_w = max(1280, int(round(1280.0 / horizontal_scale)))
        band_left = (raw_w - 1280) // 2
        wide = np.full((720, raw_w, 3), (120, 145, 195), dtype=np.uint8)
        wide[:220, :] = (210, 165, 95)
        wide[220:, : band_left + 420] = (155, 165, 105)
        wide[:, band_left : band_left + 1280] = frame
        frame = cv2.resize(wide, (1280, 720), interpolation=cv2.INTER_AREA)
    if vertical_scale != 1.0:
        M = np.float32([[1.0, 0.0, 0.0], [0.0, vertical_scale, 360.0 * (1.0 - vertical_scale)]])
        frame = cv2.warpAffine(frame, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    return frame


class _LabeledFrame(np.ndarray):
    label: str

    def __str__(self) -> str:
        return self.label


def _labeled_frame(label: str) -> _LabeledFrame:
    arr = np.zeros((16, 16, 3), dtype=np.uint8).view(_LabeledFrame)
    arr.label = label
    return arr


def _make_stub_runtime(
    *,
    frames_fn,
    ocr_map: dict[str, dict[tuple[int, int, int, int], list[OCRHit]]],
    clock: dict[str, float],
    clicks: list[tuple[int, int, bool]],
    logs: list[str],
    diagnostics: list[tuple[str, str]],
    vertical_scale: float = 1.0,
    horizontal_scale: float | None = None,
    ocr_anchors: list[tuple[tuple[int, int, int, int], str | None]] | None = None,
):
    class _StubRuntime:
        stopped = False
        capture_vertical_scale = vertical_scale

        def capture(self):
            f = frames_fn()
            return _labeled_frame(f) if isinstance(f, str) else f

        def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, **kwargs):
            if ocr_anchors is not None:
                ocr_anchors.append((tuple(roi), kwargs.get("anchor")))
            key = str(frame) if isinstance(frame, _LabeledFrame) else (frame if isinstance(frame, str) else getattr(frame, "_tag", "array"))
            return list(ocr_map.get(key, {}).get(tuple(roi), []))

        def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, **kwargs):
            pats = [patterns] if isinstance(patterns, str) else list(patterns)
            for hit in self.ocr(roi=roi, frame=frame, **kwargs):
                if any(p in hit.text for p in pats):
                    return hit
            return None

        def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
            clicks.append((int(x), int(y), bool(hold_alt)))
            clock["t"] += max(0.0, float(post_delay))
            return True

        def sleep(self, seconds: float) -> None:
            clock["t"] += max(0.0, float(seconds))

        def log(self, text: str, **_kwargs) -> None:
            logs.append(text)

        def diagnostic(self, category: str, reason: str, **_kwargs) -> None:
            diagnostics.append((category, reason))

    rt = _StubRuntime()
    if horizontal_scale is not None:
        rt.capture_horizontal_scale = horizontal_scale
    return rt


class TestNetworkReconnectConfigAndVisual(unittest.TestCase):
    def test_runtime_option_manifest_and_config_loading(self) -> None:
        manifest = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "runtime_options.json").read_text(encoding="utf-8"))

        self.assertIn("NetworkReconnect", manifest["global_option"])
        sections = {section["name"]: section["option"] for section in manifest["setting"]}
        self.assertIn("NetworkReconnect", sections["task_behavior"])
        self.assertNotIn("NetworkReconnect", sections["game_engine"])
        opt = manifest["option"]["NetworkReconnect"]
        self.assertEqual(opt["type"], "switch")
        self.assertEqual(opt["default_case"], "Yes")
        yes_case = next(c for c in opt["cases"] if c["name"] == "Yes")
        self.assertEqual(yes_case["option"], ["NetworkReconnectLimits"])

        limits = manifest["option"]["NetworkReconnectLimits"]
        input_names = [item["name"] for item in limits["inputs"]]
        self.assertEqual(input_names, ["max_retries", "max_wait_seconds"])
        self.assertEqual(limits["inputs"][0]["default"], "3")
        self.assertEqual(limits["inputs"][1]["default"], "90")

        node = pipeline[NETWORK_RECONNECT_NODE]["custom_action_param"]
        self.assertEqual(node, {"enabled": True, "max_retries": 3, "max_wait_seconds": 90})

        default_cfg = load_network_reconnect_config(None)
        self.assertTrue(default_cfg.enabled)
        self.assertEqual(default_cfg.max_retries, 3)
        self.assertEqual(default_cfg.max_wait_seconds, 90.0)

        custom_ctx = SimpleNamespace(
            get_node_data=lambda name: (
                {
                    "action": {
                        "param": {
                            "custom_action_param": {
                                "enabled": False,
                                "max_retries": 5,
                                "max_wait_seconds": 120,
                            }
                        }
                    }
                }
                if name == NETWORK_RECONNECT_NODE
                else None
            )
        )
        custom_cfg = load_network_reconnect_config(custom_ctx)
        self.assertFalse(custom_cfg.enabled)
        self.assertEqual(custom_cfg.max_retries, 5)
        self.assertEqual(custom_cfg.max_wait_seconds, 120.0)

        # Verify standalone startup pretask MXU config extraction
        mxu_override = network_reconnect_override_from_mxu_config(
            {
                "globalOptionValues": {
                    "NetworkReconnect": {"type": "switch", "value": False},
                    "NetworkReconnectLimits": {
                        "type": "input",
                        "values": {"max_retries": "6", "max_wait_seconds": "150"},
                    },
                }
            }
        )
        self.assertEqual(mxu_override, {"enabled": False, "max_retries": 6, "max_wait_seconds": 150})

    def test_detect_center_prompt_modal_positive_variants_and_negatives(self) -> None:
        modal = _synth_network_modal_frame()
        self.assertTrue(detect_center_prompt_modal(modal))
        self.assertTrue(detect_center_prompt_modal(_synth_network_modal_frame(brightness=0.75)))
        self.assertTrue(detect_center_prompt_modal(_synth_network_modal_frame(single_button=True)))
        modal_1610 = _synth_network_modal_frame(vertical_scale=0.9)
        self.assertTrue(detect_center_prompt_modal(modal_1610, vertical_scale=0.9))
        self.assertTrue(detect_center_prompt_modal(modal_1610))

        # Negatives: uniform dark, uniform bright, outdoor beach scene, bottom dialogue bubble
        self.assertFalse(detect_center_prompt_modal(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertFalse(detect_center_prompt_modal(np.full((720, 1280, 3), 235, dtype=np.uint8)))
        beach = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)
        beach[:220, :] = (220, 175, 100)
        beach[520:685, 350:938] = (214, 235, 237)
        self.assertFalse(detect_center_prompt_modal(beach))

    def test_detect_center_prompt_modal_ultrawide_scales_and_negatives(self) -> None:
        rng = np.random.default_rng(2026)
        noisy_bright = rng.integers(180, 255, size=(720, 1280, 3), dtype=np.uint8)
        uniform_bright = np.full((720, 1280, 3), (214, 235, 237), dtype=np.uint8)
        uniform_dark = np.zeros((720, 1280, 3), dtype=np.uint8)
        beach = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)
        beach[:220, :] = (220, 175, 100)
        beach[520:685, 350:938] = (214, 235, 237)

        for hs in (1.0, 0.744, 0.50):
            with self.subTest(horizontal_scale=hs):
                modal = _synth_network_modal_frame(horizontal_scale=hs)
                modal_dim = _synth_network_modal_frame(horizontal_scale=hs, brightness=0.75)
                modal_single = _synth_network_modal_frame(horizontal_scale=hs, single_button=True)
                modal_narrow = _synth_network_modal_frame(
                    horizontal_scale=hs, modal_x_bounds=(410, 870)
                )
                self.assertTrue(detect_center_prompt_modal(modal, horizontal_scale=hs))
                self.assertTrue(detect_center_prompt_modal(modal_dim, horizontal_scale=hs))
                self.assertTrue(detect_center_prompt_modal(modal_single, horizontal_scale=hs))
                self.assertTrue(detect_center_prompt_modal(modal_narrow, horizontal_scale=hs))

                if hs < 0.999:
                    # Without passing horizontal_scale (hs=1.0), compressed ultrawide modals
                    # do not satisfy the wider 16:9 bands (preserving exact 16:9 behavior).
                    self.assertFalse(detect_center_prompt_modal(modal, horizontal_scale=1.0))

                # Reject non-modal bright, noisy, dark, beach, headerless, and buttonless frames.
                self.assertFalse(detect_center_prompt_modal(uniform_dark, horizontal_scale=hs))
                self.assertFalse(detect_center_prompt_modal(uniform_bright, horizontal_scale=hs))
                self.assertFalse(detect_center_prompt_modal(noisy_bright, horizontal_scale=hs))
                self.assertFalse(detect_center_prompt_modal(beach, horizontal_scale=hs))

                no_header = modal.copy()
                no_header[168:215, :] = (214, 235, 237)
                self.assertFalse(detect_center_prompt_modal(no_header, horizontal_scale=hs))

                no_buttons = modal.copy()
                no_buttons[429:479, :] = (214, 235, 237)
                self.assertFalse(detect_center_prompt_modal(no_buttons, horizontal_scale=hs))

        # Invalid horizontal_scale values fall back safely to 1.0 without crashing.
        modal_169 = _synth_network_modal_frame()
        for bad_hs in (0.0, -0.5, float("nan"), float("inf")):
            self.assertTrue(detect_center_prompt_modal(modal_169, horizontal_scale=bad_hs))

    def test_classifier_ultrawide_fallback_click_and_button_spacing(self) -> None:
        for hs in (1.0, 0.744, 0.50):
            with self.subTest(horizontal_scale=hs):
                modal = _synth_network_modal_frame(horizontal_scale=hs)
                # Compress left exit button box to match normalized ultrawide OCR output.
                exit_x0 = panel_x(485, hs)
                exit_x1 = panel_x(595, hs)
                garbled_hits = [
                    OCRHit("提示", (panel_x(610, hs), 180, max(1, panel_x(670, hs) - panel_x(610, hs)), 28)),
                    OCRHit(
                        "网络异常，请重新登录(2001/4)",
                        (panel_x(470, hs), 318, max(1, panel_x(810, hs) - panel_x(470, hs)), 32),
                    ),
                    OCRHit("退出游戏", (exit_x0, 440, max(1, exit_x1 - exit_x0), 28)),
                ]
                matched = classify_network_disconnect_hits(
                    garbled_hits, frame=modal, horizontal_scale=hs
                )
                self.assertIsNotNone(matched)
                assert matched is not None
                expected_x = panel_x(RIGHT_RECONNECT_FALLBACK_XY[0], hs)
                self.assertEqual(matched.click_xy, (expected_x, RIGHT_RECONNECT_FALLBACK_XY[1]))
                # Verify fallback click lands strictly inside the compressed right button pill!
                btn_left = panel_x(647, hs)
                btn_right = panel_x(856, hs)
                self.assertGreater(matched.click_xy[0], btn_left)
                self.assertLess(matched.click_xy[0], btn_right)

                # If the right pill is NOT dark (e.g. single-button / missing right pill),
                # the fallback must be refused.
                no_right_pill = modal.copy()
                no_right_pill[429:479, 640:] = (214, 235, 237)
                self.assertIsNone(
                    classify_network_disconnect_hits(
                        garbled_hits, frame=no_right_pill, horizontal_scale=hs
                    )
                )

                # Right-pill forbidden label ("离开") must still veto fallback under ultrawide.
                right_x0 = panel_x(700, hs)
                right_x1 = panel_x(810, hs)
                dual_exit = [
                    *garbled_hits,
                    OCRHit("离开", (right_x0, 440, max(1, right_x1 - right_x0), 28)),
                ]
                self.assertIsNone(
                    classify_network_disconnect_hits(dual_exit, frame=modal, horizontal_scale=hs)
                )

        # On 32:9 (hs=0.50), left "退出游戏" and right "重新连接" centers are ~95px apart (<100px
        # in 16:9 pixels). Scaling forbidden_min_dx keeps the valid right button clickable while
        # still rejecting hits overlapping the left button.
        hits_329 = [
            OCRHit("网络异常，请重新登录(2001/4)", (555, 318, 170, 32)),
            OCRHit("退出游戏", (568, 440, 54, 28)),  # center x=595
            OCRHit("重新连接", (663, 440, 54, 28)),  # center x=690 (dx=95 < 100, >= 50)
        ]
        matched_329 = classify_network_disconnect_hits(hits_329, horizontal_scale=0.50)
        self.assertIsNotNone(matched_329)
        assert matched_329 is not None
        self.assertEqual(matched_329.click_xy, (690, 454))

        # Same-side overlap on 32:9 (dx=20 < 50) must still reject the overlapping candidate:
        # with "取消" (no left-exit right-pill fallback) -> None; with left "退出游戏" -> skips
        # the overlapping hit at x=615 and clicks the safe scaled right pill at x=696.
        overlap_cancel_329 = [
            OCRHit("网络异常，请重新登录(2001/4)", (555, 318, 170, 32)),
            OCRHit("取消", (568, 440, 54, 28)),      # center x=595
            OCRHit("重新连接", (588, 440, 54, 28)),  # center x=615 (dx=20 < 50)
        ]
        self.assertIsNone(classify_network_disconnect_hits(overlap_cancel_329, horizontal_scale=0.50))

        overlap_exit_329 = [
            OCRHit("网络异常，请重新登录(2001/4)", (555, 318, 170, 32)),
            OCRHit("退出游戏", (568, 440, 54, 28)),
            OCRHit("重新连接", (588, 440, 54, 28)),
        ]
        fallback_329 = classify_network_disconnect_hits(overlap_exit_329, horizontal_scale=0.50)
        self.assertIsNotNone(fallback_329)
        assert fallback_329 is not None
        self.assertEqual(fallback_329.click_xy, (panel_x(RIGHT_RECONNECT_FALLBACK_XY[0], 0.50), 454))

    def test_classifier_clicks_only_reconnect_and_rejects_exit_modal(self) -> None:
        hits = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
            OCRHit("重新连接", (700, 440, 110, 28)),
        ]
        matched = classify_network_disconnect_hits(hits)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.click_xy, (755, 454))

        # Garbled right-button OCR with confirmed network body + left exit pill falls back to right pill
        garbled_hits = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
        ]
        matched_fb = classify_network_disconnect_hits(garbled_hits, frame=_synth_network_modal_frame())
        self.assertIsNotNone(matched_fb)
        self.assertGreaterEqual(matched_fb.click_xy[0], 700)

        # Pure exit confirmation modal must NEVER match
        pure_exit = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("确定退出游戏吗？", (500, 318, 280, 32)),
            OCRHit("取消", (485, 440, 90, 28)),
            OCRHit("退出游戏", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(pure_exit))

        # Payment button "确认支付" must NEVER match generic "确认" fallback
        payment_modal = [
            OCRHit("网络异常导致订单中断", (470, 318, 340, 32)),
            OCRHit("确认支付", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(payment_modal))

        # Right-pill fallback must NEVER click when right pill itself says "离开"
        dual_exit_modal = [
            OCRHit("网络异常，请稍后再试", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
            OCRHit("离开", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(dual_exit_modal, frame=_synth_network_modal_frame()))

        # GameUI._dismiss_exit_dialog must NOT press Esc on a network disconnect modal
        ui_rt = SimpleNamespace(click_box=Mock(), press_key=Mock())
        ui = GameUI(ui_rt)
        self.assertFalse(ui._dismiss_exit_dialog(hits))
        ui_rt.press_key.assert_not_called()

        # GameUI.dismiss_popups must NEVER click "确认续费" or "确认支付"
        pay_rt = SimpleNamespace(
            stopped=False,
            capture=Mock(return_value="pay"),
            ocr=Mock(return_value=[OCRHit("确认续费", (600, 450, 120, 30)), OCRHit("确认支付", (600, 500, 120, 30))]),
            click_box=Mock(),
            click=Mock(),
            press_key=Mock(),
        )
        self.assertEqual(GameUI(pay_rt).dismiss_popups(max_attempts=1), 0)
        pay_rt.click_box.assert_not_called()

    def test_classifier_rejects_payment_captcha_exit_and_unrelated_generic_retry_modals(self) -> None:
        # Payment failure dialog with generic "重试" button must NEVER match
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("支付失败，请稍后重试", (470, 318, 340, 32)),
                    OCRHit("重试", (700, 440, 110, 28)),
                ]
            )
        )
        # Payment modal even with explicit reconnect text must NEVER match
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("充值异常，请稍后再试", (470, 318, 340, 32)),
                    OCRHit("重新连接", (700, 440, 110, 28)),
                ]
            )
        )
        # CAPTCHA / manual-login modal with generic "重试" or "重新登录" must NEVER match
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("验证码错误，请重试", (470, 318, 340, 32)),
                    OCRHit("重试", (700, 440, 110, 28)),
                ]
            )
        )
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("请使用密码登录", (470, 318, 340, 32)),
                    OCRHit("重新登录", (700, 440, 110, 28)),
                ]
            )
        )
        # Pure exit modal must NEVER match even if a generic button appears
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("确定退出游戏吗？", (500, 318, 280, 32)),
                    OCRHit("重试", (700, 440, 110, 28)),
                ]
            )
        )
        # Unrelated gameplay modal with generic "重试" and no network body must NEVER match
        self.assertIsNone(
            classify_network_disconnect_hits(
                [
                    OCRHit("挑战失败，是否再次尝试", (470, 318, 340, 32)),
                    OCRHit("重试", (700, 440, 110, 28)),
                ]
            )
        )

        # Network body + generic "重试" STILL matches safely
        net_retry = classify_network_disconnect_hits(
            [
                OCRHit("网络异常，请检查网络", (470, 318, 340, 32)),
                OCRHit("重试", (700, 440, 110, 28)),
            ]
        )
        self.assertIsNotNone(net_retry)
        self.assertEqual(net_retry.click_xy, (755, 454))

        # Explicit "重新连接" without readable body text STILL matches safely
        explicit_only = classify_network_disconnect_hits(
            [
                OCRHit("提示", (610, 180, 60, 28)),
                OCRHit("重新连接", (700, 440, 110, 28)),
            ]
        )
        self.assertIsNotNone(explicit_only)
        self.assertEqual(explicit_only.click_xy, (755, 454))

    def test_load_config_rejects_booleans_and_non_finite_numeric_limits(self) -> None:
        # Sanity check: valid prefixed overrides are actually applied by load_network_reconnect_config.
        valid_cfg = load_network_reconnect_config(
            None,
            params={
                "network_reconnect_enabled": False,
                "network_reconnect_max_retries": 7,
                "network_reconnect_max_wait_seconds": 120.5,
                "network_reconnect_window_seconds": 900.0,
            },
        )
        self.assertFalse(valid_cfg.enabled)
        self.assertEqual(valid_cfg.max_retries, 7)
        self.assertEqual(valid_cfg.max_wait_seconds, 120.5)
        self.assertEqual(valid_cfg.window_seconds, 900.0)

        # Invalid booleans and non-finite floats must fall back to defaults instead of
        # coercing True -> 1, raising OverflowError, or clamping inf/nan.
        cfg = load_network_reconnect_config(
            None,
            params={
                "network_reconnect_enabled": True,
                "network_reconnect_max_retries": True,
                "network_reconnect_max_wait_seconds": float("inf"),
                "network_reconnect_window_seconds": float("nan"),
            },
        )
        self.assertEqual(cfg.max_retries, 3)
        self.assertEqual(cfg.max_wait_seconds, 90.0)
        self.assertEqual(cfg.window_seconds, 600.0)

        cfg_inf_int = load_network_reconnect_config(
            None,
            params={
                "network_reconnect_max_retries": float("inf"),
                "network_reconnect_max_wait_seconds": True,
                "network_reconnect_window_seconds": "inf",
            },
        )
        self.assertEqual(cfg_inf_int.max_retries, 3)
        self.assertEqual(cfg_inf_int.max_wait_seconds, 90.0)
        self.assertEqual(cfg_inf_int.window_seconds, 600.0)

        # MXU globalOptionValues path exercises _coerce_int / _coerce_float too.
        mxu_override = network_reconnect_override_from_mxu_config(
            {
                "globalOptionValues": {
                    "NetworkReconnect": {"type": "switch", "value": True},
                    "NetworkReconnectLimits": {
                        "type": "input",
                        "values": {
                            "max_retries": True,
                            "max_wait_seconds": "inf",
                        },
                    },
                }
            }
        )
        self.assertEqual(mxu_override["max_retries"], 3)
        self.assertEqual(mxu_override["max_wait_seconds"], 90)


class TestNetworkReconnectStateMachine(unittest.TestCase):
    def _disconnect_ocr(self) -> dict[tuple[int, int, int, int], list[OCRHit]]:
        return {
            NETWORK_MODAL_ROI: [
                OCRHit("提示", (610, 180, 60, 28)),
                OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
                OCRHit("退出游戏", (485, 440, 110, 28)),
                OCRHit("重新连接", (700, 440, 110, 28)),
            ]
        }

    def test_disabled_setting_aborts_immediately_without_clicking(self) -> None:
        clock = {"t": 100.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "disconnect",
            ocr_map={"disconnect": self._disconnect_ocr()},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        adapter = SimpleNamespace(release=Mock())
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=False, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, _labeled_frame("disconnect"), adapter=adapter)
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "disabled")
        self.assertEqual(clicks, [])
        adapter.release.assert_called_once()
        self.assertEqual(len(diags), 1)

    def test_reconnect_clicks_with_alt_through_title_and_dismisses_monthly_card(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        dismiss_called = {"n": 0}
        seq = [
            "title_start",
            "loading",     # let 2.0s title click cooldown settle naturally
            "loading",
            "title_enter",
            "monthly_card",
            "world",
            "world",
            "world",
        ]
        ocr_map = {
            "disconnect": self._disconnect_ocr(),
            "title_start": {TITLE_BTN_ROI: [OCRHit("开始游戏", (580, 575, 120, 30))]},
            "title_enter": {TITLE_BTN_ROI: [OCRHit("进入游戏", (580, 575, 120, 30))]},
            "monthly_card": {POPUP_DISMISS_ROI: [OCRHit("点击空白处领取奖励", (500, 620, 280, 36))]},
            "world": {NAMES_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
        }
        rt = _make_stub_runtime(
            frames_fn=lambda: seq.pop(0) if seq else "world",
            ocr_map=ocr_map,
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )

        def _dismiss(fr) -> bool:
            if str(fr) == "monthly_card":
                dismiss_called["n"] += 1
                clock["t"] += 0.5
                return True
            return False

        res = guard.check_and_recover(rt, _labeled_frame("disconnect"), dismiss_overlay_fn=_dismiss)
        self.assertIsInstance(res, NetworkRecovered)
        assert isinstance(res, NetworkRecovered)
        self.assertEqual(res.retries_in_window, 1)
        self.assertEqual(dismiss_called["n"], 1)
        # Click 1: hold_alt reconnect (counts strictly against max_retries); Click 2: title_start; Click 3: title_enter
        self.assertEqual(clicks[0], (755, 454, True))
        self.assertEqual(clicks[1][:2], (640, 590))
        self.assertEqual(clicks[2][:2], (640, 590))
        self.assertEqual(diags, [])

    def test_short_window_more_than_3_disconnects_aborts_with_error(self) -> None:
        clock = {"t": 10.0}
        clicks, logs, diags = [], [], []
        state = {"seq": []}
        ocr_map = {
            "disconnect": self._disconnect_ocr(),
            "world": {NAMES_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
        }
        rt = _make_stub_runtime(
            frames_fn=lambda: state["seq"].pop(0) if state["seq"] else "world",
            ocr_map=ocr_map,
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=60.0, window_seconds=600.0),
            now_fn=lambda: clock["t"],
        )

        for idx in (1, 2, 3):
            clock["t"] += 30.0
            state["seq"] = ["loading", "world", "world", "world"]
            res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
            self.assertIsInstance(res, NetworkRecovered)
            assert isinstance(res, NetworkRecovered)
            self.assertEqual(res.retries_in_window, idx)

        # 4th disconnect within 10-minute window (> 3) must give up and report fatal error!
        clicks_before = len(clicks)
        clock["t"] += 20.0
        res4 = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res4, NetworkFatal)
        assert isinstance(res4, NetworkFatal)
        self.assertEqual(res4.reason, "too_many_disconnects")
        self.assertEqual(len(clicks), clicks_before)
        self.assertEqual(diags[-1][0], "network_disconnect_limit")

        # After sliding window expires (> 600s later), retries work again
        clock["t"] += 650.0
        state["seq"] = ["loading", "world", "world", "world"]
        res5 = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res5, NetworkRecovered)
        assert isinstance(res5, NetworkRecovered)
        self.assertEqual(res5.retries_in_window, 1)

    def test_consecutive_repops_inside_single_recovery_hit_retry_cap(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        # Persistent modal (plus a single OCR-miss flicker) must strictly obey 2.2s cooldown and cap at 3 clicks!
        seq = ["ocr_miss"] + ["disconnect"] * 30
        rt = _make_stub_runtime(
            frames_fn=lambda: seq.pop(0) if seq else "disconnect",
            ocr_map={"disconnect": self._disconnect_ocr(), "ocr_miss": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "too_many_disconnects")
        self.assertEqual(len(clicks), 3)
        self.assertEqual(diags[-1][0], "network_disconnect_limit")

    def test_recovery_cannot_succeed_after_deadline_even_if_capture_returns_world(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []

        def _slow_capture():
            # Simulate a slow capture finishing past the 10.0s deadline
            clock["t"] += 10.5
            return "world"

        rt = _make_stub_runtime(
            frames_fn=_slow_capture,
            ocr_map={
                "disconnect": self._disconnect_ocr(),
                "world": {NAMES_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
            },
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=10.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "reconnect_timeout")

    def test_reconnect_timeout_aborts_when_main_screen_never_loads(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "loading",
            ocr_map={"disconnect": self._disconnect_ocr(), "loading": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=12.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "reconnect_timeout")
        self.assertGreaterEqual(clock["t"], 12.0)
        self.assertEqual(diags[-1][0], "network_reconnect_timeout")

    def test_manual_login_modal_fails_immediately(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "login_modal",
            ocr_map={
                "disconnect": self._disconnect_ocr(),
                "login_modal": {CENTER_DIALOG_ROI: [OCRHit("验证码登录", (560, 320, 140, 30))]},
            },
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "manual_login_required")
        self.assertEqual(diags[-1][0], "network_reconnect_manual_login")

    def test_ultrawide_runtime_end_to_end_detection_recovery_and_world_ready_guard(self) -> None:
        hs = 0.744
        modal_219 = _synth_network_modal_frame(horizontal_scale=hs)
        world_frame = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)

        # Tag arrays so stub OCR can distinguish frames while passing real image pixels.
        class _TaggedArray(np.ndarray):
            _tag: str

        def _tag(arr: np.ndarray, name: str) -> np.ndarray:
            out = arr.view(_TaggedArray)
            out._tag = name
            return out

        modal_tagged = _tag(modal_219, "modal_219")
        world_tagged = _tag(world_frame, "world")

        # 1. detect_network_disconnect_modal works with capture_horizontal_scale AND frame_viewport
        #    and passes anchor="panel" to runtime.ocr, falling back cleanly when a stub lacks anchor.
        exit_x0, exit_x1 = panel_x(485, hs), panel_x(595, hs)
        garbled_219_hits = [
            OCRHit("提示", (panel_x(610, hs), 180, 44, 28)),
            OCRHit("网络异常，请重新登录(2001/4)", (panel_x(470, hs), 318, 252, 32)),
            OCRHit("退出游戏", (exit_x0, 440, exit_x1 - exit_x0, 28)),
        ]
        seen_anchors: list[tuple[tuple[int, int, int, int], str | None]] = []
        clock = {"t": 0.0}
        clicks: list[tuple[int, int, bool]] = []
        logs: list[str] = []
        diags: list[tuple[str, str]] = []
        seq: list[np.ndarray] = [
            modal_tagged,   # still showing modal right after click -> must not report ready!
            world_tagged,
            world_tagged,
            world_tagged,
        ]
        buttons = hud_roi(NAMES_ROI, hs)
        ocr_map = {
            "modal_219": {
                NETWORK_MODAL_ROI: garbled_219_hits,
                # Even if blurred HUD text were present behind the modal, visual guard blocks ready.
                buttons: [OCRHit("活动中心", (1020, 25, 60, 26))],
            },
            "world": {
                buttons: [OCRHit("活动中心", (1020, 25, 60, 26))],
            },
        }
        rt = _make_stub_runtime(
            frames_fn=lambda: seq.pop(0) if seq else world_tagged,
            ocr_map=ocr_map,
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
            horizontal_scale=hs,
            ocr_anchors=seen_anchors,
        )
        matched = detect_network_disconnect_modal(rt, modal_tagged, require_visual_hint=True)
        self.assertIsNotNone(matched)
        assert matched is not None
        expected_click_x = panel_x(RIGHT_RECONNECT_FALLBACK_XY[0], hs)
        self.assertEqual(matched.click_xy, (expected_click_x, RIGHT_RECONNECT_FALLBACK_XY[1]))
        self.assertEqual(seen_anchors[-1], (NETWORK_MODAL_ROI, "panel"))

        # Stub exposing only frame_viewport (no capture_horizontal_scale attr) and legacy ocr()
        # without an `anchor` keyword still resolves ultrawide scale and detects cleanly.
        legacy_vp = GameViewport((3440, 1440), 0, 1440)
        legacy_rt = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            frame_viewport=legacy_vp,
            ocr=lambda *, roi, frame=None: garbled_219_hits if tuple(roi) == NETWORK_MODAL_ROI else [],
        )
        legacy_match = detect_network_disconnect_modal(
            legacy_rt, modal_219, require_visual_hint=True
        )
        self.assertIsNotNone(legacy_match)
        assert legacy_match is not None
        self.assertEqual(
            legacy_match.click_xy,
            (panel_x(RIGHT_RECONNECT_FALLBACK_XY[0], legacy_vp.horizontal_scale), 454),
        )

        # 2. _is_main_world_ready blocks false ready when a 21:9 modal is visible even if
        #    blurred HUD text or Tab icon matches behind it.
        blurred_vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _fr: True,
            is_fishing_rod_equipped=lambda _fr: False,
        )
        self.assertFalse(_is_main_world_ready(rt, modal_tagged, fishing_vision=blurred_vision))
        self.assertTrue(_is_main_world_ready(rt, world_tagged))

        # 3. Full NetworkReconnectGuard.check_and_recover with require_visual_hint=True on 21:9.
        seen_anchors.clear()
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=60.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, modal_tagged, require_visual_hint=True)
        self.assertIsInstance(res, NetworkRecovered)
        self.assertEqual(clicks[0], (expected_click_x, RIGHT_RECONNECT_FALLBACK_XY[1], True))
        self.assertIn((NETWORK_MODAL_ROI, "panel"), seen_anchors)
        self.assertIn((buttons, "world"), seen_anchors)
        self.assertEqual(diags, [])


class TestFishingAndStartGameNetworkIntegration(unittest.TestCase):
    def test_reel_loop_does_not_misreport_caught_when_blurred_tab_behind_network_modal(self) -> None:
        modal_frame = _synth_network_modal_frame()
        normal_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        frames = [normal_frame, normal_frame, modal_frame, modal_frame]
        net_calls = {"n": 0}

        class _FakeAdapter:
            def __init__(self):
                self.buttons = set()
                ok_job = SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))
                self.controller = SimpleNamespace(
                    post_mouse_down=lambda _b: ok_job,
                    post_mouse_up=lambda _b: ok_job,
                )

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

            def bg_left_down(self) -> bool:
                return True

            def bg_left_up(self) -> bool:
                return True

            def down(self, _k):
                return True

            def up(self, _k):
                return True

            def mouse_down(self, btn):
                self.buttons.add(btn)
                return True

            def mouse_up(self, btn):
                self.buttons.discard(btn)
                return True

            def release_mouse(self, btn):
                self.buttons.discard(btn)
                return True

            def release(self):
                self.buttons.clear()

        class _BlurredTabVision:
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, fr) -> bool:
                # Simulate blurred Tab icon still matching on the network disconnect modal!
                return fr is modal_frame

            def is_fishing_rod_equipped(self, _fr) -> bool:
                return False

            def is_fishing_rod_active(self, _fr) -> bool:
                return False

            def detect_red_line(self, _fr, **_kwargs):
                return None

        def _capture():
            return frames.pop(0) if frames else modal_frame

        def _sleep(dt: float):
            clock["t"] += max(0.05, float(dt))

        def _check_net(_fr):
            net_calls["n"] += 1
            return "failed"

        res = fv_mod.run_reel_loop(
            _FakeAdapter(),
            _BlurredTabVision(),
            capture_frame=_capture,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: clock["t"],
            reel_timeout=10.0,
            initial_lift_s=0.1,
            hdr_guard=False,
            check_network_disconnect=_check_net,
        )
        self.assertEqual(net_calls["n"], 1)
        self.assertEqual(res.outcome, "network_failed")

    def test_reel_loop_detects_ultrawide_network_modal_when_horizontal_scale_passed(self) -> None:
        hs = 0.744
        modal_frame = _synth_network_modal_frame(horizontal_scale=hs)
        normal_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        frames = [normal_frame, normal_frame, modal_frame, modal_frame]
        net_calls = {"n": 0}

        class _FakeAdapter:
            def __init__(self):
                self.buttons = set()
                ok_job = SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))
                self.controller = SimpleNamespace(
                    post_mouse_down=lambda _b: ok_job,
                    post_mouse_up=lambda _b: ok_job,
                )

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def capturable(self) -> bool:
                return True

            def bg_left_down(self) -> bool:
                return True

            def bg_left_up(self) -> bool:
                return True

            def mouse_down(self, btn):
                self.buttons.add(btn)
                return True

            def mouse_up(self, btn):
                self.buttons.discard(btn)
                return True

            def release_mouse(self, btn):
                self.buttons.discard(btn)
                return True

            def release(self):
                self.buttons.clear()

        class _BlurredTabVision:
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, fr) -> bool:
                return fr is modal_frame

            def is_fishing_rod_equipped(self, _fr) -> bool:
                return False

            def is_fishing_rod_active(self, _fr) -> bool:
                return False

            def detect_red_line(self, _fr, **_kwargs):
                return None

        def _capture():
            return frames.pop(0) if frames else modal_frame

        def _sleep(dt: float):
            clock["t"] += max(0.05, float(dt))

        def _check_net(_fr):
            net_calls["n"] += 1
            return "failed"

        res = fv_mod.run_reel_loop(
            _FakeAdapter(),
            _BlurredTabVision(),
            capture_frame=_capture,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: clock["t"],
            reel_timeout=10.0,
            initial_lift_s=0.1,
            hdr_guard=False,
            check_network_disconnect=_check_net,
            horizontal_scale=hs,
        )
        self.assertEqual(net_calls["n"], 1)
        self.assertEqual(res.outcome, "network_failed")

    def test_start_game_aborts_and_returns_false_on_fatal_network_error(self) -> None:
        from obsyc.agent.action import start_game as sg_mod

        modal_frame = _synth_network_modal_frame()
        fake_tasker = SimpleNamespace(stopping=False, post_stop=Mock())
        fake_ctx = SimpleNamespace(
            tasker=fake_tasker,
            get_node_data=lambda name: (
                {"action": {"param": {"custom_action_param": {"enabled": False}}}}
                if name == NETWORK_RECONNECT_NODE
                else None
            ),
        )
        fake_rt = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            capture=Mock(return_value=modal_frame),
            ocr=Mock(
                return_value=[
                    OCRHit("提示", (610, 180, 60, 28)),
                    OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
                    OCRHit("退出游戏", (485, 440, 110, 28)),
                    OCRHit("重新连接", (700, 440, 110, 28)),
                ]
            ),
            find_text=Mock(return_value=None),
            click=Mock(),
            sleep=Mock(),
            log=Mock(),
            diagnostic=Mock(),
        )
        action = sg_mod.StartGameAction()
        argv = SimpleNamespace(node_name="Obsyc_StartGame", custom_action_param='{"timeout": 60}')
        t_val = {"t": 100.0}
        with (
            patch.object(sg_mod, "Runtime", return_value=fake_rt),
            patch.object(sg_mod.time, "monotonic", side_effect=lambda: t_val["t"]),
            patch.object(sg_mod.time, "sleep", side_effect=lambda dt: t_val.__setitem__("t", t_val["t"] + dt)),
        ):
            ok = action.run(fake_ctx, argv)
        self.assertFalse(ok)
        self.assertGreaterEqual(fake_tasker.post_stop.call_count, 1)
        fake_rt.click.assert_not_called()
        fake_rt.diagnostic.assert_called_once()
        self.assertEqual(fake_rt.diagnostic.call_args[0][0], "network_disconnect_disabled")

    def test_network_ok_and_network_stopped_outcomes(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        frame_ok = _labeled_frame("world")
        rt_ok = _make_stub_runtime(
            frames_fn=lambda: frame_ok,
            ocr_map={"world": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(now_fn=lambda: clock["t"])
        res_ok = guard.check_and_recover(rt_ok, frame_ok)
        self.assertIsInstance(res_ok, NetworkOk)
        self.assertIs(res_ok.frame, frame_ok)

        rt_stop = _make_stub_runtime(
            frames_fn=lambda: "loading",
            ocr_map={"disconnect": _DISCONNECT_OCR, "loading": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        orig_sleep = rt_stop.sleep

        def _sleep_and_stop(sec: float) -> None:
            orig_sleep(sec)
            rt_stop.stopped = True

        rt_stop.sleep = _sleep_and_stop
        res_stop = guard.check_and_recover(rt_stop, _labeled_frame("disconnect"))
        self.assertIsInstance(res_stop, NetworkStopped)

    def test_from_context_requires_params_and_supports_positional_and_keyword(self) -> None:
        with self.assertRaises(TypeError):
            NetworkReconnectGuard.from_context(None)  # type: ignore[call-arg]

        g_pos = NetworkReconnectGuard.from_context(None, {"network_reconnect_enabled": False})
        g_kw = NetworkReconnectGuard.from_context(None, params={"network_reconnect_max_retries": 5})
        self.assertFalse(g_pos._config.enabled)
        self.assertEqual(g_kw._config.max_retries, 5)

    def test_check_and_recover_or_handback_and_start_game_dual_stages(self) -> None:
        from obsyc.agent.action import start_game as sg_mod

        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        rt_hb = _make_stub_runtime(
            frames_fn=lambda: "update_modal",
            ocr_map={
                "disconnect": _DISCONNECT_OCR,
                "update_modal": {CENTER_DIALOG_ROI: [OCRHit("发现新版本", (560, 320, 140, 30))]},
            },
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(now_fn=lambda: clock["t"])
        hb_res = guard.check_and_recover_or_handback(rt_hb, _labeled_frame("disconnect"))
        self.assertIsInstance(hb_res, NetworkHandback)

        # Stage 0 handback updates `frame` and falls through to hot-update confirmation.
        init_frame = _labeled_frame("init")
        hb_frame = _labeled_frame("update_modal")
        seen_update_frames: list[object] = []
        fake_tasker = SimpleNamespace(stopping=False, post_stop=Mock())
        fake_ctx = SimpleNamespace(tasker=fake_tasker, get_node_data=lambda _n: None)
        stage0_calls = {"n": 0}

        def _stage0_find_text(keywords, *, roi=None, frame=None, **_kw):
            if keywords == sg_mod.UPDATE_KEYWORDS:
                seen_update_frames.append(frame)
                return OCRHit("发现新版本", (560, 320, 140, 30)) if frame is hb_frame else None
            if keywords == sg_mod.CONFIRM_KEYWORDS and frame is hb_frame:
                return OCRHit("确认", (600, 450, 80, 30))
            return None

        fake_rt0 = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            capture=Mock(return_value=init_frame),
            find_text=Mock(side_effect=_stage0_find_text),
            click_box=Mock(side_effect=lambda *_a, **_kw: setattr(fake_rt0, "stopped", True)),
            log=Mock(),
        )

        def _stage0_guard(*_a, **_kw):
            stage0_calls["n"] += 1
            return NetworkHandback(frame=hb_frame)

        t_val = {"t": 100.0}
        with (
            patch.object(sg_mod, "Runtime", return_value=fake_rt0),
            patch.object(
                sg_mod.NetworkReconnectGuard,
                "from_context",
                return_value=SimpleNamespace(check_and_recover_or_handback=_stage0_guard),
            ),
            patch.object(sg_mod.time, "monotonic", side_effect=lambda: t_val["t"]),
            patch.object(sg_mod.time, "sleep", side_effect=lambda dt: t_val.__setitem__("t", t_val["t"] + dt)),
        ):
            sg_mod.StartGameAction().run(
                fake_ctx,
                SimpleNamespace(node_name="Obsyc_StartGame", custom_action_param='{"timeout": 60}'),
            )
        self.assertEqual(seen_update_frames, [hb_frame])
        fake_rt0.click_box.assert_called_once()

        # Stage 4.5 handback skips stage 5/6 and continues immediately to next loop iteration.
        stage45_calls = {"n": 0}
        fake_rt45 = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            capture=Mock(return_value=init_frame),
            find_text=Mock(return_value=None),
            click_box=Mock(),
            log=Mock(),
        )

        def _stage45_guard(*_a, force_ocr=False, **_kw):
            stage45_calls["n"] += 1
            if not force_ocr:
                if stage45_calls["n"] >= 3:
                    return NetworkRecovered(frame=init_frame, retries_in_window=1)
                return NetworkOk(frame=init_frame)
            return NetworkHandback(frame=hb_frame)

        sleep45_mock = Mock(side_effect=lambda dt: t_val.__setitem__("t", t_val["t"] + dt))
        t_before45 = t_val["t"]
        with (
            patch.object(sg_mod, "Runtime", return_value=fake_rt45),
            patch.object(
                sg_mod.NetworkReconnectGuard,
                "from_context",
                return_value=SimpleNamespace(check_and_recover_or_handback=_stage45_guard),
            ),
            patch.object(sg_mod.time, "monotonic", side_effect=lambda: t_val["t"]),
            patch.object(sg_mod.time, "sleep", sleep45_mock),
        ):
            ok45 = sg_mod.StartGameAction().run(
                fake_ctx,
                SimpleNamespace(node_name="Obsyc_StartGame", custom_action_param='{"timeout": 60}'),
            )
        self.assertTrue(ok45)
        self.assertEqual(stage45_calls["n"], 3)
        # Stage 4.5 NetworkHandback must `continue` immediately, skipping Stage 6 login check and tail sleep.
        sleep45_mock.assert_not_called()
        self.assertEqual(t_val["t"], t_before45)
        for call in fake_rt45.find_text.call_args_list:
            self.assertNotEqual(call.args[0], ("验证码", "密码登录", "扫码登录"))

    def test_make_reel_network_checker_maps_all_four_outcomes(self) -> None:
        from obsyc.agent import fishing_shared as fs

        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        fatal_msgs: list[str] = []
        outcomes = [
            NetworkFatal(reason="reconnect_timeout", message="超时失败", frame=frame),
            NetworkRecovered(frame=frame, retries_in_window=1),
            NetworkStopped(frame=frame),
            NetworkOk(frame=frame),
        ]
        fake_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: outcomes.pop(0))
        checker = fs.make_reel_network_checker(
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            fake_guard,
            on_fatal=fatal_msgs.append,
            dismiss_overlay_fn=lambda _f: False,
        )
        assert checker is not None
        self.assertEqual([checker(frame) for _ in range(4)], ["failed", "recovered", "stopped", None])
        self.assertEqual(fatal_msgs, ["超时失败"])

    def test_default_clock_honors_monkeypatched_task_time_monotonic(self) -> None:
        from obsyc.agent import network_recovery as nr_mod

        clock = {"t": 50.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "loading",
            ocr_map={"disconnect": _DISCONNECT_OCR, "loading": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=10.0)
        )
        with patch.object(nr_mod.task_time, "monotonic", side_effect=lambda: clock["t"]):
            res = guard.check_and_recover(rt, _labeled_frame("disconnect"))
        self.assertIsInstance(res, NetworkFatal)
        assert isinstance(res, NetworkFatal)
        self.assertEqual(res.reason, "reconnect_timeout")
        self.assertGreaterEqual(clock["t"], 60.0)

    def _run_bazaar_action_with_guard(
        self,
        *,
        guard_outcomes: list[object],
        acquire_pose,
        navigate_to_spot,
        fish_current_spot,
        cross_bridge,
        estimate_pose=None,
    ):
        from obsyc.agent.action import bazaar_bridge_fishing as bf_mod

        dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            display_profile=bf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            controller=object(),
            capture=Mock(return_value=dummy_frame),
            log=Mock(),
            sleep=Mock(),
            _foreground_input=lambda: SimpleNamespace(check=Mock(), release=Mock()),
        )
        tracker = SimpleNamespace(
            fish_rarity={},
            try_detect_account=Mock(return_value="default"),
            sync=Mock(),
            flush=Mock(),
            finish=Mock(),
        )
        outcomes = list(guard_outcomes)
        fake_guard = SimpleNamespace(check_and_recover=lambda *_a, **_kw: outcomes.pop(0))
        action = bf_mod.BazaarBridgeFishingAction()
        dismiss_mock = Mock(return_value=(False, dummy_frame))
        acquire_kw = {"side_effect": acquire_pose} if callable(acquire_pose) else {"return_value": acquire_pose}
        patches = [
            patch.object(bf_mod, "Runtime", return_value=rt),
            patch.object(bf_mod, "FishingVision", return_value=SimpleNamespace(bite_ready=True, tool_tab_ready=False, rod_action_ready=False)),
            patch.object(bf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=True)),
            patch.object(bf_mod, "DialogueDetector", return_value=SimpleNamespace()),
            patch.object(bf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(bf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=Mock(), finish=Mock())),
            patch.object(bf_mod, "BazaarBridgeLocalizer", return_value=SimpleNamespace(ready=True)),
            patch.object(bf_mod.NetworkReconnectGuard, "from_context", return_value=fake_guard),
            patch.object(bf_mod, "FishingSessionTracker", return_value=tracker),
            patch.object(bf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(bf_mod, "dismiss_fishing_blocking_popup", dismiss_mock),
            patch.object(bf_mod, "pitch_to_top_down"),
            patch.object(action, "_acquire_initial_pose", **acquire_kw),
            patch.object(action, "_navigate_to_spot", side_effect=navigate_to_spot),
            patch.object(action, "_fish_current_spot", fish_current_spot),
            patch.object(action, "_cross_bridge_to_opposite_bank", cross_bridge),
            patch("obsyc.agent.telemetry.record_task_metrics"),
        ]
        if estimate_pose is not None:
            patches.append(patch.object(action, "_estimate_pose", return_value=estimate_pose))
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            ok = action.run(object(), SimpleNamespace(node_name="Bazaar", custom_action_param="{}"))
        return ok, dismiss_mock, tracker

    def test_bazaar_nav_recovery_skips_popup_dismiss_and_fatal_sets_stop_patrol(self) -> None:
        from obsyc.agent.action import bazaar_bridge_fishing as bf_mod

        dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        init_pose = bf_mod.BazaarPose(x=-200.0, y=-250.0, yaw_deg=0.0, inliers=20, keyframe="south")
        nav_pose_recovered = bf_mod.BazaarPose(x=-255.0, y=-210.0, yaw_deg=0.0, inliers=20, keyframe="south")

        def _run_nav_case(nav_outcome):
            nav_calls = {"n": 0}

            def _fake_nav(*_a, **_kw):
                nav_calls["n"] += 1
                return None if nav_calls["n"] == 1 else nav_pose_recovered

            cross_mock = Mock(return_value=init_pose)
            fish_spot_mock = Mock(return_value=bf_mod.SpotStop(0, 0, 0))
            ok, dismiss_mock, tracker = self._run_bazaar_action_with_guard(
                guard_outcomes=[NetworkOk(frame=dummy_frame), nav_outcome],
                acquire_pose=init_pose,
                navigate_to_spot=_fake_nav,
                fish_current_spot=fish_spot_mock,
                cross_bridge=cross_mock,
            )
            return ok, dismiss_mock, cross_mock, fish_spot_mock, tracker

        # Case 1: NetworkRecovered skips popup dismissal and re-navigates cleanly.
        ok_rec, dismiss_rec, cross_rec, fish_rec, _ = _run_nav_case(
            NetworkRecovered(frame=dummy_frame, retries_in_window=1)
        )
        self.assertTrue(ok_rec)
        dismiss_rec.assert_not_called()
        fish_rec.assert_called_once()
        cross_rec.assert_not_called()

        # Case 2: NetworkFatal sets stop_patrol=True and aborts without crossing bridge.
        ok_fat, dismiss_fat, cross_fat, fish_fat, tracker_fat = _run_nav_case(
            NetworkFatal(reason="reconnect_timeout", message="重连超时", frame=dummy_frame)
        )
        self.assertFalse(ok_fat)
        dismiss_fat.assert_not_called()
        fish_fat.assert_not_called()
        cross_fat.assert_not_called()
        self.assertEqual(tracker_fat.finish.call_args.kwargs.get("status"), "interrupted")

    def test_bazaar_cross_bridge_recovery_skips_popup_dismiss_and_updates_next_pose(self) -> None:
        from obsyc.agent.action import bazaar_bridge_fishing as bf_mod

        dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        south_pose = bf_mod.BazaarPose(x=-200.0, y=-250.0, yaw_deg=0.0, inliers=20, keyframe="south")
        north_pose = bf_mod.BazaarPose(x=200.0, y=250.0, yaw_deg=180.0, inliers=20, keyframe="north")
        acquire_poses = [south_pose, north_pose]
        nav_poses_received: list[object] = []

        def _fake_nav(_rt, _ad, _loc, pose, **_kw):
            nav_poses_received.append(pose)
            return pose

        # Finish 2 south-bank spots (SpotDone), cross bridge -> None -> recover north_pose -> 3rd spot stops.
        spot_results = [bf_mod.SpotDone(0, 0, 0), bf_mod.SpotDone(0, 0, 0), bf_mod.SpotStop(0, 0, 0)]
        ok, dismiss_mock, _ = self._run_bazaar_action_with_guard(
            guard_outcomes=[NetworkOk(frame=dummy_frame), NetworkRecovered(frame=dummy_frame, retries_in_window=1)],
            acquire_pose=lambda *_a, **_kw: acquire_poses.pop(0),
            navigate_to_spot=_fake_nav,
            fish_current_spot=Mock(side_effect=lambda *_a, **_kw: spot_results.pop(0)),
            cross_bridge=Mock(return_value=None),
            estimate_pose=(None, None),
        )
        self.assertTrue(ok)
        dismiss_mock.assert_not_called()
        self.assertEqual(len(nav_poses_received), 3)
        self.assertIs(nav_poses_received[2], north_pose)


if __name__ == "__main__":
    unittest.main()
