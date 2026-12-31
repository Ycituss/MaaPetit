"""Synthetic stove screens and a fake runtime for the cooking tests, and the stove loop under test.

The screens, the runtime and the scenarios of ``test_cooking_stove_replay`` started as copies of the
ones the earlier auto-cook loop was tested with (``test_cooking_vision``, 854ebd5e).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from obsyc.agent.cooking.vision import CookingVision
from obsyc.agent.cooking.vision.slots import SLOT_SWATCH_NORMAL_BGR
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock.units import QUALITIES
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.cooking.stove.l3.cook import CookListener, CookOrder, CookRules, StoveTimings
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from tests.cooking_stock_parts import held_to

ROOT = Path(__file__).resolve().parents[1]


class LoopResult(NamedTuple):
    succeeded: bool
    rounds: int
    stop_reason: str
    hq_cancels: int
    esc_presses: int
    hq_confirms: int
    quantity_clicks: int


def stove_vision(ops, vision=None):
    """The stove's L2, alone over ``ops``."""
    return CookingStoveVision(ops, CookingPages(ops), vision)


def cook_with(macros, *, selected=None, max_stars=3, **keywords):
    """``StoveMacros.cook`` with all it takes as one flat list of keywords. The chosen slots are held to ``max_stars``, and to
    ``max_quality`` like all of them."""
    def those_of(kind):
        return kind(**{name: keywords.pop(name) for name in kind.__dataclass_fields__ if name in keywords})

    rules, listener, stock = those_of(CookRules), those_of(CookListener), Ledger()
    stock.saw(selected or {})
    keywords = {"keep": (), "max_rank": QUALITIES.index(keywords.pop("max_quality", "blue")), **keywords}
    keywords["choices"] = [held_to(choice, keywords["max_rank"], max_stars) for choice in keywords.get("choices", ())]
    run = macros.cook(CookOrder(**keywords), rules, stock=stock, listener=listener)
    if selected is not None:
        selected.update({name: stock.shown(name) for name in selected})  # less what the rounds took
    return run


def cook_loop(runtime, vision, *, max_rounds=0, max_quality="blue", auto_max_batch=True,
              miracle_feast_screenshot_dir=None, miracle_feast_screenshot_mask_uid=True,
              settle_sec=0.35, double_check_sec=0.14, poll_sec=0.10, start_wait_sec=3.0,
              post_click_timeout_sec=4.5, retry_after_sec=1.8, disabled_confirm_sec=0.80,
              hq_confirm_retry_sec=0.50, round_clear_timeout_sec=22.0, quantity_click_delay_sec=0.12,
              stop_when_daily_full=False, max_portions=0):
    """Cook on the stove macros over a fake runtime, with the timings as plain keywords."""
    timings = StoveTimings(settle=settle_sec, double_check=double_check_sec, poll=poll_sec,
                           start_wait=start_wait_sec, post_click=post_click_timeout_sec,
                           retry_after=retry_after_sec, disabled_confirm=disabled_confirm_sec,
                           hq_confirm_retry=hq_confirm_retry_sec, round_clear=round_clear_timeout_sec,
                           quantity_delay=quantity_click_delay_sec)
    stove = stove_vision(RuntimeOps(runtime), vision)
    run = cook_with(
        StoveMacros(stove, timings), max_rounds=max_rounds, max_portions=max_portions, max_quality=max_quality,
        auto_max=auto_max_batch, stop_when_daily_full=stop_when_daily_full, screenshots=miracle_feast_screenshot_dir,
        mask_uid=miracle_feast_screenshot_mask_uid)
    succeeded = run.stop_reason not in ("missing_templates", "cooking_ui_not_found")
    return LoopResult(succeeded, run.rounds, run.stop_reason, run.hq_cancels, run.esc_presses,
                      run.hq_confirms, run.quantity_clicks)


def paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
    bgr = rgba[:, :, :3].astype(np.float32)
    dst = canvas[y : y + h, x : x + w].astype(np.float32)
    canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


def draw_slot(canvas: np.ndarray, cx: int, cy: int, bg_bgr: tuple[int, int, int]) -> None:
    """Draw a synthetic right-column circular ingredient slot with cream rim and colored interior."""
    cv2.circle(canvas, (cx, cy), 36, (230, 244, 246), -1)
    cv2.circle(canvas, (cx, cy), 31, bg_bgr, -1)
    # Paint an arbitrary colorful icon in the center + top-right swap + bottom-right count badge.
    cv2.circle(canvas, (cx, cy), 17, (190, 110, 40), -1)
    cv2.circle(canvas, (cx + 22, cy - 22), 10, (55, 58, 60), -1)
    cv2.rectangle(canvas, (cx + 4, cy + 16), (cx + 36, cy + 34), (242, 244, 238), -1)


def draw_hq_modal(canvas: np.ndarray, title_bgr: np.ndarray, cancel_bgr: np.ndarray) -> None:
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


def draw_quantity_bar(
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


class FakeStoveRuntime:
    """Deterministic offline runtime double for stove state-machine tests."""

    def __init__(self, frames: list[np.ndarray]):
        self._frames = list(frames)
        self._idx = 0
        self.stopped = False
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[int] = []
        self.logs: list[str] = []

    def ocr(self, *, roi, frame):
        return []

    def capture(self) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.clicks.append((int(x), int(y)))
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


class StoveScreens:
    """The cooking screen, the cutscene, the reward and the quality dialog (mix into a TestCase, or
    call ``setUpClass`` and use an instance)."""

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
            draw_slot(frame, 1206, cy, color)
        return frame

    def _make_skip_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (60, 80, 100), dtype=np.uint8)
        paste_rgba(frame, self.esc_rgba, 1127, 31)
        paste_rgba(frame, self.ico_rgba, 1229, 30)
        return frame

    def _make_reward_screen(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (55, 78, 84), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        ch, cw = self.cont_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        frame[649 : 649 + ch, 590 : 590 + cw] = self.cont_bgr
        return frame

    def _make_feast(self) -> np.ndarray:
        frame = np.zeros((720, 1280, 3), np.uint8)
        path = self.tpl_dir / "cook_miracle_fork.png"
        frame[27:72, 46:72] = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return frame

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


class StallScreens:
    """The screens of the stalls after the 8 s menu gate, 16:9."""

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

    def _make_main_16x9(self) -> np.ndarray:
        frame = np.full((720, 1280, 3), (210, 214, 218), dtype=np.uint8)
        bh, bw = self.start_btn_bgr.shape[:2]
        frame[658 : 658 + bh, 1058 : 1058 + bw] = self.start_btn_bgr
        normal = tuple(int(c) for c in SLOT_SWATCH_NORMAL_BGR)
        draw_slot(frame, 1206, 322, normal)
        draw_slot(frame, 1206, 415, normal)
        return frame

    def _make_reward_16x9(self, *, with_continue: bool = True) -> np.ndarray:
        frame = np.full((720, 1280, 3), (42, 60, 68), dtype=np.uint8)
        th, tw = self.title_bgr.shape[:2]
        frame[158 : 158 + th, 615 : 615 + tw] = self.title_bgr
        if with_continue:
            ch, cw = self.cont_bgr.shape[:2]
            frame[649 : 649 + ch, 590 : 590 + cw] = self.cont_bgr
        return frame
