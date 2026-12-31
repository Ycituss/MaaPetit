"""Offline regression tests for safe auto-eating and AFK fishing blocking-popup recovery."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent import fishing_shared as fs_mod
from obsyc.agent.action.assist.kinds.dialogue import match_dialogue_choice_blacklist
from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST
from obsyc.agent.daily.runtime import FULL_ROI, OCRHit
from obsyc.agent.fishing_shared import _perform_fishing_eat
from obsyc.agent.fishing_vision import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    BLOCKING_DISMISS_POINT,
    FRIEND_SUMMARY_TITLE_ROI,
    _matches_blocking_overlay_texts,
    detect_friend_summary_popup,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    recover_pre_eat_daily_card,
    run_reel_loop,
)
from obsyc.agent.game_view import GameViewport, hud_roi, hud_x, panel_roi, panel_x
from obsyc.agent.stamina.engine import dismiss_overeat_confirm, perform_safe_eat
from obsyc.agent.stamina.recovery import RecoveryGuard
from obsyc.agent.stamina.vision import (
    FOOD_SLOT_ROI,
    FOOD_Z_ROI,
    FoodStatus,
    FoodVision,
    LOW_STAMINA_STRIP_ROI,
    LOW_STAMINA_TOAST_CC_THRESHOLD,
    LOW_STAMINA_TOAST_ROI,
    OVEREAT_BUBBLE_ROI,
    OVEREAT_CHOICE_ROI,
    VK_ESCAPE,
    VK_Z,
    is_food_bag,
    is_miracle_food_confirm_texts,
    is_overeat_confirm_texts,
)
from obsyc.agent.ui_overlays import dismiss_line_loss_reward, recover_unknown_fishing_overlay
from obsyc.agent.vision import anisotropic_scale

from tests._fishing_fakes import FakeFoodVision, FakeRuntime


class _LabeledFrame(np.ndarray):
    label: str

    def __str__(self) -> str:
        return self.label


def _labeled_frame(label: str) -> _LabeledFrame:
    arr = np.zeros((16, 16, 3), dtype=np.uint8).view(_LabeledFrame)
    arr.label = label
    return arr


@dataclass(frozen=True)
class _FakeOCRHit:
    text: str
    box: tuple[int, int, int, int] = (500, 420, 80, 32)


class _FakeRuntime:
    capture_vertical_scale = 1.0

    def __init__(self, frames: list[str], ocr_by_frame: dict[str, list[_FakeOCRHit]]):
        self._frames = list(frames)
        self._ocr_by_frame = ocr_by_frame
        self._idx = 0
        self.stopped = False
        self.keys: list[int] = []
        self.clicks: list[tuple[int, int]] = []
        self.clicked_boxes: list[tuple[int, int, int, int]] = []
        self.logs: list[str] = []

    def capture(self):
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
        else:
            f = self._frames[-1]
        return _labeled_frame(f) if isinstance(f, str) else f

    def diagnostic(self, *args, **kwargs): pass

    def sleep(self, _seconds: float) -> None:
        return None

    def press_key(self, target, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.keys.append(VK_Z if target == "food" else target)
        return True

    def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
        del post_delay, hold_alt
        self.clicks.append((x, y))
        return True

    def click_box(self, box, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.clicked_boxes.append(tuple(box))
        return True

    def ocr(self, *, roi=None, frame=None):
        del roi
        return list(self._ocr_by_frame.get(str(frame), ()))

    def find_text(self, patterns, *, roi=None, frame=None):
        del roi
        hits = self._ocr_by_frame.get(str(frame), ())
        for pat in (patterns if isinstance(patterns, (list, tuple)) else (patterns,)):
            for hit in hits:
                if pat in hit.text:
                    return hit
        return None

    def log(self, text: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(text)


class _FakeFoodVision:
    def __init__(self, state_map: dict[str, tuple[bool, bool, bool]]):
        self._state_map = state_map

    def is_hud_visible(self, frame) -> bool:
        return self._state_map.get(str(frame), (False, False, False))[0]

    def inspect(self, frame) -> FoodStatus:
        hud, zero, cfg = self._state_map.get(str(frame), (False, False, False))
        if not zero:
            return FoodStatus(False, False, False)
        return FoodStatus(hud_visible=hud, hunger_zero=True, food_configured=cfg)


class _FakeFishingVision:
    rod_action_ready = True
    tool_tab_ready = True

    def __init__(self, *, equipped_frames: set[str], tab_visible_frames: set[str]):
        self._equipped = equipped_frames
        self._tab = tab_visible_frames

    def is_fishing_rod_equipped(self, frame) -> bool:
        return str(frame) in self._equipped

    def is_fishing_rod_active(self, frame) -> bool:
        return False

    def is_tool_visible(self, frame) -> bool:
        return str(frame) in self._tab


class TestSafeEatingAndOvereatRecovery(unittest.TestCase):
    def test_food_bag_needs_both_consumables_and_quick_slot(self) -> None:
        vision = FoodVision()
        for scale in (1.0, 0.744):
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            for name, x, y in (("tab", 1195, 189), ("slot", 114, 587)):
                icon = anisotropic_scale(vision._load_gray(f"food_bag_{name}.png"), 1.0, scale)
                h, w = icon.shape
                x = hud_x(x, scale)
                frame[y:y+h, x:x+w] = icon[:, :, None]
                self.assertEqual(is_food_bag(frame, scale), name == "slot")
            frame[:, 1080:] = 0
            self.assertFalse(is_food_bag(frame, scale))

    def test_overeat_confirm_text_matching(self) -> None:
        self.assertTrue(is_overeat_confirm_texts(["现在似乎还不是很饿，", "需要吃饭吗？"]))
        self.assertTrue(is_overeat_confirm_texts(["似乎还是很饱，", "即便再吃也无法增"]))
        self.assertTrue(is_overeat_confirm_texts(["角色还不是很饿，继续食用将无法完全恢复力气", "取消", "确认"]))
        self.assertTrue(is_overeat_confirm_texts(["当前饱食度已满，是否继续食用？"]))
        self.assertFalse(is_overeat_confirm_texts(["种星月卡每日福利", "点击任意处领取奖励"]))
        self.assertFalse(is_overeat_confirm_texts(["获得物品", "点击屏幕继续"]))

    def test_overeat_rois_cover_real_dialogue_bubble_and_choice_capsules(self) -> None:
        def _box_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
            ix, iy, iw, ih = inner
            ox, oy, ow, oh = outer
            return ix >= ox and iy >= oy and (ix + iw) <= (ox + ow) and (iy + ih) <= (oy + oh)

        # Real 1280x720 measurements from in-game overeat prompt screenshot:
        continue_pill = (862, 354, 125, 46)
        cancel_pill = (862, 410, 88, 47)
        bubble_text = (537, 574, 194, 58)
        self.assertTrue(_box_inside(continue_pill, OVEREAT_CHOICE_ROI))
        self.assertTrue(_box_inside(cancel_pill, OVEREAT_CHOICE_ROI))
        self.assertTrue(_box_inside(bubble_text, OVEREAT_BUBBLE_ROI))

    def test_dismiss_overeat_confirm_uses_choice_roi_and_clicks_cancel(self) -> None:
        continue_box = (862, 354, 125, 46)
        cancel_box = (862, 410, 88, 47)
        seen_rois: list[tuple[int, int, int, int]] = []

        class _RoiAwareRuntime(_FakeRuntime):
            def ocr(self, *, roi=None, frame=None):
                del frame
                seen_rois.append(tuple(roi))
                if tuple(roi) == OVEREAT_CHOICE_ROI:
                    return [
                        _FakeOCRHit("继续食用", box=continue_box),
                        _FakeOCRHit("取消", box=cancel_box),
                    ]
                if tuple(roi) == OVEREAT_BUBBLE_ROI:
                    return [_FakeOCRHit("现在似乎还不是很饿，需要吃饭吗？", box=(537, 574, 194, 58))]
                return []

        rt = _RoiAwareRuntime(frames=["prompt"], ocr_by_frame={})
        self.assertTrue(dismiss_overeat_confirm(rt, "prompt"))
        # Both prompts share the choice labels. Read the bubble before choosing.
        self.assertEqual(seen_rois, [OVEREAT_CHOICE_ROI, OVEREAT_BUBBLE_ROI])
        self.assertEqual(rt.clicked_boxes, [cancel_box])
        self.assertEqual(rt.keys, [])

    def test_dialogue_choice_blacklist_protects_continue_eating_option(self) -> None:
        matched = match_dialogue_choice_blacklist(
            ["继续食用", "取消"],
            DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
        )
        self.assertEqual(matched, "继续食用")

    def test_dual_track_low_stamina_toast_triggers_eat_when_hunger_nonzero(self) -> None:
        fv = FoodVision()
        self.assertTrue(fv.ready)
        self.assertTrue(fv.toast_ready)
        self.assertIsNotNone(fv._z_tpl)
        self.assertIsNotNone(fv._empty_gray)
        self.assertIsNotNone(fv._no_stamina_gray)

        def _make_frame(*, with_toast: bool, configured_food: bool, pill_dark_bgr=(66, 72, 79)):
            frame = np.full((720, 1280, 3), (210, 222, 220), dtype=np.uint8)
            # Place either empty placeholder or a colorful dish inside FOOD_SLOT_ROI first,
            # then overlay the bottom-edge [Z] keycap inside FOOD_Z_ROI (matching real HUD layering).
            fx, fy, fw, fh = FOOD_SLOT_ROI
            if configured_food:
                frame[fy : fy + fh, fx : fx + fw] = (40, 180, 210)
            else:
                eh, ew = fv._empty_gray.shape[:2]
                empty_bgr = np.repeat(fv._empty_gray[:, :, None], 3, axis=2)
                frame[fy + 4 : fy + 4 + eh, fx + 4 : fx + 4 + ew] = empty_bgr
            zx, zy, _, _ = FOOD_Z_ROI
            zh, zw = fv._z_tpl.shape[:2]
            frame[zy + 4 : zy + 4 + zh, zx + 4 : zx + 4 + zw] = fv._z_tpl
            if with_toast:
                # Paint the top-center dark toast pill and paste the "没有力气" glyphs.
                frame[162:208, 410:872] = pill_dark_bgr
                th, tw = fv._no_stamina_gray.shape[:2]
                toast_bgr = np.repeat(fv._no_stamina_gray[:, :, None], 3, axis=2)
                frame[173 : 173 + th, 432 : 432 + tw] = toast_bgr
            return frame

        # Non-zero hunger + low-stamina toast + configured food -> triggers Track 2!
        st_pos = fv.inspect(_make_frame(with_toast=True, configured_food=True))
        self.assertTrue(st_pos.hud_visible)
        self.assertFalse(st_pos.hunger_zero)
        self.assertTrue(st_pos.low_stamina_toast)
        self.assertTrue(st_pos.food_configured)
        self.assertTrue(st_pos.should_eat)
        self.assertGreaterEqual(st_pos.toast_score, LOW_STAMINA_TOAST_CC_THRESHOLD)

        # Non-zero hunger + low-stamina toast + EMPTY food slot -> must NOT press Z!
        st_empty = fv.inspect(_make_frame(with_toast=True, configured_food=False))
        self.assertTrue(st_empty.hud_visible)
        self.assertTrue(st_empty.low_stamina_toast)
        self.assertFalse(st_empty.food_configured)
        self.assertFalse(st_empty.should_eat)

        for offset_y in (-5, 36):
            with self.subTest(offset_y=offset_y):
                for configured_food in (True, False):
                    frame = _make_frame(with_toast=True, configured_food=configured_food)
                    shifted = cv2.warpAffine(
                        frame,
                        np.float32([[1, 0, 0], [0, 0.9, offset_y]]),
                        (1280, 720),
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    # The toast and the food slot are anchored to different parts of the HUD.
                    frame[:240] = shifted[:240]
                    status = fv.inspect(frame)
                    self.assertTrue(status.low_stamina_toast)
                    self.assertEqual(status.should_eat, configured_food)

        unrelated = _make_frame(with_toast=False, configured_food=True)
        unrelated[148:185, 585:695] = (66, 72, 79)
        unrelated[197:221, 432:498] = fv._no_stamina_gray[:, :, None]
        self.assertFalse(fv.inspect(unrelated).should_eat)

        # Dark toast pill WITHOUT "没有力气" text (e.g. another toast) -> rejected!
        other_toast = _make_frame(with_toast=False, configured_food=True)
        other_toast[162:208, 410:872] = (66, 72, 79)
        sx, sy, sw, sh = LOW_STAMINA_STRIP_ROI
        self.assertEqual(other_toast[sy : sy + sh, sx : sx + sw].shape[:2], (sh, sw))
        st_other = fv.inspect(other_toast)
        self.assertFalse(st_other.low_stamina_toast)
        self.assertFalse(st_other.should_eat)

    def test_tool_rejection_is_distinct_from_a_low_stamina_message(self) -> None:
        vision = FoodVision()
        frame = np.full((720, 1280, 3), 180, np.uint8)
        frame[162:208, 530:750] = (47, 49, 53)
        frame[171:198, 549:731] = vision._ui_blocked_gray[:, :, None]
        self.assertTrue(vision.eat_rejected(frame))
        self.assertFalse(vision.inspect(frame).low_stamina_toast)
        frame[162:208, 410:872] = (66, 72, 79)
        h, w = vision._no_stamina_gray.shape
        frame[173:173 + h, 432:432 + w] = vision._no_stamina_gray[:, :, None]
        self.assertTrue(vision.inspect(frame).low_stamina_toast)
        self.assertFalse(vision.eat_rejected(frame))

    def test_shifted_watering_and_fullscreen_food_hud(self) -> None:
        vision = FoodVision()
        self.assertTrue(vision.ready)

        def frame_for(key_xy, *, scale_y, empty=False, extra_digit=False, noise=False):
            frame = np.full((720, 1280, 3), (184, 145, 79), dtype=np.uint8)
            key = vision._z_tpl
            zero = vision._zero_mask
            zx, zy = key_xy
            ki = cv2.resize(key, (key.shape[1], round(key.shape[0] * scale_y)))
            h, w = ki.shape[:2]
            frame[zy:zy + h, zx:zx + w] = ki
            zero = cv2.resize(zero, (16, round(zero.shape[0] * scale_y)), interpolation=cv2.INTER_NEAREST)
            dy, dx = zy - 31, zx - 61
            dh, dw = zero.shape[:2]
            patch = frame[dy:dy + dh, dx:dx + dw]
            patch[zero > 127] = (45, 125, 240)
            if extra_digit:
                frame[dy + 3:dy + dh - 2, dx - 4:dx - 1] = (45, 125, 240)
            if noise:
                frame[dy - 12:dy - 8, dx + 9:dx + 20] = (45, 125, 240)
            if empty:
                image = vision._empty_gray
                ih, iw = image.shape
                frame[zy - 35:zy - 35 + ih, zx - 5:zx - 5 + iw] = image[:, :, None]
            return frame

        for key_xy, scale_y in (((1080, 590), 1.0), ((1097, 599), 1.05), ((1080, 606), 0.9)):
            with self.subTest(key_xy=key_xy, scale_y=scale_y):
                frame = frame_for(key_xy, scale_y=scale_y, noise=True)
                self.assertTrue(vision.is_hud_visible(frame))
                self.assertTrue(vision.inspect(frame).should_eat)
                status = vision.inspect(frame_for(key_xy, scale_y=scale_y, empty=True))
                self.assertTrue(status.hunger_zero)
                self.assertFalse(status.food_configured)
                self.assertFalse(status.should_eat)
                self.assertFalse(vision.inspect(frame_for(key_xy, scale_y=scale_y, extra_digit=True)).should_eat)

    def test_resident_idle_zero_without_toast_handles_dim_and_warm_scenes(self) -> None:
        vision = FoodVision()
        key = vision._z_tpl
        zero = vision._zero_shape

        def render(background, digit, *, extra_digit=False, empty=False, eight=False):
            frame = np.full((720, 1280, 3), background, dtype=np.uint8)
            frame[592:592 + key.shape[0], 1080:1080 + key.shape[1]] = key
            glyph = frame[564:580, 1025:1036]
            glyph[zero > 0] = digit
            if extra_digit:
                frame[564:580, 1019:1023] = digit
            if eight:
                glyph[7:9] = digit
            if empty:
                icon = vision._empty_gray
                frame[557:557 + icon.shape[0], 1075:1075 + icon.shape[1]] = icon[:, :, None]
            return frame

        for background, digit in (((74, 90, 80), (22, 63, 123)), ((65, 131, 184), (43, 119, 220))):
            with self.subTest(background=background):
                frame = render(background, digit)
                self.assertTrue(vision.inspect(frame).should_eat)
                no_key = frame.copy()
                no_key[592:592 + key.shape[0], 1080:1080 + key.shape[1]] = background
                self.assertFalse(vision.inspect(no_key).should_eat)
                self.assertTrue(vision.recheck_zero(frame).should_eat)
                self.assertFalse(vision.inspect_resident(frame, hud_clear=True, now=1.0).should_eat)
                self.assertFalse(vision.inspect_resident(frame, hud_clear=False, now=1.6).should_eat)
                self.assertFalse(vision.inspect_resident(frame, hud_clear=True, now=2.2).should_eat)
                self.assertFalse(vision.inspect_resident(frame, hud_clear=True, now=6.0).should_eat)
                status = vision.inspect_resident(frame, hud_clear=True, now=6.6)
                self.assertTrue(status.should_eat)
                self.assertFalse(status.low_stamina_toast)
                for kwargs in ({"extra_digit": True}, {"empty": True}, {"eight": True}):
                    bad = render(background, digit, **kwargs)
                    self.assertFalse(vision.inspect(bad).should_eat, kwargs)
                    self.assertFalse(vision.recheck_zero(bad).should_eat)
                    for now in (7.2, 7.8):
                        self.assertFalse(vision.inspect_resident(bad, hud_clear=True, now=now).should_eat, kwargs)

    def test_pre_eat_recheck_separates_dim_zero_from_blended_outline(self):
        vision = FoodVision()
        frame = np.full((720, 1280, 3), (36, 62, 35), dtype=np.uint8)
        key = vision._z_tpl
        frame[592:592 + key.shape[0], 1080:1080 + key.shape[1]] = key
        mask = np.array([list(row) for row in (
            "....+#+....", "..+#####...", ".########..", "+###..+###.",
            "###.....##.", "##+.....##.", "##......##.", "##......##+",
            "##......##.", "##......##.", "##......##.", "###.....##.",
            "###+...###.", "+###..###+.", ".+#######..", "....####...",
        )])
        patch = frame[564:580, 1026:1037]
        patch[mask == "#"] = (25, 65, 125)
        patch[mask == "+"] = (25, 73, 125)
        self.assertFalse(vision.inspect(frame).should_eat)
        self.assertTrue(vision.recheck_zero(frame).should_eat)
        frame[564:580, 1020:1024] = (25, 65, 125)
        self.assertFalse(vision.recheck_zero(frame).should_eat)

    def test_resident_zero_on_amber_ground_or_with_a_blended_edge(self) -> None:
        # 75-food HUD at 1440p, downsampled. '+' is a partially covered
        # boundary pixel that makes the apparent digit one column wider.
        glyph = np.array([list(row) for row in (
            "....###+....", "..#######...", ".#########..", ".###+..###+.",
            "+###....###.", "###.....###.", "###.....###.", "###.....###+",
            "###.....###+", "###.....###+", "###.....###.", "###+....###.",
            "+###...+###.", ".#########..", ".+########..", "...######...",
        )])
        for background in ((37, 109, 45), (45, 139, 194)):
            with self.subTest(background=background):
                vision = FoodVision()
                frame = np.full((720, 1280, 3), background, dtype=np.uint8)
                key = vision._z_tpl
                frame[592:592 + key.shape[0], 1080:1080 + key.shape[1]] = key
                patch = frame[564:580, 1026:1038]
                patch[glyph == "#"] = (42, 98, 191)
                patch[glyph == "+"] = (48, 98, 139)
                self.assertTrue(vision.inspect(frame).should_eat)
                self.assertFalse(vision.inspect_resident(frame, hud_clear=True, now=0).should_eat)
                self.assertTrue(vision.inspect_resident(frame, hud_clear=True, now=0.6).should_eat)

                for x0, y0, x1, y1 in ((1020, 564, 1024, 580), (1028, 571, 1036, 574)):
                    # A neighboring digit (10) or a second hole (8) must not trigger.
                    bad = frame.copy()
                    bad[y0:y1, x0:x1] = (42, 98, 191)
                    for now in (1.2, 1.8):
                        self.assertFalse(vision.inspect_resident(bad, hud_clear=True, now=now).should_eat)

    def test_resident_thick_zero_on_yellow_grass_with_no_toast(self) -> None:
        # Downsampled 1440p axe HUD. Only the digit silhouette is needed.
        rows = (
            "...######...", "..########..", ".##########.", ".####..####.",
            "####...#####", *(["####....####"] * 7), "####...####.",
            ".##########.", ".#########..", "..########..", "....####....",
        )
        mask = np.array([[pixel == "#" for pixel in row] for row in rows])
        vision = FoodVision()
        frame = np.full((720, 1280, 3), (107, 219, 236), dtype=np.uint8)
        key = vision._z_tpl
        frame[593:593 + key.shape[0], 1080:1080 + key.shape[1]] = key
        frame[564:581, 1025:1037][mask] = (42, 98, 191)
        self.assertFalse(vision.inspect(frame).should_eat)
        self.assertFalse(vision.inspect_resident(frame, hud_clear=True, now=0.0).should_eat)
        self.assertTrue(vision.inspect_resident(frame, hud_clear=True, now=0.6).should_eat)

    def test_ultrawide_squeeze_keeps_food_hud_and_empty_slot_judgement(self) -> None:
        """21:9 squeezes the bottom-right [Z] HUD; `food_configured` must survive that.

        `normalize()` squeezes the whole 21:9 width into 1280 px, so the quick-eat HUD
        arrives `horizontal_scale` narrower (0.744) and shifted towards the right edge.
        Before the squeeze-aware detector the keycap never matched, `hud_visible` stayed
        False and every empty-slot check read as "快捷栏没食物了".
        """
        for size in ((1920, 1080), (3440, 1440), (2560, 1080), (3840, 1600)):
            viewport = GameViewport(size, 0, size[1])
            scale = viewport.horizontal_scale
            with self.subTest(size=size, scale=round(scale, 3)):
                vision = FoodVision(horizontal_scale_fn=lambda s=scale: s)

                def render(*, configured: bool, zero: bool = False) -> np.ndarray:
                    frame = np.full((720, 1280, 3), (210, 222, 220), dtype=np.uint8)
                    slot_x, slot_y, _, _ = hud_roi(FOOD_SLOT_ROI, scale)
                    if configured:
                        right = hud_x(FOOD_SLOT_ROI[0] + FOOD_SLOT_ROI[2], scale)
                        frame[slot_y + 4:slot_y + 48, slot_x + 4:right] = (40, 180, 210)
                    else:
                        icon = anisotropic_scale(vision._empty_gray, 1.0, scale)
                        ih, iw = icon.shape
                        frame[slot_y + 4:slot_y + 4 + ih, slot_x + 4:slot_x + 4 + iw] = icon[:, :, None]
                    key = anisotropic_scale(vision._z_tpl, 1.0, scale)
                    kh, kw = key.shape[:2]
                    key_x, key_y, _, _ = hud_roi(FOOD_Z_ROI, scale)
                    frame[key_y + 4:key_y + 4 + kh, key_x + 4:key_x + 4 + kw] = key
                    if zero:
                        glyph = anisotropic_scale(vision._zero_shape, 1.0, scale)
                        gh, gw = glyph.shape[:2]
                        zero_x = hud_x(FOOD_Z_ROI[0] + 4 - 61, scale)
                        zero_y = FOOD_Z_ROI[1] + 4 - 31
                        frame[zero_y:zero_y + gh, zero_x:zero_x + gw][glyph > 127] = (45, 125, 240)
                    return frame

                full = vision.inspect(render(configured=True))
                self.assertTrue(full.hud_visible)
                self.assertTrue(full.food_configured)
                self.assertFalse(full.should_eat)

                empty = vision.inspect(render(configured=False))
                self.assertTrue(empty.hud_visible)
                self.assertFalse(empty.food_configured)
                self.assertFalse(empty.should_eat)

                hungry = vision.inspect(render(configured=True, zero=True))
                self.assertTrue(hungry.hud_visible)
                self.assertTrue(hungry.food_configured)
                self.assertTrue(hungry.hunger_zero)
                self.assertTrue(hungry.should_eat)

                starved = vision.inspect(render(configured=False, zero=True))
                self.assertTrue(starved.hud_visible)
                self.assertTrue(starved.hunger_zero)
                self.assertFalse(starved.food_configured)
                self.assertFalse(starved.should_eat)

    def test_ultrawide_centred_stamina_toast_shrinks_into_the_16x9_band(self) -> None:
        """The `没有力气` toast is centred, so 21:9 shrinks it around the centre, not the edge."""
        for size in ((1920, 1080), (3440, 1440), (2560, 1080)):
            viewport = GameViewport(size, 0, size[1])
            scale = viewport.horizontal_scale
            with self.subTest(size=size, scale=round(scale, 3)):
                vision = FoodVision(horizontal_scale_fn=lambda s=scale: s)
                frame = np.full((720, 1280, 3), (210, 222, 220), dtype=np.uint8)
                slot_x, slot_y, _, _ = hud_roi(FOOD_SLOT_ROI, scale)
                frame[slot_y + 4:slot_y + 48, slot_x + 4:slot_x + 44] = (40, 180, 210)
                key = anisotropic_scale(vision._z_tpl, 1.0, scale)
                key_x, key_y, _, _ = hud_roi(FOOD_Z_ROI, scale)
                frame[key_y + 4:key_y + 4 + key.shape[0], key_x + 4:key_x + 4 + key.shape[1]] = key

                toast_x, toast_y, toast_w, toast_h = panel_roi(LOW_STAMINA_TOAST_ROI, scale)
                frame[toast_y + 26:toast_y + 72, toast_x:toast_x + toast_w] = (66, 72, 79)
                glyph = anisotropic_scale(vision._no_stamina_gray, 1.0, scale)
                gh, gw = glyph.shape
                glyph_x = panel_x(LOW_STAMINA_TOAST_ROI[0] + 22, scale)
                frame[toast_y + 37:toast_y + 37 + gh, glyph_x:glyph_x + gw] = np.repeat(
                    glyph[:, :, None], 3, axis=2
                )

                status = vision.inspect(frame)
                self.assertTrue(status.hud_visible)
                self.assertTrue(status.food_configured)
                self.assertTrue(status.low_stamina_toast)
                self.assertGreaterEqual(status.toast_score, LOW_STAMINA_TOAST_CC_THRESHOLD)
                self.assertTrue(status.should_eat)

    def test_perform_safe_eat_waits_for_slow_animation_without_double_z(self) -> None:
        # Hunger stays 0 for 3 polls while chewing (~1.5-2.0s), then updates to >0 on poll 4.
        rt = _FakeRuntime(
            frames=["zero", "zero", "zero", "full"],
            ocr_by_frame={},
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "full": (True, False, True),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=3.6,
            poll_interval_s=0.01,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 1)
        self.assertEqual(str(latest), "full")
        # Must press Z exactly ONCE — no premature double-Z!
        self.assertEqual(rt.keys, [VK_Z])

    def test_perform_safe_eat_cancels_overeat_modal_and_stops_loop(self) -> None:
        cancel_box = (480, 460, 110, 38)
        rt = _FakeRuntime(
            frames=["modal", "full"],
            ocr_by_frame={
                "modal": [
                    _FakeOCRHit("现在还不是很饿，继续食用将无法恢复力气"),
                    _FakeOCRHit("取消", box=cancel_box),
                    _FakeOCRHit("确认", box=(680, 460, 110, 38)),
                ],
                "full": [],
            },
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "modal": (False, False, False),
            "full": (True, False, True),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.01,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(str(latest), "full")
        self.assertEqual(rt.keys, [VK_Z])
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    def test_dismiss_overeat_confirm_falls_back_to_escape(self) -> None:
        rt = _FakeRuntime(
            frames=["modal"],
            ocr_by_frame={
                "modal": [_FakeOCRHit("角色还不是很饿，无法完全恢复体力")],
            },
        )
        self.assertTrue(dismiss_overeat_confirm(rt, "modal"))
        self.assertEqual(rt.keys, [VK_ESCAPE])
        self.assertEqual(rt.clicked_boxes, [])

    def test_dismiss_overeat_confirm_waits_for_delayed_cancel_capsule(self) -> None:
        cancel_box = (881, 418, 47, 29)
        rt = _FakeRuntime(
            frames=["choices_ready"],
            ocr_by_frame={
                "bubble_only": [_FakeOCRHit("似乎还是很饱，"), _FakeOCRHit("即便再吃也无法增")],
                "choices_ready": [
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
            },
        )
        self.assertTrue(dismiss_overeat_confirm(rt, "bubble_only"))
        self.assertEqual(rt.clicked_boxes, [cancel_box])
        self.assertEqual(rt.keys, [])

    def test_perform_safe_eat_waits_for_idle_hud_and_accepts_full_hidden_z(self) -> None:
        # Reproduce the exact 03:26 / 05:46 race:
        # - `eating_flicker`: [Z] still visible, orange `0` momentarily flickers off while Tab is hidden.
        # - `idle_still_zero`: Tab returns ~30ms before orange `0` flips to full.
        # - `idle_full_hidden_z`: Tab is back, hunger is full, and game auto-hides the [Z] widget.
        rt = _FakeRuntime(
            frames=["eating_zero", "eating_flicker", "idle_still_zero", "idle_full_hidden_z"],
            ocr_by_frame={},
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "eating_zero": (True, True, True),
            "eating_flicker": (True, False, True),
            "idle_still_zero": (True, True, True),
            "idle_full_hidden_z": (False, False, False),
        })
        idle_frames = {"idle_still_zero", "idle_full_hidden_z"}
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=4.2,
            poll_interval_s=0.01,
            idle_hud_ready_fn=lambda f: str(f) in idle_frames,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 1)
        self.assertEqual(str(latest), "idle_full_hidden_z")
        self.assertEqual(rt.keys, [VK_Z])

    def test_perform_safe_eat_recovers_after_overeat_cancel_when_full_hides_z_hud(self) -> None:
        cancel_box = (881, 418, 47, 29)
        rt = _FakeRuntime(
            frames=["modal", "modal_closing", "idle_full_hidden_z"],
            ocr_by_frame={
                "modal": [
                    _FakeOCRHit("似乎还是很饱，"),
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "modal_closing": [],
                "idle_full_hidden_z": [],
            },
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "modal": (False, False, False),
            "modal_closing": (False, False, False),
            "idle_full_hidden_z": (False, False, False),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=4.2,
            poll_interval_s=0.01,
            idle_hud_ready_fn=lambda f: str(f) == "idle_full_hidden_z",
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(str(latest), "idle_full_hidden_z")
        self.assertEqual(rt.keys, [VK_Z])
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    def test_perform_safe_eat_recovers_after_overeat_cancel_without_idle_hud_fn_when_z_autohides(self) -> None:
        cancel_box = (881, 418, 47, 29)
        rt = _FakeRuntime(
            frames=["modal", "idle_full_hidden_z"],
            ocr_by_frame={
                "modal": [
                    _FakeOCRHit("似乎还是很饱，"),
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "idle_full_hidden_z": [],
            },
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "modal": (False, False, False),
            "idle_full_hidden_z": (False, False, False),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.01,
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(str(latest), "idle_full_hidden_z")
        self.assertEqual(rt.keys, [VK_Z])
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    def test_unpacked_cn_en_overeat_and_miracle_dish_texts(self) -> None:
        # Game TextMap 4692 / 4695 / 4698 / 4700 / 4701 (CN + EN, including line wraps)
        self.assertTrue(is_overeat_confirm_texts(["It seems I'm still full.", "Eating more won't increase my strength."]))
        self.assertTrue(is_overeat_confirm_texts(["You don't seem very", "hungry right now.", "Still want to eat?"]))
        self.assertTrue(is_overeat_confirm_texts(["Still digesting my last meal, better wait until I need some strength."]))
        self.assertTrue(is_overeat_confirm_texts(["Eat More", "Cancel"]))
        self.assertFalse(is_overeat_confirm_texts(["难得烹饪出的海鲜汤，", "奇迹般的美味，确定食用吗？"]))
        self.assertTrue(is_miracle_food_confirm_texts(["难得烹饪出的海鲜汤，", "奇迹般的美味，确定食用吗？"]))
        self.assertTrue(
            is_miracle_food_confirm_texts(
                ["This exceptionally prepared dish is a", "miracle of flavor. Are you sure you want to consume it?"]
            )
        )
        self.assertFalse(is_miracle_food_confirm_texts(["似乎还是很饱，", "即便再吃也无法增加力气。"]))
        self.assertFalse(is_miracle_food_confirm_texts(["现在似乎还不是很饿，", "需要吃饭吗？"]))

    def test_dismiss_overeat_confirm_waits_for_sliding_cancel_capsule_to_settle(self) -> None:
        sliding_box = (1030, 412, 52, 28)
        settled_box = (881, 418, 47, 29)
        rt = _FakeRuntime(
            frames=["settled"],
            ocr_by_frame={
                "sliding": [
                    _FakeOCRHit("继续食用", box=(1010, 360, 80, 24)),
                    _FakeOCRHit("取消", box=sliding_box),
                ],
                "settled": [
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=settled_box),
                ],
            },
        )
        self.assertTrue(dismiss_overeat_confirm(rt, "sliding"))
        self.assertEqual(rt.clicked_boxes, [settled_box])
        self.assertEqual(rt.keys, [])

    def test_perform_safe_eat_retries_when_first_cancel_click_is_swallowed(self) -> None:
        cancel_box = (881, 418, 47, 29)
        alt_clicks: list[tuple[int, int, bool]] = []

        class _AltTrackingRuntime(_FakeRuntime):
            def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
                del post_delay
                alt_clicks.append((x, y, hold_alt))
                self.clicks.append((x, y))
                return True

        # First click leaves `"modal_stuck"` visible throughout cooldown; retry Alt+click closes it.
        rt = _AltTrackingRuntime(
            frames=[
                "modal",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "modal_stuck",
                "idle_full_hidden_z",
            ],
            ocr_by_frame={
                "modal": [
                    _FakeOCRHit("似乎还是很饱，"),
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "modal_stuck": [
                    _FakeOCRHit("似乎还是很饱，"),
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "idle_full_hidden_z": [],
            },
        )
        fv = _FakeFoodVision({
            "zero": (True, True, True),
            "modal": (False, False, False),
            "modal_stuck": (False, False, False),
            "idle_full_hidden_z": (False, False, False),
        })
        ok, eaten, latest = perform_safe_eat(
            rt,
            fv,
            "zero",
            max_attempts=2,
            settle_timeout_s=1.0,
            poll_interval_s=0.15,
            idle_hud_ready_fn=lambda f: str(f) == "idle_full_hidden_z",
        )
        self.assertTrue(ok)
        self.assertEqual(eaten, 0)
        self.assertEqual(str(latest), "idle_full_hidden_z")
        self.assertEqual(rt.keys, [VK_Z])
        self.assertEqual(rt.clicked_boxes, [cancel_box])
        self.assertTrue(any(hold_alt for _, _, hold_alt in alt_clicks))

    def test_perform_safe_eat_confirms_miracle_dish_and_completes_eating(self) -> None:
        # Both dialogue-choice (`继续食用`) and center-modal (`确定`) layouts must confirm eating
        # rather than cancelling when the player explicitly placed a miracle dish in `[Z]`.
        for mode, prompt_hits, expected_box in (
            (
                "dialogue_choice",
                [
                    _FakeOCRHit("难得烹饪出的奇迹鱼汤，奇迹般的美味，确定食用吗？", box=(480, 560, 300, 60)),
                    _FakeOCRHit("继续食用", box=(883, 364, 80, 24)),
                    _FakeOCRHit("取消", box=(881, 418, 47, 29)),
                ],
                (883, 364, 80, 24),
            ),
            (
                "center_modal",
                [
                    _FakeOCRHit("难得烹饪出的奇迹鱼汤，奇迹般的美味，确定食用吗？", box=(420, 310, 440, 64)),
                    _FakeOCRHit("取消", box=(460, 448, 84, 34)),
                    _FakeOCRHit("确定", box=(732, 448, 84, 34)),
                ],
                (732, 448, 84, 34),
            ),
        ):
            with self.subTest(mode=mode):
                rt = _FakeRuntime(
                    frames=["miracle_modal", "eating", "idle_full_hidden_z"],
                    ocr_by_frame={
                        "miracle_modal": prompt_hits,
                        "eating": [],
                        "idle_full_hidden_z": [],
                    },
                )
                fv = _FakeFoodVision({
                    "zero": (True, True, True),
                    "miracle_modal": (False, False, False),
                    "eating": (False, False, False),
                    "idle_full_hidden_z": (False, False, False),
                })
                ok, eaten, latest = perform_safe_eat(
                    rt,
                    fv,
                    "zero",
                    max_attempts=2,
                    settle_timeout_s=1.0,
                    poll_interval_s=0.01,
                    idle_hud_ready_fn=lambda f: str(f) == "idle_full_hidden_z",
                )
                self.assertTrue(ok)
                self.assertEqual(eaten, 1)
                self.assertEqual(str(latest), "idle_full_hidden_z")
                self.assertEqual(rt.keys, [VK_Z])
                self.assertEqual(rt.clicked_boxes, [expected_box])
                self.assertTrue(any("已自动确认食用" in msg for msg in rt.logs))


class TestDailyCardDuringFishingEat(unittest.TestCase):
    def run_eat(self, after="full", *, first_press="sent", popup=True):
        hits = [OCRHit("季卡每日赠礼", (828, 271, 143, 27))] if popup else []
        scans = []

        class Runtime(_FakeRuntime):
            now = 0.0

            def sleep(self, seconds):
                self.now += seconds

            def press_key(self, target, *, post_delay):
                super().press_key(target, post_delay=post_delay)
                return first_press != "failed"

            def capture(self):
                if not self.keys:
                    return _labeled_frame("hungry")
                if not hits or len(self.keys) > 1:
                    return _labeled_frame("fed")
                return _labeled_frame(after) if self.clicks else super().capture()

            def ocr(self, *, roi=None, frame=None):
                if roi != FULL_ROI:
                    return []
                scans.append(str(frame))
                return hits if str(frame) == "card" else []

        class Food(_FakeFoodVision):
            ready = True

            def eat_rejected(self, frame):
                return str(frame) == "rejected"

            def inspect(self, frame):
                if str(frame) == "fed":
                    return FoodStatus(True, False, True)
                return super().inspect(frame)

        runtime = Runtime(["rejected", "card"] if first_press == "rejected" else ["card"], {})
        food = Food({"hungry": (True, True, True), "fed": (True, False, True)})
        idle = {"hungry", "full", "fed"}
        vision = _FakeFishingVision(equipped_frames=idle, tab_visible_frames=idle)
        with (
            patch("obsyc.agent.stamina.engine.task_time", SimpleNamespace(monotonic=lambda: runtime.now)),
        ):
            result = _perform_fishing_eat(runtime, food, _labeled_frame("hungry"), vision, None)
        return result, runtime, scans

    def test_daily_card_after_first_meal(self):
        result, runtime, scans = self.run_eat()
        self.assertEqual(result[:2], (True, 1))
        self.assertEqual(runtime.keys, [VK_Z])
        self.assertEqual(len(runtime.clicks), 1)
        self.assertEqual(scans, ["card", "full"])

    def test_still_hungry_after_claim(self):
        result, runtime, _ = self.run_eat("hungry")
        self.assertTrue(result[0], runtime.logs)
        self.assertEqual(runtime.keys, [VK_Z, VK_Z])

    def test_failed_or_rejected_press_does_not_count_as_a_meal(self):
        for first_press in ("failed", "rejected"):
            with self.subTest(first_press=first_press):
                result, runtime, _ = self.run_eat(first_press=first_press)
                self.assertEqual(result[:2], (False, 0))
                self.assertEqual(len(runtime.clicks), 1)
                self.assertEqual(runtime.keys, [VK_Z])

    def test_persistent_card_stops_after_bounded_clicks(self):
        result, runtime, _ = self.run_eat("card")
        self.assertFalse(result[0])
        self.assertEqual(len(runtime.clicks), 2)
        self.assertEqual(runtime.keys, [VK_Z])

    def test_missing_hud_after_claim_does_not_restart_recovery(self):
        result, runtime, scans = self.run_eat("hidden")
        self.assertFalse(result[0])
        self.assertEqual(scans, ["card", "hidden"])
        self.assertEqual(len(runtime.clicks), 1)
        self.assertEqual(runtime.keys, [VK_Z])

    def test_normal_meal_does_not_scan_for_cards(self):
        result, _, scans = self.run_eat(popup=False)
        self.assertTrue(result[0])
        self.assertEqual(scans, [])


class TestFishingPassRecognition(unittest.TestCase):
    def check_card(self, titles, prompt, expected=True):
        hits = [t if isinstance(t, OCRHit) else OCRHit(t, (828, 271, 143, 27)) for t in titles]
        if prompt:
            hits.append(prompt if isinstance(prompt, OCRHit) else OCRHit(prompt, (567, 682, 146, 17)))
        runtime = _FakeRuntime(["idle"], {"card": hits})
        self.assertEqual(recover_pre_eat_daily_card(runtime, _labeled_frame("card")), expected)
        self.assertEqual(len(runtime.clicks), int(expected))

    def test_localized_pass_titles_and_claim_instructions(self):
        for titles, prompt in (
            (("种星月卡每日福利",), "点击任意处领取奖励"),
            (("季卡每日赠礼",), "点击任意处领取奖励"),
            (("种星月卡每日福利", "季卡每日赠礼"), "点击任意处领取奖励"),
            (("季卡每日贈禮",), "點擊任意處領取獎勵"),
            (("種星月卡每日福利",), "點擊任意處領取獎勵"),
            (("PLANET NURTURING PASS", "Daily Rewards"), "Click anywhere to claim"),
            (("Season Pass Daily Gift",), "Tap anywhere to collect"),
        ):
            with self.subTest(titles=titles):
                self.check_card(titles, prompt)

    def test_vietnamese_wrapped_pass_titles_from_game_ocr(self):
        monthly = (
            OCRHit("Phúc Li Mi Ngày Thė", (458, 236, 223, 19)),
            OCRHit("Tháng Uom Sao", (528, 256, 153, 19)),
        )
        season = (
            OCRHit("Quà Mồi Ngày Thė", (958, 238, 199, 22)),
            OCRHit("Mùa", (1106, 258, 52, 23)),
        )
        prompt = OCRHit("Nhn vào ch bt k đ nhân thưng", (516, 696, 368, 23))
        for titles, expected in (
            (monthly, True), (season, True), (monthly + season, True),
            ((monthly[0], season[1]), False), ((), False),
            ((season[0], OCRHit("Mùa", (460, 258, 52, 23))), False),
        ):
            with self.subTest(titles=titles):
                self.check_card(titles, prompt, expected)
        for title in ("Phúc Lợi Mỗi Ngày Thẻ Tháng Ươm Sao", "Quà Mỗi Ngày Thẻ Mùa"):
            self.check_card((title,), "Nhấn vào chỗ bất kỳ để nhận thưởng")

    def test_vi_pass_handles_partial_accent_loss_and_different_line_breaks(self):
        for first, second in (
            ("Phuc Lơi Môi Ngày", "Thẻ Tháng Ưm Sao"),
            ("Quà Mỗi Ngay", "The Mùa"),
        ):
            with self.subTest(first=first):
                titles = (OCRHit(first, (440, 236, 240, 21)), OCRHit(second, (530, 260, 150, 20)))
                self.check_card(titles, "Nhấn vao chỗ bt kỳ đ nhn thưởng")

    def test_generic_rewards_and_purchase_screens_are_not_claimed(self):
        for titles, prompt in (
            (("未知界面",), "领取今日奖励"),
            (("未知界面",), ""),
            (("季卡每日赠礼", "购买"), "点击任意处领取奖励"),
            ((OCRHit("季卡每日赠礼", (828, 271, 143, 27), 0.4),), "点击任意处领取奖励"),
            ((OCRHit("季卡每日赠礼", (12, 20, 143, 27)),), "点击任意处领取奖励"),
            (("每日福利领取",), "点击任意处领取奖励"),
            (("季卡每日贈禮",), ""),
            (("Season Pass Daily Gift",), ""),
            (("Phúc Lợi Mỗi Ngày Thẻ Tháng Ươm Sao",), ""),
            (("季卡每日贈禮", "購買"), "點擊任意處領取獎勵"),
            (("Season Pass Daily Gift", "Renew"), "Tap anywhere to collect"),
            (("Daily Rewards",), "Tap anywhere to claim"),
            (("Phúc Lợi Mỗi Ngày Thẻ Tháng Ươm Sao", "Gia hạn"), "Nhấn vào chỗ bất kỳ để nhận thưởng"),
            (("Quà Mỗi Ngày Thẻ Mua",), "Nhấn vào chỗ bất kỳ để nhận thưởng"),
            (("Quà Mỗi Ngày Thẻ Mùa", "Mua"), "Nhấn vào chỗ bất kỳ để nhận thưởng"),
            (("Quà Mỗi Ngày Thẻ Mùa",), "Nhấn vào chỗ bất kỳ để tiếp tục"),
            (("Quà Mỗi Ngày",), "Nhấn vào chỗ bất kỳ để nhận thưởng"),
            (("Quà Mỗi Ngày Thẻ Mùa",), "Nhấn vào chỗ bất kỳ để mua thưởng"),
            (("Quà Mỗi Ngày Thẻ Mùa",), "Nhấn vào để nhận thưởng"),
        ):
            with self.subTest(titles=titles):
                self.check_card(titles, prompt, expected=False)

class TestMonthlyCardAndBlockingPopupRecovery(unittest.TestCase):
    def test_overlay_classifier_accepts_monthly_card_and_rejects_purchase(self) -> None:
        self.assertEqual(
            _matches_blocking_overlay_texts(["种星月卡每日福利", "有效期：28天", "点击任意处领取奖励"]),
            "monthly_card",
        )
        self.assertEqual(
            _matches_blocking_overlay_texts(["获得物品", "点击屏幕继续"]),
            "reward_overlay",
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["种星月卡", "立即购买", "点击任意处继续"])
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["确定退出游戏吗？"])
        )

    def test_ensure_fishing_rod_clears_monthly_card_then_reward_at_startup(self) -> None:
        rt = _FakeRuntime(
            frames=["reward", "hud_rod"],
            ocr_by_frame={
                "monthly_card": [
                    _FakeOCRHit("种星月卡每日福利"),
                    _FakeOCRHit("点击任意处领取奖励"),
                ],
                "reward": [
                    _FakeOCRHit("获得物品"),
                    _FakeOCRHit("点击屏幕继续"),
                ],
                "hud_rod": [],
            },
        )
        fv = _FakeFishingVision(
            equipped_frames={"hud_rod"},
            tab_visible_frames={"hud_rod"},
        )
        ok = ensure_fishing_rod_equipped(rt, adapter=object(), vision=fv, frame=_labeled_frame("monthly_card"))
        self.assertTrue(ok)
        # Clicked twice: once to claim monthly card, once to dismiss 获得物品.
        self.assertEqual(len(rt.clicks), 2)

    def test_dismiss_fishing_blocking_popup_clears_overeat_dialog(self) -> None:
        cancel_box = (470, 455, 100, 36)
        rt = _FakeRuntime(
            frames=["hud_rod"],
            ocr_by_frame={
                "overeat": [
                    _FakeOCRHit("还不是很饿，继续食用将无法完全恢复力气"),
                    _FakeOCRHit("取消", box=cancel_box),
                ],
                "hud_rod": [],
            },
        )
        cleared, latest = dismiss_fishing_blocking_popup(rt, _labeled_frame("overeat"))
        self.assertTrue(cleared)
        self.assertEqual(str(latest), "hud_rod")
        self.assertEqual(rt.clicked_boxes, [cancel_box])

    @staticmethod
    def _make_friend_summary_frame(
        width: int = 1280,
        height: int = 720,
        *,
        close_xy: tuple[int, int] = (1062, 123),
    ) -> np.ndarray:
        frame = np.full((720, 1280, 3), (120, 85, 18), dtype=np.uint8)
        # Dark-navy book container, left blue page, right cream card, and top-right teal ribbon.
        frame[90:635, 180:1100] = (78, 52, 28)
        frame[210:580, 210:455] = (153, 117, 50)
        frame[205:595, 480:1045] = (210, 230, 232)
        frame[538:582, 690:910] = (46, 52, 58)  # "结成挚友" button inside bottom of cream card
        frame[68:156, 1036:1088] = (118, 112, 38)
        cx, cy = close_xy
        cv2.circle(frame, (cx, cy), 17, (44, 48, 48), -1)
        cv2.line(frame, (cx - 7, cy - 7), (cx + 7, cy + 7), (225, 245, 248), 4)
        cv2.line(frame, (cx - 7, cy + 7), (cx + 7, cy - 7), (225, 245, 248), 4)
        if (width, height) != (1280, 720):
            return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        return frame

    def test_overlay_classifier_accepts_friend_summary_and_blocks_exit(self) -> None:
        self.assertEqual(
            _matches_blocking_overlay_texts(["好友互动总结", "你和好友，一起难忘的互动记录"]),
            "friend_summary",
        )
        # Visiting friend's player nickname containing "前往" must not prevent closing the modal.
        self.assertEqual(
            _matches_blocking_overlay_texts(["好友互动总结", "前往星海", "最常拜访互动，拜访了5次", "结成挚友"]),
            "friend_summary",
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["好友互动总结", "确定退出游戏吗？"])
        )

    def test_detect_friend_summary_popup_across_16x9_16x10_hdr_and_negatives(self) -> None:
        f720 = self._make_friend_summary_frame(1280, 720)
        pt720 = detect_friend_summary_popup(f720)
        self.assertIsNotNone(pt720)
        assert pt720 is not None
        self.assertLessEqual(abs(pt720[0] - 1062), 2)
        self.assertLessEqual(abs(pt720[1] - 123), 2)

        pt1080 = detect_friend_summary_popup(self._make_friend_summary_frame(1920, 1080))
        self.assertIsNotNone(pt1080)
        assert pt1080 is not None
        self.assertLessEqual(abs(pt1080[0] - 1062), 3)
        self.assertLessEqual(abs(pt1080[1] - 123), 3)

        # Simulate native 16:10 center-anchored UI normalized to 1280x720 (vertical_scale=0.9 -> y≈147).
        ui_h = round(720 * 0.9)
        ui_16x10 = cv2.resize(f720, (1152, ui_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((720, 1152, 3), (95, 70, 20), dtype=np.uint8)
        y_off = (720 - ui_h) // 2
        canvas[y_off : y_off + ui_h, :] = ui_16x10
        norm_16x10 = cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_LINEAR)
        pt_16x10 = detect_friend_summary_popup(norm_16x10)
        self.assertIsNotNone(pt_16x10)
        assert pt_16x10 is not None
        self.assertLessEqual(abs(pt_16x10[0] - 1062), 3)
        self.assertLessEqual(abs(pt_16x10[1] - 147), 3)

        hdr = np.clip(f720.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
        dim = np.clip(f720.astype(np.float32) * 0.75, 0, 255).astype(np.uint8)
        self.assertIsNotNone(detect_friend_summary_popup(hdr))
        self.assertIsNotNone(detect_friend_summary_popup(dim))

        # Negatives: left ocean + right bright sand beach, dark frame, tiny frame.
        beach = np.full((720, 1280, 3), (195, 222, 234), dtype=np.uint8)
        beach[:, :460] = (140, 95, 25)
        self.assertIsNone(detect_friend_summary_popup(beach))
        self.assertIsNone(detect_friend_summary_popup(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(detect_friend_summary_popup(np.zeros((60, 80, 3), dtype=np.uint8)))

    def test_coast_does_not_block_recovery_or_undo_summary_close(self) -> None:
        popup = self._make_friend_summary_frame()
        # The sea and sand pass both the header and cream-card checks. Even an
        # unrelated X in the corner has no navy book border below it.
        for with_x in (False, True):
            beach = np.full_like(popup, (195, 222, 234))
            beach[:210] = (140, 95, 25)
            if with_x:
                beach[90:155, 1035:1089] = popup[90:155, 1035:1089]
            with self.subTest(with_x=with_x):
                rt = _FakeRuntime([beach], {})
                with patch.object(rt, "diagnostic") as save, patch.object(
                    rt, "ocr", side_effect=lambda *, roi, frame: [_FakeOCRHit("好友互动总结")] if frame is popup else []
                ):
                    cleared, latest = dismiss_fishing_blocking_popup(rt, popup)
                    self.assertTrue(cleared)
                    self.assertIs(latest, beach)
                    self.assertEqual(rt.clicks, [(1062, 123)])
                    save.assert_not_called()

                clean = np.zeros_like(beach)
                reward = [OCRHit("获得物品", (500, 130, 160, 30)), OCRHit("点击屏幕继续", (500, 600, 180, 30))]
                for dismiss in (dismiss_fishing_blocking_popup, dismiss_line_loss_reward):
                    rt = _FakeRuntime([clean], {})
                    with patch.object(rt, "ocr", side_effect=lambda *, roi, frame: reward if frame is beach else []):
                        self.assertTrue(dismiss(rt, beach)[0])
                    self.assertEqual(rt.clicks, [(160, 540)])

                rt = _FakeRuntime([clean], {})
                with patch.object(rt, "ocr", return_value=[OCRHit("跳过", (590, 590, 100, 40))]):
                    self.assertTrue(recover_unknown_fishing_overlay(rt, beach, is_blocked=lambda f: f is beach))
                self.assertEqual(rt.clicks, [(640, 610)])

    def test_summary_close_tracks_book_after_horizontal_crop(self) -> None:
        original = self._make_friend_summary_frame()
        for left in (0, 22, 44):
            cropped = original[:, left:left + 1236]
            with self.subTest(left=left):
                point = detect_friend_summary_popup(cropped)
                self.assertIsNotNone(point)
                assert point is not None
                self.assertAlmostEqual(point[0], (1062 - left) * 1280 / 1236, delta=2)

    def test_summary_ignores_nicknames_only_on_the_left_page(self) -> None:
        popup = self._make_friend_summary_frame()
        clean = np.zeros_like(popup)
        for name in ("前往星海", "抽卡", "充值", "放弃", "删除", "取消", "确定退出", "pay", "cancel", "好的", "知道了", "明白了"):
            with self.subTest(name=name):
                hits = [
                    OCRHit("好友互动总结", (216, 99, 180, 34)),
                    OCRHit(name, (275, 260, 110, 25)),
                    OCRHit(name, (275, 526, 110, 25)),
                    OCRHit("好的", (550, 350, 80, 24)),  # Body text, outside the prompt.
                ]
                rt = _FakeRuntime([clean], {})
                with patch.object(rt, "ocr", side_effect=lambda *, roi, frame: (
                    hits if frame is popup and roi == BLOCKING_MODAL_ROI else []
                )) as ocr:
                    self.assertTrue(dismiss_fishing_blocking_popup(rt, popup)[0])
                self.assertEqual(rt.clicks, [(1062, 123)])
                self.assertNotIn(FRIEND_SUMMARY_TITLE_ROI, [call.kwargs["roi"] for call in ocr.call_args_list])

    def test_summary_never_clicks_guide_or_stacked_confirmation(self) -> None:
        popup = self._make_friend_summary_frame()
        for danger in ("知道了", "明白了", "确定退出游戏吗？", "立即支付", "删除", "确认购买", "取消"):
            with self.subTest(danger=danger):
                class Replay(_FakeRuntime):
                    def ocr(self, *, roi=None, frame=None):
                        if roi == FRIEND_SUMMARY_TITLE_ROI:
                            return [] if danger == "知道了" else [_FakeOCRHit("好友互动总结")]
                        if roi == BLOCKING_MODAL_ROI:
                            return [_FakeOCRHit("结成挚友" if danger == "知道了" else danger)]
                        if roi == BLOCKING_PROMPT_ROI and danger in ("知道了", "明白了"):
                            return [_FakeOCRHit(danger, (680, 550, 210, 46))]
                        return []

                rt = Replay([popup], {})
                self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
                self.assertFalse(rt.clicks or rt.keys or rt.clicked_boxes)

    def test_summary_rejects_non_x_and_unverified_ocr_fallback(self) -> None:
        popup = self._make_friend_summary_frame()
        cv2.circle(popup, (1062, 123), 16, (44, 48, 48), -1)
        cv2.circle(popup, (1062, 123), 10, (225, 245, 248), -1)
        self.assertIsNone(detect_friend_summary_popup(popup))
        for frame in (popup, _labeled_frame("summary")):
            rt = _FakeRuntime([frame], {})
            with patch.object(rt, "ocr", return_value=[_FakeOCRHit("好友互动总结")]):
                self.assertFalse(dismiss_fishing_blocking_popup(rt, frame)[0])
            self.assertFalse(rt.clicks or rt.keys)

    def test_partial_summary_text_blocks_reward_clicks_without_a_verified_x(self) -> None:
        frame = self._make_friend_summary_frame()
        frame[90:155, 1035:1089] = 0
        hits = [
            OCRHit("结 成 挚 友", (690, 538, 220, 44)),
            OCRHit("获得物品", (500, 130, 160, 30)),
            OCRHit("点击屏幕继续", (500, 600, 180, 30)),
        ]
        for dismiss in (dismiss_fishing_blocking_popup, dismiss_line_loss_reward):
            rt = _FakeRuntime([frame], {})
            with self.subTest(dismiss=dismiss.__name__), patch.object(rt, "ocr", return_value=hits):
                self.assertFalse(dismiss(rt, frame)[0])
                self.assertFalse(rt.clicks or rt.keys or rt.clicked_boxes)

    def test_summary_reappearing_with_payment_stops_before_alt_click(self) -> None:
        popup = self._make_friend_summary_frame()
        stacked = popup.copy()
        clean = np.zeros_like(popup)
        rt = _FakeRuntime([clean, stacked], {})

        def ocr(*, roi, frame):
            if frame is clean or roi != BLOCKING_MODAL_ROI:
                return []
            hits = [OCRHit("好友互动总结", (216, 99, 180, 34))]
            if frame is stacked:
                hits.append(OCRHit("确认支付", (420, 410, 350, 35)))
            return hits

        with patch.object(rt, "ocr", side_effect=ocr):
            self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
        self.assertEqual(rt.clicks, [(1062, 123)])
        self.assertFalse(rt.keys)

    def test_summary_stuck_does_not_report_success_or_repeat_escape(self) -> None:
        popup = self._make_friend_summary_frame()
        rt = _FakeRuntime([popup], {})
        with patch.object(rt, "ocr", return_value=[_FakeOCRHit("好友互动总结")]), patch(
            "obsyc.agent.ui_overlays.time.monotonic", return_value=100.0
        ) as clock, patch.object(rt, "diagnostic") as save:
            for _ in range(2):
                self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
            self.assertEqual((len(rt.clicks), len(rt.keys)), (2, 1))
            clock.return_value = 106.0
            self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
            self.assertEqual((len(rt.clicks), len(rt.keys)), (4, 2))
            self.assertEqual(save.call_count, 2)
        self.assertFalse(any("已自动关闭" in line for line in rt.logs))

    def test_summary_diagnostics_are_paired_masked_and_rate_limited(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from obsyc.agent import diagnostics

        popup = self._make_friend_summary_frame()
        original = popup.copy()
        evidence = diagnostics.FailureEvidence()

        class Replay(_FakeRuntime):
            def ocr(self, *, roi=None, frame=None):
                return [_FakeOCRHit("好友互动总结"), _FakeOCRHit("PRIVATE_PLAYER")]

            def diagnostic(self, *args, **kwargs):
                return evidence.save(*args, **kwargs)

        rt = Replay([popup], {})
        rt.frame_viewport = SimpleNamespace(frame_size=(2560, 1440))
        with tempfile.TemporaryDirectory() as root, patch.object(
            diagnostics, "data_directory", return_value=Path(root)
        ), patch.object(diagnostics, "write_message"):
            for _ in range(2):
                self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
            self.assertEqual(evidence.saved, 2)
            records = []
            for ref in evidence.records:
                record = json.loads((Path(root) / "debug" / ref["record"]).read_text(encoding="utf-8"))
                records.append(record)
                self.assertNotIn("PRIVATE_PLAYER", str(record))
                self.assertEqual(record["reason"], "popup_still_visible")
                self.assertEqual(record["details"]["attempts"], 3)
                self.assertEqual(record["frame_size"], [1280, 720])
                self.assertEqual(record["details"]["capture_size"], [2560, 1440])
                image = cv2.imdecode(np.frombuffer((Path(root) / "debug" / ref["image"]).read_bytes(), np.uint8), 1)
                for y, x in ((330, 330), (490, 380), (710, 1200)):
                    self.assertLess(int(image[y, x].max()), 10)
            self.assertEqual({r["details"]["phase"] for r in records}, {"before", "after"})
            self.assertEqual(len({r["details"]["event"] for r in records}), 1)
        self.assertTrue(np.array_equal(popup, original))
        logs = "".join(rt.logs)
        self.assertNotIn("PRIVATE_PLAYER", logs)
        for marker in ("普通点击", "Alt+点击", "Esc", "(1062, 123)", "复查弹窗仍存在"):
            self.assertIn(marker, logs)
        self.assertEqual(logs.count("popup_still_visible"), 1)

    def test_summary_diagnostics_distinguish_no_text_failed_input_and_stop(self) -> None:
        popup = self._make_friend_summary_frame()
        rt = _FakeRuntime([popup], {})
        with patch.object(rt, "diagnostic") as save:
            self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
            self.assertFalse(rt.clicks)
            self.assertEqual(save.call_args.args[1], "ocr_unconfirmed")
            with patch.object(rt, "ocr", return_value=[_FakeOCRHit("好友互动总结")]), patch.object(
                rt, "click", return_value=False
            ):
                self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
                self.assertEqual(save.call_args.args[1], "input_failed")
                self.assertEqual(save.call_args.kwargs["details"]["target_1280x720"], (1062, 123))
                self.assertEqual(save.call_args.kwargs["details"]["target_source"], "verified_x")
                rt.stopped = True
                self.assertFalse(dismiss_fishing_blocking_popup(rt, popup)[0])
            self.assertEqual(save.call_count, 2)

    def test_stuck_reward_layers_save_only_the_failed_layer(self) -> None:
        for kind, texts in (("monthly_card", ["种星月卡每日福利", "点击空白处领取奖励"]),
                            ("reward_overlay", ["获得物品", "点击屏幕继续"])):
            rt = _FakeRuntime([kind], {kind: [_FakeOCRHit(t) for t in texts]})
            with self.subTest(kind=kind), patch.object(rt, "diagnostic") as save:
                self.assertFalse(dismiss_fishing_blocking_popup(rt, rt.capture())[0])
                self.assertEqual(len(rt.clicks), 2)
                self.assertEqual(save.call_count, 2)
                self.assertEqual(save.call_args.kwargs["details"]["popup"], kind)
                self.assertEqual(save.call_args.args[1], "popup_still_visible")

    def test_dark_summary_never_takes_guide_action_or_reports_false_success(self) -> None:
        popup = self._make_friend_summary_frame()
        dark = (popup * 0.60).astype(np.uint8)
        clean = np.zeros_like(popup)
        rt = _FakeRuntime([clean], {})
        with patch.object(rt, "ocr", return_value=[_FakeOCRHit("知道了", (680, 550, 210, 46))]):
            self.assertFalse(dismiss_fishing_blocking_popup(rt, dark)[0])
            self.assertFalse(rt.clicks or rt.keys)
        for frames in ([dark, dark], [clean, popup], [clean, clean]):
            with self.subTest(sequence=[id(f) for f in frames]):
                rt = _FakeRuntime(frames, {})
                with patch.object(rt, "ocr", side_effect=lambda *, roi, frame: (
                    [_FakeOCRHit("好友互动总结")] if frame is popup else []
                )):
                    cleared, latest = dismiss_fishing_blocking_popup(rt, popup, max_steps=1)
                self.assertEqual(cleared, frames[-1] is clean)
                self.assertIs(latest, frames[-1])
                self.assertEqual(rt.clicks, [(1062, 123)])
                self.assertFalse(rt.keys)

    def test_summary_needs_text_and_rechecks_even_on_last_step(self) -> None:
        popup = self._make_friend_summary_frame()
        clean = np.zeros_like(popup)

        class Replay(_FakeRuntime):
            def ocr(self, *, roi=None, frame=None):
                return [_FakeOCRHit("好 友 互 动 总 结")] if frame is popup and not self.clicks else []

        for latest, expected in ((popup, False), (clean, True)):
            rt = Replay([latest], {})
            cleared, _ = dismiss_fishing_blocking_popup(rt, popup, max_steps=1)
            self.assertEqual(rt.clicks, [(1062, 123)])
            self.assertEqual(cleared, expected)
        unreadable = _FakeRuntime([clean], {})
        self.assertFalse(dismiss_fishing_blocking_popup(unreadable, popup)[0])
        self.assertFalse(unreadable.clicks)

    def test_dismiss_friend_summary_clicks_close_x_and_escalates_when_stuck(self) -> None:
        popup_frame = self._make_friend_summary_frame(1280, 720)
        clean_frame = np.full((720, 1280, 3), (120, 85, 18), dtype=np.uint8)
        popup_rois: list[tuple[int, int, int, int]] = []

        class _VisualAwareRuntime(_FakeRuntime):
            def ocr(self, *, roi=None, frame=None):
                if isinstance(frame, np.ndarray) and frame is popup_frame:
                    popup_rois.append(tuple(roi))
                    if tuple(roi) == FRIEND_SUMMARY_TITLE_ROI:
                        return [
                            _FakeOCRHit("好友互动总结", box=(216, 99, 180, 34)),
                            _FakeOCRHit("你和好友，一起难忘的互动记录", box=(218, 140, 229, 20)),
                        ]
                return []

        rt = _VisualAwareRuntime(frames=[clean_frame], ocr_by_frame={})
        cleared, latest = dismiss_fishing_blocking_popup(rt, popup_frame)
        self.assertTrue(cleared)
        self.assertIs(latest, clean_frame)
        self.assertEqual(popup_rois, [BLOCKING_MODAL_ROI, BLOCKING_PROMPT_ROI, FRIEND_SUMMARY_TITLE_ROI])
        self.assertEqual(len(rt.clicks), 1)
        self.assertNotEqual(rt.clicks[0], BLOCKING_DISMISS_POINT)
        self.assertLessEqual(abs(rt.clicks[0][0] - 1062), 2)
        self.assertLessEqual(abs(rt.clicks[0][1] - 123), 2)

        # Escalation when modal stays open across retries: normal click -> Alt+click -> Esc.
        actions: list[tuple] = []
        shifted = self._make_friend_summary_frame(close_xy=(1062, 147))
        seq = [shifted, shifted, clean_frame]

        class _EscalatingRuntime:
            stopped = False
            capture_vertical_scale = 0.9

            def sleep(self, seconds):
                pass

            def capture(self):
                return seq.pop(0) if seq else clean_frame

            def ocr(self, *, roi=None, frame=None):
                del roi
                if frame is shifted:
                    return [_FakeOCRHit("好友互动总结", box=(216, 125, 180, 30))]
                return []

            def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
                del post_delay
                actions.append(("click", x, y, hold_alt))
                return True

            def click_box(self, box, *, post_delay: float = 0.0) -> bool:
                del post_delay
                actions.append(("click_box", tuple(box)))
                return True

            def press_key(self, vk: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                actions.append(("key", vk))
                return True

            def log(self, text: str, *, detail: bool = False) -> None:
                del text, detail

        rt_esc = _EscalatingRuntime()
        cleared_esc, latest_esc = dismiss_fishing_blocking_popup(rt_esc, shifted, max_steps=4)
        self.assertTrue(cleared_esc)
        self.assertIs(latest_esc, clean_frame)
        # The 16:10 close glyph is measured, not guessed.
        self.assertEqual(
            actions,
            [
                ("click", 1062, 147, False),
                ("click", 1062, 147, True),
                ("key", VK_ESCAPE),
            ],
        )

    def test_pre_eat_ready_and_reel_loop_recover_from_friend_summary_popup(self) -> None:
        popup_frame = self._make_friend_summary_frame(1280, 720)
        clean_frame = np.full((720, 1280, 3), (120, 85, 18), dtype=np.uint8)
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=True,
            is_tool_visible=lambda _f: True,
            is_fishing_rod_equipped=lambda _f: True,
            is_fishing_rod_active=lambda _f: False,
            detect_red_line=lambda *_a, **_kw: None,
        )
        policy = fs_mod._fishing_policy(vision, None, None, None, "")

        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), policy)
        self.assertTrue(guard.ready(clean_frame))
        self.assertFalse(guard.ready(popup_frame))

        # Mid-reel friend summary popup: run_reel_loop releases LMB, invokes dismiss callback, and finishes catch.
        clock = [0.0]
        state = {"popup_open": True, "dismiss_calls": 0}
        held_history: list[bool] = []

        class _ReelAdapter:
            def __init__(self):
                self.buttons: set[int] = set()
                self.controller = None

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

            def mouse_down(self, btn: int) -> bool:
                self.buttons.add(btn)
                held_history.append(True)
                return True

            def release_mouse(self, btn: int) -> bool:
                self.buttons.discard(btn)
                held_history.append(False)
                return True

        reel_vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda f: f is clean_frame and not state["popup_open"] and clock[0] >= 1.8,
            detect_red_line=lambda *_a, **_kw: None,
        )

        def _cap():
            return popup_frame if (clock[0] >= 1.2 and state["popup_open"]) else clean_frame

        def _sleep(dt: float):
            clock[0] += max(0.05, float(dt))
            return True

        def _dismiss(img) -> bool:
            self.assertIs(img, popup_frame)
            # LMB must already be released before clicking the popup close button.
            self.assertNotIn(0, adapter.buttons)
            state["dismiss_calls"] += 1
            state["popup_open"] = False
            return True

        adapter = _ReelAdapter()
        res = run_reel_loop(
            adapter,
            reel_vision,
            capture_frame=_cap,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: clock[0],
            reel_timeout=6.0,
            allow_background=False,
            hdr_guard=False,
            dismiss_blocking_popup=_dismiss,
        )
        self.assertEqual(state["dismiss_calls"], 1)
        self.assertEqual(res.outcome, "caught")
        self.assertNotIn(0, adapter.buttons)

    def test_dismiss_fishing_blocking_popup_closes_phone_menu_and_quick_food_panel(self) -> None:
        pressed: list[str] = []

        class _MenuRuntime:
            stopped = False
            capture_vertical_scale = 1.0

            def __init__(self, frames, ocr_map):
                self._frames = list(frames)
                self._ocr_map = ocr_map

            def sleep(self, seconds):
                pass

            def capture(self):
                return _labeled_frame(self._frames.pop(0) if self._frames else "hud_rod")

            def ocr(self, *, roi=None, frame=None):
                del roi
                return list(self._ocr_map.get(str(frame), ()))

            def press_key(self, vk: str, *, post_delay: float = 0.0) -> bool:
                del post_delay
                pressed.append(vk)
                return True

            def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
                raise AssertionError(f"must press Esc, not click ({x}, {y})")

            def log(self, text: str, *, detail: bool = False) -> None:
                del text, detail

        # 1. Left-side Phone menu (`Esc`) closes via Esc and lets ensure_fishing_rod_equipped succeed.
        rt_phone = _MenuRuntime(
            frames=["phone", "phone", "hud_rod", "hud_rod"],
            ocr_map={
                "phone": [
                    _FakeOCRHit("奇物商城", box=(130, 240, 60, 20)),
                    _FakeOCRHit("星海唤舟", box=(223, 248, 60, 21)),
                    _FakeOCRHit("活动中心", box=(315, 248, 60, 21)),
                ],
                "hud_rod": [],
            },
        )
        fv = _FakeFishingVision(equipped_frames={"hud_rod"}, tab_visible_frames={"hud_rod"})
        ok = ensure_fishing_rod_equipped(rt_phone, adapter=object(), vision=fv, frame=_labeled_frame("phone"))
        self.assertTrue(ok)
        self.assertEqual(pressed, ["menu"])

        # 2. Right-side gameplay HUD keywords (box.x >= 560) must NOT falsely trigger phone_menu Esc.
        pressed.clear()
        rt_hud = _MenuRuntime(
            frames=["hud_other"],
            ocr_map={
                "hud_other": [
                    _FakeOCRHit("星海唤舟", box=(920, 70, 60, 20)),
                    _FakeOCRHit("活动中心", box=(840, 70, 60, 20)),
                    _FakeOCRHit("络米足迹", box=(1060, 70, 60, 20)),
                ],
            },
        )
        cleared_hud, _ = dismiss_fishing_blocking_popup(rt_hud, _labeled_frame("hud_other"))
        self.assertFalse(cleared_hud)
        self.assertEqual(pressed, [])

        # 3. Quick-food / backpack panel ("力气耗尽时可依次食用") closes via Esc.
        rt_food = _MenuRuntime(
            frames=["food_panel", "food_panel", "food_panel", "hud_rod", "hud_rod"],
            ocr_map={
                "food_panel": [_FakeOCRHit("力气耗尽时可依次食用", box=(200, 541, 173, 18))],
                "hud_rod": [],
            },
        )
        cleared_food, latest_food = dismiss_fishing_blocking_popup(rt_food, _labeled_frame("food_panel"))
        self.assertTrue(cleared_food)
        self.assertEqual(str(latest_food), "hud_rod")
        self.assertEqual(pressed, ["menu"])

        # Already gone on the live frame: another Esc would open the phone.
        pressed.clear()
        cleared, latest = dismiss_fishing_blocking_popup(rt_food, _labeled_frame("food_panel"))
        self.assertFalse(cleared)
        self.assertEqual(str(latest), "hud_rod")
        self.assertEqual(pressed, [])

        # A stuck menu must not trigger an Esc burst or a false dismissal.
        rt_phone._frames = ["phone"] * 12
        cleared, _ = dismiss_fishing_blocking_popup(rt_phone, _labeled_frame("phone"))
        self.assertFalse(cleared)
        self.assertEqual(pressed, ["menu"])

    def test_coastal_reel_dismiss_popup_callback_handles_tuple_and_bool(self) -> None:
        from collections import Counter
        from unittest.mock import patch
        from obsyc.agent.action import coastal_fishing as cf_mod

        fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        observed: list[bool] = []

        class _FakeRuntime:
            stopped = False

            def capture(self):
                return fake_frame

            def sleep(self, _dt: float) -> None:
                return None

            def log(self, *_args, **_kwargs) -> None:
                return None

            def find_text(self, *_args, **_kwargs):
                return None

            def ocr(self, *, roi=None, frame=None):
                del roi, frame
                return []

        class _FakeVision:
            tool_tab_ready = False

            def detect_bite(self, _frame):
                return SimpleNamespace(scale=1.0)

            def is_tool_visible(self, _frame) -> bool:
                return False

        class _FakeDetector:
            def detect(self, _frame):
                return None

        def _fake_run_reel_loop(*_args, dismiss_blocking_popup=None, **_kwargs):
            self.assertIsNotNone(dismiss_blocking_popup)
            observed.append(dismiss_blocking_popup(fake_frame))
            observed.append(dismiss_blocking_popup(fake_frame))
            observed.append(dismiss_blocking_popup(fake_frame))
            return SimpleNamespace(
                outcome="caught",
                red_events=0,
                dialogue_frame=None,
                catch_toast_frames=(),
                toast_detected=False,
            )

        from obsyc.agent import fishing_vision as fv_mod

        action = cf_mod.CoastalFishingAction()
        with (
            patch.object(fv_mod, "run_reel_loop", side_effect=_fake_run_reel_loop),
            patch.object(
                fv_mod,
                "dismiss_fishing_blocking_popup",
                side_effect=[(True, fake_frame), (False, None), (False, None)],
            ),
        ):
            outcome = action._finish_cast_and_reel(
                _FakeRuntime(),
                SimpleNamespace(),
                _FakeVision(),
                _FakeDetector(),
                SimpleNamespace(),
                bite_timeout=1.0,
                reel_timeout=1.0,
                record_harvest=False,
                cast_idx=1,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                network_guard=cf_mod.NetworkReconnectGuard(),
            )
        self.assertIsInstance(outcome, cf_mod.CastCaught)
        self.assertEqual(observed, [True, False, False])

    def test_monthly_card_classifier_handles_renewal_hint_and_blank_claim_variants(self) -> None:
        from obsyc.agent.fishing_vision import BLOCKING_MODAL_ROI, BLOCKING_PROMPT_ROI

        # Prompt ROI and Modal ROI must overlap vertically (no y=560..620 blind gap).
        self.assertGreaterEqual(BLOCKING_MODAL_ROI[1] + BLOCKING_MODAL_ROI[3], BLOCKING_PROMPT_ROI[1])

        # Renewal reminder alongside explicit daily-claim header/prompt must still be claimed.
        self.assertEqual(
            _matches_blocking_overlay_texts(["种星月卡每日福利", "剩余3天可前往续费", "点击空白处领取奖励"]),
            "monthly_card",
        )
        self.assertEqual(
            _matches_blocking_overlay_texts(["每日福利", "点击空白处领取"]),
            "monthly_card",
        )
        # Shop purchase or bare renewal prompt without daily-claim cue must stay blocked.
        self.assertIsNone(
            _matches_blocking_overlay_texts(["种星月卡", "立即购买", "点击任意处领取奖励"])
        )
        self.assertIsNone(
            _matches_blocking_overlay_texts(["种星月卡", "立即续费", "点击任意处继续"])
        )

    def test_dismiss_monthly_card_escalates_with_alt_click_when_first_click_swallowed(self) -> None:
        calls: list[tuple[int, int, bool]] = []

        class _AltClickRuntime:
            stopped = False

            def __init__(self, frames, ocr_map):
                self._frames = list(frames)
                self._ocr_map = ocr_map

            def capture(self):
                return _labeled_frame(self._frames.pop(0) if self._frames else "hud_rod")

            def ocr(self, *, roi=None, frame=None):
                del roi
                return list(self._ocr_map.get(str(frame), ()))

            def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
                del post_delay
                calls.append((x, y, hold_alt))
                return True

            def log(self, text: str, *, detail: bool = False) -> None:
                del text, detail

        rt = _AltClickRuntime(
            frames=["monthly_card", "reward", "hud_rod"],
            ocr_map={
                "monthly_card": [
                    _FakeOCRHit("种星月卡每日福利", box=(480, 140, 320, 40)),
                    _FakeOCRHit("点击空白处领取奖励", box=(520, 580, 240, 32)),
                ],
                "reward": [
                    _FakeOCRHit("获得物品", box=(560, 180, 160, 36)),
                    _FakeOCRHit("点击屏幕继续", box=(540, 650, 200, 30)),
                ],
                "hud_rod": [],
            },
        )
        cleared, latest = dismiss_fishing_blocking_popup(rt, _labeled_frame("monthly_card"))
        self.assertTrue(cleared)
        self.assertEqual(str(latest), "hud_rod")
        # Escalate only the modifier; never retry on a reward icon or prompt.
        self.assertEqual(calls, [(160, 540, False), (160, 540, True), (160, 540, False)])

    def test_dismiss_blocking_popup_rejects_recharge_body_even_when_prompt_matches(self) -> None:
        from obsyc.agent import fishing_vision as fv_mod

        calls: list[tuple[int, int]] = []
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: _labeled_frame("recharge_modal"),
            sleep=lambda _s: None,
            log=lambda *_a, **_kw: None,
            click=lambda x, y, **_kw: calls.append((int(x), int(y))),
            ocr=lambda *, roi, frame: (
                [SimpleNamespace(text="点击空白处继续", box=(500, 650, 280, 32))]
                if roi == fv_mod.BLOCKING_PROMPT_ROI
                else [SimpleNamespace(text="立即充值 30 元解锁特权", box=(480, 330, 320, 40))]
                if roi == fv_mod.BLOCKING_MODAL_ROI
                else []
            ),
        )
        cleared, _ = dismiss_fishing_blocking_popup(rt, _labeled_frame("recharge_modal"))
        self.assertFalse(cleared)
        self.assertEqual(calls, [])

    def test_bite_wait_dismisses_monthly_card_when_both_idle_and_active_rod_hud_occluded(self) -> None:
        from collections import Counter
        from unittest.mock import patch
        from obsyc.agent.action import coastal_fishing as cf_mod

        fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        dismiss_calls = {"n": 0}
        # First 2 captures occur during cast confirmation; next 3 enter the bite-wait loop.
        frames_left = ["cast_ok", "cast_ok", "cast_ok", "occluded_1", "occluded_2", "bite"]

        class _FakeRuntime:
            stopped = False

            def capture(self):
                return frames_left.pop(0) if frames_left else "bite"

            def sleep(self, dt: float) -> None:
                clock["t"] += max(0.0, float(dt))

            def log(self, *_args, **_kwargs) -> None:
                return None

            def find_text(self, *_args, **_kwargs):
                return None

            def ocr(self, *, roi=None, frame=None):
                del roi, frame
                return []

        class _FakeVision:
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, _frame) -> bool:
                return False

            def is_fishing_rod_equipped(self, _frame) -> bool:
                return False

            def is_fishing_rod_active(self, frame) -> bool:
                return frame == "cast_ok"

            def detect_bite(self, frame):
                return SimpleNamespace(scale=1.0) if frame == "bite" else None

        class _FakeDetector:
            def detect(self, _frame):
                return None

        def _fake_dismiss(_rt, frame):
            dismiss_calls["n"] += 1
            self.assertEqual(frame, "occluded_2")
            return (True, "bite")

        from obsyc.agent import fishing_vision as fv_mod

        action = cf_mod.CoastalFishingAction()
        with (
            patch.object(cf_mod.task_time, "monotonic", side_effect=lambda: (clock.__setitem__("t", clock["t"] + 1.3), clock["t"])[1]),
            patch.object(fv_mod, "dismiss_fishing_blocking_popup", side_effect=_fake_dismiss),
            patch.object(fv_mod, "has_fishing_blocking_popup_cue", return_value=False),
            patch.object(
                fv_mod,
                "run_reel_loop",
                return_value=SimpleNamespace(outcome="caught", red_events=0, dialogue_frame=None, catch_toast_frames=(), toast_detected=False),
            ),
        ):
            outcome = action._finish_cast_and_reel(
                _FakeRuntime(),
                SimpleNamespace(),
                _FakeVision(),
                _FakeDetector(),
                SimpleNamespace(),
                bite_timeout=20.0,
                reel_timeout=5.0,
                record_harvest=False,
                cast_idx=1,
                tracker=cf_mod.CoastalAdaptiveTracker(),
                network_guard=SimpleNamespace(
                    check_and_recover=lambda *_a, **_kw: cf_mod.NetworkOk(
                        frame=np.zeros((1, 1, 3), dtype=np.uint8)
                    )
                ),
            )
        self.assertEqual(dismiss_calls["n"], 1)
        self.assertIsInstance(outcome, cf_mod.CastCaught)

    def test_reel_loop_keeps_continuous_hold_when_side_view_hides_hud_past_5s(self) -> None:
        clock = [0.0]
        held_history: list[bool] = []
        dismiss_calls = {"n": 0}
        reel_frame = np.full((720, 1280, 3), (95, 110, 40), dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), (95, 110, 40), dtype=np.uint8)

        class _ReelAdapter:
            def __init__(self):
                self.buttons: set[int] = set()
                self.controller = None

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

            def mouse_down(self, btn: int) -> bool:
                if btn not in self.buttons:
                    self.buttons.add(btn)
                    held_history.append(True)
                return True

            def release_mouse(self, btn: int) -> bool:
                if btn in self.buttons:
                    self.buttons.discard(btn)
                    held_history.append(False)
                return True

        # Side-view reeling hides both idle Tab and shifted active-rod HUD icons.
        reel_vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=True,
            is_tool_visible=lambda f: f is idle_frame,
            is_fishing_rod_equipped=lambda f: f is idle_frame,
            is_fishing_rod_active=lambda _f: False,
            detect_red_line=lambda *_a, **_kw: None,
        )

        def _cap():
            return idle_frame if clock[0] >= 9.0 else reel_frame

        def _sleep(dt: float):
            clock[0] += max(0.05, float(dt))
            return True

        def _dismiss(_img) -> bool:
            dismiss_calls["n"] += 1
            return False

        adapter = _ReelAdapter()
        res = run_reel_loop(
            adapter,
            reel_vision,
            capture_frame=_cap,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: clock[0],
            reel_timeout=15.0,
            allow_background=False,
            hdr_guard=False,
            dismiss_blocking_popup=_dismiss,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(dismiss_calls["n"], 0)
        # Only a single press at start and a single release on catch — zero mid-reel drops.
        self.assertEqual(held_history, [True, False])

    def test_reel_loop_backs_off_and_resumes_hold_on_unmatched_social_popup_cue(self) -> None:
        from unittest.mock import patch
        from obsyc.agent import fishing_vision as fv_mod

        clock = [0.0]
        dismiss_times: list[float] = []
        reel_frame = np.full((720, 1280, 3), (95, 110, 40), dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), (95, 110, 40), dtype=np.uint8)

        class _ReelAdapter:
            def __init__(self):
                self.buttons: set[int] = set()
                self.controller = None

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

            def mouse_down(self, btn: int) -> bool:
                self.buttons.add(btn)
                return True

            def release_mouse(self, btn: int) -> bool:
                self.buttons.discard(btn)
                return True

        reel_vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=True,
            is_tool_visible=lambda f: f is idle_frame,
            is_fishing_rod_equipped=lambda f: f is idle_frame,
            is_fishing_rod_active=lambda _f: False,
            detect_red_line=lambda *_a, **_kw: None,
        )

        def _cap():
            return idle_frame if clock[0] >= 4.8 else reel_frame

        def _sleep(dt: float):
            clock[0] += max(0.05, float(dt))
            return True

        def _dismiss(_img) -> bool:
            dismiss_times.append(clock[0])
            clock[0] += 0.25
            return False

        adapter = _ReelAdapter()
        with patch.object(fv_mod, "has_fishing_blocking_popup_cue", return_value=True):
            res = run_reel_loop(
                adapter,
                reel_vision,
                capture_frame=_cap,
                sleep_fn=_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: clock[0],
                reel_timeout=10.0,
                allow_background=False,
                hdr_guard=False,
                dismiss_blocking_popup=_dismiss,
            )
        self.assertEqual(res.outcome, "caught")
        # 5.0s miss backoff ensures a false cue fires at most once within a 4.8s window.
        self.assertEqual(len(dismiss_times), 1)


if __name__ == "__main__":
    unittest.main()
