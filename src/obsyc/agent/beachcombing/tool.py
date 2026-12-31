"""Automatic `Tab` radial tool-wheel detection and beachcombing tongs equipping (`ensure_tongs_equipped`)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.fishing_vision import (
    DIM_ROD_CC_THRESHOLD,
    DIM_ROD_MIN_BRIGHTNESS,
    ROD_ACTION_ROI,
    WHEEL_BADGE_ROI,
    WHEEL_CENTER_XY,
    WHEEL_SEARCH_ROI,
    FishingVision,
    _resolve_tool_ring_vk,
    dismiss_fishing_blocking_popup,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera


TONGS_ACTION_CC_THRESHOLD = 0.62
WHEEL_TONGS_CC_THRESHOLD = 0.56
# Default 2:40 (~3 o'clock) tongs slot on the 1280×720 9-slot Tab radial wheel (center = (640, 360)),
# auto-located dynamically via `wheel_tongs_icon.png` regardless of slot count, with 9/10/8 o'clock fallbacks.
WHEEL_TONGS_DEFAULT_XY: tuple[int, int] = (810, 329)
WHEEL_TONGS_FALLBACK_SLOTS: tuple[tuple[int, int], ...] = (
    (810, 329),
    (469, 329),
    (496, 444),
)
TONGS_WHEEL_LABELS = ("赶海钳", "海钳", "赶海", "钳", "tongs")
OTHER_TOOL_LABELS = ("钓竿", "鱼竿", "斧头", "斧子", "伐木", "水壶", "洒水", "浇水", "捕虫", "虫网", "铲子", "相机")
_TEMPLATE_SCALES = (0.92, 1.00, 1.08)


def _load_binary_templates(path: Path) -> list[Frame]:
    if not path.is_file():
        return []
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.size == 0:
        return []
    base = (raw >= 128).astype(np.uint8) * 255
    templates: list[Frame] = []
    h, w = base.shape[:2]
    for scale in _TEMPLATE_SCALES:
        if abs(scale - 1.0) < 1e-3:
            templates.append(base)
        else:
            nw, nh = max(8, round(w * scale)), max(8, round(h * scale))
            resized = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_NEAREST)
            templates.append((resized >= 128).astype(np.uint8) * 255)
    return templates


class TongsEquipVision:
    """Skin-independent bottom-right tongs HUD detector & radial tool-wheel helper."""

    def __init__(self, image_root: Path | None = None) -> None:
        root = Path(image_root) if image_root is not None else (RESOURCE / "image" / "exploration")
        self._tongs_action_templates = _load_binary_templates(root / "tongs_action_icon.png")
        self._wheel_tongs_templates = _load_binary_templates(root / "wheel_tongs_icon.png")

    @property
    def tongs_action_ready(self) -> bool:
        return bool(self._tongs_action_templates)

    def tongs_action_score(
        self,
        frame: Frame | None,
        *,
        roi: tuple[int, int, int, int] = ROD_ACTION_ROI,
        min_brightness: int = 195,
    ) -> float:
        """Match the skin-independent bottom-right white beachcombing tongs HUD silhouette."""
        if frame is None or frame.ndim != 3 or not self._tongs_action_templates:
            return 0.0
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]
        h, w = v.shape

        def _match(mask: Frame) -> float:
            if int(np.count_nonzero(mask)) < 80:
                return 0.0
            return max(
                (
                    float(cv2.matchTemplate(mask, tpl, cv2.TM_CCOEFF_NORMED).max())
                    for tpl in self._tongs_action_templates
                    if tpl.shape[0] <= h and tpl.shape[1] <= w
                ),
                default=0.0,
            )

        white_mask = ((v >= min_brightness) & (s <= 60)).astype(np.uint8) * 255
        nz = int(np.count_nonzero(white_mask))
        best = _match(white_mask) if nz >= 80 else 0.0
        if best >= TONGS_ACTION_CC_THRESHOLD:
            return best

        # Bright sunlit beach sand behind bottom-right HUD can flood `white_mask`; re-segment via
        # high-value cutoff + white top-hat morphological stroke filter (mirrors `rod_action_score`).
        fill_ratio = float(nz) / float(max(1, white_mask.size))
        if fill_ratio >= 0.14:
            hi_v = max(int(min_brightness) + 30, 225)
            hi_mask = ((v >= hi_v) & (s <= 55)).astype(np.uint8) * 255
            best = max(best, _match(hi_mask))
            if best < TONGS_ACTION_CC_THRESHOLD:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
                th_mask = ((tophat >= 12) & (v >= min_brightness) & (s <= 65)).astype(np.uint8) * 255
                best = max(best, _match(th_mask))
        return best

    def is_tongs_equipped(self, frame: Frame | None, *, hud: FishingVision | None = None) -> bool:
        """Return True when the bottom-right HUD shows beachcombing tongs as the active tool."""
        if frame is None:
            return False
        if self.tongs_action_score(frame) >= TONGS_ACTION_CC_THRESHOLD:
            return True
        if hud is not None and hud.is_tool_visible(frame):
            return self.tongs_action_score(frame, min_brightness=DIM_ROD_MIN_BRIGHTNESS) >= DIM_ROD_CC_THRESHOLD
        return False

    def find_wheel_tongs_slot(self, frame: Frame | None) -> tuple[int, int] | None:
        """Locate the tongs slot center `(x, y)` inside an open `Tab` wheel when template is available."""
        if frame is None or frame.ndim != 3 or not self._wheel_tongs_templates:
            return None
        rx, ry, rw, rh = WHEEL_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return None
        ch, cw = crop.shape[:2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright_bg = (hsv[:, :, 2] >= 170).astype(np.uint8) * 255
        bright_dil = cv2.dilate(bright_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        glyph_mask = ((hsv[:, :, 2] < 135) & (bright_dil > 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(glyph_mask)) < 120:
            return None
        best_val = -1.0
        best_center: tuple[int, int] | None = None
        for tpl in self._wheel_tongs_templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(glyph_mask, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) > best_val:
                best_val = float(max_val)
                best_center = (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)
        if best_center is None or best_val < WHEEL_TONGS_CC_THRESHOLD:
            return None
        return best_center

    @staticmethod
    def is_wheel_slot_highlighted(frame: Frame | None, slot_xy: tuple[int, int]) -> bool:
        if frame is None or frame.ndim != 3:
            return False
        return FishingVision.is_wheel_slot_highlighted(frame, slot_xy)


def ensure_tongs_equipped(
    runtime: Runtime,
    adapter: ForegroundInput,
    hud: FishingVision,
    equip_vision: TongsEquipVision,
    *,
    frame: Frame | None = None,
    max_attempts: int = 3,
) -> bool:
    """Auto-switch to beachcombing tongs via the `Tab` radial tool wheel (9 o'clock) if not equipped.

    Mirrors `ensure_fishing_rod_equipped` / `ensure_axe_equipped`:
    - 0ms fast path when the skin-independent bottom-right tongs HUD icon is already visible.
    - Holds `Tab`, drags toward 9 o'clock `(484, 360)` (checking OCR label & 8/10 o'clock neighbors
      if another tool occupies 9 o'clock), supports both hold-and-release, hold-and-click, and
      toggle-and-click radial wheel modes.
    """
    if not equip_vision.tongs_action_ready:
        return True

    curr = runtime.capture() if frame is None else frame
    if equip_vision.is_tongs_equipped(curr, hud=hud):
        return True

    if curr is not None and hud.tool_tab_ready and not hud.is_tool_visible(curr):
        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, curr)
        if cleared and refreshed is not None:
            curr = refreshed
            if equip_vision.is_tongs_equipped(curr, hud=hud):
                return True

    tool_vk = _resolve_tool_ring_vk(runtime)
    attempts = max(1, int(max_attempts))

    def _wheel_open(img: Frame | None) -> bool:
        if img is None:
            return False
        if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=img) is not None:
            return True
        if equip_vision.find_wheel_tongs_slot(img) is not None:
            return True
        if hud.find_wheel_rod_slot(img) is not None:
            return True
        return False

    def _slot_label_state(img: Frame | None, slot_xy: tuple[int, int]) -> str:
        """Return 'tongs' | 'other' | 'unknown' by reading hover label near slot or wheel center."""
        if img is None:
            return "unknown"
        sx, sy = slot_xy
        rois = (
            (max(0, sx - 90), max(0, sy - 95), 180, 90),
            (510, 290, 260, 140),
        )
        for roi in rois:
            if runtime.find_text(TONGS_WHEEL_LABELS, roi=roi, frame=img, ignore_case=True) is not None:
                return "tongs"
        for roi in rois:
            if runtime.find_text(OTHER_TOOL_LABELS, roi=roi, frame=img, ignore_case=True) is not None:
                return "other"
        return "unknown"

    def _point_to_slot(slot_xy: tuple[int, int]) -> tuple[Frame, bool, str]:
        vx = int(slot_xy[0] - WHEEL_CENTER_XY[0])
        vy = round((slot_xy[1] - WHEEL_CENTER_XY[1]) / max(0.5, float(runtime.capture_vertical_scale)))
        relative_camera(runtime.controller, vx, vy, humanize=False)
        runtime.sleep(0.15)
        sel = runtime.capture()
        hi = equip_vision.is_wheel_slot_highlighted(sel, slot_xy)
        lbl = _slot_label_state(sel, slot_xy)
        if not hi and lbl != "tongs":
            relative_camera(runtime.controller, int(round(vx * 1.4)), int(round(vy * 1.4)), humanize=False)
            runtime.sleep(0.12)
            sel = runtime.capture()
            hi = equip_vision.is_wheel_slot_highlighted(sel, slot_xy)
            lbl = _slot_label_state(sel, slot_xy)
        if not hi and lbl != "tongs":
            runtime.move(*slot_xy)
            runtime.sleep(0.14)
            sel = runtime.capture()
            hi = equip_vision.is_wheel_slot_highlighted(sel, slot_xy)
            lbl = _slot_label_state(sel, slot_xy)
        return (sel, hi or lbl == "tongs", lbl)

    for attempt in range(attempts):
        if runtime.stopped:
            return False
        was_fg = adapter.foreground()
        adapter.check()
        if not was_fg:
            runtime.sleep(0.18)

        tab_held = False
        wheel_opened = False
        slot_xy = WHEEL_TONGS_DEFAULT_XY
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                tab_held = True
            runtime.sleep(0.28)
            wheel_frame = runtime.capture()
            if not _wheel_open(wheel_frame):
                runtime.sleep(0.22)
                wheel_frame = runtime.capture()
                wheel_opened = _wheel_open(wheel_frame)
            else:
                wheel_opened = True

            if wheel_opened:
                detected_slot = equip_vision.find_wheel_tongs_slot(wheel_frame)
                if detected_slot is not None:
                    slot_xy = detected_slot
                    _point_to_slot(slot_xy)
                else:
                    # Probe 9 o'clock first; if OCR explicitly names a different tool (e.g. 6-slot wheel),
                    # step cleanly to 10 o'clock / 8 o'clock while Tab stays held.
                    for idx, cand_xy in enumerate(WHEEL_TONGS_FALLBACK_SLOTS):
                        slot_xy = cand_xy
                        if idx > 0:
                            # Return cursor to wheel center before probing neighbor slot.
                            runtime.move(*WHEEL_CENTER_XY)
                            runtime.sleep(0.06)
                        _, selected, lbl = _point_to_slot(slot_xy)
                        if lbl == "tongs" or (selected and lbl != "other"):
                            break
                # On retry attempts (>= 1), also click mouse while wheel is highlighted so both
                # hold-release and hold-drag-click wheel modes succeed deterministically.
                if attempt >= 1:
                    runtime.click(int(slot_xy[0]), int(slot_xy[1]), post_delay=0.12)
        finally:
            if tab_held:
                adapter.release_key(tool_vk)

        if not wheel_opened:
            if attempt + 1 < attempts and not runtime.stopped:
                runtime.sleep(0.18)
                retry_frame = runtime.capture()
                if equip_vision.is_tongs_equipped(retry_frame, hud=hud):
                    return True
                if hud.tool_tab_ready and not hud.is_tool_visible(retry_frame):
                    cleared, refreshed = dismiss_fishing_blocking_popup(runtime, retry_frame)
                    if cleared and equip_vision.is_tongs_equipped(refreshed, hud=hud):
                        return True
            continue

        runtime.sleep(0.42)
        after_frame = runtime.capture()

        # Toggle-wheel fallback: if wheel stays open after releasing Tab, click the tongs slot directly.
        if _wheel_open(after_frame):
            runtime.click(int(slot_xy[0]), int(slot_xy[1]), post_delay=0.42)
            after_frame = runtime.capture()
            if _wheel_open(after_frame):
                runtime.controller.post_click_key(tool_vk).wait()
                runtime.sleep(0.25)
                after_frame = runtime.capture()

        if equip_vision.is_tongs_equipped(after_frame, hud=hud):
            runtime.log("检测到当前未手持赶海钳，已自动通过工具轮盘切换为赶海钳。")
            return True

        if attempt + 1 < attempts and not runtime.stopped:
            runtime.sleep(0.22)
            recheck = runtime.capture()
            if equip_vision.is_tongs_equipped(recheck, hud=hud):
                runtime.log("检测到当前未手持赶海钳，已自动通过工具轮盘切换为赶海钳。")
                return True

    runtime.log("未能自动切换为赶海钳，请确认工具轮盘中已有赶海钳或手动切出赶海钳后重试。")
    return False
