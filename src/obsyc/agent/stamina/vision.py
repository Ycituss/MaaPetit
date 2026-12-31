"""Shared ultra-fast (<0.2ms, zero-OCR) hunger & quick-eat food detector for 《星布谷地》.

Kept in a registration-free module so auto-fishing actions (`action/coastal_fishing.py`,
`action/inland_lake_fishing.py`, `action/bazaar_bridge_fishing.py`) and resident
exploration assist (`action/assist/kinds/eating.py`) can share it without re-importing `@agent_action`.

At the 1280x720 reference size the food HUD sits in the lower right. Its position
and scale vary with the equipped tool, the planting HUD, and the display aspect
ratio. Find the [Z] keycap first, then check the adjacent gauge and food slot.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent import video_annotations

from obsyc.agent.game_view import horizontal_scale_of, hud_roi, panel_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.vision import anisotropic_scale, prepared_template
from obsyc.agent.zh_text import normalize_zh_ocr

from .models import EatMetrics, FoodBagBackoff


VK_Z = ord("Z")
VK_ESCAPE = 27

FOOD_Z_ROI = (1072, 588, 42, 34)
HUNGER_ZERO_ROI = (1006, 560, 38, 32)
FOOD_SLOT_ROI = (1066, 554, 52, 46)
_FOOD_KEY_SEARCH_ROI = (1048, 575, 110, 87)
_FOOD_KEY_SCALE_Y = (0.90, 1.06)
# Calibrated from real 1280x720 《星布谷地》 low-stamina tool toast screenshot
# ("没有力气时无法使用工具，试试摇树或烹饪，获得并食用食物。" pill at (410, 162, 462, 46),
# leading "没有力气" glyphs at (432, 173, 66, 24)).
# The toast can shift vertically when the game uses the full 16:10 viewport.
# Keep both crops on the same rows so text must line up with the center of the pill.
LOW_STAMINA_TOAST_ROI = (380, 136, 520, 108)
LOW_STAMINA_STRIP_ROI = (585, LOW_STAMINA_TOAST_ROI[1], 110, LOW_STAMINA_TOAST_ROI[3])
# Calibrated from real 1280x720 《星布谷地》 overeat prompt screenshot:
# - Cream dialogue bubble: "现在似乎还不是很饿，需要吃饭吗？" at (537, 574, 194, 58)
# - Right-side choice capsules: "继续食用" (862, 354, 125, 46) & "取消" (862, 410, 88, 47)
OVEREAT_BUBBLE_ROI = (360, 535, 560, 145)
OVEREAT_CHOICE_ROI = (820, 260, 420, 250)
MIRACLE_MODAL_ROI = (260, 200, 760, 380)
OVEREAT_CANCEL_KEYWORDS = ("取消", "cancel")
OVEREAT_CONTINUE_KEYWORDS = ("继续食用", "繼續食用", "确定食用", "確定食用", "确认食用", "eat more")
MIRACLE_CONFIRM_BUTTON_LABELS = (
    "继续食用",
    "繼續食用",
    "eat more",
    "确定",
    "確定",
    "确认",
    "確認",
    "confirm",
)
MIRACLE_FOOD_CONFIRM_KEYWORDS = (
    "难得烹饪",
    "難得烹飪",
    "奇迹般的美味",
    "奇蹟般的美味",
    "miracle of flavor",
    "exceptionally prepared",
)
OVEREAT_CONFIRM_KEYWORDS = (
    "还不是很饿",
    "還不是很餓",
    "不是很饿",
    "似乎还是很饱",
    "似乎還是很飽",
    "还是很饱",
    "即便再吃",
    "无法增加力气",
    "無法增加體力",
    "需要吃饭吗",
    "需要吃飯嗎",
    "无法恢复",
    "无法完全恢复",
    "不会恢复",
    "溢出",
    "继续食用",
    "繼續食用",
    "确定食用",
    "確定食用",
    "是否食用",
    "确认食用",
    "饱食度已满",
    "体力已满",
    "力气已满",
    "还没消化完",
    "還沒消化完",
    "still full",
    "won't increase my strength",
    "wont increase my strength",
    "very hungry",
    "still want to eat",
    "eat more",
    "still digesting",
)
OVEREAT_CHOICE_SETTLED_MAX_CX = 925.0

EAT_SETTLE_TIMEOUT_S = 4.2
OVEREAT_TOAST_COOLDOWN_S = 1.2
EAT_POLL_INTERVAL_S = 0.45

Z_KEY_CC_THRESHOLD = 0.80
Z_KEY_SQ_THRESHOLD = 0.78
ZERO_MASK_CC_THRESHOLD = 0.76
EMPTY_SLOT_GRAY_CC_THRESHOLD = 0.78
LOW_STAMINA_TOAST_CC_THRESHOLD = 0.78

_HUNGER_ORANGE_LOWER = np.array((4, 135, 135), dtype=np.uint8)
_HUNGER_ORANGE_UPPER = np.array((22, 255, 255), dtype=np.uint8)
_IDLE_ORANGE_LOWER = np.array((2, 88, 85), dtype=np.uint8)
_IDLE_ORANGE_UPPER = np.array((19, 255, 255), dtype=np.uint8)
# At 2560x1440 downsampled to 720p the outlined zero can occupy 141 px
# and score only 0.71 against the thin mask. Require the hole and two polls.
_IDLE_ZERO_CC_THRESHOLD = 0.68


class OCRHitLike(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def box(self) -> tuple[int, int, int, int]: ...


class _FoodRuntime(Protocol):
    @property
    def stopped(self) -> bool: ...
    def ocr(
        self,
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> Sequence[OCRHitLike]: ...
    def click(
        self,
        x: int,
        y: int,
        *,
        post_delay: float = 0.45,
        hold_alt: bool = False,
    ) -> bool: ...
    def click_box(self, box: tuple[int, int, int, int], *, post_delay: float = 0.45) -> bool: ...
    def press_key(self, target: int | str, *, post_delay: float = 0.0) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def capture(self) -> Frame: ...
    def log(self, text: str, *, detail: bool = False) -> None: ...


def _min_zero_pixels(scale: float) -> int:
    """Minimum orange pixels for a hollow zero, shrunk with the ultrawide x squeeze."""
    return max(20, round(45 * min(1.0, max(0.4, float(scale)))))


def _matches_any_keyword(text: str, keywords: Iterable[str]) -> bool:
    if not text:
        return False
    lowered = normalize_zh_ocr(text).casefold()
    return any(normalize_zh_ocr(kw).casefold() in lowered for kw in keywords)


def _matches_ocr_lines(texts: Iterable[str], keywords: Iterable[str]) -> bool:
    parts = [t.strip() for t in texts if t.strip()]
    if not parts:
        return False
    return _matches_any_keyword("".join(parts), keywords) or _matches_any_keyword(" ".join(parts), keywords)


def is_miracle_food_confirm_texts(texts: Iterable[str]) -> bool:
    """Return True if OCR lines indicate the miracle-dish confirmation prompt (TextMap 4692)."""
    return _matches_ocr_lines(texts, MIRACLE_FOOD_CONFIRM_KEYWORDS)


def is_food_bag(frame: Frame, horizontal_scale: float = 1.0) -> bool:
    """Long-Z quick-food editor: selected consumables tab AND a quick-slot control."""
    if not isinstance(frame, np.ndarray) or frame.shape != (720, 1280, 3):
        return False
    scale = round(horizontal_scale, 3)

    def matches(name: str, roi: tuple[int, int, int, int]) -> bool:
        x, y, w, h = hud_roi(roi, scale)
        crop = frame[y:y+h, x:x+w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        path = RESOURCE / "image" / "exploration" / f"food_bag_{name}.png"
        for sy in (1.0, 0.90, 1.06):
            try:
                tpl = prepared_template(path, scale=sy, scale_x=scale / sy, grayscale=True).image
            except (OSError, ValueError):
                return False
            scores = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < 0.84:
                continue
            if name == "remove":
                # All slots occupied: require the orange minus badge, not an arbitrary white dash.
                badge = crop[py:py+tpl.shape[0], px:px+tpl.shape[1]]
                orange = cv2.inRange(
                    cv2.cvtColor(badge, cv2.COLOR_BGR2HSV), np.array((3, 115, 160)), np.array((26, 255, 255))
                )
                if cv2.countNonZero(orange) < 0.3 * orange.size:
                    continue
            return True
        return False

    return matches("tab", (1160, 148, 112, 135)) and (
        matches("slot", (70, 528, 327, 148)) or matches("remove", (105, 510, 283, 133))
    )


def is_overeat_confirm_texts(texts: Iterable[str]) -> bool:
    """Return True if OCR lines indicate the game's full-stamina / overeat confirmation prompt."""
    lines = tuple(texts)
    return not is_miracle_food_confirm_texts(lines) and _matches_ocr_lines(lines, OVEREAT_CONFIRM_KEYWORDS)


@dataclass(frozen=True)
class FoodStatus:
    hud_visible: bool
    hunger_zero: bool
    food_configured: bool
    low_stamina_toast: bool = False
    toast_score: float = 0.0

    @property
    def should_eat(self) -> bool:
        return (
            self.hud_visible
            and (self.hunger_zero or self.low_stamina_toast)
            and self.food_configured
        )


@dataclass(frozen=True)
class _SqueezedFood:
    """Templates and ROIs for one horizontal squeeze of the normalized frame.

    On 21:9 `normalize()` squeezes the whole content width into 1280 px, so the bottom-right
    quick-eat HUD arrives `horizontal_scale` narrower (0.744) and shifted towards the screen
    edge. Every template and every x offset has to follow that squeeze; otherwise the `[Z]`
    keycap never matches, `hud_visible` stays False and `food_configured` collapses to False,
    which reads as "快捷栏没食物了" on a slot that is actually full.
    """

    scale: float
    z_templates: tuple[Frame, ...]
    empty_templates: tuple[Frame, ...]
    zero_shape: Frame | None
    no_stamina: Frame | None
    ui_blocked: Frame | None
    key_search_roi: tuple[int, int, int, int]
    hunger_zero_roi: tuple[int, int, int, int]
    toast_roi: tuple[int, int, int, int]
    toast_strip_roi: tuple[int, int, int, int]


class FoodVision:
    """Fast (<0.2ms, zero-OCR) dual-track detector for auto-eating (`Z`).

    Triggers when the bottom-right `[Z]` quick-eat food slot is visible and configured AND either:
    1. Hunger displays bright orange `0` (`hunger_zero`), OR
    2. The top-center dark toast `"没有力气..."` appears when remaining stamina is non-zero
       but insufficient for a tool action like multi-tile watering (`low_stamina_toast`).
    """

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        *,
        horizontal_scale_fn: Callable[[], float] | None = None,
        runtime: object | None = None,
    ):
        self._image_root = image_root
        self._horizontal_scale_fn = horizontal_scale_fn or (
            lambda: getattr(runtime, "capture_horizontal_scale", horizontal_scale_of(runtime))
        )
        self.metrics = EatMetrics()
        self._squeezed_cache: dict[float, _SqueezedFood] = {}
        self._idle_zero_at: float | None = None
        self.bag_backoff = FoodBagBackoff()
        self._z_tpl = self._load_bgr("food_z_key.png")
        self._empty_gray = self._load_gray("food_empty.png")
        self._zero_mask = self._load_gray("food_zero_mask.png")
        self._no_stamina_gray = self._load_gray("food_no_stamina.png")
        self._ui_blocked_gray = self._load_gray("food_ui_blocked.png")
        self._z_templates = self._scaled_hud_templates(self._z_tpl) if self._z_tpl is not None else ()
        self._empty_templates = self._scaled_hud_templates(self._empty_gray) if self._empty_gray is not None else ()
        if self._zero_mask is not None:
            x, y, w, h = cv2.boundingRect(self._zero_mask)
            self._zero_shape = self._zero_mask[y:y + h, x:x + w]
        else:
            self._zero_shape = None

    def horizontal_scale(self) -> float:
        """Horizontal squeeze of the normalized frame this detector is reading."""
        if self._horizontal_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.4, float(self._horizontal_scale_fn())))
        except (TypeError, ValueError):
            return 1.0

    def _squeezed(self) -> _SqueezedFood:
        scale = round(self.horizontal_scale(), 3)
        cached = self._squeezed_cache.get(scale)
        if cached is None:
            cached = self._build_squeezed(scale)
            self._squeezed_cache[scale] = cached
        return cached

    def _build_squeezed(self, scale: float) -> _SqueezedFood:
        def squeeze(image: Frame, *, y_scale: float = 1.0) -> Frame:
            return anisotropic_scale(image, y_scale, scale)

        z_templates = (
            tuple(squeeze(t) for t in self._scaled_hud_templates(self._z_tpl))
            if self._z_tpl is not None
            else ()
        )
        empty_templates = (
            tuple(squeeze(t) for t in self._scaled_hud_templates(self._empty_gray))
            if self._empty_gray is not None
            else ()
        )
        return _SqueezedFood(
            scale=scale,
            z_templates=z_templates,
            empty_templates=empty_templates,
            zero_shape=None if self._zero_shape is None else squeeze(self._zero_shape),
            no_stamina=None if self._no_stamina_gray is None else squeeze(self._no_stamina_gray),
            ui_blocked=None if self._ui_blocked_gray is None else squeeze(self._ui_blocked_gray),
            # The [Z] widget is pinned to the bottom-right corner -> edge anchored.
            key_search_roi=hud_roi(_FOOD_KEY_SEARCH_ROI, scale),
            hunger_zero_roi=hud_roi(HUNGER_ZERO_ROI, scale),
            # The stamina toast is a centred pill -> it shrinks inside the 16:9 band.
            toast_roi=panel_roi(LOW_STAMINA_TOAST_ROI, scale),
            toast_strip_roi=panel_roi(LOW_STAMINA_STRIP_ROI, scale),
        )

    @staticmethod
    def _scaled_hud_templates(image: Frame) -> tuple[Frame, ...]:
        h, w = image.shape[:2]
        scaled = tuple(
            cv2.resize(image, (w, max(1, round(h * scale))), interpolation=cv2.INTER_LINEAR)
            for scale in _FOOD_KEY_SCALE_Y
        )
        return (image, *scaled)

    def _load_bgr(self, filename: str) -> Frame | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    def _load_gray(self, filename: str) -> Frame | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 2 else None

    @property
    def ready(self) -> bool:
        return bool(self._z_templates and self._empty_templates and self._zero_shape is not None and self._zero_shape.size)

    @property
    def toast_ready(self) -> bool:
        return self._no_stamina_gray is not None

    def _zero_threshold(self, sq: _SqueezedFood) -> float:
        """NCC floor for the hollow zero, relaxed for quantization-limited squeezed glyphs.

        At 21:9 the digit arrives ~8 px wide. Losing a single column there costs ~0.2 NCC
        without changing what the glyph is, so the structural gates (single hollow
        component, no adjacent digit, no filled centre) carry the decision instead.
        """
        template = sq.zero_shape
        if template is not None and template.shape[1] < 10:
            return _IDLE_ZERO_CC_THRESHOLD
        return ZERO_MASK_CC_THRESHOLD

    def _match_low_stamina_toast(self, frame: Frame, sq: _SqueezedFood) -> float:
        return self._match_tool_toast(frame, sq.no_stamina, sq)

    def eat_rejected(self, frame: Frame) -> bool:
        """Recognize 当前状态无法打开界面, which can follow a rejected Z during a tool swing."""
        sq = self._squeezed()
        return self._match_tool_toast(frame, sq.ui_blocked, sq) >= LOW_STAMINA_TOAST_CC_THRESHOLD

    @staticmethod
    def _dark_toast_strip(frame: Frame, sq: _SqueezedFood) -> NDArray[np.bool_] | None:
        """Return boolean mask of neutral dark charcoal pixels in the center toast strip."""
        sx, sy, sw, sh = sq.toast_strip_roi
        strip = frame[sy:sy + sh, sx:sx + sw]
        if strip.ndim != 3 or strip.size == 0:
            return None
        b = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        r = strip[:, :, 2].astype(np.int16)
        dark = (b < 118) & (g < 118) & (r < 122) & (np.abs(r - b) < 35)
        if float(dark.mean()) < 0.16:
            return None
        return dark

    def has_center_toast_pill(self, frame: Frame) -> bool:
        """Language-agnostic precheck for a top-center dark toast pill containing bright text.

        Used to guard OCR-skipping fast paths so non-zh-CN toasts (e.g. English
        ``out of Strength``) or short-lived center notices are never missed when the
        zh-CN text template cannot match.
        """
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        sq = self._squeezed()
        dark = self._dark_toast_strip(frame, sq)
        if dark is None:
            return False
        rx, ry, rw, rh = sq.toast_roi
        crop = frame[ry:ry + rh, rx:rx + rw]
        if crop.ndim != 3 or crop.size == 0:
            return False
        band_h = min(32, dark.shape[0])
        if band_h <= 0:
            return False
        row_dark = dark.mean(axis=1).astype(np.float32)
        kernel = np.ones(band_h, dtype=np.float32) / float(band_h)
        band_dark = np.convolve(row_dark, kernel, mode="valid")
        qualifying = np.flatnonzero(band_dark >= 0.45)
        if qualifying.size == 0:
            return False
        y0 = int(qualifying[0])
        y1 = min(crop.shape[0], int(qualifying[-1]) + band_h)
        band_gray = cv2.cvtColor(crop[y0:y1, :], cv2.COLOR_BGR2GRAY)
        bright_px = int(np.count_nonzero(band_gray >= 165))
        if bright_px < 20:
            return False
        contrast = float(np.percentile(band_gray, 98) - np.percentile(band_gray, 20))
        return contrast >= 65.0

    @staticmethod
    def _match_tool_toast(frame: Frame, reference: Frame | None, sq: _SqueezedFood) -> float:
        """Match the text and confirm the charcoal pill at the same height."""
        if reference is None:
            return 0.0

        dark = FoodVision._dark_toast_strip(frame, sq)
        if dark is None:
            return 0.0

        rx, ry, rw, rh = sq.toast_roi
        crop = frame[ry:ry + rh, rx:rx + rw]
        if crop.ndim != 3 or crop.size == 0:
            return 0.0
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = reference.shape
        compact = cv2.resize(reference, (width, round(height * 0.90)), interpolation=cv2.INTER_LINEAR)
        best = 0.0
        for template in (reference, compact):
            th, tw = template.shape
            result = cv2.matchTemplate(crop_gray, template, cv2.TM_CCOEFF_NORMED)
            valid = np.where(np.isfinite(result) & (result <= 1.01), result, 0.0)
            _, score, _, (lx, ly) = cv2.minMaxLoc(valid)
            if score < LOW_STAMINA_TOAST_CC_THRESHOLD:
                best = max(best, score)
                continue
            if float(dark[ly:ly + th].mean()) < 0.45:
                continue
            patch = crop_gray[ly:ly + th, lx:lx + tw]
            margin = np.concatenate([patch[:3, :].ravel(), patch[-3:, :].ravel()])
            if float(np.median(margin)) > 115.0:
                continue
            if float(np.percentile(patch, 96) - np.percentile(patch, 15)) < 65.0:
                continue
            if score > best:
                video_annotations.publish_frame_boxes(
                    frame, ((rx + lx, ry + ly, tw, th),), label=video_annotations.Label.LOW_STAMINA, scores=(score,),
                )
            best = max(best, score)
        return best

    def _match_hunger_zero(
        self,
        frame: Frame,
        key_xy: tuple[int, int] | None,
        sq: _SqueezedFood,
        *,
        adaptive: bool = False,
        pre_eat: bool = False,
    ) -> float:
        """Require a single hollow zero in the short band to the left of the food key."""
        template = sq.zero_shape
        if template is None or not template.size:
            return 0.0

        scale = sq.scale
        if key_xy is None:
            x, y, w, h = sq.hunger_zero_roi
        else:
            kx, ky = key_xy
            x, y = kx - round(87 * scale), ky - 51
            w, h = max(1, round(48 * scale)), 39
        x, y = max(0, x), max(0, y)
        patch = frame[y:y + h, x:x + w]
        if patch.ndim != 3 or patch.shape[0] < h or patch.shape[1] < w:
            return 0.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if not adaptive:
            orange = cv2.inRange(hsv, _HUNGER_ORANGE_LOWER, _HUNGER_ORANGE_UPPER)
            return self._score_zero_mask(orange, template, adaptive=False, scale=scale)

        orange = cv2.inRange(hsv, _IDLE_ORANGE_LOWER, _IDLE_ORANGE_UPPER)
        if cv2.countNonZero(orange) < _min_zero_pixels(scale):
            return 0.0
        # Keep the dim-digit detector. On yellow grass the red-blue difference
        # can be as strong as the digit, so retry with red-green contrast.
        chroma = cv2.subtract(patch[:, :, 2], patch[:, :, 0])
        chroma[orange == 0] = 0
        threshold, _ = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        _, strokes = cv2.threshold(chroma, max(48, threshold), 255, cv2.THRESH_BINARY)
        score = self._score_zero_mask(strokes, template, adaptive=True, scale=scale)
        if score >= _IDLE_ZERO_CC_THRESHOLD:
            return score

        # At 1440p the solid strokes have R-G near 93. Blended edge pixels
        # can add a column to the 11 px glyph. Keep only its orange core.
        red_green = cv2.subtract(patch[:, :, 2], patch[:, :, 1])
        core = orange.copy()
        core[red_green < 64] = 0
        score = max(score, self._score_zero_mask(core, template, adaptive=True, scale=scale))
        if score < _IDLE_ZERO_CC_THRESHOLD and pre_eat:
            # A shaded zero above pond water can lose its outline at the stronger cutoff.
            # Separate the core from blended edges before accepting the full outline.
            for cutoff in (58, 50):
                core = orange.copy()
                core[red_green < cutoff] = 0
                score = max(score, self._score_zero_mask(core, template, adaptive=True, scale=scale))
                if score >= _IDLE_ZERO_CC_THRESHOLD:
                    break
        return score

    @staticmethod
    def _score_zero_mask(
        orange: Frame, template: Frame, *, adaptive: bool, scale: float = 1.0,
    ) -> float:
        """Both color passes must isolate a single hollow digit in the same HUD band."""
        scale = min(1.0, max(0.4, float(scale)))
        if cv2.countNonZero(orange) < _min_zero_pixels(scale):
            return 0.0

        # Glyph bounds are reference pixels; on ultrawide the digit arrives `scale` narrower.
        min_w = max(3, round(7 * scale))
        max_w = max(min_w + 1, round(16 * scale))
        max_area = max(1, round((165 if adaptive else 135) * scale))
        min_area = max(1, round(45 * scale))
        neighbour = max(3, round(7 * scale))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
        best = 0.0
        for idx, (sx, sy, sw, sh, area) in enumerate(stats[1:], start=1):
            if not (min_area <= area <= max_area and min_w <= sw <= max_w and 11 <= sh <= 21):
                continue
            # Reject the zero in a multi-digit number. Ignore orange objects elsewhere in the ROI.
            row = orange[sy:sy + sh]
            if (
                cv2.countNonZero(row[:, max(0, sx - neighbour):sx])
                + cv2.countNonZero(row[:, sx + sw:sx + sw + neighbour])
                > 8
            ):
                continue
            glyph = labels[sy:sy + sh, sx:sx + sw] == idx
            if float(np.mean(glyph[sh // 3:2 * sh // 3, sw // 3:2 * sw // 3])) > 0.35:
                continue
            if adaptive:
                # Reject open digits, 6/9 and the two smaller holes of an 8.
                if abs(sx + sw / 2 - 26 * scale) > 9 or abs(sy + sh / 2 - 21) > 9:
                    continue
                holes = cv2.connectedComponentsWithStats((~np.pad(glyph, 1)).astype(np.uint8))[2][2:]
                if len(holes) != 1:
                    continue
                _, hy, _, hh, _ = holes[0]
                if hh < sh * 0.42 or abs(hy - 1 + hh / 2 - sh / 2) > sh * 0.14:
                    continue
            normalized = cv2.resize(glyph.astype(np.uint8) * 255, template.shape[::-1], interpolation=cv2.INTER_LINEAR)
            score = float(cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED)[0, 0])
            best = max(best, score)
        return best

    def _locate_z_keycap(self, frame: Frame, sq: _SqueezedFood) -> tuple[int, int] | None:
        x, y, w, h = sq.key_search_roi
        crop = frame[y:y + h, x:x + w]
        for template in sq.z_templates:
            th, tw = template.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            corr = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
            _, cc, _, (px, py) = cv2.minMaxLoc(corr)
            if cc < Z_KEY_CC_THRESHOLD:
                continue
            patch = crop[py:py + th, px:px + tw]
            similarity = 1.0 - float(cv2.matchTemplate(patch, template, cv2.TM_SQDIFF_NORMED)[0, 0])
            if similarity >= Z_KEY_SQ_THRESHOLD:
                return (x + px + tw // 2, y + py + th // 2)
        return None

    def is_hud_visible(self, frame: Frame) -> bool:
        """Return True if the bottom-right [Z] quick-eat keycap is visible."""
        return (
            frame.ndim == 3
            and frame.shape[0] >= 720
            and frame.shape[1] >= 1280
            and self._locate_z_keycap(frame, self._squeezed()) is not None
        )

    def diagnose_hud(self, frame: Frame) -> dict[str, object]:
        """Measure best [Z] keycap template scores and ROI for failure diagnostics only."""
        scale = round(self.horizontal_scale(), 3)
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[0] < 720
            or frame.shape[1] < 1280
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or not self.ready
        ):
            return {"ready": bool(self.ready), "h_scale": scale}

        sq = self._squeezed()
        x, y, w, h = sq.key_search_roi
        crop = frame[y:y + h, x:x + w]
        best_cc = -1.0
        best_sq = 0.0
        best_passed_cc: tuple[float, float] | None = None
        for template in sq.z_templates:
            th, tw = template.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            corr = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
            valid = np.where(np.isfinite(corr) & (corr <= 1.01), corr, -1.0)
            _, cc_raw, _, (px, py) = cv2.minMaxLoc(valid)
            cc = float(cc_raw)
            patch = crop[py:py + th, px:px + tw]
            sq_raw = float(cv2.matchTemplate(patch, template, cv2.TM_SQDIFF_NORMED)[0, 0])
            sim = 1.0 - sq_raw if np.isfinite(sq_raw) else 0.0
            if cc > best_cc:
                best_cc, best_sq = cc, sim
            if cc >= Z_KEY_CC_THRESHOLD and (best_passed_cc is None or sim > best_passed_cc[1]):
                best_passed_cc = (cc, sim)
        if best_passed_cc is not None:
            best_cc, best_sq = best_passed_cc
        return {
            "ready": True,
            "z_cc": round(max(0.0, best_cc), 4),
            "z_sq": round(max(0.0, best_sq), 4),
            "z_cc_thr": Z_KEY_CC_THRESHOLD,
            "z_sq_thr": Z_KEY_SQ_THRESHOLD,
            "h_scale": sq.scale,
            "z_roi": [x, y, w, h],
        }

    def _empty_slot_score(self, frame: Frame, key_xy: tuple[int, int], sq: _SqueezedFood) -> float:
        """Grayscale NCC against the crossed spoon-and-fork placeholder above the key."""
        x, y = key_xy
        dx = max(1, round(33 * sq.scale))
        top, bottom = max(0, y - 54), max(0, y - 4)
        if bottom <= top:
            return 0.0
        crop = cv2.cvtColor(frame[top:bottom, max(0, x - dx):x + dx], cv2.COLOR_BGR2GRAY)
        best = 0.0
        for template in sq.empty_templates:
            th, tw = template.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            result = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
            valid = np.where(np.isfinite(result) & (result <= 1.01), result, 0.0)
            best = max(best, float(cv2.minMaxLoc(valid)[1]))
        return best

    def inspect_resident(self, frame: Frame, *, hud_clear: bool, now: float) -> FoodStatus:
        """Confirm a faint standalone zero on two idle polls, without waiting for a tool toast."""
        status, key = self._inspect_with_key(frame)
        previous = self._idle_zero_at
        self._idle_zero_at = None
        if not hud_clear or status.should_eat or not status.food_configured:
            return status
        if key is None or self._match_hunger_zero(frame, key, self._squeezed(), adaptive=True) < _IDLE_ZERO_CC_THRESHOLD:
            return status
        self._idle_zero_at = now
        if previous is not None and 0.0 < now - previous <= 1.5:
            return replace(status, hunger_zero=True)
        return status

    def recheck_zero(self, frame: Frame) -> FoodStatus:
        """Recheck a previously confirmed zero before the first press, never start a meal."""
        status, key = self._inspect_with_key(frame)
        # The last portion may be gone while hunger is still zero.
        if key is None or status.hunger_zero or status.low_stamina_toast:
            return status
        score = self._match_hunger_zero(frame, key, self._squeezed(), adaptive=True, pre_eat=True)
        return replace(status, hunger_zero=True) if score >= _IDLE_ZERO_CC_THRESHOLD else status

    def inspect(self, frame: Frame) -> FoodStatus:
        """Detect the visible food slot and whether the gauge or toast requires eating."""
        return self._inspect_with_key(frame, adaptive_zero=True)[0]

    def _inspect_with_key(self, frame: Frame, *, adaptive_zero: bool = False) -> tuple[FoodStatus, tuple[int, int] | None]:
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280 or not self.ready:
            return FoodStatus(False, False, False), None

        sq = self._squeezed()
        key = self._locate_z_keycap(frame, sq)
        zero_score = self._match_hunger_zero(frame, key, sq)
        hunger_zero = zero_score >= self._zero_threshold(sq)
        # 通常タスクでは Z 枠を確認できた場合だけ、色差で暗い単独の 0 を再判定する。
        # 常駐補助は従来どおり 2 回の確認を必要とする。
        if adaptive_zero and not hunger_zero and key is not None:
            hunger_zero = self._match_hunger_zero(frame, key, sq, adaptive=True) >= ZERO_MASK_CC_THRESHOLD
        toast_score = 0.0 if hunger_zero else self._match_low_stamina_toast(frame, sq)
        empty_score = self._empty_slot_score(frame, key, sq) if key is not None else 0.0
        return FoodStatus(
            hud_visible=key is not None,
            hunger_zero=hunger_zero,
            food_configured=key is not None and empty_score < EMPTY_SLOT_GRAY_CC_THRESHOLD,
            low_stamina_toast=toast_score >= LOW_STAMINA_TOAST_CC_THRESHOLD,
            toast_score=toast_score,
        ), key
