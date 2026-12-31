"""Automatically open 飞流星 and 漂流星 from the in-game Backpack (消耗品 tab).

Calibrated from real 2560x1600 (16:10 MatchWidth) gameplay recordings and scaled
anisotropically via `anisotropic_scale` + `GameViewport` anchors to work across
16:9, 16:10, and 21:9 ultrawide layouts in both foreground and background mode.

Safety invariant:
- Visual template matching locates candidate meteor slots only.
- Before clicking 「打开」, the item detail bubble title is always verified via
  OCR (with Traditional-to-Simplified normalization) to exactly match an allowed
  meteor name (飞流星 / 漂流星). Unconfirmed slots are never opened.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Literal, Protocol

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent import video_annotations
from obsyc.agent.claim_assist import OCRHitLike, load_resource_bgr
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import (
    GameViewport,
    REFERENCE_VIEWPORT,
    click_panel,
    hud_roi,
    hud_x,
    scales_of,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.backpack_tabs import backpack_tab
from obsyc.agent.shared.phone import shows_phone
from obsyc.agent.shared.reward_page import shows_reward
from obsyc.agent.shared.world_hud import shows_world
from obsyc.agent.task_control import task_time
from obsyc.agent.vision import anisotropic_scale
from obsyc.agent.zh_text import normalize_zh_ocr

MeteorKind = Literal["flying", "drifting"]
MeteorFilter = Literal["all", "flying", "drifting"]

FLYING_TEMPLATE_PATH = "ui/meteor_flying.png"
DRIFTING_TEMPLATE_PATH = "ui/meteor_drifting.png"

# Calibrated from 57 real gameplay frames across 16:10, simulated 16:9, and simulated 21:9:
# - Non-meteor max FP across all 57 frames (bottles, gift boxes, recipes, furniture, empty slots,
#   postcards, overworld HUD): <= 0.575.
# - Cursor-occluded min TP: >= 0.801; unoccluded median TP: >= 0.983.
# - Winner-takes-all cross classification error between 飞流星 and 漂流星: 0 / 484.
DEFAULT_MATCH_THRESHOLD = 0.80
SINGLE_TEMPLATE_THRESHOLD = 0.85
BASE_NMS_RADIUS = 28

# Calibrated 1280x720 reference ROIs and anchored points.
BAG_HUD_ENTRY_ROI = (1060, 0, 220, 110)

BAG_GRID_ROI = (870, 50, 325, 615)

PHONE_CLOSE_X_PT = (58, 128)

# Right-edge anchored reference points (1280x720 16:9).
# Tab 0 (消耗品) is vertically centered on the 6-tab column (anchor_y = 360).
BAG_CONSUMABLES_TAB_PT = (1222, 216)
# Bag close X is top-right anchored (anchor_y = 0).
BAG_CLOSE_X_PT = (1222, 30)
# Grid scroll/swipe anchor point inside the 4-column right drawer.
BAG_SCROLL_PT = (1030, 360)
BAG_SWIPE_START_Y = 540
BAG_SWIPE_END_Y = 220

# Item detail bubble & postcard modal ROIs.
DETAIL_TITLE_ROI = (560, 175, 320, 165)
DETAIL_OPEN_BTN_ROI = (560, 395, 340, 150)
POSTCARD_CLAIM_BTN_ROI = (450, 515, 380, 145)
BLOCKING_PROMPT_ROI = (300, 100, 680, 460)
BLOCKING_CONFIRM_ROI = (380, 340, 520, 240)
FULL_SCREEN_ROI = (0, 0, 1280, 720)
SAFE_EMPTY_POINT = (640, 675)

METEOR_NAMES: dict[MeteorKind, str] = {
    "flying": "飞流星",
    "drifting": "漂流星",
}

BLOCKING_FULL_KEYWORDS = (
    "背包已满",
    "空间不足",
    "请先清理背包",
    "无法打开",
    "超出上限",
    "已达上限",
    "inventoryisfull",
    "backpackisfull",
    "inventoryfull",
    "backpackfull",
)
BLOCKING_CONFIRM_KEYWORDS = ("确认", "确定", "我知道了", "知道了", "关闭")
NETWORK_MODAL_KEYWORDS = ("重新连接", "网络异常", "网络波动", "请重新登录")
EXIT_DIALOG_KEYWORDS = ("退出游戏", "返回登录", "确定退出", "离开游戏")
EXIT_CANCEL_KEYWORDS = ("取消", "继续游戏", "返回")

_FAILURE_REASON_LABELS: dict[str, str] = {
    "capture_failed": "画面截取失败",
    "bag_lost": "背包界面异常中断且未能恢复",
    "open_button_missing": "连续多次未识别到详情气泡中的「打开」按钮",
    "postcard_timeout": "连续多次点击「打开」后等待明信片超时",
}

HARD_MAX_OPEN = 500
MAX_SCROLL_PAGES = 30
MAX_SCROLL_TOP_STEPS = 6
MAX_CONSECUTIVE_OPEN_FAILURES = 3
POSTCARD_WAIT_TIMEOUT_S = 5.0
OPEN_RETRY_AFTER_S = 1.2
RETURN_BAG_TIMEOUT_S = 3.2
FRAME_CHANGE_THRESHOLD = 2.5

_DECORATION_RE = re.compile(r"[\s•·●◦・\-_:：()（）\[\]【】]+")


@dataclass(frozen=True)
class MeteorCandidate:
    """Detected meteor icon candidate in normalized 1280x720 coordinates."""

    kind: MeteorKind
    score: float
    center: tuple[int, int]
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class OpenMeteorsResult:
    """Summary returned by an `OpenMeteorsAction` execution."""

    succeeded: bool
    opened_flying: int = 0
    opened_drifting: int = 0
    stop_reason: str = "completed"

    @property
    def total_opened(self) -> int:
        return self.opened_flying + self.opened_drifting


class OpenMeteorsRuntime(Protocol):
    """Narrow runtime boundary satisfied by both `Runtime` and lightweight test fakes."""

    @property
    def stopped(self) -> bool: ...
    def _use_background_input(self) -> bool: ...
    def capture(self) -> Frame | None: ...
    def ocr(
        self,
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = ...,
        anchor: str = ...,
    ) -> Sequence[OCRHitLike]: ...
    def find_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = ...,
        exact: bool = ...,
        anchor: str = ...,
    ) -> OCRHitLike | None: ...
    def click(self, x: int, y: int, /, *, post_delay: float = ...) -> bool: ...
    def click_box(self, box: tuple[int, int, int, int], /, *, post_delay: float = ...) -> bool: ...
    def click_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: Sequence[int] = ...,
        post_delay: float = ...,
        exact: bool = ...,
        anchor: str = ...,
    ) -> OCRHitLike | None: ...
    def press_key(
        self,
        target: str | int,
        /,
        *,
        post_delay: float = ...,
        allow_brief_focus: bool = ...,
    ) -> bool: ...
    def scroll(
        self,
        x: int,
        y: int,
        /,
        *,
        dy: int = ...,
        steps: int = ...,
        post_delay: float = ...,
    ) -> bool: ...
    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        /,
        *,
        duration_ms: int = ...,
        end_hold_ms: int = ...,
        post_delay: float = ...,
    ) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def log(self, message: str, /, *, detail: bool = ...) -> None: ...


def parse_meteor_types(value: object) -> MeteorFilter:
    """Normalize the `meteor_types` action parameter to `'all' | 'flying' | 'drifting'`."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("flying", "飞流星", "飛流星"):
            return "flying"
        if cleaned in ("drifting", "漂流星"):
            return "drifting"
    return "all"


def parse_max_open(value: object) -> int:
    """Normalize `max_open` to a non-negative integer (`0` means open all)."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    if isinstance(value, str):
        try:
            return max(0, int(value.strip()))
        except ValueError:
            return 0
    return 0


def _allowed_kinds(meteor_types: MeteorFilter) -> frozenset[MeteorKind]:
    if meteor_types == "flying":
        return frozenset({"flying"})
    if meteor_types == "drifting":
        return frozenset({"drifting"})
    return frozenset({"flying", "drifting"})


def _viewport_of(runtime: object) -> GameViewport:
    viewport = getattr(runtime, "frame_viewport", None)
    return viewport if isinstance(viewport, GameViewport) else REFERENCE_VIEWPORT


def _clamped_hud_roi(
    frame: Frame, roi: tuple[int, int, int, int], horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = hud_roi(roi, horizontal_scale)
    rx = max(0, min(fw - 1, rx))
    ry = max(0, min(fh - 1, ry))
    rw = max(0, min(rw, fw - rx))
    rh = max(0, min(rh, fh - ry))
    return (rx, ry, rw, rh)


def _bag_consumables_tab_point(viewport: GameViewport) -> tuple[int, int]:
    px = hud_x(BAG_CONSUMABLES_TAB_PT[0], viewport.horizontal_scale)
    py = round(360 + (BAG_CONSUMABLES_TAB_PT[1] - 360) * viewport.vertical_scale)
    return (px, py)


def _bag_close_x_point(viewport: GameViewport) -> tuple[int, int]:
    px = hud_x(BAG_CLOSE_X_PT[0], viewport.horizontal_scale)
    py = max(1, round(BAG_CLOSE_X_PT[1] * viewport.vertical_scale))
    return (px, py)


def _bag_scroll_point(viewport: GameViewport) -> tuple[int, int]:
    return (hud_x(BAG_SCROLL_PT[0], viewport.horizontal_scale), BAG_SCROLL_PT[1])


def detect_meteors(
    frame: Frame | None,
    *,
    flying_template: Frame | None,
    drifting_template: Frame | None,
    meteor_types: MeteorFilter = "all",
    roi: tuple[int, int, int, int] = BAG_GRID_ROI,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
) -> list[MeteorCandidate]:
    """Detect flying and/or drifting meteor slots in the backpack grid using WTA template matching."""
    if frame is None or frame.ndim != 3 or frame.size == 0:
        return []
    allowed = _allowed_kinds(meteor_types)
    rx, ry, rw, rh = _clamped_hud_roi(frame, roi, horizontal_scale)
    if rw <= 0 or rh <= 0:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]

    scaled_flying = (
        anisotropic_scale(flying_template, scale_x=horizontal_scale, scale_y=vertical_scale)
        if flying_template is not None
        else None
    )
    scaled_drifting = (
        anisotropic_scale(drifting_template, scale_x=horizontal_scale, scale_y=vertical_scale)
        if drifting_template is not None
        else None
    )

    res_fly: Frame | None = None
    res_dri: Frame | None = None
    tpl_wh: tuple[int, int] | None = None

    if scaled_flying is not None:
        fh, fw = scaled_flying.shape[:2]
        if crop.shape[0] >= fh and crop.shape[1] >= fw:
            res_fly = cv2.matchTemplate(crop, scaled_flying, cv2.TM_CCOEFF_NORMED)
            tpl_wh = (fw, fh)
    if scaled_drifting is not None:
        dh, dw = scaled_drifting.shape[:2]
        if crop.shape[0] >= dh and crop.shape[1] >= dw:
            res_dri = cv2.matchTemplate(crop, scaled_drifting, cv2.TM_CCOEFF_NORMED)
            if tpl_wh is None:
                tpl_wh = (dw, dh)

    if res_fly is None and res_dri is None:
        return []

    raw_hits: list[tuple[float, MeteorKind, int, int, int, int]] = []
    if res_fly is not None and res_dri is not None and res_fly.shape == res_dri.shape:
        # Winner-takes-all between both meteor templates prevents cross-type false clicks
        # when the user filters to only 飞流星 or only 漂流星.
        assert tpl_wh is not None
        tw, th = tpl_wh
        best_map = np.maximum(res_fly, res_dri)
        ys, xs = np.where(best_map >= threshold)
        for y, x in zip(ys, xs):
            f_score = float(res_fly[y, x])
            d_score = float(res_dri[y, x])
            if f_score >= d_score:
                raw_hits.append((f_score, "flying", rx + int(x), ry + int(y), tw, th))
            else:
                raw_hits.append((d_score, "drifting", rx + int(x), ry + int(y), tw, th))
    else:
        single_thresh = max(threshold, SINGLE_TEMPLATE_THRESHOLD)
        for kind, res, stpl in (
            ("flying", res_fly, scaled_flying),
            ("drifting", res_dri, scaled_drifting),
        ):
            if res is None or stpl is None:
                continue
            th, tw = stpl.shape[:2]
            ys, xs = np.where(res >= single_thresh)
            for y, x in zip(ys, xs):
                raw_hits.append((float(res[y, x]), kind, rx + int(x), ry + int(y), tw, th))

    if not raw_hits:
        return []

    raw_hits.sort(key=lambda item: item[0], reverse=True)
    nms_x = max(18, round(BASE_NMS_RADIUS * horizontal_scale))
    nms_y = max(18, round(BASE_NMS_RADIUS * vertical_scale))

    kept: list[MeteorCandidate] = []
    for score, kind, bx, by, bw, bh in raw_hits:
        cx, cy = bx + bw // 2, by + bh // 2
        if any(abs(cx - item.center[0]) <= nms_x and abs(cy - item.center[1]) <= nms_y for item in kept):
            continue
        kept.append(MeteorCandidate(kind=kind, score=score, center=(cx, cy), box=(bx, by, bw, bh)))

    filtered = [item for item in kept if item.kind in allowed]
    row_bucket = max(1, round(30 * vertical_scale))
    filtered.sort(key=lambda item: (item.center[1] // row_bucket, item.center[0]))

    if filtered:
        video_annotations.publish_frame_boxes(
            frame,
            tuple(item.box for item in filtered),
            label=video_annotations.Label.TEMPLATE,
            scores=tuple(item.score for item in filtered),
        )
    return filtered


def _clean_ocr_token(text: str) -> str:
    return _DECORATION_RE.sub("", normalize_zh_ocr(text.strip()))


def classify_detail_title(hits: Sequence[OCRHitLike]) -> MeteorKind | None:
    """Strictly verify the item detail bubble title is 飞流星 or 漂流星."""
    for hit in sorted(hits, key=lambda h: h.box[1]):
        token = _clean_ocr_token(hit.text)
        if token == METEOR_NAMES["flying"]:
            return "flying"
        if token == METEOR_NAMES["drifting"]:
            return "drifting"
    return None


def find_action_button(
    hits: Sequence[OCRHitLike],
    keyword: str,
    *,
    forbid: Sequence[str] = (),
) -> OCRHitLike | None:
    """Find a short action button label (`打开` / `领取`) with zh-TW normalization."""
    norm_kw = _clean_ocr_token(keyword)
    norm_forbid = tuple(_clean_ocr_token(bad) for bad in forbid if bad)
    exact_match: OCRHitLike | None = None
    short_match: OCRHitLike | None = None
    for hit in hits:
        token = _clean_ocr_token(hit.text)
        if not token or any(bad in token for bad in norm_forbid):
            continue
        if token == norm_kw:
            exact_match = hit
            break
        if norm_kw in token and len(token) <= len(norm_kw) + 2 and short_match is None:
            short_match = hit
    return exact_match or short_match


def has_blocking_prompt(hits: Sequence[OCRHitLike]) -> bool:
    """Detect backpack-full or cannot-open warning overlays/toasts."""
    if not hits:
        return False
    tokens = [_clean_ocr_token(hit.text).lower() for hit in hits]
    joined = "".join(tokens)
    return any(kw in joined for kw in BLOCKING_FULL_KEYWORDS)


def _grid_changed(
    prev: Frame | None,
    curr: Frame | None,
    roi: tuple[int, int, int, int],
    *,
    horizontal_scale: float = 1.0,
) -> bool:
    if prev is None or curr is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = _clamped_hud_roi(curr, roi, horizontal_scale)
    if rw <= 0 or rh <= 0:
        return False
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > FRAME_CHANGE_THRESHOLD


def _is_main_hud(runtime: OpenMeteorsRuntime, frame: Frame | None) -> bool:
    return shows_world(frame, scales_of(runtime), RuntimeOps(runtime).read)


def _is_phone_open(runtime: OpenMeteorsRuntime, frame: Frame | None) -> bool:
    return shows_phone(frame, scales_of(runtime), RuntimeOps(runtime).read)


def _is_consumables_tab(runtime: OpenMeteorsRuntime, frame: Frame | None) -> bool:
    tab = backpack_tab(frame, scales_of(runtime), RuntimeOps(runtime).read)
    return tab is not None and tab.key == "consumables"


def _is_bag_open(runtime: OpenMeteorsRuntime, frame: Frame | None) -> bool:
    return backpack_tab(frame, scales_of(runtime), RuntimeOps(runtime).read) is not None


def _dismiss_exit_dialog(runtime: OpenMeteorsRuntime, frame: Frame | None) -> bool:
    if frame is None:
        return False
    hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame, anchor="panel")
    norm_texts = [normalize_zh_ocr(h.text) for h in hits]
    joined = "".join(norm_texts)
    if any(kw in joined for kw in NETWORK_MODAL_KEYWORDS):
        return False
    if not any(any(kw in text for kw in EXIT_DIALOG_KEYWORDS) for text in norm_texts):
        return False
    for kw in EXIT_CANCEL_KEYWORDS:
        hit = find_action_button(hits, kw)
        if hit is not None:
            runtime.click_box(hit.box, post_delay=0.5)
            return True
    runtime.press_key("menu", post_delay=0.5)
    return True


def _dismiss_blocking_modal(runtime: OpenMeteorsRuntime, frame: Frame | None) -> None:
    if frame is None:
        return
    hits = runtime.ocr(roi=BLOCKING_CONFIRM_ROI, frame=frame, anchor="panel")
    for kw in BLOCKING_CONFIRM_KEYWORDS:
        hit = find_action_button(hits, kw)
        if hit is not None:
            runtime.click_box(hit.box, post_delay=0.45)
            return


def _scroll_bag_grid(
    runtime: OpenMeteorsRuntime,
    *,
    down: bool,
    prefer_swipe: bool = False,
) -> bool:
    viewport = _viewport_of(runtime)
    sx, sy = _bag_scroll_point(viewport)
    dy = -120 if down else 120
    if not prefer_swipe:
        if runtime.scroll(sx, sy, dy=dy, steps=5, post_delay=0.45):
            return True
    y1, y2 = (BAG_SWIPE_START_Y, BAG_SWIPE_END_Y) if down else (BAG_SWIPE_END_Y, BAG_SWIPE_START_Y)
    return bool(runtime.swipe(sx, y1, sx, y2, duration_ms=220, end_hold_ms=260, post_delay=0.45))


def _scroll_bag_to_top(runtime: OpenMeteorsRuntime) -> None:
    """Scroll up modestly so meteors above the current viewport are not missed."""
    for _ in range(MAX_SCROLL_TOP_STEPS):
        if runtime.stopped:
            return
        before = runtime.capture()
        if before is None:
            return
        _scroll_bag_grid(runtime, down=False)
        after = runtime.capture()
        hs = _viewport_of(runtime).horizontal_scale
        if not _grid_changed(before, after, BAG_GRID_ROI, horizontal_scale=hs):
            return


def _ensure_bag_consumables_open(runtime: OpenMeteorsRuntime) -> bool:
    """Open the Backpack and switch to the 消耗品 (first) category tab."""
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if frame is None:
            return False

        if _dismiss_exit_dialog(runtime, frame):
            continue

        if _is_bag_open(runtime, frame):
            if _is_consumables_tab(runtime, frame):
                # Allow initial drawer slide-in animation to finish before scanning.
                if attempt > 0:
                    runtime.sleep(0.35)
                return True
            tab_x, tab_y = _bag_consumables_tab_point(_viewport_of(runtime))
            runtime.click(tab_x, tab_y, post_delay=0.65)
            if _is_consumables_tab(runtime, runtime.capture()):
                return True
            continue

        if _is_phone_open(runtime, frame):
            if runtime._use_background_input():
                click_panel(runtime, *PHONE_CLOSE_X_PT, post_delay=0.6)
            else:
                runtime.press_key("menu", post_delay=0.6)
            continue

        if _is_main_hud(runtime, frame):
            if not runtime._use_background_input():
                runtime.press_key("backpack", post_delay=0.8)
            elif attempt == 0:
                runtime.press_key("backpack", post_delay=0.5)
            elif attempt == 1:
                if runtime.click_text("背包", roi=BAG_HUD_ENTRY_ROI, post_delay=0.8, anchor="hud") is None:
                    runtime.press_key("backpack", post_delay=0.8, allow_brief_focus=True)
            else:
                runtime.press_key("backpack", post_delay=0.8, allow_brief_focus=True)
            # Wait briefly if bag drawer is still sliding in.
            for _ in range(3):
                if runtime.stopped:
                    return False
                check_frame = runtime.capture()
                if _is_bag_open(runtime, check_frame):
                    break
                runtime.sleep(0.25)
            continue

        # Unknown overlay (e.g. lingering postcard or sub-page): close once safely.
        runtime.press_key("menu", post_delay=0.65)
        _dismiss_exit_dialog(runtime, runtime.capture())

    if runtime.stopped:
        return False
    final_frame = runtime.capture()
    if _is_bag_open(runtime, final_frame) and not _is_consumables_tab(runtime, final_frame):
        tab_x, tab_y = _bag_consumables_tab_point(_viewport_of(runtime))
        runtime.click(tab_x, tab_y, post_delay=0.65)
        final_frame = runtime.capture()
    return _is_consumables_tab(runtime, final_frame)


def _close_bag_to_main_hud(runtime: OpenMeteorsRuntime) -> bool:
    """Safely close the Backpack and return to the overworld main HUD."""
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if frame is None:
            return False
        if _is_main_hud(runtime, frame):
            return True
        if _dismiss_exit_dialog(runtime, frame):
            continue
        if _is_bag_open(runtime, frame) and attempt == 0:
            # Only click top-right X when OCR confirms the bag is open; on main HUD
            # the same top-right corner holds the Backpack button.
            cx, cy = _bag_close_x_point(_viewport_of(runtime))
            runtime.click(cx, cy, post_delay=0.65)
            continue
        runtime.press_key("menu", post_delay=0.65)
        after = runtime.capture()
        if _dismiss_exit_dialog(runtime, after):
            # Esc triggered exit dialog => already on main HUD underneath.
            return _is_main_hud(runtime, runtime.capture())
        if _is_main_hud(runtime, after):
            return True
    return _is_main_hud(runtime, runtime.capture())


def _is_skipped(
    pt: tuple[int, int],
    skipped: Sequence[tuple[int, int]],
    *,
    radius_x: int,
    radius_y: int,
) -> bool:
    return any(abs(pt[0] - sx) <= radius_x and abs(pt[1] - sy) <= radius_y for sx, sy in skipped)


def _verify_selected_meteor(
    runtime: OpenMeteorsRuntime,
    allowed: frozenset[MeteorKind],
) -> tuple[MeteorKind | None, Frame | None]:
    """Read the detail bubble title (up to 2 checks) to confirm an allowed meteor."""
    for check in range(2):
        if runtime.stopped:
            return (None, None)
        frame = runtime.capture()
        if frame is None:
            return (None, None)
        hits = runtime.ocr(roi=DETAIL_TITLE_ROI, frame=frame, anchor="auto")
        kind = classify_detail_title(hits)
        if kind is not None:
            return (kind if kind in allowed else None, frame)
        if check == 0:
            runtime.sleep(0.3)
    return (None, runtime.capture())


def _wait_and_claim_postcard(
    runtime: OpenMeteorsRuntime,
    expected_kind: MeteorKind,
) -> Literal["claimed", "blocked_full", "timeout", "stopped"]:
    """Wait for the postcard 「领取」 button to fade in, click it, and return to the backpack."""
    started = task_time.monotonic()
    deadline = started + POSTCARD_WAIT_TIMEOUT_S
    retried_open = False
    clicked_claim = False

    while not runtime.stopped:
        frame = runtime.capture()
        if frame is None:
            return "timeout"

        prompt_hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame, anchor="auto")
        if has_blocking_prompt(prompt_hits):
            _dismiss_blocking_modal(runtime, frame)
            return "blocked_full"

        claim_hits = runtime.ocr(roi=POSTCARD_CLAIM_BTN_ROI, frame=frame, anchor="auto")
        claim_btn = find_action_button(claim_hits, "领取", forbid=("已领取", "无法领取"))
        if claim_btn is not None:
            runtime.click_box(claim_btn.box, post_delay=0.55)
            clicked_claim = True
            break

        elapsed = task_time.monotonic() - started
        if not retried_open and elapsed >= OPEN_RETRY_AFTER_S:
            # Click on 「打开」 may have been swallowed by UI transition; retry once if still confirmed.
            title_hits = runtime.ocr(roi=DETAIL_TITLE_ROI, frame=frame, anchor="auto")
            if classify_detail_title(title_hits) == expected_kind:
                open_hits = runtime.ocr(roi=DETAIL_OPEN_BTN_ROI, frame=frame, anchor="auto")
                open_btn = find_action_button(open_hits, "打开")
                if open_btn is not None:
                    runtime.click_box(open_btn.box, post_delay=0.45)
                    retried_open = True
                    continue

        if task_time.monotonic() >= deadline:
            return "timeout"
        runtime.sleep(0.25)

    if runtime.stopped:
        return "stopped"
    if not clicked_claim:
        return "timeout"

    # Wait for postcard fade-out back to backpack (handling any extra generic reward overlay).
    return_deadline = task_time.monotonic() + RETURN_BAG_TIMEOUT_S
    retried_claim = False
    while not runtime.stopped:
        frame = runtime.capture()
        if frame is None:
            return "claimed"
        if _is_bag_open(runtime, frame):
            return "claimed"
        if not retried_claim:
            claim_hits = runtime.ocr(roi=POSTCARD_CLAIM_BTN_ROI, frame=frame, anchor="auto")
            claim_btn = find_action_button(claim_hits, "领取", forbid=("已领取", "无法领取"))
            if claim_btn is not None:
                runtime.click_box(claim_btn.box, post_delay=0.55)
                retried_claim = True
                continue
        if shows_reward(frame, scales_of(runtime), RuntimeOps(runtime).read):
            runtime.click(*SAFE_EMPTY_POINT, post_delay=0.5)
            continue
        if task_time.monotonic() >= return_deadline:
            return "claimed"
        runtime.sleep(0.25)

    return "stopped"


def run_open_meteors(
    runtime: OpenMeteorsRuntime,
    *,
    meteor_types: MeteorFilter = "all",
    max_open: int = 0,
    flying_template: Frame | None = None,
    drifting_template: Frame | None = None,
) -> OpenMeteorsResult:
    """Execute the full open-meteors workflow on `runtime` and return structured counters."""
    mode = parse_meteor_types(meteor_types)
    limit = parse_max_open(max_open)
    effective_limit = min(limit, HARD_MAX_OPEN) if limit > 0 else HARD_MAX_OPEN
    allowed = _allowed_kinds(mode)

    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH) if flying_template is None else flying_template
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH) if drifting_template is None else drifting_template
    if ("flying" in allowed and fly_tpl is None) or ("drifting" in allowed and dri_tpl is None):
        runtime.log("缺少流星图标模板资源，无法执行【自动打开流星】。")
        return OpenMeteorsResult(succeeded=False, stop_reason="missing_template")

    mode_label = {"all": "全部（飞流星 + 漂流星）", "flying": "仅飞流星", "drifting": "仅漂流星"}[mode]
    limit_label = f"上限 {limit} 个" if limit > 0 else "全部打开"
    runtime.log(f"开始执行【自动打开流星】（类型：{mode_label}，{limit_label}）……")

    if not _ensure_bag_consumables_open(runtime):
        if runtime.stopped:
            return OpenMeteorsResult(succeeded=False, stop_reason="stopped")
        runtime.log("未能打开背包或切换到「消耗品」页签，已安全退出。")
        _close_bag_to_main_hud(runtime)
        return OpenMeteorsResult(succeeded=False, stop_reason="bag_open_failed")

    _scroll_bag_to_top(runtime)

    counts: dict[MeteorKind, int] = {"flying": 0, "drifting": 0}
    skipped_points: list[tuple[int, int]] = []
    scroll_pages = 0
    no_change_scrolls = 0
    consecutive_failures = 0
    stop_reason = "completed"

    while not runtime.stopped:
        total_opened = counts["flying"] + counts["drifting"]
        if total_opened >= effective_limit:
            stop_reason = "max_open_reached" if limit > 0 else "hard_limit_reached"
            break

        frame = runtime.capture()
        if frame is None:
            stop_reason = "capture_failed"
            break

        if not _is_bag_open(runtime, frame):
            if not _ensure_bag_consumables_open(runtime):
                stop_reason = "stopped" if runtime.stopped else "bag_lost"
                break
            frame = runtime.capture()
            if frame is None:
                stop_reason = "capture_failed"
                break

        viewport = _viewport_of(runtime)
        candidates = detect_meteors(
            frame,
            flying_template=fly_tpl,
            drifting_template=dri_tpl,
            meteor_types=mode,
            horizontal_scale=viewport.horizontal_scale,
            vertical_scale=viewport.vertical_scale,
        )

        skip_rx = max(16, round(24 * viewport.horizontal_scale))
        skip_ry = max(16, round(24 * viewport.vertical_scale))
        next_candidate = next(
            (c for c in candidates if not _is_skipped(c.center, skipped_points, radius_x=skip_rx, radius_y=skip_ry)),
            None,
        )

        if next_candidate is None:
            if scroll_pages >= MAX_SCROLL_PAGES:
                stop_reason = "max_scroll_pages"
                break
            prefer_swipe = no_change_scrolls >= 1
            _scroll_bag_grid(runtime, down=True, prefer_swipe=prefer_swipe)
            after_scroll = runtime.capture()
            if _grid_changed(frame, after_scroll, BAG_GRID_ROI, horizontal_scale=viewport.horizontal_scale):
                scroll_pages += 1
                no_change_scrolls = 0
                skipped_points.clear()
            else:
                no_change_scrolls += 1
                if no_change_scrolls >= 2:
                    stop_reason = "completed"
                    break
            continue

        # Stage 2: Click candidate slot and verify item detail bubble via OCR before opening.
        cx, cy = next_candidate.center
        runtime.click(cx, cy, post_delay=0.45)
        confirmed_kind, detail_frame = _verify_selected_meteor(runtime, allowed)
        if runtime.stopped:
            stop_reason = "stopped"
            break
        if confirmed_kind is None or detail_frame is None:
            runtime.log(
                f"跳过未通过 OCR 复核的候选格子 ({cx}, {cy})（预测 {METEOR_NAMES[next_candidate.kind]}，得分 {next_candidate.score:.2f}）。",
                detail=True,
            )
            skipped_points.append((cx, cy))
            continue

        # Stage 3: Locate and click 「打开」 in the detail bubble.
        open_hits = runtime.ocr(roi=DETAIL_OPEN_BTN_ROI, frame=detail_frame, anchor="auto")
        open_btn = find_action_button(open_hits, "打开")
        if open_btn is None:
            runtime.log(f"已确认「{METEOR_NAMES[confirmed_kind]}」但未识别到「打开」按钮，跳过该格子。", detail=True)
            skipped_points.append((cx, cy))
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_OPEN_FAILURES:
                stop_reason = "open_button_missing"
                break
            continue

        runtime.click_box(open_btn.box, post_delay=0.45)
        outcome = _wait_and_claim_postcard(runtime, confirmed_kind)
        if outcome == "stopped":
            stop_reason = "stopped"
            break
        if outcome == "blocked_full":
            stop_reason = "backpack_full"
            break
        if outcome == "claimed":
            counts[confirmed_kind] += 1
            consecutive_failures = 0
            no_change_scrolls = 0
            skipped_points.clear()
            runtime.log(
                f"已打开 {METEOR_NAMES[confirmed_kind]}（累计 {counts['flying'] + counts['drifting']} 个：飞流星 {counts['flying']}，漂流星 {counts['drifting']}）。",
                detail=True,
            )
            continue

        # Timeout waiting for postcard: skip this slot to avoid infinite loops.
        runtime.log(f"点击「打开」后未检测到明信片弹窗，跳过坐标 ({cx}, {cy})。", detail=True)
        skipped_points.append((cx, cy))
        consecutive_failures += 1
        if consecutive_failures >= MAX_CONSECUTIVE_OPEN_FAILURES:
            stop_reason = "postcard_timeout"
            break

    if runtime.stopped:
        stop_reason = "stopped"
    else:
        _close_bag_to_main_hud(runtime)

    total = counts["flying"] + counts["drifting"]
    from obsyc.agent.telemetry import record_task_metrics

    record_task_metrics(
        opened=total,
        flying=counts["flying"],
        drifting=counts["drifting"],
        meteor_types=mode,
        stop_reason=stop_reason,
    )

    succeeded = stop_reason in ("completed", "max_open_reached", "hard_limit_reached", "backpack_full", "max_scroll_pages")

    if stop_reason == "stopped":
        runtime.log(
            f"【自动打开流星】已停止：本次共打开 {total} 个流星（飞流星 {counts['flying']} 个，漂流星 {counts['drifting']} 个）。"
        )
        return OpenMeteorsResult(
            succeeded=False,
            opened_flying=counts["flying"],
            opened_drifting=counts["drifting"],
            stop_reason=stop_reason,
        )

    if not succeeded:
        reason_text = _FAILURE_REASON_LABELS.get(stop_reason, stop_reason)
        runtime.log(
            f"【自动打开流星】执行失败（{reason_text}）：本次已打开 {total} 个流星（飞流星 {counts['flying']} 个，漂流星 {counts['drifting']} 个）。"
        )
    elif stop_reason == "backpack_full":
        runtime.log(
            f"【自动打开流星】检测到背包已满或无法继续打开，已安全停止：本次共打开 {total} 个流星（飞流星 {counts['flying']} 个，漂流星 {counts['drifting']} 个）。"
        )
    elif stop_reason == "max_open_reached":
        runtime.log(
            f"【自动打开流星】已达到单次上限（{limit} 个）：本次共打开 {total} 个流星（飞流星 {counts['flying']} 个，漂流星 {counts['drifting']} 个）。"
        )
    elif total == 0:
        runtime.log("【自动打开流星】完成：背包消耗品中未发现可打开的目标流星。")
    else:
        runtime.log(
            f"【自动打开流星】完成：共打开 {total} 个流星（飞流星 {counts['flying']} 个，漂流星 {counts['drifting']} 个）。"
        )

    return OpenMeteorsResult(
        succeeded=succeeded,
        opened_flying=counts["flying"],
        opened_drifting=counts["drifting"],
        stop_reason=stop_reason,
    )


@agent_action("obsyc.open_meteors")
class OpenMeteorsAction(CustomAction):
    """Open 飞流星 and/or 漂流星 stored in Backpack -> 消耗品."""

    def _run_with_runtime(
        self,
        runtime: OpenMeteorsRuntime,
        *,
        meteor_types: MeteorFilter = "all",
        max_open: int = 0,
    ) -> bool:
        return run_open_meteors(
            runtime,
            meteor_types=meteor_types,
            max_open=max_open,
        ).succeeded

    def run(self, context, argv) -> bool:
        runtime = Runtime(context, allow_background=True)
        params = parse_custom_param(argv.custom_action_param)
        return self._run_with_runtime(
            runtime,
            meteor_types=parse_meteor_types(params.get("meteor_types", "all")),
            max_open=parse_max_open(params.get("max_open", 0)),
        )
