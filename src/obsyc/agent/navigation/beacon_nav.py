"""3D visual-servoing auto-navigation for 《星布谷地》(Petit Planet).

Uses the game's built-in Map -> 寻找友邻 cyan bullseye beacon (`◎`):
- Proportional closed-loop camera steering (`relative_camera`) keeps the beacon centered.
- Auto-toggles sprint (`LShift`) by watching the bottom-right golden sprint glow.
- Auto-jumps (`Space`) whenever the right-side yellow jump prompt `[␣]` pops up or on low ledges.
- Recovers from trees, fences, and raised pier edges/ramps (e.g. 艾莎莎尼's beach pier) via
  environment optical-motion stall detection + ocean-avoidance flank arcs.
- Stops immediately on `[F] <target>` interaction prompt; supports dialogue teleport to 星空街市.
"""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
import time as wall_time
from typing import Literal

import cv2
import numpy as np

from obsyc.agent.daily.catalog import DIALOGUE_SPEAKER_ROI, check_dialogue_speaker, resident_name_candidates
from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.game_view import (
    click_hud,
    click_natural,
    click_panel,
    horizontal_scale_of,
    hud_x,
    scale_bottom_anchored_roi,
    scales_of,
    search_roi,
)
from obsyc.agent.vision import anisotropic_scale
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.jump_vision import has_jump_prompt as _has_jump_prompt
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera
# MAP_* layout constants are defined in map_session; re-exported for existing callers.
from obsyc.agent.navigation.map_session import (
    MAP_CLOSE_PT,
    MAP_HEADER_ROI,
    MAP_PORTRAIT_XS,
    MAP_PORTRAIT_Y,
    MAP_TABS_ROI,
    MAP_TRACK_BTN_FALLBACK,
    MAP_TRACK_BTN_ROI,
    TargetSearchDiagnostic,
    is_map_open as _is_map_open,
    is_map_overlay_frame,
    is_map_visible,
    japanese_tracking_start,
    select_map_target as _select_map_target_shared,
    switch_map_category_tab as _switch_map_category_tab,
)
from obsyc.agent.protocols import RuntimeProtocol
from obsyc.agent.shared.dialogue import shows_dialogue
from obsyc.agent.task_control import task_time


BEACON_SEARCH_ROI = (20, 40, 1240, 610)  # Covers steeply pitched-down/up cameras while excluding outer HUD strips.
BEACON_THRESHOLD = 0.82
BEACON_MIN_PATCH_STD = 32.0  # Real cyan bullseye has std ~70+; suppresses flat blue sky false positives.
BEACON_PITCH_MIN_Y = 175
BEACON_PITCH_MAX_Y = 310
BEACON_PITCH_TARGET_Y = 235
BEACON_BEHIND_Y = 555
BEACON_START_WALK_ERR_X = 95

SPRINT_GLOW_ROI = (1205, 655, 43, 40)
SPRINT_MIN_WALK_S = 1.1
SUPPRESS_SPRINT_AFTER_NEAR_S = 4.5

INTERACT_F_ROI = (830, 340, 50, 180)
INTERACT_F_THRESHOLD = 0.84

DIALOGUE_CHOICE_ROI = (800, 230, 440, 290)
BAZAAR_HUD_ROI = (1040, 0, 220, 105)

VK_W = ord("W")
VK_A = ord("A")
VK_S = ord("S")
VK_D = ord("D")
VK_F = ord("F")
VK_M = ord("M")
VK_SPACE = 32
VK_LSHIFT = 160

_NPC_TEMPLATES: dict[str, str] = {
    "艾莎莎尼": "nav/npc_aisashani.png",
}


def _load_bgr(rel_path: str) -> Frame | None:
    path = RESOURCE / "image" / rel_path
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _circular_mask(h: int, w: int) -> Frame:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) / 2.0 - 0.8
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2).astype(np.uint8) * 255


def _match_template(
    frame: Frame,
    tpl: Frame,
    roi: tuple[int, int, int, int],
    *,
    threshold: float,
    mask: Frame | None = None,
    min_patch_std: float = 0.0,
    scale_x: float = 1.0,
) -> tuple[int, int, float] | None:
    if tpl is None:
        return None
    if abs(float(scale_x) - 1.0) > 0.01:
        # 21:9 归一化帧把世界/UI 横向压缩 scale_x 倍，模板同步各向异性缩放才能命中。
        tpl = anisotropic_scale(tpl, scale_x=float(scale_x))
        if mask is not None:
            mask = cv2.resize(
                mask, (tpl.shape[1], tpl.shape[0]), interpolation=cv2.INTER_NEAREST,
            )
    rx, ry, rw, rh = roi
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    if mask is not None:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    else:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    # Masked TM_CCOEFF_NORMED can produce inf or >1.0 on uniform sky patches.
    res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
    for _ in range(4):
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        if score < threshold:
            return None
        lx, ly = int(max_loc[0]), int(max_loc[1])
        if min_patch_std > 0.0:
            patch = crop[ly : ly + th, lx : lx + tw]
            if float(np.std(patch)) < min_patch_std:
                y0, y1 = max(0, ly - th // 2), min(res.shape[0], ly + th // 2 + 1)
                x0, x1 = max(0, lx - tw // 2), min(res.shape[1], lx + tw // 2 + 1)
                res[y0:y1, x0:x1] = 0.0
                continue
        return (rx + lx + tw // 2, ry + ly + th // 2, score)
    return None


def is_in_bazaar(runtime: Runtime, frame: Frame) -> bool:
    """True when top-right HUD shows `[F5] 街市导览` (inside 星空街市)."""
    return runtime.find_text("街市导览", roi=BAZAAR_HUD_ROI, frame=frame) is not None


def _recover_unreadable_map(runtime: Runtime, frame: Frame) -> bool:
    """已开图或尝试开图后，连续两帧确认底栏才收尾，避免在主界面误按 M。"""
    if runtime.stopped or not is_map_overlay_frame(frame):
        return False
    retry = runtime.capture()
    if runtime.stopped or _is_dialogue_open_for_runtime(runtime, retry):
        return False
    if not (is_map_overlay_frame(retry) or _is_map_open(runtime, retry)):
        return False
    # 识别不稳定时只尝试一次 M，关闭后仍有底栏就不能开始行走。
    runtime.press_key(VK_M, post_delay=0.38)
    if runtime.stopped:
        return False
    after = runtime.capture()
    return after is not None and not is_map_visible(runtime, after, is_map_open_fn=_is_map_open)


def _slot_has_portrait(
    frame: Frame, cx: int, cy: int = MAP_PORTRAIT_Y, *, horizontal_scale: float = 1.0,
) -> bool:
    """Check whether a map bottom-bar slot contains a portrait instead of flat bar background."""
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    # 纵轴不压缩，保持参考 22px；横向槽位仍按 hs 缩放。
    half_y = 22
    half_x = max(8, int(round(22 * scale)))
    bg_x0 = int(round(860 * scale))
    bg_x1 = max(bg_x0 + 1, int(round(1040 * scale)))
    sx = int(round(cx * scale))
    bg = frame[675:705, bg_x0:bg_x1].mean(axis=(0, 1))
    patch = frame[cy - half_y : cy + half_y, sx - half_x : sx + half_x]
    if patch.size == 0:
        return False
    diff = np.linalg.norm(patch.astype(np.float32) - bg, axis=2)
    return float(np.mean(diff > 30.0)) >= 0.25


OpenMapFailureReason = Literal["stopped", "dialogue_open", "map_open_failed"]
MapTrackingFailureReason = Literal[
    "map_open_failed",
    "dialogue_open",
    "stopped",
    "invalid_target",
    "target_not_found",
    "tracking_start_failed",
    "map_close_failed",
]
NavFailureReason = Literal[
    "missing_beacon_template",
    "wrong_dialogue_speaker",
    "tracking_lost",
    "stopped",
    "timeout",
]

_LAST_OPEN_MAP_FAILURE_VAR: ContextVar[OpenMapFailureReason | None] = ContextVar(
    "_LAST_OPEN_MAP_FAILURE_VAR", default=None,
)
_LAST_MAP_TRACKING_FAILURE_VAR: ContextVar[MapTrackingFailureReason | None] = ContextVar(
    "_LAST_MAP_TRACKING_FAILURE_VAR", default=None,
)


def get_last_open_map_failure() -> OpenMapFailureReason | None:
    """返回当前上下文最近一次 `open_map` 失败的结构化原因；成功或尚未调用时为 `None`。"""
    return _LAST_OPEN_MAP_FAILURE_VAR.get()


def get_last_map_tracking_failure() -> MapTrackingFailureReason | None:
    """返回当前上下文最近一次 `start_map_tracking` 失败的结构化原因；成功或尚未调用时为 `None`。"""
    return _LAST_MAP_TRACKING_FAILURE_VAR.get()


def clear_last_map_tracking_failure() -> None:
    """清空当前上下文缓存的 `start_map_tracking` 失败原因，避免跨调用读取陈旧状态。"""
    _LAST_MAP_TRACKING_FAILURE_VAR.set(None)


def open_map(runtime: Runtime) -> bool:
    """Ensure the planet Map overlay is open."""
    _LAST_OPEN_MAP_FAILURE_VAR.set(None)
    for attempt in range(4):
        if runtime.stopped:
            _LAST_OPEN_MAP_FAILURE_VAR.set("stopped")
            return False
        frame = runtime.capture()
        if _is_dialogue_open_for_runtime(runtime, frame):
            _LAST_OPEN_MAP_FAILURE_VAR.set("dialogue_open")
            return False
        if _is_map_open(runtime, frame):
            return True
        if is_map_overlay_frame(frame):
            # 底栏比文字先出现时，再读一帧，避免第二次 M 把刚打开的地图关掉。
            break
        if attempt < 2:
            runtime.press_key(VK_M, post_delay=0.9)
        else:
            runtime.press_key(27, post_delay=0.8)
            if runtime.click_text("地图", roi=(90, 140, 410, 440), post_delay=0.9) is None:
                runtime.press_key(VK_M, post_delay=0.9)
    if runtime.stopped:
        _LAST_OPEN_MAP_FAILURE_VAR.set("stopped")
        return False
    final_frame = runtime.capture()
    if _is_map_open(runtime, final_frame):
        return True
    if runtime.stopped:
        _LAST_OPEN_MAP_FAILURE_VAR.set("stopped")
        return False
    if _is_dialogue_open_for_runtime(runtime, final_frame):
        _LAST_OPEN_MAP_FAILURE_VAR.set("dialogue_open")
        return False
    if attempt > 0:
        _recover_unreadable_map(runtime, final_frame)
    _LAST_OPEN_MAP_FAILURE_VAR.set("map_open_failed")
    return False


def _is_already_tracking_on_hud(runtime: Runtime, frame: Frame, target_name: str) -> bool:
    """True when the 3D HUD left banner already shows `正在寻找<target_name>`."""
    if _is_map_open(runtime, frame) or not target_name:
        return False
    banner_roi = (15, 130, 280, 130)
    if runtime.find_text("正在寻找", roi=banner_roi, frame=frame) is None:
        return False
    keywords: list[str] = [target_name]
    if len(target_name) >= 3:
        keywords.append(target_name[:2])
        keywords.append(target_name[-2:])
    return runtime.find_text(tuple(keywords), roi=banner_roi, frame=frame) is not None


_TRACK_CANCEL_KEYWORDS = ("取消寻找", "取消追踪", "取消", "キャンセル")
_TRACK_START_KEYWORDS = ("寻找友邻", "寻找设施", "寻找房屋", "寻找", "追踪")


def _close_map_safe(runtime: Runtime, *, max_attempts: int = 3) -> bool:
    """安全关闭大地图：优先按 `VK_M`，仅 OCR 确认仍在地图界面时才点关闭按钮防误点右上角背包。"""
    for _ in range(max(1, int(max_attempts))):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if not _is_map_open(runtime, frame):
            return True
        runtime.press_key(VK_M, post_delay=0.45)
        if runtime.stopped:
            return False
        after_m = runtime.capture()
        if not _is_map_open(runtime, after_m):
            return True
        click_hud(runtime, MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.45)
    final_f = runtime.capture()
    return not _is_map_open(runtime, final_f)


_LAST_SELECT_DIAG_VAR: ContextVar[TargetSearchDiagnostic | None] = ContextVar(
    "_LAST_SELECT_DIAG_VAR", default=None,
)


def _select_map_target(
    runtime: Runtime,
    target_name: str,
    *,
    category: str = "友邻",
    aliases: tuple[str, ...] = (),
) -> bool:
    """在已打开的大地图底部列表中选中指定目标或别名（页签校验重试 + 模板快径 + 槽位扫描与翻页）。"""
    hs = horizontal_scale_of(runtime)
    found, diag = _select_map_target_shared(
        runtime,
        target_name,
        category=category,
        aliases=aliases,
        slot_has_portrait_fn=lambda fr, sx: _slot_has_portrait(fr, sx, horizontal_scale=hs),
        load_bgr_fn=_load_bgr,
        match_template_fn=lambda fr, tpl, roi, *, threshold: _match_template(
            fr, tpl, roi, threshold=threshold, scale_x=hs,
        ),
        npc_templates=_NPC_TEMPLATES,
        dedupe_names_fn=_dedupe_target_names,
        prescale_template=False,
    )
    _LAST_SELECT_DIAG_VAR.set(diag)
    return found


def _click_cancel_track_btn(runtime: Runtime, frame: Frame) -> bool:
    """若右侧追踪按钮显示「取消寻找/取消追踪/取消」，点击并返回 True。"""
    hit = runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=frame)
    if hit is None:
        return False
    cx, cy = hit.center
    runtime.click(cx, cy, post_delay=0.55)
    return True


def start_map_tracking(
    runtime: Runtime,
    target_name: str,
    *,
    category: str = "友邻",
    map_already_open: bool = False,
    aliases: tuple[str, ...] = (),
) -> bool:
    """Open Map (or reuse open Map when `map_already_open=True`), select `target_name` (or alias), and start tracking."""
    _LAST_MAP_TRACKING_FAILURE_VAR.set(None)
    if runtime.stopped:
        _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped")
        return False
    names = _dedupe_target_names(target_name, aliases)
    if not names:
        _LAST_MAP_TRACKING_FAILURE_VAR.set("invalid_target")
        return False

    def _ensure_map_open() -> bool:
        _LAST_OPEN_MAP_FAILURE_VAR.set(None)
        if open_map(runtime):
            return True
        open_reason = _LAST_OPEN_MAP_FAILURE_VAR.get()
        if runtime.stopped or open_reason == "stopped":
            _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped")
            return False
        if open_reason == "dialogue_open":
            _LAST_MAP_TRACKING_FAILURE_VAR.set("dialogue_open")
            return False
        _LAST_MAP_TRACKING_FAILURE_VAR.set("map_open_failed")
        runtime.log("未能打开地图界面，无法启动自动寻路。")
        return False

    if map_already_open:
        cur = runtime.capture()
        if not _is_map_open(runtime, cur):
            if any(_is_already_tracking_on_hud(runtime, cur, n) for n in names):
                return True
            if not _ensure_map_open():
                return False
    else:
        initial = runtime.capture()
        if any(_is_already_tracking_on_hud(runtime, initial, n) for n in names):
            return True
        if not _ensure_map_open():
            return False

    _LAST_SELECT_DIAG_VAR.set(None)
    if not _select_map_target(runtime, target_name, category=category, aliases=aliases):
        diag = _LAST_SELECT_DIAG_VAR.get()
        _LAST_SELECT_DIAG_VAR.set(None)
        if runtime.stopped:
            _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped")
            return False
        if diag is not None:
            runtime.log(f"未在地图「{category}」列表中找到「{target_name}」（{diag.format_summary()}）。")
        else:
            runtime.log(f"未在地图「{category}」列表中找到「{target_name}」。")
        _close_map_safe(runtime)
        _LAST_MAP_TRACKING_FAILURE_VAR.set("target_not_found")
        return False
    _LAST_SELECT_DIAG_VAR.set(None)

    # 若目标已处于追踪状态，按钮为「取消寻找」——严禁误点取消！
    btn_frame = runtime.capture()
    jp_tracking = japanese_tracking_start(runtime, btn_frame)
    if jp_tracking is False:
        _close_map_safe(runtime)
        _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped" if runtime.stopped else "tracking_start_failed")
        return False
    if jp_tracking is None and runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=btn_frame) is None:
        if runtime.click_text(_TRACK_START_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.9, frame=btn_frame) is None:
            click_hud(runtime, MAP_TRACK_BTN_FALLBACK[0], MAP_TRACK_BTN_FALLBACK[1], post_delay=0.9)

    # 此时游戏内追踪已处于激活态；若关图失败或抛错，先取消追踪再返回 False，防止青色信标孤儿残留。
    def _cancel_tracking_best_effort() -> None:
        if aliases:
            cancel_map_tracking(
                runtime, target_name=target_name, category=category, map_already_open=True, aliases=aliases,
            )
        else:
            cancel_map_tracking(runtime, target_name=target_name, category=category, map_already_open=True)

    try:
        closed = _close_map_safe(runtime)
    except Exception:
        if not runtime.stopped:
            try:
                _cancel_tracking_best_effort()
            except Exception:
                pass
        _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped" if runtime.stopped else "map_close_failed")
        raise
    if not closed:
        if not runtime.stopped:
            try:
                _cancel_tracking_best_effort()
            except Exception:
                pass
        _LAST_MAP_TRACKING_FAILURE_VAR.set("stopped" if runtime.stopped else "map_close_failed")
        return False
    return True


def cancel_map_tracking(
    runtime: Runtime,
    *,
    target_name: str | None = None,
    category: str = "友邻",
    map_already_open: bool = False,
    aliases: tuple[str, ...] = (),
) -> bool:
    """在大地图中取消当前「寻找友邻/追踪」信标并安全关闭地图，避免青色信标常驻 HUD。"""
    if runtime.stopped:
        return False
    if map_already_open:
        cur = runtime.capture()
        if not _is_map_open(runtime, cur):
            if not open_map(runtime):
                return False
    elif not open_map(runtime):
        return False

    canceled = False
    try:
        frame = runtime.capture()
        if _click_cancel_track_btn(runtime, frame):
            canceled = True
        if not canceled and target_name:
            if _select_map_target(runtime, target_name, category=category, aliases=aliases):
                canceled = _click_cancel_track_btn(runtime, runtime.capture())
        if not canceled:
            # 按名选人 OCR 漏字或点击后未出现取消按钮时，兜底遍历有头像槽位查找带取消按钮的目标。
            hs = horizontal_scale_of(runtime)
            frame = runtime.capture()
            if category:
                tab_res = _switch_map_category_tab(runtime, category, frame=frame, horizontal_scale=hs)
                frame = tab_res.frame if tab_res.frame is not None else runtime.capture()
            for sx in MAP_PORTRAIT_XS:
                if runtime.stopped:
                    break
                if not _slot_has_portrait(frame, sx, horizontal_scale=hs):
                    continue
                click_natural(runtime, sx, MAP_PORTRAIT_Y, post_delay=0.4)
                if _click_cancel_track_btn(runtime, runtime.capture()):
                    canceled = True
                    break
    finally:
        if not runtime.stopped:
            _close_map_safe(runtime)
    return canceled


def _is_sprinting(
    frame: Frame, *, vertical_scale: float = 1.0, horizontal_scale: float = 1.0,
) -> bool:
    """检测右下角奔跑按钮的径向暖金光晕，并对比外围背景环带与内部结构对比度防晴天亮金沙滩透底误判。"""
    if frame.ndim != 3 or frame.size == 0:
        return False
    h, w = frame.shape[:2]
    gx, gy, gw, gh = SPRINT_GLOW_ROI
    _, ry, _, rh = scale_bottom_anchored_roi((0, gy, 0, gh), vertical_scale)
    rx = hud_x(gx, horizontal_scale)
    rw = max(1, hud_x(gx + gw, horizontal_scale) - rx)
    if h < ry + rh or w < rx + rw or rw <= 0 or rh <= 0:
        return False

    # 仅做一次外扩窗口 HSV 转换：外圈环带（12px）用于估计按钮背后的真实环境底色（如晴天亮金沙滩）。
    pad = 12
    ox0, oy0 = max(0, rx - pad), max(0, ry - pad)
    ox1, oy1 = min(w, rx + rw + pad), min(h, ry + rh + pad)
    ext_hsv = cv2.cvtColor(frame[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2HSV)
    ix0, iy0 = rx - ox0, ry - oy0
    ix1, iy1 = ix0 + rw, iy0 + rh

    eh, es, ev = ext_hsv[:, :, 0], ext_hsv[:, :, 1], ext_hsv[:, :, 2]
    # 略收紧 S/V 门槛过滤低饱和浅黄沙滩，同时保留高饱和强金晕支路以兼容亮沙背景下的真光晕。
    gold_all = (eh >= 15) & (eh <= 36) & (es >= 75) & (ev >= 155)
    gold_hi = (eh >= 15) & (eh <= 36) & (es >= 135) & (ev >= 200)

    inner_gold_m = gold_all[iy0:iy1, ix0:ix1]
    inner_gold = float(np.mean(inner_gold_m))
    if inner_gold < 0.08:
        return False

    # 真实奔跑按钮包含光晕环 + 白色小人剪影 + 深色描边/底色；整片均匀亮金直接判为沙滩透底。
    if inner_gold >= 0.92:
        return False
    inner_s = es[iy0:iy1, ix0:ix1]
    inner_v = ev[iy0:iy1, ix0:ix1]
    if float(np.std(inner_v)) < 12.0 and float(np.std(inner_s)) < 18.0:
        return False

    outer_count = int(gold_all.size) - int(inner_gold_m.size)
    if outer_count <= 0:
        return False
    outer_mask = np.ones(gold_all.shape, dtype=bool)
    outer_mask[iy0:iy1, ix0:ix1] = False
    outer_gold_m = gold_all & outer_mask
    outer_gold = float(np.count_nonzero(outer_gold_m)) / float(outer_count)
    inner_hi_m = gold_hi[iy0:iy1, ix0:ix1]
    inner_hi = float(np.mean(inner_hi_m))
    outer_hi = float(np.count_nonzero(gold_hi & outer_mask)) / float(outer_count)
    hi_boost = inner_hi >= 0.08 and (inner_hi - outer_hi) >= 0.08

    # 外围存在大片暖金沙滩（含斜向海沙交界）时，要求按钮内金光在饱和度/亮度上显著强于外围沙滩，防半透明透底误报。
    if outer_gold >= 0.20:
        if hi_boost:
            return True
        if (inner_gold - outer_gold) < 0.08:
            return False
        in_s_med = float(np.median(inner_s[inner_gold_m]))
        out_s_med = float(np.median(es[outer_gold_m]))
        in_v_med = float(np.median(inner_v[inner_gold_m]))
        out_v_med = float(np.median(ev[outer_gold_m]))
        return (in_s_med - out_s_med) >= 18.0 or (in_v_med - out_v_med) >= 16.0

    return (inner_gold - outer_gold) >= 0.08 or hi_boost


SPRINT_BUTTON_ROI = (1202, 640, 44, 55)
SPRINT_BUTTON_CX = 1223


def sprint_button_state(
    frame: Frame, *, vertical_scale: float = 1.0, horizontal_scale: float = 1.0,
) -> bool | None:
    """确认跑步图标存在后判定金色光晕。图标缺失或被遮挡时返回 None。"""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return None

    x, y, w, h = SPRINT_BUTTON_ROI
    _, ry, _, rh = scale_bottom_anchored_roi((0, y, 0, h), vertical_scale)
    rx = hud_x(x, horizontal_scale)
    # Widen by one pixel on each side: the icon is right-anchored, so a squeezed icon can
    # straddle the reference right edge.
    rx0 = max(0, rx - 1)
    rx1 = min(frame.shape[1], max(rx0 + 1, hud_x(x + w, horizontal_scale) + 1))
    ry0 = max(0, ry)
    ry1 = min(frame.shape[0], ry0 + max(1, rh))
    if frame.shape[0] < ry1 or frame.shape[1] < rx1:
        return None

    hsv = cv2.cvtColor(frame[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    cream = (value >= 185) & (saturation <= 75) & (
        (saturation <= 26) | ((hue >= 14) & (hue <= 42))
    )
    _, _, stats, centers = cv2.connectedComponentsWithStats(cream.astype(np.uint8))
    squeeze = min(1.0, max(0.4, float(horizontal_scale)))
    expected_x = hud_x(SPRINT_BUTTON_CX, horizontal_scale)
    expected_y = 720 - 51 * vertical_scale
    for (_, _, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (
            23 * squeeze <= width <= 39 * squeeze
            and 27 * vertical_scale <= height <= 46 * vertical_scale
            and 0.28 * width * height <= area <= 0.65 * width * height
            and abs(rx0 + cx - expected_x) <= 9
            and abs(ry0 + cy - expected_y) <= 7
        ):
            return _is_sprinting(
                frame, vertical_scale=vertical_scale, horizontal_scale=horizontal_scale
            )
    return None


def _ocean_mask(bgr: Frame) -> MaskBool:
    """Detect saturated ocean water while rejecting night grass and dark plaza tiles."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (
        (hsv[:, :, 0] >= 94)
        & (hsv[:, :, 0] <= 114)
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 95)
    )


def _shoreline_water_metrics(frame: Frame) -> tuple[float, float, float]:
    """Return `(left_ratio, right_ratio, total_ratio)` of shoreline ocean in the lower screen (`y=440..700`).

    Sampling strictly below the horizon (`y >= 440`) eliminates night/day blue sky pollution and
    cleanly distinguishes left-corner water (`L >> R`), right-corner water (`R >> L`), and dry sand (`total ~ 0.003`).
    """
    ocean = _ocean_mask(frame[440:700, :])
    left_w = float(np.mean(ocean[:, 20:540]))
    right_w = float(np.mean(ocean[:, 740:1260]))
    total_w = float(np.mean(ocean[:, 20:1260]))
    return (left_w, right_w, total_w)


def _water_side_bias(frame: Frame) -> int:
    """Return +1 to flank right (water on left), -1 to flank left (water on right), or 0 if ambiguous/inland."""
    left_w, right_w, total_w = _shoreline_water_metrics(frame)
    if total_w >= 0.10:
        if left_w - right_w >= 0.04:
            return 1
        if right_w - left_w >= 0.04:
            return -1
    if left_w - right_w >= 0.06:
        return 1
    if right_w - left_w >= 0.06:
        return -1
    # Dry-beach fallback: inspect mid-lower ocean band (ignore frames dominated by blue sky on both sides).
    ocean_mid = _ocean_mask(frame[280:460, :])
    ml = float(np.mean(ocean_mid[:, 40:540]))
    mr = float(np.mean(ocean_mid[:, 740:1240]))
    if ml < 0.45 and mr < 0.45:
        if ml - mr >= 0.07:
            return 1
        if mr - ml >= 0.07:
            return -1
    return 0


def _scene_motion(prev: Frame | None, curr: Frame) -> float:
    """Measure static-world scrolling speed beside the character while ignoring ocean wave shimmer."""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    # Sample mid+lower left/right scenery (pier deck, crates, trees, ground) outside the center player sprite.
    strips = (
        (prev[240:620, 60:450], curr[240:620, 60:450]),
        (prev[240:620, 830:1220], curr[240:620, 830:1220]),
    )
    scores: list[float] = []
    for p_crop, c_crop in strips:
        diff = cv2.absdiff(p_crop, c_crop).mean(axis=2)
        non_ocean = ~_ocean_mask(c_crop)
        if int(np.count_nonzero(non_ocean)) >= 3000:
            scores.append(float(np.mean(diff[non_ocean])))
        else:
            scores.append(float(np.mean(diff)))
    return float(sum(scores) / len(scores)) if scores else 99.0


def _sky_band_ratios(frame: Frame) -> tuple[float, float]:
    """Return `(sky_top, sky_mid)` ratios across `y=60..200` and `y=200..380` (day & night sky)."""
    hsv = cv2.cvtColor(frame[60:380, 120:1160], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    return (float(np.mean(sky[:140, :])), float(np.mean(sky[140:, :])))


def _compute_pitch_dy(frame: Frame, by: int, err_x: float, pitch_sign: int) -> int:
    """Closed-loop vertical pitch adjustment anchored to BOTH the beacon and sky horizon.

    Prevents tilting upward into the sky when standing directly below an elevated NPC
    (e.g. 1m under 艾莎莎尼 at the foot of the pier) where `by` stays high even at level pitch.
    Standard non-inverted third-person PC camera (`pitch_sign = +1`):
    - `dy < 0` (mouse up) tilts camera UP toward horizon -> beacon moves DOWN (`by` increases).
    - `dy > 0` (mouse down) tilts camera DOWN toward ground -> beacon moves UP (`by` decreases).
    """
    sky_top, sky_mid = _sky_band_ratios(frame)
    # 1. Hard sky-gazing guard: if sky fills the middle band, always pitch back DOWN to see ground/pier/water.
    if sky_mid >= 0.48:
        step = int(max(32, min(85, (sky_mid - 0.30) * 140.0)))
        return step * pitch_sign
    # 2. Only pitch UP if the camera is genuinely pitched down toward the floor (very little sky in top band).
    if by < BEACON_PITCH_MIN_Y and sky_top < 0.28 and sky_mid < 0.15:
        step = int(max(18, min(85, (BEACON_PITCH_TARGET_Y - by) * 0.42)))
        return -step * pitch_sign
    # 3. Pitch DOWN if beacon is low ahead while plenty of sky is visible above.
    if BEACON_PITCH_MAX_Y < by <= BEACON_BEHIND_Y and abs(err_x) <= 210 and sky_top >= 0.35:
        step = int(max(18, min(85, (by - BEACON_PITCH_TARGET_Y) * 0.40)))
        return step * pitch_sign
    return 0


def _is_dialogue_open_for_runtime(runtime: object, frame: Frame) -> bool:
    return shows_dialogue(frame, scales_of(runtime))


def _dedupe_target_names(target_name: str, aliases: tuple[str, ...] = ()) -> tuple[str, ...]:
    ordered: list[str] = []
    for raw in (target_name, *aliases):
        name = str(raw or "").strip()
        for candidate in resident_name_candidates(name):
            if candidate not in ordered:
                ordered.append(candidate)
    return tuple(ordered)


class BeaconNavigator:
    """Closed-loop 3D visual-servoing navigator tracking 《星布谷地》's cyan bullseye beacon."""

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self._beacon_tpl = _load_bgr("nav/beacon_bullseye.png")
        self._beacon_mask = (
            _circular_mask(*self._beacon_tpl.shape[:2]) if self._beacon_tpl is not None else None
        )
        self._f_tpl = _load_bgr("exploration/interact_f.png")
        self.last_failure_reason: NavFailureReason | None = None

    def detect_beacon(self, frame: Frame) -> tuple[int, int, float] | None:
        if self._beacon_tpl is None:
            return None
        hs = horizontal_scale_of(self.runtime)
        return _match_template(
            frame,
            self._beacon_tpl,
            search_roi(self.runtime, BEACON_SEARCH_ROI),
            threshold=BEACON_THRESHOLD,
            mask=self._beacon_mask,
            min_patch_std=BEACON_MIN_PATCH_STD,
            scale_x=hs,
        )

    def detect_target_interact(self, frame: Frame, target_name: str, *, exact: bool = False) -> bool:
        """True when `[F] <target_name>` interaction capsule is visible."""
        if self._f_tpl is None:
            return False
        hs = horizontal_scale_of(self.runtime)
        f_hit = _match_template(
            frame, self._f_tpl, search_roi(self.runtime, INTERACT_F_ROI),
            threshold=INTERACT_F_THRESHOLD, scale_x=hs,
        )
        if f_hit is None:
            return False
        fx, fy, _ = f_hit
        # 胶囊紧贴 [F] 图标右侧，宽度与偏移随横向压缩比同步缩放。
        pill_roi = (
            max(0, int(fx) + int(round(7 * hs))),
            max(0, int(fy) - 24),
            max(40, int(round(250 * hs))),
            48,
        )
        if not target_name:
            return True
        # Match full name or 2-char slice for mild OCR noise tolerance (e.g. 艾莎莎尼 -> 莎莎尼).
        keywords: list[str] = list(resident_name_candidates(target_name))
        if exact:
            return self.runtime.find_text(
                tuple(keywords), roi=pill_roi, frame=frame, anchor="world", exact=True,
            ) is not None
        if len(target_name) >= 3:
            keywords.append(target_name[:2])
            keywords.append(target_name[-2:])
        try:
            hit = self.runtime.find_text(
                tuple(keywords), roi=pill_roi, frame=frame, anchor="world",
            )
        except TypeError:
            hit = self.runtime.find_text(tuple(keywords), roi=pill_roi, frame=frame)
        return hit is not None

    def _matches_target(self, frame: Frame, names: tuple[str, ...]) -> bool:
        if not names:
            return self.detect_target_interact(frame, "")
        return any(self.detect_target_interact(frame, name) for name in names)

    def _is_dialogue_speaker_compatible(self, frame: Frame, names: tuple[str, ...]) -> bool:
        """已开对话时校验名牌：仅明确识别出非目标友邻时返回 False，避免盲目判为到达目标。"""
        status, speaker = check_dialogue_speaker(self.runtime, frame, names)
        if status == "other":
            log_fn = getattr(self.runtime, "log", None)
            if callable(log_fn):
                log_fn(f"寻路中止：当前已打开非目标友邻「{speaker}」的对话（目标「{names[0]}」）。")
            return False
        return True

    def _tap_key(self, adapter: ForegroundInput, vk: int, hold_s: float = 0.05) -> None:
        if self.runtime.stopped or not adapter.foreground():
            return
        raised = False
        try:
            self.runtime.controller.post_key_down(vk).wait()
            wall_time.sleep(hold_s)
        except BaseException:
            raised = True
            raise
        finally:
            try:
                self.runtime.controller.post_key_up(vk).wait()
            except Exception:
                if not raised:
                    raise

    def _flank_unstick(
        self,
        adapter: ForegroundInput,
        direction: int,
        back_s: float,
        side_s: float,
        target_name: str,
        *,
        pitch_nudge_dy: int = 0,
        clear_shoreline_water: bool = False,
        max_back_s: float = 0.0,
        allow_post_back_reorient: bool = True,
        aliases: tuple[str, ...] = (),
    ) -> tuple[bool, int]:
        """Back cleanly inland (`S`), then run strictly 90-deg perpendicular (`D`/`A`, no `W`).

        Re-checks ocean side from the unobstructed dry-beach view *after* backing up `S`,
        so both left-corner (flank right `D`) and right-corner (flank left `A`) traps pick
        the true ramp direction accurately.
        Returns `(arrived, actual_direction)`.
        """
        names = _dedupe_target_names(target_name, aliases)
        back_b = Binding("key", VK_S)
        hard_back_limit = max(back_s, max_back_s) if clear_shoreline_water else back_s
        actual_dir = 1 if direction >= 0 else -1

        adapter.release()
        try:
            # 1. Back straight out onto dry open ground (long enough to clear the entire 5m pier bridge wall).
            adapter._down(back_b)
            back_start = wall_time.monotonic()
            dry_since: float | None = None
            while True:
                if self.runtime.stopped:
                    return (False, actual_dir)
                elapsed = wall_time.monotonic() - back_start
                if elapsed >= hard_back_limit:
                    break
                frame = self.runtime.capture()
                if _is_dialogue_open_for_runtime(self.runtime, frame):
                    return (self._is_dialogue_speaker_compatible(frame, names), actual_dir)
                if self._matches_target(frame, names):
                    return (True, actual_dir)
                if clear_shoreline_water:
                    _, _, water_tot = _shoreline_water_metrics(frame)
                    if water_tot < 0.05:
                        if dry_since is None:
                            dry_since = wall_time.monotonic()
                        elif elapsed >= back_s and wall_time.monotonic() - dry_since >= 0.70:
                            break
                    else:
                        dry_since = None
                elif elapsed >= back_s:
                    break
                wall_time.sleep(0.10)
            adapter._up(back_b)

            if pitch_nudge_dy != 0:
                relative_camera(self.runtime.controller, 0, pitch_nudge_dy)
                wall_time.sleep(0.06)

            # Re-evaluate ocean side from the clear dry-beach vantage point after backing away from the pier wall.
            if allow_post_back_reorient:
                post_frame = self.runtime.capture()
                if _is_dialogue_open_for_runtime(self.runtime, post_frame):
                    return (self._is_dialogue_speaker_compatible(post_frame, names), actual_dir)
                if self._matches_target(post_frame, names):
                    return (True, actual_dir)
                post_bias = _water_side_bias(post_frame)
                if post_bias != 0:
                    actual_dir = post_bias

            # 2. Pure 90-deg lateral run (`D` for +1 right, `A` for -1 left; ZERO `W`) across dry sand.
            side_b = Binding("key", VK_D if actual_dir >= 0 else VK_A)
            adapter._down(side_b)
            side_start = wall_time.monotonic()
            prev_side_frame = self.runtime.capture()
            prev_side_at = side_start
            side_stall_ticks = 0
            while wall_time.monotonic() - side_start < side_s:
                if self.runtime.stopped:
                    return (False, actual_dir)
                frame = self.runtime.capture()
                if _is_dialogue_open_for_runtime(self.runtime, frame):
                    return (self._is_dialogue_speaker_compatible(frame, names), actual_dir)
                if self._matches_target(frame, names):
                    return (True, actual_dir)
                if _has_jump_prompt(
                    frame,
                    vertical_scale=getattr(self.runtime, "capture_vertical_scale", 1.0),
                    horizontal_scale=getattr(self.runtime, "capture_horizontal_scale", 1.0),
                ):
                    self._tap_key(adapter, VK_SPACE)
                now = wall_time.monotonic()
                if now - prev_side_at >= 0.30:
                    if _scene_motion(prev_side_frame, frame) < 1.8:
                        side_stall_ticks += 1
                        if side_stall_ticks >= 3:
                            break
                    else:
                        side_stall_ticks = 0
                    prev_side_frame = frame
                    prev_side_at = now
                wall_time.sleep(0.10)
            adapter._up(side_b)

            # 3. Gently turn camera back toward the target so the main loop lines up straight up the ramp.
            relative_camera(self.runtime.controller, -190 if actual_dir >= 0 else 190, 0)
            wall_time.sleep(0.08)
        finally:
            adapter.release()
        return (False, actual_dir)

    def navigate_to(
        self,
        target_name: str,
        *,
        timeout_s: float = 65.0,
        aliases: tuple[str, ...] = (),
        arrival_check_fn: Callable[[Frame], bool] | None = None,
    ) -> bool:
        """Steer and sprint toward the active cyan tracking beacon until `[F] <target_name>` appears.

        The per-frame `relative_camera()` corrections below pass `humanize=False`: this is
        the proportional closed loop described in the module docstring, which already runs
        at frame rate and would overshoot/slow down if humanized sub-stepping were stacked
        on top of its own corrections.
        """
        self.last_failure_reason = None
        if self._beacon_tpl is None:
            self.last_failure_reason = "missing_beacon_template"
            self.runtime.log("缺少寻路信标模板（nav/beacon_bullseye.png），无法执行自动寻路。")
            return False

        names = _dedupe_target_names(target_name, aliases)

        def _matches_target(img: Frame) -> bool:
            return self._matches_target(img, names)

        def _finish_open_dialogue(img: Frame) -> bool:
            if self._is_dialogue_speaker_compatible(img, names):
                return True
            self.last_failure_reason = "wrong_dialogue_speaker"
            return False

        self.runtime._foreground_guard(require_foreground=True)
        adapter = self.runtime._foreground_input()
        fwd_b = Binding("key", VK_W)

        deadline = task_time.monotonic() + max(15.0, float(timeout_s))
        nav_started_at = wall_time.monotonic()
        last_arrival_chk_at = 0.0
        last_err_x: float = 0.0
        pitch_sign: int = 1
        pending_pitch: tuple[int, int] | None = None  # (dy_sent, prev_by)
        wrong_pitch_streak = 0
        last_sprint_toggle = 0.0
        last_jump_at = 0.0
        last_unstick_at = 0.0
        prev_motion_frame: Frame | None = None
        prev_motion_at = 0.0
        free_motion_since: float | None = None
        stall_ticks = 0
        flank_attempts = 0
        last_flank_dir = 0
        same_dir_fails = 0
        lost_sweeps = 0
        behind_ticks = 0
        walking_forward = False
        walk_started_at = 0.0
        suppress_sprint_until = 0.0
        last_sprint_cancel_at = -1e9
        last_beacon_at = 0.0
        nudged_after_loss = False

        try:
            while not self.runtime.stopped and task_time.monotonic() < deadline:
                self.runtime._foreground_guard(require_foreground=True)
                frame = self.runtime.capture()

                # 对话已打开时先松键；仅当名牌兼容目标友邻（或无法读出名牌）时才判为到达。
                if _is_dialogue_open_for_runtime(self.runtime, frame):
                    adapter.release()
                    return _finish_open_dialogue(frame)

                # 1. 到达检测：`[F] <target_name>`（含别名）；移动中命中先松键停稳复检，防止冲过交互区。
                if _matches_target(frame):
                    if walking_forward:
                        adapter.release()
                        walking_forward = False
                        prev_motion_frame = None
                        free_motion_since = None
                        wall_time.sleep(0.16)
                        settled = self.runtime.capture()
                        if _is_dialogue_open_for_runtime(self.runtime, settled):
                            return _finish_open_dialogue(settled)
                        if _matches_target(settled):
                            return True
                        # 刹车惯性带离交互区：短时禁止冲刺，保留 last_sprint_cancel_at 防止连续过冲绕过节流。
                        suppress_sprint_until = wall_time.monotonic() + SUPPRESS_SPRINT_AFTER_NEAR_S
                        continue
                    adapter.release()
                    return True

                # 2. 可选提前到达回调（如内陆返海看到下视野近岸海面）与跳跃提示检测。
                now = wall_time.monotonic()
                if (
                    arrival_check_fn is not None
                    and (now - nav_started_at) >= 3.0
                    and (now - last_arrival_chk_at) >= 0.8
                ):
                    last_arrival_chk_at = now
                    if arrival_check_fn(frame):
                        adapter.release()
                        return True
                if now - last_jump_at >= 0.55 and _has_jump_prompt(
                    frame,
                    vertical_scale=getattr(self.runtime, "capture_vertical_scale", 1.0),
                    horizontal_scale=getattr(self.runtime, "capture_horizontal_scale", 1.0),
                ):
                    self._tap_key(adapter, VK_SPACE)
                    last_jump_at = now

                # 3. Locate cyan bullseye beacon.
                beacon = self.detect_beacon(frame)
                if beacon is None:
                    if walking_forward:
                        adapter._up(fwd_b)
                        walking_forward = False
                    # 极近距信标刚淡出且朝向大致居中、前方无近岸水体时，轻步前挪转正角色并补齐最后约 0.8m。
                    if (
                        not nudged_after_loss
                        and last_beacon_at > 0.0
                        and (now - last_beacon_at) <= 2.0
                        and abs(last_err_x) <= 140.0
                        and _shoreline_water_metrics(frame)[2] < 0.08
                    ):
                        nudged_after_loss = True
                        suppress_sprint_until = now + SUPPRESS_SPRINT_AFTER_NEAR_S
                        last_sprint_cancel_at = -1e9
                        if _is_sprinting(
                            frame,
                            vertical_scale=getattr(self.runtime, "capture_vertical_scale", 1.0),
                            horizontal_scale=getattr(self.runtime, "capture_horizontal_scale", 1.0),
                        ):
                            self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                            last_sprint_toggle = now
                            last_sprint_cancel_at = now
                        adapter._down(fwd_b)
                        try:
                            for _ in range(2):
                                if self.runtime.stopped:
                                    break
                                wall_time.sleep(0.12)
                                probe = self.runtime.capture()
                                if _is_dialogue_open_for_runtime(self.runtime, probe) or _matches_target(probe):
                                    break
                        finally:
                            adapter._up(fwd_b)
                        wall_time.sleep(0.14)
                        settled = self.runtime.capture()
                        if _is_dialogue_open_for_runtime(self.runtime, settled):
                            adapter.release()
                            return _finish_open_dialogue(settled)
                        if _matches_target(settled):
                            adapter.release()
                            return True
                        prev_motion_frame = None
                        free_motion_since = None
                        pending_pitch = None
                        continue
                    lost_sweeps += 1
                    if lost_sweeps > 12:
                        # If tracking banner vanished, maybe we already arrived right next to NPC.
                        if self.runtime.find_text("正在寻找", roi=(15, 130, 260, 120), frame=frame) is None:
                            if _is_dialogue_open_for_runtime(self.runtime, frame):
                                return _finish_open_dialogue(frame)
                            if _matches_target(frame):
                                return True
                            self.last_failure_reason = "tracking_lost"
                            return False
                        lost_sweeps = 0
                    # Combine horizontal sweep with gentle vertical pitch recovery in case camera stared at floor/sky.
                    sweep_dy = 0
                    if lost_sweeps in (1, 2):
                        sweep_dy = -90 * pitch_sign
                    elif lost_sweeps in (4, 5):
                        sweep_dy = 90 * pitch_sign
                    relative_camera(self.runtime.controller, 280, sweep_dy, humanize=False)
                    wall_time.sleep(0.14)
                    prev_motion_frame = None
                    pending_pitch = None
                    continue
                lost_sweeps = 0
                last_beacon_at = now
                nudged_after_loss = False
                bx, by, _ = beacon
                err_x = float(bx - 640)

                # Auto-verify camera Y-axis polarity (handles inverted vertical mouse settings gracefully).
                if pending_pitch is not None:
                    sent_dy, prev_by = pending_pitch
                    pending_pitch = None
                    if abs(err_x) <= 200 and 110 <= prev_by <= 515:
                        delta_by = by - prev_by
                        expected_dir = -1 if (sent_dy * pitch_sign) > 0 else 1
                        if delta_by * expected_dir <= -18:
                            wrong_pitch_streak += 1
                            if wrong_pitch_streak >= 2:
                                pitch_sign = -pitch_sign
                                wrong_pitch_streak = 0
                        elif delta_by * expected_dir >= 10:
                            wrong_pitch_streak = 0

                # 4. 静止起步前先收紧对准（<= BEACON_START_WALK_ERR_X），行进中保持 240 避免中途急停。
                align_limit = 240 if walking_forward else BEACON_START_WALK_ERR_X
                if abs(err_x) > align_limit or by > BEACON_BEHIND_Y:
                    if walking_forward:
                        adapter._up(fwd_b)
                        walking_forward = False
                    if by > BEACON_BEHIND_Y:
                        behind_ticks += 1
                        # Nudge pitch down once in case camera is staring at sky; keep yawing if target is truly behind.
                        dx = 300 if err_x >= 0 else -300
                        dy = 75 * pitch_sign if behind_ticks == 1 else 0
                    else:
                        behind_ticks = 0
                        dx = int(max(-360, min(360, err_x * 0.48)))
                        min_step = 120 if abs(err_x) > 150 else 75
                        if abs(dx) < min_step:
                            dx = min_step if err_x >= 0 else -min_step
                        dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                    relative_camera(self.runtime.controller, dx, dy, humanize=False)
                    last_err_x = err_x
                    prev_motion_frame = None
                    free_motion_since = None
                    wall_time.sleep(0.11)
                    continue
                behind_ticks = 0

                # 5. Proportional fine camera yaw + closed-loop vertical pitch while running forward.
                dx = 0
                if abs(err_x) > 34:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 220) else 0.34
                    cand_dx = int(max(-190, min(190, err_x * gain)))
                    if abs(cand_dx) >= 12:
                        dx = cand_dx
                dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                if dx != 0 or dy != 0:
                    relative_camera(self.runtime.controller, dx, dy, humanize=False)
                    if abs(dy) >= 24 and abs(dx) <= 90 and 115 <= by <= 510:
                        pending_pitch = (dy, by)
                last_err_x = err_x

                # 6. 抑冲窗口内若仍处于冲刺态，先轻点 Shift 解除冲刺再按 W 慢走靠近。
                sprinting = _is_sprinting(
                    frame,
                    vertical_scale=getattr(self.runtime, "capture_vertical_scale", 1.0),
                    horizontal_scale=getattr(self.runtime, "capture_horizontal_scale", 1.0),
                )
                if now < suppress_sprint_until and sprinting and (now - last_sprint_cancel_at) >= 0.45:
                    self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                    last_sprint_toggle = now
                    last_sprint_cancel_at = now
                    sprinting = False

                if not walking_forward:
                    adapter._down(fwd_b)
                    walking_forward = True
                    walk_started_at = now
                    prev_motion_frame = frame
                    prev_motion_at = now
                    free_motion_since = None
                    stall_ticks = 0

                # 7. 起步满 SPRINT_MIN_WALK_S 且不在近距抑冲期才允许 LShift 冲刺，防止短距掠过目标。
                if (
                    not sprinting
                    and (now - walk_started_at) >= SPRINT_MIN_WALK_S
                    and now >= suppress_sprint_until
                    and now - last_sprint_toggle >= 1.8
                    and now - last_unstick_at >= 3.0
                    and flank_attempts == 0
                    and by < 275
                ):
                    self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                    last_sprint_toggle = now

                # 8. Static-world stall detection (no false triggers on open runs; deep inland retreat at pier L-corner).
                if now - prev_motion_at >= 0.30:
                    motion = _scene_motion(prev_motion_frame, frame)
                    prev_motion_frame = frame
                    prev_motion_at = now
                    if motion < 2.2:
                        stall_ticks += 1
                        free_motion_since = None
                    else:
                        stall_ticks = 0
                        if motion > 4.5:
                            if free_motion_since is None:
                                free_motion_since = now
                            elif now - free_motion_since >= 7.0:
                                # Only reset unstick memory after genuine sustained progress (not 2s return into same pier).
                                flank_attempts = 0
                                same_dir_fails = 0
                        else:
                            free_motion_since = None

                    _, _, shore_water = _shoreline_water_metrics(frame)
                    water_bias = _water_side_bias(frame)
                    in_pier_water = shore_water >= 0.10
                    near_pier = in_pier_water or water_bias != 0

                    if stall_ticks == 3 and not near_pier:
                        # Inland quick recovery: try jumping over a small bush/ledge before flanking.
                        self._tap_key(adapter, VK_SPACE)
                        last_jump_at = now
                    elif stall_ticks >= (4 if near_pier else 5):
                        # Persistent blocker:
                        # - Symmetrically supports BOTH left-side (water on left -> D right) and
                        #   right-side (water on right -> A left) pier corners!
                        # - Re-checks ocean side after backing out of the clipped pier corner onto dry sand.
                        # - Guarantees direction flip if the same side fails twice or water bias is ambiguous.
                        flank_attempts += 1
                        force_flip = same_dir_fails >= 2 and last_flank_dir != 0
                        if force_flip:
                            direction = -last_flank_dir
                        elif water_bias != 0:
                            direction = water_bias
                        elif last_flank_dir != 0:
                            direction = -last_flank_dir
                        else:
                            direction = 1

                        speed_scale = (
                            0.65
                            if _is_sprinting(
                                frame,
                                vertical_scale=getattr(self.runtime, "capture_vertical_scale", 1.0),
                                horizontal_scale=getattr(self.runtime, "capture_horizontal_scale", 1.0),
                            )
                            else 1.0
                        )
                        if in_pier_water:
                            back_s = (1.75, 2.25, 2.50, 2.75)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = (2.85, 3.35, 3.60, 3.90)[min(flank_attempts - 1, 3)] * speed_scale
                            side_s = (1.65, 2.35, 1.95, 2.90)[min(flank_attempts - 1, 3)] * speed_scale
                        elif near_pier:
                            back_s = (1.20, 1.70, 2.00, 2.20)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.55, 2.25, 1.90, 2.80)[min(flank_attempts - 1, 3)] * speed_scale
                        else:
                            back_s = (0.70, 1.05, 1.30, 1.15)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.25, 1.85, 1.65, 2.35)[min(flank_attempts - 1, 3)] * speed_scale

                        sky_top, sky_mid = _sky_band_ratios(frame)
                        if sky_mid >= 0.42:
                            pitch_nudge = 85 * pitch_sign
                        elif by < 140 and sky_top < 0.25 and sky_mid < 0.15:
                            pitch_nudge = -45 * pitch_sign
                        else:
                            pitch_nudge = 0
                        walking_forward = False
                        arrived, used_dir = self._flank_unstick(
                            adapter,
                            direction,
                            back_s,
                            side_s,
                            target_name,
                            pitch_nudge_dy=pitch_nudge,
                            clear_shoreline_water=in_pier_water,
                            max_back_s=max_back_s,
                            allow_post_back_reorient=not force_flip,
                            aliases=aliases,
                        )
                        if arrived:
                            # 脱困移动命中后同样等待刹车惯性停稳复检，丢 [F] 则抑冲继续重靠。
                            wall_time.sleep(0.16)
                            settled = self.runtime.capture()
                            if _is_dialogue_open_for_runtime(self.runtime, settled):
                                return _finish_open_dialogue(settled)
                            if _matches_target(settled):
                                return True
                            suppress_sprint_until = wall_time.monotonic() + SUPPRESS_SPRINT_AFTER_NEAR_S
                            last_sprint_cancel_at = -1e9
                            last_unstick_at = wall_time.monotonic()
                            stall_ticks = 0
                            prev_motion_frame = None
                            free_motion_since = None
                            continue
                        if used_dir == last_flank_dir:
                            same_dir_fails += 1
                        else:
                            last_flank_dir = used_dir
                            same_dir_fails = 1
                        last_unstick_at = wall_time.monotonic()
                        stall_ticks = 0
                        prev_motion_frame = None
                        free_motion_since = None
                        continue

                wall_time.sleep(0.10)
        finally:
            adapter.release()
        self.last_failure_reason = "stopped" if self.runtime.stopped else "timeout"
        return False


def travel_to_bazaar(runtime: Runtime, *, timeout_s: float = 70.0) -> bool:
    """Navigate to 艾莎莎尼 via Map beacon tracking, talk to her, and teleport to 星空街市."""
    frame = runtime.capture()
    if is_in_bazaar(runtime, frame):
        runtime.log("当前已在星空街市，无需重复传送。")
        return True

    runtime.log("开始自动寻路前往星空街市（地图追踪 → 艾莎莎尼 → 对话传送）……")
    if not start_map_tracking(runtime, "艾莎莎尼", category="友邻"):
        return False

    nav = BeaconNavigator(runtime)
    if not nav.navigate_to("艾莎莎尼", timeout_s=timeout_s):
        runtime.log("自动寻路未能靠近艾莎莎尼，请检查是否被复杂地形阻挡。")
        return False

    # Interact with 艾莎莎尼 and choose option 1 ("去星空街市，逛街！"), then advance dialogue to depart.
    runtime.press_key(VK_F, post_delay=0.95)
    selected_bazaar = False
    for _ in range(16):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if is_in_bazaar(runtime, frame):
            runtime.log("已到达星空街市。")
            return True

        # Look for the top bazaar teleport option first.
        opt = runtime.find_text(("去星空街市", "星空街市", "逛街"), roi=DIALOGUE_CHOICE_ROI, frame=frame)
        if opt is not None:
            runtime.click_box(opt.box, post_delay=0.95)
            selected_bazaar = True
            continue
        if (
            not selected_bazaar
            and runtime.find_text(("有其他的事", "没什么事", "再见"), roi=DIALOGUE_CHOICE_ROI, frame=frame) is not None
        ):
            # Fallback to the top option capsule center if OCR missed its text.
            click_panel(runtime, 980, 326, post_delay=0.95)
            selected_bazaar = True
            continue

        if _is_dialogue_open_for_runtime(runtime, frame):
            runtime.press_key(VK_F, post_delay=0.7)
            continue

        if selected_bazaar:
            # Waiting for teleport cutscene / loading screen to finish.
            if runtime.wait_for_text("街市导览", roi=BAZAAR_HUD_ROI, timeout=22.0) is not None:
                runtime.log("已成功传送到达星空街市。")
                return True
            break

        # Dialogue didn't open yet: try F once more if prompt is still present.
        if nav.detect_target_interact(frame, "艾莎莎尼"):
            runtime.press_key(VK_F, post_delay=0.9)
        else:
            runtime.sleep(0.5)

    arrived = is_in_bazaar(runtime, runtime.capture())
    if arrived:
        runtime.log("已成功传送到达星空街市。")
    else:
        runtime.log("与艾莎莎尼对话后未检测到到达星空街市，请检查画面状态。")
    return arrived
