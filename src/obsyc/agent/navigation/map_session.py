"""统一的 `M` 星球大地图会话与安全开/关/OCR 复核/追踪原语。

收口原分散在 `beacon_nav.py`、`map_river_nav.py`、`map_player_loc.py`、
`fishing_vision.py` 与各钓鱼 action 中的重复地图操作：
- 默认关图采用 `prefer_vk_m=True`：先按 `VK_M`，仅当 OCR 明确复核仍在地图界面时
  才点击 `MAP_CLOSE_PT=(1222, 40)`，严防误点仅差 5px 的主画面右上角 `E` 背包 `(1227, 39)`。
- 关键判定均提供可选回调参数（如 `is_map_open_fn`），让既有模块的薄包装在不引入
  反向依赖的前提下继续兼容既有单测 `mock.patch` 锚点。
"""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np

from obsyc.agent.daily.catalog import resident_name_candidates
from obsyc.agent.game_view import (
    click_hud, click_natural, horizontal_scale_of, left_scaled_roi, scales_of,
)
from obsyc.agent.vision import anisotropic_scale
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.dialogue import shows_dialogue
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.zh_text import normalize_zh_ocr

from .models import GameWindowClosed

# 基于 1280x720 实机《星布谷地》大地图截图校准的 ROI 常量。
MAP_HEADER_ROI = (900, 12, 260, 72)  # "区域负荷显示"
MAP_TABS_ROI = (50, 500, 440, 88)  # "友邻" | "设施" | "房屋"
MAP_PORTRAITS_ROI = (30, 570, 1240, 125)
MAP_PORTRAIT_Y = 628
MAP_PORTRAIT_XS = (107, 211, 315, 418, 521, 625, 729, 833, 937)
# 覆盖有亲密度栏的友邻（名字被顶至 y≈315..365）与无亲密度栏的功能 NPC（y≈444..482）。
MAP_SELECTED_NAME_ROI = (960, 260, 310, 240)
MAP_TRACK_BTN_ROI = (960, 475, 310, 115)
MAP_TRACK_BTN_FALLBACK = (1135, 527)
# 与主画面右上角 E 背包 (1227, 39) 仅差 5px，未通过 OCR 复核严禁直接点击。
MAP_CLOSE_PT = (1222, 40)
VK_M = ord("M")

MAP_CATEGORY_TAB_ALIASES: dict[str, tuple[str, ...]] = {
    "友邻": ("友邻", "Neighbors", "Hàng Xóm", "Hang Xom", "ご近所さん"),
    "设施": ("设施", "Facilities", "Công Trình", "Công Trinh", "Cong Trinh", "建築・インフラ"),
    "房屋": ("房屋", "Houses", "Nhà Ở", "Nha O", "家"),
}
MAP_CATEGORY_TRACK_LABELS: dict[str, tuple[str, ...]] = {
    "友邻": ("寻找友邻",),
    "设施": ("寻找设施",),
    "房屋": ("寻找房屋",),
}
MAP_PORTRAIT_SWIPE_START_X = 880
MAP_PORTRAIT_SWIPE_END_X = 180
MAP_PORTRAIT_MAX_PAGES = 5
MAP_PORTRAIT_DIFF_ROI = (30, MAP_PORTRAIT_Y - 28, 1240, 56)
MAP_PORTRAIT_SCROLL_MIN_DIFF = 2.5
MAP_TAB_SWITCH_MAX_ATTEMPTS = 3
MAP_TAB_RESWITCH_MAX_RETRIES = 2
MAP_NPC_TEMPLATES: dict[str, str] = {
    "艾莎莎尼": "nav/npc_aisashani.png",
}

_SLOT_NAME_SKIP_KEYWORDS = ("亲密度", "每日", "寻找", "取消", "等级", "探しにいく", "キャンセル")
_NAME_STRIP_CHARS = "[]()【】<>《》·•:：,，.。!！?？-_+/\\|"
_STOP_REASON_LABELS: dict[str, str] = {
    "boundary_unchanged": "列表已到底",
    "no_new_names": "翻页无新项",
    "bar_not_full": "单页未满",
    "tab_not_found": "未识别到页签",
    "swipe_unavailable": "无滑动能力",
    "max_pages": "达翻页上限",
    "stopped": "任务已停止",
    "tab_mismatch": "页签未切换",
}


@dataclass(frozen=True)
class TabSwitchResult:
    """大地图底部分类页签切换与校验结果。"""

    category: str
    clicked: bool
    attempts: int
    portrait_bar_changed: bool
    detected_category: str | None = None
    tab_texts: tuple[str, ...] = ()
    frame: Any = None


@dataclass(frozen=True)
class TargetSearchDiagnostic:
    """大地图目标检索的结构化诊断摘要（区分页签切换失败与头像/名称识别及翻页边界）。"""

    category: str
    target_name: str
    found: bool
    tab_clicked: bool
    tab_attempts: int
    tab_confirmed: bool
    tab_reswitches: int
    detected_category: str | None
    tab_texts: tuple[str, ...]
    template_attempted: bool
    template_matched: bool
    template_rejected: bool
    pages_scanned: int
    slots_scanned: int
    stop_reason: str
    seen_names: tuple[str, ...] = ()

    def format_summary(self) -> str:
        parts: list[str] = []
        if self.category:
            if self.detected_category and self.detected_category != self.category:
                parts.append(f"页签=停留在「{self.detected_category}」")
            elif self.tab_confirmed:
                parts.append("页签=已确认")
            elif self.tab_clicked:
                parts.append("页签=已点击未校验")
            else:
                if self.tab_texts:
                    seen_tabs = "/".join(self.tab_texts[:4])
                    parts.append(f"页签=未识别到「{self.category}」(可见:{seen_tabs})")
                else:
                    parts.append(f"页签=未识别到「{self.category}」")
            if self.tab_reswitches > 0:
                parts.append(f"重切={self.tab_reswitches}次")
        if self.template_attempted:
            if self.template_matched and not self.template_rejected:
                parts.append("模板=已命中")
            elif self.template_rejected:
                parts.append("模板=命中但名牌不符")
            else:
                parts.append("模板=未命中")
        parts.append(f"扫描={self.pages_scanned}页/{self.slots_scanned}槽")
        reason_label = _STOP_REASON_LABELS.get(self.stop_reason, self.stop_reason)
        if reason_label:
            parts.append(f"停止={reason_label}")
        if self.seen_names:
            safe_names: list[str] = []
            for raw in self.seen_names:
                cleaned = _clean_ocr_name(raw)
                if not cleaned:
                    continue
                if cleaned.endswith("的家"):
                    safe_names.append("<房屋>")
                else:
                    safe_names.append(cleaned)
            if safe_names:
                preview = "/".join(safe_names[:6])
                if len(safe_names) > 6:
                    preview = f"{preview}等{len(safe_names)}项"
                parts.append(f"已见={preview}")
        return "，".join(parts)


def is_map_overlay_frame(bgr: Frame) -> bool:
    """判断画面是否为打开的大地图（M）界面，避免把大地图底图或外海误当 3D 场景。

    直接内联自 `river_vision.py:23-60`，消除上游仓库无 `river_vision` 模块的断链懒导入。
    要求底栏主色紧贴游戏大地图纯深灰 UI 条（`BGR≈(59, 64, 65) ± 8` 且 `R >= B`），
    `near_ui` 占比 `>= 0.72`、区域内 V 通道标准差 `<= 3.5`、4 邻域拉普拉斯平滑占比 `>= 0.85`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    y0, y1 = int(fh * 0.91), max(int(fh * 0.91) + 1, int(fh * 0.98))
    # 21:9 下底栏按左/右/居中三种锚点落在不同横向位置，取三者交集（画面中央 37%..63%）即可
    # 稳定采到底栏纯灰条，同时 16:9 下仍完全落在底栏内部。
    x0, x1 = int(fw * 0.37), max(int(fw * 0.37) + 1, int(fw * 0.63))
    bar = bgr[y0:y1, x0:x1]
    if bar.size == 0:
        return False
    hsv_b = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    dark_flat = (hsv_b[:, :, 1] <= 55) & (hsv_b[:, :, 2] >= 25) & (hsv_b[:, :, 2] <= 88)
    if float(np.mean(dark_flat)) < 0.68:
        return False
    bb = bar[:, :, 0].astype(np.int16)
    bg = bar[:, :, 1].astype(np.int16)
    br = bar[:, :, 2].astype(np.int16)
    near_ui = (
        (np.abs(bb - 59) <= 8)
        & (np.abs(bg - 64) <= 8)
        & (np.abs(br - 65) <= 8)
        & (br >= bb)
    )
    if float(np.mean(near_ui)) < 0.72:
        return False
    # 仅在 near_ui 像素内统计方差与平滑度，避免底栏白字/图标拉高整条 stdV。
    if float(np.std(hsv_b[:, :, 2][near_ui])) > 3.5:
        return False
    gray_b = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    # 4 邻域 ksize=1 拉普拉斯可识别 1px 棋盘格纹理（ksize=3 对角核对其失明）。
    lap_b = np.abs(cv2.Laplacian(gray_b, cv2.CV_32F, ksize=1))
    return float(np.mean(lap_b[near_ui] <= 2.5)) >= 0.85


def _default_overlay_fn(frame: Any) -> bool:
    """底栏像素快检默认入口，保留单测 patch 锚点。"""
    return bool(is_map_overlay_frame(frame))


def _is_overlay_safe(frame: Any, overlay_fn: Callable[[Any], bool] | None = None) -> bool:
    """容忍底栏像素检测瞬时异常返回 False，仅透传 `TaskStopped` / `GameWindowClosed`。"""
    if frame is None:
        return False
    fn = _default_overlay_fn if overlay_fn is None else overlay_fn
    try:
        return bool(fn(frame))
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return False


def _is_open_safe(
    runtime: Any,
    frame: Any,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
) -> bool:
    """容忍瞬时 OCR 异常返回 False，确保关图兜底仍按 `VK_M` 且绝不误点 `MAP_CLOSE_PT`。"""
    if frame is None:
        return False
    fn = is_map_open if is_map_open_fn is None else is_map_open_fn
    try:
        return bool(fn(runtime, frame))
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return False


def _default_load_bgr(rel_path: str) -> Frame | None:
    """延迟加载 NPC 头像模板，使直接调用 `start_map_tracking`/`track_target` 也能命中模板快径。"""
    import cv2
    from obsyc.agent.daily.runtime import RESOURCE

    path = RESOURCE / "image" / rel_path
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _default_match_template(
    frame: Frame,
    tpl: Frame | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float,
) -> tuple[int, int, float] | None:
    import cv2

    if tpl is None or frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    rx, ry, rw, rh = roi
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None
    return (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2, float(max_val))


def dedupe_target_names(target_name: str, aliases: tuple[str, ...] = ()) -> tuple[str, ...]:
    """按出现顺序去重目标名与别名，过滤空白字符串。"""
    ordered: list[str] = []
    for raw in (target_name, *aliases):
        name = str(raw or "").strip()
        for candidate in resident_name_candidates(name):
            if candidate not in ordered:
                ordered.append(candidate)
    return tuple(ordered)


_MAP_HEADERS = (
    "区域负荷显示", "区域负荷", "Display Area Load", "エリア負荷表示",
    "Tải Trọng Khu Vực", "Tai Trong Khu Vuc",
    # 当前 OCR 模型在 #1852 的三张截图中均略去了带声调的元音。
    "Ti Trng Khu Vc",
)
# 单字「家」只用于选中已确认的地图页签，不能独自证明地图已打开。
_MAP_TABS = tuple(label for labels in MAP_CATEGORY_TAB_ALIASES.values() for label in labels if len(label) > 1)


def is_map_open(runtime: Any, frame: Frame | None) -> bool:
    """通过顶部标题或底部页签 OCR 明确确认当前画面处于 `M` 大地图界面。"""
    # 守卫 frame is None，避免 Runtime.ocr 在空帧时隐式触发二次 capture() 或假桩抛错。
    if frame is None:
        return False
    if runtime.find_text(_MAP_HEADERS, roi=MAP_HEADER_ROI, frame=frame) is not None:
        return True
    return runtime.find_text(_MAP_TABS, roi=MAP_TABS_ROI, frame=frame) is not None


def is_map_visible(
    runtime: Any,
    frame: Frame | None,
    *,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
    overlay_fn: Callable[[Any], bool] | None = None,
) -> bool:
    """OCR 或底栏像素任一命中即视作地图可见（用于开图动画轮询与关图后复检）。"""
    if _is_open_safe(runtime, frame, is_map_open_fn):
        return True
    return _is_overlay_safe(frame, overlay_fn)


def is_map_blocking(
    runtime: Any,
    frame: Any,
    *,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
    overlay_fn: Callable[[Any], bool] | None = None,
) -> bool:
    """只读守卫：判断 `frame` 是否为阻塞钓鱼交互的全屏 `M` 大地图遮罩。"""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] < 360
        or frame.shape[1] < 640
        or int(frame.max()) <= 0
    ):
        return False
    ov_chk = _default_overlay_fn if overlay_fn is None else overlay_fn
    if not ov_chk(frame):
        return False
    if callable(getattr(runtime, "find_text", None)):
        open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
        return bool(open_chk(runtime, frame))
    return True


def portrait_centers(frame: Frame, horizontal_scale: float = 1.0) -> tuple[int, ...]:
    """Estimate the strip offset from portrait bottoms on the solid footer."""
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (720, 1280):
        return MAP_PORTRAIT_XS
    scale = min(1.0, max(0.4, horizontal_scale))
    bg = np.median(frame[675:695:3, ::5], axis=(0, 1))
    band = np.linalg.norm(frame[643:657] - bg, axis=2)
    mask = (band > 30).sum(axis=0) > 3
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    centers = [round(float(x + end) / (2 * scale)) for x, end in zip(edges[::2], edges[1::2])
               if 20 * scale <= end - x <= 96 * scale]
    # A partially swiped last page may start with a clipped left portrait.
    if len(centers) >= 3:
        return tuple(centers)
    return MAP_PORTRAIT_XS


def portrait_bar_full(occupied, horizontal_scale: float = 1.0) -> bool:
    return any(x in MAP_PORTRAIT_XS[-2:] or x * horizontal_scale >= 1130 for x in occupied)


def slot_has_portrait(
    frame: Frame, cx: int, cy: int = MAP_PORTRAIT_Y, *, horizontal_scale: float = 1.0,
) -> bool:
    """判断地图底栏指定槽位是否包含头像，而非纯色底栏背景（21:9 下底栏左锚定）。"""
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    # 纵轴不压缩，保持参考 22px；横向槽位仍按 hs 缩放。
    half_y = 22
    half_x = max(8, int(round(22 * scale)))
    bg_x0, bg_x1 = int(round(860 * scale)), max(int(round(860 * scale)) + 1, int(round(1040 * scale)))
    sx = int(round(cx * scale))
    bg = frame[675:705, bg_x0:bg_x1].mean(axis=(0, 1))
    patch = frame[cy - half_y : cy + half_y, sx - half_x : sx + half_x]
    if patch.size == 0:
        return False
    diff = np.linalg.norm(patch.astype(np.float32) - bg, axis=2)
    return float(np.mean(diff > 30.0)) >= 0.25


def is_already_tracking_on_hud(
    runtime: Any,
    frame: Frame,
    target_name: str,
    *,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
) -> bool:
    """True when the 3D HUD left banner already shows `正在寻找<target_name>`."""
    open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
    if open_chk(runtime, frame) or not target_name:
        return False
    banner_roi = (15, 130, 280, 130)
    if runtime.find_text("正在寻找", roi=banner_roi, frame=frame) is None:
        return False
    keywords: list[str] = [target_name]
    if len(target_name) >= 3:
        keywords.append(target_name[:2])
        keywords.append(target_name[-2:])
    return runtime.find_text(tuple(keywords), roi=banner_roi, frame=frame) is not None


def _settle_center_roi(runtime: Any, frame: Any, *, checks: int = 5, interval: float = 0.08, mad: float = 1.8) -> Any:
    """固定延时后按中心 640×360 帧差确认落稳（慢机 0.8~1.1s 拉远动画固定延时易截到动画中段）。"""
    prev = frame
    for _ in range(0 if runtime.stopped or not isinstance(frame, np.ndarray) else max(0, int(checks))):
        runtime.sleep(float(interval))
        cur = prev if runtime.stopped else runtime.capture()
        if not isinstance(cur, np.ndarray) or cur.shape[:2] != prev.shape[:2]:
            return prev if not isinstance(cur, np.ndarray) else cur
        ry, rx = max(0, (cur.shape[0] - 360) // 2), max(0, (cur.shape[1] - 640) // 2)
        gap = float(np.mean(np.abs(cur[ry:ry + 360, rx:rx + 640].astype(np.float32) - prev[ry:ry + 360, rx:rx + 640].astype(np.float32))))
        prev = cur
        if gap < float(mad):
            break
    return prev


def open_map(
    runtime: Any,
    *,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
) -> bool:
    """确保星球大地图打开（最多 4 试：前 2 次 `VK_M`，后 2 次 `ESC`+点「地图」兜底）。正在对话时不按键，返回 False。"""
    open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if shows_dialogue(frame, scales_of(runtime)):
            return False
        if open_chk(runtime, frame):
            return True
        if attempt < 2:
            runtime.press_key(VK_M, post_delay=0.9)
        else:
            runtime.press_key(27, post_delay=0.8)
            if runtime.click_text("地图", roi=(90, 140, 410, 440), post_delay=0.9) is None:
                runtime.press_key(VK_M, post_delay=0.9)
    return bool(open_chk(runtime, runtime.capture()))


def close_map_safe(
    runtime: Any,
    *,
    prefer_vk_m: bool = True,
    max_click_retries: int | None = None,
    vk_m_delay: float = 0.38,
    click_delay: float | None = None,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
    overlay_fn: Callable[[Any], bool] | None = None,
) -> bool:
    """安全关闭大地图。

    - `prefer_vk_m=True`（默认）：先按 `VK_M`，仅当 OCR 明确确认仍在地图界面时
      才点击 `MAP_CLOSE_PT=(1222, 40)`，避免像素误判误点主画面 `E` 背包 `(1227, 39)`。
    - `prefer_vk_m=False`：保留 `beacon_nav.start_map_tracking` 与 `map_river_nav._close_map_with_verify`
      原有的「先 OCR 确认再点关闭钮」调用顺序以维持零行为变更。
    """
    open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
    if prefer_vk_m:
        if runtime.stopped:
            return False
        retries = 2 if max_click_retries is None else max_click_retries
        c_delay = 0.32 if click_delay is None else click_delay
        runtime.press_key(VK_M, post_delay=vk_m_delay)
        chk = runtime.capture() if not runtime.stopped else None
        if chk is None:
            return False
        if is_map_visible(runtime, chk, is_map_open_fn=open_chk, overlay_fn=overlay_fn):
            for _ in range(retries):
                if runtime.stopped:
                    return False
                # 仅当 OCR 明确确认仍在地图界面时才点 MAP_CLOSE_PT，防误点右上角 E 背包；
                # OCR 瞬时抛错时同样禁止盲点，直接返回 False。
                try:
                    ocr_still_open = bool(open_chk(runtime, chk))
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    return False
                if not ocr_still_open:
                    return True
                click_hud(runtime, MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=c_delay)
                if runtime.stopped:
                    return False
                chk = runtime.capture()
                if chk is None:
                    return False
                if not is_map_visible(runtime, chk, is_map_open_fn=open_chk, overlay_fn=overlay_fn):
                    return True
            try:
                return not bool(open_chk(runtime, chk))
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception:
                return False
        return True

    retries = 3 if max_click_retries is None else max_click_retries
    c_delay = 0.55 if click_delay is None else click_delay
    for _ in range(retries):
        if runtime.stopped:
            return False
        if not open_chk(runtime, runtime.capture()):
            return True
        click_hud(runtime, MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=c_delay)
    return not bool(open_chk(runtime, runtime.capture()))


def _safe_sleep(runtime: Any, seconds: float) -> None:
    if seconds <= 0 or getattr(runtime, "stopped", False):
        return
    sleep_fn = getattr(runtime, "sleep", None)
    if callable(sleep_fn):
        sleep_fn(float(seconds))


def _safe_log(runtime: Any, text: str, *, detail: bool = False) -> None:
    log_fn = getattr(runtime, "log", None)
    if not callable(log_fn):
        return
    try:
        log_fn(text, detail=detail)
    except TypeError:
        if not detail:
            log_fn(text)


def _ocr_roi_texts(runtime: Any, roi: tuple[int, int, int, int], frame: Any) -> list[str] | None:
    """执行一次 ROI OCR 并返回非空文本列表；若无可用 `ocr` 接口或签名不兼容则返回 `None`。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or frame is None:
        return None
    try:
        hits = ocr_fn(roi=roi, frame=frame)
    except (TaskStopped, GameWindowClosed):
        raise
    except TypeError:
        return None
    if not hits:
        return []
    texts: list[str] = []
    for hit in hits:
        txt = str(getattr(hit, "text", "") or "").strip()
        if txt:
            texts.append(txt)
    return texts


def _roi_mean_abs_diff(before: Any, after: Any, roi: tuple[int, int, int, int]) -> float:
    if (
        not isinstance(before, np.ndarray)
        or not isinstance(after, np.ndarray)
        or before.ndim != 3
        or after.ndim != 3
        or before.shape != after.shape
    ):
        return 0.0
    h, w = before.shape[:2]
    rx, ry, rw, rh = roi
    x0, y0 = max(0, int(rx)), max(0, int(ry))
    x1, y1 = min(w, int(rx + rw)), min(h, int(ry + rh))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(
        np.mean(
            np.abs(
                after[y0:y1, x0:x1].astype(np.float32)
                - before[y0:y1, x0:x1].astype(np.float32)
            )
        )
    )


def _clean_ocr_name(text: str) -> str:
    compact = "".join(str(text or "").split())
    return normalize_zh_ocr(compact).strip(_NAME_STRIP_CHARS)


def _edit_distance_le_one(a: str, b: str) -> bool:
    """判定两字符串编辑距离是否 <= 1（仅用于 4 字及以上目标名容错单字 OCR 噪声）。"""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        return sum(1 for ca, cb in zip(a, b) if ca != cb) <= 1
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _name_matches_target(raw_text: str, names: tuple[str, ...], *, category: str = "") -> bool:
    """校验单条右侧名牌 OCR 文本是否命中目标名（防「XX的家」与英文子串误匹配，仅对中文长名放宽 1 字偏差）。"""
    cleaned = _clean_ocr_name(raw_text)
    if not cleaned:
        return False
    if any(k in cleaned for k in _SLOT_NAME_SKIP_KEYWORDS):
        return False
    if category == "友邻" and cleaned.endswith("的家"):
        return False
    for name in names:
        norm_name = _clean_ocr_name(name)
        if not norm_name:
            continue
        if norm_name.isascii():
            # 英文/ASCII 目标名走大小写不敏感词边界匹配，避免 3 字母子串误命中无关英文单词。
            if re.search(rf"(?<![A-Za-z]){re.escape(norm_name)}(?![A-Za-z])", cleaned, flags=re.IGNORECASE):
                return True
            continue
        if norm_name in cleaned:
            return True
        if (
            len(norm_name) >= 4
            and not norm_name.endswith("的家")
            and not cleaned.endswith("的家")
            and len(cleaned) >= 3
            and abs(len(cleaned) - len(norm_name)) <= 1
        ):
            if norm_name[:3] in cleaned or norm_name[-3:] in cleaned:
                return True
            if _edit_distance_le_one(cleaned, norm_name):
                return True
    return False


def _extract_display_name_from_texts(texts: list[str]) -> str | None:
    for raw in texts:
        cleaned = _clean_ocr_name(raw)
        if cleaned and not any(k in cleaned for k in _SLOT_NAME_SKIP_KEYWORDS):
            return cleaned
    return None


def _read_selected_card(
    runtime: Any,
    frame: Any,
    names: tuple[str, ...],
    *,
    category: str = "",
) -> tuple[bool, str | None, str | None]:
    """读取右侧详情卡片名称区：返回 `(是否命中目标, 卡片名, 由名牌推断的页签类别)`。"""
    texts = _ocr_roi_texts(runtime, MAP_SELECTED_NAME_ROI, frame)
    if texts is not None:
        if not texts:
            return (False, None, None)
        matched = any(_name_matches_target(t, names, category=category) for t in texts)
        disp_name = _extract_display_name_from_texts(texts)
        inferred_cat = "房屋" if any(_clean_ocr_name(t).endswith("的家") for t in texts) else None
        return (matched, disp_name, inferred_cat)

    hit = runtime.find_text(names, roi=MAP_SELECTED_NAME_ROI, frame=frame)
    if hit is not None:
        raw_txt = getattr(hit, "text", None)
        if isinstance(raw_txt, str):
            cleaned = _clean_ocr_name(raw_txt)
            if category == "友邻" and cleaned.endswith("的家"):
                return (False, cleaned, "房屋")
            return (True, cleaned or raw_txt, None)
        return (True, None, None)
    return (False, None, None)


def detect_selected_card_category(
    runtime: Any,
    frame: Any,
    *,
    expected_category: str = "",
    name_texts: list[str] | None = None,
) -> str | None:
    """根据右侧追踪按钮（「寻找友邻/设施/房屋」）或名牌（「XX的家」）推断当前页签类别。"""
    ordered_cats = tuple(
        dict.fromkeys(
            (
                *(c for c in (expected_category,) if c in MAP_CATEGORY_TRACK_LABELS),
                *MAP_CATEGORY_TRACK_LABELS.keys(),
            )
        )
    )
    btn_texts = _ocr_roi_texts(runtime, MAP_TRACK_BTN_ROI, frame)
    if btn_texts is not None:
        norm_btns = [_clean_ocr_name(t) for t in btn_texts]
        for cat in ordered_cats:
            labels = MAP_CATEGORY_TRACK_LABELS[cat]
            if any(label in txt for txt in norm_btns for label in labels):
                return cat
    else:
        for cat in ordered_cats:
            labels = MAP_CATEGORY_TRACK_LABELS[cat]
            if runtime.find_text(labels, roi=MAP_TRACK_BTN_ROI, frame=frame) is not None:
                return cat

    if name_texts:
        if any(_clean_ocr_name(t).endswith("的家") for t in name_texts):
            return "房屋"
    return None


def switch_map_category_tab(
    runtime: Any,
    category: str,
    frame: Any = None,
    *,
    max_attempts: int = MAP_TAB_SWITCH_MAX_ATTEMPTS,
    click_delay: float = 0.45,
    retry_delay: float = 0.30,
    horizontal_scale: float = 1.0,
) -> TabSwitchResult:
    """切换大地图底部分类页签（带 OCR 未命中重试与卡片类别冲突复核）。"""
    if not category:
        cur = runtime.capture() if frame is None else frame
        return TabSwitchResult(
            category="",
            clicked=False,
            attempts=0,
            portrait_bar_changed=False,
            frame=cur,
        )

    scale = min(1.0, max(0.4, float(horizontal_scale)))
    portrait_diff_roi = (
        MAP_PORTRAIT_DIFF_ROI
        if scale >= 0.999
        else left_scaled_roi(MAP_PORTRAIT_DIFF_ROI, scale)
    )
    tab_patterns: str | tuple[str, ...] = MAP_CATEGORY_TAB_ALIASES.get(category, category)
    total_attempts = max(1, int(max_attempts))
    last_tab_texts: tuple[str, ...] = ()
    last_frame = frame

    for attempt in range(1, total_attempts + 1):
        if getattr(runtime, "stopped", False):
            break
        before = frame if (attempt == 1 and frame is not None) else runtime.capture()
        last_frame = before
        hit = runtime.click_text(tab_patterns, roi=MAP_TABS_ROI, post_delay=click_delay, frame=before)
        if hit is None:
            if attempt < total_attempts and not getattr(runtime, "stopped", False):
                _safe_log(
                    runtime,
                    f"大地图页签「{category}」第 {attempt}/{total_attempts} 次未识别到，等待重试。",
                    detail=True,
                )
                _safe_sleep(runtime, retry_delay)
                continue
            ocr_tabs = _ocr_roi_texts(runtime, MAP_TABS_ROI, before)
            if ocr_tabs:
                last_tab_texts = tuple(ocr_tabs)
            return TabSwitchResult(
                category=category,
                clicked=False,
                attempts=attempt,
                portrait_bar_changed=False,
                tab_texts=last_tab_texts,
                frame=before,
            )

        if getattr(runtime, "stopped", False):
            return TabSwitchResult(
                category=category,
                clicked=True,
                attempts=attempt,
                portrait_bar_changed=False,
                frame=before,
            )
        after = runtime.capture()
        last_frame = after
        changed = _roi_mean_abs_diff(before, after, portrait_diff_roi) >= MAP_PORTRAIT_SCROLL_MIN_DIFF
        detected: str | None = None
        if not changed:
            detected = detect_selected_card_category(runtime, after, expected_category=category)
            if detected is not None and detected != category:
                if attempt < total_attempts and not getattr(runtime, "stopped", False):
                    _safe_log(
                        runtime,
                        f"切换地图页签「{category}」第 {attempt}/{total_attempts} 次后仍检测到「{detected}」卡片，重试切换。",
                        detail=True,
                    )
                    _safe_sleep(runtime, retry_delay)
                    continue
                return TabSwitchResult(
                    category=category,
                    clicked=True,
                    attempts=attempt,
                    portrait_bar_changed=False,
                    detected_category=detected,
                    tab_texts=last_tab_texts,
                    frame=after,
                )
        return TabSwitchResult(
            category=category,
            clicked=True,
            attempts=attempt,
            portrait_bar_changed=changed,
            detected_category=detected,
            tab_texts=last_tab_texts,
            frame=after,
        )

    return TabSwitchResult(
        category=category,
        clicked=False,
        attempts=0,
        portrait_bar_changed=False,
        tab_texts=last_tab_texts,
        frame=last_frame,
    )


def _swipe_portrait_bar_next_page(
    runtime: Any,
    before_frame: Any,
    *,
    horizontal_scale: float = 1.0,
) -> tuple[Any | None, bool]:
    """向左滑动底部头像栏以翻页显示后续友邻/设施，并基于头像带像素变化检测末尾边界。"""
    swipe_fn = getattr(runtime, "swipe", None)
    if not callable(swipe_fn) or getattr(runtime, "stopped", False):
        return (None, False)
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    x1 = int(round(MAP_PORTRAIT_SWIPE_START_X * scale))
    x2 = int(round(MAP_PORTRAIT_SWIPE_END_X * scale))
    y = MAP_PORTRAIT_Y
    try:
        res = swipe_fn(x1, y, x2, y, duration_ms=360, end_hold_ms=120, post_delay=0.45)
    except TypeError:
        res = swipe_fn(x1, y, x2, y, duration_ms=360, post_delay=0.45)
    if res is False or getattr(runtime, "stopped", False):
        return (None, False)
    after = runtime.capture()
    portrait_diff_roi = (
        MAP_PORTRAIT_DIFF_ROI
        if scale >= 0.999
        else left_scaled_roi(MAP_PORTRAIT_DIFF_ROI, scale)
    )
    moved = _roi_mean_abs_diff(before_frame, after, portrait_diff_roi) >= MAP_PORTRAIT_SCROLL_MIN_DIFF
    return (after, moved)


def select_map_target(
    runtime: Any,
    target_name: str,
    *,
    category: str = "友邻",
    aliases: tuple[str, ...] = (),
    slot_has_portrait_fn: Callable[[Any, int], bool] | None = None,
    load_bgr_fn: Callable[[str], Frame | None] | None = None,
    match_template_fn: Callable[..., tuple[int, int, float] | None] | None = None,
    portrait_only: bool = False,
    on_portrait: Callable[[Frame, int, str], None] | None = None,
    npc_templates: dict[str, str] | None = None,
    dedupe_names_fn: Callable[[str, tuple[str, ...]], tuple[str, ...]] | None = None,
    prescale_template: bool = True,
    max_pages: int = MAP_PORTRAIT_MAX_PAGES,
) -> tuple[bool, TargetSearchDiagnostic]:
    """在已打开的大地图中切至 `category` 页签并选中 `target_name`（支持页签校验重试与横向翻页）。"""
    deduper = dedupe_target_names if dedupe_names_fn is None else dedupe_names_fn
    names = deduper(target_name, aliases)
    if not names:
        return (
            False,
            TargetSearchDiagnostic(
                category=category,
                target_name=target_name,
                found=False,
                tab_clicked=False,
                tab_attempts=0,
                tab_confirmed=not bool(category),
                tab_reswitches=0,
                detected_category=None,
                tab_texts=(),
                template_attempted=False,
                template_matched=False,
                template_rejected=False,
                pages_scanned=0,
                slots_scanned=0,
                stop_reason="empty_target",
            ),
        )

    hs = horizontal_scale_of(runtime)
    portrait_chk = (
        (lambda fr, x: slot_has_portrait(fr, x, horizontal_scale=hs))
        if slot_has_portrait_fn is None
        else slot_has_portrait_fn
    )
    tpl_map = MAP_NPC_TEMPLATES if npc_templates is None else npc_templates
    tpl_rel = next((tpl_map[n] for n in names if n in tpl_map), None)
    tpl_use: Frame | None = None
    matcher = _default_match_template if match_template_fn is None else match_template_fn
    portrait_roi = MAP_PORTRAITS_ROI
    if tpl_rel:
        loader = _default_load_bgr if load_bgr_fn is None else load_bgr_fn
        tpl = loader(tpl_rel)
        if tpl is not None:
            tpl_use = (
                anisotropic_scale(tpl, scale_x=hs)
                if (prescale_template and hs < 0.999)
                else tpl
            )

    tab_clicked = False
    tab_attempts = 0
    tab_confirmed = not bool(category)
    tab_reswitches = 0
    detected_category: str | None = None
    tab_texts: tuple[str, ...] = ()
    template_attempted = False
    template_matched = False
    template_rejected = False
    pages_scanned = 0
    slots_scanned = 0
    seen_names_ordered: list[str] = []
    seen_names_set: set[str] = set()
    stop_reason = ""

    def _build_diag(*, found: bool) -> TargetSearchDiagnostic:
        return TargetSearchDiagnostic(
            category=category,
            target_name=target_name,
            found=found,
            tab_clicked=tab_clicked,
            tab_attempts=tab_attempts,
            tab_confirmed=tab_confirmed,
            tab_reswitches=tab_reswitches,
            detected_category=detected_category,
            tab_texts=tab_texts,
            template_attempted=template_attempted,
            template_matched=template_matched,
            template_rejected=template_rejected,
            pages_scanned=pages_scanned,
            slots_scanned=slots_scanned,
            stop_reason=stop_reason,
            seen_names=tuple(seen_names_ordered),
        )

    page_limit = max(1, int(max_pages))
    for tab_pass in range(MAP_TAB_RESWITCH_MAX_RETRIES + 1):
        if getattr(runtime, "stopped", False):
            stop_reason = "stopped"
            break

        if tab_pass > 0:
            detected_category = None
            seen_names_ordered.clear()
            seen_names_set.clear()

        tab_bar_changed = False
        if category:
            tab_res = switch_map_category_tab(
                runtime,
                category,
                max_attempts=MAP_TAB_SWITCH_MAX_ATTEMPTS if tab_pass == 0 else 2,
                horizontal_scale=hs,
            )
            tab_clicked = tab_clicked or tab_res.clicked
            tab_attempts += tab_res.attempts
            tab_bar_changed = tab_res.portrait_bar_changed
            if tab_res.tab_texts:
                tab_texts = tab_res.tab_texts
            if tab_res.detected_category == category:
                tab_confirmed = True
                detected_category = category
            elif tab_res.detected_category is not None:
                detected_category = tab_res.detected_category
                stop_reason = "tab_mismatch"
                _safe_log(
                    runtime,
                    f"切页签重试后仍确认停留在「{detected_category}」而非「{category}」，跳过错页签扫描并停止。",
                    detail=True,
                )
                break
            elif tab_bar_changed:
                detected_category = None
            frame = tab_res.frame if tab_res.frame is not None else runtime.capture()
        else:
            frame = runtime.capture()

        page_seen_set: set[str] = set()
        need_tab_reswitch = False
        pass_slots_scanned = 0

        for page_idx in range(page_limit):
            if getattr(runtime, "stopped", False):
                stop_reason = "stopped"
                break
            pages_scanned += 1
            tpl_clicked_on_page = False

            if tpl_use is not None:
                template_attempted = True
                hit = matcher(frame, tpl_use, portrait_roi, threshold=0.80)
                if hit is not None:
                    template_matched = True
                    tpl_clicked_on_page = True
                    # matcher 返回的 hit 已是压缩帧坐标，直接 click，不能再次 click_natural。
                    runtime.click(hit[0], hit[1], post_delay=0.6)
                    if getattr(runtime, "stopped", False):
                        stop_reason = "stopped"
                        break
                    check = runtime.capture()
                    matched, disp_name, name_cat = _read_selected_card(
                        runtime, check, names, category=category,
                    )
                    if matched:
                        if on_portrait:
                            on_portrait(frame, round(hit[0] / hs), target_name)
                        tab_confirmed = True
                        return (True, _build_diag(found=True))
                    template_rejected = True
                    _safe_log(
                        runtime,
                        f"头像模板命中({hit[0]}, {hit[1]}, score={hit[2]:.2f})但右侧名牌未匹配「{target_name}」"
                        f"（识别={disp_name or '空'}），回退槽位扫描。",
                        detail=True,
                    )
                    if category and not tab_confirmed:
                        card_cat = name_cat or detect_selected_card_category(
                            runtime, check, expected_category=category,
                        )
                        if card_cat == category:
                            tab_confirmed = True
                            detected_category = category
                        elif card_cat is not None:
                            detected_category = card_cat
                            need_tab_reswitch = True
                            _safe_log(
                                runtime,
                                f"模板复核检测到当前页签停留在「{card_cat}」而非「{category}」，准备重试切换页签。",
                                detail=True,
                            )
                            break

            scan_frame = runtime.capture() if (tpl_clicked_on_page or frame is None) else frame
            occupied = [sx for sx in portrait_centers(scan_frame, hs) if portrait_chk(scan_frame, sx)]
            page_names: list[str] = []
            last_check: Any = None

            for sx in (() if portrait_only else occupied):
                if getattr(runtime, "stopped", False):
                    stop_reason = "stopped"
                    break
                slots_scanned += 1
                pass_slots_scanned += 1
                click_natural(runtime, sx, MAP_PORTRAIT_Y, post_delay=0.45)
                if getattr(runtime, "stopped", False):
                    stop_reason = "stopped"
                    break
                check = runtime.capture()
                last_check = check
                matched, disp_name, name_cat = _read_selected_card(
                    runtime, check, names, category=category,
                )
                if on_portrait and disp_name and name_cat in (None, category):
                    on_portrait(scan_frame, sx, disp_name)
                if disp_name:
                    page_names.append(disp_name)
                    if disp_name not in seen_names_set:
                        seen_names_set.add(disp_name)
                        seen_names_ordered.append(disp_name)
                if matched:
                    tab_confirmed = True
                    return (True, _build_diag(found=True))
                if category and not tab_confirmed:
                    card_cat = name_cat or detect_selected_card_category(
                        runtime, check, expected_category=category,
                    )
                    if card_cat == category:
                        tab_confirmed = True
                        detected_category = category
                    elif card_cat is not None:
                        detected_category = card_cat
                        need_tab_reswitch = True
                        _safe_log(
                            runtime,
                            f"槽位扫描检测到当前页签停留在「{card_cat}」而非「{category}」，中止本页扫描并重试切换页签。",
                            detail=True,
                        )
                        break

            if getattr(runtime, "stopped", False) or need_tab_reswitch:
                break

            if page_idx > 0 and page_names and all(n in page_seen_set for n in page_names):
                stop_reason = "no_new_names"
                _safe_log(
                    runtime,
                    f"地图「{category or '默认'}」第 {page_idx + 1} 页未出现新名称，停止翻页。",
                    detail=True,
                )
                break
            page_seen_set.update(page_names)

            has_tail_portrait = portrait_bar_full(occupied, hs)
            if not has_tail_portrait:
                stop_reason = (
                    "tab_not_found"
                    if (bool(category) and not tab_clicked and not occupied)
                    else "bar_not_full"
                )
                break
            if page_idx + 1 >= page_limit:
                stop_reason = "max_pages"
                break
            if not callable(getattr(runtime, "swipe", None)):
                stop_reason = "swipe_unavailable"
                break

            _safe_log(
                runtime,
                f"地图「{category or '默认'}」第 {page_idx + 1} 页未找到「{target_name}」，左滑底部头像栏翻页查找。",
                detail=True,
            )
            swipe_baseline = last_check if last_check is not None else scan_frame
            next_frame, moved = _swipe_portrait_bar_next_page(
                runtime, swipe_baseline, horizontal_scale=hs,
            )
            if getattr(runtime, "stopped", False):
                stop_reason = "stopped"
                break
            if not moved or next_frame is None:
                stop_reason = "boundary_unchanged"
                _safe_log(
                    runtime,
                    f"地图「{category or '默认'}」底部头像栏左滑后画面无变化，已到达列表末尾。",
                    detail=True,
                )
                break
            frame = next_frame

        if getattr(runtime, "stopped", False):
            stop_reason = "stopped"
            break
        if need_tab_reswitch:
            if tab_pass < MAP_TAB_RESWITCH_MAX_RETRIES:
                tab_reswitches += 1
                _safe_sleep(runtime, 0.30)
                continue
            stop_reason = "tab_mismatch"
            break
        if (
            tab_pass == 0
            and bool(category)
            and not tab_confirmed
            and tab_clicked
            and not tab_bar_changed
            and pass_slots_scanned == 0
        ):
            tab_reswitches += 1
            _safe_log(
                runtime,
                f"切换页签「{category}」后底部头像栏为空且未确认切换成功，等待后重试切换一次。",
                detail=True,
            )
            _safe_sleep(runtime, 0.30)
            continue
        break

    return (False, _build_diag(found=False))


def japanese_tracking_start(runtime: Any, frame: Frame) -> bool | None:
    """Start or preserve a tracked target on the Japanese map. Never blind-click."""
    # Confirm the actual OCR text, not merely the presence of a map hit.
    header = runtime.find_text("エリア負荷表示", roi=MAP_HEADER_ROI, frame=frame)
    japanese = "エリア負荷表示" in getattr(header, "text", "")
    if not japanese:
        tab = runtime.find_text(("ご近所さん", "建築・インフラ"), roi=MAP_TABS_ROI, frame=frame)
        japanese = any(label in getattr(tab, "text", "") for label in ("ご近所さん", "建築・インフラ"))
    if not japanese:
        return None
    if runtime.find_text("キャンセル", roi=MAP_TRACK_BTN_ROI, frame=frame, exact=True) is not None:
        return True
    if runtime.click_text("探しにいく", roi=MAP_TRACK_BTN_ROI, frame=frame, exact=True, post_delay=0.9) is not None:
        return True
    runtime.log("日本語マップの追跡ボタンを確認できませんでした。誤操作防止のため中止します。")
    return False


def start_map_tracking(
    runtime: Any,
    target_name: str,
    *,
    category: str = "友邻",
    aliases: tuple[str, ...] = (),
    prefer_vk_m_close: bool = False,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
    overlay_fn: Callable[[Any], bool] | None = None,
    open_map_fn: Callable[[Any], bool] | None = None,
    slot_has_portrait_fn: Callable[[Any, int], bool] | None = None,
    already_tracking_fn: Callable[[Any, Any, str], bool] | None = None,
    load_bgr_fn: Callable[[str], Frame | None] | None = None,
    match_template_fn: Callable[..., tuple[int, int, float] | None] | None = None,
    portrait_only: bool = False,
    before_tracking: Callable[[Frame], bool] | None = None,
    on_portrait: Callable[[Frame, int, str], None] | None = None,
    npc_templates: dict[str, str] | None = None,
    dedupe_names_fn: Callable[[str, tuple[str, ...]], tuple[str, ...]] | None = None,
) -> bool:
    """打开大地图、在 `category` 页签下选中目标（或别名）并点击追踪（绝不点击取消寻找）。"""
    deduper = dedupe_target_names if dedupe_names_fn is None else dedupe_names_fn
    names = deduper(target_name, aliases)
    if not names:
        return False

    open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
    already_chk = (
        (lambda rt, fr, nm: is_already_tracking_on_hud(rt, fr, nm, is_map_open_fn=open_chk))
        if already_tracking_fn is None
        else already_tracking_fn
    )
    opener = (lambda rt: open_map(rt, is_map_open_fn=open_chk)) if open_map_fn is None else open_map_fn

    initial = runtime.capture()
    if any(already_chk(runtime, initial, n) for n in names):
        return True

    if not opener(runtime):
        runtime.log("未能打开地图界面，无法启动自动寻路。")
        return False

    selected, diag = select_map_target(
        runtime,
        target_name,
        category=category,
        aliases=aliases,
        slot_has_portrait_fn=slot_has_portrait_fn,
        load_bgr_fn=load_bgr_fn,
        match_template_fn=match_template_fn,
        portrait_only=portrait_only,
        on_portrait=on_portrait,
        npc_templates=npc_templates,
        dedupe_names_fn=deduper,
    )

    if not selected:
        if getattr(runtime, "stopped", False):
            return False
        runtime.log(f"未在地图「{category}」列表中找到「{target_name}」（{diag.format_summary()}）。")
        if prefer_vk_m_close:
            close_map_safe(runtime, prefer_vk_m=True, is_map_open_fn=open_chk, overlay_fn=overlay_fn)
        else:
            click_hud(runtime, MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.6)
        return False

    # 若目标已在追踪中，按钮文字为「取消寻找」——严禁误点取消。
    btn_frame = runtime.capture()
    if before_tracking is not None and not before_tracking(btn_frame):
        close_map_safe(runtime, prefer_vk_m=prefer_vk_m_close, is_map_open_fn=open_chk, overlay_fn=overlay_fn)
        return False
    jp_tracking = japanese_tracking_start(runtime, btn_frame)
    if jp_tracking is False:
        close_map_safe(runtime, prefer_vk_m=prefer_vk_m_close, is_map_open_fn=open_chk, overlay_fn=overlay_fn)
        return False
    if jp_tracking is None and runtime.find_text(("取消寻找", "取消追踪", "取消"), roi=MAP_TRACK_BTN_ROI, frame=btn_frame) is None:
        if (
            runtime.click_text(
                ("寻找友邻", "寻找设施", "寻找房屋", "寻找", "追踪"),
                roi=MAP_TRACK_BTN_ROI,
                post_delay=0.9,
                frame=btn_frame,
            )
            is None
        ):
            click_hud(runtime, MAP_TRACK_BTN_FALLBACK[0], MAP_TRACK_BTN_FALLBACK[1], post_delay=0.9)

    return close_map_safe(
        runtime,
        prefer_vk_m=prefer_vk_m_close,
        max_click_retries=2 if prefer_vk_m_close else 3,
        click_delay=0.32 if prefer_vk_m_close else 0.6,
        is_map_open_fn=open_chk,
        overlay_fn=overlay_fn,
    )


class MapViewSession:
    """满足 `MapSession` Protocol 的大地图上下文会话管理器。

    通过 `with session.open(runtime) as map_frame:` 打开并轮询等待 3D 地图动画落稳，
    无论业务块正常返回还是抛出异常，`finally` 中必定按 `prefer_vk_m` 路径安全退图。
    """

    def __init__(
        self,
        *,
        prefer_vk_m: bool = True,
        open_delay: float = 0.60,
        poll_retries: int = 4,
        poll_interval: float = 0.28,
        settle_delay: float = 0.20,
        retry_ocr_delay: float = 0.28,
        vk_m_delay: float = 0.38,
        click_delay: float = 0.32,
        max_click_retries: int = 2,
        is_map_open_fn: Callable[[Any, Any], bool] | None = None,
        overlay_fn: Callable[[Any], bool] | None = None,
    ) -> None:
        self.prefer_vk_m = bool(prefer_vk_m)
        self.open_delay = float(open_delay)
        self.poll_retries = int(poll_retries)
        self.poll_interval = float(poll_interval)
        self.settle_delay = float(settle_delay)
        self.retry_ocr_delay = float(retry_ocr_delay)
        self.vk_m_delay = float(vk_m_delay)
        self.click_delay = float(click_delay)
        self.max_click_retries = int(max_click_retries)
        self._is_map_open_fn = is_map_open_fn
        self._overlay_fn = overlay_fn
        self._runtime: Any | None = None
        self._need_close = False
        self.last_status: str = ""
        self.last_frame: Any | None = None

    def is_visible(self, frame: Any, *, runtime: Any | None = None) -> bool:
        """检查给定帧是否仍显示大地图（OCR 或底栏像素快检）。"""
        rt = self._runtime if runtime is None else runtime
        return is_map_visible(
            rt,
            frame,
            is_map_open_fn=self._is_map_open_fn,
            overlay_fn=self._overlay_fn,
        )

    @contextmanager
    def open(
        self,
        runtime: Any,
        *,
        pre_frame: Any | None = None,
        on_before_press_m: Callable[[Any], None] | None = None,
        retry_ocr_on_new_bar: bool = True,
    ) -> Generator[Any | None]:
        """打开大地图并 yield 稳定后的地图帧；未成功打开或未通过 OCR 复核时 yield `None`。"""
        open_chk = is_map_open if self._is_map_open_fn is None else self._is_map_open_fn

        self._runtime = runtime
        self._need_close = False
        self.last_status = ""
        self.last_frame = None
        pressed_m = False
        yielded = False
        open_errored = False
        last_seen_frame: Any | None = None
        try:
            initial = runtime.capture() if pre_frame is None else pre_frame
            map_frame = initial
            # 打开前若疑似已在地图界面，必须经 OCR 明确确认后才置 _need_close，避免极端主画面帧误按 M。
            if open_chk(runtime, initial):
                self._need_close = True
                self.last_status = "already_open"
                self.last_frame = map_frame
                yield map_frame
                return

            if on_before_press_m is not None:
                on_before_press_m(initial)

            # 3D 大地图拉远动画实测约 0.9s~1.2s，轮询结合底栏像素秒检防动画未完误判导致地图滞留。
            runtime.press_key(VK_M, post_delay=self.open_delay)
            pressed_m = True
            if runtime.stopped:
                self.last_status = "stopped"
                yield None
                return

            map_frame = runtime.capture()
            last_seen_frame = map_frame
            opened = self.is_visible(map_frame, runtime=runtime)
            for _ in range(self.poll_retries):
                if opened or runtime.stopped:
                    break
                runtime.sleep(self.poll_interval)
                if runtime.stopped:
                    self.last_status = "stopped"
                    yield None
                    return
                map_frame = runtime.capture()
                last_seen_frame = map_frame
                opened = self.is_visible(map_frame, runtime=runtime)

            if not opened:
                self.last_status = "open_failed"
                yield None
                return

            pre_has_bar = _is_overlay_safe(initial, self._overlay_fn) if retry_ocr_on_new_bar else False
            runtime.sleep(self.settle_delay)
            if not runtime.stopped:
                settled = _settle_center_roi(runtime, runtime.capture())
                last_seen_frame = settled
                if self.is_visible(settled, runtime=runtime):
                    map_frame = settled

            ocr_open = bool(open_chk(runtime, map_frame))
            if (
                retry_ocr_on_new_bar
                and not ocr_open
                and not runtime.stopped
                and not pre_has_bar
                and _is_overlay_safe(map_frame, self._overlay_fn)
            ):
                # 按 M 后新出现严格纯灰底栏但文字淡入稍慢时复查一次 OCR；
                # 仍未出字也置 _need_close 仅走 VK_M 尝试退图（OCR=False 时 close_map_safe 绝不点 1222,40）。
                runtime.sleep(self.retry_ocr_delay)
                if not runtime.stopped:
                    retry_f = runtime.capture()
                    last_seen_frame = retry_f
                    if self.is_visible(retry_f, runtime=runtime):
                        map_frame = retry_f
                    ocr_open = bool(open_chk(runtime, map_frame))
                if not ocr_open and _is_overlay_safe(map_frame, self._overlay_fn):
                    self._need_close = True
                    self.last_status = "ocr_unverified_bar"
                    yield None
                    return

            if not ocr_open:
                if (not retry_ocr_on_new_bar) and _is_overlay_safe(map_frame, self._overlay_fn):
                    self._need_close = True
                self.last_status = "ocr_unverified"
                yield None
                return

            self._need_close = True
            self.last_status = "open"
            self.last_frame = map_frame
            yielded = True
            yield map_frame
        except (TaskStopped, GameWindowClosed):
            raise
        except BaseException:
            # 仅在按过 VK_M 且尚未 yield 的开图阶段抛错时标记兜底复检，
            # 避免正常 open_failed / pre_has_bar 降级或已由 track_target 关图后异常误触发截帧/按 M。
            if (not yielded) and pressed_m and (not self._need_close):
                open_errored = True
            raise
        finally:
            need_close = self._need_close
            self._need_close = False
            try:
                if (not need_close) and open_errored and pressed_m and (not runtime.stopped):
                    try:
                        chk_f = runtime.capture()
                    except (TaskStopped, GameWindowClosed):
                        raise
                    except Exception:
                        chk_f = last_seen_frame
                    if _is_open_safe(runtime, chk_f, self._is_map_open_fn) or _is_overlay_safe(chk_f, self._overlay_fn):
                        need_close = True
                if need_close and not runtime.stopped:
                    try:
                        close_map_safe(
                            runtime,
                            prefer_vk_m=self.prefer_vk_m,
                            max_click_retries=self.max_click_retries,
                            vk_m_delay=self.vk_m_delay,
                            click_delay=self.click_delay,
                            is_map_open_fn=self._is_map_open_fn,
                            overlay_fn=self._overlay_fn,
                        )
                    except (TaskStopped, GameWindowClosed):
                        raise
                    except Exception:
                        pass
            finally:
                self._runtime = None

    def drag(
        self,
        dx: int,
        dy: int,
        *,
        duration_ms: int = 340,
        post_delay: float = 0.30,
        origin: tuple[int, int] = (640, 290),
    ) -> Any:
        """在当前已打开的地图会话内相对拖拽 `(dx, dy)` 并返回最新截帧。"""
        rt = self._runtime
        if rt is None or rt.stopped:
            return None
        swipe_fn = getattr(rt, "swipe", None)
        if not callable(swipe_fn):
            return None
        hs = horizontal_scale_of(rt)
        ox, oy = int(origin[0]), int(origin[1])
        if hs < 0.999:
            # 归一化帧内地图内容横向压缩 hs 倍：同样的参考像素位移需把 x 步长乘 hs。
            ox = int(round(640 + (ox - 640) * hs))
            dx = int(round(int(dx) * hs))
        swipe_fn(ox, oy, ox + int(dx), oy + int(dy), duration_ms=duration_ms, post_delay=post_delay)
        if rt.stopped:
            return None
        frame = rt.capture()
        self.last_frame = frame
        return frame

    def track_target(
        self,
        name: str,
        *,
        aliases: tuple[str, ...] = (),
        category: str = "友邻",
    ) -> bool:
        """在当前会话内启动目标追踪，并按实际关图结果同步 `_need_close` 防退出时误按 `VK_M` 重开。"""
        rt = self._runtime
        if rt is None or rt.stopped:
            return False
        names = dedupe_target_names(name, aliases)
        ok = start_map_tracking(
            rt,
            name,
            category=category,
            aliases=aliases,
            prefer_vk_m_close=self.prefer_vk_m,
            is_map_open_fn=self._is_map_open_fn,
            overlay_fn=self._overlay_fn,
        )
        if ok:
            self._need_close = False
        elif names and not rt.stopped:
            # 未命中目标时 start_map_tracking 已主动关图；退出前复核画面，已关闭则绝不重按 M。
            self._need_close = bool(self.is_visible(rt.capture(), runtime=rt))
        return ok
