"""精简自包含 `M` 地图多环 2D 定位、360° 环海方位识别与内陆返海助手。

- `locate_player_on_map_4way`：星海岛自动跳过；开 `M` 图后双路检测「玩家昵称 OCR + 亮橙三角朝向箭头」，
  未命中时先追随四向边缘离屏标签（最多 3 步），再执行带 `MAD < 1.5` 撞边边界剪枝的多环 2D 螺旋扫描
  （默认 `max_swipes=16` 适配扩建大岛）。**默认 `close_on_finish=False`** 保持地图打开并带回当前地图帧，
  避免定位完立刻关图、追踪 NPC 又重新开图的重复耗时。
- `find_nearest_map_coast_bearing`：消费已定位坐标 `(px, py)` 与当前 M 地图帧，仅保留与地图视口外缘连通
  的 360° 环海蓝色区域（过滤内陆小湖泊/小溪），输出最近海岸点、距离与标准罗盘方位角。
- `return_to_coast_via_map`：复用已打开的地图计算最近环海方位并启动追踪；下视野近岸带（`y >= 0.48*h`）
  去天蓝 + 连续 2 帧确认提前停步，防止抬头平视误判蓝天/远海；`try/finally` 必定调用 `cancel_map_tracking`
  清理青色信标与左侧追踪横幅，并确保地图安全关闭。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, TypedDict

import cv2
import numpy as np

from obsyc.agent.game_view import (
    clamp_hs,
    click_hud,
    desquash_frame,
    horizontal_scale_of,
    hud_roi,
    hud_x,
    natural_viewport_roi,
    scale_swipe_x,
    squash_x,
    unsquash_x,
)
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.navigation import beacon_nav as _bn
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera
from obsyc.agent.navigation.models import NavigationError

if TYPE_CHECKING:
    from obsyc.agent.daily.runtime import OCRHit, Runtime

MAP_VIEWPORT_ROI: tuple[int, int, int, int] = (96, 30, 899, 485)
MAP_OCR_ROI: tuple[int, int, int, int] = (0, 55, 1280, 500)
OVERHEAD_NAME_ROI: tuple[int, int, int, int] = (540, 240, 200, 150)
HOME_BTN_ROI_1280: tuple[int, int, int, int] = (847, 17, 43, 46)
HOME_BTN_RING_1280: tuple[int, int, int, int] = (820, 5, 95, 80)
HOME_OCR_ROI_1280: tuple[int, int, int, int] = (820, 5, 160, 80)
MAP_NAME_TO_FEET_DY: float = 32.0
VIEWPORT_MOVE_MAD_MIN: float = 1.5
LOWER_COAST_START_FRAC: float = 0.48
LOWER_COAST_MIN_RATIO: float = 0.08
LOWER_COAST_CONFIRM_FRAMES: int = 2
NEAR_COAST_DIRECT_MAX_PX: float = 260.0
YAW_PX_PER_DEG: float = 8.0  # 与 coastal_fishing 实测 90° ≈ 720px 对齐。
DIRECT_WALK_MAX_S: float = 3.8
DIRECT_WALK_STEP_S: float = 0.25
DIRECT_WALK_STALL_MAD_MIN: float = 1.5
DIRECT_WALK_STALL_TICKS: int = 4
ARRIVAL_SCAN_STEPS: int = 12  # 12 × 240px = 2880px（~360°），覆盖满圈且命中即提前返回。

# 四向地图拖动坐标（1280×720）：拖动底图方向与视口移动方向相反。
_SWIPE_BY_DIR: dict[str, tuple[int, int, int, int]] = {
    "west": (280, 320, 960, 320), "east": (960, 320, 280, 320),
    "north": (640, 180, 640, 490), "south": (640, 480, 640, 140),
}
_DIR_DELTA = {"west": (-1, 0), "east": (1, 0), "north": (0, -1), "south": (0, 1)}
_DIR_CN = {"west": "西", "east": "东", "north": "北", "south": "南"}
_SPIRAL_DIRS = ("south", "west", "north", "east")
_ARROW_GLYPHS = {"west": ("◀", "◁", "←"), "east": ("▶", "▷", "→"), "north": ("▲", "△", "↑"), "south": ("▼", "▽", "↓")}
_ALL_GLYPHS = ("◀", "◁", "←", "▶", "▷", "→", "▲", "△", "↑", "▼", "▽", "↓")
_UI_EXCLUDE = (
    "星海星", "区域负荷", "区域", "负荷", "友邻", "设施", "房屋", "返回", "主页", "地图", "追踪", "传送",
    "定位", "筛选", "图例", "缩放", "关闭", "视角", "拾取", "对话", "交谈", "钓鱼", "抛竿", "收竿", "跳跃",
    "奔跑", "背包", "确认", "取消", "跳过", "继续", "正在", "回家", "提示", "设置", "体力", "力气", "已满",
    "距离", "UID", "CN", "Tab", "Esc", "Shift", "Alt", "Ctrl",
)
_LANDMARK_NPC_EXCLUDE = (
    "的家", "驿站", "广场", "码头", "沙滩", "海湾", "商店", "工坊", "营地", "咖啡", "菜市", "街市",
    "艾莎莎尼", "格连", "莫白", "墨尔斯", "云果", "幻雪", "塔法", "络米", "绵朵莉", "伊佐奇",
)
_STRIP_CHARS = "[]()【】<>《》·•:：,，.。!！?？-_+/\\|◀◁←▶▷→▲△↑▼▽↓"


def _scale_roi(roi: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(w - 1, int(round(rx * w / 1280.0))))
    y0 = max(0, min(h - 1, int(round(ry * h / 720.0))))
    x1 = max(x0 + 1, min(w, int(round((rx + rw) * w / 1280.0))))
    y1 = max(y0 + 1, min(h, int(round((ry + rh) * h / 720.0))))
    return (x0, y0, x1, y1)


def _clean_token(text: str) -> str:
    return "".join(text.split()).strip(_STRIP_CHARS)


def _is_excluded_name(token: str, *, max_len: int = 10) -> bool:
    if not (2 <= len(token) <= max_len) or token.isdigit() or not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in token):
        return True
    low = token.lower()
    return any(ex.lower() in low for ex in _UI_EXCLUDE) or any(ex in token for ex in _LANDMARK_NPC_EXCLUDE)


def _is_excluded_map_pos(cx: float, cy: float, horizontal_scale: float = 1.0) -> bool:
    """排除左上星球名、左下友邻胶囊与左侧固定缩放/图例图标栏（`cx < 58 and cy >= 112`）。"""
    hs = clamp_hs(horizontal_scale)
    return (cx < 240.0 * hs and cy < 68.0) or (cx < 490.0 * hs and cy > 480.0) or (cx < 58.0 * hs and cy >= 112.0)


class _MapLocateResult(TypedDict):
    found: bool
    reason: str
    xy: tuple[float, float] | None
    mode: str | None
    player_name: str | None
    swipes: list[str]
    frame: Frame | None
    map_open: bool


class _MapCoastBearing(TypedDict):
    coast_xy: tuple[float, float]
    dx: float
    dy: float
    distance_px: float
    bearing_deg: float
    direction: str
    direction_cn: str
    ocean_ratio: float


def _res(
    found: bool,
    reason: str,
    xy: tuple[float, float] | None,
    mode: str | None,
    name: str | None,
    swipes: list[str],
    *,
    frame: Frame | None = None,
    map_open: bool = False,
) -> _MapLocateResult:
    return {
        "found": found,
        "reason": reason,
        "xy": xy,
        "mode": mode,
        "player_name": name,
        "swipes": swipes,
        "frame": frame,
        "map_open": map_open,
    }


def _safe_ocr(runtime: Runtime, roi: tuple[int, int, int, int], frame: Frame) -> tuple[OCRHit, ...]:
    if frame.size == 0:
        return ()
    try:
        return tuple(runtime.ocr(roi=roi, frame=frame) or ())
    except Exception:
        return ()


def _orange_home_mask(patch: Frame) -> MaskBool:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 0] >= 11) & (hsv[:, :, 0] <= 28) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 175)


def is_star_sea_island(
    bgr: Frame, *, runtime: Runtime | None = None, horizontal_scale: float = 1.0,
) -> bool:
    """检测右上角「回家」橙黄门形按钮或 OCR 文本，识别星海航行岛并跳过主星球返海。"""
    if bgr.ndim == 3 and bgr.shape[2] >= 3 and bgr.shape[0] >= 180 and bgr.shape[1] >= 320:
        h, w = bgr.shape[:2]
        hs = clamp_hs(horizontal_scale)
        x0, y0, x1, y1 = _scale_roi(hud_roi(HOME_BTN_ROI_1280, hs), w, h)
        bx0, by0, bx1, by1 = _scale_roi(hud_roi(HOME_BTN_RING_1280, hs), w, h)
        mask = _orange_home_mask(bgr[y0:y1, x0:x1])
        area = int(mask.size)
        if area > 0 and float(np.mean(mask)) >= 0.22:
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
            if (max_cc / float(area)) >= 0.14:
                rhit = _orange_home_mask(bgr[by0:by1, bx0:bx1])
                if max(0, int(np.count_nonzero(rhit)) - int(np.count_nonzero(mask))) / float(max(1, rhit.size - area)) <= 0.08:
                    return True
    if runtime is not None:
        try:
            return runtime.find_text("回家", roi=HOME_OCR_ROI_1280, frame=bgr) is not None
        except Exception:
            return False
    return False


def _heading_from_arrow_contour(cnt: Frame, local_cx: float, local_cy: float) -> float | None:
    """委托 `player_locator._extract_yaw_from_contour` 用 Householder 镜像对称 IoU 提取罗盘航向。

    统一全局唯一朝向解算器，消除旧最远顶点法在钝角/光栅化抖动下的系统偏置与 180° 翻转风险。
    """
    from .player_locator import _extract_yaw_from_contour

    yaw = _extract_yaw_from_contour(cnt, float(local_cx), float(local_cy))
    return None if yaw is None else round(float(yaw), 1)


def _find_map_player_arrow_candidates(
    bgr: Frame, *, horizontal_scale: float = 1.0,
) -> list[tuple[float, float, float, float | None]]:
    """提取 `M` 地图主视口内的亮橙三角朝向箭头候选列表 `(score, cx, cy, heading_deg)`。

    21:9 压缩归一化帧会让箭头 bbox/填充率/面积阈值失准，此时在去压缩的自然比例帧检测，
    返回坐标再映射回压缩归一化帧（`cx` 乘 `horizontal_scale`）。
    """
    if bgr.ndim != 3 or bgr.shape[2] < 3 or bgr.shape[0] < 120 or bgr.shape[1] < 160:
        return []
    hs = clamp_hs(horizontal_scale)
    img = bgr if bgr.shape[:2] == (720, 1280) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    if hs < 0.999:
        img = desquash_frame(img, hs)
    hsv, lab = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hh, ss, vv, aa, bb_l = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 1], lab[:, :, 2]
    img_h, img_w = img.shape[:2]
    vx, vy, vw, vh = natural_viewport_roi(MAP_VIEWPORT_ROI, hs, width=img_w)
    roi_m = np.zeros((img_h, img_w), dtype=bool)
    roi_m[vy : vy + vh, vx : vx + vw] = True
    roi_m[480:, :490] = False
    roi_m[:95, :240] = False
    orange = (roi_m & (hh >= 6) & (hh <= 21) & (ss >= 160) & (vv >= 175) & (aa >= 139) & (bb_l >= 162)).astype(np.uint8) * 255
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    cands: list[tuple[float, float, float, float | None]] = []
    for idx in range(1, n_cc):
        x, y, bw, bh, area = (int(stats[idx, k]) for k in range(5))
        if not (35 <= area <= 650 and 6 <= bw <= 42 and 6 <= bh <= 42):
            continue
        if max(bw, bh) / float(min(bw, bh)) > 2.1 or not (0.34 <= area / float(bw * bh) <= 0.86):
            continue
        sub = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if float(cv2.contourArea(cnt)) / max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0) < 0.72:
            continue
        if not (3 <= len(cv2.approxPolyDP(cnt, 0.09 * float(cv2.arcLength(cnt, True)), True)) <= 6):
            continue
        ys, xs = np.nonzero(sub)
        ms, mv = float(np.median(ss[y + ys, x + xs])), float(np.median(vv[y + ys, x + xs]))
        ma, mb = float(np.median(aa[y + ys, x + xs])), float(np.median(bb_l[y + ys, x + xs]))
        if ms >= 175.0 and mv >= 185.0 and ma >= 142.0 and mb >= 168.0:
            lcx, lcy = float(xs.mean()), float(ys.mean())
            heading = _heading_from_arrow_contour(cnt, lcx, lcy)
            cx = (x + lcx) * hs if hs < 0.999 else x + lcx
            cands.append(((ma - 128.0) * ms * min(float(area), 240.0), cx, y + lcy, heading))
    return cands if 1 <= len(cands) <= 3 else []


def detect_map_player_arrow(
    bgr: Frame, *, horizontal_scale: float = 1.0,
) -> tuple[float, float] | None:
    """在 `M` 地图主视口检测亮橙色三角朝向箭头，返回归一化 `1280×720` `(cx, cy)`。"""
    cands = _find_map_player_arrow_candidates(bgr, horizontal_scale=horizontal_scale)
    if not cands:
        return None
    _, cx, cy, _ = max(cands, key=lambda it: it[0])
    return (round(cx, 1), round(cy, 1))


def estimate_map_player_heading_deg(
    map_frame: Frame,
    player_xy: tuple[float, float] | None = None,
    *,
    horizontal_scale: float = 1.0,
) -> float | None:
    """估算 `M` 地图上角色亮橙三角箭头的罗盘朝向角（北=0°、东=90°、南=180°、西=270°）。"""
    cands = _find_map_player_arrow_candidates(map_frame, horizontal_scale=horizontal_scale)
    if not cands:
        return None
    if player_xy is not None:
        px, py = float(player_xy[0]), float(player_xy[1])
        near = [c for c in cands if math.hypot(c[1] - px, c[2] - py) <= 140.0]
        if near:
            chosen = min(near, key=lambda c: math.hypot(c[1] - px, c[2] - py))
            return chosen[3]
        return None
    return max(cands, key=lambda it: it[0])[3]


def find_nearest_map_coast_bearing(
    map_frame: Frame,
    player_xy: tuple[float, float],
    *,
    horizontal_scale: float = 1.0,
) -> _MapCoastBearing | None:
    """在当前 `M` 地图帧中识别与视口外缘连通的 360° 环海蓝色海洋，返回离 `player_xy` 最近的海岸方位。

    为什么要求连通视口外缘：
    新版扩建大岛内部包含淡水湖泊与小溪，仅与地图视口四边相连的大片蓝色水体才属于外海环岸；
    若玩家深陷大岛腹地且当前视口全屏陆地，返回 `None` 供上层平滑回退 NPC 海岸追踪。
    """
    if map_frame.ndim != 3 or map_frame.shape[2] < 3:
        return None
    if map_frame.shape[0] < 120 or map_frame.shape[1] < 160:
        return None
    hs = clamp_hs(horizontal_scale)
    # 与 heading 估计保持一致：先在自然比例空间求方位，避免东西向距离被压扁 0.55 倍。
    px, py = unsquash_x(float(player_xy[0]), hs), float(player_xy[1])
    img = map_frame if map_frame.shape[:2] == (720, 1280) else cv2.resize(map_frame, (1280, 720), interpolation=cv2.INTER_AREA)
    if hs < 0.999:
        img = desquash_frame(img, hs)

    rx, ry, rw, rh = natural_viewport_roi(MAP_VIEWPORT_ROI, hs, width=img.shape[1])
    crop = img[ry : ry + rh, rx : rx + rw]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_minus_r = crop[:, :, 0].astype(np.int16) - crop[:, :, 2].astype(np.int16)
    blue = (hh >= 86) & (hh <= 126) & (ss >= 55) & (vv >= 85) & (b_minus_r >= 18)

    # 屏蔽视口内固定 UI 角标（左上星球名、左下友邻标签栏），避免蓝色 UI 徽章被当作外海。
    # 自然比例帧中左侧贴边 UI 仍在参考 x 上，无需再按 hs 缩放。
    ui_mask = np.zeros((rh, rw), dtype=bool)
    ui_tl_x, ui_tl_y = max(0, 240 - rx), max(0, 95 - ry)
    ui_mask[:ui_tl_y, :ui_tl_x] = True
    ui_bl_x, ui_bl_y = max(0, 490 - rx), max(0, 480 - ry)
    ui_mask[ui_bl_y:, :ui_bl_x] = True
    blue_u8 = (blue & (~ui_mask)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    blue_u8 = cv2.morphologyEx(blue_u8, cv2.MORPH_OPEN, kernel)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(blue_u8, connectivity=8)
    if n_cc <= 1:
        return None
    exterior = np.zeros((rh, rw), dtype=np.uint8)
    for idx in range(1, n_cc):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        touches_border = (x <= 1) or (y <= 1) or ((x + bw) >= rw - 1) or ((y + bh) >= rh - 1)
        if touches_border:
            exterior[labels == idx] = 255

    ext_px = int(np.count_nonzero(exterior))
    if ext_px < 180:
        return None

    # 仅在海岸边缘像素上求最近点，计算更快且更贴合真实登陆岸线。
    eroded = cv2.erode(exterior, kernel)
    edge_mask = (exterior > 0) & (eroded == 0)
    ys, xs = np.nonzero(edge_mask if np.any(edge_mask) else (exterior > 0))
    px_r, py_r = px - float(rx), py - float(ry)
    d2 = (xs.astype(np.float32) - px_r) ** 2 + (ys.astype(np.float32) - py_r) ** 2
    best_i = int(np.argmin(d2))
    nx = float(xs[best_i]) + float(rx)
    ny = float(ys[best_i]) + float(ry)
    dx, dy = nx - px, ny - py
    dist = math.hypot(dx, dy)
    # 标准罗盘方位角：北=0°、东=90°、南=180°、西=270°（屏幕 +x 向东，+y 向南）。
    bearing_deg = round((math.degrees(math.atan2(dx, -dy))) % 360.0, 1)
    if bearing_deg < 45.0 or bearing_deg >= 315.0:
        cardinal = "north"
    elif bearing_deg < 135.0:
        cardinal = "east"
    elif bearing_deg < 225.0:
        cardinal = "south"
    else:
        cardinal = "west"
    # coast_xy 对外仍保持压缩帧坐标契约，内部 dx/dy/bearing 用自然比例结果。
    return {
        "coast_xy": (round(squash_x(nx, hs), 1), round(ny, 1)),
        "dx": round(dx, 1),
        "dy": round(dy, 1),
        "distance_px": round(dist, 1),
        "bearing_deg": bearing_deg,
        "direction": cardinal,
        "direction_cn": _DIR_CN[cardinal],
        "ocean_ratio": round(float(ext_px) / float(max(1, rw * rh)), 4),
    }


def _hs_kwargs(hs: float) -> dict[str, Any]:
    """Only forward the ultrawide kwarg when it applies (keeps 16:9 call signatures intact)."""
    return {"horizontal_scale": hs} if hs < 0.999 else {}


def make_coast_visible_checker(
    ocean_fn: Callable[[Frame], Frame],
    *,
    min_lower_ratio: float = LOWER_COAST_MIN_RATIO,
    lower_start_frac: float = LOWER_COAST_START_FRAC,
    confirm_frames: int = LOWER_COAST_CONFIRM_FRAMES,
    horizontal_scale: float = 1.0,
) -> Callable[[Frame], bool]:
    """构造返海提前停步检测器：仅评估下半屏近岸带（去天蓝）且要求连续多帧命中，防抬头平视误判天空/远海。"""
    need = max(1, int(confirm_frames))
    hs = clamp_hs(horizontal_scale)
    streak = 0

    def _check(frame: Frame) -> bool:
        nonlocal streak
        if frame.size == 0 or frame.ndim < 2:
            streak = 0
            return False
        oc = ocean_fn(frame)
        if oc.size == 0 or oc.ndim < 2:
            streak = 0
            return False
        oh, ow = int(oc.shape[0]), int(oc.shape[1])
        y0 = max(0, min(oh - 1, int(round(oh * float(lower_start_frac)))))
        lower_oc = oc[y0:, :] > 0
        if lower_oc.size == 0:
            streak = 0
            return False
        # 剔除高亮度浅天蓝区域（避免无 AI 分割或强反光抬头帧把天空/雾化远海误算为近岸海面）。
        # 21:9 下 ocean_fn 返回居中 16:9 参考视图掩码，天空过滤前需把原始帧映射到同一视图。
        ref_frame = frame
        if hs < 0.999 and frame.ndim == 3:
            from obsyc.agent.coastal_vision import coastal_reference_frame

            ref_frame = coastal_reference_frame(frame, hs)
        if ref_frame.ndim == 3 and ref_frame.shape[2] >= 3:
            fy0 = max(0, min(ref_frame.shape[0] - 1, int(round(ref_frame.shape[0] * float(lower_start_frac)))))
            lower_bgr = ref_frame[fy0:, :]
            if lower_bgr.shape[:2] != lower_oc.shape:
                lower_bgr = cv2.resize(lower_bgr, (ow, lower_oc.shape[0]), interpolation=cv2.INTER_NEAREST)
            lhsv = cv2.cvtColor(lower_bgr, cv2.COLOR_BGR2HSV)
            sky_like = (lhsv[:, :, 0] >= 92) & (lhsv[:, :, 0] <= 122) & (lhsv[:, :, 1] <= 115) & (lhsv[:, :, 2] >= 210)
            lower_oc = lower_oc & (~sky_like)
        ratio = float(np.mean(lower_oc))
        if ratio >= float(min_lower_ratio):
            streak += 1
            return streak >= need
        streak = 0
        return False

    return _check


def detect_offscreen_player_dir(
    runtime: Runtime, map_frame: Frame, *, player_name: str | None = None, horizontal_scale: float = 1.0,
) -> str | None:
    """检测 `M` 地图四向边缘离屏方向标签（`◀`西 / `▶`东 / `▲`北 / `▼`南）。"""
    hits = _safe_ocr(runtime, (0, 55, 1280, 445), map_frame)
    if not hits:
        return None
    hs = clamp_hs(horizontal_scale)
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    west_hi, west_lo = hud_x(72, hs), hud_x(115, hs)
    east_lo, east_hi = hud_x(1165, hs), hud_x(1208, hs)
    target = _clean_token(player_name) if player_name else ""
    lead = target[0] if target else ""
    fallback: str | None = None
    for hit in hits:
        raw = "".join(hit.text.split())
        if not raw:
            continue
        pt = hit.center
        cx, cy = float(pt[0] * sx), float(pt[1] * sy)
        edge: str | None = None
        if cx <= west_hi or (cx <= west_lo and any(g in raw for g in _ARROW_GLYPHS["west"])):
            edge = "west"
        elif cx >= east_hi or (cx >= east_lo and any(g in raw for g in _ARROW_GLYPHS["east"])):
            edge = "east"
        elif cy <= 96.0 or (cy <= 112.0 and any(g in raw for g in _ARROW_GLYPHS["north"])):
            edge = "north"
        elif cy >= 468.0 or (cy >= 455.0 and any(g in raw for g in _ARROW_GLYPHS["south"])):
            edge = "south"
        if edge is None:
            continue
        if target and (target in raw or lead in raw):
            return edge
        if fallback is None and any(g in raw for g in _ALL_GLYPHS):
            fallback = edge
    return fallback


def _extract_overhead_player_name(runtime: Runtime, frame: Frame) -> str | None:
    return next((t for h in _safe_ocr(runtime, OVERHEAD_NAME_ROI, frame) if not _is_excluded_name(t := _clean_token(h.text), max_len=8)), None)


def _scan_map_player(
    runtime: Runtime, map_frame: Frame, *, cached_name: str | None, horizontal_scale: float = 1.0,
) -> tuple[tuple[float, float] | None, str | None, str | None]:
    """同时检查玩家昵称 OCR 与亮橙三角朝向箭头，返回 `(xy, mode, updated_name)`。"""
    hs = clamp_hs(horizontal_scale)
    arrow_xy = detect_map_player_arrow(map_frame, horizontal_scale=hs)
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    hits = _safe_ocr(runtime, MAP_OCR_ROI, map_frame)
    clean_cached = _clean_token(cached_name) if cached_name else ""
    if clean_cached:
        for hit in hits:
            tok = _clean_token(hit.text)
            pt = hit.center
            if tok and clean_cached in tok and not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy, hs):
                return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)
        if not hits:
            try:
                found_hit = runtime.find_text(clean_cached, roi=MAP_OCR_ROI, frame=map_frame)
            except Exception:
                found_hit = None
            if found_hit is not None:
                pt = found_hit.center
                if not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy, hs):
                    return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)

    # 未缓存昵称时仅在亮橙箭头 125px 邻域内自动发现，防误缓存固定地标/NPC。
    if not clean_cached and arrow_xy is not None and hits:
        near = []
        for hit in hits:
            tok = _clean_token(hit.text)
            if _is_excluded_name(tok, max_len=10):
                continue
            pt = hit.center
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            if not _is_excluded_map_pos(cx, cy, hs):
                dist = math.hypot(cx - arrow_xy[0], cy - arrow_xy[1])
                if dist <= 125.0:
                    near.append((dist, tok, cx, cy))
        if near:
            _, tok, cx, cy = min(near, key=lambda it: it[0])
            return ((round(cx, 1), round(cy + MAP_NAME_TO_FEET_DY, 1)), "name", tok)
    return (arrow_xy, "arrow", clean_cached or None) if arrow_xy is not None else (None, None, clean_cached or None)


def _viewport_mad(prev_bgr: Frame, curr_bgr: Frame) -> float:
    if prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    x0, y0, x1, y1 = _scale_roi(MAP_VIEWPORT_ROI, prev_bgr.shape[1], prev_bgr.shape[0])
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _close_map_safely(runtime: Runtime) -> bool:
    """先按 `VK_M`，仅 OCR 复核仍开图时才点 `MAP_CLOSE_PT=(1222,40)` 防误点 `E` 背包。"""
    for _ in range(2):
        if runtime.stopped:
            return False
        cur = runtime.capture()
        if not _bn._is_map_open(runtime, cur):
            return not _bn.is_map_overlay_frame(cur) or _bn._recover_unreadable_map(runtime, cur)
        runtime.press_key(_bn.VK_M, post_delay=0.38)
        if runtime.stopped:
            return False
        after_m = runtime.capture()
        if not _bn._is_map_open(runtime, after_m):
            return not _bn.is_map_overlay_frame(after_m)
        click_hud(runtime, _bn.MAP_CLOSE_PT[0], _bn.MAP_CLOSE_PT[1], post_delay=0.32)
    final_f = runtime.capture()
    return not (_bn._is_map_open(runtime, final_f) or _bn.is_map_overlay_frame(final_f))


@dataclass(frozen=True)
class _StepFound:
    xy: tuple[float, float]
    mode: str | None


@dataclass(frozen=True)
class _StepAborted:
    reason: str


@dataclass(frozen=True)
class _StepMoved:
    pass


@dataclass(frozen=True)
class _StepBlocked:
    pass


_StepOutcome = _StepFound | _StepAborted | _StepMoved | _StepBlocked


@dataclass
class _MapSpiralScanner:
    """Stateful 2D map swiper with edge-hit pruning and typed step outcomes."""

    runtime: Runtime
    limit: int
    cur: Frame
    name: str | None
    close_on_finish: bool
    swipes: list[str] = field(default_factory=list)
    off_x: int = 0
    off_y: int = 0
    bounds: dict[str, int | None] = field(
        default_factory=lambda: {"west": None, "east": None, "north": None, "south": None}
    )
    map_still_open: bool = True

    def can_move(self, direction: str) -> bool:
        b = self.bounds[direction]
        if b is None:
            return True
        if direction == "west":
            return self.off_x > b
        if direction == "east":
            return self.off_x < b
        if direction == "north":
            return self.off_y > b
        return self.off_y < b

    def _record_edge(self, direction: str) -> None:
        self.bounds[direction] = self.off_x if direction in ("west", "east") else self.off_y

    def step_and_scan(self, direction: str) -> _StepOutcome:
        if self.runtime.stopped:
            return _StepAborted("stopped")
        if len(self.swipes) >= self.limit:
            return _StepBlocked()
        if not _bn._is_map_open(self.runtime, self.cur):
            _bn._recover_unreadable_map(self.runtime, self.cur)
            self.map_still_open = False
            return _StepAborted("map_closed")

        x1, y1, x2, y2 = scale_swipe_x(_SWIPE_BY_DIR[direction], horizontal_scale_of(self.runtime))
        self.runtime.swipe(x1, y1, x2, y2, duration_ms=320, post_delay=0.28)
        self.swipes.append(direction)
        if self.runtime.stopped:
            return _StepAborted("stopped")

        nxt = self.runtime.capture()
        if not _bn._is_map_open(self.runtime, nxt):
            _bn._recover_unreadable_map(self.runtime, nxt)
            self.map_still_open = False
            return _StepAborted("map_closed")

        moved = _viewport_mad(self.cur, nxt) >= VIEWPORT_MOVE_MAD_MIN
        self.cur = nxt
        if moved:
            dx, dy = _DIR_DELTA[direction]
            self.off_x += dx
            self.off_y += dy
        else:
            self._record_edge(direction)

        hit_xy, hit_mode, self.name = _scan_map_player(
            self.runtime, nxt, cached_name=self.name, horizontal_scale=horizontal_scale_of(self.runtime),
        )
        if hit_xy is not None:
            return _StepFound(xy=hit_xy, mode=hit_mode)
        return _StepMoved() if moved else _StepBlocked()

    def _terminal_result(self, outcome: _StepFound | _StepAborted) -> _MapLocateResult:
        if isinstance(outcome, _StepFound):
            return _res(
                True,
                "ok",
                outcome.xy,
                outcome.mode,
                self.name,
                self.swipes,
                frame=self.cur,
                map_open=not self.close_on_finish,
            )
        return _res(
            False,
            outcome.reason,
            None,
            None,
            self.name,
            self.swipes,
            frame=self.cur if self.map_still_open else None,
            map_open=self.map_still_open and not self.close_on_finish,
        )

    def scan_offscreen_hint(self) -> _MapLocateResult | None:
        """Phase A：四向边缘离屏方向标签优先滑行（最多 3 步覆盖扩建大岛，撞边即停）。"""
        hint_dir = detect_offscreen_player_dir(
            self.runtime, self.cur, player_name=self.name,
            horizontal_scale=horizontal_scale_of(self.runtime),
        )
        if hint_dir is None or hint_dir not in _SWIPE_BY_DIR:
            return None
        for _ in range(3):
            if not self.can_move(hint_dir):
                break
            outcome = self.step_and_scan(hint_dir)
            if isinstance(outcome, (_StepFound, _StepAborted)):
                return self._terminal_result(outcome)
            if isinstance(outcome, _StepBlocked):
                break
        return None

    def scan_spiral(self) -> _MapLocateResult | None:
        """Phase B：多环 2D 螺旋扩展扫描（S1 -> W1 -> N2 -> E2 -> S3 -> W3 ...），撞边自动剪枝避免空耗。"""
        seg_idx = 0
        idle_legs = 0
        while len(self.swipes) < self.limit and idle_legs < 4:
            direction = _SPIRAL_DIRS[seg_idx % 4]
            leg_steps = min(4, (seg_idx // 2) + 1)
            seg_idx += 1
            moved_in_leg = False
            for _ in range(leg_steps):
                if len(self.swipes) >= self.limit or not self.can_move(direction):
                    break
                outcome = self.step_and_scan(direction)
                if isinstance(outcome, (_StepFound, _StepAborted)):
                    return self._terminal_result(outcome)
                if isinstance(outcome, _StepMoved):
                    moved_in_leg = True
                else:
                    break
            idle_legs = 0 if moved_in_leg else (idle_legs + 1)
        return None


def locate_player_on_map_4way(
    runtime: Runtime,
    *,
    player_name: str | None = None,
    max_swipes: int = 16,
    close_on_finish: bool = False,
) -> _MapLocateResult:
    """打开 `M` 地图执行多环 2D 扩展滑动定位（含 `MAD < 1.5` 撞边剪枝）；默认保持地图打开并带回地图帧。"""
    name = _clean_token(player_name) if player_name else None
    pre = runtime.capture()
    if is_star_sea_island(pre, runtime=runtime, horizontal_scale=horizontal_scale_of(runtime)):
        return _res(False, "star_sea", None, None, name, [])
    already_open = _bn._is_map_open(runtime, pre)
    # 仅在 3D 主画面探测角色头顶昵称，绝不在已打开的地图帧上误读地标/离屏标签。
    if not already_open and not name:
        name = _extract_overhead_player_name(runtime, pre)
    if not already_open and not _bn.open_map(runtime):
        return _res(False, "map_open_failed", None, None, name, [])

    limit = max(0, int(max_swipes))
    map_still_open = True
    raised = False

    try:
        cur = pre if already_open else runtime.capture()
        if not _bn._is_map_open(runtime, cur):
            _bn._recover_unreadable_map(runtime, cur)
            map_still_open = False
            return _res(False, "map_open_failed", None, None, name, [])
        xy, mode, name = _scan_map_player(
            runtime, cur, cached_name=name, horizontal_scale=horizontal_scale_of(runtime),
        )
        if xy is not None:
            return _res(True, "ok", xy, mode, name, [], frame=cur, map_open=not close_on_finish)
        if limit <= 0:
            return _res(False, "not_found", None, None, name, [], frame=cur, map_open=not close_on_finish)

        scanner = _MapSpiralScanner(
            runtime=runtime,
            limit=limit,
            cur=cur,
            name=name,
            close_on_finish=close_on_finish,
        )
        try:
            hint_res = scanner.scan_offscreen_hint()
            if hint_res is not None:
                return hint_res
            spiral_res = scanner.scan_spiral()
            if spiral_res is not None:
                return spiral_res
            return _res(
                False,
                "not_found",
                None,
                None,
                scanner.name,
                scanner.swipes,
                frame=scanner.cur,
                map_open=scanner.map_still_open and not close_on_finish,
            )
        finally:
            map_still_open = scanner.map_still_open
    except Exception:
        raised = True
        raise
    finally:
        if (close_on_finish or raised) and map_still_open and not runtime.stopped:
            _close_map_safely(runtime)


def _frame_motion_mad(prev_bgr: Frame | None, curr_bgr: Frame) -> float:
    """估算 3D 画面中段静态世界帧间位移（MAD），用于短距直行探海防卡阻早停。"""
    if prev_bgr is None or prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1 = int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.72))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _shortest_signed_angle_deg(target_deg: float, current_deg: float) -> float:
    """计算从 `current_deg` 转到 `target_deg` 的最短有符号角度差 `[-180, +180)`（正值向右转）。"""
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def _resolve_yaw_px_per_deg(px_per_deg: float | None) -> float:
    """校验可选水平灵敏度标定值，无效时回退默认 `YAW_PX_PER_DEG`（8.0）。"""
    if px_per_deg is not None and math.isfinite(px_per_deg) and px_per_deg > 0.0:
        return float(px_per_deg)
    return YAW_PX_PER_DEG


def _walk_toward_map_bearing(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    delta_deg: float,
    coast_visible_fn: Callable[[Frame], bool],
    max_walk_s: float = DIRECT_WALK_MAX_S,
    step_s: float = DIRECT_WALK_STEP_S,
    px_per_deg: float | None = None,
) -> bool:
    """按地图计算的最短角度差转向最近外海并执行有界直行探海（双帧见海停步 + 帧间 MAD 防卡阻）。"""
    eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
    rem_dx = int(round(float(delta_deg) * eff_px_per_deg))
    while rem_dx != 0 and not runtime.stopped:
        chunk = max(-240, min(240, rem_dx))
        relative_camera(runtime.controller, chunk, 0)
        rem_dx -= chunk
        runtime.sleep(0.06)
    if runtime.stopped:
        return False

    fwd_b = adapter.bindings.get("forward")
    if fwd_b is None:
        return False

    max_steps = max(1, int(round(max(0.5, float(max_walk_s)) / max(0.05, float(step_s)))))
    prev_f = runtime.capture()
    if coast_visible_fn(prev_f):
        return True
    stall_ticks = 0
    adapter._down(fwd_b)
    try:
        for _ in range(max_steps):
            if runtime.stopped:
                return False
            runtime.sleep(step_s)
            if runtime.stopped:
                return False
            cur_f = runtime.capture()
            if cur_f.size == 0:
                continue
            if coast_visible_fn(cur_f):
                return True
            mad = _frame_motion_mad(prev_f, cur_f)
            prev_f = cur_f
            if mad < DIRECT_WALK_STALL_MAD_MIN:
                stall_ticks += 1
                if stall_ticks >= DIRECT_WALK_STALL_TICKS:
                    return False
            else:
                stall_ticks = 0
    finally:
        try:
            if not runtime.stopped:
                adapter._up(fwd_b)
        finally:
            adapter.release()
    return False


def _format_coast_note(bearing: _MapCoastBearing | None, *, allow_npc_fallback: bool) -> str:
    if bearing is not None:
        return (
            f"，最近环海位于{bearing['direction_cn']}侧"
            f"（方位 {bearing['bearing_deg']:.0f}°，距 {bearing['distance_px']:.0f}px）"
        )
    if allow_npc_fallback:
        return "，当前视口暂未见外海边缘，回退 NPC 海岸追踪"
    return "，当前视口暂未见外海边缘，已关闭友邻追踪回退并改走本地找海"


def _scan_arrival_ocean_side(
    runtime: Runtime,
    *,
    ocean_fn: Callable[[Frame], Frame],
    bearing: _MapCoastBearing | None,
    delta_deg: float | None,
    px_per_deg: float | None,
    horizontal_scale: float = 1.0,
) -> str | None:
    """压回最俯视视角并按最近外海方位优先方向做满圈（12 步 ≈ 360°）扫海，命中即提前返回。"""
    from obsyc.agent.coastal_vision import detect_ocean_side, extend_ocean_with_surf

    for _ in range(5):
        if runtime.stopped:
            return None
        relative_camera(runtime.controller, 0, 180)
        runtime.sleep(0.06)
    eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
    # 按 30°/步换算水平像素并钳制在 relative_camera 安全步幅内（默认 8.0 -> 240px）。
    step_mag = max(120, min(280, int(round((360.0 / float(ARRIVAL_SCAN_STEPS)) * eff_px_per_deg))))
    if delta_deg is not None:
        scan_step_dx = step_mag if delta_deg >= 0.0 else -step_mag
    elif bearing is not None:
        scan_step_dx = -step_mag if bearing["direction"] in ("west", "north") else step_mag
    else:
        scan_step_dx = step_mag
    for idx in range(ARRIVAL_SCAN_STEPS):
        if runtime.stopped:
            return None
        chk = runtime.capture()
        if chk.size > 0:
            raw_oc = ocean_fn(chk)
            eff_oc = (
                extend_ocean_with_surf(chk, raw_oc, **_hs_kwargs(horizontal_scale))
                if chk.ndim == 3 and raw_oc.shape == chk.shape[:2]
                else raw_oc
            )
            side = detect_ocean_side(chk, ocean_mask=eff_oc)
            if side in ("left", "right"):
                return side
        if idx < ARRIVAL_SCAN_STEPS - 1:
            relative_camera(runtime.controller, scan_step_dx, 0)
            runtime.sleep(0.08)
    return None


def _navigate_npc_coast_fallback(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    label: str,
    target_npc: str,
    timeout_s: float,
    ocean_fn: Callable[[Frame], Frame],
    horizontal_scale: float = 1.0,
) -> bool:
    """在已开启友邻追踪标后执行导航返海；捕获 `NavigationError` 并始终释放输入。"""
    coast_visible = make_coast_visible_checker(ocean_fn, **_hs_kwargs(horizontal_scale))
    try:
        return bool(
            _bn.BeaconNavigator(runtime).navigate_to(
                target_npc, timeout_s=timeout_s, arrival_check_fn=coast_visible
            )
        )
    except NavigationError as exc:
        runtime.log(f"【{label}】地图返海寻路中断（{exc}），回退本地探海。", detail=True)
        return False
    finally:
        adapter.release()


def return_to_coast_via_map(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    player_name: str | None = None,
    segment_fn: Callable[[Frame], Frame] | None = None,
    label: str = "海岸巡逻自动钓鱼",
    target_npc: str = "艾莎莎尼",
    allow_npc_fallback: bool = False,
    timeout_s: float = 65.0,
    max_swipes: int = 16,
    px_per_deg: float | None = None,
) -> tuple[str | None, bool, str | None]:
    """多环滑图定位 + 360° 环海就近直行返海（默认关闭友邻追踪回退，避免 NPC 位于内陆时误带偏），结束必安全关图。"""
    from obsyc.agent.coastal_vision import segment_open_ocean

    adapter.release()
    map_open = False
    tracking_started = False
    updated_name: str | None = player_name
    seg_call: Callable[[Frame], Frame] = (
        segment_fn
        if segment_fn is not None
        else (lambda f: segment_open_ocean(f, **_hs_kwargs(horizontal_scale_of(runtime))))
    )

    try:
        loc = locate_player_on_map_4way(runtime, player_name=player_name, max_swipes=max_swipes, close_on_finish=False)
        map_open = loc["map_open"]
        updated_name = loc["player_name"] or player_name
        if runtime.stopped:
            return (None, False, updated_name)
        if loc["reason"] == "star_sea":
            runtime.log(f"【{label}】检测到当前位于星海航行岛，跳过主星球 M 地图返海。", detail=True)
            return (None, False, updated_name)

        bearing: _MapCoastBearing | None = None
        heading_deg: float | None = None
        delta_deg: float | None = None
        arrived = False

        loc_xy = loc["xy"]
        if loc["found"] and loc_xy is not None:
            lx, ly = loc_xy
            map_fr = loc["frame"]
            path_s = "→".join(_DIR_CN.get(d, d) for d in loc["swipes"]) or "当前视口"
            mode_cn = "昵称" if loc["mode"] == "name" else "朝向箭头"
            if map_fr is not None:
                hs_fr = horizontal_scale_of(runtime)
                bearing = find_nearest_map_coast_bearing(map_fr, (lx, ly), horizontal_scale=hs_fr)
                heading_deg = estimate_map_player_heading_deg(map_fr, (lx, ly), horizontal_scale=hs_fr)
            if bearing is not None and heading_deg is not None:
                delta_deg = _shortest_signed_angle_deg(bearing["bearing_deg"], heading_deg)
            coast_note = _format_coast_note(bearing, allow_npc_fallback=allow_npc_fallback)

            # 同屏已见 360° 外海且测出当前朝向角：优先直接关图转向就近直行返海，无需跨岛开信标。
            # 关闭 NPC 回退时不再受 260px 距离上限限制，只要视口可见外海边缘即按真实方位直行探海。
            if (
                bearing is not None
                and heading_deg is not None
                and delta_deg is not None
                and ((not allow_npc_fallback) or float(bearing["distance_px"]) <= NEAR_COAST_DIRECT_MAX_PX)
            ):
                runtime.log(
                    f"【{label}】M 地图已通过{mode_cn}定位角色（({lx:.0f}, {ly:.0f})，路径：{path_s}{coast_note}，"
                    f"当前朝向 {heading_deg:.0f}°，转向 {delta_deg:+.0f}°），优先就近直行返回海岸。"
                )
                closed_ok = True
                if map_open:
                    closed_ok = _close_map_safely(runtime)
                    map_open = not closed_ok
                if closed_ok:
                    arrived = _walk_toward_map_bearing(
                        runtime,
                        adapter,
                        delta_deg=delta_deg,
                        coast_visible_fn=make_coast_visible_checker(seg_call, **_hs_kwargs(horizontal_scale_of(runtime))),
                        max_walk_s=min(DIRECT_WALK_MAX_S, max(1.0, float(timeout_s))),
                        px_per_deg=px_per_deg,
                    )
                if runtime.stopped:
                    return (None, False, updated_name)
                if not arrived:
                    miss_tail = f"回退追踪「{target_npc}」返回海边" if allow_npc_fallback else "改走本地原地找海"
                    runtime.log(f"【{label}】就近直行探海受阻或未见近岸海面，{miss_tail}。", detail=True)
            elif allow_npc_fallback:
                runtime.log(
                    f"【{label}】M 地图已通过{mode_cn}定位角色（({lx:.0f}, {ly:.0f})，路径：{path_s}{coast_note}），"
                    f"复用当前地图追踪「{target_npc}」返回海边。"
                )
            else:
                runtime.log(
                    f"【{label}】M 地图已通过{mode_cn}定位角色（({lx:.0f}, {ly:.0f})，路径：{path_s}{coast_note}）。",
                    detail=True,
                )
        else:
            miss_tail = f"直接追踪「{target_npc}」返回海边" if allow_npc_fallback else "跳过友邻追踪并改走本地找海"
            runtime.log(f"【{label}】M 地图多环扫描未命中角色（{loc['reason']}），{miss_tail}。", detail=True)

        if not arrived:
            if not allow_npc_fallback:
                return (None, False, updated_name)
            # 未见同屏近海时直接复用已打开的 M 地图启动追踪；若刚做过直行探海则由 start_map_tracking 重开。
            # 必须在进入导航前同步提交外层状态，确保任意非 NavigationError 异常也能取消追踪且不重复关图。
            tracking_started = bool(_bn.start_map_tracking(runtime, target_npc, map_already_open=map_open))
            if not tracking_started:
                return (None, False, updated_name)
            map_open = False
            arrived = _navigate_npc_coast_fallback(
                runtime,
                adapter,
                label=label,
                target_npc=target_npc,
                timeout_s=timeout_s,
                ocean_fn=seg_call,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )

        if not arrived or runtime.stopped:
            return (None, False, updated_name)

        side = _scan_arrival_ocean_side(
            runtime,
            ocean_fn=seg_call,
            bearing=bearing,
            delta_deg=delta_deg,
            px_per_deg=px_per_deg,
            **_hs_kwargs(horizontal_scale_of(runtime)),
        )
        return (side, side in ("left", "right"), updated_name)
    finally:
        adapter.release()
        if not runtime.stopped:
            if tracking_started:
                # 无论提前见海停步、到达、超时还是异常，必须取消追踪防止青色信标与左侧提示常驻整场钓鱼。
                try:
                    _bn.cancel_map_tracking(runtime, target_name=target_npc)
                except Exception:
                    pass
            elif map_open:
                try:
                    _close_map_safely(runtime)
                except Exception:
                    pass


__all__ = [
    "LOWER_COAST_CONFIRM_FRAMES",
    "LOWER_COAST_MIN_RATIO",
    "LOWER_COAST_START_FRAC",
    "MAP_OCR_ROI",
    "MAP_VIEWPORT_ROI",
    "NEAR_COAST_DIRECT_MAX_PX",
    "VIEWPORT_MOVE_MAD_MIN",
    "detect_map_player_arrow",
    "detect_offscreen_player_dir",
    "estimate_map_player_heading_deg",
    "find_nearest_map_coast_bearing",
    "is_star_sea_island",
    "locate_player_on_map_4way",
    "make_coast_visible_checker",
    "return_to_coast_via_map",
]
