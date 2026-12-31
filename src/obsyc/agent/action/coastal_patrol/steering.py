from __future__ import annotations

import math
import time as wall_time
import cv2
import numpy as np
from collections.abc import Callable
from typing import Any, TypedDict
from obsyc.agent.img_types import Frame
from obsyc.agent.coastal_ai import PierAbsent, PierObstacle
from obsyc.agent.coastal_vision import CoastalAdaptiveTracker, CoastlineState, Contour2DPlan
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.smooth_turn import SmoothTurnConfig


def _hs_kwargs(hs: float) -> dict[str, Any]:
    """Only forward the ultrawide kwarg when it applies (keeps 16:9 call signatures intact)."""
    return {"horizontal_scale": hs} if hs < 0.999 else {}


def _cancel_fish_cooldown_s(cancel_reason: str | None) -> float:
    """Return post-cancel patrol cooldown: fast rescan on transient reticle loss, walk past static misses."""
    if cancel_reason in ("no_reticle", "target_lost"):
        return 0.35
    if cancel_reason == "on_target_miss":
        return 1.5
    return 2.4


_VK_LSHIFT = 160
_LSHIFT_BINDING = Binding("key", _VK_LSHIFT)
_DEFAULT_SMOOTH_TURN_CONFIG = SmoothTurnConfig()
_SMOOTH_TURN_BACKOFF_S = _DEFAULT_SMOOTH_TURN_CONFIG.backoff_s


def _next_quick_stall_streak(
    walk_time: float,
    last_turnaround_walk: float,
    quick_stall_streak: int,
) -> int:
    """按 9s 纯步行窗口计算连续卡阻阶数（封顶 3），超窗归零。"""
    if (float(walk_time) - float(last_turnaround_walk)) <= 9.0:
        return min(3, int(quick_stall_streak) + 1)
    return 0


class _PxPerDegKwargs(TypedDict, total=False):
    px_per_deg: float


def _tracker_px_per_deg_kwargs(tracker: CoastalAdaptiveTracker) -> _PxPerDegKwargs:
    """仅当 tracker 存在有限正数 `px_per_deg` 时返回透传参数，保持调用签名兼容。"""
    if tracker.px_per_deg is None:
        return {}
    val = float(tracker.px_per_deg)
    if np.isfinite(val) and val > 0.0:
        return {"px_per_deg": val}
    return {}


def _safe_release_binding(adapter: ForegroundInput, bind: Binding) -> None:
    """优先走 `release_key` 无前置 focus/stop 校验松键，避免失焦或停止时跳过松键；非键盘绑定回退 `_up`。"""
    if bind.kind == "key":
        adapter.release_key(bind.code)
        return
    adapter._up(bind)


def _ahead_corridor_water_ratio(ocean_mask: Frame) -> float:
    """计算角色正前方行走走廊（相对 1280×720 的 `x=540..740, y=230..410`）内深海占比。"""
    if ocean_mask.ndim < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y0, y1 = int(round(h * 230.0 / 720.0)), int(round(h * 410.0 / 720.0))
    x0, x1 = int(round(w * 540.0 / 1280.0)), int(round(w * 740.0 / 1280.0))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[y0:y1, x0:x1] > 0))


def _curved_forward_progress_px(dy_px: float, dx_px: float, angle_deg: float) -> float:
    """按视角旋转半角还原弧线前行的真实前向位移，避免沿弯岸顺畅走弧线被误判为原地停滞。

    - 沿弯岸平滑转弯时，旧地面点会随视角旋转落到斜后方（`dy` 缩短而 `dx` 增大），沿半角投影可
      精确还原弧弦前向位移；
    - 顶着直墙斜滑或原地打转时，`angle_deg ≈ 0`（退化为纯 `dy_px`）或 `(dx, dy) ≈ (0, 0)`，
      保持对卡墙与原地摆动的原有灵敏度。
    """
    half_rad = math.radians(float(angle_deg)) * 0.5
    return float(dy_px) * math.cos(half_rad) - float(dx_px) * math.sin(half_rad)


def _ahead_horizon_ocean_ratio(ocean_mask: Frame) -> float:
    """计算画面顶部远海带（`y=0..30%, x=12%..88%`）内海面占比。

    在宽沙滩上若角色面朝大海站在干沙后方，巡逻中段可能完全看不到深海，但画面顶部仍清晰
    可见一条海面；据此可直接前迈贴回水线，而非先横向大角度乱转把海转出视野。
    """
    if ocean_mask.ndim < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y1 = int(round(h * 0.30))
    x0, x1 = int(round(w * 0.12)), int(round(w * 0.88))
    if y1 <= 0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[:y1, x0:x1] > 0))


def _safe_is_sprinting(frame: Frame, *, horizontal_scale: float = 1.0) -> bool:
    """复用 `beacon_nav._is_sprinting`，补齐空帧/小图尺寸边界保护。"""
    if frame.ndim != 3 or frame.size == 0:
        return False
    from obsyc.agent.navigation.beacon_nav import SPRINT_GLOW_ROI, _is_sprinting

    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame, horizontal_scale=horizontal_scale))


_VALID_PATROL_PROFILES = ("contour_2d", "contour_2d_walk", "current", "no_sprint", "v0118", "v0117")


def _normalize_patrol_profile(value: object) -> str:
    raw = str(value or "contour_2d").strip().lower()
    return raw if raw in _VALID_PATROL_PROFILES else "contour_2d"


def _should_patrol_sprint(
    *,
    walking: bool,
    err_x: float | None,
    ocean_ratio: float,
    ahead_corridor_ratio: float = 0.0,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    pier_seen_ticks: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_patrol_ticks: int = 3,
) -> bool:
    """判定海钓巡逻当前帧是否应开启无体力奔跑（直道收紧 `95 / 125 px` + 连续直道确认，弯道/正前方脚前深水提前降速）。"""
    if (
        (not walking)
        or has_fish_candidate
        or fish_confirm_streak > 0
        or pier_seen_ticks > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_ocean = 0.14 if currently_sprinting else 0.18
    if float(ocean_ratio) < min_ocean:
        return False
    max_corridor = 0.28 if currently_sprinting else 0.18
    if float(ahead_corridor_ratio) >= max_corridor:
        return False
    if (not currently_sprinting) and int(straight_patrol_ticks) < 3:
        return False
    if err_x is None:
        return True
    err_limit = 125.0 if currently_sprinting else 95.0
    return abs(float(err_x)) <= err_limit


def _patrol_steer_step(
    ocean_side: str,
    err_x: float,
    last_err_x: float,
) -> tuple[bool, bool, int]:
    """计算海岸巡逻转向动作：`(need_pivot, turning_seaward, dx)`。

    - 海岸线向海侧急弯拉远（`seaward_err > 165 px`）时提前停步原地转向海侧，防止继续前冲脱岸；
    - 持续同向过弯（`abs(err_x) >= 95 px` 且无来回摆动）时提高转向增益，显著收小弯道外摆弧度。
    """
    err = float(err_x)
    prev = float(last_err_x)
    seaward_err = -err if ocean_side == "left" else err
    turning_seaward = seaward_err > 165.0
    if turning_seaward or abs(err) > 215.0:
        dx = int(max(-260, min(260, round(err * 0.50))))
        return (True, turning_seaward, dx)
    if abs(err) <= 38.0:
        return (False, False, 0)
    if prev * err < 0.0 and abs(prev) < 180.0:
        gain = 0.20
        cap = 145
    elif abs(err) >= 95.0 and prev * err > 0.0:
        gain = 0.42
        cap = 165
    else:
        gain = 0.28
        cap = 145
    dx = int(max(-cap, min(cap, round(err * gain))))
    return (False, False, dx if abs(dx) >= 12 else 0)


def _contour_2d_steer_step(
    ocean_side: str,
    bearing_deg: float,
    last_bearing_deg: float,
) -> tuple[bool, bool, int]:
    """2D 等高线纯追踪转向律：返回 `(need_pivot, turning_seaward, dx)`。

    - 航向偏角 `|bearing| > 55°`（90° 内凹湾、急转尖峰或刚贴岸大角度回正）时原地平滑转向；
    - 常规及中急弯道（`<= 55°`）保持步行按真实几何夹角比例转向，持续同向过弯自动提升增益收紧贴岸半径。
    """
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    turning_seaward = (ocean_side == "left" and b < -55.0) or (ocean_side == "right" and b > 55.0)
    if abs(b) > 55.0:
        dx = int(max(-260, min(260, round(b * 4.5))))
        return (True, turning_seaward, dx)
    if abs(b) <= 5.5:
        return (False, False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain = 2.0
        cap = 155
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain = 3.6
        cap = 195
    else:
        gain = 2.6
        cap = 155
    dx = int(max(-cap, min(cap, round(b * gain))))
    return (False, False, dx if abs(dx) >= 12 else 0)


_INLAND_NUDGE_COOLDOWN_S: float = 20.0
_INLAND_NUDGE_MIN_OCEAN_RATIO: float = 0.12
_CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO: float = 0.14
_CONTOUR_2D_LAND_DEADEND_DIST_PX: float = 95.0
_PIER_RETURN_CLEAR_FOOT_MARGIN_PX: float = 40.0


def _is_pier_in_side_front(
    pier_state: PierObstacle,
    *,
    player_feet_y: float = 420.0,
) -> bool:
    """判定木码头是否仍位于角色侧前方区域（尚未完全甩到身后，不可立即向海收拢）。"""
    if isinstance(pier_state, PierAbsent):
        return False
    if pier_state.blocking_center:
        return True
    if pier_state.ahead_px >= 4000:
        return True
    if pier_state.side_front_px < 2000:
        return False
    return pier_state.pier_top_y < float(player_feet_y) + _PIER_RETURN_CLEAR_FOOT_MARGIN_PX


def _ocean_scan_ratio(
    frame: Frame,
    ocean_mask: Frame,
    *,
    exclude_top_frac: float = 0.0,
    filter_sky: bool = False,
) -> float:
    """计算原地扫海时的有效海面占比（微抬头远望时剔除顶部区域与高亮度浅天蓝，防止把天空误判为海面）。"""
    if ocean_mask.size == 0 or ocean_mask.ndim < 2:
        return 0.0
    oh, ow = int(ocean_mask.shape[0]), int(ocean_mask.shape[1])
    frac = max(0.0, min(0.95, float(exclude_top_frac)))
    y0 = int(round(oh * frac)) if frac > 0.0 else 0
    band = ocean_mask[y0:, :] > 0
    if band.size == 0:
        return 0.0
    if filter_sky and frame.ndim == 3 and frame.shape[2] >= 3:
        fy0 = int(round(int(frame.shape[0]) * frac)) if frac > 0.0 else 0
        bgr_band = frame[fy0:, :]
        if bgr_band.size > 0:
            if bgr_band.shape[:2] != band.shape:
                bgr_band = cv2.resize(bgr_band, (ow, band.shape[0]), interpolation=cv2.INTER_NEAREST)
            hsv_band = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2HSV)
            sky_like = (
                (hsv_band[:, :, 0] >= 92)
                & (hsv_band[:, :, 0] <= 122)
                & (hsv_band[:, :, 1] <= 115)
                & (hsv_band[:, :, 2] >= 210)
            )
            band = band & (~sky_like)
    return float(np.mean(band))


def _rewind_scan_steps(best_step: int, total_steps: int) -> int:
    """整圈扫描结束后，返回从末尾回退到 `best_step` 所需的精确反向步数（不依赖 DPI/每度像素数）。"""
    n = max(1, int(total_steps))
    clamped = max(1, min(n, int(best_step)))
    return n - clamped


def _pier_return_shoreline_reacquired(
    coast: CoastlineState,
    ocean_side: str,
    *,
    pier_in_side_front: bool,
    pier_total_px: int,
    lane_tol_px: float = 65.0,
) -> bool:
    """判定绕码头归岸段是否已回到可交回海岸巡逻的岸线位置。

    在晴天浅水透明区，深海分割掩码边界可能位于白浪线外侧 200~300 px，导致角色脚已贴浪时
    `steer_err_x` 仍大于 `lane_tol_px`。当木码头已彻底离开视野（`pier_total_px < 3500`）
    且深海占比已达 `>= 0.18` 时直接交回正常跟岸巡逻，避免继续顶着海边空气墙斜走。
    """
    if pier_in_side_front:
        return False
    if float(coast.front_ocean_ratio) >= 0.28:
        return True
    on_lane = (
        coast.steer_err_x is not None
        and (
            (ocean_side == "left" and float(coast.steer_err_x) >= -float(lane_tol_px))
            or (ocean_side == "right" and float(coast.steer_err_x) <= float(lane_tol_px))
        )
    )
    if float(coast.ocean_ratio) >= 0.14 and on_lane:
        return True
    return int(pier_total_px) < 3500 and float(coast.ocean_ratio) >= 0.18


def _select_inland_nudge_budget(
    *,
    use_contour_2d: bool,
    quick_stall_streak: int,
    ocean_ratio: float,
    walk_time: float,
    last_inland_nudge_walk: float,
    ahead_corridor_ratio: float,
    player_ocean_dist_px: float | None = None,
    cooldown_s: float = _INLAND_NUDGE_COOLDOWN_S,
) -> tuple[int, float]:
    """决定卡阻后是否允许内陆轻绕及其最大阶数与保海下限 `(max_stages, min_ocean_ratio)`。

    返回 `max_stages == 0` 表示直接跳过内陆轻绕、立刻触发平滑掉头：
    - 已有连续卡阻（`quick_stall_streak != 0`）或距上次轻绕不足 `20s` 步行时间时，
      不再原地反复轻绕，直接掉头（根治 2 级星球尽头反复轻绕死循环）；
    - 在 2D 等高线模式下，若前方走廊为陆地障碍（非浅滩尖角，且角色已离水线较远 `>= 95px`），
      直接判定为尽头崖壁/大块陆地障碍并掉头；即便贴水线轻碰也仅允许 1 阶轻绕并收紧保海护栏（`0.14`），
      绝不进入 2/3 阶深层内陆绕行。
    """
    if quick_stall_streak != 0 or (float(walk_time) - float(last_inland_nudge_walk)) < float(cooldown_s):
        return (0, _INLAND_NUDGE_MIN_OCEAN_RATIO)
    if use_contour_2d:
        if float(ocean_ratio) < _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO:
            return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
        solid_land_barrier = (
            float(ahead_corridor_ratio) < 0.15
            and player_ocean_dist_px is not None
            and float(player_ocean_dist_px) >= _CONTOUR_2D_LAND_DEADEND_DIST_PX
        )
        if solid_land_barrier:
            return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
        return (1, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
    if float(ocean_ratio) < 0.10:
        return (0, _INLAND_NUDGE_MIN_OCEAN_RATIO)
    return (3, _INLAND_NUDGE_MIN_OCEAN_RATIO)


def _should_contour_2d_sprint(
    *,
    walking: bool,
    plan: Contour2DPlan | None,
    ocean_ratio: float,
    ahead_corridor_ratio: float = 0.0,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_patrol_ticks: int = 5,
) -> bool:
    """2D 等高线模式智能奔跑控速：结合 280px 远处弯道前瞻角提前减速，仅在确认拉直的开阔岸道提速。"""
    if (
        (not walking)
        or plan is None
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_ocean = 0.14 if currently_sprinting else 0.18
    max_corridor = 0.28 if currently_sprinting else 0.18
    if float(ocean_ratio) < min_ocean or float(ahead_corridor_ratio) >= max_corridor:
        return False
    max_dist = 150.0 if currently_sprinting else 110.0
    if float(plan.dist_to_lane_px) > max_dist:
        return False
    max_bearing = 18.0 if currently_sprinting else 12.0
    max_preview = 25.0 if currently_sprinting else 18.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    if (not currently_sprinting) and int(straight_patrol_ticks) < 5:
        return False
    return True


def _apply_concave_bay_steering(
    ocean_side: str,
    err_x: float,
    *,
    front_ocean_ratio: float,
    ahead_x: float | None = None,
    side_x: float | None = None,
    ahead_corridor_ratio: float,
) -> float:
    """仅当脚前直行走廊真正被 90° 内凹深水挡死时原地向内陆过弯；常规斜对海面贴边保持流畅步行蹭边。"""
    inland_sign = 1.0 if ocean_side == "left" else -1.0
    inward_bend = 0.0
    if ahead_x is not None and side_x is not None:
        inward_bend = (float(ahead_x) - float(side_x)) * inland_sign
    fr = float(front_ocean_ratio)
    cor = float(ahead_corridor_ratio)
    if (cor >= 0.45 and fr >= 0.58) or (cor >= 0.35 and fr >= 0.58 and inward_bend >= 240.0):
        if err_x * inland_sign < 230.0:
            return inland_sign * max(abs(err_x), 230.0)
    if fr >= 0.68 and err_x * inland_sign < 145.0:
        # 与 v0.1.17 一致：远海铺满视野顶端时仅柔和向内陆轻偏（165px < 215px，保持步行不中断），
        # 允许角色维持约 15-18° 斜角紧贴水线蹭边过弯。
        return inland_sign * max(abs(err_x), 165.0)
    return err_x


def _ensure_patrol_sprint(
    runtime: Runtime,
    adapter: ForegroundInput,
    frame: Frame,
    *,
    now: float,
    last_toggle_at: float,
    want_sprint: bool,
    min_interval_s: float = 1.8,
    stop_debounce_s: float = 0.40,
    last_stop_at: float = -999.0,
    hold_s: float = 0.04,
    is_sprinting_fn: Callable[[Frame], bool] = _safe_is_sprinting,
    sleep_fn: Callable[[float], object] = wall_time.sleep,
) -> float:
    """按右下角金色冲刺光晕切换奔跑/步行。

    为什么 `min_interval_s`（1.8s）仅限制 `want_sprint=True`：
    若刹车（`want_sprint=False`）也受 1.8s 冷却阻塞，刚加速后紧接着遇鱼、码头、急弯、卡阻或丢海时
    停跑命令会被静默跳过；刹车仅保留独立 `stop_debounce_s`（0.40s）防抖，避免光晕渐隐期间二次按 Shift 反相开跑。
    """
    if runtime.stopped:
        return last_toggle_at
    if want_sprint:
        if (now - last_toggle_at) < min_interval_s:
            return last_toggle_at
    else:
        if (now - last_stop_at) < stop_debounce_s:
            return last_toggle_at

    if not adapter.foreground():
        return last_toggle_at
    if bool(is_sprinting_fn(frame)) == bool(want_sprint):
        return last_toggle_at

    sprint_b = adapter.bindings.get("sprint")
    bind = sprint_b if sprint_b.kind == "key" else _LSHIFT_BINDING
    vk = bind.code

    action_cn = "开启" if want_sprint else "退出"
    adapter._down(bind)
    try:
        sleep_fn(hold_s)
    finally:
        _safe_release_binding(adapter, bind)
    runtime.log(f"海岸巡逻自动{action_cn}奔跑（vk={vk}，前台）。", detail=True)
    return now


class _PatrolSprintSync:
    """带「同帧对象引用去重」的巡逻奔跑/刹车同步器，防止静态旧图跨耗时操作二次按 Shift 反相开跑。"""

    def __init__(self, runtime: Runtime, adapter: ForegroundInput) -> None:
        self._runtime = runtime
        self._adapter = adapter
        self._scale_aware_is_sprinting = lambda frame: _safe_is_sprinting(
            frame, horizontal_scale=getattr(self._runtime, "capture_horizontal_scale", 1.0)
        )
        self.last_toggle_at: float = -999.0
        self.last_stop_at: float = -999.0
        # 直接持有上次触发按键的帧对象引用并用 `is` 比较（绝不用 id()，防止 numpy 释放后地址复用）。
        self.last_toggled_frame: Frame | None = None

    def sync(
        self,
        cur_frame: Frame,
        cur_now: float,
        *,
        want: bool,
        min_interval_s: float = 1.8,
        is_sprinting_fn: Callable[[Frame], bool] = _safe_is_sprinting,
        sleep_fn: Callable[[float], object] = wall_time.sleep,
    ) -> bool:
        if cur_frame is self.last_toggled_frame:
            return False
        if is_sprinting_fn is _safe_is_sprinting:
            is_sprinting_fn = self._scale_aware_is_sprinting
        nxt = _ensure_patrol_sprint(
            self._runtime,
            self._adapter,
            cur_frame,
            now=cur_now,
            last_toggle_at=self.last_toggle_at,
            last_stop_at=self.last_stop_at,
            want_sprint=want,
            min_interval_s=min_interval_s,
            is_sprinting_fn=is_sprinting_fn,
            sleep_fn=sleep_fn,
        )
        if nxt != self.last_toggle_at:
            self.last_toggle_at = nxt
            self.last_toggled_frame = cur_frame
            if not want:
                self.last_stop_at = nxt
            return True
        return False

    def brake_live(
        self,
        cur_now: float,
        *,
        is_sprinting_fn: Callable[[Frame], bool] = _safe_is_sprinting,
        sleep_fn: Callable[[float], object] = wall_time.sleep,
    ) -> bool:
        """重新抓取实时画面并按需刹车，避免复用绕行/钓鱼前的过期旧截图。"""
        if self._runtime.stopped:
            return False
        if is_sprinting_fn is _safe_is_sprinting:
            is_sprinting_fn = self._scale_aware_is_sprinting
        fresh = self._runtime.capture()
        return self.sync(fresh, cur_now, want=False, is_sprinting_fn=is_sprinting_fn, sleep_fn=sleep_fn)
