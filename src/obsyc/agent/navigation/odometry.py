"""统一的帧差位移、卡死计数、`FrameDiffOdometry` 与长基线 ORB 推进锚点判定。

收口原分散在 `beacon_nav._scene_motion`、`coastal_patrol.{update_progress_anchor,
should_skip_bypass_on_wall}` 以及 4 个 `action/*.py` 中的内联 `stall_ticks` 状态机。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from .models import MotionState

PROGRESS_ADVANCE_DY_PX = 90.0
BYPASS_ADVANCE_DY_PX = 145.0
PROGRESS_ESCAPE_WALK_S = 6.0
BYPASS_ESCAPE_WALK_S = 14.0
PROGRESS_HARD_STALL_WALK_S = 8.5
PROGRESS_HARD_STALL_MAX_DY_PX = 55.0
BYPASS_MIN_BREAKTHROUGH_DY_PX = 95.0

_DEFAULT_SCENE_STRIPS: tuple[tuple[int, int, int, int], ...] = (
    (240, 620, 60, 450),
    (240, 620, 830, 1220),
)


def scene_motion(
    prev: Frame | None,
    curr: Frame,
    *,
    exclude_mask_fn: Callable[[Frame], MaskBool] | None = None,
    strips: tuple[tuple[int, int, int, int], ...] = _DEFAULT_SCENE_STRIPS,
    min_valid_px: int = 3000,
) -> float:
    """测量角色左右两侧静态世界滚动速度；可通过 `exclude_mask_fn` 屏蔽海浪闪烁等动态区域。"""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    scores: list[float] = []
    for y0, y1, x0, x1 in strips:
        p_crop = prev[y0:y1, x0:x1]
        c_crop = curr[y0:y1, x0:x1]
        diff = cv2.absdiff(p_crop, c_crop).mean(axis=2)
        if exclude_mask_fn is not None:
            keep = ~exclude_mask_fn(c_crop)
            if int(np.count_nonzero(keep)) >= min_valid_px:
                scores.append(float(np.mean(diff[keep])))
            else:
                scores.append(float(np.mean(diff)))
        else:
            scores.append(float(np.mean(diff)))
    return float(sum(scores) / len(scores)) if scores else 99.0


class StallDetector:
    """统一的帧差卡死计数器，封装 `dt >= min_dt` 采样与 `motion < threshold` 连续拍计数。"""

    def __init__(
        self,
        *,
        min_dt: float = 0.40,
        threshold: float = 1.8,
        max_ticks: int = 5,
    ) -> None:
        self.min_dt = float(min_dt)
        self.threshold = float(threshold)
        self.max_ticks = int(max_ticks)
        self.ticks: int = 0
        self.prev_frame: Any | None = None
        self.prev_at: float = 0.0

    @property
    def is_stalled(self) -> bool:
        """当前连续低位移拍数是否达到上限。"""
        return self.ticks >= self.max_ticks

    def clear_frame(self) -> None:
        """仅丢弃上一参考帧，保留已累计的 `ticks`（对齐短暂停步稳帧后的行为）。"""
        self.prev_frame = None

    def reset(
        self,
        *,
        frame: Any | None = None,
        now: float | None = None,
        reset_ticks: bool = True,
    ) -> None:
        """重置参考帧、时间戳与可选 `ticks`。"""
        self.prev_frame = frame
        if now is not None:
            self.prev_at = float(now)
        if reset_ticks:
            self.ticks = 0

    def record(self, motion: float, *, threshold: float | None = None) -> bool:
        """直接记入一次已算出的位移值，返回是否触发 `ticks >= max_ticks`。"""
        limit = self.threshold if threshold is None else float(threshold)
        if float(motion) < limit:
            self.ticks += 1
        else:
            self.ticks = 0
        return self.ticks >= self.max_ticks

    def update_frame(
        self,
        frame: Any,
        now: float,
        motion_fn: Callable[[Any, Any], float],
        *,
        threshold: float | None = None,
    ) -> tuple[bool, float | None]:
        """按 `min_dt` 节流采样帧差并更新 `ticks`，返回 `(triggered, motion_or_None)`。"""
        if self.prev_frame is None:
            self.prev_frame = frame
            self.prev_at = float(now)
            return (False, None)
        if (float(now) - self.prev_at) < self.min_dt:
            return (False, None)
        motion = float(motion_fn(self.prev_frame, frame))
        self.prev_frame = frame
        self.prev_at = float(now)
        return (self.record(motion, threshold=threshold), motion)


class FrameDiffOdometry:
    """满足 `OdometryTracker` Protocol 的轻量帧差里程计。"""

    def __init__(
        self,
        *,
        min_dt: float = 0.40,
        stall_threshold: float = 1.8,
        sprint_stall_threshold: float | None = None,
        advance_threshold: float = 4.5,
        stall_ticks: int = 5,
        hard_stall_ticks: int = 8,
        motion_fn: Callable[[Any, Any], float] | None = None,
        exclude_mask_fn: Callable[[Frame], MaskBool] | None = None,
    ) -> None:
        self.min_dt = float(min_dt)
        self.stall_threshold = float(stall_threshold)
        self.sprint_stall_threshold = sprint_stall_threshold
        self.advance_threshold = float(advance_threshold)
        self.hard_stall_ticks = int(hard_stall_ticks)
        self._motion_fn = (
            (lambda prev, curr: scene_motion(prev, curr, exclude_mask_fn=exclude_mask_fn))
            if motion_fn is None
            else motion_fn
        )
        self._detector = StallDetector(
            min_dt=min_dt,
            threshold=stall_threshold,
            max_ticks=stall_ticks,
        )
        self._prev_frame: Any | None = None
        self._elapsed_dt: float = 0.0
        self._last_speed: float = 0.0

    @property
    def stall_ticks(self) -> int:
        return self._detector.ticks

    def step(self, frame: Any, dt: float, *, sprinting: bool = False) -> MotionState:
        """累计步长 `dt`，满 `min_dt` 时计算一次帧差速度与卡死状态。"""
        if self._prev_frame is None:
            self._prev_frame = frame
            self._elapsed_dt = 0.0
            return MotionState()

        self._elapsed_dt += max(0.0, float(dt))
        if self._elapsed_dt < self.min_dt:
            return MotionState(
                speed=self._last_speed,
                stalled=self._detector.is_stalled,
                hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
            )

        motion = float(self._motion_fn(self._prev_frame, frame))
        elapsed = self._elapsed_dt
        self._prev_frame = frame
        self._elapsed_dt = 0.0
        speed = (motion / elapsed) if elapsed > 0.0 else 0.0
        self._last_speed = speed
        eff_thresh = (
            float(self.sprint_stall_threshold)
            if (sprinting and self.sprint_stall_threshold is not None)
            else self.stall_threshold
        )
        stalled = self._detector.record(motion, threshold=eff_thresh)
        return MotionState(
            dx=0.0,
            dy=motion,
            speed=speed,
            stalled=stalled,
            hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
            advanced=(not stalled) and (motion >= self.advance_threshold),
        )

    def reset(self) -> None:
        """清空参考帧、累计时间与卡死计数。"""
        self._prev_frame = None
        self._elapsed_dt = 0.0
        self._last_speed = 0.0
        self._detector.reset()


def should_skip_bypass_on_wall(
    state: Any,
    curr_feat: Any,
    match_fn: Callable[[Any, Any], tuple[Any, ...]],
    *,
    min_breakthrough_dy_px: float = BYPASS_MIN_BREAKTHROUGH_DY_PX,
) -> bool:
    """第 1 阶绕障后若相对绕障起点 ORB 仍匹配且前进不足 `BYPASS_MIN_BREAKTHROUGH_DY_PX`（95px），直接掉头。"""
    if state.bypass_stage < 1 or state.bypass_anchor_feat is None or curr_feat is None:
        return False
    if getattr(curr_feat, "descriptors", None) is None:
        return False
    matched, _, dy_px, _, _ = match_fn(state.bypass_anchor_feat, curr_feat)
    return bool(matched and dy_px < min_breakthrough_dy_px)


def update_progress_anchor(
    state: Any,
    walk_time: float,
    curr_feat: Any,
    match_fn: Callable[[Any, Any], tuple[Any, ...]],
    *,
    stagnant_now: bool,
    has_history_window: bool = True,
    advance_dy_px: float = PROGRESS_ADVANCE_DY_PX,
    bypass_advance_dy_px: float = BYPASS_ADVANCE_DY_PX,
    escape_walk_s: float = PROGRESS_ESCAPE_WALK_S,
    bypass_escape_walk_s: float = BYPASS_ESCAPE_WALK_S,
    hard_stall_walk_s: float = PROGRESS_HARD_STALL_WALK_S,
    hard_stall_max_dy_px: float = PROGRESS_HARD_STALL_MAX_DY_PX,
    bypass_hard_stall_walk_s: float | None = None,
    skip_bypass_fn: Callable[[Any, Any, Callable[[Any, Any], tuple[Any, ...]]], bool] | None = None,
) -> tuple[bool, bool]:
    """用长基线 ORB 视觉里程计判定真实推进与原地滞留硬超时。

    返回 `(hard_stall, advanced)`：
    - `advanced=True`：实证已向前推进 >= `PROGRESS_ADVANCE_DY_PX`（或已形成完整 `>=2.4s` 历史窗口、
      无停滞且未贴靠 `bypass_anchor_feat` 离开旧视野 >= 6s），安全重置 `bypass_stage`、
      `bypass_anchor_feat` 与 `cancelled_streak`（彻底杜绝原地顶墙空跑或绕障后空窗误清零）。
    - `hard_stall=True`：相对锚点累计纯行走 >= 8.5s（若 `bypass_stage > 0` 且显式传入
      `bypass_hard_stall_walk_s`，按更短阈值提前早停）仍匹配原地且 `dy < 55px`，应跳过绕障直接 180° 折返。
    """
    if curr_feat is None or getattr(curr_feat, "descriptors", None) is None:
        return (False, False)
    if state.progress_anchor_feat is None:
        state.progress_anchor_feat = curr_feat
        state.progress_anchor_walk = walk_time
        return (False, False)

    dt_a = walk_time - state.progress_anchor_walk
    if dt_a < 1.2:
        return (False, False)

    matched, _, dy_px, _, _ = match_fn(state.progress_anchor_feat, curr_feat)
    if matched:
        req_dy = bypass_advance_dy_px if state.bypass_stage > 0 else advance_dy_px
        if dy_px >= req_dy:
            state.progress_anchor_feat = curr_feat
            state.progress_anchor_walk = walk_time
            state.bypass_stage = 0
            state.clean_walk_time = 0.0
            state.bypass_anchor_feat = None
            state.bypass_map_xy = None
            state.cancelled_streak = 0
            state.ping_pong_streak = 0
            return (False, True)
        eff_hard_stall_s = (
            min(hard_stall_walk_s, max(1.0, float(bypass_hard_stall_walk_s)))
            if (bypass_hard_stall_walk_s is not None and state.bypass_stage > 0)
            else hard_stall_walk_s
        )
        if dt_a >= eff_hard_stall_s and dy_px < hard_stall_max_dy_px:
            return (True, False)
        return (False, False)

    # 绕障/取消后前 2.4s 历史窗口尚未成型时绝不走失配刷新；
    # 当 `bypass_stage > 0` 时禁止 6s 失配逃逸清零绕障状态（第 1 阶横移/转向后旧锚点极易失配），
    # 仅在连续无停滞纯行走 >= 14.0s 且未贴靠 `bypass_anchor_feat` 时才允许兜底刷新。
    if not has_history_window or stagnant_now:
        return (False, False)
    skip_fn = should_skip_bypass_on_wall if skip_bypass_fn is None else skip_bypass_fn
    if state.bypass_stage > 0:
        if dt_a < bypass_escape_walk_s or skip_fn(state, curr_feat, match_fn):
            return (False, False)
    elif dt_a < escape_walk_s:
        return (False, False)
    state.progress_anchor_feat = curr_feat
    state.progress_anchor_walk = walk_time
    state.bypass_stage = 0
    state.clean_walk_time = 0.0
    state.bypass_anchor_feat = None
    state.bypass_map_xy = None
    state.cancelled_streak = 0
    state.ping_pong_streak = 0
    return (False, True)


class VisualOdometry2D:
    """俯视主画面 2D 平移视觉里程计（满足 `OdometryTracker` Protocol）。

    供导航流程在两次打开 M 地图之间衔接粗位姿：
    - 优先在屏蔽四周 HUD、中心 3D 角色框及可选动态水域（`exclude_mask_fn`）后的灰度图上
      运行 ORB + RANSAC 4-DOF 相似变换估移；低角点/平滑地面自动回退 Hann 窗 `phaseCorrelate`。
    - 符号约定：角色向右移动 `+dx` 时背景在画面中向左移动 `bg_dx = -dx`，故帧间位移取
      `(-bg_dx, -bg_dy) * px_to_pano_scale` 并累加到 `(self.x, self.y)`。
    """

    def __init__(
        self,
        *,
        px_to_pano_scale: float = 0.12,
        exclude_mask_fn: Callable[[Frame], MaskBool] | None = None,
        player_box_ratio: tuple[float, float, float, float] | None = (0.42, 0.36, 0.58, 0.68),
        outer_margin_ratio: float = 0.08,
        downsample: float = 0.5,
        min_dt: float = 0.05,
        stall_px_thresh: float = 1.5,
        stall_ticks: int = 5,
        hard_stall_ticks: int = 8,
        advance_px_thresh: float = 6.0,
        max_step_px: float = 180.0,
        nfeatures: int = 400,
    ) -> None:
        self.px_to_pano_scale = float(px_to_pano_scale)
        self._exclude_mask_fn = exclude_mask_fn
        self.player_box_ratio = player_box_ratio
        self.outer_margin_ratio = float(max(0.0, min(0.30, outer_margin_ratio)))
        self.downsample = float(max(0.25, min(1.0, downsample)))
        self.min_dt = float(max(0.0, min_dt))
        self.stall_px_thresh = float(max(0.0, stall_px_thresh))
        self.hard_stall_ticks = int(max(1, hard_stall_ticks))
        self.advance_px_thresh = float(max(0.0, advance_px_thresh))
        self.max_step_px = float(max(4.0, max_step_px))
        self._orb = cv2.ORB.create(nfeatures=int(max(64, nfeatures)))
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._detector = StallDetector(min_dt=min_dt, threshold=stall_px_thresh, max_ticks=stall_ticks)

        self.x: float = 0.0
        self.y: float = 0.0
        self.drift_px: float = 0.0
        self.last_method: str = "init"
        self.last_dtheta_deg: float = 0.0
        self.last_inliers: int = 0
        self.last_inlier_ratio: float = 0.0
        self.last_response: float = 0.0
        self.last_confidence: float = 0.0
        self.last_sampled: bool = False
        self._prev_gray: Frame | None = None
        self._prev_mask: Frame | None = None
        self._elapsed_dt: float = 0.0
        self._last_speed: float = 0.0
        self.horizontal_scale: float = 1.0

    def bind_horizontal_scale(self, horizontal_scale: float) -> None:
        """绑定当前采集帧的横向压缩比，21:9 下把帧内像素位移还原到参考尺度。"""
        try:
            hs = float(horizontal_scale)
        except (TypeError, ValueError):
            hs = 1.0
        self.horizontal_scale = min(1.0, max(0.4, hs))

    @property
    def pose(self) -> tuple[float, float]:
        """返回当前累计 `(x, y)` 偏移（已按 `px_to_pano_scale` 缩放）。"""
        return (self.x, self.y)

    @property
    def stall_ticks(self) -> int:
        return self._detector.ticks

    def set_pose(self, x: float, y: float, *, clear_drift: bool = True) -> None:
        """外部地图锚点校准后重置累计 `(x, y)`（可选清零漂移累计）。"""
        self.x = float(x)
        self.y = float(y)
        if clear_drift:
            self.drift_px = 0.0

    def _clear_last_obs(self) -> None:
        self.last_dtheta_deg = 0.0
        self.last_inliers = 0
        self.last_inlier_ratio = 0.0
        self.last_response = 0.0
        self.last_confidence = 0.0

    def reset(self) -> None:
        """清空参考帧、累计 `(x, y)`、漂移与卡死计数。"""
        self.x = 0.0
        self.y = 0.0
        self.drift_px = 0.0
        self.last_method = "init"
        self.last_sampled = False
        self._clear_last_obs()
        self._prev_gray = None
        self._prev_mask = None
        self._elapsed_dt = 0.0
        self._last_speed = 0.0
        self._detector.reset()

    def _prepare(self, frame: Any) -> tuple[Frame, Frame, float] | None:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return None
        fh, fw = frame.shape[:2]
        if min(fh, fw) < 24:
            return None
        scale = self.downsample if min(fh, fw) * self.downsample >= 24.0 else 1.0
        if scale < 0.999:
            sw, sh = max(24, int(round(fw * scale))), max(24, int(round(fh * scale)))
            work = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            eff_scale = sw / float(fw)
        else:
            work = frame
            eff_scale = 1.0
        gray = work if work.ndim == 2 else cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        gh, gw = gray.shape[:2]
        valid = np.zeros((gh, gw), dtype=np.uint8)
        mx = int(round(gw * self.outer_margin_ratio))
        my = int(round(gh * self.outer_margin_ratio))
        if gw - 2 * mx >= 12 and gh - 2 * my >= 12:
            valid[my : gh - my, mx : gw - mx] = 255
        else:
            valid[:, :] = 255
        if self.player_box_ratio is not None:
            px0, py0, px1, py1 = self.player_box_ratio
            ix0, ix1 = max(0, int(round(px0 * gw))), min(gw, int(round(px1 * gw)))
            iy0, iy1 = max(0, int(round(py0 * gh))), min(gh, int(round(py1 * gh)))
            if ix1 > ix0 and iy1 > iy0:
                valid[iy0:iy1, ix0:ix1] = 0
        if self._exclude_mask_fn is not None:
            excl = self._exclude_mask_fn(work)
            if isinstance(excl, np.ndarray) and excl.shape[:2] == (gh, gw):
                keep_cand = valid.copy()
                keep_cand[excl > 0 if excl.dtype != np.bool_ else excl] = 0
                if int(np.count_nonzero(keep_cand)) >= max(128, int(gh * gw * 0.08)):
                    valid = keep_cand
        return (gray, valid, eff_scale)

    def _estimate_bg_shift(
        self,
        prev_g: Frame,
        prev_m: Frame,
        curr_g: Frame,
        curr_m: Frame,
    ) -> tuple[bool, float, float, str]:
        gh, gw = prev_g.shape[:2]
        self._clear_last_obs()
        kp1, des1 = self._orb.detectAndCompute(prev_g, prev_m)
        kp2, des2 = self._orb.detectAndCompute(curr_g, curr_m)
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            good = [
                m
                for pair in self._bf.knnMatch(des1, des2, k=2)
                if len(pair) == 2
                for m, n in (pair,)
                if m.distance < 0.78 * n.distance
            ]
            if len(good) >= 8:
                src = np.asarray([kp1[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
                dst = np.asarray([kp2[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
                mat, inliers = cv2.estimateAffinePartial2D(
                    src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=1000, confidence=0.99
                )
                if mat is not None and inliers is not None:
                    n_in = int(np.count_nonzero(inliers))
                    in_ratio = n_in / float(len(good))
                    sc = float(math.hypot(mat[0, 0], mat[1, 0]))
                    ang = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
                    if n_in >= 8 and in_ratio >= 0.25 and abs(ang) <= 12.0 and 0.90 <= sc <= 1.10:
                        cx, cy = gw * 0.5, gh * 0.5
                        tx = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2] - cx)
                        ty = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2] - cy)
                        if math.isfinite(tx) and math.isfinite(ty):
                            # 图像坐标系 y 向下：ang>0 为背景顺时针转（即相机逆时针左转）。
                            self.last_dtheta_deg = float(ang)
                            self.last_inliers = n_in
                            self.last_inlier_ratio = float(in_ratio)
                            self.last_response = 0.0
                            c_in = min(1.0, max(0.0, (n_in - 6.0) / 34.0))
                            c_ratio = min(1.0, max(0.0, (in_ratio - 0.20) / 0.55))
                            self.last_confidence = float(max(0.0, min(1.0, 0.55 * c_in + 0.45 * c_ratio)))
                            return (True, tx, ty, "orb")

        # ORB 角点不足（平滑沙滩/草地）时回退 Hann 窗 phaseCorrelate：
        # 先裁出有效区外接框再套 Hann 窗，并对内部屏蔽孔（中心角色框/水域）做羽化衰减，
        # 避免 `outer_margin` 硬矩形零边界阶跃把相位相关响应腰斩或锁死在 (0, 0)。
        both = (prev_m > 0) & (curr_m > 0)
        if int(np.count_nonzero(both)) < 64:
            return (False, 0.0, 0.0, "none")
        ys, xs = np.nonzero(both)
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) < 16 or (x1 - x0) < 16:
            return (False, 0.0, 0.0, "none")
        b_sub = both[y0:y1, x0:x1]
        pf = prev_g[y0:y1, x0:x1].astype(np.float32)
        cf = curr_g[y0:y1, x0:x1].astype(np.float32)
        p_vals, c_vals = pf[b_sub], cf[b_sub]
        if float(np.std(p_vals)) < 1.5 or float(np.std(c_vals)) < 1.5:
            return (False, 0.0, 0.0, "none")
        p_c = pf - float(np.mean(p_vals))
        c_c = cf - float(np.mean(c_vals))
        if np.all(b_sub):
            p_win, c_win = p_c, c_c
        else:
            soft = cv2.GaussianBlur(b_sub.astype(np.float32), (9, 9), sigmaX=2.2)
            soft = np.where(b_sub, soft, 0.0).astype(np.float32)
            p_win = (p_c * soft).astype(np.float32)
            c_win = (c_c * soft).astype(np.float32)
        hann = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(p_win, c_win, hann)
        if cv2.getOptimalDFTSize(x1 - x0) % 2 == 1:
            sx -= 0.5
        if cv2.getOptimalDFTSize(y1 - y0) % 2 == 1:
            sy -= 0.5
        if math.isfinite(sx) and math.isfinite(sy) and resp >= 0.18:
            self.last_response = float(resp)
            # 相位相关无旋转估计且易受重复纹理影响，置信度上限略低于高内点 ORB。
            self.last_confidence = float(max(0.0, min(0.75, (float(resp) - 0.16) / 0.58)))
            return (True, float(sx), float(sy), "phase")
        return (False, 0.0, 0.0, "none")

    def step(self, frame: Any, dt: float, *, sprinting: bool = False) -> MotionState:
        """估测相对上一采样帧的 2D 位移并更新 `(self.x, self.y)` 与卡死状态。"""
        del sprinting
        self.last_sampled = False
        prep = self._prepare(frame)
        if prep is None:
            self.last_method = "none"
            self._clear_last_obs()
            return MotionState(
                stalled=self._detector.is_stalled,
                hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
            )
        curr_g, curr_m, eff_scale = prep
        if self._prev_gray is None or self._prev_mask is None or self._prev_gray.shape != curr_g.shape:
            self._prev_gray = curr_g
            self._prev_mask = curr_m
            self._elapsed_dt = 0.0
            self.last_method = "init"
            self._clear_last_obs()
            return MotionState()

        self._elapsed_dt += max(0.0, float(dt))
        if self._elapsed_dt < self.min_dt:
            return MotionState(
                speed=self._last_speed,
                stalled=self._detector.is_stalled,
                hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
            )

        ok, bg_dx_s, bg_dy_s, method = self._estimate_bg_shift(
            self._prev_gray, self._prev_mask, curr_g, curr_m
        )
        elapsed = self._elapsed_dt
        self._prev_gray = curr_g
        self._prev_mask = curr_m
        self._elapsed_dt = 0.0

        self.last_sampled = True
        inv_s = 1.0 / max(1e-6, eff_scale)
        hs = min(1.0, max(0.4, float(self.horizontal_scale)))
        # 21:9 归一化帧横向被压扁，帧内 x 位移只等于参考像素的 hs 倍。
        raw_dx = (-bg_dx_s * inv_s / hs) if ok else 0.0
        raw_dy = -bg_dy_s * inv_s if ok else 0.0
        raw_mag = float(math.hypot(raw_dx, raw_dy))
        if (not ok) or raw_mag > self.max_step_px:
            # 低纹理雪地/沙滩/水面失配或超限跳变严禁调用 _detector.record(0.0)，防止 1.2s 内误累加为 hard_stalled。
            self.last_method = "none"
            self._clear_last_obs()
            self._last_speed = 0.0
            return MotionState(
                dx=0.0,
                dy=0.0,
                speed=0.0,
                stalled=self._detector.is_stalled,
                hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
                advanced=False,
            )

        self.last_method = method
        dx_out = raw_dx * self.px_to_pano_scale
        dy_out = raw_dy * self.px_to_pano_scale
        self.x += dx_out
        self.y += dy_out
        step_out = float(math.hypot(dx_out, dy_out))
        self.drift_px += step_out
        speed = (step_out / elapsed) if elapsed > 0.0 else 0.0
        self._last_speed = speed
        stalled = self._detector.record(raw_mag)
        return MotionState(
            dx=dx_out,
            dy=dy_out,
            speed=speed,
            stalled=stalled,
            hard_stalled=self._detector.ticks >= self.hard_stall_ticks,
            advanced=(not stalled) and (raw_mag >= self.advance_px_thresh),
        )


class MotionVerdict(StrEnum):
    """基于稀疏金字塔光流的实时有效位移物理状态裁决。"""

    IDLE = "idle"
    FREE = "free"
    WALL_STOP = "wall_stop"
    WALL_SLIDE = "wall_slide"
    LOW_TEXTURE = "low_texture"


@dataclass(frozen=True)
class LkMotionSample:
    """单帧双向稀疏 Pyr-LK 有效位移观测结果（世界/相机公制米）。"""

    d_right_m: float
    d_fwd_m: float
    v_fwd_mps: float
    v_lat_mps: float
    eta_fwd: float
    eta_lat: float
    observability: float
    inliers: int
    verdict: MotionVerdict


class OnlineSpeedEstimator:
    """带遗忘因子的一维递归最小二乘（RLS）在线步速自标定器。

    无需硬编码机台/版本步速：每次完成无卡滞直行段或 M 图锚定对后，传入 `(actual_m, effective_hold_s)`，
    在物理合理区间内平滑收敛至当前客户端的真实稳态步行速度（实机 OLS 证实在消除 ~3% 常数偏置后
    21m 开环噪声底可收敛至 ~3.7 cm）。
    """

    def __init__(
        self,
        initial_mps: float = 2.901,
        *,
        forgetting: float = 0.85,
        min_mps: float = 1.80,
        max_mps: float = 4.20,
        min_distance_m: float = 0.80,
        min_hold_s: float = 0.25,
        max_rel_residual: float = 0.30,
    ) -> None:
        self._speed = float(max(min_mps, min(max_mps, initial_mps)))
        self._forgetting = float(max(0.5, min(0.99, forgetting)))
        self._min_mps = float(min_mps)
        self._max_mps = float(max_mps)
        self._min_dist = float(min_distance_m)
        self._min_hold = float(min_hold_s)
        self._max_rel = float(max_rel_residual)
        # 初始先验方差对应约 1.5 次有效样本权重，使首段干净直行即可显著纠偏又不过拟合噪声。
        self._p = 1.0 / 1.5
        self.updates: int = 0

    @property
    def speed_mps(self) -> float:
        return self._speed

    def update(self, actual_m: float, effective_hold_s: float) -> bool:
        """融合一次干净直行观测，返回是否采纳更新。"""
        dist = float(actual_m)
        dt = float(effective_hold_s)
        if not (math.isfinite(dist) and math.isfinite(dt)) or dist < self._min_dist or dt < self._min_hold:
            return False
        obs_v = dist / dt
        if not (self._min_mps <= obs_v <= self._max_mps):
            return False
        if abs(obs_v - self._speed) / max(1e-6, self._speed) > self._max_rel:
            return False
        # 1D RLS：按行驶时长加权，长直段信噪比更高，权重更大。
        w = min(4.0, max(0.5, dt))
        p_pred = self._p / self._forgetting
        k_gain = (p_pred * w) / (1.0 + p_pred * w)
        self._speed = float(max(self._min_mps, min(self._max_mps, self._speed + k_gain * (obs_v - self._speed))))
        self._p = (1.0 - k_gain) * p_pred
        self.updates += 1
        return True


class SparseLkMotionMonitor:
    """0.5× 原生图双向 3 层金字塔稀疏 LK 有效位移监督器（零黑边、零混叠、~3–4 ms/帧）。

    P1-B 实机对照结论：
    - 相对 `scene_motion` 标量 MAD（静止海浪高达 15.1、顶墙 1.6s 漏检），本监督器原地零飘 `0.000 m`、
      顶墙 `WallStop` 检出 ~250 ms、斜蹭 `WallSlide` 检出 ~420 ms；
    - 内置动态转向宽限窗（`grace_s = turn_loss_s + 0.15`）消除 90°/180° 转身动画期间的误报；
    - 支持传入 `NVDB` 高程增量 `delta_elev_m` 扣除第三人称相机随坡度升降引入的纵向表观耦合。
    """

    def __init__(
        self,
        *,
        downsample: float = 0.5,
        px_per_m_x_720p: float = 175.0,
        px_per_m_z_720p: float = 65.0,
        elev_z_coupling: float = 2.8,
        expected_walk_mps: float = 2.90,
        stop_confirm_frames: int = 2,
        slide_confirm_frames: int = 2,
        fb_max_px: float = 1.2,
        static_deadband_m: float = 0.002,
    ) -> None:
        self.downsample = float(max(0.25, min(1.0, downsample)))
        self.px_per_m_x_720p = float(max(20.0, px_per_m_x_720p))
        self.px_per_m_z_720p = float(max(15.0, px_per_m_z_720p))
        self.elev_z_coupling = float(elev_z_coupling)
        self.expected_walk_mps = float(max(0.5, expected_walk_mps))
        self.stop_confirm_frames = max(1, int(stop_confirm_frames))
        self.slide_confirm_frames = max(1, int(slide_confirm_frames))
        self.fb_max_px = float(max(0.4, fb_max_px))
        self.static_deadband_m = float(max(0.0, static_deadband_m))

        self._prev_gray: Frame | None = None
        self._prev_ts: float = 0.0
        self._mask_shape: tuple[int, int] | None = None
        self._mask: Frame | None = None
        self._stop_streak: int = 0
        self._slide_streak: int = 0
        self._cmd_start_ts: float = 0.0
        self._grace_s: float = 0.22

    def reset(self, *, now_s: float = 0.0, turn_loss_s: float = 0.07) -> None:
        """切换新运动段或转向后重置参考帧与动态宽限窗（`turn_loss_s + 0.15 s`）。"""
        self._prev_gray = None
        self._prev_ts = float(now_s)
        self._stop_streak = 0
        self._slide_streak = 0
        self._cmd_start_ts = float(now_s)
        self._grace_s = max(0.18, float(turn_loss_s) + 0.15)

    def _get_ground_mask(self, h: int, w: int) -> Frame:
        if self._mask is not None and self._mask_shape == (h, w):
            return self._mask
        m = np.zeros((h, w), dtype=np.uint8)
        m[int(round(h * 0.35)) : int(round(h * 0.82)), int(round(w * 0.11)) : int(round(w * 0.89))] = 255
        cv2.ellipse(
            m,
            (w // 2, int(round(h * 0.56))),
            (max(8, int(round(w * 0.095))), max(8, int(round(h * 0.175)))),
            0.0,
            0.0,
            360.0,
            (0,),
            -1,
        )
        self._mask = m
        self._mask_shape = (h, w)
        return m

    def _prepare_gray(self, bgr: Frame) -> Frame:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        if self.downsample < 0.999:
            nh = max(64, int(round(gray.shape[0] * self.downsample)))
            nw = max(64, int(round(gray.shape[1] * self.downsample)))
            gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        return gray

    def observe(
        self,
        frame_bgr: Frame,
        now_s: float,
        *,
        cmd_right: float = 0.0,
        cmd_fwd: float = 0.0,
        delta_elev_m: float = 0.0,
        expected_speed_mps: float | None = None,
    ) -> LkMotionSample:
        """消费一帧实况画面并输出公制位移与 `FREE / IDLE / WALL_STOP / WALL_SLIDE / LOW_TEXTURE` 裁决。"""
        gray = self._prepare_gray(frame_bgr)
        now = float(now_s)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_ts = now
            if self._cmd_start_ts <= 0.0:
                self._cmd_start_ts = now
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, MotionVerdict.IDLE)

        dt = max(1e-3, now - self._prev_ts)
        h, w = int(gray.shape[0]), int(gray.shape[1])
        mask = self._get_ground_mask(h, w)
        prev_g = self._prev_gray
        self._prev_gray = gray
        self._prev_ts = now

        p1 = cv2.goodFeaturesToTrack(
            prev_g,
            maxCorners=75,
            qualityLevel=0.015,
            minDistance=max(6, int(round(16 * self.downsample))),
            mask=mask,
        )
        if p1 is None or len(p1) < 6:
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, MotionVerdict.LOW_TEXTURE)

        win = max(11, int(round(21 * self.downsample)) | 1)
        lk_win = (win, win)
        lk_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)
        lk_init: Any = None
        p2, st1, _ = cv2.calcOpticalFlowPyrLK(
            prev_g,
            gray,
            p1,
            lk_init,
            winSize=lk_win,
            maxLevel=3,
            criteria=lk_crit,
        )
        if p2 is None or st1 is None:
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, MotionVerdict.LOW_TEXTURE)
        p1b, st2, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            prev_g,
            p2,
            lk_init,
            winSize=lk_win,
            maxLevel=3,
            criteria=lk_crit,
        )
        if p1b is None or st2 is None:
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, MotionVerdict.LOW_TEXTURE)

        fb = np.linalg.norm(p1 - p1b, axis=2).ravel()
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_max_px * max(0.5, self.downsample))
        if int(ok.sum()) < 4:
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(ok.sum()), MotionVerdict.LOW_TEXTURE)

        pts1 = p1[ok].reshape(-1, 2)
        pts2 = p2[ok].reshape(-1, 2)
        flow = pts2 - pts1
        scale_res = float(h) / 720.0
        sx = max(10.0, self.px_per_m_x_720p * scale_res)
        sz = max(10.0, self.px_per_m_z_720p * scale_res)
        dx_m = -flow[:, 0] / sx
        dz_m = +flow[:, 1] / sz

        mx, mz = float(np.median(dx_m)), float(np.median(dz_m))
        err = np.hypot(dx_m - mx, dz_m - mz)
        mad = float(np.median(err))
        inliers = err <= max(0.02, 2.5 * mad)
        n_in = int(inliers.sum())
        if n_in < 4:
            return LkMotionSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, n_in, MotionVerdict.LOW_TEXTURE)

        d_right = float(np.median(dx_m[inliers]))
        d_fwd = float(np.median(dz_m[inliers])) - self.elev_z_coupling * float(delta_elev_m)
        if math.hypot(d_right, d_fwd) < self.static_deadband_m:
            d_right, d_fwd = 0.0, 0.0

        obs = min(1.0, float(n_in) / 28.0)
        cmd_norm = math.hypot(float(cmd_right), float(cmd_fwd))
        if cmd_norm < 0.1:
            self._stop_streak = 0
            self._slide_streak = 0
            return LkMotionSample(d_right, d_fwd, 0.0, 0.0, 0.0, 0.0, obs, n_in, MotionVerdict.IDLE)

        ux, uz = float(cmd_right) / cmd_norm, float(cmd_fwd) / cmd_norm
        vx, vz = d_right / dt, d_fwd / dt
        v_fwd = vx * ux + vz * uz
        v_lat = abs(vx * uz - vz * ux)
        v_exp = float(expected_speed_mps) if (expected_speed_mps is not None and expected_speed_mps > 0.2) else self.expected_walk_mps
        eta_fwd = v_fwd / v_exp
        eta_lat = v_lat / v_exp

        # 动态转向宽限期内只采集速度不判撞墙，消除 90°/180° 转身动画期误报。
        if (now - self._cmd_start_ts) < self._grace_s:
            return LkMotionSample(d_right, d_fwd, v_fwd, v_lat, eta_fwd, eta_lat, obs, n_in, MotionVerdict.FREE)

        if obs >= 0.15 and eta_fwd < 0.25 and eta_lat < 0.25:
            self._stop_streak += 1
            self._slide_streak = 0
        elif obs >= 0.15 and eta_lat >= 0.28 and eta_fwd < 0.65:
            self._slide_streak += 1
            self._stop_streak = 0
        else:
            self._stop_streak = 0
            self._slide_streak = 0

        if self._stop_streak >= self.stop_confirm_frames:
            verdict = MotionVerdict.WALL_STOP
        elif self._slide_streak >= self.slide_confirm_frames:
            verdict = MotionVerdict.WALL_SLIDE
        else:
            verdict = MotionVerdict.FREE
        return LkMotionSample(d_right, d_fwd, v_fwd, v_lat, eta_fwd, eta_lat, obs, n_in, verdict)
