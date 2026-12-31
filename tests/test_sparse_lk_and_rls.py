from __future__ import annotations

import math

import cv2
import numpy as np

from obsyc.agent.navigation.odometry import (
    MotionVerdict,
    OnlineSpeedEstimator,
    SparseLkMotionMonitor,
    VisualOdometry2D,
)


def _make_textured_canvas(h: int, w: int, seed: int = 42) -> np.ndarray:
    """生成带多尺度丰富角点的合成地面背景，便于精确光流/相位相关测试。"""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), (110, 135, 105), dtype=np.uint8)
    for _ in range(900):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        r = int(rng.integers(4, 16))
        color = tuple(int(v) for v in rng.integers(35, 230, size=3))
        if rng.random() < 0.5:
            cv2.circle(canvas, (cx, cy), r, color, -1)
        else:
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), color, -1)
    return cv2.GaussianBlur(canvas, (3, 3), 0.7)


def _shift_frame(img: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    h, w = img.shape[:2]
    mat = np.array([[1.0, 0.0, float(dx_px)], [0.0, 1.0, float(dy_px)]], dtype=np.float32)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def test_online_speed_estimator_converges_and_rejects_outliers() -> None:
    est = OnlineSpeedEstimator(initial_mps=2.9924, forgetting=0.85)
    true_v = 2.9008
    # 连续喂入 3 段无卡滞直行（6m / 12m / 18m）
    for dist in (6.0, 12.0, 18.0):
        accepted = est.update(dist, dist / true_v)
        assert accepted
    assert abs(est.speed_mps - true_v) < 0.015
    assert est.updates == 3

    # 撞墙离群段（3s 仅移动 0.45m -> 0.15 m/s）必须被拒收，不拉坏已收敛速度
    before = est.speed_mps
    assert not est.update(0.45, 3.0)
    assert not est.update(0.30, 0.10)  # 过短段同样拒收
    assert est.speed_mps == before
    assert est.updates == 3


def test_sparse_lk_static_idle_wall_stop_wall_slide_turn_grace_and_slope() -> None:
    base = _make_textured_canvas(720, 1280, seed=101)
    mon = SparseLkMotionMonitor(
        downsample=0.5,
        px_per_m_x_720p=175.0,
        px_per_m_z_720p=65.0,
        elev_z_coupling=2.8,
        expected_walk_mps=2.90,
        stop_confirm_frames=2,
        slide_confirm_frames=2,
    )

    # 1. 静止帧（即使在 ROI 外底部叠加强烈海浪噪声）必须零漂移 IDLE
    mon.reset(now_s=0.0, turn_loss_s=0.07)
    s0 = mon.observe(base, 0.0, cmd_right=0.0, cmd_fwd=0.0)
    assert s0.verdict == MotionVerdict.IDLE
    noisy = base.copy()
    noisy[int(720 * 0.85) :, :] = 240  # 底部海岸/UI 变动
    s1 = mon.observe(noisy, 0.10, cmd_right=0.0, cmd_fwd=0.0)
    assert s1.verdict == MotionVerdict.IDLE
    assert s1.d_right_m == 0.0 and s1.d_fwd_m == 0.0

    # 2. 转向宽限期内（grace = 0.25 + 0.15 = 0.40s）即使画面静止也不得误报 WALL_STOP
    mon.reset(now_s=1.0, turn_loss_s=0.25)
    mon.observe(base, 1.0, cmd_right=0.0, cmd_fwd=1.0)
    for t in (1.10, 1.20, 1.30):
        st = mon.observe(base, t, cmd_right=0.0, cmd_fwd=1.0)
        assert st.verdict == MotionVerdict.FREE

    # 3. 越过宽限期后连续 2 帧静止立即检出 WALL_STOP
    s_w1 = mon.observe(base, 1.50, cmd_right=0.0, cmd_fwd=1.0)
    s_w2 = mon.observe(base, 1.60, cmd_right=0.0, cmd_fwd=1.0)
    assert s_w1.verdict == MotionVerdict.FREE
    assert s_w2.verdict == MotionVerdict.WALL_STOP

    # 4. 正常直行前进（0.10s 前进 0.29m -> 720p 下地面向下漂移 +18.85 px）判定 FREE 且解耦坡度 delta_elev_m
    mon.reset(now_s=2.0, turn_loss_s=0.05)
    mon.observe(base, 2.0, cmd_right=0.0, cmd_fwd=1.0)
    f_fwd = _shift_frame(base, 0.0, 65.0 * 0.29)
    s_free = mon.observe(f_fwd, 2.10, cmd_right=0.0, cmd_fwd=1.0, delta_elev_m=0.0)
    assert s_free.verdict == MotionVerdict.FREE
    assert abs(s_free.d_fwd_m - 0.29) < 0.04

    # 同帧额外叠加 0.10m 上坡高程增量：扣除 elev_z_coupling * delta_elev_m = 0.28m
    mon.reset(now_s=3.0, turn_loss_s=0.05)
    mon.observe(base, 3.0, cmd_right=0.0, cmd_fwd=1.0)
    f_slope = _shift_frame(base, 0.0, 65.0 * (0.29 + 2.8 * 0.10))
    s_slope = mon.observe(f_slope, 3.10, cmd_right=0.0, cmd_fwd=1.0, delta_elev_m=0.10)
    assert abs(s_slope.d_fwd_m - 0.29) < 0.05

    # 5. 指令向前但地面主要沿横向滑移 -> 越过宽限期后检出 WALL_SLIDE
    mon.reset(now_s=4.0, turn_loss_s=0.05)
    f_cur = base
    mon.observe(f_cur, 4.0, cmd_right=0.0, cmd_fwd=1.0)
    verdicts = []
    for k in range(1, 7):
        f_cur = _shift_frame(f_cur, -175.0 * 0.16, 65.0 * 0.05)
        verdicts.append(mon.observe(f_cur, 4.0 + 0.10 * k, cmd_right=0.0, cmd_fwd=1.0).verdict)
    assert MotionVerdict.WALL_SLIDE in verdicts


def test_visual_odometry_odd_size_zero_half_pixel_bias() -> None:
    """验证奇数帧尺寸下相位相关已消除 -0.5 px 系统偏差。"""
    base = _make_textured_canvas(241, 321, seed=7)
    # 背景平移 (+4.0, -3.0) 对应相机/角色位移 (-4.0, +3.0)
    shifted = _shift_frame(base, 4.0, -3.0)
    vo = VisualOdometry2D(
        downsample=1.0,
        min_dt=0.0,
        px_to_pano_scale=1.0,
        player_box_ratio=None,
        outer_margin_ratio=0.05,
    )
    vo.step(base, 0.1)
    res = vo.step(shifted, 0.1)
    assert abs(res.dx - (-4.0)) < 0.25
    assert abs(res.dy - 3.0) < 0.25
