"""离线验证 `odometry` 扩展属性与 `pose_fusion`（运动学、雪地降权、软锚定、在线 EMA、定向/螺旋纠偏）。"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from obsyc.agent.navigation.map_rectify import build_trapezoid_homography
from obsyc.agent.navigation.models import MotionState
from obsyc.agent.navigation.odometry import VisualOdometry2D
from obsyc.agent.navigation.pose_fusion import (
    PoseConfig,
    PoseEstimator2D,
    reprobe_player_on_map,
    rotate_camera_delta_to_north,
)


class _StubOdom:
    def __init__(
        self,
        motion: MotionState,
        *,
        method: str = "orb",
        confidence: float = 0.85,
        dtheta_deg: float = 0.0,
        sampled: bool = True,
    ) -> None:
        self._motion = motion
        self.last_method = method
        self.last_confidence = confidence
        self.last_dtheta_deg = dtheta_deg
        self.last_sampled = sampled
        self.pose_set: tuple[float, float] | None = None

    def step(self, frame, dt: float, *, sprinting: bool = False) -> MotionState:
        del frame, dt, sprinting
        return self._motion

    def set_pose(self, x: float, y: float, *, clear_drift: bool = True) -> None:
        del clear_drift
        self.pose_set = (x, y)


class _FakeHit:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeSession:
    def __init__(self, open_frame: np.ndarray | None) -> None:
        self._open_frame = open_frame
        self.closed = False

    @contextmanager
    def open(self, runtime):
        del runtime
        try:
            yield None if self._open_frame is None else self._open_frame.copy()
        finally:
            self.closed = True

    def is_visible(self, frame, *, runtime=None) -> bool:
        del runtime
        return frame is not None


class _FakeRuntime:
    def __init__(self, frames: list[np.ndarray], *, ocr_fn=None) -> None:
        self._frames = frames
        self._idx = 0
        self._ocr_fn = ocr_fn
        self.stopped = False
        self.swipes: list[tuple[int, int, int, int]] = []

    def capture(self) -> np.ndarray:
        fr = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx + 1 < len(self._frames):
            self._idx += 1
        return fr.copy()

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **kwargs) -> bool:
        del kwargs
        self.swipes.append((x1, y1, x2, y2))
        return True

    def ocr(self, *, roi=None, frame=None):
        return self._ocr_fn(roi=roi, frame=frame) if self._ocr_fn is not None else []


def _make_world(seed: int = 13, w: int = 1800, h: int = 900) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(90, 210, size=(h, w, 3), dtype=np.uint8), (5, 5), 1.2)
    for y in range(60, h - 40, 110):
        for x in range(60, w - 40, 130):
            col = (int((x * 3) % 180 + 40), int((y * 5) % 160 + 50), 120)
            cv2.rectangle(img, (x, y), (x + 28, y + 22), col, -1)
    return img


def _crop_720(world: np.ndarray, ox: int, oy: int, player_local_xy: tuple[int, int] | None = None) -> np.ndarray:
    fr = np.full((720, 1280, 3), (59, 64, 65), dtype=np.uint8)
    fr[72 : 72 + 398, 90 : 90 + 1120] = world[oy : oy + 398, ox : ox + 1120]
    if player_local_xy is not None:
        px, py = 90 + player_local_xy[0], 72 + player_local_xy[1]
        pts = np.array([[px, py + 12], [px - 18, py - 8], [px + 18, py - 8]], dtype=np.int32)
        cv2.fillConvexPoly(fr, pts, (118, 175, 255))
    return fr


class PoseFusionTests(unittest.TestCase):
    def test_odometry_exposes_confidence_and_rotation_without_breaking_step(self) -> None:
        rng = np.random.default_rng(5)
        scene = np.full((240, 320, 3), 210, dtype=np.uint8)
        for _ in range(120):
            cx, cy = int(rng.integers(20, 300)), int(rng.integers(20, 220))
            cv2.circle(scene, (cx, cy), int(rng.integers(3, 9)), (int(rng.integers(30, 180)),) * 3, -1)
        rot_m = cv2.getRotationMatrix2D((160.0, 120.0), -5.0, 1.0)  # 背景顺时针转 +5°
        rot_m[0, 2] -= 6.0
        rot_m[1, 2] += 4.0
        shifted = cv2.warpAffine(scene, rot_m, (320, 240), borderMode=cv2.BORDER_REFLECT)

        vo = VisualOdometry2D(downsample=1.0, min_dt=0.0, player_box_ratio=None, outer_margin_ratio=0.05)
        vo.step(scene, 0.1)
        self.assertEqual(vo.last_method, "init")
        self.assertEqual(vo.last_confidence, 0.0)

        st = vo.step(shifted, 0.2)
        self.assertIsInstance(st, MotionState)
        self.assertTrue(vo.last_sampled)
        self.assertEqual(vo.last_method, "orb")
        self.assertGreater(vo.last_inliers, 12)
        self.assertGreater(vo.last_confidence, 0.4)
        self.assertAlmostEqual(vo.last_dtheta_deg, 5.0, delta=1.5)

        # 纯白雪地低纹理帧：置信度归零，不输出伪旋转。
        snow = np.full((240, 320, 3), 245, dtype=np.uint8)
        vo.reset()
        vo.step(snow, 0.1)
        vo.step(snow, 0.2)
        self.assertEqual(vo.last_confidence, 0.0)
        self.assertEqual(vo.last_dtheta_deg, 0.0)

    def test_kinematics_rotation_four_quadrants_and_diagonal_norm(self) -> None:
        expected = [
            (0.0, (0.0, -20.0)),
            (90.0, (20.0, 0.0)),
            (180.0, (0.0, 20.0)),
            (270.0, (-20.0, 0.0)),
        ]
        for yaw, (ex, ey) in expected:
            est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=yaw, config=PoseConfig(v_walk_px_s=20.0))
            dx, dy, _ = est.predict_motion(1.0, move_forward=1.0)
            self.assertAlmostEqual(dx, ex, places=4)
            self.assertAlmostEqual(dy, ey, places=4)

        # W+D 对角移动归一化，步长等于 v_walk * dt 而非 sqrt(2) 倍。
        est_d = PoseEstimator2D(x=0.0, y=0.0, yaw_deg=0.0, config=PoseConfig(v_walk_px_s=20.0))
        dx, dy, _ = est_d.predict_motion(1.0, move_forward=1.0, move_right=1.0)
        self.assertAlmostEqual(math.hypot(dx, dy), 20.0, places=4)
        self.assertGreater(dx, 0.0)
        self.assertLess(dy, 0.0)
        self.assertEqual(rotate_camera_delta_to_north(10.0, 0.0, 90.0)[0], 10.0)

        # dx_mouse > 0 顺时针右转（与 beacon_nav 一致）。
        est_d.predict_motion(0.0, dx_mouse=100.0)
        self.assertAlmostEqual(est_d.yaw_deg, 4.6, places=3)

    def test_snow_low_texture_fallback_and_stalled_suppression(self) -> None:
        cfg = PoseConfig(v_walk_px_s=20.0, sigma_xy_init=2.0, sigma_xy_per_px=0.1, sigma_xy_low_tex_mult=2.5, sigma_xy_per_sec=0.0)
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=cfg)
        pdx, pdy, pdyaw = est.predict_motion(1.0, move_forward=1.0)
        sig_after_pred = est.sigma_xy

        # 纯白雪地 VO 失配（stalled=True 但 confidence=0, method="none"）：必须保留运动学前进且加快放大 sigma_xy。
        snow_odom = _StubOdom(MotionState(dx=0.0, dy=0.0, stalled=True), method="none", confidence=0.0)
        snap = est.observe_visual_frame(np.zeros((4, 4, 3), dtype=np.uint8), 1.0, odometry=snow_odom, pred_dx=pdx, pred_dy=pdy, pred_dyaw=pdyaw)
        self.assertAlmostEqual(snap.x, 120.0, places=3)
        self.assertEqual(est.last_vo_weight, 0.0)
        self.assertGreater(snap.sigma_xy, sig_after_pred + 2.0)
        self.assertEqual(snap.source, "kinematics_low_tex")

        # 真实有纹理撞墙（hard_stalled=True 且 confidence=0.9）：抑制虚假前进并回退 pred_dx。
        pdx2, pdy2, _ = est.predict_motion(1.0, move_forward=1.0)
        wall_odom = _StubOdom(MotionState(dx=0.0, dy=0.0, stalled=True, hard_stalled=True), method="orb", confidence=0.9)
        snap2 = est.observe_visual_frame(np.zeros((4, 4, 3), dtype=np.uint8), 1.0, odometry=wall_odom, pred_dx=pdx2, pred_dy=pdy2)
        self.assertAlmostEqual(snap2.x, 120.0, places=3)
        self.assertEqual(snap2.source, "vo_stalled")

    def test_throttled_vo_window_no_double_count_and_full_wall_revert(self) -> None:
        class _ThrottledOdom:
            def __init__(self, min_dt: float, result: MotionState, *, method: str = "orb", conf: float = 0.9, dtheta: float = 0.0) -> None:
                self._min_dt = min_dt
                self._elapsed = 0.0
                self._result = result
                self._method_ok = method
                self._conf_ok = conf
                self._dtheta_ok = dtheta
                self.last_method = "none"
                self.last_confidence = 0.0
                self.last_dtheta_deg = 0.0
                self.last_sampled = False

            def step(self, frame, dt: float, *, sprinting: bool = False) -> MotionState:
                del frame, sprinting
                self._elapsed += dt
                if self._elapsed < self._min_dt:
                    self.last_sampled = False
                    return MotionState()
                self._elapsed = 0.0
                self.last_sampled = True
                self.last_method = self._method_ok
                self.last_confidence = self._conf_ok
                self.last_dtheta_deg = self._dtheta_ok
                return self._result

        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        cfg = PoseConfig(
            v_walk_px_s=25.0, deg_per_mouse_px=0.2, max_vo_weight=0.85,
            sigma_xy_init=2.0, sigma_xy_per_px=0.1, sigma_xy_low_tex_mult=3.0, sigma_xy_per_sec=0.0,
        )
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=cfg)
        # 首帧 init 前若已有预测增量，init 必须清空窗口以免污染后续采样。
        est.predict_motion(0.06, move_forward=1.0)
        init_odom = _StubOdom(MotionState(), method="init", confidence=0.0, sampled=False)
        est.observe_visual_frame(frame, 0.06, odometry=init_odom)
        base_x = est.x

        # 1) 4 拍匀速（min_dt=0.20, dt=0.06 -> 第 4 拍累计 0.24s），每拍 +1.5px 共 +6.0px；VO 报整段前进 6.0px (dy=-6.0)。
        cruise = _ThrottledOdom(0.20, MotionState(dx=0.0, dy=-6.0), method="orb", conf=0.95, dtheta=-8.0)
        for _ in range(4):
            pdx, pdy, pdyaw = est.predict_motion(0.06, move_forward=1.0, dx_mouse=10.0)
            snap = est.observe_visual_frame(frame, 0.06, odometry=cruise, pred_dx=pdx, pred_dy=pdy, pred_dyaw=pdyaw)
        self.assertAlmostEqual(snap.yaw_deg, 98.0, places=3)
        # 无双算：第 4 拍仅按整窗口累计预测与 VO 差值修正，而非只扣单拍 1.5px。
        self.assertAlmostEqual(math.hypot(snap.x - base_x, snap.y - 100.0), 6.0, delta=0.15)

        # 2) 4 拍撞墙卡死（每拍预测 +1.5px 共 +6.0px，第 4 拍 hard_stalled=True）：全部 4 拍虚增必须完全撤回。
        est_wall = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=cfg)
        wall = _ThrottledOdom(0.20, MotionState(dx=0.0, dy=0.0, stalled=True, hard_stalled=True), method="orb", conf=0.92)
        for _ in range(4):
            pdx, pdy, _ = est_wall.predict_motion(0.06, move_forward=1.0)
            snap_w = est_wall.observe_visual_frame(frame, 0.06, odometry=wall, pred_dx=pdx, pred_dy=pdy)
        self.assertAlmostEqual(snap_w.x, 100.0, places=3)
        self.assertEqual(snap_w.source, "vo_stalled")

        # 3) 4 拍低纹理雪地：保留 6.0px 前进，且 sigma_xy 额外放大应覆盖整窗口 6.0px（6.0 * 0.1 * (3.0-1.0) = 1.2）。
        est_snow = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=cfg)
        snow = _ThrottledOdom(0.20, MotionState(stalled=True), method="none", conf=0.0)
        for _ in range(4):
            pdx, pdy, _ = est_snow.predict_motion(0.06, move_forward=1.0)
            sig_before = est_snow.sigma_xy
            snap_s = est_snow.observe_visual_frame(frame, 0.06, odometry=snow, pred_dx=pdx, pred_dy=pdy)
        self.assertAlmostEqual(snap_s.x, 106.0, places=3)
        self.assertAlmostEqual(snap_s.sigma_xy - sig_before, 1.2, places=3)

        # 4) 未调 predict_motion 而直传 pred_dx 的兼容路径仍生效。
        est_ext = PoseEstimator2D(x=106.0, y=100.0, yaw_deg=90.0, config=cfg)
        ext_wall = _StubOdom(MotionState(stalled=True, hard_stalled=True), method="orb", confidence=0.9)
        snap_ext = est_ext.observe_visual_frame(frame, 0.24, odometry=ext_wall, pred_dx=6.0)
        self.assertAlmostEqual(snap_ext.x, 100.0, places=3)

    def test_tree_soft_anchor_prevents_orchard_neighbor_mis_snap(self) -> None:
        est = PoseEstimator2D(x=100.0, y=100.0, config=PoseConfig(sigma_xy_init=14.0, sigma_xy_floor=1.5))
        # 双排密植果园邻树距 30px -> 0.45 * 30 = 13.5 < sigma_xy(14.0) -> 拒绝软锚定！
        self.assertFalse(est.apply_tree_soft_anchor((104.0, 100.0), min_neighbor_dist=30.0))
        self.assertAlmostEqual(est.x, 100.0)

        # sigma_xy = 6.0 < 13.5 且误差 5px 在容差内 -> 允许按 alpha=0.6 拉回并保守收缩 sigma_xy。
        est.sigma_xy = 6.0
        self.assertTrue(est.apply_tree_soft_anchor((105.0, 100.0), min_neighbor_dist=30.0, alpha=0.6))
        self.assertAlmostEqual(est.x, 103.0, places=3)
        self.assertGreaterEqual(est.sigma_xy, 1.5)
        self.assertLess(est.sigma_xy, 6.0)

        # 残差过大（超出 2.2*sigma 与 min_snap_tol）同样拒绝。
        self.assertFalse(est.apply_tree_soft_anchor((150.0, 100.0), min_neighbor_dist=100.0))

    def test_online_ema_calibration_and_outlier_rejection(self) -> None:
        cfg = PoseConfig(v_walk_px_s=20.0, deg_per_mouse_px=0.20, online_cal_ema=0.5)
        est = PoseEstimator2D(config=cfg)
        est.apply_map_anchor(100.0, 100.0, 90.0, now_sec=0.0)
        # 直线向东走 3s（预测 60px），实测到达 175px（真实速度 25 px/s，在容差内）-> EMA 向 25 收敛。
        est.predict_motion(3.0, move_forward=1.0)
        est.apply_map_anchor(175.0, 100.0, 90.0, now_sec=3.0)
        self.assertAlmostEqual(est.config.v_walk_px_s, 22.5, places=3)

        # 单向转镜 +100px（预测 +20°），实测 +24° -> deg_per_mouse_px 向 0.24 收敛。
        est.predict_motion(0.2, dx_mouse=100.0)
        est.apply_map_anchor(175.0, 100.0, 114.0, now_sec=10.0)
        self.assertAlmostEqual(est.config.deg_per_mouse_px, 0.22, places=4)

        # 反号样本与极端离群（瞬移 500px）必须拒绝，不污染标定值。
        est.predict_motion(2.0, move_forward=1.0, dx_mouse=100.0)
        est.apply_map_anchor(700.0, 100.0, 80.0, now_sec=20.0)
        self.assertAlmostEqual(est.config.v_walk_px_s, 22.5, places=3)
        self.assertAlmostEqual(est.config.deg_per_mouse_px, 0.22, places=4)

    def test_event_driven_should_reprobe_and_directed_plus_spiral_reprobe(self) -> None:
        t_now = [0.0]
        cfg = PoseConfig(sigma_reprobe_thresh=13.0, trees_per_reprobe=5, min_reprobe_cooldown_sec=4.0)
        est = PoseEstimator2D(config=cfg, clock_fn=lambda: t_now[0])
        est.apply_map_anchor(100.0, 100.0, 0.0)

        # 冷却期内常规漂移暂不触发，但强制异常立即触发。
        est.sigma_xy = 20.0
        t_now[0] = 2.0
        self.assertFalse(est.should_reprobe_map().should_reprobe)
        dec_force = est.should_reprobe_map(target_missing=True)
        self.assertTrue(dec_force.should_reprobe and dec_force.forced)

        t_now[0] = 5.0
        self.assertEqual(est.should_reprobe_map().reason, "sigma_xy")

        est.sigma_xy = 3.0
        for _ in range(5):
            est.mark_tree_completed()
        self.assertEqual(est.should_reprobe_map().reason, "tree_interval")

        # 定向 1 次拖拽命中（验证 720p OCR 帧尺寸与 finally 关图）。
        world = _make_world()
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(world)
        cache.meta = {"west_x": 10.0, "east_x": 1790.0, "tile_w": 1120, "tile_h": 398, "canvas_w": 1800, "canvas_h": 900, "scale": 1.0}
        h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0)

        center_fr = _crop_720(world, 200, 200, player_local_xy=None)
        east_fr = _crop_720(world, 620, 200, player_local_xy=(540, 200))
        # 加一个干扰好友三角触发 OCR 消歧，核对传入 frame 为 1280x720。
        pts_f = np.array([[280, 284], [262, 264], [298, 264]], dtype=np.int32)
        cv2.fillConvexPoly(east_fr, pts_f, (118, 175, 255))
        ocr_shapes: list[tuple[int, int, int]] = []

        def _ocr(*, roi, frame):
            ocr_shapes.append(frame.shape)
            return [_FakeHit("测试玩家" if roi[0] > 450 else "好友")]

        sess = _FakeSession(center_fr)
        rt = _FakeRuntime([east_fr], ocr_fn=_ocr)
        anc = reprobe_player_on_map(
            rt, cache, h_eye, predicted_xy=(1200.0, 400.0), self_name="测试玩家",
            viewport_step_xy=(500.0, 240.0), map_session=sess,
        )
        self.assertTrue(sess.closed)
        self.assertIsNotNone(anc)
        assert anc is not None
        self.assertFalse(anc.used_spiral)
        self.assertEqual(anc.swipes_used, 1)
        self.assertTrue(all(sh == (720, 1280, 3) for sh in ocr_shapes))
        self.assertAlmostEqual(anc.x, 620.0 + 540.0, delta=6.0)

        # 定向未命中 -> 自动回退螺旋搜索命中。
        # 三角上方必须能读到名字才算玩家；好友那个干扰三角（roi 在左侧）读不到名字，会被跳过。
        sess2 = _FakeSession(center_fr)
        rt2 = _FakeRuntime(
            [center_fr, east_fr],
            ocr_fn=lambda *, roi, frame=None: [_FakeHit("测试玩家")] if roi[0] > 450 else [],
        )
        anc2 = reprobe_player_on_map(
            rt2, cache, h_eye, predicted_xy=None, grid_rows=3, grid_cols=3, map_session=sess2,
        )
        self.assertTrue(sess2.closed)
        self.assertIsNotNone(anc2)
        assert anc2 is not None
        self.assertTrue(anc2.used_spiral)



    def test_sprint_burst_predict_motion_and_failed_reprobe_cooldown(self) -> None:
        """回归：冲刺突进段读取 v_sprint_burst_px_s 不崩溃；重定位失败后进入冷却不死循环开图。"""
        now = [100.0]
        est = PoseEstimator2D(
            x=0.0, y=0.0, yaw_deg=90.0,
            config=PoseConfig(min_reprobe_cooldown_sec=8.0, sigma_reprobe_thresh=10.0),
            clock_fn=lambda: now[0],
        )
        dx, dy, _ = est.predict_motion(0.25, move_forward=1.0, sprinting=True, sprint_age_s=0.1)
        self.assertGreater(dx, 25.0)
        self.assertAlmostEqual(dy, 0.0, delta=1e-6)
        est.sigma_xy = 25.0
        self.assertTrue(est.should_reprobe_map(now_sec=now[0]).should_reprobe)
        # 模拟一次开图重定位未命中：标记尝试后，冷却期内不得立刻再次触发。
        est.mark_reprobe_attempt(now_sec=now[0])
        now[0] += 1.0
        self.assertFalse(est.should_reprobe_map(now_sec=now[0]).should_reprobe)
        now[0] += 8.0
        self.assertTrue(est.should_reprobe_map(now_sec=now[0]).should_reprobe)


if __name__ == "__main__":
    unittest.main()
