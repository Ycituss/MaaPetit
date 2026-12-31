"""P3「`M` 图局部搜峰」与 P2「瓦片仿射度规导出」的离线单测。

覆盖契约 `docs/analysis/implementation-contract.md` §2.2 / §2.3：
- 合成双峰 pano（同一模板两处 + 远端更优）验证 `hint_xy` 窗限选中提示峰、且跳过 ORB 与全角度滑窗；
- `local_min_ncc` 抬高到局部峰不可达时，必须无损回退全图并返回全局峰；
- `match_frame_transform` 透传 `hint_xy`/`hint_yaw_deg`（不再 `del hint_xy`）；
- `J_grid` 形状/单瓦片 `diag(1, y_speed_scale)`/最近瓦片线性部/根旋转归一化/`unwarp` LUT 绝不参与；
- 开图 `settle_delay` 之后的中心 `640×360` 帧差落稳（含 5 次上限）。
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

import obsyc.agent.navigation._panorama_rigid as _rigid_mod
import obsyc.agent.navigation.map_panorama as _pano_mod
from obsyc.agent.navigation._metric_export import (
    METRIC_JACOBIAN_KEY,
    build_metric_jacobian_grid,
    load_or_build,
    metric_jacobian_from_meta,
    metric_jacobian_to_meta,
)
from obsyc.agent.navigation._panorama_reg import _highpass_map_feature, _to_gray
from obsyc.agent.navigation._panorama_rigid import match_frame_rigid_to_pano
from obsyc.agent.navigation._pose_reprobe import locate_player_on_pano_detailed
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from obsyc.agent.navigation.map_session import VK_M, MapViewSession, _settle_center_roi


def _two_peak_pano() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """造一块 560×1700 合成 pano：同一 340×200 模板贴在近/远两处，远端为精确副本。

    近端（hint 侧）副本加 ±45 灰阶噪声 + σ=1.2 轻微模糊，使其高通透 NCC 明显低于远端，
    这样「全图峰」唯一落在远端，窗限命中近端才可被真实区分（模拟跨岛对称海岸误匹配）。
    """
    rng = np.random.default_rng(20240501)
    ph, pw = 560, 1700
    world = np.full((ph, pw, 3), 128, dtype=np.uint8)
    for _ in range(400):
        cv2.circle(
            world, (int(rng.integers(8, pw - 8)), int(rng.integers(8, ph - 8))),
            int(rng.integers(4, 15)), tuple(int(v) for v in rng.integers(30, 226, 3)), -1,
        )
    tw, th, ax, ay, bx, by = 340, 200, 150, 170, 1250, 170
    patch = world[ay:ay + th, ax:ax + tw].copy()
    world[by:by + th, bx:bx + tw] = patch
    blurred = cv2.GaussianBlur(patch, (0, 0), 1.2)
    noisy = blurred.astype(np.int16) + rng.integers(-45, 46, blurred.shape, dtype=np.int16)
    world[ay:ay + th, ax:ax + tw] = np.clip(noisy, 0, 255).astype(np.uint8)
    return world, patch, {"near_x": float(ax), "near_y": float(ay), "far_x": float(bx), "far_y": float(by)}


class LocalWindowReprobeTests(unittest.TestCase):
    def test_player_hint_is_converted_to_viewport_center(self) -> None:
        """Carbon B4：`hint_xy` 是玩家点，局部窗限要的是视口中心。"""
        class _Cache:
            viewport_roi = (0, 0, 1120, 398)
            scale = 1.0
            meta = {"canvas_w": 1120, "canvas_h": 535, "tile_w": 1120, "tile_h": 535}
            pano_gray = np.zeros((535, 1120), dtype=np.uint8)
            hint = None

            def match_frame_transform(self, frame, **kwargs):
                self.hint = kwargs.get("hint_xy")
                return True, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 1.0

        cache = _Cache()
        cache.pano_gray[360, 640] = 255
        res = SimpleNamespace(
            found=True, foot_xy=(640.0, 360.0), offscreen=False, offscreen_dir_xy=None,
            discovered_name=None, yaw_deg=None, candidates=[], source="test", ambiguous=False,
        )
        with patch("obsyc.agent.navigation._pose_reprobe._locate_player_adaptive", return_value=res):
            det = locate_player_on_pano_detailed(
                cache, np.zeros((720, 1280, 3), dtype=np.uint8), None, hint_pano_xy=(500.0, 500.0),
            )
        self.assertIsNotNone(det)
        # 玩家 (640,360) 相对视口中心 (560,199) 的偏移是 (+80,+161)；玩家 pano=(500,500)，
        # 视口中心 = 玩家 - 偏移 + 瓦片半宽/半高 = (420, 407.5)。
        self.assertEqual(cache.hint, (420.0, 407.5))

    def test_hint_window_selects_near_peak_and_skips_full_search(self) -> None:
        pano, strip, xy = _two_peak_pano()
        p_gray = _to_gray(pano)
        p_hp = _highpass_map_feature(p_gray, as_uint8=False)
        counts = {"tpl": 0, "orb": 0}
        orig_tpl, orig_orb = cv2.matchTemplate, _rigid_mod.orb_ransac_rigid

        def _tpl(*a, **k):
            counts["tpl"] += 1
            return orig_tpl(*a, **k)

        def _orb(*a, **k):
            counts["orb"] += 1
            return orig_orb(*a, **k)

        hint = (xy["near_x"] + strip.shape[1] * 0.5, xy["near_y"] + strip.shape[0] * 0.5)
        with patch.object(_rigid_mod.cv2, "matchTemplate", side_effect=_tpl), patch.object(_rigid_mod, "orb_ransac_rigid", side_effect=_orb):
            ok, mat, conf = match_frame_rigid_to_pano(p_gray, p_hp, strip, hint_xy=hint, hint_yaw_deg=0.0)
        self.assertTrue(ok)
        self.assertGreaterEqual(conf, 0.48)
        # 局部窗限在 560px 长边上限的低分辨率响应上取峰（亚像素插值后仍留 ~1/ds 量化），
        # 故容差放到 6px；要更高精度由调用方决定是否走全图回退。
        self.assertLess(abs(float(mat[0, 2]) - xy["near_x"]), 6.0)
        self.assertLess(abs(float(mat[1, 2]) - xy["near_y"]), 6.0)
        # 窗限命中后必须直接返回：不跑 ORB，且只做 5 个粗角度 + 2 个 ±0.5° 细角度的响应矩阵相关。
        self.assertEqual(counts["orb"], 0)
        self.assertLessEqual(counts["tpl"], 7)
        self.assertAlmostEqual(float(math.hypot(mat[0, 0], mat[1, 0])), 1.0, delta=1e-3)

    def test_high_local_gate_falls_back_to_full_image_peak(self) -> None:
        pano, strip, xy = _two_peak_pano()
        p_gray = _to_gray(pano)
        p_hp = _highpass_map_feature(p_gray, as_uint8=False)
        hint = (xy["near_x"] + strip.shape[1] * 0.5, xy["near_y"] + strip.shape[0] * 0.5)
        ok, mat, conf = match_frame_rigid_to_pano(
            p_gray, p_hp, strip, hint_xy=hint, hint_yaw_deg=0.0, local_min_ncc=0.9999,
        )
        self.assertTrue(ok)
        # 局部峰不达门限 -> 无损回退全图 ±14°，返回精确副本所在的远端峰。
        self.assertGreaterEqual(conf, 0.9)
        self.assertLess(abs(float(mat[0, 2]) - xy["far_x"]), 3.0)
        self.assertLess(abs(float(mat[1, 2]) - xy["far_y"]), 3.0)

    def test_match_frame_transform_forwards_hint_without_cropping(self) -> None:
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(np.full((240, 360, 3), 120, dtype=np.uint8))
        cache.meta = {"stitch_mode": "rigid_3dof", "west_x": 12.0, "east_x": 300.0}
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        seen: dict[str, object] = {}
        sentinel = np.array([[1.0, 0.0, 7.0], [0.0, 1.0, 9.0]], dtype=np.float64)

        def _spy(*args, **kwargs):
            seen.update(kwargs)
            seen["pano_gray_is_full"] = args[0].shape == cache.pano_gray.shape
            return (True, sentinel, 0.93)

        with patch.object(_pano_mod, "match_frame_rigid_to_pano", side_effect=_spy):
            ok, mat, conf = cache.match_frame_transform(frame, hint_xy=(123.0, 45.0), hint_yaw_deg=6.5)
        self.assertTrue(ok)
        self.assertAlmostEqual(conf, 0.93)
        self.assertIs(mat, sentinel)
        self.assertEqual(seen["hint_xy"], (123.0, 45.0))
        self.assertEqual(seen["hint_yaw_deg"], 6.5)
        self.assertEqual(float(seen["max_angle_deg"]), 14.0)
        self.assertTrue(seen["pano_gray_is_full"])


class MetricJacobianExportTests(unittest.TestCase):
    def test_single_tile_grid_is_diag_y_speed_scale(self) -> None:
        meta = {
            "tile_w": 320, "tile_h": 200, "canvas_w": 320, "canvas_h": 200,
            "y_speed_scale": 1.25, "tile_transforms": {"0": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        }
        j = build_metric_jacobian_grid(meta, 40, 25)
        self.assertEqual(j.shape, (25, 40, 2, 2))
        self.assertEqual(j.dtype, np.float32)
        self.assertTrue(bool(np.all(np.isfinite(j))))
        expect = np.diag([1.0, 1.25])
        self.assertTrue(np.allclose(j.reshape(-1, 2, 2), expect, atol=1e-6))
        # 落盘元数据可无损还原同一张 J（B 侧 `MetricField.from_meta` 消费口径）。
        back = metric_jacobian_from_meta({METRIC_JACOBIAN_KEY: metric_jacobian_to_meta(j)})
        assert back is not None
        self.assertTrue(np.allclose(back, j, atol=1e-6))

    def test_nearest_tile_linear_part_with_root_rotation_removed(self) -> None:
        a0, a2 = math.radians(4.0), math.radians(-2.0)
        lin2 = np.array([[math.cos(a2), -math.sin(a2)], [math.sin(a2), math.cos(a2)]], dtype=np.float64) @ np.diag([1.04, 0.97])

        def rot(angle: float) -> np.ndarray:
            c, s = math.cos(angle), math.sin(angle)
            return np.array([[c, -s], [s, c]], dtype=np.float64)

        meta = {
            "tile_w": 400, "tile_h": 200, "canvas_w": 2400, "canvas_h": 400, "y_speed_scale": 1.25,
            "tile_transforms": {
                "0": [list(rot(a0)[0]) + [0.0], list(rot(a0)[1]) + [0.0]],
                "1": [[1.0, 0.0, 800.0], [0.0, 1.0, 0.0]],
                "2": [list(lin2[0]) + [1600.0], list(lin2[1]) + [0.0]],
            },
        }
        j = build_metric_jacobian_grid(meta, 240, 40)  # 10 px/格
        ys = np.diag([1.0, 1.25])
        self.assertTrue(np.allclose(j[10, 20].astype(np.float64), rot(a0) @ ys, atol=1e-3))  # (205,105) 在瓦片 0
        self.assertTrue(np.allclose(j[10, 100].astype(np.float64), ys, atol=1e-3))  # (1005,105) 在瓦片 1=根
        self.assertTrue(np.allclose(j[10, 180].astype(np.float64), lin2 @ ys, atol=1e-3))  # 瓦片 2 的缩放+剪切
        # 根瓦片转角恒为 0°（归一化后不变），故瓦片 0 的 +4° 与瓦片 2 的 -2° 在 `R[0,1]=-sinθ` 上反号。
        self.assertLess(float(j[10, 20, 0, 1]), 0.0)
        self.assertGreater(float(j[10, 180, 0, 1]), 0.0)

    def test_uncovered_cells_and_unwarp_lut_never_build_metric(self) -> None:
        # 只有球面 LUT（unwarp）没有 tile_transforms：严禁按 (λ, φ) 解析雅可比，必须回退对角。
        lut_only = {
            "canvas_w": 640, "canvas_h": 400, "tile_w": 320, "tile_h": 200, "y_speed_scale": 0.8,
            "unwarp": {"kind": "spherical_pinhole_v2", "y_stretch": 1.345, "phi0_deg": 22.0},
        }
        j_lut = build_metric_jacobian_grid(lut_only, 80, 50)
        self.assertTrue(np.allclose(j_lut.reshape(-1, 2, 2), np.diag([1.0, 0.8]), atol=1e-6))
        # 有瓦片但画布远大于单块覆盖：只有覆盖到的左上角取 A_0，其余格回退单位阵。
        meta = {
            "canvas_w": 640, "canvas_h": 400, "tile_w": 320, "tile_h": 200, "y_speed_scale": 1.0,
            "tile_transforms": {"0": [[1.04, 0.0, 0.0], [0.0, 0.96, 0.0]]},
        }
        j = build_metric_jacobian_grid(meta, 80, 50)
        self.assertTrue(np.allclose(j[5, 5].astype(np.float64), np.diag([1.04, 0.96]), atol=1e-3))
        self.assertTrue(np.allclose(j[45, 75].astype(np.float64), np.eye(2), atol=1e-6))

    def test_load_or_build_persists_npz_and_meta(self) -> None:
        meta = {
            "tile_w": 320, "tile_h": 200, "canvas_w": 320, "canvas_h": 200,
            "y_speed_scale": 1.25, "tile_transforms": {"0": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "metric_field.npz"
            built = load_or_build(meta, 40, 25, npz_path=npz)
            self.assertTrue(npz.is_file())
            self.assertIn(METRIC_JACOBIAN_KEY, meta)
            self.assertEqual(meta[METRIC_JACOBIAN_KEY]["w"], 40)
            self.assertTrue(np.allclose(built.reshape(-1, 2, 2), np.diag([1.0, 1.25]), atol=1e-6))
            # 换一个「无瓦片」meta + 同尺寸 npz：必须优先复用已落盘 J，而不是重建成单位阵。
            reused = load_or_build({}, 40, 25, npz_path=npz, attach=False)
            self.assertTrue(np.allclose(reused, built, atol=1e-6))
            # 尺寸不符（重建图后旧缓存）时不得复用。
            self.assertFalse(np.array_equal(load_or_build({}, 20, 25, npz_path=npz, attach=False), built))
        self.assertIsNone(metric_jacobian_from_meta({"metric_jacobian": {"w": 4, "h": 2, "data": [[1.0, 0.0, 0.0, 1.0]]}}))


class _SettleRuntime:
    """最小 runtime 桩：按预置帧序返回 capture，并记录 sleep/press_key/click 调用。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._i = 0
        self.stopped = False
        self.captures = 0
        self.sleeps: list[float] = []
        self.keys: list[int] = []
        self.clicks: list[tuple[int, int]] = []

    def capture(self):
        self.captures += 1
        frame = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return frame

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def press_key(self, key, post_delay: float = 0.0) -> None:
        del post_delay
        self.keys.append(int(key))

    def click(self, x, y, post_delay: float = 0.0) -> None:
        del post_delay
        self.clicks.append((int(x), int(y)))


def _map_frame(offset: int = 0) -> np.ndarray:
    """1280×720 纯灰地图帧，中心 ROI 内 80×80 亮块位移 `offset`（模拟 3D 拉远动画未静止）。"""
    fr = np.full((720, 1280, 3), 96, dtype=np.uint8)
    cv2.rectangle(fr, (380 + int(offset), 300), (460 + int(offset), 380), (240, 240, 240), -1)
    return fr


class MapViewSessionSettleTests(unittest.TestCase):
    def test_settle_center_roi_releases_on_first_stable_pair(self) -> None:
        stable = _map_frame(0)
        rt = _SettleRuntime([_map_frame(120), _map_frame(240), stable, stable])
        out = _settle_center_roi(rt, _map_frame(0))
        self.assertIs(out, stable)
        # 传入帧→120 抖动、120→240 抖动、240→stable 抖动、stable→stable 静止放行（共 4 次截帧）。
        self.assertEqual(rt.captures, 4)
        self.assertEqual([round(s, 3) for s in rt.sleeps], [0.08, 0.08, 0.08, 0.08])

    def test_settle_center_roi_caps_checks_when_frames_never_settle(self) -> None:
        frames = [_map_frame(40 * k) for k in range(1, 9)]
        rt = _SettleRuntime(frames)
        out = _settle_center_roi(rt, _map_frame(0))
        self.assertEqual(rt.captures, 5)  # 最多 5 次，绝不无限等
        self.assertIs(out, frames[4])  # 未落稳时返回第 5 次（最后一次）截帧
        self.assertEqual(len(rt.sleeps), 5)

    def test_open_settles_frames_before_ocr_recheck(self) -> None:
        stable = _map_frame(0)
        rt = _SettleRuntime([_map_frame(0), _map_frame(120), _map_frame(240), _map_frame(360), stable, stable, stable])
        calls = {"n": 0}

        def _open_chk(runtime, frame) -> bool:
            del runtime, frame
            calls["n"] += 1
            return calls["n"] > 1  # 首帧尚未开图，按 M 之后才算打开

        session = MapViewSession(is_map_open_fn=_open_chk, overlay_fn=lambda _f: False)
        with session.open(rt) as map_frame:
            # 轮询/OCR 复核链路保持原样：落稳帧即最终帧，状态为 open。
            self.assertIs(map_frame, stable)
            self.assertEqual(session.last_status, "open")
            self.assertEqual(rt.keys, [VK_M])
            self.assertEqual([round(s, 3) for s in rt.sleeps if abs(s - 0.08) < 1e-9], [0.08, 0.08, 0.08])
            self.assertGreaterEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
