"""离线验证 `island_cache` 与 `agent/action/island_map`（Init/Update/安全标定/过滤/日重置）。"""
from __future__ import annotations

from contextlib import contextmanager
import datetime as _dt
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.action.island_map import (
    find_longest_open_direction,
    run_island_map_init,
    run_island_map_update,
    run_safe_auto_calibration,
)
from obsyc.agent.navigation.island_cache import (
    IslandCacheStore,
    default_overrides,
    filter_target_trees,
    record_runtime_miss,
)
from obsyc.agent.navigation.map_objects import MapObjectResult, TreeObject
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from obsyc.agent.navigation.map_rectify import build_trapezoid_homography
from obsyc.agent.navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid


class _FakeHit:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeRuntime:
    def __init__(self, frames: list[np.ndarray], *, planet_name: str = "微风星") -> None:
        self._frames = list(frames)
        self._idx = 0
        self.planet_name = planet_name
        self.stopped = False
        self.logs: list[str] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.clicks: list[tuple[int, int]] = []

    def capture(self) -> np.ndarray:
        fr = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx + 1 < len(self._frames):
            self._idx += 1
        return fr.copy()

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **kwargs) -> bool:
        del kwargs
        self.swipes.append((x1, y1, x2, y2))
        return True

    def click(self, x: int, y: int, **kwargs) -> bool:
        del kwargs
        self.clicks.append((x, y))
        return True

    def find_text(self, *args, **kwargs):
        """模拟“M 图未打开”：地图会话探测不到顶部标题文字。"""
        del args, kwargs
        return None

    def press_key(self, key, **kwargs) -> bool:
        del key, kwargs
        return True

    def click_text(self, *args, **kwargs):
        del args, kwargs
        return None

    @property
    def controller(self):
        """地图会话只在拿不到帧时才会用到；fake 里统一返回自身充当占位。"""
        return self

    def ocr(self, *, roi=None, frame=None, **kwargs):
        del roi, frame, kwargs
        return [_FakeHit(self.planet_name)]

    def sleep(self, sec: float) -> None:
        del sec

    def log(self, msg: str, **kwargs) -> None:
        del kwargs
        self.logs.append(str(msg))


class _FakeMapSession:
    def __init__(self, open_frame: np.ndarray | None) -> None:
        self._open_frame = open_frame

    @contextmanager
    def open(self, runtime):
        del runtime
        yield None if self._open_frame is None else self._open_frame.copy()

    def is_visible(self, frame, *, runtime=None) -> bool:
        del runtime
        return frame is not None


class _FakeMotionDriver:
    def __init__(self) -> None:
        self.moves: list[tuple[float, float]] = []
        self.turns: list[tuple[int, int]] = []
        self.released = 0

    def move(self, fwd: float, strafe: float) -> None:
        self.moves.append((fwd, strafe))

    def turn(self, dx: int, dy: int = 0) -> None:
        self.turns.append((dx, dy))

    def release_all(self) -> None:
        self.released += 1


class _StubDetector:
    name = "stub_v1"

    def __init__(self, result: MapObjectResult) -> None:
        self._result = result

    def detect(self, pano_rect_bgr: np.ndarray, *, meta=None) -> MapObjectResult:
        del pano_rect_bgr, meta
        return MapObjectResult.from_dict(self._result.to_dict())


def _make_textured_pano(seed: int = 11, w: int = 1120, h: int = 398) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(150, 235, size=(h, w, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(base, (7, 7), 1.5)
    for x in range(80, w - 60, 120):
        cv2.circle(img, (x, h // 2 + (x % 70) - 35), 18, (110, 160, 130), -1)
    return img


def _wrap_1280(strip: np.ndarray) -> np.ndarray:
    fr = np.full((720, 1280, 3), (59, 64, 65), dtype=np.uint8)
    fr[72 : 72 + 398, 90 : 90 + 1120] = strip[:398, :1120]
    return fr


class IslandCacheAndActionTests(unittest.TestCase):
    def test_daily_progress_resets_at_0600_and_miss_blacklist(self) -> None:
        tz = _dt.timezone(_dt.timedelta(hours=8))
        before_reset = _dt.datetime(2026, 12, 7, 5, 55, tzinfo=tz)
        after_reset = _dt.datetime(2026, 12, 7, 6, 5, tzinfo=tz)

        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            store.save_daily_progress("home_1234", {"done_ids": ["tree_0001"], "shaken_ids": ["tree_0002"]}, now=before_reset)
            p1 = store.load_daily_progress("home_1234", now=before_reset)
            self.assertEqual(p1["done_ids"], ["tree_0001"])
            # 越过 06:00 自动归零。
            p2 = store.load_daily_progress("home_1234", now=after_reset)
            self.assertEqual(p2["done_ids"], [])
            self.assertEqual(p2["day_key"], "2026-12-07")

            with self.assertRaises(ValueError):
                store.island_dir("../escape")

        ov = default_overrides()
        ov, conf1 = record_runtime_miss(ov, "tree_0003", confirm_threshold=2)
        self.assertFalse(conf1)
        self.assertEqual(ov["runtime_false_positives"], [])
        ov, conf2 = record_runtime_miss(ov, "tree_0003", confirm_threshold=2)
        self.assertTrue(conf2)
        self.assertIn("tree_0003", ov["runtime_false_positives"])

    def test_filter_target_trees_modes_and_overrides(self) -> None:
        trees = [
            TreeObject("t_plain_in", 50, 50, 60, 50, "plain", False, 0.9, 2.0, (40, 40, 20, 20)),
            TreeObject("t_plain_exc", 60, 60, 70, 60, "plain", False, 0.9, 2.0, (50, 50, 20, 20)),
            TreeObject("t_fruit_shaken", 70, 50, 80, 50, "fruit", False, 0.9, 2.1, (60, 40, 20, 20)),
            TreeObject("t_plain_out", 250, 250, 260, 250, "plain", False, 0.9, 2.0, (240, 240, 20, 20)),
            TreeObject("t_forced", 260, 260, 270, 260, "plain", False, 0.9, 2.0, (250, 250, 20, 20)),
            TreeObject("t_done", 55, 55, 65, 55, "plain", False, 0.9, 2.0, (45, 45, 20, 20)),
        ]
        ov = {
            "excluded_ids": ["t_plain_exc"],
            "forced_ids": ["t_forced"],
            "include_rects": [[0, 0, 120, 120]],
            "exclude_rects": [],
        }
        # plain_only 绝不误砍摇光后的 fruit 树，同时 forced 可突破 include_rects。
        plain = filter_target_trees(trees, mode="plain_only", overrides=ov, daily_done_ids={"t_done"})
        self.assertEqual([t.id for t in plain], ["t_plain_in", "t_forced"])

        fruit = filter_target_trees(trees, mode="fruit_only", overrides=ov, daily_done_ids={"t_done"})
        self.assertEqual([t.id for t in fruit], ["t_fruit_shaken"])

        all_c = filter_target_trees(trees, mode="shake_then_chop", overrides=ov, daily_done_ids={"t_done"})
        self.assertEqual([t.id for t in all_c], ["t_plain_in", "t_fruit_shaken", "t_forced"])

        with self.assertRaises(ValueError):
            filter_target_trees(trees, mode="invalid_mode")

    def test_auto_calibration_discards_on_stall(self) -> None:
        grid = WeightedTraversableGrid(
            cost=np.ones((30, 30), dtype=np.float32),
            jump_mask=np.zeros((30, 30), dtype=np.uint8),
            terrain_code=np.full((30, 30), TERRAIN_FLAT, dtype=np.uint8),
            resolution_px=6,
        )
        best = find_longest_open_direction(grid, (90.0, 90.0))
        self.assertIsNotNone(best)

        # 所有截图完全静止 -> scene_motion=0 -> StallDetector 触发并回退默认值。
        static = np.full((720, 1280, 3), 128, dtype=np.uint8)
        rt = _FakeRuntime([static] * 10)
        drv = _FakeMotionDriver()
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cal = run_safe_auto_calibration(
            rt,
            cache,
            grid,
            ((90.0, 90.0), 0.0),
            build_trapezoid_homography(1120, 398, top_width_ratio=1.0),
            map_session=_FakeMapSession(static),
            motion_driver=drv,
            walk_sec=1.0,
        )
        self.assertFalse(cal["calibrated"])
        self.assertEqual(cal["fallback_reason"], "stall_detected")
        self.assertGreaterEqual(drv.released, 1)

    def test_two_stage_calibration_and_720p_ocr_frame(self) -> None:
        from obsyc.agent.action.island_map import _locate_player_on_pano

        # 1) 验证 _locate_player_on_pano 传给 ocr_fn 的始终是 1280x720 全画幅及对应 ROI。
        pano = _make_textured_pano(seed=31)
        frame = _wrap_1280(pano)
        # 在 1280x720 主视口内画两个亮橙三角触发多人名字消歧 OCR。
        for cx in (360, 680):
            pts = np.array([[cx, 274], [cx - 18, 254], [cx + 18, 254]], dtype=np.int32)
            cv2.fillConvexPoly(frame, pts, (118, 175, 255))
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0)
        cache._set_pano_images(pano)
        cache.meta = {"west_x": 10.0, "east_x": 1100.0, "scale": 1.0}

        seen_shapes: list[tuple[int, int, int]] = []
        seen_rois: list[tuple[int, int, int, int]] = []

        def _ocr(*, roi, frame):
            seen_shapes.append(frame.shape)
            seen_rois.append(roi)
            return [_FakeHit("测试玩家" if roi[0] > 500 else "好友")]

        located = _locate_player_on_pano(cache, frame, h_eye, ocr_fn=_ocr, self_name="测试玩家")
        self.assertIsNotNone(located)
        assert located is not None
        self.assertTrue(all(sh == (720, 1280, 3) for sh in seen_shapes))
        self.assertGreaterEqual(len(seen_rois), 2)
        # 命中 cx=680，减去 viewport_roi x=90 后全景 X 约 590。
        self.assertAlmostEqual(located[0][0], 590.0, delta=6.0)

        # 2) 验证两段式自动标定：turn(turn_mouse_dx) 后继续按 W 短步，且分母只用 |turn_mouse_dx|（不受 align_dx 反号抵消）。
        grid = WeightedTraversableGrid(
            cost=np.ones((40, 40), dtype=np.float32),
            jump_mask=np.zeros((40, 40), dtype=np.uint8),
            terrain_code=np.full((40, 40), TERRAIN_FLAT, dtype=np.uint8),
            resolution_px=6,
        )
        rng = np.random.default_rng(9)
        moving_frames = [rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8) for _ in range(16)]
        rt = _FakeRuntime(moving_frames)
        drv = _FakeMotionDriver()
        # 构造 align_dx 负向 (-100~-125) 与 turn_mouse_dx=+120 几乎抵消的场景；
        # 第一段结束后角色对齐相机角 mid_yaw=10.0°，第二段 +120px 后对齐 end_yaw=34.0° (真值 0.20 deg/px)。
        probe_seq = iter([((120.0, 90.0), 10.0), ((130.0, 92.0), 34.0)])
        with mock.patch("obsyc.agent.action.island_map._probe_pano_pose", side_effect=lambda *a, **k: next(probe_seq)):
            cal = run_safe_auto_calibration(
                rt, cache, grid, ((90.0, 90.0), 20.0), h_eye,
                map_session=_FakeMapSession(frame), motion_driver=drv,
                walk_sec=1.0, turn_mouse_dx=120, turn_walk_sec=0.40,
            )
        self.assertTrue(cal["calibrated"])
        self.assertAlmostEqual(cal["v_walk_px_s"], 30.0, delta=0.5)
        self.assertAlmostEqual(cal["deg_per_mouse_px"], 0.20, delta=0.002)
        # 确认发生两次按住前进（第一段直行 + 第二段转镜后对齐角色朝向）。
        self.assertGreaterEqual(drv.moves.count((1.0, 0.0)), 2)

        # 3) 若第二段角度变化与 turn_mouse_dx 反号，拒绝污染默认 deg_per_mouse_px。
        rt_bad = _FakeRuntime(moving_frames)
        drv_bad = _FakeMotionDriver()
        bad_seq = iter([((120.0, 90.0), 50.0), ((130.0, 92.0), 30.0)])
        with mock.patch("obsyc.agent.action.island_map._probe_pano_pose", side_effect=lambda *a, **k: next(bad_seq)):
            cal_bad = run_safe_auto_calibration(
                rt_bad, cache, grid, ((90.0, 90.0), 20.0), h_eye,
                map_session=_FakeMapSession(frame), motion_driver=drv_bad,
                walk_sec=1.0, turn_mouse_dx=120, turn_walk_sec=0.40,
            )
        self.assertTrue(cal_bad["calibrated"])
        self.assertAlmostEqual(cal_bad["deg_per_mouse_px"], 0.046, delta=1e-4)

    def test_init_and_update_preserve_overrides_calibration_and_fruit_species(self) -> None:
        pano = _make_textured_pano(seed=21)
        frame = _wrap_1280(pano)
        world_3d = np.full((720, 1280, 3), 190, dtype=np.uint8)

        init_obj = MapObjectResult(
            trees=[
                TreeObject("tree_0001", 200.0, 180.0, 215.0, 180.0, "fruit", True, 0.94, 4.0, (188, 168, 24, 24)),
                TreeObject("tree_0002", 420.0, 180.0, 435.0, 180.0, "plain", False, 0.88, 2.1, (408, 168, 24, 24)),
            ]
        )
        # 模拟更新日：tree_0001 已被摇光（检测器只看到 plain），且新增 tree_0003。
        upd_obj = MapObjectResult(
            trees=[
                TreeObject("tree_0099", 200.0, 180.0, 215.0, 180.0, "plain", False, 0.86, 2.0, (188, 168, 24, 24)),
                TreeObject("tree_0100", 420.0, 180.0, 435.0, 180.0, "plain", False, 0.88, 2.1, (408, 168, 24, 24)),
                TreeObject("tree_0101", 620.0, 180.0, 635.0, 180.0, "fruit", True, 0.91, 3.8, (608, 168, 24, 24)),
            ]
        )

        def _fake_build(self_cache, runtime, initial_frame, **kwargs):
            del runtime, initial_frame
            pre = kwargs.get("tile_preprocessor")
            st = pre(pano) if callable(pre) else pano.copy()
            self_cache._set_pano_images(st)
            self_cache.meta = {
                "version": 1,
                "tile_count": 4,
                "tile_w": st.shape[1] - 40,
                "tile_h": st.shape[0] - 40,
                "canvas_w": st.shape[1],
                "canvas_h": st.shape[0],
                "west_x": 10.0,
                "east_x": float(st.shape[1] - 10),
                "scale": 1.0,
            }
            return True

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(IslandPanoramaCache, "build_2d_grid_from_open_map", _fake_build):
                rt1 = _FakeRuntime([world_3d, frame, frame], planet_name="微风星")
                res1 = run_island_map_init(
                    rt1,
                    run_calibration=False,
                    export_diagnostic=True,
                    cache_root=td,
                    detector=_StubDetector(init_obj),
                    map_session=_FakeMapSession(frame),
                )
                self.assertTrue(res1.succeeded)
                self.assertEqual(res1.tree_count, 2)
                self.assertEqual(res1.fruit_count, 1)
                self.assertTrue(Path(res1.diagnostic_path).is_file())

                store = IslandCacheStore(td)
                # 写入用户手动排除、框选与已标定速度。
                store.save_overrides(
                    res1.island_id,
                    {"revision": 3, "excluded_ids": ["tree_0002"], "include_rects": [[10, 10, 800, 350]]},
                )
                store.save_calibration(res1.island_id, {"v_walk_px_s": 31.5, "calibrated": True, "source": "auto_los"})

                # 执行增量更新。
                rt2 = _FakeRuntime([world_3d, frame, frame], planet_name="微风星")
                res2 = run_island_map_update(
                    rt2,
                    export_diagnostic=True,
                    cache_root=td,
                    detector=_StubDetector(upd_obj),
                    map_session=_FakeMapSession(frame),
                )
                self.assertTrue(res2.succeeded)
                self.assertEqual(res2.island_id, res1.island_id)
                self.assertEqual(res2.tree_count, 3)
                # 原 tree_0001 保种为 fruit 且 has_fruit_now=False，加上新增果树共 2 棵果树。
                self.assertEqual(res2.fruit_count, 2)
                loaded_obj = store.load_objects(res1.island_id)
                assert loaded_obj is not None
                t1 = next(t for t in loaded_obj.trees if t.id == "tree_0001")
                self.assertEqual(t1.species, "fruit")
                self.assertFalse(t1.has_fruit_now)
                # overrides 与 calibration 完整保留。
                self.assertEqual(store.load_overrides(res1.island_id)["excluded_ids"], ["tree_0002"])
                self.assertAlmostEqual(store.load_calibration(res1.island_id)["v_walk_px_s"], 31.5)

            # 星海岛拒绝建图。
            star = world_3d.copy()
            star[24:56, 854:884] = (80, 180, 248)
            res_star = run_island_map_init(_FakeRuntime([star]), cache_root=td)
            self.assertFalse(res_star.succeeded)
            self.assertEqual(res_star.reason, "star_sea_unsupported")


if __name__ == "__main__":
    unittest.main()
