"""离线验证 `minimap_bridge` 限频原子快照发布、退出清理与 `revision` 热重载。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import TreeObject
from obsyc.agent.navigation.minimap_bridge import (
    MINIMAP_SCHEMA_VERSION,
    MinimapStatePublisher,
    default_minimap_state_path,
    poll_overrides_if_changed,
)
from obsyc.agent.navigation.pose_fusion import PoseEstimate
from obsyc.agent.navigation.minimap_bridge import _serialize_pose
from obsyc.agent.navigation.weighted_grid import WeightedPath, WeightedWaypoint


class MinimapBridgeTests(unittest.TestCase):
    def test_publisher_rate_limit_force_and_context_exit(self) -> None:
        now = [10.0]
        wall_ms = [1_700_000_000_000]
        with tempfile.TemporaryDirectory() as td:
            path = default_minimap_state_path(td)
            self.assertEqual(path, Path(td) / "runtime" / "minimap_state.json")

            trees = [
                TreeObject("tree_0001", 100.0, 120.0, 118.0, 120.0, "fruit", True, 0.92, 3.8, (88, 108, 24, 24)),
                TreeObject("tree_0002", 200.0, 150.0, 218.0, 150.0, "plain", False, 0.88, 2.0, (188, 138, 24, 24), removed=True),
            ]
            wpath = WeightedPath(
                waypoints=(WeightedWaypoint(10.0, 20.0, False, 0.0), WeightedWaypoint(40.0, 20.0, True, 3.5)),
                total_cost=3.5,
                reachable=True,
            )
            pose = PoseEstimate(12.5, 22.5, 90.0, 3.2, 4.0, 0.91, "fused_orb")
            self.assertTrue(_serialize_pose(pose)["yaw_known"])
            unknown = PoseEstimate(12.5, 22.5, 0.0, 3.2, 35.0, 0.2, "kinematics", yaw_known=False)
            self.assertFalse(_serialize_pose(unknown)["yaw_known"])

            with MinimapStatePublisher(cache_root=td, max_hz=10.0, clock_fn=lambda: now[0], wall_ms_fn=lambda: wall_ms[0]) as pub:
                # 首帧立即落盘。
                self.assertTrue(
                    pub.publish(
                        active=True,
                        task_name="auto_woodcutting",
                        phase="navigate",
                        status_text="前往 tree_0001",
                        island_id="home_abcd1234",
                        planet_name="微风星",
                        pano_w=1024,
                        pano_h=489,
                        pose=pose,
                        current_path=wpath,
                        remaining_route_ids=["tree_0001"],
                        current_target_id="tree_0001",
                        progress={"done": 1, "total": 5, "fruit_done": 1},
                        trees=trees,
                        overrides_revision=2,
                    )
                )
                # 50ms < 100ms (10Hz) 同阶段被限频跳过。
                now[0] += 0.05
                self.assertFalse(pub.publish(active=True, phase="navigate", island_id="home_abcd1234"))
                # force=True 穿透限频立即写。
                wall_ms[0] += 50
                self.assertTrue(pub.publish(active=True, phase="navigate", island_id="home_abcd1234", force=True))
                # 阶段切换穿透限频立即写。
                now[0] += 0.01
                self.assertTrue(pub.publish(active=True, phase="chop", island_id="home_abcd1234", trees=trees, current_path=wpath))

                mid_data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(mid_data["schema_version"], MINIMAP_SCHEMA_VERSION)
                self.assertTrue(mid_data["active"])
                self.assertEqual(mid_data["phase"], "chop")
                self.assertEqual(len(mid_data["trees"]), 1)  # removed=True 已过滤
                self.assertTrue(mid_data["current_path"][1]["jump"])

            # 退出上下文自动写出 active=false 并清空 current_path/current_target_id。
            end_data = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(end_data["active"])
            self.assertEqual(end_data["phase"], "idle")
            self.assertEqual(end_data["island_id"], "home_abcd1234")
            self.assertEqual(end_data["current_path"], [])
            self.assertIsNone(end_data["current_target_id"])

    def test_poll_overrides_if_changed_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            changed0, ov0, rev0 = poll_overrides_if_changed(store, "home_1", 0)
            self.assertFalse(changed0)
            self.assertIsNone(ov0)
            self.assertEqual(rev0, 0)

            store.save_overrides("home_1", {"revision": 3, "excluded_ids": ["tree_0005"]})
            changed1, ov1, rev1 = poll_overrides_if_changed(store, "home_1", rev0)
            self.assertTrue(changed1)
            self.assertEqual(rev1, 3)
            assert ov1 is not None
            self.assertEqual(ov1["excluded_ids"], ["tree_0005"])

            changed2, ov2, rev2 = poll_overrides_if_changed(store, "home_1", rev1)
            self.assertFalse(changed2)
            self.assertIsNone(ov2)
            self.assertEqual(rev2, 3)

            # 空 island_id 安全返回未变化。
            self.assertEqual(poll_overrides_if_changed(store, "", 7), (False, None, 7))

    def test_island_cache_rejects_windows_reserved_device_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            for bad in ("CON", "con", "Prn", "AUX", "nul", "COM1", "com9", "LPT1", "lpt9", "con.txt", "a\x00b"):
                with self.assertRaises(ValueError):
                    store.island_dir(bad)
            self.assertEqual(store.island_dir("con_island_1234").name, "con_island_1234")
            self.assertEqual(store.island_dir("星布小岛_a1b2c3d4").name, "星布小岛_a1b2c3d4")


if __name__ == "__main__":
    unittest.main()


    def test_disabled_publisher_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "runtime" / "minimap_state.json"
            with MinimapStatePublisher(state_path=state_path, enabled=False) as pub:
                self.assertFalse(pub.publish(active=True, task_name="nav", phase="navigate", force=True))
            self.assertFalse(state_path.exists())
