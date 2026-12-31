"""P0 回归：建图标定回退守卫、`gathering.json` 键位节点补全、缩图帧差落稳。

对应 `docs/analysis/map-metric-review.md` §6 P0 与 `implementation-contract.md` §2.5 的 D 组任务：
1. `run_island_map_init` 写盘前不得用默认回退覆盖历史有效标定；
2. 5 个 `Obsyc_Key_*` 静态节点补齐（不动受保护的 `options/GameKeys.json` / `resource/pipeline/game_keys.json`）；
3. `_zoom_out_to_min` 由固定 0.32s 改为「最小 0.35s + 中心 640×360 ROI 帧差落稳」。
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.action._island_calibration import (
    KEEP_PREV_CALIBRATION_LOG,
    ZOOM_CLICK_POST_DELAY,
    ZOOM_SETTLE_INTERVAL,
    ZOOM_SETTLE_MAX_FRAMES,
    ZOOM_SETTLE_MIN_WAIT,
    frame_settle_delta,
    preserve_calibration_if_fallback,
    wait_zoom_settle,
)
from obsyc.agent.action.island_map import _zoom_out_to_min, run_island_map_init
from obsyc.agent.game_keys import DEFAULTS, GameKeys, node_name
from obsyc.agent.navigation.island_cache import IslandCacheStore, default_calibration
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, MAP_ZOOM_OUT_PT, IslandPanoramaCache

_KEY_NODES = {
    "Obsyc_Key_Forward": ("forward", "w"),
    "Obsyc_Key_Backward": ("backward", "s"),
    "Obsyc_Key_Left": ("left", "a"),
    "Obsyc_Key_Right": ("right", "d"),
    "Obsyc_Key_Sprint": ("sprint", "MouseRight"),
}


class _FakeRuntime:
    """最小 runtime 桩：按序吐帧并记录 `capture/sleep/click` 调用。"""

    def __init__(self, frames: list[np.ndarray], *, stopped: bool = False) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.stopped = stopped
        self.captures = 0
        self.sleeps: list[float] = []
        self.clicks: list[tuple[int, int, float]] = []

    def capture(self) -> np.ndarray:
        self.captures += 1
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx + 1 < len(self._frames):
            self._idx += 1
        return frame

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def click(self, x: int, y: int, **kwargs) -> bool:
        self.clicks.append((int(x), int(y), float(kwargs.get("post_delay", 0.0))))
        return True


class _VisibleSession:
    """`MapViewSession` 最小桩：缩图后帧是否判为地图。"""

    def __init__(self, visible: bool = True) -> None:
        self.visible = visible

    def is_visible(self, frame, *, runtime=None) -> bool:  # noqa: ARG002 - 协议占位
        return bool(self.visible and frame is not None)


def _flat(h: int = 720, w: int = 1280, value: int = 60) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _wrap_720(strip: np.ndarray) -> np.ndarray:
    frame = _flat(value=0)
    frame[72 : 72 + 398, 90 : 90 + 1120] = strip[:398, :1120]
    return frame


class _MapRuntime:
    """`run_island_map_init` 端到端所需的 runtime 桩（吐帧 + OCR + 日志）。"""

    def __init__(self, frames: list[np.ndarray], *, planet_name: str = "微风星") -> None:
        self._frames = list(frames)
        self._idx = 0
        self.planet_name = planet_name
        self.stopped = False
        self.logs: list[str] = []

    def capture(self) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx + 1 < len(self._frames):
            self._idx += 1
        return frame.copy()

    def sleep(self, seconds: float) -> None:
        del seconds

    def click(self, x: int, y: int, **kwargs) -> bool:
        del x, y, kwargs
        return True

    def ocr(self, *, roi=None, frame=None, **kwargs):
        del roi, frame, kwargs
        return [SimpleNamespace(text=self.planet_name, score=0.95)]

    def log(self, msg: str, **kwargs) -> None:
        del kwargs
        self.logs.append(str(msg))


class _StubDetector:
    name = "stub_v1"

    @staticmethod
    def detect(pano_rect_bgr: np.ndarray, *, meta=None) -> MapObjectResult:
        del pano_rect_bgr, meta
        return MapObjectResult()


class _MapSession:
    """`MapViewSession` 桩：`open()` 固定返回指定帧。"""

    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    @contextmanager
    def open(self, runtime):  # noqa: ARG002 - 协议占位
        del runtime
        yield self._frame.copy()

    @staticmethod
    def is_visible(frame, *, runtime=None) -> bool:
        del runtime
        return frame is not None


class CalibrationFallbackGuardTests(unittest.TestCase):
    def _prev(self) -> dict:
        cal = default_calibration()
        cal.update({
            "v_walk_px_s": 58.9, "v_sprint_px_s": 91.3, "deg_per_mouse_px": 0.0463,
            "calibrated": True, "source": "live_bench_v2", "self_player_name": "旧昵称",
        })
        return cal

    def test_fallback_keeps_previous_calibrated_values(self) -> None:
        prev, new = self._prev(), default_calibration()
        new.update({"self_player_name": "新昵称", "v_walk_px_s": 62.25, "deg_per_mouse_px": 0.06673})
        logs: list[str] = []

        kept = preserve_calibration_if_fallback(prev, new, logs.append)

        self.assertTrue(kept["calibrated"])
        self.assertEqual(kept["source"], "live_bench_v2")
        self.assertAlmostEqual(float(kept["v_walk_px_s"]), 58.9)
        self.assertAlmostEqual(float(kept["deg_per_mouse_px"]), 0.0463)
        # 仅同步最新昵称，其余保持历史有效值。
        self.assertEqual(kept["self_player_name"], "新昵称")
        self.assertEqual(len(logs), 1)
        self.assertIn(KEEP_PREV_CALIBRATION_LOG, logs[0])
        # 不污染入参，避免调用点继续持有回退字典。
        self.assertFalse(new["calibrated"])
        self.assertEqual(new["source"], "default")
        self.assertEqual(prev["self_player_name"], "旧昵称")

    def test_prev_without_name_keeps_old_name_when_new_name_empty(self) -> None:
        prev, new = self._prev(), default_calibration()
        kept = preserve_calibration_if_fallback(prev, new)
        self.assertEqual(kept["self_player_name"], "旧昵称")

    def test_successful_new_calibration_wins(self) -> None:
        prev, new = self._prev(), default_calibration()
        new.update({"v_walk_px_s": 61.0, "deg_per_mouse_px": 0.05, "calibrated": True, "source": "auto_los"})
        logs: list[str] = []

        kept = preserve_calibration_if_fallback(prev, new, logs.append)

        self.assertEqual(kept, new)
        self.assertEqual(logs, [])

    def test_no_previous_calibration_keeps_fallback(self) -> None:
        prev, new = default_calibration(), default_calibration()
        kept = preserve_calibration_if_fallback(prev, new)
        self.assertFalse(kept["calibrated"])
        self.assertEqual(kept["source"], "default")
        self.assertEqual(preserve_calibration_if_fallback({}, new), new)

    def test_guard_defaults_reason_in_log(self) -> None:
        prev = self._prev()
        logs: list[str] = []
        preserve_calibration_if_fallback(prev, {"calibrated": False, "fallback_reason": "no_open_los"}, logs.append)
        self.assertIn("no_open_los", logs[0])


class GatheringKeyNodesTests(unittest.TestCase):
    @staticmethod
    def _nodes() -> dict:
        path = ROOT / "resource" / "pipeline" / "gathering.json"
        raw = path.read_text(encoding="utf-8")

        def _no_dup(pairs):
            keys = [k for k, _ in pairs]
            dup = {k for k in keys if keys.count(k) > 1}
            if dup:
                raise AssertionError(f"gathering.json 存在重复键：{sorted(dup)}")
            return dict(pairs)

        return json.loads(raw, object_pairs_hook=_no_dup)

    def test_five_key_nodes_present_with_expected_bindings(self) -> None:
        nodes = self._nodes()
        for name, (action, key) in _KEY_NODES.items():
            self.assertIn(name, nodes)
            node = nodes[name]
            self.assertEqual(node.get("action"), "Custom")
            self.assertEqual(node.get("custom_action"), "PressConfiguredKeyAction")
            params = node.get("custom_action_param") or {}
            self.assertEqual(params.get("action"), action)
            self.assertEqual(params.get("key"), key)
            # 与 `agent/game_keys.py` 的默认键位完全一致（`parse_key` 不区分大小写），保证 C++ 层查询与回退值同源。
            self.assertEqual(str(params.get("key", "")).upper(), DEFAULTS[action][0].upper())
            self.assertEqual(node_name(action), name)

    def test_semantic_names_resolve_through_game_keys(self) -> None:
        nodes = self._nodes()
        for action, key in _KEY_NODES.values():
            self.assertEqual(nodes[node_name(action)]["custom_action_param"]["key"], key)
        movement = {GameKeys().get(a).code for a in ("forward", "backward", "left", "right")}
        self.assertEqual(len(movement), 4)

    def test_calibrate_motion_params_enable_auto_turn(self) -> None:
        # GUI 任务参数会覆盖 Python 默认值；仍写 720/0.8 会让双轴联立永远凑不满 75°（Carbon B1）。
        params = self._nodes()["Obsyc_CalibrateMotion"]["custom_action_param"]
        self.assertEqual(int(params.get("turn_mouse_dx")), 0)
        self.assertGreaterEqual(float(params.get("turn_walk_sec")), 1.0)

    def test_no_key_node_duplicated_across_pipeline_files(self) -> None:
        seen: dict[str, str] = {}
        for path in sorted((ROOT / "resource" / "pipeline").glob("*.json")):
            for name in json.loads(path.read_text(encoding="utf-8")):
                if name in _KEY_NODES:
                    self.assertNotIn(name, seen, f"{name} 同时出现在 {seen.get(name)} 与 {path.name}")
                    self.assertNotEqual(path.name, "game_keys.json")
                    seen[name] = path.name
        self.assertEqual(set(seen), set(_KEY_NODES))
        self.assertEqual(set(seen.values()), {"gathering.json"})


class ZoomSettleTests(unittest.TestCase):
    def test_frame_delta_zero_for_identical_frames(self) -> None:
        frame = _flat(value=90)
        self.assertEqual(frame_settle_delta(frame, frame.copy()), 0.0)

    def test_frame_delta_only_samples_center_roi(self) -> None:
        base = _flat()
        corners = base.copy()
        corners[:100, :100] = 250
        corners[-100:, -100:] = 0
        self.assertEqual(frame_settle_delta(base, corners), 0.0)
        center = base.copy()
        center[300:420, 600:680] = 250
        self.assertGreater(frame_settle_delta(base, center), 1.8)

    def test_frame_delta_treats_missing_or_mismatched_frames_as_unsettled(self) -> None:
        self.assertEqual(frame_settle_delta(None, _flat()), float("inf"))
        self.assertEqual(frame_settle_delta(_flat(), None), float("inf"))
        self.assertEqual(frame_settle_delta(_flat(), _flat(360, 640)), float("inf"))

    def test_settle_releases_on_second_capture(self) -> None:
        still = _flat(value=60)
        runtime = _FakeRuntime([still, still.copy(), _flat(value=200)])

        settled = wait_zoom_settle(runtime)

        self.assertIsNotNone(settled)
        self.assertEqual(runtime.captures, 2)  # 第 2 帧即落稳提前放行，不耗满 5 帧
        self.assertEqual(runtime.sleeps[0], ZOOM_SETTLE_MIN_WAIT)
        self.assertEqual(runtime.sleeps[1], ZOOM_SETTLE_INTERVAL)

    def test_settle_releases_on_third_capture_while_animation_ends(self) -> None:
        start, done = _flat(value=60), _flat(value=110)
        shaken = done.copy()
        shaken[200:420, 400:900] = 210
        self.assertGreater(frame_settle_delta(start, shaken), 1.8)
        runtime = _FakeRuntime([start, shaken, shaken.copy(), _flat(value=0)])

        settled = wait_zoom_settle(runtime)

        self.assertIsNotNone(settled)
        self.assertEqual(runtime.captures, 3)
        self.assertTrue(np.array_equal(settled, shaken))

    def test_settle_times_out_and_still_returns_last_frame(self) -> None:
        rng = np.random.default_rng(7)
        frames = [rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8) for _ in range(ZOOM_SETTLE_MAX_FRAMES + 3)]
        runtime = _FakeRuntime(frames)

        settled = wait_zoom_settle(runtime)

        self.assertIsNotNone(settled)
        self.assertEqual(runtime.captures, ZOOM_SETTLE_MAX_FRAMES)
        self.assertTrue(np.array_equal(settled, frames[ZOOM_SETTLE_MAX_FRAMES - 1]))
        self.assertEqual(len(runtime.sleeps), 1 + ZOOM_SETTLE_MAX_FRAMES)

    def test_settle_returns_none_when_stopped(self) -> None:
        runtime = _FakeRuntime([_flat(), _flat()], stopped=True)
        self.assertIsNone(wait_zoom_settle(runtime))
        self.assertEqual(runtime.captures, 0)

    def test_settle_degrades_to_single_capture_without_sleep(self) -> None:
        # 离线桩没有 `sleep`，无法按 80ms 节流 → 退化为单帧采集（保持旧行为）。
        frames = [_flat(value=10), _flat(value=60), _flat(value=120)]

        class _NoSleepRuntime:
            stopped = False

            def __init__(self) -> None:
                self.captures = 0

            def capture(self) -> np.ndarray:
                frame = frames[min(self.captures, len(frames) - 1)]
                self.captures += 1
                return frame

        runtime = _NoSleepRuntime()
        settled = wait_zoom_settle(runtime)

        self.assertEqual(runtime.captures, 1)
        self.assertTrue(np.array_equal(settled, frames[0]))

    def test_zoom_out_to_min_uses_settle_probe(self) -> None:
        still = _flat(value=70)
        runtime = _FakeRuntime([still, still.copy(), still.copy()])

        frame = _zoom_out_to_min(runtime, still, _VisibleSession(visible=True))

        self.assertEqual([(c[0], c[1]) for c in runtime.clicks], [MAP_ZOOM_OUT_PT, MAP_ZOOM_OUT_PT])
        self.assertEqual([c[2] for c in runtime.clicks], [ZOOM_CLICK_POST_DELAY, ZOOM_CLICK_POST_DELAY])
        self.assertEqual(runtime.sleeps[0], ZOOM_SETTLE_MIN_WAIT)
        self.assertEqual(runtime.captures, 2)
        self.assertTrue(np.array_equal(frame, still))

    def test_zoom_out_to_min_falls_back_when_map_not_visible(self) -> None:
        initial, other = _flat(value=10), _flat(value=20)
        runtime = _FakeRuntime([other, other.copy(), other.copy()])

        frame = _zoom_out_to_min(runtime, initial, _VisibleSession(visible=False))

        self.assertTrue(np.array_equal(frame, initial))


class InitCalibrationWriteGuardTests(unittest.TestCase):
    """端到端：真实 `run_island_map_init` 写盘路径不得用默认回退覆盖历史标定。"""

    @staticmethod
    def _pano() -> np.ndarray:
        return np.random.default_rng(21).integers(150, 235, size=(398, 1120, 3), dtype=np.uint8)

    def test_fallback_does_not_overwrite_previous_calibration_on_disk(self) -> None:
        pano = self._pano()
        frame = _wrap_720(pano)
        world = _flat(value=190)

        def _fake_build(cache_self, runtime, initial_frame, **kwargs):
            del runtime, initial_frame
            pre = kwargs.get("tile_preprocessor")
            strip = pre(pano) if callable(pre) else pano.copy()
            cache_self._set_pano_images(strip)
            cache_self.meta = {
                "version": 1, "tile_count": 4, "tile_w": strip.shape[1] - 40, "tile_h": strip.shape[0] - 40,
                "canvas_w": strip.shape[1], "canvas_h": strip.shape[0],
                "west_x": 10.0, "east_x": float(strip.shape[1] - 10), "scale": 1.0,
            }
            return True

        def _frames() -> list[np.ndarray]:
            return [world, frame, frame, frame, frame]

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(IslandPanoramaCache, "build_2d_grid_from_open_map", _fake_build):
                res1 = run_island_map_init(
                    _MapRuntime(_frames()), run_calibration=False, export_diagnostic=False,
                    cache_root=td, detector=_StubDetector(), map_session=_MapSession(frame),
                )
                self.assertTrue(res1.succeeded, res1.reason)
                island_id = res1.island_id
                store = IslandCacheStore(td)
                store.save_calibration(island_id, {
                    "v_walk_px_s": 58.9, "deg_per_mouse_px": 0.0463,
                    "calibrated": True, "source": "auto_los", "self_player_name": "测试玩家",
                })

                fallback = default_calibration()
                fallback.update({"self_player_name": "测试玩家", "fallback_reason": "no_open_los"})
                rt2 = _MapRuntime(_frames())
                with mock.patch("obsyc.agent.action.island_map.run_safe_auto_calibration", lambda *a, **k: dict(fallback)), \
                        mock.patch("obsyc.agent.action.island_map._try_build_motion_driver", lambda *a, **k: None):
                    res2 = run_island_map_init(
                        rt2, run_calibration=True, export_diagnostic=False,
                        cache_root=td, detector=_StubDetector(), map_session=_MapSession(frame),
                    )

                self.assertTrue(res2.succeeded, res2.reason)
                self.assertEqual(res2.island_id, island_id)
                saved = store.load_calibration(island_id)
                self.assertTrue(saved["calibrated"])
                self.assertEqual(saved["source"], "auto_los")
                self.assertAlmostEqual(float(saved["v_walk_px_s"]), 58.9)
                self.assertAlmostEqual(float(saved["deg_per_mouse_px"]), 0.0463)
                self.assertEqual(saved["self_player_name"], "测试玩家")
                # 任务结果同样回显历史有效标定，避免上层误报“默认回退”。
                self.assertTrue(res2.calibrated)
                self.assertTrue(any(KEEP_PREV_CALIBRATION_LOG in m for m in rt2.logs))


if __name__ == "__main__":
    unittest.main()
