"""岛屿三档移速与转向独立调试校准动作（`obsyc.calibrate_motion`）。

不重扫全岛，直接加载当前星球缓存地图，自动开 `M` 图挑选（或迁址至）无障碍纯平宽走廊，
逐段实测正常走 / 冲刺 / 慢走与大角度转镜比例，输出完整中文调试日志并原子写回 `calibration.json`。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.navigation.island_cache import IslandCacheStore, load_player_name, save_player_name
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
import cv2
from obsyc.agent.navigation.map_rectify import load_homography, match_existing_island_id
from obsyc.agent.navigation.map_session import MapViewSession
from obsyc.agent.navigation.motion_calibration import run_multi_speed_calibration, sanitize_calibration_dict
from obsyc.agent.navigation.player_locator import is_star_sea_island
from obsyc.agent.registration import agent_action

from .island_map import (
    _clean_player_name_token, _parse_bool, _try_build_motion_driver, _zoom_out_to_min, read_planet_name,
)


def normalize_frame_720(frame: Any) -> Any:
    """按高度等比归一化到 720p；已是 720p 时零拷贝直返。"""
    if frame is None or getattr(frame, "ndim", 0) < 2 or frame.size == 0 or frame.shape[0] == 720:
        return frame
    h, w = frame.shape[:2]
    tw = max(1, int(round(float(w) * 720.0 / float(h))))
    return cv2.resize(frame, (tw, 720), interpolation=(cv2.INTER_AREA if h > 720 else cv2.INTER_LINEAR))


@dataclass(frozen=True)
class CalibrateMotionResult:
    """独立移速/转向校准任务结构化结果。"""

    succeeded: bool
    reason: str = "ok"
    island_id: str = ""
    planet_name: str = ""
    calibration: dict[str, Any] | None = None


def _parse_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def run_calibrate_motion(
    runtime: Any,
    *,
    cache_root: Path | str | None = None,
    island_id: str = "",
    allow_relocate: bool = True,
    walk_sec: float = 1.4,
    sprint_sec: float = 1.2,
    slow_sec: float = 1.2,
    turn_mouse_dx: int = 0,
    turn_walk_sec: float = 1.2,
    dry_run: bool = False,
    motion_driver: Any | None = None,
    map_session: MapViewSession | None = None,
    probe_fn: Any | None = None,
) -> CalibrateMotionResult:
    """加载已有岛屿缓存并执行三档移速 + 大角度转镜校准，可选原子写回 `calibration.json`。"""
    first = runtime.capture()
    if first is not None and is_star_sea_island(
        normalize_frame_720(first), horizontal_scale=horizontal_scale_of(runtime),
    ):
        runtime.log("当前位于星海航行岛，暂不支持岛屿移速与转向校准。")
        return CalibrateMotionResult(False, "star_sea_unsupported")

    store = IslandCacheStore(cache_root)
    session = map_session if map_session is not None else MapViewSession()
    found_id = str(island_id or "").strip()
    planet_name = ""

    if not found_id:
        probe_cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        with session.open(runtime) as open_fr:
            if open_fr is None or getattr(runtime, "stopped", False):
                runtime.log("未能打开 M 大地图，移速与转向校准中止。")
                return CalibrateMotionResult(False, "map_open_failed")
            probe_cache.bind_horizontal_scale(horizontal_scale_of(runtime))
            planet_name = read_planet_name(runtime, normalize_frame_720(open_fr))
            cf = _zoom_out_to_min(runtime, open_fr, session)
            if cf is None:
                runtime.log("缩小 M 大地图期间任务被中断，校准中止。")
                return CalibrateMotionResult(False, "interrupted")
            strip = probe_cache.crop_map_strip(normalize_frame_720(cf))
            found_id = match_existing_island_id(store.root, planet_name, strip) or ""
        if not found_id:
            runtime.log(f"未找到星球「{planet_name}」的既有岛屿地图缓存，请先执行「岛屿地图初始化」。")
            return CalibrateMotionResult(False, "cache_not_found", planet_name=planet_name)

    pano, meta, grid, objs = (
        store.load_pano(found_id), store.load_meta(found_id) or {},
        store.load_grid(found_id), store.load_objects(found_id),
    )
    if pano is None or grid is None or objs is None:
        runtime.log(f"岛屿缓存「{found_id}」缺失底图、栅格或对象文件，无法执行校准。")
        return CalibrateMotionResult(False, "cache_corrupted", island_id=found_id, planet_name=planet_name)
    from obsyc.agent.navigation.game_cache_map import is_synthetic_cache_pano

    if is_synthetic_cache_pano(meta):
        runtime.log(f"岛屿缓存「{found_id}」仅包含纯缓存合成预览图，无法执行全景图像移速标定，请先完成 M 图建图。")
        return CalibrateMotionResult(False, "synthetic_cache_pano_unsupported", island_id=found_id, planet_name=planet_name)

    planet_name = str(meta.get("planet_name") or planet_name or found_id)
    pano_cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=float(meta.get("scale", 1.0) or 1.0))
    pano_cache._set_pano_images(pano)
    pano_cache.meta = dict(meta)
    pano_cache.restore_geometry(meta)
    # 底图/单应矩阵停留在建图比例，当前帧裁切与定位改用实时采集比例。
    pano_cache.bind_runtime_scale(horizontal_scale_of(runtime))
    h_rect = load_homography(meta, int(meta.get("tile_w", 1120) or 1120), int(meta.get("tile_h", 398) or 398))
    old_cal = sanitize_calibration_dict(store.load_calibration(found_id))
    self_name = _clean_player_name_token(str(old_cal.get("self_player_name") or ""), planet_name=planet_name) or load_player_name(store.root)

    avoid_pts = [(t.x, t.y) for t in objs.trees if not t.removed] + [(b.x, b.y) for b in objs.buildings]
    driver = _try_build_motion_driver(runtime) if motion_driver is None else motion_driver
    if driver is None:
        runtime.log("无法初始化前台键鼠驱动，移速与转向校准中止。")
        return CalibrateMotionResult(False, "no_driver", island_id=found_id, planet_name=planet_name)

    runtime.log(
        f"开始执行岛屿「{planet_name}」（{found_id}）三档移速与转向校准"
        f"（walk={walk_sec:.1f}s / sprint={sprint_sec:.1f}s / slow={slow_sec:.1f}s / turn_dx={int(turn_mouse_dx)}）……"
    )
    cal = run_multi_speed_calibration(
        runtime, pano_cache, grid, h_rect, map_session=session, motion_driver=driver,
        self_name=self_name, planet_name=planet_name,
        grid_rows=int(meta.get("grid_rows", 4) or 4), grid_cols=int(meta.get("grid_cols", 4) or 4),
        avoid_points=avoid_pts, allow_relocate=allow_relocate,
        walk_sec=walk_sec, sprint_sec=sprint_sec, slow_sec=slow_sec,
        turn_mouse_dx=int(turn_mouse_dx), turn_walk_sec=turn_walk_sec,
        base_calibration=old_cal, probe_fn=probe_fn, debug_log=runtime.log,
    )
    if self_name:
        cal["self_player_name"] = self_name
        if not dry_run:
            save_player_name(self_name, store.root)

    ok = bool(cal.get("calibrated"))
    if ok and not dry_run:
        store.save_calibration(found_id, cal)

    runtime.log(
        f"岛屿移速与转向校准{'完成' if ok else '回退默认'}（{planet_name}/{found_id}，dry_run={dry_run}）："
        f"walk={cal['v_walk_px_s']:.2f} px/s，sprint={cal['v_sprint_px_s']:.2f} px/s，"
        f"slow={cal['v_slow_walk_px_s']:.2f} px/s，deg/px={cal['deg_per_mouse_px']:.5f}，"
        f"hud_glow={cal.get('sprint_hud_detectable', False)}，corridor={cal.get('corridor_dist_px', 0)}px，"
        f"legs={len(cal.get('legs') or ())}。"
    )
    return CalibrateMotionResult(ok, "ok" if ok else str(cal.get("fallback_reason") or "fallback"), found_id, planet_name, cal)


@agent_action("obsyc.calibrate_motion")
class CalibrateMotionAction(CustomAction):
    """岛屿移速与转向独立调试校准动作。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "移速转向校准参数")
        runtime = Runtime(context)
        try:
            tdx = max(0, min(3200, int(params.get("turn_mouse_dx", 0))))
        except (TypeError, ValueError):
            tdx = 0  # 非法输入回退自动 90°，避免 720px（约 33°）让双轴联立永远不触发。
        return run_calibrate_motion(
            runtime,
            island_id=str(params.get("island_id") or ""),
            allow_relocate=_parse_bool(params.get("allow_relocate"), True),
            walk_sec=_parse_float(params.get("walk_sec"), 1.4, 0.5, 4.0),
            sprint_sec=_parse_float(params.get("sprint_sec"), 1.2, 0.5, 4.0),
            slow_sec=_parse_float(params.get("slow_sec"), 1.2, 0.5, 4.0),
            turn_mouse_dx=tdx,
            turn_walk_sec=_parse_float(params.get("turn_walk_sec"), 1.2, 0.3, 3.0),
            dry_run=_parse_bool(params.get("dry_run"), False),
        ).succeeded
