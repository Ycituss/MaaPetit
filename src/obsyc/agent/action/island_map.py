"""岛屿地图初始化/重建（`obsyc.island_map_init`）与增量更新（`obsyc.island_map_update`）。

职责边界（阶段 1）：
- 在 `M` 地图最小缩放下执行单帧梯形透视拉正 + 3×3~4×4 蛇形拼接 + 玩家掩膜；
- 生成加权 A* 栅格（`grid.npz`）与树/果树/建筑清单（`objects.json`）；
- 可选沿最长空旷 LOS 方向执行短距安全自动标定（`StallDetector` 触发立即丢弃回退默认值）；
- 更新模式与旧底图配准对齐，保留 `user_overrides.json`、`calibration.json` 与摇果后 `fruit` 树种；
- 全部工件原子写入 `cache/islands/<island_id>/`，并可选导出全英文图例 `diagnostic_map.png`。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import datetime as _dt
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.img_types import Frame, MaskBool, U8Array
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.game_view import click_hud, horizontal_scale_of, ocr_roi
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.navigation.island_cache import (
    IslandCacheStore, default_calibration, default_overrides, load_player_name,
    save_player_name, shift_overrides_rects,
)

from obsyc.agent.navigation.map_objects import (
    ClassicalVoxelObjectDetector, MapObjectDetector, MapObjectResult,
    merge_objects_incremental, render_diagnostic_overlay,
)
from obsyc.agent.navigation.minimap_bridge import MinimapStatePublisher
from obsyc.agent.navigation.pose_fusion import (
    locate_player_on_pano_720p, locate_player_on_pano_detailed, reprobe_player_on_map,
)
from obsyc.agent.navigation._panorama_spherical import SphericalUnwarpSpec, build_rigid_valid_mask_with_unwarp, clamp_reprobe_grid
from obsyc.agent.navigation._panorama_sweep import format_coverage_summary
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache, MAP_ZOOM_OUT_PT, estimate_bg_shift_robust
from obsyc.agent.navigation.map_rectify import (
    RectifyConfig, build_island_id, build_player_overlay_mask, build_trapezoid_homography,
    compute_center_dhash, estimate_trapezoid_from_image, mask_player_overlay,
    match_existing_island_id, rectify_map_tile, same_planet_name, slugify_planet_name,
)
from obsyc.agent.navigation.map_session import MapViewSession
from ._island_flat import (
    attach_terrain, attach_terrain_from_meta, filter_buildings_by_nav_world, try_flat_map_source,
)
from obsyc.agent.navigation.motion_calibration import (
    DEFAULT_DEG_PER_MOUSE_PX, DEG_PER_MOUSE_PX_MAX, DEG_PER_MOUSE_PX_MIN, find_open_calibration_corridor,
)
from obsyc.agent.navigation.odometry import StallDetector, scene_motion
from obsyc.agent.navigation.player_locator import (
    PlayerArrowPose, clean_player_name_token, detect_map_player_pose, is_star_sea_island,
)
from obsyc.agent.navigation.weighted_grid import (
    WeightedTraversableGrid, build_weighted_grid_from_panorama, choose_tree_approach_point,
)
from obsyc.agent.registration import agent_action
from ._island_calibration import ZOOM_CLICK_POST_DELAY, preserve_calibration_if_fallback, wait_zoom_settle

PLANET_NAME_ROI: tuple[int, int, int, int] = (20, 14, 240, 68)
_PLANET_NAME_STOPWORDS: tuple[str, ...] = ("区域负荷", "区域", "负荷", "地图", "返回", "友邻", "设施", "房屋")


@dataclass(frozen=True)
class IslandMapTaskResult:
    """建图/更新任务的结构化执行结果（便于日志汇总与离线单测断言）。"""

    succeeded: bool
    island_id: str = ""
    planet_name: str = ""
    tree_count: int = 0
    fruit_count: int = 0
    plain_count: int = 0
    building_count: int = 0
    calibrated: bool = False
    diagnostic_path: str = ""
    reason: str = ""


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, (bool, int, float)):
        return bool(val)
    text = str(val).strip().lower()
    return True if text in {"1", "true", "yes", "on"} else (False if text in {"0", "false", "no", "off"} else default)


def _parse_grid_dim(val: Any, default: int = 4) -> int:
    try:
        return max(2, min(12, int(val)))
    except (TypeError, ValueError):
        return default


def _same_planet_dir(island_id: str, planet_name: str | None) -> bool:
    """目录名的星球前缀是否与本次识别一致；不一致就宁可新建，绝不覆盖别的星球。"""
    want = slugify_planet_name(planet_name)
    if want in ("", "home", "island"):
        return True
    prefix = island_id.rsplit("_", 1)[0] if "_" in island_id else island_id
    return same_planet_name(prefix, planet_name)


def read_planet_name(runtime: Any, map_frame: Frame | None, *, horizontal_scale: float | None = None) -> str:
    """OCR `M` 地图左上角星球名；识别失败回退 `"home"`。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if map_frame is None or not callable(ocr_fn):
        return "home"
    # ROI 锚定交给 Runtime.ocr；显式 horizontal_scale 仅为兼容旧调用签名。
    del horizontal_scale
    try:
        # 传参考 ROI + HUD 锚，让 Runtime 只做一次 hud_roi 映射；手动映射后再走 auto 会二次偏移。
        hits = ocr_roi(
            ocr_fn, roi=PLANET_NAME_ROI, frame=map_frame, anchor="hud",
        ) or ()
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return "home"
    for hit in hits:
        text = "".join(str(getattr(hit, "text", hit) or "").split())
        if len(text) >= 2 and not any(sw in text for sw in _PLANET_NAME_STOPWORDS):
            return text[:24]
    return "home"


def _clean_player_name_token(raw: str, *, planet_name: str | None = None) -> str:
    """委托 `player_locator.clean_player_name_token` 统一过滤空白/标点/纯数字/单字符噪声/停用词。"""
    return clean_player_name_token(raw, planet_name=planet_name)


def _read_self_name(runtime: Any, frame: Frame, pose: PlayerArrowPose | None) -> str:
    """读取玩家头顶昵称并严格过滤低置信度（`< 0.60`）/单字符/纯数字 OCR 噪声。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if pose is None or not callable(ocr_fn):
        return ""
    try:
        # pose.name_roi 已是压缩帧坐标，world 锚避免默认 auto 并集把识别框扩宽。
        hits = ocr_roi(ocr_fn, roi=pose.name_roi, frame=frame, anchor="world") or ()
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return ""
    valid_parts: list[str] = []
    for h in hits:
        score = getattr(h, "score", None)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and float(score) < 0.60:
            continue
        tok = _clean_player_name_token(str(getattr(h, "text", h) or ""))
        if tok:
            valid_parts.append(tok)
    joined = "".join(valid_parts)[:16]
    return _clean_player_name_token(joined)


def _zoom_out_to_min(runtime: Any, initial_frame: Frame, session: MapViewSession) -> Frame | None:
    click_fn = getattr(runtime, "click", None)
    if not callable(click_fn) and not callable(getattr(runtime, "click_hud", None)):
        return initial_frame
    for _ in range(2):
        if runtime.stopped:
            return None
        click_hud(runtime, MAP_ZOOM_OUT_PT[0], MAP_ZOOM_OUT_PT[1], post_delay=ZOOM_CLICK_POST_DELAY)
    nxt = wait_zoom_settle(runtime)
    return nxt if (nxt is not None and session.is_visible(nxt, runtime=runtime)) else initial_frame


def _player_mask_for_strip(strip_bgr: Frame) -> Frame | None:
    pose = detect_map_player_pose(strip_bgr, apply_ui_mask=False)
    return None if pose is None else build_player_overlay_mask(strip_bgr, pose, pad_px=4)


def _clean_residual_player(pano_bgr: Frame) -> Frame:
    """若单帧区域无重叠瓦片覆盖导致玩家三角残留，用 inpaint 清理供物体检测。"""
    pose = detect_map_player_pose(pano_bgr, apply_ui_mask=False)
    return pano_bgr if pose is None else mask_player_overlay(pano_bgr, pose, pad_px=4)


def _locate_player_on_pano(
    pano_cache: IslandPanoramaCache, frame: Frame, h_rect: Frame,
    *, ocr_fn: Any = None, self_name: str | None = None,
) -> tuple[tuple[float, float], float] | None:
    """委托 `pose_fusion.locate_player_on_pano_720p` 在 1280×720 全画幅定位并映射至全景。"""
    hit = locate_player_on_pano_720p(pano_cache, frame, h_rect, ocr_fn=ocr_fn, self_name=self_name, min_conf=0.38)
    return None if hit is None else (hit[0], hit[1])


def find_longest_open_direction(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float],
    *, min_dist_px: float | None = None, step_px: float = 3.0, max_dist_px: float = 160.0,
    avoid_points: Any = (),
) -> tuple[float, float] | None:
    """沿 16 个罗盘方向挑选无障碍直道；优先 `±2` 格纯平低代价格，无结果时回退 `±1` 格兼容窄通道。"""
    min_req = float(grid.resolution_px * 4) if min_dist_px is None else float(min_dist_px)
    wide = find_open_calibration_corridor(
        grid, start_xy, min_dist_px=min_req, max_dist_px=max_dist_px, clearance_cells=2,
        max_cell_cost=1.25, require_flat=True, step_px=step_px, avoid_points=avoid_points,
    )
    if wide is not None:
        return wide
    return find_open_calibration_corridor(
        grid, start_xy, min_dist_px=min_req, max_dist_px=max_dist_px, clearance_cells=1,
        max_cell_cost=float("inf"), require_flat=False, step_px=step_px, avoid_points=avoid_points,
    )


def _angle_diff_deg(a: float, b: float) -> float:
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _walk_with_stall_guard(
    runtime: Any, motion_driver: Any, duration_s: float, sd: StallDetector,
) -> tuple[float, bool]:
    """按住前进并周期喂帧给 `StallDetector`，返回 `(elapsed_s, stalled)`。"""
    prev_fr = runtime.capture()
    sd.reset(frame=prev_fr, now=0.0, reset_ticks=True)
    elapsed, stalled = 0.0, False
    motion_driver.move(1.0, 0.0)
    try:
        while elapsed < float(duration_s) and not runtime.stopped:
            dt = min(0.25, float(duration_s) - elapsed)
            runtime.sleep(dt)
            elapsed += dt
            cur_fr = runtime.capture()
            if sd.record(scene_motion(prev_fr, cur_fr)):
                stalled = True
                break
            prev_fr = cur_fr
    finally:
        motion_driver.move(0.0, 0.0)
    return (elapsed, stalled)


def _unpack_probe_pose(
    raw: tuple[tuple[float, float], float] | tuple[tuple[float, float], float, bool],
) -> tuple[tuple[float, float], float, bool]:
    """兼容旧 2 元组 `(xy, yaw)`（视作 `yaw_known=True`）与新 3 元组 `(xy, yaw, yaw_known)`。"""
    if len(raw) >= 3:
        return (raw[0], float(raw[1]), bool(raw[2]))
    return (raw[0], float(raw[1]), True)


def _probe_pano_pose(
    map_session: MapViewSession, runtime: Any, pano_cache: IslandPanoramaCache,
    h_rect: Frame, self_name: str, *, planet_name: str | None = None,
    predicted_xy: tuple[float, float] | None = None, grid_rows: int = 4, grid_cols: int = 4,
) -> tuple[tuple[float, float], float, bool] | None:
    if callable(getattr(runtime, "swipe", None)):
        eff_r, eff_c = clamp_reprobe_grid(pano_cache.meta, grid_rows, grid_cols)
        anc = reprobe_player_on_map(
            runtime, pano_cache, h_rect, predicted_xy=predicted_xy, self_name=self_name or None,
            planet_name=planet_name, grid_rows=eff_r, grid_cols=eff_c, map_session=map_session,
        )
        return None if anc is None else ((anc.x, anc.y), anc.yaw_deg, bool(anc.yaw_known))
    with map_session.open(runtime) as mframe:
        if mframe is None:
            return None
        zoomed = _zoom_out_to_min(runtime, mframe, map_session)
        if zoomed is None:
            return None
        det = locate_player_on_pano_detailed(
            pano_cache, zoomed, h_rect, ocr_fn=getattr(runtime, "ocr", None),
            self_name=self_name or None, planet_name=planet_name, min_conf=0.38,
        )
        return None if (det is None or det.pano_xy is None) else (det.pano_xy, det.yaw_deg, bool(det.yaw_known))


def _build_rigid_valid_mask(pano_bgr: Frame, meta: dict[str, Any] | None) -> MaskBool | None:
    """`rigid_3dof` 旋转/球面展平全景剔除外围纯黑未覆盖与 remap 楔形区并内缩 2px。"""
    return build_rigid_valid_mask_with_unwarp(pano_bgr, meta)


def run_safe_auto_calibration(
    runtime: Any, pano_cache: IslandPanoramaCache, grid: WeightedTraversableGrid,
    start_pose_pano: tuple[tuple[float, float], float] | tuple[tuple[float, float], float, bool] | None,
    h_rect: Frame, *, map_session: MapViewSession, motion_driver: Any | None = None,
    self_name: str = "", planet_name: str | None = None, start_yaw_known: bool | None = None,
    grid_rows: int = 4, grid_cols: int = 4, walk_sec: float = 1.2, turn_mouse_dx: int = 360,
    turn_walk_sec: float = 0.40, stall_detector: StallDetector | None = None,
    base_calibration: dict[str, Any] | None = None, avoid_points: Any = (),
) -> dict[str, Any]:
    """两段式安全自动标定：先直行测 `v_walk` 并对齐角色/相机角 `mid_yaw`，再大角度转镜+短步测 `deg_per_mouse_px`。"""
    cal = default_calibration()
    if base_calibration:
        cal.update(base_calibration)
    if self_name:
        cal["self_player_name"] = self_name

    def _fallback(reason: str = "") -> dict[str, Any]:
        cal["calibrated"] = False
        cal["source"] = "default"
        if reason:
            cal["fallback_reason"] = reason
        return cal

    if start_pose_pano is None or motion_driver is None or runtime.stopped:
        return _fallback()
    start_xy, start_yaw, inferred_yk = _unpack_probe_pose(start_pose_pano)
    s_yk = inferred_yk if start_yaw_known is None else bool(start_yaw_known)
    open_dir = find_longest_open_direction(grid, start_xy, avoid_points=avoid_points)
    if open_dir is None:
        return _fallback("no_open_los")

    # 起点航向未知（占位 0°）时跳过盲目转镜，直接短走测 v_walk 避免反向撞墙。
    align_dx = (
        int(round(_angle_diff_deg(start_yaw, open_dir[0]) / max(0.05, float(cal.get("deg_per_mouse_px", DEFAULT_DEG_PER_MOUSE_PX)))))
        if s_yk else 0
    )
    sd = stall_detector if stall_detector is not None else StallDetector(min_dt=0.20, threshold=1.5, max_ticks=2)
    try:
        if abs(align_dx) >= 4:
            motion_driver.turn(align_dx, 0)
            runtime.sleep(0.10)
        elapsed_1, stalled_1 = _walk_with_stall_guard(runtime, motion_driver, walk_sec, sd)
    finally:
        motion_driver.release_all()

    if stalled_1 or runtime.stopped or elapsed_1 < 0.35:
        return _fallback("stall_detected" if stalled_1 else "interrupted")

    mid_raw = _probe_pano_pose(
        map_session, runtime, pano_cache, h_rect, self_name,
        planet_name=planet_name, predicted_xy=start_xy, grid_rows=grid_rows, grid_cols=grid_cols,
    )
    if mid_raw is None:
        return _fallback("end_pose_lost")
    mid_xy, mid_yaw, mid_yk = _unpack_probe_pose(mid_raw)
    dist_1 = math.hypot(mid_xy[0] - start_xy[0], mid_xy[1] - start_xy[1])
    v_walk = dist_1 / max(0.35, elapsed_1)
    # 要求直线位移 >= 8px 且速度 >= 8.0 px/s，防止 ~4px 定位抖动/卡滞被误标成极慢速（如实机 3.365）。
    if dist_1 < 8.0 or not (8.0 <= v_walk <= 180.0):
        return _fallback("speed_out_of_range")
    # sprint/walk = 1.4186；旧的 1.55 高估 9.3%。
    cal["v_walk_px_s"], cal["v_sprint_px_s"] = round(v_walk, 3), round(v_walk * 1.4186, 3)

    # 第二段：优先用 start->mid 与 mid->end 真实位移夹角（抗橙三角锯齿），短步回退橙三角并限幅 [0.08, 0.45]。
    tdx = int(turn_mouse_dx)
    if mid_yk and abs(tdx) >= 20 and float(turn_walk_sec) > 0.0 and not runtime.stopped:
        try:
            motion_driver.turn(tdx, 0)
            runtime.sleep(0.10)
            elapsed_2, stalled_2 = _walk_with_stall_guard(runtime, motion_driver, turn_walk_sec, sd)
        finally:
            motion_driver.release_all()
        if not stalled_2 and not runtime.stopped and elapsed_2 >= 0.15:
            end_raw = _probe_pano_pose(
                map_session, runtime, pano_cache, h_rect, self_name,
                planet_name=planet_name, predicted_xy=mid_xy, grid_rows=grid_rows, grid_cols=grid_cols,
            )
            if end_raw is not None:
                end_xy, end_yaw, end_yk = _unpack_probe_pose(end_raw)
                dist_2 = math.hypot(end_xy[0] - mid_xy[0], end_xy[1] - mid_xy[1])
                if dist_1 >= 18.0 and dist_2 >= 18.0:
                    b1 = math.degrees(math.atan2(mid_xy[0] - start_xy[0], -(mid_xy[1] - start_xy[1]))) % 360.0
                    b2 = math.degrees(math.atan2(end_xy[0] - mid_xy[0], -(end_xy[1] - mid_xy[1]))) % 360.0
                    signed_dyaw = _angle_diff_deg(b1, b2)
                else:
                    signed_dyaw = _angle_diff_deg(mid_yaw, end_yaw) if end_yk else 0.0
                if signed_dyaw * float(tdx) > 0.0 and abs(signed_dyaw) >= 4.0:
                    est_deg = abs(signed_dyaw) / float(abs(tdx))
                    if DEG_PER_MOUSE_PX_MIN <= est_deg <= DEG_PER_MOUSE_PX_MAX:
                        cal["deg_per_mouse_px"] = round(est_deg, 5)
    cal["calibrated"], cal["source"] = True, "auto_los"
    cal.pop("fallback_reason", None)
    return cal


def _align_panorama_shift(old_pano: Frame, new_pano: Frame) -> tuple[bool, float, float, float]:
    """估计 `new_pano` 相对 `old_pano` 的背景平移 `(ok, dx, dy, conf)`，兼容两图尺寸不等。"""
    oh, ow = old_pano.shape[:2]
    nh, nw = new_pano.shape[:2]
    if (oh, ow) == (nh, nw):
        return estimate_bg_shift_robust(old_pano, new_pano)
    ch, cw = min(oh, nh), min(ow, nw)
    if min(ch, cw) >= 48:
        ok, dx, dy, conf = estimate_bg_shift_robust(old_pano[:ch, :cw], new_pano[:ch, :cw])
        if ok:
            return (True, dx, dy, conf)
    og = cv2.cvtColor(old_pano, cv2.COLOR_BGR2GRAY) if old_pano.ndim == 3 else old_pano
    ng = cv2.cvtColor(new_pano, cv2.COLOR_BGR2GRAY) if new_pano.ndim == 3 else new_pano
    th, tw = max(24, min(int(oh * 0.55), nh - 2)), max(24, min(int(ow * 0.55), nw - 2))
    if th >= nh or tw >= nw or float(np.std(og)) < 2.0 or float(np.std(ng)) < 2.0:
        return (False, 0.0, 0.0, 0.0)
    ox0, oy0 = (ow - tw) // 2, (oh - th) // 2
    res = cv2.matchTemplate(ng, og[oy0 : oy0 + th, ox0 : ox0 + tw], cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    if not math.isfinite(float(mv)) or float(mv) < 0.45:
        return (False, 0.0, 0.0, max(0.0, float(mv)) if math.isfinite(float(mv)) else 0.0)
    return (True, float(ml[0] - ox0), float(ml[1] - oy0), float(mv))


def _refresh_approach_points(obj_result: MapObjectResult, grid: WeightedTraversableGrid) -> MapObjectResult:
    trees = [
        t if t.removed else replace(t, **dict(zip(("approach_x", "approach_y"), choose_tree_approach_point(grid, t.x, t.y))))
        for t in obj_result.trees
    ]
    return replace(obj_result, trees=trees)


def _format_rejection_summary(meta: dict[str, Any], rejections: list[tuple[int, str, float]] | None = None) -> str:
    items = rejections if rejections else (meta.get("rejections") or ())
    reasons = [str(it[1]) for it in items if isinstance(it, (list, tuple)) and len(it) >= 2]
    if not reasons:
        return "collapsed_or_aborted"
    cnt = Counter(reasons)
    return ", ".join(f"{r}×{n}" for r, n in cnt.most_common(5))


def _dump_debug_tiles(target_dir: Path, tiles: list[Frame], *, max_tiles: int = 48) -> str:
    """将调试瓦片经 `diagnostic_image(..., full_frame=True)` 遮黑 UID 后原子写入 `debug_tiles/`（最多 48 块）。"""
    if not tiles:
        return ""
    try:
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        for idx, tile in enumerate(tiles[: max(1, int(max_tiles))]):
            if tile is None or not getattr(tile, "size", 0):
                continue
            sanitized, _ = diagnostic_image(tile, full_frame=True)
            ok, enc = cv2.imencode(".png", sanitized)
            if not ok or enc is None:
                continue
            dst = target_dir / f"tile_{idx:02d}.png"
            fd, tmp_name = tempfile.mkstemp(prefix=".tile_", suffix=".tmp", dir=str(target_dir))
            try:
                with os.fdopen(fd, "wb") as fp:
                    fp.write(enc.tobytes())
                os.replace(tmp_name, dst)
            except OSError:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        return str(target_dir)
    except OSError:
        return ""


def _sweep_2d_rectified(
    pano_cache: IslandPanoramaCache, runtime: Any, center_frame: Frame, session: MapViewSession,
    h_rect: Frame, rows: int, cols: int, *, rigid_mode: bool = True, auto_expand: bool = True,
    spherical_unwarp: Any = None,
) -> bool:
    is_eye = bool(np.allclose(np.asarray(h_rect, dtype=np.float64), np.eye(3), atol=1e-5))
    unwarp = SphericalUnwarpSpec() if (rigid_mode and is_eye and spherical_unwarp is None) else spherical_unwarp
    ok = pano_cache.build_2d_grid_from_open_map(
        runtime, center_frame, rows=rows, cols=cols, anchor_nw=True,
        is_map_visible_fn=lambda fr: session.is_visible(fr, runtime=runtime), normalize_zoom=False,
        tile_preprocessor=None if is_eye else (lambda s: rectify_map_tile(s, h_rect)),
        player_mask_fn=_player_mask_for_strip, rigid_mode=bool(rigid_mode),
        auto_expand=bool(auto_expand), max_expand_rows=12, max_expand_cols=8, spherical_unwarp=unwarp,
    )
    collapsed = pano_cache.is_collapsed()
    if ok and pano_cache.pano_bgr is not None and not collapsed:
        return True
    md = pano_cache.meta or {}
    raw = int(md.get("raw_tile_count", len(pano_cache.last_raw_tiles)) or 0)
    used = int(md.get("tile_count", 0) or 0)
    summary = _format_rejection_summary(md, pano_cache.last_stitch_rejections)
    runtime.log(f"全景拼接失败：采集 {raw} 块仅成功挂接 {used} 块（拒绝原因：{summary}），未覆盖旧缓存。")
    return False


# 拉正后每格像素数，对齐 BPP `rectCellPx`。栅格分辨率同步取这个值，
# 于是栅格格数恒等于 cells_x×cells_y，与 game cache 的 208×144 天然对齐。
RECT_CELL_PX = 32


def _grid_line_exclusion(pano_w: int, pano_h: int, grid: Any, cell_px: int) -> U8Array:
    """拉正图上「区块边界 + 绿色网格线」的掩膜，建栅格时用作排除区。

    不排除的话，绿色网格线会在加权栅格里被当成可走地形，寻路会沿网格线跑；
    区块边界本身还会把 0.6 m 的格子劈成两半。
    """
    mask = np.full((pano_h, pano_w), 255, dtype=np.uint8)
    border = max(2, cell_px // 8)
    chunk_px = int(grid.chunk_size) * int(cell_px)
    for k in range(grid.chunks_x + 1):
        x = k * chunk_px
        mask[:, max(0, x - border):min(pano_w, x + border)] = 0
    for k in range(grid.chunks_y + 1):
        y = k * chunk_px
        mask[max(0, y - border):min(pano_h, y + border), :] = 0
    return mask


# 整岛 world grid 是 13×9 chunk；超过这个量级说明网格检测被纹理骗了。
MAX_PANO_CHUNKS_X = 20
MAX_PANO_CHUNKS_Y = 16
PANO_MAX_DIM = 4096


def _rectify_pano_by_chunk_grid(
    runtime: Any, pano: Frame, resolution_px: int, *,
    already_cropped_valid: bool = False, valid_mask: Frame | None = None,
    cache_world: Any = None,
) -> tuple[Frame, Frame | None, dict[str, Any] | None]:
    """裁黑边 → 检测 16×16 区块网格（有游戏缓存时逐区块/逐格锁定全岛范围，含北部扩建区块）→ 分段线性拉正 → 填黑块。"""
    from obsyc.agent.navigation.flat_map import detect_chunk_grid, rectify_to_square_chunks
    from ._island_flat import _largest_valid_rect, _repair_black_holes

    # 限边：扫描拼出来的画布可能有几亿像素，检测会卡死。
    h, w = pano.shape[:2]
    if max(h, w) > PANO_MAX_DIM:
        scale = PANO_MAX_DIM / float(max(h, w))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        pano = cv2.resize(pano, new_size, interpolation=cv2.INTER_AREA)
        if valid_mask is not None and valid_mask.shape[:2] == (h, w):
            valid_mask = cv2.resize(valid_mask, new_size, interpolation=cv2.INTER_NEAREST)
        runtime.log(f"拼接画布过大（{w}×{h}），已缩放到 {pano.shape[1]}×{pano.shape[0]} 后继续。")

    # 仅对未做几何掩膜裁剪的旧拼接图做亮度裁黑边；BPP 蛇形拼接已用几何 valid_mask 裁完，
    # 再按亮度 `<= 6` 裁会把底部深色阴影/悬崖误判为黑边从而切掉整条下方地图。
    if not already_cropped_valid:
        h, w = pano.shape[:2]
        valid_px = pano.max(axis=2) > 6
        rect_box = _largest_valid_rect(valid_px)
        if rect_box is not None:
            x, y, rw, rh = rect_box
            if rw >= 32 and rh >= 32 and (rw * rh) < (w * h):
                pano = np.ascontiguousarray(pano[y:y + rh, x:x + rw])
                if valid_mask is not None and valid_mask.shape[:2] == (h, w):
                    valid_mask = np.ascontiguousarray(valid_mask[y:y + rh, x:x + rw])
                runtime.log(f"已裁掉外围未覆盖黑边：{w}×{h} → {rw}×{rh}。")

    grid = detect_chunk_grid(pano)
    if grid is None:
        runtime.log("[警告] 未检测到 16×16 区域加载网格，无法拉正；格尺度会随位置漂移。")
        return pano, None, None
    if grid.chunks_x > MAX_PANO_CHUNKS_X or grid.chunks_y > MAX_PANO_CHUNKS_Y:
        runtime.log(
            f"[警告] 区块网格异常（{grid.chunks_x}×{grid.chunks_y} chunk），"
            f"跳过拉正并保留原始拼接图。"
        )
        return pano, None, None

    aligned_with_cache = False
    if cache_world is not None:
        try:
            from obsyc.agent.navigation.game_cache_map import align_chunk_grid_to_world
            aligned_grid, (res_dc, res_dr), align_score = align_chunk_grid_to_world(
                pano, grid, cache_world, valid_mask=valid_mask,
            )
            if align_score > 0.25:
                grid = aligned_grid
                aligned_with_cache = True
                wg_c = cache_world.grid
                runtime.log(
                    f"区块与游戏缓存逐格对齐：{grid.chunks_x}×{grid.chunks_y} 区块 = {grid.cells_x}×{grid.cells_y} 格"
                    f"（gx={wg_c.gx_min}..{wg_c.gx_min + wg_c.width}, gz={wg_c.gz_min}..{wg_c.gz_min + wg_c.height}，"
                    f"逐格核验偏差=({res_dc:+d},{res_dr:+d}) 格，匹配分={align_score:.3f}）"
                )
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception as exc:
            runtime.log(f"[警告] 区块与游戏缓存对齐回退纯视觉网格（{exc}）。")

    rect, valid = rectify_to_square_chunks(pano, grid, cell_px=int(resolution_px), valid_mask=valid_mask)
    rect, holes = _repair_black_holes(rect)
    if holes:
        runtime.log(f"已填补 {holes} 个未覆盖像素。")
    # 已与游戏缓存逐格 1:1 锁定时，可行走域由 NVDB 精确接管，不因相机边缘视口止点误封北端/南端海角。
    out_valid = None if aligned_with_cache else valid
    runtime.log(
        f"区块网格已拉正：{grid.chunks_x}×{grid.chunks_y} 区块 = {grid.cells_x}×{grid.cells_y} 格，"
        f"{pano.shape[1]}×{pano.shape[0]} px → {rect.shape[1]}×{rect.shape[0]} px"
        f"（区块 {grid.chunk_width_px:.1f}×{grid.chunk_height_px:.1f} px）"
    )
    return rect, out_valid, grid.to_dict()


def _probe_game_cache_world(
    runtime: Any, meta: dict[str, Any], root: Path | str | None,
) -> tuple[Any, Any]:
    """探测并加载完整范围（含北部扩建区块）的本地 BTID/NVDB 游戏缓存，同时把元数据写入 `meta`。"""
    try:
        from obsyc.agent.navigation.game_cache import WorldGrid
        from obsyc.agent.navigation.game_cache_map import (
            account_cache_tag,
            check_existing_cache_account,
            redact_sensitive_path_text,
            resolve_active_cache_uid,
            select_cache_set,
            world_grid_meta,
        )
        info = meta["game_cache"] if isinstance(meta.get("game_cache"), dict) else {}
        eff_root = root if root is not None else info.get("root")
        active_uid = resolve_active_cache_uid(runtime)
        acct_status = check_existing_cache_account(
            meta,
            island_id=str(meta.get("island_id") or ""),
            active_uid=active_uid,
            cache_root=eff_root,
        )
        if acct_status != "ok":
            runtime.log(f"[警告] 既有岛屿缓存归属校验未通过（{acct_status}），已跳过跨账号游戏缓存高程加载。")
            return None, None
        meta_uid = str(info.get("uid") or "").strip()
        eff_uid = active_uid or meta_uid
        chosen = select_cache_set(
            eff_root,
            uid=eff_uid,
            scene=info.get("scene") if info.get("scene") is not None else 2,
            map_id=info.get("map_id"),
            strict_multi_account=True,
        )
        if chosen is None or chosen.nav_path is None:
            runtime.log("[警告] 未找到可用的游戏缓存（navmesh 缺失），本次建图将没有高程数据。")
            return None, None
        # 始终重扫 BTID+NVDB 全量边界（修复旧缓存硬编码 height=144 丢失北部扩建区块的问题）。
        inferred_wg = chosen.infer_world_grid()
        existing_wg = WorldGrid.from_meta(meta.get("world_grid")) if isinstance(meta.get("world_grid"), dict) else None
        if existing_wg is not None and existing_wg.width >= inferred_wg.width and existing_wg.height >= inferred_wg.height:
            target_wg = existing_wg
        else:
            target_wg = inferred_wg
        world = chosen.to_world_grid(grid=target_wg, samples=4)
        wg_dict = world_grid_meta(world.grid)
    except (TaskStopped, GameWindowClosed):
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        from obsyc.agent.navigation.game_cache_map import redact_sensitive_path_text

        runtime.log(f"[警告] 读取游戏缓存高程失败（{redact_sensitive_path_text(exc)}），本次建图将没有高程数据。")
        return None, None
    acct_tag = account_cache_tag(chosen.uid)
    if acct_tag:
        meta["account_tag"] = acct_tag
        wg_dict["account_tag"] = acct_tag
    meta["game_cache"] = {
        "root": str(chosen.root), "uid": chosen.uid,
        "account_tag": acct_tag,
        "scene": chosen.scene, "map_id": chosen.map_id,
        "layers": sorted(world.layers),
    }
    meta["world_grid"] = wg_dict
    runtime.log(
        f"已加载完整游戏缓存：{chosen.prefix}（navmesh={chosen.nav_path.name}，"
        f"gx={wg_dict['gx_min']}..{wg_dict['gx_min'] + wg_dict['width']}, "
        f"gz={wg_dict['gz_min']}..{wg_dict['gz_min'] + wg_dict['height']}，"
        f"{wg_dict['width']}×{wg_dict['height']} 格 @ {wg_dict['meters_per_cell']} m）"
    )
    return chosen, world


def _inject_game_cache_meta(runtime: Any, meta: dict[str, Any], root: Path | str | None) -> bool:
    """兼容旧入口：把 M 图建图缺失的游戏缓存信息补进 meta。"""
    if isinstance(meta.get("game_cache"), dict) and isinstance(meta.get("world_grid"), dict):
        return True
    chosen, _ = _probe_game_cache_world(runtime, meta, root)
    return chosen is not None


def _save_island_artifacts(
    store: IslandCacheStore, island_id: str, clean_pano: Frame, center_rect: Frame,
    meta: dict[str, Any], grid: WeightedTraversableGrid, obj_result: MapObjectResult,
    overrides: dict[str, Any], *, calibration: dict[str, Any] | None = None, export_diagnostic: bool = True,
) -> str:
    store.save_pano(island_id, clean_pano)
    store.save_center_thumb(island_id, center_rect)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, obj_result)
    store.save_overrides(island_id, overrides)
    if calibration is not None:
        store.save_calibration(island_id, calibration)
    _publish_ready_snapshot(store, island_id, clean_pano, meta, obj_result, overrides)
    if not export_diagnostic:
        return ""
    return str(store.save_diagnostic(island_id, render_diagnostic_overlay(clean_pano, grid, obj_result, overrides=overrides)))


def _publish_ready_snapshot(
    store: IslandCacheStore, island_id: str, pano: Frame,
    meta: dict[str, Any], obj_result: MapObjectResult, overrides: dict[str, Any],
) -> None:
    """建图/更新完成后发布一帧 `phase="ready"` 摘要快照并置 `active=false`。"""
    active = [t for t in obj_result.trees if not t.removed]
    ph, pw = pano.shape[:2]
    runtime_base = store.root.parent if store.root.name == "islands" else store.root
    try:
        # 单次原子写出 active=False 的 ready 摘要，避免先写 True 再 close() 写 False 导致 auto_show 瞬时闪现。
        pub = MinimapStatePublisher(cache_root=runtime_base)
        pub.publish(
            active=False, task_name="island_map", phase="ready",
            status_text=f"{meta.get('planet_name', '')} ({len(active)})",
            island_id=island_id, planet_name=str(meta.get("planet_name", "")),
            pano_w=pw, pano_h=ph,
            progress={"done": 0, "total": len(active)},
            trees=active, overrides_revision=int(overrides.get("revision", 0) or 0),
            force=True,
        )
    except OSError:
        pass


def _build_homography(sw: int, sh: int, cfg: RectifyConfig) -> Frame:
    return build_trapezoid_homography(
        sw, sh, cfg.top_width_ratio, cfg.center_x_ratio,
        ref_aspect=cfg.ref_aspect, normalize_aspect=cfg.normalize_aspect,
    )


def run_island_map_init(
    runtime: Any, *, grid_rows: int = 4, grid_cols: int = 4, run_calibration: bool = False,
    preserve_overrides: bool = True, export_diagnostic: bool = True, auto_estimate_rectify: bool = False,
    rigid_mode: bool = True, scale: float = 1.0, resolution_px: int = 6, cache_root: Path | str | None = None,
    detector: MapObjectDetector | None = None, map_session: MapViewSession | None = None,
    motion_driver: Any | None = None, map_source: str = "pano", flat_map_dir: str | Path | None = None, game_cache_root: str | Path | None = None,
) -> IslandMapTaskResult:
    """执行岛屿地图初始化/重建：开图 → 3-DOF 刚性 2D 蛇形拼接 → 识别 → 建栅格 → 可选标定 → 落盘。"""
    # 判据是「M 图能不能打开」，不是「有没有回家按钮」——禾夏等主星球也带暖色按钮，
    # 用按钮分类会把正常星球误杀。开图失败后再用按钮解释原因。
    store, det = IslandCacheStore(cache_root), detector if detector is not None else ClassicalVoxelObjectDetector()
    flat_result = try_flat_map_source(runtime, store=store, detector=det, map_source=map_source, flat_map_dir=flat_map_dir, resolution_px=resolution_px, export_diagnostic=export_diagnostic, refresh_approach=_refresh_approach_points, save_artifacts=_save_island_artifacts, result_cls=IslandMapTaskResult, game_cache_root=game_cache_root)
    if flat_result is not None: return flat_result
    session = map_session if map_session is not None else MapViewSession()
    tmp_dir = store.root / "_tmp_stitch"
    pano_cache = IslandPanoramaCache(cache_dir=tmp_dir, config=ISLAND_2D_CONFIG, scale=scale)
    is_flat_src = str(map_source or "pano").strip().lower() in ("flat", "flat_scan", "flat_map", "flat_cache")
    use_rigid = bool(rigid_mode) and not bool(auto_estimate_rectify) and not is_flat_src
    rect_cfg = (
        RectifyConfig(top_width_ratio=1.0, source="flat_chunk_grid") if is_flat_src
        else (RectifyConfig(top_width_ratio=1.0, source="rigid_3dof") if use_rigid else RectifyConfig())
    )
    planet_name = "home"
    self_name = load_player_name(store.root)
    center_rect: Frame | None = None
    h_rect: Frame | None = None
    start_pose_pano: tuple[tuple[float, float], float, bool] | None = None

    try:
        with session.open(runtime) as open_frame:
            if open_frame is None or runtime.stopped:
                if is_star_sea_island(runtime.capture(), horizontal_scale=horizontal_scale_of(runtime)):
                    runtime.log("当前位于星海航行岛，暂不支持全岛地图初始化（仅支持家园岛/好友岛）。")
                    return IslandMapTaskResult(succeeded=False, reason="star_sea_unsupported")
                runtime.log("未能打开 M 大地图，岛屿地图初始化中止。")
                return IslandMapTaskResult(succeeded=False, reason="map_open_failed")
            pano_cache.bind_horizontal_scale(horizontal_scale_of(runtime))
            planet_name = read_planet_name(runtime, open_frame)
            center_frame = _zoom_out_to_min(runtime, open_frame, session)
            if center_frame is None:
                return IslandMapTaskResult(succeeded=False, reason="interrupted")
            # 严格取开图缩小后、推西北角之前的初始居中帧作为 center_thumb 与 center_dhash 指纹。
            strip = pano_cache.crop_map_strip(center_frame).copy()
            if use_rigid or is_flat_src:
                # 球面 2D 全岛与平面 WASD 区块拉正均禁止额外强套梯形 H_rect（避免二次透视畸变）。
                h_rect = np.eye(3, dtype=np.float64)
                center_rect = strip
            else:
                if auto_estimate_rectify:
                    rect_cfg = estimate_trapezoid_from_image(strip)
                h_rect = _build_homography(strip.shape[1], strip.shape[0], rect_cfg)
                center_rect = rectify_map_tile(strip, h_rect)
            if is_flat_src:
                from ._flat_wasd import capture_wasd, stitch_wasd
                rows = capture_wasd(runtime)
                ok_scan = bool(rows) and stitch_wasd(rows, pano_cache, runtime)
            else:
                ok_scan = _sweep_2d_rectified(pano_cache, runtime, center_frame, session, h_rect, grid_rows, grid_cols, rigid_mode=use_rigid)
            if not ok_scan:
                if export_diagnostic and pano_cache.last_raw_tiles:
                    fail_id = match_existing_island_id(store.root, planet_name, center_rect) or build_island_id(planet_name, center_rect)
                    dumped = _dump_debug_tiles(store.root / f"_failed_{fail_id}" / "debug_tiles", pano_cache.last_raw_tiles)
                    if dumped:
                        runtime.log(f"已导出失败原始瓦片供排查：{dumped}")
                return IslandMapTaskResult(succeeded=False, planet_name=planet_name, reason="stitch_failed")
            # 拉正统一走下面 _rectify_pano_by_chunk_grid（它自带裁黑边/限边/合理性校验）。
            # 旧路径先跑一次 rectify_flat_pano 会把 pano 换成拉正图，
            # 后续再检测必然「未检测到网格」，等于把拉正成果又丢掉。
            det_pose = locate_player_on_pano_detailed(
                pano_cache, center_frame, h_rect, ocr_fn=getattr(runtime, "ocr", None),
                self_name=self_name or None, planet_name=planet_name, min_conf=0.38,
            )
            if det_pose is not None and det_pose.discovered_name and not self_name:
                self_name = _clean_player_name_token(det_pose.discovered_name, planet_name=planet_name)
            if not self_name:
                self_name = _clean_player_name_token(
                    _read_self_name(
                        runtime, center_frame,
                        detect_map_player_pose(center_frame, horizontal_scale=horizontal_scale_of(runtime)),
                    ),
                    planet_name=planet_name,
                )
            if det_pose is not None and det_pose.pano_xy is not None:
                start_pose_pano = (det_pose.pano_xy, det_pose.yaw_deg, bool(det_pose.yaw_known))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    assert center_rect is not None and h_rect is not None and pano_cache.pano_bgr is not None
    _m0 = pano_cache.meta or {}
    runtime.log(f"全景拼接完成（{int(_m0.get('tile_count', 0) or 0)}/{int(_m0.get('raw_tile_count', 0) or 0)} 块，{pano_cache.pano_bgr.shape[1]}×{pano_cache.pano_bgr.shape[0]}），正在识别树木/建筑与构建导航栅格…")
    clean_pano = _clean_residual_player(pano_cache.pano_bgr)
    chosen_cache, cache_world = _probe_game_cache_world(runtime, pano_cache.meta, game_cache_root)
    _wasd_cropped = bool((pano_cache.meta or {}).get('already_cropped_valid') or (pano_cache.meta or {}).get('stitch_mode') == 'flat_wasd_rows')
    clean_pano, chunk_valid, chunk_info = _rectify_pano_by_chunk_grid(
        runtime, clean_pano, RECT_CELL_PX, already_cropped_valid=_wasd_cropped,
        valid_mask=getattr(pano_cache, 'valid_mask', None), cache_world=cache_world,
    )
    if chunk_info is not None:
        pano_cache.meta["chunk_grid"] = chunk_info
        pano_cache.meta["flat_rectified"] = True
        h_rect = np.eye(3, dtype=np.float64)
        rect_cfg = RectifyConfig(top_width_ratio=1.0, source="flat_chunk_grid")
        # 拉正后每格固定 RECT_CELL_PX 像素，栅格分辨率必须跟它一致，
        # 否则 cells_x×cells_y 与栅格格数对不上，高程会缩放错位。
        resolution_px = RECT_CELL_PX
    exact_cache_cells = (
        cache_world is not None
        and chunk_info is not None
        and clean_pano.shape[1] == cache_world.grid.width * int(resolution_px)
        and clean_pano.shape[0] == cache_world.grid.height * int(resolution_px)
    )
    valid_mask = None if exact_cache_cells else (chunk_valid if chunk_valid is not None else _build_rigid_valid_mask(clean_pano, pano_cache.meta))
    det_meta: dict[str, Any] = {
        "scale": pano_cache.scale,
        "tile_px": float(resolution_px),
        "flat_rectified": bool(chunk_info is not None),
        "chunk_grid": chunk_info,
        "unwarp": (pano_cache.meta or {}).get("unwarp"),
        **({"valid_mask": valid_mask} if valid_mask is not None else {}),
    }
    from obsyc.agent.navigation.game_cache_map import (
        account_cache_tag,
        check_existing_cache_account,
        extract_cache_account_tag,
        resolve_active_cache_uid,
    )
    active_uid = resolve_active_cache_uid(runtime)
    cur_acct_tag = extract_cache_account_tag(pano_cache.meta) or account_cache_tag(active_uid)
    existing_id = match_existing_island_id(store.root, planet_name, center_rect)
    # 双保险：匹配层已按星球名硬过滤，这里再校验目录前缀与账号归属，防止跨账号/历史脏目录被覆盖。
    if existing_id is not None and not _same_planet_dir(existing_id, planet_name):
        runtime.log(f"[警告] 复用的岛屿目录 {existing_id} 与当前星球「{planet_name}」不符，改为新建目录。")
        existing_id = None
    if existing_id is not None:
        existing_meta = store.load_meta(existing_id) or {}
        existing_acct_status = check_existing_cache_account(
            existing_meta,
            island_id=existing_id,
            active_uid=active_uid,
            cache_root=game_cache_root,
        )
        existing_tag = extract_cache_account_tag(existing_meta, island_id=existing_id)
        if existing_acct_status != "ok" or (cur_acct_tag and existing_tag != cur_acct_tag):
            runtime.log(f"[警告] 复用的岛屿目录 {existing_id} 与当前账号归属不一致，改为新建隔离目录。")
            existing_id = None
    if existing_id:
        island_id = existing_id
    else:
        base_id = build_island_id(planet_name, center_rect)
        island_id = f"{base_id}_{cur_acct_tag}" if cur_acct_tag else base_id
    obj_result = det.detect(clean_pano, meta=det_meta)
    if exact_cache_cells:
        obj_result = filter_buildings_by_nav_world(obj_result, cache_world, int(resolution_px))
    overrides = default_overrides()
    prev_cal = store.load_calibration(island_id) if existing_id else default_calibration()
    calibration = dict(prev_cal)
    # 清洗既有 calibration.json 中可能残留的低置信度/单字符脏昵称（如实机 "1"）。
    cal_name = _clean_player_name_token(str(calibration.get("self_player_name") or ""), planet_name=planet_name)
    calibration["self_player_name"] = self_name or cal_name
    if not self_name and cal_name:
        self_name = cal_name

    if existing_id and preserve_overrides:
        old_pano, old_obj, old_ov = store.load_pano(island_id), store.load_objects(island_id), store.load_overrides(island_id)
        shift_xy = (0.0, 0.0)
        if old_pano is not None:
            ok_sh, sdx, sdy, _ = _align_panorama_shift(old_pano, clean_pano)
            if ok_sh:
                shift_xy = (sdx, sdy)
        if old_obj is not None:
            obj_result = merge_objects_incremental(old_obj, obj_result, shift_xy=shift_xy)
        overrides = shift_overrides_rects(old_ov, shift_xy)

    px_mult = max(1.0, float(resolution_px) / 10.0)
    grid = build_weighted_grid_from_panorama(
        clean_pano, buildings=obj_result.buildings, trees=obj_result.trees,
        resolution_px=resolution_px, valid_mask=valid_mask,
        single_tier_px=9.0 * px_mult, max_jump_river_px=26.0 * px_mult,
    )
    if grid.terrain is None:
        if cache_world is not None and chosen_cache is not None and exact_cache_cells:
            attach_terrain(
                runtime, grid, cache_world, float(cache_world.grid.meters_per_cell),
                store.island_dir(island_id), nav_path=chosen_cache.nav_path, fuse_exact_cells=True,
            )
        else:
            _inject_game_cache_meta(runtime, pano_cache.meta, game_cache_root)
            attach_terrain_from_meta(runtime, grid, pano_cache.meta)
    obj_result = _refresh_approach_points(obj_result, grid)
    if run_calibration and not runtime.stopped:
        eff_r, eff_c = clamp_reprobe_grid(pano_cache.meta, grid_rows, grid_cols)
        active_driver = _try_build_motion_driver(runtime) if motion_driver is None else motion_driver
        if start_pose_pano is None and active_driver is not None:
            anc = reprobe_player_on_map(
                runtime, pano_cache, h_rect, self_name=self_name or None, planet_name=planet_name,
                grid_rows=eff_r, grid_cols=eff_c, map_session=session,
                cache_root=store.root, island_id=island_id,
            )
            if anc is not None:
                start_pose_pano = ((anc.x, anc.y), anc.yaw_deg, bool(anc.yaw_known))
                if not self_name and anc.discovered_name:
                    self_name = _clean_player_name_token(anc.discovered_name, planet_name=planet_name)
        avoid_pts = [(t.x, t.y) for t in obj_result.trees if not t.removed]
        calibration = run_safe_auto_calibration(
            runtime, pano_cache, grid, start_pose_pano, h_rect, map_session=session, motion_driver=active_driver,
            self_name=self_name, planet_name=planet_name, grid_rows=eff_r, grid_cols=eff_c,
            base_calibration=calibration, avoid_points=avoid_pts,
        )
    calibration = preserve_calibration_if_fallback(prev_cal, calibration, runtime.log)
    if self_name:
        calibration["self_player_name"] = self_name
        save_player_name(self_name, store.root)

    ph, pw = clean_pano.shape[:2]
    meta = dict(pano_cache.meta)
    meta.update({
        "island_id": island_id, "planet_name": planet_name, "center_dhash": compute_center_dhash(center_rect),
        "rectify": rect_cfg.to_dict(), "H_rect": [[round(float(v), 8) for v in row] for row in h_rect.tolist()],
        "pano_w": int(pw), "pano_h": int(ph), "canvas_w": int(pw), "canvas_h": int(ph),
        "tile_px": float(resolution_px), "grid_resolution_px": int(resolution_px),
        "west_x": 0.0, "east_x": float(pw), "north_y": 0.0, "south_y": float(ph),
        "built_at": _dt.datetime.now().isoformat(timespec="seconds"),
    })
    if cur_acct_tag:
        meta["account_tag"] = cur_acct_tag
    diag_path = _save_island_artifacts(
        store, island_id, clean_pano, center_rect, meta, grid, obj_result, overrides,
        calibration=calibration, export_diagnostic=export_diagnostic,
    )
    used_n, raw_n, rej_n = int(meta.get("tile_count", 0) or 0), int(meta.get("raw_tile_count", 0) or 0), int(meta.get("rejected_count", 0) or 0)
    raw_n = raw_n or used_n
    b_ratios = meta["border_land_ratios"] if isinstance(meta.get("border_land_ratios"), dict) else {}
    incomplete_edge = any(float(v or 0.0) >= 0.20 for v in b_ratios.values())
    if export_diagnostic and (rej_n > 0 or incomplete_edge) and pano_cache.last_raw_tiles:
        dumped = _dump_debug_tiles(store.island_dir(island_id) / "debug_tiles", pano_cache.last_raw_tiles)
        if dumped:
            why = f"丢弃 {rej_n} 块" if rej_n > 0 else "边沿仍有未见海陆地"
            runtime.log(f"自动导出原始瓦片供排查（{why}）：{dumped}", detail=True)
    active = [t for t in obj_result.trees if not t.removed]
    fruit_n = sum(1 for t in active if t.species == "fruit")
    plain_n = len(active) - fruit_n
    ph, pw = clean_pano.shape[:2]
    gr, gc, exp_n = int(meta.get("grid_rows", grid_rows) or grid_rows), int(meta.get("grid_cols", grid_cols) or grid_cols), int(meta.get("expanded_tiles", 0) or 0)
    cov_s = format_coverage_summary(meta)
    # WASD 全岛扫描的实际行列数和 grid_rows/grid_cols（4×4 的旧参数）无关，
    # 日志照抄后者会让人以为只扫了 16 块。
    stitch_sum = meta.get("stitch") if isinstance(meta.get("stitch"), dict) else None
    row_ids = stitch_sum.get("row_ids") if isinstance(stitch_sum, dict) else None
    if isinstance(row_ids, list) and row_ids:
        grid_desc = f"（{len(row_ids)}行×{max(len(r) for r in row_ids)}张"
        grid_desc += f"，扩扫+{exp_n}）" if exp_n > 0 else "）"
    else:
        grid_desc = f"（{gr}×{gc}" + (f"，扩扫+{exp_n}）" if exp_n > 0 else "）")
    runtime.log(
        f"岛屿地图初始化完成：{island_id}（{planet_name}），拼接={used_n}/{raw_n} 块{grid_desc}、尺寸={pw}×{ph}，"
        f"{(cov_s + '，') if cov_s else ''}识别树木 {len(active)} 棵（果树 {fruit_n} / 普通 {plain_n}）、建筑 {len(obj_result.buildings)} 处，"
        f"自动标定={'成功' if calibration.get('calibrated') else '默认回退'}。"
    )
    return IslandMapTaskResult(True, island_id, planet_name, len(active), fruit_n, plain_n, len(obj_result.buildings), bool(calibration.get("calibrated")), diag_path, "ok")


def run_island_map_update(
    runtime: Any, *, grid_rows: int = 4, grid_cols: int = 4, export_diagnostic: bool = True,
    rigid_mode: bool = True, scale: float = 1.0, resolution_px: int = 6, match_radius_px: float = 18.0,
    cache_root: Path | str | None = None, detector: MapObjectDetector | None = None,
    map_session: MapViewSession | None = None, game_cache_root: Path | str | None = None,
) -> IslandMapTaskResult:
    """增量更新既有岛屿底图与树点：保留 overrides、calibration 与摇果后 `fruit` 树种。"""
    store = IslandCacheStore(cache_root)
    det = detector if detector is not None else ClassicalVoxelObjectDetector()
    session = map_session if map_session is not None else MapViewSession()
    tmp_dir = store.root / "_tmp_stitch"
    pano_cache = IslandPanoramaCache(cache_dir=tmp_dir, config=ISLAND_2D_CONFIG, scale=scale)
    planet_name, island_id = "home", None
    rect_cfg = RectifyConfig(top_width_ratio=1.0, source="rigid_3dof") if rigid_mode else RectifyConfig()
    center_rect: Frame | None = None
    h_rect: Frame | None = None

    try:
        with session.open(runtime) as open_frame:
            if open_frame is None or runtime.stopped:
                if is_star_sea_island(runtime.capture(), horizontal_scale=horizontal_scale_of(runtime)):
                    runtime.log("当前位于星海航行岛，暂不支持岛屿地图更新。")
                    return IslandMapTaskResult(succeeded=False, reason="star_sea_unsupported")
                runtime.log("未能打开 M 大地图，岛屿地图更新中止。")
                return IslandMapTaskResult(succeeded=False, reason="map_open_failed")
            pano_cache.bind_horizontal_scale(horizontal_scale_of(runtime))
            planet_name = read_planet_name(runtime, open_frame)
            center_frame = _zoom_out_to_min(runtime, open_frame, session)
            if center_frame is None:
                return IslandMapTaskResult(succeeded=False, reason="interrupted")
            strip = pano_cache.crop_map_strip(center_frame).copy()
            sh, sw = strip.shape[:2]
            island_id = match_existing_island_id(store.root, planet_name, strip)
            if island_id is not None and not _same_planet_dir(island_id, planet_name):
                runtime.log(f"[警告] 增量更新匹配到 {island_id}，与当前星球「{planet_name}」不符，放弃复用。")
                island_id = None
            if island_id is None:
                runtime.log(f"未找到星球「{planet_name}」的既有地图缓存，请先执行「岛屿地图初始化」。")
                return IslandMapTaskResult(succeeded=False, planet_name=planet_name, reason="cache_not_found")
            from obsyc.agent.navigation.game_cache_map import (
                check_existing_cache_account,
                resolve_active_cache_uid,
            )
            upd_active_uid = resolve_active_cache_uid(runtime)
            upd_existing_meta = store.load_meta(island_id) or {}
            upd_acct_status = check_existing_cache_account(
                upd_existing_meta,
                island_id=island_id,
                active_uid=upd_active_uid,
                cache_root=game_cache_root,
            )
            if upd_acct_status != "ok":
                runtime.log(f"[警告] 既有岛屿缓存 {island_id} 与当前账号归属不符（{upd_acct_status}），已拒绝增量覆写。")
                return IslandMapTaskResult(
                    succeeded=False, island_id=island_id, planet_name=planet_name, reason=upd_acct_status,
                )
            if rigid_mode:
                h_rect = np.eye(3, dtype=np.float64)
                center_rect = strip
            else:
                rect_cfg = RectifyConfig.from_dict((store.load_meta(island_id) or {}).get("rectify"))
                h_rect = _build_homography(sw, sh, rect_cfg)
                center_rect = rectify_map_tile(strip, h_rect)
            if not _sweep_2d_rectified(pano_cache, runtime, center_frame, session, h_rect, grid_rows, grid_cols, rigid_mode=bool(rigid_mode)):
                if export_diagnostic and pano_cache.last_raw_tiles:
                    dumped = _dump_debug_tiles(store.root / f"_failed_{island_id}" / "debug_tiles", pano_cache.last_raw_tiles)
                    if dumped:
                        runtime.log(f"已导出失败原始瓦片供排查：{dumped}")
                return IslandMapTaskResult(succeeded=False, island_id=island_id, planet_name=planet_name, reason="stitch_failed")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    assert island_id is not None and center_rect is not None and h_rect is not None and pano_cache.pano_bgr is not None
    clean_pano = _clean_residual_player(pano_cache.pano_bgr)
    existing = store.load_meta(island_id) or {}
    for key in ("account_tag", "game_cache", "world_grid"):
        if key in existing and key not in pano_cache.meta:
            pano_cache.meta[key] = existing[key]
    pano_cache.meta.setdefault("island_id", island_id)
    chosen_cache, cache_world = _probe_game_cache_world(runtime, pano_cache.meta, game_cache_root)
    _wasd_cropped = bool((pano_cache.meta or {}).get('already_cropped_valid') or (pano_cache.meta or {}).get('stitch_mode') == 'flat_wasd_rows')
    clean_pano, chunk_valid, chunk_info = _rectify_pano_by_chunk_grid(
        runtime, clean_pano, RECT_CELL_PX, already_cropped_valid=_wasd_cropped,
        valid_mask=getattr(pano_cache, 'valid_mask', None), cache_world=cache_world,
    )
    if chunk_info is not None:
        pano_cache.meta["chunk_grid"] = chunk_info
        pano_cache.meta["flat_rectified"] = True
        h_rect = np.eye(3, dtype=np.float64)
        rect_cfg = RectifyConfig(top_width_ratio=1.0, source="flat_chunk_grid")
        resolution_px = RECT_CELL_PX
    exact_cache_cells = (
        cache_world is not None
        and chunk_info is not None
        and clean_pano.shape[1] == cache_world.grid.width * int(resolution_px)
        and clean_pano.shape[0] == cache_world.grid.height * int(resolution_px)
    )
    old_pano = store.load_pano(island_id)
    old_obj = store.load_objects(island_id) or MapObjectResult()
    old_ov, old_cal = store.load_overrides(island_id), store.load_calibration(island_id)

    shift_xy, align_conf = (0.0, 0.0), 0.0
    if old_pano is not None:
        ok_sh, sdx, sdy, align_conf = _align_panorama_shift(old_pano, clean_pano)
        if ok_sh:
            shift_xy = (sdx, sdy)
        else:
            runtime.log("新旧底图特征配准置信度不足，按零偏移执行增量合并（请核对诊断图）。")

    valid_mask = None if exact_cache_cells else (chunk_valid if chunk_valid is not None else _build_rigid_valid_mask(clean_pano, pano_cache.meta))
    det_meta: dict[str, Any] = {
        "scale": pano_cache.scale,
        "tile_px": float(resolution_px),
        "flat_rectified": bool(chunk_info is not None),
        "chunk_grid": chunk_info,
        "unwarp": (pano_cache.meta or {}).get("unwarp"),
        **({"valid_mask": valid_mask} if valid_mask is not None else {}),
    }
    detected_now = det.detect(clean_pano, meta=det_meta)
    if exact_cache_cells:
        detected_now = filter_buildings_by_nav_world(detected_now, cache_world, int(resolution_px))
    merged = merge_objects_incremental(old_obj, detected_now, shift_xy=shift_xy, match_radius_px=match_radius_px)
    updated_ov = shift_overrides_rects(old_ov, shift_xy)
    px_mult = max(1.0, float(resolution_px) / 10.0)
    grid = build_weighted_grid_from_panorama(
        clean_pano, buildings=merged.buildings, trees=merged.trees,
        resolution_px=resolution_px, valid_mask=valid_mask,
        single_tier_px=9.0 * px_mult, max_jump_river_px=26.0 * px_mult,
    )
    if grid.terrain is None:
        if cache_world is not None and chosen_cache is not None and exact_cache_cells:
            attach_terrain(
                runtime, grid, cache_world, float(cache_world.grid.meters_per_cell),
                store.island_dir(island_id), nav_path=chosen_cache.nav_path, fuse_exact_cells=True,
            )
        else:
            _inject_game_cache_meta(runtime, pano_cache.meta, game_cache_root)
            attach_terrain_from_meta(runtime, grid, pano_cache.meta)
    merged = _refresh_approach_points(merged, grid)

    ph, pw = clean_pano.shape[:2]
    meta = dict(pano_cache.meta)
    meta.update({
        "island_id": island_id, "planet_name": planet_name, "center_dhash": compute_center_dhash(center_rect),
        "rectify": rect_cfg.to_dict(), "H_rect": [[round(float(v), 8) for v in row] for row in h_rect.tolist()],
        "pano_w": int(pw), "pano_h": int(ph), "canvas_w": int(pw), "canvas_h": int(ph),
        "tile_px": float(resolution_px), "grid_resolution_px": int(resolution_px),
        "west_x": 0.0, "east_x": float(pw), "north_y": 0.0, "south_y": float(ph),
        "align_shift_xy": [round(shift_xy[0], 2), round(shift_xy[1], 2)],
        "align_conf": round(float(align_conf), 3), "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
    })
    # calibration=None 保持既有 calibration.json 不被覆盖。
    diag_path = _save_island_artifacts(
        store, island_id, clean_pano, center_rect, meta, grid, merged, updated_ov,
        calibration=None, export_diagnostic=export_diagnostic,
    )
    used_n = int(meta.get("tile_count", 0) or 0)
    raw_n = int(meta.get("raw_tile_count", used_n) or used_n)
    rej_n = int(meta.get("rejected_count", 0) or 0)
    if export_diagnostic and rej_n > 0 and pano_cache.last_raw_tiles:
        dumped = _dump_debug_tiles(store.island_dir(island_id) / "debug_tiles", pano_cache.last_raw_tiles)
        if dumped:
            runtime.log(f"部分瓦片未挂接（丢弃 {rej_n} 块），已导出原始瓦片：{dumped}", detail=True)
    active = [t for t in merged.trees if not t.removed]
    fruit_n = sum(1 for t in active if t.species == "fruit")
    plain_n = len(active) - fruit_n
    ph, pw = clean_pano.shape[:2]
    runtime.log(
        f"岛屿地图更新完成：{island_id}（拼接={used_n}/{raw_n} 块、尺寸={pw}×{ph}，平移={shift_xy[0]:+.1f},{shift_xy[1]:+.1f}px），"
        f"树木 {len(active)} 棵（果树 {fruit_n} / 普通 {plain_n}，保种果树 {int(merged.meta.get('preserved_fruit_count', 0))}）。"
    )
    return IslandMapTaskResult(True, island_id, planet_name, len(active), fruit_n, plain_n, len(merged.buildings), bool(old_cal.get("calibrated")), diag_path, "ok")


def _try_build_motion_driver(runtime: Runtime) -> Any | None:
    try:
        from obsyc.agent.navigation.controller import ForegroundInput
        from obsyc.agent.navigation.motion import ForegroundMotionDriver

        return ForegroundMotionDriver(
            runtime,
            ForegroundInput(runtime.controller, lambda: runtime.stopped, bindings=getattr(runtime, "game_keys", None)),
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None


@agent_action("obsyc.island_map_init")
class IslandMapInitAction(CustomAction):
    """岛屿 `M` 地图初始化 / 重建动作。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "岛屿地图初始化参数")
        run_cal = _parse_bool(params.get("run_calibration"), False)
        runtime = Runtime(context)
        return run_island_map_init(
            runtime,
            grid_rows=_parse_grid_dim(params.get("grid_rows", 4), 4),
            grid_cols=_parse_grid_dim(params.get("grid_cols", 4), 4),
            run_calibration=run_cal,
            preserve_overrides=_parse_bool(params.get("preserve_overrides"), True),
            export_diagnostic=_parse_bool(params.get("export_diagnostic"), True),
            map_source=str(params.get("map_source", "pano") or "pano"),
            flat_map_dir=params.get("flat_map_dir") or None,
            game_cache_root=params.get("game_cache_root") or None,
            motion_driver=_try_build_motion_driver(runtime) if run_cal else None,
        ).succeeded


@agent_action("obsyc.island_map_update")
class IslandMapUpdateAction(CustomAction):
    """岛屿 `M` 地图增量更新动作。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "岛屿地图更新参数")
        runtime = Runtime(context)
        return run_island_map_update(
            runtime,
            grid_rows=_parse_grid_dim(params.get("grid_rows", 4), 4),
            grid_cols=_parse_grid_dim(params.get("grid_cols", 4), 4),
            export_diagnostic=_parse_bool(params.get("export_diagnostic"), True),
            game_cache_root=params.get("game_cache_root") or None,
        ).succeeded
