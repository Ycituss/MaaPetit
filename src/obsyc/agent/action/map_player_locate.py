"""Standalone developer action to test M-map player localization and 3D XYZ calibration."""
from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_player_locator import (
    MAX_LOCATE_STEPS,
    locate_player_on_map_closed_loop,
    to_normalized_1280x720,
)
from obsyc.agent.navigation.positioning import (
    PositionCalibrationMode,
    query_player_position,
    resolve_position_calibration_mode,
)
from obsyc.agent.registration import agent_action
from obsyc.paths import app_root


def _as_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return default


@agent_action("obsyc.map_player_locate")
class MapPlayerLocateAction(CustomAction):
    """Open the live M-map and compute player (x, y, z) position using global calibration setting."""

    def run(self, context, argv):
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)

        raw_name = params.get("target_name", "")
        target_name = str(raw_name).strip() if raw_name is not None else ""
        if target_name in ("{target_name}",):
            target_name = ""

        try:
            max_steps = max(1, min(60, int(params.get("max_steps", MAX_LOCATE_STEPS))))
        except (TypeError, ValueError):
            max_steps = MAX_LOCATE_STEPS

        close_on_finish = _as_bool(params.get("close_on_finish", False), False)
        enable_ocr = _as_bool(params.get("enable_ocr", False), False)
        zoom_max = _as_bool(params.get("zoom_max_after_found", True), True)
        explicit_mode = str(params.get("mode") or "").strip() or None
        edge_pair = str(params.get("edge_pair") or "auto").strip() or "auto"
        island_id = str(params.get("island_id") or "").strip()

        from obsyc.agent.runtime_paths import data_directory

        resolved_mode = resolve_position_calibration_mode(context, explicit_mode=explicit_mode)
        cache_dir = data_directory(app_root()) / "cache" / "islands"
        has_island_cache = cache_dir.is_dir() and bool(IslandCacheStore(cache_dir).list_island_ids())

        runtime.log(
            f"[map_player_locate] 开始实时大地图角色定位"
            f"（mode={resolved_mode}，target_name={target_name or '自动'}，max_steps={max_steps}，"
            f"close_on_finish={close_on_finish}）。"
        )

        # 非图像识别模式（如两线相交校准）不强依赖全景缓存，直接走统一 query_player_position；
        # 图像识别模式有缓存时输出完整 (x, y, z)，无缓存时优雅降级为纯屏幕定位避免重复开图。
        if has_island_cache or resolved_mode != PositionCalibrationMode.IMAGE_RECOGNITION.value:
            pos3d = query_player_position(
                runtime,
                context=context,
                cache_root=cache_dir,
                island_id=island_id,
                mode=resolved_mode,
                edge_pair=edge_pair,
                ensure_map_open=True,
                close_on_finish=close_on_finish,
                target_name=target_name or None,
                max_steps=max_steps,
                zoom_max=zoom_max,
                enable_ocr=enable_ocr or bool(target_name),
            )
            if pos3d is not None:
                z_str = f"{pos3d.z:.2f}m ({pos3d.z_source})" if pos3d.z is not None else "未知"
                yaw_str = f"{pos3d.yaw_deg:.1f}°" if pos3d.yaw_deg is not None else "未知"
                runtime.log(
                    f"[map_player_locate] 定位成功（mode={pos3d.calibration_mode}）："
                    f"世界坐标(x,y,z)=({pos3d.x:.2f}, {pos3d.y:.2f}, {z_str})，"
                    f"单格={pos3d.grid_cell}，朝向={yaw_str}，置信度={pos3d.confidence:.2f}。"
                )
                return True
            if resolved_mode != PositionCalibrationMode.IMAGE_RECOGNITION.value:
                runtime.log(f"[map_player_locate] 定位未完成：mode={resolved_mode} 未解算出有效三维坐标。")
                return False

        summary = locate_player_on_map_closed_loop(
            runtime,
            target_name=target_name or None,
            max_steps=max_steps,
            ensure_map_open=True,
            close_on_finish=close_on_finish,
            enable_ocr=enable_ocr or bool(target_name),
            zoom_max_after_found=zoom_max,
        )

        if summary.succeeded and summary.detection is not None:
            det = summary.detection
            fw = int(summary.frame.shape[1]) if summary.frame is not None else 1280
            fh = int(summary.frame.shape[0]) if summary.frame is not None else 720
            nx, ny = to_normalized_1280x720(det.effective_foot_pos, fw, fh)
            heading_str = (
                f"{det.orange_arrow.compass_heading_deg:.1f}°"
                if det.orange_arrow is not None
                else "未知"
            )
            name_str = det.name_text or "未启用OCR"
            runtime.log(
                f"[map_player_locate] 定位成功（无岛屿缓存，降级屏幕坐标）："
                f"坐标(1280x720)=({nx}, {ny})，朝向={heading_str}，铭牌={name_str}，"
                f"置信度={det.confidence:.2f}，平移={summary.pan_steps}步，耗时={summary.elapsed_seconds:.2f}s。"
            )
            return True

        runtime.log(
            f"[map_player_locate] 定位未完成：state={summary.final_state.value}，"
            f"平移={summary.pan_steps}步，触边={summary.reached_boundary}，"
            f"详情={summary.message}"
        )
        return False
