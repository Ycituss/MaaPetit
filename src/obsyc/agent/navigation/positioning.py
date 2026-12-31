"""统一实时角色位置查询服务、全局设置解析与可插拔校准算法注册表。

设计原则：
1. 外放位置查询默认**真正打开实时 M 地图查看**，按全局设置 `PlayerPositionCalibration`
   （`ImageRecognition` 图像识别 / `AxisIntersection` 两线相交校准 / 后续自定义注册算法）
   实时解算统一世界三维坐标 `PlayerPosition3D(x, y, z)`；
2. 校准模式解析优先级：显式参数 → ObsycFW `context` 载体节点 `Obsyc_PlayerPositionCalibration`
   → `config/mxu-Obsyc.json` 的 `globalOptionValues.PlayerPositionCalibration` → 默认 `image_recognition`；
3. 预留 `register_position_calibrator` / `unregister_position_calibrator` 注册表与 `PositioningService`，
   便于后续无缝扩展新算法而无需修改外放接口。
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
import time
from typing import Any

from obsyc.agent.client_config import mxu_config, node_action_params
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root

from .axis_intersection_calibrator import AxisIntersectionCalibrator
from .coordinates import IslandCoordinateMapper
from .game_cache_map import check_existing_cache_account, is_synthetic_cache_pano, resolve_active_cache_uid
from .grid_diff_localizer import GridDiffCalibrator
from .island_cache import IslandCacheStore, load_player_name
from .map_player_locator import (
    angle_to_cardinal8,
    locate_player_on_map_closed_loop,
    to_normalized_1280x720,
)
from .map_session import close_map_safe
from .models import (
    CheckpointDensitySpec,
    GameWindowClosed,
    MapCheckpointDensity,
    PlayerPosition3D,
    PlayerPositionCalibrator,
    checkpoint_density_spec,
    parse_map_checkpoint_density,
)


class PositionCalibrationMode(StrEnum):
    """内置实时角色位置校准模式。"""

    IMAGE_RECOGNITION = "image_recognition"
    AXIS_INTERSECTION = "axis_intersection"
    GRID_DIFF = "grid_diff"


POSITION_CALIBRATION_NODE: str = "Obsyc_PlayerPositionCalibration"
POSITION_CALIBRATION_OPTION: str = "PlayerPositionCalibration"
MAP_CHECKPOINT_DENSITY_NODE: str = "Obsyc_MapCheckpointDensity"
MAP_CHECKPOINT_DENSITY_OPTION: str = "MapCheckpointDensity"

_MODE_ALIASES: dict[str, str] = {
    "imagerecognition": PositionCalibrationMode.IMAGE_RECOGNITION.value,
    "image_recognition": PositionCalibrationMode.IMAGE_RECOGNITION.value,
    "image": PositionCalibrationMode.IMAGE_RECOGNITION.value,
    "axisintersection": PositionCalibrationMode.AXIS_INTERSECTION.value,
    "axis_intersection": PositionCalibrationMode.AXIS_INTERSECTION.value,
    "axis": PositionCalibrationMode.AXIS_INTERSECTION.value,
    "two_line": PositionCalibrationMode.AXIS_INTERSECTION.value,
    "two_line_intersection": PositionCalibrationMode.AXIS_INTERSECTION.value,
    "griddiff": PositionCalibrationMode.GRID_DIFF.value,
    "grid_diff": PositionCalibrationMode.GRID_DIFF.value,
    "two_stage_grid": PositionCalibrationMode.GRID_DIFF.value,
    "twostagegrid": PositionCalibrationMode.GRID_DIFF.value,
    "atlas_grid_diff": PositionCalibrationMode.GRID_DIFF.value,
    "atlasgriddiff": PositionCalibrationMode.GRID_DIFF.value,
}


def _normalize_mode(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    key = cleaned.lower().replace("-", "_").replace(" ", "_")
    return _MODE_ALIASES.get(key, key)


def _extract_mode_from_mxu_config(cfg: dict[str, Any] | None) -> str | None:
    if not isinstance(cfg, dict):
        return None
    gov = cfg.get("globalOptionValues")
    if not isinstance(gov, dict):
        settings = cfg.get("settings")
        gov = settings.get("globalOptionValues") if isinstance(settings, dict) else None
    if not isinstance(gov, dict):
        return None
    entry = gov.get(POSITION_CALIBRATION_OPTION)
    if isinstance(entry, str):
        return _normalize_mode(entry)
    if isinstance(entry, dict):
        for key in ("caseName", "value", "mode"):
            val = _normalize_mode(entry.get(key))
            if val:
                return val
    return None


def resolve_position_calibration_mode(
    context: Any = None,
    *,
    root: Path | str | None = None,
    explicit_mode: str | None = None,
) -> str:
    """解析当前生效的实时位置校准模式。

    优先级：显式 `explicit_mode` → ObsycFW `context` 载体节点 `Obsyc_PlayerPositionCalibration`
    → `config/mxu-Obsyc.json` 中 `globalOptionValues.PlayerPositionCalibration` → 默认 `image_recognition`。
    """
    norm_explicit = _normalize_mode(explicit_mode)
    if norm_explicit:
        return norm_explicit

    if context is not None and callable(getattr(context, "get_node_data", None)):
        try:
            params = node_action_params(context, POSITION_CALIBRATION_NODE)
            from_ctx = _normalize_mode(params.get("mode"))
            if from_ctx:
                return from_ctx
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            pass

    try:
        base_root = Path(root) if root is not None else app_root()
        from_cfg = _extract_mode_from_mxu_config(mxu_config(base_root))
        if from_cfg:
            return from_cfg
    except Exception:
        pass

    return PositionCalibrationMode.IMAGE_RECOGNITION.value


def _normalize_density(raw: object) -> MapCheckpointDensity | None:
    if isinstance(raw, MapCheckpointDensity):
        return raw
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned or cleaned == "inherit":
        return None
    sentinel = parse_map_checkpoint_density(cleaned, fallback=MapCheckpointDensity.MEDIUM)
    if cleaned in ("low", "sparse", "minimal", "few", "less", "medium", "med", "balanced", "normal", "default", "high", "dense", "frequent", "many", "more"):
        return sentinel
    return None


def _extract_density_from_mxu_config(cfg: dict[str, Any] | None) -> MapCheckpointDensity | None:
    if not isinstance(cfg, dict):
        return None
    gov = cfg.get("globalOptionValues")
    if not isinstance(gov, dict):
        settings = cfg.get("settings")
        gov = settings.get("globalOptionValues") if isinstance(settings, dict) else None
    if not isinstance(gov, dict):
        return None
    entry = gov.get(MAP_CHECKPOINT_DENSITY_OPTION)
    if isinstance(entry, str):
        return _normalize_density(entry)
    if isinstance(entry, dict):
        for key in ("caseName", "value", "density"):
            val = _normalize_density(entry.get(key))
            if val is not None:
                return val
    return None


def resolve_map_checkpoint_density(
    context: Any = None,
    *,
    root: Path | str | None = None,
    explicit_density: MapCheckpointDensity | str | None = None,
) -> MapCheckpointDensity:
    """解析当前生效的寻路检查点密度（控制中途开 M 图校准频率）。

    优先级：显式 `explicit_density`（非 `inherit`）→ ObsycFW `context` 载体节点 `Obsyc_MapCheckpointDensity`
    → `config/mxu-Obsyc.json` 中 `globalOptionValues.MapCheckpointDensity` → 默认 `medium`。
    """
    norm_explicit = _normalize_density(explicit_density)
    if norm_explicit is not None:
        return norm_explicit

    if context is not None and callable(getattr(context, "get_node_data", None)):
        try:
            params = node_action_params(context, MAP_CHECKPOINT_DENSITY_NODE)
            from_ctx = _normalize_density(params.get("density"))
            if from_ctx is not None:
                return from_ctx
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            pass

    try:
        base_root = Path(root) if root is not None else app_root()
        from_cfg = _extract_density_from_mxu_config(mxu_config(base_root))
        if from_cfg is not None:
            return from_cfg
    except Exception:
        pass

    return MapCheckpointDensity.MEDIUM


def _resolve_island_ids(store: IslandCacheStore, island_id: str) -> list[str]:
    want = str(island_id or "").strip()
    if want:
        return [want]
    return list(reversed(store.list_island_ids()))


class ImageRecognitionCalibrator:
    """图像识别校准器：实时打开 M 地图居中放大，再投影至岛屿全景缓存输出 `(x, y, z)`。"""

    mode: str = PositionCalibrationMode.IMAGE_RECOGNITION.value

    def calibrate(
        self,
        runtime: Any,
        *,
        cache_root: Path | str | None = None,
        island_id: str = "",
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        coord_mapper: IslandCoordinateMapper | None = None,
        target_name: str | None = None,
        max_steps: int = 16,
        zoom_max: bool = True,
        enable_ocr: bool = False,
        **kwargs: Any,
    ) -> PlayerPosition3D | None:
        del kwargs
        store = IslandCacheStore(Path(cache_root)) if cache_root is not None else None
        self_name = str(target_name or "").strip() or None
        if self_name is None and store is not None:
            self_name = str(load_player_name(store.root) or "").strip() or None

        try:
            summary = locate_player_on_map_closed_loop(
                runtime,
                target_name=self_name,
                max_steps=max_steps,
                ensure_map_open=ensure_map_open,
                close_on_finish=False,
                enable_ocr=bool(enable_ocr or self_name),
                settle_s=0.18,
                zoom_max_after_found=zoom_max,
            )
            frame = summary.frame
            det = summary.detection
            pred_fxy: tuple[float, float] | None = None
            yaw_deg: float | None = None
            cardinal8: str | None = None
            fh = int(frame.shape[0]) if frame is not None else 720
            fw = int(frame.shape[1]) if frame is not None else 1280
            if det is not None:
                pred_fxy = to_normalized_1280x720(det.effective_foot_pos, fw, fh)
                if det.orange_arrow is not None:
                    yaw_deg = float(det.orange_arrow.compass_heading_deg)
                    cardinal8 = angle_to_cardinal8(det.orange_arrow.facing_angle_deg)

            base_diag: dict[str, Any] = {
                "succeeded": bool(summary.succeeded),
                "final_state": summary.final_state.value,
                "pan_steps": int(summary.pan_steps),
                "zoomed_to_max": bool(getattr(summary, "zoomed_to_max", False)),
                "reached_boundary": bool(summary.reached_boundary),
                "elapsed_seconds": float(summary.elapsed_seconds),
                "message": summary.message,
                "screen_xy_720p": [pred_fxy[0], pred_fxy[1]] if pred_fxy is not None else None,
                "cardinal8": cardinal8,
                "name": det.name_text if det is not None else None,
            }

            if frame is None or store is None:
                return None

            cids = _resolve_island_ids(store, island_id)
            if not cids:
                return None

            from obsyc.agent.action.minimap_goto import _build_in_memory_pano_cache
            from ._pose_reprobe import locate_player_on_pano_detailed

            active_uid = resolve_active_cache_uid(runtime)
            for cid in cids:
                pano_bgr = store.load_pano(cid)
                meta = store.load_meta(cid)
                if pano_bgr is None or not meta or is_synthetic_cache_pano(meta):
                    continue
                if check_existing_cache_account(meta, island_id=cid, active_uid=active_uid) != "ok":
                    continue
                pc, h_rect = _build_in_memory_pano_cache(pano_bgr, meta, store.island_dir(cid), runtime)
                det_p = locate_player_on_pano_detailed(
                    pc,
                    frame,
                    h_rect,
                    ocr_fn=getattr(runtime, "ocr", None),
                    self_name=self_name,
                    planet_name=str(meta.get("planet_name") or ""),
                    predicted_frame_xy=pred_fxy,
                    min_conf=0.22,
                    fallback_yaw_deg=yaw_deg or 0.0,
                )
                if det_p is None or det_p.pano_xy is None:
                    continue
                mapper = (
                    coord_mapper
                    if (coord_mapper is not None and (not coord_mapper.island_id or coord_mapper.island_id == cid))
                    else IslandCoordinateMapper.from_island_cache(store, cid, runtime=runtime)
                )
                eff_yaw = float(det_p.yaw_deg) if det_p.yaw_known else yaw_deg
                eff_yaw_known = bool(det_p.yaw_known or yaw_deg is not None)
                return mapper.pano_to_position3d(
                    float(det_p.pano_xy[0]),
                    float(det_p.pano_xy[1]),
                    yaw_deg=eff_yaw,
                    yaw_known=eff_yaw_known,
                    calibration_mode=self.mode,
                    source=det_p.source or "image_recognition",
                    confidence=float(det_p.confidence),
                    timestamp=time.time(),
                    meta={
                        "swipes_used": int(summary.pan_steps),
                        "pano_match_confidence": round(float(det_p.confidence), 3),
                        "image_recognition": base_diag,
                    },
                )
            return None
        finally:
            if close_on_finish and not getattr(runtime, "stopped", False):
                try:
                    close_map_safe(runtime, prefer_vk_m=True)
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass


_CALIBRATOR_REGISTRY: dict[str, PlayerPositionCalibrator] = {}


def register_position_calibrator(
    calibrator: PlayerPositionCalibrator,
    *,
    mode: str | None = None,
    overwrite: bool = True,
) -> None:
    """注册实时角色位置校准器（支持外部扩展新算法）。"""
    key = _normalize_mode(mode if mode is not None else calibrator.mode)
    if not key:
        raise ValueError("校准器 mode 不能为空。")
    if not overwrite and key in _CALIBRATOR_REGISTRY:
        raise ValueError(f"位置校准器 {key!r} 已注册。")
    _CALIBRATOR_REGISTRY[key] = calibrator


def unregister_position_calibrator(mode: str) -> PlayerPositionCalibrator | None:
    """注销已注册的位置校准器（测试或热替换用）。"""
    key = _normalize_mode(mode)
    return _CALIBRATOR_REGISTRY.pop(key, None) if key else None


def get_position_calibrator(mode: str) -> PlayerPositionCalibrator | None:
    """按规范化模式名查找已注册的校准器。"""
    key = _normalize_mode(mode)
    return _CALIBRATOR_REGISTRY.get(key) if key else None


def list_position_calibrators() -> list[str]:
    """返回全部已注册的位置校准算法模式名（按注册顺序）。"""
    return list(_CALIBRATOR_REGISTRY.keys())


def _register_default_calibrators() -> None:
    register_position_calibrator(ImageRecognitionCalibrator(), overwrite=True)
    register_position_calibrator(AxisIntersectionCalibrator(), overwrite=True)
    register_position_calibrator(GridDiffCalibrator(), overwrite=True)


_register_default_calibrators()


class PositioningService:
    """统一对外实时位置查询服务（实现 `PlayerPositionQueryService`）。"""

    def __init__(
        self,
        *,
        root: Path | str | None = None,
        cache_root: Path | str | None = None,
    ) -> None:
        self.root = Path(root).resolve() if root is not None else None
        self.cache_root = Path(cache_root).resolve() if cache_root is not None else None

    def query_position(
        self,
        runtime: Any,
        *,
        context: Any = None,
        cache_root: Path | str | None = None,
        island_id: str = "",
        mode: str | None = None,
        edge_pair: str = "auto",
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        **kwargs: Any,
    ) -> PlayerPosition3D | None:
        eff_root = self.root if self.root is not None else kwargs.pop("root", None)
        eff_cache = cache_root if cache_root is not None else self.cache_root
        if eff_cache is None:
            from obsyc.agent.runtime_paths import data_directory
            base = Path(eff_root) if eff_root is not None else data_directory(app_root())
            eff_cache = base / "cache" / "islands"
        return query_player_position(
            runtime,
            context=context,
            cache_root=eff_cache,
            island_id=island_id,
            mode=mode,
            edge_pair=edge_pair,
            ensure_map_open=ensure_map_open,
            close_on_finish=close_on_finish,
            root=eff_root,
            **kwargs,
        )


def query_player_position(
    runtime: Any,
    *,
    context: Any = None,
    cache_root: Path | str | None = None,
    island_id: str = "",
    mode: str | None = None,
    edge_pair: str = "auto",
    ensure_map_open: bool = True,
    close_on_finish: bool = True,
    coord_mapper: IslandCoordinateMapper | None = None,
    target_name: str | None = None,
    max_steps: int = 16,
    zoom_max: bool = True,
    root: Path | str | None = None,
    **kwargs: Any,
) -> PlayerPosition3D | None:
    """统一实时角色三维位置查询入口。

    核心契约：默认真正打开实时 M 地图查看（`ensure_map_open=True`），自动读取全局设置
    `PlayerPositionCalibration` 选定的算法（图像识别 / 两线相交校准 / 已注册扩展算法），
    完成实时解算后返回 `PlayerPosition3D(x, y, z)`。
    """
    eff_root = Path(root) if root is not None else None
    resolved_mode = resolve_position_calibration_mode(context, root=eff_root, explicit_mode=mode)
    calibrator = get_position_calibrator(resolved_mode)
    if calibrator is None:
        raise ValueError(
            f"未注册的位置校准模式 {resolved_mode!r}，可用模式：{list_position_calibrators()}"
        )

    eff_cache: Path | None
    if cache_root is not None:
        eff_cache = Path(cache_root)
    elif eff_root is not None:
        eff_cache = eff_root / "cache" / "islands"
    else:
        from obsyc.agent.runtime_paths import data_directory
        eff_cache = data_directory(app_root()) / "cache" / "islands"

    eff_island = str(island_id or "").strip()
    if not eff_island and coord_mapper is None and eff_cache.is_dir():
        store = IslandCacheStore(eff_cache)
        ids = store.list_island_ids()
        if len(ids) == 1:
            eff_island = ids[0]

    return calibrator.calibrate(
        runtime,
        cache_root=eff_cache,
        island_id=eff_island,
        ensure_map_open=ensure_map_open,
        close_on_finish=close_on_finish,
        coord_mapper=coord_mapper,
        target_name=target_name,
        edge_pair=edge_pair,
        max_steps=max_steps,
        zoom_max=zoom_max,
        **kwargs,
    )


__all__ = [
    "CheckpointDensitySpec",
    "GridDiffCalibrator",
    "ImageRecognitionCalibrator",
    "MAP_CHECKPOINT_DENSITY_NODE",
    "MAP_CHECKPOINT_DENSITY_OPTION",
    "MapCheckpointDensity",
    "POSITION_CALIBRATION_NODE",
    "POSITION_CALIBRATION_OPTION",
    "PositionCalibrationMode",
    "PositioningService",
    "checkpoint_density_spec",
    "get_position_calibrator",
    "list_position_calibrators",
    "parse_map_checkpoint_density",
    "query_player_position",
    "register_position_calibrator",
    "resolve_map_checkpoint_density",
    "resolve_position_calibration_mode",
    "unregister_position_calibrator",
]
