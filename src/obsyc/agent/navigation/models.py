"""统一寻路模块核心异常、上游兼容路线模型、不可变数据契约与 Protocol 接口。

本文件严格保持零 OpenCV / numpy 运行时导入，确保轻量调用方、
类型检查及测试在不触发重视觉依赖的前提下即可引用公共契约。
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum
import json
import math
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable


# --- 公共异常 ---


class NavigationError(ValueError):
    pass


class GameWindowClosed(NavigationError):
    """The controller's game window no longer exists."""


class NavigationStuckError(NavigationError):
    """Movement made no progress for the route's stuck timeout."""


# --- 上游 v0.1.18 路线与小地图契约（保留向后兼容） ---


MINIMAP_POSITION_SCORE = .55
# Coordinates use pixel edges, shared by native sampling and reference crops.
# Paired player-centered maps place the minimap arrow pivot at (181, 124) in 1080p.
MINIMAP_CENTER = (181/1.5, 124/1.5)
MINIMAP_RADIUS = 100/1.5


@dataclass(frozen=True)
class MapSpec:
    id: str
    title: str
    image: Path
    scale: float
    width: int
    height: int
    bigmap_scale: float = 0.465
    center: tuple[float, float] = MINIMAP_CENTER
    radius: float = MINIMAP_RADIUS
    position_score_floor: float | None = MINIMAP_POSITION_SCORE
    transit_radius_scale: float = 1.0
    heading_tolerance_far: float = 5.0
    heading_tolerance_near: float = 3.0
    heading_position_slack: float = 0.1
    transit_pass_radius_scale: float = 1.0


def maps(resource: Path) -> dict[str, MapSpec]:
    catalog = resource / "navigation" / "maps.json"
    try:
        items = json.loads(catalog.read_text(encoding="utf-8"))["maps"]
        return {
            item["id"]: MapSpec(
                item["id"], item["title"], catalog.parent / item["image"],
                float(item["scale_720"]), int(item["width"]), int(item["height"]),
                float(item.get("bigmap_scale_720", 0.465)),
                position_score_floor=(float(item.get("position_score_floor", MINIMAP_POSITION_SCORE))
                                      if item.get("position_score_floor", MINIMAP_POSITION_SCORE) is not None else None),
                transit_radius_scale=float(item.get("transit_radius_scale", 1.0)),
                heading_tolerance_far=float(item.get("heading_tolerance_far", 5.0)),
                heading_tolerance_near=float(item.get("heading_tolerance_near", 3.0)),
                heading_position_slack=float(item.get("heading_position_slack", 0.1)),
                transit_pass_radius_scale=float(item.get("transit_pass_radius_scale",
                                                        item.get("transit_radius_scale", 1.0))),
            ) for item in items
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise NavigationError("地图配置无法读取。") from error


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    radius: float = 3
    jump: bool = False
    action: str = ""
    params: dict[str, Any] | None = None


@dataclass(frozen=True)
class Route:
    id: str
    map_id: str
    points: tuple[Point, ...]
    start_radius: float
    timeout: float
    capacity: int | None
    document: dict[str, Any]


def parse_route(value: dict[str, Any], name: str | None = None) -> Route:
    if value.get("schema_version") not in (2, 3):
        raise NavigationError("路线格式不支持。")
    points = tuple(
        Point(float(point["x"]), float(point["y"]), float(point.get("radius", 3)),
              bool(point.get("jump", False)), point.get("action", ""), point.get("params", {}))
        for point in value["points"]
    )
    if not points:
        raise NavigationError("路线没有途经点。")
    return Route(value["id"], value["map"], points,
                 float(value.get("start_radius", 6)), float(value.get("timeout", 120)),
                 value.get("capacity"), value)


def load_route(resource: Path, name: str) -> Route | None:
    path = resource / "routes" / "daily" / f"{name}.json"
    try:
        return parse_route(json.loads(path.read_text(encoding="utf-8")), name)
    except (OSError, KeyError, TypeError, ValueError):
        return None


# --- 统一寻路数据契约 ---


@dataclass(frozen=True)
class TerrainMask:
    """单帧地形感知结果（由 OpenCV 或轻量 ONNX 后端产出）。"""

    water: Any | None = None  # 严格导航水域掩膜（严禁混入浅青鱼区或冷夜草坪）
    walkable: Any | None = None  # 可行走干沙 / 草地 / 道路掩膜
    obstacle: Any | None = None  # 礁石 / 悬崖 / 树干 / 不可通行障碍掩膜
    pier_hit: bool = False  # 木栈桥 / 坡道 / 遮阳伞命中
    pier_score: float = 0.0
    boulder_wall: bool = False  # 正前方巨石横墙命中
    boulder_ratio: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


def _opt_pair_float(raw: Any) -> tuple[float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            a, b = float(raw[0]), float(raw[1])
            if math.isfinite(a) and math.isfinite(b):
                return (a, b)
        except (TypeError, ValueError):
            return None
    return None


def _opt_pair_int(raw: Any) -> tuple[int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return None
    return None


@dataclass(frozen=True)
class PlayerPosition3D:
    """统一岛屿角色三维坐标契约（世界米制 `(x, y, z)` + 全景/栅格/区块映射与校准元信息）。

    坐标轴约定：
    - `x`: 东西向世界米制（向东为正，对应 Unity `X`）
    - `y`: 南北向世界米制（向北为正，对应 Unity `Z`）
    - `z`: 垂直高程米制（向上为正，对应 Unity `Y`；无高程信息时为 `None`）
    """

    x: float
    y: float
    z: float | None = None
    z_source: str = "none"  # "navmesh" | "inferred_tier" | "none"
    elevation_tier: int | None = None
    yaw_deg: float | None = None
    yaw_known: bool = False
    pano_xy: tuple[float, float] | None = None
    cell_xy: tuple[float, float] | None = None
    grid_cell: tuple[int, int] | None = None
    world_grid_xy: tuple[int, int] | None = None
    chunk_xy: tuple[int, int] | None = None
    island_id: str = ""
    planet_name: str = ""
    calibration_mode: str = ""
    source: str = ""
    confidence: float = 0.0
    timestamp: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def xyz(self) -> tuple[float, float, float | None]:
        """返回 `(x, y, z)`（东向、北向、高程，米）。"""
        return (self.x, self.y, self.z)

    @property
    def unity_xyz(self) -> tuple[float, float | None, float]:
        """返回 Unity Y-up 坐标 `(X, Y_elev, Z)` = `(x, z, y)`。"""
        return (self.x, self.z, self.y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(float(self.x), 3),
            "y": round(float(self.y), 3),
            "z": round(float(self.z), 3) if self.z is not None else None,
            "xyz": [
                round(float(self.x), 3),
                round(float(self.y), 3),
                round(float(self.z), 3) if self.z is not None else None,
            ],
            "unity_xyz": [
                round(float(self.x), 3),
                round(float(self.z), 3) if self.z is not None else None,
                round(float(self.y), 3),
            ],
            "z_source": str(self.z_source),
            "elevation_tier": int(self.elevation_tier) if self.elevation_tier is not None else None,
            "yaw_deg": round(float(self.yaw_deg), 2) if self.yaw_deg is not None else None,
            "yaw_known": bool(self.yaw_known),
            "pano_xy": [round(float(self.pano_xy[0]), 2), round(float(self.pano_xy[1]), 2)] if self.pano_xy is not None else None,
            "cell_xy": [round(float(self.cell_xy[0]), 3), round(float(self.cell_xy[1]), 3)] if self.cell_xy is not None else None,
            "grid_cell": [int(self.grid_cell[0]), int(self.grid_cell[1])] if self.grid_cell is not None else None,
            "world_grid_xy": [int(self.world_grid_xy[0]), int(self.world_grid_xy[1])] if self.world_grid_xy is not None else None,
            "chunk_xy": [int(self.chunk_xy[0]), int(self.chunk_xy[1])] if self.chunk_xy is not None else None,
            "island_id": str(self.island_id),
            "planet_name": str(self.planet_name),
            "calibration_mode": str(self.calibration_mode),
            "source": str(self.source),
            "confidence": round(float(self.confidence), 3),
            "timestamp": round(float(self.timestamp), 3),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "PlayerPosition3D | None":
        if not isinstance(raw, Mapping):
            return None
        try:
            x = float(raw["x"])
            y = float(raw["y"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        raw_z = raw.get("z")
        z: float | None = None
        if raw_z is not None:
            try:
                zf = float(raw_z)
                if math.isfinite(zf):
                    z = zf
            except (TypeError, ValueError):
                z = None
        raw_tier = raw.get("elevation_tier")
        tier: int | None = None
        if raw_tier is not None:
            try:
                tier = int(raw_tier)
            except (TypeError, ValueError):
                tier = None
        raw_yaw = raw.get("yaw_deg")
        yaw: float | None = None
        if raw_yaw is not None:
            try:
                yf = float(raw_yaw)
                if math.isfinite(yf):
                    yaw = yf
            except (TypeError, ValueError):
                yaw = None
        raw_meta = raw.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        try:
            confidence = float(raw.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            timestamp = float(raw.get("timestamp", 0.0) or 0.0)
        except (TypeError, ValueError):
            timestamp = 0.0
        return cls(
            x=x,
            y=y,
            z=z,
            z_source=str(raw.get("z_source") or "none"),
            elevation_tier=tier,
            yaw_deg=yaw,
            yaw_known=bool(raw.get("yaw_known", False)),
            pano_xy=_opt_pair_float(raw.get("pano_xy")),
            cell_xy=_opt_pair_float(raw.get("cell_xy")),
            grid_cell=_opt_pair_int(raw.get("grid_cell")),
            world_grid_xy=_opt_pair_int(raw.get("world_grid_xy")),
            chunk_xy=_opt_pair_int(raw.get("chunk_xy")),
            island_id=str(raw.get("island_id") or ""),
            planet_name=str(raw.get("planet_name") or ""),
            calibration_mode=str(raw.get("calibration_mode") or ""),
            source=str(raw.get("source") or ""),
            confidence=confidence,
            timestamp=timestamp,
            meta=meta,
        )


@dataclass(frozen=True)
class MapPose:
    """统一地图位姿（兼容 1D 南岸 t、2D 全岛全景坐标、航向角 yaw_deg、离屏方向、三维世界坐标与星海岛降级）。"""

    x: float | None = None  # north_up_pano_px X（或单帧归一化 X）
    y: float | None = None  # north_up_pano_px Y
    t: float | None = None  # 1D 海岸线归一化滩位 [0.0=西, 1.0=东]
    zone: str = ""  # 例如 "south_coast" | "inland" | "star_sea"
    confidence: float = 0.0
    offscreen_dir: Literal["west", "east", "north", "south"] | None = None
    mode: str = ""  # "name" | "arrow" | "translation" | "pano" | "null"
    yaw_deg: float | None = None  # 正北顺时针罗盘航向 [0, 360)
    z: float | None = None
    z_source: str = "none"
    world_xyz: tuple[float, float, float | None] | None = None
    grid_cell: tuple[int, int] | None = None
    world_grid_xy: tuple[int, int] | None = None
    elevation_tier: int | None = None
    calibration_mode: str = ""


@dataclass(frozen=True)
class MotionState:
    """单步视觉里程计与卡死/乒乓诊断状态。"""

    dx: float = 0.0
    dy: float = 0.0
    speed: float = 0.0
    stalled: bool = False
    hard_stalled: bool = False
    advanced: bool = False
    ping_pong: bool = False


@dataclass(frozen=True)
class NavDecision:
    """策略单步输出（不直接吞掉 action 主 while 循环）。"""

    kind: Literal[
        "move",  # 常规前进 / 平移 / 转向
        "turn_around",  # 海岸尽头或死锁 180° 掉头
        "bypass",  # 触发局部绕障 / 绕木栈桥
        "probe_map",  # 关键时刻建议打开 M 地图校准
        "arrived",  # 抵达目标或完成一趟巡逻
        "pause",  # 临时停步等待（如原地转向/视角恢复）
        "abort",  # 不可恢复，交由 action 决定停机或回退
    ]
    fwd: float = 0.0  # [-1, 1]
    strafe: float = 0.0  # [-1, 1]（左负右正）
    yaw_dx: int = 0
    pitch_dy: int = 0
    want_sprint: bool = False
    want_jump: bool = False
    reason: str = ""


# --- 6 个核心共用 Protocol ---


@runtime_checkable
class MotionDriver(Protocol):
    """输入驱动抽象：可替换 PC ForegroundInput 或未来 ADB ObsycTouch 虚拟摇杆。"""

    def move(self, fwd: float, strafe: float) -> None: ...
    def turn(self, dx: int, dy: int = 0) -> None: ...
    def jump(self) -> None: ...
    def set_sprint(self, want: bool, *, frame: Any | None = None, now: float = 0.0) -> None: ...
    def release_all(self) -> None: ...


@runtime_checkable
class TerrainProvider(Protocol):
    """地形感知抽象：默认 OpenCVTerrainProvider，后续可切换 OnnxTerrainProvider。"""

    def analyze(self, frame: Any, *, near_coast_end: bool = False) -> TerrainMask: ...


@runtime_checkable
class MapSession(Protocol):
    """M 地图会话抽象：with session.open(runtime): 进入，`try/finally` 必定安全退图。"""

    def open(self, runtime: Any) -> AbstractContextManager[Any]: ...
    def drag(self, dx: int, dy: int, *, duration_ms: int = 340, post_delay: float = 0.30) -> Any: ...
    def track_target(self, name: str, *, aliases: tuple[str, ...] = ()) -> bool: ...


@runtime_checkable
class MapLocator(Protocol):
    """地图定位抽象：统一 1D 南岸、2D 全岛全景、边缘 ◀ 指示与星海岛 NullLocator。"""

    def locate(self, frame: Any, *, runtime: Any | None = None) -> MapPose: ...


@runtime_checkable
class OdometryTracker(Protocol):
    """视觉里程计与卡死判定抽象。"""

    def step(self, frame: Any, dt: float, *, sprinting: bool = False) -> MotionState: ...
    def reset(self) -> None: ...


@runtime_checkable
class NavStrategy(Protocol):
    """上层走位策略统一由 action 主循环逐帧驱动，不独占 while 循环。"""

    def step(self, frame: Any, now: float) -> NavDecision: ...
    def reset(self) -> None: ...


@runtime_checkable
class ElevationProvider(Protocol):
    """高程采样协议：输入连续单格 `(cell_x, cell_y)` 返回 `(z_m, z_source, elevation_tier)`。"""

    def sample_elevation(self, cell_x: float, cell_y: float) -> tuple[float | None, str, int | None]: ...


@runtime_checkable
class CoordinateMapper(Protocol):
    """岛屿坐标变换协议：统一全景像素、连续单格与世界三维 `(x, y, z)` 互转。"""

    def pano_to_position3d(
        self,
        pano_x: float,
        pano_y: float,
        *,
        yaw_deg: float | None = None,
        yaw_known: bool = False,
        calibration_mode: str = "",
        source: str = "",
        confidence: float = 0.0,
        timestamp: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> PlayerPosition3D: ...

    def cell_to_position3d(
        self,
        cell_x: float,
        cell_y: float,
        *,
        yaw_deg: float | None = None,
        yaw_known: bool = False,
        calibration_mode: str = "",
        source: str = "",
        confidence: float = 0.0,
        timestamp: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> PlayerPosition3D: ...

    def world_to_cell(self, world_x: float, world_y: float) -> tuple[float, float]: ...


@runtime_checkable
class PlayerPositionCalibrator(Protocol):
    """可插拔的实时角色位置校准器协议（图像识别、两线相交校准及自定义扩展）。"""

    @property
    def mode(self) -> str: ...

    def calibrate(
        self,
        runtime: Any,
        *,
        cache_root: Path | str | None = None,
        island_id: str = "",
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        **kwargs: Any,
    ) -> PlayerPosition3D | None: ...


@runtime_checkable
class PlayerPositionQueryService(Protocol):
    """统一对外实时位置查询服务协议（默认实时打开 M 地图按全局配置校准算法计算）。"""

    def query_position(
        self,
        runtime: Any,
        *,
        context: Any = None,
        cache_root: Path | str | None = None,
        island_id: str = "",
        mode: str | None = None,
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        **kwargs: Any,
    ) -> PlayerPosition3D | None: ...


class MapCheckpointDensity(StrEnum):
    """寻路检查点密度（与移动端低/中/高三档对齐，控制中途打开 M 地图重定位的频率）。"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class CheckpointDensitySpec:
    """单档位检查点密度对应的普适锚定与重定位阈值。

    - `low`（低：高精度少开图）：开局完成一次标定后默认零周期开图，仅真实卡滞/跳失败/失联触发紧急复核；
    - `medium`（中：默认均衡）：长途约 45m 或 32s 复核一次；
    - `high`（高：频繁开图校准）：复杂密集障碍/多高台场景约 12m 或 10s 校准一次。
    """

    density: MapCheckpointDensity
    anchor_distance_m: float
    zero_periodic_reprobe: bool
    sigma_reprobe_thresh_cells: float
    sigma_yaw_thresh_deg: float
    events_per_reprobe: int
    min_reprobe_cooldown_sec: float
    emergency_reprobe_cooldown_sec: float


_CHECKPOINT_DENSITY_SPECS: dict[MapCheckpointDensity, CheckpointDensitySpec] = {
    MapCheckpointDensity.LOW: CheckpointDensitySpec(
        density=MapCheckpointDensity.LOW,
        anchor_distance_m=144.0,
        zero_periodic_reprobe=True,
        sigma_reprobe_thresh_cells=16.0,
        sigma_yaw_thresh_deg=45.0,
        events_per_reprobe=30,
        min_reprobe_cooldown_sec=120.0,
        emergency_reprobe_cooldown_sec=12.0,
    ),
    MapCheckpointDensity.MEDIUM: CheckpointDensitySpec(
        density=MapCheckpointDensity.MEDIUM,
        anchor_distance_m=45.0,
        zero_periodic_reprobe=False,
        sigma_reprobe_thresh_cells=6.0,
        sigma_yaw_thresh_deg=24.0,
        events_per_reprobe=10,
        min_reprobe_cooldown_sec=32.0,
        emergency_reprobe_cooldown_sec=12.0,
    ),
    MapCheckpointDensity.HIGH: CheckpointDensitySpec(
        density=MapCheckpointDensity.HIGH,
        anchor_distance_m=12.0,
        zero_periodic_reprobe=False,
        sigma_reprobe_thresh_cells=2.5,
        sigma_yaw_thresh_deg=18.0,
        events_per_reprobe=4,
        min_reprobe_cooldown_sec=10.0,
        emergency_reprobe_cooldown_sec=10.0,
    ),
}

_CHECKPOINT_DENSITY_ALIASES: dict[str, MapCheckpointDensity] = {
    "low": MapCheckpointDensity.LOW,
    "sparse": MapCheckpointDensity.LOW,
    "minimal": MapCheckpointDensity.LOW,
    "few": MapCheckpointDensity.LOW,
    "less": MapCheckpointDensity.LOW,
    "medium": MapCheckpointDensity.MEDIUM,
    "med": MapCheckpointDensity.MEDIUM,
    "balanced": MapCheckpointDensity.MEDIUM,
    "normal": MapCheckpointDensity.MEDIUM,
    "default": MapCheckpointDensity.MEDIUM,
    "high": MapCheckpointDensity.HIGH,
    "dense": MapCheckpointDensity.HIGH,
    "frequent": MapCheckpointDensity.HIGH,
    "many": MapCheckpointDensity.HIGH,
    "more": MapCheckpointDensity.HIGH,
}


def parse_map_checkpoint_density(
    raw: object,
    fallback: MapCheckpointDensity = MapCheckpointDensity.MEDIUM,
) -> MapCheckpointDensity:
    """将枚举、字符串或配置别名解析为规范 `MapCheckpointDensity`。"""
    if isinstance(raw, MapCheckpointDensity):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _CHECKPOINT_DENSITY_ALIASES:
            return _CHECKPOINT_DENSITY_ALIASES[key]
    return fallback


def checkpoint_density_spec(
    density: MapCheckpointDensity | str = MapCheckpointDensity.MEDIUM,
) -> CheckpointDensitySpec:
    """返回指定检查点密度档位对应的不可变参数表。"""
    resolved = parse_map_checkpoint_density(density)
    return _CHECKPOINT_DENSITY_SPECS[resolved]


__all__ = [
    "CheckpointDensitySpec",
    "CoordinateMapper",
    "ElevationProvider",
    "GameWindowClosed",
    "MINIMAP_CENTER",
    "MINIMAP_POSITION_SCORE",
    "MINIMAP_RADIUS",
    "MapCheckpointDensity",
    "MapLocator",
    "MapPose",
    "MapSession",
    "MapSpec",
    "MotionDriver",
    "MotionState",
    "NavDecision",
    "NavStrategy",
    "NavigationError",
    "NavigationStuckError",
    "OdometryTracker",
    "PlayerPosition3D",
    "PlayerPositionCalibrator",
    "PlayerPositionQueryService",
    "Point",
    "Route",
    "TerrainMask",
    "TerrainProvider",
    "checkpoint_density_spec",
    "load_route",
    "maps",
    "parse_map_checkpoint_density",
    "parse_route",
]
