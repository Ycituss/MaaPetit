"""Stage B 全链路离线单测：全局设置、三维坐标/高程、两线相交校准、统一查询服务与 MCP 工具。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest

from obsyc.agent.navigation import (
    AxisIntersectionCalibrator,
    CoordinateMapper,
    ElevationProvider,
    ImageRecognitionCalibrator,
    IslandCoordinateMapper,
    IslandElevationProvider,
    MapPose,
    POSITION_CALIBRATION_NODE,
    POSITION_CALIBRATION_OPTION,
    PlayerPosition3D,
    PlayerPositionCalibrator,
    PlayerPositionQueryService,
    PositionCalibrationMode,
    PositioningService,
    get_position_calibrator,
    list_position_calibrators,
    measure_chunk_period_from_frame,
    query_player_position,
    register_position_calibrator,
    resolve_position_calibration_mode,
    solve_intersection_cell,
    unregister_position_calibrator,
)
from obsyc.agent.navigation.game_cache import WorldGrid
from obsyc.agent.navigation.map_player_locator import (
    MapOrangeArrowInfo,
    MapPlayerDetection,
    MapPlayerLocateState,
    locate_map_player,
)
from obsyc.agent.navigation.minimap_bridge import _serialize_pose
from obsyc.agent.navigation.pose_fusion import PoseEstimator2D, reprobe_player_on_map
from obsyc.agent.navigation.terrain_cost import (
    SEA_HEIGHT_M,
    TERRAIN_CLIFF_1,
    TERRAIN_FLAT,
    TERRAIN_WATER_DEEP,
)
from obsyc.agent.navigation.jump_edges import LEVEL_M

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. 全局设置选项与模式解析
# ---------------------------------------------------------------------------


def test_runtime_option_pipeline_and_i18n_and_mode_resolution() -> None:
    runtime_opt = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
    assert POSITION_CALIBRATION_OPTION in runtime_opt["global_option"]
    engine = next(s for s in runtime_opt["setting"] if s["name"] == "game_engine")
    assert POSITION_CALIBRATION_OPTION in engine["option"]
    opt_def = runtime_opt["option"][POSITION_CALIBRATION_OPTION]
    assert opt_def["type"] == "select"
    assert opt_def["default_case"] == "ImageRecognition"
    cases = {c["name"]: c for c in opt_def["cases"]}
    assert cases["ImageRecognition"]["pipeline_override"][POSITION_CALIBRATION_NODE]["custom_action_param"]["mode"] == "image_recognition"
    assert cases["AxisIntersection"]["pipeline_override"][POSITION_CALIBRATION_NODE]["custom_action_param"]["mode"] == "axis_intersection"
    assert cases["GridDiff"]["pipeline_override"][POSITION_CALIBRATION_NODE]["custom_action_param"]["mode"] == "grid_diff"

    from obsyc.agent.navigation import (
        MAP_CHECKPOINT_DENSITY_NODE,
        MAP_CHECKPOINT_DENSITY_OPTION,
        MapCheckpointDensity,
        checkpoint_density_spec,
        resolve_map_checkpoint_density,
    )
    from obsyc.agent.navigation.pose_fusion import PoseConfig, apply_checkpoint_density_to_pose_config

    assert MAP_CHECKPOINT_DENSITY_OPTION in runtime_opt["global_option"]
    assert MAP_CHECKPOINT_DENSITY_OPTION in engine["option"]
    dens_opt = runtime_opt["option"][MAP_CHECKPOINT_DENSITY_OPTION]
    assert dens_opt["type"] == "select"
    assert dens_opt["default_case"] == "medium"
    dens_cases = {c["name"]: c for c in dens_opt["cases"]}
    for cname in ("low", "medium", "high"):
        assert dens_cases[cname]["pipeline_override"][MAP_CHECKPOINT_DENSITY_NODE]["custom_action_param"]["density"] == cname

    nav_tasks = json.loads((ROOT / "tasks" / "Navigation.json").read_text(encoding="utf-8"))
    mg_task = next(t for t in nav_tasks["task"] if t["name"] == "minimap_goto")
    assert "MinimapGoto_CheckpointDensity" in mg_task["option"]

    pipeline = json.loads((ROOT / "resource" / "pipeline" / "runtime_options.json").read_text(encoding="utf-8"))
    node = pipeline[POSITION_CALIBRATION_NODE]
    assert node["custom_action"] == "obsyc.feature_settings"
    assert node["custom_action_param"]["mode"] == "image_recognition"
    assert pipeline[MAP_CHECKPOINT_DENSITY_NODE]["custom_action_param"]["density"] == "medium"

    for locale in ("zh_cn.json", "zh_tw.json", "en_us.json", "ja_jp.json", "ko_kr.json", "vi_vn.json"):
        dic = json.loads((ROOT / "resource" / "i18n" / locale).read_text(encoding="utf-8"))
        for suffix in ("label", "description", "case.ImageRecognition", "case.AxisIntersection", "case.GridDiff"):
            key = f"option.{POSITION_CALIBRATION_OPTION}.{suffix}"
            assert dic.get(key), f"missing {key} in {locale}"
        for suffix in ("label", "description", "case.low", "case.medium", "case.high"):
            key = f"option.{MAP_CHECKPOINT_DENSITY_OPTION}.{suffix}"
            assert dic.get(key), f"missing {key} in {locale}"
        assert dic.get("option.MinimapGoto_CheckpointDensity.case.inherit"), f"missing inherit label in {locale}"

    # 校验三档单调性与 PoseEstimator2D 低密度零周期开图 + 硬异常紧急放行
    spec_low = checkpoint_density_spec("low")
    spec_med = checkpoint_density_spec("medium")
    spec_high = checkpoint_density_spec("high")
    assert spec_low.anchor_distance_m > spec_med.anchor_distance_m > spec_high.anchor_distance_m
    assert spec_low.min_reprobe_cooldown_sec > spec_med.min_reprobe_cooldown_sec > spec_high.min_reprobe_cooldown_sec
    assert spec_low.zero_periodic_reprobe is True
    assert spec_med.zero_periodic_reprobe is False

    low_cfg = apply_checkpoint_density_to_pose_config(PoseConfig(tile_px=32.0), "low", tile_px=32.0)
    est_low = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=low_cfg)
    est_low.apply_map_anchor(100.0, 100.0, 0.0, allow_online_cal=False, now_sec=0.0)
    est_low.sigma_xy = 999.0
    assert est_low.should_reprobe_map(now_sec=300.0).should_reprobe is False
    # 即使在 120s 常规冷却内（仅过 15s >= 12s 紧急上限），硬卡滞仍可紧急开图纠偏
    em = est_low.should_reprobe_map(now_sec=15.0, hard_stalled=True)
    assert em.should_reprobe is True and em.forced is True

    # 检查点密度解析优先级：explicit > context > mxu-Obsyc.json > default
    class _FakeDensityCtx:
        def __init__(self, d: str) -> None:
            self._d = d

        def get_node_data(self, name: str) -> dict[str, Any]:
            if name == MAP_CHECKPOINT_DENSITY_NODE:
                return {"action": {"param": {"custom_action_param": {"density": self._d}}}}
            return {}

    with tempfile.TemporaryDirectory() as tmp:
        fake_root = Path(tmp)
        assert resolve_map_checkpoint_density(root=fake_root) == MapCheckpointDensity.MEDIUM
        cfg_path = fake_root / "config" / "mxu-Obsyc.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            json.dumps({"globalOptionValues": {MAP_CHECKPOINT_DENSITY_OPTION: {"type": "select", "caseName": "low"}}}),
            encoding="utf-8",
        )
        assert resolve_map_checkpoint_density(root=fake_root) == MapCheckpointDensity.LOW
        assert resolve_map_checkpoint_density(_FakeDensityCtx("high"), root=fake_root) == MapCheckpointDensity.HIGH
        assert resolve_map_checkpoint_density(_FakeDensityCtx("high"), root=fake_root, explicit_density="inherit") == MapCheckpointDensity.HIGH
        assert resolve_map_checkpoint_density(_FakeDensityCtx("high"), root=fake_root, explicit_density="low") == MapCheckpointDensity.LOW

    # 优先级测试：explicit > context > mxu-Obsyc.json > default
    class _FakeCtx:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def get_node_data(self, name: str) -> dict[str, Any]:
            if name == POSITION_CALIBRATION_NODE:
                return {"action": {"param": {"custom_action_param": {"mode": self._mode}}}}
            return {}

    with tempfile.TemporaryDirectory() as tmp:
        fake_root = Path(tmp)
        assert resolve_position_calibration_mode(root=fake_root) == "image_recognition"

        cfg_path = fake_root / "config" / "mxu-Obsyc.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            json.dumps({
                "globalOptionValues": {
                    POSITION_CALIBRATION_OPTION: {"type": "select", "caseName": "AxisIntersection"}
                }
            }),
            encoding="utf-8",
        )
        assert resolve_position_calibration_mode(root=fake_root) == "axis_intersection"
        assert resolve_position_calibration_mode(_FakeCtx("image_recognition"), root=fake_root) == "image_recognition"
        assert resolve_position_calibration_mode(_FakeCtx("image_recognition"), root=fake_root, explicit_mode="axis_intersection") == "axis_intersection"


# ---------------------------------------------------------------------------
# 2. WorldGrid 连续零半格、高程采样与三维坐标契约/Protocol
# ---------------------------------------------------------------------------


def test_world_grid_continuous_elevation_and_mapper_protocols() -> None:
    wg = WorldGrid()
    # 连续零半格映射：格 (col, row) 中心在 (col + 0.5, row + 0.5)
    wx, wz = wg.continuous_cell_to_world(10.5, 20.5)
    u, v = wg.continuous_world_position(wx, wz)
    assert math.isclose(u, 10.5, abs_tol=1e-6)
    assert math.isclose(v, 20.5, abs_tol=1e-6)
    assert wg.continuous_cell_index(u, v) == (10, 20)
    assert wg.continuous_cell_index(10.0, 20.0) == (10, 20)
    assert wg.continuous_cell_index(10.999, 20.999) == (10, 20)

    # 保护既有离散 world_position / cell_to_world 行为不被改动
    ox, oz = wg.cell_to_world(10, 20)
    assert wg.world_position(ox, oz) == pytest.approx((10.0, 20.0), abs=1e-6)

    # NavMesh 高程真值 + 3×3 NaN 邻域反距离插值
    h_arr = np.full((12, 12), np.nan, dtype=np.float32)
    h_arr[4, 5] = 0.80
    h_arr[4, 7] = 1.40
    h_arr[3, 6] = 0.80
    h_arr[5, 6] = 1.40
    ep_nav = IslandElevationProvider(terrain_height=h_arr)
    assert isinstance(ep_nav, ElevationProvider)
    z_exact, src_exact, tier_exact = ep_nav.sample_elevation(5.5, 4.5)
    assert z_exact == pytest.approx(0.80, abs=1e-3)
    assert src_exact == "navmesh"
    assert tier_exact == int(round((0.80 - SEA_HEIGHT_M) / LEVEL_M))

    z_idw, src_idw, tier_idw = ep_nav.sample_elevation(6.5, 4.5)
    assert src_idw == "navmesh"
    assert z_idw == pytest.approx(1.10, abs=0.05)
    assert tier_idw is not None

    # 无 NavMesh 时基于 terrain_code 做 BFS 跨崖层高推断
    tc = np.full((15, 15), TERRAIN_WATER_DEEP, dtype=np.uint8)
    tc[2:13, 2:13] = TERRAIN_FLAT       # 海岸平地 tier=1
    tc[4:11, 4:11] = TERRAIN_CLIFF_1    # 环状第一道悬崖（2格宽）
    tc[6:9, 6:9] = TERRAIN_FLAT         # 台地内部 tier=2
    ep_tc = IslandElevationProvider(terrain_code=tc)
    z0, s0, t0 = ep_tc.sample_elevation(0.5, 0.5)
    z1, s1, t1 = ep_tc.sample_elevation(2.5, 2.5)
    z2, s2, t2 = ep_tc.sample_elevation(7.5, 7.5)
    assert (s0, t0) == ("inferred_tier", 0)
    assert (s1, t1) == ("inferred_tier", 1)
    assert (s2, t2) == ("inferred_tier", 2)
    assert z0 == pytest.approx(SEA_HEIGHT_M, abs=1e-3)
    assert z1 == pytest.approx(SEA_HEIGHT_M + LEVEL_M, abs=1e-3)
    assert z2 == pytest.approx(SEA_HEIGHT_M + 2.0 * LEVEL_M, abs=1e-3)

    # 无任何高程数据
    assert IslandElevationProvider().sample_elevation(1.0, 1.0) == (None, "none", None)

    # IslandCoordinateMapper + PlayerPosition3D + Protocol 检查
    mapper = IslandCoordinateMapper(
        world_grid=WorldGrid(width=15, height=15),
        cell_px=32.0,
        elevation_provider=ep_tc,
        island_id="isle_demo",
        planet_name="星谷",
    )
    assert isinstance(mapper, CoordinateMapper)
    assert isinstance(AxisIntersectionCalibrator(), PlayerPositionCalibrator)
    assert isinstance(ImageRecognitionCalibrator(), PlayerPositionCalibrator)
    assert isinstance(PositioningService(), PlayerPositionQueryService)

    pos3d = mapper.pano_to_position3d(7.5 * 32.0, 7.5 * 32.0, yaw_deg=90.0, yaw_known=True, calibration_mode="axis_intersection")
    assert pos3d.grid_cell == (7, 7)
    assert pos3d.z == pytest.approx(z2, abs=1e-3)
    assert pos3d.xyz == (pos3d.x, pos3d.y, pos3d.z)
    assert pos3d.unity_xyz == (pos3d.x, pos3d.z, pos3d.y)
    restored = PlayerPosition3D.from_dict(pos3d.to_dict())
    assert restored is not None
    assert restored.xyz == pos3d.xyz
    assert restored.grid_cell == (7, 7)
    assert mapper.world_to_cell(pos3d.x, pos3d.y) == pytest.approx((7.5, 7.5), abs=1e-2)


# ---------------------------------------------------------------------------
# 3. 两线相交校准全流程仿真（含离屏拉入、最大缩放、串轴漂移抵消与残差补偿）
# ---------------------------------------------------------------------------


def _draw_plate(img: np.ndarray, cx: int, cy: int, scale: float = 0.67) -> None:
    gw, gh, gap = max(5, int(round(12 * scale))), max(8, int(round(18 * scale))), max(2, int(round(5 * scale)))
    total_w = 4 * gw + 3 * gap
    x0, y0 = int(round(cx - total_w / 2)), int(round(cy - gh / 2))
    st = max(2, int(round(3 * scale)))
    for i in range(4):
        gx = x0 + i * (gw + gap)
        cv2.rectangle(img, (gx - st, y0 - st), (gx + gw + st, y0 + gh + st), (24, 48, 86), -1)
        cv2.rectangle(img, (gx, y0), (gx + gw, y0 + gh), (232, 244, 250), -1)


def _draw_tri(
    img: np.ndarray, center: tuple[float, float], angle_deg: float,
    tip_len: float, base_half: float, fill_bgr: tuple[int, int, int],
    stroke_bgr: tuple[int, int, int] | None = None,
) -> None:
    rad = math.radians(angle_deg)
    fx, fy = math.cos(rad), math.sin(rad)
    px, py = -fy, fx
    cx, cy = center
    tip = (cx + fx * tip_len, cy + fy * tip_len)
    bx, by = cx - fx * (tip_len * 0.55), cy - fy * (tip_len * 0.55)
    pts = np.array([tip, (bx + px * base_half, by + py * base_half), (bx - px * base_half, by - py * base_half)], dtype=np.int32)
    if stroke_bgr is not None:
        cv2.polylines(img, [pts], True, stroke_bgr, 3)
    cv2.fillPoly(img, [pts], fill_bgr)


def _build_synthetic_world(
    chunks_x: int = 8, chunks_y: int = 6, chunk_px: int = 256,
) -> np.ndarray:
    """生成带非重复地形斑块与真实 16×16 绿色区块网格线的全岛合成底图。"""
    w, h = chunks_x * chunk_px, chunks_y * chunk_px
    rng = np.random.default_rng(202612)
    canvas = np.full((h, w, 3), (62, 102, 68), dtype=np.uint8)
    # 铺设丰富非周期地形圆斑，确保模板匹配无重复纹理歧义。
    for _ in range(420):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        rad = int(rng.integers(14, 46))
        col = (int(rng.integers(35, 155)), int(rng.integers(60, 145)), int(rng.integers(40, 165)))
        cv2.circle(canvas, (cx, cy), rad, col, -1)
    # 绘制标准绿色 16×16 区块线（满足 G + 0.45R - 1.45B 绿色凸显特征）。
    for ix in range(chunks_x + 1):
        x = min(w - 1, ix * chunk_px)
        cv2.line(canvas, (x, 0), (x, h - 1), (30, 235, 45), 2)
    for iy in range(chunks_y + 1):
        y = min(h - 1, iy * chunk_px)
        cv2.line(canvas, (0, y), (w - 1, y), (30, 235, 45), 2)
    return canvas


class _VirtualMapRuntime:
    """仿真带真实世界边界、缩放与手滑串轴漂移的实时 M 地图运行时。"""

    def __init__(
        self,
        world_max: np.ndarray,
        *,
        player_world_px: tuple[float, float],
        cam_center_px: tuple[float, float],
        map_open: bool = False,
        cross_axis_drift_ratio: float = 0.10,
    ) -> None:
        self.world_max = world_max
        self.player_world_px = player_world_px
        self.cam_x, self.cam_y = float(cam_center_px[0]), float(cam_center_px[1])
        self.map_open = map_open
        self.zoomed_max = False
        self.cross_axis_drift_ratio = float(cross_axis_drift_ratio)
        self.stopped = False
        self.opened_count = 0
        self.closed_count = 0
        self.zoom_clicks = 0
        self.swipes: list[tuple[int, int, int, int]] = []
        self.logs: list[str] = []
        self._fw, self._fh = 1280, 720

    def _clamp_cam(self) -> None:
        wh, ww = self.world_max.shape[:2]
        scale = 1.0 if self.zoomed_max else 0.5
        half_w = (self._fw * 0.5) / scale
        half_h = (self._fh * 0.5) / scale
        self.cam_x = max(half_w, min(ww - half_w, self.cam_x))
        self.cam_y = max(half_h, min(wh - half_h, self.cam_y))

    def log(self, text: str, **_kw: Any) -> None:
        self.logs.append(text)

    def sleep(self, _s: float) -> None:
        return None

    def find_text(self, *_a: Any, **_kw: Any) -> None:
        return None

    def ocr(self, *_a: Any, **_kw: Any) -> list[Any]:
        return []

    def press_key(self, target: Any, **_kw: Any) -> bool:
        if target in (ord("M"), "map", "m", "M"):
            self.map_open = not self.map_open
            if self.map_open:
                self.opened_count += 1
            else:
                self.closed_count += 1
        return True

    def click(self, x: int, y: int, **_kw: Any) -> bool:
        if x < 90 and 180 <= y <= 270:
            self.zoom_clicks += 1
            if self.zoom_clicks >= 4:
                self.zoomed_max = True
                self._clamp_cam()
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_kw: Any) -> bool:
        self.swipes.append((x1, y1, x2, y2))
        dx_drag = float(x2 - x1)
        dy_drag = float(y2 - y1)
        # 模拟实机纯垂直手滑时自带横向串轴漂移（证明两轴向量求和可精确抵消）。
        if abs(dy_drag) > abs(dx_drag) and abs(dx_drag) < 5.0:
            dx_drag += dy_drag * self.cross_axis_drift_ratio
        scale = 1.0 if self.zoomed_max else 0.5
        # 拖拽内容 (+dx_drag, +dy_drag) 使相机中心反方向移动 (-dx_drag/scale, -dy_drag/scale)。
        self.cam_x -= dx_drag / scale
        self.cam_y -= dy_drag / scale
        self._clamp_cam()
        return True

    def capture(self, **_kw: Any) -> np.ndarray:
        if not self.map_open:
            # 3D 主画面（非 M 图）
            return np.full((self._fh, self._fw, 3), (140, 120, 90), dtype=np.uint8)
        self._clamp_cam()
        wh, ww = self.world_max.shape[:2]
        scale = 1.0 if self.zoomed_max else 0.5
        src_w = int(round(self._fw / scale))
        src_h = int(round(self._fh / scale))
        x0 = max(0, min(ww - src_w, int(round(self.cam_x - src_w * 0.5))))
        y0 = max(0, min(wh - src_h, int(round(self.cam_y - src_h * 0.5))))
        crop = self.world_max[y0 : y0 + src_h, x0 : x0 + src_w]
        frame = crop.copy() if (src_w == self._fw and src_h == self._fh) else cv2.resize(crop, (self._fw, self._fh), interpolation=cv2.INTER_AREA)

        # 绘制玩家：在屏内画铭牌+橙箭头（脚底偏移与 player_locator 一致），离屏则在安全内缘画白箭头。
        sx = (self.player_world_px[0] - x0) * scale
        sy = (self.player_world_px[1] - y0) * scale
        sc_ui = self._fh / 1080.0
        if 90.0 <= sx <= self._fw - 90.0 and 95.0 <= sy <= 535.0:
            # 橙箭头朝东 (screen_deg=0° -> compass=90°)，脚底位于质心后方 0.33*sqrt(area)
            _draw_plate(frame, int(round(sx)), int(round(sy - 47.0 * sc_ui)), scale=sc_ui)
            _draw_tri(frame, (sx + 6.0, sy), 0.0, tip_len=13.0 * sc_ui, base_half=20.0 * sc_ui, fill_bgr=(10, 118, 255))
        else:
            vx, vy = sx - self._fw * 0.5, sy - self._fh * 0.5
            ang = math.degrees(math.atan2(vy, vx))
            ux, uy = vx / max(1e-6, math.hypot(vx, vy)), vy / max(1e-6, math.hypot(vx, vy))
            px = int(round(max(220.0, min(self._fw - 220.0, self._fw * 0.5 + ux * 360.0))))
            py = int(round(max(150.0, min(460.0, self._fh * 0.5 + uy * 200.0))))
            _draw_plate(frame, px, py, scale=sc_ui)
            _draw_tri(frame, (px + ux * 36.0 * sc_ui, py + uy * 36.0 * sc_ui), ang, tip_len=16.0 * sc_ui, base_half=11.0 * sc_ui, fill_bgr=(232, 244, 250), stroke_bgr=(24, 48, 86))

        # 底部 M 图识别深灰条（令 beacon_nav._is_map_open 返回 True）
        frame[650:712, 80:1120] = (59, 64, 65)
        return frame


@pytest.mark.parametrize(
    ("edge_pair", "true_cell", "init_cam_cell"),
    [
        ("top_left", (48.0, 32.0), (96.0, 64.0)),      # 初始离屏（在西北方）→ 拉入居中 → 上+左求交
        ("bottom_right", (86.0, 60.0), (42.0, 28.0)),  # 初始离屏（在东南方）→ 拉入居中 → 下+右求交
    ],
)
def test_axis_intersection_calibrator_full_e2e(
    edge_pair: str,
    true_cell: tuple[float, float],
    init_cam_cell: tuple[float, float],
) -> None:
    chunks_x, chunks_y, chunk_px = 8, 6, 256
    cell_px = chunk_px / 16.0  # 16 px/cell
    world_img = _build_synthetic_world(chunks_x, chunks_y, chunk_px)
    wg = WorldGrid(width=chunks_x * 16, height=chunks_y * 16)
    h_grid = np.full((wg.height, wg.width), 0.80, dtype=np.float32)
    mapper = IslandCoordinateMapper(
        world_grid=wg,
        cell_px=cell_px,
        elevation_provider=IslandElevationProvider(terrain_height=h_grid),
        island_id="synth_isle",
        planet_name="测试岛",
    )

    # 先验证单帧绿线周期提取准确
    rt = _VirtualMapRuntime(
        world_img,
        player_world_px=(true_cell[0] * cell_px, true_cell[1] * cell_px),
        cam_center_px=(init_cam_cell[0] * cell_px, init_cam_cell[1] * cell_px),
        map_open=False,
        cross_axis_drift_ratio=0.10,
    )
    cal = AxisIntersectionCalibrator(settle_s=0.0, max_edge_steps=20)
    pos3d = cal.calibrate(
        rt,
        coord_mapper=mapper,
        edge_pair=edge_pair,
        ensure_map_open=True,
        close_on_finish=True,
    )

    assert rt.opened_count == 1
    assert rt.closed_count == 1
    assert rt.map_open is False
    assert pos3d is not None
    assert pos3d.calibration_mode == "axis_intersection"
    assert pos3d.z == pytest.approx(0.80, abs=1e-3)
    assert pos3d.z_source == "navmesh"
    assert pos3d.cell_xy is not None

    # 校验两线相交精度（允许含箭头脚底微偏与模板量化误差，须在 1.5 格 / 0.9 m 内）
    assert abs(pos3d.cell_xy[0] - true_cell[0]) < 1.5
    assert abs(pos3d.cell_xy[1] - true_cell[1]) < 1.5
    true_wx, true_wy = wg.continuous_cell_to_world(*true_cell)
    assert abs(pos3d.x - true_wx) < 0.9
    assert abs(pos3d.y - true_wy) < 0.9

    diag = pos3d.meta["axis_intersection"]
    assert diag["edge_pair"] == edge_pair
    assert diag["vertical_reached_edge"] is True
    assert diag["horizontal_reached_edge"] is True
    assert abs(diag["chunk_dx_px"] - chunk_px) <= 4.0
    assert abs(diag["chunk_dy_px"] - chunk_px) <= 4.0


def test_solve_intersection_cell_cancels_cross_axis_drift_and_residual() -> None:
    wg = WorldGrid(width=208, height=144)
    # 模拟串轴漂移 + 残差补偿精确代数归零：
    # true=(80, 50), chunk=320px (cell=20px), frame=1280x720 (corner_cam=(32, 18))
    # residual=(+10, -20)px -> cam_start=(79.5, 51.0)
    # total_dx = 40(串轴) + 910(水平) = 950px, total_dy = 660px
    cx, cy, diag = solve_intersection_cell(
        total_dx=950.0,
        total_dy=660.0,
        res_x_px=10.0,
        res_y_px=-20.0,
        chunk_dx_px=320.0,
        chunk_dy_px=320.0,
        frame_size=(1280, 720),
        world_grid=wg,
        edge_pair="top_left",
    )
    assert cx == pytest.approx(80.0, abs=1e-6)
    assert cy == pytest.approx(50.0, abs=1e-6)
    assert diag["chunks_traveled"] == pytest.approx([3.0, 2.0], abs=1e-4)

    # 校验单帧绿线周期提取函数
    world_img = _build_synthetic_world(6, 5, 256)
    m = measure_chunk_period_from_frame(world_img[:720, :1280])
    assert m.chunk_dx_px == pytest.approx(256.0, abs=3.0)
    assert m.chunk_dy_px == pytest.approx(256.0, abs=3.0)


# ---------------------------------------------------------------------------
# 4. 统一查询服务、全局设置路由、可插拔注册表与 reprobe 派发
# ---------------------------------------------------------------------------


def test_query_player_position_routing_and_custom_registry() -> None:
    assert "image_recognition" in list_position_calibrators()
    assert "axis_intersection" in list_position_calibrators()

    calls: list[dict[str, Any]] = []

    class _DummyCalibrator:
        mode = "custom_test_algo"

        def calibrate(
            self,
            runtime: Any,
            *,
            cache_root: Path | str | None = None,
            island_id: str = "",
            ensure_map_open: bool = True,
            close_on_finish: bool = True,
            **kwargs: Any,
        ) -> PlayerPosition3D:
            calls.append({
                "runtime": runtime,
                "cache_root": cache_root,
                "island_id": island_id,
                "ensure_map_open": ensure_map_open,
                "close_on_finish": close_on_finish,
                "kwargs": kwargs,
            })
            return PlayerPosition3D(
                x=12.3, y=-4.5, z=0.8, z_source="navmesh", elevation_tier=2,
                yaw_deg=90.0, yaw_known=True, pano_xy=(320.0, 160.0),
                grid_cell=(10, 5), calibration_mode=self.mode, source="dummy", confidence=0.98,
            )

    register_position_calibrator(_DummyCalibrator())
    try:
        assert get_position_calibrator("custom_test_algo") is not None
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            cfg_path = fake_root / "config" / "mxu-Obsyc.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps({"globalOptionValues": {POSITION_CALIBRATION_OPTION: {"type": "select", "caseName": "custom_test_algo"}}}),
                encoding="utf-8",
            )
            rt = mock.Mock()
            pos = query_player_position(rt, root=fake_root)
            assert pos is not None
            assert pos.xyz == (12.3, -4.5, 0.8)
            assert pos.calibration_mode == "custom_test_algo"
            assert calls[-1]["ensure_map_open"] is True
            assert calls[-1]["close_on_finish"] is True

            # 验证 reprobe_player_on_map 派发非图像校准器并直接生成带 XYZ 的 PlayerMapAnchor
            anc = reprobe_player_on_map(rt, mock.Mock(), np.eye(3, dtype=np.float64), calibration_mode="custom_test_algo")
            assert anc is not None
            assert (anc.x, anc.y) == (320.0, 160.0)
            assert anc.world_xyz == (12.3, -4.5, 0.8)
            assert anc.calibration_mode == "custom_test_algo"
    finally:
        unregister_position_calibrator("custom_test_algo")
        assert get_position_calibrator("custom_test_algo") is None


# ---------------------------------------------------------------------------
# 5. effective_foot_pos、PoseEstimator2D XYZ、minimap_bridge 与 live_control / MCP
# ---------------------------------------------------------------------------


def test_foot_pos_pose_estimator_minimap_bridge_and_mcp_tools() -> None:
    orange = MapOrangeArrowInfo(
        bbox=(620, 340, 24, 24), centroid=(632.0, 352.0), tip=(644.0, 352.0),
        facing_vec=(1.0, 0.0), facing_angle_deg=0.0, compass_heading_deg=90.0,
        area=180, base_len=14.0, height_len=18.0, solidity=0.92,
        mean_h=12.0, mean_s=200.0, mean_v=230.0, mean_lab_a=165.0,
        edge_sharpness=32.0, is_blurred=False, confidence=0.95,
    )
    det_with_foot = MapPlayerDetection(
        state=MapPlayerLocateState.IN_VIEW, player_pos=(620.0, 352.0),
        orange_arrow=orange, foot_pos=(627.6, 352.0),
    )
    det_fallback = MapPlayerDetection(state=MapPlayerLocateState.IN_VIEW, player_pos=(620.0, 352.0))
    assert det_with_foot.effective_foot_pos == (627.6, 352.0)
    assert det_fallback.effective_foot_pos == (620.0, 352.0)

    # PoseEstimator2D 持续刷新 XYZ 并经 minimap_bridge 透出
    wg = WorldGrid(width=20, height=20)
    h_arr = np.full((20, 20), 1.40, dtype=np.float32)
    mapper = IslandCoordinateMapper(
        world_grid=wg, cell_px=32.0,
        elevation_provider=IslandElevationProvider(terrain_height=h_arr),
        island_id="isle_1", planet_name="一号岛",
    )
    est = PoseEstimator2D(x=160.0, y=160.0, yaw_deg=90.0, yaw_known=True, coord_mapper=mapper)
    snap0 = est.snapshot()
    assert snap0.z == pytest.approx(1.40, abs=1e-3)
    assert snap0.world_xyz is not None
    assert snap0.grid_cell == (5, 5)
    assert snap0.to_dict()["z"] == pytest.approx(1.40, abs=1e-3)

    est.predict_motion(0.5, move_forward=1.0)
    snap1 = est.snapshot()
    assert snap1.world_xyz is not None and snap1.world_xyz[0] > snap0.world_xyz[0]

    snap2 = est.apply_map_anchor(320.0, 192.0, 180.0, allow_online_cal=False, calibration_mode="axis_intersection")
    assert snap2.grid_cell == (10, 6)
    assert snap2.calibration_mode == "axis_intersection"

    ser = _serialize_pose(snap2)
    assert ser is not None
    assert ser["z"] == pytest.approx(1.40, abs=1e-3)
    assert ser["z_source"] == "navmesh"
    assert ser["world_xyz"] == [pytest.approx(snap2.world_xyz[0], abs=1e-3), pytest.approx(snap2.world_xyz[1], abs=1e-3), pytest.approx(1.40, abs=1e-3)]
    assert ser["grid_cell"] == [10, 6]
    assert ser["calibration_mode"] == "axis_intersection"

    # 旧格式无 XYZ 时 _serialize_pose 不污染旧字段
    legacy_pose = MapPose(x=10.0, y=20.0, mode="pano")
    legacy_ser = _serialize_pose(legacy_pose)
    assert legacy_ser is not None and "world_xyz" not in legacy_ser and "z" not in legacy_ser

    # PositioningService 与 IslandCoordinateMapper 外放接口（默认实时开图并支持多坐标系互转）
    with tempfile.TemporaryDirectory() as tmp:
        svc = PositioningService(root=Path(tmp))
        conv = IslandCoordinateMapper().cell_to_position3d(10.5, 20.5)
        assert conv.grid_cell == (10, 20)
        back = IslandCoordinateMapper().world_to_position3d(conv.x, conv.y)
        assert back.cell_xy == pytest.approx((10.5, 20.5), abs=1e-2)

        dummy_pos = PlayerPosition3D(
            x=6.0, y=3.0, z=0.8, z_source="navmesh", elevation_tier=2,
            yaw_deg=45.0, yaw_known=True, calibration_mode="axis_intersection",
            grid_cell=(106, 75), world_grid_xy=(426, 202),
        )
        with mock.patch("obsyc.agent.navigation.positioning.query_player_position", return_value=dummy_pos) as qmock:
            got = svc.query_position(mock.Mock(), mode="axis_intersection")
            assert got is not None
            assert got.xyz == (6.0, 3.0, 0.8)
            assert got.calibration_mode == "axis_intersection"
            assert qmock.call_args.kwargs["ensure_map_open"] is True
            assert qmock.call_args.kwargs["close_on_finish"] is True


def test_drag_content_normalizes_1080p_and_settings_nested_global_option() -> None:
    from obsyc.agent.navigation.axis_intersection_calibrator import _drag_content

    calls: list[tuple[int, int, int, int]] = []

    class _Fake1080Runtime:
        def swipe(self, x1: int, y1: int, x2: int, y2: int, **_kw: Any) -> bool:
            calls.append((x1, y1, x2, y2))
            return True

    assert _drag_content(_Fake1080Runtime(), 1920, 1080, 150.0, -90.0) is True
    assert len(calls) == 1
    x1, y1, x2, y2 = calls[0]
    # 1920×1080 (1.5×) 位移 (+150, -90) 归一化至 1280×720 应精确对应 (+100, -60) 且落于 720p 安全中心区。
    assert 0 <= x1 <= 1280 and 0 <= x2 <= 1280
    assert 0 <= y1 <= 720 and 0 <= y2 <= 720
    assert abs((x2 - x1) - 100) <= 2
    assert abs((y2 - y1) - (-60)) <= 2

    with tempfile.TemporaryDirectory() as tmp:
        fake_root = Path(tmp)
        cfg_path = fake_root / "config" / "mxu-Obsyc.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            json.dumps({
                "settings": {
                    "globalOptionValues": {
                        POSITION_CALIBRATION_OPTION: {"caseName": "AxisIntersection"}
                    }
                }
            }),
            encoding="utf-8",
        )
        assert resolve_position_calibration_mode(root=fake_root) == "axis_intersection"


def test_axis_intersection_returns_none_when_edge_not_reached() -> None:
    chunks_x, chunks_y, chunk_px = 8, 6, 256
    cell_px = chunk_px / 16.0
    world_img = _build_synthetic_world(chunks_x, chunks_y, chunk_px)
    wg = WorldGrid(width=chunks_x * 16, height=chunks_y * 16)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=cell_px, island_id="synth_isle", planet_name="测试岛")

    # 1) 垂直轴步数上限不足无法触边：应直接返回 None（并跳过水平轴滑动），不再返回低置信度假坐标。
    rt_v = _VirtualMapRuntime(
        world_img,
        player_world_px=(64.0 * cell_px, 48.0 * cell_px),
        cam_center_px=(64.0 * cell_px, 48.0 * cell_px),
        map_open=True,
    )
    cal_short = AxisIntersectionCalibrator(settle_s=0.0, max_edge_steps=1)
    assert cal_short.calibrate(rt_v, coord_mapper=mapper, edge_pair="top_left", ensure_map_open=False, close_on_finish=False) is None

    # 2) 垂直轴触边但水平轴未触边：同样必须返回 None 交由上层回退。
    from obsyc.agent.navigation.axis_intersection_calibrator import AxisSlideResult, ChunkFrameMeasurement
    rt_h = _VirtualMapRuntime(
        world_img,
        player_world_px=(64.0 * cell_px, 48.0 * cell_px),
        cam_center_px=(64.0 * cell_px, 48.0 * cell_px),
        map_open=True,
    )
    dummy_frame = rt_h.capture()
    empty_m = ChunkFrameMeasurement(None, None, (), ())
    v_ok = AxisSlideResult(
        direction="north", steps=3, reached_edge=True, sum_dx=10.0, sum_dy=200.0,
        last_frame=dummy_frame, chunk_dx_samples=(256.0,), chunk_dy_samples=(256.0,), last_measurement=empty_m,
    )
    h_fail = AxisSlideResult(
        direction="west", steps=5, reached_edge=False, sum_dx=120.0, sum_dy=5.0,
        last_frame=dummy_frame, chunk_dx_samples=(256.0,), chunk_dy_samples=(256.0,), last_measurement=empty_m,
    )
    cal_h = AxisIntersectionCalibrator(settle_s=0.0, max_edge_steps=5)
    with mock.patch(
        "obsyc.agent.navigation.axis_intersection_calibrator.slide_to_map_edge",
        side_effect=[v_ok, h_fail],
    ):
        assert cal_h.calibrate(rt_h, coord_mapper=mapper, edge_pair="top_left", ensure_map_open=False, close_on_finish=False) is None


def test_reprobe_and_calibrators_propagate_task_stopped() -> None:
    from types import SimpleNamespace
    from obsyc.agent.navigation.map_panorama import IslandPanoramaCache
    from obsyc.agent.navigation.pose_fusion import reprobe_player_on_map
    from obsyc.agent.navigation.positioning import ImageRecognitionCalibrator
    from obsyc.agent.task_control import TaskStopped

    class _StopCalibrator:
        mode = "stop_probe_test"

        def calibrate(self, runtime: Any, **_kw: Any) -> Any:
            raise TaskStopped("用户已停止任务")

    register_position_calibrator(_StopCalibrator(), mode="stop_probe_test")
    try:
        rt = SimpleNamespace(stopped=False, log=lambda *_a, **_kw: None)
        pc = IslandPanoramaCache()
        with pytest.raises(TaskStopped):
            reprobe_player_on_map(
                rt, pc, np.eye(3, dtype=np.float64),
                calibration_mode="stop_probe_test",
            )
    finally:
        unregister_position_calibrator("stop_probe_test")

    # 校验校准器 finally 中的 close_map_safe 若抛出 TaskStopped 也不会被吞掉。
    rt_close = SimpleNamespace(stopped=False, log=lambda *_a, **_kw: None)
    with mock.patch("obsyc.agent.navigation.positioning.locate_player_on_map_closed_loop") as loc_m, \
         mock.patch("obsyc.agent.navigation.positioning.close_map_safe", side_effect=TaskStopped("stop_on_close")):
        loc_m.return_value = SimpleNamespace(
            succeeded=False,
            final_state=SimpleNamespace(value="not_found"),
            pan_steps=0,
            zoomed_to_max=False,
            reached_boundary=False,
            elapsed_seconds=0.1,
            message="miss",
            frame=None,
            detection=None,
        )
        with pytest.raises(TaskStopped):
            ImageRecognitionCalibrator().calibrate(rt_close, close_on_finish=True)


def test_dump_debug_tiles_masks_uid(tmp_path: Path) -> None:
    from obsyc.agent.action.island_map import _dump_debug_tiles

    full_frame = np.full((720, 1280, 3), (200, 210, 220), dtype=np.uint8)
    out_dir = _dump_debug_tiles(tmp_path / "debug_tiles", [full_frame])
    assert out_dir
    saved = cv2.imread(str(Path(out_dir) / "tile_00.png"), cv2.IMREAD_COLOR)
    assert saved is not None and saved.shape == (720, 1280, 3)
    # 右下角和手机标题里的 UID 必须被 diagnostic_image(..., full_frame=True) 彻底遮黑。
    assert int(saved[700:720, 1140:1280].max()) == 0
    assert int(saved[148:196, 96:280].max()) == 0
    assert int(saved[300:320, 600:620].min()) >= 190


def test_green_grid_phase_to_continuous_unwraps_1row_offset_and_parallax() -> None:
    """验证 16×16 绿线相位解缠：精确补偿 1.0 行偏置与 0.883 格/层高程视差，且耐受 ±3.5 m 先验扰动。"""
    wg = WorldGrid(gx_min=320, gz_min=128, width=208, height=192, meters_per_cell=0.6)
    for wx, wz, elev_m in (
        (-12.34, 8.76, 0.0),
        (19.42, -15.18, 0.6),
        (5.55, 22.10, 1.2),
    ):
        u_true, v_true = wg.continuous_world_position(wx, wz)
        elev_layers = elev_m / wg.meters_per_cell
        col_phase = u_true % 16.0
        row_phase = (v_true - 1.0 - 0.883 * elev_layers) % 16.0
        for du, dv in ((0.0, 0.0), (5.5, -5.2), (-5.8, 4.9)):
            u_out, v_out = wg.green_grid_phase_to_continuous(
                col_phase,
                row_phase,
                prior_u=u_true + du,
                prior_v=v_true + dv,
                elevation_m=elev_m,
            )
            assert math.isclose(u_out, u_true, abs_tol=1e-6)
            assert math.isclose(v_out, v_true, abs_tol=1e-6)
            rx, rz = wg.continuous_cell_to_world(u_out, v_out)
            assert math.hypot(rx - wx, rz - wz) < 1e-6


def test_motion_calibration_accepts_32px_walk_and_sprint_speeds() -> None:
    """32 px/cell 精矫正底图实测步行 ~156 px/s 与冲刺 ~221 px/s 不得被旧 140 px/s 上限拒收。"""
    from obsyc.agent.navigation.motion_calibration import (
        V_SPRINT_MAX_PX_S,
        V_WALK_MAX_PX_S,
        solve_axis_speeds,
    )

    assert V_WALK_MAX_PX_S >= 260.0
    assert V_SPRINT_MAX_PX_S >= 380.0
    solved = solve_axis_speeds((156.0 * 1.5, 0.0, 1.5), (0.0, 156.0 * 1.5, 1.5))
    assert solved is not None
    assert math.isclose(solved[0], 156.0, rel_tol=1e-3)
    assert math.isclose(solved[1], 156.0, rel_tol=1e-3)
