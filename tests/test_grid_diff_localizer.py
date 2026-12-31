"""离线单元测试：二阶段定位、缩放滑块、象限剪枝、三级配准（含 16×16 网格差）与高台视差。"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pytest

from obsyc.agent.navigation.action_guard import ReversibleActionGuard
from obsyc.agent.navigation.coordinates import IslandCoordinateMapper, IslandElevationProvider
from obsyc.agent.navigation.game_cache import WorldGrid
from obsyc.agent.navigation.grid_diff_localizer import (
    AtlasMeta,
    AtlasRegistration,
    ELEVATION_PARALLAX_CELLS_PER_LAYER,
    GridDiffCalibrator,
    GridPoint,
    LocalizationError,
    MapSearchBounds,
    MapZoomEndpoint,
    MapZoomReader,
    MaxZoomProjection,
    apply_elevation_parallax,
    elevation_tier_to_parallax_layer,
    remove_elevation_parallax,
    resolve_with_elevation_parallax,
)
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.models import PlayerPositionCalibrator
from obsyc.agent.navigation.positioning import (
    PositionCalibrationMode,
    get_position_calibrator,
    list_position_calibrators,
    query_player_position,
    resolve_position_calibration_mode,
)
from obsyc.agent.navigation.terrain_cost import TERRAIN_CLIFF_1, TERRAIN_FLAT, TERRAIN_WATER_DEEP
from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid
from obsyc.agent.task_control import TaskStopped


# ---------------------------------------------------------------------------
# 合成底图与视角渲染工具
# ---------------------------------------------------------------------------


def _make_rich_atlas(
    w_cells: int = 128, h_cells: int = 96, ppc: int = 16, seed: int = 202604
) -> np.ndarray:
    """构造无全局重复的高纹理彩色合成岛屿底图。"""
    rng = np.random.default_rng(seed)
    aw, ah = w_cells * ppc, h_cells * ppc
    atlas = np.full((ah, aw, 3), (62, 114, 78), dtype=np.uint8)
    for _ in range(1800):
        cx = int(rng.integers(12, aw - 12))
        cy = int(rng.integers(12, ah - 12))
        rad = int(rng.integers(6, 26))
        col = (
            int(rng.integers(25, 220)),
            int(rng.integers(35, 225)),
            int(rng.integers(25, 220)),
        )
        shape = int(rng.integers(0, 3))
        if shape == 0:
            cv2.circle(atlas, (cx, cy), rad, col, -1)
            cv2.circle(atlas, (cx, cy), max(2, rad // 2), (24, 34, 42), 2)
        elif shape == 1:
            cv2.rectangle(atlas, (cx - rad, cy - rad // 2), (cx + rad, cy + rad // 2), col, -1)
            cv2.rectangle(atlas, (cx - rad, cy - rad // 2), (cx + rad, cy + rad // 2), (235, 225, 195), 2)
        else:
            pts = np.array(
                [[cx, cy - rad], [cx + rad, cy + rad // 2], [cx - rad, cy + rad // 3]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(atlas, pts, col)
    # 叠加中低频色彩变化避免局部平滑区
    noise = rng.integers(-14, 15, size=(ah // 4, aw // 4, 3), dtype=np.int16)
    noise_up = cv2.resize(noise.astype(np.float32), (aw, ah), interpolation=cv2.INTER_LINEAR)
    return np.clip(atlas.astype(np.float32) + noise_up, 0, 255).astype(np.uint8)


def _render_max_zoom_frame(
    atlas: np.ndarray,
    atlas_meta: AtlasMeta,
    proj: MaxZoomProjection,
    true_cell: GridPoint,
    anchor_uv: tuple[float, float],
    *,
    draw_grid: bool = False,
    nameplate_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """按单尺度投影从底图精确采样合成最大缩放视口帧，可选叠加 16×16 绿色 chunk 网格线与名牌遮挡。"""
    fw, fh = proj.viewport_width, proj.viewport_height
    ppc = atlas_meta.pixels_per_cell
    ax_anchor = (true_cell.col - atlas_meta.grid_at_pixel_zero.col) * ppc
    ay_anchor = (true_cell.row - atlas_meta.grid_at_pixel_zero.row) * ppc

    span_w = proj.atlas_pixels_per_screen_width
    span_h = proj.atlas_pixels_per_screen_height * proj.scale_y_ratio

    xs = (np.arange(fw, dtype=np.float32) / float(fw) - anchor_uv[0]) * span_w + ax_anchor
    ys = (np.arange(fh, dtype=np.float32) / float(fh) - anchor_uv[1]) * span_h + ay_anchor
    map_x = np.broadcast_to(xs[None, :], (fh, fw)).copy()
    map_y = np.broadcast_to(ys[:, None], (fh, fw)).copy()
    frame = cv2.remap(atlas, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if nameplate_box is not None:
        x0 = int(round(nameplate_box[0] * fw))
        y0 = int(round(nameplate_box[1] * fh))
        x1 = int(round(nameplate_box[2] * fw))
        y1 = int(round(nameplate_box[3] * fh))
        cv2.rectangle(frame, (x0, y0), (x1, y1), (248, 245, 232), -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (42, 32, 26), 4)

    if draw_grid:
        # 按真实 16×16 区块边界绘制 3px 绿色加载网格线，确保帧差精确锁定 (col % 16, row % 16)
        col_min = int(math.floor((xs[0] / ppc + atlas_meta.grid_at_pixel_zero.col) / 16.0))
        col_max = int(math.ceil((xs[-1] / ppc + atlas_meta.grid_at_pixel_zero.col) / 16.0))
        row_min = int(math.floor((ys[0] / ppc + atlas_meta.grid_at_pixel_zero.row) / 16.0))
        row_max = int(math.ceil((ys[-1] / ppc + atlas_meta.grid_at_pixel_zero.row) / 16.0))

        for k in range(col_min, col_max + 1):
            c_atlas = (k * 16.0 - atlas_meta.grid_at_pixel_zero.col) * ppc
            ux = (c_atlas - ax_anchor) / span_w + anchor_uv[0]
            px = int(round(ux * fw))
            if 0 <= px < fw:
                cv2.line(frame, (px, 0), (px, fh - 1), (40, 235, 60), 3)
        for m in range(row_min, row_max + 1):
            r_atlas = (m * 16.0 - atlas_meta.grid_at_pixel_zero.row) * ppc
            uy = (r_atlas - ay_anchor) / span_h + anchor_uv[1]
            py = int(round(uy * fh))
            if 0 <= py < fh:
                cv2.line(frame, (0, py), (fw - 1, py), (40, 235, 60), 3)

    return frame


def _make_zoom_slider_frame(
    fw: int, fh: int, norm_y: float | None, *, bgr: tuple[int, int, int] = (35, 210, 245), bottom_bar: bool = True
) -> np.ndarray:
    """合成带左侧黄色平顶滑块与底部浅色栏的 M 地图测试帧。"""
    frame = np.full((fh, fw, 3), (42, 46, 52), dtype=np.uint8)
    if norm_y is not None:
        # 滑块宽约 0.018*fw，位于 ROI (0.020..0.055) 内部不触边
        x0 = int(round(fw * 0.027))
        x1 = int(round(fw * 0.047))
        y0 = int(round(fh * norm_y))
        y1 = min(fh - 1, y0 + max(8, int(round(fh * 0.020))))
        frame[y0:y1, x0:x1] = bgr
    if bottom_bar:
        bx0, by0 = int(round(fw * 0.08)), int(round(fh * 0.72))
        bx1, by1 = int(round(fw * 0.25)), int(round(fh * 0.75))
        frame[by0:by1, bx0:bx1] = (225, 228, 232)
    return frame


# ---------------------------------------------------------------------------
# 1. MapZoomReader
# ---------------------------------------------------------------------------


def test_map_zoom_reader_endpoints_and_two_frame_confirmation() -> None:
    reader = MapZoomReader()
    f_max = _make_zoom_slider_frame(1280, 720, MapZoomReader.TRACK_TOP_NORM_Y)
    f_mid = _make_zoom_slider_frame(
        2560, 1440, 0.5 * (MapZoomReader.TRACK_TOP_NORM_Y + MapZoomReader.TRACK_BOTTOM_NORM_Y)
    )
    f_min = _make_zoom_slider_frame(1280, 720, MapZoomReader.TRACK_BOTTOM_NORM_Y)
    f_night_min = _make_zoom_slider_frame(1280, 720, MapZoomReader.TRACK_BOTTOM_NORM_Y, bgr=(18, 102, 118))
    f_none = _make_zoom_slider_frame(1280, 720, None)

    r_max = reader.read(f_max)
    r_mid = reader.read(f_mid)
    r_min = reader.read(f_min)
    r_night = reader.read(f_night_min)
    r_none = reader.read(f_none)

    assert r_max.fraction is not None and r_max.fraction >= 0.95
    assert r_max.endpoint == MapZoomEndpoint.MAX and r_max.bottom_bar_detected is True
    assert r_mid.fraction is not None and abs(r_mid.fraction - 0.50) <= 0.03
    assert r_mid.endpoint == MapZoomEndpoint.MID
    assert r_min.fraction is not None and r_min.fraction <= 0.05
    assert r_min.endpoint == MapZoomEndpoint.MIN
    assert r_night.fraction is not None and r_night.endpoint == MapZoomEndpoint.MIN
    assert r_none.fraction is None and r_none.endpoint == MapZoomEndpoint.UNKNOWN

    # 连续 2 帧确认逻辑
    assert MapZoomReader.is_two_frame_min_confirmed(r_min.fraction, r_night.fraction)
    assert not MapZoomReader.is_two_frame_min_confirmed(r_min.fraction, r_mid.fraction)
    assert not MapZoomReader.is_two_frame_min_confirmed(None, r_min.fraction)
    assert MapZoomReader.is_two_frame_max_confirmed(r_max.fraction, 0.96)
    assert not MapZoomReader.is_two_frame_max_confirmed(0.94, 0.99)


# ---------------------------------------------------------------------------
# 2. AtlasRegistration 三级单尺度配准 + 昼夜抗性 + 16×16 网格差 + 海洋惩罚与先验偏好
# ---------------------------------------------------------------------------


def test_atlas_registration_three_stages_day_night_and_grid_diff() -> None:
    atlas = _make_rich_atlas(128, 96, ppc=16, seed=7771)
    atlas_meta = AtlasMeta(pixels_per_cell=16.0, width_cells=128.0, height_cells=96.0)
    reg = AtlasRegistration(atlas_downsample=0.25)

    fw, fh = 1280, 720
    proj = AtlasRegistration.build_aspect_normalized_default_projection(fw, fh, atlas_meta)
    true_cell = GridPoint(col=54.35, row=41.70)
    anchor_uv = (0.50, 0.43)
    plate_box = (0.45, 0.37, 0.55, 0.44)

    # 拒绝错配视口分辨率（严禁多尺度盲搜）
    with pytest.raises(LocalizationError) as bad_vp:
        reg.register(np.zeros((1080, 1920, 3), np.uint8), atlas, atlas_meta, proj, anchor_uv)
    assert bad_vp.value.reason == "projection_missing"

    # Stage 1: 带名牌均值遮蔽的纯 RGB 单尺度配准
    plain_day = _render_max_zoom_frame(atlas, atlas_meta, proj, true_cell, anchor_uv, nameplate_box=plate_box)
    res1 = reg.register(plain_day, atlas, atlas_meta, proj, anchor_uv, nameplate_box=plate_box)
    assert res1.stage == "rgb"
    assert math.hypot(res1.point.col - true_cell.col, res1.point.row - true_cell.row) <= 0.8

    # Stage 2: 模拟剧烈昼夜偏色 + 局部重装块（保持正常灰度纹理方差 >= 8，但压低纯 RGB NCC 至 Stage 1 阈值以下）
    # -> 触发 0.55*RGB + 0.45*SobelGradMag 抗光照配准
    night = plain_day.astype(np.float32)
    # 通道轮换 + 夜晚冷蓝偏移 + 非线性对比度，使纯 RGB 颜色相关性骤降而地形边缘轮廓仍强一致
    night_b = np.clip(night[:, :, 2] * 0.70 + 65.0, 0, 255)
    night_g = np.clip(night[:, :, 0] * 0.72 + 20.0, 0, 255)
    night_r = np.clip(night[:, :, 1] * 0.65 + 15.0, 0, 255)
    night_u8 = np.stack([night_b, night_g, night_r], axis=2).astype(np.uint8)
    # 局部重装色块进一步压低纯 RGB 分数
    cv2.rectangle(night_u8, (310, 140), (470, 270), (145, 80, 185), -1)
    bounds = MapSearchBounds(min_col=20.0, max_col=90.0, min_row=15.0, max_row=75.0, quadrant_label="NW")
    res2 = reg.register(
        night_u8,
        atlas,
        atlas_meta,
        proj,
        anchor_uv,
        nameplate_box=plate_box,
        search_bounds=bounds,
        min_score=0.92,
    )
    assert res2.stage == "rgb_grad_fused"
    assert math.hypot(res2.point.col - true_cell.col, res2.point.row - true_cell.row) <= 1.2

    # Stage 3: 16×16 加载网格开关帧差分锁死精确子 chunk 偏移 (col % 16, row % 16)
    grid_frame = _render_max_zoom_frame(
        atlas, atlas_meta, proj, true_cell, anchor_uv, draw_grid=True, nameplate_box=plate_box
    )
    cal_proj = AtlasRegistration.try_calibrate_projection_from_grid_diff(
        plain_day, grid_frame, atlas_meta, reference_projection=proj
    )
    assert cal_proj is not None
    assert cal_proj.projection_id == "grid-diff-calibrated"
    assert abs(cal_proj.atlas_pixels_per_screen_width / proj.atlas_pixels_per_screen_width - 1.0) <= 0.05

    res3 = reg.try_resolve_from_grid_diff(
        plain_day,
        grid_frame,
        atlas,
        atlas_meta,
        cal_proj,
        anchor_uv,
        nameplate_box=plate_box,
        prior_cell=GridPoint(true_cell.col + 1.5, true_cell.row - 1.2),
        max_prior_radius_cells=14.0,
        search_bounds=bounds,
        world_size_cells=(128.0, 96.0),
    )
    assert res3 is not None and res3.used_perspective_grid is True and res3.stage == "grid_diff"
    # 验证亚块偏移 (col % 16, row % 16) 与绝对坐标精度
    assert abs((res3.point.col % 16.0) - (true_cell.col % 16.0)) <= 0.35
    assert abs((res3.point.row % 16.0) - (true_cell.row % 16.0)) <= 0.35
    assert math.hypot(res3.point.col - true_cell.col, res3.point.row - true_cell.row) <= 0.40


def test_grid_diff_ocean_penalty_and_symmetric_prior_preference() -> None:
    """验证两个相距 32 格的完全对称区块：海洋格惩罚 `-0.18` 与先验距离偏好 `-0.08 * distRatio^2` 精准破局。"""
    ppc = 16
    atlas = _make_rich_atlas(128, 96, ppc=ppc, seed=8822)
    # 将 chunk (2, 2) 周围 48×48 格区域原样复制到 chunk (4, 2)（整整偏移 +32 格），制造对称双胞胎区块
    src_x0, src_y0 = 16 * ppc, 16 * ppc
    dst_x0, dst_y0 = 48 * ppc, 16 * ppc
    span_px = 48 * ppc
    patch = atlas[src_y0 : src_y0 + span_px, src_x0 : src_x0 + span_px].copy()
    # 略微避开重叠：直接把 (16..48, 16..64) 复制到 (64..96, 16..64)，整偏移 +48 格（3 个 chunk）
    src_w, src_h = 44 * ppc, 48 * ppc
    patch = atlas[16 * ppc : 16 * ppc + src_h, 16 * ppc : 16 * ppc + src_w].copy()
    atlas[16 * ppc : 16 * ppc + src_h, 64 * ppc : 64 * ppc + src_w] = patch

    atlas_meta = AtlasMeta(pixels_per_cell=float(ppc), width_cells=128.0, height_cells=96.0)
    reg = AtlasRegistration(atlas_downsample=0.25)
    proj = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, atlas_meta)

    twin_left = GridPoint(col=37.4, row=39.6)
    twin_right = GridPoint(col=85.4, row=39.6)  # 与 twin_left 相距恰好 +48 格（3*16）且外观完全一致
    anchor_uv = (0.50, 0.43)

    plain = _render_max_zoom_frame(atlas, atlas_meta, proj, twin_right, anchor_uv)
    grid = _render_max_zoom_frame(atlas, atlas_meta, proj, twin_right, anchor_uv, draw_grid=True)

    # 1) 海洋格惩罚 -0.18：把左双胞胎标记为不可站立海洋格，右双胞胎可站立 -> 必选右双胞胎
    res_ocean = reg.try_resolve_from_grid_diff(
        plain,
        grid,
        atlas,
        atlas_meta,
        proj,
        anchor_uv,
        world_size_cells=(128.0, 96.0),
        is_plausible_cell=lambda c, _r: c >= 60,
    )
    assert res_ocean is not None
    assert math.hypot(res_ocean.point.col - twin_right.col, res_ocean.point.row - twin_right.row) <= 0.6

    # 2) 对称先验窗口内 -0.08 * distRatio^2：整幅底图按 16 格周期水平平铺，确保相距 16 格的两个候选
    # 在完整模板视窗内 RGB 与 Sobel 得分完全相同，仅靠先验距离偏好破局
    tile16 = atlas[:, 16 * ppc : 32 * ppc].copy()
    for rep in range(8):
        atlas[:, rep * 16 * ppc : (rep + 1) * 16 * ppc] = tile16
    p_a = GridPoint(col=43.25, row=40.5)
    p_b = GridPoint(col=59.25, row=40.5)
    plain_rep = _render_max_zoom_frame(atlas, atlas_meta, proj, p_a, anchor_uv)
    grid_rep = _render_max_zoom_frame(atlas, atlas_meta, proj, p_a, anchor_uv, draw_grid=True)

    res_prior_a = reg.try_resolve_from_grid_diff(
        plain_rep,
        grid_rep,
        atlas,
        atlas_meta,
        proj,
        anchor_uv,
        prior_cell=GridPoint(44.0, 40.5),
        max_prior_radius_cells=20.0,
        world_size_cells=(128.0, 96.0),
    )
    assert res_prior_a is not None
    assert math.hypot(res_prior_a.point.col - p_a.col, res_prior_a.point.row - p_a.row) <= 0.6

    res_prior_b = reg.try_resolve_from_grid_diff(
        plain_rep,
        grid_rep,
        atlas,
        atlas_meta,
        proj,
        anchor_uv,
        prior_cell=GridPoint(58.5, 40.5),
        max_prior_radius_cells=20.0,
        world_size_cells=(128.0, 96.0),
    )
    assert res_prior_b is not None
    assert math.hypot(res_prior_b.point.col - p_b.col, res_prior_b.point.row - p_b.row) <= 0.6


# ---------------------------------------------------------------------------
# 4. 27° 高台视差补偿（0.765 格/层）
# ---------------------------------------------------------------------------


def test_elevation_parallax_compensation_and_cliff_rim_lift() -> None:
    assert ELEVATION_PARALLAX_CELLS_PER_LAYER == pytest.approx(0.765, abs=1e-9)

    p_ground = GridPoint(col=60.0, row=50.0)
    p_atlas = apply_elevation_parallax(p_ground.col, p_ground.row, 2)
    assert p_atlas.col == 60.0
    assert p_atlas.row == pytest.approx(50.0 - 1.53, abs=1e-6)

    p_back = remove_elevation_parallax(p_atlas.col, p_atlas.row, 2)
    assert p_back.col == pytest.approx(p_ground.col, abs=1e-6)
    assert p_back.row == pytest.approx(p_ground.row, abs=1e-6)

    # Layer 0 不偏移
    assert apply_elevation_parallax(10.0, 20.0, 0) == GridPoint(10.0, 20.0)
    assert remove_elevation_parallax(10.0, 20.0, 0) == GridPoint(10.0, 20.0)

    # 透视网格直算点不再重复补偿；北崖缘格向南抬升至 2 层高台
    def layer_at(_c: int, r: int) -> int:
        return 2 if r >= 50 else 0

    pt_grid, ly_grid = resolve_with_elevation_parallax(
        GridPoint(60.0, 52.0), layer_at=layer_at, used_perspective_grid=True
    )
    assert pt_grid == GridPoint(60.0, 52.0) and ly_grid == 2

    pt_lifted, ly_lifted = resolve_with_elevation_parallax(
        GridPoint(60.0, 49.0),
        layer_at=layer_at,
        used_perspective_grid=False,
        is_cliff_at=lambda _c, r: r == 49,
    )
    assert ly_lifted == 2
    assert pt_lifted.row == pytest.approx(49.0 + 2 * 0.765, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. positioning.py grid_diff 模式注册与端到端离线查询
# ---------------------------------------------------------------------------


def test_positioning_grid_diff_mode_registration_and_query() -> None:
    assert PositionCalibrationMode.GRID_DIFF.value == "grid_diff"
    assert "grid_diff" in list_position_calibrators()
    assert "image_recognition" in list_position_calibrators()
    assert "axis_intersection" in list_position_calibrators()

    cal = get_position_calibrator("grid_diff")
    assert isinstance(cal, GridDiffCalibrator)
    assert isinstance(cal, PlayerPositionCalibrator)

    # 别名解析与既有默认行为保持不变
    assert resolve_position_calibration_mode(explicit_mode="grid_diff") == "grid_diff"
    assert resolve_position_calibration_mode(explicit_mode="two_stage_grid") == "grid_diff"
    assert resolve_position_calibration_mode(explicit_mode="atlas_grid_diff") == "grid_diff"
    assert resolve_position_calibration_mode(explicit_mode="GridDiff") == "grid_diff"
    assert resolve_position_calibration_mode(explicit_mode="image_recognition") == "image_recognition"
    assert resolve_position_calibration_mode(explicit_mode="axis_intersection") == "axis_intersection"

    # 端到端离线校准（注入 plain_frame + grid_frame，不触碰真实窗口）
    ppc = 16
    wg = WorldGrid(gx_min=320, gz_min=128, width=128, height=96, meters_per_cell=0.6)
    atlas = _make_rich_atlas(wg.width, wg.height, ppc=ppc, seed=5151)
    atlas_meta = AtlasMeta(pixels_per_cell=float(ppc), width_cells=float(wg.width), height_cells=float(wg.height))
    proj = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, atlas_meta)
    true_cell = GridPoint(col=61.3, row=44.8)
    anchor_uv = (0.50, 0.43)
    plain = _render_max_zoom_frame(atlas, atlas_meta, proj, true_cell, anchor_uv)
    grid = _render_max_zoom_frame(atlas, atlas_meta, proj, true_cell, anchor_uv, draw_grid=True)

    with tempfile.TemporaryDirectory() as tmp:
        cache_root = Path(tmp) / "islands"
        store = IslandCacheStore(cache_root)
        cid = "isle_grid_diff"
        store.save_pano(cid, atlas)
        store.save_meta(
            cid,
            {
                "island_id": cid,
                "planet_name": "测试星",
                "flat_rectified": True,
                "grid_resolution_px": ppc,
                "world_grid": {
                    "gx_min": wg.gx_min,
                    "gz_min": wg.gz_min,
                    "width": wg.width,
                    "height": wg.height,
                    "meters_per_cell": wg.meters_per_cell,
                },
            },
        )
        tc = np.full((wg.height, wg.width), TERRAIN_FLAT, dtype=np.uint8)
        tc[:8, :] = TERRAIN_WATER_DEEP
        wgrid = WeightedTraversableGrid(
            cost=np.ones((wg.height, wg.width), dtype=np.float32),
            jump_mask=np.zeros((wg.height, wg.width), dtype=np.uint8),
            terrain_code=tc,
            resolution_px=ppc,
        )
        store.save_grid(cid, wgrid)

        mapper = IslandCoordinateMapper(
            world_grid=wg,
            cell_px=float(ppc),
            elevation_provider=IslandElevationProvider(terrain_code=tc),
            island_id=cid,
            planet_name="测试星",
        )
        pos = query_player_position(
            runtime=object(),
            cache_root=cache_root,
            island_id=cid,
            mode="atlas_grid_diff",
            ensure_map_open=False,
            close_on_finish=False,
            coord_mapper=mapper,
            plain_frame=plain,
            grid_frame=grid,
            anchor_uv=anchor_uv,
            projection=proj,
        )
        assert pos is not None
        assert pos.calibration_mode == "grid_diff"
        assert pos.meta["used_perspective_grid"] is True
        assert pos.cell_xy is not None
        assert math.hypot(pos.cell_xy[0] - true_cell.col, pos.cell_xy[1] - true_cell.row) <= 0.6


# ---------------------------------------------------------------------------
# 7. 盲审回归：紧先验半径网格精修不丢 coarse、真实高程 0-based 视差、开关守卫取消与 min_correlation
# ---------------------------------------------------------------------------


def test_register_with_grid_diff_tight_prior_uses_linear_projector_and_keeps_coarse(monkeypatch) -> None:
    atlas = _make_rich_atlas(128, 96, ppc=16, seed=9191)
    atlas_meta = AtlasMeta(pixels_per_cell=16.0, width_cells=128.0, height_cells=96.0)
    reg = AtlasRegistration(atlas_downsample=0.25)
    proj = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, atlas_meta)
    true_cell = GridPoint(col=58.4, row=43.6)
    anchor_uv = (0.50, 0.43)
    plain = _render_max_zoom_frame(atlas, atlas_meta, proj, true_cell, anchor_uv)
    grid = _render_max_zoom_frame(atlas, atlas_meta, proj, true_cell, anchor_uv, draw_grid=True)

    # 1) 紧先验半径 max_prior_radius_cells=10.0 下，coarse_projector 直接线性映射而不重复调 register
    calls = {"register": 0}
    orig_register = reg.register

    def _counted_register(*args, **kwargs):
        calls["register"] += 1
        return orig_register(*args, **kwargs)

    monkeypatch.setattr(reg, "register", _counted_register)
    res = reg.register_with_grid_diff(
        plain,
        atlas,
        atlas_meta,
        anchor_uv,
        grid_frame_bgr=grid,
        projection=proj,
        prior_cell=GridPoint(true_cell.col + 1.0, true_cell.row - 1.0),
        max_prior_radius_cells=10.0,
    )
    assert calls["register"] == 1
    assert res.used_perspective_grid is True
    assert math.hypot(res.point.col - true_cell.col, res.point.row - true_cell.row) <= 0.40

    # 2) 若 try_fit_grid_diff 抛 LocalizationError，必须安全保留已成功的 coarse 结果而非丢弃或重抛
    monkeypatch.setattr(
        reg,
        "try_fit_grid_diff",
        lambda *_a, **_kw: (_ for _ in ()).throw(LocalizationError("projection_missing", "synthetic fit error")),
    )
    fallback = reg.register_with_grid_diff(
        plain,
        atlas,
        atlas_meta,
        anchor_uv,
        grid_frame_bgr=grid,
        projection=proj,
        prior_cell=GridPoint(true_cell.col + 0.5, true_cell.row + 0.5),
        max_prior_radius_cells=10.0,
    )
    assert fallback.used_perspective_grid is False
    assert math.hypot(fallback.point.col - true_cell.col, fallback.point.row - true_cell.row) <= 0.80


def test_grid_diff_calibrator_real_elevation_provider_zero_parallax_on_flat_and_one_layer_on_plateau() -> None:
    """使用真实 IslandElevationProvider 验证平地(tier=1)视差为 0、一层高台(tier=2)南移 +0.765 格。"""
    assert elevation_tier_to_parallax_layer(None) is None
    assert elevation_tier_to_parallax_layer(0) == 0
    assert elevation_tier_to_parallax_layer(1) == 0
    assert elevation_tier_to_parallax_layer(2) == 1
    assert elevation_tier_to_parallax_layer(3) == 2

    ppc = 16
    wg = WorldGrid(gx_min=320, gz_min=128, width=128, height=96, meters_per_cell=0.6)
    atlas = _make_rich_atlas(wg.width, wg.height, ppc=ppc, seed=6262)
    atlas_meta = AtlasMeta(pixels_per_cell=float(ppc), width_cells=float(wg.width), height_cells=float(wg.height))
    proj = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, atlas_meta)
    anchor_uv = (0.50, 0.43)

    # 构造真实 NavMesh 高程场：左半平地 z=0.0m (tier=1 -> 视差层 0)，右半一层高台 z=0.80m (tier=2 -> 视差层 1)
    heights = np.full((wg.height, wg.width), 0.0, dtype=np.float32)
    heights[:, 64:] = 0.80
    ep_nav = IslandElevationProvider(terrain_height=heights, world_grid_shape=(wg.height, wg.width))
    assert ep_nav.sample_elevation(40.5, 45.5)[2] == 1
    assert ep_nav.sample_elevation(85.5, 45.5)[2] == 2

    # 同时验证基于 terrain_code 的 BFS 推断层高：海岸平地 tier=1 -> 0，跨崖台地 tier=2 -> 1
    tc = np.full((wg.height, wg.width), TERRAIN_FLAT, dtype=np.uint8)
    tc[:4, :] = TERRAIN_WATER_DEEP
    tc[25:70, 72:110] = TERRAIN_CLIFF_1
    tc[28:67, 75:107] = TERRAIN_FLAT
    ep_tc = IslandElevationProvider(terrain_code=tc, world_grid_shape=(wg.height, wg.width))
    assert ep_tc.sample_elevation(40.5, 45.5)[2] == 1
    assert ep_tc.sample_elevation(85.5, 45.5)[2] == 2

    with tempfile.TemporaryDirectory() as tmp:
        cache_root = Path(tmp) / "islands"
        store = IslandCacheStore(cache_root)
        cid = "isle_parallax"
        store.save_pano(cid, atlas)
        store.save_meta(
            cid,
            {
                "island_id": cid,
                "planet_name": "视差测试星",
                "flat_rectified": True,
                "grid_resolution_px": ppc,
                "world_grid": {
                    "gx_min": wg.gx_min,
                    "gz_min": wg.gz_min,
                    "width": wg.width,
                    "height": wg.height,
                    "meters_per_cell": wg.meters_per_cell,
                },
            },
        )
        mapper = IslandCoordinateMapper(
            world_grid=wg, cell_px=float(ppc), elevation_provider=ep_nav, island_id=cid, planet_name="视差测试星"
        )
        cal = GridDiffCalibrator()

        # 1) 平地（不传 grid_frame，走纯 RGB/梯度配准 + 视差还原）：结果 row 不应被误偏 +0.765
        flat_atlas_pt = GridPoint(col=42.0, row=46.0)
        plain_flat = _render_max_zoom_frame(atlas, atlas_meta, proj, flat_atlas_pt, anchor_uv)
        pos_flat = cal.calibrate(
            object(),
            cache_root=cache_root,
            island_id=cid,
            ensure_map_open=False,
            close_on_finish=False,
            coord_mapper=mapper,
            plain_frame=plain_flat,
            grid_frame=None,
            toggle_load_grid=False,
            anchor_uv=anchor_uv,
            projection=proj,
        )
        assert pos_flat is not None and pos_flat.cell_xy is not None
        assert pos_flat.meta["parallax_layer"] == 0
        assert abs(pos_flat.cell_xy[1] - flat_atlas_pt.row) <= 0.35

        # 2) 一层高台（tier=2 -> 视差层 1）：相对全景配准点向南补偿 +0.765 格
        plateau_atlas_pt = GridPoint(col=86.0, row=46.0)
        plain_plateau = _render_max_zoom_frame(atlas, atlas_meta, proj, plateau_atlas_pt, anchor_uv)
        pos_plateau = cal.calibrate(
            object(),
            cache_root=cache_root,
            island_id=cid,
            ensure_map_open=False,
            close_on_finish=False,
            coord_mapper=mapper,
            plain_frame=plain_plateau,
            grid_frame=None,
            toggle_load_grid=False,
            anchor_uv=anchor_uv,
            projection=proj,
        )
        assert pos_plateau is not None and pos_plateau.cell_xy is not None
        assert pos_plateau.meta["parallax_layer"] == 1
        assert pos_plateau.cell_xy[1] - plateau_atlas_pt.row == pytest.approx(
            ELEVATION_PARALLAX_CELLS_PER_LAYER, abs=0.35
        )


def test_capture_grid_toggle_pair_normal_cancel_and_exception_paths() -> None:
    cal = GridDiffCalibrator()
    plain = np.zeros((720, 1280, 3), dtype=np.uint8)
    grid_img = np.full((720, 1280, 3), 50, dtype=np.uint8)

    class _FakeRuntime:
        def __init__(self, *, cancel_during_capture: bool = False, exc: BaseException | None = None) -> None:
            self.stopped = False
            self.clicks: list[tuple[int, int]] = []
            self.cancel_during_capture = cancel_during_capture
            self.exc = exc

        def click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))

        def sleep(self, _s: float) -> None:
            return None

        def capture(self) -> np.ndarray:
            if self.exc is not None:
                raise self.exc
            if self.cancel_during_capture:
                self.stopped = True
            return grid_img

    # 1) 正常完成：点击开网格 + 点击关网格恢复（共 2 次）
    rt_ok = _FakeRuntime()
    got = cal._capture_grid_toggle_pair(rt_ok, plain, settle_s=0.0)
    assert got is grid_img and len(rt_ok.clicks) == 2

    # 2) 采集中途触发停止标记：不盲目执行第二次反点
    rt_cancel = _FakeRuntime(cancel_during_capture=True)
    got_c = cal._capture_grid_toggle_pair(rt_cancel, plain, settle_s=0.0)
    assert got_c is grid_img and len(rt_cancel.clicks) == 1

    # 3) 采集抛 TaskStopped：向外透传且不盲目反点
    rt_stop = _FakeRuntime(exc=TaskStopped("aborted"))
    with pytest.raises(TaskStopped):
        cal._capture_grid_toggle_pair(rt_stop, plain, settle_s=0.0)
    assert len(rt_stop.clicks) == 1

    # 4) 采集抛一般异常：安全返回 None 且不盲目反点
    rt_err = _FakeRuntime(exc=RuntimeError("capture failed"))
    assert cal._capture_grid_toggle_pair(rt_err, plain, settle_s=0.0) is None
    assert len(rt_err.clicks) == 1


def test_reversible_action_guard_lifo_restore() -> None:
    events: list[str] = []
    with ReversibleActionGuard(
        apply=lambda: events.append("apply"),
        restore=lambda: events.append("restore_0"),
    ) as guard:
        events.append("body")
        guard.push_restore(lambda: events.append("restore_1"))
        guard.push_restore(lambda: events.append("restore_2"))
    assert events == ["apply", "body", "restore_2", "restore_1", "restore_0"]
    assert guard.applied is True and guard.restored is True and guard.invalidated is False


def test_reversible_action_guard_precancel_raises_task_stopped_and_custom_factory() -> None:
    events: list[str] = []
    inv_count = 0

    def _on_inv() -> None:
        nonlocal inv_count
        inv_count += 1

    # 1) 默认预取消抛出 TaskStopped("stopped") 且不执行 apply/body/restore
    g_default = ReversibleActionGuard(
        apply=lambda: events.append("apply"),
        restore=lambda: events.append("restore"),
        is_cancelled=lambda: True,
        on_invalidate=_on_inv,
    )
    with pytest.raises(TaskStopped, match="stopped"):
        with g_default:
            events.append("body")
    assert events == []
    assert g_default.applied is False and g_default.invalidated is True and g_default.restored is False
    assert inv_count == 1
    g_default.invalidate()
    assert inv_count == 1  # 幂等，不重复回调

    # 2) 自定义 cancel_exc_factory 生效且同样不执行 body/restore
    class _CustomCancel(RuntimeError):
        pass

    g_custom = ReversibleActionGuard(
        restore=lambda: events.append("restore_custom"),
        is_cancelled=lambda: True,
        cancel_exc_factory=lambda: _CustomCancel("custom_stop"),
    )
    with pytest.raises(_CustomCancel, match="custom_stop"):
        with g_custom:
            events.append("body_custom")
    assert events == []
    assert g_custom.applied is False and g_custom.invalidated is True and g_custom.restored is False

    # 3) _capture_grid_toggle_pair 预取消时，TaskStopped 必须向外透传，绝不被 except Exception 误吞
    cal = GridDiffCalibrator()
    plain = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _PreStoppedRuntime:
        stopped = True
        clicks: list[tuple[int, int]] = []

        def click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))

        def capture(self) -> np.ndarray:
            return plain

    rt_stopped = _PreStoppedRuntime()
    with pytest.raises(TaskStopped, match="stopped"):
        cal._capture_grid_toggle_pair(rt_stopped, plain, settle_s=0.0)
    assert rt_stopped.clicks == []


def test_reversible_action_guard_cancel_during_restore_stops_remaining() -> None:
    cancelled = False
    mid_log: list[str] = []

    def _restore_top() -> None:
        nonlocal cancelled
        mid_log.append("restore_top")
        cancelled = True

    with ReversibleActionGuard(
        restore=lambda: mid_log.append("restore_bottom_should_skip"),
        is_cancelled=lambda: cancelled,
    ) as g_mid:
        g_mid.push_restore(_restore_top)

    assert mid_log == ["restore_top"]
    assert g_mid.invalidated is True and g_mid.restored is False


def test_reversible_action_guard_exceptions_do_not_blindly_rollback() -> None:
    # 1) 受保护代码块抛异常 -> 置失效且不执行任何恢复回调
    body_restores: list[str] = []
    g_body = ReversibleActionGuard(restore=lambda: body_restores.append("r0"))
    with pytest.raises(ValueError, match="boom_body"):
        with g_body:
            g_body.push_restore(lambda: body_restores.append("r1"))
            raise ValueError("boom_body")
    assert body_restores == []
    assert g_body.invalidated is True and g_body.restored is False

    # 2) apply 抛异常 -> 置失效、applied=False 且不执行 restore
    apply_restores: list[str] = []

    def _bad_apply() -> None:
        raise RuntimeError("boom_apply")

    g_apply = ReversibleActionGuard(apply=_bad_apply, restore=lambda: apply_restores.append("r0"))
    with pytest.raises(RuntimeError, match="boom_apply"):
        with g_apply:
            apply_restores.append("body_should_skip")
    assert apply_restores == []
    assert g_apply.applied is False and g_apply.invalidated is True and g_apply.restored is False

    # 3) 恢复栈顶回调抛异常 -> 置失效并停止继续执行栈底回调
    restore_log: list[str] = []

    def _bad_restore() -> None:
        restore_log.append("bad_top")
        raise RuntimeError("boom_restore")

    g_res = ReversibleActionGuard(restore=lambda: restore_log.append("bottom_should_skip"))
    with pytest.raises(RuntimeError, match="boom_restore"):
        with g_res:
            g_res.push_restore(_bad_restore)
    assert restore_log == ["bad_top"]
    assert g_res.invalidated is True and g_res.restored is False


def test_grid_diff_calibrator_forwards_horizontal_scale_to_locate_map_player(monkeypatch: pytest.MonkeyPatch) -> None:
    import obsyc.agent.navigation.grid_diff_localizer as gdl
    from obsyc.agent.navigation.map_player_locator import (
        MapPlayerLocateFrameResult,
        MapPlayerLocateState,
        MapPlayerLocateSummary,
    )

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    seen_scales: list[float] = []

    class _FakeRuntime:
        stopped = False

        def capture(self) -> np.ndarray:
            return frame

    monkeypatch.setattr(gdl, "horizontal_scale_of", lambda _rt: 0.75)
    monkeypatch.setattr(
        gdl,
        "locate_player_on_map_closed_loop",
        lambda *_a, **_kw: MapPlayerLocateSummary(
            succeeded=False,
            final_state=MapPlayerLocateState.NOT_FOUND,
            detection=None,
            pan_steps=0,
            reached_boundary=False,
            elapsed_seconds=0.0,
            frame=frame,
            message="not_found",
        ),
    )

    def _fake_locate_map_player(fr: np.ndarray, *, horizontal_scale: float = 1.0, **_kw: object) -> MapPlayerLocateFrameResult:
        seen_scales.append(float(horizontal_scale))
        return MapPlayerLocateFrameResult(
            state=MapPlayerLocateState.NOT_FOUND,
            primary=None,
            all_detections=(),
            candidate_plate_count=0,
            frame_width=int(fr.shape[1]),
            frame_height=int(fr.shape[0]),
        )

    monkeypatch.setattr(gdl, "locate_map_player", _fake_locate_map_player)

    with tempfile.TemporaryDirectory() as tmp:
        cache_root = Path(tmp)
        store = IslandCacheStore(cache_root)
        # 写入一个占位岛屿条目，使 calibrate 进入地图定位阶段并在最终 pano 缺失时返回 None
        (store.island_dir("isl_hs") / "meta.json").parent.mkdir(parents=True, exist_ok=True)
        (store.island_dir("isl_hs") / "meta.json").write_text("{}", encoding="utf-8")
        cal = GridDiffCalibrator()
        assert (
            cal.calibrate(
                _FakeRuntime(),
                cache_root=cache_root,
                island_id="isl_hs",
                ensure_map_open=False,
                close_on_finish=False,
                toggle_load_grid=False,
            )
            is None
        )

    assert seen_scales == [0.75]


def test_ultrawide_aspect_projection_and_reprobe_grid_diff_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 21:9 horizontal_scale 还原真实视口宽高比，以及 reprobe_player_on_map 透传 cache_root/island_id。"""
    meta = AtlasMeta(pixels_per_cell=16.0, width_cells=208.0, height_cells=144.0)
    proj_16_9 = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, meta, horizontal_scale=1.0)
    proj_21_9 = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, meta, horizontal_scale=0.75)
    assert math.isclose(
        proj_21_9.atlas_pixels_per_screen_width / proj_16_9.atlas_pixels_per_screen_width,
        1.0 / 0.75,
        rel_tol=1e-6,
    )
    assert math.isclose(
        proj_21_9.atlas_pixels_per_screen_height,
        proj_16_9.atlas_pixels_per_screen_height,
        rel_tol=1e-6,
    )

    from obsyc.agent.navigation.models import PlayerPosition3D
    from obsyc.agent.navigation.pose_fusion import reprobe_player_on_map
    from obsyc.agent.navigation.positioning import get_position_calibrator

    captured: dict[str, Any] = {}
    cal = get_position_calibrator("grid_diff")
    assert cal is not None

    def _fake_calibrate(runtime: Any, **kwargs: Any) -> PlayerPosition3D:
        captured.update(kwargs)
        return PlayerPosition3D(
            x=10.0, y=20.0, z=0.6, z_source="navmesh", elevation_tier=1,
            yaw_deg=45.0, yaw_known=True, pano_xy=(256.0, 192.0),
            grid_cell=(16, 12), calibration_mode="grid_diff", source="grid_diff:grid_diff", confidence=0.95,
        )

    monkeypatch.setattr(cal, "calibrate", _fake_calibrate)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "islands"
        isl_dir = root / "isl_demo"
        isl_dir.mkdir(parents=True)
        (isl_dir / "meta.json").write_text("{}", encoding="utf-8")

        class _FakePanoCache:
            cache_dir = isl_dir
            meta = {"island_id": "isl_demo"}

        class _FakeRuntime:
            stopped = False

        anc = reprobe_player_on_map(
            _FakeRuntime(),
            _FakePanoCache(),  # type: ignore[arg-type]
            np.eye(3, dtype=np.float64),
            predicted_xy=(250.0, 190.0),
            calibration_mode="grid_diff",
        )
        assert anc is not None
        assert anc.calibration_mode == "grid_diff"
        assert Path(captured["cache_root"]) == root
        assert captured["island_id"] == "isl_demo"
        assert captured["predicted_pano_xy"] == (250.0, 190.0)


@pytest.mark.parametrize("horizontal_scale", [1.0, 0.75])
def test_zero_atlas_phase_lock_without_pano_and_ultrawide(
    horizontal_scale: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """磁盘无 pano.png 仅有缓存地图（meta.json + grid.npz）时，16×16 绿线相位锁在 16:9 与 21:9 均 <7cm 精度。"""
    import obsyc.agent.navigation.grid_diff_localizer as gdl

    monkeypatch.setattr(gdl, "horizontal_scale_of", lambda _rt: horizontal_scale)
    wg = WorldGrid(gx_min=320, gz_min=128, width=208, height=192, meters_per_cell=0.6)
    fh, fw = 720, 1280
    rng = np.random.default_rng(2026)
    plain = cv2.GaussianBlur(rng.integers(75, 165, size=(fh, fw, 3), dtype=np.uint8), (9, 9), 1.6)
    grid_img = plain.copy()

    # 设定真值位置与 L1 高程 (0.6m)，验证 1.0 行偏置 + 0.883 格/层高程视差精确消去。
    true_u, true_v = 118.42, 87.65
    elev_m = 0.6
    elev_layers = elev_m / wg.meters_per_cell
    anchor_uv = (0.50, 0.43)
    ax_px, ay_px = anchor_uv[0] * fw, anchor_uv[1] * fh
    col_phase = true_u % 16.0
    row_phase = (true_v - 1.0 - 0.883 * elev_layers) % 16.0

    # 按 16:9 基准 * horizontal_scale 构造满足 PerspectiveGridFit 透视模型的 16×16 绿色网格线。
    step_x = 256.0 * horizontal_scale
    step_y = 229.0
    slope_x0 = -0.025 * horizontal_scale
    slope_x1 = 0.025 * horizontal_scale
    # 由 row_phase/16 = ((ay - y0)/step_y) * (width(y1) / width(ay)) 反解 y0, y1
    # 其中 width(y1) = step_x + (slope_x1 - slope_x0) * (y1 - ay)
    d_slope = slope_x1 - slope_x0
    f_row = row_phase / 16.0
    # 令 t = (ay - y0)/step_y，则 y1 - ay = step_y * (1 - t)，解二次方程：
    # t * (1 + (d_slope * step_y / step_x) * (1 - t)) = f_row
    alpha = d_slope * step_y / step_x
    t_row = f_row
    for _ in range(8):
        t_row = f_row / (1.0 + alpha * (1.0 - t_row))
    y0 = ay_px - t_row * step_y
    y1 = y0 + step_y
    x0_at_a = ax_px - (col_phase / 16.0) * step_x
    x1_at_a = x0_at_a + step_x
    x0_int = x0_at_a - slope_x0 * ay_px
    x1_int = x1_at_a - slope_x1 * ay_px

    for y_line in (y0 - step_y, y0, y1, y1 + step_y):
        yi = int(round(y_line))
        if 60 <= yi <= 525:
            cv2.line(grid_img, (120, yi), (fw - 40, yi), (40, 235, 65), 2)
    for x_int, sl in (
        (x0_int - step_x, slope_x0 - 0.02 * horizontal_scale),
        (x0_int, slope_x0),
        (x1_int, slope_x1),
        (x1_int + step_x, slope_x1 + 0.02 * horizontal_scale),
    ):
        pt_top = (int(round(x_int + sl * 60)), 60)
        pt_bot = (int(round(x_int + sl * 525)), 525)
        cv2.line(grid_img, pt_top, pt_bot, (40, 235, 65), 2)

    with tempfile.TemporaryDirectory() as tmp:
        cache_root = Path(tmp) / "islands"
        store = IslandCacheStore(cache_root)
        cid = "isle_zero_pano"
        # 故意不保存 pano.png，只保存缓存地图 meta.json 与带高程的 grid.npz！
        store.save_meta(
            cid,
            {
                "island_id": cid,
                "planet_name": "缓存零全景星",
                "flat_rectified": True,
                "grid_resolution_px": 32,
                "world_grid": {
                    "gx_min": wg.gx_min,
                    "gz_min": wg.gz_min,
                    "width": wg.width,
                    "height": wg.height,
                    "meters_per_cell": wg.meters_per_cell,
                },
            },
        )
        tc = np.full((wg.height, wg.width), TERRAIN_FLAT, dtype=np.uint8)
        heights = np.full((wg.height, wg.width), elev_m, dtype=np.float32)
        from obsyc.agent.navigation.jump_edges import HeightTerrain

        wgrid = WeightedTraversableGrid(
            cost=np.ones((wg.height, wg.width), dtype=np.float32),
            jump_mask=np.zeros((wg.height, wg.width), dtype=np.uint8),
            terrain_code=tc,
            terrain=HeightTerrain(height=heights, cell_meters=wg.meters_per_cell),
            resolution_px=32,
        )
        store.save_grid(cid, wgrid)
        assert store.load_pano(cid) is None

        rt = type("_Rt", (), {"stopped": False, "capture_horizontal_scale": horizontal_scale})()
        cal = GridDiffCalibrator()
        # 施加 ~3.8 m (+5.2, -3.7 格) 的对抗先验误差
        pos = cal.calibrate(
            rt,
            cache_root=cache_root,
            island_id=cid,
            ensure_map_open=False,
            close_on_finish=False,
            prior_cell=(true_u + 5.2, true_v - 3.7),
            plain_frame=plain,
            grid_frame=grid_img,
            anchor_uv=anchor_uv,
        )
        assert pos is not None
        assert pos.source == "grid_diff:phase_lock"
        assert pos.meta.get("zero_atlas_phase_lock") is True
        assert pos.cell_xy is not None
        err_cells = math.hypot(pos.cell_xy[0] - true_u, pos.cell_xy[1] - true_v)
        assert err_cells < 0.12, f"phase_lock error too high: {err_cells:.4f} cells"


def test_grid_diff_calibrator_returns_none_when_live_player_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """在线实时定位找不到角色时严禁拿屏幕中心伪坐标走相位锁返回虚假高置信结果。"""
    import obsyc.agent.navigation.grid_diff_localizer as gdl
    from obsyc.agent.navigation.map_player_locator import (
        MapPlayerLocateFrameResult,
        MapPlayerLocateState,
        MapPlayerLocateSummary,
    )

    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    wg = WorldGrid(gx_min=320, gz_min=128, width=208, height=192, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="isl_nf")

    monkeypatch.setattr(
        gdl,
        "locate_player_on_map_closed_loop",
        lambda *_a, **_kw: MapPlayerLocateSummary(
            succeeded=False,
            final_state=MapPlayerLocateState.NOT_FOUND,
            detection=None,
            pan_steps=4,
            reached_boundary=False,
            elapsed_seconds=1.0,
            frame=frame,
            message="not_found",
        ),
    )
    monkeypatch.setattr(
        gdl,
        "locate_map_player",
        lambda *_a, **_kw: MapPlayerLocateFrameResult(
            state=MapPlayerLocateState.NOT_FOUND,
            primary=None,
            all_detections=(),
            candidate_plate_count=0,
            frame_width=1280,
            frame_height=720,
        ),
    )
    rt = type("_Rt", (), {"stopped": False, "capture": lambda self: frame, "log": lambda *a, **kw: None})()
    res = GridDiffCalibrator().calibrate(
        rt,
        cache_root=None,
        coord_mapper=mapper,
        prior_cell=(50.0, 50.0),
        ensure_map_open=False,
        close_on_finish=False,
        toggle_load_grid=False,
    )
    assert res is None


def test_16x10_normalized_frame_projection_phase_lock_and_calibrator() -> None:
    """16:10 归一化帧（vertical_scale=0.90）下默认投影、绿线相位锁、单尺度底图配准与按钮点击坐标均保持高精度。"""
    from obsyc.agent.game_view import DisplayProfile, parse_game_frame
    from obsyc.agent.navigation.grid_diff_localizer import (
        extract_green_grid_perspective_fit,
        resolve_phase_lock_without_atlas,
    )

    atlas = _make_rich_atlas(128, 96, ppc=16, seed=91610)
    atlas_meta = AtlasMeta(pixels_per_cell=16.0, width_cells=128.0, height_cells=96.0)
    wg = WorldGrid(gx_min=320, gz_min=128, width=128, height=96, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=16.0, island_id="isl_16x10")

    # 1. 真实 1920x1200 (16:10) 帧通过 parse_game_frame 归一化到 1280x720，得到 vs=0.90, hs=1.0
    raw_probe = np.full((1200, 1920, 3), 80, dtype=np.uint8)
    vp, _ = parse_game_frame(raw_probe, DisplayProfile.FULLSCREEN)
    assert vp.horizontal_scale == pytest.approx(1.0, abs=1e-6)
    assert vp.vertical_scale == pytest.approx(0.90, abs=1e-6)

    # 2. 16:10 归一化默认投影必须与原始 1920x1200 视口覆盖完全相同的底图世界宽/高（aspect=1.60）
    raw_proj = AtlasRegistration.build_aspect_normalized_default_projection(1920, 1200, atlas_meta)
    norm_proj = AtlasRegistration.build_aspect_normalized_default_projection(
        1280,
        720,
        atlas_meta,
        horizontal_scale=vp.horizontal_scale,
        vertical_scale=vp.vertical_scale,
    )
    assert norm_proj.atlas_pixels_per_screen_width == pytest.approx(raw_proj.atlas_pixels_per_screen_width, rel=1e-6)
    assert norm_proj.atlas_pixels_per_screen_height == pytest.approx(raw_proj.atlas_pixels_per_screen_height, rel=1e-6)
    # 若忽略 vertical_scale 会错误按 16:9 计算，产生 ~11.1% 横向尺度偏差
    wrong_proj = AtlasRegistration.build_aspect_normalized_default_projection(1280, 720, atlas_meta)
    assert wrong_proj.atlas_pixels_per_screen_width / norm_proj.atlas_pixels_per_screen_width == pytest.approx(
        1.0 / 0.90, rel=1e-4
    )

    # 3. 渲染真实 1920x1200 (plain, grid) 对并经 vp.normalize 压缩为 1280x720 归一化帧
    true_cell = GridPoint(col=58.35, row=44.65)
    anchor_uv = (0.50, 0.43)
    raw_plain = _render_max_zoom_frame(atlas, atlas_meta, raw_proj, true_cell, anchor_uv, draw_grid=False)
    raw_grid = _render_max_zoom_frame(atlas, atlas_meta, raw_proj, true_cell, anchor_uv, draw_grid=True)
    norm_plain = vp.normalize(raw_plain)
    norm_grid = vp.normalize(raw_grid)

    # 4. 16x16 绿线透视提取与零底图相位锁在 16:10 归一化帧上精准收敛
    fit = extract_green_grid_perspective_fit(
        norm_plain,
        norm_grid,
        horizontal_scale=vp.horizontal_scale,
        vertical_scale=vp.vertical_scale,
        anchor_uv=anchor_uv,
    )
    assert fit is not None

    pl = resolve_phase_lock_without_atlas(
        norm_plain,
        norm_grid,
        anchor_uv,
        prior_cell=GridPoint(true_cell.col + 2.2, true_cell.row - 1.8),
        world_grid=wg,
        row_offset_cells=0.0,
        horizontal_scale=vp.horizontal_scale,
        vertical_scale=vp.vertical_scale,
    )
    assert pl is not None
    assert math.hypot(pl.point.col - true_cell.col, pl.point.row - true_cell.row) <= 0.35

    # 5. 单尺度底图配准与 GridDiffCalibrator 端到端链路在 16:10 归一化帧上无须多尺度枚举即可一次命中
    reg = AtlasRegistration(atlas_downsample=0.25)
    reg_res = reg.register_with_grid_diff(
        norm_plain,
        atlas,
        atlas_meta,
        anchor_uv,
        grid_frame_bgr=norm_grid,
        horizontal_scale=vp.horizontal_scale,
        vertical_scale=vp.vertical_scale,
    )
    assert math.hypot(reg_res.point.col - true_cell.col, reg_res.point.row - true_cell.row) <= 0.60

    clicks: list[tuple[int, int]] = []

    class _Rt16x10:
        stopped = False
        frame_viewport = vp

        def click(self, x: int, y: int) -> bool:
            clicks.append((int(x), int(y)))
            return True

        def sleep(self, _s: float) -> None:
            pass

        def capture(self) -> np.ndarray:
            return norm_grid

        def log(self, _m: str) -> None:
            pass

    cal = GridDiffCalibrator()
    toggle_fr = cal._capture_grid_toggle_pair(_Rt16x10(), norm_plain, settle_s=0.0)
    assert toggle_fr is not None
    assert len(clicks) == 2
    assert clicks[0][1] == int(round(MapZoomReader.LOAD_GRID_TOGGLE_POINT[1] * 720 * vp.vertical_scale))

    pos3d = cal.calibrate(
        _Rt16x10(),
        cache_root=None,
        coord_mapper=mapper,
        prior_cell=(true_cell.col + 1.6, true_cell.row - 1.4),
        ensure_map_open=False,
        close_on_finish=False,
        plain_frame=norm_plain,
        grid_frame=norm_grid,
        anchor_uv=anchor_uv,
    )
    assert pos3d is not None and pos3d.grid_cell is not None
    assert math.hypot(pos3d.grid_cell[0] - true_cell.col, pos3d.grid_cell[1] - true_cell.row) <= 1.25
