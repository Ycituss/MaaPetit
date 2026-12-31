"""通用 `M` 地图全景拖拼引擎、去暗角高通配准与 `MapLocator` 实现。

支持 1D 海岸带（`SOUTH_COAST_CONFIG` / `SouthCoastPanoramaCache`）与 2D 多行蛇形全岛全景
（`ISLAND_2D_CONFIG` / `IslandPanoramaCache`），并保持 v1 `south_coast_pano.{png,json}`
全部 20 个字段平滑兼容：
- 对数同态高通（`log(I + 10) - GaussianBlur(log(I + 10))`）抵消实机 5× 乘性径向暗角/亮斑，
  防止 ORB / `phaseCorrelate` 锁死屏幕零位移导致多瓦片叠糊重影。
- 屏蔽视口外圈强暗角、左右边缘离屏标签（`◀`/`▶`）及紧凑亮白/亮橙前景标签，防止残影混入底图。
- 结合方向先验（`expected_sign`）、零位移高通 NCC 物理尽头判重与重叠区高通 NCC 复核，
  拒绝把画面已明显变化却误配出 `~0..5px` 的退化瓦片叠糊写入画布。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import datetime as _dt
import json
import math
from pathlib import Path
from typing import Any, Literal, overload

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.task_control import TaskStopped
from .models import GameWindowClosed, MapPose
from ._panorama_graph import (
    blend_translation_tiles, compute_outer_border_land_ratios, solve_tile_positions_graph,
    solve_tile_transforms_rigid_graph, sweep_2d_grid_adaptive,
)
from ._panorama_rigid import blend_rigid_tiles, estimate_tile_rigid_transform, match_frame_rigid_to_pano
from ._panorama_spherical import coerce_unwarp_spec, unwarp_spherical_strip
from ._panorama_reg import (
    _DILATE_KERNEL, _PANO_BF, _PANO_ORB, _detect_protruding_pier_x, _dynamic_label_mask,
    _highpass_map_feature, _ncc_2d, _ocr_hit_center, _orb_ransac_shift, _overlap_highpass_ncc,
    _step_allowed, _to_gray, detect_pano_coast_bounds,
    estimate_bg_shift_robust as _reg_estimate_bg_shift_robust,
    estimate_tile_shift as _reg_estimate_tile_shift,
    estimate_vignette_ratio,
)

from obsyc.agent.game_view import (
    clamp_hs,
    click_hud,
    desquash_frame,
    horizontal_scale_of,
    hud_x,
    natural_viewport_roi,
    scale_swipe_x,
    unsquash_x,
)

PANO_VIEWPORT_ROI: tuple[int, int, int, int] = (90, 72, 1120, 398)
PANO_SCHEMA_VERSION: int = 1
MAP_ZOOM_OUT_PT: tuple[int, int] = (47, 439)
# 与 `_flat_wasd._ZOOM_PLUS = (0.036, 0.312)` 同一点，换算到 1280×720 坐标。
# 放大后一屏是局部平面，球面拱曲带来的像素→米制畸变最小，定位比缩小时准。
MAP_ZOOM_IN_PT: tuple[int, int] = (46, 225)

_OffscreenDir = Literal["west", "east", "north", "south"]


@dataclass(frozen=True)
class PanoramaConfig:
    """全景拼接与单帧匹配参数配置（兼容 1D 海岸带与 2D 全岛全景）。"""

    name: str = "south_coast"
    zone: str = "south_coast"
    viewport_roi: tuple[int, int, int, int] = PANO_VIEWPORT_ROI
    scale: float = 0.5
    cache_stem: str = "south_coast_pano"
    min_step_px: float = 16.0
    max_step_px: float = 420.0
    max_cross_px: float = 120.0
    inner_margin_ratio: float = 0.14
    max_canvas_w: int = 4096
    max_canvas_h: int = 2400
    max_abs_x: float = 3600.0
    max_abs_y: float = 1800.0
    collapsed_pad_px: int = 15
    zero_ncc_dup_thresh: float = 0.94


SOUTH_COAST_CONFIG = PanoramaConfig(
    name="south_coast", zone="south_coast", cache_stem="south_coast_pano",
    max_cross_px=90.0, max_canvas_h=1400, max_abs_y=900.0,
)
ISLAND_2D_CONFIG = PanoramaConfig(
    name="island_2d", zone="inland", cache_stem="island_2d_pano", max_cross_px=120.0,
    max_canvas_w=4608, max_canvas_h=4096, max_abs_x=4000.0, max_abs_y=3600.0,
)


def default_pano_cache_dir() -> Path:
    from obsyc.agent.runtime_paths import data_directory
    from obsyc.paths import app_root
    return data_directory(app_root()) / "cache"


def estimate_bg_shift_robust(ref_img: Frame, curr_img: Frame) -> tuple[bool, float, float, float]:
    """去暗角加固版两帧地图背景平移估计（薄包装透传模块符号，保持 `mock.patch` 兼容）。"""
    return _reg_estimate_bg_shift_robust(
        ref_img,
        curr_img,
        orb_shift_fn=_orb_ransac_shift,
        phase_correlate_fn=cv2.phaseCorrelate,
        tile_shift_fn=IslandPanoramaCache.estimate_tile_shift,
    )


class IslandPanoramaCache:
    """通用 `M` 地图全景缓存与单帧定位器（支持 1D 海岸带与 2D 多行全岛全景）。"""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        config: PanoramaConfig = ISLAND_2D_CONFIG,
        viewport_roi: tuple[int, int, int, int] | None = None,
        scale: float | None = None,
    ) -> None:
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_pano_cache_dir()
        self.png_path = self.cache_dir / f"{config.cache_stem}.png"
        self.meta_path = self.cache_dir / f"{config.cache_stem}.json"
        rx, ry, rw, rh = config.viewport_roi if viewport_roi is None else viewport_roi
        self._ref_viewport_roi = (int(rx), int(ry), int(rw), int(rh))
        self.viewport_roi = self._ref_viewport_roi
        # horizontal_scale = 建图时的采集比例（决定全景/视口坐标系）；
        # runtime_hs = 当前实时采集帧的比例（决定如何裁切/映射当前帧）。
        self.horizontal_scale = 1.0
        self.runtime_hs = 1.0
        self.scale = float(max(0.2, min(1.0, config.scale if scale is None else scale)))
        self.pano_bgr: Frame | None = None
        self.pano_gray: Frame | None = None
        self._pano_hp: Frame | None = None
        self._pano_hp_src_id: int = 0
        self.meta: dict[str, Any] = {}
        self.last_stitch_rejections: list[tuple[int, str, float]] = []
        self.last_raw_tiles: list[Frame] = []
        self.last_rigid_edges: list[tuple[int, int, float, float]] = []

    def _set_pano_images(self, img: Frame) -> None:
        self.pano_bgr = img
        self.pano_gray = _to_gray(img).copy()
        self._pano_hp = _highpass_map_feature(self.pano_gray, as_uint8=False)
        self._pano_hp_src_id = id(self.pano_gray)

    def _get_pano_hp(self) -> Frame | None:
        if self.pano_gray is None or self.pano_gray.size == 0:
            return None
        if self._pano_hp is None or self._pano_hp_src_id != id(self.pano_gray):
            self._pano_hp = _highpass_map_feature(self.pano_gray, as_uint8=False)
            self._pano_hp_src_id = id(self.pano_gray)
        return self._pano_hp

    def _scale_ratio(self, meta: dict[str, Any] | None = None) -> float:
        """返回相对 `config.scale`（默认 0.5）的像素尺度倍率，供步长/画布/叠糊阈值等比缩放。"""
        sc = float(meta["scale"]) if (meta is not None and meta.get("scale") is not None) else self.scale
        return max(0.2, sc) / max(0.2, float(self.config.scale))

    def is_collapsed(self, meta: dict[str, Any] | None = None) -> bool:
        """诊断缓存是否为叠糊退化图或严重丢块残图（含 `raw_tile_count >= 3` 时 `9 进 1/2` 拦截）。"""
        md = self.meta if meta is None else meta
        if not md:
            return False
        try:
            tc, tw, th = int(md.get("tile_count", 0)), int(md.get("tile_w", 0)), int(md.get("tile_h", 0))
            cw, ch = int(md.get("canvas_w", 0)), int(md.get("canvas_h", 0))
            sr = self._scale_ratio(md)
            raw_val = md.get("raw_tile_count")
            raw_tc = int(raw_val) if raw_val is not None else 0
        except (TypeError, ValueError):
            return False
        if raw_tc >= 3 and tc < max(2, (raw_tc + 1) // 3):
            return True
        pad = max(1, int(round(self.config.collapsed_pad_px * sr)))
        return tc >= 3 and tw > 0 and th > 0 and cw <= tw + pad and ch <= th + pad

    @property
    def ready(self) -> bool:
        return (
            self.pano_gray is not None
            and self.pano_gray.size > 0
            and float(self.meta.get("east_x", 0.0)) > float(self.meta.get("west_x", 0.0)) + 10.0
        )

    def bind_horizontal_scale(self, horizontal_scale: float) -> None:
        """建图时绑定采集比例：全景几何与当前帧几何此时一致。"""
        scale = clamp_hs(horizontal_scale)
        self.horizontal_scale = scale
        self.runtime_hs = scale
        self.viewport_roi = natural_viewport_roi(self._ref_viewport_roi, scale)

    def bind_runtime_scale(self, horizontal_scale: float) -> None:
        """只更新当前采集帧比例；已落盘的全景几何/单应矩阵保持建图时不变。"""
        self.runtime_hs = clamp_hs(horizontal_scale)

    def _canonical_strip_size(self) -> tuple[int, int]:
        """当前缓存全景期望的条带尺寸（落盘 tile_w/tile_h 优先）。"""
        md = self.meta if isinstance(self.meta, dict) else {}
        tw = float(md.get("tile_w") or 0.0)
        th = float(md.get("tile_h") or 0.0)
        if tw >= 16.0 and th >= 16.0:
            return (int(round(tw)), int(round(th)))
        return (max(16, int(self.viewport_roi[2])), max(16, int(self.viewport_roi[3])))

    def _runtime_viewport_roi(self, hs: float) -> tuple[int, int, int, int]:
        return natural_viewport_roi(self._ref_viewport_roi, hs, width=max(1, int(round(1280 / hs))))

    def _strip_center_offset(self, hs: float) -> tuple[float, float]:
        """当前视口相对缓存视口的中心偏移（像素尺度相同，不做任何缩放）。

        正值表示当前视口更窄，条带需要向左填充；负值表示当前视口更宽，需要居中裁切。
        """
        xv, yv, wv, hv = self._runtime_viewport_roi(hs)
        cx, cy, cw, ch = self.viewport_roi
        return (
            (float(cw) - float(wv)) * 0.5,
            (float(ch) - float(hv)) * 0.5,
        )

    def frame_xy_to_strip_xy(self, frame_x: float, frame_y: float) -> tuple[float, float]:
        """压缩归一化帧坐标 → 缓存条带坐标：只按视口中心平移，像素尺度保持 1px = 1 参考像素。"""
        hs = clamp_hs(self.runtime_hs)
        xv, yv, _wv, _hv = self._runtime_viewport_roi(hs)
        cx, cy, _cw, _ch = self.viewport_roi
        ox, oy = self._strip_center_offset(hs)
        nat_x = unsquash_x(float(frame_x), hs)
        return (
            float(cx) + nat_x - float(xv) + ox,
            float(cy) + float(frame_y) - float(yv) + oy,
        )

    def strip_xy_to_frame_xy(self, strip_x: float, strip_y: float) -> tuple[float, float]:
        """缓存条带坐标 → 当前压缩归一化帧坐标（中心平移的逆变换）。"""
        hs = clamp_hs(self.runtime_hs)
        xv, yv, _wv, _hv = self._runtime_viewport_roi(hs)
        cx, cy, _cw, _ch = self.viewport_roi
        ox, oy = self._strip_center_offset(hs)
        nat_x = float(xv) + float(strip_x) - float(cx) - ox
        nat_y = float(yv) + float(strip_y) - float(cy) - oy
        return (nat_x * hs, nat_y)

    def restore_geometry(self, meta: dict[str, Any] | None) -> None:
        """从落盘 meta 恢复超宽屏几何（压缩系数与参考视口 ROI），供离线加载/内存重建使用。"""
        md = meta if isinstance(meta, dict) else {}
        try:
            saved_hs = float(md.get("capture_horizontal_scale") or 1.0)
        except (TypeError, ValueError):
            saved_hs = 1.0
        self.horizontal_scale = min(1.0, max(0.4, saved_hs))
        # 未显式绑定 runtime 时先按建图比例工作，保持旧调用方行为；运行时路径会再覆盖。
        self.runtime_hs = self.horizontal_scale
        ref = md.get("viewport_roi_ref")
        if not (isinstance(ref, (list, tuple)) and len(ref) == 4):
            ref = md.get("viewport_roi")
        if isinstance(ref, (list, tuple)) and len(ref) == 4:
            self._ref_viewport_roi = (int(ref[0]), int(ref[1]), int(ref[2]), int(ref[3]))
        self.viewport_roi = natural_viewport_roi(self._ref_viewport_roi, self.horizontal_scale)

    def crop_map_strip(self, bgr: Frame, *, horizontal_scale: float | None = None) -> Frame:
        """归一化至 1280×720 并裁出避开固定 UI 的纯地图视口。

        21:9 归一化帧把地图视口横向压扁；先还原到自然比例（1px=1 参考像素），再按
        「贴左右屏边」的视口锚点裁切，得到与 16:9 同像素尺度的地图条带。
        """
        hs = self.runtime_hs if horizontal_scale is None else float(horizontal_scale)
        hs = clamp_hs(hs)
        h, w = bgr.shape[:2]
        img = bgr if (w == 1280 and h == 720) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        if hs < 0.999:
            img = desquash_frame(img, hs)
            rx, ry, rw, rh = natural_viewport_roi(self._ref_viewport_roi, hs, width=img.shape[1])
        else:
            rx, ry, rw, rh = self._ref_viewport_roi
        fh, fw = img.shape[:2]
        x0, y0 = max(0, min(fw - 1, rx)), max(0, min(fh - 1, ry))
        strip = img[y0 : max(y0 + 1, min(fh, y0 + rh)), x0 : max(x0 + 1, min(fw, x0 + rw))]
        # 跨比例复用缓存时按视口中心对齐：多余的视野裁掉、缺失的视野以边缘像素填充，
        # 绝不 resize——21:9 比 16:9 多出来的是左右视野，不是同一幅画被拉宽。
        tw, th = self._canonical_strip_size()
        ox, oy = self._strip_center_offset(hs)
        sh, sw = strip.shape[:2]
        if ox < 0:
            start = max(0, min(sw - 1, int(round(-ox))))
            strip = strip[:, start : start + tw]
        elif ox > 0:
            left = int(round(ox))
            right = max(0, tw - sw - left)
            strip = cv2.copyMakeBorder(strip, 0, 0, left, right, cv2.BORDER_REPLICATE)
        sh, sw = strip.shape[:2]
        if oy < 0:
            start = max(0, min(sh - 1, int(round(-oy))))
            strip = strip[start : start + th, :]
        elif oy > 0:
            top = int(round(oy))
            bottom = max(0, th - sh - top)
            strip = cv2.copyMakeBorder(strip, top, bottom, 0, 0, cv2.BORDER_REPLICATE)
        return strip

    @overload
    @staticmethod
    def estimate_tile_shift(
        prev_img: Frame, curr_img: Frame, *, expected_sign: tuple[int, int] | None = None,
        min_step_px: float = 16.0, max_step_px: float = 420.0, max_cross_px: float = 120.0,
        inner_margin_ratio: float = 0.14, zero_ncc_dup_thresh: float = 0.94, return_reason: Literal[True],
    ) -> tuple[bool, float, float, float, str]: ...

    @overload
    @staticmethod
    def estimate_tile_shift(
        prev_img: Frame, curr_img: Frame, *, expected_sign: tuple[int, int] | None = None,
        min_step_px: float = 16.0, max_step_px: float = 420.0, max_cross_px: float = 120.0,
        inner_margin_ratio: float = 0.14, zero_ncc_dup_thresh: float = 0.94, return_reason: Literal[False] = False,
    ) -> tuple[bool, float, float, float]: ...

    @staticmethod
    def estimate_tile_shift(
        prev_img: Frame, curr_img: Frame, *, expected_sign: tuple[int, int] | None = None,
        min_step_px: float = 16.0, max_step_px: float = 420.0, max_cross_px: float = 120.0,
        inner_margin_ratio: float = 0.14, zero_ncc_dup_thresh: float = 0.94, return_reason: bool = False,
    ) -> tuple[bool, float, float, float] | tuple[bool, float, float, float, str]:
        """估算 `curr_img` 相对 `prev_img` 的背景平移量（薄委托至 `_panorama_reg.estimate_tile_shift`）。"""
        return _reg_estimate_tile_shift(
            prev_img, curr_img, expected_sign=expected_sign, min_step_px=min_step_px,
            max_step_px=max_step_px, max_cross_px=max_cross_px, inner_margin_ratio=inner_margin_ratio,
            zero_ncc_dup_thresh=zero_ncc_dup_thresh, return_reason=return_reason,
            orb_shift_fn=_orb_ransac_shift, phase_correlate_fn=cv2.phaseCorrelate,
        )

    def stitch_tiles(
        self, frames: Sequence[Frame], *, shifts: Sequence[tuple[float, float]] | None = None,
        expected_signs: Sequence[tuple[int, int] | None] | None = None, grid_coords: Sequence[tuple[int, int]] | None = None,
        zoom: str = "default", extra_meta: dict[str, Any] | None = None,
        tile_preprocessor: Callable[[Frame], Frame] | None = None,
        player_mask_fn: Callable[[Frame], Frame | None] | None = None,
        rigid_mode: bool = False, max_angle_deg: float = 8.5, min_overlap_ncc: float = 0.38,
        spherical_unwarp: Any = None,
    ) -> tuple[Frame, dict[str, Any]]:
        """将有序 1D/2D 地图瓦片按实际背景位移（或 3-DOF/球面 6-DOF 变换）拼接为正北全景图。"""
        if not frames:
            raise ValueError("frames must be non-empty")
        unwarp_sp = coerce_unwarp_spec(spherical_unwarp)
        strips, raw_strips, dyn_masks, player_masks, tile_vm = [], [], [], [], None
        for fr in frames:
            st = self.crop_map_strip(fr)
            if unwarp_sp is not None:
                raw_strips.append(st.copy())
                st, vm0 = unwarp_spherical_strip(st, self.viewport_roi, unwarp_sp, return_mask=True)
                if tile_vm is None:
                    tile_vm = vm0
            if tile_preprocessor is not None:
                st = tile_preprocessor(st)
            tw, th = max(16, int(round(st.shape[1] * self.scale))), max(16, int(round(st.shape[0] * self.scale)))
            st_s = cv2.resize(st, (tw, th), interpolation=cv2.INTER_AREA) if self.scale < 0.999 else st.copy()
            strips.append(st_s); dyn_masks.append(_dynamic_label_mask(st_s))
            pm = player_mask_fn(st_s) if player_mask_fn is not None else None
            player_masks.append((np.asarray(pm) > 0) if (pm is not None and getattr(pm, "shape", None) is not None and pm.shape[:2] == st_s.shape[:2]) else None)
        if tile_vm is not None and tile_vm.shape[:2] != strips[0].shape[:2]:
            tile_vm = cv2.resize(tile_vm.astype(np.uint8), (strips[0].shape[1], strips[0].shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        self.last_raw_tiles, self.last_rigid_edges = (raw_strips if raw_strips else list(strips)), []
        sr, tw, th = self._scale_ratio(), strips[0].shape[1], strips[0].shape[0]
        base_min_step, base_max_step, base_max_cross = self.config.min_step_px * sr, self.config.max_step_px * sr, self.config.max_cross_px * sr
        max_abs_x, max_abs_y = self.config.max_abs_x * sr, self.config.max_abs_y * sr
        cw_cap, ch_cap = max(tw, int(round(self.config.max_canvas_w * max(1.0, sr)))), max(th, int(round(self.config.max_canvas_h * max(1.0, sr))))
        rigid_meta: dict[str, Any] = {}
        if rigid_mode and shifts is None and len(strips) >= 2:
            used_indices, raw_mats, rejections, edge_stats = solve_tile_transforms_rigid_graph(
                strips, estimate_rigid_fn=estimate_tile_rigid_transform, expected_signs=expected_signs,
                grid_coords=grid_coords, min_step_px=base_min_step, max_step_px=base_max_step,
                max_cross_px=base_max_cross, max_angle_deg=float(max_angle_deg), max_abs_x=max_abs_x, max_abs_y=max_abs_y,
                inner_margin_ratio=self.config.inner_margin_ratio, zero_ncc_dup_thresh=self.config.zero_ncc_dup_thresh,
                min_overlap_ncc=float(min_overlap_ncc), use_irls=(unwarp_sp is not None),
                refine_affine_6dof=(unwarp_sp is not None), tile_valid_mask=tile_vm, dyn_masks=dyn_masks, player_masks=player_masks,
            )
            self.last_stitch_rejections, self.last_rigid_edges = rejections, edge_stats
            pano, shifted_mats, min_x, min_y = blend_rigid_tiles(
                strips, used_indices, raw_mats, dyn_masks, player_masks, max_canvas_w=cw_cap, max_canvas_h=ch_cap, tile_valid_mask=tile_vm,
            )
            ch, cw = pano.shape[:2]
            rigid_meta = {
                "stitch_mode": "rigid_3dof", "valid_edge_count": len(edge_stats),
                "tile_transforms": {str(i): [[round(float(v), 6) for v in row] for row in m.tolist()] for i, m in zip(used_indices, shifted_mats)},
                **({"unwarp": unwarp_sp.to_dict()} if unwarp_sp is not None else {}),
            }
        else:
            max_chord = math.hypot(tw, th) * 0.90
            if grid_coords is not None and shifts is None and len(strips) >= 2:
                used_indices, positions, rejections = solve_tile_positions_graph(
                    strips, estimate_fn=self.estimate_tile_shift, expected_signs=expected_signs,
                    grid_coords=grid_coords, min_step_px=base_min_step, max_step_px=base_max_step,
                    max_cross_px=base_max_cross, max_abs_x=max_abs_x, max_abs_y=max_abs_y,
                    inner_margin_ratio=self.config.inner_margin_ratio, zero_ncc_dup_thresh=self.config.zero_ncc_dup_thresh,
                )
            else:
                positions, used_indices, rejections = [(0.0, 0.0)], [0], []
                cur_x, cur_y = 0.0, 0.0
                for idx in range(1, len(strips)):
                    prev_i = used_indices[-1]
                    if shifts is not None and (idx - 1) < len(shifts):
                        bg_dx, bg_dy = float(shifts[idx - 1][0]) * self.scale, float(shifts[idx - 1][1]) * self.scale
                        ok_s, conf_s, reason_s = True, 1.0, "explicit"
                    else:
                        span_steps = idx - prev_i
                        exp_s: tuple[int, int] | None = None
                        if expected_signs is not None and (idx - 1) < len(expected_signs):
                            if span_steps == 1:
                                exp_s = expected_signs[prev_i]
                            else:
                                edges = expected_signs[prev_i:idx]
                                if all(e is not None for e in edges):
                                    sx_c = int(np.sign(sum(int(e[0]) for e in edges if e is not None)))
                                    sy_c = int(np.sign(sum(int(e[1]) for e in edges if e is not None)))
                                    exp_s = None if (sx_c == 0 and sy_c == 0) else (sx_c, sy_c)
                        step_max = base_max_step if span_steps == 1 else min(max_chord, base_max_step * span_steps)
                        cross_max = base_max_cross if span_steps == 1 else min(max_chord, base_max_cross * span_steps)
                        ok_s, bg_dx, bg_dy, conf_s, reason_s = self.estimate_tile_shift(
                            strips[prev_i], strips[idx], expected_sign=exp_s, min_step_px=base_min_step,
                            max_step_px=step_max, max_cross_px=cross_max, inner_margin_ratio=self.config.inner_margin_ratio,
                            zero_ncc_dup_thresh=self.config.zero_ncc_dup_thresh, return_reason=True,
                        )
                    if not ok_s:
                        rejections.append((idx, reason_s, round(float(conf_s), 3)))
                        continue
                    step_x, step_y = -bg_dx, -bg_dy
                    if math.hypot(step_x, step_y) < 2.0:
                        rejections.append((idx, "tiny_step", round(float(conf_s), 3)))
                        continue
                    nxt_x, nxt_y = cur_x + step_x, cur_y + step_y
                    if abs(nxt_x) > max_abs_x or abs(nxt_y) > max_abs_y:
                        rejections.append((idx, "canvas_bound", round(float(conf_s), 3)))
                        continue
                    cur_x, cur_y = nxt_x, nxt_y
                    positions.append((cur_x, cur_y))
                    used_indices.append(idx)
            self.last_stitch_rejections = rejections
            pano, min_x, min_y = blend_translation_tiles(
                strips, used_indices, positions, dyn_masks, player_masks, max_canvas_w=cw_cap, max_canvas_h=ch_cap,
            )
            ch, cw = pano.shape[:2]
        west_x, east_x, pier_x = detect_pano_coast_bounds(pano)
        meta: dict[str, Any] = {
            "version": PANO_SCHEMA_VERSION, "coord_frame": "north_up_pano_px",
            "origin_px": [round(float(-min_x), 2) + 0.0, round(float(-min_y), 2) + 0.0],
            "viewport_roi": list(self.viewport_roi), "scale": self.scale,
            "viewport_roi_ref": list(self._ref_viewport_roi),
            "capture_horizontal_scale": round(float(self.horizontal_scale), 4),
            "tile_w": int(tw), "tile_h": int(th), "canvas_w": int(cw), "canvas_h": int(ch),
            "west_x": round(float(west_x), 2), "east_x": round(float(east_x), 2),
            "pier_x": round(float(pier_x), 2) if pier_x is not None else None,
            "walkable_bounds": [round(float(west_x), 2), 0.0, round(float(east_x), 2), float(ch)],
            "landmarks": {
                "west_end": [round(float(west_x), 2), round(float(ch) * 0.5, 2)],
                "east_end": [round(float(east_x), 2), round(float(ch) * 0.5, 2)],
                **({"south_pier": [round(float(pier_x), 2), round(float(ch) * 0.5, 2)]} if pier_x is not None else {}),
            },
            "grid_resolution_px": None,
            "zoom": str(zoom), "tile_count": len(used_indices),
            "raw_tile_count": len(frames), "rejected_count": len(rejections),
            "rejections": [[int(i), str(r), float(c)] for i, r, c in rejections[:10]],
            "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            **rigid_meta,
        }
        if extra_meta:
            meta.update(extra_meta)
        self._set_pano_images(pano)
        self.meta = meta
        return (pano, meta)

    def save(self, pano: Frame | None = None, meta: dict[str, Any] | None = None) -> bool:
        """持久化全景 PNG 与 JSON 元数据（UTF-8 无 BOM，兼容中文路径）。"""
        img = self.pano_bgr if pano is None else pano
        md = self.meta if meta is None else meta
        if img is None or getattr(img, "size", 0) == 0 or not md:
            return False
        try:
            ok, enc = cv2.imencode(".png", img)
            if not ok or enc is None:
                return False
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.png_path.write_bytes(enc.tobytes())
            self.meta_path.write_text(json.dumps(md, ensure_ascii=False, indent=2), encoding="utf-8")
            self._set_pano_images(img)
            self.meta = dict(md)
            return True
        except (OSError, cv2.error, ValueError):
            return False

    def load(self, *, reject_collapsed: bool = True) -> bool:
        """加载本地全景缓存；默认拒绝 `is_collapsed()` 叠糊旧缓存以触发真机自动重建。"""
        if not self.png_path.is_file() or not self.meta_path.is_file():
            return False
        try:
            md = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if int(md.get("version", 0)) != PANO_SCHEMA_VERSION:
                return False
            if reject_collapsed and self.is_collapsed(md):
                self.pano_bgr = self.pano_gray = self._pano_hp = None
                self.meta = {}
                return False
            img = cv2.imdecode(np.frombuffer(self.png_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return False
            self.restore_geometry(md)
            self.scale = float(md.get("scale", self.scale))
            self._set_pano_images(img)
            self.meta = md
            return self.ready
        except (OSError, cv2.error, ValueError, TypeError):
            return False

    def effective_strip_scale(self) -> tuple[float, float]:
        """返回原始 1280×720 裁切条到当前缓存全景图的 `(sx, sy)` 缩放比（兼容 `flat_rectified` 高清拉正图）。"""
        base = float(self.scale)
        cg = self.meta.get("chunk_grid") if isinstance(self.meta, dict) else None
        if self.meta.get("flat_rectified") and isinstance(cg, dict) and self.pano_gray is not None:
            cw = float(cg.get("chunk_width_px") or 0.0)
            ch = float(cg.get("chunk_height_px") or 0.0)
            cx = int(cg.get("chunks_x") or 0)
            cy = int(cg.get("chunks_y") or 0)
            if cw > 10.0 and ch > 10.0 and cx > 0 and cy > 0:
                ph, pw = self.pano_gray.shape[:2]
                # WASD 平面拼接的 chunk_width_px / chunk_height_px 已在 scale=1.0 原画幅上测量，
                # 不受 ISLAND_2D_CONFIG 默认 0.5 的历史 scale 影响。
                wasd_1x = self.meta.get("stitch_mode") == "flat_wasd_rows" or self.meta.get("scale") is None
                eff_base = 1.0 if wasd_1x else base
                sx = (float(pw) / float(cx)) / cw
                sy = (float(ph) / float(cy)) / ch
                if 0.25 <= sx <= 4.0 and 0.25 <= sy <= 4.0:
                    return (eff_base * sx, eff_base * sy)
        return (base, base)

    @overload
    def _prep_strip_scaled(
        self, frame: Frame, tile_preprocessor: Callable[[Frame], Frame] | None = None, *, return_mask: Literal[True],
    ) -> tuple[Frame, MaskBool | None]: ...

    @overload
    def _prep_strip_scaled(
        self, frame: Frame, tile_preprocessor: Callable[[Frame], Frame] | None = None, *, return_mask: Literal[False] = False,
    ) -> Frame: ...

    def _prep_strip_scaled(
        self, frame: Frame, tile_preprocessor: Callable[[Frame], Frame] | None = None, *, return_mask: bool = False,
    ) -> Frame | tuple[Frame, MaskBool | None]:
        strip, q_vm = self.crop_map_strip(frame), None
        if (sp := coerce_unwarp_spec(self.meta.get("unwarp"))) is not None:
            strip, q_vm = unwarp_spherical_strip(strip, self.viewport_roi, sp, return_mask=True)
        if tile_preprocessor is not None:
            strip = tile_preprocessor(strip)
            if q_vm is not None and q_vm.shape[:2] != strip.shape[:2]:
                q_vm = None
        sx, sy = self.effective_strip_scale()
        tw, th = max(16, int(round(strip.shape[1] * sx))), max(16, int(round(strip.shape[0] * sy)))
        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
            interp = cv2.INTER_LINEAR if (sx > 1.0 or sy > 1.0) else cv2.INTER_AREA
            strip = cv2.resize(strip, (tw, th), interpolation=interp)
            if q_vm is not None:
                q_vm = cv2.resize(q_vm.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        return (strip, q_vm) if return_mask else strip

    def match_frame_transform(
        self, frame: Frame, *, min_conf: float = 0.45, max_angle_deg: float | None = None,
        tile_preprocessor: Callable[[Frame], Frame] | None = None,
        player_mask_fn: Callable[[Frame], Frame | None] | None = None,
        hint_xy: tuple[float, float] | None = None, hint_yaw_deg: float | None = None,
    ) -> tuple[bool, Frame, float]:
        """单帧匹配当前地图视口，返回 `(matched, M_2x3_strip_to_pano, confidence)`；`hint_xy` 走 ±680px/±3° 局部窗限搜峰，峰弱则无损回退全图 ±14° 粗到精。"""
        eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        if not self.ready or self.pano_gray is None or frame is None or getattr(frame, "size", 0) == 0:
            return (False, eye, 0.0)
        eff_ang = 14.0 if (max_angle_deg is None and self.meta.get("stitch_mode") == "rigid_3dof") else float(max_angle_deg or 0.0)
        strip_s, q_vm = self._prep_strip_scaled(frame, tile_preprocessor, return_mask=True)
        if eff_ang > 0.0:
            pano_hp = self._get_pano_hp()
            if pano_hp is None:
                return (False, eye, 0.0)
            return match_frame_rigid_to_pano(
                self.pano_gray, pano_hp, strip_s, player_mask_fn=player_mask_fn, query_valid_mask=q_vm,
                min_conf=min_conf, max_angle_deg=eff_ang, hint_xy=hint_xy, hint_yaw_deg=hint_yaw_deg)
        ok, vx, vy, conf = self._match_frame_translation(strip_s, min_conf=min_conf, player_mask_fn=player_mask_fn)
        if not ok:
            return (False, eye, conf)
        return (True, np.array([[1.0, 0.0, float(vx)], [0.0, 1.0, float(vy)]], dtype=np.float64), conf)

    def _match_frame_translation(
        self, strip_s: Frame, *, min_conf: float, player_mask_fn: Callable[[Frame], Frame | None] | None,
    ) -> tuple[bool, float, float, float]:
        assert self.pano_gray is not None
        gray = _to_gray(strip_s)
        th, tw = gray.shape[:2]
        ph, pw = self.pano_gray.shape[:2]
        ox, oy = (int(tw * 0.12) if (pw >= tw and tw >= 48) else 0), (int(th * 0.10) if (ph >= th and th >= 40) else 0)
        sub_w, sub_h = tw - 2 * ox, th - 2 * oy
        if sub_h > ph or sub_w > pw:
            sub_h, sub_w = min(ph, max(16, int(th * 0.72))), min(pw, max(16, int(tw * 0.72)))
            oy, ox = (th - sub_h) // 2, (tw - sub_w) // 2
        if sub_h > ph or sub_w > pw or sub_h < 8 or sub_w < 8:
            return (False, 0.0, 0.0, 0.0)
        best_conf, best_xy = -1.0, (0.0, 0.0)
        ds = 0.5 if max(ph, pw) > 3600 else 1.0
        if (pano_hp := self._get_pano_hp()) is not None:
            q_hp = _highpass_map_feature(gray, as_uint8=False)
            if strip_s.ndim == 3 and np.any(dyn := _dynamic_label_mask(strip_s)):
                q_hp = np.where(dyn, 0.0, q_hp)
            if player_mask_fn is not None and (pm := player_mask_fn(strip_s)) is not None and getattr(pm, "shape", None) is not None and pm.shape[:2] == q_hp.shape[:2]:
                q_hp = np.where(np.asarray(pm) > 0, 0.0, q_hp)
            tpl_hp = q_hp[oy : oy + sub_h, ox : ox + sub_w]
            if float(np.std(tpl_hp)) >= 0.05:
                p_src = cv2.resize(pano_hp, (max(8, int(pw * ds)), max(8, int(ph * ds))), interpolation=cv2.INTER_AREA) if ds < 1.0 else pano_hp
                t_src = cv2.resize(tpl_hp, (max(8, int(sub_w * ds)), max(8, int(sub_h * ds))), interpolation=cv2.INTER_AREA) if ds < 1.0 else tpl_hp
                if t_src.shape[0] <= p_src.shape[0] and t_src.shape[1] <= p_src.shape[1]:
                    r_hp = cv2.matchTemplate(p_src, t_src, cv2.TM_CCOEFF_NORMED)
                    _, mv_hp, _, ml_hp = cv2.minMaxLoc(np.where(np.isfinite(r_hp), r_hp, -1.0))
                    if math.isfinite(float(mv_hp)):
                        best_conf, best_xy = float(mv_hp), (float(ml_hp[0] / ds - ox), float(ml_hp[1] / ds - oy))
        if estimate_vignette_ratio(gray) < 1.55:
            tpl_raw = gray[oy : oy + sub_h, ox : ox + sub_w]
            if float(np.std(tpl_raw)) >= 1.0:
                p_raw = cv2.resize(self.pano_gray, (max(8, int(pw * ds)), max(8, int(ph * ds))), interpolation=cv2.INTER_AREA) if ds < 1.0 else self.pano_gray
                t_raw = cv2.resize(tpl_raw, (max(8, int(sub_w * ds)), max(8, int(sub_h * ds))), interpolation=cv2.INTER_AREA) if ds < 1.0 else tpl_raw
                if t_raw.shape[0] <= p_raw.shape[0] and t_raw.shape[1] <= p_raw.shape[1]:
                    r_raw = cv2.matchTemplate(p_raw, t_raw, cv2.TM_CCOEFF_NORMED)
                    _, mv_raw, _, ml_raw = cv2.minMaxLoc(np.where(np.isfinite(r_raw), r_raw, -1.0))
                    if math.isfinite(float(mv_raw)) and float(mv_raw) > best_conf:
                        best_conf, best_xy = float(mv_raw), (float(ml_raw[0] / ds - ox), float(ml_raw[1] / ds - oy))
        if not math.isfinite(best_conf) or best_conf < float(min_conf):
            return (False, 0.0, 0.0, max(0.0, best_conf) if math.isfinite(best_conf) else 0.0)
        return (True, best_xy[0], best_xy[1], float(min(1.0, best_conf)))

    def match_frame(
        self, frame: Frame, *, min_conf: float = 0.45, max_angle_deg: float | None = None,
        tile_preprocessor: Callable[[Frame], Frame] | None = None,
        player_mask_fn: Callable[[Frame], Frame | None] | None = None,
    ) -> tuple[bool, float, float, float]:
        """在缓存全景图中单帧匹配当前地图视口，返回 `(matched, vp_x, vp_y, confidence)`。"""
        if not self.ready or self.pano_gray is None or frame is None or getattr(frame, "size", 0) == 0:
            return (False, 0.0, 0.0, 0.0)
        eff_ang = 14.0 if (max_angle_deg is None and self.meta.get("stitch_mode") == "rigid_3dof") else float(max_angle_deg or 0.0)
        strip_s = self._prep_strip_scaled(frame, tile_preprocessor)
        if eff_ang <= 0.0:
            return self._match_frame_translation(strip_s, min_conf=min_conf, player_mask_fn=player_mask_fn)
        ok, mat, conf = self.match_frame_transform(
            frame, min_conf=min_conf, max_angle_deg=eff_ang,
            tile_preprocessor=tile_preprocessor, player_mask_fn=player_mask_fn,
        )
        if not ok:
            return (False, 0.0, 0.0, conf)
        th, tw = strip_s.shape[:2]
        cx, cy = tw * 0.5, th * 0.5
        return (True, float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2]) - cx, float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2]) - cy, conf)

    def match_viewport(self, frame: Frame, *, min_conf: float = 0.45) -> tuple[bool, float, float, float]:
        """`match_frame` 兼容别名。"""
        return self.match_frame(frame, min_conf=min_conf)

    def frame_xy_to_pano_xy(self, frame_x: float, frame_y: float, vp_x: float, vp_y: float = 0.0) -> tuple[float, float]:
        """将 1280×720 地图帧内 2D 像素坐标换算到正北全景坐标系。"""
        return (
            float(vp_x) + (float(frame_x) - float(self.viewport_roi[0])) * self.scale,
            float(vp_y) + (float(frame_y) - float(self.viewport_roi[1])) * self.scale,
        )

    def pano_xy_to_frame_xy(self, pano_x: float, pano_y: float, vp_x: float, vp_y: float = 0.0) -> tuple[float, float]:
        """将正北全景 2D 坐标反算为当前 1280×720 地图视口像素坐标。"""
        inv_s = 1.0 / max(1e-4, self.scale)
        return (
            float(self.viewport_roi[0]) + (float(pano_x) - float(vp_x)) * inv_s,
            float(self.viewport_roi[1]) + (float(pano_y) - float(vp_y)) * inv_s,
        )

    def pano_x_to_t(self, pano_x: float) -> float | None:
        """将全景 X 坐标投影到归一化东西滩位 `t ∈ [0.0, 1.0]`（0=西端，1=东端）。"""
        if not self.ready:
            return None
        west_x, east_x = float(self.meta["west_x"]), float(self.meta["east_x"])
        return float(max(0.0, min(1.0, (float(pano_x) - west_x) / (east_x - west_x)))) if (east_x - west_x) > 10.0 else None

    def t_to_pano_x(self, t: float) -> float | None:
        """将归一化东西滩位 `t ∈ [0.0, 1.0]` 反算为全景 X 坐标。"""
        if not self.ready:
            return None
        west_x, east_x = float(self.meta["west_x"]), float(self.meta["east_x"])
        return float(west_x + max(0.0, min(1.0, float(t))) * (east_x - west_x)) if east_x > west_x + 10.0 else None

    def frame_x_to_t(self, frame_x: float, vp_x: float) -> float | None:
        return self.pano_x_to_t(self.frame_xy_to_pano_xy(frame_x, 0.0, vp_x, 0.0)[0])

    @property
    def pier_t(self) -> float | None:
        if not self.ready or self.meta.get("pier_x") is None:
            return None
        return self.pano_x_to_t(float(self.meta["pier_x"]))

    def suggested_single_drag_for_t(self, vp_x: float, target_t: float) -> tuple[int, int, int, int] | None:
        """若目标滩位 `target_t` 落在当前视口安全区外，返回单次水平拖拽 `(x1, y1, x2, y2)`。"""
        if not self.ready:
            return None
        west_x, east_x = float(self.meta["west_x"]), float(self.meta["east_x"])
        tile_w = float(self.meta.get("tile_w", self.viewport_roi[2] * self.scale))
        delta_pano = (west_x + max(0.0, min(1.0, float(target_t))) * (east_x - west_x)) - (float(vp_x) + tile_w * 0.5)
        if abs(delta_pano) <= tile_w * 0.34:
            return None
        delta_screen = int(max(-760, min(760, round(delta_pano / max(0.2, self.scale)))))
        hs = self.horizontal_scale
        if hs < 0.999:
            delta_screen = int(round(delta_screen * hs))
            x_hi = int(round(640 + 380 * hs))
            x_lo = int(round(640 - 380 * hs))
            return (x_hi, 290, max(x_lo, x_hi - delta_screen), 290) if delta_screen > 0 else (x_lo, 290, min(x_hi, x_lo - delta_screen), 290)
        return (1020, 290, max(220, 1020 - delta_screen), 290) if delta_screen > 0 else (260, 290, min(1060, 260 - delta_screen), 290)

    @staticmethod
    def detect_offscreen_player_side(
        runtime: Any,
        map_frame: Frame,
        *,
        player_name: str | None = None,
        allow_vertical: bool = True,
    ) -> _OffscreenDir | None:
        """检测 `M` 地图边缘离屏玩家方向标签（支持 `west`/`east`/`north`/`south`）。"""
        target = "".join(str(player_name or "").split())
        ocr_fn = getattr(runtime, "ocr", None)
        if len(target) < 1 or not callable(ocr_fn) or map_frame is None or getattr(map_frame, "size", 0) == 0:
            return None
        lead = target[0]
        h, w = map_frame.shape[:2]
        sx, sy = 1280.0 / float(max(1, w)), 720.0 / float(max(1, h))
        hs = horizontal_scale_of(runtime)
        roi = (0, 55, 1280, 445) if allow_vertical else (0, 80, 1280, 410)
        try:
            hits = ocr_fn(roi=roi, frame=map_frame) or ()
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            return None
        for hit in hits:
            txt = "".join(str(getattr(hit, "text", "") or "").split())
            if not txt or (lead not in txt and target not in txt):
                continue
            pt = _ocr_hit_center(hit)
            if pt is None:
                continue
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            if cx <= float(hud_x(72, hs)):
                return "west"
            if cx >= float(hud_x(1208, hs)):
                return "east"
            if allow_vertical:
                if cy <= 96.0 or (cy <= 112.0 and any(ch in txt for ch in ("▲", "△", "↑"))):
                    return "north"
                if cy >= 468.0 or (cy >= 455.0 and any(ch in txt for ch in ("▼", "▽", "↓"))):
                    return "south"
        return None

    def locate_pose(
        self, frame: Frame, *, player_frame_xy: tuple[float, float] | None = None,
        runtime: Any | None = None, player_name: str | None = None,
        min_conf: float = 0.45, mode_hint: str = "pano",
    ) -> MapPose:
        """输出统一 `MapPose`（含 2D `north_up_pano_px`、东西滩位 `t` 与离屏方向）。"""
        matched, vp_x, vp_y, conf = self.match_frame(frame, min_conf=min_conf)
        off_dir = (
            self.detect_offscreen_player_side(runtime, frame, player_name=player_name)
            if (player_frame_xy is None and runtime is not None and player_name)
            else None
        )
        if not matched:
            return MapPose(zone=self.config.zone, confidence=float(conf), offscreen_dir=off_dir, mode="null")
        if player_frame_xy is not None:
            px, py = self.frame_xy_to_pano_xy(player_frame_xy[0], player_frame_xy[1], vp_x, vp_y)
            return MapPose(x=round(px, 2), y=round(py, 2), t=self.pano_x_to_t(px), zone=self.config.zone, confidence=float(conf), mode=mode_hint)
        return MapPose(zone=self.config.zone, confidence=float(conf), offscreen_dir=off_dir, mode="pano")

    def _is_strip_unchanged(self, a: Frame, b: Frame) -> bool:
        ga, gb = _to_gray(self.crop_map_strip(a)), _to_gray(self.crop_map_strip(b))
        if float(np.mean(cv2.absdiff(ga, gb))) < 1.5:
            return True
        ha, wa = ga.shape[:2]
        mx, my = max(2, int(wa * self.config.inner_margin_ratio)), max(2, int(ha * 0.12))
        if (wa - 2 * mx) < 20 or (ha - 2 * my) < 20:
            return False
        hpa, hpb = _highpass_map_feature(ga, as_uint8=False), _highpass_map_feature(gb, as_uint8=False)
        pa_in, pb_in = hpa[my : ha - my, mx : wa - mx], hpb[my : ha - my, mx : wa - mx]
        # 纯色 + 强暗角残差曲率（std < 0.18）在不同亮度帧间也会出现高 NCC，禁止误判为未移动。
        if float(np.std(pa_in)) < 0.18 or float(np.std(pb_in)) < 0.18:
            return False
        return _ncc_2d(pa_in, pb_in) >= self.config.zero_ncc_dup_thresh

    def _maybe_zoom_out(self, runtime: Any, cur: Frame, still_open: Callable[[Frame], bool], normalize_zoom: bool) -> Frame | None:
        if not normalize_zoom or not callable(getattr(runtime, "click", None)):
            return cur
        for _ in range(2):
            if runtime.stopped:
                return None
            click_hud(runtime, MAP_ZOOM_OUT_PT[0], MAP_ZOOM_OUT_PT[1], post_delay=0.22)
        nxt = runtime.capture()
        return nxt if still_open(nxt) else cur

    def _swipe_to_edge(self, runtime: Any, cur: Frame, coords: tuple[int, int, int, int], steps: int, still_open: Callable[[Frame], bool]) -> Frame | None:
        for _ in range(steps):
            if runtime.stopped:
                return None
            runtime.swipe(*coords, duration_ms=320, post_delay=0.28)
            nxt = runtime.capture()
            if not still_open(nxt):
                return None
            if self._is_strip_unchanged(cur, nxt):
                return nxt
            cur = nxt
        return cur

    def build_from_open_map(
        self, runtime: Any, initial_frame: Frame, *,
        is_map_visible_fn: Callable[[Frame], bool] | None = None, normalize_zoom: bool = False,
    ) -> bool:
        """在已打开的 `M` 地图上执行下拉南海岸 + 西→东步进扫图（注入 `(+1, 0)` 先验），拼接并落盘。"""
        if not callable(getattr(runtime, "swipe", None)) or initial_frame is None or runtime.stopped:
            return False
        self.bind_horizontal_scale(horizontal_scale_of(runtime))
        hs = self.horizontal_scale
        still_open = (lambda _fr: True) if is_map_visible_fn is None else (lambda fr: bool(is_map_visible_fn(fr)))
        cur = self._maybe_zoom_out(runtime, initial_frame, still_open, normalize_zoom)
        if cur is None:
            return False
        cur = self._swipe_to_edge(runtime, cur, (640, 480, 640, 110), 2, still_open)
        if cur is None:
            return False
        cur = self._swipe_to_edge(runtime, cur, scale_swipe_x((260, 290, 980, 290), hs), 3, still_open)
        if cur is None:
            return False

        tiles, signs = [cur], []
        step_swipe = scale_swipe_x((960, 290, 380, 290), hs)
        for _ in range(5):
            if runtime.stopped:
                break
            runtime.swipe(*step_swipe, duration_ms=320, post_delay=0.28)
            nxt = runtime.capture()
            if not still_open(nxt) or self._is_strip_unchanged(cur, nxt):
                break
            tiles.append(nxt)
            signs.append((1, 0))
            cur = nxt

        pano, meta = self.stitch_tiles(tiles, expected_signs=signs, zoom="min" if normalize_zoom else "default")
        if self.is_collapsed(meta):
            if callable(log_fn := getattr(runtime, "log", None)):
                log_fn("M 地图全景拼接检测到叠糊退化，已放弃写入损坏缓存。", detail=True)
            return False
        return self.save(pano, meta)

    def build_2d_grid_from_open_map(
        self, runtime: Any, initial_frame: Frame,
        *, rows: int = 3, cols: int = 4, anchor_nw: bool = True,
        h_swipe_px: int = 340, v_swipe_px: int = 160,
        is_map_visible_fn: Callable[[Frame], bool] | None = None, normalize_zoom: bool = False,
        tile_preprocessor: Callable[[Frame], Frame] | None = None,
        player_mask_fn: Callable[[Frame], Frame | None] | None = None,
        rigid_mode: bool = False, max_angle_deg: float = 10.5, min_overlap_ncc: float = 0.38,
        auto_expand: bool = False, max_expand_rows: int = 12, max_expand_cols: int = 8, spherical_unwarp: Any = None,
    ) -> bool:
        """多行蛇形 2D 全岛全景拖扫拼接（居中保守步长 + 2D 多父节点图配准；`auto_expand=True` 扫至四边见海或尽头）。"""
        if not callable(getattr(runtime, "swipe", None)) or initial_frame is None or runtime.stopped or rows < 1 or cols < 1:
            return False
        self.bind_horizontal_scale(horizontal_scale_of(runtime))
        hs = self.horizontal_scale
        still_open = (lambda _fr: True) if is_map_visible_fn is None else (lambda fr: bool(is_map_visible_fn(fr)))
        cur = self._maybe_zoom_out(runtime, initial_frame, still_open, normalize_zoom)
        if cur is None:
            return False
        if anchor_nw:
            for coords in ((640, 140, 640, 440), (260, 290, 980, 290)):
                cur = self._swipe_to_edge(runtime, cur, scale_swipe_x(coords, hs), 3, still_open)
                if cur is None:
                    return False

        half_h, half_v = max(40, min(420, int(h_swipe_px) // 2)), max(30, min(180, int(v_swipe_px) // 2))
        if hs < 0.999:
            # 归一化帧横向压缩 hs：参考像素位移不变需把水平拖拽步长同步乘 hs。
            half_h = max(20, int(round(half_h * hs)))
        if auto_expand:
            tiles, signs, grid_coords, eff_rows, eff_cols, expanded, south_reason = sweep_2d_grid_adaptive(
                runtime, cur, rows=rows, cols=cols, anchor_nw=anchor_nw, half_h=half_h, half_v=half_v,
                max_rows=max_expand_rows, max_cols=max_expand_cols,
                crop_fn=self.crop_map_strip, still_open=still_open, unchanged_fn=self._is_strip_unchanged,
            )
        else:
            tiles, signs, grid_coords = [cur], [], [(0, 0)]
            cur_r, cur_c, map_aborted = 0, 0, False
            for r_idx in range(rows):
                going_east = (r_idx % 2) == 0
                h_swipe = (640 + half_h, 290, 640 - half_h, 290) if going_east else (640 - half_h, 290, 640 + half_h, 290)
                h_sign = (1, 0) if going_east else (-1, 0)
                for _ in range(cols - 1):
                    if runtime.stopped:
                        map_aborted = True
                        break
                    runtime.swipe(*h_swipe, duration_ms=320, post_delay=0.28)
                    nxt = runtime.capture()
                    if not still_open(nxt):
                        map_aborted = True
                        break
                    if self._is_strip_unchanged(cur, nxt):
                        break
                    cur_c += 1 if going_east else -1
                    tiles.append(nxt); signs.append(h_sign); grid_coords.append((cur_r, cur_c)); cur = nxt
                if map_aborted or runtime.stopped:
                    break
                if r_idx + 1 < rows:
                    runtime.swipe(640, 290 + half_v, 640, 290 - half_v, duration_ms=320, post_delay=0.28)
                    nxt = runtime.capture()
                    if not still_open(nxt) or self._is_strip_unchanged(cur, nxt):
                        break
                    cur_r += 1
                    tiles.append(nxt); signs.append((0, 1)); grid_coords.append((cur_r, cur_c)); cur = nxt
            eff_rows, eff_cols, expanded, south_reason = int(rows), int(cols), 0, "fixed_grid"

        border_ratios = compute_outer_border_land_ratios(tiles, grid_coords, self.crop_map_strip)
        extra = {
            "layout": "2d_grid", "grid_rows": eff_rows, "grid_cols": eff_cols,
            "expanded_tiles": expanded, "border_land_ratios": border_ratios, "south_stop_reason": south_reason,
        }
        if hs < 0.999:
            extra["capture_horizontal_scale"] = round(hs, 4)
        if callable(log_fn := getattr(runtime, "log", None)):
            log_fn(f"已扫完 {len(tiles)} 块（{eff_rows}×{eff_cols}），正在拼接全岛全景，请稍候…")
        pano, meta = self.stitch_tiles(
            tiles, expected_signs=signs, grid_coords=grid_coords, zoom="min" if normalize_zoom else "default",
            extra_meta=extra, tile_preprocessor=tile_preprocessor, player_mask_fn=player_mask_fn,
            rigid_mode=rigid_mode, max_angle_deg=max_angle_deg, min_overlap_ncc=min_overlap_ncc, spherical_unwarp=spherical_unwarp,
        )
        return False if self.is_collapsed(meta) else self.save(pano, meta)


class SouthCoastPanoramaCache(IslandPanoramaCache):
    """南海岸 1D 全景缓存兼容封装（继承 `IslandPanoramaCache`，保留全部原有签名与 v1 schema）。"""

    def __init__(
        self, cache_dir: Path | str | None = None, *,
        viewport_roi: tuple[int, int, int, int] = PANO_VIEWPORT_ROI, scale: float = 0.5,
    ) -> None:
        super().__init__(cache_dir=cache_dir, config=SOUTH_COAST_CONFIG, viewport_roi=viewport_roi, scale=scale)

    @staticmethod
    def detect_offscreen_player_side(
        runtime: Any, map_frame: Frame, *, player_name: str | None = None, allow_vertical: bool = False,
    ) -> _OffscreenDir | None:
        """默认仅检测南海岸 `west`/`east` 离屏标签以保持既有语义兼容；传 `allow_vertical=True` 支持四向。"""
        return IslandPanoramaCache.detect_offscreen_player_side(runtime, map_frame, player_name=player_name, allow_vertical=allow_vertical)


class NullMapLocator:
    """无地图降级定位器（如星海航行岛），满足 `MapLocator` Protocol。"""

    def __init__(self, *, zone: str = "star_sea") -> None:
        self.zone = str(zone)

    def locate(self, frame: Any, *, runtime: Any | None = None) -> MapPose:
        del frame, runtime
        return MapPose(zone=self.zone, mode="null", confidence=0.0)


class PanoramaMapLocator:
    """基于 `IslandPanoramaCache` 的统一 `MapLocator` 实现（星海岛自动降级 `NullMapLocator`）。"""

    def __init__(
        self,
        cache: IslandPanoramaCache,
        *,
        player_xy_fn: Callable[[Any, Any | None], tuple[float, float] | None] | None = None,
        player_name: str | None = None,
        star_sea_check_fn: Callable[[Any], bool] | None = None,
        min_conf: float = 0.45,
        mode_hint: str = "pano",
    ) -> None:
        self.cache = cache
        self._player_xy_fn = player_xy_fn
        self.player_name = player_name
        self._star_sea_check_fn = star_sea_check_fn
        self.min_conf = float(min_conf)
        self.mode_hint = str(mode_hint)
        self._null_locator = NullMapLocator(zone="star_sea")

    def locate(self, frame: Any, *, runtime: Any | None = None) -> MapPose:
        if frame is None or getattr(frame, "size", 0) == 0:
            return MapPose(zone=self.cache.config.zone, mode="null", confidence=0.0)
        if self._star_sea_check_fn is not None and bool(self._star_sea_check_fn(frame)):
            return self._null_locator.locate(frame, runtime=runtime)
        pxy = self._player_xy_fn(frame, runtime) if self._player_xy_fn is not None else None
        return self.cache.locate_pose(
            frame, player_frame_xy=pxy, runtime=runtime, player_name=self.player_name,
            min_conf=self.min_conf, mode_hint=self.mode_hint,
        )


__all__ = [
    "ISLAND_2D_CONFIG", "IslandPanoramaCache", "MAP_ZOOM_OUT_PT", "NullMapLocator",
    "PANO_SCHEMA_VERSION", "PANO_VIEWPORT_ROI", "PanoramaConfig", "PanoramaMapLocator",
    "SOUTH_COAST_CONFIG", "SouthCoastPanoramaCache", "default_pano_cache_dir",
    "detect_pano_coast_bounds", "estimate_bg_shift_robust", "estimate_vignette_ratio",
]
