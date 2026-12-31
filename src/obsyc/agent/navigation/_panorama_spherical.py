"""球面星球针孔逆投影展平、全局 Huber SE(2) IRLS 闭环平差与 6-DOF 仿射正则精配。

用于消除《星布谷地》球面大地图在 `1120×398` 视口下的纬度弯曲与 MST 单路径累积漂移：
- `unwarp_spherical_strip`：闭式球面+针孔逆投影 `cv2.remap`（`lru_cache` 缓存 LUT 与有效掩膜）；
- `project_frame_pt_to_unwarped`：解析光线-单位球求交（支持 `y=470..565` 裁剪条外南滩点，往返 `< 0.25px`）；
- `prune_rigid_graph_edges` / `optimize_rigid_pose_graph`：同向步长/转角先验剪枝 + Huber SE(2) IRLS 闭环平差（带桥边连通保护）；
- `refine_tiles_affine_6dof`：重叠非海高纹理块模板匹配 + Tikhonov 正则 6-DOF 精配（带缩放/剪切/转角/平移/NCC 越界自动回退刚体解）。
"""
from __future__ import annotations

from collections.abc import Buffer, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Literal, SupportsFloat, SupportsIndex, overload

import cv2
import numpy as np

from obsyc.agent.img_types import F32Array, Frame, MaskBool
from ._panorama_affine import _check_affine_bounds, refine_tiles_affine_6dof
from ._panorama_rigid import invert_rigid_2x3

DEFAULT_UNWARP_ROI: tuple[int, int, int, int] = (90, 72, 1120, 398)


@dataclass(frozen=True)
class SphericalUnwarpSpec:
    """球面星球+针孔相机逆投影标定参数（基于 `1280×720` 归一化坐标系，含 `y_stretch` 1:1 等距展开系数）。"""

    R_px: float = 3450.0
    phi0_deg: float = -40.0
    h_rel: float = 0.30
    cam_pitch_deg: float = 22.0
    cx: float = 640.0
    cy: float = 360.0
    y_stretch: float = 1.31
    model: str = "spherical_pinhole_v2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "R_px": round(float(self.R_px), 4),
            "phi0_deg": round(float(self.phi0_deg), 4),
            "h_rel": round(float(self.h_rel), 6),
            "cam_pitch_deg": round(float(self.cam_pitch_deg), 4),
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
            "y_stretch": round(float(self.y_stretch), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | SphericalUnwarpSpec | None) -> SphericalUnwarpSpec | None:
        if data is None:
            return None
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict) or not data:
            return None

        def number(value: object) -> float:
            if isinstance(value, (float, int, str, SupportsFloat, SupportsIndex, Buffer)):
                return float(value)
            raise TypeError(f"Invalid spherical unwarp parameter: {value!r}")

        r_raw = data.get("R_px", data.get("R", cls.R_px))
        # 向后兼容旧版 spherical_pinhole_v1 缓存（未存 y_stretch 时保持 1.0 不错位）。
        ys_raw = data.get("y_stretch", 1.0)
        return cls(
            R_px=number(r_raw),
            phi0_deg=number(data.get("phi0_deg", cls.phi0_deg)),
            h_rel=number(data.get("h_rel", cls.h_rel)),
            cam_pitch_deg=number(data.get("cam_pitch_deg", cls.cam_pitch_deg)),
            cx=number(data.get("cx", cls.cx)),
            cy=number(data.get("cy", cls.cy)),
            y_stretch=max(0.5, min(2.5, number(ys_raw))),
            model=str(data.get("model", cls.model)),
        )


def coerce_unwarp_spec(spec: SphericalUnwarpSpec | dict[str, Any] | bool | None) -> SphericalUnwarpSpec | None:
    """将 `None/False/True/dict/SphericalUnwarpSpec` 统一归一化为可选 `SphericalUnwarpSpec`。"""
    if spec is None or spec is False:
        return None
    if spec is True:
        return SphericalUnwarpSpec()
    return SphericalUnwarpSpec.from_dict(spec)


def _unwarp_constants(spec: SphericalUnwarpSpec) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    r_px = max(200.0, float(spec.R_px))
    phi0 = math.radians(float(spec.phi0_deg))
    h_rel = max(0.02, float(spec.h_rel))
    cp = math.radians(float(spec.cam_pitch_deg))
    cos_p, sin_p = math.cos(phi0), math.sin(phi0)
    cos_c, sin_c = math.cos(cp), math.sin(cp)
    f_px = r_px * h_rel * cos_c
    v_off = f_px * math.tan(cp)
    return (r_px, phi0, h_rel, cos_p, sin_p, cos_c, sin_c, f_px, v_off, float(spec.cx))


@lru_cache(maxsize=12)
def build_spherical_remap_lut(
    w: int,
    h: int,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec = SphericalUnwarpSpec(),
) -> tuple[F32Array, F32Array, MaskBool]:
    """构建并缓存 `(map_x, map_y, valid_mask)`，`INTER_CUBIC` 内缩 `1.5px` 杜绝黑边振铃。"""
    wi, hi = max(1, int(w)), max(1, int(h))
    y_st = max(0.5, min(2.5, float(spec.y_stretch)))
    out_h = max(1, int(round(hi * y_st)))
    rx, ry, rw, rh = (float(v) for v in viewport_roi)
    sx = rw / float(max(1, wi))
    sy = rh / float(max(1, hi))
    r_px, phi0, h_rel, cos_p, sin_p, cos_c, sin_c, f_px, v_off, cx = _unwarp_constants(spec)
    cy = float(spec.cy)

    xs = np.arange(wi, dtype=np.float64)[None, :] * sx + rx
    ys = (np.arange(out_h, dtype=np.float64)[:, None] / y_st) * sy + ry
    lon = (xs - cx) / max(1e-6, r_px * cos_p)
    lat = phi0 - (ys - cy) / r_px

    cos_lat, sin_lat = np.cos(lat), np.sin(lat)
    x_w = cos_lat * np.sin(lon)
    y_w = np.broadcast_to(sin_lat, x_w.shape)
    z_w = cos_lat * np.cos(lon)

    x_c0 = x_w
    y_c0 = -(y_w * cos_p - z_w * sin_p)
    z_c0 = y_w * sin_p + z_w * cos_p

    dx = x_c0
    dy = y_c0
    dz = (1.0 + h_rel) - z_c0
    y_p = dy * cos_c + dz * sin_c
    z_p = -dy * sin_c + dz * cos_c
    front = z_p > 1e-4
    z_safe = np.where(front, z_p, 1.0)

    u_src = f_px * (dx / z_safe)
    v_src = f_px * (y_p / z_safe) - v_off
    map_x = ((u_src + cx) - rx) / max(1e-6, sx)
    map_y = ((v_src * cos_c + cy) - ry) / max(1e-6, sy)

    margin = 1.5 if min(wi, hi) >= 12 else 0.5
    valid = (
        front
        & (map_x >= margin)
        & (map_x <= float(wi - 1) - margin)
        & (map_y >= margin)
        & (map_y <= float(hi - 1) - margin)
    )
    mx32 = np.where(front, map_x, -10.0).astype(np.float32)
    my32 = np.where(front, map_y, -10.0).astype(np.float32)
    mx32.setflags(write=False)
    my32.setflags(write=False)
    valid.setflags(write=False)
    return (mx32, my32, valid)


@overload
def unwarp_spherical_strip(
    strip_bgr: Frame,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec | dict[str, Any] | None = None,
    *,
    return_mask: Literal[True],
) -> tuple[Frame, MaskBool]: ...


@overload
def unwarp_spherical_strip(
    strip_bgr: Frame,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec | dict[str, Any] | None = None,
    *,
    return_mask: Literal[False] = False,
) -> Frame: ...


def unwarp_spherical_strip(
    strip_bgr: Frame,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec | dict[str, Any] | None = None,
    *,
    return_mask: bool = False,
) -> Frame | tuple[Frame, MaskBool]:
    """对裁剪地图条执行球面+针孔逆投影展平（`INTER_CUBIC` + 黑色常量边界）。"""
    sp = SphericalUnwarpSpec() if spec is None else coerce_unwarp_spec(spec)
    if sp is None or strip_bgr is None or getattr(strip_bgr, "size", 0) == 0:
        if return_mask:
            h, w = strip_bgr.shape[:2] if (strip_bgr is not None and strip_bgr.ndim >= 2) else (0, 0)
            return (strip_bgr, np.ones((h, w), dtype=bool))
        return strip_bgr
    h, w = strip_bgr.shape[:2]
    roi_t = (int(viewport_roi[0]), int(viewport_roi[1]), int(viewport_roi[2]), int(viewport_roi[3]))
    mx, my, valid = build_spherical_remap_lut(w, h, roi_t, sp)
    out = cv2.remap(
        strip_bgr, mx, my,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return (out, valid) if return_mask else out


def project_unwarped_pt_to_frame(
    ux: float,
    uy: float,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec = SphericalUnwarpSpec(),
) -> tuple[float, float]:
    """逆向点映射：展平视口坐标 `(ux, uy)` → 原始 `1280×720` 全画幅坐标 `(fx, fy)`。"""
    rx, ry = float(viewport_roi[0]), float(viewport_roi[1])
    y_st = max(0.5, min(2.5, float(spec.y_stretch)))
    r_px, phi0, h_rel, cos_p, sin_p, cos_c, sin_c, f_px, v_off, cx = _unwarp_constants(spec)
    cy = float(spec.cy)
    lon = ((float(ux) + rx) - cx) / max(1e-6, r_px * cos_p)
    lat = phi0 - ((float(uy) / y_st + ry) - cy) / r_px
    cos_lat, sin_lat = math.cos(lat), math.sin(lat)
    x_w = cos_lat * math.sin(lon)
    y_w = sin_lat
    z_w = cos_lat * math.cos(lon)
    dx = x_w
    dy = -(y_w * cos_p - z_w * sin_p)
    dz = (1.0 + h_rel) - (y_w * sin_p + z_w * cos_p)
    y_p = dy * cos_c + dz * sin_c
    z_p = max(1e-6, -dy * sin_c + dz * cos_c)
    u_src = f_px * (dx / z_p)
    v_src = f_px * (y_p / z_p) - v_off
    return (u_src + cx, v_src * cos_c + cy)


def project_frame_pt_to_unwarped(
    fx: float,
    fy: float,
    viewport_roi: tuple[int, int, int, int] = DEFAULT_UNWARP_ROI,
    spec: SphericalUnwarpSpec = SphericalUnwarpSpec(),
) -> tuple[float, float]:
    """精确正向点映射：原始 `1280×720` 坐标 `(fx, fy)` → 展平视口坐标 `(ux, uy)`（支持 `y=470..565` 南滩点）。"""
    rx, ry = float(viewport_roi[0]), float(viewport_roi[1])
    r_px, phi0, h_rel, cos_p, sin_p, cos_c, sin_c, f_px, v_off, cx = _unwarp_constants(spec)
    cy = float(spec.cy)
    u_src = float(fx) - cx
    v_src = (float(fy) - cy) / max(1e-6, cos_c)
    rx_p = u_src / max(1e-6, f_px)
    ry_p = (v_src + v_off) / max(1e-6, f_px)

    # 相机俯仰逆旋转转回球顶局部系 c0，与单位球解析求近交点。
    ux_d = rx_p
    uy_d = ry_p * cos_c - sin_c
    uz_d = ry_p * sin_c + cos_c
    dist_c = 1.0 + h_rel
    a_q = rx_p * rx_p + ry_p * ry_p + 1.0
    b_q = -2.0 * dist_c * uz_d
    c_q = dist_c * dist_c - 1.0
    disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
    s = (-b_q - math.sqrt(disc)) / max(1e-9, 2.0 * a_q)

    x_c0 = s * ux_d
    y_c0 = s * uy_d
    z_c0 = dist_c - s * uz_d
    y_w = -y_c0 * cos_p + z_c0 * sin_p
    z_w = y_c0 * sin_p + z_c0 * cos_p
    lat = math.asin(max(-1.0, min(1.0, y_w)))
    lon = math.atan2(x_c0, z_w)
    y_st = max(0.5, min(2.5, float(spec.y_stretch)))
    u_out = lon * r_px * cos_p
    v_out = (phi0 - lat) * r_px
    return (u_out + cx - rx, (v_out + cy - ry) * y_st)


def clamp_reprobe_grid(
    meta: dict[str, Any] | None,
    fallback_rows: int = 4,
    fallback_cols: int = 4,
) -> tuple[int, int]:
    """从 `pano_meta` 读取真实扩扫行列并钳位至 `rows∈[3..8], cols∈[3..6]` 供螺旋重定位使用。"""
    md = meta or {}
    try:
        raw_r = int(md.get("grid_rows") or fallback_rows)
    except (TypeError, ValueError):
        raw_r = int(fallback_rows)
    try:
        raw_c = int(md.get("grid_cols") or fallback_cols)
    except (TypeError, ValueError):
        raw_c = int(fallback_cols)
    return (max(3, min(8, raw_r)), max(3, min(6, raw_c)))


def build_rigid_valid_mask_with_unwarp(
    pano_bgr: Frame,
    meta: dict[str, Any] | None,
) -> MaskBool | None:
    """结合 `tile_transforms` 与可选 `unwarp` 有效掩膜构建全景有效陆海掩膜，剔除黑边与 remap 楔角。"""
    if not meta or meta.get("stitch_mode") != "rigid_3dof":
        return None
    ph, pw = pano_bgr.shape[:2]
    non_black = (np.max(pano_bgr, axis=2) > 2).astype(np.uint8) * 255
    t_mats = meta.get("tile_transforms")
    sp = coerce_unwarp_spec(meta.get("unwarp"))
    if sp is not None and isinstance(t_mats, dict) and t_mats:
        tw = int(meta.get("tile_w") or 0)
        th = int(meta.get("tile_h") or 0)
        roi_raw = meta.get("viewport_roi") or list(DEFAULT_UNWARP_ROI)
        if tw >= 8 and th >= 8 and len(roi_raw) == 4:
            roi_t = (int(roi_raw[0]), int(roi_raw[1]), int(roi_raw[2]), int(roi_raw[3]))
            _, _, vm_base = build_spherical_remap_lut(roi_t[2], roi_t[3], roi_t, sp)
            vm_u8 = (vm_base.astype(np.uint8)) * 255
            if (tw, th) != (vm_u8.shape[1], vm_u8.shape[0]):
                vm_u8 = cv2.resize(vm_u8, (tw, th), interpolation=cv2.INTER_NEAREST)
            cov = np.zeros((ph, pw), dtype=np.uint8)
            for raw_m in t_mats.values():
                m = np.asarray(raw_m, dtype=np.float64)
                if m.shape == (2, 3):
                    w_m = cv2.warpAffine(vm_u8, m, (pw, ph), flags=cv2.INTER_NEAREST)
                    cv2.bitwise_or(cov, w_m, dst=cov)
            non_black = cv2.bitwise_and(non_black, cov)
    return cv2.erode(non_black, np.ones((5, 5), dtype=np.uint8)) > 0


def _wrap_pi(rad: float) -> float:
    return ((float(rad) + math.pi) % (2.0 * math.pi)) - math.pi


def _is_connected_subset(nodes: set[int], kept_edges: Sequence[tuple[int, int]], drop_idx: int) -> bool:
    if len(nodes) <= 1:
        return True
    adj: dict[int, list[int]] = {u: [] for u in nodes}
    for i, (u, v) in enumerate(kept_edges):
        if i == drop_idx:
            continue
        if u in adj and v in adj:
            adj[u].append(v)
            adj[v].append(u)
    start = next(iter(nodes))
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(nodes)


def _edge_step_and_angle(mat_uv: Frame, t_center: Frame) -> tuple[float, float, float]:
    """给定 `u -> v` 刚性矩阵，返回 `v` 中心相对 `u` 中心的位移 `(dx, dy)` 与相对转角 `deg`。"""
    m_vu = invert_rigid_2x3(mat_uv)
    dv = (m_vu[:, :2] @ t_center + m_vu[:, 2]) - t_center
    ang_deg = math.degrees(math.atan2(float(m_vu[1, 0]), float(m_vu[0, 0])))
    return (float(dv[0]), float(dv[1]), float(ang_deg))


def prune_rigid_graph_edges(
    edges: Sequence[tuple[int, int, Frame, float]],
    grid_coords: Sequence[tuple[int, int]] | None,
    tile_wh: tuple[int, int],
) -> tuple[list[tuple[int, int, Frame, float]], int]:
    """按同向 H/V 步长中位数与转角先验剪枝离群边（反号旋转/重复果树错跳），保留连通桥边。"""
    if not edges or grid_coords is None:
        return (list(edges), 0)
    tw, th = int(tile_wh[0]), int(tile_wh[1])
    t_center = np.array([tw * 0.5, th * 0.5], dtype=np.float64)

    h_samples: list[tuple[float, float, float]] = []
    v_samples: list[tuple[float, float, float]] = []
    edge_info: list[tuple[str, int, int, float, float, float]] = []
    for u, v, m_uv, _ in edges:
        dr = int(grid_coords[v][0] - grid_coords[u][0])
        dc = int(grid_coords[v][1] - grid_coords[u][1])
        dx, dy, ang = _edge_step_and_angle(m_uv, t_center)
        if dr == 0 and abs(dc) == 1:
            s = 1.0 if dc > 0 else -1.0
            h_samples.append((dx * s, dy * s, ang * s))
            edge_info.append(("H", dr, dc, dx * s, dy * s, ang * s))
        elif dc == 0 and abs(dr) == 1:
            s = 1.0 if dr > 0 else -1.0
            v_samples.append((dx * s, dy * s, ang * s))
            edge_info.append(("V", dr, dc, dx * s, dy * s, ang * s))
        elif abs(dr) == 1 and abs(dc) == 1:
            edge_info.append(("D", dr, dc, dx, dy, ang))
        else:
            edge_info.append(("O", dr, dc, dx, dy, ang))

    med_h = tuple(float(np.median([t[k] for t in h_samples])) for k in range(3)) if len(h_samples) >= 3 else None
    med_v = tuple(float(np.median([t[k] for t in v_samples])) for k in range(3)) if len(v_samples) >= 3 else None
    if med_h is None and med_v is None:
        return (list(edges), 0)

    bad_scores: list[tuple[float, int]] = []
    for idx, (kind, dr, dc, dx, dy, ang) in enumerate(edge_info):
        sev = 0.0
        if kind == "H" and med_h is not None:
            mdx, mdy, mang = med_h
            tol_x = max(58.0, 0.24 * abs(mdx))
            ex, ey, ea = abs(dx - mdx), abs(dy - mdy), abs(ang - mang)
            sign_flip = abs(mang) >= 1.0 and (ang * mang < -0.4) and ea > 2.6
            if ex > tol_x or ey > 62.0 or ea > 4.2 or sign_flip:
                sev = max(ex / tol_x, ey / 62.0, ea / (2.6 if sign_flip else 4.2))
        elif kind == "V" and med_v is not None:
            mdx, mdy, mang = med_v
            tol_y = max(55.0, 0.28 * abs(mdy))
            # 蛇形扫图奇偶行横移存在 ±40px（行间 ~80px）交错，仅对主轴 dy 与转角施加紧约束。
            ex, ey, ea = abs(dx - mdx), abs(dy - mdy), abs(ang - mang)
            sign_flip = abs(mang) >= 1.0 and (ang * mang < -0.4) and ea > 2.6
            if ex > 118.0 or ey > tol_y or ea > 4.2 or sign_flip:
                sev = max(ex / 118.0, ey / tol_y, ea / (2.6 if sign_flip else 4.2))
        elif kind == "D" and med_h is not None and med_v is not None:
            exp_x = dc * med_h[0] + dr * med_v[0]
            exp_y = dc * med_h[1] + dr * med_v[1]
            exp_a = dc * med_h[2] + dr * med_v[2]
            err_t = math.hypot(dx - exp_x, dy - exp_y)
            ea = abs(ang - exp_a)
            if err_t > 80.0 or ea > 4.8:
                sev = max(err_t / 80.0, ea / 4.8)
        if sev > 0.0:
            bad_scores.append((sev, idx))

    if not bad_scores:
        return (list(edges), 0)

    # 仅保护既有各连通分量不被拆散；按偏离程度从大到小安全剪枝，桥边降权保留。
    kept = list(edges)
    alive = [True] * len(kept)
    comp_nodes: dict[int, set[int]] = {}
    all_nodes = {u for u, v, _, _ in kept} | {v for u, v, _, _ in kept}
    parent = {u: u for u in all_nodes}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, _, _ in kept:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru
    for u in all_nodes:
        comp_nodes.setdefault(_find(u), set()).add(u)

    pruned = 0
    for _, idx in sorted(bad_scores, reverse=True):
        u, v, m_uv, cf = kept[idx]
        c_nodes = comp_nodes[_find(u)]
        pairs = [(kept[j][0], kept[j][1]) for j in range(len(kept)) if alive[j]]
        pos = sum(1 for j in range(idx) if alive[j])
        if _is_connected_subset(c_nodes, pairs, pos):
            alive[idx] = False
            pruned += 1
        else:
            kept[idx] = (u, v, m_uv, min(cf, 0.08))
    return ([kept[j] for j in range(len(kept)) if alive[j]], pruned)


def optimize_rigid_pose_graph(
    init_transforms: dict[int, Frame],
    edges: Sequence[tuple[int, int, Frame, float]],
    root: int,
    tile_wh: tuple[int, int],
    *,
    max_ang_res_deg: float = 2.5,
    max_trans_res_px: float = 18.0,
    ang_scale_px: float = 600.0,
    huber_ang_deg: float = 0.75,
    huber_trans_px: float = 3.5,
    outer_rounds: int = 3,
    inner_iters: int = 12,
) -> tuple[dict[int, Frame], list[tuple[int, int, Frame, float]], dict[str, float]]:
    """以 `root` 为固定锚点执行全局 Huber SE(2) Gauss-Newton IRLS 闭环平差与桥边保护剪枝。"""
    nodes = sorted(init_transforms.keys())
    if len(nodes) <= 1 or root not in init_transforms:
        return (dict(init_transforms), list(edges), {"edges_in": float(len(edges)), "edges_kept": float(len(edges)), "edges_pruned": 0.0})

    tw, th = int(tile_wh[0]), int(tile_wh[1])
    t_center = np.array([tw * 0.5, th * 0.5], dtype=np.float64)
    node_set = set(nodes)
    active: list[tuple[int, int, Frame, float, float, Frame]] = []
    for u, v, m_uv, cf in edges:
        if u not in node_set or v not in node_set or u == v:
            continue
        m_vu = invert_rigid_2x3(m_uv)
        dth = math.atan2(float(m_vu[1, 0]), float(m_vu[0, 0]))
        delta = (m_vu[:, :2] @ t_center + m_vu[:, 2]) - t_center
        active.append((u, v, np.asarray(m_uv, dtype=np.float64)[:2, :3], max(0.05, float(cf)), dth, delta))

    if not active:
        return (dict(init_transforms), [], {"edges_in": 0.0, "edges_kept": 0.0, "edges_pruned": 0.0})

    free_nodes = [u for u in nodes if u != root]
    idx_map = {u: k for k, u in enumerate(free_nodes)}
    nf = len(free_nodes)

    theta = {u: math.atan2(float(init_transforms[u][1, 0]), float(init_transforms[u][0, 0])) for u in nodes}
    pos = {u: (init_transforms[u][:, :2] @ t_center + init_transforms[u][:, 2]).astype(np.float64) for u in nodes}
    th0 = theta[root]
    r0_inv = np.array([[math.cos(-th0), -math.sin(-th0)], [math.sin(-th0), math.cos(-th0)]], dtype=np.float64)
    p0 = pos[root].copy()
    for u in nodes:
        theta[u] = _wrap_pi(theta[u] - th0)
        pos[u] = r0_inv @ (pos[u] - p0) + t_center
    theta[root] = 0.0
    pos[root] = t_center.copy()

    k_ang = math.radians(max(0.15, float(huber_ang_deg)))
    k_tr = max(0.5, float(huber_trans_px))
    s_ang2 = float(ang_scale_px) ** 2

    def _solve_angles(cur_edges: Sequence[Any]) -> None:
        for _ in range(6):
            h_m = np.eye(nf, dtype=np.float64) * 1e-5
            g_v = np.zeros(nf, dtype=np.float64)
            for u, v, _, cf, dth, _ in cur_edges:
                r = _wrap_pi((theta[v] - theta[u]) - dth)
                hw = 1.0 if abs(r) <= k_ang else (k_ang / abs(r))
                w = (cf * cf) * hw
                iu, iv = idx_map.get(u, -1), idx_map.get(v, -1)
                if iu >= 0:
                    h_m[iu, iu] += w
                    g_v[iu] -= w * r
                if iv >= 0:
                    h_m[iv, iv] += w
                    g_v[iv] += w * r
                if iu >= 0 and iv >= 0:
                    h_m[iu, iv] -= w
                    h_m[iv, iu] -= w
            try:
                step = np.linalg.solve(h_m, -g_v)
            except np.linalg.LinAlgError:
                break
            for u, k in idx_map.items():
                theta[u] = _wrap_pi(theta[u] + float(step[k]))
            if float(np.max(np.abs(step))) < 1e-5:
                break

    def _solve_se2(cur_edges: Sequence[Any]) -> None:
        dim = 3 * nf
        for _ in range(max(1, int(inner_iters))):
            h_m = np.eye(dim, dtype=np.float64) * 1e-4
            g_v = np.zeros(dim, dtype=np.float64)
            for u, v, _, cf, dth, delta in cur_edges:
                wc = cf * cf
                tu = theta[u]
                cu, su = math.cos(tu), math.sin(tu)
                qx = cu * float(delta[0]) - su * float(delta[1])
                qy = su * float(delta[0]) + cu * float(delta[1])
                rx = float(pos[v][0] - pos[u][0]) - qx
                ry = float(pos[v][1] - pos[u][1]) - qy
                rt = math.hypot(rx, ry)
                wt = wc * (1.0 if rt <= k_tr else (k_tr / rt))
                rth = _wrap_pi((theta[v] - tu) - dth)
                wa = wc * s_ang2 * (1.0 if abs(rth) <= k_ang else (k_ang / abs(rth)))

                iu, iv = idx_map.get(u, -1), idx_map.get(v, -1)
                # 局部 6 维索引 (ux, uy, uth, vx, vy, vth) 累加至法方程。
                entries_x: list[tuple[int, float]] = []
                entries_y: list[tuple[int, float]] = []
                if iu >= 0:
                    bu = 3 * iu
                    entries_x.extend([(bu, -1.0), (bu + 2, qy)])
                    entries_y.extend([(bu + 1, -1.0), (bu + 2, -qx)])
                    h_m[bu + 2, bu + 2] += wa
                    g_v[bu + 2] -= wa * rth
                if iv >= 0:
                    bv = 3 * iv
                    entries_x.append((bv, 1.0))
                    entries_y.append((bv + 1, 1.0))
                    h_m[bv + 2, bv + 2] += wa
                    g_v[bv + 2] += wa * rth
                if iu >= 0 and iv >= 0:
                    h_m[3 * iu + 2, 3 * iv + 2] -= wa
                    h_m[3 * iv + 2, 3 * iu + 2] -= wa
                for a_i, ja in entries_x:
                    g_v[a_i] += wt * ja * rx
                    for b_i, jb in entries_x:
                        h_m[a_i, b_i] += wt * ja * jb
                for a_i, ja in entries_y:
                    g_v[a_i] += wt * ja * ry
                    for b_i, jb in entries_y:
                        h_m[a_i, b_i] += wt * ja * jb
            try:
                step = np.linalg.solve(h_m, -g_v)
            except np.linalg.LinAlgError:
                break
            max_dp = 0.0
            for u, k in idx_map.items():
                b = 3 * k
                dx_u, dy_u, dth_u = float(step[b]), float(step[b + 1]), float(step[b + 2])
                pos[u][0] += dx_u
                pos[u][1] += dy_u
                theta[u] = _wrap_pi(theta[u] + dth_u)
                max_dp = max(max_dp, abs(dx_u), abs(dy_u), abs(dth_u) * 500.0)
            if max_dp < 1e-3:
                break

    def _edge_residuals(cur_edges: Sequence[Any]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for u, v, _, _, dth, delta in cur_edges:
            tu = theta[u]
            cu, su = math.cos(tu), math.sin(tu)
            qx = cu * float(delta[0]) - su * float(delta[1])
            qy = su * float(delta[0]) + cu * float(delta[1])
            err_t = math.hypot(float(pos[v][0] - pos[u][0]) - qx, float(pos[v][1] - pos[u][1]) - qy)
            err_a = abs(math.degrees(_wrap_pi((theta[v] - tu) - dth)))
            out.append((err_a, err_t))
        return out

    pruned_cnt = 0
    for _rnd in range(max(1, int(outer_rounds))):
        _solve_angles(active)
        _solve_se2(active)
        res = _edge_residuals(active)
        # 先剔除超限角残差（>2.5°），再剔除超限平移残差（>18px），始终保护主分量连通不误拆桥边。
        cand_a = sorted([(ea, i) for i, (ea, _) in enumerate(res) if ea > max_ang_res_deg], reverse=True)
        cand_t = sorted([(et, i) for i, (ea, et) in enumerate(res) if ea <= max_ang_res_deg and et > max_trans_res_px], reverse=True)
        dropped_any = False
        for _, drop_list in (("ang", cand_a), ("tr", cand_t)):
            if not drop_list:
                continue
            for _, orig_i in drop_list:
                pairs = [(e[0], e[1]) for e in active]
                if orig_i < len(active) and _is_connected_subset(node_set, pairs, orig_i):
                    active.pop(orig_i)
                    pruned_cnt += 1
                    dropped_any = True
                    break
            if dropped_any:
                break
        if not dropped_any:
            break

    final_res = _edge_residuals(active)
    tr_errs = np.array([et for _, et in final_res], dtype=np.float64) if final_res else np.zeros(1)
    ang_errs = np.array([ea for ea, _ in final_res], dtype=np.float64) if final_res else np.zeros(1)
    out_mats: dict[int, Frame] = {}
    for u in nodes:
        cu, su = math.cos(theta[u]), math.sin(theta[u])
        r_m = np.array([[cu, -su], [su, cu]], dtype=np.float64)
        t_v = pos[u] - r_m @ t_center
        out_mats[u] = np.hstack([r_m, t_v[:, None]]).astype(np.float64)
    kept_out = [(u, v, m_uv, cf) for u, v, m_uv, cf, _, _ in active]
    stats = {
        "edges_in": float(len(edges)),
        "edges_kept": float(len(kept_out)),
        "edges_pruned": float(pruned_cnt),
        "loop_err_p50": round(float(np.percentile(tr_errs, 50)), 2),
        "loop_err_p90": round(float(np.percentile(tr_errs, 90)), 2),
        "loop_err_max": round(float(np.max(tr_errs)), 2),
        "ang_err_max_deg": round(float(np.max(ang_errs)), 3),
    }
    return (out_mats, kept_out, stats)


__all__ = [
    "DEFAULT_UNWARP_ROI",
    "SphericalUnwarpSpec",
    "_check_affine_bounds",
    "build_rigid_valid_mask_with_unwarp",
    "build_spherical_remap_lut",
    "clamp_reprobe_grid",
    "coerce_unwarp_spec",
    "optimize_rigid_pose_graph",
    "project_frame_pt_to_unwarped",
    "project_unwarped_pt_to_frame",
    "prune_rigid_graph_edges",
    "refine_tiles_affine_6dof",
    "unwarp_spherical_strip",
]
