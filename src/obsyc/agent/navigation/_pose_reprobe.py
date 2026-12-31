"""`M` 图全画幅自适应定位与全景投影桥接（从 `pose_fusion.py` 拆出）。

拆出原因：`pose_fusion.py` 只保留融合/预测/纠偏调度，避免单文件超过 799 行；
本模块只做“帧内找玩家 + 投影到全景”，不持有位姿状态。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from obsyc.agent.game_view import hud_x, unsquash_x
from obsyc.agent.game_view import ocr_roi
from obsyc.agent.img_types import Frame
from .map_panorama import IslandPanoramaCache
from .map_player_locator import MapPlayerLocateState, locate_map_player
from .map_rectify import build_player_overlay_mask, rectify_map_tile, transform_points
from .player_locator import detect_map_player_pose


def _locate_player_adaptive(*args: Any, **kwargs: Any) -> Any:
    # 延迟从 `pose_fusion` 命名空间取，兼容既有单测 `patch("navigation.pose_fusion.locate_player_adaptive")`；
    # 直接 import 会绕过 patch，导致拆分后行为与旧测试不一致。
    from . import pose_fusion
    return pose_fusion.locate_player_adaptive(*args, **kwargs)


def _wrap_deg(deg: float) -> float:
    # 与 `pose_fusion._wrap_deg` 同一约定；复制一份避免两个模块循环导入。
    val = float(deg) % 360.0
    return 0.0 if abs(val - 360.0) < 1e-6 else val


@dataclass(frozen=True)
class DetailedPanoLocate:
    """单帧全画幅自适应定位并投影到全景坐标系的完整结果。"""

    pano_xy: tuple[float, float] | None
    yaw_deg: float
    yaw_known: bool
    confidence: float
    frame_xy: tuple[float, float] | None
    source: str
    discovered_name: str = ""
    ambiguous: bool = False
    offscreen: bool = False
    offscreen_dir_xy: tuple[float, float] | None = None
    candidates_pano: tuple[tuple[str, float, float], ...] = ()
    is_blurred: bool = False


def _strip_player_mask(strip_bgr: Frame) -> Frame | None:
    pose = detect_map_player_pose(strip_bgr, apply_ui_mask=False)
    return None if pose is None else build_player_overlay_mask(strip_bgr, pose, pad_px=4)


def _is_identity_homography(h_rect: Frame | None) -> bool:
    if h_rect is None:
        return True
    arr = np.asarray(h_rect, dtype=np.float64)
    return arr.shape == (3, 3) and bool(np.allclose(arr, np.eye(3), atol=1e-5))


def _project_point_to_pano(
    frame_xy: tuple[float, float],
    rx: float,
    ry: float,
    h_rect: Frame | None,
    scale: float | tuple[float, float],
    mat_2x3: Frame,
    *,
    viewport_roi: tuple[int, int, int, int] | None = None,
    unwarp_spec: Any = None,
) -> tuple[float, float]:
    from ._panorama_spherical import coerce_unwarp_spec, project_frame_pt_to_unwarped

    sp = coerce_unwarp_spec(unwarp_spec)
    if sp is not None:
        roi = viewport_roi if viewport_roi is not None else (int(round(rx)), int(round(ry)), 1120, 398)
        lfx, lfy = project_frame_pt_to_unwarped(float(frame_xy[0]), float(frame_xy[1]), roi, sp)
    else:
        lfx, lfy = float(frame_xy[0]) - rx, float(frame_xy[1]) - ry
    if not _is_identity_homography(h_rect):
        assert h_rect is not None
        mapped = transform_points([(lfx, lfy)], h_rect)
        lfx, lfy = float(mapped[0, 0]), float(mapped[0, 1])
    sc_x, sc_y = (float(scale[0]), float(scale[1])) if isinstance(scale, tuple) else (float(scale), float(scale))
    sx, sy = lfx * sc_x, lfy * sc_y
    px = float(mat_2x3[0, 0] * sx + mat_2x3[0, 1] * sy + mat_2x3[0, 2])
    py = float(mat_2x3[1, 0] * sx + mat_2x3[1, 1] * sy + mat_2x3[1, 2])
    return (px, py)


def _tile_preproc(h_rect: Frame | None):
    if _is_identity_homography(h_rect):
        return None
    assert h_rect is not None
    return lambda s: rectify_map_tile(s, h_rect)


def _edge_name_offscreen_fallback(
    res: Any, fallback_yaw_deg: float, *, horizontal_scale: float = 1.0,
) -> DetailedPanoLocate | None:
    """`name_only` 投影越界/落黑角时，若其名字框紧贴 `1280×720` 视口边沿，则降级为离屏方向而非丢弃。"""
    if getattr(res, "source", "") != "name_only":
        return None
    from ._player_adaptive import ADAPTIVE_VIEWPORT_1280

    vx, vy, vw, vh = ADAPTIVE_VIEWPORT_1280
    vx0, vy0, vx1, vy1 = float(vx), float(vy), float(vx + vw), float(vy + vh)
    nb = next((c.name_bbox for c in (getattr(res, "candidates", ()) or ()) if c.name_bbox is not None), None)
    if nb is not None:
        bx, by, bw, bh = (float(v) for v in nb)
    elif getattr(res, "foot_xy", None) is not None:
        bx, by, bw, bh = float(res.foot_xy[0]), max(0.0, float(res.foot_xy[1]) - 36.0), 1.0, 1.0
    else:
        return None
    # 全画幅扩展至 (0,8,1280,562) 后，仍需按实机停靠安全边（顶 y<=96/底 y>=474/左右 x<=118,>=1182）判定边缘离屏。
    left_edge = hud_x(118, horizontal_scale)
    right_edge = hud_x(1182, horizontal_scale)
    edx = (-1.0 if bx <= max(vx0 + 36.0, left_edge) else 0.0) + (1.0 if (bx + bw) >= min(vx1 - 36.0, right_edge) else 0.0)
    edy = (-1.0 if by <= max(vy0 + 32.0, 96.0) else 0.0) + (1.0 if (by + bh) >= min(vy1 - 32.0, 474.0) else 0.0)
    n = math.hypot(edx, edy)
    if n < 1e-6:
        return None
    return DetailedPanoLocate(
        pano_xy=None, yaw_deg=_wrap_deg(fallback_yaw_deg), yaw_known=False, confidence=0.0,
        frame_xy=None, source="offscreen", discovered_name=str(getattr(res, "discovered_name", "") or ""),
        offscreen=True, offscreen_dir_xy=(round(edx / n, 4), round(edy / n, 4)),
    )


def _fallback_via_map_player_locator(
    full_720: Frame,
    *,
    ocr_fn: Any = None,
    self_name: str | None = None,
    predicted_frame_xy: tuple[float, float] | None = None,
    horizontal_scale: float = 1.0,
) -> tuple[Any | None, tuple[tuple[float, float], str] | None]:
    """铭牌锚定色度与纯视觉离屏白箭头兜底（应对边缘景深暗角模糊、无 OCR 离屏箭头或放大后 OCR 漏读）。"""
    reader = None
    if self_name and callable(ocr_fn):
        def _crop_ocr(img: Frame, roi_xywh: tuple[int, int, int, int]) -> str | None:
            # 压缩帧局部 ROI 用 world 锚，避免 Runtime.ocr 默认 auto 并集把识别框扩宽。
            hits = ocr_roi(ocr_fn, roi=roi_xywh, frame=img, anchor="world") or ()
            parts = [
                str(item.get("text", "") if isinstance(item, dict) else getattr(item, "text", item) or "").strip()
                for item in hits
            ]
            joined = "".join(p for p in parts if p)
            return joined or None
        reader = _crop_ocr

    mpl = locate_map_player(
        full_720, target_name=self_name, ocr_reader=reader, enable_global_fallback=False,
        horizontal_scale=horizontal_scale,
    )
    det = mpl.primary
    if det is not None:
        if mpl.state == MapPlayerLocateState.OFF_SCREEN and det.white_arrow is not None:
            return (None, (det.white_arrow.direction_vec, str(det.name_text or "")))
        if mpl.state == MapPlayerLocateState.IN_VIEW:
            oa = det.orange_arrow
            syn = SimpleNamespace(
                found=True,
                foot_xy=det.effective_foot_pos,
                yaw_deg=(oa.compass_heading_deg if oa is not None else None),
                source=det.source,
                discovered_name=str(det.name_text or ""),
                ambiguous=False,
                candidates=(),
                is_blurred=bool(oa is not None and oa.is_blurred),
            )
            return (syn, None)

    # 已有先验屏幕坐标（如闭环刚居中放大）但名字 OCR 抖动导致铭牌锚定未命中时，
    # 启用全局橙箭头搜索并仅接受距 predicted_frame_xy 最近的候选，避免错锁无关装饰。
    if predicted_frame_xy is not None:
        mpl_g = locate_map_player(
            full_720, target_name=None, ocr_reader=None, enable_global_fallback=True,
            horizontal_scale=horizontal_scale,
        )
        in_view = [d for d in mpl_g.all_detections if d.state == MapPlayerLocateState.IN_VIEW and d.orange_arrow is not None]
        if in_view:
            px_p, py_p = float(predicted_frame_xy[0]), float(predicted_frame_xy[1])
            nearest = min(in_view, key=lambda d: math.hypot(d.effective_foot_pos[0] - px_p, d.effective_foot_pos[1] - py_p))
            dist = math.hypot(nearest.effective_foot_pos[0] - px_p, nearest.effective_foot_pos[1] - py_p)
            if dist <= 220.0:
                oa = nearest.orange_arrow
                syn = SimpleNamespace(
                    found=True,
                    foot_xy=nearest.effective_foot_pos,
                    yaw_deg=(oa.compass_heading_deg if oa is not None else None),
                    source="predicted_orange_fallback",
                    discovered_name=str(nearest.name_text or ""),
                    ambiguous=False,
                    candidates=(),
                    is_blurred=bool(oa is not None and oa.is_blurred),
                )
                return (syn, None)
    return (None, None)


def locate_player_on_pano_detailed(
    pano_cache: IslandPanoramaCache, frame: Frame, h_rect: Frame | None,
    *, ocr_fn: Any = None, self_name: str | None = None, planet_name: str | None = None,
    predicted_frame_xy: tuple[float, float] | None = None, hint_pano_xy: tuple[float, float] | None = None,
    min_conf: float = 0.38, fallback_yaw_deg: float = 0.0,
    horizontal_scale: float | None = None,
) -> DetailedPanoLocate | None:
    """全画幅自适应定位（大橙三角/微型橙点/纯名字/离屏箭头）并经 `match_frame_transform` 投影至全景。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    fh, fw = frame.shape[:2]
    hs = float(getattr(pano_cache, "horizontal_scale", 1.0) if horizontal_scale is None else horizontal_scale)
    hs = min(1.0, max(0.4, hs))
    full_720 = frame if (fw == 1280 and fh == 720) else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    res: Any = _locate_player_adaptive(
        full_720, ocr_fn=ocr_fn, self_name=self_name, planet_name=planet_name, predicted_xy=predicted_frame_xy,
        horizontal_scale=hs,
    )
    if not res.found or res.foot_xy is None:
        if res.offscreen and res.offscreen_dir_xy is not None:
            return DetailedPanoLocate(
                pano_xy=None, yaw_deg=_wrap_deg(fallback_yaw_deg), yaw_known=False, confidence=0.0,
                frame_xy=None, source="offscreen", discovered_name=res.discovered_name,
                offscreen=True, offscreen_dir_xy=res.offscreen_dir_xy,
            )
        syn_res, white_off = _fallback_via_map_player_locator(
            full_720, ocr_fn=ocr_fn, self_name=self_name, predicted_frame_xy=predicted_frame_xy,
            horizontal_scale=hs,
        )
        if white_off is not None:
            return DetailedPanoLocate(
                pano_xy=None, yaw_deg=_wrap_deg(fallback_yaw_deg), yaw_known=False, confidence=0.0,
                frame_xy=None, source="offscreen_white_arrow", discovered_name=white_off[1],
                offscreen=True, offscreen_dir_xy=white_off[0],
            )
        if syn_res is None:
            return None
        res = syn_res

    vp_roi = pano_cache.viewport_roi
    rx, ry = float(vp_roi[0]), float(vp_roi[1])
    sc = pano_cache.effective_strip_scale() if hasattr(pano_cache, 'effective_strip_scale') else float(pano_cache.scale)
    unwarp_raw = (pano_cache.meta or {}).get("unwarp")
    # 定位结果是当前压缩帧坐标，投影前统一换算到建图条带空间（跨比例复用也成立）。
    to_strip = getattr(pano_cache, "frame_xy_to_strip_xy", None)
    foot_nat = (
        to_strip(*res.foot_xy) if callable(to_strip)
        else (unsquash_x(res.foot_xy[0], hs), float(res.foot_xy[1]))
    )
    # M 图默认落在全岛中心，而 `hint_pano_xy` 是玩家预测点：用帧内脚底像素先换算视口中心，
    # 否则玩家在南北远端时搜峰窗会整体偏出真实视口（Carbon B4）。
    match_hint = hint_pano_xy
    if hint_pano_xy is not None:
        eye_2x3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        sx_p, sy_p = _project_point_to_pano(
            foot_nat, rx, ry, h_rect, sc, eye_2x3, viewport_roi=vp_roi, unwarp_spec=unwarp_raw,
        )
        meta = pano_cache.meta or {}
        sc_x, sc_y = sc if isinstance(sc, tuple) else (sc, sc)
        tw_m = float(meta.get("tile_w") or (vp_roi[2] * sc_x))
        th_m = float(meta.get("tile_h") or (vp_roi[3] * sc_y))
        cx_h = float(hint_pano_xy[0]) - sx_p + tw_m * 0.5
        cy_h = float(hint_pano_xy[1]) - sy_p + th_m * 0.5
        pw = float(meta.get("canvas_w") or (pano_cache.pano_gray.shape[1] if pano_cache.pano_gray is not None else 0.0))
        ph = float(meta.get("canvas_h") or (pano_cache.pano_gray.shape[0] if pano_cache.pano_gray is not None else 0.0))
        if 0.0 <= cx_h < pw and 0.0 <= cy_h < ph:
            match_hint = (cx_h, cy_h)

    matched, mat, conf = pano_cache.match_frame_transform(
        full_720, min_conf=min_conf, tile_preprocessor=_tile_preproc(h_rect),
        player_mask_fn=_strip_player_mask, hint_xy=match_hint,
    )
    if not matched:
        return _edge_name_offscreen_fallback(res, fallback_yaw_deg, horizontal_scale=hs)
    px, py = _project_point_to_pano(foot_nat, rx, ry, h_rect, sc, mat, viewport_roi=vp_roi, unwarp_spec=unwarp_raw)
    if pano_cache.pano_gray is not None and pano_cache.pano_gray.size > 0:
        ph, pw = pano_cache.pano_gray.shape[:2]
        if not (0.0 <= px < float(pw) and 0.0 <= py < float(ph)):
            return _edge_name_offscreen_fallback(res, fallback_yaw_deg, horizontal_scale=hs)
        ix, iy = int(round(px)), int(round(py))
        patch = pano_cache.pano_gray[max(0, iy - 1) : min(ph, iy + 2), max(0, ix - 1) : min(pw, ix + 2)]
        if patch.size == 0 or int(patch.max()) <= 4:
            return _edge_name_offscreen_fallback(res, fallback_yaw_deg, horizontal_scale=hs)
    if res.yaw_deg is not None:
        rad = math.radians(float(res.yaw_deg))
        tip_f = (foot_nat[0] + math.sin(rad) * 10.0, foot_nat[1] - math.cos(rad) * 10.0)
        tx, ty = _project_point_to_pano(tip_f, rx, ry, h_rect, sc, mat, viewport_roi=vp_roi, unwarp_spec=unwarp_raw)
        dx, dy = tx - px, ty - py
        pano_yaw = _wrap_deg(math.degrees(math.atan2(dx, -dy))) if math.hypot(dx, dy) > 1e-4 else _wrap_deg(res.yaw_deg)
        yaw_known = True
    else:
        pano_yaw = _wrap_deg(fallback_yaw_deg)
        yaw_known = False

    cands_p: list[tuple[str, float, float]] = []
    for candidate in res.candidates:
        cand_nat = (
            to_strip(*candidate.foot_xy) if callable(to_strip)
            else (unsquash_x(candidate.foot_xy[0], hs), float(candidate.foot_xy[1]))
        )
        cx, cy = _project_point_to_pano(
            cand_nat, rx, ry, h_rect, sc, mat, viewport_roi=vp_roi, unwarp_spec=unwarp_raw,
        )
        cands_p.append((candidate.name, round(cx, 2), round(cy, 2)))
    return DetailedPanoLocate(
        pano_xy=(px, py), yaw_deg=float(pano_yaw), yaw_known=yaw_known, confidence=float(conf),
        frame_xy=res.foot_xy, source=res.source, discovered_name=res.discovered_name,
        ambiguous=res.ambiguous, offscreen=False, offscreen_dir_xy=None, candidates_pano=tuple(cands_p),
        is_blurred=bool(getattr(res, "is_blurred", False)),
    )


def locate_player_on_pano_720p(
    pano_cache: IslandPanoramaCache, frame: Frame, h_rect: Frame,
    *, ocr_fn: Any = None, self_name: str | None = None, planet_name: str | None = None,
    predicted_frame_xy: tuple[float, float] | None = None, min_conf: float = 0.38,
    fallback_yaw_deg: float = 0.0, horizontal_scale: float | None = None,
) -> tuple[tuple[float, float], float, float, tuple[float, float]] | None:
    """在归一化 `1280×720` 全画幅执行自适应定位并映射至全景坐标与航向（保持 4 元组兼容）。"""
    det = locate_player_on_pano_detailed(
        pano_cache, frame, h_rect, ocr_fn=ocr_fn, self_name=self_name, planet_name=planet_name,
        predicted_frame_xy=predicted_frame_xy, min_conf=min_conf, fallback_yaw_deg=fallback_yaw_deg,
        horizontal_scale=horizontal_scale,
    )
    if det is None or det.pano_xy is None or det.frame_xy is None:
        return None
    return (det.pano_xy, det.yaw_deg, det.confidence, det.frame_xy)
