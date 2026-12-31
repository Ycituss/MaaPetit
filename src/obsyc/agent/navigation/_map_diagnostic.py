"""岛屿建图全英文图例诊断图渲染（由 `navigation.map_objects` 重导出）。"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

# 地形编码配色（BGR, alpha）：1=木桥, 2=1层矮崖, 3=窄河, 4=宽河/深海, 5=多层陡崖。
_TERRAIN_PALETTE: tuple[tuple[int, tuple[int, int, int], float], ...] = (
    (1, (45, 115, 195), 0.55),
    (2, (0, 165, 255), 0.65),
    (3, (255, 230, 80), 0.50),
    (4, (205, 105, 25), 0.48),
    (5, (210, 0, 220), 0.65),
)


def _extract_path_points(path: Any) -> list[tuple[float, float, bool]]:
    if path is None:
        return []
    wps = getattr(path, "waypoints", path)
    pts: list[tuple[float, float, bool]] = []
    for wp in wps:
        if hasattr(wp, "x") and hasattr(wp, "y"):
            pts.append((float(wp.x), float(wp.y), bool(getattr(wp, "jump", False))))
        elif isinstance(wp, Sequence) and len(wp) >= 2:
            pts.append((float(wp[0]), float(wp[1]), False))
    return pts


def render_diagnostic_overlay(
    pano_rect_bgr: Frame,
    weighted_grid: Any | None,
    obj_result: Any | None,
    overrides: dict[str, Any] | None = None,
    path: Any | None = None,
) -> Frame:
    """渲染全英文简洁图例的诊断标注图（规避 OpenCV `putText` 中文乱码）。"""
    canvas = pano_rect_bgr.copy()
    h, w = canvas.shape[:2]

    if weighted_grid is not None and hasattr(weighted_grid, "terrain_code"):
        tc = np.asarray(weighted_grid.terrain_code, dtype=np.uint8)
        tc_full = cv2.resize(tc, (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = canvas.copy()
        for code, bgr_col, alpha in _TERRAIN_PALETTE:
            m = tc_full == code
            if np.any(m):
                overlay[m] = (
                    canvas[m].astype(np.float32) * (1.0 - alpha)
                    + np.array(bgr_col, dtype=np.float32) * alpha
                ).astype(np.uint8)
        canvas = overlay

    ov = overrides or {}
    excluded = set(ov.get("excluded_ids", ()) or ()) | set(ov.get("runtime_false_positives", ()) or ())
    forced = set(ov.get("forced_ids", ()) or ())

    for rect in ov.get("include_rects", ()) or ():
        if len(rect) == 4:
            rx, ry, rw, rh = (int(round(v)) for v in rect)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (60, 230, 60), 2)
    for rect in ov.get("exclude_rects", ()) or ():
        if len(rect) == 4:
            rx, ry, rw, rh = (int(round(v)) for v in rect)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (40, 40, 240), 2)

    plain_n = fruit_n = bldg_n = 0
    if obj_result is not None:
        for b in obj_result.buildings:
            bx, by, bw, bh = b.bbox
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 0, 240), 2)
            bldg_n += 1
        for t in obj_result.trees:
            if t.removed:
                continue
            cx, cy = int(round(t.x)), int(round(t.y))
            ax, ay = int(round(t.approach_x)), int(round(t.approach_y))
            r = max(6, int(round(min(t.bbox[2], t.bbox[3]) * 0.45))) if t.bbox[2] > 0 else 9
            if t.id in excluded and t.id not in forced:
                cv2.line(canvas, (cx - r, cy - r), (cx + r, cy + r), (140, 140, 140), 2)
                cv2.line(canvas, (cx - r, cy + r), (cx + r, cy - r), (140, 140, 140), 2)
                continue
            if t.species == "fruit":
                fruit_n += 1
                cv2.circle(canvas, (cx, cy), r + 2, (0, 140, 255), 2)
                inner = (0, 240, 255) if t.has_fruit_now else (180, 180, 180)
                cv2.circle(canvas, (cx, cy), max(3, r - 2), inner, 1)
            else:
                plain_n += 1
                cv2.circle(canvas, (cx, cy), r, (40, 220, 40), 2)
            if math.hypot(ax - cx, ay - cy) >= 4.0:
                cv2.arrowedLine(canvas, (ax, ay), (cx, cy), (255, 255, 255), 1, tipLength=0.35)

    pts = _extract_path_points(path)
    if len(pts) >= 2:
        poly = np.array([[int(round(px)), int(round(py))] for px, py, _ in pts], dtype=np.int32)
        cv2.polylines(canvas, [poly], False, (255, 60, 180), 2, lineType=cv2.LINE_AA)
    for px, py, is_jump in pts:
        if is_jump:
            cv2.circle(canvas, (int(round(px)), int(round(py))), 5, (0, 255, 255), -1)
            cv2.circle(canvas, (int(round(px)), int(round(py))), 5, (0, 0, 0), 1)

    bar_w, bar_h = min(w - 8, 515), 46
    if bar_w > 120 and h > 60:
        roi = canvas[4 : 4 + bar_h, 4 : 4 + bar_w]
        canvas[4 : 4 + bar_h, 4 : 4 + bar_w] = (roi.astype(np.float32) * 0.35).astype(np.uint8)
        line1 = f"Trees:{plain_n + fruit_n}  Fruit(O):{fruit_n}  Plain(G):{plain_n}  Bldg(R):{bldg_n}"
        line2 = "Bridge:Brn  Cliff1:Org  CliffH:Mag  NRiv:Cyn  Water:Blu  Jump:Yel"
        cv2.putText(canvas, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 225, 235), 1, cv2.LINE_AA)
    return canvas


__all__ = ["render_diagnostic_overlay"]
