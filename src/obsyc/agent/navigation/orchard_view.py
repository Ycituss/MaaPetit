"""把当前游戏画面定位到离线林区底图。视口和人物标志只在这里解析。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2

from obsyc.agent.game_view import REFERENCE_SIZE, GameViewport, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.orchard import OrchardError, Point, nameplates, project, register
from obsyc.agent.orchard.map import OX, OY, local_canopy_fit

from .map_player_locator import MapPlayerLocateState, locate_map_player


def map_point(view: GameViewport, x: int, y: int) -> tuple[int, int]:
    """地图拖动的起止点和地标均相对画面中心映射，Runtime 负责换算到设备像素。"""
    return view.panel_x(x), round(360 + (y - 360) * view.vertical_scale)


def reference_view(frame: Frame, view: GameViewport) -> Frame:
    """裁出以中心为锚点的 16:9 参考带。此后的名牌、树冠、遮罩和配准都在该带内计算。"""
    if frame.shape != (REFERENCE_SIZE[1], REFERENCE_SIZE[0], 3):
        raise OrchardError("请先将地图画面归一化为 1280×720 三通道截图")
    x, y = map_point(view, 0, 0)
    right, bottom = map_point(view, *REFERENCE_SIZE)
    if not x and not y and (right, bottom) == REFERENCE_SIZE:
        return frame
    return cv2.resize(frame[y:bottom, x:right], REFERENCE_SIZE)


def arrow_anchor(frame: Frame) -> Point | None:
    """复用 M 地图定位器。白色箭头只指示拖图方向，不能用离屏名牌推算落点。"""
    found = locate_map_player(frame, enable_global_fallback=False)
    visible = [d for d in found.all_detections if d.state == MapPlayerLocateState.IN_VIEW]
    if len(visible) != 1:
        return None
    hit = visible[0]
    if hit.orange_arrow is None or hit.nameplate_bbox is None or hit.confidence < .55:
        return None
    x, y, w, h = hit.nameplate_bbox
    anchor = Point(x + w / 2, y + h / 2 + 37)
    return anchor if anchor.distance(Point(*hit.player_pos)) <= 15 else None


def player(frame: Frame, *, near: Point | None = None) -> Point:
    choices: list[Point] = []
    uncertain: list[tuple[Point, bool]] = []
    for x, y, w, h in nameplates(frame):
        if 21 <= w <= 190 and 9 <= h <= 30:
            p = Point(float(x + w / 2), float(y + h / 2 + 37))
            if near is None or near.distance(p) < 85:
                # 离屏时被固定在边缘的名牌也可能宽度正常。
                inner = 175 < p.x < 1080 and 150 < p.y < 530
                if inner and 45 <= w <= 120:
                    choices.append(p)
                else:
                    uncertain.append((p, x <= 85 or x + w >= 1180))
    if uncertain:
        anchor = arrow_anchor(frame)
        if anchor is not None and (near is None or near.distance(anchor) < 85):
            for p, clipped in uncertain:
                if clipped and abs(p.y - anchor.y) < 5 and abs(p.x - anchor.x) < 20:
                    choices.append(anchor)
                elif p.distance(anchor) < 5:
                    choices.append(p)
    if len(choices) != 1:
        raise OrchardError("地图上的角色标记不唯一，请移开遮挡或调整地图范围")
    return choices[0]


def map_open(frame: Frame, view: GameViewport) -> bool:
    """底栏和关闭图标使用两个独立的边缘锚点，在裁取地图参考带前检查。"""
    def crop(roi: tuple[int, int, int, int], anchor: int) -> Frame:
        x, y, w, h = view.hud_roi(scale_vertical_roi(roi, view.vertical_scale, anchor_y=anchor))
        return frame[y:y+h, x:x+w]

    badge = crop((50, 609, 330, 45), 720)
    close = crop((1180, 10, 70, 62), 0)
    orange = (badge[:, :, 2] > 180) & (badge[:, :, 1] > 110) & (badge[:, :, 0] < 150)
    return bool(orange.mean() > .04 and (close.min(axis=2) > 200).mean() > .016)


def locate(base: Frame, current: Frame, goal: Point | None,
           refine: Callable[[Frame, Frame, Point, Frame], Point] | None = None) -> Point:
    """地图平移后用分散的地标配准，排除固定按钮与重复树冠造成的伪匹配。"""
    center = base[200:360, 531:794]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(current, center, cv2.TM_CCOEFF_NORMED))
    if score >= .88 and center.std() > 10 and abs(x - 531) <= 8 and abs(y - 200) <= 8:
        mark = player(current, near=goal)
        return Point(mark.x - x + 531, mark.y - y + 200)
    mat = register(base, current)
    mark = player(current)
    result = project(mat, mark)
    if refine is not None and result.distance(mark) > 45:
        result = refine(base, current, mark, mat)
    if goal is not None and result.distance(goal) > 85:
        raise OrchardError("地图位置变化过大")
    return result


@dataclass(frozen=True)
class OrchardLocator:
    base: Frame
    canvas: Frame
    edge_hints: list[Point]

    def position(self, frame: Frame, goal: Point | None = None) -> Point:
        try:
            return locate(self.base, frame, goal, local_canopy_fit)
        except OrchardError:
            hints = [goal] if goal is not None else self.edge_hints
            if not hints:
                raise

        # 同一区域的目标共用一次配准。不同视野都能匹配却给出不同落点时拒绝起步。
        windows: list[tuple[int, int]] = []
        matched: Point | None = None
        for hint in hints:
            x = max(0, min(self.canvas.shape[1] - 1280, round(hint.x + OX) - 640))
            y = max(0, min(self.canvas.shape[0] - 720, round(hint.y + OY) - 360))
            if any(abs(x - u) <= 280 and abs(y - v) <= 110 for u, v in windows):
                continue
            windows.append((x, y))
            patch = self.canvas[y:y+720, x:x+1280]
            try:
                local = locate(patch, frame, None, local_canopy_fit)
            except OrchardError:
                continue
            at = Point(local.x + x - OX, local.y + y - OY)
            if not any(at.distance(p) <= 85 for p in hints):
                continue
            if matched is not None and matched.distance(at) > 5:
                raise OrchardError("地图边缘定位不唯一")
            matched = at
        if matched is None:
            raise OrchardError("人物偏离规划路径或地图边缘无法定位")
        return matched
