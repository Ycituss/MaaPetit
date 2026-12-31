"""拼接 M 地图，生成本地选树页，按可见地面规划到树旁的路线。"""
from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from ..img_types import Frame
from . import OrchardError, Point, Tree, aligned, mask_map_ui, nameplates, project, register

# 第一张地图的原点映射到画布中部。仅拷贝可见地形，留黑区域不可走。
OX, OY = 1024, 800
ATLAS_SIZE = (720 + 2 * OY, 1280 + 2 * OX)
STEP = 6


def candidates(frame: Frame) -> list[Point]:
    """地图树冠的亮顶与南侧暗面。只作为候选，不能确定树龄。"""
    b, g, r = cv2.split(frame.astype(np.float32))
    green = cv2.boxFilter(g - np.maximum(b, r), -1, (12, 9))
    bright = cv2.boxFilter(g, -1, (13, 8))
    below = np.roll(cv2.boxFilter(g, -1, (12, 5)), -16, axis=0)
    score = bright - below
    peaks = (score == cv2.dilate(score, np.ones((21, 21), np.uint8))) & (score > 43) & (green > 8)
    ys, xs = np.where(peaks)
    return [Point(int(x) + 1, int(y) + 3) for x, y in zip(xs, ys)
            if 92 < x < 1160 and 85 < y < 541 and not (x < 470 and y > 465)]


def local_canopy_fit(base: Frame, live: Frame, mark: Point, mat: Frame) -> Point:
    """用角色周围分散且双向最近的树冠修正大范围拖图的局部偏差。"""
    here = np.array([mark.x, mark.y])
    a = np.array([[p.x, p.y] for p in candidates(live) if mark.distance(p) <= 145], np.float32)
    estimate = project(mat, mark)
    b = np.array([[p.x, p.y] for p in candidates(base) if estimate.distance(p) <= 185], np.float32)
    if min(len(a), len(b)) < 8:
        raise OrchardError("拖图后附近的树冠参照不足")
    predicted = cv2.perspectiveTransform(a[None], mat)[0]
    dist = np.linalg.norm(predicted[:, None] - b[None], axis=2)
    indices = np.argmin(dist, axis=1)
    keep = (dist.min(axis=1) < 14.) & (np.argmin(dist, axis=0)[indices] == np.arange(len(a)))
    src, dst = a[keep], b[indices[keep]]
    if len(src) < 8:
        raise OrchardError("树冠与参考地图未能一一匹配")
    fit, good = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=3.)
    if fit is None or good is None or good.sum() < 8 or good.mean() < .6:
        raise OrchardError("附近树冠位移不一致")
    hull = cv2.convexHull(src[good.ravel() > 0])
    if cv2.contourArea(hull) < 2200 or cv2.pointPolygonTest(hull, (mark.x, mark.y), True) < -18:
        raise OrchardError("拖图后的参照物未覆盖角色附近")
    q = fit[:, :2] @ here + fit[:, 2]
    adjusted = Point(float(q[0]), float(q[1]))
    if (not np.isfinite(fit).all() or np.linalg.norm(fit[:, :2] - np.eye(2), ord=2) > .28
            or adjusted.distance(estimate) >= 14):
        raise OrchardError("局部坐标与地图比例不一致")
    return adjusted


def sanitized(frame: Frame) -> Frame:
    """去掉名牌和固定界面的地图。右下角的 UID 在 `mask_map_ui` 裁掉的下沿里。"""
    result = frame.copy()
    for x, y, w, h in nameplates(frame):
        center = x + w // 2
        radius = max(80, w // 2 + 10)
        result[y-8:y+h+8, max(0, center-radius):center+radius+1] = 0
    mask_map_ui(result)
    return result


class Atlas:
    def __init__(self, first: Frame):
        self.image = np.zeros((*ATLAS_SIZE, 3), np.uint8)
        self.frames: list[tuple[Frame, Frame]] = []
        self._landmarks: list[Point] = []
        self.add(first)

    @property
    def points(self) -> list[Point]:
        """用户只能看到拼接后仍像树的点。配准保留全部地标，避免密林边缘丢定位。"""
        return [p for p in self._landmarks if self._has_crown(p)]

    def _has_crown(self, point: Point) -> bool:
        x, y = round(point.x + OX), round(point.y + OY)
        if not (22 <= x < self.image.shape[1] - 22 and 20 <= y < self.image.shape[0] - 18):
            return False

        def sample(dx: int, dy: int) -> tuple[float, float, float]:
            # 未覆盖的黑色像素没有观测值，不能当作树旁的暗边。
            region = self.image[y+dy-4:y+dy+4, x+dx-5:x+dx+6]
            b, g, r, _ = cv2.mean(region, mask=region[:, :, 1])
            return float(b), float(g), float(r)

        # 树冠下方约 15px 处应有局部暗面。按相对亮度判断，容许夜间偏红的阴影。
        b, top, r = sample(0, -1)
        blue, base, red = sample(0, 14)
        contrast = top - base
        if not base or contrast < max(18, .45 * top) or top < max(r, b) + 5 or max(red, blue) > 1.4 * base:
            return False
        if r < .55 * top and sample(0, -15)[1] > .85 * top:
            return False
        # 断崖和屋檐的暗边常向左右连续延伸，跨过一个冠幅后仍有近似落差。
        for dx in (-16, 16):
            side = sample(dx, 14)[1]
            if not side:
                continue
            if side < .7 * base or (sample(dx, -1)[1] - side > .85 * contrast and side < 1.2 * base):
                return False
        return True

    def _fill_nameplate(self, frame: Frame, clean: Frame) -> bool:
        """同一地图视野中角色移动后，用新观测补齐此前被名牌遮挡的地面。"""
        base = self.frames[0][0]
        shared = (base[:, :, 1] > 0) & (clean[:, :, 1] > 0)
        if np.count_nonzero(shared) < 300000:
            return False
        # 只有未平移的同一幅地图才可以逐像素补齐，保留原有观测。
        diff = cv2.absdiff(base, clean).max(axis=2)
        if np.count_nonzero(shared & (diff > 22)) > .06 * np.count_nonzero(shared):
            return False
        canvas = self.image[OY:OY+720, OX:OX+1280]
        fill = (canvas[:, :, 1] == 0) & (clean[:, :, 1] > 0)
        if np.count_nonzero(fill) > 120:
            canvas[fill] = clean[fill]
            for p in candidates(frame):
                if fill[int(p.y), int(p.x)] and all(p.distance(other) >= 15 for other in self._landmarks):
                    self._landmarks.append(p)
        return True

    def add(self, frame: Frame) -> bool:
        clean = sanitized(frame)
        mat = np.eye(3, dtype=np.float64)
        if self.frames:
            if self._fill_nameplate(frame, clean):
                return False
            # 优先匹配首帧减少累计漂移，失败才尝试邻接视野。
            for ref, prev in [self.frames[0], *reversed(self.frames[1:])]:
                try:
                    mat = prev @ register(ref, clean)
                    center = project(mat, Point(640, 360))
                    if any(center.distance(project(m, Point(640, 360))) < 45 for _, m in self.frames):
                        return False
                    for corner in (Point(100, 100), Point(1150, 540)):
                        project(mat, corner)
                    break
                except OrchardError:
                    continue
            else:
                return False
        self.frames.append((clean, mat))
        offset = np.array([[1., 0, OX], [0., 1., OY], [0., 0., 1.]])
        warp = cv2.warpPerspective(clean, offset @ mat, (self.image.shape[1], self.image.shape[0]))
        empty = (self.image[:, :, 1] == 0) & (warp[:, :, 1] > 0)
        self.image[empty] = warp[empty]
        for p in candidates(frame):
            if clean[int(p.y), int(p.x), 1] == 0:
                continue
            try:
                point = project(mat, p)
            except OrchardError:
                continue
            if all(point.distance(other) >= 15 for other in self._landmarks):
                self._landmarks.append(point)
        return True


def version(base: bytes, canvas: bytes) -> str:
    return hashlib.sha256(base + canvas).hexdigest()[:12]


def publish(folder: Path, atlas: Atlas, start: Point) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    base = cv2.imencode(".png", atlas.frames[0][0])[1].tobytes()
    canvas = cv2.imencode(".png", atlas.image)[1].tobytes()
    token = version(base, canvas)
    _replace(folder / "base.png", base)
    _replace(folder / "atlas.png", canvas)
    image = base64.b64encode(cv2.imencode(".jpg", atlas.image)[1]).decode("ascii")
    points = [[round(p.x + OX), round(p.y + OY)] for p in atlas.points]
    state = dict(version=token, image=image, points=points, start=[round(start.x + OX), round(start.y + OY)],
                 origin=[OX, OY], views=len(atlas.frames))
    path = folder / "picker.html"
    _write_picker(path, state)
    return path


def _write_picker(path: Path, state: Mapping[str, object]) -> None:
    page = Path(__file__).with_name("orchard_picker.html").read_text(encoding="utf8")
    safe = json.dumps(state, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    _replace(path, page.replace("__MAP_DATA__", safe).encode("utf8"))


def _replace(path: Path, payload: bytes) -> None:
    temp = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        temp.write_bytes(payload)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def update_progress(folder: Path, token: str, day: str, markers: list[list[object]], *,
                    legend: Mapping[str, tuple[str, str]] | None = None) -> None:
    """图例由调用方提供。页面不是记录来源，缺失或损坏时留给下次扫描重建。"""
    path = folder / "picker.html"
    try:
        _, sep, raw = path.read_text(encoding="utf8").partition("const data=")
        if not sep:
            return
        state, _ = json.JSONDecoder().raw_decode(raw)
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return
    if isinstance(state, dict) and state.get("version") == token:
        state["progress"] = {"day": day, "trees": markers, "legend": dict(legend or {})}
        _write_picker(path, state)


@dataclass(frozen=True)
class Selection:
    version: str
    trees: list[Point]
    blocked: list[Point]

    @property
    def edge_hints(self) -> list[Point]:
        """只用边缘目标确定搜索范围。树位本身不能充当人物坐标。"""
        return [p for p in self.trees if not (100 <= p.x < 1160 and 90 <= p.y < 540)
                or (p.x < 470 and p.y >= 475)]

    @classmethod
    def parse(cls, code: str) -> Selection:
        groups = code.strip().split("|")
        if len(groups) != 3 or len(code) > 3000 or not re.fullmatch("[0-9a-f]{12}", groups[0]):
            raise OrchardError("请复制完整的选树代码")

        def unpack(s: str) -> list[Point]:
            result = []
            for pair in s.split(";") if s else []:
                if not re.fullmatch("-?[0-9]{1,4},-?[0-9]{1,4}", pair):
                    raise OrchardError("坐标格式错误")
                x, y = map(int, pair.split(","))
                if not (0 <= x + OX < ATLAS_SIZE[1] and 0 <= y + OY < ATLAS_SIZE[0]):
                    raise OrchardError("目标超出地图范围")
                result.append(Point(x, y))
            return result

        trees, blocked = unpack(groups[1]), unpack(groups[2])
        if not 1 <= len(trees) <= 64 or len(blocked) > 100:
            raise OrchardError("请选择 1 至 64 棵树，禁行标记不超过 100 个")
        if any(a.distance(b) < 16 for i, a in enumerate(trees) for b in trees[i + 1:]):
            raise OrchardError("选中的树位重叠，请复核")
        return cls(groups[0], trees, blocked)

    def load(self, folder: Path) -> tuple[Frame, Frame]:
        try:
            base = (folder / "base.png").read_bytes()
            image = (folder / "atlas.png").read_bytes()
        except FileNotFoundError as error:
            raise OrchardError("缺少地图，请先留空选树码并扫描") from error
        if version(base, image) != self.version:
            raise OrchardError("选树代码与地图版本不一致，请打开最新选树页")

        def decode(data: bytes, size: tuple[int, int]) -> Frame:
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), 1) if data else None
            if frame is None or frame.shape[:2] != size:
                raise OrchardError("地图内容不完整，请重新扫描")
            return frame

        return decode(base, (720, 1280)), decode(image, ATLAS_SIZE)


type Cell = tuple[int, int]


def cell(p: Point) -> Cell:
    return (round((p.x + OX) / STEP), round((p.y + OY) / STEP))


def walkable(grid: Frame, point: Point) -> bool:
    x, y = cell(point)
    return 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1] and bool(grid[y, x])


def isolated_tint(atlas: Frame, floor: Frame, point: Point) -> bool:
    """识别黑夜树影边缘的弱蓝色格。只能用于退回相邻原站位，不能开放寻路。"""
    x, y = cell(point)
    if not (0 < x < floor.shape[1]-1 and 0 < y < floor.shape[0]-1):
        return False
    if floor[y, x] or np.count_nonzero(floor[y-1:y+2, x-1:x+2]) < 7:
        return False
    # 与 terrain 的 3×3 中值滤波加 5×5 腐蚀使用同一片 7×7 邻域。
    patch = atlas[y*STEP-3:y*STEP+4, x*STEP-3:x*STEP+4]
    if patch.shape != (7, 7, 3):
        return False
    b, g, r = cv2.split(patch.astype(np.int16))
    return bool((g > 18).all() and (b < g + 26).all() and (b < r + 80).all()
                and np.median(b) < 85 and cv2.medianBlur((b >= g + 18).astype(np.uint8), 3)[1:-1, 1:-1].any())


def clear_segment(grid: Frame, start: Point, end: Point) -> bool:
    """检查短直线所经过的格子。斜穿格角时两邻格都必须能走。"""
    prev_x, prev_y = cell(start)
    if not walkable(grid, start):
        return False
    steps = max(1, math.ceil(start.distance(end)))
    for i in range(1, steps + 1):
        p = Point(start.x + (end.x - start.x) * i / steps, start.y + (end.y - start.y) * i / steps)
        x, y = cell(p)
        if not walkable(grid, p) or not grid[prev_y, x] or not grid[y, prev_x]:
            return False
        prev_x, prev_y = x, y
    return True


def terrain(image: Frame, selection: Selection) -> tuple[Frame, Frame]:
    """保留禁行地面和树干两层，允许角色从刚砍完的树旁原路离开。"""
    b, g, r = cv2.split(image.astype(np.int16))
    # 水面、黑色未知区和强蓝色边缘不可通行。地图颜色不能证明两个格子等高。
    # 暗像素常来自树影。明暗按邻域多数票判断，弱蓝色边缘去噪，未知区和强蓝色逐像素否决。
    visible = ((g > 0) & (b < g + 26) & (b < r + 80)).astype(np.uint8)
    visible = cv2.bitwise_and(visible, cv2.medianBlur((b < g + 18).astype(np.uint8), 3))
    safe = cv2.erode(visible, np.ones((5, 5), np.uint8))
    safe = cv2.bitwise_and(safe, cv2.medianBlur((g > 18).astype(np.uint8), 5))
    floor = safe[::STEP, ::STEP].copy()
    for p in selection.blocked:
        cv2.circle(floor, cell(p), 4, (0,), -1)
    grid = floor.copy()
    for p in selection.trees:
        if not walkable(floor, p):
            raise OrchardError("所选树位落在禁行区、未扫描区域或水面，请重新选择")
        cv2.circle(grid, cell(p.tree_foot()), 1, (0,), -1)
    return grid, floor


class RouteBlocked(OrchardError):
    """已确认落点，但角色脚下的地面或前方路径不可通行。"""


class NoStand(OrchardError):
    """未发出新的移动指令。保留最近的有效定位，以便跳过不可达的补捡点。"""

    def __init__(self, at: Point):
        super().__init__("剩余目标没有可达的树旁站位，请检查禁行区、地形和扫描范围")
        self.at = at


def clear_of_neighbours(tree: Tree, at: Point, trees: list[Tree]) -> bool:
    """已尝试、未选入当前分段和复查过的树仍然占用地面。"""
    return all(other.name == tree.name or at.distance(other.foot()) > 14 for other in trees)


def next_stop(grid: Frame, start: Point, remaining: dict[str, Point], *,
              trees: list[Tree] | None = None,
              preferred: Tree | None = None, required_side: int | None = None,
              can_face: Callable[[Tree, Point], bool] | None = None) -> tuple[Tree, list[Point]]:
    """一次多目标 Dijkstra，取最短可达站位。每次仅执行下一小段，再根据实测位置重算。"""
    h, w = grid.shape
    def allowed(c: Cell) -> bool:
        return 0 <= c[0] < w and 0 <= c[1] < h and bool(grid[c[1], c[0]])
    source = cell(start)
    if not allowed(source):
        raise RouteBlocked("起点不在已知可通行区域")
    if trees is None:
        trees = [Tree(k, p, 1, 40.) for k, p in remaining.items()]
    catalog = {t.name: t for t in trees}
    goals: dict[Cell, Tree] = {}
    for name, point in remaining.items():
        if name not in catalog or catalog[name].center != point:
            raise OrchardError("目标与树位清单不符")
        for side in (1, -1):
            if required_side is not None and side != required_side:
                continue
            tree = replace(catalog[name], side=side)
            dest = cell(tree.stand())
            usable = (allowed(dest) and clear_of_neighbours(tree, tree.stand(), trees)
                      and (can_face is None or can_face(tree, tree.stand())))
            if (required_side is not None or can_face is not None) and not usable:
                # 巡收或背面补捡时允许停靠相邻格，仍须正对目标且远离其他树干。
                for x in range(dest[0] - 1, dest[0] + 2):
                    for y in range(dest[1] - 1, dest[1] + 2):
                        spot = Point(x * STEP - OX, y * STEP - OY)
                        if (allowed((x, y)) and ((x, y) not in goals or tree == preferred)
                                and aligned(spot, tree, [tree]) and spot.distance(tree.foot()) <= 17
                                and (can_face is None or can_face(tree, spot))
                                and clear_of_neighbours(tree, spot, trees)):
                            goals[x, y] = tree
            if usable and (dest not in goals or tree == preferred):
                goals[dest] = tree
    queue = [(0., source)]
    costs = {source: 0.}
    parent: dict[Cell, Cell] = {}
    alternate: Cell | None = None
    while queue:
        cost, here = heapq.heappop(queue)
        if cost > costs[here]:
            continue
        if alternate is not None and cost > costs[alternate] + 2.:
            break
        if here in goals:
            # 同一棵树的两侧距离很接近时保留原站位，避免定位抖动造成来回绕树。
            if preferred is None or goals[here] == preferred:
                alternate = here
                break
            if alternate is None:
                alternate = here
        x, y = here
        for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
            nxt = x + dx, y + dy
            if not (allowed(nxt) and allowed((x + dx, y)) and allowed((x, y + dy))):
                continue
            value = cost + (1.414 if dx and dy else 1.)
            if value < costs.get(nxt, math.inf):
                parent[nxt], costs[nxt] = here, value
                heapq.heappush(queue, (value, nxt))
    if alternate is None:
        raise NoStand(start)
    result = goals[alternate]
    path = []
    here = alternate
    while here != source:
        path.append(Point(here[0] * STEP - OX, here[1] * STEP - OY))
        here = parent[here]
    return result, list(reversed(path))
