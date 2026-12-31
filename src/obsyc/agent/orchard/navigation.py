"""林区短程导航。只接收地图观测和已执行动作，不持有游戏窗口或输入设备。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

from ..img_types import Frame
from . import MotionHistory, OrchardError, Point, Pulse, Tree, aligned, movement
from .map import (NoStand, OX, OY, RouteBlocked, STEP, cell, clear_of_neighbours,
                  clear_segment, isolated_tint, next_stop, walkable)

# 只有完整执行并重新定位的动作才能进入位移历史。
Travel = Callable[[tuple[Pulse, ...], Point], Point]


@dataclass(frozen=True)
class Approach:
    tree: Tree
    at: Point
    facing: tuple[Pulse, ...]


def facing_steps(tree: Tree, at: Point, heading: int, interval: int, *,
                 approaching: bool = False) -> tuple[Pulse, ...]:
    """在树旁正对树干。延续同向横移时减去起步时间，不再追加固定的大步。"""
    if heading not in (-1, 1) or not 40 <= interval <= 200 or not aligned(at, tree, [tree]):
        raise OrchardError("未能确认正对树干的站位")
    gap = abs(tree.center.x - at.x)
    duration = round(min(385, max(90, gap * 23 - (65 if approaching else 20))))
    n = math.ceil(duration / min(180, interval))
    edges = [round(duration * i / n) for i in range(n + 1)]
    return tuple(Pulse(right_ms=tree.side * heading * (b - a), duration_ms=b - a)
                 for a, b in zip(edges, edges[1:]))


def _in_range(a: Point, b: Point) -> bool:
    # 为位移校正留出余量，长路线只执行看得清的第一小段。
    return abs(b.x - a.x) <= 36 and abs(b.y - a.y) <= 46 and a.distance(b) <= 48


def _waypoint(grid: Frame, at: Point, tree: Tree, path: list[Point], *, direct: bool = True) -> Point:
    goal = tree.stand()
    if direct and _in_range(at, goal) and clear_segment(grid, at, goal):
        return goal
    for point in reversed(path[:9]):
        if _in_range(at, point) and clear_segment(grid, at, point):
            return point
    if not path:
        # 量化后已在替代站位的格子内，但实际落点可能仍偏离树干几像素。
        x, y = cell(at)
        center = Point(x * STEP - OX, y * STEP - OY)
        if aligned(center, tree, [tree]) and clear_segment(grid, at, center):
            return center
    raise OrchardError("无法确认下一段路线的地面")


class Route:
    """每次只交付一棵已对齐的树。执行方反馈实际落点，走位期间保持同一目标。"""

    def __init__(self, trees: list[Tree], attempted: set[str], *, heading: int, interval: int,
                 grid: Frame, floor: Frame, atlas: Frame | None = None):
        if grid.shape != floor.shape:
            raise OrchardError("地面与树木地图不一致")
        self.trees = trees
        self.remaining = {t.name: t.center for t in trees if t.name not in attempted}
        self.heading, self.interval = heading, interval
        self.grid, self.floor = grid, floor
        self.atlas = atlas
        self.last_stand: Point | None = None
        self.history = MotionHistory()
        self.overshoots = 0
        self.last: Tree | None = None

    def _check_landing(self, start: Point, goal: Point, at: Point) -> None:
        if start.distance(goal) < 15:
            return
        distance = start.distance(goal)
        beyond = ((goal.x - start.x) * (at.x - goal.x) + (goal.y - start.y) * (at.y - goal.y)) / distance
        self.overshoots = self.overshoots + 1 if beyond > max(5., distance * .18) else 0
        if self.overshoots >= 2:
            self.history.history.clear()
            self.overshoots = 0

    def _near_tree(self, tree: Tree, a: Point, b: Point) -> bool:
        """只忽略当前树自身的占位，水边、禁行区和相邻树始终有效。"""
        if not clear_segment(self.floor, a, b):
            return False
        for other in self.trees:
            if other.name == tree.name:
                continue
            foot = other.foot()
            if a.distance(foot) > a.distance(b) + 10:
                continue
            ox, oy = cell(foot)
            steps = max(1, math.ceil(a.distance(b)))
            for i in range(steps + 1):
                x, y = cell(Point(a.x + (b.x - a.x) * i / steps, a.y + (b.y - a.y) * i / steps))
                if abs(x - ox) + abs(y - oy) <= 1:
                    return False
        return True

    def _depart(self, at: Point, tree: Tree | None, travel: Travel) -> Point:
        if walkable(self.grid, at):
            return at
        previous = self.last_stand
        if (self.atlas is not None and previous is not None
                and tree is not None and tree == self.last and walkable(self.grid, previous)
                and 2 <= at.distance(previous) <= 8 and tree.side * (tree.center.x - at.x) >= 8
                and tree.side * (tree.center.x - previous.x) >= 8
                and isolated_tint(self.atlas, self.floor, at)):
            x, y = cell(at)
            px, py = cell(previous)
            if abs(px - x) + abs(py - y) == 1:
                # 不修改任一通行格。只允许回退到刚刚实际站过的相邻位置，必须再次开图确认。
                new = travel(tuple(movement(at, previous, self.heading, self.interval)), previous)
                if walkable(self.grid, new) and new.distance(previous) <= 5:
                    return new
                raise OrchardError("未能退回上一个有效站位")
        if (tree is not None and tree == self.last
                and walkable(self.floor, at) and tree.side * (tree.center.x - at.x) < -2):
            # 擦过树干后可能已经站到了另一侧。只从实测所在侧退出，不能横穿树干返回。
            tree = Tree(tree.name, tree.center, -tree.side, tree.spacing)
        if tree is None or tree.side * (tree.center.x - at.x) < -2:
            raise RouteBlocked("起点不在已知可通行区域")
        x, y = cell(at)
        tx, ty = cell(tree.foot())
        if abs(x - tx) + abs(y - ty) > 1:
            raise RouteBlocked("起点不在已知可通行区域")
        # 量化误差或惯性可能让人物落在刚接近的树干内。只能沿来路退出，不能打通障碍。
        for attempt in range(2):
            distances = (18, 16, 14, 12) if attempt else (15, 13, 11)
            for distance in distances:
                dest = Point(tree.center.x - tree.side * distance, at.y)
                if walkable(self.grid, dest) and self._near_tree(tree, at, dest):
                    break
            else:
                break
            pulses = tuple(movement(at, dest, self.heading, self.interval))
            if not pulses:
                break
            new = travel(pulses, dest)
            advance = tree.side * (at.x - new.x)
            if (not attempt and new.distance(at) < 2 and walkable(self.floor, new)
                    and (advance >= 0 or (new.distance(at) < .5 and cell(at) == cell(new)
                                          and tree.side * (tree.center.x - new.x) >= STEP))):
                # 同一格内不足半像素的配准抖动也可能是原地转身，只在明确同侧时补一次。
                at = new
                if walkable(self.grid, at):
                    return at
                continue
            if new.distance(dest) > 10 or advance < 1:
                break
            at = new
            if walkable(self.grid, at):
                return at
        raise RouteBlocked("无法安全离开上一棵树，请确认位置")

    def _can_face(self, tree: Tree, at: Point) -> bool:
        # 最后靠近的八像素以内是树干自身的碰撞范围。
        gap = tree.side * (tree.center.x - at.x)
        edge = Point(at.x + tree.side * max(0., gap - 8.), at.y)
        return aligned(at, tree, self.trees) and self._near_tree(tree, at, edge)

    def _can_recheck(self, tree: Tree, at: Point) -> bool:
        return (3 <= tree.side * (tree.center.x - at.x) <= 17 and abs(at.y - tree.foot().y) <= 8
                and at.distance(tree.foot()) <= 17 and self._near_tree(tree, at, at)
                and clear_of_neighbours(tree, at, self.trees))

    def _successor(self, grid: Frame, at: Point) -> tuple[Tree, list[Point]]:
        """同列相邻树优先，走到尽头再找同一行的邻列。无路时退回全局寻路。"""
        if self.last:
            last = self.last.center
            adjacent, across = {}, {}
            for name, point in self.remaining.items():
                dx, dy = abs(point.x - last.x), abs(point.y - last.y)
                if dx <= 9 and 24 <= dy <= 46:
                    adjacent[name] = point
                if dy <= 13 and 28 <= dx <= 50:
                    across[name] = point
            for subset in (adjacent, across):
                if subset:
                    try:
                        tree, path = next_stop(grid, at, subset, trees=self.trees, can_face=self._can_face)
                        if len(path) <= 15:
                            return tree, path
                    except NoStand:
                        continue
        return next_stop(grid, at, self.remaining, trees=self.trees, can_face=self._can_face)

    def _brake(self, at: Point, goal: Point, tree: Tree) -> Point:
        """靠近未知区时先在安全段内减速，复测后用短步完成最后一段。"""
        x, y = cell(goal)
        if (x > 0 and y > 0 and x + 1 < self.floor.shape[1] and y + 1 < self.floor.shape[0]
                and self.floor[y-1:y+2, x-1:x+2].all()):
            return goal
        # 格子边缘距离禁行区可能不到一个像素。用仍可对齐的格心消除取整误差。
        center = Point(x * STEP - OX, y * STEP - OY)
        if aligned(center, tree, self.trees) and clear_segment(self.grid, at, center):
            goal = center
        if at.distance(goal) <= 19:
            return goal
        distance = at.distance(goal)
        # 格角量化可能拒绝第一处减速点。沿原线每次再退一格，保留可核验的短步。
        for margin in range(14, math.ceil(distance - 4), STEP):
            k = margin / distance
            intermediate = Point(goal.x + k * (at.x - goal.x), goal.y + k * (at.y - goal.y))
            if clear_segment(self.grid, at, intermediate):
                return intermediate
        raise OrchardError("靠近未知区域时找不到安全减速点")

    def _correctable(self, start: Point, goal: Point, end: Point) -> bool:
        """允许一次同向但步长异常的复位。横向漂移、反向与越过不明区域均停止。"""
        if (not clear_segment(self.grid, start, end)
                or not clear_segment(self.grid, end, goal) or end.distance(goal) > 24):
            return False
        planned = complex(goal.x - start.x, goal.y - start.y)
        moved = complex(end.x - start.x, end.y - start.y)
        if not planned or abs(moved) < 2:
            return False
        ratio = moved / planned
        return .05 <= ratio.real <= 1.9 and abs(ratio.imag) <= min(.2, ratio.real * .3)

    def _avoid_stall(self, at: Point, goal: Point) -> bool:
        """只在本次巡收里封住受阻方向的相邻格，保留原始地图和所有禁行区。"""
        if not walkable(self.grid, at):
            return False
        x, y = cell(at)
        dx, dy = goal.x - at.x, goal.y - at.y
        if max(abs(dx), abs(dy)) < STEP * .75 or min(abs(dx), abs(dy)) > .6 * max(abs(dx), abs(dy)):
            return False
        if abs(dx) > abs(dy):
            cells = [(x + (1 if dx > 0 else -1), y + k) for k in (-1, 0, 1)]
        else:
            cells = [(x + k, y + (1 if dy > 0 else -1)) for k in (-1, 0, 1)]
        h, w = self.grid.shape
        if not all(0 <= u < w and 0 <= v < h for u, v in cells):
            return False
        self.grid, self.floor = self.grid.copy(), self.floor.copy()
        for u, v in cells:
            self.grid[v, u] = self.floor[v, u] = 0
        self.history.history.clear()
        return True

    def approach(self, start: Point, travel: Travel, *,
                 prepare: Callable[[tuple[Pulse, ...]], tuple[Pulse, ...]] | None = None,
                 back_of: Tree | None = None) -> Approach:
        """折返只能去已处理树位的另一侧，不生成朝向动作，也不消耗待砍队列。"""
        targets, required_side = self.remaining, None
        check_face = self._can_face if back_of is None else self._can_recheck
        if back_of is not None:
            if (back_of.name in targets
                    or not any(t.name == back_of.name and t.center == back_of.center for t in self.trees)):
                raise OrchardError("缺少已处理的树位或折返地图")
            targets, required_side = {back_of.name: back_of.center}, -back_of.side
        if not targets:
            raise OrchardError("没有剩余树位")
        at = self._depart(start, self.last, travel)
        if back_of is None:
            tree, path = self._successor(self.grid, at)
        else:
            tree, path = next_stop(self.grid, at, targets, trees=self.trees,
                                   required_side=required_side, can_face=check_face)
        stalls = 0
        approaching = False
        backed_out = False
        detoured = False
        corrected_once = False
        for _ in range(45):
            if back_of is not None and self._can_recheck(tree, at):
                self.last = tree
                self.last_stand = at
                return Approach(tree, at, ())
            if back_of is None and self._can_face(tree, at):
                face = facing_steps(tree, at, self.heading, self.interval, approaching=approaching)
                del self.remaining[tree.name]
                self.last = tree
                self.last_stand = at
                return Approach(tree, at, face)
            direct = (clear_of_neighbours(tree, tree.stand(), self.trees)
                      and check_face(tree, tree.stand()))
            dest = _waypoint(self.grid, at, tree, path, direct=direct)
            dest = self._brake(at, dest, tree)
            corrected = self.history.correct(at, dest)
            if not clear_segment(self.grid, at, corrected):
                corrected = dest
            pulses = tuple(movement(at, corrected, self.heading, self.interval))
            if not pulses:
                raise OrchardError("站位过近且无法确认朝向")
            if prepare is not None:
                pulses = prepare(pulses)
            new = travel(pulses, dest)
            self.history.record(tree, at, new, pulses, self.heading)
            self._check_landing(at, dest, new)
            stalls = stalls + 1 if new.distance(at) < 2 else 0
            if stalls >= 2 and not check_face(tree, new):
                if (detoured or back_of is not None
                        or not self._avoid_stall(new, dest)):
                    raise RouteBlocked("连续两次移动无进展，请检查朝向、地形和障碍")
                # 保留当前目标，至多重规划一次。新路径必须绕开刚才的方向。
                at, stalls, detoured, approaching = new, 0, True, False
                tree, path = next_stop(self.grid, at, {tree.name: tree.center}, trees=self.trees,
                                       can_face=check_face)
                continue
            if not stalls and new.distance(dest) > max(12., at.distance(dest) * .8):
                if corrected_once or not self._correctable(at, dest, new):
                    raise OrchardError("移动方向或距离与计划不符，请重新定位")
                corrected_once = True
                self.history.history.clear()
            approaching = tree.side * (new.x - at.x) > max(2., abs(new.y - at.y))
            at = new
            if not check_face(tree, at):
                if not walkable(self.grid, at) and not backed_out:
                    at = self._depart(at, tree, travel)
                    approaching = False
                    backed_out = True
                tree, path = next_stop(self.grid, at, {tree.name: tree.center},
                                       trees=self.trees, preferred=tree, required_side=required_side,
                                       can_face=check_face)
        raise OrchardError("未能确认正对树干的站位")

    def realign(self, visit: Approach, travel: Travel) -> Approach:
        """遮挡时先复测，只允许从当前树干同侧退回通道一次。"""
        tree = visit.tree
        if tree != self.last or visit.at != self.last_stand or tree.name in self.remaining:
            raise OrchardError("树位已切换，停止调整")
        at = travel((), tree.foot())
        gap = tree.side * (tree.center.x - at.x)
        stand = Point(tree.center.x - tree.side * 14, tree.foot().y + self.heading)
        if (not 2 <= gap <= 12 or at.distance(stand) > 15
                or not self._near_tree(tree, at, stand) or not self._can_face(tree, stand)
                or not walkable(self.grid, stand) or not clear_of_neighbours(tree, stand, self.trees)):
            raise RouteBlocked("树旁没有安全的后退空间，未挥斧")
        new = travel(tuple(movement(at, stand, self.heading, self.interval)), stand)
        # 原图能确认地面和其它树干的间距时，不因当前树的占位格取整而拒绝对齐。
        if (tree.side * (at.x - new.x) < 1 or abs(tree.foot().y - new.y) > 4
                or tree.side * (tree.center.x - new.x) < 8
                or not self._near_tree(tree, at, new) or not self._can_face(tree, new)
                or not clear_of_neighbours(tree, new, self.trees)):
            raise RouteBlocked("未确认退回通道并正对树干，未挥斧")
        self.last_stand = new
        return Approach(tree, new, facing_steps(tree, new, self.heading, self.interval))

    def front_pickup(self, tree: Tree, at: Point, travel: Travel) -> Point | None:
        """背面没有提示时，只试一次向地图南侧树脚靠近。折返不生成转身或挥斧动作。"""
        if (self.last != tree or tree.name in self.remaining or not self._can_recheck(tree, at)
                or not walkable(self.grid, at)):
            return None
        foot = tree.foot()
        for reach in (8., 10., 11.):
            goal = Point(foot.x - tree.side * reach, foot.y + 10)
            if (not 3 <= at.distance(goal) <= 19 or not clear_segment(self.grid, at, goal)
                    or not clear_of_neighbours(tree, goal, self.trees)
                    or not self.near_target(tree, goal)):
                continue
            steps = tuple(movement(at, goal, self.heading, self.interval))
            measured = travel(steps, goal)
            if (measured.distance(goal) > 5 or not clear_segment(self.grid, at, measured)
                    or not clear_of_neighbours(tree, measured, self.trees)
                    or not self.near_target(tree, measured)):
                raise RouteBlocked("树前复查偏离站位，保留待捡记录")
            self.last_stand = measured
            return measured
        return None

    def near_target(self, tree: Tree, at: Point) -> bool:
        if self.last != tree or at.distance(tree.foot()) > 15:
            return False
        return (self._near_tree(tree, at, at)
                and all(t.name == tree.name or at.distance(t.foot()) > at.distance(tree.foot()) + 2
                        for t in self.trees))
