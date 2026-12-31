"""Fill empty map squares from a snapshot of the workbench layout."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from math import ceil, dist, remainder
import sys

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.file_io import read_json, write_json
from obsyc.agent.flower_vision import (
    BOTTOM_SHADE_Y, HEADER_BOTTOM, Grid, Point, Stack, camera_moved, drop_visible, grid_near,
    over_load_meter, preview_center, vision_for,
)
from obsyc.agent.game_view import REFERENCE_VIEWPORT, DisplayProfile, GameViewport
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root


class PlacementError(Exception):
    """A visual check failed. Leave the construction screen to the player."""


@dataclass(frozen=True)
class TilePreview:
    center: Point
    blocked: bool = False


@dataclass(frozen=True)
class Target:
    name: str
    col: int
    row: int

    @property
    def label(self):
        return f"第 {self.row+1} 行第 {self.col+1} 列"


def inventory_counts(stacks, required: Counter[str] | None = None):
    """Overlapping pages repeat cards. A bud and a flowering plant are distinct stacks."""
    seen = {}
    uncertain = set()
    for stack in stacks:
        if required is not None and stack.name not in required:
            continue
        key = stack.name, stack.bud
        if not stack.count:
            uncertain.add(key)
        elif key in seen and seen[key] != stack.count:
            raise PlacementError(f"{stack.name}的两次库存读数不一致，请重新检测。")
        else:
            seen[key] = stack.count
    incomplete = {key[0] for key in uncertain if key not in seen}
    totals = Counter()
    for (name, _), count in seen.items():
        if name not in incomplete:
            totals[name] += count
    if required is not None:
        problems = []
        for name, need in required.items():
            have = totals[name]
            if name in incomplete:
                problems.append(f"{name}需 {need} 株，库存数量未读清")
            elif have < need:
                problems.append(f"{name}需 {need} 株，识别到 {have} 株，缺 {need-have} 株")
        if problems:
            raise PlacementError("库存核对未通过，整阵未摆放。" + "；".join(problems) + "。")
    return dict(totals)


def parse_targets(params, names) -> list[Target]:
    rows, cols, cells = (params.get(k) for k in ("rows", "cols", "cells"))
    if (type(rows) is not int or type(cols) is not int or min(rows, cols) < 1
            or not isinstance(cells, list) or len(cells) != rows * cols
            or any(c is not None and (not isinstance(c, str) or c not in names) for c in cells)):
        raise PlacementError("排阵数据或花色无效，请重新计算。")
    obstacles = params.get("obstacles", [])
    if not isinstance(obstacles, list) or (obstacles and len(obstacles) != len(cells)):
        raise PlacementError("地形数据与阵型尺寸不一致，请重新计算。")
    targets = [Target(c, i % cols, i // cols) for i, c in enumerate(cells)
               if isinstance(c, str) and not (obstacles and obstacles[i])]
    if not targets:
        raise PlacementError("当前阵型没有需要摆放的花。")
    return targets


MAX_PLACEMENT_SIDE = 15
MAX_PREVIEW_RETRIES = 2
MAX_TAB_RETRIES = 2
MAX_LEVEL_CONFIRM_ATTEMPTS = 6
DRAG_CLEARANCE_PX = 100
DRAG_SIDE = 60
DRAG_TOP = 50
DRAG_BOTTOM = 670
SCREEN_CENTER = (640, 360)  # The inventory and toolbar disappear while dragging.
MAP_CENTER = (640, 256)  # Between the construction toolbar and inventory, in 1280×720.


def drag_margin(client_height: int, viewport: GameViewport = REFERENCE_VIEWPORT) -> int:
    # At 1080p the old 50 px margin only clears 75 client pixels. Both edges pan.
    height = round(client_height * viewport.height / viewport.frame_size[1])
    return max(DRAG_TOP, ceil(DRAG_CLEARANCE_PX * 720 / (height or 1080)))


def pickup_side_margin(client_width: int, viewport: GameViewport = REFERENCE_VIEWPORT) -> int:
    width = round(client_width * viewport.content_size[0] / viewport.frame_size[0])
    return max(DRAG_SIDE, ceil(DRAG_CLEARANCE_PX * 1280 / (width or 1280)))


def drag_top_limit(client_height: int, viewport: GameViewport = REFERENCE_VIEWPORT) -> int:
    # At native 16:10, wide layouts can span the load meter. Pass below it
    # within the same tile. A letterboxed viewport still has 16:9 geometry.
    top = HEADER_BOTTOM if viewport.detected_profile == DisplayProfile.FULLSCREEN else DRAG_TOP
    return max(top, drag_margin(client_height, viewport))


def drag_point(point: Point, drag_top: int = DRAG_TOP, drag_bottom: int = DRAG_BOTTOM) -> Point:
    """Keep a held flower away from the camera scroll zones in 1280×720."""
    x, y = point
    y = max(drag_top, min(drag_bottom, y))
    # Move inward past either label only if reachable() confirms the same tile.
    if over_load_meter((x, y-1)):
        # Choose the nearer edge. At 1080p y=70 can round back into the meter.
        if HEADER_BOTTOM + 1 - y <= x - 895:
            y = HEADER_BOTTOM + 1
        else:
            x = 895
    elif y < HEADER_BOTTOM and 240 <= x < 248:
        x = 248  # Allow 5 px of grid fit error at the name boundary (245).
    return max(DRAG_SIDE, min(1280-DRAG_SIDE, x)), y


def same_tile(center: Point, point: Point, grid: Grid) -> bool:
    # Leave room for cursor rounding and slight perspective at the map edges.
    return (abs(center[0]-point[0]) <= .38*grid.right[0]
            and abs(center[1]-point[1]) <= .38*grid.down[1])


def reachable(center: Point, pointer: Point, grid: Grid) -> bool:
    # In the 1280×720 drag view, only the E/R hints extend below the item name.
    x, y = pointer
    name = x < 245 and y < HEADER_BOTTOM
    shortcuts = x < 120 and y < 130
    if name or shortcuts or over_load_meter(pointer):
        return False
    return same_tile(center, pointer, grid)


def can_preview(point: Point, grid: Grid, drag_top: int = DRAG_TOP, drag_bottom: int = DRAG_BOTTOM) -> bool:
    cursor = drag_point(point, drag_top, drag_bottom)
    # The central pitch can overestimate the distance to the top row. With
    # extra clearance on smaller windows, reserve the full tolerance for
    # pointer rounding and nudge before dragging instead of probing farther.
    x, y = point
    if drag_top == DRAG_TOP and cursor[1] == drag_top and y < drag_top and drag_top-y <= .44*grid.down[1]:
        return reachable((x, drag_top), cursor, grid)
    return reachable(point, cursor, grid)


def clear_of_controls(point: Point, pitch: float) -> bool:
    x, y = point
    top = max(24, round(pitch * .45)) if 390 <= x <= 875 else 110
    return 45 <= x <= 1160 and top <= y <= 488


def layout_points(grid: Grid, rows: int, cols: int, drag_top: int = DRAG_TOP, drag_bottom: int = DRAG_BOTTOM) -> list[Point]:
    """Fit the layout as close as possible to the center of the drag view."""
    pitch = grid.pitch
    radius = ceil(1280 / min(pitch, grid.down[1]))
    margin = round(grid.down[1] * .5)
    visible: dict[Point, Point] = {}
    for row in range(-radius, radius + 1):
        for col in range(-radius, radius + 1):
            x, y = grid.point(col, row)
            if not can_preview((x, y), grid, drag_top, drag_bottom):
                continue
            if margin <= y < 720-margin:
                visible[col, row] = (x, y)

    def distance_to_center(origin):
        x, y = visible[origin]
        u, v = grid.point(origin[0] + cols - 1, origin[1] + rows - 1)
        return dist(((x + u) / 2, (y + v) / 2), SCREEN_CENTER)

    if rows * cols > len(visible):
        return []
    fallback = []
    for left, top in sorted(visible, key=distance_to_center):
        if (left + cols - 1, top + rows - 1) not in visible:
            continue
        keys = [(left + c, top + r) for r in range(rows) for c in range(cols)]
        if all(k in visible for k in keys):
            points = [visible[k] for k in keys]
            if drag_top >= HEADER_BOTTOM or not any(over_load_meter(p) for p in points):
                return points
            if not fallback:
                fallback = points
    return fallback


def corner_indices(rows: int, cols: int) -> list[int]:
    # Clockwise, counting coincident corners of a single row/column only once.
    return list(dict.fromkeys((0, cols-1, rows*cols-1, (rows-1)*cols)))


def align_to_corners(points: list[Point], rows: int, cols: int, measured: dict[int, Point]) -> list[Point]:
    """Keep the projected lattice and interpolate only the measured corner offsets."""
    def offset(i: int) -> Point:
        x, y = points[i]
        u, v = measured.get(i, points[i])
        return u-x, v-y

    def blend(a: tuple[float, float], b: tuple[float, float], fraction: float) -> tuple[float, float]:
        return (a[0]+(b[0]-a[0])*fraction, a[1]+(b[1]-a[1])*fraction)

    # A clipped preview can reverse the apparent perspective on a narrow plot.
    # Bilinear offsets cannot amplify the corner errors. Masked corners add zero.
    tl, tr = offset(0), offset(cols-1)
    bl, br = offset((rows-1)*cols), offset(rows*cols-1)
    aligned: list[Point] = []
    for row in range(rows):
        v = row / max(1, rows-1)
        left, right = blend(tl, bl, v), blend(tr, br, v)
        for col in range(cols):
            u = col / max(1, cols-1)
            dx, dy = blend(left, right, u)
            x, y = points[row*cols+col]
            aligned.append((x+round(dx), y+round(dy)))
    return aligned


class FlowerPlacement:
    def __init__(self, rt: Runtime):
        self.rt = rt
        self.placed = 0
        self.last_confirmed: str = ""
        self.stage = ""
        self.checkpoint = None
        self.confirmed: list[int] = []
        self.unreadable = 0
        self.skipped: list[Target] = []
        self.preview_grid: Grid | None = None
        self._unreadable_preview = None
        self.pickup_side = DRAG_SIDE
        self.drag_top = DRAG_TOP
        self.drag_bottom = DRAG_BOTTOM
        self.occupied: Point | None = None
        self.map_frame = None
        self.stack_positions: dict[tuple[str, bool], float] = {}

    def log(self, message):
        self.rt.log(f"【自动摆阵】{message}")

    def capture(self):
        if self.rt.stopped:
            raise TaskStopped("已停止摆阵。")
        return self.rt.capture()

    def move(self, point, delay=.18):
        if not self.rt.move(*point):
            raise PlacementError("无法移动鼠标，请检查游戏窗口。")
        self.rt.sleep(delay)

    def click(self, point):
        if not self.rt.click(*point, post_delay=.55):
            raise PlacementError("点击失败，已停止操作。")

    def park(self, *, clear_grid=False):
        # The transparent area above the cards can still show grid lines. Hover below
        # the cards for an unobstructed comparison frame during map checks.
        point = (640, 704) if clear_grid else (650, 580)
        # The previous drop already parked here. Always take a fresh frame.
        if not clear_grid or self.rt.cursor_position() != point:
            self.move(point, .3)
        return self.capture()

    def grid(self, frame, cursor) -> Grid | None:
        return grid_near(frame, cursor, self.vision.sy, self.vision.sx)

    def wait_camera_icon(self, name, error):
        # The toolbar slides into view after the bottom bar. Retry recognition only.
        for attempt in range(6):
            if attempt:
                self.rt.sleep(.2)
            frame = self.capture()
            point = self.vision.button(frame, name)
            if point and (name != "brush" or self.vision.button(frame, "plant")):
                return point
            if point and name == "brush" and self.vision.menu_stage(frame) == "raised":
                _, collapsed = self.collapse_raised_bar(frame)
                point = self.vision.button(collapsed, name)
                if point and self.vision.button(collapsed, "plant"):
                    return point
        raise PlacementError(error)

    def reset_heading(self):
        self.log("正在通过画笔回正镜头。")
        brush = self.wait_camera_icon("brush", "未识别到左上角的画笔或「物品」底栏，无法回正镜头。")
        self.click(brush)
        moon = self.wait_camera_icon("moon", "未识别到月亮图标，请返回「物品」后重试。")
        self.click(moon)

    def hover_grid(self) -> Grid | None:
        for point in ((640, 320), MAP_CENTER):
            self.move(point, .25)
            if grid := self.grid(self.capture(), point):
                return grid
        return None

    def align_rows(self, grid: Grid | None, rows: int, cols: int):
        # A junction at screen center splits the spare row across both edges.
        # Key movement accelerates. Recheck between short taps, before dragging.
        for attempt in range(2):
            if not grid or layout_points(grid, rows, cols, self.drag_top, self.drag_bottom):
                return
            x, y = grid.center
            # An even number of rows centers on a grid line, an odd number on a tile.
            middle = (self.drag_top + self.drag_bottom) / 2
            phase = grid.down[1] / 2 if rows % 2 == 0 else 0
            shift = round(remainder(middle - y - phase, grid.down[1]))
            if grid.perspective:
                first = round((middle-y)/grid.down[1] - (rows-1)/2)
                edges = (grid.point(0, first)[1], grid.point(0, first+rows-1)[1])
                shift = round(middle - sum(edges)/2)
            centered = replace(grid, center=(x, y + shift))
            if not shift or not layout_points(centered, rows, cols, self.drag_top, self.drag_bottom):
                return
            self.log("正在微调镜头，让上下边缘的格子完整显示。")
            duration = .065
            if self.drag_top > DRAG_TOP:
                # Only a narrow band fits the largest layouts. Scale down a half-tile
                # tap for smaller corrections, then measure again.
                duration = max(.04, duration * abs(shift) / (grid.down[1] / 2))
            self.rt.hold_key("forward" if shift > 0 else "backward", duration)
            self.rt.sleep(.55)
            if attempt == 0:
                grid = self.hover_grid()

    def _confirm_level_ten(self, selector: Point) -> None:
        # The level menu can still be collapsing or fading in right after the swipe.
        # Retry recognition on fresh frames without repeating the swipe.
        frame = self.park()
        best_score: float | None = None
        best_scores: dict[str, float] | None = None
        best_rank: tuple[float, float] | None = None
        for attempt in range(MAX_LEVEL_CONFIRM_ATTEMPTS):
            if attempt:
                self.rt.sleep(.2)
                frame = self.capture()
            if self.vision.button(frame, "ten"):
                return
            scores = getattr(self.vision, "last_ten_scores", None)
            if isinstance(scores, dict):
                numeric: dict[str, float] = {
                    str(k): float(v)
                    for k, v in scores.items()
                    if isinstance(k, str) and type(v) in (int, float)
                }
                if numeric:
                    eligible = [v for k, v in numeric.items() if not k.endswith("_rejected")]
                    top = max(eligible) if eligible else -1.0
                    rank = (top, numeric.get("bright_bg_digits_rejected", -1.0))
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best_scores = numeric
                        if eligible:
                            best_score = top
        reason = "未确认已切到 10 层，请检查右侧层数后重试。"
        details: dict[str, object] = {
            "attempts": MAX_LEVEL_CONFIRM_ATTEMPTS,
            "selector": selector,
        }
        if best_score is not None:
            details["best_score"] = round(best_score, 4)
        if best_scores:
            details["scores"] = best_scores
        self.rt.diagnostic("flower_camera_level", reason, image=frame, details=details)
        raise PlacementError(reason)

    def prepare_camera(self, rows: int, cols: int):
        self.log("正在检查镜头层数，请暂时松开鼠标。")
        frame = self.park()
        selector = self.vision.button(frame, "selector")
        if not selector or not self.vision.button(frame, "plant"):
            raise PlacementError("无法识别右侧层数控件，请检查控件是否被遮挡后重试。")
        if not self.vision.button(frame, "ten"):
            self.log("正在调整到 10 层。")
            self.click(selector)
            x, y = selector
            if not self.vision.selector_open(self.capture(), selector):
                raise PlacementError("没有识别到层数选单，已停止。")
            if not self.rt.swipe(x-44, y, x-44, y+410, duration_ms=590, post_delay=.65):
                raise PlacementError("调整镜头远近失败。")
            self._confirm_level_ten(selector)
        # The wheel zoom is independent of the level selector and persists between runs.
        self.log("正在将镜头拉到最远。")
        if not self.rt.scroll_in_place(*SCREEN_CENTER, dy=-120, steps=12):
            raise PlacementError("未能拉远镜头，请保持游戏在前台并松开鼠标后重试。")
        self.rt.sleep(.6)
        # A single drag can stop short of overhead even when the grid is visible.
        tilts = 2
        for i in range(tilts):
            self.log(f"正在将镜头调到俯视，右键下拖 {i+1}/{tilts}。")
            if not self.rt.swipe(640, 160, 640, 596, duration_ms=550, contact=1):
                raise PlacementError("未能调到俯视，请保持游戏在前台并松开鼠标后重试。")
        if rows >= 13:
            # Use the final view for row alignment. Only the held view decides placement.
            self.align_rows(self.hover_grid(), rows, cols)

    def current_menu(self, *, expected=("items", "plants", "flowers")):
        # A menu can still be readable while showing the pre-click tab.
        frame = self.park()
        stage = self.vision.menu_stage(frame)
        for _ in range(2):
            if stage in expected:
                break
            self.rt.sleep(.25)
            frame = self.capture()
            stage = self.vision.menu_stage(frame)
        if not stage:
            raise PlacementError("无法确认当前步骤，请展开星球建设的「物品」底栏。")
        return stage, frame

    def open_next_tab(self, stage, frame):
        if stage == "items":
            button, label, expected = "plant", "「植物」", ("plants", "flowers")
        else:
            button, label, expected = "flower", "花卉栏", ("flowers",)
        self.log(f"正在打开{label}。")
        for attempt in range(MAX_TAB_RETRIES + 1):
            if self.rt.stopped:
                raise TaskStopped("已停止打开花卉栏。")
            # The tabs move when the second row opens. Never reuse a prior click point.
            point = self.vision.button(frame, button)
            if not point:
                raise PlacementError(f"未识别到{label}按钮，请检查游戏界面。")
            if attempt:
                self.log(f"仍在原分类，正在重试打开{label}（{attempt}/{MAX_TAB_RETRIES}）。")
            self.click(point)
            current, frame = self.current_menu(expected=expected)
            if current in expected:
                return current, frame
            if current != stage:
                break
        raise PlacementError(f"未能打开{label}，请检查游戏界面后重试。")

    def collapse_raised_bar(self, frame):
        self.log("检测到「物品」底栏已拉高展开，正在收起为单行。")
        expected = ("items", "plants", "flowers")
        for attempt in range(MAX_TAB_RETRIES + 1):
            if self.rt.stopped:
                raise TaskStopped("已停止收起底栏。")
            point = self.vision.collapse_button(frame)
            if not point:
                raise PlacementError("检测到「物品」底栏已拉高展开，但未识别到右侧收起按钮，请先手动收起底栏恢复单行后重试。")
            if attempt:
                self.log(f"底栏仍处于拉高状态，正在重试收起（{attempt}/{MAX_TAB_RETRIES}）。")
            self.click(point)
            current, frame = self.current_menu(expected=expected)
            if current in expected:
                return current, frame
            if current != "raised":
                break
        raise PlacementError("检测到「物品」底栏已拉高展开，未能自动收起，请先点击底栏右侧收起按钮恢复单行后重试。")

    def return_to_items(self, frame):
        """Leave another construction category (e.g. Road) for the Items category."""
        def in_items(current):
            return bool(self.vision.button(current, "items")
                        or self.vision.button(current, "brush")
                        or self.vision.button(current, "plant")
                        or self.vision.menu_stage(current) == "raised")

        if in_items(frame):
            return frame
        # Categories such as Road replace the brush and Plants tab but keep the
        # Moon back button that returns to Items. Click it before resetting heading.
        if not self.vision.button(frame, "selector"):
            return frame
        moon = self.vision.button(frame, "moon")
        if not moon:
            return frame
        self.log("当前不是「物品」分类，正在切回「物品」。")
        self.click(moon)
        for _ in range(6):
            self.rt.sleep(.2)
            frame = self.capture()
            if in_items(frame):
                return frame
        return frame

    def open_flowers(self, frame, *, reset_heading=False):
        if not self.vision.button(frame, "plant") and not self.vision.button(frame, "selector"):
            if not self.rt.ui.is_main_hud(frame):
                raise PlacementError("未识别到游戏主界面或星球建设，已停止操作。")
            self.log("已在主界面，正在进入星球建设。")
            if not self.rt.press_key("construction", post_delay=1.4):
                raise PlacementError("无法打开星球建设。")
            frame = self.capture()
        frame = self.return_to_items(frame)
        # Returning from the brush can reset the bottom tabs. Select them only
        # after returning to Items. Inventory-only scans leave the camera alone.
        if reset_heading:
            if self.vision.menu_stage(frame) == "raised":
                self.collapse_raised_bar(frame)
            self.reset_heading()
        stage, frame = self.current_menu(expected=("raised", "items", "plants", "flowers"))
        while stage != "flowers":
            if stage == "raised":
                stage, frame = self.collapse_raised_bar(frame)
            else:
                stage, frame = self.open_next_tab(stage, frame)
        self.log("已确认花卉栏。")
        return frame

    def check_bar(self, frame):
        if not self.vision.flowers_open(frame) or not self.vision.button(frame, "plant"):
            raise PlacementError("未确认花卉栏，可能有拖放冲突。请检查游戏画面，未继续操作。")

    def check_camera(self, frame):
        if self.map_frame is not None and camera_moved(self.map_frame, frame):
            raise PlacementError("检测到镜头移动，原格位已失效。请重新定位后再摆放。")

    def held_frame(self, cursor: Point):
        frame = self.capture()
        pointer = self.rt.cursor_position()
        if not pointer or dist(pointer, cursor) > 5:
            raise PlacementError("鼠标偏离预览格，请保持游戏在前台。")
        if self.vision.flowers_open(frame):
            raise PlacementError("拖动预览已中断，请检查花卉栏。")
        self.check_camera(frame)
        return frame, pointer

    def locate_grid(self) -> Grid:
        # A junction or a tall plant can obscure the first view of the grid.
        for point in (SCREEN_CENTER, MAP_CENTER, (662, 278), (586, 308)):
            self.move(point, .3)
            frame, _ = self.held_frame(point)
            grid = self.grid(frame, point)
            if grid:
                return grid
        raise PlacementError("拖花时未识别到俯视粗网格，请检查镜头和物品栏。")

    def drag_flower(self, source: Stack, preview: Callable[[], bool]) -> bool:
        x, y = source.center
        w, h = source.card_size
        # A scrolled card can lie entirely inside the camera pan zone. Keep
        # the press inside the card, with a 10% inset from its rounded edges.
        safe_x = max(self.pickup_side, min(1280-self.pickup_side, x))
        reach = 2*w//5
        start_x = max(x-reach, min(x+reach, safe_x))
        start_y = max(y-2*h//5, min(y, self.drag_bottom))

        def lift_and_preview():
            # Clear the pan zone before the first wait. Scale the inward move
            # by the card aspect so the lift stays steeper than a page swipe.
            rise = 24 + ceil(abs(safe_x-start_x) * h / w)
            lift_y = min(start_y-rise, self.drag_bottom)
            self.move((safe_x, lift_y), .06)
            hold_x = safe_x
            if x != safe_x:
                hold_x += w//2 if x < safe_x else -(w//2)
            self.move((hold_x, lift_y-96), .3)
            return preview()

        return self.rt.drag_with_preview((start_x, start_y), lift_and_preview,
                                         cancel_key="stow_tool", confirm_cancel=self.confirm_cancel)

    def preview_tile(self, point: Point, *, extra_frames: int = 0) -> TilePreview | None:
        assert self.preview_grid is not None
        self._unreadable_preview = None
        cursor = drag_point(point, self.drag_top, self.drag_bottom)
        if not can_preview(point, self.preview_grid, self.drag_top, self.drag_bottom):
            return None
        self.move(cursor, .2)
        # Allow more time for a late outline on retries and in the bottom shade.
        frames = 3 if point[1] >= BOTTOM_SHADE_Y else 2
        for attempt in range(frames + extra_frames):
            if attempt:
                self.rt.sleep(.15)
            frame, pointer = self.held_frame(cursor)
            local = self.grid(frame, point) if attempt else None
            grid = local or self.preview_grid
            # A projected center can be just outside the color mask's search
            # tolerance. Only recheck at a measured center inside the same tile.
            recheck = (local is not None and grid.center != point
                       and abs(grid.pitch-self.preview_grid.pitch) <= .10*self.preview_grid.pitch
                       and same_tile(grid.center, point, self.preview_grid))
            for blocked in (True, False):
                center = preview_center(frame, point, grid, blocked=blocked)
                if center is None and recheck:
                    candidate = preview_center(frame, grid.center, grid, blocked=blocked)
                    if (candidate and dist(candidate, grid.center) <= 2
                            and same_tile(candidate, point, self.preview_grid)):
                        center = candidate
                if center and reachable(center, pointer, self.preview_grid):
                    if blocked:
                        self.occupied = cursor
                    return TilePreview(center, blocked)
            # Keep the held frame until recall finishes. The inventory hides
            # the outline in later screenshots. Never write while dragging.
            if attempt == frames + extra_frames - 1:
                self._unreadable_preview = frame, {
                    "target": point, "cursor": pointer, "pitch": grid.pitch,
                    "local_center": local.center if local else None,
                }
        return None

    def measure_covered_corner(self, point: Point) -> Point | None:
        """Measure position only. A grid must never authorize a drop."""
        assert self.preview_grid is not None
        cursor = drag_point(point, self.drag_top, self.drag_bottom)
        centers: list[Point] = []
        for _ in range(2):
            self.rt.sleep(.10)
            frame, pointer = self.held_frame(cursor)
            local = self.grid(frame, point)
            if local is None:
                self.log(f"角格 {point} 未识别到局部粗网格。")
                return None
            if abs(local.pitch-self.preview_grid.pitch) > .10*self.preview_grid.pitch:
                self.log(f"角格 {point} 的格距 {local.pitch:.1f} 与中央格距 {self.preview_grid.pitch:.1f} 不符。")
                return None
            if (not same_tile(local.center, point, self.preview_grid)
                    or not reachable(local.center, pointer, self.preview_grid)):
                self.log(f"角格 {point} 与局部格心 {local.center} 或鼠标 {pointer} 未对齐。")
                return None
            centers.append(local.center)
        if dist(centers[0], centers[1]) > 2:
            self.log(f"角格 {point} 测得的格心从 {centers[0]} 移至 {centers[1]}，未能确认位置。")
            return None
        return centers[-1]

    def confirm_cancel(self):
        # Keep LMB held during the inventory animation. R can be ignored near
        # the name overlay; don't keep retrying at the same active green cell.
        self.rt.sleep(.30)
        if self.vision.flowers_open(self.capture()):
            return
        self.move(self.occupied or SCREEN_CENTER, .2)
        for _ in range(2):
            if self.vision.flowers_open(self.capture()):
                return
            self.rt.hold_key("stow_tool", .16)
            self.rt.sleep(.60)
        if self.vision.flowers_open(self.capture()):
            return
        raise PlacementError("未确认拖花预览已取消，花株可能已落位，请核对地图和库存。")

    def check_recall(self, source: Stack) -> Stack:
        frame = self.park(clear_grid=True)
        self.check_bar(frame)
        self.check_camera(frame)
        for stack in self.vision.stacks(frame):
            if (stack.name, stack.bud, stack.count) == (source.name, source.bud, source.count):
                return stack
        if self.vision.card_boxes(frame, highlighted=True):
            frame = self._wait_for_unhighlighted_cards(frame, recheck_immediately=False)
            self.check_camera(frame)
            for stack in self.vision.stacks(frame):
                if (stack.name, stack.bud, stack.count) == (source.name, source.bud, source.count):
                    return stack
        raise PlacementError("未确认预览花卉已收回，请核对仓库和地图。")

    def find_site(self, rows, cols, obstacles, *, preferred_names=()) -> list[Point | None]:
        base = self.park(clear_grid=True)
        self.check_bar(base)
        self.map_frame = base
        corners = [i for i in corner_indices(rows, cols) if not obstacles or not obstacles[i]]
        site: list[Point] = []
        measured: dict[int, Point] = {}
        stacks = [s for s in self.vision.stacks(base) if s.count]
        if not stacks:
            raise PlacementError("没有可用于检查四角的花卉卡片。")
        # Use a visible parent when possible. The preview is recalled without paging.
        source = min(stacks, key=lambda s: (s.name not in preferred_names, abs(s.center[0]-640)))
        self.log(f"正在用{source.name}预览 {rows}×{cols} 阵型，检查四角后收回。请松开鼠标。")
        blocked: set[int] = set()
        unreadable: int | None = None

        def inspect_corners():
            nonlocal unreadable
            self.preview_grid = self.locate_grid()
            site.extend(layout_points(self.preview_grid, rows, cols, self.drag_top, self.drag_bottom))
            if not site:
                return False
            for i in corners:
                point = site[i]
                preview = self.preview_tile(point)
                if preview is not None:
                    measured[i] = preview.center
                    if preview.blocked:
                        blocked.add(i)
                    continue
                # Only calibration can use grid geometry. place() still checks
                # the actual flower's preview before releasing the mouse.
                center = self.measure_covered_corner(point)
                if center is None:
                    unreadable = i
                    break
                measured[i] = center
                row, col = divmod(i, cols)
                self.log(f"第 {row+1} 行第 {col+1} 列已用两帧粗网格定位，放花前仍需确认绿框。")
            return False  # Always recall the preview before planting.

        self.drag_flower(source, inspect_corners)
        self.check_recall(source)
        if not site:
            raise PlacementError(f"拖花后，避开屏幕边缘的区域放不下 {rows}×{cols} 阵型，请调整视角或缩小阵型。尚未摆放。")
        if unreadable is not None:
            row, col = divmod(unreadable, cols)
            raise PlacementError(f"第 {row+1} 行第 {col+1} 列无法确认角格位置。尚未摆放。")
        aligned = align_to_corners(site, rows, cols, measured)
        return [None if i in blocked else p for i, p in enumerate(aligned)]

    def _wait_for_unhighlighted_cards(self, frame, *, recheck_immediately: bool = True):
        # A hovered card has a brighter background and disappears from normal
        # card detection even when the row and the thumb have already stopped.
        for attempt in range(0 if recheck_immediately else 1, 4):
            if attempt:
                self.rt.sleep(.15)
                frame = self.capture()
            self.check_bar(frame)
            if not self.vision.card_boxes(frame, highlighted=True):
                return frame
        raise PlacementError("花卡仍在高亮，请将鼠标移出花卉栏后重试。")

    def _wait_for_page(self, frame, initial_progress, direction):
        """Return a settled page, or None only if the drag left the row in place."""
        left, right = initial_progress
        previous = None
        for attempt in range(4):
            if attempt:
                self.rt.sleep(.15)
                page = self.capture()
            else:
                page = self.park()
            page = self._wait_for_unhighlighted_cards(page)
            progress = self.vision.page_progress(page)
            if not progress:
                previous = None
                continue
            advance = (progress[0]-left)*direction
            shift = self.vision.card_shift(frame, page, direction, advance, right-left)
            if shift is None:
                previous = None
                continue
            if previous and abs(advance-previous[0]) <= 1 and abs(shift-previous[1]) <= 2:
                if advance > 0 and shift >= 4:
                    return page
                # Give delayed motion the full wait before sending another drag.
                if attempt == 3 and advance == 0 and abs(shift) <= 1:
                    return None
            previous = advance, shift
        raise PlacementError("花卉栏翻页后无法确认进度条和花卡位置，已停止扫描。")

    @staticmethod
    def _page_end(progress, direction):
        left, right = progress
        return left <= 39 if direction < 0 else right >= 1240

    def turn_page(self, frame, direction):
        self.check_bar(frame)
        progress = self.vision.page_progress(frame)
        if not progress or self._page_end(progress, direction):
            return None
        # Only the flower row scrolls. Drag left to reveal later cards, right to rewind.
        # Keep both endpoints at the same height and leave several cards in common.
        centers = [(x+w//2, y+h//2) for x, y, w, h in self.vision.card_boxes(frame)]
        if not centers:
            raise PlacementError("未识别到完整花卡，无法翻页。")
        end = 640 - direction*400
        candidates = [p for p in centers if 400 <= (p[0]-end)*direction <= 900]
        if not candidates:
            raise PlacementError("花卡位置无法确认，已停止翻页。")
        candidates.sort(key=lambda p: abs(p[0] - (640 + direction*400)))
        for attempt, center in enumerate(candidates[:3]):
            if self.rt.stopped:
                raise TaskStopped("已停止扫描。")
            if attempt:
                self.log(f"花卉栏未移动，换一张花卡慢速重试（{attempt}/2）。")
            start, y = drag_point(center)
            if not self.rt.swipe(start, y, end, y, contact=0, duration_ms=460+200*attempt,
                                 end_hold_ms=240, post_delay=.36):
                raise PlacementError("花卉栏翻页失败。")
            page = self._wait_for_page(frame, progress, direction)
            if page is not None:
                return page
        raise PlacementError("花卉栏翻页后未检测到进度变化，请检查游戏画面。")

    def page_stacks(self, frame) -> list[Stack]:
        stacks = self.vision.stacks(frame)
        progress = self.vision.page_progress(frame)
        if progress:
            # Project visible cards onto the scroll track. Store only a search
            # hint, never a drag coordinate or a previously read quantity.
            left, right = progress
            scale = (right-left) / (1280 - 70*self.vision.sx)
            for stack in stacks:
                if stack.count:
                    self.stack_positions[stack.name, stack.bud] = (left+right)/2 + (stack.center[0]-640)*scale
        return stacks

    def search_direction(self, frame, wanted: Collection[str]) -> int:
        progress = self.vision.page_progress(frame)
        if progress:
            center = sum(progress)/2
            offsets = (pos-center for (name, _), pos in self.stack_positions.items() if name in wanted)
            nearest = min(offsets, key=abs, default=0)
            if nearest > 0:
                return 1
        return -1

    def pages(self, frame, *, wanted: Collection[str] = ()):
        # Inventory scans cover both ends. Placement stops at the first usable
        # page and can still search the other way if a stack has moved.
        frame = self._wait_for_unhighlighted_cards(frame)
        yield frame
        first = self.search_direction(frame, wanted) if wanted else -1
        for direction in (first, -first):
            for _ in range(22):
                if self.rt.stopped:
                    raise TaskStopped("已停止扫描。")
                page = self.turn_page(frame, direction)
                if page is None:
                    break
                yield page
                frame = page
            else:
                progress = self.vision.page_progress(frame)
                if not progress or not self._page_end(progress, direction):
                    raise PlacementError("未能确认花卉栏已翻到边界，已停止扫描。")

    def save_progress(self, target: Target | None = None):
        if self.checkpoint is None:
            return
        path, layout = self.checkpoint
        pending = None if target is None else target.row * layout["cols"] + target.col
        try:
            write_json(path, {"layout": layout, "confirmed": self.confirmed, "pending": pending})
            if target is None:
                self.stage = ""
        except OSError as exc:
            raise PlacementError("无法记录摆放进度，请核对地图后再试。") from exc

    def prepare_resume(self, params, targets):
        from obsyc.agent.runtime_paths import data_directory

        path = data_directory(app_root()) / "config" / "flower_progress.json"
        layout = {key: params.get(key) for key in ("rows", "cols", "cells", "obstacles")}
        self.checkpoint = path, layout
        resume = params.get("resume") is True
        restart = params.get("restart") is True
        if resume and restart:
            raise PlacementError("恢复与清场重摆不能同时启用。")
        if (resume or restart) and params.get("track") is not True:
            raise PlacementError("恢复或清场重摆需要启用进度记录。")
        if restart:
            self.confirmed = []
            self.save_progress()
            return targets
        if not path.exists():
            if resume:
                raise PlacementError("未找到上次摆放进度，无法恢复。")
            return targets
        saved = read_json(path)
        if not isinstance(saved, dict):
            raise PlacementError("无法读取上次摆放进度，请核对地图。")
        if saved.get("layout") != layout:
            if resume:
                raise PlacementError("阵型与上次记录不符，无法恢复。请重新载入原阵型。")
            if saved.get("pending") is not None or saved.get("confirmed"):
                raise PlacementError("上次阵型尚未完成，请核对现场并载入原阵型，或清场后重摆。")
            return targets
        done = saved.get("confirmed")
        valid = {t.row * params["cols"] + t.col for t in targets}
        if not isinstance(done, list) or any(type(i) is not int or i not in valid for i in done):
            raise PlacementError("上次摆放进度与花田不符。")
        pending = saved.get("pending")
        if pending is not None:
            if type(pending) is not int or pending not in valid:
                raise PlacementError("待核对格无效。")
            row, col = divmod(pending, params["cols"])
            raise PlacementError(f"第 {row+1} 行第 {col+1} 列{layout['cells'][pending]}落位结果未知，"
                                 "请人工核对该格，清空目标区域后再重新开始。")
        if not done and pending is None:
            if resume:
                raise PlacementError("没有需要恢复的摆放进度。")
            return targets
        if not resume:
            raise PlacementError(f"上次已确认 {len(done)} 株，请核对地图后选择恢复或重新开始。")
        self.confirmed = sorted(i for i in valid if i in done)
        remaining = [t for t in targets if t.row * params["cols"] + t.col not in self.confirmed]
        if not remaining:
            raise PlacementError("上次已确认全部落位。")
        self.log(f"继续摆放，已确认 {len(self.confirmed)} 株，重新定位地图并检查剩余 {len(remaining)} 株库存。")
        return remaining

    def read_inventory(self, frame, required: Counter[str] | None = None):
        self.stack_positions.clear()
        self.unreadable = 0
        read = self.page_stacks if required is not None else self.vision.stacks

        def stacks():
            found = False
            for page in self.pages(frame):
                cards = read(page)
                if required is None:
                    unknown = getattr(self.vision, "unidentified_cards", 0)
                    if type(unknown) is int:
                        self.unreadable += unknown
                for stack in cards:
                    if not stack.count:
                        self.unreadable += 1
                    found = True
                    yield stack
            if self.rt.stopped:
                raise TaskStopped("已停止扫描。")
            if not found:
                raise PlacementError("未识别到花卡，无法确认库存。请确认花卉栏中有花苞或花株后重试。")

        return inventory_counts(stacks(), required)

    def scan(self, frame, scan_id):
        self.log("正在扫描花卉栏，合计各花色的花苞与花株。")
        stock = self.read_inventory(frame)
        if not stock:
            raise PlacementError("没有识别到可靠的花卉数量，未更新看板。")
        from obsyc.agent.runtime_paths import data_directory

        result = {"id": scan_id, "counts": stock}
        if self.unreadable:
            result["unreadable"] = self.unreadable
        write_json(data_directory(app_root()) / "config" / "flower_scan.json", result)
        self.log(f"已识别 {len(stock)} 种花色，共 {sum(stock.values())} 株。")

    def find_stack(self, pending: Collection[Target], frame) -> Stack:
        wanted = dict.fromkeys(t.name for t in pending)
        for page in self.pages(frame, wanted=wanted):
            available = {}
            for stack in self.page_stacks(page):
                if stack.count:
                    available.setdefault(stack.name, stack)
            for name in wanted:
                if name in available:
                    return available[name]
        target = next(iter(pending))
        raise PlacementError(f"摆到{target.label}时未找到可用的{target.name}，请检查仓库数量。")

    def place_next(self, pending: dict[Target, Point]) -> bool:
        base = self.park(clear_grid=True)
        self.check_camera(base)
        self.map_frame = base
        source = self.find_stack(pending, base)
        # Keep each calibrated point bound to its original target, even when
        # the inventory changes the order in which we visit those targets.
        target = next(t for t in pending if t.name == source.name)
        placed = self.place(target, pending[target], source)
        if not placed:
            self.skip(target)
        del pending[target]
        return placed

    def skip(self, target: Target):
        self.skipped.append(target)
        self.log(f"{target.label}有障碍物，跳过{target.name}。")

    def place(self, target: Target, pos: Point, source: Stack) -> bool:
        """Return False only for a confirmed obstacle after recalling the flower."""
        base = self.map_frame
        preview: TilePreview | None = None

        def confirm():
            nonlocal preview
            preview = self.preview_tile(pos, extra_frames=retry)
            return preview is not None and not preview.blocked

        # Retry only a recalled, unreadable preview. Never retry an uncertain drop.
        for retry in range(MAX_PREVIEW_RETRIES + 1):
            if self.rt.stopped:
                raise TaskStopped("已停止摆阵。")
            if retry:
                self.log(f"{target.label}未识别到红框或绿框，已收回{target.name}，"
                         f"正在原格重试（{retry}/{MAX_PREVIEW_RETRIES}）。")
            label = f"{target.label}{target.name}（重试 {retry}/{MAX_PREVIEW_RETRIES}）"
            self.stage = label + "未确认预览"
            self.save_progress(target)
            dropped = self.drag_flower(source, confirm)
            self.stage = label + "落位结果未知"
            if preview is not None:
                break
            source = self.check_recall(source)
            self.stage = label + "已收回"
            self.save_progress()
        else:
            reason = f"{target.label}重试 {MAX_PREVIEW_RETRIES} 次后仍无法确认红框或绿框，已收回{target.name}。"
            if self._unreadable_preview is not None:
                frame, details = self._unreadable_preview
                self.rt.diagnostic("flower_preview", reason, image=frame, details=details)
            raise PlacementError(reason)
        if preview.blocked:
            self.check_recall(source)
            self.stage = label + "已收回"
            self.save_progress()
            return False
        if not dropped:
            raise PlacementError(f"{target.label}已取消拖动{target.name}。")
        center = preview.center
        self.check_bar(self.capture())
        # A new flower does not always highlight on hover. Keep the cursor off the
        # map and check the tile against its pre-drag image plus the same stack.
        covered = self.preview_grid is not None and not clear_of_controls(center, self.preview_grid.pitch)
        after = self.park(clear_grid=True)
        for attempt in range(2):
            if attempt:
                self.rt.sleep(.3)
                after = self.capture()
            self.check_bar(after)
            self.check_camera(after)
            current = next((s for s in self.vision.stacks(after)
                            if (s.name, s.bud) == (source.name, source.bud)), None)
            if current is None and self.vision.card_boxes(after, highlighted=True):
                # A card that is still highlighted after the drag disappears from
                # stacks(); wait for the highlight to fade so we neither abort on
                # count > 1 nor mistake a hidden last stack for count == 0.
                after = self._wait_for_unhighlighted_cards(after, recheck_immediately=False)
                self.check_camera(after)
                current = next((s for s in self.vision.stacks(after)
                                if (s.name, s.bud) == (source.name, source.bud)), None)
            count = current.count if current else (0 if source.count == 1 else None)
            # When the HUD returns it can completely cover the target. In that
            # case the live green outline and a one-unit decrease must agree.
            visible = covered or drop_visible(base, after, center)
            if visible and source.count and count == source.count-1:
                if count == 0:
                    self.stack_positions.pop((source.name, source.bud), None)
                self.occupied = drag_point(center, self.drag_top, self.drag_bottom)
                self.placed += 1
                self.last_confirmed = target.label + target.name
                self.stage = label + "已落位"
                if self.checkpoint is not None:
                    self.confirmed.append(target.row * self.checkpoint[1]["cols"] + target.col)
                    self.save_progress()
                self.log(f"已摆放 {self.placed} 株，{target.label}放入{target.name}。")
                return True
        tile = "已确认绿色可放框" if covered else "目标格已变化" if visible else "未见目标格变化"
        qty = count if count is not None else "未读到"
        kind = "花苞" if source.bud else "花株"
        raise PlacementError(f"{target.label}的{target.name}落位未确认，{tile}，"
                             f"{kind}库存 {source.count} → {qty}。未重试拖放，请核对该格。")

    def progress(self) -> str:
        result = f"已摆放 {self.placed} 株"
        if self.skipped:
            positions = "、".join(t.label for t in self.skipped)
            result += f"，跳过 {len(self.skipped)} 个障碍格（{positions}）"
        if self.last_confirmed:
            result += "，最后确认 " + self.last_confirmed
        return result + "。"

    def run(self, params):
        if sys.platform != "win32":
            raise PlacementError("请在 Windows 客户端运行。")
        if params.get("mode") == "place":
            rows, cols = params.get("rows"), params.get("cols")
            if type(rows) is int and type(cols) is int and max(rows, cols) > MAX_PLACEMENT_SIDE:
                raise PlacementError(
                    f"当前阵型为 {rows}×{cols}，自动摆阵最多支持 {MAX_PLACEMENT_SIDE}×{MAX_PLACEMENT_SIDE}。"
                    f"请将行数和列数都调到 {MAX_PLACEMENT_SIDE} 以内。"
                )
        frame = self.capture()
        self.vision = vision_for(self.rt.capture_vertical_scale, self.rt.capture_horizontal_scale)
        if params.get("mode") == "scan":
            self.scan(self.open_flowers(frame), params["scan_id"])
            return
        if params.get("mode") != "place":
            raise PlacementError("请从花朵工作台启动。")
        targets = parse_targets(params, self.vision.names)
        if (params.get("resume") is True or params.get("restart") is True) and params.get("track") is not True:
            raise PlacementError("恢复或清场重摆需要启用进度记录。")
        if params.get("track") is True:
            targets = self.prepare_resume(params, targets)
        required = Counter(t.name for t in targets)
        reserve = params.get("reserve", {})
        if not isinstance(reserve, dict) or any(type(n) is not int or not 0 <= n <= 99 for n in reserve.values()):
            raise PlacementError("预留母株数量无效。")
        for name in required:
            required[name] += reserve.get(name, 0)
        flowers = self.open_flowers(frame, reset_heading=True)
        self.log(f"正在核对整阵所需的 {len(required)} 种花色，共 {len(targets)} 株。")
        self.read_inventory(flowers, required)
        self.log("整阵库存充足。")
        width, height = self.rt.controller.resolution
        self.pickup_side = pickup_side_margin(width, self.rt.viewport)
        self.drag_top = drag_top_limit(height, self.rt.viewport)
        self.drag_bottom = 720 - drag_margin(height, self.rt.viewport)
        self.prepare_camera(params["rows"], params["cols"])
        sites = self.find_site(params["rows"], params["cols"], params.get("obstacles", []),
                               preferred_names=required.keys())
        # Recheck the calibrated targets in memory before the first drop. A
        # one-pixel adjustment can change which side of a HUD label is closer.
        assert self.preview_grid is not None
        for target in targets:
            pos = sites[target.row * params["cols"] + target.col]
            if pos is not None and not can_preview(pos, self.preview_grid, self.drag_top, self.drag_bottom):
                raise PlacementError(f"{target.label}校准后无法安全拖入，请调整视角。尚未摆放。")
        self.log("定位完成，优先摆放当前页的花，再就近翻页。请保持镜头不动。")
        pending: dict[Target, Point] = {}
        for target in targets:
            pos = sites[target.row * params["cols"] + target.col]
            if pos is None:
                self.skip(target)
            else:
                pending[target] = pos
        while pending:
            self.place_next(pending)
        if self.checkpoint is not None and not self.skipped:
            self.confirmed.clear()
            self.save_progress()
        self.log(f"完成，{self.progress()}")


@agent_action("obsyc.flower_placement")
class FlowerPlacementAction(CustomAction):
    def run(self, context, argv) -> bool:
        placement = FlowerPlacement(Runtime(context))
        params = parse_custom_param(argv.custom_action_param)
        try:
            placement.run(params)
        except TaskStopped:
            raise
        except (PlacementError, NavigationError, RuntimeError) as error:
            progress = f" {placement.progress()}" if placement.placed or placement.skipped else ""
            stage = f"{placement.stage}。" if placement.stage else ""
            placement.log(f"已停止。{stage}{error}{progress}")
            return False
        return True
