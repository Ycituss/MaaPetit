"""The panel with what is in the backpack (背包): open it, open a tab, go through the tab a page at a time, select an item
and read its card. Which tabs there are and how the open one is known is in ``backpack_tabs``, the grid of the cells on a
picture in ``backpack_grid``, the number and the stars on a cell in ``item_cell``.

Any task can go through a tab, whole and without missing a row when the game does not answer an input:

    panel = BackpackPanel(RuntimeOps(runtime))
    seen, opened = panel.open_tab(tab, panel.open())
    reader = ListReader(panel, seen, "背包的「消耗品」", opened=opened)
    reader.read()

The panel slides in from the right: the open tab's name at the top, tab icons down the right edge,
and four columns of discs that follow a shallow curve. Items have no names there. A stack shows its
number at the lower right of the disc, one item shows none, and 服装 never stacks. In 生物 one to
three small stars at the upper left are the creature's own. In 服装 a disc with two ears is the version
of an outfit for neighbors.

A click on a cell only selects it: a bright ring goes round it, and a card left of the grid shows
its name. Nothing is worn, placed or used by that, only by the buttons further down the card, which
nothing here ever clicks.

Like the album (``album.l2.album``), everything is measured on the *uniform* picture. The panel hangs on
the right edge; the tab icons and the curve are centred on the height.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget
from obsyc.agent.layers.l2.paging import Move, RowList, Settled, Way, push, until_still
from obsyc.agent.layers.task import Task
from obsyc.agent.shared import item_cell
from obsyc.agent.shared.backpack_grid import (
    REST_FOOT,
    REST_TOP,
    ROW_PITCH,
    SAME_CELL,
    BackpackRow,
    backpack_rows,
    cell_difference,
    ends_below,
    stands_still,
    unlike,
)
from obsyc.agent.shared.backpack_tabs import BackpackTab, other_page, panel_tab
from obsyc.agent.shared.item_pictures import CELL
from obsyc.agent.shared.world_hud import shows_world, world_buttons
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.zh_text import normalize_zh_ocr


TAB_X = 1222

ENTRY = "背包"  # its button in the world
OPEN_TRIES = 4
TAB_TRIES = 4

# Drags end in a hold, so the list does not run on. Four of its seven or eight rows at a time.
DRAG_X = 1030
DRAG_ROWS = 4
DRAG_DOWN = (520, 520 - round(ROW_PITCH * DRAG_ROWS))
DRAG_UP = (220, 540)
WHEEL_TICKS = 2
WHEEL_STEP = 65  # about as far as a tick moves the list; on 格连商店's page it was 70
# How far off these can be. A drag is lost only at its start; the wheel was never measured on this page.
DRAG_OFF, WHEEL_OFF = ROW_PITCH / 2, ROW_PITCH
# The card: its name and the kind of item below it. The ring round a selected cell, on the cell.
CARD_ROI = (590, 200, 270, 78)
CARD_KIND = 245  # the name is above, the kind of the item below
CARD_LOOKS, CARD_TRIES = 8, 2
RING_COLOUR, RING_DELTA = (226, 254, 254), 14
RING_SHOWN = item_cell.RING_SHOWN
PARK = (700, 360)  # beside the panel, where the cursor covers no item
_down, _right = np.mgrid[-37:38, -37:38]
_off, _angle = np.hypot(_down, _right), np.degrees(np.arctan2(-_down, _right)) % 360
_SELECTED = (_off > 30.5) & (_off < 32.5)
# Round a disc with ears it follows them. What is looked at there: its sides and what is between the ears,
# not the ears, which are steep, nor the foot, which fades out in the last row.
_EARED = np.interp(_angle, (0, 15, 30, 45, 135, 150, 165, 180, 195, 340, 360), (32, 32, 32.5, 35.5, 34.5, 32.5, 32, 32.5, 34, 34, 32))
_SELECTED_EARED = np.where((_angle > 80) & (_angle < 100), np.abs(_off - 26) < 1, np.abs(_off - _EARED) < 1)
_SELECTED_EARED &= (_angle > 340) | (_angle < 48) | (_angle > 80) & (_angle < 100) | (_angle > 132) & (_angle < 200)


class BackpackPanel(RowList[BackpackRow]):
    """The panel, whose open tab is a list that shows a page at a time. Holds only an L1 ``BasicOps``.

    ``task`` and ``does`` are the words it tells the player by: 「背包扫描已停止」, 「不能在这里扫描」."""

    pitch, shared = ROW_PITCH, 5  # in cells

    def __init__(self, ops: BasicOps, task: str = "任务", does: str = "开始"):
        self._ops = ops
        self.task: Task = ops
        self._name, self._does = task, does
        self._tab: BackpackTab | None = None  # the open one
        self._wheel = False  # the wheel moved the list when a drag did not

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped(f"{self._name}已停止。")

    # ── detections ──────────────────────────────────────────────────────
    @staticmethod
    def _aim(observation: Observation, x: float, y: float) -> tuple[int, int]:
        """A place of the panel (on 1280x720, from the right edge and halfway down), in the capture."""
        sx, sy = observation.scales
        width, height = observation.frame.shape[1], observation.frame.shape[0]
        return round(width - (1280 - x) * sx), round(height / 2 + (y - 360) * sy)

    def _refuse_other_page(self, observation: Observation) -> None:
        """Raise when the panel is not the backpack's. Asked when it is open, before every click and move on it."""
        if (page := other_page(observation.frame, observation.scales, self._ops.read)) is not None:
            raise DetectionFailed(f"现在打开的是{page}，不能在这里{self._does}。请关掉它，回到能走动的主界面，再重试。")

    def is_open(self, observation: Observation) -> bool:
        if panel_tab(observation.frame, observation.scales, self._ops.read) is None:
            return False
        self._refuse_other_page(observation)
        return True

    def on_main_screen(self, observation: Observation) -> bool:
        return shows_world(observation.frame, observation.scales, self._ops.read)

    def shows(self, observation: Observation, tab: BackpackTab) -> bool:
        return panel_tab(observation.frame, observation.scales, self._ops.read) is tab

    def count(self, cell: Frame, views: Sequence[Frame] = ()) -> int | None:
        """How many the cell says there are, or None when that is not certain. ``views``, all pictures
        taken of the cell, have to agree. One that shows a number counts more than one that shows
        none, where the cursor may cover it; two must show none for a single item, or ``cell`` itself."""
        own = self._number(cell)
        said = [own] if not views else [number for number in map(self._number, views) if number is not None]
        numbers = {number for number in said if number is not None and number > 1}
        if numbers:
            return numbers.pop() if len(numbers) == 1 else None
        return 1 if own == 1 or len(said) > 1 else None

    def _number(self, cell: Frame) -> int | None:
        def read(picture: Frame, part: tuple[int, int, int, int]) -> tuple[str, float]:
            hits = self._ops.read(picture, part, zoom=2.0, min_score=0.0)
            return (hits[0].text.strip(), hits[0].score) if hits else ("", 0.0)

        return item_cell.read_number(cell, read)

    def is_selected(self, observation: Observation, centre: tuple[int, int]) -> bool:
        """Whether the bright ring is round the cell at ``centre`` of the uniform picture."""
        picture = observation.uniform()
        half, (x, y) = _SELECTED.shape[0] // 2, centre
        around = picture[y - half:y + half + 1, x - half:x + half + 1].astype(np.int16)
        if around.shape[:2] != _SELECTED.shape:
            return False
        ring = np.abs(around - RING_COLOUR).max(axis=2) < RING_DELTA
        return any(bool(ring[outline].mean() >= RING_SHOWN) for outline in (_SELECTED, _SELECTED_EARED))

    def card(self, observation: Observation, zoom: float = 2.0) -> tuple[str, ...]:
        """What the top of the card says, from above: the item's name, "" when it was not read, then
        its kind. A rare character in a name scores low."""
        x, y, w, h = CARD_ROI
        (left, top), (right, bottom) = self._aim(observation, x, y), self._aim(observation, x + w, y + h)
        # The picture is squeezed: L1 undoes the width of ultrawide screens itself, not the height of 16:10.
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=zoom,
                              width_scale=observation.scales[1], min_score=0.3)
        placed = sorted((hit.box[1], text) for hit in hits
                        if hit.box is not None and (text := normalize_zh_ocr(hit.text).strip()))
        texts = tuple(text for _, text in placed)
        return ("", *texts) if placed and placed[0][0] >= self._aim(observation, x, CARD_KIND)[1] else texts

    # ── closed-loop actions ─────────────────────────────────────────────
    def read_card(self, centre: tuple[int, int], cell: Frame, zoom: float = 2.0) -> tuple[str, ...]:
        """Select the cell at ``centre`` of the uniform picture and read its card (``card``). One
        that is selected is only read.

        Empty when ``cell`` is not what is there now, or its card did not show. Two looks in a row
        must read the same with the ring round the cell, more of them when it is what the card
        said before."""
        looks = StaleBudget(self._ops, "点开背包里的物品")
        half = CELL // 2
        observation = self._ops.observe()
        before = () if self.is_selected(observation, centre) else self.card(observation, zoom)
        for _ in range(CARD_TRIES):
            while not self.is_selected(observation, centre):
                self.check()
                picture = observation.uniform()
                x, y = centre
                now = picture[y - half:y + half, x - half:x + half]
                if now.shape != cell.shape or cell_difference(now, cell) > SAME_CELL:
                    return ()
                self._refuse_other_page(observation)
                if not self._ops.click(*observation.uniform_point(x, y), post_delay=0.2, basis=observation).stale:
                    break
                observation = looks.look_again()
            same, last = 0, ()
            for _ in range(CARD_LOOKS):
                self.check()
                observation = self._ops.observe()
                texts = self.card(observation, zoom) if self.is_selected(observation, centre) else ()
                same = same + 1 if texts and texts == last else 0
                if same >= (3 if texts == before else 1):
                    return texts
                last = texts
                self._ops.wait(0.12)
        return ()

    def open(self) -> Observation:
        """Open the backpack from the main screen, or go on with an open one."""
        observation = self._ops.observe()
        for attempt in range(OPEN_TRIES):
            self.check()
            if self.is_open(observation):
                return observation
            if not self.on_main_screen(observation):
                self._ops.wait(0.4)  # a page may still be fading over
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                if not self.on_main_screen(observation):
                    raise DetectionFailed("没有找到背包，请在游戏里回到能走动的主界面，或先打开背包，再重试。")
            self._press_entry(observation, by_key=attempt % 2 == 0)
            for _ in range(4):
                self.check()
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                self._ops.wait(0.25)
        raise DetectionFailed("背包没有打开，请先在游戏里打开背包，再重试。")

    def _press_entry(self, observation: Observation, *, by_key: bool) -> None:
        """The backpack key, or its button on the main screen when the key did nothing."""
        if not by_key and (place := world_buttons(observation.frame, observation.scales, self._ops.read).get(ENTRY)) is not None:
            self._ops.click(*place, post_delay=0.8, basis=observation)
            return  # sent, uncertain or stale: the next look decides
        self._ops.press("backpack", post_delay=0.8)

    def open_tab(self, tab: BackpackTab, observation: Observation) -> tuple[Observation, bool]:
        """Open one tab of the open backpack, and wait until its grid stands still. Returns what it shows then, and
        whether it had to be opened: only then does its list stand at the top. One that was open already is where
        the player left it."""
        looks = StaleBudget(self._ops, f"切换到背包的「{tab.title}」")
        tries = 0
        while not self.shows(observation, tab):
            self.check()
            if tries == TAB_TRIES:
                raise DetectionFailed(f"没有找到背包的「{tab.title}」，请确认游戏使用简体中文，并保持背包打开。")
            self._refuse_other_page(observation)
            command = self._ops.click(*self._aim(observation, TAB_X, tab.y), post_delay=0.65, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            tries += 1
            observation = self._ops.observe()
        self._tab = tab
        return self.settle().latest, tries > 0

    # ── the open tab, a page at a time ──────────────────────────────────
    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        usual, other = (self._way(upward, half, wheel=wheel) for wheel in (self._wheel, not self._wheel))
        return push(self._ops, seen, (other, usual) if other_way else (usual, other), action="翻动背包")

    def _way(self, upward: bool, half: bool, *, wheel: bool) -> Way:
        start, end = DRAG_UP if upward else DRAG_DOWN
        end = (start + end) // 2 if half else end
        ticks = WHEEL_TICKS // 2 if half else WHEEL_TICKS

        def send(seen: Observation) -> Command:
            self.check()
            self._refuse_other_page(seen)
            if wheel:
                x, y = self._aim(seen, DRAG_X, 360)
                return self._ops.wheel(x, y, dy=120 if upward else -120, ticks=ticks, basis=seen)
            return self._ops.drag(self._aim(seen, DRAG_X, start), self._aim(seen, DRAG_X, end), duration_ms=450,
                                  end_hold_ms=260, post_delay=0.3, basis=seen)

        turned = ticks * WHEEL_STEP * (-1 if upward else 1)
        return Way(send, Move.about(turned, WHEEL_OFF) if wheel else Move.about(start - end, DRAG_OFF))

    def prefer_other_way(self) -> None:
        self._wheel = not self._wheel

    def settle(self) -> Settled:
        """Move the cursor off the grid and wait until the list stands still."""
        observation = self._ops.observe()
        if self._ops.can_move:
            self._ops.move(*self._aim(observation, *PARK), basis=observation)
            observation = self._ops.observe()
        return until_still(observation, self._next_look, lambda seen: seen.uniform(),
                           self._still, most=14)

    def _next_look(self) -> Observation:
        self.check()
        self._ops.wait(0.12)
        return self._ops.observe()

    @staticmethod
    def _still(before: Frame, after: Frame) -> bool:
        if before.shape != after.shape:
            raise DetectionFailed("扫描期间游戏窗口尺寸发生变化，请保持窗口大小稳定后重试。")
        return stands_still(before, after)

    def page(self, seen: Observation) -> Sequence[BackpackRow]:
        if self._tab is not None and not self.shows(seen, self._tab):
            raise DetectionFailed(f"背包已经不在「{self._tab.title}」，请不要操作游戏，重新{self._does}。")
        return backpack_rows(seen.uniform())

    def against(self, one: BackpackRow, other: BackpackRow) -> list[int]:
        return [unlike(one, other, column) for column in one.cells.keys() & other.cells.keys()]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return REST_TOP, seen.uniform().shape[0] - REST_FOOT

    def room_below(self, seen: Observation, page: Sequence[BackpackRow]) -> bool:
        return ends_below(page, seen.uniform())
