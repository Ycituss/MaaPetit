from types import SimpleNamespace

import cv2
import numpy as np

from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.vision.ingredient_grid import (
    COLUMN_X,
    EXPLORE_LIST,
    FREE_LIST,
    LIST_BACKGROUND,
    PICTURE,
    RING_RADIUS,
    ROW_PITCH,
    SLOT_LIST,
    THUMB_COLOR,
    TRACK_COLOR,
    TRACK_X,
    ListLayout,
)
from obsyc.agent.game_view import GameViewport
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from tests._stove_list import StoveList, picture_of
from tests.blank import blank
from tests.drawn_lists import Drawn

LIST = "StackList"
PROOF = {"cooking/ingredients/l2/stack_list.py room_below": "bare paper beside the last stack and where the next row would begin, of which "
                                                            "at least a quarter would show",
         "cooking/slots/l2/picker.py past_all": "the slot takes none of the stacks on the page, and a category's tab has those it takes before the "
                                                "others (recorded 2026-12-28)"}


# Where the first row stands at the top, and the last one at the end. The end of free cooking's list was recorded (2026-12-18), the
# others follow from the length of the track.
RESTS = {FREE_LIST: (171, 582), SLOT_LIST: (171, 621), EXPLORE_LIST: (241, 621)}


class StackTable:
    """The list of a cooking screen, drawn. ``colours`` has the disc of each stack: a slot greys them out."""

    def __init__(self, count: int, *, view: tuple[int, int] = (1920, 1080), layout: ListLayout = FREE_LIST, end: float | None = None,
                 icons: bool = True):
        self.frame_viewport = GameViewport(view, top=0, height=view[1])
        self.capture_horizontal_scale = self.frame_viewport.horizontal_scale
        self.layout, self.count, self.rows = layout, count, -(-count // 4)
        self.colours = [(60, 166, 207), (165, 133, 159), (187, 181, 132), (198, 203, 203)]  # gold, purple, blue, white
        self.looks: dict[int, object] = {}  # what a stack looks like, when not like no other one
        self.icons = icons
        first, last = RESTS[layout]
        self.game = StoveList(lambda: first + (self.rows - 1) * ROW_PITCH - last if end is None else end, layout.scroll_view,
                              (layout.track[0] - 2, layout.track[1]))
        self.sent: list[str] = []
        self.deaf = 0  # so many drags of the thumb do nothing
        self.stopped = False

    def stack_at(self, index: int, at: float) -> tuple[int, int]:
        return COLUMN_X[index % 4], round(RESTS[self.layout][0] + index // 4 * ROW_PITCH - at)

    def draw(self) -> np.ndarray:
        """The panel at 1280x720."""
        shown, (top, bottom) = self.game.look(), self.layout.view
        panel = blank(720, 1280, LIST_BACKGROUND)
        for index in range(0 if shown.empty else self.count):
            x, y = self.stack_at(index, shown.at)
            if top - RING_RADIUS < y < bottom + RING_RADIUS:
                cv2.circle(panel, (x, y), RING_RADIUS, self.colours[index * len(self.colours) // self.count], -1)
                if self.icons:
                    icon = picture_of(self.looks.get(index, index))[PICTURE - 16:PICTURE + 16, PICTURE - 16:PICTURE + 16]
                    panel[y - 16:y + 16, x - 16:x + 16] = icon
        panel[:top], panel[bottom + 2:] = LIST_BACKGROUND, LIST_BACKGROUND
        if self.game.end:
            first, last = self.layout.track
            panel[first:last + 1, TRACK_X - 1:TRACK_X + 2] = TRACK_COLOR
        if shown.thumb is not None:
            panel[shown.thumb[0]:shown.thumb[1] + 1, TRACK_X - 3:TRACK_X + 4] = THUMB_COLOR
        return panel

    # ── Runtime ─────────────────────────────────────────────────────────
    def capture(self) -> np.ndarray:
        sx, sy = self.frame_viewport.horizontal_scale, self.frame_viewport.vertical_scale
        panel = self.draw()
        squeeze = np.array([[sx, 0, 0], [0, sy, 360 * (1 - sy)]], np.float32)
        return panel if sx == sy == 1 else cv2.warpAffine(panel, squeeze, (1280, 720), borderMode=cv2.BORDER_REPLICATE)

    def swipe(self, x1: float, y1: float, x2: float, y2: float, **_: object) -> bool:
        sx, sy = self.frame_viewport.horizontal_scale, self.frame_viewport.vertical_scale
        x, begin, down = x1 / sx, 360 + (y1 - 360) / sy, (y2 - y1) / sy
        thumb = self.game.thumb()
        if abs(x - TRACK_X) < 4 and thumb is not None and thumb[0] - 1 <= begin <= thumb[1] + 1:
            self.sent.append("thumb")
            self.deaf -= 1
            if self.deaf < 0:
                self.game.drag_thumb(down)
        else:
            self.sent.append("hand")
            self.game.drag(-down)
        return True

    def click(self, x: float, y: float, **_: object) -> bool:
        """What it does to the stacks is up to the test."""
        return True

    def sleep(self, seconds: float) -> None:
        pass

    def log(self, text: str, **_: object) -> None:
        pass


def stack_list(table: StackTable) -> StackList:
    return StackList(RuntimeOps(table), SimpleNamespace(list_layout=table.layout))  # type: ignore[arg-type]


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    table = StackTable(4 * 30 - 1 if long else 11, view=view)
    return Drawn(stack_list(table), lambda: table.game.at, lambda at: setattr(table.game, "at", at), table.game.end, rows=table.rows)
