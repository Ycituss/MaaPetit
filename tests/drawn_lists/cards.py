import cv2
import numpy as np

from obsyc.agent.cooking.recipes.l2.card_list import CardList
from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeListVision
from obsyc.agent.cooking.vision.recipe_cards import CATALOG_COLUMNS, PADLOCK_BELOW_CENTER
from obsyc.agent.game_view import GameViewport
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from tests._stove_list import StoveList, picture_of
from tests.blank import blank
from tests.drawn_lists import Drawn

LIST = "CardList"
PROOF = {"cooking/recipes/l2/card_list.py room_below": "no rim of a card stands out where the first one of the next row would begin, at least 20 px "
                                                       "above the lower edge of the list"}
SCENE = (62, 48, 55)  # behind the cards, at night; the list has no ground of its own
# As recorded (2026-12-18): from one row to the next, where the first one stands at the top and the last one at the end, how far
# above the bottom edge, and the same for the upper and the lower edge of what the list shows.
PITCH, FIRST, LAST_FOOT, TOP, FOOT = 153.6, 156, 720 - 567, 86, 720 - 658


class CardTable:
    """The recipe list of the stove, drawn. ``kinds`` has what each card is: b, bright and with its hats, d, dimmed for want of
    ingredients, or l, locked by the cooking level."""

    def __init__(self, count: int, *, view: tuple[int, int] = (1920, 1080), kinds: str = "bbbd", scene: tuple[int, int, int] = SCENE):
        self.frame_viewport = GameViewport(view, top=0, height=view[1])
        self.capture_horizontal_scale = self.frame_viewport.horizontal_scale
        self.size = round(1280 / self.frame_viewport.horizontal_scale), round(720 / self.frame_viewport.vertical_scale)
        self.count, self.rows, self.kinds, self.scene = count, -(-count // 3), kinds, scene
        self.game = StoveList(lambda: FIRST + (self.rows - 1) * PITCH - (self.size[1] - LAST_FOOT), self.size[1] - TOP - FOOT,
                              (TOP, self.size[1] - FOOT))
        self.sent: list[str] = []
        self.deaf = 0  # so many drags do nothing
        self.stopped = False

    def card_at(self, index: int, at: float) -> tuple[int, int]:
        return CATALOG_COLUMNS[index % 3], round(FIRST + index // 3 * PITCH - at)

    def draw(self) -> np.ndarray:
        """The left side of the window without its squeeze."""
        shown, (width, height) = self.game.look(), self.size
        frame = blank(height, width, self.scene)
        for index in range(0 if shown.empty else self.count):
            x, y = self.card_at(index, shown.at)
            if 0 < y - 64 < height:
                self.draw_card(frame, index, x, y)
        frame[:TOP] = frame[height - FOOT:] = self.scene
        if shown.thumb is not None:
            frame[shown.thumb[0]:shown.thumb[1] + 1, 431:442] = (np.array(self.scene) + 255) // 2  # the scene shows through
        return frame

    def draw_card(self, frame: np.ndarray, index: int, x: int, y: int) -> None:
        kind = self.kinds[index * len(self.kinds) // self.count]
        rim, inside = {"b": ((224, 248, 254), (187, 181, 132)), "d": ((147, 156, 159), (120, 115, 118)), "l": ((92, 108, 138), (50, 62, 84))}[kind]
        frame[y - 64:y + 79, x - 60:x + 61] = rim
        frame[y - 57:y + 72, x - 54:x + 54] = inside
        if kind == "l":
            lock = y + PADLOCK_BELOW_CENTER
            frame[lock - 11:lock + 11, x - 7:x + 11] = (66, 105, 137)
            return
        icon = picture_of(index)[:44, :44]
        if y > 22 and y + 22 < frame.shape[0]:
            frame[y - 22:y + 22, x - 22:x + 22] = icon
        frame[y + 52:y + 63, x - 6:x + 6] = (rim[0] - 1, 158 if kind == "d" else 235, 158 if kind == "d" else 240)

    # ── Runtime ─────────────────────────────────────────────────────────
    def capture(self) -> np.ndarray:
        frame = self.draw()
        return frame if frame.shape[:2] == (720, 1280) else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

    def swipe(self, x1: float, y1: float, x2: float, y2: float, **_: object) -> bool:
        self.sent.append("drag")
        self.deaf -= 1
        if self.deaf < 0:
            self.game.drag((y1 - y2) * self.size[1] / 720)
        return True

    def sleep(self, seconds: float) -> None:
        pass

    def log(self, text: str, **_: object) -> None:
        pass


def card_list(table: CardTable) -> CardList:
    return RecipeListVision(RuntimeOps(table)).card_list


def draw(view: tuple[int, int], *, long: bool) -> Drawn:
    table = CardTable(44 if long else 5, view=view)
    return Drawn(card_list(table), lambda: table.game.at, lambda at: setattr(table.game, "at", at), table.game.end, rows=table.rows)
