"""How the lists of the game are watched until they stand still, and what a scroll thumb tells of their way.

A scripted L1 shows one drawn picture after the other and notes every look and pause. A list is
drawn ``offset`` px further down (or, for the faces, to the side) than it rests.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from obsyc.agent.cooking.recipes.l2.recipe_list import RecipeListVision
from obsyc.agent.cooking.vision.ingredients import SWATCHES
from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.vision.ingredient_grid import COLUMN_X, FREE_LIST, LIST_BACKGROUND, THUMB_COLOR
from obsyc.agent.album.l2.album import ALBUM_SECTIONS, AlbumList, AlbumVision
from obsyc.agent.backpack.l2.backpack import BackpackVision
from obsyc.agent.crafting.l2.crafting import CraftTableVision
from obsyc.agent.neighbors.l2.faces import FaceRow
from obsyc.agent.layers.l1 import Command, Observation, Sent
from obsyc.agent.layers.l2.paging import content_travel, until_still
from obsyc.agent.task_control import TaskStopped

LOOK = "look"
NOISE = cv2.GaussianBlur(np.random.default_rng(7).integers(0, 256, (1100, 1700, 3), np.uint8), (0, 0), 3)
NOISE = cv2.normalize(NOISE, None, 0, 255, cv2.NORM_MINMAX)


class Screen:
    """What the visions use of L1. ``done`` has every look, every pause (its seconds) and every input.
    The task is stopped right after ``stop_after`` of them."""

    def __init__(self, pictures: Sequence[np.ndarray], *, stop_after: int | None = None, can_move: bool = False):
        self.pictures, self.stop_after, self.can_move = list(pictures), stop_after, can_move
        self.done: list[str | float] = []
        self.logs: list[str] = []
        self.shown: list[Observation] = []
        self.stopped = False

    def _do(self, what: str | float) -> None:
        self.done.append(what)
        self.stopped = self.stopped or len(self.done) == self.stop_after

    def observe(self) -> Observation:
        self.shown.append(Observation(self.pictures[min(len(self.shown), len(self.pictures) - 1)]))
        self._do(LOOK)
        return self.shown[-1]

    def wait(self, seconds: float) -> None:
        self._do(seconds)

    def _input(self, name: str) -> Command:
        self._do(name)
        return Command(Sent.SENT)

    def drag(self, *_: Any, **__: Any) -> Command:
        return self._input("drag")

    def wheel(self, *_: Any, **__: Any) -> Command:
        return self._input("wheel")

    def move(self, *_: Any, **__: Any) -> Command:
        return self._input("move")

    def log(self, text: str) -> None:
        self.logs.append(text)


# ── the wait itself, on pictures that are nothing but a place ───────────
def watch(places: Sequence[int], **options: Any) -> tuple[int, bool, int, list[int]]:
    """The place gone on from, whether it was still there, the looks it took, and what was read."""
    pictures: Any = iter(places)
    read: list[int] = []

    def place(picture: Any) -> int:
        read.append(picture)
        return picture

    settled = until_still(next(pictures), lambda: next(pictures), place, **options)
    latest: Any = settled.latest
    return latest, settled.still, settled.looks, read


def test_the_first_two_places_that_agree_end_the_wait():
    assert watch([9, 5, 2, 2, 7], most=8) == (2, True, 3, [9, 5, 2, 2])  # and every picture is read once


def test_a_wait_without_two_that_agree_ends_with_the_last_picture():
    assert watch([9, 5, 2, 1, 7], most=3) == (1, False, 3, [9, 5, 2, 1])


def test_a_list_may_have_to_stand_still_more_than_once_running():
    assert watch([9, 9, 2, 0, 0, 0, 7], most=6, in_a_row=2)[:3] == (0, True, 5)
    assert watch([9, 9, 2, 2, 0, 0, 7], most=5, in_a_row=2)[:3] == (0, False, 5)


def test_what_counts_as_the_same_place_is_up_to_the_list():
    assert watch([90, 50, 41, 39, 0], same=lambda a, b: abs(a - b) < 5, most=8)[:3] == (39, True, 3)


def test_a_list_goes_by_what_it_shows_for_every_length_of_its_thumb():
    assert content_travel(63, (100, 162), 508) == 508
    assert content_travel(-1, (100, 162), 508) == pytest.approx(-8.06, abs=0.01)
    assert content_travel(1, (100, 111), 508) == pytest.approx(42.3, abs=0.1)


# ── the lists ───────────────────────────────────────────────────────────
def recipe_cards(offset: int) -> np.ndarray:
    frame = np.full((720, 1280, 3), 110, np.uint8)
    for x in (97, 229, 360):
        frame[92 + offset:235 + offset, x - 60:x + 60] = (224, 248, 254)
    return frame


def stacks(offset: int) -> np.ndarray:
    frame = np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8)
    for y in (241, 310, 380):
        for x in COLUMN_X:
            cv2.circle(frame, (x, y + offset), 29, tuple(int(v) for v in SWATCHES[1]), -1)
    frame[500:560, 383:388] = THUMB_COLOR
    return frame


def scene(offset: int) -> np.ndarray:
    return NOISE[offset:offset + 720, :1280].copy()


def faces(offset: int) -> np.ndarray:
    return NOISE[:720, offset:offset + 1280].copy()


@dataclass(frozen=True)
class Watched:
    """One list: how to wait for it, its pictures, and what that is made of."""

    settle: Callable[[Any], Any]
    draw: Callable[[int], np.ndarray]
    every: float  # seconds before each further look
    most: int     # further looks before it is given up
    before: tuple[str, ...] = (LOOK,)  # up to the first picture of the list after the input
    stop: str | None = None  # what a stop says; None: only L1 notices one
    late: bool = False       # a stop during the pause is noticed after the next look


LISTS = {
    "recipes": Watched(lambda ops: RecipeListVision(ops).card_list.settle().latest, recipe_cards, 0.1, 10, stop="任务已停止", late=True),
    "stacks": Watched(lambda ops: StackList(ops, SimpleNamespace(list_layout=FREE_LIST)).settle().latest,  # type: ignore[arg-type]
                      stacks, 0.12, 14, stop="任务已停止", late=True),
    "album": Watched(lambda ops: AlbumVision(ops).settle().latest, scene, 0.15, 18, stop="图鉴同步已停止。", late=True),
    "backpack": Watched(lambda ops: BackpackVision(ops).settle().latest, scene, 0.12, 14, stop="背包扫描已停止。", late=True),
    "crafting table": Watched(lambda ops: CraftTableVision(ops, ()).settle().latest, scene, 0.12, 16, stop="家具制作已停止。"),
    "faces": Watched(lambda ops: FaceRow(ops).settle().latest, faces, 0.15, 12, stop="友邻喜好扫描已停止。"),
}


CHECKED = [name for name, watched in LISTS.items() if watched.stop is not None]


@pytest.fixture(params=LISTS)
def watched(request) -> Watched:
    return LISTS[request.param]


def looks(watched: Watched, count: int) -> list[str | float]:
    return [*watched.before, *(what for _ in range(count) for what in (watched.every, LOOK))]


def draw(watched: Watched, *offsets: int) -> list[np.ndarray]:
    """The pictures up to the gesture show the list where it was, the others at ``offsets``."""
    return [watched.draw(offset) for offset in (0,) * (watched.before.count(LOOK) - 1) + offsets]


def test_a_list_that_stands_still_is_looked_at_once_more(watched):
    ops = Screen(draw(watched, 4, 4))
    assert watched.settle(ops) is ops.shown[-1]
    assert ops.done == looks(watched, 1)


def test_a_moving_list_is_watched_until_two_pictures_agree(watched):
    ops = Screen(draw(watched, 40, 12, 4, 4, 30))
    assert watched.settle(ops) is ops.shown[-1]
    assert ops.done == looks(watched, 3)


def test_a_list_that_never_rests_is_given_up_and_goes_on_from_the_last_picture(watched):
    ops = Screen(draw(watched, *range(0, 200, 8)))
    settled = watched.settle(ops)
    assert ops.done == looks(watched, watched.most)
    if watched is not LISTS["album"]:  # which takes the calmest one instead
        assert settled is ops.shown[-1]


@pytest.mark.parametrize("name", CHECKED)
def test_a_stop_while_waiting_ends_the_task(name):
    watched = LISTS[name]
    pause = len(watched.before) + 1
    ops = Screen(draw(watched, 40, 12, 4, 4), stop_after=pause)
    with pytest.raises(TaskStopped, match=f"^{watched.stop}$"):
        watched.settle(ops)
    assert ops.done == looks(watched, 1)[:pause + watched.late]


@pytest.mark.parametrize("name", CHECKED)
def test_a_stop_before_the_wait_is_noticed_before_the_next_look(name):
    watched = LISTS[name]
    ops = Screen(draw(watched, 40, 12, 4, 4), stop_after=len(watched.before))
    with pytest.raises(TaskStopped, match=f"^{watched.stop}$"):
        watched.settle(ops)
    assert ops.done == looks(watched, 1)[:len(watched.before) + (not watched.late)]


# ── what only one of them does ──────────────────────────────────────────
def test_the_album_takes_the_calmest_picture_of_a_list_that_goes_on_gliding():
    ops = Screen(draw(LISTS["album"], *range(0, 361, 40), 364, *([0, 200] * 5)))
    settled = AlbumVision(ops).settle()  # type: ignore[arg-type]
    assert not settled.still and settled.latest is ops.shown[10]


@pytest.mark.parametrize("moving, restless", [(11, False), (12, True)])
def test_the_album_says_when_its_list_moved_for_long(moving, restless):
    ops: Any = Screen(draw(LISTS["album"], *([0, 200] * 9)[:moving], *([300] * 5)))
    clothing = ALBUM_SECTIONS[-1]
    listed = AlbumList(AlbumVision(ops), clothing, clothing.tabs[0], Observation(scene(300)), 1)
    assert listed.settle().still and listed.restless is restless


def test_the_cursor_is_moved_off_the_backpack_before_it_is_watched():
    ops = Screen(draw(LISTS["backpack"], 40, 4, 4), can_move=True)
    assert BackpackVision(ops).settle().latest is ops.shown[-1]  # type: ignore[arg-type]
    assert ops.done == [LOOK, "move", LOOK, 0.12, LOOK]
