"""The scan of the neighbors' gift preferences (``obsyc.neighbor_scan``), from the parameters to the report.

A small stand-in for the game sits below L1: it draws the profile page and the faces above it, answers
the key, clicks, drags and the wheel, and "reads" text it knows is there. After a click it shows the
neighbor before for some looks, as the game does. The things are made up; how well real ones are told
apart was measured on a recording, which is not part of the repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
import importlib.util
import json
from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from obsyc.agent.game_view import GameViewport
from obsyc.agent.img_types import OCRHit
from obsyc.agent.layers.l1 import Command, Sent
from obsyc.agent.layers.l1.ops import NOT_SENT, STALE
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l4 import task_report
from obsyc.agent.neighbors.gifts import GIFT_LIST, REACTIONS, Gifts, NeighborGifts, gift_icons, neighbor_gifts
from obsyc.agent.neighbors.l2 import faces, neighbors as page
from obsyc.agent.neighbors.l2.neighbors import Mark, NeighborVision
from obsyc.agent.neighbors.l3.neighbors import NeighborMacros, found_out
from obsyc.agent.neighbors.l4 import neighbor_scan
from obsyc.agent.neighbors.l4.neighbor_scan import neighbor_scan_task
from obsyc.agent.shared import current_account
from obsyc.agent.shared.world_hud import NAMES_ROI
from obsyc.agent.stats_accounts import compute_uid_ocr_roi
from obsyc.agent.task_control import TaskStopped
from tests.blank import blank

ROOT = Path(__file__).resolve().parents[1]
SESSION = "0123456789abcdef" * 2
VIEWS = [(1920, 1080), (2560, 1600), (3440, 1440)]
UID_ROI = compute_uid_ocr_roi((720, 1280))
REGIONS = (page.HEADER, page.MENU, page.PANEL, (NAMES_ROI[0] - 1280, *NAMES_ROI[1:]), page.STATUS)
GROUND, FACE = (62, 44, 15), (56, 36, 13)
# How the marks of the game are off the ground: a thing and a tag that are not found out, a tag that is.
HIDDEN_ITEM, HIDDEN_TAG, SHOWN_TAG = (9, 13, 7), (11, 16, 8), (47, 61, 33)
NAMES = "甲乙丙丁戊己庚辛壬癸"


def icon(name: str) -> np.ndarray:
    rng = np.random.default_rng(sum(map(ord, name)))
    image = np.zeros((106, 106, 4), np.uint8)
    for _ in range(6):
        shape = rng.normal(53, 24, (4, 2)).clip(8, 98).astype(np.int32)
        cv2.fillConvexPoly(image, cv2.convexHull(shape), (*(int(v) for v in rng.integers(30, 250, 3)), 255))
        cv2.polylines(image, [cv2.convexHull(shape)], True, (40, 45, 60, 255), 2)
    return image


@dataclass
class Person:
    """One neighbor of the small game: the marks of the page, by kind. "*" is a thing, "" not found out."""

    name: str
    love: list[str] = field(default_factory=lambda: ["*木马", "*"])
    like: list[str] = field(default_factory=lambda: ["红色", "", "木制", "头部饰品", ""])
    dislike: list[str] = field(default_factory=lambda: ["", "*"])
    status: str = "安居休闲"
    diary: bool = True


# In another order than the page has them, as for some neighbors in the handbook.
LISTED = {"love": Gifts({"木马": "2101", "风车": "2102"}, ()), "like": Gifts({}, ("木制", "浪漫", "红色", "头部饰品", "含海鲜")),
          "dislike": Gifts({"杂草": "50000"}, ("古典",))}
FOUND = {"love": {"2101": True, "2102": False},
         "like": {"#木制": True, "#红色": True, "#头部饰品": True, "#浪漫": False, "#含海鲜": False},
         "dislike": {"50000": False, "#古典": False}}
ICONS = {name: icon(name) for name in ("木马", "风车", "杂草", "灯塔")}


def neighbors(names) -> dict[str, NeighborGifts]:
    return {f"友{name}": NeighborGifts(f"n{NAMES.index(name)}", f"友{name}", LISTED) for name in names}


class Stars:
    """What ``RuntimeOps`` uses of a ``Runtime``, played by the pages of a few neighbors."""

    def __init__(self, people: list[Person], *, where="world", chosen=0, view=(1920, 1080)):
        self.people, self.where, self.chosen, self.shown = people, where, chosen, chosen
        self.frame_viewport = viewport = GameViewport(view, top=0, height=view[1])
        self.capture_horizontal_scale = viewport.horizontal_scale
        self.size = round(1280 / viewport.horizontal_scale), round(720 / viewport.vertical_scale)
        self.faces_at = 0.0  # how far the faces are moved to the left
        self.late = 0        # looks until the page shows the chosen neighbor, and then stands still
        self.delay = 5       # how many of them it takes after a click
        self.slides = self.sliding = 0  # looks 资料 takes to slide in once it was clicked; the faces do not move then
        self.ring = True     # whether the ring round the chosen face is seen
        self.faint: set[int] = set()  # faces that do not stand out from the gaps
        self.specks: set[int] = set()  # places beside the faces where something only looks like one
        self.stopped = False
        self.keys: list[str] = []
        self.clicks: list[tuple[int, int]] = []
        self.loading = 0  # looks that show neither page after the key was pressed
        self.stays = 0    # looks that still show the main screen before that
        self.key_works = self.drag_works = self.wheel_works = True
        self.cut = 0  # drags to the right that are refused midway, before they move anything
        self.moves, self.deaf = 0, range(0)  # of the faces: how many so far, and which of them the game does not answer
        self.lacks = ""  # "drag" or "wheel": what the controller of this computer does not have
        self.reads: dict[tuple[str, str], str] = {}  # what the text of a neighbor's page is taken for
        self.uid = ""
        self.logs: list[str] = []
        self.kept: list[str] = []
        self.coming: list[str] = []  # the pages of the next looks
        self.on_click = lambda: None

    # ── the picture ─────────────────────────────────────────────────────
    def _first_face(self) -> float:
        return self.size[0] / 2 + faces.FIRST_FACE - self.faces_at

    def _end(self) -> float:
        return max(0.0, faces.FIRST_FACE + (len(self.people) - 1) * faces.FACE_PITCH - 166)

    def _slide(self) -> int:
        return 60 if self.sliding else {1: 14, 2: 60}.get(self.late, 0)

    def _marks(self):
        """The marks of the page: middle, width of what is seen of it, and what it says."""
        person = self.people[self.shown]
        y = 181.0
        for kind in REACTIONS:
            yield kind, y, None
            row, x = y + page.FIRST_ROW, self.size[0] - 378 + self._slide()
            for mark in getattr(person, kind):
                width = 44 if mark[:1] == "*" else 70 if not mark else 46 + 16 * len(mark)
                if x + width > self.size[0] - 80 + self._slide():
                    row, x = row + page.ROW_PITCH, self.size[0] - 378 + self._slide()
                yield mark, row, (x + width / 2, width)
                x += width + 9
            y = row + 58

    def capture(self):
        width, height = self.size
        image = blank(height, width, GROUND)
        if self.coming:
            self.where = self.coming.pop(0)
        self.sliding = max(0, self.sliding - 1)
        if self.where in ("world", "nowhere"):
            image[:] = (90, 140, 120)
        else:
            if self.late > 0:
                self.late -= 1
                if self.late == 2:
                    self.shown = self.chosen
            middle = width // 2
            strip = image[:80, middle - 205:middle + 217]
            for index in self.specks:
                cv2.circle(strip, (round(self._first_face() + index * faces.FACE_PITCH) - middle + 205, faces.FACE_Y), 30, FACE, -1)
            for index in range(len(self.people)):
                x = round(self._first_face() + index * faces.FACE_PITCH) - middle + 205
                cv2.circle(strip, (x, faces.FACE_Y), 30, GROUND if index in self.faint else FACE, -1)
                cv2.circle(strip, (x, faces.FACE_Y), 19, tuple(int(v) for v in np.random.default_rng(index).integers(30, 250, 3)), -1)
                if index == self.chosen and self.ring:
                    cv2.circle(strip, (x, faces.FACE_Y), 29, (84, 212, 250), 4)
            if self.where == "profile":
                for mark, y, place in self._marks():
                    if place is not None:
                        self._draw(image, mark, y, *place)
        return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _draw(image, mark, y, x, width):
        x, y = round(x), round(y)
        if mark[:1] == "*":
            shown = page.ITEM_DISC if mark[1:] else np.add(GROUND, HIDDEN_ITEM)
            cv2.circle(image, (x, y), 22, tuple(int(v) for v in shown), -1)
            if mark[1:]:
                small = cv2.resize(icon(mark[1:]), (page.ITEM_ICON,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32)
                area = image[y - 17:y + 17, x - 17:x + 17]
                cover = small[:, :, 3:] / 255
                area[:] = small[:, :, :3] * cover + area * (1 - cover)
            return
        colour = tuple(int(v) for v in np.add(GROUND, SHOWN_TAG if mark else HIDDEN_TAG))
        half = round(width / 2)
        cv2.rectangle(image, (x - half + 18, y - 18), (x + half - 18, y + 18), colour, -1)
        for side in (-1, 1):
            cv2.circle(image, (x + side * (half - 18), y), 18, colour, -1)

    def _texts(self):
        """Everything there is to read: text, middle and height."""
        width = self.size[0]
        if self.where == "nowhere":
            return []
        if self.where == "world":
            return [("星湾", width - 200, 60, 18), ("背包", width - 40, 60, 18)]
        person = self.people[self.shown]
        name = person.name
        # The star in front of the title is read as a 3, and the title in two parts.
        texts = [("3星湾", 80, 40, 22), (f"·{name}", 165, 40, 22), ("友邻", 70, 152, 22), ("资料", 80, 211, 22),
                 (person.status, width / 2 - 85, 614, 18)] + ([("交换日记", 113, 392, 22)] if person.diary else [])
        if self.where == "profile":
            slide = self._slide()
            texts += [(name, width - 370 + slide, 100, 38), ("2月15日", width - 350 + slide, 134, 20)]
            for mark, y, place in self._marks():
                if place is None:
                    texts.append((page.HEADINGS[mark], width - 361 + slide, y, 22))
                elif mark[:1] == "*":
                    texts += [] if mark[1:] else [("2", place[0], y, 14)]  # a question mark
                else:
                    texts.append((mark or "???", place[0], y, 20))
        return [(self.reads.get((name, text), text), *place) for text, *place in texts]

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto", **_):
        if tuple(roi) == UID_ROI and frame.shape == (720, 1280, 3):
            return [OCRHit(f"UID:{self.uid}", (1100, 690, 120, 20), 1.0)] if self.uid else []
        sx, sy = self.frame_viewport.horizontal_scale, self.frame_viewport.vertical_scale
        across, down = 2 * sx * sy, 2 * sy
        x, y, w, h = min(REGIONS, key=lambda region: abs(region[2] * across - frame.shape[1]) + abs(region[3] * down - frame.shape[0]))
        x += self.size[0] // 2 if y == page.STATUS[1] else self.size[0] if x < 0 else 0
        return [OCRHit(text, (round((mx - x - 20) * across), round((my - y - tall / 2) * down), round(40 * across), round(tall * down)), 1.0)
                for text, mx, my, tall in self._texts() if x < mx < x + w and y < my < y + h]

    # ── the input ───────────────────────────────────────────────────────
    def press_key(self, key, **_):
        self.keys.append(key)
        if key == "star_bay" and self.key_works and self.where == "world":
            self.coming = ["world"] * self.stays + ["nowhere"] * self.loading + ["story"]
        return True

    def click(self, x, y, **_):
        self.clicks.append((x, y))
        x, y = x * self.size[0] / 1280, y * self.size[1] / 720
        if self.where == "world":
            assert abs(x - self.size[0] + 200) < 5 and abs(y - 60) < 5
            self.where = "story"
        elif x < 200:
            assert abs(y - 211) < 5
            self.where, self.sliding = "profile", self.slides
        else:
            index = round((x - self._first_face()) / faces.FACE_PITCH)
            assert abs(self._first_face() + index * faces.FACE_PITCH - x) < 6 and (0 <= index < len(self.people) or index in self.specks)
            if index != self.chosen and index not in self.specks:
                self.chosen, self.late = index, self.delay
        self.on_click()
        return True

    def swipe(self, x1, y1, x2, y2, **_):
        assert y1 == y2 and self.where == "profile"
        self.moves += 1
        if self.lacks == "drag":
            return False
        if x1 > x2 and self.cut:
            self.cut -= 1
            return False
        if self.drag_works and not self.sliding and self.moves not in self.deaf:
            self.faces_at = min(self._end(), max(0.0, self.faces_at + (x1 - x2) * self.size[0] / 1280 - 6))
        return True

    def scroll(self, x, y, *, dy, steps, **_):
        self.moves += 1
        if self.lacks == "wheel":
            return False
        if self.wheel_works and self.moves not in self.deaf:
            self.faces_at = min(self._end(), max(0.0, self.faces_at - dy / 120 * steps * 60))
        return True

    def sleep(self, seconds):
        pass

    def log(self, text, **_):
        self.logs.append(text)

    def diagnostic(self, category, reason, image=None, details=None):
        self.kept.append(reason)


class Refused(RuntimeOps):
    """L1 gives ``answer`` to the first ``count`` tries to move the faces to the right, and moves nothing."""

    def __init__(self, game: Stars, answer: Command, count: int):
        super().__init__(game)
        self._answer, self._left = answer, count
        self.tried: list[str] = []

    def _try(self, way: str, to_right: bool, send) -> Command:
        if to_right:
            self.tried.append(way)
        if not to_right or not self._left:
            return send()
        self._left -= 1
        if not self._answer.not_sent:
            self.invalidate()
        return self._answer

    def drag(self, start, end, **options):
        return self._try("drag", start[0] > end[0], lambda: super(Refused, self).drag(start, end, **options))

    def wheel(self, x, y, *, dy, **options):
        return self._try("wheel", dy < 0, lambda: super(Refused, self).wheel(x, y, dy=dy, **options))


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(neighbor_scan, "report_path", lambda: tmp_path / "neighbor-scan.json")
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)
    monkeypatch.setattr(current_account, "certain_account_key", lambda: "CN:500000001")
    return lambda: json.loads((tmp_path / "neighbor-scan.json").read_text(encoding="utf-8"))


def scan(game: Stars, known=NAMES, ops: RuntimeOps | None = None) -> bool:
    macros = NeighborMacros(NeighborVision(ops or RuntimeOps(game), ICONS), neighbors(known))
    return neighbor_scan_task(macros, {"session": SESSION})


class Interrupted(RuntimeOps):
    """The game loses focus right before click ``number`` goes out, and ``meanwhile`` happens before it is
    back. The click was aimed from the picture before that."""

    def __init__(self, game: Stars, number: int, meanwhile):
        super().__init__(game)
        self._left, self._meanwhile = number, meanwhile

    def click(self, x, y, **options):
        self._left -= 1
        if self._left == 0:
            self.invalidate()
            self._meanwhile()
        return super().click(x, y, **options)


# ── whole runs ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("view", VIEWS)
def test_reads_every_neighbor_from_the_main_screen(report, view):
    game = Stars([Person(f"友{name}") for name in NAMES], view=view)
    assert scan(game) is True
    result = report()
    assert (result["session"], result["status"], result["account"]) == (SESSION, "succeeded", "CN:500000001")
    assert result["results"] == {f"n{index}": FOUND for index in range(len(NAMES))}
    assert result["settled"] == {f"n{index}": True for index in range(len(NAMES))}
    assert game.keys == ["star_bay"] and not game.kept


@pytest.mark.parametrize("delay", [5, 9])
def test_everybody_is_reported_with_their_own_marks(report, delay):
    tags = LISTED["like"].tags
    game = Stars([Person(f"友{name}", like=[*tags[:index % 6], *[""] * (5 - index % 6)]) for index, name in enumerate(NAMES)],
                 where="profile", chosen=4)
    game.delay = delay
    assert scan(game) is True
    assert {key: found["like"] for key, found in report()["results"].items()} == {
        f"n{index}": {f"#{tag}": number < index % 6 for number, tag in enumerate(tags)} for index in range(len(NAMES))}


def test_starts_with_the_first_neighbor_wherever_the_page_is(report):
    for chosen in (0, 3, 9):
        game = Stars([Person(f"友{name}") for name in NAMES], where="profile", chosen=chosen)
        game.faces_at = game._end() if chosen == 9 else 0.0
        assert scan(game) is True
        assert list(report()["results"]) == [f"n{index}" for index in range(len(NAMES))] and not game.keys


@pytest.mark.parametrize("delay", [6, 8, 12])
def test_the_page_before_does_not_count_as_that_of_the_first_neighbor(report, delay):
    game = Stars([Person(f"友{name}") for name in "甲乙丙丁戊"], where="profile", chosen=3)
    game.delay = delay
    assert scan(game) is True
    assert list(report()["results"]) == [f"n{index}" for index in range(5)]


def test_the_first_neighbor_may_be_on_the_page_all_along(report):
    # The ring was not seen at first, so the scan clicks a face that is chosen already and the page stays.
    game = Stars([Person("友甲"), Person("友乙")], where="profile")
    game.ring, game.on_click = False, lambda: setattr(game, "ring", True)
    assert scan(game) is True
    assert report()["results"] == {"n0": FOUND, "n1": FOUND}


@pytest.mark.parametrize("chosen, number, by", [(0, 1, 0), (0, 3, 0), (0, 3, 1), (3, 1, 1)])
def test_a_refused_click_is_aimed_from_the_new_picture(report, chosen, number, by):
    # Whoever came back to the game moved the faces ``by`` some of them.
    game = Stars([Person(f"友{name}") for name in NAMES], where="profile", chosen=chosen)
    move = Interrupted(game, number, lambda: setattr(game, "faces_at", by * faces.FACE_PITCH))
    assert scan(game, ops=move) is True
    assert list(report()["results"]) == [f"n{index}" for index in range(len(NAMES))]


@pytest.mark.parametrize("now, reason", [({"chosen": 4, "shown": 4}, "切换了友邻"), ({"faces_at": 200.0}, "没有找到")])
def test_a_refused_click_never_leaves_neighbors_out_in_silence(report, now, reason):
    # Somebody chose another neighbor, or moved the chosen one out of sight.
    game = Stars([Person(f"友{name}") for name in NAMES], where="profile")
    assert scan(game, ops=Interrupted(game, 2, lambda: vars(game).update(now))) is False
    assert list(report()["results"]) == ["n0", "n1"] and reason in report()["lines"][-1]


def test_goes_on_when_the_key_or_a_drag_does_nothing(report):
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.key_works = game.drag_works = False
    assert scan(game) is True and len(report()["results"]) == len(NAMES)


@pytest.mark.parametrize("stays, loading", [(0, 2), (0, 10), (3, 0), (3, 6)])
def test_waits_until_the_page_has_come_up(report, stays, loading):
    game = Stars([Person("友甲")])
    game.stays, game.loading = stays, loading
    assert scan(game) is True and game.keys == ["star_bay"]


@pytest.mark.parametrize("where, key_works", [("story", True), ("world", False)])
def test_a_refused_click_on_the_way_there_is_sent_again(report, where, key_works):
    game = Stars([Person("友甲")], where=where)
    game.key_works = key_works
    assert scan(game, ops=Interrupted(game, 1, lambda: None)) is True
    assert len(game.keys) == (where == "world")


def test_the_faces_are_left_alone_until_the_page_rests(report):
    game = Stars([Person(f"友{name}") for name in NAMES], where="story", chosen=7)
    game.faces_at, game.slides, game.wheel_works = game._end(), 4, False
    assert scan(game) is True and len(report()["results"]) == len(NAMES)


def test_does_not_start_on_another_page_of_the_game(report):
    game = Stars([Person("友甲")], where="nowhere")
    assert scan(game) is False and not game.keys and not game.clicks
    assert "没有找到星湾" in report()["lines"][-1]


def test_gives_up_when_the_page_does_not_come_up(report):
    game = Stars([Person("友甲")])
    game.loading = 1000
    assert scan(game) is False and game.keys == ["star_bay"]
    assert "没有找到星湾" in report()["lines"][-1]


# ── the last neighbor ───────────────────────────────────────────────────
ALL = {f"n{index}": FOUND for index in range(len(NAMES))}
UNSURE = "没能确认友邻都看到了，可以再扫一次。"


@pytest.mark.parametrize("chosen", [0, 5])
def test_a_look_that_misses_a_face_is_not_the_end(report, monkeypatch, chosen):
    game, seen, missed = Stars([Person(f"友{name}") for name in NAMES], where="profile", chosen=chosen), faces.face_at, set()

    def face_at(picture, x):
        place = game.chosen, round(x)
        return seen(picture, x) if place in missed else missed.add(place)

    monkeypatch.setattr(faces, "face_at", face_at)
    assert scan(game) is True and report()["results"] == ALL
    assert report()["lines"][-1] == "友邻喜好扫描完成，读了 10 位友邻。"


@pytest.mark.parametrize("chosen", [0, 5])
def test_a_face_that_never_shows_is_passed_over_and_named(report, chosen):
    game = Stars([Person(f"友{name}") for name in NAMES], where="profile", chosen=chosen)
    game.faint = {4}
    assert scan(game) is True
    assert report()["results"] == {name: found for name, found in ALL.items() if name != "n4"}
    assert report()["lines"][-1] == f"友邻喜好扫描完成，读了 9 位友邻。没看到：友戊。{UNSURE}" and "没看清" in game.logs[-1]


@pytest.mark.parametrize("chosen", [0, 1])
@pytest.mark.parametrize("place", [-2, 3])
def test_what_only_looks_like_a_face_does_not_spoil_the_scan(report, monkeypatch, chosen, place):
    # Few faces may stand in the middle, with room on both sides.
    game = Stars([Person("友甲"), Person("友乙")], where="profile", chosen=chosen)
    game.specks = {place}
    monkeypatch.setattr(game, "_first_face", lambda: game.size[0] / 2 + faces.FIRST_FACE + 3 * faces.FACE_PITCH)
    assert scan(game, known="甲乙") is True
    assert report()["lines"][-1] == "友邻喜好扫描完成，读了 2 位友邻。"


def test_a_drag_that_was_cut_off_is_not_the_end(report):
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.cut, game.wheel_works = 1, False
    assert scan(game) is True and report()["results"] == ALL


REFUSALS = {"not sent": NOT_SENT, "uncertain": Command(Sent.UNCERTAIN), "focus lost": Command(Sent.SENT, focus_lost=True), "stale": STALE}


@pytest.mark.parametrize("answer, tried", [
    ("not sent", ["drag", "wheel"]),            # nothing reached the game: the other way can be tried at once
    ("uncertain", ["drag", "wheel", "drag"]),   # it may have: look, and as nothing moved, go another way about it
    ("focus lost", ["drag", "wheel", "drag"]),
    ("stale", ["drag", "drag", "drag"]),        # aimed from an old picture: the same from a new one
])
def test_every_refusal_of_a_move_has_its_answer(report, answer, tried):
    game = Stars([Person(f"友{name}") for name in NAMES])
    ops = Refused(game, REFUSALS[answer], len(tried) - 1)
    assert scan(game, ops=ops) is True and report()["results"] == ALL
    assert ops.tried[:len(tried)] == tried


@pytest.mark.parametrize("answer, ended, reason", [
    ("not sent", "failed", "翻动友邻头像失败"), ("uncertain", "succeeded", UNSURE), ("focus lost", "succeeded", UNSURE), ("stale", "failed", "画面一再过期")])
def test_refused_moves_are_never_the_last_neighbor(report, answer, ended, reason):
    game = Stars([Person(f"友{name}") for name in NAMES])
    assert scan(game, ops=Refused(game, REFUSALS[answer], 1000)) is (ended == "succeeded")
    assert (report()["status"], len(report()["results"])) == (ended, 6)  # those in sight before the first move
    assert reason in report()["lines"][-1]


def test_inputs_that_may_not_have_gone_out_say_nothing_about_the_end(report):
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.cut, game.wheel_works = 1000, False
    assert scan(game) is True and len(report()["results"]) == 6 and UNSURE in report()["lines"][-1]


@pytest.mark.parametrize("unanswered", range(2, 7))
def test_moves_that_are_not_answered_are_not_the_last_neighbor(report, unanswered):
    """Two of them were: a drag, and the wheel."""
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.deaf = range(3, 3 + unanswered)  # after the two that show the first neighbor
    assert scan(game) is True
    if UNSURE not in report()["lines"][-1]:
        assert report()["results"] == ALL
    else:
        assert unanswered > 5 and len(report()["results"]) == 6 and "翻页没有反应" in game.logs[-1]


@pytest.mark.parametrize("count, moves", [(3, 4), (6, 4), (7, 5), (10, 5), (14, 6)])
def test_the_first_and_the_last_neighbor_take_two_moves_each(report, count, moves):
    game = Stars([Person(f"友{number}") for number in range(count)])
    assert scan(game) is True and len(game.clicks) == count and game.moves == moves


@pytest.mark.parametrize("lacks", ["drag", "wheel"])
def test_one_way_to_move_the_faces_is_enough(report, lacks):
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.lacks = lacks
    assert scan(game) is True and report()["results"] == ALL


@pytest.mark.parametrize("count", [1, 3, 6, 7])
def test_the_neighbors_that_did_not_come_up_are_named(report, count):
    # The player may not have met them; that the scan missed them cannot be ruled out.
    game = Stars([Person(f"友{name}") for name in NAMES[:count]])
    assert scan(game) is True and len(report()["results"]) == count
    assert report()["lines"][-1] == (f"友邻喜好扫描完成，读了 {count} 位友邻。"
                                     f"没看到：{'、'.join(f'友{name}' for name in NAMES[count:])}。")


def test_what_is_not_certain_is_left_out(report):
    odd = [Person("友甲", love=["*灯塔", "*"]),                 # a thing the list does not have for them
           Person("友乙", like=["红色", "", "竹制", "", ""]),     # a tag it does not have
           Person("友丙", like=["红色", "", "木制"]),            # fewer than listed
           Person("友丁", dislike=["古典", "*灯"]),              # a picture like none
           Person("友戊")]
    game = Stars(odd)
    assert scan(game, known="甲乙丙丁") is True
    assert report()["results"] == {
        "n0": {"like": FOUND["like"], "dislike": FOUND["dislike"]},
        "n1": {**FOUND, "like": {"#红色": True}},
        "n2": {**FOUND, "like": {"#红色": True, "#木制": True}},
        "n3": {**FOUND, "dislike": {"#古典": True}},
    }
    assert report()["lines"][-6:-1] == [
        "友甲 · 已解锁 3 条，未解锁 4 条，「灯塔」不在程序的资料里，2 条没认准",
        "友乙 · 已解锁 2 条，未解锁 3 条，「竹制」不在程序的资料里，4 条没认准",
        "友丙 · 已解锁 3 条，未解锁 3 条，3 条没认准",
        "友丁 · 已解锁 5 条，未解锁 3 条，1 条没认准",
        "友戊 · 程序的资料里还没有这位友邻，没有记下"]
    assert len(game.kept) == 3


def test_a_list_older_than_the_game_is_noticed(report):
    # One more of everything than the program knows, and nothing is found out yet.
    game = Stars([Person("友甲", love=["*"] * 3, like=[""] * 6, dislike=["", "*", ""]),
                  Person("友乙", love=["*"] * 3, like=[""] * 6, dislike=["", "*", "", "*"])])
    assert scan(game, known="甲乙") is True
    # A kind of which nothing is certain is not mentioned, and neither is such a neighbor.
    assert report()["results"] == {"n0": {"dislike": {"50000": False}}}
    assert report()["lines"][-3:-1] == ["友甲 · 已解锁 0 条，未解锁 1 条，8 条没认准",
                                        "友乙 · 已解锁 0 条，未解锁 0 条，9 条没认准"]


def test_a_sign_before_a_heading_does_not_matter(report):
    game = Stars([Person("友甲"), Person("友乙")])
    game.reads = {("友甲", "反感"): "·反感", ("友乙", "喜爱"): "v喜爱"}
    assert scan(game) is True
    assert report()["results"] == {"n0": FOUND, "n1": FOUND}


UNCLEAR = [Person("友甲"), Person("友乙"), Person("友丙", dislike=[]), Person("友丁"), Person("友戊"), Person("友己"), Person("友庚")]
UNCLEAR_READS = {("友乙", "???"): "2??", ("友丁", "反感"): "反惑", ("友戊", "友戊"): "友戌",
                 **{("友己", heading): "" for heading in page.HEADINGS.values()}}


@pytest.mark.parametrize("chosen", [None, 1, 2, 3, 4])
def test_a_page_that_is_not_clear_does_not_hide_the_next_ones(report, chosen):
    game = Stars(UNCLEAR, where="world" if chosen is None else "profile", chosen=chosen or 0)
    game.reads = UNCLEAR_READS
    assert scan(game, known=NAMES[:7]) is True
    assert report()["results"] == {"n0": FOUND, "n6": FOUND}
    lines = report()["lines"]
    assert [line for line in lines if "没读清" in line] == [
        *(f"{name} · 资料没读清，没有记下" for name in ("友乙", "友丙", "友丁", "友戊", "友己")),
        "友邻喜好扫描完成，读了 2 位友邻。没读清：友乙、友丙、友丁、友戊、友己。"]
    assert len(game.kept) == 5  # a picture of each, to see why


def test_the_first_page_may_be_the_one_that_is_not_clear(report):
    game = Stars([Person("友丙", dislike=[]), Person("友甲")])
    assert scan(game, known="甲") is True  # nor does the program know this neighbor
    assert report()["results"] == {"n0": FOUND}
    assert "友丙 · 资料没读清，没有记下" in report()["lines"]


@pytest.mark.parametrize("which, misread", [(0, {"友甲": "友申"}), (1, dict.fromkeys(page.HEADINGS.values(), ""))])
def test_a_page_that_only_the_corner_names_is_that_of_the_neighbor_on_the_list(report, which, misread):
    # The star before the name there is read as one more character.
    person = f"友{NAMES[which]}"
    game = Stars([Person("友甲"), Person("友乙"), Person("友丙")])
    game.reads = {(person, text): other for text, other in {f"·{person}": f"k{person}", **misread}.items()}
    assert scan(game, known="甲乙丙") is True
    assert f"{person} · 资料没读清，没有记下" in report()["lines"]
    assert report()["lines"][-1] == f"友邻喜好扫描完成，读了 2 位友邻。没读清：{person}。"


def test_a_neighbor_that_comes_up_again_is_noticed_also_with_a_sign_before_the_name(report):
    # As when the faces moved another way than they should have.
    game = Stars([Person("友甲"), Person("友乙"), Person("k友甲")])
    assert scan(game, known="甲乙") is False
    assert "又回到了「友甲」" in report()["lines"][-1]


def test_no_clear_page_at_all_is_no_success(report):
    game = Stars([Person("友甲"), Person("友乙")])
    game.reads = {("友甲", "???"): "2??", ("友乙", "???"): "2??"}
    assert scan(game) is False
    assert (report()["status"], report()["results"]) == ("failed", {})


def test_tells_who_moved_in_only_when_it_is_certain(report):
    game = Stars([Person("友甲"), Person("友乙", status="正在星海旅行", diary=False), Person("友丙", status="休息中", diary=False)])
    assert scan(game) is True
    assert report()["settled"] == {"n0": True, "n1": False}
    assert "友乙 · 已解锁 4 条，未解锁 5 条，还没入住" in report()["lines"]


def test_who_moved_in_is_told_also_when_no_preference_is_certain(report):
    game = Stars([Person("友甲", love=["*"] * 3, like=[""] * 6, dislike=["", "*", "", "*"], status="正在星海旅行", diary=False), Person("友乙")])
    assert scan(game, known="甲乙") is True
    assert (report()["results"], report()["settled"]) == ({"n1": FOUND}, {"n0": False, "n1": True})


def test_a_page_that_never_stands_still_ends_the_scan(report):
    game = Stars([Person("友甲"), Person("友乙")])
    game.on_click = lambda: setattr(game, "late", 1000 if game.chosen else 0)
    assert scan(game) is False
    assert report()["status"] == "failed" and report()["results"] == {"n0": FOUND}


def test_does_not_start_without_knowing_the_account(report, monkeypatch):
    monkeypatch.setattr(current_account, "certain_account_key", lambda: None)
    game = Stars([Person("友甲")])
    assert scan(game) is False and not game.keys and not game.clicks
    game.uid = "500000002"
    assert scan(game) is True and report()["account"] == "CN:500000002"


@pytest.mark.parametrize("uid, certain", [("500000001", True), ("500000002", True), ("", False)])
def test_says_whether_the_game_showed_whose_it_is(report, uid, certain):
    game = Stars([Person("友甲")])
    game.uid = uid
    assert scan(game) is True
    assert report()["account"] == f"CN:{uid or '500000001'}" and report()["account_certain"] is certain
    assert ("没有读到游戏右下角的 UID" in report()["lines"][0]) is not certain


def test_stops_when_told_to(report):
    game = Stars([Person(f"友{name}") for name in NAMES])
    game.on_click = lambda: setattr(game, "stopped", len(game.clicks) > 3)
    with pytest.raises(TaskStopped):
        scan(game)
    assert report()["status"] == "stopped"


@pytest.mark.parametrize("session", [None, "", "A" * 32])
def test_needs_a_session(report, session):
    game = Stars([Person("友甲")])
    macros = NeighborMacros(NeighborVision(RuntimeOps(game), ICONS), neighbors("甲"))
    assert neighbor_scan_task(macros, {"session": session}) is False and not game.keys


# ── what a mark is, and what follows ────────────────────────────────────
def test_marks_of_the_recording_are_told_apart():
    for width, off, kind in ((36, (-10, 5, 31), (True, True)), (38, (-3, 6, 30), (True, True)), (36, (9, 12, 5), (True, False)),
                             (37, (11, 14, 7), (True, False)), (68, (47, 61, 32), (False, True)), (101, (44, 57, 30), (False, True)),
                             (61, (12, 17, 9), (False, False)), (62, (10, 14, 7), (False, False))):
        assert page.mark_of(width, off) == kind
    # A thing and a tag that are still fading in.
    assert page.mark_of(36, (-2, 1, 8)) is None and page.mark_of(68, (24, 30, 16)) is None


def test_two_marks_of_one_name_prove_nothing_about_the_rest():
    listed = Gifts({}, ("红色", "木制"))
    assert found_out([Mark(False, "红色"), Mark(False, "红色")], listed) == ({"#红色": True}, [])
    assert found_out([Mark(False, None), Mark(False, "红色")], listed) == ({"#红色": True, "#木制": False}, [])


# ── the data ────────────────────────────────────────────────────────────
def test_the_list_is_that_of_the_handbook():
    spec = importlib.util.spec_from_file_location("build_neighbor_gifts", ROOT / "scripts/build_neighbor_gifts.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert GIFT_LIST.read_text(encoding="utf-8") == script.gift_list()


def test_ci_checks_the_list_when_only_the_handbook_changes():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    [python] = re.findall(r"^ +python:\n((?: +- '.*'\n)+)", workflow, re.MULTILINE)
    assert any(fnmatch("client/src/data/handbook/neighbors.json", pattern) for pattern in re.findall(r"'(.*)'", python))


def test_every_thing_has_a_picture_like_no_other():
    icons = gift_icons()
    assert set(icons) == {name for neighbor in neighbor_gifts().values() for gifts in neighbor.gifts.values() for name in gifts.items}
    vision = NeighborVision(RuntimeOps(Stars([])), icons)
    for name, picture in icons.items():
        image = np.full((100, 100, 3), page.ITEM_DISC, np.uint8)
        small = cv2.resize(picture, (page.ITEM_ICON,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32)
        cover = small[:, :, 3:] / 255
        image[33:67, 33:67] = small[:, :, :3] * cover + image[33:67, 33:67] * (1 - cover)
        assert vision._thing(image, 49.5, 49.5) == name
