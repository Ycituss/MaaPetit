"""The refactored 万象收藏 scan (``obsyc.next.album_scan``), from the parameters to the report.

A small stand-in for the game sits below L1: it draws the album's pages, answers clicks and drags,
and "reads" text by finding which drawn name a picture shows. Real recordings and the real OCR
model are not part of the repository; the shapes here only follow their measured layout.
"""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from obsyc.agent.album.l2 import album
from obsyc.agent.album.l2.album import ALBUM_SECTIONS, AlbumStrip, AlbumTitle, AlbumVision
from obsyc.agent.album.l3.album import AlbumMacros
from obsyc.agent.album.l4 import album_scan
from obsyc.agent.album.l4.album_scan import ALL_TABS, AlbumPlan, AlbumReport, album_scan_task
from obsyc.agent.game_view import GameViewport
from obsyc.agent.img_types import OCRHit
from obsyc.agent.layers.l1 import Observation
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l4 import task_report
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.shared import current_account, kept_pictures
from obsyc.agent.shared.kept_pictures import load_pictures, pictures_for
from obsyc.agent.shared.l4 import reading
from obsyc.agent.stats_accounts import compute_uid_ocr_roi
from obsyc.agent.task_control import TaskStopped
from tests.blank import blank

SESSION = "0123456789abcdef" * 2
PAPER, INK, GREY = (227, 242, 243), (50, 60, 70), (150, 150, 150)
SECTIONS = {section.key: section for section in ALBUM_SECTIONS}
TITLES = {tab.key: tab.title for section in ALBUM_SECTIONS for tab in section.tabs}
UID_ROI = compute_uid_ocr_roi((720, 1280))
MARK = np.array([[{"#": 0, "+": 128, ".": 255}[char] for char in line] for line in album.UNKNOWN_MARK], np.uint8)


def word(index: int) -> str:
    return "".join(chr(65 + index // 26 ** place % 26) for place in (2, 1, 0)) + "Q"


def draw_word(image, text: str, x: int, y: int) -> None:
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(image, text, (x - width // 2, y + height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, INK, 2)


def plain_list(items: list[tuple[str, bool]], width: int, foot: int = 171) -> np.ndarray:
    """``foot``: how far above the screen's lower edge the last names rest."""
    columns = album.grid_columns(width)
    rows = -(-len(items) // len(columns))
    image = blank(round(237 + 198.4 * (rows - 1)) + foot, width, PAPER)
    for index, (name, owned) in enumerate(items):
        row, column = divmod(index, len(columns))
        x, y = columns[column], round(237 + 198.4 * row)
        shade = (40 + index * 37 % 180, 200 - index * 23 % 160, 60 + index * 53 % 190) if owned else GREY
        cv2.ellipse(image, (x, y - 85), (24 + index * 7 % 20, 22 + index * 5 % 18), 0, 0, 360, shade, -1)
        if not owned:
            area = image[y - 44:y - 44 + MARK.shape[0], x + 50:x + 50 + MARK.shape[1]]
            ink = 1 - MARK[:, :, None] / 255
            area[:] = area * (1 - ink) + np.array((200, 212, 214)) * ink
        draw_word(image, name, x, y)
    return image


def grouped_list(items: list[tuple[str, bool]], tab: str, width: int) -> np.ndarray:
    """Two groups, one of them after a partly filled row."""
    creature = tab in album.CREATURE_TABS
    pitch = 194 if creature else 198
    columns = [167 + 184 * i for i in range(16) if 167 + 184 * i + 85 <= width - 100]
    columns = columns[:-1] if tab == "crop" else columns
    image = blank(9000, width, PAPER)
    y, half = 119, len(items) // 2 + 1
    for group in (items[:half], items[half:]):
        cv2.circle(image, (95, y), 15, (35, 35, 35), -1)
        for index, (name, owned) in enumerate(group):
            row, column = divmod(index, len(columns))
            x, line = columns[column], y + 194 + row * pitch
            shade = (30, 60 + index * 31 % 190, 220 - index * 17 % 190) if owned else GREY
            cv2.ellipse(image, (x, line - 85), (24 + index * 7 % 20, 22 + index * 5 % 18), 0, 0, 360, shade, -1)
            if creature and not owned:
                cv2.putText(image, "???", (x - 18, line + 6), 0, 0.7, (180, 180, 180), 2)
            else:
                draw_word(image, name, x, line + (9 if tab == "dishes" else 0))
        y = y + 194 + (-(-len(group) // len(columns)) - 1) * pitch + 70
    return image[:y + 60]


class Album:
    """What ``RuntimeOps`` uses of a ``Runtime``, played by a small album."""

    def __init__(self, tabs: dict[str, list[tuple[str, bool]]], *, page="home", view=(1920, 1080)):
        self.tabs, self.page, self.view = tabs, page, view
        viewport = GameViewport(view, top=0, height=view[1])
        self.frame_viewport = viewport
        self.capture_horizontal_scale = viewport.horizontal_scale
        self.size = round(1280 / viewport.horizontal_scale), round(720 / viewport.vertical_scale)
        self.y = 0.0
        self.bar = 0.0
        self.stopped = False
        self.clicks: list[tuple[float, float]] = []
        self.drags = 0
        self.logs: list[str] = []
        self.names_read = 0
        self.popups = 0
        self.missed = 0          # clicks on a tab still to be swallowed
        self.fading = 0          # pictures for which the old page still shows after going back
        self.after = None
        self.deaf = range(0)     # drags of a list that the game does not answer
        self.springs = True      # a list dragged past its end stands higher for a few pictures
        self.spring: list[int] = []
        self.counts: dict[str, tuple[int, int]] = {}
        self.extra: dict[str, list[str]] = {}  # more words the title reads as
        self.uids: dict[str, list[str]] = {}  # what the UID reads as on each page, look by look; the last one stays
        self.on_drag = self.on_name = self.on_title = lambda: None
        self._lists: dict[str, np.ndarray] = {}
        self._words = {name: self._word(name) for items in tabs.values() for name, _ in items}

    @staticmethod
    def _word(name: str) -> np.ndarray:
        image = np.full((36, 180, 3), PAPER, np.uint8)
        draw_word(image, name, 90, 18)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[4:32, 50:130]

    # ── the pages ───────────────────────────────────────────────────────
    @property
    def section(self):
        return next((s for s in ALBUM_SECTIONS if self.page == s.lead or self.page in [t.key for t in s.tabs]), None)

    def _bar(self) -> list[str]:
        section = self.section
        return ([section.lead] if section.lead else []) + [tab.key for tab in section.tabs]

    def _icons(self) -> list[float]:
        """The tab buttons' places, on the uniform picture."""
        section, middle = self.section, self.size[0] / 2
        if section.buttons:
            return [middle + x - 640 for x in section.buttons]
        first = -194.0 if len(self._bar()) <= 8 else -206.0
        return [middle + first + album.TAB_PITCH * index - self.bar for index in range(len(self._bar()))]

    def _list(self) -> np.ndarray:
        if self.page not in self._lists:
            items, width = self.tabs.get(self.page, []), self.size[0]
            # 家具 ends so low that its last names rest under the foot of the page.
            self._lists[self.page] = (grouped_list(items, self.page, width) if self.section.grouped else
                                      plain_list(items, width, 102 if self.section.key == "furniture" else 171))
        return self._lists[self.page]

    def capture(self):
        width, height = self.size
        image = blank(height, width, PAPER)
        if self.page not in ("home", "world"):
            if self.page != self.section.lead:
                top = round(self.y) + (self.spring.pop(0) if self.spring else 0)
                part = self._list()[top:top + height]
                image[:len(part)] = part
                if not self.section.grouped:  # what stands over the foot of the list
                    cv2.rectangle(image, (45, height - 104), (247, height - 30), (92, 122, 180), -1)
                    cv2.rectangle(image, (width - 424, height - 88), (width - 75, height - 34), (40, 40, 46), -1)
            image[:80] = PAPER
            image[8:80, width // 2 - 240:width // 2 + 240] = (62, 60, 58)
            seed = sum(map(ord, self.page))
            for index in range(6):  # another title is another picture
                x = 20 + index * 38
                image[16:60, x:x + 30] = [(seed * (index + 3) * 41 + shade * 90) % 256 for shade in range(3)]
            if not self.section.grouped:
                x = self._icons()[self._bar().index(self.page)]
                if abs(x - width / 2) < 236:
                    cv2.circle(image, (round(x), album.BAR_Y), 23, (70, 205, 250), -1)
        if self.popups:
            image = (image * 0.35).astype(np.uint8)
        return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA) if self.size != (1280, 720) else image

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto", **_):
        x, y, width, height = (int(value) for value in roi)
        if frame.shape[:2] != (720, 1280):
            return self._read_name(frame)
        if (x, y, width, height) == UID_ROI:
            looks = self.uids.get(self.page, self.uids.get("", [""]))
            uid = looks.pop(0) if len(looks) > 1 else looks[0]
            return [OCRHit(f"UID:{uid}", (1100, 690, 120, 20), 1.0)] if uid else []
        if (x, y) == (65, 0):
            self.on_title()
            return [OCRHit(text, (70, 20, 90, 30), 1.0) for text in self._heading()]
        if self.popups and y > 500:
            return [OCRHit("点击屏幕继续", (560, 640, 160, 30), 1.0)]
        return []

    def _heading(self) -> list[str]:
        if self.fading:
            self.fading -= 1
            return ["生物 水生", "1/2"]
        if self.page in ("home", "world"):
            return ["万象收藏"] if self.page == "home" else ["星布谷地"]
        section = self.section
        if self.page == section.lead:
            return [section.title, section.lead, "0/12"]
        items = self.tabs.get(self.page, [])
        owned, total = self.counts.get(self.page, (sum(owned for _, owned in items), len(items)))
        return [section.title, TITLES[self.page], f"{owned}/{total}", *self.extra.get(self.page, [])]

    def _read_name(self, picture):
        self.names_read += 1
        self.on_name()
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (round(picture.shape[1] / 3 / self.capture_horizontal_scale), picture.shape[0] // 3))
        gray = cv2.copyMakeBorder(gray, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
        fits = {name: float(cv2.matchTemplate(gray, shape, cv2.TM_CCOEFF_NORMED).max())
                for name, shape in self._words.items()}
        name = max(fits, key=lambda key: fits[key])
        assert fits[name] > 0.6, "the picture shows no name"
        return [OCRHit(name, (0, 0, *picture.shape[1::-1]), 1.0)]

    # ── the input ───────────────────────────────────────────────────────
    def _place(self, x, y) -> tuple[float, float]:
        return x * self.size[0] / 1280, y * self.size[1] / 720

    def click(self, x, y, *, post_delay=0.45):
        self.clicks.append((x, y))
        x, y = self._place(x, y)
        width, height = self.size
        if self.popups:
            self.popups -= 1
        elif self.page == "home":
            for section in ALBUM_SECTIONS:
                place = width / 2 + section.label[0] - 640, height / 2 + section.label[1] - 360
                if abs(x - place[0]) < 60 and abs(y - place[1]) < 40:
                    self._open(section.lead or section.tabs[0].key)
                    self.bar = 0.0
        elif self.page != "world":
            if abs(x - (width - 58)) < 25 and abs(y - 40) < 25:
                self.page = "home"
                self.fading = self.after or 0
            elif abs(y - album.BAR_Y) < 28 and abs(x - width / 2) < 238:
                for key, place in zip(self._bar(), self._icons()):
                    if abs(x - place) < 24:
                        if self.missed:
                            self.missed -= 1
                        else:
                            self._open(key)
                        break
        return True

    def _open(self, page: str) -> None:
        self.page, self.y = page, 0.0

    def swipe(self, x1, y1, x2, y2, *, post_delay=0.35, **_):
        self.drags += 1
        self.on_drag()
        x1, y1 = self._place(x1, y1)
        x2, y2 = self._place(x2, y2)
        if self.popups or self.page in ("home", "world"):
            return True
        if y1 < 80:
            reach = max(0.0, (len(self._bar()) - 8.5) * album.TAB_PITCH)
            self.bar = min(reach, max(0.0, self.bar - (x2 - x1)))
        elif self.page != self.section.lead and self.drags not in self.deaf:
            end = max(0, len(self._list()) - self.size[1])
            wanted = self.y - (y2 - y1) * (1 + self.drags % 4 * 0.03)
            self.y = min(end, max(0.0, wanted))
            past = min(140, round((wanted - end) * 0.45)) if self.springs and not self.section.grouped else 0
            self.spring = [round(past * share) for share in (0.7, 0.35, 0.15, 0.05)] if past > 0 else []
            self.sleep(post_delay)
        return True

    def sleep(self, seconds):
        if seconds >= 0.1:
            self.spring = []

    def log(self, text, **_):
        self.logs.append(text)


def items(count: int, owned, start: int = 0) -> list[tuple[str, bool]]:
    return [(word(start + index), index in owned) for index in range(count)]


def collected(game: Album, tab: str) -> list[str]:
    return [name for name, owned in game.tabs[tab] if owned]


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "album-sync.json"
    monkeypatch.setattr(album_scan, "report_path", lambda: path)
    monkeypatch.setattr(kept_pictures, "cache_path", tmp_path.joinpath)
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)
    monkeypatch.setattr(current_account, "certain_account_key", lambda: "CN:500000001")
    return lambda: json.loads(path.read_text(encoding="utf-8"))


def scan(game: Album, tabs, **params) -> bool:
    macros = AlbumMacros(AlbumVision(RuntimeOps(game)))
    return album_scan_task(macros, {"session": SESSION, "speed": 1, "tabs": list(tabs), **params})


# ── whole runs ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("view", [(1920, 1080), (2560, 1600), (3440, 1440)])
def test_reads_every_kind_of_list_on_every_screen(report, view):
    game = Album({
        "fish": items(33, {0, 4, 9, 18, 19, 27, 32}),
        "dishes": items(31, {1, 2, 11, 25}, 100),
        "furniture-living": items(45, {0, 7, 8, 21, 44}, 200),
    }, view=view)
    assert scan(game, game.tabs) is True
    result = report()
    assert result["session"] == SESSION and result["status"] == "succeeded" and result["skipped"] == {}
    assert result["results"] == {
        tab: {"count": len(collected(game, tab)), "total": len(game.tabs[tab]), "names": collected(game, tab), "whole": True}
        for tab in game.tabs
    }


def test_the_tab_bar_is_dragged_to_a_tab_beyond_its_edge(report):
    game = Album({"clothing-tools": items(8, {5}), "clothing-one-pieces": items(9, {0}, 20)})
    assert scan(game, ["clothing-tools"]) is True
    assert game.bar > 0 and report()["results"]["clothing-tools"]["names"] == [word(5)]
    game.page = "clothing-tools"
    vision = AlbumVision(RuntimeOps(game))
    section = SECTIONS["clothing"]
    observation, title = vision.find_title(section.words)
    assert vision.open_tab(section, section.tabs[0], observation, title)[1].says(("连体装",)) and game.bar == 0


def test_an_empty_tab_is_not_scrolled(report):
    game = Album({"land": items(30, set())})
    assert scan(game, ["land"]) is True
    assert game.drags == 0 and report()["results"] == {"land": {"count": 0, "total": 30, "names": [], "whole": True}}


# ── whose album it is ───────────────────────────────────────────────────
ME, OTHER = "CN:500000001", "CN:600000002"  # the client's current account, and one it does not have open


@pytest.mark.parametrize("home, fish, dishes, account, certain", [
    (["500000001"], ["500000001"], ["500000001"], ME, True),
    (["600000002"], ["600000002"], ["600000002"], OTHER, True),      # another account is logged in
    ([""], [""], [""], ME, False),                                   # no UID to be read: only assumed
    (["600000002", ""], [""], [""], None, False),                    # read once and not a second time
    (["600000002"], [""], [""], OTHER, False),                       # two looks at one page that stands still
    (["500000001"], [""], [""], ME, True),                           # not misread: it is just the client's account
    (["500000001"], [""], ["500000001"], ME, True),                  # hard to read on one page
    ([""], ["500000001"], [""], ME, True),
    ([""], ["600000002"], ["600000002"], OTHER, True),
    ([""], [""], ["600000002"], OTHER, False),
    (["500000007"], ["500000001"], ["500000001"], ME, True),         # one digit misread, twice off one picture
    ([""], ["500000007", ""], ["500000001"], ME, True),
    ([""], ["500000007"], [""], ME, False),                          # nor does it make another account of it
])
def test_the_report_says_whose_album_it_is_and_whether_that_is_certain(report, home, fish, dishes, account, certain):
    game = Album({"fish": items(4, {0}), "dishes": items(4, {1}, 10)})
    game.uids = {"home": home, "fish": fish, "dishes": dishes}
    assert scan(game, game.tabs) is True
    assert (report()["account"], report()["account_certain"]) == (account, certain)
    assert any("没有认准右下角的 UID" in line for line in report()["lines"]) is not certain


@pytest.mark.parametrize("home, tabs, said, named", [
    (["500000001"], [""], [], False),
    (["600000002"], ["600000002"], [], False),
    ([""], [""], ["没有读到"], False),
    (["600000002", ""], [""], ["没有读清"], False),
    ([""], ["600000002"], ["没有读到", "读到了"], False),             # another page still has to show it
    (["600000002", ""], ["500000001"], ["没有读清", "读到了"], True),
])
def test_the_log_says_how_the_uid_read_and_names_no_account_to_save_to_before_it_is_certain(report, home, tabs, said, named):
    """Until then that is for the client to ask."""
    game = Album({"fish": items(4, {0}), "dishes": items(4, {1}, 10)})
    game.uids = {"home": home, "": tabs}
    assert scan(game, game.tabs) is True
    lines = report()["lines"]
    assert [line.partition("游戏右下角的 UID")[0] for line in lines if "游戏右下角的 UID" in line] == said
    assert any("结果会存到" in line for line in lines) is named


def test_an_album_that_could_belong_to_several_accounts_is_read_all_the_same(report, monkeypatch):
    monkeypatch.setattr(current_account, "certain_account_key", lambda: None)
    game = Album({"fish": items(4, {0})})
    assert scan(game, game.tabs) is True
    assert (report()["account"], report()["account_certain"]) == (None, False)
    assert report()["results"]["fish"]["names"] == [word(0)]


def test_a_failed_scan_says_whose_album_it_was_too(report):
    game = Album({"fish": items(12, {0}), "land": items(60, {1}, 40)})
    game.uids = {"": ["600000002"]}
    game.on_drag = lambda: setattr(game, "page", "world") if game.page == "land" else None
    assert scan(game, game.tabs) is False
    assert (report()["account"], report()["account_certain"]) == (OTHER, True)


def test_the_report_says_when_the_sync_began(report, monkeypatch):
    """What was marked in the client since then may not have been in the album yet when its page was read."""
    times = iter(["2026-12-25T00:00:00Z", "2026-12-25T00:09:00Z"])
    monkeypatch.setattr(reading, "now", lambda: next(times))
    game = Album({"fish": items(4, {0})})
    assert scan(game, game.tabs) is True and report()["started_at"] == "2026-12-25T00:00:00Z"


# ── a count that is not clear (review of #1477) ─────────────────────────
@pytest.mark.parametrize("counts,extra", [((0, 12), ["2/12"]), ((2, 12), ["5/12"]), ((13, 12), []), ((0, 0), [])])
def test_a_tab_whose_count_stays_unclear_is_left_alone(report, counts, extra):
    """Taken for 0, 「植物 作物 0/12 2/12」 cleared what the client had."""
    game = Album({"crop": items(12, {0, 1}), "flower": items(12, {3}, 40)})
    game.counts["crop"], game.extra["crop"] = counts, extra
    assert scan(game, game.tabs) is True
    result = report()
    assert set(result["results"]) == {"flower"} and result["skipped"] == {}
    assert any(line.startswith("作物 · 标题里的收集数量认不清") for line in result["lines"])
    assert any("没有同步，本地进度不变：作物。" in line for line in result["lines"][-2:])


def test_nothing_is_reported_when_every_count_stays_unclear(report):
    game = Album({"crop": items(12, {0, 1})})
    game.counts["crop"], game.extra["crop"] = (0, 12), ["2/12"]
    assert scan(game, ["crop"]) is False
    assert report()["results"] == {} and report()["status"] == "failed" and "作物" in report()["lines"][-1]
    assert game.drags == 0


@pytest.mark.parametrize("readings,count", [
    ([((0, 12), []), ((2, 12), [])], 2),                         # a digit was missed at first
    ([((0, 12), ["2/12"]), ((2, 12), [])], 2),                   # clear at the second look
    ([((0, 12), []), ((0, 96), []), ((2, 12), [])], 2),          # two zeros of different totals
    ([((0, 12), []), ((0, 12), ["2/12"]), ((2, 12), [])], 2),
    ([((0, 12), ["2/12"]), ((0, 12), []), ((0, 12), [])], 0),    # a true 0 needs two clear readings
])
def test_a_title_is_read_until_its_count_is_clear(report, readings, count):
    game = Album({"crop": items(12, {0, 1} if count else set())})
    left = list(readings)

    def change():
        if game.page == "crop":
            game.counts["crop"], game.extra["crop"] = left.pop(0) if len(left) > 1 else left[0]

    game.on_title = change
    assert scan(game, ["crop"]) is True
    assert report()["results"] == {"crop": {"count": count, "total": 12, "names": collected(game, "crop"), "whole": True}}
    assert (game.drags == 0) is (count == 0)


def test_pictures_of_collected_furniture_and_clothing_are_kept(report, tmp_path):
    game = Album({"furniture-decor": items(23, {0, 7, 20}), "fish": items(9, {2}, 40)})
    assert scan(game, game.tabs) is True
    assert [path.name for path in (tmp_path / "album-pictures").iterdir()] == ["furniture-decor.npz"]
    path = tmp_path / "album-pictures" / "furniture-decor.npz"
    kept = dict(load_pictures(path))
    assert list(kept) == collected(game, "furniture-decor") and pictures_for(path) == 3
    assert all(picture.cover.max() > 0.9 and picture.cover[4, 4] == 0 for picture in kept.values())

    # Counts that match the client's skip a tab only when its pictures were kept with the same count.
    known = {tab: {"owned": len(collected(game, tab)), "total": len(game.tabs[tab])} for tab in game.tabs}
    game.page = "home"
    assert scan(game, game.tabs, known_counts=known) is True
    assert report()["skipped"] == {"furniture-decor": 3, "fish": 1}
    path.unlink()
    game.page = "home"
    assert scan(game, game.tabs, known_counts=known) is True
    assert report()["skipped"] == {"fish": 1} and [name for name, _ in load_pictures(path)] == list(kept)


def test_pictures_that_cannot_be_kept_do_not_fail_the_scan(report, monkeypatch):
    def refuse(*_):
        raise OSError("disk full")

    monkeypatch.setattr(album_scan, "save_pictures", refuse)
    monkeypatch.setattr(album_scan, "write_message", lambda *_: None)
    game = Album({"clothing-hair": items(8, {1})})
    assert scan(game, game.tabs) is True and report()["results"]["clothing-hair"]["names"] == [word(1)]


# ── getting there ───────────────────────────────────────────────────────
def test_nothing_is_clicked_outside_the_album(report):
    game = Album({"fish": items(4, {0})}, page="world")
    assert scan(game, ["fish"]) is False
    assert game.clicks == [] and game.drags == 0
    assert report()["status"] == "failed" and "万象收藏首页" in report()["lines"][-1]


def test_an_open_page_is_left_first_and_only_once(report):
    game = Album({"fish": items(4, {0}), "dishes": items(4, {1}, 10)}, page="fish")
    game.after = 3  # the old page still shows in the first pictures after the click
    assert scan(game, ["dishes"]) is True
    back = [place for place in game.clicks if place[0] > 1200]
    assert len(back) == 1 and report()["results"]["dishes"]["names"] == [word(11)]


def test_a_missed_tab_click_is_made_again(report):
    game = Album({"star": items(4, {2})})
    game.missed = 1
    assert scan(game, ["star"]) is True
    assert report()["results"]["star"]["names"] == [word(2)]


def test_a_reward_popup_is_closed_before_reading_on(report):
    game = Album({"fish": items(33, {0, 30})})
    opened = []

    def reward():
        if game.page == "fish" and not opened:
            opened.append(True)
            game.popups = 2

    game.on_title = reward
    assert scan(game, ["fish"]) is True
    assert game.popups == 0 and report()["results"]["fish"]["names"] == [word(0), word(30)]


# ── skipping ────────────────────────────────────────────────────────────
def test_a_tab_with_the_same_counts_is_skipped_on_two_readings(report):
    game = Album({"fish": items(33, {0, 1}), "land": items(30, {4})})
    known = {"fish": {"owned": 2, "total": 33}, "land": {"owned": 0, "total": 30}}
    assert scan(game, game.tabs, known_counts=known) is True
    assert report()["skipped"] == {"fish": 2} and set(report()["results"]) == {"land"}


def test_a_second_reading_that_differs_scans_the_tab(report):
    game = Album({"fish": items(12, {0, 1})})
    titles = []

    def change():
        titles.append(game.page)
        game.counts["fish"] = (1, 12) if titles.count("fish") == 1 else (2, 12)

    game.on_title = change
    assert scan(game, ["fish"], known_counts={"fish": {"owned": 1, "total": 12}}) is True
    assert report()["skipped"] == {} and report()["results"]["fish"]["names"] == [word(0), word(1)]


@pytest.mark.parametrize("title,known,same", [
    (AlbumTitle("生物水生2/12", 2, 12, True), {"fish": (2, 12)}, True),
    (AlbumTitle("生物水生2/13", 2, 13, True), {"fish": (2, 12)}, False),
    (AlbumTitle("生物水生2/12", 2, 12, False), {"fish": (2, 12)}, False),
    (AlbumTitle("生物水生2/12", 2, 12, True), {}, False),
    (AlbumTitle("生物水生0/0", 0, 0, True), {"fish": (0, 0)}, False),
])
def test_only_a_clear_equal_count_is_unchanged(title, known, same):
    plan = AlbumPlan(SESSION, frozenset({"fish"}), known=known)
    assert plan.unchanged(SECTIONS["creature"].tabs[0], title) is same


# ── stopping and failing ────────────────────────────────────────────────
def test_a_stop_while_reading_names_keeps_only_whole_tabs(report):
    game = Album({"fish": items(12, {0}), "land": items(12, {1, 2, 3}, 40)})

    def stop():
        game.stopped = game.names_read >= 3

    game.on_name = stop
    with pytest.raises(TaskStopped):
        scan(game, game.tabs)
    clicks = len(game.clicks)
    assert report()["status"] == "stopped" and set(report()["results"]) == {"fish"}
    assert len(game.clicks) == clicks


def test_another_page_while_scrolling_fails_and_keeps_the_tabs_before(report):
    game = Album({"fish": items(12, {0}), "land": items(60, {1}, 40)})

    def leave():
        if game.page == "land" and game.drags > 12:
            game.page = "world"

    game.on_drag = leave
    assert scan(game, game.tabs) is False
    assert report()["status"] == "failed" and set(report()["results"]) == {"fish"}
    assert "陆地" in report()["lines"][-1] and game.logs


def test_more_collected_items_than_the_title_says_are_not_reported(report):
    game = Album({"furniture-other": items(7, {0, 1, 2}), "furniture-plants": items(7, {4}, 30)})
    game.counts["furniture-other"] = (2, 7)
    assert scan(game, game.tabs) is True
    assert set(report()["results"]) == {"furniture-plants"}
    assert any("没有采用" in line for line in report()["lines"])


def test_a_living_tab_whose_count_stays_unclear_is_left_alone_too(report):
    game = Album({"furniture-other": items(7, {0, 1}), "furniture-plants": items(7, {4}, 30)})
    game.extra["furniture-other"] = ["0/7"]
    assert scan(game, game.tabs) is True
    assert set(report()["results"]) == {"furniture-plants"}
    assert any("没有同步，本地进度不变" in line for line in report()["lines"][-2:])


@pytest.mark.parametrize("view", [(1920, 1080), (2560, 1600), (3440, 1440)])
@pytest.mark.parametrize("count", [13, 25, 32])
def test_the_last_row_under_the_foot_of_the_page_is_read(report, view, count):
    game = Album({"furniture-living": items(count, {0, count - 1})}, view=view)
    assert scan(game, game.tabs) is True
    result = report()["results"]["furniture-living"]
    assert result["names"] == collected(game, "furniture-living")


def test_a_last_row_that_never_shows_is_reported_as_not_seen(report):
    game = Album({"furniture-living": items(25, {0, 24}), "furniture-other": items(7, {4}, 30)})
    game.springs = False
    assert scan(game, game.tabs) is True
    assert report()["results"]["furniture-living"] == {"count": 2, "total": 25, "names": [word(0)], "whole": False}
    assert report()["results"]["furniture-other"]["names"] == [word(34)]
    assert any("列表里数到 24 件，标题写着 25 件" in line for line in report()["lines"])


@pytest.mark.parametrize("tab", ["fish", "dishes", "furniture-living", "clothing-tops"])
@pytest.mark.parametrize("unanswered", [3, 4, 5])
def test_drags_that_are_not_answered_are_no_end(report, tab, unanswered):
    """Three of them ended the list, and what is further down was not read."""
    game = Album({tab: items(60, {0, 31, 59})})
    game.deaf = range(6, 6 + unanswered)
    assert scan(game, [tab]) is True
    assert report()["results"][tab]["names"] == collected(game, tab)


@pytest.mark.parametrize("tab", ["fish", "furniture-living"])
def test_a_game_that_no_longer_answers_leaves_a_part(report, tab):
    game = Album({tab: items(60, {0, 59})})
    game.deaf = range(6, 1000)
    assert scan(game, [tab]) is True
    result = report()["results"][tab]
    assert (result["names"], result["whole"]) == ([word(0)], False) and "翻页没有反应" in report()["lines"][-3]


@pytest.mark.parametrize("tab, count, drags", [("fish", 60, 2), ("clothing-tops", 60, 2), ("furniture-living", 60, 3), ("furniture-other", 7, 2)])
def test_a_list_with_as_many_as_the_title_says_takes_no_more_proof(report, tab, count, drags):
    """Two that change nothing at each end. One more brings up the last row of a long list of 家具."""
    game, moved = Album({tab: items(count, {0, count - 1})}), []
    game.on_drag = lambda: moved.append(game.y)
    assert scan(game, [tab]) is True and report()["results"][tab]["names"] == collected(game, tab)
    assert moved[:3] == [0, 0, 0] and moved.count(moved[-1]) == (drags if count > 7 else 4)


def test_a_list_that_would_not_stand_still_is_dragged_slower_from_then_on(report, monkeypatch):
    settle, lengths = AlbumVision.settle, []
    game = Album({"clothing-tops": items(60, {0}), "clothing-hair": items(60, {1}, 60)})
    monkeypatch.setattr(AlbumVision, "settle", lambda self: replace(settle(self), looks=13 if len(lengths) == 5 else 1))
    swipe = game.swipe
    monkeypatch.setattr(game, "swipe", lambda x1, y1, x2, y2, **how: (lengths.append(y1 - y2), swipe(x1, y1, x2, y2, **how))[1])
    assert scan(game, game.tabs, speed=3) is True
    assert report()["lines"].count("检测到持续滚动，已自动降低速度。") == 1
    down = [length for length in lengths if length > 0]
    assert set(down[:3]) == {160} and set(down[3:]) == {240}


def test_a_list_that_was_read_whole_is_not_pulled_past_its_end(report, monkeypatch):
    monkeypatch.setattr(AlbumVision, "pull_past_end", lambda *_: pytest.fail("pulled past the end"))
    game = Album({"clothing-tops": items(25, {0, 24}), "fish": items(9, {0, 8}, 30)})
    assert scan(game, game.tabs) is True
    assert report()["results"]["clothing-tops"]["names"] == [word(0), word(24)]


@pytest.mark.parametrize("error", [GameWindowClosed("窗口已关闭"), ConnectionError("连接已断开")])
def test_a_lost_connection_still_ends_the_report(report, error):
    class Broken(Album):
        @property
        def stopped(self):
            if self.drags:
                raise error
            return False

        @stopped.setter
        def stopped(self, value):
            pass

    game = Broken({"fish": items(12, {0})})
    assert scan(game, ["fish"]) is False
    assert report()["status"] == "failed" and report()["lines"][-1] == str(error)


# ── the parameters and the report ───────────────────────────────────────
@pytest.mark.parametrize("params", [
    {}, {"session": "short", "tabs": ["fish"]}, {"session": SESSION}, {"session": SESSION, "tabs": "fish"},
    {"session": SESSION, "tabs": ["nothing"]},
])
def test_senseless_parameters_start_nothing(report, params):
    game = Album({"fish": items(4, {0})})
    assert album_scan_task(AlbumMacros(AlbumVision(RuntimeOps(game))), params) is False
    assert game.clicks == [] and game.names_read == 0 and game.logs


def test_parameters_are_brought_into_range():
    plan = AlbumPlan.parse({"session": SESSION, "tabs": ["land", "furniture-decor", "x"], "speed": 9,
                            "known_counts": {"land": {"owned": 3, "total": 9}, "fish": {"owned": 9, "total": 3},
                                             "star": {"owned": True, "total": 3}, "crop": 4}})
    assert plan.speed == 3 and plan.known == {"land": (3, 9)}
    assert [(section.key, [tab.key for tab in tabs]) for section, tabs in plan.sections()] == [
        ("creature", ["land"]), ("furniture", ["furniture-decor"])]
    assert AlbumPlan.parse({"session": SESSION, "tabs": list(ALL_TABS), "speed": "fast"}).speed == 1


def test_a_note_the_client_blocks_is_dropped_but_a_result_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)

    def refuse(*_):
        raise PermissionError("in use")

    monkeypatch.setattr(task_report, "write_json", refuse)
    report = AlbumReport(AlbumPlan(SESSION, frozenset({"fish"})), tmp_path / "report.json")
    report.note("进行中")
    with pytest.raises(PermissionError):
        report.finish("succeeded", "完成")


def test_a_grey_dish_with_a_neighbours_portrait_is_not_collected():
    """秘制 dishes show the neighbour's face over the lower right of the icon (realtest 2026-12-21:
    71 read, 69 in the title; the two more were grey, with a coloured face)."""
    dishes = items(12, {0, 4, 9})
    image = grouped_list(dishes, "dishes", 1280)
    before = album.grouped_items(image, "dishes")
    lines = [y for y in range(image.shape[0]) if (image[y, 80:111] == 35).all(axis=1).any()]
    starts = [y for i, y in enumerate(lines) if i == 0 or y - lines[i - 1] > 1]
    for start in starts:
        for y in range(start + 15 + 194, image.shape[0], 198):
            for x in (167, 351, 535, 719, 903, 1087):
                cv2.circle(image, (x + 57, y - 41), 18, (40, 120, 235), -1)
    found = album.grouped_items(image, "dishes")
    assert len(before) == len(found) == 3


# ── joining the pages ───────────────────────────────────────────────────
@pytest.mark.parametrize("tab", ["fish", "land", "star", "crop", "flower", "dishes"])
def test_pages_scrolled_by_any_amount_join_to_the_whole_list(tab):
    rng = np.random.default_rng(len(tab))
    for width, height in ((1280, 720), (1280, 800), (1707, 720)):
        whole = grouped_list(items(40, set(rng.choice(40, 15, replace=False).tolist())), tab, width)
        end, y = len(whole) - height, 0
        pages = [whole[:height]]
        while y < end:
            y = min(end, y + int(rng.integers(90, 190)))
            pages += [whole[y:y + height]] * (1 + int(rng.random() < 0.2))
        strip = AlbumStrip(pages[0])
        for page in pages[1:]:
            strip.add(page)
        joined = strip.image()
        assert np.array_equal(joined, whole)
        assert len(album.album_items(joined, tab)) == 15


def test_pages_that_do_not_overlap_are_refused():
    first, second = (np.random.default_rng(seed).integers(0, 255, (720, 1280, 3), dtype=np.uint8) for seed in (1, 2))
    strip = AlbumStrip(first)
    with pytest.raises(DetectionFailed, match="重叠"):
        strip.add(second)
    with pytest.raises(DetectionFailed, match="尺寸"):
        strip.add(second[:700])


# ── L2 and L1 details ───────────────────────────────────────────────────
def test_every_tab_and_section_name_is_told_apart():
    for section in ALBUM_SECTIONS:
        for index, name in enumerate(section.bar):
            title = AlbumTitle(f"{section.title}{name}1/2", 1, 2, True)
            if not section.buttons and len(section.bar) > 1:
                assert AlbumVision._current(section, title) == index
            assert [tab.title for tab in section.tabs if title.says((tab.title,))] == (
                [name] if name != section.lead else [])
    assert len(ALL_TABS) == len(set(ALL_TABS)) == 23


def test_text_places_are_given_in_the_picture_that_was_read():
    hit = OCRHit("服饰", (60, 30, 90, 24), 0.9)
    runtime = SimpleNamespace(ocr=lambda **_: [hit], stopped=False)
    ops = RuntimeOps(runtime)
    image = np.zeros((720, 1280, 3), np.uint8)
    assert ops.read(image, (100, 200, 300, 100))[0].box == (60, 30, 90, 24)
    assert ops.read(image, (100, 200, 300, 100), zoom=3.0)[0].box == (120, 210, 30, 8)


def test_a_section_is_clicked_where_its_label_is_read():
    observation = Observation(np.zeros((720, 1280, 3), np.uint8))
    section = SECTIONS["furniture"]
    for hits, place in (([SimpleNamespace(text="家 具", box=(200, 440, 60, 30))], (230, 455)), ([], section.label)):
        ops = SimpleNamespace(read=lambda *_, hits=hits, **__: hits)
        assert AlbumVision(ops)._label(observation, section) == place
