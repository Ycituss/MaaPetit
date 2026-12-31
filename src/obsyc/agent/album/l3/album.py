"""L3 macros for 万象收藏: reach a section, open its tabs, and read one tab's list from top to bottom."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from obsyc.agent.album.l2.album import (
    ALBUM_SECTIONS,
    AlbumItem,
    AlbumList,
    AlbumSection,
    AlbumStrip,
    AlbumTab,
    AlbumTitle,
    AlbumVision,
    album_items,
)
from obsyc.agent.album.pictures import album_picture
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Coverage, Covered, Walk
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.shared.kept_pictures import ItemPicture

__all__ = ["ALBUM_SECTIONS", "AlbumMacros", "AlbumReading", "AlbumSection", "AlbumTab", "AlbumTitle"]

END_PULLS = 3  # tries to show a last row that rests under the foot of the page
PAGE_STEP, READ_STEP = 4, 10  # pages, and names, between two progress notes


@dataclass
class AlbumReading:
    """One tab, read: the names of its collected items as the game shows them."""

    count: int  # collected, from the title
    total: int
    names: list[str] = field(default_factory=list)
    seen: int | None = None  # every item in the list, collected or not; None when the list hides them
    pictures: dict[str, ItemPicture] = field(default_factory=dict)  # of collected 家具 and 服饰, by name

    @property
    def overcounted(self) -> bool:
        """More items read as collected than the title says: some of them are not, and nothing
        tells which."""
        return self.seen is not None and len(self.names) > self.count

    @property
    def mismatch(self) -> str | None:
        """How it differs from what the title says. None when it is as many: then nothing is missing."""
        if self.seen is not None and self.seen != self.total:
            return f"列表里数到 {self.seen} 件，标题写着 {self.total} 件"
        if len(self.names) != self.count:
            return f"认出 {len(self.names)} 件已收集，标题写着 {self.count} 件"
        return None


@dataclass(frozen=True)
class _Page:
    section: AlbumSection
    tab: AlbumTab | None
    observation: Observation
    title: AlbumTitle


class AlbumMacros:
    """L3 for 万象收藏. Holds only an L2 vision, and the page it last saw."""

    def __init__(self, album: AlbumVision):
        self._album, self.task = album, album.task
        self._page: _Page | None = None
        self._slower = 0  # how far the pace was lowered because the list would not stand still

    def open_section(self, section: AlbumSection, note: Callable[[str], None]) -> None:
        """From the home page, or a page of the album, into ``section``."""
        album = self._album
        try:
            home, observation = album.find_home()
            if not home:
                if not album.is_subpage(observation):
                    raise MacroFailed("请在游戏中打开万象收藏首页，保持默认分组。")
                note("当前位于图鉴子页，正在返回万象收藏首页…")
                observation = album.leave_page(observation)
            self._page = _Page(section, None, *album.open_section(section, observation))
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error

    def leave_section(self) -> None:
        if self._page is None:
            return
        try:
            self._album.leave_page(self._page.observation)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        self._page = None

    def open_tab(self, tab: AlbumTab) -> AlbumTitle:
        """Open a tab of the open section and return its title."""
        page = self._open_page()
        try:
            observation, title = self._album.open_tab(page.section, tab, page.observation, page.title)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        self._page = _Page(page.section, tab, observation, title)
        return title

    def read_title_again(self) -> AlbumTitle:
        """The open tab's title from a fresh picture, before something is decided from its count."""
        page = self._open_page()
        assert page.tab is not None
        self.task.wait(0.25)  # what was over the count may be gone by then
        try:
            observation, title = self._album.find_title((page.tab.title,))
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        self._page = _Page(page.section, page.tab, observation, title)
        return title

    def read_tab(self, speed: int, note: Callable[[str], None]) -> Covered[AlbumReading]:
        """Read the open tab: go through its list, then read every name of what is collected. It is whole when that is as
        many as the title says."""
        page = self._open_page()
        assert page.tab is not None
        section, tab, title = page.section, page.tab, page.title
        try:
            items, coverage = self._go_through(page, tab, speed, note)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        reading = AlbumReading(title.collected, title.total, seen=None if section.grouped else len(items))
        wanted = [item for item in items if item.collected]
        for index, item in enumerate(wanted, start=1):
            self._album.check()
            name = self._album.read_name(tab.key, item, page.observation.scales)
            reading.names.append(name)
            if name and item.icon is not None:
                reading.pictures[name] = album_picture(item.icon)
            if index % READ_STEP == 0:
                note(f"{tab.title} · 正在识别 {index}/{len(wanted)}")
        self._album.check()
        return coverage.of(reading, unread=reading.mismatch)

    def _go_through(self, page: _Page, tab: AlbumTab, speed: int, note: Callable[[str], None]) -> tuple[list[AlbumItem], Coverage]:
        """What the open tab's list shows, read off all its pages from the top to the end, and what the walk has proven
        about these."""
        album, section, title = self._album, page.section, page.title
        listed = AlbumList(album, section, tab, page.observation, max(0, speed - self._slower))

        def missing() -> int:
            """How many more the title says there are. In a grouped list only what is collected can be told."""
            return (title.collected if section.grouped else title.total) - len(album_items(strip.image(), tab.key))

        walk = Walk(listed, page.observation, opened=True, enough=lambda: missing() <= listed.hidden)
        for _ in self._pages(walk, tab, note, upward=True):
            pass
        strip, count = AlbumStrip(walk.page), 1
        for picture in self._pages(walk, tab, note, upward=False):
            strip.add(picture)
            count += 1
            if listed.restless and listed.speed > 0:
                listed.speed, self._slower = listed.speed - 1, self._slower + 1
                note("检测到持续滚动，已自动降低速度。")
        note(f"{tab.title} · 已截取 {count} 屏，正在识别")
        for _ in range(END_PULLS):
            if not listed.hidden or missing() <= 0:
                break
            walk.seen = album.pull_past_end(section, walk.seen, strip)
        self._page = _Page(section, tab, walk.seen, title)
        return album_items(strip.image(), tab.key), walk.coverage

    @staticmethod
    def _pages(walk: Walk[Frame], tab: AlbumTab, note: Callable[[str], None], *, upward: bool) -> Iterator[Frame]:
        """Every further page that way, with a note now and then."""
        way = "回到顶部" if upward else "下滑"
        note(f"{tab.title} · {way} 1")
        for number, _ in enumerate(walk.to_end(upward=upward, name=f"「{tab.title}」"), start=2):
            if number % PAGE_STEP == 1:
                note(f"{tab.title} · {way} {number}")
            yield walk.page

    def _open_page(self) -> _Page:
        if self._page is None:
            raise MacroFailed("还没有打开万象收藏的分类。")
        return self._page
