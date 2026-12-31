"""The tabs of the backpack: what the game calls each, where its icon is, how things show there, and which of them is open.

Their names here are those of the record, which the host and the pages have as well: ``resource/data/item_places.json`` lists them,
with what each shows all of (``materials.load_places``).

The panel is known by the name of its open tab, a line of its own at the top. The button at its foot (默认顺序) says nothing: the
album has the same at the same place. Two other pages have the whole panel, and a click on a cell does something else there.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from obsyc.agent.game_view import hud_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.screen_text import Read, folded


@dataclass(frozen=True)
class BackpackTab:
    key: str      # its name in the report
    title: str    # its name in the game's title
    y: int        # its icon on a 720 px high picture
    stacks: bool  # an item takes one cell and a number, not a cell for every piece
    stars: bool = False  # its items have stars
    versions: bool = False  # it can hold the version of an item that neighbors wear


BACKPACK_TABS = (  # from the top
    BackpackTab("consumables", "消耗品", 215, True),
    BackpackTab("planting", "种植及材料", 273, True),
    BackpackTab("creatures", "生物", 331, True, stars=True),
    BackpackTab("clothing", "服装", 389, False, versions=True),
    BackpackTab("furniture", "家具", 447, True),
    BackpackTab("others", "其他", 505, True),
)

TITLE_ROI = (840, 0, 270, 82)  # the name of the open tab, and beside it what the player has of a currency
# The other pages with the panel, by what their own title at the top left begins with. There a click on a cell puts it on the list of
# what to sell, or chooses it as the gift.
PAGE_ROI = (20, 0, 220, 65)
OTHER_PAGES = {"格连商店": "格连商店的出售页", "赠礼": "友邻的赠礼页"}


def panel_tab(picture: Frame | None, scales: tuple[float, float], read: Read) -> BackpackTab | None:
    """The tab that the panel shows, on whichever page it is; None when it is not there."""
    if picture is None:
        return None
    lines = read(picture, hud_roi(TITLE_ROI, scales[0]), min_score=0.0)
    said = [re.sub(r"[^\u4e00-\u9fff]", "", folded(line.text)) for line in lines]
    return next((tab for tab in BACKPACK_TABS if tab.title in said), None)


def other_page(picture: Frame, scales: tuple[float, float], read: Read) -> str | None:
    """What to call the page that has the panel, unless it is the backpack."""
    lines = [folded(line.text) for line in read(picture, hud_roi(PAGE_ROI, scales[0]), min_score=0.0)]
    # The arrow back stands before the title and is read as a letter now and then
    return next((name for title, name in OTHER_PAGES.items() if any(title in line[:len(title) + 1] for line in lines)), None)


def backpack_tab(picture: Frame | None, scales: tuple[float, float], read: Read) -> BackpackTab | None:
    """The tab of the open backpack; None when it is not open, or another page shows its panel."""
    tab = panel_tab(picture, scales, read)
    return None if picture is None or tab is None or other_page(picture, scales, read) else tab
