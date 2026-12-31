"""The items of the game: their names, numbers and qualities, and where the icon of each is.

The lists come with the program. They are read once per agent process and nothing in them changes, like the icons that come
with it (``item_icons``). The wiring entries call these and pass the result to the components they build; no component opens
a file of its own.

- ``living_items()``: ``living_items.json``, all furniture and clothing, with their icons from the
  optional icon pack or from what the client downloaded (``item_matching.ItemMatcher``).
- ``backpack_goods()``: ``bag_items.json``, everything else the backpack holds, tab by tab, with the
  pictures of the ingredient and dish atlases, and the rest from the icon pack or what the client downloaded.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache, lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from zipfile import BadZipFile

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.runtime_paths import cache_path
from obsyc.agent.shared.item_icons import DISH_ATLAS, INGREDIENT_ATLAS, icon_atlas, read_only
from obsyc.agent.shared.materials import STOVE, load_places
from obsyc.paths import app_root

LIVING_LIST = app_root() / "resource" / "data" / "living_items.json"
BAG_LIST = app_root() / "resource" / "data" / "bag_items.json"
# The version of an outfit for neighbors has the name and the picture of the player's own, but is an item apart:
# its id is this much higher.
NEIGHBOR_VERSION = 1_100_000
LIVING_ALIKE = app_root() / "resource" / "data" / "living_alike.json"
# The BWIKI has these icons under another name than the handbook has the item.
ICON_NAMES = {"三角眉": "三角簇眉"}
COMPLETE = 0.98  # of the icons: a few items have none anywhere
LIVING_SECTIONS = ("furniture", "clothing")
PACK_SECTIONS = (*LIVING_SECTIONS, "goods")  # as numbered in the pack
GOODS_TABS = tuple(place for place in load_places() if place not in (STOVE, *LIVING_SECTIONS))
# The tab that shows the goods of a group of ids (their thousands). Goods of any other group may be
# in each of these tabs but 生物, which holds only its own.
TAB_OF_GROUP = {
    **dict.fromkeys((25, 111, 112, 1110, 1111, 2010, 2040, 2110, 2140, 11140, 11145, 11150), "consumables"),
    **dict.fromkeys((50, 51, 52, 53, 56, 122, 2000), "planting"),
    **dict.fromkeys((41, 43, 44, 48), "creatures"),
    **dict.fromkeys((90, 201), "others"),
}


def living_pack() -> Path:
    """The optional icon pack, once the user has installed it."""
    return cache_path("resource-packs", "living-icons.npz")


def client_icons() -> Path:
    """The single icons the client downloaded."""
    return cache_path("aggregator", "icons")


@dataclass(frozen=True, eq=False)
class ListedItems:
    """All furniture, or all clothing, of the game in the backpack's default order: best quality
    first, then by the game's id, walls and floors last. Or its other goods, in no such order
    (``ordered``). Nothing in it changes."""

    names: tuple[str, ...]  # as the handbook has them
    quality: Frame  # 1 to 5, one per name; 0 for goods whose quality is not known here
    # Where the icon of each is: the picture itself from an atlas or the pack, a file the client
    # downloaded, or nowhere on this computer.
    pictures: tuple[Frame | bytes | Path | None, ...]
    complete: bool = True  # whether (nearly) all icons are here, from the pack or one by one
    # Items of one quality whose icons are nearly the same: place -> the others' places, and how
    # alike the icons are (as ``item_matching.likeness`` measures it).
    alike: Mapping[int, tuple[tuple[int, float], ...]] = field(default_factory=dict)
    ordered: bool = True  # whether the backpack lists them this way by default
    shared: frozenset[str] = frozenset()  # names of items whose picture another one can have, too
    ids: tuple[int, ...] = ()  # the game's, one per entry of ``names``

    def number(self, name: str, quality: int) -> int | None:
        """The game's id of the item ``name`` on a disc of ``quality``. None when it is not listed.
        Two goods of one name are told apart by their quality (竹子 is a wood and a plant)."""
        for number, listed, known in zip(self.ids, self.names, self.quality.tolist()):
            if listed == name and (self.ordered or known in (0, quality)):
                return number
        return None

    def icons(self) -> Iterator[Frame | None]:
        """The RGBA icon of every item, unpacked while the caller goes through them."""
        for picture in self.pictures:
            yield decode_icon(picture)


def decode_icon(picture: Frame | bytes | Path | None) -> Frame | None:
    """An RGBA icon; None when there is none, or none that can be read."""
    if picture is not None and not isinstance(picture, (bytes, Path)):
        return picture
    try:
        data = picture.read_bytes() if isinstance(picture, Path) else picture
    except OSError:
        return None
    icon = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    return icon if icon is not None and icon.ndim == 3 and icon.shape[2] == 4 else None


@cache
def _living_list(path: Path) -> Mapping[str, tuple[tuple[int, ...], tuple[str, ...], Frame]]:
    listed = json.loads(path.read_bytes())
    return MappingProxyType({key: (tuple(number for number, _, _ in listed[key]),
                                   tuple(name for _, name, _ in listed[key]),
                                   read_only(np.array([quality for _, _, quality in listed[key]], np.uint8)))
                             for key in LIVING_SECTIONS})


@cache
def _living_alike(path: Path, listed: Path) -> Mapping[str, Mapping[int, tuple[tuple[int, float], ...]]]:
    pairs, sections = json.loads(path.read_bytes()), _living_list(listed)
    result = {}
    for key in LIVING_SECTIONS:
        places = {name: place for place, name in enumerate(sections[key][1])}
        alike: dict[int, list[tuple[int, float]]] = {}
        for one, other, percent in pairs[key]:
            if one in places and other in places:
                alike.setdefault(places[one], []).append((places[other], percent / 100))
                alike.setdefault(places[other], []).append((places[one], percent / 100))
        result[key] = MappingProxyType({place: tuple(others) for place, others in alike.items()})
    return MappingProxyType(result)


@lru_cache(maxsize=2)  # a pack installed anew takes the place of the one before
def _living_pack(path: Path, _changed: int) -> Mapping[tuple[str, str], bytes]:
    with np.load(path, allow_pickle=False) as data:
        sections, names = data["section"].tolist(), data["names"].tolist()
        ends, pictures = data["ends"].tolist(), data["pictures"].tobytes()
    if not len(sections) == len(names) == len(ends) or [0, *ends] != sorted([0, *ends]) or ends[-1:] != [len(pictures)]:
        raise ValueError(f"{path.name} is not an icon pack")
    return MappingProxyType({(PACK_SECTIONS[section], name): pictures[start:end]
                             for section, name, start, end in zip(sections, names, [0, *ends], ends)})


def _installed(pack: Path) -> Mapping[tuple[str, str], bytes]:
    """The icons of the pack by section and name, read again when the file changed. None of them when
    it is not installed, or not usable."""
    try:
        return _living_pack(pack.resolve(), pack.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, IndexError, BadZipFile):
        return MappingProxyType({})


def _single_icons(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if folder.is_dir():
        found.update((path.stem, path) for path in folder.glob("*.png"))
    return found


@cache
def listed_items(path: Path) -> tuple[tuple[int, str, int, int], ...]:
    return tuple((int(number), str(name), int(quality), int(shared))
                 for number, name, quality, shared in json.loads(path.read_bytes()))


def goods_icons(pack: Path | None = None, icons: Path | None = None) -> dict[str, bytes | Path]:
    """The installed goods section, with the client's single-icon fallback."""
    goods: dict[str, bytes | Path] = {**_single_icons(icons or client_icons())}
    goods.update((name, image) for (section, name), image in _installed(pack or living_pack()).items()
                 if section == "goods" and image)
    return goods


def backpack_goods(listed: Path = BAG_LIST, icons: Path | None = None,
              pack: Path | None = None) -> Mapping[str, ListedItems]:
    """What the backpack holds besides furniture and clothing, for each of ``GOODS_TABS``. All of them
    list all goods, as a card may name any, but have pictures only of what the tab can show. The
    atlases have the ingredients and dishes; the rest is in ``pack`` (``living_pack``) when the user
    has installed it, or among what the client downloaded into ``icons`` (``client_icons``)."""
    rows = listed_items(Path(listed).resolve())
    drawn = {**goods_icons(pack, icons), **icon_atlas(DISH_ATLAS).by_name, **icon_atlas(INGREDIENT_ATLAS).by_name}
    names = tuple(name for _, name, _, _ in rows)
    first = {name: number for number, name, _, _ in reversed(rows)}  # of two with one name, the picture is this one's
    quality = read_only(np.array([quality for _, _, quality, _ in rows], np.uint8))
    ids, shared = tuple(number for number, *_ in rows), frozenset(name for _, name, _, shared in rows if shared)

    def shows(tab: str, number: int) -> bool:
        own = TAB_OF_GROUP.get(number // 1000)
        return own == tab or own is None and tab != "creatures"

    found = {}
    for tab in GOODS_TABS:
        pictures = tuple(drawn.get(name) if shows(tab, number) and first[name] == number else None
                         for number, name in zip(ids, names))
        missing = [name for number, name, picture in zip(ids, names, pictures)
                   if picture is None and name not in shared and shows(tab, number)]
        complete = len(missing) <= (1 - COMPLETE) * sum(shows(tab, number) for number in ids)
        found[tab] = ListedItems(names, quality, pictures, complete=complete, ordered=False, shared=shared, ids=ids)
    return MappingProxyType(found)


def living_items(listed: Path = LIVING_LIST, pack: Path | None = None, icons: Path | None = None,
                 alike: Path = LIVING_ALIKE) -> Mapping[str, ListedItems]:
    """``furniture`` and ``clothing``. The list comes with the program, the icons do not: they are in
    ``pack`` (``living_pack``) when the user has installed it (read again when the file changed), and
    what it lacks may be among the single icons the client downloaded into ``icons``
    (``client_icons``) for its own pages."""
    pack, icons = pack or living_pack(), icons or client_icons()
    packed = _installed(pack)
    listed = Path(listed).resolve()
    look_alikes = _living_alike(Path(alike).resolve(), listed)
    single = _single_icons(icons)
    found = {}
    for key, (ids, names, quality) in _living_list(listed).items():
        pictures = tuple(packed.get((key, name)) or single.get(ICON_NAMES.get(name, name)) for name in names)
        complete = sum(picture is not None for picture in pictures) >= COMPLETE * len(names)
        found[key] = ListedItems(names, quality, pictures, complete, look_alikes[key], ids=ids)
    return MappingProxyType(found)
