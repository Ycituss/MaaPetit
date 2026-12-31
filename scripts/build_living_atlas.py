"""Build what the backpack scan knows about the furniture and clothing of the game, and the icon pack.

- ``resource/data/living_items.json``, part of the program: the game's id, name and quality of each, in the
  order the backpack shows them. Written on every run, from the handbook (``furniture.json`` and
  ``clothing.json`` in ``client/src/data/handbook``), so run ``sync_living_catalog.py`` first after a
  game update.
- ``resource/data/living_alike.json``, part of the program: the items of one quality whose icons are
  nearly the same, and how alike they are in percent; and the other goods that no scan can tell apart
  by their pictures, each with the first one that looks like it. It needs all icons, so it is written
  together with the pack. Run ``build_bag_items.py`` after it.
- With ``--pack``, the optional icon pack: a small picture of every item, about 4 MB, and of the other
  goods of the backpack that the program has no picture of. It is part
  of neither the repository nor the program. The repository only says where it is, how large, and
  its SHA-256 (``build/resource-packs/living-icons.json``), and the client downloads it into
  ``cache/resource-packs`` when the user asks for it. The new pack is written to
  ``.build/resource-packs`` under a name of its own: upload it to the release the others are in, and
  leave those there for older clients. The pictures are the icons of the BWIKI listed in
  ``client/src/data/aggregatorWikiIcons.json``, and for goods in ``bagWikiIcons.json`` beside it: the
  icon of each thing in ``bag_items.json`` that is not among the ingredients and dishes, added by hand.
  The seedlings of all flowers have one icon there, listed once, under the first of their names.
  Icons already in ``cache/aggregator/icons``
  (``download_aggregator_icons.py``) or in a folder given with ``--icons`` are not fetched again; what
  is fetched is kept in ``.build/living-icons``.

The pack holds, item by item: ``section`` (0 furniture, 1 clothing, 2 goods), ``names``, and the pictures as
WebP, one after the other in ``pictures``, each ending where ``ends`` says. An item without an icon
has an empty picture.

Usage: uv run python scripts/build_living_atlas.py [--check] [--pack [--icons DIR] [--offline]]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any
from urllib.request import Request, urlopen

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_icons import DISH_ATLAS, INGREDIENT_ATLAS, icon_atlas
from obsyc.agent.shared.item_lists import ICON_NAMES, PACK_SECTIONS
from obsyc.agent.shared.item_pictures import CELL, COMPARED, DISC_COLOURS, icon_picture
from obsyc.agent.shared.seen_cells import look_difference

type Icon = NDArray[np.integer[Any] | np.floating[Any]]

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client/src/data"
TARGET = ROOT / "resource/data/living_items.json"
ALIKE = ROOT / "resource/data/living_alike.json"
MANIFEST = ROOT / "build/resource-packs/living-icons.json"
PACKS = ROOT / ".build/resource-packs"
FETCHED = ROOT / ".build/living-icons"
WIKI = "https://patchwiki.biligame.com/images/xbgd/"
ICON_PATH = re.compile(r"^[0-9a-f]/[0-9a-f]{2}/[A-Za-z0-9_-]+\.png$")
SECTIONS = ("furniture", "clothing")
# The backpack lists walls and floors after all other furniture.
LISTED_LAST = {"wall", "flooring"}
SIZE = 53  # as large as the item is on a 64x64 backpack cell
WEBP_QUALITY = 90
WORKERS = 4
MIN_ALIKE = 0.70
# Two goods whose icons are less different than this look the same in the backpack, where the cells of
# one item differ by up to 20 (``seen_cells``). Those worth measuring are at least ``MAY_BE_SAME`` alike.
LOOK_THE_SAME, MAY_BE_SAME = 21.0, 0.95
MAX_BYTES = 2 * 1024 * 1024


def load(name: str):
    return json.loads((CLIENT / name).read_text(encoding="utf-8"))


def listed(section: str) -> list[dict[str, Any]]:
    """The items of one section in the order of the backpack: best quality first, then by id."""
    items = load(f"handbook/{section}.json")["items"]
    return sorted(items, key=lambda item: (item["kind"] in LISTED_LAST, -item["quality"], item["id"]))


def item_list() -> str:
    """The text of ``TARGET``: one item per line."""
    sections = (f' "{section}": [\n' + ",\n".join(
        "  " + json.dumps([item["id"], item["name"], item["quality"]], ensure_ascii=False) for item in listed(section)) + "\n ]"
        for section in SECTIONS)
    return "{\n" + ",\n".join(sections) + "\n}\n"


def picture(path: Path) -> Icon | None:
    icon = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    return icon if icon is not None and icon.ndim == 3 and icon.shape[2] == 4 else None


def fetch(name: str, path: str, offline: bool) -> Icon | None:
    """An icon of the BWIKI, kept in ``FETCHED``; None when it is not there yet (``offline``) or the wiki does not answer."""
    target = FETCHED / path.rsplit("/", 1)[1]
    if (kept := picture(target)) is not None:
        return kept
    if offline:
        return None
    for _ in range(3):
        try:
            with urlopen(Request(WIKI + path, headers={"User-Agent": "Obsyc-IconCache/1.0"}), timeout=25) as response:
                data = response.read(MAX_BYTES + 1)
        except OSError:
            continue
        if len(data) <= MAX_BYTES:
            FETCHED.mkdir(parents=True, exist_ok=True)
            # Kept only once it is whole and a picture: a file cut short would be taken for the icon.
            part = target.with_suffix(".part")
            part.write_bytes(data)
            if (icon := picture(part)) is None:
                part.unlink()
                break
            part.replace(target)
            return icon
    print(f"  {name}: no answer")
    return None


def encode(icon: Icon) -> bytes:
    small = cv2.resize(icon, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    small[small[:, :, 3] == 0] = 0
    done, data = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, WEBP_QUALITY])
    if not done:
        raise RuntimeError("This OpenCV cannot write WebP.")
    return data.tobytes()


def alike_pairs(items: list[dict[str, Any]], icons: list[Icon | None]) -> list[tuple[str, str, int]]:
    """The items of one quality that look alike on a backpack cell, compared as the scan does it but
    at half the size: per channel around its mean, at the best of nine small shifts."""
    half = CELL // 2
    within = cv2.resize(COMPARED.astype(np.float32), (half, half), interpolation=cv2.INTER_AREA) > 0.99

    def unit(laid: Frame) -> Frame:
        shown = cv2.resize(laid, (half, half), interpolation=cv2.INTER_AREA)[within]
        flat = (shown - shown.mean(axis=0)).ravel()
        return flat / (np.linalg.norm(flat) + 1e-6)

    pairs: list[tuple[str, str, int]] = []
    for quality in sorted({item["quality"] for item in items}):
        shown = [(item["name"], laid.on(DISC_COLOURS[quality - 1]).astype(np.float32)) for item, icon in zip(items, icons)
                 if item["quality"] == quality and icon is not None and (laid := icon_picture(icon)) is not None]
        still = np.array([unit(laid) for _, laid in shown])
        best = np.full((len(shown), len(shown)), -1.0)
        for move in ((dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2)):
            best = np.maximum(best, still @ np.array([unit(np.roll(laid, move, axis=(0, 1))) for _, laid in shown]).T)
        best = np.maximum(best, best.T)
        pairs += [(shown[one][0], shown[other][0], round(float(best[one, other]) * 100))
                  for one, other in zip(*np.nonzero(np.triu(best, 1) >= MIN_ALIKE))]
    return pairs


def alike_list(items: list[tuple[int, str, dict[str, Any]]], icons: list[Icon | None]) -> str:
    """The text of ``ALIKE``: one pair per line."""
    sections = []
    for number, section in enumerate(SECTIONS):
        own = [(item, icon) for (at, _, item), icon in zip(items, icons) if at == number]
        pairs = alike_pairs([item for item, _ in own], [icon for _, icon in own])
        print(f"{section}: {len(pairs)} pairs look alike")
        sections.append(f' "{section}": [\n' + ",\n".join(
            "  " + json.dumps(pair, ensure_ascii=False) for pair in pairs) + "\n ]")
    named = {name: icon for (at, name, _), icon in zip(items, icons) if at == len(SECTIONS) and icon is not None}
    pairs = same_goods({**named, **icon_atlas(INGREDIENT_ATLAS).by_name, **icon_atlas(DISH_ATLAS).by_name})
    print(f"goods: {len(pairs)} look like another one")
    sections.append(' "goods": [\n' + ",\n".join("  " + json.dumps(pair, ensure_ascii=False) for pair in pairs) + "\n ]")
    return "{\n" + ",\n".join(sections) + "\n}\n"


def same_goods(icons: dict[str, Icon]) -> list[tuple[str, str, int]]:
    """The goods that look like one before them, with that one. Their quality is not known for all, so
    it is left out of account."""
    names: list[str] = []
    laid: list[Frame] = []
    small: list[Frame] = []
    for name, icon in icons.items():
        if (cut := icon_picture(icon)) is not None:
            names.append(name)
            laid.append(cut.on(DISC_COLOURS[0]))
            little = cv2.resize(laid[-1], (16, 16), interpolation=cv2.INTER_AREA)
            flat = (little - little.mean(axis=(0, 1))).ravel()
            small.append(flat / (np.linalg.norm(flat) + 1e-6))
    alike = np.array(small) @ np.array(small).T
    firsts: list[int] = []  # one of each look
    pairs: list[tuple[str, str, int]] = []
    for place, name in enumerate(names):
        same = next((first for first in firsts if alike[place, first] >= MAY_BE_SAME
                     and look_difference(laid[place], laid[first]) < LOOK_THE_SAME), None)
        if same is None:
            firsts.append(place)
        else:
            pairs.append((names[same], name, 100))
    return pairs


def build_pack(folders: list[Path], offline: bool) -> None:
    paths = load("aggregatorWikiIcons.json")
    goods = load("bagWikiIcons.json")
    items = [(number, item["name"], item) for number, section in enumerate(SECTIONS) for item in listed(section)]
    items += [(PACK_SECTIONS.index("goods"), name, {}) for name in goods]

    def icon_of(item: tuple[int, str, dict[str, Any]]) -> Icon | None:
        section, listed_name, _ = item
        name = ICON_NAMES.get(listed_name, listed_name)
        path = paths.get(name, "") if section < len(SECTIONS) else goods[listed_name]
        if not ICON_PATH.fullmatch(path):
            return None
        for folder in folders:
            if (found := picture(folder / f"{name}.png")) is not None:
                return found
        return fetch(name, path, offline)

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        icons = list(pool.map(icon_of, items))
    without = [name for (_, name, _), icon in zip(items, icons) if icon is None]
    absent = [name for name in without if name in goods or ICON_NAMES.get(name, name) in paths]
    print(f"Pictures: {len(items) - len(without)}/{len(items)}; not on the wiki: {[n for n in without if n not in absent]}")
    if absent:
        raise SystemExit(f"{len(absent)} icons are missing, e.g. {absent[:5]}. The existing files were not replaced.")
    ALIKE.write_text(alike_list(items, icons), encoding="utf-8", newline="\n")
    blobs = [b"" if icon is None else encode(icon) for icon in icons]
    packed = BytesIO()
    np.savez(
        packed,
        section=np.array([number for number, *_ in items], np.uint8),
        names=np.array([name for _, name, _ in items], np.str_),
        ends=np.cumsum([len(blob) for blob in blobs], dtype=np.int64),
        pictures=np.frombuffer(b"".join(blobs), np.uint8),
    )
    content = packed.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    pack = PACKS / f"living-icons-{digest[:8]}.npz"
    pack.parent.mkdir(parents=True, exist_ok=True)
    pack.write_bytes(content)
    release = json.loads(MANIFEST.read_text(encoding="utf-8"))["url"].rpartition("/")[0]
    description = {"url": f"{release}/{pack.name}", "bytes": len(content), "sha256": digest}
    MANIFEST.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{pack}: {len(content) / 1024:.0f} KB. Upload it as {description['url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Only say whether the list is that of the handbook")
    parser.add_argument("--pack", action="store_true", help="Also build the icon pack and the list of look-alikes")
    parser.add_argument("--icons", action="append", type=Path, default=[], help="A folder that already has <name>.png")
    parser.add_argument("--offline", action="store_true", help="Fetch nothing; every icon has to be here already")
    args = parser.parse_args()
    if args.check:
        current = TARGET.is_file() and TARGET.read_text(encoding="utf-8") == item_list()
        raise SystemExit(None if current else f"{TARGET.name} is out of date: run this script again.")
    TARGET.write_text(item_list(), encoding="utf-8", newline="\n")
    print(f"{TARGET}: {', '.join(f'{len(listed(section))} {section}' for section in SECTIONS)}")
    if args.pack:
        build_pack([*args.icons, ROOT / "cache/aggregator/icons"], args.offline)
