"""Build what the scan of the neighbors' gift preferences knows.

- ``resource/data/neighbor_gifts.json``: for every neighbor, what they love, like and dislike, as the
  profile page in the game lists it: things it shows by their picture (id -> name) and tags it shows by
  their name. Taken from ``neighbors.json`` of the handbook, whose tags have to be spelled as in the game.
- With ``--icons``, ``resource/data/neighbor_gift_icons.npz``: a small picture of each of these things.
  They come from the atlases of the repository and from the icon pack (``build_living_atlas.py``),
  which has to be installed in ``cache/resource-packs`` or named with ``--pack``. Needed after a game
  update that changes which things are listed.

Usage: uv run python scripts/build_neighbor_gifts.py [--check] [--icons [--pack FILE]]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.neighbors.gifts import GIFT_ATLAS, GIFT_LIST, REACTIONS
from obsyc.agent.shared.item_lists import backpack_goods, living_items, living_pack
from obsyc.agent.shared.item_pictures import ICON_SIZE

ROOT = Path(__file__).resolve().parents[1]
HANDBOOK = ROOT / "client/src/data/handbook/neighbors.json"


def gift_list() -> str:
    """The text of ``GIFT_LIST``, one neighbor per line."""
    rows = []
    for neighbor in json.loads(HANDBOOK.read_text(encoding="utf-8")):
        row = {"id": neighbor["id"], "name": neighbor["names"]["zh-CN"]}
        for kind in REACTIONS:
            gifts = neighbor["gifts"][kind]
            row[kind] = {"items": {str(gift["itemId"]): gift["name"] for gift in gifts if gift["kind"] == "item"},
                         "tags": [gift["name"] for gift in gifts if gift["kind"] == "tag"]}
        rows.append(json.dumps(row, ensure_ascii=False))
    return "[\n " + ",\n ".join(rows) + "\n]\n"


def build_icons(pack: Path) -> None:
    names = sorted({name for neighbor in json.loads(gift_list()) for kind in REACTIONS for name in neighbor[kind]["items"].values()})
    pictures = {name: icon for items in (*backpack_goods(pack=pack).values(), *living_items(pack=pack).values())
                for name, icon in zip(items.names, items.icons()) if name in names and icon is not None}
    if absent := [name for name in names if name not in pictures]:
        raise SystemExit(f"No picture of {absent}. {GIFT_ATLAS.name} was not replaced.")
    icons = np.array([cv2.resize(pictures[name], (ICON_SIZE, ICON_SIZE), interpolation=cv2.INTER_AREA) for name in names])
    icons[icons[:, :, :, 3] == 0] = 0
    np.savez_compressed(GIFT_ATLAS, names=np.array(names, np.str_), icons=icons)
    print(f"{GIFT_ATLAS.name}: {len(names)} pictures, {GIFT_ATLAS.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Only say whether the list is that of the handbook")
    parser.add_argument("--icons", action="store_true", help="Also build the pictures")
    parser.add_argument("--pack", type=Path, default=living_pack(), help="The icon pack to take pictures from")
    args = parser.parse_args()
    if args.check:
        current = GIFT_LIST.is_file() and GIFT_LIST.read_text(encoding="utf-8") == gift_list()
        raise SystemExit(None if current else f"{GIFT_LIST.name} is out of date: run this script again.")
    GIFT_LIST.write_text(gift_list(), encoding="utf-8", newline="\n")
    print(f"{GIFT_LIST.name}: {len(json.loads(gift_list()))} neighbors")
    if args.icons:
        build_icons(args.pack)
