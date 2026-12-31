"""Pictures of items that one task keeps on this computer for another: the album scan's of 家具 and 服饰, and the
backpack cells whose names were read on their cards.

It knows where the pictures are and whose, so no task has to ask the other. They stay in ``cache`` and are never sent
anywhere. How an item is cut out of a cell or an icon is in ``item_pictures``, out of the album in ``album.pictures``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import Frame
from obsyc.agent.runtime_paths import cache_path

FORMAT = 1  # of the kept files; files of another format are not used


@dataclass(frozen=True, eq=False)
class ItemPicture:
    """One item on a cell, without its background."""

    paint: Frame  # (64, 64, 3) float32, already weighted by ``cover``
    cover: Frame  # (64, 64) float32, 0 background to 1 item
    clear: NDArray[np.bool_]  # (64, 64), False where the picture cannot tell item from background
    quality: int | None = None  # None when the picture does not show it

    def on(self, colour: Frame) -> Frame:
        """The item on a disc of ``colour``."""
        return self.paint + colour * (1 - self.cover)[:, :, None]


def album_file(tab: str) -> Path:
    """The pictures the album scan keeps of the collected items of a 家具 or 服饰 tab."""
    return cache_path("album-pictures", f"{tab}.npz")


def album_pictures(section: str) -> dict[str, ItemPicture]:
    """All that the album scan kept of a section, whose tabs begin with its name; nothing for one it keeps none of."""
    return {name: picture for path in sorted(album_file(section).parent.glob(f"{section}-*.npz")) for name, picture in load_pictures(path)}


def cards_file(tab: str) -> Path:
    """The pictures the backpack scan keeps of the cells of a tab whose names were read on their cards."""
    return cache_path("bag-pictures", f"{tab}.npz")


UNUSABLE = (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile)


def save_pictures(path: Path, pictures: Iterable[tuple[str, ItemPicture]], collected: int) -> None:
    """Replace the file of one album tab, which says it has ``collected`` items, or of the opened
    cells of one backpack tab. A name can come more than once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = list(pictures)
    values = [picture for _, picture in pairs]
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez_compressed(
                file, format=np.array(FORMAT), collected=np.array(collected),
                names=np.array([name for name, _ in pairs], dtype=np.str_),
                quality=np.array([value.quality or 0 for value in values], np.uint8),
                paint=np.array([np.clip(value.paint, 0, 255) for value in values]).astype(np.uint8),
                cover=np.array([np.clip(value.cover * 255, 0, 255) for value in values]).astype(np.uint8),
                clear=np.array([value.clear for value in values], bool),
            )
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def pictures_for(path: Path) -> int | None:
    """How many items the album tab had when its pictures were kept; None without a usable file."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return int(data["collected"]) if int(data["format"]) == FORMAT else None
    except UNUSABLE:
        return None


def load_pictures(path: Path) -> list[tuple[str, ItemPicture]]:
    """What ``save_pictures`` kept; empty when there is no such file or it cannot be used."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != FORMAT:
                return []
            names, quality = data["names"], data["quality"]
            paint, cover, clear = data["paint"], data["cover"], data["clear"]
            return [(str(name), ItemPicture(paint[i].astype(np.float32), cover[i].astype(np.float32) / 255, clear[i],
                                            int(quality[i]) or None)) for i, name in enumerate(names)]
    except UNUSABLE:
        return []


def newest(pictures: Iterable[tuple[str, ItemPicture]], per_name: int) -> list[tuple[str, ItemPicture]]:
    """The last ``per_name`` pictures of every name, in their order."""
    left: dict[str, int] = {}
    kept = []
    for name, picture in reversed(list(pictures)):
        left[name] = left.get(name, per_name) - 1
        if left[name] >= 0:
            kept.append((name, picture))
    return kept[::-1]
