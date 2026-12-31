"""The icons of the game's items that come with the program, read once per agent process.

Every call, from any task, gets the same pictures. They are read-only (``flags.writeable = False``), so no
component can change what another one sees. Everything that changes during a run (the adapter,
observations, readings, counters, templates scaled to one window) still belongs to the components built
for one callback. What a feature makes of them for its components stands beside its layers
(``cooking.ingredient_pictures``); no component opens a file of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.paths import app_root

INGREDIENT_ATLAS = app_root() / "resource" / "data" / "cuisine_ingredient_icons.npz"
DISH_ATLAS = app_root() / "resource" / "data" / "cuisine_dish_icons.npz"


def read_only(array: Frame) -> Frame:
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class IconAtlas:
    """The icons of one file. Nothing in it changes."""

    names: tuple[str, ...]
    icons: Frame  # RGBA, one per name
    by_name: Mapping[str, Frame]  # name -> its row of ``icons``


@cache
def _icon_atlas(path: Path) -> IconAtlas:
    with np.load(path, allow_pickle=False) as data:
        names = tuple(str(name) for name in data["names"])
        icons = read_only(np.asarray(data["icons"]))
    return IconAtlas(names, icons, MappingProxyType(dict(zip(names, icons))))


def icon_atlas(path: Path) -> IconAtlas:
    """The atlas at ``path`` (``.npz``), read on the first call of the process. A file that cannot be read
    raises (``OSError``, ``ValueError``, ``KeyError``) and is tried again on the next call."""
    return _icon_atlas(Path(path).resolve())
