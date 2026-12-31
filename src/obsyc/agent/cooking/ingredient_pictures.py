"""The pictures of the ingredients as cooking's components take them, made once per agent process.

``ingredient_pictures()`` is ``cuisine_ingredient_icons.npz`` as an ``IngredientAtlas`` plus the RGBA icons by
name (ingredient list, ``RankMatcher``, slot picker). Like the icons themselves (``item_icons``) it is
read-only and the same for every task. The wiring entries call this and pass the result on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_icons import INGREDIENT_ATLAS, icon_atlas, read_only

from obsyc.agent.cooking.vision.ingredients import IngredientAtlas


@dataclass(frozen=True, eq=False)
class IngredientPictures:
    """The ingredient atlas, shared by every task of the process. Nothing in it changes."""

    atlas: IngredientAtlas  # names an icon (``identify``), its arrays read-only
    names: tuple[str, ...]
    icons: Frame  # RGBA, one per name, read-only
    by_name: Mapping[str, Frame]  # name -> its row of ``icons``


def _crop_qualities(prices: Path) -> dict[str, int]:
    """Quality rank of every crop by name; empty when there is no price table beside the atlas."""
    if not prices.is_file():
        return {}
    return {item["name"]: item["quality"] for item in json.loads(prices.read_bytes())["items"]
            if item["category"] == "crop"}


@cache
def _ingredient_pictures(path: Path) -> IngredientPictures:
    drawn = icon_atlas(path)
    atlas = IngredientAtlas(drawn.names, drawn.icons, _crop_qualities(path.with_name("material_prices.json")))
    for template in atlas.templates:
        read_only(template)
    for background in atlas.backgrounds.values():
        read_only(background)
    return IngredientPictures(atlas, drawn.names, drawn.icons, drawn.by_name)


def ingredient_pictures(path: Path = INGREDIENT_ATLAS) -> IngredientPictures:
    """The ingredient atlas at ``path``, read on the first call of the process."""
    return _ingredient_pictures(Path(path).resolve())
