"""Which item a name means that OCR read, on the card of a cell or in the album.

A name counts only when it is read in full, but for a stray letter at one end and characters OCR takes
for each other: any other difference can be another item, new to the game.
"""

from __future__ import annotations

from collections.abc import Container, Sequence
import re

from obsyc.agent.shared.item_lists import ListedItems

# What the name of an item looks like on its card.
A_NAME = re.compile(r"[\u4e00-\u9fff][\u4e00-\u9fff0-9A-Za-z·：（）“”-]{1,15}")
# Characters OCR takes for each other in item names, beyond those ``normalize_zh_ocr`` knows. That one makes
# 鳉 of 鱂, which is how the game writes 黑珍珠鱂.
MISREAD = str.maketrans("国膨吡帯鬢茧漿菱鱂", "围嘭嘭带鬓萤浆萎鳉")


def _readings(text: str) -> tuple[str, ...]:
    """``text``, and what it is without a stray letter or digit at either end."""
    ends = (text[1:], text[:1]), (text[:-1], text[-1:])
    return (text, *(bare for bare, stray in ends if re.fullmatch(r"[0-9A-Za-z]", stray)))


def one_edit(one: str, other: str) -> bool:
    """Whether two different names differ in one character: another one, one more or one less."""
    if len(one) > len(other):
        one, other = other, one
    if one == other or len(other) - len(one) > 1:
        return False
    start = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), len(one))
    return one[start + (len(one) == len(other)):] == other[start + 1:]


def name_on_card(items: ListedItems, quality: int, texts: Sequence[str]) -> str | None:
    """The item the ``texts`` of a card name, when it has the ``quality`` its cell shows."""
    for text in texts:
        for read in _readings(text):
            near = [name for name, known in zip(items.names, items.quality.tolist())
                    if known in (0, quality) and name.translate(MISREAD) == read.translate(MISREAD)]
            if read in near or len(near) == 1:
                return read if read in near else near[0]
    return None


def unlisted_name(items: ListedItems, cards: Sequence[Sequence[str]]) -> str | None:
    """The name on a card that no item of its quality in the list has, when every one of the looks at
    it, ``cards``, read the same: goods are missing in the tables, or have the name of an item of another
    quality. One that differs from a listed name in a character is more likely misread."""
    names = {texts[0] if texts else "" for texts in cards}
    if items.ordered or len(cards) < 2 or len(names) != 1:
        return None
    name = names.pop()
    if A_NAME.fullmatch(name) is None:
        return None
    return None if name not in items.names and any(one_edit(name, listed) for listed in items.names) else name


def album_name(items: ListedItems, name: str, quality: int | None, album: Container[str]) -> str | None:
    """The item a name read in the ``album`` means: the one of that name, or the only one of that quality
    that is one character away and was not read by its own name."""
    for read in _readings(name):
        if read in items.names:
            return read
    near = [other for other, known in zip(items.names, items.quality.tolist())
            if min(len(name), len(other)) >= 3 and quality in (None, known) and other not in album
            and one_edit(name, other)]
    return near[0] if len(near) == 1 else None
