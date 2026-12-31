"""Which item a cell shows: 家具 and 服饰, and the other goods there are icons of.

The game shows no names there, only a picture on a disc whose colour is the item's quality. It is
compared with the items' icons (``item_lists``): of every item when the icon
pack is installed, otherwise of those the client has downloaded. Pictures taken in the game
(``item_pictures``) come on top of them: what the album scan kept, and cells of the backpack whose
name was read on their card before. All are used side by side: the game's own picture is closer for
many items, the icon for others, such as clothing that was dyed since.

Two items can look nearly the same, and then the place in the list decides: the backpack's default
order runs through the items the way ``ListedItems`` lists them. ``ItemMatcher.look`` compares one
cell, ``ItemMatcher.name`` then names a whole list at once. When the list turns out to be in
another order (the button at its foot changes it), every cell is judged on its own.

The other goods have no such order here (``ListedItems.ordered``). Many of them differ only in a
small spot, such as the fruit on a bag of seeds, so a cell that looks like several is compared again
just where their icons differ, and no spot of it may be far from the icon it is named by
(``ItemMatcher._pick``). Some have no icon: what is left without a name is for ``seen_cells`` and the
cards.

A picture can also be missing for just the item a cell shows, and there for one that looks nearly the
same. ``ListedItems.alike`` knows these pairs, so the cell is not taken for the other one.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_lists import ListedItems
from obsyc.agent.shared.item_names import album_name
from obsyc.agent.shared.item_pictures import CELL, COMPARED, DISC_COLOURS, SHIMMER, cell_disc, icon_picture, moved, softened
from obsyc.agent.shared.kept_pictures import ItemPicture

REACH = 4            # how far an item may stand from its picture's place, in pixels: hats stand 4 lower
MIN_COMPARED = 600   # pixels
COARSE = 16
COARSE_SHIFTS = tuple((dx, dy) for dx in (-3, 0, 3) for dy in (-3, 0, 3))
SHORTLIST = 24
TAKEN_BONUS = 0.05   # a picture taken in the game shows the item at nearly the same angle
ALIKE_SLACK = 0.04   # items look a little more alike in the game than their icons do

# A cell judged on its own.
MIN_SCORE, MIN_MARGIN = 0.70, 0.10
# A cell judged by its place in the list. ``OPEN`` is what leaving a cell without a name is worth.
OPEN, MIN_GAIN, MIN_PLACED = 0.55, 0.10, 0.50
# A cell that looks like several items, compared again where their icons differ: as many of the best as
# ``RIVALS`` that score ``RIVAL_SCORE`` and at most ``RIVAL_BEHIND`` less than the best one.
RIVALS, RIVAL_SCORE, RIVAL_BEHIND = 9, 0.60, 0.25
# How far the cell may be from its icon towards that of another item, 0 to 1. Of 642 cells of a recording
# 12 were further. They are opened.
TOWARDS_OTHER = 0.30
TELLS_APART = 2e4  # the squares of what two icons differ in, summed up: with less they are one picture
# The spot where cell and icon differ most, in shades. With more it can be an item no icon is here for,
# such as one new to the game. With the icon of its item taken away, 7 of 642 cells of the recording got
# the name of another one, instead of more than 76 without this limit; with it here, none did.
FITS = 40.0
SOFTEN, SPOT = 0.8, (7, 7)
# Without the icon pack a cell may show an item no picture is here for, so only a close likeness counts.
MIN_UNPACKED = 0.85
# The list is in the default order when at most one in ``STRAY`` of the cells that are certain on
# their own stands outside it, and there are enough of them to tell.
MIN_ORDERED, STRAY = 8, 20

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
UNMARKED = (COMPARED & (_x ** 2 + _y ** 2 < 27 ** 2) & ~((_x > 4) & (_y > 7))).astype(np.float32)[:, :, None]


@dataclass(frozen=True)
class Look:
    """How much one cell looks like the items it was compared with."""

    scores: Mapping[int, float] = field(default_factory=dict)  # by the item's place in ``ListedItems``
    other: float = -1.0  # the best of the album's pictures that belong to no known item
    picked: int | None = None  # the one a cell of goods surely shows (``ItemMatcher._pick``)


@dataclass(frozen=True)
class Match:
    """The item a cell shows, as far as that can be told."""

    name: str
    score: float
    margin: float  # to the next possibility
    sure: bool


@dataclass(frozen=True, eq=False)
class _Entry:
    picture: ItemPicture
    place: int | None  # in ``ListedItems``; None for an album name it does not have
    quality: int       # 0 when unknown
    taken: bool        # in the game; otherwise it is the icon


def _best_fit(wide: Frame, picture: ItemPicture, disc: Frame) -> tuple[float, tuple[int, int]]:
    """``likeness``, and how far right and down of its own place the item then stands."""
    where = picture.clear & COMPARED
    if np.count_nonzero(where) < MIN_COMPARED:
        return -1.0, (0, 0)
    mask = np.repeat(where[:, :, None], 3, axis=2).astype(np.float32)
    found = cv2.matchTemplate(wide, picture.on(disc).astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=mask)
    found[~np.isfinite(found) | (found > 1.01)] = -1.0  # nothing but one colour under the mask
    down, right = divmod(int(found.argmax()), found.shape[1])
    return float(found.max()), (right - REACH, down - REACH)


def likeness(wide: Frame, picture: ItemPicture, disc: Frame) -> float:
    """How alike a cell and an item on ``disc`` are (-1 to 1), at the place that fits best.

    ``wide`` is the cell with ``REACH`` more pixels on every side."""
    return _best_fit(wide, picture, disc)[0]


class ItemMatcher:
    """Names the cells of one backpack tab, or says that it cannot.

    ``items`` are all the tab can hold; ``album`` the pictures the album scan kept, by the name read
    there; ``cells`` pictures of backpack cells, with the item's name (``cell_picture``). ``stacks``:
    the tab shows an item once, with a number, instead of once per piece."""

    def __init__(self, items: ListedItems, album: Mapping[str, ItemPicture],
                 cells: Iterable[tuple[str, ItemPicture]] = (), *, stacks: bool):
        self._items = items
        self._stacks = stacks
        self._min_score = MIN_SCORE if items.complete else MIN_UNPACKED
        self._min_placed = MIN_PLACED if items.complete else MIN_UNPACKED
        self._places = {name: place for place, name in enumerate(items.names)}
        entries = [_Entry(picture, place, int(items.quality[place]), False)
                   for place, icon in enumerate(items.icons()) if icon is not None
                   and (picture := icon_picture(icon)) is not None]
        for name, picture in album.items():
            meant = album_name(items, name, picture.quality, album)
            entries.append(_Entry(picture, None if meant is None else self._places[meant], picture.quality or 0, True))
        entries += [_Entry(picture, self._places[name], picture.quality or 0, True)
                    for name, picture in cells if name in self._places]
        self._entries = entries
        self._icons = {entry.place: entry.picture for entry in entries if entry.place is not None and not entry.taken}
        # The items with a picture of each kind: the icon, and one taken in the game.
        self._pictured = {kind: {entry.place for entry in entries if entry.taken is kind} for kind in (False, True)}
        self._quality = np.array([entry.quality for entry in entries], np.int64)
        self._paint = np.array([self._shrink(entry.picture.paint) for entry in entries], np.float32)
        self._cover = np.array([self._shrink(entry.picture.cover) for entry in entries], np.float32)
        self._weight = self._shrink(COMPARED.astype(np.float32)).ravel()
        self._coarse: dict[int, tuple[Frame, Frame]] = {}

    # ── one cell ────────────────────────────────────────────────────────
    @staticmethod
    def _shrink(layer: Frame) -> Frame:
        return cv2.resize(layer, (COARSE, COARSE), interpolation=cv2.INTER_AREA)

    def _unit(self, pictures: Frame) -> Frame:
        """Coarse pictures (n, 16, 16, 3) as unit vectors, each channel around its own mean."""
        flat = pictures.reshape(len(pictures), COARSE * COARSE, 3) - 0.0
        weight = self._weight[None, :, None]
        flat = (flat - (flat * weight).sum(axis=1, keepdims=True) / self._weight.sum()) * np.sqrt(weight)
        flat = flat.reshape(len(pictures), COARSE * COARSE * 3)
        return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)

    def _on_disc(self, quality: int, colour: Frame) -> tuple[Frame, Frame]:
        """The pictures of items that can have ``quality``, small, on a disc of ``colour``."""
        rows = np.flatnonzero((self._quality == quality) | (self._quality == 0))
        return rows, self._unit(self._paint[rows] + colour * (1 - self._cover[rows])[..., None])

    def _shortlist(self, cell: Frame, quality: int, colour: Frame) -> list[_Entry]:
        """The pictures worth a close look, for items that can have ``quality``."""
        if not self._entries:
            return []
        if quality == SHIMMER:  # no two moments have the same colour
            rows, units = self._on_disc(quality, self._shrink(colour) if colour.ndim == 3 else colour)
        else:
            if quality not in self._coarse:
                self._coarse[quality] = self._on_disc(quality, DISC_COLOURS[quality - 1])
            rows, units = self._coarse[quality]
        if not len(rows):
            return []
        seen = np.array([self._shrink(np.roll(cell, (dy, dx), axis=(0, 1))) for dx, dy in COARSE_SHIFTS])
        scores = (units @ self._unit(seen).T).max(axis=1)
        return [self._entries[int(rows[i])] for i in np.argsort(-scores)[:SHORTLIST]]

    def look(self, cell: Frame) -> Look:
        """Compare ``cell`` (64x64, the disc in the middle) with the items of its quality."""
        quality, colour = cell_disc(cell)
        wide = cv2.copyMakeBorder(cell.astype(np.float32), REACH, REACH, REACH, REACH, cv2.BORDER_REPLICATE)
        disc = np.broadcast_to(colour, (CELL, CELL, 3))
        best: dict[bool, dict[int, float]] = {False: {}, True: {}}
        other = -1.0
        for entry in self._shortlist(cell.astype(np.float32), quality, colour):
            score = likeness(wide, entry.picture, disc)
            if entry.place is None:
                other = max(other, score + TAKEN_BONUS)
            else:
                best[entry.taken][entry.place] = max(best[entry.taken].get(entry.place, -1.0), score)
        if not self._items.ordered:
            return Look(best[False], other, self._pick(cell, wide, disc, best[False]))
        scores: dict[int, float] = {}
        for taken, found in best.items():
            bonus = TAKEN_BONUS if taken else 0.0
            for place, score in found.items():
                scores[place] = max(scores.get(place, -1.0), score + bonus)
                # What a look-alike without such a picture would score: the same, when this item's
                # picture fits no better than it would fit the other one.
                for twin, alike in self._items.alike.get(place, ()):
                    if twin not in self._pictured[taken]:
                        guess = min(score, 2 * (alike + ALIKE_SLACK) - score) + bonus
                        scores[twin] = max(scores.get(twin, -1.0), guess)
        return Look(scores, other)

    def _pick(self, cell: Frame, wide: Frame, disc: Frame, scores: Mapping[int, float]) -> int | None:
        """The item whose icon ``cell`` fits all over. Of several it looks like, the one it is nearest
        to wherever that one's icon differs from another's, if the icons of (nearly) all are here."""
        ranked = sorted(scores, key=lambda place: -scores[place])[:RIVALS]
        rivals = [place for place in ranked if scores[place] >= max(RIVAL_SCORE, scores[ranked[0]] - RIVAL_BEHIND)]
        if ranked and scores[ranked[0]] - max((scores[place] for place in ranked[1:]), default=0.0) >= MIN_MARGIN:
            rivals = ranked[:1]
        elif not self._items.complete:
            return None
        shown = softened(cell, SOFTEN)
        icons, fitted, spots = {}, {}, {}
        for place in rivals:
            icon = icons[place] = softened(self._icons[place].on(disc), SOFTEN)
            at: tuple[float, float] = _best_fit(wide, self._icons[place], disc)[1]
            for step in (0.5, 0.25):
                at = min(((at[0] + dx * step, at[1] + dy * step) for dx in (-1, 0, 1) for dy in (-1, 0, 1)),
                         key=lambda place: float((np.abs(shown - moved(icon, *place)) * UNMARKED).sum()))
            fitted[place] = (moved(icon, *at), at)
            spots[place] = float(cv2.blur(np.abs(shown - fitted[place][0]).max(axis=2) * UNMARKED[:, :, 0], SPOT).max())

        def nearest(place: int) -> bool:
            own, at = fitted[place]
            for rival in rivals:
                if rival == place:
                    continue
                apart = (moved(icons[rival], *at) - own) * UNMARKED
                size = float((apart * apart).sum())
                if size < TELLS_APART or float(((shown - own) * apart).sum()) >= TOWARDS_OTHER * size:
                    return False
            return True

        return next((place for place in rivals
                     if scores[place] >= self._min_score and spots[place] < FITS and nearest(place)), None)

    # ── the whole list ──────────────────────────────────────────────────
    def name(self, looks: Sequence[Look]) -> list[Match | None]:
        """What the cells of the list, from its top, show; None for one that looks like nothing."""
        alone = [self._alone(look) for look in looks]
        if not self._items.ordered or not self._in_order([match for match in alone if match is not None and match.sure]):
            return alone
        return self._by_order(looks, alone)

    def _alone(self, look: Look) -> Match | None:
        ranked = sorted(look.scores.items(), key=lambda pair: -pair[1])
        if not ranked:
            return None
        place, score = ranked[0]
        margin = score - max(look.other, ranked[1][1] if len(ranked) > 1 else 0.0)
        if not self._items.ordered:
            place = place if look.picked is None else look.picked
            return Match(self._items.names[place], look.scores[place], margin, look.picked is not None and self._seen(place))
        return Match(self._items.names[place], score, margin,
                     score >= self._min_score and margin >= MIN_MARGIN and self._seen(place))

    def _seen(self, place: int) -> bool:
        """Whether there is any picture of the item, and of no other one: else it is only a guess."""
        return (any(place in pictured for pictured in self._pictured.values())
                and self._items.names[place] not in self._items.shared)

    def _in_order(self, certain: Sequence[Match]) -> bool:
        """Whether the cells that are certain on their own stand in the default order."""
        tails: list[int] = []  # of the longest runs that go down the list, by their length
        for match in certain:
            place = self._places[match.name]
            at = (bisect_left if self._stacks else bisect_right)(tails, place)
            tails[at:at + 1] = [place]
        return len(certain) >= MIN_ORDERED and len(certain) - len(tails) <= len(certain) // STRAY

    def _by_order(self, looks: Sequence[Look], alone: Sequence[Match | None]) -> list[Match | None]:
        """Name the cells so that the items go down the list and fit best altogether.

        A cell is certain when any other way to name the list, with something else in that cell or
        nothing, is worse by ``MIN_GAIN``."""
        count, places = len(looks), len(self._items.names)
        scores = np.full((count, places), -np.inf)
        for row, look in zip(scores, looks):
            row[list(look.scores)] = list(look.scores.values())
        worth = scores - np.array([max(OPEN, look.other) for look in looks])[:, None]
        # before[c][p]: the best the cells above c can do with the items above place p; after[c][p]:
        # cells from c on, items from p on. A name used once per list moves the next cell on by one.
        before, after = np.zeros((count + 1, places + 1)), np.zeros((count + 1, places + 1))
        used, left = (slice(0, places), slice(1, places + 1)) if self._stacks else (slice(1, places + 1), slice(0, places))
        for cell in range(count):
            named = np.maximum.accumulate(before[cell][used] + worth[cell])
            before[cell + 1][1:] = np.maximum(before[cell][1:], named)
        for cell in range(count - 1, -1, -1):
            named = np.maximum.accumulate((after[cell + 1][left] + worth[cell])[::-1])[::-1]
            after[cell][:places] = np.maximum(after[cell + 1][:places], named)
        result: list[Match | None] = []
        for cell, own in enumerate(alone):
            if own is None:
                result.append(None)
                continue
            total = before[cell][used] + worth[cell] + after[cell + 1][left]
            place = int(total.argmax())
            best = float(total[place])
            total[place] = -np.inf
            # Without this cell, the ones above and below it may still share an item when names repeat.
            skipped = float((before[cell] + after[cell + 1] if self._stacks
                             else before[cell][used] + after[cell + 1][left]).max())
            gain = best - max(float(total.max()), skipped)
            name, score = self._items.names[place], float(scores[cell, place])
            sure = (gain >= MIN_GAIN and score >= self._min_placed and (name == own.name or not own.sure)
                    and self._seen(place))
            result.append(Match(name, score, gain, sure))
        return result
