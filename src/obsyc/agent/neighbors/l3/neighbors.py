"""L3 macros for the neighbors' pages: go through all neighbors and tell what the player has found out."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Covered, Walk
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.neighbors.gifts import Gifts, NeighborGifts
from obsyc.agent.neighbors.l2.neighbors import Mark, NeighborVision, Profile, same_name

FIRST_TRIES = 3  # to choose the first neighbor, when somebody meanwhile comes back to the game
NEXT_STEPS = 5   # to get to the next one: moving the faces, and aiming anew after a refused click


@dataclass(frozen=True)
class NeighborReading:
    """One neighbor, read. ``found`` says of the things and tags of each kind (``Gifts.key``) whether the player
    has found them out; what is not certain is not in it, nor is a kind of which nothing is."""

    name: str
    id: str | None = None  # None for a neighbor the program does not know
    found: Mapping[str, Mapping[str, bool]] = field(default_factory=dict)
    settled: bool | None = None  # whether they moved in; None when that is not certain
    odd: tuple[str, ...] = ()  # what the page shows and the list does not have, "" for a picture not told
    left_open: int = 0  # how many things and tags of the list are not in ``found``
    clear: bool = True  # False when nothing but the name could be read


def found_out(marks: Sequence[Mark], listed: Gifts) -> tuple[dict[str, bool], list[str]]:
    """Which of ``listed`` the marks show, and what they show besides.

    The page does not say what is behind a question mark. That everything listed and not shown is still
    hidden follows only when there are as many marks as things, or tags, on the list, and all that are
    shown are on it. Their order says nothing: it is not always that of the list."""
    known: dict[str, bool] = {}
    odd: list[str] = []
    for item, names in ((True, listed.items), (False, listed.tags)):
        own = [mark.name for mark in marks if mark.item is item]
        shown = [name for name in own if name is not None]
        right = set(shown) & set(names)
        known |= dict.fromkeys(sorted(right), True)
        odd += [name for name in shown if name not in right]
        if len(own) == len(names) and len(right) == len(shown):
            known |= {name: False for name in names if name not in right}
    return {listed.key(name): found for name, found in known.items()}, odd


class NeighborMacros:
    """L3 for the neighbors' pages. Holds only an L2 vision, and what every neighbor thinks of gifts."""

    def __init__(self, vision: NeighborVision, neighbors: Mapping[str, NeighborGifts]):
        self._vision, self.task = vision, vision.task
        self._neighbors = neighbors

    def read_all(self, each: Callable[[NeighborReading], None]) -> Covered[list[NeighborReading]]:
        """Open 资料, and read every neighbor from the first to the last. ``each`` is told of everyone at once: what was read
        stays, whatever becomes of the rest."""
        vision, readings, passed_over = self._vision, list[NeighborReading](), False
        try:
            shown, opened = vision.open()
            # Once everybody the program knows came up, nobody is missing.
            walk = Walk(vision.faces, vision.faces.settle().latest, opened=opened, enough=lambda: not self.not_seen(readings))
            profile = self._first(walk, shown)
            while True:
                readings.append(self._reading(profile))
                each(readings[-1])
                further = self._choose_next(walk, profile.name)
                if not further:
                    break
                passed_over |= further > 1
                profile = self._read_after(profile.name, [reading.name for reading in readings])
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        return walk.coverage.of(readings, unread="有的头像没看清，跳过了" if passed_over else None)

    def not_seen(self, readings: Sequence[NeighborReading]) -> list[str]:
        """The neighbors on the list whose pages did not come up: the player has not met them, or their
        faces were not found."""
        read = {reading.name for reading in readings}
        return [name for name in self._neighbors if name not in read]

    # ── steps ───────────────────────────────────────────────────────────
    def _first(self, walk: Walk[Frame], shown: str) -> Profile:
        """Go to the first neighbor and read their page. ``shown``: whose was open so far."""
        for _ in range(FIRST_TRIES):
            for _ in walk.to_end(upward=True, name="友邻的头像"):
                pass
            clicked = self._vision.faces.choose_first()
            if clicked is not None:
                break
        else:
            raise MacroFailed("画面一再变化，没有选中第一位友邻。请保持游戏在前台后重试。")
        profile = self._vision.read(shown) if clicked else None
        # It may have been the first one all along, with the ring out of sight.
        profile = profile or self._vision.read()
        if profile is None:
            raise MacroFailed("没有读到友邻的喜好，请确认游戏使用简体中文，并保持资料页打开。")
        return self._named(profile)

    def _choose_next(self, walk: Walk[Frame], shown: str) -> int:
        """Choose the neighbor after ``shown``, whose page is open. Returns how many faces further that is, 0 when nobody
        comes after them."""
        for _ in range(NEXT_STEPS):
            further = self._vision.faces.choose_next()
            if further:
                return further
            if further is None:
                if not self._vision.shows(shown):
                    # The one after another neighbor would leave out those between.
                    raise MacroFailed("扫描中途切换了友邻，后面的没有读。请不要动键鼠，再扫描一次。")
                continue
            walk.look_again()
            if walk.turn(upward=False) is None:
                return 0
        raise MacroFailed("友邻头像没有翻到下一位。")

    def _read_after(self, before: str, read: Sequence[str]) -> Profile:
        profile = self._vision.read(before)
        if profile is None:
            raise MacroFailed(f"「{before}」之后的友邻没有读到。")
        profile = self._named(profile, read)
        if profile.name in read:  # the faces moved another way than they should have
            raise MacroFailed(f"又回到了「{profile.name}」，后面的友邻可能没有读到。")
        return profile

    def _named(self, profile: Profile, read: Sequence[str] = ()) -> Profile:
        """The page under the name the list, or a page ``read`` before it, has. One that is not clear is named by the corner,
        with a sign before the name."""
        known = (name for name in (*self._neighbors, *read) if same_name(profile.name, name))
        return replace(profile, name=next(known, profile.name))

    def _reading(self, profile: Profile) -> NeighborReading:
        neighbor = self._neighbors.get(profile.name)
        if not profile.marks:
            self._vision.keep(f"{profile.name}的资料没读清")
            return NeighborReading(profile.name, clear=False)
        if neighbor is None:
            return NeighborReading(profile.name)
        told = {kind: found_out(marks, neighbor.gifts[kind]) for kind, marks in profile.marks.items()}
        odd = tuple(name for _, names in told.values() for name in names)
        if odd:
            self._vision.keep(f"{profile.name}的资料里有没认准的喜好")
        found = {kind: known for kind, (known, _) in told.items() if known}
        listed = sum(len(gifts.items) + len(gifts.tags) for gifts in neighbor.gifts.values())
        return NeighborReading(profile.name, neighbor.id, found, self._vision.settled(), odd,
                               listed - sum(map(len, found.values())))


__all__ = ["NeighborMacros", "NeighborReading", "found_out"]
