"""L3 macros for the recipe list: open each tab, read every unlocked card's name and proficiency, and select a dish."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain

from obsyc.agent.cooking.recipes.l2.recipe_list import LIST_TABS, PENDING, RecipeCard, RecipePage, RecipeListVision
from obsyc.agent.cooking.vision.recipe_cards import CardRow
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Coverage, Covered, ListReader, Walk, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages, Page
from obsyc.agent.cooking.screen.l3.cooking_page import STALE_FAILURE, NotOpened, go_to

SELECTED_LOOKS = 5  # pictures looked at for the selected dish's title, ``SELECTED_WAIT`` s apart
SELECTED_WAIT = 0.4
# (label, record category) of each tab, in the order the scan opens them.
RECIPE_TABS = tuple((label, category) for label, category, _, _ in LIST_TABS)


@dataclass
class TabReading:
    """One recipe tab: the header count and every unlocked card read by name."""

    index: int
    label: str
    category: str
    counts: tuple[int, int] | None  # (mastered, total) from the header; 秘制 shows none
    proficiencies: dict[str, int | str | None] = field(default_factory=dict)  # name → proficiency (1-4, PENDING, None)
    missed: int = 0  # unlocked cards whose name could not be read
    padlocks: bool = False  # level-locked cards were seen

    @property
    def mastered(self) -> int:
        return sum(1 for proficiency in self.proficiencies.values() if proficiency != PENDING)

    @property
    def unread(self) -> str | None:
        """Why a card that is not level-locked may be missing here although the list was seen from its top to its
        end, for the player. None when none is: every name was read, and the header has as many mastered. The count
        alone is not enough, it leaves out the 待掌握 cards.

        The Secret tab has no count, but it lists only the secret recipes already learned (no
        locked cards): with every name read, none is missing there either."""
        if self.counts is None:
            whole = self.category == "secret" and not self.padlocks and not self.missed
            return None if whole else "没有显示收集数"
        if self.mastered == self.counts[0] and not self.missed:
            return None
        return f"已掌握 {self.mastered}/{self.counts[0]}，有 {self.missed} 张没读出菜名"


class CardNames:
    """Which dish each card of the recipe list is, from its picture or from the title it shows once
    selected.

    Card pictures name the cards without clicks. The first card named that way in a run
    is also clicked once; if its title disagrees, every card is clicked from then on."""

    def __init__(self, recipe_list: RecipeListVision):
        self._recipe_list = recipe_list
        self.trust_pictures = True
        self._checked = False
        self._last_read: tuple[tuple[int, int], str] | None = None  # the card clicked last and its title
        self._names: Collection[str] = ()
        self._latest: Observation | None = None

    def turn_to(self, observation: Observation, cards: Sequence[RecipeCard],
                names: Collection[str]) -> dict[tuple[int, int], str]:
        """Go on to a page: ``recipe_cards`` are the ones to be named on it, each one of ``names``. Gives
        card centre → dish, for the cards the atlas names with confidence. A dish claimed by
        two cards on one page names neither: both get clicked."""
        self._names = names
        # Card centres come from ``observation``; each click makes it stale, so every click
        # is aimed from the latest picture, which the previous selection already took.
        self._latest = observation
        if not self.trust_pictures:
            return {}
        guesses = {card.center: self._recipe_list.identify(observation, card, names) for card in cards}
        sure = {center: guess.name for center, guess in guesses.items() if guess.confident and guess.name is not None}
        claimed = list(sure.values())
        return {center: name for center, name in sure.items() if claimed.count(name) == 1}

    def name(self, card: RecipeCard, pictured: str | None) -> tuple[str | None, bool]:
        """The dish of ``card``, which its picture says is ``pictured``, and whether the card is
        selected now. No name when it was selected and its title did not read."""
        if pictured is not None and self._checked:
            return pictured, False
        title = self.select(card)
        if pictured is not None and title is not None:
            self._checked = True
            if title != pictured:
                self._distrust_pictures(f"「{pictured}」读出来是「{title}」")
        return title, True

    def confirm(self, card: RecipeCard, name: str) -> bool:
        """Select ``card``, named by its picture alone, and see whether its title says ``name`` too."""
        if self.select(card) == name:
            return True
        self._distrust_pictures(f"选中的卡片不是「{name}」")
        return False

    def select(self, card: RecipeCard) -> str | None:
        """Select ``card`` and read its title."""
        assert self._latest is not None
        name, self._latest = self.title(self._latest, card, self._names)
        return name

    def title(self, observation: Observation, card: RecipeCard,
              names: Collection[str]) -> tuple[str | None, Observation]:
        """Select ``card`` from the latest picture ``observation`` and read its title. Also returns
        the latest picture after that, for the next click on the page."""
        selected = self._recipe_list.select(observation, card)
        if selected is None:
            return None, observation
        name = self._recipe_list.selected_name(selected, names)
        last = self._last_read
        if name is None or (last is not None and last[1] == name and last[0] != card.center):
            # No title yet, or still the previous card's: the panel can lag the selection border.
            self._recipe_list.task.wait(0.25)
            selected = self._recipe_list.observe()
            name = self._recipe_list.selected_name(selected, names)
        if name is not None:
            self._last_read = (card.center, name)
        return name, selected

    def _distrust_pictures(self, detail: str) -> None:
        self.trust_pictures = False
        self._recipe_list.task.log(f"卡片图片和菜名对不上（{detail}），这次改为逐张点选读菜名。")


class TabWalk:
    """The unlocked cards of one recipe tab, from the top of its list to the end, each named once.

    Iterate it for (card, dish, whether the card is selected now). ``reading`` has what the walk has
    seen so far, and ``of`` says afterwards whether that is all there is."""

    def __init__(self, recipe_list: RecipeListVision, cards: CardNames, index: int, names: Collection[str]):
        label, category, _, _ = LIST_TABS[index]
        self.reading = TabReading(index, label, category, None)
        self._recipe_list = recipe_list
        self._cards = cards
        self._names = names
        self._reader: ListReader[CardRow] | None = None
        self._named: dict[tuple[int, int], bool] = {}  # by row and column of the list, whether the card's name was read

    def of[T](self, read: T) -> Covered[T]:
        """What was made of the cards, as of all those of the tab that are not level-locked or as of a part of them."""
        return Coverage().of(read) if self._reader is None else self._reader.of(read, self.reading.unread)

    def __iter__(self) -> Iterator[tuple[RecipeCard, str, bool]]:
        recipe_list, reading, card_list = self._recipe_list, self.reading, self._recipe_list.card_list
        reading.counts = recipe_list.tab_header(recipe_list.open_tab(reading.index), reading.index)[1]
        self._reader = reader = ListReader(card_list, card_list.settle().latest, f"「{reading.label}」")
        for _ in reader.pages():
            page = recipe_list.page(reader.seen)
            reading.padlocks = reading.padlocks or page.padlocks > 0
            yield from self._name_cards(reader, page)

    def _name_cards(self, reader: ListReader[CardRow], page: RecipePage) -> Iterator[tuple[RecipeCard, str, bool]]:
        """The cards of ``page`` whose names were not read on a page before."""
        places = {}
        for card in page.cards:
            y, column = self._recipe_list.spot(reader.seen, card)
            if (row := reader.rows.at(y)) is None:
                self.reading.missed += 1  # it stands in no row, so nobody knows whether it was read before
            elif not self._named.get((row, column)):
                places[card] = row, column
        pictured = self._cards.turn_to(reader.seen, tuple(places), self._names)
        for card, place in places.items():
            # Once a picture proved wrong, the rest of the page is clicked too.
            name, selected = self._cards.name(card, pictured.get(card.center) if self._cards.trust_pictures else None)
            missed, self._named[place] = self._named.get(place) is False, name is not None
            self.reading.missed += (name is None) - missed
            if name is None:
                self._recipe_list.task.log(f"「{self.reading.label}」有一张卡片没读出菜名。")
                continue
            self.reading.proficiencies.setdefault(name, card.proficiency)
            yield card, name, selected


class RecipeListMacros:
    """L3 for the recipe list. Holds only its L2 vision and the pages of the screen."""

    def __init__(self, recipe_list: RecipeListVision, cooking_pages: CookingPages):
        self._recipe_list, self.task = recipe_list, recipe_list.task
        self._cooking_pages = cooking_pages
        self.cards = CardNames(recipe_list)

    def selected_dish(self, names: Collection[str]) -> tuple[str, int | str | None] | None:
        """The dish selected on the cooking screen, one of ``names``, and its proficiency (1 入门 to
        4 完美, ``PENDING``, or None when it does not read). None when no such dish is selected."""
        for look in range(SELECTED_LOOKS):
            if self.task.stopped:
                raise TaskStopped("任务已停止")
            if look:
                self.task.wait(SELECTED_WAIT)
            observation = self._recipe_list.observe()
            name = self._recipe_list.selected_name(observation, names)
            if name is not None:
                return name, self._recipe_list.selected_proficiency(observation)
        return None

    def enter_recipe_list(self) -> int | None:
        """Be on the recipe list. Returns the cooking level it shows."""
        seen = go_to(self._cooking_pages, Page.RECIPES)
        if isinstance(seen, NotOpened):
            raise MacroFailed(STALE_FAILURE if seen is NotOpened.REFUSED
                              else "没有找到菜谱列表。请在灶台打开菜谱列表或自由烹饪后再运行。")
        return self._recipe_list.cooking_level(seen)

    def read_tab(self, index: int, names: Collection[str], progress: Callable[[TabReading], None]) -> Covered[TabReading]:
        """Open tab ``index``, go to its top and name each unlocked card once. Only when that is a
        ``Whole`` may the rest of the tab be recorded as locked.

        A card is named from its picture when the dish atlas is sure; otherwise it is clicked
        and named from the title. Cards read on the page before are known by their place in the
        list. Level-locked cards are not clicked.
        """
        walk = TabWalk(self._recipe_list, self.cards, index, names)
        reading, told = walk.reading, 0
        try:
            for _ in walk:
                if len(reading.proficiencies) > told:
                    told = len(reading.proficiencies)
                    progress(reading)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        return walk.of(reading)

    def select_dish(self, name: str, category: str, names: Collection[str], *, pending: bool = False) -> Covered[bool]:
        """Open the dish's tab and select cards from the top until ``name`` is the selected dish. Whether the list
        has it: that it does not, or only level-locked, takes every other card of the tab.
        The list re-sorts when a dish changes state, so every search starts from an end.

        With ``pending`` (a dish the game has not learned, shown 待掌握) its 待掌握 cards are
        looked through first from the bottom up: the game sorts them there, with only learned
        dishes short of ingredients below them. The walk from the top follows if that misses."""
        index = next((i for i, (_, tab) in enumerate(RECIPE_TABS) if tab == category), None)
        if index is None:
            return Whole(False)
        walk = TabWalk(self._recipe_list, self.cards, index, names)
        try:
            if pending and self._select_pending(index, name, names):
                return Whole(True)
            for card, read, selected in walk:
                if read == name:
                    if selected or self.cards.confirm(card, name):
                        return Whole(True)
                    walk.reading.missed += 1  # taken for the dish by its picture, and not confirmed: nobody knows what it is
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        return walk.of(False)

    def status(self) -> str | None:
        """How it stands with the dish that is selected: cookable, daily_full, unlearned, no_ingredients or unknown. None when the
        cooking screen is not up."""
        return self._recipe_list.status(self._recipe_list.observe())

    def _select_pending(self, index: int, target: str, names: Collection[str]) -> bool:
        """Select ``target`` among the 待掌握 cards of tab ``index``, from the bottom of the list
        up. Stops on a page that shows a learned dish with its ingredients (everything above it
        is learned too) or at the top; False when the target was not among them."""
        label, recipe_list, card_list = LIST_TABS[index][0], self._recipe_list, self._recipe_list.card_list
        recipe_list.open_tab(index)
        walk = Walk(card_list, card_list.settle().latest)
        for _ in walk.to_end(upward=False, name=f"「{label}」"):
            pass
        read: list[str] = []
        for _ in chain([None], walk.to_end(upward=True, name=f"「{label}」")):
            page = recipe_list.page(walk.seen)
            waiting = sorted((card for card in page.cards if card.proficiency == PENDING),
                             key=lambda card: (-card.center[1], card.center[0]))
            pictured = self.cards.turn_to(walk.seen, waiting, names)
            for card in waiting:
                name, selected = self.cards.name(card, pictured.get(card.center))
                read.append(name or "？")
                if name == target and (selected or self.cards.confirm(card, target)):
                    return True
            if any(card.proficiency not in (PENDING, None) and not card.dimmed for card in page.cards):
                break
        if read:
            # Which cards were read tells a misread from a dish sorted elsewhere.
            recipe_list.task.log(f"「{label}」底部的待掌握卡片读到：{'、'.join(read)}，没有「{target}」，改从顶部找。")
        return False
