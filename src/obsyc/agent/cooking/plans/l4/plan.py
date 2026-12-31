"""The dishes of a run, one entry each, and what the run is for (``Plan``). As the player gives them they are the
菜谱清单 (``read_plan``), from the workbench, the task option or plain text.

The task option edits the plan the way the workbench tab does and saves it as JSON text of the
same list the tab sends (``[{"recipe", "portions", "materials", "target"}]``), so both go through
the same parsing. Plain text is still read (``菜名*份数（食材，食材）``: a name in the brackets goes to
the first slot from the top not chosen yet that accepts it, ``2:食材`` puts it in the second slot,
and ``自动`` leaves the next slot to the game), though the option no longer writes it. Either way a
dish becomes a row (``_Row``) and a row an entry. What cannot be read is left out and logged one by
one. A list that is given but has no dish to cook cooks nothing (``read_plan``): only an empty list
(none, blank, ``[]``) means the selected dish.

``portions`` is 1 to 999, -1 (0 in older plans) until the ingredients run out, or ``"skip"`` to
leave the dish out. A slot of ``materials`` may have several ingredients chosen (a list of material
ids), and an item of the list may be an ingredient group (``groups``).

A plan entry can ask to explore (探索, unlock in the code) the dish first: one cook in free cooking
makes a dish the game has not learned yet known to it (``free.l4.explorer``), then the entry's portions are
cooked as usual. Only the workbench's 自动探索 tab explores, and it says so (``explore: true``); in
any other run an entry marked to explore is an old 「只解锁」 one, which this version no longer runs:
with 0 portions it is left out (and said), with portions it is cooked as any other entry.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import re
from typing import Any, NamedTuple

from obsyc.agent.cooking.dish.l4.cooker import DishOrder, Made, SlotPick
from obsyc.agent.cooking.dish.l4.endings import then
from obsyc.agent.cooking.groups import IngredientGroup, IngredientGroupError
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.layers.l4.task_params import refuse_unknown

from obsyc.agent.cooking.plans.l4.groups import Groups, is_group, needs_stored, slot_items
from obsyc.agent.cooking.plans.l4.limits import Limits
from obsyc.agent.cooking.plans.l4.options import (
    MAX_LINES,
    MAX_PORTIONS,
    UNREADABLE,
    Findings,
    RequestRefused,
    Settings,
    option_value,
    read_portions,
)
from obsyc.agent.cooking.plans.l4.result import PlanResult, plan_ending

MAX_PLAN = 30
# What an item of the list has. ``followPrevious`` is a note of the client's editor; ``materials`` says what comes of it.
ITEM = ("recipe", "portions", "materials", "target", "followPrevious")


@dataclass(frozen=True)
class PlanEntry(DishOrder):
    """A dish of a run: what is asked of whoever makes it, and what the run itself has to know."""

    unlock: bool = False  # 探索 first: cook it once in free cooking if the game has not learned it (``free.l4.explorer``)
    blocked: tuple[int, ...] = ()  # slots whose chosen ingredients the limits rule out, all of them: never cooked


class Plan:
    """The dishes of a run and what the run is for. The loop over them asks it what comes of a dish and whether to go
    on, and the report asks it what to tell (``plan_run``). As it stands it is 菜谱清单, which cooks what the player
    listed. A run that comes by its dishes in another way, or is after something else, is a ``Plan`` of its own that
    answers differently where it has to (``explore.ExplorePlan``); ``auto_cook.asked_for`` picks it."""

    name = "自动做菜"  # over what the overlay says in the end

    def __init__(self, entries: Sequence[PlanEntry] = ()):
        self.entries = entries

    def __iter__(self) -> Iterator[PlanEntry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def done(self, entry: PlanEntry, made: Made) -> Made:
        """Something came of a dish: it was explored, it was cooked, or a rule left it out. This is where to write it
        down. Returns it as it is to be told."""
        return made

    def then(self, reason: str) -> str:
        """What the run does after a dish that ended so: goes on, ends, or ends at the third in a row (``dish.l4.endings``)."""
        return then(reason)

    def completed(self, result: PlanResult) -> tuple[bool, str]:
        """Whether the run did what it is for, and the stop reason to report."""
        return plan_ending(result.endings, result.stop_reason, nothing_made=not result.rounds)

    def counts(self, result: PlanResult) -> Sequence[tuple[str, int]]:
        """What the summary counts beside the rounds: the words, ``{n}`` where the number goes, and the number."""
        return ()

    def told(self, result: PlanResult, *, failed: bool = False) -> Sequence[tuple[str, Made]]:
        """The dishes to tell of in the end, a line each, also when the player stopped the run. A list that a step
        failed in (``failed``) tells only of that."""
        return () if failed else result.dishes


class SlotPicks(NamedTuple):
    """What the plan chose for a dish's slots. A slot in none of these is the game's to fill."""

    chosen: tuple[SlotPick, ...] = ()
    unknown: tuple[int, ...] = ()  # nothing chosen that this build can name: the game fills them
    blocked: tuple[int, ...] = ()  # all chosen is ruled out by a group's star limit and the reserve together


@dataclass
class PlanReading:
    """What a plan came to, and what was left out of it."""

    entries: list[PlanEntry] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)  # names that are not recipes, as written
    notes: list[str] = field(default_factory=list)  # whatever else was left out (an ingredient, a dish twice), user-facing
    errors: list[str] = field(default_factory=list)  # values that are there but wrong: the task must not run with them


class _Row(NamedTuple):
    """One dish as written, in either format."""

    asked: PlanEntry  # all but its slots; ``recipe`` is the name as written
    slots: Any  # JSON: an item a slot; plain text: what the brackets hold, None without any
    written: str


def read_plan(params: Mapping[str, Any], recipes: Recipes, settings: Settings,
              read_groups: Callable[[], Mapping[str, IngredientGroup]],
              found: Findings) -> tuple[Sequence[PlanEntry] | None, list[str]]:
    """The plan the task is to cook, and what to say of the options: None for the dish already
    selected, nothing in it when every dish of the list is left out. ``read_groups`` is only asked
    when the plan names a group of the user's. Raises ``RequestRefused`` rather than cook something
    else, or more, than was meant, also for the errors ``found`` so far."""
    raw = option_value(params.get("plan"))
    if raw is UNREADABLE or isinstance(raw, Mapping):
        # A list was asked for but cannot be read: do not fall back to the selected dish.
        raise RequestRefused("菜谱清单的内容读不出来，没有做菜。请在任务选项里清空菜谱清单后重新添加。")
    if isinstance(raw, list) and raw:
        # A disabled row must not depend on a group that may since have been deleted.
        raw = [item for item in raw if not _is_left_out(item)]
        if not raw and not found.errors:
            return (), ["清单中的菜品均为 0 份，已全部跳过。"]
    try:
        stored = read_groups() if needs_stored(raw) else {}
    except IngredientGroupError as error:
        # Without them a slot would be left to the game: never cook with other ingredients.
        raise RequestRefused(f"清单里用到了食材组，但{error}没有做菜。") from error
    reading = parse_plan(raw, recipes, settings.max_portions, settings.limits,
                         Groups(recipes.materials, recipes.tags, stored))
    found.errors += reading.errors
    found.check()
    plan, legacy = only_explore_when_asked(reading.entries, params.get("explore") is True)
    said: list[str] = []
    if legacy:
        said.append("菜谱清单里有旧版「只解锁」的条目，新版只在工作台「自动探索」页签里探索，已去掉："
                    + "、".join(legacy[:10]))
    if reading.unknown:
        said.append("菜谱清单里这些名字不是菜谱，已忽略：" + "、".join(reading.unknown[:10]))
    said += [*found.notes, *reading.notes][:MAX_LINES]
    if not plan and not _is_empty(raw):
        # A list was given and none of it can be cooked: never cook the selected dish instead.
        raise RequestRefused(*said, "菜谱清单里没有能做的菜，没有做菜。"
                             + ("请在任务选项里重新选菜。" if legacy else "请检查清单里的菜名。"))
    return plan or None, said


def _is_empty(raw: Any) -> bool:
    """No list at all (``None``, blank text, ``[]``): the selected dish is cooked instead. A list
    whose entries cannot be cooked is not empty."""
    return raw is None or (isinstance(raw, str) and not raw.strip()) or (isinstance(raw, list) and not raw)


def _is_left_out(item: Any) -> bool:
    """An explicit zero in the editor. Legacy numeric 0 still means until exhausted."""
    return isinstance(item, Mapping) and isinstance(item.get("recipe"), str) and bool(item.get("portions") == "skip")


def parse_plan(raw: Any, recipes: Recipes, default_portions: int, limits: Limits = Limits(),
               groups: Groups | None = None) -> PlanReading:
    """The plan in any of its formats. ``limits`` may rule out an ingredient that a slot chose by a group;
    ``groups`` are the ingredient groups its slots may name."""
    reading = PlanReading()
    raw = option_value(raw)
    rows: list[_Row] = []
    if raw is UNREADABLE or isinstance(raw, Mapping):
        reading.notes.append("菜谱清单的内容读不出来，已忽略")
    elif isinstance(raw, list):
        rows = _listed_rows(raw, default_portions, reading.errors)
    elif isinstance(raw, str):
        rows = _typed_rows(raw, recipes, default_portions, reading.notes)
    if len(rows) > MAX_PLAN:
        reading.notes.append(f"菜谱清单最多 {MAX_PLAN} 道菜，后面的 {len(rows) - MAX_PLAN} 项已忽略")
    reader = _SlotReader(recipes, limits, groups or Groups(recipes.materials, recipes.tags), reading.notes)
    for row in rows[:MAX_PLAN]:
        name = recipes.resolve(row.asked.recipe)
        if name is None:
            reading.unknown.append(row.written)
        elif any(entry.recipe == name for entry in reading.entries):
            reading.notes.append(f"菜谱清单里「{name}」出现了不止一次，只按第一次写的做，「{row.written}」已忽略")
        else:
            slots = reader.read(name, row.slots)
            reading.entries.append(replace(row.asked, recipe=name, choices=slots.chosen, unknown=slots.unknown,
                                           blocked=slots.blocked))
    return reading


def only_explore_when_asked(plan: Sequence[PlanEntry], explore: bool) -> tuple[list[PlanEntry], list[str]]:
    """The entries to run, and the dishes left out. Entries marked to explore run as such only in
    a run started to explore (the workbench's 自动探索 tab); elsewhere they are old 「只解锁」 ones:
    left out with 0 portions, cooked without exploring with portions."""
    if explore:
        return list(plan), []
    kept = [replace(entry, unlock=False) for entry in plan if not (entry.unlock and entry.portions <= 0)]
    return kept, [entry.recipe for entry in plan if entry.unlock and entry.portions <= 0]


# ── the two formats ─────────────────────────────────────────────────────

def _listed_rows(raw: Sequence[Any], default_portions: int, errors: list[str]) -> list[_Row]:
    rows: list[_Row] = []
    for item in raw:
        if not isinstance(item, Mapping) or not isinstance(item.get("recipe"), str) or _is_left_out(item):
            continue
        recipe, count, unlock = str(item["recipe"]), item.get("portions"), item.get("target") == "unlock"
        try:
            refuse_unknown(item, ITEM)
        except ValueError as error:
            errors.append(f"菜谱清单里「{recipe}」{error}")
        portions = 0 if count == -1 and not unlock else read_portions(count, default_portions)
        if portions is None:
            errors.append(f"菜谱清单里「{recipe}」的份数「{count}」不是 0 或正整数，也不是表示用完为止的 -1")
        else:
            rows.append(_Row(PlanEntry(recipe, portions, unlock=unlock), item.get("materials"), recipe))
    return rows


_ITEM = re.compile(r"(?P<name>.+?)\s*(?:[*×xX]\s*)?(?P<count>\d{1,3})\s*(?:份)?")
_OPEN, _CLOSE = "（([【{", "）)]】}"


def _typed_rows(raw: str, recipes: Recipes, default_portions: int, notes: list[str]) -> list[_Row]:
    rows: list[_Row] = []
    for head, inner, closed in (item for line in raw.splitlines() for item in _line_items(line)):
        written = head + (f"（{inner}" + ("）" if closed else "") if inner is not None else "")
        match = _ITEM.fullmatch(head)
        if match and recipes.resolve(match["name"]) is not None:
            rows.append(_Row(PlanEntry(match["name"], min(MAX_PORTIONS, int(match["count"]))), inner, written))
        else:
            rows.append(_Row(PlanEntry(head, default_portions), inner, written))
        if not closed:
            notes.append(f"菜谱清单里「{written}」少了右括号，括号后面到行尾都当成了食材")
    return rows


def _line_items(line: str) -> list[tuple[str, str | None, bool]]:
    """One line's items as (dish and portions, what its brackets hold or None, brackets closed).
    Separators inside brackets belong to the ingredients; the end of the line ends an item."""
    items: list[tuple[str, str | None, bool]] = []
    head, inner, depth = "", None, 0
    for char in line:
        if depth:
            depth += (char in _OPEN) - (char in _CLOSE)
            inner = (inner or "") + (char if depth else "")
        elif char in _OPEN:
            depth = 1
            inner = "" if inner is None else inner + "，"  # a second pair of brackets adds to the first
        elif char in ",，、;；":
            items.append((head.strip(), inner, True))
            head, inner = "", None
        else:
            head += char
    items.append((head.strip(), inner, not depth))
    return [item for item in items if item[0] or item[1] is not None]


# ── the slots of one dish ───────────────────────────────────────────────

_SLOT_ITEM = re.compile(r"(?:第\s*)?(?P<slot>\d{1,2})\s*(?:格|号|號)?\s*[:：=＝]\s*(?P<name>.*)")
_AUTO_WORDS = {"自动", "自動", "auto", "游戏", "遊戲"}


def _is_auto(word: str) -> bool:
    """``自动`` (or a dash, or nothing after a slot number): leave the slot to the game."""
    return not word or word.casefold() in _AUTO_WORDS or set(word) <= set("-－_")


class _NotPlaced(Exception):
    """An item in the brackets that goes into no slot. The text says why."""


class _SlotReader:
    """What a plan chose for the slots of a dish. A slot it chose nothing for is the game's to fill.
    What is left out goes to ``notes``."""

    def __init__(self, recipes: Recipes, limits: Limits, groups: Groups, notes: list[str]):
        self._recipes = recipes
        self._limits = limits
        self._groups = groups
        self._notes = notes

    def read(self, recipe: str, written: Any) -> SlotPicks:
        """``written`` is what the row says of the slots, in either format (``_Row.slots``)."""
        if isinstance(written, str):
            return SlotPicks(self._typed(recipe, written))
        return self._listed(recipe, written) if isinstance(written, list) else SlotPicks()

    def _listed(self, recipe: str, materials: Sequence[Any]) -> SlotPicks:
        """From the workbench's material ids and ingredient groups (a slot's one, or a list of
        those it may use)."""
        chosen: list[SlotPick] = []
        unknown: list[int] = []
        blocked: list[int] = []
        for index, (accepts, material) in enumerate(zip(self._recipes.slots.get(recipe, []), materials)):
            items = slot_items(material)

            def say(text: str, index: int = index) -> None:
                self._notes.append(f"「{recipe}」第 {index + 1} 格{text}")

            picked = self._picked(items, accepts, say)
            if not picked:
                if not all(is_group(item) for item in items):  # what became of a group is said already
                    unknown.append(index)
                continue
            allowed = self._allowed(picked, say)
            if allowed:
                chosen.append(SlotPick(index, tuple(allowed), tuple((name, stars) for name, stars in allowed.items() if stars is not None)))
            else:
                blocked.append(index)
        return SlotPicks(tuple(chosen), tuple(unknown), tuple(blocked))

    def _picked(self, items: Sequence[Any], accepts: Sequence[str],
                say: Callable[[str], None]) -> dict[str, int | None]:
        """The ingredients one slot's ``items`` (material ids and groups) come to, in order, with
        the most stars to use of each (None: the task's range). An ingredient named twice goes by
        the looser of the two. ``say`` takes what was left out."""
        picked: dict[str, int | None] = {}
        unknown = 0
        gone: list[str] = []
        for item in dict.fromkeys(str(item) for item in items):
            members = self._groups.members(item) if is_group(item) else {self._recipes.materials.get(item, ""): None}
            fitting = {name: stars for name, stars in (members or {}).items() if name in accepts}
            for name, stars in fitting.items():
                stars = stars if name in self._recipes.starred else None
                known = picked.get(name, stars)
                picked[name] = None if stars is None or known is None else max(stars, known)
            if fitting:
                continue
            if not is_group(item):
                unknown += 1
            else:
                gone.append("选的食材组已经删除" if members is None else "选的食材组里没有能放进这一格的食材")
        for why in gone:
            say(f"{why}，不用它" if picked else f"{why}，这一格按没选食材处理")
        if unknown and picked:
            say(f"选的食材有 {unknown} 种暂时认不出，只在其余 {len(picked)} 种里选")
        return picked

    def _allowed(self, picked: Mapping[str, int | None], say: Callable[[str], None]) -> dict[str, int | None]:
        """``picked`` without those a group's star limit and the reserve together rule out."""
        allowed = dict(picked)
        for name, stars in picked.items():
            if stars is not None and (why := self._limits.rules_out(name, stars)):
                say(f"不用「{name}」：{why}")
                del allowed[name]
        return allowed

    def _typed(self, recipe: str, text: str) -> tuple[SlotPick, ...]:
        """From the ingredients written in brackets. Items with a slot number (``2:鲑鱼``) are placed
        first; then each name goes to the first slot from the top not chosen yet that accepts it, and
        ``自动`` keeps the next such slot for the game."""
        items = [item.strip() for item in re.split(r"[,，、;；/／|]+", text) if item.strip()]
        slots = self._recipes.slots.get(recipe, [])
        if items and not slots:
            self._notes.append(f"「{recipe}」没有槽位资料，括号里的食材已忽略")
            return ()
        taken: dict[int, str | None] = {}  # slot → ingredient, None for the game's choice
        pinned = [(item, _SLOT_ITEM.fullmatch(item)) for item in items]
        for item, pin in sorted(pinned, key=lambda pair: pair[1] is None):
            try:
                index, name = self._place(item, pin, slots, taken)
            except _NotPlaced as why:
                self._notes.append(f"「{recipe}」{why}")
            else:
                taken[index] = name
        return tuple(SlotPick(index, (name,)) for index, name in sorted(taken.items()) if name is not None)

    def _place(self, item: str, pin: re.Match[str] | None, slots: Sequence[Sequence[str]],
               taken: Mapping[int, str | None]) -> tuple[int, str | None]:
        """The slot ``item`` goes into and its ingredient (None: the game's choice)."""
        word = (pin["name"] if pin else item).strip()
        name = None if _is_auto(word) else self._recipes.ingredient(word)
        if name is None and not _is_auto(word):
            raise _NotPlaced(f"括号里的「{item}」不是食材名，已忽略")
        if pin is None:
            return _next_slot(item, name, slots, taken), name
        index = int(pin["slot"]) - 1
        if not 0 <= index < len(slots):
            raise _NotPlaced(f"只有 {len(slots)} 个槽位，括号里的「{item}」已忽略")
        if index in taken:
            raise _NotPlaced(f"第 {index + 1} 格指定了不止一次，括号里的「{item}」已忽略")
        if name is not None and name not in slots[index]:
            raise _NotPlaced(f"第 {index + 1} 格放不了「{name}」，已忽略")
        return index, name


def _next_slot(item: str, name: str | None, slots: Sequence[Sequence[str]], taken: Mapping[int, str | None]) -> int:
    """The first slot from the top not chosen yet that takes ``name`` (None: any)."""
    fitting = [index for index, accepts in enumerate(slots) if name is None or name in accepts]
    left = next((index for index in fitting if index not in taken), None)
    if left is not None:
        return left
    why = "的槽位都已经指定了" if name is None else (
        f"能放「{name}」的槽位都已经指定了" if fitting else f"没有能放「{name}」的槽位")
    raise _NotPlaced(f"{why}，括号里的「{item}」已忽略")
