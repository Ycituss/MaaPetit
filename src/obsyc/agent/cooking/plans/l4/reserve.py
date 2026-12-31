"""单独保留 as the task option and the workbench set it: reading what to leave of each ingredient (``limits.Reserve``).

A reserve is set per ingredient and star level, ``{material id: {"stars": [1], "keep": {"1": 4,
"3": 6}}}``: the slots chosen for it use only the star levels in ``stars`` (the task's 默认可用星级
when left out), and leave at least ``keep`` units of each level (a level left out keeps none, -1
keeps all of it). A material without star levels keeps its units under ``"0"`` and has no
``stars``. A level may give what it holds beyond its reserve; the ingredient, the sum over the
levels it may use (``limits``). A row for a whole kind of ingredients (``all_fish``, see
``cooking.catalog.IngredientKind``) sets the least to keep of each of them, per star level only. The old
format, ``{material id: n}`` for every level together, is still read and kept as it was, and so is
plain text (``鲑鱼*5，香菇*3``).

A reserve that cannot be read, in whole or (as text) in part, ends the task before anything is
cooked (``read_settings``), and so does a value that is there but wrong: a count that is not a whole
number of 0 or more, a star level the ingredient does not have, an empty star range.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
import re
from typing import Any

from obsyc.agent.cooking.catalog import IngredientKind
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.units import NO_STARS, STAR_LEVELS

from obsyc.agent.cooking.plans.l4.limits import KEEP_ALL, NO_RESERVE, Limits, Reserve, higher_keep
from obsyc.agent.cooking.plans.l4.options import (
    MAX_LINES,
    MAX_PORTIONS,
    UNREADABLE,
    Findings,
    OptionError,
    RequestRefused,
    Settings,
    option_value,
    read_count,
    settings_from,
)
from obsyc.agent.cooking.plans.l4.plan import PlanEntry

_KEEP_ITEM = re.compile(r"(?P<name>.+?)\s*(?:[*×xX:：=＝]\s*)?(?P<count>\d+)\s*(?:个|個)?")


def _keep_count(value: Any) -> int | None:
    """Units to keep: 0 to ``MAX_PORTIONS``; None for a value that is not a whole number of 0 or more."""
    count = read_count(value)
    return None if count is None else min(MAX_PORTIONS, count)


def _is_level(value: Any, levels: Sequence[int]) -> bool:
    """``value`` is one of the star levels ``levels`` (an int, not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value in levels


def _star_range(where: str, stars: Any, levels: Sequence[int]) -> tuple[int, ...] | None:
    if stars is None:
        return None
    if levels == (NO_STARS,):
        raise OptionError(f"{where}没有星级，不能设星级范围")
    if not isinstance(stars, (list, tuple)) or not stars or any(not _is_level(level, STAR_LEVELS) for level in stars):
        raise OptionError(f"{where}的星级范围「{stars}」不对，要从 1★、2★、3★ 里选至少一个")
    return tuple(sorted(set(stars)))


def _kept_levels(where: str, kept: Any, levels: Sequence[int]) -> tuple[int, int, int, int]:
    """``Reserve.keep`` from counts by star level, which has to be one of ``levels``."""
    if not isinstance(kept, Mapping):
        raise OptionError(f"{where}的「keep」不是按星级填的个数")
    keep = [0, 0, 0, 0]
    for key, raw in kept.items():
        level = int(key) if isinstance(key, str) and key.strip().isdecimal() else key
        if not _is_level(level, levels):
            raise OptionError(f"{where}的星级「{key}」不对，" + (
                "没有星级的食材只用「0」" if levels == (NO_STARS,) else "只能是 " + "、".join(map(str, levels))))
        count = KEEP_ALL if raw in (KEEP_ALL, "-1") else _keep_count(raw)
        if count is None:
            raise OptionError(f"{where}{f'{level}★ ' if level else ''}的数量「{raw}」不是 -1、0 或正整数")
        keep[level] = higher_keep(keep[level], count)
    return keep[0], keep[1], keep[2], keep[3]


def _one_reserve(where: str, value: Any, levels: Sequence[int]) -> Reserve:
    """The reserve of an ingredient that has the star ``levels``: per star level, or the old format (a
    count of every level together). Raises ``OptionError`` for a value that is there but wrong."""
    if not isinstance(value, Mapping):
        count = _keep_count(value)
        if count is None:
            raise OptionError(f"{where}的数量「{value}」不是 0 或正整数")
        return Reserve(total=count)
    unknown = [str(key) for key in value if key not in ("stars", "keep")]
    if unknown:
        # A misspelt key would leave the ingredient unkept: refuse it (review of #955).
        raise OptionError(f"{where}里有认不出的设置「{'、'.join(unknown[:3])}」，只能是 stars 和 keep")
    stars = _star_range(where, value.get("stars"), levels)
    kept = value.get("keep")
    return Reserve(_kept_levels(where, {} if kept is None else kept, levels), stars)


def _whole_kind(kind: IngredientKind, value: Any, recipes: Recipes) -> dict[str, Reserve]:
    """What a row for a whole kind leaves of each of its ingredients, at the star levels that one has."""
    if not isinstance(value, Mapping) or "stars" in value:
        raise OptionError(f"{kind.name}只能按星级设置保留数量")
    names = recipes.of_kind(kind)
    between_them = tuple(sorted({level for name in names for level in recipes.levels(name)}))
    return _for_each(names, _one_reserve(f"单独保留里「{kind.name}」", value, between_them).keep, recipes)


def _for_each(names: Iterable[str], keep: tuple[int, int, int, int], recipes: Recipes) -> dict[str, Reserve]:
    """What ``keep`` leaves of each of these: of one without star levels only what it says for level 0."""
    plain, one, two, three = keep
    return {name: Reserve((plain, 0, 0, 0) if recipes.levels(name) == (NO_STARS,) else (0, one, two, three)) for name in names}


def keep_of_each(names: Iterable[str], count: int, recipes: Recipes) -> dict[str, Reserve]:
    """``count`` units of every star level of each of these ingredients stay."""
    return _for_each(names, (count, count, count, count), recipes) if count else {}


def _listed(raw: Mapping[Any, Any], recipes: Recipes, notes: list[str], errors: list[str]) -> dict[str, Reserve]:
    """The reserve as a mapping by material id."""
    keep: dict[str, Reserve] = {}
    kinds: list[dict[str, Reserve]] = []
    unknown = 0
    for key, value in raw.items():
        name = recipes.materials.get(str(key)) or recipes.ingredient(str(key))
        try:
            if key in recipes.kinds:
                kinds.append(_whole_kind(recipes.kinds[key], value, recipes))
            elif name is None:
                unknown += 1
            else:
                _add(keep, name, _one_reserve(f"单独保留里「{name}」", value, recipes.levels(name)))
        except OptionError as error:
            errors.append(str(error))
    for name, least in (row for kind in kinds for row in kind.items()):
        _add(keep, name, least)
    if unknown:
        notes.append(f"单独保留里有 {unknown} 种食材认不出，已忽略")
    return keep


def _add(keep: dict[str, Reserve], name: str, reserve: Reserve) -> None:
    if not reserve.empty:
        keep[name] = keep.get(name, NO_RESERVE).with_minimum(reserve)


def _typed(raw: str, recipes: Recipes, notes: list[str]) -> dict[str, Reserve]:
    """The reserve as plain text, in the old format."""
    keep: dict[str, Reserve] = {}
    for part in filter(None, (part.strip() for part in re.split(r"[,，、;；\n]+", raw))):
        match = _KEEP_ITEM.fullmatch(part)
        name = recipes.ingredient(match["name"]) if match else None
        if name is None and recipes.ingredient(part) is not None:
            notes.append(f"单独保留里的「{part}」没写保留几个，已忽略")
        elif name is None or match is None:
            notes.append(f"单独保留里的「{part}」认不出是哪种食材，已忽略")
        else:
            _add(keep, name, Reserve(total=_keep_count(match["count"]) or 0))
    return keep


def parse_reserve(raw: Any, recipes: Recipes, *,
                  errors: list[str] | None = None) -> tuple[dict[str, Reserve], list[str]]:
    """What to leave of each ingredient, by name: from the workbench or the task option (a
    mapping by material id, the option as JSON text), or plain text in the old format. A reserve
    with nothing to honour (counts of 0, no star range) is left out. Returns them and a note for
    each item left out, user-facing. A known ingredient whose value is there but wrong is named in
    ``errors`` (in the notes when not given): the task must not run with it."""
    notes: list[str] = []
    raw = option_value(raw)
    if raw is UNREADABLE or isinstance(raw, list):
        notes.append("「单独保留」的内容读不出来，已忽略")
    elif isinstance(raw, Mapping):
        return _listed(raw, recipes, notes, errors if errors is not None else notes), notes
    elif isinstance(raw, str):
        return _typed(raw, recipes, notes), notes
    return {}, notes


def read_settings(params: Mapping[str, Any], recipes: Recipes, found: Findings) -> Settings:
    """All of the task's settings, the reserve with them: nothing is cooked without it. Raises
    ``RequestRefused`` rather than use up an ingredient that may be meant to be kept."""
    settings = settings_from(params, found.errors)
    raw = option_value(params.get("reserve"))
    if raw is UNREADABLE or not (raw is None or isinstance(raw, (str, Mapping))):
        raise RequestRefused("「单独保留」的内容读不出来，没有做菜。请在任务选项里清空「单独保留」后重新添加。")
    keep, notes = parse_reserve(raw, recipes, errors=found.errors)
    if isinstance(raw, str) and notes:
        raise RequestRefused(*notes[:MAX_LINES], "「单独保留」里有读不出的内容，为免用掉要保留的食材，没有做菜。")
    found.notes += notes
    return replace(settings, limits=replace(settings.limits, keep=keep))


def _alike(keep: Mapping[str, Reserve]) -> str:
    """Every reserve in words, the ingredients with the same one together."""
    names: dict[Reserve, list[str]] = {}
    for name, reserve in keep.items():
        names.setdefault(reserve, []).append(name)
    return "；".join("、".join(alike[:5]) + (f"等 {len(alike)} 种" if len(alike) > 5 else "") + f"：{reserve.describe()}"
                    for reserve, alike in names.items())


def _quoted(names: Sequence[str]) -> str:
    return "、".join(f"「{name}」" for name in names[:10])


def log_reserve(log: Callable[[str], None], limits: Limits, plan: Iterable[PlanEntry] | None) -> None:
    """Say which reserves apply, star level by star level, and what becomes of a slot that is left to the game. ``plan``:
    None for the dish that is selected already, whose slots are all the game's. A reserve in the old format (every level
    together) is named, so it can be set again per level."""
    keep = limits.keep
    if not keep:
        return
    log(f"单独保留（指定了这种食材的槽位，以及游戏自动放了它的槽位）：{_alike(keep)}。")
    old = [name for name, reserve in keep.items() if reserve.total]
    if old:
        log(_quoted(old) + "的保留数量是旧格式（所有星级合计），照旧遵守；在编辑器里改一下就换成按星级填。")
    if plan is None:
        log("做当前选中的菜时每一格都由游戏放料，不换食材：槽位里放了要保留的食材就停下，不开火；可能用到它们的菜每轮只做 1 份，"
            "看清放进去的是什么再开火。要在保留之外接着用，请按菜谱清单做。")
        return
    chosen = {name for entry in plan for choice in entry.choices for name in choice.names}
    loose = [name for name in keep if name not in chosen]
    if loose:
        log(_quoted(loose) + "没有在清单里指定给槽位：游戏自动放它时接管那一格按保留放料；"
                             "能放它的格子里放了别的食材时，按库存记录限制份数，免得游戏拿它补。")
