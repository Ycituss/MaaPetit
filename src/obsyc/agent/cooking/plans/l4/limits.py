"""What a run may use of each ingredient, and why no more: the range of qualities and stars, what the player keeps back (单独保留), and the
star limit that an ingredient group sets for a slot.

Every reason there is stands here, with its arithmetic and its words, and nowhere else. Whoever makes a dish is handed ``Limits`` as
``Allowances`` and only asks them, and what stands below him the ``Allowance`` of an ingredient (``cooking.stock.allowance``), so none of
them changes when a reason is added.

A reserve (``Reserve``) is set per star level: at least so many 1★, 2★ and 3★ units stay, and the slots chosen for the ingredient may
be held to some star levels of their own. A star level may give what its stock holds beyond its reserve, and the ingredient the sum
over the levels it may use. The old format keeps a number of every star level together and is still read. The client counts the same
way (``records/cookingPlan/cookingPlanStock.ts``); both read ``tests/fixtures/stock_cases.json``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

from obsyc.agent.cooking.stock.allowance import Pool, PoolKey, Stock
from obsyc.agent.cooking.stock.units import NO_STARS, STAR_LEVELS, Stack, StackKey

KEEP_ALL = -1


def higher_keep(left: int, right: int) -> int:
    """KEEP_ALL outranks any finite reserve."""
    return KEEP_ALL if KEEP_ALL in (left, right) else max(left, right)


@dataclass(frozen=True)
class Reserve:
    """What to leave of one ingredient, and the star levels its chosen slots may use.

    ``keep`` gives the units to leave of each star level, indexed 0 to 3 (0 is a material without
    star levels). ``stars`` are the star levels its chosen slots may use; None leaves that to the
    task's 默认可用星级. ``total`` is the old format: units to leave of every star level and
    quality together. It can coexist with a per-level minimum from the all-fish rule."""

    keep: tuple[int, int, int, int] = (0, 0, 0, 0)
    stars: tuple[int, ...] | None = None
    total: int = 0

    def with_minimum(self, minimum: Reserve) -> Reserve:
        """Intersect legacy ranges and keep the larger minimum at each level and overall."""
        def higher(level: int) -> int:
            return higher_keep(self.kept(level), minimum.kept(level))

        stars = self.stars
        if stars is None:
            stars = minimum.stars
        elif minimum.stars is not None:
            stars = tuple(level for level in stars if level in minimum.stars)
        return Reserve((higher(0), higher(1), higher(2), higher(3)), stars, max(self.total, minimum.total))

    @property
    def by_star(self) -> bool:
        """Set per star level (the current format): a star range of its own or a level's reserve."""
        return self.stars is not None or any(self.keep)

    @property
    def empty(self) -> bool:
        """Nothing to honour: no reserve and no star range of its own."""
        return not self.by_star and self.total <= 0

    def allows(self, stars: int, max_stars: int = 3) -> bool:
        """A stack showing ``stars`` may go into a slot chosen for the ingredient. Without settings
        per star level the task's range (``max_stars``) decides, and a stack showing no stars
        always may, as before. With them, the ingredient's own range decides (the task's when it
        has none), and a stack showing no stars may only when no star level has a reserve: its
        level cannot be told, so it could be one meant to be kept."""
        if self.kept(stars) == KEEP_ALL:
            return False
        if not self.by_star:
            return stars <= max_stars
        if stars == NO_STARS:
            return self.stars is None and not any(self.keep[1:])
        return stars in self.stars if self.stars is not None else stars <= max_stars

    def capped(self, stars: int) -> Reserve:
        """Also held to ``stars`` stars and fewer, within a star range of its own. Only for a
        material with star levels, and not for the old format, which knows no levels."""
        levels = STAR_LEVELS if self.stars is None else self.stars
        return replace(self, stars=tuple(level for level in levels if level <= stars))

    def kept(self, stars: int) -> int:
        """Units to leave of star level ``stars``."""
        return self.keep[stars] if 0 <= stars < len(self.keep) else 0

    def describe(self) -> str:
        """For the log, e.g. ``只用 1★，1★ 留 4 个``; "" when there is nothing to honour."""
        if not self.by_star:
            return f"所有星级合计留 {self.total} 个" if self.total > 0 else ""
        parts = []
        if self.stars is not None:
            parts.append(_only(self.stars))
        if self.total:
            parts.append(f"所有星级合计留 {self.total} 个")
        kept = [(f"{stars}★ " if stars else "") + ("全部保留" if count == KEEP_ALL else f"留 {count} 个")
                for stars, count in enumerate(self.keep) if count]
        if kept:
            parts.append("、".join(kept))
        return "，".join(parts)


NO_RESERVE = Reserve()


@dataclass(frozen=True)
class Limit:
    """What may be used of one ingredient (an ``Allowance``): stacks up to ``max_rank`` and, unless the reserve has a star
    range of its own, up to ``max_stars``, less what the reserve leaves of them. ``by_counted``: a stack whose count does not
    read is left alone, and the others are gone by, if there are any; without it one such stack in range keeps the whole
    ingredient from being used."""

    name: str
    reserve: Reserve = NO_RESERVE
    max_rank: int = 3
    max_stars: int = 3
    by_counted: bool = False

    def __str__(self) -> str:
        """What was asked of the ingredient, for the log; "" for nothing."""
        return self.reserve.describe()

    @property
    def open(self) -> bool:
        return self.reserve.empty

    @property
    def keeps(self) -> bool:
        return self.reserve.total > 0 or any(self.reserve.keep)

    @property
    def scope(self) -> str:
        return "品质范围" if self.max_stars >= 3 and self.reserve.stars is None else "品质和星级范围"

    def takes(self, stack: StackKey) -> bool:
        return stack.rank <= self.max_rank and self.reserve.allows(stack.stars, self.max_stars)

    def pool(self, stack: StackKey) -> PoolKey:
        return stack.stars if self.reserve.by_star else None

    def of(self, stacks: Sequence[Stack]) -> Stock:
        """A reserve counts every stack of what it covers, those outside the range too, so all their counts must read; a stack
        the survey missed only lowers the total, never raises what may be used. Per star level each level is a pool of its own:
        it may give what it holds in range, but no more than its stock less its reserve; the old format pools every level.
        ``problem`` is set when no stack is in range (``out_of_range``), a count in range does not read (``unreadable``), or
        one a reserve needs does not (``reserve_unreadable``, with the units in range still counted and the pool without its
        total)."""
        name, reserve = self.name, self.reserve
        allowed = tuple(sorted((stack for stack in stacks if self.takes(stack.key)), key=lambda stack: (stack.key.stars, stack.key.rank)))
        if not allowed:
            return Stock((), 0, None, 0, "out_of_range", why=f"「{name}」只有超出{self.scope}的")
        if self.by_counted and any(stack.count is not None for stack in allowed):
            stacks, allowed = [stack for stack in stacks if stack.count is not None], tuple(stack for stack in allowed if stack.count is not None)
        if any(stack.count is None for stack in allowed):
            return Stock(allowed, 0, None, 0, "unreadable", why=f"读不清「{name}」的库存数量")
        in_range = _units(allowed)

        def unread(pools: Sequence[Pool], usable: int) -> Stock:
            """A count that the reserve of the last of ``pools`` needs did not read."""
            level = f"{pools[-1].stars}★ " if pools[-1].stars else ""
            return Stock(allowed, in_range, None, usable, "reserve_unreadable", tuple(pools),
                         f"读不清「{name}」{level}每一格的库存数量，无法核对{'这一级' if level else ''}要保留的 {pools[-1].keep} 个")

        if not reserve.by_star:
            pool = _pool(None, allowed, stacks, reserve.total)
            if pool is None:
                return unread([Pool(None, in_range, None, reserve.total, in_range)], in_range)
            return Stock(allowed, in_range, pool.total, pool.usable, None, (pool,))
        pools: list[Pool] = []
        for level in sorted({stack.key.stars for stack in allowed}):
            mine, keep = _level(allowed, level), reserve.kept(level)
            pool = _pool(level, mine, _level(stacks, level), keep)
            if pool is None:
                return unread([*pools, Pool(level, _units(mine), None, keep, 0)], in_range)
            pools.append(pool)
        if reserve.total:
            # Enforce the legacy total as well as the per-level minimum, spending lower levels first.
            overall = _pool(None, allowed, stacks, reserve.total)
            if overall is None:
                return unread([Pool(None, in_range, None, reserve.total, 0)], 0)
            remaining = overall.usable
            for index, pool in enumerate(pools):
                pools[index] = replace(pool, usable=min(pool.usable, remaining))
                remaining -= pools[index].usable
        return Stock(allowed, in_range, None, sum(pool.usable for pool in pools), None, tuple(pools))

    def held(self, stock: Stock) -> str:
        """Per star level, e.g. ``只用 1★：1★ 共 207 个、留 300 个、可用 0 个``; the old format as every level together."""
        if not any(pool.total is not None and pool.usable < pool.in_range for pool in stock.pools):
            return ""  # there are just no more
        if not self.reserve.by_star:
            return f"共 {stock.total} 个，要保留 {self.reserve.total} 个"
        levels = "；".join(map(_told, stock.pools))
        return levels if self.reserve.stars is None else f"{_only(self.reserve.stars)}：{levels}"

    def levels(self) -> tuple[int, ...]:
        return tuple(stars for stars in (NO_STARS, *STAR_LEVELS) if self.reserve.allows(stars, self.max_stars))

    def only(self, levels: tuple[int, ...]) -> Limit:
        return replace(self, reserve=replace(self.reserve, stars=levels))


@dataclass(frozen=True)
class Limits:
    """What a run may use of each ingredient: the player's settings. ``keep`` is what to leave, by name, ``max_rank`` the 食材品质范围
    and ``max_stars`` the 默认可用星级, which binds only the ingredients that are chosen for a slot or a tray. ``by_counted`` is for a
    run that goes on with what did read (``Limit``)."""

    keep: Mapping[str, Reserve] = field(default_factory=dict)
    max_rank: int = 1
    max_stars: int = 3
    by_counted: bool = False

    def of(self, name: str, stars: int | None = None) -> Limit:
        """What may be used of an ingredient; ``stars``: the most stars that an ingredient group allows for this slot."""
        reserve = self.keep.get(name, NO_RESERVE)
        return Limit(name, reserve if stars is None else reserve.capped(stars), self.max_rank, self.max_stars, self.by_counted)

    @property
    def kept(self) -> tuple[str, ...]:
        """The ingredients that something was asked of: the game must not put one into a slot by itself."""
        return tuple(name for name in self.keep if not self.of(name).open)

    def rules_out(self, name: str, stars: int) -> str:
        """Why an ingredient cannot be held to a group's ``stars`` as well: "" when it can."""
        reserve = self.keep.get(name, NO_RESERVE)
        if reserve.total > 0:
            return "它的保留数量是旧格式，不能再限星级，在保留数量里改一下就行"
        if not reserve.capped(stars).stars:
            return f"食材组限 {stars}★ 及以下，和保留数量里设的星级范围没有重合"
        return ""


# ── the arithmetic ──────────────────────────────────────────────────────

def _units(stacks: Collection[Stack]) -> int:
    return sum(stack.count or 0 for stack in stacks)


def _level(stacks: Sequence[Stack], stars: int) -> list[Stack]:
    return [stack for stack in stacks if stack.key.stars == stars]


def _pool(stars: PoolKey, allowed: Collection[Stack], every: Collection[Stack], keep: int) -> Pool | None:
    """The pool of ``allowed`` stacks, with the reserve taken off ``every`` stack of it; None when
    a count the reserve needs does not read."""
    in_range = _units(allowed)
    if keep <= 0:
        return Pool(stars, in_range, None, 0, in_range)
    if any(stack.count is None for stack in every):
        return None
    total = _units(every)
    return Pool(stars, in_range, total, keep, max(0, min(in_range, total - keep)))


# ── the words ───────────────────────────────────────────────────────────

def _only(levels: Sequence[int]) -> str:
    return "只用 " + "、".join(f"{stars}★" for stars in levels)


def _told(pool: Pool) -> str:
    """E.g. ``1★ 共 10 个、留 4 个、可用 6 个``."""
    level = f"{pool.stars}★ " if pool.stars else ""
    if pool.keep > 0 and pool.total is not None:
        return f"{level}共 {pool.total} 个、留 {pool.keep} 个、可用 {pool.usable} 个"
    return f"{level}可用 {pool.usable} 个"
