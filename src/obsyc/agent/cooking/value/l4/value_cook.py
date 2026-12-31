"""性价比做饭: cook the selected dish from the ingredients whose sale price rounds up the most (#1001).

A dish at 完美 sells for the sum of its ingredients' resale prices × 1.2, rounded for each dish. Which
ingredients go together therefore decides up to 0.4 more or less a dish; ``value_plan`` has the arithmetic.
The task reads what the bag holds of everything the dish's slots take (each tab of the slot list once),
then cooks one combination after the other, the best rounding first and never one ingredient in two slots,
until none is left that adds as much as 凑整要求 asks for or the portions are made.

What may be used: the qualities of 食材品质范围 and the star levels of 可用星级, less what 每种食材保留几个
keeps of each ingredient at each star level. Fruit, vegetables, fish and flowers each are open up to
a tier (水果放开到 and the like, ``allowed``): the harder ones to come by stay in the bag. Every slot
is a chosen one, and the stove cooks as it does for 自动做菜 (``cooking.stove.l4.stove``): a slot is filled
through its list, and nothing is cooked while one shows another ingredient than the chosen one, a quality out
of range or a batch that does not read.

The stock is one reading, less what the rounds since used. It can only be short of what is there
(a stack in a slot can hide its stars, a count may not read), so the lists are read once more
before the task says that nothing is left. A stack that is not counted is not forgotten: the game may
refill a slot from it (``Pantry.read``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from obsyc.agent import telemetry
from obsyc.agent.cooking.catalog import Material, Tier, load_catalog, load_tiers
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.cooker import NotCooked
from obsyc.agent.cooking.dish.l4.endings import NO_PAIR, outcome, stop_text
from obsyc.agent.cooking.recipe_facts import LISTED, Recipes
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.ledger import Survey
from obsyc.agent.cooking.stock.units import QUALITIES, QUALITY_NAMES, Stack, StackKey
from obsyc.agent.cooking.stove.l3.cook import CookOrder, CookRun
from obsyc.agent.cooking.stove.l4.choices import slot_choice
from obsyc.agent.cooking.stove.l4.stove import PERFECT, Stove
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.layers.l3.coverage import Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_params import refuse_unknown
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.plans.l4.limits import Limit, Limits
from obsyc.agent.cooking.plans.l4.options import RequestRefused, Settings, read_count, settings_from
from obsyc.agent.cooking.plans.l4.places import KitchenParts
from obsyc.agent.cooking.plans.l4.reserve import keep_of_each
from obsyc.agent.cooking.value.l4.value_plan import Combo, Unit, best, only_choice, schedule, signed

TASK = "性价比做饭"
LEAST = {"best": 4, "good": 2, "even": 0}  # 凑整要求: the least the rounding is to add, in tenths
LOOSER = {"good": "+0.2 及以上", "even": "不少卖就做"}  # its choices below 只做 +0.4, as the option names them
# What each kind of ingredient is open to when the task does not say (a tier of ``load_tiers``).
OPEN_TO = {"fruit": "tree", "vegetable": "crop", "fish": "home", "flower": "shop"}
KIND_NAMES = {"fruit": "水果", "vegetable": "蔬菜", "fish": "鱼和海鲜", "flower": "花"}
SETTINGS = ("least", "max_portions", *OPEN_TO, "max_quality", "max_stars", "keep", "preview")
MISSES = 3  # combinations in a row the slots could not be filled with: the reading must be wrong
PLAN_LINES = 20  # combinations of the plan the log names
NAMES = 6  # ingredients of a slot the log names


# ── what is asked for ───────────────────────────────────────────────────

@dataclass(frozen=True)
class Wishes:
    """What the options ask for."""

    settings: Settings
    least: int = LEAST["best"]  # the least the rounding is to add, in tenths
    keep: int = 0  # units to leave of each ingredient at each star level
    open_to: Mapping[str, int] = field(default_factory=dict)  # the level that each kind of ingredient is open to (``Tier.level``)
    preview: bool = False  # only say what would be cooked


def asked_for(params: Mapping[str, Any]) -> Wishes:
    """Raises ``RequestRefused`` when an option is not known or its value makes no sense: nothing is done with the others then."""
    try:
        refuse_unknown(params, SETTINGS)
    except ValueError as error:
        raise RequestRefused(f"{TASK}未开始：{error}") from error
    errors: list[str] = []
    settings = settings_from(params, errors)
    least = next((tenths for wish, tenths in LEAST.items() if wish == params.get("least", "best")), None)
    if least is None:
        errors.append(f"凑整要求「{params.get('least')}」认不出")
    keep = read_count(params.get("keep", 0))
    if keep is None:
        errors.append(f"保留个数「{params.get('keep')}」不是 0 或正整数")
    open_to: dict[str, int] = {}
    for kind, tiers in load_tiers().items():
        to = params.get(kind, OPEN_TO[kind])
        open_to.update((kind, tier.level) for tier in tiers if tier.id == to)
        if kind not in open_to:
            errors.append(f"「{KIND_NAMES[kind]}放开到」的「{to}」认不出")
    if errors or least is None or keep is None:
        raise RequestRefused(*errors, "任务选项里有不合法的内容，没有做菜。请在任务选项里改正后重新运行。")
    return Wishes(settings, least, keep, open_to, params.get("preview") is True)


# ── what goes in ────────────────────────────────────────────────────────

def allowed(names: Sequence[str], tiers: Mapping[str, Tier], open_to: Mapping[str, int]) -> tuple[list[str], bool]:
    """Which of a slot's ``names`` may go in: those as easy to come by as ``open_to`` says (the
    level each kind is open to). A slot that takes none of them gets the easiest of what it does
    take, for the dish cannot be made without, and the second value is True. 肉, 蛋 and 奶 are of no
    kind: they cost five times what they sell for and only go where nothing else does."""
    ranked = [name for name in names if name in tiers]
    within = [name for name in ranked if tiers[name].level <= open_to[tiers[name].kind]]
    if within or not ranked:
        return within or list(names), False
    easiest = min(tiers[name].level for name in ranked)
    return [name for name in ranked if tiers[name].level == easiest], True


class Pantry:
    """What the bag holds for one dish: the units each slot may take (``slots``) and how many of each
    may still be used (``stock``). What may be used of an ingredient the ``limits`` say; ``open_to`` is the level each kind of
    ingredient is open to, and ``beyond`` what goes in the slots that take nothing within them.

    ``stock`` is for planning: the lists as they were read, less the portions made. The stove goes by the ledger, which forgets a list
    when a star level runs out by its numbers and has it read again."""

    def __init__(self, recipes: Recipes, materials: Mapping[str, Material], dish: str, limits: Limits, open_to: Mapping[str, int]):
        self._recipes, self._dish, self.limits = recipes, dish, limits
        self.names = [tuple(dict.fromkeys(names)) for names in recipes.slots.get(dish, ())]
        self.twice = only_choice(self.names)
        self.beyond: dict[int, list[str]] = {}
        tiers = {name: tier for steps in load_tiers().values() for tier in steps for name in tier.names}
        slots: list[tuple[Unit, ...]] = []
        for index, names in enumerate(self.names):
            within = {name: [limits.of(name).takes(StackKey(recipes.quality[name], stars, name)) for stars in recipes.levels(name)]
                      for name in names if name in materials}
            usable, forced = allowed([name for name, takes in within.items() if any(takes)], tiers, open_to)
            if forced:
                self.beyond[index] = usable
            units = []
            for name in usable:
                prices, tier = materials[name].sell_prices, tiers.get(name)
                for stars, price, takes in zip(recipes.levels(name), prices, within[name]):
                    if takes:
                        units.append(Unit(price, name, stars, tier.level if tier else 1, materials[name].buy_price or 0))
            slots.append(tuple(units))
        self.slots = tuple(slots)
        self.stock: dict[Unit, int] = {}

    def _may(self, unit: Unit) -> Limit:
        """Holds a slot to ``unit``: of the ingredient its star level alone."""
        limit = self.limits.of(unit.name)
        return limit.only((unit.stars,)) if unit.stars else limit

    def _lists(self) -> list[SlotChoice]:
        """The slots' lists, to be read with every ingredient that may go in: those with stars apart from the others."""
        lists = []
        for index, units in enumerate(self.slots):
            for starred in (True, False):
                names = list(dict.fromkeys(unit.name for unit in units if bool(unit.stars) == starred))
                if names:
                    lists.append(slot_choice(self._recipes, self._dish, index, names[0], self.limits.of(names[0]), names[1:]))
        return lists

    def read(self, stove: Stove, say: Callable[[str], None]) -> None:
        """Read the tabs of the slot list that hold the ingredients, once each. A stack whose count does not read is not used, and one in
        another colour than the ingredient's quality counts as such: it should hold something else, which the slot may not even take.
        Both stay in the reading, for the game may refill a slot from either (``stock.refill``). When a badge covers the stars of a stack
        and they could not be told, the ingredient was seen in part: what is seen of it is planned with, and its slot reads the list
        itself, once the badge is gone."""
        units, log = {unit for units in self.slots for unit in units}, stove.task.log
        readings = stove.read_stock(self._lists(), {unit.name for unit in units}, say, plain={unit.name for unit in units if not unit.stars},
                                    again=True, believe=lambda name, survey: self._in_its_colour(name, survey, log))
        shown = {name: reading.all if isinstance(reading, Whole) else reading.seen for name, reading in readings.items()}
        unread = sum(stack.count is None and stack.key.rank == self._recipes.quality[name]
                     for name, survey in shown.items() for stack in survey.stacks)
        if unread:
            log(f"有 {unread} 格食材的数量没读出来，先不用它们。")
        self.stock = {unit: sum(self._may(unit).of(shown[unit.name].stacks).levels().values())
                      for unit in units if unit.name in shown}

    def _in_its_colour(self, name: str, survey: Survey, log: Callable[[str], None]) -> Survey:
        """``survey`` without the counts of the stacks that have another colour than the quality of ``name``."""
        quality = self._recipes.quality[name]
        for key, _ in survey.stacks:
            if key.rank != quality:
                log(f"有一格认成了「{name}」，底色却是{QUALITY_NAMES[key.rank]}，和它的品质（{QUALITY_NAMES[quality]}）对不上，不用这一格。")
        return replace(survey, stacks=tuple(stack if stack.key.rank == quality else Stack(stack.key, None) for stack in survey.stacks))

    def choices(self, combo: Combo) -> list[SlotChoice]:
        """``combo`` as the ingredients chosen for the slots."""
        return [slot_choice(self._recipes, self._dish, index, unit.name, self._may(unit)) for index, unit in enumerate(combo.units)]

    def used(self, combo: Combo, portions: int, spent: Sequence[int] = ()) -> None:
        """Take ``portions`` of ``combo`` off the stock, and all of what the list had no more of (the
        slots ``spent``). The ledger counts down too, but only by what could be read
        off the slots, and that must not let the next round into what is to be left."""
        for unit in combo.units:
            self.stock[unit] = max(0, self.stock[unit] - portions)
        for index in spent:
            self.stock[combo.units[index]] = 0


# ── what came of it, and what is told ───────────────────────────────────

@dataclass
class Takings:
    """What was cooked, and what it brings in."""

    rounds: int = 0
    portions: int = 0
    worth: int = 0  # what the ingredients sell for, those from the shop what they cost
    sale: int = 0  # what the dishes sell for
    extra: int = 0  # what the rounding adds to that, in tenths
    bought: bool = False  # some of them came from the shop

    def add(self, combo: Combo, portions: int, rounds: int = 0) -> None:
        self.rounds += rounds
        self.portions += portions
        self.worth += combo.cost * portions
        self.sale += combo.sale * portions
        self.extra += combo.rounding * portions
        self.bought = self.bought or any(unit.bought for unit in combo.units)

    @property
    def gained(self) -> str:
        """What the rounding brought in. The 20% on top of the ingredients comes with 完美, whatever goes
        in, so it is not counted as a gain."""
        return signed(self.extra).removeprefix("+")

    def describe(self) -> str:
        value = "食材成本（肉、蛋、奶按买价，其余按回收价）" if self.bought else "食材回收价"
        return (f"{self.portions} 份，{value}共 {self.worth} 碎钱，成品共卖 {self.sale} 碎钱，"
                f"凑整多赚 {self.gained}")


@dataclass
class Board:
    """The overlay: the dish, what goes in, what was made, and the step under way."""

    show: Callable[..., None]
    text: CookingText
    title: str
    target: int = 0
    preview: bool = False
    combo: Combo | None = None
    takings: Takings = field(default_factory=Takings)

    def update(self, step: str = "") -> None:
        t, lines, made = self.text, [self.title], self.takings
        if self.combo is not None:
            units = " + ".join(t(unit.name) + (f" {unit.stars}★" if unit.stars else "") for unit in self.combo.units)
            lines.append(f"{units} → {self.combo.sale}（{signed(self.combo.rounding)}）")
        if made.portions:
            count = t("能做 {n} 份" if self.preview else "已做 {n}/{target} 份" if self.target else "已做 {n} 份",
                      n=made.portions, target=self.target)
            lines.append(f"{count} · " + t("凑整多赚 {extra}", extra=made.gained))
        self.show("\n".join([*lines, step] if step else lines))


def _some(names: Sequence[str]) -> str:
    """``names`` for the log, the first few of many."""
    return "、".join(names[:NAMES]) + (f" 等 {len(names)} 种" if len(names) > NAMES else "")


def _stock_text(pantry: Pantry) -> str:
    """What there is for each slot, the most first: why nothing goes together."""
    lines = []
    for index, units in enumerate(pantry.slots, 1):
        there = sorted((unit for unit in units if pantry.stock.get(unit, 0)), key=lambda unit: -pantry.stock[unit])
        lines.append(f"第 {index} 格：" + (_some([f"{unit} × {pantry.stock[unit]}" for unit in there]) or "没有"))
    return "放开的食材里能用的：\n" + "\n".join(lines)


def _plan_text(plan: Sequence[Combo], limit: int) -> str:
    """The whole plan for the log: what it comes to, then its combinations in the order they are cooked."""
    total = Takings()
    for combo in plan:
        total.add(combo, combo.portions)
    lines = [f"{index}. {combo.describe()}× {combo.portions} 份" for index, combo in enumerate(plan[:PLAN_LINES], 1)]
    if len(plan) > PLAN_LINES:
        lines.append(f"……还有 {len(plan) - PLAN_LINES} 种搭配")
    return "\n".join([f"搭配方案{'' if limit else '（做到没有划算的搭配为止）'}：{len(plan)} 种搭配，共 {total.describe()}。", *lines])


# ── the dish ────────────────────────────────────────────────────────────

def dish_at_its_best(kitchen: KitchenParts, recipes: Recipes, account: Account) -> str:
    """The dish selected at the stove. Raises ``NotCooked`` when none is, or it is not at 完美: the levels below it sell for
    × 1, × 1.1 and × 1.15."""
    selected = kitchen.recipe_list.selected_dish({name for name, category in recipes.category.items() if category in LISTED})
    if selected is None:
        raise NotCooked("没有读到选中的菜，请在灶台打开菜谱列表、选中一道「完美」的菜再运行")
    dish, proficiency = selected
    if proficiency is None:
        proficiency = account.proficiency(dish)
    if proficiency is None:
        raise NotCooked(f"「{dish}」的熟练度没读出来")
    if proficiency != PERFECT:
        raise NotCooked(f"「{dish}」无法获取最佳收益，请先将熟练度提升至完美")
    return dish


def pantry_for(dish: str, recipes: Recipes, wishes: Wishes) -> Pantry:
    """Raises ``NotCooked`` when a slot has nothing to choose from."""
    materials = {material.name: material for material in load_catalog().materials.values() if material.sell_prices}
    names = {name for accepts in recipes.slots.get(dish, ()) for name in accepts}
    limits = replace(wishes.settings.limits, keep=keep_of_each(names, wishes.keep, recipes), by_counted=True)
    pantry = Pantry(recipes, materials, dish, limits, wishes.open_to)
    if not pantry.slots:
        raise NotCooked(f"没有「{dish}」的槽位资料")
    for index, units in enumerate(pantry.slots):
        if not units:
            lowest = min((recipes.quality[name] for name in pantry.names[index] if name in recipes.quality), default=0)
            raise NotCooked(f"第 {index + 1} 格至少要用{QUALITY_NAMES[lowest]}食材，超出了「食材品质范围」" if lowest > limits.max_rank
                            else f"第 {index + 1} 格能放的食材没有价格资料")
    return pantry


class _Combinations:
    """Cooks the best combination there is (``value_plan.best``) for the portions it says, then the next one. One that could not be
    put in the slots is left out. When none is left, or ``MISSES`` in a row failed, the lists are read again and all may be tried
    once more, unless nothing was cooked since."""

    def __init__(self, stove: Stove, pantry: Pantry, wishes: Wishes, board: Board):
        self._stove, self._pantry, self._wishes, self._board = stove, pantry, wishes, board
        self._current: tuple[Unit, ...] = ()  # what the slots have in them
        self._skip: set[tuple[Unit, ...]] = set()
        self._misses, self._detail = 0, ""
        self._read_at = 0  # portions made when the lists were read last

    def cook(self) -> tuple[str, str]:
        """Returns why it ended and, for some reasons, the detail."""
        target, made = self._wishes.settings.max_portions, self._board.takings
        while True:
            if self._stove.task.stopped:
                raise TaskStopped("任务已停止")
            if target and made.portions >= target:
                return "portions_reached", ""
            combo = None if self._misses >= MISSES else best(
                self._pantry.slots, self._pantry.stock, least=self._wishes.least, twice=self._pantry.twice,
                current=self._current, skip=self._skip)
            if combo is None:
                if made.portions == self._read_at:
                    return ("ingredient_choice_failed", self._detail) if self._misses else (NO_PAIR, "")
                self._read_again()
                continue
            run = self._cook(combo, min(combo.portions, target - made.portions) if target else combo.portions)
            if run.stop_reason == "portions_reached" or run.spent:
                continue
            if run.stop_reason not in ("ingredient_choice_failed", "ingredients_exhausted"):
                return run.stop_reason, run.note
            self._skip.add(combo.key)
            self._stove.task.log("这种搭配没放好，先不做它了。")

    def _read_again(self) -> None:
        self._misses, self._read_at = 0, self._board.takings.portions
        self._skip.clear()
        self._board.combo = None
        self._stove.task.log("读到的库存里没有能做的搭配了，再看一遍有没有漏掉的。")
        self._pantry.read(self._stove, self._board.update)

    def _cook(self, combo: Combo, portions: int) -> CookRun:
        board, stove = self._board, self._stove
        if set(combo.units) != set(self._current):
            stove.task.log(f"现在做 {combo.describe()}，{portions} 份。")
        board.combo = combo
        board.update()
        noted = CookRun()

        def progress(run: CookRun) -> None:
            board.takings.add(combo, run.portions - noted.portions, run.rounds - noted.rounds)
            noted.portions, noted.rounds = run.portions, run.rounds
            board.update()

        pantry = self._pantry
        run = stove.cook(CookOrder(portions, choices=pantry.choices(combo), rotate=True, slot_names=pantry.names, bar_expected=True,
                                   wait_for_menu=False, max_rank=pantry.limits.max_rank, keep=pantry.limits.kept), progress, board.update)
        pantry.used(combo, run.portions, run.spent)
        self._current = combo.units if run.portions else ()
        self._misses, self._detail = 0 if run.portions else self._misses + 1, run.note
        return run


def _say_looser(log: Callable[[str], None], pantry: Pantry, least: int) -> None:
    """Nothing is left at ``least``: say how many portions the looser choices of 凑整要求 would still
    make, each that adds some to the one before."""
    looser = [wish for wish in LOOSER if LEAST[wish] < least]
    more, made = [], 0
    for wish in looser:
        plan = schedule(pantry.slots, pantry.stock, least=LEAST[wish], twice=pantry.twice)
        count = sum(combo.portions for combo in plan)
        if count > made:
            more.append(f"放宽到「{LOOSER[wish]}」还能做 {count} 份")
            made = count
    if looser:
        log("「凑整要求」" + ("，".join(more) or "放宽了也没有能做的搭配") + "。")


# ── the task ────────────────────────────────────────────────────────────

def value_cook_task(kitchen: KitchenParts, params: Mapping[str, Any]) -> bool:
    """The task ``obsyc.next.value_cook`` (registered in ``cooking.wiring``): the dish selected at the
    stove, which has to be at 完美. With ``preview`` it only reads the lists and says what it would
    cook. True when it did what was asked, also when the bag holds no such combination."""
    task = kitchen.stove.task
    try:
        wishes = asked_for(params)
    except RequestRefused as refused:
        for line in refused.lines:
            task.log(line)
        return False
    if not kitchen.stove.ready:
        task.log("缺少自动做菜识别模板（resource/image/cooking/cook_*.png），任务无法启动。")
        return False
    t, account = CookingText.load(), Account(task)
    settings = replace(wishes.settings, text=t)
    with task.overlay() as show, account:
        board = Board(show, t, t(TASK), settings.max_portions, wishes.preview)

        def end(text: str, *, done: bool) -> bool:
            """Say how the task ended, in the log and on the overlay."""
            task.log(f"{TASK}{'结束' if done else '未完成'}：{text}。")
            board.title, board.combo = " · ".join([t(TASK), t("结束" if done else "未完成")]), None
            board.update(t.detail(text))
            return done

        board.update(t("正在看选中的菜"))
        recipes = Recipes.load()
        try:
            dish = dish_at_its_best(kitchen, recipes, account)
            pantry = pantry_for(dish, recipes, wishes)
        except NotCooked as why:
            return end(str(why), done=False)
        board.title = f"{t(TASK)} · {t(dish)}"
        _say_start(task.log, dish, pantry, wishes)
        reason, detail = _run(Stove(kitchen.stove, account, settings.rules, t), dish, pantry, wishes, board)
        if wishes.preview and not reason:
            return end("只看方案，没有做菜", done=True)
        done = end(stop_text(reason) + (f"（{detail}）" if detail else ""), done=outcome(reason) == "done")
        if not wishes.preview:
            made = board.takings
            telemetry.record_task_metrics(rounds=made.rounds, stop_reason=reason, portions=made.portions,
                                          max_portions=settings.max_portions, max_quality=QUALITIES[settings.limits.max_rank])
    return done


def _say_start(log: Callable[[str], None], dish: str, pantry: Pantry, wishes: Wishes) -> None:
    portions = wishes.settings.max_portions
    log(f"{TASK}已启动：「{dish}」，" + (f"最多做 {portions} 份" if portions else "做到没有划算的搭配为止")
        + f"，每份凑整至少 {signed(wishes.least)}" + (f"，每种食材的每个星级各留 {wishes.keep} 个" if wishes.keep else "") + "。")
    for index, names in pantry.beyond.items():
        log(f"第 {index + 1} 格不收放开的食材，用它收的最容易得到的一档：{_some(names)}。")
    for unit in dict.fromkeys(unit for units in pantry.slots for unit in units if unit.bought):
        log(f"「{unit.name}」按买价 {unit.bought} 碎钱一个算成本，算下来不赚的搭配不做。")


def _run(stove: Stove, dish: str, pantry: Pantry, wishes: Wishes, board: Board) -> tuple[str, str]:
    """Read the lists, say the plan and cook it, or with ``preview`` only count it. Returns why it ended and, for some reasons,
    the detail; "" when there was a plan and nothing was to be cooked."""
    log, made, limit = stove.task.log, board.takings, wishes.settings.max_portions
    try:
        pantry.read(stove, board.update)
        plan = schedule(pantry.slots, pantry.stock, least=wishes.least, twice=pantry.twice, limit=limit)
        log(_plan_text(plan, limit) if plan else _stock_text(pantry))
        if wishes.preview:
            for combo in plan:
                made.add(combo, combo.portions)
            reason, detail = "" if plan else NO_PAIR, ""
        else:
            reason, detail = _Combinations(stove, pantry, wishes, board).cook()
    except (MacroFailed, NotCooked) as error:
        reason, detail = "ingredient_picker_failed", str(error)
    except TaskStopped:
        log(f"{TASK}已停止" + (f"：「{dish}」做了 {made.describe()}" if made.portions else "") + "。")
        raise
    if made.portions and not wishes.preview:
        log(f"「{dish}」做了 {made.describe()}。")
    if reason == NO_PAIR:
        _say_looser(log, pantry, wishes.least)
    return reason, detail
