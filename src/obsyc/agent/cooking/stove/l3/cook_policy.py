"""What is decided in a round at the stove, all of it here and none of it from a picture: how many portions
a round makes, whether 开始烹饪 may be clicked, what the game's question about high-quality ingredients gets
for an answer, what is tried again, what a round counts, and when the dish is over.

The steps only look, act and tell (``cook_slots``, ``cook_ready``, ``cook_start``, ``cook_round``; their order is
in ``stove``). They hand over what they saw and carry out the answer: a number, a yes, or a way to leave the
round, which they raise. ``RoundAgain``: nothing was cooked, and the round is begun again. ``CookEnded``: the
dish is over; what its reason means for the task and the plan is in L4 (``endings``). So what a rule comes to
is read here from top to bottom, in the order of a round, and tried without a picture
(``tests/test_cooking_policy.py``).

* #352: with the rule on, a dish ends when the game says 今日熟练度已满 above 开始烹饪. Cooking only to get there
  (``CookOrder.singles_after``), the rounds after the day's portions make 1 each: a portion that turned out
  another dish did not count, and how many did is not read, only that the day is full. After five extra portions without that message, stop this dish.
  When the threshold is unknown, cook one at a time from the start.
* A dish below 掌握 has no batch control: 开始烹饪 alone, and each cook makes 1. When the batch is limited and two
  pictures in a row show no control at all, the round makes 1 and counts 1. A control that is there but does
  not read still ends the dish: an unreadable batch is never taken for the target. The account record's word on
  the dish (``CookOrder.bar_expected``) never overrules the screen, except that a dish it puts at 掌握 or above
  with no control ends (``batch_bar_missing``).
* What the player keeps back (``CookOrder.keep``) is never started with in a slot that is left to the game. Such a
  slot shows one ingredient even when the game made up a short stock with another. So where one could be behind
  it, a round makes more than 1 only when there is surely enough of what the slot shows (``CookOrder.lasts``).
* What the game asks after the click is answered here (``question``), each thing by the player's rules. When, and how often at
  most, is the same wherever one cooks (``start.l3.start``).
* 开始烹饪 is clicked once more only when the menu stayed up with nothing recorded since, which shows that the
  first click did nothing, and through the same check. When its effect cannot be ruled out, the round ends
  unknown and uncounted: nothing is cooked twice on a guess.
* As in the earlier loop since #910 (fixes #909, #919), a round counts once the cooking screen is back after the
  cutscene, without the reward page, and a full backpack ends the dish without counting the round.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never

from obsyc.agent.cooking.vision import QuestionKind
from obsyc.agent.cooking.vision.batch import MAX_BATCH
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l3.checkpoint import Requirement, Verdict, checkpoint

from obsyc.agent.cooking.slots.l3.chosen_slot import doubts
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.cooking.stove.l3.cook import CookEnded, CookListener, CookOrder, CookRules, CookRun, RoundAgain, StoveTimings

if TYPE_CHECKING:
    from .cook_start import Shown, SlotCheck

# Extra portions made one by one after the expected daily limit. If the game still does not say that the day is full, its words are
# more likely not read than so many portions lost.
MAKE_UP_PORTIONS = 5

# How often a thing is tried again in a round: the facts that one picture may leave unsure, each with so many more
# pictures; a round whose picture went stale before the click (in a row).
LOOKS_AGAIN = {"slot_quality": 2, "chosen_slots": 2, "kept_back": 2, "batch_read": 2}
STALE_RECHECKS = 2

# What a round needs before its slots are looked at, asked in this order (``checkpoint``).
PREPARE_REQUIRES = (
    Requirement("nothing_asked", "没有弹窗在问什么（高品质食材）", "hq_warning_modal"),
    Requirement("cooking_screen", "在烹饪界面（看得到「开始烹饪」）", "cooking_ui_closed"),
    Requirement("start_enabled", "「开始烹饪」可用", "ingredients_exhausted"),
    Requirement("daily_room", "今日熟练度未满（开启了熟练度满就停时）", "daily_proficiency_full"),
)
# What the last picture before a click of 开始烹饪 must show, for the first click and a retry
# alike, asked in this order. The batch is read only when it is limited (a portion target or
# chosen ingredients); then it must read, and be within the most the round may make.
START_REQUIRES = (
    Requirement("nothing_asked", "没有弹窗在问什么（高品质食材）", "hq_warning_modal"),
    Requirement("cooking_screen", "在烹饪界面（看得到「开始烹饪」）", "cooking_ui_closed"),
    Requirement("start_enabled", "「开始烹饪」可用", "ingredients_exhausted"),
    Requirement("slot_quality", "右侧槽位都在所选品质范围内", "unknown_slot"),
    Requirement("daily_room", "今日熟练度未满（开启了熟练度满就停时）", "daily_proficiency_full"),
    Requirement("chosen_slots", "指定了食材的槽位里是指定的食材", "ingredient_choice_failed"),
    Requirement("kept_back", "交给游戏放的槽位里没有要保留的食材（设了单独保留时）", "reserve_held"),
    Requirement("batch_read", "读得出数量条上的份数，或连续两帧都没有数量控件（限定份数时）", "quantity_unknown"),
    Requirement("bar_expected", "料理记录说已到「掌握」的菜，画面上有数量控件（限定份数时）", "batch_bar_missing"),
    Requirement("batch_in_cap", "份数在 1 到本轮上限之间（限定份数时）", "quantity_not_set"),
)

# The player's 食材品质范围 in words, told when a run starts: by the best quality that it has (0 white to 3 gold).
QUALITY_DESC = (
    "品质范围：仅白色（普通）（仅普通放行，遇蓝/紫/金槽位或高品质弹窗自动取消并停机）",
    "品质范围：蓝色及以下（普通/蓝色放行，高品质弹窗自动取消并停机）",
    "品质范围：紫色及以下（普通/蓝/紫色放行并自动确认高品质弹窗，遇金色槽位停机）",
    "品质范围：金色及以下（全部品质放行并自动确认高品质弹窗）",
)
_QUALITY_SHORT = {"white": "仅白色（普通）", "blue": "蓝色及以下", "purple": "紫色及以下", "gold": "金色及以下"}
_QUALITY_DETAIL = {"white": "仅普通（白色）", "blue": "普通/蓝色", "purple": "普通/蓝/紫色", "gold": "普通/蓝/紫/金色"}
# Stop reasons that come from the ingredients in the slots, not from the dish or the run.
QUALITY_STOPS = ("blue_slot", "purple_slot", "gold_slot", "no_slots", "unknown_slot",
                 "hq_warning_modal", "hq_confirm_no_response")


def slot_block_message(reason: str, best_quality: str) -> str:
    short, detail = _QUALITY_SHORT[best_quality], _QUALITY_DETAIL[best_quality]
    return {
        "blue_slot": f"检测到蓝色（优质）食材已进入右侧槽位，超出所选品质范围（{short}），已自动停机。",
        "purple_slot": f"检测到紫色（特优）食材已进入右侧槽位，超出所选品质范围（{short}），已自动停机。",
        "gold_slot": f"检测到金色（顶级）食材已进入右侧槽位，超出所选品质范围（{short}），已自动停机。",
        "no_slots": "未检测到右侧食材槽位，已自动停机。",
        "unknown_slot": f"右侧食材槽位底色未能确认为允许的品质（{detail}，可能材料不足或槽位遮挡），已自动停机。",
    }.get(reason, f"右侧食材槽位未通过品质校验（{short}），已自动停机。")


# ── how many portions, as arithmetic ────────────────────────────────────

def portions_left(*, target: int, done: int, stock_limit: int | None = None, cooked: int = 0) -> int | None:
    """Portions still to cook: what is left of ``target`` (> 0), else of the portions the stock
    allowed when it was read (``stock_limit``), else None (no limit)."""
    if target > 0:
        return target - done
    if stock_limit is not None:
        return stock_limit - cooked
    return None


def day_cap(singles_after: int | Literal["always"] | None, done: int) -> int | None:
    """Batch limit until the game confirms the day is full. A negative offset includes earlier ingredients."""
    if singles_after is None:
        return None
    return 1 if singles_after == "always" else max(1, singles_after - done)


def round_cap(left: int | None, *held: int) -> int:
    """The most one round may cook: the least of what is left (no limit when None), what each
    chosen slot holds, and the most the batch bar goes to."""
    return min((MAX_BATCH, *(() if left is None else (left,)), *held))


class CookPolicy:
    """The decisions on one dish. It keeps what they go by from round to round: what was asked for, the player's rules,
    what the chosen ingredients allow, and how much was made, which only this class counts (``CookRun``)."""

    def __init__(self, order: CookOrder, rules: CookRules, run: CookRun):
        self.most: int | None = None  # portions this round may make; None: nothing that was asked for limits them
        self._order = order
        self._rules = rules
        self._run = run
        after = order.singles_after
        self._retried_batch = False
        self._stock: int | None = None  # portions the chosen ingredients allowed when their lists were read
        self._kept = frozenset(order.keep)
        chosen = {choice.index for choice in order.choices}
        # The slots left to the game that could take a kept ingredient; None: the recipe is not known, so any may.
        self._exposed = None if order.slot_names is None else [
            index for index, names in enumerate(order.slot_names) if index not in chosen and not self._kept.isdisjoint(names)]
        # In this round: the further pictures each fact was given, the clicks of 开始烹饪, and the batch they were for.
        self._looked: Counter[str] = Counter()
        self._clicks = 0
        self._batch: int | None = None
        self._stale = 0  # rounds in a row whose picture went stale before the click
        self._told_singles = isinstance(after, int) and after <= 0
        self._told_bare: bool | None = None
        self._told_one_by_one = False

    # ── is there another round, and of how many ─────────────────────────
    def another(self) -> CookEnded | None:
        """A round is to begin. None, or the end of a dish that was made as often as asked."""
        self._looked, self._clicks, self._batch = Counter(), 0, None
        if 0 < self._order.max_rounds <= self._run.rounds:
            return CookEnded("max_rounds_reached")
        if 0 < self._order.max_portions <= self._run.portions:
            return CookEnded("portions_reached")
        return None

    @property
    def left(self) -> int | None:
        """Portions still to make, by the target and by what the chosen ingredients allowed; None without a limit."""
        done, stock = self._run.portions, self._stock
        left = portions_left(target=self._order.max_portions, done=done, stock_limit=stock, cooked=done)
        return left if left is None or stock is None else min(left, stock - done)

    def portions(self, *held: int) -> int | None:
        """Decide the most this round makes (``most``): a full batch, what is left, what the day still wants, or the
        least that a chosen slot holds (``held``). None when nothing that was asked for limits it."""
        left, day = self.left, day_cap(self._order.singles_after, self._run.portions)
        if self._kept_may_hide:
            held = 1, *held
        if left is None and day is None and not held and not self._order.choices:
            self.most = None
        else:
            self.most = round_cap(left, *(() if day is None else (day,)), *held)
        return self.most

    @property
    def _exposes_kept(self) -> bool:
        """A slot that is left to the game could take an ingredient that is kept back."""
        return bool(self._kept) and self._exposed != []

    @property
    def _kept_may_hide(self) -> bool:
        """The game could make up with one what a slot shows, and nobody would see it in a bigger batch."""
        return self._exposes_kept and not self._order.lasts

    @property
    def sets_batch(self) -> bool:
        """The batch bar is to be set: to ``most``, or as far as it goes when nothing limits the round and the player
        wants that. Otherwise it stays as the game shows it."""
        return self.most is not None or self._rules.auto_max

    @property
    def stock_holds_target(self) -> bool:
        """The chosen ingredients have to be enough for all that was asked for: there is a target, and no other
        ingredient may follow. Else the dish goes as far as they go."""
        return self._order.max_portions > 0 and not self._order.rotate

    @property
    def asks_stock(self) -> bool:
        """What the slot lists show decides how far the dish goes. Only once, before anything is spent."""
        return self._stock is None and not self.stock_holds_target

    def stock_allows(self, portions: int) -> None:
        """The chosen ingredients are enough for ``portions``, by their lists as they were first read."""
        self._stock = portions

    # ── the chosen slots ────────────────────────────────────────────────
    def used_up(self, spent: tuple[int, ...]) -> CookEnded | None:
        """The end of the dish when nothing is left of what the chosen ingredients allowed. ``spent``: the slots that
        need another one."""
        left = self.left
        if left is None or left > 0:
            return None
        if self._order.rotate:
            return CookEnded("ingredients_exhausted", spent=spent)
        return CookEnded("ingredients_exhausted", says=f"指定的食材已用完（共完成 {self._run.rounds} 轮）。")

    def unfilled(self, slot: int, problem: str, *, out: bool, spent: tuple[int, ...]) -> CookEnded:
        """A slot does not get its ingredient, for ``problem``. ``out``: there is none of it, so another may follow."""
        if self._order.rotate and out:
            return CookEnded("ingredients_exhausted", says=f"第 {slot + 1} 格：{problem}。", note=problem, spent=spent)
        return CookEnded("ingredient_choice_failed", note=problem,
                         says=f"指定食材没有完成：{problem}。这道菜不再继续做（已完成 {self._run.rounds} 轮）。")

    def filled(self, units: Sequence[int]) -> CookEnded | None:
        """The chosen slots hold so many units each: the round makes no more than the least of them, and with none the
        dish is over."""
        return CookEnded("ingredients_exhausted") if (self.portions(*units) or 0) <= 0 else None

    def list_failed(self, failure: str) -> CookEnded:
        """The slot list did not do what it was asked."""
        return CookEnded("ingredient_picker_failed", says=failure, note=failure)

    # ── may 开始烹饪 be clicked ─────────────────────────────────────────
    def against_menu(self, shown: Shown) -> CookEnded | None:
        """What on the cooking screen, as the round finds it, ends the dish before anything is set."""
        failed = checkpoint(PREPARE_REQUIRES, {
            "nothing_asked": lambda: shown.warning is None,
            "cooking_screen": lambda: shown.button is not None,
            "start_enabled": lambda: shown.button is not None and shown.button.enabled,
            "daily_room": lambda: self._daily_room(shown),
        }).failed
        if failed is None:
            after = self._order.singles_after
            if isinstance(after, int) and self._run.portions - after >= MAKE_UP_PORTIONS:
                return CookEnded("daily_unconfirmed", says=f"补做 {MAKE_UP_PORTIONS} 份仍未识别到「今日熟练度已满」，可能识别异常，已停止这道菜。")
            return None
        reason, rounds = failed.reason, self._run.rounds
        match failed.fact:
            case "nothing_asked":
                assert shown.warning is not None
                return self.question_unasked(shown.warning.kind)
            case "daily_room":
                return self._day_full(reason)
            case "cooking_screen":
                return CookEnded(reason, says=f"烹饪界面已关闭或离开（已完成 {rounds} 轮），自动做菜安全停止。")
        return CookEnded(reason, says=f"「开始烹饪」按钮当前不可用（材料已耗尽或未满足配方，共完成 {rounds} 轮），自动做菜安全停止。")

    def no_start(self, when: str, *, there: bool) -> CookEnded:
        """开始烹饪 cannot be clicked on a picture it was seen on before; ``there``: it only went dark."""
        return CookEnded("ingredients_exhausted" if there else "cooking_ui_closed",
                         says=f"{when}烹饪按钮不可用或界面关闭（已完成 {self._run.rounds} 轮），自动做菜安全停止。")

    def another_look(self, fact: str) -> str:
        """``fact`` was unsure on one picture: which further look at it follows, of how many; "" when it had them all."""
        if self._looked[fact] >= LOOKS_AGAIN[fact]:
            return ""
        self._looked[fact] += 1
        return f"{self._looked[fact]}/{LOOKS_AGAIN[fact]}"

    def slots_refused(self, slots: SlotCheck, observation: Observation, phase: str, **details: object) -> CookEnded:
        """The slots do not pass. Every such end keeps its picture: a slot above the range is as worth seeing as one
        that could not be read."""
        rounds, best = self._run.rounds, self._order.best_quality
        return CookEnded(slots.reason, says=f"{slot_block_message(slots.reason, best)}（已完成 {rounds} 轮，已保存失败现场）",
                         record=(slots.reason, observation, {
                             "phase": phase, "rounds": rounds, "max_quality": best,
                             "retries": self._looked["slot_quality"], **details, "slots": list(slots.slots)}))

    def may_start(self, shown: Shown) -> Verdict:
        """Whether 开始烹饪 may be clicked on the picture shown, for the first click and a retry alike. It is asked only
        as far as the first requirement that does not hold. An unreadable batch or an unconfirmed slot is unsure:
        another picture may tell."""
        return checkpoint(START_REQUIRES, {
            "nothing_asked": lambda: shown.warning is None,
            "cooking_screen": lambda: shown.button is not None,
            "start_enabled": lambda: shown.button is not None and shown.button.enabled,
            "slot_quality": lambda: None if shown.slots.unsure else not shown.slots.reason,
            "daily_room": lambda: self._daily_room(shown),
            "chosen_slots": lambda: _all_hold([slot.verdict for slot in shown.choices]),
            "kept_back": lambda: _all_hold([None if name is None else name not in self._kept
                                            for name in self._in_exposed(shown).values()]),
            "batch_read": lambda: True if self.most is None or shown.batch is not None else None,
            "bar_expected": lambda: self.most is None or shown.bar != "none" or self._order.bar_expected is not True,
            "batch_in_cap": lambda: self.most is None or (shown.batch is not None and 1 <= shown.batch <= self.most),
        })

    def _in_exposed(self, shown: Shown) -> dict[int, str | None]:
        """What the slots show that could take a kept ingredient; None where that cannot be told."""
        if not self._exposes_kept:
            return {}
        icons = shown.icons
        return {index: icons.get(index) for index in (self._exposed or icons or (0,))}

    def _daily_room(self, shown: Shown) -> bool:
        """今日熟练度已满 over the button does not end the dish: the rules do not go by it, or it is not there."""
        return not self._rules.stop_when_daily_full or shown.button is None or not shown.daily_full

    def _day_full(self, reason: str) -> CookEnded:
        return CookEnded(reason, says=f"这道菜今日熟练度已满（共完成 {self._run.rounds} 轮），不再继续做。")

    def refusal(self, shown: Shown, verdict: Verdict) -> CookEnded | RoundAgain:
        """What follows when a picture does not pass (``may_start``) and gets no other look."""
        assert verdict.failed is not None
        reason, rounds = verdict.failed.reason, self._run.rounds
        when = "重试前" if self._clicks else "开火前"
        match verdict.failed.fact:
            case "nothing_asked":
                assert shown.warning is not None
                return self.question_unasked(shown.warning.kind, when)
            case "slot_quality":
                return self.slots_refused(shown.slots, shown.observation, when)
            case "daily_room":
                return self._day_full(reason)
            case "chosen_slots":
                wrong, unlike = f"{when}槽位里的食材和指定的不一致", f"（{doubts(shown.choices)}）" if doubts(shown.choices) else ""
                return CookEnded(
                    reason, note=f"{wrong}{unlike}",
                    says=f"{when}发现槽位里的食材和指定的不一致{unlike}，这道菜不再继续做（已完成 {rounds} 轮），已保存失败现场。",
                    record=(wrong, shown.observation, {
                        "phase": when, "rounds": rounds, "rechecks": self._looked["chosen_slots"],
                        "slots": [slot.record() for slot in shown.choices]}))
            case "kept_back":
                icons = self._in_exposed(shown)
                kept = "、".join(f"第 {index + 1} 格游戏放的是「{name}」" for index, name in icons.items() if name in self._kept)
                unread = "、".join(f"第 {index + 1} 格" for index, name in icons.items() if name is None)
                why = f"{kept}，它设了保留数量" if kept else f"{unread}认不准游戏放的食材，可能用到设了保留数量的食材"
                return CookEnded(reason, says=f"{why}，这道菜停在这里，没有点击「开始烹饪」（已完成 {rounds} 轮）。"
                                              "要在保留之外接着用，请在清单里给这一格指定食材。")
            case "batch_read":
                return self._batch_fails(reason, f"{when}读不出数量条上的份数（已复读 {LOOKS_AGAIN['batch_read']} 次，已完成 {rounds} 轮），"
                                                 "为免多做已停止，没有点击「开始烹饪」。")
            case "bar_expected":
                return self._batch_fails(reason, f"{when}连续两帧都没有看到数量条，但料理记录里这道菜的熟练度已到「掌握」，应该可以调份数"
                                                 f"（已完成 {rounds} 轮）。为免做错份数已停止，没有点击「开始烹饪」；"
                                                 "请核对游戏账号和料理记录（可以重新运行「扫描料理菜谱（重构版）」）。")
            case "batch_in_cap":
                return self._batch_fails(reason, f"{when}数量条显示 {shown.batch} 份，不在本轮可做的 1～{self.most} 份之内"
                                                 f"（已完成 {rounds} 轮），为免多做已停止。")
        return CookEnded(reason, says=f"{when}检测到烹饪按钮不可用或界面关闭（已完成 {rounds} 轮），自动做菜安全停止。")

    # ── the batch ───────────────────────────────────────────────────────
    def batch_on(self, shown: Shown) -> int | None:
        """The portions that a click on the picture makes. None when the batch is not limited: then nobody has to
        read it."""
        return None if self.most is None else shown.batch

    def batch_set(self, count: int | None) -> CookEnded | RoundAgain | None:
        """The bar was set and shows ``count``; None: it does not read (the check before the click reads it again)."""
        if self.most is None or count is None or count <= self.most:
            return None
        # − did not land: cooking now would use more than asked for.
        return self._batch_fails("quantity_not_set", f"数量条仍显示 {count} 份，没能调到 {self.most} 份"
                                                     f"（已完成 {self._run.rounds} 轮），为免多做已停止。")

    def _batch_fails(self, reason: str, says: str) -> CookEnded | RoundAgain:
        """Retry the same cap once. Dropping it could spend a full batch on a single missing portion."""
        if self._order.singles_after is None or self._clicks:
            return CookEnded(reason, says=says)
        if self._retried_batch:
            return CookEnded("batch_unsafe", says=f"{says}无法确认本轮份数，这道菜不再继续做。")
        self._retried_batch = True
        return RoundAgain(says="这一轮的份数调不了，按同样的份数再试一次。")

    def remarks(self, batch: int | None, *, bare: bool) -> list[str]:
        """What to tell of the portions before the click, when they are not only what is left to make: once per change.
        ``bare``: the dish shows no batch control."""
        after, done = self._order.singles_after, self._run.portions
        said: list[str] = []
        if isinstance(after, int) and not self._told_singles and done >= after:
            self._told_singles = True
            said.append(f"游戏还没有显示「今日熟练度已满」，之后每轮只做 1 份，最多补做 {MAKE_UP_PORTIONS} 份。")
        if self._kept_may_hide and not self._told_one_by_one:
            self._told_one_by_one = True
            said.append("这道菜可能用到设了保留数量的食材：每轮只做 1 份，每次开火前看清槽位里放的是什么。")
        if batch is None or bare == self._told_bare:
            return said
        if bare:
            said.append("画面上没有数量条：这道菜熟练度没到「掌握」，每次开火只做 1 份，按 1 份计数。")
        elif self._told_bare:
            said.append("数量条出现了（熟练度到了「掌握」），之后按本轮上限调份数。")
        elif self._order.bar_expected is False:
            said.append("料理记录里这道菜还没到「掌握」，画面上却有数量条，按数量条上的份数做。")
        self._told_bare = bare
        return said

    # ── the click, and what comes of it ─────────────────────────────────
    def clicked(self, batch: int | None) -> None:
        """A click of 开始烹饪 went out, for ``batch`` portions; None: not limited, so nobody read them."""
        self._retried_batch = False
        self._clicks += 1
        self._batch, self._stale = batch, 0
        self._looked.clear()

    def not_clicked(self) -> CookEnded | RoundAgain:
        """The picture went stale after the check (focus, another input), and L1 refused the click aimed from it."""
        rounds = self._run.rounds
        if self._clicks:
            return CookEnded("start_stale", says="重试前画面刚刚过期（切换了窗口或有别的输入），没有再点击"
                                                 f"（已完成 {rounds} 轮），自动做菜安全停止。")
        self._stale += 1
        if self._stale > STALE_RECHECKS:
            return CookEnded("start_stale", says="开火前画面一直在变（切换窗口或有别的输入），没有点击「开始烹饪」"
                                                 f"（已完成 {rounds} 轮），自动做菜安全停止。")
        return RoundAgain(says="确认之后画面已经过期（切换了窗口或有别的输入），重新检查后再点击「开始烹饪」。")

    def question(self, kind: QuestionKind, *, stuck: bool) -> CookEnded | RoundAgain | None:
        """What the game asks after our click. None: yes, confirm it. Otherwise it is cancelled. ``stuck``: it was confirmed as
        often as it ever is, and is still there."""
        rounds = self._run.rounds
        match kind:
            case "high_quality":  # it does not say of which ingredients
                if self._order.best_quality not in ("purple", "gold"):
                    return CookEnded("hq_warning_modal", says=f"触发高品质食材确认弹窗拦截（共完成 {rounds} 轮），正在点击「取消」并停机。")
                if stuck:
                    return CookEnded("hq_confirm_no_response", says="点击高品质弹窗「开始烹饪」后未进入烹饪"
                                                                    f"（共完成 {rounds} 轮），正在点击「取消」并停机。")
                return None
            case _:
                assert_never(kind)

    def confirmed(self, kind: QuestionKind) -> str:
        """It was confirmed. What to tell of that, once a cook."""
        match kind:
            case "high_quality":
                self._run.hq_confirms += 1
                return "检测到高品质食材确认弹窗，当前品质范围允许使用，已自动点击「开始烹饪」确认。" if self._run.hq_confirms == 1 else ""
            case _:
                assert_never(kind)

    def question_unasked(self, kind: QuestionKind, when: str = "") -> CookEnded:
        """The game asks without a click of ours: nobody confirms that."""
        match kind:
            case "high_quality":
                return CookEnded("hq_warning_modal", says=f"{when}检测到高品质食材确认弹窗，正在点击「取消」并安全停机。")
            case _:
                assert_never(kind)

    def click_again(self, did_nothing: bool) -> CookEnded | None:
        """The menu is still up some time after the click. None: once more. ``did_nothing``: nothing but our click was
        recorded since, so a menu still up shows that it had no effect."""
        if not did_nothing:
            return self._unknown()
        if self._clicks > 1:
            return CookEnded("cook_start_no_response", says="点击「开始烹饪」后未进入烹饪"
                                                            f"（可能背包已满或配方不可制作，已完成 {self._run.rounds} 轮），自动做菜安全停止。")
        return None

    def other_batch(self, batch: int | None) -> CookEnded | None:
        """The second click has to be for the same batch as the first."""
        if batch == self._batch:
            return None
        return CookEnded("quantity_not_set", says=f"重试前数量条从 {self._batch} 份变成了 {batch} 份，不再点击"
                                                  f"（已完成 {self._run.rounds} 轮），自动做菜安全停止。")

    def never_began(self, did_nothing: bool) -> CookEnded:
        """The menu never went away after the click."""
        if not did_nothing:
            return self._unknown()
        return CookEnded("cook_start_no_response", says=f"等待进入烹饪超时（已完成 {self._run.rounds} 轮），自动做菜安全停止。")

    def _unknown(self) -> CookEnded:
        """What the click did cannot be known: nothing is counted and nothing is clicked again, and the player is
        asked to check what was used."""
        return CookEnded("cook_start_unknown", says="点击「开始烹饪」后切换过窗口或有别的输入，无法确认这一下有没有开始烹饪"
                                                    f"（已完成 {self._run.rounds} 轮，这一轮没有计入）。为免重复做菜已停止，请到背包核对实际消耗的食材。")

    def went_dark(self) -> CookEnded:
        """开始烹饪 went dark after the click, and stays so: the ingredients ran out."""
        return CookEnded("ingredients_exhausted", says=f"「开始烹饪」按钮变为不可用（已完成 {self._run.rounds} 轮），自动做菜安全停止。")

    def backpack_full(self) -> CookEnded:
        """The cutscene plays all the same, but nothing is granted."""
        return CookEnded("backpack_full", says=f"背包已满，请先清理背包。自动做菜已停止（已完成 {self._run.rounds} 轮，本轮未计入）。")

    def never_came_back(self) -> CookEnded:
        """The cooking screen is not back in time after the cutscene."""
        return CookEnded("round_timeout", says=f"等待本轮烹饪结算超时（已完成 {self._run.rounds} 轮，这一轮没有计入），自动做菜安全停止。"
                                               "这一轮可能已经用掉了食材，请到背包核对。")

    def cooked(self) -> int:
        """The cooking screen is back after the cutscene: the round counts. Returns the portions it made: the batch of
        its click, 0 when that was not limited."""
        self._run.rounds += 1
        self._run.portions += self._batch or 0
        return self._batch or 0


def _all_hold(verdicts: list[bool | None]) -> bool | None:
    """Of the chosen slots, one that surely shows another ingredient decides; an icon the picture cannot tell is unsure."""
    if any(verdict is False for verdict in verdicts):
        return False
    return True if all(verdicts) else None


# ── before the first round ──────────────────────────────────────────────

def no_templates() -> CookEnded:
    return CookEnded("missing_templates", says="缺少自动做菜识别模板（resource/image/cooking/cook_*.png），任务无法启动。")


def no_stove() -> CookEnded:
    return CookEnded("cooking_ui_not_found",
                     says="未检测到烹饪界面与「开始烹饪」按钮，请先在灶台打开烹饪界面并选好菜谱后再启动。")


def question_left_over(kind: QuestionKind) -> CookEnded:
    """The game asks before the first round: that was the player's click, and is not ours to confirm."""
    match kind:
        case "high_quality":
            return CookEnded("hq_warning_modal", says="当前已弹出高品质食材确认提醒，正在点击「取消」并安全停机。")
        case _:
            assert_never(kind)


@dataclass
class Cook:
    """One cook, as each of its steps is given it: the screen it looks at and the times it keeps, what is asked
    for, the rules, who is told, what came of it so far, and who decides."""

    stove: CookingStoveVision
    timings: StoveTimings
    order: CookOrder
    rules: CookRules
    listener: CookListener
    run: CookRun
    policy: CookPolicy
