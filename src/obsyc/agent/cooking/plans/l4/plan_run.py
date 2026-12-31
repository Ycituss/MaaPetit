"""A plan of dishes, one after the other. Each is selected in the recipe list, if that has it (``recipes.l4.listed_dishes``), and goes to
whoever makes it (``places``); the run does not know which place that is. In a run started to explore, a dish is first made known to the
game (``free.l4.explorer``); the portions are what to cook after that, 0 for none. What a run is for, the plan says (``plan.Plan``): this
is the same for all of them.

Before each dish the run looks whose game it is. What was decided by the record of one account does not
hold in the game of another: with nothing made yet the plan begins again, else it ends there.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from obsyc.agent import telemetry
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.cooker import Made, NotCooked
from obsyc.agent.cooking.dish.l4.endings import ANOTHER_ACCOUNT, ENDS_AT_THIRD, GOES_ON, stop_text
from obsyc.agent.cooking.free.l4.explorer import ExploreOutcome, Explorer
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.recipes.l4.listed_dishes import ListedDishes
from obsyc.agent.cooking.stock.units import QUALITIES
from obsyc.agent.cooking.stove.l3.cook_policy import QUALITY_DESC
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.plans.l4.options import Settings
from obsyc.agent.cooking.plans.l4.places import Cooks, KitchenParts
from obsyc.agent.cooking.plans.l4.plan import Plan, PlanEntry
from obsyc.agent.cooking.plans.l4.result import Overlay, PlanResult

STOPPED = "任务已停止"


class PlanRun:
    """One run of a plan. ``result`` is brought up to date as dishes finish, so a stop
    (``TaskStopped``) still leaves what was done."""

    def __init__(self, task: Task, listed: ListedDishes, cooks: Cooks, settings: Settings,
                 show: Callable[[str], None], account: Account):
        self.result = PlanResult()
        self._account = account
        self._plan = Plan()
        self._task = task
        self._listed = listed
        self._cooks = cooks
        self._settings = settings
        self._show = show
        self._title = ""  # of the dish under way, over what the overlay says of it
        self._quality_stops = 0  # dishes in a row the quality cap stopped

    def run(self, plan: Plan) -> PlanResult:
        self._plan = plan
        self._listed.open()
        if not self._through(plan, begin_again=True):
            self.result, self._quality_stops = PlanResult(), 0
            self._through(plan, begin_again=False)
        return self.result

    def _through(self, plan: Plan, *, begin_again: bool) -> bool:
        """One dish after the other. False when the plan has to ``begin_again`` for another account: only once, for a UID that
        reads now one way and now the other is nobody's."""
        t = self._settings.text
        for index, entry in enumerate(plan):
            if self._task.stopped:
                raise TaskStopped(STOPPED)
            if self._account.was_another():
                if begin_again and self.result.untouched:
                    self._task.log("读到了游戏右下角的 UID，不是开始时认的那个账号，清单按这个账号从头来。")
                    return False
                self._done(entry, Made(stop_text(ANOTHER_ACCOUNT)))
                self._ended(ANOTHER_ACCOUNT)
                self._task.log("游戏里登录的账号和开始时认的不一样，后面的菜没有做。再运行一次就按现在的账号做。")
                break
            mode = t("自动探索" if entry.unlock else "自动做菜")
            self._title = f"{mode} · {t(entry.recipe)}（{index + 1}/{len(plan)}）"
            self._make(entry)
            if self.result.stop_reason:
                break
        return True

    def _make(self, entry: PlanEntry) -> None:
        """One dish. The plan ends with it when it leaves a stop reason."""
        if entry.blocked:
            self._skip_blocked(entry)
            return
        if entry.unlock and self._cooks.explorer is not None:
            explored = self._explore(entry, self._cooks.explorer)
            if explored.status in ("stop", "skipped") or entry.portions <= 0:
                return
        try:
            made = self._cook(entry)
        except NotCooked as why:
            self._done(entry, Made(str(why)))
            self.result.endings.append("ingredient_choice_failed")
            self._task.log(f"「{entry.recipe}」{why}。")
            return
        self.result.rounds += made.rounds
        self._done(entry, made)
        if made.stop_reason:
            self._ended(made.stop_reason)

    def _skip_blocked(self, entry: PlanEntry) -> None:
        """Left to the game such a slot could take the very ingredient that is ruled out."""
        t = self._settings.text
        where = "、".join(f"第 {slot + 1} 格" for slot in entry.blocked)
        slots = t("、").join(t("第 {n} 格", n=slot + 1) for slot in entry.blocked)
        warning = t("{slots}没有能用的食材，跳过", slots=slots)
        self._done(entry, Made(f"{where}选的食材都被星级上限和保留数量排除了，没有能用的，跳过", warning))
        self._say(warning)

    def _explore(self, entry: PlanEntry, explorer: Explorer) -> ExploreOutcome:
        t = self._settings.text
        self._say(t("先探索：检查能不能做，再在菜谱列表里查找"))
        explored = explorer.run(entry, self._settings.limits)
        label = {"already": "已学会", "unlocked": "探索成功"}.get(explored.status)
        self._done(entry, Made(explored.text, t(label) if label else None))
        if explored.status == "skipped":
            self._say(t.detail(explored.text, "已跳过，详见日志"))
        self.result.unlocked += explored.status == "unlocked"
        self.result.unconfirmed += explored.unconfirmed
        if explored.status == "stop":
            self.result.endings.append(explored.stop_reason)
            self.result.stop_reason = explored.stop_reason
        else:
            self._listed.open()  # it may have ended on another page
        return explored

    def _cook(self, entry: PlanEntry) -> Made:
        cooker = self._cooks.of(entry)
        if cooker is None:
            return Made("不在菜谱列表里，自动做菜做不了")
        left = self._listed.select(entry, self._say, skip_full=self._settings.rules.stop_when_daily_full)
        if left is not None:
            return left
        made = cooker.make(entry, self._settings.limits, self._say)
        if cooker.own_page:
            self._listed.open()  # every dish starts from the list
        return made

    # ── what comes of it ────────────────────────────────────────────────
    def _say(self, text: str) -> None:
        self._show(f"{self._title}\n{text}")

    def _done(self, entry: PlanEntry, made: Made) -> None:
        """Something came of the dish: the plan hears of it, and it is told in the end."""
        self.result.dishes.append((entry.recipe, self._plan.done(entry, made)))

    def _ended(self, reason: str) -> None:
        """A cook ended with ``reason``: the plan goes on, or ends with it."""
        self.result.endings.append(reason)
        then = self._plan.then(reason)
        if then == GOES_ON:
            self._quality_stops = 0
            return
        if then == ENDS_AT_THIRD:
            self._quality_stops += 1
            if self._quality_stops < 3:
                return
            self._task.log(f"连续 {self._quality_stops} 道菜因食材品质被拦截，任务停止；可调高「食材品质范围」后再运行。")
        self.result.stop_reason = reason


# ── the plan as a task ──────────────────────────────────────────────────

def _stars_desc(stars: int) -> str:
    if stars >= 3:
        return ""
    return "；指定的食材只用 1★" if stars == 1 else f"；指定的食材只用 {stars}★ 及以下"


def cook_plan(kitchen: KitchenParts, show: Overlay, plan: Plan, recipes: Recipes, settings: Settings,
              account: Account) -> bool:
    """Cook the plan and say how it went. True when it completed (``Plan.completed``)."""
    task, t = kitchen.stove.task, settings.text
    if not kitchen.stove.ready:
        task.log("缺少自动做菜识别模板（resource/image/cooking/cook_*.png），任务无法启动。")
        return False
    task.log(f"自动做菜按清单做 {len(plan)} 道菜"
             f"（{QUALITY_DESC[settings.limits.max_rank]}{_stars_desc(settings.limits.max_stars)}）。")
    listed = ListedDishes(kitchen.recipe_list, recipes, t)
    cooks = Cooks.build(kitchen, plan, listed, recipes, settings, account)
    run = PlanRun(task, listed, cooks, settings, show, account)
    try:
        run.run(plan)
    except MacroFailed as error:
        task.log("\n".join([f"自动做菜未完成：{error}", *_logged(plan.told(run.result, failed=True))]))
        title = f"{t(plan.name)} · {t('未完成')}" if t.words else f"{plan.name}未完成"
        show(f"{title}\n{t.detail(str(error))}")
        return False
    except TaskStopped:
        task.log("\n".join([show.stopped(), *_logged(plan.told(run.result))]))
        raise
    done, stop_reason = _tell(task, show, plan, settings, run.result)
    telemetry.record_task_metrics(rounds=run.result.rounds, stop_reason=stop_reason or "plan_done", plan_dishes=len(plan),
                                  max_quality=QUALITIES[settings.limits.max_rank],
                                  unlocked=run.result.unlocked if cooks.explorer is not None else None)
    return done


def _logged(told: Sequence[tuple[str, Made]]) -> list[str]:
    return [made.logged(dish) for dish, made in told]


def _tell(task: Task, show: Overlay, plan: Plan, settings: Settings, result: PlanResult) -> tuple[bool, str]:
    """Say how the plan went, in the log and on the overlay; ``Plan.completed`` of it."""
    t, told, counts = settings.text, plan.told(result), plan.counts(result)
    done, stop_reason = plan.completed(result)
    ended = "结束" if done else "未完成"
    summary = f"自动做菜{ended}：" + "，".join([f"共 {result.rounds} 轮", *(words.format(n=n) for words, n in counts)]) + "。"
    task.log(summary + "\n" + "\n".join(_logged(told)))
    if t.words:
        summary = " · ".join([t(plan.name), t(ended), t("共 {n} 轮", n=result.rounds), *(t(words, n=n) for words, n in counts)])
    show(summary + "\n" + "\n".join(made.shown(dish, t) for dish, made in told[-6:]))
    return done, stop_reason
