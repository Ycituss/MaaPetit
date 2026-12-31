"""自动做菜: cook the selected dish, or a plan of dishes, at the stove.

Without a plan this does what the first 自动做菜 (#837, since deleted) did, on the new
layers: the same quality cap, batch maximising, round limit (#912), high-quality modal handling,
stop reasons and, as there since #910, a round counted when the menu is back. A missed skip badge
gets one Esc (#687, see ``cooking.stove.l3.stove``). The selected dish may be limited by portions
instead of rounds; a plan entry always counts portions, 1 to 999.

A plan comes from the workbench's 自动做菜 tab or the task's own 菜谱清单 option (``plan``) and is
cooked dish by dish (``plan_run``). Both launchers can choose the ingredient of a slot, bound the
stars used for it, and keep a reserve of an ingredient (``单独保留``, ``reserve``) that the chosen
slots leave alone. They keep their own settings; nothing here reads the other's.

What the options ask for is settled before anything is done in the game, and refused rather than
guessed at. How the task ends is decided in one place (``endings``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from obsyc.agent import telemetry
from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.endings import stop_text
from obsyc.agent.cooking.groups import IngredientGroup
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.units import QUALITIES
from obsyc.agent.cooking.stove.l4.selected import run_single
from obsyc.agent.cooking.stove.l4.stove import Stove, made_text
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.plans.l4.explore import ExplorePlan
from obsyc.agent.cooking.plans.l4.options import Findings, RequestRefused, Settings, check_names
from obsyc.agent.cooking.plans.l4.places import KitchenParts
from obsyc.agent.cooking.plans.l4.plan import Plan, read_plan
from obsyc.agent.cooking.plans.l4.plan_run import cook_plan
from obsyc.agent.cooking.plans.l4.reserve import log_reserve, read_settings
from obsyc.agent.cooking.plans.l4.result import Overlay, completed


def auto_cook_task(kitchen: KitchenParts, params: Mapping[str, Any],
                   read_groups: Callable[[], Mapping[str, IngredientGroup]] = dict) -> bool:
    """The task ``obsyc.next.auto_cook`` (registered in ``cooking.wiring``). The selected dish
    uses only ``kitchen.stove``; a plan also takes the recipe list and, for entries to unlock
    first and dishes made only in free cooking, free cooking. ``read_groups`` gives the user's
    ingredient groups; it is only asked when the plan names one. True when the task completed:
    every run ended done or skipped by the rules (``completed``)."""
    stove, recipes, found = kitchen.stove, Recipes.load(), Findings()
    account = Account(stove.task)
    try:
        settings, plan, said = asked_for(params, recipes, read_groups, found)
    except RequestRefused as refused:
        for line in refused.lines:
            stove.task.log(line)
        return False
    for line in said:
        stove.task.log(line)
    if plan is not None and not plan:
        return True
    log_reserve(stove.task.log, settings.limits, plan)
    settings = replace(settings, text=CookingText.load())
    with stove.task.overlay() as overlay, account:
        if plan is None:
            return cook_selected(Stove(stove, account, settings.rules, settings.text), Overlay(overlay), settings)
        return cook_plan(kitchen, Overlay(overlay), plan, recipes, settings, account)


def asked_for(params: Mapping[str, Any], recipes: Recipes, read_groups: Callable[[], Mapping[str, IngredientGroup]],
              found: Findings) -> tuple[Settings, Plan | None, list[str]]:
    """What the options ask for: the settings, the dishes with what the run is for (None: the one that is selected
    already), and what to say of them. Everything that the task is started with is read in here, and a run that comes
    by its dishes in another way is another ``Plan`` here."""
    check_names(params)
    settings = read_settings(params, recipes, found)
    entries, said = read_plan(params, recipes, settings, read_groups, found)
    if entries is None:
        return settings, None, said
    return settings, (ExplorePlan if any(entry.unlock for entry in entries) else Plan)(entries), said


def cook_selected(stove: Stove, show: Overlay, settings: Settings) -> bool:
    """Cook the dish already selected and say how it went."""
    try:
        run = run_single(stove, show, settings.limits, portions=settings.max_portions, rounds=settings.max_rounds)
    except TaskStopped:
        stove.task.log(show.stopped())
        raise
    done, why, t = completed([run.stop_reason]), stop_text(run.stop_reason), settings.text
    summary = f"自动做菜{'结束' if done else '未完成'}：{made_text(run, settings.max_portions)}，{why}。"
    stove.task.log(summary)
    if t.words:
        summary = " · ".join([t("自动做菜"), t("结束" if done else "未完成"), made_text(run, settings.max_portions, t=t),
                              t.detail(why)])
    show(summary)
    telemetry.record_task_metrics(
        rounds=run.rounds, stop_reason=run.stop_reason, hq_cancels=run.hq_cancels, hq_confirms=run.hq_confirms,
        esc_presses=run.esc_presses, quantity_clicks=run.quantity_clicks, escape_fallbacks=run.escape_fallbacks,
        portions=run.portions, max_portions=settings.max_portions, max_rounds=settings.max_rounds,
        max_quality=QUALITIES[settings.limits.max_rank], auto_max_batch=settings.rules.auto_max)
    return done
