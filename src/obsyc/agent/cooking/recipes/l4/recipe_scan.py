"""扫描料理菜谱（重构版）: which dishes on the stove's recipe list the account has unlocked, and how well it knows them.

Plan: recipe list → see whose it is → for each tab (简单, 招牌, 宴客, 秘制) → go to the top → click each card that is
not level-locked once to read its name → note its proficiency from the card.
Cards are only selected; nothing is cooked or explored.

The result goes to ``cache/recipe-scan.json`` (``task_report``), and the host puts it into the cooking record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from obsyc.agent.cooking.catalog import CookingCatalog, load_catalog
from obsyc.agent.cooking.names import PROFICIENCY_NAMES
from obsyc.agent.cooking.recipes.l3.recipe_list import PENDING, RECIPE_TABS, RecipeListMacros, TabReading
from obsyc.agent.cooking.text import CookingText, account_text
from obsyc.agent.layers.l3.coverage import Covered, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_params import read_session, refuse_unknown
from obsyc.agent.layers.l4.task_report import run_task
from obsyc.agent.runtime_paths import cache_path
from obsyc.agent.shared.l4.reading import KeptReport

LABEL = "菜谱扫描"
PENDING_PROFICIENCY = 0  # 待掌握 in the record


def report_path() -> Path:
    return cache_path("recipe-scan.json")


class RecipeReport(KeptReport):
    """What this scan reports: the ``cooking_level``, null when it did not read, and the dishes by their names in the record. The
    ``unlocked`` ones have their proficiency, null when the card was not clear. That a dish is ``locked`` takes a tab that was read
    whole. Of one that is in neither this scan says nothing. All of it is there in the end, or nothing: a scan that did not get
    through all tabs changes nothing."""

    def __init__(self, session: str, path: Path | None = None):
        super().__init__(LABEL, session, path or report_path())
        self.cooking_level: int | None = None
        self.unlocked: Mapping[str, int | None] = {}
        self.locked: Sequence[str] = ()

    def found(self) -> dict[str, Any]:
        return {**super().found(), "cooking_level": self.cooking_level, "unlocked": self.unlocked, "locked": self.locked}


def load_categories(catalog: CookingCatalog | None = None) -> dict[str, list[str]]:
    """Record category → recipe ids (the ids are the Chinese names), from the game catalog."""
    categories: dict[str, list[str]] = {}
    for name, recipe in (catalog or load_catalog()).recipes.items():
        categories.setdefault(recipe.category, []).append(name)
    return categories


def _progress(label: str, index: int, reading: TabReading | None = None,
              t: CookingText = CookingText()) -> str:
    text = f"{t('扫描料理菜谱')} · {t(label)}（{index + 1}/{len(RECIPE_TABS)}）"
    if reading is not None:
        text += "\n" + t("已读 {n} 道菜", n=len(reading.proficiencies))
        if reading.counts:
            text += f" · {t('已掌握')} {reading.mastered}/{reading.counts[0]}"
    return text


def scan_recipes(macros: RecipeListMacros, report: RecipeReport, show: Callable[..., None],
                 categories: Mapping[str, Sequence[str]], t: CookingText = CookingText()) -> str:
    """Run the plan and report what it read. The last line of the report. Raises ``MacroFailed``."""
    show(t("扫描料理菜谱 · 打开菜谱列表"))
    level = macros.enter_recipe_list()
    report.settle_account(macros.task, unread="opened")
    readings = []
    for index, (label, category) in enumerate(RECIPE_TABS):
        show(_progress(label, index, t=t))
        names = set(categories.get(category, ()))
        readings.append(macros.read_tab(index, names, lambda reading, label=label, index=index: show(_progress(label, index, reading, t))))
    report.confirm_account()
    report.cooking_level = level
    report.unlocked, report.locked, notes = recipe_changes(readings, categories)
    account = account_text(report.account)
    level_text = f"烹饪能力 {level} 级，" if level else ""
    summary = f"菜谱扫描完成：{level_text}{_summary(report.unlocked, report.locked)}，接着存进{account}的料理记录。"
    said = summary + ("" if not notes else "注意：" + "；".join(notes) + "。")
    macros.task.log(said)
    header = [t(account), *([t("烹饪能力 {level} 级", level=level)] if level else [])]
    show(" · ".join(header) + "\n" + _summary(report.unlocked, report.locked, t) if t.words else summary)
    return said


def recipe_changes(readings: Sequence[Covered[TabReading]], categories: Mapping[str, Sequence[str]],
                   ) -> tuple[dict[str, int | None], list[str], list[str]]:
    """(unlocked id → proficiency, locked ids, notes). A tab marks its unread recipes locked only
    when every card that is not level-locked was read."""
    unlocked: dict[str, int | None] = {}
    locked: list[str] = []
    notes: list[str] = []
    for covered in readings:
        reading = covered.all if isinstance(covered, Whole) else covered.seen
        for name, proficiency in reading.proficiencies.items():
            unlocked[name] = PENDING_PROFICIENCY if proficiency == PENDING else proficiency if isinstance(proficiency, int) else None
        if isinstance(covered, Whole):
            locked += [name for name in categories.get(reading.category, ()) if name not in reading.proficiencies]
        else:
            notes.append(f"「{reading.label}」{covered.missing}，未读到的菜不改记录")
    return unlocked, locked, notes


def _summary(unlocked: Mapping[str, int | None], locked: Sequence[str], t: CookingText = CookingText()) -> str:
    proficiencies: dict[str, int] = {}
    for proficiency in unlocked.values():
        label = PROFICIENCY_NAMES.get(proficiency, "熟练度未读清") if proficiency is not None else "熟练度未读清"
        proficiencies[label] = proficiencies.get(label, 0) + 1
    parts = "、".join(f"{t(label)} {count}" for label, count in proficiencies.items())
    if t.words:
        return t("recipesRead", unlocked=len(unlocked), locked=len(locked)) + ("\n" + parts if parts else "")
    return f"已解锁 {len(unlocked)} 道（{parts}），未解锁 {len(locked)} 道"


def recipe_scan_task(macros: RecipeListMacros, params: Mapping[str, Any]) -> bool:
    """The task ``obsyc.next.cooking_recipe_scan`` (registered in ``cooking.wiring``). There is nothing to choose for it."""
    try:
        session = read_session(params, LABEL)
        refuse_unknown(params, ("session",))
    except ValueError as error:
        macros.task.log(f"{LABEL}未开始：{error}")
        return False
    t, report = CookingText.load(), RecipeReport(session)

    def scan() -> str:
        with macros.task.overlay() as show:
            try:
                return scan_recipes(macros, report, show, load_categories(), t)
            except MacroFailed as error:
                show(f"{t('菜谱扫描未完成')}\n{t.detail(str(error))}")
                raise

    return run_task(macros.task, report, scan)
