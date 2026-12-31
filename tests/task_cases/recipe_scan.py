"""「扫描料理菜谱」: the report, filled in with what the case says was found."""

from obsyc.agent.cooking.recipes.l3.recipe_list import PENDING, RECIPE_TABS, TabReading
from obsyc.agent.cooking.recipes.l4.recipe_scan import RecipeReport, recipe_changes
from obsyc.agent.layers.l3.coverage import Whole


def report(params, said):
    """All dishes of the case are on one tab, which was read whole."""
    report, unlocked = RecipeReport(params["session"]), said["unlocked"]
    tab = TabReading(0, *RECIPE_TABS[0], (sum(proficiency != 0 for proficiency in unlocked.values()), 44),
                     {name: PENDING if proficiency == 0 else proficiency for name, proficiency in unlocked.items()})
    report.unlocked, report.locked, notes = recipe_changes([Whole(tab)], {tab.category: [*unlocked, *said["locked"]]})
    assert not notes
    report.cooking_level = said["cooking_level"]
    report.account_certain, report.started_at = said["account_certain"], said["started_at"]
    return report
