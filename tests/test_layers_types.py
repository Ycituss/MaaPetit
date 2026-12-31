"""What the type check refuses on behalf of the layers, wherever such code stands: in a package, in ``action/`` or in a helper.

Each of these mistakes looks right, and works as long as nothing goes wrong in the game. Beside each stands another honest way to
write it, which passes. The whole program is checked by ``ty check`` (``AGENTS.md``); here it is seen to refuse what it should.
"""

import re
import subprocess
import sys

import pytest

from tests._packages import ROOT

HEAD = """
from obsyc.agent.layers.l1 import BasicOps, Observation
from obsyc.agent.layers.l3.coverage import Covered, Part, Whole
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.account_files import LockedFiles, locked_files
from obsyc.agent.shared.current_account import RunAccount
"""
# What goes wrong, and then: how it is refused, and how it is written instead.
PAIRS = {
    "an input that may have gone out is sent once more": (
        """def press(ops: BasicOps, seen: Observation) -> None:
    if not ops.click(9, 9, basis=seen):
        ops.click(9, 9, basis=seen)""",
        """def press(ops: BasicOps, seen: Observation) -> None:
    if ops.click(9, 9, basis=seen).not_sent:
        ops.click(9, 9, basis=seen)"""),
    "a click at a place in a picture that no longer holds": (
        """def press(ops: BasicOps) -> None:
    ops.click(9, 9)""",
        """def press(ops: BasicOps) -> None:
    ops.click(9, 9, basis=ops.observe())
    ops.press("menu")"""),
    "the part of a list that was seen passes for all of it": (
        """def count(found: Covered[list[str]]) -> int:
    return len(found.all)""",
        """def count(found: Covered[list[str]]) -> int | None:
    return len(found.all) if isinstance(found, Whole) else None"""),
    "what the part that was seen does not have passes for what the list does not have": (
        """def lacks(found: Covered[bool]) -> bool:
    return not found""",
        """def lacks(found: Covered[bool]) -> bool | None:
    return not found.all if isinstance(found, Whole) else None"""),
    "a list is looked for where the page that is open does not draw it": (
        """from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST
def turn(ingredients: IngredientListVision, seen: Observation) -> None:
    ingredients.stack_list.layout = EXPLORE_LIST
    ingredients.stack_list.to_top(seen)""",
        """from obsyc.agent.cooking.ingredients.l2.ingredient_list import IngredientListVision
from obsyc.agent.cooking.screen.l2.cooking_page import Page
from obsyc.agent.cooking.screen.l3.cooking_page import NotOpened, go_to
def turn(ingredients: IngredientListVision) -> None:
    seen = go_to(ingredients.cooking_pages, Page.EXPLORE)
    if not isinstance(seen, NotOpened):
        ingredients.stack_list.to_top(seen)"""),
    "whoever fills a slot goes by a reason that he knows, and a new one is passed over": (
        """from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
def spare(choice: SlotChoice, there: int) -> int:
    return there - choice.allowed.reserve.total""",
        """from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.units import Stack
def spare(choice: SlotChoice, there: list[Stack]) -> int:
    return choice.allowed.of(there).usable"""),
    "a slot is filled, and nobody said what has to stay of it": (
        """from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
def fish(name: str) -> SlotChoice:
    return SlotChoice(0, name, (name,))""",
        """from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.allowance import Allowance
def fish(name: str, allowed: Allowance) -> SlotChoice:
    return SlotChoice(0, name, (name,), allowed)"""),
    "a dish is cooked with the best that the player has, and nobody asked how good it may be": (
        """from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stove.l3.cook import CookOrder
def five(limits: Allowances) -> CookOrder:
    return CookOrder(5, keep=limits.kept)""",
        """from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stove.l3.cook import CookOrder
def five(limits: Allowances) -> CookOrder:
    return CookOrder(5, max_rank=limits.max_rank, keep=limits.kept)"""),
    "whoever cooks puts down himself what is left of the stock, and the next dish is filled by his number": (
        """from obsyc.agent.cooking.stock.ledger import Ledger, Survey
def cooked(stock: Ledger, left: Survey) -> None:
    stock.seen["草鱼"] = left""",
        """from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stock.units import Used
def cooked(stock: Ledger) -> None:
    stock.used(Used("草鱼", 0, 1, 5))"""),
    "a run goes by what one place to cook can do, and a dish that is made at another one ends it": (
        """from obsyc.agent.cooking.plans.l4.places import Cooks
from obsyc.agent.cooking.plans.l4.plan import PlanEntry
def over(cooks: Cooks, entry: PlanEntry) -> bool:
    cooker = cooks.of(entry)
    return cooker is not None and cooker.status() is None""",
        """from obsyc.agent.cooking.plans.l4.limits import Limits
from obsyc.agent.cooking.plans.l4.places import Cooks
from obsyc.agent.cooking.plans.l4.plan import PlanEntry
def over(cooks: Cooks, entry: PlanEntry) -> bool:
    cooker = cooks.of(entry)
    return cooker is not None and bool(cooker.make(entry, Limits(), print).stop_reason)"""),
    "a place to cook opens a page of its own, and the next dish is looked for on it": (
        """from collections.abc import Callable
from obsyc.agent.cooking.dish.l4.cooker import Cooker, DishOrder, Made
from obsyc.agent.cooking.stock.allowance import Allowances
class Campfire:
    def make(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Made:
        return Made("")
def campfire() -> Cooker:
    return Campfire()""",
        """from collections.abc import Callable
from obsyc.agent.cooking.dish.l4.cooker import Cooker, DishOrder, Made
from obsyc.agent.cooking.stock.allowance import Allowances
class Campfire:
    own_page = True
    def make(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Made:
        return Made("")
def campfire() -> Cooker:
    return Campfire()"""),
    "a record is written over what the client has saved in between": (
        """def forget(key: str) -> None:
    LockedFiles(None, None).save("cuisine", key, {})""",
        """def forget(key: str) -> None:
    with locked_files("cuisine") as files:
        files.save("cuisine", key, {})"""),
    "nobody thought of a UID that does not read, and what was found goes into the record of somebody else": (
        """def whose(task: Task) -> str:
    return RunAccount(task.account_key).key""",
        """def whose(task: Task) -> str:
    return RunAccount(task.account_key, unread="refuse").key"""),
}


def test_the_type_check_refuses_what_does_harm_and_lets_the_other_way_pass(tmp_path):
    pytest.importorskip("ty")
    samples = {f"{kind}_{index}.py": source for index, pair in enumerate(PAIRS.values()) for kind, source in zip(("wrong", "right"), pair)}
    for name, source in samples.items():
        (tmp_path / name).write_text(f"{HEAD}\n{source}\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", "ty", "check", "--project", str(ROOT), "--python", sys.prefix, "--output-format", "concise",
                           *(str(tmp_path / name) for name in samples)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    refused = {name: re.findall(rf"{name}:\d+:\d+: (error\[[^\n]*)", done.stdout) for name in samples}
    assert [name for name, errors in refused.items() if name.startswith("right") and errors] == [], done.stdout
    for index, harm in enumerate(PAIRS):
        assert refused[f"wrong_{index}.py"], f"{harm}: nothing says so\n{done.stdout}{done.stderr}"
