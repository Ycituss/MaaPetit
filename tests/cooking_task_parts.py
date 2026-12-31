"""For the tests of 自动做菜 (``cooking.plans``): an account without a record, and a run of a plan with
everything it needs."""

from types import SimpleNamespace

from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.plans.l4.places import Cooks, at_the_stove, in_free_cooking
from obsyc.agent.cooking.plans.l4.plan import Plan
from obsyc.agent.cooking.plans.l4.plan_run import PlanRun
from obsyc.agent.cooking.recipes.l4.listed_dishes import ListedDishes
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stove.l4.cooker import StoveCooker
from obsyc.agent.cooking.stove.l4.selected import run_single
from obsyc.agent.cooking.stove.l4.stove import Stove

STOCK = ("count", "usable", "has_any", "for_tray")  # what is asked of the ledger


class FakeAccount(Account):
    """An account whose record knows nothing and keeps nothing, but for ``answers``: its own, and those of its ledger."""

    def __init__(self, **answers):
        super().__init__(SimpleNamespace(account_key=lambda: None))
        self._ledger = Ledger()
        for name, answer in answers.items():
            setattr(self._ledger if name in STOCK else self, name, answer)

    @property
    def stock(self):
        return self._ledger

    def _recipe(self, name):
        return None

    def collected(self, name):
        return False

    def update_stock(self, readings, log):
        pass

    def consume(self, used, log):
        return []

    def mark_learned(self, name, category, log, *, explored):
        if explored:
            self._taught.add(name)
        self.mark(name, explored)

    def mark(self, name, explored):
        """A dish the task found learned, or taught the game (``explored``)."""


def logged(result):
    """What the log has of each dish of a plan."""
    return [made.logged(dish) for dish, made in result.dishes]


def on_overlay(result, text):
    """The same for the overlay, in the language of ``text``."""
    return [made.shown(dish, text) for dish, made in result.dishes]


class ListRun(PlanRun):
    """A run that takes the entries of its plan as they are."""

    def run(self, plan):
        return super().run(plan if isinstance(plan, Plan) else Plan(plan))


def at_stove(macros, account, settings):
    """The stove of a run with these settings."""
    return Stove(macros, account, settings.rules, settings.text)


def cook_selected(macros, show, settings, account):
    """One cook of the dish that is selected already."""
    return run_single(at_stove(macros, account, settings), show, settings.limits, portions=settings.max_portions, rounds=settings.max_rounds)


def plan_run(recipe_list, stove, recipes, settings, show=lambda text: None, *, account=None, free=None, unlocker=None):
    """A run over the recipe list and the stove given; ``free`` cooks the dishes made only in free cooking, and ``unlocker`` explores."""
    account = account or FakeAccount()
    cooks = Cooks(recipes, {at_the_stove: StoveCooker(at_stove(stove, account, settings), recipes), **({in_free_cooking: free} if free else {})}, unlocker)
    return ListRun(stove.task, ListedDishes(recipe_list, recipes, settings.text), cooks, settings, show, account)
