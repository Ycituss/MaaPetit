"""What the game puts into a slot again after a round (``cooking.stock.refill``), and that a run keeps in mind what the slots of a dish hold
from one cook to the next (``cooking.stove.l4.stove``)."""

from types import SimpleNamespace

import pytest

from obsyc.agent.cooking.dish.l4.cooker import NotCooked
from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.ledger import Badge
from obsyc.agent.cooking.stock.units import StackKey
from obsyc.agent.cooking.stove.l3.cook import CookOrder, CookRules, CookRun
from obsyc.agent.cooking.stove.l4.stove import Stove
from obsyc.agent.layers.l3.coverage import Part, Whole
from tests.cooking_stock_parts import found, slot_choice, stacks, survey
from tests.cooking_task_parts import FakeAccount

FISH = "花鳅"


def test_the_lowest_level_goes_first_and_there_the_fullest_stack():
    there = stacks(FISH, (2, 0, 25), (1, 0, 9), (3, 0, 4), (1, 0, 40), (1, 0, None))
    assert [(stack.key.stars, stack.count) for stack in sorted(there, key=refill.order)] == [(1, 40), (1, 9), (1, None), (2, 25), (3, 4)]


@pytest.mark.parametrize("there, chosen, instead, lasts", [
    (((1, 0, 9), (1, 0, 40), (2, 0, 25)), 1, None, 49),  # it takes what was chosen until that is gone
    (((1, 0, 9), (2, 0, 25)), 2, 1, 25),
    (((1, 0, None), (2, 0, 25)), 2, 1, 25),  # one whose count did not read is there all the same
    (((1, 0, 0), (2, 0, 25)), 2, 1, 25),  # and one that a slot holds all of
    (((2, 0, 25), (3, 0, 4)), 2, None, 25),
    ((), 2, None, 0),
])
def test_a_slot_is_left_to_the_game_while_that_takes_what_was_chosen(there, chosen, instead, lasts):
    key = StackKey(0, chosen, FISH)
    assert (refill.instead_of(key, stacks(FISH, *there)), refill.lasts(stacks(FISH, *there), key)) == (instead, lasts)


def test_a_slot_is_alone_when_no_other_one_takes_the_ingredient():
    assert refill.alone(0, FISH, [(FISH, "芒果"), ("芒果",)])
    assert not refill.alone(0, FISH, [(FISH,), ("芒果", FISH)])
    assert not refill.alone(0, FISH, [])  # nobody knows what the others take


class Macros:
    """The stove's macros, which note what the slots were said to hold."""

    def __init__(self, lists=None):
        self.held, self.read = [], []
        self.task = SimpleNamespace(log=lambda text: None)
        self.slots = None if lists is None else SimpleNamespace(survey_selected=self._survey)
        self._lists = lists or {}

    def _survey(self, choices, names, plain):
        self.read.append((set(names), set(plain)))
        return {name: self._lists[name] for name in names}

    def cook(self, order, rules, *, stock, listener):
        self.held.append(list(order.held))
        return CookRun(slots=[f"slot of cook {len(self.held)}"])


def test_a_cook_goes_on_with_what_the_slots_of_the_dish_hold():
    macros, badge = Macros({FISH: Whole(survey(FISH, (1, 0, 9)))}), Badge(StackKey(0, 1, FISH), 5, 9)
    stove, order = Stove(macros, FakeAccount(), CookRules()), CookOrder(5, max_rank=0, keep=())  # type: ignore[arg-type]
    cook = lambda: stove.cook(order, lambda run: None)
    cook(), cook()
    assert macros.held == [[], ["slot of cook 1"]]
    stove.other_dish()
    cook()
    assert macros.held[-1] == []
    # The lists show again what is there: nobody knows what was put in or taken out since.
    stove.read_stock([slot_choice(0, FISH, (FISH,))], {FISH}, lambda text: None, again=True)
    cook()
    assert macros.held[-1] == []
    # Which stack a slot was seen to hold is true until the next cook fills it.
    stove.account.stock.saw({FISH: survey(FISH, (1, 0, 9), badge=badge)})
    assert stove.account.stock.in_slots({FISH}) == {FISH}
    cook()
    assert stove.account.stock.in_slots({FISH}) == set() and stove.account.stock.shown(FISH) is not None


def test_a_list_is_read_once_in_a_run_and_nobody_goes_by_what_cannot_be_so():
    macros, said = Macros({FISH: Whole(survey(FISH, (1, 0, 9), (1, 3, 40))), "芒果": Part(survey("芒果", (0, 0, 7)), "没翻到底")}), []
    stove, choices = Stove(macros, FakeAccount(), CookRules()), [slot_choice(0, FISH, (FISH, "芒果"))]  # type: ignore[arg-type]
    read = stove.read_stock(choices, {FISH, "芒果"}, said.append, plain={"芒果"},
                            believe=lambda name, shown: survey(name, *(stack for stack in found(shown) if stack[1] == 0)))
    assert read == {FISH: Whole(survey(FISH, (1, 0, 9))), "芒果": Part(survey("芒果", (0, 0, 7)), "没翻到底")}
    assert found(stove.account.stock.shown(FISH)) == [(1, 0, 9)] and stove.account.stock.shown("芒果") is None  # seen in part only
    assert stove.read_stock(choices, {FISH}, said.append) == {}
    assert macros.read == [({FISH, "芒果"}, {"芒果"})] and said == ["检查所用食材的库存"]
    stove.read_stock(choices, {FISH}, said.append, again=True)
    assert len(macros.read) == len(said) == 2
    with pytest.raises(NotCooked, match="缺少食材图标"):
        Stove(Macros(), FakeAccount(), CookRules()).read_stock(choices, {FISH}, said.append)  # type: ignore[arg-type]
