"""What is decided in a round at the stove, as tables: a situation, and what comes of it. No picture and no input here; that the
steps ask and do as they are told is for the stove (``test_cooking_stove``)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.units import QUALITIES
from obsyc.agent.cooking.stove.l3.cook import CookEnded, CookOrder, CookRules, CookRun, RoundAgain
from obsyc.agent.cooking.stove.l3.cook_policy import CookPolicy
from obsyc.agent.cooking.stove.l3.cook_start import SlotCheck
from tests.cooking_stock_parts import slot_choice

CHOICE = slot_choice(0, "鲑鱼", ("鲑鱼",))
KEEP = ("鲑鱼",)  # some of it stays
OPEN = {"keep": KEEP, "slot_names": [["鲑鱼", "草鱼"], ["葱"]]}  # the first slot, left to the game, could take one of them
ON, DARK = SimpleNamespace(enabled=True), SimpleNamespace(enabled=False)


def test_daily_portions_follow_the_same_recipe_quality_as_the_plan():
    recipes = Recipes.load()
    for case in json.loads((Path(__file__).parent / "fixtures/cooking/proficiency.json").read_text(encoding="utf-8")):
        assert case["dish"] in recipes.dish_quality
        assert recipes.daily_portions(case["dish"]) == case["daily"]


def policy(rounds=0, portions=0, rules=None, **order):
    return CookPolicy(CookOrder(**{"keep": (), "max_rank": 1, **order}), CookRules(**(rules or {})), CookRun(rounds=rounds, portions=portions))


def came(left):
    """How a round is left: the reason for the end, "again", or None when it is not left."""
    return None if left is None else "again" if isinstance(left, RoundAgain) else left.reason


def shown(warning=None, button=ON, slots="", daily_full=False, choices=(), batch=5, bar="read", icons=None):
    """A picture before the click, by what is on it."""
    return SimpleNamespace(observation=None, warning=warning, button=button, slots=SlotCheck((), slots), daily_full=daily_full,
                           choices=[SimpleNamespace(verdict=verdict, describe=lambda: "第 1 格", record=dict) for verdict in choices],
                           batch=batch, bar=bar, icons=icons or {})


# ── how many portions ───────────────────────────────────────────────────

@pytest.mark.parametrize("order, made, stock, held, most", [
    # Nothing asked for: no limit, however many were made.
    ({}, 0, None, (), None), ({}, 25, None, (), None), ({"max_rounds": 3}, 5, None, (), None),
    # A target: full batches, then what is left.
    ({"max_portions": 12}, 0, None, (), 5), ({"max_portions": 12}, 10, None, (), 2),
    # The day's proficiency: its portions, then only singles.
    ({"singles_after": 5}, 0, None, (), 5), ({"singles_after": 5}, 3, None, (), 2), ({"singles_after": 5}, 5, None, (), 1),
    ({"singles_after": 5}, 9, None, (), 1), ({"singles_after": "always"}, 10, None, (), 1), ({"singles_after": 5, "max_portions": 6}, 5, None, (), 1),
    # Chosen ingredients: never more than a slot holds, nor than the stock allowed in all.
    ({"choices": [CHOICE]}, 0, None, (), 5), ({"choices": [CHOICE]}, 0, None, (5, 3), 3), ({"choices": [CHOICE]}, 5, 7, (5,), 2),
    ({"choices": [CHOICE], "rotate": True, "max_portions": 12}, 5, 7, (5,), 2), ({"choices": [CHOICE], "max_portions": 6}, 5, None, (5,), 1),
    # Kept back: 1 each where the game could make up a slot with it unseen, unless there is surely enough of what it shows.
    (OPEN, 0, None, (), 1), ({"keep": KEEP}, 0, None, (), 1), ({**OPEN, "max_portions": 12}, 0, None, (), 1),
    ({**OPEN, "lasts": True, "max_portions": 12}, 0, None, (), 5), ({**OPEN, "slot_names": [["草鱼"], ["葱"]]}, 0, None, (), None),
    ({**OPEN, "choices": [CHOICE]}, 0, None, (5,), 5), ({**OPEN, "keep": ()}, 0, None, (), None),
])
def test_how_many_portions_a_round_makes(order, made, stock, held, most):
    decides = policy(portions=made, **order)
    if stock is not None:
        decides.stock_allows(stock)
    assert (decides.portions(*held), decides.most) == (most, most)


@pytest.mark.parametrize("order, asks", [
    ({}, True), ({"max_portions": 12}, False), ({"max_portions": 12, "rotate": True}, True),
], ids=["as far as it goes", "the stock has to hold the target", "another ingredient may follow"])
def test_the_stock_says_how_far_a_dish_goes_as_it_was_first_read(order, asks):
    decides = policy(choices=[CHOICE], **order)
    assert decides.asks_stock is asks
    decides.stock_allows(7)
    assert decides.asks_stock is False


@pytest.mark.parametrize("made, rotate, end, spent", [
    (6, True, None, None), (7, True, "ingredients_exhausted", (0,)), (7, False, "ingredients_exhausted", ()),
], ids=["some left", "none, another may follow", "none"])
def test_a_dish_whose_ingredients_are_used_up_is_over(made, rotate, end, spent):
    decides = policy(portions=made, choices=[CHOICE], rotate=rotate)
    decides.stock_allows(7)
    left = decides.used_up((0,))
    assert (came(left), None if left is None else left.spent) == (end, spent)


@pytest.mark.parametrize("units, end", [((5, 1), None), ((5, 0), "ingredients_exhausted")])
def test_a_dish_with_an_empty_slot_is_over(units, end):
    assert came(policy(choices=[CHOICE]).filled(units)) == end


@pytest.mark.parametrize("order, raises, sets", [({}, True, True), ({}, False, False), ({"max_portions": 3}, False, True)],
                         ids=["as far as it goes", "as the game shows it", "to the target"])
def test_when_the_batch_is_set(order, raises, sets):
    decides = policy(rules={"auto_max": raises}, **order)
    decides.portions()
    assert decides.sets_batch is sets


@pytest.mark.parametrize("order, rounds, portions, end", [
    ({}, 40, 200, None), ({"max_rounds": 3}, 2, 10, None), ({"max_rounds": 3}, 3, 3, "max_rounds_reached"),
    ({"max_portions": 12}, 3, 11, None), ({"max_portions": 12}, 3, 12, "portions_reached"),
])
def test_when_a_dish_was_made_as_often_as_asked(order, rounds, portions, end):
    assert came(policy(rounds, portions, **order).another()) == end


@pytest.mark.parametrize("rotate, out, end, spent", [
    (True, True, "ingredients_exhausted", (0,)), (True, False, "ingredient_choice_failed", ()), (False, True, "ingredient_choice_failed", ()),
], ids=["another ingredient may follow", "it is there, but did not go in", "there is no other"])
def test_a_chosen_slot_without_its_ingredient(rotate, out, end, spent):
    left = policy(choices=[CHOICE], rotate=rotate).unfilled(0, "没有鲑鱼", out=out, spent=(0,))
    assert (left.reason, left.note, left.spent) == (end, "没有鲑鱼", spent)


# ── may 开始烹饪 be clicked ─────────────────────────────────────────────

FULL = {"stop_when_daily_full": True}


@pytest.mark.parametrize("picture, rules, order, most, answer", [
    ({}, {}, {}, None, "go"),
    ({"warning": SimpleNamespace(kind="high_quality"), "button": None}, {}, {}, None, "hq_warning_modal"),
    ({"button": None}, {}, {}, None, "cooking_ui_closed"), ({"button": DARK}, {}, {}, None, "ingredients_exhausted"),
    ({"slots": "purple_slot"}, {}, {}, None, "purple_slot"), ({"slots": "unknown_slot"}, {}, {}, None, "look again"),
    ({"daily_full": True}, FULL, {}, None, "daily_proficiency_full"), ({"daily_full": True}, {}, {}, None, "go"),
    ({"choices": [True, None]}, {}, {}, None, "look again"), ({"choices": [None, False]}, {}, {}, None, "ingredient_choice_failed"),
    # What is kept back, in a slot that is left to the game; the recipe may not be known. A chosen slot has its own share.
    ({"icons": {0: "草鱼", 1: "葱"}}, {}, OPEN, 1, "go"), ({"icons": {0: "鲑鱼", 1: "葱"}}, {}, OPEN, 1, "reserve_held"),
    ({"icons": {0: None, 1: "葱"}}, {}, OPEN, 1, "look again"), ({"icons": {1: "葱"}}, {}, OPEN, 1, "look again"),
    ({"icons": {0: "鲑鱼"}}, {}, {**OPEN, "lasts": True}, 5, "reserve_held"), ({"icons": {0: "鲑鱼"}}, {}, {**OPEN, "choices": [CHOICE]}, 5, "go"),
    ({"icons": {0: "葱", 3: "鲑鱼"}}, {}, {"keep": KEEP}, 1, "reserve_held"), ({"icons": {}}, {}, {"keep": KEEP}, 1, "look again"),
    ({"icons": {0: "葱"}}, {}, {"keep": KEEP}, 1, "go"), ({"icons": {}}, {}, {}, 1, "quantity_not_set"),
    # The batch counts only when it is limited.
    ({"batch": None, "bar": "unread"}, {}, {}, None, "go"), ({"batch": None, "bar": "unread"}, {}, {}, 5, "look again"),
    ({"batch": 4}, {}, {}, 3, "quantity_not_set"), ({"batch": 3}, {}, {}, 3, "go"),
    ({"batch": 1, "bar": "none"}, {}, {}, 3, "go"), ({"batch": 1, "bar": "none"}, {}, {"bar_expected": True}, 3, "batch_bar_missing"),
])
def test_what_a_picture_before_the_click_comes_to(picture, rules, order, most, answer):
    decides, seen = policy(rules=rules, **order), shown(**({"batch": most or 5} if "icons" in picture and order else {}), **picture)
    decides.most = most
    verdict = decides.may_start(seen)
    assert ("go" if verdict.go else "look again" if verdict.unsure else came(decides.refusal(seen, verdict))) == answer


@pytest.mark.parametrize("fact", ["slot_quality", "chosen_slots", "kept_back", "batch_read"])
def test_what_one_picture_leaves_unsure_gets_two_more_in_a_round(fact):
    decides = policy()
    assert [decides.another_look(fact) for _ in range(3)] == ["1/2", "2/2", ""]
    decides.another()
    assert decides.another_look(fact) == "1/2"


@pytest.mark.parametrize("order, count, clicked, after", [
    ({"max_portions": 3}, 3, False, None), ({"max_portions": 3}, None, False, None), ({"max_portions": 3}, 4, False, "quantity_not_set"),
    # Only cooked to fill the day, a dish does not end for its batch. Once it was clicked, nothing is tried on a guess.
    ({"singles_after": 2}, 4, False, "again"), ({"singles_after": 2}, 4, True, "quantity_not_set"),
])
def test_a_batch_that_shows_more_than_the_round_may_make(order, count, clicked, after):
    decides = policy(**order)
    decides.portions()
    if clicked:
        decides.clicked(count)
    assert came(decides.batch_set(count)) == after
    if after == "again":
        assert decides.portions() == 2


@pytest.mark.parametrize("order, stock, known, then", [
    ({}, None, 5, "batch_unsafe"), ({"max_portions": 7}, None, 5, "batch_unsafe"), ({"choices": (CHOICE,)}, 7, 5, "batch_unsafe"),
    ({"choices": (CHOICE,)}, 20, 5, "batch_unsafe"), (OPEN, None, 5, "batch_unsafe"),
], ids=["the day alone limits the batch", "so many may be made", "chosen slots limit them", "with enough in them", "one a round, or a kept one could hide"])
def test_what_is_left_once_the_batch_cannot_be_had_for_the_day(order, stock, known, then):
    run = CookRun(rounds=1, portions=5)
    decides = CookPolicy(CookOrder(**{"singles_after": 5, "max_rank": 1, "keep": (), **order}), CookRules(), run)
    if stock is not None:
        decides.stock_allows(stock)
    decides.portions()
    assert (came(decides.batch_set(5)), run.portions) == ("again", known)
    decides.portions()
    assert came(decides.batch_set(5)) == then


# ── the click, and what comes of it ─────────────────────────────────────

@pytest.mark.parametrize("quality, stuck, answer", [
    ("white", False, "hq_warning_modal"), ("blue", False, "hq_warning_modal"), ("purple", False, None), ("gold", False, None),
    ("gold", True, "hq_confirm_no_response"), ("blue", True, "hq_warning_modal"),
])
def test_what_the_question_about_quality_gets_for_an_answer(quality, stuck, answer):
    assert came(policy(max_rank=QUALITIES.index(quality)).question("high_quality", stuck=stuck)) == answer


def test_a_yes_is_told_once_a_cook():
    run = CookRun()
    decides = CookPolicy(CookOrder(max_rank=3, keep={}), CookRules(), run)
    assert [bool(decides.confirmed("high_quality")) for _ in range(3)] == [True, False, False]
    assert run.hq_confirms == 3


def test_a_question_nobody_asked_for_is_never_confirmed():
    assert came(policy(max_rank=3).question_unasked("high_quality")) == "hq_warning_modal"


@pytest.mark.parametrize("did_nothing, clicks, after", [
    (True, 1, None), (True, 2, "cook_start_no_response"), (False, 1, "cook_start_unknown"), (False, 2, "cook_start_unknown"),
], ids=["once more", "not a third time", "it may have cooked", "either may have cooked"])
def test_a_menu_that_stays_up_after_the_click(did_nothing, clicks, after):
    decides = policy()
    for _ in range(clicks):
        decides.clicked(None)
    assert came(decides.click_again(did_nothing)) == after
    assert came(decides.never_began(did_nothing)) == ("cook_start_no_response" if did_nothing else "cook_start_unknown")


@pytest.mark.parametrize("first, now, after", [(5, 5, None), (5, 3, "quantity_not_set"), (None, None, None)])
def test_a_second_click_is_for_the_same_batch(first, now, after):
    decides = policy()
    decides.clicked(first)
    assert came(decides.other_batch(now)) == after


def test_check_the_full_message_before_declaring_the_fifth_extra_portion_lost():
    decides = policy(portions=8, rules=FULL, singles_after=3)
    assert came(decides.against_menu(shown(daily_full=True))) == "daily_proficiency_full"
    assert came(decides.against_menu(shown())) == "daily_unconfirmed"
    assert policy(portions=15, rules=FULL, singles_after="always").against_menu(shown()) is None


def test_a_picture_that_goes_stale_before_the_click_is_checked_again_twice_running():
    decides = policy()
    assert [came(decides.not_clicked()) for _ in range(3)] == ["again", "again", "start_stale"]
    decides = policy()
    decides.not_clicked()
    decides.clicked(5)  # the next one went out
    decides.another()
    assert [came(decides.not_clicked()) for _ in range(2)] == ["again", "again"]
    decides.clicked(5)
    assert came(decides.not_clicked()) == "start_stale"  # a second click of the same round


@pytest.mark.parametrize("batch, made", [(5, 5), (1, 1), (None, 0)], ids=["a full batch", "one", "nobody read it"])
def test_what_a_round_counts(batch, made):
    run = CookRun(rounds=2, portions=7)
    decides = CookPolicy(CookOrder(max_rank=1, keep=()), CookRules(), run)
    decides.clicked(batch)
    assert (decides.cooked(), run.rounds, run.portions) == (made, 3, 7 + made)


@pytest.mark.parametrize("end", ["went_dark", "backpack_full", "never_came_back"])
def test_a_round_that_does_not_come_back_is_not_counted(end):
    run = CookRun(rounds=2, portions=7)
    decides = CookPolicy(CookOrder(max_rank=1, keep=()), CookRules(), run)
    decides.clicked(5)
    assert isinstance(getattr(decides, end)(), CookEnded)
    assert (run.rounds, run.portions) == (2, 7)


# ── what is told of the portions ────────────────────────────────────────

@pytest.mark.parametrize("rounds, said", [
    ([(0, 5, False), (5, 1, False), (6, 1, False)], ["", "每轮只做 1 份", ""]),
    ([(0, 1, True), (1, 1, True), (2, 5, False), (7, 5, False)], ["没有数量条", "", "数量条出现了", ""]),
], ids=["cooked for the day", "a dish that comes to 掌握"])
def test_what_decides_the_batch_is_told_once_a_change(rounds, said):
    run = CookRun()
    order = CookOrder(singles_after=5, max_rank=1, keep=()) if said[0] == "" else CookOrder(max_portions=12, max_rank=1, keep=())
    decides = CookPolicy(order, CookRules(), run)
    for (made, batch, bare), words in zip(rounds, said, strict=True):
        run.portions = made
        told = decides.remarks(batch, bare=bare)
        assert (len(told) == 1 and words in told[0]) if words else not told, told
