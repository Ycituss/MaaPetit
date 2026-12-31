"""A plan on its way to the agent: it has to make something of every part of what the client sends.

``fixtures/plan_cases.json`` holds the client to what it sends for a saved plan (``client/tests/planCases.test.ts``).
A name only one of the two knows makes the option useless: the agent refuses what it has never heard of, and what nobody
sends does nothing.
"""

import json
from pathlib import Path

import pytest

from obsyc.agent.cooking.plans.l4.auto_cook import asked_for
from obsyc.agent.cooking.plans.l4.options import PARAMS, Findings, RequestRefused
from obsyc.agent.cooking.plans.l4.plan import read_plan
from obsyc.agent.cooking.plans.l4.reserve import read_settings
from obsyc.agent.cooking.recipe_facts import Recipes
from tests.test_task_cases import Sent

ROOT = Path(__file__).resolve().parents[1]
NODE = "Obsyc_AutoCook"
CASES = json.loads((Path(__file__).parent / "fixtures" / "plan_cases.json").read_text(encoding="utf-8"))
SENT = pytest.mark.parametrize("sent", [case["sent"] for case in CASES], ids=[case["says"] for case in CASES])


@pytest.fixture(scope="module")
def recipes():
    return Recipes.load()


def read(sent, recipes):
    """What the agent takes ``sent`` for: the run's settings and the dishes, or why it refuses."""
    found = Findings()
    try:
        settings = read_settings(sent, recipes, found)
        return settings, read_plan(sent, recipes, settings, dict, found)
    except RequestRefused as refused:
        return refused.lines


def one_less(parts):
    """``parts`` without each of them in turn; 0 portions say what none say."""
    return {name: {key: value for key, value in parts.items() if key != name} for name in parts if parts[name] != 0}


def set_by_the_task(part) -> set[str]:
    """The names that the node and its options set, wherever they stand."""
    if isinstance(part, list):
        return {name for one in part for name in set_by_the_task(one)}
    if not isinstance(part, dict):
        return set()
    return {*part.get(NODE, {}).get("custom_action_param", {}), *(name for one in part.values() for name in set_by_the_task(one))}


def test_every_setting_is_known_to_both_sides(recipes):
    files = [*(ROOT / "resource/pipeline").glob("**/*.json"), *(ROOT / "tasks").glob("*.json")]
    options = {name for path in files for name in set_by_the_task(json.loads(path.read_text(encoding="utf-8")))}
    assert "max_rounds" in options
    sent = options | {name for case in CASES for name in case["sent"]}
    assert set(PARAMS) == sent, "cooking/plans/l4/options.py names what the task's options and the cases send"
    asked = set()
    everything = Sent({name: None for name in PARAMS} | {"auto_miracle_feast_screenshot": True}, asked)
    asked_for(everything, recipes, dict, Findings())
    assert asked == set(PARAMS), "auto_cook.asked_for reads them, or what it calls"


def test_a_setting_of_a_dish_that_the_agent_cannot_tell_cooks_nothing(recipes):
    first, *others = CASES[0]["sent"]["plan"]
    refused = read({**CASES[0]["sent"], "plan": [{**first, "stars": 2}, *others]}, recipes)
    assert isinstance(refused, tuple) and "时鱼汤" in refused[0] and "「stars」" in refused[0]


@SENT
def test_every_part_counts(sent, recipes):
    first, *others = sent["plan"]
    less = one_less(sent) | {f"plan: {name}": {**sent, "plan": [dish, *others]} for name, dish in one_less(first).items()}
    assert [name for name, rest in less.items() if read(rest, recipes) == read(sent, recipes)] == []


@SENT
def test_the_options_of_the_task_say_the_same_as_text(sent, recipes):
    """自动流 keeps the list and the reserve as JSON text."""
    text = {name: json.dumps(sent[name], ensure_ascii=False) for name in ("plan", "reserve")}
    assert read({**sent, **text}, recipes) == read(sent, recipes)
