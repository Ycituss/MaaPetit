"""A task that a page of the client starts, from what the page sends to what it gets back.

``fixtures/tasks`` has one case for each. The page is held to the same cases
(``client/tests/taskCases.test.ts``) and so is the host in between (``obsyc-web/src/cases.rs``). Where the agent is
right and the case is not, change the case: the tests of the other two then name what has to follow there.
"""

from functools import wraps
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from obsyc.agent import registration
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.layers.l4 import task_report
from tests._packages import NO_SETTING, registered_tasks, start
from tests.task_cases import names_in
from tests.test_layers_wiring import OnlyLogs

ROOT = Path(__file__).resolve().parents[1]
CASES = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "tests/fixtures/tasks").glob("*.json")}
REPORTING = [name for name, case in CASES.items() if "runs" in case]
WRITES_AS_IT_GOES = {"auto_cook", "value_cook"}  # what it made and used up is true after a stop as well, and the next round goes by it
# What the agent does in them
PARTS = {path.stem: import_module(f"tests.task_cases.{path.stem}")
         for path in (ROOT / "tests/task_cases").glob("*.py") if path.stem != "__init__"}


NODES = {node: parts for path in (ROOT / "resource/pipeline").glob("**/*.json")
         for node, parts in json.loads(path.read_text(encoding="utf-8")).items()}


def action_of(name):
    """The action that the node of a case runs."""
    return NODES.get(CASES[name]["entry"], {}).get("custom_action")


def test_every_task_has_a_case_and_the_node_the_page_starts_runs_it():
    assert sorted(registered_tasks()) == sorted(map(action_of, CASES)), (
        "each task has a case in tests/fixtures/tasks, and a node in resource/pipeline that runs it. A task that no page starts says "
        "its node there (entry), no_page, and params when it does not start without them")
    missing = {name for name in REPORTING if not hasattr(PARTS.get(name), "report")}
    assert missing == set(), "each needs a file in tests/task_cases with ``report``"


def test_every_task_reports_what_it_read_and_its_node_says_that_it_takes_a_session():
    """The host puts it into the record, for the next task of the queue as well as for a page. To a task that comes without a session, as
    out of the queue, it gives one when the node says so (``obsyc-obsyc/src/session.rs``), and else the task does not start."""
    assert set(CASES) - set(REPORTING) == WRITES_AS_IT_GOES, (
        "what a task read goes into its report (AccountReport, KeptReport), and its case says so in runs")
    without = {CASES[name]["entry"] for name in REPORTING if "session" not in NODES[CASES[name]["entry"]].get("custom_action_param", {})}
    assert without == set(), 'in resource/pipeline: "custom_action_param": { "session": "" }'
    assert all("session" in CASES[name]["params"] for name in REPORTING)


def test_a_task_is_found_wherever_it_is_registered_and_whatever_its_functions_are_called(monkeypatch):
    """Without a case nobody sees that a page sends what the task no longer takes."""
    class Tidy:
        def run(self, context, argv):
            return True

    Tidy.__module__ = "obsyc.agent.crafting.workbench"
    monkeypatch.setitem(registration._ACTION_TYPES, "obsyc.tidy", Tidy)
    with pytest.raises(AssertionError, match="each task has a case"):
        test_every_task_has_a_case_and_the_node_the_page_starts_runs_it()
    # One of the stable edition stands outside the features: it is asked for nothing.
    Tidy.__module__ = "obsyc.agent.action.tidy"
    test_every_task_has_a_case_and_the_node_the_page_starts_runs_it()


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSYC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)
    return tmp_path


# ── what the page sends ─────────────────────────────────────────────────
class Sent(dict):
    """What the page sends, and in ``asked`` every name in it that the agent asked for."""

    def __init__(self, sent, asked):
        super().__init__({name: watched(value, asked) for name, value in sent.items()})
        self._asked = asked

    def __getitem__(self, name):
        self._asked.add(name)
        return super().__getitem__(name)

    def get(self, name, default=None):
        self._asked.add(name)
        return super().get(name, default)

    def items(self):
        self._asked.update(self)
        return super().items()


def watched(value, asked):
    if isinstance(value, list):
        return [watched(part, asked) for part in value]
    return Sent(value, asked) if isinstance(value, dict) else value


def run(name, params, ops):
    return start(registered_tasks()[action_of(name)], params, ops)[0]


@pytest.mark.parametrize("name", REPORTING)
def test_the_agent_asks_for_all_the_page_sends_and_for_nothing_else(name, elsewhere):
    """A name the agent never heard of is refused, so a page that sends one makes the task useless."""
    asked = set()
    no_game = SimpleNamespace(stopped=False, log=lambda text: None, account_key=lambda: None)
    assert run(name, Sent(CASES[name]["params"], asked), no_game) is False
    assert (elsewhere / "cache" / CASES[name]["file"]).exists(), "it does not take what the page sends"
    assert asked == names_in(CASES[name]["params"])


def refuses(action, params):
    """Whether a task says which setting it does not know, before anything is done in the game."""
    only_logs = OnlyLogs()
    try:
        done, _ = start(action, {**params, NO_SETTING: True}, only_logs)
    except AssertionError:  # it began
        return False
    return done is False and NO_SETTING in only_logs.said[0]


@pytest.mark.parametrize("name", CASES)
def test_a_task_does_not_start_without_what_was_chosen(name, elsewhere):
    """Its page can be ahead of it."""
    assert refuses(registered_tasks()[action_of(name)], CASES[name].get("params", {}))
    assert not (elsewhere / "cache").exists()


def test_a_task_that_goes_on_without_a_setting_is_seen_and_a_new_setting_is_nobodys_business():
    """What it leaves out the player had chosen. How it says so is up to the task, and so is which settings it has."""
    def action(*known, says):
        def run(self, context, argv):
            ops = runtime_adapter.runtime_ops(context)
            unknown = [name for name in argv.custom_action_param if name not in known]
            if says and unknown:
                ops.log(f"这个版本没有「{unknown[0]}」，没有开始。")
                return False
            return ops.press("backpack").sent
        return type("Action", (), {"run": wraps(run)(lambda *_: None)})

    assert refuses(action("quick", says=True), {"quick": True})
    assert not refuses(action("quick", says=False), {"quick": True})


def test_the_agent_takes_as_much_as_the_page_sends():
    assert {name: case["most"] for name, case in CASES.items() if "most" in case} == {
        name: part.MOST for name, part in PARTS.items() if hasattr(part, "MOST")}


# ── what the page gets ──────────────────────────────────────────────────
@pytest.mark.parametrize("name", REPORTING)
def test_the_agent_reports_what_the_page_reads(name, elsewhere):
    """Filled in with what the case says was found, the report is that of the case. Only its log is in the agent's words."""
    for said in (run["report"] for run in CASES[name]["runs"]):
        report = PARTS[name].report(CASES[name]["params"], said)
        report.account = said["account"]
        report.finish(said["status"], "")
        written = json.loads((elsewhere / "cache" / CASES[name]["file"]).read_text(encoding="utf-8"))
        assert {**written, "lines": said["lines"]} == said
