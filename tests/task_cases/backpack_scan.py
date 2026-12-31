"""「扫描背包」: the report, filled in with what the case says was found."""

from dataclasses import fields

from obsyc.agent.shared.backpack_tabs import BACKPACK_TABS
from obsyc.agent.backpack.l3.backpack import BackpackItem, BackpackReading
from obsyc.agent.backpack.l4.backpack_scan import BackpackPlan, BackpackReport
from obsyc.agent.layers.l3.coverage import Part, Whole
from tests.task_cases import names_in


def report(params, said):
    report = BackpackReport(BackpackPlan.parse(params))
    assert [tab.key for tab in BACKPACK_TABS] == params["tabs"]
    assert {part.name for part in fields(BackpackItem)} <= names_in(said)
    for tab in BACKPACK_TABS:
        page = said["results"][tab.key]
        reading = BackpackReading(len(page["items"]) + page["unknown"], [BackpackItem(**item) for item in page["items"]], page["unknown"])
        report.read(tab, Part(reading, "") if page["cells"] is None else Whole(reading), "")
    report.account_certain, report.started_at = said["account_certain"], said["started_at"]
    return report
