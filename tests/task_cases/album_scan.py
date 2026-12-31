"""「同步万象收藏」: the report, filled in with what the case says was read."""

from obsyc.agent.album.l2.album import ALBUM_SECTIONS
from obsyc.agent.album.l3.album import AlbumReading
from obsyc.agent.album.l4.album_scan import AlbumPlan, AlbumReport
from obsyc.agent.layers.l3.coverage import Part, Whole


def report(params, said):
    report, tabs = AlbumReport(AlbumPlan.parse(params)), {tab.key: tab for section in ALBUM_SECTIONS for tab in section.tabs}
    assert set(tabs) == set(params["tabs"])
    for key, page in said["results"].items():
        reading = AlbumReading(page["count"], page["total"], page["names"])
        report.read(tabs[key], Whole(reading) if page["whole"] else Part(reading, "没读全"), "")
    for key, count in said["skipped"].items():
        report.skip(tabs[key], count, "")
    report.account_certain, report.started_at = said["account_certain"], said["started_at"]
    return report
