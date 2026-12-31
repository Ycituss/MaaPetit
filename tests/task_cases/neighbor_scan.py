"""「扫描喜好」: the report, filled in with what the case says was found."""

from obsyc.agent.neighbors.l3.neighbors import NeighborReading
from obsyc.agent.neighbors.l4.neighbor_scan import NeighborReport


def report(params, said):
    report = NeighborReport(params["session"])
    for neighbor in {**said["results"], **said["settled"]}:
        report.read(NeighborReading("", neighbor, said["results"].get(neighbor, {}), said["settled"].get(neighbor)))
    report.account_certain, report.started_at = said["account_certain"], said["started_at"]
    return report
