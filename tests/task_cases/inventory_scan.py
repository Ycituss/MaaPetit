"""「扫描料理库存」: the report, filled in with what the case says was found. ``test_cooking_inventory_scan.py`` reads the same from a list."""

from obsyc.agent.cooking.ingredients.l4.inventory_scan import InventoryReport, InventoryScan
from obsyc.agent.layers.l3.coverage import Part, Whole


def report(params, said):
    report, scan = InventoryReport(params["session"]), InventoryScan(said["items"], said["unresolved"], [])
    report.read(Whole(scan) if said["whole"] else Part(scan, ""))
    report.account_certain, report.started_at = said["account_certain"], said["started_at"]
    return report
