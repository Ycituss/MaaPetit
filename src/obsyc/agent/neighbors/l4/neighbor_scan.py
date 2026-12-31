"""扫描友邻喜好: which gift preferences of the neighbors the player has found out, for the client to show.

Plan: see whose account it is → open 星湾 and there 资料 → from the first neighbor to the last, read
喜爱, 好感 and 反感. Nothing is changed in the game and nothing is guessed: what could not be told is
left out, so the client keeps what it knew about it. A neighbor whose page is not clear does not end
the scan. The last line names them, and those on the list whose page did not come up.

The result goes to ``cache/neighbor-scan.json`` (``task_report``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from obsyc.agent.layers.l3.coverage import Part
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4.task_params import read_session, refuse_unknown
from obsyc.agent.layers.l4.task_report import run_task
from obsyc.agent.neighbors.l3.neighbors import NeighborMacros, NeighborReading
from obsyc.agent.runtime_paths import cache_path
from obsyc.agent.shared.l4.reading import KeptReport

LABEL = "友邻喜好扫描"


def report_path() -> Path:
    return cache_path("neighbor-scan.json")


class NeighborReport(KeptReport):
    """What this scan reports: whose account it is, and per neighbor (by the id of the handbook) and kind
    (``love``, ``like``, ``dislike``) whether each thing or tag was found out, in the keys of the record
    (``Gifts.key``). ``settled`` says who moved in, as far as that is certain."""

    def __init__(self, session: str, path: Path | None = None):
        super().__init__(LABEL, session, path or report_path())
        self._results: dict[str, Mapping[str, Mapping[str, bool]]] = {}
        self._settled: dict[str, bool] = {}

    def found(self) -> dict[str, Any]:
        return {**super().found(), "results": self._results, "settled": self._settled}

    def read(self, reading: NeighborReading) -> None:
        if reading.id is not None:
            if reading.found:
                self._results[reading.id] = reading.found
            if reading.settled is not None:
                self._settled[reading.id] = reading.settled
        self.publish(_summary(reading), required=True)


def _summary(reading: NeighborReading) -> str:
    if not reading.clear:
        return f"{reading.name} · 资料没读清，没有记下"
    if reading.id is None:
        return f"{reading.name} · 程序的资料里还没有这位友邻，没有记下"
    known = [found for kind in reading.found.values() for found in kind.values()]
    text = f"{reading.name} · 已解锁 {sum(known)} 条，未解锁 {len(known) - sum(known)} 条"
    if reading.settled is False:
        text += "，还没入住"
    names = [f"「{name}」" for name in reading.odd if name]
    if names:
        text += f"，{'、'.join(names)}不在程序的资料里"
    # Not both together: a picture that was not told mostly is what leaves an entry open.
    unsure = max(reading.left_open, len(reading.odd) - len(names))
    return text + (f"，{unsure} 条没认准" if unsure else "")


def scan_neighbors(macros: NeighborMacros, report: NeighborReport) -> str:
    """Read every neighbor and return how that went. Raises ``MacroFailed``; what was read before stays
    reported."""
    report.settle_account(macros.task, unread="refuse")
    report.note("正在打开星湾")
    covered = macros.read_all(report.read)
    readings = covered.seen if isinstance(covered, Part) else covered.all
    unclear = [reading.name for reading in readings if not reading.clear]
    if len(unclear) == len(readings):
        raise MacroFailed("友邻的资料都没读清，请确认游戏使用简体中文，并保持资料页打开。")
    said = f"读了 {len(readings) - len(unclear)} 位友邻。" + "".join(
        f"{what}：{'、'.join(names)}。" for what, names in (("没读清", unclear), ("没看到", macros.not_seen(readings))) if names)
    if isinstance(covered, Part):
        said += "没能确认友邻都看到了，可以再扫一次。"
        macros.task.log(f"没能确认友邻都看到了：{covered.missing}")
    return said


def neighbor_scan_task(macros: NeighborMacros, params: Mapping[str, Any]) -> bool:
    """The task ``obsyc.neighbor_scan`` (registered in ``neighbors.wiring``)."""
    try:
        session = read_session(params)
        refuse_unknown(params, ("session",))
    except ValueError as error:
        macros.task.log(f"{LABEL}未开始：{error}")
        return False
    report = NeighborReport(session)
    return run_task(macros.task, report, lambda: f"{LABEL}完成，{scan_neighbors(macros, report)}")


__all__ = ["MacroFailed", "NeighborReport", "neighbor_scan_task", "report_path", "scan_neighbors"]
