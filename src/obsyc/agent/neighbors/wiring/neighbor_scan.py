"""Registers ``obsyc.neighbor_scan``."""

from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.neighbors.gifts import gift_icons, neighbor_gifts
from obsyc.agent.neighbors.l2.neighbors import NeighborVision
from obsyc.agent.neighbors.l3.neighbors import NeighborMacros
from obsyc.agent.neighbors.l4.neighbor_scan import neighbor_scan_task
from obsyc.agent.registration import agent_action


def assemble(context) -> NeighborMacros:
    return NeighborMacros(NeighborVision(runtime_adapter.runtime_ops(context), gift_icons()), neighbor_gifts())


@agent_action("obsyc.neighbor_scan")
class NeighborScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "友邻喜好扫描参数")
        return neighbor_scan_task(assemble(context), params)
