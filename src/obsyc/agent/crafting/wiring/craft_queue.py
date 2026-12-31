"""Registers ``obsyc.craft_queue``."""

from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.crafting.l2.crafting import CraftTableVision
from obsyc.agent.crafting.l3.crafting import CraftMacros
from obsyc.agent.crafting.l4.craft_queue import craft_queue_task
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.item_lists import backpack_goods, living_items


def assemble(context) -> CraftMacros:
    return CraftMacros(CraftTableVision(runtime_adapter.runtime_ops(context), living_items()["furniture"].names,
                                      backpack_goods()["planting"].names))


@agent_action("obsyc.craft_queue")
class CraftQueueAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "家具制作参数")
        return craft_queue_task(assemble(context), params)
