"""Registers ``obsyc.next.cooking_inventory_scan``."""

from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.cooking.ingredients.l4.inventory_scan import inventory_scan_task
from obsyc.agent.cooking.wiring import kitchen as cooking
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.registration import agent_action


def assemble(context):
    return cooking.ingredient_list_macros(runtime_adapter.runtime_ops(context))


@agent_action("obsyc.next.cooking_inventory_scan")
class CookingInventoryScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "库存扫描参数")
        return inventory_scan_task(assemble(context), params)
