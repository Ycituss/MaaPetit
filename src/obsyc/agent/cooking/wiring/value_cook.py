"""Registers ``obsyc.next.value_cook``."""

from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.cooking.value.l4.value_cook import value_cook_task
from obsyc.agent.cooking.wiring import kitchen as cooking
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.registration import agent_action


def assemble(context) -> cooking.Kitchen:
    return cooking.kitchen(runtime_adapter.runtime_ops(context))


@agent_action("obsyc.next.value_cook")
class ValueCookNextAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "性价比做饭参数")
        return value_cook_task(assemble(context), params)
