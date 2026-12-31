"""Standalone custom movement task: replay configured key presses/wait steps."""
from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.action.movement_steps import parse_movement_steps, run_movement_steps
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.registration import agent_action


@agent_action("obsyc.custom_movement")
class CustomMovementAction(CustomAction):
    def run(self, context, argv):
        runtime = Runtime(context)
        try:
            params = parse_custom_param(getattr(argv, "custom_action_param", None), "自定义移动参数")
            steps = parse_movement_steps(params)
        except ValueError as error:
            runtime.log(f"自定义移动：{error}")
            return False

        if not run_movement_steps(runtime, steps):
            if not runtime.stopped:
                runtime.log("自定义移动：移动失败，停止任务。")
            return False
        runtime.log(
            "自定义移动：已完成配置的移动操作。"
            if steps else "自定义移动：未配置移动步骤，未执行任何操作。"
        )
        return True
