from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent import video_annotations
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.registration import agent_action


def _execute_key_action(context, argv) -> bool:
    runtime = Runtime(context)
    try:
        param = parse_custom_param(argv.custom_action_param)
        action_name = param.get("name") or param.get("action")
        raw_key = param.get("key") or param.get("value")
        seconds = param.get("seconds")
        target = action_name or raw_key
        if not target:
            raise KeyError("缺少按键参数 name/action/key。")
        if seconds is not None:
            return runtime.hold_key(target, float(seconds))
        return runtime.press_key(target, post_delay=float(param.get("post_delay", 0.0)))
    except (ValueError, TypeError, KeyError) as error:
        runtime.log(f"游戏按键未执行：{error}")
        return False


@agent_action("obsyc.game_key")
class GameKeyAction(CustomAction):
    def run(self, context, argv: CustomAction.RunArg) -> bool:
        return _execute_key_action(context, argv)


@agent_action("obsyc.click_recognized")
class ClickRecognizedAction(CustomAction):
    def run(self, context, argv: CustomAction.RunArg) -> bool:
        runtime = Runtime(context)
        x, y, width, height = argv.box
        runtime._foreground_guard()
        point = (x + width // 2, y + height // 2)
        succeeded = bool(runtime.controller.post_click(*point).wait().succeeded)
        if succeeded:
            video_annotations.publish("click", (point,))
        return succeeded


@agent_action("PressConfiguredKeyAction")
class PressConfiguredKeyAction(CustomAction):
    def run(self, context, argv: CustomAction.RunArg) -> bool:
        return _execute_key_action(context, argv)
