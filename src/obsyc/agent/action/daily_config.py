from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.message_log import write_message
from obsyc.agent.registration import agent_action


@agent_action("LogMessageAction")
class LogMessageAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param)
        msg = str(params.get("message") or "Obsyc ready")
        write_message(msg, msg)
        return CustomAction.RunResult(success=True)


@agent_action("obsyc.feature_settings")
class FeatureSettingsAction(CustomAction):
    """Settings carrier node (e.g., Obsyc_FocusLost) read by task_control."""

    def run(self, context, argv):
        del context, argv
        return CustomAction.RunResult(success=True)
