from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.action.assist.hands import Hands
from obsyc.agent.action.assist.kinds import KINDS
from obsyc.agent.action.assist.loop import Loop
from obsyc.agent.registration import agent_action


@agent_action("obsyc.exploration")
class ExplorationAction(CustomAction):
    def run(self, context, argv):
        del argv
        return Loop(Hands(context), KINDS).run()
