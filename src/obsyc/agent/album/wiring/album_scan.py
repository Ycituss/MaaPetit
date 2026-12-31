"""Registers ``obsyc.next.album_scan``."""

from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.album.l2.album import AlbumVision
from obsyc.agent.album.l3.album import AlbumMacros
from obsyc.agent.album.l4.album_scan import album_scan_task
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.layers.l1 import runtime_adapter
from obsyc.agent.registration import agent_action


def assemble(context) -> AlbumMacros:
    return AlbumMacros(AlbumVision(runtime_adapter.runtime_ops(context)))


@agent_action("obsyc.next.album_scan")
class AlbumScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "图鉴同步参数")
        return album_scan_task(assemble(context), params)
