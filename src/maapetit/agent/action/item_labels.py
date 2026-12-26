"""Windows-only, user-started inventory overlay. No game actions are issued."""
from __future__ import annotations

import subprocess

from maa.custom_action import CustomAction
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped
from maapetit.paths import app_root


@agent_action("maapetit.item_labels")
class ItemLabels(CustomAction):
    def run(self, context, argv) -> bool:
        runtime = Runtime(context, allow_background=True)
        if runtime.stopped:
            raise TaskStopped("任务已停止。")
        folder = app_root() / "item-labels"
        host = folder / "ItemLabels.exe"
        if not host.is_file():
            runtime.log("未找到 Windows 物品名浮窗。请检查构建目录中的 item-labels 文件夹。")
            return False
        runtime.log("物品名浮窗已启动。进入建设物品栏或背包即可显示，停止任务可关闭。")
        child = subprocess.Popen([str(host), "--maa"], cwd=folder, stdin=subprocess.PIPE)
        try:
            while child.poll() is None:
                if runtime.stopped:
                    raise TaskStopped("物品名浮窗已停止。")
                try:
                    child.wait(timeout=0.08)
                except subprocess.TimeoutExpired:
                    continue
            if child.returncode == 3:
                runtime.log("已有物品名浮窗在运行，请先从托盘退出另一版本。")
                return True
            if child.returncode:
                runtime.log("浮窗启动失败，请检查图标包和运行环境。")
                return False
            return True
        finally:
            # The read end is in the host. EOF also covers a terminated agent.
            if child.stdin is not None:
                child.stdin.close()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=2)
