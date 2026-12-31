from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象。")
    return data


def parse_custom_param(payload, label: str = "参数") -> dict[str, Any]:
    value = json.loads(payload or "{}") if isinstance(payload, str) else payload
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label}必须是对象。")
    return value


def node_action_params(context, name: str) -> dict[str, Any]:
    node = context.get_node_data(name) or {}
    action = node.get("action", {})
    value = (action.get("param", {}).get("custom_action_param", {}) if isinstance(action, dict)
             else node.get("custom_action_param", {}))
    return parse_custom_param(value, f"{name} 的动作参数")


def mxu_config(root: Path) -> dict[str, Any] | None:
    from obsyc.agent.runtime_paths import data_directory

    path = data_directory(root) / "config" / "mxu-Obsyc.json"
    return read_json(path) if path.is_file() else None


def supports_foreground_inputs(controller):
    if not isinstance(controller, dict):
        return False
    if controller.get("type") == "Linux":
        linux = controller.get("linux")
        return isinstance(linux, dict) and linux.get("input") in {"Libei", "UInput", "Wlr"}
    if controller.get("type") == "MacOS":
        macos = controller.get("macos")
        return isinstance(macos, dict) and macos.get("input") == "GlobalEvent"
    if controller.get("type") != "Win32":
        return False
    win32 = controller.get("win32")
    allowed = {"Seize", "SeizeWithBlockInput"}
    return (isinstance(win32, dict) and win32.get("mouse") in allowed
            and win32.get("keyboard") in allowed)
