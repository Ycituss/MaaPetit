"""Obsyc MCP server: lets a user's own AI tool help with first-time setup.

Speaks MCP over stdio with the standard library only, so the bundled Python runs it.
Reading is always available. Writing needs --allow-write and the app to be closed,
because the app keeps its config in memory and would overwrite the change on save.
Nothing here starts tasks, controls the game or contacts the network.
"""
import argparse
import io
import json
import sys

import obsyc.mcp.shared as shared
import obsyc.mcp.task_schema as task_schema
from .shared import PROTOCOL_VERSION, ToolError, InvalidParamsError
from .manual import read_manual
from .queries import get_setup_status, list_tasks, list_presets, get_task_options
from .mutations import (
    set_task_enabled,
    add_task,
    remove_task,
    reorder_tasks,
    apply_preset,
    set_task_option,
    set_game_keys,
)


PAGE = {"type": "string", "description": "来自 get_setup_status 的配置页名称或 ID。同名时请使用唯一的配置页 ID。"}
TASK = {"type": "string", "description": "任务名，来自 list_tasks"}
MERGE = {
    "type": "boolean",
    "default": False,
    "description": "仅 input/hotkey 可传 true，只修改指定字段，保留同组其余字段。默认 false，省略的普通字段会恢复默认值。",
}
TASK_SELECTORS = {
    "task_id": {"type": "string", "description": "可选。配置页内的任务 ID，用于区分同名任务。"},
    "index": {"type": "integer", "minimum": 0, "description": "可选。任务在当前可见队列中的位置，从 0 开始。"},
}
READ_TOOLS = {
    "get_setup_status": (get_setup_status, "首先调用。返回版本、软件是否运行、能否写入、现有配置页和任务，以及开始前要向用户确认的事项。", {}, []),
    "list_tasks": (list_tasks, "列出面向用户的全部任务及其说明和选项。", {}, []),
    "list_presets": (list_presets, "列出 interface.json 中面向用户的全部任务预设（名称、显示名、简介及包含的任务概要，加密敏感字段自动脱敏）。", {}, []),
    "get_task_options": (
        get_task_options,
        "返回任务的选项、可选值和默认值。提供 page 时同时返回当前值，遇到同名任务请加 task_id 或 index。",
        {"task": TASK, "page": PAGE, **TASK_SELECTORS},
        ["task"],
    ),
    "read_manual": (
        read_manual,
        "读取中文用户手册（优先读取 docs/zh-cn/manual/ 分页目录，不存在时回退 docs/manual.md）。不带 section 时返回章节列表与页面索引；带 section 时依次按页面 slug/文件名、页面标题或二级标题（精确或前缀）返回正文。",
        {"section": {"type": "string", "description": "可选。页面 slug（如 manual/features/fishing 或 fishing）、页面标题（如 自动钓鱼）或二级标题。"}},
        [],
    ),
}
WRITE_TOOLS = {
    "set_task_enabled": (
        set_task_enabled,
        "勾选或取消勾选任务。遇到同名任务请加 task_id 或 index。需要先取得用户同意。",
        {"page": PAGE, "task": TASK, **TASK_SELECTORS, "enabled": {"type": "boolean"}},
        ["page", "task", "enabled"],
    ),
    "add_task": (add_task, "把任务添加到配置页末尾。需要先取得用户同意。", {"page": PAGE, "task": TASK}, ["page", "task"]),
    "remove_task": (
        remove_task,
        "从配置页移除一个任务。可通过 task（任务名）、task_id（任务唯一 ID）或 index（0 开始的队列位置）定位；若存在多个同名任务，需用 task_id 或 index 精确定位。需要先取得用户同意。",
        {
            "page": PAGE,
            "task": {"type": "string", "description": "可选。任务名，来自 list_tasks 或 get_setup_status。"},
            **TASK_SELECTORS,
        },
        ["page"],
    ),
    "reorder_tasks": (
        reorder_tasks,
        "调整配置页任务队列顺序。支持两种方式二选一：① 传 order 指定完整新顺序（0-based 索引数组、任务 ID 数组或无重名时的任务名数组，必须与当前队列一一对应且无重复/遗漏）；② 传 from_index 与 to_index 将单个任务移动到目标位置。需要先取得用户同意。",
        {
            "page": PAGE,
            "order": {
                "type": "array",
                "items": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]},
                "description": "可选。完整的新队列顺序：0-based 索引数组、任务 ID 数组或（无重名时）任务名数组。与 from_index/to_index 二选一。",
            },
            "from_index": {"type": "integer", "minimum": 0, "description": "可选。要移动任务的当前 0-based 位置索引，需与 to_index 配合使用。"},
            "to_index": {"type": "integer", "minimum": 0, "description": "可选。目标 0-based 位置索引，需与 from_index 配合使用。"},
        },
        ["page"],
    ),
    "apply_preset": (
        apply_preset,
        "将任务预设应用到指定配置页。默认 mode='replace'（与桌面端一致，替换任务队列并保留同名任务的已加密敏感字段）；传 mode='append' 仅追加当前配置页尚未包含的预设任务。需要先取得用户同意。",
        {
            "page": PAGE,
            "preset": {"type": "string", "description": "预设名称（name），来自 list_presets。"},
            "mode": {
                "type": "string",
                "enum": ["replace", "append"],
                "description": "可选，默认 replace。replace 替换当前配置页的任务队列；append 保留现有任务并追加预设中尚未存在的任务。",
            },
        },
        ["page", "preset"],
    ),
    "set_task_option": (
        set_task_option,
        "修改任务选项。遇到同名任务请加 task_id 或 index。switch 传布尔值，select 传 case 名，checkbox 传 case 名数组，"
        "input/hotkey 传字段对象，局部更新时传 merge=true（加密敏感字段不可修改，自动保留原有密文）。需要先取得用户同意。",
        {"page": PAGE, "task": TASK, **TASK_SELECTORS, "option": {"type": "string"}, "value": {}, "merge": MERGE},
        ["page", "task", "option", "value"],
    ),
    "set_game_keys": (set_game_keys, "修改全局游戏键位选项（如 GameKey_Skip）。select 用 value 传 case 名，input/hotkey 用 value 或 values 其中一项传字段对象。需要先取得用户同意。",
                      {"option": {"type": "string"}, "value": {}, "values": {"type": "object"}, "merge": MERGE}, ["option"]),
}


def tools():
    return {**READ_TOOLS, **(WRITE_TOOLS if shared.ALLOW_WRITE else {})}


def schema(name, entry):
    _, description, properties, required = entry
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}


def handle(message):
    method = message.get("method")
    params = message.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        raise InvalidParamsError("params must be an object")
    if method == "initialize":
        return {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                "serverInfo": {"name": "obsyc", "version": task_schema.load_interface()["version"]},
                "instructions": "帮助用户完成 Obsyc 的首次配置。先调用 get_setup_status。修改配置前先说明要改什么并取得同意。这里不能启动任务或操作游戏。"}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [schema(name, entry) for name, entry in tools().items()]}
    if method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str):
            return text_result("工具名 name 需要是字符串。", True)
        entry = tools().get(name)
        if not entry:
            return text_result(f"没有工具 {name}。", True)
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return text_result("工具参数 arguments 需要是 JSON 对象。", True)
        handler, _, properties, required = entry
        for key, value in arguments.items():
            if key not in properties:
                return text_result(f"工具 {name} 不支持参数 {key!r}，请通过 tools/list 查看可用参数。", True)
            if value is None and key not in required:
                continue  # Optional arguments accept null as their default.
            expected_type = properties[key].get("type")
            if expected_type == "string" and not isinstance(value, str):
                return text_result(f"{key} 需要是字符串。", True)
            if expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                return text_result(f"{key} 需要是整数。", True)
            if expected_type == "boolean" and not isinstance(value, bool):
                return text_result(f"{key} 需要 true 或 false。", True)
            if expected_type == "array" and not isinstance(value, list):
                return text_result(f"{key} 需要是数组。", True)
        try:
            return text_result(json.dumps(handler(arguments), ensure_ascii=False, indent=2))
        except ToolError as error:
            return text_result(str(error), True)
        except KeyError as error:
            return text_result(f"缺少参数 {error}。", True)
        except (OSError, ValueError) as error:
            return text_result(f"读取或写入失败：{error}", True)
    raise LookupError(method)


def text_result(text, is_error=False):
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def main():
    # argparse prints the Chinese --help text during parsing, before the stdio loop.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-write", action="store_true", help="允许修改配置；默认只读")
    shared.ALLOW_WRITE = parser.parse_args().allow_write
    if isinstance(sys.stdin, io.TextIOWrapper):
        sys.stdin.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or "id" not in message:
            continue  # Ignore non-object frames and notifications.
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message)
        except InvalidParamsError as error:
            reply["error"] = {"code": -32602, "message": str(error)}
        except LookupError:
            reply["error"] = {"code": -32601, "message": f"Method not found: {message.get('method')}"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)
