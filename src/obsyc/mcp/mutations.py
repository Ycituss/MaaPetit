from collections.abc import Callable
from functools import wraps

import obsyc.mcp.config_store as config_store
import obsyc.mcp.task_schema as task_schema
from .shared import ToolError
from .task_schema import (
    visible,
    canonical_task_name,
    task_definitions,
    option_keys,
    _visible_task_entries,
    _locate_task,
    _page_controller,
    _task_enabled,
    _summarize_page_tasks,
    _find_duplicates,
    _new_task_id,
    _initialize_option_values,
    _convert_preset_option_value,
    _preserve_task_secrets,
    _visible_presets,
    _redact_option_value,
    page_of,
    task_of,
    checked_value,
)


def _write_tool[A, R](operation: Callable[[A, dict[str, object]], R]) -> Callable[[A], R]:
    """Hold the writer lock from loading the snapshot through saving and backup."""
    @wraps(operation)
    def invoke(args: A) -> R:
        with config_store.writable_config() as config:
            return operation(args, config)
    return invoke


@_write_tool
def set_task_enabled(args, config):
    page = page_of(config, args["page"])
    interface = task_schema.load_interface()
    task_name = canonical_task_name(args["task"])
    definitions = task_definitions(interface)
    definition = definitions.get(task_name)
    if not definition or not visible(definition):
        raise ToolError(f"没有任务 {args['task']}，可以先调用 list_tasks。")
    task = task_of(page, task_name, definitions, task_id=args.get("task_id"), index=args.get("index"))
    if not isinstance(args["enabled"], bool):
        raise ToolError("enabled 需要 true 或 false。")
    task["enabled"] = args["enabled"]
    controller = _page_controller(page, interface)
    overrides = task.get("enabledByController")
    if isinstance(overrides, dict) and controller in overrides:
        overrides[controller] = args["enabled"]
    return {"task": task_name, "enabled": args["enabled"], "backup": config_store.save_config(config)}


@_write_tool
def add_task(args, config):
    page = page_of(config, args["page"])
    interface = task_schema.load_interface()
    task_name = canonical_task_name(args["task"])
    definition = task_definitions(interface).get(task_name)
    if not definition or not visible(definition):
        raise ToolError(f"没有任务 {args['task']}，可以先调用 list_tasks。")
    if any(canonical_task_name(task.get("taskName")) == task_name for task in page.get("tasks", [])):
        raise ToolError(f"配置页已经有任务 {task_name}。")
    used_ids = {
        task.get("id")
        for task in page.get("tasks", [])
        if isinstance(task, dict) and isinstance(task.get("id"), str)
    }
    page.setdefault("tasks", []).append({"id": _new_task_id(used_ids), "taskName": task_name, "enabled": True,
                                         "optionValues": {}, "expanded": False})
    return {"task": task_name, "backup": config_store.save_config(config)}


@_write_tool
def remove_task(args, config):
    page = page_of(config, args["page"])
    interface = task_schema.load_interface()
    definitions = task_definitions(interface)

    raw_task = args.get("task")
    raw_task_id = args.get("task_id")
    raw_index = args.get("index")
    if raw_task is None and raw_task_id is None and raw_index is None:
        raise ToolError("请至少提供 task、task_id 或 index 之一以定位要移除的任务。")

    if raw_task is not None:
        if not isinstance(raw_task, str) or not raw_task.strip():
            raise ToolError("task 需要是非空字符串。")
        target_name = canonical_task_name(raw_task)
        definition = definitions.get(target_name)
        if definition is not None and not visible(definition):
            raise ToolError(f"没有任务 {raw_task}，可以先调用 list_tasks。")
    else:
        target_name = None

    vis_idx, raw_idx, removed = _locate_task(page, definitions, target_name, raw_task_id, raw_index)
    controller = _page_controller(page, interface)
    page["tasks"].pop(raw_idx)
    return {
        "page": page.get("name"),
        "removed": {
            "index": vis_idx,
            "id": removed.get("id"),
            "task": canonical_task_name(removed.get("taskName")),
            "enabled": _task_enabled(removed, controller),
        },
        "tasks": _summarize_page_tasks(page, definitions, controller),
        "backup": config_store.save_config(config),
    }


@_write_tool
def reorder_tasks(args, config):
    page = page_of(config, args["page"])
    interface = task_schema.load_interface()
    definitions = task_definitions(interface)

    raw_order = args.get("order")
    from_index = args.get("from_index")
    to_index = args.get("to_index")
    has_order = raw_order is not None
    has_move = from_index is not None or to_index is not None

    if has_order and has_move:
        raise ToolError("order 与 from_index/to_index 不能同时传入，请二选一。")
    if not has_order and not has_move:
        raise ToolError("请传入 order（完整新顺序数组），或同时传入 from_index 与 to_index。")

    raw_tasks = page.setdefault("tasks", [])
    visible_entries = _visible_task_entries(page, definitions)
    count = len(visible_entries)
    if count == 0:
        raise ToolError(f"配置页「{page.get('name')}」当前没有可排序的任务。")

    if has_move:
        if from_index is None or to_index is None:
            raise ToolError("from_index 和 to_index 必须同时传入。")
        if isinstance(from_index, bool) or not isinstance(from_index, int):
            raise ToolError("from_index 需要是整数。")
        if isinstance(to_index, bool) or not isinstance(to_index, int):
            raise ToolError("to_index 需要是整数。")
        if from_index < 0 or from_index >= count or to_index < 0 or to_index >= count:
            raise ToolError(
                f"from_index/to_index 越界，配置页「{page.get('name')}」共有 {count} 个可见任务"
                f"（合法范围 0..{count - 1}）。"
            )
        reordered = [entry for _, entry in visible_entries]
        moved = reordered.pop(from_index)
        reordered.insert(to_index, moved)
    else:
        if not isinstance(raw_order, list):
            raise ToolError("order 需要是数组。")
        if not raw_order:
            raise ToolError(f"order 不能为空；当前配置页共有 {count} 个可见任务，必须与现有队列一一对应。")

        all_ints = all(isinstance(item, int) and not isinstance(item, bool) for item in raw_order)
        all_strs = all(isinstance(item, str) for item in raw_order)
        if not all_ints and not all_strs:
            raise ToolError("order 元素必须全部为 0-based 整数索引，或全部为任务 ID / 任务名字符串。")

        if all_ints:
            out_of_range = [item for item in raw_order if item < 0 or item >= count]
            if out_of_range:
                raise ToolError(f"order 包含越界索引 {out_of_range}，合法范围为 0..{count - 1}。")
            dups = _find_duplicates(raw_order)
            if dups:
                raise ToolError(f"order 包含重复索引 {dups}，不能重复指定同一任务。")
            if len(raw_order) != count:
                missing = [idx for idx in range(count) if idx not in set(raw_order)]
                raise ToolError(
                    f"order 长度不匹配（传入 {len(raw_order)} 项，当前队列共 {count} 项），缺少索引 {missing}。"
                )
            reordered = [visible_entries[idx][1] for idx in raw_order]
        else:
            current_ids = [entry.get("id") for _, entry in visible_entries]
            has_unique_ids = (
                all(isinstance(tid, str) and tid for tid in current_ids)
                and len(set(current_ids)) == count
            )
            id_set = set(current_ids) if has_unique_ids else set()
            current_names = [canonical_task_name(entry.get("taskName")) for _, entry in visible_entries]
            name_set = set(current_names)

            use_ids = has_unique_ids and (
                all(item in id_set for item in raw_order)
                or any(item in id_set and canonical_task_name(item) not in name_set for item in raw_order)
            )
            if use_ids:
                unknown = [item for item in raw_order if item not in id_set]
                if unknown:
                    raise ToolError(f"order 包含不属于当前配置页的任务 ID：{unknown}。")
                dups = _find_duplicates(raw_order)
                if dups:
                    raise ToolError(f"order 包含重复任务 ID：{dups}。")
                if len(raw_order) != count:
                    missing = [tid for tid in current_ids if tid not in set(raw_order)]
                    raise ToolError(f"order 缺少以下任务 ID：{missing}，必须与当前队列一一对应。")
                by_id = {entry["id"]: entry for _, entry in visible_entries}
                reordered = [by_id[tid] for tid in raw_order]
            else:
                if len(name_set) != count:
                    raise ToolError(
                        f"配置页「{page.get('name')}」存在重复任务名，无法仅按任务名重排；"
                        "请改用 0-based 索引数组、任务 ID 数组或 from_index/to_index。"
                    )
                normalized_order = [canonical_task_name(item) for item in raw_order]
                unknown = [item for item in normalized_order if item not in name_set]
                if unknown:
                    raise ToolError(f"order 包含当前配置页不存在的任务：{unknown}。")
                dups = _find_duplicates(normalized_order)
                if dups:
                    raise ToolError(f"order 包含重复任务：{dups}。")
                if len(normalized_order) != count:
                    missing = [name for name in current_names if name not in set(normalized_order)]
                    raise ToolError(f"order 缺少当前配置页中的任务：{missing}，不能遗漏任务。")
                by_name = {canonical_task_name(entry.get("taskName")): entry for _, entry in visible_entries}
                reordered = [by_name[name] for name in normalized_order]

    for (raw_idx, _), entry in zip(visible_entries, reordered):
        raw_tasks[raw_idx] = entry

    return {
        "page": page.get("name"),
        "tasks": _summarize_page_tasks(page, definitions, _page_controller(page, interface)),
        "backup": config_store.save_config(config),
    }


@_write_tool
def apply_preset(args, config):
    page = page_of(config, args["page"])
    preset_name = args["preset"]
    if not isinstance(preset_name, str) or not preset_name.strip():
        raise ToolError("preset 需要是非空字符串。")
    mode = args.get("mode")
    if mode is None:
        mode = "replace"
    if mode not in ("replace", "append"):
        raise ToolError("mode 只能是 'replace' 或 'append'。")

    interface = task_schema.load_interface()
    definitions = task_definitions(interface)
    options_defs = interface.get("options", {})
    presets = _visible_presets(interface, definitions)
    chosen = next((item for item in presets if item["name"] == preset_name), None)
    if chosen is None:
        raise ToolError(
            f"没有预设「{preset_name}」，可以先调用 list_presets。可用预设：{[item['name'] for item in presets]}"
        )

    existing_tasks = list(page.get("tasks", []))
    used_ids = {
        task.get("id")
        for task in existing_tasks
        if isinstance(task, dict) and isinstance(task.get("id"), str)
    }
    existing_by_name = {}
    for task in existing_tasks:
        if isinstance(task, dict):
            existing_by_name.setdefault(canonical_task_name(task.get("taskName")), []).append(task)

    def build_preset_task(item):
        task_def = item["task_def"]
        option_values = _initialize_option_values(task_def.get("option", []), options_defs)
        for opt_key, preset_val in item["raw_options"].items():
            converted = _convert_preset_option_value(opt_key, preset_val, options_defs)
            if converted is not None:
                option_values[opt_key] = converted
        _initialize_option_values(task_def.get("option", []), options_defs, option_values)
        _preserve_task_secrets(option_values, existing_by_name.get(item["task"], []), options_defs)
        return {
            "id": _new_task_id(used_ids),
            "taskName": item["task"],
            "enabled": item["enabled"],
            "optionValues": option_values,
            "expanded": False,
        }

    added_names = []
    skipped_names = []
    if mode == "replace":
        new_tasks = []
        for item in chosen["tasks"]:
            new_tasks.append(build_preset_task(item))
            added_names.append(item["task"])
        page["tasks"] = new_tasks
    else:
        existing_names = {
            canonical_task_name(task.get("taskName"))
            for task in existing_tasks
            if isinstance(task, dict)
        }
        target_list = page.setdefault("tasks", [])
        for item in chosen["tasks"]:
            if item["task"] in existing_names:
                skipped_names.append(item["task"])
                continue
            target_list.append(build_preset_task(item))
            existing_names.add(item["task"])
            added_names.append(item["task"])

    return {
        "page": page.get("name"),
        "preset": chosen["name"],
        "label": chosen["label"],
        "mode": mode,
        "added": added_names,
        "skipped": skipped_names,
        "tasks": _summarize_page_tasks(page, definitions, _page_controller(page, interface)),
        "backup": config_store.save_config(config),
    }


@_write_tool
def set_task_option(args, config):
    page = page_of(config, args["page"])
    interface = task_schema.load_interface()
    task_name = canonical_task_name(args["task"])
    definitions = task_definitions(interface)
    definition = definitions.get(task_name)
    if not definition or not visible(definition):
        raise ToolError(f"没有任务 {args['task']}，可以先调用 list_tasks。")
    allowed = []
    for key in definition.get("option", []):
        option_keys(key, interface["options"], allowed)
    if args["option"] not in allowed:
        raise ToolError(f"任务 {task_name} 没有选项 {args['option']}。可用选项：{allowed}")
    task = task_of(page, task_name, definitions, task_id=args.get("task_id"), index=args.get("index"))
    option_def = interface["options"][args["option"]]
    existing = task.get("optionValues", {}).get(args["option"])
    value = checked_value(
        args["option"], option_def, args["value"], existing=existing, merge=args.get("merge") is True,
    )
    task.setdefault("optionValues", {})[args["option"]] = value
    return {
        "option": args["option"],
        "stored": _redact_option_value(option_def, value),
        "backup": config_store.save_config(config),
    }


@_write_tool
def set_game_keys(args, config):
    interface = task_schema.load_interface()
    allowed_keys = [key for key in interface["global_options"] if key.startswith("GameKey")]
    if args["option"] not in allowed_keys:
        raise ToolError(f"按键选项只能是 {allowed_keys}。")
    raw_value, values = args.get("value"), args.get("values")
    if (raw_value is None) == (values is None):
        raise ToolError("请在 value 和 values 中只提供一项。")
    if values is not None:
        if not isinstance(values, dict):
            raise ToolError("values 需要是字段对象，选择键位请用 value 传入选项名。")
        raw_value = values
    option_def = interface["options"][args["option"]]
    existing = config.get("globalOptionValues", {}).get(args["option"])
    value = checked_value(args["option"], option_def, raw_value, existing=existing, merge=args.get("merge") is True)
    config.setdefault("globalOptionValues", {})[args["option"]] = value
    return {
        "option": args["option"],
        "stored": _redact_option_value(option_def, value),
        "backup": config_store.save_config(config),
    }
