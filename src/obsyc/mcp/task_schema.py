import re
from uuid import uuid4

import obsyc.mcp.shared as shared
from .shared import ToolError, read_json


# Not safe to turn on for users: they exist for development and need manual setup.
HIDDEN_GROUPS = {"developer", "developer_zhaoxi", "developer_xinghai"}
ROUTE_TEST_ENTRY = "Obsyc_RouteTest"


def load_interface():
    data = read_json(shared.ROOT / "interface.json")
    translations = {}
    languages = data.get("languages") or {}
    for lang_key in ("zh_cn", "en_us"):
        rel = languages.get(lang_key)
        if rel and (shared.ROOT / rel).is_file():
            translations = read_json(shared.ROOT / rel)
            break

    def resolve(value):
        if isinstance(value, str) and value.startswith("$"):
            return translations.get(value[1:], value[1:])
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {k: (resolve(v) if k in ("label", "description", "pattern_msg", "min_filled_msg") else v) for k, v in value.items()}
        return value

    def resolve_tree(obj):
        if isinstance(obj, list):
            return [resolve_tree(item) for item in obj]
        if isinstance(obj, dict):
            return {
                k: (resolve(v) if k in ("label", "description", "pattern_msg", "min_filled_msg") else resolve_tree(v))
                for k, v in obj.items()
            }
        return obj

    tasks, options, presets, pretasks, global_options = (
        list(data.get("task", [])), dict(data.get("option", {})), list(data.get("preset", [])),
        list(data.get("pretask", [])), list(data.get("global_option", [])))
    for name in data.get("import", []):
        part = read_json(shared.ROOT / name)
        tasks += part.get("task", [])
        options.update(part.get("option", {}))
        presets += part.get("preset", [])
        pretasks += part.get("pretask", [])
        global_options += part.get("global_option", [])
    controllers = data.get("controller")
    return {
        "version": data.get("version"),
        "default_controller": controllers[0].get("name") if controllers else None,
        "tasks": resolve_tree(tasks),
        "options": resolve_tree(options),
        "presets": resolve_tree(presets),
        "pretasks": resolve_tree(pretasks),
        "global_options": global_options,
    }


def visible(task):
    if task.get("developer_only") is True or task.get("entry") == ROUTE_TEST_ENTRY:
        return False
    return not HIDDEN_GROUPS.intersection(task.get("group", []))


LEGACY_START_GAME_NAMES = frozenset({"__MXU_PRETASK__start_game", "__MXU_PRETASK__start_game_macos"})


def canonical_task_name(name):
    if isinstance(name, str) and name in LEGACY_START_GAME_NAMES:
        return "start_game"
    return name


def task_definitions(interface):
    definitions = {task["name"]: task for task in interface["tasks"]}
    for item in interface["pretasks"]:
        definitions[f"__MXU_PRETASK__{item.get('name') or item.get('exec')}"] = {**item, "name": f"__MXU_PRETASK__{item.get('name') or item.get('exec')}"}
    return definitions


def option_keys(option_key, options, found=None):
    """An option and every option nested under its cases."""
    found = [] if found is None else found
    if option_key in found or option_key not in options:
        return found
    found.append(option_key)
    for case in options[option_key].get("cases", []):
        for nested in case.get("option", []):
            option_keys(nested, options, found)
    return found


def _password_field_names(definition):
    if not isinstance(definition, dict) or definition.get("type") != "input":
        return set()
    return {
        item["name"]
        for item in definition.get("inputs", [])
        if isinstance(item, dict) and item.get("password") is True and isinstance(item.get("name"), str)
    }


_YES_CASE_NAMES = frozenset({"Yes", "yes", "Y", "y"})
_NO_CASE_NAMES = frozenset({"No", "no", "N", "n"})


def _is_visible_entry(entry, definitions):
    if not isinstance(entry, dict):
        return False
    defn = definitions.get(canonical_task_name(entry.get("taskName")))
    return defn is None or visible(defn)


def _visible_task_entries(page, definitions):
    return [
        (raw_idx, entry)
        for raw_idx, entry in enumerate(page.get("tasks", []))
        if _is_visible_entry(entry, definitions)
    ]


def _page_controller(page, interface):
    name = page.get("controllerName")
    return name if isinstance(name, str) and name else interface.get("default_controller")


def _task_enabled(task, controller):
    """Match the native startup and scheduled queues, including explicit false overrides."""
    overrides = task.get("enabledByController")
    if isinstance(overrides, dict) and isinstance(overrides.get(controller), bool):
        return overrides[controller]
    return task.get("enabled") is True


def _summarize_page_tasks(page, definitions, controller=None):
    return [
        {
            "index": vis_idx,
            "id": entry.get("id"),
            "task": canonical_task_name(entry.get("taskName")),
            "enabled": _task_enabled(entry, controller),
        }
        for vis_idx, (_, entry) in enumerate(_visible_task_entries(page, definitions))
    ]


def _find_duplicates(items):
    seen = set()
    dups = []
    for item in items:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    return dups


def _new_task_id(used_ids):
    while True:
        candidate = uuid4().hex[:7]
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate


def _resolve_preset_task_def(raw_name, definitions):
    if not isinstance(raw_name, str) or not raw_name:
        return None, None
    canonical = canonical_task_name(raw_name)
    task_def = (
        definitions.get(canonical)
        or definitions.get(raw_name)
        or definitions.get(f"__MXU_PRETASK__{raw_name}")
    )
    if not task_def or not visible(task_def):
        return None, None
    return canonical_task_name(task_def["name"]), task_def


def _find_switch_case(cases, is_checked):
    target = _YES_CASE_NAMES if is_checked else _NO_CASE_NAMES
    for case in cases or []:
        if isinstance(case, dict) and case.get("name") in target:
            return case
    return None


def _default_option_value(definition):
    kind = definition.get("type", "select")
    if kind == "input":
        return {
            "type": "input",
            "values": {
                item["name"]: item.get("default") or ""
                for item in definition.get("inputs", [])
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            },
        }
    if kind == "hotkey":
        return {
            "type": "hotkey",
            "values": {
                item["name"]: item.get("default") or ""
                for item in definition.get("hotkeys", [])
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            },
        }
    if kind == "switch":
        cases = definition.get("cases", [])
        default_case = definition.get("default_case") or (cases[0]["name"] if cases else "Yes")
        return {"type": "switch", "value": default_case in _YES_CASE_NAMES}
    if kind == "checkbox":
        default_cases = definition.get("default_case") or []
        return {"type": "checkbox", "caseNames": list(default_cases)}
    cases = definition.get("cases", [])
    default_case = definition.get("default_case") or (cases[0]["name"] if cases else "")
    return {"type": "select", "caseName": default_case}


def _initialize_option_values(keys, all_options, result=None, visited=None):
    result = {} if result is None else result
    visited = set() if visited is None else visited
    for key in keys or []:
        opt_def = all_options.get(key)
        if not isinstance(opt_def, dict) or key in visited:
            continue
        visited.add(key)
        current = result.setdefault(key, _default_option_value(opt_def))
        kind = opt_def.get("type", "select")
        cases = opt_def.get("cases")
        if kind in ("switch", "select") and isinstance(cases, list):
            if kind == "switch":
                selected_case = _find_switch_case(
                    cases,
                    isinstance(current, dict) and current.get("type") == "switch" and bool(current.get("value")),
                )
            else:
                case_name = (
                    current.get("caseName")
                    if isinstance(current, dict) and current.get("type") == "select"
                    else (cases[0]["name"] if cases else None)
                )
                selected_case = next((c for c in cases if isinstance(c, dict) and c.get("name") == case_name), None)
            nested = selected_case.get("option") if isinstance(selected_case, dict) else None
            if nested:
                _initialize_option_values(nested, all_options, result, visited)
    return result


def _convert_preset_option_value(option_key, preset_value, all_options):
    """Convert an interface.json preset option override to stored OptionValue, never writing password fields."""
    opt_def = all_options.get(option_key)
    if not isinstance(opt_def, dict):
        return None
    kind = opt_def.get("type", "select")
    if kind == "switch":
        if isinstance(preset_value, bool):
            return {"type": "switch", "value": preset_value}
        if isinstance(preset_value, str):
            return {"type": "switch", "value": preset_value in _YES_CASE_NAMES}
        return None
    if kind == "checkbox" and isinstance(preset_value, list):
        valid_names = {c["name"] for c in opt_def.get("cases", []) if isinstance(c, dict) and "name" in c}
        return {
            "type": "checkbox",
            "caseNames": [name for name in preset_value if isinstance(name, str) and name in valid_names],
        }
    if kind == "input" and isinstance(preset_value, dict):
        password_fields = _password_field_names(opt_def)
        merged = {}
        for item in opt_def.get("inputs", []):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            name = item["name"]
            if name in password_fields:
                merged[name] = item.get("default") or ""
            elif isinstance(preset_value.get(name), str):
                merged[name] = preset_value[name]
            else:
                merged[name] = item.get("default") or ""
        return {"type": "input", "values": merged}
    if kind == "hotkey" and isinstance(preset_value, dict):
        merged = {}
        for item in opt_def.get("hotkeys", []):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            name = item["name"]
            if isinstance(preset_value.get(name), str):
                merged[name] = preset_value[name]
            else:
                merged[name] = item.get("default") or ""
        return {"type": "hotkey", "values": merged}
    if kind == "select" and isinstance(preset_value, str):
        valid_names = {c["name"] for c in opt_def.get("cases", []) if isinstance(c, dict) and "name" in c}
        if preset_value in valid_names:
            return {"type": "select", "caseName": preset_value}
        return None
    return None


def _preserve_task_secrets(option_values, existing_tasks, all_options):
    """Carry over existing encryptedValues / password field values onto rebuilt preset tasks."""
    for existing_task in existing_tasks:
        existing_opts = existing_task.get("optionValues")
        if not isinstance(existing_opts, dict):
            continue
        for opt_key, existing_val in existing_opts.items():
            if not isinstance(existing_val, dict) or existing_val.get("type") != "input":
                continue
            opt_def = all_options.get(opt_key)
            password_fields = _password_field_names(opt_def)
            raw_enc = existing_val.get("encryptedValues")
            existing_enc = (
                {k: v for k, v in raw_enc.items() if isinstance(k, str) and isinstance(v, str) and v}
                if isinstance(raw_enc, dict)
                else {}
            )
            raw_vals = existing_val.get("values")
            existing_vals = raw_vals if isinstance(raw_vals, dict) else {}
            secret_fields = password_fields | set(existing_enc.keys())
            if not secret_fields:
                continue
            has_secret = bool(existing_enc) or any(
                isinstance(existing_vals.get(name), str) and existing_vals[name].strip()
                for name in secret_fields
            )
            if not has_secret:
                continue
            target = option_values.get(opt_key)
            if not isinstance(target, dict) or target.get("type") != "input":
                target = _default_option_value(opt_def) if isinstance(opt_def, dict) else {"type": "input", "values": {}}
                option_values[opt_key] = target
            raw_target_vals = target.get("values")
            if isinstance(raw_target_vals, dict):
                target_vals = raw_target_vals
            else:
                target_vals = {}
                target["values"] = target_vals
            target_enc = target.get("encryptedValues")
            if not isinstance(target_enc, dict):
                target_enc = {}
            for name in secret_fields:
                if name in existing_enc and name not in target_enc:
                    target_enc[name] = existing_enc[name]
                    target_vals[name] = ""
                if (
                    name not in target_enc
                    and isinstance(existing_vals.get(name), str)
                    and not str(target_vals.get(name) or "").strip()
                ):
                    target_vals[name] = existing_vals[name]
            if target_enc:
                target["encryptedValues"] = target_enc


def _redact_preset_option_value(definition, raw_value):
    """Redact password fields and strip encryptedValues in preset summaries returned by list_presets."""
    if isinstance(raw_value, list):
        return list(raw_value)
    if not isinstance(raw_value, dict):
        return raw_value
    if "values" in raw_value or "encryptedValues" in raw_value:
        return _redact_option_value(definition, raw_value)
    password_fields = _password_field_names(definition)
    if not password_fields:
        return dict(raw_value)
    return {
        key: ("[REDACTED]" if str(val or "").strip() else "") if key in password_fields else val
        for key, val in raw_value.items()
    }


def _visible_presets(interface, definitions):
    options_defs = interface.get("options", {})
    result = []
    for preset in interface.get("presets", []):
        if not isinstance(preset, dict) or not isinstance(preset.get("name"), str) or not preset["name"]:
            continue
        visible_tasks = []
        for item in preset.get("task", []):
            if not isinstance(item, dict):
                continue
            task_name, task_def = _resolve_preset_task_def(item.get("name"), definitions)
            if not task_name or not task_def:
                continue
            raw_opts = item.get("option")
            safe_opts = {}
            if isinstance(raw_opts, dict):
                for opt_key, opt_val in raw_opts.items():
                    safe_opts[opt_key] = _redact_preset_option_value(options_defs.get(opt_key), opt_val)
            visible_tasks.append({
                "task": task_name,
                "label": task_def.get("label"),
                "enabled": item.get("enabled", True) is not False,
                "task_def": task_def,
                "raw_options": raw_opts if isinstance(raw_opts, dict) else {},
                "redacted_options": safe_opts,
            })
        if not visible_tasks:
            continue
        result.append({
            "name": preset["name"],
            "label": preset.get("label") or preset["name"],
            "description": preset.get("description"),
            "tasks": visible_tasks,
        })
    return result


def _redact_option_value(definition, stored):
    """Strip encryptedValues and mask password fields before returning option values via MCP."""
    if not isinstance(stored, dict):
        return stored
    password_fields = _password_field_names(definition)
    raw_encrypted = stored.get("encryptedValues")
    has_encrypted_field = "encryptedValues" in stored
    encrypted_map = raw_encrypted if isinstance(raw_encrypted, dict) else {}
    secret_fields = password_fields | {k for k in encrypted_map if isinstance(k, str)}
    if not secret_fields and not has_encrypted_field:
        return stored

    redacted = {k: v for k, v in stored.items() if k not in ("values", "encryptedValues")}
    raw_values = stored.get("values")
    values_map = raw_values if isinstance(raw_values, dict) else {}
    safe_values = {}
    for name, val in values_map.items():
        if name in secret_fields:
            is_set = bool(str(val or "").strip() or str(encrypted_map.get(name) or "").strip())
            safe_values[name] = "[REDACTED]" if is_set else ""
        else:
            safe_values[name] = val

    configured = {}
    ordered_secrets = [
        item["name"]
        for item in (definition.get("inputs", []) if isinstance(definition, dict) else [])
        if isinstance(item, dict) and item.get("name") in secret_fields
    ]
    for name in sorted(secret_fields):
        if name not in ordered_secrets:
            ordered_secrets.append(name)
    for name in ordered_secrets:
        is_set = bool(str(values_map.get(name) or "").strip() or str(encrypted_map.get(name) or "").strip())
        configured[name] = is_set
        if name not in safe_values and is_set:
            safe_values[name] = "[REDACTED]"

    if isinstance(raw_values, dict) or safe_values:
        redacted["values"] = safe_values
    if configured:
        redacted["configuredSecrets"] = configured
    return redacted


def describe_option(key, definition):
    kind = definition.get("type", "select")
    result = {"key": key, "type": kind, "label": definition.get("label"),
              "description": definition.get("description")}
    if kind in ("select", "checkbox"):
        result["cases"] = [{"name": case["name"], "label": case.get("label")} for case in definition.get("cases", [])]
        result["default"] = definition.get("default_case")
    elif kind == "switch":
        result["default"] = definition.get("default_case")
    elif kind in ("input", "hotkey"):
        entries = definition.get("inputs" if kind == "input" else "hotkeys", [])
        result["fields"] = [
            {
                "name": item["name"],
                "label": item.get("label"),
                "default": item.get("default"),
                "format": item.get("pattern_msg"),
                **({"password": True} if kind == "input" and item.get("password") is True else {}),
            }
            for item in entries
        ]
        if definition.get("min_filled"):
            result["min_filled"] = definition["min_filled"]
        if definition.get("min_filled_msg"):
            result["min_filled_msg"] = definition["min_filled_msg"]
    return result


def page_of(config, page):
    if config is None:
        raise ToolError("还没有配置文件。请先打开一次 Obsyc，完成首次设置后关闭，再继续。")
    instances = config.get("instances", [])
    matches = [item for item in instances if item.get("name") == page or item.get("id") == page]
    if len(matches) > 1:
        raise ToolError(f"「{page}」匹配多个配置页。请查看 get_setup_status，使用能唯一定位目标的配置页 ID 或名称。")
    if not matches:
        raise ToolError(f"找不到配置页「{page}」。现有配置页：{[item.get('name') for item in instances]}")
    return matches[0]


def _locate_task(page, definitions, task_name, task_id, index):
    """Return the visible index, stored index and entry for one unambiguous selection."""
    if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
        raise ToolError("task_id 需要是非空字符串。")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int)):
        raise ToolError("index 需要是整数。")

    entries = _visible_task_entries(page, definitions)
    if not entries:
        raise ToolError(f"配置页「{page.get('name')}」没有可见任务。")
    if index is not None and not 0 <= index < len(entries):
        raise ToolError(
            f"index {index} 越界，配置页「{page.get('name')}」共有 {len(entries)} 个可见任务"
            f"（合法范围 0..{len(entries) - 1}）。"
        )

    target = canonical_task_name(task_name)
    matches = [
        (position, raw_index, task)
        for position, (raw_index, task) in enumerate(entries)
        if (index is None or position == index)
        and (task_id is None or task.get("id") == task_id)
        and (target is None or canonical_task_name(task.get("taskName")) == target)
    ]
    if not matches:
        if target is not None and task_id is None and index is None:
            raise ToolError(f"配置页「{page.get('name')}」没有任务 {target}。")
        raise ToolError(f"在配置页「{page.get('name')}」中找不到匹配条件的任务，请核对当前任务队列后再重试。")
    if len(matches) > 1:
        choices = [
            {"index": position, "id": task.get("id"), "task": canonical_task_name(task.get("taskName"))}
            for position, _, task in matches
        ]
        reason = f"多个同名任务 {target}" if target is not None else "多个匹配的任务"
        raise ToolError(f"配置页「{page.get('name')}」存在{reason}，请改用 task_id 或 index 精确定位。可选任务 {choices}")
    return matches[0]


def task_of(page, task_name, definitions=None, *, task_id=None, index=None):
    if definitions is None:
        definitions = task_definitions(load_interface())
    _, _, task = _locate_task(page, definitions, task_name, task_id, index)
    return task


def checked_value(key, definition, value, existing=None, *, merge=False):
    """Convert a plain JSON value to the app's stored form, or explain what is wrong."""
    kind = definition.get("type", "select")
    if merge and kind not in ("input", "hotkey"):
        raise ToolError(f"选项 {key} 的类型是 {kind}，只有 input 和 hotkey 支持 merge。")
    if kind == "switch":
        if not isinstance(value, bool):
            raise ToolError(f"选项 {key} 需要 true 或 false。")
        return {"type": "switch", "value": value}
    names = [case["name"] for case in definition.get("cases", [])]
    if kind == "select":
        if value not in names:
            raise ToolError(f"选项 {key} 只能选择 {names}。")
        return {"type": "select", "caseName": value}
    if kind == "checkbox":
        if not isinstance(value, list) or any(item not in names for item in value):
            raise ToolError(f"选项 {key} 需要从 {names} 中选择的数组。")
        return {"type": "checkbox", "caseNames": value}
    if kind in ("input", "hotkey"):
        entries = definition.get("inputs" if kind == "input" else "hotkeys", [])
        password_fields = _password_field_names(definition) if kind == "input" else set()
        if not isinstance(value, dict) or any(not isinstance(item, str) for item in value.values()):
            raise ToolError(f"选项 {key} 需要字段名到字符串的对象：{[item['name'] for item in entries]}")
        if merge and not value:
            raise ToolError(f"合并选项 {key} 时至少需要指定一个字段。")
        allowed = {item["name"]: item for item in entries}
        min_filled = int(definition.get("min_filled") or 0)

        def verify_field(name, cleaned):
            pattern = allowed[name].get("verify")
            if pattern and (cleaned or min_filled <= 0) and not re.search(pattern, cleaned):
                raise ToolError(f"{key}.{name} 的值不符合要求：{allowed[name].get('pattern_msg') or pattern}")

        normalized = {}
        for name, text in value.items():
            if name not in allowed:
                raise ToolError(f"选项 {key} 没有字段 {name}。")
            if name in password_fields:
                raise ToolError(f"选项 {key}.{name} 是加密敏感字段，不能通过 MCP 修改；请在 Obsyc 桌面客户端内手动设置。")
            cleaned = text.strip()
            verify_field(name, cleaned)
            normalized[name] = cleaned
        if password_fields and entries and all(item["name"] in password_fields for item in entries):
            raise ToolError(f"选项 {key} 仅包含加密敏感字段，不能通过 MCP 修改；请在 Obsyc 桌面客户端内手动设置。")

        existing_values = {}
        preserved_encrypted = {}
        if isinstance(existing, dict) and existing.get("type") == kind:
            if isinstance(existing.get("values"), dict):
                existing_values = existing["values"]
            if kind == "input" and isinstance(existing.get("encryptedValues"), dict):
                preserved_encrypted = {
                    k: v for k, v in existing["encryptedValues"].items()
                    if isinstance(k, str) and isinstance(v, str)
                }

        merged = {}
        for name, item in allowed.items():
            previous = existing_values.get(name)
            if name in normalized:
                merged[name] = normalized[name]
            elif (merge or name in password_fields) and isinstance(previous, str):
                # Invalid saved limits must not count towards min_filled.
                if name not in password_fields and previous.strip():
                    verify_field(name, previous.strip())
                merged[name] = previous
            else:
                merged[name] = item.get("default", "")

        if min_filled > 0:
            filled = sum(
                1 for item in entries
                if str(merged.get(item["name"], "")).strip()
                or str(preserved_encrypted.get(item["name"], "")).strip()
            )
            if filled < min_filled:
                raise ToolError(definition.get("min_filled_msg") or f"选项 {key} 至少需要填写 {min_filled} 项。")
        stored = {"type": kind, "values": merged}
        if preserved_encrypted:
            stored["encryptedValues"] = preserved_encrypted
        return stored
    raise ToolError(f"选项 {key} 的类型 {kind} 暂不支持修改。")
