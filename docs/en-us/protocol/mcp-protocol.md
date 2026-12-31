# MCP Tool Protocol

`src/obsyc/mcp/` (`python -m obsyc.mcp`) implements a self-contained Model Context Protocol (MCP) server using only the Python 3.12 standard library. It enables a user's own AI client to inspect first-time setup status, read the user manual, and edit task queues or options in `config/mxu-Obsyc.json`. (A deprecated shim remains at `ai/mcp_server.py` until `v0.4.0`.)

> [!IMPORTANT]
> `src/obsyc/mcp/` (`python -m obsyc.mcp`) exposes **12 tools over `stdio` and zero `resources/*` or `prompts/*` endpoints**. It never starts tasks, manipulates the game window, or makes network requests.

## Transport & Protocol Metadata

- **Transport**: Line-delimited JSON-RPC 2.0 over `stdin` and `stdout` (`UTF-8` encoding, `\n` line endings). The server skips blank lines, malformed JSON, non-object JSON values, and notifications without an `"id"` field.
- **Request parameters**: Top-level `params` must be an object. The server treats missing or `null` parameters as an empty object. For other types, it returns JSON-RPC error `-32602` with the original request ID and continues reading requests.
- **Protocol version**: `PROTOCOL_VERSION = "2025-06-18"`
- **Server info**: `{"name": "obsyc", "version": "<interface.json version>"}`
- **Capabilities**: `{"tools": {}}`
- **Supported JSON-RPC methods**:
  - `initialize`: returns `protocolVersion`, `capabilities`, `serverInfo`, and onboarding `instructions`.
  - `ping`: returns `{}`.
  - `tools/list`: returns `{"tools": [...]}` (5 tools in read-only mode, 12 tools with `--allow-write`).
  - `tools/call`: executes `params.name` with `params.arguments` (defaults to `{}`) and returns `{"content": [{"type": "text", "text": "..."}], "isError": false|true}`.
  - Any other method returns JSON-RPC error `{"code": -32601, "message": "Method not found: <method>"}`.

## Launch Modes

| Mode | Command | Exposed Tools | Config Mutation |
| --- | --- | --- | --- |
| Read-only (default) | `./python/python.exe -m obsyc.mcp` (`./python/bin/python3` on Linux) | 5 read tools (`READ_TOOLS`) | Blocked (`WRITE_TOOLS` omitted from `tools/list` and rejected by `writable_config()`) |
| Write-enabled | `./python/python.exe -m obsyc.mcp --allow-write` (`./python/bin/python3` on Linux) | 5 read tools + 7 write tools (12 total) | Requires an existing `config/mxu-Obsyc.json`, a closed desktop client and exclusive access to the data directory's writer lock |

## Tool Reference (All 12 Tools)

All successful `tools/call` responses serialize their payload as pretty-printed UTF-8 JSON inside `content[0].text` with `isError: false`. Domain validation failures (`ToolError`), missing required keys (`KeyError`), or file errors (`OSError`, `ValueError`) return human-readable explanation text in `content[0].text` with `isError: true`.

Every top-level key in `params.arguments` must appear in the tool's `inputSchema.properties`. An unknown key, even with a `null` value, returns `isError: true` before the tool runs. The server leaves the configuration unchanged and creates no backup. For example, use `mode: "append"` to append a preset. The server rejects a misspelled `mod` key. Declared optional arguments still accept `null` to use their defaults.

If the local configuration contains a field of the wrong type, such as `null` for `settings` or an object for a page's `tasks` array, tools that read the file return `isError: true` and identify the affected field. The server leaves the file unchanged and creates no backup. You can still call tools such as `list_tasks` that do not need the file and retry in the same session after correcting it.

### Read Tools (Always Available)

#### 1. `get_setup_status`

Call first before inspecting or modifying tasks.

- **Arguments**: `{}` (no properties)
- **Returns**:
  - `version` (`string`): project version from `interface.json`.
  - `app_running` (`boolean`) is `true` if the desktop client is running, the current configuration's writer lock is busy, or detection fails. A status check neither creates a lock file nor reserves a later write.
  - `config_exists` (`boolean`): whether `config/mxu-Obsyc.json` exists.
  - `write_enabled` (`boolean`): whether `--allow-write` was passed on startup.
  - `can_write` (`boolean`): `write_enabled and not app_running and config_exists`.
  - `first_run_notice_confirmed` (`boolean`): `bool(config["settings"]["setupVersion"])`.
  - `pages` (`array`) lists each page in configuration order as `{"id": "<instance ID>", "name": "<instance name>", "tasks": [{"task": "<taskName>", "enabled": true|false}]}`. When pages share a name, confirm the intended page and pass its `id` as `page`. Tools reject reads and writes if a value matches more than one page by name or ID.
    - `enabled` reflects the page's selected controller. A missing or empty controller name selects the first controller in the manifest. A boolean in `enabledByController` for that controller takes precedence over the task's `enabled` flag. The same rule applies to task summaries returned by `remove_task`, `reorder_tasks` and `apply_preset`.
  - `requirements` (`string[]`): four pre-flight checks to confirm with the user (`16:9` windowed display, matching Administrator elevation, game keybinds in settings, and unlocked in-game menus).

#### 2. `list_tasks`

Lists all user-visible tasks and pretasks after filtering out `HIDDEN_GROUPS` (`{"developer", "developer_zhaoxi", "developer_xinghai"}`), `developer_only: true` tasks, and `Obsyc_RouteTest`.

- **Arguments**: `{}`
- **Returns**: array of task descriptors:
  - `name` (`string`): task key (for example `"start_game"`, `"claim_mail"`, or `"fishing_coastal"`; legacy alias `"__MXU_PRETASK__start_game"` is still accepted).
  - `label` (`string`): localized task title (`zh_cn` preferred, `en_us` fallback).
  - `description` (`string | null`): localized task summary.
  - `group` (`string[]`): group identifiers.
  - `default_enabled` (`boolean`): `default_check` from task definition.
  - `options` (`string[]`): top-level option keys attached to the task.

#### 3. `list_presets`

Lists all user-visible task presets declared in `interface.json` (including imported fragments), filtering out hidden developer tasks/presets and redacting any `"password": true` fields or `encryptedValues`.

- **Arguments**: `{}`
- **Returns**: array of preset descriptors:
  - `name` (`string`): unique preset identifier (for example `"DailyClaims"` or `"CoastalFishing"`), passed to `apply_preset`.
  - `label` (`string`): localized display title (`zh_cn` preferred, `en_us` fallback).
  - `description` (`string | null`): localized preset summary.
  - `tasks` (`array`): visible task summaries in preset order, each with `task` (canonical name), `label`, `enabled` (`boolean`), and `options` (redacted preset option override map).

#### 4. `get_task_options`

Returns the recursive option tree (including child options nested under `cases[].option`) for one visible task, plus current saved values when `page` is supplied.

If a task name matches several entries on a page, `get_task_options`, `set_task_enabled` and `set_task_option` report the matching IDs and positions. Confirm which copy to use, keep `page` and `task`, and pass `task_id` or `index`. Count from zero in the visible queue returned by `get_setup_status`. Hidden tasks do not count. All supplied selectors must match the same task. A failed match leaves the configuration and backups untouched.

- **Arguments**:
  - `task` (`string`, **required**): task name from `list_tasks`.
  - `page` (`string`) accepts a page name or ID. It is required only when using `task_id` or `index`.
  - `task_id` (`string`, optional) identifies the saved task by ID.
  - `index` (`integer`, optional) selects its zero-based position in the visible queue.
- **Returns**:
  - `options` (`array`): each item includes `key`, `type` (`select`, `switch`, `checkbox`, `input`, or `hotkey`), `label`, `description`, plus `cases` and `default` (for `select`/`checkbox`), `default` (for `switch`), or `fields` (`name`, `label`, `default`, `format`, and `"password": true` for secret inputs).
  - `current` (`object`, present when `page` is passed): saved `optionValues` entries for this task on that page, with `encryptedValues` stripped, configured secret fields masked as `"[REDACTED]"` in `values`, and a `configuredSecrets` boolean map attached.
- **Errors**: unknown or hidden `task`; missing config file, missing `page`, or `task` not yet added to `page` when `page` is provided.

#### 5. `read_manual`

Reads user manual pages or sections without scraping external websites.

- **Arguments**:
  - `section` (`string`, optional): page slug, filename, page title, `# ` H1 title, or `## ` H2 heading prefix.
- **Resolution & fallback behavior**:
  - **Multi-file manual (`docs/zh-cn/manual/`)**: enumerates manual pages following the `manual` section order in `docs/nav.json` (or sorted paths if `nav.json` is absent).
    - Without `section`: returns `{"sections": [...], "pages": [{"slug": "...", "title": "...", "sections": [...]}]}` so both legacy flat-list callers and multi-page callers work without breaking.
    - With `section`: matches in order by (1) exact or prefix match on page `slug` or filename (such as `"manual/features/fishing"` or `"fishing"`), (2) exact or prefix match on page `title` or `# ` H1 heading (such as `"自动钓鱼"` or `"快速开始"`), or (3) exact or prefix match on any `## ` H2 heading across manual pages (returning that section's Markdown body and `source` relative path).
  - **Legacy single-file fallback (`docs/manual.md`)**: if `docs/zh-cn/manual/` is absent, splits `docs/manual.md` on `^## ` headings, returning `{"sections": [...]}` when `section` is omitted or `{"content": "..."}` on heading prefix match.
- **Errors**: `ToolError` listing available chapters when `section` matches nothing.

### Write Tools (Require `--allow-write` & Closed App)

Every write tool requires user confirmation in conversation before calling, validates all inputs before touching disk, creates a backup in `config/ai-backups/`, and returns the relative `backup` file path.

#### 6. `set_task_enabled`

Enables or disables an existing task entry on a configuration page.

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `task` (`string`, **required**): `taskName` already present on `page`.
  - `task_id` (`string`) or `index` (zero-based `integer`) selects a visible task. Include at least one for duplicate names. All selectors must agree.
  - `enabled` (`boolean`, **required**): `true` or `false` (non-booleans raise `ToolError`).
- **Returns**: `{"task": "<task>", "enabled": true|false, "backup": "config/ai-backups/mxu-Obsyc-...json"}`

#### 7. `add_task`

Appends a visible task to the end of a configuration page with `enabled: true` and empty `optionValues`.

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `task` (`string`, **required**): visible task name from `list_tasks`.
- **Returns**: `{"task": "<task>", "backup": "config/ai-backups/mxu-Obsyc-...json"}`
- **Errors**: rejects unknown tasks, hidden developer tasks, or tasks already present on `page`.

#### 8. `remove_task`

Safely removes one task entry from a configuration page's visible task queue. Targets a task by `task` name, unique `task_id`, or 0-based `index` (when multiple locators are provided, all must agree on the same entry).

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `task` (`string`, optional): task name (accepts legacy alias `"__MXU_PRETASK__start_game"`). Raises an ambiguity error listing matching `index` and `id` values if duplicate entries share the same `taskName`.
  - `task_id` (`string`, optional): unique task `id`.
  - `index` (`integer`, optional, min `0`): 0-based position in the page's visible task queue.
- **Returns**:
  - `page` (`string`): target page name.
  - `removed` (`object`): `{"index": <int>, "id": "<id>", "task": "<task>", "enabled": true|false}`.
  - `tasks` (`array`): remaining visible queue summary (`index`, `id`, `task`, `enabled`).
  - `backup` (`string`): atomic backup path created prior to writing.
- **Errors**: no locator provided, out-of-bounds or non-integer `index`, hidden developer task, non-existent task, ambiguous duplicate `task`, or conflicting locators.

#### 9. `reorder_tasks`

Reorders the visible task queue of a configuration page using one of two mutually exclusive modes: (1) full permutation via `order`, or (2) single-task move via `from_index` + `to_index`. Enforces a strict 1-to-1 bijection over the current visible queue (no duplicates, missing items, or out-of-bounds indices) so tasks are never silently dropped, while preserving all `optionValues` (including `encryptedValues`) and keeping hidden developer tasks untouched in their slots.

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `order` (`array`, optional; mutually exclusive with `from_index`/`to_index`): complete new queue order as one of:
    - 0-based integer indices (e.g. `[2, 0, 1]`),
    - unique task `id` strings (works even when duplicate `taskName`s exist), or
    - canonical task name strings (only when the page has no duplicate `taskName`s).
  - `from_index` (`integer`, optional, min `0`): current 0-based index of the task to move (must be paired with `to_index`).
  - `to_index` (`integer`, optional, min `0`): target 0-based index (matches desktop `moveItem` semantics).
- **Returns**: `{"page": "<page>", "tasks": [{"index": 0, "id": "...", "task": "...", "enabled": true}, ...], "backup": "config/ai-backups/mxu-Obsyc-...json"}`
- **Errors**: both or neither mode provided, missing `from_index`/`to_index` pair, duplicate/missing/unknown/out-of-bounds entries, mixed element types, ordering by `taskName` on a page with duplicate task names, or empty queue.

#### 10. `apply_preset`

Applies a task preset defined in `interface.json` to a configuration page using the same `SavedTask` structure as the desktop client (`id`, `taskName`, `enabled`, initialized default + nested `optionValues`, preset option overrides, `expanded: false`). Preserves all page metadata (`controllerId`, `resourceName`, `savedDevice`, `schedulePolicies`, `preActions`) and root settings, never writes plaintext `"password": true` fields, and preserves existing `encryptedValues` on matching task names.

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `preset` (`string`, **required**): preset `name` from `list_presets` (e.g. `"DailyClaims"`).
  - `mode` (`string`, optional, `"replace"` | `"append"`, default `"replace"`):
    - `"replace"` (default, matching desktop `applyPreset`): replaces the page's task list with the preset's tasks while carrying over existing `encryptedValues` for overlapping task names (and backing up the previous config atomically).
    - `"append"`: keeps all existing tasks and options intact, appending only preset tasks not yet present on the page (existing tasks are listed in `skipped`).
- **Returns**:
  - `page` (`string`), `preset` (`string`), `label` (`string`), `mode` (`"replace" | "append"`),
  - `added` (`string[]`): newly written task names,
  - `skipped` (`string[]`): preset task names skipped in `"append"` mode because they already exist on `page`,
  - `tasks` (`array`): resulting visible queue summary (`index`, `id`, `task`, `enabled`),
  - `backup` (`string`): atomic backup path.
- **Errors**: unknown preset name, unknown page, invalid `mode`, read-only mode, or running desktop client.

#### 11. `set_task_option`

Updates one option value on a task within a configuration page.

- **Arguments**:
  - `page` (`string`, **required**): page `name` or `id`.
  - `task` (`string`, **required**): task name on `page`.
  - `task_id` (`string`) or `index` (zero-based `integer`) selects a visible task. Include at least one for duplicate names. All selectors must agree.
  - `option` (`string`, **required**): option key belonging to `task` (including nested `cases[].option` keys).
  - `value` (`boolean | string | string[] | object`, **required**): plain JSON value converted by `checked_value()`:
    - `switch`: `true` or `false` -> stored as `{"type": "switch", "value": bool}`.
    - `select`: valid `case["name"]` string -> stored as `{"type": "select", "caseName": str}`.
    - `checkbox`: array of valid `case["name"]` strings -> stored as `{"type": "checkbox", "caseNames": [...]}`.
    - `input` / `hotkey` takes a `{field_name: string}` object. The server checks field names and `verify` patterns. Omitted non-secret fields revert to their defaults. Only the desktop client can set or clear fields marked `"password": true`. Both write modes preserve `encryptedValues` on disk and redact secrets in `stored`.
  - `merge` (optional boolean, default `false`) can be `true` only for `input` and `hotkey`. First check that `tools/list` includes `merge` in this tool's `inputSchema.properties`. Older servers may ignore the argument.
    - Supply at least one field. Omitted fields keep their saved strings for the same option type and otherwise use their defaults. An explicit empty string clears a field if validation and the group's `min_filled` rule allow it. Correct any invalid non-empty saved values in the same call.
    - To change the catch target in `CoastalFishing_CustomStopLimits` and keep the saved time limit, pass `"value": {"target_catches": "50"}, "merge": true`.
- **Returns**: `{"option": "<option>", "stored": {...}, "backup": "config/ai-backups/mxu-Obsyc-...json"}`

#### 12. `set_game_keys`

Updates global game keybind options in `config["globalOptionValues"]`.

- **Arguments**:
  - `option` (`string`, **required**) must be a global option starting with `GameKey`. The current keys are `GameKey_Skip`, `GameKey_Phone`, `GameKey_Map`, `GameKey_Backpack`, and `GameKey_Interact`.
  - Provide exactly one of `value` and `values`. A `null` argument counts as omitted. All current keys use `select`, so pass the case name in `value`, for example `{"option":"GameKey_Map","value":"g"}`. For `input` and `hotkey`, pass a field object in either `value` or `values`.
  - `merge` (optional boolean, default `false`) follows the same rules as `set_task_option`. Passing `true` for a `select` option such as `GameKey_Skip` returns an error.
- **Returns**: `{"option": "<option>", "stored": {...}, "backup": "config/ai-backups/mxu-Obsyc-...json"}`

## Write Safeguards & Atomic Backups

If a legacy configuration still contains password inputs in ordinary values, MCP stops before writing a backup. Open and save the configuration on the desktop, close the client, then retry.

`writable_config()` and `save_config()` enforce four sequential guards on every write call:

1. **Permission gate**: `ALLOW_WRITE` must be `True` (`--allow-write` CLI flag). Otherwise the tool aborts and instructs the user to enable write access under `Settings -> AI Assistant`.
2. **Exclusive access**. MCP checks for a desktop client using `tasklist` on Windows, `/proc` on Linux or `ps` on macOS. Before loading the configuration for a change, MCP also tries to hold the current data directory's `config/host.lock` through backup and atomic replacement. If the desktop client, headless service (`obsycd`) or another writer holds the lock, the write fails immediately. Detection or locking errors also block writes. Read tools remain available. The lock file may remain after exit and does not need to be deleted.
3. **Initialized config check**: `config/mxu-Obsyc.json` must already exist from at least one normal app launch so first-run defaults and instance IDs are intact.
4. **Rolling backup + atomic replace**:
   - After the backup privacy checks, MCP writes the updated JSON (`indent=2`, `ensure_ascii=False`, UTF-8) to a temporary `.mxu-ai-*.json` file in `config/`. It then creates a snapshot of `config/mxu-Obsyc.json` at `config/ai-backups/mxu-Obsyc-YYYYMMDD-HHMMSS-<6-hex>.json`. If that name already exists, the save fails.
   - MCP replaces the configuration with `os.replace(temp, CONFIG)`. If writing or replacing fails, MCP preserves the original configuration and all prior backups and tries to remove only the newly created files.
   - After a successful replacement, MCP keeps the current snapshot and the 19 most recently modified `mxu-Obsyc-*.json` backups, breaking ties by filename. If an old backup cannot be removed, the save still succeeds. The count may exceed `MAX_BACKUPS = 20` until MCP retries cleanup on the next successful save.
   - Formats the returned `backup` path relative to `ROOT` when possible, falling back to `DATA_DIR`-relative or full path when `OBSYC_DATA_DIR` / macOS `.app` stores data outside `ROOT`.
