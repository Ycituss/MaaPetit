# AI Assistant & MCP Setup

Obsyc does not bundle an LLM, call external AI APIs, or upload your local configuration. If you already use **Claude Code**, **Codex**, or another MCP-capable coding agent, you can connect it to Obsyc's local stdio MCP server (`python -m obsyc.mcp`) to inspect tasks, look up manual chapters, and edit configuration pages safely offline.

## Quick Connection Steps

1. Launch `Obsyc.exe` at least once and accept the first-run notice so `config/mxu-Obsyc.json` is initialized.
2. Open **Settings → Remote Access → AI Assistant** in the desktop client. The page automatically fills in the exact command using your bundled `python\python.exe -m obsyc.mcp` (or `python/bin/python3 -m obsyc.mcp` on Linux).
3. Leave **Allow AI to Edit Config** off for read-only inspection, or turn it on to append `--allow-write` to the generated setup snippet.
4. Register the server in your AI client (replace `D:\Apps\Obsyc` below with your actual folder, or click **Copy** directly inside **Settings → Remote Access → AI Assistant**):

### Claude Code

Read-only mode:

```powershell
claude mcp add obsyc -- "D:\Apps\Obsyc\python\python.exe" -m obsyc.mcp
```

Write-enabled mode:

```powershell
claude mcp add obsyc -- "D:\Apps\Obsyc\python\python.exe" -m obsyc.mcp --allow-write
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.obsyc]
command = "D:\\Apps\\Obsyc\\python\\python.exe"
args = ["-m", "obsyc.mcp", "--allow-write"]
```

Remove `"--allow-write"` from `args` if you want read-only access.

### Optional Setup Skill

If your extracted package includes `ai\skills\obsyc-setup`, copy that folder into `~/.claude/skills` or `~/.codex/skills` to give your agent a step-by-step first-time setup checklist, then prompt:

```text
Use obsyc to help me set up Obsyc for Petit Planet dailies and enable Resident Auto-Dialogue.
```

## Permission Modes & Safety Guards

`src/obsyc/mcp/` (`python -m obsyc.mcp`) speaks MCP JSON-RPC 2.0 (`2025-06-18`) over stdio using only the Python standard library and exposes **12 tools** (no `resources/*` endpoints and zero network calls).

| Mode | Launch Flag | Allowed Operations |
| --- | --- | --- |
| **Read-Only** (default) | None | Inspect version, running status, configuration tabs, task & preset definitions, option schemas, current saved values, and manual sections |
| **Write-Enabled** | `--allow-write` | All read-only tools plus enabling/disabling tasks, adding/removing/reordering tasks, applying task presets, editing task options, and updating global game keybinds |

Neither mode can start or stop tasks, send mouse/keyboard input to *Petit Planet*, read game account credentials, or bypass the first-run notice.

When `--allow-write` is enabled, three local safeguards protect `config/mxu-Obsyc.json`:

- **Closed-App Requirement**: Writes are rejected whenever the client (`Obsyc.exe` on Windows, `Obsyc` / `mxu` on Linux) is running, because the desktop client holds configuration state in memory and would overwrite external edits on save. Close Obsyc before asking your AI tool to apply changes.
- **Automatic Rolling Backups**: Every write copies the existing config to `config/ai-backups/mxu-Obsyc-YYYYMMDD-HHMMSS-*.json` (retaining the latest **20** backups) and replaces `config/mxu-Obsyc.json` atomically. To roll back, close Obsyc and copy a backup file back over `config/mxu-Obsyc.json`.
- **Schema Validation**: Every task name, option key, case identifier, and input pattern is validated against `interface.json` before touching disk.

## Available MCP Tools (12 Total)

| Tool | Mode | Purpose |
| --- | --- | --- |
| `get_setup_status` | Read-only | Call first to check the app version, running status, write availability, tabs, tasks and setup requirements. For tabs with the same name, confirm the target and pass its `id` as `page` |
| `list_tasks` | Read-only | Lists all user-facing tasks (excluding hidden developer tasks) with descriptions, groups, default states, and option keys |
| `list_presets` | Read-only | Lists all user-facing task presets with localized titles, descriptions, and task summaries (secret fields automatically redacted) |
| `get_task_options` | Read-only | Returns option types, allowed cases, and defaults for a task, plus current saved values when `page` is supplied |
| `read_manual` | Read-only | Lists manual pages and headings when called without `section`, or returns a specific manual page or H2 section by slug or heading prefix |
| `set_task_enabled` | Write | Enables or disables an existing task row on a named configuration tab |
| `add_task` | Write | Appends a user-facing task to the end of a named configuration tab |
| `remove_task` | Write | Safely removes a task row by `task` name, unique `task_id`, or 0-based `index` (rejecting ambiguous duplicate names) |
| `reorder_tasks` | Write | Reorders a tab's task queue via a full `order` permutation (indices, task IDs, or unique names) or a single-task `from_index`/`to_index` move |
| `apply_preset` | Write | Applies a task preset to a named tab (`replace` or `append` mode) using desktop-compatible defaults while preserving encrypted secrets on matching tasks |
| `set_task_option` | Write | Updates a task option (`boolean` for `switch`, case string for `select`, case list for `checkbox`, field dict for `input`/`hotkey`) |
| `set_game_keys` | Write | Updates global `GameKey_*` bindings (currently `GameKey_Skip`) |

If a task name matches several entries on a page, `get_task_options`, `set_task_enabled` and `set_task_option` report the matching IDs and positions. Confirm which copy to use, keep `page` and `task`, and pass `task_id` or `index`. Count from zero in the visible queue returned by `get_setup_status`. Hidden tasks do not count.

For complete JSON-RPC request/response payloads and argument schemas, see [MCP Tool Protocol](../protocol/mcp-protocol.md).
