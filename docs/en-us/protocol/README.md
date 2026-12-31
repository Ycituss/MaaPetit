# Protocol Overview

Obsyc separates UI configuration, visual task execution, and external setup tooling into three explicit JSON contracts. Contributors who add tasks, adjust options, or integrate AI setup clients interact with these files rather than hardcoding state inside the desktop frontend.

## Contract Layers

| Specification | Files on Disk | Producer & Consumer | Validation Gate |
| --- | --- | --- | --- |
| [Interface & Task Schema](interface-schema.md) | `interface.json`, `tasks/*.json`, `options/*.json`, `resource/i18n/*.json` | Read by the Tauri/React client (`mxu`), `scripts/release.py`, and the MCP server (`python -m obsyc.mcp`) to build task queues, settings panels, and `pipeline_override` patches | `python scripts/release.py check` and `tests/test_i18n_integrity.py` |
| [Pipeline & Model Spec](pipeline-schema.md) | `resource/pipeline/*.json`, `resource/model/**`, `build/resource-models.lock.json`, `agent/action/*.py`, `agent/recognition/*.py` | Loaded by ObsycFramework 5.14.2 and dispatched over IPC to the embedded Python 3.12.10 Agent | `python scripts/release.py check` (SHA-256 lock) and `verify_runtime()` bundle load |
| [MCP Tool Protocol](mcp-protocol.md) | `src/obsyc/mcp/`, `config/mxu-Obsyc.json`, `config/ai-backups/*.json` | Exposes 12 local JSON-RPC 2.0 tools over `stdio` so external AI clients can inspect or edit user configuration while `Obsyc.exe` is closed | `tests/test_docs_and_mcp.py`, `tests/test_mcp_presets_and_tasks.py` |

## Data Flow Between Layers

1. **Manifest merge**: On startup, the client loads `interface.json` and merges every fragment listed in `import` (`options/*.json` and `tasks/*.json`) into one in-memory schema, resolving `$key` strings against `resource/i18n/zh_cn.json`, `resource/i18n/en_us.json`, or the community-maintained `resource/i18n/vi_vn.json`.
2. **User state persistence**: Selected presets, per-page task queues, task `optionValues`, and `globalOptionValues` are saved to `config/mxu-Obsyc.json`.
3. **Override compilation**: Before starting a task queue or Resident Assist, the client folds the active option cases' `pipeline_override` blocks into a runtime override dictionary and passes it to ObsycFramework's `Tasker.post_task(entry, override)`.
4. **Node & Agent execution**: ObsycFramework evaluates the entry node in `resource/pipeline/*.json` at a normalized `720p` short-side coordinate system (`1280x720` on `16:9`), executing declarative OCR/click nodes directly or invoking `@agent_action` and `@agent_recognition` handlers in `agent/`.

## Related Guides

- To wire a new task end-to-end across `tasks/*.json`, `resource/pipeline/*.json`, and Python handlers, see [Custom Agent Guide](../develop/custom-agent.md).
- To connect Claude Code, Codex, Cursor, or another MCP client as an end user, see [AI Assistant & MCP Setup](../manual/ai-assistant.md).
