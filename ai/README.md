# AI 工具接入标准

完整配置指南见[AI 助手与 MCP 接入](../docs/zh-cn/manual/ai-assistant.md)，JSON-RPC 2.0 报文与字段定义见[MCP 工具协议](../docs/zh-cn/protocol/mcp-protocol.md)。

Obsyc 不内置模型。使用 Codex、Claude Code 等工具的用户，可以用自己的 AI 帮忙完成配置。接入命令在软件的「设置 → 远程与外部接入 → AI 助手」里，已经填好本机路径。

- `python -m obsyc.mcp`（源码位于 `src/obsyc/mcp/`）：MCP 服务器，通过 stdio 通信，用运行包自带的 Python 启动，不需要联网。根目录 `ai/mcp_server.py` 为兼容旧配置的弃用垫片（计划在 `v0.4.0` 移除）。
- `skills/obsyc-setup/`：首次配置的流程说明，复制到 AI 工具的 skills 目录即可使用。

## 权限

| 模式 | 启动参数 | 可以做什么 |
| --- | --- | --- |
| 只读（默认） | 无 | 读取任务、预设、选项、配置页和手册 |
| 写入 | `--allow-write` | 另外可以增删/重排/勾选任务、应用任务预设、修改任务选项和游戏键位 |

任何模式都不能启动任务、操作游戏、读取账号登录信息或确认使用须知。

写入时：

- Obsyc 运行时会拒绝写入，因为软件保存时会覆盖修改。
- 每次写入前都备份到 `config/ai-backups/`，保留最近 20 份。若旧配置仍含无法安全备份的敏感字段，MCP 会停止写入。请先在桌面端保存配置并关闭软件，清除仍以明文保存的代理凭据后再重试。要恢复时，关闭软件后把备份复制回 `config/mxu-Obsyc.json`。
- 选项值会先按任务定义校验，不合法时返回原因，不会写入。

## 工具

| 工具 | 模式 | 用途 |
| --- | --- | --- |
| `get_setup_status` | 只读 | 版本、运行状态、配置页和开始前要确认的事项。配置页同名时，确认目标后将该页的 `id` 传给 `page` |
| `list_tasks` | 只读 | 面向用户的任务及其说明 |
| `list_presets` | 只读 | 面向用户的任务预设及包含任务概要（自动脱敏加密字段） |
| `get_task_options` | 只读 | 任务的选项、可选值、默认值和当前值 |
| `read_manual` | 只读 | 按章节读取用户手册 |
| `set_task_enabled` | 写入 | 勾选或取消任务 |
| `add_task` | 写入 | 把任务加入配置页 |
| `remove_task` | 写入 | 按任务名、唯一 ID 或位置索引安全移除任务 |
| `reorder_tasks` | 写入 | 按完整顺序数组或单任务移动重排任务队列 |
| `apply_preset` | 写入 | 将任务预设应用到配置页（支持替换或追加模式） |
| `set_task_option` | 写入 | 修改任务选项 |
| `set_game_keys` | 写入 | 修改全局游戏键位 |

在同一配置页按名称查询或修改任务时，如果有多条同名任务，`get_task_options`、`set_task_enabled` 和 `set_task_option` 会列出各条的 `id` 和 `index`。确认目标后，保留 `page` 和 `task`，再传入 `task_id` 或 `index`。按 `get_setup_status` 返回的可见队列从 `0` 开始计数，隐藏任务不占位置。

选项值使用普通 JSON：`switch` 传布尔值，`select` 传 case 名，`checkbox` 传 case 名数组，`input` 传字段名到字符串的对象。工具的错误信息是给用户看的，可以直接转述。

## 交互约定

1. 先调用 `get_setup_status`，不要假设对方的配置。
2. 内容以工具和手册返回的为准，不要凭记忆回答任务细节。
3. 修改前先说明要改什么，取得用户同意。
4. 删除已读飞件等不可恢复的设置，必须由用户亲自决定。
5. 游戏内的解锁进度和画面比例只有用户能确认，交给用户核对。
