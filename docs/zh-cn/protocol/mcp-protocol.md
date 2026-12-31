# MCP 工具协议

`src/obsyc/mcp/`（通过 `python -m obsyc.mcp` 启动）是 Obsyc 随包附带的本地 Model Context Protocol（MCP）服务器，供用户使用自有 AI 客户端（如 Codex、Claude Code、Cursor 等）查询任务说明并辅助完成首次配置（`ai/mcp_server.py` 保留弃用兼容垫片至 `v0.4.0`）。

该服务仅依赖 Python 标准库，直接由运行包内置的 `./python/python.exe`（Windows）或 `./python/bin/python3`（Linux）启动，不发起任何网络请求，不暴露 `resources/*`、`prompts/*` 或 `sampling/*` 接口，仅声明 `tools` 能力。任何模式下均无法启动任务、操控游戏窗口或读取账号凭据。

## 源码入口

- `src/obsyc/mcp/__main__.py` 启动 `src/obsyc/mcp/server.py` 的 stdio 循环。服务端在此注册工具、生成输入 Schema 和分派请求。
- `src/obsyc/mcp/shared.py` 定义协议版本、数据路径、写入开关和错误类型。`src/obsyc/mcp/__init__.py` 保留原有导入，子模块从实际定义处取用。
- `src/obsyc/mcp/queries.py` 执行只读配置查询，`src/obsyc/mcp/manual.py` 读取手册，`src/obsyc/mcp/mutations.py` 执行配置写入。`src/obsyc/mcp/task_schema.py` 解析清单并校验任务与选项，`src/obsyc/mcp/config_store.py` 负责配置读写、加锁和备份。

## 传输层与 JSON-RPC 2.0 握手

### stdio 帧格式

- **编码与分隔**：标准输入和标准输出使用 UTF-8。每条 JSON-RPC 2.0 消息占一行，输出用 `\n` 分隔并逐条刷新。
- **协议版本**：`PROTOCOL_VERSION = "2025-06-18"`。
- **输入处理**：服务会忽略空行、非法 JSON 行、非对象的 JSON 值和不含 `"id"` 的通知（如 `notifications/initialized`），继续读取下一行。

### 支持的顶层方法

| JSON-RPC `method` | 行为与返回 `result` |
| --- | --- |
| `initialize` | 返回 `protocolVersion`（`"2025-06-18"`）、`capabilities: {"tools": {}}`、`serverInfo: {"name": "obsyc", "version": "<interface.json 版本>"}` 以及中文操作守则 `instructions` |
| `ping` | 返回空对象 `{}` |
| `tools/list` | 返回当前权限模式下可用的工具数组 `{"tools": [...]}`；每个工具的 `inputSchema` 均带 `"additionalProperties": false` |
| `tools/call` | 按 `params.name` 与 `params.arguments` 执行工具，返回 `{"content": [{"type": "text", "text": "..."}], "isError": false \| true}` |
| 其他未知方法 | 返回 JSON-RPC 标准错误 `"error": {"code": -32601, "message": "Method not found: <method>"}` |

### 错误返回语义

顶层 `params` 应为对象，省略或传入 `null` 时按空对象处理。传入其他类型时，服务返回带有原请求 `id` 的 JSON-RPC 错误 `-32602`，并继续处理后续请求。

`params.arguments` 省略或为 `null` 时按空对象处理，传入其他非对象值时返回 `isError: true`。顶层参数名必须在该工具的 `inputSchema.properties` 中声明。即使值为 `null`，未知参数也会使调用在执行前返回 `isError: true`，不会写入配置或生成备份。例如，追加预设应传 `mode: "append"`，误写成 `mod` 会被拒绝。已声明的可选参数仍可传 `null` 以使用默认值。

如果本地配置的字段类型不正确，例如 `settings` 为 `null` 或配置页的 `tasks` 不是数组，读取该配置的工具会返回 `isError: true` 并指出出错位置。服务不会改写配置或生成备份。同一会话仍可调用 `list_tasks` 等无需读取配置的工具，修正文件后可直接重试。

`tools/call` 内部发生的参数缺失、校验失败、软件正在运行或未知工具名，均通过 MCP 工具结果层的 `"isError": true` 返回可读中文提示，而不抛出 JSON-RPC 协议层 `error`。外部 AI 可直接将 `content[0].text` 转述给用户或据此修正调用参数。

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Obsyc 正在运行，它保存时会覆盖修改。请让用户先关闭软件，然后重试。"
      }
    ],
    "isError": true
  }
}
```

## 启动参数与权限模式

| 模式 | 启动命令示例 | 权限边界 |
| --- | --- | --- |
| 只读模式（默认） | `./python/python.exe -m obsyc.mcp`（Linux 为 `./python/bin/python3`） | 仅读取版本、运行状态、`config/mxu-Obsyc.json`、任务/预设/选项定义与用户手册 |
| 写入模式 | `./python/python.exe -m obsyc.mcp --allow-write`（Linux 为 `./python/bin/python3`） | 允许切换任务启用状态、增删/重排任务队列、应用任务预设、修改任务选项与全局 `GameKey*` 键位 |

桌面客户端「设置 → 通知与互联 → AI 助手与 MCP」页面会根据用户是否勾选允许写入，自动生成带本机绝对路径的接入命令。

## 写入前置检查与原子备份

旧配置中若仍有密码型输入保存在普通值中，MCP 将在写入备份前停止。请先用桌面端打开并保存配置，关闭客户端后再试。

写入工具经 `writable_config()` 取得锁并读取配置，校验操作参数后调用 `save_config()`。锁持有到备份和原子替换结束。

1. **写入开关检查**：未传入 `--allow-write` 时，写入工具不会在 `tools/list` 中注册；即使客户端强行通过 `tools/call` 调用，也会因找不到工具或 `shared.ALLOW_WRITE == False` 被拦截。
2. **写入互斥**　保留桌面端进程检测（Windows 用 `tasklist`，Linux 用 `/proc`，macOS 用 `ps`）。在读取待修改配置前，MCP 还会尝试独占当前数据目录的 `config/host.lock`，直到备份和原子替换完成。桌面端、无头服务 `obsycd` 或另一个写入工具持锁时立即拒绝修改。检测失败或无法加锁时也拒绝写入，只读查询仍可用。锁文件可以在退出后保留，无需删除。
3. **已有配置文件检查**：`config/mxu-Obsyc.json` 必须已存在。若用户尚未打开过客户端，工具会提示先启动一次 Obsyc 完成首次初始化并关闭后再继续，避免生成残缺的顶层配置结构。
4. **选项定义严格校验**：对照 `interface.json` 及其 `import` 分片合并后的选项定义验证类型与取值：
   - `switch`：只接受布尔值 `true` / `false`，转换为 `{"type": "switch", "value": <bool>}`。
   - `select`：只接受 `cases` 中声明的 `name` 字符串，转换为 `{"type": "select", "caseName": "<name>"}`。
   - `checkbox`：只接受由合法 `case.name` 组成的字符串数组，转换为 `{"type": "checkbox", "caseNames": [...]}`。
   - `input` / `hotkey` 只接受 `{字段名: 字符串}` 对象，逐字段校验字段名和 `verify` 正则表达式。省略的普通字段默认恢复为 `default`。要保留同组其他值，先确认 `tools/list` 在对应工具的 `inputSchema.properties` 中声明了 `merge`，再传 `merge: true`。旧服务端可能忽略这个参数。
   - 局部更新至少要指定一个字段。未指定的字段沿用同类型选项已保存的字符串，缺失时使用默认值。显式传入空字符串表示清空该字段，仍需通过字段校验和整组的 `min_filled` 检查。若保留的非空值不符合现有规则，请一并更正。
   - 声明 `"password": true` 的敏感字段只能在桌面客户端内设置或清空。两种写入方式均保留原有的 `encryptedValues` 和敏感字段状态，返回值会脱敏。
5. **备份轮转与原子替换**
   - 原配置 `config/mxu-Obsyc.json` 通过备份隐私检查后，MCP 先将新配置写入同目录的临时文件 `.mxu-ai-*.json`，再将原配置保存为快照 `config/ai-backups/mxu-Obsyc-<YYYYMMDD-HHMMSS>-<6位hex>.json`。若快照重名，本次保存失败。
   - MCP 调用 `os.replace()` 原子替换原配置。写入或替换失败时保留原配置和全部历史备份，只尝试清理本次新建的快照和临时文件。
   - 替换成功后，MCP 保留本次快照和修改时间最近的 19 份旧备份，修改时间相同时按文件名排序。若有旧备份无法删除，保存仍然成功，数量可暂时超过 `MAX_BACKUPS = 20` 份。下次成功保存时会再次清理。
   - 返回字段 `backup` 优先展示相对 `ROOT` 的路径。配置目录位于 `OBSYC_DATA_DIR` 或 macOS `.app` 外部数据目录时，自动回退为相对 `DATA_DIR` 或完整备份路径。

## 工具定义

### 1. `get_setup_status`（只读）

建议在会话开始时首先调用，一次性获取软件版本、主程序运行状态、写入就绪状态、现有配置页以及需向用户核实的准备事项。

- **请求参数**：`{}`（无参数）
- **返回字段**：
  - `version`（`string`）：`interface.json` 中的项目版本号。
  - `app_running`（`bool`）在检测到桌面端运行、当前配置的写入锁被占用或无法确认状态时为 `true`。状态查询不会创建锁文件，也不会为后续写入保留锁。
  - `config_exists`（`bool`）：`config/mxu-Obsyc.json` 是否已生成。
  - `write_enabled`（`bool`）：本次 MCP 进程是否带 `--allow-write` 启动。
  - `can_write`（`bool`）：当且仅当 `write_enabled && !app_running && config_exists` 时为 `true`。
  - `first_run_notice_confirmed`（`bool`）：配置中 `settings.setupVersion` 是否非空（使用须知仅能由用户在软件界面亲自确认）。
  - `pages`（`array`）按配置顺序列出各页的 `id`、`name` 和 `tasks: [{"task": "<taskName>", "enabled": <bool>}]`。配置页同名时，确认目标后将对应的 `id` 传给 `page`。如果同一个值匹配多个页面的名称或 ID，工具会拒绝读写。
    - `enabled` 表示当前控制器下的勾选状态。未指定控制器或名称为空时，使用清单中的首个控制器。优先读取 `enabledByController` 中该控制器的布尔值，缺失或类型不符时回退到任务的 `enabled`。删除、重排任务和应用预设返回的任务摘要也遵循此规则。
  - `requirements`（`string[]`）：4 条需提醒用户人工确认的前置条件（画面比例、管理员权限一致性、游戏键位与游戏内功能解锁状态）。

### 2. `list_tasks`（只读）

列出所有面向普通用户的可见任务（自动过滤 `HIDDEN_GROUPS`、`"developer_only": true` 及 `Obsyc_RouteTest` 开发者任务）。

- **请求参数**：`{}`（无参数）
- **返回结构**：对象数组，每项包含：
  - `name`（`string`）：任务标识（如 `"start_game"`、`"claim_mail"`；读写接口同时兼容历史别名 `"__MXU_PRETASK__start_game"`）。
  - `label` / `description`（`string`）：已按 `zh_cn`（回退 `en_us`）解析后的多语言标题与说明。
  - `group`（`string[]`）：所属分组列表。
  - `default_enabled`（`bool`）：对应清单中的 `default_check`。
  - `options`（`string[]`）：该任务直接关联的顶层选项键名列表。

### 3. `list_presets`（只读）

列出 `interface.json`（含 `import` 合并分片）中所有面向用户的可用任务预设，自动过滤开发者隐藏任务与仅包含隐藏任务的预设，并对预设内涉及 `"password": true` 的敏感字段与 `encryptedValues` 执行脱敏。

- **请求参数**：`{}`（无参数）
- **返回结构**：对象数组，每项包含：
  - `name`（`string`）：预设唯一标识（如 `"DailyClaims"`、`"CoastalFishing"`），用于传给 `apply_preset`。
  - `label` / `description`（`string`）：已按 `zh_cn`（回退 `en_us`）解析后的本地化显示名与简介。
  - `tasks`（`array`）：该预设包含的可见任务概要数组，每项含 `task`（规范任务名）、`label`（本地化标题）、`enabled`（默认是否启用）与 `options`（脱敏后的预设选项覆盖字典）。

### 4. `get_task_options`（只读）

查询指定任务的全部可调选项（会自动递归展开 `cases[].option` 下的嵌套子选项），提供 `page` 时一并返回该配置页中已保存的值。

在同一配置页按名称查询或修改任务时，如果有多条同名任务，`get_task_options`、`set_task_enabled` 和 `set_task_option` 会列出各条的 `id` 和 `index`。确认目标后，保留 `page` 和 `task`，再传入 `task_id` 或 `index`。按 `get_setup_status` 返回的可见队列从 `0` 开始计数，隐藏任务不占位置。多个条件必须指向同一条任务。匹配失败时不会写入配置或生成备份。

- **请求参数**：
  - `task`（`string`，必填）：来自 `list_tasks` 的任务名。
  - `page`（`string`，可选）为配置页名称或 `id`。使用 `task_id` 或 `index` 时必填。
  - `task_id`（`string`，可选）为目标任务的 `id`。
  - `index`（`integer`，可选）为目标任务在当前可见队列中的位置，从 `0` 开始。
- **返回字段**：
  - `options`（`array`）：每项含 `key`、`type`、`label`、`description`；`select` / `checkbox` 附带 `cases: [{name, label}]` 与 `default`；`switch` 附带 `default`（`"Yes"` 或 `"No"`）；`input` / `hotkey` 附带 `fields: [{name, label, default, format}]`（敏感输入字段额外标记 `"password": true`）。
  - `current`（`object`，仅传入 `page` 时返回）：该配置页下此任务当前已显式保存的 `optionValues` 子集；返回前会剥离 `encryptedValues` 密文，已配置的敏感字段在 `values` 中以 `"[REDACTED]"` 脱敏展示，并附带 `configuredSecrets` 布尔状态映射。
- **常见报错**：任务不存在或属于隐藏开发组、指定的 `page` 不存在、该配置页尚未包含此任务。

### 5. `read_manual`（只读）

按页面或章节读取中文用户手册。该工具已升级支持多文件 `docs/zh-cn/manual/` 目录结构（优先按 `docs/nav.json` 中 `manual` 分组的阅读顺序加载），当 `docs/zh-cn/manual/` 不存在时自动回退读取旧版单文件 `docs/manual.md`。

- **请求参数**：
  - `section`（`string`，可选）：要查询的页面 `slug`、文件名、页面标题或二级标题名称。
- **返回结构**：
  - **不传 `section` 时**：返回可用章节目录。多文件模式下同时包含向后兼容的扁平 `sections` 列表与结构化 `pages` 清单（每页含 `slug`、`title` 及页内 `## ` 二级标题列表 `sections`）；单文件回退模式下返回 `{"sections": [...]}`。
  - **传入 `section` 时**：依次按以下优先级做精确或前缀匹配：① 页面 `slug` 或文件名（如 `"manual/features/fishing"` 或 `"fishing"`）；② 页面导航标题或 `# ` 一级标题（如 `"自动钓鱼"`、`"快速开始"`、`"常见问题"`）；③ 任意页面内的 `## ` 二级标题（命中时返回该二级小节正文及 `source` 来源路径）。
- **常见报错**：未命中任何页面或二级标题时返回 `isError: true`，并在错误信息中列出当前可用的章节列表。

### 6. `set_task_enabled`（写入）

在指定配置页中勾选或取消勾选已存在的任务。调用前须先向用户说明并取得同意。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `task`（`string`，必填）：任务名（如 `"claim_mail"` 或 `"start_game"`）。
  - `task_id`（`string`，可选）或 `index`（`integer`，从 `0` 开始）用于指定可见队列中的一项。同名时至少提供一个，所有条件必须一致。
  - `enabled`（`boolean`，必填）：`true` 为勾选，`false` 为取消。
- **返回字段**：`{"task": "<task>", "enabled": <bool>, "backup": "config/ai-backups/mxu-Obsyc-...json"}`。
- **常见报错**：软件正在运行、配置页无此任务（需先调 `add_task`）、`enabled` 非布尔类型。

### 7. `add_task`（写入）

将任务追加到指定配置页队列末尾，并默认设为启用（`enabled: true`）与空选项覆盖（`optionValues: {}`）。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `task`（`string`，必填）：来自 `list_tasks` 的可见任务名。
- **返回字段**：`{"task": "<task>", "backup": "config/ai-backups/mxu-Obsyc-...json"}`。
- **常见报错**：任务不存在或属于隐藏/开发者任务、目标配置页中已存在同名任务。

### 8. `remove_task`（写入）

从指定配置页的可见任务队列中安全移除单个任务。支持通过 `task`（任务名）、`task_id`（任务唯一 `id`）或 `index`（0 开始的可见队列位置）定位；若同时传入多个定位条件，必须指向同一个任务。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `task`（`string`，可选）：任务名（支持历史别名 `"__MXU_PRETASK__start_game"`）；当配置页存在多个同名任务时会报错并列出各自的 `index` 与 `id`，提示改用 `task_id` 或 `index` 精确定位。
  - `task_id`（`string`，可选）：任务唯一 `id`。
  - `index`（`integer`，可选，最小 `0`）：任务在当前可见队列中的 0-based 位置索引。
- **返回字段**：
  - `page`（`string`）：目标配置页名称。
  - `removed`（`object`）：被移除的任务摘要 `{"index": <int>, "id": "<id>", "task": "<task>", "enabled": <bool>}`。
  - `tasks`（`array`）：移除后剩余的可见任务队列摘要（每项含 `index`、`id`、`task`、`enabled`）。
  - `backup`（`string`）：写入前生成的原子备份路径。
- **常见报错**：未提供任何定位参数、`index` 越界或非整数、目标任务不存在或属于隐藏开发者任务、多个同名任务存在歧义、多个定位参数指向冲突。

### 9. `reorder_tasks`（写入）

重新排列指定配置页的任务队列顺序，支持两种互斥方式二选一：① 传入完整新顺序 `order`；② 传入 `from_index` 与 `to_index` 移动单个任务到目标位置。校验严格保证与当前可见任务一一对应（无重复、无越界、无遗漏），绝不静默丢弃任务，且原位保留任务选项（含 `encryptedValues`）及隐藏开发者任务。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `order`（`array`，可选，与 `from_index`/`to_index` 二选一）：完整的新队列顺序，支持以下三种全排列形式之一：
    - 0-based 整数索引数组（如 `[2, 0, 1]`）；
    - 任务唯一 `id` 字符串数组（即使配置页存在重复任务名也适用）；
    - 任务名字符串数组（仅在当前配置页无重复任务名时适用，支持历史别名）。
  - `from_index`（`integer`，可选，最小 `0`）：要移动任务的当前 0-based 位置索引，需与 `to_index` 同时传入。
  - `to_index`（`integer`，可选，最小 `0`）：目标 0-based 位置索引，行为与桌面端 `moveItem` 一致。
- **返回字段**：
  - `page`（`string`）：目标配置页名称。
  - `tasks`（`array`）：重排后的可见任务队列摘要（每项含 `index`、`id`、`task`、`enabled`）。
  - `backup`（`string`）：写入前生成的原子备份路径。
- **常见报错**：同时传入或均未传入 `order` 与 `from_index`/`to_index`、只传其一、`order` 含重复/遗漏/越界/未知项或混杂类型、存在重复任务名却按任务名排序、配置页当前无可见任务。

### 10. `apply_preset`（写入）

将 `interface.json` 中定义的任务预设应用到指定配置页。按与桌面客户端一致的 `SavedTask` 结构初始化每个任务的默认选项（含递归嵌套子选项）与预设覆盖值；绝不修改配置页元数据（控制器、资源、定时策略、前置动作等）或全局设置，且不会写入明文密码字段，并自动保留同名任务已有的 `encryptedValues` 密文。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `preset`（`string`，必填）：预设名称 `name`（来自 `list_presets`，如 `"DailyClaims"`）。
  - `mode`（`string`，可选，枚举 `"replace"` | `"append"`，默认 `"replace"`）：
    - `"replace"`（默认，与桌面端 `applyPreset` 行为一致）：用预设任务队列替换当前配置页的任务列表；若原队列中存在同名任务且带有已加密敏感字段（`encryptedValues`），会自动继承保留其密文，且原配置整体已备份至 `config/ai-backups/`。
    - `"append"`：保留配置页现有全部任务及配置不变，仅按顺序追加预设中当前尚未存在的任务，已存在的同名任务自动跳过并记录在 `skipped` 中。
- **返回字段**：
  - `page`（`string`）：目标配置页名称。
  - `preset` / `label`（`string`）：应用的预设名称与本地化显示名。
  - `mode`（`string`）：实际生效模式（`"replace"` 或 `"append"`）。
  - `added`（`string[]`）：本次写入的任务名列表。
  - `skipped`（`string[]`）：`append` 模式下因已存在而跳过的任务名列表。
  - `tasks`（`array`）：应用后的可见任务队列摘要（每项含 `index`、`id`、`task`、`enabled`）。
  - `backup`（`string`）：写入前生成的原子备份路径。
- **常见报错**：未知预设名、配置页不存在、`mode` 不是 `"replace"` 或 `"append"`、客户端正在运行或未开启 `--allow-write`。

### 11. `set_task_option`（写入）

修改指定配置页中某个任务的选项值。

- **请求参数**：
  - `page`（`string`，必填）：配置页名称（或 `id`）。
  - `task`（`string`，必填）：任务名。
  - `task_id`（`string`，可选）或 `index`（`integer`，从 `0` 开始）用于指定可见队列中的一项。同名时至少提供一个，所有条件必须一致。
  - `option`（`string`，必填）：该任务（含嵌套子选项）关联的选项键名，如 `"CoastalFishing_TargetQuality"`。
  - `value`（`boolean | string | string[] | object`，必填）：普通 JSON 值（`switch` 传布尔值，`select` 传 `case` 名，`checkbox` 传 `case` 名数组，`input` / `hotkey` 传 `{字段名: 字符串}` 对象）。
  - `merge`（`boolean`，可选，默认 `false`）仅限 `input` / `hotkey` 设为 `true`。例如更新 `CoastalFishing_CustomStopLimits` 时，传入 `"value": {"target_catches": "50"}, "merge": true` 可保留已设的最长钓鱼时间。
- **返回字段**：`{"option": "<option>", "stored": <脱敏后的落盘对象>, "backup": "config/ai-backups/mxu-Obsyc-...json"}`。
- **常见报错**：选项不属于该任务、枚举值不在 `cases` 中、输入文本未通过 `verify` 正则校验、尝试写入或修改 `"password": true` 加密敏感字段。

### 12. `set_game_keys`（写入）

修改根级 `globalOptionValues` 中的全局游戏键位选项。

- **请求参数**：
  - `option`（`string`，必填）仅限 `global_option` 中以 `GameKey` 开头的键。当前支持 `GameKey_Skip`、`GameKey_Phone`、`GameKey_Map`、`GameKey_Backpack` 和 `GameKey_Interact`。
  - `value` 和 `values` 必须且只能提供一项，`null` 按未提供处理。当前键位均为 `select`，用 `value` 传选项名，例如 `{"option":"GameKey_Map","value":"g"}`。`input` / `hotkey` 可用 `value` 或 `values` 传字段对象。
  - `merge`（`boolean`，可选，默认 `false`）与 `set_task_option` 相同。对 `GameKey_Skip` 等 `select` 选项传 `true` 会报错。
- **返回字段**：`{"option": "<option>", "stored": <转换后的落盘对象>, "backup": "config/ai-backups/mxu-Obsyc-...json"}`。
- **常见报错**：`option` 不是以 `"GameKey"` 开头的全局选项，或取值不在允许的按键枚举内。
