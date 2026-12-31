# Bot 指令网关（开发维护说明）

本目录负责通过 QQ 机器人 / 微信 ClawBot 私聊接收用户的斜杠指令，控制自动流和查询钓鱼统计。这里只记录**代码结构、跨层契约和修改注意事项**；面向用户的功能说明在：

- `docs/zh-cn/manual/features/README.md`
- `docs/en-us/manual/features/README.md`

自动通知的触发、去重、渠道投递策略不在这里，由 `obsyc-notification` 和 `delivery.rs` 负责。

## 文件分工

| 文件 | 职责 |
| --- | --- |
| `mod.rs` | 模块入口、`StartNotifier` / `StatNotifier` 回调类型、经应用日志的脱敏记录 |
| `qq.rs` | QQ 官方 WebSocket 网关连接、identify、心跳、C2C 事件分发、配置变更重连 |
| `weixin.rs` | 微信长轮询循环、换绑 / 游标状态、绑定失效处理 |
| `command.rs` | 斜杠过滤、指令解析与别名、实例选择、权限判断、菜单/状态/停止 |
| `pending.rs` | 生成请求 ID，限制容量，协调完成、取消与超时。提前完成时唤醒等待任务 |
| `start.rs` | 远程启动，120 秒、最多 8 项。同一实例只允许一个有效请求，执行资格只能领取一次 |
| `stats.rs` | 统计查询，60 秒、最多 16 项。按原请求人回复结果 |
| `channel.rs` | 绑定目标读取与复核、QQ/微信发送、分段、QQ 回执与降级策略 |

## 主流程

```text
QQ 网关 / 微信轮询
  → 只接受绑定用户本人、且以 / 或 ／ 开头的消息
  → command::plan()
      Reply  → channel 直接回复
      Start  → start::queue_start() → 发 qq-command-start 事件 → 等前端结果或超时
      Stats  → stats::request_stats() → 发 qq-stats-request 事件 → 等前端结果或超时
  → channel::send_target_message() / send_qq_reply()
```

`command::plan()` 不直接发消息，也不依赖渠道，新增指令时优先只改这一层。

## 目标结构与当前实现状态

#681 审查方案一的目标结构如下，职责边界以这张图为准：

```mermaid
flowchart LR
    A[自动通知事件] --> B[自动通知策略]
    C[Bot 主动查询] --> D[查询鉴权与范围]
    S[共享任务与统计数据] --> E[可信数据读取与报告生成]
    B --> E
    D --> E
    E --> F[复核接收方]
    F --> G[共享渠道能力与结果分类]
    G --> H[自动通知：发送至配置的渠道]
    G --> I[Bot 回复：仅回复原指令发起者]
```

当前版本还没有把这张图的所有共享能力完全落地：

| 环节 | 当前状态 |
| --- | --- |
| 自动通知事件 → 自动通知策略 | 由宿主通知链路的现有逻辑负责，不在本目录 |
| Bot 主动查询 → 鉴权与范围 | 已拆分到 `qq.rs` / `weixin.rs` 入站和 `command.rs`、`stats.rs`；统计范围限定当前活动自动流本轮 / 当日 06:00 游戏日 |
| 共享任务与统计数据 → 可信数据读取与报告生成 | **部分完成**：自动通知使用宿主报告/钓鱼统计；Bot 统计正文仍由前端 `qqStatsReport.ts` 生成，尚未统一到宿主 |
| 复核接收方 | **Bot 侧已完成**：异步结果发送前复核开关和绑定；自动通知的复核仍在通知链路，两者还不是同一实现 |
| 共享渠道能力与结果分类 | **部分完成**：QQ 复用通知层的 `QqReceipt` 和 token 缓存，微信用同一发送/结果分类；Bot 仍保留自己的启动/统计请求和长回复策略 |
| Bot 回复仅回复原指令发起者 | 已完成：QQ 按绑定的 openid、微信按 binding id + context_token，并在发送前复核 |
| 启动请求最终结果与超时 | 已完成：桌面端回传结果，网关兜底超时；但仍依赖桌面 WebView |

因此本 README 描述的是**当前已实现的结构**；上图中“可信数据读取与报告生成”和“复核接收方”的统一共享，以及无界面宿主接入，仍是后续工作。不要把本目录理解为已经完成整套通知架构重构。

### 对齐 #581 通知体系的后续计划

审查表中尚未完成的部分不在本 PR 里强行补齐，避免在 #581 的 P4（统一通知触发与投递）落地前再建一套平行架构：

| 审查点 | 当前状态 | 后续处理 |
| --- | --- | --- |
| ①⑥ 桌面入口 / daemon 未接入 | 仅桌面 Tauri 入口 spawn；启动经前端 `startWithPreflight` 复用桌面预检 | 阶段二接入 `obsycd` / 共享宿主，让启动走宿主统一路径；保持桌面与 daemon 的单实例互斥 |
| ② 事件与策略层 | 指令解析、开关、绑定复核已拆到本目录；Bot 仍是主动请求触发 | 不复制自动通知策略；自动通知继续由 #465 / P4 宿主负责；待 P4 稳定后，Bot 只复用渠道鉴权、发送与结果分类，不改变自己的触发规则 |
| ③ 启动预检与权限 | #1 已复用前端 `preflightIssues` 与管理员检查，并回传结果/超时 | 阶段二把同等流程放进宿主侧启动接口，`obsycd` 与桌面共用 |
| ④ 统计读取与报告生成 | 仍由前端 `qqStatsReport.ts` 生成；`stats.rs` 只管请求归属与生命周期 | 阶段二在 `obsyc-account` / `obsyc-app` 增加只读查询（`FishingProgress` / `FishingDay`）与可复用报告生成，Bot 直接返回宿主结果，前端只保留界面展示 |
| ⑤ QQ 发送与结果分类 | 已复用通知层 `QqReceipt`、token 缓存和微信发送结果分类；高层分段/降级仍由 Bot 管理 | 阶段二接入 P4 的共享渠道投递与结果分类，Bot 只补充“仅回复原发起者”的消息上下文，去掉平行判定 |

统一验收场景（等 P4 / 阶段二完成后再做）：运行中修改设置或换绑、跨轮/跨实例统计、自动通知与 Bot 查询并发、桌面与 Web/daemon 不重复发送。更新上游 #681 前，应把本表对应项的处理结果写回 PR 说明，不能只以当前拆分版本宣称已完全对齐规范。

## 与桌面端的契约

Rust 入口在 `client/src-tauri/src/lib.rs` 中把两个回调传给 `bot::run_qq` / `bot::run_weixin`：

| 方向 | 名称 | 载荷 / 说明 |
| --- | --- | --- |
| Rust → 前端 | `qq-command-start` | `{ instanceId, requestId }` |
| Rust → 前端 | `qq-stats-request` | `{ kind: "progress" \| "summary", requestId }` |
| 前端 → Rust | `qq_start_result` | `{ requestId, status, reason? }`，`status`: `started` / `failed` / `cancelled` |
| 前端 → Rust | `qq_stats_reply` | `{ requestId, plain, markdown? }` |
| Rust → QQ/微信 | 渠道回复 | 只回复原发起者；异步结果发送前重新检查绑定和开关 |

前端相关文件：

- `client/src/App.tsx`：监听事件并调用回调；启动事件先切页面/实例，再调用 `startWithPreflight`，最后 invoke `qq_start_result`
- `client/src/components/Toolbar.tsx`：注册 `taskStartService.setRequestHandler`，复用 `preflightIssues` 和管理员权限检查
- `client/src/services/taskStartService.ts`：等待 Toolbar 注册处理器（最多 3 秒），返回结构化失败原因
- `client/src/utils/qqStatsReport.ts`：生成统计正文；进度限定当前活动自动流 `activeRunId`，小结限定当前 06:00 游戏日，详略跟随通知设置

**修改事件名、载荷或 Tauri 命令参数时，必须同步改 Rust、`commands/core_bridge.rs`、`commands/mod.rs`、前端监听和前端调用。**

## 必须保持的约束

### 指令与隐私

- 普通聊天不解析、不记录、不回复；只有 `/` 或 `／` 开头才是指令。
- QQ 只接受 `target.openid` 对应的用户；微信只接收绑定 owner 的消息。
- 每条消息执行前用最新配置复核渠道绑定；换绑后旧连接拒绝执行并重连。
- 网关日志只写指令类型和安全的诊断信息，不写聊天原文、参数、token、上游响应正文。
- `note()` 只走标准 `log` 通道（应用日志预算内），清理控制字符并截断到 500 字符，不再同步写独立的无上限文件。
- 菜单、状态、启动/停止/超时、错误等固定回复由 `i18n.rs` 按 `settings.language` 选择（`system` 取系统 locale）；统计标题、空数据和读取失败在前端用 `notification.botStats*`。新增或修改固定文案时同时补 `i18n.rs` 和六个 locale，不能只写在中文分支。
- QQ Markdown 的菜单/状态文本不要使用方括号或连续空格：真实 QQ 客户端会把 `[xxx]` 当链接/引用语法、把连续空格处理成异常换行；实例状态统一用 ` — ` 分隔，避免再次出现错位。

### 开关与配置

- 查询开关键是 `settings.externalNotification.delivery.botCommands`，远程启停开关键是 `settings.externalNotification.delivery.botControl`，**默认均为 `false`**（存量用户升级后需显式开启）。
- 查询开关兼容旧键 `qqCommands`：`botCommands > qqCommands > false`；远程启停要求 `botCommands && botControl` 同时为 `true`。
- 关闭 `botCommands` 时断开 QQ WebSocket 网关并停止微信长轮询，不常驻占用连接；仅开启 `botCommands` 而关闭 `botControl` 时允许只读查询，启停指令明确提示未开启远程启停控制。
- Web 端保存通知配置时必须保留这两个字段：`obsyc-config/src/web.rs` 的 `DELIVERY` 白名单包含 `botCommands` 与 `botControl`，改投影字段时同步改测试。
- QQ 指令只认首个启用的 QQ 渠道。先确定位置再检查全局 ID 和凭据。缺 ID、跨类型重号、锁定或凭据不全时暂停指令，禁止向后寻找替代账号。自动推送保留旧下标兼容能力。
- 查询、控制、QQ 首选绑定和微信运行时绑定分别记录授权版本。改动备用账号或仅切换自动推送保留原会话。启停还要复核控制版本，已经认领执行的启动回执只复核原绑定。

### 启动

- 远程启动与桌面「开始任务」共用 `preflightIssues` 和权限检查；桌面端处理器未注册时会等待最多 3 秒。
- Rust 侧 `needs_admin` 在控制器、项目或控制器定义缺失时返回 `true`，宁可要求管理员权限也不要漏判。
- 先回复「已提交启动请求」，再由前端回传真实结果；120 秒未回传则网关发送超时提示。
- 只有 `on_start` 事件发送失败时才立即返回错误；超时不会自动补发启动，避免重复执行。

### QQ 回复

- access_token 使用 `obsyc-notification` 的共享缓存；发送复用 `QqReceipt` 判定，要求 2xx + 有效 UTF-8 JSON + `id` + `timestamp` + 所有业务码为 0。
- 2xx 非 JSON、`id` 但业务码非 0、缺少字段、读取超时均视为未确认，**不降级重发**。
- 只有确认拒绝（4xx 或明确业务码拒绝）才允许 `Markdown+键盘 → Markdown → 纯文本` 降级；且只在尚未接受任何分段时降级。
- 每个 HTTP 尝试递增 `msg_seq`；发送超时或未知结果不重试。
- 文本和 Markdown 使用 `qq_bot_text_chunks` / `qq_bot_markdown_chunks`，不要恢复静默 `take(1900)` 截断。
- 用户文本进入 Markdown 前转义 ASCII 标点，但保留 `(` / `)`（QQ 会把转义括号渲染成 LaTeX）；统计 Markdown 在前端也做转义。
- 发送回复在独立的有界队列 worker 中执行（16 条 FIFO，队列满即记录并丢弃新回复），网关循环只入队；慢 HTTP 不应阻塞心跳、停止指令或下一条消息。

### 微信回复与轮询

- `poll_commands` 接收游标所属的 `expected_binding`，并在同一次凭据事务中核对当前绑定；换绑/解绑/失效会清空游标，同绑定网络抖动保留游标。
- `poll_commands` 返回空 `get_updates_buf` 时保留原游标；`CursorState` 也会忽略空游标，防止历史消息重放。
- 发送和轮询遇到 `REVOKED` 都会走 `suspend_active`，暂停本地绑定；不要只返回错误继续轮询。
- 命令回复按 1800 字分段顺序发送；每段使用同一条消息的 `context_token`，不要用 `take(1800)` 截断。
- `sendmessage` 成功响应可能只有 `{"message_id": ...}`；不要只看 `ret == 0`。

### 统计范围

- `/钓鱼进度` 优先只取 `meta.obsyc_run_id == activeRunId` 的 running 场次；`/钓鱼小结` 使用同一账本当日（06:00 起）的场次，详略跟随 `detailLevel`。
- 兼容旧版 Python agent：若场次没有 `obsyc_run_id`，回退为 `started_at` 不早于当前 `activeRunStartedAt` 的 running 场次，仍排除更早残留的 running；新构建的 runtime 应使用当前 `src/obsyc`，不要只替换 exe。
- 本地测试包如果只替换了 exe、仍使用旧 Python，会出现 `/钓鱼进度` 查不到本轮的问题；打包时应由 `src/obsyc` 生成 Python 运行时。
- 统计查询在首次异步调用前固定活动实例、运行号、原生任务 ID、游戏日和详略。桌面命令 `resolve_bot_stats_account` 优先使用经账号存档校验的实时账号。索引指向的存档缺失时可使用有效手选账号，存档格式或归属异常时返回读取错误。两者都不可用时，合并账号、钓鱼和收获目录中的九位 UID 文件名以及旧版账号状态，去重后仅自动使用唯一 UID。仅显式点选写入选择缓存。发现失效选择时清理原值，保留并发产生的新选择。关闭多账号统计时读取默认记录。
- `get_fishing_stats_readonly` 接收目标账号及本次解析结果，只读取目标钓鱼账本，核对归属、账号来源和模式。查询期间账本被移除或账号范围发生变化时停止查询。首次钓鱼前没有账本的已知 UID 可以返回空记录。Bot 查询全程只读，普通统计页的 `get_fishing_stats` 会执行历史清理和迁移。
- 前端优先按 `meta.obsyc_run_id + meta.obsyc_task_id`（与当前实例的 `pendingTaskIds` 核对）锁定本轮；进度查询按实际运行中的实例取任务 ID，切换前台页签不应改变范围。旧数据缺少 `obsyc_run_id` 时才退回按 `started_at` 过滤，仍排除更早残留场次。

### 请求生命周期与去重

- 启动/统计的 pending 项不会因新请求而静默裁剪；未过期的完成只允许一个调用者 claim，过期项留给超时任务 claim，避免超时通知丢失。队列满时明确拒绝新请求。
- 微信长轮询以发起时的查询权限和绑定校验整批消息，收到批次时再确定控制权限。等待期间开启控制可立即使用，收件后开关变化不会为旧指令重新授权。QQ 消息同样在收到时确定控制权限，主动关闭查询会正常断开网关。
- `ReplyTarget` 保存原接收人和授权快照。查询复核查询开关与本渠道绑定，控制额外复核远程启停开关。开关关闭再开启、换绑后再改回时，原版本均不恢复。已由 `qq_start_claim` 认领执行的启动结果可以在开关关闭后回报，但绑定或其版本变更会阻止发送。
- 入站消息按“通道 + 消息 ID”去重：QQ 用事件 `id`，微信用 `message_id` / `msg_id` / `client_id`；没有消息级 ID 时留空字符串并跳过去重，不能回退会话级 `context_token`，否则会误吞后续正常指令。同一实例已有处理中的启动请求时不会重复提交。
- 前端执行启动前调用 `qq_start_check` 复核请求 ID、期限、开关、绑定和实例；预检与权限检查完成后、任何前置动作/任务提交之前，再调用一次性 `qq_start_claim` 认领执行资格。授权失效时撤销尚未执行的有效请求。过期请求由超时任务处理，重复认领不影响已认领的结果。请求 ID 经 `startWithPreflight` 贯穿到 Toolbar。启动超时时若该实例已在运行，应提示“已运行但回执丢失”，而不是简单说没有启动。
- QQ 的连接、入站和回执共用首选渠道解析。变更首个启用的 QQ 渠道会撤销旧连接，备用渠道之间的换序不影响当前绑定。

## 新增内容时

### 新增指令

1. 在 `command.rs` 的 `Command` 和 `parse_name` 加名称（包含需要支持的本地化别名）。
2. 在 `plan()` 加执行分支；需要实例名时使用 `split_command` 返回的完整参数，支持带空格的名称。
3. 更新 `menu_text()`、用户手册和 `command::tests` 中的别名/分类测试。
4. 同步检查 `client/src/i18n/locales/**` 的提示是否与实际可识别指令一致。

### 新增异步请求

沿用 `start.rs` 和 `stats.rs` 的模式。

- 用 `PendingTable::new` 声明容量和有效期。`enqueue` 在锁内保留名额，在锁外发送桌面事件，失败时归还名额。
- 业务数据保留原始 `ReplyTarget`。请求表使用 Tokio 单调时钟统一判定期限。耗时授权在锁外完成，执行前用 `update_live` 重新核对请求状态。
- 结果回调只通过 `complete` 领取。截止前完成会取消等待，截止时起只有 `Timeout::wait` 能拿到请求。未领取的过期请求仍占名额。
- 发送前按请求类别复核授权与绑定。入站去重仍由 `seen.rs` 独立处理。
- 用暂停的 Tokio 时钟验证容量、截止前 1 毫秒、恰好到期和重复回调。用同步信号控制授权读取与完成回调的先后次序。

### 新增渠道或复用发送能力

- 优先复用 `obsyc-notification` 中的底层发送、token 缓存和结果分类，不要在主程序再写一套成功判定。
- 新渠道需要：入站循环、`ReplyTarget` 变体、`target_valid` / `send_target_message` 分支、Tauri 启动接线和回归测试。

## 本地验证

```powershell
cd client/src-tauri
cargo check -p mxu
cargo test -p obsyc-app bot::
cargo test -p obsyc-notification qq_command_api
cargo test -p obsyc-notification successful_send_with_only_message_id_is_accepted
cargo test -p obsyc-config web_round_trip_keeps_bot_command_switch_off

cd ../..
python -m unittest tests.test_i18n_integrity

cd client
pnpm build
pnpm test -- qqStatsReport taskStartService
```

完整 `cargo test` 中若本机代理/回环 Webhook 不可用，`delivery` 与部分通知 mock 用例可能超时；这些用例不属于本目录，但提交前应在可用环境或 CI 复核。

## 已知边界与后续工作

- 网关目前只在桌面 Tauri 入口启动，`obsycd` 尚未接入；启动和统计仍依赖桌面 WebView。无界面时只能得到超时反馈，真正的宿主侧启动/统计能力需要单独实现。
- 钓鱼统计正文仍由前端 `qqStatsReport.ts` 生成；宿主侧统一报告生成是后续工作。
- 设置页尚未展示网关连接状态和最近执行结果。
- 剩余 P2：`tokio-tungstenite` 依赖位置、WebSocket `session_id` 恢复、停止结果细分、设置页状态展示等。
- 当前 PR 为试改版本，以上调整完成前不要把本目录描述为“已完全迁移到宿主侧”。
