# 外部通知投递 IPC v2

投递接口为每个渠道返回一份结果。调用方根据 `status` 判断受理状态，根据 `phase`、`currentSegment` 和 `safeErrorCode` 定位问题。事件触发、接收方选择和任务归属见[通知系统架构](notification-architecture.md)。

## 桌面命令与 Web 路由

| 桌面命令 | 参数与返回值 | 调用边界 |
| --- | --- | --- |
| `send_external_notifications_v2` | 传入 `configs`、`title`、`content`，按输入数组顺序返回 `ChannelDeliveryResult[]` | 仅桌面主窗口可调用。单批最多 64 个渠道，标题上限 1 KiB、正文上限 64 KiB，受共享 IPC 速率限制（每 60 秒 12 次），执行器并发上限为 8。调用本身不会创建自动通知计划或历史记录 |
| `test_external_notification_v2` | 传入 `config` 和可选的 `locale`，返回一个 `ChannelDeliveryResult` | 仅桌面主窗口可调用，受共享 IPC 速率限制（纯本地 `clawbotOffline` 除外）。宿主生成固定测试文本，缺省使用简体中文。通过宿主测试入口写入 `tests` 列表 |
| `notification_delivery_history` | 无参数，返回 `NotificationHistorySnapshot` | 仅桌面主窗口可调用。查询当前数据目录的宿主记录 |
| `desktop_notification` | 必填 `test`，可选 `enabled` 和 `locale`。返回 `[enabled, capability, receipt]` | 仅桌面主窗口。查询不传开关。`test=true` 与写入开关互斥，手测返回单独回执，其他请求的回执为 `null` |

命令注册和窗口校验见 `client/src-tauri/src/commands/core_bridge.rs`。发送与测试命令均要求桌面主窗口，涉及 `clawbotLive` 还要求未启用 `VITE_CLAWBOT_LAB=1`。窗口、大小或速率检查失败时命令直接报错，调用方不会收到逐渠道结果。

已授权的 Web 客户端可通过 `GET /api/notifications/history` 查询脱敏历史，通过 `POST /api/notifications/test` 测试请求中提供的完整配置。测试接口不补入已保存的凭据，传入 `clawbotLive` 或 `systemNotification` 返回 HTTP 403。见 `obsyc-web/src/notifications.rs`。

旧批量命令 `send_external_notifications` 只返回 `id`、`type`、`success` 和 `error`，与 v2 共用主窗口、数量、正文大小和速率边界。旧测试命令 `test_external_notification` 同样限定主窗口与速率限制，忽略调用方传入的标题与正文并统一改用宿主生成的固定测试样例，返回成功或错误，并拒绝 `clawbotLive`、`telegram`、`bark` 和 `systemNotification`。微信、Telegram 和 Bark 测试使用固定样例的 v2 命令。Telegram 和 Bark 自动投递必须持有宿主授权，直接批量命令对这两个渠道返回 `not_attempted`。

### QQ BotKey 配对

地址前缀为 `/api/notifications/qq/botkey/`，均为 POST。Web 请求要求本机回环管理权限，非回环或带转发头的请求返回 HTTP 403。开始配对时桌面端用自己的命令 `qq_botkey_start`，参数相同；其余两个桌面端的页面也按地址问。通过 Web 开启 `botCommands` 或 `botControl` 同样要求本机回环管理权限，非回环已配对会话仅可保持原状或关闭。

| 桌面端 | 地址后缀 | 参数和响应 |
| --- | --- | --- |
| `qq_botkey_start` | `start` | 提交 `credentials` 对象，含 `appId`、`appSecret`。`state=connecting` 时返回随机 `sessionId` 和 8 位字符串 `code`，其他状态为 `invalid`、`conflict`、`busy` |
| 同一地址 | `poll` | 提交 `sessionId`。`connecting` 等待连接，`waiting` 带 `remainingMs`，此时显示配对码。`bound` 仅附带一次性领取的 `userOpenid`。失败状态为 `auth`、`network`、`conflict`、`expired` |
| 同一地址 | `cancel` | 提交 `sessionId`，幂等返回 `cancelled`，撤销对应连接和未领取结果 |

连接限时 40 秒，网关就绪后配对码有效 5 分钟，终态最多保留 30 秒。未知或已领取的会话返回 `expired`。

取消请求等待临时连接释放后返回，同一 AppID 可立即重试。Web 页面离开时尝试发送取消请求。设备授权失效或等待配对期间连续 90 秒未轮询时，主机会回收连接。

### Webhook 内网授权

仅桌面主窗口可调用 `private_webhook_access`。传入 `spec`（渠道 ID、URL、请求头、正文模板），省略 `allow` 查询授权，传入布尔值授权或撤销。授权要求与唯一已保存渠道完全匹配。无头主机提供[本地命令](../manual/notifications.md)。宿主在数据目录的 `config/*.webhooks.local.json` 独立保存摘要，Web 配置、导入及恢复备份均不能创建授权。

固定样例的 v2 测试（含 Web）和自动通知共用此授权。Web 测试仍须提供完整配置。旧版测试和直接批量投递仅支持公网。所有解析结果均须通过检查，域名解析受进程内并发上限与超时约束，连接固定使用本次解析的地址，不走系统代理、不跟随跳转。内网许可只增加回环、IPv4 私网、CGNAT/Tailscale（`100.64.0.0/10`）和 IPv6 ULA，仍拒绝链路本地和已列出的云平台保留地址。发送前复核授权，撤销再授权不会恢复已绑定旧许可的请求。

### 微信绑定状态与授权

桌面主窗口通过 `wx_snapshot` 读取状态，再接收 `wx-session`。按 `host` 和 `version` 忽略旧事件。失败时读取 `errorCode`，`error` 保留兼容提示。`wx_*` 命令失败时返回 `code` 和安全提示 `message`。目录占用或绑定变更时只允许重新读取。未知状态暂停发送，界面不展示原始异常。

`wx_poll` 的 `stage` 沿用平台拼写 `scaned`。`noteCode` 为 `retry` 时继续等待，为 `wrong_chat` 时提醒核对本人单聊和校验码。只有旧宿主缺少状态码时才在兼容入口解释旧提示。

自动投递计划持有宿主内部的授权引用。关闭自动发送、恢复或换绑后，原引用失效，即使再次开启也无法复用。回执的 `id` 用于关联原请求，不能拼接或反序列化成自动授权。主窗口手测仍只允许对当前绑定发送固定样例。

## 渠道配置与受理依据

`NotificationConfig` 使用字符串 `id` 和 `type` 标识目标，其余字段按类型读取。包含尚未解密的密文字段时，投递层会在发送前拒绝请求。

所有网络渠道均禁止 HTTP 重定向与自动重试（包括 QQ 扫码绑定请求，且强制 HTTPS）。Custom Webhook 固定解析后的地址直连、不使用系统代理；其余固定官方端点渠道（QQ 机器人、QQ 扫码绑定、Telegram、Bark、Server酱 Max、微信 ClawBot）遵循系统与环境变量代理设置，以保持受限网络环境（如本机代理访问 Telegram）的连通性。

桌面能力状态为 `unsupported`、`unregistered`、`pending`、`denied`、`unavailable` 或 `ready`。申请开启时，系统可能返回 `[false, "denied", null]`，未执行写入。客户端应显示权限提示。关闭时先撤销进程内许可，再保存偏好，保存失败要保留重试入口。

| `type` | 输入 | 判定 |
| --- | --- | --- |
| `customWebhook` | `url`、可选的 `headers` 和 `body` 模板 | POST 返回 HTTP 2xx 即视为接口受理，不推断下游处理结果 |
| `qqBot` | `appId`、`appSecret`、`userOpenid`。`format` 为 `markdown` 时使用 `qqMarkdown` | 逐段检查 HTTP 状态和 JSON 回执，只在当前段确认后发送下一段 |
| `telegram` | `botToken`、`chatId` 和可选的 `messageThreadId` 均为字符串，显式传入 `null` 或数字会被拒绝。聊天 ID 仅支持非零数字，可为负。话题 ID 为正整数 | 仅调用 [sendMessage](https://core.telegram.org/bots/api#sendmessage)。每段需 HTTP 200、`ok: true`、本次投递中未出现过的正整数 `result.message_id`、匹配的 `result.chat.id` 和已指定的话题 ID。错误码与成功冲突时结果未知 |
| `bark` | `deviceKey`（8 至 128 位字母、数字、下划线或连字符，不能为 `push`）、可选 `group`（不超过 64 字符且 UTF-8 不超过 192 字节，不含控制字符）与 `level`（`active`、`timeSensitive`、`passive` 或 `critical`）均为字符串，显式传入 `null` 或非字符串会被拒绝 | 仅 POST 官方 `https://api.day.app/push`（`device_key` 位于 JSON 请求体）。每段需 HTTP 200 JSON 对象，且 `code` 为 `200`、`message` 为 `success`（忽略大小写）、`timestamp` 为正整数且无重复字段。HTTP 5xx 与缺少有效回执记为未知，不重试也不跟随跳转 |
| `serverChanMax` | `sendKey`，大小写敏感，格式为 `scx-<1 至 20 位数字 uid>-<24 位字母数字>` | 使用 Bearer 认证向 `https://<uid>.max.ft07.com/v1/send` 逐段 POST。仅在 HTTP 200 的 JSON 对象中收到相同的非空十进制字符串 `pushid` 和 `message_id`，且无重复回执字段或矛盾的错误信息时，确认当前段受理 |
| `clawbotLive` | 自动投递使用宿主捕获的绑定与授权代次，测试使用当前绑定 ID。令牌保存在本机凭据库 | 候选成功仍需用户确认。超时、响应中断或无法解析时保留未知状态 |
| `systemNotification` | 宿主生成的桌面许可，标识为 `desktop`，无法通过 JSON 构造 | 由 Windows 接受显示请求后记录受理。无法确认时保留未知，横幅可见性另验 |

Bark 的 `level` 省略、为空字符串或为 `active` 时使用同一默认级别。局域网配置保存允许这三种形式互换。其他级别的变更须通过宿主管理入口。配置权限校验见 `client/src-tauri/crates/obsyc-config/src/web/access.rs`。

QQ 受理要求 HTTP 2xx 和有效的 UTF-8 JSON 对象。`id` 必须是非空字符串，`timestamp` 必须是非空字符串或有符号 64 位整数。`code`、`retcode`、`errcode`、`errno` 可省略，存在时必须是整数 `0` 或字符串 `"0"`。回执关键字段重复会导致结果无法确认。QQ 令牌与网关响应读取上限为 16 KiB，消息回执与扫码绑定响应读取上限为 64 KiB；超限的消息回执保留未知状态而不重试。QQ WebSocket 网关地址仅允许 `wss://` 协议、443 端口且主机属于 `sgroup.qq.com` 或 `bots.qq.com` 官方域名后缀（拒绝 IP 字面量与用户信息段）。

没有有效消息 ID 且错误码明确、一致并属于实现识别的拒收码时，QQ 才能判为明确拒收。失效令牌从缓存移除，下次发送重新获取。微信的候选响应、授权撤销和绑定变更分别处理，失效回执只能暂停与该请求匹配的绑定。

ServerChan Max 使用[新版推送接口](https://doc.max.ft07.com/api/send/)。密钥格式无效或标题为空时，返回 `invalid_config`。每段标题最多 100 字，正文 `desp` 最多 32 KiB，按 UTF-8 字节计算。段号占用标题空间，放不下的完整标题保留在正文。每段最多等待 15 秒，同时受整批截止时间限制。回执读取上限为 16 KiB。每段提交前重新核验原授权，当前段受理后才继续。若首段已受理，随后撤权或明确拒收，保留已受理段数并报告 `partial`。后续段发出后失联则为 `unknown`，不要重发整条。

HTTP 400、401、403 表示明确拒绝。429 按 `Retry-After` 整数秒提示等待。401 和 429 根据状态与响应头判定，400 和 403 即使读响应体失败也保留拒绝。5xx 无法证明上游未受理，直接记为 `unknown`（`server_chan_max_unavailable`）。发出后超时、响应丢失、回执过大或无法验证时停止后续段。缺少有效受理证据的成功响应使用 `server_chan_max_unconfirmed`。不自动重试或跟随重定向。日志和网络诊断只保留脱敏状态、阶段、等待时间或安全错误码。

## 单渠道返回结构

| 字段 | 类型与约定 |
| --- | --- |
| `id`、`type` | 字符串，来自本次投递目标。与历史记录中的脱敏 ID 分开使用 |
| `success`、`error` | 布尔值和可空字符串。只有 `accepted` 时 `success` 为 `true` 且 `error` 为 `null`。其余结果提供可展示的摘要 |
| `status` | `accepted`、`failed`、`partial`、`unknown`、`not_attempted` |
| `phase` | 从 `validation` 开始。其余值为 `token`、`connect`、`send`、`response`、`finished`。`connect` 表示本地已准备发起请求 |
| `acceptedSegments`、`totalSegments` | 已受理段数初值为 `0`。确定总段数前 `totalSegments` 为 `null` |
| `currentSegment` | 对象。`index` 从 `1` 开始，准备首段前为 `null`。`state` 初值为 `not_started`，另有 `in_flight`、`accepted`、`rejected`、`unknown` |
| `safeErrorCode` | 可空字符串。客户端按错误码分类，避免解析本地化错误文本 |

`DeliveryProgress::snapshot` 按以下顺序确定结果。

1. 仍有在途段时将该段和渠道都记为 `unknown`。
2. 所有段均已受理时记为 `accepted`。
3. 已有部分受理、其余段未全部受理且没有在途段时记为 `partial`。
4. 没有受理段且存在明确的非截止错误时记为 `failed`，包括校验失败和明确拒收。
5. 其余情况记为 `not_attempted`，例如获取令牌时已到截止时间，消息请求尚未发出。

例如 QQ 已受理第一段，第二段响应丢失，返回结果中的关键字段如下。若第二段被明确拒收，`status` 才是 `partial`。

```json
{
  "status": "unknown",
  "success": false,
  "acceptedSegments": 1,
  "totalSegments": 2,
  "currentSegment": { "index": 2, "state": "unknown" }
}
```

### 安全错误码

| 类别 | `safeErrorCode` |
| --- | --- |
| 配置与初始化 | `invalid_config`、`invalid_url`、`private_webhook_denied`、`client_init`、`token_failed` |
| 网络与生命周期 | `deadline`、`request_failed`、`response_read_failed`、`interrupted` |
| Webhook 和 QQ | `webhook_http_error`、`qq_rejected`、`qq_response_unconfirmed` |
| Telegram | `telegram_rejected` 表示明确拒绝或未跟随的跳转，`telegram_rate_limited` 表示限流，`telegram_unconfirmed` 表示无法确认受理 |
| Bark | `bark_rejected` 表示明确拒绝或未跟随的跳转，以及 HTTP 200 JSON 回执中除 `429` 以外的 `4xx` 业务码；`bark_rate_limited` 表示 HTTP 429 或 HTTP 200 回执中的业务码 `429`，`bark_unavailable` 表示 HTTP 5xx 不可用（不重试，保留未知状态），`bark_unconfirmed` 表示响应缺少有效受理凭据 |
| ServerChan Max | `server_chan_max_rejected` 表示明确拒绝，`server_chan_max_rate_limited` 表示 HTTP 429 限流，`server_chan_max_unavailable` 表示 HTTP 5xx 不可用（不重试，保留未知状态），`server_chan_max_unconfirmed` 表示响应缺少可用受理凭据 |
| 微信待核对 | `weixin_candidate` 表示候选成功，`weixin_unconfirmed` 表示无法确认响应，两者均为 `unknown` |
| 微信授权或拒收 | `weixin_changed` 表示绑定或授权变化，`weixin_revoked` 表示授权失效，`weixin_rejected` 表示明确拒收 |

Bark 限流会把当前段记为 `rejected`。已有受理段时渠道状态为 `partial`，否则为 `failed`。错误提示区分 HTTP 状态码与业务码，并在 `Retry-After` 为正整数秒时提示等待时长。Bark 回执校验见 `client/src-tauri/crates/obsyc-notification/src/bark.rs`，渠道结果汇总见 `client/src-tauri/crates/obsyc-notification/src/submission.rs`。

### 截止时间

批次总时限为 60 秒。QQ 从渠道启动起最多 45 秒，且不能超过批次截止时间。获取令牌和发送每段消息各有最多 15 秒，消息请求的预算包含读取响应体。批次截止后先取消并等待剩余任务退出，再收集回执。

> [!WARNING]
> 本地取消不能撤回已发出的请求。`unknown` 和 `partial` 都可能已有内容到达接收端。不要据此自动重发整批。`accepted` 只说明接口已受理，不能证明设备已展示或用户已读。

## 桌面订阅命令

主窗口通过 `subscription_notification_available` 查询当前是否存在可用接收方。查询不占用计划。实际提交分三步。

1. `begin_subscription_notification({ kind })` 支持 `shopping`、`vegetablePrice` 和 `starOrder`。每类最多一个待处理计划。成功时返回 `token`、`requestId` 和 `recipients`，无可用目标或该类已占用时返回 `null`。
2. `submit_subscription_notification({ token, title, body })` 在 240 秒内领取一次计划。令牌无效、已过期或已领取时返回空数组。领取后保留该类占位最多 120 秒，供投递和本地状态保存使用。返回结果按目标 ID 和类型匹配，不能按数组下标推断原接收方。
3. 在清理路径调用 `cancel_subscription_notification({ token })` 释放占位。计划在提交前被取消时不发送。清理动作无法撤回已出站请求。

## 投递历史与故障定位

`NotificationHistorySnapshot` 包含 `automatic` 和 `tests` 两个列表。每个数据目录在宿主进程中各自保留最多 100 个自动投递和 100 个测试请求，互不挤占。每个请求最多记录 64 个渠道，超出的数量写入 `omittedChannels`，不限制实际发送数量。宿主重启后历史清空。

- 通过 `requestId` 关联开始和结束。`runId` 可以为 `null`。`source` 的取值见[通知系统架构](notification-architecture.md)。`startedAt` 和 `finishedAt` 使用 Unix 毫秒时间戳，进行中的 `finishedAt` 为 `null`。
- `channels` 的每一项包含进程内散列的 `id`、`type` 及已有的投递证据。未知类型归为 `other`。历史不保存标题、正文、原始响应、`success` 或 `error`。尚未收到证据时可以没有 `status`。
- 正常结束时，原候选目标缺少结果会补为 `not_attempted`。跟踪过程被中断时，缺失证据记为 `unknown` 和 `interrupted`。迟到回执不能重建已淘汰的记录。

| 现象 | 检查顺序 |
| --- | --- |
| 有运行记录，没有自动通知 | 核对事件条件、接收方资格、退出分支、当前宿主与数据目录，以及记录是否已被淘汰 |
| 有目标，没有状态 | 先看 `finishedAt`。若已结束，检查是否被发送前复核排除，或已达到截止时间 |
| 当前客户端显示的信息少于预期 | `useNotificationHistory.ts` 在页面可见时每 15 秒刷新。主机缺少命令或返回 404 时才回退到 `LatestDelivery`，旧视图不含宿主自动报告。401 或 403 时检查授权 |
| 提示已受理，设备未显示 | 核对渠道、分段计数和接收端。微信若返回候选成功，仍按待确认处理 |

实现见 `obsyc-notification/src/lib.rs`、`executor.rs`、`submission.rs`、`serverchan_max.rs`、`telegram.rs`、`bark.rs` 和 `obsyc-app/src/delivery_history.rs`。前端类型见 `client/src/notifications/delivery.ts`。

## 投递证据和诊断

宿主按 requestId 关联历史与 notification_delivery 日志。渠道序号属于本次请求，不是跨请求标识。日志只使用请求 UUID、序号、渠道枚举及历史中的六个证据字段。传输层调试日志另记耗时。旧 IPC 保留 success 和 error，新客户端按 status 判定受理，不展示自由文本错误。

微信标题、换行与正文合计超过 1,800 个 Unicode 标量时，在校验阶段返回 failed 和 weixin_too_long，不提交消息。weixin_candidate 仍为 unknown，请在手机确认。首段已受理后第二段明确拒收为 partial，响应丢失为 unknown。两者均保留首段计数，不应重发整条。
