# 通知系统架构

Rust 宿主按事件确定自动通知的接收方，在发送前复核授权，并为每个渠道记录投递结果。一次任务可以产生多条通知。渠道失败不会改变任务结果。

修改提醒的触发条件时，先找到事件来源。接入渠道时，从接收方授权和回执判定入手。命令参数、字段和错误码见[外部通知投递 IPC v2](notification-delivery-ipc.md)。

## 哪些入口会发送通知

```text
整轮结果、钓鱼事件、砍树进度、桌面订阅、星订单
  └─ 捕获自动通知计划 → 复核接收方和事件 → 渠道投递 → 逐渠道回执与历史
单渠道测试
  └─ 指定目标和固定样例 → 渠道投递 → 逐渠道回执与历史

队列动作 → 系统通知或 Webhook GET
Bot 指令 → 回复发起私聊的会话
```

「设置 → 通知与互联 → 消息通知」管理自动通知和渠道测试。总开关 `settings.externalNotification.delivery.enable` 默认关闭。自动通知启用后，同一事件向所有符合条件的渠道提供相同的业务信息。QQ 可以使用 Markdown，微信、Telegram、Bark 和 Server酱 Max 使用纯文本，自定义 Webhook 按配置模板构造 POST 请求。

| 入口 | 触发条件 | 历史中的 `source` |
| --- | --- | --- |
| 整轮报告 | `sendWhenComplete` 和 `sendWhenError` 默认开启，`sendWhenStopped` 默认关闭。定时或启动时执行被拒绝时使用错误开关 | `completed`、`failed`、`startFailed`、`stopped` |
| 钓鱼进度 | `fishing_coastal`、`fishing_inland_lake`、`fishing_bazaar_bridge`、`six_fishing` 分别配置，默认关闭。开启后缺省为 30 分钟，范围为 1 至 9999 分钟 | `fishingProgress` |
| 自动砍树进度 | `tree_chopping` 的 `TreeChopping_IntervalNotify` 默认关闭。`TreeChopping_IntervalMinutes` 默认 30 分钟，可设 1 至 9999 分钟 | `treeChoppingProgress` |
| 渔获特殊通知 | `sendOnRadiantCatch` 默认开启。接收 `coastal` 和 `inland_lake` 的 `fishing.radiant_catch` 事件 | `radiantCatch` |
| 连续无渔获提醒 | 海岸巡逻、鱼塘、双排六池和星空街市绕桥各自读取 `SharedFishing_NoCatchNotify`，默认关闭。仅寻路和校准不提醒。连续 5 分钟没有渔获时检查，暂停时间不计，自动恢复期间暂缓 | `fishingNoCatch` |
| 购物和菜价 | 运行中的桌面客户端检查订阅，向宿主提交本次提醒 | `shopping`、`vegetablePrice` |
| 星订单 | Windows 桌面端开启常驻辅助和 `AssistStarOrder` 后按整点检查。外发还要求自动通知开启且存在可用目标 | `starOrder` |
| 配肥完成 | 常驻辅助确认鼠标点击及关页后上报 `fertilizer.started`。宿主按截止时间检查 `AssistFertilizerReminder` 和自动通知授权 | `fertilizerReady` |
| 渠道测试 | 用户指定一个可用目标。自动开关关闭时也可以测试，使用固定样例 | `test` |

配肥计时由 `obsyc-app/src/fertilizer.rs` 在 `unattended` 中维护。宿主只接收常驻实例的开工事件，按点击时间替换旧记录，原子保存到 `config/fertilizer-timer.json`。桌面和 Web 订阅 `fertilizer-timer-changed` 后重新查询，按宿主时间和处理状态显示进度。到期先持久化已处理状态，再按授权投递。客户端在切换配肥提醒或自动通知时立即请求保存。宿主将两者同时启用的时间与开关原子写入配置，重启后也会跳过关闭期间到期的提醒。取消或替换会使待发送的旧提醒失效。

> [!NOTE]
> `EXPLORATION_INSTANCE_ID` 对应的常驻辅助保留运行历史，跳过常规整轮报告、任务进度和渔获提醒。星订单由独立的桌面时钟触发，静音只影响本地提示音。

开启自动查单后，只有鱼塘或海岸自动钓鱼会在巡逻间隙打开订单，使用现有控制器画面识别简体或繁体中文。手动游玩仍只按时提醒。按基础报酬筛选具有「接单」按钮的订单，不含速递费。库存不足和未知料理都保留，不自动接单。查单结果须在整点后 53 秒内返回，外发仍使用原有 60 秒一次性授权。免打扰最多四段，按设备时间判断。铃铛从提示出现起保留 60 秒，切回游戏只恢复静态角标。

以下两类入口保持独立。

- 队列中的 `系统通知` 和 `Webhook` 由 `obsyc-obsyc/src/mxu_actions.rs` 在指定位置执行。前者调用 `notify_rust`，后者通过 `obsyc-notification` 复用目标地址 SSRF 校验并发送 GET 请求：仅允许公网 `http://` 或 `https://` 地址，DNS 校验后固定目标地址直连，不使用系统代理，不跟随重定向且不自动重试，拒绝本机、内网与云元数据地址，且仅在收到 `2xx` 响应时视为成功。两者沿用队列动作的结果语义。
- 「设置 → 通知与互联 → 远程与外部接入」中的 Bot 指令由 `obsyc-app/src/bot/` 处理。查询优先读取 `botCommands`，兼容旧键 `qqCommands`，远程启停还要求 `botControl`。缺省均关闭。私聊回复只回到原会话。启用自动推送不会授予控制权限。

## QQ BotKey 绑定

`obsyc-app/src/qq_botkey/` 使用新输入的凭据单独换取令牌，与指令网关按 AppID 互斥。临时网关收到 READY 后开始计时，仅接受内容精确匹配配对码的 `C2C_MESSAGE_CREATE` 事件，提取 `author.user_openid` 后释放连接。配对期间无需打开指令查询。

`settings/notification/qqBotKey/` 在提交前核对渠道对象、唯一 ID、位置和凭据锁。取消、收起或切换方式后丢弃迟到的配对结果。配置保存队列将三项凭据一起写入待提交的 `qqBot` 渠道快照。主机确认保存后，界面和手动测试才切换到新接收人。凭据存储、自动投递修订号和指令授权沿用现有规则。

## 任务进度和整轮报告

### 跟踪一条钓鱼进度通知

以下 Rust 模块位于 `client/src-tauri/crates/`，前端模块位于 `client/src/`。以一次到期的进度报告为例，可以沿下列顺序跟踪。

1. **确定任务。** `obsyc-app/src/runner.rs` 中的 `Runner::progress_due` 读取当前实例的运行状态和任务选项。`ProgressTimer` 用单调时钟比较截止时间。任务键、原生任务 ID、模式或周期改变时重新计时。跨过多个周期只处理一次。已有进度请求在途时跳过本次发送。
2. **固定接收方。** `automatic_targets.rs` 的 `Plan::capture` 记录总开关、适用的事件偏好及其修订号，保存合格渠道的身份和版本。没有接收方时不创建计划。进度使用任务自己的间隔选项，不受整轮完成开关控制。
3. **读取本场数据。** `obsyc-app/src/delivery.rs` 的 `Summary::send_using` 在 `delivery_history::track` 内异步读取统计。`obsyc_account::fishing_report_stats` 按运行 ID、原生任务和模式核对场次。街市绕桥进度必须先取得原生任务 ID。`includeFishingStats` 关闭或统计证据不足时仍保留主报告，不把未知数量填成零。
4. **复核后发送。** 统计返回后及每次消息提交前，`ProgressInterval` 都会复核实例、任务键、模式、间隔与修订号。`obsyc-obsyc/src/commands/run.rs` 中的 `TaskGroup::progress_guard` 核对本轮、停止信号、唯一运行项和当前队列映射。读取原生详情时一次核对状态和入口，读取前后都检查归属。已知映射冲突或缺失时跳过。只有海岸和鱼塘可在原生队列与映射均为空、仍有唯一运行项时沿用无统计的提醒。街市和双排六池必须有原生任务 ID。六池在计时前和发送前还会用该 ID 查询当前分段的 `SegmentTasks`。只有已生效的 `route_only` 明确为假时才允许通知。参数覆盖失败时保留上一次已生效的值，仅寻路或状态不明时连「统计暂不可用」提示也不发送。
5. **生成正文并收集回执。** `report.rs` 的 `RunReport::render_delivery` 根据当前语言、详略和统计偏好生成标题、正文及可选 QQ Markdown。`delivery::dispatch` 调用 `obsyc-notification` 并发投递。`track` 将结果写回原请求。

混合投递用同一组业务事实，分别记录每个目标的结果。以一个有五个接收方的计划为例，统计读取期间若更换 QQ 密钥并关闭桌面通知，两个旧目标都不得提交。未变更的自定义 Webhook、微信和 Server酱 Max 仍可分别受理。用原请求 ID 查询历史，逐个核对渠道、阶段和已受理段数。测试通知写入独立记录。

修改钓鱼周期、关闭再开启提醒、删除再恢复任务后，计时从头开始，原有渔获统计保留。只改队列勾选或无渔获提醒不会重置间隔。

### 自动砍树如何复用进度计时

`notifications/taskInterval.ts` 供任务编辑器和通知设置页读取同一份间隔选项。宿主的 `Runner::progress_due` 按实际运行状态计时。运行中取消队列勾选不会重置计时。对 `tree_chopping`，还须确认只有一个任务在运行，且原生 ID 对应本轮提交的砍树任务。

- **计时。** `ProgressInterval` 为砍树和各类钓鱼分别保存间隔修订号。修改周期或关闭再开启提醒后从头计时，任务累计数量保留。发送前再次核对修订号、当前间隔及 `TaskGroup::tree_progress_guard`。若本轮已结束、映射已变或任务已停止，丢弃待发进度。
- **计数。** Agent 的 `report_tree_count` 上报带原生任务 ID 的累计快照。`obsyc-obsyc/src/tree_count.rs` 只保留本次启动的最新快照，读取时按 ID 匹配。重复收到同一快照时不能累加。
- **展示。** `Summary::tree_progress` 报告连续计时，含任务运行中的等待时间。白线和低俯角倒走用 `points` 表示完成点位，盲砍用 `actions` 表示已执行动作的点位，地图选树用 `confirmed` 表示已确认的树木棵数。没有匹配的快照时省略数量。这些数值不能换算为木材收益。

### 整轮报告如何确定任务名称

整轮结束时，`history::Run::finish` 固定执行结果。`Summary::final_run` 通过 `obsyc-obsyc/src/submitted.rs` 的 `SubmittedJobs` 查找提交时的任务顺序和内置名称。两档报告最多列出 5 项失败和 10 项成功，失败在前，余项显示数量。无法确认名称时只显示序号，不能从当前队列猜测。

整轮渔获先按原生任务入口筛选。双排六池与仅测试寻路共用入口，宿主按原生任务 ID 保存提交时的 `route_only` 标志，并在框架接受新的覆盖参数后更新。仅寻路与校准不要求渔获记录。

手动停止时，已提交但仍为 `Pending` 的任务不要求渔获记录。预约检查或提交前的锁内复查确认取消时，宿主会跳过尚未提交的后续区段，保留之前已完成的渔获。若原生提交失败或状态不明确，即使清理时收到停止信号，也会省略合计。整轮统计通过运行 ID 和任务 ID 关联实际执行的钓鱼任务，跨游戏日按场次去重合计。提交信息不完整或已执行的钓鱼任务缺少可核实的结算记录时，报告省略渔获合计。

`Runner::report` 先保存运行记录，再决定是否发送整轮报告。`Skipped` 不生成报告。任务要求退出程序或运行入口已经关闭时，保存了运行记录也可能没有投递记录。

## 运行中修改设置

| 接收方 | 捕获时保存什么 | 发送前检查什么 |
| --- | --- | --- |
| QQ、Telegram、Bark、Server酱 Max 和自定义 Webhook | `settings.externalNotification.configs` 中唯一的渠道 ID、类型和修订号。无 ID 的旧配置按原下标兼容，重复 ID 排除 | `obsyc-config/src/notification_revisions.rs` 比较开关和渠道版本。打开凭据后再次复核，锁定或已停用的目标退出本批 |
| 微信 ClawBot | `weixin::automatic_recipient` 提供的活动绑定和自动接收授权代次 | `weixin::prepare` 校验当前绑定与授权。手动测试仍须匹配有效绑定。首次绑定和换绑默认关闭自动接收 |
| Windows 当前桌面 | `desktop::automatic` 只为已开启且可用的当前桌面生成授权代次。偏好按 Windows 用户和数据目录保存 | `desktop::current` 复核原许可，显示前再检查授权与截止时间。关闭再开不会恢复旧请求，Web 与守护进程不能创建许可 |

例如，进度到期时只有 QQ 和微信可用。读取统计期间，用户把 QQ 关闭再开启，将微信从 A 换成 B，并新增 Webhook。两个原目标的授权已变化，新目标没有进入本次计划，本次不会发给这三个目标。下一次事件重新捕获。只改渠道显示名称或等值重加密时应保留原修订号。

自动投递的每个目标都携带只读的 `NotificationGuard`。QQ 在获取令牌前检查资格，拿到令牌后逐段复核。微信在准备请求后再检查原授权是否仍有效。取消订阅、关闭后再开启无渔获提醒，都会使对应的旧请求失效。手动测试保留自己的资格检查。

宿主在配置锁外查询任务状态，随后用同一修订号标记提交。期间有配置写入时，在截止时间内读取新快照重查。锁不跨网络请求。自动 Webhook 请直接填写最终地址，执行器不跟随重定向，也不隐式重试。

> [!IMPORTANT]
> 发送前复核只能阻止尚未发出的请求。请求已经发出但响应丢失时，先核对原请求和接收端，避免重发。

## 各类提醒如何防止重复

- **渔获特殊通知。** `src/obsyc/agent/client_events.py` 发送事件。`obsyc-app/src/delivery.rs` 的 `Catches` 按实例 ID 和事件 ID 保存最近 128 个组合。同名鱼可以来自不同收竿，鱼名不能作为去重键。特殊通知、间隔计时和本地动效彼此独立。 `components/RadiantCatchAurora.tsx` 读取 `delivery.radiantWhale` 选择本地样式。自动投递读取 `delivery.sendOnRadiantCatch`，不能用动效是否播放来判断送达。
- **连续无渔获。** `obsyc-app/src/no_catch.rs` 的 `Episodes` 按原生任务和周期去重。确认收鱼后才开始新周期。外发前再次检查实例、任务选项和当前状态，停止条件优先。
- **购物和菜价。** `flows/subscriptionChecks.ts` 替 `flows/shoppingReminders.ts` 和 `flows/priceAlerts.ts` 在查询前申请一次性计划。要发的内容先在本机记下已发，再发出去，结果回来以后再改。星订单也通过 `services/subscriptionNotification.ts` 申请和提交计划。`notifications/receipts.ts` 按渠道 ID 和类型匹配回执。任一渠道受理时整批为 `accepted`。否则只要有 `partial` 或 `unknown` 就返回 `unconfirmed`，防止同一提醒被自动重发。其余情况返回 `notAccepted`，由相应订阅逻辑决定后续检查。
- **Telegram。** `obsyc-notification/src/telegram.rs` 只向固定的官方 API 发送纯文本。每段最多 4096 个 UTF-16 码元，每次提交前复核授权，沿用请求和批次截止时间。每段回执上限 64 KiB。全部受理后才报告成功。换令牌、聊天或话题会使旧计划失效。禁止重定向和自动重试。
- **Bark。** `obsyc-notification/src/bark.rs` 只向固定官方地址 `https://api.day.app/push` 以 JSON POST 推送纯文本，将 `device_key` 放在请求体内。按 JSON 转义后的字节预算拆分长消息以避开 APNs 4096 字节上限，每段提交前复核授权并沿用请求和批次截止时间，每段回执上限 16 KiB。修改设备密钥、分组或级别会使旧计划失效。禁止重定向和自动重试。
- **Server酱 Max。** `obsyc-notification/src/serverchan_max.rs` 按 UTF-8 预算拆分正文，每段提交前复核授权。每段须有 HTTP 200 和相同的十进制字符串 `pushid`、`message_id` 才能继续。后续拒绝或撤权保留先前受理的段数。丢失响应时保留未知状态，具体规则见[投递 IPC](notification-delivery-ipc.md)。
- **星订单。** `client/src-tauri/src/commands/overlay/star_order/mod.rs` 记录已处理的小时，跨整点后只在首分钟发出 `star-order-hour`。`hooks/app/useStarOrderReminder.ts` 在申请计划前后检查时间与开关。超过窗口不补发。该事件复用订阅投递接口，无需读取游戏画面。

## 新增事件或渠道

### 新增事件

1. 先定义哪一处能确认事件发生、用什么标识识别同一次执行，以及停止、重启和迟到事件如何处理。已有宿主状态足够时直接使用。需要 Agent 数据时验证来源与归属，避免解析日志计数。
2. 每项偏好只设一个修改入口。任务周期放在任务选项中。全局偏好同时检查 `notification_revisions.rs` 中的 `SWITCHES` 和 `preference`。当前函数对未识别的偏好缺省返回真，新增默认关闭的选项需要明确处理。
3. 复用 `Plan`、`track` 和 `dispatch`。把事件去重、异步等待及取消检查留在产生事件的模块。更新 `delivery_history.rs` 的 `Source`、`notifications/delivery.ts` 的 `HistorySource`、本地化文本和报告样例。

### 新增渠道

1. 先确定接收方身份和撤销条件。普通配置核对 `notifications/channel.ts`、`NotificationConfig` 与 `valid_automatic_destination`。活动会话还需要在准备请求时验证授权版本。不要让未知类型落入 Webhook 分支。
2. 凭据字段同时覆盖 `obsyc-config/src/config_secrets.rs`、`redact.rs` 和 `web.rs`。验证锁定时保留原密文，分享、备份、Web 查询、日志和历史不泄露密钥。界面展示配置状态，不依赖协议实现。
3. 在 `obsyc-notification/src/executor.rs` 注册目标并共享批次截止时间。通过 `submission.rs` 逐段复核许可，协议模块负责编码、分段和平台受理判断，参见 `webhook.rs`、`obsyc-notification/src/qq.rs`、`weixin/delivery.rs`。同步更新 `ChannelKind`、`HistoryChannel`、错误码和单渠道测试权限。新渠道的受理结果会影响购物与菜价的整批判断。
4. 在 `features/settings/NotificationSection.tsx` 核对自动接收列表、测试和历史。预览使用 `notifications/reportExamples.json` 和 `notifications/reportPreview.ts`。将可复用的格式和配置判断放在不依赖界面或全局状态的模块，避免 `notifications` 和 `utils` 互相导入。

## 冲突与回归验证

| 同时修改的部分 | 容易出现的错误 | 验证方法 |
| --- | --- | --- |
| 任务执行与统计读取 | 读数返回时已进入下一任务 | 用可控时钟触发到期，挂起读取，停止后释放，确认旧进度未发送 |
| 砍树计时与累计数量 | 重复累加或把上一任务的数量带到下一条 | 重放同一快照，修改周期后核对累计量，再切换同名任务并延迟旧快照 |
| 配置迁移与渠道授权 | 旧消息改投新目标 | 覆盖关闭再开启、换绑再换回、改名、重加密和单渠道凭据锁定 |
| 正文和示例 | 失败名称丢失，转义改变内容 | 比较纯文本、QQ Markdown 和默认 Webhook 解码后的任务、时间、数量及缺失值 |
| 订阅与历史 | 未知结果重复推送，晚回执覆盖新请求 | 让两个请求逆序完成，再测混合受理、仅未知、仅明确失败 |
| 常驻辅助与星订单 | 关闭常规报告时一并禁用整点提醒 | 分别检查辅助运行结束、整点、整点后超过一分钟恢复和本地静音 |

在仓库根目录按改动范围运行以下检查。网络测试使用本机模拟端点。等待具体回执或任务状态，避免按固定秒数推测异步操作已经完成。

```bash
cargo test --manifest-path client/src-tauri/Cargo.toml --locked -p obsyc-app -p obsyc-notification --lib
pnpm --dir client test
uv run --frozen pytest tests/test_docs_and_mcp.py -v
```

定位漏发时，先核对[投递历史与回执](notification-delivery-ipc.md)，再查对应事件的生成条件。构建和提交前检查见[测试、CI 与发布](testing-and-ci.md)。

### 接收方身份与旧配置

无 ID 的渠道按原始数组下标投影为 `__legacy_channel_idx_N__`。显式 ID 若以该命名空间或 `__explicit__:` 开头，运行时再加一层 `__explicit__:`。凭据仍按磁盘原 ID 打开，保存时恢复原 ID，锁定项的原始下标只用于回填。显式重号跨类型排除。订阅按类型和投影 ID 关联回执；旧宿主返回歧义结果时保留待确认状态。

### 手测回执归属

设置卡片按渠道类型与目标 ID 查找当前手测。草稿的投递字段改变、目标移除或锁定时立即撤销该卡片的展示资格。即使改回原值，也只有新一代手测可以创建展示状态。只改显示名或自动开关不撤销。宿主仍按原请求保存历史，自动投递不写手测栏。索引不存凭据、凭据片段或摘要。
