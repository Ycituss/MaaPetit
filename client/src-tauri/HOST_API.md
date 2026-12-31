# 宿主的接口

按地址能向宿主要什么、让它做什么，写给接别的客户端或者写脚本的人。清单和 [`lib.rs`](crates/obsyc-web/src/lib.rs)、[`obsyc/mod.rs`](crates/obsyc-web/src/obsyc/mod.rs) 里的路由表一致，路径省略 `/api` 前缀。

除了 `POST /session/pair`，都要先配对。`/credentials/set`、`/credentials/remove`、`/updates/proxy`、`/sessions/revoke`、`/notifications/test`、`/notifications/qq/start`、`/notifications/qq/poll` 和 `/notifications/qq/botkey/` 下的三个还只能在宿主这台电脑上问，再有这样的，要加进 `session.rs` 的 `require`。

路由表里 `for Host` 的那些，桌面端的页面也问得到，中间没有网络；`for WebState` 的只有浏览器和别的客户端问得到。窗口、悬浮窗、任意文件和程序这些只有桌面端能做的，是它自己的命令，跟着版本一起改，不列在这里。怎样加一个地址，见[加一样同类的东西](../../docs/zh-cn/develop/layered-framework.md#加一样同类的东西写哪几处)。

| 功能 | 宿主行为 |
| --- | --- |
| [聚合数据](#聚合数据) | 共享查询、缓存和变更规则。 |
| [账号与统计](#账号与统计) | 账号筛选由订阅方保留，修改后广播刷新信号。 |
| [项目与媒体](#项目与媒体) | 浏览器读取项目声明和允许的媒体。原始文件读取、工作目录查询留在宿主。 |
| [配置与迁移](#配置与迁移) | 共享版本冲突处理。恢复和导入均通过受限配置视图。 |
| [外观](#外观) | 浏览器主题、布局、当前页独立保存。上传文件按内容寻址。 |
| [凭据](#凭据) | 客户端只能设置、删除和查看脱敏状态。 |
| [服务与会话](#服务与会话) | 终端或本机签发配对码。浏览器可管理会话。 |
| [设备与运行环境](#设备与运行环境) | 宿主负责加载库和诊断安装。客户端按宿主平台列出可用设备。 |
| [实例与资源](#实例与资源) | 浏览器用实例快照读取状态。切换资源前先释放旧包。 |
| [截图与输入](#截图与输入) | 订阅随连接清理。HDR 从共享配置加载。 |
| [启动准备](#启动准备) | 浏览器只能选择已登记的程序和项目声明的启动任务。 |
| [任务与历史](#任务与历史) | 配置保存计划，宿主时钟认领触发时段，提交后按原始原生任务组结算。 |
| [通知](#通知) | 结果由宿主发送。测试与 QQ 绑定有单独接口。 |
| [存储与日志](#存储与日志) | 浏览器导出可见日志。完整诊断 ZIP 和 WebView 运行时清理留在本机。 |
| [更新](#更新) | Web 可查询官方版本、替换代理和安装符合平台与摘要要求的便携包。补丁、下载位置和解压参数由宿主控制。 |

## 配置、事件与任务

- `GET /config` 返回 `{revision, config}`。提交带上读到的版本以及可选的 `change`。普通保存返回本次提交的 `revision`、`lockedSecrets` 和 `storeError`。客户端用同一份回执更新版本和锁定状态。凭据恢复后需要重新读取完整配置时，只有本地没有更新编辑并且成功应用快照，才能采用读到的版本。HTTP 的 409、422、500 分别对应 `CommitError` 的 conflict、invalid、persistence。冲突后提示用户并重新拉取，禁止把旧内容套上新版本重试。
- 配对码单次有效。配对会话与本地操作员处于同一信任级别。任务使用宿主进程的系统权限执行，包括以管理员身份运行的宿主。只允许受信任的设备配对。桌面专用功能仍依赖本地接口，配置快照继续隐藏凭据。两种进程在恢复配置前都取得数据目录写锁。
- 配置、实例、Agent、统计和兑换码事件通过 `EventBus` 分发。WebSocket 只发送增量信号。断线或消息积压后重新连接并重读配置、实例和日志。代理与通知密钥不通过快照返回。
- 手动启动可以在客户端进行交互式设备选择和运行前确认。定时与自启动由 Rust 根据项目声明和已保存的实例解析。宿主保留任务组、原生任务 ID 和停止标志，结算后将最近 200 条记录原子写入 `config/runs.json`。主动停止与执行失败使用不同的通知条件。已提交的任务在网页关闭后继续运行。
- 手动启动先调用 `tasks/begin`，宿主返回本轮 `run_id`。准备期间 `connect` 和 `DELETE resource` 通过查询参数传入 `run_id`，`resource/load` 在请求体中传入。空闲时允许独立连接和切换资源。旧连接完成时不能替换当前控制器。
- Win32 和 Gamescope 的项目任务在保存配置后调用 `POST /obsyc/instances/:id/prepare`，传入 `{kind:"saved", run, revision, selected}`。其中 `selected` 是选中任务的 ID 数组。宿主检查权限和锁屏状态，执行已登记的前置操作，等待设备就绪并连接。
- 识别画面比例并保存后，`tasks/start` 携带 `saved_revision`。宿主按该版本重新生成任务参数，核对选中 ID、顺序和入口。未指定版本的自定义任务仍使用原提交格式。
- 指定 `saved_revision` 时，省略 `agent_configs` 或传入 `null` 会使用项目声明的 Agent，与定时执行一致。显式传入的 Agent 必须匹配项目声明。空数组表示不启动 Agent，依赖自定义动作的任务需要相应的 Agent。
- 运行计时使用 `active_run.startedAt`（Unix 毫秒）。运行历史以 `outcome` 判断整轮结果。主动停止时，配合退出的底层任务也可能返回 `Succeeded`。
- Web 发起会话每 20 秒调用 `tasks/renew`，请求体为 `{run_id}`。准备期间撤销会话、会话到期或 90 秒未续期，宿主取消准备。`tasks/start` 提交后由宿主接管。
- `tasks/run` 用 `{run_id, tasks}` 追加任务，追加的原生任务 ID 纳入本轮记录和通知。`tasks/stop` 用 `{run_id}` 停止指定轮次。准备阶段的清理请求另带 `reason`（`preparationFailed` 或 `preparationCancelled`），仅在宿主尚未接收任务时生效。原生自停动作由宿主核对触发任务的 ID，桌面端结算后退出，daemon 继续服务。
- 桌面端自己的命令带有窗口、文件与进程参数，照着它们批量生成地址会扩大浏览器权限。两边都能问的写在 `for Host` 的同一张路由表里，只登记一次。协议类型生成应以 Rust 的可序列化业务类型为输入，先覆盖配置变更、提交错误和事件，再考虑其余接口。

## 地址清单

### 聚合数据

- 桌面端图标使用 `mp-icon` 协议，由宿主按图标清单返回图片，无需启用 Web 服务。
- `POST /aggregator/prepare`、`POST /aggregator/fetch`、`GET /aggregator/icon`、`POST /aggregator/mutate`、`GET /aggregator/status`、`POST /aggregator/cache/clear`

### 账号与统计

- `GET /fertilizer-timer`、`POST /fertilizer-timer/clear`、`GET /account-state`、`GET /redeem-codes`、`POST /redeem-codes/status`、`GET /fishing-stats`、`POST /fishing-stats/clear`、`GET /harvest-stats`、`POST /harvest-stats/clear`、`GET /neighbor-stats`、`POST /neighbor-stats/update`、`POST /stats-accounts/delete`、`POST /fishing/flick-calibration/reset`、`POST /fishing/cast-aim-calibration/reset`、`GET /scan-report`、`GET /album-sync`、`GET /bag-scan`、`GET /living-icons`、`POST /living-icons/download`、`POST /living-icons/stop`、`GET /account-record`、`POST /account-record`

友邻日报查询返回当前账号按日期归档的 `days` 和版本号 `revision`。手动修改时在 `edit` 中传入 `revision`、`day`、`name`、`task` 和 `status`，成功后返回更新的日报。切换账号或记录已变化时，更新请求返回 409，客户端应重新读取后再修改。

配肥计时查询返回当前记录或 `null`。`hostNow`、`startedAt` 和 `dueAt` 均为 Unix 毫秒时间戳。客户端按宿主时间显示倒计时，收到 `fertilizer-timer-changed` 后重新查询，只有 `handled` 为真时才直接清除完成记录。取消计时或清除记录均需传入对应的 `id`。

`GET /account-record` 返回一份按账号存的记录，`record` 是它的名字；有哪些记录见 `obsyc-account/src/account_records.rs`，每种存什么、能改什么写在同名的模块开头，一问一答的样子见 `tests/fixtures/records/`。`accountKey` 省略时是当前账号的，点名的账号这里还没有时也可能是；不是账号时 HTTP 返回 400。要给一个账号存东西、先看它现在有什么时，带上 `toChange=true`：返回的是存的时候从哪一份改起，这个账号这里还没有也答得出。只是问，什么也不改，存下东西以后它才进 `accounts`。返回里 `account_key` 是实际读的账号，`accounts` 是能选的账号，`left_out` 是读不出来、没有给出的条数，其余是记录里的内容。几个账号共用一份的记录，`account_key` 是 `default`，`accounts` 是空的。`POST /account-record` 照 `changes` 逐项修改，返回同样的内容，并发出 `account-record-changed`：收到的客户端照原来的账号重读。智能体自己写了记录，或者它的一个任务结束了，发出 `records-written`：游戏里可能换了账号，没有挑过账号的客户端要重新问当前账号的。

`record` 是 `backpack` 时，返回的是这个账号手头有什么。`inventory` 是主机端按记录算好的结论，客户端照着显示，不再自己判断：

- `items`　物品编号 → `levels`，每个星级一项，没有星级的只有一项。`count` 是肯定有的，`sure` 表示没有更多。另外几项只在说得上时才有：`old` 是上次查看以前的旧数量（没读清时为 `null`），`unread` 是看到了但没读清数量，`maybe` 是灶台上没认出的格子可能是它，`at` 是读到或填写的时间，`typed` 是手动填的。`starless` 表示有一格没看清星级，哪一级都可能更多。`given` 表示没看清数量的里面已经送出去过，不能再说至少还有一件。
- `unknown`　可能有、但没有数量的材料编号 → 星级，没有星级的是 0。材料既不在 `items` 也不在这里，就是没有。
- `looks`　扫描过的页签，和食材（`ingredients`）最后一次查看的时间、没认准的格数和件数。
- `unreadable`　记录读不出来的页签，食材是 `ingredients`。不在 `looks` 里、也不在这里的，是从没扫描过。
- `unrecognized`、`unread_stacks`、`complete`、`source`、`updated_at` 只说食材。料理记录的 `inventory` 是其中食材的那部分，只给看。

`before_account` 为真表示识别到账号以前记下的还单独留在 `default.json`，没有并进这个账号。

它的 `changes` 是手动改的件数，食材和别的东西都在这里改：物品编号 → 各星级的件数，有星级的写三项，没有星级的只有一项。某一星级是 `null` 表示没改；整个是 `null` 表示不再记着它，有没有就不知道了，肯定没有要写 0。这些修改一次写入，有一处不对就都不改。

扫描背包、扫描喜好、扫描料理库存和扫描料理菜谱读到的没有接口可存：任务一结束，主机端就从报告里存进扫描时登录的账号，再通知各个页面（`obsyc-account` 的 `scan_reports.rs`）。主机端上次没来得及存的，启动时看一次：记录在那以后没有改过才补存。同一次扫描只存一遍，记录里的 `last_scan` 是最近存进去的那一次的编号；扫描开始以后手动改的不会被盖掉。每份记录一次写入，写不了时保持原样。

`GET /scan-report` 返回一次扫描的进度和结果。`report` 是 `album-sync`、`bag-scan`、`craft-queue`、`inventory-scan`、`neighbor-scan` 或 `recipe-scan`，`session` 是发起扫描时给的编号，还没有这一次的报告时返回 `null`；不写时是最近一次的，可能是更早的那一次。没有发起扫描的页面要接着显示，就用 `GET /obsyc/state` 里这个实例的 `session`：它是正在跑的这一次的编号，还在找游戏窗口、还在连接时是 `null`。由主机端存的报告里有 `kept`：存好以前是 `null`，之后的 `outcome` 是 `saved`（另有存给谁的 `account`，和页面现在显示的是不是它 `in_use`；`unsaved` 是没存下的部分，例如 `ingredients`）、`mismatch`（是别人的游戏）、`unsure`（没读到 UID，说不准是谁的）、`outdated`（主机端没赶上，记录在那以后改过）、`nothing`（什么都没读到，或者没有成功，而这种扫描只有成功才存）、`stopped`，或 `failed`（另有原因 `reason`）。`GET /album-sync` 和 `GET /bag-scan` 是早先发布的名字，读的是同一份报告；新的报告不再另起。

### 项目与媒体

- `GET /interface`、`GET /assets/project`、`GET /music/bugu-tunes/songs`

### 配置与迁移

- `GET /config/backups`、`POST /config/backups`、`POST /config/export`、`GET /config`、`PUT /config`、`POST /config`

`GET /config` 用 `null` 占位，隐藏当前版本不认识的通知渠道。无 ID 的旧渠道用 `legacyChannelIndex` 指向读取时的原始位置。保存成功后，若可见渠道在磁盘上没有从零连续排列，`PUT /config` 的回执会带 `notificationChannelSlots`。数组按可见渠道顺序给出从零起算的实际下标。字段缺省时沿用提交顺序。

客户端只按本次确认的快照更新旧渠道标识，后续编辑照常排队。宿主从同一配置修订恢复未知渠道和未知通知选项。已知开关的修改独立生效，包括关闭自动发送、Bot 查询和远程控制。

### 外观

- `POST /background-image`、`GET /background-image`

### 凭据

- `GET /credentials`、`POST /credentials/set`、`POST /credentials/remove`

### 服务与会话

- `GET /ws`、`GET /heartbeat`、`GET /sessions`、`POST /sessions/revoke`、`DELETE /session`、`POST /session/pair`

### 设备与运行环境

- `GET /obsyc/initialized`、`GET /obsyc/devices`、`GET /obsyc/windows`、`GET /obsyc/wlroots-sockets`、`GET /obsyc/gamescope-instances`、`GET /obsyc/macos-permissions`、`POST /obsyc/macos-permissions`、`GET /system/directml-adapters`、`POST /system/inference-benchmark`、`GET /system/locked`、`GET /system/is-elevated`

### 实例与资源

- `GET /obsyc/state`、`PUT /obsyc/instances/:id`、`DELETE /obsyc/instances/:id`、`POST /obsyc/instances/:id/connect`、`POST /obsyc/instances/:id/disconnect`、`POST /obsyc/instances/:id/window-hold`、`DELETE /obsyc/instances/:id/window-hold/:hold_id`、`DELETE /obsyc/instances/:id/resource`、`POST /obsyc/instances/:id/resource/load`

### 截图与输入

- `POST /obsyc/instances/:id/click`、`POST /obsyc/instances/:id/screenshot`、`POST /obsyc/instances/:id/screenshot/subscribe`、`POST /obsyc/instances/:id/screenshot/unsubscribe`

### 启动准备

- `POST /preflight`、`POST /obsyc/instances/:id/prepare`

### 任务与历史

- `GET /runs`、`POST /obsyc/instances/:id/tasks/begin`、`POST /obsyc/instances/:id/tasks/renew`、`POST /obsyc/instances/:id/tasks/run`、`POST /obsyc/instances/:id/tasks/start`、`POST /obsyc/instances/:id/tasks/stop`、`POST /obsyc/instances/:id/tasks/:task_id/pipeline`

### 通知

`GET /notifications/history` 读取进程内的一份快照，含 `automatic` 和 `tests`。渠道回执使用脱敏 ID，每笔最多列出 64 个渠道，另以 `omittedChannels` 标明省略数量。查询不发起投递，宿主重启后历史清空。

- `GET /notifications/history`、`POST /notifications/test`、`POST /notifications/qq/start`、`POST /notifications/qq/poll`、`POST /notifications/qq/botkey/start`、`POST /notifications/qq/botkey/poll`、`POST /notifications/qq/botkey/cancel`

### 完整性校验

- `GET /diagnostics/integrity`、`POST /diagnostics/integrity/recheck`
- 事件　`integrity-changed`（Fast/Full 结果语义变化时推送，收到后再问一次 `GET /diagnostics/integrity`）

### 存储与日志

浏览器打开或刷新时读取宿主已有的日志。手动清空实例日志会影响共享缓冲区，其他客户端已经显示的记录可能保留到下次刷新。

- `POST /storage/usage`、`POST /storage/cleanup`、`POST /storage/logs`、`POST /obsyc/save-draw`、`GET /logs`、`POST /logs/:id`、`DELETE /logs/:id`、`GET /feedback-nodes`

### 更新

- `GET /updates`、`POST /updates/proxy`、`POST /updates/install`
