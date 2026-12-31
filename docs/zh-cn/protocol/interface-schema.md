# Interface 与任务配置

Obsyc 采用 ObsycFramework ProjectInterface v2 规范（`interface_version: 2`）描述控制器、资源目录、Python Agent 进程、任务分组、任务队列与可调选项。主清单位于仓库根目录 `interface.json`，具体任务与选项按职责拆分在 `tasks/*.json` 与 `options/*.json` 中。

> [!NOTE]
> `interface.json`、`tasks/` 与 `options/` 均位于仓库根目录（打包后位于运行包根目录），不在 `resource/` 子目录下。修改或新增分片文件后，运行 `python scripts/release.py check` 可校验所有导入路径、语言文件与 JSON 语法。

## 文件分层结构

客户端与 MCP 服务器（`python -m obsyc.mcp`）启动时先读取 `interface.json`，再按 `import` 数组的声明顺序依次读取分片文件并合并顶层字段：

- **列表型字段**（`task`、`pretask`、`preset`、`global_option`、`setting`）：按 `import` 顺序追加拼接。
- **字典型字段**（`option`）：按选项键名合并到同一命名空间，后导入的同名键会覆盖先导入的定义，因此所有分片中的选项键名须保持全局唯一。

当前 `interface.json` 导入的 17 个分片文件如下：

| 路径 | 包含顶层键 | 职责说明 |
| --- | --- | --- |
| `options/GameKeys.json` | `global_option`, `setting`, `option` | 游戏内手机、地图、背包、交互、对话推进键位，以及自动对话分支策略 |
| `options/Runtime.json` | `global_option`, `setting`, `option` | 游戏窗口失焦行为（`FocusLostBehavior`）、任务运行期间防止自动睡眠（`TaskKeepAwake`）、遮挡 UID（`TaskUidMask`）、画面比例配置（`GameDisplayProfile`）与鼠标/镜头移动风格（`MouseMotionSpeed`） |
| `options/Gathering.json` | `option` | 采集相关选项 |
| `options/MacOSHost.json` | `option` | macOS 宿主相关选项 |
| `tasks/StartGame.json` | `task`, `option` | 游戏启动任务 `start_game`（按队列位置拉起官方启动器、重连窗口并进入主界面） |
| `tasks/Routine.json` | `option`, `task` | 飞件箱、活动中心、络米足迹、万象收藏、星空街市交游、自动寻路、兑换码共 7 项日常任务 |
| `tasks/Fishing.json` | `option`, `task` | 鱼塘自动钓鱼、海岸巡逻钓鱼、星空街市绕桥钓鱼，以及开发任务 `coastal_patrol_test` 与 `inspect_daily_ui` |
| `tasks/Cooking.json` | `option`, `task` | 自动做菜 `auto_cook`、性价比做饭 `value_cook`、商店批量购买食材 `shop_bulk_buy` 及其品质范围、轮数与购买参数选项 |
| `tasks/TreeChopping.json` | `option`, `task` | 自动砍树任务 `tree_chopping` 及路线选项、拾取砍树掉落物任务 `tree_chopping_pickup` |
| `tasks/CloseGame.json` | `option`, `task` | 队列收尾关闭游戏任务 `close_game` |
| `tasks/Daily.json` | `option`, `task` | 开发中占位任务（`daily_routine`、`crop_market_check`、`galactic_bazaar_daily`）及其子模块选项 |
| `tasks/Exploration.json` | `global_option`, `setting`, `option` | 11 项常驻辅助开关、自动拾取过滤规则、节奏挑战音频识别与自由按键试按开关（通过设置项与 `Obsyc_Exploration` 会话生效，不含队列 `task`） |
| `tasks/Gathering.json` | `option`, `task` | 采集相关任务及选项 |
| `tasks/Navigation.json` | `option`, `task` | 自动寻路相关任务及选项 |
| `tasks/Presets.json` | `preset` | 新建配置页时可选的 6 套内置任务预设 |
| `tasks/AutoRecovery.json` | `option`, `task` | 独立自动复位任务，通过友呼或指定星空码拜访星球，确认回家加载完成后按配置移动或等待 |
| `tasks/CustomMovement.json` | `option`, `task` | 独立自定义移动任务，按配置顺序模拟移动或等待按键 |

## interface.json 顶层字段

### 基础元数据与更新标识

| 字段 | 当前值 / 类型 | 说明 |
| --- | --- | --- |
| `interface_version` | `2` | ObsycFramework ProjectInterface 协议主版本 |
| `name` / `label` | `"Obsyc"` | 项目内部标识与显示名称 |
| `version` | `"0.1.19-beta.1"`（随发版递增） | 项目业务版本号，也是运行包、源码包、增量补丁与 Git 标签 `v<version>` 的唯一基准 |
| `welcome` / `description` / `contact` | `"$interface.*"` | 走多语言字典解析的欢迎语、简介与反馈渠道说明 |
| `license` | `"AGPL-3.0-only AND LGPL-3.0-only AND Apache-2.0 AND MIT"` | 聚合运行包涉及的代码、框架与模型 SPDX 许可表达式 |
| `github` | `"https://github.com/Ycituss/Obsyc"` | 上游仓库地址 |
| `mirrorchyan_rid` | `"Obsyc"` | Mirror酱分发资源 ID，`mirrorchyan_multiplatform` 设为 `true` |
| `auto_update_ui` / `auto_update_obsycfw` | `true` / `true` | 允许客户端托管界面与底层框架更新检查 |
| `icon` | `"resource/icon.png"` | 应用图标相对路径 |
| `agent_OS` | `["win", "linux"]` | 当前支持的目标操作系统标识 |

### 多语言映射与 `$i18n_key` 解析

`languages` 字段将区域代码映射到语言包文件：

```json
"languages": {
  "zh_cn": "resource/i18n/zh_cn.json",
  "zh_tw": "resource/i18n/zh_cn.json",
  "en_us": "resource/i18n/en_us.json",
  "ja_jp": "resource/i18n/en_us.json",
  "ko_kr": "resource/i18n/en_us.json",
  "vi_vn": "resource/i18n/vi_vn.json"
}
```

在 `interface.json`、`tasks/*.json` 与 `options/*.json` 中，凡是 `label`、`description`、`pattern_msg` 字段以 `$` 开头（例如 `"$task.claim_mail.label"`），解析器会去掉前导 `$`，在当前语言 JSON 的扁平键值表中查找对应译文；若键名缺失则回退为去掉 `$` 后的原始键名字符串。`tests/test_i18n_integrity.py` 会在 CI 中校验中英语言包与所有 `$` 引用键的完整性；`vi_vn.json` 为社区维护语言包，CI 只校验其键名均被引用且不含中文，缺失的越南语键不会阻断构建。

### 控制器声明（`controller`）

Obsyc 在 `interface.json` 中声明 1 个 Windows 控制器与 2 个 Linux 控制器（前端会根据后端操作系统自动过滤不可用的类型）：

| 字段 | `petit_windows` | `petit_linux_gamescope` | `petit_linux_portal` | 说明 |
| --- | --- | --- | --- | --- |
| `type` | `"Win32"` | `"Linux"` | `"Linux"` | 底层控制器类型 |
| `display_short_side` | `720` | `720` | `720` | 截图短边缩放基准；16:9 窗口统一归一化到 `1280x720` 逻辑坐标系 |
| 截图方式 | `FramePool`（回退 `DXGI_DesktopDup_Window` → `ScreenDC` → `PrintWindow`） | `PipeWire`（`pipewire_source: "Gamescope"`） | `PipeWire`（`pipewire_source: "Portal"`） | Windows 走桌面窗口帧池；Linux 走 PipeWire 节点或 ScreenCast 门户 |
| 输入方式 | `mouse: "Seize"`, `keyboard: "Seize"` | `input: "Libei"`（`use_win32_vk_code: true`） | `input: "UInput"`（`use_win32_vk_code: true`） | Linux 启用 `use_win32_vk_code: true`，自动将 Win32 VK 键码映射为 Linux evdev 码 |
| 其他关键字段 | `permission_required: true`，`class_regex` / `window_regex` | 运行时自动发现 Gamescope 节点与 EIS socket | 连接时弹出 ScreenCast 门户并由桌面输入屏幕像素尺寸 | Windows 端开启 HDR 兼容时还会外挂 `CustomController` 代理 |

当桌面端 `hdrCaptureMode` 处于 `auto`（默认）或 `force` 时，Rust 宿主会在 `Win32Controller` 外层透明挂载零 PNG 编解码的 `CustomController` 完成 FP16 GPU 色调映射，外层同样按 `display_short_side: 720` 输出 `CV_8UC3` 图像（16:10 全屏模式下改由 `set_screenshot_use_raw_size(true)` 保留原生尺寸并交由 Python `game_view.py` 换算）。

### 资源与 Agent 进程（`resource` / `agent`）

- `resource`：固定声明 `"default"` 资源集，`path` 为 `["./resource"]`，绑定 `controller: ["petit_windows", "petit_linux_gamescope", "petit_linux_portal"]`。ObsycFramework 从 `./resource/pipeline/` 与 `./resource/model/ocr/` 加载流水线和 OCR 模型。
- `agent`：`child_exec` 保留 `"./python/python.exe"`，`child_args` 为 `["-u", "-m", "obsyc.agent"]`。ObsycFramework 启动 AgentClient 后，会自动把生成的 `AgentIdentifier`（`socket_id`）追加到 `child_args` 末尾拉起子进程。在非 Windows 平台上，若 `./python/python.exe` 不存在，Rust 端 `crates/obsyc-obsyc/src/agent.rs` 会按 `OBSYC_PYTHON` → `./python/bin/python3` → `./python/bin/python` → `./.venv/bin/python3` → `./venv/bin/python3` → `PATH` 中的 `python3` 自动解析解释器，既不破坏 Windows 便携包与 HTTP 白名单校验，也兼容 Linux venv/系统 Python。

### 任务分组与开发隐藏组（`group` / `HIDDEN_GROUPS`）

`interface.json` 共定义 6 个任务分组：

| 分组 `name` | 中文名称 | 图标 | 可见性规则 |
| --- | --- | --- | --- |
| `routine` | 日常领取 | `Gift` | 默认面向所有用户可见 |
| `game_control` | 游戏启停 | `Power` | 默认面向所有用户可见 |
| `periodic` | 自动钓鱼、做菜与砍树 | `Compass` | 默认面向所有用户可见 |
| `experimental` | 实验性任务 | `FlaskConical` | 默认面向所有用户可见 |
| `daily` | 日常（开发中） | `Calendar` | 任务带 `"developer_only": true`，仅客户端开启开发者模式时在界面显示，且会被 MCP 屏蔽 |
| `developer` | 开发与调试 | `Wrench` | 任务带 `"developer_only": true`，且被 MCP 列入 `HIDDEN_GROUPS` 强制屏蔽 |

在 `src/obsyc/mcp/` 中，`visible()` 同时拦截命中 `HIDDEN_GROUPS`（`{"developer", "developer_zhaoxi", "developer_xinghai"}`）、带 `"developer_only": true` 或入口为 `Obsyc_RouteTest` 的任务，确保其不会暴露在 `get_setup_status`、`list_tasks`、`list_presets`、`get_task_options` 中，且会被 `add_task`、`remove_task`、`reorder_tasks`、`apply_preset`、`set_task_enabled`、`set_task_option` 拒绝或原位跳过。

### 遥测端点配置（`telemetry`）

`telemetry.sentry` 声明正式发行版的崩溃与诊断上报参数：

- `dsn`：Sentry 采集地址。
- `environment`：`"production"`（前端在 `import.meta.env.DEV` 或调试构建下会直接阻断遥测初始化）。
- `tracing`：`true`，`traces_sample_rate: 1.0`，`node_trace_sample_rate: 0.1`，`failure_attachments_sample_rate: 1.0`。
- `failure_upload_endpoint`：失败现场诊断包上传地址。
- `coastal_sample_endpoint`：海岸巡逻困难帧（已预先遮黑右下角 UID）上传地址。

## 任务全表

### 正式任务与开发任务（`task`）

`start_game` 已调整为普通任务（保留对历史配置 `__MXU_PRETASK__start_game` / `__MXU_PRETASK__start_game_macos` 的自动兼容迁移），可排在队列任意位置；宿主在执行到 `start_game` 分段时自动通过已配置的 Python 解释器运行 `obsyc.agent.start_game` 完成启动器拉起与窗口重连。

| 任务 `name` | 中文标签 | 定义文件 | 分组 | 默认勾选 | 开发者专属 | 入口节点 `entry` | 关联选项 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `start_game` | 启动游戏 | `tasks/StartGame.json` | `game_control` | `true` | 否 | `Obsyc_StartGame` | `StartGameProgram`, `StartGameTimeout` |
| `claim_mail` | 领取飞件箱 | `tasks/Routine.json` | `routine` | `true` | 否 | `Obsyc_ClaimMail` | `Mail_DeleteRead` |
| `claim_events` | 活动中心签到与领奖 | `tasks/Routine.json` | `routine` | `true` | 否 | `Obsyc_ClaimEvents` | 无 |
| `claim_footprints` | 领取络米足迹 | `tasks/Routine.json` | `routine` | `true` | 否 | `Obsyc_ClaimFootprints` | 无 |
| `claim_encyclopedia` | 领取万象收藏 | `tasks/Routine.json` | `routine` | `true` | 否 | `Obsyc_ClaimEncyclopedia` | 无 |
| `claim_bazaar_daily` | 星空街市 · 每日交游领奖 | `tasks/Routine.json` | `routine` | `false` | 否 | `Obsyc_ClaimBazaarDaily` | 无 |
| `auto_navigate` | 自动寻路（前往星空街市 / 找友邻） | `tasks/Routine.json` | `routine` | `false` | 否 | `Obsyc_AutoNavigate` | `Nav_Mode`, `Nav_CustomNpc` |
| `redeem_codes` | 兑换码兑换 | `tasks/Routine.json` | `routine` | `false` | 否 | `Obsyc_RedeemCodes` | `Redeem_UseBuiltin`, `Redeem_Codes` |
| `fishing_coastal` | 海岸巡逻自动钓鱼 | `tasks/Fishing.json` | `periodic` | `false` | 否 | `Obsyc_CoastalFishing` | `CoastalFishing_MaxCatches`, `CoastalFishing_CustomStop`, `CoastalFishing_AutoRecover`, `CoastalFishing_TargetQuality`, `CoastalFishing_AutoEat`, `CoastalFishing_RecordHarvest` |
| `fishing_bazaar_bridge` | 星空街市绕桥自动钓鱼 | `tasks/Fishing.json` | `periodic` | `false` | 否 | `Obsyc_BazaarBridgeFishing` | `BazaarFishing_MaxCatches`, `BazaarFishing_AvoidCompetition`, `BazaarFishing_AutoEat`, `BazaarFishing_RecordHarvest` |
| `auto_cook` | 自动做菜 | `tasks/Cooking.json` | `periodic` | `false` | 否 | `Obsyc_AutoCook` | `AutoCook_Scope`（选 `selected` 时显示 `AutoCook_MaxRounds`，选 `plan` 时显示 `AutoCook_Plan`、`AutoCook_MaxStars`、`AutoCook_Reserve`）, `AutoCook_MaxQuality`, `AutoCook_MaxBatch`, `AutoCook_StopWhenFull`, `AutoCook_MiracleFeastScreenshot` |
| `value_cook` | 性价比做饭 | `tasks/Cooking.json` | `periodic` | `false` | 否 | `Obsyc_ValueCook` | `ValueCook_Least`, `ValueCook_Portions`, `ValueCook_Fruit`, `ValueCook_Vegetable`, `ValueCook_Fish`, `ValueCook_Flower`, `ValueCook_MaxQuality`, `ValueCook_MaxStars`, `ValueCook_Keep`, `ValueCook_Preview` |
| `shop_bulk_buy` | 商店批量购买食材 | `tasks/Cooking.json` | `periodic` | `false` | 否 | `Obsyc_ShopBulkBuy` | `ShopBuy_Items`, `ShopBuy_Loops`, `ShopBuy_CustomLoops` |
| `close_game` | 关闭游戏 | `tasks/CloseGame.json` | `game_control` | `false` | 否 | `Obsyc_CloseGame` | `CloseGame_Mode` |
| `coastal_patrol_test` | 海岸巡逻跑图测试（不钓鱼） | `tasks/Fishing.json` | `developer` | `false` | 是 | `Obsyc_CoastalPatrolTest` | 无 |
| `inspect_daily_ui` | 一键采图与 OCR 校准导出 | `tasks/Fishing.json` | `developer` | `false` | 是 | `Obsyc_InspectUI` | `Inspect_Tag` |
| `auto_recovery` | 自动复位 | `tasks/AutoRecovery.json` | `experimental` | `false` | 否 | `Obsyc_AutoRecovery` | `AutoRecovery_UseStarCode` 默认关闭，开启后使用 `AutoRecovery_StarCode`（仅 Windows）；`AutoRecovery_CustomMovement` 开关，子选项 `AutoRecovery_Movements` 保存按顺序排列的移动步骤 |
| `custom_movement` | 自定义移动 | `tasks/CustomMovement.json` | `experimental` | `false` | 否 | `Obsyc_CustomMovement` | `CustomMovement_Movements` 保存按顺序排列的移动或等待步骤 |
| `daily_routine` | 日常一条龙（开发中占位） | `tasks/Daily.json` | `daily` | `false` | 是 | `Obsyc_DailyRoutine` | `Daily_Modules`, `Daily_T1_Modules`, `Daily_T2_Modules`, `Daily_BuyStarAnchors`, `Daily_CropMarketMinRatio`, `Daily_StarExpressMaxOrders`, `Daily_ReturnHome`, `Daily_SkipCompletedToday`, `Daily_LittleCornerBrowseCount`, `Daily_DeleteReadMail`, `GameKey_Phone`, `GameKey_Map`, `GameKey_Backpack`, `GameKey_Interact` |
| `crop_market_check` | 今日菜市查价与出货（开发中占位） | `tasks/Daily.json` | `daily` | `false` | 是 | `Obsyc_CropMarket` | `Daily_CropMarketMinRatio`, `GameKey_Map`, `GameKey_Interact` |
| `galactic_bazaar_daily` | 星空街市每日交游（开发中占位） | `tasks/Daily.json` | `daily` | `false` | 是 | `Obsyc_GalacticBazaar` | `GameKey_Map`, `GameKey_Phone` |

## 内置预设全表

`tasks/Presets.json` 定义了新建配置页时的 6 套预设模板（客户端会按默认规则在队列首位自动附带 `start_game`）：

| 预设 `name` | 中文标签 | 图标 | 默认启用的任务（`enabled: true`） | 默认附带但未勾选的任务（`enabled: false`） |
| --- | --- | --- | --- | --- |
| `DailyClaims` | 日常领奖 | `Gift` | `claim_mail`, `claim_events`, `claim_footprints`, `claim_encyclopedia` | `close_game` |
| `InlandLakeFishing` | 鱼塘自动钓鱼 | `Compass` | `fishing_inland_lake` | `close_game` |
| `AutoCook` | 自动做菜 | `ChefHat` | `auto_cook` | `close_game` |
| `TreeChopping` | 自动砍树 | `TreePine` | `tree_chopping` | `tree_chopping_pickup`、`close_game` |
| `CoastalFishing` | 海岸巡逻自动钓鱼 | `Compass` | `fishing_coastal` | `close_game` |
| `BazaarBridgeFishing` | 星空街市绕桥自动钓鱼 | `Compass` | `fishing_bazaar_bridge` | `close_game` |

## 选项类型与持久化结构

### 四种选项类型契约

任务与全局设置共使用 `select`、`switch`、`checkbox`、`input` 四种选项类型（客户端与 MCP 校验器另兼容 `hotkey` 结构）。清单定义、MCP 简写传参与 `config/mxu-Obsyc.json` 落盘格式的对应关系如下：

| 类型 `type` | 清单定义关键字段 | `pipeline_override` 生效方式 | MCP 调用传参示例 | `mxu-Obsyc.json` 存储形态 |
| --- | --- | --- | --- | --- |
| `select` | `cases: [{name, label, description?, caution?, pipeline_override, option?}]`, `default_case: "<name>"` | 命中单个 `case.name` 后注入其 `pipeline_override`；若该 `case` 含嵌套 `option` 数组则激活子选项；选中的 `case` 有 `description` 时显示在下拉框下面，`caution: true` 时用红字，作为风险提示 | `"gold_priority"` | `{"type": "select", "caseName": "gold_priority"}` |
| `switch` | `cases: [{name: "Yes", ...}, {name: "No", ...}]`, `default_case: "Yes" \| "No"` | 清单层面采用 `Yes` / `No` 二元 `cases` 声明各自的 `pipeline_override`；界面渲染为布尔开关 | `true` 或 `false` | `{"type": "switch", "value": true}`（运行时由客户端映射回 `"Yes"` / `"No"` 分支） |
| `checkbox` | `cases: [{name, label, pipeline_override}]`, `default_case: ["..."]` | 按勾选的多个 `case.name` 依次深度合并各自的 `pipeline_override`（常用于拼接 `modules` 布尔字典） | `["vip_card", "letter_box"]` | `{"type": "checkbox", "caseNames": ["vip_card", "letter_box"]}` |
| `input` | `inputs: [{name, label?, default, input_type?, pipeline_type?, verify?, pattern_msg?}]`, `min_filled?`, `min_filled_msg?`, `pipeline_override` | 将 `pipeline_override` 中的 `"{field_name}"` 占位符替换为用户输入文本；若声明 `pipeline_type: "int"` 则转为整数（空值回退 `0`）；`verify` 校验非空值，`min_filled` 要求至少填写指定数量字段 | `{"seconds": "600"}` | `{"type": "input", "values": {"seconds": "600"}}` |

### 全局选项与设置面板分组

跨任务共享的选项通过顶层 `global_option` 声明，在 `config/mxu-Obsyc.json` 中保存在根级 `globalOptionValues` 下。全局选项按 `setting` 分组。

| 设置组 `setting.name` | 中文名称 | 默认展开 | 包含的 `global_option` 键 |
| --- | --- | --- | --- |
| `game_keys` | 游戏键位与对话辅助 | `true` | `GameKey_Skip`, `AssistDialogueChoice`, `AssistDialogueChoiceSkipNpc`, `AssistDialogueChoiceBlacklist` |
| `pickup_assist` | 自动拾取过滤 | `false` | `AssistPickupMode`, `AssistPickupAllowPick`, `AssistPickupAllowHarvest`, `AssistPickupAllowSnowball`, `AssistPickupAllowOpen`, `AssistPickupWhitelist`, `AssistPickupBlacklist` |
| `rhythm_assist` | 自动节奏挑战 | `false` | `AssistRhythmAudio`, `AssistRhythmFreePress` |
| `game_engine` | 画面与识别引擎 | `true` | `GameDisplayProfile`, `DirectMLAcceleration`, `PlayerPositionCalibration` |
| `uid_cover` | UID 遮挡（显示在「悬浮窗」页） | `true` | `TaskUidMask` |
| `task_behavior` | 任务运行策略 | `true` | `FocusLostBehavior`, `TaskKeepAwake`, `MouseMotionSpeed`, `NetworkReconnect` |
| `macos_host` | macOS 宿主 | `false` | `MacOSHost` |

### 选项参考表

#### 1. 全局运行、游戏键位与对话辅助（12 项）

| 选项键名 | 中文标签 | 类型 | 默认值 | 可选 `cases` 或 `inputs` 字段（含校验规则） |
| --- | --- | --- | --- | --- |
| `FocusLostBehavior` | 游戏离开前台时 | `select` | `"Pause"` | `Pause`（暂停等待）、`Return`（自动切回）、`Background`（后台继续） |
| `TaskKeepAwake` | 任务运行期间防止自动睡眠（Windows） | `select` | `"System"` | `Off`（遵循系统电源设置）、`System`（允许息屏）、`Display`（屏幕常亮） |
| `TaskUidMask` | 遮挡 UID（Windows） | `switch` | `"Yes"` | `Yes`（子选项 `TaskUidMaskStyle`）, `No` |
| `TaskUidMaskStyle` | 遮挡样式（Windows） | `select` | `"black"` | `black`（纯色：黑）、`white`（纯色：白）、`custom`（纯色：自定义颜色，子选项 `TaskUidMaskColor`）、`mosaic`（马赛克，带 `description` 和 `caution: true`：选中时在下拉框下面用红字显示非纯色模式的风险提示） |
| `TaskUidMaskColor` | 遮挡颜色（Windows） | `input` | `"#808080"` | 字段 `color`（`input_type: "color"`），`verify`：`#RRGGBB` 或 `#RGB`，`#` 可省 |
| `GameDisplayProfile` | 游戏画面配置 | `select` | `"Windowed16x9"` | `Windowed16x9`（16:9 窗口模式）、`Fullscreen16x10`（16:10 全屏模式） |
| `MouseMotionSpeed` | 鼠标/镜头移动风格 | `select` | `"Instant"` | `Instant`（瞬时，默认，原始速度不做平滑）、`Brisk`（轻快）、`Natural`（自然）、`Relaxed`（舒缓） |
| `GameKey_Skip` | 自动对话推进键 | `select` | `"f"` | `f`, `space`, `mouse_left`（对应 `MouseLeft`） |
| `GameKey_Phone` | 手机键 | `select` | `"esc"` | `esc`, `tab`, `p`, `f1` |
| `GameKey_Map` | 地图键 | `select` | `"m"` | `m`, `tab`, `g` |
| `GameKey_Backpack` | 背包键 | `select` | `"e"` | `e`, `b`, `i`, `tab` |
| `GameKey_Interact` | 交互键 | `select` | `"f"` | `f`, `e` |
| `AssistDialogueChoice` | 自动对话选项策略 | `select` | `"first"` | `first`（选第一项）、`single`（仅单选项推进）、`pause`（遇选项暂停） |
| `AssistDialogueChoiceSkipNpc` | 对话选项默认避开友邻与功能菜单 | `switch` | `"Yes"` | `Yes`, `No` |
| `AssistDialogueChoiceBlacklist` | 对话选项自定义排除关键词（黑名单） | `input` | `""` | 字段 `keywords` |

#### 2. 游戏启停与日常寻路（8 项）

| 选项键名 | 中文标签 | 类型 | 默认值 | 可选 `cases` 或 `inputs` 字段（含校验规则） |
| --- | --- | --- | --- | --- |
| `StartGameProgram` | 官方启动器路径 | `input` | `""` | 字段 `path`（`input_type: "file"`） |
| `StartGameTimeout` | 启动等待上限（秒） | `input` | `"900"` | 字段 `seconds`（`pipeline_type: "int"`，正则 `^(?:[3-9][0-9]\|[1-8][0-9]{2}\|900)$`，即 `30` 至 `900`） |
| `CloseGame_Mode` | 关闭方式 | `select` | `"graceful_then_force"` | `graceful_then_force`（等待 6 秒后强退）、`graceful_only`（仅发送关闭信号等待 8 秒） |
| `Mail_DeleteRead` | 领完后删除已读飞件 | `select` | `"keep"` | `keep`, `delete` |
| `Redeem_UseBuiltin` | 使用内置公测兑换码 | `switch` | `"Yes"` | `Yes`, `No` |
| `Redeem_Codes` | 自定义补充兑换码 | `input` | `""` | 字段 `codes` |
| `Nav_Mode` | 寻路目标 | `select` | `"bazaar"` | `bazaar`（星空街市入口）、`aisashani`（找艾莎莎尼）、`custom`（指定友邻） |
| `Nav_CustomNpc` | 指定友邻名称 | `input` | `"艾莎莎尼"` | 字段 `npc_name` |

#### 3. 自动钓鱼、自动做菜与开发采图（28 项）

| 选项键名 | 中文标签 | 类型 | 默认值 | 可选 `cases` 或 `inputs` 字段 |
| --- | --- | --- | --- | --- |
| `CoastalFishing_MaxCatches` | 计划钓获条数 | `select` | `"unlimited"` | `unlimited`（映射 `0`）、`20`, `50`, `100` |
| `CoastalFishing_CustomStop` | 自定义停止条件 | `switch` | `"No"` | `Yes`（激活 `CoastalFishing_CustomStopLimits`）, `No` |
| `CoastalFishing_CustomStopLimits` | 停止条件数值（至少填一项） | `input` | `""` / `""` | 字段 `target_catches`, `max_duration_minutes`（均要求 `^[1-9][0-9]*$`，`min_filled: 1`） |
| `CoastalFishing_AutoRecover` | 寻岸失败或无鱼获超时自动复位 | `switch` | `"No"` | `Yes`（激活 `CoastalFishing_UseStarCode`，开启后填写 `CoastalFishing_StarCode`，仅 Windows）, `No` |
| `CoastalFishing_TargetQuality` | 鱼影目标策略 | `select` | `"all"` | `all`, `gold_priority`, `gold_only` |
| `CoastalFishing_AutoEat` | 力气为 0 时自动吃食物 | `switch` | `"Yes"` | `Yes`, `No` |
| `CoastalFishing_RecordHarvest` | 统计钓获鱼类名称 | `switch` | `"Yes"` | `Yes`, `No` |
| `BazaarFishing_MaxCatches` | 计划钓获条数 | `select` | `"unlimited"` | `unlimited`（映射 `0`）、`20`, `50`, `100` |
| `BazaarFishing_AvoidCompetition` | 抢鱼回避 | `switch` | `"Yes"` | `Yes`, `No` |
| `BazaarFishing_AutoEat` | 力气为 0 时自动吃食物 | `switch` | `"Yes"` | `Yes`, `No` |
| `BazaarFishing_RecordHarvest` | 统计钓获鱼类名称 | `switch` | `"Yes"` | `Yes`, `No` |
| `AutoCook_MaxQuality` | 食材品质范围 | `select` | `"blue"` | `white`（仅白色）、`blue`（蓝色及以下）、`purple`（紫色及以下）、`gold`（金色及以下） |
| `AutoCook_MaxRounds` | 制作上限 | `select` | `"unlimited"` | `unlimited`（映射 `0`）、`5`, `10`, `20`, `50`，写入 `max_rounds`；`custom`（激活 `AutoCook_CustomRounds`）、`portions`（激活 `AutoCook_SelectedPortions`）；只在 `AutoCook_Scope` 选 `selected` 时出现 |
| `AutoCook_Scope` | 做菜范围 | `select` | `"selected"` | `selected`（当前选中的菜，`plan` 置空，激活 `AutoCook_MaxRounds`）、`plan`（按菜谱清单，激活 `AutoCook_Plan`、`AutoCook_MaxStars`、`AutoCook_Reserve`） |
| `AutoCook_SelectedPortions` | 做菜份数 | `input` | `"5"` | 字段 `portions`（`pipeline_type: "int"`，`^[1-9][0-9]{0,2}$`），写入 `max_portions`：当前选中的菜一共做几份；只在 `AutoCook_MaxRounds` 选 `portions` 时出现 |
| `AutoCook_Plan` | 菜谱清单 | `input` | `"[]"` | 字段 `plan`（`input_type: "cooking_plan"`），保存为 JSON 数组文本。每项包含菜谱 ID `recipe`、份数 `portions`，可带逐格选择 `materials` 和跟随位置 `followPrevious`。份数和库存上限见表后说明。 |
| `AutoCook_MaxStars` | 默认可用星级 | `select` | `"3"` | `1`（仅 1★）、`2`（2★ 及以下）、`3`（不限星级），写入 `max_stars`，只限制清单里指定的食材；`AutoCook_Reserve` 里设了 `stars` 的食材按它自己的 |
| `AutoCook_Reserve` | 单独保留 | `input` | `"{}"` | 字段 `reserve`（`input_type: "cooking_reserve"`），保存为 JSON 对象文本。以食材 ID 或一整类食材（如 `all_fish`，见 `resource/data/ingredient_kinds.json`）为键，`keep` 按星级指定保留数量，单种食材可另设 `stars`。 |
| `AutoCook_StopWhenFull` | 今日熟练度已满时停止 | `switch` | `"No"` | `Yes`, `No` |
| `ValueCook_Least` | 凑整要求 | `select` | `"best"` | `best`（只做 +0.4）、`good`（+0.2 及以上）、`even`（0 及以上），写入 `least` |
| `ValueCook_Portions` | 最多做几份 | `input` | `"0"` | 字段 `portions`（`pipeline_type: "int"`，0–999），写入 `max_portions`，0 表示不限 |
| `ValueCook_Fruit` | 水果放开到 | `select` | `"tree"` | `tree`（李子、芒果）、`islet_tree`（苹果、牛油果、仙人掌果）、`crop`（草莓、菠萝、甜瓜）、`bred`（火龙果、百香果，以及奇异、丰硕、果王）、`limited`（蓝莓），写入 `fruit`。四个「放开到」的可选值就是 `resource/data/ingredient_tiers.json` 里各类的分档，每档包含它前面的 |
| `ValueCook_Vegetable` | 蔬菜放开到 | `select` | `"crop"` | `bamboo`（竹笋）、`crop`（普通作物）、`mushroom`（蘑菇）、`bred`（大蒜，以及奇异、丰硕、果王），写入 `vegetable` |
| `ValueCook_Fish` | 鱼和海鲜放开到 | `select` | `"home"` | `home`（普通湖海鱼）、`beach`（赶海的海鲜）、`islet`（常驻星屿的）、`limited`（沐雪季的），写入 `fish` |
| `ValueCook_Flower` | 花放开到 | `select` | `"shop"` | `shop`（商店有种子的）、`islet`（常驻星屿的）、`bred`（培育出来的）、`limited`（冰凌花），写入 `flower` |
| `ValueCook_MaxQuality` | 食材品质范围 | `select` | `"white"` | `white`, `blue`, `purple`, `gold`，写入 `max_quality` |
| `ValueCook_MaxStars` | 可用星级 | `select` | `"2"` | `1`（仅 1★）、`2`（2★ 及以下）、`3`（不限星级），写入 `max_stars` |
| `ValueCook_Keep` | 每种食材保留几个 | `input` | `"0"` | 字段 `keep`（`pipeline_type: "int"`，0–999）：每种食材的每个星级各留几个 |
| `ValueCook_Preview` | 只看方案，不做菜 | `switch` | `"No"` | `Yes`, `No` |
| `ShopBuy_Items` | 购买食材种类 | `checkbox` | `["meat", "egg", "milk"]` | `meat`（肉）、`egg`（蛋）、`milk`（奶） |
| `ShopBuy_Loops` | 每种食材循环购买次数 | `select` | `"10"` | `5`, `10`, `20`, `30`, `50`, `custom`（激活 `ShopBuy_CustomLoops`） |
| `ShopBuy_CustomLoops` | 自定义循环次数（1~999） | `input` | `"15"` | 字段 `custom_loops`（`pipeline_type: "int"`，正则 `^[1-9][0-9]{0,2}$`） |
| `Inspect_Tag` | 采样标签 | `input` | `"fishing"` | 字段 `tag` |

**自动做菜的清单与保留数量**

- 新增菜品默认做 5 份。`portions` 为 1～999 时指定目标份数。界面填 0 跳过该菜，保存为字符串 `"skip"`。填 `-1`、`inf` 或在 0 时按下箭头显示 ∞，保存为数字 `-1`，做到可用食材用完。旧清单中的数字 `0` 仍按 ∞ 读取。
- `materials` 每格可填一个食材 ID、多个候选 ID 的数组或 `null`（游戏自动放）。食材 ID 也可替换为 `"group:<组>"`。`followPrevious` 保存从 0 开始的跟随格下标。跟随格会沿用前面最近一个可选食材集合相同的槽位。示例 `{"recipe":"时鱼汤","portions":5,"materials":["41002","41002"],"followPrevious":[1]}` 中，第二格跟随第一格。编辑器同步写入 `materials`，智能体按实际选择执行。
- `reserve` 示例为 `{"all_fish":{"keep":{"1":10,"2":-1}},"41002":{"stars":[1,2],"keep":{"1":15}}}`。`keep` 按星级 `"1"`～`"3"` 保留 0～999 个，缺省为 0，`-1` 表示 ∞（全部保留）。一整类的只设 `keep`，与单种食材逐星取保留数量较多的值。`stars` 指定单种食材可用的星级，省略时用 `max_stars`。无星级食材只用 `"0"`，省略 `stars`。旧格式 `{"食材 ID":4}` 仍按所有星级合计保留。
- 目标份数可以超过可用库存。多选食材的库存记录完整时，按品质、可用星级和保留数量计算最多可做的份数，各格共享的库存只算一次。运行时以此为上限，保留清单原值。记录不全时交给选料流程核对。
- 「自动探索」页签单独发送 `target: "unlock"`、`portions: 0` 和任务参数 `explore: true`，表示只探索。自动做菜任务只做学会的菜，旧清单中的 `unlock` 条目为 0 份时跳过并记录，指定正数份数时照常做菜。

#### 4. 常驻辅助、自动拾取过滤与节奏挑战识别（21 项）

| 选项键名 | 中文标签 | 类型 | 默认值 | 可选 `cases` 或 `inputs` 字段 |
| --- | --- | --- | --- | --- |
| `AssistDialogue` | 自动对话 | `switch` | `"Yes"` | `Yes`, `No` |
| `AssistPlanetGift` | 自动赠礼 | `switch` | `"No"` | `Yes`, `No` |
| `AssistPickup` | 自动拾取 | `switch` | `"No"` | `Yes`, `No` |
| `AssistFishing` | 自动提竿 | `switch` | `"No"` | `Yes`, `No` |
| `AssistAutoEat` | 自动吃食物 | `switch` | `"No"` | `Yes`, `No` |
| `AssistAutoJump` | 自动跳跃 | `switch` | `"No"` | `Yes`, `No` |
| `AssistItemLabels` | 物品名浮窗 | `switch` | `"No"` | `Yes`, `No` |
| `AssistFlowerPairs` | 花卉杂交助手 | `switch` | `"No"` | `Yes`, `No` |
| `AssistAutoSprint` | 自动疾跑 | `switch` | `"No"` | `Yes`, `No` |
| `AssistAutoCatch` | 自动赶海 | `switch` | `"No"` | `Yes`, `No` |
| `AssistAutoBug` | 自动捕虫 | `switch` | `"No"` | `Yes`, `No` |
| `AssistHarvestStats` | 常驻收获统计 | `switch` | `"Yes"` | `Yes`, `No` |
| `AssistRhythm` | 自动节奏挑战 | `switch` | `"No"` | `Yes`, `No` |
| `AssistCooking` | 辅助做菜 | `switch` | `"No"` | `Yes`, `No` |
| `AssistCrafting` | 辅助制作 | `switch` | `"No"` | `Yes`, `No` |
| `AssistFertilizerReminder` | 配肥提醒 | `switch` | `"No"` | `Yes`, `No` |
| `AssistFootprints` | 络米足迹自动领取 | `switch` | `"No"` | `Yes`, `No` |
| `AssistEncyclopedia` | 万象收藏自动领取 | `switch` | `"No"` | `Yes`, `No` |
| `AssistPickupAllowPick` | 常规拾取（[F] 拾取） | `switch` | `"Yes"` | `Yes`, `No` |
| `AssistPickupAllowHarvest` | 成熟作物采摘（[F] 采摘） | `switch` | `"No"` | `Yes`, `No` |
| `AssistPickupAllowSnowball` | 雪球拾取（[F] 拾取雪球） | `switch` | `"No"` | `Yes`, `No` |
| `AssistPickupAllowOpen` | 宝箱打开（[F] 打开） | `switch` | `"No"` | `Yes`, `No` |
| `AssistPickupWhitelist` | 自动拾取补充触发词（白名单） | `input` | `""` | 字段 `keywords` |
| `AssistPickupBlacklist` | 自动拾取排除关键词（黑名单） | `input` | `""` | 字段 `keywords` |
| `AssistRhythmAudio` | 音频识别（自动节奏挑战） | `switch` | `"Yes"` | `Yes`, `No` |
| `AssistRhythmFreePress` | 自由按键阶段随机试按（自动节奏挑战） | `switch` | `"No"` | `Yes`, `No` |

#### 5. 开发中日常占位选项（10 项，`tasks/Daily.json`）

| 选项键名 | 中文标签 | 类型 | 默认值 | 可选 `cases` |
| --- | --- | --- | --- | --- |
| `Daily_Modules` | T0 基础打卡（纯 UI） | `checkbox` | `["vip_card", "activity_center", "daily_shop", "little_corner", "letter_box", "lemi_footprints"]` | 同默认值 6 项 |
| `Daily_T1_Modules` | T1 省精力进阶日常 | `checkbox` | `["scarecrow_farm", "star_express", "crop_market", "galactic_bazaar", "footprint_router"]` | 同默认值 5 项 |
| `Daily_T2_Modules` | T2 可选定点扩展 | `checkbox` | `[]` | `rebel_stone`, `npc_social`, `luca_tree` |
| `Daily_BuyStarAnchors` | 每日星锚阶梯限购 | `select` | `"0"` | `0`, `1`, `3` |
| `Daily_CropMarketMinRatio` | 今日菜市出货涨价阈值 | `select` | `"0"` | `0`, `150`, `200` |
| `Daily_StarExpressMaxOrders` | 星订单本星接单上限 | `select` | `"3"` | `1`, `2`, `3` |
| `Daily_ReturnHome` | 执行前确认主界面 | `switch` | `"Yes"` | `Yes`, `No` |
| `Daily_SkipCompletedToday` | 跳过今日已完成项 | `switch` | `"No"` | `Yes`, `No` |
| `Daily_LittleCornerBrowseCount` | 小街角浏览次数 | `select` | `"5"` | `3`, `5`, `8` |
| `Daily_DeleteReadMail` | 飞件箱领取后删除已读 | `switch` | `"No"` | `Yes`, `No` |

## 补充任务与选项

`Nav_Mode`、`NpcChat_Target` 和 `NpcChat_Rounds` 仅在选择 `custom` 时分别显示 `Nav_CustomNpc`、`NpcChat_CustomName` 和 `NpcChat_CustomRounds`。

| 名称 | 标签 | 分片 | 类型 | 入口 | 选项 |
| --- | --- | --- | --- | --- | --- |
| `start_game_macos` | 启动游戏 | `tasks/StartGame.json` | pretask | `Obsyc_StartGame` | `StartGameProgram`, `StartGameTimeout` |
| `npc_chat` | 自动找友邻聊天 | `tasks/Routine.json` | task | `Obsyc_NpcChat` | `NpcChat_Target`, `NpcChat_CustomName`, `NpcChat_Rounds`, `NpcChat_CustomRounds`, `NpcChat_NavMode` |
| `npc_visit` | 友邻任务 | `tasks/Routine.json` | task | `Obsyc_NpcVisit` | `NpcVisit_Travel`, `NpcVisit_AcceptRequests`, `NpcVisit_Unknown`, `NpcVisit_EditMatrix` |
| `star_visit` | 星空码拜访 | `tasks/Routine.json` | task | `Obsyc_StarVisit` | `StarVisit_Code` |
| `fishing_inland_lake` | 鱼塘自动钓鱼 | `tasks/Fishing.json` | task | `Obsyc_InlandLakeFishing` | `InlandLakeFishing_MaxCatches`, `InlandLakeFishing_CustomStop`, `InlandLakeFishing_IntervalNotify`, `SharedFishing_NoCatchNotify`, `InlandLakeFishing_NoCatchStop`, `InlandLakeFishing_TargetQuality`, `InlandLakeFishing_PatrolStrategy`, `InlandLakeFishing_CastStrategy`, `InlandLakeFishing_LineModel`, `InlandLakeFishing_RouteEndMode`, `InlandLakeFishing_EnableSprint`, `InlandLakeFishing_SunHours`, `InlandLakeFishing_AutoEat`, `InlandLakeFishing_RecordHarvest`, `InlandLakeFishing_AutoRadiantScreenshot`, `InlandLakeFishing_AutoClaimFootprints`, `InlandLakeFishing_KnockSound`, `InlandLakeFishing_AutoAcceptVisit` |
| `pier_bypass_test` | 木码头往返绕行测试（不钓鱼） | `tasks/Fishing.json` | task | `Obsyc_PierBypassTest` | `PierBypassTest_Mode`, `PierBypassTest_PostPassDistance` |
| `glen_auto_select_daily_fish` | 格连自动勾选当日钓获鱼 | `tasks/GlenSell.json` | task | `Obsyc_GlenAutoSelectDailyFish` | `GlenSell_QuotaMode`, `GlenSell_ExcludeUndonated`, `GlenSell_ExcludeRadiant`, `GlenSell_ReserveCount` |
| `shop_item_scan` | 格连商店物品识别 | `tasks/ShopItemScan.json` | task | `Obsyc_ShopItemScan` | `ShopItemScan_PublishIdentity` |
| `recipe_explore` | 菜谱探索与配方提示 | `tasks/Cooking.json` | task | `Obsyc_RecipeExplore` | `RecipeExplore_Mode`, `RecipeExplore_MaxQuality`, `RecipeExplore_Reserve`, `RecipeExplore_MaxRuns`, `RecipeExplore_ConfirmRare`, `RecipeExplore_Rescan` |
| `tree_chopping` | 自动砍树 | `tasks/TreeChopping.json` | task | `Obsyc_TreeChopping` | `TreeChopping_Route`, `TreeChopping_IntervalNotify` |
| `tree_chopping_pickup` | 拾取砍树掉落物 | `tasks/TreeChopping.json` | task | `Obsyc_TreeChoppingPickup` | — |
| `island_map_init` | 岛屿地图初始化 / 重建（自动化扫图） | `tasks/Gathering.json` | task | `Obsyc_IslandMapInit` | `MapSource`, `FlatMapDir`, `GameCacheRoot`, `IslandMap_PreserveOverrides`, `IslandMap_ExportDiagnostic` |
| `island_map_update` | 岛屿地图更新（自动化增量扫图） | `tasks/Gathering.json` | task | `Obsyc_IslandMapUpdate` | `IslandMap_ExportDiagnostic` |
| `map_player_locate` | 大地图角色定位测试 | `tasks/Navigation.json` | task | `Obsyc_MapPlayerLocate` | `MapLocate_TargetName`, `MapLocate_CloseOnFinish` |
| `minimap_goto` | 小地图定点寻路测试 | `tasks/Navigation.json` | task | `Obsyc_MinimapGoto` | — |
| `coastal_route_test` | 自动巡海路线与朝海走线测试 | `tasks/Navigation.json` | task | `Obsyc_CoastalRouteTest` | — |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `IslandMap_PreserveOverrides` | 重建时保留排除与框选 | switch | Yes | `Yes`, `No` |
| `IslandMap_ExportDiagnostic` | 导出标注诊断图 | switch | Yes | `Yes`, `No` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `StarVisit_Code` | 目标星空码 | input | — | `star_code` |
| `NpcChat_Target` | 目标友邻 | select | yunguo | `yunguo`, `mianduoli`, `huanxue`, `yizuoqi`, `duojielang`, `manman`, `rebeier`, `heyu`, `safeili`, `hapeinuo`, `tika`, `naleina`, `bayan`, `aisashani`, `mobai`, `gelian`, `moersi`, `custom` |
| `NpcChat_CustomName` | 自定义友邻名称 | input | — | `custom_name` |
| `NpcChat_Rounds` | 聊天轮数 | select | rounds_5 | `rounds_1`, `rounds_3`, `rounds_5`, `rounds_10`, `rounds_20`, `rounds_50`, `rounds_150`, `rounds_250`, `custom`, `rounds_0` |
| `NpcChat_CustomRounds` | 自定义聊天轮数 | input | — | `rounds` |
| `NpcChat_NavMode` | 定位方式 | select | auto | `auto`, `nearby_only` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `SharedFishing_NoCatchNotify` | 连续 5 分钟无渔获时提醒 | switch | No | `Yes`, `No` |
| `CoastalFishing_IntervalNotify` | 间隔通知 | switch | No | `Yes`, `No` |
| `CoastalFishing_IntervalMinutes` | 通知间隔（分钟） | input | — | `minutes` |
| `CoastalFishing_NoCatchStop` | 长时间未有鱼获停止 | input | — | `minutes` |
| `CoastalFishing_UseStarCode` | 使用指定星空码复位 | switch | No | `Yes`, `No` |
| `CoastalFishing_StarCode` | 目标星空码 | input | — | `star_code` |
| `CoastalFishing_AutoRadiantScreenshot` | 焕彩鱼获自动截图 | switch | No | `Yes`, `No` |
| `CoastalFishing_RadiantScreenshotDir` | 截图保存文件夹 | input | — | `directory` |
| `CoastalFishing_RadiantScreenshotMaskUid` | 遮挡截图中的 UID | switch | Yes | `Yes`, `No` |
| `CoastalFishing_AutoClaimFootprints` | 自动领取络米足迹 | switch | No | `Yes`, `No` |
| `CoastalFishing_AutoClaimFootprintsMode` | 络米足迹领取策略 | select | realtime | `realtime`, `scheduled`, `periodic` |
| `CoastalFishing_AutoClaimFootprintsTime` | 每日领取时间（UTC+8） | input | — | `time` |
| `CoastalFishing_AutoClaimFootprintsInterval` | 领取周期（UTC+8） | select | hourly | `hourly`, `half_hourly` |
| `CoastalFishing_MotionLead` | 鱼影运动预判 | switch | No | `Yes`, `No` |
| `CoastalFishing_CastStrategy` | 抛竿策略 | select | flick_cast | `flick_cast`, `center_recheck`, `adaptive_flick`, `independent_reticle` |
| `CoastalFishing_PierBypassMode` | 绕码头方案 | select | contour_2d | `contour_2d`, `3dof` |
| `CoastalFishing_SprintMode` | 巡逻奔跑模式 | select | smart | `smart`, `always` |
| `BazaarFishing_IntervalNotify` | 间隔通知 | switch | No | `Yes`, `No` |
| `BazaarFishing_IntervalMinutes` | 通知间隔（分钟） | input | — | `minutes` |
| `InlandLakeFishing_MaxCatches` | 计划钓获条数 | select | unlimited | `unlimited`, `20`, `50`, `100` |
| `InlandLakeFishing_CustomStop` | 自定义停止条件 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_CustomStopLimits` | 停止条件数值（至少填一项） | input | — | `target_catches`, `max_duration_minutes` |
| `InlandLakeFishing_IntervalNotify` | 间隔通知 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_IntervalMinutes` | 通知间隔（分钟） | input | — | `minutes` |
| `InlandLakeFishing_NoCatchStop` | 长时间未有鱼获停止 | input | — | `minutes` |
| `InlandLakeFishing_TargetQuality` | 鱼影目标策略 | select | all | `all`, `gold_priority`, `gold_only` |
| `InlandLakeFishing_PatrolStrategy` | 寻路策略 | select | white_line | `white_line`, `white_line_legacy`, `water_edge`, `inner_bank` |
| `InlandLakeFishing_MotionLead` | 鱼影运动预判 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_CastStrategy` | 抛竿策略 | select | predictive_flick | `predictive_flick`, `flick_cast`, `center_recheck`, `adaptive_flick`, `independent_reticle` |
| `InlandLakeFishing_LineModel` | 白线寻路模型 | select | v7 | `v7`, `v6`, `v4` |
| `InlandLakeFishing_RouteEndMode` | 白线终点动作 | select | turnaround | `turnaround`, `stop` |
| `InlandLakeFishing_EnableSprint` | 巡逻自动疾跑 | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_SunHours` | 游戏日照设置（日出 / 日落） | input | — | `sunrise`, `sunset` |
| `InlandLakeFishing_AutoEat` | 力气为 0 时自动吃食物 | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_RecordHarvest` | 统计钓获鱼类名称 | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_AutoRadiantScreenshot` | 焕彩鱼获自动截图 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_RadiantScreenshotDir` | 截图保存文件夹 | input | — | `directory` |
| `InlandLakeFishing_RadiantScreenshotMaskUid` | 遮挡截图中的 UID | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_KnockSound` | 碰钩声音检测（超时未碰钩则重抛） | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_KnockSoundWait` | 碰钩声等待时间（秒） | input | — | `seconds` |
| `InlandLakeFishing_AutoAcceptVisit` | 自动通过白名单好友的拜访星球申请 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_VisitWhitelist` | 拜访申请白名单（好友昵称） | input | — | `keywords` |
| `InlandLakeFishing_AutoClaimFootprints` | 自动领取络米足迹 | switch | No | `Yes`, `No` |
| `InlandLakeFishing_AutoClaimFootprintsMode` | 络米足迹领取策略 | select | realtime | `realtime`, `scheduled`, `periodic` |
| `InlandLakeFishing_AutoClaimFootprintsTime` | 每日领取时间（UTC+8） | input | — | `time` |
| `InlandLakeFishing_AutoClaimFootprintsInterval` | 领取周期（UTC+8） | select | hourly | `hourly`, `half_hourly` |
| `CoastalPatrolTest_Profile` | 巡逻与绕行规则 | select | contour_2d | `contour_2d`, `contour_2d_walk`, `current`, `no_sprint`, `v0118`, `v0117` |
| `PierBypassTest_Mode` | 绕码头方案 | select | contour_2d | `contour_2d`, `3dof` |
| `PierBypassTest_PostPassDistance` | 过码头后续行时长 | select | normal | `short`, `normal`, `long` |
| `CoastalFishing_CastAimAutoCalibrate` | 首次使用自动标定抛竿 | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_CastAimAutoCalibrate` | 首次使用自动标定抛竿 | switch | Yes | `Yes`, `No` |
| `CoastalFishing_CastAimAdaptivePredict` | 移动鱼影提前量 | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_CastAimAdaptivePredict` | 移动鱼影提前量 | switch | Yes | `Yes`, `No` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `GlenSell_QuotaMode` | 勾选配额模式 | select | today_quota | `today_quota`, `unlimited`, `all_species` |
| `GlenSell_ExcludeUndonated` | 排除未捐赠生物 | switch | Yes | `Yes`, `No` |
| `GlenSell_ExcludeRadiant` | 排除焕彩个体 | switch | Yes | `Yes`, `No` |
| `GlenSell_ReserveCount` | 各种鱼背包留存数量 | input | — | `reserve_count` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `ShopItemScan_PublishIdentity` | 聚合站发布身份 | input | — | `author_name`, `star_code`, `author_uid` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `RecipeExplore_Mode` | 探索范围 | select | hint | `hint`, `current`, `pending`, `catalog` |
| `RecipeExplore_Reserve` | 每组食材保留量 | input | — | `reserve` |
| `RecipeExplore_MaxRuns` | 每次最多尝试烹饪 | input | — | `max_runs` |
| `RecipeExplore_ConfirmRare` | 允许自动消耗紫色及以上食材 | switch | No | `Yes`, `No` |
| `RecipeExplore_Rescan` | 自由烹饪前重新扫描菜谱 | switch | No | `Yes`, `No` |
| `RecipeExplore_MaxQuality` | 食材品质上限 | select | blue | `white`, `blue`, `purple`, `gold` |
| `AutoCook_MaxBatch` | 每轮自动调至最大数量（5 份） | switch | Yes | `Yes`, `No` |
| `AutoCook_CustomRounds` | 自定义烹饪轮数 | input | — | `rounds` |
| `AutoCook_MiracleFeastScreenshot` | 奇迹盛宴自动截图 | switch | No | `Yes`, `No` |
| `AutoCook_MiracleFeastScreenshotDir` | 截图保存文件夹 | input | — | `directory` |
| `AutoCook_MiracleFeastScreenshotMaskUid` | 遮挡截图中的 UID | switch | Yes | `Yes`, `No` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `TreeChopping_IntervalNotify` | 间隔通知 | switch | No | `Yes`, `No` |
| `TreeChopping_IntervalMinutes` | 通知间隔（分钟） | input | — | `minutes` |
| `TreeChopping_Route` | 路线方案 | select | line | `line`, `low_angle_backward`, `blind`, `orchard_select` |
| `TreeChopping_LowAnglePitchUp` | 低俯角归一化俯仰（0–1） | input | — | `pitch_u` |
| `TreeChopping_ChopHold` | 挥斧长按总时长（秒） | input | — | `seconds` |
| `TreeChopping_LineWalk` | 行走方式 | select | forward | `forward`, `side_left`, `side_right` |
| `TreeChopping_SunHours` | 游戏日照设置（日出 / 日落） | input | — | `sunrise`, `sunset` |
| `TreeChopping_AutoPickup` | 自动拾取 | switch | Yes | `Yes`, `No` |
| `TreeChopping_PickupOnMove` | 随手拾取 | switch | No | `Yes`, `No` |
| `TreeChopping_AutoEat` | 力气为 0 时自动吃食物 | switch | Yes | `Yes`, `No` |
| `TreeChopping_BlindSide` | 首列砍树方向 | select | right | `right`, `left` |
| `TreeChopping_BlindLayout` | 树阵与路线 | input | — | `rows`, `columns`, `spacing`, `across`, `bridge` |
| `TreeChopping_BlindTiming` | 按键时长（毫秒） | input | — | `up_ms`, `down_ms`, `side_ms`, `turn_ms`, `pickup_ms` |
| `TreeChopping_BlindWait` | 砍树与拾取等待（毫秒） | input | — | `turn_wait_ms`, `face_wait_ms`, `pickup_wait_ms` |
| `TreeChopping_BlindChopHold` | 挥斧长按总时长（秒） | input | — | `seconds` |
| `TreeChopping_OrchardCode` | 选树与扫描 | input | — | `code` |
| `TreeChopping_OrchardHeading` | 镜头朝向 | select | north | `north`, `south` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `MapLocate_TargetName` | 目标角色名称（可选） | input | — | `target_name` |
| `MapLocate_CloseOnFinish` | 定位后关闭大地图 | switch | No | `Yes`, `No` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `AutoRecovery_UseStarCode` | 使用指定星空码复位 | switch | No | `Yes`, `No` |
| `AutoRecovery_StarCode` | 目标星空码 | input | — | `star_code` |
| `AutoRecovery_CustomMovement` | 回家后自定义移动 | switch | Yes | `Yes`, `No` |
| `AutoRecovery_Movements` | 移动步骤 | input | — | `steps` |

| 键 | 标签 | 类型 | 默认分支 | 分支或输入字段 |
| --- | --- | --- | --- | --- |
| `CustomMovement_Movements` | 移动步骤 | input | — | `steps` |
