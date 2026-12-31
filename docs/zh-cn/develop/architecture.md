# 系统架构

Obsyc 运行期由四个层次协同工作：前端界面负责配置管理、实时日志与离线规划工作台；Tauri Rust 宿主管理原生控制器生命周期、HDR GPU 色调映射、鼠标钩子与局域网 Web 服务；ObsycFramework 负责窗口截图分发、OCR 与流水线调度；Python Agent 子进程承载具体的游戏视觉识别、3D 寻路与输入控制。

## 四层协作拓扑

```text
+-------------------------------------------------------------------------+
|                    React 19 + Zustand 前端 (client/src/)                |
|   任务队列 / 常驻辅助 / 钓鱼统计 / 离线规划工作台     / 8 套强调色主题   |
+------------------------+------------------------------+-----------------+
                         | Tauri IPC (桌面端)           | HTTP + /ws (浏览器远程端)
                         v                              v
+-------------------------------------------------------------------------+
|                 Tauri 2 Rust 宿主 mxu (client/src-tauri/)               |
|  +---------------------------+  +------------------+  +---------------+ |
|  | obsyc-app / obsyc       |  | hdr/              |  | obsyc-web  | |
|  | 实例生命周期 / 在线增量更新|  | WGC FP16 + D3D11 |  | Axum :12701   | |
|  | Sentry 匿名遥测 / 统计读写 |  | CustomController |  | events.rs     | |
|  +-------------+-------------+  +--------+---------+  +---------------+ |
|                |                         |                              |
|                +------------+------------+    +-----------------------+ |
|                             |                 | mouse_guard.rs        | |
|                             v                 | WH_MOUSE_LL 共享内存  | |
+-----------------------------+-----------------+-----------+-----------+
                              | FFI (obsyc-framework 1.22.0)  ^
                              v                             | 命名共享内存 (MPMG)
+-----------------------------------------------------------+-------------+
|                        ObsycFramework 5.14.2 核心                         |
|   Win32Controller (FramePool / Seize) | PP-OCRv6 small | AgentClient    |
+---------------------------------------+-------------------+-------------+
                                        | Agent IPC (socket_id)
                                        v
+-------------------------------------------------------------------------+
|                Python 3.12.10 Agent (obsyc.agent)                    |
|  registration.py -> task_control.py (前后台协同) + mouse_guard.py       |
|  action/* (自定义动作   ) | recognition/ui_template.py                  |
|  navigation/* (寻路定位)  | ort_ctypes.py -> obsycfw/onnxruntime_obs.dll  |
+-------------------------------------------------------------------------+
```

独立配置工具 `python -m obsyc.mcp`（`src/obsyc/mcp/`）通过标准输入输出与 AI 客户端通信。默认只读；写入配置须传入 `--allow-write` 并关闭桌面客户端。

## 前端层（`client/src/`）

前端基于 React 19、TypeScript 5.8、Vite 7、Tailwind CSS 4 与 Zustand 5 构建，支持桌面与浏览器双通道通信：

- **桌面与远程同源**：两边共用同一份前端组件与状态机，也按同一批地址问宿主。在外部浏览器打开局域网地址时，走 Rust Axum 的 REST 接口与 `/ws` WebSocket 实时流；在 Tauri 窗口（Windows 使用 WebView2，Linux 使用 WebKitGTK）内运行时，由 `api` 命令在同一个进程里问同一个地址，不经过网络，变化由 Tauri 事件送达。窗口、文件和程序这些只有桌面端能做的，另有 IPC 命令。
- **纯前端离线规划工作台**包括农作物与堆肥（`cropPlantingData.ts`，17 种作物、153 种果实条目、5 档保底表、12 级路线）、花朵杂交（`flowerHybrid.ts`，常驻 7、星海 6、赛季限定 1 个花系）和料理食谱（`recipes.ts`，165 道料理、4 类厨具、8 类 Buff）。它们全部在前端本地解算，无需连接游戏即可独立使用。
  - 花系和配方在 `flowerHybrid.ts`，一块花田怎么判定在 `flowerGarden.ts`，开几朵的分布在 `flowerYield.ts`，怎么种最好由 `flowerLayout/` 去找。花田每色试算数量或自动配比总数上限为 999 株。`flowerLayout/` 里，`flowerEmpiricalEval.ts` 按实测的 M3、M1 模型评分，`flowerPairSolver.ts` 排两种亲本，`flowerMultiSolver.ts` 排几种颜色，`flowerSolver.ts` 提供快速排阵和完整基础搜索。`flowerSearch.ts` 在 Web Worker 中共用一次请求的截止时间，复核候选后才回传阶段结果。断点同时绑定输入和已复核的布局。工作台在提交结果前再次检查任务和下限，后台不可用时仅同步快速求解。
  - 固定花田由 `flowerExact.ts` 执行可续算的分支定界（结合有效发起上限与邻接配对上界剪枝）；只有放宽条件后仍能排除全部达标布局时才报告不可行。超时或分支过多时回到常规搜索。`flowerRepair.ts` 帮助混种寻找第一个达标阵，最终仍由 `flowerCandidates.ts` 按原约束复核。
- **其余工作台**：生物、邻居与星海分别由 `CreatureWorkbenchModal.tsx`、`NeighborWorkbenchModal.tsx` 和 `StarseaWorkbenchModal.tsx` 实现。哪个页面都在 `client/src/features/`，每个页面一个文件夹。
- **前端的分层**：文件分几层，只能从上往下用，也不能经过别的模块绕到上层；整个程序用的 `services/`、`stores/` 和 `utils/` 在它们旁边，也只有一个方向。由 `client/tests/layers.test.ts` 检查，例外都列在那里。一个新文件放哪一层，见[一个新文件放哪](layered-framework.md#一个新文件放哪)。
  - `features/`：每个页面一个文件夹，页面之间不互相引用。
  - `components/options/`：任务选项的编辑器和专用控件，自动流里和设置里用的是同一个。
  - `components/items/`：各页共用的物品展示，例如图标、收集标记、小卡和「想要」按钮。
  - `flows/`：要用到几个模块、又会改玩家记录的事，一件一个文件，例如扫描背包、扫描喜好、同步万象收藏、自动制作、料理的扫描，和去聚合站查的购物提醒、菜价提醒，由它们更新 `records/`。
  - `runs/`：任务怎么开始、停下、收尾，它的报告怎么读，刷新后怎么接着看，结束后页面显示谁的，哪个任务都一样。它不认识任何一份玩家记录。
  - `tasks/`：自动流里的一个任务是什么样的，哪个任务都一样：它有哪些选项，填的合不合格，旧版存下的怎么换，怎么变成一次运行的参数。队列里有哪些任务、玩家选了什么，在 `stores/`。
  - `records/`：玩家自己的东西怎么存、怎么读、怎么改，和照着它们算的，例如今天给谁送什么。料理记录、背包、图鉴的收集标记、友邻记录和愿望单由宿主按游戏账号保存，自定义食材组也由宿主保存，但不分账号。它们都经 `utils/hostClient.ts` 读写。工作台的做菜方案、制作队列、购物清单和它的提醒、目标菜价提醒，聚合站页面自己记的，花朵的手头数量、排阵设置和花田实测，种植等级和果王保底，都只存在本机的 `localStorage`，不分账号。
  - `catalog/`：食材、菜谱、家具、服饰、生物和友邻喜好这些资料，以及怎么查，对每个玩家都一样。结果只由参数和界面语言决定。除了提供界面语言的 `i18n/`，它和它加载的模块都不用浏览器存储、React、store 和后端接口。
  - `services/`：要问主机端、要上网、要动游戏窗口才做得了，或者一直在后台做着的，例如连接、更新、通知和查聚合站。它看得到 `stores/`，不用组件；`records/` 和 `catalog/` 不用它。
  - `stores/`：程序的设置和它现在的状态，怎么存、怎么读。有哪些设置、文件里没有时算什么，是 `stores/settings.ts` 里的两张清单。它在 `services/` 下面，不用服务，要问主机端时直接问。
  - `utils/`、`types/`、`notifications/`：给它什么就算什么，不看程序现在怎样，所以谁都能用。
- **移动端布局**：`hooks/useIsMobile.ts` 监听视口变化，在宽度小于 768 px 时切换为窄屏布局。导航栏在任何宽度都常驻：低于 1080 px 时自动收起为 56 px 图标栏（图标 + 分组细线），达到 1080 px 及以上时重新展开，展开态始终在当前布局内推开主内容而不使用浮层；手动切换可覆盖当前状态，直到再次跨过断点。收起与展开由 `mp-nav-shell` 上的 `data-nav-collapsed` 驱动一段共享过渡（`obsyc.css` 中的 `.mp-nav-rail` / `.mp-nav-fade` / `.mp-nav-fade-collapsed`）：导轨宽度按同一曲线插值，展开态文字先淡出、图标栏标记后淡入，反之亦然；关闭「界面轻动效」或系统开启减少动态效果时立即切换。收起/展开按钮本身是导轨底部的一条常规行，与设置行共用 `mp-nav-row` 的行高与内边距，因此它直接长在导航栏表面上：不需要独立的底色变量、边框、阴影或显隐动画，也不会在插值期间离开指针或留下残影。窄屏弹层复用 `components/ui/` 下的 `MobileSheet.tsx`。
- **主题系统**：`client/src/themes/` 内置 8 套强调色预设（默认 `quece`，以及 `petit`、`starlight`、`sakura`、`terracotta`、`violet`、`twilight`、`crimson`），统一适配亮色与暗色高对比度色板。macOS 的窗口毛玻璃由 `NSVisualEffectView` 绘制，材质跟随 `NSApplication.appearance` 而不是 DOM 上的 `dark` class，因此 `utils/nativeAppearance.ts` 在应用主题变化时通过 `setTheme` 把外观同步给原生窗口；「跟随系统」主题把外观交还系统（传 `null`），否则强制进去的外观会让 WebView 的 `prefers-color-scheme` 反过来污染系统外观的解析。Windows 的 Mica 与 Linux 的 GTK 合成器各自跟随主题，不走这条同步。

## Rust 宿主与 HDR 色调映射管线（`client/src-tauri/`）

桌面壳 `mxu` 和无头服务 `obsyc-daemon` 共享应用逻辑与原生资源管理。下面的箭头表示代码依赖，省略了日志等辅助依赖。

```mermaid
flowchart TD
    GUI["mxu · Tauri"] --> IPC["commands · IPC 注册与桌面窗口"]
    GUI --> Web["obsyc-web · 配对、HTTP、WebSocket"]
    Daemon["obsyc-daemon"] --> Web
    IPC --> App["obsyc-app · 计划、调度与结算"]
    Web --> App
    Daemon --> App
    App --> Config["obsyc-config · 项目声明与配置版本"]
    App --> Run["obsyc-obsyc · 运行准入与任务组"]
    App --> Delivery["delivery · 渠道解析与通知"]
    Run --> Agent["agent · 客户端与子进程"]
    Run --> Events["events · 领域事件与载荷"]
    Run --> Native["crates/system · HDR、凭据、平台与存储"]
    Config --> Native
```

### 一轮任务由谁负责

- **编译**　`obsyc-config` 加载项目声明。任务编译和 Web 控制器选择共享 `Project` 中的控制器与资源列表。配置版本、密钥校验与备份脱敏由配置库管理。
- **准入**　`obsyc-obsyc/src/commands/run.rs` 中的 `Reservation` 负责互斥。手动启动的提交与准备阶段清理在同一把实例锁下争用唯一的发送端。提交成功后，准备阶段的清理请求失效。
- **执行**　`TaskGroup::submit` 消耗预约。任务组持有预约和原生任务，直到最后一次结果收集。原生动作通过绑定到本实例的回调请求停止，事件模块只负责传递消息。
- **回收**　`obsyc-obsyc/src/agent.rs` 管理客户端与子进程的释放顺序。截图订阅归实例所有，最后一个订阅者离开会停止截图任务。
- **结算**　`obsyc-app` 根据任务结果记录历史。[通知系统](notification-architecture.md)按事件筛选接收方，在投递前复核授权，独立记录各渠道的回执。投递失败不会改变任务结果。遥测的日志编码与分块由 `obsyc-telemetry/src/telemetry/logs.rs` 负责。

### 哪些模块可以修改状态

下图的箭头表示调用方向。每行右侧的模块负责维护一组必须同时成立的约束。

```mermaid
flowchart LR
    Window["fishing/window.rs<br/>执行原生操作"] -->|测量、拖动、提交计划| Model["fishing/model.rs<br/>窗口身份、可见性与修订号"]
    Config["AppConfigState<br/>检查版本、备份和落盘"] -->|替换、桌面保存、重置| Key["ProjectKey<br/>校验密钥、处理锁定项、重新加密"]
    State["state.rs<br/>异步查询与状态汇总"] -->|搜索或读取快照| Devices["discovery.rs<br/>各来源最近一次成功的搜索结果"]
    Devices --> Toolkit["toolkit<br/>平台要求和原生调用"]
    State -->|只读诊断| Windows["toolkit/windows<br/>窗口筛选与未命中原因"]
    Toolkit --> Windows
    Connect["obsyc_core.rs<br/>连接控制器"] --> Toolkit
```

- **悬浮窗**　新窗口先隐藏，由协调线程按最新配置安排首次定位与显示。窗口实例 ID 区分新旧窗口，生命周期代次使过期的操作失效。原生调用和广播期间释放状态锁。执行层消费原计划来确认结果，无法自行选取要确认的尺寸和位置修订号。
- **配置写入**　重置请求只携带预期版本。版本匹配后，`ProjectKey` 从当前配置检查锁定项，使用同一份检查结果清理并重新加密。`AppConfigState` 收到待写配置、锁定状态和备份要求后才写盘。
- **设备发现**　设备枚举在缓存锁外执行。每次成功搜索只替换对应来源的列表，四个列表可能来自不同时刻。窗口诊断不接收缓存。汇总状态时先释放实例锁，再获取设备快照。

### 桌面与系统服务

- `client/src-tauri/src/commands/overlay/` 统一处理悬浮窗尺寸与鼠标交互。调试窗允许按 Alt 操作日志区域，钓鱼窗始终限制在抬头栏。
- `crates/system/` 按系统能力收纳四个独立的 crate。Rust 可见性由各自的 crate 和模块边界决定。它们当前均不依赖工作区内的其他 crate。
- `obsyc-core/src/commands/process.rs` 根据启动策略处理等待、停止和子进程回收。`crates/system/platform/src/mouse_guard.rs` 维护 Windows 鼠标钩子及租约期限。
- `obsyc-update` 的整包和差分安装共享 `installer.rs` 的安装位置核验。聚合数据缓存、账号统计和路线文件分别由 `obsyc-aggregator`、`obsyc-account`、`obsyc-routes` 管理。

- `crates/obsyc-core/src/single_instance.rs`：目录级单实例锁。作用域为规范化后的数据目录与当前用户标识联合计算的 SHA-256 哈希；Windows 以命名管道（`FILE_FLAG_FIRST_PIPE_INSTANCE` + 当前用户 SID DACL + Medium 完整性标签）同时承担互斥与唤醒通道，普通权限双击可直接唤醒并置顶管理员实例且不重复触发 UAC；Unix 用 `flock` + 每用户运行目录下的 Unix socket + `poll` 自管道退出。启动探测位于 UAC 自提权与 WebView2 检测之前，应用内重启通过 `--replace-pid` / `OBSYC_REPLACE_PID` 等待旧进程退出后交接。
- `webview2/`（`detection.rs`、`dialog.rs`、`install.rs`、`webview2/mod.rs`）：启动前探测系统 WebView2 Runtime，缺失时弹窗引导下载。
- **受限环境兼容细节**：`Cargo.toml` 中 `tauri-plugin-http` 显式关闭默认 `cookies` 特性，避免插件初始化时在 `%LOCALAPPDATA%\org.obsyc.desktop\.cookies` 触发权限异常（`os error 5`）导致客户端启动崩溃。

### HDR WGC FP16 + GPU 色调映射管线（`crates/system/hdr/src/`）

Windows 开启系统 HDR 后，传统 8-bit 截图路径会出现高光裁切、UI 发白或偏色，导致模板匹配和鱼影/火焰颜色识别失效。`client/src-tauri/crates/system/hdr/src/` 实现了 GPU 色调映射控制器。

| 文件 | 核心职责与实现机制 |
| --- | --- |
| `crates/system/hdr/src/lib.rs` | 定义跨平台 `HdrCaptureMode`（`auto` 默认 / `force` / `off`）、无锁原子配置 `HdrRuntimeConfig`（亮度补偿 `50%` 至 `150%`，步进 `5%`，默认 `100%`；运行期拖动滑块或在 `auto` 与 `force` 间切换均免重连即时生效），以及 `SDRWhiteLevel` 到 nit 的换算函数（参考白默认 `203.0` nit，高光压缩拐点 `TONEMAP_KNEE = 0.6`）。 |
| `display.rs` | 调用 `DisplayConfig` API 探测目标游戏窗口所在显示器的 HDR 激活状态与系统 SDR 参考白亮度，排除 Windows 11 自动色彩管理（ACM）下的假阳性。 |
| `wgc_capture.rs` | 建立 `R16G16B16A16Float`（scRGB FP16）格式的 Windows Graphics Capture 帧池，计算客户区精确裁剪矩形 `ClientCrop`（容忍 2 像素 DPI/DWM 取整误差），并在 GPU 上调度 D3D11 Compute Shader 完成曝光缩放、Max-RGB 肩部压缩与 sRGB 转换后回读 `BGR8`。 |
| `shader.rs` | 通过 `libloading` 在运行时动态加载系统自带的 `d3dcompiler_47.dll`，将内嵌的 `hdr_tonemap.hlsl` 编译为 `cs_5_0` DXBC 字节码并存入 `OnceLock` 进程级缓存。构建主机无需安装 `fxc.exe`，`Cargo.lock` 零新增依赖；精简版系统若缺失该 DLL 也不会崩溃，仅返回错误并透明回退 8-bit 截图。 |
| `controller_proxy.rs` | 负责 HDR 截图与 SDR 回退，使用 `ObsycImageBufferSetRawData(..., CV_8UC3=16)` 直写裸像素内存，绕过高层回调封装的强制 PNG 编码与解码往返。内层 `Win32Controller` 强制 `set_screenshot_use_raw_size(true)` 保持 1:1 客户区坐标，仅在外层设置 `display_short_side: 720` 避免二次缩放。内置 `Transient`（连续 5 次重建帧池）、`WindowUnavailable`、`DeviceLost`（冷却 5 秒）与 `Fatal`（30 秒 -> 60 秒 -> 暂停直至模式或显示器句柄变更）四级退避状态机。 |
| `ffi.rs` | 持有代理控制器和回调上下文，调用 `ObsycCustomControllerCreate` 注册 `ObsycCustomControllerCallbacks` 的 `extern "C"` 跳板函数，所有跨 FFI 回调入口均包裹 `catch_unwind`，杜绝 panic 跨越 C ABI 造成未定义行为。 |
| `managed.rs` | 定义按字段声明顺序析构的 `ControllerBound<H, ManagedController>` RAII 守卫，导出 `BoundTasker` 与 `BoundAgentClient`。Rust 保证字段 `handle`（C++ `Tasker` 或 `AgentClient`）严格先于 `_controller` 析构，随后 `HdrControllerHandle::drop` 按 `ClearSinks -> 释放回调 -> ObsycControllerDestroy -> 释放上下文` 顺序清理，避免悬空指针（UAF）。 |

## Axum 局域网 Web 服务（`crates/obsyc-web/src/` / `crates/obsyc-obsyc/src/events.rs`）

Rust 宿主在独立的 Tokio 异步任务中启动基于 Axum 0.7 的 HTTP 与 WebSocket 服务，不阻塞桌面主窗口启动：

- **绑定地址与端口**　默认监听 `127.0.0.1:12701`。桌面端可在端口占用时顺延，确认开启 `allowLanHttp` 后重启才会监听 `0.0.0.0`。独立宿主使用指定端口，只有传入 `--allow-lan` 时才对外监听。两者均使用明文 HTTP。
- **核心路由**　下列路径省略了共同前缀 `/api`。实例、任务和截图由 `obsyc/mod.rs` 组装，和其他业务路由共用会话验证。
  - 配置与业务数据：`GET /interface`、`GET|PUT|POST /config`、`GET /account-state`、`GET /fishing-stats`、`POST /fishing-stats/clear`、`GET /background-image` 以及日志与心跳查询接口。
  - ObsycFramework 控制：`GET /obsyc/state`、`GET /obsyc/initialized`、`GET /obsyc/devices`、`GET /obsyc/windows`、`PUT|DELETE /obsyc/instances/:id`，以及实例级子路由 `/obsyc/instances/:id/connect`、`/resource/load`、`/tasks/run`、`/tasks/start`、`/tasks/stop` 和截图预览接口。
  - 实时广播：`GET /ws` 升级为 WebSocket 连接，由 `socket.rs` 订阅 `obsyc-obsyc/src/events.rs` 推送任务状态变更、焦点步骤消息与运行日志；其余静态路径回退托管前端构建产物。

## Python Agent 核心基础设施（`obsyc.agent`）

Python Agent 运行在独立子进程 `./python/python.exe -u -m obsyc.agent <socket_id>` 中，与 `obsyc.paths` / `obsyc.mcp` 同属 `obsyc` 包：

### 1. 注册装饰器与本地启动会话（`registration.py`）

`main.py` 通过导入 `action/`、`recognition/` 和各功能包 `wiring/` 下的模块注册动作与识别器。

- `@agent_action(name, stop_on_failure=False)` 与 `@agent_recognition(name)` 包装所有扩展类，统一接入性能剖析（`performance.py`）、节点日志作用域（`message_log.py`）、前后台会话（`task_control.py`）、失败截图与堆栈留证（`diagnostics.py`）以及非静默动作的耗时统计。
- `local_registration(resource)` 上下文管理器供独立预任务进程（`src/obsyc/agent/start_game.py`）在本地 Obsyc 会话中复用同一批受保护的动作类，每次游戏重启时绑定全新实例并用 `Event` 等待 Python 回调彻底结束后再释放 `Tasker`。

### 2. 协同前后台暂停与帧校验（`task_control.py`）

`ForegroundSession` 解决用户切出游戏窗口时的误操作与超时误判问题：

- 读取 `Obsyc_FocusLost` 载体节点的 `mode` 参数（`pause` / `return` / `background`）。在默认的 `pause` 模式下，一旦检测到游戏离开前台，会话在安全检查点挂起等待，并将挂起时长计入 `paused_seconds`，使任务的有效超时（active-time deadline）自动顺延；恢复前台后递增 `generation` 并强制重新截帧，丢弃暂停前的陈旧图像。会话还通过锁保护暂停起止，并以 `active_seconds()` 无阻塞返回「单调时间减去已结算暂停与当前暂停」的有效时间快照，供定点、海岸巡逻与街市绕桥的钓鱼统计结算 `duration_secs`（常驻辅助仍沿用普通单调时钟），可安全用于嵌套回调与跨线程共享。
- 首帧到达时调用 `validate_frame()` 配合 `game_view.py` 校验图像比例是否匹配当前 `GameDisplayProfile`（16:9 或 16:10），不兼容时立即释放所有按键、通知用户并调用 `post_stop()`，避免在错误坐标系下胡乱点击。
- 在单个根任务作用域内缓存 `context.tasker.controller` 代理对象，防止重复查询底层属性导致输入适配器已持有的原生控制器句柄失效。

### 3. 低级鼠标守护与位移补偿（`mouse_guard.py`）

为降低模拟点击对用户日常使用电脑的干扰，`mouse_guard.py` 通过 Windows 命名文件映射（魔数 `0x4D504D47` `"MPMG"`）与客户端 `WH_MOUSE_LL` 钩子进程通信：

- **主动礼让**：提交点击前检查物理按键状态与光标静止采样，若用户正按住鼠标键或快速扫动光标，Agent 会短暂退让等待空闲窗口，绝不强抢系统前台焦点。
- **借用锁定与位移回放**：瞬时借用光标点击游戏坐标期间，向共享内存发送 `ARM` 租约（默认 `450ms`），钩子拦截物理鼠标移动以防点击偏移，同时在共享内存中累加用户手部的真实物理位移 `(accum_dx, accum_dy)`；点击完成后立即恢复光标至 `借用前位置 + 累加位移`（钳制在虚拟桌面范围内）并 `DISARM`。

### 4. 零额外依赖的 ONNX 推理封装（`ort_ctypes.py` v2）

为避免在运行包中重复打包体积庞大的 `onnxruntime` Python wheel，`ort_ctypes.py` 直接用标准库 `ctypes` 调用 ObsycFramework SDK 已随附的 `onnxruntime_obs.dll`（兼容 ORT C API v17 / v14 / v10）：

- `find_onnxruntime_dll()` 按优先级依次探测：显式路径 -> 环境变量 `OBSYCFW_BINARY_PATH` -> 仓库或工作目录下的 `obsycfw/onnxruntime_obs.dll` -> `sys.executable` 上级 `obsycfw/` -> `importlib.util.find_spec("obsyc")` 定位到的 `bin/onnxruntime_obs.dll`。
- 所有通过 C API 分配的 `OrtSessionOptions`、`OrtSession`、`OrtValue`、`OrtTensorTypeAndShapeInfo` 与 `OrtStatus` 在正常与异常分支均确定性释放。
- 上层调用方（如 `coastal_ai.py`）在推理互斥锁内额外执行 `net is None` 防护；当非 Windows 环境或 DLL 缺失时，自动回退至 OpenCV `cv2.dnn`。

### 5. 3D 寻路与海岸巡逻伺服（`navigation/`）

`navigation/` 目录收纳 3D 寻路、地图定位与相机伺服组件，常用核心模块包括：

- `navigation/models.py`：定义导航目标、姿态结果及 `NavigationError`、`GameWindowClosed` 等结构化异常。
- `navigation/controller.py`：封装角色前后左右移动、疾跑与相机水平/俯仰视角控制原语。
- `beacon_nav.py`：识别屏幕上的游戏追踪信标与距离读数，实时修正转向以接近目标 NPC 或街市入口。
- `map_return.py`：处理海岸巡逻在内陆启动或中途跑偏的场景。自动按地图键打开 `M` 地图执行多环 2D 模板定位，解算 360 度环海方位角引导角色返回海岸线并清除临时追踪信标；若识别到角色位于主城内部或淡水区域，则在原地给出明确提示并停止，避免无效乱跑。
- `smooth_turn.py`：不依赖 `cv2` 与 `numpy` 的纯 Python S-curve 加减速相机伺服模块，用于在海岸礁石尽头执行平滑 180 度转镜掉头，消除瞬时大步长鼠标位移引起的视角卡顿或过冲。
- `water_edge.py`：鱼塘水岸寻路规划器。按水域分割掩码向陆侧偏移 50px 生成贴岸行走带，以四分之一分辨率测地 BFS Pure Pursuit 输出与 `LineContour2DPlan` 兼容的贴岸路线；支持锁定顺时针或逆时针巡岸方向，岸线缺口由任务层回退白线规划。

### 6. 钓鱼视觉与焕彩个体解析（`fishing_vision.py` / `fish_rarity.py` / `stamina/vision.py`）

- `fishing_vision.py` 结合 `fish_det.onnx` 与色彩形态特征完成鱼影品质筛选、咬钩判定和拉鱼张力环跟踪；起竿结算阶段通过 `recognize_catch_info` 解析普通结算卡、首次上钩弹窗以及「焕彩个体」描述性对话气泡中的真实鱼名。
- `fish_rarity.py` 将 `ACTIVE_FISH_NAMES` 和 `EXTRA_FISH_NAMES` 合并为已知鱼名集合 `ALL_KNOWN_FISH_NAMES`，并维护蓝/紫/金稀有度映射，供 `fishing_stats.py` 落盘统计并在客户端报表中支持焕彩标记与筛选。
- `stamina/vision.py` 负责识别食物 HUD/快捷栏状态；`stamina/engine.py` 的 `_SafeEatSession` 与 `stamina/recovery.py` 的 `RecoveryGuard` 在力气为 0 触发自动进食前做界面无遮挡确认，防止残留弹窗吞掉快捷进食 `Z` 键。

### 林区地图与路线规划

- `navigation/orchard_view.py` 在 1280×720 归一化截图上用 `GameViewport` 区分边缘控件和居中的地图。名牌靠近边缘、过短或过长时，复用 `navigation/map_player_locator.py` 确认同一名牌的橙色箭头。离屏白箭头只提示拖图方向。开关地图、找回视野等需要输入的操作由任务层协调现有 `navigation/map_return.py`。
- `orchard/map.py` 的 `Atlas` 在拼接前遮挡 UID 和名牌。配准也避开固定界面和遮罩边界。首帧定位失败时只用边缘选点缩小搜索范围，各视野必须给出一致的实测位置。选树码包含两张参考图的摘要、树冠点与禁行点，摘要只检查版本。未扫描区域、水面和禁行区不可通行。
- 手动选树和禁行标注面向同层、不规则林区，共享实现收纳在 `orchard/` 子包。规则树阵沿用已有盲砍和白线方案，对应的视觉识别与路线辅助模块收纳在 `tree_chopping/` 子包。离线页只展示地图、选点与调用方提供的图例，任务入口和回执含义留给调用方。地图可能漏显植物，候选数不能衡量全林覆盖率。
- `orchard/navigation.py` 的 `Route.approach` 按实际落点分段规划。目标子集只决定去哪里，完整树位与原始树距始终参与避障和站位选择。折返不生成朝向动作，也不消耗待砍队列。规划器不读取窗口、不发送输入，无法从平面图确认高度或树龄。
- 实景定位由 `navigation/orchard_view.py` 的 `OrchardLocator.position` 完成。它持有底图、拼图和边缘提示，离线的 `orchard/map.py` `Selection` 只管理选树码和地图数据。`orchard/__init__.py` 负责参考坐标、配准和位移估计。
- `action/tree_chopping_controls.py` 统一处理按键释放、步行与补给。选树任务在 `continuous_foreground()` 作用域内执行，底层输入失焦即停止。账本由任务传入已核实的账号和游戏日时钟，预留、木材凭证和补捡状态分别核对。

### DirectML 与拟人鼠标

- **DirectML**：视觉推理默认使用 CPU，启动环境变量 `OBSYC_ORT_DML` 优先于开关。Windows 下开启后，可在「游戏画面与引擎」选择推理设备，下次启动任务生效。自动选择优先尝试 `OBSYC_DML_DEVICE`，再按 DXGI 顺序探测，最后尝试 Windows 确认为无独立渲染能力的间接显示设备。列表会标注这类设备，并在可用时显示驱动名称。手动选择按设备标识重新匹配，不使用环境变量中的编号；设备无法唯一匹配或初始化失败时直接回退 CPU，不尝试其他 GPU。设备更换或标识变化后请刷新并重新选择。推理日志按模型记录实际后端、显卡编号、名称和回退原因。此设置不改变游戏、界面或 HDR 采集使用的显卡。
- **拟人鼠标**：`options/Runtime.json` 的 `MouseMotionSpeed` 通过 `Obsyc_MouseMotion` 控制 `navigation/controller.py` 的分步移动。默认 `instant` 不拆分位移；`brisk`、`natural`、`relaxed` 调整步数和间隔。逐帧纠偏的闭环可调用 `relative_camera(..., humanize=False)`，避免叠加延迟。

### 类型化状态机、网络恢复与持久化

- `stamina/engine.py` 的 `_SafeEatSession` 封装单次安全进食的状态。处理网络中断时，按 `network_recovery.py` 的返回类型区分正常、已恢复、停止、交还控制和失败，不能只判断真假。重连受次数和等待时间限制，遇到登录或验证码时不能继续自动重试。
- `file_io.py` 统一提供原子 JSON 读写（`read_json` / `write_json`，临时文件 `fsync` 后原子替换）与跨进程排他文件锁 `process_file_lock`（Windows 用 `msvcrt.locking`，POSIX 用 `fcntl.flock`），供共享状态文件复用。按账号保存的文件（`account_state.py`、`shared/account_files.py`、`stats_ledger.py`）经过 `read_stored`、`save_stored` 和 `locked_store`，报错不带本机路径和 UID。
- `daily_quota.py` 的 `DailyQuotaStore` 按日期和应用版本维护 `QuotaState`。它通过 `file_io.write_json` 避免 JSON 残缺，但并发锁仅在进程内有效。

### 兑换码

`RedeemCodesPanel.tsx` 与 `redeemCodesStore.ts` 负责展示和状态管理。Rust 的 `crates/obsyc-account/src/redeem_codes.rs` 与 Agent 的 `redeem_codes.py` 处理在线目录、缓存和按 UID 隔离的兑换记录。修改 `action/claim_tasks.py` 时须保持两端账号键一致（`CN:<uid>` 或 `default`）。

## Web 凭证管理

配对只授权当前设备。局域网 HTTP 可查看脱敏状态、使用已配置服务和修改普通设置。请勿在局域网页面输入新密钥。更新凭证的替换或删除、代理修改、通知测试、绑定、连接资料变更和撤销其他设备须在桌面或宿主本机回环页面操作。浏览器在发出请求前检查连接，宿主还要验证底层对端、请求来源和有效会话。

无头部署可在宿主本机访问 `http://127.0.0.1:12701/`，也可以使用受保护的本地端口转发，保持两端端口一致并单独配对。按实际监听端口替换 12701。不要把本机管理入口转发为公共服务。仅有 HTTPS 或转发头不会提升权限。

配对码一次有效。浏览器的 Cookie 有效期为一年，随使用续期。宿主设备登记没有固定到期日。丢失设备时在宿主撤销。撤销会拒绝新请求并中止仍在等待请求体的敏感请求，已开始的系统库写入或远端操作无法撤回。

## 遥测与隐私边界

Obsyc 的诊断与遥测设计遵循最小化与默认脱敏原则，代码层面的硬边界分布在 `interface.json`、`client/src/stores/telemetrySwitch.ts`、`client/src/services/telemetryService.ts`、`client/src-tauri/crates/obsyc-telemetry/src/telemetry.rs` 与 `coastal_samples.py` 中：

1. **开发构建强制熔断**：前端 `isTelemetryBlockedByBuild()` 在 `import.meta.env.DEV` 或非正式发行构建下直接禁用遥测通道，本地开发调试不会向线上端点发送杂音数据。
2. **剔除系统身份信息**：Rust 端初始化 Sentry 时固定设置 `send_default_pii(false)`，仅使用由本机硬件标识单向哈希生成的匿名 `MACHINE_ID`，不采集操作系统登录名、计算机名、IP 或账号信息。
3. **三项独立用户开关**：用户在设置中可随时分别开关 `helpImproveSoftware`（错误与崩溃诊断，含失败日志与遮罩 UID 的失败现场截图包）、`helpImproveUsageTelemetry`（匿名功能与性能统计，每日最多 40 条结构化 JSON，不含 UID 与路径）和 `helpImproveCoastalSamples`（视觉场景采样，覆盖钓鱼与白线路线任务，每日最多 8 张，优先异常与暗光场景）。
4. **自由文本折叠脱敏**：前端 `summarizeInputValue` 在上报任务配置摘要时，会将所有自由文本输入字段（如官方启动器本地路径、自定义兑换码、过滤关键词、Webhook 地址）统一脱敏为 `'filled'` 或 `'empty'` 两个枚举状态，原始字符串绝不出本机。
5. **游戏截图遮黑 UID**：无论是开发者采图（`InspectUIAction`）、失败现场诊断附件，还是 `coastal_samples.py` 的钓鱼与白线路线视觉采样，都会在编码 JPEG/PNG 前先调用 `diagnostics.diagnostic_image(frame, full_frame=True)`，把玩家 UID 会出现的两处涂黑：画面右下角，以及游戏内手机标题里名字下面的一行。仅凭截图无法判断手机是否打开，因此两处每张都涂。游戏四周也可能有黑边，夜里和画面分不清，因此不看像素，只按截图的宽高列出游戏可能占的位置（整张，以及夹在黑边中间的 16:10、16:9 和 21:9），每个位置都涂这两处。宿主上传和导出的截图、客户端的反馈截图都按 `resource/data/diagnostic_images.json` 里的数，用同一套算法。任务失败时，宿主上传 `on_error/` 里的 PNG 和 JPEG 前会再涂一次，无法解码或尺寸不像整张游戏画面的不上传，张数记在事件的 `attachment.warnings`。

## 聚合站发布的授权边界

以下为 [#1437](https://github.com/Ycituss/Obsyc/issues/1437) 的迁移约定。统一查询、数量上限、有效窗口和手动与自动记录的互通由 [#719](https://github.com/Ycituss/Obsyc/issues/719) 定义。存储迁移落地前，旧浏览器存储和 Agent 的状态文件仍可能包含明文。

| 发起方 | 凭证保管和管理范围 |
| --- | --- |
| 桌面 | 宿主按数据目录保管本地手动发布记录 |
| 配对浏览器 | 桌面或无头宿主按数据目录与配对设备隔离，重新配对不继承旧设备权限 |
| 自动任务 | 运行任务的宿主仅为该数据目录的 Agent 提供自动发布能力。独立 Agent 没有可用的受保护存储时停止发布 |

管理记录以来源、区服、频道、有效窗口和条目 ID 区分。商品窗口按 UTC+8 每日 06:00 切换。同一批多条记录可以共用一个管理令牌，删除某条时要保留其他条目的授权。关闭或删除后的旧列表、旧窗口和缓存不能恢复权限。公开昵称、UID、星空码、草稿和客户端标识均不能证明所有权。跨来源查询结果只提供当前调用方可执行的操作。

发布前若宿主不可用、凭据库锁定或已有状态不可读，应保留原件并停止提交。迁移时先写入并回读核对，再清除对应旧值。远端已受理但本地保存失败时，停止后续批次并提示核对记录。只允许重试本地保存，不能自动重发。

### 发布凭证迁移

首次进入聚合站时，桌面或已配对的浏览器将旧客户端标识、各频道管理记录交给宿主。浏览器只在安全上下文中发送旧值。局域网 HTTP 页面遇到旧值会保留原件并停止迁移。旧站点存储按浏览器来源隔离，改用新地址不自动搬迁旧值，请勿先清除原站点数据。点赞索引改用不透明引用。身份资料中的星空码、UID 和昵称仍留在当前浏览器或桌面，可以在身份管理中删除。未发送草稿可在发布对话框清空。

自动任务从宿主启动，首次发布前迁移旧文件 `config/aggregator/publish_state.json`。独立 Agent 无法直接发布。宿主在 `config/aggregator` 写入按目录和来源隔离的加密文件。系统库中的密钥名以 `config-v2:Obsyc-publication-` 开头，密钥与目录及设备绑定。迁移失败时保留旧值，排除锁定或磁盘问题后重新进入页面或启动任务。远端已受理时请先核对发布记录。
