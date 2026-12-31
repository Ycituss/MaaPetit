# 开发者导览

Obsyc 面向《星布谷地》（Petit Planet）桌面端（Windows x64 与实验性 Linux x86_64），由 Tauri 2 桌面宿主（基于 MXU 定制）、ObsycFramework 视觉调度核心和 Python 3.12 Agent 组成。本目录面向参与功能开发、缺陷修复、客户端构建与文档维护的贡献者。

## 仓库目录结构

```text
Obsyc/
|-- interface.json            # ObsycFramework ProjectInterface v2 主清单与项目版本号
|-- tasks/                    # 模块化任务、预任务与内置预设定义（*.json）
|-- options/                  # 全局游戏键位、对话策略与窗口失焦/画面配置（*.json）
|-- resource/
|   |-- i18n/                 # 任务与选项的多语言字典（zh_cn.json / en_us.json / 社区维护的 vi_vn.json）
|   |-- image/                # UI 模板匹配素材
|   |-- model/                # PP-OCRv6 small 模型及鱼影检测、海岸分割 ONNX 模型
|   `-- pipeline/             # ObsycFramework 流水线节点定义（*.json）
|-- src/obsyc/             # Python 3.12 包：paths.py、mcp/ 与 agent/
|   `-- agent/                # 智能体
|       |-- cooking/ backpack/ album/ crafting/ neighbors/    # 游戏里的一处一个包
|       |-- action/           # 要走路、一直按着键的任务，常驻辅助
|       |-- shared/           # 物品、账号，不止一处会出现的画面
|       `-- layers/           # 怎么看画面、怎么点、怎么翻清单
|-- client/
|   |-- src/                  # React 19 + TypeScript + Zustand 前端，桌面与 Web 共用
|   `-- src-tauri/            # Rust 主机端
|       |-- src/              # 桌面程序 mxu：窗口、托盘、悬浮窗
|       `-- crates/
|           |-- obsyc-account/       # 玩家的记录、统计、兑换码
|           |-- obsyc-aggregator/    # 聚合站
|           |-- obsyc-app/           # 排任务、定时、结算
|           |-- obsyc-assets/        # 给浏览器看的图片
|           |-- obsyc-config/        # 配置文件、备份、密钥
|           |-- obsyc-core/          # 启动和退出、导出日志、清理
|           |-- obsyc-daemon/        # 没有窗口的服务 obsycd
|           |-- obsyc-game-time/     # 各区服的时间
|           |-- obsyc-island/        # 灵动岛
|           |-- obsyc-obsyc/           # 连接游戏窗口、跑任务、事件
|           |-- obsyc-notification/  # 通知
|           |-- obsyc-routes/        # 玩家画的路线
|           |-- obsyc-telemetry/     # 上报和诊断
|           |-- obsyc-update/        # 更新和安装
|           |-- obsyc-web/           # 页面和浏览器的接口、配对
|           `-- system/                 # HDR 截图、鼠标守护、凭据库、读写文件
|-- ai/                       # 用户首次配置引导技能（skills/obsyc-setup/）与弃用 mcp_server.py 垫片
|-- build/                    # 运行时依赖锁、OCR 模型哈希锁与在线更新镜像配置
|-- scripts/                  # PowerShell 构建入口、源码校验、增量补丁与发布同步脚本
|-- tests/                    # Python pytest 单元测试套件
|-- docs/                     # 双语文档树（zh-cn/、en-us/）、共享截图（images/）与 nav.json
`-- licenses/                 # 上游开源组件许可证原文
```

## 固定工具链与核心版本

为保证本地开发构建与 GitHub Actions 发行包字节级行为一致，仓库通过版本文件与锁文件固定了以下工具链：

| 组件 | 锁定版本 | 锁定位置 | 说明 |
| --- | --- | --- | --- |
| 目标平台 | Windows 10 / 11 x64 · Linux x86_64（实验性支持） | `build/runtime.lock.json`、`scripts/package_linux.py` | Win32 控制器、WGC 截图与 `WH_MOUSE_LL` 钩子依赖 Windows API |
| Node.js | `24.13.0` | `.node-version` | `scripts/build.ps1` 构建前端前强制核对主次补丁版本 |
| pnpm | `10.28.0` | `client/package.json` (`packageManager`) | CI 使用 `pnpm/action-setup`，本地使用 `pnpm` 并执行 `--frozen-lockfile` |
| Rust 工具链 | `1.99.0` (MSVC) | `rust-toolchain.toml` | Tauri 桌面端构建启用 `Cargo.lock` 与 `--locked` |
| 构建机 Python / uv | `3.12.10` (`>= 3.11`) | `.python-version` / `uv` | `uv` 自动准备 `3.12.10` 并按 `uv.lock` 同步环境 |
| 内嵌运行包 Python | `3.12.10` | `.python-version` 与 `build/runtime.lock.json` | 发行包自带独立 `python-3.12.10-embed-amd64.zip`，通过 `uv` 写入锁定 wheels |
| Python 运行时 Wheels | 锁定的运行时依赖 | `pyproject.toml` 与 `uv.lock` | 跨平台锁文件，`[dependency-groups]` 与运行包严格隔离 |
| ObsycFramework SDK | `5.14.2` | `build/runtime.lock.json` | Python `obsycfw` wheel 与原生 DLL 均为 `5.14.2`；Rust 绑定 `obsyc-framework 1.22.0` |
| 前端框架 | React `19.1.0` + Vite `7.0.4` | `client/package.json` | 配合 Tailwind CSS `4.1.18` 与 Zustand `5.0.10` |

## 阅读路径指引

按你要处理的具体工作选择对应文档：

- **理清进程边界、HDR 截图管线、Web 远程服务与隐私脱敏规则**：先读 [系统架构](architecture.md)。
- **在本地搭环境、编译前端或热更新根目录 `Obsyc.exe`**：阅读 [本地构建与打包](build.md)。
- **新增自动化任务、编写 Python 自定义动作、调用寻路或 ONNX 模型**：阅读 [Agent 扩展开发](custom-agent.md)，并配合查阅 [Interface 与任务配置](../protocol/interface-schema.md) 及 [Pipeline 与模型约定](../protocol/pipeline-schema.md)。
- **让任务听游戏声音（录制、识别或对齐音频）**：阅读 [游戏音频采集](game-audio.md)。
- **增加提醒或接入渠道**时，先读[通知系统架构](notification-architecture.md)。核对命令、分段回执和投递历史时，参阅[外部通知投递 IPC v2](notification-delivery-ipc.md)。
- **改客户端的页面，或者智能体里分层的任务**：先查 [代码放在哪里](layered-framework.md)。一个新文件放哪，要改的事归谁，有没有现成的，都在那里，搜关键词读一行就行。
- **改动料理相关代码（自动做菜、菜谱探索、料理食谱工作台）**：先读 [料理功能统一框架](cooking-framework.md)，了解共用的结构、实现情况和后续计划。
- **改动扫描背包或家具自动制作**：先读 [图鉴任务](handbook-tasks.md)，了解各层放什么、怎样才算认准。
- **了解节奏挑战的音频识别、谱面检测、拍子时钟、视觉对齐谱面与调试 UI**：阅读 [节奏挑战音频识别](rhythm-audio.md)。
- 开发种植规划器时，先核对[种植规划数据与待核实规则](crop-planning-data.md)，区分图鉴记录、可用植株和概率假设。
- **运行本地单元测试、排查 CI 失败、了解发版与增量补丁机制**：阅读 [测试、CI 与发布](testing-and-ci.md)。
- **准备提交 Pull Request、核对三端版本号与更新日志格式**：阅读 [参与贡献与 PR 指南](contributing.md)，并在构思新功能前先确认未触及 [功能永久不予实现声明](non-goals.md)。
- **修改使用手册、开发文档或 `docs/nav.json` 导航树**：阅读 [文档编写规范](documentation-guidelines.md)。
