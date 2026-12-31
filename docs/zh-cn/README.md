# 文档中心

**简体中文** · [English](../en-us/README.md) · [仓库首页](../../README.md) · [更新日志](../../CHANGELOG.md)

这里是 Obsyc 的中文文档总入口。日常使用与排障可直接从「使用文档」按需翻阅；需要查阅任务定义或参与代码贡献时，再看「协议规范」与「开发文档」。

![Obsyc 主界面](../images/overview-light.png)

## 使用文档

面向《星布谷地》玩家，涵盖安装配置、HDR 画面兼容、各项自动化任务、常驻辅助、三大离线工作台与故障排查。

- [手册导览与主界面](manual/README.md)：主界面分区布局、预设页签与快捷看板说明。
- [快速开始与安装](manual/quick-start.md)：系统要求、运行包解压、Visual C++ 运行库准备与首次启动步骤。
- [连接、画面与 HDR](manual/connection.md)：窗口自动绑定、16:9 与 16:10 画面配置、Windows HDR 色调映射、切出游戏时的运行行为与管理员权限。
- [功能与任务队列](manual/features/README.md)：内置预设、单条或队列执行、游戏自动启停、定时任务与 Webhook 推送。
  - [日常领奖与自动寻路](manual/features/daily.md)：飞件箱、活动中心、络米足迹、万象收藏、星空街市每日交游、兑换码与 3D 自动寻路。
  - [自动钓鱼](manual/features/fishing.md)：海岸巡逻、鱼塘沿线与星空街市绕桥三种模式，含金边筛选、焕彩鱼获统计与自动进食保护。
  - [自动做菜](manual/features/cooking.md)：灶台连续烹饪、自选食材品质范围与高品质确认弹窗处理。
  - [自动砍树](manual/features/tree-chopping.md)：沿白线路线自动砍树，路线铺法与参数选项。
  - [常驻辅助（11 项）](manual/features/resident-assist.md)：手动探索期间的 11 项后台辅助、全局热键、对话菜单避让与自动拾取过滤。
  - [内置规划工作台](manual/features/workbenches.md)：农作物与堆肥 N-P-K、13 花系杂交排阵、165 道料理食谱与手头食材反查。
- [消息通知与排障](manual/notifications.md) 介绍如何配置渠道、设置提醒和核对回执。

- [设置、主题与更新](manual/settings.md)：语言与 8 套配色主题、游戏键位、局域网 Web 服务、在线增量更新与匿名诊断采样。
- [AI 助手与 MCP 接入](manual/ai-assistant.md)：连接你自己的 Codex 或 Claude Code，通过本地 stdio MCP 读取手册或修改配置。
- [常见问题与排障](manual/faq.md)：运行库报错、截图黑屏、按键无响应、HDR 偏色、钓鱼漏抛与日志导出反馈。
- [Obsyc 用户协议](manual/user-agreement.md)：官方客户端使用条件、开源许可边界、自动更新与社区规则。
- [Obsyc 风险声明与免责协议](manual/risk-disclaimer.md)：游戏账号处罚风险、不可逆误操作、紧急停止快捷键、第三方工具警示与责任边界。
- [Obsyc 隐私与遥测信息采集政策](manual/privacy-policy.md)：本机处理信息、三项可选遥测范围与上限、联网接收方清单与撤回删除途径。

## 协议规范

面向进阶用户、配置编写者与 AI 工具接入者，说明仓库内的结构化配置与本地通信契约。

- [协议规范总览](protocol/README.md)：三类协议文档的适用范围与源码对应位置。
- [Interface 与任务配置](protocol/interface-schema.md)：`interface.json`、`tasks/*.json` 与 `options/*.json` 的字段结构及键值表。
- [Pipeline 与模型约定](protocol/pipeline-schema.md)：`resource/pipeline/` 节点写法、自定义识别/动作注册名与 ONNX 模型清单。
- [MCP 工具协议](protocol/mcp-protocol.md)：`src/obsyc/mcp/` 的 JSON-RPC 2.0 传输、12 个工具参数与写入备份规则。

## 开发文档

面向参与代码开发、模型调优、构建打包与文档维护的贡献者。

- [开发者导览](develop/README.md)：仓库目录职责、锁定工具链版本与阅读路线。
- [系统架构](develop/architecture.md)：Tauri/React/Rust 客户端、HDR CustomController、Python Agent、Web 服务与遥测隐私边界。
- [节奏挑战音频识别](develop/rhythm-audio.md)：接入游戏音频采集、A/W/D 音效流式检测、谱面与拍子时钟、视觉对齐谱面、NumPy 信号处理与录屏调试 UI。
- [本地构建与打包](develop/build.md)：Windows x64 开发环境搭建、`scripts/build.ps1` 各动作与本地热同步。
- [Agent 扩展开发](develop/custom-agent.md)：新增自定义 Action / Recognition、协同任务控制、寻路伺服与 `ort_ctypes` 推理。
- [游戏音频采集](develop/game-audio.md)：共享的 `GameAudioCapture`，进程与系统回环、20 ms 音频块与时间戳语义。
- [通知系统架构](develop/notification-architecture.md) 介绍事件触发、接收方授权和扩展接入。[外部通知投递 IPC v2](develop/notification-delivery-ipc.md) 列出命令、渠道回执和历史查询方法。
- [测试、CI 与发布](develop/testing-and-ci.md)：`pytest` 单测套件、`release.py check`、GitHub Actions 与增量补丁发布流程。
- [参与贡献与 PR 指南](develop/contributing.md)：分支协作、提交规范、改动边界、实机验证与 AGPL-3.0-only 许可要求。
- [功能永久不予实现声明](develop/non-goals.md)：七项永久不予实现的功能红线、决策效力与长期维护立场。
- [文档编写规范](develop/documentation-guidelines.md)：中英双语镜像、`nav.json` 维护、截图路径与去 AI 味写作要求。
