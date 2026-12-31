# Obsyc 文档目录 / Documentation Index

在线文档站 / Official Website: [https://www.ycitus.cn](https://www.ycitus.cn)

## 语言入口 / Languages

- **简体中文**：[中文文档中心](zh-cn/README.md)
  - [使用文档](zh-cn/manual/README.md) · [快速开始与安装](zh-cn/manual/quick-start.md) · [连接、画面与 HDR](zh-cn/manual/connection.md) · [消息通知与排障](zh-cn/manual/notifications.md) · [常见问题与排障](zh-cn/manual/faq.md)
  - [协议规范](zh-cn/protocol/README.md) · [开发文档](zh-cn/develop/README.md)
- **English**: [English Documentation](en-us/README.md)
  - [User Manual](en-us/manual/README.md) · [Quick Start & Install](en-us/manual/quick-start.md) · [Connection, Display & HDR](en-us/manual/connection.md) · [Notifications and Troubleshooting](en-us/manual/notifications.md) · [FAQ & Troubleshooting](en-us/manual/faq.md)
  - [Protocols](en-us/protocol/README.md) · [Development](en-us/develop/README.md)

## 目录结构 / Directory Tree

中英文文档在 `zh-cn/` 与 `en-us/` 下保持一比一镜像，由 [`nav.json`](nav.json) 统一声明导航顺序与旧版手册锚点映射。

```text
docs/
├── README.md                              # 双语文档总入口与目录树
├── nav.json                               # 文档站与 MCP 共用的单一导航数据源
├── images/                                # 中英文档共用的界面、工作台截图与节奏音频图
├── manual.md                              # 旧版中文单页手册兼容索引
├── manual.en.md                           # 旧版英文单页手册兼容索引
├── zh-cn/                                 # 简体中文文档
│   ├── README.md                          # 中文文档中心总览
│   ├── manual/                            # 使用文档
│   │   ├── README.md                      # 手册导览与主界面
│   │   ├── quick-start.md                 # 快速开始与安装
│   │   ├── connection.md                  # 连接、画面与 HDR
│   │   ├── features/                      # 功能与任务队列
│   │   │   ├── README.md                  # 预设、队列操作、游戏启停与定时推送
│   │   │   ├── daily.md                   # 日常领奖与自动寻路
│   │   │   ├── fishing.md                 # 自动钓鱼（海岸巡逻 / 星空街市 / 鱼塘）
│   │   │   ├── cooking.md                 # 自动做菜
│   │   │   ├── tree-chopping.md           # 自动砍树（白线路线）
│   │   │   ├── resident-assist.md         # 常驻辅助（11 项）
│   │   │   ├── workbenches.md             # 内置规划工作台（各工作台入口、本地进度）
│   │   │   ├── crops.md                   # 农作物与堆肥规划工作台
│   │   │   ├── flowers.md                 # 花朵杂交工作台
│   │   │   ├── recipes.md                 # 料理食谱工作台
│   │   │   ├── neighbors.md               # 友邻手册
│   │   │   ├── creatures.md               # 生物手册
│   │   │   ├── furniture-and-outfits.md   # 家具和服饰
│   │   │   └── starsea.md                 # 星海探索
│   │   ├── notifications.md               # 消息通知与排障
│   │   ├── settings.md                    # 设置、主题与更新
│   │   ├── ai-assistant.md                # AI 助手与 MCP 接入
│   │   ├── faq.md                         # 常见问题与排障
│   │   ├── user-agreement.md              # Obsyc 用户协议
│   │   ├── risk-disclaimer.md             # Obsyc 风险声明与免责协议
│   │   └── privacy-policy.md              # Obsyc 隐私与遥测信息采集政策
│   ├── protocol/                          # 协议规范
│   │   ├── README.md                      # 协议规范总览
│   │   ├── interface-schema.md            # Interface 与任务配置
│   │   ├── pipeline-schema.md             # Pipeline 与模型约定
│   │   └── mcp-protocol.md                # MCP 工具协议
│   └── develop/                           # 开发文档
│       ├── README.md                      # 开发者导览
│       ├── architecture.md                # 系统架构
│       ├── rhythm-audio.md                # 节奏挑战音频识别
│       ├── build.md                       # 本地构建与打包
│       ├── custom-agent.md                # Agent 扩展开发
│       ├── layered-framework.md           # 代码放在哪里：客户端和智能体的分层
│       ├── cooking-framework.md           # 料理功能统一框架
│       ├── handbook-tasks.md              # 图鉴任务（扫描背包、家具自动制作）
│       ├── game-audio.md                  # 游戏音频采集
│       ├── notification-architecture.md   # 通知系统架构
│       ├── notification-delivery-ipc.md   # 外部通知投递 IPC v2
│       ├── testing-and-ci.md              # 测试、CI 与发布
│       ├── contributing.md                # 参与贡献与 PR 指南
│       ├── non-goals.md                   # 功能永久不予实现声明
│       └── documentation-guidelines.md    # 文档编写规范
└── en-us/                                 # English documentation (1:1 mirror of zh-cn/)
    ├── README.md
    ├── manual/
    ├── protocol/
    └── develop/
```

返回仓库主页：[简体中文](../README.md) · [English](../README.en.md)
