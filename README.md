<div align="center">

<img src="resource/icon.png" alt="Obsyc" width="220" height="220" />

# Obsyc

**简体中文** · [English](README.en.md)

一款《星布谷地》（Petit Planet）游戏小助手

[![版本](https://img.shields.io/github/v/release/architect9331/Obsyc?include_prereleases&label=release&color=2f7d57)](https://github.com/Ycituss/Obsyc/releases)
[![Stars](https://img.shields.io/github/stars/architect9331/Obsyc?color=d6a24a)](https://github.com/Ycituss/Obsyc/stargazers)
[![下载量](https://img.shields.io/github/downloads/architect9331/Obsyc/total?color=4a9f76)](https://github.com/Ycituss/Obsyc/releases)
[![平台](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-237483)](https://github.com/Ycituss/Obsyc/releases)
[![QQ用户群](https://img.shields.io/badge/QQ用户群-1131051992%20%7C%201139251633%20%7C%201129074063%20%7C%201140330401%20%7C%20633120135-4c8bf5)](#交流与反馈)
[![许可](https://img.shields.io/badge/license-AGPL--3.0--only-54665e)](LICENSE)

基于图像识别与 ObsycFramework 构建，覆盖《星布谷地》日常领奖、3D 自动寻路、多场景自动钓鱼、常驻探索辅助，以及农作物、花朵杂交、料理食谱、友邻、生物与星海六合一离线手册与规划工作台。

Powered by [ObsycFramework](https://github.com/Ycituss/ObsycFramework) & [MXU](https://github.com/MistEO/MXU)

[官网](https://www.ycitus.cn) · [下载最新版](https://github.com/Ycituss/Obsyc/releases) · [文档中心](docs/zh-cn/README.md) · [使用手册](docs/zh-cn/manual/README.md) · [更新日志](CHANGELOG.md) · [开发文档](docs/zh-cn/develop/README.md)

</div>

> [!CAUTION]
>
> 近期如出现非官方账号二次分发、捆绑销售本软件或冒充官方进行“防封”宣传的情况，请务必保持警惕。通过非官方途径获取的安装包或整合包可能**含有病毒或恶意代码**，且通常并非最新版本。请务必从 [GitHub Releases](https://github.com/Ycituss/Obsyc/releases) 或[官方网站](https://www.ycitus.cn)等官方渠道下载。

## ⚠️ 免责声明与风险提示

> [!NOTE]
>
> 本软件为第三方开源辅助工具，仅通过识别游戏画面、文字及声音并模拟常规键鼠交互动作来简化《星布谷地》的重复性操作，不读取或修改游戏进程内存、不向游戏进程注入代码，也不修改任何游戏文件或数据。
>
> 本项目遵循相关法律法规，开源、免费且仅供个人学习与技术交流使用，请勿用于任何商业或营利性目的。

1. **用途声明**：本项目（Obsyc）仅用于个人学习交流图像识别与自动化测试技术，属于非营利性的开源学习工具，请勿将本项目用于商业盈利或任何非法用途。
2. **版权归属**：本项目所涉及的游戏画面、文本、图标及相关素材的著作权均归游戏开发商与运营商所有。本项目为第三方开源项目，与《星布谷地》官方运营团队没有任何关联。
3. **完全免费**：本项目在 GitHub 完全免费开源（[Mirror酱](https://mirrorchyan.com/zh/projects?rid=Obsyc&source=obsyc_readme) 仅为可选的高速下载与更新分发渠道）。若您未被告知以上内容并付费购买了本项目、整合包或其衍生修改版本，请您立即向商家申请退款。
4. **风险自担**：请合理使用辅助工具，并遵守《星布谷地》相关用户协议与法律法规。由于使用本项目可能导致的任何风险（包括但不限于账号异常、功能限制、收益追缴、游戏封禁、误操作损耗物品或设备问题等），均需由使用者自行评估并承担，本项目开发者及贡献者不承担任何形式的责任。

> [!CAUTION]
>
> 上述“不读内存、不改文件”的技术边界**不构成**游戏运营方对使用本工具的许可。游戏运营方仍可能依据其用户协议与反外挂规则，对使用第三方自动化工具的账号采取限制功能、扣除收益或封禁等措施；同时，自动操作亦存在因画面变化或配置不当导致误耗物品等不可逆风险。
>
> 游戏官方条款参考：国服 [《用户协议》](https://planet.mihoyo.com/terms/user) / [《隐私政策》](https://planet.mihoyo.com/terms/privacy) ｜ 国际服 [《用户协议》](https://planet.hoyoverse.com/en-us/terms/user) / [《隐私政策》](https://planet.hoyoverse.com/en-us/terms/privacy)
>
> 请在使用前充分了解并自愿承担可能带来的所有风险，详细条款请参阅 [Obsyc 风险声明与免责协议](docs/zh-cn/manual/risk-disclaimer.md) 及 [Obsyc 用户协议](docs/zh-cn/manual/user-agreement.md)。

## 下载与安装

前往 [GitHub Releases](https://github.com/Ycituss/Obsyc/releases) 选择对应系统的安装包或便携包：

| 系统 | 下载 | 说明 |
| --- | --- | --- |
| Windows | [![Setup x64](https://img.shields.io/badge/Setup-x64-1f6feb)](https://github.com/Ycituss/Obsyc/releases)<br>[![Portable x64](https://img.shields.io/badge/Portable-x64-56b4d3)](https://github.com/Ycituss/Obsyc/releases) | 推荐安装包（支持后台静默更新）；便携包完整解压到普通目录后运行 `Obsyc.exe` |
| macOS | [![Apple Silicon DMG](https://img.shields.io/badge/Apple_Silicon-DMG-555555?logo=apple&logoColor=white)](https://github.com/Ycituss/Obsyc/releases) | 仅 Apple Silicon（macOS 14+），DMG 拖入应用程序目录（[macOS 指南](docs/zh-cn/manual/macos.md)） |
| Linux | [![Tar.gz x64](https://img.shields.io/badge/Tar.gz-x64-e95420?logo=linux&logoColor=white)](https://github.com/Ycituss/Obsyc/releases) | 便携包，解压后运行 `./Obsyc.sh` |

> Releases 附件中 `*.patch.zip`、`*-update.json` 仅供软件内自动更新使用，请勿手动下载。

只需浏览器控制时，可在解压目录运行 `obsycd.exe`。首次连接、局域网证书与定时任务见[无头服务](docs/zh-cn/manual/settings.md#无头服务)。

[已有 Mirror酱 CDK？前往 Mirror酱高速下载 →](https://mirrorchyan.com/zh/projects?rid=Obsyc&source=obsyc_readme)

首次配置请看[快速开始与安装](docs/zh-cn/manual/quick-start.md)，按游戏比例选择 16:9 窗口或 16:10 全屏配置，并核对按键与任务预设。开启了系统 HDR 的设备无需手动关闭 HDR，客户端默认通过 Windows WGC FP16 采集与 GPU 色调映射自动还原色彩（详见[连接、画面与 HDR](docs/zh-cn/manual/connection.md)）。软件内置 Mirror酱 与 GitHub（含自定义镜像站）在线增量更新。

## 功能一览

- 📅 **日常与福利**：按模块执行飞件箱、活动中心签到与领奖、络米足迹、万象收藏、星空街市每日交游与兑换码兑换；支持游戏自动启停，纯界面领奖任务可在后台借用鼠标完成。
- 🗺️ **3D 自动寻路**：开启地图信标自动奔跑、跳过低矮障碍并绕上栈桥台阶，可找艾莎莎尼传送至星空街市，或前往任意指定友邻身边。
- 🎣 **多场景自动钓鱼**：
  - **海岸巡逻**：离线 AI 识别全天候海域、木码头与普通/金边鱼影（兼容浅滩、黄昏、暗夜与 HDR），开阔岸线自动奔跑巡逻并贴边绕过木码头，支持按全部 / 金边优先 / 仅金边筛选鱼影、自动追踪瞄准抛竿收线、遇礁石尽头平滑转镜掉头，偏入内陆时自动开大地图定位返海。
  - **星空街市绕桥**：围绕街市拱桥四个桥角按 H 形路线往返巡航，内置运河专属识鱼、抢鱼回避与浮漂防游走实时收竿。
  - **鱼塘自动钓鱼**：沿鱼塘或内陆湖岸边铺设的白线巡逻，发现鱼影后自动靠岸抛竿，支持闭环和折返路线。
- 🧭 **常驻辅助与自动做菜**：支持全局快捷键（默认 `F9`）或鼠标侧键随手启停，内置自动对话（默认避开友邻功能菜单）、自动拾取（常规拾取、成熟作物采摘与雪球三项独立开关，支持自定义黑白名单）、自动提竿、自动吃食物、自动跳跃、自动疾跑、自动赶海、自动捕虫、星空街市自动节奏挑战、辅助做菜、络米足迹与万象收藏自动领取共 12 项常驻辅助；另设「自动做菜」独立任务，支持按蓝色/紫色/金色及以下自选食材品质范围，灶台连续烹饪并自动处理高品质确认弹窗。
- 🌱 **农作物与堆肥规划工作台**：收录 17 种作物与 68 种焕彩果王（含 17 种稀有材质）的九宫格诱变速查与 5 档保底计数、肥料桶隐藏 N-P-K 凑档及溢出计算器、今日菜市 12:00 / 20:00 行情与串门分配试算，以及 153 种果实图鉴与 1~12 级种植升级路线。
- 🌸 **花朵杂交工作台**：覆盖常驻、星海与赛季共 14 个花系 93 色，提供多代配方反查、空间与数量双约束排阵计算器（支持 4~300 株上限、地形涂抹、严格防串色与次日产出期望估算）及本地收集进度记录。
- 🍳 **料理食谱工作台**：收录全部 165 道料理（简单菜 44 / 招牌菜 43 / 宴客菜 32 / 自由烹饪 9 / 秘制菜 25 / 奇迹盛宴 8 / 神秘料理 4），支持按分类、厨具、品质、恢复力气、基础售价与 8 类 Buff 触发概率多维速查、宽屏双栏手头食材反查与图鉴收集统计。
- 📚 **友邻、生物与星海离线手册**：收录 10 位友邻、317 种生物与 45 座星屿图文详情，提供交互式星图检索、跨手册条目直达与本地收集进度记录。
- ⏱️ **状态看板、渔获日报与多主题**：提供中英双语全量适配界面、服务器时区 06:00 日切与今日菜市刷价倒计时、按游戏日汇总的运行统计与紫/金/焕彩渔获日报、浅色/深色模式与 8 套内置强调色，以及定时执行、局域网 Web 远程面板与[微信、QQ 机器人与 Webhook 通知](docs/zh-cn/manual/notifications.md)。

![Obsyc 主界面：日常任务、快捷工作台、常驻辅助与运行日志](docs/images/overview-light.png)

<details>
<summary>🎣 看看自动钓鱼与常驻辅助</summary>

![海岸巡逻自动钓鱼：鱼影目标策略、自动吃食物与渔获统计](docs/images/fishing-coastal.png)

![常驻辅助：探索与生活辅助开关，支持快捷键一键启停](docs/images/resident-assist.png)

</details>

<details>
<summary>🌱 看看农作物与堆肥规划工作台</summary>

![农作物工作台：17 种作物与 68 种焕彩果王九宫格诱变速查与保底计数](docs/images/crop-workbench.png)

![肥料桶 N-P-K 计算器：隐藏配比与推荐凑档方案一键填入](docs/images/crop-fertilizer.png)

</details>

<details>
<summary>🌸 看看花朵杂交工作台</summary>

![花朵杂交工作台：空间与数量双约束排阵计算器](docs/images/flower-workbench.png)

</details>

<details>
<summary>🍳 看看料理食谱工作台（全量 165 道）</summary>

![料理食谱工作台：全 165 道料理分类计数、Buff 触发概率与碎钱售价速查](docs/images/cooking-workbench.png)

</details>

<details>
<summary>🌙 看看深色主题与多套配色</summary>

![深色主题主界面](docs/images/overview-dark.png)

![外观设置：多语言、昼夜主题与 8 套内置强调色](docs/images/settings-appearance.png)

</details>

## 文档导航

在线阅读可访问 [obsyc.com/docs/](https://www.ycitus.cn/docs/)，仓库内完整文档位于 [`docs/`](docs/README.md)：

- **使用文档**：[手册导览](docs/zh-cn/manual/README.md) · [快速开始](docs/zh-cn/manual/quick-start.md) · [连接与 HDR](docs/zh-cn/manual/connection.md) · [日常与寻路](docs/zh-cn/manual/features/daily.md) · [自动钓鱼](docs/zh-cn/manual/features/fishing.md) · [自动做菜](docs/zh-cn/manual/features/cooking.md) · [常驻辅助](docs/zh-cn/manual/features/resident-assist.md) · [规划工作台](docs/zh-cn/manual/features/workbenches.md) · [设置与更新](docs/zh-cn/manual/settings.md) · [AI 助手](docs/zh-cn/manual/ai-assistant.md) · [常见问题](docs/zh-cn/manual/faq.md)
- **协议规范**：[协议总览](docs/zh-cn/protocol/README.md)（`interface.json` 任务配置、Pipeline 节点与模型约定、本地 stdio MCP 工具协议）
- **开发文档**：[开发者导览](docs/zh-cn/develop/README.md) · [系统架构](docs/zh-cn/develop/architecture.md) · [本地构建与打包](docs/zh-cn/develop/build.md) · [参与贡献](docs/zh-cn/develop/contributing.md) · [功能永久不予实现声明](docs/zh-cn/develop/non-goals.md)

## 参与开发

代码、实机截图和使用反馈都欢迎。这一节带你认识代码：它分成几块，东西放在哪，从哪里下手。

### 三块代码，一次任务怎么走

| 块 | 代码 | 管什么 |
| --- | --- | --- |
| 客户端（TypeScript、React） | [`client/src/`](client/src) | 你看到的页面，桌面窗口和浏览器用同一份 |
| 主机端（Rust、Tauri） | [`client/src-tauri/`](client/src-tauri) | 在你电脑上、页面背后运行的程序：启动任务，替每个游戏账号存记录，回答页面的问题 |
| 智能体（Python） | [`src/obsyc/agent/`](src/obsyc/agent) | 看游戏画面，再点、按、走。是一段自动操作的程序，不是大模型 |

智能体通过 [ObsycFramework](https://github.com/Ycituss/ObsycFramework) 截图和操作游戏。以「扫描背包」为例：

```mermaid
flowchart LR
  A["玩家在页面上点开始"]
  B["主机端叫起智能体"]
  C["智能体一页页看完背包，写一份报告"]
  D["主机端把报告存进这个账号的记录"]
  E["页面重新读记录，显示出来"]
  A --> B --> C --> D --> E
```

### 东西放在哪

同一类东西只放在一个地方，别处都来问它。下面两张清单里，写在上面的文件夹可以用写在它下面的，反过来不行。放错了，测试会说该放哪。

```text
客户端 client/src/
  features/     一个页面一个文件夹
  components/   几个页面都用的：按钮，弹窗，一样东西怎么显示
  hooks/        几个页面都用的 React hook
  flows/        要办成的一件事：扫描背包，按队列做家具
  runs/         任务怎么开始、怎么停下、完了以后做什么
  services/     问主机端、上网，和在后台一直做着的
  stores/       程序的设置，和它现在的状态
  tasks/        自动流（你排好的任务清单）里，一个任务有哪些选项
  records/      玩家的东西：库存，收集标记，愿望单，和照着它们算的
  catalog/      游戏的资料：菜谱，物品，友邻喜欢什么
  utils/ types/  哪里都用得上的小工具

智能体 src/obsyc/agent/
  action/       要走路、一直按着键的任务：钓鱼，砍树，寻路，常驻辅助
  cooking/  backpack/  album/  crafting/  neighbors/   游戏里的一处一个包，互相不用
  shared/       物品、账号，不止一处会出现的画面
  layers/       怎么看画面、怎么点、怎么翻清单
```

### 从哪里下手

| 你想 | 从这里看起 |
| --- | --- |
| 改一个页面 | `client/src/features/` 下它的文件夹 |
| 页面上的数算错了 | `client/src/records/` 里管它的那个模块。页面只显示答案，不自己算 |
| 游戏更新了，补家具、菜谱、作物 | 资料在 `client/src/data/`、`client/src/catalog/` 和 `resource/data/`。不少是脚本从网上整理出来的，先看 `scripts/` 里有没有对应的 `sync_…`、`build_…`，有就重跑，不手改 |
| 助手认不出某个画面 | 灶台、背包这些在各自的包里；主界面、手机、对话框在 `src/obsyc/agent/shared/` |
| 给常驻辅助多加一样 | `src/obsyc/agent/action/assist/kinds/`，照着 `jump.py` 写 |
| 加一个页面、一份记录、一项设置、一种扫描 | [照着写：每一样要写哪几处](docs/zh-cn/develop/layered-framework.md#加一样同类的东西写哪几处) |
| 知道一个新文件放哪 | [从上往下问，第一个答「是」的就是](docs/zh-cn/develop/layered-framework.md#一个新文件放哪) |
| 找某件事在哪里决定 | [要改这件事，去哪里](docs/zh-cn/develop/layered-framework.md#要改这件事去哪里) |

### 第一次提代码

1. 先看[永久不做的功能](docs/zh-cn/develop/non-goals.md)，再到 [Issue](https://github.com/Ycituss/Obsyc/issues) 和 [PR](https://github.com/Ycituss/Obsyc/pulls) 里看有没有人在做。
2. Fork 一份，从最新的 `main` 建一个分支，照[本地构建与打包](docs/zh-cn/develop/build.md)装好环境。
3. 改完跑对应的检查，命令都在 [AGENTS.md](AGENTS.md) 的第 5 节。
4. 开 PR。模板会提示写什么：改了什么、怎么试的、没试到什么。约定见[参与贡献](docs/zh-cn/develop/contributing.md)。

用 AI 写代码的，先让它读 [AGENTS.md](AGENTS.md)。想看整体设计，读[系统架构](docs/zh-cn/develop/architecture.md)和[设计约定](DESIGN.md)。

## 交流与反馈

- 💬 **用户 QQ 群**：**1131051992**（1 群） / **1139251633**（2 群） / **1129074063**（3 群） / **1140330401**（4 群） / **633120135**（5 群）  
  日常使用问题、功能建议、实机截图反馈与闲聊交流，加入其中任意一个即可。
- 👨‍💻 **开发 QQ 群**：**1136899996**  
  仅用于技术讨论、代码贡献与开发调试，日常使用问题请前往用户交流群。

也可以直接提交 [GitHub Issue](https://github.com/Ycituss/Obsyc/issues) 反馈问题或建议。

如果 Obsyc 帮你省下了时间，欢迎点个 [⭐ Star](https://github.com/Ycituss/Obsyc) 支持我们。

## 致谢

**特别致谢：[布谷小调 / 听谱（xingbugudi-music-tool）](https://github.com/Yun-19999/xingbugudi-music-tool)**。本项目的自动音乐（地砖/乐器）工作台参考了听谱 v2.1.0 的主旋律跟踪、调性拟合与节奏转谱思路，并接入[布谷小调公开曲库](https://bugu-tunes.yixiaojiu.top/)：玩家可以在应用内按曲名、乐器和难度搜索，并一键导入公开曲谱。感谢布谷小调与听谱的作者，以及每一位为曲库贡献乐谱的编谱者！

- [ObsycFramework](https://github.com/Ycituss/ObsycFramework)：自动化框架。
- [MXU](https://github.com/MistEO/MXU)：桌面客户端基础。
- [Mirror酱](https://mirrorchyan.com/zh/projects?rid=Obsyc&source=obsyc_readme)：高速下载与更新分发。
- [XXB](https://github.com/mywen35-beep/XXB)：钓鱼咬钩图标与红线张力检测思路参考。
- [ObsycCommonAssets](https://github.com/Ycituss/ObsycAssets) / [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：OCR 模型。

感谢参与开发、反馈问题和分享实机样本的朋友。

<a href="https://github.com/Ycituss/Obsyc/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=architect9331/Obsyc" alt="Contributors" />
</a>

## Star History

<a href="https://www.star-history.com/#architect9331/Obsyc&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=architect9331/Obsyc&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=architect9331/Obsyc&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=architect9331/Obsyc&type=Date" />
 </picture>
</a>

## 开源许可

本项目代码采用 **[AGPL-3.0-only](LICENSE)**。第三方组件及素材的许可与来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [licenses/](licenses/)。
