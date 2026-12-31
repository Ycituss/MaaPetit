# 参与贡献与 PR 指南

欢迎为 Obsyc 提交问题修复、游戏机制适配、性能优化或文档改进。为减少评审往返并保护所有用户的本地配置与账号安全，提交 Pull Request 前请先查阅 [功能永久不予实现声明](non-goals.md) 确认提案未触及项目红线，并阅读以下协作约定。

## 开工前先认领，避免重复撞车

在正式动手修改代码前，请先做一个简单同步，避免多位贡献者同时修复同一个问题而白费精力：

1. **先查状态**：查看对应 Issue 评论区与当前 Open PR 列表，确认是否已有人在跟进。
2. **留言认领或开 Draft PR 占位**：确认无人跟进后，在对应 Issue 下留言认领（维护者看到后会尽量协助标注 Assignee），或先提交一个关联该 Issue 的 **Draft PR** 占位；无对应 Issue 的新功能也建议先开 Issue 或 Draft PR 简述思路。
3. **暂缓或放弃时知会一声**：若中途无暇继续，请在原 Issue 下回复释放认领，方便其他贡献者接手。

## Fork 与分支工作流

1. Fork 上游仓库 `architect9331/Obsyc` 到个人账号，从最新的上游 `main` 分支切出独立的功能或修复分支（例如 `feat/bazaar-route`、`fix/hdr-crop`、`docs/fishing-faq`）。
2. 保持每个 PR 聚焦单一议题。如果同时发现了另一处不相关的缺陷或想顺手做代码清理，请拆分成单独的 PR 提交，方便维护者独立审阅、测试与按需回滚。
3. 提交说明建议采用简明的前缀分类（如 `feat(fishing): ...`、`fix(hdr): ...`、`docs(manual): ...`、`test(coastal): ...`），直接写清改了什么和为什么改。

## 改动范围与仓库卫生边界

- **最小改动原则**：不要在功能 PR 中对未触及的文件批量运行格式化工具、重排无关导入或重命名既有的公开配置键名（修改 `tasks/*.json` 与 `options/*.json` 中已发布的 `name` 会导致老用户 `config/mxu-Obsyc.json` 中的保存项失效）。
- **禁止提交个人本地 AI 辅助文件**：`scripts/release.py` 定义了严格的 `LOCAL_HELPER_PATTERNS` 过滤表。仓库根目录的 `AGENTS.md` 是面向所有协作者公开维护的项目规范，`ai/` 是随发行包公开给终端用户使用的标准 MCP 组件；除此之外，请勿向仓库提交个人开发环境生成的 `AGENTS.override.md`、`AGENTS.local.md`、`CLAUDE*.md`、`GEMINI*.md`、`.agents/`、`.codex/`、`.claude/`、`.gemini/`、`.cursor/`、`.windsurf/`、`.mcp.json` 或 `.github/copilot-instructions.md` 等个人规则与临时文件。
- **禁止提交运行期产物与隐私数据**：确认 `git status` 中不包含 `.build/`、`artifacts/`、`config/`、`logs/`、`debug/`、测试生成的临时截图，以及任何硬编码的 Token、Webhook URL、本地绝对路径或未涂黑右下角玩家 UID 的游戏画面。

## 版本号与锁文件一致性规则

1. **项目版本号**：日常 PR **不要**自行修改 `interface.json` 中的 `version`。项目版本号统一由维护者在触发 `Build Windows x64` 发版工作流时自动递增。
2. **三端客户端版本号**：`client/package.json`、`client/src-tauri/Cargo.toml` 与 `client/src-tauri/tauri.conf.json` 中的 `version` 字段必须时刻保持一致（不一致会导致 `python scripts/release.py check` 报错拦截）。日常修改 `client/` 代码时同样无需手动改版本号，发版工作流检测到 `client/` 变更后会自动同步递增这三处。
3. **Python 依赖锁同步**：非必要不向 `pyproject.toml` 的 `[project].dependencies` 新增第三方二进制 wheel，以控制运行包体积（例如 ONNX 推理直接复用 `agent/ort_ctypes.py`，开发/发版工具依赖放在 `[dependency-groups]`）。确需升级或调整 Python 依赖时，更新 `pyproject.toml` 并执行 `uv lock`；若涉及 Python 或 ObsycFramework 版本变动，同步更新 `.python-version` 与 `build/runtime.lock.json`。
4. **OCR 模型锁同步**：更新 `resource/model/ocr/` 下的文件时，必须同步更新 `build/resource-models.lock.json` 的 `size`、`sha256`、`source` 元数据以及 `THIRD_PARTY_NOTICES.md`。
5. **双语资源同步**：新增或修改任务/选项的 `$` 文案时，必须同时更新 `resource/i18n/zh_cn.json` 与 `resource/i18n/en_us.json`；修改 `docs/` 文档时，同步维护 `docs/zh-cn/`、`docs/en-us/` 及 `docs/nav.json`（详见 [文档编写规范](documentation-guidelines.md)）。

## 本地自测与游戏内实机验收

### 提交前必跑自动化检查

先运行 `uv run --no-project python scripts/release.py check`，再运行改动涉及的检查：改了哪一块跑哪些，见仓库根目录 [`AGENTS.md`](../../../AGENTS.md) 的第 5 节；每一项查什么，见 [测试、CI 与发布](testing-and-ci.md)。为复杂识别逻辑、过滤规则或状态机补充离线回归测试。

改动 `client/src/` 或 `client/index.html` 中的界面时，在 PR 正文附上打包构建后的实际截图，覆盖受影响的亮暗主题或关键交互状态。纯逻辑改动可单独写一行 `no-ui-change: <具体原因>`，或由维护者添加 `no-screenshot-needed` 或 `no-ui-change` 标签。

### 设计约定与架构报告

修改模块边界前先读仓库根目录的 [`DESIGN.md`](../../../DESIGN.md)。内部接口可以和调用方一起调整。配置和框架回调在入口解析，等待与重试由一层流程负责，用户停止时让 `TaskStopped` 传播到任务边界。

在 Actions 打开「Architecture」，先看摘要中按规则统计的问题，再下载 `architecture` 构件查看 JSON。报告文件为 `Python.json`、`TypeScript.json`、`Rust-Windows.json` 和 `Rust-Linux.json`。仅 Rust 区分 Windows 与 Linux，Python 与 TypeScript 不分平台。查看对应报告中 `diagnostics` 的 `lint`。摘要和报告均已过滤 `shallow-module` 和 `wide-directory`。Python 函数复杂度另见 `ruff.json`。

处理 `deslop-please` 提示时，先确认涉及的调用关系。调整模块结构时，用图说明调整前后的依赖方向。

- `module-cycle`、`tangle` 提示依赖纠缠。明确各层职责，让调用方依赖提供能力的模块。
- `field-leak` 提示内部字段外泄。一起检查使用这些字段的调用方，把需要同步维护的状态收回到同一处，提供必要的操作。
- `time-in-test` 提示测试依赖时间。等待实际事件，或注入可由测试控制的时钟。

架构问题和 [Python 条件警告](testing-and-ci.md#github-actions-工作流一览)只作提示。Ruff 和 ty 的本地命令见 `DESIGN.md` 的「架构检查」，命令末尾可追加正在修改的文件路径。

### 游戏内实机运行验收

自动化单测和构建检查只能验证代码结构与离线样本，无法代替真实游戏客户端。凡涉及以下领域的改动，提交前必须在《星布谷地》游戏内实机验证：

- 界面 OCR、模板匹配、鱼影/火焰色彩判定与 HDR 色调映射。
- 3D 寻路、`M` 地图返海、平滑掉头与键鼠模拟输入。
- 日常领奖流程、自动做菜紫/金食材双保险拦截与常驻辅助。

在 PR 描述中请如实写明：

- **已验证的环境**：游戏分辨率与比例（如 `1920x1080` 16:9 窗口模式、`2560x1600` 16:10 全屏模式）、Windows 系统 HDR 开启/关闭状态、测试轮数与实际效果。
- **未覆盖的范围**：如果你手头没有 16:10 显示器或 HDR 显示器导致某条分支尚未实机跑过，请在 PR 描述中明确标出「未实机执行」，便于维护者或其他贡献者协助补测。

## 更新日志（`changelog.d/`）记录规范

为避免多个 PR 同时修改根目录 `CHANGELOG.md` 顶部同一行而频繁触发合并冲突，凡是终端用户可感知的新增功能、交互调整、缺陷修复，或希望在更新日志中署名的内部重构，请在 `changelog.d/` 目录下新建独立的碎片文件（纯测试补充或 CI/模板调整可不写）：

- 文件命名格式为 `changelog.d/<简短英文标识>.<feat|opt|fix|refactor|docs>.md`，后缀决定最终汇总的分类（`.feat.md` 对应 `### ✨ 新功能`、`.opt.md` 对应 `### 🚀 优化`、`.fix.md` 对应 `### 🐛 Bug 修复`、`.refactor.md` 对应 `### ♻️ 重构`、`.docs.md` 对应 `### 📚 文档`）。
- 文件内只写单级 `- ` 列表项（不要写版本号或 `###` 标题），用面向玩家的自然语言写清可见变化并附 `@你的GitHubID`，例如：`- (运行日志) 修复清空单个标签页日志时被防抖缓冲覆盖导致重启后复现的问题。 @your-id`。
- 维护者触发发版工作流时，`scripts/publish_release.py prepare` 会自动把 `changelog.d/` 下的碎片与历史 `## [待发布]` 条目按分类合并进 `CHANGELOG.md` 并清理已发布的碎片。

## 开源许可与社区交流

- **AGPL-3.0-only 许可**：Obsyc 项目代码采用 `AGPL-3.0-only` 许可证（见根目录 `LICENSE`）。向本仓库提交 Pull Request 即表示你拥有所提交代码的合法权利，并同意按 `AGPL-3.0-only` 条款公开授权。
- **第三方素材与代码合规**：严禁引入许可证不兼容（如闭源专有代码或禁止商业/演绎分发的素材）的片段。引入宽松许可（MIT / Apache-2.0 / BSD / LGPL-3.0）的上游组件或视觉模板时，须在 `licenses/` 保存许可原文并在 `THIRD_PARTY_NOTICES.md` 中添加来源署名。
- **开发交流渠道**：遇到架构疑问、计划开展较大规模的模块开发或希望认领待办功能前，欢迎先在 GitHub Issues 发起讨论，或加入 **Obsyc 开发 QQ 群：`1136899996`** 与维护团队沟通方案。
