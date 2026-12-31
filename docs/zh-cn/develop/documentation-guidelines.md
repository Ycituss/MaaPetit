# 文档编写规范

Obsyc 的 `docs/` 目录同时服务于四处消费端：GitHub 仓库网页阅读、随便携运行包分发的本地离线文档、`src/obsyc/mcp/` 的 `read_manual` 工具查询，以及官方网站（`https://www.ycitus.cn`）的多页静态文档站。

为确保同一套 Markdown 源文件在四处都能零报错渲染且不存在死链，编写或更新文档时须遵守以下规范。

## 三层目录结构

文档按读者角色拆分为三个顶层板块：

```text
docs/
|-- README.md                 # 双语文档总入口与完整目录索引
|-- nav.json                  # 单一导航数据源（驱动官网侧栏、面包屑、上下页与 MCP 检索）
|-- manual.md                 # 旧版中文单页手册兼容跳转索引
|-- manual.en.md              # 旧版英文单页手册兼容跳转索引
|-- images/                   # 中英双语共用的界面截图与图标（*.png）
|-- zh-cn/                    # 简体中文文档树
|   |-- README.md             # 中文文档中心首页（对应官网 /docs/）
|   |-- manual/               # 使用文档：安装、连接与 HDR、功能详解（features/*）、设置、AI 助手、FAQ
|   |-- protocol/             # 协议规范：Interface 配置、Pipeline 与模型约定、MCP 工具协议
|   `-- develop/              # 开发文档：导览、系统架构、构建打包、Agent 扩展、测试 CI、贡献与文档规范
`-- en-us/                    # 英文文档树（与 zh-cn/ 严格 1:1 镜像，对应官网 /en/docs/）
```

- **使用文档（`manual/`）**：面向普通玩家。只讲怎么配置、怎么使用、遇到异常怎么排查，不堆砌源码实现细节。
- **协议规范（`protocol/`）**：面向配置维护者与工具集成方。精确列出 JSON 字段、类型、默认值、枚举项与错误返回结构。
- **开发文档（`develop/`）**：面向代码与文档贡献者。讲清模块边界、构建参数、代码约定与发版链路。
- **历史路径兼容**：`docs/manual.md` 与 `docs/manual.en.md` 作为旧版单页手册的兼容跳转索引保留，请勿擅自删除（原仓根 `BUILDING.md` 与 `docs/architecture.md` 已迁入 `docs/zh-cn/develop/` 与 `docs/en-us/develop/`）。

## 双语严格镜像约定

`docs/zh-cn/` 与 `docs/en-us/` 必须保持 **严格的文件路径 1:1 镜像**：

- 在 `docs/zh-cn/` 下新增、移动或删除任何 `.md` 文件时，必须在同一次提交中对 `docs/en-us/` 下的同名相对路径做对称更新，不得留下只在单侧语言存在的孤儿文件。
- 官网的顶栏语言切换器直接按当前页面的 `slug` 在 `/docs/<slug>/` 与 `/en/docs/<slug>/` 之间互跳；缺失镜像页会直接导致切换死链并令 CI 单测失败。

## `docs/nav.json` 维护方法

`docs/nav.json` 是多页文档站的单一导航真值表，同时供官网 `build.mjs` 和主仓 `src/obsyc/mcp/` 读取：

```json
{
  "slug": "develop/custom-agent",
  "file": "develop/custom-agent.md",
  "title": { "zh-cn": "Agent 扩展开发", "en-us": "Custom Agent Guide" },
  "description": {
    "zh-cn": "编写自定义 Action / Recognition、前后台协同控制、寻路与 ONNX 推理模块。",
    "en-us": "Writing custom actions and recognitions, cooperative task control, navigation, and ONNX inference."
  }
}
```

维护条目时的四个要点：

1. `file` 填写相对于 `docs/zh-cn/`（及 `docs/en-us/`）的 POSIX 路径；目录导览页使用 `README.md`（如 `protocol/README.md`），对应的 `slug` 不带 `/README` 后缀（例如 `"file": "protocol/README.md"` 对应 `"slug": "protocol"`）。
2. `sections` 按 `manual`、`protocol`、`develop` 顺序排列；`items`（及二级 `children`）的数组顺序直接决定官网左侧栏顺序和页面底部的「上一页 / 下一页」翻页链路。
3. 每篇 Markdown 正文开头的 `# ` 一级标题应与 `nav.json` 中对应语种的 `title` 保持一致。正文内不要手写「返回首页」导航条或手动维护的 `## 目录` 列表，官网构建器会自动生成面包屑、左侧文档树和右侧「本页目录」滚动高亮。
4. `legacyManualAnchors` 维护旧版单页手册锚点（如 `/manual/#自动钓鱼` 或 `/manual/en/#auto-fishing`）到新多页 `slug` 的客户端与静态跳转映射，已登记的兼容键名请勿随意删改。

## 纯 GFM 语法与禁用原始 HTML

官网构建脚本 `build.mjs` 使用 `marked` 自定义渲染器解析文档。出于跨站脚本（XSS）安全防护，渲染器的 `html()` 钩子会将 Markdown 正文中出现的**一切原始 HTML 标签直接做实体转义**，导致标签在网页上原样显示为乱码文本。

因此在 `docs/zh-cn/**` 与 `docs/en-us/**` 下编写文档时必须遵守以下排版限制：

- **严禁使用任何原始 HTML 标签**：不要使用折叠块、手动换行标签、居中容器、HTML 图片标签、上下标或按键标签（仓根 `README.md` 与 `README.en.md` 仅在 GitHub 渲染，不进官网文档正文解析，不受此限）。
- **尖括号占位符必须包裹在反引号内**：在代码块以外的散文或表格中书写带尖括号的占位符时，必须用反引号包成 `v<版本号>` 或 `<socket_id>`，否则会被解析器识别为未闭合的 HTML 标签并触发 CI 阻断。
- **使用 GFM 原生提示框（Callout）**：需要强调注意事项或风险警告时，使用 GitHub Flavored Markdown 标准引用块标记，官网会自动将其渲染为主题色提示框组件（注意不要连续紧挨着放两个提示框，也不要嵌套）：

```markdown
> [!NOTE]
> 背景说明或补充实现细节。

> [!TIP]
> 推荐做法或效率技巧。

> [!IMPORTANT]
> 必须满足的前置条件或关键步骤。

> [!WARNING]
> 可能导致任务失败、配置冲突或兼容性问题的注意事项。

> [!CAUTION]
> 不可逆操作（如删除已读飞件）或高风险警告。
```

- **站内链接使用相对 `.md` 路径**：文档之间互链一律写相对于当前文件的 `.md` 路径（例如从 `docs/zh-cn/develop/build.md` 链向同目录的 `[测试、CI 与发布](testing-and-ci.md)`，或链向协议目录的 `[Interface 与任务配置](../protocol/interface-schema.md)`）。官网构建时会自动把站内相对 `.md` 链接重写为对应的 `/docs/.../` 路由，在 GitHub 网页和本地编辑器中点击也能直接跳转。

## 截图规范（`docs/images/`）

1. **共享目录与命名**：所有截图统一存放在 `docs/images/`，采用全小写英文加连字符的 `.png` 文件名（如 `overview-light.png`、`fishing-coastal.png`、`cooking-workbench.png`）。中英文文档通过相对路径（如 `../../images/xxx.png` 或 `../../../images/xxx.png`）引用同一张图，不按语种重复拷贝图片。同一个功能页的插图达到 5 张以上时，在 `docs/images/<功能名>/` 下建子目录集中存放，文件名可省去功能名前缀（如 `docs/images/tree-chopping/legend.png`）。例外：图内直接写有文字的示意图（图例、路线铺法、错误示例等）必须按语种各出一版，中文不加后缀、英文加 `-en` 后缀（如 `tree-chopping/legend.png` 与 `tree-chopping/legend-en.png`），因为同一张带中文标注的图无法直接给英文读者使用。
2. **隐私脱敏**：凡包含游戏客户端画面的截图，入库前必须彻底裁掉或涂黑遮挡右下角玩家 UID 以及聊天框/头顶的个人昵称。
3. **亮暗主题适配**：官网会自动把图片包裹为支持点击放大灯箱的图框，并对非暗色总览图标记 `data-light-capture`，在暗色主题下配合护眼柔光开关降低刺眼眩光。截图应保持原始清晰比例，不加多余的外部阴影边框或花哨涂鸦箭头。

## 写作风格要求

无论撰写中文还是英文文档，统一保持开源维护者平实、准确、克制的技术写作口吻：

1. **直给结论**：开篇第一句直接说明该功能做什么或该配置解决什么问题。删掉铺垫性的清嗓子开场白和自报章节结构的预告句，结尾不加聊天机器人式的客套寒暄。
2. **标点与排版红线**：
   - 正文中**禁用破折号**（中文双破折号与英文长破折号 `U+2014`），改用逗号、句号、冒号或括号组织分句。
   - `docs/zh-cn/**` 与 `docs/en-us/**` 的各级标题和列表项**禁止使用 emoji**。
   - 英文文档统一使用直引号 `"` 与 `'`，不使用弯引号。
   - 中文文档提及软件界面上的按钮、标签页或菜单路径时，统一使用直角引号「」（如「设置 → 任务设置 → 游戏键位与对话辅助」）；提及任务名、选项键名、文件名、命令、按键代码和配置枚举值时，统一使用反引号 `` ` ``。
3. **拒绝空洞套话与虚假功能**：禁用空泛商业黑话与 AI 口头禅（英文禁用 `delve` / `seamlessly` / `empower` / `leverage` / `streamline` / `game-changer`），避免「不是 X，而是 Y」式的否定排比和刻意凑数的三连排比。所有写入正式文档的任务、选项、默认值和命令参数必须能在当前主线源码中找到对应定义，严禁将尚未合入主线的实验分支或规划草稿写为已上线功能。

## 自动化测试校验（`tests/test_docs_and_mcp.py`）

仓库通过 `tests/test_docs_and_mcp.py` 在本地与 GitHub Actions CI 中对文档树执行自动化回归检查。每次修改文档后请运行：

```powershell
uv run --frozen pytest tests/test_docs_and_mcp.py -v
```

测试会逐项校验：

- `docs/nav.json` JSON 结构合法，所有登记的 `file` 在 `docs/zh-cn/` 与 `docs/en-us/` 下均存在，且双语目录内不存在未登记或单侧缺失的孤儿 `.md` 文件。
- 扫描 `README.md`、`README.en.md`、`ai/README.md` 与 `docs/**/*.md`（排除代码块与行内代码内的示例）中的全部相对链接与图片路径，确认目标文件真实存在，且带 `#anchor` 的标题锚点按 GitHub slug 规则可精确命中。
- 扫描 `README.md`、`README.en.md`、`AGENTS.md`、`DESIGN.md`、`ai/README.md` 与 `docs/**/*.md` 正文行内反引号中的源码文件路径和仓库目录引用（教程占位与禁交反例除外），确认目标存在于当前仓库且未将弃用垫片 `ai/mcp_server.py` 写为常规入口。
- `docs/zh-cn/**/*.md` 与 `docs/en-us/**/*.md` 全部采用 **UTF-8 无 BOM** 编码，且不含会被官网转义的原始 HTML 块标签（文档编辑约定保存为纯 LF `\n` 换行，不在 `.gitattributes` 强制全局 `*.md` 换行转换，以免重写 `CHANGELOG.md` 等既有文件）。
- `src/obsyc/mcp/` 的 `read_manual` 工具能够正确列出多文件手册目录并按 `slug`、页面标题或二级章节标题检索正文。
