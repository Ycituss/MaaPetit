# 测试、CI 与发布

提交前先运行清单校验，再按改动范围运行对应测试。面向 `main` 的 PR 会运行 CI，发版需单独触发。

## 测试范围与用例组织

- **优先覆盖高风险行为。** 验证 `interface.json` 和本地配置的向后兼容性、MCP 协议、截图中的 UID 遮挡，以及纯算法和数学换算的边界值。修复缺陷时，用最小用例复现原问题，确认修复前失败、修复后通过。
- **断言可观察的结果。** 不要为凑覆盖率单独测试私有 `_helper`、内部字段、静态文案或样式。例如，检查导出截图中 UID 区域的像素是否已遮黑。只在必要的外部边界使用 mock，避免逐层模拟内部调用。仅当调用顺序属于协议要求时才断言顺序。
- **按业务领域归并用例。** 优先补充到已有领域测试文件，不要每个 PR 都新建一个小文件。只有输入和预期值不同的用例可用 `pytest.mark.parametrize` 或 `it.each` 合并。新增独立领域或现有文件过大时，按职责清晰的子域拆分。

## 本地测试与校验命令

提交代码前，建议在仓库根目录依次执行以下检查。

### 1. 源码清单与模型锁校验（`release.py check`）

```powershell
uv run --no-project python scripts/release.py check
```

该脚本核对以下事项，并将最终公开文件列表写入 `.build/source-files.txt`：

1. `uv.lock` 与 `pyproject.toml` 保持同步（`uv lock --check --offline --no-cache`）。
2. `client/src-tauri/tauri.conf.json` 的 `version` 引用 `../package.json`；`client/src-tauri/Cargo.toml` 的 `[workspace.package].version` 与 `client/package.json` 一致；各 workspace 成员使用 `version.workspace = true`；`Cargo.lock` 中对应本地包版本与前端版本一致。
3. `build/resource-models.lock.json` 记录的 OCR 模型文件字节大小与 SHA-256 未被改动。
4. `interface.json` 的全部 `import` 分片与 `languages` 语言包文件存在。
5. `changelog.d/` 碎片文件名符合 `<简短标识>.<feat|opt|fix|refactor|docs>.md`，且仅包含非空单级 `- ` 条目。
6. 纳入公开源码范围的 `.json` 文件可被严格解析（`tsconfig*.json` 使用 JSONC，由前端构建检查）。
7. 所有 `.py` 源文件可通过 `compile()` 语法检查。
8. 单个公开源文件体积小于 GitHub `100 MiB` 限制。

### 2. Python 单元测试套件（`pytest`）

```powershell
uv sync --frozen
uv run --frozen ty check
uv run --frozen pytest -v

# 只检查文档与 MCP
uv run --frozen pytest tests/test_docs_and_mcp.py -v
```

CI 的 Python 作业用 `uv run --frozen pytest -n auto --dist worksteal --durations=20 -v` 并行运行测试。文档预检单独运行 `tests/test_docs_and_mcp.py`，检查双语路径、导航、链接、锚点和手册检索。

`tests/` 按业务领域归并用例，主要包括视觉与钓鱼寻路、节奏挑战音频、前后台与画面兼容、游戏音频采集，以及多语言、文档导航与发布链路。新增用例优先补到已有领域文件。

常驻辅助的 `test_assist_stories.py` 写的是玩家看得到的：画面上有什么，什么时候按了什么。它给整个常驻辅助放一个编出来的游戏（`tests/assist_stories/`），所以只跟着它做的事变，不跟着代码的写法变。改了代码又不想改它做的事，就跑 `uv run --frozen python -m tests.assist_stories --against upstream/main`：给改前和改后各放 3000 段画面，哪里先不一样就列出来。`test_assist_kinds.py` 看着各样帮忙互不牵连，新添一样漏了什么它会说。

### 3. 前端类型检查与生产构建

```powershell
pnpm --dir client install --frozen-lockfile
pnpm --dir client run build
pnpm --dir client test
```

`pnpm run build` 先运行 `tsc` 检查 `client/src` 的类型，再运行 `vite build`。`pnpm test` 先检查图鉴和料理的测试的类型（`client/tests/tsconfig.json` 里列出的，别的测试还没有查），再按 `client/vitest.config.ts` 运行匹配 `tests/**/*.test.ts` 的测试；只跑一个文件时用 `pnpm vitest run tests/<文件>`。

### 4. Rust 宿主编译检查与单测

在 `client/src-tauri/` 下按平台复现 CI 的 Rust 检查。干净工作区运行 `cargo clippy`、`cargo build` 或 `cargo test --workspace` 前，需先存在 `client/dist/index.html`。本地可在仓库根目录执行 `pnpm --dir client run build`；CI 会在 Cargo 编译前创建占位文件。

```powershell
# Linux
cargo check --workspace --all-targets --locked

# Windows
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --workspace --all-targets --locked
cargo test --workspace --locked
```

`client/src-tauri/crates/system/hdr/src/` 中的色调映射参数计算、客户区裁剪和四级错误退避状态机均提供脱离窗口环境的纯 Rust 单元测试。CI 的 `client-checks` 运行前端测试与构建，`python-checks` 运行 `ty check`、条件警告报告和 pytest。`preflight` 每次都运行 `test_ci_filters.py` 和 `test_framework_docs.py`：一种语言的代码或测试读到的文件改了，它的检查也要跑；框架文档里写的名字，代码里要找得到。文档改动还会在 `preflight` 运行 `tests/test_docs_and_mcp.py`，核对双语文档的导航、链接与锚点。

### 灵动岛时间线与 Windows 基线

诊断默认关闭。在启动桌面宿主前设置 `$env:OBSYC_ISLAND_DIAGNOSTICS = '1'`，退出后用 `Remove-Item Env:OBSYC_ISLAND_DIAGNOSTICS` 清除再重启即可关闭。诊断开启时，在数据目录的 `debug/island-timeline.jsonl` 写入时间线，启动时覆盖，单文件 4 MiB，保留一份轮转文件。队列上限 1024 条，满时丢弃，不等待写盘。仅在本机分析，分享前复核脱敏。按实际位置执行 `uv run --no-project python scripts/island_baseline.py --timeline debug/island-timeline.jsonl --source island`；统计页使用 `--source stats`。

使用同机 UTC 微秒时间戳，按进程内匿名场次和版本关联。`recognition` 为收获识别阶段入口（可能含对话等待），`confirmed` 为确认点，`written` 为成功提交后返回，`sent` 为准备序列化发送，`receive` 为 Rust 取到消息，`commit` 为 React 布局提交，`frame` 为下一次动画回调，不能证明 GPU 已呈现。只统计能配对的阶段；缺失阶段显示 `null`。负时差计为无效，校时跳变、丢弃、截断均应单独核查。重复与乱序合计在 `host.duplicate`；`host.gap` 包括首包版本大于 1。`recovery` 包括兜底轮询，`read` 是逻辑刷新而非文件打开次数。未匹配到界面提交可能由隐藏、切换或合并造成，不能直接当作丢包。

在仓库根目录构建原生回放程序。它使用临时账本，不连接游戏。每次运行使用新的输出目录。默认启动独立的 Win32 窗口，检查停止时的末笔、重复与乱序事件、隐藏和重建，核对读取次数、绘制次数及单进程采样。仅验证账本时使用 `--ledger-only`。原生回放不产生 React 时间线。

```powershell
uv sync --frozen
cargo build --manifest-path client/src-tauri/Cargo.toml --release --locked --example island_baseline --features island-replay
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "client/src-tauri/target" }
$exe = Join-Path $target 'release/examples/island_baseline.exe'
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --seconds 8 --repeat 3 --out .build/island-rust
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --ledger-only --seconds 8 --repeat 3 --out .build/island-ledger
```

## GitHub Actions 工作流一览

工作流定义见 [`.github/workflows/`](https://github.com/Ycituss/Obsyc/tree/main/.github/workflows)。下表列出哪些结果会让检查失败，GitHub 是否阻止合并取决于目标分支的保护规则。

| 工作流文件 | 触发条件 | 用途与对 PR 的影响 |
| --- | --- | --- |
| `ci.yml` | 向 `main` 提 PR 或推送 | `CI Gate` 汇总路径检测、预检和按路径选中的测试。必跑作业失败或跳过都会使门禁失败。 |
| `architecture.yml` | 向 `main` 提 PR、推送或手动运行 | 独立运行 `deslop-please` 和 Ruff。发现问题只报告，扫描失败或报告格式异常会使 Architecture 失败。 |
| `pr-frontend-screenshot.yml` | 面向 `main` 的 PR，且改动命中 `client/src/**`、`client/index.html`、本工作流或 `.github/scripts/pr_frontend_screenshot_check.py`；事件包括新建、编辑、重新打开、转为待评审、更新提交或增删标签 | 独立检查前端截图。缺少截图且无豁免时检查失败。`__tests__`、`__mocks__`、测试文件和 `*.d.ts` 不计入界面改动。草稿 PR 与无 UI 变更由检查脚本返回 `PASS`。 |
| `antispam-guard.yml` | 新建或编辑 Issue 评论、PR 会话评论或行内评审评论 | 检测并移除恶意评论，不参与合并检查。 |
| `issue-triage-commands.yml` | 新建 Issue 评论，排除 PR | 执行白名单维护者的 `/close`、`/reopen`，不参与合并检查。 |
| `tracking-issue-sync.yml` | Issue 新建、编辑（跳过机器人编辑）、关闭或重开，推送到 `main` 或手动运行 | 同步追踪帖、子议题与复选框，不参与合并检查。 |
| `build-windows.yml` | 在默认分支、`main` 或 `release/*` 手动运行 | 定稿版本、构建 Windows x64 包并发布，非 PR 检查。 |
| `build-linux.yml` | 由其他工作流调用或手动运行 | 构建 Linux x86_64 便携包，可追加到指定 Release，非 PR 检查。 |
| `build-macos.yml` | 由其他工作流调用或手动运行 | 构建 macOS ARM64 的 `.dmg` 和 `.zip`，支持备用运行器和延迟重试，非 PR 检查。 |
| `sync-update-mirrors.yml` | 由其他工作流调用或手动运行 | 启用 SourceForge 时同步附件与版本索引，非 PR 检查。 |
| `mirrorchyan_release.yml` | 发版流程派发或手动运行 | 将 Windows x64 运行包上传至 Mirror酱，非 PR 检查。 |
| `mirrorchyan_release_note.yml` | 工作流派发、手动运行或编辑标签以 `v` 开头的 Release | 同步 Mirror酱更新说明，非 PR 检查。 |

`ci.yml` 的 `changes` 根据路径选择作业。`preflight` 始终校验源码清单，按需检查 `.github/` 下的 YAML 和文档与 MCP 契约。未命中路径的 Python、前端和 Rust 作业允许跳过。Architecture 和截图检查独立于 `CI Gate`。

`Python & Manifest Checks` 在常规 `ty check` 通过后另报两类警告。Actions 摘要按规则计数，展开「Report Python condition warnings」可查文件和行号。警告本身不影响门禁，类型错误或命令失败仍会使作业失败。

- `redundant-condition-strict` 提示条件可能恒真或恒假。截图期间用户可能停止任务，应保留截图后的 `runtime.stopped` 检查。
- `truthiness-test-of-none-union` 提示判断可能混淆 `None` 与其他假值。若超时值 `0` 表示立即超时，`None` 表示采用默认值，应显式判断 `is None`。

按文件复现命令和架构报告处理方法见[贡献指南](contributing.md#设计约定与架构报告)。

## GitHub 发布流程与版本定稿规则

`prepare` 定稿并确认需要构建后，Windows 和 macOS 并行构建。`publish` 确认发布后派发 Mirror酱工作流，`linux` 开始构建 Linux 包，`macos-publish` 将构建成功的 macOS 包追加到同一 Release。配置了 `sourceforge_project` 时，`mirrors` 在 `publish` 成功后调用 `sync-update-mirrors.yml`。

日常开发提交与合并只同步源码，不自动发版。开发者将用户可见的改动作为独立碎片文件累积在 `changelog.d/` 目录下（同时兼容历史上已写入 `CHANGELOG.md` 顶部 `## [待发布]` 的条目）。需要发布新版本时，可在 `main` 或独立的 `release/*` 分支（例如 `release/0.2.5`，便于公测封版期间 `main` 继续合入新 PR）手动触发 `Build Windows x64` 工作流：

```powershell
# 在 main 自动按小版本号递增（如 0.9.5 -> 0.9.6）
gh workflow run build-windows.yml --ref main

# 或在独立发布分支上发公测 / 正式版（如从 v0.2.5-beta.1 切出 release/0.2.5 并挑选修复）
gh workflow run build-windows.yml --ref release/0.2.5 -f version=0.2.5
```

若希望发布大版本（如 `0.10.0`），除了传 `-f version=...` 外，也可以提前把 `CHANGELOG.md` 顶部的章节标题改为 `## [0.10.0]`。`scripts/publish_release.py` 按以下规则处理版本与异常恢复：

1. **空发版短路**：若 `changelog.d/` 无待发布碎片、`CHANGELOG.md` 没有 `## [待发布]` 内容且顶部版本已在 GitHub Releases 公开，`prepare` 任务直接输出 `should_build=false` 并跳过后续构建。
2. **碎片汇总与双轨版本号联动递增**：存在 `changelog.d/` 碎片或 `## [待发布]` 内容时，`prepare` 自动将碎片按分类汇总进 `CHANGELOG.md`（若原顶部已有已发布版本则自动插入新版本章节）并删除已消费的碎片文件，自动递增 `interface.json` 的项目版本号；同时检查自最近已发布的祖先版本标签以来 `client/`（及编译期内嵌清单）是否有变更，若有变更则同步递增 `client/package.json`、`client/src-tauri/Cargo.toml` 和 `client/src-tauri/tauri.conf.json` 的客户端版本号，提交并推送到当前触发的发布分支（`main` 或 `release/*`）。
3. **公测版转正式版自动汇总**：当目标版本为正式版（如 `-f version=0.2.5`，不含 `-beta`/`-rc` 后缀）且 `CHANGELOG.md` 顶部紧邻同系列预发布章节（如 `0.2.5-beta.1`、`0.2.5-beta.2`）时，`prepare` 会自动把这些预发布章节与新增碎片按分类去重合并进新的正式版章节（同时保留历史预发布章节），即使没有新增碎片也可一键转正。
4. **未公开版本续接**：若上一次运行已完成版本定稿提交，但后续 Windows 编译或上传失败导致该版本尚未公开，下次触发工作流时会把新补充的 `changelog.d/` 碎片或 `## [待发布]` 条目按分类并入该未公开版本，不会在 `CHANGELOG.md` 中产生重复的版本标题。
5. **哈希核验与草稿保护**：`publish` 阶段将更新说明里的 `docs/...` 相对路径重写为 GitHub blob 绝对链接，创建指向本次构建提交的 `v<版本号>` 标签，上传所有产物到草稿 Release，逐个比对 GitHub 远端附件哈希无误后才将 Release 公开（默认标为预发布）。
6. **失败重跑边界**：若上传中途网络中断，附件不完整的 Release 会保留为草稿（Draft），维护者可直接在原工作流运行页重跑失败的 `publish` 任务以同一提交恢复上传。若同名标签或草稿已归属其他提交，发布脚本会立即拒绝覆盖，防止移动已存在的标签或混拼不同提交的二进制附件；此时应重跑原构建或递增版本号发布新提交。同一版本已公开时保留原有标签与附件。
7. **留下这一版存的文件**：`prepare` 用 `scripts/saved_files.py` 把存档里这一版才有的写法，从用例抄进 `tests/fixtures/saved/v<版本号>/`。玩家手里从此有这样的存档，以后每一版的测试都要把它们读出来，一样不少。这个目录只增不改，改了已有版本的文件 CI 会报。不经工作流发版时，手动运行 `python scripts/saved_files.py v<版本号>`，和版本号一起提交。

## 增量补丁机制（`scripts/incremental.py`）

为减少用户在线更新的下载体积，发布任务调用 `scripts/incremental.py` 基于完整运行包生成文件级差分补丁：

- **生成产物**：随 Release 额外发布逐文件快照清单 `Obsyc-v<版本>-update.json` 与直达增量包 `Obsyc-v<目标>-from-v<起始>.patch.zip`。`SHA256SUMS.txt` 同时覆盖完整包、源码包、版本清单和全部增量包。
- **最近 10 版单跳直达**：版本清单保留最近 `HISTORY_LIMIT = 10` 个历史版本的文件 SHA-256 快照，分别为每个起始版本打包一步直达当前版的 `.patch.zip`（内含变更/新增文件以及 `changes.json` 删除清单）。首次接入时从上一版完整运行包建立基准，后续直接复用上一版的 `-update.json`。若某个起始版本算出的增量包体积不小于完整运行包，则自动舍弃该增量包，仅保留完整包。
- **用户目录保护与事务回滚**：`PROTECTED` 集合（`config`、`cache`、`logs`、`debug`、`.git`、`.build`、`artifacts`）被严格禁止出现在运行包和补丁路径中，确保更新绝不触碰用户的配置文件与钓获统计。客户端应用增量包前先校验本地全部基准文件哈希；替换过程中按原路径备份旧文件，一旦任意文件写入或校验失败即完整回滚，`interface.json` 中的新项目版本号固定在最后一步落盘；若本地文件曾被改动导致增量包不适用，客户端会自动切换下载完整运行包。旧版客户端继续识别原有的完整运行包，升级到支持增量更新的客户端后自动优先匹配增量包。

## 在线更新多线路测速与镜像同步

在线更新线路统一配置在 `build/update-mirrors.json` 中，客户端在编译期内嵌该配置，发布同步脚本共用同一文件。

### 客户端并发测速与动态换线策略

1. **下载前并发测速**：面对体积大于 `1 MiB` 且拥有公开 SHA-256 的更新包，客户端在正式下载前并发连接 GitHub 与 `github_proxies` 中的各代理节点，每条线路最多试读 `512 KiB`、超时上限 `6 秒`。当 GH-Proxy 节点吞吐率比 GitHub 快 `20%` 以上时优先选用代理节点。GitHub 官方线路沿用用户在系统或软件中配置的网络代理，其他镜像线路一律直连；用户的 GitHub PAT 仅用于请求 GitHub API，绝不发送给镜像节点。
2. **下载中途动态评估换线**：正式下载开始后每 `15 秒` 评估一次实时速率。若下一候选线路的前置测速快 `50%` 以上，且计入丢弃已下载部分重新下载的成本后仍预计能节省至少 `25%` 剩余时间，则立即切换线路。对于没有前置测速结果的备用线路，保留「连续 `30 秒` 低于 `8 KiB/s` 且当前进度不足 `25%`」时换线的兜底规则；遇到连接超时、`20 秒` 无数据返回、响应文件大小不符或最终 SHA-256 校验不一致时，同样自动切往下一条线路。
3. **SourceForge 保底机制**：SourceForge 作为最终保底源，不参与下载前的并发抢速，仅在前面线路均失败时接管；版本元数据查询也按线路列表顺序依次尝试。

### SourceForge 镜像配置与同步流程

GitHub Release 公开后，可通过独立的 `Sync update mirrors` 工作流（`sync-update-mirrors.yml`）将完整运行包、增量补丁包和 `SHA256SUMS.txt` 同步至 SourceForge，所有二进制附件全部上传成功后才最后更新根目录的 `releases.json`（源码包 `*-source.zip` 与逐文件快照 `*-update.json` 仅保留在 GitHub）。同步中途失败时可单独重跑该工作流。

维护者在仓库启用 SourceForge 镜像的标准步骤：

1. 在 SourceForge 创建项目并登记上传专用 SSH 公钥，将项目标识填入 `build/update-mirrors.json` 的 `sourceforge_project` 字段（尚未开通镜像时保持为 `null`，工作流会自动跳过）。
2. 在 GitHub 仓库 Settings 中配置变量 `SOURCEFORGE_USERNAME`（保存上传用户名），并配置两个 Actions Secrets：`SOURCEFORGE_SSH_KEY`（SSH 私钥）与 `SOURCEFORGE_KNOWN_HOSTS`（核对过官方指纹的 `frs.sourceforge.net` 主机密钥）。
3. 首次启用时，先在本地或工作流运行 `python scripts/sync_update_mirrors.py sourceforge --tag v<当前版本>` 完成存量版本附件同步，核对公开可访问的 `releases.json` 与附件哈希无误后，再发布内嵌了新 `build/update-mirrors.json` 的新版客户端。托管端的历史旧版本目录可按需清理，只需保留当前活跃版本目录和根目录的 `releases.json`。

### Windows 原生灵动岛对照

Windows 正式构建使用 Rust 原生业务和调试灵动岛。Direct2D 连续绘制失败后降级为只读 GDI 摘要，截图保护失败时安全隐藏。

使用同一合成时钟交替运行纯账本和原生窗口，逐次核对可见检查点的四项指标。启动和恢复耗时包含进程通信，不能用于推断上屏延迟。空闲唤醒需另采 ETW。

```powershell
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --compare --seconds 8 --repeat 3 --out .build/island-compare
```

每轮的 `samples.json` 记录 Windows 版本、分阶段进程采样 samples 与账本核对 `ledger_checks`。`cpu_core_pct` 按单核计算，`switches_per_s` 是每秒上下文切换数。输出根目录的 `summary.json` 按模式汇总多轮结果，纯账本模式只保留账本核对。`--timeline` 单独分析已有时间线，不启动回放。
