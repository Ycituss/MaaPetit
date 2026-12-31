# 本地构建与打包

本文说明 Obsyc 的本地开发调试入口、Windows/Linux 构建环境准备、`scripts/build.ps1` 打包动作、锁定依赖与许可证打包规则。GitHub Actions 自动发版、增量补丁生成与多线路镜像同步流程见 [测试、CI 与发布](testing-and-ci.md)。

## 本地开发调试（Windows / Linux 通用）

仓库采用标准工具链约定，**无需拷贝文件或解压便携包**：

```bash
# 1. 准备锁定 Python 3.12 环境（.venv/ 内含 editable 源码与 ObsycFramework 动态库）
uv sync

# 2. 安装前端依赖并启动 Tauri 热重载开发模式
cd client
pnpm install --frozen-lockfile
pnpm run dev:app
```

- `debug` 构建会自动定位仓库根目录，并在缺少 `obsycfw/` 与 `python/` 时按约定回退到 `.venv/` 中的 `obsyc/bin` 与 Python 解释器。
- 修改 `src/obsyc/` 下的 Python 代码无需重启桌面端（任务停止后重跑即生效）；前端走 Vite HMR；Rust 修改自动增量重编重启。
- Windows 下若《星布谷地》以管理员权限运行，请从管理员终端（或 `sudo pnpm run dev:app`）启动以获取截屏与输入权限。
- 离线验证：Python `uv run --frozen ty check` 与 `uv run --frozen pytest` · 前端 `cd client && pnpm test` · Rust `cargo test --manifest-path client/src-tauri/Cargo.toml --lib` · 清单校验 `uv run --no-project python scripts/release.py check`。

### 无头模式

在 `client/` 下运行 `pnpm run dev:daemon`，会一并启动 Vite 和 Rust 守护进程。打开终端打印的 Obsyc Web 地址，输入一次性配对码。可信局域网内可使用 `pnpm run dev:daemon --allow-lan`。修改 Rust 后需要重新启动命令。

桌面端和守护进程默认共用仓库根目录下的数据。切换前先退出当前宿主。若桌面开发版已经启动了 Vite，可在 `client/src-tauri/` 下运行 `cargo run -p obsyc-daemon -- --port 12702 --data-dir <独立数据目录>` 复用同一个 Vite 服务。

## 构建环境要求

- **操作系统**：Windows 10 / 11 x64。
- **Node.js**：固定为 **`24.13.0`**，版本记录在根目录 `.node-version` 中（`scripts/build.ps1 -Action Package` 会在编译前严格比对 `node --version`；`-Action Build` 本地编译仅发出警告）。
- **pnpm**：固定为 **`10.28.0`**，由 `client/package.json` 的 `packageManager` 字段（含 SHA-512 校验串）锁定。CI 使用官方 `pnpm/action-setup`，本地安装 `pnpm`（或运行一次 `corepack enable pnpm`）后会自动按 `packageManager` 使用锁定版本；前端依赖安装强制启用 `--frozen-lockfile`（冻结 `client/pnpm-lock.yaml`）。
- **Rust**：固定为 **`1.99.0`**，由根目录 `rust-toolchain.toml` 锁定（`rustup` 会自动切换至该版本）。安装 Rust 时须选择 `x86_64-pc-windows-msvc` 工具链；构建桌面端时强制使用 `Cargo.lock` 与 `--locked`。
- **C++ 编译工具链**：Visual Studio 2022 或 Visual Studio Build Tools 2022，勾选「使用 C++ 的桌面开发」工作负载及 Windows 10/11 SDK。
- **Python 与 uv**：推荐安装 [uv](https://docs.astral.sh/uv/)（自动按 `.python-version` 准备 CPython **`3.12.10`** 并按 `uv.lock` 安装锁定依赖；组装运行包时由 `scripts/release.py` 调用 `uv` 安装 wheels）；打包产出的便携运行包自带独立下载的嵌入式 Python **`3.12.10`**。
- **终端与网络**：PowerShell（推荐使用 PowerShell 7 `pwsh`，也兼容系统自带的 `powershell`），并具备访问 `registry.npmjs.org`、`crates.io`、`files.pythonhosted.org`、`www.python.org` 与 `github.com` 的网络连接。

> [!TIP]
> HDR 截图模块的 `hdr_tonemap.hlsl`（`cs_5_0`）采用运行时通过 `libloading` 动态加载系统 `d3dcompiler_47.dll` 编译的方案，零新增 Rust crate，构建主机无需额外配置离线 `fxc.exe` 路径。

## Linux 开发与运行（实验性）

Linux 支持桌面客户端（Tauri 2 + WebKitGTK）、Linux 控制器连接与 Python Agent 任务执行；Linux 便携包由独立工作流构建，不使用 Windows 的 `scripts/build.ps1`。

### 系统依赖

构建期系统依赖（Tauri / WebKitGTK）：

Fedora：

```bash
sudo dnf install webkit2gtk4.1-devel gtk3-devel libappindicator-gtk3-devel \
  librsvg2-devel openssl-devel libsoup3-devel \
  pkgconf-pkg-config gcc gcc-c++ make perl
```

Debian/Ubuntu：

```bash
sudo apt install libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev \
  libssl-dev libsoup-3.0-dev build-essential pkg-config
```

Arch：

```bash
sudo pacman -S webkit2gtk-4.1 libappindicator-gtk3 librsvg openssl libsoup3 base-devel
```

制作 Linux 便携包需要 GNU `binutils` 提供的 `strip`。`scripts/package_linux.py package` 会在生成完整性清单前，用 `strip --strip-debug` 移除打包目录中 `Obsyc` 和 `obsycd` 的调试信息。Cargo 原始产物保留调试信息，可用于排查问题。

运行期依赖与工具：

- **Linux 控制器系统库**：PipeWire（`libpipewire-0.3`）、`libei`（Gamescope 输入）与 `dbus`（`xdg-desktop-portal` ScreenCast）；若使用 `Portal + UInput` 模式，当前用户还需具备 `/dev/uinput` 读写权限。
- **Rust**：`1.99.0`（由根目录 `rust-toolchain.toml` 锁定；首次执行 `cargo` 时会按文件中的 `targets` 额外安装 Windows target，属正常现象）。
- **Node.js / pnpm**：Node.js `24.13.0`（`.node-version`）与 pnpm `10.28.0`（`client/package.json` 的 `packageManager`）；其他 Node 版本可用于本地调试，发版构建必须使用锁定版本。
- **Python 运行环境（推荐 `uv`）**：在仓库根目录运行 `uv sync`（按 `.python-version` `3.12.10` 与 `uv.lock` 创建 `.venv/`，同时包含锁定版 `obsycfw` 动态库与 editable `obsyc` 包）。

### 命令

```bash
# 1. 准备 Python 3.12 运行环境（创建 .venv/）
uv sync

# 2. 启动 Tauri 开发模式（Vite HMR + Rust debug + .venv 自动回退）
cd client
pnpm install --frozen-lockfile
pnpm run dev:app
```

如需构建脱离 Vite 的独立 debug 或 release 客户端二进制：

```bash
cd client
pnpm exec tauri build --no-bundle --debug -- --locked   # debug: client/src-tauri/target/debug/mxu
pnpm run build:app                                      # release: client/src-tauri/target/release/mxu
```

### 已知限制与排错

- `启动游戏` 与 `关闭游戏` 仅面向 Windows 端，在 Linux 任务列表中保持隐藏。
- 调试信息悬浮窗仅支持 Windows；Linux 端不显示设置入口，也不会创建悬浮窗窗口。
- GNOME 默认不显示托盘图标时，安装并启用 AppIndicator/KStatusNotifierItem 扩展；托盘初始化失败只记录日志，不影响主窗口。
- Wayland 下若 WebKitGTK 出现空白窗口，可用 `WEBKIT_DISABLE_DMABUF_RENDERER=1 pnpm run dev:app` 重试。
- 只运行 `cargo build --release` 或 `cargo build` 得到的是仍指向 Vite dev server 的调试版前端（窗口里显示 `Could not connect to localhost:1420`）；需要独立运行时请使用 `tauri build --no-bundle --debug` 或 `pnpm run build:app`。
- 若系统 OpenSSL 为 4.x（如 Fedora 45+）而 `cargo check` 在 `openssl-sys`（经 `native-tls` 引入）的 build script 中止，通常是本地 `Cargo.lock` 落后：执行 `cargo update -p openssl --precise 0.10.82` 后重试。当前锁定的 `openssl 0.10.82` / `openssl-sys 0.9.118` 已支持 OpenSSL 4.x，OpenSSL 3.x 与 4.x 发行版均可直接构建。
- **新版界面（#297）的 Linux 实机走查记录**（2026-12-11，Fedora 45 / GNOME Shell 51.1 / Wayland / WebKitGTK 2.54.3 / 3072×1920 @2x）：
  - 已验证：`:has()`、`color-mix()`、`backdrop-filter`、`@container`、`dvh`、`light-dark()`、`oklch()`、`accent-color`、`scrollbar-width` 全部可用；系统深色模式（`gsettings color-scheme prefer-dark`）能被 WebKit 正确感知；中文字形正常无豆腐块；850 / 1024 / 1280 三档窗口宽度均无横向溢出（`scrollWidth == innerWidth`）；原生标题栏下 `--mp-titlebar-height` 恒为 0，引导页与遮罩层对齐正确。
  - **未覆盖**：X11 会话未实测；托盘图标在未装 AppIndicator 扩展的 GNOME 上是否可见未实测；真机 Portal 屏幕捕获授权弹窗未实测。
- **Linux 便携包与更新**：`build-windows.yml` 发布成功后自动调用 `build-linux.yml`，将同一提交构建的 `Obsyc-*-linux-x86_64.tar.gz` 附加到该 GitHub Release。解压后运行 `./Obsyc.sh`。客户端的「检查更新」仍只比对版本，不提供下载或安装入口（见 `client/src/services/updateService.ts` 的 `platformHasInstallableUpdate()`）。
- **Wayland 下全局快捷键不可靠**：`tauri-plugin-global-shortcut` 的 Linux 实现是 X11 `XGrabKey`，抓不到 Wayland 原生窗口的按键，注册会「成功」但按下去没反应。后端启动时会把会话类型注入 `window.__OBSYC_SESSION__`，设置页据此在 Wayland 会话下给出提示，建议改用应用内按钮或托盘菜单。鼠标侧键/中键仅 Windows 可用（`set_mouse_hotkeys` 整体在 `#[cfg(windows)]` 内）。
- 控制器选型、Flatpak 启动器配合 Gamescope 包装以及 Portal 权限排错见[连接、画面与 HDR](../manual/connection.md#linuxgnome-wayland连接与验证)与[常见问题与排障](../manual/faq.md#linuxgnome-wayland常见问题)。

## 使用 `scripts/build.ps1` 构建

所有构建操作均在仓库根目录通过 `scripts/build.ps1` 驱动。

### 动作与参数总览

| 参数 | 可选值 / 默认值 | 用途 |
| --- | --- | --- |
| `-Action` | `Package`（默认）、`Check`、`Runtime`、`Build` | 指定要执行的构建阶段 |
| `-ClientCache` | 默认空字符串 | `Package` 模式下若指定预编译客户端缓存目录且校验通过，则跳过前端与 Rust 编译直接组装运行包 |
| `-SaveClientCache` | 默认空字符串 | `Package` 编译成功后将桌面客户端二进制与许可证元数据写入指定缓存目录 |
| `-PnpmStore` | 默认空字符串 | 覆盖 `pnpm install --store-dir` 路径（相对路径基于仓库根目录解析） |

### 1. 从干净源码完整打包（`-Action Package`）

在仓库根目录运行：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Package
```

脚本按顺序执行以下步骤：

1. 验证主机 Python 版本 `>= 3.11`，调用 `python scripts/release.py check` 核对源码清单、三端版本号、JSON/Python 语法与 OCR 模型 SHA-256。
2. 核对 Node.js `v24.13.0` 与 pnpm `10.28.0`，在 `client/` 下执行 `pnpm install --frozen-lockfile` 与 `pnpm build:app`（调用 `tauri build --no-bundle -- --locked`）。
3. 按 `build/runtime.lock.json` 从锁定地址下载嵌入式 Python `3.12.10`（核对 SHA-256，缓存在 `.build/downloads/`），再通过 `uv export --frozen --no-default-groups` 与 `uv pip install --target --require-hashes` 安装锁定 Windows x64 Python wheels，并将 `obsycfw` / `ObsycAgentBinary` wheel 中的原生库直接移至 `obsycfw/`。
4. 在临时 staging 目录组装运行环境，在真实内嵌 Python 下执行 Agent 模块导入与 ObsycFramework 资源加载自检（`verify-runtime`），收集第三方依赖许可证，打包完成后自动清理 staging 目录。
5. 在 `artifacts/` 下产出运行包、源码包、可选传统安装包与校验清单：
   - `artifacts/Obsyc-v<interface版本>-win-x86_64.zip`：开箱即用的 Windows x64 便携运行包。
   - `artifacts/Obsyc-v<interface版本>-win-x86_64-setup.exe`：NSIS 3 传统安装向导（编译器可用时）。
   - `artifacts/Obsyc-v<interface版本>-source.zip`：对应版本的完整公开源码与构建脚本包。
   - `artifacts/Obsyc-v<interface版本>-SHA256SUMS.txt`：上述产物的 SHA-256 校验清单。

### 2. 仅校验源码与清单（`-Action Check`）

```powershell
python scripts/release.py check
# 或通过构建脚本调用：
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Check
```

用于提交前快速核对锁文件一致性、版本号、JSON 格式与 Python 编译语法，不下载依赖也不启动编译。

### 3. 仅准备并验证运行环境（`-Action Runtime`）

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Runtime
```

跳过 Node.js 与 Rust 客户端编译，仅下载展开 `.build/runtime/`（重建前自动清空旧目录）并执行 Python Agent 导入与 ObsycFramework 资源加载验证，适合单独调试 Python 依赖或流水线资源问题。

### 4. 仅编译桌面客户端（`-Action Build`）

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Build
```

完成源码检查后编译前端（产物位于 `client/dist/`）与 Rust Tauri 可执行文件（产物位于 `client/src-tauri/target/release/mxu.exe`），不下载 Python 运行时也不生成压缩包。

## 版本号与目录隔离规范

- **双轨版本号**：应用项目版本定义在根目录 `interface.json` 的 `version` 字段（如 `0.1.19-beta.1`）；桌面客户端二进制版本定义在 `client/package.json`、`client/src-tauri/Cargo.toml` 和 `client/src-tauri/tauri.conf.json` 三处（如 `2.7.1-obsyc.17`），三个客户端文件中的版本号必须完全一致。
- **构建缓存与临时目录**：`.build/` 与 `artifacts/` 均已列入 `.gitignore`。`scripts/release.py` 强制限制所有构建输出路径必须位于 `.build/` 或 `artifacts/` 的子目录内，防止污染源码树；打包阶段的临时 staging 目录会在结束后自动清理。

## 运行时依赖锁与模型锁

### Python 与 ObsycFramework 锁定（`build/runtime.lock.json` 与 `uv.lock`）

`build/runtime.lock.json` 仅记录非 PyPI 的 Windows x64 嵌入式 CPython 压缩包的 SHA-256 校验值（版本号与下载地址由 `.python-version` 推导）：

- CPython 嵌入式包（`python_embed_sha256`）：按 `.python-version` 推导 `python-{version}-embed-amd64.zip`

根目录 `pyproject.toml` 与 `uv.lock` 作为全部 Python 依赖及 ObsycFramework 原生动态库的单一真源（`[project].dependencies` 仅包含以下运行时依赖，`pillow` 等发版/开发辅助依赖隔离在 `[dependency-groups]` 中，不会进入运行包）：

- `obsycfw==5.14.2`、`obsycagentbinary==1.0.1`、`numpy==1.26.4`、`opencv-python==4.10.0.84`

`scripts/release.py`（Windows）与 `scripts/package_linux.py`（Linux）在打包时执行 `uv export --frozen --no-default-groups` 并通过 `uv pip install --target --require-hashes --only-binary :all:` 安装锁定 wheel 与本地 `obsyc` 包，随后将 `site-packages/obsyc/bin` 与 `ObsycAgentBinary` 直接移至运行包根目录的 `obsycfw/`（零重复下载、零重复副本）。升级 `obsycfw` 等依赖只需更新 `pyproject.toml` 并执行 `uv lock`；仅升级嵌入式 CPython 版本时需同步更新 `.python-version` 与 `build/runtime.lock.json`。

### OCR 模型锁定（`build/resource-models.lock.json`）

`resource/model/ocr/` 下的 PP-OCRv6 small 模型（`det.onnx`、`rec.onnx`）与字符字典（`keys.txt`）取自 `ObsycCommonAssets`，由 `build/resource-models.lock.json` 锁定精确字节大小和 SHA-256。更换或微调 OCR 模型时，须同步更新 `build/resource-models.lock.json` 的来源、大小、哈希值以及根目录 `THIRD_PARTY_NOTICES.md`。

### 内置模型转换与校验（`scripts/optimize_onnx_models.py`）

`resource/model/` 下的 6 个 ONNX 模型统一使用 Opset >= 13 与 FP16-B 权重存储（FP16 权重 + 图内 `Cast(to=FLOAT)`，计算与输入输出保持 FP32）。更换或重新导出模型后，在仓库根目录执行：

```bash
uv sync
uv run python scripts/optimize_onnx_models.py --in-place --update-lock
uv run python scripts/optimize_onnx_models.py --check
```

`--check` 校验 Opset、FP32 输入输出、`Conv.kernel_shape`、FP16-B 的 `Cast` 完整性以及转换幂等性；全部 `PASS` 后再提交模型与 `build/resource-models.lock.json`。`--validate-runtime` 需要当前环境存在可用的 ONNX Runtime 或 `cv2.dnn` 后端，否则判定失败。

## 完整性清单与签名（integrity-manifest）

正式打包（scripts/release.py、scripts/release_macos.py、scripts/package_linux.py）会在 staging 目录生成 integrity-manifest.json，记录 Tier 1（启动与跑任务前必算 SHA-256 的核心文件）、Tier 2（其余静态出厂文件）以及防注入的 watched_dirs，随后用 Ed25519 私钥签出 integrity-manifest.sig。客户端离线验签，只提示、不阻断启动或任务。

- 签名需要 OpenSSL 3：脚本依次尝试 OPENSSL_BIN、openssl、/opt/homebrew/opt/openssl@3/bin/openssl 等路径；macOS 自带的 LibreSSL 不支持 Ed25519 的 pkeyutl -rawin。
- 首次发版前生成一次密钥对：openssl genpkey -algorithm ED25519 -out integrity_private.pem，再从 openssl pkey -in integrity_private.pem -pubout -outform DER 的输出取最后 32 字节公钥，填入 client/src-tauri/crates/obsyc-core/src/integrity.rs 的公钥常量；私钥全文存入 GitHub Actions Secret INTEGRITY_SIGNING_KEY。
- 未配置 secret 时打包脚本跳过签名并打印警告，构建不会失败；公钥仍为全 0 占位时，客户端会把发布包判为 unofficial_build。上游仓库正式发版工作流已默认启用 OBSYC_REQUIRE_INTEGRITY_SIGNATURE=1，缺签名会直接失败（本地或 fork 构建未设置时跳过签名并告警）。
- 校验覆盖清单内文件与 watched_dirs：tasks/、options/、resource/pipeline/、resource/platforms/、obsyc/、dist/ 为递归扫描，python/ 与 site-packages/ 仅非递归扫描启动/路径钩子；config/、cache/、logs/、debug/、debug_exports/、assets/、exports/ 等运行时目录不参与。复制嵌入式 runtime 时会剔除 .pyc 缓存；staging 中已存在的裸 .pyc/.pyo 仍会纳入清单与校验，校验仅忽略 __pycache__/ 与 .pdb。清单绑定 platform 与 client_version，本地离线校验无法识别同 client_version 回滚到旧官方包。
- 签名自检与边界：配置 INTEGRITY_SIGNING_KEY 时，打包脚本会派生公钥并与 integrity.rs 中的 OFFICIAL_PUBLIC_KEY 比对，全 0 占位或不匹配时直接中止构建；Windows 的 Uninstall.exe 列入忽略名单，macOS 的 Contents/MacOS/Obsyc 位于 Contents/Resources/runtime 之外，由 Apple Bundle codesign 与公证覆盖。
- 本地调试构建（debug_assertions）显示 dev_build，不参与官方签名判定。

## 许可证收集与目标机器环境

- **许可证自动归档**：打包脚本在生成运行包时，会完整保留嵌入式 Python 及各 wheel 自带的 `*.dist-info` 许可文件、ObsycFramework SDK 许可证、`licenses/` 目录与 `THIRD_PARTY_NOTICES.md`，并自动扫描已安装的前端 npm 包以及本次构建用到的 Rust crates 许可文件，统一写入运行包的 `licenses/dependencies/` 目录及清单文件。
- **目标系统运行库**：桌面端复用 Windows 系统已安装的 Microsoft Edge WebView2 运行时（缺失时客户端启动会引导下载），并要求用户系统具备 Microsoft Visual C++ 2015-2022 Redistributable (x64)。`verify-runtime` 仅在构建机核对模块导入与资源加载，正式发版前仍应在干净的 Windows x64 环境中完成启动、连接和游戏内实机任务验收。

## 源码公开范围与开源许可

源码包（`*-source.zip`）完整收录 `src/`、`ai/`、`client/`、`resource/`、`tasks/`、`options/`、`docs/`、`build/`、`scripts/`、`tests/`、`licenses/`、`.github/` 目录，以及根目录 `interface.json`、版本锁定文件、构建配置、说明文档和许可证文件。

- 运行 `python scripts/release.py check` 或打包流程时，脚本会自动排除 `node_modules`、`target`、`dist`、`__pycache__` 等生成物，并按 `LOCAL_HELPER_PATTERNS` 过滤开发者个人本地 AI 工具目录或临时规则文件（公开给用户使用的 `ai/` 目录除外），在 `.build/source-files.txt` 输出最终纳入校验和公开的文件列表供核对。
- Obsyc 自身源码采用 **AGPL-3.0-only** 许可证发布，全文见仓库根目录 `LICENSE`，上游框架（MXU、ObsycFramework 等）许可原文保存在 `licenses/`。游戏相关视觉素材与 PP-OCRv6 模型的许可独立于代码许可证，详见 `THIRD_PARTY_NOTICES.md`。

## NSIS 3 传统安装包与静默更新

`./scripts/build.ps1 -Action Package -InstallerMode Required` 要求 NSIS 3，`Auto`（默认）在编译器可用时生成安装器，不可用时明确跳过；`Skip` 仅构建 ZIP。对应 Python 参数为 `python scripts/release.py package --installer auto|required|skip`。

> 卸载使用安装时生成的静态文件白名单。软件内 ZIP 或增量更新新增的文件可能在卸载后残留，这是为避免误删用户文件的安全取舍。

已有 ZIP 或干净 staged 目录可单独编包：`python scripts/release.py installer --input artifacts/Obsyc-v<版本>-win-x86_64.zip`。编译器按 `OBSYC_MAKENSIS`、PATH、`NSISDIR`、Program Files 与 `.build/nsis/*/makensis.exe` 查找，脚本不会安装全局软件。GitHub Actions Windows 2022 使用 `Auto`：找到 NSIS 时记录版本并构建安装器，未找到时跳过可选安装器；发布时安装器一并进入 SHA256SUMS 校验。

安装器使用每用户权限，默认目录为 `%LOCALAPPDATA%\Programs\Obsyc`；拒绝磁盘根目录、Temp、Program Files 与 Windows 目录。覆盖升级保留 `config/`、`cache/`、`logs/`、`debug/`、`debug_exports/`，卸载默认也保留这些目录与系统凭据（静默 `/S` 不删除用户数据与系统凭据、绝不触发 UAC，仍会清理指向当前安装目录的旧版注册表启动项，在非管理员权限下则跳过自启动计划任务清理）。所有交互式卸载（无论是否选择删除数据）都会清理指向当前安装目录的自启动计划任务（必要时触发 UAC）与旧版注册表启动项；仅当选择删除数据时才会移除上述运行期目录，且仅当卸载的是已注册主安装实例时才会一并清理对应项目的系统凭据与配置加密主密钥。安装前须关闭 Obsyc；安装向导支持简体中文与英文。

启动时检查更新，之后每 6 小时检查一次。恢复网络、切回窗口时仅在到期后补查，也可随时手动检查。更新下载完成后，客户端会在空闲时自动安装并重启。软件内更新始终优先 ZIP/增量补丁，不能把 setup.exe 当成补丁。升级后交互启动显示本次更新日志；首次安装与无人值守自启动不会弹出。
