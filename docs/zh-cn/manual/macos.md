# macOS（默认 MacGacha）

Obsyc 的 macOS 运行包使用原生 ARM64 客户端、Python Agent 和 ObsycFramework，通过 ScreenCaptureKit 截图与 CoreGraphics 输入控制 macOS 上运行的《星布谷地》游戏窗口。支持 macOS 14 及以上的 Apple Silicon 设备。

游戏窗口控制层与启动/关闭托管层已解耦：核心截图、OCR、钓鱼和巡逻任务适用于任意标题为「星布谷地」或「Petit Planet」的原生窗口；自动启动与关闭通过可插拔的托管接口（`agent/mac/host.py`）实现，当前默认采用 **MacGacha** 方案，并为未来的其他托管方案保留扩展位。

## 安装与配置

1. 安装 [MacGacha](https://github.com/deruta74/MacGacha)，并在 MacGacha 中安装《星布谷地》，先确认可以手动正常进入游戏。
2. 打开 `Obsyc-v*-macos-aarch64.dmg`，将 `Obsyc.app` 拖入应用程序目录。运行包已经包含 Python、ObsycFramework、视觉模型和原生依赖，无需另外安装 Python。
3. 选择「macOS 原生窗口」控制器后，连接设置下方会显示缺失权限。点击「授予权限」申请屏幕录制和辅助功能，并直接打开对应系统设置；单项按钮可跳转到另一权限页面。在系统设置中开启 Obsyc 后重启客户端；如果系统单独列出内置 Python，也允许该解释器使用相应权限。
4. 在全局设置「macOS 游戏托管方案」中确认已选择 **MacGacha**：
   - **MacGacha 应用路径**：默认 `/Applications/MacGacha.app`（也会尝试 `~/Applications/MacGacha.app`）。
   - **游戏 ID**：留空时自动识别 `~/Library/Application Support/MacGacha/Games/*/record.json` 中唯一的《星布谷地》记录（例如 `petit-planet-cn`）；存在多个区服记录时手动填写对应游戏 ID。
   - **MacGacha 数据目录**：留空默认使用 `~/Library/Application Support/MacGacha`。
5. 选择「macOS 原生窗口」控制器，连接标题为「星布谷地」或「Petit Planet」的游戏窗口。多个同名窗口需要先关闭多余窗口。
6. 在「启动游戏」任务中，MacGacha 模式下可将启动路径留空（默认通过 `macgacha://play/<游戏ID>` 直接唤起游戏），也可填写该协议链接或 MacGacha 生成的游戏快捷方式 `.app`。
7. 根据游戏画面选择 16:9 窗口或 16:10 全屏配置，先执行画面自检。窗口大小、Retina 缩放或画面比例不匹配时，任务会停止并给出提示。

「启动游戏」任务会等待游戏窗口出现并自动进入游戏；游戏热更新重建窗口后重新创建 Obsyc 会话。关闭游戏前先通过 `lsof` 校验目标窗口所属进程位于 MacGacha 游戏安装目录或数据目录内（排除 `MacGacha` 主程序与 `wineserver`），再优先点击窗口关闭按钮（`AXCloseButton`）或发送 `SIGTERM`，超时后按配置决定是否强退；无法确认归属时拒绝关闭。

## 扩展其他托管方案

如需在未来接入其他 macOS 游戏启动器或兼容层，无需改动核心截图、输入或任务调度代码，只需：

1. 在 `agent/mac/` 下新建模块，继承 `agent/mac/host.py` 的 `MacGameHost`，实现 `resolve`、`owns_pid`、`launch_game`、`close`（需要驱动独立启动器界面时将 `supports_launcher_ui = True` 并实现 `launcher_windows`）。
2. 调用 `register_provider("<provider_name>", CustomHost, option_key="<OptionKey>")` 并在 `agent/mac/host.py` 中注册加载。
3. 在 `options/MacOSHost.json` 的 `MacOSHost.cases` 中增加对应选项与子配置，覆盖 `Obsyc_MacOSHost.custom_action_param.provider`，并补充 `resource/i18n/{zh_cn,en_us}.json` 文案。

## 输入与数据

失焦默认暂停并释放按住的键与鼠标，切回游戏后继续。「自动切回」按间隔尝试重新聚焦；macOS 的「后台」模式按暂停处理。屏幕录制和全局输入不能提供 Windows 窗口消息式后台操作。Windows HDR 采集和 Windows 鼠标钩子不用于 macOS。

游戏键位仍按统一语义键或 Windows VK 配置，由原生输入边界转换成 macOS 键码。场景鼠标按下不会跳转光标；UI 点击和拖动按截图像素映射到窗口点坐标，拖动保持时序和最终释放。直接 Pipeline 输入使用 macOS 资源覆盖，走同一焦点保护。

资源、模型和运行时位于 `Obsyc.app/Contents/Resources/runtime`。配置、账号状态、钓鱼统计和日志位于 `~/Library/Application Support/MXU`，沿用旧原生客户端的数据目录。客户端启动 Agent 和「启动游戏」等独立子进程时通过 `OBSYC_DATA_DIR` 传递该目录。可独立运行的开发副本默认继续使用仓库内数据目录。

在设置中检查更新，发现新版后停止任务，点击「一键更新」。客户端会从 GitHub 下载官方 ARM64 DMG，核对 SHA-256、应用签名完整性和版本，退出后替换整个应用并重启。下载时可以取消，开始安装后请等待自动重启。请从可写的应用程序目录运行。若无法替换，请检查「隐私与安全性」中的「应用管理」权限。更新后可能需要重新授权屏幕录制和辅助功能。若无法更新，可手动下载 DMG 替换应用。配置保留在 `~/Library/Application Support/MXU`。

## 构建

需要 Apple Silicon Mac、Xcode Command Line Tools、Python 3.12+、项目锁定的 Node/pnpm 和 Rust。Windows 锁文件保持独立；macOS 下载输入和 SHA-256 在 `build/runtime.macos.lock.json`，Python 依赖见 `requirements.macos.lock`。

```sh
python3.12 scripts/release_macos.py prepare
cd client
pnpm install --frozen-lockfile
pnpm build:app
cd ..
python3.12 scripts/release_macos.py package
```

生成 `.app`、DMG、ZIP 和校验文件到 `artifacts/macos`。重新准备运行时或打包时选择新的 `--output`，避免覆盖非空目录。`verify --runtime PATH` 检查锁定版本、原生库、Agent 注册、OCR 资源和 ONNX CPU 推理，不连接游戏。客户端与游戏实测独立执行，不包含在上述构建验证中。

macOS 使用 headless OpenCV。锁定 wheel 与 ObsycFramework 都定义 Objective-C `CaptureDelegate`；构建过程将 wheel 中该类及对应符号等长改名为 `MPCaptureHelper`，重新签名并更新 wheel RECORD。原始下载保持不变，修改前后哈希写入 `runtime-manifest.json`；验证同时加载两套库并拒绝重复类警告。

默认包使用 ad-hoc 签名（`-`），适用于首次试跑与无证书 CI 构建；但 ad-hoc 签名按二进制哈希绑定 macOS TCC 权限，每次重编或升级替换 `.app` 后，都可能出现“系统设置已勾选但应用仍提示无权限”的情况：

- **本地开发调试**：建议在「钥匙串访问 → 证书助理 → 创建证书」中建立一份本地固定自签「代码签名」证书，并在打包时指定该证书：

```sh
OBSYC_SIGNING_IDENTITY="<证书名或 SHA-1 指纹>" OBSYC_SIGNING_SELF_SIGNED=1 \
  python3.12 scripts/release_macos.py package
```

  （也可直接传 `--identity "<证书名或 SHA-1 指纹>" --self-signed`。）首次从 ad-hoc 切换为固定自签证书后，若系统仍保留旧的无效权限记录，可先在系统设置中删掉旧的 Obsyc 条目（或执行 `tccutil reset ScreenCapture org.obsyc.desktop && tccutil reset Accessibility org.obsyc.desktop`）再重新授权。
- **CI 正式发版**：建议维护者在 GitHub Secrets 中配置并妥善保管一份项目专属的**固定自签代码签名证书**（`.p12`），在 CI 打包阶段同样传入 `--identity` 与 `--self-signed`（或对应环境变量），以在版本升级时尽量保持签名身份一致、减少用户权限失效。

脚本先签原生依赖和内置解释器，再签外层应用，验证签名后生成 DMG。

`Build macOS ARM64` 工作流支持独立手动构建和 `workflow_call`，输出相同的运行包。客户端测试暂不加入这个工作流。
