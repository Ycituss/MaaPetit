# Build & Packaging

This guide covers setting up a Windows x64 build machine, compiling the Tauri desktop client, assembling the locked Python + ObsycFramework runtime, and syncing binaries locally.

## Build Environment Requirements

- **Operating System**: Windows 10 or Windows 11 x64.
- **Node.js**: `24.13.0` (pinned in `.node-version`; `scripts/build.ps1 -Action Package` aborts on version mismatch, while `-Action Build` warns and continues).
- **pnpm**: `10.28.0` (pinned in `client/package.json` under `packageManager`). CI uses `pnpm/action-setup`; locally, install `pnpm` (or run `corepack enable pnpm` once) and pnpm automatically selects the pinned version. Frontend installs run with `--frozen-lockfile` against `client/pnpm-lock.yaml`.
- **Rust**: `1.99.0` on the `x86_64-pc-windows-msvc` toolchain (pinned in `rust-toolchain.toml`, selected automatically by `rustup`). Cargo builds use `client/src-tauri/Cargo.lock` with `--locked`.
- **Visual Studio C++ Tools**: Visual Studio 2022 or Build Tools for Visual Studio 2022 with the **Desktop development with C++** workload and Windows 10/11 SDK installed.
  - Note: The HDR D3D11 Compute Shader (`client/src-tauri/crates/system/hdr/src/hdr_tonemap.hlsl`, `cs_5_0`) is compiled at runtime by dynamically loading Windows' built-in `d3dcompiler_47.dll`. Build hosts do **not** need external `fxc.exe` or `dxc.exe` binaries on `PATH`, and no shader-compiler crates are added to `Cargo.lock`.
- **Python & uv**: [uv](https://docs.astral.sh/uv/) (automatically provisions CPython `3.12.10` from `.python-version` and installs locked wheels from `uv.lock`), or Python `>= 3.11` with `uv` on `PATH` when assembling runtimes. The packaged release embeds standalone CPython `3.12.10`.
- **Shell & Network**: PowerShell (`pwsh` 7+ or Windows PowerShell) and HTTPS access to `npmjs.org`, `crates.io`, `pypi.org` (`files.pythonhosted.org`), `python.org`, and `github.com`.

## Headless development

From `client/`, run `pnpm run dev:daemon` to start both Vite and the Rust daemon. Open the printed Obsyc Web URL and enter the one-time code. Use `pnpm run dev:daemon --allow-lan` only on a trusted network. Restart the command after Rust changes.

The development hosts share the repository data directory by default. Stop the current host before switching. To reuse a running desktop development server, run `cargo run -p obsyc-daemon -- --port 12702 --data-dir <separate-directory>` from `client/src-tauri/`.

## Linux Development & Runtime (Experimental)

Linux supports compiling and running the Tauri 2 (`WebKitGTK`) desktop client, connecting Linux controllers, and executing Python Agent tasks. The release workflow packages Linux separately from the Windows build script.

### System dependencies

Build-time dependencies (Tauri / WebKitGTK):

Fedora:

```bash
sudo dnf install webkit2gtk4.1-devel gtk3-devel libappindicator-gtk3-devel \
  librsvg2-devel openssl-devel libsoup3-devel \
  pkgconf-pkg-config gcc gcc-c++ make perl
```

Debian/Ubuntu:

```bash
sudo apt install libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev \
  libssl-dev libsoup-3.0-dev build-essential pkg-config
```

Arch:

```bash
sudo pacman -S webkit2gtk-4.1 libappindicator-gtk3 librsvg openssl libsoup3 base-devel
```

Packaging the portable Linux build requires `strip` from GNU `binutils`. Before generating the integrity manifest, `scripts/package_linux.py package` runs `strip --strip-debug` on the staged copies of `Obsyc` and `obsycd`. The original Cargo binaries retain their debug information for troubleshooting.

Runtime dependencies and tools:

- **Linux controller libraries**: PipeWire (`libpipewire-0.3`), `libei` (Gamescope input), and `dbus` (`xdg-desktop-portal` ScreenCast). For `Portal + UInput`, the current user also needs read/write access to `/dev/uinput`.
- **Rust**: `1.99.0` pinned by root `rust-toolchain.toml`; the first `cargo` invocation also installs the Windows target listed under `targets`, which is expected.
- **Node.js / pnpm**: Node.js `24.13.0` (`.node-version`) and pnpm `10.28.0` (`packageManager` in `client/package.json`); other Node versions work for local debugging, but release builds must use the pinned version.
- **Python runtime (recommended: `uv`)**: Run `uv sync` at the repository root to create `.venv/` with CPython `3.12.10` (`.python-version`), locked `obsycfw` libraries, and editable `obsyc`.

### Commands

```bash
# 1. Provision Python 3.12 runtime (.venv/)
uv sync

# 2. Launch Tauri dev mode (Vite HMR + Rust debug + automatic .venv fallback)
cd client
pnpm install --frozen-lockfile
pnpm run dev:app
```

To compile a standalone binary without the Vite dev server:

```bash
cd client
pnpm exec tauri build --no-bundle --debug -- --locked   # debug: client/src-tauri/target/debug/mxu
pnpm run build:app                                      # release: client/src-tauri/target/release/mxu
```

### Known limitations and troubleshooting

- `Start Game` and `Close Game` remain Windows-only and are hidden in Linux task lists.
- The debug HUD overlay is Windows-only; Linux hides its settings entry and never creates the overlay window.
- GNOME hides tray icons by default; install and enable the AppIndicator/KStatusNotifierItem extension. A failed tray init is only logged and does not affect the main window.
- If WebKitGTK shows a blank window under Wayland, retry with `WEBKIT_DISABLE_DMABUF_RENDERER=1 pnpm run dev:app`.
- A bare `cargo build --release` or `cargo build` still points the webview at the Vite dev server (the window shows `Could not connect to localhost:1420`); use `tauri build --no-bundle --debug` or `pnpm run build:app` for standalone binaries.
- If `cargo check` aborts inside `openssl-sys`'s (pulled in through `native-tls`) build script with OpenSSL 4.x installed (e.g. Fedora 45+), your local `Cargo.lock` is likely behind: run `cargo update -p openssl --precise 0.10.82` and retry. The pinned `openssl 0.10.82` / `openssl-sys 0.9.118` supports OpenSSL 4.x, so both OpenSSL 3.x and 4.x distributions build directly.
- **Linux walkthrough for the redesigned UI (#297)** (2026-12-11, Fedora 45 / GNOME Shell 51.1 / Wayland / WebKitGTK 2.54.3 / 3072×1920 @2x):
  - Verified: `:has()`, `color-mix()`, `backdrop-filter`, `@container`, `dvh`, `light-dark()`, `oklch()`, `accent-color`, `scrollbar-width` all supported; the system dark mode (`gsettings color-scheme prefer-dark`) is picked up by WebKit; CJK glyphs render correctly with no tofu; 850 / 1024 / 1280 window widths show no horizontal overflow (`scrollWidth == innerWidth`); with native decorations `--mp-titlebar-height` stays 0 so onboarding and overlay layers align correctly.
  - **Not covered**: X11 sessions untested; tray icon visibility on GNOME without the AppIndicator extension untested; the real Portal screen-capture consent dialog untested.
- **Linux packages and updates**: After publication, `build-windows.yml` automatically calls `build-linux.yml` to attach `Obsyc-*-linux-x86_64.tar.gz` from the same commit to that GitHub Release. Extract it and run `./Obsyc.sh`. In-app update checks still compare versions only; `platformHasInstallableUpdate()` in `client/src/services/updateService.ts` keeps download and installation disabled.
- **Global shortcuts are unreliable under Wayland**: the Linux backend of `tauri-plugin-global-shortcut` is an X11 `XGrabKey`, which cannot see Wayland-native windows, registration “succeeds” while nothing fires. The backend injects the session type into `window.__OBSYC_SESSION__` and the settings page warns accordingly, pointing at in-app buttons or the tray menu. Mouse side/middle buttons are Windows-only (`set_mouse_hotkeys` is entirely inside `#[cfg(windows)]`).
- For controller selection, wrapping Flatpak launchers in host `gamescope`, and Portal permissions, see [Connection, Display & HDR](../manual/connection.md#linux-gnome-wayland-connection--verification) and [FAQ & Troubleshooting](../manual/faq.md#linux-gnome-wayland-troubleshooting).

## Local Development (Windows & Linux)

Run directly against the repository checkout and `.venv` with zero manual file copying:

```bash
uv sync
cd client
pnpm install --frozen-lockfile
pnpm run dev:app
```

Debug builds resolve the repository root automatically and fall back to `.venv/` for both ObsycFramework libraries (`obsyc/bin`) and the Python interpreter. On Windows, run from an elevated shell (or `sudo pnpm run dev:app`) if the game itself runs elevated.

## Building From a Clean Checkout

Run `scripts/build.ps1` from the repository root:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Package
```

`Package` is the default `-Action`. It executes the full pipeline in order:

1. Verifies host Python `>= 3.11` and runs `python scripts/release.py check` (lockfiles, three-file client version parity, OCR model byte sizes and SHA-256 hashes, `interface.json` imports/locales, JSON syntax, Python `compile()` syntax, and GitHub `< 100 MiB` file limit).
2. Verifies Node `v24.13.0` and `pnpm@10.28.0`, runs `pnpm install --frozen-lockfile`, and compiles the frontend (`client/dist`) plus Tauri release executable (`client/src-tauri/target/release/mxu.exe`) via `pnpm build:app`.
3. Downloads CPython `3.12.10` into `.build/downloads/` (SHA-256 verified against `build/runtime.lock.json`), installs the locked Windows x64 wheels via `uv export --frozen --no-default-groups` + `uv pip install --target --require-hashes`, and moves ObsycFramework native libraries and `ObsycAgentBinary` directly from the installed wheels into `obsycfw/`.
4. Assembles a clean runtime staging tree, generates `obsycfw/integrity.json`, collects third-party npm and Cargo dependency licenses, and runs two isolated embedded-Python verification subprocesses (ObsycFramework CPU bundle load + `agent/main.py` custom action/recognition registration).
5. Emits release archives, optional installer and checksums under `artifacts/` (where `{version}` comes from `interface.json`):
   - `artifacts/Obsyc-v{version}-win-x86_64.zip`: portable Windows x64 runtime package.
   - `artifacts/Obsyc-v{version}-source.zip`: corresponding public source tree and build scripts.
   - `artifacts/Obsyc-v{version}-SHA256SUMS.txt`: SHA-256 checksums for the archives above.

## Partial Build Actions

`scripts/build.ps1` accepts four `-Action` values plus optional parameters:

| Command | What It Runs |
| --- | --- |
| `python scripts/release.py check` (or `-Action Check`) | Fast static check of manifests, lockfiles, three client versions, OCR hashes, JSON, and Python syntax |
| `pwsh -NoProfile -File scripts/build.ps1 -Action Runtime` | Prepares and verifies a standalone runtime under `.build/runtime/` (cleaned before rebuild) without compiling the Rust/React client |
| `pwsh -NoProfile -File scripts/build.ps1 -Action Build` | Compiles `client/dist` and `client/src-tauri/target/release/mxu.exe` without assembling release zip archives |
| `pwsh -NoProfile -File scripts/build.ps1 -Action Package` | Full client build + runtime assembly + `artifacts/` zip and checksum packaging |

Optional parameters on `scripts/build.ps1`:

- `-ClientCache <dir>` and `-SaveClientCache <dir>`: reuse or save prebuilt desktop client outputs (`mxu.exe` + `licenses/dependencies/` + `meta.json`) when `client/`, `.node-version`, `rust-toolchain.toml`, and compile-time embedded inputs have not changed.
- `-PnpmStore <dir>`: override pnpm's content-addressable store directory.

### Version Alignment Rules

- **Application & resource version**: `version` in `interface.json`.
- **Desktop client version**: declared in `client/package.json`, `client/src-tauri/Cargo.toml`, and `client/src-tauri/tauri.conf.json`. All three files must carry the exact same version string or `scripts/release.py check` fails immediately.

## Locked Runtime Dependencies & Models

### `build/runtime.lock.json` & `uv.lock`

`build/runtime.lock.json` stores only the SHA-256 digest for the non-PyPI Windows x64 embedded CPython archive (version and URL are derived from `.python-version`):

- **Embedded CPython** (`python_embed_sha256`): `python-{version}-embed-amd64.zip` from `.python-version`, configured with `python312._pth` enabling `Lib/site-packages` and `import site`.

`pyproject.toml` and `uv.lock` are the single source of truth for Python dependencies and ObsycFramework native libraries (runtime packages under `[project].dependencies`; release/dev tools such as `pillow` stay isolated in `[dependency-groups]` and never enter the shipped runtime):

- `obsycfw==5.14.2` (`obsyc/bin/` native libraries moved directly into `obsycfw/`)
- `obsycagentbinary==1.0.1` (moved into `obsycfw/ObsycAgentBinary/`)
- `numpy==1.26.4`
- `opencv-python==4.10.0.84`

`scripts/release.py` (Windows) and `scripts/package_linux.py` (Linux) export the locked runtime dependencies with `uv export --frozen --no-default-groups`, install verified binary wheels plus `obsyc` (`src/obsyc/`) via `uv pip install --target --require-hashes`, and promote `site-packages/obsyc/bin` and `ObsycAgentBinary` into `obsycfw/` with `obsycfw/integrity.json` and `licenses/ObsycFramework-LGPL-3.0.md` ; no separate SDK archive download is needed.

### `build/resource-models.lock.json`

OCR assets in `resource/model/ocr/` (`det.onnx`, `rec.onnx`, `keys.txt`, PP-OCRv6 small from `ObsycCommonAssets`) are checked against byte sizes and SHA-256 digests in `build/resource-models.lock.json`. If you update any OCR file, update `build/resource-models.lock.json` and `THIRD_PARTY_NOTICES.md` together.

### Bundled Model Conversion & Validation (`scripts/optimize_onnx_models.py`)

All six ONNX models under `resource/model/` use Opset >= 13 with FP16-B weight storage (FP16 weights plus in-graph `Cast(to=FLOAT)`, while compute and I/O stay FP32). After replacing or re-exporting a model, run from the repository root:

```bash
uv sync
uv run python scripts/optimize_onnx_models.py --in-place --update-lock
uv run python scripts/optimize_onnx_models.py --check
```

`--check` verifies the Opset floor, FP32 I/O, `Conv.kernel_shape`, Cast coverage for FP16-B, and conversion idempotency; commit the models and `build/resource-models.lock.json` only after every model reports `PASS`. `--validate-runtime` requires a usable ONNX Runtime or `cv2.dnn` backend and fails when neither can produce reference evidence.

## Integrity Manifest and Signature

Release packaging (scripts/release.py, scripts/release_macos.py, scripts/package_linux.py) writes integrity-manifest.json into the staging tree. It records Tier 1 (core files hashed on startup and before task runs), Tier 2 (the remaining static shipped files), and the injection-watching watched_dirs, then signs the manifest with an Ed25519 key as integrity-manifest.sig. The client verifies it offline and only shows a notice; it never blocks startup or tasks.

- Signing needs OpenSSL 3. The scripts try OPENSSL_BIN, openssl, /opt/homebrew/opt/openssl@3/bin/openssl, and similar paths; the LibreSSL shipped with macOS does not support Ed25519 pkeyutl -rawin.
- Generate the key pair once: openssl genpkey -algorithm ED25519 -out integrity_private.pem, take the last 32 bytes printed by openssl pkey -in integrity_private.pem -pubout -outform DER, and put them into the public-key constant in client/src-tauri/crates/obsyc-core/src/integrity.rs; store the private key in the GitHub Actions secret INTEGRITY_SIGNING_KEY.
- Without the secret, packaging skips signing with a warning and still succeeds. While the public key is the all-zero placeholder, clients classify release packages as unofficial_build. Upstream release workflows set OBSYC_REQUIRE_INTEGRITY_SIGNATURE=1 automatically so missing signatures fail the build (local and fork builds without the secret skip signing with a warning).
- Verification covers manifest files plus watched_dirs: tasks/, options/, resource/pipeline/, resource/platforms/, obsyc/, and dist/ are scanned recursively, while python/ and site-packages/ are scanned non-recursively for startup/path hooks. Runtime directories (config/, cache/, logs/, debug/, debug_exports/, assets/, exports/) are excluded. Copying the embedded runtime strips .pyc caches, but bare .pyc/.pyo already present in the staging tree stay in the manifest and are verified; only __pycache__/ and .pdb are ignored. Manifests bind platform and client_version; offline verification cannot detect rollbacks to older official releases sharing the same client_version.
- Keypair self-check & scope boundaries: when INTEGRITY_SIGNING_KEY is set, packaging derives its Ed25519 public key and fails closed if OFFICIAL_PUBLIC_KEY in integrity.rs is still all-zero or mismatched; Windows Uninstall.exe is excluded from verification, and macOS Contents/MacOS/Obsyc sits outside Contents/Resources/runtime and is covered by Apple bundle codesign and notarization.
- Local debug builds (debug_assertions) report dev_build and are never treated as official packages.

## Build Caches, Licenses & Clean-Machine Prerequisites

- **Ignored build workspaces**: `.build/` (including `.build/downloads/` and `.build/runtime/`) and `artifacts/` are excluded by `.gitignore`. Packaging staging directories are removed automatically on completion.
- **Third-party license collection**: `collect_dependency_licenses()` walks installed packages under `client/node_modules/.pnpm` and compiled registry crates from `client/src-tauri/Cargo.lock` (via `CARGO_HOME/registry`), copying all `LICENSE*`, `LICENCE*`, `NOTICE*`, `COPYRIGHT*`, and `COPYING*` files into `licenses/dependencies/{npm,cargo}/` alongside Python, wheel, and ObsycFramework notices.
- **Target user machine prerequisites**: Windows WebView2 uses the system-installed runtime (the client prompts and bootstraps installation if missing). End-user systems also require the Microsoft Visual C++ Redistributable (`vcruntime140` / `msvcp140`); final startup verification should be tested on a clean Windows environment, and actual task behavior must be verified inside the game.

## Public Source Scope & Licensing

`SOURCE_DIRS` (`src`, `ai`, `client`, `resource`, `tasks`, `options`, `docs`, `build`, `scripts`, `tests`, `licenses`, `changelog.d`, `.github`) and `SOURCE_FILES` (`interface.json`, `.gitignore`, `.gitattributes`, `.node-version`, `.python-version`, `rust-toolchain.toml`, `pyproject.toml`, `uv.lock`, `README.md`, `README.en.md`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE`, `LICENSE.md`) in `scripts/release.py` define the exact contents of `Obsyc-v{version}-source.zip`.

Personal local AI editor files (such as `AGENTS*.md`, `CLAUDE*.md`, `GEMINI*.md`, `.claude/`, `.cursor/`, `.codex/`, `.mcp.json`) are stripped automatically by `is_local_helper()`, while `ai/` (the published user MCP assistant) is preserved.

Obsyc source code is licensed under `AGPL-3.0-only` (root `LICENSE`), with upstream licenses stored under `licenses/` and `THIRD_PARTY_NOTICES.md`. Game assets and OCR models carry their own respective terms separate from the code license.

For automated GitHub Releases, incremental `.patch.zip` generation, and mirror synchronization, continue to [Testing, CI & Release](testing-and-ci.md).

## NSIS 3 Installer and Silent Updates

Use `./scripts/build.ps1 -Action Package -InstallerMode Required` to require NSIS 3. `Auto` (default) creates the installer when available and reports a skip otherwise; `Skip` creates archives only. The Python equivalent is `python scripts/release.py package --installer auto|required|skip`.

> Uninstall uses a static file whitelist generated at install time. Files added by later in-app ZIP or incremental updates may remain after uninstall; this avoids deleting user files outside the manifest.

To wrap an existing portable ZIP or staged directory, run `python scripts/release.py installer --input artifacts/Obsyc-v<version>-win-x86_64.zip`. Compiler discovery checks `OBSYC_MAKENSIS`, PATH, `NSISDIR`, Program Files and `.build/nsis/*/makensis.exe`. No global software is installed. Windows 2022 CI uses `Auto`: it logs the compiler version and builds the setup package when NSIS is available, and skips that optional package otherwise. A generated setup executable is included in SHA256SUMS.

The Unicode NSIS wizard supports Simplified Chinese and English. It installs per user at `%LOCALAPPDATA%\Programs\Obsyc`, rejecting drive roots, Temp, Program Files and Windows folders. Close Obsyc before installing. Upgrades preserve `config/`, `cache/`, `logs/`, `debug/` and `debug_exports/`. Uninstall keeps user data and OS credentials by default; silent `/S` removal also keeps them and never triggers UAC prompts, still removes legacy `HKCU\...\Run` keys owned by that directory, and skips scheduled autostart task cleanup unless already running elevated. Any interactive uninstall (whether or not you opt to delete data) removes autostart scheduled tasks (prompting for UAC when needed) and legacy `HKCU\...\Run` keys owned by that directory; choosing to delete data additionally removes the runtime directories above, and (only when uninstalling the registered primary installation) also clears the project's OS credentials and config master key.

The app checks for updates at startup and every six hours. Reconnecting or returning to the window triggers a check only when due. You can also check manually at any time. Downloaded updates install automatically when the app is idle, then the app restarts. In-app updates prefer the runtime ZIP and incremental patches over setup.exe. Release notes open in a centered dialog after an interactive upgrade launch, never on first install or unattended autostart.
