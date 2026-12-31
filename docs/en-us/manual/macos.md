# macOS (MacGacha Default)

The macOS package uses a native ARM64 desktop client, Python Agent and ObsycFramework to control Petit Planet via ScreenCaptureKit capture and CoreGraphics input. It targets Apple Silicon Macs running macOS 14 or newer.

Window control is decoupled from game-host lifecycle management: core capture, OCR, fishing and patrol tasks work with any native game window titled `星布谷地` or `Petit Planet`, while startup and shutdown go through the pluggable host provider interface in `agent/mac/host.py`. **MacGacha** is enabled by default, and the interface remains extensible for future host providers.

## Install and configure

1. Install [MacGacha](https://github.com/deruta74/MacGacha) and install Petit Planet inside it. Confirm that you can enter the game manually.
2. Open `Obsyc-v*-macos-aarch64.dmg` and drag `Obsyc.app` into Applications. Python, ObsycFramework, models and native dependencies are included.
3. After selecting the macOS controller, missing permissions appear below connection settings. Click Grant permissions to request Screen Recording and Accessibility and open the relevant System Settings page; each permission button opens its own page. Enable Obsyc and restart it after granting access. If macOS lists the embedded Python separately, grant that interpreter the corresponding access too.
4. In global settings under **macOS Game Host**, keep **MacGacha** selected:
   - **MacGacha Application Path**: defaults to `/Applications/MacGacha.app` (also falls back to `~/Applications/MacGacha.app`).
   - **Game ID**: leave empty to auto-detect a single Petit Planet entry in `~/Library/Application Support/MacGacha/Games/*/record.json` (e.g. `petit-planet-cn`), or enter the exact ID if multiple editions are installed.
   - **MacGacha Data Directory**: leave empty to use `~/Library/Application Support/MacGacha`.
5. Select the **macOS Native Window** controller and connect to the Petit Planet game window. Close duplicate game windows before connecting.
6. In the startup task, leave the path empty to launch directly via `macgacha://play/<game_id>`, or provide that URL or a MacGacha game shortcut `.app`.
7. Select the matching 16:9 or 16:10 display profile and run the screen self-check first. Incompatible capture geometry stops the task.

Startup waits for the game window and enters the game automatically; when a hot update recreates the game window, the local Obsyc session is rebuilt. Shutdown verifies via `lsof` that the window's owner PID belongs to MacGacha's game or data directory (never targeting `MacGacha` itself or `wineserver`), requests a graceful close via `AXCloseButton` or `SIGTERM`, and optionally force-terminates that verified PID on timeout. Ownership failures refuse shutdown.

## Adding another host provider

Future contributors can add another macOS launcher or compatibility host without modifying capture, input or task logic:

1. Create a module under `agent/mac/` subclassing `MacGameHost` (`resolve`, `owns_pid`, `launch_game`, `close`, and optionally `supports_launcher_ui = True` + `launcher_windows` for launcher UIs).
2. Call `register_provider("<provider_name>", CustomHost, option_key="<OptionKey>")` and import it from `agent/mac/host.py`.
3. Add a matching case and sub-option to `options/MacOSHost.json` overriding `Obsyc_MacOSHost.custom_action_param.provider`, along with keys in `resource/i18n/{zh_cn,en_us}.json`.

## Input, files and updates

Focus loss pauses input and releases held keys/buttons. Switching back resumes the task; the return-to-game mode tries activation at spaced intervals. Background mode pauses on macOS. Windows HDR capture and Windows mouse hooks are platform-specific.

Key configuration retains semantic actions and Windows VK values; the native boundary translates them to macOS codes. Scene mouse presses preserve cursor position. UI coordinates map capture pixels to window points once, including Retina scaling. Pipeline input uses the macOS resource overlay and the same foreground guard.

Bundled resources live in `Obsyc.app/Contents/Resources/runtime`. Configuration, account state, fishing statistics and logs remain in `~/Library/Application Support/MXU`, preserving the older native client's data location. The client passes this directory to helpers through `OBSYC_DATA_DIR`; standalone source checkouts remain portable.

Check for updates in Settings. When a release is available, stop tasks and click “Update now”. Obsyc downloads the official ARM64 DMG from GitHub, checks its SHA-256, verifies bundle signature integrity and version, then quits, replaces the entire app and restarts. You can cancel the download until installation begins. Run from a writable Applications directory. If replacement fails, check App Management under Privacy & Security. After restarting, you may need to grant Screen Recording and Accessibility again. If needed, replace the app manually using the DMG. Settings remain in `~/Library/Application Support/MXU`.

## Build

Use an Apple Silicon Mac, Xcode Command Line Tools, Python 3.12+, and the repository's pinned Node/pnpm and Rust. Download URLs and SHA-256 hashes are pinned in `build/runtime.macos.lock.json`; Python dependencies are listed in `requirements.macos.lock`.

```sh
python3.12 scripts/release_macos.py prepare
cd client
pnpm install --frozen-lockfile
pnpm build:app
cd ..
python3.12 scripts/release_macos.py package
```

The app, DMG, ZIP and checksums are generated under `artifacts/macos`. Use a fresh `--output` directory for another preparation or package. `verify --runtime PATH` checks dependency versions, native SDK loading, Agent registration, OCR resources and ONNX CPU inference without connecting to the game. Desktop client and game tests remain separate.

The pinned headless OpenCV wheel and ObsycFramework both define the Objective-C `CaptureDelegate` class. Preparation renames the wheel's class and related symbols to the equal-length `MPCaptureHelper`, re-signs the binary and updates its RECORD. Original downloads remain unchanged; before/after hashes are recorded in the runtime manifest. Verification loads both libraries and rejects duplicate-class warnings.

Default builds use ad-hoc signing (`-`), suitable for quick first runs and secret-free CI builds. However, ad-hoc signatures bind macOS TCC permissions to the binary cdhash, so rebuilding or replacing `.app` can leave System Settings toggles enabled while the app still reports missing permissions:

- **Local development**: Create a fixed local self-signed **Code Signing** certificate in Keychain Access (**Certificate Assistant → Create a Certificate**) and sign local packages with it:

```sh
OBSYC_SIGNING_IDENTITY="<cert-name-or-sha1>" OBSYC_SIGNING_SELF_SIGNED=1 \
  python3.12 scripts/release_macos.py package
```

  (Or pass `--identity "<cert-name-or-sha1>" --self-signed` directly.) When switching from ad-hoc builds to a fixed self-signed certificate for the first time, remove stale Obsyc entries in System Settings (or run `tccutil reset ScreenCapture org.obsyc.desktop && tccutil reset Accessibility org.obsyc.desktop`) and re-grant access.
- **Official CI releases**: Maintainers are encouraged to generate a **fixed project self-signed code-signing certificate** (`.p12`), store it securely in GitHub Secrets, and pass `--identity` with `--self-signed` (or the matching environment variables) during CI packaging so the signing identity stays consistent across upgrades.

Dependencies and embedded Python are signed before the outer app; signatures are verified before creating the DMG.

The `Build macOS ARM64` workflow supports manual builds and `workflow_call`, producing the same packages without running desktop client tests.
