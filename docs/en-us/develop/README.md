# Developer Overview

Obsyc is a desktop assistant for Petit Planet with Windows x64 and experimental Linux x86_64 support. It uses Tauri 2 (Rust + React 19), ObsycFramework 5.14.2, and an embedded Python 3.12.10 Agent. Every external dependency, native DLL, Python wheel, and OCR model is pinned by version and SHA-256 so local and CI builds produce identical runtime layouts.

## Repository Layout

```text
Obsyc/
├── src/obsyc/           # Python 3.12 package: agent/, mcp/, paths.py
│   └── agent/              # The agent
│       ├── cooking/ backpack/ album/ crafting/ neighbors/    # one package for each place in the game
│       ├── action/         # tasks that move the character or hold keys down, Resident Assist
│       ├── shared/         # items, accounts, screens that show up in more than one place
│       └── layers/         # how to look at the screen, how to click, how to page through a list
├── ai/                     # Setup skill (skills/obsyc-setup/) & deprecated mcp_server.py shim
├── build/                  # runtime.lock.json, resource-models.lock.json, update-mirrors.json
├── client/
│   ├── src/                # React 19 + TypeScript + Zustand UI and offline workbenches
│   └── src-tauri/          # Rust host
│       ├── src/            # The desktop program mxu: windows, tray, overlays
│       └── crates/
│           ├── obsyc-account/       # player records, statistics, redeem codes
│           ├── obsyc-aggregator/    # community market
│           ├── obsyc-app/           # task planning, schedules, results
│           ├── obsyc-assets/        # images a browser may see
│           ├── obsyc-config/        # configuration, backups, secrets
│           ├── obsyc-core/          # start and exit, log export, cleanup
│           ├── obsyc-daemon/        # obsycd, the service without a window
│           ├── obsyc-game-time/     # the time of each game server
│           ├── obsyc-island/        # Dynamic Island
│           ├── obsyc-obsyc/           # game window, running tasks, events
│           ├── obsyc-notification/  # notifications
│           ├── obsyc-routes/        # routes drawn by the player
│           ├── obsyc-telemetry/     # reports and diagnostics
│           ├── obsyc-update/        # updates and installation
│           ├── obsyc-web/           # the interface for pages and browsers, pairing
│           └── system/                 # HDR capture, mouse guard, credential store, file access
├── docs/                   # Bilingual documentation tree (zh-cn/, en-us/, images/, nav.json)
├── licenses/               # Upstream license texts (including ObsycFramework LGPL-3.0)
├── options/                # Global option definitions (GameKeys.json, Runtime.json)
├── resource/               # ObsycFramework bundle: pipeline/*.json, model/, image/, i18n/
├── scripts/                # build.ps1, release.py, publish_release.py, incremental.py, mirror sync
├── tasks/                  # Modular task & preset schemas imported by interface.json
├── tests/                  # Python pytest unit test suite
├── interface.json          # ProjectInterface v2 root manifest
├── .python-version         # Pinned CPython version (3.12.10)
├── pyproject.toml          # Python dependencies & dev/release dependency groups
└── uv.lock                 # Cross-platform locked Python wheel hashes
```

## Pinned Toolchain & Runtime Versions

| Component | Pinned Version | Source of Truth |
| --- | --- | --- |
| Target OS | Windows 10 / 11 x64 · Linux x86_64 (experimental) | `build/runtime.lock.json`, `scripts/package_linux.py` |
| Node.js | `24.13.0` | `.node-version` |
| pnpm | `10.28.0` | `client/package.json` (`packageManager`) |
| Rust (MSVC) | `1.99.0` | `rust-toolchain.toml` (`Cargo.lock`, `--locked`) |
| C++ Toolchain | Visual Studio 2022 + Windows SDK | Desktop development with C++ workload |
| Build-host Python | `3.12.10` (`>= 3.11`) | `.python-version` / managed by `uv` |
| Embedded Python | `3.12.10` | `.python-version` & `build/runtime.lock.json` |
| Python Runtime Wheels | Locked runtime dependencies | `pyproject.toml` & `uv.lock` |
| ObsycFramework SDK | `5.14.2` | `build/runtime.lock.json` |
| OCR Models | PP-OCRv6 small | `build/resource-models.lock.json` |

## Reading Path

1. [Architecture](architecture.md): Understand how the React frontend, Tauri Rust host, HDR WGC FP16 capture proxy, ObsycFramework Tasker, Python Agent, local web server, and telemetry boundaries fit together.
2. [Build & Packaging](build.md): Set up a Windows x64 build machine, run `scripts/build.ps1` actions, and hot-sync a compiled `Obsyc.exe` locally.
3. [Custom Agent Guide](custom-agent.md): Add a new task, register `@agent_action` or `@agent_recognition` classes, handle `720p` coordinates and cooperative focus pauses, reuse `agent/navigation/`, and run CPU ONNX inference via `ort_ctypes`.
4. [Game Audio Capture](game-audio.md): Let a task listen to the game with the shared `GameAudioCapture` (process or system loopback), read 20 ms blocks, and understand what their timestamps mean.
5. [Where Code Goes](layered-framework.md): Look here before you change a page of the client or a layered task of the agent: where a new file goes, who decides what you want to change, and what there is ready-made. Search for the word and read that row. Then, for cooking code, the [Cooking Framework](cooking-framework.md): the shared structure of the cooking features (account record, workbench, scanning and cooking on the Agent layered framework), what is implemented, and what is planned. For Scan Backpack and furniture Auto-Craft, the [Handbook Tasks](handbook-tasks.md).
6. [Protocol Overview](../protocol/README.md): Look up exact keys in `interface.json`, `resource/pipeline/*.json`, and `src/obsyc/mcp/`.
7. [Testing, CI & Release](testing-and-ci.md): Run `pytest` and `scripts/release.py check`, inspect GitHub Actions workflows, and review incremental patch generation and mirror speed-testing.
8. [Contributing & PR Guide](contributing.md), [Permanent Non-Goals Statement](non-goals.md), and [Documentation Guidelines](documentation-guidelines.md): Check permanent project boundaries first, then follow branch scope rules, three-file client version sync, in-game verification requirements, and bilingual doc parity rules.
9. Read [Notification Architecture](notification-architecture.md) before adding an event or channel. See [External Notification Delivery IPC v2](notification-delivery-ipc.md) for commands, segment results, and delivery history.
10. [Rhythm Challenge Audio Recognition](rhythm-audio.md): Review how the rhythm assist reads the shared game audio capture, streaming A/W/D sound detection, the chart and beat clock, vision chart alignment, NumPy signal processing, and the recording debug UI.
11. Before working on the crop planner, see [Crop Planning Data and Open Questions](crop-planning-data.md) for the differences between collection records, usable plants and probability assumptions.
