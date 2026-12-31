# Documentation

[简体中文](../zh-cn/README.md) · **English** · [Repository Home](../../README.en.md) · [Website](https://www.ycitus.cn/en/docs/) · [Changelog](../../CHANGELOG.md)

This directory holds the English documentation for Obsyc. Start with the **User Manual** for installation, HDR setup, task configuration, planning workbenches, and troubleshooting. See **Protocols** and **Development** if you are integrating MCP tools, editing task definitions, or contributing code.

![Obsyc main interface](../images/overview-light-en.png)

## User Manual

Practical setup and feature guides for *Petit Planet* PC players.

- [Overview & Main Interface](manual/README.md): Window layout, built-in preset tabs, Quick Assist dashboard, and manual map.
- [Quick Start & Install](manual/quick-start.md): System requirements, full archive extraction, Visual C++ runtime setup, and first-launch checklist.
- [Connection, Display & HDR](manual/connection.md): Window binding, 16:9 and 16:10 display profiles, Windows HDR FP16 tone mapping, focus-lost rules, and Administrator permissions.
- [Features & Task Queue](manual/features/README.md): Built-in presets, single-task and queue controls, special actions, auto launch/close, schedules, and webhooks.
  - [Daily Claims & Auto-Navigation](manual/features/daily.md): Mailbox, Event Center, Loomix Footprints, Omnidex, Galactic Bazaar daily social rewards, gift codes, and 3D beacon navigation.
  - [Auto-Fishing](manual/features/fishing.md): Coastal patrol, pond routes, and Galactic Bazaar arch bridge fishing modes, including golden-rim filters, radiant catch tracking, and auto-eat protection.
  - [Auto-Cooking](manual/features/cooking.md): Continuous stovetop cooking with configurable ingredient quality ranges and confirmation handling.
  - [Auto Tree Chopping](manual/features/tree-chopping.md): Chops trees along a white-line route; route layout and options.
  - [Resident Assist (11 Items)](manual/features/resident-assist.md): Real-time exploration helpers, global hotkeys, dialogue menu protection, and 3-toggle pickup filters.
  - [Planning Workbenches](manual/features/workbenches.md): Offline calculators and trackers for 17 crops & N-P-K compost, 13 flower families, and all 165 cooking recipes.
- [Notifications and Troubleshooting](manual/notifications.md) explains channel setup, alerts and receipts.

- [Settings, Themes & Updates](manual/settings.md): UI languages, 8 accent palettes, game keybinds, local web server, incremental updates, and optional diagnostics.
- [AI Assistant & MCP Setup](manual/ai-assistant.md): Connect your own Claude Code or Codex client over local stdio MCP for guided setup and backed-up config edits.
- [FAQ & Troubleshooting](manual/faq.md): Fixes for runtime load errors, black captures, blocked input, HDR washout, missed casts, antivirus false positives, and log export.
- [Obsyc User Agreement](manual/user-agreement.md): Terms for official builds, `AGPL-3.0-only` boundaries, automatic updates, and community conduct.
- [Obsyc Risk Disclaimer](manual/risk-disclaimer.md): Game account penalty risks, irreversible automated actions, emergency stop hotkeys, third-party tool warnings, and liability limits.
- [Obsyc Privacy and Telemetry Policy](manual/privacy-policy.md): Local processing, scope and caps for the three optional telemetry channels, network recipients, retention, and deletion rights.

## Protocols

Reference schemas for configuration files, pipeline nodes, and local AI tool integration.

- [Protocol Overview](protocol/README.md): Scope and source locations of Obsyc configuration and RPC contracts.
- [Interface & Task Schema](protocol/interface-schema.md): Structure and full key reference for `interface.json`, `tasks/*.json`, and `options/*.json`.
- [Pipeline & Model Spec](protocol/pipeline-schema.md): Node conventions under `resource/pipeline/`, registered custom actions/recognitions, and ONNX models.
- [MCP Tool Protocol](protocol/mcp-protocol.md): JSON-RPC 2.0 stdio transport, all 12 tools, and write-safety rules for `src/obsyc/mcp/`.

## Development

Architecture, build scripts, custom agent APIs, and pull request rules for contributors.

- [Developer Overview](develop/README.md): Repository directory layout, pinned toolchain versions, and contributor reading order.
- [Architecture](develop/architecture.md): Tauri/React/Rust desktop client, HDR CustomController, Python Agent, local web server, and telemetry privacy boundaries.
- [Rhythm Challenge Audio Recognition](develop/rhythm-audio.md): reading the game audio capture, streaming A/W/D sound detection, chart and beat clock, vision chart alignment, NumPy signal processing, and the recording debug UI.
- [Build & Packaging](develop/build.md): Windows x64 toolchain setup, `scripts/build.ps1` actions, locked runtimes, and local client sync.
- [Custom Agent Guide](develop/custom-agent.md): Writing custom Actions and Recognitions, cooperative pause/timeout control, 3D navigation, and `ort_ctypes` inference.
- [Game Audio Capture](develop/game-audio.md): The shared `GameAudioCapture`, process and system loopback, 20 ms audio blocks, and timestamp semantics.
- [Notification Architecture](develop/notification-architecture.md) covers event sources, recipient authorization, and extension points. [External Notification Delivery IPC v2](develop/notification-delivery-ipc.md) describes commands, channel results, and history queries.
- [Testing, CI & Release](develop/testing-and-ci.md): `pytest` suite, `scripts/release.py check`, GitHub Actions workflows, delta patches, and mirror sync.
- [Contributing & PR Guide](develop/contributing.md): Branch workflow, commit format, scope rules, in-game verification, and `AGPL-3.0-only` licensing.
- [Permanent Non-Goals Statement](develop/non-goals.md): Seven permanently out-of-scope features, technical red lines, and long-term project stance.
- [Documentation Guidelines](develop/documentation-guidelines.md): Directory layout, bilingual parity, `docs/nav.json` maintenance, screenshot paths, and style rules.
