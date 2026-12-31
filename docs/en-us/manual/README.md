# Overview & Main Interface

Obsyc is a desktop automation and planning assistant for the *Petit Planet* PC client on Windows. It brings daily reward claims, 3D beacon navigation, auto-fishing modes, auto-cooking, background exploration helpers, and three offline planning workbenches into a single portable app.

> [!IMPORTANT]
> **Free & Open-Source Statement**: Obsyc is 100% free and open-source under `AGPL-3.0-only`. The authors never sell it on any marketplace or charge for activation keys. If you paid a third-party seller for this software, request a refund immediately and report the listing. MirrorChyan is only an optional third-party high-speed download mirror; Obsyc itself is completely free.

![Obsyc main interface](../../images/overview-light-en.png)

## Main Window Layout

Use the left navigation rail to switch pages. In the workflow view, select a tab or use `+` to create a blank workflow or start from a preset.

- **Task queue**. Drag a handle to reorder tasks or expand a task to edit options. Use the bottom toolbar to select all, expand all, add or schedule tasks. Press `F10` to start and `F11` to stop by default.
- **Quick Assist**. The dashboard shows the game date and countdowns to the daily reset at `06:00` and Today's Greenmarket price changes at `12:00` and `20:00` in server time. Toggle Resident Assist with `F9`. Enable [global hotkeys](settings.md) first for in-game use.
- **Sidebar**. Open the crop, flower breeding and recipe workbenches, statistics or settings.
- **Connection and logs**. Bind the game window and check recognition resources in connection settings. Follow progress and errors in the live log.
- **Tabs**. Focus a tab and use Left or Right to switch workflows, Home or End to jump to either end, and F2 to rename.
- **Queue**. Select a task name to see its details. With the checkbox focused, press Space to toggle or Shift + Space to run once. Focus the drag handle, press Space, move with Up or Down, then press Space to confirm or Esc to cancel.
- **Bindings**. Configure game keys in [Settings](settings.md). Individual task bindings take precedence.

## Manual Index

Read the first two pages once during initial setup, then jump straight to the feature you want to run:

| Page | What It Covers |
| --- | --- |
| [Quick Start & Install](quick-start.md) | System requirements, full zip extraction, Visual C++ runtime setup, and first-launch steps |
| [Connection, Display & HDR](connection.md) | Window attachment, 16:9 and 16:10 display profiles, Windows HDR FP16 tone mapping, focus-lost rules, and elevation |
| [Features & Task Queue](features/README.md) | Built-in presets, single-task controls, special actions, auto launch/close, scheduled runs, and webhooks |
| [Daily Claims & Auto-Navigation](features/daily.md) | Mailbox, Event Center, Loomix Footprints, Omnidex, Galactic Bazaar daily social, gift codes, and 3D navigation |
| [Auto-Fishing](features/fishing.md) | Coastal patrol, pond routes, and Bazaar bridge fishing modes, golden-rim filtering, radiant catches, and auto-eat |
| [Coastal Patrol Auto-Beachcombing](features/beachcombing.md) | Choose a patrol direction, catch shrimp, crabs, sea urchins, shells and lobsters, and check catches and stop reasons |
| [Auto-Cooking](features/cooking.md) | Continuous stovetop cooking with configurable ingredient quality ranges and confirmation handling |
| [Auto Tree Chopping](features/tree-chopping.md) | Chops trees along a white-line route; route layout and options |
| [Resident Assist (11 Items)](features/resident-assist.md) | Background helpers for manual play, global hotkeys, Neighbor menu protection, and 3-toggle pickup filters |
| [Planning Workbenches](features/workbenches.md) | 17 crops & N-P-K compost calculator, 13 flower families & layout solver, and 165 cooking recipes & pantry matcher |
| [Notifications and Troubleshooting](notifications.md) | Channels, task alerts and delivery history |
| [Settings, Themes & Updates](settings.md) | UI languages, 8 accent colors, game keybinds, local web server (`12701`), incremental updates, and diagnostics |
| [AI Assistant & MCP Setup](ai-assistant.md) | Connect Claude Code or Codex via local stdio MCP (`python -m obsyc.mcp`) for setup inspection and backed-up edits |
| [FAQ & Troubleshooting](faq.md) | Solutions for runtime errors, black captures, blocked input, HDR color shifts, fishing misses, and log export |
| [Obsyc User Agreement](user-agreement.md) | Terms for official builds, `AGPL-3.0-only` license boundaries, local operation scope, automatic updates, and community rules |
| [Obsyc Risk Disclaimer](risk-disclaimer.md) | Account penalty risks, irreversible automated actions, emergency stop hotkeys, third-party tool warnings, and liability boundaries |
| [Obsyc Privacy and Telemetry Policy](privacy-policy.md) | Local processing, scope and caps of the three optional telemetry channels, network recipient list, retention, and deletion rights |
