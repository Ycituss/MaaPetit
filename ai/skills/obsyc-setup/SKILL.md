---
name: obsyc-setup
description: Configure and troubleshoot Obsyc for Petit Planet (星布谷地).
---

# Obsyc Setup & Usage Guide

1. **Inspect first**: Call `get_setup_status`, `list_tasks`, and `list_presets` before suggesting changes; check `read_manual` for task details instead of guessing.
   - If pages share a name, confirm the intended page with the user and pass its `id` from `get_setup_status` as `page`.
2. **Display & privileges**:
   - Windows: Run **Petit Planet (星布谷地)** in 16:9 (`Windowed16x9`), 16:10 (`Fullscreen16x10`), or 21:9 (`Ultrawide`). Run Obsyc as Administrator if the game runs elevated. HDR displays use built-in WGC FP16 tone mapping.
   - Linux (experimental): Use Wayland/Gamescope or Portal controllers; `start_game` and `close_game` are Windows-only.
3. **Presets & tasks**: Discover presets with `list_presets` (`DailyClaims`, `CoastalFishing`, `AutoCook`, `TreeChopping`, `BazaarBridgeFishing`, `InlandLakeFishing`) and apply them via `apply_preset` (`mode: "replace"` or `"append"`), or manage individual tasks via `add_task` / `remove_task` / `reorder_tasks` / `set_task_enabled` / `set_task_option` (with `--allow-write` and explicit user confirmation).
   - When `get_task_options`, `set_task_enabled` or `set_task_option` reports duplicate names, confirm the intended copy. Keep `page` and `task`, then pass the matching `task_id` or the zero-based `index` from the visible queue in `get_setup_status`.
   - To edit part of an `input` or `hotkey` group, check that `tools/list` declares `merge` for `set_task_option` or `set_game_keys` before sending `merge: true`. Older servers may silently reset omitted non-secret fields. If unsupported, read the current values and confirm the full replacement with the user or use the desktop client. Never send secret fields.
4. **Safety**: Never toggle destructive options (such as `Mail_DeleteRead` / `Daily_DeleteReadMail`) without explicit user approval.
