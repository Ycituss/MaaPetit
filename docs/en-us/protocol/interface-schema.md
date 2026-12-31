# Interface & Task Schema

Obsyc implements the ObsycFramework ProjectInterface v2 contract split across a root `interface.json` manifest and ten modular fragments under `options/` and `tasks/` at the repository root.

> [!IMPORTANT]
> `tasks/*.json` and `options/*.json` sit at the repository root alongside `interface.json`, not inside `resource/`. Only `resource/i18n/*.json`, `resource/pipeline/*.json`, `resource/model/**`, and `resource/image/**` live under `resource/`.

## Root `interface.json` Structure

`interface.json` declares global metadata, controller bindings, resource bundles, the Python Agent process command, task groups, telemetry endpoints, and the `import` merge list.

| Field | Type | Value in `interface.json` | Purpose |
| --- | --- | --- | --- |
| `interface_version` | `number` | `2` | ProjectInterface schema version |
| `name` / `label` | `string` | `"Obsyc"` | Project identifier and display name |
| `version` | `string` | `"0.1.19-beta.1"` (or current release) | Project & resource version used for release packages and delta patches |
| `welcome` / `description` / `contact` | `string` | `"$interface.welcome"`, etc. | Localized onboarding strings resolved from `languages` |
| `license` | `string` | `"AGPL-3.0-only AND LGPL-3.0-only AND Apache-2.0 AND MIT"` | Combined SPDX expression for bundled components |
| `github` | `string` | `"https://github.com/Ycituss/Obsyc"` | Upstream repository URL |
| `mirrorchyan_rid` | `string` | `"Obsyc"` | MirrorChyan project identifier (`mirrorchyan_multiplatform: true`) |
| `auto_update_ui` / `auto_update_obsycfw` | `boolean` | `true` | Enables client UI and ObsycFramework update checks |
| `icon` | `string` | `"resource/icon.png"` | Application icon relative to repository root |
| `agent_OS` | `string[]` | `["win", "linux"]` | Supported operating system targets |
| `languages` | `object` | `zh_cn`, `zh_tw`, `en_us`, `ja_jp`, `ko_kr`, `vi_vn` | Maps locale codes to translation JSON files |
| `controller` | `object[]` | `[petit_windows, petit_linux_gamescope, petit_linux_portal]` | Win32 and Linux controller definitions (filtered by backend OS) |
| `resource` | `object[]` | `[default]` | Points ObsycFramework at `./resource` for Windows and Linux controllers |
| `agent` | `object` | `child_exec`, `child_args` | Spawns `./python/python.exe -u ./agent/main.py <socket_id>` (auto-resolved on Linux) |
| `group` | `object[]` | 6 task groups | UI grouping metadata (`routine`, `game_control`, `periodic`, `experimental`, `daily`, `developer`) |
| `telemetry` | `object` | `sentry` config | Production crash/trace DSN and diagnostic upload endpoints |
| `import` | `string[]` | 17 relative paths | Ordered list of `options/*.json` and `tasks/*.json` fragments |
| `task` | `object[]` | `[]` | Empty in root manifest; populated from `import` files |

### Controller Contracts (`petit_windows`, `petit_linux_gamescope`, `petit_linux_portal`)

`interface.json` declares one Windows controller and two Linux controllers (the frontend removes incompatible controller types based on the backend OS):

```json
[
  {
    "name": "petit_windows",
    "label": "$controller.petit_windows.label",
    "description": "$controller.petit_windows.description",
    "type": "Win32",
    "display_short_side": 720,
    "permission_required": true,
    "win32": {
      "class_regex": "^(UnityWndClass|UnrealWindow)$",
      "window_regex": "^\\s*(Petit\\s*Planet|星布谷地)\\s*$",
      "screencap": "FramePool",
      "screencap_fallbacks": ["DXGI_DesktopDup_Window", "ScreenDC", "PrintWindow"],
      "mouse": "Seize",
      "keyboard": "Seize"
    }
  },
  {
    "name": "petit_linux_gamescope",
    "label": "$controller.petit_linux_gamescope.label",
    "description": "$controller.petit_linux_gamescope.description",
    "type": "Linux",
    "display_short_side": 720,
    "linux": {
      "screencap": "PipeWire",
      "pipewire_source": "Gamescope",
      "input": "Libei",
      "use_win32_vk_code": true
    }
  },
  {
    "name": "petit_linux_portal",
    "label": "$controller.petit_linux_portal.label",
    "description": "$controller.petit_linux_portal.description",
    "type": "Linux",
    "display_short_side": 720,
    "linux": {
      "screencap": "PipeWire",
      "pipewire_source": "Portal",
      "input": "UInput",
      "use_win32_vk_code": true
    }
  }
]
```

- `display_short_side: 720` instructs ObsycFramework to scale captured frames so the shorter dimension equals `720` pixels (`1280x720` on `16:9` windows).
- On Windows, `permission_required: true` prompts elevation checks when the game runs as Administrator. When HDR capture (`hdrCaptureMode = auto` on an active HDR display, or `force`) is enabled in the desktop client, Rust wraps the underlying `Win32` controller with a `ObsycCustomControllerCreate` proxy that replaces 8-bit `FramePool` capture with WGC FP16 + GPU tone mapping while forwarding `Seize` mouse and keyboard calls unchanged.
- On Linux, both controllers set `use_win32_vk_code: true` so ObsycFramework translates Win32 virtual-key codes to Linux `evdev` keycodes; `petit_linux_gamescope` discovers Gamescope PipeWire + `libei` EIS sockets automatically, while `petit_linux_portal` opens an `xdg-desktop-portal` ScreenCast stream and sends input via `/dev/uinput`.
- On non-Windows hosts, when `agent.child_exec` (`"./python/python.exe"`) does not exist on disk, `crates/obsyc-obsyc/src/agent.rs` resolves the interpreter in order: `OBSYC_PYTHON` -> `./python/bin/python3` -> `./python/bin/python` -> `./.venv/bin/python3` -> `./venv/bin/python3` -> `python3` on `PATH`, preserving the Windows portable layout and HTTP trusted-agent allowlist.

### Localization (`$i18n_key`) Resolution

`languages` maps six locale codes to three translation dictionaries:

- `zh_cn` and `zh_tw` -> `resource/i18n/zh_cn.json`
- `en_us`, `ja_jp`, and `ko_kr` -> `resource/i18n/en_us.json`
- `vi_vn` -> `resource/i18n/vi_vn.json`

Any UI text field (`label`, `description`, `welcome`, `contact`, or `pattern_msg`) beginning with `$` is looked up by stripping the leading `$` and matching the exact key in the active locale file (for example, `"$task.claim_mail.label"` -> `"Claim Mailbox"` in `en_us.json`). If a key is missing in the dictionary, resolvers fall back to the stripped key literal, and `tests/test_i18n_integrity.py` fails CI on missing or orphan keys. `vi_vn.json` is community-maintained: CI only checks that its keys are referenced and that it contains no Chinese text, so missing Vietnamese keys fall back to the stripped key instead of failing the build.

## Task Groups & `HIDDEN_GROUPS`

`interface.json` defines six groups:

| Group `name` | English Label | Icon | Visibility |
| --- | --- | --- | --- |
| `routine` | Daily Claims & Navigation | `Gift` | User-visible |
| `periodic` | Fishing, Cooking & Chopping | `Compass` | User-visible |
| `game_control` | Game Launch & Exit | `Power` | User-visible |
| `experimental` | Experimental Tasks | `FlaskConical` | Visible to all users |
| `daily` | Daily Placeholders | `Calendar` | Development placeholders (`tasks/Daily.json`) |
| `developer` | Developer Diagnostics | `Wrench` | Hidden (`HIDDEN_GROUPS`) |

Both the client task picker and `src/obsyc/mcp/` exclude tasks marked `developer_only: true`, `entry == "Obsyc_RouteTest"`, or whose `group` intersects:

```python
HIDDEN_GROUPS = {"developer", "developer_zhaoxi", "developer_xinghai"}
```

Hidden/developer tasks exist for developer testing and manual UI snapshot calibration (such as `coastal_patrol_test`, `inspect_daily_ui`, and in-development `tasks/Daily.json` entries) and are excluded from `get_setup_status`, `list_tasks`, `list_presets`, `get_task_options`, `add_task`, `remove_task`, `reorder_tasks`, `apply_preset`, `set_task_enabled`, and `set_task_option`.

## Fragment Merge Order

`interface.json` imports fragments in the exact order below, concatenating `task`, `preset`, `pretask`, `setting`, and `global_option` arrays while merging `option` maps:

1. `options/GameKeys.json`
2. `options/Runtime.json`
3. `options/Gathering.json`
4. `options/MacOSHost.json`
5. `tasks/StartGame.json`
6. `tasks/Routine.json`
7. `tasks/Fishing.json`
8. `tasks/Cooking.json`
9. `tasks/TreeChopping.json`
10. `tasks/CloseGame.json`
11. `tasks/Daily.json`
12. `tasks/Exploration.json`
13. `tasks/Gathering.json`
14. `tasks/Navigation.json`
15. `tasks/Presets.json`
16. `tasks/AutoRecovery.json`
17. `tasks/CustomMovement.json`

## Presets Reference (`tasks/Presets.json`)

| Preset `name` | English Label | Icon | Default Queue (`enabled`) |
| --- | --- | --- | --- |
| `DailyClaims` | Daily Claims | `Gift` | `claim_mail` (`true`), `claim_events` (`true`), `claim_footprints` (`true`), `claim_encyclopedia` (`true`), `close_game` (`false`) |
| `InlandLakeFishing` | Pond Auto-Fishing | `Compass` | `fishing_inland_lake` (`true`), `close_game` (`false`) |
| `AutoCook` | Auto-Cooking | `ChefHat` | `auto_cook` (`true`), `close_game` (`false`) |
| `TreeChopping` | Auto Tree Chopping | `TreePine` | `tree_chopping` (`true`), `tree_chopping_pickup` (`false`), `close_game` (`false`) |
| `CoastalFishing` | Coastal Patrol Fishing | `Compass` | `fishing_coastal` (`true`), `close_game` (`false`) |
| `BazaarBridgeFishing` | Bazaar Bridge Fishing | `Compass` | `fishing_bazaar_bridge` (`true`), `close_game` (`false`) |

## Tasks Reference

> [!NOTE]
> `start_game` is declared under `task` in `tasks/StartGame.json` so it can be placed anywhere in the queue (including after `close_game` for mid-queue restarts). Legacy config entries named `__MXU_PRETASK__start_game` or `__MXU_PRETASK__start_game_macos` are automatically migrated to `start_game`. When a segment starts at `start_game`, the host runs `obsyc.agent.start_game` and reconnects the controller before continuing subsequent tasks. Resident Assist (`Obsyc_Exploration`) runs from its dedicated sidebar toggle rather than a queue `task` entry, reading its 13 switches from `tasks/Exploration.json`.

| Name | Source File | Pipeline `entry` | Group | Default Check | Options |
| --- | --- | --- | --- | --- | --- |
| `start_game` | `tasks/StartGame.json` | `Obsyc_StartGame` | `game_control` | `true` | `StartGameProgram`, `StartGameTimeout` |
| `claim_mail` | `tasks/Routine.json` | `Obsyc_ClaimMail` | `routine` | `true` | `Mail_DeleteRead` |
| `claim_events` | `tasks/Routine.json` | `Obsyc_ClaimEvents` | `routine` | `true` | None |
| `claim_footprints` | `tasks/Routine.json` | `Obsyc_ClaimFootprints` | `routine` | `true` | None |
| `claim_encyclopedia` | `tasks/Routine.json` | `Obsyc_ClaimEncyclopedia` | `routine` | `true` | None |
| `claim_bazaar_daily` | `tasks/Routine.json` | `Obsyc_ClaimBazaarDaily` | `routine` | `false` | None |
| `auto_navigate` | `tasks/Routine.json` | `Obsyc_AutoNavigate` | `routine` | `false` | `Nav_Mode`, `Nav_CustomNpc` |
| `redeem_codes` | `tasks/Routine.json` | `Obsyc_RedeemCodes` | `routine` | `false` | `Redeem_UseBuiltin`, `Redeem_Codes` |
| `fishing_coastal` | `tasks/Fishing.json` | `Obsyc_CoastalFishing` | `periodic` | `false` | `CoastalFishing_MaxCatches`, `CoastalFishing_CustomStop`, `CoastalFishing_AutoRecover`, `CoastalFishing_TargetQuality`, `CoastalFishing_AutoEat`, `CoastalFishing_RecordHarvest` |
| `fishing_bazaar_bridge` | `tasks/Fishing.json` | `Obsyc_BazaarBridgeFishing` | `periodic` | `false` | `BazaarFishing_MaxCatches`, `BazaarFishing_AvoidCompetition`, `BazaarFishing_AutoEat`, `BazaarFishing_RecordHarvest` |
| `auto_cook` | `tasks/Cooking.json` | `Obsyc_AutoCook` | `periodic` | `false` | `AutoCook_Scope` (case `selected` reveals `AutoCook_MaxRounds`, case `plan` reveals `AutoCook_Plan`, `AutoCook_MaxStars`, `AutoCook_Reserve`), `AutoCook_MaxQuality`, `AutoCook_MaxBatch`, `AutoCook_StopWhenFull`, `AutoCook_MiracleFeastScreenshot` |
| `value_cook` | `tasks/Cooking.json` | `Obsyc_ValueCook` | `periodic` | `false` | `ValueCook_Least`, `ValueCook_Portions`, `ValueCook_Fruit`, `ValueCook_Vegetable`, `ValueCook_Fish`, `ValueCook_Flower`, `ValueCook_MaxQuality`, `ValueCook_MaxStars`, `ValueCook_Keep`, `ValueCook_Preview` |
| `shop_bulk_buy` | `tasks/Cooking.json` | `Obsyc_ShopBulkBuy` | `periodic` | `false` | `ShopBuy_Items`, `ShopBuy_Loops`, `ShopBuy_CustomLoops` |
| `close_game` | `tasks/CloseGame.json` | `Obsyc_CloseGame` | `game_control` | `false` | `CloseGame_Mode` |
| `coastal_patrol_test` | `tasks/Fishing.json` | `Obsyc_CoastalPatrolTest` | `developer` (hidden) | `false` | None |
| `inspect_daily_ui` | `tasks/Fishing.json` | `Obsyc_InspectUI` | `developer` (hidden) | `false` | `Inspect_Tag` |
| `auto_recovery` | `tasks/AutoRecovery.json` | `Obsyc_AutoRecovery` | `experimental` | `false` | `AutoRecovery_UseStarCode` (off by default) enables `AutoRecovery_StarCode` on Windows; `AutoRecovery_CustomMovement` switch with an ordered list of steps in `AutoRecovery_Movements` |
| `custom_movement` | `tasks/CustomMovement.json` | `Obsyc_CustomMovement` | `experimental` | `false` | `CustomMovement_Movements` with an ordered list of movement or wait steps |
| `daily_routine` | `tasks/Daily.json` | `Obsyc_DailyRoutine` | `daily` (dev placeholder) | `false` | `Daily_Modules`, `Daily_T1_Modules`, `Daily_T2_Modules`, `Daily_BuyStarAnchors`, `Daily_CropMarketMinRatio`, `Daily_StarExpressMaxOrders`, `Daily_ReturnHome`, `Daily_SkipCompletedToday`, `Daily_LittleCornerBrowseCount`, `Daily_DeleteReadMail`, `GameKey_Phone`, `GameKey_Map`, `GameKey_Backpack`, `GameKey_Interact` |
| `crop_market_check` | `tasks/Daily.json` | `Obsyc_CropMarket` | `daily` (dev placeholder) | `false` | `Daily_CropMarketMinRatio`, `GameKey_Map`, `GameKey_Interact` |
| `galactic_bazaar_daily` | `tasks/Daily.json` | `Obsyc_GalacticBazaar` | `daily` (dev placeholder) | `false` | `GameKey_Map`, `GameKey_Phone` |

## Option Types & Stored Config Representation

Each entry in an `option` map uses one of four schema types (`select` is assumed if `type` is omitted; the MCP server (`src/obsyc/mcp/task_schema.py`) also accepts `hotkey` objects following the `input` field layout):

| Schema `type` | Schema Fields | Stored Shape in `config/mxu-Obsyc.json` | `pipeline_override` Mechanism |
| --- | --- | --- | --- |
| `select` | `default_case` (`string`), `cases[]` (`name`, `label`, optional `description` and `caution`, optional child `option[]`, `pipeline_override`) | `{"type": "select", "caseName": "<case>"}` | Applies the selected case's `pipeline_override`; the selected case's `description`, when it has one, shows below the select, in red as a caution when the case has `caution: true` |
| `switch` | `default_case` (`"Yes"` or `"No"`), `cases[]` (`Yes` / `No` with `pipeline_override`) | `{"type": "switch", "value": true \| false}` | UI & MCP store boolean `value` and map `true -> "Yes"`, `false -> "No"` when applying case overrides |
| `checkbox` | `default_case` (`string[]`), `cases[]` (`name`, `label`, `pipeline_override`) | `{"type": "checkbox", "caseNames": ["..."]}` | Merges `pipeline_override` blocks from every checked case in order |
| `input` | `inputs[]` (`name`, `label`, `default`, optional `pipeline_type`, regex `verify`, `pattern_msg`), optional `min_filled`, `min_filled_msg`, `pipeline_override` | `{"type": "input", "values": {"<field>": "<text>"}}` | Interpolates `{field_name}` placeholders inside the option's `pipeline_override` (`pipeline_type: "int"` falls back to `0` when empty; `verify` checks non-empty values when `min_filled > 0`) |

Cases on `select` and `switch` options can declare nested `option: ["ChildOptionKey"]` arrays (for example, `Nav_Mode` case `custom` reveals `Nav_CustomNpc`, and `CoastalFishing_CustomStop` case `Yes` reveals `CoastalFishing_CustomStopLimits`). Resolvers traverse nested `cases[].option` recursively when collecting a task's valid option keys.

## Global, Setting & Resident Assist Options

### Global Settings Panels (`global_option` & `setting`)

Runtime & Hotkeys contains the `game_keys`, `pickup_assist` and `rhythm_assist` groups, including `AssistPickupMode`, `AssistRhythmAudio` and `AssistRhythmFreePress`. They remain in `globalOptionValues`. The `game_engine` group also includes `DirectMLAcceleration` and `PlayerPositionCalibration`. The `task_behavior` group includes `NetworkReconnect` with its nested limits. The `petit_macos` controller adds the collapsed `macos_host` group for `MacOSHost`.

| Option Key | File & Setting Panel | Type | Allowed Values / Fields | Default | Target Override Node |
| --- | --- | --- | --- | --- | --- |
| `GameKey_Skip` | `options/GameKeys.json` (`game_keys`) | `select` | `f`, `space`, `mouse_left` | `"f"` | `Obsyc_Key_Skip` |
| `AssistDialogueChoice` | `options/GameKeys.json` (`game_keys`) | `select` | `first`, `single`, `pause` | `"first"` | `Obsyc_Assist_DialogueChoice` |
| `AssistDialogueChoiceSkipNpc` | `options/GameKeys.json` (`game_keys`) | `switch` | `Yes`, `No` | `"Yes"` | `Obsyc_Assist_DialogueChoice` |
| `AssistDialogueChoiceBlacklist` | `options/GameKeys.json` (`game_keys`) | `input` | `keywords` (string) | `""` | `Obsyc_Assist_DialogueChoice` |
| `FocusLostBehavior` | `options/Runtime.json` (`task_behavior`) | `select` | `Pause`, `Return`, `Background` | `"Pause"` | `Obsyc_FocusLost` |
| `TaskKeepAwake` | `options/Runtime.json` (`task_behavior`, Windows only) | `select` | `Off`, `System`, `Display` | `"System"` | — |
| `TaskUidMask` | `options/Runtime.json` (`uid_cover`, Windows only) | `switch` | `Yes` (sub-option `TaskUidMaskStyle`), `No` | `"Yes"` | — |
| `TaskUidMaskStyle` | `options/Runtime.json` (sub-option of `TaskUidMask`, Windows only) | `select` | `black`, `white`, `custom` (sub-option `TaskUidMaskColor`), `mosaic` (its `description`, the risk of a mode other than a solid color, shows below the select in red while chosen, as `caution: true` asks) | `"black"` | — |
| `TaskUidMaskColor` | `options/Runtime.json` (sub-option of `TaskUidMaskStyle`, Windows only) | `input` | `color` (`input_type: "color"`; `#RRGGBB` or `#RGB`, the `#` optional) | `"#808080"` | — |
| `GameDisplayProfile` | `options/Runtime.json` (`game_engine`) | `select` | `Windowed16x9`, `Fullscreen16x10` | `"Windowed16x9"` | `Obsyc_DisplayProfile` |
| `MouseMotionSpeed` | `options/Runtime.json` (`task_behavior`) | `select` | `Instant`, `Brisk`, `Natural`, `Relaxed` | `"Instant"` | `Obsyc_MouseMotion` |
| `AssistPickupAllowPick` | `tasks/Exploration.json` (`pickup_assist`) | `switch` | `Yes`, `No` | `"Yes"` | `Obsyc_Assist_PickupFilter` |
| `AssistPickupAllowHarvest` | `tasks/Exploration.json` (`pickup_assist`) | `switch` | `Yes`, `No` | `"No"` | `Obsyc_Assist_PickupFilter` |
| `AssistPickupAllowSnowball` | `tasks/Exploration.json` (`pickup_assist`) | `switch` | `Yes`, `No` | `"No"` | `Obsyc_Assist_PickupFilter` |
| `AssistPickupAllowOpen` | `tasks/Exploration.json` (`pickup_assist`) | `switch` | `Yes`, `No` | `"No"` | `Obsyc_Assist_PickupFilter` |
| `AssistPickupWhitelist` | `tasks/Exploration.json` (`pickup_assist`) | `input` | `keywords` (string) | `""` | `Obsyc_Assist_PickupFilter` |
| `AssistPickupBlacklist` | `tasks/Exploration.json` (`pickup_assist`) | `input` | `keywords` (string) | `""` | `Obsyc_Assist_PickupFilter` |
| `AssistRhythmAudio` | `tasks/Exploration.json` (`rhythm_assist`) | `switch` | `Yes`, `No` | `"Yes"` | `Obsyc_Assist_Rhythm_Audio` |
| `AssistRhythmFreePress` | `tasks/Exploration.json` (`rhythm_assist`) | `switch` | `Yes`, `No` | `"No"` | `Obsyc_Assist_Rhythm_FreePress` |

`options/GameKeys.json` also defines four per-task keybind selectors (`GameKey_Phone` default `"esc"` with `esc|tab|p|f1`; `GameKey_Map` default `"m"` with `m|tab|g`; `GameKey_Backpack` default `"e"` with `e|b|i|tab`; `GameKey_Interact` default `"f"` with `f|e`). Note that `set_game_keys` in `src/obsyc/mcp/mutations.py` only modifies keys present in `global_option` that start with `GameKey` (currently `GameKey_Skip`, `GameKey_Phone`, `GameKey_Map`, `GameKey_Backpack`, and `GameKey_Interact`).

### Resident Assist Switches (`tasks/Exploration.json`)

Resident Assist items are `switch` options (`Yes` / `No`), each overriding its `Obsyc_Assist_*` settings carrier node in `resource/pipeline/exploration.json`:

| Option Key | English Label | Default | Target Override Node |
| --- | --- | --- | --- |
| `AssistDialogue` | Auto-Dialogue | `"Yes"` | `Obsyc_Assist_Dialogue` |
| `AssistPlanetGift` | Auto gift | `"No"` | `Obsyc_Assist_PlanetGift` |
| `AssistPickup` | Auto-Pickup | `"No"` | `Obsyc_Assist_Pickup` |
| `AssistFishing` | Auto-Reel Fishing | `"No"` | `Obsyc_Assist_Fishing` |
| `AssistAutoEat` | Auto-Eat Food | `"No"` | `Obsyc_Assist_AutoEat` |
| `AssistAutoJump` | Auto-Jump | `"No"` | `Obsyc_Assist_AutoJump` |
| `AssistItemLabels` | Item labels | `"No"` | `Obsyc_Assist_ItemLabels` |
| `AssistFlowerPairs` | Flower pairs | `"No"` | `Obsyc_Assist_FlowerPairs` |
| `AssistAutoSprint` | Auto-Sprint | `"No"` | `Obsyc_Assist_AutoSprint` |
| `AssistAutoCatch` | Auto-Clamming | `"No"` | `Obsyc_Assist_AutoCatch` |
| `AssistAutoBug` | Auto-Bug Catching | `"No"` | `Obsyc_Assist_AutoBug` |
| `AssistHarvestStats` | Resident Harvest Stats | `"Yes"` | `Obsyc_Assist_HarvestStats` |
| `AssistRhythm` | Auto-Rhythm Challenge | `"No"` | `Obsyc_Assist_Rhythm` |
| `AssistCooking` | Cooking Assist | `"No"` | `Obsyc_Assist_Cooking` |
| `AssistCrafting` | Crafting Assist | `"No"` | `Obsyc_Assist_Crafting` |
| `AssistFertilizerReminder` | Fertilizer Reminder | `"No"` | `Obsyc_Assist_FertilizerReminder` |
| `AssistFootprints` | Footprints Auto-Claim | `"No"` | `Obsyc_Assist_Footprints` |
| `AssistEncyclopedia` | Auto-Claim Omnidex Rewards | `"No"` | `Obsyc_Assist_Encyclopedia` |

## Task-Specific Options Reference

### Production Tasks

| Option Key | Task(s) | Type | Cases / Input Fields (`verify`) | Default |
| --- | --- | --- | --- | --- |
| `StartGameProgram` | `start_game` | `input` | `path` | `""` |
| `StartGameTimeout` | `start_game` | `input` | `seconds` (`^(?:[3-9][0-9]\|[1-8][0-9]{2}\|900)$`, 30-900 s) | `"900"` |
| `Mail_DeleteRead` | `claim_mail` | `select` | `keep`, `delete` | `"keep"` |
| `Nav_Mode` | `auto_navigate` | `select` | `bazaar`, `aisashani`, `custom` (reveals `Nav_CustomNpc`) | `"bazaar"` |
| `Nav_CustomNpc` | `auto_navigate` | `input` | `npc_name` | `"艾莎莎尼"` |
| `Redeem_UseBuiltin` | `redeem_codes` | `switch` | `Yes`, `No` | `"Yes"` |
| `Redeem_Codes` | `redeem_codes` | `input` | `codes` | `""` |
| `CoastalFishing_MaxCatches` | `fishing_coastal` | `select` | `unlimited`, `20`, `50`, `100` | `"unlimited"` |
| `CoastalFishing_CustomStop` | `fishing_coastal` | `switch` | `Yes` (reveals `CoastalFishing_CustomStopLimits`), `No` | `"No"` |
| `CoastalFishing_CustomStopLimits` | `fishing_coastal` | `input` | `target_catches`, `max_duration_minutes` (`^[1-9][0-9]*$`, `min_filled: 1`) | `""` / `""` |
| `CoastalFishing_AutoRecover` | `fishing_coastal` | `switch` | `Yes` (reveals `CoastalFishing_UseStarCode` -> `CoastalFishing_StarCode`, Windows only), `No` | `"No"` |
| `CoastalFishing_TargetQuality` | `fishing_coastal` | `select` | `all`, `gold_priority`, `gold_only` | `"all"` |
| `CoastalFishing_AutoEat` | `fishing_coastal` | `switch` | `Yes`, `No` | `"Yes"` |
| `CoastalFishing_RecordHarvest` | `fishing_coastal` | `switch` | `Yes`, `No` | `"Yes"` |
| `BazaarFishing_MaxCatches` | `fishing_bazaar_bridge` | `select` | `unlimited`, `20`, `50`, `100` | `"unlimited"` |
| `BazaarFishing_AvoidCompetition` | `fishing_bazaar_bridge` | `switch` | `Yes`, `No` | `"Yes"` |
| `BazaarFishing_AutoEat` | `fishing_bazaar_bridge` | `switch` | `Yes`, `No` | `"Yes"` |
| `BazaarFishing_RecordHarvest` | `fishing_bazaar_bridge` | `switch` | `Yes`, `No` | `"Yes"` |
| `Inspect_Tag` | `inspect_daily_ui` | `input` | `tag` | `"fishing"` |
| `AutoCook_MaxQuality` | `auto_cook` | `select` | `white`, `blue`, `purple`, `gold` | `"blue"` |
| `AutoCook_MaxRounds` | `auto_cook` | `select` | `unlimited` (`0`), `5`, `10`, `20`, `50`, sent as `max_rounds`; `custom` (reveals `AutoCook_CustomRounds`), `portions` (reveals `AutoCook_SelectedPortions`); shown only with `AutoCook_Scope` set to `selected` | `"unlimited"` |
| `AutoCook_Scope` | `auto_cook` | `select` | `selected` (empties `plan`, reveals `AutoCook_MaxRounds`), `plan` (reveals `AutoCook_Plan`, `AutoCook_MaxStars`, `AutoCook_Reserve`) | `"selected"` |
| `AutoCook_SelectedPortions` | `auto_cook` | `input` | `portions` (`pipeline_type: "int"`, `^[1-9][0-9]{0,2}$`), sent as `max_portions`: how many portions of the selected dish to cook; shown only with `AutoCook_MaxRounds` set to `portions` | `"5"` |
| `AutoCook_Plan` | `auto_cook` | `input` | `plan` (`input_type: "cooking_plan"`) stores a JSON array as text. Each entry has a recipe ID (`recipe`) and a portion count (`portions`), with optional `materials` and `followPrevious`. See the rules below the table. | `"[]"` |
| `AutoCook_MaxStars` | `auto_cook` | `select` | `1` (1★ only), `2` (2★ and below), `3` (any stars), sent as `max_stars`; limits only the ingredients chosen in the plan, and an ingredient with a star range of its own in `AutoCook_Reserve` follows its own | `"3"` |
| `AutoCook_Reserve` | `auto_cook` | `input` | `reserve` (`input_type: "cooking_reserve"`) stores a JSON object as text, keyed by material ID or by a whole kind of ingredients (such as `all_fish`, see `resource/data/ingredient_kinds.json`). Each entry sets `keep` by star level. An individual ingredient can also set `stars`. | `"{}"` |
| `AutoCook_StopWhenFull` | `auto_cook` | `switch` | `Yes`, `No` | `"No"` |
| `ValueCook_Least` | `value_cook` | `select` | `best` (+0.4 only), `good` (+0.2 and up), `even` (0 and up), sent as `least` | `"best"` |
| `ValueCook_Portions` | `value_cook` | `input` | `portions` (`pipeline_type: "int"`, 0–999), sent as `max_portions`; 0 means no limit | `"0"` |
| `ValueCook_Fruit` | `value_cook` | `select` | `tree` (Plum, Mango), `islet_tree` (Apple, Avocado, Cactus Fruit), `crop` (Strawberry, Pineapple, Melon), `bred` (Dragon Fruit, Passion Fruit, and Strange, Plump and Dreamcrown fruit), `limited` (Blueberry), sent as `fruit`. The values of these four options are the tiers in `resource/data/ingredient_tiers.json`; each includes those before it | `"tree"` |
| `ValueCook_Vegetable` | `value_cook` | `select` | `bamboo` (Bamboo Shoot), `crop` (common crops), `mushroom` (mushrooms), `bred` (Garlic, and Strange, Plump and Dreamcrown vegetables), sent as `vegetable` | `"crop"` |
| `ValueCook_Fish` | `value_cook` | `select` | `home` (common lake and sea fish), `beach` (beachcombing seafood), `islet` (from the permanent islets), `limited` (from the Season of Snowfall), sent as `fish` | `"home"` |
| `ValueCook_Flower` | `value_cook` | `select` | `shop` (with seeds in the shop), `islet` (from the permanent islets), `bred` (bred colors), `limited` (Winter Adonis), sent as `flower` | `"shop"` |
| `ValueCook_MaxQuality` | `value_cook` | `select` | `white`, `blue`, `purple`, `gold`, sent as `max_quality` | `"white"` |
| `ValueCook_MaxStars` | `value_cook` | `select` | `1` (1★ only), `2` (2★ and below), `3` (any stars), sent as `max_stars` | `"2"` |
| `ValueCook_Keep` | `value_cook` | `input` | `keep` (`pipeline_type: "int"`, 0–999): how many of each ingredient to keep at each star level | `"0"` |
| `ValueCook_Preview` | `value_cook` | `switch` | `Yes`, `No` | `"No"` |
| `ShopBuy_Items` | `shop_bulk_buy` | `checkbox` | `meat`, `egg`, `milk` | All 3 checked |
| `ShopBuy_Loops` | `shop_bulk_buy` | `select` | `5`, `10`, `20`, `30`, `50`, `custom` (reveals `ShopBuy_CustomLoops`) | `"10"` |
| `ShopBuy_CustomLoops` | `shop_bulk_buy` | `input` | `custom_loops` (`^[1-9][0-9]{0,2}$`, `pipeline_type: "int"`, 1-999) | `"15"` |
| `CloseGame_Mode` | `close_game` | `select` | `graceful_then_force`, `graceful_only` | `"graceful_then_force"` |

**Auto-Cooking plans and reserves**

- New dishes default to 5 portions. Set `portions` to 1–999 for a fixed target. Entering 0 in the editor skips the dish and saves the string `"skip"`. Entering `-1` or `inf`, or pressing Down at 0, displays ∞ and saves the number `-1`. Cooking continues until the usable ingredients run out. Legacy numeric `0` still means ∞.
- Each slot in `materials` accepts a material ID, an array of alternatives, or `null` for the game's choice. A group reference `"group:<group>"` can replace any ID. `followPrevious` lists the zero-based indices of slots that follow earlier choices. In `{"recipe":"时鱼汤","portions":5,"materials":["41002","41002"],"followPrevious":[1]}` the second slot follows the nearest earlier slot with the same set of candidates. The editor updates `materials` so the agent can use the resolved choices directly.
- For example, `reserve` can be `{"all_fish":{"keep":{"1":10,"2":-1}},"41002":{"stars":[1,2],"keep":{"1":15}}}`. Each `keep` value for levels `"1"`–`"3"` is 0–999 (default 0) or `-1` for ∞ (keep all). A whole kind takes only `keep`. At each level, the agent keeps the larger of the two amounts for each ingredient, with ∞ taking precedence. An ingredient's `stars` overrides `max_stars`. Ingredients without star levels use only `"0"` and omit `stars`. Legacy `{"material ID":4}` still reserves a total across all levels.
- A target may exceed available stock. For multiple choices with complete inventory records, quality, allowed star levels and reserves determine the maximum portions. Slots count shared stock once. This limit applies to the run and leaves the saved target intact. Incomplete records defer the check to ingredient selection.
- The Auto-Explore tab sends `target: "unlock"` with `portions: 0` and the task parameter `explore: true` to explore only. Auto-Cooking cooks learned dishes only. It skips and logs legacy `unlock` entries with zero portions and cooks those with positive counts as usual.

### Development Placeholder Options (`tasks/Daily.json`)

These 10 options belong to the `[daily]` placeholder tasks (`daily_routine`, `crop_market_check`) and remain under development:

| Option Key | Type | Cases | Default |
| --- | --- | --- | --- |
| `Daily_Modules` | `checkbox` | `vip_card`, `activity_center`, `daily_shop`, `little_corner`, `letter_box`, `lemi_footprints` | All 6 checked |
| `Daily_T1_Modules` | `checkbox` | `scarecrow_farm`, `star_express`, `crop_market`, `galactic_bazaar`, `footprint_router` | All 5 checked |
| `Daily_T2_Modules` | `checkbox` | `rebel_stone`, `npc_social`, `luca_tree` | `[]` |
| `Daily_BuyStarAnchors` | `select` | `0`, `1`, `3` | `"0"` |
| `Daily_CropMarketMinRatio` | `select` | `0`, `150`, `200` | `"0"` |
| `Daily_StarExpressMaxOrders` | `select` | `1`, `2`, `3` | `"3"` |
| `Daily_ReturnHome` | `switch` | `Yes`, `No` | `"Yes"` |
| `Daily_SkipCompletedToday` | `switch` | `Yes`, `No` | `"No"` |
| `Daily_LittleCornerBrowseCount` | `select` | `3`, `5`, `8` | `"5"` |
| `Daily_DeleteReadMail` | `switch` | `Yes`, `No` | `"No"` |

## Additional tasks and options

`Nav_Mode`, `NpcChat_Target` and `NpcChat_Rounds` reveal `Nav_CustomNpc`, `NpcChat_CustomName` and `NpcChat_CustomRounds` respectively only for the `custom` case.

| Name | Label | Fragment | Type | Entry | Options |
| --- | --- | --- | --- | --- | --- |
| `start_game_macos` | Launch Game | `tasks/StartGame.json` | pretask | `Obsyc_StartGame` | `StartGameProgram`, `StartGameTimeout` |
| `npc_chat` | Auto-Chat with Neighbor | `tasks/Routine.json` | task | `Obsyc_NpcChat` | `NpcChat_Target`, `NpcChat_CustomName`, `NpcChat_Rounds`, `NpcChat_CustomRounds`, `NpcChat_NavMode` |
| `npc_visit` | Neighbor visit | `tasks/Routine.json` | task | `Obsyc_NpcVisit` | `NpcVisit_Travel`, `NpcVisit_AcceptRequests`, `NpcVisit_Unknown`, `NpcVisit_EditMatrix` |
| `star_visit` | Visit by Star Code | `tasks/Routine.json` | task | `Obsyc_StarVisit` | `StarVisit_Code` |
| `fishing_inland_lake` | Pond Auto-Fishing | `tasks/Fishing.json` | task | `Obsyc_InlandLakeFishing` | `InlandLakeFishing_MaxCatches`, `InlandLakeFishing_CustomStop`, `InlandLakeFishing_IntervalNotify`, `SharedFishing_NoCatchNotify`, `InlandLakeFishing_NoCatchStop`, `InlandLakeFishing_TargetQuality`, `InlandLakeFishing_PatrolStrategy`, `InlandLakeFishing_CastStrategy`, `InlandLakeFishing_LineModel`, `InlandLakeFishing_RouteEndMode`, `InlandLakeFishing_EnableSprint`, `InlandLakeFishing_SunHours`, `InlandLakeFishing_AutoEat`, `InlandLakeFishing_RecordHarvest`, `InlandLakeFishing_AutoRadiantScreenshot`, `InlandLakeFishing_AutoClaimFootprints`, `InlandLakeFishing_KnockSound`, `InlandLakeFishing_AutoAcceptVisit` |
| `pier_bypass_test` | Wooden Pier Round-Trip Test (No Fishing) | `tasks/Fishing.json` | task | `Obsyc_PierBypassTest` | `PierBypassTest_Mode`, `PierBypassTest_PostPassDistance` |
| `glen_auto_select_daily_fish` | Select Today's Catch at Glenn's Goods | `tasks/GlenSell.json` | task | `Obsyc_GlenAutoSelectDailyFish` | `GlenSell_QuotaMode`, `GlenSell_ExcludeUndonated`, `GlenSell_ExcludeRadiant`, `GlenSell_ReserveCount` |
| `shop_item_scan` | Scan Items at Glenn's Goods | `tasks/ShopItemScan.json` | task | `Obsyc_ShopItemScan` | `ShopItemScan_PublishIdentity` |
| `recipe_explore` | Recipe discovery and hints | `tasks/Cooking.json` | task | `Obsyc_RecipeExplore` | `RecipeExplore_Mode`, `RecipeExplore_MaxQuality`, `RecipeExplore_Reserve`, `RecipeExplore_MaxRuns`, `RecipeExplore_ConfirmRare`, `RecipeExplore_Rescan` |
| `tree_chopping` | Auto Tree Chopping | `tasks/TreeChopping.json` | task | `Obsyc_TreeChopping` | `TreeChopping_Route`, `TreeChopping_IntervalNotify` |
| `tree_chopping_pickup` | Pick Up Tree Drops | `tasks/TreeChopping.json` | task | `Obsyc_TreeChoppingPickup` | — |
| `island_map_init` | Island Map Init / Rebuild (Automated Scan) | `tasks/Gathering.json` | task | `Obsyc_IslandMapInit` | `MapSource`, `FlatMapDir`, `GameCacheRoot`, `IslandMap_PreserveOverrides`, `IslandMap_ExportDiagnostic` |
| `island_map_update` | Island Map Update (Automated Incremental Scan) | `tasks/Gathering.json` | task | `Obsyc_IslandMapUpdate` | `IslandMap_ExportDiagnostic` |
| `map_player_locate` | Map Player Locator Test | `tasks/Navigation.json` | task | `Obsyc_MapPlayerLocate` | `MapLocate_TargetName`, `MapLocate_CloseOnFinish` |
| `minimap_goto` | Minimap Point-to-Point Navigation Test | `tasks/Navigation.json` | task | `Obsyc_MinimapGoto` | — |
| `coastal_route_test` | Auto Coastal Patrol Route & Sea-Facing Walk Test | `tasks/Navigation.json` | task | `Obsyc_CoastalRouteTest` | — |

| Section | Label | Options |
| --- | --- | --- |
| `game_keys` | Game Keybinds & Dialogue Assist | `GameKey_Skip`, `GameKey_Phone`, `GameKey_Map`, `GameKey_Backpack`, `GameKey_Interact`, `AssistDialogueChoice`, `AssistDialogueChoiceSkipNpc`, `AssistDialogueChoiceBlacklist` |
| `game_engine` | Display & Vision Engine | `GameDisplayProfile`, `DirectMLAcceleration`, `PlayerPositionCalibration` |
| `uid_cover` | UID cover (shown on the Overlays page) | `TaskUidMask` |
| `task_behavior` | Task Execution Policy | `FocusLostBehavior`, `TaskKeepAwake`, `MouseMotionSpeed`, `NetworkReconnect` |
| `macos_host` | macOS Game Host | `MacOSHost` |
| `pickup_assist` | Auto-Pickup Filter | `AssistPickupMode`, `AssistPickupAllowPick`, `AssistPickupAllowHarvest`, `AssistPickupAllowSnowball`, `AssistPickupAllowOpen`, `AssistPickupWhitelist`, `AssistPickupBlacklist` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `GameKey_Phone` | Phone Key | select | esc | `esc`, `tab`, `p`, `f1` |
| `GameKey_Map` | Map Key | select | m | `m`, `tab`, `g` |
| `GameKey_Backpack` | Backpack Key | select | e | `e`, `b`, `i`, `tab` |
| `GameKey_Interact` | Interact Key | select | f | `f`, `e` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `IslandMap_PreserveOverrides` | Preserve Overrides on Rebuild | switch | Yes | `Yes`, `No` |
| `IslandMap_ExportDiagnostic` | Export Diagnostic Map | switch | Yes | `Yes`, `No` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `StarVisit_Code` | Destination Star Code | input | — | `star_code` |
| `NpcChat_Target` | Target Neighbor | select | yunguo | `yunguo`, `mianduoli`, `huanxue`, `yizuoqi`, `duojielang`, `manman`, `rebeier`, `heyu`, `safeili`, `hapeinuo`, `tika`, `naleina`, `bayan`, `aisashani`, `mobai`, `gelian`, `moersi`, `custom` |
| `NpcChat_CustomName` | Custom Neighbor Name | input | — | `custom_name` |
| `NpcChat_Rounds` | Chat Rounds | select | rounds_5 | `rounds_1`, `rounds_3`, `rounds_5`, `rounds_10`, `rounds_20`, `rounds_50`, `rounds_150`, `rounds_250`, `custom`, `rounds_0` |
| `NpcChat_CustomRounds` | Custom Chat Rounds | input | — | `rounds` |
| `NpcChat_NavMode` | Locate Mode | select | auto | `auto`, `nearby_only` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `SharedFishing_NoCatchNotify` | Alert after 5 minutes without a catch | switch | No | `Yes`, `No` |
| `CoastalFishing_IntervalNotify` | Interval notifications | switch | No | `Yes`, `No` |
| `CoastalFishing_IntervalMinutes` | Notification interval (minutes) | input | — | `minutes` |
| `CoastalFishing_NoCatchStop` | Stop When No Fish Are Caught | input | — | `minutes` |
| `CoastalFishing_UseStarCode` | Use a Star Code for Auto-Recovery | switch | No | `Yes`, `No` |
| `CoastalFishing_StarCode` | Destination Star Code | input | — | `star_code` |
| `CoastalFishing_AutoRadiantScreenshot` | Auto-save Radiant Catch Screenshots | switch | No | `Yes`, `No` |
| `CoastalFishing_RadiantScreenshotDir` | Screenshot Folder | input | — | `directory` |
| `CoastalFishing_RadiantScreenshotMaskUid` | Hide UID in Screenshots | switch | Yes | `Yes`, `No` |
| `CoastalFishing_AutoClaimFootprints` | Auto-Claim Loomix Footprints | switch | No | `Yes`, `No` |
| `CoastalFishing_AutoClaimFootprintsMode` | Footprints Claim Strategy | select | realtime | `realtime`, `scheduled`, `periodic` |
| `CoastalFishing_AutoClaimFootprintsTime` | Daily Claim Time (UTC+8) | input | — | `time` |
| `CoastalFishing_AutoClaimFootprintsInterval` | Claim Interval (UTC+8) | select | hourly | `hourly`, `half_hourly` |
| `CoastalFishing_MotionLead` | Fish Motion Prediction | switch | No | `Yes`, `No` |
| `CoastalFishing_CastStrategy` | Cast Strategy | select | flick_cast | `flick_cast`, `center_recheck`, `adaptive_flick`, `independent_reticle` |
| `CoastalFishing_PierBypassMode` | Pier Bypass Mode | select | contour_2d | `contour_2d`, `3dof` |
| `CoastalFishing_SprintMode` | Patrol Sprint Mode | select | smart | `smart`, `always` |
| `BazaarFishing_IntervalNotify` | Interval notifications | switch | No | `Yes`, `No` |
| `BazaarFishing_IntervalMinutes` | Notification interval (minutes) | input | — | `minutes` |
| `InlandLakeFishing_MaxCatches` | Target Catch Count | select | unlimited | `unlimited`, `20`, `50`, `100` |
| `InlandLakeFishing_CustomStop` | Custom Stop Condition | switch | No | `Yes`, `No` |
| `InlandLakeFishing_CustomStopLimits` | Stop Thresholds (Fill at Least One) | input | — | `target_catches`, `max_duration_minutes` |
| `InlandLakeFishing_IntervalNotify` | Interval notifications | switch | No | `Yes`, `No` |
| `InlandLakeFishing_IntervalMinutes` | Notification interval (minutes) | input | — | `minutes` |
| `InlandLakeFishing_NoCatchStop` | Stop When No Fish Are Caught | input | — | `minutes` |
| `InlandLakeFishing_TargetQuality` | Fish Shadow Priority | select | all | `all`, `gold_priority`, `gold_only` |
| `InlandLakeFishing_PatrolStrategy` | Route Strategy | select | white_line | `white_line`, `white_line_legacy`, `water_edge`, `inner_bank` |
| `InlandLakeFishing_MotionLead` | Fish Motion Prediction | switch | No | `Yes`, `No` |
| `InlandLakeFishing_CastStrategy` | Cast Strategy | select | predictive_flick | `predictive_flick`, `flick_cast`, `center_recheck`, `adaptive_flick`, `independent_reticle` |
| `InlandLakeFishing_LineModel` | White-Line Patrol Model | select | v7 | `v7`, `v6`, `v4` |
| `InlandLakeFishing_RouteEndMode` | Route Dead-End Behavior | select | turnaround | `turnaround`, `stop` |
| `InlandLakeFishing_EnableSprint` | Auto-Sprint on Patrol | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_SunHours` | In-game Daylight (Sunrise / Sunset) | input | — | `sunrise`, `sunset` |
| `InlandLakeFishing_AutoEat` | Auto-Eat Food at 0 Strength | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_RecordHarvest` | Log Caught Fish Names | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_AutoRadiantScreenshot` | Auto-save Radiant Catch Screenshots | switch | No | `Yes`, `No` |
| `InlandLakeFishing_RadiantScreenshotDir` | Screenshot Folder | input | — | `directory` |
| `InlandLakeFishing_RadiantScreenshotMaskUid` | Hide UID in Screenshots | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_KnockSound` | Hook-Knock Sound Detection (Re-cast When No Knock Before Timeout) | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_KnockSoundWait` | Knock-Sound Wait Time (Seconds) | input | — | `seconds` |
| `InlandLakeFishing_AutoAcceptVisit` | Auto-approve Planet Visit Requests from Whitelisted Friends | switch | No | `Yes`, `No` |
| `InlandLakeFishing_VisitWhitelist` | Visit Request Whitelist (Friend Nicknames) | input | — | `keywords` |
| `InlandLakeFishing_AutoClaimFootprints` | Auto-Claim Loomix Footprints | switch | No | `Yes`, `No` |
| `InlandLakeFishing_AutoClaimFootprintsMode` | Footprints Claim Strategy | select | realtime | `realtime`, `scheduled`, `periodic` |
| `InlandLakeFishing_AutoClaimFootprintsTime` | Daily Claim Time (UTC+8) | input | — | `time` |
| `InlandLakeFishing_AutoClaimFootprintsInterval` | Claim Interval (UTC+8) | select | hourly | `hourly`, `half_hourly` |
| `CoastalPatrolTest_Profile` | Patrol & Bypass Rule Set | select | contour_2d | `contour_2d`, `contour_2d_walk`, `current`, `no_sprint`, `v0118`, `v0117` |
| `PierBypassTest_Mode` | Pier Bypass Mode | select | contour_2d | `contour_2d`, `3dof` |
| `PierBypassTest_PostPassDistance` | Post-Pier Run-Out Duration | select | normal | `short`, `normal`, `long` |
| `CoastalFishing_CastAimAutoCalibrate` | Auto-calibrate casting on first use | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_CastAimAutoCalibrate` | Auto-calibrate casting on first use | switch | Yes | `Yes`, `No` |
| `CoastalFishing_CastAimAdaptivePredict` | Lead for moving fish | switch | Yes | `Yes`, `No` |
| `InlandLakeFishing_CastAimAdaptivePredict` | Lead for moving fish | switch | Yes | `Yes`, `No` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `GlenSell_QuotaMode` | Selection Quota Mode | select | today_quota | `today_quota`, `unlimited`, `all_species` |
| `GlenSell_ExcludeUndonated` | Exclude Undonated Creatures | switch | Yes | `Yes`, `No` |
| `GlenSell_ExcludeRadiant` | Exclude Radiant Individuals | switch | Yes | `Yes`, `No` |
| `GlenSell_ReserveCount` | Inventory Reserve Count | input | — | `reserve_count` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `ShopItemScan_PublishIdentity` | Aggregator Publish Identity | input | — | `author_name`, `star_code`, `author_uid` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `RecipeExplore_Mode` | Scope | select | hint | `hint`, `current`, `pending`, `catalog` |
| `RecipeExplore_Reserve` | Reserve per stack | input | — | `reserve` |
| `RecipeExplore_MaxRuns` | Max cooking attempts per run | input | — | `max_runs` |
| `RecipeExplore_ConfirmRare` | Allow automatic use of purple and gold ingredients | switch | No | `Yes`, `No` |
| `RecipeExplore_Rescan` | Rescan before free cooking | switch | No | `Yes`, `No` |
| `RecipeExplore_MaxQuality` | Ingredient quality limit | select | blue | `white`, `blue`, `purple`, `gold` |
| `AutoCook_MaxBatch` | Auto-Max Batch Quantity per Round (5x) | switch | Yes | `Yes`, `No` |
| `AutoCook_CustomRounds` | Custom Cooking Rounds | input | — | `rounds` |
| `AutoCook_MiracleFeastScreenshot` | Auto-save Miracle Feast Screenshots | switch | No | `Yes`, `No` |
| `AutoCook_MiracleFeastScreenshotDir` | Screenshot Folder | input | — | `directory` |
| `AutoCook_MiracleFeastScreenshotMaskUid` | Hide UID in Screenshots | switch | Yes | `Yes`, `No` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `TreeChopping_IntervalNotify` | Interval notifications | switch | No | `Yes`, `No` |
| `TreeChopping_IntervalMinutes` | Notification interval (minutes) | input | — | `minutes` |
| `TreeChopping_Route` | Route Layout | select | line | `line`, `low_angle_backward`, `blind`, `orchard_select` |
| `TreeChopping_LowAnglePitchUp` | Low-Angle Normalized Pitch (0–1) | input | — | `pitch_u` |
| `TreeChopping_ChopHold` | Swing Hold Time (s) | input | — | `seconds` |
| `TreeChopping_LineWalk` | Walking Mode | select | forward | `forward`, `side_left`, `side_right` |
| `TreeChopping_SunHours` | In-game Daylight (Sunrise / Sunset) | input | — | `sunrise`, `sunset` |
| `TreeChopping_AutoPickup` | Auto Pickup | switch | Yes | `Yes`, `No` |
| `TreeChopping_PickupOnMove` | Pick Up Along the Way | switch | No | `Yes`, `No` |
| `TreeChopping_AutoEat` | Auto-Eat Food at 0 Strength | switch | Yes | `Yes`, `No` |
| `TreeChopping_BlindSide` | First column side | select | right | `right`, `left` |
| `TreeChopping_BlindLayout` | Grid and route | input | — | `rows`, `columns`, `spacing`, `across`, `bridge` |
| `TreeChopping_BlindTiming` | Key holds (ms) | input | — | `up_ms`, `down_ms`, `side_ms`, `turn_ms`, `pickup_ms` |
| `TreeChopping_BlindWait` | Chop and pickup delays (ms) | input | — | `turn_wait_ms`, `face_wait_ms`, `pickup_wait_ms` |
| `TreeChopping_BlindChopHold` | Swing Hold Time (s) | input | — | `seconds` |
| `TreeChopping_OrchardCode` | Select trees or scan | input | — | `code` |
| `TreeChopping_OrchardHeading` | Camera direction | select | north | `north`, `south` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `MapLocate_TargetName` | Target Player Name (Optional) | input | — | `target_name` |
| `MapLocate_CloseOnFinish` | Close Map on Finish | switch | No | `Yes`, `No` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `AutoRecovery_UseStarCode` | Use a Star Code for Auto-Recovery | switch | No | `Yes`, `No` |
| `AutoRecovery_StarCode` | Destination Star Code | input | — | `star_code` |
| `AutoRecovery_CustomMovement` | Custom Movement After Returning Home | switch | Yes | `Yes`, `No` |
| `AutoRecovery_Movements` | Movement Steps | input | — | `steps` |

| Key | Label | Type | Default case | Cases or inputs |
| --- | --- | --- | --- | --- |
| `CustomMovement_Movements` | Movement Steps | input | — | `steps` |
