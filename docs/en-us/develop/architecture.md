# Architecture

Obsyc runs as a single desktop process (`Obsyc.exe`, built from the Tauri 2 Rust binary `mxu.exe`) paired with an isolated Python 3.12.10 Agent child process managed through ObsycFramework IPC.

## Four-Layer System Diagram

```text
+-------------------------------------------------------------------------+
|  Desktop UI (React 19 + TypeScript + Zustand)  &  Remote Browser SPA    |
|  - Task queue, 8 accent themes, fishing stats, offline workbenches      |
+------------------------+------------------------------+-----------------+
                         | Tauri IPC                    | HTTP / WS (:12701)
                         v                              v
+-------------------------------------------------------------------------+
|  Tauri 2 Rust Host (client/src-tauri, binary: mxu)                      |
|  - commands/* (Tauri IPC)      - Axum Web Server + /ws broadcast        |
|  - WH_MOUSE_LL mouse_guard     - HDR WGC FP16 + D3D11 CS Tonemap Proxy  |
|  - Incremental updater & multi-mirror speed switcher  - Sentry (no PII) |
+------------------------------------+------------------------------------+
                                     | C FFI + ControllerBound RAII
                                     v
+-------------------------------------------------------------------------+
|  ObsycFramework 5.14.2 (obsycfw/*.dll)                                      |
|  - Win32Controller (FramePool + Seize) or CustomController (HDR BGR)    |
|  - Resource bundle (pipeline/*.json + PP-OCRv6 small) at 720p short side|
+------------------------------------+------------------------------------+
                                     | AgentServer Unix/Win32 socket IPC
                                     v
+-------------------------------------------------------------------------+
|  Python 3.12.10 Agent (python -m obsyc.agent)                         |
|  - registration.py (@agent_action / @agent_recognition + FailureEvidence|
|  - task_control.py (ForegroundSession) & mouse_guard.py (SHM client)    |
|  - ort_ctypes.py v2 -> obsycfw/onnxruntime_obs.dll (fish_det, coastal_seg)|
|  - navigation/ (6 modules), fishing/cooking/daily/resident-assist loops |
+-------------------------------------------------------------------------+

External setup sidecar (src/obsyc/mcp/):
  AI Client  <-- stdio JSON-RPC 2.0 -->  python -m obsyc.mcp
  Read-only by default. Writes require --allow-write and the app closed.
```

## Frontend & Offline Workbenches (`client/src/`)

The frontend uses React 19, Vite, and Zustand stores, sharing the same bundle between the Tauri window (WebView2 on Windows, WebKitGTK on Linux) and the embedded Axum web server:

- **Queue & configuration UI**: parses `interface.json` and its imported JSON fragments at runtime, compiling user selections into `pipeline_override` payloads persisted in `config/mxu-Obsyc.json`.
- **Theme engine**: supports dark and light modes with 8 accent presets (`quece` default, `petit`, `starlight`, `sakura`, `terracotta`, `violet`, `twilight`, `crimson`) under `client/src/themes/presets/accents/`. On macOS the window backdrop is an `NSVisualEffectView` whose material follows `NSApplication.appearance`, not the DOM `dark` class, so `utils/nativeAppearance.ts` pushes the applied theme to the native window through `setTheme`. The follow-system theme passes `null` to hand the appearance back to the OS; forcing a concrete appearance would otherwise make the WebView report it as the preferred colour scheme and corrupt how the system appearance is resolved. Windows Mica and the Linux GTK compositor follow the theme on their own and skip this sync.
- **Offline planning workbenches**: pure client-side calculators requiring no game connection:
  - `client/src/catalog/cropPlantingData.ts`: 17 crops, 68 radiant crop kings, 153 fruit entries, 6 mutation color tags, 5-tier `RADIANT_PITY_TABLE`, and 12 planting progression levels (`PLANTING_LEVELS`).
  - `client/src/catalog/flowerHybrid.ts` defines 14 flower families with their recipes, `flowerGarden.ts` judges a bed, `flowerYield.ts` has the distribution of what it yields, and `flowerLayout/` looks for the best one. Simulations allow up to 999 plants per color or in total for automatic splits. In `flowerLayout/`, `flowerEmpiricalEval.ts` scores by the empirical M3 and M1 models, `flowerPairSolver.ts` lays out two parents and `flowerMultiSolver.ts` several colors, and `flowerSolver.ts` provides quick layouts and the baseline search. In a Web Worker, `flowerSearch.ts` shares one deadline across the request and verifies each checkpoint before sending it. Each checkpoint binds the inputs to its verified layout. The workbench rechecks the request and yield minimums before applying results. Only quick search runs synchronously if the worker is unavailable.
  - `flowerExact.ts` runs resumable branch and bound on fixed plots using active-initiator and pairing upper bounds. It reports infeasibility only if the relaxed problem rules out every qualifying layout. Time and work limits return control to the regular search. `flowerRepair.ts` looks for a first feasible mixed layout. `flowerCandidates.ts` verifies it against the original constraints.
  - `client/src/catalog/recipes.ts`: all 165 recipes (`simple`: 44, `signature`: 43, `banquet`: 32, `free`: 9, `secret`: 25, `miracle`: 8, `mysterious`: 4) across 4 cookware types and 8 buff categories.

  - The creature, neighbor and starsea views are `CreatureWorkbenchModal.tsx`, `NeighborWorkbenchModal.tsx` and `StarseaWorkbenchModal.tsx`. Every page lives in `client/src/features/`, one folder per page.
- **Layers of the client**: the files stand in layers. They are used from the top down only, and no layer gets to a higher one through another module. Beside them are `services/`, `stores/` and `utils/` for the whole program, which go one way as well. `client/tests/layers.test.ts` checks this and lists the exceptions. Which layer a new file belongs to: see [Where a new file goes](layered-framework.md#where-a-new-file-goes).
  - `features/`: a folder for each page. Pages do not import each other.
  - `components/options/`: the editor of a task's options with the controls that some of them have of their own, the same one on the task list and in the settings.
  - `components/items/`: how items are shown on every page, such as icons, collection marks, small cards and the Want button.
  - `flows/`: what takes several modules and changes the player's records, a file for each thing, such as the backpack and preference scans, the album sync, furniture crafting, the cooking scans, and the reminders that look at the community market. They update `records/`.
  - `runs/`: how a task starts, stops and ends, how its report is read, how a page goes on with it after a reload, and whose things the pages show in the end, the same for every task. It knows nobody's record.
  - `tasks/`: what a task of the queue is, whichever it is: which options it has, whether what was typed in will do, how what an older version saved is read, and how it becomes what a run is given. Which tasks are on the queue, and what the player chose, is in `stores/`.
  - `records/`: how what is the player's own is kept, read and changed, and what is worked out from it, such as what to give to whom today. The host keeps the cooking record, the backpack, the marks of the handbooks, the neighbor record and the wishlist for each game account, and the custom ingredient groups for all accounts together. They are read and written through `utils/hostClient.ts`. The workbench's cooking plans, the crafting queue, the shopping list with its reminders, the price alerts, what the community market page keeps, the flowers at hand with the layout settings and the garden log, and the planting level with the pity of the kings are kept only on this device in `localStorage`, for all accounts together.
  - `catalog/`: ingredients, recipes, furniture, outfits, creatures and what neighbors like, and how to look them up, the same for everybody who plays. A result depends only on the arguments and the UI language. Apart from `i18n/`, which provides that language, neither `catalog/` nor the modules it loads use browser storage, React or stores, or call the host.
  - `services/`: what takes the host, the network or the game window, or goes on in the background, such as the connection, the updates, the notifications and the search of the community market. It sees `stores/` and uses no component; `records/` and `catalog/` do not use it.
  - `stores/`: the settings of the program and how it stands just now, how both are kept and read. Which settings there are, and what each is when the file has nothing of it, is said by two lists in `stores/settings.ts`. It lies below `services/` and uses none of them; what it needs of the host it asks itself.
  - `utils/`, `types/`, `notifications/`: what works from what it is handed and does not look at how the program stands, so that everybody can use it.
- **Mobile layout**: `hooks/useIsMobile.ts` tracks viewport changes below the 768 px breakpoint. The navigation column never disappears: below the 1080 px breakpoint it automatically collapses to a 56 px icon rail (icons plus hairline group dividers) and expands again at 1080 px or wider, and the expanded state always reflows the main column inline instead of using an overlay. Manual toggles override the current state until the next breakpoint crossing. Collapsing and expanding share one transition selected by `data-nav-collapsed` on the `mp-nav-shell` wrapper (`.mp-nav-rail` / `.mp-nav-fade` / `.mp-nav-fade-collapsed` in `obsyc.css`): the rail width interpolates while expanded labels fade out before the rail markers fade in, and the reverse happens on expansion. The app's interface-motion switch and the system reduced-motion preference turn the whole transition into an instant switch. The collapse toggle is an ordinary row at the bottom of the rail sharing the `mp-nav-row` height and padding with the settings entry, so it sits directly on the navigation surface: it needs no surface variable, border, shadow or reveal animation, and it cannot leave the pointer or leave a ghost behind while the rail interpolates. Narrow-screen sheets keep using `MobileSheet.tsx` in `components/ui/`.

## Tauri 2 Rust Host (`client/src-tauri/`)

`client/src-tauri/` is a multi-crate Cargo workspace. It contains the desktop shell `mxu` (`src/`, renamed to `Obsyc.exe`), the headless daemon `crates/obsyc-daemon/`, and the other crates declared in `client/src-tauri/Cargo.toml`. Key modules include:

- **Command handlers by crate**: ObsycFramework lifecycle in `crates/obsyc-obsyc` (`crates/obsyc-obsyc/src/commands/obsyc_core.rs`, `crates/obsyc-obsyc/src/agent.rs`), fishing harvest aggregation in `crates/obsyc-account` (`crates/obsyc-account/src/fishing_stats.rs`), update mirror probing and delta patching in `crates/obsyc-update` (`crates/obsyc-update/src/update.rs`, `crates/obsyc-update/src/update_mirrors.rs`), diagnostic bundles and telemetry in `crates/obsyc-telemetry` (`crates/obsyc-telemetry/src/task_diagnostics.rs`, `crates/obsyc-telemetry/src/diagnostic_upload.rs`, `crates/obsyc-telemetry/src/telemetry.rs`). Shell-only tray/window/overlay commands live in `client/src-tauri/src/commands/`.
- **Host services**: `crates/obsyc-aggregator/src/lib.rs` shares a process-local cache between IPC and HTTP. `crates/obsyc-routes/src/lib.rs` manages route files that the Agent validates again. `client/src-tauri/src/commands/overlay/debug.rs` manages the debug HUD and local UDP receiver, while `crates/obsyc-core/src/commands/storage_cleanup.rs` enforces age and size limits on caches and logs.
- **`crates/obsyc-core/src/single_instance.rs`**: folder-scoped single-instance lock. The scope is a SHA-256 hash over the normalized data directory and current user identity; on Windows a named pipe (`FILE_FLAG_FIRST_PIPE_INSTANCE` + current-user SID DACL + Medium integrity label) serves as both the mutex and the wake channel, so an unelevated double-click wakes and focuses the elevated instance without another UAC prompt; on Unix it combines `flock`, a per-user runtime-directory Unix socket, and a `poll` self-pipe for shutdown. The probe runs before UAC self-elevation and WebView2 detection, and in-app restarts hand the lock over through `--replace-pid` / `OBSYC_REPLACE_PID`.
- **`crates/system/platform/src/mouse_guard.rs`**: hosts a low-level Windows mouse hook (`WH_MOUSE_LL`) controlled over named shared memory (`"MPMG"`, magic `0x4D50_4D47`) so background synthetic clicks are never deflected by physical mouse movement.
- **`client/src-tauri/src/webview2/`**: detects missing Microsoft Edge WebView2 runtimes on clean Windows installations (`detection.rs`, `dialog.rs`, `install.rs`) and guides bootstrap installation.

### HDR WGC FP16 + GPU Tone Mapping (`crates/system/hdr/src/`)

Standard 8-bit window capture blows out highlights and shifts UI template colors when Windows HDR is active. `crates/system/hdr/src/` solves this inside Rust without external build tools:

| File | Role |
| --- | --- |
| `crates/system/hdr/src/lib.rs` | Cross-platform `HdrCaptureMode` (`auto` / `force` / `off`), `HdrRuntimeConfig` atomics, brightness range (`50..=150%`, default `100%`), `TONEMAP_KNEE = 0.6`, and offline unit-test math |
| `display.rs` | Queries Windows `DisplayConfig` to detect true HDR output on the game window's monitor (excluding Windows 11 Auto Color Management) and reads the SDR white level (fallback `DEFAULT_SDR_WHITE_NITS = 203.0`, clamped `80..=1000` nit) |
| `wgc_capture.rs` | Captures `R16G16B16A16_FLOAT` (scRGB FP16, `FP16_MAX = 65504.0`) frames via Windows Graphics Capture, crops client bounds within `CROP_ROUNDING_TOLERANCE_PX = 2`, and dispatches GPU tone mapping |
| `shader.rs` & `hdr_tonemap.hlsl` | Dynamically loads Windows' built-in `d3dcompiler_47.dll` at runtime via `libloading` to compile the embedded `hdr_tonemap.hlsl` (`cs_5_0`) D3D11 Compute Shader. Adds **zero new Cargo crates** (`Cargo.lock` unchanged) and requires **no `fxc.exe`** on build hosts |
| `controller_proxy.rs` | Wraps the native `Win32Controller` using `ObsycCustomControllerCreate`, writing tone-mapped 8-bit BGR pixels directly into ObsycFramework's frame buffer with **zero PNG encode/decode round-trip** while delegating mouse/keyboard `Seize` input to the inner Win32 handle |
| `ffi.rs` | Raw C ABI declarations for ObsycFramework custom controller callbacks and buffer setters |
| `managed.rs` | `ManagedController`, `BoundTasker`, and `BoundAgentClient` (`ControllerBound` RAII wrappers) enforcing strict teardown order so native callbacks never outlive the proxy |

`hdrCaptureMode` (`auto` by default, `force`, or `off`) is desktop-only (`isTauri()`); switching between `off` and `auto`/`force` requires reconnecting, whereas `hdrBrightness` (`50%` to `150%`, step `5%`) updates an atomic multiplier live without reconnecting. On the Python side, `coastal_samples.py`, `src/obsyc/agent/telemetry.py`, and `fishing_vision.py` recognize `custom+hwnd` controller metadata and exempt Windows Graphics Capture border pixels properly.

### Notification delivery

The host records the run outcome independently of delivery. The [notification system](notification-architecture.md) selects recipients for each event, rechecks authorization before sending, and records a result for each channel.

### Axum Web Server (`crates/obsyc-web`)

- **Port and binding** — The default is `127.0.0.1:12701`. The desktop can try the next port when busy and binds `0.0.0.0` only after the user confirms `allowLanHttp` and restarts. The daemon requires an available port and a separate `--allow-lan` flag for LAN access. Both serve unencrypted HTTP.
- **Endpoints** under `/api` include `/ws` (WebSocket state, log, and frame stream), `/interface`, `/account-state`, `/fishing-stats`, `/logs`, `/heartbeat`, `/obsyc/state`, `/obsyc/devices`, `/obsyc/windows`, and `/obsyc/instances/:id/*` for instance queue control and live screenshots from phones or LAN browsers.
- **The pages of the desktop app** ask at the same addresses, in the same process and with no network in between (`inside.rs`, the `api` command), and hear of changes by Tauri events. What only the desktop can do, such as windows, files and programs, has Tauri commands of its own.

## Python 3.12 Agent Core (`obsyc.agent`)

`main.py` (invoked via `python -m obsyc.agent <socket_id>`) resolves the app root via `obsyc.paths.app_root()`, sets `OBSYCFW_BINARY_PATH` to `<root>/obsycfw` when present, imports modules from `action/`, `recognition/` and the `wiring/` of each feature's package to register actions and recognizers, and connects `AgentServer` to the `<socket_id>` passed by ObsycFramework.

### Execution Guards & Cooperative Control

- **`registration.py`**: `@agent_action(name, stop_on_failure=...)` and `@agent_recognition(name)` wrap every callback in `action_profile`, `message_scope`, `telemetry_scope`, and `task_session`. Unhandled Python exceptions are caught, logged with `FailureEvidence` snapshots, reported to the UI via `Obsyc_Daily_Message`, and converted to `False` so `ctypes` boolean callbacks never return undefined values. `local_registration(resource)` rebinds fresh handler instances with completion `Event` guards when the startup coordinator runs a local ObsycFramework session.
- **`task_control.py`**: `ForegroundSession` implements cooperative foreground monitoring based on `Obsyc_FocusLost` (`pause`, `return`, or `background`), caches a single `context.tasker.controller` proxy per root scope, subtracts `paused_seconds` from active deadlines, and runs `validate_frame()` against `GameDisplayProfile` (`Windowed16x9` or `Fullscreen16x10`) before permitting clicks. Pause transitions are lock-protected, and `active_seconds()` exposes a non-blocking active-time snapshot (monotonic time minus settled and in-flight pauses) for the standalone Spot/Coastal/Bazaar fishing-stat `duration_secs` (the resident assist keeps the plain monotonic clock), safe for nested callbacks and cross-thread use.
- **`mouse_guard.py`**: pairs with Rust's `WH_MOUSE_LL` hook during `background` cursor borrows (`450 ms` renewable lease). It waits until physical mouse buttons and cursor motion are idle, blocks physical hand motion from shifting the target click, accumulates physical `(accum_dx, accum_dy)` deltas in shared memory, and restores the cursor to `saved + delta` (clamped to the virtual desktop).

### Zero-Wheel ONNX Inference (`ort_ctypes.py` v2)

Rather than shipping a separate `onnxruntime` Python wheel, `ort_ctypes.py` binds directly to the C API (`OrtGetApiBase`, API versions `17`, `14`, `10`) of `onnxruntime_obs.dll` already bundled inside ObsycFramework:

- `find_onnxruntime_dll()` probes `OBSYCFW_BINARY_PATH`, `<repo>/obsycfw/`, `<cwd>/obsycfw/`, `<python>/../obsycfw/`, and `importlib.util.find_spec("obsyc")` `bin/onnxruntime_obs.dll`.
- Every `OrtSessionOptions`, `OrtSession`, `OrtValue`, `OrtTensorTypeAndShapeInfo`, allocator string, and `OrtStatus` pointer is deterministically freed on both normal and error paths.
- Callers (`coastal_ai.py`, `fishing_vision.py`) guard session access under lock (`net is None` check before inference) and fall back cleanly to OpenCV `cv2.dnn` if the DLL is unavailable.

### Navigation & Vision Subsystems

- **`navigation/` (6 modules)**:
  - `navigation/models.py`: shared coordinates, result structs, and `NavigationError` / `GameWindowClosed` exceptions.
  - `navigation/controller.py`: keyboard/camera movement primitives integrated with `ForegroundSession`.
  - `beacon_nav.py`: 3D HUD tracking-beacon visual servoing.
  - `map_return.py`: opens the `M` map for multi-ring 2D position matching, computes 360-degree sea bearings to walk back to the coast when starting inland or drifting off course, clears temporary tracking pins, and emits an immediate in-place message if started inside town or beside freshwater.
  - `smooth_turn.py`: S-curve 180-degree camera turnaround servo written in pure Python (`ctypes` / math only, zero `cv2` or `numpy` dependency) for rock/dead-end reversals during coastal patrol.
  - `water_edge.py`: pond shoreline Pure Pursuit planner. Builds an on-bank walking ribbon offset 50 px from the segmented water mask and runs a quarter-resolution geodesic BFS to emit a bank-hugging `LineContour2DPlan`; locks clockwise or counter-clockwise patrol direction, with the task layer falling back to white-line planning on shoreline gaps.
- **Fishing, Radiant Catches & Safe Auto-Eat**:
  - `fish_rarity.py` and `fishing_vision.py`: combine `fish_det.onnx` shadow detection with `recognize_catch_info()`, matching dialogue bubbles against `ALL_KNOWN_FISH_NAMES` (the union of `ACTIVE_FISH_NAMES` and `EXTRA_FISH_NAMES`) to record first-time catches and radiant individuals (`fishing_stats.py` + `FishingReportPanel.tsx`).
  - `stamina/vision.py`: provides food HUD/status detection; `stamina/engine.py` + `stamina/recovery.py` verify an unobstructed main HUD before pressing `Z` to eat food and restore Strength so popups or transitions do not swallow keystrokes.

### Orchard map and route planner

- `navigation/orchard_view.py` uses `GameViewport` on a normalized 1280×720 capture. Near the edges or with unusually sized labels, it uses `navigation/map_player_locator.py` to confirm the orange arrow for that label. White off-screen arrows only indicate a pan direction. The task layer coordinates map controls and recovery with `navigation/map_return.py`.
- `Atlas` in `orchard/map.py` hides the UID and nameplates before stitching. Registration excludes fixed controls and mask boundaries. If the first frame fails to match, edge selections narrow the search. Matching views must agree on the measured position. The selection code includes a version digest of both images, crown coordinates and exclusions. Unknown terrain, water and exclusions remain impassable.
- Manual tree selection and exclusions target irregular, single-level groves. Regular rows keep the existing blind and line-guided routes. The offline picker displays the map, selections and an optional legend from its caller. The caller owns task instructions and result semantics. Some plants do not appear on the map, so candidate counts cannot measure coverage.
- `Route.approach` in `orchard/navigation.py` plans each leg using measured positions. Filtering the next goals preserves the full set of trunks and their spacing for avoidance and positioning. A return visit generates no facing input and preserves the outstanding targets. The planner has no window or input access and cannot infer elevation or maturity from the map.
- `OrchardLocator.position` in `navigation/orchard_view.py` holds the reference image, atlas and edge hints for live positioning. Offline selections own the selection code and map data. `orchard/__init__.py` handles reference coordinates, registration and motion estimates.
- `action/tree_chopping_controls.py` shares input release, walking and food checks across routes. Map selection runs inside `continuous_foreground()` so nested input stops on focus loss. The task supplies the verified account and game-day clock to the ledger. Reservations, wood receipts and pickup checks have independent lifetimes.

### DirectML and Humanized Mouse Motion

- **DirectML**: Vision inference defaults to CPU. `OBSYC_ORT_DML` overrides the switch. On Windows, enable it in Display & Vision Engine and choose a device for the next task. Automatic selection tries `OBSYC_DML_DEVICE` first, then probes in DXGI order, trying indirect displays that Windows reports as lacking render support last. The picker labels these displays and shows their driver names when available. Manual selection matches the saved device identity instead of using the environment index. If no unique match exists or initialization fails, inference falls back to CPU without trying another GPU. Refresh and reselect after a hardware or identity change. Inference logs report the actual backend, GPU index and name, and fallback reasons per model. This does not affect the game, UI or HDR capture GPU.
- **Humanized mouse motion**: `MouseMotionSpeed` in `options/Runtime.json` sets `Obsyc_MouseMotion` for `navigation/controller.py`. The default `instant` sends one movement; `brisk`, `natural` and `relaxed` vary step counts and timing. Frame-by-frame control loops can use `relative_camera(..., humanize=False)` to avoid adding latency to their own corrections.

### Typed State Machines, Network Recovery and Quotas

- `_SafeEatSession` in `stamina/engine.py` holds the state of one safe-eating attempt. For disconnects, distinguish the typed outcomes in `network_recovery.py` (OK, recovered, stopped, handback or fatal) rather than testing truthiness. Reconnection has retry and wait limits and cannot proceed through manual login or CAPTCHA.
- `DailyQuotaStore` in `daily_quota.py` tracks `QuotaState` by day and app version. Atomic JSON writes prevent partial files, but the lock only coordinates threads within one process.

### Redeem Codes

`RedeemCodesPanel.tsx` and `redeemCodesStore.ts` manage the UI. Rust's `crates/obsyc-account/src/redeem_codes.rs` and the Agent's `redeem_codes.py` handle the online catalog, cache and UID-scoped redemption records. When changing `action/claim_tasks.py`, keep account keys aligned across both implementations (`CN:<uid>` or `default`).

## Managing credentials in the Web UI

Pairing authorizes one device. LAN HTTP permits masked status, use of configured services and ordinary settings changes. Do not enter new secrets on a LAN page. Use the desktop or host loopback for replacing or removing update credentials, proxy changes, notification tests, binding, connection details and revoking other devices. The browser checks the connection before sending. The host verifies the peer, origin and live session.

For headless use, open `http://127.0.0.1:12701/` on the host or use a protected local port forward with matching ports and a separate pairing. Substitute the actual listener port. Never expose the loopback management endpoint as a public proxy. HTTPS or forwarding headers alone grant no privilege.

Pairing codes are single-use. The browser cookie has a rolling one-year lifetime. Host registrations have no fixed expiry. Revoke lost devices at the host. Revocation denies new requests and interrupts pending sensitive body reads. It cannot undo a vault write or upstream operation already in progress.

## Telemetry & Privacy Boundaries

Telemetry endpoints are declared in `interface.json` (`telemetry.sentry`), subject to five strict code-level boundaries:

1. **Blocked in dev/debug builds**: `stores/telemetrySwitch.ts` (`isTelemetryBlockedByBuild()`) disables reporting whenever `import.meta.env.DEV` is true or the build is non-production.
2. **No default PII**: Rust initializes Sentry (`crates/obsyc-telemetry/src/telemetry.rs`) with `send_default_pii(false)` and identifies installations solely by a one-way hashed anonymous `MACHINE_ID`.
3. **Three user opt-out switches**: users can independently toggle `helpImproveSoftware` (error & crash diagnostics, failure logs, and UID-masked failure bundles), `helpImproveUsageTelemetry` (PII-free usage & performance JSON stats, at most 40 events/day per device), and `helpImproveCoastalSamples` (UID-masked visual scene sampling for fishing and white-line route tasks, at most 8 frames/day per device, prioritizing failure and dark-lighting scenes).
4. **Free-text redaction**: `summarizeInputValue()` in `services/telemetryService.ts` collapses every free-text input (`StartGameProgram`, `Redeem_Codes`, `Nav_CustomNpc`, pickup/dialogue keywords, webhook URLs) to `'filled'` or `'empty'`, never transmitting raw strings or local paths.
5. **Mandatory UID masking on images**: `coastal_samples.py` passes fishing and white-line route frames through `diagnostics.diagnostic_image(frame, full_frame=True)` before JPEG encoding and upload. It blacks out the two places where the player UID shows: the bottom-right corner, and the line under the name in the title of the in-game phone. A screenshot alone does not tell whether the phone is open, so both are blacked out in every one. The game can also have black bars around it, which look like the scene at night. The function therefore ignores the pixels. It works out from the size of the screenshot where the game may be (all of it, or the middle at 16:10, 16:9 or 21:9 between bars) and blacks out both places in each position. Screenshots the host uploads or exports and the client's feedback screenshots follow the same rule with the numbers in `resource/data/diagnostic_images.json`. When a task fails, the host masks the PNG and JPEG files in `on_error/` again before uploading them. It leaves out files that do not decode or do not have the size of a whole game picture and records how many in `attachment.warnings` of the event.

## Aggregator publishing permissions

This is the migration contract for [#1437](https://github.com/Ycituss/Obsyc/issues/1437). [#719](https://github.com/Ycituss/Obsyc/issues/719) defines combined queries, limits, validity windows and sharing across publication sources. Before migration, browser storage and Agent state files may still contain plaintext.

| Caller | Custody and management scope |
| --- | --- |
| Desktop | The host holds manual posts for its data directory. |
| Paired browser | The desktop or headless host isolates each paired device within its data directory. Pairing again grants no access to the old device’s records. |
| Automatic task | The host provides automatic publishing only for its own Agent data directory. A standalone Agent stops if protected storage is unavailable. |

Identify each record by source, server region, channel, validity window and entry ID. The shop window changes daily at 06:00 UTC+8. Several entries can share a token. Removing one must preserve access to the others. Cached lists and previous windows cannot restore rights after closure or deletion. Names, UIDs, star codes, drafts and client identifiers grant no ownership. Combined results may offer only actions available to the caller.

If the host is unavailable, the vault is locked or existing state cannot be read, keep the original and stop before posting. Verify a new copy by reading it back before removing the corresponding legacy value. If local storage fails after upstream acceptance, stop subsequent batches and prompt the user to check their posts. Only the local save may be retried automatically.

### Migrating publication credentials

On first opening the market, the desktop or paired browser hands its old client identifier and per-channel records to the host. Browsers send old values only in a secure context. A LAN HTTP page with old values leaves them intact and stops migration. Site storage belongs to its original origin. Changing the address does not move it. Keep the original site data. Like indexes use opaque references. Star codes, UIDs and names remain in the local profile manager, where you can remove them. Clear unsent drafts in the publish dialog.

Start automatic tasks through a host. The host migrates `config/aggregator/publish_state.json` before the first post. A standalone Agent cannot publish directly. Encrypted files in `config/aggregator` are isolated by directory and source. OS key names start with `config-v2:Obsyc-publication-` and bind to the directory and device. If migration fails, keep the original, resolve storage or keychain errors and reopen the page or task. After upstream acceptance check the post first.
