# Custom Agent Guide

Obsyc executes game automation inside the embedded Python 3.12.10 process (`obsyc.agent`). Declarative files (`tasks/*.json`, `options/*.json`, `resource/pipeline/*.json`, and `resource/i18n/*.json`) expose parameters to the UI, while Python `@agent_action` and `@agent_recognition` classes handle 3D navigation, vision loops, and input safety.

## Step-by-Step: Adding a New Task

### 1. Implement an `@agent_action` Handler

First ask where it goes. Is it a task that has to walk, hold a key down, eat, or run in the background? Then it goes to `action/`. A layered task cannot do these yet; they move once L1 can. It is written as follows. Any other task about one place of the game goes to the package of that place; see [Tasks about One Place of the Game](#tasks-about-one-place-of-the-game-the-layered-framework) below. The whole list is in [Where a new file goes](layered-framework.md#where-a-new-file-goes).

Create a module under `action/` (or add a handler class to an existing domain module). Always decorate with `@agent_action` from `obsyc.agent.registration`, not raw `AgentServer.custom_action`, so your handler inherits profiling, UI status scoping, telemetry summaries, failure snapshot capture, and C-callback exception containment:

```python
from __future__ import annotations

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped


@agent_action("obsyc.my_feature")
class MyFeatureAction(CustomAction):
    def run(self, context, argv):
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)
        max_rounds = int(params.get("max_rounds", 5))

        runtime.log(f"Starting my_feature (max_rounds={max_rounds})")
        for idx in range(max_rounds):
            if runtime.stopped:
                raise TaskStopped("Task stopped by user.")
            frame = runtime.screencap()
            if frame is None:
                return False
            # Perform vision checks and guarded inputs via runtime...

        return CustomAction.RunResult(success=True)
```

Decorator options in `registration.py`:

- `stop_on_failure=True`: calls `context.tasker.post_stop()` if the action returns `False` or raises an exception. Reserve this for queue-wide prerequisites such as `obsyc.start_game`; normal tasks keep `stop_on_failure=False` so subsequent tasks in the queue can continue.
- `_TELEMETRY_SILENT_ACTIONS`: utility carrier or logging actions (`LogMessageAction`, `InspectUIAction`, `PressConfiguredKeyAction`, `obsyc.feature_settings`, `obsyc.game_key`) are listed in `_TELEMETRY_SILENT_ACTIONS` so high-frequency helper calls do not emit `task_summary` events.

### 2. Import the Module in `main.py`

Add an explicit top-level import in `main.py`:

```python
import obsyc.agent.action.my_feature
```

Both live `AgentServer` sessions and `scripts/release.py`'s `verify_runtime()` import check import `obsyc.agent.main` to populate `_ACTION_TYPES` and `_RECOGNITION_TYPES`.

### 3. Add a Pipeline Entry Node

Declare the `DirectHit` entry node and its default `custom_action_param` values in `resource/pipeline/common.json` (with `timeout` in milliseconds):

```json
{
  "Obsyc_MyFeature": {
    "recognition": "DirectHit",
    "action": "Custom",
    "custom_action": "obsyc.my_feature",
    "custom_action_param": {
      "max_rounds": 5
    },
    "timeout": 300000
  }
}
```

### 4. Wire Task, Options & Translations

1. Add the `task` and `option` definitions to the appropriate `tasks/*.json` fragment (if creating a new fragment file, append its path to `import` in `interface.json`). Use `pipeline_override` on each option case to patch `Obsyc_MyFeature.custom_action_param`.
2. Add matching translation keys to **both** `resource/i18n/zh_cn.json` and `resource/i18n/en_us.json` (`tests/test_i18n_integrity.py` enforces parity).
3. If the task belongs in a starter queue, update `tasks/Presets.json`.

## Tasks about One Place of the Game: the Layered Framework

`src/obsyc/agent/layers/` has the shared part of a layered framework for the Agent. Each feature built on it is about one place of the game and a package of its own with its layers inside: `agent/cooking/` for the cooking scans, Auto-Cooking and Auto-Explore, `agent/album/` for Sync Album, `agent/backpack/` for Scan Backpack, `agent/crafting/` for Auto-Craft, and `agent/neighbors/` for Scan Preferences, the smallest and a good one to start from. It keeps reading the screen, operating the game and deciding what to do apart, so a change to the game's screens only touches the recognition, and the flow can be tested without the game.

A task in `action/` may use what is ready-made in `agent/layers/` and `agent/shared/` as well, for example to go through a whole list or to open a tab of the backpack. It hands its own `Runtime` to `RuntimeOps`, and goes on clicking and pressing keys through that `Runtime` as before. What to do when an input is lost or a page does not turn is in there already, and a list that was not seen whole says so:

```python
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l3.coverage import ListReader, Part
from obsyc.agent.shared.backpack_grid import BackpackCells
from obsyc.agent.shared.backpack_tabs import BACKPACK_TABS
from obsyc.agent.shared.l2.backpack_panel import BackpackPanel

tab = BACKPACK_TABS[0]  # 消耗品
panel = BackpackPanel(RuntimeOps(runtime))
seen, opened = panel.open_tab(tab, panel.open())  # a tab the player had open may stand in the middle
reader = ListReader(panel, seen, "背包的「消耗品」", opened=opened)
reader.read()
cells = reader.of(BackpackCells(reader.rows.views).cells())
if isinstance(cells, Part):
    runtime.log(f"只看到一部分：{cells.missing}")
```

| Layer | What goes here | Example (Scan Cooking Inventory) |
| --- | --- | --- |
| Assembly, `wiring` | Registers the task, builds the layers below and hands them to L4; no logic | `cooking/wiring/inventory_scan.py` |
| L4 features | The flow and its policy: what comes first, when to skip or stop, what to record | `cooking/ingredients/l4/inventory_scan.py` |
| L3 macros | One procedure of several steps that reports done, or why it failed | `cooking/ingredients/l3/ingredient_list.py` |
| L2 recognition | What one frame shows, and operating a single control while watching it | `cooking/ingredients/l2/ingredient_list.py` |
| L1 basic operations | Capture, click, drag, keys and waits, shared by every task | `layers/l1/ops.py` |

When you write a layered one:

- Each layer imports only itself and the layer directly below, and only L1 touches `Runtime`. `tests/test_layers.py` checks this and fails on a wrong import.
- In place of step 1 above, write the code in `l2`, `l3` and `l4` of the feature's own package and add a module to its `wiring/` that registers the task. In step 2, import that `wiring` module in `main.py`. The other steps stay the same.
- For the items (which there are, what a name means, what a cell shows), the current account, and what shows in more than one place (the skip badge, the 获得物品 page, the backpack panel) use the modules in `agent/shared/`; do not import another feature's package or write a second copy. How a task reports and ends is in `agent/layers/l4/`.
- Test L3 and L4 against a fake of the layer below, without the game; see `tests/test_cooking_auto_cook.py`.

The full rules are in the [Agent Layered Framework](layered-framework.md); the [Cooking Framework](cooking-framework.md#architecture) and the [Handbook Tasks](handbook-tasks.md) show what their layers hold.

## Writing a Custom Recognition (`@agent_recognition`)

Use `@agent_recognition("obsyc.<name>")` when declarative ObsycFramework nodes need custom OpenCV preprocessing (see `recognition/ui_template.py` for the reference `obsyc.ui_template` implementation):

```python
from obsyc.custom_recognition import CustomRecognition
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.registration import agent_recognition


@agent_recognition("obsyc.custom_probe")
class CustomProbeRecognition(CustomRecognition):
    def analyze(self, context, argv):
        del context
        param = parse_custom_param(argv.custom_recognition_param)
        image = argv.image
        if image is None or image.size == 0:
            return CustomRecognition.AnalyzeResult(box=None, detail={"error": "empty frame"})
        # image is already validated and normalized by registration.py
        return CustomRecognition.AnalyzeResult(box=[100, 120, 48, 48], detail={"score": 0.95})
```

The `@agent_recognition` wrapper in `registration.py` automatically:

- Waits if `ForegroundSession` is paused due to lost window focus.
- Re-captures a fresh frame (`session.controller.post_screencap().wait()`) if a focus pause occurred (`session.generation` changed) before `analyze()` ran.
- Validates and normalizes `argv.image` against the active `GameDisplayProfile`, storing the frame in `FailureEvidence` for crash/failure diagnostics.

## Display Coordinates & HDR Compatibility

- **`720p` short-side baseline**: `petit_windows` sets `display_short_side: 720`. On `16:9` (`Windowed16x9`), frames arrive as `1280x720` BGR `numpy.ndarray` (`shape == (720, 1280, 3)`).
- **`16:10` fullscreen support**: When `GameDisplayProfile` is `Fullscreen16x10`, `game_view.py` validates `16:10` dimensions and translates HUD anchors. Never hardcode assumptions that frame width is always `1280` without consulting `game_view` helpers.
- **HDR `CustomController` compatibility**: When HDR WGC tone mapping is active, the controller info reports a `custom` proxy carrying the target `hwnd` rather than a bare Win32 controller type. Use `obsyc.agent.navigation.controller.is_win32_controller_info(info)` whenever checking whether a Win32 `hwnd` is attached.

## Cooperative Task Control & Mouse Guard Rules

Never send raw Win32 `SetCursorPos`, `SendInput`, or `PostMessage` calls outside Obsyc's session wrappers:

1. **Cooperative pause & stop**: `task_control.ForegroundSession` tracks `Obsyc_FocusLost` (`pause`, `return`, `background`). Long waits must poll `runtime.stopped` (or `session.wait()`) in short intervals (`<= 0.05 s`) and allow `TaskStopped` to unwind cleanly instead of swallowing `Exception` broadly without re-raising `TaskStopped`.
2. **Single controller proxy**: Do not repeatedly access `context.tasker.controller` inside tight loops. `ForegroundSession.controller` caches one proxy per active root task because repeated queries replace the native proxy and invalidate handles held by input adapters.
3. **Background cursor borrowing**: In `background` focus mode, cursor clicks acquire a `450 ms` shared-memory lease from `mouse_guard.py` (`WH_MOUSE_LL` hook in Rust). The guard waits for user mouse buttons and movement to settle, blocks hand motion from deflecting the game click, accumulates physical `(accum_dx, accum_dy)` deltas, and restores the cursor to `saved + delta`. Bypassing `Runtime` / `mouse_guard` breaks this protection.
4. **Logical keys**: Press a key by what it does, for example `runtime.press_key("interact")`, `"map"`, or `"skip"` (moves a dialogue on), never by a hardcoded key or key code; the names are in `game_keys.py`. An animation that offers `[Esc]` to skip it takes `"skip_cutscene"`: the game does not let the player change that key, and it is not the one of `"skip"`.

## Reusing `navigation/`

For 3D character movement and recovery, reuse the six modules in `navigation/` rather than writing ad-hoc key-hold sleeps:

- `navigation/models.py`: structured navigation targets, bearings, and `NavigationError` / `GameWindowClosed` types.
- `navigation/controller.py`: guarded movement, sprint, camera rotation, and Win32/`custom+hwnd` window checks.
- `navigation/beacon_nav.py`: closed-loop steering toward on-screen 3D HUD tracking beacons.
- `navigation/map_return.py`: opens the `M` map for multi-ring 2D localization, computes 360-degree coastal return headings when inland or off course, cleans up temporary map pins, and detects town/freshwater starts.
- `navigation/smooth_turn.py`: S-curve 180-degree camera turnaround servo with zero `cv2` or `numpy` dependencies.
- `navigation/water_edge.py`: optional pond shoreline Pure Pursuit planner used by the inland-lake fishing route strategy; the default route still follows the white line.

## Running ONNX Models (`ort_ctypes.py`)

When adding vision models under `resource/model/`:

- Load `.onnx` graphs through `ort_ctypes.py`, which binds via `ctypes` to `obsycfw/onnxruntime_obs.dll` (`find_onnxruntime_dll()`). Do **not** add `onnxruntime`, `torch`, or `torchvision` to `pyproject.toml` `[project].dependencies`.
- Guard lazy model initialization and `session.run()` behind a `threading.Lock`, check `net is None` inside the lock before running inference (matching `coastal_ai.py`), and keep an OpenCV `cv2.dnn` fallback path so unit tests on environments without `obsycfw/` binaries continue to pass.

## Masking the UID in Saved Pictures (`diagnostics.py`)

- Before an action saves a debug screenshot or a sample, pass the frame through `diagnostics.diagnostic_image(frame, full_frame=True)`. It blacks out the UID in the bottom-right corner and in the title of the in-game phone. Never write a raw game frame to disk or to an upload queue.
- The game can have black bars around it. The function does not judge by the pixels and masks both places wherever the game may be. Frames a task works on are squeezed to `1280x720`, along with any bars that went unnoticed. To allow for that, the function asks the running task for the size of the original screenshot. A thread of your own has no running task, so pass `capture_size` there.
- Use a masked picture only for saving and uploading, never for recognition.
- Screenshots the player keeps, such as Radiant catches, come from `capture_original_frame`. They have no bars and are taken with the phone closed, so pass `phone_closed=True` to mask the bottom-right corner only.

## Capturing Game Audio (`game_audio.py`)

Tasks that listen to the game use `GameAudioCapture` from `game_audio.py` instead of their own WASAPI code:

- Pass the process that owns the game window with `window_process_id(hwnd)` so only the game is recorded; without a process id, or where the system lacks process loopback, the component falls back to system loopback.
- Use `with GameAudioCapture(...)`, or call `stop()` in the action's `finally`, to release the audio device, and read blocks with `reader.read(timeout=0.05)` so the loop still reacts to stop requests in time.
- Check `capture.running` as well as the stop request in that loop. A broken capture raises nothing; the reason is in `capture.error`, so write it to the task log.
- Keep recognition work in the action's own thread; the capture thread only cuts blocks. See [Game Audio Capture](game-audio.md) for timestamp semantics, performance and privacy boundaries.
