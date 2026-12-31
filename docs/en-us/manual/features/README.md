# Features & Task Queue

Obsyc organizes automation into independent tasks grouped inside preset tabs. You can run an entire tab from top to bottom, trigger a single row on demand, or schedule unattended daily runs.

## Built-in Presets

Click `+` on the top bar to create a tab from a built-in preset:

| Preset Tab | Default Tasks Included | Typical Use |
| --- | --- | --- |
| **Daily Claims** | `Claim Mailbox`, `Event Center Check-In & Rewards`, `Claim Loomix Footprints`, `Claim Omnidex Rewards`, plus `Close Game` (unchecked by default) | One-click daily check-ins after the `06:00` server reset |
| **Pond Auto-Fishing** | `Pond Auto-Fishing` | Follow a [white line along the pond bank](pond-fishing.md) and cast at fish shadows |
| **Auto-Cooking** | `Auto-Cooking` | Cook common ingredients in batches at a stove |
| **Coastal Patrol Fishing** | `Coastal Patrol Auto-Fishing` | Hands-free shoreline patrol along home-planet or island beaches |
| **Auto Tree Chopping** | `Auto Tree Chopping`, plus `Pick Up Tree Drops` and `Close Game` (both unchecked by default) | Follow a [white-line route](tree-chopping.md) and chop trees at marked spots; with pickup checked, walk back for the drops afterwards |
| **Bazaar Bridge Fishing** | `Galactic Bazaar Bridge Auto-Fishing` | Four-corner H-route patrol on the Galactic Bazaar canal arch bridge |

Click `+` (**New Tab**) on the tab bar to create additional tabs for separate routines. Right-click any tab to rename, duplicate, reorder, or share it via **Export Config** and **Import Config** (clipboard text or `.txt` file).

## Running & Managing Tasks

Check the tasks you want in the active tab and click **Start Tasks** (default hotkey `F10`) to run them sequentially from top to bottom. Press **Stop Tasks** (`F11`) to stop cleanly after the current action step yields.

Each task row offers inline controls on the right and additional actions in its right-click context menu:

| Control / Menu Action | What It Does |
| --- | --- |
| **Expand / Collapse Options** (`>`) | Opens or hides configurable parameters for that task |
| **Run This Task Only** (single play icon) | Runs only this row immediately without altering checkboxes on other tasks |
| **Run From Here** (double-down chevron) | Starts at this row and executes all enabled tasks below it in order |
| **Run Once** (right-click menu) | Includes an unchecked task in the next run only, then clears it afterward |
| **Drag Handle** (left edge) | Reorders tasks within the queue |

## Auto-Recovery

By default, the task visits a friend. If the visitors tab stays active after the task clicks the friends tab, it retries the switch up to twice. Once the list loads, the task scrolls to the top, skips the close friends notice if present, and starts with the first friend. It verifies each selection before requesting a visit.

After an explicit rejection, it waits for the message to clear and moves to the next friend, scrolling as needed. Each recovery attempts up to 30 friends. Unconfirmed selections, uncertain scroll positions and visit timeouts stop the task without resending the request.

On macOS, save any images, files or rich text on the clipboard and copy plain text first. On Windows and macOS, enable **Use a Star Code for Auto-Recovery**, enter eight letters or digits including at least one letter, and keep the game in the foreground. Keep the region prefix on international servers (e.g. `USA-ABCD2345`). Windows types and verifies the code without using the clipboard. The task returns home after confirming arrival. Invalid codes, failed visits and timeouts stop the task without trying friends. This setting does not affect coastal patrol recovery.

Select **Add Task → Experimental Tasks → Auto-Recovery** and expand the task to configure a movement list. Click **Add step** to append a row. Drag the left handle to reorder steps, edit durations in place, or use the buttons to duplicate or remove a step. Each step can move forward, backward, left or right, or wait in place for 0.01 to 30 seconds with up to two decimal places. Turn off Custom Movement After Returning Home to stay at the landing point while keeping the steps.

Once the main HUD is stable after returning home, the default route moves backward for 2 seconds, right for 0.7 seconds, backward for 2.5 seconds and right for 2 seconds. Camera angle and obstacles can affect the final position.

## Custom Movement

Select **Add Task → Experimental Tasks → Custom Movement** and expand the task to configure a movement list. Click **Add step** to append a row. Drag the left handle to reorder steps, edit durations in place, or use the buttons to duplicate or remove a step. Each step can move forward, backward, left or right, or wait in place for 0.01 to 30 seconds with up to two decimal places. The default route moves backward for 0.7 seconds, then right for 1 second; clearing the list makes the task a no-op.

The task replays the configured movement and wait keys in order without screen recognition or game interaction, like a key macro. It is useful for fixed key sequences between other tasks. Like other queued tasks, it automatically pauses Resident Assist while running and resumes it afterward.

## Adding Tasks & Special Actions

Click **Add Task** on the bottom bar to append tasks from four feature groups (**Daily Claims**, **Game Control**, **Fishing, Cooking & Chopping**, and **Experimental Tasks**) or **Special Tasks**:

![Add Task panel](../../../images/add-task-en.png)

Built-in **Special Tasks** let you chain custom workflow steps between game tasks:

- **Countdown** and **Wait Until**: Pause for a fixed number of seconds, or wait until a target wall-clock time (within 24 hours) before running subsequent rows.
- **Custom Program** and **Kill Process**: Launch external scripts or helper tools (with optional `Wait for Exit`, `Skip if Running`, and `Launch via cmd`), or terminate a specified process or Obsyc itself on completion.
- **System Notification** and **Webhook**: Post a desktop notification or fire an HTTP request mid-queue.
- **Power Action**: Trigger system `Sleep`, `Turn Off Screen`, `Mute` / `Unmute`, `Restart`, or `Shutdown` after an overnight run finishes.

## Auto Launch & Auto Close

Add these from **Add Task -> Game Control** and reorder them freely for unattended runs or mid-queue game restarts:

- **Launch Game** (`start_game`): Runs as a regular queue task in list order—place it at the top to launch before other tasks, or place it after **Close Game** to relaunch the client, reconnect to the new window, and continue remaining tasks. Leave **Official Launcher Path** empty to auto-detect `launcher.exe` (or browse to it manually). Handles launcher updates, game restarts, and main-screen entry within **Launch Timeout (seconds)** (`30` to `900`, default `900`). The timeout clock pauses automatically whenever the game window loses focus.
- **Close Game** (`close_game`): Place at the bottom of your queue or before **Launch Game** to restart mid-queue. **Close Method** defaults to `Graceful close, force kill on timeout (Recommended)` (or `Graceful close only`). Force-termination targets only the specific *Petit Planet* process ID attached to the current session and never kills unrelated windows by name.

## Schedules & Run Result Notifications

- **Scheduled Tasks**: Click **Schedule** on the bottom bar to add one or more policies by **Repeat Days** and **Start Time** (evaluated in your PC's local timezone). Keep Obsyc open or enable **Settings → Startup & General -> Minimize to tray on close**. To run tasks automatically after Windows boots, configure **Launch at startup** and **Auto-execute on startup** under **Settings → Startup & General**.
- **Scheduled stop** — Choose **Add end time** below a start time. For example, a daily run starting at 00:00 can stop at 03:50. Only that run stops. The game and client stay open. If the run finishes early, later manual or scheduled runs continue independently. Each start time has its own optional end time. An earlier end time falls on the next day, so select only Monday for Monday 23:00 to Tuesday 01:00. Start and end times must differ. The cutoff is fixed at launch. Editing, disabling or deleting the policy affects future runs. If the computer sleeps past the cutoff, the host requests a stop as soon as it wakes if that run is still active.
- Run reports, progress updates and subscriptions share the five targets in [Notifications](../notifications.md). Choose QQ, WeChat, ServerChan Max, a custom webhook or the Windows desktop. System notifications and Webhook GET actions in the task queue run independently at their queue positions.
- **[Auto tree chopping interval notifications](tree-chopping.md)** are off by default. Enable automatic notifications and configure a channel, then set the interval in each task’s advanced options (default 30 minutes). Use **Open task** beside the numbered entry in notification settings to edit tasks with the same name. Reports show elapsed time and the task’s cumulative progress independently of fishing statistics.


## Feature Guides

- [Daily Claims & Auto-Navigation](daily.md): Mailbox, Event Center, Loomix Footprints, Omnidex, Galactic Bazaar social claims, gift codes, and 3D beacon navigation.
- [Auto-Fishing](fishing.md): Coastal Patrol, Pond Auto-Fishing, and Bazaar Bridge fishing modes, golden-rim filters, radiant catch tracking, and safe auto-eat.
- [Pond Auto-Fishing](pond-fishing.md): Pondside white-line patrol track layout, closed-loop best practices, options, and troubleshooting.
- [Auto-Cooking](cooking.md): Batch stovetop cooking with configurable ingredient quality ranges and confirmation handling.
- [Auto Tree Chopping](tree-chopping.md): Chops trees along a white-line route; route layout and options.
- [Resident Assist (11 Items)](resident-assist.md): Lightweight helpers for manual exploration, global hotkeys, dialogue menu protection, and pickup filters.
- [Planning Workbenches](workbenches.md): Offline calculators and trackers for crops & N-P-K compost, flower hybridizing, and all 165 cooking recipes.
