# Connection, Display & HDR

Reliable recognition and input depend on clean frame capture, matching aspect-ratio scaling, and matching Windows privilege levels. Check the settings on this page whenever captures appear black, washed out, or unresponsive to clicks.

## Window Binding & Permissions

The **Connection Settings** panel in the right column defaults to the **Petit Planet PC (Windows)** controller and **Default Resource (Simplified Chinese)**. When you start a task queue or toggle **Resident Assist**, Obsyc automatically locates the active game window (`UnityWndClass` or `UnrealWindow` titled `Petit Planet`, `PetitPlanet` (international build, no space), or `星布谷地`), attaches to it, and scales captured frames to a `720`-pixel short side.

Keep two Windows rules in mind during any run:

- **Never minimize the game window**: Minimizing *Petit Planet* to the taskbar stops Windows from rendering new frames, causing frozen or black captures. In **Background Mode**, other normal windows can sit in front of the game, as long as the game window itself stays unminimized on the current virtual desktop.
- **Match Administrator privileges**: When the game client runs elevated (as Administrator), a standard-privilege `Obsyc.exe` can still capture frames, but Windows User Interface Privilege Isolation (UIPI) silently drops simulated clicks and keystrokes. Right-click `Obsyc.exe` and choose **Run as administrator** to restore input control.

## Game Display Profiles (16:9 / 16:10 / 21:9)

Set **Settings → Display & Engine -> Game Display Profile** to match your current in-game aspect ratio:

| Profile | Target Resolutions | Notes |
| --- | --- | --- |
| `16:9 Windowed (default)` | `1920x1080`, `1600x900`, `1280x720`, and other 16:9 windowed or borderless modes | Baseline profile for all UI templates and coastal camera geometry |
| `16:10 Fullscreen` | `2560x1600`, `1920x1200`, and other 16:10 displays (native fullscreen or top/bottom letterboxed) | Adjusts HUD offsets and crops letterbox bars automatically |
| `21:9 Ultrawide` | `3440x1440`, `2560x1080`, `3840x1600`, and other ultrawide displays | Centred panels map to the 16:9 band while edge-anchored UI (sidebars and bottom-right buttons) maps to the screen edges; UI templates are rescaled by the horizontal squeeze |

Notes for ultrawide screens:

- The game must **render natively at 21:9** (the picture fills the screen and the HUD is pinned to the left and right edges). Do not use a stretched 16:9 mode.
- If the game renders at 16:9 with dark side bars, any display profile detects and crops those bars automatically; no manual switch is needed.
- OCR and template recognition undo the horizontal squeeze automatically, so text accuracy stays close to 16:9.
- Minimap localization, M-map panorama scanning and dragging, island map init/update, pathfinding and position calibration are also adapted to 21:9, computing in restored natural proportions to match 16:9 behavior.
- 32:9 and wider displays are not supported yet; use 21:9 or 16:9 instead.
- Connecting to the game window and every automated flow start capture one frame to detect the resolution and sync the profile dropdown. A wrong manual choice never stops a task.

Queued tasks apply display profile changes on their next run. If **Resident Assist** is active when you switch profiles, it restarts automatically with the updated coordinate mapping.

## Windows HDR Capture Compatibility

On monitors with Windows HDR enabled, standard SDR screen capture clips bright highlights and washes out colors. That color shift can hide golden-rim fish shadows on sunlit water, distort red fishing-line tension cues, or cause ingredient slot quality checks to abort.

The Obsyc desktop client includes a native Windows Graphics Capture (WGC) `FP16` pipeline paired with a D3D11 GPU hue-preserving tone-mapping compute shader. It reads your monitor's Windows SDR reference white level (`203` nits default) and maps high-dynamic-range frames back to accurate SDR colors in real time.

> [!TIP]
> HDR capture compatibility modifies only Obsyc's internal capture buffer. It never changes Windows display settings or the HDR picture rendered on your monitor.

### HDR Modes & Brightness Compensation

Configure HDR handling under **Settings → Display & Engine → HDR Capture Compatibility (Windows)** (desktop client only):

| Setting | Options / Range | Behavior |
| --- | --- | --- |
| **Capture Mode** | `Auto Detect (Recommended)` (`auto`, default) | Checks whether the game's monitor has Windows HDR active on connect; enables WGC FP16 tone mapping on HDR displays and keeps standard capture on SDR displays |
| **Capture Mode** | `Force HDR FP16 Capture` (`force`) | Always uses the WGC FP16 + GPU tone-mapping controller regardless of reported OS HDR state; useful on multi-monitor setups where Windows reports mixed HDR states |
| **Capture Mode** | `Off (Keep SDR)` (`off`) | Disables the custom HDR controller and falls back to standard Win32 capture (`FramePool` / `DXGI` / `ScreenDC` / `PrintWindow`) |
| **HDR Brightness Compensation** | `50%` to `150%` (step `5%`, default `100%`) | Scales tone-mapped exposure relative to your Windows SDR white level; click **Reset** to return to `100%` |

### Hot-Apply vs. Reconnect Rules

- **Applied immediately (no reconnect needed)**: Dragging the **HDR Brightness Compensation** slider, or switching between `Auto Detect (Recommended)` and `Force HDR FP16 Capture`, updates the live GPU shader immediately.
- **Reconnect required**: Switching to or from `Off (Keep SDR)` changes the underlying ObsycFramework controller instance. Reconnect the game window in **Connection Settings** (or stop and restart your task) for the change to take effect.

If fish shadows or UI badges still look over-bright or dim with HDR active, nudge **HDR Brightness Compensation** in `5%` steps between `85%` and `115%`. Also disable GPU driver overlays such as NVIDIA Game Filter or Windows Auto HDR forced post-processing if colors remain distorted.

## Focus-Lost Behavior

Control what happens when you click into another window while tasks are running under **Settings → Runtime & Hotkeys → Task Execution Policy -> When Game Loses Focus**:

| Mode | Runtime Behavior | Supported Tasks |
| --- | --- | --- |
| `Auto-Pause` (default) | Pauses task input and launch timeout timers as soon as the game loses focus; resumes automatically when you return to the game window | All tasks (recommended for everyday use) |
| `Refocus Game` | Periodically brings the *Petit Planet* window back to the foreground every few seconds to keep running | All tasks (useful for unattended runs where background popups steal focus) |
| `Background Mode (briefly borrows cursor on click)` | Leaves the game unfocused; locks and borrows the mouse cursor for a split second during UI clicks, then restores the cursor position immediately | UI-only claim tasks (Mailbox, Event Center, Loomix Footprints, Omnidex) |

> [!WARNING]
> Tasks that require continuous foreground camera movement or character steering (3D Auto-Navigation, Galactic Bazaar Daily Social when departing from your home planet, and all Auto-Fishing modes) are marked **Foreground only** and skipped automatically while `Background Mode` is selected. Switch back to `Auto-Pause` or `Refocus Game` before running them.

## Prevent sleep while tasks run (Windows)

Choose **Settings → Runtime & Hotkeys → Task Execution Policy → Prevent sleep while tasks run**. Changes apply to the next queue. For WebUI, the setting applies to the computer running the tasks.

- **Off**: Follow the Windows power plan.
- **Keep the system awake (default)**: Prevent idle sleep while allowing the display to turn off.
- **Keep the system and display awake**: Use this if capture fails when the display turns off.

The request ends when the queue finishes or stops. It does not change your power plan, keep the system awake for resident assists or pending schedules, or wake a sleeping PC. Manual sleep, lid actions, low battery protection, and screen locking remain under system control.

## Mouse/Camera Motion Style

Every simulated camera turn and mouse correction (coastline steering, 180-degree turnarounds, reticle aiming, beacon tracking) is paced by **Settings → Runtime & Hotkeys → Task Execution Policy -> Mouse/Camera Motion Style**:

| Style | Pacing | Notes |
| --- | --- | --- |
| `Instant (default, original speed, no smoothing)` (default) | Sends every move in one single step | Identical speed and behavior to builds before this feature existed |
| `Brisk` | A light eased burst of smaller steps | Noticeably quicker than `Natural`, still smoother than `Instant` |
| `Natural` | A smoothly eased burst of smaller steps with slight timing variance | Reads as continuous motion instead of mechanical jumps |
| `Relaxed` | More steps and more pronounced easing | Smoothest motion; each move takes a little longer |

> [!TIP]
> This defaults to `Instant` so existing camera-turn and cast-aim calibrations are unaffected. `Brisk`/`Natural`/`Relaxed` are opt-in -- pick one if you want synthetic moves to read as smoother, more human-like motion; switch back to `Instant` if you want the fastest possible patrol/aim cycle, or are troubleshooting and want to rule out motion pacing as a variable.

## Linux (GNOME Wayland) Connection & Verification

On Linux, Obsyc uses pure vision recognition and standard desktop protocols (PipeWire / `libei` / `/dev/uinput`) with no memory reading or process injection. After platform filtering, **Connection Settings** exposes two Linux controllers:

### 1. Petit Planet Linux (Desktop Portal) (`petit_linux_portal`)

Uses `xdg-desktop-portal` ScreenCast for PipeWire frame capture and `/dev/uinput` for mouse/keyboard input. It requires no nested compositor and works directly with community launchers such as `anime-games-launcher` on a native GNOME Wayland session.

1. **Verify `/dev/uinput` permissions**: Ensure your user has read/write access to `/dev/uinput`; otherwise connection fails with a permission error.
2. **Use fullscreen or borderless fullscreen**: `/dev/uinput` injects absolute coordinates across the entire monitor, so window borders or offsets shift clicks. Confirm **Settings → Display & Engine -> Game Display Profile** (`16:9 Windowed (default)`, `16:10 Fullscreen`, or `21:9 Ultrawide`; the client detects and syncs it on connect, so manual selection is normally unnecessary). For example, `1920x1200` / `2560x1600` normalizes to `1152x720` and requires `16:10 Fullscreen`.
3. **Share the entire monitor in the Portal dialog**: Enter your monitor's pixel width and height in **Connection Settings** (for example `1920 x 1080` or `2560 x 1600`), click refresh/connect, and choose **Entire Screen / Monitor** (not a single window) in GNOME's ScreenCast prompt so captured coordinates align 1:1 with `/dev/uinput`.
4. **Keep the game focused while running**: Wayland does not allow external processes to query the global foreground window. Under `Portal + UInput`, switching away from the game will not auto-pause the task, and simulated input goes to whichever window is currently focused.

### 2. Petit Planet Linux (Gamescope) (`petit_linux_gamescope`)

Discovers Gamescope's PipeWire video node and `libei` EIS socket automatically—no `/dev/uinput` permissions needed, and input stays scoped inside the Gamescope session without stealing host focus.

- If you launch the game through a **Flatpak** launcher (such as `moe.launcher.anime-games-launcher`), Flatpak sandboxing isolates `XDG_RUNTIME_DIR` and `pipewire-0`, so enabling Gamescope inside the Flatpak settings may prevent the host Obsyc process from seeing `gamescope-*-ei`. Wrap the Flatpak launcher from the host shell instead:

```bash
gamescope -W 1280 -H 720 -w 1280 -h 720 --expose-wayland -- flatpak run moe.launcher.anime-games-launcher
```

- Once the game opens inside Gamescope, select **Petit Planet Linux (Gamescope)** in Obsyc, click refresh, and pick the discovered `gamescope-0` instance.

### Tested Matrix & Environment Coverage

| Environment / Flow | Status | Notes |
| --- | --- | --- |
| **GNOME Wayland + `anime-games-launcher` (Flatpak) + `petit_linux_portal` (ScreenCast + `/dev/uinput`, 16:10 Fullscreen)** | **Live-verified** | Verified client launch/config persistence, Python Agent IPC handshake and native `libonnxruntime.so.1` inference, capture + OCR (including fish catch names), Coastal Patrol Auto-Fishing (3/3 cast-and-reel cycles with red-line release and 3D top-down aiming), Resident Assist (auto-reel, pickup, jump, beachcombing, bug catching), and Daily Claims (Mailbox, Event Center, Loomix Footprints, Omnidex) |
| **`petit_linux_gamescope` (PipeWire + `libei`)** | **Discovery API verified; full game run pending** | Verified `GET /obsyc/gamescope-instances` calls and unit tests; full in-game session verification pending |
| **KDE Plasma / wlroots (Sway / Hyprland) / X11 / SteamOS / `TwintailLauncher` / Steam, Heroic & Lutris native Proton** | **Not live-tested** | Not yet verified on these desktop compositors or launcher setups |
| **`Start Game` and `Close Game` on Linux** | **Unsupported (hidden by design)** | Rely on Windows launcher paths and Win32 window/process APIs; hidden from Linux task lists |