# FAQ & Troubleshooting

Solutions for the most common startup, window capture, simulated input, HDR, fishing, and update issues on Windows. For features permanently excluded from Obsyc (such as desktop virtualization, automated main-story progression, disabling auto-updates, or process memory access), see the [Permanent Non-Goals Statement](../develop/non-goals.md).

## "Framework load failed" or Missing/Outdated Runtime Warning

- **Install or update the Visual C++ Runtime**: ObsycFramework requires a current Microsoft Visual C++ v14 x64 runtime. Obsyc detects missing or outdated runtimes automatically and opens a guided installer prompt. If loading still fails, install the official [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vc14/vc_redist.x64.exe) manually and restart Windows.
- **Verify you extracted the full package**: Errors mentioning missing runtime files, files in use, or `changes.json` usually mean an incremental `.patch.zip` was extracted standalone, or an antivirus tool quarantined part of the folder. Download the full `Obsyc-v*-win-x86_64.zip` package, extract all files into a dedicated non-system folder (such as `D:\Apps\Obsyc\`, never a bare drive root or `Program Files`), and add that folder to your antivirus exclusions.
- **Immediate crash when starting tasks**: Open **Settings → Display & Engine** and test **Communication Compat Mode** if a local security hook interferes with default IPC.

## Tasks Stay on "Starting" Forever After Clicking Start

- **Check the bundled Python runtime yourself**: In the install folder run `.\python\python.exe -c "import sys;print(sys.version)"`. It should print a `3.12.x` version string. If a console window appears with no output, or Windows reports a missing DLL, the package was not extracted completely or your antivirus quarantined files such as `python312.dll`.
- **Re-extract the full package**: Rename or delete the current install folder, extract the complete release archive again (never overlay an incremental `.patch.zip`), and add the folder to your antivirus exclusions first.
- **Still stuck?** Export logs via **Settings → Data & Privacy → Export Logs** and report the issue. Recent builds probe the bundled runtime before starting the agent, and connection failures now record the child exit code and recent output in the log.

## "No windows found" or Black Screen Capture

- **Keep the game unminimized**: Make sure the *Petit Planet* client itself (not just the launcher) is open on your current virtual desktop and **not minimized** to the taskbar. Windows stops rendering minimized windows, resulting in black or frozen frames.
- **Match Administrator privileges**: If *Petit Planet* runs as Administrator, close and restart `Obsyc.exe` as Administrator.
- **Multi-monitor or hybrid-GPU laptops**: Move the game window onto your primary monitor in Windowed or Borderless mode, then click **Disconnect** and **Connect** in **Connection Settings**.

## Recognition Works, but Keys and Clicks Do Nothing In-Game

- **Run Obsyc as Administrator**: Windows User Interface Privilege Isolation (UIPI) allows a non-elevated app to capture screenshots of an elevated game window while silently dropping all simulated mouse clicks and keystrokes. Right-click `Obsyc.exe` and select **Run as administrator**.
- **Sync custom in-game keybinds**: Check the dialogue advance key in **Settings → Runtime & Hotkeys → Game Keybinds & Dialogue Assist**. Check other custom keys in tasks that expose them.

## HDR Looks Washed Out, Over-Bright, or Misses Golden-Rim Shadows

- **Check HDR Capture Compatibility**: Open **Settings → Display & Engine → HDR Capture Compatibility (Windows)** and verify it is set to `Auto Detect (Recommended)`. On multi-monitor setups where Windows reports mixed HDR states, switch to `Force HDR FP16 Capture` (applies live without reconnecting).
- **Fine-tune HDR Brightness Compensation**: Adjust the **HDR Brightness Compensation** slider (`50%` to `150%`, `5%` steps, hot-applied immediately) between `85%` and `115%` if sunlit water or UI slots still look clipped or dark relative to your Windows SDR white level.
- **Reconnect after toggling Off**: Switching to or from `Off (Keep SDR)` requires reconnecting the game window in **Connection Settings**.
- **Disable third-party post-processing**: Turn off NVIDIA Game Filter, ReShade, and third-party screen tint overlays, which alter pixel colors after the game renders.

## Coastal Patrol Walks Past Shadows, Misfires, or Stops Immediately

- **Match your display aspect ratio**: Verify **Settings → Display & Engine -> Game Display Profile** matches your game (`16:9 Windowed (default)` or `16:10 Fullscreen`), and zoom the in-game camera out slightly so the shoreline and water band stay clearly visible.
- **Match the fishing mode to the water type**:
  - Use **Coastal Patrol Auto-Fishing** only on home-planet or island **ocean beaches and shallows**. If started inside town plazas or beside freshwater, Coastal Patrol intentionally halts in place and logs a notice.
  - Use **[Pond Auto-Fishing](features/pond-fishing.md)** for ponds and inland lakes with a prepared white-line route.
  - Use **Galactic Bazaar Bridge Auto-Fishing** for the Galactic Bazaar canal arch bridge.

## Auto-Fishing Stops for Out-of-Food or Does Not Eat at 0 Strength

- **Slot food onto `Z` beforehand**: Equip food that restores Strength in the in-game quick food slot (`Z`) before starting. When the slot is empty or runs out at `0` Strength, Obsyc stops by design instead of dry-casting indefinitely.
- **Keep HUD overlays closed**: Before pressing `Z`, Obsyc checks that no tool is mid-use and no map, dialogue, or popup covers the HUD so `Z` inputs are never swallowed.
- **Batch-cook easy rations**: Open **Cooking Recipe Workbench**, turn on **Normal Ingredients Only** under **Advanced filters** on the Recipes tab and sort by Strength to pick a dish that uses no rare ingredients, then batch-cook it with [Auto-Cooking](features/cooking.md).

## How to Benchmark Local AI Inference Performance

To check whether fishing, tree chopping, or dialogue recognition is limited by this machine's compute, open **Settings → Privacy, Data & System → Inference Benchmark** in the app; no game window or task is required:

1. Choose a backend: `CPU`, `DirectML (GPU)`, or `Compare CPU & DirectML` (DirectML is Windows-only). DirectML tests default to the inference device selected under Settings → Display & Recognition Engine, and you can also switch it in the dropdown on the benchmark page; Auto tries devices in automatic order.
2. Adjust timed runs and warmup runs as needed, then click **Run benchmark**. The first DirectML session may take tens of seconds to initialize.
3. Results show initialization time, mean / P50 / P95 / P99 latency, and operations per second for fish detection, line/coastal/chop segmentation, and reticle classification, plus typical pond and coastal vision pass times with a reference grade. The comparison mode computes speedups only for models that stayed on DirectML for the entire run, marks the rest as CPU fallback (not comparable), and shows the actual device.

- The benchmark measures raw model inference only — no screen capture, OpenCV pre/post-processing, OCR, or key/bite waits — so the grade is not equal to in-game catch throughput. Run it once with the game closed and once with the game running to see CPU contention; if DirectML helps some models but hurts others, decide with the comparison measurements.
- The last result is saved locally and remains visible when you reopen the settings page.

## Antivirus Alerts or Windows Smart App Control Blocks the Agent

- Obsyc is open-source under `AGPL-3.0-only`, with all source code and GitHub Actions release builds published in the official repository. Unsigned portable binaries and input-simulation libraries occasionally trigger heuristic false positives.
- Verify you downloaded from official [GitHub Releases](https://github.com/Ycituss/Obsyc/releases) or [MirrorChyan](https://mirrorchyan.com/zh/projects?rid=Obsyc&source=obsyc_readme), add the extracted Obsyc directory to your antivirus exclusions, or check **Windows Security -> App & browser control -> Smart App Control** if `python.exe` is blocked from spawning.

## Linux (GNOME Wayland) Troubleshooting

- **Clicks miss their targets under Portal, or logs say `1152×720` does not match the display profile**:
  - When running fullscreen on a 16:10 display, set **Settings → Display & Engine -> Game Display Profile** to **`16:10 Fullscreen`**.
  - In GNOME's ScreenCast prompt, share the **Entire Screen / Monitor** rather than a single window, and verify the UInput width/height fields match that monitor's pixel resolution.
- **Portal controller fails to open `/dev/uinput` or ignores input**: Confirm your user has read/write permissions on `/dev/uinput`, or switch to the Gamescope controller (which uses `libei` and needs no `/dev/uinput` access).
- **Gamescope controller finds 0 instances**: When using a Flatpak launcher (such as `anime-games-launcher`), Gamescope launched inside the sandbox isolates its socket from the host `$XDG_RUNTIME_DIR`. Wrap the Flatpak launcher with host `gamescope` instead (see [Connection, Display & HDR](connection.md#linux-gnome-wayland-connection--verification)), and check host visibility with:
  ```bash
  ls -la /run/user/$(id -u)/gamescope*
  pw-cli list-objects Node | grep -i gamescope
  ```
- **Tasks fail to spawn the Python Agent**: Run `uv sync` in the repository root (or set `OBSYC_PYTHON` to a Python 3.12 interpreter with `obsycfw`, `numpy`, `opencv-python`, and `scipy`), and launch dev mode via `cd client && pnpm run dev:app`. See [Build & Packaging](../develop/build.md#linux-development--runtime-experimental).
- **`Start Game` and `Close Game` do not appear**: Both rely on Windows launcher paths and Win32 process APIs and are hidden on Linux by design; launch and close the game through your community launcher.

## Reporting Bugs & Exporting Diagnostic Logs

When a task fails, click **Report this failure** next to its status in the task details or on the corresponding failure line in the log panel. For repeated failures, choose the specific log entry. Check the task ID and time in the preview, then describe what you saw. Log entries without a confirmed task owner have no report button. If the run history is incomplete, add the approximate failure time.

For other issues, follow the steps below. If the report page is already open, continue at step 2.

1. Keep your logs, select the affected tab and open **Settings → Report a bug**. Describe what happened, when and where, how to reproduce it, the expected result and the stage of failure. Add the game resolution, window mode and system HDR status under **Game display**. `HDR capture` only describes the capture setting.
2. Check the preview for your UID, nickname, island name and credentials, then click **Copy text**. On desktop, **Export Logs** creates a diagnostic archive up to `24.5 MB`. It may include up to three error or debug screenshots with the UID regions at the lower right and in the title of the in-game phone masked. Check the logs and screenshots for personal information before sharing.
3. Click **Save as image** to save the preview as a PNG, even without screenshots. To include screenshots, add or paste them first and open each thumbnail to hide private details. The PNG combines the preview and screenshots. You can also use **Copy as image** to paste the result into QQ. For GitHub, attach individual files from **Save screenshot** or use **Export report ZIP** to include the preview, redacted screenshots and any selected logs. Only select **Include full diagnostics** on desktop if a developer asks for the logs. If the ZIP exceeds 25 MB, extract it and attach the diagnostic archive and screenshots separately.
4. Click **Open GitHub form** to open the [bug report form](https://github.com/Ycituss/Obsyc/issues/new?template=bug_report.yml). Fill in the version, paste your report into **Steps & Behavior**, optionally attach the archive and submit. The client does not submit reports automatically. You can also share the report in user QQ groups 1 through 5 (`1131051992`, `1139251633`, `1129074063`, `1140330401`, `633120135`).

## Recovery and cleanup across installations

Quit all clients and headless hosts using the directory. When removing a single copy, keep its data. Verify the other installation while the original environment is available before clearing shared credentials. Keep real configs, backups, pairing cookies and vault contents out of issue reports.

| Situation | Effect and action |
| --- | --- |
| Same OS user, two directories | The update CDK, GitHub PAT and config master key are shared per project. Removing the key affects the other copy and historical backups. Weixin bindings depend on the app and data directory. Check and rebind after a move. |
| Different users, one directory | Keep locked fields intact and return to the original OS account. The Web device registry lives in `config/web-devices.json` under the data directory. Sharing it shares registrations. Revoke devices before handover. |
| Moving directories or machines | Copying files leaves OS keys behind. Restore ordinary settings, re-enter update and notification credentials, check proxy and launch arguments and revoke devices on the original host before copying. Exclude old device registrations from restore and pair again as needed. Pairing again does not revoke old sessions. Browser and automatic publishing have separate records. Public profiles cannot claim previous posts. |
| Active cleanup | Revoke tokens at the provider, unlink Weixin and revoke paired devices. Removing local data or vault entries cannot invalidate provider tokens. Close market posts before removing local profiles, drafts and publication state. |
| Locked fields | Unlock the vault and retry as the original user. Reset removes locked fields. Recovering ciphertext in older backups requires the original key. |

Run `Obsyc.exe --preview-credential-cleanup --project Obsyc` in a terminal to enumerate matching entries for the current user. Alternatively specify an absolute directory containing interface.json with `--install-dir`. Use the corresponding executable on macOS or Linux. For a Windows GUI binary, append `2>&1 | Out-String` in PowerShell to capture stderr. The preview reports matches and additional known keys that cleanup would try. It cannot count installations. A failed inventory means counts are unknown. Project and installer cleanup leave directory-specific Weixin keys and any host publication keys in place. Omitting both project and directory previews the entire service, including other projects and these bindings. Do not combine preview and deletion flags.

## Uninstalling Obsyc & Cleaning Up Residual Data

- **Windows installer removal**: Running `Uninstall.exe` or uninstalling from Windows Settings keeps `config/`, `cache/`, `logs/`, `debug/`, `debug_exports/`, and OS credentials by default; however, any interactive uninstall (whether you choose **Yes** or **No** to delete data) removes autostart scheduled tasks (`MXU` / `MXU-<project>`, prompting for UAC when needed) and legacy `HKCU\...\Run` entries owned by that directory. Silent `/S` uninstall also keeps user data and OS credentials and never triggers a UAC prompt; it still cleans owned legacy `HKCU\...\Run` entries, but skips scheduled autostart task cleanup when run without administrator privileges (use interactive uninstall, run `/S` from an elevated terminal, or follow the manual steps below when you need that cleanup).
- **Choosing to delete data**: If you choose **Yes** to delete data during an interactive uninstall, the uninstaller additionally removes the runtime directories above; when uninstalling the registered primary installation, it also clears the project's OS credentials (`mirrorchyan-cdk`, `github-pat`, and the `config-v2` config master key).
- **Sharing one install directory across Windows accounts**: The config file can be shared, but sensitive fields (external notifications, launch args, password options) are encrypted with each Windows account's own OS credentials and cannot be decrypted by other accounts. The client then starts in compatibility mode: regular tasks and settings can still be edited and saved, and locked ciphertext is preserved as-is. To reconfigure those fields under the current account, remove the locked items first or click **Reset Locked Encrypted Secrets** under **Settings → Notifications** (a safety backup is created before resetting).
- **Coexisting with a portable copy**: OS credentials under service `com.obsyc.mxu` are shared per Windows account and project name. If you also use a portable copy of Obsyc, choose **No** when uninstalling the primary installation so the shared config master key is preserved. Uninstalling a secondary or portable directory automatically skips OS credential removal.
- **Manual cleanup if UAC was cancelled or `Obsyc.exe` was missing**: In an elevated terminal, run `schtasks /delete /tn "MXU-Obsyc" /f` (and `schtasks /delete /tn "MXU" /f` if present). To remove stored credentials manually, delete `com.obsyc.mxu/*` entries in Windows Credential Manager or run `Obsyc.exe --clear-credentials --project <project>` (without `--project`, every project under `com.obsyc.mxu` is removed, so only use that form when no other project needs its credentials).
- **macOS / Linux cleanup**: Disable autostart in Settings (or remove the LaunchAgent / autostart `.desktop` entry), then delete entries under service `com.obsyc.mxu` in Keychain Access / Secret Service, or run `./Obsyc --clear-credentials --project <project>` (without `--project`, every project under that service is cleared, so only use that form when no other project needs its credentials).

## Why did the test work but no run report arrived?

Manual tests work even with automatic sending off. Check desktop recipients and the run outcome, then follow [Notifications and Troubleshooting](notifications.md) to check history and duplicate channels.
