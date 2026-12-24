# Settings, Themes & Updates

Open Settings with the gear icon. Desktop settings are grouped under General & Interface, Game & Automation, Notifications & Connections, and System & Maintenance. Support & About contains bug reports and version information. On mobile, swipe the tabs horizontally.

## Appearance & 8 Accent Palettes

![Appearance settings: languages, themes, and 8 built-in accent colors](../../images/settings-appearance-en.png)

- **Interface scale** (desktop): Choose a preset, or use the slider or −/+ buttons to adjust the scale from 50% to 200% in 5% steps (default: 100%). Release the slider to resize text, icons, and controls together. The setting is saved locally. Click **Reset** or press `Ctrl+0` (`Cmd+0` on macOS) in the main window to restore 100%. Existing task shortcuts take priority. The game and separate overlays are unaffected. For the web panel, use browser zoom.
- **Language**: Choose `System`, `简体中文`, `繁體中文`, `English`, `日本語`, `한국어`, or `Tiếng Việt`. Both Simplified Chinese and English cover the full desktop interface, system tray menu, Fishing Report, and all three planning workbenches (note that in-game OCR templates still target the Simplified Chinese game client). Vietnamese is community-maintained: it covers the core interface, tasks and options, and official handbook names, and falls back to English for anything not yet translated.
- **Theme**: Switch between `System`, `Light`, and `Dark` modes (also accessible via the sun/moon button in the top-right bar). Rarity tags, Fishing Report calendar heatmaps, workbench chips, and active button foregrounds automatically adapt contrast to the active theme.
- **Accent Color**: Pick from **8 built-in accent presets**:
  - `Quece Sky` (default)
  - `Petit Planet`
  - `Lemi Starlight`
  - `Blossom Rose`
  - `Mailbox Coral`
  - `Wisteria Violet`
  - `Starry Indigo`
  - `Berry Crimson`
- **Custom Accents & Background**: Define custom hex palettes under **Custom Accents**, or set a custom **Background Image** with adjustable **Background Opacity**.

## Keep on Top & Pinned Opacity

Click the pin button on the right side of the status bar to keep the whole MaaPetit window on top while you play, place crops or flowers, or check a guide and friendship levels without alt-tabbing. The popover exposes three options:

- **Always on top**: pins the main window above everything else. This works with **windowed** and **borderless fullscreen** game modes.
- **Click through while pinned** (on by default): while pinned the window ignores all mouse clicks, so they land on the game underneath — placing crops or flowers and tapping friendship prompts are never blocked. The toggle only applies while pinned and **is remembered** across restarts.
- **Opacity** (40%–100%): applies only while pinned. Enabling click-through automatically brings translucency along — **80%** if you never moved the slider, otherwise the value you last set.

To interact with the window itself while click-through is on, **hold `Alt`** to temporarily restore interaction (drag it, adjust opacity, unpin); click-through resumes as soon as you release the key.

> [!IMPORTANT]
> **The pin and opacity are never saved — only the click-through toggle is remembered.** Pin and translucency are transient display state: restarting the client always returns to an unpinned, fully opaque window, so you never come back to a pinned or half-transparent window you don't remember setting.
>
> **Exclusive fullscreen cannot be covered.** In that mode the game owns the display output directly and no regular topmost window can appear above it — a Windows limitation. Switch the game to **Windowed** or **Borderless Fullscreen** for the pinned window to float on top.
>
> While pinned, the client excludes its own window from screen capture and recording (`WDA_EXCLUDEFROMCAPTURE`) so it cannot pollute recognition frames when it overlaps the game; this is reverted when you unpin. As a result, screenshots or recordings of the MaaPetit window appear blank while pinned — that is expected.
>
> **Click-through and pinned opacity are Windows-only.** Other platforms offer just **Always on top**; those two options are not shown in the popover.

## Hide UID on Windows

**Settings → Overlays → Hide UID** is on by default. While the game is open, a bar covers the UID in the bottom-right corner, with no task or Resident Assist needed: when no task holds the game window, the app looks for it on the desktop once a second. Changes to the switch and to the style below take effect as soon as they are saved, even during a run. When the game runs on a Windows PC, the LAN WebUI can change both under **Settings → Overlays** too.

**Cover style** offers:

- Solid: black (the default), white, or a custom color. For a custom color, enter a code as `#RRGGBB` or `#RGB` (the `#` is optional); the swatch beside it shows the color it recognizes. An empty field uses `#808080`, and a code it cannot read covers in black.
- Mosaic: blocks made only from the colors just left of the bar (above it sit the game's key hints), frosted with white and updated every frame (about 30 ms); no pixel of the UID is drawn in the bar. When it is selected, a red warning below Cover style says that modes other than a solid color cannot guarantee that the UID stays hidden, that you take the risk of the UID leaking yourself, and that you should check the cover with a screenshot or a short recording first.

The bar covers only the UID text, its top clear of the key hints above it. It lets clicks through, follows the game window as it moves or resizes, and hides when minimized. It goes away when the game closes.

The bar does not stop the app from keeping records per account. On some PCs the app's screenshots include the bar. The app then reads the UID from a picture of the game window itself, and the bar stays on the screen.

**Check the preview before streaming or sharing.** The bar is a separate desktop overlay. Capture the entire display to include it. In-game screenshots and OBS Game Capture or Window Capture can still show the UID. Exclusive fullscreen may hide the bar. Moving the window, the first second after the game starts, or reconnecting can briefly expose the UID. For continuous coverage, add a separate mask in your recording or streaming software.

## Game Keybinds & Global Hotkeys

Open **Settings → Runtime & Hotkeys** to configure dialogue, pickup and the rhythm challenge. Resident Assist retains its switches, pickup mode selector and the rhythm challenge's Audio recognition and Free-press taps switches.

- **Auto Dialogue** lets you choose the advance key, dialogue choices, NPC exclusions and blacklist.
- Expand the pickup filters to select a mode, control item pickup, harvesting, snowballs and chests and edit both keyword lists.
- Expand **Auto-Rhythm Challenge** to turn off Audio recognition (on by default) and use vision instead, or to turn on Free-press taps (off by default).

### Using hotkeys while playing

In the desktop client, turn on **Settings → Runtime & Hotkeys → Global hotkeys**. This setting is off by default, so keyboard shortcuts normally work only when MaaPetit has focus. When enabled, keep MaaPetit running and use the shortcuts while the game has focus, on a second monitor, or with MaaPetit minimized to the tray.

| Default key | Action | When to use it |
| --- | --- | --- |
| `F9` | Toggle Resident Assist | Select at least one feature in Resident Assist first. Holding and releasing the key toggles it only once. |
| `F10` | Start the current task queue | Enable at least one runnable task first. |
| `F11` | Stop tasks | Use while a task is running. |

Click a key field and press a new key or combination such as `Ctrl+F10`. Use a different shortcut for each action and avoid `F5` and `F12`. On Windows, enabling global hotkeys also lets you assign the middle mouse button or either side button.

**If a key does not respond**, check **Settings → Runtime & Hotkeys** for a conflict. Choose another combination, or close the app using that key (including other copies of MaaPetit in the tray) and turn global hotkeys off and back on. Other registered shortcuts keep working. If the system delivers the key to MaaPetit, you can still use the affected keyboard shortcut with the client in focus.

If the log shows that MaaPetit detected the start or stop hotkey, check the following entries for the game connection and task status. On Linux with Wayland, global shortcuts may be unreliable. Use the client buttons or tray menu instead.

## General & Local Web Server (`12701`)

- In **Startup & General**, choose startup and tray behavior, the startup instance, automatic execution, account statistics and community services.
- In **Appearance & UI**, adjust animations, enable **Show Option Preview** to see task parameters in the queue, confirm deletions and reset the window layout.
- Desktop **Overlays** controls fishing and minimap displays and, on Windows, the UID cover. In the LAN WebUI, this page offers only the UID cover. The debug overlay stays in **Developer Tools**.
- Use **Display & Engine** for [capture, HDR](connection.md) and recognition. **Runtime & Hotkeys** covers focus loss, wake locks, mouse speed and reconnection.
- Under **Notifications**, add QQ, WeChat, ServerChan Max, a custom webhook or Windows desktop notifications. [Test each channel](notifications.md), then check the master switch and each automatic switch. Grant bot permissions separately in **Remote Access**. Enable queries before allowing remote start and stop. Expand the AI assistant card on desktop for integration instructions.
- **Single instance per folder**: For the same system account, only one MaaPetit instance runs for a given app data directory at a time (on Windows and Linux this defaults to the install folder, so separate install folders still run independently; on macOS installs share `~/Library/Application Support/MXU` per account). If you double-click the app or shortcut while the window is minimized to the tray, MaaPetit restores and focuses the existing window instead of starting a second process that would duplicate WebView2 processes and shared log files.
- **Release game window when idle** (`Settings → Display & Engine`, Windows only, on by default): While connected, MaaPetit keeps capturing the game window, which lowers the frame rate on screens that show the mouse cursor, such as the tool wheel or planet building. With this on, MaaPetit disconnects when tasks finish (the run log and task results are kept), reconnects when a task starts, and no longer connects at startup. Resident Assist is not affected. Turn it off to restore the previous behavior: connect at startup and stay connected.
- **Web Server** (`Settings → Remote Access → Web Server`): MaaPetit embeds a local HTTP and WebSocket server that is **disabled by default**. Enable it manually in Settings when needed; once enabled, it listens on port **`12701`** by default (stepping up to `12702+` if `12701` is busy) and binds to `127.0.0.1`. Turning on **Allow LAN Access** binds `0.0.0.0` (restart required) so you can view live logs, inspect fishing statistics, and start or stop tasks from a phone or another browser on your local network.

  - Click **Pair new device** in **Settings → Remote Access → Web Server** to open the pairing dialog, where you can copy the one-time pairing code or `#pair=` pairing link to confirm directly in a browser (do not share the link). When LAN access is active on a selected LAN address, you can also expand an offline QR code inside the dialog and scan it with your phone camera or default browser to confirm pairing (do not screenshot or share the QR code; closing the dialog only clears it from screen). LAN access uses unencrypted HTTP. After upgrading, enable it again and confirm the warning.
  - **Public Origin (Reverse Proxy)** (`settings.publicOrigin`): Independent of **Allow LAN Access** — a proxy can reach the loopback listener without exposing LAN; restart after changing it. To access the web service from the internet through a trusted reverse proxy or tunnel (such as Cloudflared), enter the public origin of the form `http(s)://host[:port]`, for example `https://<your-domain>`. Leave it empty to reject all public origins. Requests are accepted only when both `Host` and `Origin` match the configured public origin, leaving local and LAN Fetch Metadata protections intact; state-changing writes and WebSocket upgrades on the public origin require a matching `Origin`, while same-origin no-Origin GETs such as heartbeat remain compatible. The server does not trust `X-Forwarded-*` headers, so the proxy must preserve the original `Host` and `Origin` and forward `Set-Cookie` response headers intact; otherwise the browser cannot keep the paired session. `Secure` is added only to responses for requests arriving from that HTTPS public origin, so direct LAN and loopback HTTP pairing continues to work. For live push updates, the proxy must also forward WebSocket upgrades (`Connection: Upgrade` and `Upgrade: websocket`); HTTP operations still work without it, but no real-time connection is established. HTTPS and access control are configured on the proxy. An empty `settings.publicOrigin` explicitly disables public trust without falling back to `MAAPETIT_PUBLIC_ORIGIN`; the environment variable is used only when the config field is absent (common for the headless daemon). The settings page shows the effective public origin and whether it came from config or the environment; restart is required after changes.
  - On desktop, use the active port shown in **Current Access Address**. Server, port, LAN access, and public origin changes take effect after a restart. When several addresses are available, MaaPetit favors Ethernet and Wi-Fi. If your phone cannot connect, select the adapter on the same network as your phone. This choice affects **Copy**, **Open**, and the address used in the pairing dialog for QR codes and pairing links. The server keeps listening on the same interfaces.

| Wi-Fi recommended | Ethernet selected manually |
| --- | --- |
| ![Address list in light mode](../../images/web-server-light.png) | ![Selected Ethernet address in dark mode](../../images/web-server-dark.png) |

> [!CAUTION]
> Pair only devices you trust as local operators. They can view screenshots and logs, change settings and run tasks with the permissions of the MaaPetit process, including administrator privileges when elevated. Keep the pairing code and terminal output private. Do not expose the port to the public internet.

## Headless service

Run `./maapetitd.exe` on Windows or `./maapetitd.sh` on Linux from the full package in the game session. Keep the desktop session active. A fresh directory supports first-time setup in a browser. Only one host can own a data directory. Pair with the desktop server directly, or exit the desktop client before starting the daemon on that directory.

Open `http://127.0.0.1:12701/` and enter the single-use code printed in the terminal or generated in desktop Web Server settings. Terminal codes rotate on use or after ten minutes. Device grants in `config/web-devices.json` survive restarts. The browser cookie lasts one year and renews on use. Pair again after clearing cookies, changing hostnames or switching browsers. Unpairing immediately closes the connection and revokes access across restarts. Closing the browser leaves jobs running. Pair only trusted devices. They can control the game, revoke sessions, edit instances, reorder tasks, select controllers and resources, and configure schedules, startup targets and notifications. Proxy and credential replacements never reveal the previous secret. Theme, layout and active tab are client preferences.

Use `--port` to select an exact port, `--base-dir` to locate interface.json, `--data-dir` to isolate data and `--no-web` to run only the scheduler. Stop with Ctrl+C. Enable LAN access only on a trusted network. Confirm the warning in desktop settings and restart, or explicitly pass `--allow-lan` to the daemon. Both listen on all IPv4 interfaces. Open `http://<LAN-IP>:12701/` using the actual port. HTTP exposes pairing codes, long-lived credentials and screenshots to interception. Unpair any device whose credentials may have leaked. Avoid public networks and never forward this port to the internet.

Use a LAN IP or `.local` hostname and the listening port. The browser uses the page origin, and the host still checks the hostname, port and origin. To access through a trusted reverse proxy or tunnel, configure **Public Origin (Reverse Proxy)** in settings or set `MAAPETIT_PUBLIC_ORIGIN` for the daemon; only the matching `Host` and `Origin` are accepted, and all other external domains and ports remain rejected.

The scheduler records the first matching policy per instance and local minute before submission. It skips missed minutes and does not retry in the same minute after failure or restart. Automatic launch uses the saved startup instance and manual-launch preference. Unattended discovery supports one matching Win32 window or one Gamescope instance. The browser can select a registered pre-action or the project launcher. Register new programs, arguments and paths on the host. Complete Portal authorization in the game session. Check `debug/maapetitd.log` for errors. The log panel shows the latest 200 runs. Result delivery supports custom and legacy webhooks and QQ bots.

In **Data & Privacy**, back up and restore shared settings or transfer JSON between hosts. Transfers exclude executable registrations, credentials, notification channels, proxies and background files. Browser log downloads contain client-visible logs. Export the full diagnostic archive locally.

The browser can check official releases. Installation requires a matching Windows x64 portable package with a digest and both host executables in the project directory. Updates retain pairings when the host uses the same data directory.

| Pair with the host using a one-time code | Choose starter instances on first use |
| --- | --- |
| ![Pair with the host using a one-time code](../../images/web-pairing.png) | ![Choose starter instances on first use](../../images/web-setup.png) |

## Online Incremental Updates & Proxy

Proxy URLs containing credentials are encrypted as a unit on save or migration. Updates pause if other locked settings prevent migration. If the key is unavailable, updates stop until you restore access to the original credentials or reset locked entries on the desktop and configure the proxy again.

MaaPetit keeps automatic updates always enabled: new releases are checked and downloaded automatically, then installed and restarted once no task or resident assist is running. Open **Settings → Updates & Network** and switch between the **Stable** and **Beta** channels to control update frequency and stability:

- **MirrorChyan CDN**: Enter an optional **MirrorChyan CDK** to download small incremental `.patch.zip` updates over MirrorChyan's accelerated CDN.
- **GitHub & Custom Mirrors**: Without a CDK, free updates automatically race built-in mirror routes against direct GitHub downloads and pick the fastest link. You can also list your own prefixes under **Custom GitHub Mirrors (Optional)** (and optionally enable **Skip speed test and use custom mirrors only**). Official SHA-256 hash verification applies to every download regardless of route.
- **Network Proxy**: Supports HTTP and SOCKS5 proxies (for example `http://127.0.0.1:7890`) for GitHub update checks when no MirrorChyan CDK is configured.
- **GitHub Token & Built-in Guide**: Unauthenticated requests to the GitHub API are rate-limited per egress IP (`60` per hour), so shared networks often hit "The GitHub route is rate-limited" while checking for updates. Enter a personal access token under **Settings → Updates & Network -> GitHub Token (Optional)** to raise the limit to `5,000` per hour per account. If you are unsure how to create one, click **"How to get a token?"** next to the field to open the built-in guide, which walks through a fine-grained token (recommended) or a classic token in your interface language and links straight to the GitHub creation page with the name pre-filled.
  - The guide also warns that a classic token should have **no scopes selected**. Checking `repo` would grant read and write access to all your private repositories, while this client only reads public release metadata, so a token without scopes is sufficient.
  - The token is transmitted only once when you save it and is then held by your OS credential store. If you suspect a leak, deleting it in Settings is not enough — also revoke it on the GitHub token list page.

## Logs, Privacy & Optional Diagnostics

- **Report this failure**: Open a failure from task details or a log entry. The report marks the failure with `>>>` and includes messages from nested tasks in the same run. When available, the form fills in the failed node and stage (Action or Recognition) and the captured frame size at the start of the flow. The capture may be scaled. You can edit both fields. Text and image reports include up to 10 entries on each side. The ZIP includes up to 25 on each side in `logs.txt`, including ordinary progress messages. The report keeps existing messages from this tab and fills any remaining space before the failure with matching framework events. If the logs are unavailable or the task cannot be identified, the report keeps the original messages. Collection stops at other task events. If no matching start and failure can be verified, only the confirmed failure entry is kept when available. Links are cleared on restart.
- **Report a bug**: Open **Settings → Report a bug** to see failed or running tasks in the current tab, its 21 most recent errors or warnings, and available version and system information. **Refresh diagnostics** keeps your edits. Leaving the page clears the draft.
- **Export report ZIP**: The ZIP includes `report.txt`, selected logs and any screenshots you add. Screenshots are optional. Expand the log list to check any entries beyond the preview. On desktop, **Include full diagnostics** is off by default. Select it only when requested by a developer. It runs **Export Logs** locally and attaches the result as `diagnostics.zip`, which may include logs and selected settings from other tasks. It may also contain screenshots with the UID region masked. A successful export or disabling logs clears the selection. Disabling logs also removes them from the report and ZIP.
- **Add screenshots**: Select, drop or paste up to three PNG, JPEG or WebP images, each up to 10 MB and 32 megapixels. Images stay on your device and are resized to at most 1920 pixels on the longer side. The client hides the usual UID areas at the bottom right and in the title of the in-game phone. It also allows for black bars around the game, so some screenshots get a few extra black blocks. Open each thumbnail and drag to cover other private details, especially on cropped screenshots. You can undo manual marks or remove the image. Leaving the page clears all screenshots.
- **Export, Storage & Cache Cleanup** (`Settings → Data & Privacy`): Click **Export Logs** to pack recent runtime logs and redacted diagnostics into a single `.zip` archive (capped at `24.5 MB`) with up to three error or debug screenshots. The client masks the UID regions at the lower right and in the title of the in-game phone, and re-encodes each image. Unusual layouts can leave the UID visible. Check for UIDs, nicknames and chat messages before sharing. MaaPetit enables 7-day log retention, per-directory storage caps, and automatic startup cleanup of rebuildable WebView cache and orphaned update packages by default; you can inspect per-directory disk usage, adjust retention days, or clear logs and local caches with one click.
- **Telemetry & Privacy Boundaries** (`Settings → Data & Privacy → Help Improve the Software`):
  - Telemetry is automatically blocked in debug and development builds, configures Sentry with `send_default_pii(false)` and an anonymous hashed machine ID, and summarizes free-text inputs (such as launcher paths or webhook URLs) strictly as `'filled'` or `'empty'`.
  - When **Error & Crash Diagnostics** or **Visual Scene Sampling** (capped at 8 frames per device per day per version across fishing and white-line tasks, including at most 2 routine frames) uploads a diagnostic frame, MaaPetit masks the UID at the bottom right and in the title of the in-game phone black before encoding the JPEG. See the [MaaPetit Privacy and Telemetry Policy](privacy-policy.md) for full field scopes, recipients, and retention details.
  - Switch **Error & Crash Diagnostics**, **Anonymous Usage & Performance Telemetry** and **Visual Scene Sampling** on or off separately, or turn all three off together.
