# Obsyc Risk Disclaimer

Version 1.0 | Revised December 27, 2026

This Disclaimer is entered into between you and the Obsyc Project Team ("the Team") regarding usage risks, technical support boundaries, and liability limits for Obsyc, and applies together with the [User Agreement](user-agreement.md). Please read this Disclaimer before enabling automation features for the first time. You may ask the Team to explain any terms that materially affect your rights.

> [!WARNING]
> Carefully consider the following risks before proceeding. Even when using unmodified official releases from the Team, your game account may still face restrictions or bans. Automated input may consume unintended items, submit unintended actions, or cause irreversible changes to game progress. If you cannot accept these risks, do not enable automation features.

## 1. Game Rules and Account Penalties

Obsyc assists gameplay through visual recognition, OCR, audio recognition, and simulated keyboard/mouse input. The Team does not read or modify game process memory, inject code into the game process, or extract or reuse game login sessions.

**These technical boundaries do not represent authorization from the game operator to use Obsyc.** The game operator may restrict features, claw back rewards, or suspend/ban accounts using automation tools under its own terms of service and enforcement policies. Please monitor in-game announcements and official enforcement notices (for example, the [official notice on third-party cheat/automation enforcement](https://www.miyoushe.com/planet/article/80315171); if an external link changes or becomes unavailable, refer to the latest official game announcements).

The Team does not guarantee that any version, parameter, runtime duration, or usage pattern avoids penalties. Past penalty-free use, other players' experiences, or third-party seller claims do not constitute account-safety guarantees.

## 2. Automated Actions and Irreversible Consequences

| Scenario | Possible Consequences | Recommended Precautions |
| --- | --- | --- |
| Game updates, resolution or keybind changes, screen obstructions, lag, or recognition errors | Wrong target selection, repeated clicks, navigation drift, or interrupted runs | Observe briefly after updates; verify aspect ratio, HDR settings, keybinds, and task options |
| Auto-cooking, free-cooking exploration, auto-eat, shop actions, reward claims, and cleanup tasks | Unintended use of rare purple/gold ingredients, currency, or items; irreversible deletion of read mail | Double-check quality caps, reserve counts, run limits, and spending options before enabling irreversible actions |
| Background mouse borrowing, focus changes, or OS privilege changes | Temporary cursor takeover or input sent to another window | Stop active tasks and Resident Assist before payments, password entry, or logins |
| Scheduled runs, auto-run on startup, disconnect recovery, or remote triggers | Tasks running at unexpected times or on the wrong game account | Verify schedules, target account, and recovery settings; revoke remote access before leaving shared machines |

**If unexpected behavior occurs, stop both the task queue and Resident Assist first, then disable relevant schedules and remote triggers.** By default, `F11` stops the task queue and `F9` toggles Resident Assist (use your custom keys if changed). **Note: Global hotkeys are disabled by default.** Unless you manually enable global hotkeys under Settings -> Runtime & Hotkeys, pressing `F11` or `F9` while the game is in the foreground or Obsyc lacks focus will not take effect; switch focus back to Obsyc first, or enable global hotkeys in advance. If tasks cannot be stopped normally, exit the desktop client and verify that any background headless daemon (`obsycd`) has stopped. Closing a browser tab, minimizing the window, or switching accounts does not necessarily terminate active tasks.

## 3. Third-Party Tools, Bundled Sales, and Impersonation

Obsyc's creature handbook, spawn-condition filters, and collection tracking rely solely on local reference data and UI recognition. **Tools that read game process memory to display real-time locations, species, or counts of creatures on the map, even if advertised as "read-only, no write, no injection", are strictly rejected by the Team and carry an extremely high ban risk.**

Do not purchase, install, or run such tools, and never combine them with Obsyc. If already installed, stop and uninstall those tools and third-party bundles immediately. Running them alongside Obsyc does not reduce their risk.

The Team has never participated in bundled sales and has never authorized any individual or group to promise "anti-ban" or "zero bans" under the project's name. Displaying Obsyc's name, icon, interface, or logs does not imply endorsement by the Team.

Unofficial modified builds, patches, repacks, and remote piloting services may introduce malware, account compromise, privacy leaks, or financial loss. Never share passwords, verification codes, pairing secrets, login QR codes, or device control with sellers or strangers.

## 4. Device Control and Information Exposure Risks

1. **Remote Control.** Paired devices can view screens, inspect logs, change settings, and run tasks with the client's existing permissions. Both the built-in desktop Web server and the headless daemon (`obsycd`) serve plain HTTP only without built-in LAN TLS certificate support; use them only on trusted local networks, never expose ports directly to the public internet, and place a reverse proxy in front if HTTPS is needed. If unexpected connections occur, unpair devices under Settings -> Remote Access, stop the Web server, and restart as prompted.
2. **Notifications and External Integrations.** QQ bots, WeChat ClawBot, ServerChan Max, custom webhooks, and other receivers may retain notification content, task results, and remote commands; misconfiguration can send messages to unintended recipients. Enabling MCP write access for external AI tools can also change subsequent task selections and parameters.
3. **Screenshots and Logs.** Automatic UID masking only covers the standard lower-right region and the title of the in-game phone, and may miss UIDs under unusual layouts, resolutions, or cropping; nicknames, island names, chat messages, or other window contents may still appear in screenshots or logs. Review files carefully before exporting or sharing. Enabling Error & Crash Diagnostics or Visual Scene Sampling may automatically upload screenshots as detailed in the [Privacy and Telemetry Policy](privacy-policy.md).

## 5. Service Warranties and Liability Boundaries

The Team provides free open-source software and related support on an "as-is" basis within available technical resources. Due to game updates, hardware differences, network conditions, model recognition accuracy, and third-party service changes, the Team cannot guarantee uninterrupted availability, error-free execution, or specific in-game outcomes. Pre-release versions (such as `beta` or `rc`) and features marked experimental may carry additional compatibility or stability issues.

The Team cannot overturn or appeal penalties independently imposed by the game operator, and assumes no after-sales, compatibility, or compensation obligations for issues caused solely by third-party tools, modified builds, third-party sales, or external online services. Where an issue also involves a defect in Obsyc itself or data processing by the Team, you retain the right to report it and seek remedies under applicable law.

**Each party bears liability in accordance with applicable law based on actual conduct, fault, and causation. Statutory liability that cannot be excluded or limited by law, including liability for personal injury or property loss caused by willful misconduct or gross negligence of the Team, is not excluded by this Disclaimer.** Acknowledging these risks does not waive your statutory rights to seek compensation, file complaints, or pursue legal action.

## 6. Issue Reporting and Confirmation

- To contest game account penalties, appeal through official game customer support. For third-party commercial disputes, retain order and chat records and contact the seller or marketplace platform.
- For Obsyc bugs, submit redacted reports via [GitHub Issues](https://github.com/Ycituss/Obsyc/issues). Do not publish full logs, credentials, or unreviewed screenshots publicly.
- For impersonation, privacy incidents, or questions about this Disclaimer, contact a group administrator via the latest official user groups listed under [Community & Feedback](https://github.com/Ycituss/Obsyc/blob/main/README.en.md#community--feedback) in the repository, or use any private contact channel published in the repository or on the project website.

This Disclaimer takes effect once you actively check and confirm acceptance. Material changes to liability scope will be highlighted for renewed confirmation. Governing law and dispute resolution follow the [User Agreement](user-agreement.md).

**Confirmation Statement**: I have read and agree to the Obsyc Risk Disclaimer, understand the risks of account penalties, automated input errors, irreversible losses, and remote control, and acknowledge the liability boundaries and remedies.

**Obsyc Development and Maintenance Team**
