# Notifications and Troubleshooting

On desktop, open **Settings → Notifications & Connections → Notifications**. For failure alerts only, connect one channel and select only the failure outcome. Check chopping progress, fishing alerts and subscriptions separately.

## Send yourself a test

1. Choose a channel below. Adding a QQ Bot, ServerChan Max or Custom Webhook turns on **Enable external notifications**, which is off by default. Existing channels may resume sending.
2. Click **Send test** and check the recipient app. You can test a usable channel with the master switch or its **Automatic** switch off. The report preview only shows samples.
3. Enable both switches and check the automatic recipient list, even for a linked WeChat account. This list checks local configuration only. It cannot verify connectivity.

| Channel | Setup and checks |
| --- | --- |
| QQ Bot | Scan with the receiving QQ account and add the bot as a friend, or pair with BotKey below. Use a dedicated bot to avoid disconnecting another app. Markdown tests use a fixed sample. Try plain text first. |
| WeChat ClawBot | Consent to verification, scan and send the code to the bot within five minutes. Keep the panel open until confirmed. Scanning may affect existing connections. Link again if authorization expires. |
| ServerChan Max | Copy the SendKey from the console. The collapsed card shows the configuration status. Long reports can arrive in several messages. If rate limited, wait as directed. For partial or unknown results, check the console before resending to avoid duplicates. |
| Telegram | Get a Bot Token from [@BotFather](https://t.me/BotFather). Send `/start` in private or allow the bot to post in the group. Enter the numeric chat ID including any minus sign. Add a topic ID to target a specific topic. Test and check where the message arrived. |
| Bark | Copy the Device Key from the iOS Bark app (without the `https://api.day.app/` prefix), and optionally set a group and notification level. Uses the official `api.day.app` service only. Send a test first and check your device. |
| Custom Webhook | Enter a URL accepting JSON POST requests. Put each header on its own line as `Name: Value`. For a receiver expecting a text field, try `{"text":"{title} {content} {time}"}`. Keep placeholders inside JSON string values. Omitting `{content}` drops the message body. Upgrades remove legacy GET URLs. |
| Windows desktop | Enable on this PC and send a fixed test. Task details may appear on the lock screen. See System notifications below. |

Telegram sends plain text only. It never reads chats, looks up IDs or handles commands. For a forum group's default General topic, leave the topic ID blank even though its link contains `/1` (passing `1` causes the Bot API to return `400 message thread not found`). Group members may see task names, statistics and shopping details. The token and destination are encrypted at rest. On the web, enter the token, chat ID and any topic ID you want to keep together. Entering only the token or chat ID pauses delivery and preserves the previous destination. Adding or editing a target leaves the master switch unchanged and turns off automatic delivery for that target. After testing, check which other channels may resume and enable both switches. To stop, disable automatic delivery for Telegram or delete the channel. Long messages arrive in parts. Wait if rate limited. Check the chat before resending a partial or unconfirmed delivery.

Bark sends plain text only through the official endpoint `https://api.day.app/push` and does not accept custom server URLs. The Device Key is encrypted at rest. On the web, saved Device Key and group values stay hidden. LAN web sessions can only toggle the automatic switch; on localhost web, leaving them blank while changing the level or switch preserves the existing device, and replacing the Device Key requires re-entering any group you want to keep. Adding a channel or editing the Device Key leaves the master switch unchanged and turns off automatic delivery for that target. Test first before enabling both switches. Long messages split automatically to fit within the APNs payload limit. Critical alerts require Critical Alerts permission for Bark in iOS settings. Check your device before resending a partial, unavailable or unconfirmed delivery.

A Custom Webhook template must be valid JSON. Only literal `{title}`, `{content}` and `{time}` in string values expand, each exactly once. Keys cannot contain these placeholders. Ordinary keys such as `__MXU_PH_TITLE__` are valid. Quotes, line breaks and placeholder-like text in the message remain intact. Use printable ASCII or tabs for header values. Header names must be unique regardless of case.

### Local and LAN Webhooks

Public destinations work by default. Use the final URL for every Custom Webhook. The client connects directly without redirects or system proxies. Omit the client-managed `Host`, `Content-Length` and `Transfer-Encoding` headers. Other fixed official-endpoint channels (QQ Bot, Telegram, Bark, ServerChan Max and WeChat ClawBot) also forbid redirects, while following OS and environment proxy settings.

For a local or LAN receiver, expand the channel on the desktop, review its URL, headers and body template, then select **Allow local network access** and confirm. Existing local channels also need approval once after upgrading. This covers both tests and automatic delivery. Paired Web clients can test the exact same configuration. Select **Revoke local access** to stop future local requests. Saving changes to these fields, changing the channel ID or deleting the channel invalidates approval. Legacy task-queue Webhook GET actions only connect directly to final public URLs (no system proxy, no redirects, and 2xx required for success); use a Custom Webhook notification channel with local approval for loopback or LAN receivers.

For a headless host, stop any host using the same data directory. Run `obsycd --private-webhook allow` with the usual `--base-dir` and `--data-dir` options. Find the channel ID in `settings.externalNotification.configs`. Supply only the original values of `id`, `url`, `headers` and `body` as JSON on standard input and close the stream. Omit extra fields such as `type` and `enabled`. Do not paste `enc:v2` ciphertext. An example is `{"id":"receiver","url":"http://localhost:8080/notify","headers":"","body":"{}"}`. The command exits after the update. Restart the daemon normally. To revoke, use `--private-webhook revoke` with the same JSON. Keep credentials out of command-line arguments.

## Pair a QQ bot with BotKey

The web client sends the AppSecret to the host. Use a trusted network or pair directly on the desktop when using a public network.

1. On desktop or in a local loopback web session, expand **QQ Bot** and choose **Bind with BotKey**. Enter the AppID and AppSecret from the QQ bot console separately, or paste `AppID:AppSecret` into either field.
2. Select **Start pairing**. When connected, use the receiving QQ account to send the bot a direct message containing only the eight digits shown, including any leading zeros, within five minutes. Keep the card open until the recipient appears.
3. Select **Send test**. Pairing verifies incoming direct messages. Proactive notifications also require QQ to allow the bot to initiate direct messages. If delivery fails, check delivery history and the bot’s permissions.

The card shows the new recipient once the host confirms the save. If confirmation fails, check connectivity and write access to the configuration directory. Check the current recipient on the desktop before retrying. Cancellation and expiry preserve the previous binding.

If the same bot handles commands, turn off Bot command queries before pairing and restore the switch afterwards as needed. The first enabled QQ bot handles private commands according to the existing switches.

## System notifications

In the Windows desktop app, open external notification settings and select “System notifications · This desktop”. It starts off. Older settings and imported channels cannot grant access. Enabling or testing registers Obsyc for the current Windows user. A fixed test works with automatic delivery off. If blocked, review Windows notification settings and select “Check permission”. Web clients can view receipts only. Headless hosts cannot send desktop messages.

Enable automatic delivery and select events. Use this target alone or alongside network channels. Notification Center may retain task details. Accepted means Windows took the request. Check Do Not Disturb, banner preferences and tray behavior separately. For unknown results, check Notification Center before retrying. Queue notifications and Webhook GET actions still execute independently at their queue positions. Turning this target off stops future automatic desktop delivery.

Consent belongs to the Windows user and data directory. Enable it again after moving the app or changing users. If the app identity is pending, send a test and check permission again. Task details may appear on the lock screen.

Expand the card to check permission, send a test or delete the card. Check Windows permissions if enabling is denied. If saving fails, retry and check the switch again. Deleting first turns off automatic delivery. The card disappears only after the host confirms it is off. Add the channel again from the channel menu. Existing delivery history is retained.

## Choose when to receive alerts

- **Run fishing totals**. Enable fishing statistics in progress and final reports to combine Six-Pond Fishing with other fishing tasks in the run, including sessions across the daily reset. A manual stop keeps earlier catches and excludes tasks still waiting or confirmed to have been cancelled before submission. Route tests and calibration are also excluded. If a fishing task ran without a verified final record, the report can still show the task result but omits fishing totals.
- **Run reports**. Choose completion with no recorded failures, a failed task or scheduled start, and manual stop separately. If an earlier task failed, check the failure option. Resident Assist itself sends no run report. Windows users can enable hourly StarDash reminders separately.
- **Interval notifications**. Under Fishing, use the task number to open the advanced options for the matching Coastal Patrol, Pond, Six-Pond Fishing or Galactic Bazaar Bridge task. Only time running that task counts. A shorter run produces no progress alert. Six-pond route tests neither start the timer nor send progress alerts. If a change between a route test and fishing fails to take effect, the task keeps its active mode. Progress covers the current session. Run totals include only sessions linked to that run. Turning off fishing statistics keeps the main report.
- **[Auto Tree Chopping](features/tree-chopping.md)**. Enable interval notifications in each task's advanced options (off by default, 30 minutes when enabled, range 1–9999). Changing the interval restarts the timer but keeps cumulative counts. Time includes waiting. Blind chopping counts action points, so it cannot tell you how much wood you earned. Fishing statistics do not affect these alerts.
- **Special catch alerts**. Coastal Patrol, Pond and Six Ponds send an immediate alert for a confirmed Radiant catch by default. Disabling this leaves screenshots, window effects and interval timing unchanged. See [Fishing](features/fishing.md).
- **No-catch alerts** are off by default. Enable automatic notifications, configure a channel and turn on "Alert after 5 minutes without a catch" under Advanced Options in each task for coastal patrol, pond fishing and bazaar bridge fishing. After 5 active minutes without a catch, each task alerts once at the next patrol or fishing spot check while still running. Pauses do not count. A catch restarts the timer. Changing spots does not. Automatic recovery defers the alert. Stop conditions take priority and the existing run report settings still apply.
- **Six-Pond Fishing** also supports "Alert after 5 minutes without a catch". Enable it separately under Advanced Options for this task. Route tests and calibration never send this alert.

## Shopping and price alerts

Open the aggregator from Notifications. Enter an item or choose a favorite and check the reminder time (tomorrow at 09:00 by default). Subscribe to a crop for a new high for that crop, or all crops for a new market-wide high within the current price window.

Keep the desktop client running. Web can show host history and send tests while hiding stored credentials. A browser or headless service alone does not run desktop subscription checks. For partial or unknown results, check the recipient first. The client avoids resending the same shopping reminder or the same price within that window. Recipient changes apply to future events.

## Find missing or duplicate alerts

1. **Tests work but runs seem silent**. Expand automatic notifications in **Delivery history**. Tests appear separately. Each list holds the latest 100 requests since the host started. The legacy **Latest client send** fallback covers only tests and subscription alerts since the client started. It cannot tell you whether the host sent a report.
2. **No matching entry**. Check the outcome, task number and timing, then the automatic recipient list. Locked channels cannot be tested. Try the original OS account and see the [FAQ](faq.md).
3. **A request appears but the phone is silent**. Expand it to check each channel. Acceptance only confirms that the channel took the request. For pending receipts or unconfirmed WeChat messages, check the receiving account and conversation before testing again. Hide URLs, headers, QR codes and accounts in feedback.
4. **Several messages arrived together**. Compare event types and channels. A catch can coincide with progress or completion. Check for channels pointing to the same recipient and for extra System Notification or Webhook actions in the [queue](features/README.md). They run when reached even with external notifications off.

## Allow bot queries or remote control

Open **Settings → Notifications & Connections → Remote Access**. Both permissions default to off. Keep the desktop app running. The standalone `obsycd` service does not process bot commands.

1. **Check status.** Enable **Bot command queries** and message the bound QQ Bot or WeChat ClawBot privately. Send `/menu` for the command list or `/status` for the current state. The bot ignores ordinary chat. It replies in the app language and accepts command aliases in other supported languages.
2. **Check fishing statistics.** `/fish` covers the current run of the active auto-flow. `/summary` uses the game day starting at 06:00 server time. Both use the notification detail setting. A query captures the account, running auto-flow and game day when sent. With multi-account statistics enabled, the bot uses the live account first, then a valid UID you selected on the desktop statistics page. If neither is available, the bot automatically uses the only valid local UID. If there are several, choose an account from the statistics dropdown. You can select the displayed account again to confirm it. If your UID is missing from the list, enable fishing statistics and run a fishing task with that account first. With multi-account statistics disabled, the bot reads the default record.
3. **Start and stop remotely.** Keep queries enabled and turn on **Allow Bot remote start/stop**. Use `/start` or `/stop` for the current flow. To select another flow, append its number or full name. The bot treats digits as a flow number. If the name matches multiple flows, the bot takes no action. Send `/menu` to check the numbers, then retry with a command such as `/start 2` or `/stop 2`. Remote start uses the same preflight and administrator checks as the desktop **Start** button. After the acknowledgement, wait for the start, failure or timeout message.

Only the first enabled QQ Bot handles commands. If its channel ID is missing or duplicated, or its credentials are incomplete or locked, QQ commands pause. Check the channel and bind it again, or disable it explicitly to select a different account. Other valid channels can still receive automatic notifications.

Turning off queries disconnects the QQ gateway and pauses WeChat polling. Revoking queries or replacing the active binding invalidates its pending requests and unsent replies, even if you restore the previous settings. Turning off remote control cancels pending control requests only. Changes to a secondary QQ account leave replies to the current account and WeChat unaffected.

## Report examples

Both end-of-run reports show the date, start and end times, and outcome. They list up to five failed jobs first, then up to ten successful jobs, with counts for the rest. Positions refer to the queue at submission, as in `#2 Claim Mailbox`. If the built-in name is uncertain, only the position appears.

- **Compact reports** with fishing statistics enabled show catches, catches per hour, times food was eaten, and nonzero counts for radiant, gold and purple fish.
- **Detailed reports** can also show troubleshooting hints, sessions, fishing time, casts, gold borders, new species, escapes, timeouts, verified rare or radiant fish names, and stop reasons. Missing metrics are omitted. Reports indicate which sessions are covered when some records are missing.

Fishing progress is cumulative within the current session. Run time and fishing time appear separately. The [detailed preview](../../images/report-preview-light.png) and [compact preview](../../images/report-preview-dark.png) show progress and a failed run in the default webhook format. Omitting `{content}` from a custom template leaves out the body.

| Only legacy GET configured | Other channels configured |
| --- | --- |
| ![Notifications disabled after removal](../../images/notification-light.png) | ![Custom Webhook and QQ Bot retained](../../images/notification-dark.png) |
