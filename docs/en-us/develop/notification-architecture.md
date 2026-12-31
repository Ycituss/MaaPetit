# Notification Architecture

The Rust host selects recipients for each automatic event, checks their authorization again before dispatch and records a result for each channel. A run can produce several notifications. Delivery failures do not change the outcome of the run.

To change when a reminder fires, start with the event source. To add a channel, first identify who can authorize the destination and what counts as acceptance. See [External Notification Delivery IPC v2](notification-delivery-ipc.md) for commands, fields and error codes.

## Entry points

```text
Run results, fishing events, tree progress, desktop subscriptions, StarDash
  └─ Capture plan → Recheck recipients and event → Send → Channel results and history
Single-channel test
  └─ Selected target and fixed sample → Send → Channel results and history

Queue action → System notification or webhook GET
Bot command → Reply to the originating private chat
```

"Settings > Notifications & Connections > Notifications" manages automatic delivery and channel tests. The master switch `settings.externalNotification.delivery.enable` defaults to off. Each eligible automatic channel receives the same business information for an event. QQ can use Markdown, WeChat, Telegram, Bark and ServerChan Max use plain text, and a custom webhook builds a POST request from its configured template.

| Entry point | Trigger | History `source` |
| --- | --- | --- |
| Run report | `sendWhenComplete` and `sendWhenError` default to on. `sendWhenStopped` defaults to off. A rejected scheduled or startup run uses the error preference | `completed`, `failed`, `startFailed`, `stopped` |
| Fishing progress | `fishing_coastal`, `fishing_inland_lake`, `fishing_bazaar_bridge` and `six_fishing` opt in separately. The default interval is 30 minutes, with a range of 1 to 9999 minutes | `fishingProgress` |
| Auto tree chopping progress | `TreeChopping_IntervalNotify` is off by default for each `tree_chopping` task. `TreeChopping_IntervalMinutes` defaults to 30 minutes and accepts 1 to 9999 | `treeChoppingProgress` |
| Radiant catch | `sendOnRadiantCatch` defaults to on. The host accepts `fishing.radiant_catch` events in `coastal` and `inland_lake` modes | `radiantCatch` |
| No catch | `SharedFishing_NoCatchNotify` defaults to off separately for Coastal Patrol, Pond, Six-Pond Fishing and Galactic Bazaar Bridge. Route tests and calibration never send alerts. Check after five minutes without a catch. Pauses do not count and recovery defers the check | `fishingNoCatch` |
| Shopping and vegetable prices | The running desktop client checks subscriptions and submits a reminder to the host | `shopping`, `vegetablePrice` |
| StarDash | The Windows desktop checks the hour when resident assist and `AssistStarOrder` are enabled. External delivery also requires the master switch and an eligible recipient | `starOrder` |
| Fertilizer ready | Resident Assist reports `fertilizer.started` after a mouse click and panel closure. The host checks `AssistFertilizerReminder` and automatic delivery permissions at the deadline | `fertilizerReady` |
| Channel test | The user selects one usable target. The test sends a fixed sample even when automatic delivery is off | `test` |

`obsyc-app/src/fertilizer.rs` runs in `unattended`. Only the resident instance can report a start. A newer click replaces the batch in `config/fertilizer-timer.json` with an atomic write. Desktop and Web clients query the timer again on `fertilizer-timer-changed` and display progress using the host clock and completion status. The host persists the handled flag before delivery. Changing either switch triggers an immediate save. The host atomically stores the time both switches became enabled alongside their values, so even after a restart it skips batches that expired while either was off. Cancellation or replacement invalidates pending delivery for the previous batch.

> [!NOTE]
> The resident assist instance identified by `EXPLORATION_INSTANCE_ID` keeps local run history but skips ordinary run reports, task progress and catch alerts. A separate desktop timer drives StarDash reminders. Muting the chime affects only local sound.

Optional automatic checks open the order list only between casts on inland and coastal fishing patrols. They reuse the controller capture and read Simplified or Traditional Chinese game text. Manual play keeps the hourly reminder. The filter compares base pay without express fees and requires an Accept button. Missing stock and hidden dishes do not exclude an order. The assistant never accepts orders. Results must return within 53 seconds of the hour. Delivery still uses the existing single-use 60-second grant. Up to four quiet periods use local device time. The bell lasts 60 seconds from display and returns as a static badge when the game regains focus.

Two other entry points have their own delivery rules.

- The `System Notification` and `Webhook` queue actions run at their position in the queue. `obsyc-obsyc/src/mxu_actions.rs` calls `notify_rust` or dispatches a GET request through `obsyc-notification` using the shared webhook destination SSRF validation: public `http://` and `https://` destinations only, DNS-pinned direct connections without system proxies, redirects and retries disabled, loopback/private/cloud-metadata addresses rejected, and a `2xx` response required for success. Both retain the outcome semantics of queue actions.
- Bot commands under "Settings > Notifications & Connections > Remote Access" run through `obsyc-app/src/bot/`. Queries use `botCommands` with a fallback to the legacy `qqCommands` key. Remote start and stop also require `botControl`. Both permissions default to off. Replies go only to the originating private chat. Automatic delivery grants no control permissions.

## QQ BotKey pairing

`obsyc-app/src/qq_botkey/` requests a fresh token for the supplied credentials and shares an exclusive per-AppID connection lease with the command gateway. The temporary gateway starts the timer at READY, accepts only a `C2C_MESSAGE_CREATE` event whose content exactly matches the code, extracts `author.user_openid` and disconnects. Pairing works with command queries off.

`settings/notification/qqBotKey/` checks the original channel object, unique ID, position and credential locks before committing. Cancelling, collapsing or switching methods discards late pairing responses. The configuration queue stages all three fields together in the outgoing `qqBot` snapshot. The card and manual tests switch recipients after the host confirms the save. Existing secret storage, delivery revisions and command permissions apply.

## Task progress and end-of-run reports

### Trace a fishing progress report

Rust crate paths below are relative to `client/src-tauri/crates/`. Frontend paths are relative to `client/src/`.

1. **Identify the task.** In `obsyc-app/src/runner.rs`, `Runner::progress_due` reads the instance state and task options. `ProgressTimer` uses a monotonic clock. Changing the task key, native job ID, mode or period resets the timer. A check spanning multiple periods yields at most one update. If the previous update is still in flight, skip this one.
2. **Capture recipients.** In `automatic_targets.rs`, `Plan::capture` records revisions of the master switch and any applicable event preference, plus each eligible target's identity and revision. No recipients means no plan. Progress uses the task's interval option independently of the completion preference.
3. **Read session data.** In `obsyc-app/src/delivery.rs`, `Summary::send_using` reads statistics asynchronously inside `delivery_history::track`. `obsyc_account::fishing_report_stats` checks the run ID, native jobs and mode. Bazaar bridge progress requires a native job ID. If `includeFishingStats` is off or the evidence is insufficient, keep the report and omit unverifiable counts.
4. **Revalidate.** After statistics return and before each submission, `ProgressInterval` checks the instance, selected task, mode, period and revision. In `obsyc-obsyc/src/commands/run.rs`, `TaskGroup::progress_guard` verifies the run, stop signal, single running selection and current queue mapping. It checks ownership on both sides of a single native query for status and entry. Skip conflicting or incomplete mappings. Only coastal and pond fishing may send a report without counts when both the native queue and mapping are empty and exactly one selection is running. Bazaar bridge fishing and six-pond fishing always require a native job ID. Before counting time and again before delivery, the host looks up that ID in the current segment’s `SegmentTasks`. Six-pond notifications require an effective `route_only` value of false. A rejected override leaves the previous value in force. Route tests and unknown states suppress even the statistics-unavailable fallback.
5. **Render and deliver.** In `report.rs`, `RunReport::render_delivery` uses the current language, detail level and statistics preference to generate the title, body and optional QQ Markdown. `delivery::dispatch` sends through `obsyc-notification` concurrently. `track` associates results with the original request.

A mixed batch shares the same business facts and records a separate outcome for each recipient. For example, capture all five targets, then change the QQ credentials and turn off desktop notifications while loading statistics. Neither original target may submit. An unchanged custom webhook, WeChat binding and ServerChan Max channel remain eligible. Look up the original request ID and check the phase and accepted segment count per recipient. Channel tests have separate records.

Changing the fishing interval, toggling reminders off and on, or removing and restoring the task restarts the timer. The fishing ledger remains intact. Queue checkboxes and the no-catch preference do not reset the interval.

### How auto tree chopping uses the progress timer

The task editor and notification settings use `notifications/taskInterval.ts` to read the same interval options. The host checks actual execution in `Runner::progress_due`. Clearing the queue checkbox during a run leaves the timer running. For `tree_chopping`, exactly one task must be running and the native ID must match a tree chopping job submitted in this run.

- **Timing.** `ProgressInterval` tracks each tree chopping and fishing task's interval revision. Changing the period or switching reminders off and on restarts the timer and preserves the cumulative count. Before delivery, recheck the revision, current interval and `TaskGroup::tree_progress_guard`. Discard pending progress if the run ended, the mapping changed or the task stopped.
- **Counting.** The agent sends cumulative snapshots tagged with the native job ID through `report_tree_count`. In `obsyc-obsyc/src/tree_count.rs`, each launch retains only its latest snapshot and checks the ID on read. Never add repeated snapshots together.
- **Display.** `Summary::tree_progress` reports elapsed time, including waits. White-line and low-angle reverse routes use `points` for completed locations. Blind chopping uses `actions` for locations attempted. Map selection uses `confirmed` for verified trees. Omit the count when no snapshot matches. These values do not measure timber yield.

### Resolving task names at the end of a run

At the end of the run, `history::Run::finish` fixes the outcome. `Summary::final_run` uses `SubmittedJobs` in `obsyc-obsyc/src/submitted.rs` to recover submitted positions and built-in labels. Both layouts list up to five failures first and ten successes, with counts for the remainder. Use only the position when the label is uncertain. Do not infer it from the current queue.

The runner uses native task entries to identify fishing jobs. Six-Pond Fishing and route tests share an entry, so the host tracks the submitted `route_only` flag by native task ID and updates it when the framework accepts an override. Route tests and calibration require no fishing records.

On manual stop, tasks still marked `Pending` require no journal. If a reservation check or the final check under the instance lock confirms cancellation before the first native post, the runner skips the remaining segments and keeps earlier catches. A failed or uncertain submission suppresses the totals even if cleanup sees a stop signal. Totals use the run and native task IDs to match fishing jobs that ran and deduplicate sessions across game days. Incomplete submission evidence or missing final records for a fishing job that ran suppress the totals.

`Runner::report` saves the run record before dispatch. `Skipped` produces no report. A task that requests application exit or a host that has closed run admission can leave a run record without a delivery entry.

## Settings changes during a run

| Recipient | At capture | Before dispatch |
| --- | --- | --- |
| QQ, Telegram, Bark, ServerChan Max and custom webhooks | Unique channel ID, type and revision from `settings.externalNotification.configs`. Legacy entries without IDs use their original indices. Duplicate IDs are excluded | `obsyc-config/src/notification_revisions.rs` tracks switch and target revisions. Recheck after opening credentials. Drop locked or disabled targets |
| WeChat ClawBot | The active binding and consent generation from `weixin::automatic_recipient` | `weixin::prepare` verifies the binding and consent. A manual test still requires a valid binding. Automatic delivery defaults to off for new and replacement bindings |
| Windows desktop | `desktop::automatic` captures the grant generation only for an enabled and ready desktop. Preferences belong to the Windows user and data directory | `desktop::current` checks the original grant. Check again before showing the notification and honor the deadline. Enabling it again cannot revive an old request. Web clients and the daemon cannot mint a permit |

Suppose a progress event captures only QQ and WeChat. While the host reads statistics, the user switches QQ off and on, rebinds WeChat from A to B and adds a webhook. Both original authorizations changed and the webhook was absent at capture. None of these targets qualifies for the old event. The next event captures a fresh plan. Renaming a channel or re-encrypting unchanged values should preserve the revision.

Each automatic target carries a read-only `NotificationGuard`. QQ checks before obtaining a token and again before submitting each segment. WeChat checks the original consent after preparing the request. Cancelling a subscription or toggling a no-catch alert off and on invalidates the corresponding pending messages. Manual tests retain their own eligibility rules.

The host checks task state outside the configuration lock, then marks submission against that same revision. A concurrent save causes another check with a fresh snapshot within the deadline. No lock spans a network request. Configure automatic webhooks with the final URL. The executor disables redirects and implicit retries for those requests.

> [!IMPORTANT]
> Revalidation can stop a pending request only before it is sent. If a response is lost after dispatch, check the original request and the receiving device before retrying.

## How each source avoids duplicates

- **Radiant catches.** `src/obsyc/agent/client_events.py` emits events. `Catches` in `obsyc-app/src/delivery.rs` retains the last 128 pairs of instance ID and event ID. Different casts can yield the same fish name. Never use that name as a deduplication key. Catch reminders, interval timing and local effects operate independently. `components/RadiantCatchAurora.tsx` reads `delivery.radiantWhale` for the local style. Automatic delivery checks `delivery.sendOnRadiantCatch`. Playing the effect provides no evidence of delivery.
- **No catch.** `Episodes` in `obsyc-app/src/no_catch.rs` deduplicates by native task and episode. A confirmed catch starts a new period. Check the instance, task preference and current state again before sending. A stop takes priority.
- **Shopping and prices.** `flows/subscriptionChecks.ts` requests a single-use plan before querying, for `flows/shoppingReminders.ts` and `flows/priceAlerts.ts`. What goes into a message is noted on this device before it is sent, and what became of it afterwards. StarDash uses the same `services/subscriptionNotification.ts` service to open and submit plans. `notifications/receipts.ts` matches results by channel ID and type. Any accepted channel makes the batch `accepted`. Otherwise, any `partial` or `unknown` result yields `unconfirmed` to avoid automatic replay. The remaining case is `notAccepted`. Each subscription handler decides how to proceed.
- **Telegram.** `obsyc-notification/src/telegram.rs` sends plain text to the official API only. Each part fits 4096 UTF-16 units, requires a fresh permit and shares the request and batch deadlines. Each reply is capped at 64 KiB. Success requires confirmation of every part. Changing the token, chat or topic invalidates outstanding plans. Redirects and automatic retries are disabled.
- **Bark.** `obsyc-notification/src/bark.rs` posts plain text as JSON to the fixed official endpoint `https://api.day.app/push` with `device_key` in the request body. Long messages split by JSON-escaped UTF-8 byte budget to stay well below APNs' 4096-byte payload limit. Each segment requires a fresh permit, shares the request and batch deadlines and caps receipt reads at 16 KiB. Changing the device key, group or level invalidates outstanding plans. Redirects and automatic retries are disabled.
- **ServerChan Max.** `obsyc-notification/src/serverchan_max.rs` splits text by its UTF-8 size and checks the grant before every submission. Each segment needs HTTP 200 and matching decimal strings in `pushid` and `message_id` before the next can start. Keep the accepted count on revocation or rejection. A lost response leaves the result unknown. See the [delivery IPC](notification-delivery-ipc.md).
- **StarDash.** `client/src-tauri/src/commands/overlay/star_order/mod.rs` remembers the last processed hour and emits `star-order-hour` only in the first minute of a new hour. `hooks/app/useStarOrderReminder.ts` checks the time and settings before and after requesting a plan. Missed windows are not replayed. The timer uses the subscription delivery API without inspecting game frames.

## Integrating a new event or channel

### Add an event

1. Define where the event is confirmed, how to identify one execution and how to handle stops, restarts and late events. Use existing host state when it suffices. For Agent data, verify provenance and ownership. Avoid deriving counts from logs.
2. Give each preference one editing location. Task intervals belong in task options. For global settings, check both `SWITCHES` and `preference` in `notification_revisions.rs`. The latter defaults to true for unrecognized keys. Handle new opt-in settings explicitly.
3. Reuse `Plan`, `track` and `dispatch`. Keep deduplication, asynchronous waits and cancellation checks with the event source. Update `Source` in `delivery_history.rs`, `HistorySource` in `notifications/delivery.ts`, translations and sample reports.

### Add a channel

1. Identify the destination and what revokes access. For saved targets, check `notifications/channel.ts`, `NotificationConfig` and `valid_automatic_destination`. Live sessions also require consent checks during request preparation. Keep unknown types out of the webhook branch.
2. Cover credentials in `obsyc-config/src/config_secrets.rs`, `redact.rs` and `web.rs`. Preserve locked ciphertext. Verify that sharing, backups, web reads, logs and history do not expose secrets. The interface displays configuration state independently of transport details.
3. Register the target in `obsyc-notification/src/executor.rs` and share the batch deadline. Use `submission.rs` for per-segment authorization. Keep encoding, segmentation and acceptance checks in the protocol adapter, as in `webhook.rs`, `obsyc-notification/src/qq.rs` and `weixin/delivery.rs`. Update `ChannelKind`, `HistoryChannel`, error codes and permissions for single-channel tests. A new acceptance path affects shopping and price settlement.
4. Check automatic recipients, tests and history in `features/settings/NotificationSection.tsx`. Previews use `notifications/reportExamples.json` and `notifications/reportPreview.ts`. Keep reusable formatting and configuration checks independent of views and global state to avoid circular imports between `notifications` and `utils`.

## Merge risks and regression checks

| Intersecting changes | Failure mode | Check |
| --- | --- | --- |
| Task execution and statistics reads | A delayed read finishes during the next task | Advance a controlled clock to the deadline, hold the read, stop, release the read and verify that stale progress was suppressed |
| Tree timer and cumulative count | Duplicate or stale counts | Replay a snapshot, change the interval, check the count, then delay the old snapshot until another task with the same name runs |
| Settings migration and consent | New recipients inherit old events | Toggle off and on, rebind and revert, rename, re-encrypt and lock one channel |
| Report and preview | A label disappears or escaping changes the content | Compare tasks, time, counts and missing fields across plain text, QQ Markdown and decoded default webhook JSON |
| Subscriptions and history | Uncertain results cause duplicates or late results overwrite new requests | Finish two requests out of order. Cover mixed acceptance, unknown results only and explicit failures only |
| Resident assist and StarDash | Suppressing run reports also disables the hourly reminder | Check assist shutdown, the hour boundary, waking more than a minute late and muting the chime separately |

Run the applicable checks from the repository root. Use local mock endpoints. Wait for a receipt or task state instead of guessing how long an asynchronous operation takes.

```bash
cargo test --manifest-path client/src-tauri/Cargo.toml --locked -p obsyc-app -p obsyc-notification --lib
pnpm --dir client test
uv run --frozen pytest tests/test_docs_and_mcp.py -v
```

For missing messages, first inspect [delivery history and receipts](notification-delivery-ipc.md), then check the trigger for the relevant source. See [Testing, CI & Release](testing-and-ci.md) for build and submission checks.

### Recipient identity and legacy settings

Channels without IDs use their original array slot as __legacy_channel_idx_N__. Explicit IDs starting with that namespace or __explicit__: gain one __explicit__: prefix at runtime. Credential access uses the original stored ID. Saves restore that ID and use the original slot only to recover locked fields. Explicit duplicates are excluded across types. Subscriptions match receipts by type and projected ID and leave ambiguous legacy replies unconfirmed.

### Manual receipt ownership

Cards look up the current test by channel type and destination ID. Changes to delivery fields, removal, or locking revoke the display slot. Reverting an edit cannot restore it. Only a new test generation can recreate it. Renaming or changing automatic delivery preserves it. The host retains history by original request, and automatic reports never fill a test slot. The index stores no credentials, fragments, or digests.
