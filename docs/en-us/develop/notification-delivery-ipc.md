# External Notification Delivery IPC v2

The delivery API returns one result per channel. Use `status` to determine acceptance and `phase`, `currentSegment` and `safeErrorCode` to diagnose a problem. See [Notification Architecture](notification-architecture.md) for event triggers, recipient selection and task ownership.

## Desktop commands and web routes

| Desktop command | Arguments and result | Scope |
| --- | --- | --- |
| `send_external_notifications_v2` | Pass `configs`, `title` and `content`. Returns `ChannelDeliveryResult[]` in input order | Main desktop window only. Caps each batch at 64 channels, titles at 1 KiB and content at 64 KiB, shares the IPC rate limit (12 requests per 60 seconds), and bounds concurrent execution to 8 channels. The call itself does not create an automatic plan or history entry |
| `test_external_notification_v2` | Pass `config` and an optional `locale`. Returns one `ChannelDeliveryResult` | Main desktop window only, sharing the IPC rate limit (except purely local `clawbotOffline` fixtures). The host generates a fixed sample, defaulting to Simplified Chinese. The host test entry point records it in `tests` |
| `notification_delivery_history` | No arguments. Returns `NotificationHistorySnapshot` | Only the main desktop window can call this command. Results are scoped to the current data directory |
| `desktop_notification` | Required `test`, optional `enabled` and `locale`. Returns `[enabled, capability, receipt]` | Main desktop window only. Omit the switch when querying. A request with `test=true` cannot also change the switch. Only a test returns a receipt, otherwise it is `null` |

The command handlers and window checks are in `client/src-tauri/src/commands/core_bridge.rs`. All send and test commands require the main desktop window, and calls involving `clawbotLive` also require a build without `VITE_CLAWBOT_LAB=1`. A failed window, size or rate check rejects the command before any per-channel result is returned.

Authorized web clients can read sanitized history with `GET /api/notifications/history` and test a complete configuration using `POST /api/notifications/test`. The test endpoint never fills in saved secrets. It returns HTTP 403 for `clawbotLive` and `systemNotification`. See `obsyc-web/src/notifications.rs`.

The legacy batch command `send_external_notifications` returns only `id`, `type`, `success` and `error` and shares the main-window, channel-count, payload-size and rate limits. The legacy test command `test_external_notification` enforces the same main-window and rate limits, ignores caller-supplied titles and bodies in favor of the host-generated fixed sample, returns success or an error and rejects `clawbotLive`, `telegram`, `bark` and `systemNotification`. Use the fixed v2 sample for WeChat, Telegram and Bark tests. Automatic Telegram and Bark delivery require a host grant. Direct batch commands return `not_attempted` for both channels.

### QQ BotKey pairing

The addresses are POST requests under `/api/notifications/qq/botkey/`. Web clients need local loopback management access: non-loopback or forwarded requests return HTTP 403. To start, the desktop has a command of its own, `qq_botkey_start`, with the same arguments. For the other two its pages use the address as well. Enabling `botCommands` or `botControl` over Web also requires local loopback management access; non-loopback paired sessions may only keep existing values or turn them off.

| On the desktop | Address suffix | Arguments and result |
| --- | --- | --- |
| `qq_botkey_start` | `start` | Pass `credentials` with `appId` and `appSecret`. A `connecting` state includes a random `sessionId` and an eight-digit string `code`. Other states are `invalid`, `conflict` and `busy` |
| The same address | `poll` | Pass `sessionId`. Wait through `connecting`. Display the code on `waiting` with `remainingMs`. A `bound` response includes only the single-use `userOpenid` result. Failures are `auth`, `network`, `conflict` or `expired` |
| The same address | `cancel` | Pass `sessionId`. Returns `cancelled` idempotently and discards the connection and any unclaimed result |

Connection setup has a 40-second timeout. Codes are valid for five minutes after gateway readiness. Terminal results expire after 30 seconds. Unknown and consumed sessions return `expired`.

Cancellation waits for the temporary connection to close so the same AppID can retry immediately. The web page attempts cancellation on page exit. The host releases the connection when device access expires or polling stops for 90 seconds while waiting for a code.

### Local Webhook access

Only the main desktop window can call `private_webhook_access`. Supply `spec` (channel ID, URL, headers and body template). Omit `allow` to check permission or pass a boolean to grant or revoke access. Approval requires an exact match with one unique saved channel. Headless operators use the [local command](../manual/notifications.md). The host stores digests separately in `config/*.webhooks.local.json` under the data directory. Web configuration, imports and backup recovery cannot grant permission.

Fixed-sample v2 tests (including Web) and automatic delivery share this permission. Web tests still require the complete configuration. Legacy tests and direct batch sends remain public-only. All resolved addresses must pass validation, hostname lookups are bounded by a process-wide concurrency limit and timeout, and the client pins the resolved addresses for a direct connection without proxies or redirects. Approval adds loopback, private IPv4, CGNAT/Tailscale (`100.64.0.0/10`) and IPv6 ULA destinations. Link-local and listed cloud platform addresses remain blocked. Permission is rechecked at submission. Reapproval cannot revive a request bound to a revoked permit.

### WeChat binding state and permission

The main desktop window reads `wx_snapshot` and subscribes to `wx-session`. It uses `host` and `version` to discard stale events. The snapshot supplies `errorCode` and retains the safe `error` hint for compatibility. Failed `wx_*` commands return `code` and a safe `message`. A busy directory or changed binding requires a fresh read. Unknown state pauses delivery. The UI never displays raw exceptions.

The `stage` in `wx_poll` retains the platform spelling `scaned`. A `noteCode` of `retry` means keep waiting. A value of `wrong_chat` prompts the user to check the private chat and challenge. Only the legacy adapter interprets hints from older hosts that omit codes.

Automatic plans hold a host-only reference to the current grant. Disabling delivery, restoring a session or replacing a binding invalidates it. Switching delivery back on cannot revive it. The receipt `id` correlates results with the original request. Neither string construction nor deserialization can grant automatic access. The main window can still test the current binding with the fixed sample.

## Channel configuration and acceptance

`NotificationConfig` identifies the target with string fields `id` and `type`. The remaining fields depend on the type. The transport rejects requests that still contain sealed credentials before sending.

All network transports forbid HTTP redirects and automatic retries, including the QQ scan-to-bind portal (which also enforces HTTPS). Custom Webhook pins resolved addresses and connects directly without system proxies. Other fixed official endpoints (QQ Bot, QQ scan-to-bind, Telegram, Bark, ServerChan Max and WeChat ClawBot) follow OS and environment proxy settings so environments that reach services such as Telegram through a local proxy keep working.

Desktop capability is `unsupported`, `unregistered`, `pending`, `denied`, `unavailable` or `ready`. An enable request can return `[false, "denied", null]` without a preference write. Show the permission notice in this case. Disabling revokes the in-process grant before persistence. Keep a retry action if saving fails.

| `type` | Input | Acceptance rule |
| --- | --- | --- |
| `customWebhook` | `url` and optional `headers` and `body` template | HTTP 2xx for the POST confirms acceptance by the endpoint. Downstream processing is unknown |
| `qqBot` | `appId`, `appSecret` and `userOpenid`. Use `qqMarkdown` when `format` is `markdown` | Check HTTP status and JSON evidence for each segment. Send the next segment only after acceptance |
| `telegram` | String fields `botToken`, `chatId` (nonzero numeric ID, possibly negative) and optional `messageThreadId` (positive integer). Explicit `null` and numeric values are rejected | Only [sendMessage](https://core.telegram.org/bots/api#sendmessage). Each part requires HTTP 200, `ok: true`, a positive integer `result.message_id` unique within this delivery, matching `result.chat.id` and the requested topic ID if specified. A conflicting error code leaves acceptance unknown |
| `bark` | String fields `deviceKey` (8 to 128 ASCII letters, digits, underscores or hyphens, never `push`), optional `group` (up to 64 characters and 192 UTF-8 bytes without control characters) and `level` (`active`, `timeSensitive`, `passive` or `critical`). Explicit `null` and non-string values are rejected | POST JSON only to `https://api.day.app/push` with `device_key` in the request body. Each segment requires an HTTP 200 JSON object with `code: 200`, `message: "success"` (case-insensitive), a positive `timestamp` and no duplicate keys. HTTP 5xx and unverified replies stay unknown without retries or redirects |
| `serverChanMax` | Case-sensitive `sendKey` in the form `scx-<uid of 1 to 20 digits>-<24 letters or digits>` | POST each segment to `https://<uid>.max.ft07.com/v1/send` with Bearer authentication. Acceptance requires an HTTP 200 JSON object with identical nonempty decimal strings in `pushid` and `message_id`, no duplicate receipt fields and no conflicting error evidence |
| `clawbotLive` | Automatic delivery uses the binding and consent generation captured by the host. Tests use the current binding ID. Tokens remain in the local credential store | A candidate response still requires user confirmation. Timeouts, interrupted responses and parsing errors leave the result unknown |
| `systemNotification` | A host-issued desktop permit with ID `desktop`. JSON input cannot grant this permit | Acceptance means Windows accepted the display request. Keep an unconfirmed outcome unknown and check banner visibility separately |

QQ requires HTTP 2xx and a valid UTF-8 JSON object. `id` must be a nonempty string. `timestamp` must be a nonempty string or a signed 64-bit integer. `code`, `retcode`, `errcode` and `errno` are optional. Each supplied code must be the integer `0` or the string `"0"`. Duplicate receipt fields prevent confirmation. QQ token and gateway responses are capped at 16 KiB, and message receipts and QR binding portal responses are capped at 64 KiB; oversized message receipts stay unknown without retrying. QQ WebSocket gateway URLs must use `wss://` on port 443 with an official `sgroup.qq.com` or `bots.qq.com` host suffix (rejecting IP literals and userinfo).

An explicit QQ rejection requires no valid message ID and consistent error codes that identify a recognized rejection. Invalidated tokens are removed from the cache for the next send. WeChat distinguishes candidate responses, revocation and binding changes. A revocation can suspend only a binding that matches the request.

ServerChan Max uses the [send API](https://doc.max.ft07.com/api/send/). An invalid key or empty title returns `invalid_config`. Each title fits 100 characters including the segment number. Each `desp` body fits 32 KiB of UTF-8. If the full title cannot fit, the body retains it. Recheck the original grant before each submission. Continue only after the current segment is accepted. Revocation or explicit rejection after a confirmed segment yields `partial`. Losing the response to a later submission yields `unknown`. Keep the confirmed count in both cases. Each segment has at most 15 seconds within the batch deadline. Receipt reads are capped at 16 KiB.

HTTP 400, 401 and 403 indicate explicit rejection. HTTP 429 uses integer `Retry-After` seconds. Classify 401 and 429 from the status and headers. A read failure after 400 or 403 preserves the rejection. A 5xx response leaves acceptance `unknown` (`server_chan_max_unavailable`). Stop on a lost response, a timeout after submission or an oversized or unverifiable receipt. Success responses without usable evidence yield `server_chan_max_unconfirmed`. Do not retry automatically or follow redirects. Log only sanitized status, phase, wait time or safe error codes.

## Channel result

| Field | Type and meaning |
| --- | --- |
| `id`, `type` | Strings from the dispatch target. History uses a separate anonymized ID |
| `success`, `error` | Boolean and nullable string. Only `accepted` sets `success` to `true` and `error` to `null`. Other results include a displayable summary |
| `status` | `accepted`, `failed`, `partial`, `unknown` or `not_attempted` |
| `phase` | Starts at `validation`. Other values are `token`, `connect`, `send`, `response` and `finished`. `connect` means the client is ready to start the request |
| `acceptedSegments`, `totalSegments` | The accepted count starts at `0`. The total is `null` until the segment count is known |
| `currentSegment` | Object with a one-based `index`, initially `null`. The initial `state` is `not_started`. Other values are `in_flight`, `accepted`, `rejected` and `unknown` |
| `safeErrorCode` | Nullable string. Classify errors by code rather than parsing localized text |

`DeliveryProgress::snapshot` evaluates the following cases in order.

1. If a segment is still in flight, mark both the segment and the channel `unknown`.
2. If all segments were accepted, return `accepted`.
3. If some segments were accepted and the remaining segments were not all accepted, return `partial` when nothing is in flight.
4. If none were accepted and a specific failure other than the deadline was recorded, return `failed`. This includes validation errors and explicit rejections.
5. Otherwise return `not_attempted`. For example, the token deadline can expire before a message request starts.

If QQ accepted the first segment but the second response was lost, the result includes the following fields. An explicit rejection of the second segment would produce `partial` instead.

```json
{
  "status": "unknown",
  "success": false,
  "acceptedSegments": 1,
  "totalSegments": 2,
  "currentSegment": { "index": 2, "state": "unknown" }
}
```

### Safe error codes

| Category | `safeErrorCode` |
| --- | --- |
| Configuration and initialization | `invalid_config`, `invalid_url`, `private_webhook_denied`, `client_init`, `token_failed` |
| Network and lifecycle | `deadline`, `request_failed`, `response_read_failed`, `interrupted` |
| Webhook and QQ | `webhook_http_error`, `qq_rejected`, `qq_response_unconfirmed` |
| Telegram | `telegram_rejected` for rejection or a blocked redirect, `telegram_rate_limited` for throttling and `telegram_unconfirmed` for missing acceptance evidence |
| Bark | `bark_rejected` for explicit rejection or a blocked redirect, `bark_rate_limited` for HTTP 429 throttling, `bark_unavailable` for HTTP 5xx (no retry, still unknown) and `bark_unconfirmed` when the response lacks a usable receipt |
| ServerChan Max | `server_chan_max_rejected` for explicit rejection, `server_chan_max_rate_limited` for HTTP 429 throttling, `server_chan_max_unavailable` for HTTP 5xx (no retry, still unknown), and `server_chan_max_unconfirmed` when the response lacks a usable receipt |
| WeChat confirmation | `weixin_candidate` indicates possible acceptance. `weixin_unconfirmed` indicates an inconclusive response. Both return `unknown` |
| WeChat authorization or rejection | `weixin_changed` indicates a binding or consent change, `weixin_revoked` indicates revoked authorization and `weixin_rejected` indicates explicit rejection |

### Deadlines

The batch has 60 seconds. The QQ channel has at most 45 seconds from its start, capped by the batch deadline. Token acquisition and each message request have up to 15 seconds each. The message request budget includes reading the response body. At the batch deadline the sender cancels and awaits the remaining tasks before collecting receipts.

> [!WARNING]
> Local cancellation cannot recall a dispatched request. Both `unknown` and `partial` can mean that some content reached the recipient. Avoid replaying the entire batch. `accepted` confirms only that the endpoint accepted the request. It cannot prove that a device displayed the message or the user read it.

## Desktop subscription commands

The main window calls `subscription_notification_available` to check for eligible recipients without reserving a plan. Submission has three steps.

1. `begin_subscription_notification({ kind })` accepts `shopping`, `vegetablePrice` and `starOrder`. Each kind can have one pending plan. Success returns `token`, `requestId` and `recipients`. No eligible targets or an occupied slot yields `null`.
2. `submit_subscription_notification({ token, title, body })` can claim a plan once within 240 seconds. An invalid, expired or spent token returns an empty array. After the claim, the slot stays reserved for up to 120 seconds for delivery and local persistence. Match results by target ID and type, not by the original recipient index.
3. Call `cancel_subscription_notification({ token })` during cleanup to release the slot. Cancellation before submission prevents delivery. Cleanup cannot recall a dispatched request.

## Delivery history and diagnostics

`NotificationHistorySnapshot` contains `automatic` and `tests`. Each data directory retains up to 100 automatic and 100 test requests independently in the host process. History stores up to 64 channels per request and puts the remaining count in `omittedChannels`. This limit only affects history. Restarting the host clears it.

- `requestId` links the start and completion of the request. `runId` can be `null`. See [Notification Architecture](notification-architecture.md) for `source` values. `startedAt` and `finishedAt` use Unix milliseconds. While a request is pending, `finishedAt` is `null`.
- Each entry in `channels` includes a process-local hash as `id`, a `type` and any available delivery evidence. Unrecognized types become `other`. History excludes titles, bodies, raw responses, `success` and `error`. Pending entries can omit `status`.
- At normal completion, a candidate without a result receives `not_attempted`. If tracking is interrupted, missing evidence becomes `unknown` with `interrupted`. A late result cannot recreate an evicted entry.

| Observation | Checks |
| --- | --- |
| A run record exists without an automatic notification | Check the event conditions, target eligibility, shutdown path, host, data directory and eviction |
| A target has no status | Inspect `finishedAt`. For completed requests, check revalidation and deadlines |
| Fewer results than expected | `useNotificationHistory.ts` refreshes every 15 seconds while the page is visible. Only a missing command or HTTP 404 falls back to `LatestDelivery`, which excludes host reports. Check authorization on HTTP 401 or 403 |
| Accepted but not visible | Check the channel, segment counts and recipient. A WeChat candidate still needs confirmation |

See `obsyc-notification/src/lib.rs`, `executor.rs`, `submission.rs`, `serverchan_max.rs`, `telegram.rs`, `bark.rs` and `obsyc-app/src/delivery_history.rs` for implementation details and `client/src/notifications/delivery.ts` for client types.

## Delivery evidence and diagnostics

The host correlates notification_delivery records with history by requestId. The channel index is local to one request. Only the request UUID, index, channel enum and six evidence fields enter these records. Transport debug records also include timing. Legacy IPC retains success and error. New clients derive acceptance from status and omit free-form error text.

Weixin counts Unicode scalar values in the title, newline and body. Over 1,800 returns failed during validation with weixin_too_long before submission. A weixin_candidate stays unknown until checked on the phone. After the first segment is accepted, rejection of the second gives partial and a lost response gives unknown. Both keep the accepted count. Avoid replaying the whole message.
