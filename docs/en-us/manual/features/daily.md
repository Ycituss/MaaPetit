# Daily Claims & Auto-Navigation

Daily check-ins and reward modules in *Petit Planet* reset at **`06:00`** server time. Obsyc splits daily claims into standalone tasks so you can enable only the features you have unlocked in-game.

## Daily Claim Tasks

All tasks below live under the **Daily Claims** group (`Add Task -> Daily Claims`):

| Task | Default | What It Does | Options & Notes |
| --- | --- | --- | --- |
| **Claim Mailbox** | Enabled | Opens Mailbox from the phone dock, checks both Daily Mail and System Mail, and clicks Claim All | **Delete Read Mail After Claiming**: `Keep read mail (Recommended)` (default) or `Delete read mail after claiming` |
| **Event Center Check-In & Rewards** | Enabled | Opens the Event Center via phone, completes the *7-Day Tea* check-in, and claims available rewards across red-dot event pages | Built-in filters avoid purchase buttons and store/top-up redirect links |
| **Claim Loomix Footprints** | Enabled | Enters Loomix Footprints via `L` (or the phone dock), claims completed *Permanent* milestones, and claims *Daily* planet-lap rewards if unlocked | Claims visible completed entries and exits cleanly |
| **Claim Omnidex Rewards** | Enabled | Opens the Omnidex via phone, scans categories, sub-tabs, bottom milestones, and collection points marked with orange gift badges, and claims them in turn | Claims completed items only |
| **Galactic Bazaar · Daily Social** | Disabled | If starting on your home planet, runs 3D Auto-Navigation to Elsasani to travel to the Galactic Bazaar, then opens the Bazaar Guide and claims all *Daily Social* Bazaar Jelly rewards | Requires foreground focus when departing from your home planet |
| **Redeem Gift Codes** | Disabled | Opens `Phone -> Settings -> Account -> Redeem`, pastes codes in batch, and confirms popups | **Use Built-in Launch Gift Codes**: `Enabled` (tries 11 built-in launch codes, logging and skipping claimed/expired ones) or `Custom codes only`; **Custom Gift Codes**: space- or comma-separated codes |
| **Auto Open Meteors** | Disabled | Opens `Backpack -> Consumables`, detects stored Flying and Drifting Meteors, verifies each title via OCR before clicking Open, claims postcard rewards, scrolls to the end, and closes the backpack | **Meteor Types**: `All (Flying + Drifting)` (default), `Flying Meteors only`, or `Drifting Meteors only`; **Max Open Count**: `Open all (unlimited)` (default) or `10 / 20 / 50 / 100`; stops safely when the backpack is full |

> [!TIP]
> Pure UI tasks (**Claim Mailbox**, **Event Center Check-In & Rewards**, **Claim Loomix Footprints**, **Claim Omnidex Rewards**, **Redeem Gift Codes**, and **Auto Open Meteors**) work in **Background Mode** (`Settings → Runtime & Hotkeys → Task Execution Policy -> When Game Loses Focus`). Keep the game window unminimized and verify your **Phone Key** (default `ESC`) and **Backpack Key** (default `E`) if you rebound them in-game.

## 3D Auto-Navigation

Add **Auto-Navigate (Galactic Bazaar / Neighbors)** from **Add Task -> Daily Claims** whenever you want hands-free travel across your home planet.

When started on an outdoor home-planet screen, the agent opens the map (**Map Key**, default `M`), sets a tracking beacon on the target, and steers toward the 3D beacon while sprinting, vaulting over low obstacles, and climbing pier stairs.

### Navigation Options

| Option | Values | Behavior |
| --- | --- | --- |
| **Navigation Target** | `Go to Galactic Bazaar (via Elsasani)` (default) | Tracks Elsasani, runs to the seaside pier, and talks to travel directly to the Galactic Bazaar |
| **Navigation Target** | `Navigate to Elsasani only` | Runs to Elsasani and stops beside her without initiating travel |
| **Navigation Target** | `Navigate to custom Neighbor (enter name below)` | Tracks and runs to the Neighbor specified in **Custom Neighbor Name** |
| **Custom Neighbor Name** | Text input (default `艾莎莎尼`) | Enter the Neighbor's exact in-game name matching your client UI language (for example `云果`, `莫白`, `格连`, or `热贝尔` on the Simplified Chinese client) |

> [!NOTE]
> 3D Auto-Navigation requires continuous camera and movement input (**Foreground only**). If **When Game Loses Focus** is set to `Background Mode`, switch it to `Auto-Pause` or `Refocus Game` before starting navigation.

## Neighbor visit

Open **Add task → Daily Claims → Neighbor visit** and expand the settings. This task runs one daily chat per neighbor. For repeated chats or a custom round count, use **Auto-Chat with Neighbor**.

**Manual navigation is recommended.** Select it for the neighbor list or one neighbor. Walk to the tracked neighbor. Interaction starts when their prompt appears. The first lookup matches handbook portraits and verifies the selected name. Verified map portraits are cached. Individual name scanning is used only when no portrait is available.

### Choose whom to visit

- **Neighbor list** runs from top to bottom. Check or enter bond levels and enable chat, gifts and abilities independently for each neighbor. Highlighted controls are on. Empty rows are skipped even when auto-accept is on. Nearby only leaves the map closed. If the target cannot be confirmed, approach that neighbor and press F6 to retry the paused interaction.
- **One neighbor** lets you choose one of ten neighbors. Use automatic navigation or stand next to them and choose **Nearby only**. Only this mode offers **Invite to join you**. It can run alone. Each run checks the current outing and leaves an existing outing active.
- **Auto-accept neighbor requests** applies across visits. The agent advances greetings normally and checks for “What can I do for you?” only above the friendship menu entry. If a request is available, the agent chooses the first reply in each request prompt. Otherwise it opens the friendship menu directly for any pending ability, chat or gift. Consecutive activities reuse the menu as long as the conversation stays open. If the greeting ends before the menu appears, the agent tries once more and leaves the record unchanged if it still cannot verify the menu. It never performs or turns in requests. The report shows “Not yet available” when the request option is absent and “Accepted” after the conversation ends without verifying the quest list. Check the in-game quest list.

Enabled activities run in this order: **request → ability → chat → gift → invitation**. Each has its own result. **A gift may still be given after a failed chat if the agent can return safely.** Disable gifts and abilities for a chat-only test.

### Chat and names

The agent attempts one chat round. It follows known chat entries, small talk and supported preference questions. Unknown choices during chat, text input or names that cannot be verified pause visits for manual handling.

| Setting | What to enter | Behavior |
| --- | --- | --- |
| They call me | The name you expect this neighbor to use for you | Keeps it only on an exact match. A mismatch stops visits |
| I call them | Their regular name or nickname | Can switch to your selection |

Names are saved per neighbor. Leaving a field blank only stops visits if the corresponding question appears.

### Gifts

Open the gift menu and select an item or strategy. Its name replaces the gift label. Browsing or cancelling does not enable gifts. Use the close button beside the selection to turn gifting off.

| Choice | Search behavior |
| --- | --- |
| Any low-cost liked furniture | Filters the five budget furnishings to those the neighbor likes and tries lower known sale prices first |
| Any loved item | Tries loved items in ascending sale price order, with unknown prices last |
| Named menu item | Searches only for that item. The number beside it is its sale price |
| Custom | Confirm the exact item name. Items outside the preference list may not increase bond |

For each low-cost liked furniture item, the agent checks the initial screen, then scrolls down up to 30 times in All or 5 times in any other category. It stops early on a match, at the end of the list, or on timeout. If all choices fail, the most recent inventory screenshots for each item are saved under `debug/neighbor_gifts/`.

Only **暖黄新草盆栽** uses Furniture → All. Every other furniture search stays in its assigned subcategory, even if the item is missing.

Custom searches use the handbook category and applicable furniture filter. The agent tries the icon first and checks individual cells if no icon is available or matched. An unknown category skips the search. **A missing specified gift is never replaced with another item.**

Within a run the agent checks previously verified positions first. If inventory changes, normal search resumes. Recipient and item names are still checked before submission.

### Neighbor abilities

Unavailable abilities are dimmed. Neighbor abilities for Isaki and Manna are not yet available. Review the costs before enabling an ability.

| Neighbor | Ability | Action |
| --- | --- | --- |
| Dorjelang | Mystery hat | Purchases one mystery hat |
| Medowlyn | Doll exchange | Spends two spare cards. Tries the first two slots at the top left, then the first again if the second did not register. Checks both submission slots and the confirmation button |
| Rebella | Stone guessing | Predicts and opens stones, advancing dialogue and selecting the first response until no unknown stones or daily attempts remain |
| Harpeno | Traffic quiz | On 16:9 and 16:10 displays, matches known answers, reads the result, clicks “我学会了” and advances dialogue without choices. Defers unmatched questions. Skips the quiz on ultrawide displays. |

### Floating controls on Windows

A temporary always-on-top panel shows the current neighbor and activity. Drag the title to reposition it. The panel closes when visits stop or finish.

The agent checks the daily report on arrival and between activities. For example, if the map shows that you already gave a gift today, the agent skips gifting after chat. After a successful chat, gifting may continue in the same conversation. If chat fails, the agent must exit safely and verify the neighbor again before attempting a scheduled gift. Turn off gifting to test chat alone.

Under **Dialogue choices**, the default selects known replies automatically and waits for you to choose unfamiliar replies in the game. Once the choices disappear, the same interaction resumes without returning to the overworld. If you select the last-option policy, the agent chooses the bottom reply only for fully readable, unfamiliar ordinary choices. Unverified names, incomplete options and minigames still require your input. **Pause for all replies** keeps friendship, chat and gift menus automatic. Choose each story or chat reply in the game. The task resumes when the choices disappear or a task menu returns. Time spent choosing a reply does not count toward the dialogue timeout.

During a visit, lines without choices advance automatically even when another neighbor speaks. This includes lines after a manual reply while the task awaits a decision. F5 still stops input, and unreadable buttons do not count as plain dialogue. Only a chat selected from the friendship menu and followed by dialogue progress and a return to the menu or overworld counts as a completed chat. If an opening event ends in the overworld, the agent tries to talk again once. Map sync and manual edits still work independently.

With the game in focus, use **F5** to pause, **F6** to retry or **F7** to mark the activity complete and advance. You can retry or advance without pausing first. Only available shortcuts appear on the buttons. Click a button if its shortcut is unavailable.

1. **Continue in place.** Press F5 or click Pause. Wait for the panel to show that the activity is paused before taking over. Stay in the same conversation and press F5 again or click Continue. The agent reads the current screen and resumes the same step. If you pause just before a purchase, exchange or gift, the agent checks the button again before clicking. It never repeats a click already sent. A manual pause lasts until you resume, even if the choices disappear. Paused time does not count toward the activity timeout.
2. **Retry or move on.** During a conversation, press F6 to retry the current activity or F7 to mark it complete and proceed. The agent advances plain dialogue, selects the exit at each menu and confirms the main screen twice before carrying out your command. For example, pressing F7 during a chat automatically leaves the conversation and starts the scheduled gift for that neighbor. Marking complete updates only Obsyc records.
3. **If submission may have occurred**, F6 is disabled. After pausing with F5, you can continue checking the result or click Pending verification to leave it unverified and move on. Use F7 if you gave the gift yourself. For requests, the F7 button reads Accepted.

While leaving after F6 or F7, press F5 to pause and F5 again to carry out the same command. Stopping the whole run leaves unfinished activities unchanged. Possible submissions remain pending verification.

You can leave automatic dialogue enabled. The resident assistant pauses while the task queue runs and resumes afterward. Neighbor visits handle their own dialogue. When exiting, the agent avoids purchases, item submissions and name changes. If a prompt has no recognized exit or requires text input, handle it in the game. The agent keeps your command and continues leaving the conversation. If it cannot identify the screen, follow the panel instructions and try again.

### Results and retries

Open Statistics → Daily → Neighbor report to review the current account’s visits. The report opens on today, refreshes every 10 seconds and shows reasons for failed and unverified actions. The calendar shows how many neighbors have records each day. Select a date to see its entries.

Use **Sync now** from the overworld when no other task is using the game window. The report switches to today. Obsyc opens the map, pages through the neighbor portraits, checks daily chat and gift status, then closes the map. It does not travel, start conversations or send gifts. Click **Stop sync** to cancel. The log lists any neighbors it could not fully verify.

Visits also check these two statuses before tracking a neighbor on the map. A yellow check marks the activity complete. A white icon adds a “not run” entry only if there is no record. Unreadable icons and active submissions keep their current status. Nearby-only visits never open the map automatically.

Yunguo and Heyu have no ability, so their ability cells show a plain dash. For all other neighbors, click **— ▾** to add a missing result after map sync or record an ability that Obsyc cannot yet automate. For Rebella, set the number of stones opened today to **0, 1, 2 or 3**. With fewer than three, later visits can try again. Older entries with no reliable count are marked for verification.

Click a recorded status to mark it complete or reset it to not run. This changes only that local entry. Today’s completed tasks are skipped on the next visit except companion invitations. Resetting neither runs the task nor refunds items. Check the in-game result first to avoid spending twice.

After verifying the recipient and item, the agent submits the gift and marks it complete on return to the overworld, even if the success message never appears. Interrupted submissions remain pending verification.

Gift and ability failures appear together at the end. Visits continue after safe recovery. The agent checks result dialogue or remaining stone attempts before recording ability success. Hat and stone entries also support icon matching.

Furniture filtering retries once. Missing prices with complete recipes use 1.2 times the sum of the cheapest eligible ingredients per slot. Portrait misses fall back to handbook art and then map nameplates.

The final log lists results by neighbor, including visits left unattempted after a stop. A dash means the activity was not scheduled. Daily records are per account and reset at **06:00 server time**.

- **Completed or limit reached** activities are skipped for the day, except invitations.
- **Pending verification** means the action may already have been submitted. Check inventory, quests or remaining attempts. Restarting the app does not enable another automatic attempt that day.
- **Failed or unattempted** activities can be run again after fixing the issue. For skipped activities, check the reason, such as no matching gift. Requests show **Not available yet** when no offer appears and **Accepted** after the acceptance dialogue. If other activities are complete and no request was offered earlier, the agent avoids a separate trip just to check again.

When a dialogue requires manual input, the agent tries to save a screenshot and matching text file with the time, visit target, current task, pause reason, detected speaker, dialogue and ordered choices under `debug/neighbor_dialogue/` in the runtime directory. Redact account identifiers and names in both files before sharing.
