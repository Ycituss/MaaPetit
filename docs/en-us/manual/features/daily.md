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
