# Resident Assist

When you are playing *Petit Planet* manually instead of running a task queue, switch on **Resident Assist** on the right-hand **Petit Planet · Quick Assist** card to let lightweight helpers handle repetitive prompts in the background.

![Expanded Resident Assist configuration panel](../../../images/resident-assist-en.png)

## Master Toggle & Manager

- **Instant Hotkey Control**: Toggle all selected helpers at once with the master switch on the card or the global hotkey (default **`F9`**). Under **Settings → Runtime & Hotkeys -> Toggle Resident Assist**, you can rebind it to any keyboard key, modifier combination, or mouse button (`Mouse Side 1 (MouseX1)`, `Mouse Side 2 (MouseX2)`, or `Middle Click (MouseMiddle)`).
- **Automatic Queue Yielding**: Resident Assist pauses automatically whenever you start a task queue and resumes as soon as the queue stops.
- **Coalesced Low-Overhead Polling**: Click **Manage** on the Resident Assist card to open **Resident Assist Manager**. The switches are grouped into **Exploration & Interaction**, **Gathering & Activities**, and **UI Auto-Claim**, sharing a single capture loop so idle CPU overhead stays minimal. Toggling any item saves immediately.

## Resident Assist Features

| Feature | Group | Default | Behavior |
| --- | --- | --- | --- |
| **Item labels** | Gathering & Activities | Disabled | Windows Build and bag labels, search and shop quantities |
| **Flower pairs** | Gathering & Activities | Disabled | Includes item labels and shows pairs per flower family in the client |
| **Auto-Dialogue** | Exploration & Interaction | Enabled | Switches to high-frequency polling when dialogue opens, presses the advance key, handles choice pills per your strategy, and returns to low-frequency idle polling once dialogue closes |
| **Auto-Pickup** | Exploration & Interaction | Disabled | Presses the Interact key on enabled `[F]` prompts for drops, weeds, shells, dew, flowers, or mature crops without talking to Neighbors or triggering furniture |
| **Auto gift** | Exploration & Interaction | Disabled | With the game in focus, approach the gift stand or open the gift panel to send a friendship surprise box. Detection resumes 5 seconds after clicking Send, even at the same stand. Move away to avoid another attempt. Requires the Simplified Chinese game UI. |
| **Auto-Jump** | Exploration & Interaction | Disabled | Presses `Space` when the yellow jump indicator appears on the right near low obstacles or bushes |
| **Auto-Sprint** | Exploration & Interaction | Disabled | While you hold a movement key with the game in the foreground, presses Shift when the bottom-right running icon shows the normal state |
| **Auto-Eat Food** | Exploration & Interaction | Disabled | Presses `Z` when bottom-right Strength reaches `0` (or the no-Strength tool toast appears) and quick-slot food is equipped. Skips when blocked or during a fish bite. If yellow grass or blurred edges obscure the digit, the helper checks two frames to confirm a standalone zero. If the game rejects the key with the Chinese UI-unavailable message, the helper retries once when controls are available |
| **Auto-Reel Fishing** | Gathering & Activities | Disabled | Watches for the bite icon after you cast manually, holds Left Mouse Button to reel with high-duty red-line anti-snap control, logs catches (including Radiant fish) to the Fishing Report, and releases once landed |
| **Auto-Clamming** | Gathering & Activities | Disabled | Left-clicks automatically when holding Clamming Tongs and the yellow capture icon pops up |
| **Auto-Bug Catching** | Gathering & Activities | Disabled | Left-clicks automatically when holding a Bug Net and the yellow butterfly capture icon pops up |
| **Auto-Rhythm Challenge** | Gathering & Activities | Disabled | Recognizes host moves during the Galactic Bazaar *Alai Stage Rhythm Challenge* and replays `A` / `W` / `D` on beat (including rapid bursts and same-key repeats). **Audio recognition** is on by default and listens to the game sound, so keep the game unmuted; you can switch to visual recognition (see below) |
| **Fertilizer reminder** | Gathering & Activities | Disabled | In the Simplified or Traditional Chinese game UI, click Start Mixing with the mouse. When the panel closes, check or cancel the timer under [Crop & Compost → Fertilizer](crops.md) |
| **Cooking Assist** | Gathering & Activities | Disabled | Activates only after starting cooking at a stove: presses `Esc` in stage 1 to skip the cutscene, rapidly clears stage 2 dish/mastery screens (including Great Success and Failed), and clicks a safe bottom blank area with cursor restoration on stage 3 *Item Obtained* so `Esc` never exits the stove menu |
| **Footprints Auto-Claim** | UI Auto-Claim | Disabled | Runs zero OCR during normal gameplay; when you open Loomix Footprints manually, flips through and claims completed *Permanent* milestones and *Daily* lap rewards, then leaves the page open |
| **Auto-Claim Omnidex Rewards** | UI Auto-Claim | Disabled | Runs zero OCR during normal gameplay; when you open Omnidex manually, switches tabs marked with orange gift badges and claims completed rewards and milestones, then leaves the page open |

## Item labels and flower pairs

On Windows desktop, choose your options under **Resident Assist → Gathering & Activities** and start Resident Assist. Both options default to off. Use windowed mode and turn off unrelated helpers if you only want labels. Open **Label status** at the bottom right in Obsyc to download the six-tab icon pack shared with the backpack scanner. Restart Resident Assist after downloading. The pack supplies furniture, clothing, trees, seeds and crop icons. The overlay skips incomplete planting groups. Bud and flower plant labels remain available.

![The two options in Resident Assist](../../../images/item-labels-light.png)

- Names follow the Build strip, expanded grid and backpack. Buds and plants use their flower colors. Picked blooms are excluded from pairing. In Build, press `Ctrl+F` to search names, Enter to keep highlights, or Esc in the search box to clear them. The backpack retains its own search.
- With the game in front, `Ctrl+Alt+H` switches to hover mode and `Ctrl+Alt+N` pauses or resumes labels. The status panel shows capture state, label count, missing icons, shortcut conflicts and save errors.
- Hold the inventory still for a second or two. Glenn’s purchase dialogue and available gardening seed cards show the last confirmed positive quantity. A blank means no usable record. Counts can be stale after placing or consuming items. If a visible stack is unreadable, the overlay keeps the last confirmed total for that item. Characters using the same data folder share `config/item-labels-collection.json`. Type `/clear` in Build search and press Enter to erase both collection and session counts.

**Flower pairs** also enables labels. Browse flower seeds in the regular backpack, then buds and plants in Build. Pick a family in the bottom-right panel in Obsyc. Press `Ctrl+D` in Build to toggle this client panel. Scanning continues while collapsed. The example uses sample counts.

![Resident flower pair table](../../../images/item-labels-dark.png)

Each row is independent, ordered by result quality from gold to blue. **Now** counts plants and buds. **With seeds** also includes seeds. A same-color cross takes two of that color. A dash indicates missing observations. Low stacks are checked again when they disappear. Confirmed depletion counts as zero and pending stacks are excluded. Offscreen changes can be missed. Revisit the items to refresh. Pair counts expire with the session and stay separate from the flower planner.

While the game is in the foreground, labels sit above the backpack slots. This screenshot shows the live overlay on a 2560 × 1600 Windows game window. The player ID is masked.

![Live backpack overlay](../../../images/item-labels-live.jpg)

These examples show the Windows overlay rendered during a replay of game captures. The player ID is masked. Shop counts come from the backpack shown here.

![Build labels by flower color](../../../images/item-labels-build.jpg)

![Seed labels in the backpack](../../../images/item-labels-bag.jpg)

![Stock on gardening cards](../../../images/item-labels-garden.jpg)

## Auto-Dialogue Choice Protection

Configure how **Auto-Dialogue** treats right-side choice pills under **Settings → Runtime & Hotkeys -> Game Keybinds & Dialogue Assist**:

- **Auto-Dialogue Advance Key**: `F (Recommended)` (default), `Space`, or `Left Mouse Button`.
- **Auto-Dialogue Choice Strategy**:
  - `Auto-select first option (Recommended)` (default): Selects the top choice automatically during story dialogue.
  - `Auto-select only when a single option appears`: Advances single-option prompts and pauses on multi-branch choices.
  - `Pause when choices appear`: Stops pressing keys whenever any choice pill is visible.
- **Avoid Neighbor & Function Menus by Default** (`Enabled (Recommended)` by default): Pauses auto-selection whenever visible choices contain Neighbor or shop menu keywords (such as *Starsea Voyage*, *Galactic Bazaar*, *Chat*, *Gift*, *Outfits*, *Move House*, *Shop*, *Buy*, or *Goodbye*) so you stay in control of functional menus.
- **Dialogue Choice Exclusion Keywords (Blacklist)**: Enter optional space- or comma-separated keywords that should also pause auto-selection.

## Auto-Pickup Filter (4 Sub-Toggles & Lists)

Open **Settings → Runtime & Hotkeys -> Auto-Pickup Filter** to control exactly which `[F]` prompts trigger **Auto-Pickup**:

| Option | Default | Effect |
| --- | --- | --- |
| **Standard Pickup (`[F] Pick up`)** | `Enabled (Recommended)` | Matches exact `[F] Pick up` prompts for ground drops, weeds, shells, dew, gift boxes, and wild flowers without fuzzy-matching snowballs or furniture |
| **Harvest Mature Crops (`[F] Harvest`)** | `Disabled` | Off by default so walking past decorative plots or `2x2` Dream King setups never plucks mature crops; turn on when harvesting fields |
| **Pick Up Snowballs (`[F] Pick Up Snowball`)** | `Disabled` | Off by default so snowy areas do not clog your backpack or interrupt sprinting |
| **Open Chests (`[F] Open`)** | `Disabled` | Exact-match toggle for `[F] Open` prompts (such as Starsea Voyage island chests) without matching compound prompts like *Open Fridge*; off by default so indoor interactive furniture does not trigger unexpectedly |
| **Auto-Pickup Exclusion Keywords (Blacklist)** | Empty | Highest priority: skips interaction if the prompt contains any listed keyword (comma- or space-separated), overriding enabled sub-toggles and the whitelist |
| **Auto-Pickup Extra Trigger Keywords (Whitelist)** | Empty | Additional prompt words allowed to trigger Interact beyond the four sub-toggles above |

## Safe Auto-Eat Pre-Check

When **Auto-Eat Food** triggers at `0` Strength, Obsyc first checks that no map, dialogue bubble, or modal popup is covering the HUD and never interrupts an active fishing bite or reeling cycle. If an overlay is open, it skips pressing `Z` without entering a long cooldown and retries cleanly once you return to the main screen.

## Rhythm Challenge Audio Recognition

**Auto-Rhythm Challenge** uses **Audio recognition** by default: it records only the game's own sound (on Windows 10 it records everything on the default playback device instead), recognizes `A` / `W` / `D` from the sound effect of each host move, and locks onto the beat from the countdown and bar sounds.

- **Keep the game audible**: Audio recognition needs the game's sound effects. Do not mute the game. When the default playback device is recorded, also do not mute that device or route the game to another output device.
- **Start Resident Assist before the song**: Before each song, a song card ("本场曲目") shows in the middle of the screen. Once Resident Assist reads it, the whole song aligns to that song's charts only, so the opening rounds follow the chart too. When Resident Assist starts mid-song or misses the card, all charts are considered, and the first round or two may be skipped or less accurate.
- **Switch to visual recognition**: Turn off **Audio recognition** on the **Auto-Rhythm Challenge** card in **Resident Assist Manager**, or under **Settings → Runtime & Hotkeys → Auto-Rhythm Challenge**. Visual recognition compares host poses frame by frame, suppresses idle-sway false positives and works while muted; it also reads the song card and aligns to the charts, but its key timing depends on screen capture, so it may be slightly less accurate than audio recognition.
- **Automatic fallback**: If audio capture cannot start (for example, no playback device is available), or records no game sound before the challenge (for example, the game is muted), that Rhythm Challenge runs on visual recognition and the log explains why.
- **Free-press taps**: the **Free-press taps** switch on the same card is **off** by default. When enabled, during the pre-start practice phase where you can press keys freely (while the bottom of the screen shows hints such as "按W键，做向上动作") it randomly taps `A` / `W` / `D` and short combos to show auto-rhythm is active; the hints disappear when the first LISTEN bar starts and the taps stop with them, without affecting the banner-driven session that follows. The hint template currently matches the Simplified Chinese UI only; other language UIs are not recognized.
