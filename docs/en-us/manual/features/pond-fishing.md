# Pond Auto-Fishing

## Inner Bank of Segmented Ponds

When narrow paths separate ponds around a central island, set **Route Strategy** to **Inner Bank of Segmented Ponds**. Stand on the island near the water and face along the bank. Water on the left starts a clockwise lap, water on the right starts a counterclockwise lap. No painted line is needed.

The character passes the entrances to side paths and takes short steps back to the island after a wrong turn. Keep the inner bank clear and both nearby pools visible. Patrol stops if it loses the bank for too long or four attempts to return fail. Selecting **Stop cleanly at the end of the line** switches the patrol to the white line.

## White-Line Route

Patrols automatically along a white-line soil road around home ponds or inland lakes while running a lightweight local AI model to segment pond water and detect fish shadows. Whenever a reachable shadow appears, the character steps to the shoreline air-wall, aims with closed-loop reticle lock, casts and reels in, then returns to the white line to keep patrolling. It runs reliably across day, dusk, and night as long as the white-line track is laid along the bank and kept clear of obstructions.

> [!IMPORTANT]
> Lay a **one-tile-wide, unbroken white-line road** (Tilled Soil Road + "Green Field" print) right against the pond bank. Because the game's terrain (pond) grid and road grid are naturally offset by **0.5 tiles**, paving right next to the bank leaves a **0.5-tile** grass strip (there is no integer 1-tile or 2-tile spacing). Keep **nothing obstructing the track beside the pond**. You can connect the ends into a **closed loop** for endless AFK patrol, or lay an **open shore line** that automatically turns 180° back and forth at each end.

The Route Strategy option in the task settings defaults to Official white-line route, which follows the white-line road above. Switching to Water-edge route (white-line fallback) makes the character hug the detected pond shoreline, step sideways toward the water (A when the bank is on the left, D when on the right) after selecting a fish, and fall back to the white line when the bank cannot be locked; casting, reeling and stats behave the same in both modes, and keeping the white-line road is still recommended as a fallback.

## Legend

![Legend: white-line road, pond water, sunken pond, fish shadow, start, dead end, low shrub, and wrong-position marker](../../../images/pond-fishing/legend-en.png)

## Pond & Shoreline Structure (0.5-Tile Grid Offset)

![Recommended: paved right against the bank (natural 0.5-tile offset)](../../../images/pond-fishing/shore-flush-en.png)

![Not recommended: stepping back 1 road tile creates a 1.5-tile gap](../../../images/pond-fishing/shore-gap1-en.png)

- In game, the **terrain (dug pond)** grid and the **road-paving** grid are offset by **0.5 tiles**, so there is no integer 0-, 1-, or 2-tile spacing—simply pave the white-line road right against the pond edge to leave the natural **0.5-tile** grass lip.
- Whenever a fish shadow appears during patrol, the character automatically steps across that 0.5-tile grass strip up to the shoreline air-wall before casting, then returns to the line; ponds on the left, right, or both sides are all supported.
- If the first aim is out of range, the character returns to the white line and continues along the route. It retries once after getting closer and confirming the fish, then skips it if still out of range.

## What You Need

| Purpose | Place in game | Notes |
| --- | --- | --- |
| **White-line road** | Build → Road "Tilled Soil Road", plus Build → Print "Green Field" | Pave a 1-tile-wide Tilled Soil Road first, then print Green Field on every tile so the white line runs unbroken down the middle. |
| **Pond / Inland lake** | Home dug pond or inland lake shore | Both flat ponds and **1-tile sunken ponds** are supported. Keep single-bank ponds about 3–5 tiles wide; for wider ponds, loop the road around the pond. |
| **On the character** | Fishing rod, portable food | The rod is equipped through the `Tab` tool wheel automatically; keep food in the quick bar so it is eaten via `Z` at 0 Strength. |

## Best-Practice Example

![Best-practice example: ring of segmented ponds, inner closed white-line loop with Z-bend corners, grass land bridges, low shrubs by the track, and trees shifted 2 tiles inward](../../../images/pond-fishing/example-en.png)

1. **Start**: stand on the white line and turn the camera so the line runs up the screen (any straight stretch works on a closed loop).
2. **Z-bend corners**: the inner track uses stepped Z-bends at the four angled corners to form a closed loop; 2D path tracking follows them smoothly without needing rigid 90° corners.
3. **Sunken / waterfall ponds**: 1-tile sunken outer ponds are supported directly; if grass along the top lip hides the aiming ring, the task automatically nudges the reticle upward until it appears clearly.
4. **Grass land bridges**: 1-tile grass strips separating adjacent ponds are detected as barriers by the AI water mask, preventing false casts across grass into a neighboring pond.
5. **Low shrubs beside the track**: keep low shrubs (or open grass) right next to the track so they never block the top-down view of the white line.
6. **Trees shifted 2 tiles inward**: move trees that originally sat next to the track two tiles inward so their crowns never occlude the white line.

### Reference Blueprint & How to Adapt It

The top-left ring of segmented ponds in the reference island plan below is a proven layout for Pond Auto-Fishing (you can import the full blueprint card into [PetitMaker](https://petitmaker.com.cn/) via its embedded glyph to inspect it tile by tile):

![Top-left ring-pond region of the reference blueprint](../../../images/pond-fishing/blueprint-pond-crop.png)

![Full reference blueprint card with embedded PETITGLYPH import code](../../../images/pond-fishing/blueprint-card.png)

To adapt this layout for smooth automated runs, make one quick adjustment:

1. Pave a one-tile-wide white-line loop (Tilled Soil Road + "Green Field" print) right against the inner edge of the top-left ring of segmented ponds, using stepped Z-bends across the four angled corners.
2. **Swap the trees sitting beside the track with the shrubs two tiles inward** so tree crowns never occlude the white line in top-down view.
3. In practice, any pondside track runs reliably as long as **nothing beside the pond blocks the track** (such as overhanging tree crowns or bright white furniture).

## Terrain & Automatic Adaptations

![1-tile sunken pond, grass land bridge divider, and standard pond](../../../images/pond-fishing/sunken-bridge-en.png)

- **Shoreline Air-Wall Approach**: steps toward the water until touching the bank air-wall before casting so distant shadows stay in range, then returns to the white line after reeling in.
- **1-Tile Sunken Ponds (A)**: supported out of the box. When casting upward over a sunken pond's edge where the bank grass occludes the reticle, the task sweeps upward automatically until the landing circle is exposed.
- **Grass Land-Bridge Separation (B)**: verifies that the water path from the bank to the fish shadow is continuous, preventing casts across land dividers between separate ponds.
- **Real Bobber Escape & Recast (C)**: if a fish swims away right as the cast lands, the task tracks the real floating bobber in water, reels in within a few seconds, and recasts once in place—while preserving a generous bite window when a school of small fish gathers around the bobber. Once ripples appear around the bobber, the task ignores apparent fish departures for this cast and waits for a bite or the configured timeout. All three casting strategies adapt the aim deadline for ordinary targets to recent successful aims in this session, reverting to the default after a timeout, filter duplicate frames and recheck for a bite or faint nearby shadow before an early retraction, check for pale blue arcs between fish detections, and ignore bobber candidates too far from the landing point. Only the initial landing splash is filtered; a new ring after a clear sample protects the cast immediately, and if rings overlap, a fish close to the bobber also triggers protection. Bite icon detection starts immediately.

## Turns, Closed Loops & Turnaround Lines

![Closed loop around a pond (recommended for endless AFK)](../../../images/pond-fishing/loop-en.png)

![Open turnaround line with Z-bend and 180-degree turnaround](../../../images/pond-fishing/turnaround-en.png)

![Z-bend following a stepped shoreline](../../../images/pond-fishing/turn-z-en.png)

> [!TIP]
> Unlike **Auto Tree Chopping** (which forbids closed loops), **Pond Auto-Fishing fully supports closed loops around a pond**. Loop the track around your pond whenever space allows; if you prefer an open bank line, keep **Route Dead-End Behavior** at the default "Turn 180° and patrol back and forth".

- **Right-angle turns & Z-bends**: handled smoothly by 2D continuous path tracking—no need to straighten irregular pond shorelines.
- **No forks**: whether closed loop or open line, never branch into T-junctions or crossroads.

## Common Mistakes

### Fork

![Fork: another road branches off the middle](../../../images/pond-fishing/mistake-fork-en.png)

The road branches and the task cannot decide which way to turn. Keep it a single line or one clean loop.

### Broken or Missing Line

![Broken line: one tile is missing the Green Field print](../../../images/pond-fishing/mistake-line-gap-en.png)

If one tile is missing the Green Field print, the task treats that tile as a dead end and turns around or stops early.

### Two-Tile-Wide Road

![Two-tile-wide road: an extra parallel strip of soil road](../../../images/pond-fishing/mistake-road-wide-en.png)

The road must be one tile wide. Extra parallel soil tiles confuse center-line tracking and shoreline return.

### Road Too Far From Pond

![Road too far from pond: stepping back 1 road tile leaves a 1.5-tile grass gap](../../../images/pond-fishing/mistake-too-far-en.png)

Because the terrain and road grids are already offset by 0.5 tiles, stepping back even one road tile leaves a 1.5-tile gap that narrows water visibility and exceeds the shoreline approach reach.

### Route Crossing a Bridge

![Route crossing a wooden bridge over water](../../../images/pond-fishing/mistake-bridge-en.png)

Wooden bridges cannot hold a continuous white line and break patrol; keep the road on solid land along the bank.

### White Furniture Beside the Road

![White furniture beside the road: a lounger mistaken for the white line](../../../images/pond-fishing/mistake-white-furniture-en.png)

White furniture such as loungers or white fences can be mistaken for the white line at night. Keep road edges clear.

### Tree Crown Blocking the Line

![Tree crown blocking the white line](../../../images/pond-fishing/mistake-tree-crown-en.png)

Trees right beside the track hide the white line in top-down view; move them two tiles inward and put low shrubs near the track instead.

### Pond Too Wide (Single Bank)

![Pond too wide to reach far-side fish from one bank](../../../images/pond-fishing/mistake-pond-wide-en.png)

When fishing from only one bank, fish more than ~5 tiles out may exceed cast range; lay a closed loop around wide ponds.

> [!WARNING]
> Golden rule: keep the pond bank and white-line track **free of anything that blocks the track**—especially tree crowns directly beside the road and bright white furniture. If an existing blueprint places trees next to the track, swapping them with shrubs two tiles inward solves it cleanly.

## Starting the Task

1. Click `+` on the top bar and select the **Pond Auto-Fishing** preset. To use an existing tab instead, choose **Add Task → Fishing, Cooking & Chopping**, then add and check **Pond Auto-Fishing**.
2. Make sure you have a fishing rod in your inventory and portable food in the quick bar.
3. In game, stand on the white line (at the start of an open line, or any straight stretch of a closed loop), turn the camera so the line runs roughly up the screen, and keep the stretch ahead clear of tree crowns.
4. Click **Start Tasks** (or press `F10`). Do not touch the mouse or keyboard afterwards.

While running, the task equips the rod, tilts into top-down view, patrols along the white line, approaches the shore whenever a fish appears, casts and reels in, and records catches under the dedicated **Pond Fishing** statistics category.

The task stops when reaching the target catch count or custom stop limit, when the no-catch timer expires, when an open line reaches its end in "Stop at dead end" mode, when the backpack is full, Strength food runs out, multiplayer vitality is exhausted, or when you click **Stop Tasks** (or press `F11`).

## Options

| Option | Default | Description |
| --- | --- | --- |
| **Target Catch Count** | `Unlimited patrol (Recommended)` | Patrols continuously until the backpack is full, food runs out, or another stop condition triggers; can also be set to 20, 50, or 100 fish. |
| **Custom Stop Condition** | `Off` | When enabled, lets you specify a custom target catch count and/or max duration (minutes); whichever is reached first stops cleanly. |
| **[Interval notifications](../notifications.md)** | `Off` | When enabled, lets you configure an interval (default `30` minutes) to send periodic pond fishing progress updates through your configured external notification channels only while Pond Auto-Fishing is running; stops automatically when the task ends, fails, or is stopped manually. |
| **Stop When No Fish Are Caught** | `5 minutes` | Stops automatically if no fish is caught for the given number of minutes; set `0` to disable. |
| **Fish Shadow Priority** | `All fish shadows (Default)` | Choose between catching all fish, prioritizing golden-rim shadows, or catching golden-rim shadows only. |
| **Route Strategy** | `White-Line Route` | Choose how patrol follows the route: **White-Line Route** (default) walks along the painted Tilled-Soil-Road white line with diagonal corridor alignment, direct right-angle turns, outside-corner fish rescue, and forward shoreline rejoin; **White-Line Route (Legacy)** keeps the previous classic pure-pursuit line following as a fallback; **Water-Edge Route (White-Line Fallback)** follows the detected pond shoreline offset about 50 px onto the bank, steps sideways toward the water before casting, and falls back to the white line when the bank cannot be locked; **Inner Bank (Segmented Ponds)** loops around a central island surrounded by separate ponds without a painted line (wide paths or steep banks that hide the water can make the next stretch of shoreline hard to detect). |
| **Cast Strategy** | `Predictive Fast Aim` | Defaults to Predictive Fast Aim (extends Direct Fast Aim with settled pre-hold velocity tracking, learned device timing, dual-bank cast reach, school-occlusion handling, and 40 px release tolerance); can be switched to Direct Fast Aim to compare or fall back to the baseline behavior, or to Center Recheck, Flick Cast 2.0, or Independent Calibrated Aim. All five strategies verify and refine the landing point before release. |
| **White-Line Patrol Model** | `4-Class Multi-Lighting v7 (Default, 480×288)` | Choose the local AI model for white-line and water segmentation: defaults to the 4-class multi-lighting v7 model (enhanced for winter snow, warm sunset, pale sandy soil, night corners, and false-positive rejection), or switch back to 4-class v6 (`480×288`) or lightweight 3-class classic v4 (`320×192` with classic white-line fusion) for lower CPU overhead or patrol comparison. |
| **Route Dead-End Behavior** | `Turn 180° and patrol back and forth (Recommended)` | Controls what happens at the end of an open line (180° turnaround or stop cleanly). Closed loops naturally follow corners forever and ignore this setting. |
| **Auto-Sprint on Patrol** | `On` | When enabled, automatically presses `Shift` to sprint on straight white-line stretches and slows down for corners, dead ends, or fish shadows; turn off to walk normally throughout the patrol. |
| **Auto Jump During Patrol (Experimental)** | `Off` | Applies only to White-Line Route. When the yellow jump prompt appears at a ledge, the character attempts to jump and looks for the white line ahead. If the prompt persists for 2.5 seconds, the character can retry once while walking straight along the line. If the line is still missing after 2.5 seconds, patrol resumes the usual end-of-route or line search behavior based on the current view. Align the paths across levels and keep other climbable obstacles away from the route. |
| **In-game Daylight (Sunrise / Sunset)** | `07:00` / `16:00` | Enter the sunrise/sunset from Weather Clock → Daylight (server time UTC+8). Keep default if unchanged; see [Setting the Daylight Hours](#setting-the-daylight-hours). |
| **Auto-Eat Food at 0 Strength** | `On (Recommended)` | Presses `Z` to eat quick-bar food at 0 Strength; stops safely when no food remains. |
| **Log Caught Fish Names** | `On (Recommended)` | Recognizes caught species names and rarity and writes them to the dedicated Pond Fishing report. |
| **Auto-save Radiant Catch Screenshots** | `Off` | Saves one PNG per detected Radiant catch (independent of species-name logging), with a customizable folder and bottom-right UID masking (on by default). You can also enable **Settings → Notifications → Fishing → Special catch alerts** to push an instant Radiant catch alert; see the [Fishing guide](fishing.md#radiant-catches--fishing-report). |
| **Auto-Claim Loomix Footprints** | `Off` | When enabled, supports Real-time, Daily Scheduled, or Periodic (hourly / half-hourly with a `05:50` pre-reset catch-up) batch claiming of Loomix Footprints rewards during idle windows. |
| **Hook-Knock Sound Detection (Re-cast When No Knock Before Timeout)** | `On` | Windows only: listens for the fish's hook-knock sound. Prefers capturing only the game process audio (Windows 10 version 2004 (build 19041) or later / Windows 11), and falls back to system loopback when that is unavailable; in system-loopback mode, music, video or voice chat on the default playback device may interfere. After mouse release it waits 0.9s for the bobber to land, then if no knock is heard for the configured wait time (8 seconds by default; 4–20 seconds via "Knock-Sound Wait Time" below the switch) the cast is treated as out of bite range and is retracted and re-cast immediately instead of waiting for the bite timeout; reeling is still driven by the visual bite-icon detector. Falls back to vision-only detection when the audio capture is unavailable. |
| **Knock-Sound Wait Time** | `8 seconds` | Only used while Hook-Knock Sound Detection is on. Enter 4–20 seconds. After mouse release and the 0.9s landing window, the cast is retracted and re-cast if no knock is heard for this many seconds; a knock resets the timer. |
| **Auto-approve Planet Visit Requests from Whitelisted Friends** | `Off` | Detects the top-right planet visit-request popup at safe detection points (patrolling, cast confirmation, waiting for a bite, retracting, catch settlement, walking to or along the shore, and auto-eating). Reads the requester's nickname and, when it is on the whitelist, holds `Alt` and clicks Approve; requests from other players are ignored. It does not check during the continuous reeling or aiming loops, so those loops never wait for OCR; requests are handled at the next safe check after the operation ends. The same nickname must read identically on two consecutive frames before clicking to avoid mis-approval. The first version supports Chinese, English, and numeric nicknames only. |
| **Visit Request Whitelist (Friend Nicknames)** | empty | Full friend nicknames whose visit requests should be approved automatically, separated by a full-width "；" or ASCII ";" (the input's placeholder reads `Enter full nicknames here, separated by a semicolon (； or ;)`). Matching ignores case and spaces and requires the whole nickname (no substring match). Friends sharing the same nickname are approved together. |

### How Hook-Knock Sound Detection Works

- Before biting, a fish bumps the hook 1–3 times, and every bump makes a short "knock" sound. The sound detector only decides whether this cast landed near a fish; it never drives reeling. Reeling is still controlled by the bite icon and the existing vision logic.
- The timer starts at **mouse release** with a 0.9s landing window to skip the splash sound: if no knock is heard for the configured wait time (8 seconds by default, 4–20 seconds adjustable), the cast is retracted and re-cast immediately; a knock resets the timer and the normal bite wait continues.
- This feature is available only for Pond Auto-Fishing and only on Windows; other platforms or runs with the option off are unaffected.
- The capture prefers only the game process's own audio (Windows 10 version 2004 (build 19041) or later / Windows 11), so music, video or voice chat from other programs is not recorded and cannot disturb knock detection. When process loopback is unavailable it falls back to system loopback (everything on the default playback device); music, video or voice chat playing there may then interfere, and the log says which source was used.
- When audio capture is unavailable (not Windows, no output device, or capture fails), a log message explains the fallback to vision-only detection and normal fishing continues.

### How Auto-Approve Visit Requests Works

- It runs at safe detection points in Pond Auto-Fishing: patrolling, cast confirmation, waiting for a bite, retracting, catch settlement, shore approach/alignment, and auto-eating all check the popup. The continuous reeling and aiming loops do not check, so they never wait for OCR. The request popup sits at the top-right and lasts about 20 seconds; a newer request replaces an older one.
- With **Auto-approve Planet Visit Requests from Whitelisted Friends** on, relevant frames check the top-right capsule about once per second. When found, it reads the top nickname and matches it against the whitelist exactly (ignoring case and spaces).
- Reeling and aiming do not check, so they never block on reading a nickname or click the popup; the request is handled at the next safe check after the operation ends. The popup still expires on its normal ~20-second timer.
- To avoid a mis-click, the same nickname must be recognized on two consecutive frames before holding `Alt` and clicking Approve. Each request is approved only once, with no repeat click while its popup is still visible. A request with a different nickname restarts the confirmation.
- Requests from players not on the whitelist, unreadable nicknames, and an empty whitelist are ignored: nothing is clicked, not even the reject button.

### Setting the Daylight Hours

Pond Auto-Fishing relies primarily on local AI semantic segmentation for water and white-line detection, giving strong tolerance across lighting changes, while still using server-time (UTC+8) daylight color profiles as a dusk/night fallback.

- The game's default daylight is **sunrise 07:00, sunset 16:00**. If you customized Weather Clock → Daylight, enter your sunrise and sunset pair (e.g., `06:00` / `18:00`).
- Daylight changes in game take effect **after 06:00 the next day**; keep your old pair on the day you change it.
- Invalid values (day or night shorter than 6 hours, or malformed times) log a warning and fall back to `07:00` / `16:00`.

## Troubleshooting

| Symptom | What to Do |
| --- | --- |
| Log says no white line was found under the character | Stand on the white line and rotate the camera so the line runs up the screen before starting; make sure no tree crown hides the line ahead. |
| Turns around or stops halfway | Check whether a tile is missing the Green Field print, was paved two tiles wide, or is hidden by tree crowns or furniture. |
| Sees fish shadows but does not cast or falls short | Make sure the white line is paved right against the pond edge (the natural 0.5-tile offset, without stepping back extra tiles) and loop around wide ponds. |
| Issues near bridges or grass dividers | Do not run the white line over wooden bridges; grass land bridges between adjacent ponds are separated automatically. |
| Occasional white-line loss at dusk or night | Verify **In-game Daylight** matches your Weather Clock setting and remove bright white furniture beside the track. |
| Missed fish, bank snags, or wrong turns | Enable **Developer Mode** under **Settings → Developer Tools**, reproduce once, and send the bundle from **Settings → Data & Privacy → Export Logs**. |

## Pre-Flight Checklist

- [ ] Every road tile is Tilled Soil Road, one tile wide, unbroken, with no forks (either a closed loop or an open turnaround line).
- [ ] Every road tile is printed with Green Field so the white line connects cleanly through corners and Z-bends.
- [ ] The white line is paved right against the pond bank (natural 0.5-tile grass offset, no extra pullback), never crosses wooden bridges, and wide ponds use a closed loop.
- [ ] Nothing beside the pond blocks the track (trees beside the road shifted inward or swapped with low shrubs; no white furniture).
- [ ] A fishing rod is in the inventory and portable food is in the quick bar.
- [ ] Before starting, stand on the white line with the camera facing roughly along the line (line running up the screen).

## Six-pond fishing (Windows)

> **Experimental mode / specific blueprint only. Requires a 16:9 game view in the foreground on Windows. Use two symmetrical rows of three raised ponds with visible waterfall splashes and white right-angle path corners. Generic flat six-pond layouts are unsupported.**

The [illustrated six-pond guide (PDF in Chinese, 11 MB)](../../../zh-cn/manual/features/six-pond-fishing-guide.pdf) includes a 32 × 20 layout, the starting view at a1, calibration steps and sample catches.

Arrange six ponds in two rows of three around a closed path with four right-angle stops and no forks. Each corner needs a solid bank to stop the character. The route runs clockwise with a 90° right turn between stops. Equip a rod, return to the idle HUD and keep the game in the foreground.

| Stop | Face | Fishing order |
| --- | --- | --- |
| Southwest a1 | West | A3, A2 |
| Northwest a2 | North | A1 |
| Northeast b1 | East | B3, B2 |
| Southeast b2 | South | B1 |

You can limit laps, total catches, minutes without a catch and total active minutes. The first limit reached ends the run. Set all four to zero to keep fishing. Each catch resets the no-catch timer. Both timers pause while the task is paused or the game loses focus. These steps assume that both timers are off by default.

1. Face the divider between A3 and A2 at a1. Enable **Test route only (one lap)** and check that the character returns to a1. This test neither casts nor eats.
2. Six-pond calibration defaults to **All three ponds**. Face the divider at a1, prepare enough stamina and release the keyboard and mouse. After calibrating turns, A3 and A2, the task turns right, walks to a2, calibrates A1 and stays there. Allow up to two casts per pond. Each step saves separately and keeps previous settings if samples are insufficient. Existing queues may retain stationary mode. Individual ponds can also be selected. Both rows share calibration by pond number. If only pond 3 fails calibration, face the divider at a1 or b1 and select **Pond 3 only** to retry without recalibrating the other ponds.
3. Return to a1 and disable the route test. Try one lap first. Setting both limits to zero keeps the patrol running until stopped or interrupted. During recovery, two fresh frames confirming the same bank release the forward key. Each pond uses its own calibration for pre-aim. **Fish Shadow Priority** defaults to all fish shadows and can be switched to prioritize or target only golden-rim fish shadows.
4. Enable auto eat and equip portable food. The task starts reading stamina before a long crossing. Once the heading is stable and two readings are below 7, it checks a fresh frame as the character starts running. If the reading disappears, it checks up to two more frames and skips the meal if still uncertain. While facing a1 or b1, it holds forward and sprint through the meal, even at the water’s edge. It releases movement on a heading change, before handling a popup or before a retry, then checks the HUD and heading before continuing.

After the fourth catch on one side, the task waits at least 0.25 seconds after your catch notification appears before turning right in small steps on fresh frames. This reduces missed inputs during the camera zoom. If the turn is incomplete or the heading is off, it stops to realign before moving to the next position.

If the task loses its position while fishing, it follows the road straight ahead, then alternates 90° right and left turns between walks. Each walk lasts up to 8 seconds and ends as soon as a station is confirmed. An unsuccessful stationary scan returns to the original heading. The **Recovery attempt limit** defaults to 10 and accepts 1–30. Reaching the next station or catching another fish resets the counter. Route checks skip automatic recovery.

Every 30 minutes the report includes catches, success rates by pond, recasts, recovery time and crossings resumed after eating. Patrol and calibration records go under `logs/six_runs/` and `logs/six_calibration/` in the data directory. By default only key events are logged and a UID-masked screenshot may be saved on failure. Enable debug for detailed logs and images. Failed casts or recasts at A2 and B2 can save up to eight extra image sets per side per run.

**Auto-Claim Loomix Footprints** is off by default. Real-time mode checks the gift badge at startup and after each catch. Daily and periodic modes also check for due rewards at fishing stops.

**Auto-approve Planet Visit Requests from Whitelisted Friends** is off by default. Enter full nicknames separated by semicolons. The task checks at a stop, during target confirmation, while waiting for a bite and at settlement. Approval requires two consecutive reads of the same listed nickname. Requests may expire after about 20 seconds while walking, aiming or reeling.

**Hook-Knock Sound Detection** is off by default. It uses game audio when available, with system loopback as a fallback. After the float lands, 8 seconds without a knock prompts an early retraction. A fresh target check can then trigger a recast. The 4–20 second setting does not extend the usual bite timeout. Visual detection continues when audio is unavailable.
