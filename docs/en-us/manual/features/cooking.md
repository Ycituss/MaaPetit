# Auto-Cooking

**Auto-Cooking** batch-cooks a selected dish at any stove while letting you choose the maximum ingredient quality allowed for the run.

## Starting a Batch Run

1. Open **Add Task -> Fishing & Cooking** and add **Auto-Cooking** to your current tab.
2. Expand the task options to set the ingredient quality, batch size, and round limit.
   - **Ingredient Quality Range**: `White Only (Normal)`, `Blue & Below (Default)`, `Purple & Below`, or `Gold & Below`
   - **Auto-Max Batch Quantity per Round (5x)** is on by default. Turn it off to use the quantity shown in the game at the start of each round.
   - **Dishes**: `Selected dish (default)` cooks the dish selected on the cooking screen; `Recipe list` finds the dishes of a list in the recipe list and cooks them in turn, see [Cooking from a Recipe List](#cooking-from-a-recipe-list).
   - **Cooking Limit** (shown with Selected dish): `Unlimited (stop when out of mats or quality exceeds limit)` (default), `5`, `10`, `20`, `50`, `Custom`, or `By portions`. Choose `Custom` to enter 1–999 rounds; each batch counts as one round, regardless of portion count. Choose `By portions` to enter how many portions to cook in all (1–999): each round makes up to 5 and the last is set to what is left. Auto-max then has no effect.
   - **Stop when today's proficiency is full** is off by default. When on, a dish that shows its proficiency is full for the day is not cooked further, and a recipe list moves on to the next dish. To fill the day's proficiency, see [Checks and Portions](#checks-and-portions).
3. Inside *Petit Planet*, interact with a stove to open the cooking screen and click the recipe you want to make. With a recipe list you do not have to select one.
4. Check **Auto-Cooking** in Obsyc and click **Start Tasks** (default hotkey `F10`).

## Continuous Cooking Flow

- **Batch size** — With auto-max enabled, Obsyc tries to cook as many portions as the available ingredients allow, up to 5 per round. It drags the slider to the right and uses `+` if dragging is unavailable or falls short. After adjusting the quantity, it checks the ingredient slots again before cooking.
- **Auto-save Miracle Feast Screenshots**: Off by default. The task looks for the tilted fork beside the Chinese or English result title. It also recognizes the English title if the fork is obscured. When it detects a Miracle Feast, the task waits 1.5 seconds and saves one PNG at the original game resolution. If the original size is unavailable, it takes a regular screenshot after the same pause. When the window is not 16:9, screenshots exclude any black bars around the game. UID masking is on by default. Leave the folder blank to use `screenshots/cooking/miracle_feast/`.
- **Fast cutscene & settlement skipping**: After each round starts, the agent skips the cooking animation, clears the dish and mastery summary screen, closes the *Item Obtained* popup, and returns to the recipe screen for the next round. When the skip button is never recognised during the cutscene, it presses Esc once and says so in the log.
- **Counting and stopping**: a round counts once the cooking screen is back, without needing to see the reward page. When the backpack-full toast appears, the task stops without counting that round.

## Ingredient Quality Range & Confirmation Handling

Game stoves automatically fill ingredient slots with higher-rarity items once lower-rarity stacks run dry. Auto-Cooking enforces your chosen quality cap on every round:

1. **Two-Frame Slot Quality Verification**: Before clicking *Start Cooking*, Obsyc samples the quality background color of every active ingredient slot on the right across two consecutive frames. If any slot exceeds your chosen quality cap—or shows an ambiguous/occluded background—the task halts immediately without starting the stove.
2. **High-Quality Confirmation Popup Handling**: When the game opens the *"This cooking session will use high-quality ingredients. Confirm?"* dialog:
   - Under **White Only (Normal)** or **Blue & Below (Default)**, Obsyc immediately clicks **Cancel** and stops safely (also catching mixed stacks in multi-portion batches).
   - Under **Purple & Below** or **Gold & Below**, Obsyc automatically clicks **Start Cooking** inside the popup to continue cooking.

> [!NOTE]
> With **Purple & Below**, the game may fill a shortfall in a multi-portion batch with gold ingredients. Obsyc automatically accepts the same confirmation for both qualities. To reduce this risk, turn off **Auto-Max Batch Quantity per Round (5x)** and select **1 portion** in the game before starting.

> [!TIP]
> Looking for dishes that restore plenty of Strength for AFK fishing without using rare ingredients? Open the **Recipes** tab of the Cooking Recipe Workbench, turn on **In stock** and sort by Strength.

## Best-Value Cooking

**Best-Value Cooking** (`value_cook`) under **Add Task -> Fishing & Cooking** cooks one dish that is already at Perfect and picks the ingredient combinations whose sale price rounds in your favor.

A dish at Perfect sells for the total resale value of its ingredients plus 20%, rounded to a whole number. The 20% is the same for every combination. Only the rounding differs, and it depends on the last digit of the total resale value:

| Last digit of the total | Per portion | Example |
| --- | --- | --- |
| 3, 8 | gains 0.4 Dough | 14 + 14 = 28, plus 20% is 33.6, sells for 34 |
| 4, 9 | gains 0.2 Dough | 16 + 18 = 34, plus 20% is 40.8, sells for 41 |
| 0, 5 | no difference | 15 + 15 = 30, plus 20% is 36, sells for 36 |
| 1, 6 | loses 0.2 Dough | 14 + 17 = 31, plus 20% is 37.2, sells for 37 |
| 2, 7 | loses 0.4 Dough | 16 + 16 = 32, plus 20% is 38.4, sells for 38 |

1. In the game, open the recipe list at a stove and **select a dish at Perfect proficiency**, such as Catch of the Day Soup. From the lowest of the four proficiency levels to the highest, a dish sells for 1, 1.1, 1.15 and 1.2 times the total resale value of its ingredients. Below Perfect you do not get the best return, so the task asks you to raise the proficiency first and cooks nothing.
2. Add **Best-Value Cooking** to your current tab, change the options if you like, and click **Start Tasks**.
3. The task opens the ingredient lists of the slots on the right, reads how many of each usable ingredient you have, and writes its plan to the log. It then starts with the combination that gains the most. When one combination is done it moves on to the next, until no worthwhile combination is left, the portions are made, or the backpack is full. When no worthwhile combination is left, the log says how many portions a looser **Rounding gain** would still make.

When several fish dishes share the same fish, cook the ones that use the fewest white fish first. This order usually earns the most:

1. Fruit with a purple fish, such as Fruit-Crusted Baked Fish and Fruit-Infused Fish Stew.
2. A purple fish with any fish, such as Campfire-Grilled Fish.
3. Any two fish, such as Catch of the Day Soup.

The fruit allowed by default is Plum and Mango, and only a few purple fish gain 0.4 Dough with them. The other purple fish need another fish as their partner. Cooking Catch of the Day Soup first would use up the white fish they need, while white fish go together easily and can still be used at the end. The first two kinds have a slot that takes only purple fish, so set **Ingredient Quality Range** to Purple & Below.

| Option | Values | Description |
| --- | --- | --- |
| **Rounding gain** | `+0.4 only (default)`, `+0.2 and up`, `No loss (0 and up)` | How much a portion must gain to be cooked. Combinations that lose are never cooked |
| **Maximum portions** | 0–999, 0 by default | Stops after this many; 0 means no limit. Each round makes up to 5 |
| **Fruit Up To**, **Vegetables Up To**, **Fish & Seafood Up To**, **Flowers Up To** | See the steps below | How far down the steps each kind of ingredient may be used. The defaults are steps 1, 2, 1 and 1 |
| **Ingredient Quality Range** | `White Only (Default)`, `Blue & Below`, `Purple & Below`, `Gold & Below` | Uses only ingredients of this quality and below. A dish with a slot that takes only purple ingredients, such as Fruit-Infused Fish Stew, needs Purple & Below |
| **Star levels** | `1★ only`, `2★ & below (default)`, `Any stars` | Uses only ingredients up to this star level. Each level has its own resale value, so allowing more levels gives more combinations |
| **Keep of each ingredient** | 0–999, 0 by default | Leaves at least this many of every ingredient at each star level |
| **Plan only** | Off (default), On | Only reads your stock and writes the plan to the log; cooks nothing and uses no ingredients |

Ingredients are sorted into steps by how hard they are to come by, the hardest at the bottom. The task uses the step you pick and every step above it:

| Step | Fruit | Vegetables | Fish & seafood | Flowers |
| --- | --- | --- | --- | --- |
| 1 | Plum, Mango | Bamboo Shoot | Common lake and sea fish: all that can be caught on the home planets, seasonal ones included | Those the shop sells seeds for, such as Lily, Mooncycle Rose and Sunflower |
| 2 | Apple, Avocado, Cactus Fruit | Common crops, grain included: 10 kinds such as Tomato, Potato and Wheat, stunted and normal | Seafood from beachcombing on the home planets | Those of the permanent islets, such as Bellflower and Canna |
| 3 | Strawberry, Pineapple, Melon, stunted and normal | Mushrooms | Fish and seafood of the permanent islets | Bred blue, purple and gold flowers |
| 4 | Bred kinds: Dragon Fruit, Passion Fruit, and Strange, Plump and Dreamcrown fruit | Bred kinds: Garlic, and Strange, Plump and Dreamcrown vegetables | Fish and seafood of the Season of Snowfall | Winter Adonis (Season of Snowfall) |
| 5 | Blueberry (Season of Snowfall) | | | |

- When combinations gain the same, the upper steps are used first, and within a step the ingredient you have the most of.
- Some slots take nothing from the steps you allow, such as a slot that only takes Blueberry. Such a slot gets the uppermost step it takes, as the dish could not be cooked otherwise, and the log says so.
- Meat, Egg and Milk have no steps. They only go into slots that take nothing else, and they count at their shop price of 10 Dough each. Combinations that do not make up for it are not cooked, so a dish with one of them may not be cooked at all when its other ingredients are cheap.
- The limits on quality and stars still apply on top of this.
- The task chooses the ingredient of every slot. Filling the slots and the checks before each round are the same as in Auto-Cooking, see [Checks and Portions](#checks-and-portions) and [Chosen Ingredients](#chosen-ingredients).
- Every slot gets a different ingredient. With the same fish in two slots, the game may refill one of them with another fish for the next round, so one fish never goes into two slots, not even at two star levels. The only exception is a dish with several slots that take nothing but the same ingredient.
- When a combination needs a 2★ or 3★ ingredient and your bag also holds it at a lower star level (even if that count does not read), the slot is filled again every round, which takes a few seconds more: the game's own refill always takes the lowest star level first.
- An ingredient whose count does not read is left out at first. When the combinations it found are used up, the task looks through the lists once more and goes on with anything it missed.
- Only dishes on the recipe list are supported, not the ones made only in Free cooking.

## Shop Bulk Buy Ingredients

When stocking up on Meat, Egg, and Milk in the grocery shop before a batch cooking session, add `shop_bulk_buy` (**Shop Bulk Buy Ingredients**) from **Add Task -> Fishing & Cooking**:

1. Open the grocery shop screen (on the **Groceries** tab) in *Petit Planet*.
2. Expand the task options in Obsyc:
   - **Ingredients to Buy** (`ShopBuy_Items`): Check any combination of `Meat`, `Egg`, and `Milk` (all three selected by default).
   - **Loops Per Ingredient** (`ShopBuy_Loops`): Pick `5`, `10` (default), `20`, `30`, `50`, or `Custom Loop Count` (`1` to `999`). Each loop drags the quantity slider to maximum (10 units), confirms the purchase, and dismisses the *Item Obtained* overlay.
3. Every round strictly verifies the dialog header (*Purchase Item*), preview icon, exact item name, gold coin total bar, and max slider state before clicking Buy. If a non-grocery tab, forbidden keyword (such as recharge/exchange/insufficient funds), or unconfirmed settlement is detected, Obsyc cancels safely and aborts cleanly with an error status.

## Recipe discovery and hints

Choose **Recipe discovery and hints** under **Add Task**. Open the cooking screen and choose the display profile that matches your resolution and window mode. Keep the game in the foreground during automation.

- **Overlay only** shows appliance, ingredient and quality hints in the regular catalog and ingredient picker without clicking or consuming ingredients.
- **Unlock selected recipe** picks ingredients and attempts to cook the selected unmastered recipe once.
- **Unlock recipes in batches** scrolls through the regular catalog and clicks only unmastered cards.
- **Batch free cooking** starts in the regular catalog or free cooking. The first run scans recipes before checking inventory by category. The planner supports up to three slots. Use the regular catalog for four-slot recipes.

Automatic modes consume ingredients. Both the quality cap and permission to use purple or gold ingredients apply. Reserves apply to each star rating separately before available quantities of the same ingredient and quality are added together. A clearly blank quantity counts as one. Unreadable quantities are skipped. For fish slots without a quality requirement, white and blue fish take priority. Purple or gold fish are used within your settings only after confirming that no eligible lower-quality fish remain above the reserve. Every click on **Start Cooking** counts as an attempt, including submissions rejected by the appliance.

Free cooking reuses local records for each account. The initial scan records both mastered and pending recipes. Only confirmed pending dishes from the regular catalog are eligible. If a reward is collected without a confirmed unlock, the attempt stays recorded. Cooking continues once the free cooking screen returns with empty slots. Enable **Rescan before free cooking** after unlocking recipes manually or increasing your cooking level. Free-cooking exclusives rely on local history, so manually prepared dishes may repeat. An interrupted scan preserves the previous pending list. A completed scan allows retries for recipes confirmed as unmastered. Unverified recipes keep their duplicate protection. If the first page is unreadable, check the display profile and include the capture size and a screenshot with the UID hidden in your report.

## Scan Cooking Inventory (Refactored)

**Scan Cooking Inventory (Refactored)** in the **Experimental Tasks** group reads your ingredient inventory from the game into the current account's cooking record. The Inventory tab and the **In stock** filter of the Cooking Recipe Workbench use this record.

1. Open the recipe list or Free Cook at the stove and keep the game in the foreground.
2. Run the task, either from your task flow or with **Scan inventory** on the Inventory tab of the Cooking Recipe Workbench (this leaves your task list unchanged). It switches to Free Cook, selects **All** at the top of the category strip, and reads the whole ingredient list from top to bottom.
3. When it finishes, it saves the count for each ingredient and star rating, replacing the account's previous inventory. If no account is recognized, it writes to the only account there is (or to the default record when there is no account yet). With several accounts it is not certain whose inventory it is, and nothing is written.

When the task does not recognize an icon, it selects the stack, reads the name on the card beside the list, and takes the ingredient out of the tray again with the minus at the stack's top right. It never uses ingredients or cooks. If you stop the task at that very moment, one ingredient may stay in the tray; take it out by hand. Running **Sync Album** first improves recognition, so fewer stacks are selected: after a sync, the handbooks show which fish, shore creatures, crops and flowers this account has collected, and when an icon is not recognized at first, the scan compares it again only with collected ingredients of the same rarity. If only a part was read (for example only **Insects** the first time), nobody knows what else is collected, so all of them are compared as usual; for fish and shore creatures, read **Fish** and **Shore** in the same sync. With several accounts on this computer, this is done only for an account whose own Album was synced. Forage, milk, meat and eggs are not in the Album and are compared as usual. While scanning, the progress window beside the game shows how many stacks were read and how many were not, with small pictures of the unread ones. Each unread stack is written to the log, and its picture is saved in a folder named after the run time under `debug/cooking_inventory_scan/`. When an icon covers a count, the task reads it again after the scan, using the digit shapes it already read clearly in the same scan. A stack whose name or count still cannot be read, or that two neighboring pages read differently, is recorded as not fully read: the workbench Inventory tab marks its count with "?" and lists stacks whose ingredient was not recognized separately, and **In stock** and the portion estimates count them neither as available nor as none. The log says how many there were.

The task counts stacks by their position in the list and checks the row two neighboring pages share when it pages down, so two stacks that look alike are both counted and an overlapping stack is counted once. When it cannot confirm that it read the whole list (for example two neighboring pages do not line up, or the game does not respond and the list does not go on), it still writes what it read and marks the scan as not covering the whole list: ingredients it did not see keep their earlier counts, shown in grey italics on the Inventory tab with the time they were read. If the tray already holds ingredients, counts would be short, so the task stops; empty the tray and run it again. It also stops when it could not take out an ingredient it selected to read its name. If Free Cook closes, the task stops without writing anything.

This experimental task is rewritten on the new layered agent framework and does not affect **Recipe discovery and hints**.

## Scan Cooking Recipes (Refactored)

**Scan Cooking Recipes (Refactored)** in the **Experimental Tasks** group reads the unlock status and proficiency of every dish in the stove's recipe list into the current account's cooking record. The status labels and filters of the Cooking Recipe Workbench use this record.

1. Open the recipe list or Free Cook at the stove and keep the game in the foreground.
2. Run the task, either from your task flow or with **Sync cooking station** at the top of the Recipes tab of the Cooking Recipe Workbench (this leaves your task list unchanged). It returns to the recipe list, opens the Simple, Signature, Banquet and Secret tabs in turn, and from the top names each card from its dish picture. The proficiency comes from the bottom of each card: To master, Beginner, Proficient, Skilled or Perfect.
3. When it finishes, it records each dish it read as unlocked with its proficiency, along with your cooking level.

Dishes are named from the pictures on the cards, without selecting each one. In every tab it first selects one card to check the name. When it matches, the other cards are named from their pictures. When it does not, that tab falls back to selecting each card to read its name, and the log says so.

The task only views and selects recipes. It never cooks or explores. Cards locked by cooking level are not clicked. Dishes it did not read in a tab are recorded as locked only when the task read the tab from the top to the bottom of the list and the tab's collection count matches the dishes it read (the count leaves out dishes still to master, so it is not enough without reaching the bottom). The Secret tab shows no count, but it lists only the secret recipes you have learned. So once the task reads it to the end with every name read, the secret dishes it did not see are recorded as locked. When a card's proficiency is unclear, the recorded tier is kept. Cards it could not name are written to the log. When the list does not scroll before reaching its top or bottom, what was read in that tab is still recorded, and the rest is left as it was. If you stop the task or the recipe list closes, the task stops and nothing is written.

## Cooking from a Recipe List

With **Dishes** set to **Recipe list**, the task finds the dishes of the list in the recipe list and cooks them in turn. Open the cooking screen in the game first and leave it on the recipe list.

- **Recipe list**: open the dropdown to add dishes (typing a name filters it, if you like), enter the portions to the right of each dish, and use the arrows to change the order. New dishes default to 5 portions. Enter 0 to skip a dish. Enter `-1` or `inf`, or step down from 0, to display ∞ and cook until usable ingredients run out. A saved 0 from older plans appears as ∞. The task works out the rounds: each round makes up to 5, set on the quantity bar left of Start Cooking, and the last round is set to what is left, so 12 portions cook as 5, 5 and 2. The task finds these dishes in the recipe list and cooks them in turn (Free cooking dishes are cooked in Free cooking, see below). Dishes not learned yet or without enough ingredients for one portion are skipped, and at the end the log lists how many portions each dish got and why it stopped. Each dish can also choose ingredients for its slots, as described below. With an empty list, the selected dish is cooked. When the list has entries but none of them is a dish the task knows, it cooks nothing and says so in the log instead of cooking the selected dish.
- **Default star levels**: 1★ only, 2★ & below, or Any stars (default): which star levels the ingredients the list chooses use by default. An ingredient set under **Keep per ingredient** follows its own settings.
- **Keep per ingredient**: for one ingredient, how many of each star level to keep. It overrides Default star levels. 0 lets a level be used up; `inf` or `-1` shows ∞ and keeps all of it, so that level is never used. It holds for the recipe list and for the selected dish, see Keep per Ingredient below.

### Checks and Portions

These rules apply to the selected dish and to the dishes of a list alike:

- Before clicking Start Cooking, the button, the slot quality, the chosen ingredients and **Stop when today's proficiency is full** are all checked on the last frame. When the window lost focus or another input was sent after that check, it does not click the old position: it checks again first. When a frame cannot tell what a slot with a chosen ingredient holds, it looks at two more; when the slot holds another ingredient, or three frames cannot tell, it stops and saves a failure record (the whole frame, with each chosen slot's wanted ingredient, what it was taken for and the match scores).
- When the portions are set (in the list, or with **Cooking Limit** set to **By portions**) or the list chooses ingredients, each round counts the portions read off the quantity bar. On the last frame the bar must be readable and show from 1 up to the most the round may cook (the least of the portions left, the portions the chosen ingredients allow, and 5). When it cannot be read, it looks twice more and then stops instead of assuming the target. To set the quantity it clicks − or + as many times as the difference in one run, reads the count once after it, and makes up a shortfall with another run, at most 3 runs and 12 clicks in all.
- To fill the day's proficiency, turn on **Stop when today's proficiency is full** and set the portions to ∞ (for the selected dish, leave **Cooking Limit** unlimited). Start with 5 portions of a normal dish or 3 of a gold dish. Strange dishes and Miracle Feasts do not count toward proficiency. Cook one more portion at a time if needed. After 5 extra portions without detecting the daily limit, the assistant warns you and stops that dish. The limit for purple dishes is unknown. For a purple dish or an unreadable dish name, cook one at a time until the limit appears or ingredients run out. If the batch cannot be read or set, retry the same quantity once, then stop that dish. The list continues with the next dish. In a recipe list, a dish the cooking record already has at Perfect still gets up to 5 a round. With **Auto-Max Batch Quantity per Round** off, the quantity of each round stays as it is.
- Below the Proficient tier, the cooking screen has no quantity bar and each cook makes 1 portion. Only when two frames in a row show no quantity bar (no count bubble, no + and no bubble saying how many portions can be cooked) does the task cook and count 1 portion, without setting the quantity, so N portions take N rounds. When the dish reaches Proficient along the way and the bar appears, rounds go back to up to 5. When the cooking record puts the dish at Proficient or above but the screen shows no quantity bar, the task stops and reports that it did not complete.
- When Start Cooking gets no response, it clicks once more only if the screen stayed on the cooking screen without a focus change, every check passes again and the quantity is unchanged; it never changes ingredients or the quantity before that click. When it cannot tell whether the click started cooking (the window lost focus in between, say), the task stops without counting the round and the log asks you to check the ingredients used in your backpack.

Portions and reserves accept 0 to 999, `-1` or `inf`. For portions, ∞ means cook until usable stock runs out. For reserves, ∞ means keep everything. Invalid counts or star levels stop the task before it acts in the game. The log names the dish or ingredient.

Reaching the portions, running out of ingredients, today's proficiency being full, a full backpack, and stopping by the quality range or the chosen ingredients' rules all count as a normal end. When the quantity cannot be set or read, Start Cooking gets no response, the result page times out, the cooking screen closes, or it cannot tell whether cooking started, the task reports that it did not complete. The portions already cooked are still listed in the log and recorded, and the dish is not cooked again on its own.

The **Auto-Cook** tab of the Cooking Recipe Workbench lets you line up dishes and portions and start them with **Start cooking** (desktop client only). Its plan is used only when started from the tab. Run from your task flow, the task uses its own options. Both are edited with the same lists and offer the same settings: the recipe list (portions and chosen ingredients for each dish), ingredient quality, default star levels, skipping dishes whose proficiency is full today, and keep per ingredient. With an inventory record for the current account, both estimate from it how many portions each dish can make.

### Chosen Ingredients

On the tab, or in the task's **Recipe list**, each dish lists its ingredient slots below it, counted from the top of the right side of the cooking screen. For each slot you can check one or several ingredients that fit it in a dropdown (with a search box when there are many); slots left at **Game's choice** get the game's own choice. With an inventory record, the dropdown shows how many of each ingredient can be used within the range, most first.

 Before the first round, the task opens the slot, switches to the ingredient's own tab (shorter than All, which it falls back to when the tab does not show it), reads the stock of that ingredient at each star level within the quality range, takes out what the game placed with the − on its badge, and puts in enough for the round, fewest stars first. After each round the game puts the same ingredient back by itself, always the lowest star level in your bag first. So as long as the slot holds that lowest level and there is enough of it, the slot is normally not opened again; when it holds a higher level (the lower one is not allowed, or is to be kept), it is filled again every round, which takes a few seconds more. The slot icons are checked before every click of Start Cooking. If you request more than the chosen ingredient can supply, the task cooks as many portions as the available stock allows. This prevents the game from quietly substituting another ingredient. When one ingredient is chosen for several slots, each portion takes one from each of them, so the portions it allows are its stock divided by the number of those slots. When the ingredient is not in the list or the swap fails, the dish stops too.

With several ingredients checked for a slot, each round uses only one of them and never mixes them. Ingredients in the inventory record go first, lower quality before higher and then the larger stock; those the record does not have come last. When one falls short of a round, what is left of it is cooked first and the next round uses the next one, until all of them are used up. When slots share an ingredient, the inventory record is used to leave enough of it to the slot that has no other, and the other slots turn to something else. The combined usable stock limits the number of portions. When the record is incomplete, the task uses the quantities it can verify during selection. An ingredient that is not in the list is passed over, and after 5 in a row the ones the record does not have are not tried any more; scan the inventory first in that case. Ingredients above the quality range are not used, and each ingredient keeps its own reserve and star range. Dishes made only in Free cooking and Auto-Explore take the lowest quality and fewest stars among the checked ones.

When several slots accept the same set of ingredients, choose **Same as previous** in a later slot to follow the preceding matching slot. Changes carry over when you reopen the plan. Make a manual choice or select the automatic option to unlink that slot.

### Ingredient Groups

When you keep checking the same ingredients, make them a group. Choose **Ingredient groups** at the top of the Auto-Cook or Auto-Explore tab:

- **My groups**: give a new group a name (up to 24 characters), search for ingredients and click them to add them, or add everything found at once. Groups can be edited, copied and deleted, up to 50 of them.
- **Built in**: Any Fish, Freshwater Fish, Sea Fish, Any Seafood, Crabs, Shrimps, Shellfish, Any Vegetable, Any Fruit, Any Grain and Flowers. Their ingredients follow from the ingredient tags. They cannot be changed, but **Copy and edit** makes a group of your own from one.
- **Star limit**: each ingredient of a group can be set to 1★ only, 2★ and below, or 3★ and below. A limit replaces Default star levels for that ingredient; without one Default star levels counts. When it is also set under Keep per ingredient, both apply; if that leaves a slot with none of its chosen ingredients, the dish is skipped and the slot is named. Ingredients without star levels have no limit to set.

In each slot's ingredient dropdown the groups come first, with how many of their ingredients fit the slot and how many units can be used in all; a group with nothing that fits is not listed. Groups and single ingredients can be checked together, and an ingredient that comes up more than once goes by its loosest star limit. One group can serve any number of dishes and slots, and changing it changes all of them. Before a group in use is deleted, the workbench says how many dishes use it; their slots then go on with the other ingredients checked, or get the game's choice when there are none.

Groups are saved in `config/cuisine/ingredient_groups.json` in the application data folder, shared by the desktop client and the LAN web page and by every account. The **Recipe list** option of the task can use them too. When the task cannot read this file and the plan uses a group of your own, it cooks nothing and says so in the log.

The Default star levels setting (1★ only, 2★ & below, Any stars) affects only two things: the servings estimated from the stock, and the stock read and the stacks used for a chosen ingredient. An ingredient set under **Keep per ingredient** follows its own settings for both. Slots filled by the game are not limited by it. The estimate also leaves out ingredients above the Ingredient quality setting.

### Keep per Ingredient

**Default star levels** covers every chosen ingredient; **Keep per ingredient** sets single ingredients apart, and what you set there wins. Each ingredient has a row with how many 1★, 2★ and 3★ to keep at least after cooking (a single number for an ingredient without star levels): 0 lets that level be used up, and `inf` or `-1` shows ∞ and keeps all of it, so that level is never used. To save only the 3★ ones, enter `inf` for 3★ and leave 1★ and 2★ at 0. In a new row, the levels Default star levels leaves out already show ∞; enter a count to allow one for this ingredient. Until you change an ∞ in the row, its star levels keep following Default star levels. Every level can be set to ∞. Press the down arrow at 0 to keep everything, or the up arrow at ∞ to return to 0. On the tab or in the task's **Keep per ingredient**, choose **Add an ingredient to keep** from the ingredients the dishes of the list can use and enter the counts per star level.

If a slot accepts fish, **All fish** appears first in the reserve picker. It sets a minimum for each species at each star level. The larger of this and the individual minimum applies, with ∞ taking priority. For example, keeping 10 of all 1★ fish and 1 of the 1★ tilapia still keeps 10 of the 1★ tilapia. **All fish** sets quantities only. An individual species can still use levels outside the default range.

In a slot with that ingredient chosen, the task reads the stock of each of its stacks and counts each star level on its own: a level within the star range may give its stock less its reserve, never below 0, and the stacks of that level outside the quality range count toward its stock; a level outside the star range gives none. The ingredient may give the sum over its levels. It fills from the fewest stars up and never goes past the reserve of a level. The task makes at most as many portions as remain available after reserves. If it cannot read a stack needed to check a reserve, it skips the dish. With ∞ it cooks until only the reserves remain. When one ingredient is chosen for several slots, what may be used is split between them, and together they never go past the reserve. Stacks of an ingredient with star levels that show no stars in the list are not used while it has a star range of its own or a reserve on a star level, because their level cannot be told. A slot the plan leaves to the game is looked at before the first round when it can take an ingredient with a reserve, on the cooking screen without opening it. If it shows that ingredient, the task takes the slot over and refills it under the rules above. If it shows another ingredient, the dish is held to that ingredient's count in the inventory record, so the game never runs short of it and quietly makes it up with one kept back; without a count in the record the slot is taken over to read the list. If the slot cannot be told, the dish is not cooked. Other slots that could take the same ingredient count toward the portions too, and when the record is not sure how many there are, the slot is taken over to read the list as well. The slots are read once more before every click of Start Cooking, and the dish stops when one shows an ingredient that is kept back. A slot still shows one ingredient after the game made one up, so holding the dish this way relies on the record: cooking elsewhere since the inventory scan leaves it too high.

When the selected dish is cooked (no recipe list, or an empty one), the game fills every slot and the task does not change the ingredients. If the dish can take an ingredient that is kept back, the task makes 1 portion a round, reads the slots before every click of Start Cooking and stops when one shows that ingredient. To go on beyond the reserve, use a recipe list.

After each round the task takes what each slot used off the account's inventory record. A chosen slot filled from one stack comes off that stack's star level; anything else comes off the lowest levels first. A slot that cannot be told, or a round whose batch did not read, is left out and said in the log. With several accounts on this computer and the UID at the bottom right of the game not read, it is not certain whose game it is, so the ingredients used and the dishes learned are written to no account at first. Once the UID is read, all of it is written to that account; if it is not read before the task ends, nothing is written, the log says so, and you can scan the inventory again. When a portion was started and its end not seen (the task was stopped, or the wait for the result ran out), the record is no longer sure of the ingredients it may have used, until the next inventory scan or the next time their list is read.

Each row of the editor shows the stock of each star level and how many can still be used, worked out as you edit from the row's counts and ∞ and the counts read into the current account's inventory record; without an inventory record it shows **No inventory record** and estimates nothing. When a level keeps more than its stock, or nothing is left to use, the row turns red and says that a dish with this ingredient chosen will stop. The stock estimate takes the reserve off by the same rule.

A reserve saved in the old format (one number for every star level together) still reads: the agent keeps it as before, and the editor marks the row **Old format** with the total. Changing anything in the row switches it to per star level, and the total is not split between the levels for you. When the task's **Keep per ingredient** cannot be read, the task cooks nothing and says so in the log.

### Free cooking dishes

The assorted dishes are in no recipe list and have no batch bar, so the task cooks them in Free cooking: one portion a cook, as many cooks as the portions, and with ∞ until the ingredients in range can no longer fill the tray. Ingredients are chosen as for Auto-Explore: the tray is emptied first, and each slot takes the stack in stock with the lowest quality and the fewest stars (within the ingredient quality and star ranges, the chosen ingredients and the reserve; from the inventory record when it is a scan of the whole list, without paging through the list first, except for ingredients with units to keep; from the counts on the screen only when the record cannot fill the dish or is not a whole-list scan; a set that could make another dish is not used). The task then switches to the dish's tool, checks the tray, the tool and Start Cooking, and cooks. After the cutscene it taps through the proficiency page and the like, and on the reward page it tells the dish by its picture: only the dish's own picture counts as one portion, and the ingredients used are taken off the inventory record. If the game had not learned the dish after all, it says the dish was made for the first time; that counts as a portion too, and the dish goes into the handbook collection.

A dish the handbook collection does not have is skipped as not explored (see the next section). When the cooking record keeps no handbook collection yet (**Sync Collection** was never run), it is not known whether the dish was explored, so it is cooked as usual and the result pages decide. **Stop when today's proficiency is full** reads only the notice in the recipe list and does not apply to these dishes.

Running short of ingredients partway is a normal end. When the game says an ingredient does not fit the tool, or the high-quality confirmation does not let the cook through, the dish is skipped and the next one goes on. When the reward page shows another dish, or the dish cannot be told, the task stops and reports that it did not finish; that portion is not taken off the inventory record, so please check your backpack.

### Explore dishes the game has not learned

Auto-Cook only cooks dishes the game has learned: a dish on the list the game has not learned yet (selecting it in the game shows the explore button instead of Start Cooking, and the workbench shows Locked or To master) is skipped, and the reason is given at the end. When you add such a dish on the tab, or with **+ Auto-Cook** at the bottom right of a card on the Recipes tab, and the cooking record says it is not learned (for a Free cooking dish: not collected in the handbook), a dialog says it needs exploring first and offers **Auto-Explore only** or **Add to Auto-Cook too** (a dish already on the explore list offers only **Add to Auto-Cook**). The task's recipe list adds it as usual and marks it as skipped. An old explore-only entry (0 portions) left in the task options by an earlier version no longer runs: the editor and the task summary leave it out, and the task names it in the log and drops it; with only such entries it cooks nothing, and does not cook the selected dish instead. A dish on the list that is not learned is marked as skipped, and the tab offers **+ Auto-Explore** next to it.

Exploring is started from the Auto-Explore tab (see the next section), and each dish is handled like this. The task first checks the current account's records, for what it can tell without the game:

- The cooking record has the dish as learned: nothing is explored.
- A slot needs a quality beyond Ingredient quality, or the inventory record has no usable ingredient for a slot (counting the quality, the star range and the reserve; only a scan of the whole list with no stack left unread counts here): the dish is skipped with the reason, without opening the recipe list.

Then the task looks the dish up in the recipe list. The game sorts To master dishes at the bottom of a category, with only learned dishes short of ingredients below them, so it first looks through the To master cards from the bottom up, and then from the top if that misses:

- It already shows Start Cooking, or the button for missing ingredients: the game knows it, so it is recorded in the cooking record and nothing extra is cooked.
- It shows the explore button: the task clicks it to open the dish's own explore page (its ingredient list sits lower than in Free cooking, the right side is the same, and the page makes only this dish). The task empties the tray. For each slot it takes the candidate in stock with the lowest quality and the fewest stars (within Ingredient quality and Default star levels, or an ingredient's own settings; a slot with a chosen ingredient uses only that one; an ingredient with a reserve gives, star level by star level, only what it has beyond it; with an inventory record from a whole-list scan the units are chosen from the record without paging through the list first (except when a candidate ingredient has units to keep: the record may be ahead of the bag, so the counts on the screen are read first, to leave the kept ones alone), and when the list lacks one of them the tray is emptied and the list on the screen is read to choose again), switches to the dish's cooking tool, checks the tray, the tool and Start Cooking, and cooks once. Only when a result page names the dish, as explored or as made for the first time, is it recorded as learned in the current account's cooking record. When the result pages were missed, the dish also counts as explored if the recipe list shows Start Cooking for it afterwards. Like any cook, a successful one spends the ingredients and gives the dish: the ingredients it used are taken off the inventory record, the dish is recorded at the Beginner proficiency, and when the cooking record keeps the handbook collection, the dish is marked as collected there too. A failed attempt spends nothing and leaves the inventory record as it was.
- It is not in the recipe list (its cooking level is not reached, or the secret recipe is not obtained yet): it is skipped and nothing is spent.

In these cases the dish is skipped, the tray is emptied first, and the summary says why: a slot has no usable ingredient within the ranges; in Free cooking, for an assorted dish, the ingredients it could put together might also make another dish; the game says an ingredient cannot go into that tool. Once Start Cooking has been clicked without a confirmed result, the dish is not cooked a second time. When no result page is recognized a few seconds after Start Cooking on an explore page, the attempt counts as failed: the task clicks an empty spot to close the notice and reports an error asking you to check the dish's recipe data (with correct data this rarely happens).

### The Auto-Explore tab

To explore several dishes in one go, use the **Auto-Explore** tab of the Cooking Recipe Workbench (desktop client only). It is not in the task list of the task flow; you start it from the tab.

- Adding dishes: search or open the dropdown in the tab. It lists only dishes the game has not learned yet (Locked or To master), each cooked on its own explore page, plus Free cooking dishes (the assorted ones) not collected in the handbook yet. You can also turn on **Explorable** in the filters of the Recipes tab and use the button above the results to add every dish shown. To add one dish, click **+ Auto-Cook** at the bottom right of its card and choose **Auto-Explore only** in the dialog (Free cooking dishes too). The list holds at most 30 dishes, and dishes already on it are skipped.
- Settings: Ingredient quality (gold and below by default on this tab), Default star levels, chosen ingredients for slots, and Keep per ingredient work as on the Auto-Cook tab. Each dish is cooked once to explore it, so there are no portions and no skipping when today's proficiency is full.
- Starting: open the cooking screen in the game first, then click **Start exploring**. It starts the same task as the Auto-Cook tab, and each dish is handled as in the section above: the records come first and a dish that cannot be made is skipped with the reason; otherwise it is found in the recipe list from the bottom up and cooked once on its explore page (assorted dishes go straight to Free cooking).

When the cooking record keeps no handbook collection yet (**Sync Collection** was never run), it is not known whether an assorted dish is collected, and a success could not be written down, so assorted dishes are not explorable and are skipped on the list; sync on the workbench first. A Free cooking dish is not in the recipe list, so the task cooks one portion in Free cooking straight away. It counts as explored only when a result page names it as explored or made for the first time, and is then added to the handbook collection in the cooking record (unless the record keeps no handbook collection yet). Without such a page, but with the dish's picture on the reward page, the game already knew the dish: it is added to the handbook collection as well, the ingredients are taken off the inventory record, and it is not explored again. With neither, it is recorded as not explored, and the inventory record is no longer sure of the ingredients it may have used. Miracle Feast and Mysterious dishes cannot be explored this way.

When exploring ends (also when it is stopped or fails), the workbench reads the cooking record again, so the recipes show what was explored, and dishes the record now has as learned (for a Free cooking dish, collected in the handbook) leave the explore list.

The list is saved on this computer apart from the Auto-Cook plan.

## Deciding what to keep after cooking

On Windows, open **Cooking → Dish sales**. Open the sell screen at Glenn's Goods with nothing selected. Click **Scan dishes** and keep the game in front. The scan filters to Food and temporarily selects items to read details. It clears these selections before scrolling to the next page.

Each row represents one stack. Expand it to adjust quantities at each price. Non-dishes and unverified stacks are skipped. For example, if two servings each restore 70 Strength and sell for 31 and 53 Dough, a threshold of 2 keeps the cheaper serving.

- **Strength / Dough** keeps servings at or above the threshold, using the unrounded ratio.
- **Reserve** counts protected and manually retained servings first, then keeps the highest ratios until the target is met. Whole servings can put you over the target.
- Protect buffs or perfect dishes, or edit sale quantities per price. Edits override the policy until reset.

**Select for sale** rechecks the target stacks and selects individual servings. Review the selection and confirm the sale yourself. The tool never sells or eats anything. Check for remaining selections after a stop or error. Rescan after changing accounts, inventory or sort order.
