# Planning Workbenches

The **Petit Planet · Quick Assist** panel on the right provides eight handbook workbenches for flowers, crops, cooking, Neighbors, creatures, furniture, outfits, and Starsea exploration. The expanded sidebar has a two-row, four-column launcher; when the sidebar is collapsed, use the **Petit Planet Handbooks** menu in the top bar. On Neighbor, crop, creature, furniture, outfit and Starsea cards, a bright icon means met, planted, collected or visited and a grey one means not yet; click the icon to switch (the checkmark in the card's top right corner is gone).

Handbook data and planning calculations work offline without a connected game window. Item icons reuse the existing icon cache; uncached icons may require a network connection, and unavailable images fall back to text or a symbol while the data remains readable. Switch between grid and list cards and click a card for its detail view. Press `Escape` in a detail view to return to the list, then press it again to close the workbench. Related entries can open the matching detail in another workbench, with only one workbench visible at a time.

## Crop & Compost Workbench

[Crop & Compost Workbench](crops.md): crop index, formations and Radiant Kings, compost N-P-K and the fertilizer timer, and market profit.

## Flower Hybrid Workbench

[Flower Hybrid Workbench](flowers.md): flower index, the dual-constraint layout solver, [hair dye](flowers.md#hair-dye), and [scanning stock and placing flowers](flowers.md#scanning-stock-and-placing-flowers).

## Cooking Recipe Workbench

[Cooking Recipe Workbench](recipes.md): recipes and their status, efficiency and profit, and the **Inventory**, **Auto-Cook** and **Auto-Explore** tabs.

## Neighbor Handbook

[Neighbor Handbook](neighbors.md): profiles, gift preferences and gift tag lists, **Scan preferences**, and [gift ideas](neighbors.md#gift-ideas).

## Creature Handbook

[Creature Handbook](creatures.md): condition search and the **Game Album** view, **Planner & Compare**, and **Sync Album**.

## Furniture and Outfits

[Furniture and Outfits](furniture-and-outfits.md): both handbooks, the **Wishlist**, **Materials** and **Auto-Craft** tabs, **Sync Album**, and **Scan Backpack**.

## Starsea Exploration

[Starsea Exploration](starsea.md): the star map, bountiful chests, and islet details.

## Local Progress & Save Warnings

The marks in the handbooks are kept for each game account in `config/marks/CN/<UID>.json`, and the desktop client and the LAN web page share them; before a game account is recognized they are in `default.json`, which the first account takes over. Marks from earlier versions were shared by all accounts. If only one account is known, they are added to it. If there are several, the handbook pages ask which account they belong to and show how many marks will be added; nothing is written until you click **Add to This Account**, and the pages then show that account. Each account takes the marks of a handbook once, so a mark you have removed does not come back from another device. **Do Not Ask Again** does not delete the earlier marks. Cooking collection marks and the cooking inventory are kept per account as well, in the cooking record (see [Cooking Recipe Workbench](recipes.md)). The current client or browser stores flower stock, the simulation slider limit and layout settings locally, and these do not sync between devices. Continuing with the same client profile or browser origin preserves access to the existing records. Clearing site data or changing profiles or devices may make them unavailable. Normal updates retain the existing keys and the legacy recipe and flower ID migrations.

| Local storage key | Contents |
| --- | --- |
| `obsyc-cuisine-owned-v1` | Cooking collection marks from earlier versions, read only to move them into the account record |
| `obsyc-cuisine-owned-migrated-v1` | The account that the marks on this device were moved into |
| `obsyc-creature-owned-v1`, `obsyc-crop-owned-v1`, `obsyc-flower-owned-v1`, `obsyc-furniture-owned-v1`, `obsyc-clothing-owned-v1`, `obsyc-neighbor-met-v1`, `obsyc-starsea-visited-v1`, `obsyc-starsea-chest-v1`, `obsyc-creature-from-bag-v1` | Marks from earlier versions, shared by all accounts. Once they were added to an account they are neither updated nor deleted |
| `obsyc-marks-for-accounts-v1` | Whether the marks from earlier versions on this device were added to an account, or you chose not to be asked again |
| `obsyc-flower-max-count-v1` | Layout plant-limit preference |
| `obsyc-flower-solver-seconds-v1` | Maximum solve time in seconds across flower families |
| `obsyc-flower-ledger-v1` | Parent reservations, planted counts and picking reminders |
| `obsyc-flower-journal-v1` | Optional observations and layouts |
| `obsyc-flower-inventory-v1` | Flower stock shared by the flower cards and the solver |
| `obsyc-flower-plan-v1` | Selected flower family, target colors, priorities and terrain |
| `obsyc-crop-meta-v1` | Planting level and Dream King pity counters |
| `obsyc-craft-queue-v1` | Furniture **Auto-Craft** queue, how much was ever taken off it, and how much of that for the latest run |
| `obsyc-craft-run-v1` | Which **Auto-Craft** run was started last, and how much was taken off the queue before it |

When a record that is kept for each account is still being read, cannot be read or could not be saved, a line under the page header says which one. As long as it is not known what is collected, the number is **?**, and the icons are pale and cannot be clicked.

If saving fails, the page says so. A mark that could not be saved is taken back. What is stored locally remains visible but may not survive closing or refreshing: check that local storage is allowed in the client or browser, and do not take what you still see for saved.
