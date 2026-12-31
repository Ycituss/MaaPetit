/**
 * What an account has, and how sure that is: how to ask for it.
 *
 * The host decides what a scan, a typed number and a use make of the numbers (`obsyc-account/src/backpack/inventory.rs`) and tells
 * the result as `HostInventory`. The pages have it as `Inventory`, which does not show the numbers: a page that adds them up
 * itself takes what nobody saw for none, and says something else than the page beside it. They ask the functions here.
 *
 * `records/flowerInventory` counts something else: how many plants of each colour of a flower the player can set out, buds and plants
 * together, on this device for all accounts. A flower may be in both, so nobody adds the two up, and neither changes the other.
 */
import { cookingItems } from '@/catalog/handbookCooking';
import { getMaterialById } from '@/catalog/materialPrices';
import { homeTab, type BackpackSectionId } from '@/catalog/backpackTabs';
import { ownVersionId } from '@/catalog/neighborVersion';

/** What is known of one star level, or of a thing without levels */
export interface HostLevel {
  /** Surely there */
  count: number;
  /** And no more than that, as far as the scans and what was typed in can tell */
  sure: boolean;
  /** How many there were before the last scan, which could not tell; null when nobody could read that */
  old?: number | null;
  /** A stack was seen whose number nobody could read */
  unread?: true;
  /** A stack at the stove that nobody recognized may be this, or more of it */
  maybe?: true;
  /** When the number, or the old one, was read or typed in, or the stack seen */
  at?: string;
  typed?: true;
}

export interface HostItem {
  /** One for each star level, the lowest first; one for a thing without */
  levels: HostLevel[];
  /** A stack of it was seen whose stars nobody could read: there may be more at any level */
  starless?: true;
  /** Of what nobody could count some was given away since: nobody knows whether there still is any */
  given?: true;
}

/** A stack that was seen and not read. Its number is neither 0 nor in stock */
export interface UnreadStack {
  /** Its quality by the colour behind it: 0 white, 1 blue, 2 purple, 3 gold; null where a cell was missed altogether */
  rank: 0 | 1 | 2 | 3 | null;
  /** 0 when no stars were seen */
  stars: number;
  count: number | null;
  /** The name on its card, of a thing no list of ours has */
  name?: string;
}

/** The last scan of one tab, or of the ingredients wherever they were seen */
export interface LastScan {
  at: string | null;
  /** Cells that nobody recognized: with any, what the scan did not show may still be there */
  unknown: number;
  /** The list was not seen from its top to its end; missing where it was */
  whole?: false;
  /** Kinds of things that are there, and those of them whose number is not certain */
  found: number;
  unread: number;
  /** Kinds of things with only an old number */
  old: number;
}

/** Everything there is, the ingredients of the kitchen included, wherever they were seen. How many there are of a thing is asked for below */
export interface Inventory {
  /** The stacks at the stove that nobody recognized, and how many were seen and not read in all */
  unrecognized: UnreadStack[];
  unread_stacks: number;
  /** The last scan of every ingredient left nothing open */
  complete: boolean;
  /** How the ingredients were changed last, and when */
  source: 'scan' | 'manual';
  updated_at: string | null;
  /** The tabs that were ever scanned */
  looks: Partial<Record<BackpackSectionId | 'ingredients', LastScan>>;
  /** What is recorded and could not be read: nobody knows what there is of it, and to the pages it is as if nobody had ever looked */
  unreadable: readonly (BackpackSectionId | 'ingredients')[];
}

/** All that the host tells. Only this file reads it, and the tests write it. A material that is in neither table is not there, and neither is a piece of furniture or an outfit after a look at all of its tab (`isNone`) */
export interface HostInventory extends Inventory {
  items: Record<string, HostItem>;
  /** What may be there although nothing says so: its star levels, 0 for a material without */
  unknown: Record<string, number[]>;
}

const hosts = (inventory: Inventory | null) => inventory as HostInventory | null;

/** Numbers typed in for one thing, one for each star level: null is a level that was not touched. Null instead of all forgets what is recorded of it; to say that there is none, see `noneOf` */
export type EnteredCounts = (number | null)[] | null;

const sum = (values: readonly number[]): number => values.reduce((total, value) => total + value, 0);

/** How many star levels are counted apart: three for a fish or something from the shore, one for everything else. Of insects, which nobody eats, the backpack counts all levels together */
export function starSlots(id: string): number {
  const material = getMaterialById(Number(id));
  return material?.cookingTags?.length && material.sellPrices.length === 3 ? 3 : 1;
}

/** Something to cook with. The host goes by the same table (`is_ingredient` in `obsyc-account/src/materials.rs`) */
const isIngredient = (id: string): boolean => id in cookingItems || Boolean(getMaterialById(Number(id))?.cookingTags?.length);

/** To type in that there is none of a thing */
export const noneOf = (id: string): number[] => Array.from({ length: starSlots(id) }, () => 0);

/** Nothing is recorded of this star level of a thing (0 without levels), and that is because there is none */
function isNone(inventory: HostInventory | null, id: string, star: number): boolean {
  if (!inventory) return false;
  if (getMaterialById(Number(id))) return !inventory.unknown[id]?.includes(star);
  // The host only speaks of what is in the table of materials. The one ingredient that is not (杏鲍菇) is not there when no other can be
  if (id in cookingItems) return inventory.complete;
  // Furniture and outfits are all on one tab. Of anything else, like the material of an event, nobody can say where it would be
  const tab = homeTab(id);
  return tab !== null && scannedWhole(inventory, tab) && !mayBeListedAsOwn(inventory, id);
}

/** Up to v0.3.0-beta.5 a scan took the version of an outfit for neighbors for the player's own, and such a record is as good as any: where the own one is listed, some may be the other */
function mayBeListedAsOwn(inventory: HostInventory, id: string): boolean {
  const own = ownVersionId(id);
  return own !== null && own in inventory.items;
}

/** A thing by its star levels, also one that nothing is recorded of */
function itemOf(inventory: Inventory | null, id: string): HostItem {
  const told = hosts(inventory);
  const item = told?.items[id];
  if (item) return item;
  const slots = starSlots(id);
  return { levels: Array.from({ length: slots }, (_, index) => ({ count: 0, sure: isNone(told, id, slots > 1 ? index + 1 : 0) })) };
}

/** The things of which anything is recorded: a number, an old one, or a stack that nobody could read */
export const recordedIds = (inventory: Inventory | null): string[] => Object.keys(hosts(inventory)?.items ?? {});

/** The numbers together are all there is of it */
const isCertain = ({ levels, starless }: HostItem): boolean => !starless && levels.every(({ sure }) => sure);

const totalOf = ({ levels }: HostItem): number => sum(levels.map(({ count }) => count));

/** The ingredients among them, for the kitchen */
export const recordedIngredients = (inventory: Inventory | null): string[] => recordedIds(inventory).filter(isIngredient);

/** Of how many ingredients some are surely there */
export const ingredientsThere = (inventory: Inventory | null): number => recordedIngredients(inventory).filter((id) => totalOf(itemOf(inventory, id)) > 0).length;

/** Anybody ever looked at the ingredients, or typed one in. Else a page has something else to say than that there are none */
export const knowsIngredients = (inventory: Inventory): boolean => inventory.updated_at !== null || recordedIngredients(inventory).length > 0;

/** Something is recorded of the ingredients and cannot be read, though the rest of the backpack can: nobody knows whether there are any */
export const ingredientsDamaged = ({ unreadable }: Inventory): boolean => unreadable.includes('ingredients');

/**
 * `known` are surely there, `possible` counts whatever was not seen or not read as there: Infinity without a limit. The
 * same twice is a known number. What `known` is enough for is enough, what `possible` is not enough for is not, and
 * nobody knows about the rest: 0 `known` does not say that there is none, 0 `possible` does. Both are as of the last look at it, with
 * what was typed in and given away since: of a piece crafted or bought after that nobody tells the record
 */
export interface HeldCount {
  known: number;
  possible: number;
}

export function heldCount(inventory: Inventory | null, id: string): HeldCount {
  const item = itemOf(inventory, id);
  const known = totalOf(item);
  // Something that is there, with a number nobody could read, is there at least once, as long as none of it was given away
  const seen = !item.given && (item.starless || item.levels.some(({ unread }) => unread));
  return { known: known || (seen ? 1 : 0), possible: isCertain(item) ? known : Infinity };
}

/** How many there are when nobody has to doubt it, 0 where there is surely none; null when nobody can say */
export const certainCount = ({ known, possible }: HeldCount): number | null => (known === possible ? known : null);

/**
 * As `heldCount`, for what a dish takes. Only what was counted is `known`, not a stack whose number nobody could read. And a
 * stack at the stove that nobody recognized may be more of an ingredient, although some of it was counted (review of #1408):
 * elsewhere that would hide a number that was read behind a stack of the same colour
 */
export function heldForDish(inventory: Inventory | null, id: string): HeldCount {
  const item = itemOf(inventory, id);
  return { known: totalOf(item), possible: item.levels.some(({ maybe }) => maybe) ? Infinity : heldCount(inventory, id).possible };
}

/** The numbers of an ingredient's star levels, the lowest first, and whether nothing is open about each: then a 0 says that there is none */
export function countedLevels(inventory: Inventory | null, id: string): { count: number; settled: boolean }[] {
  const { levels, starless } = itemOf(inventory, id);
  return levels.map(({ count, sure, maybe }) => ({ count, settled: sure && !maybe && !starless }));
}

/** What to put into the fields to be typed over, one for each star level: null where nobody knows */
export function knownCounts(inventory: Inventory | null, id: string): (number | null)[] {
  const { levels, starless } = itemOf(inventory, id);
  return levels.map(({ count, sure }) => (count || (sure && !starless) ? count : null));
}

/** What a card says of one star level */
export type ShownLevel =
  /** So many are there; `more`: and a stack whose number nobody could read */
  | { is: 'counted'; count: number; more: boolean }
  /** A stack is there whose number nobody could read */
  | { is: 'unread' }
  /** The last scan could not tell. So many there were before it; null when nobody could read that either */
  | { is: 'old'; count: number | null; at?: string }
  /** Nobody knows */
  | { is: 'open' }
  /** There is none */
  | { is: 'none' };

/** A thing as its card shows it, and as its number is typed over */
export interface ShownItem {
  /** One for each star level, the lowest first; one for a thing without */
  levels: ShownLevel[];
  /** A stack was seen whose stars nobody could read */
  starless: boolean;
  /** Surely there, the star levels together */
  total: number;
  /** For the fields, see `knownCounts` */
  counts: (number | null)[];
  /** Beside an empty field: how many there were before the last scan, 0 when that says nothing */
  hints: number[];
}

function shownLevel({ count, sure, old, unread, at }: HostLevel): ShownLevel {
  if (count > 0) return { is: 'counted', count, more: unread === true };
  if (unread) return { is: 'unread' };
  if (old !== undefined) return { is: 'old', count: old, at };
  return { is: sure ? 'none' : 'open' };
}

export function shownItem(inventory: Inventory | null, id: string): ShownItem {
  const item = itemOf(inventory, id);
  return {
    levels: item.levels.map(shownLevel), starless: item.starless === true, total: totalOf(item),
    counts: knownCounts(inventory, id), hints: item.levels.map(({ old }) => old ?? 0),
  };
}

/** There, or perhaps there: with a number, with an old one, or seen without one */
export const isStocked = ({ levels, starless }: Pick<ShownItem, 'levels' | 'starless'>): boolean =>
  starless || levels.some(({ is }) => is !== 'open' && is !== 'none');

/** How many of a thing there are and since when that is known; `old` is a number from before the last scan */
export interface Entry {
  /** null when it is there, but not how many */
  count: number | null;
  /** Of several star levels the time of the one read first: no part of the count is older */
  at: string | null;
  old: boolean;
  /** Typed in, not read by a scan */
  typed?: true;
}

function since(levels: readonly HostLevel[]): Pick<Entry, 'at' | 'typed'> {
  const { at = null, typed } = levels.reduce((first, level) => ((level.at ?? '') < (first.at ?? '') ? level : first));
  return { at, ...(typed && { typed }) };
}

/** One thing in the backpack or among the ingredients; null when there is none, or nobody knows */
export function entryOf(inventory: Inventory | null, id: string): Entry | null {
  const item = hosts(inventory)?.items[id];
  if (!item) return null;
  const there = item.levels.filter(({ count, unread }) => count > 0 || unread);
  if (there.length || item.starless) {
    return { count: isCertain(item) ? sum(there.map(({ count }) => count)) : null, old: false, ...since(there.length ? there : item.levels) };
  }
  const old = item.levels.flatMap((level) => (level.old === undefined ? [] : [level]));
  if (!old.length) return null;
  return { count: old.some((level) => level.old === null) ? null : sum(old.map((level) => level.old ?? 0)), old: true, ...since(old) };
}

/** The last look at some ingredient left something open, or there are stacks that nobody could read: more may be there than is known */
export const hasGaps = ({ complete, unread_stacks: stacks }: Inventory): boolean => !complete || stacks > 0;

/** When the oldest of the old numbers of an ingredient was read; null without any */
export function oldestNumber(inventory: Inventory): string | null {
  const times = recordedIngredients(inventory).flatMap((id) => itemOf(inventory, id).levels.flatMap(({ old, at }) => (old === undefined ? [] : [at ?? ''])));
  return times.sort()[0] ?? null;
}

/** Any tab of the backpack was scanned. The ingredients may be known from the stove alone */
export const everScanned = ({ looks }: Inventory): boolean => Object.keys(looks).some((place) => place !== 'ingredients');

/** The tab was scanned and nothing stayed open: what it did not show is not there */
export const scannedWhole = (inventory: Inventory | null, tab: BackpackSectionId): boolean => {
  const look = inventory?.looks[tab];
  return look?.unknown === 0 && look.whole !== false;
};

/** The inventory with numbers just typed in, as it is shown until the host has saved them. What is left when one is taken out only the host can say */
export function withTyped(before: Inventory, changes: Readonly<Record<string, EnteredCounts>>): Inventory {
  const inventory = before as HostInventory;
  const { ...items } = inventory.items;
  const { ...unknown } = inventory.unknown;
  for (const [id, entered] of Object.entries(changes)) {
    const { levels, ...seen } = itemOf(inventory, id);
    delete items[id];
    delete unknown[id];
    if (!entered) continue;
    const kept = (index: number): HostLevel => levels[index] ?? { count: 0, sure: false };
    items[id] = {
      levels: entered.map((count, index) => (count === null ? kept(index) : { count, sure: true, typed: true })),
      ...(entered.includes(null) && seen),
    };
  }
  const typed: HostInventory = { ...inventory, items, unknown };
  return Object.keys(changes).some(isIngredient) ? { ...typed, source: 'manual', updated_at: null } : typed;
}
