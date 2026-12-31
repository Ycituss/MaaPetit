import { describe, expect, it } from 'vitest';
import { cookingItems } from '@/catalog/handbookCooking';
import { MATERIAL_PRICES } from '@/catalog/materialPrices';
import examples from '../../tests/fixtures/cooking/inventory_answers.json';
import {
  certainCount, countedLevels, entryOf, everScanned, hasGaps, heldCount, heldForDish, ingredientsThere, knowsIngredients, knownCounts, oldestNumber, recordedIds,
  recordedIngredients, scannedWhole, shownItem, starSlots, withTyped, type Entry, type HeldCount, type HostInventory, type HostItem,
} from '@/records/inventory/inventory';
import { AT, inventoryOf, itemOfLevels, partlyKnown, scanOf, told } from './stubs/inventory';

const BEFORE = '2026-12-01T07:00:00Z';
const [CARP, MINNOW, LILY] = ['41002', '41006', '50195'];
/** Of the backpack, and nothing to cook with */
const WOOD = '30104';

/** One material, as the file has it: null in the place of a number is no limit */
interface Answer {
  told: HostItem | number[] | null;
  held: [known: number, possible: number | null];
  /** Only where it is another answer than `held` */
  dish?: [known: number, possible: number | null];
  fields: (number | null)[];
  entry: Entry | null;
}

interface Example {
  says: string;
  /** What it tells of the scans of a tab, where an answer rests on that */
  looks?: HostInventory['looks'];
  answers: Record<string, Answer>;
}

/** The host tells this of the backpacks in the file (`obsyc-account/src/backpack/inventory.rs`) */
describe('what is asked of a backpack', () => {
  it.each(examples as unknown as Example[])('$says', ({ looks, answers: all }) => {
    const answers = Object.entries(all);
    const inventory: HostInventory = { ...inventoryOf(), items: {}, unknown: {}, looks };
    for (const [id, { told }] of answers) if (Array.isArray(told)) inventory.unknown[id] = told; else if (told) inventory.items[id] = told;
    const limit = (count: number) => (Number.isFinite(count) ? count : null);
    const both = ({ known, possible }: HeldCount) => [known, limit(possible)];
    for (const [id, { held, dish = held, fields, entry }] of answers) {
      expect(both(heldCount(inventory, id)), id).toEqual(held);
      expect(both(heldForDish(inventory, id)), id).toEqual(dish);
      expect(knownCounts(inventory, id), id).toEqual(fields);
      expect(entryOf(inventory, id), id).toEqual(entry);
    }
  });

  it('is not known before it was read', () => {
    expect([heldCount(null, CARP), heldForDish(null, CARP), entryOf(null, CARP)]).toEqual([{ known: 0, possible: Infinity }, { known: 0, possible: Infinity }, null]);
    expect(knownCounts(null, CARP)).toEqual([null, null, null]);
  });
});

it('is a number only when nobody has to doubt it, and 0 only where there is surely none', () => {
  const inventory = partlyKnown({ [LILY]: [3], [CARP]: [2, null, 0] }, { looks: { furniture: scanOf() } });
  expect([LILY, CARP, MINNOW, '1128', '60459'].map((id) => certainCount(heldCount(inventory, id)))).toEqual([3, null, null, 0, null]);
});

it('knows which ingredients have star levels', () => {
  expect(starSlots('41001')).toBe(3); // 三色锦鲤
  expect(starSlots('30161')).toBe(1); // 苹果
});

it('settles a star level of an ingredient only when nothing at all may be there besides', () => {
  const inventory = partlyKnown({ [CARP]: [{ count: 4, sure: true, maybe: true }, 0, null], [MINNOW]: { ...itemOfLevels(5, 0, 0), starless: true } });
  expect(countedLevels(inventory, CARP)).toEqual([{ count: 4, settled: false }, { count: 0, settled: true }, { count: 0, settled: false }]);
  expect(countedLevels(inventory, MINNOW).map(({ settled }) => settled)).toEqual([false, false, false]);
  expect(countedLevels(inventoryOf(), LILY)).toEqual([{ count: 0, settled: true }]);
});

it('knows that there is none of an ingredient without a row in the table of materials when it knows that of all others', () => {
  const [mushroom, envelope] = ['50138', '30032']; // 杏鲍菇, and 新春红包封面 of an event, which is on a tab that nobody knows
  expect([inventoryOf(), partlyKnown()].map((inventory) => heldCount(inventory, mushroom).possible)).toEqual([0, Infinity]);
  expect([inventoryOf(), partlyKnown()].map((inventory) => heldCount(inventory, envelope).possible)).toEqual([Infinity, Infinity]);
});

it('has gaps after a look that stopped half way, and with a stack that nobody could read', () => {
  expect([inventoryOf(), partlyKnown(), inventoryOf({}, { unread_stacks: 1 })].map(hasGaps)).toEqual([false, true, true]);
});

it('says when the oldest of the old numbers was read', () => {
  expect(oldestNumber(inventoryOf({ [CARP]: [1, { old: 2, at: AT }, 0], [LILY]: [{ old: 3, at: BEFORE }], [WOOD]: [{ old: 9, at: '2026-11-01T07:00:00Z' }] }))).toBe(BEFORE);
  expect(oldestNumber(inventoryOf({ [CARP]: [1, 0, 0] }))).toBeNull();
});

it('takes no look at the stove for one at the backpack', () => {
  expect(everScanned(inventoryOf({}, { looks: { ingredients: scanOf() } }))).toBe(false);
  const scanned = inventoryOf({}, { looks: { ingredients: scanOf(), planting: scanOf(), creatures: scanOf({ unknown: 1 }) } });
  expect([everScanned(scanned), scannedWhole(scanned, 'planting'), scannedWhole(scanned, 'creatures'), scannedWhole(scanned, 'others')]).toEqual([true, true, false, false]);
  expect(scannedWhole(null, 'planting')).toBe(false);
  // Every cell that was seen was recognized, but the list was not seen to its end.
  expect(scannedWhole(inventoryOf({}, { looks: { planting: scanOf({ whole: false }) } }), 'planting')).toBe(false);
});

it('keeps apart on a card what is not there and what nobody knows', () => {
  const inventory = partlyKnown({
    [CARP]: [{ count: 5, unread: true }, { unread: true, old: 3 }, { old: 6, at: BEFORE }], [MINNOW]: { ...itemOfLevels(0, null, { old: null }), starless: true },
  });
  expect(shownItem(inventory, CARP)).toEqual({
    levels: [{ is: 'counted', count: 5, more: true }, { is: 'unread' }, { is: 'old', count: 6, at: BEFORE }],
    starless: false, total: 5, counts: [5, null, null], hints: [0, 3, 6],
  });
  expect(shownItem(inventory, MINNOW)).toMatchObject({ levels: [{ is: 'none' }, { is: 'open' }, { is: 'old', count: null }], starless: true, total: 0 });
  expect([shownItem(inventory, LILY), shownItem(inventoryOf(), LILY)].map(({ levels: [level] }) => level.is)).toEqual(['open', 'none']);
  expect([recordedIds(inventory).sort(), recordedIds(null)]).toEqual([[CARP, MINNOW], []]);
});

it('tells the ingredients from everything else that is there', () => {
  // 杏鲍菇 is not in the table of materials, and the king crops are not in that of the dishes
  const [MUSHROOM, KING_CROP] = ['50138', String(MATERIAL_PRICES.find(({ id, cookingTags }) => cookingTags?.length && !(id in cookingItems))!.id)];
  const inventory = partlyKnown({ [CARP]: [0, 2, 0], [MINNOW]: [0, 0, 0], [MUSHROOM]: [1], [KING_CROP]: [4], [WOOD]: [120], 1128: [1] });
  expect(recordedIngredients(inventory).sort()).toEqual([CARP, MINNOW, MUSHROOM, KING_CROP].sort());
  expect(ingredientsThere(inventory)).toBe(3);
  // Whether anybody ever looked at them. The tabs of the backpack do not say
  const never = { updated_at: null, looks: { planting: scanOf() } };
  expect([inventory, partlyKnown({ [WOOD]: [120] }, never), partlyKnown({ [CARP]: [1, null, null] }, never)].map(knowsIngredients)).toEqual([true, false, true]);
});

describe('numbers that are being saved', () => {
  it('show at once, and only the levels typed in change', () => {
    const before = partlyKnown({ [CARP]: [{ count: 0, unread: true, at: AT }, { old: 6, at: BEFORE }, 4], [LILY]: [3] });
    const typed = withTyped(before, { [CARP]: [8, null, null] });
    expect(told(typed)!.items[CARP].levels).toEqual([{ count: 8, sure: true, typed: true }, ...before.items[CARP].levels.slice(1)]);
    expect([told(typed)!.items[LILY], typed.source]).toEqual([before.items[LILY], 'manual']);
    // Nobody touched the ingredients
    const wood = withTyped(before, { [WOOD]: [7] });
    expect([heldCount(wood, WOOD), wood.source, wood.updated_at]).toEqual([{ known: 7, possible: 7 }, 'scan', AT]);
    // Something that was not listed: the other levels are not known, or none after a look at everything.
    expect(knownCounts(withTyped(before, { [MINNOW]: [null, 2, null] }), MINNOW)).toEqual([null, 2, null]);
    expect(knownCounts(withTyped(inventoryOf(), { [MINNOW]: [null, 2, null] }), MINNOW)).toEqual([0, 2, 0]);
  });

  it('take out an ingredient with everything about it', () => {
    const before = partlyKnown({ [CARP]: { ...itemOfLevels(1, { unread: true }, 0), starless: true }, [LILY]: [3] });
    const typed = withTyped(before, { [CARP]: null });
    expect(recordedIds(typed)).toEqual([LILY]);
    expect(Object.keys(before.items)).toEqual([CARP, LILY]);
  });
});
