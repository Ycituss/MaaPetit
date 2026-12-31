import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { awaitsReminder, MAX_REMINDERS, MAX_SHOPPING_ITEMS, normalizeShoppingName, proposedReminderTime } from '@/records/shoppingList';
import { eachItemOnce, listedItems, withQuantity } from '@/records/shoppingList/shoppingList';

const LIST = 'obsyc.aggregator.favorites';
const REMINDERS = 'obsyc.aggregator.itemSubscriptions';
const values = new Map<string, string>();
/** The browser keeps nothing any more */
let full = false;

beforeEach(() => {
  values.clear();
  full = false;
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { if (full) throw new Error('quota exceeded'); values.set(key, value); },
  });
});
afterEach(() => vi.unstubAllGlobals());

/** The list as a page finds it that is opened now, with this saved */
async function open(saved: { list?: unknown; reminders?: unknown } = {}) {
  if (saved.list !== undefined) values.set(LIST, JSON.stringify(saved.list));
  if (saved.reminders !== undefined) values.set(REMINDERS, JSON.stringify(saved.reminders));
  vi.resetModules();
  return import('@/records/shoppingList/store');
}
const kept = (key: string): unknown => JSON.parse(values.get(key) ?? '[]');

describe('the shopping list', () => {
  it('takes over the favorites of earlier releases, one of each, and knows a thing by its name however it was typed', async () => {
    const list = await open({ list: [{ itemName: 'ＡＢ', catalogCategory: '家具' }] });
    list.setShoppingQuantity({ itemName: ' ab ' }, 3);
    expect(kept(LIST)).toEqual([{ itemName: 'AB', quantity: 3, catalogCategory: '家具' }]);
    expect(list.removeShoppingItem('ab')).toBe(true);
    expect(kept(LIST)).toEqual([]);
  });

  it('repairs malformed quantities without discarding saved products', async () => {
    const quantities = [-1, 0, 1.5, '2', null, 8];
    const list = await open({ list: quantities.map((quantity, i) => ({ itemName: String(i), quantity })) });
    list.setShoppingQuantity({ itemName: '5' }, 9);
    expect(kept(LIST)).toEqual([1, 1, 1, 1, 1, 9].map((quantity, i) => ({ itemName: String(i), quantity })));
  });

  it('keeps nothing of the sellers, and what it cannot read stays for a later version', async () => {
    const list = await open({ list: [{ itemName: '桌上摆件', authorName: 'fixture', starCode: 'AB12CD34', id: 'listing-1' }, { itemName: ' 桌上摆件 ', catalogQuality: '蓝色', authorName: 'other' }, { itemName: 5 }, null] });
    list.setShoppingQuantity({ itemName: '灯', catalogQuality: '紫色' }, 1);
    expect(kept(LIST)).toEqual([{ itemName: '灯', quantity: 1, catalogQuality: '紫色' }, { itemName: '桌上摆件', quantity: 1 }, { itemName: 5 }, null]);
  });

  it('goes on when the browser keeps nothing, and saves all of it with the next change that can be saved', async () => {
    const list = await open({ list: [{ itemName: '桌子', quantity: 1 }] });
    full = true;
    expect(() => list.setShoppingQuantity({ itemName: '椅子' }, 2)).not.toThrow();
    expect(kept(LIST)).toEqual([{ itemName: '桌子', quantity: 1 }]);
    full = false;
    list.setShoppingQuantity({ itemName: '灯' }, 1);
    expect(kept(LIST)).toEqual([{ itemName: '灯', quantity: 1 }, { itemName: '椅子', quantity: 2 }, { itemName: '桌子', quantity: 1 }]);
  });

  it('shows what has a reminder as well, also beside a full list, and does not touch the quantities', () => {
    const list = Array.from({ length: MAX_SHOPPING_ITEMS }, (_, i) => ({ itemName: String(i), quantity: 3 }));
    const listed = listedItems(list, [{ id: 'a', itemName: '０', remindAt: 1 }, { id: 'b', itemName: '桌子', remindAt: 2, sentAt: 3 }, { id: 'c', itemName: '椅子', remindAt: 4 }]);
    expect(listed).toEqual([...list, { itemName: '桌子', quantity: 1 }, { itemName: '椅子', quantity: 1 }]);
    expect(eachItemOnce(listed)).toEqual(listed);
  });

  it('places new items first and recognizes truncated names by Unicode code point', () => {
    const itemName = 'x'.repeat(63) + '😀tail';
    const list = withQuantity([{ itemName: 'other', quantity: 1 }], { itemName }, 1);
    expect(list[0].itemName.endsWith('😀')).toBe(true);
    expect(normalizeShoppingName(list[0].itemName)).toBe(normalizeShoppingName(itemName));
    expect(withQuantity(list, { itemName }, 2)[0].quantity).toBe(2);
  });

  it('allows quantity changes but no new products at the limit', () => {
    const list = Array.from({ length: MAX_SHOPPING_ITEMS }, (_, i) => ({ itemName: String(i), quantity: 1 }));
    expect(withQuantity(list, { itemName: 'extra' }, 2)).toBe(list);
    expect(withQuantity(list, list[0], 2)[0].quantity).toBe(2);
  });
});

describe('its reminders', () => {
  const pending = { id: 'c', itemName: ' ab ', remindAt: 3 };
  const sent = { id: 'a', itemName: 'ＡＢ', remindAt: 1, sentAt: 2 };
  const other = { id: 'b', itemName: 'abc', remindAt: 1 };

  it('are asked about before a thing goes that somebody still waits for, and go with it', async () => {
    expect(awaitsReminder([sent, other], 'ab')).toBe(false);
    for (const entry of [pending, { ...sent, id: 'd', unconfirmed: true as const }]) expect(awaitsReminder([entry, sent, other], 'ab')).toBe(true);
    const list = await open({ list: [{ itemName: 'AB', quantity: 1 }], reminders: [pending, sent, other] });
    expect(list.removeShoppingItem('ab')).toBe(true);
    expect(kept(REMINDERS)).toEqual([other]);
    // The other one is on the list for its reminder
    expect(kept(LIST)).toEqual([{ itemName: 'abc', quantity: 1 }]);
  });

  it('keep the thing on the list when they cannot be taken away', async () => {
    const list = await open({ list: [{ itemName: 'AB', quantity: 1 }], reminders: [pending] });
    full = true;
    expect(list.removeShoppingItem('ab')).toBe(false);
    full = false;
    list.setShoppingQuantity({ itemName: '灯' }, 1);
    expect(kept(LIST)).toEqual([{ itemName: '灯', quantity: 1 }, { itemName: 'AB', quantity: 1 }]);
  });

  it('can be added once for a thing and a time, and a name is tidied', async () => {
    const list = await open();
    expect(list.addShoppingReminder('  ＡＢ  ', 1_800_000_000_000)).toBe('added');
    expect(list.addShoppingReminder('ab', 1_800_000_000_000)).toBe('duplicate');
    expect([list.addShoppingReminder(' ', 5), list.addShoppingReminder('灯', Number.NaN), list.addShoppingReminder('灯', 0)]).toEqual(['invalid', 'invalid', 'invalid']);
    const [reminder] = list.readShoppingReminders();
    expect(reminder).toEqual({ id: expect.any(String), itemName: 'AB', remindAt: 1_800_000_000_000 });
    full = true;
    expect(list.addShoppingReminder('灯', 5)).toBe('unsaved');
    expect(list.readShoppingReminders()).toEqual([reminder]);
  });

  it('leave a thing on the list that was there for its reminder alone', async () => {
    const list = await open({ reminders: [pending, other] });
    expect(list.removeShoppingReminder('c')).toBe(true);
    expect(kept(REMINDERS)).toEqual([other]);
    expect(kept(LIST)).toEqual([{ itemName: 'ab', quantity: 1 }, { itemName: 'abc', quantity: 1 }]);
    full = true;
    expect(list.removeShoppingReminder('b')).toBe(false);
    expect(kept(REMINDERS)).toEqual([other]);
  });

  it('are no more than there can be, and a long name is cut by Unicode code point', async () => {
    const atLimit = Array.from({ length: MAX_REMINDERS }, (_, i) => ({ id: `id-${i}`, itemName: `item-${i}`, remindAt: 1_800_000_000_000 + i }));
    const list = await open({ reminders: [...atLimit, { id: 'overflow', itemName: 'overflow', remindAt: 1_900_000_000_000 }] });
    expect(list.readShoppingReminders()).toEqual(atLimit);
    expect(list.addShoppingReminder('new item', 1_900_000_000_000)).toBe('limit');
    list.removeShoppingReminder('id-0');
    list.addShoppingReminder(`${'x'.repeat(63)}😀tail`, 5);
    expect(list.readShoppingReminders()[0].itemName).toBe(`${'x'.repeat(63)}😀`);
  });

  it('are proposed for nine in the morning, on the first day that has none yet', () => {
    const now = new Date(2026, 11, 14, 16, 20).getTime();
    const nine = (day: number) => new Date(2026, 11, day, 9).getTime();
    expect(proposedReminderTime([], '灯', now)).toBe(nine(15));
    expect(proposedReminderTime([{ id: 'a', itemName: '灯', remindAt: nine(15) }, { id: 'b', itemName: '桌子', remindAt: nine(16) }], '灯', now)).toBe(nine(16));
  });

  it('are none where the browser gives nothing', async () => {
    vi.stubGlobal('localStorage', { getItem: () => { throw new Error('read denied'); }, setItem: () => { throw new Error('write denied'); } });
    expect((await open()).readShoppingReminders()).toEqual([]);
  });
});
