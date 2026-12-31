/** How many of each flower there are at hand: what a scan and the player make of it, and how it is kept on this device */
import { toast } from 'sonner';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import details from '@/data/handbook/flowerDetails.json';
import i18n from '@/i18n';
import { flowerKey } from '@/catalog/flowerHybrid';
import { flowerHandbook, isShopFlower, SHOP_FLOWER_KEYS, shopSeedName } from '@/catalog/handbookFlowers';
import { buildBreedRecommendations } from '@/records/flowerBreeding';
import {
  availableStock, flowersSeen, reconcileStockNotes, withShopFlowers,
} from '@/records/flowerInventory/flowerInventory';

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }));

describe('what a scan has read', () => {
  const language = i18n.language;
  afterEach(async () => { await i18n.changeLanguage(language); });

  it('matches all handbook colors to the identifiers used here', () => {
    const totals = Object.fromEntries(Object.keys(details.variants).map(name =>
      [name.replace('马齿苋', '大花马齿苋'), 5]));
    const { counts } = flowersSeen(totals);
    expect(Object.keys(counts)).toHaveLength(Object.keys(totals).length);
    expect(new Set(Object.keys(counts))).toEqual(flowerHandbook.ids);
  });

  it('keeps recognized positive counts only', () => {
    expect(flowersSeen({ 白百合: 54, 奶黄冰凌花: 9, 白冰凌花: 0, 红冰凌花: -1, 未知: 22, 青百合: '7' }))
      .toEqual({ counts: { 'winter_adonis:cream': 9, 'lily:white': 54 }, capped: [] });
  });

  it.each([['zh-CN', '白百合'], ['en-US', 'White Lily']])('localizes over-limit counts for %s', async (language, name) => {
    await i18n.changeLanguage(language);
    expect(flowersSeen({ 白百合: 112 })).toEqual({ counts: { 'lily:white': 99 }, capped: [`${name} ×112`] });
  });
});

describe('what can be set out', () => {
  it('clears stale zero flags without losing unrelated stock notes', () => {
    const note = { zero: true, planted: 2, reserve: 1, picked: 0, reminder: 5 };
    const notes = { a: note, b: note };
    const updated = reconcileStockNotes(notes, { a: 3, c: 2 }, { c: 2 }, false);
    expect(availableStock({ c: 2 }, updated)).toEqual({ b: 0, c: 2 });
    expect(updated.a).toEqual({ ...note, zero: false });
    expect(updated.b).toBe(note);
    expect(availableStock({}, reconcileStockNotes(notes, {}, {}, true))).toEqual({});
  });

  it('卖种子的 21 种花都不计数量，在库存里当无限', () => {
    expect(SHOP_FLOWER_KEYS.size).toBe(21);
    expect(isShopFlower('moon_rose', 'pink')).toBe(true);
    expect(isShopFlower('moon_rose', 'mauve')).toBe(false);
    expect(shopSeedName('moon_rose', 'pink')).toBe('粉月季种子');
    expect(shopSeedName('moon_rose', 'mauve')).toBeNull();
    const stock = withShopFlowers({ [flowerKey('moon_rose', 'mauve')]: 2, [flowerKey('moon_rose', 'pink')]: 1 });
    expect(stock[flowerKey('moon_rose', 'pink')]).toBe(Infinity);
    expect(stock[flowerKey('moon_rose', 'mauve')]).toBe(2);
    // 手头一朵商店花都没填，也能直接配粉月季 + 蓝月季
    expect(buildBreedRecommendations(withShopFlowers({})).some(({ family, parentA, parentB }) =>
      family === 'moon_rose' && parentA === 'pink' && parentB === 'blue')).toBe(true);
  });
});

const INVENTORY = 'obsyc-flower-inventory-v1';
const LEDGER = 'obsyc-flower-ledger-v1';
const [cream, white] = ['winter_adonis:cream', 'lily:mauve'];

describe('on this device', () => {
  const storage = new Map<string, string>();
  const kept = (key: string) => JSON.parse(storage.get(key) ?? 'null') as unknown;
  const setItem = vi.fn((key: string, text: string) => { storage.set(key, text); });
  let window: EventTarget;
  /** The page, loaded in a browser that has kept this */
  const load = async (inventory: unknown = {}, ledger: unknown = {}) => {
    storage.set(INVENTORY, JSON.stringify(inventory));
    storage.set(LEDGER, JSON.stringify(ledger));
    vi.resetModules();
    const { useFlowerInventory } = await import('@/records/flowerInventory/store');
    setItem.mockClear();
    return useFlowerInventory.getState;
  };
  beforeEach(() => {
    storage.clear();
    window = new EventTarget();
    vi.stubGlobal('window', window);
    vi.stubGlobal('localStorage', { getItem: (key: string) => storage.get(key) ?? null, setItem });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });
  const note = { planted: 0, reserve: 0, picked: 0, reminder: 0, zero: false };

  it('typing, scanning and clearing counts leave the collection alone', async () => {
    const writeMarks = vi.fn();
    vi.doMock('@/records/marks/store', () => ({ tickMissing: writeMarks, markSeen: writeMarks }));
    try {
      const flowers = await load({});
      const { flowersTyped, flowersScanned } = await import('@/flows/flowerCounted');
      flowersTyped('winter_adonis', 'cream', 2);
      expect(flowers().available[cream]).toBe(2);
      flowersScanned({ [cream]: 4, [white]: 3 });
      expect(flowers().inventory).toEqual({ [cream]: 4, [white]: 3 });
      flowersTyped('winter_adonis', 'cream', 0);
      expect(flowers().inventory).toEqual({ [white]: 3 });
      flowers().clear();
      expect(flowers().inventory).toEqual({});
      expect(writeMarks).not.toHaveBeenCalled();
    } finally {
      vi.doUnmock('@/records/marks/store');
    }
  });

  it('a count goes when the player types 0, and what was noted beside it stays', async () => {
    const flowers = await load({ [cream]: 4 }, { [cream]: { ...note, reserve: 3 } });
    expect(flowers().available[cream]).toBe(1);
    flowers().setCount('winter_adonis', 'cream', 0);
    expect([kept(INVENTORY), flowers().available[cream], kept(LEDGER)]).toEqual([{}, undefined, { [cream]: { ...note, reserve: 3 } }]);
    // Typed in beside the simulator, 0 says that there is none, and an empty field that nobody knows
    flowers().setNote('winter_adonis', 'cream', 'stock', 0);
    expect([flowers().available[cream], flowers().ledger[cream].zero]).toEqual([0, true]);
    flowers().setNote('winter_adonis', 'cream', 'stock', null);
    expect([flowers().available[cream], flowers().ledger[cream].zero]).toEqual([undefined, false]);
  });

  it('a scan changes what it counted alone, and nothing that was changed meanwhile in another window', async () => {
    const flowers = await load({ [cream]: 4 }, { [cream]: { ...note, zero: true } });
    storage.set(INVENTORY, JSON.stringify({ [cream]: 7, [white]: 2 })); // and no word of it yet
    flowers().counted({ [cream]: 9 });
    expect([kept(INVENTORY), flowers().inventory]).toEqual([{ [cream]: 9, [white]: 2 }, { [cream]: 9, [white]: 2 }]);
    expect(flowers().ledger[cream].zero).toBe(false);
    storage.set(INVENTORY, JSON.stringify({ [white]: 5 }));
    window.dispatchEvent(Object.assign(new Event('storage'), { key: INVENTORY }));
    expect(flowers().inventory).toEqual({ [white]: 5 });
  });

  it('the numbers of a trial become the stock with what is kept back on top, all of them or none', async () => {
    const flowers = await load({ [cream]: 4 }, { [cream]: { ...note, reserve: 3 } });
    flowers().keepTrial('winter_adonis', { cream: 97, white: 1 });
    expect(setItem).not.toHaveBeenCalled();
    flowers().keepTrial('winter_adonis', { cream: 10, white: 1 });
    expect(kept(INVENTORY)).toEqual({ [cream]: 13, 'winter_adonis:white': 1 });
  });

  it('counts of a later version stay where they are, and what nobody can read is left out', async () => {
    const later = { 'orchid:white': 3, [cream]: 'many', [white]: 2 };
    const flowers = await load(later, { 'orchid:white': { ...note }, [cream]: { ...note, reserve: -1 }, [white]: null });
    expect([flowers().inventory, flowers().ledger]).toEqual([{ [white]: 2 }, {}]);
    flowers().setCount('lily', 'mauve', 3);
    expect(kept(INVENTORY)).toEqual({ ...later, [white]: 3 });
  });

  it('a change that cannot be saved is told, and the page goes on with it', async () => {
    const flowers = await load({ [cream]: 4 });
    setItem.mockImplementationOnce(() => { throw new Error('full'); });
    flowers().setCount('winter_adonis', 'cream', 5);
    await vi.waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect([flowers().available[cream], kept(INVENTORY)]).toEqual([5, { [cream]: 4 }]);
    flowers().setCount('lily', 'mauve', 1);
    expect(kept(INVENTORY)).toEqual({ [cream]: 5, [white]: 1 });
  });
});
