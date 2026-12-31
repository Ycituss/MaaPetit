/** What the player wrote down of the garden: what it adds up to, and how it is kept on this device (`records/flowerJournal`) */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { GardenSnapshot } from '@/catalog/flowerGarden';
import { summarizeJournal, type Observation } from '@/records/flowerJournal/flowerJournal';

const garden: GardenSnapshot = { rows: 5, cols: 5, cells: Array(25).fill(null), obstacles: Array(25).fill(false),
  targets: ['lime'], boundaryMode: 'walled', family: 'daisy' };
const row: Observation = { id: 'a', garden, day: '2026-01-01', actual: [0, 0, 0, 0], predicted: 1, interference: false,
  byproducts: 0, version: '', weather: '', stage: '', guest: 0, npc: 0, watered: false, rate: 0.406, model: 'm3' };

describe('what the observations add up to', () => {
  it('retains observed zero, excludes failures and other plots, and leaves those of an unknown model out of the calibration', () => {
    const before: Observation = { ...row, day: '2025-12-31', actual: [1, 0, 0, 0], model: undefined };
    const stats = summarizeJournal([row, before, { ...row, actual: null }, { ...row, interference: true }]);
    expect(stats.days).toEqual([['2025-12-31', 1], [row.day, 0]]);
    expect(stats.totals).toEqual([1, 0, 0, 0]);
    expect(stats.groups).toHaveLength(1);
    expect(stats.groups[0]).toMatchObject({ model: 'm3', n: 1, delta: -1 });
  });
});

const KEY = 'obsyc-flower-journal-v1';
describe('the observations on this device', () => {
  const storage = new Map<string, string>();
  const kept = () => JSON.parse(storage.get(KEY)!) as Record<string, unknown>[];
  /** The page, loaded in a browser that has kept these */
  const load = async (rows: unknown) => {
    storage.set(KEY, JSON.stringify(rows));
    vi.resetModules();
    return (await import('@/records/flowerJournal/store')).useFlowerJournal.getState;
  };
  beforeEach(() => {
    vi.stubGlobal('window', new EventTarget());
    vi.stubGlobal('localStorage', { getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, text: string) => { storage.set(key, text); } });
  });
  afterEach(() => vi.unstubAllGlobals());
  const { id: _, ...entered } = row;

  it('from before they had an id get one, by which each of them can be taken out', async () => {
    const journal = await load([entered, { ...entered, id: '' }, { ...row, day: '2026-01-02' }]);
    expect(journal().rows.map(({ id }) => id)).toEqual(['legacy-0-2026-01-01', 'legacy-1-2026-01-01', 'a']);
    journal().remove('legacy-0-2026-01-01');
    expect([journal().rows.map(({ id }) => id), kept().map(({ id }) => id)]).toEqual([['legacy-1-2026-01-01', 'a'], ['legacy-1-2026-01-01', 'a']]);
  });

  it('say which model they were reckoned by, if that is one we know', async () => {
    const journal = await load([row, { ...row, id: 'b', model: 'm0' }, { ...row, id: 'c', model: undefined }]);
    expect(journal().rows.map(({ model }) => model)).toEqual(['m3', undefined, undefined]);
  });

  it('that nobody can read are not shown, and stay where they are when another one is added', async () => {
    const later = { ...row, id: 'later', actual: { gold: 2 } };
    const journal = await load([later, null, { ...row, garden: { ...garden, rows: 10 } }, row]);
    expect(journal().rows).toEqual([row]);
    journal().add({ ...entered, day: '2026-01-03' });
    expect(journal().rows.map(({ day }) => day)).toEqual(['2026-01-03', '2026-01-01']);
    expect(journal().rows[0].id).toBeTruthy();
    expect(kept().slice(2)).toEqual([later, null, { ...row, garden: { ...garden, rows: 10 } }]);
  });
});
