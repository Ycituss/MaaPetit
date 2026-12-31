import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  apiGet: vi.fn(),
  getAllStates: vi.fn(),
  runWorkbenchTask: vi.fn(),
  toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('@/utils/hostClient', async () => {
  const { accountsOf, toldRecord, withRecords } = await import('./stubs/accountRecord');
  const { withMarks } = await import('./stubs/marksHost');
  return withMarks(withRecords({ read: () => toldRecord(ACCOUNT, {}, { accounts: accountsOf([ACCOUNT], ACCOUNT) }) }));
});
vi.mock('../src/services/obsycService', () => ({ obsycService: { getAllStates: mocks.getAllStates } }));
vi.mock('@/runs/workbenchTask', () => ({ runWorkbenchTask: mocks.runWorkbenchTask }));
vi.mock('sonner', () => ({ toast: mocks.toast }));
vi.mock('@/i18n', () => ({ default: { t: (key: string) => key }, uiLanguage: (language: string) => language }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, params?: Record<string, unknown>) =>
      params ? `${key}(${Object.entries(params).map(([k, v]) => `${k}=${String(v)}`).join(',')})` : key,
    i18n: { language: 'zh-CN', resolvedLanguage: 'zh-CN' },
  }),
}));
vi.mock('@/components/items/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));
vi.mock('@/features/furniture-clothing/LivingHandbook', () => ({ LivingHandbook: () => null }));

import { FurnitureWorkbenchModal } from '@/features/furniture-clothing/FurnitureWorkbenchModal';
import { CraftQueuePanel } from '@/features/furniture-clothing/CraftQueuePanel';
import { useBackpack } from '@/records/inventory/backpackStore';
import { dismissCraftRun, startCraftQueue, stopCraftQueue, useCraftRun } from '@/flows/craftQueue';
import { useCraftQueueStore } from '@/records/craftQueue/craftQueueStore';
import { useWishlistStore } from '@/records/wishlist/wishlistStore';
import type { Inventory } from '@/records/inventory/inventory';
import {
  atLeastCrafts, CRAFT_QUEUE_KEY, craftEarnings, craftLines, craftSeen, craftWishes, estimateCrafts, missingCrafts, MAX_CRAFT_COUNT, MAX_CRAFT_KINDS, moveCraft, putBackCrafts, sanitizeCraftQueue, takeCrafted,
} from '@/records/craftQueue/craftQueue';
import { furnitureCatalog } from '@/catalog/furnitureCatalog';
import { getMaterialById, getMaterialByName } from '@/catalog/materialPrices';
import { useAccounts } from '@/records/account/shownAccount';
import { readRecord } from './stubs/accountRecord';
import { afterScans, AT, inventoryOf, partlyKnown, scanOf } from './stubs/inventory';
import { queueUp } from './stubs/craftQueue';
import { freshMarks } from './stubs/marks';
import { marksHost } from './stubs/marksHost';
import { craftPresets, editCraftPreset } from '@/records/craftQueue/store';
import { makeWorkbenchDom, WorkbenchEvent, type WorkbenchElement } from './stubs/workbenchDom';

const ACCOUNT = 'CN:500000001';
const byName = (name: string) => furnitureCatalog.items.find((item) => item.name === name)!;
const idOf = (material: string) => String(getMaterialByName(material)!.id);
const chair = String(byName('灿烂月亮椅').id); // 陨星矿石 ×10
const sofa = String(byName('灿烂星双人椅').id);
const [ORE, ORE_EACH] = Object.entries(byName('灿烂月亮椅').craft!)[0];
/** The storage of a browser, empty */
const memory = () => {
  const kept = new Map<string, string>();
  return { getItem: (key: string) => kept.get(key) ?? null, setItem: (key: string, value: string) => void kept.set(key, value), removeItem: (key: string) => void kept.delete(key) };
};
const planting = (counts: Record<string, number | null>) => afterScans({ planting: counts });
const line = (id: string, made: number, count: number, state: string, lacking = {}) =>
  ({ id, name: furnitureCatalog.byId.get(id)!.name, count, made, state, lacking });

beforeEach(() => {
  vi.clearAllMocks();
  mocks.getAllStates.mockResolvedValue({ instances: {} });
  vi.stubGlobal('localStorage', memory());
  queueUp();
  useCraftRun.setState({ busy: false, stopping: false, lines: [], progress: [], collected: 0, whose: null });
  freshMarks();
  useBackpack.setState({ record: null });
  useWishlistStore.setState({ record: readRecord({ wishes: {} }) });
});

describe('the queue', () => {
  it('can deduct finished items without counting stale or uncertain stock or changing wishes', () => {
    const wishes = { [chair]: { count: 5 }, [sofa]: { count: 1 } };
    const full = craftWishes(furnitureCatalog, wishes);
    const remaining = (have: Inventory | null) => have ? missingCrafts(full, have) : full;
    expect(remaining(inventoryOf({ [chair]: [2], [sofa]: [3] }))).toEqual([{ id: chair, count: 3 }]);
    expect(remaining(inventoryOf({ [chair]: [{ old: 7 }], [sofa]: [null] }))).toEqual(remaining(null));
    expect(wishes[chair].count).toBe(5);
  });

  it('preserves preset order and counts across partial runs and prevents stale edits', async () => {
    const batch = [{ id: sofa, count: 20 }, { id: chair, count: 3 }];
    const queue = useCraftQueueStore.getState;
    expect(editCraftPreset('装修', null, batch)).toBe('saved');
    expect(editCraftPreset('装修', null, batch)).toBe('changed');
    expect(await queue().importBatch([], craftPresets.read()['装修'], true)).toBe(true);
    await queue().begin('test', 'one', batch);
    expect(await queue().importBatch(batch, [batch[1]], true)).toBe(false);
    await queue().finish('test', [{ id: sofa, made: 8 }]);
    expect(queue().entries[0].count).toBe(12);
    expect(craftPresets.read()['装修']).toEqual(batch);
    expect(await queue().importBatch(batch, [batch[1]], true)).toBe(false);
    expect(await queue().importBatch(queue().entries, craftPresets.read()['装修'], true)).toBe(true);
    expect(queue().entries).toEqual(batch);
    const changed = [batch[1]];
    expect(editCraftPreset('装修', batch, changed)).toBe('saved');
    expect(editCraftPreset('装修', batch, null)).toBe('changed');
    expect(editCraftPreset('装修', changed, null)).toBe('saved');
    expect(craftPresets.read()).toEqual({});
    expect(queue().entries).toEqual(batch);
  });

  it('merges without doubling counts, and rejects oversized batches instead of truncating them', async () => {
    const queue = useCraftQueueStore.getState;
    queueUp([{ id: chair, count: 2 }]);
    const add = [{ id: sofa, count: 1 }, { id: chair, count: 4 }];
    for (let i = 0; i < 2; i++) expect(await queue().importBatch(queue().entries, add, false)).toBe(true);
    const result = [{ id: chair, count: 4 }, { id: sofa, count: 1 }];
    expect(queue().entries).toEqual(result);
    const tooMany = Array.from({ length: MAX_CRAFT_KINDS + 1 }, (_, i) => ({ id: String(i), count: 1 }));
    expect(await queue().importBatch(result, tooMany, true)).toBe(false);
    expect(queue().entries).toEqual(result);
  });

  it('keeps the first of a kind, whole numbers within the limits, and nothing it cannot read', () => {
    expect(sanitizeCraftQueue([{ id: 'a', count: 2.4 }, { id: 'a', count: 9 }, { id: 'b', count: 0 }, { id: 'c', count: 5000 }, { id: 3, count: 1 }, null]))
      .toEqual([{ id: 'a', count: 2 }, { id: 'b', count: 1 }, { id: 'c', count: MAX_CRAFT_COUNT }]);
    expect(sanitizeCraftQueue('nothing')).toEqual([]);
    expect(atLeastCrafts([], Array.from({ length: 120 }, (_, index) => ({ id: String(index), count: 1 })))).toHaveLength(MAX_CRAFT_KINDS);
  });

  it('has at least as many of a piece as somebody wants, and no more for being asked again', () => {
    const queue = [{ id: 'a', count: 2 }, { id: 'b', count: 5 }];
    const wanted = [{ id: 'c', count: 1 }, { id: 'a', count: 3 }, { id: 'b', count: 1 }];
    const raised = [{ id: 'a', count: 3 }, { id: 'b', count: 5 }, { id: 'c', count: 1 }];
    expect(atLeastCrafts(queue, wanted)).toEqual(raised);
    expect(atLeastCrafts(raised, wanted)).toEqual(raised);
    // Named twice it is not two wishes, and nothing is queued for none
    expect(atLeastCrafts([], [{ id: 'a', count: 1 }, { id: 'a', count: 4 }, { id: 'b', count: 0 }])).toEqual([{ id: 'a', count: 4 }]);
    // A full queue still takes more of what is in it
    const full = Array.from({ length: MAX_CRAFT_KINDS }, (_, index) => ({ id: String(index), count: 1 }));
    expect(atLeastCrafts(full, [{ id: 'new', count: 1 }, { id: '7', count: 2 }])).toEqual(full.map((entry) => (entry.id === '7' ? { id: '7', count: 2 } : entry)));
  });

  it('puts back only what is not in it again, in front, and as much as there is room for', () => {
    const removed = [{ id: 'a', count: 3 }, { id: 'b', count: 1 }, { id: 'c', count: 2 }];
    expect(putBackCrafts([], removed)).toEqual({ entries: removed, leftOut: 0 });
    expect(putBackCrafts([{ id: 'new', count: 1 }, { id: 'b', count: 9 }], removed))
      .toEqual({ entries: [removed[0], removed[2], { id: 'new', count: 1 }, { id: 'b', count: 9 }], leftOut: 0 });
    const full = Array.from({ length: MAX_CRAFT_KINDS }, (_, index) => ({ id: String(index), count: 1 }));
    expect(putBackCrafts([{ id: 'new', count: 1 }], full)).toEqual({ entries: [...full.slice(0, -1), { id: 'new', count: 1 }], leftOut: 1 });
    expect(putBackCrafts(full, removed)).toEqual({ entries: full, leftOut: 3 });
  });

  it('moves within its ends', () => {
    const entries = [{ id: 'a', count: 1 }, { id: 'b', count: 1 }];
    expect(moveCraft(entries, 'b', -1).map(({ id }) => id)).toEqual(['b', 'a']);
    expect(moveCraft(entries, 'a', -1)).toEqual(entries);
    expect(moveCraft(entries, 'x', 1)).toEqual(entries);
  });

  it('loses what was made', () => {
    const entries = [{ id: 'a', count: 3 }, { id: 'b', count: 1 }];
    expect(takeCrafted(entries, 'a', 2)).toEqual([{ id: 'a', count: 1 }, { id: 'b', count: 1 }]);
    expect(takeCrafted(entries, 'b', 1)).toEqual([{ id: 'a', count: 3 }]);
  });

  it('is worked on for now when this device cannot keep it, and the player is told', async () => {
    vi.stubGlobal('localStorage', undefined);
    const { atLeast, setCount } = useCraftQueueStore.getState();
    atLeast([{ id: chair, count: 1 }]);
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    await vi.waitFor(() => expect(mocks.toast.error).toHaveBeenCalledWith('common.deviceSaveFailed', { id: 'common.deviceSaveFailed' }));
    // The next change goes on from there, and saves it all once that is possible again
    atLeast([{ id: sofa, count: 2 }]);
    const storage = memory();
    vi.stubGlobal('localStorage', storage);
    setCount(chair, 4);
    expect(JSON.parse(storage.getItem(CRAFT_QUEUE_KEY)!).entries).toEqual([{ id: chair, count: 4 }, { id: sofa, count: 2 }]);
  });

  it('previews all craftable wishes, including furniture already queued', () => {
    const shop = String(byName('布艺小方凳').id); // sold, not crafted
    const wishes = { [chair]: { count: 2 }, [sofa]: { count: 1 }, [shop]: { count: 4 } };
    const wanted = craftWishes(furnitureCatalog, wishes);
    expect(wanted).toHaveLength(2);
    expect(wanted).toContainEqual({ id: sofa, count: 1 });
    expect(wanted).toContainEqual({ id: chair, count: 2 });
  });
});

describe('what the backpack is enough for', () => {
  it('gives a shared material to the pieces in the order of the queue', () => {
    const { possible, materials } = estimateCrafts(
      furnitureCatalog, [{ id: chair, count: 2 }, { id: chair + 'x', count: 1 }], planting({ [ORE]: ORE_EACH * 2 + 1 }));
    expect(possible.get(chair)).toBe(2);
    expect(materials).toEqual([{ name: furnitureCatalog.materialName(ORE), need: ORE_EACH * 2, have: ORE_EACH * 2 + 1, more: false, short: false }]);
    expect(estimateCrafts(furnitureCatalog, [{ id: chair, count: 5 }], planting({ [ORE]: ORE_EACH * 2 + 1 })).possible.get(chair)).toBe(2);
  });

  it('has none of what the scanned tab does not show, and says nothing without a scan or a clear number', () => {
    const queue = [{ id: chair, count: 1 }];
    expect(estimateCrafts(furnitureCatalog, queue, planting({})).possible.get(chair)).toBe(0);
    expect([null, partlyKnown()].map((inventory) => estimateCrafts(furnitureCatalog, queue, inventory).possible.get(chair))).toEqual([null, null]);
    expect(estimateCrafts(furnitureCatalog, queue, planting({ [ORE]: null })).possible.get(chair)).toBeNull();
    expect(estimateCrafts(furnitureCatalog, [{ id: 'gone', count: 1 }], planting({})).possible.get('gone')).toBeNull();
  });

  it('asks the creatures tab about insects and fish', () => {
    const isInsect = (id: string) => getMaterialById(Number(id))?.category === 'terrestrial';
    const piece = furnitureCatalog.items.find(({ craft }) => Object.keys(craft ?? {}).some(isInsect))!;
    const insect = furnitureCatalog.materialName(Object.keys(piece.craft!).find(isInsect)!);
    const have = (inventory: Inventory) => estimateCrafts(furnitureCatalog, [{ id: String(piece.id), count: 1 }], inventory)
      .materials.find(({ name }) => name === insect)!.have;
    const doubtful = partlyKnown({}, { looks: { planting: scanOf(), creatures: scanOf({ unknown: 1 }) } });
    expect([planting({}), doubtful, afterScans({ planting: {}, creatures: {} })].map(have)).toEqual([null, null, 0]);
  });

  it('is not enough when one material is missing for sure, though another is not known', () => {
    // 鱼形沙包 takes 碎木 and 碎石, which were looked for, and a 食蚊鱼 of a tab nobody opened.
    const id = String(byName('鱼形沙包').id);
    const possible = (count: number) => estimateCrafts(furnitureCatalog, [{ id, count: 1 }],
      planting(count ? { [idOf('碎木')]: count, [idOf('碎石')]: count } : {})).possible.get(id);
    expect([0, 4, 5].map(possible)).toEqual([0, 0, null]);
  });

  it('is enough when what was read of a material is, though another cell of it was not', () => {
    const [id, lily] = [String(byName('百合盆栽').id), idOf('白百合')]; // 白百合 ×5
    const possible = (count: number) =>
      estimateCrafts(furnitureCatalog, [{ id, count: 2 }], inventoryOf({ [lily]: [{ count, unread: true }] })).possible.get(id);
    expect([9, 10].map(possible)).toEqual([null, 2]);
  });

  it('counts the event material a scan found, and does not know that there is none when it was not seen', () => {
    const tower = byName('人和家顺红包塔'); // 新春红包封面 ×3
    const possible = (counts: Record<string, number>) =>
      estimateCrafts(furnitureCatalog, [{ id: String(tower.id), count: 3 }], planting(counts)).possible.get(String(tower.id));
    expect(possible({ 30032: 6 })).toBe(2);
    // No list says on which tab it would be.
    expect(possible({})).toBeNull();
  });

  it('takes neither an old number for stock nor a cell that was not recognized for none', () => {
    const possible = (inventory: Inventory) => {
      const estimate = estimateCrafts(furnitureCatalog, [{ id: chair, count: 2 }], inventory);
      return [estimate.possible.get(chair), estimate.materials[0].have];
    };
    expect(possible(partlyKnown({ [ORE]: [ORE_EACH * 2] }))).toEqual([2, ORE_EACH * 2]);
    expect(possible(partlyKnown({ [ORE]: [{ old: ORE_EACH * 2 }] }))).toEqual([null, null]);
    expect(possible(partlyKnown())).toEqual([null, null]);
    expect(possible(planting({}))).toEqual([0, 0]);
  });
});

describe('what the queue earns', () => {
  const id = (name: string) => String(byName(name).id);
  const [BRIDGE, SEAT, TOWER] = [id('绿意铁桥'), id('红橡木软垫单人椅'), id('人和家顺红包塔')]; // +120, -70 and a material without a price

  it('is worked out for every entry and for all of them, for as many pieces as are to be made', () => {
    const { profits, total, unpriced } = craftEarnings(furnitureCatalog, [{ id: BRIDGE, count: 3 }, { id: SEAT, count: 2 }]);
    expect([...profits]).toEqual([[BRIDGE, 120], [SEAT, -70]]);
    expect(total).toEqual({ sell: 3 * 720 + 2 * 80, materials: 3 * 600 + 2 * 150, starred: false });
    expect(unpriced).toBe(0);
  });

  it('leaves out what cannot be worked out, and says how many', () => {
    const one = craftEarnings(furnitureCatalog, [{ id: TOWER, count: 2 }, { id: BRIDGE, count: 1 }]);
    expect([one.profits.get(TOWER), one.total?.sell, one.unpriced]).toEqual([null, 720, 1]);
    expect(craftEarnings(furnitureCatalog, [{ id: TOWER, count: 2 }])).toMatchObject({ total: null, unpriced: 1 });
  });
});

it('takes only well-formed lines of a report', () => {
  expect(craftLines([line(chair, 1, 2, 'working'), { ...line(sofa, 0, 1, 'dancing') }, { id: 1 }, null])).toEqual([line(chair, 1, 2, 'working')]);
  expect(craftLines(null)).toEqual([]);
});

it('knows what was seen as owned, by name, and what was just made', () => {
  const report = { crafted: ['灿烂月亮椅', '不认识的家具', 3], carried: ['灿烂月亮椅'], queue: [line(sofa, 1, 2, 'short'), { ...line(sofa, 1, 1, 'done'), id: 'gone' }] };
  expect([...craftSeen(furnitureCatalog, report)].sort()).toEqual([chair, sofa].sort());
  expect(craftSeen(furnitureCatalog, { crafted: 'x' }).size + craftSeen(furnitureCatalog, null).size).toBe(0);
});

describe('a run', () => {
  type Run = Parameters<typeof import('@/runs/workbenchTask').runWorkbenchTask>[0];

  it('sends the queue by its game names and takes off what was made, once', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 3 }, { id: sofa, count: 1 }]);
    const reports = [
      { status: 'running', lines: ['a'], queue: [line(chair, 1, 3, 'working'), line(sofa, 0, 1, 'waiting')] },
      { status: 'running', lines: ['a', 'b'], queue: [line(chair, 1, 3, 'working'), line(sofa, 0, 1, 'waiting')] },
      { status: 'succeeded', lines: ['a', 'b', 'end'], queue: [line(chair, 2, 3, 'short', { 陨星矿石: 10 }), line(sofa, 1, 1, 'done')] },
    ];
    mocks.apiGet.mockImplementation(async () => (reports.length > 1 ? reports.shift() : reports[0]));
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      expect(run).toMatchObject({ entry: 'Obsyc_CraftQueue', params: { queue: [{ id: chair, name: '灿烂月亮椅', count: 3 }, { id: sofa, name: '灿烂星双人椅', count: 1 }] } });
      expect(run.params.session).toMatch(/^[a-f0-9]{32}$/);
      await run.onSubmit!('run-1');
      await run.poll!();
      expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 2 }, { id: sofa, count: 1 }]);
      await run.poll!();
      expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 2 }, { id: sofa, count: 1 }]);
      await run.onSuccess!();
    });
    await startCraftQueue(furnitureCatalog);
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    expect(useCraftRun.getState()).toMatchObject({ busy: false, lines: ['a', 'b', 'end'] });
    expect(mocks.toast.success).toHaveBeenCalledWith('end');
  });

  it('takes off what was made before a stop, too', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 3 }]);
    mocks.apiGet.mockResolvedValue({ status: 'stopped', lines: ['stopped'], queue: [line(chair, 2, 3, 'failed')] });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      await run.onSubmit!('run-1');
      stopCraftQueue();
      expect(run.signal.aborted).toBe(true);
      run.onError!('whatever', true);
    });
    await startCraftQueue(furnitureCatalog);
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    expect(useCraftRun.getState()).toMatchObject({ busy: false, stopping: false, lines: ['stopped', 'craftQueue.stopped'] });
  });

  it('marks as collected what the cards showed and what was made, and unmarks nothing', async () => {
    marksHost.mark('furniture', [chair]);
    const bed = String(byName('野风床').id);
    useCraftQueueStore.getState().atLeast([{ id: sofa, count: 1 }]);
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['end'], account: ACCOUNT, queue: [line(sofa, 1, 1, 'done')], crafted: ['野风床'], carried: [] });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => run.onSuccess!());
    await startCraftQueue(furnitureCatalog);
    expect(marksHost.marked('furniture').sort()).toEqual([chair, sofa, bed].sort());
    expect(useCraftRun.getState()).toMatchObject({ collected: 2, whose: null });
  });

  it('has the pages show whose game it was, also when there was nothing new to mark, and leaves them alone when nobody can say', async () => {
    const picked = () => useAccounts.getState().picked;
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => run.onSuccess!());
    const ends = async (account: string | null) => {
      useAccounts.setState({ picked: 'CN:9', inUse: ACCOUNT });
      useCraftQueueStore.getState().atLeast([{ id: sofa, count: 1 }]);
      mocks.apiGet.mockResolvedValue({ status: 'stopped', lines: ['end'], account, queue: [line(sofa, 0, 1, 'waiting')], crafted: [], carried: [] });
      await startCraftQueue(furnitureCatalog);
      return picked();
    };
    expect([await ends(ACCOUNT), await ends('CN:2'), await ends(null)]).toEqual([null, 'CN:2', 'CN:9']);
  });

  it('leaves the queue alone when there is no report', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 3 }]);
    mocks.apiGet.mockRejectedValue(new Error('offline'));
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => run.onError!('no game', false));
    await startCraftQueue(furnitureCatalog);
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 3 }]);
    expect(useCraftRun.getState().lines.slice(-1)).toEqual(['no game']);
  });

  it('reads one report at a time, and another once the task has ended, whatever comes of the one before it', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 3 }]);
    const answers: ((value: unknown) => void)[] = [];
    mocks.apiGet.mockImplementation(() => new Promise((resolve) => { answers.push(resolve); }));
    const report = (made: number, status: string) => ({ status, lines: [`made ${made}`], queue: [line(chair, made, 3, 'working')] });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      expect(run).toMatchObject({ instanceId: 'obsyc-craft-queue', taskName: 'craft_queue', label: 'craftQueue.task', allowWeb: true, pollIntervalMs: 750 });
      await run.onSubmit!('run-1');
      const asked = [run.poll!(), run.poll!()];
      expect(answers).toHaveLength(1);
      const reason = run.failureDetail!();
      expect(answers).toHaveLength(2);
      answers[1](report(2, 'failed'));
      run.onError!(await reason, false);
      answers[0](report(1, 'running'));
      await Promise.all(asked);
      expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
      expect(useCraftRun.getState()).toMatchObject({ busy: true, lines: ['made 2'] });
    });
    const running = startCraftQueue(furnitureCatalog);
    await vi.waitFor(() => expect(answers).toHaveLength(3));
    await startCraftQueue(furnitureCatalog);
    dismissCraftRun();
    answers[2](report(2, 'failed'));
    await running;
    expect(mocks.runWorkbenchTask).toHaveBeenCalledOnce();
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    expect(useCraftRun.getState()).toMatchObject({ busy: false, lines: ['made 2'] });
    dismissCraftRun();
    expect(useCraftRun.getState()).toMatchObject({ lines: [], progress: [], collected: 0 });
  });

  it('shows nothing of the one before once it begins', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }]);
    useCraftRun.setState({ lines: ['an old line'], progress: [line(sofa, 1, 1, 'done')] as never, collected: 3, whose: 'other' });
    mocks.apiGet.mockResolvedValue(null);
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      expect(useCraftRun.getState()).toEqual({ busy: true, stopping: false, lines: ['craftQueue.connecting'], progress: [], collected: 0, whose: null });
      run.onError!('no game', false);
    });
    await startCraftQueue(furnitureCatalog);
    expect(useCraftRun.getState().lines).toEqual(['craftQueue.connecting', 'no game']);
  });

  it('is no success when the report does not say so', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 3 }]);
    mocks.apiGet.mockResolvedValue({ status: 'running', lines: ['half'], queue: [] });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess!());
    await startCraftQueue(furnitureCatalog);
    expect(useCraftRun.getState().lines).toEqual(['half', 'craftQueue.failed']);
    expect(mocks.toast.success).not.toHaveBeenCalled();
  });

  it('starts nothing without a queue', async () => {
    await startCraftQueue(furnitureCatalog);
    expect(mocks.runWorkbenchTask).not.toHaveBeenCalled();
  });
});

describe('the tab', () => {
  let dom: ReturnType<typeof makeWorkbenchDom>;
  let root: Root;
  beforeEach(async () => {
    dom = makeWorkbenchDom();
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    vi.stubGlobal('document', dom.document);
    vi.stubGlobal('window', dom.document.defaultView);
    const { createRoot } = await import('react-dom/client');
    root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
  });
  afterEach(async () => {
    await React.act(async () => root.unmount());
    vi.unstubAllGlobals();
  });
  const onOpen = vi.fn();
  const show = () => React.act(async () => root.render(React.createElement(CraftQueuePanel, { catalog: furnitureCatalog, onOpen })));
  const elements = () => dom.document.body.elements() as WorkbenchElement[];
  const at = (attribute: string, value?: string) =>
    elements().find((element) => element.getAttribute(attribute) !== null && (value === undefined || element.getAttribute(attribute) === value))!;
  const text = () => dom.document.body.textContent;

  it('saves the current quantities and order directly from the queue heading without replacing it', async () => {
    const batch = [{ id: sofa, count: 4 }, { id: chair, count: 2 }];
    queueUp(batch);
    await show();
    await React.act(async () => at('data-craft-save-current').click());
    expect(at('data-preset-current').textContent).toContain('kinds=2,pieces=6');
    await React.act(async () => at('data-preset-name').input('庭院'));
    await React.act(async () => { elements().find(el => el.localName === 'form')!.dispatchEvent(new WorkbenchEvent('submit')); });
    expect(at('data-preset-name')).toBeUndefined();
    expect(useCraftQueueStore.getState().entries).toEqual(batch);
    await React.act(async () => { useCraftQueueStore.getState().setCount(chair, 1); });
    expect(craftPresets.read()['庭院']).toEqual(batch);
    await React.act(async () => at('data-craft-save-current').click());
    expect(at('data-preset-load')).toBeUndefined();
    expect(at('data-preset-delete')).toBeUndefined();
    await React.act(async () => at('data-preset-update', '庭院').click());
    expect(craftPresets.read()['庭院']).toEqual(batch);
    await React.act(async () => at('data-preset-confirm').click());
    expect(craftPresets.read()['庭院'][1].count).toBe(1);
  });

  it('saves the current queue, previews a selection and replaces only on request', async () => {
    const batch = [{ id: sofa, count: 3 }, { id: chair, count: 7 }];
    queueUp(batch);
    await show();
    const click = (attr: string, value?: string) => React.act(async () => at(attr, value).click());
    await click('data-craft-presets');
    await React.act(async () => at('data-preset-name').input('  客厅  '));
    expect(at('data-preset-save').getAttribute('disabled')).toBeNull();
    await React.act(async () => { elements().find(el => el.localName === 'form')!.dispatchEvent(new WorkbenchEvent('submit')); });
    expect(craftPresets.read()['客厅']).toEqual(batch);
    await click('data-preset-load', '客厅');
    await click('data-craft-pick', sofa);
    expect(useCraftQueueStore.getState().entries).toEqual(batch);
    await click('data-craft-replace');
    expect(useCraftQueueStore.getState().entries).toEqual([batch[1]]);
    expect(craftPresets.read()['客厅']).toEqual(batch);
    await click('data-craft-presets');
    await click('data-preset-update', '客厅');
    expect(craftPresets.read()['客厅']).toEqual(batch);
    await click('data-preset-confirm');
    expect(craftPresets.read()['客厅']).toEqual([batch[1]]);
    await click('data-preset-delete', '客厅');
    await click('data-preset-confirm');
    expect(craftPresets.read()).toEqual({});
    expect(useCraftQueueStore.getState().entries).toEqual([batch[1]]);
  });

  const amount = (id: string) => at('data-craft-import-row', id).elements('input')[0];

  it('keeps quantities local until confirmed, even when a row is unchecked and rechecked', async () => {
    const batch = [{ id: chair, count: 5 }];
    queueUp(batch);
    useWishlistStore.setState({ record: readRecord({ wishes: { [chair]: { count: 3 } } }) });
    await show();
    const click = (key: string) => React.act(async () => at(key).click());
    await click('data-craft-from-wishes');
    expect(at('data-craft-current').textContent).toContain('kinds=1,pieces=5');
    expect(at('data-craft-selected').textContent).toContain('kinds=1,pieces=3');
    expect(text()).not.toContain('craftQueue.mergeNote(');
    await React.act(async () => amount(chair).input('1000'));
    expect(at('data-craft-selected').textContent).toContain(`pieces=${MAX_CRAFT_COUNT}`);
    await React.act(async () => amount(chair).input('0'));
    expect(at('data-craft-selected').textContent).toContain('pieces=1');
    await click('data-craft-pick');
    expect(at('data-craft-current').textContent).toContain('kinds=1,pieces=5');
    expect(at('data-craft-selected').textContent).toContain('kinds=0,pieces=0');
    expect(amount(chair).getAttribute('disabled')).not.toBeNull();
    expect(at('data-craft-merge').getAttribute('disabled')).not.toBeNull();
    await click('data-craft-pick');
    expect(at('data-craft-selected').textContent).toContain('pieces=1');
    await click('data-craft-cancel');
    expect(useCraftQueueStore.getState().entries).toEqual(batch);
    await click('data-craft-from-wishes');
    expect(at('data-craft-selected').textContent).toContain('pieces=3');
    await React.act(async () => amount(chair).input('2'));
    await click('data-craft-replace');
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 2 }]);
    expect(useWishlistStore.getState().record?.wishes[chair].count).toBe(3);
  });

  it('discards the open preview on an account change, even when switching back', async () => {
    const record = readRecord({ wishes: { [chair]: { count: 4 } } });
    useWishlistStore.setState({ record });
    await show();
    await React.act(async () => at('data-craft-from-wishes').click());
    await React.act(async () => amount(chair).input('8'));
    await React.act(async () => useWishlistStore.setState({ record: { ...record, accountKey: 'CN:2' } }));
    expect(at('data-craft-selected')).toBeUndefined();
    await React.act(async () => useWishlistStore.setState({ record }));
    expect(at('data-craft-selected')).toBeUndefined();
    expect(useCraftQueueStore.getState().entries).toEqual([]);
  });

  it('keeps separate drafts for full and missing quantities without deducting stock twice', async () => {
    const wishes = { [chair]: { count: 4 }, [sofa]: { count: 2 } };
    useWishlistStore.setState({ record: readRecord({ wishes }) });
    useBackpack.setState({ record: readRecord({ inventory: afterScans({ furniture: { [chair]: 4, [sofa]: 1 } }) }) });
    await show();
    await React.act(async () => at('data-craft-from-wishes').click());
    expect(at('data-craft-current')).toBeUndefined();
    expect(text()).not.toContain('craftQueue.mergeNote');
    expect(at('data-craft-selected').textContent).toContain('pieces=6');
    await React.act(async () => amount(sofa).input('7'));
    await React.act(async () => at('data-craft-deduct').click());
    expect(at('data-craft-selected').textContent).toContain('pieces=1');
    expect(at('data-craft-pick', chair)).toBeUndefined();
    const plus = at('data-craft-import-row', sofa).elements('button')
      .find(el => el.getAttribute('aria-label')?.startsWith('cropWorkbench.increaseCount'))!;
    await React.act(async () => plus.click());
    await React.act(async () => at('data-craft-deduct').click());
    expect(at('data-craft-selected').textContent).toContain('pieces=11');
    await React.act(async () => at('data-craft-deduct').click());
    expect(at('data-craft-selected').textContent).toContain('pieces=2');
    await React.act(async () => at('data-craft-merge').click());
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: sofa, count: 2 }]);
    expect(useWishlistStore.getState().record?.wishes).toEqual(wishes);
  });

  it('fills an empty queue from the wishlist and shows what is short', async () => {
    useWishlistStore.setState({ record: readRecord({ wishes: { [chair]: { count: 3 } } }) });
    useBackpack.setState({ record: readRecord({ inventory: planting({ [ORE]: ORE_EACH }) }) });
    await show();
    expect(at('data-craft-empty')).toBeDefined();
    expect(at('data-craft-run').getAttribute('disabled')).not.toBeNull();
    await React.act(async () => at('data-craft-from-wishes').click());
    expect(useCraftQueueStore.getState().entries).toEqual([]);
    await React.act(async () => at('data-craft-merge').click());
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 3 }]);
    expect(text()).toContain('craftQueue.enoughFor(count=1)');
    expect(text()).toContain(`${ORE_EACH} / ${ORE_EACH * 3}`);
    expect(at('data-craft-run').getAttribute('disabled')).toBeNull();
  });

  it('can be started with an empty queue only to settle the run before it', async () => {
    const startable = () => at('data-craft-run').getAttribute('disabled') === null;
    const { atLeast, begin, remove, finish } = useCraftQueueStore.getState();
    await show();
    expect(startable()).toBe(false);
    await React.act(async () => {
      atLeast([{ id: chair, count: 1 }]);
      await begin('a'.repeat(32), 'run-1', [{ id: chair, count: 1 }]);
      remove(chair);
    });
    expect([useCraftQueueStore.getState().entries, startable()]).toEqual([[], true]);
    await React.act(async () => finish('a'.repeat(32)));
    expect(startable()).toBe(false);
  });

  it('claims nothing of a wishlist and a backpack that could not be read', async () => {
    queueUp([{ id: chair, count: 1 }]);
    useWishlistStore.setState({ record: null });
    const wishes = () => at('data-craft-from-wishes');
    await show();
    expect([wishes().textContent, wishes().getAttribute('disabled') !== null]).toEqual(['craftQueue.fromWishlist(kinds=?)', true]);
    expect(text()).toContain(`×${ORE_EACH}`);
    expect(text()).not.toContain('craftQueue.notScanned');
    await React.act(async () => {
      useWishlistStore.setState({ record: readRecord({ wishes: {} }) });
      useBackpack.setState({ record: readRecord({ inventory: partlyKnown() }) });
    });
    expect([wishes().textContent, wishes().getAttribute('disabled') !== null]).toEqual(['craftQueue.fromWishlist(kinds=0)', true]);
    expect(text()).toContain('craftQueue.notScanned');
  });

  it('clears the queue at once and can take it back', async () => {
    queueUp([{ id: chair, count: 3 }]);
    await show();
    await React.act(async () => at('data-craft-clear').click());
    expect(useCraftQueueStore.getState().entries).toEqual([]);
    const tower = String(byName('人和家顺红包塔').id);
    await React.act(async () => useCraftQueueStore.getState().atLeast([{ id: tower, count: 1 }]));
    await React.act(async () => mocks.toast.success.mock.lastCall![1].action.onClick());
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 3 }, { id: tower, count: 1 }]);
    await React.act(async () => useCraftRun.setState({ busy: true }));
    expect(at('data-craft-clear')).toBeUndefined();
    await React.act(async () => useCraftRun.setState({ busy: false }));
    // A run that is not settled takes off what it makes: with the queue taken back, that would be made again.
    await React.act(async () => useCraftQueueStore.getState().begin('a', 'b', useCraftQueueStore.getState().entries));
    expect(at('data-craft-clear')).toBeUndefined();
    await React.act(async () => useCraftQueueStore.getState().finish('a'));
    expect(at('data-craft-clear')).toBeDefined();
  });

  it('says how many of a cleared queue did not fit in any more', async () => {
    const full = Array.from({ length: MAX_CRAFT_KINDS }, (_, index) => ({ id: `old-${index}`, count: 1 }));
    queueUp(full);
    await show();
    await React.act(async () => at('data-craft-clear').click());
    await React.act(async () => useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }, { id: 'old-0', count: 9 }]));
    await React.act(async () => mocks.toast.success.mock.lastCall![1].action.onClick());
    expect(useCraftQueueStore.getState().entries).toEqual([...full.slice(1, -1), { id: chair, count: 1 }, { id: 'old-0', count: 9 }]);
    expect(mocks.toast.info.mock.calls).toEqual([[`craftQueue.notAllBack(count=1,max=${MAX_CRAFT_KINDS})`]]);
  });

  it.each([
    ['is starting', () => useCraftRun.setState({ busy: true })],
    ['is not settled', () => useCraftQueueStore.getState().begin('a', 'b', [{ id: chair, count: 1 }])],
  ])('does not bring a cleared queue back while another run %s, or what that one makes would be made again', async (_, starts) => {
    queueUp([{ id: chair, count: 3 }]);
    await show();
    await React.act(async () => at('data-craft-clear').click());
    const { onClick: undo } = mocks.toast.success.mock.lastCall![1].action;
    await React.act(async () => useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }]));
    await React.act(async () => void await starts());
    await React.act(async () => undo());
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    expect(mocks.toast.info).toHaveBeenCalledWith('craftQueue.busyTip');
  });

  it('sums up the materials in one row above the entries, without a number nobody can place', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }]);
    useBackpack.setState({ record: readRecord({ inventory: afterScans({ furniture: { [chair]: 2 } }) }) });
    await show();
    const rows = elements().filter((element) => ['data-craft-total', 'data-craft-row'].some((name) => element.getAttribute(name) !== null));
    expect(rows.map((row) => row.getAttribute('data-craft-row'))).toEqual([null, chair]);
    expect(rows[0].textContent).toContain(`陨星矿石×${ORE_EACH}`);
    expect(text()).not.toMatch(/craftQueue\.queue ·/);
    expect(at('data-bag-count', '2')).toBeDefined();
  });

  it('writes the profit of every entry and of the whole queue, and follows the counts', async () => {
    const tower = String(byName('人和家顺红包塔').id);
    const bridge = String(byName('绿意铁桥').id);
    queueUp([{ id: bridge, count: 2 }, { id: tower, count: 1 }]);
    await show();
    const profits = () => elements().filter((element) => element.getAttribute('data-craft-profit') !== null).map((element) => element.textContent);
    expect(profits()).toEqual(['craftQueue.profitEach(profit=+120)craftQueue.profitAll(profit=+240)', 'craftQueue.profitUnknown']);
    const total = () => at('data-craft-earnings');
    expect(total().textContent).toBe('craftQueue.profitTotal(profit=+240)');
    expect(total().getAttribute('data-mp-tooltip')).toBe('handbook.living.profitValue(profit=+240,sell=1440,materials=1200)');
    expect(at('data-craft-notes').textContent).toContain('craftQueue.earningsUnpriced(count=1)');
    await React.act(async () => useCraftQueueStore.getState().setCount(bridge, 1));
    expect(profits()[0]).toBe('craftQueue.profitAll(profit=+120)'); // each and all are the same
    await React.act(async () => useCraftQueueStore.getState().setCount(bridge, 3));
    expect(profits()[0]).toContain('profitAll(profit=+360)');
    expect(total().textContent).toContain('profit=+360');
    // Gold is for what earns something.
    const sofa = String(byName('红橡木软垫单人椅').id);
    await React.act(async () => queueUp([{ id: bridge, count: 1 }, { id: sofa, count: 1 }]));
    const gold = elements().filter((element) => element.getAttribute('data-craft-profit') !== null).map((element) => element.className.includes('gold'));
    expect(gold).toEqual([true, false]);
  });

  it('says that a count is not certain, but only once the backpack was scanned', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }]);
    await show();
    expect(text()).toContain(`×${ORE_EACH}`);
    const why = () => elements().filter((element) => element.getAttribute('data-mp-tooltip') === 'craftQueue.unsureNote').map((element) => element.textContent);
    expect(why()).toEqual([]);
    await React.act(async () => useBackpack.setState({ record: readRecord({ inventory: partlyKnown({}, { looks: { planting: scanOf({ unknown: 1 }) } }) }) }));
    expect(why()).toEqual([`? / ${ORE_EACH}`]);
    expect(at('data-craft-possible')).toBeUndefined();
    // So many were counted, and a stack that nobody recognized may be more of it
    const counted = { [ORE]: [{ count: ORE_EACH - 1, sure: true, maybe: true as const, at: AT }] };
    await React.act(async () => useBackpack.setState({ record: readRecord({ inventory: partlyKnown(counted, { looks: { planting: scanOf({}) } }) }) }));
    expect(why()).toEqual([`${ORE_EACH - 1}+ / ${ORE_EACH}`]);
    expect([at('data-craft-possible'), at('data-craft-short')]).toEqual([undefined, undefined]);
    await React.act(async () => useBackpack.setState({ record: readRecord({ inventory: planting({}) }) }));
    expect(text()).toContain(`0 / ${ORE_EACH}`);
    expect(why()).toEqual([]);
    // Some other material entered by hand is no scan.
    await React.act(async () => useBackpack.setState({ record: readRecord({ inventory: partlyKnown({ 1: [{ count: 2, sure: true, typed: true, at: AT }] }) }) }));
    expect(text()).toContain(`×${ORE_EACH}`);
    expect(text()).toContain('craftQueue.notScanned');
    expect(why()).toEqual([]);
  });

  it('adds a piece from the search, and only pieces one can craft', async () => {
    await show();
    await React.act(async () => at('data-craft-search').input('灿烂月亮椅'));
    await React.act(async () => at('data-craft-result', chair).click());
    expect(useCraftQueueStore.getState().entries).toEqual([{ id: chair, count: 1 }]);
    await React.act(async () => at('data-craft-search').input('布艺小方凳'));
    expect(text()).toContain('craftQueue.noMatch');
  });

  it('warns about a piece that may have been made, and locks the queue while it runs', async () => {
    useCraftQueueStore.getState().atLeast([{ id: chair, count: 1 }]);
    useCraftRun.setState({ lines: ['stopped here'], progress: [line(chair, 0, 1, 'unknown')] as never });
    await show();
    expect(text()).toContain('craftQueue.unknownNote');
    expect(text()).not.toContain('craftQueue.account');
    for (const whose of ['other', 'unknown'] as const) {
      await React.act(async () => useCraftRun.setState({ whose }));
      expect(text()).toContain(`craftQueue.account.${whose}`);
    }
    await React.act(async () => useCraftRun.setState({ busy: true }));
    expect(at('data-craft-run').getAttribute('data-craft-run')).toBe('running');
    expect(at('data-craft-from-wishes').getAttribute('disabled')).not.toBeNull();
  });

  it('opening the furniture page settles a run that a page before it had started', async () => {
    queueUp([{ id: chair, count: 4 }]);
    await useCraftQueueStore.getState().begin('a'.repeat(32), 'run-1', [{ id: chair, count: 4 }]);
    useCraftQueueStore.getState().take('a'.repeat(32), [{ id: chair, made: 1 }]);
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['end'], queue: [line(chair, 3, 4, 'short')] });
    const page = (open: boolean) => React.act(async () => root.render(React.createElement(FurnitureWorkbenchModal, { open, onClose: vi.fn() })));
    await page(false);
    expect(mocks.apiGet).not.toHaveBeenCalled();
    await page(true);
    await vi.waitFor(() => expect(useCraftRun.getState()).toMatchObject({ busy: false, lines: ['end'] }));
    expect(useCraftQueueStore.getState()).toMatchObject({ entries: [{ id: chair, count: 1 }], unsettled: null });
  });
});
