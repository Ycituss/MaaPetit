import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  apiGet: vi.fn(),
  runWorkbenchTask: vi.fn(),
  readBackpack: vi.fn(),
  /** Reloads the counts, as a client is told to when another one saves. */
  saved: [] as (() => void)[],
  toast: { success: vi.fn(), error: vi.fn() },
}));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('@/utils/hostClient', async () => (await import('./stubs/marksHost')).withMarks((await import('./stubs/accountRecord')).withRecords({
  read: (_record, account) => mocks.readBackpack(account),
  watch: (event, refresh) => { if (event === 'account-record-changed') mocks.saved.push(refresh); },
})));
vi.mock('@/runs/workbenchTask', () => ({ runWorkbenchTask: mocks.runWorkbenchTask }));
vi.mock('sonner', () => ({ toast: mocks.toast }));
vi.mock('@/i18n', () => ({ default: { t: (key: string) => key } }));

import { lastRead } from '@/records/account/accountRecord';
import { showAccount, useAccounts } from '@/records/account/shownAccount';
import { loadBackpack, useBackpack } from '@/records/inventory/backpackStore';
import { presetBackpackSection, startBackpackScan, stopBackpackScan, toggleBackpackSection, useBackpackScan } from '@/flows/backpackScan';
import { loadLivingCatalogs } from '@/catalog/livingCatalogs';
import { loadMarks, marked, useMarksStore } from '@/records/marks/handbookMarksStore';
import { clothingCatalog } from '@/catalog/clothingCatalog';
import type { Inventory } from '@/records/inventory/inventory';
import { furnitureCatalog } from '@/catalog/furnitureCatalog';
import type { LivingCatalog } from '@/catalog/livingCatalog';
import { DEFAULT_LIVING_FILTERS, filterLiving } from '@/records/living/livingFilters';
import { EMPTY_NEIGHBOR_GIFT_FILTER } from '@/catalog/neighborGifts';
import { neighborVersionId } from '@/catalog/neighborVersion';
import { accountsOf, forget, readRecord, toldRecord } from './stubs/accountRecord';
import { inventoryOf, scanOf, told } from './stubs/inventory';
import { freshMarks } from './stubs/marks';
import { marksHost } from './stubs/marksHost';

const idOf = (catalog: LivingCatalog, name: string) => String(catalog.items.find((item) => item.name === name)!.id);
const chair = idOf(furnitureCatalog, '灿烂月亮椅');
const stool = idOf(furnitureCatalog, '布艺小方凳');
const ACCOUNT = 'CN:500000001';
const OTHER = 'CN:500000002';
const view = (inventory: Inventory, account = ACCOUNT, active = ACCOUNT) => toldRecord(account, { inventory }, { accounts: accountsOf([ACCOUNT, OTHER], active) });
const UNREAD = { unread: true } as const;

beforeEach(async () => {
  vi.clearAllMocks();
  const stored = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
    removeItem: (key: string) => void stored.delete(key),
  });
  vi.stubGlobal('window', new EventTarget());
  useBackpackScan.setState({ busy: false, stopping: false, sections: ['furniture'], lines: [] });
  forget(useBackpack);
  freshMarks();
  marksHost.accounts = [ACCOUNT, OTHER];
  await loadLivingCatalogs(['furniture', 'clothing']);
});

describe('the handbook', () => {
  const names = (catalog: LivingCatalog, inBag?: (id: string) => boolean, neighborOnly = false) => filterLiving(
    catalog, { ...DEFAULT_LIVING_FILTERS, progress: 'bag', neighborOnly }, new Set(), 'zh-CN', EMPTY_NEIGHBOR_GIFT_FILTER, inBag,
  ).map(({ name }) => name);

  it('can show only what is in the backpack', () => {
    expect(names(furnitureCatalog, (id) => [stool, chair].includes(id)).sort()).toEqual(['布艺小方凳', '灿烂月亮椅']);
    expect(names(furnitureCatalog)).toEqual([]);
  });

  it('keeps the version of an outfit for neighbors apart from the one players wear', () => {
    const inBag = (id: string) => id === neighborVersionId(idOf(clothingCatalog, '露草斗笠'));
    expect(names(clothingCatalog, inBag, true)).toEqual(['露草斗笠']);
    expect(names(clothingCatalog, inBag)).toEqual([]);
  });
});

describe('the stored counts', () => {
  const chairs = (count: number) => view(inventoryOf({ [chair]: [count] }));
  const countIn = (backpack: { inventory: Inventory } | null) => told(backpack?.inventory)?.items[chair].levels[0].count;
  const shown = () => countIn(useBackpack.getState().record);

  it('are read again when another client saves, watching only once', async () => {
    mocks.readBackpack.mockResolvedValueOnce(chairs(1)).mockResolvedValueOnce(chairs(2));
    await loadBackpack();
    expect(shown()).toBe(1);
    expect(mocks.saved).toHaveLength(1);
    mocks.saved[0]();
    await vi.waitFor(() => expect(shown()).toBe(2));
    expect(mocks.saved).toHaveLength(1);
  });

  it('are the latest read, whichever answers first', async () => {
    let answer!: (value: unknown) => void;
    mocks.readBackpack.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; })).mockResolvedValueOnce(chairs(2));
    const early = loadBackpack();
    await loadBackpack();
    answer(chairs(1));
    await early;
    expect(shown()).toBe(2);
  });

  it('stay on the cards when a later read fails, with a word about it, and nobody goes by them', async () => {
    mocks.readBackpack.mockResolvedValueOnce(chairs(1)).mockRejectedValueOnce(new Error('broken')).mockResolvedValueOnce(chairs(3));
    await loadBackpack();
    await loadBackpack();
    expect([shown(), countIn(lastRead(useBackpack.getState())), useBackpack.getState().error]).toEqual([undefined, 1, 'broken']);
    await loadBackpack();
    expect([shown(), useBackpack.getState().error]).toEqual([3, null]);
  });
});

describe('running a scan', () => {
  type Run = {
    entry: string; params: { session: string; tabs: string[] }; signal: AbortSignal; poll: () => Promise<void>;
    onSuccess: () => Promise<void>; failureDetail: () => Promise<string>; onError: (message: string, aborted: boolean) => void;
  };
  const SAVED = { outcome: 'saved', account: ACCOUNT, in_use: true, unsaved: [] };
  const report = (status: string, kept: unknown, line = 'last line') => mocks.apiGet.mockResolvedValue({ status, lines: ['first', line], kept });
  const inTheHost = (things: Parameters<typeof inventoryOf>[0], tab: string) => {
    const inventory = inventoryOf(things, { looks: { [tab]: scanOf() } });
    mocks.readBackpack.mockResolvedValue(view(inventory));
    return inventory;
  };
  /** What the host does before anybody hears that the task has ended: it saves what was found, and says that records were written */
  const saves = (change: () => void = () => {}) => marksHost.elsewhere(change, 'records-written');
  /** The page has read both when a scan is started from it */
  beforeEach(async () => {
    mocks.readBackpack.mockImplementation(async (account: string | null) => view(inventoryOf(), account ?? ACCOUNT));
    await Promise.all([loadBackpack(), loadMarks()]);
  });

  it('scans the chosen sections and shows what the host has then', async () => {
    const inventory = inTheHost({ [stool]: [28], [chair]: [UNREAD] }, 'furniture');
    report('succeeded', { ...SAVED, marked: 2 });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      expect(useBackpackScan.getState().busy).toBe(true);
      await run.poll();
      expect(useBackpackScan.getState().lines).toEqual(['first', 'last line']);
      await saves(() => marksHost.mark('furniture', [stool, chair]));
      await run.onSuccess();
    });
    toggleBackpackSection('clothing');
    await startBackpackScan();
    const run = mocks.runWorkbenchTask.mock.calls[0][0] as Run;
    expect(run.entry).toBe('Obsyc_BagScanNext');
    expect(run.params.tabs).toEqual(['clothing', 'furniture']);
    expect(run.params.session).toMatch(/^[a-f0-9]{32}$/);
    expect(mocks.apiGet).toHaveBeenCalledWith(`/scan-report?report=bag-scan&session=${run.params.session}`);
    expect(useBackpackScan.getState().busy).toBe(false);
    expect(useBackpack.getState().record?.inventory).toEqual(inventory);
    expect(useBackpackScan.getState().lines.slice(-2)).toEqual(['bag.collected', 'bag.saved']);
    expect([...marked(furnitureCatalog)!].sort()).toEqual([chair, stool].sort());
    // With nothing new to mark it does not speak of marks.
    report('succeeded', SAVED);
    await startBackpackScan();
    expect(useBackpackScan.getState().lines).toEqual(['first', 'last line', 'bag.saved']);
  });

  it('shows the section that was read when the next one fails, and says why it failed', async () => {
    const inventory = inTheHost({ [stool]: [28] }, 'furniture');
    report('failed', SAVED, 'why');
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => { await saves(); throw new Error(await run.failureDetail()); });
    await startBackpackScan();
    expect(useBackpack.getState().record?.inventory).toEqual(inventory);
    expect(useBackpackScan.getState().lines.at(-1)).toBe('why');
    await vi.waitFor(() => expect(mocks.toast.error).toHaveBeenCalledWith('why'));
  });

  it('says which part of it could not be saved, and shows the rest', async () => {
    const inventory = inTheHost({ [stool]: [28] }, 'furniture');
    report('succeeded', { ...SAVED, unsaved: ['ingredients', 'marks'] });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => { await saves(); await run.onSuccess(); });
    await startBackpackScan();
    expect(useBackpack.getState().record?.inventory).toEqual(inventory);
    expect(useBackpackScan.getState().lines.at(-1)).toBe('bag.unsaved.ingredients bag.unsaved.marks');
    expect(mocks.toast.success).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(mocks.toast.error).toHaveBeenCalledWith('bag.unsaved.ingredients bag.unsaved.marks'));
  });

  it('shows the account that was scanned, with all of its things, also when another one is in use, and says so', async () => {
    const [scanned, now] = [inventoryOf({ [stool]: [28] }), inventoryOf({ [chair]: [1] })];
    mocks.readBackpack.mockImplementation(async (account: string | null) => (account === ACCOUNT ? view(scanned, ACCOUNT, OTHER) : view(now, OTHER, OTHER)));
    Object.assign(marksHost, { active: OTHER, accounts: [ACCOUNT, OTHER] });
    report('succeeded', { ...SAVED, in_use: false, marked: 1 });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      await saves(() => marksHost.mark('furniture', [stool], { account: ACCOUNT }));
      expect(useBackpack.getState().record?.inventory).toEqual(now);
      await run.onSuccess();
    });
    await startBackpackScan();
    expect(useBackpackScan.getState().lines.slice(-2)).toEqual(['bag.collected', 'bag.saved · bag.otherAccount']);
    await vi.waitFor(() => expect([useBackpack, useMarksStore].map((store) => store.getState().record?.accountKey)).toEqual([ACCOUNT, ACCOUNT]));
    expect([useBackpack.getState().record?.inventory, Object.keys(useMarksStore.getState().record!.marks.furniture)]).toEqual([scanned, [stool]]);
  });

  it('says so when there was nothing to save, and shows nothing after a stop', async () => {
    report('succeeded', { outcome: 'nothing' });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBackpackScan();
    expect(useBackpackScan.getState().lines.at(-1)).toBe('bag.failed');
    expect(mocks.toast.success).not.toHaveBeenCalled();

    report('stopped', { outcome: 'stopped' });
    showAccount(OTHER);
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      stopBackpackScan();
      expect(run.signal.aborted && useBackpackScan.getState().stopping).toBe(true);
      await run.failureDetail();
      run.onError('x', true);
    });
    await startBackpackScan();
    expect(useBackpackScan.getState()).toMatchObject({ busy: false, stopping: false });
    expect(useBackpackScan.getState().lines.at(-1)).toBe('bag.stopped');
    expect(useAccounts.getState().picked).toBe(OTHER);
  });

  it('asks for progress one at a time, and shows none that arrives after a stop or after the end', async () => {
    const answers: ((value: unknown) => void)[] = [];
    const late = { status: 'running', lines: ['late'], kept: null };
    inTheHost({ [stool]: [28] }, 'furniture');
    mocks.apiGet.mockImplementation(() => new Promise((resolve) => { answers.push(resolve); }));
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      const asked = run.poll();
      await run.poll();
      expect(answers).toHaveLength(1);
      stopBackpackScan();
      answers[0](late);
      await asked;
      run.onError('x', true);
      await run.poll();
      expect(answers).toHaveLength(1);
    });
    await startBackpackScan();
    expect(useBackpackScan.getState().lines).toEqual(['bag.connecting', 'bag.stopped']);

    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      const asked = run.poll();
      report('succeeded', SAVED);
      await run.onSuccess();
      answers[1](late);
      await asked;
    });
    await startBackpackScan();
    expect(useBackpackScan.getState().lines.at(-1)).toBe('bag.saved');
  });

  it('runs once at a time, and the global stop reaches it until it has ended', async () => {
    const page = new EventTarget();
    vi.stubGlobal('document', page);
    let end!: () => void;
    mocks.runWorkbenchTask.mockImplementation(() => new Promise<void>((resolve) => { end = resolve; }));
    const running = startBackpackScan();
    await vi.waitFor(() => expect(mocks.runWorkbenchTask).toHaveBeenCalled());
    await startBackpackScan();
    presetBackpackSection('clothing');
    expect(mocks.runWorkbenchTask).toHaveBeenCalledOnce();
    expect(useBackpackScan.getState().sections).toEqual(['furniture']);
    const run = mocks.runWorkbenchTask.mock.calls[0][0] as Run;
    expect(run).toMatchObject({ instanceId: 'obsyc-bag-scan', taskName: 'bag_scan', label: 'bag.task', allowWeb: true, pollIntervalMs: 750 });
    page.dispatchEvent(new Event('mxu-stop-tasks'));
    expect([run.signal.aborted, useBackpackScan.getState().stopping]).toEqual([true, true]);
    end();
    await running;
    page.dispatchEvent(new Event('mxu-stop-tasks'));
    expect(useBackpackScan.getState()).toMatchObject({ busy: false, stopping: false });
    vi.unstubAllGlobals();
  });

  it('does not call it saved when the task went through but its report does not say so', async () => {
    report('running', SAVED);
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBackpackScan();
    expect(useBackpackScan.getState().lines).toEqual(['first', 'last line', 'bag.failed']);
  });

  it('says so when the counts could not be saved, and keeps showing the old ones', async () => {
    const inventory = inventoryOf({ [chair]: [1] });
    useBackpack.setState({ record: readRecord({ inventory }) });
    report('succeeded', { outcome: 'failed', reason: 'disk' });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBackpackScan();
    expect(useBackpackScan.getState().busy).toBe(false);
    expect(useBackpack.getState().record?.inventory).toEqual(inventory);
    expect(useBackpackScan.getState().lines.at(-1)).toBe('bag.saveFailed');
  });

  it('always keeps one section and starts from the one of the page', () => {
    toggleBackpackSection('furniture');
    expect(useBackpackScan.getState().sections).toEqual(['furniture']);
    presetBackpackSection('clothing');
    toggleBackpackSection('furniture');
    toggleBackpackSection('creatures');
    expect(useBackpackScan.getState().sections).toEqual(['creatures', 'clothing', 'furniture']);
  });
});
