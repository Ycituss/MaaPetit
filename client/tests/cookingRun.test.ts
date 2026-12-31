import { beforeEach, describe, expect, it, vi } from 'vitest';

const host = vi.hoisted(() => ({
  /** What the page does before the scan at the stove: the marks of an earlier version go to the accounts */
  marks: null as null | (() => Promise<void>),
  windows: false,
  read: vi.fn(),
  run: vi.fn(),
  /** What a scan has reported, and what the host says became of it */
  report: null as null | { status: string; lines: string[]; kept: { outcome: string; account?: string; in_use?: boolean; unsaved?: string[] } | null },
}));

// The run listens for the global 停止任务 event on the document; Node has none.
vi.stubGlobal('document', new EventTarget());

// Any desktop system: Linux and macOS clients scan and cook too.
vi.mock('@/utils/paths', async (original) => ({
  ...await original<object>(),
  isTauri: () => true, isWindowsOS: () => host.windows, getConfigDir: () => 'config', joinPath: (...s: string[]) => s.join('/'),
}));
vi.mock('@tauri-apps/plugin-fs', () => ({ readTextFile: host.read }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: async (_command: string, asked?: { address?: string }) => (asked?.address?.startsWith('/scan-report?') ? structuredClone(host.report) : null) }));
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('@/records/marks/handbookMarksStore', async (original) => ({ ...await original<object>(), loadMarks: async () => host.marks?.() }));
vi.mock('@/runs/workbenchTask', () => ({ runWorkbenchTask: host.run }));

import { useAccounts } from '@/records/account/shownAccount';
import i18n from '@/i18n';
import { startAutoCook } from '@/flows/autoCook';
import { stopCookingRun, useCookingRun } from '@/flows/cookingRun';
import { startInventoryScan, startRecipeScan } from '@/flows/cookingScan';
import { scanDishes, selectDishes, useDishShop } from '@/flows/dishShop';

/** Whom the player has picked on a page. Null: nobody, and the pages go along with the game */
const picked = () => useAccounts.getState().picked;
type RunOptions = { signal: AbortSignal; onStarted: () => void; onSuccess: () => Promise<void>; onError: (message: string, aborted: boolean) => void };

beforeEach(() => {
  useCookingRun.setState(useCookingRun.getInitialState());
  useDishShop.setState(useDishShop.getInitialState());
  host.windows = false;
  host.read.mockReset();
  host.marks = null;
  host.report = { status: 'succeeded', lines: ['菜谱扫描完成'], kept: { outcome: 'saved', account: 'CN:100001', in_use: true, unsaved: [] } };
  host.run.mockReset();
  useAccounts.setState({ picked: 'CN:200002' });
});

describe('the tasks of the cooking workbench', () => {
  it('freezes the submitted dish plan and drops only per-stack edits on rescan', async () => {
    host.windows = true;
    host.run.mockImplementation(async ({ onSuccess, params }) => {
      host.read.mockResolvedValue(JSON.stringify({ scan: params.scan, time: new Date().toISOString(), dishes: [], skipped: 0 }));
      await onSuccess();
    });
    const { editPlan } = useDishShop.getState();
    editPlan({ mode: 'reserve', buff: true, edits: new Map([['1/53', 2]]) });
    const submitted = useDishShop.getState().draft;
    useCookingRun.setState({ active: new AbortController(), kind: 'foodSelect' });
    editPlan({ mode: 'ratio', buff: false, edits: new Map() });
    expect(useDishShop.getState().draft).toBe(submitted);
    useCookingRun.setState({ active: null, kind: null, messageKind: 'foodSelect', message: 'selected' });
    editPlan({ perfect: true });
    expect(useCookingRun.getState().message).toBe('');
    await scanDishes();
    expect(host.run).toHaveBeenCalledOnce();
    expect(useDishShop.getState().draft).toEqual({ ...submitted, perfect: true, edits: new Map() });
  });

  it('keeps the plan after an aborted rescan and ignores incomplete progress', async () => {
    host.windows = true;
    const food = { scan: 'last', time: new Date().toISOString(), dishes: [], skipped: 0 };
    useDishShop.setState({ food });
    const edits = new Map([['1/53', 2]]);
    useDishShop.getState().editPlan({ edits });
    host.read.mockResolvedValue('{');
    const failure = vi.fn();
    host.run.mockImplementation(async ({ failureDetail, onError }) => {
      failure(await failureDetail());
      onError('', true);
    });
    await scanDishes();
    expect(failure).toHaveBeenCalledWith('');
    expect(useDishShop.getState().food).toBe(food);
    expect(useDishShop.getState().draft.edits).toBe(edits);
  });

  it('requires the Windows wheel only for dish scans', async () => {
    await scanDishes();
    expect(host.run).not.toHaveBeenCalled();
    await startRecipeScan();
    expect(host.run).toHaveBeenCalledOnce();
  });

  it('labels Auto-Explore separately while using the same cooking task', async ({ onTestFinished }) => {
    const previous = i18n.language;
    onTestFinished(async () => { await i18n.changeLanguage(previous); });
    await i18n.changeLanguage('vi-VN');
    let running = '';
    host.run.mockImplementation(async ({ onSuccess }: RunOptions) => {
      running = useCookingRun.getState().message;
      await onSuccess();
    });
    await startAutoCook({ explore: true });
    expect(host.run).toHaveBeenCalledWith(expect.objectContaining({ label: 'Bắt đầu khám phá' }));
    expect(useCookingRun.getState().messageKind).toBe('explore');
    expect(running).toBe('Đang khám phá món…');
    expect(useCookingRun.getState().message).toBe('Đã hoàn thành lượt khám phá');
    await startAutoCook({});
    expect(useCookingRun.getState().messageKind).toBe('autoCook');
    expect(running).toBe('Đang nấu theo kế hoạch…');
    expect(useCookingRun.getState().message).toBe('Đã hoàn thành kế hoạch nấu ăn');
  });

  it('has the pages go along with the game again once something is in the records, so that it shows', async () => {
    const said: string[] = [];
    host.run.mockImplementation(async ({ poll, onSuccess }: RunOptions & { poll: () => Promise<void> }) => {
      await poll();
      said.push(useCookingRun.getState().message);
      await onSuccess();
    });
    await startRecipeScan();
    expect(picked()).toBeNull();
    // Its log is beside the game: here is said what is going, and that it is saved once the host says so
    expect([...said, useCookingRun.getState().message]).toEqual([i18n.t('recipeScan.connecting'), i18n.t('recipeScan.saved')]);
    expect(useCookingRun.getState()).toMatchObject({ kind: null, messageKind: 'recipes' });
    host.report = { ...host.report!, lines: ['库存扫描完成'] };
    useAccounts.setState({ picked: 'CN:200002' });
    await startInventoryScan();
    expect(picked()).toBeNull();
    useAccounts.setState({ picked: 'CN:200002' });
    host.run.mockImplementation(async ({ onStarted, onSuccess }: RunOptions) => { onStarted(); await onSuccess(); });
    await startAutoCook({});
    expect(picked()).toBeNull();
  });

  it.each([
    ['what the agent says', { status: 'failed', lines: ['托盘里有已选的食材'], kept: { outcome: 'nothing' } }, () => '托盘里有已选的食材'],
    ['that it is not saved', { status: 'succeeded', lines: ['库存扫描完成'], kept: { outcome: 'failed' } }, () => i18n.t('inventoryScan.saveFailed')],
  ])('says of a scan that did not work out %s, and shows nothing new', async (_, report, said) => {
    host.report = report;
    host.run.mockImplementation(async ({ onSuccess, onError, failureDetail }: RunOptions & { failureDetail: () => Promise<string> }) => {
      try {
        if (report.status !== 'succeeded') throw new Error(await failureDetail());
        await onSuccess();
      } catch (error) {
        onError((error as Error).message, false);
      }
    });
    await startInventoryScan();
    expect(useCookingRun.getState()).toMatchObject({ kind: null, messageKind: 'inventory', message: said() });
    expect(picked()).toBe('CN:200002');
  });

  it.each([
    ['succeeded', ['库存扫描完成'], () => i18n.t('inventoryScan.saved')],
    ['failed', ['界面没有反应，已停止'], () => '界面没有反应，已停止'],
  ])('says in the one line it has that the stock is of another account now, however the scan has ended (%s)', async (status, lines, ended) => {
    host.report = { status, lines, kept: { outcome: 'saved', account: 'CN:300003', in_use: false, unsaved: [] } };
    host.run.mockImplementation(async ({ onSuccess, onError, failureDetail }: RunOptions & { failureDetail: () => Promise<string> }) =>
      (status === 'succeeded' ? onSuccess() : onError(await failureDetail(), false)));
    await startInventoryScan();
    expect([useCookingRun.getState().message, picked()]).toEqual([`${ended()} · ${i18n.t('inventoryScan.otherAccount')}`, 'CN:300003']);
  });

  it('does not start the scan when stopped while the marks are still read', async () => {
    const gate: { finish?: () => void } = {};
    host.marks = () => new Promise<void>((resolve) => { gate.finish = resolve; });
    const running = startInventoryScan();
    await vi.waitFor(() => expect(gate.finish).toBeDefined());
    stopCookingRun();
    gate.finish?.();
    await running;
    expect(host.run).not.toHaveBeenCalled();
    expect(useCookingRun.getState()).toMatchObject({ active: null, kind: null, stopping: false, message: '' });
  });

  it('runs one at a time, the dish shop included, and the global stop reaches it', async () => {
    host.windows = true;
    const task: { signal?: AbortSignal; release?: () => void } = {};
    host.run.mockImplementationOnce((options: RunOptions) => new Promise<void>((resolve) => {
      task.signal = options.signal;
      task.release = () => {
        options.onError('', true);
        resolve();
      };
    }));
    const running = startAutoCook({});
    await vi.waitFor(() => expect(task.signal).toBeDefined());
    await scanDishes();
    await startInventoryScan();
    expect(host.run).toHaveBeenCalledOnce();
    expect(host.run).toHaveBeenCalledWith(expect.objectContaining({ instanceId: 'obsyc-cuisine-scan', taskName: 'auto_cook', entry: 'Obsyc_AutoCook' }));
    expect(useCookingRun.getState()).toMatchObject({ kind: 'autoCook', messageKind: 'autoCook' });
    document.dispatchEvent(new Event('mxu-stop-tasks'));
    expect(task.signal?.aborted).toBe(true);
    task.release?.();
    await running;
    await scanDishes();
    expect(host.run).toHaveBeenCalledTimes(2);
    expect(useCookingRun.getState()).toMatchObject({ kind: null, messageKind: 'foodScan' });
  });

  it.each([
    ['whose cooking it was, for it may have written something before', true, null],
    ['whom the player had picked when it never got to the game', false, 'CN:200002'],
  ])('says why a cooking task failed, and the pages show %s', async (_, begun, shown) => {
    host.run.mockImplementation(async ({ onStarted, onError }: RunOptions) => { if (begun) onStarted(); onError('why', false); });
    await startAutoCook({});
    expect(useCookingRun.getState()).toMatchObject({ active: null, kind: null, message: 'why' });
    expect(picked()).toBe(shown);
  });

  it('shows the progress of its own request to the dish shop, then why that ended', async () => {
    host.windows = true;
    const message = () => useCookingRun.getState().message;
    const progress = (request: string, more: object) => host.read.mockResolvedValue(JSON.stringify({ request, ...more }));
    host.run.mockImplementation(async ({ params, poll, pollIntervalMs, failureDetail, onError }) => {
      expect(pollIntervalMs).toBe(1000);
      const started = message();
      progress('another', { slot: 37, checked: 21 });
      await poll();
      expect(message()).toBe(started);
      progress(params.request, { slot: 37, checked: 21, error: 'why' });
      await poll();
      expect(message()).toContain('37');
      onError(await failureDetail(), false);
      await poll();
    });
    await selectDishes('scan', { 1: [53] }, 0);
    expect(useCookingRun.getState()).toMatchObject({ kind: null, messageKind: 'foodSelect', message: 'why' });
    host.run.mockImplementation(async ({ onError }: RunOptions) => onError('x', true));
    await scanDishes();
    expect(message()).toBe(i18n.t('dishShop.stopped'));
    expect(picked()).toBe('CN:200002'); // it writes nobody's record
  });

  it.each([
    ['a scan, of which nothing is saved', startRecipeScan, 'CN:200002'],
    ['cooking, and what the agent wrote before the stop is shown', () => startAutoCook({}), null],
  ])('takes one stop and shows it until the agent has wound down: %s', async (_, start, shown) => {
    const task: { signal?: AbortSignal; release?: () => void } = {};
    host.run.mockImplementation((options: RunOptions) => new Promise<void>((resolve) => {
      options.onStarted();
      task.signal = options.signal;
      task.release = () => {
        options.onError('', true);
        resolve();
      };
    }));
    const running = start();
    await vi.waitFor(() => expect(task.signal).toBeDefined());
    const aborts = vi.fn();
    task.signal?.addEventListener('abort', aborts);
    stopCookingRun();
    stopCookingRun();
    expect(useCookingRun.getState().stopping).toBe(true);
    expect(aborts).toHaveBeenCalledTimes(1);
    task.release?.();
    await running;
    expect(useCookingRun.getState()).toMatchObject({ active: null, stopping: false, message: '' });
    expect(picked()).toBe(shown);
  });
});
