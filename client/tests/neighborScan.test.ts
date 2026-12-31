import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { setLanguage } from '@/i18n';

const SCAN = 'CN:100000002';
const OTHER = 'CN:100000001';
const host = vi.hoisted(() => ({
  report: null as Record<string, unknown> | null,
  /** What the host has of each account */
  records: {} as Record<string, object>,
  /** The account whose record it shows by itself */
  shown: 'CN:100000002',
  broken: false,
  end: 'success' as 'success' | 'failure',
  params: null as Record<string, unknown> | null,
  /** How often the host still says that the scan is under way */
  underWay: 0,
  stopped: [] as string[],
  /** Who wants to know that records were written */
  listening: [] as (() => void)[],
}));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), toast) }));
vi.mock('@/utils/backendApi', () => ({
  apiGet: async (path: string) => {
    if (path.startsWith('/scan-report?report=neighbor-scan')) return structuredClone(host.report);
    if (host.broken) throw new Error('refused');
    const key = new URLSearchParams(path.split('?')[1]).get('accountKey') ?? host.shown;
    return { account_key: key, accounts: [], found: host.records[key] ?? {}, settled: {}, sent: {} };
  },
  apiPost: async () => { throw new Error('the page has nothing to save'); },
}));
vi.mock('@/utils/hostClient', async (original) => ({
  ...await original<object>(),
  watchJournal: (event: string, refresh: () => void) => { if (event === 'records-written') host.listening.push(refresh); return () => undefined; },
}));
vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: async () => ({ instances: { 'obsyc-neighbor-scan': { isRunning: host.underWay-- > 0, activeRun: { id: 'run-1' }, session: 'of the scan' } } }),
    stopTask: async (_instance: string, run: string) => { host.stopped.push(run); },
  },
}));
vi.mock('@/runs/workbenchTask', () => ({
  runWorkbenchTask: async ({ params, poll, onSuccess, failureDetail, onError }: Record<string, (...args: unknown[]) => Promise<string>> & { params: Record<string, unknown> }) => {
    host.params = params;
    await poll();
    for (const refresh of host.listening) refresh(); // before anybody hears that the task has ended
    try {
      if (host.end === 'success') await onSuccess();
      else throw new Error(await failureDetail());
    } catch (error) {
      onError((error as Error).message, false);
    }
  },
}));

import { resumeNeighborScan, startNeighborScan, stopNeighborScan, useNeighborScan } from '@/flows/neighborScan';
import { showAccount } from '@/records/account/shownAccount';
import { useNeighborRecord } from '@/records/neighbors/neighborRecordStore';
import { forget } from './stubs/accountRecord';

const found = { heyu: { love: { 2289: true, 2010075: false } } };
const lines = () => useNeighborScan.getState().lines;
const kept = (kept: unknown) => { host.report = { ...host.report, kept }; };

beforeEach(async () => {
  setLanguage('zh-CN');
  vi.clearAllMocks();
  Object.assign(host, {
    report: { status: 'succeeded', lines: ['鹤玉 · 已解锁 1 条，未解锁 1 条'], kept: { outcome: 'saved', account: SCAN, in_use: true, unsaved: [] } },
    records: { [SCAN]: found }, shown: SCAN, broken: false, end: 'success', params: null, underWay: 0, stopped: [],
  });
  useNeighborScan.setState({ busy: false, stopping: false, lines: [] });
  forget(useNeighborRecord);
  // As the page has done
  host.records = {};
  await useNeighborRecord.getState().load();
  host.records = { [SCAN]: found };
});
/** The pages have read their records again */
const shows = (account: string) => vi.waitFor(() => expect(useNeighborRecord.getState()).toMatchObject({ record: { accountKey: account, found } }));
afterEach(() => vi.restoreAllMocks());

/** What it does with the finds, and why, is told in the host's tests (`neighbors.rs`, `scan_reports.rs`) */
describe('the page of the scan of the gift preferences', () => {
  it('shows the record the host has put the finds into', async () => {
    await startNeighborScan();
    expect(host.params!.session).toMatch(/^[0-9a-f]{32}$/);
    await shows(SCAN);
    expect(lines()).toEqual(['鹤玉 · 已解锁 1 条，未解锁 1 条', '扫描完成，已更新解锁的喜好']);
    expect(useNeighborScan.getState().busy).toBe(false);
  });

  it('shows the account it read, also when the player had chosen another one, and says so', async () => {
    host.shown = OTHER;
    showAccount(OTHER);
    kept({ outcome: 'saved', account: SCAN, in_use: false, unsaved: [] });
    await startNeighborScan();
    await shows(SCAN);
    expect(lines().slice(1)).toEqual(['扫描完成，已更新解锁的喜好 · 扫描时登录的不是客户端现在的账号，已存到扫描时的账号']);
  });

  it('calls it saved when the host says so, although the record cannot be read right now', async () => {
    host.broken = true;
    await startNeighborScan();
    expect(lines().at(-1)).toBe('扫描完成，已更新解锁的喜好');
  });

  it.each([
    ['mismatch', '没读到 UID，喜好又和当前账号的记录对不上，可能是别的账号，没有保存。请从主界面再扫描一次'],
    ['unsure', '没读到 UID，说不准是哪个账号的，没有保存。请从主界面再扫描一次'],
    ['nothing', '友邻喜好扫描未完成，请检查游戏画面'],
    ['failed', '无法保存扫描到的喜好'],
  ])('says why nothing was saved: %s', async (outcome, said) => {
    kept({ outcome });
    await startNeighborScan();
    expect(lines().at(-1)).toBe(said);
    expect(toast.success).not.toHaveBeenCalled();
  });

  it('does not call it saved when the host has not said anything', async () => {
    kept(null);
    await startNeighborScan();
    expect(lines().at(-1)).toBe('无法保存扫描到的喜好');
  });

  it('says why the scan failed, and that alone: the host saves nothing of it', async () => {
    host.end = 'failure';
    const log = ['鹤玉 · 已解锁 1 条，未解锁 1 条', '「鹤玉」之后的友邻没有读到。'];
    host.report = { ...host.report, status: 'failed', lines: log, kept: { outcome: 'nothing' } };
    await startNeighborScan();
    expect(lines()).toEqual(log);
    expect(toast.success).not.toHaveBeenCalled();
    // Another page or device may have stopped it.
    kept({ outcome: 'stopped' });
    await startNeighborScan();
    expect(lines().at(-1)).toBe('已停止友邻喜好扫描');
  });

  describe('opened while a scan is under way that it did not start, or before it was loaded again', () => {
    beforeEach(async () => {
      await import('../src/services/obsycService');
      vi.useFakeTimers();
    });
    afterEach(() => { vi.useRealTimers(); });

    it('shows its log and its end like that of its own, and can stop it', async () => {
      const ends = { ...host.report };
      host.underWay = 3;
      host.report = { status: 'running', lines: ['鹤玉 · 已解锁 1 条，未解锁 1 条'], kept: null };
      const watching = resumeNeighborScan();
      await vi.advanceTimersByTimeAsync(700);
      expect(useNeighborScan.getState()).toMatchObject({ busy: true, lines: ['鹤玉 · 已解锁 1 条，未解锁 1 条'] });
      host.report = ends;
      for (const refresh of host.listening) refresh();
      await vi.advanceTimersByTimeAsync(800);
      await watching;
      expect(useNeighborRecord.getState()).toMatchObject({ record: { accountKey: SCAN, found } });
      expect([lines().at(-1), useNeighborScan.getState().busy]).toEqual(['扫描完成，已更新解锁的喜好', false]);

      host.underWay = 9;
      const stopping = resumeNeighborScan();
      await vi.advanceTimersByTimeAsync(700);
      stopNeighborScan();
      host.underWay = 1;
      kept({ outcome: 'stopped' });
      await vi.advanceTimersByTimeAsync(1600);
      await stopping;
      expect([host.stopped, lines().at(-1)]).toEqual([['run-1'], '已停止友邻喜好扫描']);
      expect(toast.error).not.toHaveBeenCalled();
    });

    it('stays as it is when none is', async () => {
      await resumeNeighborScan();
      expect(useNeighborScan.getState()).toMatchObject({ busy: false, lines: [] });
    });
  });
});
