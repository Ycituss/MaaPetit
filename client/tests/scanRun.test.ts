import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { create } from 'zustand';

const THIS = 'of this run';
type Kept = { outcome: string; account?: string; in_use?: boolean; unsaved?: string[]; marked?: number } | null;
interface Report { session: string; status: string; lines: string[]; kept: Kept }

const host = vi.hoisted(() => ({
  /** The last report there is */
  report: null as Report | null,
  /** The run the host is at; null when it is at none. It has no session while the host still looks for the game */
  run: null as { id: string; session?: string } | null,
  stopped: [] as string[],
}));
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock('sonner', () => ({ toast }));
vi.mock('@/i18n', () => ({ default: { t: (key: string) => key.replace('texts.', '') } }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('@/utils/backendApi', () => ({
  apiGet: async (path: string) => {
    const asked = new URLSearchParams(path.split('?')[1]);
    if (asked.get('report') !== 'a-scan') throw new Error(path);
    return [null, host.report?.session].includes(asked.get('session')) ? structuredClone(host.report) : null;
  },
}));
vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: async () => ({ instances: { 'a-scan': { isRunning: host.run !== null, activeRun: host.run ?? undefined, session: host.run?.session } } }),
    stopTask: async (_instance: string, run: string) => { host.stopped.push(run); },
  },
}));

import { useAccounts } from '@/records/account/shownAccount';
import { createScanRun, type RunProgress } from '@/runs';

const page = create<RunProgress>(() => ({ busy: false, stopping: false, lines: [] }));
const scan = createScanRun({
  instanceId: 'a-scan', taskName: 'a_scan', entry: 'AScan', texts: 'texts', store: page, report: 'a-scan',
  more: ({ marked }) => (marked ? `${marked} new` : undefined),
});
/** Whom the player has picked on a page. Null: nobody, and the pages go along with the game */
const picked = () => useAccounts.getState().picked;
const lines = () => page.getState().lines;
const SAVED: Kept = { outcome: 'saved', account: 'CN:1', in_use: true, unsaved: [] };
const report = (status: string, kept: Kept = null, session = THIS) => {
  host.report = { session, status, lines: ['begun', status], kept };
};
const later = () => vi.advanceTimersByTimeAsync(800);

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers();
  Object.assign(host, { report: null, run: null, stopped: [] });
  useAccounts.setState({ ...useAccounts.getInitialState(), picked: 'CN:9' });
  page.setState({ busy: false, stopping: false, lines: [] });
});
afterEach(() => { vi.useRealTimers(); });

describe('a scan that is under way when the page opens', () => {
  it('is shown to its end, without starting anything', async () => {
    host.run = { id: 'run-1', session: THIS };
    report('running');
    const watching = scan.resume();
    await later();
    expect(page.getState()).toEqual({ busy: true, stopping: false, lines: ['begun', 'running'] });
    void scan.start(); // it is busy
    host.run = null;
    report('succeeded', SAVED);
    await later();
    await watching;
    expect([page.getState().busy, lines().at(-1), picked()]).toEqual([false, 'saved', null]);
  });

  it('can be stopped there', async () => {
    host.run = { id: 'run-1', session: THIS };
    report('running');
    const watching = scan.resume();
    await later();
    scan.stop();
    await later();
    host.run = null;
    report('stopped', { outcome: 'stopped' });
    await later();
    await watching;
    expect([host.stopped, lines().at(-1), picked()]).toEqual([['run-1'], 'stopped', 'CN:9']);
    await vi.dynamicImportSettled();
    expect(toast.error).not.toHaveBeenCalled();
  });

  it.each([
    ['the scan before', 'succeeded', SAVED],
    ['one in which the agent went down', 'running', SAVED],
    ['one that nobody has seen to', 'running', null],
  ])('does not take the report of %s for this one', async (_, status, kept) => {
    host.run = { id: 'run-2' }; // still looking for the game: nothing was written yet
    report(status, kept, 'before');
    const watching = scan.resume();
    await later();
    expect(lines()).toEqual(['connecting']);
    host.run = null; // and it did not find it
    await later();
    await watching;
    expect([page.getState().busy, lines(), picked()]).toEqual([false, [], 'CN:9']);
    await vi.dynamicImportSettled();
    expect(toast.success).not.toHaveBeenCalled();
  });

  it('is shown as soon as it reports something, after one before it', async () => {
    host.run = { id: 'run-2' };
    report('succeeded', SAVED, 'before');
    const watching = scan.resume();
    await later();
    host.run.session = THIS; // it has found the game, and has written nothing yet
    await later();
    expect(lines()).toEqual(['connecting']);
    report('running');
    await later();
    expect(lines()).toEqual(['begun', 'running']);
    host.run = null;
    report('succeeded', SAVED);
    await later();
    await watching;
    expect([lines().at(-1), picked()]).toEqual(['saved', null]);
  });

  it('is none when the host is at nothing', async () => {
    report('succeeded', SAVED);
    await scan.resume();
    expect([lines(), picked()]).toEqual([[], 'CN:9']);
  });
});

describe('whom the pages show when a scan has ended', () => {
  const ends = async (status: string, kept: Kept) => {
    host.run = { id: 'run-1', session: THIS };
    const watching = scan.resume();
    await later();
    host.run = null;
    report(status, kept);
    await later();
    await watching;
    return picked();
  };

  it.each([
    ['whose finds were saved, though somebody else is in use', 'succeeded', { ...SAVED, account: 'CN:2', in_use: false }, 'CN:2'],
    ['of which only a part was read, or saved', 'failed', { ...SAVED, account: 'CN:2', in_use: false, unsaved: ['ingredients'] }, 'CN:2'],
    ['that is in use, and with him they go along with the game again', 'succeeded', SAVED, null],
    ['the player had picked, when nothing was saved for anybody', 'succeeded', { outcome: 'mismatch' }, 'CN:9'],
  ])('is the one %s', async (_, status, kept, shown) => {
    expect(await ends(status, kept)).toBe(shown);
  });

  it('is said before the log ends, with what else came of it', async () => {
    await ends('succeeded', { ...SAVED, in_use: false, marked: 3 });
    expect(lines()).toEqual(['begun', 'succeeded', '3 new', 'saved · otherAccount']);
  });
});
