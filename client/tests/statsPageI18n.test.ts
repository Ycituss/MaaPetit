import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { toast } from 'sonner';
import type { SelectDropdownProps } from '@/components/ui/SelectDropdown';
import { localizedCreatureName } from '@/catalog/handbookCreatures';
import { getSelectedFishingAccountKey, rememberSelectedFishingAccountKey } from '@/utils/fishingAccounts';
import { setLanguage } from '@/i18n';
import { makeWorkbenchDom, WorkbenchEvent } from './stubs/workbenchDom';

const fixture = vi.hoisted(() => ({
  fish: {} as Record<string, unknown>,
  accounts: [] as unknown[],
  multiAccountStats: true,
  botCommands: false,
  backendMultiAccountEnabled: true,
  running: false,
  residentRun: undefined as string | undefined,
  revision: 104,
  realDay: false,
  fishingRun: false,
  isMobile: false,
}));

const trace = vi.hoisted(() => ({ tracing: true, useIslandTrace: vi.fn(), mark: vi.fn() }));
vi.mock('@/utils/islandTrace', () => trace);
const invokeMock = vi.hoisted(() => vi.fn());
const runWorkbenchTask = vi.hoisted(() => vi.fn());
vi.mock('@/runs/workbenchTask', () => ({ runWorkbenchTask }));
const journalHandlers = vi.hoisted(() => new Map<string, () => void>());

vi.mock('@tauri-apps/api/core', () => ({
  invoke: invokeMock,
  convertFileSrc: (path: string, scheme: string) => `${scheme}://localhost/${path}`,
}));
vi.mock('@tauri-apps/api/event', () => ({
  listen: vi.fn(async (event: string, handler: (event: { payload: null }) => void) => {
    journalHandlers.set(event, () => handler({ payload: null }));
    return () => journalHandlers.delete(event);
  }),
}));
vi.mock('@/utils/paths', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/utils/paths')>(),
  isTauri: () => true,
}));
/** The same mock for what the desktop has a command of its own for, and for what it asks at an address: there by its path */
vi.mock('@/utils/backendApi', () => {
  const ask = (address: string, body?: object) => {
    const [path, query] = address.split('?');
    return invokeMock(path, body ?? Object.fromEntries(new URLSearchParams(query)));
  };
  return { apiGet: ask, apiPost: ask };
});
vi.mock('@/stores/appStore', () => ({
  useAppStore: (select: (state: {
    instances: unknown[];
    multiAccountStats: boolean;
    externalNotification: { delivery: { botCommands: boolean } };
  }) => unknown) =>
    select({
      instances: fixture.fishingRun ? [{ id: 'one', isRunning: true, activeRunId: 'run-a',
        selectedTasks: [{ taskName: 'fishing', enabled: true }] }] :
        fixture.running ? [{ id: 'one', isRunning: true, selectedTasks: [] }] : [],
      multiAccountStats: fixture.multiAccountStats,
      externalNotification: { delivery: { botCommands: fixture.botCommands } },
    }),
}));
vi.mock('@/stores/accountStateStore', () => ({
  gameDay: () => new Date(Date.now() + 2 * 3600_000),
  petitServerDayKey: () => fixture.realDay ? new Date(Date.now() + 2 * 3600_000).toISOString().slice(0, 10) : '2026-12-10',
}));
vi.mock('@/services/explorationService', () => ({
  useExplorationStore: (select: (state: { enabled: boolean; status: string; runId?: string }) => unknown) =>
    select({ enabled: !!fixture.residentRun, status: fixture.residentRun ? 'running' : 'idle', runId: fixture.residentRun }),
}));
vi.mock('@/hooks/useIsMobile', () => ({
  useIsMobile: () => fixture.isMobile,
  useMediaQuery: () => fixture.isMobile,
}));
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('@/components/ui/SelectDropdown', () => ({
  useDropdownPosition: () => ({
    position: { top: 48, left: 16, width: 200, maxHeight: 300, placement: 'bottom' },
    hasWallpaper: false,
    portalZClass: 'z-[145]',
  }),
  SelectDropdown: (props: SelectDropdownProps) =>
    React.createElement('div', { 'aria-label': props.ariaLabel, 'data-mock-value': props.value },
      props.options.map((option) => React.createElement('button', {
        key: option.value,
        onClick: () => option.value === props.value
          ? props.onReselect?.(option.value)
          : props.onChange(option.value),
      }, option.label))),
}));
vi.mock('@/components/ui/ConfirmDialog', () => ({
  ConfirmDialog: (props: {
    open: boolean;
    title: string;
    message: string;
    confirmText: string;
    cancelText: string;
    onConfirm?: () => void;
    onCancel?: () => void;
  }) =>
    props.open
      ? React.createElement(
          'div',
          { role: 'dialog' },
          props.title,
          props.message,
          React.createElement('button', { type: 'button', onClick: props.onConfirm }, props.confirmText),
          React.createElement('button', { type: 'button', onClick: props.onCancel }, props.cancelText),
        )
      : null,
}));
// Panels/cards owned by other files are stubbed so this test only covers TaskStatsPage's own copy.
vi.mock('@/components/FishingProfitCard', () => ({
  FishingProfitCard: (props: { title: string; emptyHint: string }) =>
    React.createElement('section', { title: props.emptyHint }, props.title),
}));
vi.mock('@/features/statistics/HarvestOverviewPanel', () => ({
  HarvestOverviewPanel: ({ speciesQuery }: { speciesQuery: string }) =>
    React.createElement('output', { 'data-query': speciesQuery }),
}));
vi.mock('@/features/statistics/HarvestReportPanel', () => ({ HarvestReportPanel: () => null }));
const { TaskStatsPage } = await import('@/features/statistics/TaskStatsPage');
const { BeachcombingTaskSummary } = await import('@/components/items/BeachcombingSummary');

const CJK = /[一-鿿]/;
const KNOWN_FISH = '虹鳟';
const UNKNOWN_FISH = '测试未知鱼';

let root: Root | undefined;
type Dom = ReturnType<typeof makeWorkbenchDom>;

function renderPage(language: string, storage?: Pick<Storage, 'getItem' | 'setItem'>) {
  return renderStats(React.createElement(TaskStatsPage, { onClose: () => {} }), language, storage);
}

async function renderStats(element: React.ReactElement, language: string, storage?: Pick<Storage, 'getItem' | 'setItem'>): Promise<Dom> {
  setLanguage(language);
  const dom = makeWorkbenchDom();
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  Object.assign(dom.document.defaultView, { setInterval, clearInterval });
  if (storage) Object.assign(dom.document.defaultView, { localStorage: storage });
  vi.stubGlobal('window', Object.assign(dom.document.defaultView, { setTimeout, clearTimeout }));
  const { createRoot } = await import('react-dom/client');
  const container = dom.document.body.appendChild(dom.document.createElement('div'));
  root = createRoot(container as unknown as HTMLElement);
  await React.act(async () => root!.render(element));
  return dom;
}

function buttonByName(dom: Dom, text: string) {
  return dom.document.body.elements('button').find((b) => (b.getAttribute('aria-label') ?? b.textContent.trim()) === text);
}

function buttonByText(dom: Dom, text: string) {
  return dom.document.body.elements('button').find((b) => b.textContent.trim() === text);
}

async function openStatsMore(dom: Dom) {
  const more = dom.document.body
    .elements('button')
    .find((b) => b.getAttribute('aria-haspopup') === 'menu');
  expect(more).toBeDefined();
  await React.act(async () => more!.click());
}

/** Visible text plus the user-facing attributes of every element. */
function allCopy(dom: Dom): string {
  const attrs = dom.document.body
    .elements()
    .flatMap((el) => ['aria-label', 'data-mp-tooltip', 'placeholder'].map((name) => el.getAttribute(name) ?? ''));
  return [dom.document.body.textContent, ...attrs].join('\n');
}

beforeEach(() => {
  fixture.residentRun = undefined;
  fixture.revision = 104;
  trace.mark.mockClear();
  trace.useIslandTrace.mockClear();
  fixture.multiAccountStats = true;
  fixture.botCommands = false;
  rememberSelectedFishingAccountKey(null);
  fixture.fishingRun = false;
  fixture.backendMultiAccountEnabled = true;
  fixture.isMobile = false;
  fixture.fish = {
    [KNOWN_FISH]: { count: 20, radiant_count: 1, rarity: 'purple', last_caught_at: '2026-12-10T12:00:00+08:00' },
    [UNKNOWN_FISH]: { count: 5, last_caught_at: '2026-12-09T12:00:00+08:00' },
  };
  fixture.accounts = [
    { key: 'CN:100000001', uid: '100000001', label: 'UID 100000001', days_count: 2, updated_at: '2026-12-10T12:00:00+08:00' },
    { key: 'default', uid: null, label: '默认记录', days_count: 5, updated_at: '2026-12-01T12:00:00+08:00' },
  ];
  invokeMock.mockReset();
  let gift = { status: '待核实', reason: '未找到礼物' };
  invokeMock.mockImplementation(async (command: string, args?: { accountKey?: string | null; edit?: { status: string } }) => {
    if (command === '/neighbor-stats' || command === '/neighbor-stats/update') {
      if (args?.edit) gift = { status: args.edit.status, reason: '' };
      return { revision: '1', days: { '2026-12-07': {
        云果: {}, 鹤玉: { special: { status: '完成' } }, 伊佐奇: {}, 蛮蛮: {},
      }, '2026-12-08': { 热贝尔: { chat: { status: '完成' } } }, '2026-12-10': { 云果: { gift, request: { status: '完成' } }, 缇卡: { request: { status: '跳过' } }, 热贝尔: { special: { status: '部分完成', stone_count: 2 } } } } };
    }
    const requestedKey = args?.accountKey ?? (fixture.backendMultiAccountEnabled ? 'CN:100000001' : 'default');
    if (command === '/fishing-stats') {
      return {
        selected_key: requestedKey,
        multi_account_enabled: fixture.backendMultiAccountEnabled,
        accounts: fixture.accounts,
        stats: {
          account_key: requestedKey,
          days: { '2026-12-10': { fish: {}, sessions: [{ mode: 'coastal', fish: {}, catches: 3, meta: { obsyc_run_id: 'run-a' }, session_id: 'fish-a', revision: fixture.revision }] } },
          totals: {
            total_catches: 1234,
            total_casts: 1500,
            total_gold_catches: 12,
            total_radiant_catches: 3,
            total_new_catches: 2,
            total_duration_secs: 7200,
            total_sessions: 9,
            active_days: 4,
            best_catches_per_hour: 80,
            first_recorded_at: '2026-12-01T10:00:00+08:00',
            fish: fixture.fish,
            by_mode: {
              coastal: {
                sessions: 5, completed: 5, casts: 900, catches: 800, gold_catches: 6, purple_catches: 4,
                gold_rarity_catches: 2, radiant_catches: 2, new_catches: 1, unidentified_catches: 0,
                eats: 0, escaped: 0, timeouts: 0, duration_secs: 3600, last_run_at: '2026-12-10T12:00:00+08:00',
              },
            },
          },
        },
      };
    }
    if (command === '/stats-accounts/delete') {
      const remaining = fixture.accounts.filter((a) => (a as { key: string }).key !== 'CN:100000001');
      return {
        fishing: {
          selected_key: 'default',
          multi_account_enabled: fixture.backendMultiAccountEnabled,
          accounts: remaining,
          stats: { account_key: 'default', days: {}, totals: { total_catches: 0, fish: {} } },
        },
        harvest: {
          selected_key: 'default',
          multi_account_enabled: fixture.backendMultiAccountEnabled,
          accounts: remaining,
          stats: { kinds: {} },
        },
      };
    }
    return {
      selected_key: requestedKey,
      multi_account_enabled: fixture.backendMultiAccountEnabled,
      accounts: [],
      stats: { kinds: {} },
    };
  });
});

afterEach(async () => {
  if (root) await React.act(async () => root!.unmount());
  root = undefined;
  vi.unstubAllGlobals();
  setLanguage('zh-CN');
});

it('retries a stalled beachcombing task summary and ignores the late failure', async () => {
  vi.useFakeTimers();
  try {
    let fail!: (error: Error) => void;
    invokeMock.mockImplementationOnce(() => new Promise((_, reject) => { fail = reject; }));
    const dom = await renderStats(React.createElement(BeachcombingTaskSummary), 'zh-CN');
    await React.act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(allCopy(dom)).toContain('暂时无法读取赶海记录');
    expect(invokeMock).toHaveBeenCalledTimes(1);
    await React.act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect(allCopy(dom)).toContain('今天还没有自动赶海记录');
    await React.act(async () => fail(new Error('late failure')));
    expect(allCopy(dom)).toContain('今天还没有自动赶海记录');
    await React.act(async () => root!.unmount());
    root = undefined;
    await vi.advanceTimersByTimeAsync(5000);
    expect(invokeMock).toHaveBeenCalledTimes(2);
  } finally {
    vi.useRealTimers();
  }
});

describe('TaskStatsPage background reads', () => {
  it('traces the final stop read and clears its owner when a new run starts', async () => {
    vi.useFakeTimers();
    try {
      fixture.residentRun = 'run-a';
      await renderPage('zh-CN');
      const rerender = () => React.act(async () => root!.render(React.createElement(TaskStatsPage, { onClose: () => {} })));
      expect(trace.useIslandTrace).toHaveBeenLastCalledWith('stats', 'fish', 'fish-a', 104);
      fixture.residentRun = undefined;
      await rerender();
      fixture.revision = 105;
      await React.act(async () => { await vi.advanceTimersByTimeAsync(301); });
      expect(trace.useIslandTrace).toHaveBeenLastCalledWith('stats', 'fish', 'fish-a', 105);
      fixture.residentRun = 'run-b';
      await rerender();
      expect(trace.useIslandTrace).toHaveBeenLastCalledWith('stats', 'fish', undefined, undefined);
    } finally {
      vi.useRealTimers();
    }
  });

  it('counts a fallback poll only when it actually starts', async () => {
    vi.useFakeTimers();
    try {
      fixture.residentRun = 'run-a';
      await renderPage('zh-CN');
      await React.act(async () => { await vi.advanceTimersByTimeAsync(4500); });
      let release!: () => void;
      const pending = new Promise<void>(resolve => { release = resolve; });
      const original = invokeMock.getMockImplementation()!;
      invokeMock.mockImplementationOnce(async (...args) => { await pending; return original(...args); });
      journalHandlers.get('fishing-stats-changed')!();
      await React.act(async () => { await vi.advanceTimersByTimeAsync(500); });
      expect(trace.mark).not.toHaveBeenCalledWith('stats', 'recovery');
      await React.act(async () => release());
      await React.act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(trace.mark).toHaveBeenCalledWith('stats', 'recovery');
    } finally {
      vi.useRealTimers();
    }
  });

  it('scans desktop candidates read-only without replacing the account list', async () => {
    fixture.fishingRun = true;
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, args?: { accountKey?: string }) => {
      if (command !== 'get_fishing_stats_readonly') return original(command, args);
      const candidate = await original('/fishing-stats', args);
      candidate.accounts = candidate.accounts.filter((a: { key: string }) => a.key === args?.accountKey);
      candidate.stats.days['2026-12-10'].sessions[0] = { status: 'running', meta: { obsyc_run_id: 'run-a' } };
      return candidate;
    });
    const dom = await renderPage('zh-CN');
    expect(invokeMock).toHaveBeenCalledWith('get_fishing_stats_readonly', { accountKey: 'default' });
    expect(invokeMock).toHaveBeenCalledWith('/harvest-stats', { accountKey: 'default' });
    expect(allCopy(dom)).toContain('UID');
  });

  it.each([0, 2])('rearms the service day timer if it fires %i ms early', async early => {
    vi.useFakeTimers();
    fixture.realDay = true;
    try {
      vi.setSystemTime(new Date('2026-12-11T05:59:59+08:00'));
      await renderPage('zh-CN');
      invokeMock.mockClear();
      vi.setSystemTime(Date.now() - early);
      await React.act(async () => { await vi.advanceTimersByTimeAsync(1000); });
      if (early) {
        expect(invokeMock).not.toHaveBeenCalled();
        await React.act(async () => { await vi.advanceTimersByTimeAsync(early); });
      }
      expect(invokeMock).toHaveBeenCalledTimes(2);
      await React.act(async () => root!.unmount());
      root = undefined;
    } finally {
      fixture.realDay = false;
      vi.useRealTimers();
    }
  });

  it('reads immediately on stop, retries a lost final commit and cancels retries on restart', async () => {
    vi.useFakeTimers();
    try {
      fixture.running = true;
      await renderPage('zh-CN');
      invokeMock.mockClear();
      const rerender = () => React.act(async () => root!.render(React.createElement(TaskStatsPage, { onClose: () => {} })));
      fixture.running = false;
      await rerender();
      expect(invokeMock).toHaveBeenCalledTimes(2);
      await React.act(async () => { await vi.advanceTimersByTimeAsync(301); });
      expect(invokeMock).toHaveBeenCalledTimes(4);
      fixture.running = true;
      await rerender();
      expect(invokeMock).toHaveBeenCalledTimes(6);
      await React.act(async () => { await vi.advanceTimersByTimeAsync(1500); });
      expect(invokeMock).toHaveBeenCalledTimes(6);
      await React.act(async () => root!.unmount());
      root = undefined;
    } finally {
      fixture.running = false;
      vi.useRealTimers();
    }
  });

  it('merges journal bursts without invalidating a slow read or refreshing after unmount', async () => {
    await renderPage('zh-CN');
    const fishing = journalHandlers.get('fishing-stats-changed')!;
    const harvest = journalHandlers.get('harvest-stats-changed')!;
    const original = invokeMock.getMockImplementation()!;
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    invokeMock.mockClear().mockImplementationOnce(async (...args) => {
      await gate;
      return original(...args);
    });
    await React.act(async () => {
      fishing();
      for (let i = 0; i < 10; i++) (i % 2 ? fishing : harvest)();
    });
    expect(invokeMock).toHaveBeenCalledTimes(2);
    await React.act(async () => release());
    expect(invokeMock).toHaveBeenCalledTimes(4);
    await React.act(async () => root!.unmount());
    root = undefined;
    fishing();
    expect(invokeMock).toHaveBeenCalledTimes(4);
  });
});

describe('TaskStatsPage navigation', () => {
  it('keeps account choices through a failed switch without exposing the previous ledger', async () => {
    fixture.accounts.push({ key: 'CN:200000002', uid: '200000002', label: 'UID 200000002', days_count: 1 });
    const dom = await renderPage('zh-CN');
    const previous = 'UID 100***001（2 天）';
    const next = 'UID 200***002（1 天）';
    const exportButton = () => buttonByText(dom, '导出')!;
    expect(exportButton().matches(':disabled')).toBe(false);
    let reject!: (error: Error) => void;
    const pending = new Promise((_, fail) => { reject = fail; });
    invokeMock.mockClear().mockReturnValueOnce(pending).mockReturnValueOnce(pending);
    await React.act(async () => buttonByText(dom, next)!.click());
    expect(invokeMock).toHaveBeenCalledWith('/fishing-stats', { accountKey: 'CN:200000002' });
    expect(invokeMock).toHaveBeenCalledWith('/harvest-stats', { accountKey: 'CN:200000002' });
    expect(buttonByText(dom, previous)).toBeDefined();
    expect(exportButton().matches(':disabled')).toBe(true);

    await React.act(async () => reject(new Error('offline')));
    expect(allCopy(dom)).toContain('offline');
    expect(allCopy(dom)).not.toContain('200000002');
    expect(exportButton().matches(':disabled')).toBe(true);
    await openStatsMore(dom);
    expect(buttonByName(dom, '移除 UID')).toBeUndefined();
    expect(buttonByName(dom, '清空统计')!.matches(':disabled')).toBe(true);
    await openStatsMore(dom);

    fixture.accounts = fixture.accounts.slice(0, 2);
    await React.act(async () => buttonByText(dom, previous)!.click());
    expect(invokeMock).toHaveBeenCalledWith('/fishing-stats', { accountKey: 'CN:100000001' });
    expect(allCopy(dom)).not.toContain('offline');
    expect(allCopy(dom)).not.toContain(next);
    expect(exportButton().matches(':disabled')).toBe(false);

    // A later partial refresh must not revive choices removed by the successful read.
    const fallback = { selected_key: 'default', accounts: [fixture.accounts[1]], stats: { kinds: {} } };
    invokeMock.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(fallback);
    await React.act(async () => buttonByName(dom, '刷新')!.click());
    expect(allCopy(dom)).toContain('offline');
    expect(allCopy(dom)).not.toContain(next);
  });

  it('retains choices known only to the failed ledger until it responds again', async () => {
    const dom = await renderPage('zh-CN');
    const previous = 'UID 100***001（2 天）';
    invokeMock.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({
      selected_key: 'default', accounts: [fixture.accounts[1]], stats: { kinds: {} },
    });
    await React.act(async () => buttonByText(dom, '默认记录（5 天）')!.click());
    expect(allCopy(dom)).toContain('offline');
    expect(buttonByText(dom, previous)).toBeDefined();
    fixture.accounts = [];
    await React.act(async () => buttonByName(dom, '刷新')!.click());
    expect(allCopy(dom)).not.toContain('offline');
    expect(allCopy(dom)).not.toContain(previous);
  });

  it('restores both tab levels on a new window, independent of locale and layout', async () => {
    const saved = new Map<string, string>();
    const storage = {
      getItem: (key: string) => saved.get(key) ?? null,
      setItem: (key: string, value: string) => { saved.set(key, value); },
    };
    const first = await renderPage('zh-CN', storage);
    await React.act(async () => buttonByName(first, '总览')!.click());
    await React.act(async () => buttonByName(first, '捕虫报告')!.click());
    await React.act(async () => root!.unmount());
    fixture.isMobile = true;
    const next = await renderPage('en-US', storage);
    expect(buttonByText(next, 'Overview')?.getAttribute('aria-selected')).toBe('true');
    const selectedReport = next.document.body.elements('button')
      .find((el) => el.getAttribute('data-selection-key') === 'insect');
    expect(selectedReport?.getAttribute('aria-selected')).toBe('true');
  });

  it('keeps searches local to each report and restores them on return', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '总览')!.click());
    await React.act(async () => dom.document.body.elements('input')[0].input(KNOWN_FISH));
    await React.act(async () => buttonByName(dom, '赶海报告')!.click());
    expect(dom.document.body.elements('output')[0].getAttribute('data-query')).toBe('');
    const fish = dom.document.body.elements('button').find(el => el.getAttribute('data-selection-key') === 'fish');
    await React.act(async () => fish!.click());
    expect(dom.document.body.elements('input')[0].value).toBe(KNOWN_FISH);
  });

  it('runs the daily map sync separately from preference scanning and honors global stop', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '友邻日报')!.click());
    runWorkbenchTask.mockImplementationOnce(({ signal }: { signal: AbortSignal }) =>
      new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true })));
    await React.act(async () => {
      buttonByText(dom, '一键同步')!.click();
      await vi.dynamicImportSettled();
    });
    expect(runWorkbenchTask).toHaveBeenCalledWith(expect.objectContaining({
      instanceId: 'obsyc-neighbor-daily-sync', taskName: 'neighbor_daily_scan',
      entry: 'Obsyc_NpcVisit', params: { target_mode: 'sync_daily' },
    }));
    expect(buttonByText(dom, '停止同步')).toBeTruthy();
    await React.act(async () => { dom.document.dispatchEvent(new WorkbenchEvent('mxu-stop-tasks')); });
    expect(buttonByText(dom, '一键同步')).toBeTruthy();
  });

  it('only offers ability edits to neighbors who have an ability in game', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '友邻日报')!.click());
    await React.act(async () => buttonByName(dom, '2026-12-07')!.click());
    const editors = dom.document.body.elements('button')
      .filter(el => el.textContent === '— ▾' || el.textContent === '完成 ▾')
      .map(el => el.getAttribute('aria-label')?.split(' · ')[0]);
    expect(editors.sort()).toEqual(['伊佐奇', '蛮蛮'].sort());
  });

  it('lets a map-only row add a missing stone count', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '友邻日报')!.click());
    await React.act(async () => buttonByName(dom, '2026-12-08')!.click());
    const empty = buttonByText(dom, '— ▾');
    await React.act(async () => empty!.click());
    await React.act(async () => buttonByText(dom, '完成 1 次')!.click());
    expect(invokeMock).toHaveBeenCalledWith('/neighbor-stats/update', {
      edit: { name: '热贝尔', day: '2026-12-08', task: 'special', revision: '1', status: '完成1次' },
    });
  });

  it('edits the daily stone count separately from other abilities', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '友邻日报')!.click());
    await React.act(async () => buttonByText(dom, '完成 2 次 ▾')!.click());
    for (const n of [0, 1, 2, 3]) expect(buttonByText(dom, `完成 ${n} 次`)).toBeTruthy();
    await React.act(async () => buttonByText(dom, '完成 3 次')!.click());
    expect(invokeMock).toHaveBeenCalledWith('/neighbor-stats/update', {
      edit: { name: '热贝尔', day: '2026-12-10', task: 'special', revision: '1', status: '完成3次' },
    });
  });

  it('shows daily neighbor results and reasons without harvest controls', async () => {
    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '友邻日报')!.click());
    expect(buttonByName(dom, '日报')?.getAttribute('aria-selected')).toBe('true');
    expect(buttonByName(dom, '捕虫报告')).toBeTruthy();
    expect(dom.document.body.textContent).toContain('云果');
    expect(buttonByName(dom, '一键同步')).toBeTruthy();
    const dateCell = (day: string) => buttonByName(dom, day)!;
    expect(dateCell('2026-12-10').getAttribute('aria-pressed')).toBe('true');
    await React.act(async () => dateCell('2026-12-09').click());
    expect(dom.document.body.textContent).toContain('暂无友邻记录');
    expect(dom.document.body.textContent).not.toContain('云果');
    await React.act(async () => dateCell('2026-12-10').click());
    await React.act(async () => buttonByName(dom, '上个月')!.click());
    expect(dateCell('2026-11-01').getAttribute('aria-pressed')).toBe('true');
    expect(dom.document.body.textContent).not.toContain('云果');
    await React.act(async () => buttonByName(dom, '下个月')!.click());
    expect(dateCell('2026-12-10').getAttribute('aria-pressed')).toBe('true');
    expect(buttonByText(dom, '已接受 ▾')).toBeTruthy();
    await React.act(async () => buttonByText(dom, '未刷新 ▾')!.click());
    expect(buttonByName(dom, '标记为已接受')).toBeTruthy();
    expect(dom.document.body.textContent).toContain('未找到礼物');
    await React.act(async () => buttonByText(dom, '待核实 ▾')!.click());
    await React.act(async () => buttonByName(dom, '标记为完成')!.click());
    expect(invokeMock).toHaveBeenCalledWith('/neighbor-stats/update', {
      edit: { name: '云果', day: '2026-12-10', task: 'gift', revision: '1', status: '完成' },
    });
    await React.act(async () => buttonByText(dom, '完成 ▾')!.click());
    await React.act(async () => buttonByName(dom, '重置为未执行')!.click());
    expect(buttonByText(dom, '未执行 ▾')).toBeTruthy();
    expect(dom.document.body.textContent).not.toContain('清空统计');
  });

  it('falls back on unknown values and remains usable when storage is blocked', async () => {
    const dom = await renderPage('zh-CN', {
      getItem: () => 'retired-tab',
      setItem: () => { throw new Error('storage denied'); },
    });
    expect(buttonByName(dom, '日报')?.getAttribute('aria-selected')).toBe('true');
    await React.act(async () => buttonByName(dom, '赶海报告')!.click());
    expect(buttonByName(dom, '赶海报告')?.getAttribute('aria-selected')).toBe('true');
  });
});

describe('TaskStatsPage localization', () => {
  it.each([
    ['vi-VN', 'Tổng quan', 'Bảng xếp hạng loài cá toàn thời gian', 'Bản ghi mặc định (5 ngày)'],
    ['en-US', 'Overview', 'All-time species ranking', 'Default record (5 d)'],
  ])('renders %s daily header and overview without Chinese copy', async (language, overview, ranking, defaultAccount) => {
    const dom = await renderPage(language);
    const daily = allCopy(dom);
    expect(daily).toContain(defaultAccount);
    expect(daily).not.toMatch(CJK);

    await React.act(async () => buttonByName(dom, overview)!.click());
    const copy = allCopy(dom);
    expect(copy).toContain(ranking);
    expect(copy).toContain((1234).toLocaleString(language));

    const knownLocalized = localizedCreatureName(KNOWN_FISH, language);
    expect(knownLocalized).not.toMatch(CJK);
    expect(copy).toContain(knownLocalized);
    // Unknown OCR names have no translation and are intentionally shown as recorded.
    expect(localizedCreatureName(UNKNOWN_FISH, language)).toBe(UNKNOWN_FISH);
    expect(copy.split(UNKNOWN_FISH).join('')).not.toMatch(CJK);

    // Clear confirmation dialog.
    await openStatsMore(dom);
    await React.act(async () => buttonByName(dom, language === 'vi-VN' ? 'Xóa thống kê' : 'Clear stats')!.click());
    const dialog = dom.document.body.elements('div').find((el) => el.getAttribute('role') === 'dialog');
    expect(dialog?.textContent).toContain('UID 100***001');
    expect(dialog?.textContent ?? '').not.toMatch(CJK);
    // Cancel clear dialog, then verify Remove UID dialog is localized without CJK and invokes backend command.
    await React.act(async () => buttonByName(dom, language === 'vi-VN' ? 'Hủy' : 'Cancel')!.click());
    await openStatsMore(dom);
    const removeBtn = buttonByName(dom, language === 'vi-VN' ? 'Xóa UID' : 'Remove UID');
    expect(removeBtn).toBeDefined();
    await React.act(async () => removeBtn!.click());
    const removeDialog = dom.document.body.elements('div').find((el) => el.getAttribute('role') === 'dialog');
    expect(removeDialog?.textContent).toContain('UID 100***001');
    expect(removeDialog?.textContent ?? '').not.toMatch(CJK);
    const confirmRemoveBtn = removeDialog!
      .elements('button')
      .find((b) => b.textContent.trim() === (language === 'vi-VN' ? 'Xác nhận xóa' : 'Remove UID'));
    expect(confirmRemoveBtn).toBeDefined();
    await React.act(async () => confirmRemoveBtn!.click());
    expect(invokeMock).toHaveBeenCalledWith('/stats-accounts/delete', { accountKey: 'CN:100000001' });
  });

  it('matches the species search box against localized names in Vietnamese', async () => {
    const dom = await renderPage('vi-VN');
    await React.act(async () => buttonByName(dom, 'Tổng quan')!.click());
    const knownLocalized = localizedCreatureName(KNOWN_FISH, 'vi-VN');
    const query = knownLocalized.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/đ/gi, 'd').split(' ')[0];
    const input = dom.document.body.elements('input')[0];
    await React.act(async () => input.input(query));
    const rows = dom.document.body.elements('tr').map((tr) => tr.textContent);
    expect(rows.some((row) => row.includes(knownLocalized))).toBe(true);
    expect(rows.some((row) => row.includes(UNKNOWN_FISH))).toBe(false);
  });

  it('masks encoded and plain account keys in read errors without hiding diagnostics', async () => {
    const dom = await renderPage('zh-CN');
    invokeMock.mockRejectedValueOnce(new Error(
      'API GET /fishing-stats?accountKey=CN%3A100000001 failed (503): UID 100000001, CN:100000001, task 123456',
    ));
    await React.act(async () => buttonByName(dom, '刷新')!.click());
    expect(invokeMock).toHaveBeenCalledWith('/fishing-stats', { accountKey: 'CN:100000001' });
    expect(allCopy(dom)).toContain(
      '/fishing-stats?accountKey=CN%3A100***001 failed (503): UID 100***001, CN:100***001, task 123456',
    );
    expect(allCopy(dom)).not.toContain('100000001');
  });

  it('masks UID filenames in removal failures but sends the original key', async () => {
    const dom = await renderPage('zh-CN');
    await openStatsMore(dom);
    await React.act(async () => buttonByName(dom, '移除 UID')!.click());
    invokeMock.mockRejectedValueOnce('fishing_stats\\CN\\100000001.json: access denied');
    await React.act(async () => buttonByName(dom, '确认移除')!.click());
    expect(invokeMock).toHaveBeenCalledWith('/stats-accounts/delete', { accountKey: 'CN:100000001' });
    expect(toast.error).toHaveBeenCalledWith('移除 UID 失败：fishing_stats\\CN\\100***001.json: access denied');
  });

  it('masks the UID middle digits by default and reveals the full UID from the eye toggle', async () => {
    const dom = await renderPage('zh-CN');
    expect(allCopy(dom)).toContain('UID 100***001（2 天）');
    const show = buttonByName(dom, '显示完整 UID');
    expect(show).toBeDefined();
    await React.act(async () => show!.click());
    expect(allCopy(dom)).toContain('UID 100000001（2 天）');
    const hide = buttonByName(dom, '隐藏 UID 中间位');
    expect(hide).toBeDefined();
    await React.act(async () => hide!.click());
    expect(allCopy(dom)).toContain('UID 100***001（2 天）');
    expect(allCopy(dom)).not.toContain('UID 100000001');
  });

  it('hides the eye toggle when the single-account default record has no UID', async () => {
    fixture.multiAccountStats = false;
    fixture.backendMultiAccountEnabled = false;
    fixture.accounts = [
      { key: 'default', uid: null, label: '默认记录', days_count: 5, updated_at: '2026-12-10T12:00:00+08:00' },
    ];

    const dom = await renderPage('zh-CN');
    // 单账号默认记录下没有渲染 UID 标签（既无下拉也无徽标），不能只留一个孤立的眼睛按钮。
    expect(allCopy(dom)).toContain('单账号模式');
    expect(buttonByName(dom, '显示完整 UID')).toBeUndefined();
    expect(allCopy(dom)).not.toContain('显示完整 UID');
  });

  it('hides the eye toggle when the single-account selection is not in the account list', async () => {
    fixture.multiAccountStats = false;
    fixture.backendMultiAccountEnabled = false;
    // 单账号模式下选中 default 但返回列表里只有历史 UID 账号：无下拉、无徽标。
    fixture.accounts = [
      { key: 'CN:100000001', uid: '100000001', label: 'UID 100000001', days_count: 2, updated_at: '2026-12-10T12:00:00+08:00' },
    ];

    const dom = await renderPage('zh-CN');
    expect(allCopy(dom)).toContain('单账号模式');
    expect(buttonByName(dom, '显示完整 UID')).toBeUndefined();
    expect(allCopy(dom)).not.toContain('显示完整 UID');
  });

  it('lets the user confirm the only visible UID for Bot queries without switching ledgers', async () => {
    fixture.botCommands = true;
    fixture.accounts = fixture.accounts.slice(0, 1);
    const storage = { getItem: () => null, setItem: vi.fn() };
    const dom = await renderPage('zh-CN', storage);
    expect(getSelectedFishingAccountKey()).toBeNull();
    invokeMock.mockClear();
    await React.act(async () => buttonByText(dom, 'UID 100***001（2 天）')!.click());
    expect(getSelectedFishingAccountKey()).toBe('CN:100000001');
    expect(storage.setItem).toHaveBeenCalledWith('obsyc.selectedFishingAccountKey', 'CN:100000001');
    expect(invokeMock).not.toHaveBeenCalled();
  });

  it('keeps the eye toggle for a single UID account shown as a badge', async () => {
    fixture.accounts = [
      { key: 'CN:100000001', uid: '100000001', label: 'UID 100000001', days_count: 2, updated_at: '2026-12-10T12:00:00+08:00' },
    ];

    const dom = await renderPage('zh-CN');
    // 只有一个 UID 账号时不下拉，改渲染单账号徽标，眼睛按钮应随之出现。
    expect(allCopy(dom)).toContain('UID 100***001');
    const show = buttonByName(dom, '显示完整 UID');
    expect(show).toBeDefined();
    await React.act(async () => show!.click());
    expect(allCopy(dom)).toContain('UID 100000001');
  });

  it('keeps the original Chinese copy in zh-CN', async () => {
    const dom = await renderPage('zh-CN');
    const daily = allCopy(dom);
    for (const text of ['日报', '总览', '渔获报告', '赶海报告', '捕虫报告', '2026 年 12 月', '今天', 'UID 100***001（2 天）', '默认记录（5 天）']) {
      expect(daily).toContain(text);
    }
    expect(daily).toContain('导出本地钓鱼统计 JSON');
    await openStatsMore(dom);
    expect(allCopy(dom)).toContain('清空统计');
    expect(allCopy(dom)).toContain('移除 UID');
    await React.act(async () => {
      dom.document.body
        .elements('button')
        .find((b) => b.getAttribute('aria-haspopup') === 'menu')!
        .click();
    });

    await React.act(async () => buttonByName(dom, '总览')!.click());
    const copy = allCopy(dom);
    for (const text of [
      '累计渔获', '金色 0', '紫色 20', '焕彩 3', '金边 12（1%）', '新图鉴 2', '平均 617 条/时 · 单轮最佳 80 条/时',
      '已记录', '收竿率 82%', '全周期鱼种排行榜', '搜索鱼种名称或拼音', KNOWN_FISH, '各钓鱼模式统计对比',
      '首次记录：', '5 次', '钓获 800 条', '累计渔获收益估算',
    ]) {
      expect(copy).toContain(text);
    }
  });

  it('trusts store multiAccountStats over a stale backend snapshot after toggling off -> on', async () => {
    fixture.multiAccountStats = true;
    fixture.backendMultiAccountEnabled = false;

    const dom = await renderPage('zh-CN');
    const copy = allCopy(dom);
    expect(copy).not.toContain('单账号模式');
    expect(invokeMock).toHaveBeenCalledWith('/fishing-stats', { accountKey: 'CN:100000001' });
  });

  it('navigates between months on mobile when single-account badge is shown without historical UIDs', async () => {
    fixture.multiAccountStats = false;
    fixture.backendMultiAccountEnabled = false;
    fixture.isMobile = true;
    fixture.accounts = [
      { key: 'default', uid: null, label: '默认记录', days_count: 5, updated_at: '2026-12-01T12:00:00+08:00' },
    ];

    const dom = await renderPage('zh-CN');
    expect(allCopy(dom)).toContain('单账号模式');
    const prevMonthBtn = dom.document.body
      .elements('button')
      .find((b) => b.getAttribute('aria-label') === '上个月');
    expect(prevMonthBtn).toBeDefined();
    await React.act(async () => prevMonthBtn!.click());
    expect(allCopy(dom)).toContain('2026 年 11 月');
    await React.act(async () => buttonByName(dom, '下个月')!.click());
    expect(allCopy(dom)).toContain('2026 年 12 月');
  });

  it.each([false, true])('keeps destructive actions behind More after refresh (mobile=%s)', async (mobile) => {
    fixture.isMobile = mobile;
    const dom = await renderPage('zh-CN');
    const buttons = dom.document.body.elements('button');
    const refresh = buttonByName(dom, '刷新');
    const more = buttons.find(b => b.getAttribute('aria-haspopup') === 'menu');
    expect(refresh).toBeDefined();
    expect(buttons.indexOf(more!)).toBeGreaterThan(buttons.indexOf(refresh!));
    const reads = () => invokeMock.mock.calls.filter(([cmd]) => cmd === '/fishing-stats').length;
    const beforeRefresh = reads();
    await React.act(async () => refresh!.click());
    expect(reads()).toBeGreaterThan(beforeRefresh);
    const activeMenu = () => dom.document.body.elements()
      .find(el => el.getAttribute('role') === 'menu' && el.getAttribute('aria-hidden') !== 'true');
    expect(more!.getAttribute('aria-expanded')).toBe('false');
    expect(activeMenu()).toBeUndefined();
    await openStatsMore(dom);
    expect(activeMenu()?.textContent).toContain('移除 UID');
    expect(activeMenu()?.textContent).toContain('清空统计');
    expect(dom.document.body.elements().some(el => el.getAttribute('role') === 'dialog')).toBe(false);
    const commands = invokeMock.mock.calls.map(([cmd]) => cmd);
    for (const command of ['/stats-accounts/delete', '/fishing-stats/clear', '/harvest-stats/clear']) {
      expect(commands).not.toContain(command);
    }
  });

  it('filters overview all-time species ranking by habitat/area, recalculates shares, and isolates unclassified fish', async () => {
    fixture.fish = {
      金翅雀鲷: { count: 70, last_caught_at: '2026-12-10T12:00:00+08:00' },
      鳇鱼: { count: 2, radiant_count: 1, rarity: 'gold', last_caught_at: '2026-12-10T11:00:00+08:00' },
      红纹刺鳅: { count: 8, rarity: 'purple', last_caught_at: '2026-12-10T10:00:00+08:00' },
      [UNKNOWN_FISH]: { count: 20, last_caught_at: '2026-12-09T12:00:00+08:00' },
    };

    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '总览')!.click());

    const lowlakeBtn = dom.document.body
      .elements('button')
      .find((b) => b.getAttribute('data-habitat-option') === 'lowlake')!;
    expect(lowlakeBtn).toBeDefined();
    await React.act(async () => lowlakeBtn.click());

    const summary = dom.document.body
      .elements('div')
      .find((el) => el.getAttribute('data-water-rarity-summary') === 'true')!;
    expect(summary.textContent).toContain('低处湖泊已钓 2 种');
    expect(summary.textContent).toContain('普通 0');
    expect(summary.textContent).toContain('紫 1');
    expect(summary.textContent).toContain('金 1');

    const rows = () => dom.document.body.elements('tbody')[0].elements('tr').map((tr) => tr.textContent);
    expect(rows()).toHaveLength(2);
    expect(rows().some((row) => row.includes('红纹刺鳅') && row.includes('80%'))).toBe(true);
    expect(rows().some((row) => row.includes('鳇鱼') && row.includes('20%'))).toBe(true);
    expect(rows().some((row) => row.includes('金翅雀鲷'))).toBe(false);

    const unclassifiedBtn = dom.document.body
      .elements('button')
      .find((b) => b.getAttribute('data-habitat-option') === 'unclassified')!;
    await React.act(async () => unclassifiedBtn.click());
    expect(rows()).toHaveLength(1);
    expect(rows()[0]).toContain(UNKNOWN_FISH);
    expect(rows()[0]).toContain('100%');
  });

  it('links Traditional Chinese variants and radiant-prefixed fish names to clickable handbook previews in overview', async () => {
    fixture.fish = {
      玫瑰斑馬魚: { count: 4, rarity: 'purple', last_caught_at: '2026-12-10T12:00:00+08:00' },
      焕彩红纹刺鳅: { count: 3, radiant_count: 1, rarity: 'purple', last_caught_at: '2026-12-10T11:00:00+08:00' },
      [UNKNOWN_FISH]: { count: 2, last_caught_at: '2026-12-09T12:00:00+08:00' },
    };

    const dom = await renderPage('zh-CN');
    await React.act(async () => buttonByName(dom, '总览')!.click());

    const tableButtons = dom.document.body.elements('tbody')[0].elements('button').map((b) => b.textContent);
    expect(tableButtons.some((text) => text.includes('玫瑰斑馬魚'))).toBe(true);
    expect(tableButtons.some((text) => text.includes('焕彩红纹刺鳅'))).toBe(true);
    expect(tableButtons.some((text) => text.includes(UNKNOWN_FISH))).toBe(false);
  });
});
