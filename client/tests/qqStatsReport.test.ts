import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '@/i18n';
import { getSelectedFishingAccountKey, rememberSelectedFishingAccountKey } from '@/utils/fishingAccounts';
import * as core from '@tauri-apps/api/core';
import { useAppStore } from '@/stores/appStore';
import {
  sendQqStats,
  resolveQqStatsScope,
  selectQqStatsInstance,
  selectQqStatsSessions,
  statsContainsAccount,
} from '@/services/qqStatsReport';
import type {
  FishingSessionEntry,
  FishingStatsResponse,
} from '@/utils/fishingStats';

vi.mock('@tauri-apps/api/core', async original => ({
  ...await original<typeof import('@tauri-apps/api/core')>(),
  invoke: vi.fn(),
}));

function session(
  id: string,
  status: string,
  run: string | undefined,
  startedAt = '2026-12-17T00:00:00+08:00',
  taskId = 7,
): FishingSessionEntry {
  return {
    id,
    session_id: id,
    mode: 'coastal',
    started_at: startedAt,
    duration_secs: 0,
    status,
    casts: 0,
    catches: 0,
    gold_catches: 0,
    new_catches: 0,
    eats: 0,
    escaped: 0,
    timeouts: 0,
    meta: run ? { obsyc_run_id: run, obsyc_task_id: taskId } : { obsyc_task_id: taskId },
  };
}

const activeRunStartedAt = Date.parse('2026-12-17T00:00:00+08:00');

const stats: FishingStatsResponse = {
  selected_key: 'default',
  accounts: [],
  stats: {
    schema_version: 1,
    scope: 'default',
    account_key: 'default',
    days: {
      '2026-12-17': {
        sessions: [
          session('current', 'running', 'run-current'),
          session('stale', 'running', 'run-old'),
          session('finished', 'completed', 'run-current'),
        ],
      },
      '2026-12-16': {
        sessions: [session('yesterday', 'completed', 'run-yesterday')],
      },
    },
  },
};

describe('Bot fishing report session selection', () => {
  it('progress is limited to the active auto-flow run', () => {
    const selected = selectQqStatsSessions(
      'progress',
      stats,
      'run-current',
      activeRunStartedAt,
      [7],
      '2026-12-17',
    );
    expect(selected.map((entry) => entry.id)).toEqual(['current']);
  });

  it('progress is empty when no auto-flow is active', () => {
    expect(
      selectQqStatsSessions('progress', stats, undefined, undefined, [], '2026-12-17'),
    ).toEqual([]);
  });

  it('falls back to the run start time for journals without obsyc_run_id', () => {
    const legacy: FishingStatsResponse = {
      ...stats,
      stats: {
        ...stats.stats,
        days: {
          '2026-12-17': {
            sessions: [
              session('active-legacy', 'running', undefined, '2026-12-17T00:01:00+08:00'),
              session('stale-legacy', 'running', undefined, '2026-12-16T23:50:00+08:00'),
              session('other-run', 'running', 'run-old', '2026-12-17T00:01:00+08:00'),
            ],
          },
        },
      },
    };
    const selected = selectQqStatsSessions(
      'progress',
      legacy,
      'run-current',
      activeRunStartedAt,
      [7],
      '2026-12-17',
    );
    expect(selected.map((entry) => entry.id)).toEqual(['active-legacy']);
  });

  it('progress excludes sessions from another native task in the same run', () => {
    const withTask: FishingStatsResponse = {
      ...stats,
      stats: {
        ...stats.stats,
        days: {
          '2026-12-17': {
            sessions: [
              session('task-7', 'running', 'run-current', '2026-12-17T00:00:00+08:00', 7),
              session('task-9', 'running', 'run-current', '2026-12-17T00:00:00+08:00', 9),
            ],
          },
        },
      },
    };
    const selected = selectQqStatsSessions(
      'progress',
      withTask,
      'run-current',
      activeRunStartedAt,
      [7],
      '2026-12-17',
    );
    expect(selected.map((entry) => entry.id)).toEqual(['task-7']);
  });

  it('summary includes every session of the current game day only', () => {
    const selected = selectQqStatsSessions(
      'summary',
      stats,
      'run-current',
      activeRunStartedAt,
      [7],
      '2026-12-17',
    );
    expect(selected.map((entry) => entry.id)).toEqual(['current', 'stale', 'finished']);
  });

  it('freezes the game day at query time across the 06:00 reset', () => {
    const beforeReset = resolveQqStatsScope(
      'summary',
      false,
      undefined,
      undefined,
      Date.parse('2026-12-17T05:59:00+08:00'),
    );
    const afterReset = resolveQqStatsScope(
      'summary',
      false,
      undefined,
      undefined,
      Date.parse('2026-12-17T06:01:00+08:00'),
    );
    expect(beforeReset?.gameDay).toBe('2026-12-16');
    expect(afterReset?.gameDay).toBe('2026-12-17');
  });

  it('progress follows the running instance even when another tab is foregrounded', () => {
    const instances = [
      { id: 'idle', isRunning: false },
      { id: 'running', isRunning: true, activeRunId: 'run-1' },
    ];
    expect(selectQqStatsInstance('progress', instances, 'idle')?.id).toBe('running');
    expect(selectQqStatsInstance('summary', instances, 'idle')?.id).toBe('idle');
    expect(selectQqStatsInstance('progress', instances, 'running')?.id).toBe('running');
  });

  it('rejects a scoped account that is no longer present in stats.accounts', () => {
    const response: FishingStatsResponse = {
      ...stats,
      accounts: [
        { key: 'CN:102337276', uid: '102337276', label: 'UID 102337276', days_count: 1, updated_at: null },
      ],
    };
    expect(statsContainsAccount(response, 'CN:102337276')).toBe(true);
    expect(statsContainsAccount(response, 'CN:102337275')).toBe(false);
    expect(statsContainsAccount(stats, 'default')).toBe(false);
  });
});

describe('Bot account resolution', () => {
  const invoke = vi.mocked(core.invoke);
  const accountKey = 'CN:100000001';
  const unique = { accountKey, source: 'unique', staleSelection: false, hadLedger: true };
  const ledger = {
    selected_key: accountKey,
    accounts: [{ key: accountKey }],
    multi_account_enabled: true,
    stats: { ...stats.stats, account_key: accountKey },
  };

  beforeEach(() => {
    const state = useAppStore.getState();
    vi.spyOn(useAppStore, 'getState').mockReturnValue({
      ...state,
      multiAccountStats: true,
      activeInstanceId: 'active',
      instances: [{ ...state.instances[0], id: 'active', isRunning: true, activeRunId: 'run-current' }],
      instancePendingTaskIds: { active: [7] },
    });
    rememberSelectedFishingAccountKey(null);
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-12-18T05:59:59+08:00'));
  });

  afterEach(() => {
    rememberSelectedFishingAccountKey(null);
    vi.useRealTimers();
    invoke.mockReset();
    vi.restoreAllMocks();
  });

  it.each(['progress', 'summary'] as const)('uses the sole UID for %s without persisting it', async kind => {
    invoke.mockImplementationOnce(async () => {
      vi.setSystemTime(new Date('2026-12-18T06:00:01+08:00'));
      useAppStore.getState().instancePendingTaskIds.active[0] = 99;
      return unique;
    }).mockResolvedValueOnce(ledger);
    await sendQqStats(kind, 'single');
    expect(invoke).toHaveBeenNthCalledWith(1, 'resolve_bot_stats_account', { selectedAccountKey: null });
    expect(invoke).toHaveBeenNthCalledWith(2, 'get_fishing_stats_readonly', { accountKey, botAccount: unique });
    expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', expect.objectContaining({
      requestId: 'single', markdown: expect.any(String),
    }));
    expect(getSelectedFishingAccountKey()).toBeNull();
  });

  it.each([null, 'CN:100000003'])('clears only the stale selection, preserving a later choice %s', async next => {
    rememberSelectedFishingAccountKey('CN:100000002');
    invoke.mockImplementationOnce(async () => {
      if (next) rememberSelectedFishingAccountKey(next);
      return { ...unique, staleSelection: true };
    }).mockResolvedValueOnce(ledger);
    await sendQqStats('summary', 'recover');
    expect(invoke).toHaveBeenNthCalledWith(1, 'resolve_bot_stats_account', { selectedAccountKey: 'CN:100000002' });
    expect(getSelectedFishingAccountKey()).toBe(next);
    expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', expect.objectContaining({ markdown: expect.any(String) }));
  });

  it.each([
    ['missing', 'notification.botStatsAccountUnknown'],
    ['multiple', 'notification.botStatsMultipleAccounts'],
  ] as const)('explains %s without reading a ledger', async (source, message) => {
    rememberSelectedFishingAccountKey('CN:100000002');
    invoke.mockResolvedValueOnce({ accountKey: null, source, staleSelection: true, hadLedger: false });
    await sendQqStats('summary', 'unknown');
    expect(invoke).toHaveBeenCalledTimes(2);
    expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', { requestId: 'unknown', plain: i18n.t(message) });
    expect(getSelectedFishingAccountKey()).toBeNull();
  });

  it.each([{ accounts: [] }, { selected_key: 'default' }, { multi_account_enabled: false }])(
    'stops on a changed ledger or mode %o', async changed => {
      invoke.mockResolvedValueOnce(unique).mockResolvedValueOnce({ ...ledger, ...changed });
      await sendQqStats('summary', 'changed');
      expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', {
        requestId: 'changed', plain: i18n.t('notification.botStatsScopeChanged'),
      });
    },
  );

  it('rejects a default ledger when multi-account mode is enabled during the read', async () => {
    const state = useAppStore.getState();
    state.multiAccountStats = false;
    invoke.mockResolvedValueOnce({ accountKey: 'default', source: 'default', staleSelection: false, hadLedger: true })
      .mockImplementationOnce(async () => {
        state.multiAccountStats = true;
        return { ...stats, multi_account_enabled: false, accounts: [{ key: 'default' }] };
      });
    await sendQqStats('summary', 'changed-mode');
    expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', {
      requestId: 'changed-mode', plain: i18n.t('notification.botStatsScopeChanged'),
    });
  });

  it('reports a failed scan without discarding the selection', async () => {
    rememberSelectedFishingAccountKey(accountKey);
    invoke.mockRejectedValueOnce(new Error('unreadable'));
    await sendQqStats('summary', 'failed');
    expect(invoke).toHaveBeenLastCalledWith('qq_stats_reply', {
      requestId: 'failed', plain: i18n.t('notification.botStatsReadFailed'),
    });
    expect(getSelectedFishingAccountKey()).toBe(accountKey);
  });
});

it('escapes Markdown only in the QQ stats reply after filtering the stop reason', async () => {
  const state = useAppStore.getState();
  const app = vi.spyOn(useAppStore, 'getState').mockReturnValue({ ...state, multiAccountStats: false });
  const invoke = vi.mocked(core.invoke);
  const finished = { ...session('one', 'completed', 'run'), stop_reason: '*stop* [A] https://example.org/private' };
  const botAccount = { accountKey: 'default', source: 'default', staleSelection: false, hadLedger: true };
  invoke.mockResolvedValueOnce(botAccount).mockResolvedValueOnce({
    ...stats, multi_account_enabled: false, accounts: [{ key: 'default' }], stats: { ...stats.stats, days: { '2026-12-17': { sessions: [finished] } } },
  }).mockResolvedValueOnce(undefined);
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(new Date('2026-12-17T12:00:00+08:00'));
  try {
    await sendQqStats('summary', 'stats-query');
    expect(invoke).toHaveBeenCalledTimes(3);
    expect(invoke).toHaveBeenNthCalledWith(2, 'get_fishing_stats_readonly', { accountKey: 'default', botAccount });
    expect(invoke).toHaveBeenNthCalledWith(3, 'qq_stats_reply', {
      requestId: 'stats-query',
      plain: expect.stringContaining('*stop* [A]'),
      markdown: expect.stringContaining('\\*stop\\* \\[A\\]'),
    });
    expect(JSON.stringify(invoke.mock.calls[2])).not.toMatch(/example|private/);
  } finally {
    vi.useRealTimers();
    invoke.mockReset();
    app.mockRestore();
  }
});
