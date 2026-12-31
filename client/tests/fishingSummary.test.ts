import { beforeEach, describe, expect, it, vi } from 'vitest';
import fishing from '../../tasks/Fishing.json';
import i18n, { setLanguage } from '@/i18n';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { apiGet } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';
import {
  aggregateFishingSessions,
  buildFishingSummary,
  collectFishingSessions,
  formatFishingSummary,
  loadFishingAggregate,
  type FishingProgressScope,
} from '@/utils/fishingSummary';
import type { FishingSessionEntry, FishingStatsResponse } from '@/components/FishingReportPanel';

vi.mock('@/utils/hostClient', () => ({ apiGet: vi.fn() }));
vi.mock('@/stores/accountStateStore', () => ({
  useAccountStateStore: { getState: vi.fn() },
}));
vi.mock('@/utils/logger', () => ({
  loggers: { app: { warn: vi.fn() } },
}));
beforeEach(() => setLanguage('zh-CN'));
const mockGet = vi.mocked(apiGet);
/** Whose statistics an address asks for */
const accountOf = (path: string) => new URLSearchParams(path.split('?')[1]).get('accountKey');
const mockGetState = vi.mocked(useAccountStateStore.getState);
const mockWarn = vi.mocked(loggers.app.warn);

const RUN_START = Date.parse('2026-01-01T10:00:00+08:00');
const RUN_END = Date.parse('2026-01-01T11:00:00+08:00');

function tr(key: string, vars?: Record<string, unknown>): string {
  return i18n.t(`taskRuntime.${key}`, vars) as string;
}

function baseSession(): FishingSessionEntry {
  return {
    id: 's1',
    session_id: 's1',
    mode: 'spot',
    started_at: '2026-01-01T10:00:10+08:00',
    updated_at: '2026-01-01T10:30:10+08:00',
    ended_at: '2026-01-01T10:30:10+08:00',
    duration_secs: 1200,
    status: 'completed',
    stop_reason: 'manual_stop',
    casts: 40,
    catches: 10,
    gold_catches: 1,
    purple_catches: 2,
    gold_rarity_catches: 3,
    new_catches: 1,
    unidentified_catches: 0,
    eats: 0,
    escaped: 1,
    timeouts: 0,
    record_harvest: true,
    fish: { 金鳞鱼: 3, 紫纹鱼: 2, 普通鱼: 5 },
    fish_rarity: { 金鳞鱼: 'gold', 紫纹鱼: 'purple' },
  };
}

/** 模拟字段缺失的旧账本：允许把必填字段显式覆盖为 undefined/非法值。 */
function rawSession(overrides: Record<string, unknown> = {}): FishingSessionEntry {
  return { ...baseSession(), ...overrides } as unknown as FishingSessionEntry;
}

function makeStats(
  sessions: FishingSessionEntry[],
  overrides: Partial<FishingStatsResponse> = {},
): FishingStatsResponse {
  return {
    selected_key: 'default',
    accounts: [
      {
        key: 'default',
        uid: '100',
        label: '默认账号',
        days_count: 1,
        updated_at: '2026-01-01T12:00:00+08:00',
      },
    ],
    stats: {
      schema_version: 1,
      scope: 'account',
      account_key: 'default',
      updated_at: '2026-01-01T12:00:00+08:00',
      days: { '2026-01-01': { sessions } },
    },
    ...overrides,
  };
}

beforeEach(() => {
  mockGet.mockReset();
  mockGetState.mockReset();
  mockGetState.mockReturnValue({ data: { account_key: 'default' } } as never);
  mockWarn.mockClear();
});

describe('collectFishingSessions', () => {
  it('账号未知时不自动选择其他账号的巡逻记录', async () => {
    mockGetState.mockReturnValue({ data: null } as never);
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress')).toBeNull();
    expect(mockGet).not.toHaveBeenCalled();
  });

  const intervalModes = fishing.task
    .filter((task) => task.option?.some((key) => key.endsWith('_IntervalNotify')))
    .map((task) => task.name.replace(/^fishing_/, ''));

  it.each(intervalModes)('%s 账号缓存为空时按模式和本轮任务编号匹配，保留零渔获', async (mode) => {
    mockGetState.mockReturnValue({ data: null } as never);
    const live = {
      mode, status: 'running', ended_at: null, meta: { obsyc_task_id: 101 },
      casts: 2, catches: 0, fish: {}, escaped: 1, timeouts: 1,
    };
    const first = makeStats([rawSession({ ...live, meta: { obsyc_task_id: 102 } })]);
    first.accounts.push({ ...first.accounts[0], key: 'other' });
    mockGet.mockResolvedValueOnce(first).mockResolvedValueOnce(makeStats([
      rawSession(live),
      rawSession({ ...live, mode: mode === 'coastal' ? 'inland_lake' : 'coastal' }),
      rawSession({ ...live, started_at: '2025-12-31T09:00:00+08:00' }),
      rawSession({ ...live, meta: undefined }),
    ], { selected_key: 'other' }));
    const result = await loadFishingAggregate(RUN_START, RUN_END, `${mode}_progress` as FishingProgressScope, { taskId: 101, runStartedAt: RUN_START });
    expect(result).toMatchObject({
      sessions: 1, casts: { total: 2 }, catches: { total: 0 },
      escaped: { total: 1 }, timeouts: { total: 1 },
    });
  });

  it('任务编号不符、归属不唯一或读取时切换账号均不外发统计', async () => {
    const live = rawSession({ mode: 'coastal', status: 'running', ended_at: null, meta: { obsyc_task_id: 101 } });
    mockGet.mockResolvedValueOnce(makeStats([live]));
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress', { taskId: 102, runStartedAt: RUN_START })).toBeNull();
    mockGet.mockResolvedValueOnce(makeStats([live, live]));
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress', { taskId: 101, runStartedAt: RUN_START })).toBeNull();
    mockGet.mockResolvedValueOnce(makeStats([live]));
    mockGetState.mockReturnValueOnce({ data: { account_key: 'default' } } as never)
      .mockReturnValueOnce({ data: { account_key: 'other' } } as never);
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress', { taskId: 101, runStartedAt: RUN_START })).toBeNull();
  });

  it.each(intervalModes)('%s 旧账本只接受本任务内唯一且无编号的场次', async (mode) => {
    const scope = `${mode}_progress` as FishingProgressScope;
    const start = RUN_START + 20 * 60_000;
    const task = { taskId: 101, runStartedAt: RUN_START };
    const live = { mode, status: 'running', ended_at: null };
    const legacy = rawSession({ ...live, started_at: '2026-01-01T10:21:00+08:00' });
    const other = { ...legacy, meta: { obsyc_task_id: 102 } };
    for (const sessions of [[rawSession(live)], [legacy, legacy], [other, legacy], [other]]) {
      mockGet.mockResolvedValue(makeStats(sessions));
      expect(await loadFishingAggregate(start, RUN_END, scope, task)).toBeNull();
      expect(await loadFishingAggregate(start, RUN_END, scope)).toBeNull();
    }
    mockGet.mockResolvedValue(makeStats([legacy]));
    expect(await loadFishingAggregate(start, RUN_END, scope, task)).toMatchObject({ sessions: 1 });
  });

  it.each(intervalModes)('%s 刷新前开始的同编号场次需要刷新后有新写入', async (mode) => {
    const scope = `${mode}_progress` as FishingProgressScope;
    const restored = RUN_START + 10 * 60_000;
    const task = { taskId: 101, runStartedAt: restored, restored: true };
    const live = rawSession({ mode, status: 'running', ended_at: null, meta: { obsyc_task_id: 101 } });
    for (const updated_at of ['2026-01-01T10:10:00+08:00', '2026-01-01T11:01:00+08:00']) {
      mockGet.mockResolvedValueOnce(makeStats([{ ...live, updated_at }]));
      expect(await loadFishingAggregate(restored, RUN_END, scope, task)).toBeNull();
    }
    mockGet.mockResolvedValueOnce(makeStats([live]));
    expect(await loadFishingAggregate(restored, RUN_END, scope, task)).toMatchObject({ catches: { total: 10 } });
  });

  it('巡逻进度只汇总当前账号运行中的海岸场次，不回查其他账号', async () => {
    const live = rawSession({ mode: 'coastal', status: 'running', ended_at: null, catches: 7 });
    const stats = makeStats([
      live,
      rawSession({ mode: 'coastal', status: 'completed' }),
      rawSession({ mode: 'spot', status: 'running' }),
      rawSession({ ...live, started_at: '2025-12-31T10:00:00+08:00', updated_at: '2025-12-31T11:00:00+08:00' }),
    ]);
    mockGet.mockResolvedValueOnce(stats);
    const result = await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress');
    expect(result?.catches.total).toBe(7);
    mockGet.mockResolvedValueOnce(makeStats([], {
      accounts: [...stats.accounts, { ...stats.accounts[0], key: 'other' }],
    }));
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'coastal_progress')).toBeNull();
    expect(mockGet).toHaveBeenCalledTimes(2);
  });

  it('鱼塘进度只汇总当前账号运行中的鱼塘场次，不混入海岸场次且不回查其他账号', async () => {
    mockGetState.mockReturnValue({ data: null } as never);
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'inland_lake_progress')).toBeNull();
    expect(mockGet).not.toHaveBeenCalled();

    mockGetState.mockReturnValue({ data: { account_key: 'default' } } as never);
    const livePond = rawSession({ mode: 'inland_lake', status: 'running', ended_at: null, catches: 9, casts: 12 });
    const stats = makeStats([
      livePond,
      rawSession({ mode: 'inland_lake', status: 'completed', catches: 50 }),
      rawSession({ mode: 'coastal', status: 'running', ended_at: null, catches: 20 }),
      rawSession({ ...livePond, started_at: '2025-12-31T10:00:00+08:00', updated_at: '2025-12-31T11:00:00+08:00' }),
    ]);
    mockGet.mockResolvedValueOnce(stats);
    const result = await loadFishingAggregate(RUN_START, RUN_END, 'inland_lake_progress');
    expect(result?.catches.total).toBe(9);
    expect(result?.casts.total).toBe(12);
    mockGet.mockResolvedValueOnce(makeStats([], {
      accounts: [...stats.accounts, { ...stats.accounts[0], key: 'other' }],
    }));
    expect(await loadFishingAggregate(RUN_START, RUN_END, 'inland_lake_progress')).toBeNull();
    expect(mockGet).toHaveBeenCalledTimes(2);
  });

  it('挑出与运行窗口重叠的已结束场次，忽略运行中与窗口外的场次', () => {
    const before = rawSession({
      id: 'before',
      session_id: 'before',
      started_at: '2026-01-01T09:50:00+08:00',
      ended_at: '2026-01-01T10:10:00+08:00',
    });
    const running = rawSession({
      id: 'running',
      session_id: 'running',
      status: 'running',
      started_at: '2026-01-01T10:20:00+08:00',
      ended_at: '2026-01-01T11:30:00+08:00',
    });
    const endedBefore = rawSession({
      id: 'ended-before',
      session_id: 'ended-before',
      started_at: '2026-01-01T09:00:00+08:00',
      ended_at: '2026-01-01T09:40:00+08:00',
    });
    const after = rawSession({
      id: 'after',
      session_id: 'after',
      started_at: '2026-01-01T11:10:00+08:00',
      ended_at: '2026-01-01T11:20:00+08:00',
    });

    const stats = makeStats([after, before, running, endedBefore]);
    const collected = collectFishingSessions(stats, RUN_START, RUN_END);

    expect(collected.map((session) => session.id)).toEqual(['before']);
  });

  it('支持跨日期按天存放的场次，并按开始时间排序', () => {
    const first = rawSession({
      id: 'first',
      session_id: 'first',
      started_at: '2026-01-01T23:55:00+08:00',
      ended_at: '2026-01-02T00:05:00+08:00',
      casts: 40,
      duration_secs: 1200,
    });
    const second = rawSession({
      id: 'second',
      session_id: 'second',
      started_at: '2026-01-02T00:10:00+08:00',
      ended_at: '2026-01-02T00:25:00+08:00',
      casts: 20,
      duration_secs: 600,
    });
    const before = rawSession({
      id: 'before',
      session_id: 'before',
      started_at: '2026-01-01T23:40:00+08:00',
      ended_at: '2026-01-01T23:45:00+08:00',
    });
    const stats = makeStats([], {
      stats: {
        schema_version: 1,
        scope: 'account',
        account_key: 'default',
        days: {
          '2026-01-01': { sessions: [first, before] },
          '2026-01-02': { sessions: [second] },
        },
      },
    });
    const runStart = Date.parse('2026-01-01T23:50:00+08:00');
    const runEnd = Date.parse('2026-01-02T00:30:00+08:00');

    const collected = collectFishingSessions(stats, runStart, runEnd);
    expect(collected.map((session) => session.id)).toEqual(['first', 'second']);

    const aggregate = aggregateFishingSessions(collected);
    expect(aggregate.casts.total).toBe(60);
    expect(aggregate.durationSecs.total).toBe(1800);
  });

  it('把运行开始前同一秒结束的场次计入本轮', () => {
    const sameSecond = rawSession({
      id: 'same-second',
      session_id: 'same-second',
      started_at: '2026-01-01T09:59:30.000+08:00',
      ended_at: '2026-01-01T10:00:00.000+08:00',
    });
    const stats = makeStats([sameSecond]);
    const collected = collectFishingSessions(
      stats,
      Date.parse('2026-01-01T10:00:00.500+08:00'),
      RUN_END,
    );
    expect(collected.map((session) => session.id)).toEqual(['same-second']);
  });
});

describe('aggregateFishingSessions 可用性', () => {
  it('完整场次保留全部合计与稀有鱼列表', () => {
    const aggregate = aggregateFishingSessions([baseSession()]);

    expect(aggregate.sessions).toBe(1);
    expect(aggregate.casts).toMatchObject({ status: 'complete', total: 40, recordedSessions: 1 });
    expect(aggregate.catches).toMatchObject({ status: 'complete', total: 10 });
    expect(aggregate.durationSecs).toMatchObject({ status: 'complete', total: 1200 });
    expect(aggregate.goldRarity).toMatchObject({ status: 'complete', total: 3 });
    expect(aggregate.purple).toMatchObject({ status: 'complete', total: 2 });
    expect(aggregate.goldEdge).toMatchObject({ status: 'complete', total: 1 });
    expect(aggregate.qualityStatus).toBe('complete');
    expect(aggregate.fishNames.status).toBe('complete');
    expect(aggregate.rareFish).toEqual([
      { name: '金鳞鱼', rarity: 'gold', count: 3 },
      { name: '紫纹鱼', rarity: 'purple', count: 2 },
    ]);
  });

  it('字段缺失时为 missing 且总数为 null，不把缺失当 0', () => {
    const session = rawSession({
      casts: undefined,
      catches: undefined,
      duration_secs: undefined,
      gold_catches: undefined,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      new_catches: undefined,
      escaped: undefined,
      timeouts: undefined,
      unidentified_catches: undefined,
      fish: undefined,
      fish_rarity: undefined,
      record_harvest: undefined,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.casts).toMatchObject({ status: 'missing', total: null, recordedSessions: 0 });
    expect(aggregate.catches).toMatchObject({ status: 'missing', total: null });
    expect(aggregate.durationSecs).toMatchObject({ status: 'missing', total: null });
    expect(aggregate.goldRarity.status).toBe('missing');
    expect(aggregate.purple.status).toBe('missing');
    expect(aggregate.qualityStatus).toBe('missing');
    expect(aggregate.fishNames.status).toBe('unknown');
    expect(aggregate.rareFish).toEqual([]);
  });

  it('合法 0 是完整数据，不属于缺失', () => {
    const zero = rawSession({
      casts: 0,
      catches: 0,
      gold_catches: 0,
      gold_rarity_catches: 0,
      purple_catches: 0,
      new_catches: 0,
      unidentified_catches: 0,
      escaped: 0,
      timeouts: 0,
      duration_secs: 0,
      fish: {},
      fish_rarity: {},
      record_harvest: true,
      stop_reason: undefined,
    });
    const aggregate = aggregateFishingSessions([zero]);

    expect(aggregate.casts).toMatchObject({ status: 'complete', total: 0 });
    expect(aggregate.catches).toMatchObject({ status: 'complete', total: 0 });
    expect(aggregate.durationSecs).toMatchObject({ status: 'complete', total: 0 });
    expect(aggregate.qualityStatus).toBe('complete');
    expect(aggregate.fishNames.status).toBe('complete');
    expect(aggregate.rareFish).toEqual([]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(
      tr('notifyFishingStats', {
        sessions: 1,
        casts: 0,
        catches: 0,
        duration: tr('notifyDurationUnderMinute'),
      }),
    );
    expect(text).toContain(tr('notifyFishingRareNone'));
  });

  it('非法值（NaN/负数/Infinity/字符串）按缺失处理', () => {
    const session = rawSession({
      casts: Number.NaN,
      catches: -1,
      duration_secs: Number.POSITIVE_INFINITY,
      gold_catches: '3',
      gold_rarity_catches: null,
      purple_catches: undefined,
      new_catches: undefined,
      escaped: Number.NaN,
      timeouts: -2,
      unidentified_catches: undefined,
      fish: undefined,
      fish_rarity: undefined,
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([session]);
    for (const metric of [
      aggregate.casts,
      aggregate.catches,
      aggregate.durationSecs,
      aggregate.goldEdge,
      aggregate.newFish,
      aggregate.escaped,
      aggregate.timeouts,
    ]) {
      expect(metric.status).toBe('missing');
      expect(metric.total).toBeNull();
    }
  });

  it('多场部分缺失时给出已知合计与已记录场次数', () => {
    const second = rawSession({
      id: 's2',
      session_id: 's2',
      casts: undefined,
      catches: undefined,
      duration_secs: undefined,
      fish: undefined,
      fish_rarity: undefined,
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([baseSession(), second]);

    expect(aggregate.casts).toMatchObject({
      status: 'partial',
      total: 40,
      recordedSessions: 1,
      totalSessions: 2,
    });
    expect(aggregate.catches.status).toBe('partial');
    expect(aggregate.durationSecs).toMatchObject({ status: 'partial', total: 1200 });

    const text = formatFishingSummary(aggregate);
    expect(text).toContain('所选重叠场次已记录合计');
    expect(text).toContain('40（1/2 场有记录）');
    expect(text).toContain('20 分钟（1/2 场有记录）');
    expect(text).toContain('部分场次未记录，这不是本轮实际渔获的下限');
  });

  it('鱼名识别关闭时状态为 disabled，不生成稀有鱼列表', () => {
    const session = rawSession({
      record_harvest: false,
      fish: undefined,
      fish_rarity: undefined,
      unidentified_catches: undefined,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('disabled');
    expect(aggregate.rareFish).toEqual([]);
    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesDisabled'));
    expect(text).not.toContain(tr('notifyFishingRareList', { fish: '' }));
  });

  it('存在未识别渔获时鱼名为 partial，并列出已识别稀有鱼', () => {
    const session = rawSession({
      catches: 10,
      unidentified_catches: 3,
      fish: { 金鳞鱼: 2, 紫纹鱼: 2, 普通鱼: 3 },
      fish_rarity: { 金鳞鱼: 'gold', 紫纹鱼: 'purple' },
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.identified.total).toBe(7);
    expect(aggregate.fishNames.unidentified).toMatchObject({ status: 'complete', total: 3 });
    expect(aggregate.rareFish.map((fish) => fish.name)).toEqual(['金鳞鱼', '紫纹鱼']);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesPartial', { unidentified: 3 }));
    expect(text).toContain(tr('notifyFishingRareListPartial').split('{{')[0]);
  });

  it('存在未识别渔获但鱼名映射缺失时，仍报告未识别数量', () => {
    const session = rawSession({
      catches: 10,
      unidentified_catches: 2,
      fish: undefined,
      fish_rarity: undefined,
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.identified).toMatchObject({ status: 'missing', total: null });
    expect(aggregate.fishNames.unidentified).toMatchObject({ status: 'complete', total: 2 });
    expect(aggregate.rareFish).toEqual([]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesPartial', { unidentified: 2 }));
    expect(text).not.toContain(tr('notifyFishingNamesUnknown'));
  });

  it('缺少渔获总数时保留已记录鱼名，并将列表标为部分记录', () => {
    const session = rawSession({
      casts: 4,
      catches: undefined,
      unidentified_catches: undefined,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      fish: { 金鳞鱼: 1 },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: undefined,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.coverageUnknown).toBe(true);
    expect(aggregate.fishNames.identified).toMatchObject({
      total: 1,
      recordedSessions: 1,
    });
    expect(aggregate.rareFish).toEqual([{ name: '金鳞鱼', rarity: 'gold', count: 1 }]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).toContain(
      tr('notifyFishingRareListRecorded', {
        fish: tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }),
      }),
    );
    expect(text).not.toContain(tr('notifyFishingNamesUnknown'));
  });

  it('混合有效与无效鱼种计数时保留有效条目并标为部分', () => {
    const session = rawSession({
      casts: 4,
      catches: 1,
      unidentified_catches: 0,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      fish: { 金鳞鱼: 1, 草鱼: null },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.coverageUnknown).toBe(true);
    expect(aggregate.fishNames.identified).toMatchObject({
      total: 1,
      recordedSessions: 1,
    });
    expect(aggregate.rareFish).toEqual([{ name: '金鳞鱼', rarity: 'gold', count: 1 }]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).toContain(
      tr('notifyFishingRareListRecorded', {
        fish: tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }),
      }),
    );
    expect(text).not.toContain(tr('notifyFishingNamesUnknown'));
  });

  it('渔获总数缺失且未识别为 0 时只提示完整性无法确认', () => {
    const session = rawSession({
      casts: 4,
      catches: undefined,
      unidentified_catches: 0,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      fish: { 金鳞鱼: 1 },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.coverageUnknown).toBe(true);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).not.toContain(tr('notifyFishingNamesPartialUnknown'));
    expect(text).not.toContain(tr('notifyFishingNamesPartial', { unidentified: 0 }));
  });

  it('无效鱼种计数覆盖差额时只提示完整性无法确认', () => {
    const session = rawSession({
      casts: 4,
      catches: 2,
      unidentified_catches: 0,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      fish: { 金鳞鱼: 1, 草鱼: null },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.coverageUnknown).toBe(true);
    expect(aggregate.rareFish).toEqual([{ name: '金鳞鱼', rarity: 'gold', count: 1 }]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).toContain(
      tr('notifyFishingRareListRecorded', {
        fish: tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }),
      }),
    );
    expect(text).not.toContain(tr('notifyFishingNamesPartialUnknown'));
    expect(text).not.toContain(
      tr('notifyFishingRareListPartial', {
        fish: tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }),
      }),
    );
  });

  it('存在已知缺名证据时优先使用确定性文案', () => {
    const knownGap = rawSession({
      id: 'known-gap',
      session_id: 'known-gap',
      casts: 4,
      catches: 2,
      unidentified_catches: 0,
      fish: { 金鳞鱼: 1 },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: true,
    });
    const coverageUnknown = rawSession({
      id: 'coverage-unknown',
      session_id: 'coverage-unknown',
      casts: 4,
      catches: undefined,
      unidentified_catches: 0,
      fish: { 草鱼: 1 },
      fish_rarity: undefined,
      record_harvest: true,
    });
    const aggregate = aggregateFishingSessions([knownGap, coverageUnknown]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.coverageUnknown).toBe(false);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesPartialUnknown'));
    expect(text).not.toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).toContain(
      tr('notifyFishingRareListPartial', {
        fish: tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }),
      }),
    );
  });

  it('识别关闭但确认零渔获的场次不计入鱼名覆盖率', () => {
    const named = baseSession();
    const disabledZero = rawSession({
      id: 'zero',
      session_id: 'zero',
      casts: 2,
      catches: 0,
      gold_catches: 0,
      gold_rarity_catches: 0,
      purple_catches: 0,
      new_catches: 0,
      escaped: 0,
      timeouts: 0,
      duration_secs: 60,
      unidentified_catches: 0,
      record_harvest: false,
      fish: undefined,
      fish_rarity: undefined,
    });
    const aggregate = aggregateFishingSessions([named, disabledZero]);

    expect(aggregate.fishNames.status).toBe('complete');
    expect(aggregate.fishNames.disabledSessions).toBe(1);
    expect(aggregate.fishNames.zeroCatchDisabledSessions).toBe(1);
    expect(aggregate.fishNames.identified).toMatchObject({
      status: 'complete',
      total: 10,
      recordedSessions: 1,
      totalSessions: 1,
    });

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 3 }));
    expect(text).not.toContain(tr('notifyFishingNamesPartialUnknown'));
    expect(text).not.toContain(tr('notifyFishingNamesCoverageUnknown'));
  });

  it('识别关闭且渔获数缺失时仍保留不确定状态', () => {
    const named = baseSession();
    const disabledUnknown = rawSession({
      id: 'unknown',
      session_id: 'unknown',
      catches: undefined,
      unidentified_catches: undefined,
      record_harvest: false,
      fish: undefined,
      fish_rarity: undefined,
    });
    const aggregate = aggregateFishingSessions([named, disabledUnknown]);

    expect(aggregate.fishNames.status).toBe('partial');
    expect(aggregate.fishNames.disabledSessions).toBe(1);
    expect(aggregate.fishNames.zeroCatchDisabledSessions).toBe(0);
    expect(aggregate.fishNames.identified.totalSessions).toBe(2);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingNamesCoverageUnknown'));
    expect(text).not.toContain(tr('notifyFishingNamesUnknown'));
  });

  it('品质计数缺失时只标记品质为 partial，不影响已识别的鱼名', () => {
    const session = rawSession({ purple_catches: undefined, gold_rarity_catches: 3 });
    const aggregate = aggregateFishingSessions([session]);

    expect(aggregate.purple).toMatchObject({ status: 'missing', total: null });
    expect(aggregate.goldRarity).toMatchObject({ status: 'complete', total: 3 });
    expect(aggregate.qualityStatus).toBe('partial');
    expect(aggregate.fishNames.status).toBe('complete');

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(
      tr('notifyFishingRare', {
        gold: 3,
        purple: tr('notifyFishingUnrecorded'),
        goldEdge: 1,
        newFish: 1,
        escaped: 1,
        timeouts: 0,
      }),
    );
  });

  it('完整但稀有鱼为空时显示“无（已记录）”，不显示 0', () => {
    const session = rawSession({
      catches: 10,
      gold_rarity_catches: 0,
      purple_catches: 0,
      unidentified_catches: 0,
      fish: { 普通鱼: 10 },
      fish_rarity: {},
    });
    const aggregate = aggregateFishingSessions([session]);
    expect(aggregate.rareFish).toEqual([]);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingRareNone'));
    expect(text).not.toContain('稀有渔获：0');
  });

  it('金边与金品质不相加', () => {
    const text = formatFishingSummary(aggregateFishingSessions([baseSession()]));
    expect(text).toContain('金品质 3');
    expect(text).toContain('金边 1');
    expect(text).not.toContain('金品质 4');
  });

  it('稀有鱼列表按金/紫排序，最多展示 10 条', () => {
    const fish: Record<string, number> = {};
    const fishRarity: Record<string, string> = {};
    let total = 0;
    for (let index = 1; index <= 12; index += 1) {
      fish[`稀有${index}`] = index;
      fishRarity[`稀有${index}`] = 'gold';
      total += index;
    }
    const session = rawSession({
      catches: total,
      gold_rarity_catches: total,
      purple_catches: 0,
      unidentified_catches: 0,
      fish,
      fish_rarity: fishRarity,
    });
    const aggregate = aggregateFishingSessions([session]);
    expect(aggregate.rareFish).toHaveLength(12);

    const text = formatFishingSummary(aggregate);
    expect(text).toContain(tr('notifyFishingGoldFish', { name: '稀有12', count: 12 }));
    expect(text).toContain(tr('notifyFishingGoldFish', { name: '稀有3', count: 3 }));
    expect(text).not.toContain(tr('notifyFishingGoldFish', { name: '稀有2', count: 2 }));
    expect((text.match(/金·/g) ?? []).length).toBe(10);
  });
});

describe('formatFishingSummary', () => {
  it('完整场次输出统计、稀有鱼、停止原因与重叠说明', () => {
    const text = formatFishingSummary(aggregateFishingSessions([baseSession()]));

    expect(text).toContain(tr('notifyFishingHeader'));
    expect(text).toContain(
      tr('notifyFishingStats', {
        sessions: 1,
        casts: 40,
        catches: 10,
        duration: tr('notifyDurationMinutes', { minutes: 20 }),
      }),
    );
    expect(text).toContain(
      tr('notifyFishingRare', {
        gold: 3,
        purple: 2,
        goldEdge: 1,
        newFish: 1,
        escaped: 1,
        timeouts: 0,
      }),
    );
    expect(text).toContain(tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 3 }));
    expect(text).toContain(tr('notifyFishingPurpleFish', { name: '紫纹鱼', count: 2 }));
    expect(text.indexOf('金·金鳞鱼')).toBeLessThan(text.indexOf('紫·紫纹鱼'));
    expect(text).toContain(tr('notifyFishingStopReason', { reason: 'manual_stop' }));
    expect(text).toContain(tr('notifyFishingOverlapNote'));
  });

  it('核心字段全部缺失时明确说未记录，而不是 0', () => {
    const session = rawSession({
      casts: undefined,
      catches: undefined,
      duration_secs: undefined,
      fish: undefined,
      fish_rarity: undefined,
      unidentified_catches: undefined,
      record_harvest: undefined,
      gold_catches: 2,
    });
    const text = formatFishingSummary(aggregateFishingSessions([session]));

    expect(text).toContain(tr('notifyFishingStatsMissing'));
    expect(text).toContain(`${tr('notifyFishingUnrecorded')}`);
    expect(text).not.toContain('抛竿 0 次');
    expect(text).toContain(tr('notifyFishingNamesUnknown'));
  });
});

describe('buildFishingSummary', () => {
  it('有完整证据且确实没有钓鱼活动时返回 null', async () => {
    const zero = rawSession({
      casts: 0,
      catches: 0,
      gold_catches: 0,
      gold_rarity_catches: 0,
      purple_catches: 0,
      new_catches: 0,
      unidentified_catches: 0,
      escaped: 0,
      timeouts: 0,
      duration_secs: 0,
      fish: {},
      fish_rarity: {},
      record_harvest: true,
    });
    mockGet.mockResolvedValue(makeStats([zero]));

    await expect(buildFishingSummary(RUN_START, RUN_END)).resolves.toBeNull();
  });

  it('只有部分数据时仍生成小结，不因缺失而触发零值判断', async () => {
    const partial = rawSession({
      casts: undefined,
      catches: undefined,
      duration_secs: undefined,
      fish: undefined,
      fish_rarity: undefined,
      unidentified_catches: undefined,
      record_harvest: undefined,
      gold_catches: 2,
    });
    mockGet.mockResolvedValue(makeStats([partial]));

    const summary = await buildFishingSummary(RUN_START, RUN_END);
    expect(summary).toContain(tr('notifyFishingStatsMissing'));
    expect(summary).toContain(`${tr('notifyFishingUnrecorded')}`);
  });

  it('鱼名是唯一有效记录时仍生成小结', async () => {
    const onlyNames = rawSession({
      casts: undefined,
      catches: undefined,
      duration_secs: undefined,
      gold_catches: undefined,
      gold_rarity_catches: undefined,
      purple_catches: undefined,
      new_catches: undefined,
      escaped: undefined,
      timeouts: undefined,
      unidentified_catches: undefined,
      fish: { 金鳞鱼: 1, 草鱼: null },
      fish_rarity: { 金鳞鱼: 'gold' },
      record_harvest: true,
    });
    mockGet.mockResolvedValue(makeStats([onlyNames]));

    const summary = await buildFishingSummary(RUN_START, RUN_END);
    expect(summary).not.toBeNull();
    expect(summary).toContain(tr('notifyFishingGoldFish', { name: '金鳞鱼', count: 1 }));
    expect(summary).toContain(tr('notifyFishingNamesCoverageUnknown'));
  });

  it('读取统计失败时返回 null 且只记录警告', async () => {
    mockGet.mockRejectedValueOnce(new Error('ledger unavailable'));

    await expect(buildFishingSummary(RUN_START, RUN_END)).resolves.toBeNull();
    expect(mockWarn).toHaveBeenCalledWith('读取渔获统计生成通知小结失败');
    expect(JSON.stringify(mockWarn.mock.calls)).not.toContain('ledger unavailable');
  });

  it('没有重叠场次时返回 null', async () => {
    mockGet.mockResolvedValue(makeStats([]));
    await expect(buildFishingSummary(RUN_START, RUN_END)).resolves.toBeNull();
  });

  it('当前账号没有场次时按更新时间从新到旧回退其他账号', async () => {
    const matching = rawSession({ id: 'b', session_id: 'b' });
    const current = makeStats([]);
    const accountC = makeStats([], {
      selected_key: 'c',
      stats: { ...makeStats([]).stats, account_key: 'c' },
    });
    const accountB = makeStats([matching], {
      selected_key: 'b',
      stats: { ...makeStats([matching]).stats, account_key: 'b' },
    });
    const accountD = makeStats([]);
    current.accounts = [
      { key: 'default', label: '默认', days_count: 0, updated_at: '2026-01-01T10:00:00+08:00' },
      { key: 'c', label: 'C', days_count: 1, updated_at: '2026-01-04T10:00:00+08:00' },
      { key: 'b', label: 'B', days_count: 1, updated_at: '2026-01-03T10:00:00+08:00' },
      { key: 'd', label: 'D', days_count: 1, updated_at: null },
    ];
    mockGet.mockImplementation(async (path) => {
      const accountKey = accountOf(path);
      if (accountKey === 'c') return accountC;
      if (accountKey === 'b') return accountB;
      if (accountKey === 'd') return accountD;
      return current;
    });

    const summary = await buildFishingSummary(RUN_START, RUN_END);
    expect(summary).toContain(tr('notifyFishingHeader'));
    expect(mockGet.mock.calls.map(([path]) => accountOf(path))).toEqual(['default', 'c', 'b']);
  });

  it('没有结束时间的旧场次用 updated_at 判断，无更新时间账号排最后', async () => {
    const matching = rawSession({
      id: 'd',
      session_id: 'd',
      ended_at: undefined,
      updated_at: '2026-01-01T10:20:00+08:00',
    });
    const current = makeStats([]);
    const accountC = makeStats([]);
    const accountB = makeStats([]);
    const accountD = makeStats([matching], {
      selected_key: 'd',
      stats: { ...makeStats([matching]).stats, account_key: 'd' },
    });
    current.accounts = [
      { key: 'default', label: '默认', days_count: 0 },
      { key: 'c', label: 'C', days_count: 0, updated_at: '2026-01-05T10:00:00+08:00' },
      { key: 'b', label: 'B', days_count: 0, updated_at: '2026-01-04T10:00:00+08:00' },
      { key: 'd', label: 'D', days_count: 1, updated_at: null },
    ];
    mockGet.mockImplementation(async (path) => {
      const accountKey = accountOf(path);
      if (accountKey === 'c') return accountC;
      if (accountKey === 'b') return accountB;
      if (accountKey === 'd') return accountD;
      return current;
    });

    const summary = await buildFishingSummary(RUN_START, RUN_END);
    expect(summary).toContain(tr('notifyFishingHeader'));
    expect(mockGet.mock.calls.map(([path]) => accountOf(path))).toEqual(['default', 'c', 'b', 'd']);
  });

  it('当前账号有重叠场次时不再查询其他账号', async () => {
    mockGet.mockResolvedValue(makeStats([baseSession()]));

    const summary = await buildFishingSummary(RUN_START, RUN_END);
    expect(summary).toContain(tr('notifyFishingHeader'));
    expect(mockGet).toHaveBeenCalledTimes(1);
    expect(mockGet).toHaveBeenCalledWith('/fishing-stats?accountKey=default');
  });
});
