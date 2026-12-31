import i18n from '@/i18n';
import { sanitizeNotificationText } from '@/utils/notificationText';
import type { FishingSessionEntry, FishingStatsResponse } from '@/components/FishingReportPanel';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { getFishRarity } from '@/utils/fishRarity';
import { buildFishingStatsApiPath } from '@/utils/fishingAccounts';
import { apiGet } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';

const log = loggers.app;

const readStats = (accountKey: string | null) => apiGet<FishingStatsResponse>(buildFishingStatsApiPath('/fishing-stats', accountKey));

/**
 * 挂机钓鱼场景：运行结束通知附带本轮钓鱼小结。
 *
 * 数据来自渔获统计（`/fishing-stats`，与统计页同一数据源）：按时间窗挑出与本轮运行
 * 重叠的钓鱼场次并聚合。统计是账号级全局数据而非按实例隔离，多实例同时钓鱼时
 * 小结可能混入其他实例的场次——当前产品形态以单实例挂机为主，接受这一近似。
 * 统计读取失败或本轮没有钓鱼场次时返回 null，通知正文不附小结，不影响主通知。
 *
 * 可用性口径：聚合前逐字段校验原始场次，只有“存在且为有限非负数”才算有记录，
 * 合法 0 与缺失严格区分。任何字段都不先用 `?? 0` 补齐，避免把缺失展示成零。
 *
 * 历史数据限制：新账本（agent/fishing_stats.py 的 upsert_fishing_session）写入时
 * 已把缺失/非法计数强制记为 0，因此新账本无法区分“未记录”和“记录为 0”。本模块
 * 只能识别字段缺失或非法的旧账本；不得把历史 0 反推成缺失，也不得为旧数据补造状态。
 */

export type DataAvailability = 'complete' | 'partial' | 'missing';
export type FishNameStatus = 'complete' | 'partial' | 'disabled' | 'unknown';

export interface NumericAggregate {
  status: DataAvailability;
  /** 有记录场次的合计；没有任何记录时为 null，而不是 0。 */
  total: number | null;
  recordedSessions: number;
  totalSessions: number;
}

export interface FishNameAggregate {
  status: FishNameStatus;
  /** 已识别鱼名的渔获合计（来自 fish 映射）。 */
  identified: NumericAggregate;
  /** 明确未识别的渔获合计（来自 unidentified_catches）。 */
  unidentified: NumericAggregate;
  disabledSessions: number;
  /** 识别关闭但已确认渔获为 0、未计入覆盖率分母的场次数。 */
  zeroCatchDisabledSessions: number;
  /** 覆盖率未知：只能确认列表可能不完整，不能断言有渔获缺名。 */
  coverageUnknown: boolean;
  unknownSessions: number;
}

export interface RareFishEntry {
  name: string;
  rarity: 'gold' | 'purple';
  count: number;
}

export interface FishingAggregate {
  sessions: number;
  casts: NumericAggregate;
  catches: NumericAggregate;
  goldEdge: NumericAggregate;
  goldRarity: NumericAggregate;
  purple: NumericAggregate;
  newFish: NumericAggregate;
  escaped: NumericAggregate;
  timeouts: NumericAggregate;
  /** 账本累计钓鱼用时，不是整轮墙钟时长。 */
  durationSecs: NumericAggregate;
  fishNames: FishNameAggregate;
  /** 金品质/紫品质计数是否完整；与鱼名完整度分开判断。 */
  qualityStatus: DataAvailability;
  rareFish: RareFishEntry[];
  stopReason?: string;
}

interface FishMapEvidence {
  recorded: boolean;
  total: number;
  entries: [string, number][];
  /** 名称或计数无效、无法计入合计的条目数；有效条目仍保留。 */
  invalidEntries: number;
}

type SessionNaming =
  | { status: 'disabled' }
  | { status: 'unknown' }
  | { status: 'complete'; identified: number }
  | {
      status: 'partial';
      identified: number | null;
      unidentified: number | null;
      coverageUnknown: boolean;
    };

function parseTime(value?: string | null): number | null {
  if (!value) return null;
  const ms = Date.parse(value);
  return Number.isNaN(ms) ? null : ms;
}

function isRecordedNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function readFishMap(session: FishingSessionEntry): FishMapEvidence {
  const fish = session.fish;
  if (!fish || typeof fish !== 'object' || Array.isArray(fish)) {
    return { recorded: false, total: 0, entries: [], invalidEntries: 0 };
  }
  const entries: [string, number][] = [];
  let total = 0;
  let invalidEntries = 0;
  for (const [name, count] of Object.entries(fish)) {
    if (!name.trim() || !isRecordedNumber(count)) {
      invalidEntries += 1;
      continue;
    }
    entries.push([name, count]);
    total += count;
  }
  return { recorded: true, total, entries, invalidEntries };
}

function aggregateNumbers(
  sessions: FishingSessionEntry[],
  read: (session: FishingSessionEntry) => unknown,
): NumericAggregate {
  let total = 0;
  let recordedSessions = 0;
  for (const session of sessions) {
    const value = read(session);
    if (isRecordedNumber(value)) {
      total += value;
      recordedSessions += 1;
    }
  }
  const status: DataAvailability =
    recordedSessions === 0
      ? 'missing'
      : recordedSessions === sessions.length
        ? 'complete'
        : 'partial';
  return {
    status,
    total: recordedSessions === 0 ? null : total,
    recordedSessions,
    totalSessions: sessions.length,
  };
}

/**
 * 判断单场鱼名证据。只有原始字段能证明“所有渔获都有名字”时才算 complete；
 * 空 fish 映射本身既可能是“确实没有渔获”，也可能是“鱼名识别未开启/未记录”，
 * 必须结合 record_harvest、catches 与 unidentified_catches 判断。
 */
function classifySessionNaming(session: FishingSessionEntry): SessionNaming {
  if (session.record_harvest === false) return { status: 'disabled' };

  const fish = readFishMap(session);
  const catches = isRecordedNumber(session.catches) ? session.catches : null;
  const unidentified = isRecordedNumber(session.unidentified_catches)
    ? session.unidentified_catches
    : null;
  const hasValidEntries = fish.entries.length > 0;
  const validMap = fish.recorded && fish.invalidEntries === 0;
  // 空但有效的 fish 映射可以证明“没有记录到鱼名”；含无效条目的映射不能。
  const fishHasEvidence = fish.recorded && (hasValidEntries || validMap);
  const identified = fishHasEvidence ? fish.total : null;
  const partial = (coverageUnknown: boolean): SessionNaming => ({
    status: 'partial',
    identified,
    unidentified,
    coverageUnknown,
  });

  // 明确存在未识别渔获时，即使 fish 映射缺失也能证明鱼名不完整。
  if (unidentified !== null && unidentified > 0) {
    return partial(false);
  }

  if (!fishHasEvidence) return { status: 'unknown' };
  if (catches === null) {
    // 渔获总数缺失时无法证明列表完整，但已记录的鱼名仍是有效证据，不能丢弃。
    return hasValidEntries ? partial(true) : { status: 'unknown' };
  }
  if (validMap && fish.total === catches) {
    return { status: 'complete', identified: fish.total };
  }
  if (fish.total === catches) {
    // 计数与渔获总数吻合，但存在无法校验的条目，仍不能声称完整。
    return partial(true);
  }
  if (fish.total < catches) {
    // 无效条目可能对应差额中的渔获；没有明确未识别记录时不能断言缺名。
    return partial(fish.invalidEntries > 0);
  }
  return { status: 'unknown' };
}

function aggregateFishNames(sessions: FishingSessionEntry[]): FishNameAggregate {
  let identifiedTotal = 0;
  let identifiedRecorded = 0;
  let unidentifiedTotal = 0;
  let unidentifiedRecorded = 0;
  let disabledSessions = 0;
  let zeroCatchDisabledSessions = 0;
  let unknownSessions = 0;
  let completeSessions = 0;
  let partialSessions = 0;
  let partialCoverageUnknown = false;
  let partialKnownGap = false;
  let coverageSessions = 0;

  for (const session of sessions) {
    const naming = classifySessionNaming(session);
    if (naming.status === 'disabled') {
      disabledSessions += 1;
      // 识别关闭但明确记录 0 条渔获的场次不需要鱼名，不应把列表误判为不完整。
      if (isRecordedNumber(session.catches) && session.catches === 0) {
        zeroCatchDisabledSessions += 1;
        continue;
      }
      coverageSessions += 1;
      continue;
    }
    coverageSessions += 1;
    if (naming.status === 'unknown') {
      unknownSessions += 1;
      continue;
    }
    if (naming.status === 'complete') {
      completeSessions += 1;
    } else {
      partialSessions += 1;
      if (naming.coverageUnknown) partialCoverageUnknown = true;
      else partialKnownGap = true;
    }

    if (naming.identified !== null) {
      identifiedTotal += naming.identified;
      identifiedRecorded += 1;
    }
    if (isRecordedNumber(session.unidentified_catches)) {
      unidentifiedTotal += session.unidentified_catches;
      unidentifiedRecorded += 1;
    }
  }

  const totalSessions = sessions.length;
  const disabledCoverageSessions = disabledSessions - zeroCatchDisabledSessions;
  const status: FishNameStatus =
    totalSessions === 0
      ? 'unknown'
      : coverageSessions === 0
        ? 'disabled'
        : completeSessions === coverageSessions
          ? 'complete'
          : completeSessions + partialSessions > 0
            ? 'partial'
            : disabledCoverageSessions === coverageSessions
              ? 'disabled'
              : 'unknown';

  const availability = (recorded: number): DataAvailability =>
    recorded === 0 ? 'missing' : recorded === coverageSessions ? 'complete' : 'partial';
  // 只要存在已知缺名证据，就优先使用确定性文案；只有全部缺失都是“可能不完整”时，才使用覆盖率未知文案。
  const coverageUnknown =
    status === 'partial' &&
    !partialKnownGap &&
    (partialCoverageUnknown || unknownSessions > 0 || disabledCoverageSessions > 0);

  return {
    status,
    identified: {
      status: availability(identifiedRecorded),
      total: identifiedRecorded === 0 ? null : identifiedTotal,
      recordedSessions: identifiedRecorded,
      totalSessions: coverageSessions,
    },
    unidentified: {
      status: availability(unidentifiedRecorded),
      total: unidentifiedRecorded === 0 ? null : unidentifiedTotal,
      recordedSessions: unidentifiedRecorded,
      totalSessions: coverageSessions,
    },
    disabledSessions,
    zeroCatchDisabledSessions,
    coverageUnknown,
    unknownSessions,
  };
}

function combineAvailability(a: NumericAggregate, b: NumericAggregate): DataAvailability {
  if (a.status === 'complete' && b.status === 'complete') return 'complete';
  if (a.status === 'missing' && b.status === 'missing') return 'missing';
  return 'partial';
}

export type FishingScope = 'completed' | 'coastal_progress' | 'inland_lake_progress' | 'bazaar_bridge_progress';

const PROGRESS_SCOPE_MODE: Readonly<Record<Exclude<FishingScope, 'completed'>, string>> = {
  coastal_progress: 'coastal',
  inland_lake_progress: 'inland_lake',
  bazaar_bridge_progress: 'bazaar_bridge',
};

/** 结束报告只取已结束场次。巡逻进度只取本次运行中的对应模式钓鱼记录。 */
export function collectFishingSessions(
  stats: FishingStatsResponse,
  runStartMs: number,
  runEndMs: number,
  scope: FishingScope = 'completed',
): FishingSessionEntry[] {
  const sessions: FishingSessionEntry[] = [];
  // 账本只记录到秒，同秒结束的场次也可能属于本轮。
  const runStartSecMs = Math.floor(runStartMs / 1000) * 1000;
  for (const day of Object.values(stats.stats.days ?? {})) {
    for (const session of day.sessions ?? []) {
      if (scope !== 'completed') {
        if (session.mode !== PROGRESS_SCOPE_MODE[scope] || session.status !== 'running') continue;
      } else if (session.status === 'running') continue;
      const started = parseTime(session.started_at);
      if (started === null) continue;
      const ended =
        parseTime(session.ended_at) ?? parseTime(session.updated_at) ?? started;
      if (started <= runEndMs && ended >= runStartSecMs) {
        sessions.push(session);
      }
    }
  }
  sessions.sort((a, b) => (parseTime(a.started_at) ?? 0) - (parseTime(b.started_at) ?? 0));
  return sessions;
}

export function aggregateFishingSessions(sessions: FishingSessionEntry[]): FishingAggregate {
  const goldRarity = aggregateNumbers(sessions, (session) => session.gold_rarity_catches);
  const purple = aggregateNumbers(sessions, (session) => session.purple_catches);
  const rare = new Map<string, RareFishEntry>();
  for (const session of sessions) {
    // 鱼名识别关闭的场次不提供可信的鱼名证据，也不进入稀有鱼列表。
    if (session.record_harvest === false) continue;
    const fish = readFishMap(session);
    // 单个无效条目不能连累同场通过校验的鱼名；无效条目只影响完整性判断。
    if (!fish.recorded) continue;
    for (const [name, count] of fish.entries) {
      if (count <= 0) continue;
      const rarity = getFishRarity(name, session.fish_rarity?.[name]);
      if (rarity !== 'gold' && rarity !== 'purple') continue;
      const existing = rare.get(name);
      if (existing) existing.count += count;
      else rare.set(name, { name, rarity, count });
    }
  }

  let stopReason: string | undefined;
  for (const session of sessions) {
    if (session.stop_reason) stopReason = session.stop_reason;
  }

  return {
    sessions: sessions.length,
    casts: aggregateNumbers(sessions, (session) => session.casts),
    catches: aggregateNumbers(sessions, (session) => session.catches),
    goldEdge: aggregateNumbers(sessions, (session) => session.gold_catches),
    goldRarity,
    purple,
    newFish: aggregateNumbers(sessions, (session) => session.new_catches),
    escaped: aggregateNumbers(sessions, (session) => session.escaped),
    timeouts: aggregateNumbers(sessions, (session) => session.timeouts),
    durationSecs: aggregateNumbers(sessions, (session) => session.duration_secs),
    fishNames: aggregateFishNames(sessions),
    qualityStatus: combineAvailability(goldRarity, purple),
    rareFish: [...rare.values()].sort((a, b) =>
      a.rarity === b.rarity ? b.count - a.count : a.rarity === 'gold' ? -1 : 1,
    ),
    stopReason,
  };
}

function formatDuration(totalSecs: number): string {
  const totalMinutes = Math.round(totalSecs / 60);
  if (totalMinutes >= 60) {
    return i18n.t('taskRuntime.notifyDurationHoursMinutes', {
      hours: Math.floor(totalMinutes / 60),
      minutes: totalMinutes % 60,
    });
  }
  if (totalMinutes >= 1) {
    return i18n.t('taskRuntime.notifyDurationMinutes', { minutes: totalMinutes });
  }
  return i18n.t('taskRuntime.notifyDurationUnderMinute');
}

function formatValue(metric: NumericAggregate): string {
  if (metric.status === 'missing' || metric.total === null) {
    return i18n.t('taskRuntime.notifyFishingUnrecorded');
  }
  if (metric.status === 'partial') {
    return i18n.t('taskRuntime.notifyFishingPartialCount', {
      value: metric.total,
      recorded: metric.recordedSessions,
      sessions: metric.totalSessions,
    });
  }
  return String(metric.total);
}

function formatDurationValue(metric: NumericAggregate): string {
  if (metric.status === 'missing' || metric.total === null) {
    return i18n.t('taskRuntime.notifyFishingUnrecorded');
  }
  if (metric.status === 'partial') {
    return i18n.t('taskRuntime.notifyFishingPartialCount', {
      value: formatDuration(metric.total),
      recorded: metric.recordedSessions,
      sessions: metric.totalSessions,
    });
  }
  return formatDuration(metric.total);
}

function formatRareList(aggregate: FishingAggregate, markdown = false): string {
  const shown = aggregate.rareFish.slice(0, 10).map((fish) => {
    const name = sanitizeNotificationText(fish.name, markdown ? 36 : undefined) || i18n.t('notificationReport.reportHidden');
    const count = fish.count;
    if (fish.rarity === 'gold') {
      return (markdown ? '🟨' : '') + i18n.t('taskRuntime.notifyFishingGoldFish', { name, count });
    }
    if (fish.rarity === 'purple') {
      return (markdown ? '🟪' : '') + i18n.t('taskRuntime.notifyFishingPurpleFish', { name, count });
    }
    return name + '×' + count;
  });
  if (aggregate.rareFish.length > 10) {
    shown.push(i18n.t('notificationReport.reportMoreFish', { count: aggregate.rareFish.length - 10 }));
  }
  return shown.join(i18n.t('residentAssist.itemSeparator'));
}

function hasCompleteEmptyRareList(aggregate: FishingAggregate): boolean {
  return (
    aggregate.goldRarity.status === 'complete' &&
    aggregate.goldRarity.total === 0 &&
    aggregate.purple.status === 'complete' &&
    aggregate.purple.total === 0
  );
}

export function formatFishingSummary(aggregate: FishingAggregate, compact = false): string {
  if (compact) {
    return [
      i18n.t('taskRuntime.notifyFishingHeader'),
      i18n.t('notificationReport.fishingCompactCatches', { value: formatValue(aggregate.catches) }),
      i18n.t('notificationReport.fishingCompactDuration', { value: formatDurationValue(aggregate.durationSecs) }),
      i18n.t('notificationReport.fishingCompactQuality', {
        gold: formatValue(aggregate.goldRarity),
        purple: formatValue(aggregate.purple),
      }),
    ].join('\n');
  }
  const lines: string[] = [i18n.t('taskRuntime.notifyFishingHeader')];
  const core = [aggregate.casts, aggregate.catches, aggregate.durationSecs];

  if (core.every((metric) => metric.status === 'complete')) {
    lines.push(
      i18n.t('taskRuntime.notifyFishingStats', {
        sessions: aggregate.sessions,
        casts: aggregate.casts.total ?? 0,
        catches: aggregate.catches.total ?? 0,
        duration: formatDuration(aggregate.durationSecs.total ?? 0),
      }),
    );
  } else if (core.every((metric) => metric.status === 'missing')) {
    lines.push(i18n.t('taskRuntime.notifyFishingStatsMissing'));
  } else {
    lines.push(
      i18n.t('taskRuntime.notifyFishingStatsPartial', {
        casts: formatValue(aggregate.casts),
        catches: formatValue(aggregate.catches),
        duration: formatDurationValue(aggregate.durationSecs),
      }),
    );
  }

  lines.push(
    i18n.t('taskRuntime.notifyFishingRare', {
      gold: formatValue(aggregate.goldRarity),
      purple: formatValue(aggregate.purple),
      goldEdge: formatValue(aggregate.goldEdge),
      newFish: formatValue(aggregate.newFish),
      escaped: formatValue(aggregate.escaped),
      timeouts: formatValue(aggregate.timeouts),
    }),
  );

  lines.push(...fishNameNotes(aggregate));
  const rare = rareLine(aggregate);
  if (rare) lines.push(rare);
  if (aggregate.stopReason) lines.push(stopLine(aggregate));
  lines.push(i18n.t('taskRuntime.notifyFishingOverlapNote'));
  return lines.join('\n');
}

function fishNameNotes(aggregate: FishingAggregate): string[] {
  const lines: string[] = [];
  const names = aggregate.fishNames;
  if (names.status === 'disabled') {
    lines.push(i18n.t('taskRuntime.notifyFishingNamesDisabled'));
  } else if (names.status === 'partial') {
    const unidentified = names.unidentified;
    if (
      unidentified.status !== 'missing' &&
      unidentified.total !== null &&
      unidentified.total > 0
    ) {
      lines.push(
        i18n.t('taskRuntime.notifyFishingNamesPartial', { unidentified: unidentified.total }),
      );
    } else if (names.coverageUnknown) {
      lines.push(i18n.t('taskRuntime.notifyFishingNamesCoverageUnknown'));
    } else {
      lines.push(i18n.t('taskRuntime.notifyFishingNamesPartialUnknown'));
    }
  } else if (names.status === 'unknown') {
    lines.push(i18n.t('taskRuntime.notifyFishingNamesUnknown'));
  }

  return lines;
}

function rareLine(aggregate: FishingAggregate, markdown = false): string | undefined {
  const names = aggregate.fishNames;
  if (names.status === 'complete' && !aggregate.rareFish.length) {
    return i18n.t(hasCompleteEmptyRareList(aggregate)
      ? 'taskRuntime.notifyFishingRareNone' : 'taskRuntime.notifyFishingRareUnknown');
  }
  if ((names.status === 'complete' || names.status === 'partial') && aggregate.rareFish.length) {
    const key = names.status === 'complete' ? 'taskRuntime.notifyFishingRareList'
      : names.coverageUnknown ? 'taskRuntime.notifyFishingRareListRecorded'
        : 'taskRuntime.notifyFishingRareListPartial';
    return i18n.t(key, { fish: formatRareList(aggregate, markdown) });
  }
}

function stopLine(aggregate: FishingAggregate): string {
  const reason = aggregate.stopReason
    ? sanitizeNotificationText(aggregate.stopReason) || i18n.t('notificationReport.reportHidden')
    : i18n.t('taskRuntime.notifyFishingUnrecorded');
  return i18n.t('taskRuntime.notifyFishingStopReason', { reason });
}

export function qqFishingLines(a: FishingAggregate, compact: boolean): string[] {
  const core = [a.casts, a.catches, a.durationSecs];
  const partial = core.some((m) => m.status !== 'complete') && core.some((m) => m.status !== 'missing');
  const header = [
    '🎣 ' + i18n.t('notification.qqFishing'),
    '⏱️ ' + i18n.t('notification.qqDuration', { value: formatDurationValue(a.durationSecs) }),
  ];
  const notes = [i18n.t('taskRuntime.notifyFishingOverlapNote')];
  if (partial) notes.push(i18n.t('notification.qqPartial'));
  const quality = { gold: formatValue(a.goldRarity), purple: formatValue(a.purple) };
  if (compact) {
    return [
      ...header,
      i18n.t('notificationReport.fishingCompactCatches', { value: formatValue(a.catches) }),
      i18n.t('notification.qqCompactQuality', quality),
      ...notes,
    ];
  }
  return [
    ...header,
    i18n.t('notification.qqCounts', {
      sessions: a.sessions, casts: formatValue(a.casts), catches: formatValue(a.catches),
      escaped: formatValue(a.escaped), timeouts: formatValue(a.timeouts),
    }),
    i18n.t('notification.qqQuality', {
      ...quality,
      edge: formatValue(a.goldEdge), fresh: formatValue(a.newFish),
    }),
    rareLine(a, true) ?? i18n.t('taskRuntime.notifyFishingRareUnknown'),
    stopLine(a),
    ...notes,
    ...fishNameNotes(a),
  ];
}

function hasRecordedFishingData(aggregate: FishingAggregate): boolean {
  const metrics = [
    aggregate.casts,
    aggregate.catches,
    aggregate.goldEdge,
    aggregate.goldRarity,
    aggregate.purple,
    aggregate.newFish,
    aggregate.escaped,
    aggregate.timeouts,
    aggregate.durationSecs,
  ];
  return (
    metrics.some((metric) => metric.recordedSessions > 0) ||
    aggregate.fishNames.identified.recordedSessions > 0 ||
    aggregate.fishNames.unidentified.recordedSessions > 0
  );
}

/** 只有“所有场次都有记录且合计为 0”才能证明本轮没有钓鱼活动。 */
function isProvenNoFishingActivity(aggregate: FishingAggregate): boolean {
  return (
    aggregate.casts.status === 'complete' &&
    aggregate.casts.total === 0 &&
    aggregate.catches.status === 'complete' &&
    aggregate.catches.total === 0 &&
    aggregate.rareFish.length === 0
  );
}

export type FishingProgressScope = Exclude<FishingScope, 'completed'>;

type ProgressTask = { taskId: number; runStartedAt: number; restored?: boolean };

/** HUD 识别的账号可能与缓存不同，跨账本只接受唯一的任务编号匹配。 */
async function loadTaskProgress(
  scope: FishingProgressScope,
  taskStart: number, end: number, accountKey: string | null, task?: ProgressTask,
): Promise<FishingSessionEntry | null> {
  if (!accountKey && !task) return null;
  const key = accountKey ?? 'default';
  const first = await readStats(key);
  if (first.selected_key !== key) return null;
  const start = task?.runStartedAt ?? taskStart;
  const live = (stats: FishingStatsResponse) => collectFishingSessions(stats, start, end, scope);
  const current = live(first);
  if (task) {
    const startSecond = Math.floor(start / 1000) * 1000;
    const matches = (session: FishingSessionEntry) => {
      if (session.meta?.obsyc_task_id !== task.taskId) return false;
      if ((parseTime(session.started_at) ?? 0) >= startSecond) return true;
      // 刷新后恢复的场次早于前端计时起点，必须看到起点之后的新写入。
      const updated = parseTime(session.updated_at);
      return task.restored === true && updated !== null && updated > start && updated <= end;
    };
    const found = current.filter(matches);
    for (const account of first.accounts) {
      if (account.key === key || (parseTime(account.updated_at) ?? 0) < startSecond) continue;
      const stats = await readStats(account.key);
      if (stats.selected_key !== account.key) return null;
      found.push(...live(stats).filter(matches));
    }
    if (found.length) return found.length === 1 ? found[0] : null;
  }
  // 旧账本没有编号，只接受当前账号在该任务开始后新开的唯一场次。
  if (!accountKey) return null;
  const taskSecond = Math.floor(taskStart / 1000) * 1000;
  const candidates = current.filter((session) => (parseTime(session.started_at) ?? 0) >= taskSecond);
  return candidates.length === 1 && candidates[0].meta?.obsyc_task_id == null ? candidates[0] : null;
}

/** 进度按当前钓鱼任务查询，结束小结按整轮查询。 */
export async function loadFishingAggregate(
  startMs: number,
  runEndMs: number,
  scope: FishingScope = 'completed',
  task?: ProgressTask,
): Promise<FishingAggregate | null> {
  try {
    const accountKey = useAccountStateStore.getState().data?.account_key ?? null;
    if (scope !== 'completed') {
      const session = await loadTaskProgress(scope, startMs, runEndMs, accountKey, task);
      if (!session || (useAccountStateStore.getState().data?.account_key ?? null) !== accountKey) return null;
      return aggregateFishingSessions([session]);
    }
    const first = await readStats(accountKey);
    let sessions = collectFishingSessions(first, startMs, runEndMs);
    if (sessions.length === 0) {
      // 优先查最近有记录的账号，最后检查没有更新时间的旧账本。
      const accounts = first.accounts
        .filter(({ key }) => key !== first.selected_key)
        .map(({ key, updated_at }) => ({
          key,
          updatedAt: parseTime(updated_at) ?? Number.MIN_SAFE_INTEGER,
        }))
        .sort((a, b) => b.updatedAt - a.updatedAt);
      for (const { key } of accounts) {
        const stats = await readStats(key);
        sessions = collectFishingSessions(stats, startMs, runEndMs);
        if (sessions.length > 0) break;
      }
    }
    if (sessions.length === 0) return null;
    const aggregate = aggregateFishingSessions(sessions);
    if (!hasRecordedFishingData(aggregate)) return null;
    if (isProvenNoFishingActivity(aggregate)) return null;
    return aggregate;
  } catch {
    log.warn('读取渔获统计生成通知小结失败');
    return null;
  }
}

export async function buildFishingSummary(runStartMs: number, runEndMs: number): Promise<string | null> {
  const aggregate = await loadFishingAggregate(runStartMs, runEndMs);
  return aggregate ? formatFishingSummary(aggregate) : null;
}
