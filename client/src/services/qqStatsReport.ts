import type { GameServer } from '@/types/config';
import { invoke } from '@tauri-apps/api/core';
import { petitServerDayKey } from '@/stores/accountStateStore';
import { useAppStore } from '@/stores/appStore';
import { clearStaleFishingAccountKey, getSelectedFishingAccountKey } from '@/utils/fishingAccounts';
import { loggers } from '@/utils/logger';
import i18n from '@/i18n';
import type { FishingSessionEntry, FishingStatsResponse } from '@/components/FishingReportPanel';
import {
  aggregateFishingSessions,
  formatFishingSummary,
  qqFishingLines,
} from '@/utils/fishingSummary';

export type QqStatsKind = 'progress' | 'summary';

const log = loggers.app;

const scopeMessages = {
  missing: 'notification.botStatsAccountUnknown',
  multiple: 'notification.botStatsMultipleAccounts',
  'scope-changed': 'notification.botStatsScopeChanged',
} as const;

class StatsScopeError extends Error {
  constructor(readonly code: keyof typeof scopeMessages) {
    super(code);
  }
}

interface BotStatsAccount {
  accountKey: string | null;
  source: 'default' | 'active' | 'selected' | 'unique' | 'multiple' | 'missing';
  staleSelection: boolean;
  hadLedger: boolean;
}

export function statsContainsAccount(
  stats: Pick<FishingStatsResponse, 'accounts'>,
  accountKey: string,
): boolean {
  return Array.isArray(stats.accounts) && stats.accounts.some((account) => account.key === accountKey);
}

interface QqStatsInstanceCandidate {
  id: string;
  isRunning?: boolean;
  activeRunId?: string;
}

/**
 * Progress follows the instance that is actually running, not whichever tab is
 * foregrounded. Summary does not depend on an instance.
 */
export function selectQqStatsInstance<T extends QqStatsInstanceCandidate>(
  kind: QqStatsKind,
  instances: readonly T[],
  activeInstanceId: string | null | undefined,
): T | undefined {
  if (kind !== 'progress') {
    return instances.find((instance) => instance.id === activeInstanceId);
  }
  const running = instances.filter((instance) => instance.isRunning && instance.activeRunId);
  return (
    running.find((instance) => instance.id === activeInstanceId) ??
    running[0] ??
    instances.find((instance) => instance.id === activeInstanceId)
  );
}

export interface QqStatsScope {
  kind: QqStatsKind;
  multiAccountEnabled: boolean;
  activeRunId: string | undefined;
  activeRunStartedAt: number | undefined;
  activeTaskIds: number[];
  gameDay: string;
  compact: boolean;
}

/** Freeze the run and game day before the first asynchronous account lookup. */
export function resolveQqStatsScope(
  kind: QqStatsKind,
  multiAccountEnabled: boolean,
  active:
    | { activeRunId?: string; activeRunStartedAt?: number; pendingTaskIds?: number[] }
    | undefined,
  detailLevel: 'compact' | 'detailed' | undefined,
  now = Date.now(),
  server?: GameServer,
): QqStatsScope {
  return {
    kind,
    multiAccountEnabled,
    activeRunId: active?.activeRunId,
    activeRunStartedAt: active?.activeRunStartedAt,
    activeTaskIds: active?.pendingTaskIds?.slice() ?? [],
    gameDay: petitServerDayKey(now, server),
    compact: detailLevel === 'compact',
  };
}

function belongsToActiveRun(
  session: FishingSessionEntry,
  activeRunId: string,
  activeRunStartedAt: number | undefined,
  activeTaskIds: readonly number[],
): boolean {
  const taskId = session.meta?.obsyc_task_id;
  if (
    activeTaskIds.length > 0 &&
    typeof taskId === 'number' &&
    !activeTaskIds.includes(taskId)
  ) {
    return false;
  }
  const owner = session.meta?.obsyc_run_id;
  if (typeof owner === 'string' && owner.trim() !== '') {
    return owner === activeRunId;
  }
  // 旧版 Python agent 不写 obsyc_run_id。此时仍以当前 run 的开始时间为边界，
  // 排除更早遗留的 running 场次，避免退回“所有 running 场次”的混算。
  if (activeRunStartedAt === undefined) return false;
  const started = Date.parse(session.started_at);
  return Number.isFinite(started) && started >= activeRunStartedAt - 5000;
}

export function selectQqStatsSessions(
  kind: QqStatsKind,
  stats: FishingStatsResponse,
  activeRunId: string | undefined,
  activeRunStartedAt: number | undefined,
  activeTaskIds: readonly number[],
  today: string,
): FishingSessionEntry[] {
  const sessions: FishingSessionEntry[] = [];
  for (const [dayKey, day] of Object.entries(stats.stats.days ?? {})) {
    for (const session of day.sessions ?? []) {
      if (kind === 'progress') {
        if (
          activeRunId &&
          session.status === 'running' &&
          belongsToActiveRun(session, activeRunId, activeRunStartedAt, activeTaskIds)
        ) {
          sessions.push(session);
        }
      } else if (dayKey === today) {
        sessions.push(session);
      }
    }
  }
  return sessions;
}

function checkMode(scope: QqStatsScope, backendMultiAccount: boolean | undefined): void {
  const currentMultiAccount = useAppStore.getState().multiAccountStats !== false;
  if (currentMultiAccount !== scope.multiAccountEnabled || backendMultiAccount !== scope.multiAccountEnabled) {
    throw new StatsScopeError('scope-changed');
  }
}

async function loadStats(scope: QqStatsScope, botAccount: BotStatsAccount): Promise<FishingStatsResponse> {
  const { accountKey } = botAccount;
  if (!accountKey) throw new StatsScopeError('scope-changed');
  const stats = await invoke<FishingStatsResponse>('get_fishing_stats_readonly', {
    accountKey,
    botAccount,
  });
  checkMode(scope, stats.multi_account_enabled);
  if (
    stats.selected_key !== accountKey ||
    (stats.stats.account_key && stats.stats.account_key !== accountKey) ||
    !statsContainsAccount(stats, accountKey)
  ) {
    throw new StatsScopeError('scope-changed');
  }
  return stats;
}

async function loadSessions(kind: QqStatsKind): Promise<{ sessions: FishingSessionEntry[]; scope: QqStatsScope }> {
  const app = useAppStore.getState();
  const active = selectQqStatsInstance(kind, app.instances, app.activeInstanceId);
  const activeTaskIds = active ? app.instancePendingTaskIds[active.id] ?? [] : [];
  const multiAccountEnabled = app.multiAccountStats !== false;
  const scope = resolveQqStatsScope(
    kind,
    multiAccountEnabled,
    active ? { ...active, pendingTaskIds: activeTaskIds } : undefined,
    app.externalNotification?.delivery?.detailLevel,
    Date.now(), app.gameServer,
  );
  const selectedAccountKey = getSelectedFishingAccountKey();
  const account = await invoke<BotStatsAccount>('resolve_bot_stats_account', { selectedAccountKey });
  checkMode(scope, account.source !== 'default');
  if (account.staleSelection) clearStaleFishingAccountKey(selectedAccountKey);
  if (account.source === 'missing' || account.source === 'multiple') {
    throw new StatsScopeError(account.source);
  }
  if (scope.kind === 'progress' && !scope.activeRunId) {
    return { sessions: [], scope };
  }
  const stats = await loadStats(scope, account);
  return {
    sessions: selectQqStatsSessions(
      kind,
      stats,
      scope.activeRunId,
      scope.activeRunStartedAt,
      scope.activeTaskIds,
      scope.gameDay,
    ),
    scope,
  };
}

// Escape ASCII punctuation after report privacy filtering, before adding markup.
function escapeQqLine(value: string): string {
  return value.replace(/[!-/:-@\x5b-\x60{-~]/g, '\\$&');
}

/**
 * QQ 指令 /钓鱼进度、/钓鱼小结：复用内置的钓鱼小结格式。
 * - progress：当前活动自动流本轮（按 activeRunId 锁定）
 * - summary：今天（06:00 游戏日）的全部场次
 * 账号、活动实例、运行号、游戏日和详略都在读取账本前固定。
 */
export async function sendQqStats(kind: QqStatsKind, requestId: string): Promise<void> {
  let loaded: { sessions: FishingSessionEntry[]; scope: QqStatsScope };
  try {
    loaded = await loadSessions(kind);
  } catch (err) {
    const key = err instanceof StatsScopeError ? scopeMessages[err.code] : 'notification.botStatsReadFailed';
    log.warn('读取钓鱼统计失败', key);
    await invoke('qq_stats_reply', { requestId, plain: i18n.t(key) });
    return;
  }
  const { sessions, scope } = loaded;
  if (sessions.length === 0) {
    const key =
      kind === 'progress'
        ? scope.activeRunId
          ? 'notification.botStatsProgressUnavailable'
          : 'notification.botStatsEmptyProgress'
        : 'notification.botStatsEmptySummary';
    await invoke('qq_stats_reply', { requestId, plain: i18n.t(key) });
    return;
  }
  const aggregate = aggregateFishingSessions(sessions);
  const title = i18n.t(
    kind === 'progress' ? 'notification.botStatsTitleProgress' : 'notification.botStatsTitleSummary',
  );
  const plain = `${title}\n${formatFishingSummary(aggregate, scope.compact)}`;
  const markdown = `**${escapeQqLine(title)}**\n${qqFishingLines(aggregate, scope.compact)
    .map(escapeQqLine)
    .join('\n')}`;
  await invoke('qq_stats_reply', { requestId, plain, markdown });
}
