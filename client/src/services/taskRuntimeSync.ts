import { useAppStore } from '@/stores/appStore';
import { obsycService } from '@/services/obsycService';

export type RuntimeStatesSnapshot = NonNullable<
  Awaited<ReturnType<typeof obsycService.getAllStates>>
>;

export interface LocalPreActionControl {
  instanceId: string;
  runId?: string | null;
}

export interface PreStartBusyReconcileOptions {
  /** 本客户端当前记录的前置动作控制态（如有） */
  preAction: LocalPreActionControl | null;
  /** 当前是否正在运行星友串门等独立自动流 */
  starVisitBusy: boolean;
  /** 当后端快照确认本地前置动作已失效时调用，用于清理前端陈旧前置态 */
  onClearStalePreAction?: () => void;
}

export type PreStartBusyDecision =
  | {
      blocked: false;
      reconciled: boolean;
      clearedStaleState: boolean;
    }
  | {
      blocked: true;
      reconciled: boolean;
      reason: 'star_visit' | 'backend_running' | 'snapshot_unavailable';
      runningInstanceIds: string[];
    };

export interface RuntimeResyncBindingOptions {
  /** 是否处于 Tauri 桌面端；Web 模式会额外在切回前台/重连时恢复 WebSocket 与状态快照 */
  isDesktop: boolean;
  /** 触发后端状态刷新（默认调用 refreshBackendStates(true)） */
  refresh?: () => Promise<boolean>;
  /** Web 模式下在页面切回前台或网络恢复时立即尝试恢复 WebSocket */
  ensureWsConnected?: () => void;
  /** 订阅 WebSocket 连接状态变更 */
  subscribeWsStatus?: (handler: (connected: boolean) => void) => () => void;
  /** 合并连续前台事件（如 visibilitychange + focus）的节流窗口 */
  minIntervalMs?: number;
  now?: () => number;
  win?: Pick<Window, 'addEventListener' | 'removeEventListener'> | null;
  doc?: (Pick<Document, 'addEventListener' | 'removeEventListener'> & {
    readonly visibilityState: DocumentVisibilityState;
  }) | null;
}

type RuntimeSnapshotSyncListener = (
  snapshot: RuntimeStatesSnapshot,
  excludedInstanceIds?: ReadonlySet<string>,
) => void;

type RefreshAttemptResult = {
  seq: number;
  applied: boolean;
  snapshot: RuntimeStatesSnapshot | null;
  supersededSnapshot: RuntimeStatesSnapshot | null;
};

// 事件刷新、配置同步和启动失败后的恢复共用序号，避免旧快照覆盖新队列。
let sequence = 0;
// 有运行状态刷新在途时，只保护在该请求之后启动的实例，其他实例仍可接收完成状态。
let runningSyncExclusions: Set<string> | undefined;
const pendingRecovery = new Map<string, boolean>();
let pendingRunningRefreshRetry = false;
let retryTimer: ReturnType<typeof setTimeout> | undefined;
let retryDelay = 1000;
let lastAppliedRunningSeq = 0;
let lastAppliedRunningSnapshot: RuntimeStatesSnapshot | null = null;
let inFlightRefresh: { seq: number; promise: Promise<RefreshAttemptResult> } | null = null;
const snapshotSyncListeners = new Set<RuntimeSnapshotSyncListener>();

function clearRetry() {
  if (retryTimer !== undefined) clearTimeout(retryTimer);
  retryTimer = undefined;
  retryDelay = 1000;
}

function notifySnapshotSynced(
  snapshot: RuntimeStatesSnapshot,
  exclusions?: ReadonlySet<string>,
) {
  for (const listener of [...snapshotSyncListeners]) {
    try {
      listener(snapshot, exclusions);
    } catch {
      // 单个监听者异常不能阻断后续状态同步
    }
  }
}

/**
 * 订阅权威运行状态快照同步完成事件（仅当本次刷新同步了 isRunning 时触发）。
 */
export function onRuntimeSnapshotSynced(listener: RuntimeSnapshotSyncListener): () => void {
  snapshotSyncListeners.add(listener);
  return () => {
    snapshotSyncListeners.delete(listener);
  };
}

/**
 * 判断本地记录的前置动作控制态在后端最新快照中是否仍然有效。
 * 前端在 beginManual 返回 runId 后才进入前置动作控制态，若后端快照里该实例已空闲
 * 或 activeRun.id 已变化，说明本地前置态已过期。
 */
export function isPreActionActiveInSnapshot(
  preAction: LocalPreActionControl | null,
  snapshot: Pick<RuntimeStatesSnapshot, 'instances'>,
): boolean {
  if (!preAction) return false;
  const backend = snapshot.instances[preAction.instanceId];
  if (!backend?.isRunning) return false;
  if (preAction.runId && backend.activeRun?.id !== preAction.runId) return false;
  return true;
}

// 新一轮启动不能被上轮尚未返回的空闲快照撤销。
export function beginTaskStart(instanceId: string) {
  if (runningSyncExclusions) runningSyncExclusions.add(instanceId);
  else sequence++;
  pendingRecovery.delete(instanceId);
  pendingRunningRefreshRetry = false;
  if (!pendingRecovery.size) clearRetry();
}

function scheduleRecovery() {
  if ((!pendingRecovery.size && !pendingRunningRefreshRetry) || retryTimer !== undefined) return;
  retryTimer = setTimeout(() => {
    retryTimer = undefined;
    void refreshBackendStates(true);
  }, retryDelay);
  retryDelay = Math.min(15000, retryDelay * 2);
}

function fetchAndApplyBackendStates(syncRunning: boolean): Promise<RefreshAttemptResult> {
  if (syncRunning) runningSyncExclusions = new Set();
  const seq = ++sequence;
  const run = (async (): Promise<RefreshAttemptResult> => {
    const needsRunningSync = syncRunning || Boolean(runningSyncExclusions);
    let snapshot = await obsycService.getAllStates().catch(() => null);
    // 启动时界面会先标记为运行中。短暂断线后重试一次，但不能抢占更新的刷新。
    if (!snapshot && needsRunningSync && seq === sequence) {
      await new Promise((resolve) => setTimeout(resolve, 300));
      if (seq !== sequence) {
        return {
          seq,
          applied: false,
          snapshot: null,
          supersededSnapshot: lastAppliedRunningSeq > seq ? lastAppliedRunningSnapshot : null,
        };
      }
      snapshot = await obsycService.getAllStates().catch(() => null);
    }
    if (seq !== sequence) {
      return {
        seq,
        applied: false,
        snapshot: null,
        supersededSnapshot: lastAppliedRunningSeq > seq ? lastAppliedRunningSnapshot : null,
      };
    }
    if (!snapshot) {
      const retryRunningSync = syncRunning || Boolean(runningSyncExclusions);
      runningSyncExclusions = undefined;
      if (retryRunningSync) pendingRunningRefreshRetry = true;
      scheduleRecovery();
      return { seq, applied: false, snapshot: null, supersededSnapshot: null };
    }
    pendingRunningRefreshRetry = false;
    clearRetry();
    const state = useAppStore.getState();
    const exclusions = runningSyncExclusions;
    runningSyncExclusions = undefined;
    const skipRunningState = !exclusions;
    state.restoreBackendStates(snapshot, {
      skipRunningState,
      ...(exclusions?.size ? { skipRunningFor: exclusions } : {}),
    });
    if (!skipRunningState) {
      lastAppliedRunningSeq = seq;
      lastAppliedRunningSnapshot = snapshot;
      notifySnapshotSynced(snapshot, exclusions?.size ? exclusions : undefined);
    }
    // 使用最新成功快照结算所有待恢复项，即使原请求已被事件刷新取代。
    for (const [id, cancelled] of pendingRecovery) {
      pendingRecovery.delete(id);
      const backend = snapshot.instances[id];
      if (backend?.isRunning) continue;
      if (!backend) state.updateInstance(id, { isRunning: false });
      state.setInstanceCurrentTaskId(id, null);
      state.clearScheduleExecution(id);
      if (!cancelled) state.setInstanceTaskStatus(id, 'Failed');
    }
    return { seq, applied: true, snapshot, supersededSnapshot: null };
  })();

  const entry = { seq, promise: run };
  inFlightRefresh = entry;
  void run.finally(() => {
    if (inFlightRefresh === entry) {
      inFlightRefresh = null;
    }
  });
  return run;
}

export async function refreshBackendStates(syncRunning: boolean): Promise<boolean> {
  const result = await fetchAndApplyBackendStates(syncRunning);
  return result.applied;
}

/**
 * 启动任务前的运行态对账：
 * 当本地缓存提示「已有实例运行中」或「本地前置动作控制中」时，先向后端拉取权威快照复核：
 * - 后端确认全部空闲：同步清理前端陈旧运行态与过期前置态，放行本次启动；
 * - 后端确实在运行：已将最新运行快照写入前端状态（确保 UI 与提示一致），拒绝重复启动；
 * - 后端快照不可达：保守拒绝，避免并发破坏单自动流互斥。
 */
export async function reconcileBusyBeforeStart(
  options: PreStartBusyReconcileOptions,
): Promise<PreStartBusyDecision> {
  if (options.starVisitBusy) {
    return {
      blocked: true,
      reconciled: false,
      reason: 'star_visit',
      runningInstanceIds: [],
    };
  }

  const state = useAppStore.getState();
  const localRunningIds = state.instances
    .filter((item) => item.isRunning)
    .map((item) => item.id);
  const localBusy = localRunningIds.length > 0 || options.preAction !== null;
  if (!localBusy) {
    return {
      blocked: false,
      reconciled: false,
      clearedStaleState: false,
    };
  }

  const initial = await fetchAndApplyBackendStates(true);
  let snapshot = initial.snapshot ?? initial.supersededSnapshot;
  let minSeq = initial.seq;

  // 若本次对账被更新的在途刷新（如 focus / visibilitychange / ws open / state-changed）取代且后者尚未完成，
  // 循环等待最新在途刷新落盘后再判定，避免后端可达空闲时误报 snapshot_unavailable。
  while (!snapshot) {
    if (lastAppliedRunningSeq > initial.seq && lastAppliedRunningSnapshot) {
      snapshot = lastAppliedRunningSnapshot;
      break;
    }
    const pending = inFlightRefresh;
    if (!pending || pending.seq <= minSeq) {
      break;
    }
    const next = await pending.promise;
    snapshot = next.snapshot ?? next.supersededSnapshot;
    minSeq = Math.max(minSeq, next.seq);
    if (!snapshot && lastAppliedRunningSeq > initial.seq && lastAppliedRunningSnapshot) {
      snapshot = lastAppliedRunningSnapshot;
      break;
    }
  }

  if (!snapshot) {
    return {
      blocked: true,
      reconciled: false,
      reason: 'snapshot_unavailable',
      runningInstanceIds: localRunningIds,
    };
  }

  const preActionStillActive = isPreActionActiveInSnapshot(options.preAction, snapshot);
  if (options.preAction && !preActionStillActive) {
    options.onClearStalePreAction?.();
  }

  const runningInstanceIds = Object.entries(snapshot.instances)
    .filter(([, item]) => item.isRunning)
    .map(([id]) => id);

  if (runningInstanceIds.length > 0 || preActionStillActive) {
    return {
      blocked: true,
      reconciled: true,
      reason: 'backend_running',
      runningInstanceIds,
    };
  }

  return {
    blocked: false,
    reconciled: true,
    clearedStaleState: true,
  };
}

/**
 * 绑定页面回前台、窗口获焦、BFCache 恢复、网络恢复及 WebSocket 连接建立后的运行时状态全量对账，
 * 避免手机浏览器切后台漏收 state-changed (run-finished) 导致界面或启动校验停留在陈旧运行态。
 */
export function bindRuntimeStateResync(options: RuntimeResyncBindingOptions): () => void {
  const win = options.win !== undefined ? options.win : typeof window !== 'undefined' ? window : null;
  const doc = options.doc !== undefined ? options.doc : typeof document !== 'undefined' ? document : null;
  const refresh = options.refresh ?? (() => refreshBackendStates(true));
  const minIntervalMs = options.minIntervalMs ?? 400;
  const now = options.now ?? Date.now;

  let lastTriggerAt = -Infinity;
  const triggerSync = (force = false) => {
    if (!options.isDesktop) {
      options.ensureWsConnected?.();
    }
    const current = now();
    if (!force && current - lastTriggerAt < minIntervalMs) return;
    lastTriggerAt = current;
    void refresh().catch(() => {});
  };

  const onVisibilityChange = () => {
    if (doc?.visibilityState === 'visible') {
      triggerSync();
    }
  };
  const onFocus = () => {
    triggerSync();
  };
  const onPageShow = (event: Event) => {
    if ((event as PageTransitionEvent).persisted) {
      triggerSync(true);
    }
  };
  const onOnline = () => {
    triggerSync(true);
  };

  doc?.addEventListener('visibilitychange', onVisibilityChange);
  win?.addEventListener('focus', onFocus);
  win?.addEventListener('pageshow', onPageShow);
  win?.addEventListener('online', onOnline);

  const unsubscribeWs =
    !options.isDesktop && options.subscribeWsStatus
      ? options.subscribeWsStatus((connected) => {
          if (connected) triggerSync(true);
        })
      : undefined;

  return () => {
    doc?.removeEventListener('visibilitychange', onVisibilityChange);
    win?.removeEventListener('focus', onFocus);
    win?.removeEventListener('pageshow', onPageShow);
    win?.removeEventListener('online', onOnline);
    unsubscribeWs?.();
  };
}

/** 暂时失联时保留状态并退避重试，不把后端不可达误判为任务已停止。 */
export async function reconcileStartError(instanceId: string, cancelled: boolean): Promise<void> {
  pendingRecovery.set(instanceId, cancelled);
  await refreshBackendStates(true);
}

/** 只有整批成功时才保证与请求顺序一一对应。部分成功时必须使用后端映射。 */
export async function registerSubmittedTaskNames(
  instanceId: string,
  ids: number[],
  names: ReadonlyMap<string, string>,
): Promise<void> {
  const { registerTaskIdName } = useAppStore.getState();
  if (ids.length === names.size) {
    const ordered = [...names.values()];
    ids.forEach((id, index) => registerTaskIdName(id, ordered[index]));
    return;
  }
  const snapshot = await obsycService.getAllStates();
  const mappings = snapshot?.instances[instanceId]?.taskRunState.mappings;
  if (!mappings) return; // 不猜名称，回调记录器可在状态同步后从映射解析。
  for (const id of ids) {
    const name = names.get(mappings[id]);
    if (name) registerTaskIdName(id, name);
  }
}
