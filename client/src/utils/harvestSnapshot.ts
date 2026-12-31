import type { FishingStatsAccount } from './fishingStats';
import { sortFishingAccounts } from './fishingAccounts';

// The host binds a unique run to one instance. Never compare an opaque account_ref
// with a local account key, or use event counters as deltas.
export type SessionCommit = import('@/services/wsService').HarvestSessionCommitPayload;

// 统计来自 JSON。更新时间可能相同，且 Rust 会按运行状态修正 session，不能只比较时间戳。
// 逐项比较避免序列化或长期缓存第二份完整账本。
export function sameSnapshot(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every((key) => Object.prototype.hasOwnProperty.call(b, key)
    && sameSnapshot(Reflect.get(a, key), Reflect.get(b, key)));
}

type Session = {
  session_id: string;
  revision?: number;
  meta?: Record<string, unknown>;
  status: string;
};

export function runSession<T extends Session>(sessions: T[] | undefined, runId: string, sessionId?: string) {
  // Append order, not updated_at: a late correction may update an older row.
  const rows = sessions ?? [];
  for (let i = rows.length - 1; i >= 0; --i) {
    const row = rows[i];
    if (row.meta?.obsyc_run_id === runId && (!sessionId || row.session_id === sessionId)) return row;
  }
  // Only an unambiguous, live legacy row can stand in for an unowned run.
  const live = rows.filter(row => row.status === 'running');
  if (live.length === 1 && !live[0].meta?.obsyc_run_id && !live[0].revision &&
      (!sessionId || live[0].session_id === sessionId)) return live[0];
}

export function commitCursor() {
  const versions = new Map<string, number>();
  return (event: SessionCommit, runId: string, day: string) => {
    const data = event?.data;
    if (!runId || event?.v !== 1 || event.kind !== 'harvest.session_committed' || event.run_id !== runId ||
        data?.day_key !== day || !Number.isSafeInteger(data.revision) || data.revision < 1 ||
        event.event_id !== `${data.session_id}:${data.revision}`) return;
    const key = JSON.stringify([event.instance_id, runId, data.account_ref, day, data.scene, data.session_id]);
    const last = versions.get(key) ?? 0;
    if (last >= data.revision) return;
    if (versions.size >= 128 && !last) versions.delete(versions.keys().next().value!);
    versions.set(key, data.revision);
    return event.gap || data.revision > last + 1 ? 'gap' : 'next';
  };
}

export function withReadTimeout<T>(read: Promise<T>, timeout = 3000): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error('Statistics read timed out')), timeout);
  });
  return Promise.race([read, deadline]).finally(() => clearTimeout(timer));
}

// Use the selected ledger first. A different instance or a correction may have
// touched a different account more recently. Only search on a scope miss.
export async function findRunLedger<T extends {
  selected_key: string;
  accounts?: FishingStatsAccount[];
  multi_account_enabled?: boolean;
}>(first: T, read: (key: string) => Promise<T>, matches: (response: T) => boolean, current: () => boolean) {
  const keys = first.multi_account_enabled === false ? ['default'] :
    sortFishingAccounts(first.accounts ?? []).map(account => account.key);
  if ((!keys.length || keys.includes(first.selected_key)) && matches(first)) return first;
  for (const key of keys) {
    if (!current()) return;
    if (key === first.selected_key) continue;
    const next = await read(key);
    if (current() && key === next.selected_key && matches(next)) return next;
  }
}

// Silent journal notifications can arrive in bursts. Keep one trailing read;
// polling alone never invalidates a slow read. Cleanup also cancels stop retries.
export function snapshotRefresh(read: () => Promise<void>) {
  let active = true;
  let busy = false;
  let pending = false;
  async function refresh() {
    if (!active) return;
    if (busy) { pending = true; return; }
    busy = true;
    try {
      do {
        pending = false;
        await read();
      } while (pending && active);
    } finally {
      busy = false;
    }
  }
  return {
    refresh,
    poll: () => { if (!busy) void refresh(); },
    dispose() { active = false; },
  };
}

/** Never wait on final ledger I/O in the stop handler. Restart/unmount cancels remaining reads. */
export function scheduleSettlement(refresh: () => void) {
  const timers = [300, 1500].map(delay => setTimeout(refresh, delay));
  return () => timers.forEach(clearTimeout);
}
