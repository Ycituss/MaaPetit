import type { GameServer } from '@/types/config';
import { mark } from './islandTrace';
import { petitServerDayKey } from '@/catalog/gameClock';
import { commitCursor, findRunLedger, runSession, sameSnapshot, withReadTimeout, type SessionCommit } from './harvestSnapshot';
import { resolvePreferredAccountKey } from './fishingAccounts';
import type { FishingStatsResponse } from './fishingStats';

function preferredKey(response: FishingStatsResponse) {
  return resolvePreferredAccountKey(
    response.accounts ?? [],
    null,
    response.selected_key,
    response.multi_account_enabled !== false,
  );
}

/** 串行刷新悬浮窗统计。慢请求期间跳过轮询，变更通知则合并为一次补读。 */
export function createFishingOverlayLoader(
  read: (accountKey: string | null) => Promise<FishingStatsResponse>,
  publish: (response: FishingStatsResponse, owner?: string) => void,
  readCandidate: (key: string) => Promise<FishingStatsResponse> = read,
  server?: GameServer,
) {
  let hint: string | null = null;
  let inFlight = false;
  let pending = false;
  let generation = 0;
  let scope: string | undefined;
  let previous: FishingStatsResponse | null = null;
  let publishedHour = -1;
  let runId: string | null = null;
  let settled: { day: string; preferred?: string } | undefined;
  let pairedScope: string | undefined;
  let journalTimer: ReturnType<typeof setTimeout> | undefined;
  let target: Pick<SessionCommit['data'], 'day_key' | 'session_id' | 'revision'> | undefined;
  const accept = commitCursor();
  let retry: ReturnType<typeof setTimeout> | undefined;

  let timer: ReturnType<typeof setInterval> | undefined;
  let intervalMs = 0;

  async function refresh(invalidateCurrent = true) {
    // A new commit queues a read without starving the current one. Explicit
    // account/visibility changes still discard responses from the old scope.
    if (invalidateCurrent) generation += 1;
    pending = true;
    if (inFlight) { mark('island', 'coalesced'); return; }
    inFlight = true;
    try {
      while (pending) {
        pending = false;
        mark('island', 'read');
        const current = generation;
        try {
          const valid = () => current === generation;
          let response = runId ? await withReadTimeout(scopedRead(runId, valid)) : await read(hint);
          if (!valid() || !response) continue;
          const preferred = runId ? response.selected_key : preferredKey(response);
          if (preferred !== response.selected_key) {
            response = await read(preferred);
            if (current !== generation) continue;
            // 补读期间也可能切号或删号。保留上一帧，等下轮查询，避免无限追读。
            hint = preferredKey(response);
            if (hint !== response.selected_key) continue;
          }
          hint = response.selected_key;
          // 游戏日切换和小时图均发生在整点，跨小时须重算未变化的账本。
          const hour = Math.floor(Date.now() / 3_600_000);
          if (publishedHour === hour && sameSnapshot(previous, response)) {
            mark('island', 'unchanged');
            continue;
          }
          if (runId) publish(response, runId);
          else publish(response);
          previous = response;
          publishedHour = hour;
        } catch (err) {
          if (err instanceof Error && err.message === 'Statistics read timed out') mark('island', 'timeout');
          if (current === generation) {
            // A timeout cannot cancel IPC. Stop a late result from starting
            // additional account reads after this refresh was abandoned.
            generation++;
            hint = null;
          }
        }
      }
    } finally {
      inFlight = false;
    }
  }

  async function scopedRead(id: string, current: () => boolean) {
    const day = petitServerDayKey(Date.now(), server);
    if (target?.day_key !== day) target = undefined;
    const wanted = target;
    const first = await read(hint);
    if (!current()) return;
    // Keep the stopped run for late commits, not across a service day or
    // account change. Compare with the preference at stop, not the run owner:
    // another instance may already have the most recently updated ledger.
    if (settled) {
      const preferred = preferredKey(first);
      settled.preferred ??= preferred;
      if (day !== settled.day || preferred !== settled.preferred) {
        runId = null;
        settled = undefined;
        target = undefined;
        previous = null;
        clearTimeout(retry);
        return first;
      }
    }
    let fallback: FishingStatsResponse | undefined;
    const matched = await findRunLedger(first, readCandidate, response => {
      const entry = runSession(response.stats.days[day]?.sessions, id);
      if (!entry) return false;
      if (wanted && entry.session_id === wanted.session_id) {
        if ((entry.revision ?? 0) < wanted.revision) return false;
        if (settled || entry.status === 'running') return true;
        // The final commit may already be on disk while the next account's
        // first notification was lost. Prefer a running row from this run.
        fallback ??= response;
        return false;
      }
      if (entry.status === 'running') {
        if (!wanted) return true;
        fallback = response;
      } else if (settled && !wanted) fallback ??= response;
      return false;
    }, current);
    const found = matched ?? fallback;
    if (!current() || day !== petitServerDayKey(Date.now(), server)) return;
    if (!found) {
      // The session view is filtered separately by run ID. Before the first
      // cast, keep today's totals only when the account is unambiguous.
      const stale = runSession(first.stats.days[day]?.sessions, id);
      if (wanted && stale?.session_id === wanted.session_id && (stale.revision ?? 0) < wanted.revision) return;
      if (!stale && !wanted && (first.multi_account_enabled === false || first.accounts?.length === 1) &&
          first.selected_key === preferredKey(first)) return first;
      return { ...first, stats: { ...first.stats, totals: undefined, days: {} } };
    }
    const entry = runSession(found.stats.days[day]?.sessions, id)!;
    const old = runSession(previous?.stats.days[day]?.sessions, id);
    if (old?.session_id === entry.session_id && previous?.selected_key === found.selected_key &&
        (old.revision ?? 0) > (entry.revision ?? 0)) return;
    // A poll can discover a new live session before its first notification.
    // Bind settlement to that row without overwriting a newer in-flight hint.
    if (target === wanted && entry.status === 'running' && entry.meta?.obsyc_run_id === id && entry.revision) {
      target = { day_key: day, session_id: entry.session_id, revision: entry.revision };
    }
    return found === first ? found : { ...found, accounts: first.accounts };
  }

  function poll() {
    if (!inFlight) { mark('island', 'recovery'); void refresh(); }
  }

  // 主动通知后顺延兜底轮询，旧版 Agent 继续按原间隔刷新。
  function notify(commitScope?: string) {
    if (!intervalMs) return;
    // Unscoped hints include clear/delete and multi-account setting changes.
    const invalidateCurrent = !commitScope || scope !== commitScope;
    scope = commitScope;
    clearInterval(timer);
    timer = setInterval(poll, intervalMs);
    void refresh(invalidateCurrent);
  }

  return {
    refresh,
    poll,
    notify(commitScope?: string) {
      // A different run must not starve this window's in-flight read or poll.
      if (commitScope && runId && !commitScope.startsWith(runId + ':')) return;
      // The structured event and its legacy journal hint are delivered as a
      // pair. Never suppress an unrelated scope, clear or settings change.
      if (commitScope && pairedScope === commitScope) {
        pairedScope = undefined;
        return;
      }
      notify(commitScope);
    },
    committed(event: SessionCommit) {
      if (!runId || event?.data?.scene !== 'fish') return;
      const data = event.data;
      if (settled && (data.day_key !== settled.day || (data.reason !== 'finish' && data.reason !== 'catch'))) return;
      if (!accept(event, runId, petitServerDayKey(Date.now(), server))) return;
      // Corrections/finish can update this session but cannot select a different one.
      const shown = target?.session_id ?? runSession(previous?.stats.days[data.day_key]?.sessions, runId)?.session_id;
      if (data.reason !== 'catch' && data.reason !== 'progress' && shown !== data.session_id &&
          !(settled && !shown && data.reason === 'finish')) return;
      target = data;
      clearTimeout(journalTimer);
      pairedScope = `${runId}:${data.account_ref}:${data.day_key}:${data.session_id}`;
      journalTimer = setTimeout(() => { pairedScope = undefined; }, 16);
      notify(pairedScope);
    },
    start(fishingActive: boolean, nextRun: string | null = null) {
      clearTimeout(retry);
      settled = !fishingActive && runId
        ? { day: petitServerDayKey(Date.now(), server), preferred: previous ? preferredKey(previous) : undefined }
        : undefined;
      if (settled) {
        retry = setTimeout(() => { mark('island', 'recovery'); notify(); }, 750);
      } else if (runId !== nextRun) {
        runId = nextRun;
        target = undefined;
        previous = null;
        hint = null;
      }
      intervalMs = fishingActive ? 2000 : 5000;
      notify();
    },
    invalidate() {
      clearTimeout(retry);
      clearTimeout(journalTimer);
      pairedScope = undefined;
      runId = null;
      settled = undefined;
      target = undefined;
      clearInterval(timer);
      intervalMs = 0;
      scope = undefined;
      previous = null;
      generation += 1;
      pending = false;
      hint = null;
    },
  };
}
