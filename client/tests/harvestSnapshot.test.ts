import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { petitServerDayKey } from '@/stores/accountStateStore';
import { EXPLORATION_INSTANCE_ID } from '@/types/exploration';
import { commitCursor, runSession, scheduleSettlement, snapshotRefresh, withReadTimeout, type SessionCommit } from '@/utils/harvestSnapshot';
import { createFishingOverlayLoader } from '@/utils/fishingOverlayLoader';
import { buildFishingScopeSnapshot } from '@/utils/fishingDashboard';
import { loadFishingProfitSettings } from '@/utils/fishingProfit';
import { buildFishingOverlayViewModelForScope, splitRadiantOverlaySpecies } from '@/utils/fishingOverlayStats';
import type { FishingStatsResponse } from '@/utils/fishingStats';

const run = 'run-a';
const day = '2026-12-20';
const start = '2026-12-20T10:00:00+08:00';
const tick = () => vi.advanceTimersByTimeAsync(0);
function commit(revision: number, scene: SessionCommit['data']['scene'] = 'fish', reason: SessionCommit['data']['reason'] = 'catch'): SessionCommit {
  const id = `${scene === 'fish' ? 'coastal' : scene}-0123456789`;
  return {
    v: 1, kind: 'harvest.session_committed', event_id: `${id}:${revision}`,
    occurred_at: new Date().toISOString(), gap: false, run_id: run, instance_id: EXPLORATION_INSTANCE_ID,
    data: { session_id: id, revision, stats: { catches: Math.max(0, revision - 100) }, account_ref: 'acct-a', day_key: day, scene, reason,
      status: reason === 'finish' ? 'completed' : 'running' },
  };
}
function row(revision: number, scene: 'fish' | 'shore' = 'fish') {
  const id = commit(revision, scene).data.session_id;
  return {
    id, session_id: id, meta: { obsyc_run_id: run }, started_at: start, status: 'running',
    revision, catches: revision - 100, duration_secs: 120, gold_rarity_catches: 1,
    new_catches: 1, radiant_catches: 1, purple_catches: 0,
  };
}
function fish(revision: number, key = 'a'): FishingStatsResponse {
  const session = { ...row(revision), mode: 'coastal', casts: 10, escaped: 0, timeouts: 0,
    gold_catches: 1, eats: 0, fish: { 蓝带荷包鱼: revision - 100 } };
  return {
    selected_key: key, accounts: ['a', 'b'].map(key => ({ key, label: key, days_count: 1 })),
    stats: { schema_version: 1, scope: 'fish', account_key: key, days: { [day]: { sessions: [
      session, { ...session, session_id: 'other', meta: { obsyc_run_id: 'run-b' }, catches: 50 },
    ] } } },
  };
}

beforeEach(() => { vi.useFakeTimers(); vi.setSystemTime(new Date(start)); });
afterEach(() => { vi.clearAllTimers(); vi.useRealTimers(); });

describe('committed snapshot recovery', () => {
  it('validates event ownership and detects gaps without advancing on invalid events', () => {
    const accept = commitCursor();
    expect(accept(commit(101), 'other', day)).toBeUndefined();
    expect(accept(commit(101), run, '2026-12-21')).toBeUndefined();
    expect(accept({ ...commit(101), event_id: 'bad' }, run, day)).toBeUndefined();
    expect([101, 102, 102, 104, 103].map(n => accept(commit(n), run, day)))
      .toEqual(['gap', 'next', undefined, 'gap', undefined]);
    const next = commit(1);
    next.data.account_ref = 'acct-b';
    expect(accept(next, run, day)).toBe('next');
  });

  it('replays absolute ledger versions, selects the correct live run and reads 105 after stop', async () => {
    let revision = 101;
    const publish = vi.fn();
    const read = vi.fn(async () => fish(revision));
    const loader = createFishingOverlayLoader(read, publish);
    loader.start(true, run);
    await tick();
    for (const n of [101, 102, 102, 104, 103]) {
      revision = Math.max(n, revision);
      loader.committed(commit(n));
      await tick();
    }
    expect(publish.mock.calls.map(([r]) => r.stats.days[day].sessions[0].revision)).toEqual([101, 102, 104]);
    const model = buildFishingOverlayViewModelForScope(publish.mock.calls.at(-1)![0], 'session', new Date(), run);
    expect(model.totalCatches).toBe(4);
    expect(model.rarityCounts.radiant).toBe(1);
    const dashboard = buildFishingScopeSnapshot({
      scope: 'session', daysMap: fish(104).stats.days, runId: run, todayKey: day, monthKey: day.slice(0, 7),
      knownRarity: {}, fishFilter: 'all', profitSettings: loadFishingProfitSettings(),
    });
    expect(dashboard.catches).toBe(model.totalCatches);
    expect(dashboard.latestSession?.revision).toBe(104);
    expect(dashboard.newCatches).toBe(1);
    expect(model.estimatedRevenue).toBeGreaterThan(0);
    expect(model.estimatedRevenue).toBe(Math.round(Math.max(dashboard.profit.directWeighted, dashboard.profit.soupStrategyWeighted)));
    loader.start(false);
    await tick();
    revision = 105; // no commit or journal notification
    await vi.advanceTimersByTimeAsync(800);
    const [final, owner] = publish.mock.calls.at(-1)!;
    expect(buildFishingOverlayViewModelForScope(final, 'session', new Date(), owner).totalCatches).toBe(5);
    expect(final.stats.days[day].sessions[0]).toMatchObject({
      revision: 105, catches: 5, new_catches: 1, gold_rarity_catches: 1,
    });
    loader.invalidate();
    expect(vi.getTimerCount()).toBe(0);
  });

  it.each(['finish', 'catch'] as const)('immediately reads a late %s after the stop retry', async reason => {
    let ledger = fish(101);
    const publish = vi.fn();
    const read = vi.fn(async () => ledger);
    const loader = createFishingOverlayLoader(read, publish);
    loader.start(true, run);
    await tick();
    loader.start(false);
    await vi.advanceTimersByTimeAsync(1200);
    read.mockClear();
    ledger = fish(102);
    if (reason === 'finish') ledger.stats.days[day].sessions![0].status = 'completed';
    loader.committed({ ...commit(102, 'fish', reason), run_id: 'other' });
    expect(read).not.toHaveBeenCalled();
    loader.committed(commit(102, 'fish', reason));
    await tick();
    expect(read).toHaveBeenCalledTimes(1);
    expect(publish).toHaveBeenLastCalledWith(ledger, run);
    loader.invalidate();
  });

  it.each([false, true])('preserves today but not the previous session before first cast (multi=%s)', async multi => {
    const ledger = fish(104, multi ? 'a' : 'default');
    ledger.multi_account_enabled = multi;
    if (multi) ledger.accounts = ledger.accounts.slice(0, 1);
    ledger.stats.days[day].summary = { catches: 4, casts: 7 };
    const publish = vi.fn();
    const loader = createFishingOverlayLoader(async () => ledger, publish);
    loader.start(true, 'new-run');
    await tick();
    const [response, owner] = publish.mock.calls[0];
    expect(buildFishingOverlayViewModelForScope(response, 'session', new Date(), owner).totalCatches).toBe(0);
    expect(buildFishingOverlayViewModelForScope(response, 'today', new Date(), owner).totalCatches).toBe(4);
    loader.invalidate();
  });

  it.each(['day', 'account'])('releases an idle run on a %s change', async change => {
    let preferred = 'a';
    const publish = vi.fn();
    const loader = createFishingOverlayLoader(async key => {
      const ledger = fish(101, key ?? 'a');
      ledger.accounts.find(a => a.key === preferred)!.updated_at = start;
      return ledger;
    }, publish);
    loader.start(true, run);
    await tick();
    loader.start(false);
    await vi.advanceTimersByTimeAsync(1000);
    if (change === 'day') vi.setSystemTime(new Date('2026-12-21T06:00:01+08:00'));
    else preferred = 'b';
    await loader.refresh();
    const [response, owner] = publish.mock.calls.at(-1)!;
    expect(owner).toBeUndefined();
    expect(response.selected_key).toBe(preferred);
    loader.invalidate();
  });

  it('uses one valuation for the retained radiant row, the batch and its dashboard', () => {
    const ledger = fish(104);
    const entry = ledger.stats.days[day].sessions![0];
    entry.radiant_fish = { 蓝带荷包鱼: 1 };
    const vm = buildFishingOverlayViewModelForScope(ledger, 'session', new Date(), run);
    const split = splitRadiantOverlaySpecies(vm.species);
    expect(split.find(item => item.isRadiant)?.estimatedRevenue).toBe(0);
    expect(split.find(item => !item.isRadiant)?.estimatedRevenue).toBe(vm.estimatedRevenue);
  });

  it('merges paired notifications and recovers a same-run switch when its commit was lost', async () => {
    const initial = fish(101);
    const read = vi.fn(async () => initial);
    const publish = vi.fn();
    const loader = createFishingOverlayLoader(read, publish);
    loader.start(true, run);
    await tick();
    loader.committed(commit(101));
    loader.notify(`${run}:acct-a:${day}:${commit(101).data.session_id}`);
    await vi.advanceTimersByTimeAsync(20);
    expect(read).toHaveBeenCalledTimes(2);
    const next = fish(101, 'b');
    next.stats.days[day].sessions![0].session_id = 'coastal-switched';
    const closed = fish(102);
    closed.stats.days[day].sessions![0].status = 'completed';
    read.mockResolvedValueOnce(closed).mockResolvedValueOnce(next);
    await loader.refresh();
    expect(publish.mock.calls.at(-1)![0].selected_key).toBe('b');
    loader.invalidate();
  });

  it.each([false, true])('keeps the recovered account through settlement (finish=%s)', async finish => {
    const switched = 'coastal-1234567890';
    let phase: 'initial' | 'switched' | 'stopped' = 'initial';
    const publish = vi.fn();
    const loader = createFishingOverlayLoader(async key => {
      const ledger = fish(key === 'b' ? (phase === 'stopped' ? 104 : 103) : 101, key ?? 'a');
      const entry = ledger.stats.days[day].sessions![0];
      if (key === 'b') entry.session_id = switched;
      if (phase === 'stopped' || (phase === 'switched' && key !== 'b')) entry.status = 'completed';
      ledger.accounts.find(a => a.key === (phase === 'initial' ? 'a' : 'b'))!.updated_at = start;
      return ledger;
    }, publish);
    loader.start(true, run);
    await tick();
    loader.committed(commit(101));
    await tick();
    phase = 'switched'; // No notification for the first catch on B.
    await vi.advanceTimersByTimeAsync(2000);
    expect(publish.mock.calls.at(-1)![0].selected_key).toBe('b');
    phase = 'stopped';
    loader.start(false);
    await tick();
    if (finish) {
      const event = commit(104, 'fish', 'finish');
      event.event_id = `${switched}:104`;
      event.data.session_id = switched;
      event.data.account_ref = 'acct-b';
      loader.committed(event);
      loader.notify(`${run}:acct-b:${day}:${switched}`);
    }
    await vi.advanceTimersByTimeAsync(5100);
    expect(publish.mock.calls.map(([res]) => res.selected_key)).toEqual(['a', 'b', 'b']);
    expect(publish.mock.calls.at(-1)![0].stats.days[day].sessions[0]).toMatchObject({
      session_id: switched, revision: 104, status: 'completed',
    });
    loader.invalidate();
  });

  it('ignores another run’s paired hint without reading or delaying polling', async () => {
    const read = vi.fn(async () => fish(101));
    const loader = createFishingOverlayLoader(read, vi.fn());
    loader.start(true, run);
    await tick();
    await vi.advanceTimersByTimeAsync(1500);
    loader.notify('run-b:acct-b:2026-12-20:coastal-other');
    expect(read).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(500);
    expect(read).toHaveBeenCalledTimes(2);
    loader.invalidate();
  });

  it('selects another account by run, never by a corrected older timestamp; clears on day change', async () => {
    const publish = vi.fn();
    const loader = createFishingOverlayLoader(async key => {
      const response = fish(101, key ?? 'a');
      if (key !== 'b') response.stats.days[day].sessions!.shift();
      return response;
    }, publish);
    loader.start(true, run);
    await tick();
    expect(publish.mock.calls[0][0].selected_key).toBe('b');
    vi.setSystemTime(new Date('2026-12-21T06:00:01+08:00'));
    await loader.refresh();
    expect(publish.mock.calls.at(-1)![0].stats.days).toEqual({});
    expect(runSession([{ session_id: 'old', status: 'running' }], run)?.session_id).toBe('old');
    loader.invalidate();
  });

  it('bounds silent stop reads, merges events and cancels retries on restart', async () => {
    let resolve!: () => void;
    const read = vi.fn(async () => {}).mockReturnValueOnce(new Promise<void>(done => { resolve = done; }));
    const queue = snapshotRefresh(read);
    void queue.refresh();
    const cancel = scheduleSettlement(queue.refresh);
    queue.poll(); void queue.refresh(); void queue.refresh();
    expect(read).toHaveBeenCalledTimes(1);
    resolve();
    await tick();
    expect(read).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(301);
    cancel();
    await vi.advanceTimersByTimeAsync(5000);
    expect(read).toHaveBeenCalledTimes(3);
    queue.dispose();
    const timed = expect(withReadTimeout(new Promise(() => {}))).rejects.toThrow('timed out');
    await vi.advanceTimersByTimeAsync(3000);
    await timed;
    expect(petitServerDayKey()).toBe(day);
  });
});
