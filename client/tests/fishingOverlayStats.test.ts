import { describe, expect, it } from 'vitest';
import type { FishingStatsResponse } from '@/components/FishingReportPanel';
import {
  buildFishingOverlayViewModel,
  ESTIMATED_PRICE_FACTOR,
  lookupFishHandbookPrice,
} from '@/utils/fishingOverlayStats';

describe('fishingOverlayStats', () => {
  it('shows the running six-pond session separately from a larger pond total', () => {
    const now = new Date('2026-12-10T11:58:00+08:00');
    const today = {
      summary: { by_mode: {
        inland_lake: { catches: 30, duration_secs: 600 },
        six_ponds: { catches: 5, duration_secs: 60 },
      } },
      sessions: [{ mode: 'six_ponds', status: 'running', started_at: now.toISOString() }],
    };
    const stats = { stats: { days: { '2026-12-10': today } } } as FishingStatsResponse;
    const outcome = buildFishingOverlayViewModel(stats, now);
    expect(outcome.primaryMode).toBe('six_ponds');
    expect(outcome.primaryModeCatches).toBe(5);
    expect(outcome.primaryModeCph).toBe(300);
  });

  it('looks up fish prices from creatures handbook with OCR/traditional normalization', () => {
    const direct = lookupFishHandbookPrice('蓝带荷包鱼');
    expect(direct).toBeGreaterThan(0);
    // 繁体/别名归一化匹配
    expect(lookupFishHandbookPrice('荷包魚')).toBe(direct);
    expect(lookupFishHandbookPrice('红杉鱼')).toBe(lookupFishHandbookPrice('红衫鱼'));
  });

  it('computes today KPIs, hourly efficiency, revenue estimate, rarity split and last catch', () => {
    const now = new Date('2026-12-10T11:58:00+08:00');
    const mock: FishingStatsResponse = {
      selected_key: 'default',
      accounts: [{ key: 'default', label: '默认记录', days_count: 1 }],
      stats: {
        schema_version: 1,
        scope: 'fishing_stats',
        account_key: 'default',
        days: {
          '2026-12-10': {
            summary: {
              sessions: 2,
              casts: 121,
              catches: 121,
              gold_rarity_catches: 1,
              purple_catches: 21,
              radiant_catches: 1,
              escaped: 0,
              timeouts: 0,
              duration_secs: 4200,
              by_mode: {
                coastal: {
                  sessions: 2,
                  completed: 1,
                  casts: 121,
                  catches: 121,
                  gold_catches: 1,
                  purple_catches: 21,
                  gold_rarity_catches: 1,
                  radiant_catches: 1,
                  new_catches: 0,
                  unidentified_catches: 0,
                  eats: 3,
                  escaped: 0,
                  timeouts: 0,
                  duration_secs: 4200,
                },
              },
            },
            fish: {
              彩虹仙女龙鱼: 1,
              蓝唐王鱼: 5,
              蓝带荷包鱼: 14,
            },
            fish_rarity: {
              彩虹仙女龙鱼: 'gold',
              蓝唐王鱼: 'purple',
            },
            radiant_fish: {
              彩虹仙女龙鱼: 1,
            },
            hourly: {
              '10': { catches: 29, active_secs: 760 },
              '11': { catches: 92, active_secs: 3440 },
            },
            last_catch: {
              time: '2026-12-10T11:57:49+08:00',
              name: '蓝带荷包鱼',
              rarity: 'normal',
              radiant: false,
              cast_no: 98,
            },
            sessions: [
              {
                id: '2026-12-10-coastal-1',
                session_id: 'coastal-1',
                mode: 'coastal',
                started_at: '2026-12-10T10:45:00+08:00',
                updated_at: '2026-12-10T11:57:49+08:00',
                duration_secs: 4200,
                status: 'running',
                casts: 121,
                catches: 121,
                gold_catches: 1,
                new_catches: 0,
                eats: 3,
                escaped: 0,
                timeouts: 0,
              },
            ],
          },
        },
      },
    };

    const vm = buildFishingOverlayViewModel(mock, now);
    expect(vm.dayKey).toBe('2026-12-10');
    expect(vm.isLiveSession).toBe(true);
    expect(vm.totalCatches).toBe(121);
    expect(vm.catchRatePct).toBe(100);
    expect(vm.primaryMode).toBe('coastal');
    expect(vm.primaryModeCph).toBeCloseTo(103.7, 1);

    expect(vm.prevHour?.rangeLabel).toBe('10:00-11:00');
    expect(vm.prevHour?.catches).toBe(29);
    expect(vm.curHour?.rangeLabel).toBe('11:00-12:00');
    expect(vm.curHour?.catches).toBe(92);
    expect(vm.hourlySlots.map((s) => s.hourKey)).toEqual(['10', '11']);

    // 排序：金 -> 紫 -> 普通
    expect(vm.species[0].name).toBe('彩虹仙女龙鱼');
    expect(vm.species[0].rarity).toBe('gold');
    expect(vm.species[0].radiantCount).toBe(1);
    expect(vm.species[1].name).toBe('蓝唐王鱼');
    expect(vm.species[2].name).toBe('蓝带荷包鱼');

    const bluePrice = lookupFishHandbookPrice('蓝带荷包鱼')!;
    expect(vm.species[2].estimatedRevenue).toBe(Math.round(bluePrice * ESTIMATED_PRICE_FACTOR * 14));
    expect(vm.hasAnyPricedFish).toBe(true);
    expect(vm.estimatedRevenue).toBeGreaterThan(0);

    expect(vm.lastCatch).toEqual({
      timeLabel: '11:57:49',
      name: '蓝带荷包鱼',
      rarity: 'normal',
      radiant: false,
      castNo: 98,
    });
  });

  it('synthesizes approximate hourly slots for legacy sessions without hourly buckets', () => {
    const now = new Date('2026-12-10T11:30:00+08:00');
    const legacy: FishingStatsResponse = {
      selected_key: 'default',
      accounts: [],
      stats: {
        schema_version: 1,
        scope: 'fishing_stats',
        account_key: 'default',
        days: {
          '2026-12-10': {
            summary: { sessions: 1, casts: 60, catches: 60, duration_secs: 3600 },
            fish: { 沙丁鱼: 60 },
            sessions: [
              {
                id: 's1',
                session_id: 's1',
                mode: 'coastal',
                started_at: '2026-12-10T10:30:00+08:00',
                ended_at: '2026-12-10T11:30:00+08:00',
                duration_secs: 3600,
                status: 'completed',
                casts: 60,
                catches: 60,
                gold_catches: 0,
                new_catches: 0,
                eats: 0,
                escaped: 0,
                timeouts: 0,
                fish: { 沙丁鱼: 60 },
              },
            ],
          },
        },
      },
    };

    const vm = buildFishingOverlayViewModel(legacy, now);
    expect(vm.hourlySlots.length).toBe(2);
    expect(vm.hourlySlots[0].catches).toBe(30);
    expect(vm.hourlySlots[1].catches).toBe(30);
    expect(vm.lastCatch?.name).toBe('沙丁鱼');
  });

  it('preserves the host\'s status for a live session older than a completed session', () => {
    const now = new Date('2026-12-10T14:00:00+08:00');
    const mock: FishingStatsResponse = {
      selected_key: 'default',
      accounts: [],
      stats: {
        schema_version: 1,
        scope: 'fishing_stats',
        account_key: 'default',
        days: {
          '2026-12-10': {
            summary: { sessions: 2, casts: 40, catches: 38, duration_secs: 1800 },
            fish: { 沙丁鱼: 38 },
            sessions: [
              {
                id: 's-ongoing',
                session_id: 's-ongoing',
                mode: 'spot',
                started_at: '2026-12-10T09:00:00+08:00',
                updated_at: '2026-12-10T09:15:00+08:00',
                ended_at: null,
                duration_secs: 900,
                status: 'running',
                casts: 20,
                catches: 18,
                gold_catches: 0,
                new_catches: 0,
                eats: 0,
                escaped: 2,
                timeouts: 0,
              },
              {
                id: 's-done',
                session_id: 's-done',
                mode: 'coastal',
                started_at: '2026-12-10T11:00:00+08:00',
                ended_at: '2026-12-10T11:15:00+08:00',
                duration_secs: 900,
                status: 'completed',
                casts: 20,
                catches: 20,
                gold_catches: 0,
                new_catches: 0,
                eats: 0,
                escaped: 0,
                timeouts: 0,
              },
            ],
          },
        },
      },
    };

    const vm = buildFishingOverlayViewModel(mock, now);
    expect(vm.isLiveSession).toBe(true);
    mock.stats.days['2026-12-10'].sessions![0].status = 'interrupted';
    expect(buildFishingOverlayViewModel(mock, now).isLiveSession).toBe(false);
  });
});

it('changes the active ledger at 06:00 on the selected game server', () => {
  const before = new Date('2026-12-20T10:59:59Z');
  expect(buildFishingOverlayViewModel(null, before, 'us').dayKey).toBe('2026-12-19');
  expect(buildFishingOverlayViewModel(null, before, 'eu').dayKey).toBe('2026-12-20');
  expect(buildFishingOverlayViewModel(null, new Date('2026-12-20T11:00:00Z'), 'us').dayKey).toBe('2026-12-20');
});
