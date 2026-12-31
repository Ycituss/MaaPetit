import zhCN from '@/i18n/locales/zh-CN';
import { describe, expect, it } from 'vitest';
import { compareStrategies, sessionStrategies, strategyScopes } from '@/utils/fishingStrategy';
import type { FishingStatsResponse } from '@/utils/fishingStats';

function sample(route = 'white_line', cast = 'flick_cast', catches = 8, casts = 10, duration = 300) {
  return {
    mode: 'inland_lake', status: 'completed', casts, catches, duration_secs: duration,
    meta: { target_quality: 'all', patrol_strategy: route, cast_strategy: cast },
    app_version: '0.3.0',
  };
}

function scopes(...sessions: ReturnType<typeof sample>[]) {
  return strategyScopes({ stats: { days: { '2026-01-01': { sessions } } } } as FishingStatsResponse);
}
const pond = (...sessions: ReturnType<typeof sample>[]) => scopes(...sessions).get('鱼塘 · 全部鱼影')!;

describe('island strategy comparisons', () => {
  it('keeps historical six-pond routes in their original mode and new sessions separate', () => {
    const legacy = sample('six_ponds');
    const current = { ...sample('six_ponds'), mode: 'six_ponds' };
    const grouped = scopes(legacy, current);
    expect(grouped.get('鱼塘 · 全部鱼影')?.samples).toHaveLength(1);
    const six = grouped.get('双排六池 · 全部鱼影')!;
    expect(six.samples).toHaveLength(1);
    expect(compareStrategies(six, 'speed').pair[0].name).toBe('双排六池塘 × 直推快瞄');
    expect(sessionStrategies(current.mode, current.meta)).toContainEqual(
      expect.objectContaining({ field: 'route', key: 'six_ponds' }),
    );
    expect(zhCN.stats.fishing.modes.six_ponds.shortLabel).toBe('双排六池');
  });

  it('keeps fish targets and venues separate and ignores running or short sessions', () => {
    const gold = sample();
    gold.meta.target_quality = 'gold_only';
    const data = scopes(gold, sample(), { ...sample(), mode: 'coastal' },
      { ...sample(), status: 'running' }, sample(undefined, undefined, 1, 1, 29),
      { ...sample(), mode: 'assist' }, sample('unknown', 'constructor'));
    expect(data.size).toBe(3);
    expect(data.get('鱼塘 · 全部鱼影')?.samples).toHaveLength(1);
    const sea = compareStrategies(data.get('海岸 · 全部鱼影')!, 'speed');
    expect(sea.route).toEqual([]);
    expect(sea.pair).toEqual(sea.cast);
  });

  it('weights by duration and casts including stopped sessions with zero fish', () => {
    const result = compareStrategies(pond(sample(), {
      ...sample('white_line', 'flick_cast', 0, 30, 900), status: 'stopped',
    }), 'speed');
    expect(result.overall).toMatchObject({ speed: 24, rate: 20, count: 2 });
    expect(result.version[0].speed).toBe(24);
    expect(result.winner).toBeNull();
  });

  it('changes the recommendation by goal and excludes a one-session outlier', () => {
    const a = sample();
    const b = sample('inner_bank', 'adaptive_flick', 10, 20);
    const group = pond(a, a, b, b, sample('water_edge', 'center_recheck', 20, 20));
    expect(compareStrategies(group, 'speed').winner?.name).toBe('分段环塘内岸 × 甩狙 2.0');
    expect(compareStrategies(group, 'rate').winner?.name).toBe('白线寻路 × 直推快瞄');
    expect(compareStrategies(group, 'speed').pair).toHaveLength(3);
  });

  it('does not invent pairings, break ties or recommend insufficient samples', () => {
    const a = sample();
    const b = sample('white_line_legacy', 'independent_reticle');
    const result = compareStrategies(pond(a, a, b, b, sample('', 'center_recheck')), 'speed');
    expect(result.pair).toHaveLength(2);
    expect(result.cast).toHaveLength(3);
    expect(result.winner).toBeNull();
    for (const weak of [sample('water_edge', 'adaptive_flick', 3, 5),
      sample('water_edge', 'adaptive_flick', 10, 10, 299)]) {
      expect(compareStrategies(pond(a, a, weak, weak), 'speed').winner).toBeNull();
    }
    expect(strategyScopes(null).size).toBe(0);
  });

  it('recognizes predictive_flick for pond A/B comparison against flick_cast', () => {
    const pred = sample('white_line', 'predictive_flick', 14, 15, 300);
    const base = sample('white_line', 'flick_cast', 10, 15, 300);
    const result = compareStrategies(pond(pred, pred, base, base), 'speed');
    expect(result.winner?.name).toBe('白线寻路 × 预判快瞄');
    expect(result.cast.map((row) => row.name)).toEqual(['预判快瞄', '直推快瞄']);
  });
});

it('keeps effective route, cast, target and model fallback for the recorded pond run', () => {
  const fields = sessionStrategies('inland_lake', {
    target_quality: 'gold_only', patrol_strategy: 'inner_bank',
    cast_strategy: 'predictive_flick', line_model: 'v4_fallback_v7',
  });
  expect(fields.map(x => x.key)).toEqual(['gold_only', 'inner_bank', 'predictive_flick', 'v4_fallback_v7']);
  expect(fields[3].model).toBe('v4 → v7');
});

it('never infers historical settings or exposes pond options at sea', () => {
  expect(sessionStrategies('coastal', { target_quality: 'constructor' }).map(x => x.key))
    .toEqual(['missing', 'missing']);
  expect(sessionStrategies('assist')).toEqual([]);
  expect(sessionStrategies('inland_lake').every(x => x.key === 'missing')).toBe(true);
});

it('labels saved six-pond routes without guessing unknown routes', () => {
  const run = sample('six_ponds', 'predictive_flick');
  const route = sessionStrategies(run.mode, run.meta).find(x => x.field === 'route');
  expect(route?.key).toBe('six_ponds');
  expect(zhCN.stats.fishing.panel.sessions.six_ponds).toBe('双排六池塘');
  expect(compareStrategies(pond(run), 'speed').route[0].name).toBe('双排六池塘');
  expect(sessionStrategies(run.mode, { patrol_strategy: 'unknown' })
    .find(x => x.field === 'route')?.key).toBe('missing');
});
