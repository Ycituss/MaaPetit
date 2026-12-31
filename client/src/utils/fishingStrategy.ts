import { extractComparableSessions, formatAppVersionTag, type ComparableFishingSession } from './fishingComparison';
import { calcCatchesPerHour, calculateCatchRatePct, type FishingStatsResponse } from './fishingStats';

const routes = {
  white_line: '白线寻路',
  white_line_legacy: '白线寻路（旧版）',
  water_edge: '水岸寻路（白线保底）',
  inner_bank: '分段环塘内岸',
  six_ponds: '双排六池塘',
};
const casts = {
  predictive_flick: '预判快瞄',
  flick_cast: '直推快瞄',
  adaptive_flick: '甩狙 2.0',
  center_recheck: '落点复核微调',
  independent_reticle: '独立标定瞄准',
};
const targets = { all: '全部鱼影', gold_priority: '金边优先', gold_only: '仅金边' };

function label(labels: Record<string, string>, key: unknown) {
  return typeof key === 'string' && Object.prototype.hasOwnProperty.call(labels, key)
    ? labels[key] : '';
}

type Sample = ComparableFishingSession & { route: string; cast: string };
export type Goal = 'speed' | 'rate';

export function strategyScopes(stats: FishingStatsResponse | null) {
  const scopes = new Map<string, { pond: boolean; samples: Sample[] }>();
  for (const s of extractComparableSessions(stats)) {
    const pond = s.mode === 'inland_lake' || s.mode === 'six_ponds';
    if (!pond && s.mode !== 'coastal') continue;
    if (s.status === 'running' || !(s.durationSecs >= 30 && s.casts > 0)) continue;
    const target = label(targets, s.meta?.target_quality);
    const route = pond ? label(routes, s.meta?.patrol_strategy) : '';
    const cast = label(casts, s.meta?.cast_strategy);
    if (!target || (!route && !cast)) continue;
    const scene = s.mode === 'six_ponds' ? '双排六池' : pond ? '鱼塘' : '海岸';
    const key = scene + ' · ' + target;
    const scope = scopes.get(key) ?? { pond, samples: [] };
    scope.samples.push({ ...s, route, cast });
    scopes.set(key, scope);
  }
  return scopes;
}

export const minimum = { sessions: 2, casts: 20, seconds: 600 };

function totals(name: string, samples: Sample[]) {
  let seconds = 0, attempts = 0, caught = 0, failed = 0;
  for (const s of samples) {
    seconds += s.durationSecs;
    attempts += s.casts;
    caught += s.catches;
    failed += s.failures;
  }
  return {
    name, seconds, attempts, caught, count: samples.length,
    speed: calcCatchesPerHour(caught, seconds),
    rate: calculateCatchRatePct(caught, attempts, 1),
    failure: calculateCatchRatePct(failed, attempts, 1),
    ready: samples.length >= minimum.sessions && attempts >= minimum.casts && seconds >= minimum.seconds,
  };
}

export type StrategyRow = ReturnType<typeof totals>;

export function strategyGroups(scope: { pond: boolean; samples: Sample[] }, goal: Goal) {
  const { pond, samples } = scope;
  function rank(key: (s: Sample) => string) {
    const groups = new Map<string, Sample[]>();
    for (const s of samples) {
      const name = key(s);
      if (!name) continue;
      const group = groups.get(name);
      if (group) group.push(s);
      else groups.set(name, [s]);
    }
    return Array.from(groups, ([name, group]) => totals(name, group))
      .sort((a, b) => b[goal] - a[goal]);
  }

  const route = rank(s => s.route);
  const cast = rank(s => s.cast);
  // Only rank observed pairs. Independent winners can be an untested combination.
  const pair = pond ? rank(s => s.route && s.cast && s.route + ' × ' + s.cast) : cast;
  const version = rank(s => formatAppVersionTag(s.appVersion));
  const best = samples.reduce((a, b) => {
    const metric = (s: Sample) => goal === 'speed' ? s.cph : s.catchRatePct;
    return metric(b) > metric(a) ? b : a;
  });
  return {
    route, cast, pair, version,
    overall: totals('全部', samples),
    session: totals(best.compactLabel + ' · ' + [best.route, best.cast].filter(Boolean).join(' × '), [best]),
  };
}

export function compareStrategies(scope: { pond: boolean; samples: Sample[] }, goal: Goal) {
  const groups = strategyGroups(scope, goal);
  const { pair } = groups;
  const eligible = pair.filter(row => row.ready);
  const [first, second] = eligible;
  const winner = second && first[goal] > second[goal] ? first : null;
  return { ...groups, winner, eligible };
}

const models = { v4: 'v4', v6: 'v6', v7: 'v7', cv: 'CV', v4_fallback_v7: 'v4 → v7', v6_fallback_v7: 'v6 → v7' };

export function sessionStrategies(mode: string, meta?: Record<string, unknown>) {
  if (mode !== 'inland_lake' && mode !== 'six_ponds' && mode !== 'coastal') return [];
  const fields = [
    ['target', meta?.target_quality, targets],
    ['route', meta?.patrol_strategy, routes],
    ['cast', meta?.cast_strategy, casts],
    ['model', meta?.line_model, models],
  ] as const;
  return fields.flatMap(([field, value, labels]) => {
    if (mode === 'coastal' && (field === 'route' || field === 'model')) return [];
    const known = label(labels, value);
    return [{ field, key: known ? String(value) : 'missing', model: field === 'model' ? known : '' }];
  });
}
