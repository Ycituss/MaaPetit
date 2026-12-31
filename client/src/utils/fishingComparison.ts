import { toServerDate, type GameServer } from '@/types/config';
import type {
  FishingMode,
  FishingSessionEntry,
  FishingStatsResponse,
} from '@/utils/fishingStats';
import { isFishingMode, calcCatchesPerHour, calculateCatchRatePct, isHourlyCatchSample } from '@/utils/fishingStats';
import { getFishRarity } from '@/utils/fishRarity';
import {
  ESTIMATED_PRICE_FACTOR,
  lookupFishHandbookPrice,
} from '@/utils/fishingOverlayStats';

export const LEGACY_VERSION_KEY = '__legacy__';

export function normalizeAppVersionTag(raw?: string | null): string | null {
  if (typeof raw !== 'string') return null;
  let cleaned = raw.trim();
  if (cleaned.length >= 2 && (cleaned[0] === 'v' || cleaned[0] === 'V') && /\d/.test(cleaned[1])) {
    cleaned = cleaned.slice(1);
  }
  cleaned = cleaned.slice(0, 32).trim();
  return cleaned || null;
}

export function formatAppVersionTag(version?: string | null): string {
  const normalized = normalizeAppVersionTag(version);
  return normalized ? `v${normalized}` : '';
}

interface ParsedSemver {
  major: number;
  minor: number;
  patch: number;
  prerelease: Array<number | string>;
}

function parseSemver(version: string): ParsedSemver | null {
  const match = version.match(/^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?/);
  if (!match) return null;
  const prerelease = match[4]
    ? match[4].split('.').map((part) => (/^\d+$/.test(part) ? Number(part) : part))
    : [];
  return {
    major: Number(match[1]),
    minor: Number(match[2]),
    patch: Number(match[3]),
    prerelease,
  };
}

/**
 * Semantic version descending comparator:
 * - Newer version comes first (`0.2.6-beta.10` before `0.2.6-beta.8`).
 * - Stable release sorts ahead of its prereleases (`0.2.6` before `0.2.6-beta.8`).
 * - Legacy (`__legacy__`) always sorts last.
 */
export function compareAppVersionDesc(a: string, b: string): number {
  if (a === b) return 0;
  if (a === LEGACY_VERSION_KEY) return 1;
  if (b === LEGACY_VERSION_KEY) return -1;

  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (pa && pb) {
    if (pa.major !== pb.major) return pb.major - pa.major;
    if (pa.minor !== pb.minor) return pb.minor - pa.minor;
    if (pa.patch !== pb.patch) return pb.patch - pa.patch;
    // Stable (no prerelease) is newer than prerelease.
    if (pa.prerelease.length === 0 && pb.prerelease.length > 0) return -1;
    if (pa.prerelease.length > 0 && pb.prerelease.length === 0) return 1;
    const len = Math.max(pa.prerelease.length, pb.prerelease.length);
    for (let i = 0; i < len; i += 1) {
      const ia = pa.prerelease[i];
      const ib = pb.prerelease[i];
      if (ia === undefined) return 1;
      if (ib === undefined) return -1;
      if (typeof ia === 'number' && typeof ib === 'number') {
        if (ia !== ib) return ib - ia;
      } else {
        const cmp = String(ib).localeCompare(String(ia), 'en');
        if (cmp !== 0) return cmp;
      }
    }
    return 0;
  }
  return b.localeCompare(a, 'en', { numeric: true });
}

function normalizeFishingMode(raw: string): FishingMode {
  return isFishingMode(raw) ? raw : 'spot';
}

function formatSessionStamp(startedAt: string, dayKey: string, server?: GameServer): {
  startedMs: number;
  dateShort: string;
  timeShort: string;
  compactLabel: string;
} {
  const parsedMs = Date.parse(startedAt);
  const dayParts = dayKey.split('-');
  const fallbackDate =
    dayParts.length === 3 ? `${dayParts[1]}-${dayParts[2]}` : dayKey.slice(5, 10) || dayKey;

  if (Number.isFinite(parsedMs)) {
    const dt = toServerDate(parsedMs, server);
    const mm = String(dt.getUTCMonth() + 1).padStart(2, '0');
    const dd = String(dt.getUTCDate()).padStart(2, '0');
    const hh = String(dt.getUTCHours()).padStart(2, '0');
    const min = String(dt.getUTCMinutes()).padStart(2, '0');
    const dateShort = `${mm}-${dd}`;
    const timeShort = `${hh}:${min}`;
    return {
      startedMs: parsedMs,
      dateShort,
      timeShort,
      compactLabel: `${dateShort} ${timeShort}`,
    };
  }

  const timeMatch = startedAt.match(/(\d{2}:\d{2})/);
  const timeShort = timeMatch ? timeMatch[1] : '--:--';
  return {
    startedMs: 0,
    dateShort: fallbackDate,
    timeShort,
    compactLabel: `${fallbackDate} ${timeShort}`,
  };
}

function estimateSessionRevenue(session: FishingSessionEntry): number {
  let total = 0;
  for (const [name, count] of Object.entries(session.fish ?? {})) {
    if (!count || count <= 0) continue;
    const price = lookupFishHandbookPrice(name);
    if (price !== null) {
      total += Math.round(price * ESTIMATED_PRICE_FACTOR * count);
    }
  }
  return total;
}

function computeSessionRarityCounts(
  session: FishingSessionEntry,
  dayRarityMap?: Record<string, string>,
): { gold: number; purple: number; radiant: number } {
  let namedGold = 0;
  let namedPurple = 0;
  const rarityHint = dayRarityMap
    ? { ...dayRarityMap, ...(session.fish_rarity ?? {}) }
    : (session.fish_rarity ?? {});
  for (const [name, qty] of Object.entries(session.fish ?? {})) {
    if (!qty || qty <= 0) continue;
    const rarity = getFishRarity(name, rarityHint[name]);
    if (rarity === 'gold') namedGold += qty;
    else if (rarity === 'purple') namedPurple += qty;
  }
  const radiantMapTotal = Object.values(session.radiant_fish ?? {}).reduce(
    (sum, n) => sum + Math.max(0, Number(n) || 0),
    0,
  );
  return {
    gold: Math.max(namedGold, Math.max(0, session.gold_rarity_catches ?? 0)),
    purple: Math.max(namedPurple, Math.max(0, session.purple_catches ?? 0)),
    radiant: Math.max(radiantMapTotal, Math.max(0, session.radiant_catches ?? 0)),
  };
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

export function calcPctDelta(current: number, baseline: number): number | null {
  if (!Number.isFinite(current) || !Number.isFinite(baseline) || baseline <= 0) return null;
  return round1(((current - baseline) / baseline) * 100);
}

export interface ComparableFishingSession {
  meta?: FishingSessionEntry['meta'];
  id: string;
  sessionId: string;
  dayKey: string;
  mode: FishingMode;
  status: string;
  startedAt: string;
  startedMs: number;
  dateShort: string;
  timeShort: string;
  compactLabel: string;
  durationSecs: number;
  casts: number;
  catches: number;
  escaped: number;
  timeouts: number;
  failures: number;
  cph: number;
  catchRatePct: number;
  failRatePct: number;
  estimatedRevenue: number;
  revenuePerHour: number;
  goldCount: number;
  purpleCount: number;
  radiantCount: number;
  appVersion: string | null;
  deltaCphPct: number | null;
  isBestCph: boolean;
}

export interface ExtractComparableSessionsOptions {
  modeFilter?: 'all' | FishingMode;
  limit?: number;
}

export function extractComparableSessions(
  response: FishingStatsResponse | null,
  options: ExtractComparableSessionsOptions = {},
  server?: GameServer,
): ComparableFishingSession[] {
  const days = response?.stats?.days;
  if (!days) return [];

  const modeFilter = options.modeFilter ?? 'all';
  const rawList: ComparableFishingSession[] = [];

  for (const [dayKey, dayDoc] of Object.entries(days)) {
    const sessions = dayDoc?.sessions ?? [];
    for (let i = 0; i < sessions.length; i += 1) {
      const s = sessions[i];
      if (!s) continue;
      const casts = Math.max(0, s.casts ?? 0);
      const catches = Math.max(0, s.catches ?? 0);
      if (casts <= 0 && catches <= 0) continue;

      const mode = normalizeFishingMode(String(s.mode || 'spot'));
      if (modeFilter !== 'all' && mode !== modeFilter) continue;

      const durationSecs = Math.max(0, s.duration_secs ?? 0);
      const escaped = Math.max(0, s.escaped ?? 0);
      const timeouts = Math.max(0, s.timeouts ?? 0);
      const failures = escaped + timeouts;
      const cph = calcCatchesPerHour(catches, durationSecs);
      const catchRatePct = calculateCatchRatePct(catches, casts, 1);
      const failRatePct = casts > 0 ? Math.min(100, round1((failures / casts) * 100)) : 0;
      const estimatedRevenue = estimateSessionRevenue(s);
      const revenuePerHour =
        durationSecs >= 30 && estimatedRevenue > 0
          ? Math.round(estimatedRevenue / (durationSecs / 3600))
          : 0;
      const rarity = computeSessionRarityCounts(s, dayDoc?.fish_rarity);
      const stamp = formatSessionStamp(s.started_at || '', dayKey, server);
      const appVersion = normalizeAppVersionTag(s.app_version);

      rawList.push({
        meta: s.meta,
        id: s.id || `${dayKey}-${s.session_id || i}`,
        sessionId: s.session_id || `${dayKey}-${i}`,
        dayKey,
        mode,
        status: s.status || 'completed',
        startedAt: s.started_at || '',
        startedMs: stamp.startedMs,
        dateShort: stamp.dateShort,
        timeShort: stamp.timeShort,
        compactLabel: stamp.compactLabel,
        durationSecs,
        casts,
        catches,
        escaped,
        timeouts,
        failures,
        cph,
        catchRatePct,
        failRatePct,
        estimatedRevenue,
        revenuePerHour,
        goldCount: rarity.gold,
        purpleCount: rarity.purple,
        radiantCount: rarity.radiant,
        appVersion,
        deltaCphPct: null,
        isBestCph: false,
      });
    }
  }

  rawList.sort((a, b) => {
    if (b.startedMs !== a.startedMs) return b.startedMs - a.startedMs;
    if (b.dayKey !== a.dayKey) return b.dayKey.localeCompare(a.dayKey);
    return b.id.localeCompare(a.id);
  });

  const sliced =
    typeof options.limit === 'number' && options.limit > 0
      ? rawList.slice(0, options.limit)
      : rawList;

  const weightedAvgCph = computeWeightedAverageCph(sliced);
  let bestCph = 0;
  let validCount = 0;
  for (const item of sliced) {
    if (item.cph > 0) {
      validCount += 1;
      bestCph = Math.max(bestCph, item.cph);
    }
  }

  let bestMarked = false;
  for (const item of sliced) {
    item.deltaCphPct =
      weightedAvgCph > 0 && item.cph > 0 ? calcPctDelta(item.cph, weightedAvgCph) : null;
    if (!bestMarked && validCount >= 2 && bestCph > 0 && item.cph === bestCph) {
      item.isBestCph = true;
      bestMarked = true;
    }
  }

  return sliced;
}

export function computeWeightedAverageCph(sessions: readonly ComparableFishingSession[]): number {
  let catches = 0;
  let secs = 0;
  for (const s of sessions) {
    if (isHourlyCatchSample(s.catches, s.durationSecs)) {
      catches += s.catches;
      secs += s.durationSecs;
    }
  }
  return calcCatchesPerHour(catches, secs);
}

export type SessionComparisonMetricKey =
  | 'cph'
  | 'catchRatePct'
  | 'failRatePct'
  | 'revenuePerHour'
  | 'catches'
  | 'durationMins';

export interface SessionComparisonMetric {
  key: SessionComparisonMetricKey;
  valueA: number;
  valueB: number;
  delta: number;
  deltaPct: number | null;
  lowerIsBetter: boolean;
  better: 'a' | 'b' | 'tie';
  barPctA: number;
  barPctB: number;
}

export interface SessionPairComparison {
  sessionA: ComparableFishingSession;
  sessionB: ComparableFishingSession;
  sameVersion: boolean;
  sameMode: boolean;
  metrics: SessionComparisonMetric[];
}

function buildMetricRow(
  key: SessionComparisonMetricKey,
  valueA: number,
  valueB: number,
  lowerIsBetter = false,
): SessionComparisonMetric {
  const delta = round1(valueA - valueB);
  const deltaPct = valueB > 0 ? calcPctDelta(valueA, valueB) : null;
  let better: 'a' | 'b' | 'tie' = 'tie';
  if (Math.abs(delta) >= 0.05) {
    if (lowerIsBetter) {
      better = valueA < valueB ? 'a' : 'b';
    } else {
      better = valueA > valueB ? 'a' : 'b';
    }
  }
  const peak = Math.max(valueA, valueB, 0.0001);
  return {
    key,
    valueA,
    valueB,
    delta,
    deltaPct,
    lowerIsBetter,
    better,
    barPctA: valueA > 0 ? Math.max(8, Math.round((valueA / peak) * 100)) : 0,
    barPctB: valueB > 0 ? Math.max(8, Math.round((valueB / peak) * 100)) : 0,
  };
}

export function buildSessionPairComparison(
  sessionA: ComparableFishingSession,
  sessionB: ComparableFishingSession,
): SessionPairComparison {
  const durationMinsA = round1(sessionA.durationSecs / 60);
  const durationMinsB = round1(sessionB.durationSecs / 60);
  return {
    sessionA,
    sessionB,
    sameVersion: sessionA.appVersion === sessionB.appVersion,
    sameMode: sessionA.mode === sessionB.mode,
    metrics: [
      buildMetricRow('cph', sessionA.cph, sessionB.cph, false),
      buildMetricRow('catchRatePct', sessionA.catchRatePct, sessionB.catchRatePct, false),
      buildMetricRow('failRatePct', sessionA.failRatePct, sessionB.failRatePct, true),
      buildMetricRow('revenuePerHour', sessionA.revenuePerHour, sessionB.revenuePerHour, false),
      buildMetricRow('catches', sessionA.catches, sessionB.catches, false),
      buildMetricRow('durationMins', durationMinsA, durationMinsB, false),
    ],
  };
}

export interface VersionComparisonRow {
  versionKey: string;
  appVersion: string | null;
  sessionCount: number;
  totalCatches: number;
  totalCasts: number;
  totalFailures: number;
  totalDurationSecs: number;
  avgCph: number;
  bestCph: number;
  catchRatePct: number;
  failRatePct: number;
  avgRevenuePerHour: number;
  radiantCount: number;
  goldCount: number;
  deltaCphPctVsPrev: number | null;
  deltaCatchRatePtsVsPrev: number | null;
  deltaFailRatePtsVsPrev: number | null;
  deltaRevPerHourPctVsPrev: number | null;
  prevVersionKey: string | null;
  isBestCph: boolean;
  latestStartedMs: number;
}

export function groupFishingVersions(sessions: readonly ComparableFishingSession[]) {
  if (sessions.length === 0) return [];

  interface Acc {
    versionKey: string;
    appVersion: string | null;
    sessionCount: number;
    totalCatches: number;
    totalCasts: number;
    totalFailures: number;
    totalDurationSecs: number;
    validCphCatches: number;
    validCphSecs: number;
    validRevTotal: number;
    validRevSecs: number;
    bestCph: number;
    radiantCount: number;
    goldCount: number;
    latestStartedMs: number;
  }

  const groups = new Map<string, Acc>();
  for (const s of sessions) {
    const key = s.appVersion ?? LEGACY_VERSION_KEY;
    let acc = groups.get(key);
    if (!acc) {
      acc = {
        versionKey: key,
        appVersion: s.appVersion,
        sessionCount: 0,
        totalCatches: 0,
        totalCasts: 0,
        totalFailures: 0,
        totalDurationSecs: 0,
        validCphCatches: 0,
        validCphSecs: 0,
        validRevTotal: 0,
        validRevSecs: 0,
        bestCph: 0,
        radiantCount: 0,
        goldCount: 0,
        latestStartedMs: 0,
      };
      groups.set(key, acc);
    }

    acc.sessionCount += 1;
    acc.totalCatches += s.catches;
    acc.totalCasts += s.casts;
    acc.totalFailures += s.failures;
    acc.totalDurationSecs += s.durationSecs;
    acc.radiantCount += s.radiantCount;
    acc.goldCount += s.goldCount;
    if (s.startedMs > acc.latestStartedMs) acc.latestStartedMs = s.startedMs;
    if (isHourlyCatchSample(s.catches, s.durationSecs)) {
      acc.validCphCatches += s.catches;
      acc.validCphSecs += s.durationSecs;
      if (s.cph > acc.bestCph) acc.bestCph = s.cph;
    }
    if (s.durationSecs >= 30 && s.estimatedRevenue > 0) {
      acc.validRevTotal += s.estimatedRevenue;
      acc.validRevSecs += s.durationSecs;
    }
  }

  return [...groups.values()].sort((a, b) => compareAppVersionDesc(a.versionKey, b.versionKey));
}

export function buildVersionComparison(
  sessions: readonly ComparableFishingSession[],
): VersionComparisonRow[] {
  const rows: VersionComparisonRow[] = groupFishingVersions(sessions)
    .map((acc) => {
      const avgCph = calcCatchesPerHour(acc.validCphCatches, acc.validCphSecs);
      const catchRatePct = calculateCatchRatePct(acc.totalCatches, acc.totalCasts, 1);
      const failRatePct =
        acc.totalCasts > 0 ? Math.min(100, round1((acc.totalFailures / acc.totalCasts) * 100)) : 0;
      const avgRevenuePerHour =
        acc.validRevSecs >= 30 && acc.validRevTotal > 0
          ? Math.round(acc.validRevTotal / (acc.validRevSecs / 3600))
          : 0;

      return {
        versionKey: acc.versionKey,
        appVersion: acc.appVersion,
        sessionCount: acc.sessionCount,
        totalCatches: acc.totalCatches,
        totalCasts: acc.totalCasts,
        totalFailures: acc.totalFailures,
        totalDurationSecs: acc.totalDurationSecs,
        avgCph,
        bestCph: acc.bestCph,
        catchRatePct,
        failRatePct,
        avgRevenuePerHour,
        radiantCount: acc.radiantCount,
        goldCount: acc.goldCount,
        deltaCphPctVsPrev: null,
        deltaCatchRatePtsVsPrev: null,
        deltaFailRatePtsVsPrev: null,
        deltaRevPerHourPctVsPrev: null,
        prevVersionKey: null,
        isBestCph: false,
        latestStartedMs: acc.latestStartedMs,
      };
    });

  // Compute version-over-version deltas against the immediately preceding older version.
  for (let i = 0; i < rows.length - 1; i += 1) {
    const cur = rows[i];
    const prev = rows[i + 1];
    cur.prevVersionKey = prev.versionKey;
    cur.deltaCphPctVsPrev =
      cur.avgCph > 0 && prev.avgCph > 0 ? calcPctDelta(cur.avgCph, prev.avgCph) : null;
    cur.deltaCatchRatePtsVsPrev =
      cur.totalCasts > 0 && prev.totalCasts > 0
        ? round1(cur.catchRatePct - prev.catchRatePct)
        : null;
    cur.deltaFailRatePtsVsPrev =
      cur.totalCasts > 0 && prev.totalCasts > 0
        ? round1(cur.failRatePct - prev.failRatePct)
        : null;
    cur.deltaRevPerHourPctVsPrev =
      cur.avgRevenuePerHour > 0 && prev.avgRevenuePerHour > 0
        ? calcPctDelta(cur.avgRevenuePerHour, prev.avgRevenuePerHour)
        : null;
  }

  // Mark the highest-efficiency version when comparing 2+ version groups.
  if (rows.length >= 2) {
    let bestIdx = -1;
    let bestVal = 0;
    for (let i = 0; i < rows.length; i += 1) {
      if (rows[i].avgCph > bestVal) {
        bestVal = rows[i].avgCph;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      rows[bestIdx].isBestCph = true;
    }
  }

  return rows;
}
