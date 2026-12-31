import { PETIT_DAILY_RESET_HOUR, petitServerDayKey, SERVER_UTC_HOURS, toServerDate, type GameServer } from '@/catalog/gameClock';
import type {
  FishingDayDoc,
  FishingHourlyBucket,
  FishingLastCatch,
  FishingMode,
  FishingSessionEntry,
  FishingStatsResponse,
} from '@/components/FishingReportPanel';
import { creatures } from '@/catalog/handbookCreatures';
import {
  getFishRarity,
  normalizeFishLookupName,
  raritySortRank,
  type FishRarity,
} from '@/utils/fishRarity';
import i18n from '@/i18n';
import { FISHING_MODES, isFishingMode, calcCatchesPerHour, calculateCatchRatePct } from '@/utils/fishingStats';
import { runSession } from './harvestSnapshot';
import { estimateFishingProfit, loadFishingProfitSettings } from './fishingProfit';

/** 估算系数：参考图鉴基础/最高售价的 0.8 折算实际平均售价 */
export const ESTIMATED_PRICE_FACTOR = 0.8;

const FISH_PRICE_MAP = (() => {
  const map = new Map<string, number>();
  for (const item of creatures) {
    if (item.kind !== 'fish' || typeof item.price !== 'number' || item.price <= 0) {
      continue;
    }
    const candidates = [item.names['zh-CN'], item.names['zh-TW'], item.names.en];
    for (const raw of candidates) {
      if (!raw) continue;
      const trimmed = raw.trim();
      if (!trimmed) continue;
      map.set(trimmed, item.price);
      map.set(trimmed.toLowerCase(), item.price);
      const normalized = normalizeFishLookupName(trimmed);
      if (normalized) {
        map.set(normalized, item.price);
      }
    }
  }
  return map;
})();

export function lookupFishHandbookPrice(name: string): number | null {
  const trimmed = name.trim();
  if (!trimmed) return null;
  const direct = FISH_PRICE_MAP.get(trimmed);
  if (direct !== undefined) return direct;
  const normalized = normalizeFishLookupName(trimmed);
  if (normalized) {
    const byNorm = FISH_PRICE_MAP.get(normalized);
    if (byNorm !== undefined) return byNorm;
  }
  const byLower = FISH_PRICE_MAP.get(trimmed.toLowerCase());
  return byLower ?? null;
}

export interface OverlaySpeciesItem {
  name: string;
  count: number;
  rarity: FishRarity;
  radiantCount: number;
  radiantRevenue?: number;
  estimatedRevenue: number | null;
  hasPrice: boolean;
}

export interface OverlayDisplaySpeciesItem {
  key: string;
  name: string;
  count: number;
  rarity: FishRarity;
  isRadiant: boolean;
  estimatedRevenue: number | null;
  hasPrice: boolean;
}

/**
 * 将同鱼种里的焕彩/炫彩渔获与普通渔获拆分为独立条目：
 * 例如账本记录「太阳鱼 total=11, radiant=1」时，拆分为「焕彩·太阳鱼 ×1」与「太阳鱼 ×10」，
 * 避免炫彩鱼与普通鱼混在一起造成数量误解。
 */
export function splitRadiantOverlaySpecies(
  species: readonly OverlaySpeciesItem[],
): OverlayDisplaySpeciesItem[] {
  const radiantRows: OverlayDisplaySpeciesItem[] = [];
  const regularRows: OverlayDisplaySpeciesItem[] = [];

  for (const item of species) {
    if (item.count <= 0) continue;
    const radiantQty = Math.min(item.count, Math.max(0, Math.round(item.radiantCount)));
    const regularQty = Math.max(0, item.count - radiantQty);
    const unitPrice = item.hasPrice ? lookupFishHandbookPrice(item.name) : null;
    const unitEst =
      unitPrice !== null
        ? unitPrice * ESTIMATED_PRICE_FACTOR
        : item.estimatedRevenue !== null && item.count > 0
          ? item.estimatedRevenue / item.count
          : null;

    if (radiantQty > 0) {
      radiantRows.push({
        key: `${item.name}::radiant`,
        name: item.name,
        count: radiantQty,
        rarity: item.rarity,
        isRadiant: true,
        estimatedRevenue: item.radiantRevenue ?? (unitEst !== null ? Math.round(unitEst * radiantQty) : null),
        hasPrice: item.hasPrice,
      });
    }

    if (regularQty > 0) {
      regularRows.push({
        key: `${item.name}::regular`,
        name: item.name,
        count: regularQty,
        rarity: item.rarity,
        isRadiant: false,
        estimatedRevenue: item.radiantRevenue !== undefined && item.estimatedRevenue !== null
          ? item.estimatedRevenue - item.radiantRevenue
          : unitEst !== null ? Math.round(unitEst * regularQty) : null,
        hasPrice: item.hasPrice,
      });
    }
  }

  const sortRows = (a: OverlayDisplaySpeciesItem, b: OverlayDisplaySpeciesItem) => {
    const rDiff = raritySortRank(a.rarity) - raritySortRank(b.rarity);
    if (rDiff !== 0) return rDiff;
    if (b.count !== a.count) return b.count - a.count;
    return (b.estimatedRevenue ?? 0) - (a.estimatedRevenue ?? 0);
  };

  radiantRows.sort(sortRows);
  regularRows.sort(sortRows);
  return [...radiantRows, ...regularRows];
}

export interface OverlayHourSlot {
  hour: number;
  hourKey: string;
  label: string;
  rangeLabel: string;
  catches: number;
  activeSecs: number;
  cph: number;
  /** 本时段按有效采样折算的预估每小时效率（当前小时为实时预估，历史小时为累计滚动均值参考） */
  estimatedCph: number;
  /** 本时段估算失败数（跑鱼 + 超时，按场次跨小时时长比例分配） */
  failures: number;
  isCurrent: boolean;
}

export interface OverlayPrevHourSummary {
  rangeLabel: string;
  catches: number;
  activeMins: number;
  cph: number;
}

export interface OverlayCurHourSummary {
  rangeLabel: string;
  catches: number;
  elapsedMins: number;
  cph: number;
}

export interface OverlayLastCatchInfo {
  timeLabel: string;
  name: string;
  rarity: FishRarity;
  radiant: boolean;
  castNo: number;
}

export type FishingOverlayDataScope = 'session' | 'today';

export interface OverlaySessionMeta {
  sessionId: string;
  revision?: number;
  dayKey: string;
  mode: FishingMode;
  modeLabel: string;
  status: string;
  isRunning: boolean;
  startedAtLabel: string;
  durationSecs: number;
  durationLabel: string;
  appVersion: string | null;
  deltaVsAvgPct: number | null;
  isToday: boolean;
}

export interface FishingOverlayViewModel {
  dayKey: string;
  dateBadge: string;
  isLiveSession: boolean;
  sessionsCount: number;
  totalCatches: number;
  totalCasts: number;
  avgCastsPerSession: number;
  primaryMode: FishingMode;
  primaryModeLabel: string;
  primaryModeCatches: number;
  primaryModeDurationLabel: string;
  primaryModeCph: number;
  catchRatePct: number;
  escaped: number;
  timeouts: number;
  estimatedRevenue: number;
  avgRevenuePerFish: number;
  hasAnyPricedFish: boolean;
  prevHour: OverlayPrevHourSummary | null;
  curHour: OverlayCurHourSummary | null;
  hourlySlots: OverlayHourSlot[];
  rarityCounts: {
    gold: number;
    purple: number;
    radiant: number;
    normal: number;
    total: number;
  };
  speciesCount: number;
  species: OverlaySpeciesItem[];
  lastCatch: OverlayLastCatchInfo | null;
  dataScope?: FishingOverlayDataScope;
  activeSession?: OverlaySessionMeta | null;
}

const MODE_SHORT_KEYS: Record<FishingMode, string> = {
  coastal: 'fishingIsland.modeShortCoastal',
  bazaar_bridge: 'fishingIsland.modeShortBridge',
  inland_lake: 'fishingIsland.modeShortLake',
  six_ponds: 'fishingIsland.modeShortSixPonds',
  spot: 'fishingIsland.modeShortSpot',
  assist: 'fishingIsland.modeShortAssist',
};

function weekdayLabel(dayIndex: number): string {
  const labels = i18n.t('schedule.weekdays', { returnObjects: true });
  if (!Array.isArray(labels)) return '';
  const label = labels[dayIndex];
  return typeof label === 'string' ? label : '';
}

function formatDateBadge(dayKey: string): string {
  const since = i18n.t('fishingIsland.dayStartsAt');
  const parts = dayKey.split('-').map(Number);
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) {
    return i18n.t('fishingIsland.dateBadgeRaw', { day: dayKey, since });
  }
  const [y, m, d] = parts;
  const dt = new Date(Date.UTC(y, m - 1, d));
  const mm = String(m).padStart(2, '0');
  const dd = String(d).padStart(2, '0');
  return i18n.t('fishingIsland.dateBadge', {
    date: `${mm}-${dd}`,
    weekday: weekdayLabel(dt.getUTCDay()),
    since,
  });
}

function formatCompactDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const hours = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, '0')}`;
  }
  if (mins > 0) {
    return i18n.t('fishingIsland.durationMinutes', { count: mins });
  }
  return i18n.t('fishingIsland.durationSeconds', { count: safe });
}

function gameDayHourOrder(hour: number): number {
  return (hour - PETIT_DAILY_RESET_HOUR + 24) % 24;
}

function formatHourRange(hour: number): { short: string; full: string } {
  const h1 = String(hour).padStart(2, '0');
  const h2 = String((hour + 1) % 24).padStart(2, '0');
  return {
    short: `${h1}-${h2}`,
    full: `${h1}:00-${h2}:00`,
  };
}

/** 将 `[startMs, endMs)` 按服务器小时边界拆分为连续段，供渔获与失败数按时长比例分摊复用。 */
function splitSessionIntoHourlySegments(
  startMs: number,
  endMs: number,
  server: GameServer = 'cn',
): { hour: number; wallMs: number }[] {
  const segments: { hour: number; wallMs: number }[] = [];
  let cursor = startMs;
  while (cursor < endMs && segments.length < 25) {
    const dt = toServerDate(cursor, server);
    const nextHourServerMs = Date.UTC(
      dt.getUTCFullYear(),
      dt.getUTCMonth(),
      dt.getUTCDate(),
      dt.getUTCHours() + 1,
      0,
      0,
      0,
    );
    const segEnd = Math.min(endMs, nextHourServerMs - SERVER_UTC_HOURS[server] * 3_600_000);
    const wallMs = Math.max(0, segEnd - cursor);
    if (wallMs > 0) {
      segments.push({ hour: dt.getUTCHours(), wallMs });
    }
    cursor = segEnd;
  }
  return segments;
}

/**
 * 兼容旧账本（无 session.hourly 字段）时，根据场次起止时间把渔获与活跃时长按比例分配到跨过的小时槽中。
 */
function buildHourlyMapFromDay(dayDoc?: FishingDayDoc, server?: GameServer): Map<number, FishingHourlyBucket> {
  const merged = new Map<number, FishingHourlyBucket>();
  const addBucket = (hour: number, catches: number, activeSecs: number) => {
    if (hour < 0 || hour > 23) return;
    if (catches <= 0 && activeSecs <= 0) return;
    const prev = merged.get(hour) ?? { catches: 0, active_secs: 0 };
    prev.catches += catches;
    prev.active_secs += activeSecs;
    merged.set(hour, prev);
  };

  if (dayDoc?.hourly && Object.keys(dayDoc.hourly).length > 0) {
    for (const [k, v] of Object.entries(dayDoc.hourly)) {
      const hour = Number(k);
      if (Number.isInteger(hour) && hour >= 0 && hour <= 23 && v) {
        addBucket(hour, Math.max(0, Number(v.catches) || 0), Math.max(0, Number(v.active_secs) || 0));
      }
    }
    return merged;
  }

  for (const session of dayDoc?.sessions ?? []) {
    if (session.hourly && Object.keys(session.hourly).length > 0) {
      for (const [k, v] of Object.entries(session.hourly)) {
        const hour = Number(k);
        if (Number.isInteger(hour) && hour >= 0 && hour <= 23 && v) {
          addBucket(hour, Math.max(0, Number(v.catches) || 0), Math.max(0, Number(v.active_secs) || 0));
        }
      }
      continue;
    }

    const startMs = Date.parse(session.started_at);
    if (Number.isNaN(startMs)) continue;
    const endRaw = session.ended_at || session.updated_at || session.started_at;
    const endMs = Math.max(startMs, Date.parse(endRaw) || startMs);
    const catches = Math.max(0, session.catches ?? 0);
    const activeSecs = Math.max(0, session.duration_secs ?? 0);
    if (catches <= 0 && activeSecs <= 0) continue;

    if (endMs <= startMs + 1000) {
      addBucket(toServerDate(startMs, server).getUTCHours(), catches, activeSecs);
      continue;
    }

    const segments = splitSessionIntoHourlySegments(startMs, endMs, server);

    const totalWall = segments.reduce((sum, s) => sum + s.wallMs, 0);
    if (totalWall <= 0) {
      addBucket(toServerDate(startMs, server).getUTCHours(), catches, activeSecs);
      continue;
    }

    let remainingCatches = catches;
    let remainingSecs = activeSecs;
    segments.forEach((seg, idx) => {
      const ratio = seg.wallMs / totalWall;
      const isLast = idx === segments.length - 1;
      const segCatches = isLast ? remainingCatches : Math.round(catches * ratio);
      const segSecs = isLast ? remainingSecs : Math.round(activeSecs * ratio);
      remainingCatches = Math.max(0, remainingCatches - segCatches);
      remainingSecs = Math.max(0, remainingSecs - segSecs);
      addBucket(seg.hour, Math.max(0, segCatches), Math.max(0, segSecs));
    });
  }

  return merged;
}

/**
 * 根据当日场次起止时间把跑鱼 + 超时失败数按活跃比例分配到各小时槽，供灵动岛折线图展示时段失败趋势。
 */
function buildHourlyFailureMapFromDay(dayDoc?: FishingDayDoc, server?: GameServer): Map<number, number> {
  const failuresByHour = new Map<number, number>();
  const addFailure = (hour: number, count: number) => {
    if (hour < 0 || hour > 23 || count <= 0) return;
    failuresByHour.set(hour, (failuresByHour.get(hour) ?? 0) + count);
  };

  for (const session of dayDoc?.sessions ?? []) {
    const sessionFails = Math.max(0, (session.escaped ?? 0) + (session.timeouts ?? 0));
    if (sessionFails <= 0) continue;

    if (session.hourly && Object.keys(session.hourly).length > 0) {
      const entries = Object.entries(session.hourly)
        .map(([k, v]) => ({
          hour: Number(k),
          weight: Math.max(0, Number(v?.active_secs) || 0) || Math.max(0, Number(v?.catches) || 0),
        }))
        .filter((e) => Number.isInteger(e.hour) && e.hour >= 0 && e.hour <= 23 && e.weight > 0);
      const totalWeight = entries.reduce((sum, e) => sum + e.weight, 0);
      if (totalWeight > 0) {
        let remaining = sessionFails;
        entries.forEach((entry, idx) => {
          const share =
            idx === entries.length - 1
              ? remaining
              : Math.min(remaining, Math.round((sessionFails * entry.weight) / totalWeight));
          remaining = Math.max(0, remaining - share);
          addFailure(entry.hour, share);
        });
        continue;
      }
    }

    const startMs = Date.parse(session.started_at);
    if (Number.isNaN(startMs)) continue;
    const endRaw = session.ended_at || session.updated_at || session.started_at;
    const endMs = Math.max(startMs, Date.parse(endRaw) || startMs);
    if (endMs <= startMs + 1000) {
      addFailure(toServerDate(startMs, server).getUTCHours(), sessionFails);
      continue;
    }

    const segments = splitSessionIntoHourlySegments(startMs, endMs, server);
    const totalWall = segments.reduce((sum, s) => sum + s.wallMs, 0);
    if (totalWall <= 0) {
      addFailure(toServerDate(startMs, server).getUTCHours(), sessionFails);
      continue;
    }
    let remaining = sessionFails;
    segments.forEach((seg, idx) => {
      const share =
        idx === segments.length - 1
          ? remaining
          : Math.min(remaining, Math.round((sessionFails * seg.wallMs) / totalWall));
      remaining = Math.max(0, remaining - share);
      addFailure(seg.hour, share);
    });
  }

  return failuresByHour;
}

function formatClockTime(iso: string, server?: GameServer): string {
  const ms = Date.parse(iso);
  if (Number.isNaN(ms)) {
    const match = iso.match(/(\d{2}:\d{2}:\d{2})/);
    return match ? match[1] : '';
  }
  const dt = toServerDate(ms, server);
  return `${String(dt.getUTCHours()).padStart(2, '0')}:${String(dt.getUTCMinutes()).padStart(2, '0')}:${String(dt.getUTCSeconds()).padStart(2, '0')}`;
}

function resolveLastCatch(dayDoc?: FishingDayDoc, server?: GameServer): OverlayLastCatchInfo | null {
  let latest: FishingLastCatch | null = dayDoc?.last_catch ?? null;
  if (!latest) {
    for (const s of dayDoc?.sessions ?? []) {
      if (s.last_catch?.time && (!latest || s.last_catch.time >= latest.time)) {
        latest = s.last_catch;
      }
    }
  }
  if (latest?.time) {
    const name = latest.name?.trim() || '未知鱼种';
    return {
      timeLabel: formatClockTime(latest.time, server),
      name,
      rarity: getFishRarity(name, latest.rarity),
      radiant: Boolean(latest.radiant),
      castNo: Math.max(0, latest.cast_no ?? 0),
    };
  }

  // 旧账本无 last_catch 时，回退显示最近活跃场次的更新时间与竿数
  const sessions = dayDoc?.sessions ?? [];
  let latestSession: FishingSessionEntry | null = null;
  for (const s of sessions) {
    const stamp = s.updated_at || s.ended_at || s.started_at;
    const prevStamp = latestSession?.updated_at || latestSession?.ended_at || latestSession?.started_at || '';
    if (stamp && stamp >= prevStamp) {
      latestSession = s;
    }
  }
  if (!latestSession || (latestSession.catches ?? 0) <= 0) {
    return null;
  }
  const fishEntries = Object.entries(latestSession.fish ?? {}).sort((a, b) => b[1] - a[1]);
  const fallbackName = fishEntries[0]?.[0] ?? '最新渔获';
  const stamp = latestSession.updated_at || latestSession.ended_at || latestSession.started_at;
  return {
    timeLabel: formatClockTime(stamp, server),
    name: fallbackName,
    rarity: getFishRarity(fallbackName, latestSession.fish_rarity?.[fallbackName]),
    radiant: false,
    castNo: Math.max(latestSession.casts ?? 0, latestSession.catches ?? 0),
  };
}

function pickPrimaryMode(dayDoc?: FishingDayDoc): {
  mode: FishingMode;
  catches: number;
  durationSecs: number;
} {
  const sessions = dayDoc?.sessions ?? [];
  const runningSession = [...sessions].reverse().find((s) => s.status === 'running');
  const byMode = dayDoc?.summary?.by_mode ?? {};

  if (runningSession && isFishingMode(runningSession.mode)) {
    const mode = runningSession.mode;
    const bucket = byMode[mode];
    if (bucket) {
      return { mode, catches: bucket.catches ?? 0, durationSecs: bucket.duration_secs ?? 0 };
    }
    return {
      mode,
      catches: runningSession.catches ?? 0,
      durationSecs: runningSession.duration_secs ?? 0,
    };
  }

  let bestMode: FishingMode = 'coastal';
  let bestCatches = -1;
  let bestDuration = 0;
  for (const mode of FISHING_MODES) {
    const bucket = byMode[mode];
    if (!bucket) continue;
    if ((bucket.catches ?? 0) > bestCatches) {
      bestMode = mode;
      bestCatches = bucket.catches ?? 0;
      bestDuration = bucket.duration_secs ?? 0;
    }
  }
  if (bestCatches < 0) {
    return {
      mode: 'coastal',
      catches: dayDoc?.summary?.catches ?? 0,
      durationSecs: dayDoc?.summary?.duration_secs ?? 0,
    };
  }
  return { mode: bestMode, catches: bestCatches, durationSecs: bestDuration };
}

// Day and session charts use the same game-day order (06:00 server time).
// Only a single-session view may use its last bucket as the current summary.
function hourlySummary(day: FishingDayDoc | undefined, now: Date, scope: 'today' | 'session' | 'past', server?: GameServer) {
  const currentHour = toServerDate(now.getTime(), server).getUTCHours();
  const hours = buildHourlyMapFromDay(day, server);
  const failures = buildHourlyFailureMapFromDay(day, server);
  let catches = 0;
  let seconds = 0;
  const hourlySlots: OverlayHourSlot[] = [...hours]
    .sort(([a], [b]) => gameDayHourOrder(a) - gameDayHourOrder(b))
    .map(([hour, bucket]) => {
      const { short, full } = formatHourRange(hour);
      catches += bucket.catches;
      seconds += bucket.active_secs;
      return {
        hour,
        hourKey: String(hour).padStart(2, '0'),
        label: short,
        rangeLabel: full,
        catches: bucket.catches,
        activeSecs: bucket.active_secs,
        cph: calcCatchesPerHour(bucket.catches, bucket.active_secs),
        estimatedCph: calcCatchesPerHour(catches, seconds),
        failures: failures.get(hour) ?? 0,
        isCurrent: scope !== 'past' && hour === currentHour,
      };
    });
  const previous = scope === 'past' ? undefined : hourlySlots.find(s => s.hour === (currentHour + 23) % 24);
  const current = hourlySlots.find(s => s.isCurrent)
    ?? (scope === 'today' ? undefined : hourlySlots[hourlySlots.length - 1]);
  const prevHour: OverlayPrevHourSummary | null = previous ? {
    rangeLabel: previous.rangeLabel,
    catches: previous.catches,
    activeMins: Math.max(1, Math.round(previous.activeSecs / 60)),
    cph: previous.cph,
  } : null;
  const curHour: OverlayCurHourSummary | null = current ? {
    rangeLabel: current.rangeLabel,
    catches: current.catches,
    elapsedMins: Math.max(1, Math.round(current.activeSecs / 60)),
    cph: current.cph,
  } : null;
  return { hourlySlots, prevHour, curHour };
}

export function buildFishingOverlayViewModel(
  response: FishingStatsResponse | null,
  now: Date = new Date(),
  server?: GameServer,
): FishingOverlayViewModel {
  const dayKey = petitServerDayKey(now.getTime(), server);
  const dayDoc = response?.stats?.days?.[dayKey];
  const summary = dayDoc?.summary;
  const sessions = dayDoc?.sessions ?? [];
  const isLiveSession = sessions.some((s) => s.status === 'running');

  const sessionsCount = summary?.sessions ?? sessions.length;
  const totalCatches = summary?.catches ?? 0;
  const totalCasts = summary?.casts ?? 0;
  const escaped = summary?.escaped ?? 0;
  const timeouts = summary?.timeouts ?? 0;
  const avgCastsPerSession =
    sessionsCount > 0 ? Math.round((totalCasts / sessionsCount) * 10) / 10 : 0;
  const catchRatePct = calculateCatchRatePct(totalCatches, totalCasts, 1);

  const primary = pickPrimaryMode(dayDoc);
  const primaryModeCph = calcCatchesPerHour(primary.catches, primary.durationSecs);

  // 鱼种明细与预估收益（按图鉴最高售价 × 0.8）
  const fishMap = dayDoc?.fish ?? {};
  const fishRarityMap = dayDoc?.fish_rarity ?? {};
  const radiantMap = dayDoc?.radiant_fish ?? {};

  let estimatedRevenue = 0;
  let hasAnyPricedFish = false;
  const species: OverlaySpeciesItem[] = [];

  for (const [name, count] of Object.entries(fishMap)) {
    if (!count || count <= 0) continue;
    const rarity = getFishRarity(name, fishRarityMap[name]);
    const unitPrice = lookupFishHandbookPrice(name);
    const rev =
      unitPrice !== null ? Math.round(unitPrice * ESTIMATED_PRICE_FACTOR * count) : null;
    if (rev !== null) {
      estimatedRevenue += rev;
      hasAnyPricedFish = true;
    }
    species.push({
      name,
      count,
      rarity,
      radiantCount: Math.max(0, radiantMap[name] ?? 0),
      estimatedRevenue: rev,
      hasPrice: unitPrice !== null,
    });
  }

  species.sort((a, b) => {
    const rDiff = raritySortRank(a.rarity) - raritySortRank(b.rarity);
    if (rDiff !== 0) return rDiff;
    if (b.count !== a.count) return b.count - a.count;
    return (b.estimatedRevenue ?? 0) - (a.estimatedRevenue ?? 0);
  });

  const avgRevenuePerFish =
    totalCatches > 0 && hasAnyPricedFish
      ? Math.round((estimatedRevenue / totalCatches) * 10) / 10
      : 0;

  const goldCount = Math.max(0, summary?.gold_rarity_catches ?? 0);
  const purpleCount = Math.max(0, summary?.purple_catches ?? 0);
  const radiantCount = Math.max(0, summary?.radiant_catches ?? 0);
  const normalCount = Math.max(0, totalCatches - goldCount - purpleCount);

  const { hourlySlots, prevHour, curHour } = hourlySummary(dayDoc, now, 'today', server);

  return {
    dayKey,
    dateBadge: formatDateBadge(dayKey),
    isLiveSession,
    sessionsCount,
    totalCatches,
    totalCasts,
    avgCastsPerSession,
    primaryMode: primary.mode,
    primaryModeLabel: i18n.t(MODE_SHORT_KEYS[primary.mode]),
    primaryModeCatches: primary.catches,
    primaryModeDurationLabel: formatCompactDuration(primary.durationSecs),
    primaryModeCph,
    catchRatePct,
    escaped,
    timeouts,
    estimatedRevenue,
    avgRevenuePerFish,
    hasAnyPricedFish,
    prevHour,
    curHour,
    hourlySlots,
    rarityCounts: {
      gold: goldCount,
      purple: purpleCount,
      radiant: radiantCount,
      normal: normalCount,
      total: totalCatches,
    },
    speciesCount: species.length,
    species,
    lastCatch: resolveLastCatch(dayDoc, server),
  };
}

function normalizeOverlayMode(raw?: string | null): FishingMode {
  return isFishingMode(raw) ? raw : 'spot';
}

function normalizeSessionVersion(raw?: string | null): string | null {
  if (typeof raw !== 'string') return null;
  let cleaned = raw.trim();
  if (cleaned.length >= 2 && (cleaned[0] === 'v' || cleaned[0] === 'V') && /\d/.test(cleaned[1])) {
    cleaned = cleaned.slice(1);
  }
  cleaned = cleaned.slice(0, 32).trim();
  return cleaned || null;
}

function formatSessionStartedLabel(startedAt: string, sessionDayKey: string, todayKey: string, server?: GameServer): string {
  const ms = Date.parse(startedAt);
  if (Number.isFinite(ms)) {
    const dt = toServerDate(ms, server);
    const hh = String(dt.getUTCHours()).padStart(2, '0');
    const min = String(dt.getUTCMinutes()).padStart(2, '0');
    if (sessionDayKey === todayKey) {
      return `${hh}:${min}`;
    }
    const mm = String(dt.getUTCMonth() + 1).padStart(2, '0');
    const dd = String(dt.getUTCDate()).padStart(2, '0');
    return `${mm}-${dd} ${hh}:${min}`;
  }
  const match = startedAt.match(/(\d{2}:\d{2})/);
  return match ? match[1] : sessionDayKey.slice(5);
}

interface PickedSession {
  dayKey: string;
  dayDoc: FishingDayDoc;
  session: FishingSessionEntry;
}

function sessionTimestamp(session: FishingSessionEntry): number {
  const raw = session.started_at || session.updated_at || session.ended_at || '';
  const ms = Date.parse(raw);
  return Number.isFinite(ms) ? ms : 0;
}

function pickLatestSessionForOverlay(
  response: FishingStatsResponse | null,
  todayKey: string,
  runId?: string | null,
): PickedSession | null {
  const days = response?.stats?.days;
  if (!days) return null;

  // 1. Prefer an actively running session (today first, then any day).
  const todayDoc = days[todayKey];
  if (runId) {
    const session = runSession(todayDoc?.sessions, runId);
    return session ? { dayKey: todayKey, dayDoc: todayDoc, session } : null;
  }
  if (todayDoc?.sessions?.length) {
    const runningToday = [...todayDoc.sessions].reverse().find((s) => s.status === 'running');
    if (runningToday) {
      return { dayKey: todayKey, dayDoc: todayDoc, session: runningToday };
    }
  }

  let runningAny: PickedSession | null = null;
  let latestToday: PickedSession | null = null;
  let latestAny: PickedSession | null = null;

  const sortedDayKeys = Object.keys(days).sort();
  for (const dk of sortedDayKeys) {
    const doc = days[dk];
    const sessions = doc?.sessions ?? [];
    for (const s of sessions) {
      if ((s.casts ?? 0) <= 0 && (s.catches ?? 0) <= 0 && s.status !== 'running') {
        continue;
      }
      const candidate: PickedSession = { dayKey: dk, dayDoc: doc, session: s };
      if (s.status === 'running') {
        if (!runningAny || sessionTimestamp(s) >= sessionTimestamp(runningAny.session)) {
          runningAny = candidate;
        }
      }
      if (dk === todayKey) {
        if (!latestToday || sessionTimestamp(s) >= sessionTimestamp(latestToday.session)) {
          latestToday = candidate;
        }
      }
      if (!latestAny || sessionTimestamp(s) >= sessionTimestamp(latestAny.session)) {
        latestAny = candidate;
      }
    }
  }

  return runningAny ?? latestToday ?? latestAny;
}

function computeDeltaVsHistoricalAvg(
  response: FishingStatsResponse | null,
  target: PickedSession,
  targetCph: number,
): number | null {
  if (targetCph <= 0 || !response?.stats?.days) return null;
  const targetMode = normalizeOverlayMode(target.session.mode);

  let sameModeCatches = 0;
  let sameModeSecs = 0;
  let allOtherCatches = 0;
  let allOtherSecs = 0;

  for (const [dk, doc] of Object.entries(response.stats.days)) {
    for (const s of doc?.sessions ?? []) {
      if (
        dk === target.dayKey &&
        s.session_id === target.session.session_id &&
        s.started_at === target.session.started_at
      ) {
        continue;
      }
      const dur = Math.max(0, s.duration_secs ?? 0);
      const catches = Math.max(0, s.catches ?? 0);
      if (dur < 30 || catches <= 0) continue;
      allOtherCatches += catches;
      allOtherSecs += dur;
      if (normalizeOverlayMode(s.mode) === targetMode) {
        sameModeCatches += catches;
        sameModeSecs += dur;
      }
    }
  }

  const baseCatches = sameModeSecs >= 30 ? sameModeCatches : allOtherCatches;
  const baseSecs = sameModeSecs >= 30 ? sameModeSecs : allOtherSecs;
  if (baseSecs < 30 || baseCatches <= 0) return null;
  const baseCph = baseCatches / (baseSecs / 3600);
  if (baseCph <= 0) return null;
  return Math.round(((targetCph - baseCph) / baseCph) * 1000) / 10;
}

// Match the dashboard KPI (best of direct sale and cooking), including star
// weights and retained radiant fish. Classic HUD keeps its explicit 0.8 formula.
function islandProfit(
  doc: FishingSessionEntry | FishingDayDoc | undefined,
  species: OverlaySpeciesItem[],
  fishRarity = doc?.fish_rarity,
) {
  const estimate = estimateFishingProfit({
    fish: doc?.fish, fishRarity, radiantFish: doc?.radiant_fish,
  }, loadFishingProfitSettings());
  const rows = new Map(estimate.rows.map(row => [row.name, row]));
  for (const item of species) {
    const row = rows.get(item.name);
    item.hasPrice = !!row;
    item.estimatedRevenue = row ? Math.round(row.directWeighted + row.soupNetGain) : null;
    if (row) item.radiantRevenue = row.billableCount === row.count ? row.radiantCount * row.unitMax : 0;
  }
  return {
    estimatedRevenue: Math.round(Math.max(estimate.directWeighted, estimate.soupStrategyWeighted)),
    hasAnyPricedFish: estimate.pricedCount > 0,
  };
}

/**
 * 构建支持「单次自动化钓鱼 (`session`)」与「今日汇总 (`today`)」双维度的悬浮窗视图模型。
 * 原有 `buildFishingOverlayViewModel` 保持不变，供经典悬浮窗继续使用。
 */
export function buildFishingOverlayViewModelForScope(
  response: FishingStatsResponse | null,
  scope: FishingOverlayDataScope,
  now: Date = new Date(),
  runId?: string | null,
  server?: GameServer,
): FishingOverlayViewModel {
  const todayKey = petitServerDayKey(now.getTime(), server);
  const picked = pickLatestSessionForOverlay(response, todayKey, runId);

  if (scope === 'today') {
    const todayVm = buildFishingOverlayViewModel(response, now, server);
    Object.assign(todayVm, islandProfit(response?.stats.days[todayKey], todayVm.species));
    todayVm.avgRevenuePerFish = todayVm.totalCatches > 0
      ? Math.round(todayVm.estimatedRevenue / todayVm.totalCatches * 10) / 10 : 0;
    if (!picked) {
      return { ...todayVm, dataScope: 'today', activeSession: null };
    }
    const mode = normalizeOverlayMode(picked.session.mode);
    const dur = Math.max(0, picked.session.duration_secs ?? 0);
    const sessionCph = calcCatchesPerHour(picked.session.catches ?? 0, dur);
    return {
      ...todayVm,
      dataScope: 'today',
      activeSession: {
        sessionId: picked.session.session_id,
        revision: picked.session.revision,
        dayKey: picked.dayKey,
        mode,
        modeLabel: i18n.t(MODE_SHORT_KEYS[mode]),
        status: picked.session.status,
        isRunning: picked.session.status === 'running',
        startedAtLabel: formatSessionStartedLabel(picked.session.started_at, picked.dayKey, todayKey, server),
        durationSecs: dur,
        durationLabel: formatCompactDuration(dur),
        appVersion: normalizeSessionVersion(picked.session.app_version),
        deltaVsAvgPct: computeDeltaVsHistoricalAvg(response, picked, sessionCph),
        isToday: picked.dayKey === todayKey,
      },
    };
  }

  if (!picked) {
    const empty = buildFishingOverlayViewModel(null, now, server);
    return {
      ...empty,
      dayKey: todayKey,
      dateBadge: formatDateBadge(todayKey),
      dataScope: 'session',
      activeSession: null,
    };
  }

  const { session, dayDoc, dayKey } = picked;
  const mode = normalizeOverlayMode(session.mode);
  const totalCatches = Math.max(0, session.catches ?? 0);
  const totalCasts = Math.max(0, session.casts ?? 0);
  const escaped = Math.max(0, session.escaped ?? 0);
  const timeouts = Math.max(0, session.timeouts ?? 0);
  const durationSecs = Math.max(0, session.duration_secs ?? 0);
  const catchRatePct = calculateCatchRatePct(totalCatches, totalCasts, 1);
  const primaryModeCph = calcCatchesPerHour(totalCatches, durationSecs);

  const fishMap = session.fish ?? {};
  const fishRarityMap = { ...(dayDoc.fish_rarity ?? {}), ...(session.fish_rarity ?? {}) };
  const radiantMap = session.radiant_fish ?? {};

  const species: OverlaySpeciesItem[] = [];
  let namedGold = 0;
  let namedPurple = 0;

  for (const [name, count] of Object.entries(fishMap)) {
    if (!count || count <= 0) continue;
    const rarity = getFishRarity(name, fishRarityMap[name]);
    if (rarity === 'gold') namedGold += count;
    else if (rarity === 'purple') namedPurple += count;
    species.push({
      name, count, rarity, radiantCount: Math.max(0, radiantMap[name] ?? 0),
      estimatedRevenue: null, hasPrice: false,
    });
  }
  const { estimatedRevenue, hasAnyPricedFish } = islandProfit(session, species, fishRarityMap);

  species.sort((a, b) => {
    const rDiff = raritySortRank(a.rarity) - raritySortRank(b.rarity);
    if (rDiff !== 0) return rDiff;
    if (b.count !== a.count) return b.count - a.count;
    return (b.estimatedRevenue ?? 0) - (a.estimatedRevenue ?? 0);
  });

  const avgRevenuePerFish =
    totalCatches > 0 && hasAnyPricedFish
      ? Math.round((estimatedRevenue / totalCatches) * 10) / 10
      : 0;

  const goldCount = Math.max(namedGold, Math.max(0, session.gold_rarity_catches ?? 0));
  const purpleCount = Math.max(namedPurple, Math.max(0, session.purple_catches ?? 0));
  const radiantFromMap = Object.values(radiantMap).reduce((sum, n) => sum + Math.max(0, n || 0), 0);
  const radiantCount = Math.max(radiantFromMap, Math.max(0, session.radiant_catches ?? 0));
  const normalCount = Math.max(0, totalCatches - goldCount - purpleCount);

  const syntheticSessionDay: FishingDayDoc = {
    sessions: [session],
    hourly: session.hourly,
    last_catch: session.last_catch,
    fish: session.fish,
    fish_rarity: fishRarityMap,
    radiant_fish: session.radiant_fish,
  };

  const { hourlySlots, prevHour, curHour } = hourlySummary(
    syntheticSessionDay, now, dayKey === todayKey ? 'session' : 'past', server,
  );

  const startedAtLabel = formatSessionStartedLabel(session.started_at, dayKey, todayKey, server);
  const durationLabel = formatCompactDuration(durationSecs);
  const appVersion = normalizeSessionVersion(session.app_version);

  return {
    dayKey,
    dateBadge: `${i18n.t(MODE_SHORT_KEYS[mode])} · ${startedAtLabel}`,
    isLiveSession: session.status === 'running',
    sessionsCount: 1,
    totalCatches,
    totalCasts,
    avgCastsPerSession: totalCasts,
    primaryMode: mode,
    primaryModeLabel: i18n.t(MODE_SHORT_KEYS[mode]),
    primaryModeCatches: totalCatches,
    primaryModeDurationLabel: durationLabel,
    primaryModeCph,
    catchRatePct,
    escaped,
    timeouts,
    estimatedRevenue,
    avgRevenuePerFish,
    hasAnyPricedFish,
    prevHour,
    curHour,
    hourlySlots,
    rarityCounts: {
      gold: goldCount,
      purple: purpleCount,
      radiant: radiantCount,
      normal: normalCount,
      total: totalCatches,
    },
    speciesCount: species.length,
    species,
    lastCatch: resolveLastCatch(syntheticSessionDay, server),
    dataScope: 'session',
    activeSession: {
      sessionId: session.session_id,
      revision: session.revision,
      dayKey,
      mode,
      modeLabel: i18n.t(MODE_SHORT_KEYS[mode]),
      status: session.status,
      isRunning: session.status === 'running',
      startedAtLabel,
      durationSecs,
      durationLabel,
      appVersion,
      deltaVsAvgPct: computeDeltaVsHistoricalAvg(response, picked, primaryModeCph),
      isToday: dayKey === todayKey,
    },
  };
}
