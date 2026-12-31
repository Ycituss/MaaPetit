/**
 * 《星布谷地》（Petit Planet）常驻收获统计（赶海 / 捕虫）类型、品质查询与收益估算工具。
 *
 * 价格与品质数据源直接复用 `resource/data/material_prices.json` 中的：
 * - `coastal`（82 种赶海生物，含 1/2/3 星回收价与品质档）
 * - `terrestrial`（96 种昆虫，含 1/2/3 星回收价与品质档）
 */

import i18n from '@/i18n';
import type { FishingHourlyBucket, FishingStatsAccount } from '@/components/FishingReportPanel';
import { type FishRarity } from './fishRarity';
import {
  calcWeightedUnitPrice,
  type FishingProfitSettings,
} from './fishingProfit';
import { MATERIAL_PRICES, type MaterialPriceEntry } from '@/catalog/materialPrices';

export type HarvestKind = 'shore' | 'insect';
export type StatsReportKind = 'fish' | 'shore' | 'insect';

export interface HarvestLastCatch {
  time: string;
  name: string;
  rarity?: string | null;
  radiant?: boolean;
  is_new?: boolean;
}

export interface HarvestSessionEntry {
  id: string;
  session_id: string;
  revision?: number;
  kind: HarvestKind | string;
  mode?: string;
  started_at: string;
  updated_at?: string | null;
  ended_at?: string | null;
  duration_secs: number;
  status: 'running' | 'completed' | 'stopped' | 'interrupted' | string;
  stop_reason?: string;
  catches: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches?: number;
  unidentified_catches?: number;
  species?: Record<string, number>;
  species_rarity?: Record<string, string>;
  radiant_species?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: HarvestLastCatch | null;
  meta?: Record<string, unknown>;
}

export interface HarvestDaySummary {
  sessions?: number;
  completed_sessions?: number;
  catches?: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches?: number;
  unidentified_catches?: number;
  duration_secs?: number;
}

export interface HarvestDayDoc {
  summary?: HarvestDaySummary;
  species?: Record<string, number>;
  species_rarity?: Record<string, string>;
  radiant_species?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: HarvestLastCatch | null;
  sessions?: HarvestSessionEntry[];
}

export interface HarvestSpeciesTotal {
  count: number;
  rarity?: string;
  radiant_count?: number;
  last_caught_at?: string | null;
}

export interface HarvestKindTotals {
  first_recorded_at?: string | null;
  active_days?: number;
  total_sessions?: number;
  completed_sessions?: number;
  total_catches?: number;
  total_gold_rarity_catches?: number;
  total_purple_catches?: number;
  total_radiant_catches?: number;
  total_new_catches?: number;
  total_unidentified_catches?: number;
  total_duration_secs?: number;
  best_catches_per_hour?: number;
  species?: Record<string, HarvestSpeciesTotal>;
}

export interface HarvestKindLedger {
  totals?: HarvestKindTotals;
  days?: Record<string, HarvestDayDoc>;
}

export interface HarvestStatsDoc {
  schema_version: number;
  scope: string;
  account_key: string;
  updated_at?: string | null;
  kinds: Record<HarvestKind, HarvestKindLedger>;
}

export interface HarvestStatsAccount extends FishingStatsAccount {
  shore_days_count?: number;
  insect_days_count?: number;
}

export interface HarvestStatsResponse {
  selected_key: string;
  multi_account_enabled?: boolean;
  accounts?: HarvestStatsAccount[];
  stats: HarvestStatsDoc;
}

export interface HarvestKindMeta {
  kind: HarvestKind;
  readonly reportLabel: string;
  readonly shortLabel: string;
  readonly unit: string;
  readonly speciesLabel: string;
  readonly emptyTitle: string;
  readonly emptyHint: string;
  readonly clearLabel: string;
}

/** 展示字段为读取全局 i18n 的 getter，界面语言切换后即时生效。 */
function harvestKindMeta(kind: HarvestKind): HarvestKindMeta {
  const tr = (field: string) => i18n.t(`stats.harvest.kinds.${kind}.${field}`);
  return {
    kind,
    get reportLabel() { return tr('reportLabel'); },
    get shortLabel() { return tr('shortLabel'); },
    get unit() { return tr('unit'); },
    get speciesLabel() { return tr('speciesLabel'); },
    get emptyTitle() { return tr('emptyTitle'); },
    get emptyHint() { return tr('emptyHint'); },
    get clearLabel() { return tr('clearLabel'); },
  };
}

export const HARVEST_KIND_META: Record<HarvestKind, HarvestKindMeta> = {
  shore: harvestKindMeta('shore'),
  insect: harvestKindMeta('insect'),
};

const COASTAL_PRICE_BY_NAME = new Map<string, MaterialPriceEntry>(
  MATERIAL_PRICES.filter((entry) => entry.category === 'coastal').map((entry) => [entry.name, entry]),
);

const TERRESTRIAL_PRICE_BY_NAME = new Map<string, MaterialPriceEntry>(
  MATERIAL_PRICES.filter((entry) => entry.category === 'terrestrial').map((entry) => [entry.name, entry]),
);

function mapMaterialQualityToRarity(quality?: number): FishRarity {
  if (quality === 3) return 'gold';
  if (quality === 2) return 'purple';
  return 'normal';
}

export interface HarvestPriceInfo {
  canonicalName: string;
  entry: MaterialPriceEntry;
  sellPrices: readonly [number, number, number];
  rarity: FishRarity;
}

export function lookupHarvestPriceInfo(
  name: string,
  kind: HarvestKind,
  recordedRarity?: string | null,
): HarvestPriceInfo | null {
  const clean = name.trim();
  if (!clean) return null;
  const table = kind === 'shore' ? COASTAL_PRICE_BY_NAME : TERRESTRIAL_PRICE_BY_NAME;
  const entry = table.get(clean);
  if (!entry || entry.sellPrices.length < 3) return null;
  const prices = entry.sellPrices as readonly [number, number, number];
  const catalogRarity = mapMaterialQualityToRarity(entry.quality);
  const hint = recordedRarity?.trim().toLowerCase();
  const rarity: FishRarity =
    catalogRarity !== 'normal'
      ? catalogRarity
      : hint === 'gold' || hint === 'purple'
        ? hint
        : 'normal';
  return {
    canonicalName: entry.name,
    entry,
    sellPrices: prices,
    rarity,
  };
}

export function getHarvestSpeciesRarity(
  name: string,
  kind: HarvestKind,
  recordedRarity?: string | null,
): FishRarity {
  const price = lookupHarvestPriceInfo(name, kind, recordedRarity);
  if (price) return price.rarity;
  const hint = recordedRarity?.trim().toLowerCase();
  if (hint === 'gold' || hint === 'purple') return hint;
  return 'normal';
}

export function countHarvestMapByRarity(
  speciesMap: Record<string, number> | undefined,
  kind: HarvestKind,
  knownRarity?: Record<string, string>,
): { gold: number; purple: number; normal: number } {
  let gold = 0;
  let purple = 0;
  let normal = 0;
  for (const [name, qty] of Object.entries(speciesMap ?? {})) {
    if (!qty || qty <= 0) continue;
    const rarity = getHarvestSpeciesRarity(name, kind, knownRarity?.[name]);
    if (rarity === 'gold') gold += qty;
    else if (rarity === 'purple') purple += qty;
    else normal += qty;
  }
  return { gold, purple, normal };
}

export interface HarvestProfitEstimate {
  directWeighted: number;
  directMin: number;
  directMax: number;
  pricedCount: number;
  unpricedCount: number;
  radiantKeptCount: number;
  radiantSoldCount: number;
  weightedPerHour: number | null;
  byRarity: Record<FishRarity, { count: number; directWeighted: number }>;
}

export function estimateHarvestProfit(
  kind: HarvestKind,
  input: {
    species?: Record<string, number>;
    speciesRarity?: Record<string, string>;
    radiantSpecies?: Record<string, number>;
    unidentifiedCatches?: number;
    durationSecs?: number;
  },
  settings: FishingProfitSettings,
): HarvestProfitEstimate {
  let directWeighted = 0;
  let directMin = 0;
  let directMax = 0;
  let pricedCount = 0;
  let unpricedCount = Math.max(0, Math.floor(input.unidentifiedCatches ?? 0));
  let radiantKeptCount = 0;
  let radiantSoldCount = 0;
  const byRarity: Record<FishRarity, { count: number; directWeighted: number }> = {
    gold: { count: 0, directWeighted: 0 },
    purple: { count: 0, directWeighted: 0 },
    normal: { count: 0, directWeighted: 0 },
  };

  for (const [name, rawQty] of Object.entries(input.species ?? {})) {
    const qty = Math.max(0, Math.floor(rawQty ?? 0));
    if (qty <= 0) continue;
    const info = lookupHarvestPriceInfo(name, kind, input.speciesRarity?.[name]);
    if (!info) {
      unpricedCount += qty;
      continue;
    }
    const radQty = Math.min(qty, Math.max(0, Math.floor(input.radiantSpecies?.[name] ?? 0)));
    const normalQty = Math.max(0, qty - radQty);
    const unitWeighted = calcWeightedUnitPrice(info.sellPrices, settings.starWeights);
    const unitMin = info.sellPrices[0];
    const unitMax = info.sellPrices[2];

    let rowWeighted = normalQty * unitWeighted;
    let rowMin = normalQty * unitMin;
    let rowMax = normalQty * unitMax;
    let billable = normalQty;

    if (radQty > 0) {
      if (settings.radiantPolicy === 'sell_star3') {
        rowWeighted += radQty * unitMax;
        rowMin += radQty * unitMax;
        rowMax += radQty * unitMax;
        billable += radQty;
        radiantSoldCount += radQty;
      } else {
        radiantKeptCount += radQty;
      }
    }

    pricedCount += billable;
    directWeighted += rowWeighted;
    directMin += rowMin;
    directMax += rowMax;
    byRarity[info.rarity].count += billable;
    byRarity[info.rarity].directWeighted += rowWeighted;
  }

  const dur = input.durationSecs ?? 0;
  const weightedPerHour =
    dur >= 180 && pricedCount > 0 ? Math.round((directWeighted / (dur / 3600)) * 10) / 10 : null;

  return {
    directWeighted,
    directMin,
    directMax,
    pricedCount,
    unpricedCount,
    radiantKeptCount,
    radiantSoldCount,
    weightedPerHour,
    byRarity,
  };
}

export function buildHarvestStatsApiPath(
  basePath: '/harvest-stats' | '/harvest-stats/clear',
  accountKey?: string | null,
  kind?: HarvestKind | null,
): string {
  const params = new URLSearchParams();
  const key = accountKey?.trim();
  if (key) params.set('accountKey', key);
  if (kind) params.set('kind', kind);
  const query = params.toString();
  return query ? `${basePath}?${query}` : basePath;
}

export function buildHarvestStatsExportFilename(
  kind: HarvestKind,
  accountKey: string | undefined | null,
  todayKey: string,
): string {
  const key = accountKey?.trim();
  if (key && key !== 'default') {
    const safe = key.replace(/[^A-Za-z0-9_-]/g, '-');
    return `obsyc-${kind}-stats-${safe}-${todayKey}.json`;
  }
  return `obsyc-${kind}-stats-${todayKey}.json`;
}

/** 合并钓鱼账本与赶海/捕虫账本发现的账号列表（按 key 去重并取最大更新时间与天数）。 */
export function mergeStatsAccounts(
  fishingAccounts: readonly FishingStatsAccount[] | undefined,
  harvestAccounts: readonly HarvestStatsAccount[] | undefined,
): FishingStatsAccount[] {
  const map = new Map<string, FishingStatsAccount>();
  for (const acc of [...(fishingAccounts ?? []), ...(harvestAccounts ?? [])]) {
    const prev = map.get(acc.key);
    if (!prev) {
      map.set(acc.key, { ...acc });
      continue;
    }
    const prevTs = prev.updated_at ? Date.parse(prev.updated_at) : Number.MIN_SAFE_INTEGER;
    const nextTs = acc.updated_at ? Date.parse(acc.updated_at) : Number.MIN_SAFE_INTEGER;
    map.set(acc.key, {
      key: acc.key,
      uid: prev.uid ?? acc.uid,
      label: prev.label || acc.label,
      days_count: Math.max(prev.days_count ?? 0, acc.days_count ?? 0),
      updated_at: nextTs > prevTs ? acc.updated_at : prev.updated_at,
    });
  }
  return [...map.values()];
}
