/**
 * 《星布谷地》（Petit Planet）渔获收益估算引擎。
 *
 * 数据来源：
 * - `resource/data/material_prices.json`：全量 139 种鱼类的 [1星, 2星, 3星] 回收价，
 *   以及 `cookingTags` 中的 `any_fish` 标记（与「时鱼汤」125 种合规鱼表完全一致）。
 *
 * 默认估算口径（均支持用户在界面调整并持久化到 localStorage）：
 * - 每条鱼期望回收价 = 1/2/3 星概率加权（默认 65% : 30% : 5%）；
 * - 加工方案（时鱼汤）：默认「仅普通鱼煮汤，紫/金鱼直卖」，按 2 条合规鱼 = 1 锅配对
 *   （奇数条时保留单价最低的 1 条直卖），入锅总价 × 时鱼汤食谱熟练度倍率；
 * - 焕彩个体：默认「保留不计变现」，可选按 3 星价直卖（均不入锅）。
 */

import i18n, { uiLanguage } from '@/i18n';
import { getFishRarity, normalizeFishLookupName, type FishRarity } from './fishRarity';
import { MATERIAL_PRICES, type MaterialPriceEntry } from '@/catalog/materialPrices';

export interface StarWeights {
  star1: number;
  star2: number;
  star3: number;
}

export type SoupProficiencyTier = 'beginner' | 'proficient' | 'skilled' | 'perfect' | 'custom';
export type SoupScope = 'normal_only' | 'all_eligible';
export type RadiantPolicy = 'keep' | 'sell_star3';

export interface FishingProfitSettings {
  starWeights: StarWeights;
  soupTier: SoupProficiencyTier;
  customSoupMultiplier: number;
  soupScope: SoupScope;
  radiantPolicy: RadiantPolicy;
}

export const FISHING_PROFIT_STORAGE_KEY = 'obsyc-fishing-profit-settings-v1';

export const DEFAULT_STAR_WEIGHTS: Readonly<StarWeights> = {
  star1: 65,
  star2: 30,
  star3: 5,
};

export const STAR_WEIGHT_PRESETS: readonly {
  id: string;
  label: string;
  weights: Readonly<StarWeights>;
}[] = [
  {
    id: 'default',
    get label() {
      return i18n.t('stats.fishing.profit.presets.default');
    },
    weights: { star1: 65, star2: 30, star3: 5 },
  },
  {
    id: 'floor',
    get label() {
      return i18n.t('stats.fishing.profit.presets.floor');
    },
    weights: { star1: 100, star2: 0, star3: 0 },
  },
  {
    id: 'balanced',
    get label() {
      return i18n.t('stats.fishing.profit.presets.balanced');
    },
    weights: { star1: 50, star2: 35, star3: 15 },
  },
];

export const SOUP_PROFICIENCY_TIERS: readonly {
  id: Exclude<SoupProficiencyTier, 'custom'>;
  label: string;
  shortLabel: string;
  multiplier: number;
  bonusText: string;
}[] = [
  {
    id: 'beginner',
    get label() {
      return i18n.t('stats.fishing.profit.tiers.beginner.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.profit.tiers.beginner.shortLabel');
    },
    multiplier: 1.0,
    bonusText: '+0%',
  },
  {
    id: 'proficient',
    get label() {
      return i18n.t('stats.fishing.profit.tiers.proficient.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.profit.tiers.proficient.shortLabel');
    },
    multiplier: 1.1,
    bonusText: '+10%',
  },
  {
    id: 'skilled',
    get label() {
      return i18n.t('stats.fishing.profit.tiers.skilled.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.profit.tiers.skilled.shortLabel');
    },
    multiplier: 1.15,
    bonusText: '+15%',
  },
  {
    id: 'perfect',
    get label() {
      return i18n.t('stats.fishing.profit.tiers.perfect.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.profit.tiers.perfect.shortLabel');
    },
    multiplier: 1.2,
    bonusText: '+20%',
  },
];

export const DEFAULT_FISHING_PROFIT_SETTINGS: Readonly<FishingProfitSettings> = {
  starWeights: { ...DEFAULT_STAR_WEIGHTS },
  soupTier: 'perfect',
  customSoupMultiplier: 1.2,
  soupScope: 'normal_only',
  radiantPolicy: 'keep',
};

const EXTRA_FISH_PRICE_ALIASES: Record<string, string> = {
  黄金突额隆头鱼: '金黄突额隆头鱼',
  云果的草鱼: '草鱼',
};

const AQUATIC_PRICE_BY_NAME = new Map<string, MaterialPriceEntry>(
  MATERIAL_PRICES.filter((entry) => entry.category === 'aquatic').map((entry) => [entry.name, entry]),
);

export interface FishPriceInfo {
  canonicalName: string;
  entry: MaterialPriceEntry;
  sellPrices: readonly [number, number, number];
  rarity: FishRarity;
  soupEligible: boolean;
}

export interface FishValuationRow {
  name: string;
  canonicalName: string;
  rarity: FishRarity;
  count: number;
  radiantCount: number;
  billableCount: number;
  soupNetGain: number;
  soupEligible: boolean;
  unitWeighted: number;
  unitMin: number;
  unitMax: number;
  directWeighted: number;
  directMin: number;
  directMax: number;
}

export interface RarityProfitBreakdown {
  count: number;
  directWeighted: number;
  soupTotalWeighted: number;
}

export interface FishingProfitEstimate {
  /** 全部可估价生鱼直接回收的期望碎钱 */
  directWeighted: number;
  /** 生鱼直卖 1 星保底碎钱 */
  directMin: number;
  /** 生鱼直卖 3 星上限碎钱 */
  directMax: number;
  /** 采用时鱼汤策略后的期望总碎钱（入锅煮汤 + 其余直卖） */
  soupStrategyWeighted: number;
  /** 采用时鱼汤策略后的 1 星保底碎钱 */
  soupStrategyMin: number;
  /** 采用时鱼汤策略后的 3 星上限碎钱 */
  soupStrategyMax: number;
  /** 煮时鱼汤相比生鱼直卖的净增期望碎钱 */
  soupNetGainWeighted: number;
  /** 可制作的时鱼汤锅数（2 条合规鱼 = 1 锅） */
  soupPotCount: number;
  /** 实际入锅鱼条数（soupPotCount * 2） */
  cookedFishCount: number;
  /** 时鱼汤成品卖出期望碎钱（不含未入锅的直卖鱼） */
  soupOnlyWeighted: number;
  /** 未入锅、按生鱼直卖的鱼条数（紫/金鱼、不可入锅鱼、奇数落单鱼、按3星卖出的焕彩鱼） */
  directSoldFishCount: number;
  /** 已计价的鱼条数 */
  pricedCount: number;
  /** 未能匹配到价格表或名称未识别的鱼条数 */
  unpricedCount: number;
  /** 保留未计入变现的焕彩鱼条数 */
  excludedRadiantCount: number;
  /** 当前生效的时鱼汤倍率 */
  soupMultiplier: number;
  /** 生鱼直卖时薪（碎钱/小时，时长不足 30 秒为 0） */
  directCoinsPerHour: number;
  /** 时鱼汤方案时薪（碎钱/小时，时长不足 30 秒为 0） */
  soupCoinsPerHour: number;
  /** 分稀有度收益统计 */
  byRarity: Record<FishRarity, RarityProfitBreakdown>;
  /** 按直卖期望总收益降序排列的单鱼种明细 */
  rows: FishValuationRow[];
}

export function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

export function normalizeStarWeights(weights: StarWeights): { p1: number; p2: number; p3: number } {
  const s1 = Math.max(0, Number.isFinite(weights.star1) ? weights.star1 : 0);
  const s2 = Math.max(0, Number.isFinite(weights.star2) ? weights.star2 : 0);
  const s3 = Math.max(0, Number.isFinite(weights.star3) ? weights.star3 : 0);
  const total = s1 + s2 + s3;
  if (total <= 0) {
    return { p1: 0.65, p2: 0.3, p3: 0.05 };
  }
  return { p1: s1 / total, p2: s2 / total, p3: s3 / total };
}

export function getEffectiveSoupMultiplier(settings: FishingProfitSettings): number {
  if (settings.soupTier === 'custom') {
    return clampNumber(settings.customSoupMultiplier, 1, 5);
  }
  const tier = SOUP_PROFICIENCY_TIERS.find((item) => item.id === settings.soupTier);
  return tier ? tier.multiplier : 1.2;
}

export function getSoupTierDisplayLabel(settings: FishingProfitSettings): string {
  const mult = getEffectiveSoupMultiplier(settings);
  if (settings.soupTier === 'custom') {
    return i18n.t('stats.fishing.profit.customTier', { mult: mult.toFixed(2) });
  }
  const tier = SOUP_PROFICIENCY_TIERS.find((item) => item.id === settings.soupTier);
  const label = tier?.shortLabel ?? i18n.t('stats.fishing.profit.tiers.perfect.shortLabel');
  return `${label} ×${mult.toFixed(2)}`;
}

export function lookupFishPriceInfo(name: string, recordedRarity?: string | null): FishPriceInfo | null {
  const normalized = normalizeFishLookupName(name);
  if (!normalized) return null;
  const canonicalName = EXTRA_FISH_PRICE_ALIASES[normalized] ?? normalized;
  const entry = AQUATIC_PRICE_BY_NAME.get(canonicalName);
  if (!entry) return null;

  const sellPrices: readonly [number, number, number] =
    entry.sellPrices.length === 3
      ? entry.sellPrices
      : [entry.sellPrices[0], entry.sellPrices[0], entry.sellPrices[0]];

  return {
    canonicalName,
    entry,
    sellPrices,
    rarity: getFishRarity(name, recordedRarity),
    soupEligible: Boolean(entry.cookingTags?.includes('any_fish')),
  };
}

export function calcWeightedUnitPrice(
  sellPrices: readonly [number, number, number],
  weights: StarWeights,
): number {
  const { p1, p2, p3 } = normalizeStarWeights(weights);
  return sellPrices[0] * p1 + sellPrices[1] * p2 + sellPrices[2] * p3;
}

export function calcCoinsPerHour(coins: number, durationSecs: number): number {
  if (coins <= 0 || durationSecs < 30) return 0;
  return Math.round(coins / (durationSecs / 3600));
}

export function formatDough(amount: number): string {
  return Math.round(amount).toLocaleString(uiLanguage());
}

export function formatUnitDough(amount: number): string {
  const rounded = Math.round(amount * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded}` : rounded.toFixed(1);
}

export interface FishProfitInput {
  fish?: Record<string, number> | null;
  fishRarity?: Record<string, string> | null;
  radiantFish?: Record<string, number> | null;
  unidentifiedCatches?: number;
  durationSecs?: number;
}

export function estimateFishingProfit(
  input: FishProfitInput,
  settings: FishingProfitSettings = DEFAULT_FISHING_PROFIT_SETTINGS,
): FishingProfitEstimate {
  const soupMultiplier = getEffectiveSoupMultiplier(settings);
  const byRarity: Record<FishRarity, RarityProfitBreakdown> = {
    normal: { count: 0, directWeighted: 0, soupTotalWeighted: 0 },
    purple: { count: 0, directWeighted: 0, soupTotalWeighted: 0 },
    gold: { count: 0, directWeighted: 0, soupTotalWeighted: 0 },
  };

  let directWeighted = 0;
  let directMin = 0;
  let directMax = 0;
  let pricedCount = 0;
  let unpricedCount = Math.max(0, Math.floor(input.unidentifiedCatches ?? 0));
  let excludedRadiantCount = 0;

  const rows: FishValuationRow[] = [];

  interface CookableGroup {
    rowIndex: number;
    rarity: FishRarity;
    count: number;
    unitWeighted: number;
    unitMin: number;
    unitMax: number;
  }
  const cookableGroups: CookableGroup[] = [];

  for (const [name, rawQty] of Object.entries(input.fish ?? {})) {
    const qty = Math.floor(rawQty ?? 0);
    if (qty <= 0) continue;

    const info = lookupFishPriceInfo(name, input.fishRarity?.[name]);
    if (!info) {
      unpricedCount += qty;
      continue;
    }

    const radiantQty = Math.min(qty, Math.max(0, Math.floor(input.radiantFish?.[name] ?? 0)));
    const regularQty = qty - radiantQty;

    const unitWeighted = calcWeightedUnitPrice(info.sellPrices, settings.starWeights);
    const unitMin = info.sellPrices[0];
    const unitMax = info.sellPrices[2];

    let rowDirectWeighted = regularQty * unitWeighted;
    let rowDirectMin = regularQty * unitMin;
    let rowDirectMax = regularQty * unitMax;
    let billableCount = regularQty;

    if (radiantQty > 0) {
      if (settings.radiantPolicy === 'sell_star3') {
        rowDirectWeighted += radiantQty * unitMax;
        rowDirectMin += radiantQty * unitMax;
        rowDirectMax += radiantQty * unitMax;
        billableCount += radiantQty;
      } else {
        excludedRadiantCount += radiantQty;
      }
    }

    pricedCount += billableCount;
    directWeighted += rowDirectWeighted;
    directMin += rowDirectMin;
    directMax += rowDirectMax;

    byRarity[info.rarity].count += billableCount;
    byRarity[info.rarity].directWeighted += rowDirectWeighted;
    byRarity[info.rarity].soupTotalWeighted += rowDirectWeighted;

    const canCookRegular =
      regularQty > 0 &&
      info.soupEligible &&
      (settings.soupScope === 'all_eligible' || info.rarity === 'normal');

    if (canCookRegular) {
      cookableGroups.push({
        rowIndex: rows.length,
        rarity: info.rarity,
        count: regularQty,
        unitWeighted,
        unitMin,
        unitMax,
      });
    }

    rows.push({
      name,
      canonicalName: info.canonicalName,
      rarity: info.rarity,
      count: qty,
      radiantCount: radiantQty,
      billableCount,
      soupNetGain: 0,
      soupEligible: info.soupEligible,
      unitWeighted,
      unitMin,
      unitMax,
      directWeighted: rowDirectWeighted,
      directMin: rowDirectMin,
      directMax: rowDirectMax,
    });
  }

  // Pair cookable fish into 2-fish 时鱼汤 pots; if total cookable count is odd,
  // leave the single lowest-value cookable fish for raw direct sale.
  const totalCookableCount = cookableGroups.reduce((sum, g) => sum + g.count, 0);
  const soupPotCount = Math.floor(totalCookableCount / 2);
  const cookedFishCount = soupPotCount * 2;
  let leftoverToSkip = totalCookableCount - cookedFishCount; // 0 or 1

  let cookedBaseWeighted = 0;
  let cookedBaseMin = 0;
  let cookedBaseMax = 0;

  if (cookedFishCount > 0) {
    // Sort ascending by weighted unit price so any 1-fish remainder comes from the cheapest fish
    cookableGroups.sort((a, b) => a.unitWeighted - b.unitWeighted);
    for (const group of cookableGroups) {
      const skipped = Math.min(group.count, leftoverToSkip);
      leftoverToSkip -= skipped;
      const used = group.count - skipped;
      if (used <= 0) continue;
      const baseW = used * group.unitWeighted;
      cookedBaseWeighted += baseW;
      cookedBaseMin += used * group.unitMin;
      cookedBaseMax += used * group.unitMax;
      rows[group.rowIndex].soupNetGain = baseW * (soupMultiplier - 1);
      byRarity[group.rarity].soupTotalWeighted += rows[group.rowIndex].soupNetGain;
    }
  }

  const soupOnlyWeighted = cookedBaseWeighted * soupMultiplier;
  const soupNetGainWeighted = cookedBaseWeighted * (soupMultiplier - 1);
  const soupStrategyWeighted = directWeighted + soupNetGainWeighted;
  const soupStrategyMin = directMin + cookedBaseMin * (soupMultiplier - 1);
  const soupStrategyMax = directMax + cookedBaseMax * (soupMultiplier - 1);
  const directSoldFishCount = Math.max(0, pricedCount - cookedFishCount);

  rows.sort((a, b) => b.directWeighted - a.directWeighted || b.count - a.count || a.name.localeCompare(b.name, uiLanguage()));

  const durationSecs = input.durationSecs ?? 0;

  return {
    directWeighted,
    directMin,
    directMax,
    soupStrategyWeighted,
    soupStrategyMin,
    soupStrategyMax,
    soupNetGainWeighted,
    soupPotCount,
    cookedFishCount,
    soupOnlyWeighted,
    directSoldFishCount,
    pricedCount,
    unpricedCount,
    excludedRadiantCount,
    soupMultiplier,
    directCoinsPerHour: calcCoinsPerHour(directWeighted, durationSecs),
    soupCoinsPerHour: calcCoinsPerHour(soupStrategyWeighted, durationSecs),
    byRarity,
    rows,
  };
}

export function loadFishingProfitSettings(): FishingProfitSettings {
  try {
    const raw = localStorage.getItem(FISHING_PROFIT_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_FISHING_PROFIT_SETTINGS, starWeights: { ...DEFAULT_STAR_WEIGHTS } };
    const parsed = JSON.parse(raw) as Partial<FishingProfitSettings> | null;
    if (!parsed || typeof parsed !== 'object') {
      return { ...DEFAULT_FISHING_PROFIT_SETTINGS, starWeights: { ...DEFAULT_STAR_WEIGHTS } };
    }
    const w = parsed.starWeights;
    const starWeights: StarWeights =
      w && typeof w === 'object'
        ? {
            star1: clampNumber(Number(w.star1), 0, 100),
            star2: clampNumber(Number(w.star2), 0, 100),
            star3: clampNumber(Number(w.star3), 0, 100),
          }
        : { ...DEFAULT_STAR_WEIGHTS };
    const validTiers: SoupProficiencyTier[] = ['beginner', 'proficient', 'skilled', 'perfect', 'custom'];
    const soupTier: SoupProficiencyTier =
      parsed.soupTier && validTiers.includes(parsed.soupTier)
        ? parsed.soupTier
        : DEFAULT_FISHING_PROFIT_SETTINGS.soupTier;
    const customSoupMultiplier = clampNumber(
      Number(parsed.customSoupMultiplier ?? DEFAULT_FISHING_PROFIT_SETTINGS.customSoupMultiplier),
      1,
      5,
    );
    const soupScope: SoupScope =
      parsed.soupScope === 'all_eligible' ? 'all_eligible' : 'normal_only';
    const radiantPolicy: RadiantPolicy =
      parsed.radiantPolicy === 'sell_star3' ? 'sell_star3' : 'keep';

    return {
      starWeights,
      soupTier,
      customSoupMultiplier,
      soupScope,
      radiantPolicy,
    };
  } catch {
    return { ...DEFAULT_FISHING_PROFIT_SETTINGS, starWeights: { ...DEFAULT_STAR_WEIGHTS } };
  }
}

export function saveFishingProfitSettings(settings: FishingProfitSettings): void {
  try {
    localStorage.setItem(FISHING_PROFIT_STORAGE_KEY, JSON.stringify(settings));
    window.dispatchEvent(new Event(FISHING_PROFIT_STORAGE_KEY));
  } catch {
    // Ignore unavailable storage (private mode / quota exceeded)
  }
}
