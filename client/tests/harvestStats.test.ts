import { describe, expect, it } from 'vitest';
import { DEFAULT_FISHING_PROFIT_SETTINGS } from '../src/utils/fishingProfit';
import { reconcileStaleRunningDays } from '../src/utils/fishingSessionStatus';
import {
  buildHarvestStatsApiPath,
  buildHarvestStatsExportFilename,
  countHarvestMapByRarity,
  estimateHarvestProfit,
  getHarvestSpeciesRarity,
  lookupHarvestPriceInfo,
  mergeStatsAccounts,
  type HarvestDayDoc,
} from '../src/utils/harvestStats';
import { explorationFeatures } from '../src/types/exploration';

describe('harvestStats utilities', () => {
  it('resolves coastal and terrestrial species prices and rarities from material_prices.json', () => {
    const crab = lookupHarvestPriceInfo('草莓蟹', 'shore');
    expect(crab).not.toBeNull();
    expect(crab?.rarity).toBe('purple');
    expect(crab?.sellPrices).toHaveLength(3);

    const melo = lookupHarvestPriceInfo('椰子螺', 'shore');
    expect(melo).not.toBeNull();
    expect(melo?.rarity).toBe('gold');
    expect(melo?.sellPrices).toEqual([220, 242, 286]);

    const beetle = lookupHarvestPriceInfo('独角仙', 'insect');
    expect(beetle).not.toBeNull();
    expect(beetle?.rarity).toBe('purple');
    expect(beetle?.sellPrices).toEqual([36, 40, 47]);

    expect(getHarvestSpeciesRarity('步甲虫', 'insect')).toBe('normal');
    expect(lookupHarvestPriceInfo('草鱼', 'insect')).toBeNull();
  });

  it('estimates direct-sell profit with star weights and radiant policy', () => {
    const keepEstimate = estimateHarvestProfit(
      'insect',
      {
        species: { 独角仙: 2, 步甲虫: 1 },
        radiantSpecies: { 独角仙: 1 },
        durationSecs: 1800,
      },
      { ...DEFAULT_FISHING_PROFIT_SETTINGS, radiantPolicy: 'keep' },
    );
    expect(keepEstimate.pricedCount).toBe(2); // 1 normal 独角仙 + 1 步甲虫 (1 radiant kept)
    expect(keepEstimate.radiantKeptCount).toBe(1);
    expect(keepEstimate.directMin).toBe(36 + 15);
    expect(keepEstimate.directMax).toBe(47 + 20);

    const sellEstimate = estimateHarvestProfit(
      'insect',
      {
        species: { 独角仙: 2, 步甲虫: 1 },
        radiantSpecies: { 独角仙: 1 },
      },
      { ...DEFAULT_FISHING_PROFIT_SETTINGS, radiantPolicy: 'sell_star3' },
    );
    expect(sellEstimate.pricedCount).toBe(3);
    expect(sellEstimate.radiantSoldCount).toBe(1);
    expect(sellEstimate.directMin).toBe(36 + 47 + 15);
  });

  it('counts rarities, builds API paths, and merges accounts across fishing and harvest ledgers', () => {
    const counts = countHarvestMapByRarity({ 椰子螺: 2, 豆形拳蟹: 3 }, 'shore');
    expect(counts.gold).toBe(2);
    expect(counts.purple).toBe(3);

    expect(buildHarvestStatsApiPath('/harvest-stats', 'CN:123456')).toBe(
      '/harvest-stats?accountKey=CN%3A123456',
    );
    expect(buildHarvestStatsApiPath('/harvest-stats/clear', 'CN:123456', 'shore')).toBe(
      '/harvest-stats/clear?accountKey=CN%3A123456&kind=shore',
    );
    expect(buildHarvestStatsExportFilename('insect', 'CN:123456', '2026-12-13')).toBe(
      'obsyc-insect-stats-CN-123456-2026-12-13.json',
    );

    const merged = mergeStatsAccounts(
      [{ key: 'CN:100', uid: '100', label: 'UID 100', days_count: 3, updated_at: '2026-12-12T10:00:00Z' }],
      [
        { key: 'CN:100', uid: '100', label: 'UID 100', days_count: 5, updated_at: '2026-12-13T10:00:00Z' },
        { key: 'CN:200', uid: '200', label: 'UID 200', days_count: 1, updated_at: '2026-12-11T10:00:00Z' },
      ],
    );
    expect(merged).toHaveLength(2);
    const acc100 = merged.find((a) => a.key === 'CN:100');
    expect(acc100?.days_count).toBe(5);
    expect(acc100?.updated_at).toBe('2026-12-13T10:00:00Z');
  });

  it('registers AssistHarvestStats in explorationFeatures enabled by default', () => {
    const feat = explorationFeatures.find((f) => f.key === 'AssistHarvestStats');
    expect(feat).toBeDefined();
    expect(feat?.defaultValue).toBe(true);
  });

  it('reconciles stale running harvest sessions on read while keeping the newest running session', () => {
    const days: Record<string, HarvestDayDoc> = {
      '2026-12-12': {
        sessions: [
          {
            id: 'shore-old',
            session_id: 'shore-old',
            kind: 'shore',
            started_at: '2026-12-12T20:00:00+08:00',
            updated_at: '2026-12-12T20:18:00+08:00',
            ended_at: null,
            duration_secs: 1080,
            status: 'running',
            catches: 4,
          },
        ],
      },
      '2026-12-13': {
        sessions: [
          {
            id: 'shore-live',
            session_id: 'shore-live',
            kind: 'shore',
            started_at: '2026-12-13T10:00:00+08:00',
            updated_at: '2026-12-13T10:12:00+08:00',
            ended_at: null,
            duration_secs: 720,
            status: 'running',
            catches: 2,
          },
        ],
      },
    };

    const reconciled = reconcileStaleRunningDays(days);
    expect(reconciled['2026-12-12'].sessions?.[0]?.status).toBe('interrupted');
    expect(reconciled['2026-12-12'].sessions?.[0]?.ended_at).toBe('2026-12-12T20:18:00+08:00');
    expect(reconciled['2026-12-13'].sessions?.[0]?.status).toBe('running');
    expect(reconciled['2026-12-13'].sessions?.[0]?.ended_at).toBeNull();
  });
});
