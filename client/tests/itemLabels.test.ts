import { afterEach, describe, expect, it, vi } from 'vitest';
import { consumeLabelLines, labelSnapshot } from '@/services/itemLabels';
import { labelFamilies, pairCount, pairRoutes } from '@/features/assist/labelPairs';
import { FLOWER_FAMILIES, getFamilyRecipes, getFlowerQualityIndex, getFlowerZhDisplayName } from '@/catalog/flowerHybrid';

const prefix = '__OBSYC_LABELS_V1__';

describe('resident flower observations', () => {
  afterEach(() => {
    consumeLabelLines(prefix + 'null');
  });

  it('separates the snapshot from batched logs and clears it on stop', () => {
    const packet = {
      stock: { 青雏菊株: 3 },
      state: 'E',
      toggle: 1,
      labels: 1,
      complete: true,
      hover: false,
      unsaved: false,
      keys: [],
    };
    expect(consumeLabelLines('before\n' + prefix + JSON.stringify(packet) + '\nafter')).toBe('before\nafter');
    expect(labelSnapshot()).toEqual(packet);
    consumeLabelLines(prefix + '{');
    expect(consumeLabelLines('kept\r\npartial output' + prefix + 'null\r\nnext')).toBe('kept\nnext');
    expect(labelSnapshot()).toEqual(packet);
    consumeLabelLines(prefix + 'null');
    expect(labelSnapshot()).toBeNull();
  });

  it('drops a stalled worker and rejects malformed observations', () => {
    vi.useFakeTimers();
    try {
      const packet = {
        state: 'E',
        labels: 0,
        toggle: 0,
        hover: false,
        complete: false,
        unsaved: false,
        keys: [],
      };
      consumeLabelLines(prefix + JSON.stringify({ ...packet, stock: { x: -2 } }));
      expect(labelSnapshot()).toBeNull();
      const line = prefix + JSON.stringify({ ...packet, stock: {} });
      consumeLabelLines(line);
      vi.advanceTimersByTime(6000);
      consumeLabelLines(line);
      vi.advanceTimersByTime(6000);
      expect(labelSnapshot()).not.toBeNull();
      vi.advanceTimersByTime(3000);
      expect(labelSnapshot()).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it('counts all planner routes plus the trial cross in descending quality without reserving shared parents', () => {
    expect(labelFamilies.map(family => family.id)).toContain('petunia');
    let count = 0;
    for (const { id } of labelFamilies) {
      let prior = 3;
      for (const route of pairRoutes(id)) {
        const quality = getFlowerQualityIndex(id, route.result);
        expect(quality).toBeLessThanOrEqual(prior);
        prior = quality;
        const a = getFlowerZhDisplayName(id, route.parentA);
        const b = getFlowerZhDisplayName(id, route.parentB);
        const stock = {
          [a + '株']: 3,
          [a + (id === 'winter_adonis' ? '苞' : '花苞')]: 4,
          [a + '种子']: 6,
          [a]: 99,
        };
        if (a !== b) stock[b + '株'] = 8;
        expect(pairCount(stock, route, false)).toBe(a === b ? 3 : 7);
        expect(pairCount(stock, route, true)).toBe(a === b ? 6 : 8);
        count++;
      }
    }
    const plannerCount = FLOWER_FAMILIES.reduce((sum, family) => sum + getFamilyRecipes(family.id).length, 0);
    expect(count).toBe(plannerCount + 1);
  });

  it('distinguishes a missing, uncertain, depleted and replenished stack', () => {
    const routes = pairRoutes('bellflower').filter(r => r.result === 'starlace');
    const cross = routes.find(r => r.parentA !== r.parentB)!;
    expect(routes).toHaveLength(2);
    const stock = { 绯粉风铃草株: -1, 淡蓝风铃草花苞: 1, 绯粉风铃草种子: 2 };
    expect(pairCount({}, cross, false)).toBeNull();
    expect(pairCount(stock, cross, false)).toBeNull();
    expect(pairCount(stock, cross, true)).toBe(1);
    stock.绯粉风铃草株 = 0;
    expect(pairCount(stock, cross, false)).toBe(0);
    stock.绯粉风铃草株 = 1;
    expect(pairCount(stock, cross, false)).toBe(1);
  });
});
