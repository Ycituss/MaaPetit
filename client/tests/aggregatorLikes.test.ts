import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { aggregatorLikeKey, optimisticAggregatorLikeCount, rollbackAggregatorLikeCount } from '@/records/aggregator';
import { MAX_LIKES } from '@/records/aggregator/likes';
import { keepLike, savedLikes } from '@/records/aggregator/store';
import { preparePublicationStore } from '@/services/publicationStore';

const values = new Map<string, string>();
const host = vi.hoisted(() => ({ prepare: vi.fn() }));
vi.mock('@/utils/backendApi', () => ({ apiPost: host.prepare }));

beforeEach(() => {
  values.clear();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
    removeItem: (key: string) => void values.delete(key),
  });
});
afterEach(() => vi.unstubAllGlobals());

describe('aggregator likes', () => {
  it('toggles a channel item and keeps state scoped to the client token', () => {
    const key = aggregatorLikeKey('shop', 'item-1');
    keepLike('token-a', key, true);
    expect([savedLikes('token-a'), savedLikes('token-b')]).toEqual([new Set([key]), new Set()]);
    keepLike('token-a', key, false);
    expect(savedLikes('token-a')).toEqual(new Set());
  });

  it('contains blocked local storage and malformed data', () => {
    vi.stubGlobal('localStorage', { getItem: () => '{bad json', setItem: () => { throw new Error('storage blocked'); } });
    expect(savedLikes('token')).toEqual(new Set());
    expect(() => keepLike('token', 'shop:item', true)).not.toThrow();
  });

  it('remembers so many, the newest', () => {
    values.set('obsyc.aggregator.liked-items.token', JSON.stringify([...Array.from({ length: MAX_LIKES }, (_, i) => `shop:${i}`), 5, null]));
    keepLike('token', 'shop:new', true);
    const likes = [...savedLikes('token')];
    expect([likes.length, likes[0], likes.at(-1)]).toEqual([MAX_LIKES, 'shop:1', 'shop:new']);
  });

  it('come along when the host gives the client a name of its own', async () => {
    vi.stubGlobal('window', { isSecureContext: true });
    keepLike('legacy-client', 'shop:a', true);
    values.set('obsyc.aggregator.clientToken', '"legacy-client"');
    const clientToken = 'a'.repeat(32), channels = ['shop_items', 'vegetable_prices', 'featured_flowers', 'consignment_items', 'wanted_items'];
    host.prepare.mockResolvedValue({ clientToken, owners: Object.fromEntries(channels.map((channel) => [channel, { windowKey: '', tokens: {} }])) });
    await preparePublicationStore();
    expect([savedLikes(clientToken), savedLikes('legacy-client')]).toEqual([new Set(['shop:a']), new Set()]);
  });

  it('rolls back only the like-count delta that was actually applied', () => {
    const unchanged = optimisticAggregatorLikeCount(0, true);
    expect(unchanged).toEqual({ next: 0, appliedDelta: 0 });
    expect(rollbackAggregatorLikeCount(unchanged.next, unchanged.appliedDelta)).toBe(0);

    const removed = optimisticAggregatorLikeCount(4, true);
    expect(rollbackAggregatorLikeCount(removed.next, removed.appliedDelta)).toBe(4);
    const added = optimisticAggregatorLikeCount(4, false);
    expect(rollbackAggregatorLikeCount(added.next, added.appliedDelta)).toBe(4);
  });
});
