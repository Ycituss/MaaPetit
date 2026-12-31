import { afterEach, expect, it, vi } from 'vitest';
import { getAggregatorClientToken, getAggregatorOwnerTokens, preparePublicationStore } from '../src/services/publicationStore';

const host = vi.hoisted(() => vi.fn());
vi.mock('@tauri-apps/api/core', () => ({ invoke: host }));
vi.mock('../src/utils/paths', () => ({ isTauri: () => true }));

function seed() {
  const values = new Map([
    ['obsyc.aggregator.clientToken', '"legacy-client"'],
    ['obsyc.aggregator.owners.wanted_items', JSON.stringify({ windowKey: '', tokens: { a: 'legacy-owner' } })],
    ['obsyc.aggregator.liked-items.legacy-client', '["wanted:a"]'],
  ]);
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
    removeItem: (key: string) => values.delete(key),
  });
  return values;
}
const reply = {
  clientToken: 'a'.repeat(32),
  owners: Object.fromEntries(['shop_items', 'vegetable_prices', 'consignment_items', 'featured_flowers', 'wanted_items']
    .map(channel => [channel, { windowKey: '', tokens: channel === 'wanted_items' ? { a: 'b'.repeat(32) } : {} }])),
};

afterEach(() => { vi.unstubAllGlobals(); host.mockReset(); });

it('keeps the original until verified and coalesces concurrent retries', async () => {
  const values = seed();
  host.mockRejectedValueOnce(new Error('locked')).mockResolvedValueOnce(reply);
  await expect(preparePublicationStore()).rejects.toThrow('locked');
  expect(values.size).toBe(3);
  expect(getAggregatorClientToken()).toBe('');
  await Promise.all([preparePublicationStore(), preparePublicationStore()]);
  expect(host).toHaveBeenCalledTimes(2);
  expect([...values]).toEqual([['obsyc.aggregator.liked-items.' + reply.clientToken, '["wanted:a"]']]);
  expect(getAggregatorOwnerTokens('wanted_items')).toEqual({ a: 'b'.repeat(32) });
});

it('leaves the original when the local index cannot be verified', async () => {
  const values = seed();
  host.mockResolvedValue(reply);
  localStorage.setItem = () => {};
  await expect(preparePublicationStore()).rejects.toThrow('verify');
  expect(values.size).toBe(3);
  expect(getAggregatorOwnerTokens('wanted_items')).toEqual({});
});
