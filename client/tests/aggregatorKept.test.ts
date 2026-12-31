/** The small things that the page of 聚合站 keeps: whom the player has offered to help, how the list is shown, and the key that reads the shop */
import { beforeEach, expect, it, vi } from 'vitest';
import { keepOffer, keepShopHotkey, keepViewMode, savedOffers, savedShopHotkey, savedViewMode } from '@/records/aggregator/store';

const values = new Map<string, string>();
beforeEach(() => {
  values.clear();
  vi.stubGlobal('localStorage', { getItem: (key: string) => values.get(key) ?? null, setItem: (key: string, value: string) => values.set(key, value) });
});

it('notes each post once, by an id that can be one', () => {
  expect(savedOffers()).toEqual([]);
  expect(['safe-id', '../bad', 'other', 'safe-id'].map((id) => keepOffer(id, true)).at(-1)).toEqual(['safe-id', 'other']);
  expect(savedOffers()).toEqual(['safe-id', 'other']);
  expect(keepOffer('safe-id', false)).toEqual(['other']);
  expect(savedOffers()).toEqual(['other']);
});

it('keeps the view and the key as plain words, as earlier releases did', () => {
  expect([savedViewMode(), savedShopHotkey()]).toEqual(['card', 'F8']);
  keepViewMode('list');
  expect(keepShopHotkey(' Ctrl+F9 ')).toBe('Ctrl+F9');
  expect(Object.fromEntries(values)).toEqual({ 'obsyc.aggregator.viewMode': 'list', 'obsyc.aggregator.shopOcrHotkey': 'Ctrl+F9' });
  expect([savedViewMode(), savedShopHotkey()]).toEqual(['list', 'Ctrl+F9']);
  expect(keepShopHotkey(' ')).toBe('F8');
  values.set('obsyc.aggregator.viewMode', 'something new');
  values.set('obsyc.aggregator.shopOcrHotkey', 'x'.repeat(33));
  expect([savedViewMode(), savedShopHotkey()]).toEqual(['card', 'F8']);
});

it('goes on where the browser keeps nothing', () => {
  const refuse = () => { throw new Error('blocked'); };
  vi.stubGlobal('localStorage', { getItem: refuse, setItem: refuse });
  expect([savedOffers(), savedViewMode(), savedShopHotkey(), keepShopHotkey('F7')]).toEqual([[], 'card', 'F8', 'F7']);
  // The page shows that he has offered, until it is closed
  expect(keepOffer('id', true)).toEqual(['id']);
  expect(() => keepViewMode('list')).not.toThrow();
});
