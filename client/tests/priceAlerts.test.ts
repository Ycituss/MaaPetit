/** 目标菜价提醒: which prices are reached, what is asked of the site and what is noted. When it looks is in `subscriptionChecks.test.ts` */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AggregatorSource } from '@/catalog/aggregatorSource';
import { aggregatorWindowKey, CROP_PRICE_RANGES, type AggregatorItem } from '@/catalog/listing';
import { usePriceAlertChecks } from '@/flows/priceAlerts';
import type { Check, Delivered, SubscriptionCheck } from '@/flows/subscriptionChecks';
import i18n from '@/i18n';
import { MAX_PRICES_PER_MESSAGE, nextMessage, reachedPrices, type PriceAlert } from '@/records/priceAlerts';
import { eachCropOnce, MAX_STAR_CODES_PER_PRICE, readPriceAlert } from '@/records/priceAlerts/priceAlerts';
import { addPriceAlert, readPriceAlerts, removePriceAlert, setPriceTarget } from '@/records/priceAlerts/store';

const caught = vi.hoisted(() => ({ policy: undefined as unknown, fetch: vi.fn() }));
vi.mock('@/flows/subscriptionChecks', async (original) => ({
  ...await original<typeof import('@/flows/subscriptionChecks')>(),
  useSubscriptionCheck: (policy: unknown) => { caught.policy = policy; },
}));
vi.mock('@/services/aggregatorService', async (original) => ({ ...await original<object>(), aggregatorFetch: caught.fetch }));
vi.mock('@/utils/hostClient', async () => (await import('./stubs/marksHost')).withMarks({}));

usePriceAlertChecks();
const policy = caught.policy as SubscriptionCheck<readonly PriceAlert[]>;
const KEY = 'obsyc.aggregator.vegetablePriceSubscriptions';
const NOW = Date.parse('2026-12-14T13:00:00+08:00');
const WINDOW = aggregatorWindowKey('vegetable_prices', NOW);
let saved = '[]';
/** The browser keeps nothing any more */
let full = false;
const keep = (...alerts: object[]) => { saved = JSON.stringify(alerts); };
const kept = () => JSON.parse(saved) as PriceAlert[];

beforeEach(async () => {
  await i18n.changeLanguage('zh-CN');
  vi.useFakeTimers({ toFake: ['Date'], now: NOW });
  saved = '[]';
  full = false;
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => (key === KEY ? saved : null),
    setItem: (key: string, value: string) => { if (full) throw new Error('quota exceeded'); if (key === KEY) saved = value; },
  });
  caught.fetch.mockReset();
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const wheat = { id: 'wheat', crop: '小麦', target: 18 };
const tomato = { id: 'tomato', crop: '番茄', target: 18 };
const offers = (...prices: (string | [prices: string, star_code: string])[]): AggregatorItem[] =>
  prices.map((offer, id) => (typeof offer === 'string' ? { id, crops_data: offer } : { id, crops_data: offer[0], star_code: offer[1] }));

describe('the alerts', () => {
  it('are one for each crop, at a price that it can have', () => {
    expect(['大蒜', '火龙果', '百香果', '蓝莓'].map((crop) => addPriceAlert(crop, 18))).toEqual(['added', 'added', 'added', 'added']);
    expect([addPriceAlert('蓝莓', 20), addPriceAlert('unknown', 18), addPriceAlert('小麦', 25), addPriceAlert('小麦', 12.5)]).toEqual(['duplicate', 'invalid', 'invalid', 'invalid']);
    const [blueberry] = readPriceAlerts();
    expect(blueberry).toEqual({ id: expect.any(String), crop: '蓝莓', target: 18 });
    expect(removePriceAlert(blueberry.id)).toBe(true);
    expect(readPriceAlerts().map(({ crop }) => crop)).toEqual(['百香果', '火龙果', '大蒜']);
  });

  it('go out for a new price also when they went out today', () => {
    keep({ ...wheat, lastNotifiedWindow: WINDOW, lastNotifiedPrice: 24 }, tomato);
    expect(setPriceTarget('wheat', 20)).toBe(true);
    expect(kept()).toEqual([{ ...wheat, target: 20 }, tomato]);
  });

  it('say so when they could not be kept, and read what earlier releases saved', () => {
    keep({ id: 'one', crop: '小麦' }, { id: 'duplicate', crop: '小麦', target: 18 }, { id: 'bad', crop: 'unknown' }, { id: 'all', crop: null });
    expect(readPriceAlerts()).toEqual([{ id: 'one', crop: '小麦', target: 24 }]);
    full = true;
    expect([addPriceAlert('番茄', 18), setPriceTarget('one', 20), removePriceAlert('one')]).toEqual(['unsaved', false, false]);
    vi.stubGlobal('localStorage', { getItem: () => '{bad', setItem: () => undefined });
    expect(readPriceAlerts()).toEqual([]);
  });

  it('take only a number for the price they went out for, and no target out of range', () => {
    for (const lastNotifiedPrice of [null, '', false]) expect(readPriceAlert({ ...wheat, lastNotifiedPrice })).toEqual(wheat);
    expect(readPriceAlert({ ...tomato, lastNotifiedPrice: 24 })).toEqual({ ...tomato, lastNotifiedPrice: 24 });
    for (const target of [11, 45.1, 49, '45']) expect(readPriceAlert({ id: 'target', crop: '土豆', target })).toBeNull();
    // A name that one with another crop has already taken does not count, nor for its crop
    expect(eachCropOnce([wheat, { ...tomato, id: 'wheat' }, tomato])).toEqual([wheat, tomato]);
  });
});

describe('which prices are reached', () => {
  it('finds the maximum for each selected crop and limits unique star codes', () => {
    const listings = [
      ...offers(['小麦:24,番茄:48', 'AB12CD34'], ['小麦:18,胡萝卜:48', 'EF56GH78'], ['草莓:47', 'JK12LM34'], ['胡萝卜:48', 'invalid'], ['小麦:24,番茄:48', 'ST12UV34'], ['小麦:24,番茄:48', 'WX56YZ78'], ['小麦:24', 'QQ56YZ78']),
      { id: 'over', star_code: 'NO56PQ78', status: 'sold_out', crops_data: '番茄:48' },
    ];
    expect(MAX_STAR_CODES_PER_PRICE).toBe(3);
    expect(reachedPrices([wheat, tomato], listings, NOW)).toEqual([
      { alert: wheat, windowKey: WINDOW, price: 24, starCodes: ['AB12CD34', 'ST12UV34', 'WX56YZ78'] },
      { alert: tomato, windowKey: WINDOW, price: 48, starCodes: ['AB12CD34', 'ST12UV34', 'WX56YZ78'] },
    ]);
  });

  it('takes the star codes of all servers, and leaves out what is none', () => {
    const [reached] = reachedPrices([tomato], [...offers(['番茄:48', 'ASIA-XCRREENR'], ['番茄:48', ' us-abcd1234 '], ['番茄:48', 'invalid'], ['番茄:48', '12345678']), { id: 9, star_code: '', starCode: 'AB12CD34', crops_data: '番茄:48' }], NOW);
    expect(reached.starCodes).toEqual(['ASIA-XCRREENR', 'US-ABCD1234', 'AB12CD34']);
  });

  it('accepts equality and higher prices, also where the crop stands in fields of its own', () => {
    const reached = (price: number) => reachedPrices([{ id: 'target', crop: '土豆', target: 45 }], [{ id: 1, related_name: '土豆', related_value: price }], NOW).length;
    expect([reached(44), reached(45), reached(46)]).toEqual([0, 1, 1]);
  });

  it('is said once for the prices of a day, and again for the next ones, on each server by itself', () => {
    const said = { ...wheat, lastNotifiedWindow: WINDOW, lastNotifiedPrice: 18 };
    const reached = (at: number, source?: AggregatorSource) => reachedPrices([said], offers('小麦:24'), at, source).length;
    expect([reached(NOW), reached(Date.parse('2026-12-14T20:30:00+08:00')), reached(NOW, 'gameta_us')]).toEqual([0, 1, 1]);
  });

  it('goes into messages of five, without the alerts that are gone or have changed', () => {
    const alerts = ['小麦', '辣椒', '水稻', '番茄', '菠萝', '卷心菜'].map((crop, i) => ({ id: `id-${i}`, crop, target: 24 }));
    const reached = alerts.map((alert) => ({ alert, windowKey: 'window', price: 24, starCodes: [] }));
    const ids = ({ batch, hasMore }: ReturnType<typeof nextMessage>) => [batch.map(({ alert }) => alert.id), hasMore];
    expect(ids(nextMessage(reached.slice(0, 2), alerts.slice(1, 2)))).toEqual([['id-1'], false]);
    expect(ids(nextMessage(reached, alerts.slice(1)))).toEqual([['id-1', 'id-2', 'id-3', 'id-4', 'id-5'], false]);
    expect(ids(nextMessage(reached, alerts))).toEqual([['id-0', 'id-1', 'id-2', 'id-3', 'id-4'], true]);
    expect(MAX_PRICES_PER_MESSAGE).toBe(5);
    expect(ids(nextMessage(reached.slice(0, 1), [{ ...alerts[0], target: 25 }]))).toEqual([[], false]);
  });
});

/** The site names these prices, and the first page of all of them has only a part when there are `more` */
const site = (listings: AggregatorItem[], { more = false, windowKey = WINDOW, stale = false } = {}) => caught.fetch.mockImplementation(async ({ crop }) => (
  { endpoint: 'vegetable_prices', stale, windowKey, data: { items: crop ? offers(`${crop}:24`) : listings, hasMore: more, pagination: { page: 1, limit: 100, total: more ? 4001 : listings.length } } }));

/** Looks once. Gives what was sent and whether it is to look again soon */
async function look({ answer = true as Delivered, source = 'cn' as AggregatorSource, current = () => true } = {}) {
  const messages: string[] = [];
  const alerts = policy.due(NOW);
  const check: Check = { source, checkedAt: NOW, requestId: 'request', current, submit: async (_title, content) => { messages.push(content); return answer; } };
  return { messages, then: alerts && await policy.run(alerts, check) };
}

describe('what is done about it', () => {
  it('says which crop, for how much and where, in the language of the UI', async () => {
    keep(wheat, tomato);
    site(offers(['小麦:24,番茄:48', 'AB12CD34'], ['番茄:48', 'EF56GH78']));
    expect(await look()).toEqual({ messages: ['小麦 · 已达目标价：报价 24 碎钱\n星空码：AB12CD34\n\n番茄 · 已达目标价：报价 48 碎钱\n星空码：AB12CD34、EF56GH78'], then: 'done' });
    await i18n.changeLanguage('vi-VN');
    keep(tomato);
    site(offers('番茄:48'));
    const say = (key: string) => i18n.t(`aggregator.priceSubscriptions.${key}`);
    expect((await look()).messages).toEqual([`Cà Chua · ${say('targetReached')}：${say('price')} 48 ${i18n.t('aggregator.currency')}\n${say('noStarCodes')}`]);
  });

  it.each(['network', 'stale', 'window'])('says nothing after a %s failure, and looks again', async (failure) => {
    keep(wheat, tomato);
    if (failure === 'network') caught.fetch.mockRejectedValue(new Error('offline'));
    else site(offers('小麦:24,番茄:48'), failure === 'stale' ? { stale: true } : { windowKey: 'old' });
    expect(await look()).toEqual({ messages: [], then: 'retry' });
    expect(caught.fetch).toHaveBeenCalledTimes(1);
  });

  it('asks for a crop by itself when there are more offers than were read', async () => {
    keep(wheat, tomato);
    site(offers('番茄:48'), { more: true });
    expect((await look()).messages[0]).toMatch(/番茄 [\s\S]*小麦 /);
    expect(caught.fetch.mock.calls.filter(([{ crop }]) => crop).map(([request]) => request)).toEqual([{ endpoint: 'vegetable_prices', crop: '小麦', sort: 'price', order: 'desc', page: 1, limit: 10 }]);
  });

  it('notes it before the message goes, and takes the note back only when it was certainly refused', async () => {
    const before = { ...wheat, lastNotifiedWindow: `${WINDOW}:gameta_us`, lastNotifiedPrice: 20 };
    const noted = { ...wheat, lastNotifiedWindow: WINDOW, lastNotifiedPrice: 24, otherWindows: [`${WINDOW}:gameta_us`] };
    site(offers('小麦:24'));
    keep(before);
    expect((await look()).then).toBe('done');
    expect(kept()).toEqual([noted]);
    // For these prices there is nothing to look for any more
    expect(await look()).toEqual({ messages: [], then: 'done' });
    expect(caught.fetch).toHaveBeenCalledTimes(1);
    keep(before);
    expect((await look({ answer: 'unconfirmed' })).then).toBe('done');
    expect(kept()).toEqual([{ ...noted, pendingRequestId: 'request' }]);
    keep(before);
    expect((await look({ answer: false })).then).toBe('retry');
    expect(kept()).toEqual([before]);
  });

  it('looks again soon when more is to be said than goes into one message', async () => {
    const crops = Object.entries(CROP_PRICE_RANGES).slice(0, 6);
    keep(...crops.map(([crop, [, max]]) => ({ id: crop, crop, target: max })));
    site(offers(crops.map(([crop, [, max]]) => `${crop}:${max}`).join(',')));
    const first = await look();
    expect([first.messages[0].split('\n\n'), first.then]).toEqual([expect.objectContaining({ length: 5 }), 'retry']);
    expect((await look()).messages[0]).toMatch(new RegExp(`^${crops[5][0]} `));
  });
});
