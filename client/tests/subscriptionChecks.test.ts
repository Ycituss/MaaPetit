import { evidence } from './deliveryEvidence';
import { aggregatorWindowKey, CROP_PRICE_RANGES } from '@/catalog/listing';
import { afterEach, describe, expect, it, vi } from 'vitest';
import '@/catalog/itemNames'; // The flows load it when there is something to say. It takes longer than these clocks run
import { captureWindow, createDelivery, type Delivered } from '@/flows/subscriptionChecks';
import { usePriceAlertChecks } from '@/flows/priceAlerts';
import { useShoppingReminderChecks } from '@/flows/shoppingReminders';
import { reachedPrices } from '@/records/priceAlerts';
import { markAlertsSent, readPriceAlerts } from '@/records/priceAlerts/store';
import { markRemindersSent, readShoppingReminders } from '@/records/shoppingList/store';
import type { GameServer } from '@/types/config';
import { sourceForServer } from '@/catalog/aggregatorSource';

const store = vi.hoisted(() => {
  const listeners = new Set<(state: { gameServer: string }) => void>();
  let gameServer = 'cn';
  return {
    configPersistenceReady: true,
    getState: () => ({ gameServer }),
    listeners: () => listeners.size,
    subscribe(fn: (state: { gameServer: string }) => void) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    change(source: string) {
      gameServer = source.replace('gameta_', '');
      listeners.forEach(fn => fn({ gameServer }));
    },
  };
});
vi.mock('@/stores/appStore', () => ({
  useAppStore: Object.assign((select: (state: typeof store) => unknown) => select(store), store),
}));

it.each([['shop_items', '06'], ['vegetable_prices', '12'], ['vegetable_prices', '20']] as const)(
  'invalidates %s on a new market window or a source round trip', (endpoint, hour) => {
    const boundary = Date.parse(`2026-12-14T${hour}:00:00+08:00`);
    vi.useFakeTimers();
    vi.setSystemTime(boundary - 1000);
    const first = captureWindow(endpoint, boundary - 1000);
    expect(first.current()).toBe(true);
    store.change('gameta_us');
    store.change('cn');
    expect(first.current()).toBe(false);
    first.release();
    const next = captureWindow(endpoint, boundary - 1000);
    vi.setSystemTime(boundary + 1000);
    expect(next.current()).toBe(false);
    next.release();
  },
);

const host = vi.hoisted(() => ({
  request: vi.fn(),
  fetch: vi.fn(),
  cleanup: undefined as (() => void) | undefined,
}));
vi.mock('react', async importOriginal => ({
  ...await importOriginal<typeof import('react')>(),
  useRef: (current: unknown) => ({ current }),
  useEffect: (effect: () => () => void) => { host.cleanup = effect(); },
}));
vi.mock('@/utils/logger', () => ({ loggers: { app: { warn: vi.fn() } } }));
vi.mock('@/utils/hostClient', async () => (await import('./stubs/marksHost')).withMarks({}));
vi.mock('@/utils/paths', () => ({ isTauri: () => true }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: host.request }));
vi.mock('@/services/aggregatorService', async importOriginal => ({
  ...await importOriginal<typeof import('@/services/aggregatorService')>(),
  aggregatorFetch: host.fetch,
}));

afterEach(() => {
  host.cleanup?.();
  host.cleanup = undefined;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
  store.configPersistenceReady = true;
  store.change('cn');
});

const recipient = { id: 'one', type: 'customWebhook' };
const accepted = [{ ...evidence(true), ...recipient, status: 'accepted', success: true }];

function market(endpoint: 'shop_items' | 'vegetable_prices') {
  const shopping = endpoint === 'shop_items';
  const boundary = Date.parse(shopping ? '2026-12-14T06:00:00+08:00' : '2026-12-14T20:00:00+08:00');
  vi.useFakeTimers();
  vi.setSystemTime(boundary - 1000);
  const initial = shopping
    ? { id: 'due', itemName: '小麦', remindAt: boundary - 2000 }
    : { id: 'due', crop: '小麦', target: 12 };
  const key = 'obsyc.aggregator.' + (shopping ? 'itemSubscriptions' : 'vegetablePriceSubscriptions');
  let saved = JSON.stringify([initial]);
  let full = false;
  const write = vi.fn();
  vi.stubGlobal('localStorage', {
    getItem: (name: string) => name === key ? saved : null,
    setItem(name: string, value: string) {
      if (full) throw new Error('quota exceeded');
      if (name === key) {
        saved = value;
        write(JSON.parse(value)[0]);
      }
    },
  });
  const page = new EventTarget();
  const doc = new EventTarget();
  vi.stubGlobal('window', Object.assign(page, { setInterval, clearInterval }));
  vi.stubGlobal('document', Object.assign(doc, { visibilityState: 'visible' }));
  let number = 0;
  const submit = vi.fn().mockResolvedValue(accepted);
  host.request.mockImplementation(async (command, payload) => {
    if (command === 'begin_subscription_notification') {
      number++;
      return { token: 'token-' + number, requestId: 'request-' + number, recipients: [recipient] };
    }
    if (command === 'submit_subscription_notification') return submit(payload);
  });
  return {
    initial, write, submit, submittedAt: boundary - 1000,
    focus: () => page.dispatchEvent(new Event('focus')),
    show: () => doc.dispatchEvent(new Event('visibilitychange')),
    afterRefresh: (elapsed = 0) => vi.setSystemTime(boundary + 60_000 + elapsed),
    begins: () => host.request.mock.calls.filter(([command]) => command === 'begin_subscription_notification'),
    cancels: () => host.request.mock.calls.filter(([command]) => command === 'cancel_subscription_notification')
      .map(([, payload]) => payload),
    replace: (items: unknown[]) => { saved = JSON.stringify(items); },
    read: () => JSON.parse(saved)[0],
    all: () => JSON.parse(saved),
    cross: () => vi.setSystemTime(boundary + 1000),
    /** The browser keeps nothing any more */
    fill: () => { full = true; },
    run: shopping ? useShoppingReminderChecks : usePriceAlertChecks,
    response: (price = 18) => ({
      endpoint, stale: false, windowKey: aggregatorWindowKey(endpoint, Date.now(), sourceForServer(store.getState().gameServer as GameServer)),
      data: { items: [{ id: 1, item_name: '小麦', crops_data: '小麦:' + price, star_code: 'AA11BB22' }] },
    }),
  };
}

const flush = () => vi.advanceTimersByTimeAsync(0);

for (const endpoint of ['shop_items', 'vegetable_prices'] as const) {
  it(endpoint + ' waits for the configured source before the first lookup', async () => {
    const m = market(endpoint);
    store.configPersistenceReady = false;
    m.run();
    m.focus();
    await flush();
    expect(m.begins()).toHaveLength(0);
    expect(host.fetch).not.toHaveBeenCalled();

    store.change('gameta_asia');
    store.configPersistenceReady = true;
    host.fetch.mockResolvedValueOnce(m.response());
    m.run();
    await flush();
    expect(host.fetch).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ source: 'gameta_asia' }));
  });

  it(endpoint + ' keeps definite failures retryable and resets backoff after changing source', async () => {
    const m = market(endpoint);
    m.afterRefresh();
    host.fetch.mockImplementation(async () => m.response(17));
    m.submit.mockResolvedValueOnce([{ ...evidence(false), ...recipient, status: 'failed', success: false }]);
    m.run();
    await flush();
    expect(m.read()).toEqual(m.initial);
    m.focus();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(m.submit).toHaveBeenCalledTimes(1);
    store.change('gameta_us');
    m.focus();
    await flush();
    expect(m.submit).toHaveBeenCalledTimes(2);
    expect(host.fetch).toHaveBeenLastCalledWith(expect.objectContaining({ source: 'gameta_us' }));
    expect(m.read().pendingRequestId).toBeUndefined();
  });

  it(endpoint + ' releases one reservation when a setup is immediately replaced', async () => {
    const m = market(endpoint);
    host.fetch.mockResolvedValueOnce(m.response());
    m.run();
    host.cleanup?.();
    m.run();
    await flush();
    expect(m.begins()).toHaveLength(1);
    expect(m.submit).toHaveBeenCalledTimes(1);
    expect(m.cancels()).toEqual([{ token: 'token-1' }]);
  });

  it(endpoint + ' serializes timer, focus and visibility wakes and releases on unmount', async () => {
    const m = market(endpoint);
    m.afterRefresh();
    const slow = Promise.withResolvers<ReturnType<typeof m.response>>();
    host.fetch.mockReturnValueOnce(slow.promise);
    m.run();
    await flush();
    m.focus();
    m.show();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(host.fetch).toHaveBeenCalledTimes(1);
    expect(m.begins()).toHaveLength(1);
    host.cleanup?.();
    await flush();
    expect(m.cancels()).toEqual([{ token: 'token-1' }]);
    expect(store.listeners()).toBe(0);
    slow.resolve(m.response());
    await flush();
    expect(m.write).not.toHaveBeenCalled();
    expect(m.submit).not.toHaveBeenCalled();
    expect(m.cancels()).toHaveLength(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it(endpoint + ' releases a plan that arrived after unmount without starting lookups', async () => {
    const m = market(endpoint);
    const reserved = Promise.withResolvers<unknown>();
    host.request.mockReturnValueOnce(reserved.promise);
    m.run();
    await flush();
    host.cleanup?.();
    reserved.resolve({ requestId: 'late', token: 'late', recipients: [recipient] });
    await flush();
    expect(m.cancels()).toEqual([{ token: 'late' }]);
    expect(host.fetch).not.toHaveBeenCalled();
    expect(m.write).not.toHaveBeenCalled();
    expect(store.listeners()).toBe(0);
  });

  it.each(['timer', 'resume'])('%s cancels an over-budget ' + endpoint + ' lookup without replay', async wake => {
    const m = market(endpoint);
    m.afterRefresh();
    const slow = Promise.withResolvers<ReturnType<typeof m.response>>();
    host.fetch.mockReturnValueOnce(slow.promise);
    m.run();
    await flush();
    if (wake === 'timer') {
      await vi.advanceTimersByTimeAsync(239_999);
      expect(m.cancels()).toHaveLength(0);
      await vi.advanceTimersByTimeAsync(1);
    } else {
      m.afterRefresh(240_000);
      m.focus();
      await flush();
    }
    expect(m.cancels()).toEqual([{ token: 'token-1' }]);
    expect(store.listeners()).toBe(0);
    slow.resolve(m.response());
    await flush();
    expect(m.submit).not.toHaveBeenCalled();
    expect(m.write).not.toHaveBeenCalled();
    expect(m.begins()).toHaveLength(1);
    m.afterRefresh(240_000 + 300_000);
    host.fetch.mockResolvedValueOnce(m.response());
    m.show();
    await flush();
    expect(m.submit).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ token: 'token-2' }));
  });

  it(endpoint + ' cancels stale lookups on resume and uses the new window immediately', async () => {
    const m = market(endpoint);
    const slow = Promise.withResolvers<ReturnType<typeof m.response>>();
    host.fetch.mockReturnValueOnce(slow.promise).mockImplementationOnce(async () => m.response());
    m.run();
    await flush();
    m.cross();
    m.show();
    await flush();
    expect(m.begins()).toHaveLength(2);
    expect(m.submit).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ token: 'token-2' }));
    slow.resolve(m.response());
    await flush();
    expect(m.cancels()).toEqual([{ token: 'token-1' }, { token: 'token-2' }]);
    expect(m.submit).toHaveBeenCalledTimes(1);
  });

  it(endpoint + ' keeps the original receipt after unmount, even beyond the lookup budget', async () => {
    const m = market(endpoint);
    m.afterRefresh();
    const receipt = Promise.withResolvers<typeof accepted>();
    host.fetch.mockResolvedValueOnce(m.response());
    m.submit.mockReturnValueOnce(receipt.promise);
    m.run();
    await flush();
    expect(m.read().pendingRequestId).toBe('request-1');
    host.cleanup?.();
    await vi.advanceTimersByTimeAsync(240_000);
    expect(m.cancels()).toHaveLength(0);
    expect(store.listeners()).toBe(0);
    receipt.resolve(accepted);
    await flush();
    expect(m.read().pendingRequestId).toBeUndefined();
    expect(m.cancels()).toEqual([{ token: 'token-1' }]);
    expect(m.submit).toHaveBeenCalledTimes(1);
  });

  it.each(['timer', 'resume'])('%s frees the expired ' + endpoint + ' slot without discarding the old receipt', async wake => {
    const m = market(endpoint);
    m.afterRefresh();
    const receipt = Promise.withResolvers<typeof accepted>();
    host.fetch.mockResolvedValueOnce(m.response(18)).mockResolvedValueOnce(m.response(24));
    m.submit.mockReturnValueOnce(receipt.promise);
    m.run();
    await flush();
    const original = m.read();
    expect(original.pendingRequestId).toBe('request-1');
    // A second check in the same window needs a new price target subscription.
    const replacement = { ...m.initial, id: 'new' };
    m.replace(endpoint === 'shop_items' ? [replacement, original] : [replacement]);
    await vi.advanceTimersByTimeAsync(119_999);
    m.focus();
    await flush();
    expect(m.begins()).toHaveLength(1);
    if (wake === 'timer') await vi.advanceTimersByTimeAsync(1);
    else {
      m.afterRefresh(120_000);
      m.show();
      await flush();
    }
    expect(store.listeners()).toBe(0);
    // A shopping interval can coincide with expiry and finish the new request.
    expect(m.cancels()).not.toContainEqual({ token: 'token-1' });
    m.afterRefresh(150_000);
    m.focus();
    await flush();
    expect(m.submit).toHaveBeenCalledTimes(2);
    expect(m.read().pendingRequestId).toBeUndefined();
    const second = m.read();
    receipt.resolve([{ ...evidence(false), ...recipient, status: 'failed', success: false }]);
    await flush();
    expect(m.read()).toEqual(second);
    expect(m.cancels()).toEqual([{ token: 'token-2' }, { token: 'token-1' }]);
    if (endpoint === 'shop_items') expect(m.all()).toContainEqual(m.initial);
    else expect(second.lastNotifiedPrice).toBe(24);
  });

  it(endpoint + ' releases its local check even if the host never acknowledges cancellation', async () => {
    const m = market(endpoint);
    m.afterRefresh();
    const first = host.request.getMockImplementation()!;
    const cancel = Promise.withResolvers<void>();
    host.request.mockImplementation((command, args) => command === 'cancel_subscription_notification'
      ? cancel.promise : first(command, args));
    host.fetch.mockResolvedValueOnce(m.response());
    m.run();
    await flush();
    expect(m.cancels()).toHaveLength(1);
    expect(store.listeners()).toBe(0);
    cancel.resolve();
    await flush();
  });

  it.each([true, false])('accepted target wins over partial delivery in ' + endpoint + ' (reverse %s)', async reverse => {
    const m = market(endpoint);
    const other = { id: 'two', type: 'qqBot' };
    const replies = [...accepted, { ...evidence(false), ...other, success: false, status: 'partial' }];
    host.request.mockResolvedValueOnce({ token: 'mixed', requestId: 'mixed', recipients: [recipient, other] });
    host.fetch.mockResolvedValueOnce(m.response());
    m.submit.mockResolvedValueOnce(reverse ? replies.reverse() : replies);
    m.run();
    await flush();
    expect(m.read().pendingRequestId).toBeUndefined();
    if (endpoint === 'shop_items') expect(m.read().sentAt).toBe(m.submittedAt);
    else expect(m.read().lastNotifiedPrice).toBe(18);
    expect(m.cancels()).toEqual([{ token: 'mixed' }]);
  });

  it.each(['window', 'source round trip'])('%s invalidates an unfinished ' + endpoint + ' fetch and rechecks', async reason => {
    const m = market(endpoint);
    const old = Promise.withResolvers<ReturnType<typeof m.response>>();
    const fresh = Promise.withResolvers<ReturnType<typeof m.response>>();
    host.fetch.mockReturnValueOnce(old.promise).mockReturnValueOnce(fresh.promise);
    const stale = m.response();
    m.run();
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(1);
    if (reason === 'window') m.cross();
    else {
      store.change('gameta_us');
      store.change('cn');
    }
    old.resolve(stale);
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(2);
    expect(m.submit).not.toHaveBeenCalled();
    expect(m.write).not.toHaveBeenCalled();
    fresh.resolve(m.response(12));
    await flush();
    expect(m.submit).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ token: 'token-2' }));
  });

  it(endpoint + ' drops already collected items when a later lookup crosses the boundary', async () => {
    const m = market(endpoint);
    const first = endpoint === 'shop_items'
      ? { ...m.initial, id: 'other', itemName: '土豆' }
      : { ...m.initial, id: 'other', crop: '土豆' };
    m.replace([m.initial, first]);
    const late = Promise.withResolvers<ReturnType<typeof m.response>>();
    const firstPage = m.response(24);
    host.fetch.mockResolvedValueOnce({ ...firstPage, data: { ...firstPage.data, pagination: { totalPages: 2 } } }).mockReturnValueOnce(late.promise)
      .mockResolvedValue({ stale: true, data: {} });
    m.run();
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(2);
    m.cross();
    late.resolve(m.response(12));
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(endpoint === 'shop_items' ? 4 : 3);
    expect(m.submit).not.toHaveBeenCalled();
    expect(m.write).not.toHaveBeenCalled();
  });

  it.each(['delete', 'edit'])('%s during ' + endpoint + ' lookup discards the old result', async action => {
    const m = market(endpoint);
    const late = Promise.withResolvers<ReturnType<typeof m.response>>();
    host.fetch.mockReturnValueOnce(late.promise);
    m.run();
    await flush();
    const edited = endpoint === 'shop_items' ? { itemName: '土豆' } : { crop: '土豆' };
    m.replace(action === 'delete' ? [] : [{ ...m.initial, ...edited }]);
    late.resolve(m.response());
    await flush();
    expect(m.submit).not.toHaveBeenCalled();
    expect(m.write).not.toHaveBeenCalled();
  });

  it.each(['lost', 'partial'])('%s reply keeps ' + endpoint + ' protected after a source round trip', async outcome => {
    const m = market(endpoint);
    const receipt = Promise.withResolvers<unknown>();
    host.fetch.mockResolvedValue(m.response());
    m.submit.mockReturnValueOnce(receipt.promise);
    m.run();
    await flush();
    expect(m.read().pendingRequestId).toBe('request-1');
    store.change('gameta_us');
    store.change('cn');
    if (outcome === 'lost') receipt.reject(new Error('lost IPC'));
    else receipt.resolve([{ ...evidence(false), ...recipient, status: 'partial', success: false }]);
    await flush();
    expect(m.read().pendingRequestId).toBe('request-1');
    expect(m.submit).toHaveBeenCalledTimes(1);
  });

  it.each(['window', 'source'])('%s change during ' + endpoint + ' marker write rolls back before IPC', async reason => {
    const m = market(endpoint);
    host.fetch.mockResolvedValueOnce(m.response()).mockResolvedValueOnce({ stale: true, data: {} });
    m.write.mockImplementationOnce(reason === 'window' ? m.cross : () => store.change('gameta_us'));
    m.run();
    await flush();
    expect(m.write.mock.calls[0][0].pendingRequestId).toBe('request-1');
    expect(m.write.mock.calls[1][0]).toEqual(m.initial);
    expect(m.read()).toEqual(m.initial);
    expect(m.submit).not.toHaveBeenCalled();
    expect(host.fetch).toHaveBeenCalledTimes(2);
  });

  it(endpoint + ' sends nothing when it cannot be noted first, and does not ask again at once', async () => {
    const m = market(endpoint);
    m.fill();
    host.fetch.mockImplementation(async () => m.response());
    m.run();
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(1);
    expect(m.submit).not.toHaveBeenCalled();
    m.focus();
    await flush();
    expect(host.fetch).toHaveBeenCalledTimes(1);
  });

  it(endpoint + ' settles a submitted request under its original source', async () => {
    const m = market(endpoint);
    const receipt = Promise.withResolvers<typeof accepted>();
    host.fetch.mockResolvedValueOnce(m.response(24)).mockImplementationOnce(async () => m.response(12));
    m.submit.mockReturnValueOnce(receipt.promise);
    m.run();
    await flush();
    expect(m.read().pendingRequestId).toBe('request-1');
    expect(m.submit).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ token: 'token-1' }));
    store.change('gameta_us');
    if (endpoint === 'shop_items') m.cross();
    receipt.resolve(accepted);
    await flush();
    expect(m.read().pendingRequestId).toBeUndefined();
    if (endpoint === 'shop_items') {
      expect(m.read().sentAt).toBe(m.submittedAt);
      expect(m.submit).toHaveBeenCalledTimes(1);
    } else {
      expect(m.write.mock.calls[1][0]).toMatchObject({ lastNotifiedPrice: 24, lastNotifiedWindow: aggregatorWindowKey(endpoint) });
      expect(host.fetch).toHaveBeenLastCalledWith(expect.objectContaining({ source: 'gameta_us' }));
      expect(m.submit).toHaveBeenCalledTimes(2);
      expect(m.read().lastNotifiedPrice).toBe(12);
    }
  });
}

it('price wake throttling survives focus bursts but does not suppress a new window', async () => {
  const m = market('vegetable_prices');
  vi.setSystemTime(m.submittedAt - 30_000);
  host.fetch.mockImplementation(async () => m.response());
  m.run();
  await flush();
  vi.setSystemTime(m.submittedAt - 1);
  m.show();
  await flush();
  expect(m.begins()).toHaveLength(1);
  vi.setSystemTime(m.submittedAt);
  m.focus();
  await flush();
  expect(m.begins()).toHaveLength(2);
  expect(m.submit).toHaveBeenCalledTimes(1);
  m.cross();
  m.focus();
  await flush();
  expect(m.begins()).toHaveLength(3);
  expect(m.submit).toHaveBeenCalledTimes(2);
});

it.each([1, 10, 17])('reads the same two quote pages for %i crop subscriptions', async count => {
  const m = market('vegetable_prices');
  m.replace(Object.keys(CROP_PRICE_RANGES).slice(0, count).map(crop => ({ id: crop, crop })));
  host.fetch.mockImplementation(async ({ page }) => ({
    ...m.response(), data: {
      items: [{ id: page, crops_data: page === 1 ? '小麦:18' : '小麦:24' }],
      pagination: { page, limit: 100, total: 168 },
    },
  }));
  m.run();
  await flush();
  expect(host.fetch.mock.calls.map(([q]) => [q.page, q.limit, q.crop])).toEqual([[1, 100, undefined], [2, 100, undefined]]);
  expect(m.submit).toHaveBeenCalledTimes(1);
  expect(m.read().lastNotifiedPrice).toBe(24);
});

it('checks the missing crop directly when the market exceeds the page budget', async () => {
  const m = market('vegetable_prices');
  host.fetch.mockImplementation(async ({ page, crop }) => ({
    ...m.response(), data: {
      items: [{ id: page, crops_data: crop ? '小麦:24' : '番茄:48' }],
      pagination: { page, limit: 100, total: 4001 },
    },
  }));
  m.run();
  await flush();
  expect(host.fetch).toHaveBeenCalledTimes(41);
  expect(host.fetch.mock.calls[40][0]).toMatchObject({ page: 1, crop: '小麦', sort: 'price', order: 'desc' });
  expect(m.read().lastNotifiedPrice).toBe(24);
});

describe('a message goes out once', () => {
  const REMINDERS = 'obsyc.aggregator.itemSubscriptions', ALERTS = 'obsyc.aggregator.vegetablePriceSubscriptions';
  const [a, b] = [{ id: 'a', itemName: '小麦', remindAt: 1 }, { id: 'b', itemName: '土豆', remindAt: 2 }];
  const NOW = Date.parse('2026-12-14T09:00:00+08:00');
  const always = () => true;

  /** A browser with this in it, that can refuse to keep more */
  function browser(key: string, ...entries: object[]) {
    const values = new Map([[key, JSON.stringify(entries)]]);
    let refusals = 0;
    vi.stubGlobal('localStorage', {
      getItem: (name: string) => values.get(name) ?? null,
      setItem: (name: string, value: string) => { if (refusals > 0) { refusals--; throw new Error('quota'); } values.set(name, value); },
    });
    return { refuse: (times: number) => { refusals = times; }, replace: (...now: object[]) => values.set(key, JSON.stringify(now)) };
  }
  const remind = (delivery: ReturnType<typeof createDelivery>, reminder: typeof a, requestId: string, submit: () => Promise<Delivered>) =>
    delivery.send(always, () => markRemindersSent([reminder], requestId, 20), submit);

  it('and the note that it was taken is made up for before the next one goes', async () => {
    const delivery = createDelivery(), { refuse } = browser(REMINDERS, a);
    const submit = vi.fn(async () => {
      expect(readShoppingReminders()).toEqual([{ ...a, sentAt: 20, unconfirmed: true, pendingRequestId: 'original' }]);
      refuse(2);
      return true;
    });
    expect(await remind(delivery, a, 'original', submit)).toBe(true);
    expect(readShoppingReminders()[0]).toMatchObject({ sentAt: 20, unconfirmed: true });
    expect(await remind(delivery, a, 'later', submit)).toBe(false);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(delivery.settle()).toBe(true);
    expect(readShoppingReminders()).toEqual([{ ...a, sentAt: 20 }]);
  });

  it('and again after a refusal, once that is noted', async () => {
    const delivery = createDelivery(), { refuse } = browser(REMINDERS, a);
    await remind(delivery, a, 'rejected', async () => { refuse(1); return false; });
    expect(readShoppingReminders()[0].pendingRequestId).toBe('rejected');
    expect(delivery.settle()).toBe(true);
    expect(readShoppingReminders()).toEqual([a]);
  });

  it('and two of them that end while the browser is full are both noted later', async () => {
    const delivery = createDelivery(), { refuse } = browser(REMINDERS, a, b);
    const [old, fresh] = [Promise.withResolvers<boolean>(), Promise.withResolvers<boolean>()];
    const first = remind(delivery, a, 'first', () => old.promise);
    const second = remind(delivery, b, 'second', () => fresh.promise);
    refuse(3);
    fresh.resolve(true);
    await second;
    old.resolve(false);
    await first;
    expect(delivery.settle()).toBe(false);
    expect(delivery.settle()).toBe(true);
    expect(readShoppingReminders()).toEqual([a, { ...b, sentAt: 20 }]);
  });

  const watch = { id: 'watch', crop: '小麦', target: 11 };
  const at = (price: number, source: 'cn' | 'gameta_us' = 'cn') => reachedPrices(readPriceAlerts(), [{ id: 1, related_name: '小麦', related_value: price }], NOW, source);

  it('and a price that nobody knows the fate of is not said again, on another server it is', async () => {
    const delivery = createDelivery();
    browser(ALERTS, watch);
    const first = at(11), tell = (reached: typeof first, requestId: string, submit: () => Promise<Delivered>, current = always) => delivery.send(current, () => markAlertsSent(reached, requestId), submit);
    let checks = 0;
    const late = vi.fn(async () => true);
    expect(await tell(first, 'late', late, () => ++checks === 1)).toBe(false);
    expect(late).not.toHaveBeenCalled();
    expect(readPriceAlerts()).toEqual([watch]);
    expect(await tell(first, 'one', async () => 'unconfirmed')).toBe('unconfirmed');
    expect(readPriceAlerts()[0]).toMatchObject({ pendingRequestId: 'one', lastNotifiedPrice: 11 });
    expect([at(11), at(12)]).toEqual([[], []]);
    const abroad = at(12, 'gameta_us');
    expect(abroad).toHaveLength(1);
    expect(await tell(abroad, 'two', async () => false)).toBe(false);
    expect(readPriceAlerts()[0]).toMatchObject({ pendingRequestId: 'one', lastNotifiedPrice: 11 });
    // Taken there, it is known here still
    await tell(abroad, 'three', async () => true);
    expect([at(24), at(24, 'gameta_us')]).toEqual([[], []]);
  });

  it('and a late refusal leaves a newer message alone', async () => {
    const delivery = createDelivery(), { refuse, replace } = browser(ALERTS, watch);
    expect(await delivery.send(always, () => markAlertsSent(at(18), 'old'), async () => { refuse(1); return false; })).toBe(false);
    const newer = { ...readPriceAlerts()[0], pendingRequestId: 'new', lastNotifiedPrice: 20 };
    replace(newer);
    expect(delivery.settle()).toBe(true);
    expect(readPriceAlerts()).toEqual([newer]);
  });
});
