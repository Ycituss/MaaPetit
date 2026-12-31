/** 购物提醒: what is asked of the site, what the message says, and which reminders are noted as sent. When it looks is in `subscriptionChecks.test.ts` */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { aggregatorWindowKey } from '@/catalog/listing';
import { useShoppingReminderChecks } from '@/flows/shoppingReminders';
import type { Check, Delivered, SubscriptionCheck } from '@/flows/subscriptionChecks';
import i18n from '@/i18n';
import type { ShoppingReminder } from '@/records/shoppingList';
import type { AggregatorSource } from '@/catalog/aggregatorSource';

type Reminders = SubscriptionCheck<readonly ShoppingReminder[]>;
const caught = vi.hoisted(() => ({ policy: undefined as unknown, fetch: vi.fn() }));
vi.mock('@/flows/subscriptionChecks', async (original) => ({
  ...await original<typeof import('@/flows/subscriptionChecks')>(),
  useSubscriptionCheck: (policy: unknown) => { caught.policy = policy; },
}));
vi.mock('@/services/aggregatorService', async (original) => ({ ...await original<object>(), aggregatorFetch: caught.fetch }));
vi.mock('@/utils/hostClient', async () => (await import('./stubs/marksHost')).withMarks({}));

useShoppingReminderChecks();
const policy = caught.policy as Reminders;
const KEY = 'obsyc.aggregator.itemSubscriptions';
const NOW = Date.parse('2026-12-14T09:00:00+08:00');
let saved = '[]';
/** What the player does while the site is being asked */
let meanwhile = () => {};

beforeEach(async () => {
  await i18n.changeLanguage('zh-CN');
  vi.useFakeTimers({ toFake: ['Date'], now: NOW });
  vi.stubGlobal('localStorage', { getItem: (key: string) => (key === KEY ? saved : null), setItem: (key: string, value: string) => { if (key === KEY) saved = value; } });
  caught.fetch.mockReset();
  meanwhile = () => {};
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const reminder = (id: string, itemName: string, remindAt = NOW - 1000) => ({ id, itemName, remindAt });
const listing = (item_name: string, star_code: string, more = {}) => ({ id: star_code, item_name, star_code, ...more });
/** The site has these today, whatever it is asked for */
const site = (...items: object[]) => caught.fetch.mockImplementation(async () => {
  meanwhile();
  return { stale: false, windowKey: aggregatorWindowKey('shop_items', NOW), data: { items } };
});

/** Looks once, with these reminders. Gives what was sent, what was noted at that moment and in the end, and whether it is to look again soon */
async function look(reminders: object[], { answer = true as Delivered, source = 'cn' as AggregatorSource } = {}) {
  saved = JSON.stringify(reminders);
  const messages: string[] = [];
  let noted: unknown;
  const due = policy.due(NOW);
  const check: Check = {
    source, checkedAt: NOW, requestId: 'request', current: () => true,
    submit: async (_title, content) => { messages.push(content); noted = JSON.parse(saved); return answer; },
  };
  const then = due && await policy.run(due, check);
  return { messages, noted, then, kept: JSON.parse(saved) as ShoppingReminder[] };
}

describe('the message', () => {
  it('only includes active listings, and says when there is nobody or no star code', async () => {
    site(listing('小麦', 'CLOSED11', { status: 'closed' }), listing('小麦', 'SOLDOUT1', { status: 'sold_out' }), listing('小麦', 'DONE0001', { status: 'completed' }), listing('小麦', 'ACTIVE11', { status: 'active' }));
    expect((await look([reminder('a', '小麦')])).messages).toEqual(['小麦\n星空码：ACTIVE11']);
    site(listing('小麦', 'CLOSED11', { status: 'closed' }));
    expect((await look([reminder('a', '小麦')])).messages).toEqual(['小麦\n当前没有查到在售记录。']);
    site({ id: 1, item_name: '小麦' });
    expect((await look([reminder('a', '小麦')])).messages).toEqual(['小麦\n查到在售记录，但没有可用星空码。']);
    site({ id: 1, item_name: '小麦', star_code: '  ', starCode: 'AB12CD34' });
    expect((await look([reminder('a', '小麦')])).messages).toEqual(['小麦\n星空码：AB12CD34']);
  });

  it('has five star codes at most, once each, from listings that name several things too', async () => {
    site(...Array.from({ length: 120 }, (_, i) => listing('小麦、水稻', `CODE${String(i >> 1).padStart(4, '0')}`, { author_name: `publisher-${i}` })));
    const [message] = (await look([reminder('a', '小麦')])).messages;
    expect(message).toBe('小麦\n星空码：CODE0000、CODE0001、CODE0002、CODE0003、CODE0004');
  });

  it('is in the language of the UI, finds a thing by its name there, and keeps the region in a star code', async () => {
    await i18n.changeLanguage('vi-VN');
    site(listing('行人信号灯', 'ASIA-XCRREENR'), listing('行人信号灯', 'EU-AB12CD34'), listing('行人信号灯', 'invalid'), listing('丰硕小麦', 'AB12CD34'));
    const { messages } = await look([reminder('a', 'Đèn Cho Người Đi Bộ'), reminder('b', 'Lúa Mì', NOW - 500)], { source: 'gameta_asia' });
    const say = (key: string) => i18n.t(`aggregator.subscriptions.${key}`);
    // 丰硕小麦 is another thing
    expect(messages).toEqual([`Đèn Cho Người Đi Bộ\n${say('notificationStarCodes')}：ASIA-XCRREENR, EU-AB12CD34\n\nLúa Mì\n${say('notificationNoListings')}`]);
    expect(caught.fetch.mock.calls[0][0]).toMatchObject({ endpoint: 'shop_items', source: 'gameta_asia', page: 1, limit: 50 });
  });
});

describe('which reminders go out', () => {
  it('are those that are due, the longest waiting first, ten in a message', async () => {
    site();
    const waiting = Array.from({ length: 12 }, (_, i) => reminder(`id-${i}`, `物品${i}`, NOW - i));
    const { messages, kept, then } = await look([...waiting, reminder('future', '梨', NOW + 1), { ...reminder('before', '桃'), sentAt: 5 }]);
    expect(messages[0].split('\n\n').map((part) => part.split('\n')[0])).toEqual(Array.from({ length: 10 }, (_, i) => `物品${11 - i}`));
    expect(kept.filter(({ sentAt }) => sentAt === NOW).map(({ id }) => id)).toEqual(Array.from({ length: 10 }, (_, i) => `id-${i + 2}`));
    expect(then).toBe('done');
    expect(policy.due(NOW)).toEqual([waiting[1], waiting[0]]);
  });

  it('are noted before the message goes, and are due again only when it was certainly refused', async () => {
    site();
    const item = reminder('due', '小麦');
    const marked = { ...item, sentAt: NOW, unconfirmed: true, pendingRequestId: 'request' };
    expect(await look([item])).toMatchObject({ noted: [marked], kept: [{ ...item, sentAt: NOW }], then: 'done' });
    expect(await look([item], { answer: 'unconfirmed' })).toMatchObject({ kept: [marked], then: 'done' });
    expect(policy.due(NOW)).toBeUndefined();
    const refused = await look([item], { answer: false });
    expect([refused.kept, refused.then]).toEqual([[item], 'retry']);
  });

  it('leave out one that could not be looked up, and look again for it', async () => {
    caught.fetch.mockImplementation(async ({ search }) => {
      if (search === '麦芽糖') throw new Error('network');
      return { stale: false, windowKey: search === '梨' ? 'yesterday' : aggregatorWindowKey('shop_items', NOW), data: { items: [listing(search, 'AA11BB22')] } };
    });
    const { messages, kept, then } = await look([reminder('a', '麦芽糖'), reminder('b', '蜜桃'), reminder('c', '梨')]);
    expect(messages).toEqual(['蜜桃\n星空码：AA11BB22']);
    expect([kept.filter(({ sentAt }) => sentAt).map(({ id }) => id), then]).toEqual([['b'], 'retry']);
  });

  it('leave out one that the player has taken away or changed meanwhile', async () => {
    site();
    const [gone, still] = [reminder('gone', '梨'), reminder('still', '蜜桃')];
    meanwhile = () => { saved = JSON.stringify([{ ...gone, remindAt: gone.remindAt + 1 }, still]); };
    expect((await look([gone, still])).messages).toEqual([expect.stringMatching(/^蜜桃/)]);
    meanwhile = () => { saved = '[]'; };
    expect((await look([gone])).messages).toEqual([]);
  });
});
