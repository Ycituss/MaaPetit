import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n, { setLanguage } from '@/i18n';
import { giftKey } from '@/records/neighbors/neighborProgress';
import type { FoundGifts, GivenGift, NeighborChanges, SentGift } from '@/records/neighbors/neighborRecordStore';
import { DEFAULT_AUTO_COOK_PLAN, slotCandidates } from '@/records/cookingPlan/cookingAutoCookPlan';
import { cookingItems, recipeByName } from '@/catalog/handbookCooking';
import { neighborById } from '@/catalog/handbookNeighbors';
import { loadLivingEntries } from '@/catalog/livingLookup';
import { forget } from './stubs/accountRecord';
import { told } from './stubs/inventory';
import { freshMarks } from './stubs/marks';
import { marksHost } from './stubs/marksHost';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), dismiss: vi.fn() }));
vi.mock('sonner', () => ({ toast }));
const host = vi.hoisted(() => ({
  found: {} as Record<string, Record<string, Record<string, boolean>>>,
  settled: {} as Record<string, boolean>,
  sent: {} as Record<string, SentGift & { taken?: Record<string, Record<string, number>> }>,
  bag: {} as Record<string, Record<string, number | null>>,
  /** Given away of what is in the backpack without a number, by item */
  used: {} as Record<string, number>,
  /** Who is in use, the accounts there are to choose from, and what the others have in the backpack. All else is the same for everybody */
  account: 'default',
  accounts: [] as string[],
  otherBag: {} as Record<string, Record<string, number | null>>,
  /** Whether there is a cooking record. */
  cooks: false,
  recipes: {} as Record<string, object>,
  ingredients: null as Record<string, number[]> | null,
  /** What was asked to be noted, and for which account. */
  asked: [] as [string, NeighborChanges][],
  broken: false,
  /** The backpack cannot be read, or not before this is there. */
  bagBroken: false,
  bagAnswers: Promise.resolve(),
  /** How long it takes to answer: until this is there. */
  answers: Promise.resolve(),
  changed: {} as Record<string, (() => void)[]>,
}));
vi.mock('@/components/items/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));
vi.mock('@/components/ui/SelectDropdown', async (original) => ({
  ...await original<object>(),
  SelectDropdown: ({ value, options, onChange }: { value: string; options: { value: string; label: string }[]; onChange: (value: string) => void }) =>
    React.createElement('div', { 'data-selected': value }, options.map((option) =>
      React.createElement('button', { key: option.value, type: 'button', 'data-option': option.value, onClick: () => onChange(option.value) }, option.label))),
}));
/** The records as the host keeps them; of these only that of the neighbors is changed here. */
vi.mock('@/utils/hostClient', async (original) => {
  const { toldRecord, withRecords } = await import('./stubs/accountRecord');
  const { withMarks } = await import('./stubs/marksHost');
  const { afterScans } = await import('./stubs/inventory');
  const view = (account: string) => structuredClone({
    account_key: account, accounts: host.accounts.map((key) => ({ key, uid: key.slice(3), is_active: key === host.account })),
    found: host.found, settled: host.settled, sent: host.sent,
  });
  const put = (target: Record<string, unknown>, changes: Readonly<Record<string, unknown>> = {}) => {
    for (const [id, value] of Object.entries(changes)) if (value === null) delete target[id]; else target[id] = value;
  };
  /** As the real one (neighbors.rs): what a gift uses goes out of the backpack, and an undone gift changes everything back. */
  const note = (id: string, given: GivenGift | null) => {
    const effect = ({ learned, taken = {} }: (typeof host.sent)[string], by: 1 | -1) => {
      if (learned) host.found[id][learned.kind][learned.key] = by < 0;
      for (const [section, items] of Object.entries(taken)) for (const [item, count] of Object.entries(items)) {
        if (host.bag[section][item] === null) put(host.used, { [item]: (host.used[item] ?? 0) - by * count || null });
        else put(host.bag[section], { [item]: (host.bag[section][item] ?? 0) + by * count || null });
      }
    };
    if (host.sent[id] && (!given || host.sent[id].day === given.day)) effect(host.sent[id], 1);
    delete host.sent[id];
    if (!given) return;
    const { uses, ...sent } = given;
    const taken = Object.fromEntries(Object.entries(host.bag).map(([section, items]) => [section, Object.fromEntries(Object.entries(uses ?? {}).filter(([item]) => item in items))]));
    effect(host.sent[id] = { ...sent, taken }, -1);
  };
  return withMarks(withRecords({
    watch: (event, refresh) => { (host.changed[event] ??= []).push(refresh); },
    read: (record, asked) => {
      const account = asked ?? host.account;
      if (record === 'backpack') return host.bagAnswers.then(() => {
        if (host.bagBroken) throw new Error('unreadable');
        return toldRecord(account, { inventory: afterScans(account === host.account ? host.bag : host.otherBag, host.ingredients, Object.keys(host.used)) });
      });
      if (record === 'cooking') {
        if (!host.cooks) throw new Error('none');
        return toldRecord(account, { cooking_level: null, recipes: host.recipes });
      }
      if (host.broken) throw new Error('unreadable');
      return view(account);
    },
    change: async (_record, account, changes: NeighborChanges) => {
      host.asked.push([account, structuredClone(changes)]);
      put(host.settled, changes.settled);
      for (const [id, given] of Object.entries(changes.sent ?? {})) note(id, given);
      for (const [id, kinds] of Object.entries(changes.found ?? {})) for (const [kind, names] of Object.entries(kinds)) put((host.found[id] ??= {})[kind] ??= {}, names);
      const answer = view(account);
      await host.answers;
      for (const refresh of host.changed['account-record-changed'] ?? []) refresh(); // for whoever shows any record, right before it answers
      return answer;
    },
  }, await original<object>()));
});

import { NeighborWorkbenchModal } from '@/features/neighbors/NeighborWorkbenchModal';
import { loadBackpack, useBackpack } from '@/records/inventory/backpackStore';
import { purchasesLeft, usePurchases } from '@/records/purchases/purchasesStore';
import { petitServerDayKey } from '@/catalog/gameClock';
import { useAppStore } from '@/stores/appStore';
import { useAutoCookPlanStore } from '@/records/cookingPlan/cookingAutoCookPlanStore';
import { useCraftQueueStore } from '@/records/craftQueue/craftQueueStore';
import { useCookingRecordStore } from '@/records/cooking/cookingRecordStore';
import { giftPlanOptions } from '@/records/giftPlan/giftPlanOptionsStore';
import { useGiftPlanStore } from '@/records/giftPlan/giftPlanStore';
import { useNeighborRecord } from '@/records/neighbors/neighborRecordStore';

/** Everything of a neighbor found out, but for these. */
function allBut(id: string, hidden: string[]): FoundGifts {
  const { gifts } = neighborById.get(id)!;
  return Object.fromEntries(Object.entries(gifts).map(([kind, list]) => [kind, Object.fromEntries(list.map((gift) => [giftKey(gift), !hidden.includes(gift.name)]))]));
}

let dom: ReturnType<typeof makeWorkbenchDom>;
let root: Root;
/** The day in the game */
const today = () => petitServerDayKey(Date.now(), useAppStore.getState().gameServer);
/** On the wishlist the player has typed in that nothing can be bought any more */
const nothingLeft = (account = 'default') => usePurchases.setState({ quota: { account, day: today(), left: 0 } });

beforeEach(async () => {
  setLanguage('zh-CN');
  // 竹子 ×2, 旷野木栅栏 ×3, 安全护栏 ×1 (black and yellow)
  Object.assign(host, { found: {}, settled: {}, sent: {}, asked: [], account: 'default', otherBag: {}, accounts: [], cooks: false, recipes: {}, broken: false, bagBroken: false, bagAnswers: Promise.resolve(), answers: Promise.resolve(), ingredients: null, bag: { planting: { 30109: 2 }, furniture: {} }, used: {} });
  for (const [name, count] of [['旷野木栅栏', 3], ['安全护栏', 1]] as const) host.bag.furniture[String((await loadLivingEntries()).get(name)!.item.id)] = count;
  forget(useNeighborRecord);
  forget(useBackpack);
  forget(useCookingRecordStore);
  freshMarks();
  Object.assign(marksHost, { active: null, accounts: ['default'] });
  usePurchases.setState(usePurchases.getInitialState(), true);
  useCraftQueueStore.setState({ entries: [] });
  useAutoCookPlanStore.setState({ plan: DEFAULT_AUTO_COOK_PLAN });
  useGiftPlanStore.setState({ skipped: {} });
  dom = makeWorkbenchDom();
  const store = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, value); },
    removeItem: (key: string) => { store.delete(key); },
  });
  vi.stubGlobal('React', React);
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
  vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
  const { createRoot } = await import('react-dom/client');
  root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
});
afterEach(async () => {
  await React.act(async () => root.unmount());
  vi.unstubAllGlobals();
});

const elements = (within?: WorkbenchElement) => (within ?? dom.document.body).elements() as WorkbenchElement[];
const marked = (name: string, value?: string, within?: WorkbenchElement) =>
  elements(within).find((element) => (value === undefined ? element.getAttribute(name) !== null : element.getAttribute(name) === value));
const click = (element: WorkbenchElement) => React.act(async () => { element.click(); await new Promise((done) => setTimeout(done, 0)); });
const card = (id: string) => marked('data-gift-for', id)!;
const gift = (id: string) => marked('data-gift', undefined, card(id))?.getAttribute('data-gift');

async function show() {
  await React.act(async () => root.render(React.createElement(NeighborWorkbenchModal, { open: true, variant: 'page', onClose: vi.fn(), onSearchAggregator: vi.fn() })));
  await click(elements().find((element) => element.localName === 'button' && element.textContent === '礼物推荐')!);
  await React.act(async () => { await loadLivingEntries(); });
  // The first page of a run has the most to load, and a busy computer takes its time
  for (let tries = 0; tries < 200 && (tries < 2 || dom.document.body.textContent.includes(i18n.t('giftPlan.loading'))); tries += 1) {
    await React.act(async () => { await new Promise((done) => setTimeout(done, 10)); });
  }
}

describe('what to give today', () => {
  it('opens a named favorite from the reason or the name card without recording a gift', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', []) },
      bag: { planting: { 30161: 3 }, furniture: {} }, ingredients: { 30161: [3] } });
    await show();
    const reason = marked('data-gift-reason', '苹果', card('yunguo'))!;
    expect(reason.textContent).toContain('最喜爱 · 苹果');
    await click(reason);
    const peek = () => marked('data-gift-tag-peek', '苹果')!;
    expect(peek().elements('li')).toHaveLength(1);
    expect(marked('data-gift-tag-found', undefined, peek())?.getAttribute('data-gift-state')).toBe('found');
    expect(marked('data-gift-unlock', 'clear', peek())).toBeDefined();
    expect(marked('data-testid', 'gift-preferences')).toBeUndefined();
    await click(marked('aria-label', i18n.t('handbook.close'), peek())!);
    expect(peek()).toBeUndefined();
    await click(marked('data-gift-name', 'yunguo')!);
    const named = marked('data-named-gift', '苹果', marked('data-testid', 'gift-preferences'))!;
    await click(named.elements('button')[0] as WorkbenchElement);
    expect(marked('data-gift-unlock', 'clear', peek())).toBeDefined();
    expect(host.asked).toEqual([]);
    expect(host.sent).toEqual({});
  });

  it('opens the exact tag with the suggested gift highlighted and updates only its record', async () => {
    const item = (await loadLivingEntries()).get('白色编织挂毯')!.item;
    Object.assign(host, { settled: { tika: true }, found: { tika: allBut('tika', ['毛线']) },
      bag: { furniture: { [item.id]: 3 } } });
    await show();
    await click(marked('data-gift-reason', '毛线', card('tika'))!);
    const peek = () => marked('data-gift-tag-peek', '毛线')!;
    expect(peek().elements('li').length).toBeGreaterThan(1);
    expect(gift('tika')).toBe('白色编织挂毯');
    const highlighted = marked('data-gift-suggested', gift('tika')!, peek())!;
    expect(highlighted.textContent).toContain('实测计入「木制」*');
    expect(marked('data-gift-unlock')).toBeDefined();
    expect(host.asked).toEqual([]);
    await click(marked('data-gift-tag-found', undefined, peek())!);
    expect(host.asked).toEqual([['default', { found: { tika: { like: { '#毛线': null } } } }]]);
    expect(host.sent).toEqual({});
    await click(marked('aria-label', i18n.t('handbook.close'), peek())!);
    expect(peek()).toBeUndefined();
  });

  it.each([false, undefined])('corrects just the recommended preference and restores %s on undo', async (before) => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    if (before === undefined) delete host.found.yunguo.love[30109];
    await show();
    expect(card('yunguo').textContent).toContain(before === undefined ? '可能是新喜好 · 竹子' : '新喜好 · 竹子');
    const quota = usePurchases.getState().quota;
    await click(marked('data-gift-reason', '竹子')!);
    const peek = marked('data-gift-tag-peek', '竹子')!;
    expect(marked('data-gift-unlock', 'clear', peek)).toBeDefined();
    expect(Boolean(marked('data-gift-conditional', undefined, peek))).toBe(before === undefined);
    expect(host.asked).toEqual([]);
    await click(marked('aria-label', i18n.t('handbook.close'), peek)!);
    await click(marked('data-gift-name', 'yunguo')!);
    const dialog = marked('data-testid', 'gift-preferences')!;
    const bamboo = marked('data-named-gift', '竹子', dialog)!;
    await click(bamboo.elements('button')[0] as WorkbenchElement);
    const fromCard = marked('data-gift-tag-peek', '竹子')!;
    expect(marked('data-gift-unlock', 'clear', fromCard)).toBeDefined();
    expect(Boolean(marked('data-gift-conditional', undefined, fromCard))).toBe(before === undefined);
    await click(marked('aria-label', i18n.t('handbook.close'), fromCard)!);
    await click(marked('aria-label', i18n.t('common.close'), dialog)!);
    expect(host.asked).toEqual([]);
    await click(marked('data-gift-found', undefined, card('yunguo'))!);
    expect(host.asked).toEqual([['default', { found: { yunguo: { love: { 30109: true } } } }]]);
    expect(marked('data-gift-found')).toBeUndefined();
    expect(host.sent).toEqual({});
    expect(host.bag.planting[30109]).toBe(2);
    expect(usePurchases.getState().quota).toEqual(quota);
    const { action } = toast.success.mock.lastCall![1];
    await React.act(async () => { action.onClick(); });
    expect(host.found.yunguo.love[30109]).toBe(before);
    expect(marked('data-gift-found')).toBeDefined();
  });

  it('edits all three states in place and only refreshes recommendations after closing the card', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    await show();
    await click(marked('data-gift-name', 'yunguo')!);
    const dialog = () => marked('data-testid', 'gift-preferences')!;
    const bamboo = () => marked('data-gift-state', undefined, marked('data-named-gift', '竹子', dialog()))!;
    expect(bamboo().getAttribute('data-gift-state')).toBe('locked');
    await click(bamboo());
    expect(bamboo().getAttribute('data-gift-state')).toBe('unknown');
    await click(bamboo());
    expect(bamboo().getAttribute('data-gift-state')).toBe('found');
    expect(host.found.yunguo.love[30109]).toBe(true);
    expect(marked('data-gift-found')).toBeDefined();
    await click(marked('data-gift-tag', '黑色', dialog())!);
    expect(marked('data-gift-tag-peek', '黑色')).toBeDefined();
    const close = (within: WorkbenchElement) => click(marked('aria-label', i18n.t('common.close'), within)!);
    await close(marked('data-gift-tag-peek', '黑色')!);
    await close(dialog());
    expect(dialog()).toBeUndefined();
    expect(marked('data-gift-found')).toBeUndefined();
  });

  it('has a card for whoever moved in, and only names the others', async () => {
    marksHost.mark('neighbor', ['harpeno']);
    Object.assign(host, { settled: { yunguo: true, harpeno: false }, found: { yunguo: allBut('yunguo', ['竹子', '黑色']) } });
    await show();
    expect(gift('yunguo')).toBe('竹子');
    expect(card('yunguo').textContent).toContain('新喜好 · 竹子');
    // What to try first is above the gift of the same neighbor.
    const lines = elements(card('yunguo')).filter((element) => ['data-gift-test', 'data-gift'].some((name) => element.getAttribute(name) !== null));
    expect(lines.map((element) => element.getAttribute('data-gift-test') ?? element.getAttribute('data-gift'))).toEqual(['黑色', '竹子']);
    expect(lines[0].textContent).toMatch(/安全护栏.*先试反感，会退回 · 黑色/);
    expect(marked('data-gift-for', 'harpeno')).toBeUndefined();
    expect(marked('data-gift-away')!.textContent).toContain('哈佩诺');
    await click(marked('data-gift-away')!.elements('button')[0] as WorkbenchElement);
    expect(host.settled.harpeno).toBe(true);
    // Nothing is known about their preferences, so nothing is called new.
    expect(card('harpeno').textContent).toContain('还没有喜好记录');
    expect(card('harpeno').textContent).not.toContain('新喜好');
  });

  it('counts everyone the scan saw as met, moved in or not', async () => {
    Object.assign(host, { settled: { yunguo: true, harpeno: false }, found: { yunguo: { like: { '#绿色': false } }, harpeno: { like: { '#木制': false } } } });
    await show();
    expect([card('yunguo') !== undefined, marked('data-gift-away')!.textContent]).toEqual([true, expect.stringContaining('哈佩诺')]);
    expect(marksHost.asked).toEqual([]); // the record of the neighbors says it, nobody marks it
  });

  it('does not count someone as met again only because of a click on "not moved in"', async () => {
    marksHost.mark('neighbor', ['yunguo']);
    host.settled = { harpeno: false }; // marked as met by mistake, and then taken off that list
    await show();
    expect(marked('data-gift-away')).toBeUndefined();
    expect(marksHost.marked('neighbor')).toEqual(['yunguo']);
  });

  it('lets a click on who has not moved in be taken back', async () => {
    Object.assign(host, { settled: { yunguo: true, harpeno: false }, found: { yunguo: allBut('yunguo', []), harpeno: allBut('harpeno', []) } });
    await show();
    await click(marked('data-gift-away')!.elements('button')[0] as WorkbenchElement);
    expect(host.settled.harpeno).toBe(true);
    // Whoever the scan saw living there needs no such button.
    expect([marked('data-gift-not-settled', undefined, card('yunguo')), marked('data-gift-away')]).toEqual([undefined, undefined]);
    await click(marked('data-gift-not-settled', undefined, card('harpeno'))!);
    expect(host.settled.harpeno).toBe(false);
    expect(marked('data-gift-away')!.textContent).toContain('哈佩诺');
  });

  it('says that the backpack was not scanned, whatever the cooking page or the player filled in', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', []) }, bag: {}, ingredients: { 30161: [2] } });
    await show();
    expect(marked('data-gift-no-bag')!.textContent).toBe('背包还没扫描过，推荐可能不全。');
    host.bag = { furniture: {} };
    await React.act(async () => { await loadBackpack(); });
    expect(marked('data-gift-no-bag')).toBeUndefined();
  });

  it('lists the outfits to prepare on their own, also for whoever got a gift today', async () => {
    const day = today();
    Object.assign(host, {
      settled: { manna: true, yunguo: true }, sent: { manna: { day, gift: null } },
      found: { manna: allBut('manna', ['拖鞋']), yunguo: allBut('yunguo', []) },
    });
    await show();
    expect(marked('data-gift-given', 'manna')).toBeDefined();
    const later = elements().filter((element) => element.getAttribute('data-gift-later') !== null);
    expect(later.map((element) => element.getAttribute('data-gift-later'))).toEqual(['拖鞋']);
    expect(later[0].textContent).toContain('还差「拖鞋」');
    for (const row of [marked('data-gift-given', 'manna')!, later[0]]) {
      for (const link of ['data-gift-preferences', 'data-gift-name']) {
        await click(marked(link, 'manna', row)!);
        const dialog = marked('data-testid', 'gift-preferences')!;
        expect(marked('data-gift-tag', '拖鞋', dialog)).toBeDefined();
        await click(marked('aria-label', i18n.t('common.close'), dialog)!);
      }
    }
    expect(card('yunguo').textContent).not.toContain('还差');

    // Whether the player has it is marked right here, in the same list the outfit handbook uses.
    const own = () => marked('data-gift-own', undefined, marked('data-gift-later', '拖鞋'))!;
    const id = own().getAttribute('data-gift-own');
    const collected = () => marksHost.marked('clothing');
    expect([own().getAttribute('aria-pressed'), own().textContent]).toEqual(['false', '普通款未收集']);
    await click(own());
    expect(collected()).toEqual([id]);
    expect([own().getAttribute('data-gift-own'), own().getAttribute('aria-pressed'), own().textContent]).toEqual([id, 'true', '普通款已收集']);
    await click(own());
    expect(collected()).toEqual([]);
  });

  it('stops saying that a piece may be one the player cannot make once its card marks it as collected', async () => {
    const { item } = (await loadLivingEntries()).get('灿烂月亮椅')!;
    host.bag = { planting: { ...item.craft }, furniture: {} };
    nothingLeft();
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', []) } });
    await show();
    expect([gift('yunguo'), card('yunguo').textContent]).toEqual([item.name, expect.stringContaining('不一定会做')]);
    await click(elements(card('yunguo')).find((element) => element.localName === 'button' && element.textContent.startsWith(item.name))!);
    const peek = () => marked('data-living-peek', String(item.id));
    await click(marked('data-collect-icon', 'no', peek())!);
    expect(marksHost.marked('furniture')).toEqual([String(item.id)]);
    await React.act(async () => dom.document.escape());
    expect(peek()).toBeUndefined();
    expect([gift('yunguo'), card('yunguo').textContent]).toEqual([item.name, expect.not.stringContaining('不一定会做')]);
  });

  it('keeps an outfit that was marked on a card over the plan when another one is marked in the plan', async () => {
    const { item } = (await loadLivingEntries()).get(neighborById.get('manna')!.bestieOutfit!.names['zh-CN'])!;
    Object.assign(host, { settled: { manna: true }, found: { manna: allBut('manna', ['拖鞋']) } });
    await show();
    // Coming from another page, a neighbor opens over the tab that was open.
    await React.act(async () => root.render(React.createElement(NeighborWorkbenchModal, { open: true, variant: 'page', onClose: vi.fn(), onSearchAggregator: vi.fn(), initialNeighborId: 'manna', jumpSeq: 1 })));
    await click(elements().find((element) => element.localName === 'button' && element.textContent.includes(item.name))!);
    await click(marked('data-collect-icon', 'no', marked('data-living-peek', String(item.id)))!);
    await React.act(async () => dom.document.escape());
    await React.act(async () => dom.document.escape());
    const own = marked('data-gift-own', undefined, marked('data-gift-later', '拖鞋'))!;
    await click(own);
    expect(marksHost.marked('clothing').sort()).toEqual([String(item.id), own.getAttribute('data-gift-own')].sort());
  });

  it('gives the Neighbor outfit that was bought before anything that costs something', async () => {
    const id = Number((await loadLivingEntries()).get('眠月睡袍')!.item.id);
    Object.assign(host, { settled: { medowlyn: true }, found: { medowlyn: allBut('medowlyn', ['眠月睡袍', '毛绒天空玩偶', '杂草']) } });
    host.bag.planting = { 30101: 5 };
    host.bag.clothing = { [id]: 1 };
    await show();
    expect(gift('medowlyn')).not.toBe('眠月睡袍'); // the player's own version cannot be given
    host.bag.clothing = { [id + 1100000]: 1 };
    await React.act(async () => { await loadBackpack(); });
    expect(gift('medowlyn')).toBe('眠月睡袍');
    expect(marked('data-gift-from', undefined, card('medowlyn'))!.textContent).toBe('背包 ×1500 碎钱');
  });

  it('lists the cheapest outfit that would do, of those the player has', async () => {
    const living = await loadLivingEntries();
    const id = (name: string) => String(living.get(name)!.item.id);
    Object.assign(host, { settled: { dorjelang: true }, found: { dorjelang: allBut('dorjelang', ['浪漫']) } });
    marksHost.mark('clothing', [id('星野之境礼服裙'), id('眠月睡袍')]);
    await show();
    const row = marked('data-gift-later', '浪漫')!;
    expect(row.textContent).toContain('眠月睡袍');
    expect(row.textContent).toContain(`友邻版 ${living.get('眠月睡袍')!.item.neighborPrice} 碎钱`);
  });

  it('picks no outfit to prepare before anybody knows which ones the player has, for it keeps to the one it picked', async () => {
    const own = (await loadLivingEntries()).get('眠月睡袍')!.item;
    Object.assign(host, { settled: { dorjelang: true }, found: { dorjelang: allBut('dorjelang', ['浪漫']) } });
    marksHost.mark('clothing', [own.id]);
    marksHost.unreadable = 'offline';
    await show();
    expect([card('dorjelang') !== undefined, marked('data-gift-later')]).toEqual([true, undefined]);
    await React.act(async () => marksHost.elsewhere(() => { marksHost.unreadable = null; }));
    expect(marked('data-gift-own', undefined, marked('data-gift-later', '浪漫'))!.getAttribute('data-gift-own')).toBe(String(own.id));
  });

  it('asks for slippers that count for nothing else, though there are some that may do', async () => {
    const living = await loadLivingEntries();
    const black = living.get('黑色暖绒拖鞋')!.item.id;
    marksHost.mark('clothing', [black]);
    // The version for Neighbors is even there, but it may count as black, which was found out.
    host.bag.clothing = { [black + 1100000]: 1 };
    Object.assign(host, { settled: { manna: true }, found: { manna: allBut('manna', ['拖鞋']) } });
    await show();
    const id = marked('data-gift-own', undefined, marked('data-gift-later', '拖鞋'))!.getAttribute('data-gift-own');
    const { colors } = [...living.values()].find(({ catalog, item }) => catalog.id === 'clothing' && String(item.id) === id)!.item;
    expect(colors).toBeDefined();
    expect(colors!.filter((color) => ['黑色', '白色'].includes(color))).toEqual([]);
    expect(marked('data-gift', '黑色暖绒拖鞋')!.textContent).toContain('可能是新喜好 · 拖鞋');
  });

  it('keeps to the outfit it lists when that turns out not to be there', async () => {
    const slippers = [...(await loadLivingEntries()).values()].filter(({ catalog, item }) => catalog.id === 'clothing' && item.name.endsWith('暖绒拖鞋'));
    const ids = slippers.map(({ item }) => String(item.id));
    expect(ids.length).toBeGreaterThan(1);
    marksHost.mark('clothing', ids);
    Object.assign(host, { settled: { manna: true }, found: { manna: allBut('manna', ['拖鞋']) } });
    await show();
    const own = () => marked('data-gift-own', undefined, marked('data-gift-later', '拖鞋'))!;
    const id = own().getAttribute('data-gift-own');
    expect(own().getAttribute('aria-pressed')).toBe('true');
    await click(own());
    expect([own().getAttribute('data-gift-own'), own().getAttribute('aria-pressed')]).toEqual([id, 'false']);
  });

  it('takes what was given out of the backpack and notes what was found out, and undoes both', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    await show();
    await click(marked('data-gift-give', undefined, card('yunguo'))!);
    expect(host.sent.yunguo).toMatchObject({ gift: '30109', day: expect.stringMatching(/^\d{4}-\d\d-\d\d$/) });
    expect(host.found.yunguo.love[30109]).toBe(true);
    expect(host.bag.planting[30109]).toBe(1);
    const given = marked('data-gift-given', 'yunguo')!;
    expect(given.textContent).toContain('今天送了竹子');
    await click(marked('data-gift-undo', undefined, given)!);
    expect(host.sent).toEqual({});
    expect(host.found.yunguo.love[30109]).toBe(false);
    expect(host.bag.planting[30109]).toBe(2);
    expect(gift('yunguo')).toBe('竹子');
  });

  it('leaves it to the record what an undone gift changes back, so that any device can do it', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    await show();
    await click(marked('data-gift-give', undefined, card('yunguo'))!);
    await click(marked('data-gift-undo', undefined, marked('data-gift-given', 'yunguo')!)!);
    expect(host.asked).toEqual([
      ['default', { sent: { yunguo: { day: expect.any(String), gift: '30109', learned: { kind: 'love', key: '30109' }, uses: { 30109: 1 } } } }],
      ['default', { sent: { yunguo: null } }],
    ]);
  });

  it('takes a piece for each of two neighbors who get the same thing one right after the other', async () => {
    const two = ['isaki', 'tika'];
    const [fence] = Object.keys(host.bag.furniture);
    Object.assign(host, { settled: { isaki: true, tika: true }, found: Object.fromEntries(two.map((id) => [id, allBut(id, ['木制'])])) });
    await show();
    expect(two.map(gift)).toEqual(['旷野木栅栏', '旷野木栅栏']);
    let answer = () => {};
    host.answers = new Promise((done) => { answer = done; });
    // The page still shows three of them at the second click.
    for (const id of two) await click(marked('data-gift-give', undefined, card(id))!);
    expect(told(useBackpack.getState().record?.inventory)!.items[fence].levels[0].count).toBe(3);
    await React.act(async () => { answer(); await new Promise((done) => setTimeout(done, 0)); });
    expect(host.bag.furniture[fence]).toBe(1);
    expect(two.map((id) => marked('data-gift-given', id) !== undefined)).toEqual([true, true]);
  });

  it('takes the materials of something made off the backpack, so that no one else is promised them', async () => {
    const two = ['isaki', 'tika'];
    Object.assign(host, { settled: { isaki: true, tika: true }, found: Object.fromEntries(two.map((id) => [id, allBut(id, ['木制'])])), bag: { planting: { 30104: 3 }, furniture: {} } });
    nothingLeft();
    await show();
    const [first] = two.filter((id) => gift(id));
    const [second] = two.filter((id) => !gift(id));
    expect([gift(first), marked('data-gift-from', undefined, card(first))!.getAttribute('data-gift-from')]).toEqual(['旷野木栅栏', 'craft']);
    await click(marked('data-gift-give', undefined, card(first))!);
    expect(host.bag.planting).toEqual({});
    expect(gift(second)).toBeUndefined();
    await click(marked('data-gift-undo', undefined, marked('data-gift-given', first)!)!);
    expect(host.bag.planting).toEqual({ 30104: 3 });
  });

  it('queues as many pieces as the plan has to be made, and is done with no fewer', async () => {
    const two = ['isaki', 'tika'];
    Object.assign(host, { settled: { isaki: true, tika: true }, found: Object.fromEntries(two.map((id) => [id, allBut(id, ['木制'])])), bag: { planting: { 30104: 6 }, furniture: {} } });
    nothingLeft();
    await show();
    const [fence] = [...new Set(two.map(gift))];
    const id = String((await loadLivingEntries()).get(fence!)!.item.id);
    const buttons = () => two.map((neighbor) => marked('data-craft-toggle', undefined, card(neighbor))!);
    const queued = () => useCraftQueueStore.getState().entries.map(({ id: made, count }) => [made, count]);
    expect(buttons().map((button) => [button.textContent, button.getAttribute('aria-pressed')])).toEqual([['自动制作 ×2', 'false'], ['自动制作 ×2', 'false']]);
    // One of them was on the list before, as wished for: that is not enough for both.
    await React.act(async () => useCraftQueueStore.getState().atLeast([{ id, count: 1 }]));
    expect(buttons().map((button) => button.getAttribute('aria-pressed'))).toEqual(['false', 'false']);
    await click(buttons()[0]);
    expect(queued()).toEqual([[id, 2]]);
    expect(buttons().map((button) => button.getAttribute('aria-pressed'))).toEqual(['true', 'true']);
    await click(buttons()[1]);
    expect(queued()).toEqual([]);
  });

  it('offers a dish that Auto-Cook would skip with its settings, and says that it would', async () => {
    // 鹤玉 loves 地三鲜, which takes a purple eggplant. The default range ends at blue.
    const dish = recipeByName.get('地三鲜')!;
    const purple = slotCandidates(dish).map((slot) => slot.find((id) => cookingItems[id].quality === 2)!);
    Object.assign(host, {
      settled: { heyu: true }, found: { heyu: allBut('heyu', ['地三鲜']) }, bag: { furniture: {} }, cooks: true,
      recipes: { [dish.id]: { state: 'unlocked', proficiency: 4, source: 'scan', updated_at: null } },
      ingredients: Object.fromEntries(purple.map((id) => [id, [1]])),
    });
    await show();
    const from = () => marked('data-gift-from', undefined, card('heyu'))!;
    const button = () => marked('data-autocook-toggle', dish.id);
    expect([gift('heyu'), from().getAttribute('data-gift-from'), button()]).toEqual(['地三鲜', 'cook', undefined]);
    expect(from().textContent).toContain('食材够，但超出自动做菜的设置');
    const settings = useAutoCookPlanStore.getState();
    await React.act(async () => settings.change({ maxQuality: 'purple' }));
    expect(from().textContent).not.toContain('超出');
    await click(button()!);
    expect(useAutoCookPlanStore.getState().plan.entries).toMatchObject([{ recipe: dish.id, portions: 1 }]);
    // The last potato is to be kept.
    await React.act(async () => settings.editReserve(() => ({ [purple[0]]: { keep: { 0: 1 } } })));
    expect([gift('heyu'), button()]).toEqual(['地三鲜', undefined]);
    // A dish never cooked is no matter of the settings: it has to be explored first, and the button asks about that.
    host.recipes = { [dish.id]: { state: 'unlocked', proficiency: 0, source: 'scan', updated_at: null } };
    await React.act(async () => useCookingRecordStore.getState().load());
    expect([gift('heyu'), button() !== undefined]).toEqual(['地三鲜', true]);
  });

  it('counts what was bought for a neighbor among the five pieces of the day', async () => {
    const all = [...neighborById.values()];
    Object.assign(host, { settled: Object.fromEntries(all.map(({ id }) => [id, true])), found: Object.fromEntries(all.map(({ id, gifts }) => [id, allBut(id, gifts.like.map(({ name }) => name))])), bag: { furniture: {} } });
    await show();
    const bought = () => elements().filter((element) => element.getAttribute('data-gift-from') === 'shop');
    const giveOne = () => click(marked('data-gift-give', undefined, all.map(({ id }) => marked('data-gift-for', id)).find((row) => row && marked('data-gift-from', 'shop', row)))!);
    expect(bought()).toHaveLength(5);
    await giveOne();
    await giveOne();
    expect(bought()).toHaveLength(3);
    // The wishlist sends no one out for more either, and undoing a gift frees a purchase again.
    expect(purchasesLeft(today())).toBe(3);
    await click(marked('data-gift-undo', undefined, marked('data-gift-given')!)!);
    expect(bought()).toHaveLength(4);
  });

  it('only notes the day when something else was given', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    await show();
    await click(marked('data-gift-sent', undefined, card('yunguo'))!);
    expect(host.sent.yunguo.gift).toBeNull();
    expect([host.found.yunguo.love[30109], host.bag.planting[30109]]).toEqual([false, 2]);
    expect(marked('data-gift-given', 'yunguo')!.textContent).toContain('今天送过了');
  });

  it('does not make up a number for what is in the backpack without one', async () => {
    const [, helmet] = Object.keys(host.bag.furniture);
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子', '黑色']) }, bag: { planting: { 30109: null }, furniture: { [helmet]: null } } });
    await show();
    const [test, bamboo] = elements(card('yunguo')).filter((element) => element.textContent.startsWith('背包') && element.localName === 'p');
    expect([test.textContent, gift('yunguo'), bamboo.textContent]).toEqual(['背包里有', '竹子', '背包里有']);
    await click(marked('data-gift-give', undefined, card('yunguo'))!);
    expect(host.bag.planting).toEqual({ 30109: null });
  });

  it('gives a thing without a number away once, and again only when that was undone', async () => {
    const [fence] = Object.keys(host.bag.furniture);
    const both = ['isaki', 'tika'];
    Object.assign(host, { settled: { isaki: true, tika: true }, found: Object.fromEntries(both.map((id) => [id, allBut(id, ['木制'])])), bag: { furniture: { [fence]: null } } });
    await show();
    const offered = () => both.filter((id) => card(id) && marked('data-gift-from', 'bag', card(id)));
    const [first, ...others] = offered();
    expect([gift(first), others]).toEqual(['旷野木栅栏', []]);
    await click(marked('data-gift-give', undefined, card(first))!);
    // Nobody knows how many there are, and nobody has seen another one.
    expect([host.bag.furniture, offered()]).toEqual([{ [fence]: null }, []]);
    await click(marked('data-gift-undo', undefined, marked('data-gift-given', first)!)!);
    expect(offered()).toHaveLength(1);
  });

  describe('goes on without what was just given', () => {
    const both = ['isaki', 'tika'];
    /** Both like what is made of wood, and there is one fence, or so many that nobody could count them */
    const giveOne = async (count: number | null) => {
      const [fence] = Object.keys(host.bag.furniture);
      Object.assign(host, { settled: { isaki: true, tika: true }, found: Object.fromEntries(both.map((id) => [id, allBut(id, ['木制'])])), bag: { furniture: { [fence]: count } } });
      await show();
      const offered = () => both.filter((id) => card(id) && marked('data-gift-from', 'bag', card(id)));
      const [first] = offered();
      return { first, offered, give: () => click(marked('data-gift-give', undefined, card(first))!) };
    };

    it.each([1, 2, null])('while the backpack is still being read (there were %s)', async (count) => {
      const { first, offered, give } = await giveOne(count);
      const read = Promise.withResolvers<void>();
      host.bagAnswers = read.promise;
      await give();
      expect(marked('data-gift-given', first)).toBeDefined();
      expect(offered()).toEqual([]);
      await React.act(async () => { read.resolve(); await new Promise((done) => setTimeout(done, 0)); });
      expect(offered()).toHaveLength(count === 2 ? 1 : 0);
    });

    it('also when the host does not say that the backpack has changed', async () => {
      const { offered, give } = await giveOne(2);
      const listening = host.changed;
      host.changed = {};
      await give();
      host.changed = listening;
      expect(offered().map((id) => card(id).textContent)).toEqual([expect.stringContaining(i18n.t('bag.count', { count: 1 }))]);
    });

    it('and without all of the backpack when it cannot be read again, until it can', async () => {
      const { first, offered, give } = await giveOne(2);
      host.bagBroken = true;
      await give();
      expect(marked('data-gift-given', first)).toBeDefined();
      expect(offered()).toEqual([]);
      expect(elements().map((element) => (element.getAttribute('role') === 'alert' ? element.textContent : '')).join()).toContain(i18n.t('records.names.backpack'));
      host.bagBroken = false;
      await React.act(async () => loadBackpack());
      expect(offered()).toHaveLength(1);
    });
  });

  it('notes nothing as found out when a gift could show one of two things', async () => {
    const stool = (await loadLivingEntries()).get('布艺小方凳')!.item; // yellow and wooden
    Object.assign(host, { settled: { isaki: true }, found: { isaki: allBut('isaki', ['黄色', '木制']) }, bag: { furniture: { [stool.id]: 1 } } });
    nothingLeft();
    await show();
    expect([gift('isaki'), card('isaki').textContent]).toEqual(['布艺小方凳', expect.stringContaining('可能是新喜好 · 黄色')]);
    await click(marked('data-gift-give', undefined, card('isaki'))!);
    expect(host.sent.isaki.gift).toBe(String(stool.id));
    expect([host.found.isaki.like['#黄色'], host.found.isaki.like['#木制']]).toEqual([false, false]);
  });

  it('goes on with the account that a task was run for while the page is open', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    await show();
    Object.assign(host, { account: 'CN:100000002', settled: { yunguo: true, tika: true }, found: { yunguo: allBut('yunguo', []) } });
    Object.assign(marksHost, { active: 'CN:100000002', accounts: ['CN:100000002'] });
    // This is all that says so.
    await React.act(async () => { for (const refresh of host.changed['records-written']) refresh(); await new Promise((done) => setTimeout(done, 0)); });
    expect(card('tika')).toBeDefined();
    await click(marked('data-gift-sent', undefined, card('yunguo'))!);
    expect(host.asked.map(([account]) => account)).toEqual(['CN:100000002']);
  });

  it('keeps to the account chosen on the page, also after a task, and goes by the backpack of that one', async () => {
    const [mine, other] = ['CN:100000001', 'CN:100000002'];
    Object.assign(host, { account: mine, accounts: [mine, other], settled: { yunguo: true }, found: { yunguo: allBut('yunguo', ['竹子']) } });
    Object.assign(marksHost, { active: mine, accounts: [mine, other] });
    host.otherBag = { furniture: { [String((await loadLivingEntries()).get('深绿街心栅栏')!.item.id)]: 1 } };
    await show();
    expect([marked('data-selected')!.getAttribute('data-selected'), gift('yunguo')]).toEqual([mine, '竹子']);
    await click(marked('data-option', other)!);
    await React.act(async () => { for (const refresh of host.changed['records-written']) refresh(); await new Promise((done) => setTimeout(done, 0)); });
    expect(marked('data-selected')!.getAttribute('data-selected')).toBe(other);
    expect([gift('yunguo'), marked('data-gift-from', undefined, card('yunguo'))!.getAttribute('data-gift-from')]).toEqual(['深绿街心栅栏', 'bag']);
    await click(marked('data-gift-sent', undefined, card('yunguo'))!);
    expect(host.asked.map(([account]) => account)).toEqual([other]);
  });

  it('starts anew with another account: what can be taken back, and how many pieces it can buy', async () => {
    const [mine, other] = ['CN:100000001', 'CN:100000002'];
    Object.assign(host, {
      account: mine, accounts: [mine, other], bag: { furniture: {} },
      settled: { yunguo: true, harpeno: false, isaki: true }, found: { yunguo: allBut('yunguo', []), harpeno: allBut('harpeno', []), isaki: allBut('isaki', ['木制']) },
    });
    Object.assign(marksHost, { active: mine, accounts: [mine, other] });
    nothingLeft(mine);
    await show();
    await click(marked('data-gift-away')!.elements('button')[0] as WorkbenchElement);
    const taken = () => [marked('data-gift-not-settled', undefined, card('harpeno')) !== undefined, marked('data-gift-from', 'shop') !== undefined];
    expect(taken()).toEqual([true, false]);
    await click(marked('data-option', other)!);
    expect(taken()).toEqual([false, true]);
  });

  it('remembers for each account what another gift was asked for instead of', async () => {
    const [mine, other] = ['CN:100000001', 'CN:100000002'];
    Object.assign(host, { account: mine, accounts: [mine, other], bag: {}, settled: { tika: true }, found: { tika: allBut('tika', ['木制']) } });
    Object.assign(marksHost, { active: mine, accounts: [mine, other] });
    await show();
    const first = gift('tika');
    await click(marked('data-gift-another', undefined, card('tika'))!);
    const second = gift('tika');
    expect([first, second]).toEqual([expect.any(String), expect.not.stringMatching(`^${first}$`)]);
    await click(marked('data-option', other)!);
    expect(gift('tika')).toBe(first);
    await click(marked('data-gift-another', undefined, card('tika'))!);
    await click(marked('data-gift-another', undefined, card('tika'))!);
    await click(marked('data-option', mine)!);
    expect(gift('tika')).toBe(second);
  });

  it('says so when the record cannot be read, instead of offering what it could not save', async () => {
    marksHost.mark('neighbor', ['yunguo']);
    host.broken = true;
    await show();
    const unreadable = () => {
      expect(elements().map((element) => element.getAttribute('data-gift-for')).filter(Boolean)).toEqual([]);
      expect(marked('data-gift-plan-empty')).toBeUndefined();
      expect(marked('data-gift-sent')).toBeUndefined();
    };
    unreadable();
    host.broken = false;
    await React.act(async () => useNeighborRecord.getState().load());
    expect(card('yunguo')).toBeDefined();
    // It may be another account's by now.
    host.broken = true;
    await React.act(async () => useNeighborRecord.getState().load());
    unreadable();
  });

  it('gives nothing to neighbors that only another account has met', async () => {
    // Each got a copy of the marks from when all accounts shared them.
    Object.assign(marksHost, { active: 'CN:100000002', accounts: ['CN:100000002', 'CN:100000001'] });
    marksHost.mark('neighbor', ['yunguo', 'tika', 'heyu']);
    Object.assign(host, { account: 'CN:100000002', accounts: ['CN:100000002', 'CN:100000001'] });
    const cards = () => elements().map((element) => element.getAttribute('data-gift-for')).filter(Boolean).sort();
    await show();
    // As long as nothing says whom this account has met, those marks have to do.
    expect(cards()).toEqual(['heyu', 'tika', 'yunguo']);
    await click(marked('data-gift-not-settled', undefined, card('heyu'))!);
    expect(cards()).toEqual(['tika', 'yunguo']);
    // A scan sees every one of them.
    Object.assign(host.settled, { yunguo: true, isaki: false });
    Object.assign(host.found, { yunguo: allBut('yunguo', []), isaki: allBut('isaki', []) });
    await React.act(async () => useNeighborRecord.getState().load());
    expect(cards()).toEqual(['yunguo']);
    expect(marked('data-gift-away')!.elements('button').map((name) => name.textContent)).toEqual(['伊佐奇', '鹤玉']);
    // With one account only, whoever was marked as met since the scan is one of its own.
    host.accounts = ['CN:100000002'];
    await React.act(async () => useNeighborRecord.getState().load());
    expect(cards()).toEqual(['tika', 'yunguo']);
  });

  it('forgets on the next day who was given something', async () => {
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', []) }, sent: { yunguo: { day: '2020-01-01', gift: '30109' } } });
    await show();
    expect(card('yunguo')).toBeDefined();
    expect(marked('data-gift-given')).toBeUndefined();
  });

  it('keeps on this device what was chosen, in the form it always had', async () => {
    localStorage.setItem('obsyc-gift-plan-v1', '{"goal":"visits","giveLast":"?"}');
    Object.assign(host, { settled: { yunguo: true }, found: { yunguo: allBut('yunguo', []) } });
    await show();
    const chosen = () => [marked('data-gift-goal', 'visits')!, marked('data-gift-last')!].map((button) => button.getAttribute('aria-pressed'));
    expect(chosen()).toEqual(['true', 'true']);
    await click(marked('data-gift-goal', 'cost')!);
    await click(marked('data-gift-last')!);
    expect(chosen()).toEqual(['false', 'false']);
    expect(localStorage.getItem('obsyc-gift-plan-v1')).toBe('{"goal":"cost","giveLast":false}');
  });

  it('gives away no last piece of furniture when that is switched off', async () => {
    const three = ['isaki', 'tika', 'harpeno'];
    Object.assign(host, { settled: Object.fromEntries(three.map((id) => [id, true])), found: Object.fromEntries(three.map((id) => [id, allBut(id, ['木制'])])) });
    const [fence] = Object.keys(host.bag.furniture);
    giftPlanOptions.change((now) => ({ ...now, giveLast: false }));
    await show();
    const given = [];
    for (const count of [3, 2, 1]) {
      host.bag.furniture = { [fence]: count };
      await React.act(async () => { await loadBackpack(); });
      given.push(elements().filter((element) => element.getAttribute('data-gift-from') === 'bag').length);
    }
    expect(given).toEqual([2, 1, 0]);
  });

  it('suggests another thing when asked, and notes a dislike that was tried', async () => {
    Object.assign(host, { settled: { yunguo: true, tika: true }, found: { yunguo: allBut('yunguo', ['黑色']), tika: allBut('tika', ['木制']) } });
    await show();
    expect(gift('tika')).toBe('旷野木栅栏');
    await click(marked('data-gift-another', undefined, card('tika'))!);
    expect(gift('tika')).not.toBe('旷野木栅栏');
    await click(marked('data-gift-tried', undefined, card('yunguo'))!);
    expect(host.found.yunguo.dislike['#黑色']).toBe(true);
    expect(marked('data-gift-test')).toBeUndefined();
  });
});
