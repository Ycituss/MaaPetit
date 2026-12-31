/**
 * Two pages of one browser have both seen what was kept, and neither has heard of the other yet. Each changes something, and both changes
 * are kept: a change says what to make of what is saved at that moment (`records/device/deviceRecord.ts`). A page that saves what it has
 * instead writes the old state over the other's change, and nobody notices.
 *
 * Something new kept on this device has a line here as well. What the host keeps, it puts together entry by entry itself.
 */
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { StockNote } from '@/records/flowerInventory/flowerInventory';
import type { Observation } from '@/records/flowerJournal/flowerJournal';
import type { SavedFlowerPlan } from '@/records/flowerPlan/flowerPlan';

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const kept = new Map<string, string>();
beforeEach(() => {
  kept.clear();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => kept.get(key) ?? null,
    setItem: (key: string, text: string) => void kept.set(key, text),
    removeItem: (key: string) => void kept.delete(key),
  });
});
afterEach(() => vi.unstubAllGlobals());

/** A page of its own, opened now: it has read what there is */
async function open() {
  vi.resetModules();
  vi.stubGlobal('window', new EventTarget());
  const [shopping, prices, aggregator] = await Promise.all([import('@/records/shoppingList/store'), import('@/records/priceAlerts/store'), import('@/records/aggregator/store')]);
  const [plans, queue, options, corrections, albumMarks, flowers, flowerPlan, flowerJournal, cropNotes, dailyChecklist] = await Promise.all([
    import('@/records/cookingPlan/cookingAutoCookPlanStore'), import('@/records/craftQueue/store'), import('@/records/giftPlan/giftPlanOptionsStore'),
    import('@/records/album/albumCorrectionsStore'), import('@/records/album/albumMarksStore'), import('@/records/flowerInventory/store'),
    import('@/records/flowerPlan/store'), import('@/records/flowerJournal/store'), import('@/records/cropNotes/store'),
    import('@/records/dailyChecklist/store'),
  ]);
  return {
    ...options, ...corrections, ...albumMarks, ...shopping, ...prices, ...aggregator,
    // The dialog of the identities, opened now
    opened: aggregator.savedIdentities(),
    editCraftPreset: queue.editCraftPreset,
    crafts: queue.useCraftQueueStore.getState(), cook: plans.useAutoCookPlanStore.getState(), explore: plans.useExplorePlanStore.getState(),
    flowers: flowers.useFlowerInventory.getState(), garden: flowerPlan.useFlowerPlanStore.getState(), journal: flowerJournal.useFlowerJournal.getState(),
    crops: cropNotes.useCropNotes.getState(),
    checklist: dailyChecklist.useDailyChecklistStore.getState(),
  };
}
type Page = Awaited<ReturnType<typeof open>>;
type Change = (page: Page) => unknown;

const [CHAIR, BED, LAMP] = ['1142', '1836', '1128'];
const ME = 'CN:500000001';
const correction = (raw: string, label: string): Change => ({ rememberChoices }) =>
  rememberChoices({ fish: { count: 1, names: [raw] } }, [{ tab: 'fish', raw, index: 0, candidates: [label] }], new Map([[0, label]]));
const recipes = (saved: unknown) => (saved as { entries: { recipe: string; portions: number | 'skip' }[] }).entries.map(({ recipe, portions }) => [recipe, portions]);
const queued = { entries: [{ id: CHAIR, count: 2 }, { id: BED, count: 1 }], made: {}, unsettled: null, settled: null };
const run = { session: 's', run: 'r', made: {} };
const started = { kept: { ...queued, unsettled: { session: 's', run: 'r', taken: {} } }, beside: { 'obsyc-craft-run-v1': run } };
const profile = (id: string) => ({ id, label: id, starCode: 'AB12CD34', authorName: '', authorUid: '' });
const planned = { entries: [{ recipe: '时鱼汤', portions: 5, materials: [] }, { recipe: '天然沙拉', portions: 2, materials: [] }] };

const observed = (day: string): Observation => ({
  id: day, day, version: '', weather: '', stage: '', watered: false, guest: 0, npc: 0, rate: 0.08, predicted: 1, actual: [0, 0, 0, 0], byproducts: 0, interference: false,
  garden: { family: 'daisy', rows: 1, cols: 1, cells: ['teal'], obstacles: [false], boundaryMode: 'walled', targets: ['lime'] },
});

/** By key: what was kept, and `beside` it under other keys, what one page and then the other does, and what of it has to be there in the end */
const CHANGES: Record<string, { says: string; kept?: unknown; beside?: Record<string, unknown>; one: Change; other: Change; both: (saved: never) => [saved: unknown, both: unknown] }[]> = {
  'obsyc-craft-presets-v1': [
    { says: 'each saves a different preset', one: ({ editCraftPreset }) => editCraftPreset('a', null, queued.entries),
      other: ({ editCraftPreset }) => editCraftPreset('b', null, [{ id: LAMP, count: 3 }]),
      both: (saved) => [saved, { a: queued.entries, b: [{ id: LAMP, count: 3 }] }] },
    { says: 'one updates a preset while the other is confirming its deletion', kept: { a: queued.entries },
      one: ({ editCraftPreset }) => editCraftPreset('a', queued.entries, [{ id: BED, count: 4 }]),
      other: ({ editCraftPreset }) => editCraftPreset('a', queued.entries, null),
      both: (saved) => [saved, { a: [{ id: BED, count: 4 }] }] },
  ],
  'obsyc-craft-queue-v1': [
    { says: 'a stale import cannot replace a queue changed in another window', kept: queued,
      one: ({ crafts }) => crafts.atLeast([{ id: LAMP, count: 3 }]),
      other: ({ crafts }) => crafts.importBatch(queued.entries, [{ id: CHAIR, count: 7 }], true),
      both: ({ entries }: typeof queued) => [entries, [...queued.entries, { id: LAMP, count: 3 }]] },
    { says: 'one adds a piece, one sets another count', kept: queued, one: ({ crafts }) => crafts.atLeast([{ id: LAMP, count: 3 }]), other: ({ crafts }) => crafts.setCount(CHAIR, 5),
      both: ({ entries }: typeof queued) => [entries, [{ id: CHAIR, count: 5 }, { id: BED, count: 1 }, { id: LAMP, count: 3 }]] },
    { says: 'one takes a piece out, one moves it', kept: queued, one: ({ crafts }) => crafts.remove(BED), other: ({ crafts }) => crafts.move(BED, -1), both: ({ entries }: typeof queued) => [entries, [{ id: CHAIR, count: 2 }]] },
    // Emptied is what the player saw, and what comes back is what was taken out
    { says: 'one adds a piece, one empties the queue', kept: queued, one: ({ crafts }) => crafts.atLeast([{ id: LAMP, count: 1 }]), other: ({ crafts }) => crafts.clear(), both: ({ entries }: typeof queued) => [entries, [{ id: LAMP, count: 1 }]] },
    { says: 'one adds a piece, one empties the queue and takes that back', kept: queued, one: ({ crafts }) => crafts.atLeast([{ id: LAMP, count: 1 }]), other: ({ crafts }) => crafts.clear()(), both: ({ entries }: typeof queued) => [entries, [...queued.entries, { id: LAMP, count: 1 }]] },
    // What a run has made is taken off once, whoever reads its report, and off what the queue is by then
    { says: 'one adds to a piece, one takes off what was made of it', ...started, one: ({ crafts }) => crafts.atLeast([{ id: CHAIR, count: 4 }]), other: ({ crafts }) => crafts.take('s', [{ id: CHAIR, made: 1 }]),
      both: ({ entries }: typeof queued) => [entries[0], { id: CHAIR, count: 3 }] },
    { says: 'both take off what was made', ...started, one: ({ crafts }) => crafts.take('s', [{ id: CHAIR, made: 1 }]), other: ({ crafts }) => crafts.take('s', [{ id: CHAIR, made: 1 }]),
      both: ({ entries }: typeof queued) => [entries[0], { id: CHAIR, count: 1 }] },
  ],
  'obsyc-craft-run-v1': [
    // The host makes one queue at a time, and the page that comes second goes on with that one
    { says: 'each starts a run', one: ({ crafts }) => crafts.begin('s', 'r', []), other: ({ crafts }) => crafts.begin('t', 'q', []), both: (saved) => [saved, run] },
    { says: 'one starts a run, one adds a piece', one: ({ crafts }) => crafts.begin('s', 'r', []), other: ({ crafts }) => crafts.atLeast([{ id: LAMP, count: 1 }]), both: (saved) => [saved, run] },
  ],
  'obsyc-cooking-autocook-plan-v1': [
    { says: 'one adds a dish, one sets the portions of another', kept: planned, one: ({ cook }) => cook.atLeast([{ recipe: '菌菇汤', portions: 3 }]), other: ({ cook }) => cook.editEntries((entries) => entries.map((entry) => (entry.recipe === '时鱼汤' ? { ...entry, portions: 9 } : entry))),
      both: (saved) => [recipes(saved), [['时鱼汤', 9], ['天然沙拉', 2], ['菌菇汤', 3]]] },
    { says: 'one sets the quality, one what is kept back', kept: planned, one: ({ cook }) => cook.change({ maxQuality: 'purple' }), other: ({ cook }) => cook.editReserve((reserve) => ({ ...reserve, 41002: { keep: { 1: 4 } } })),
      both: ({ maxQuality, reserve }: { maxQuality: string; reserve: object }) => [[maxQuality, reserve], ['purple', { 41002: { keep: { 1: 4 } } }]] },
    { says: 'one adds a dish, one empties the plan', kept: planned, one: ({ cook }) => cook.atLeast([{ recipe: '菌菇汤' }]), other: ({ cook }) => cook.clear(), both: (saved) => [recipes(saved), [['菌菇汤', 5]]] },
  ],
  'obsyc-cooking-explore-plan-v1': [
    { says: 'each adds a dish', one: ({ explore }) => explore.atLeast([{ recipe: '时鱼汤' }]), other: ({ explore }) => explore.atLeast([{ recipe: '菌菇汤' }]), both: (saved) => [recipes(saved).map(([recipe]) => recipe), ['时鱼汤', '菌菇汤']] },
  ],
  'obsyc-gift-plan-v1': [
    { says: 'each sets another option', one: ({ giftPlanOptions }) => giftPlanOptions.change((now) => ({ ...now, goal: 'visits' })), other: ({ giftPlanOptions }) => giftPlanOptions.change((now) => ({ ...now, giveLast: false })),
      both: (saved) => [saved, { goal: 'visits', giveLast: false }] },
  ],
  'obsyc-flower-inventory-v1': [
    { says: 'one counts a flower, a scan another', kept: { 'moon_rose:mauve': 2 }, one: ({ flowers }) => flowers.setCount('lily', 'mauve', 3), other: ({ flowers }) => flowers.counted({ 'moon_rose:mauve': 5 }),
      both: (saved) => [saved, { 'moon_rose:mauve': 5, 'lily:mauve': 3 }] },
  ],
  'obsyc-flower-ledger-v1': [
    { says: 'each notes something else about a flower', one: ({ flowers }) => flowers.setNote('lily', 'mauve', 'reserve', 2), other: ({ flowers }) => flowers.setNote('lily', 'mauve', 'picked', 1),
      both: ({ 'lily:mauve': { reserve, picked } }: Record<string, StockNote>) => [[reserve, picked], [2, 1]] },
  ],
  'obsyc-flower-plan-v1': [
    { says: 'one sets the goal, one the edge of the bed', one: ({ garden }) => garden.change({ objective: 'max_expected' }), other: ({ garden }) => garden.change({ boundaryMode: 'walled' }),
      both: ({ plan: { objective, boundaryMode } }: SavedFlowerPlan) => [[objective, boundaryMode], ['max_expected', 'walled']] },
    { says: 'one goes to another tab, one sets the goal', one: ({ garden }) => garden.setShowSimulator(true), other: ({ garden }) => garden.change({ objective: 'max_expected' }),
      both: ({ plan: { objective }, showSimulator }: SavedFlowerPlan) => [[objective, showSimulator], ['max_expected', true]] },
  ],
  'obsyc-flower-journal-v1': [
    { says: 'one writes a day down, one takes another out', kept: [observed('2026-01-01')], one: ({ journal }) => journal.add(observed('2026-01-02')), other: ({ journal }) => journal.remove('2026-01-01'),
      both: (saved: Observation[]) => [saved.map(({ day }) => day), ['2026-01-02']] },
  ],
  'obsyc-crop-meta-v1': [
    { says: 'one sets the level, one the pity', one: ({ crops }) => crops.setLevel(9), other: ({ crops }) => crops.setPity(3), both: (saved) => [saved, { plantingLevel: 9, pityCount: 3 }] },
  ],
  'obsyc-daily-checklist-v1': [
    {
      says: 'one ticks an item, one ticks another on the same day',
      one: ({ checklist }) => checklist.toggleItem('buy_star_anchors', 1, 'server_daily', 'cn', Date.UTC(2026, 11, 28, 8, 0, 0)),
      other: ({ checklist }) => checklist.toggleItem('check_mailbox', 1, 'server_daily', 'cn', Date.UTC(2026, 11, 28, 8, 0, 0)),
      both: ({ progressByBucket }: { progressByBucket: Record<string, Record<string, number>> }) => [
        progressByBucket['cn:2026-12-28'],
        { buy_star_anchors: 1, check_mailbox: 1 },
      ],
    },
    {
      says: 'one hides an item, one toggles auto-sync',
      one: ({ checklist }) => checklist.toggleHidden('monthly_card'),
      other: ({ checklist }) => checklist.setAutoSyncTasks(false),
      both: ({ hiddenIds, autoSyncTasks }: { hiddenIds: string[]; autoSyncTasks: boolean }) => [
        [hiddenIds, autoSyncTasks],
        [['monthly_card'], false],
      ],
    },
  ],
  // One number each: the later one counts
  'obsyc-flower-max-count-v1': [{ says: 'each sets another limit', one: ({ garden }) => garden.setMaxFlowerCount(50), other: ({ garden }) => garden.setMaxFlowerCount(60), both: (saved) => [saved, 60] }],
  'obsyc-flower-solver-seconds-v1': [{ says: 'each sets another time', one: ({ garden }) => garden.setSeconds(9), other: ({ garden }) => garden.setSeconds(12), both: (saved) => [saved, 12] }],
  'obsyc-album-corrections-v1': [
    { says: 'each remembers a name', one: correction('草鱼王', '草鱼'), other: correction('青鱼王', '青鱼'), both: (saved: { raw: string }[]) => [saved.map(({ raw }) => raw), ['草鱼王', '青鱼王']] },
  ],
  'obsyc-album-kept-v1': [
    { says: 'each spares a mark', one: ({ keepMarks }) => keepMarks([{ group: 'creature', ids: ['41002'], names: [] }], ME), other: ({ keepMarks }) => keepMarks([{ group: 'creature', ids: ['41006'], names: [] }], ME),
      both: (saved) => [saved, { [`creature ${ME}`]: ['41002', '41006'] }] },
  ],
  'obsyc.aggregator.favorites': [
    { says: 'one puts a thing on the list, one sets how many of another', kept: [{ itemName: '桌子', quantity: 1 }], one: ({ setShoppingQuantity }) => setShoppingQuantity({ itemName: '灯' }, 2), other: ({ setShoppingQuantity }) => setShoppingQuantity({ itemName: '桌子' }, 5),
      both: (saved) => [saved, [{ itemName: '灯', quantity: 2 }, { itemName: '桌子', quantity: 5 }]] },
    { says: 'one puts a thing on the list, one takes another off', kept: [{ itemName: '桌子', quantity: 1 }], one: ({ setShoppingQuantity }) => setShoppingQuantity({ itemName: '灯' }, 2), other: ({ removeShoppingItem }) => removeShoppingItem('桌子'),
      both: (saved) => [saved, [{ itemName: '灯', quantity: 2 }]] },
  ],
  'obsyc.aggregator.itemSubscriptions': [
    { says: 'one adds a reminder, one takes another away', kept: [{ id: 'a', itemName: '桌子', remindAt: 5 }], one: ({ addShoppingReminder }) => addShoppingReminder('灯', 6), other: ({ removeShoppingReminder }) => removeShoppingReminder('a'),
      both: (saved: { itemName: string }[]) => [saved.map(({ itemName }) => itemName), ['灯']] },
  ],
  'obsyc.aggregator.vegetablePriceSubscriptions': [
    { says: 'one adds a crop, one sets the price of another', kept: [{ id: 'a', crop: '番茄', target: 40 }], one: ({ addPriceAlert }) => addPriceAlert('小麦', 20), other: ({ setPriceTarget }) => setPriceTarget('a', 30),
      both: (saved: { crop: string; target: number }[]) => [saved.map(({ crop, target }) => [crop, target]), [['小麦', 20], ['番茄', 30]]] },
  ],
  'obsyc.aggregator.identities': [
    { says: 'each saves the dialog with one more in it', kept: { profiles: [profile('a')], defaultId: 'a' }, one: ({ opened, saveIdentities }) => saveIdentities({ ...opened, profiles: [...opened.profiles, profile('b')] }, opened),
      other: ({ opened, saveIdentities }) => saveIdentities({ profiles: [...opened.profiles, profile('c')], defaultId: 'c' }, opened), both: (saved) => [saved, { profiles: ['a', 'c', 'b'].map(profile), defaultId: 'c' }] },
  ],
  'obsyc.aggregator.publishDrafts.v1': [
    { says: 'each writes a draft for another list', one: ({ keepPublishDraft }) => keepPublishDraft('shop', { channel: 'shop', names: '灯' }), other: ({ keepPublishDraft }) => keepPublishDraft('wanted', { channel: 'wanted', itemName: '桌子', itemCount: '1', post: '' }),
      both: (saved) => [Object.keys(saved), ['shop', 'wanted']] },
  ],
  'obsyc.aggregator.liked-items.client': [
    { says: 'one likes a post, one no longer does another', kept: ['shop:a'], one: ({ keepLike }) => keepLike('client', 'shop:b', true), other: ({ keepLike }) => keepLike('client', 'shop:a', false), both: (saved) => [saved, ['shop:b']] },
  ],
  'obsyc.aggregator.myWantedOffers': [
    { says: 'one offers help, one takes his back', kept: ['a'], one: ({ keepOffer }) => keepOffer('b', true), other: ({ keepOffer }) => keepOffer('a', false), both: (saved) => [saved, ['b']] },
  ],
};
/** What is one choice and no more: the later one counts */
const CHOICES = ['obsyc.aggregator.viewMode', 'obsyc.aggregator.shopOcrHotkey', 'obsyc.aggregator.identity'];

describe.each(Object.keys(CHANGES))('two pages with %s', (key) => {
  it.each(CHANGES[key])('$says', async ({ kept: before, beside, one, other, both }) => {
    if (before !== undefined) kept.set(key, JSON.stringify(before));
    Object.entries(beside ?? {}).forEach(([name, value]) => kept.set(name, JSON.stringify(value)));
    const [first, second] = [await open(), await open()];
    vi.stubGlobal('window', new EventTarget()); // nobody tells them
    await one(first);
    await other(second);
    const [saved, wanted] = both(JSON.parse(kept.get(key)!) as never);
    expect(saved).toEqual(wanted);
  });
});

it('has a line for everything that is kept on this device', () => {
  const today = Object.keys(JSON.parse(readFileSync('../tests/fixtures/saved/today/browser.json', 'utf8')) as object);
  expect(today).toEqual(expect.arrayContaining(Object.keys(CHANGES)));
  expect(today.filter((key) => !(key in CHANGES) && !CHOICES.includes(key)), 'say in CHANGES what two pages do with it').toEqual([]);
});
