/**
 * What the releases kept in the browser, in the options of the tasks, and which things they marked (`tests/fixtures/saved`).
 * Players have it, so whatever changes here goes on reading it, and no mark and no plan is lost. The host and the agent have
 * such a test for the files (`obsyc-account/tests/saved_files.rs`, `tests/test_saved_files.py`).
 *
 * `saved/today` is what these pages keep now, written by the first test. The next release adds what is new of it
 * (`scripts/saved_files.py`).
 */
import { readFileSync, readdirSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AlbumGroup } from '@/records/album/albumSync';
import type { Handbook, MarkId } from '@/records/marks/handbookMarks';
import renamedDishes from '../../resource/data/cuisine_renamed.json';
import { LAYERS } from './layers';
import { LONG_AGO, marksHost } from './stubs/marksHost';

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('@/utils/randomUUID', () => ({ randomUUID: () => '01234567-89ab-4cde-8f01-23456789abcd' }));
vi.mock('@/utils/hostClient', async (original) => (await import('./stubs/marksHost')).withMarks(await original<object>()));
afterEach(() => vi.unstubAllGlobals());

const SAVED = '../tests/fixtures/saved';
const ACCOUNT = 'CN:500000001';
type Kept = Record<string, unknown>;

/** Notes of the program: without them it looks once more, or a page has its usual size, and the player has lost nothing */
const NOTES = {
  'obsyc-album-session-v1': 'which scan of the album was the last',
  'obsyc-cuisine-owned-migrated-v1': 'which account has got the marks of dishes from before they were kept for each account',
  'obsyc-marks-for-accounts-v1': 'whether an account has got the marks of the handbooks from before that',
  'obsyc-queue-width-v2': 'how wide the list of the tasks was drawn',
  'obsyc-logs-height-v2': 'how high the log below it was drawn',
};
/** What a page keeps by itself, and the test of what it reads of that */
const BY_THE_PAGE = {
  'obsyc.inference-benchmark.v1': 'benchmarkSection.test.ts',
  'obsyc.musicTemplates.v1': 'musicTemplates.test.ts',
};
/** The marks of a handbook, from before each account had its own. They are read once more to give them to the accounts, but not written any more */
const LISTS: Record<string, string> = {
  'obsyc-creature-owned-v1': 'creature', 'obsyc-crop-owned-v1': 'crop', 'obsyc-flower-owned-v1': 'flower', 'obsyc-furniture-owned-v1': 'furniture',
  'obsyc-clothing-owned-v1': 'clothing', 'obsyc-neighbor-met-v1': 'neighbor', 'obsyc-starsea-visited-v1': 'islet', 'obsyc-starsea-chest-v1': 'chest',
};
/** So are the dishes, and a note that a list has only what was seen */
const RETIRED = [...Object.keys(LISTS), 'obsyc-cuisine-owned-v1', 'obsyc-creature-from-bag-v1'];

/** Kept as a word, not as JSON */
const WORDS = ['obsyc.aggregator.viewMode', 'obsyc.aggregator.shopOcrHotkey'];
const CLIENT = 'client';

/** The pages, opened in a browser that has kept this. */
async function open(kept: Kept) {
  const storage = new Map(Object.entries(kept).map(([key, value]) => [key, WORDS.includes(key) ? String(value) : JSON.stringify(value)]));
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, text: string) => { storage.set(key, text); },
    removeItem: (key: string) => { storage.delete(key); },
  });
  marksHost.reset();
  vi.resetModules(); // what is kept is read when the pages are loaded
  const [shopping, listed, prices, aggregator] = await Promise.all([
    import('@/records/shoppingList/store'), import('@/records/shoppingList/shoppingList'), import('@/records/priceAlerts/store'), import('@/records/aggregator/store'),
  ]);
  const [marks, marking, album, corrections, albumMarks, plans, plan, reserve, queue, gifts, dishes, neighbors, starsea, flowers, flowerPlan, flowerJournal, cropNotes, dailyChecklist] = await Promise.all([
    import('@/records/marks/handbookMarksStore'), import('@/records/marks/handbookMarks'), import('@/records/album/albumSync'),
    import('@/records/album/albumCorrectionsStore'), import('@/records/album/albumMarksStore'), import('@/records/cookingPlan/cookingAutoCookPlanStore'),
    import('@/records/cookingPlan/cookingAutoCookPlan'), import('@/records/cookingPlan/cookingPlanReserve'), import('@/records/craftQueue/store'),
    import('@/records/giftPlan/giftPlanOptionsStore'), import('@/records/cooking/collectedRecipes'), import('@/catalog/handbookNeighbors'), import('@/catalog/handbookStarsea'),
    import('@/records/flowerInventory/store'), import('@/records/flowerPlan/store'), import('@/records/flowerJournal/store'), import('@/records/cropNotes/store'),
    import('@/records/dailyChecklist/store'),
  ]);
  await (await import('@/catalog/livingCatalogs')).loadLivingCatalogs(['furniture', 'clothing']);
  const handbooks: Handbook<MarkId>[] = [
    ...album.ALBUM_GROUPS.filter(album.inHandbook).map(album.handbookOf), neighbors.neighborHandbook, starsea.isletHandbook, starsea.chestHandbook,
  ];
  return {
    kept: () => Object.fromEntries([...storage].map(([key, text]) => [key, WORDS.includes(key) ? text : JSON.parse(text) as unknown])) as Kept,
    ...shopping, ...listed, ...prices, ...aggregator,
    ...marks, ...marking, ...corrections, ...albumMarks, ...plans, ...plan, ...reserve, ...queue, ...gifts, ...dishes, ...flowers, ...flowerPlan, ...flowerJournal, ...cropNotes, ...dailyChecklist, handbooks,
  };
}
type Pages = Awaited<ReturnType<typeof open>>;

interface SavedPlan { entries: { recipe: string; portions: number | 'skip'; target?: string }[] }
/**
 * A plan as it was meant: 0 portions were made until the ingredients ran out, before that was -1 and to leave a dish out
 * was `skip`. A dish that was only to be learned is a matter of the tab 自动探索 since v0.3.0-beta.4, and not cooked.
 */
const meant = ({ entries, ...settings }: SavedPlan) => ({
  ...settings,
  entries: entries.filter(({ portions, target }) => !(target === 'unlock' && portions === 0))
    .map((entry) => ({ ...entry, portions: entry.portions === 'skip' ? 0 : entry.portions === 0 ? -1 : entry.portions, target: 'cook' })),
});

/** What the pages know of all that was kept under a key, and what stands there. The two have to be the same */
type Read = (pages: Pages, kept: never) => [known: unknown, kept: unknown] | Promise<[known: unknown, kept: unknown]>;
const READ: Record<string, Read> = {
  'obsyc-cooking-autocook-plan-v1': ({ useAutoCookPlanStore }, plan: SavedPlan) => [useAutoCookPlanStore.getState().plan, meant(plan)],
  'obsyc-cooking-explore-plan-v1': ({ useExplorePlanStore }, plan: SavedPlan) => [useExplorePlanStore.getState().plan, plan],
  'obsyc-album-corrections-v1': ({ recallChoices }, corrections: { tab: 'fish'; raw: string; label: string }[]) => [
    corrections.flatMap(({ tab, raw, label }) => recallChoices({ [tab]: { count: 1, names: [raw] } }, [{ tab, raw, index: 0, candidates: [label] }])),
    corrections.map((correction) => ({ ...correction, index: 0 })),
  ],
  // Nobody is asked about these again
  'obsyc-album-kept-v1': ({ askableMarks }, marks: Record<string, MarkId[]>) => [Object.entries(marks).flatMap(([name, ids]) => {
    const [group, account = ACCOUNT] = name.split(' ') as [AlbumGroup, string?];
    const owner = { account, account_certain: true, started_at: new Date().toISOString() };
    return [...askableMarks(owner, group, { marked: new Set(ids), begun: true, since: () => LONG_AGO })];
  }), []],
  'obsyc-cuisine-owned-v1': ({ knownIds, recipeHandbook }, dishes: string[]) => [knownIds(recipeHandbook, dishes), new Set(dishes)],
  'obsyc-craft-presets-v1': ({ craftPresets }, saved) => [craftPresets.read(), saved],
  'obsyc-craft-queue-v1': ({ useCraftQueueStore }, saved: { entries: unknown[]; made: object; unsettled: object; settled: object }) => {
    const { entries, made, unsettled, settled } = useCraftQueueStore.getState();
    return [{ entries, made, unsettled, settled }, saved];
  },
  // It is asked for when the queue does not say anything of this run
  'obsyc-craft-run-v1': async ({ useCraftQueueStore }, saved: { session: string; run: string; made: object }) => {
    localStorage.removeItem('obsyc-craft-queue-v1');
    await useCraftQueueStore.getState().finish('');
    const { made, unsettled } = useCraftQueueStore.getState();
    return [{ session: unsettled?.session, run: unsettled?.run, made }, saved];
  },
  'obsyc-gift-plan-v1': ({ giftPlanOptions }, options: { goal: string; giveLast: boolean }) => [giftPlanOptions.read(), options],
  'obsyc.aggregator.favorites': ({ readShoppingItem }, items: unknown[]) => [items.map(readShoppingItem), items],
  'obsyc.aggregator.itemSubscriptions': ({ readShoppingReminders }, reminders: unknown[]) => [readShoppingReminders(), reminders],
  'obsyc.aggregator.vegetablePriceSubscriptions': ({ readPriceAlerts }, alerts: unknown[]) => [readPriceAlerts(), alerts],
  'obsyc.aggregator.identities': ({ savedIdentities }, identities: object) => [savedIdentities(), identities],
  // The default one, for an earlier version to read
  'obsyc.aggregator.identity': ({ savedIdentity }, identity: object) => [savedIdentity(), identity],
  'obsyc.aggregator.publishDrafts.v1': ({ savedPublishDraft }, drafts: Record<string, unknown>) => [Object.keys(drafts).map((channel) => savedPublishDraft(channel as 'shop')), Object.values(drafts)],
  [`obsyc.aggregator.liked-items.${CLIENT}`]: ({ savedLikes }, likes: string[]) => [[...savedLikes(CLIENT)], likes],
  'obsyc.aggregator.myWantedOffers': ({ savedOffers }, offers: string[]) => [savedOffers(), offers],
  'obsyc.aggregator.viewMode': ({ savedViewMode }, mode: string) => [savedViewMode(), mode],
  'obsyc.aggregator.shopOcrHotkey': ({ savedShopHotkey }, hotkey: string) => [savedShopHotkey(), hotkey],
  'obsyc-flower-inventory-v1': ({ useFlowerInventory }, counts: object) => [useFlowerInventory.getState().inventory, counts],
  'obsyc-flower-ledger-v1': ({ useFlowerInventory }, notes: object) => [useFlowerInventory.getState().ledger, notes],
  'obsyc-flower-plan-v1': ({ useFlowerPlanStore }, saved: { plan: object; showSimulator: boolean }) => {
    const { settings, showSimulator } = useFlowerPlanStore.getState();
    return [{ plan: settings, showSimulator }, saved];
  },
  'obsyc-flower-journal-v1': ({ useFlowerJournal }, rows: object[]) => [useFlowerJournal.getState().rows, rows],
  'obsyc-crop-meta-v1': ({ useCropNotes }, saved: object) => {
    const { plantingLevel, pityCount } = useCropNotes.getState();
    return [{ plantingLevel, pityCount }, saved];
  },
  'obsyc-daily-checklist-v1': ({ useDailyChecklistStore }, saved: object) => {
    const { progressByBucket, autoSyncedByBucket, hiddenIds, customItems, autoSyncTasks } = useDailyChecklistStore.getState();
    return [{ progressByBucket, autoSyncedByBucket, hiddenIds, customItems, autoSyncTasks }, saved];
  },
  'obsyc-flower-max-count-v1': ({ useFlowerPlanStore }, count: number) => [useFlowerPlanStore.getState().maxFlowerCount, count],
  'obsyc-flower-solver-seconds-v1': ({ useFlowerPlanStore }, seconds: number) => [useFlowerPlanStore.getState().seconds, seconds],
};
/** The marks of a handbook are given to the account when the pages look for them the first time */
const asMarked = (key: string): Read => async (pages, ids: MarkId[]) => {
  await pages.loadMarks();
  return known(pages, LISTS[key], marksHost.marked(LISTS[key]), ids);
};
/** What the pages make of these marks, and what they were meant to be, by the ids of today */
function known(pages: Pages, name: string, marks: string[], ids: readonly MarkId[]): [known: unknown, kept: unknown] {
  const handbook = pages.handbooks.find(({ id }) => id === name)!;
  const { marked } = pages.marksIn(handbook, Object.fromEntries(marks.map((id) => [id, LONG_AGO])));
  return [marked, new Set(ids.map((id) => handbook.renamed?.[id] ?? id))];
}

const read = (path: string) => JSON.parse(readFileSync(`${SAVED}/${path}`, 'utf8')) as Kept;
/** The dishes by their names of today: the game has renamed some since they were saved */
const byNamesOfToday = <T>(kept: T): T =>
  JSON.parse(Object.entries(renamedDishes).reduce((text, [old, today]) => text.replaceAll(`"${old}"`, `"${today}"`), JSON.stringify(kept)));
const having = (file: string) => readdirSync(SAVED).filter((release) => readdirSync(`${SAVED}/${release}`).includes(file));
const written = (kept: Kept) => `{\n${Object.entries(kept).map(([key, value]) => `  ${JSON.stringify(key)}: ${JSON.stringify(value)}`).join(',\n')}\n}\n`;

describe('what the pages keep now', () => {
  it('is in saved/today. After a change there: npx vitest run tests/savedFiles.test.ts -u', async () => {
    const pages = await open({});
    const cook = pages.useAutoCookPlanStore.getState();
    cook.editEntries(() => [
      { recipe: '时鱼汤', portions: 8, materials: [['41002', '41270'], ['41002', '41270']], followPrevious: [1], target: 'cook' },
      { recipe: '天然沙拉', portions: -1, materials: [], target: 'cook' },
      { recipe: '肉饼蒸蛋', portions: 0, materials: [], target: 'cook' },
      { recipe: '炒鲜蔬', portions: 5, materials: ['group:u-soup', null], target: 'cook' },
    ]);
    const reserve = { 30161: 6, 41002: { stars: [1, 2], keep: { 1: 4 } }, all_fish: { keep: { 1: 2, 2: -1 } } } as const;
    cook.change({ maxQuality: 'purple', maxStars: 2, stopWhenFull: true });
    cook.editReserve(() => structuredClone(reserve) as never);
    pages.useExplorePlanStore.getState().atLeast([{ recipe: '烤米布丁' }]);
    pages.rememberChoices({ fish: { count: 1, names: ['草鱼王'] } }, [{ tab: 'fish', raw: '草鱼王', index: 0, candidates: ['草鱼'] }], new Map([[0, '草鱼']]));
    // Ids that we gave ourselves may be given anew one day, so all of them. Those of the game stay.
    const ofTheGame = (id: MarkId) => /^\d+$/.test(String(id));
    const marks = pages.handbooks.map((handbook) => {
      const [ids, others] = [true, false].map((game) => [...handbook.ids].filter((id) => ofTheGame(id) === game));
      return [handbook.id, [...ids.slice(0, 3), ...others]] as const;
    });
    pages.keepMarks([{ group: 'creature', ids: ['41002'], names: [] }, { group: 'cuisine', ids: ['时鱼汤'], names: [] }], ACCOUNT);
    const queue = pages.useCraftQueueStore.getState();
    queue.atLeast([{ id: '1142', count: 2 }, { id: '1836', count: 3 }]);
    pages.editCraftPreset('客厅', null, pages.useCraftQueueStore.getState().entries);
    const [settled, session] = ['fedcba9876543210fedcba9876543210', '0123456789abcdef0123456789abcdef'];
    await queue.begin(settled, '1', pages.useCraftQueueStore.getState().entries);
    await queue.finish(settled, [{ id: '1836', made: 1 }]);
    await queue.begin(session, '2', pages.useCraftQueueStore.getState().entries);
    queue.take(session, [{ id: '1836', made: 1 }]);
    pages.giftPlanOptions.change(() => ({ goal: 'visits', giveLast: false }));
    pages.setShoppingQuantity({ itemName: '桌子', catalogCategory: '家具', catalogQuality: '蓝色' }, 3);
    pages.addShoppingReminder('桌子', 1_798_430_400_000);
    pages.markRemindersSent(pages.readShoppingReminders(), 'request', 1_798_430_400_001);
    pages.addPriceAlert('番茄', 40);
    pages.markAlertsSent([{ alert: pages.readPriceAlerts()[0], windowKey: '2026-12-28#12', price: 47, starCodes: [] }], 'request');
    pages.saveIdentities({ profiles: [{ id: 'id-1', label: '大号', starCode: 'AB12CD34', authorName: '小布', authorUid: '500000001' }], defaultId: 'id-1' }, pages.savedIdentities());
    pages.keepPublishDraft('wanted', { channel: 'wanted', itemName: '热木', itemCount: '2', post: '' });
    pages.keepLike(CLIENT, 'shop:post-1', true);
    pages.keepOffer('post-2', true);
    pages.keepViewMode('list');
    pages.keepShopHotkey('Ctrl+F9');
    const flowers = pages.useFlowerInventory.getState();
    flowers.setCount('moon_rose', 'mauve', 7);
    flowers.setNote('winter_adonis', 'cream', 'reserve', 2);
    flowers.setNote('winter_adonis', 'cream', 'stock', 0);
    const flowerPlan = pages.useFlowerPlanStore.getState();
    flowerPlan.change({
      simFamily: 'winter_adonis', activeTargets: ['cream', 'sky_blue'], priorityMode: 'custom', customOrder: ['sky_blue', 'cream'],
      otherFamilies: { bellflower: { activeTargets: ['starlace'], trialRoute: 'bellflower:rose_pink+rose_pink->starlace', priorityMode: 'balanced', customOrder: [] } },
      breedingModel: 'm1', objective: 'max_judgments', spaceMode: 'custom', customRows: 3, customCols: 4, customObstacles: Array.from({ length: 12 }, (_, index) => index === 5), boundaryMode: 'walled',
    });
    flowerPlan.setShowSimulator(true);
    flowerPlan.setMaxFlowerCount(120);
    flowerPlan.setSeconds(9);
    pages.useCropNotes.getState().setLevel(9);
    pages.useCropNotes.getState().setPity(3);
    const checklist = pages.useDailyChecklistStore.getState();
    const checklistDay = Date.UTC(2026, 11, 28, 8, 0, 0);
    checklist.toggleItem('buy_star_anchors', 1, 'server_daily', 'cn', checklistDay);
    checklist.clickStep('star_orders', 2, 3, 'server_daily', 'cn', checklistDay);
    checklist.toggleItem('hoyolab_checkin', 1, 'hoyolab_daily', 'asia', checklistDay);
    checklist.syncTaskCompletion('Obsyc_ClaimMail', 'cn', checklistDay);
    checklist.toggleHidden('monthly_card');
    checklist.addCustomItem({ title: '检查花园', desc: '补浇水', category: 'planet', maxSteps: 2 });
    pages.useFlowerJournal.getState().add({
      day: '2026-12-27', version: '1.2', weather: '雪', stage: '盛开', watered: true, guest: 2, npc: 1, rate: 0.417, model: 'm1', predicted: 1.5, actual: [0, 2, 1, 0], byproducts: 0, interference: false,
      garden: { family: 'daisy', rows: 3, cols: 3, cells: [null, 'white', null, 'yellow', null, null, null, null, null], obstacles: Array.from({ length: 9 }, () => false), boundaryMode: 'open_grass', targets: ['pastel_pink'] },
    });

    const { entries, reserve: kept } = pages.useAutoCookPlanStore.getState().plan;
    const options = { AutoCook_Plan: JSON.parse(pages.planOptionValue(entries)), AutoCook_Reserve: JSON.parse(pages.reserveOptionValue(kept)) };
    await expect(written(pages.kept())).toMatchFileSnapshot('../../tests/fixtures/saved/today/browser.json');
    await expect(written(options)).toMatchFileSnapshot('../../tests/fixtures/saved/today/task_options.json');
    await expect(written(Object.fromEntries(marks))).toMatchFileSnapshot('../../tests/fixtures/saved/today/marks.json');
  });

  it('has every key that these pages keep something under', () => {
    const sources = LAYERS.flatMap((folder) =>
      readdirSync(`src/${folder}`, { recursive: true, encoding: 'utf8' }).filter((file) => /\.tsx?$/.test(file)).map((file) => readFileSync(`src/${folder}/${file}`, 'utf8')));
    // The one of the likes ends with the name of the client. What Python starts is called like that, too: `obsyc.agent.…`, `obsyc.mcp`, `obsyc.music_play`
    const keys = new Set(sources.flatMap((source) => [...source.matchAll(/['"`](obsyc-[a-z-]+-v\d+|obsyc\.(?!(?:agent|mcp|music_play)\b)[\w.-]+)(['"`]|\$\{)/g)].map(([, key, end]) => (end === '${' ? key + CLIENT : key))));
    const today = Object.keys(read('today/browser.json'));
    expect(today).toEqual(expect.arrayContaining(['obsyc-craft-queue-v1', 'obsyc.aggregator.favorites']));
    // Not only what the records keep: which scan of the album was the last is noted by a flow
    expect([...keys]).toContain('obsyc-album-session-v1');
    expect(RETIRED.filter((key) => !keys.has(key)), 'players still have it, and nobody reads it').toEqual([]);
    expect([...keys].filter((key) => !today.includes(key) && !(key in NOTES) && !(key in BY_THE_PAGE) && !RETIRED.includes(key)), 'put it into the test before this one').toEqual([]);
  });
});

describe.each(having('browser.json'))('what %s kept in the browser', async (release) => {
  const kept = read(`${release}/browser.json`);
  it.each(Object.keys(kept))('%s is all known', async (key) => {
    const pages = await open(kept);
    const reading = READ[key] ?? (LISTS[key] && asMarked(key));
    expect(reading, 'say in READ how the pages read it').toBeDefined();
    const [known, said] = await reading!(pages, byNamesOfToday(kept[key]) as never);
    expect(known).toEqual(said);
  });
});

/** They are in the record of the account (`config/marks`), by these ids */
describe.each(having('marks.json'))('what %s marked in the handbooks', (release) => {
  const marks = read(`${release}/marks.json`) as Record<string, MarkId[]>;
  it.each(Object.keys(marks))('%s is all known', async (handbook) => {
    const [marked, meant] = known(await open({}), handbook, marks[handbook].map(String), marks[handbook]);
    expect(marked).toEqual(meant);
  });
});

describe.each(having('task_options.json'))('what 自动做菜 was set to in %s', (release) => {
  it('is all known where it is edited', async () => {
    const { AutoCook_Plan: entries, AutoCook_Reserve: reserve } = read(`${release}/task_options.json`) as { AutoCook_Plan: SavedPlan['entries']; AutoCook_Reserve: object };
    const { planFromOption, reserveFromOption } = await open({});
    expect(planFromOption(JSON.stringify(entries))).toEqual(byNamesOfToday(meant({ entries }).entries));
    expect(reserveFromOption(JSON.stringify(reserve))).toEqual(reserve);
  });
});
