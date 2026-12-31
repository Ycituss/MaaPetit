/**
 * To whom 「同步万象收藏」 adds, and what it may ask to unmark, from the report of a scan to what is stored: the real flow and rules, with
 * the records of the host and the scan itself played by the test.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CookingChanges, CookingRecord } from '@/records/cooking/cookingRecord';
import { accountsOf, forget, toldRecord } from './stubs/accountRecord';

const host = vi.hoisted(() => ({
  records: new Map<string, CookingRecord>(),
  /** The game account the host treats as current: it learns of a change late. */
  active: 'CN:500000001',
  offline: false,
  writes: [] as (string | null)[],
}));
const mocks = vi.hoisted(() => ({
  apiGet: vi.fn(),
  runWorkbenchTask: vi.fn(),
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));
vi.mock('sonner', () => ({ toast: mocks.toast }));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('@/runs/workbenchTask', () => ({ runWorkbenchTask: mocks.runWorkbenchTask }));
vi.mock('@/utils/hostClient', async () => {
  const { withChanges } = await import('@/records/cooking/cookingRecordStore');
  const { withRecords } = await import('./stubs/accountRecord');
  const recordOf = (key: string): CookingRecord => host.records.get(key) ?? { cooking_level: null, recipes: {} };
  const read = (key: string) => {
    if (host.offline) throw new Error('offline');
    return toldRecord(key, recordOf(key), { accounts: accountsOf([...new Set([host.active, ...[...host.records.keys()].sort(), key])], host.active) });
  };
  return (await import('./stubs/marksHost')).withMarks(withRecords({
    read: (_record, key) => read(key ?? host.active),
    change: (_record, key, changes: CookingChanges) => {
      if (host.offline) throw new Error('offline');
      host.writes.push(key);
      const before = recordOf(key).collected_recipes;
      const record = withChanges(recordOf(key), changes);
      // The host notes since when a dish is marked
      const items = record.collected_recipes?.items ?? [];
      const since = Object.fromEntries(items.map((id) => [id, before?.items.includes(id) ? before.since?.[id] ?? before.updated_at : new Date().toISOString()]));
      host.records.set(key, {
        ...record, ...(record.collected_recipes && { collected_recipes: { items, since, updated_at: null } }),
      });
      return read(key);
    },
  }));
});

import i18n, { setLanguage } from '@/i18n';
import { useCookingRecordStore } from '@/records/cooking/cookingRecordStore';
import { applyAlbumChoices, confirmAccount, confirmStale, declineAccount, keepStale, retryAlbum, startAlbum, useAlbum, type AlbumSyncReport } from '@/flows/album';
import { accountName } from '@/records/account';
import { CLOTHING_TABS, FURNITURE_TABS, resolveAlbumItemId, type AlbumResults } from '@/records/album/albumSync';
import { clothingCatalog } from '@/catalog/clothingCatalog';
import { RECIPES } from '@/catalog/recipes';
import { getAllBaseFlowerKeys } from '@/catalog/flowerHybrid';
import { furnitureCatalog } from '@/catalog/furnitureCatalog';
import type { LivingCatalog } from '@/catalog/livingCatalog';
import { creatureHandbook, creatures } from '@/catalog/handbookCreatures';
import { showAccount, useAccounts } from '@/records/account/shownAccount';
import { loadMarks, readMarks, useMarksStore } from '@/records/marks/handbookMarksStore';
import { freshMarks } from './stubs/marks';
import { LONG_AGO, marksHost } from './stubs/marksHost';

const ME = 'CN:500000001';
const OTHER = 'CN:500000002';
/** When the scan began, and a time while it runs */
const [BEGAN, SINCE] = ['2026-12-01T00:00:00Z', '2026-12-01T00:05:00Z'];
const [soup, stew, cake, salad] = RECIPES;
const [carp, eel, trout, goby] = creatures.filter(({ kind }) => kind === 'fish');
const fishName = (fish: typeof carp) => fish.names['zh-CN'];
/** A page read to its end. The total is as large as any list of the handbook. */
const page = (...names: string[]) => ({ count: names.length, total: 2000, names, whole: true });

const local = new Map<string, string>();
/** The ids of these creatures, in the order in which `marked` has them */
const idsOf = (...things: { id: string }[]) => things.map(({ id }) => id).sort();
/** What is marked among the creatures, or in another handbook */
const marked = (account = ME, handbook = 'creature') => marksHost.marked(handbook, account).sort();
/** These creatures are marked, and no others */
const caught = (...things: { id: string }[]) => marksHost.mark('creature', idsOf(...things), { account: ME });
const dishesOf = (account: string) => host.records.get(account)?.collected_recipes?.items;
const cook = (account: string, ...dishes: { id: string }[]) => host.records.set(account, {
  cooking_level: null, recipes: {},
  collected_recipes: { items: dishes.map(({ id }) => id), updated_at: LONG_AGO },
});
const idOf = (catalog: LivingCatalog, name: string) => String(catalog.items.find((item) => item.name === name)!.id);
const asked = () => useAlbum.getState().pendingStale?.stale.flatMap(({ names }) => names) ?? null;
/** The account the player is asked to save it to */
const whose = () => useAlbum.getState().pendingAccount?.account ?? null;
/** The player logs in with this account, and the host has learnt of it */
const signIn = (account: string) => { host.active = marksHost.active = account; };
/** Whose records were changed, one after the other */
const written = () => [...host.writes, ...marksHost.asked.map(({ account }) => account)];
const lines = () => useAlbum.getState().lines;

function report(results: AlbumResults, extra: object = {}): AlbumSyncReport {
  return { status: 'succeeded', lines: ['扫描完成'], account: ME, account_certain: true, started_at: BEGAN, results, ...extra } as AlbumSyncReport;
}

/** Start a sync whose scan reports ``result``; ``during`` happens while it runs. */
async function sync(result: AlbumSyncReport, during?: () => void): Promise<void> {
  mocks.apiGet.mockResolvedValue(result);
  mocks.runWorkbenchTask.mockImplementationOnce(async (task: {
    onStarted: () => void; onSuccess: () => Promise<void>; failureDetail: () => Promise<string>; onError: (message: string, aborted: boolean) => void;
  }) => {
    task.onStarted();
    during?.();
    if (result.status === 'succeeded') await task.onSuccess();
    else task.onError(await task.failureDetail(), false);
  });
  await startAlbum();
}

beforeEach(() => {
  setLanguage('zh-CN');
  vi.clearAllMocks();
  local.clear();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => local.get(key) ?? null,
    setItem: (key: string, value: string) => void local.set(key, value),
    removeItem: (key: string) => void local.delete(key),
  });
  vi.stubGlobal('window', { dispatchEvent: vi.fn() });
  host.records.clear();
  host.writes.length = 0;
  Object.assign(host, { active: ME, offline: false });
  freshMarks();
  Object.assign(marksHost, { active: ME, accounts: [ME, OTHER] });
  forget(useCookingRecordStore);
  useAlbum.setState({ busy: false, saving: false, sections: ['creature', 'plant', 'dishes'], lines: [], lastPlan: null, pendingAccount: null, pendingStale: null, review: null });
});

afterEach(() => {
  setLanguage('en-US');
  vi.unstubAllGlobals();
});

describe('whose album was scanned', () => {
  it('compares with, adds to and unmarks in the record of that account only', async () => {
    cook(ME, soup, stew);
    cook(OTHER, stew, cake);
    await sync(report({ dishes: page(stew.name, salad.name) }, { account: OTHER }));
    expect(dishesOf(OTHER)).toEqual([stew.id, cake.id, salad.id]);
    expect(asked()).toEqual([cake.name]);
    await confirmStale();
    expect(dishesOf(OTHER)).toEqual([stew.id, salad.id]);
    expect(dishesOf(ME)).toEqual([soup.id, stew.id]);
    expect(new Set(host.writes)).toEqual(new Set([OTHER]));
  });

  it('starts a record for an account that is new here with what was read, asks nothing, and shows it on the pages', async () => {
    marksHost.accounts = [ME];
    cook(ME, soup, stew);
    caught(carp, eel);
    await loadMarks();
    await sync(report({ fish: page(fishName(carp)), dishes: page(cake.name) }, { account: OTHER }));
    expect([dishesOf(OTHER), dishesOf(ME)]).toEqual([[cake.id], [soup.id, stew.id]]);
    expect([marked(OTHER), marked(ME)]).toEqual([idsOf(carp), idsOf(carp, eel)]);
    expect(asked()).toBeNull();
    expect(lines().some((line) => line.includes('已存到扫描时的账号'))).toBe(true);
    await vi.waitFor(() => expect(useMarksStore.getState().record?.accountKey).toBe(OTHER));
  });

  it('answers for that account when another one is current by then', async () => {
    cook(ME, soup);
    cook(OTHER, cake);
    await sync(report({ dishes: page(soup.name, '神秘的某') })); // 神秘的菜 or 神秘的茶
    signIn(OTHER);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的茶']]));
    expect(dishesOf(ME)).toEqual([soup.id, '神秘的茶']);
    expect(dishesOf(OTHER)).toEqual([cake.id]);
    expect(asked()).toBeNull();
  });
});

/** No UID was read: the account is the one the client had when the scan started */
const ASSUMED = { account_certain: false };

describe('an album that may be another account\'s', () => {
  it.each([
    ['an old report does not say whose it is', { account: undefined, account_certain: undefined, started_at: undefined }],
    ['the account was only assumed', ASSUMED],
    ['it looked like another account and was not read again', { ...ASSUMED, account: null }],
  ])('waits for the player when %s, and then is only added: what was not read may be collected', async (_why, extra) => {
    cook(ME, soup, stew);
    marksHost.mark('creature', idsOf(carp, eel), { account: ME, whole: false });
    await sync(report({ fish: page(fishName(carp), fishName(trout)), dishes: page(soup.name, cake.name) }, extra));
    expect([marked(), dishesOf(ME), written()]).toEqual([idsOf(carp, eel), [soup.id, stew.id], []]);
    expect([whose(), asked()]).toEqual([ME, null]);
    // Nothing is said to be saved, and with the panel closed a toast says that it waits
    expect(lines()).toEqual(['扫描完成', i18n.t('album.accountToast')]);
    await vi.waitFor(() => expect(mocks.toast.warning).toHaveBeenCalledWith(i18n.t('album.accountToast')));

    await confirmAccount();
    expect([marked(), dishesOf(ME)]).toEqual([idsOf(carp, eel, trout), [soup.id, stew.id, cake.id]]);
    expect([whose(), asked()]).toEqual([null, null]);
    expect((await readMarks(ME)).whole(creatureHandbook, ['fish'])).toBeNull();
    expect(lines().slice(2)).toEqual([i18n.t('album.partialSaved', { size: 2, matched: 4, added: 2 }), '已存到 UID 500***001']);
    await vi.waitFor(() => expect(mocks.toast.success).toHaveBeenCalledWith('已存到 UID 500***001'));
  });

  it('goes nowhere when the player says no, and is asked about again by a replay', async () => {
    cook(ME, soup);
    caught(carp);
    await sync(report({ fish: page(fishName(carp), fishName(trout)), star: page('n海胆'), dishes: page(soup.name, cake.name) }, ASSUMED));
    expect(useAlbum.getState().review?.rows).toHaveLength(1);
    declineAccount();
    expect([whose(), useAlbum.getState().review, written(), lines()[lines().length - 1]]).toEqual([null, null, [], '读到的没有存']);
    await retryAlbum();
    expect([whose(), written()]).toEqual([ME, []]);
    await confirmAccount();
    expect([marked(), dishesOf(ME)]).toEqual([idsOf(carp, trout), [soup.id, cake.id]]);
    await retryAlbum(); // there is nothing left to save
    expect(whose()).toBeNull();
  });

  it.each([['assumed', ASSUMED], ['not known at all', { ...ASSUMED, account: null }]])(
    'goes to the account the player was asked about, though the client is on another one by then: %s', async (_whose, extra) => {
      cook(ME, soup);
      cook(OTHER, salad);
      await sync(report({ fish: page(fishName(carp)), dishes: page(cake.name) }, extra));
      signIn(OTHER);
      showAccount(OTHER);
      expect(whose()).toBe(ME);
      await confirmAccount();
      expect([dishesOf(ME), dishesOf(OTHER)]).toEqual([[soup.id, cake.id], [salad.id]]);
      expect([marked(ME), marked(OTHER), new Set(written())]).toEqual([idsOf(carp), [], new Set([ME])]);
    });

  it('is offered to the account that was current when the scan started, not to the one that is by now', async () => {
    cook(ME, soup);
    cook(OTHER, salad);
    await sync(report({ dishes: page(cake.name) }, ASSUMED), () => signIn(OTHER));
    expect(whose()).toBe(ME);
  });

  it('is offered to an account that was read without being certain only when the client knows it', async () => {
    cook(ME, soup);
    const misread = 'CN:500700001';
    expect(accountName(misread)).toBe(accountName(ME)); // the player could not tell
    const results = { fish: page(fishName(carp)), dishes: page(cake.name) };
    await sync(report(results, { ...ASSUMED, account: misread }));
    expect(whose()).toBe(ME);
    declineAccount();
    cook(OTHER, salad);
    await sync(report(results, { ...ASSUMED, account: OTHER }));
    expect(whose()).toBe(OTHER);
    await confirmAccount();
    expect([dishesOf(ME), dishesOf(OTHER), marked(ME), marked(OTHER)]).toEqual([[soup.id], [salad.id, cake.id], [], idsOf(carp)]);
    expect(new Set(written())).toEqual(new Set([OTHER]));
  });

  it.each(['succeeded', 'failed'] as const)('is asked about once a scan: names picked later follow the answer (it %s)', async (status) => {
    cook(ME, soup);
    const unclear = '神秘的某'; // 神秘的菜 or 神秘的茶
    await sync(report({ dishes: page(unclear, unclear) }, { ...ASSUMED, status }));
    expect([dishesOf(ME), whose()]).toEqual([[soup.id], null]);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的茶']]));
    expect([dishesOf(ME), whose()]).toEqual([[soup.id], ME]);
    // As long as he has not answered no more names are taken: those picked first would be lost
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的菜']]));
    await confirmAccount();
    expect([dishesOf(ME), whose()]).toEqual([[soup.id, '神秘的茶'], null]);
    signIn(OTHER);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的菜']]));
    expect([dishesOf(ME), dishesOf(OTHER), whose()]).toEqual([[soup.id, '神秘的茶', '神秘的菜'], undefined, null]);
  });

  it('is what the question is for: without anything new nothing is asked, and nothing is written to an account', async () => {
    cook(ME, soup);
    caught(carp);
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }, ASSUMED));
    expect([whose(), written()]).toEqual([null, []]);
  });

  it('is shown for nobody before the player has said whose it is', async () => {
    await loadMarks();
    showAccount(OTHER);
    await sync(report({ fish: page(fishName(carp)) }, ASSUMED));
    expect(useAccounts.getState().picked).toBe(OTHER);
    await confirmAccount();
    expect(useAccounts.getState().picked).toBeNull(); // he is the one in use, and the pages go along with the game again
  });
});

describe('a scan that ended without its page', () => {
  it('is only added to the marks, and only asked about, when the player has it replayed', async () => {
    cook(ME, soup, stew);
    caught(carp, eel);
    // The page that started it is gone before the scan ends; what was read is kept by the host
    mocks.apiGet.mockResolvedValue(report({ fish: page(fishName(carp), fishName(trout)), dishes: page(soup.name) }));
    local.set('obsyc-album-session-v1', 'a'.repeat(32));
    marksHost.also('creature', [goby.id], { since: SINCE }); // the player, since then
    expect([asked(), marked()]).toEqual([null, idsOf(carp, eel, goby)]);
    await retryAlbum();
    expect(marked()).toEqual(idsOf(carp, eel, goby, trout));
    expect(asked()).toEqual([fishName(eel), stew.name]);
    await confirmStale();
    expect([marked(), dishesOf(ME)]).toEqual([idsOf(carp, goby, trout), [soup.id]]);
    await retryAlbum(); // again: there is nothing left to do
    expect([asked(), marked()]).toEqual([null, idsOf(carp, goby, trout)]);
  });

  it('is shown for the account whose album it was, scanned just now or replayed, and the pages go along with the game again when that is the one in use', async () => {
    const shown = () => useAccounts.getState().picked;
    await loadMarks();
    for (const [account, picked] of [[OTHER, OTHER], [ME, null]] as const) {
      showAccount('CN:9');
      await sync(report({ fish: page(fishName(carp)) }, { account }));
      expect(shown()).toBe(picked);
      showAccount('CN:9');
      await retryAlbum();
      expect(shown()).toBe(picked);
    }
  });
});

describe('a record that cannot be reached', () => {
  it('when the scan ends takes nothing in and says why; a replay does all of it, and asks', async () => {
    cook(ME, soup, stew);
    caught(carp, eel);
    host.offline = true;
    await sync(report({ fish: page(fishName(carp), fishName(trout)), dishes: page(soup.name) }));
    expect([marked(), asked(), lines()[lines().length - 1]]).toEqual([idsOf(carp, eel), null, 'offline']);
    host.offline = false;
    await retryAlbum();
    expect([marked(), asked()]).toEqual([idsOf(carp, eel, trout), [fishName(eel), stew.name]]);
  });

  it('when nobody can say which account to ask about saves nothing, and says why; a replay does all of it', async () => {
    cook(ME, soup);
    marksHost.unreadable = 'offline';
    await sync(report({ fish: page(fishName(carp)), dishes: page(cake.name) }, ASSUMED));
    expect([whose(), written(), lines()[lines().length - 1]]).toEqual([null, [], 'offline']);
    marksHost.unreadable = null;
    await retryAlbum();
    expect(whose()).toBe(ME);
    await confirmAccount();
    expect([marked(), dishesOf(ME)]).toEqual([idsOf(carp), [soup.id, cake.id]]);
  });

  it('when the player has said whose it is leaves the question open, and says why; asked again it does the rest', async () => {
    cook(ME, soup);
    await sync(report({ fish: page(fishName(carp)), dishes: page(cake.name) }, ASSUMED));
    host.offline = true;
    await confirmAccount();
    expect([whose(), written(), lines()[lines().length - 1]]).toEqual([ME, [], 'offline']);
    host.offline = false;
    marksHost.unwritable = 'disk full';
    await confirmAccount();
    expect([whose(), marked(), dishesOf(ME)]).toEqual([ME, [], [soup.id, cake.id]]);
    expect(lines()[lines().length - 1]).toMatch(/菜品收集已经存好.*disk full/);
    marksHost.unwritable = null;
    await confirmAccount();
    expect([whose(), marked(), written()]).toEqual([null, idsOf(carp), [ME, ME]]);
  });

  it('when the marks are to go leaves every one of them, and says why', async () => {
    cook(ME, soup, stew);
    caught(carp, eel);
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }));
    host.offline = true;
    await confirmStale();
    expect(marked()).toEqual(idsOf(carp, eel));
    expect(dishesOf(ME)).toEqual([soup.id, stew.id]);
    expect(lines()[lines().length - 1]).toBe('offline');
  });
});

describe('marks from before each account had its own', () => {
  it('were given to all of them, and the album of each says which are not its own', async () => {
    for (const account of [ME, OTHER]) marksHost.mark('creature', idsOf(carp, eel, trout), { account, whole: false });
    await sync(report({ fish: page(fishName(carp)) }));
    expect(asked()).toEqual([fishName(eel), fishName(trout)]);
    await confirmStale();
    expect([marked(ME), marked(OTHER)]).toEqual([idsOf(carp), idsOf(carp, eel, trout)]);
    await sync(report({ fish: page(fishName(eel), fishName(trout)) }, { account: OTHER }));
    expect(asked()).toEqual([fishName(carp)]);
  });
});

describe('what was marked when the scan started', () => {
  it('is all that can be asked about, however long an answer takes', async () => {
    cook(ME, soup, stew);
    caught(carp, eel);
    const misread = 'n海胆'; // 海胆 or 绿海胆
    await sync(report({ fish: page(fishName(carp)), star: page(misread), dishes: page(soup.name) }), () => {
      marksHost.also('creature', [trout.id], { since: SINCE });
      cook(ME, soup, stew, cake);
      host.records.get(ME)!.collected_recipes!.since = { [cake.id]: SINCE };
    });
    expect(asked()).toEqual([fishName(eel), stew.name]);
    await confirmStale();
    const shore = creatures.filter(({ kind }) => kind === 'shore');
    marksHost.also('creature', [shore.find((item) => !fishName(item).includes('海胆'))!.id], { since: SINCE });
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '海胆']]));
    expect(marked()).toHaveLength(4);
    expect(dishesOf(ME)).toEqual([soup.id, cake.id]);
    expect(asked()).toBeNull();
  });
});

describe('what the album cannot settle', () => {
  it('does not take the skin tones, which have no page, for not collected', async () => {
    const skins = clothingCatalog.items.filter(({ kind }) => kind === 'skin-tone').map(({ id }) => String(id));
    expect(skins).toHaveLength(7);
    const [shovel, rod] = ['缀绿铲子', '缀绿钓竿'].map((name) => idOf(clothingCatalog, name));
    marksHost.mark('clothing', [...skins, shovel, rod]);
    await sync(report({ ...Object.fromEntries(CLOTHING_TABS.map((tab) => [tab, page()])), 'clothing-tools': page('缀绿铲子') }));
    expect(asked()).toEqual(['缀绿钓竿']);
    await confirmStale();
    expect(marked(ME, 'clothing')).toEqual([...skins, shovel].sort());
  });

  it('asks nothing about a page with fewer things than the handbook lists for it', async () => {
    caught(carp, eel);
    const all = creatures.filter(({ kind }) => kind === 'fish').length;
    await sync(report({ fish: { ...page(fishName(carp)), total: all - 1 } }));
    expect(asked()).toBeNull();
    expect(lines().some((line) => line.includes(String(all)) && line.includes(String(all - 1)))).toBe(true);
    await sync(report({ fish: { ...page(fishName(carp)), total: all } }));
    expect(asked()).toEqual([fishName(eel)]);
  });

  it('does not ask again about what the player kept', async () => {
    cook(ME, soup, stew);
    cook(OTHER, stew);
    caught(carp, eel);
    marksHost.mark('creature', [eel.id], { account: OTHER });
    const results = { fish: page(fishName(carp)), dishes: page(soup.name) };
    await sync(report(results));
    expect(asked()).toEqual([fishName(eel), stew.name]);
    keepStale();
    caught(carp, eel, trout);
    await sync(report(results));
    expect(asked()).toEqual([fishName(trout)]);
    // What was kept for one account says nothing about another.
    await sync(report(results, { account: OTHER }));
    expect(asked()).toEqual([fishName(eel), stew.name]);
  });

  it('nor about what he kept when all accounts shared the marks', async () => {
    local.set('obsyc-album-kept-v1', JSON.stringify({ creature: [eel.id] }));
    caught(carp, eel, trout);
    await sync(report({ fish: page(fishName(carp)) }));
    expect(asked()).toEqual([fishName(trout)]);
    keepStale();
    await sync(report({ fish: page(fishName(carp)) }));
    expect(asked()).toBeNull();
  });
});

describe('names picked after a scan broke off', () => {
  it('do not stand for a page that was read: the default flowers stay and nothing is asked', async () => {
    await sync(report({ flower: { count: 1, total: 2000, names: ['某粉风铃草'] } }, { status: 'failed' }));
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '浅粉风铃草']]));
    expect(marked(ME, 'flower')).toEqual([...getAllBaseFlowerKeys(), resolveAlbumItemId('flower', '浅粉风铃草')].sort());
    expect(asked()).toBeNull();
  });
});

describe('the names', () => {
  it('follow the language of the client, in the question and in the log of what was unmarked', async () => {
    setLanguage('en-US');
    cook(ME, soup, stew);
    caught(carp, eel);
    marksHost.mark('crop', [30215]);
    marksHost.mark('flower', ['daisy:white']);
    marksHost.mark('furniture', [idOf(furnitureCatalog, '灿烂月亮椅')]);
    await sync(report({
      fish: page(fishName(carp)), crop: page(), flower: page(), dishes: page(soup.name),
      ...Object.fromEntries(FURNITURE_TABS.map((tab) => [tab, page()])),
    }));
    const names = asked()!;
    expect(names).toHaveLength(5);
    expect(names).toContain(eel.names.en);
    expect(names.join()).not.toMatch(/\p{Script=Han}/u);
    await confirmStale();
    const last = lines()[lines().length - 1];
    for (const name of names) expect(last).toContain(name);
  });

  it('stay in the log when names are picked after that', async () => {
    cook(ME, soup, stew);
    caught(carp);
    await sync(report({ star: page('n海胆'), dishes: page(soup.name) }));
    await confirmStale();
    const unmarked = lines()[lines().length - 1];
    expect(unmarked).toContain(stew.name);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '海胆']]));
    expect(lines()).toContain(unmarked);
    expect(lines().filter((line) => line === '扫描完成')).toHaveLength(1);
  });
});
