/**
 * The marks of the handbooks: what a page shows for what the host keeps, what a task may do to them, that open pages follow, and
 * what becomes of the lists from before each account had its own. What 「同步万象收藏」 may ask to unmark is in albumRemoval.test.ts.
 */
import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useCropProgress } from '@/features/crops/useCropProgress';
import { useOldMarksNotice } from '@/components/items/oldMarksNotice';
import { useFlowerMarks } from '@/features/flowers/useFlowerMarks';
import { creatureHandbook, creatures } from '@/catalog/handbookCreatures';
import { cropHandbook } from '@/catalog/handbookCrops';
import { flowerHandbook, flowerTargets } from '@/catalog/handbookFlowers';
import { furnitureCatalog } from '@/catalog/furnitureCatalog';
import { commitAlbumSync, planAlbumSync } from '@/flows/albumMarks';
import type { AlbumResults } from '@/records/album/albumSync';
import type { Handbook, MarkId } from '@/records/marks/handbookMarks';
import { showAccount } from '@/records/account/shownAccount';
import { loadMarks, marked, markSeen, readMarks, saveMarks, useMarksStore } from '@/records/marks/handbookMarksStore';
import { useHandbookMarks, useMarks } from '@/records/marks/useHandbookMarks';
import { useOldMarks } from '@/records/marks/useOldMarks';
import { flowerKey, getAllBaseFlowerKeys, getFlowerIconName } from '@/catalog/flowerHybrid';
import { freshMarks } from './stubs/marks';
import { LONG_AGO, marksHost } from './stubs/marksHost';
import { makeWorkbenchDom } from './stubs/workbenchDom';

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { dismiss: vi.fn(), error: vi.fn() }) }));
vi.mock('@/utils/hostClient', async (original) => (await import('./stubs/marksHost')).withMarks(await original<object>()));

const [ANNA, BEN] = ['CN:500000001', 'CN:500000002'];
const [chair, stool, lamp] = furnitureCatalog.items.map(({ id }) => String(id));
const [carp, eel] = creatureHandbook.ids;
const local = new Map<string, string>();
const roots: Root[] = [];

beforeEach(() => {
  local.clear();
  const dom = makeWorkbenchDom();
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => local.get(key) ?? null, setItem: (key: string, text: string) => void local.set(key, text), removeItem: (key: string) => void local.delete(key),
  });
  freshMarks();
});
afterEach(async () => {
  await React.act(async () => roots.splice(0).forEach((root) => root.unmount()));
  vi.unstubAllGlobals();
});

/** A part of a page that is open, down to what its hook gives it */
async function open<T>(use: () => T): Promise<{ readonly now: T; act: (what: () => unknown) => Promise<void> }> {
  let now!: T;
  const Part = () => { now = use(); return null; };
  const { createRoot } = await import('react-dom/client');
  const root = createRoot(document.body.appendChild(document.createElement('div')));
  roots.push(root);
  await React.act(async () => root.render(React.createElement(Part)));
  return { get now() { return now; }, act: (what) => React.act(async () => void await what()) };
}
const furniturePage = () => open(() => useHandbookMarks(furnitureCatalog, true));
const seen = <Id extends MarkId>(handbook: Handbook<Id>, ...ids: Id[]) => ({ seen: [{ handbook, ids }] });
const furniture = (account?: string) => marksHost.marked('furniture', account);
const whole = async (...kinds: string[]) => (await readMarks(null)).whole(creatureHandbook, kinds);

describe('what a page shows as collected', () => {
  it('is known once the marks were read, and until then nobody may take it for nothing', async () => {
    marksHost.unreadable = 'offline';
    const page = await open(() => ({ looks: useMarks(furnitureCatalog), edits: useHandbookMarks(furnitureCatalog, true) }));
    expect([page.now.looks, page.now.edits.notice?.tone]).toEqual([null, 'error']);
    marksHost.unreadable = null;
    marksHost.mark('furniture', [chair]);
    await page.act(() => marksHost.elsewhere(() => {}));
    expect([[...page.now.looks!], page.now.edits.notice]).toEqual([[chair], null]);
  });

  it('are the base flowers as long as nobody marked one, and none after the last was unticked', async () => {
    const page = await open(() => useFlowerMarks(true));
    expect([...page.now.owned!]).toEqual(getAllBaseFlowerKeys());
    expect(marksHost.asked).toEqual([]);
    await page.act(() => page.now.markOwned(getAllBaseFlowerKeys(), false));
    expect([page.now.owned!.size, marksHost.marked('flower')]).toEqual([0, []]);
  });

  it('are the flowers that are marked, by the ids of today, and none but those the handbook has', async () => {
    marksHost.mark('flower', ['daisy:champagne', 'daisy:white', 'daisy:nope']);
    const page = await open(() => useFlowerMarks(true));
    expect([...page.now.owned!].sort()).toEqual(['daisy:pastel_pink', 'daisy:white']);
    // An old id is gone with the thing it stands for, or that would still be marked
    await page.act(() => page.now.toggleOwned('daisy', 'pastel_pink'));
    expect(marksHost.marked('flower')).toEqual(['daisy:white', 'daisy:nope']);
  });

  it('are the crops, by their numbers', async () => {
    marksHost.mark('crop', [30215, 1]);
    const page = await open(() => useCropProgress(true));
    expect([...page.now.ownedFruits!]).toEqual([30215]);
    await page.act(() => page.now.toggleOwnedFruit(30216));
    expect([[...page.now.ownedFruits!].sort(), marksHost.marked('crop')]).toEqual([[30215, 30216], ['1', '30215', '30216']]);
  });
});

describe('what a task saw in the game', () => {
  it('is added to the marks there are, and nothing it did not see is unmarked', async () => {
    marksHost.mark('furniture', [chair]);
    expect((await saveMarks(null, seen(furnitureCatalog, stool, chair, 'no such thing'))).added).toBe(1);
    expect(furniture().sort()).toEqual([chair, stool].sort());
    marksHost.asked = [];
    expect((await saveMarks(null, seen(furnitureCatalog, stool))).added).toBe(0);
    expect(marksHost.asked).toEqual([]);
  });

  it('is marked for whoever was playing, and the page of another account stays as it is', async () => {
    marksHost.accounts = [ANNA, BEN];
    const page = await furniturePage();
    await page.act(() => saveMarks(BEN, seen(furnitureCatalog, chair)));
    expect([furniture(ANNA), furniture(BEN), [...page.now.marked!]]).toEqual([[], [chair], []]);
  });

  it('is marked in a record of its own for an account that is new here, and nothing of the one in use is taken for theirs', async () => {
    marksHost.mark('furniture', [chair]);
    const { known, of } = await readMarks(BEN);
    expect([known, [...of(furnitureCatalog).marked]]).toEqual([false, []]);
    const { account, inUse, added } = await saveMarks(BEN, seen(furnitureCatalog, chair, stool));
    expect([account, inUse, added]).toEqual([BEN, false, 2]);
    expect([furniture(ANNA), furniture(BEN)]).toEqual([[chair], [chair, stool]]);
  });

  it('comes on top of what was marked before any account was known: the host gives that to the first there is', async () => {
    Object.assign(marksHost, { active: null, accounts: ['default'] });
    const [bred, other] = [...flowerHandbook.ids].filter((id) => !getAllBaseFlowerKeys().includes(id));
    marksHost.mark('flower', [other]); // and none of those that count from the start
    expect((await saveMarks(ANNA, seen(flowerHandbook, bred, other))).added).toBe(1);
    expect(marksHost.asked).toEqual([{ account: ANNA, changes: { seen: { flower: [bred] } } }]);
  });

  it('comes on top of the flowers that count from the start', async () => {
    const base = getAllBaseFlowerKeys();
    const bred = [...flowerHandbook.ids].find((id) => !base.includes(id))!;
    await markSeen(flowerHandbook, [bred, base[0]]);
    expect(marksHost.marked('flower').sort()).toEqual([...base, bred].sort());
  });

  it('leaves the time alone since when a thing is marked', async () => {
    marksHost.mark('furniture', [chair]);
    const { of } = await saveMarks(null, seen(furnitureCatalog, chair, stool));
    expect([of(furnitureCatalog).since(chair), of(furnitureCatalog).since(stool)! > LONG_AGO, of(furnitureCatalog).since(lamp)]).toEqual([LONG_AGO, true, null]);
  });

  it('is no mark when it could not be saved: the task hears of it, or the page that is open says so', async () => {
    marksHost.mark('furniture', [chair]);
    const page = await furniturePage();
    marksHost.unwritable = 'disk full';
    await expect(saveMarks(null, seen(furnitureCatalog, stool))).rejects.toThrow('disk full');
    await page.act(() => markSeen(furnitureCatalog, [stool]));
    expect([furniture(), [...page.now.marked!], page.now.notice?.tone]).toEqual([[chair], [chair], 'warning']);
    Object.assign(marksHost, { unwritable: null, unreadable: 'offline' });
    await page.act(() => marksHost.elsewhere(() => {}));
    await page.act(() => markSeen(furnitureCatalog, [stool]));
    expect([furniture(), [...page.now.marked!], page.now.notice?.tone]).toEqual([[chair], [chair], 'error']);
  });
});

describe('a thing without a mark', () => {
  it('is not collected when the player keeps the list, whatever a task adds to it', async () => {
    const page = await open(() => useHandbookMarks(creatureHandbook, true));
    await page.act(() => page.now.toggle(carp));
    expect(await whole()).toEqual(new Set([carp]));
    await markSeen(creatureHandbook, [eel]);
    expect(await whole()).toEqual(new Set([carp, eel]));
  });

  it('may be collected as long as there are no marks, or only of what was seen', async () => {
    expect(await whole()).toBeNull();
    await markSeen(creatureHandbook, [carp]);
    expect(await whole()).toBeNull();
    await saveMarks(null, { whole: { creature: true } });
    expect(await whole()).toEqual(new Set([carp]));
  });

  it('is not collected among those of which the game showed all, and nobody knows about the others', async () => {
    await saveMarks(null, { ...seen(creatureHandbook, carp), whole: { 'creature/fish': true } });
    expect([await whole(), await whole('fish'), await whole('fish', 'shore')]).toEqual([null, new Set([carp]), null]);
  });

  it('may be collected again once the game says that there is more than is marked, until it has shown all', async () => {
    const page = await open(() => useHandbookMarks(creatureHandbook, true));
    await page.act(() => page.now.toggle(carp));
    marksHost.asked = [];
    for (const all of [false, false, true]) {
      await saveMarks(null, { whole: { 'creature/fish': all } });
      const marks = all ? new Set([carp]) : null;
      expect([await whole(), await whole('fish'), await whole('fish', 'shore'), await whole('shore')]).toEqual([marks, marks, marks, new Set([carp])]);
    }
    expect(marksHost.asked.map(({ changes }) => changes)).toEqual([{ whole: { 'creature/fish': false } }, { whole: { 'creature/fish': true } }]);
    // It takes back what was said, and says nothing of a list that nobody has begun
    await saveMarks(null, { whole: { crop: false } });
    expect(marksHost.of().whole).toEqual({ creature: true, 'creature/fish': true });
  });

  /** Of which of these a thing without a mark is not collected. The scan at the stove rules out ingredients by the same marks (`cooking/collected.py`) */
  const told = async () => {
    const { whole: all } = await readMarks(null);
    const known = { water: all(creatureHandbook, ['fish', 'shore']), crop: all(cropHandbook), flower: all(flowerHandbook) };
    return Object.entries(known).flatMap(([name, marks]) => (marks ? [name] : []));
  };
  const page = (...names: string[]) => ({ count: names.length, total: 2000, names, whole: true });
  const nameOf = (kind: string) => creatures.find((item) => item.kind === kind)!.names['zh-CN'];
  const sync = async (results: AlbumResults) => {
    const { account, plan } = await planAlbumSync(results, { account: ANNA, account_certain: true, started_at: LONG_AGO });
    return commitAlbumSync(account, plan);
  };

  it.each([
    ['the insects were read', { land: page(nameOf('insect')) }],
    ['the fish were read, and nothing of the shore', { fish: page(nameOf('fish')) }],
    ['a name was picked after the scan broke off', { fish: { ...page(nameOf('fish')), picked: true as const } }],
  ])('may be collected when the first marks came from an album of which only %s', async (_what, results) => {
    await sync(results);
    expect(marksHost.marked('creature')).toHaveLength(1);
    expect(await told()).toEqual([]);
    await sync({ fish: page(nameOf('fish')), star: page() });
    expect(await told()).toEqual(['water']);
  });

  it('may be collected when one crop and one flower were picked after a broken scan, until their pages are read', async () => {
    const { family, color } = [...flowerTargets.values()].find((flower) => !getAllBaseFlowerKeys().includes(flowerKey(flower.family, flower.color)))!;
    const flower = getFlowerIconName(family, color);
    await sync({ crop: { ...page('番茄'), picked: true }, flower: { ...page(flower), picked: true } });
    expect([marksHost.marked('crop').length, marksHost.marked('flower').length, await told()]).toEqual([1, getAllBaseFlowerKeys().length + 1, []]);
    await sync({ crop: page('番茄') });
    expect(await told()).toEqual(['crop']);
    await sync({ flower: page(flower) });
    expect(await told()).toEqual(['crop', 'flower']);
  });

  it('may be collected when the first flowers came from a scan, not from the player', async () => {
    const [bred, other] = [...flowerHandbook.ids].filter((id) => !getAllBaseFlowerKeys().includes(id));
    const page = await open(() => useFlowerMarks(true));
    await page.act(() => markSeen(flowerHandbook, [bred]));
    await page.act(() => marksHost.elsewhere(() => {}));
    expect([page.now.owned!.has(bred), marksHost.marked('flower').length, await told()]).toEqual([true, getAllBaseFlowerKeys().length + 1, []]);
    await page.act(() => freshMarks());
    const again = await open(() => useFlowerMarks(true));
    await again.act(() => again.now.markOwned([other], true));
    await again.act(() => markSeen(flowerHandbook, [bred]));
    expect(await told()).toEqual(['flower']);
  });
});

describe('a mark that this version does not know', () => {
  it('stays: a later one has the thing, and will want it back', async () => {
    marksHost.mark('furniture', [chair, 'of a later version']);
    marksHost.mark('bird', ['heron']);
    const page = await furniturePage();
    expect([...page.now.marked!]).toEqual([chair]);
    await page.act(() => saveMarks(null, seen(furnitureCatalog, stool)));
    await page.act(() => page.now.toggle(lamp));
    await page.act(() => page.now.toggle(chair));
    expect([furniture().sort(), marksHost.marked('bird')]).toEqual([[stool, lamp, 'of a later version'].sort(), ['heron']]);
  });
});

describe('a page that is open', () => {
  it('shows what a task and another client marked, and changes nothing itself', async () => {
    const page = await furniturePage();
    const card = await open(() => useMarks(furnitureCatalog));
    await page.act(() => markSeen(furnitureCatalog, [chair]));
    expect([[...page.now.marked!], [...card.now!]]).toEqual([[chair], [chair]]);
    marksHost.asked = [];
    await page.act(() => marksHost.elsewhere(() => marksHost.mark('furniture', [stool])));
    expect([[...page.now.marked!], [...card.now!], marksHost.asked]).toEqual([[stool], [stool], []]);
  });

  it('keeps what the player ticks; what cannot be saved is not ticked, and the page says so', async () => {
    const page = await furniturePage();
    await page.act(() => page.now.toggle(chair));
    await page.act(() => page.now.mark([stool, lamp], true));
    await page.act(() => page.now.mark([chair, lamp], false));
    expect([furniture(), [...page.now.marked!], page.now.notice]).toEqual([[stool], [stool], null]);
    marksHost.unwritable = 'disk full';
    await page.act(() => page.now.toggle(chair));
    expect([furniture(), [...page.now.marked!], page.now.notice?.tone]).toEqual([[stool], [stool], 'warning']);
    marksHost.unwritable = null;
    await page.act(() => page.now.toggle(lamp));
    expect([furniture().sort(), page.now.notice]).toEqual([[stool, lamp].sort(), null]);
  });

  it('changes that thing alone, also when it has not heard yet of what another client ticked', async () => {
    marksHost.mark('furniture', [chair]);
    const page = await furniturePage();
    marksHost.mark('furniture', [chair, lamp]);
    await page.act(() => page.now.toggle(stool));
    expect([furniture().sort(), [...page.now.marked!].sort()]).toEqual([[chair, lamp, stool].sort(), [chair, lamp, stool].sort()]);
    await page.act(() => { page.now.toggle(chair); page.now.toggle(stool); page.now.toggle(stool); });
    expect(furniture().sort()).toEqual([lamp, stool].sort());
  });

  it('shows and changes the account the player picked, says whose they are, and else goes along with the game', async () => {
    Object.assign(marksHost, { active: ANNA, accounts: [ANNA, BEN] });
    marksHost.mark('furniture', [chair], { account: ANNA });
    marksHost.mark('furniture', [stool], { account: BEN });
    const page = await furniturePage();
    const shown = () => [[...page.now.marked!].sort(), page.now.otherAccount?.selected];
    expect(shown()).toEqual([[chair], undefined]);
    await page.act(() => showAccount(BEN)); // on whichever page
    expect(shown()).toEqual([[stool], BEN]);
    await page.act(() => page.now.toggle(lamp));
    expect([furniture(ANNA), furniture(BEN).sort()]).toEqual([[chair], [stool, lamp].sort()]);
    // After a task somebody else is in the game
    const signIn = (account: string) => page.act(() => marksHost.elsewhere(() => { marksHost.active = account; }, 'records-written'));
    await signIn('CN:500000003');
    expect(shown()).toEqual([[stool, lamp].sort(), BEN]);
    await page.act(() => showAccount(null));
    expect(shown()).toEqual([[], undefined]);
    await signIn(ANNA);
    expect(shown()).toEqual([[chair], undefined]);
  });
});

describe('what was marked before an account was known', () => {
  it('can be picked on the page when no account has taken it over: nobody else can say whose it is', async () => {
    Object.assign(marksHost, { active: ANNA, accounts: [ANNA, BEN, 'default'] });
    marksHost.mark('furniture', [chair], { account: 'default' });
    const page = await furniturePage();
    const shown = () => [[...page.now.marked!], page.now.otherAccount?.selected];
    expect(shown()).toEqual([[], ANNA]);
    await page.act(() => page.now.otherAccount!.onSelect('default'));
    expect(shown()).toEqual([[chair], 'default']);
  });
});

/** The client as it starts in a browser that an earlier version has used */
async function start() {
  vi.resetModules();
  return import('@/records/marks/handbookMarksStore');
}

describe('the lists from before each account had its own', () => {
  const OLD = {
    'obsyc-creature-owned-v1': [carp, eel], 'obsyc-crop-owned-v1': [30215], 'obsyc-furniture-owned-v1': [chair],
    'obsyc-neighbor-met-v1': ['manna'], 'obsyc-starsea-visited-v1': ['heartsea'], 'obsyc-starsea-chest-v1': ['glasswater'],
  };
  const keep = (lists: Record<string, unknown>) => { for (const [key, list] of Object.entries(lists)) local.set(key, JSON.stringify(list)); };
  const ids = (account: string) => Object.fromEntries(Object.entries(marksHost.of(account).marks).map(([handbook, marks]) => [handbook, Object.keys(marks)]));
  const EVERYTHING = {
    creature: [carp, eel], crop: ['30215'], furniture: [chair], neighbor: ['manna'], islet: ['heartsea'], chest: ['glasswater'],
  };

  it('go to the account when there is only one, and what the player kept up himself is whole', async () => {
    keep(OLD);
    await (await start()).loadMarks();
    expect(ids(ANNA)).toEqual(EVERYTHING);
    expect(marksHost.of(ANNA).whole).toEqual({ creature: true, crop: true, furniture: false, neighbor: false, islet: false, chest: false });
  });

  it('are not whole when a note says that they began with what a task saw', async () => {
    keep({ ...OLD, 'obsyc-creature-from-bag-v1': 1 });
    await (await start()).loadMarks();
    expect(marksHost.of(ANNA).whole).toMatchObject({ creature: false, crop: true });
  });

  it('stay where they are when there are several accounts: only the player can say whose they are', async () => {
    marksHost.accounts = [ANNA, BEN];
    keep(OLD);
    const { saveMarks: save, loadMarks: load } = await start();
    await load();
    expect([ids(ANNA), ids(BEN), marksHost.asked]).toEqual([{}, {}, []]);
    // The pages work all the same
    await save(BEN, seen(furnitureCatalog, stool));
    expect([ids(ANNA), ids(BEN)]).toEqual([{}, { furniture: [stool] }]);
    expect(JSON.parse(local.get('obsyc-creature-owned-v1')!)).toEqual([carp, eel]);
  });

  it('go to what was marked without an account as long as none is known, and with that to the first there is', async () => {
    Object.assign(marksHost, { active: null, accounts: [] });
    keep(OLD);
    await (await start()).loadMarks();
    expect(ids('default')).toEqual(EVERYTHING);
    Object.assign(marksHost, { active: ANNA, accounts: [ANNA] });
    await (await start()).loadMarks();
    expect(ids(ANNA)).toEqual(EVERYTHING);
  });

  it('come on top of what the account has by then, and are there before anybody looks', async () => {
    keep(OLD);
    marksHost.mark('furniture', [stool]);
    const { saveMarks: save } = await start();
    const { added, of } = await save(null, seen(furnitureCatalog, chair));
    expect([added, [...of(furnitureCatalog).marked].sort()]).toEqual([0, [chair, stool].sort()]);
  });

  it('are given once: what the player unmarks stays unmarked, and the lists stay for an earlier version', async () => {
    keep(OLD);
    await (await start()).loadMarks();
    marksHost.mark('furniture', []);
    local.set('obsyc-furniture-owned-v1', JSON.stringify([chair, stool]));
    await (await start()).loadMarks();
    expect(furniture()).toEqual([]);
    expect(JSON.parse(local.get('obsyc-creature-owned-v1')!)).toEqual([carp, eel]);
  });

  it('are given once from whichever browser: what the player unmarked on one device does not come back from another', async () => {
    keep(OLD);
    await (await start()).loadMarks();
    marksHost.mark('furniture', []);
    marksHost.mark('neighbor', [], { whole: false });
    local.clear();
    keep({ ...OLD, 'obsyc-furniture-owned-v1': [chair, lamp], 'obsyc-clothing-owned-v1': ['60313'] });
    await (await start()).loadMarks();
    // It had no list of the outfits until then
    expect(ids(ANNA)).toEqual({ creature: [carp, eel], crop: ['30215'], islet: ['heartsea'], chest: ['glasswater'], clothing: ['60313'] });
  });

  it('change nothing of what the account knew already: which handbooks are whole, and what the player has unmarked', async () => {
    keep(OLD);
    await saveMarks(null, { whole: { crop: true, 'creature/fish': true } });
    await saveMarks(null, { seen: [{ handbook: creatureHandbook, ids: [eel] }, { handbook: furnitureCatalog, ids: [chair, stool] }] });
    await saveMarks(null, { ticked: [{ handbook: furnitureCatalog, add: [], remove: [chair] }] });
    await (await start()).loadMarks();
    expect([ids(ANNA).creature.sort(), furniture()]).toEqual([[carp, eel].sort(), [stool]]);
    expect(marksHost.of(ANNA).whole).toMatchObject({ creature: false, 'creature/fish': true, crop: true, furniture: false });
  });

  it('are still to be given when the account could not get them', async () => {
    keep(OLD);
    marksHost.unwritable = 'disk full';
    await (await start()).loadMarks();
    marksHost.unwritable = null;
    expect(ids(ANNA)).toEqual({});
    await (await start()).loadMarks();
    expect(ids(ANNA)).toEqual(EVERYTHING);
  });

  describe('of which the player says whose they are', () => {
    const asking = async () => {
      marksHost.accounts = [ANNA, BEN];
      keep(OLD);
      return open(() => ({ page: useHandbookMarks(furnitureCatalog, true), old: useOldMarks() }));
    };

    it('go to the account he picks once he says so, which nobody takes for all that it has, and the pages show it', async () => {
      marksHost.mark('furniture', [chair], { account: BEN });
      const page = await asking();
      expect(page.now.old).toMatchObject({ selected: null, count: null });
      expect(page.now.old!.accounts.map(({ key }) => key)).toEqual([ANNA, BEN]);
      await page.act(() => page.now.old!.give());
      expect(marksHost.asked).toEqual([]);
      // How many each of them would get: one has the chair already
      await page.act(() => page.now.old!.onSelect(ANNA));
      expect(page.now.old!.count).toBe(7);
      await page.act(() => page.now.old!.onSelect(BEN));
      expect([page.now.old!.count, marksHost.asked]).toEqual([6, []]);
      await page.act(() => page.now.old!.give());
      expect([ids(ANNA), ids(BEN)]).toEqual([{}, EVERYTHING]);
      expect(marksHost.of(BEN).whole).toEqual({ creature: false, crop: false, furniture: true, neighbor: false, islet: false, chest: false });
      expect([page.now.old, [...page.now.page.marked!], page.now.page.otherAccount?.selected]).toEqual([null, [chair], BEN]);
      await page.act(() => showAccount(null));
    });

    it('are asked about in one line for every page, where nobody reads a whole UID and nothing can be given before he has picked', async () => {
      marksHost.accounts = [ANNA, BEN];
      keep(OLD);
      const page = await open(() => { useMarks(furnitureCatalog); return useOldMarksNotice(); });
      const parts = () => React.Children.toArray((page.now!.controls as React.ReactElement<React.PropsWithChildren>).props.children) as React.ReactElement<Record<string, unknown>>[];
      const names = () => (parts()[0].props.options as { label: string }[]).map(({ label }) => label);
      const give = () => parts().find(({ props }) => props.variant === 'primary')!.props;
      expect(names()).toEqual([expect.stringMatching(/^UID 500\*\*\*001 · /), 'UID 500***002']);
      expect(give().disabled).toBe(true);
      await page.act(() => (parts()[0].props.onChange as (account: string) => void)(BEN));
      expect(give().disabled).toBe(false);
      await page.act(() => (give().onClick as () => void)());
      expect([page.now, ids(BEN)]).toEqual([null, EVERYTHING]);
      await page.act(() => showAccount(null));
    });

    it('wait on when they could not be saved', async () => {
      const page = await asking();
      await page.act(() => page.now.old!.onSelect(ANNA));
      marksHost.unwritable = 'disk full';
      await page.act(() => page.now.old!.give());
      expect([page.now.old?.count, ids(ANNA)]).toEqual([7, {}]);
      marksHost.unwritable = null;
      await page.act(() => page.now.old!.give());
      expect([page.now.old, ids(ANNA)]).toEqual([null, EVERYTHING]);
    });

    it('stay in the browser when he does not want to be asked again', async () => {
      const page = await asking();
      await page.act(() => page.now.old!.dismiss());
      expect([page.now.old, marksHost.asked]).toEqual([null, []]);
      expect(JSON.parse(local.get('obsyc-creature-owned-v1')!)).toEqual([carp, eel]);
    });

    it('bring nothing to an account that has got them from another browser', async () => {
      marksHost.accounts = [ANNA, BEN];
      await marksHost.change(ANNA, { old: Object.fromEntries(Object.entries(EVERYTHING).map(([handbook, things]) => [handbook, { things, whole: false }])) });
      await marksHost.change(ANNA, { ticked: { furniture: { [chair]: false } } });
      const page = await asking();
      await page.act(() => page.now.old!.onSelect(ANNA));
      expect(page.now.old!.count).toBe(0);
      await page.act(() => page.now.old!.onSelect(BEN));
      expect(page.now.old!.count).toBe(7);
    });

    it('are no question when only one account is known, or the browser has none', async () => {
      keep(OLD);
      expect((await open(() => ({ page: useHandbookMarks(furnitureCatalog, true), old: useOldMarks() }))).now.old).toBeNull();
      local.clear();
      marksHost.accounts = [ANNA, BEN];
      expect((await open(() => ({ page: useHandbookMarks(furnitureCatalog, true), old: useOldMarks() }))).now.old).toBeNull();
    });
  });

  it('may be broken, or hold what is no id: the rest is there', async () => {
    local.set('obsyc-creature-owned-v1', '{bad');
    keep({ 'obsyc-crop-owned-v1': { 30215: true }, 'obsyc-furniture-owned-v1': [chair, null, { id: 1 }, '', 'x'.repeat(65)] });
    await (await start()).loadMarks();
    expect(ids(ANNA)).toEqual({ furniture: [chair] });
  });

  it('change nothing where there are none, and one that an earlier version makes later is still taken', async () => {
    await (await start()).loadMarks();
    expect(marksHost.asked).toEqual([]);
    keep(OLD);
    await (await start()).loadMarks();
    expect(ids(ANNA)).toEqual(EVERYTHING);
  });
});

it('says what the account in use has marked, and not what another one has that the pages show', async () => {
  // 「同步万象收藏」 skips the pages of the album whose counts are the same: those of the player who is in the game
  Object.assign(marksHost, { active: ANNA, accounts: [ANNA, BEN] });
  marksHost.mark('creature', [carp], { account: ANNA });
  marksHost.mark('creature', [carp, eel], { account: BEN });
  await loadMarks();
  expect([...marked(creatureHandbook)!]).toEqual([carp]);
  showAccount(BEN);
  await loadMarks();
  expect([useMarksStore.getState().record?.accountKey, marked(creatureHandbook)]).toEqual([BEN, null]);
  showAccount(null);
  await loadMarks();
  expect([...marked(creatureHandbook)!]).toEqual([carp]);
});
