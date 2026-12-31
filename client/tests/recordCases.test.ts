/**
 * A record that the host keeps and the pages change, from the change to what the pages show of the answer: one case for each
 * in `tests/fixtures/records`, and what the pages do in it in `cases/records`. The host is held to the same cases
 * (`obsyc-web/src/cases.rs`). Where the page is right and the case is not, change the case: the host's test then names
 * what has to follow there.
 */
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { useCookingRecordStore } from '@/records/cooking/cookingRecordStore';
import { useIngredientGroupStore } from '@/records/ingredientGroups/ingredientGroupStore';
import { useBackpack } from '@/records/inventory/backpackStore';
import { useMarksStore } from '@/records/marks/handbookMarksStore';
import { useNeighborRecord } from '@/records/neighbors/neighborRecordStore';
import { useWishlistStore } from '@/records/wishlist/wishlistStore';
import type { RecordPages } from './cases/pages';
import { forget } from './stubs/accountRecord';
import { playHost, type Exchange } from './stubs/caseHost';

const CASES = Object.fromEntries(Object.entries(import.meta.glob<Exchange[]>('../../tests/fixtures/records/*.json', { eager: true, import: 'default' }))
  .map(([path, content]) => [path.split('/').pop()!.replace('.json', ''), content]));

vi.mock('sonner', () => ({ toast: { success: vi.fn(), warning: vi.fn(), error: vi.fn() } }));

const PAGES = Object.fromEntries(Object.entries(import.meta.glob<RecordPages>('./cases/records/*.ts', { eager: true, import: 'default' }))
  .map(([path, pages]) => [path.split('/').pop()!.replace('.ts', ''), pages]));

beforeEach(() => {
  forget(useBackpack);
  forget(useCookingRecordStore);
  forget(useIngredientGroupStore);
  forget(useMarksStore);
  forget(useNeighborRecord);
  forget(useWishlistStore);
});
afterEach(() => vi.unstubAllGlobals());

it('has pages for every record, and a case for every record of these pages', () => {
  expect(Object.keys(PAGES).sort(), 'client/tests/cases/records, for each case in tests/fixtures/records').toEqual(Object.keys(CASES).sort());
});

const WAYS = Object.keys(CASES).flatMap((name) => [{ name, where: 'on the desktop', desktop: true }, { name, where: 'in a browser', desktop: false }]);

it.each(WAYS)('$name $where', async ({ name, desktop }) => {
  const { open, changes, shown } = PAGES[name];
  const host = playHost(CASES[name], desktop);
  await open();
  for (const [at, [change, answer]] of changes.entries()) {
    await change();
    expect(CASES[name][at].answers).toMatchObject(answer);
    expect(shown()).toMatchObject(answer);
  }
  host.check();
  if (desktop) expect([...host.listened]).toEqual(expect.arrayContaining(CASES[name].flatMap(({ tells = [] }) => tells)));
});
