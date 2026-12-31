/**
 * The marks of the handbooks: what the player has collected, whom they have met and where they have been. The host keeps them for
 * each account (`obsyc-account/src/marks.rs`), so the desktop client and the pages in the local network show the same. The
 * dishes are the exception: they are in the cooking record, where a task that cooks adds what it has learned (`collectedRecipes.ts`).
 *
 * A thing without a mark is a thing nobody marked. Whoever wants to rule something out by it asks `whole`. Whoever changes
 * the marks says what to mark and what to unmark, never which marks there are: somebody else may have marked something since he looked.
 *
 * Who may change the marks, and on what grounds:
 *
 * | Who | May mark | May unmark |
 * | --- | --- | --- |
 * | The player, on a page (`useHandbookMarks.ts`), or by saying how many they have (`tickMissing`) | anything | anything |
 * | A task that saw the thing in the game: made before, or a flower in the garden (`markSeen`). What is in the backpack the host marks itself, with the scan | what it saw, for the account it was | nothing: what it did not see may still be there |
 * | 「同步万象收藏」 (`flows/albumMarks.ts`) | all it read, for the account whose album it is | what the player was asked about and agreed to; what may be asked is in `records/album/albumMarksStore.ts` |
 */
import { createAccountRecordStore, isActive, isKnown, lastRead, type AccountRecord } from '@/records/account';
import { showsAccountInUse } from '@/records/account/store';
import { loggers } from '@/utils/logger';
import {
  changesFor, marksOf, wholeMarks, withChanges, type Handbook, type MarkId, type Marks, type MarksChanges, type MarksDifference, type MarksRecord, type MarksToSave,
} from './handbookMarks';
import { handOver } from './oldMarksStore';

export const useMarksStore = createAccountRecordStore<MarksRecord, MarksChanges>(
  'marks', 'line', (now, changes) => withChanges(now, changes, `${new Date().toISOString().slice(0, 19)}Z`),
);

/** What an earlier version kept in this browser goes to the account, if there is only one, before anybody looks */
let handed: Promise<void> | null = null;
function handedOver(): Promise<void> {
  const { read, save } = useMarksStore.getState();
  handed ??= handOver(() => read(null), save).catch((error) => {
    handed = null;
    loggers.app.warn('旧的收集标记还没有交给账号，下次再试:', error);
  });
  return handed;
}

/** Being read just now. A page has several handbooks, and all of them are in the one record */
let loading: Promise<void> | null = null;

/** Read the marks for a page. They follow every change from then on */
export function loadMarks(): Promise<void> {
  loading ??= handedOver().then(() => useMarksStore.getState().load()).finally(() => { loading = null; });
  return loading;
}

/** What is marked in a handbook of the account in use; null as long as that was not read, and while the pages show another one */
export function marked<Id extends MarkId>(handbook: Handbook<Id>): ReadonlySet<Id> | null {
  const { record } = useMarksStore.getState();
  return record && showsAccountInUse() ? marksOf(record, handbook).marked : null;
}

/** The same where a thing of these kinds without a mark is not collected (`wholeMarks`); null when nobody knows that */
export function allMarked<Id extends MarkId>(handbook: Handbook<Id>, kinds: readonly string[]): ReadonlySet<Id> | null {
  const { record } = useMarksStore.getState();
  return record && showsAccountInUse() ? wholeMarks(record, handbook, kinds) : null;
}

/** The marks of an account, for whoever does not show them */
export interface AccountMarks {
  readonly account: string;
  /** Whether the client treats it as the current one */
  readonly inUse: boolean;
  /** Whether it is one of the accounts the client has */
  readonly known: boolean;
  readonly of: <Id extends MarkId>(handbook: Handbook<Id>) => Marks<Id>;
  /** See `wholeMarks` */
  readonly whole: <Id extends MarkId>(handbook: Handbook<Id>, kinds?: readonly string[]) => ReadonlySet<Id> | null;
}

const accountMarks = (record: AccountRecord<MarksRecord>): AccountMarks => ({
  account: record.accountKey,
  inUse: isActive(record.accountKey, record.accounts),
  known: isKnown(record.accountKey, record.accounts),
  of: (handbook) => marksOf(record, handbook),
  whole: (handbook, kinds) => wholeMarks(record, handbook, kinds),
});

/** The marks of an account as they are now, or of the one in use. Rejects when they cannot be read */
export async function readMarks(account: string | null): Promise<AccountMarks> {
  await handedOver();
  return accountMarks(await useMarksStore.getState().read(account));
}

/**
 * Change several handbooks of an account at once, or of the one in use. Again it changes nothing. Rejects with the reason when it was not saved:
 * then nothing of it was. Returns the marks after that, and how many of them are new.
 */
export async function saveMarks(account: string | null, what: MarksToSave): Promise<AccountMarks & { added: number }> {
  await handedOver();
  const { read, save } = useMarksStore.getState();
  const before = await read(account);
  const { changes, added } = changesFor(before, what);
  const after = Object.keys(changes).length ? await save(before.accountKey, changes) : before;
  return { ...accountMarks(after), added };
}

/** A task saw these things in the game of the account in use, whose page is open. When that cannot be saved, the page says so */
export async function markSeen<Id extends MarkId>(handbook: Handbook<Id>, ids: Iterable<Id>): Promise<void> {
  await handedOver();
  const { read, load, change } = useMarksStore.getState();
  const record = await read(null).catch(String);
  if (typeof record === 'string') return load().then(() => useMarksStore.setState({ unsaved: record }));
  const { changes } = changesFor(record, { seen: [{ handbook, ids }] });
  if (Object.keys(changes).length) await change(changes, record.accountKey);
}

/**
 * The player ticks and unticks on a page: it shows at once, and is saved. Returns whether it was; if not, it is not shown any more, and the page
 * says so. `whose`: the account it is for, when the page may show another one by now.
 */
export async function tick<Id extends MarkId>(
  handbook: Handbook<Id>, difference: MarksDifference<Id>, whose = lastRead(useMarksStore.getState())?.accountKey,
): Promise<boolean> {
  const state = useMarksStore.getState();
  const { changes } = changesFor(lastRead(state) ?? { marks: {}, whole: {}, old_lists: {} }, { ticked: [{ handbook, ...difference }] });
  return Object.keys(changes).length === 0 || state.change(changes, whose ?? null);
}

/**
 * The player says in another way than by a tick that they have these, such as by typing in how many: those without a mark are ticked, for the account
 * the page shows. As with `tick`, the page says so when that could not be saved.
 */
export function tickMissing<Id extends MarkId>(handbook: Handbook<Id>, ids: readonly Id[]): Promise<boolean> {
  const record = lastRead(useMarksStore.getState());
  const has = record ? marksOf(record, handbook).marked : new Set<Id>();
  return tick(handbook, { add: ids.filter((id) => !has.has(id)), remove: [] });
}
