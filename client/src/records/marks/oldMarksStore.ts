/**
 * The marks from before each account had its own: one list of each handbook for all accounts, in the browser. They go to one account, and the
 * lists stay where they are, for somebody may go back to such a version. Nobody else reads them: since then they are not kept up.
 *
 * When only one account is known they are its marks. With several nobody but the player can say whose they are: they wait here until he has said so
 * (`useOldMarks.ts`), and then a thing without a mark may be collected all the same, for the list was of all accounts.
 *
 * Whether an account has got them the host keeps with its marks (`old_lists` in `marks.rs`): it takes the list of a handbook once, whichever browser
 * has one. This browser only notes that there is nothing more to do about its own.
 */
import { useMemo } from 'react';
import type { AccountRecord } from '@/records/account';
import { createDeviceRecord, savedText, useDeviceRecord } from '@/records/device';
import type { MarksChanges, MarksRecord, OldList } from './handbookMarks';

/** Handbook → where its marks were. `whole`: a thing without one was taken for not collected, unless a note says that they had begun with what a task happened to see */
const LISTS: Readonly<Record<string, { list: string; whole?: true; seenOnly?: string }>> = {
  creature: { list: 'obsyc-creature-owned-v1', whole: true, seenOnly: 'obsyc-creature-from-bag-v1' },
  crop: { list: 'obsyc-crop-owned-v1', whole: true },
  flower: { list: 'obsyc-flower-owned-v1', whole: true },
  furniture: { list: 'obsyc-furniture-owned-v1' },
  clothing: { list: 'obsyc-clothing-owned-v1' },
  neighbor: { list: 'obsyc-neighbor-met-v1' },
  islet: { list: 'obsyc-starsea-visited-v1' },
  chest: { list: 'obsyc-starsea-chest-v1' },
};

/** The ids in a list that was kept in the browser; null when there is none that can be read. One that is no id is left out: the host would refuse them all */
export function oldList(key: string): string[] | null {
  try {
    const stored: unknown = JSON.parse(savedText(key) ?? 'null');
    if (!Array.isArray(stored)) return null;
    return stored.filter((id) => typeof id === 'string' || typeof id === 'number').map(String).filter((id) => /^[^\p{Cc}]{1,64}$/u.test(id));
  } catch {
    return null;
  }
}

type OldLists = Readonly<Record<string, OldList>>;

/** All that is there, for the host; null when that is nothing */
function oldLists(): OldLists | null {
  const lists = Object.entries(LISTS).flatMap(([handbook, { list, whole = false, seenOnly }]) => {
    const things = oldList(list);
    return things ? [[handbook, { things, whole: whole && (seenOnly === undefined || savedText(seenOnly) === null) }] as const] : [];
  });
  return lists.length ? Object.fromEntries(lists) : null;
}

/** Whether an account has got the lists of this browser, or the player does not want to be asked about them */
const settled = createDeviceRecord<boolean>('obsyc-marks-for-accounts-v1', { read: Boolean });
export const settle = (): boolean => settled.change(() => true);

/** The accounts that the lists may be of. What was marked without an account is none */
export const namedAccounts = (accounts: AccountRecord<MarksRecord>['accounts']) => accounts.filter(({ uid }) => uid !== null);

/** Give them to the only account there is. Rejects when it could not get them: it does the next time */
export async function handOver(read: () => Promise<AccountRecord<MarksRecord>>, save: (account: string, changes: MarksChanges) => Promise<unknown>): Promise<void> {
  const old = settled.read() ? null : oldLists();
  if (!old) return;
  const { accountKey, accounts } = await read();
  const named = namedAccounts(accounts);
  if (named.length > 1) return;
  await save(named[0]?.key ?? accountKey, { old });
  settle();
}

/** The lists that still wait for the player to say whose they are, as long as there are several accounts; null when none do */
export function useWaitingLists(): OldLists | null {
  const done = useDeviceRecord(settled);
  return useMemo(() => {
    const lists = done ? null : oldLists();
    return lists && Object.fromEntries(Object.entries(lists).map(([handbook, { things }]) => [handbook, { things, whole: false }]));
  }, [done]);
}
