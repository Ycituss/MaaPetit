/**
 * Whose things the pages show. That is one account for all of them, and this file alone has it: the store of each record (`accountRecord.ts`) asks the
 * host for the record of that one, and gives away what it has as soon as the pages show another. So no page can put the wishes of one player beside
 * the backpack of another.
 *
 * As long as nobody is picked the pages go along with the game: they show the account in use. The host knows which that is, the same one for every
 * record (`account_in_use` in `obsyc-account/src/account_files.rs`), and after a task it may be another. Whoever is picked, on whichever page,
 * stays, whoever signs in to the game.
 */
import { create } from 'zustand';

/** An account the pages can show the things of. */
export interface RecordAccount {
  key: string;
  /** null for what was recorded before an account was known */
  uid: string | null;
  is_active: boolean;
}

/** Nobody outside this folder gets to it: they pick an account (`showAccount`) or take the choice there is (`useAccountChoice`) */
interface Accounts {
  /** Whose things the pages show; null until the host has said */
  shown: string | null;
  /** Whose game it is, as far as the host can tell */
  inUse: string | null;
  /** The account that was picked. The pages show it once the host has answered; null while they go along with the one in use */
  picked: string | null;
}

export const useAccounts = create<Accounts>(() => ({ shown: null, inUse: null, picked: null }));

/**
 * What a store asks the host for: the record of this account, or with null that of the one in use. Only the answer to the second, or for somebody who was
 * just picked, says whom the pages show. A store that goes along with the others asks by name, and its answer moves nobody: so they always come to rest.
 */
export interface Question {
  readonly account: string | null;
  /** Who was picked when it was asked */
  readonly picked: string | null;
  readonly number: number;
}

let questions = 0;
/** The question whose answer says who is in use. Another store may have asked before, and hear of it later */
let latest = 0;

/** `again`: the record was changed, and the pages stay with whom they show. Else a page was opened or a task has ended, and somebody else may be in the game */
export function question(again: boolean): Question {
  const { shown, picked } = useAccounts.getState();
  questions += 1;
  return { account: picked ?? (again ? shown : null), picked, number: questions };
}

/** The pages want somebody else's by now, or may do so */
export function isOutdated({ account, picked, number }: Question): boolean {
  const now = useAccounts.getState();
  if (picked !== now.picked) return true;
  return account === null ? number < latest : account !== (now.picked ?? now.shown);
}

/** The store of a record, which goes along with whom the pages show */
interface Follower {
  /** They are to show this account: give away what is somebody else's */
  leave: (account: string) => void;
  /** Ask once more, if what was asked last is outdated. `again`: as in `question` */
  ask: (again: boolean) => Promise<void>;
}
const stores = new Set<Follower>();
export const follow = (store: Follower): void => void stores.add(store);

/** The host has answered with the record of `told`. `accounts`: all there are, as far as it says so */
export function heard({ account, picked, number }: Question, told: string, accounts: readonly RecordAccount[]): void {
  const now = useAccounts.getState();
  if (picked !== now.picked) return; // somebody else was picked since, and is asked for already
  /** Somebody was picked whom it does not know (any more): then it shows the one in use as well */
  const isInUse = account === null || (picked !== null && told !== account);
  if (isInUse && number < latest) return;
  if (isInUse) latest = number;
  const shown = isInUse || picked !== null ? told : now.shown;
  const active = accounts.find((one) => one.is_active)?.key;
  // First nobody has anything of the other one any more, then the new one is shown: there is no moment at which the two are side by side
  if (shown !== null) for (const store of stores) store.leave(shown);
  useAccounts.setState({ shown, inUse: active ?? (isInUse ? told : now.inUse), picked: isInUse ? null : picked });
  if (shown !== now.shown) for (const store of stores) void store.ask(true);
}

/** Whether what the pages show is of whoever is in the game, as far as the host can tell. Not as long as nothing was read */
export function showsAccountInUse(): boolean {
  const { shown, inUse } = useAccounts.getState();
  return shown !== null && shown === inUse;
}

/**
 * All pages show the things of this account from now on, whoever signs in to the game; null: of the one in use again. Until the host has answered they stay
 * as they are.
 */
export function showAccount(account: string | null): void {
  if (account === useAccounts.getState().picked) return;
  useAccounts.setState({ picked: account });
  for (const store of stores) void store.ask(false);
}

/**
 * A task has ended that a page had started, and what it found or made is in the records of this account, or goes there now. That is what the player wants to see, so the
 * pages show this account, whoever was picked before. Where nobody is named it is the one in use, and with that one they go along with the game again.
 * `in_use`: whether it is, where the host has said so with the task. Only `runs/` tells this, for every task in the same way.
 *
 * It does not have the records read again: before anybody hears that a task has ended, the host says that records were written, and every store that is
 * open reads its own (`handle_task_callback` in `obsyc-obsyc/src/commands/utils.rs`).
 */
export function taskEnded({ account = null, in_use: inUse = account === null || account === useAccounts.getState().inUse }: { account?: string | null; in_use?: boolean }): void {
  showAccount(inUse ? null : account);
}
