/**
 * The records the host keeps and the clients edit (`obsyc-account/src/account_records.rs`), all in one way. `Row` is what a
 * record holds, without its account.
 *
 * Most have a file for each account, `config/<record>/CN/<uid>.json`. In which one it is, what becomes of what was recorded before
 * an account was known, and that all accounts have some of them together, the host decides (`account_files.rs`): a page only gets
 * the record of whom the pages show (`shownAccount.ts`), and whom it can choose. The desktop client and the pages in the local network
 * read and write the same file. What only this device has is in `deviceRecord.ts`.
 */
import { create, type StoreApi, type UseBoundStore } from 'zustand';
import { apiGet, apiPost, watchJournal } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';
import { notifyToast } from '@/utils/notifyToast';
import { createHostRecord } from './hostRecord';
import { notSavedText } from './recordNotice';
import { follow, heard, isOutdated, question, useAccounts, type Question, type RecordAccount } from './shownAccount';

/** 是不是宿主当作当前的账号，`accounts` 是随记录给的那份。它还不知道有哪些账号时谁都算 */
export function isActive(accountKey: string, accounts: readonly RecordAccount[]): boolean {
  const active = accounts.find((account) => account.is_active);
  return !active || active.key === accountKey;
}

/** 宿主有没有这个账号，`accounts` 也是随记录给的那份。它还没有的也能问（`read`），给它存下东西以后才有 */
export const isKnown = (accountKey: string, accounts: readonly RecordAccount[]): boolean => accounts.some(({ key }) => key === accountKey);

type Told<Row> = Row & { account_key: string; accounts: RecordAccount[]; left_out?: number };

/**
 * Without `accountKey` it is the record of the account in use. For a page that names an account the host does not have it is that one too where the first account
 * takes over what was recorded without one, and else an empty one (`shown_for` in `account_files.rs`). `toChange`: what a change for the account named starts from,
 * whoever that is.
 */
function ask<Row>(record: string, accountKey: string | null, toChange = false): Promise<Told<Row>> {
  const account = accountKey === null ? '' : `&accountKey=${encodeURIComponent(accountKey)}${toChange ? '&toChange=true' : ''}`;
  return apiGet<Told<Row>>(`/account-record?record=${record}${account}`);
}

function send<Row>(record: string, accountKey: string, changes: object): Promise<Told<Row>> {
  return apiPost<Told<Row>>('/account-record', { record, accountKey, changes });
}

/** The record of an account, once it was read */
export type AccountRecord<Row> = Readonly<Row> & {
  /** Whose record it is */
  readonly accountKey: string;
  /** The accounts there are to choose from */
  readonly accounts: readonly RecordAccount[];
  /** So many of its entries could not be read, and are not shown. They stay in the file as they are */
  readonly leftOut: number;
};

const recordOf = <Row>({ account_key: accountKey, accounts, left_out: leftOut = 0, ...row }: Told<Row>) =>
  ({ ...row, accountKey, accounts, leftOut }) as unknown as AccountRecord<Row>;

/**
 * What the pages have of the record of whom they show (`shownAccount.ts`). It is known, and then it is `record`, or nobody knows what is in it, not even whether there
 * is anything, and then `record` is null: it was not read yet, or it could not be read the last time, for the reason in `error`. So whoever works
 * something out from `record` never takes somebody else's things, or what was there once, for what is there. What a page says then, and
 * instead of what, is in `recordNotice.ts`.
 */
export interface AccountRecordState<Row, Changes> {
  /** What the host calls it, and the texts of the player's languages (`records.names`) */
  readonly name: string;
  /** With what was changed on the pages and is still being saved */
  record: AccountRecord<Row> | null;
  /** What the host said last. Beside an `error` that was before it could not be read any more: whoever wants to go on showing it asks `lastRead` */
  told: AccountRecord<Row> | null;
  /** Why it could not be read the last time, for the log and not for the player */
  error: string | null;
  /** Why the last change was not saved, where the pages say so: what is shown is what was there before. Null again with the next answer */
  unsaved: string | null;
  /** Read it for a page that opens, or once a task has ended. It is read again by itself whenever it was changed, or the pages show somebody else */
  load: () => Promise<void>;
  /**
   * Save a change: it sets what it names, and leaves the rest alone. Returns whether it was saved. When it was not, nothing of it
   * was, the player is told, and the record is read again. Before anything was read there is nobody to save it for. To undo one, give
   * the account it was made for: the pages may show another one by then, and go on showing that.
   */
  change: (changes: Changes, accountKey?: string | null) => Promise<boolean>;
  /**
   * The record of an account as it is now, or of the one in use, for whoever does not show it. A change for that account starts from it (`save`): of one that is new
   * here it is empty, or what nobody had an account for yet, as the host decides. Rejects when it could not be read
   */
  read: (accountKey: string | null) => Promise<AccountRecord<Row>>;
  /** As `change`, for a flow: returns what the record is then. Rejects with the reason when it was not saved, and the player is not told */
  save: (accountKey: string, changes: Changes) => Promise<AccountRecord<Row>>;
}

/** For a page that goes on showing what was there before its record could not be read any more, and says so beside it (`error`). Nothing is worked out from it */
export const lastRead = <Row>({ record, told }: { record: AccountRecord<Row> | null; told: AccountRecord<Row> | null }) => record ?? told;

/** Nobody knows yet what is in it, and will in a moment: it was neither read nor is it unreadable */
export const isReading = ({ record, error }: { record: AccountRecord<object> | null; error: string | null }): boolean => record === null && error === null;

const reasonOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

/**
 * The store of a record. `says`: how the player hears that a change was not saved, by a message, or by a line on the pages that show the record (`unsaved`).
 * The pages show a change once it is saved, or at once with `changed`: what they show while it is on its way. `whenRead` is done
 * with every answer they show.
 */
export function createAccountRecordStore<Row extends object, Changes extends object = Partial<Row>>(
  name: string,
  says: 'message' | 'line',
  changed?: (now: Row, changes: Changes) => Row,
  whenRead?: (record: AccountRecord<Row>) => void,
): UseBoundStore<StoreApi<AccountRecordState<Row, Changes>>> {
  type State = AccountRecordState<Row, Changes>;
  type Answer = { asked?: Question; told: Told<Row> };
  const isShown = (accountKey: string) => useAccounts.getState().shown === accountKey;
  /** The last question that was asked to show the answer, and how many of them have none yet */
  let last: Question | null = null;
  let waiting = 0;
  const host = createHostRecord<Answer>({
    name,
    event: 'account-record-changed',
    read: async (again) => {
      const asked = question(again);
      last = asked;
      waiting += 1;
      try {
        const told = await ask<Row>(name, asked.account);
        heard(asked, told.account_key, told.accounts);
        // Of the account that the pages show, whose record it was, the host knows nothing any more
        if (asked.account !== null && asked.picked === null && told.account_key !== asked.account) throw new Error('it is of another account now');
        return { asked, told };
      } finally {
        waiting -= 1;
      }
    },
    show: ({ asked, told }) => {
      if (isShown(told.account_key)) {
        const record = recordOf(told);
        store.setState({ record, told: record, error: null, unsaved: null });
        whenRead?.(record);
      } else if (asked && asked === last) void host.load(true); // another store has heard since that somebody else is in use
    },
    loadFailed: (error) => store.setState({ record: null, error: reasonOf(error) }),
  });
  let unwatch: (() => void) | null = null;
  const store = create<State>((set, get) => {
    /**
     * Send this after all that was sent before. Until the answer is there, the pages that show the account show the record with it. When there
     * is none, the file may be broken: then the record is read again, and `say` tells why, before and after.
     */
    const put = async (accountKey: string, changes: Changes, say: (reason: string) => void = () => {}) => {
      const { record } = get();
      const stays = () => isShown(accountKey);
      if (changed && record && stays()) set({ record: { ...record, ...changed(record, changes) } });
      try {
        return recordOf((await host.save(async () => ({ told: await send<Row>(name, accountKey, changes) }), stays)).told);
      } catch (error) {
        loggers.app.warn(`保存 ${name} 记录失败:`, error);
        if (stays()) {
          say(reasonOf(error));
          void host.load(true).then(() => say(reasonOf(error)));
        }
        throw error;
      }
    };
    return {
      name,
      record: null,
      told: null,
      error: null,
      unsaved: null,
      load: () => {
        // After a task somebody else may be signed in
        unwatch ??= watchJournal('records-written', () => void get().load());
        return host.load();
      },
      change: async (changes, accountKey = lastRead(get())?.accountKey ?? null) => {
        try {
          if (accountKey === null) throw new Error('it was not read yet');
          await put(accountKey, changes, says === 'line' ? (unsaved) => set({ unsaved }) : undefined);
          return true;
        } catch {
          if (says === 'message') notifyToast('error', notSavedText(name));
          return false;
        }
      },
      read: async (accountKey) => recordOf((await host.ask(async () => ({ told: await ask<Row>(name, accountKey, accountKey !== null) }))).told),
      save: (accountKey, changes) => put(accountKey, changes),
    };
  });
  follow({
    leave: (account) => {
      const last = lastRead(store.getState());
      if (last && last.accountKey !== account) store.setState({ record: null, told: null, error: null, unsaved: null });
    },
    ask: async (again) => {
      // What no page has opened yet is left alone
      const isOpen = waiting > 0 || store.getState() !== store.getInitialState();
      if (isOpen && last && isOutdated(last)) await host.load(again);
    },
  });
  return store;
}
