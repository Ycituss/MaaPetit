/**
 * What a task has read in the game, as the pages hear of it: whose it is, and what became of it. The same for every task, whatever it
 * read. Whose it is the agent says (`shared/l4/reading.py`), what became of it the host, which puts it into the record of that account
 * (`obsyc-account/src/reading.rs`).
 *
 * It uses no other record, so that whoever has to do with a reading can ask it: the service that runs a scan, the flows and the pages.
 */

/** Whose game it was. A report of an earlier version may not say */
export interface Whose {
  /** Null when nobody can tell */
  account?: string | null;
  /** The game showed that. Else it is the account the client treats as the current one */
  account_certain?: boolean;
}

/**
 * It is in the record of this account. `in_use`: that is the one the pages show by themselves. `unsaved`: the parts of it that are not in
 * the record. `marked`: how many things are newly marked as collected by it, if any
 */
export interface Saved { outcome: 'saved'; account: string; in_use: boolean; unsaved: string[]; marked?: number }

/** What became of what a scan found */
export type Kept =
  | Saved
  /** Not saved: it was somebody else's game, nobody can say whose it was, no host was there when it ended and the record
   *  has changed since, there was nothing, it was stopped, or it could not be written */
  | { outcome: 'mismatch' | 'unsure' | 'outdated' | 'nothing' | 'stopped' | 'failed' };

/** One that the host puts into a record */
export interface Reading extends Whose {
  /** Null until the host has seen to it, missing where a page does that */
  kept?: Kept | null;
}
