/**
 * What an account has marked in a handbook: which things, since when, and whether a thing without a mark is not collected. The
 * host keeps it (`obsyc-account/src/marks.rs`). Who changes it, and on what grounds, is in `handbookMarksStore.ts`.
 *
 * An id that this version has no thing for is from a later one. It does not count, and it stays in the record.
 */

export type MarkId = string | number;

/** What can be marked */
export interface Things<Id extends MarkId = MarkId> {
  readonly ids: ReadonlySet<Id>;
  /** Ids an earlier version saved → those of today */
  readonly renamed?: Readonly<Record<string, Id>>;
}

/** A handbook, beside its data in `catalog/` */
export interface Handbook<Id extends MarkId = string> extends Things<Id> {
  /** What the record calls it. Once it was released it stays */
  readonly id: string;
  /** What counts as collected as long as nobody marked anything */
  readonly assumed?: readonly Id[];
}

/** All the marks of an account, as the host tells them */
export interface MarksRecord {
  /** Handbook → thing → since when it is marked */
  readonly marks: Readonly<Record<string, Readonly<Record<string, string>>>>;
  /**
   * Handbook → whether a thing without a mark is not collected. Without an entry nobody has marked anything in it yet. The game shows some
   * handbooks list by list: what stands for a list (`listOf`) counts for its things, else what stands for the handbook
   */
  readonly whole: Readonly<Record<string, boolean>>;
  /** Handbook → since when the account has the list from before each account had its own; until then the things that list must not bring back, for the player has unmarked them */
  readonly old_lists: Readonly<Record<string, string | readonly string[]>>;
}

/** The list of a handbook from before each account had its own. `whole`: a thing that is not on it was not collected */
export interface OldList {
  readonly things: readonly string[];
  readonly whole: boolean;
}

/** What the record calls a handbook, or one kind of its things that the game shows by itself */
export const listOf = ({ id }: Pick<Handbook<MarkId>, 'id'>, kind?: string): string => (kind === undefined ? id : `${id}/${kind}`);

/**
 * What the host is asked to change, by the grounds there are for it: what the player ticked, what a task saw, what a browser has kept from before each account had
 * its own, and of which lists the game showed all, or more than is marked
 */
export interface MarksChanges {
  readonly ticked?: Readonly<Record<string, Readonly<Record<string, boolean>>>>;
  readonly seen?: Readonly<Record<string, readonly string[]>>;
  readonly old?: Readonly<Record<string, OldList>>;
  readonly whole?: Readonly<Record<string, boolean>>;
}

/** What is marked in one handbook */
export interface Marks<Id extends MarkId = MarkId> {
  readonly marked: ReadonlySet<Id>;
  /** False as long as nobody marked anything: then these are only assumed */
  readonly begun: boolean;
  /** Since when a thing is marked; null when it is not, or nobody can say */
  since(id: Id): string | null;
}

/** What is marked, or null as long as nobody knows: then no thing is missing, none is collected, and there is no number of them */
export type Marked<Id extends MarkId = string> = ReadonlySet<Id> | null;

/** Whether a thing is marked; null when nobody knows */
export const isMarked = <Id extends MarkId>(marked: Marked<Id>, id: Id): boolean | null => marked && marked.has(id);

/** How many of these are marked; null when nobody knows */
export const countMarked = <Id extends MarkId>(marked: Marked<Id>, ids: readonly Id[]): number | null => marked && ids.filter((id) => marked.has(id)).length;

/** Whether a thing is in a list that shows all, only the missing, or only the collected ones. When nobody knows, the list shows all: it leaves nothing out for it */
export function matchesProgress(mode: 'all' | 'missing' | 'owned', marked: boolean | null): boolean {
  return mode === 'all' || marked === null || marked === (mode === 'owned');
}

/** Those that are not collected come first; as they were when nobody knows */
export const missingFirst = (a: boolean | null, b: boolean | null): number => Number(a) - Number(b);

/** Those of the ids that there are, by their names of today */
export function knownIds<Id extends MarkId>({ ids, renamed }: Things<Id>, stored: Iterable<unknown>): Set<Id> {
  const nameOfToday = (id: unknown) => ((typeof id === 'string' && renamed?.[id]) || id) as Id;
  return new Set([...stored].map(nameOfToday).filter((id) => ids.has(id)));
}

/** The marks in a list that names each thing with the time since when it is marked */
export function marksIn<Id extends MarkId>({ ids, renamed }: Things<Id>, stored: Readonly<Record<string, string | null>>): Marks<Id> {
  const since = new Map<Id, string | null>();
  for (const [old, id] of Object.entries(renamed ?? {})) if (old in stored) since.set(id, stored[old]);
  for (const id of ids) if (String(id) in stored) since.set(id, stored[String(id)]);
  return { marked: new Set(since.keys()), begun: true, since: (id) => since.get(id) ?? null };
}

/** The marks of a handbook in the record of an account */
export function marksOf<Id extends MarkId>({ marks, whole }: MarksRecord, handbook: Handbook<Id>): Marks<Id> {
  const stored = marks[handbook.id] ?? (handbook.id in whole ? {} : null);
  return stored ? marksIn(handbook, stored) : { marked: new Set(handbook.assumed), begun: false, since: () => null };
}

/** Whether a thing on this list without a mark is not collected */
const isWhole = (whole: MarksRecord['whole'], list: string): boolean => whole[list] ?? whole[list.split('/')[0]] ?? false;

/**
 * The marks of a handbook where a thing without one is not collected. Null when nobody knows that: nothing was ever
 * marked, or only what somebody happened to see, or the game said that there is more. A handbook the player began by hand counts,
 * and so does what the game showed all of. `kinds`: when only these of its things matter.
 */
export function wholeMarks<Id extends MarkId>(record: MarksRecord, handbook: Handbook<Id>, kinds: readonly string[] = []): ReadonlySet<Id> | null {
  const itsLists = Object.keys(record.whole).filter((list) => list.startsWith(listOf(handbook, '')));
  const lists = kinds.length ? kinds.map((kind) => listOf(handbook, kind)) : [listOf(handbook), ...itsLists];
  return lists.every((list) => isWhole(record.whole, list)) ? marksOf(record, handbook).marked : null;
}

/** What to mark, and what to unmark. Everything else stays as it is, whoever marked it */
export interface MarksDifference<Id extends MarkId = MarkId> {
  readonly add: readonly Id[];
  readonly remove: readonly Id[];
}

export const differenceOf = <Id extends MarkId>(before: ReadonlySet<Id>, after: ReadonlySet<Id>): MarksDifference<Id> => ({
  add: [...after].filter((id) => !before.has(id)), remove: [...before].filter((id) => !after.has(id)),
});

/** A change to several handbooks of an account at once, by the grounds there are for it. They are saved together, or none is */
export interface MarksToSave {
  /** The player says so */
  readonly ticked?: readonly ({ readonly handbook: Handbook<MarkId> } & MarksDifference)[];
  /** A task saw these in the game */
  readonly seen?: readonly { readonly handbook: Handbook<MarkId>; readonly ids: Iterable<MarkId> }[];
  /** Lists (`listOf`) of which the game showed all there is, and those of which it said that there is more than is marked */
  readonly whole?: Readonly<Record<string, boolean>>;
}

/**
 * The same for the host, which knows no handbook, without what is so already. `added`: how many marks are new. What counted as
 * collected before anybody marked anything goes on counting: a handbook that begins now begins with that, unless all of it is known.
 */
export function changesFor(record: MarksRecord, { ticked = [], seen = [], whole = {} }: MarksToSave): { changes: MarksChanges; added: number } {
  const byHand = ticked.filter(({ add, remove }) => add.length + remove.length).map(({ handbook, add, remove }) => {
    const { begun } = marksOf(record, handbook);
    const gone = new Set(remove.map(String));
    // Also under the name it had before, or it would still be there
    for (const [old, id] of Object.entries(handbook.renamed ?? {})) if (gone.has(String(id))) gone.add(old);
    const kept = [...(begun ? [] : handbook.assumed ?? []), ...add].map(String).filter((id) => !gone.has(id));
    return [handbook.id, Object.fromEntries([...kept.map((id) => [id, true]), ...[...gone].map((id) => [id, false])]) as Record<string, boolean>] as const;
  });
  let added = 0;
  const inGame = seen.flatMap(({ handbook, ids }) => {
    const { marked, begun } = marksOf(record, handbook);
    const known = knownIds(handbook, ids);
    const fresh = [...known].filter((id) => !marked.has(id));
    added += fresh.length;
    const things = begun ? fresh : whole[handbook.id] ? [...known] : fresh.length ? [...marked, ...fresh] : [];
    return things.length ? [[handbook.id, things.map(String)] as const] : [];
  });
  const newlyWhole = Object.entries(whole).filter(([list, all]) => all !== isWhole(record.whole, list));
  return {
    changes: {
      ...(byHand.length && { ticked: Object.fromEntries(byHand) }),
      ...(inGame.length && { seen: Object.fromEntries(inGame) }),
      ...(newlyWhole.length && { whole: Object.fromEntries(newlyWhole) }),
    },
    added,
  };
}

/** The record after a change: what the pages show until the host has answered. The host does it by the same rules */
export function withChanges({ marks, whole, old_lists: oldLists }: MarksRecord, changes: MarksChanges, at: string): MarksRecord {
  const after = new Map(Object.entries(marks).map(([handbook, things]) => [handbook, { ...things }]));
  const wholeAfter = { ...whole };
  const oldAfter = { ...oldLists };
  const change = (handbook: string, begunWhole: boolean, things: readonly (readonly [string, boolean])[]) => {
    if (!things.length) return;
    wholeAfter[handbook] ??= begunWhole;
    const now = after.get(handbook) ?? {};
    for (const [thing, on] of things) {
      if (on) now[thing] ??= at;
      else delete now[thing];
    }
    after.set(handbook, now);
  };
  for (const [handbook, things] of Object.entries(changes.ticked ?? {})) {
    change(handbook, true, Object.entries(things));
    const unmarked = Object.keys(things).filter((thing) => !things[thing]);
    const before = oldAfter[handbook] ?? [];
    if (unmarked.length && typeof before !== 'string') oldAfter[handbook] = [...new Set([...before, ...unmarked])].sort();
  }
  for (const [handbook, things] of Object.entries(changes.seen ?? {})) change(handbook, false, things.map((thing) => [thing, true]));
  for (const [handbook, list] of Object.entries(changes.old ?? {})) {
    const unmarked = oldAfter[handbook] ?? [];
    if (typeof unmarked === 'string') continue;
    if (list.whole) wholeAfter[handbook] ??= true;
    change(handbook, false, list.things.filter((thing) => !unmarked.includes(thing)).map((thing) => [thing, true]));
    oldAfter[handbook] = at;
  }
  Object.assign(wholeAfter, changes.whole);
  return { marks: Object.fromEntries([...after].filter(([, things]) => Object.keys(things).length)), whole: wholeAfter, old_lists: oldAfter };
}

/** How many marks an account gets by a change */
export function newMarks(record: MarksRecord, changes: MarksChanges): number {
  const count = ({ marks }: MarksRecord) => Object.values(marks).reduce((sum, things) => sum + Object.keys(things).length, 0);
  return count(withChanges(record, changes, '')) - count(record);
}
