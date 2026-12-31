/**
 * Runs of 「自动制作」 and the pages that watch them. The host works on a run whether or not the page that
 * started it is still there. A page here is the store and the flow loaded anew over the same browser
 * storage, so a reload is a new page and a second tab is one more. They take turns with Web Locks, except
 * where a test says otherwise.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LivingCatalog } from '@/catalog/livingCatalog';
import { webLocks } from './stubs/webLocks';
import { marksHost } from './stubs/marksHost';

type Task = Parameters<typeof import('@/runs/workbenchTask').runWorkbenchTask>[0];
type Queue = ReturnType<typeof import('@/records/craftQueue/craftQueueStore').useCraftQueueStore.getState>;
interface Line { id: string; name: string; count: number; made: number; state: string; lacking: Record<string, number> }

/** The computer the game runs on: one run at a time, and one report file for all of them. */
const host = vi.hoisted(() => ({
  reachable: true,
  /** Whether the report file can be read. */
  readable: true,
  /** The next answer with a report takes until then. */
  late: null as Promise<void> | null,
  /** What it works on, by the id it gave the run. */
  run: null as string | null,
  /** Whether its agent gets as far as writing a report. */
  writes: true,
  /** The orders of every run it was given. */
  starts: [] as Record<string, number>[],
  report: null as { session: string; status: string; lines: string[]; account: string | null; queue: Line[] } | null,
  /** Who is logged in to the game, as far as the agent can tell */
  account: null as string | null,
  /** The runs it was told to stop. */
  stopped: [] as string[],
  /** What else happens, once, while a run is prepared: the game window is found, and the resources are loaded. */
  preparing: null as (() => void) | null,
  /** What else happens, once, while a page has something marked as collected: between its last look at the report and the end of the run. */
  meanwhile: null as (() => void) | null,
  /** Tells the page that started the run what became of it. */
  tell: (() => undefined) as (outcome: 'ended' | 'aborted' | 'reloaded') => void,
}));

vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('@/i18n', () => ({ default: { t: (key: string) => key } }));
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('@/utils/backendApi', () => ({
  apiGet: async (path: string) => {
    if (!host.reachable || !host.readable) throw new Error('no answer');
    const session = /^\/scan-report\?report=craft-queue&session=(\w+)$/.exec(path)?.[1];
    const report = host.report && session === host.report.session ? structuredClone(host.report) : null;
    const { late } = host;
    host.late = null;
    await late;
    return report;
  },
}));
vi.mock('@/utils/hostClient', async () => {
  const client = (await import('./stubs/marksHost')).withMarks({}) as { apiPost: (...asked: unknown[]) => unknown };
  return {
    ...client,
    apiPost: (...asked: unknown[]) => {
      const { meanwhile } = host;
      host.meanwhile = null;
      meanwhile?.();
      return client.apiPost(...asked);
    },
  };
});
vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: async () => (host.reachable
      ? { instances: host.run ? { 'obsyc-craft-queue': { isRunning: true, activeRun: { id: host.run } } } : {} }
      : null),
    stopTask: async (_instance: string, run: string) => { host.stopped.push(run); },
  },
}));
vi.mock('@/runs/workbenchTask', () => ({
  /** Like the real one, as far as the page can tell. */
  runWorkbenchTask: async (task: Task) => {
    if (host.run) return task.onError!('busy', false);
    host.run = `run-${host.starts.length + 1}`;
    host.preparing?.();
    host.preparing = null;
    try {
      await task.onSubmit!(host.run);
    } catch (error) {
      host.run = null;
      return task.onError!((error as Error).message, false);
    }
    const { session, queue } = task.params as { session: string; queue: { id: string; name: string; count: number }[] };
    host.starts.push(Object.fromEntries(queue.map(({ id, count }) => [id, count])));
    const lines = queue.map((order) => ({ ...order, made: 0, state: 'waiting', lacking: {} }));
    host.report = host.writes ? { session, status: 'running', lines: ['looking'], account: host.account, queue: lines } : null;
    const polling = setInterval(() => void task.poll!(), POLL_MS);
    task.signal.addEventListener('abort', () => { host.stopped.push(host.run!); });
    const outcome = await new Promise<Parameters<typeof host.tell>[0]>((resolve) => { host.tell = resolve; });
    clearInterval(polling);
    if (outcome === 'reloaded') return new Promise(() => undefined);
    if (outcome === 'aborted') task.onError!('stopped', true);
    else if (host.report?.status === 'succeeded') await task.onSuccess!();
    else task.onError!(await task.failureDetail!(), false);
    await task.poll!();
  },
}));

const POLL_MS = 750;
const ANNA = 'CN:500000001';
const BEN = 'CN:500000002';
const CHAIR = '1';
const BED = '2';
const PIECES = [{ id: 1, name: '灿烂月亮椅', craft: { 5: 10 } }, { id: 2, name: '野风床', craft: { 6: 4 } }];
const catalog = {
  id: 'furniture', items: PIECES, ids: new Set([CHAIR, BED]), byId: new Map(PIECES.map((piece) => [String(piece.id), piece])),
} as unknown as LivingCatalog;

const QUEUE = 'obsyc-craft-queue-v1';
const RUN = 'obsyc-craft-run-v1';
const stored = new Map<string, string>();
const saved = () => JSON.parse(stored.get(QUEUE) ?? '{}');
/** How many more times the browser saves something before its storage is full. */
let room = Infinity;
/** What a page of another process does, once, after the queue is read or saved the next time. */
const next: { read?: () => void; saved?: () => void } = {};
const happens = (when: keyof typeof next, key: string) => {
  const then = key === QUEUE ? next[when] : undefined;
  if (then) delete next[when];
  then?.();
};
let windows: EventTarget[] = [];
let locks: ReturnType<typeof webLocks>;
/** A browser tells only the other pages; the one that wrote reads back what it has. */
const tell = (key: string) => queueMicrotask(() => windows.forEach((page) => page.dispatchEvent(Object.assign(new Event('storage'), { key }))));

beforeEach(() => {
  vi.useFakeTimers();
  Object.assign(host, { reachable: true, readable: true, late: null, writes: true, run: null, starts: [], report: null, stopped: [] });
  host.account = ANNA;
  host.preparing = null;
  host.meanwhile = null;
  marksHost.reset();
  stored.clear();
  room = Infinity;
  delete next.read;
  delete next.saved;
  windows = [];
  locks = webLocks();
  vi.stubGlobal('navigator', { locks });
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => {
      const value = stored.get(key) ?? null;
      happens('read', key);
      return value;
    },
    setItem: (key: string, value: string) => {
      if (room <= 0) throw new Error('full');
      room -= 1;
      stored.set(key, value);
      tell(key);
      happens('saved', key);
    },
  });
});
afterEach(async () => {
  // No page may still wait for a run when the next test begins.
  Object.assign(host, { reachable: true, run: null });
  await wait();
  await wait();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** Opens the furniture page in a tab of the same browser, which goes on with a run that was not settled. */
async function open() {
  vi.resetModules();
  const page = new EventTarget();
  windows.push(page);
  vi.stubGlobal('window', page);
  const { useCraftQueueStore } = await import('@/records/craftQueue/craftQueueStore');
  const { resumeCraftQueue, startCraftQueue, stopCraftQueue, useCraftRun } = await import('@/flows/craftQueue');
  const { useMarksStore } = await import('@/records/marks/handbookMarksStore');
  void resumeCraftQueue(catalog);
  await wait(0);
  vi.stubGlobal('window', new EventTarget()); // no page hears what another one tells itself, only what the browser tells it
  return {
    change: (update: (queue: Queue) => void) => update(useCraftQueueStore.getState()),
    add: (id: string, count: number) => useCraftQueueStore.getState().atLeast([{ id, count }]),
    queue: () => Object.fromEntries(useCraftQueueStore.getState().entries.map(({ id, count }) => [id, count])),
    run: () => {
      const { busy, lines, progress } = useCraftRun.getState();
      return { busy, last: lines.at(-1), made: Object.fromEntries(progress.map(({ id, made, state }) => [id, [made, state]])) };
    },
    /** What it says of the account in whose handbook the pieces were marked. */
    whose: () => useCraftRun.getState().whose,
    /** Whose handbook it shows, once it has been opened. */
    handbook: async () => {
      void useMarksStore.getState().load();
      await wait();
      return useMarksStore.getState().record?.accountKey ?? null;
    },
    stop: stopCraftQueue,
    /** Presses 开始制作. */
    start: async () => {
      void startCraftQueue(catalog);
      await wait();
    },
  };
}

/** Time for the pages to look at the host once more. The flow loads parts of itself when it needs them. */
async function wait(ms = POLL_MS): Promise<void> {
  await vi.dynamicImportSettled();
  await vi.advanceTimersByTimeAsync(ms);
  await vi.dynamicImportSettled();
}

/** The agent has made this many of a piece so far; the pages read it at their next look. */
async function crafts(id: string, made: number): Promise<void> {
  const line = host.report!.queue.find((order) => order.id === id)!;
  Object.assign(line, { made, state: made === line.count ? 'done' : 'working' });
  host.report!.lines.push(`made ${made} of ${id}`);
  await wait();
}

/** The run is over, with this in the report. */
async function ends(status: string): Promise<void> {
  Object.assign(host.report!, { status, lines: [...host.report!.lines, status] });
  host.run = null;
  host.tell('ended');
  await wait();
}

/** The run is cut off: the report stays as it was, whatever the agent did last. */
async function breaksOff(): Promise<void> {
  host.run = null;
  host.tell('ended');
  await wait();
}

/** The page that started the run goes away, as when a phone was locked, and the furniture page is opened again. */
async function reload() {
  host.tell('reloaded');
  windows = [];
  return open();
}

it('a reload in the middle of a run goes on with it, and starts no other', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  await crafts(CHAIR, 2);
  expect(before.queue()).toEqual({ [CHAIR]: 3 });
  const page = await reload();
  await wait();
  expect(page.run()).toEqual({ busy: true, last: 'made 2 of 1', made: { [CHAIR]: [2, 'working'] } });
  await page.start();
  await crafts(CHAIR, 4);
  expect(page.queue()).toEqual({ [CHAIR]: 1 });
  await crafts(CHAIR, 5);
  await ends('succeeded');
  expect(page.run()).toEqual({ busy: false, last: 'succeeded', made: { [CHAIR]: [5, 'done'] } });
  expect(page.queue()).toEqual({});
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
});

it('what was made while no page was there comes off once the page is back', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  before.add(BED, 1);
  await before.start();
  await crafts(CHAIR, 1);
  host.tell('reloaded');
  await crafts(CHAIR, 5);
  await ends('failed');
  const page = await reload();
  expect(page.queue()).toEqual({ [BED]: 1 });
  expect(page.run()).toMatchObject({ busy: false, last: 'failed' });
  await page.start(); // only the rest
  expect(host.starts).toEqual([{ [CHAIR]: 5, [BED]: 1 }, { [BED]: 1 }]);
  await crafts(BED, 1);
  await ends('succeeded');
  expect((await reload()).queue()).toEqual({}); // and nothing comes off twice
});

it('a run can be stopped after a reload', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  await crafts(CHAIR, 2);
  const page = await reload();
  page.stop();
  await wait();
  await wait();
  expect(host.stopped).toEqual(['run-1']); // told once, however long it takes
  expect(page.run().busy).toBe(true);
  await ends('stopped');
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.stopped' });
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
});

it('two tabs that watch the same run take off every piece once', async () => {
  const first = await open();
  first.add(CHAIR, 5);
  const idle = await open();
  const eager = await open();
  await first.start();
  await eager.start(); // nothing is made yet, and it finds the run instead of asking for another one
  const late = await open();
  const tabs = [first, idle, eager, late];
  await crafts(CHAIR, 2);
  expect(tabs.map((tab) => tab.queue())).toEqual(Array(4).fill({ [CHAIR]: 3 }));
  expect(tabs.map((tab) => tab.run().busy)).toEqual([true, false, true, true]);
  expect(eager.run().last).toBe('made 2 of 1');
  await crafts(CHAIR, 5);
  await ends('succeeded');
  await wait();
  expect(tabs.map((tab) => tab.queue())).toEqual(Array(4).fill({}));
  expect(tabs.map((tab) => tab.run().busy)).toEqual(Array(4).fill(false));
  expect(host.starts).toHaveLength(1);
});

it('waits while the host cannot be asked, and takes nothing off that it cannot read', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  host.reachable = false;
  const page = await reload();
  await crafts(CHAIR, 5);
  expect(page.run().busy).toBe(true);
  expect(page.queue()).toEqual({ [CHAIR]: 5 });
  host.reachable = true;
  await ends('succeeded');
  expect(page.run()).toMatchObject({ busy: false, last: 'succeeded' });
  expect(page.queue()).toEqual({});
});

it('a stop the page did not wait for is settled before the next start', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  await page.start();
  await crafts(CHAIR, 1);
  page.stop();
  host.tell('aborted'); // the agent is still at it when the page gives up waiting
  await wait();
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.stopped', made: { [CHAIR]: [1, 'unknown'] } });
  await page.start();
  expect(page.run().busy).toBe(true);
  await crafts(CHAIR, 2);
  await ends('stopped');
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 3 }]);
});

it('does not know what became of the piece an agent was at when it died', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  page.add(BED, 1);
  await page.start();
  await crafts(CHAIR, 2);
  await breaksOff();
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.failed', made: { [CHAIR]: [2, 'unknown'], [BED]: [0, 'waiting'] } });
  expect(page.queue()).toEqual({ [CHAIR]: 3, [BED]: 1 });
  await page.start(); // the player has seen it, and it is their decision
  expect(host.starts[1]).toEqual({ [CHAIR]: 3, [BED]: 1 });
});

it.each([false, true])('keeps what the agent could not tell when the game was closed in the middle of a round (page reloaded: %s)', async (reloaded) => {
  let page = await open();
  page.add(CHAIR, 5);
  await page.start();
  await crafts(CHAIR, 2);
  if (reloaded) page = await reload();
  host.report!.queue[0].state = 'unknown'; // 确认制作 was pressed, and no result was seen
  await ends('failed');
  expect(page.run()).toEqual({ busy: false, last: 'failed', made: { [CHAIR]: [2, 'unknown'] } });
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 3 }]);
});

it('settles what it can when the client was closed in the middle of a run', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  host.tell('reloaded');
  await crafts(CHAIR, 2);
  host.run = null;
  const page = await reload();
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.failed', made: { [CHAIR]: [2, 'unknown'] } });
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 3 }]);
});

it('says that a run failed when the agent never wrote a word', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  host.writes = false;
  await page.start();
  await breaksOff();
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.failed', made: {} });
  expect(page.queue()).toEqual({ [CHAIR]: 5 });
});

it('says when the report of the last run is gone, and starts only when asked again', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  await crafts(CHAIR, 2);
  host.tell('reloaded');
  host.run = null;
  host.report!.session = 'f'.repeat(32); // another browser has had a run since
  const page = await reload();
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.lost' });
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 3 }]);
});

it('says so when the last report cannot be read, even if the page watched the run from its start', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  await page.start();
  await crafts(CHAIR, 2);
  host.readable = false;
  await crafts(CHAIR, 4);
  await ends('succeeded');
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  expect(page.queue()).toEqual({ [CHAIR]: 3 });
  host.readable = true;
  await page.start();
  expect(page.run()).toMatchObject({ busy: false, last: 'succeeded' });
  expect(page.queue()).toEqual({ [CHAIR]: 1 });
  expect(host.starts).toHaveLength(1);
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 1 }]);
});

it('leaves the run to another tab, or to the next visit, when it could not read how that ended', async () => {
  const first = await open();
  first.add(CHAIR, 5);
  await first.start();
  const second = await open();
  await crafts(CHAIR, 2);
  host.readable = false;
  Object.assign(host.report!.queue[0], { made: 5, state: 'done' });
  Object.assign(host.report!, { status: 'succeeded' });
  host.run = null;
  host.tell('ended');
  await wait(0);
  expect(first.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  expect([first.queue(), second.run().busy]).toEqual([{ [CHAIR]: 3 }, true]);
  host.readable = true;
  await wait();
  expect([first.queue(), second.queue(), second.run().busy]).toEqual([{}, {}, false]);
});

it('gives a run up when the player asks again and it still cannot be read, and can start another then', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  await crafts(CHAIR, 2);
  host.readable = false;
  await ends('succeeded');
  expect(before.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  const page = await reload(); // to open the page is not to ask again
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  host.reachable = false;
  await page.start();
  expect(page.run().busy).toBe(true); // nobody knows whether it is over
  expect(saved().unsettled).not.toBeNull();
  host.reachable = true;
  await wait();
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.lost' });
  expect([page.queue(), saved().unsettled, host.starts.length]).toEqual([{ [CHAIR]: 3 }, null, 1]);
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 3 }]);
});

it('reads the report again, and gives the run up, also when nothing is left in the queue', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  await page.start();
  host.readable = false;
  await ends('succeeded');
  page.change(({ remove }) => remove(CHAIR));
  await wait();
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  await page.start();
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.lost' });
  expect([saved().unsettled, host.starts.length]).toEqual([null, 1]);
  await page.start(); // there is nothing to make, and nothing to settle
  expect(host.starts).toHaveLength(1);
});

it('takes off all that was made when another tab has read it after a run was given up', async () => {
  const first = await open();
  first.add(CHAIR, 5);
  await first.start();
  const second = await open();
  await crafts(CHAIR, 2);
  Object.assign(host.report!.queue[0], { made: 5, state: 'done' });
  host.report!.status = 'succeeded';
  host.run = null;
  host.readable = false;
  host.tell('ended');
  await wait(0);
  expect(first.run()).toMatchObject({ busy: false, last: 'craftQueue.unread' });
  host.readable = true;
  let answer!: () => void;
  host.late = new Promise((resolve) => { answer = resolve; });
  await wait(); // the second tab asks, and has no answer yet
  host.readable = false;
  await first.start();
  expect(first.run()).toMatchObject({ busy: false, last: 'craftQueue.lost' });
  expect([first.queue(), second.queue(), saved().unsettled]).toEqual([{ [CHAIR]: 3 }, { [CHAIR]: 3 }, null]);
  answer();
  await wait();
  expect([first.queue(), second.queue(), second.run().busy]).toEqual([{}, {}, false]);
});

it('takes off what a later report says of a run that was settled already, and that once', async () => {
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 5);
  host.run = 'r';
  first.change(({ begin, entries }) => begin('s', 'r', entries));
  await wait();
  first.change(({ finish }) => finish('s', [{ id: CHAIR, made: 2 }]));
  await wait();
  for (const tab of [second, first, second]) tab.change(({ take }) => take('s', [{ id: CHAIR, made: 4 }]));
  await wait();
  expect([first.queue(), second.queue()]).toEqual([{ [CHAIR]: 1 }, { [CHAIR]: 1 }]);
  expect(saved().unsettled).toBeNull();
});

it('takes the run of another browser neither for its own nor for one to stop', async () => {
  const before = await open();
  before.add(CHAIR, 5);
  await before.start();
  host.tell('reloaded');
  host.run = 'run-of-a-phone';
  host.report!.session = 'f'.repeat(32);
  const page = await reload();
  expect(page.run()).toMatchObject({ busy: false, last: 'craftQueue.lost' });
  await page.start();
  expect(page.run()).toMatchObject({ busy: false, last: 'busy' });
  expect(host.starts).toHaveLength(1);
});

it('a change in a second tab does not bring back what the first one has made', async () => {
  const first = await open();
  first.add(CHAIR, 5);
  const second = await open();
  await first.start();
  await crafts(CHAIR, 5);
  await ends('succeeded');
  expect(second.queue()).toEqual({});
  second.add(BED, 1);
  await wait();
  expect([first.queue(), second.queue()]).toEqual([{ [BED]: 1 }, { [BED]: 1 }]);
  expect(saved()).toMatchObject({ entries: [{ id: BED, count: 1 }], unsettled: null });
});

// The queue and what was taken off it for this run were saved one after the other. With one of the two missing, a page
// that was opened again had three left, or one.
it.each([1, 2, 3])('has two of three left when one was made, whichever save after that did not go through: no. %i', async (failing) => {
  const page = await open();
  page.add(CHAIR, 3);
  await page.start();
  const { setItem } = localStorage;
  let saves = 0;
  localStorage.setItem = (key: string, value: string) => {
    if (++saves === failing) throw new Error('no room');
    setItem(key, value);
  };
  await crafts(CHAIR, 1);
  const again = await reload();
  await wait();
  expect(again.queue()).toEqual({ [CHAIR]: 2 });
});

it('goes on with a queue that could not be saved, and saves all of it as soon as that is possible', async () => {
  const page = await open();
  room = 0;
  page.add(CHAIR, 5);
  page.add(BED, 1);
  expect(page.queue()).toEqual({ [CHAIR]: 5, [BED]: 1 });
  await wait();
  room = Infinity;
  page.add(BED, 2);
  expect((await reload()).queue()).toEqual({ [CHAIR]: 5, [BED]: 2 });
});

it('starts nothing that it cannot save, or a page opened later would do it all again', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  await wait();
  room = 0;
  await page.start();
  expect(host.starts).toEqual([]);
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.notSaved', made: {} });
  room = Infinity;
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
  await crafts(CHAIR, 5);
  await ends('succeeded');
  expect((await reload()).queue()).toEqual({});
});

const made: (queue: Queue) => void = ({ take }) => take('s', [{ id: CHAIR, made: 1 }]);
it.each<[string, string, (queue: Queue) => void, (queue: Queue) => void, Record<string, number>]>([
  ['adds a piece', 'wants more of another', ({ atLeast }) => atLeast([{ id: BED, count: 1 }]), ({ atLeast }) => atLeast([{ id: CHAIR, count: 7 }]), { [CHAIR]: 7, [BED]: 1 }],
  ['adds a piece', 'empties the queue', ({ atLeast }) => atLeast([{ id: BED, count: 1 }]), ({ clear }) => clear(), { [BED]: 1 }],
  ['wants more of a piece', 'takes off what was made of it', ({ atLeast }) => atLeast([{ id: CHAIR, count: 7 }]), made, { [CHAIR]: 6 }],
  ['takes off what was made', 'does so, too', made, made, { [CHAIR]: 4 }],
])('keeps both changes when one tab %s and another %s before it has heard of that', async (_one, _other, one, other, both) => {
  const first = await open();
  first.add(CHAIR, 5);
  host.run = 'r';
  first.change(({ begin, entries }) => begin('s', 'r', entries));
  const second = await open();
  windows = [];
  first.change(one);
  second.change(other);
  expect((await reload()).queue()).toEqual(both);
});

it('shows what the player changes at once, though it is another tab that may save now', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  page.add(BED, 1);
  await wait();
  const before = saved();
  const release = locks.hold();
  const shown: unknown[] = [];
  const then = (update: (queue: Queue) => void) => {
    page.change(update);
    page.change(({ entries }) => shown.push(entries.map(({ id, count }) => [id, count])));
  };
  then(({ setCount }) => setCount(CHAIR, 6));
  then(({ move }) => move(BED, -1));
  then(({ remove }) => remove(CHAIR));
  then(({ clear }) => clear());
  then(({ atLeast }) => atLeast([{ id: CHAIR, count: 2 }]));
  expect(shown).toEqual([[[CHAIR, 6], [BED, 1]], [[BED, 1], [CHAIR, 6]], [[BED, 1]], [], [[CHAIR, 2]]]);
  await wait();
  expect(saved()).toEqual(before);
  release();
  await wait();
  expect(saved()).toMatchObject({ entries: [{ id: CHAIR, count: 2 }], unsettled: null });
});

it('does not bring back what was made with a change that another tab makes in the same moment', async () => {
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 5);
  host.run = 'r';
  first.change(({ begin, entries }) => begin('s', 'r', entries));
  await wait();
  const all = [{ id: CHAIR, made: 5 }];
  // The second tab has read the queue, and has not saved it yet
  next.read = () => first.change(({ take, finish }) => { take('s', all); finish('s', all); });
  second.add(BED, 1);
  await wait();
  expect(saved()).toMatchObject({ entries: [{ id: BED, count: 1 }], unsettled: null, settled: { session: 's', taken: { [CHAIR]: 5 } } });
  expect([first.queue(), second.queue()]).toEqual([{ [BED]: 1 }, { [BED]: 1 }]);
});

const many = (from: number, kinds: number) => Array.from({ length: kinds }, (_, index) => ({ id: `piece-${from + index}`, count: 1 }));
it.each([true, false])('a cleared queue comes back as another tab had changed it, though the tab that cleared it had not heard of that (taking turns: %s)', async (taking) => {
  if (!taking) vi.stubGlobal('navigator', {});
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 3);
  first.add(BED, 1);
  await wait();
  windows = [];
  second.change(({ setCount, move }) => { setCount(CHAIR, 9); move(BED, -1); });
  await wait();
  expect(first.queue()).toEqual({ [CHAIR]: 3, [BED]: 1 });
  let putBack!: ReturnType<Queue['clear']>;
  first.change(({ clear }) => { putBack = clear(); });
  await wait();
  expect(saved().entries).toEqual([]);
  expect(await Promise.all([putBack(), wait()])).toEqual([0, undefined]);
  expect(saved().entries).toEqual([{ id: BED, count: 1 }, { id: CHAIR, count: 9 }]);
  expect(first.queue()).toEqual({ [CHAIR]: 9, [BED]: 1 });
});

it('a cleared queue that is taken back before its turn comes is as another tab had changed it, too', async () => {
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 3);
  await wait();
  windows = [];
  second.change(({ setCount }) => setCount(CHAIR, 9));
  await wait();
  const release = locks.hold();
  first.change(({ clear }) => void clear()());
  release();
  await wait();
  expect([saved().entries, first.queue()]).toEqual([[{ id: CHAIR, count: 9 }], { [CHAIR]: 9 }]);
});

it.each<[string, { id: string; count: number }[], boolean, { id: string; count: number }[], number | null]>([
  ['comes back with what another tab has added since', [{ id: BED, count: 2 }], false, [{ id: CHAIR, count: 5 }, { id: BED, count: 2 }], 0],
  ['leaves a piece as another tab wants it now', [{ id: CHAIR, count: 9 }], false, [{ id: CHAIR, count: 9 }], 0],
  ['says what does not fit in with what another tab has added since', many(0, 100), false, many(0, 100), 1],
  ['does not come back once another tab has started a run', [{ id: BED, count: 2 }], true, [{ id: BED, count: 2 }], null],
])('a cleared queue %s, though the tab that cleared it has not heard of that', async (_, added, started, entries, leftOut) => {
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 5);
  let putBack!: ReturnType<Queue['clear']>;
  first.change(({ clear }) => { putBack = clear(); });
  await wait();
  windows = [];
  second.change(({ atLeast }) => atLeast(added));
  if (started) await second.start();
  const back = putBack();
  if (!started) expect(first.queue()).toEqual({ [CHAIR]: 5 }); // at once, as it knows it
  await wait();
  expect(saved().entries).toEqual(entries);
  expect(await back).toBe(leftOut);
  expect(first.queue()).toEqual(Object.fromEntries(entries.map(({ id, count }) => [id, count])));
});

it('a cleared queue comes back without what was reported made since', async () => {
  const [first, second] = [await open(), await open()];
  first.add(CHAIR, 5);
  first.add(BED, 1);
  await first.start();
  await crafts(CHAIR, 2);
  let putBack!: ReturnType<Queue['clear']>;
  second.change(({ clear }) => { putBack = clear(); });
  await crafts(CHAIR, 5);
  await ends('stopped');
  expect(saved()).toMatchObject({ entries: [], unsettled: null });
  expect(await Promise.all([putBack(), wait()])).toEqual([0, undefined]);
  expect(saved().entries).toEqual([{ id: BED, count: 1 }]);
});

it('does not take the place of a run that another tab has not settled, though it has not heard of that one', async () => {
  const [first, second] = [await open(), await open()];
  windows = [];
  const noted = vi.fn();
  first.change(async ({ begin }) => noted(await begin('s', 'r', [])));
  await wait();
  second.change(async ({ begin }) => noted(await begin('t', 'q', [])));
  await wait();
  expect(noted.mock.calls).toEqual([['noted'], ['changed']]);
  expect(saved().unsettled).toEqual({ session: 's', run: 'r', taken: {} });
});

describe.each([['that takes turns', true], ['without Web Locks', false]])('a page %s', (_, taking) => {
  beforeEach(() => { if (!taking) vi.stubGlobal('navigator', {}); });

  it.each<[string, (queue: Queue) => void, Record<string, number>]>([
    ['empties the queue', ({ clear }) => clear(), {}],
    ['wants fewer of a piece', ({ setCount }) => setCount(CHAIR, 1), { [CHAIR]: 1, [BED]: 2 }],
    ['wants one more piece', ({ atLeast }) => atLeast([{ id: BED, count: 3 }]), { [CHAIR]: 5, [BED]: 3 }],
    ['wants them in another order', ({ move }) => move(BED, -1), { [BED]: 2, [CHAIR]: 5 }],
  ])('starts nothing when another tab %s while the run is prepared, and shows the queue as it is now', async (_change, change, now) => {
    const [page, other] = [await open(), await open()];
    page.add(CHAIR, 5);
    page.add(BED, 2);
    await wait();
    host.preparing = () => {
      windows = []; // the page has not heard of it when it asks
      other.change(change);
    };
    await page.start();
    expect(host.starts).toEqual([]);
    expect(stored.has(RUN)).toBe(false);
    expect(page.run()).toEqual({ busy: false, last: 'craftQueue.changed', made: {} });
    expect(JSON.stringify(page.queue())).toBe(JSON.stringify(now));
    await page.start(); // the player has looked at it again
    expect(host.starts).toEqual(Object.keys(now).length ? [now] : []);
  });
});

it('starts nothing when it cannot have its turn, and leaves no trace of the run', async () => {
  const page = await open();
  page.add(CHAIR, 5);
  await wait();
  let release = () => undefined as void;
  host.preparing = () => { release = locks.hold(); };
  await page.start();
  expect(page.run().busy).toBe(true);
  await wait(7000);
  expect(host.starts).toEqual([]);
  expect(page.run()).toEqual({ busy: false, last: 'craftQueue.notSaved', made: {} });
  expect(stored.has(RUN)).toBe(false);
  release();
  await page.start();
  expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
});

// Pages of a computer in the same network come over plain http, and there a browser has no Web Locks.
describe('without Web Locks', () => {
  beforeEach(() => vi.stubGlobal('navigator', {}));

  /** A tab adds a bed to the queue as it has it now, and saves that only later. */
  const lateBed = () => {
    const queue = saved();
    return () => {
      stored.set(QUEUE, JSON.stringify({ ...queue, entries: [...queue.entries, { id: BED, count: 1 }] }));
      tell(QUEUE);
    };
  };

  it('takes off again what was written over, at the next look', async () => {
    const page = await open();
    page.add(CHAIR, 5);
    await page.start();
    next.saved = lateBed();
    await crafts(CHAIR, 2);
    await wait();
    expect(page.queue()).toEqual({ [CHAIR]: 3, [BED]: 1 });
    await crafts(CHAIR, 5);
    await ends('succeeded');
    expect((await reload()).queue()).toEqual({ [BED]: 1 });
  });

  it('takes it off with the end of the run when that was the last look', async () => {
    const page = await open();
    page.add(CHAIR, 5);
    await page.start();
    host.meanwhile = lateBed();
    await crafts(CHAIR, 5);
    await ends('succeeded');
    expect((await reload()).queue()).toEqual({ [BED]: 1 });
  });

  it('settles a run again when its end was written over, before it starts another', async () => {
    const page = await open();
    page.add(CHAIR, 5);
    await page.start();
    await crafts(CHAIR, 2);
    const late = lateBed();
    host.meanwhile = () => { next.saved = late; };
    await crafts(CHAIR, 5);
    await ends('succeeded');
    expect(page.queue()).toEqual({ [CHAIR]: 3, [BED]: 1 });
    await page.start();
    expect(page.queue()).toEqual({ [BED]: 1 });
    expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
  });

  it.each([
    ['at once', 0, false], ['later', 2, false], ['at once', 0, true], ['later', 2, true],
  ])('takes every piece off once when the queue from before the run is written back %s (%s made, page reloaded: %s)', async (_, made, reloaded) => {
    let page = await open();
    page.add(CHAIR, 5);
    const late = lateBed();
    await page.start();
    if (made) await crafts(CHAIR, made);
    late();
    if (reloaded) page = await reload();
    await crafts(CHAIR, 4);
    expect(page.queue()).toEqual({ [CHAIR]: 1, [BED]: 1 });
    await crafts(CHAIR, 5);
    await ends('succeeded');
    expect(page.queue()).toEqual({ [BED]: 1 });
    expect((await reload()).queue()).toEqual({ [BED]: 1 });
    expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
  });

  it.each([
    ['before the first run', 0, 'while the second is at work', false], ['before the first run', 0, 'while the second is at work', true],
    ['before the first run', 0, 'after the second', false], ['before the first run', 0, 'after the second', true],
    ['in the middle of the first run', 2, 'while the second is at work', false], ['in the middle of the first run', 2, 'after the second', true],
  ])('does not bring back what two runs have made with the queue from %s (%s made), written back %s (page reloaded: %s)', async (_, made, when, reloaded) => {
    let page = await open();
    page.add(CHAIR, 5);
    let late = lateBed();
    await page.start();
    if (made) {
      await crafts(CHAIR, made);
      late = lateBed();
    }
    await crafts(CHAIR, 5);
    await ends('succeeded');
    page.add(CHAIR, 2);
    await page.start();
    await crafts(CHAIR, 1);
    if (when === 'after the second') {
      await crafts(CHAIR, 2);
      await ends('succeeded');
    }
    late();
    if (reloaded) page = await reload();
    await wait();
    if (host.run) {
      await crafts(CHAIR, 2);
      await ends('succeeded');
    }
    expect(page.queue()).toEqual({ [BED]: 1 });
    while (host.starts.length < 3) await page.start(); // what is not settled yet comes first
    expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [CHAIR]: 2 }, { [BED]: 1 }]);
  });

  it('settles a run again when the queue from before it is written back after its end, before it starts another', async () => {
    const page = await open();
    page.add(CHAIR, 5);
    const late = lateBed();
    await page.start();
    await crafts(CHAIR, 5);
    await ends('succeeded');
    late();
    await wait();
    await page.start();
    expect(page.queue()).toEqual({ [BED]: 1 });
    expect(host.starts).toEqual([{ [CHAIR]: 5 }]);
    await page.start();
    expect(host.starts).toEqual([{ [CHAIR]: 5 }, { [BED]: 1 }]);
  });
});

// The marks go to the account that made the pieces, whoever the client has open.
it.each([
  ['the account the client has open', ANNA, ANNA, null],
  ['a client that knows no current account', BEN, null, null],
  ['another account', BEN, ANNA, 'other'],
  ['an account nobody could make out', null, ANNA, 'unknown'],
])('marks as collected what was made for %s: %s in the game, %s in the client', async (_, account, current, whose) => {
  host.account = account;
  Object.assign(marksHost, { active: current, accounts: [ANNA, BEN] });
  const page = await open();
  page.add(CHAIR, 1);
  await page.start();
  await crafts(CHAIR, 1);
  await ends('succeeded');
  expect([ANNA, BEN].map((key) => marksHost.marked('furniture', key))).toEqual([ANNA, BEN].map((key) => (key === account ? [CHAIR] : [])));
  expect(page.whose()).toBe(whose);
  expect(page.queue()).toEqual({}); // it was made all the same
  await page.start();
});

it('shows the handbook of an account that is new here, once what it made is in there', async () => {
  const CARL = 'CN:100000003';
  host.account = CARL;
  Object.assign(marksHost, { active: ANNA, accounts: [ANNA] });
  const page = await open();
  expect(await page.handbook()).toBe(ANNA);
  page.add(CHAIR, 1);
  await page.start();
  await crafts(CHAIR, 1);
  await ends('succeeded');
  expect([marksHost.marked('furniture', CARL), marksHost.marked('furniture', ANNA)]).toEqual([[CHAIR], []]);
  expect(await page.handbook()).toBe(CARL);
});
