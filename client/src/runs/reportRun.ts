/**
 * A task that writes a report: the page follows the log in it while the task runs, and what was found is
 * taken over when the task has ended. A scan that simply saves what it read is in `scanRun.ts`, and a task
 * that does what is on a list of the player's in `checklistRun.ts`.
 *
 * The agent keeps the reports under `cache/` (layers/l4/task_report.py); the session tells the runs apart.
 */
import i18n from '@/i18n';
import { taskEnded } from '@/records/account/store';
import { savedText, saveText } from '@/records/device';
import type { Saved, Whose } from '@/records/reading';
import { apiGet } from '@/utils/hostClient';
import { notifyToast } from '@/utils/notifyToast';
import { randomUUID } from '@/utils/randomUUID';
import { createWorkbenchRun, type WorkbenchRunner } from './workbenchRun';

export interface TaskReport extends Pick<Whose, 'account'> {
  status?: 'running' | 'succeeded' | 'failed' | 'stopped';
  lines?: unknown;
}

/** What a page shows of a run. */
export interface RunProgress {
  busy: boolean;
  stopping: boolean;
  /** The log, the latest line last. */
  lines: string[];
}

/** null when there is none of this session yet. What there is then belongs to a run before */
export type ReadReport<R> = (session: string) => Promise<R | null>;

/** Such a task, and the page that shows it, whatever becomes of its report. */
export interface ReportPage {
  instanceId: string;
  /** The run of this instance, when several tasks share it: only one of them goes at a time, and a stop ends whichever it is */
  run?: WorkbenchRunner;
  taskName: string;
  /** The pipeline node. */
  entry: string;
  /** The section of the texts that has `connecting`, `task`, `stopped` and `failed`. */
  texts: string;
  store: { getState: () => RunProgress; setState: (progress: Partial<RunProgress>) => void };
}

interface ReportedTask<R> extends ReportPage {
  read: ReadReport<R>;
  /** Reads the report of a task that has ended, when more has to be ready before it is used. */
  readLast?: ReadReport<R>;
  /** The key under which this device keeps the session of the last one it has started, for `again`. */
  lastKey?: string;
  /**
   * Into whose records goes what was found, null when into nobody's, or not before the player has said for whom it is (`keepFor`). Without this it is the
   * account in the report: the page puts it there itself
   */
  foundFor?: (report: R) => ForWhom | null;
}

interface StartOptions<R> {
  params?: Record<string, unknown>;
  /** What has to be noted before the task starts; the page already says that it is under way. A stop until then has started nothing. */
  before?: () => Promise<unknown>;
  /** Take over the report of a task that went through. An error means that it did not work out after all;
   *  `signal` tells whether the user has asked to stop in the meantime. */
  succeeded: (report: R, signal: AbortSignal) => Promise<void>;
  /** The task failed without being stopped: what to do with the part that was read. May return what is to be said together with the reason. */
  failed: (report: R) => Promise<string[] | void>;
}

/** The agent takes nothing but 32 lowercase hex digits. */
export const newSession = (): string => randomUUID().replace(/-/g, '');

/** Reads one kind of report, by the name the host knows it by (`ScanReport` in obsyc-account); null when the session has none. */
export function reportReader<R extends TaskReport>(report: string): ReadReport<R> {
  return (session) => apiGet<R | null>(`/scan-report?report=${report}&session=${encodeURIComponent(session)}`);
}

/** Several things in one line */
export const inOneLine = (said: readonly string[]): string => said.join(' · ');

export function linesOf(report: TaskReport | null): string[] {
  return Array.isArray(report?.lines) ? report.lines.filter((line): line is string => typeof line === 'string') : [];
}

/** The report was written to its end. When the agent breaks off half way, it says `running` for good. */
export const hasEnded = (report: TaskReport | null | undefined): boolean => Boolean(report) && report?.status !== 'running';

/** The account whose records something goes into. `in_use`: whether that is the one in use, where the host has said so */
type ForWhom = Pick<Whose, 'account'> & Partial<Pick<Saved, 'in_use'>>;

/**
 * What came of a task is kept, and then the pages show whose it is, so that the player sees it, also when not all of it could be kept. Not before: an
 * account that is new here has no record until then, and nobody could show it. null: it is nobody's, and the pages stay with whom they show.
 */
export async function keepThenShow<T>(whose: ForWhom | null, keep: () => Promise<T>): Promise<T> {
  try {
    return await keep();
  } finally {
    if (whose) taskEnded(whose);
  }
}

/** The part of the page that is the same for all of them: whether the task is under way, its texts and its log. */
export function reportPage({
  instanceId, taskName, entry, texts, store,
  run = createWorkbenchRun(instanceId, ({ active, stopping }) => store.setState({ busy: active !== null, stopping })),
}: ReportPage) {
  const text = (key: string): string => i18n.t(`${texts}.${key}`);
  return {
    run,
    /** What the host is given. The agent writes the session into the report. */
    task: (session: string, params?: Record<string, unknown>) =>
      ({ taskName, label: text('task'), entry, params: { session, ...params }, allowWeb: true, pollIntervalMs: 750 }),
    text,
    /** One more line of the log, unless the last one says the same. */
    addLine: (line: string): void => {
      const { lines } = store.getState();
      if (lines[lines.length - 1] !== line) store.setState({ lines: [...lines, line] });
    },
    /** Show the log of the report, if it has one, and return its last line. */
    showLines: (report: TaskReport | null): string | undefined => {
      const lines = linesOf(report);
      if (lines.length) store.setState({ lines });
      return lines[lines.length - 1];
    },
  };
}

/** Reads the report time and again while the task runs, one at a time, and hands it to `take`, until it is `over`. */
export function polling<R>(read: () => Promise<R | null>, take: (report: R | null) => void, over: () => boolean = () => false): () => Promise<void> {
  let reading = false;
  return async () => {
    if (reading || over()) return;
    reading = true;
    try {
      const report = await read();
      // An answer that comes late must not replace what the end has written.
      if (!over()) take(report);
    } catch {
      /* The next poll or the final read tries again. */
    } finally {
      reading = false;
    }
  };
}

export function createReportRun<R extends TaskReport>({ read, readLast = read, lastKey, foundFor = ({ account }) => ({ account }), ...page }: ReportedTask<R>) {
  const { run, task, text, addLine, showLines } = reportPage(page);
  const { store } = page;

  /** The task has ended, and `how` does with its report what is to be done */
  const takeOver = <T>(report: R, how: (report: R) => Promise<T>): Promise<T> => keepThenShow(foundFor(report), () => how(report));

  const start = ({ params, before, succeeded, failed }: StartOptions<R>): Promise<void> => run.start(async ({ signal, perform }) => {
    const session = newSession();
    let finished = false;
    store.setState({ lines: [text('connecting')] });
    try {
      await before?.();
      if (signal.aborted) return addLine(text('stopped'));
      await perform({
        ...task(session, params),
        onStarted: () => {
          try {
            if (lastKey) saveText(lastKey, session);
          } catch {
            /* Then `last` finds the one before, and nothing else is lost. */
          }
        },
        poll: polling(() => read(session), showLines, () => finished || signal.aborted),
        failureDetail: async () => {
          finished = true;
          const report = await readLast(session).catch(() => null);
          const reason = showLines(report);
          const also = report && !signal.aborted ? await takeOver(report, failed) : [];
          return inOneLine([(report?.status === 'failed' && reason) || text('failed'), ...(also ?? [])]);
        },
        onSuccess: async () => {
          finished = true;
          const report = await readLast(session);
          if (signal.aborted) throw new Error(text('stopped'));
          showLines(report);
          if (report?.status !== 'succeeded') throw new Error(text('failed'));
          await takeOver(report, (taken) => succeeded(taken, signal));
        },
        onError: (message, aborted) => {
          finished = true;
          addLine(aborted ? text('stopped') : message);
        },
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      addLine(message);
      notifyToast('error', message);
    }
  });

  /**
   * Go along with a task that the host already has: the page was loaded again since, or another one started it. `ended` takes
   * its report. Only for a task that leaves the page nothing to save, for it may be watched by several, or by nobody.
   */
  const resume = async (ended: (report: R) => Promise<void>): Promise<void> => {
    const runId = await run.current().catch(() => null);
    if (!runId) return;
    await run.start(async ({ signal, follow }) => {
      let session: string | null = null;
      /** The report of this run: none before its task has started, and the host has said under which session */
      const ofThisRun = async (from: ReadReport<R>) => (session === null ? null : from(session));
      const poll = polling(() => ofThisRun(read), showLines);
      store.setState({ lines: [text('connecting')] });
      try {
        await follow(runId, (its) => {
          session = its ?? session;
          return poll();
        });
        const report = await ofThisRun(readLast);
        showLines(report);
        if (signal.aborted) addLine(text('stopped'));
        else if (report) await takeOver(report, ended);
        // It ended before it reported anything, for example without finding the game: there is nothing to say of it
        else store.setState({ lines: [] });
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        addLine(message);
        notifyToast('error', message);
      }
    });
  };

  /** Take over the report of the last one that this device has started once more, as if it had just ended; null when there is none, or another run has written over it. */
  const again = async (ended: (report: R | null) => Promise<void>): Promise<void> => {
    const session = lastKey ? savedText(lastKey) : null;
    const report = session ? await readLast(session) : null;
    await (report ? takeOver(report, ended) : ended(null));
  };

  return {
    start, resume, again,
    /** When the task ended nobody could say for whom it was (`foundFor`), and the player was asked. He says that it is for this account, and `keep` puts it there */
    keepFor: (account: string, keep: () => Promise<void>): Promise<void> => keepThenShow({ account }, keep),
    stop: run.stop, running: run.running, addLine, text,
  };
}
