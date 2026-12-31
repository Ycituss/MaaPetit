/**
 * A task that is started from a page: it runs once at a time, and its own stop button as well as the
 * global one ends it. `workbenchTask.ts`, which connects to the game and submits the task, is loaded
 * when something starts, so that the pages stay free of all it needs.
 */
import { taskEnded } from '@/records/account/store';
import type { runWorkbenchTask } from './workbenchTask';

/** What to run. Which instance runs it and whose stop it listens to is settled here. */
export interface WorkbenchTask extends Omit<Parameters<typeof runWorkbenchTask>[0], 'instanceId' | 'signal'> {
  /** The agent itself writes into the records of the account in use as it goes on. Then something may be in there however it ended, and no report says so */
  writesRecords?: true;
}

export interface RunState {
  /** null while nothing runs */
  active: AbortController | null;
  /** Stop was asked for and the agent is winding down: the stop button takes no more clicks. */
  stopping: boolean;
}

/** The run under way. */
export interface WorkbenchRun {
  signal: AbortSignal;
  /** Borrow the game window for a task. Returns when the task has ended, however it did, and is cleaned up. */
  perform: (task: WorkbenchTask) => Promise<void>;
  /**
   * Instead of `perform`: go along with a task the host already has, because the page was loaded again since or another
   * page started it. `runId` is what `onSubmit` was told. A stop is passed on; returns when the host is done with it.
   * `poll` is told under which session the task reports: null while the host still looks for the game.
   */
  follow: (runId: string, poll: (session: string | null) => Promise<unknown>) => Promise<void>;
  /** Whether the host is still at it; null when it does not say. */
  hostRuns: (runId: string) => Promise<boolean | null>;
}

const FOLLOW_MS = 750;

export type WorkbenchRunner = ReturnType<typeof createWorkbenchRun>;

/** `show` stores the state for the page, on every change. */
export function createWorkbenchRun(instanceId: string, show: (state: RunState) => void) {
  let active: AbortController | null = null;

  /** What the host is at in this instance, whoever started it; null when it does not say. */
  const ask = async () => {
    const { obsycService } = await import('../services/obsycService');
    const states = await obsycService.getAllStates();
    if (!states) return null;
    const { isRunning = false, activeRun, session = null } = states.instances[instanceId] ?? {};
    return {
      run: isRunning ? activeRun?.id ?? null : null,
      isAt: (runId: string) => isRunning && (!activeRun || activeRun.id === runId),
      session,
    };
  };

  /** The run the host has of this instance; null when it has none, or it is one of this page */
  const current = async (): Promise<string | null> => (active ? null : (await ask())?.run ?? null);

  const hostRuns = async (runId: string): Promise<boolean | null> => (await ask())?.isAt(runId) ?? null;

  const follow = async (runId: string, signal: AbortSignal, poll: (session: string | null) => Promise<unknown>): Promise<void> => {
    const { obsycService } = await import('../services/obsycService');
    let told = false;
    for (let host = await ask(); host?.isAt(runId) ?? true; host = await ask()) {
      if (signal.aborted && !told) told = await obsycService.stopTask(instanceId, runId).then(() => true, () => false);
      await poll(host?.session ?? null);
      await new Promise((resolve) => { setTimeout(resolve, FOLLOW_MS); });
    }
  };

  const stop = (): void => {
    if (!active || active.signal.aborted) return;
    show({ active, stopping: true });
    active.abort();
  };

  /** Does nothing while a run is under way. */
  async function start(work: (run: WorkbenchRun) => Promise<void>): Promise<void> {
    if (active) return;
    active = new AbortController();
    const { signal } = active;
    const page = typeof document === 'undefined' ? null : document;
    page?.addEventListener('mxu-stop-tasks', stop);
    show({ active, stopping: false });
    try {
      await work({
        signal,
        perform: async ({ writesRecords, ...task }) => {
          const { runWorkbenchTask } = await import('./workbenchTask');
          let begun = false;
          await runWorkbenchTask({ ...task, instanceId, signal, onStarted: () => { begun = true; task.onStarted?.(); } });
          if (writesRecords && begun) taskEnded({});
        },
        follow: (runId, poll) => follow(runId, signal, poll),
        hostRuns,
      });
    } finally {
      page?.removeEventListener('mxu-stop-tasks', stop);
      active = null;
      show({ active, stopping: false });
    }
  }

  return { start, stop, current, running: () => active !== null };
}
