/**
 * The run that the tasks of the cooking workbench share: its scans (`cookingScan.ts`), cooking a plan (`autoCook.ts`) and the dish
 * shop (`dishShop.ts`). Each of them drives the game window by itself, without touching the user's task queue, so only one goes at a
 * time, every page shows which one, and one stop ends it. All else about a scan is as everywhere (`runs/scanRun.ts`).
 */
import { create } from 'zustand';
import i18n from '@/i18n';
import { createWorkbenchRun, type RunProgress, type WorkbenchRunner, type WorkbenchTask } from '@/runs';
import { notifyToast } from '@/utils/notifyToast';
import { isTauri } from '@/utils/paths';

type CookingRunKind = 'inventory' | 'recipes' | 'autoCook' | 'foodScan' | 'foodSelect';
/** Exploring is the auto-cook task with texts of its own. */
type CookingTaskName = CookingRunKind | 'explore';

/** One of these tasks: what the agent runs, and its texts */
export interface CookingTask {
  name: CookingTaskName;
  taskName: string;
  entry: string;
  label: string;
  running: string;
  done: string;
}

interface CookingRun {
  active: AbortController | null;
  /** Which of them is going */
  kind: CookingRunKind | null;
  /** Stop was asked for and the agent is winding down: the stop button takes no more clicks. */
  stopping: boolean;
  message: string;
  /** The task the message belongs to, so each button shows only its own result. */
  messageKind: CookingTaskName | null;
}

export const useCookingRun = create<CookingRun>(() => ({ active: null, kind: null, stopping: false, message: '', messageKind: null }));

/** They drive the game window on this computer, so only the desktop client can start one. */
export function cookingRunAvailable(): boolean {
  return isTauri();
}

const INSTANCE = 'obsyc-cuisine-scan';
const run = createWorkbenchRun(INSTANCE, ({ active, stopping }) =>
  useCookingRun.setState(active ? { active, stopping } : { active, stopping, kind: null }));

export const stopCookingRun = run.stop;

export const say = (message: string): void => useCookingRun.setState({ message });

export function sayDone({ done }: CookingTask): void {
  const message = i18n.t(done);
  say(message);
  notifyToast('success', message);
}

const sayRunning = ({ name, running }: Pick<CookingTask, 'name' | 'running'>): void =>
  useCookingRun.setState({ kind: name === 'explore' ? 'autoCook' : name, message: i18n.t(running), messageKind: name });

/**
 * What makes a scan (`createScanRun`) one of these tasks: it takes its turn with the others in the one run. Its log is not on the page,
 * where there is room for one line beside the button: that says that it is going, and in the end how that went.
 */
export function scanHere(task: Pick<CookingTask, 'name' | 'running'>) {
  let lines: string[] = [];
  const start: WorkbenchRunner['start'] = async (work) => {
    if (run.running()) return;
    sayRunning(task);
    let stopped = false;
    await run.start(async (its) => {
      await work(its);
      stopped = its.signal.aborted;
    });
    say((!stopped && lines[lines.length - 1]) || '');
  };
  return {
    instanceId: INSTANCE,
    run: { ...run, start },
    store: {
      getState: (): RunProgress => ({ busy: run.running(), stopping: useCookingRun.getState().stopping, lines }),
      setState: (progress: Partial<RunProgress>): void => { lines = progress.lines ?? lines; },
    },
  };
}

type Perform = (options: Omit<WorkbenchTask, 'taskName' | 'entry' | 'label'>) => Promise<void>;

/** Nothing happens while another one goes. What `work` throws is shown. */
export async function startCookingRun(task: CookingTask, work: (perform: Perform) => Promise<void>): Promise<void> {
  if (run.running()) return;
  const { taskName, entry, label } = task;
  sayRunning(task);
  await run.start(async ({ perform }) => {
    try {
      await work((options) => perform({ taskName, entry, label: i18n.t(label), ...options }));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      say(message);
      notifyToast('error', message);
    }
  });
}

/** A task in which the agent writes the records of the account itself, because what it made and used up is so, whatever comes after. */
export async function startRecordRun(task: CookingTask, params: Record<string, unknown> = {}): Promise<void> {
  if (!cookingRunAvailable()) return;
  await startCookingRun(task, (perform) => perform({
    params,
    writesRecords: true,
    onSuccess: async () => sayDone(task),
    onError: (message, aborted) => say(aborted ? '' : message),
  }));
}
