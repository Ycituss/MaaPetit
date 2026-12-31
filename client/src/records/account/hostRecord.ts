/** A record the host keeps and every client shares: when it is read, in which order it is changed, and which answer is shown */
import { watchJournal } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';

interface HostRecordSource<View> {
  /** What the log calls it */
  name: string;
  /** Sent by the host on changes, or null for reports refreshed by the page alone. */
  event: Parameters<typeof watchJournal>[0] | null;
  /** `again`: it was changed somewhere, or a change was not saved. Else a page was opened, or a task has ended */
  read: (again: boolean) => Promise<View>;
  /** Put it on the pages */
  show: (view: View) => void;
  /** It could not be read, and the pages keep what they have. If they do not say so, a record never read looks like an empty one */
  loadFailed: (error: unknown) => void;
}

export interface HostRecord<View> {
  /** Read it again. If the host sends an event, subsequent changes trigger a refresh */
  load: (again?: boolean) => Promise<void>;
  /**
   * Send a change after all those made before it; rejects when it was not saved. Its answer is shown without waiting for
   * `event`, which may come late or not at all to a page in the local network. An answer that is not `current`, because the
   * change was for another account than the pages show, is returned but not shown.
   */
  save: (send: () => Promise<View>, current?: (view: View) => boolean) => Promise<View>;
  /** Ask for something after all changes made before it. The answer is not shown */
  ask: (question: () => Promise<View>) => Promise<View>;
}

/**
 * Only the host knows in which order it carried out two requests that overlap. So changes are sent one at a time, a read
 * waits for them, and of several answers the one to the latest request counts.
 *
 * While a change is on its way no answer is shown: a page may show the change already, and an answer without it would
 * take it back.
 */
export function createHostRecord<View>({ name, event, read, show, loadFailed }: HostRecordSource<View>): HostRecord<View> {
  let unwatch: (() => void) | null = null;
  let requests = 0;
  let newest: { request: number; view: View; shown: boolean } | null = null;
  let unsaved = 0;
  let queue: Promise<unknown> = Promise.resolve();

  const showNewest = () => {
    if (!newest || newest.shown || unsaved > 0) return;
    newest.shown = true;
    show(newest.view);
  };
  const receive = (request: number, view: View) => {
    if (newest && request < newest.request) return;
    newest = { request, view, shown: false };
    showNewest();
  };

  const ask = async (question: () => Promise<View>) => {
    while (unsaved > 0) await queue;
    return question();
  };

  const load = async (again = false) => {
    if (event !== null) unwatch ??= watchJournal(event, () => void load(true));
    while (unsaved > 0) await queue;
    const request = ++requests;
    try {
      receive(request, await read(again));
    } catch (error) {
      loggers.app.warn(`读取${name}失败:`, error);
      // Whatever was asked for since decides what the pages say
      if (request === requests) loadFailed(error);
    }
  };

  const save = (send: () => Promise<View>, current: (view: View) => boolean = () => true) => {
    unsaved += 1;
    const saved = queue.then(async () => {
      const request = ++requests;
      const view = await send();
      if (current(view)) receive(request, view);
      return view;
    }).finally(() => {
      unsaved -= 1;
      showNewest();
    });
    queue = saved.catch(() => undefined);
    return saved;
  };

  return { load, save, ask };
}
