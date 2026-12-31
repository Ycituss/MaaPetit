/** When the task runner names the run to a page that has to remember it beyond a reload. */
import { beforeEach, expect, it, vi } from 'vitest';

const host = vi.hoisted(() => ({ gameOpen: true, calls: [] as string[], cleanup: [] as (string | undefined)[] }));
const note = (call: string) => { host.calls.push(call); };

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('@/services/controller', () => ({
  resolvePreferredController: () => ({ name: 'pc', type: 'Win32' }),
  requiresUnlockedWorkstation: () => false,
  connectPreferredController: async () => (host.gameOpen ? { config: {}, deviceName: 'game', targetType: 'window' } : null),
}));
vi.mock('@/tasks/pipelineOverride', () => ({ generateTaskPipelineOverride: () => '[]' }));
vi.mock('@/services/callbackCache', () => ({
  startGlobalCallbackListener: async () => undefined,
  waitForCtrlResult: async () => 'succeeded',
  waitForResResult: async () => 'succeeded',
  waitForTaskResult: async () => 'succeeded',
}));
vi.mock('../src/services/displayProfileService', () => ({ syncDisplayProfile: async () => undefined }));
vi.mock('../src/services/explorationService', () => ({ dailyWindowReserved: () => false, reserveDailyWindow: async () => () => undefined }));
vi.mock('../src/services/taskStopService', () => ({
  stopInstanceTasks: async (_instance: string, _run: string, cleanup?: string) => { host.cleanup.push(cleanup); return true; },
}));
vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: async () => ({ instances: {} }),
    init: async () => undefined,
    createInstance: async () => undefined,
    beginManual: async () => { note('reserved'); return 'run-1'; },
    connectController: async () => 1,
    loadResource: async () => [1],
    startTasks: async () => { note('handed over'); return [1]; },
    destroyInstance: async () => undefined,
  },
}));

import { useAppStore } from '@/stores/appStore';
import { runWorkbenchTask } from '@/runs/workbenchTask';

beforeEach(() => {
  Object.assign(host, { gameOpen: true, calls: [], cleanup: [] });
  vi.stubGlobal('window', { setInterval, clearInterval });
  useAppStore.setState({ projectInterface: { controller: [], resource: [{ name: 'game', path: [] }], task: [] } as never });
});

const run = (task: Partial<Parameters<typeof runWorkbenchTask>[0]> = {}) => runWorkbenchTask({
  instanceId: 'craft', taskName: 'craft', label: 'craft', entry: 'Craft', params: {}, signal: new AbortController().signal, allowWeb: true,
  onSubmit: (id) => note(`${id} is known`),
  onError: (message) => note(message),
  ...task,
});

it('names the run before the host gets the task, so that a page lost while handing it over is no loss', async () => {
  await run();
  expect(host.calls).toEqual(['reserved', 'run-1 is known', 'handed over']);
});

it('names no run when the preparation fails', async () => {
  host.gameOpen = false;
  await run();
  expect(host.calls).toEqual(['请先打开游戏。']);
});

it('hands nothing over that the page could not remember, and gives the run back', async () => {
  await run({ onSubmit: async () => { throw new Error('not saved'); } });
  expect(host).toMatchObject({ calls: ['reserved', 'not saved'], cleanup: ['preparationFailed'] });
});

it('hands nothing over when it was stopped while the page took a note of the run', async () => {
  const stop = new AbortController();
  await run({ signal: stop.signal, onSubmit: async (id) => { note(`${id} is known`); stop.abort(); } });
  expect(host).toMatchObject({ calls: ['reserved', 'run-1 is known', 'craft已停止'], cleanup: ['preparationCancelled'] });
});
