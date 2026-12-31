import { afterEach, expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { apiPost } from '@/utils/backendApi';
import { isTauri } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import { obsycService } from '../src/services/obsycService';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@/utils/backendApi', () => ({ apiPost: vi.fn() }));
vi.mock('@/utils/paths', () => ({ isTauri: vi.fn() }));
vi.mock('@/services/wsService', () => ({}));
vi.mock('@/stores/appStore', () => ({ useAppStore: {} }));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

it.each(['desktop', 'web'])('submits private queue payloads without logging them on %s', async (host) => {
  vi.stubGlobal('document', { documentElement: { dataset: {} } });
  vi.spyOn(obsycService, 'getAllStates').mockResolvedValue({
    instances: {},
  } as Awaited<ReturnType<typeof obsycService.getAllStates>>);
  const logs = vi.fn();
  for (const level of ['debug', 'info', 'warn', 'error'] as const) {
    vi.spyOn(loggers.obsyc, level).mockImplementation(logs);
  }
  const desktop = host === 'desktop';
  vi.mocked(isTauri).mockReturnValue(desktop);
  const ids = [1, 2, 3, 4];
  if (desktop) vi.mocked(invoke).mockResolvedValueOnce(ids).mockResolvedValueOnce(5);
  else vi.mocked(apiPost).mockResolvedValueOnce({ taskIds: ids }).mockResolvedValueOnce({ taskIds: [5] });

  const tasks = [
    { entry: 'MXU_NOTIFY', pipeline_override: '{"title":"private-title","body":"private-body"}' },
    { entry: 'MXU_WEBHOOK', pipeline_override: '{"url":"https://example.invalid/private-url"}' },
    { entry: 'MXU_LAUNCH', pipeline_override: '{"args":"private-args"}' },
    { entry: 'Normal', pipeline_override: '{"count":12,"arg":"private-password"}' },
  ];
  const original = structuredClone(tasks);
  const submitted = await obsycService.startTasks(
    'test', tasks, undefined, undefined, undefined, undefined, undefined, ['private-password'],
  );
  expect(submitted).toEqual(ids);
  expect(await obsycService.runTask('test', 'run', tasks[0].entry, tasks[0].pipeline_override)).toBe(5);

  const submit = desktop ? invoke : apiPost;
  expect(submit).toHaveBeenCalledTimes(2);
  expect(submit).toHaveBeenNthCalledWith(1, expect.any(String), expect.objectContaining({ tasks: original }));
  expect(submit).toHaveBeenNthCalledWith(2, expect.any(String), expect.objectContaining(
    desktop ? { task: original[0] } : { tasks: [original[0]] },
  ));
  const lines = logs.mock.calls.map(args => args.join(' ')).join('\n');
  for (const { entry } of tasks) expect(lines).toContain(entry);
  expect(lines).toContain('"count":12');
  expect(lines).not.toContain('private-');
});
