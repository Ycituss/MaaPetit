import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ProjectInterface } from '../src/types/interface';

const mocks = vi.hoisted(() => ({
  isTauri: true,
  dailyReserved: false,
  releaseExploration: vi.fn(),
  releaseWindowHold: vi.fn().mockResolvedValue(undefined),
  callbackListener: null as null | ((message: string, details: Record<string, unknown>, sourceInstanceId?: string) => void),
  unlistenCallback: vi.fn(),
  connectResult: { config: { type: 'Win32', handle: 101 }, deviceName: '星布谷地', targetType: 'window' as const } as unknown,
  waitCtrlResult: 'succeeded' as 'succeeded' | 'failed',
  waitResResult: 'succeeded' as 'succeeded' | 'failed',
  waitTaskBehavior: null as null | ((taskId: number, options?: { signal?: AbortSignal }) => Promise<'succeeded' | 'failed'>),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
  toastInfo: vi.fn(),
  obsyc: {
    init: vi.fn(),
    isWorkstationLocked: vi.fn(),
    getAllStates: vi.fn(),
    createInstance: vi.fn(),
    beginManual: vi.fn(),
    destroyInstance: vi.fn(),
    holdWindow: vi.fn(),
    connectController: vi.fn(),
    loadResource: vi.fn(),
    startTasks: vi.fn(),
    onCallback: vi.fn(),
    diagnoseWin32WindowSearch: vi.fn(),
  },
  stopInstanceTasks: vi.fn(),
  syncDisplayProfile: vi.fn(),
  startGlobalCallbackListener: vi.fn(),
  reserveDailyWindow: vi.fn(),
  connectPreferredController: vi.fn(),
  waitForCtrlResult: vi.fn(),
  waitForResResult: vi.fn(),
  waitForTaskResult: vi.fn(),
}));

vi.mock('sonner', () => ({
  toast: {
    success: (...args: unknown[]) => mocks.toastSuccess(...args),
    error: (...args: unknown[]) => mocks.toastError(...args),
    info: (...args: unknown[]) => mocks.toastInfo(...args),
  },
}));

vi.mock('@/utils/paths', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/utils/paths')>();
  return {
    ...actual,
    isTauri: () => mocks.isTauri,
  };
});

vi.mock('@/services/explorationService', () => ({
  dailyWindowReserved: () => mocks.dailyReserved,
  reserveDailyWindow: (...args: unknown[]) => mocks.reserveDailyWindow(...args),
}));

vi.mock('@/services/displayProfileService', () => ({
  syncDisplayProfile: (...args: unknown[]) => mocks.syncDisplayProfile(...args),
}));

vi.mock('@/services/taskStopService', () => ({
  stopInstanceTasks: (...args: unknown[]) => mocks.stopInstanceTasks(...args),
}));

vi.mock('@/services/controller', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/services/controller')>();
  return {
    ...actual,
    connectPreferredController: (...args: unknown[]) => mocks.connectPreferredController(...args),
  };
});

vi.mock('@/services/callbackCache', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/services/callbackCache')>();
  return {
    ...actual,
    startGlobalCallbackListener: () => mocks.startGlobalCallbackListener(),
    waitForCtrlResult: (...args: unknown[]) => mocks.waitForCtrlResult(...args),
    waitForResResult: (...args: unknown[]) => mocks.waitForResResult(...args),
    waitForTaskResult: (...args: unknown[]) => mocks.waitForTaskResult(...args),
  };
});

vi.mock('@/services/obsycService', () => ({
  obsycService: mocks.obsyc,
}));

import { useAppStore } from '../src/stores/appStore';
import {
  clearStarVisitError,
  getStarVisitAvailability,
  STAR_VISIT_ENTRY,
  STAR_VISIT_INSTANCE_ID,
  STAR_VISIT_TASK_NAME,
  starVisitBusy,
  startOneClickStarVisit,
  stopStarVisit,
  useStarVisitStore,
} from '../src/services/starVisitService';
import { normalizeVisitStarCode } from '@/catalog/starCode';

function makeInterface(includeStarVisit = true): ProjectInterface {
  return {
    interface_version: 2,
    name: 'Obsyc',
    controller: [
      {
        name: 'petit_windows',
        label: 'Windows',
        type: 'Win32',
        win32: { class_regex: '^UnityWndClass$', window_regex: '^星布谷地$' },
      },
      {
        name: 'petit_linux_portal',
        label: 'Linux Portal',
        type: 'Linux',
      },
    ],
    resource: [{ name: 'default', label: 'Default', path: ['./resource'] }],
    agent: { child_exec: './python/python.exe', child_args: ['-u', './agent/main.py'] },
    global_option: ['GameDisplayProfile'],
    option: {
      GameDisplayProfile: {
        type: 'select',
        label: '画面比例',
        default_case: 'Windowed16x9',
        cases: [
          {
            name: 'Windowed16x9',
            label: '16:9 窗口',
            pipeline_override: {
              Obsyc_DisplayProfile: { custom_action_param: { profile: 'Windowed16x9' } },
            },
          },
          {
            name: 'Fullscreen16x10',
            label: '16:10 全屏',
            pipeline_override: {
              Obsyc_DisplayProfile: { custom_action_param: { profile: 'Fullscreen16x10' } },
            },
          },
          {
            name: 'Ultrawide',
            label: '21:9 超宽屏',
            pipeline_override: {
              Obsyc_DisplayProfile: { custom_action_param: { profile: 'Ultrawide' } },
            },
          },
        ],
      },
      StarVisit_Code: {
        type: 'input',
        label: '星空码',
        inputs: [{ name: 'star_code', label: '星空码', password: true, default: '' }],
        pipeline_override: {
          Obsyc_StarVisit: {
            custom_action_param: {
              star_code: '{star_code}',
            },
          },
        },
      },
    },
    task: includeStarVisit
      ? [
          {
            name: 'star_visit',
            label: '星空码拜访',
            entry: 'Obsyc_StarVisit',
            controller: ['petit_windows'],
            option: ['StarVisit_Code'],
          },
        ]
      : [],
  } as unknown as ProjectInterface;
}

beforeEach(() => {
  vi.clearAllMocks();
  mocks.isTauri = true;
  mocks.dailyReserved = false;
  mocks.callbackListener = null;
  mocks.connectResult = {
    config: { type: 'Win32', handle: 101 },
    deviceName: '星布谷地',
    targetType: 'window',
  };
  mocks.waitCtrlResult = 'succeeded';
  mocks.waitResResult = 'succeeded';
  mocks.waitTaskBehavior = null;
  mocks.releaseWindowHold.mockResolvedValue(undefined);
  mocks.obsyc.init.mockResolvedValue('5.0.0');
  mocks.obsyc.isWorkstationLocked.mockResolvedValue(false);
  mocks.obsyc.getAllStates.mockResolvedValue({ instances: {} });
  mocks.obsyc.createInstance.mockResolvedValue(undefined);
  mocks.obsyc.beginManual.mockResolvedValue('visit-run');
  mocks.obsyc.destroyInstance.mockResolvedValue(undefined);
  mocks.obsyc.holdWindow.mockResolvedValue(mocks.releaseWindowHold);
  mocks.obsyc.connectController.mockResolvedValue(11);
  mocks.obsyc.loadResource.mockResolvedValue([21]);
  mocks.obsyc.startTasks.mockResolvedValue([31]);
  mocks.obsyc.diagnoseWin32WindowSearch.mockResolvedValue('controller.noWindowsHint');
  mocks.obsyc.onCallback.mockImplementation(async (cb: typeof mocks.callbackListener) => {
    mocks.callbackListener = cb;
    return mocks.unlistenCallback;
  });
  mocks.stopInstanceTasks.mockResolvedValue(true);
  mocks.syncDisplayProfile.mockResolvedValue(undefined);
  mocks.startGlobalCallbackListener.mockResolvedValue(undefined);
  mocks.reserveDailyWindow.mockImplementation(async () => {
    mocks.dailyReserved = true;
    return () => {
      mocks.dailyReserved = false;
      mocks.releaseExploration();
    };
  });
  mocks.connectPreferredController.mockImplementation(async () => mocks.connectResult);
  mocks.waitForCtrlResult.mockImplementation(async () => mocks.waitCtrlResult);
  mocks.waitForResResult.mockImplementation(async () => mocks.waitResResult);
  mocks.waitForTaskResult.mockImplementation(async (taskId: number, options?: { signal?: AbortSignal }) => {
    if (mocks.waitTaskBehavior) return mocks.waitTaskBehavior(taskId, options);
    return 'succeeded';
  });

  useStarVisitStore.setState({
    phase: 'idle',
    targetCode: null,
    targetLabel: null,
    statusMessage: '',
    lastError: '',
  });
  useAppStore.setState({
    backendOS: 'windows',
    obsycInitialized: true,
    basePath: 'C:/Obsyc',
    projectInterface: makeInterface(true),
    entryToTaskName: { [STAR_VISIT_ENTRY]: '星空码拜访' },
    taskIdToName: {},
    instances: [
      {
        id: 'user-inst-1',
        name: '日常',
        isRunning: false,
        controllerName: 'petit_windows',
        selectedTasks: [
          {
            id: 'saved-star-visit',
            taskName: 'star_visit',
            enabled: false,
            expanded: false,
            optionValues: { StarVisit_Code: { type: 'input', values: { star_code: 'OLD12345' } } },
          },
        ],
      } as never,
    ],
    activeInstanceId: 'user-inst-1',
    selectedController: { 'user-inst-1': 'petit_windows' },
    globalOptionValues: {},
  });
});

describe('starVisitService helpers', () => {
  it('reports exact availability reasons for runtime, platform, resources, and busy states', () => {
    const base = {
      isDesktopRuntime: true,
      backendOS: 'windows',
      projectInterface: makeInterface(true),
      preferredControllerName: 'petit_windows',
      hasRunningInstance: false,
      visitPhase: 'idle' as const,
    };
    expect(getStarVisitAvailability(base)).toEqual({ available: true });
    expect(getStarVisitAvailability({ ...base, isDesktopRuntime: false })).toEqual({
      available: false,
      reason: 'desktop_only',
    });
    expect(getStarVisitAvailability({ ...base, backendOS: 'linux' })).toEqual({
      available: false,
      reason: 'platform_unsupported',
    });
    expect(getStarVisitAvailability({ ...base, backendOS: 'macos' })).toEqual({
      available: false,
      reason: 'platform_unsupported',
    });
    expect(getStarVisitAvailability({ ...base, backendOS: 'darwin' })).toEqual({
      available: false,
      reason: 'platform_unsupported',
    });
    expect(getStarVisitAvailability({ ...base, projectInterface: null })).toEqual({
      available: false,
      reason: 'missing_resources',
    });
    expect(getStarVisitAvailability({ ...base, projectInterface: makeInterface(false) })).toEqual({
      available: false,
      reason: 'platform_unsupported',
    });
    expect(getStarVisitAvailability({ ...base, hasRunningInstance: true })).toEqual({
      available: false,
      reason: 'other_task_running',
    });
    expect(getStarVisitAvailability({ ...base, visitPhase: 'submitting' })).toEqual({
      available: false,
      reason: 'visit_in_progress',
    });
  });
});

describe('startOneClickStarVisit orchestration', () => {
  it.each(['AB12CD34', 'ASIA-AB12CD34'])('submits and redacts %s without modifying saved tasks', async (code) => {
    let observedWaitingPhase = '';
    mocks.waitTaskBehavior = async (taskId) => {
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'waiting_response', content: '星空码拜访：请求已发出，等待对方回应。' } } },
        STAR_VISIT_INSTANCE_ID,
      );
      observedWaitingPhase = useStarVisitStore.getState().phase;
      return 'succeeded';
    };

    const ok = await startOneClickStarVisit(code.toLowerCase(), '星谷旅人');
    expect(ok).toBe(true);
    expect(observedWaitingPhase).toBe('waiting_response');
    expect(starVisitBusy()).toBe(false);

    // Submitted temporary task with exact star_code override and log redaction secret
    expect(mocks.obsyc.createInstance).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID);
    expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);
    const [instId, tasks, , , , , , redactSecrets] = mocks.obsyc.startTasks.mock.calls[0];
    expect(instId).toBe(STAR_VISIT_INSTANCE_ID);
    expect(tasks[0].entry).toBe(STAR_VISIT_ENTRY);
    expect(tasks[0].task_name).toBe(STAR_VISIT_TASK_NAME);
    expect(tasks[0].pipeline_override).toContain(`"star_code":"${code}"`);
    expect(mocks.obsyc.connectController.mock.calls[0][2]).toBe('visit-run');
    expect(mocks.obsyc.loadResource.mock.calls[0][2]).toBe('visit-run');
    expect(mocks.obsyc.startTasks.mock.calls[0][8]).toBe('visit-run');
    expect(redactSecrets).toEqual([code]);

    // Cleanup ran in full
    expect(mocks.unlistenCallback).toHaveBeenCalledTimes(1);
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID, 'visit-run', 'collect');
    expect(mocks.releaseWindowHold).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.toastSuccess).toHaveBeenCalledTimes(1);

    // User's persisted task list & saved star_code option remained completely untouched
    const userInst = useAppStore.getState().instances[0];
    expect(userInst.selectedTasks[0].optionValues.StarVisit_Code).toEqual({
      type: 'input',
      values: { star_code: 'OLD12345' },
    });
    // Global entryToTaskName fallback was not overwritten, while per-taskId mapping was registered
    expect(useAppStore.getState().entryToTaskName[STAR_VISIT_ENTRY]).toBe('星空码拜访');
    expect(useAppStore.getState().taskIdToName[31]).toBeTruthy();
  });

  it('prevents duplicate concurrent visit launches while a visit is in flight', async () => {
    let resolveTask!: (value: 'succeeded' | 'failed') => void;
    mocks.waitTaskBehavior = () => new Promise<'succeeded' | 'failed'>((resolve) => {
      resolveTask = resolve;
    });

    const first = startOneClickStarVisit('AB12CD34', '星球A');
    const second = await startOneClickStarVisit('EF56GH78', '星球B');
    expect(second).toBe(false);
    expect(mocks.toastInfo).toHaveBeenCalledTimes(1);

    await vi.waitFor(() => expect(resolveTask).toBeTypeOf('function'));
    resolveTask('succeeded');
    expect(await first).toBe(true);
    expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);
  });

  it('surfaces the exact rejection reason logged by visit_by_star_code on failure', async () => {
    const rejection = '星空码拜访失败：目标星球人数已满，不重复请求。';
    mocks.waitTaskBehavior = async (taskId) => {
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'failure', content: rejection } } },
        STAR_VISIT_INSTANCE_ID,
      );
      return 'failed';
    };

    const ok = await startOneClickStarVisit('AB12CD34');
    expect(ok).toBe(false);
    expect(useStarVisitStore.getState().lastError).toBe(rejection);
    expect(mocks.toastError).toHaveBeenCalledWith(rejection);
    clearStarVisitError();
    expect(useStarVisitStore.getState().lastError).toBe('');
  });

  it('blocks starting when another task is running and reports missing game window cleanly', async () => {
    useAppStore.setState({
      instances: [{ id: 'user-inst-1', name: '钓鱼', isRunning: true, selectedTasks: [] } as never],
    });
    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();

    useAppStore.setState({
      instances: [{ id: 'user-inst-1', name: '钓鱼', isRunning: false, selectedTasks: [] } as never],
    });
    mocks.connectResult = null;
    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
  });

  it.each([
    '星空码：逐位输入。',
    { kind: 'progress', content: '星空码：键盘输入已核对，准备拜访。' },
    { kind: 'progress', content: '星空码：尝试游戏内粘贴。' },
    { kind: 'unknown', content: 'unrecognized future message' },
    { kind: 'success', content: 'done' },
  ])('never uses a non-failure event as the timeout reason: %j', async entry => {
    const { TaskResultWaitTimeoutError } = await import('../src/services/callbackCache');
    mocks.waitTaskBehavior = async taskId => {
      mocks.callbackListener?.('Node.Action.Starting', {
        task_id: taskId, focus: { 'Node.Action.Starting': entry },
      }, STAR_VISIT_INSTANCE_ID);
      throw new TaskResultWaitTimeoutError(taskId, 135_000);
    };
    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(mocks.toastError).toHaveBeenLastCalledWith((await import('@/i18n')).default.t('aggregator.starVisit.timeout'));
  });

  it('does not treat waiting or foreground progress logs as error reasons on unexpected failure or outer timeout', async () => {
    const { TaskResultWaitTimeoutError } = await import('../src/services/callbackCache');
    const i18n = (await import('@/i18n')).default;

    // 1. Waiting log followed by unexpected failure without a failure log -> failedFallback
    mocks.waitTaskBehavior = async (taskId) => {
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'waiting_response', content: '星空码拜访：请求已发出，等待对方回应。' } } },
        STAR_VISIT_INSTANCE_ID,
      );
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': '游戏已回到前台，任务继续。' } },
        STAR_VISIT_INSTANCE_ID,
      );
      return 'failed';
    };

    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(useStarVisitStore.getState().lastError).toBe(i18n.t('aggregator.starVisit.failedFallback'));
    expect(mocks.toastError).toHaveBeenLastCalledWith(i18n.t('aggregator.starVisit.failedFallback'));

    // 2. Waiting log followed by outer timeout -> timeout fallback
    mocks.waitTaskBehavior = async (taskId) => {
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'waiting_response', content: '星空码拜访：请求已发出，等待对方回应。' } } },
        STAR_VISIT_INSTANCE_ID,
      );
      throw new TaskResultWaitTimeoutError(taskId, 135_000);
    };

    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(useStarVisitStore.getState().lastError).toBe(i18n.t('aggregator.starVisit.timeout'));
    expect(mocks.toastError).toHaveBeenLastCalledWith(i18n.t('aggregator.starVisit.timeout'));

    // 3. Python-side timeout/failure log followed by outer timeout -> surfaces Python log
    const pythonTimeout = '星空码拜访：等待结果超时，未确认到达。请检查游戏提示，不重复请求。';
    mocks.waitTaskBehavior = async (taskId) => {
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'waiting_response', content: '星空码拜访：请求已发出，等待对方回应。' } } },
        STAR_VISIT_INSTANCE_ID,
      );
      mocks.callbackListener?.(
        'Node.Action.Starting',
        { task_id: taskId, focus: { 'Node.Action.Starting': { kind: 'failure', content: pythonTimeout } } },
        STAR_VISIT_INSTANCE_ID,
      );
      throw new TaskResultWaitTimeoutError(taskId, 135_000);
    };

    expect(await startOneClickStarVisit('AB12CD34')).toBe(false);
    expect(useStarVisitStore.getState().lastError).toBe(pythonTimeout);
    expect(mocks.toastError).toHaveBeenLastCalledWith(pythonTimeout);
  });

  it('supports cancelling an in-flight visit cleanly via stopStarVisit', async () => {
    const { TaskResultWaitAbortedError } = await import('../src/services/callbackCache');
    mocks.waitTaskBehavior = (_taskId, options) => new Promise((_resolve, reject) => {
      options?.signal?.addEventListener('abort', () => reject(new TaskResultWaitAbortedError()), { once: true });
    });

    const runPromise = startOneClickStarVisit('AB12CD34', '星谷旅人');
    await vi.waitFor(() => expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1));
    stopStarVisit();
    expect(await runPromise).toBe(false);
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID, 'visit-run', 'stop');
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(STAR_VISIT_INSTANCE_ID);
    expect(mocks.toastInfo).toHaveBeenCalledTimes(1);
  });

  it.each(['Ultrawide', 'Fullscreen16x10'] as const)(
    'uses post-sync %s display profile and post-init obsycVersion instead of stale store snapshot',
    async (detectedProfile) => {
      useAppStore.setState({
        obsycInitialized: false,
        obsycVersion: null,
        globalOptionValues: {
          GameDisplayProfile: { type: 'select', caseName: 'Windowed16x9' },
        },
      });
      mocks.obsyc.init.mockImplementationOnce(async () => {
        useAppStore.getState().setObsycInitialized(true, '5.2.0');
        return '5.2.0';
      });
      mocks.syncDisplayProfile.mockImplementationOnce(async () => {
        useAppStore.getState().setGlobalOptionValue('GameDisplayProfile', {
          type: 'select',
          caseName: detectedProfile,
        });
        return detectedProfile;
      });

      const ok = await startOneClickStarVisit('AB12CD34', '星谷旅人');
      expect(ok).toBe(true);
      expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);

      const [, tasks, , , , envs] = mocks.obsyc.startTasks.mock.calls[0];
      const overrides = JSON.parse(tasks[0].pipeline_override) as Record<string, unknown>[];
      expect(overrides).toContainEqual({
        Obsyc_DisplayProfile: { custom_action_param: { profile: detectedProfile } },
      });
      expect(tasks[0].pipeline_override).not.toContain('Windowed16x9');
      expect(tasks[0].pipeline_override).toContain('"star_code":"AB12CD34"');
      expect(envs.PI_CLIENT_OBSYCFW_VERSION).toBe('v5.2.0');
    },
  );
});
