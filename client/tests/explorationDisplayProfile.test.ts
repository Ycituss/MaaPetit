import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ProjectInterface } from '../src/types/interface';

const mocks = vi.hoisted(() => ({
  getAllStates: vi.fn<() => Promise<{ instances: Record<string, { isRunning: boolean }> } | null>>(
    async () => ({ instances: {} }),
  ),
  init: vi.fn<() => Promise<string>>(async () => '5.2.0'),
  createInstance: vi.fn(async () => undefined),
  destroyInstance: vi.fn(async () => undefined),
  beginManual: vi.fn(async () => 'assist-run'),
  connectController: vi.fn(async () => 11),
  loadResource: vi.fn(async () => [21]),
  startTasks: vi.fn(async () => [42]),
  captureFrameSize: vi.fn<() => Promise<{ width: number; height: number } | null>>(async () => ({
    width: 3440,
    height: 1440,
  })),
  stopInstanceTasks: vi.fn(async () => true),
}));

vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: mocks.getAllStates,
    init: mocks.init,
    createInstance: mocks.createInstance,
    destroyInstance: mocks.destroyInstance,
    beginManual: mocks.beginManual,
    connectController: mocks.connectController,
    loadResource: mocks.loadResource,
    startTasks: mocks.startTasks,
    captureFrameSize: mocks.captureFrameSize,
  },
}));

vi.mock('../src/services/taskStopService', () => ({
  stopInstanceTasks: mocks.stopInstanceTasks,
}));

vi.mock('@/services/callbackCache', () => ({
  startGlobalCallbackListener: vi.fn(async () => undefined),
  waitForCtrlResult: vi.fn(async () => 'succeeded'),
  waitForResResult: vi.fn(async () => 'succeeded'),
}));

vi.mock('@/services/controller', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/services/controller')>();
  return {
    ...actual,
    connectPreferredController: vi.fn(async () => ({
      config: { type: 'Win32', handle: 101 },
      deviceName: '星布谷地',
      targetType: 'window' as const,
    })),
    requiresUnlockedWorkstation: () => false,
  };
});

vi.mock('@/utils/paths', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/utils/paths')>();
  return {
    ...actual,
    isTauri: () => true,
  };
});

vi.mock('@/utils/logger', () => {
  const stub = () => ({ info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() });
  return {
    loggers: { task: stub(), app: stub(), agent: stub(), config: stub() },
    createLogger: () => stub(),
  };
});

vi.mock('sonner', () => ({
  toast: { error: vi.fn(), info: vi.fn(), warning: vi.fn(), success: vi.fn() },
}));

import { useAppStore } from '../src/stores/appStore';
import {
  initializeExploration,
  monitorExploration,
  queueWindowWork,
  setExplorationEnabled,
  useExplorationStore,
} from '../src/services/explorationService';
import { EXPLORATION_INSTANCE_ID } from '../src/types/exploration';

function makeInterface(): ProjectInterface {
  return {
    interface_version: 2,
    name: 'Obsyc',
    version: '0.3.0-beta.4',
    controller: [
      {
        name: 'petit_windows',
        label: 'Windows',
        type: 'Win32',
        win32: { class_regex: '^UnityWndClass$', window_regex: '^星布谷地$' },
      },
    ],
    resource: [{ name: 'default', label: 'Default', path: ['./resource'] }],
    agent: { child_exec: './python/python.exe', child_args: ['-u', './agent/main.py'] },
    global_option: ['GameDisplayProfile', 'FocusLostBehavior'],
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
      FocusLostBehavior: {
        type: 'select',
        label: '切出游戏',
        default_case: 'Pause',
        cases: [
          {
            name: 'Pause',
            label: '暂停',
            pipeline_override: {
              Obsyc_FocusLost: { custom_action_param: { mode: 'pause' } },
            },
          },
          {
            name: 'Return',
            label: '切回',
            pipeline_override: {
              Obsyc_FocusLost: { custom_action_param: { mode: 'return' } },
            },
          },
        ],
      },
      AssistDialogue: {
        type: 'switch',
        label: '自动过对话',
        cases: [
          {
            name: 'Yes',
            label: '开',
            pipeline_override: {
              Obsyc_Exploration: { custom_action_param: { dialogue: true } },
            },
          },
          {
            name: 'No',
            label: '关',
            pipeline_override: {
              Obsyc_Exploration: { custom_action_param: { dialogue: false } },
            },
          },
        ],
      },
    },
    task: [],
  } as unknown as ProjectInterface;
}

describe('explorationService post-sync display profile handling', () => {
  let stopMonitor: (() => void) | undefined;

  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers();
    vi.stubGlobal('window', {
      setInterval: globalThis.setInterval.bind(globalThis),
      clearInterval: globalThis.clearInterval.bind(globalThis),
    });

    mocks.getAllStates.mockResolvedValue({
      instances: { [EXPLORATION_INSTANCE_ID]: { isRunning: true } },
    });
    mocks.init.mockImplementation(async () => {
      useAppStore.getState().setObsycInitialized(true, '5.2.0');
      return '5.2.0';
    });
    mocks.createInstance.mockResolvedValue(undefined);
    mocks.destroyInstance.mockResolvedValue(undefined);
    mocks.beginManual.mockResolvedValue('assist-run');
    mocks.connectController.mockResolvedValue(11);
    mocks.loadResource.mockResolvedValue([21]);
    mocks.startTasks.mockResolvedValue([42]);
    mocks.captureFrameSize.mockResolvedValue({ width: 3440, height: 1440 });
    mocks.stopInstanceTasks.mockResolvedValue(true);

    useAppStore.setState({
      backendOS: 'windows',
      obsycInitialized: false,
      obsycVersion: null,
      basePath: 'C:/Obsyc',
      language: 'zh-CN',
      interfaceTranslations: {},
      tcpCompatMode: false,
      lockedSecrets: [],
      projectInterface: makeInterface(),
      instances: [
        {
          id: 'user-inst-1',
          name: '日常',
          isRunning: false,
          controllerName: 'petit_windows',
          selectedTasks: [],
        } as never,
      ],
      activeInstanceId: 'user-inst-1',
      selectedController: { 'user-inst-1': 'petit_windows' },
      explorationSettings: { AssistDialogue: true } as never,
      globalOptionValues: {
        GameDisplayProfile: { type: 'select', caseName: 'Windowed16x9' },
        FocusLostBehavior: { type: 'select', caseName: 'Pause' },
      },
    });
  });

  afterEach(async () => {
    stopMonitor?.();
    stopMonitor = undefined;
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it.each([
    { width: 3440, height: 1440, expectedProfile: 'Ultrawide' },
    { width: 1920, height: 1200, expectedProfile: 'Fullscreen16x10' },
  ])(
    'applies post-sync $expectedProfile to pipeline_override and tracked signature without immediate restart',
    async ({ width, height, expectedProfile }) => {
      mocks.captureFrameSize.mockResolvedValue({ width, height });

      initializeExploration(true);
      await queueWindowWork(async () => {});

      expect(useExplorationStore.getState().status).toBe('running');
      expect(useAppStore.getState().globalOptionValues.GameDisplayProfile).toEqual({
        type: 'select',
        caseName: expectedProfile,
      });
      expect(mocks.startTasks).toHaveBeenCalledTimes(1);

      const [, tasks, , , , envs] = mocks.startTasks.mock.calls[0] as unknown as [
        string,
        Array<{ pipeline_override: string }>,
        unknown,
        string,
        boolean,
        Record<string, string>,
      ];
      const overrides = JSON.parse(tasks[0].pipeline_override) as Record<string, unknown>[];
      expect(overrides).toContainEqual({
        Obsyc_DisplayProfile: { custom_action_param: { profile: expectedProfile } },
      });
      expect(tasks[0].pipeline_override).not.toContain('Windowed16x9');
      expect(envs.PI_CLIENT_OBSYCFW_VERSION).toBe('v5.2.0');

      // The 1-second monitor watcher must match the post-sync signature and stay running without restarting.
      stopMonitor = monitorExploration();
      await vi.advanceTimersByTimeAsync(1000);
      await queueWindowWork(async () => {});

      expect(mocks.stopInstanceTasks).not.toHaveBeenCalled();
      expect(mocks.startTasks).toHaveBeenCalledTimes(1);
      expect(useExplorationStore.getState().status).toBe('running');
    },
  );

  it('tracks newly detected display profile when GameDisplayProfile was initially unset', async () => {
    useAppStore.setState({ globalOptionValues: {} });
    mocks.captureFrameSize.mockResolvedValue({ width: 3440, height: 1440 });

    initializeExploration(true);
    await queueWindowWork(async () => {});

    expect(mocks.startTasks).toHaveBeenCalledTimes(1);
    const [, tasks] = mocks.startTasks.mock.calls[0] as unknown as [
      string,
      Array<{ pipeline_override: string }>,
    ];
    expect(JSON.parse(tasks[0].pipeline_override)).toContainEqual({
      Obsyc_DisplayProfile: { custom_action_param: { profile: 'Ultrawide' } },
    });

    stopMonitor = monitorExploration();
    await vi.advanceTimersByTimeAsync(1000);
    await queueWindowWork(async () => {});

    expect(mocks.stopInstanceTasks).not.toHaveBeenCalled();
    expect(mocks.startTasks).toHaveBeenCalledTimes(1);
  });

  it('still restarts cleanly on a real post-start global option change and stabilizes afterwards', async () => {
    mocks.captureFrameSize.mockResolvedValue({ width: 3440, height: 1440 });

    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(mocks.startTasks).toHaveBeenCalledTimes(1);

    stopMonitor = monitorExploration();
    await vi.advanceTimersByTimeAsync(1000);
    await queueWindowWork(async () => {});
    expect(mocks.stopInstanceTasks).not.toHaveBeenCalled();
    expect(mocks.startTasks).toHaveBeenCalledTimes(1);

    // Real user config change must still trigger a restart with the updated option + Ultrawide profile.
    useAppStore.getState().setGlobalOptionValue('FocusLostBehavior', {
      type: 'select',
      caseName: 'Return',
    });
    await vi.advanceTimersByTimeAsync(1000);
    await queueWindowWork(async () => {});

    expect(mocks.stopInstanceTasks).toHaveBeenCalledTimes(1);
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      EXPLORATION_INSTANCE_ID,
      'assist-run',
      'explorationRestart',
    );
    expect(mocks.startTasks).toHaveBeenCalledTimes(2);
    const [, secondTasks] = mocks.startTasks.mock.calls[1] as unknown as [
      string,
      Array<{ pipeline_override: string }>,
    ];
    const secondOverrides = JSON.parse(secondTasks[0].pipeline_override) as Record<string, unknown>[];
    expect(secondOverrides).toContainEqual({
      Obsyc_DisplayProfile: { custom_action_param: { profile: 'Ultrawide' } },
    });
    expect(secondOverrides).toContainEqual({
      Obsyc_FocusLost: { custom_action_param: { mode: 'return' } },
    });

    // Next watcher pass stays stable with no additional restart.
    await vi.advanceTimersByTimeAsync(1000);
    await queueWindowWork(async () => {});
    expect(mocks.stopInstanceTasks).toHaveBeenCalledTimes(1);
    expect(mocks.startTasks).toHaveBeenCalledTimes(2);
  });
});
