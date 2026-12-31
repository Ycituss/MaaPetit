import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ProjectInterface } from '@/types/interface';
import { EXPLORATION_INSTANCE_ID } from '@/types/exploration';

type MockInstanceState = { isRunning: boolean };
type MockBackendStates = { instances: Record<string, MockInstanceState> } | null;

const mocks = vi.hoisted(() => ({
  isTauri: true,
  dailyReserved: false,
  backendStates: { instances: {} } as MockBackendStates,
  connectResult: {
    config: { type: 'Win32', handle: 202 },
    deviceName: '星布谷地',
    targetType: 'window' as const,
  } as unknown,
  waitCtrlResult: 'succeeded' as 'succeeded' | 'failed',
  waitResResult: 'succeeded' as 'succeeded' | 'failed',
  waitTaskBehavior: null as
    | null
    | ((taskId: number, options?: { signal?: AbortSignal }) => Promise<'succeeded' | 'failed'>),
  toastError: vi.fn(),
  releaseExploration: vi.fn(),
  reserveDailyWindow: vi.fn(),
  stopInstanceTasks: vi.fn(),
  startGlobalCallbackListener: vi.fn(),
  connectPreferredController: vi.fn(),
  waitForCtrlResult: vi.fn(),
  waitForResResult: vi.fn(),
  waitForTaskResult: vi.fn(),
  obsyc: {
    init: vi.fn(),
    isWorkstationLocked: vi.fn(),
    getAllStates: vi.fn(),
    createInstance: vi.fn(),
    beginManual: vi.fn(),
    destroyInstance: vi.fn(),
    connectController: vi.fn(),
    loadResource: vi.fn(),
    startTasks: vi.fn(),
  },
}));

vi.mock('sonner', () => ({
  toast: {
    error: (...args: unknown[]) => mocks.toastError(...args),
  },
}));

vi.mock('@/utils/paths', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/utils/paths')>();
  return {
    ...actual,
    isTauri: () => mocks.isTauri,
  };
});

vi.mock('../src/services/explorationService', () => ({
  dailyWindowReserved: () => mocks.dailyReserved,
  reserveDailyWindow: (...args: unknown[]) => mocks.reserveDailyWindow(...args),
}));

vi.mock('../src/services/taskStopService', () => ({
  stopInstanceTasks: (...args: unknown[]) => mocks.stopInstanceTasks(...args),
}));

vi.mock('../src/services/obsycService', () => ({
  obsycService: mocks.obsyc,
}));

vi.mock('@/services/controller', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/services/controller')>();
  return {
    ...actual,
    connectPreferredController: (...args: unknown[]) => mocks.connectPreferredController(...args),
  };
});

vi.mock('@/services/callbackCache', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/services/callbackCache')>();
  return {
    ...actual,
    startGlobalCallbackListener: () => mocks.startGlobalCallbackListener(),
    waitForCtrlResult: (...args: unknown[]) => mocks.waitForCtrlResult(...args),
    waitForResResult: (...args: unknown[]) => mocks.waitForResResult(...args),
    waitForTaskResult: (...args: unknown[]) => mocks.waitForTaskResult(...args),
  };
});

import { useAppStore } from '@/stores/appStore';
import {
  MINIMAP_NAV_INSTANCE_ID,
  minimapNavBusy,
  startMinimapNavigation,
  stopMinimapNavigation,
} from '@/services/minimapNavService';

function makeInterface(): ProjectInterface {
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
    ],
    resource: [{ name: 'default', label: 'Default', path: ['./resource'] }],
    agent: { child_exec: './python/python.exe', child_args: ['-u', './agent/main.py'] },
    global_option: ['PlayerPositionCalibration'],
    option: {
      PlayerPositionCalibration: {
        type: 'select',
        default_case: 'ImageRecognition',
        cases: [
          {
            name: 'ImageRecognition',
            pipeline_override: {
              Obsyc_PlayerPositionCalibration: {
                custom_action_param: { mode: 'image_recognition' },
              },
            },
          },
          {
            name: 'AxisIntersection',
            pipeline_override: {
              Obsyc_PlayerPositionCalibration: {
                custom_action_param: { mode: 'axis_intersection' },
              },
            },
          },
        ],
      },
    },
    task: [{ name: 'minimap_goto', label: '小地图定点寻路测试', entry: 'Obsyc_MinimapGoto' }],
  } as unknown as ProjectInterface;
}

function defaultReserveBehavior() {
  return async () => {
    mocks.dailyReserved = true;
    if (mocks.backendStates?.instances[EXPLORATION_INSTANCE_ID]) {
      mocks.backendStates.instances[EXPLORATION_INSTANCE_ID] = { isRunning: false };
    }
    return () => {
      mocks.dailyReserved = false;
      mocks.releaseExploration();
    };
  };
}

const initialStoreState = useAppStore.getState();

beforeEach(() => {
  vi.clearAllMocks();
  mocks.isTauri = true;
  mocks.dailyReserved = false;
  mocks.backendStates = { instances: {} };
  mocks.connectResult = {
    config: { type: 'Win32', handle: 202 },
    deviceName: '星布谷地',
    targetType: 'window',
  };
  mocks.waitCtrlResult = 'succeeded';
  mocks.waitResResult = 'succeeded';
  mocks.waitTaskBehavior = null;

  mocks.obsyc.init.mockResolvedValue('5.0.0');
  mocks.obsyc.isWorkstationLocked.mockResolvedValue(false);
  mocks.obsyc.getAllStates.mockImplementation(async () => mocks.backendStates);
  mocks.obsyc.createInstance.mockResolvedValue(undefined);
  mocks.obsyc.beginManual.mockResolvedValue('nav-run');
  mocks.obsyc.destroyInstance.mockResolvedValue(undefined);
  mocks.obsyc.connectController.mockResolvedValue(11);
  mocks.obsyc.loadResource.mockResolvedValue([21]);
  mocks.obsyc.startTasks.mockResolvedValue([31]);
  mocks.stopInstanceTasks.mockResolvedValue(true);
  mocks.startGlobalCallbackListener.mockResolvedValue(undefined);
  mocks.reserveDailyWindow.mockImplementation(defaultReserveBehavior());
  mocks.connectPreferredController.mockImplementation(async () => mocks.connectResult);
  mocks.waitForCtrlResult.mockImplementation(async () => mocks.waitCtrlResult);
  mocks.waitForResResult.mockImplementation(async () => mocks.waitResResult);
  mocks.waitForTaskResult.mockImplementation(
    async (taskId: number, options?: { signal?: AbortSignal }) => {
      if (mocks.waitTaskBehavior) return mocks.waitTaskBehavior(taskId, options);
      return 'succeeded';
    },
  );

  useAppStore.setState({
    obsycInitialized: true,
    obsycVersion: '5.0.0',
    language: 'zh-CN',
    basePath: 'C:/Obsyc',
    tcpCompatMode: false,
    hdrCaptureMode: 'off',
    hdrBrightness: 0,
    projectInterface: makeInterface(),
    interfaceTranslations: {},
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
    globalOptionValues: {
      PlayerPositionCalibration: { type: 'select', caseName: 'ImageRecognition' },
    },
  });
});

afterEach(() => {
  useAppStore.setState(initialStoreState, true);
  vi.unstubAllGlobals();
});

describe('minimapNavService daily window reservation & concurrency guards', () => {
  it('pauses running Resident Assist via reserveDailyWindow, executes nav, and releases on completion', async () => {
    const order: string[] = [];
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.reserveDailyWindow.mockImplementation(async () => {
      order.push('reserve');
      mocks.dailyReserved = true;
      mocks.backendStates = {
        instances: {
          [EXPLORATION_INSTANCE_ID]: { isRunning: false },
        },
      };
      return () => {
        order.push('release');
        mocks.dailyReserved = false;
        mocks.releaseExploration();
      };
    });
    mocks.obsyc.createInstance.mockImplementation(async () => {
      order.push('createInstance');
    });
    mocks.obsyc.startTasks.mockImplementation(async () => {
      order.push('startTasks');
      return [31];
    });
    mocks.stopInstanceTasks.mockImplementation(async () => {
      order.push('stopInstanceTasks');
      return true;
    });
    mocks.obsyc.destroyInstance.mockImplementation(async () => {
      order.push('destroyInstance');
    });

    await startMinimapNavigation();

    expect(mocks.reserveDailyWindow).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.createInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.startTasks.mock.calls[0][0]).toBe(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.obsyc.startTasks.mock.calls[0][1][0]).toMatchObject({
      entry: 'Obsyc_MinimapGoto',
      task_name: 'minimap_goto',
      selected_task_id: MINIMAP_NAV_INSTANCE_ID,
    });
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      MINIMAP_NAV_INSTANCE_ID,
      'nav-run',
      'collect',
    );
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(minimapNavBusy()).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(order).toEqual([
      'reserve',
      'createInstance',
      'startTasks',
      'stopInstanceTasks',
      'destroyInstance',
      'release',
    ]);
  });

  it('releases the Resident Assist reservation when nav fails before launch (no game window)', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.connectResult = null;

    await startMinimapNavigation();

    expect(mocks.reserveDailyWindow).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.createInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.obsyc.beginManual).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).toHaveBeenCalledWith('未找到运行中的游戏窗口，请先启动《星布谷地》。');
  });

  it('releases the Resident Assist reservation and cleans up when nav fails after beginManual or during execution', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.waitResResult = 'failed';

    await startMinimapNavigation();

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      MINIMAP_NAV_INSTANCE_ID,
      'nav-run',
      'preparationFailed',
    );
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).toHaveBeenCalledWith('定点寻路资源加载失败。');

    // Also verify runtime failure during task wait releases the reservation
    vi.clearAllMocks();
    mocks.waitResResult = 'succeeded';
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.waitTaskBehavior = async () => {
      throw new Error('navigation runtime crash');
    };

    await startMinimapNavigation();

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      MINIMAP_NAV_INSTANCE_ID,
      'nav-run',
      'stop',
    );
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).toHaveBeenCalledWith('navigation runtime crash');
  });

  it('releases the reservation silently when cancelled while awaiting reserveDailyWindow', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    let finishReserve!: () => void;
    mocks.reserveDailyWindow.mockImplementation(
      () =>
        new Promise<() => void>((resolve) => {
          mocks.dailyReserved = true;
          finishReserve = () => {
            mocks.backendStates = {
              instances: {
                [EXPLORATION_INSTANCE_ID]: { isRunning: false },
              },
            };
            resolve(() => {
              mocks.dailyReserved = false;
              mocks.releaseExploration();
            });
          };
        }),
    );

    const runPromise = startMinimapNavigation();
    await vi.waitFor(() => expect(finishReserve).toBeTypeOf('function'));
    expect(minimapNavBusy()).toBe(true);

    stopMinimapNavigation();
    finishReserve();
    await runPromise;

    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(minimapNavBusy()).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('refuses to run without pausing Resident Assist when a non-assist backend flow is running alone', async () => {
    mocks.backendStates = {
      instances: {
        'obsyc-star-visit': { isRunning: true },
      },
    };

    await startMinimapNavigation();

    expect(mocks.reserveDailyWindow).not.toHaveBeenCalled();
    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('refuses to run without pausing Resident Assist when a non-assist flow runs alongside Resident Assist', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
        'user-inst-1': { isRunning: true },
      },
    };

    await startMinimapNavigation();

    expect(mocks.reserveDailyWindow).not.toHaveBeenCalled();
    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).not.toHaveBeenCalled();
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('refuses to run immediately when a store instance is running or daily window is already reserved', async () => {
    useAppStore.setState({
      instances: [
        {
          id: 'user-inst-1',
          name: '钓鱼',
          isRunning: true,
          controllerName: 'petit_windows',
          selectedTasks: [],
        } as never,
      ],
    });

    await startMinimapNavigation();
    expect(mocks.reserveDailyWindow).not.toHaveBeenCalled();
    expect(mocks.obsyc.getAllStates).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.toastError).not.toHaveBeenCalled();

    useAppStore.setState({
      instances: [
        {
          id: 'user-inst-1',
          name: '钓鱼',
          isRunning: false,
          controllerName: 'petit_windows',
          selectedTasks: [],
        } as never,
      ],
    });
    mocks.dailyReserved = true;

    await startMinimapNavigation();
    expect(mocks.reserveDailyWindow).not.toHaveBeenCalled();
    expect(mocks.obsyc.getAllStates).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('aborts and releases reservation if another backend flow starts while awaiting reserveDailyWindow', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    let finishReserve!: () => void;
    mocks.reserveDailyWindow.mockImplementation(
      () =>
        new Promise<() => void>((resolve) => {
          mocks.dailyReserved = true;
          finishReserve = () => {
            // Resident Assist stopped, while another flow (e.g. fishing / star visit) started concurrently.
            mocks.backendStates = {
              instances: {
                [EXPLORATION_INSTANCE_ID]: { isRunning: false },
                'user-inst-1': { isRunning: true },
              },
            };
            resolve(() => {
              mocks.dailyReserved = false;
              mocks.releaseExploration();
            });
          };
        }),
    );

    const runPromise = startMinimapNavigation();
    await vi.waitFor(() => expect(finishReserve).toBeTypeOf('function'));
    finishReserve();
    await runPromise;

    expect(mocks.reserveDailyWindow).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.getAllStates).toHaveBeenCalledTimes(2);
    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.obsyc.beginManual).not.toHaveBeenCalled();
    expect(mocks.obsyc.startTasks).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('aborts and releases reservation if a store instance or obsycStarting becomes busy during reserveDailyWindow', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.reserveDailyWindow.mockImplementation(async () => {
      mocks.dailyReserved = true;
      mocks.backendStates = { instances: {} };
      useAppStore.setState({
        instances: [
          {
            id: 'user-inst-1',
            name: '伐木',
            isRunning: true,
            controllerName: 'petit_windows',
            selectedTasks: [],
          } as never,
        ],
      });
      return () => {
        mocks.dailyReserved = false;
        mocks.releaseExploration();
      };
    });

    await startMinimapNavigation();

    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();

    // Also test document.documentElement.dataset.obsycStarting === 'yes'
    vi.clearAllMocks();
    useAppStore.setState({
      instances: [
        {
          id: 'user-inst-1',
          name: '伐木',
          isRunning: false,
          controllerName: 'petit_windows',
          selectedTasks: [],
        } as never,
      ],
    });
    vi.stubGlobal('document', {
      documentElement: { dataset: { obsycStarting: 'yes' } },
    });
    mocks.reserveDailyWindow.mockImplementation(defaultReserveBehavior());

    await startMinimapNavigation();

    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('re-reads fresh store state after obsycService.init so updated obsycVersion and globalOptionValues are sent', async () => {
    useAppStore.setState({
      obsycInitialized: false,
      obsycVersion: '',
      globalOptionValues: {
        PlayerPositionCalibration: { type: 'select', caseName: 'ImageRecognition' },
      },
    });
    mocks.obsyc.init.mockImplementation(async () => {
      useAppStore.setState({
        obsycInitialized: true,
        obsycVersion: '5.1.2',
        globalOptionValues: {
          PlayerPositionCalibration: { type: 'select', caseName: 'AxisIntersection' },
        },
      });
      return '5.1.2';
    });

    await startMinimapNavigation();

    expect(mocks.obsyc.init).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);
    const [, tasks, , , , envs] = mocks.obsyc.startTasks.mock.calls[0];
    expect(envs).toMatchObject({ PI_CLIENT_OBSYCFW_VERSION: 'v5.1.2' });
    expect(tasks[0].pipeline_override).toContain('axis_intersection');
  });

  it('cancels cleanly during controller discovery and during active navigation without leaking reservation', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    let finishConnect!: () => void;
    mocks.connectPreferredController.mockImplementation(
      () =>
        new Promise((resolve) => {
          finishConnect = () => resolve(mocks.connectResult);
        }),
    );

    const earlyAbort = startMinimapNavigation();
    await vi.waitFor(() => expect(finishConnect).toBeTypeOf('function'));
    stopMinimapNavigation();
    finishConnect();
    await earlyAbort;

    expect(mocks.obsyc.beginManual).not.toHaveBeenCalled();
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();

    // Now cancel while navigation task is actively running
    vi.clearAllMocks();
    mocks.connectPreferredController.mockImplementation(async () => mocks.connectResult);
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.waitTaskBehavior = (_taskId, options) =>
      new Promise((_resolve, reject) => {
        options?.signal?.addEventListener('abort', () => reject(new Error('aborted')), {
          once: true,
        });
      });

    const activeRun = startMinimapNavigation();
    await vi.waitFor(() => expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1));
    stopMinimapNavigation();
    await activeRun;

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      MINIMAP_NAV_INSTANCE_ID,
      'nav-run',
      'stop',
    );
    expect(mocks.obsyc.destroyInstance).toHaveBeenCalledWith(MINIMAP_NAV_INSTANCE_ID);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(mocks.dailyReserved).toBe(false);
    expect(minimapNavBusy()).toBe(false);
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('surfaces error and clears busy state if reserveDailyWindow rejects', async () => {
    mocks.backendStates = {
      instances: {
        [EXPLORATION_INSTANCE_ID]: { isRunning: true },
      },
    };
    mocks.reserveDailyWindow.mockRejectedValue(new Error('常驻辅助停止超时'));

    await startMinimapNavigation();

    expect(mocks.obsyc.createInstance).not.toHaveBeenCalled();
    expect(mocks.releaseExploration).not.toHaveBeenCalled();
    expect(mocks.dailyReserved).toBe(false);
    expect(minimapNavBusy()).toBe(false);
    expect(mocks.toastError).toHaveBeenCalledWith('常驻辅助停止超时');
  });

  it('deduplicates concurrent startMinimapNavigation calls while a session is in flight', async () => {
    let finishTask!: (result: 'succeeded' | 'failed') => void;
    mocks.waitTaskBehavior = () =>
      new Promise<'succeeded' | 'failed'>((resolve) => {
        finishTask = resolve;
      });

    const first = startMinimapNavigation();
    const second = startMinimapNavigation();
    expect(second).toBe(first);
    expect(minimapNavBusy()).toBe(true);

    await vi.waitFor(() => expect(finishTask).toBeTypeOf('function'));
    finishTask('succeeded');
    await first;

    expect(mocks.reserveDailyWindow).toHaveBeenCalledTimes(1);
    expect(mocks.obsyc.startTasks).toHaveBeenCalledTimes(1);
    expect(mocks.releaseExploration).toHaveBeenCalledTimes(1);
    expect(minimapNavBusy()).toBe(false);
  });
});
