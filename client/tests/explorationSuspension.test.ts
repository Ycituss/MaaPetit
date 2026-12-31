import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// 常驻辅助的 updateSuspended 状态机只依赖「当前是否被更新暂停」与开关偏好，
// 这里把窗口/后端相关依赖整体挡掉，只保留状态迁移本身可观察。
const mocks = vi.hoisted(() => ({
  canRemindStarOrder: true,
  explorationSettings: { AssistDialogue: true } as Record<string, boolean>,
  setExplorationEnabledPreference: vi.fn(),
  getAllStates: vi.fn<() => Promise<{ instances: Record<string, { isRunning: boolean }> } | null>>(async () => null),
  globalOptionValues: {} as Record<string, { type: 'select'; caseName: string } | { type: 'switch'; value: boolean }>,
  beginManual: vi.fn(async () => 'assist-run'),
  connectController: vi.fn(async () => 1),
  startTasks: vi.fn(async () => [42]),
  stopInstanceTasks: vi.fn(async () => true),
}));

vi.mock('@/stores/appStore', () => ({
  useAppStore: {
    getState: () => ({
      instances: [],
      explorationSettings: mocks.explorationSettings,
      obsycInitialized: true,
      projectInterface: { controller: [], resource: [{ name: 'default' }], task: [] },
      globalOptionValues: mocks.globalOptionValues,
      interfaceTranslations: {},
      registerCtrlIdName: vi.fn(),
      registerEntryTaskName: vi.fn(),
      registerTaskIdName: vi.fn(),
      activeInstanceId: '',
      selectedController: {},
      hdrCaptureMode: 'off',
      hdrBrightness: 0,
      addLog: vi.fn(),
      setExplorationEnabledPreference: mocks.setExplorationEnabledPreference,
    }),
  },
}));

vi.mock('../src/services/obsycService', () => ({
  obsycService: {
    getAllStates: mocks.getAllStates,
    connectController: mocks.connectController,
    loadResource: vi.fn(async () => [2]),
    beginManual: mocks.beginManual,
    startTasks: mocks.startTasks,
    init: vi.fn(async () => undefined),
    destroyInstance: vi.fn(async () => undefined),
    createInstance: vi.fn(async () => undefined),
  },
}));

vi.mock('../src/services/displayProfileService', () => ({ syncDisplayProfile: vi.fn() }));
vi.mock('../src/services/taskStopService', () => ({ stopInstanceTasks: mocks.stopInstanceTasks }));
vi.mock('../src/services/taskService', () => ({ taskService: {} }));
vi.mock('@/services/callbackCache', () => ({
  startGlobalCallbackListener: vi.fn(),
  waitForCtrlResult: vi.fn(async () => 'succeeded'),
  waitForResResult: vi.fn(async () => 'succeeded'),
}));
vi.mock('@/services/controller', () => ({
  connectPreferredController: vi.fn(async () => ({ config: {} })),
  getLinuxDiscoveryNeeds: () => null,
  requiresUnlockedWorkstation: () => false,
  resolvePreferredController: () => ({ type: 'Win32', name: 'test' }),
}));
vi.mock('@/utils/resourcePath', () => ({ computeResourcePaths: () => [] }));
vi.mock('@/tasks/pipelineOverride', () => ({ generateTaskPipelineOverride: () => undefined }));
vi.mock('@/utils/piEnv', () => ({ buildPiEnvVars: () => ({}) }));
vi.mock('@/types/exploration', async (original) => ({
  ...await original<typeof import('@/types/exploration')>(),
  get canRemindStarOrder() { return mocks.canRemindStarOrder; },
}));
vi.mock('@/utils/paths', () => ({
  isTauri: () => false,
  detectPlatform: () => 'windows',
  isLinuxOS: () => false,
  isWindowsOS: () => true,
  isWaylandSession: () => false,
}));
vi.mock('@/utils/logger', () => {
  const stub = () => ({ info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() });
  return {
    loggers: { task: stub(), app: stub(), agent: stub() },
    createLogger: () => stub(),
  };
});
vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), warning: vi.fn() } }));

import {
  explorationEnabled,
  explorationOwnsWindow,
  initializeExploration,
  queueWindowWork,
  reserveDailyWindow,
  resumeExplorationAfterUpdate,
  setExplorationEnabled,
  suspendExplorationForUpdate,
  useExplorationStore,
} from '@/services/explorationService';

import { EXPLORATION_INSTANCE_ID } from '@/types/exploration';

const status = () => useExplorationStore.getState().status;

it('hourly reminder alone never connects a controller or starts an agent', async () => {
  mocks.explorationSettings = { AssistStarOrder: true, starOrderMuted: false };
  try {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(status()).toBe('running');
    expect(mocks.getAllStates).not.toHaveBeenCalled();
    expect(mocks.startTasks).not.toHaveBeenCalled();
    expect(explorationOwnsWindow()).toBe(false);
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    expect(status()).toBe('off');
  } finally {
    mocks.explorationSettings = { AssistDialogue: true };
  }
});

it('does not run a restored Windows-only reminder on an unsupported desktop', async () => {
  mocks.canRemindStarOrder = false;
  mocks.explorationSettings = { AssistStarOrder: true, starOrderMuted: true };
  try {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(status()).toBe('off');
    expect(explorationEnabled()).toBe(false);
    expect(mocks.getAllStates).not.toHaveBeenCalled();
    expect(mocks.startTasks).not.toHaveBeenCalled();
  } finally {
    mocks.canRemindStarOrder = true;
    mocks.explorationSettings = { AssistDialogue: true };
  }
});

it('only collects an assist that completed after losing the game window', async () => {
  const ended = { isRunning: false, taskRunState: { overallStatus: 'Succeeded' } };
  mocks.getAllStates.mockResolvedValue({ instances: { [EXPLORATION_INSTANCE_ID]: ended } });
  try {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(status()).toBe('running');
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(status()).toBe('paused');
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(EXPLORATION_INSTANCE_ID, 'assist-run', 'collect');
  } finally {
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    mocks.getAllStates.mockResolvedValue(null);
    vi.clearAllMocks();
  }
});

it('releases a running assist silently for daily work and updates, then honors manual stop', async () => {
  mocks.getAllStates.mockResolvedValue({ instances: { [EXPLORATION_INSTANCE_ID]: { isRunning: true } } });
  try {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    const release = await reserveDailyWindow();
    release();
    expect(mocks.stopInstanceTasks).toHaveBeenLastCalledWith(EXPLORATION_INSTANCE_ID, expect.any(String), 'explorationRestart');
    initializeExploration(true);
    await queueWindowWork(async () => {});
    mocks.stopInstanceTasks.mockClear();
    expect(await suspendExplorationForUpdate()).toBe(true);
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(EXPLORATION_INSTANCE_ID, expect.any(String), 'explorationRestart');
    resumeExplorationAfterUpdate();
    await queueWindowWork(async () => {});
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    expect(mocks.stopInstanceTasks).toHaveBeenLastCalledWith(EXPLORATION_INSTANCE_ID, expect.any(String), 'stop');
  } finally {
    resumeExplorationAfterUpdate();
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    mocks.getAllStates.mockResolvedValue(null);
    vi.clearAllMocks();
  }
});

it('does not restart a running assist for power or UID mask changes, but still applies game settings', async () => {
  mocks.getAllStates.mockResolvedValue({ instances: { [EXPLORATION_INSTANCE_ID]: { isRunning: true } } });
  const reconcile = async () => {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(status()).toBe('running');
  };
  try {
    await reconcile();
    for (const caseName of ['Off', 'Display', 'System']) {
      mocks.globalOptionValues.TaskKeepAwake = { type: 'select', caseName };
      await reconcile();
    }
    for (const value of [false, true]) {
      mocks.globalOptionValues.TaskUidMask = { type: 'switch', value };
      await reconcile();
    }
    for (const caseName of ['mosaic', 'custom']) {
      mocks.globalOptionValues.TaskUidMaskStyle = { type: 'select', caseName };
      await reconcile();
    }
    mocks.globalOptionValues.TaskUidMaskColor = { type: 'input', values: { color: '#336699' } };
    await reconcile();
    expect(mocks.stopInstanceTasks).not.toHaveBeenCalled();
    expect(mocks.startTasks).toHaveBeenCalledTimes(1);

    mocks.globalOptionValues.FocusLostBehavior = { type: 'select', caseName: 'Return' };
    await reconcile();
    expect(mocks.stopInstanceTasks).toHaveBeenCalledTimes(1);
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(EXPLORATION_INSTANCE_ID, expect.any(String), 'explorationRestart');
    expect(mocks.startTasks).toHaveBeenCalledTimes(2);
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    expect(mocks.stopInstanceTasks).toHaveBeenLastCalledWith(EXPLORATION_INSTANCE_ID, expect.any(String), 'stop');
  } finally {
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    mocks.getAllStates.mockResolvedValue(null);
    mocks.globalOptionValues = {};
  }
});

describe('switching to Star Orders only', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.explorationSettings = { AssistDialogue: true, AssistStarOrder: true };
    mocks.getAllStates.mockResolvedValue({ instances: { [EXPLORATION_INSTANCE_ID]: { isRunning: true } } });
  });

  afterEach(async () => {
    setExplorationEnabled(false);
    await queueWindowWork(async () => {});
    mocks.getAllStates.mockResolvedValue(null);
    mocks.explorationSettings = { AssistDialogue: true };
  });

  it('retires the agent as a config change instead of sending a manual stop report', async () => {
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(mocks.startTasks).toHaveBeenCalledOnce();
    mocks.explorationSettings = { AssistStarOrder: true };
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(EXPLORATION_INSTANCE_ID, 'assist-run', 'explorationRestart');
    expect(explorationOwnsWindow()).toBe(false);
    expect(status()).toBe('running');
  });

  it('cancels preparation if only the reminder is left before connecting', async () => {
    mocks.beginManual.mockImplementationOnce(async () => {
      mocks.explorationSettings = { AssistStarOrder: true };
      return 'assist-run';
    });
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(mocks.connectController).not.toHaveBeenCalled();
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(EXPLORATION_INSTANCE_ID, 'assist-run', 'explorationRestart');
    expect(mocks.startTasks).not.toHaveBeenCalled();
    expect(explorationOwnsWindow()).toBe(false);
  });

  it('skips a stale agent start if the last agent option changes during the state query', async () => {
    mocks.getAllStates.mockImplementationOnce(async () => {
      mocks.explorationSettings = { AssistStarOrder: true };
      return { instances: {} };
    });
    initializeExploration(true);
    await queueWindowWork(async () => {});
    expect(mocks.startTasks).not.toHaveBeenCalled();
    expect(explorationOwnsWindow()).toBe(false);
    expect(explorationEnabled()).toBe(true);
  });
});

describe('resident assist suspension around update install', () => {
  beforeEach(async () => {
    // updateSuspended 是模块级状态：跨用例必须显式复位，否则后面每条都会卡在 paused。
    resumeExplorationAfterUpdate();
    useExplorationStore.setState({ enabled: false, status: 'off', pauseReason: null, error: '' });
    await Promise.resolve();
    await Promise.resolve();
    mocks.getAllStates.mockClear();
    mocks.setExplorationEnabledPreference.mockClear();
  });

  it('pauses an enabled assist without touching the persisted preference', async () => {
    initializeExploration(true);
    await vi.waitFor(() => expect(status()).toBe('waiting'));

    await expect(suspendExplorationForUpdate()).resolves.toBe(true);

    expect(status()).toBe('paused');
    expect(useExplorationStore.getState().pauseReason).toBe('update');
    expect(useExplorationStore.getState().enabled).toBe(true);
    expect(explorationEnabled()).toBe(true);
    expect(explorationOwnsWindow()).toBe(false);
    expect(mocks.setExplorationEnabledPreference).not.toHaveBeenCalled();
  });

  it('resumes the assist after the install gives the window back', async () => {
    initializeExploration(true);
    await vi.waitFor(() => expect(status()).toBe('waiting'));
    await suspendExplorationForUpdate();

    resumeExplorationAfterUpdate();

    await vi.waitFor(() => expect(status()).toBe('waiting'));
    expect(useExplorationStore.getState().pauseReason).toBeNull();
  });

  it('distinguishes daily task reservation pause from update suspension', async () => {
    initializeExploration(true);
    await vi.waitFor(() => expect(status()).toBe('waiting'));

    const release = await reserveDailyWindow();
    try {
      expect(status()).toBe('paused');
      expect(useExplorationStore.getState().pauseReason).toBe('task');
    } finally {
      release();
    }
  });

  it('ignores a second resume and stays paused when nothing was suspended', async () => {
    initializeExploration(true);
    await vi.waitFor(() => expect(status()).toBe('waiting'));

    resumeExplorationAfterUpdate();
    resumeExplorationAfterUpdate();

    await Promise.resolve();
    expect(status()).toBe('waiting');
  });

  it('does not suspend when the assist switch is off', async () => {
    await expect(suspendExplorationForUpdate()).resolves.toBe(false);
    expect(status()).toBe('off');
  });

  it('lets the user switch win over a pending suspension', async () => {
    // 暂停期间关开关必须真的 stop(true) 并落到 off，不能被 updateSuspended 分支吞掉。
    initializeExploration(true);
    await vi.waitFor(() => expect(status()).toBe('waiting'));
    await suspendExplorationForUpdate();
    expect(status()).toBe('paused');

    setExplorationEnabled(false);

    await vi.waitFor(() => expect(status()).toBe('off'));
    expect(useExplorationStore.getState().enabled).toBe(false);
    expect(mocks.setExplorationEnabledPreference).toHaveBeenCalledWith(false);
  });
});
