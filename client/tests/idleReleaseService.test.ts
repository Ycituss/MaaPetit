import { IDLE_RELEASE_MS, isIdle, isWin32Instance, nextIdleState, type IdleProbe } from '@/utils/idleRelease';
import i18n from '@/i18n';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const h = vi.hoisted(() => ({
  releaseController: vi.fn(),
  reserved: false,
}));

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(async () => undefined),
}));

vi.mock('@/stores/configFile', () => ({
  saveConfig: vi.fn(async () => true),
}));

vi.mock('@/stores/credentials', () => ({
  setCredential: vi.fn(),
  deleteCredential: vi.fn(),
  getCredentialStatus: vi.fn(),
}));

vi.mock('@/utils/logger', () => {
  const noop = { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() };
  return {
    createLogger: () => noop,
    loggers: { task: noop, obsyc: noop, app: noop, config: noop, ui: noop },
  };
});

// idleReleaseService 用相对路径引入这两个模块，这里按实际文件路径替换
vi.mock('../src/services/obsycService', () => ({
  obsycService: { releaseController: h.releaseController },
}));

vi.mock('../src/services/explorationService', () => ({
  dailyWindowReserved: () => h.reserved,
  queueWindowWork: <T>(work: () => Promise<T>) => work(),
}));

import { useAppStore } from '@/stores/appStore';
import { releaseIdleInstance } from '@/services/idleReleaseService';
import type { Instance, ProjectInterface } from '@/types/interface';

const ID = 'tab-1';
const initialState = useAppStore.getState();

const TEST_INTERFACE = {
  name: 'Obsyc',
  version: '0.2.6',
  controller: [{ name: 'win32_ctrl', type: 'Win32' }],
  resource: [{ name: 'default_res', path: 'resource' }],
  task: [],
  option: {},
} as unknown as ProjectInterface;

function backendStates(connected: boolean) {
  return {
    instances: {
      [ID]: {
        connected,
        resourceLoaded: true,
        taskerInited: false,
        isRunning: false,
        taskRunState: {
          statuses: { 'task-1': 'succeeded' },
          mappings: { 1: 'task-1' },
          pendingTaskIds: [1],
          currentTaskIndex: 0,
          overallStatus: 'Succeeded',
        },
      },
    },
    cachedAdbDevices: [],
    cachedWin32Windows: [],
    cachedWlrootsSockets: [],
    cachedGamescopeInstances: [],
  };
}

function setRunning(isRunning: boolean) {
  useAppStore.setState((state) => ({
    instances: state.instances.map((item) => (item.id === ID ? { ...item, isRunning } : item)),
  }));
}

function logMessages(): string[] {
  return (useAppStore.getState().instanceLogs[ID] ?? []).map((entry) => entry.message);
}

describe('idle release keeps the run results', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    h.reserved = false;
    useAppStore.setState(initialState, true);
    useAppStore.setState({
      projectInterface: TEST_INTERFACE,
      instances: [
        { id: ID, name: '日常', selectedTasks: [], isRunning: false } as unknown as Instance,
      ],
      releaseWindowWhenIdle: true,
      instanceConnectionStatus: { [ID]: 'Connected' },
      instanceResourceLoaded: { [ID]: true },
      instanceTaskStatus: { [ID]: 'Succeeded' },
      instanceTaskRunStatus: { [ID]: { 'task-1': 'succeeded' } },
      instanceLogs: { [ID]: [] },
    });
    useAppStore.getState().addLog(ID, { type: 'success', message: '任务完成' });
  });

  afterEach(() => {
    useAppStore.setState(initialState, true);
  });

  it('keeps logs, task results and the loaded resource after releasing the window', async () => {
    h.releaseController.mockResolvedValue('released');

    await releaseIdleInstance(ID);

    expect(h.releaseController).toHaveBeenCalledWith(ID);
    const state = useAppStore.getState();
    expect(state.instanceConnectionStatus[ID]).toBe('Disconnected');
    expect(state.instanceResourceLoaded[ID]).toBe(true);
    expect(state.instanceTaskStatus[ID]).toBe('Succeeded');
    expect(state.instanceTaskRunStatus[ID]).toEqual({ 'task-1': 'succeeded' });
    expect(logMessages()).toEqual(['任务完成', i18n.t('controller.idleReleased')]);
  });

  it('stays connected when the backend says a task is running or starting', async () => {
    h.releaseController.mockResolvedValue('busy');

    await releaseIdleInstance(ID);

    expect(useAppStore.getState().instanceConnectionStatus[ID]).toBe('Connected');
    expect(logMessages()).toEqual(['任务完成']);
  });

  it('syncs the status quietly when the backend was already disconnected', async () => {
    h.releaseController.mockResolvedValue('notConnected');

    await releaseIdleInstance(ID);

    expect(useAppStore.getState().instanceConnectionStatus[ID]).toBe('Disconnected');
    expect(logMessages()).toEqual(['任务完成']);
  });

  it('does not ask the backend while a task is running or being started here', async () => {
    setRunning(true);
    await releaseIdleInstance(ID);

    setRunning(false);
    h.reserved = true;
    await releaseIdleInstance(ID);

    expect(h.releaseController).not.toHaveBeenCalled();
    expect(useAppStore.getState().instanceConnectionStatus[ID]).toBe('Connected');
  });

  it('releases again after the next task reconnects, keeping every round of logs', async () => {
    h.releaseController.mockResolvedValue('released');
    await releaseIdleInstance(ID);

    // 下一轮任务：开始时重新连接，跑完后再次空闲
    const state = useAppStore.getState();
    state.setInstanceConnectionStatus(ID, 'Connected');
    setRunning(true);
    state.addLog(ID, { type: 'success', message: '第二轮完成' });
    setRunning(false);
    await releaseIdleInstance(ID);

    expect(h.releaseController).toHaveBeenCalledTimes(2);
    expect(useAppStore.getState().instanceConnectionStatus[ID]).toBe('Disconnected');
    expect(logMessages()).toEqual([
      '任务完成',
      i18n.t('controller.idleReleased'),
      '第二轮完成',
      i18n.t('controller.idleReleased'),
    ]);
  });

  it('applies a completion without resetting a concurrently starting instance', () => {
    const current = { ...useAppStore.getState().instances[0], isRunning: true };
    useAppStore.setState({
      instances: [current, { ...current, id: 'other' }],
      instanceTaskStatus: { [ID]: 'Running', other: 'Running' },
    });
    const snapshot = backendStates(true);
    useAppStore.getState().restoreBackendStates(
      { ...snapshot, instances: { ...snapshot.instances, other: snapshot.instances[ID] } },
      { skipRunningFor: new Set(['other']) },
    );
    const state = useAppStore.getState();
    expect(state.instances.map((i) => i.isRunning)).toEqual([false, true]);
    expect(state.instanceTaskStatus).toEqual({ [ID]: 'Succeeded', other: 'Running' });
  });

  it('still clears the run results on a full disconnect', () => {
    useAppStore.getState().setInstanceConnectionStatus(ID, 'Disconnected');

    expect(logMessages()).toEqual([]);
    expect(useAppStore.getState().instanceTaskRunStatus[ID]).toBeUndefined();
  });

  it('keeps "Connecting" across backend refreshes until the connection finishes', () => {
    const state = useAppStore.getState();
    state.setInstanceConnectionStatus(ID, 'Connecting');
    useAppStore.setState({
      instanceConnectionStatus: { [ID]: 'Connecting', 'not-created-yet': 'Connecting' },
    });

    state.restoreBackendStates(backendStates(false), { skipRunningState: true });
    expect(useAppStore.getState().instanceConnectionStatus).toEqual({
      [ID]: 'Connecting',
      'not-created-yet': 'Connecting',
    });

    state.restoreBackendStates(backendStates(true), { skipRunningState: true });
    expect(useAppStore.getState().instanceConnectionStatus[ID]).toBe('Connected');
  });
});

const idle: IdleProbe = {
  enabled: true,
  win32: true,
  connected: true,
  running: false,
  reserved: false,
};

describe('idle release', () => {
  it('starts counting when the instance becomes idle and releases after the delay', () => {
    const first = nextIdleState(undefined, idle, 1_000);
    expect(first).toEqual({ idleSince: 1_000, release: false });
    expect(nextIdleState(first.idleSince, idle, 1_000 + IDLE_RELEASE_MS - 1).release).toBe(false);
    expect(nextIdleState(first.idleSince, idle, 1_000 + IDLE_RELEASE_MS)).toEqual({
      idleSince: 1_000,
      release: true,
    });
  });

  it.each([
    ['the setting is off', { enabled: false }],
    ['the controller is not Win32', { win32: false }],
    ['the window is not connected', { connected: false }],
    ['a task is running', { running: true }],
    ['a task is starting', { reserved: true }],
  ])('keeps the connection and resets the countdown when %s', (_name, patch) => {
    const probe = { ...idle, ...patch };
    expect(isIdle(probe)).toBe(false);
    expect(nextIdleState(0, probe, IDLE_RELEASE_MS * 10)).toEqual({
      idleSince: undefined,
      release: false,
    });
  });

  it('counts the delay from the end of the last run', () => {
    const before = nextIdleState(undefined, idle, 0);
    const during = nextIdleState(before.idleSince, { ...idle, running: true }, 20_000);
    expect(during.idleSince).toBeUndefined();
    const after = nextIdleState(during.idleSince, idle, 25_000);
    expect(after).toEqual({ idleSince: 25_000, release: false });
    expect(nextIdleState(after.idleSince, idle, 25_000 + IDLE_RELEASE_MS).release).toBe(true);
  });

  it('picks the controller the same way as starting a task', () => {
    const pi = {
      controller: [
        { name: 'petit_windows', type: 'Win32' },
        { name: 'petit_linux', type: 'Linux' },
      ],
    } as Parameters<typeof isWin32Instance>[0];
    expect(isWin32Instance(pi, undefined)).toBe(true);
    expect(isWin32Instance(pi, 'petit_windows')).toBe(true);
    expect(isWin32Instance(pi, 'petit_linux')).toBe(false);
    expect(isWin32Instance(null, undefined)).toBe(false);
  });
});
