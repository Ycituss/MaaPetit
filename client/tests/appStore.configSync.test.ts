import { migrateSpotFlow } from '@/tasks/spotFishingMigration';
import { migrateSharedTab } from '@/features/tasks/tabExportImport';
import { computeNextScheduleLabel } from '@/features/tasks/toolbar/schedule';
import { filterTasksForRun } from '@/tasks/taskRunFilter';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const h = vi.hoisted(() => ({
  saved: [] as Array<{ dataPath: string; config: Record<string, unknown>; projectName: string }>,
  saveImpl: null as
    | ((
        dataPath: string,
        config: Record<string, unknown>,
        projectName: string,
      ) => Promise<
        | boolean
        | {
            ok: boolean;
            lockedSecrets?: unknown[];
            notificationChannelSlots?: number[];
            storeError?: string | null;
            errorKind?: string;
            errorMessage?: string;
          }
      >)
    | null,
  loadImpl: null as null | (() => Promise<{ config: Record<string, unknown>; lockedSecrets: unknown[]; storeError?: string | null }>),
  resetImpl: null as
    | ((
        dataPath?: string,
        projectName?: string,
      ) => Promise<{ config: Record<string, unknown>; lockedSecrets: unknown[]; storeError?: string | null }>)
    | null,
  credentialCalls: [] as Array<{ op: 'set' | 'delete'; kind: string; value?: string }>,
}));

// Use real availability rules instead of the permissive Vitest stub for migration tests.
vi.mock('@/tasks/developerTasks', () => import('../src/tasks/developerTasks'));
vi.mock('@/tasks/pretasks', () => import('../src/tasks/pretasks'));

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(async () => undefined),
}));

vi.mock('@/stores/appearanceStorage', async () => {
  return await import('../src/stores/appearanceStorage');
});

vi.mock('@/stores/configFile', () => ({
  saveConfig: async (dataPath: string, config: Record<string, unknown>, projectName: string) => {
    if (h.saveImpl) {
      return await h.saveImpl(dataPath, config, projectName);
    }
    h.saved.push({ dataPath, config, projectName });
    // 与生产返回结构一致，确保 drainConfigSaveQueue 的锁定状态/合成键分支被真正执行
    return { ok: true, lockedSecrets: [] };
  },
  refreshConfiguration: async (apply: (config: unknown, status: unknown) => boolean) => {
    const status = await h.loadImpl!();
    return apply(status.config, status);
  },
  resetLockedConfigSecrets: async (dataPath?: string, projectName?: string) => {
    if (h.resetImpl) {
      return await h.resetImpl(dataPath, projectName);
    }
    return { config: {}, lockedSecrets: [], storeError: null };
  },
}));

vi.mock('@/stores/credentials', () => ({
  setCredential: vi.fn(async (kind: string, value: string) => {
    h.credentialCalls.push({ op: 'set', kind, value });
    return {
      storage: 'os' as const,
      available: true,
      cdkConfigured: kind === 'cdk',
      cdkLast4: value.slice(-4),
      githubPatConfigured: kind === 'githubPat',
      credentialVersion: 3,
      legacyPending: false,
    };
  }),
  deleteCredential: vi.fn(async (kind: string) => {
    h.credentialCalls.push({ op: 'delete', kind });
    return {
      storage: 'os' as const,
      available: true,
      cdkConfigured: false,
      githubPatConfigured: false,
      credentialVersion: 3,
      legacyPending: false,
    };
  }),
  getCredentialStatus: vi.fn(),
}));

import { invoke } from '@tauri-apps/api/core';
import { loadWebUILayout } from '../src/stores/appearanceStorage';
import {
  commitPairedChannel,
  flushPendingConfig,
  flushSaveConfigAsync,
  hasPendingConfigSave,
  useAppStore,
} from '@/stores/appStore';
import { pinnedOpacity, type MxuConfig } from '@/types/config';
import { makeLegacyChannelId } from '@/utils/lockedSecrets';
import type { ProjectInterface } from '@/types/interface';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';

const initialState = useAppStore.getState();

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear: () => map.clear(),
    getItem: (key: string) => map.get(key) ?? null,
    key: (index: number) => Array.from(map.keys())[index] ?? null,
    removeItem: (key: string) => {
      map.delete(key);
    },
    setItem: (key: string, value: string) => {
      map.set(key, String(value));
    },
  };
}

const TEST_INTERFACE: ProjectInterface = {
  name: 'MaaPetit',
  version: '0.2.2',
  controller: [{ name: 'win32_ctrl', type: 'Win32' }],
  resource: [{ name: 'default_res', path: 'resource' }],
  task: [
    { name: 'daily_reward', entry: 'DailyReward' },
    { name: 'fishing_coastal', entry: 'CoastalFishing' },
  ],
  option: {},
};

function makeConfig(overrides: Partial<MxuConfig> = {}): MxuConfig {
  return {
    version: '1.0',
    instances: [
      {
        id: 'tab-1',
        name: '日常领奖',
        controllerName: 'win32_ctrl',
        resourceName: 'default_res',
        tasks: [
          {
            id: 'task-1',
            taskName: 'daily_reward',
            enabled: true,
            optionValues: {},
            expanded: true,
          },
        ],
      },
      {
        id: 'tab-2',
        name: '海岸巡逻自动钓鱼',
        controllerName: 'win32_ctrl',
        resourceName: 'default_res',
        tasks: [
          {
            id: 'task-2',
            taskName: 'fishing_coastal',
            enabled: true,
            optionValues: {},
            expanded: false,
          },
        ],
      },
    ],
    settings: {
      theme: 'dark',
      language: 'zh-CN',
    },
    globalOptionValues: {},
    recentlyClosed: [],
    interfaceTaskSnapshot: ['daily_reward', 'fishing_coastal'],
    newTaskNames: [],
    lastActiveInstanceId: 'tab-1',
    presetInitialized: true,
    ...overrides,
  };
}

function setTauriEnv(isDesktop: boolean): void {
  const win = (globalThis as Record<string, unknown>).window as Record<string, unknown>;
  if (isDesktop) {
    win.__TAURI__ = {};
  } else {
    delete win.__TAURI__;
  }
}

describe('multi-client config sync stability (WebUI + Desktop)', () => {
  const originalWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  const originalLocalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');

  beforeEach(() => {
    vi.useFakeTimers();
    const storage = createMemoryStorage();
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: storage,
    });
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      value: { localStorage: storage },
    });

    useAppStore.setState(initialState, true);
    h.saved.length = 0;
    h.saveImpl = null;
    h.loadImpl = null;
    h.resetImpl = null;
    h.credentialCalls.length = 0;

    useAppStore.setState({
      projectInterface: TEST_INTERFACE,
      dataPath: 'D:/MaaPetit',
      basePath: 'D:/MaaPetit',
    });
  });

  afterEach(() => {
    useAppStore.setState(initialState, true);
    vi.useRealTimers();
    if (originalWindow) {
      Object.defineProperty(globalThis, 'window', originalWindow);
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
    if (originalLocalStorage) {
      Object.defineProperty(globalThis, 'localStorage', originalLocalStorage);
    } else {
      delete (globalThis as Record<string, unknown>).localStorage;
    }
  });

  it.each([undefined, false, true])('loads built-in switches as the queue resolves them (saved=%s)', (saved) => {
    const config = makeConfig();
    const key = '__MXU_KILLPROC_SELF_OPTION__';
    const task = config.instances[0].tasks[0];
    task.taskName = '__MXU_KILLPROC__';
    task.optionValues = {
      __MXU_KILLPROC_NAME_OPTION__: { type: 'input', values: { process_name: 'example.exe' } },
    };
    if (saved !== undefined) task.optionValues[key] = { type: 'switch', value: saved };
    const original = structuredClone(task.optionValues);
    config.recentlyClosed = [{ ...config.instances[0], id: 'closed', closedAt: 1 }];

    const store = useAppStore.getState();
    store.importConfig(config);
    const loaded = useAppStore.getState().instances[0].selectedTasks[0];
    const [override] = JSON.parse(generateTaskPipelineOverride(loaded, TEST_INTERFACE));
    const params = override.MXU_KILLPROC.custom_action_param;
    expect(params).toEqual(saved === false ? { kill_self: false, process_name: 'example.exe' } : { kill_self: true });
    expect(loaded.optionValues).toEqual({ ...original, [key]: { type: 'switch', value: params.kill_self } });
    expect(useAppStore.getState().recentlyClosed[0].tasks[0].optionValues).toEqual(loaded.optionValues);
    expect(task.optionValues).toEqual(original);
  });

  it.each([true, false])('keeps the startup controller selection across a save (immediate=%s)', async (immediate) => {
    setTauriEnv(true);
    const config = makeConfig();
    const flow = config.instances[1];
    flow.tasks[0].enabledByController = { win32_ctrl: false, other: true };
    flow.tasks.push({
      id: 'builtin', taskName: '__MXU_SLEEP__', enabled: false,
      enabledByController: { win32_ctrl: true, other: false }, optionValues: {},
    });
    const original = structuredClone(flow.tasks);
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setConfigPersistenceReady(true);
    store.setActiveInstance(flow.id);
    expect(hasPendingConfigSave()).toBe(true);
    if (immediate) await flushSaveConfigAsync();
    else await vi.advanceTimersByTimeAsync(600);

    expect(h.saved).toHaveLength(1);
    const saved = h.saved.at(-1)!.config as unknown as MxuConfig;
    expect(saved.instances[1].tasks.map((t) => t.enabledByController))
      .toEqual(original.map((t) => t.enabledByController));
    expect(saved.instances[1].tasks.map((t) => t.enabled)).toEqual([false, true]);
    expect(useAppStore.getState().instances[1].selectedTasks.map((t) => t.enabled)).toEqual([false, true]);
    expect(flow.tasks).toEqual(original);

    store.toggleTaskEnabled(flow.id, 'builtin');
    await flushSaveConfigAsync();
    const edited = h.saved.at(-1)!.config as unknown as MxuConfig;
    expect(edited.instances[1].tasks[1].enabledByController).toEqual({ win32_ctrl: false, other: false });
  });

  it('persists publicOrigin when it is the only changed setting', async () => {
    setTauriEnv(true);
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setConfigPersistenceReady(true);
    await flushSaveConfigAsync();
    h.saved.length = 0;

    store.setPublicOrigin('https://maa.example.com');
    await vi.advanceTimersByTimeAsync(600);
    expect(h.saved).toHaveLength(1);
    expect((h.saved[0].config.settings as Record<string, unknown>).publicOrigin)
      .toBe('https://maa.example.com');
  });

  it('keeps explicit empty publicOrigin on disk when cleared (no env fallback after restart)', async () => {
    setTauriEnv(true);
    const store = useAppStore.getState();
    const base = makeConfig();
    (base.settings as Record<string, unknown>).publicOrigin = 'https://maa.example.com';
    store.importConfig(base);
    store.setConfigPersistenceReady(true);
    await flushSaveConfigAsync();
    h.saved.length = 0;

    store.setPublicOrigin('');
    await vi.advanceTimersByTimeAsync(600);
    expect(h.saved).toHaveLength(1);
    const savedSettings = h.saved.at(-1)!.config.settings as Record<string, unknown>;
    expect(Object.prototype.hasOwnProperty.call(savedSettings, 'publicOrigin')).toBe(true);
    expect(savedSettings.publicOrigin).toBe('');

    // Reloading the saved config must preserve the explicit-clear marker.
    store.importConfig(h.saved.at(-1)!.config as unknown as MxuConfig);
    await flushSaveConfigAsync();
    h.saved.length = 0;
    store.setPublicOrigin('https://second.example.com');
    await vi.advanceTimersByTimeAsync(600);
    store.setPublicOrigin('');
    await vi.advanceTimersByTimeAsync(600);
    const latestSettings = h.saved.at(-1)!.config.settings as Record<string, unknown>;
    expect(Object.prototype.hasOwnProperty.call(latestSettings, 'publicOrigin')).toBe(true);
    expect(latestSettings.publicOrigin).toBe('');
  });

  it('omits publicOrigin for legacy configs that never declared the field', async () => {
    setTauriEnv(true);
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setConfigPersistenceReady(true);
    await flushSaveConfigAsync();
    h.saved.length = 0;
    store.setWebServerPort(12705);
    await vi.advanceTimersByTimeAsync(600);
    expect(h.saved.length).toBeGreaterThan(0);
    const savedSettings = h.saved.at(-1)!.config.settings as Record<string, unknown>;
    expect(Object.prototype.hasOwnProperty.call(JSON.parse(JSON.stringify(savedSettings)), 'publicOrigin')).toBe(false);
  });

  it.each([null, true, 42, { origin: 'https://cfg.example.com' }])(
    'treats invalid publicOrigin type %p as explicit close, not env fallback',
    async (invalid) => {
      setTauriEnv(true);
      const store = useAppStore.getState();
      const base = makeConfig();
      (base.settings as Record<string, unknown>).publicOrigin = invalid;
      store.importConfig(base);
      store.setConfigPersistenceReady(true);
      expect(useAppStore.getState().publicOrigin).toBe('');
      expect(useAppStore.getState().publicOriginConfigured).toBe(true);
      await flushSaveConfigAsync();
      h.saved.length = 0;
      store.setWebServerPort(12705);
      await vi.advanceTimersByTimeAsync(600);
      const savedSettings = h.saved.at(-1)!.config.settings as Record<string, unknown>;
      expect(Object.prototype.hasOwnProperty.call(savedSettings, 'publicOrigin')).toBe(true);
      expect(savedSettings.publicOrigin).toBe('');
    },
  );

  it.each([
    [undefined, 'toggle', true, false],
    ['', 'all', false, true],
    [undefined, 'once', true, false],
    ['', 'none', true, false],
  ] as const)('keeps edits after reload with controller %s (%s)', async (controllerName, edit, before, after) => {
    setTauriEnv(edit === 'toggle' || edit === 'none');
    // The UI filters controllers by platform. The host's unfiltered list may start with Win32.
    useAppStore.setState({
      projectInterface: { ...TEST_INTERFACE, controller: [{ name: 'linux_ctrl', type: 'Linux' }] },
    });
    const config = makeConfig();
    config.instances[1].controllerName = undefined;
    const flow = config.instances[0];
    flow.controllerName = controllerName;
    flow.tasks[0].enabledByController = { linux_ctrl: before, win32_ctrl: before };
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setConfigPersistenceReady(true);
    expect(useAppStore.getState().instances[0].selectedTasks[0].enabled).toBe(before);
    if (edit === 'all' || edit === 'none') store.selectAllTasks(flow.id, edit === 'all');
    else if (edit === 'once') store.setTaskRunOnce(flow.id, 'task-1', true);
    else store.toggleTaskEnabled(flow.id, 'task-1');
    await flushSaveConfigAsync();

    const saved = h.saved.at(-1)!.config as unknown as MxuConfig;
    const task = saved.instances[0].tasks[0];
    expect(saved.instances[0].controllerName).toBe('linux_ctrl');
    expect(saved.instances[1].controllerName).toBeUndefined();
    expect(useAppStore.getState().selectedController[flow.id]).toBe('linux_ctrl');
    expect(task.enabled).toBe(after);
    expect(task.enabledByController).toEqual({ linux_ctrl: after, win32_ctrl: before });
    store.importConfig(saved);
    expect(useAppStore.getState().instances[0].selectedTasks[0].enabled).toBe(after);
  });

  it('leaves the controller implicit until an existing task is edited', () => {
    const config = makeConfig();
    const flow = config.instances[0];
    flow.controllerName = undefined;
    const store = useAppStore.getState();
    store.importConfig(config);
    store.toggleTaskEnabled(flow.id, 'removed');
    store.setTaskRunOnce(flow.id, 'task-1', false);
    store.toggleTaskExpanded(flow.id, 'task-1');
    expect(useAppStore.getState().instances[0].controllerName).toBeUndefined();
    expect(useAppStore.getState().selectedController[flow.id]).toBeUndefined();
  });

  it('uses the default controller only when none is specified', () => {
    const config = makeConfig();
    config.instances[0].controllerName = '';
    config.instances[1].controllerName = 'removed';
    for (const flow of config.instances) {
      flow.tasks[0].enabledByController = { win32_ctrl: false, removed: false };
    }
    useAppStore.getState().importConfig(config);
    expect(useAppStore.getState().instances.map((i) => i.selectedTasks[0].enabled)).toEqual([false, true]);
  });

  it('fills missing launch switches without replacing saved values or unrelated fields', () => {
    useAppStore.getState().importConfig(makeConfig());
    const config = makeConfig();
    const task = config.instances[0].tasks[0];
    task.taskName = '__MXU_LAUNCH__';
    task.optionValues = {
      __MXU_LAUNCH_OPTION__: { type: 'input', values: { program: 'demo.exe', args: '--sample' } },
      __MXU_LAUNCH_WAIT_OPTION__: { type: 'switch', value: true },
    };
    const expected = {
      ...task.optionValues,
      __MXU_LAUNCH_SKIP_OPTION__: { type: 'switch', value: false },
      __MXU_LAUNCH_CMD_OPTION__: { type: 'switch', value: false },
    };
    useAppStore.getState().importConfig(config, { preserveLocalState: true });
    expect(useAppStore.getState().instances[0].selectedTasks[0].optionValues).toEqual(expected);
  });

  it.each([true, false])('preserves a desktop-only Star Orders setup on Web saves (muted=%s)', async (muted) => {
    setTauriEnv(false);
    const config = makeConfig();
    const exploration = {
      ...initialState.explorationSettings,
      AssistDialogue: false,
      AssistHarvestStats: false,
      AssistStarOrder: true,
      starOrderMuted: muted,
      starOrderOptions: { fishing: true, minimum: 750, quiet: true, from: 23, until: 8 },
    };
    config.settings.exploration = exploration;
    config.settings.explorationEnabled = true;
    useAppStore.getState().importConfig(config);
    useAppStore.getState().setConfigPersistenceReady(true);

    // The Web UI edits an unrelated setting, then the desktop receives the saved config.
    useAppStore.getState().setMultiAccountStats(false);
    await flushSaveConfigAsync();
    const saved = h.saved.at(-1)!.config as unknown as MxuConfig;
    expect(saved.settings.exploration).toEqual(exploration);
    setTauriEnv(true);
    useAppStore.getState().importConfig(saved, { preserveLocalState: true });
    expect(useAppStore.getState().explorationEnabled).toBe(true);
    expect(useAppStore.getState().explorationSettings).toEqual(exploration);
  });

  it('keeps at most four valid quiet periods including the original one', () => {
    const config = makeConfig();
    const extraQuiet = [25, 9, 11, 13, 15].map(from => ({ from, until: from + 1 }));
    config.settings.exploration = { ...initialState.explorationSettings,
      starOrderOptions: {fishing: true, minimum: 600, quiet: true, from: 23, until: 8, extraQuiet} };
    useAppStore.getState().importConfig(config);
    expect(useAppStore.getState().explorationSettings.starOrderOptions?.extraQuiet).toEqual(extraQuiet.slice(1,4));
  });

  it('keeps additional Star Orders quiet hours when toggled off, saved and reloaded', async () => {
    setTauriEnv(true);
    const config = makeConfig();
    const options = {
      fishing: true, minimum: 600, quiet: true, from: 23, until: 8,
      extraQuiet: [{ from: 12, until: 14 }, { from: 22, until: 2 }],
    };
    config.settings.exploration = { ...initialState.explorationSettings, starOrderOptions: options };
    useAppStore.getState().importConfig(config);
    const current = useAppStore.getState().explorationSettings.starOrderOptions!;
    expect(current).toEqual(options);
    useAppStore.getState().setConfigPersistenceReady(true);
    useAppStore.getState().setStarOrderOptions({ ...current, quiet: false });
    await flushSaveConfigAsync();
    const saved = h.saved.at(-1)!.config as unknown as MxuConfig;
    useAppStore.getState().importConfig(saved);
    expect(useAppStore.getState().explorationSettings.starOrderOptions).toEqual({ ...options, quiet: false });
  });

  it('persists interface motion preference and keeps legacy defaults enabled', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    expect(useAppStore.getState().interfaceMotionEnabled).toBe(true);

    useAppStore.getState().setInterfaceMotionEnabled(false);
    useAppStore.getState().setConfigPersistenceReady(true);
    await flushSaveConfigAsync();

    expect(h.saved).toHaveLength(1);
    const saved = h.saved[0].config as unknown as MxuConfig;
    expect(saved.settings.interfaceMotionEnabled).toBe(false);

    useAppStore.getState().setInterfaceMotionEnabled(true);
    useAppStore.getState().importConfig(saved);
    expect(useAppStore.getState().interfaceMotionEnabled).toBe(false);
  });

  it('removes retired spot fishing without changing other tasks or switching fishing modes', () => {
    const config = makeConfig();
    config.instances[1].tasks.unshift({
      id: 'old-spot', taskName: 'fishing_spot', enabled: true, expanded: false, optionValues: {},
    });
    useAppStore.getState().importConfig(config);
    const tabs = useAppStore.getState().instances;
    expect(tabs.map((tab) => tab.selectedTasks.map((task) => task.taskName))).toEqual([
      ['daily_reward'], ['fishing_coastal'],
    ]);
    expect(tabs[1].selectedTasks[0].enabled).toBe(true);
  });

  const policy = { id: 'p', name: 'daily', enabled: true, weekdays: [1], times: ['08:00'] };
  const spot = { id: 'spot', taskName: 'fishing_spot', enabled: true, optionValues: {} };
  const close = { id: 'close', taskName: 'close_game', enabled: true, optionValues: {} };

  it('keeps only executable schedule slots when loading mixed local data', () => {
    const config = makeConfig();
    Object.assign(config.instances[0], { schedulePolicies: [{
      ...policy, weekdays: [1, '2', 1.5, -1, 7, 1],
      times: [null, 700, '7:00', ' 07:30', '24:00', '07:60', '08:00', '08:00'],
    }] });
    expect(useAppStore.getState().importConfig(config)).toEqual([]);
    const policies = useAppStore.getState().instances[0].schedulePolicies;
    expect(computeNextScheduleLabel(policies, new Date(2026, 11, 21, 6))).toBe('08:00');
    expect(policies).toEqual([policy]);
  });

  it('keeps only valid end times on their matching starts through save and reload', async () => {
    const config = makeConfig();
    const range = { ...policy, times: ['00:00', '08:00', '23:00'] };
    config.instances[0].schedulePolicies = [{ ...range, endTimes: {
      '00:00': '03:50', '08:00': '08:00', '23:00': '01:00', '06:00': '10:00',
    } }, { ...policy, id: 'bad', endTimes: { '08:00': '24:00' } }];
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setConfigPersistenceReady(true);
    store.updateInstance('tab-1', { name: 'Night' });
    await flushSaveConfigAsync();
    const saved = h.saved[0].config as unknown as MxuConfig;
    expect(saved.instances[0].schedulePolicies).toEqual([
      { ...range, endTimes: { '00:00': '03:50', '23:00': '01:00' } }, { ...policy, id: 'bad' },
    ]);
    store.importConfig(saved);
    expect(useAppStore.getState().instances[0].schedulePolicies).toEqual(saved.instances[0].schedulePolicies);
  });

  it('keeps usable schedules next to malformed rows when reopening a closed flow', () => {
    const config = makeConfig();
    const closed = { ...config.instances[0], id: 'closed', closedAt: 1 };
    Object.assign(closed, { schedulePolicies: [
      null, { ...policy, name: {} }, policy, { name: 'Legacy', enabled: 'false', weekdays: '1', hours: [7] },
    ] });
    config.recentlyClosed = [closed];
    const store = useAppStore.getState();
    store.importConfig(config);
    store.reopenRecentlyClosed('closed');
    expect(store.getActiveInstance()?.schedulePolicies).toEqual([
      policy, { id: expect.any(String), name: 'Legacy', enabled: false, weekdays: [], times: [] },
    ]);
  });

  it('ignores a malformed schedule list before retiring a spot-only flow', () => {
    const config = makeConfig();
    Object.assign(config.instances[0], { tasks: [spot, close], schedulePolicies: {} });
    expect(useAppStore.getState().importConfig(config)).toEqual([config.instances[0].name]);
    expect(useAppStore.getState().instances[0].schedulePolicies).toBeUndefined();
  });

  it('persists a safe one-time migration of scheduled spot-only flows', async () => {
    setTauriEnv(true);
    useAppStore.setState({ projectInterface: {
      ...TEST_INTERFACE,
      task: [...TEST_INTERFACE.task, { name: 'close_game', entry: 'MaaPetit_CloseGame' }],
    } });
    const config = makeConfig();
    const flow = config.instances[0];
    flow.tasks = [spot, { ...flow.tasks[0], enabled: false }, close];
    flow.schedulePolicies = [policy];
    flow.preAction = { enabled: true, program: 'start', args: '', waitForExit: false, skipIfRunning: true, useCmd: false };
    expect(useAppStore.getState().importConfig(config)).toEqual([flow.name]);
    const migrated = useAppStore.getState().instances[0];
    expect(migrated.selectedTasks.map((t) => [t.taskName, t.enabled])).toEqual([
      ['daily_reward', false], ['close_game', false],
    ]);
    expect(migrated.schedulePolicies).toEqual([{ ...policy, enabled: false }]);
    expect(migrated.preActions?.[0].enabled).toBe(false);
    expect(flow.tasks[2].enabled).toBe(true);
    useAppStore.getState().setConfigPersistenceReady(true);
    await flushSaveConfigAsync();
    expect(h.saved).toHaveLength(1);
    const saved = h.saved[0].config as unknown as MxuConfig;
    expect(saved.instances[0].schedulePolicies?.[0].enabled).toBe(false);
    expect(useAppStore.getState().importConfig(saved)).toEqual([]);
    await flushSaveConfigAsync();
    expect(h.saved).toHaveLength(1);
  });

  it.each([false, true])('retains built-in task parameters when reopening a flow (reload=%s)', async (reload) => {
    setTauriEnv(true);
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setConfigPersistenceReady(true);
    const powerId = store.addMxuSpecialTask('tab-1', '__MXU_POWER__');
    store.setTaskOptionValue('tab-1', powerId, '__MXU_POWER_OPTION__', { type: 'select', caseName: 'mute' });
    store.addMxuSpecialTask('tab-1', '__MXU_KILLPROC__', { process_name: 'example.exe' }, {
      switchOverrides: { __MXU_KILLPROC_SELF_OPTION__: false },
    });
    store.addMxuSpecialTask('tab-1', '__MXU_SLEEP__', { sleep_time: '47' });
    store.addMxuSpecialTask('tab-1', '__MXU_WAITUNTIL__', { target_time: '17:35' });
    store.addMxuSpecialTask('tab-1', '__MXU_NOTIFY__', { title: 'Reminder', body: 'Done' });
    store.addMxuSpecialTask('tab-1', '__MXU_LAUNCH__', { program: 'demo.exe', args: '--sample' });
    store.addMxuSpecialTask('tab-1', '__MXU_WEBHOOK__', { url: 'https://example.invalid/test' });
    const before = useAppStore.getState().instances[0].selectedTasks;
    store.removeInstance('tab-1');
    if (reload) {
      await flushSaveConfigAsync();
      store.importConfig(h.saved.at(-1)!.config as unknown as MxuConfig);
    }

    const reopenedId = store.reopenRecentlyClosed('tab-1');
    const reopened = useAppStore.getState().instances.find((i) => i.id === reopenedId)!;
    const tasks = reopened.selectedTasks;
    const parameters = (taskName: string, entry: string) => {
      const task = tasks.find((t) => t.taskName === taskName)!;
      return JSON.parse(generateTaskPipelineOverride(task, TEST_INTERFACE))[0][entry].custom_action_param;
    };
    expect.soft(parameters('__MXU_POWER__', 'MXU_POWER')).toEqual({ power_action: 'mute' });
    expect.soft(parameters('__MXU_KILLPROC__', 'MXU_KILLPROC')).toEqual({
      kill_self: false, process_name: 'example.exe',
    });
    expect(tasks.map((t) => t.optionValues)).toEqual(before.map((t) => t.optionValues));
  });

  it('still discards obsolete project options on reopening an ordinary task', () => {
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setTaskOptionValue('tab-1', 'task-1', 'Removed', { type: 'switch', value: true });
    store.removeInstance('tab-1');
    const id = store.reopenRecentlyClosed('tab-1');
    const reopened = useAppStore.getState().instances.find((i) => i.id === id)!;
    expect(reopened.selectedTasks[0].optionValues).toEqual({});
  });

  it('also migrates recently closed flows and preserves mixed schedules on restore', () => {
    const config = makeConfig();
    config.recentlyClosed = [
      { id: 'old', name: 'old', closedAt: 1, tasks: [spot, close], schedulePolicies: [policy] },
      { id: 'mixed', name: 'mixed', closedAt: 2, tasks: [spot, ...config.instances[1].tasks, close], schedulePolicies: [policy] },
    ];
    const store = useAppStore.getState();
    expect(store.importConfig(config)).toEqual(['old', 'mixed']);
    const oldId = store.reopenRecentlyClosed('old');
    const mixedId = store.reopenRecentlyClosed('mixed');
    const tabs = useAppStore.getState().instances;
    const old = tabs.find((tab) => tab.id === oldId)!;
    const mixed = tabs.find((tab) => tab.id === mixedId)!;
    expect(old.selectedTasks.some((t) => t.enabled)).toBe(false);
    expect(old.schedulePolicies?.[0].enabled).toBe(false);
    expect(mixed.selectedTasks.map((t) => t.taskName)).toEqual(['fishing_coastal', 'close_game']);
    expect(mixed.schedulePolicies).toEqual([policy]);
  });

  it.each([
    { savedSpot: false, spotOn: true, workOn: false, keep: false },
    { savedSpot: true, spotOn: true, workOn: true, keep: true },
    { savedSpot: true, spotOn: false, workOn: false, keep: true },
  ])('migrates schedules using the active controller (spot=$spotOn, work=$workOn)', ({ savedSpot, spotOn, workOn, keep }) => {
    useAppStore.setState({ projectInterface: {
      ...TEST_INTERFACE,
      task: [...TEST_INTERFACE.task, { name: 'close_game', entry: 'MaaPetit_CloseGame' }],
    } });
    const config = makeConfig();
    const flow = config.instances[0];
    flow.tasks = [
      { ...spot, enabled: savedSpot, enabledByController: { win32_ctrl: spotOn } },
      { ...flow.tasks[0], enabled: false, enabledByController: { win32_ctrl: workOn } },
      { ...close, enabledByController: { win32_ctrl: true } },
    ];
    flow.schedulePolicies = [policy];
    config.recentlyClosed = [{ ...flow, id: 'old', controllerName: undefined, closedAt: 1 }];
    const store = useAppStore.getState();
    store.importConfig(config);
    const reopened = store.reopenRecentlyClosed('old');
    const tabs = useAppStore.getState().instances;
    for (const id of [flow.id, reopened]) {
      const tab = tabs.find((item) => item.id === id)!;
      expect(tab.schedulePolicies?.[0].enabled).toBe(keep);
      expect(tab.selectedTasks.map((task) => [task.taskName, task.enabled])).toEqual([
        ['daily_reward', workOn], ['close_game', keep],
      ]);
    }
  });

  it('leaves independent schedules unchanged when spot fishing was already unchecked', () => {
    const config = makeConfig();
    config.instances[0].tasks = [{ ...spot, enabled: false }, close];
    config.instances[0].schedulePolicies = [policy];
    useAppStore.setState({ projectInterface: {
      ...TEST_INTERFACE,
      task: [...TEST_INTERFACE.task, { name: 'close_game', entry: 'MaaPetit_CloseGame' }],
    } });
    useAppStore.getState().importConfig(config);
    const migrated = useAppStore.getState().instances[0];
    expect(migrated.schedulePolicies).toEqual([policy]);
    expect(migrated.selectedTasks.map((task) => task.enabled)).toEqual([true]);
  });

  it.each([
    { reason: 'background', constraints: {}, background: true },
    { reason: 'controller', constraints: { controller: ['other'] }, background: false },
    { reason: 'resource', constraints: { resource: ['other'] }, background: false },
    { reason: 'developer', constraints: { developer_only: true }, background: false },
  ])('pauses a migrated flow with only $reason-incompatible work', ({ constraints, background }) => {
    const pi: ProjectInterface = {
      ...TEST_INTERFACE,
      task: [{ name: 'fishing_coastal', entry: 'CoastalFishing', ...constraints }],
    };
    const flow = {
      tasks: [spot, ...makeConfig().instances[1].tasks, close], schedulePolicies: [policy],
    };
    const result = migrateSpotFlow(flow, {
      projectInterface: pi, devMode: false,
      globalOptionValues: { FocusLostBehavior: { type: 'select', caseName: background ? 'Background' : 'Pause' } },
    });
    expect(result.tasks.map((t) => [t.taskName, t.enabled])).toEqual([
      ['fishing_coastal', true], ['close_game', false],
    ]);
    expect(result.schedulePolicies?.[0].enabled).toBe(false);
  });

  it('protects new and existing tabs when importing a shared spot-only queue', () => {
    const config = makeConfig();
    config.instances[0].schedulePolicies = [policy];
    useAppStore.getState().importConfig(config);
    const payload = {
      selectedTasks: [spot, { ...close, enabledByController: { win32_ctrl: true } }],
      preActions: [{ id: 'launch', enabled: true, program: 'start', args: '', waitForExit: false, skipIfRunning: true, useCmd: false }],
    };
    for (const id of [undefined, 'tab-1']) {
      const result = migrateSharedTab(payload, useAppStore.getState(), id);
      expect(result.migrated).toBe(true);
      expect(result.payload.selectedTasks).toEqual([{ ...close, enabled: false }]);
      expect(result.payload.preActions?.[0].enabled).toBe(false);
      expect(result.schedulePolicies?.[0].enabled).toBe(id ? false : undefined);
    }
    expect(payload.selectedTasks[1].enabled).toBe(true);
  });

  it('pauses a shared spot queue when its remaining work is disabled on the selected controller', () => {
    const work = { ...makeConfig().instances[0].tasks[0], enabledByController: { win32_ctrl: false, other: true } };
    const result = migrateSharedTab({ selectedTasks: [spot, work, close] }, useAppStore.getState());
    expect(result.payload.selectedTasks.map((t) => t.enabled)).toEqual([false, false]);
    expect(result.payload.selectedTasks[0].enabledByController).toEqual(work.enabledByController);
    expect(work.enabled).toBe(true);
  });

  it('keeps runnable work in shared tabs and does not touch unrelated imports', () => {
    const tasks = makeConfig().instances[1].tasks;
    const state = useAppStore.getState();
    const result = migrateSharedTab({ selectedTasks: [spot, ...tasks, close] }, state);
    expect(result.payload.selectedTasks).toEqual([...tasks, close]);
    expect(migrateSharedTab({ selectedTasks: [close] }, state).migrated).toBe(false);
  });

  it('does not write back a migration received from another client', async () => {
    setTauriEnv(true);
    const config = makeConfig();
    config.instances[0].tasks = [spot];
    config.instances[0].schedulePolicies = [policy];
    useAppStore.getState().setConfigPersistenceReady(true);
    useAppStore.getState().importConfig(config, { preserveLocalState: true });
    expect(useAppStore.getState().instances[0].schedulePolicies?.[0].enabled).toBe(false);
    await flushSaveConfigAsync();
    expect(h.saved).toHaveLength(0);
  });

  it('defaults legacy overlays to protected and persists their capture settings independently', async () => {
    const config = makeConfig();
    const { importConfig, setFishingOverlay, setDebugOverlay } = useAppStore.getState();
    importConfig(config);
    useAppStore.getState().setConfigPersistenceReady(true);
    expect(useAppStore.getState().debugOverlay.antiCapture).toBe(true);
    expect(useAppStore.getState().fishingOverlay.antiCapture).toBe(true);
    setFishingOverlay({ antiCapture: false });
    expect(useAppStore.getState().debugOverlay.antiCapture).toBe(true);
    await flushSaveConfigAsync();
    expect(h.saved).toHaveLength(1);
    const saved = h.saved[0].config as unknown as MxuConfig;
    setDebugOverlay({ antiCapture: false });
    setFishingOverlay({ antiCapture: true });
    expect(useAppStore.getState().debugOverlay.antiCapture).toBe(false);
    expect(useAppStore.getState().fishingOverlay.antiCapture).toBe(true);
    importConfig(saved);
    expect(useAppStore.getState().debugOverlay.antiCapture).toBe(true);
    expect(useAppStore.getState().fishingOverlay.antiCapture).toBe(false);
  });

  it('does not echo saveConfig when applying external config-changed via importConfig', async () => {
    setTauriEnv(false);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(0);

    // Simulate receiving config-changed from Desktop Client with updated task enabled state
    const remoteUpdate = makeConfig({
      instances: [
        {
          id: 'tab-1',
          name: '日常领奖',
          controllerName: 'win32_ctrl',
          resourceName: 'default_res',
          tasks: [
            {
              id: 'task-1',
              taskName: 'daily_reward',
              enabled: false,
              optionValues: {},
              expanded: true,
            },
          ],
        },
        makeConfig().instances[1],
      ],
    });
    useAppStore.getState().importConfig(remoteUpdate, { preserveLocalState: true });

    await vi.advanceTimersByTimeAsync(1500);
    expect(h.saved).toHaveLength(0);
    expect(useAppStore.getState().instances[0].selectedTasks[0].enabled).toBe(false);
  });

  it('keeps one-shot tasks in the source queue only when duplicating a flow', () => {
    const config = makeConfig();
    config.instances[0].tasks.push(config.instances[1].tasks[0]);
    config.instances.pop();
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setTaskRunOnce('tab-1', 'task-2', true);
    const copyId = store.duplicateInstance('tab-1');

    const [source, copy] = useAppStore.getState().instances;
    expect(copy.id).toBe(copyId);
    expect(copy.selectedTasks.map((task) => task.taskName)).toEqual(['daily_reward', 'fishing_coastal']);
    expect(filterTasksForRun(copy.selectedTasks).map((task) => task.taskName)).toEqual(['daily_reward']);
    expect(filterTasksForRun(source.selectedTasks)).toHaveLength(2);
    store.clearAllTaskRunOnce('tab-1');
    expect(filterTasksForRun(useAppStore.getState().instances[0].selectedTasks)).toHaveLength(1);
  });

  it('starts a duplicate of a running flow idle without inheriting the active run', () => {
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    const running = { isRunning: true, activeRunId: 'run-1', activeRunStartedAt: 42, runFrameSize: '1280×720' };
    store.updateInstance('tab-1', running);
    store.duplicateInstance('tab-1');

    expect(useAppStore.getState().instances[0]).toMatchObject(running);
    const copy = store.getActiveInstance()!;
    expect(copy.isRunning).toBe(false);
    expect(copy.activeRunId).toBeUndefined();
    expect(copy.activeRunStartedAt).toBeUndefined();
    expect(copy.runFrameSize).toBeUndefined();
  });

  it('deep-clones schedulePolicies with fresh ids and disabled state when duplicating a flow', () => {
    const store = useAppStore.getState();
    const config = makeConfig();
    config.instances[0].schedulePolicies = [
      { id: 'policy-1', name: 'Morning', enabled: true, weekdays: [1, 3, 5], times: ['08:00', '09:30'] },
      { id: 'policy-2', name: 'Evening', enabled: true, weekdays: [0, 6], times: ['20:00'], endTimes: { '20:00': '01:00' } },
    ];
    store.importConfig(config);

    const copyId = store.duplicateInstance('tab-1');
    const source = useAppStore.getState().instances.find((inst) => inst.id === 'tab-1')!;
    const copy = useAppStore.getState().instances.find((inst) => inst.id === copyId)!;

    expect(copy.schedulePolicies).toHaveLength(2);
    expect(copy.schedulePolicies).not.toBe(source.schedulePolicies);
    const sourceIds = new Set(source.schedulePolicies!.map((p) => p.id));
    const copyIds = new Set(copy.schedulePolicies!.map((p) => p.id));
    expect(copyIds.size).toBe(2);

    expect(copy.schedulePolicies![1].endTimes).toEqual({ '20:00': '01:00' });
    expect(copy.schedulePolicies![1].endTimes).not.toBe(source.schedulePolicies![1].endTimes);
    copy.schedulePolicies!.forEach((copiedPolicy, index) => {
      const sourcePolicy = source.schedulePolicies![index];
      expect(copiedPolicy).not.toBe(sourcePolicy);
      expect(sourceIds.has(copiedPolicy.id)).toBe(false);
      expect(copiedPolicy.enabled).toBe(false);
      expect(sourcePolicy.enabled).toBe(true);
      expect(copiedPolicy.name).toBe(sourcePolicy.name);
      expect(copiedPolicy.weekdays).toEqual(sourcePolicy.weekdays);
      expect(copiedPolicy.weekdays).not.toBe(sourcePolicy.weekdays);
      expect(copiedPolicy.times).toEqual(sourcePolicy.times);
      expect(copiedPolicy.times).not.toBe(sourcePolicy.times);
    });

    copy.schedulePolicies![0].name = 'Changed';
    copy.schedulePolicies![0].weekdays.push(2);
    copy.schedulePolicies![0].times.push('12:00');
    expect(source.schedulePolicies![0]).toEqual({
      id: 'policy-1',
      name: 'Morning',
      enabled: true,
      weekdays: [1, 3, 5],
      times: ['08:00', '09:30'],
    });
  });

  it('keeps schedulePolicies undefined when duplicating a flow without schedule policies', () => {
    const store = useAppStore.getState();
    const config = makeConfig();
    delete config.instances[0].schedulePolicies;
    store.importConfig(config);

    const copyId = store.duplicateInstance('tab-1');
    const source = useAppStore.getState().instances.find((inst) => inst.id === 'tab-1')!;
    const copy = useAppStore.getState().instances.find((inst) => inst.id === copyId)!;

    expect(source.schedulePolicies).toBeUndefined();
    expect(copy.schedulePolicies).toBeUndefined();
  });

  it('restores a scheduled run on reconnect without echoing runtime state to config', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    useAppStore.getState().updateInstance('tab-1', {
      isRunning: true, activeRunId: 'previous', runFrameSize: '1280×720',
    });
    useAppStore.getState().importConfig(makeConfig(), { preserveLocalState: true });
    expect(useAppStore.getState().instances[0].runFrameSize).toBe('1280×720');

    useAppStore.getState().restoreBackendStates({
      instances: {
        'tab-1': {
          connected: true,
          resourceLoaded: true,
          taskerInited: true,
          isRunning: true,
          activeRun: { id: 'run-1', policy: 'daily', startedAt: 42, trigger: 'schedule' },
          taskRunState: {
            statuses: { 'task-1': 'running' },
            mappings: { '101': 'task-1' },
            pendingTaskIds: [101],
            currentTaskIndex: 0,
            overallStatus: null,
          },
        },
      },
      cachedAdbDevices: [],
      cachedWin32Windows: [],
      cachedWlrootsSockets: [],
      cachedGamescopeInstances: [],
    });

    expect(useAppStore.getState().instances[0].isRunning).toBe(true);
    expect(useAppStore.getState().instances[0].activeRunId).toBe('run-1');
    expect(useAppStore.getState().instances[0].runFrameSize).toBeUndefined();
    expect(useAppStore.getState().scheduleExecutions['tab-1']).toEqual({
      policyName: 'daily', startTime: 42,
    });
    useAppStore.getState().importConfig(makeConfig(), { preserveLocalState: true });
    expect(useAppStore.getState().instances[0].activeRunId).toBe('run-1');
    expect(hasPendingConfigSave()).toBe(false);

    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(0);
  });

  it('preserves local active tab, open AddTaskPanel, and runOnce during external config sync', () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    // User switches to tab-2, opens "+ 添加任务", and marks task-2 as runOnce
    useAppStore.getState().setActiveInstance('tab-2');
    useAppStore.getState().setShowAddTaskPanel(true);
    useAppStore.getState().setTaskRunOnce('tab-2', 'task-2', true);

    // External config arrives still pointing lastActiveInstanceId to tab-1
    const remoteConfig = makeConfig({
      lastActiveInstanceId: 'tab-1',
    });
    remoteConfig.instances[0].name = '日常领奖（远端改名）';

    useAppStore.getState().importConfig(remoteConfig, { preserveLocalState: true });

    const afterSync = useAppStore.getState();
    expect(afterSync.activeInstanceId).toBe('tab-2');
    expect(afterSync.showAddTaskPanel).toBe(true);
    expect(afterSync.instances[0].name).toBe('日常领奖（远端改名）');
    expect(afterSync.instances[1].selectedTasks[0].runOnce).toBe(true);

    // If the currently viewed tab-2 is deleted remotely, gracefully fall back to remaining tab
    const remoteDeletedTab2 = makeConfig({
      instances: [remoteConfig.instances[0]],
      lastActiveInstanceId: 'tab-1',
    });
    useAppStore.getState().importConfig(remoteDeletedTab2, { preserveLocalState: true });
    expect(useAppStore.getState().activeInstanceId).toBe('tab-1');
  });

  it.each(['daily_reward', '__MXU_SLEEP__', '__MXU_PRETASK__prepare'])(
    'keeps one-shot and panel state in the original flow when task IDs repeat (%s)',
    (taskName) => {
      useAppStore.setState({ projectInterface: { ...TEST_INTERFACE, pretask: { name: 'prepare', exec: 'prepare' } } });
      const config = makeConfig();
      for (const instance of config.instances) {
        instance.tasks = [{ id: 'shared', taskName, enabled: false, expanded: false, optionValues: {} }];
      }
      const store = useAppStore.getState();
      store.importConfig(config);
      store.setTaskRunOnce('tab-1', 'shared', true);
      store.toggleTaskExpanded('tab-1', 'shared');
      store.toggleOptionCollapsed('tab-1', 'shared', 'group');

      config.instances.reverse();
      config.instances[1].tasks[0].customName = 'Renamed';
      store.importConfig(config, { preserveLocalState: true });

      const [other, original] = useAppStore.getState().instances;
      expect(filterTasksForRun(other.selectedTasks)).toEqual([]);
      expect(other.selectedTasks[0].expanded).toBe(false);
      expect(other.selectedTasks[0].collapsedOptions).toBeUndefined();
      expect(filterTasksForRun(original.selectedTasks)).toMatchObject([{
        taskName, customName: 'Renamed', runOnce: true, expanded: true, collapsedOptions: { group: true },
      }]);
    },
  );

  it('does not transfer a one-shot selection or panel state to a different task reusing the ID', () => {
    const config = makeConfig();
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setTaskRunOnce('tab-1', 'task-1', true);
    store.toggleOptionCollapsed('tab-1', 'task-1', 'old');
    config.instances[0].tasks[0] = {
      ...config.instances[1].tasks[0], id: 'task-1', enabled: false, collapsedOptions: { new: true },
    };
    store.importConfig(config, { preserveLocalState: true });

    const tasks = useAppStore.getState().instances[0].selectedTasks;
    expect(filterTasksForRun(tasks)).toEqual([]);
    expect(tasks[0]).toMatchObject({ taskName: 'fishing_coastal', expanded: false, collapsedOptions: { new: true } });
  });

  it('preserves the same start_game task through a legacy name migration only on hot sync', () => {
    useAppStore.setState({
      projectInterface: { ...TEST_INTERFACE, task: [...TEST_INTERFACE.task, { name: 'start_game', entry: 'Start' }] },
    });
    const config = makeConfig();
    const task = config.instances[0].tasks[0];
    task.taskName = 'start_game';
    task.enabled = false;
    const store = useAppStore.getState();
    store.importConfig(config);
    store.setTaskRunOnce('tab-1', task.id, true);
    task.taskName = '__MXU_PRETASK__start_game_macos';
    store.importConfig(config, { preserveLocalState: true });
    expect(useAppStore.getState().instances[0].selectedTasks[0]).toMatchObject({ taskName: 'start_game', runOnce: true });
    store.importConfig(config);
    expect(filterTasksForRun(useAppStore.getState().instances[0].selectedTasks)).toEqual([]);
  });

  it('isolates WebUI tab switching into localStorage without triggering backend config saves', async () => {
    setTauriEnv(false);
    useAppStore.getState().importConfig(makeConfig({ lastActiveInstanceId: 'tab-1' }));
    useAppStore.getState().setConfigPersistenceReady(true);

    useAppStore.setState({ dataPath: '' });
    // Clicking tab-2 on WebUI stores preference locally and does NOT trigger saveConfig
    useAppStore.getState().setActiveInstance('tab-2');
    expect(useAppStore.getState().activeInstanceId).toBe('tab-2');
    expect(loadWebUILayout()?.lastActiveInstanceId).toBe('tab-2');

    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(0);

    // When WebUI makes a real task edit, backend's lastActiveInstanceId ('tab-1') is preserved
    useAppStore.getState().toggleTaskEnabled('tab-2', 'task-2');
    expect(hasPendingConfigSave()).toBe(true);

    await vi.advanceTimersByTimeAsync(600);
    expect(h.saved).toHaveLength(1);
    expect(h.saved[0].config.lastActiveInstanceId).toBe('tab-1');

    // Simulating WebUI page reload (cold-start importConfig without preserveLocalState) restores WebUI's own tab-2
    useAppStore.setState({ configPersistenceReady: false, activeInstanceId: null, instances: [] });
    useAppStore.getState().importConfig(makeConfig({ lastActiveInstanceId: 'tab-1' }));
    expect(useAppStore.getState().activeInstanceId).toBe('tab-2');
  });

  it('persists Desktop tab switching and flushes pending edits only when dirty on unload', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig({ lastActiveInstanceId: 'tab-1' }));
    useAppStore.getState().setConfigPersistenceReady(true);

    // Clean state: flushPendingConfig returns null so beforeunload will not overwrite remote edits
    expect(hasPendingConfigSave()).toBe(false);
    expect(flushPendingConfig()).toBeNull();

    // Desktop switches to tab-2 -> schedules dirty save
    useAppStore.getState().setActiveInstance('tab-2');
    expect(hasPendingConfigSave()).toBe(true);

    // Flushing before the 500ms timer fires returns the dirty snapshot once and cancels the timer
    const flushed = flushPendingConfig();
    expect(flushed).not.toBeNull();
    expect(flushed?.lastActiveInstanceId).toBe('tab-2');
    expect(hasPendingConfigSave()).toBe(false);

    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(0);
  });

  it('serializes overlapping saves, coalesces edits during an in-flight write, and keeps hasPendingConfigSave true until settled', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig({ lastActiveInstanceId: 'tab-1' }));
    useAppStore.getState().setConfigPersistenceReady(true);

    let inFlight = 0;
    let maxInFlight = 0;
    let releaseFirstSave!: () => void;
    let firstSaveStarted!: () => void;
    const firstSaveStartedPromise = new Promise<void>((res) => {
      firstSaveStarted = res;
    });
    const firstSaveGate = new Promise<void>((res) => {
      releaseFirstSave = res;
    });

    h.saveImpl = async (dataPath, config, projectName) => {
      inFlight++;
      maxInFlight = Math.max(maxInFlight, inFlight);
      try {
        if (h.saved.length === 0) {
          firstSaveStarted();
          await firstSaveGate;
        }
        h.saved.push({ dataPath, config, projectName });
        return true;
      } finally {
        inFlight--;
      }
    };

    // Edit 1 -> wait for 500ms debounce to start the first async save.
    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(500);
    await firstSaveStartedPromise;

    // While save 1 is in flight, hasPendingConfigSave must stay true so external sync won't clobber local state.
    expect(hasPendingConfigSave()).toBe(true);

    // Rapid edits while save 1 is still writing, then request an immediate async flush.
    useAppStore.getState().setLanguage('en-US');
    useAppStore.getState().setLanguage('ja-JP');

    let flushDone = false;
    const flushPromise = flushSaveConfigAsync().then(() => {
      flushDone = true;
    });

    await Promise.resolve();
    expect(flushDone).toBe(false);
    expect(maxInFlight).toBe(1);

    releaseFirstSave();
    await flushPromise;

    expect(flushDone).toBe(true);
    expect(maxInFlight).toBe(1);
    expect(hasPendingConfigSave()).toBe(false);
    expect(h.saved).toHaveLength(2);
    expect((h.saved[0].config.settings as Record<string, unknown>).theme).toBe('light');
    expect((h.saved[1].config.settings as Record<string, unknown>).language).toBe('ja-JP');
  });

  it.each([true, false])('immediately persists reminder revocations during a slow save (desktop=%s)', async desktop => {
    setTauriEnv(desktop);
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setConfigPersistenceReady(true);
    store.setExplorationFeature('AssistFertilizerReminder', true);
    expect(h.saved).toHaveLength(1);
    await flushSaveConfigAsync();

    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    h.saveImpl = async (dataPath, config, projectName) => {
      h.saved.push({ dataPath, config, projectName });
      await gate;
      return true;
    };
    store.setExternalNotificationDelivery({ enable: true });
    expect(h.saved).toHaveLength(2);
    store.setExplorationFeature('AssistFertilizerReminder', false);
    store.setExplorationFeature('AssistFertilizerReminder', true);
    store.setExternalNotificationDelivery({ enable: false });
    store.setExternalNotificationDelivery({ enable: true });
    expect(h.saved).toHaveLength(2);
    release();
    await flushSaveConfigAsync();
    expect(h.saved.map(({ config }) => {
      const settings = config.settings as MxuConfig['settings'];
      return [settings.exploration?.AssistFertilizerReminder, settings.externalNotification?.delivery.enable];
    })).toEqual([[true, false], [true, true], [false, false], [true, true]]);
    expect(hasPendingConfigSave()).toBe(false);
  });

  const original = { type: 'qqBot' as const, id: 'qq', appId: '123', appSecret: 'old', userOpenid: 'original' };
  const paired = { ...original, appSecret: 'fixture', userOpenid: 'new' };

  async function prepareChannel(desktop: boolean) {
    setTauriEnv(desktop);
    const store = useAppStore.getState();
    store.importConfig(makeConfig());
    store.setConfigPersistenceReady(true);
    store.addExternalNotificationConfig(original);
    await flushSaveConfigAsync();
    return store;
  }

  it.each([true, false])('keeps the previous recipient until the host accepts the new one (desktop=%s)', async desktop => {
    const store = await prepareChannel(desktop);
    const pending = Promise.withResolvers<boolean>();
    const uploads: unknown[] = [];
    h.saveImpl = async (_, config) => {
      uploads.push((config.settings as MxuConfig['settings']).externalNotification?.configs[0]);
      return uploads.length === 1 ? pending.promise : true;
    };
    const save = commitPairedChannel(original, paired, () => true);
    expect(uploads).toEqual([expect.objectContaining(paired)]);
    expect(useAppStore.getState().externalNotification.configs[0]).toBe(original);
    store.setFishingOverlay({ antiCapture: false });
    const flush = flushSaveConfigAsync();
    pending.resolve(false);
    expect(await save).toBe(false);
    await flush;
    expect(uploads[1]).toMatchObject(original);
    expect(useAppStore.getState().externalNotification.configs[0]).toBe(original);
    expect(await commitPairedChannel(original, paired, () => true)).toBe(true);
    expect(useAppStore.getState().externalNotification.configs[0]).toBe(paired);
    expect(hasPendingConfigSave()).toBe(false);
  });

  it('requires a host receipt even when re-pairing the same recipient', async () => {
    await prepareChannel(true);
    h.saveImpl = vi.fn(async () => false);
    expect(await commitPairedChannel(original, { ...original }, () => true)).toBe(false);
    expect(h.saveImpl).toHaveBeenCalledTimes(1);
    expect(useAppStore.getState().externalNotification.configs[0]).toBe(original);
  });

  it('reloads the winning host snapshot when a stale pairing is rejected', async () => {
    await prepareChannel(true);
    const config = makeConfig();
    config.settings.externalNotification = {
      ...useAppStore.getState().externalNotification,
      configs: [{ ...original, userOpenid: 'other' }],
    };
    h.loadImpl = async () => ({ config: { ...config }, lockedSecrets: [] });
    h.saveImpl = async () => ({ ok: false, errorKind: 'staleDegradedView' });
    expect(await commitPairedChannel(original, paired, () => true)).toBe(false);
    expect(useAppStore.getState().externalNotification.configs[0]).toMatchObject({ userOpenid: 'other' });
    expect(hasPendingConfigSave()).toBe(false);
  });

  it('flushes an edit that superseded a pairing commit without overwriting the edit', async () => {
    const store = await prepareChannel(true);
    const pending = Promise.withResolvers<boolean>();
    h.saveImpl = () => pending.promise;
    const save = commitPairedChannel(original, paired, () => true);
    const edited = { ...original, enabled: false };
    store.updateExternalNotificationConfig(original.id, edited);
    h.saveImpl = null;
    pending.resolve(true);
    expect(await save).toBe(false);
    expect(useAppStore.getState().externalNotification.configs[0]).toBe(edited);
    expect(h.saved.at(-1)?.config.settings).toMatchObject({ externalNotification: { configs: [edited] } });
  });

  it('drops a cancelled pairing queued behind another save', async () => {
    const store = await prepareChannel(false);
    const pending = Promise.withResolvers<boolean>();
    h.saveImpl = vi.fn(() => pending.promise);
    store.updateExternalNotificationConfig(original.id, { ...original, enabled: false });
    const flush = flushSaveConfigAsync();
    let active = true;
    const draft = useAppStore.getState().externalNotification.configs[0];
    const save = commitPairedChannel(draft, paired, () => active);
    active = false;
    pending.resolve(true);
    await flush;
    expect(await save).toBe(false);
    expect(h.saveImpl).toHaveBeenCalledTimes(1);
  });

  it('waits for an already in-flight debounced save before flushSaveConfigAsync or credential updates proceed', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    const events: string[] = [];
    let releaseFirstSave!: () => void;
    let firstSaveStarted!: () => void;
    const firstSaveStartedPromise = new Promise<void>((res) => {
      firstSaveStarted = res;
    });
    const firstSaveGate = new Promise<void>((res) => {
      releaseFirstSave = res;
    });

    h.saveImpl = async (dataPath, config, projectName) => {
      events.push('save:start');
      if (h.saved.length === 0) {
        firstSaveStarted();
        await firstSaveGate;
      }
      h.saved.push({ dataPath, config, projectName });
      events.push('save:done');
      return true;
    };

    // Edit -> debounce fires, clearing saveTimeout while saveConfig is still in flight.
    useAppStore.getState().setWebServerPort(18080);
    await vi.advanceTimersByTimeAsync(500);
    await firstSaveStartedPromise;

    let asyncFlushResolved = false;
    const asyncFlushPromise = flushSaveConfigAsync().then(() => {
      asyncFlushResolved = true;
      events.push('flush:done');
    });

    let credResolved = false;
    const credPromise = useAppStore.getState().saveMirrorChyanCdk('MY_TEST_CDK_9999').then(() => {
      credResolved = true;
      events.push('cred:done');
    });

    await Promise.resolve();
    await Promise.resolve();
    expect(asyncFlushResolved).toBe(false);
    expect(credResolved).toBe(false);
    expect(h.credentialCalls).toHaveLength(0);

    releaseFirstSave();
    await Promise.all([asyncFlushPromise, credPromise]);

    expect(asyncFlushResolved).toBe(true);
    expect(credResolved).toBe(true);
    expect(h.credentialCalls).toHaveLength(1);
    // The in-flight save must complete BEFORE flush resolves and BEFORE credential write completes.
    expect(events.indexOf('save:done')).toBeLessThan(events.indexOf('flush:done'));
    expect(events.indexOf('save:done')).toBeLessThan(events.indexOf('cred:done'));
  });

  it('persists edits made while a save with lockedSecrets is in flight', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    let releaseFirstSave!: () => void;
    let firstSaveStarted!: () => void;
    const firstSaveStartedPromise = new Promise<void>((res) => {
      firstSaveStarted = res;
    });
    const firstSaveGate = new Promise<void>((res) => {
      releaseFirstSave = res;
    });
    let saveCount = 0;

    h.saveImpl = async (dataPath, config, projectName) => {
      saveCount++;
      if (saveCount === 1) {
        firstSaveStarted();
        await firstSaveGate;
      }
      h.saved.push({ dataPath, config, projectName });
      return { ok: true, lockedSecrets: [] };
    };

    useAppStore.getState().setWebServerPort(18081);
    await vi.advanceTimersByTimeAsync(500);
    await firstSaveStartedPromise;

    // 保存请求在途期间产生的新编辑不能被当成已落盘
    useAppStore.getState().setTheme('light');
    releaseFirstSave();
    await flushSaveConfigAsync();

    expect(saveCount).toBe(2);
    const last = h.saved[h.saved.length - 1].config as { settings: { theme: string } };
    expect(last.settings.theme).toBe('light');
    expect(hasPendingConfigSave()).toBe(false);
  });

  it.each([true, false])('uses committed slots across two filtered saves (desktop=%s)', async desktop => {
    setTauriEnv(desktop);
    const initial = makeConfig();
    initial.settings.externalNotification = {
      delivery: { enable: true },
      configs: [null, { type: 'customWebhook', id: 'remove' }, { type: 'customWebhook', id: '' }],
    } as unknown as NonNullable<MxuConfig['settings']['externalNotification']>;
    useAppStore.getState().importConfig(initial);
    useAppStore.getState().setConfigPersistenceReady(true);
    const uploaded: number[] = [];
    h.saveImpl = async (_, config) => {
      const { externalNotification } = config.settings as {
        externalNotification: { configs: Array<{ legacyChannelIndex: number }> };
      };
      uploaded.push(externalNotification.configs[0].legacyChannelIndex);
      return { ok: true, lockedSecrets: [], notificationChannelSlots: [1] };
    };
    useAppStore.getState().removeExternalNotificationConfig('remove');
    await flushSaveConfigAsync();
    expect(useAppStore.getState().externalNotification.configs[0].id).toBe(makeLegacyChannelId(1));
    expect(hasPendingConfigSave()).toBe(false);
    useAppStore.getState().setExternalNotificationDelivery({ sendWhenError: false });
    await flushSaveConfigAsync();
    expect(uploaded).toEqual([2, 1]);
    expect(useAppStore.getState().externalNotification.configs[0].id).toBe(makeLegacyChannelId(1));
    expect(hasPendingConfigSave()).toBe(false);
  });

  it('does not advance the persisted baseline when saveConfig returns false, allowing a subsequent retry', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    let attempt = 0;
    h.saveImpl = async (dataPath, config, projectName) => {
      attempt++;
      if (attempt === 1) {
        return false;
      }
      h.saved.push({ dataPath, config, projectName });
      return true;
    };

    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(500);
    expect(attempt).toBe(1);
    expect(h.saved).toHaveLength(0);

    await flushSaveConfigAsync();
    expect(attempt).toBe(2);
    expect(h.saved).toHaveLength(1);
    expect((h.saved[0].config.settings as Record<string, unknown>).theme).toBe('light');
  });

  it('drains newer queued snapshots after an in-flight save returns false', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    let attempt = 0;
    let releaseFirstSave!: () => void;
    let firstSaveStarted!: () => void;
    const firstSaveStartedPromise = new Promise<void>((res) => {
      firstSaveStarted = res;
    });
    const firstSaveGate = new Promise<void>((res) => {
      releaseFirstSave = res;
    });

    h.saveImpl = async (dataPath, config, projectName) => {
      attempt++;
      if (attempt === 1) {
        firstSaveStarted();
        await firstSaveGate;
        return false;
      }
      h.saved.push({ dataPath, config, projectName });
      return true;
    };

    // Edit 1 starts saving and stays in flight.
    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(500);
    await firstSaveStartedPromise;

    // While save 1 is in flight, Edit 2 occurs and its debounce fires (consuming saveTimeout).
    useAppStore.getState().setLanguage('en-US');
    await vi.advanceTimersByTimeAsync(500);

    // Save 1 fails; without any extra edits or manual flushes, the queue must still drain
    // the newer queued snapshot instead of dropping it.
    releaseFirstSave();
    await vi.waitFor(() => {
      expect(attempt).toBe(2);
      expect(hasPendingConfigSave()).toBe(false);
    });

    expect(h.saved).toHaveLength(1);
    expect((h.saved[0].config.settings as Record<string, unknown>).theme).toBe('light');
    expect((h.saved[0].config.settings as Record<string, unknown>).language).toBe('en-US');
  });

  it('does not loop endlessly when a queued flush targets the exact same failed snapshot', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    let attempt = 0;
    let releaseFirstSave!: () => void;
    let firstSaveStarted!: () => void;
    const firstSaveStartedPromise = new Promise<void>((res) => {
      firstSaveStarted = res;
    });
    const firstSaveGate = new Promise<void>((res) => {
      releaseFirstSave = res;
    });

    h.saveImpl = async (dataPath, config, projectName) => {
      attempt++;
      if (attempt === 1) {
        firstSaveStarted();
        await firstSaveGate;
        return false;
      }
      h.saved.push({ dataPath, config, projectName });
      return true;
    };

    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(500);
    await firstSaveStartedPromise;

    // Queue an immediate flush without changing state while save 1 is still in flight.
    const flushPromise = flushSaveConfigAsync();
    releaseFirstSave();
    await expect(flushPromise).rejects.toThrow('Failed to persist host configuration');

    // Must not spin-retry the identical failed snapshot inside the same drain cycle.
    expect(attempt).toBe(1);
    expect(h.saved).toHaveLength(0);
    expect(hasPendingConfigSave()).toBe(false);

    // A later explicit flush can still retry because the persisted baseline did not advance.
    await flushSaveConfigAsync();
    expect(attempt).toBe(2);
    expect(h.saved).toHaveLength(1);
    expect((h.saved[0].config.settings as Record<string, unknown>).theme).toBe('light');
  });

  it('migrates the legacy market source and persists only the game server', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig({ settings: { aggregatorSource: 'gameta_eu' } }));
    expect(useAppStore.getState().gameServer).toBe('eu');
    useAppStore.getState().setConfigPersistenceReady(true);
    await vi.advanceTimersByTimeAsync(1000);
    h.saved.length = 0;
    useAppStore.getState().setGameServer('us');
    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved[0].config.settings).toMatchObject({ gameServer: 'us' });
    expect(h.saved[0].config.settings).not.toHaveProperty('aggregatorSource');
    useAppStore.getState().importConfig(h.saved[0].config as unknown as MxuConfig);
    expect(useAppStore.getState().gameServer).toBe('us');
  });

  it('persists the click-through preference on its own', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);
    await vi.advanceTimersByTimeAsync(1000);
    h.saved.length = 0;

    // 只切穿透开关、不动任何其它设置，也必须落盘——这是持久化订阅漏项时的典型回归。
    useAppStore.getState().setWindowPin({ clickThrough: true });
    await vi.advanceTimersByTimeAsync(1000);

    expect(h.saved).toHaveLength(1);
    expect((h.saved[0].config.settings as Record<string, unknown>).windowPinClickThrough).toBe(
      true,
    );
  });

  it('saves only the final slider value and restores it without pinning on startup', async () => {
    setTauriEnv(true);
    const { importConfig, setConfigPersistenceReady, setWindowPin } = useAppStore.getState();
    importConfig(makeConfig({ settings: { windowPinClickThrough: true } }));
    setConfigPersistenceReady(true);
    await vi.advanceTimersByTimeAsync(1000);
    h.saved.length = 0;

    setWindowPin({ enabled: true });
    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(0);
    setWindowPin({ opacity: 72 });
    setWindowPin({ opacity: 65 });
    await vi.advanceTimersByTimeAsync(1000);
    expect(h.saved).toHaveLength(1);
    const saved = h.saved[0].config as unknown as MxuConfig;
    expect(saved.settings.windowPinOpacity).toBe(65);

    importConfig(saved);
    expect(useAppStore.getState().windowPin).toEqual({ enabled: false, clickThrough: true, opacity: 65 });
    setWindowPin({ enabled: true });
    expect(pinnedOpacity(useAppStore.getState().windowPin)).toBe(65);
  });

  it('keeps runtime pin state when applying a hot-synced config', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);

    // 桌面端正在置顶并调过透明度
    useAppStore.getState().setWindowPin({ enabled: true, opacity: 55 });
    const before = useAppStore.getState().windowPin;

    // 局域网 WebUI / 后端热同步携带 preserveLocal，不能把正在运行的置顶状态清掉
    useAppStore.getState().importConfig(makeConfig({ settings: { theme: 'light' } }), {
      preserveLocalState: true,
    });

    expect(useAppStore.getState().windowPin).toEqual(before);
    expect(useAppStore.getState().windowPin.enabled).toBe(true);
    expect(useAppStore.getState().windowPin.opacity).toBe(55);
  });

  it('resets runtime pin state on a cold import', async () => {
    setTauriEnv(true);
    useAppStore.getState().setWindowPin({ enabled: true, opacity: 55 });

    // 旧配置没有不透明度偏好，沿用自动值。
    useAppStore.getState().importConfig(makeConfig({ settings: { windowPinClickThrough: false } }));

    const { windowPin } = useAppStore.getState();
    expect(windowPin.enabled).toBe(false);
    expect(windowPin.opacity).toBeUndefined();
    expect(pinnedOpacity(windowPin)).toBe(100);
    expect(windowPin.clickThrough).toBe(false);
  });

  it('keeps edits made while the host is reopening locked fields', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setLockedSecretStatus({ lockedSecrets: [], storeError: 'offline' });
    useAppStore.getState().setConfigPersistenceReady(true);
    h.loadImpl = async () => {
      useAppStore.getState().setTheme('dark');
      return { config: makeConfig({ settings: { theme: 'light' } }) as unknown as Record<string, unknown>, lockedSecrets: [] };
    };
    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(600);
    expect(useAppStore.getState().theme).toBe('dark');
    expect(useAppStore.getState().secretStoreError).toBe('offline');
  });

  it('reloads full config when saveConfig returns staleDegradedView or exits degraded mode', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setLockedSecretStatus({
      lockedSecrets: [
        {
          scope: {
            kind: 'preAction',
            container: 'instances',
            instanceId: 'tab-1',
            actionKey: 'pa-1',
            legacyWithoutId: false,
            index: 0,
          },
          field: 'args',
          reason: 'storeUnavailable',
        },
      ],
      storeError: 'keychain locked',
    });
    useAppStore.getState().setConfigPersistenceReady(true);

    let loadCalls = 0;
    h.loadImpl = async () => {
      loadCalls++;
      return {
        config: makeConfig({ settings: { theme: 'light' } }) as unknown as Record<string, unknown>,
        lockedSecrets: [],
        storeError: null,
      };
    };
    h.saveImpl = async () => ({ ok: false, errorKind: 'staleDegradedView', errorMessage: 'stale' });

    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(600);

    expect(loadCalls).toBe(1);
    expect(useAppStore.getState().lockedSecrets).toEqual([]);
    expect(useAppStore.getState().secretStoreError).toBeNull();
  });

  it.each(['before confirmation', 'during animation'])(
    'keeps a flow that starts running %s, including its runtime state',
    async (stage) => {
      setTauriEnv(true);
      const { importConfig, setConfigPersistenceReady, startTabCloseAnimation, updateInstance } =
        useAppStore.getState();
      importConfig(makeConfig());
      setConfigPersistenceReady(true);

      if (stage === 'during animation') startTabCloseAnimation('tab-1');
      updateInstance('tab-1', { isRunning: true, activeRunId: 'run-1' });
      useAppStore.getState().setInstanceConnectionStatus('tab-1', 'Connected');
      if (stage === 'before confirmation') {
        startTabCloseAnimation('tab-1');
        expect(useAppStore.getState().closingTabIds).toEqual([]);
      }
      await vi.advanceTimersByTimeAsync(1000);

      const state = useAppStore.getState();
      expect(state.getActiveInstance()).toMatchObject({ id: 'tab-1', activeRunId: 'run-1' });
      expect(state.instanceConnectionStatus['tab-1']).toBe('Connected');
      expect(state.closingTabIds).toEqual([]);
      expect(state.recentlyClosed).toEqual([]);
      expect(h.saved).toHaveLength(0);
    },
  );

  it('keeps the last flow when another client removes its sibling during close', () => {
    setTauriEnv(false);
    const { importConfig, startTabCloseAnimation } = useAppStore.getState();
    const config = makeConfig();
    importConfig(config);
    startTabCloseAnimation('tab-1');
    importConfig({ ...config, instances: [config.instances[0]] }, { preserveLocalState: true });
    vi.advanceTimersByTime(1000);

    const state = useAppStore.getState();
    expect(state.getActiveInstance()?.id).toBe('tab-1');
    expect(state.closingTabIds).toEqual([]);
    expect(state.recentlyClosed).toEqual([]);
  });

  it('reserves one open flow across overlapping close requests', () => {
    setTauriEnv(true);
    const { importConfig, startTabCloseAnimation } = useAppStore.getState();
    importConfig(makeConfig());
    for (const id of ['missing', 'tab-1', 'tab-1', 'tab-2']) startTabCloseAnimation(id);

    expect(useAppStore.getState().closingTabIds).toEqual(['tab-1']);
    vi.advanceTimersByTime(1000);
    const state = useAppStore.getState();
    expect(state.getActiveInstance()?.id).toBe('tab-2');
    expect(state.recentlyClosed.map((flow) => flow.id)).toEqual(['tab-1']);
    expect(state.closingTabIds).toEqual([]);
  });

  it('blocks reopenRecentlyClosed immediately after removeInstance and flushes before reset', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setLockedSecretStatus({
      lockedSecrets: [
        {
          scope: {
            kind: 'preAction',
            container: 'instances',
            instanceId: 'tab-2',
            actionKey: 'pa-1',
            legacyWithoutId: false,
            index: 0,
          },
          field: 'args',
          reason: 'keyMissing',
        },
      ],
      storeError: null,
    });
    useAppStore.getState().setConfigPersistenceReady(true);

    // Close tab-2 and immediately attempt to reopen BEFORE 500ms debounce fires
    useAppStore.getState().removeInstance('tab-2');
    expect(useAppStore.getState().reopenRecentlyClosed('tab-2')).toBeNull();

    // Edit theme (within 500ms debounce) then immediately call resetLockedConfigSecrets
    const callOrder: string[] = [];
    h.saveImpl = async (dataPath, config, projectName) => {
      callOrder.push('save');
      h.saved.push({ dataPath, config, projectName });
      return { ok: true, lockedSecrets: useAppStore.getState().lockedSecrets };
    };
    h.resetImpl = async () => {
      callOrder.push('reset');
      return {
        config: makeConfig({ settings: { theme: 'dark' } }) as unknown as Record<string, unknown>,
        lockedSecrets: [],
        storeError: null,
      };
    };

    useAppStore.getState().setTheme('light');
    const ok = await useAppStore.getState().resetLockedConfigSecrets();
    expect(ok).toBe(true);
    expect(callOrder).toEqual(['save', 'reset']);
  });

  it('reloads config with allowFallback=false when exiting degraded view after save clears lockedSecrets', async () => {
    setTauriEnv(true);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setLockedSecretStatus({
      lockedSecrets: [
        {
          scope: {
            kind: 'preAction',
            container: 'instances',
            instanceId: 'tab-2',
            actionKey: 'pa-1',
            legacyWithoutId: false,
            index: 0,
          },
          field: 'args',
          reason: 'keyMissing',
        },
      ],
      storeError: null,
    });
    useAppStore.getState().setConfigPersistenceReady(true);

    let loadCalls = 0;
    h.saveImpl = async () => ({ ok: true, lockedSecrets: [] });
    h.loadImpl = async () => {
      loadCalls++;
      return {
        config: makeConfig({ settings: { theme: 'light' } }) as unknown as Record<string, unknown>,
        lockedSecrets: [],
        storeError: null,
      };
    };

    useAppStore.getState().setTheme('light');
    await vi.advanceTimersByTimeAsync(600);

    expect(loadCalls).toBe(1);
    expect(useAppStore.getState().lockedSecrets).toEqual([]);
    expect(useAppStore.getState().secretStoreError).toBeNull();
  });

  it('flushes multiAccountStats toggle immediately without waiting for the 500ms debounce', async () => {
    setTauriEnv(false);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().setConfigPersistenceReady(true);
    h.saved.length = 0;

    useAppStore.getState().setMultiAccountStats(false);
    await Promise.resolve();
    await Promise.resolve();

    expect(h.saved.length).toBe(1);
    expect((h.saved[0].config.settings as { multiAccountStats?: boolean }).multiAccountStats).toBe(false);

    useAppStore.getState().setMultiAccountStats(true);
    await Promise.resolve();
    await Promise.resolve();

    expect(h.saved.length).toBe(2);
    expect((h.saved[1].config.settings as { multiAccountStats?: boolean }).multiAccountStats).toBe(true);
  });

  it('clears stale isRunning in restoreBackendStates when an instance is absent from the backend snapshot unless excluded', () => {
    setTauriEnv(false);
    useAppStore.getState().importConfig(makeConfig());
    useAppStore.getState().updateInstance('tab-1', {
      isRunning: true,
      activeRunId: 'stale-run-1',
      activeRunStartedAt: 100,
      runFrameSize: '1280×720',
    });
    useAppStore.getState().updateInstance('tab-2', {
      isRunning: true,
      activeRunId: 'starting-run-2',
      activeRunStartedAt: 200,
    });

    // Empty backend snapshot with skipRunningFor=['tab-2']: tab-1 must be cleared to idle, tab-2 preserved.
    useAppStore.getState().restoreBackendStates(
      {
        instances: {},
        cachedAdbDevices: [],
        cachedWin32Windows: [],
        cachedWlrootsSockets: [],
        cachedGamescopeInstances: [],
      },
      { skipRunningFor: new Set(['tab-2']) },
    );

    const [tab1, tab2] = useAppStore.getState().instances;
    expect(tab1.isRunning).toBe(false);
    expect(tab1.activeRunId).toBeUndefined();
    expect(tab1.activeRunStartedAt).toBeUndefined();
    expect(tab1.runFrameSize).toBeUndefined();
    expect(tab2.isRunning).toBe(true);
    expect(tab2.activeRunId).toBe('starting-run-2');
  });

  it.each([
    { setting: true, expected: true, preserveLocalState: false },
    { setting: false, expected: false, preserveLocalState: true },
    { setting: undefined, expected: false, preserveLocalState: true },
  ])(
    'always syncs minimizeToTray to backend on importConfig (setting=$setting, hotSync=$preserveLocalState)',
    ({ setting, expected, preserveLocalState }) => {
      setTauriEnv(true);
      const invokeMock = vi.mocked(invoke);
      invokeMock.mockClear();

      const config = makeConfig();
      if (setting === undefined) {
        delete config.settings.minimizeToTray;
      } else {
        config.settings.minimizeToTray = setting;
      }

      if (preserveLocalState) {
        useAppStore.getState().importConfig(
          makeConfig({ settings: { ...makeConfig().settings, minimizeToTray: true } }),
        );
        expect(invokeMock).toHaveBeenCalledWith('set_minimize_to_tray', { enabled: true });
        invokeMock.mockClear();
      }

      useAppStore.getState().importConfig(config, preserveLocalState ? { preserveLocalState: true } : undefined);

      expect(useAppStore.getState().minimizeToTray).toBe(expected);
      expect(invokeMock).toHaveBeenCalledWith('set_minimize_to_tray', { enabled: expected });
    },
  );

  it('skips set_minimize_to_tray IPC on importConfig outside Tauri', () => {
    setTauriEnv(false);
    const invokeMock = vi.mocked(invoke);
    invokeMock.mockClear();

    const config = makeConfig();
    config.settings.minimizeToTray = false;
    useAppStore.getState().importConfig(config);

    expect(useAppStore.getState().minimizeToTray).toBe(false);
    expect(invokeMock).not.toHaveBeenCalledWith('set_minimize_to_tray', expect.anything());
  });
});
