import { describe, expect, it, vi, beforeEach } from 'vitest';
import type { ProjectInterface } from '@/types/interface';
import { isTaskBackgroundAllowed } from '@/tasks/backgroundMode';
import { canEditTaskOptions } from '@/features/tasks/task-item/taskState';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';
import { migrateSpotFlow } from '@/tasks/spotFishingMigration';
import {
  buildStartGameLaunchCommand,
  getStartGameTimeoutSeconds,
  isStartGameTaskName,
  normalizeLegacyTaskName,
} from '@/tasks/startGameTask';
import {
  buildTabConfigExportText,
  importTabConfigFromText,
  materializeImportedTabTasks,
} from '@/features/tasks/tabExportImport';

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(async () => undefined),
}));

vi.mock('@/stores/configFile', () => ({
  saveConfig: vi.fn(async () => ({ ok: true, lockedSecrets: [] })),
  refreshConfiguration: vi.fn(async () => false),
  resetLockedConfigSecrets: vi.fn(async () => ({ config: {}, lockedSecrets: [], storeError: null })),
}));

const testInterface: ProjectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  controller: [
    { name: 'petit_windows', type: 'Win32' },
    { name: 'petit_macos', type: 'MacOS' },
  ],
  resource: [{ name: 'default', path: ['./resource'] }],
  agent: {
    child_exec: './python/python.exe',
    child_args: ['-u', '-m', 'obsyc.agent'],
  },
  task: [
    {
      name: 'start_game',
      label: '启动游戏',
      entry: 'Obsyc_StartGame',
      group: ['game_control'],
      controller: ['petit_windows', 'petit_macos'],
      option: ['StartGameProgram', 'StartGameTimeout'],
      default_check: true,
    },
    {
      name: 'claim_mail',
      label: '领取飞件箱',
      entry: 'Obsyc_ClaimMail',
      group: ['routine'],
      default_check: true,
    },
    {
      name: 'close_game',
      label: '关闭游戏',
      entry: 'Obsyc_CloseGame',
      group: ['game_control'],
      default_check: false,
    },
  ],
  option: {
    StartGameProgram: {
      type: 'input',
      inputs: [{ name: 'path', default: '', input_type: 'file' }],
    },
    StartGameTimeout: {
      type: 'input',
      inputs: [{ name: 'seconds', default: '900', pipeline_type: 'int' }],
      pipeline_override: {
        Obsyc_StartGame: { custom_action_param: { timeout: '{seconds}' } },
      },
    },
  },
};

describe('startGameTask helpers & legacy migration', () => {
  beforeEach(async () => {
    const { useAppStore } = await import('@/stores/appStore');
    useAppStore.setState({
      projectInterface: testInterface,
      instances: [],
      recentlyClosed: [],
      newTaskNames: [],
      showAddTaskPanel: false,
    });
  });

  it('recognizes canonical and legacy pretask names for start_game', () => {
    expect(isStartGameTaskName('start_game')).toBe(true);
    expect(isStartGameTaskName('__MXU_PRETASK__start_game')).toBe(true);
    expect(isStartGameTaskName('__MXU_PRETASK__start_game_macos')).toBe(true);
    expect(isStartGameTaskName('close_game')).toBe(false);
    expect(isStartGameTaskName(undefined)).toBe(false);

    expect(normalizeLegacyTaskName('__MXU_PRETASK__start_game')).toBe('start_game');
    expect(normalizeLegacyTaskName('__MXU_PRETASK__start_game_macos')).toBe('start_game');
    expect(normalizeLegacyTaskName('start_game')).toBe('start_game');
    expect(normalizeLegacyTaskName('claim_mail')).toBe('claim_mail');
  });

  it('allows start_game in background mode just like legacy pretask', () => {
    expect(isTaskBackgroundAllowed('start_game', true)).toBe(true);
    expect(isTaskBackgroundAllowed('open_meteors', true)).toBe(true);
    expect(isTaskBackgroundAllowed('close_game', true)).toBe(true);
    expect(isTaskBackgroundAllowed('fishing_coastal', true)).toBe(false);
  });

  it('builds start_game launch command with serialized program and timeout options', () => {
    const cmd = buildStartGameLaunchCommand(
      {
        id: 'sg-1',
        taskName: 'start_game',
        enabled: true,
        optionValues: {
          StartGameProgram: { type: 'input', values: { path: 'D:/Game/launcher.exe' } },
          StartGameTimeout: { type: 'input', values: { seconds: '240' } },
        },
      },
      testInterface,
    );
    expect(cmd.program).toBe('./python/python.exe');
    expect(cmd.timeout).toBe(240);
    expect(cmd.args.slice(0, 2)).toEqual(['-m', 'obsyc.agent.start_game']);
    expect(JSON.parse(cmd.args[2])).toEqual({
      StartGameProgram: { path: 'D:/Game/launcher.exe' },
      StartGameTimeout: { seconds: '240' },
    });
    expect(
      getStartGameTimeoutSeconds({
        id: 'sg-default',
        taskName: 'start_game',
        enabled: true,
        optionValues: {},
      }),
    ).toBe(900);
  });

  it('migrates legacy pretask start_game in importConfig and preserves order, options, and no spurious new badge', async () => {
    const { useAppStore } = await import('@/stores/appStore');
    useAppStore.getState().importConfig({
      version: '1.0',
      interfaceTaskSnapshot: ['claim_mail', 'close_game'],
      settings: {
        theme: 'light',
        accentColor: 'quece',
        language: 'zh-CN',
        backgroundOpacity: 50,
      },
      instances: [
        {
          id: 'inst-1',
          name: '重启流',
          controllerName: 'petit_windows',
          resourceName: 'default',
          tasks: [
            { id: 't1', taskName: 'claim_mail', enabled: true, optionValues: {} },
            { id: 't2', taskName: 'close_game', enabled: true, optionValues: {} },
            {
              id: 't3',
              taskName: '__MXU_PRETASK__start_game',
              enabled: true,
              optionValues: {
                StartGameProgram: { type: 'input', values: { path: 'C:/HYP/launcher.exe' } },
                StartGameTimeout: { type: 'input', values: { seconds: '300' } },
              },
            },
          ],
        },
      ],
      recentlyClosed: [
        {
          id: 'closed-1',
          name: 'macOS旧页',
          closedAt: 1,
          tasks: [
            {
              id: 't-mac',
              taskName: '__MXU_PRETASK__start_game_macos',
              enabled: true,
              optionValues: {
                StartGameTimeout: { type: 'input', values: { seconds: '180' } },
              },
            },
          ],
        },
      ],
    });

    const state = useAppStore.getState();
    const tasks = state.instances[0].selectedTasks;
    expect(tasks.map((t) => t.taskName)).toEqual(['claim_mail', 'close_game', 'start_game']);
    expect(tasks[2].id).toBe('t3');
    expect(tasks[2].optionValues.StartGameProgram).toEqual({
      type: 'input',
      values: { path: 'C:/HYP/launcher.exe' },
    });
    expect(tasks[2].optionValues.StartGameTimeout).toEqual({
      type: 'input',
      values: { seconds: '300' },
    });
    expect(state.recentlyClosed[0].tasks[0].taskName).toBe('start_game');
    expect(state.newTaskNames).toEqual([]);
  });

  it('migrates legacy start_game pretasks across tab share decode and new-flow import materialization', async () => {
    const exported = await buildTabConfigExportText(
      {
        id: 'legacy-tab',
        name: '旧版重启流',
        controllerName: 'petit_windows',
        resourceName: 'default',
        selectedTasks: [
          {
            id: 't1',
            taskName: 'close_game',
            enabled: true,
            expanded: false,
            optionValues: {},
          },
          {
            id: 't2',
            taskName: '__MXU_PRETASK__start_game',
            enabled: true,
            expanded: false,
            optionValues: {
              StartGameProgram: { type: 'input', values: { path: 'D:/HYP/launcher.exe' } },
              StartGameTimeout: { type: 'input', values: { seconds: '360' } },
            },
          },
          {
            id: 't3',
            taskName: '__MXU_PRETASK__start_game_macos',
            enabled: false,
            expanded: false,
            optionValues: {
              StartGameTimeout: { type: 'input', values: { seconds: '240' } },
            },
          },
        ],
        isRunning: false,
        connected: false,
        resourceLoaded: false,
      },
      'Obsyc',
      undefined,
      undefined,
      testInterface.option,
    );

    const decoded = await importTabConfigFromText('Obsyc', exported);
    expect(decoded.tabName).toBe('旧版重启流');
    expect(decoded.payload.selectedTasks.map((t) => t.taskName)).toEqual([
      'close_game',
      'start_game',
      'start_game',
    ]);

    // Also verify materializeImportedTabTasks (shared by TaskList and TasksPage handleImportNewFlow)
    // directly normalizes raw legacy task names and preserves option values.
    const { tasks } = materializeImportedTabTasks(
      [
        {
          id: 'raw-1',
          taskName: 'close_game',
          enabled: true,
          optionValues: {},
        },
        {
          id: 'raw-2',
          taskName: '__MXU_PRETASK__start_game',
          enabled: true,
          optionValues: {
            StartGameProgram: { type: 'input', values: { path: 'D:/HYP/launcher.exe' } },
            StartGameTimeout: { type: 'input', values: { seconds: '360' } },
          },
        },
        {
          id: 'raw-3',
          taskName: '__MXU_PRETASK__start_game_macos',
          enabled: true,
          optionValues: {
            StartGameTimeout: { type: 'input', values: { seconds: '240' } },
          },
        },
      ],
      testInterface,
      'Obsyc',
    );
    expect(tasks.map((t) => t.taskName)).toEqual(['close_game', 'start_game', 'start_game']);
    expect(tasks[1].optionValues.StartGameProgram).toEqual({
      type: 'input',
      values: { path: 'D:/HYP/launcher.exe' },
    });
    expect(tasks[1].optionValues.StartGameTimeout).toEqual({
      type: 'input',
      values: { seconds: '360' },
    });
    expect(tasks[2].optionValues.StartGameTimeout).toEqual({
      type: 'input',
      values: { seconds: '240' },
    });
  });

  it('falls back cleared StartGameTimeout int input to default 900 while keeping min_filled empty ints as 0', () => {
    const emptyTimeoutOverride = JSON.parse(
      generateTaskPipelineOverride(
        {
          id: 'sg-empty',
          taskName: 'start_game',
          enabled: true,
          expanded: false,
          optionValues: {
            StartGameTimeout: { type: 'input', values: { seconds: '' } },
          },
        },
        testInterface,
        'petit_windows',
        'default',
      ),
    ) as Array<{ Obsyc_StartGame?: { custom_action_param?: { timeout?: unknown } } }>;
    expect(emptyTimeoutOverride[0]?.Obsyc_StartGame?.custom_action_param?.timeout).toBe(900);

    const minFilledInterface: ProjectInterface = {
      ...testInterface,
      task: [
        ...testInterface.task,
        { name: 'bounded', entry: 'BoundedEntry', option: ['BoundedLimits'] },
      ],
      option: {
        ...testInterface.option,
        BoundedLimits: {
          type: 'input',
          min_filled: 1,
          inputs: [
            { name: 'catches', default: '20', pipeline_type: 'int' },
            { name: 'minutes', default: '', pipeline_type: 'int' },
          ],
          pipeline_override: {
            BoundedEntry: {
              custom_action_param: {
                catches: '{catches}',
                minutes: '{minutes}',
              },
            },
          },
        },
      },
    };
    const minFilledOverride = JSON.parse(
      generateTaskPipelineOverride(
        {
          id: 'b1',
          taskName: 'bounded',
          enabled: true,
          expanded: false,
          optionValues: {
            BoundedLimits: { type: 'input', values: { catches: '', minutes: '45' } },
          },
        },
        minFilledInterface,
        'petit_windows',
        'default',
      ),
    ) as Array<{ BoundedEntry?: { custom_action_param?: { catches?: unknown; minutes?: unknown } } }>;
    expect(minFilledOverride[0]?.BoundedEntry?.custom_action_param).toEqual({
      catches: 0,
      minutes: 45,
    });
  });

  it('restricts live option editing for unsubmitted continuation tasks and start_game', () => {
    // Idle instance: everything editable.
    expect(
      canEditTaskOptions({
        isInstanceRunning: false,
        taskRunStatus: 'pending',
        taskName: 'start_game',
        hasNativeTaskId: false,
      }),
    ).toBe(true);
    // Running instance, idle (unchecked) task: editable.
    expect(
      canEditTaskOptions({
        isInstanceRunning: true,
        taskRunStatus: 'idle',
        taskName: 'start_game',
        hasNativeTaskId: false,
      }),
    ).toBe(true);
    // Running instance, segment 0 pending normal task (has native obsycTaskId): editable.
    expect(
      canEditTaskOptions({
        isInstanceRunning: true,
        taskRunStatus: 'pending',
        taskName: 'claim_mail',
        hasNativeTaskId: true,
      }),
    ).toBe(true);
    // Running instance, segment 1+ pending task (not yet submitted to OBSYC): readonly.
    expect(
      canEditTaskOptions({
        isInstanceRunning: true,
        taskRunStatus: 'pending',
        taskName: 'claim_mail',
        hasNativeTaskId: false,
      }),
    ).toBe(false);
    // Running instance, pending start_game (even with native obsycTaskId): readonly.
    expect(
      canEditTaskOptions({
        isInstanceRunning: true,
        taskRunStatus: 'pending',
        taskName: 'start_game',
        hasNativeTaskId: true,
      }),
    ).toBe(false);
    // Running or completed tasks: readonly.
    expect(
      canEditTaskOptions({
        isInstanceRunning: true,
        taskRunStatus: 'running',
        taskName: 'claim_mail',
        hasNativeTaskId: true,
      }),
    ).toBe(false);
  });

  it('treats start_game as a helper during spot fishing migration', () => {
    const migrated = migrateSpotFlow(
      {
        controllerName: 'petit_windows',
        resourceName: 'default',
        tasks: [
          { id: 'sg', taskName: 'start_game', enabled: true, optionValues: {} },
          { id: 'spot', taskName: 'fishing_spot', enabled: true, optionValues: {} },
          { id: 'cg', taskName: 'close_game', enabled: true, optionValues: {} },
        ],
      },
      { projectInterface: testInterface, devMode: false },
    );
    expect(migrated.tasks.map((t) => ({ name: t.taskName, enabled: t.enabled }))).toEqual([
      { name: 'start_game', enabled: false },
      { name: 'close_game', enabled: false },
    ]);
  });
});
