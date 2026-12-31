import { describe, expect, it } from 'vitest';
import type { ActionConfig, Instance, ProjectInterface, SelectedTask } from '@/types/interface';
import {
  findLockedRunBlocker,
  hasLegacyUnidentifiedLockedPreAction,
  hasLockedSecrets,
  isChannelFieldLocked,
  makeLegacyChannelId,
  parseLegacyChannelIndex,
  remapLegacyChannelIds,
  isChannelLocked,
  isGlobalPasswordOptionLocked,
  isInstanceLocked,
  isPasswordOptionLocked,
  isPreActionLocked,
  isRecentlyClosedLocked,
  isSealedSecretValue,
  isSpecialTaskLocked,
  parseSecretErrorKindFromMessage,
  stripLockedSecretsFromInstance,
  stripPlaintextSecretsForDegradedImport,
  stripSecretErrorPrefix,
  type LockedSecretEntry,
} from '@/utils/lockedSecrets';
import { loadExternalNotificationSettings } from '@/utils/notificationConfig';

describe('lockedSecrets utilities', () => {
  const entries: LockedSecretEntry[] = [
    {
      scope: { kind: 'externalNotification', channelId: 'ch-1', index: 0 },
      field: 'url',
      reason: 'keyMissing',
    },
    {
      scope: { kind: 'externalNotification', channelId: '', index: 1 },
      field: 'appSecret',
      reason: 'keyMissing',
    },
    {
      scope: {
        kind: 'specialTask',
        container: 'instances',
        instanceId: 'inst-1',
        taskId: 'task-wh',
        entry: '__MXU_WEBHOOK__',
        optionKey: '__MXU_WEBHOOK_OPTION__',
      },
      field: 'url',
      reason: 'decryptFailed',
    },
    {
      scope: {
        kind: 'preAction',
        container: 'instances',
        instanceId: 'inst-1',
        actionKey: 'act-1',
        legacyWithoutId: false,
        index: 0,
      },
      field: 'args',
      reason: 'keyMissing',
    },
    {
      scope: {
        kind: 'preAction',
        container: 'instances',
        instanceId: 'inst-legacy',
        actionKey: '__legacy_preaction_idx_0__',
        legacyWithoutId: true,
        index: 0,
      },
      field: 'args',
      reason: 'keyMissing',
    },
    {
      scope: {
        kind: 'passwordOption',
        container: 'instances',
        instanceId: 'inst-1',
        taskId: 'task-pw',
        optionKey: 'LoginOpt',
      },
      field: 'password',
      reason: 'keyMissing',
    },
    {
      scope: { kind: 'globalPasswordOption', optionKey: 'GlobalAuth' },
      field: 'token',
      reason: 'storeUnavailable',
    },
    {
      scope: {
        kind: 'specialTask',
        container: 'recentlyClosed',
        instanceId: 'rc-1',
        taskId: 'task-rc',
        entry: '__MXU_LAUNCH__',
        optionKey: '__MXU_LAUNCH_OPTION__',
      },
      field: 'args',
      reason: 'keyMissing',
    },
  ];

  it('handles undefined and empty lockedSecrets safely', () => {
    expect(hasLockedSecrets(undefined)).toBe(false);
    expect(hasLockedSecrets([])).toBe(false);
    expect(isChannelLocked(undefined, 'ch-1', 0)).toBe(false);
    expect(isInstanceLocked(undefined, 'inst-1')).toBe(false);
    expect(isGlobalPasswordOptionLocked(undefined, 'GlobalAuth')).toBe(false);
  });

  it('matches channel, task, preAction, password, global, and recentlyClosed scopes accurately', () => {
    expect(hasLockedSecrets(entries)).toBe(true);
    expect(isChannelLocked(entries, 'ch-1', 0)).toBe(true);
    expect(isChannelLocked(entries, 'ch-2', 0)).toBe(false);
    expect(isChannelLocked(entries, '', 1)).toBe(true);
    expect(isChannelLocked(entries, '', 0)).toBe(false);
    expect(isChannelFieldLocked(entries, 'ch-1', 'url', 0)).toBe(true);
    expect(isChannelFieldLocked(entries, 'ch-1', 'headers', 0)).toBe(false);

    expect(isSpecialTaskLocked(entries, 'inst-1', 'task-wh', '__MXU_WEBHOOK_OPTION__')).toBe(true);
    expect(isSpecialTaskLocked(entries, 'inst-1', 'task-wh', '__MXU_LAUNCH_OPTION__')).toBe(false);
    expect(isPreActionLocked(entries, 'inst-1', 'act-1')).toBe(true);
    expect(hasLegacyUnidentifiedLockedPreAction(entries, 'inst-legacy')).toBe(true);
    expect(hasLegacyUnidentifiedLockedPreAction(entries, 'inst-1')).toBe(false);
    expect(isPasswordOptionLocked(entries, 'inst-1', 'task-pw', 'LoginOpt', 'password')).toBe(true);
    expect(isPasswordOptionLocked(entries, 'inst-1', 'task-pw', 'LoginOpt', 'user')).toBe(false);
    expect(isGlobalPasswordOptionLocked(entries, 'GlobalAuth', 'token')).toBe(true);
    expect(isInstanceLocked(entries, 'inst-1')).toBe(true);
    expect(isRecentlyClosedLocked(entries, 'rc-1')).toBe(true);
    expect(isRecentlyClosedLocked(entries, 'inst-1')).toBe(false);
  });

  it('parses and strips structured secret error prefixes', () => {
    expect(parseSecretErrorKindFromMessage('[mixedKeyRejected] cannot mix keys')).toBe('mixedKeyRejected');
    expect(parseSecretErrorKindFromMessage('[lockedDeleteForbidden] blocked')).toBe('lockedDeleteForbidden');
    expect(parseSecretErrorKindFromMessage('[unknownCode] nope')).toBeUndefined();
    expect(stripSecretErrorPrefix('[mixedKeyRejected] cannot mix keys')).toBe('cannot mix keys');
    expect(isSealedSecretValue('enc:v2:abc')).toBe(true);
    expect(isSealedSecretValue('plaintext')).toBe(false);
  });

  it('strips locked secrets when cloning an instance', () => {
    const instance = {
      id: 'inst-1',
      name: 'Main',
      controllerName: 'c',
      resourceName: 'r',
      preActions: [
        { id: 'act-1', name: 'Launch', program: 'foo.exe', args: 'enc:v2:secret' } as ActionConfig,
        { id: 'act-2', name: 'Safe', program: 'bar.exe', args: '--ok' } as ActionConfig,
      ],
      selectedTasks: [
        {
          id: 'task-wh',
          taskName: '__MXU_WEBHOOK__',
          enabled: true,
          optionValues: {
            __MXU_WEBHOOK_OPTION__: { type: 'input', values: { url: 'enc:v2:hook', method: 'POST' } },
          },
        } as unknown as SelectedTask,
        {
          id: 'task-pw',
          taskName: 'Login',
          enabled: true,
          optionValues: {
            LoginOpt: {
              type: 'input',
              values: { user: 'alice', password: '' },
              encryptedValues: { password: 'enc:v2:pw' },
            },
          },
        } as unknown as SelectedTask,
      ],
    } as unknown as Instance;

    const stripped = stripLockedSecretsFromInstance(instance, entries);
    expect(stripped.preActions?.[0].args).toBe('');
    expect(stripped.preActions?.[1].args).toBe('--ok');
    expect(stripped.selectedTasks[0].optionValues?.__MXU_WEBHOOK_OPTION__?.values?.url).toBe('');
    expect(stripped.selectedTasks[0].optionValues?.__MXU_WEBHOOK_OPTION__?.values?.method).toBe('POST');
    expect(stripped.selectedTasks[1].optionValues?.LoginOpt?.encryptedValues).toBeUndefined();
    expect(stripped.selectedTasks[1].optionValues?.LoginOpt?.values?.user).toBe('alice');
  });

  it('strips plaintext secrets during degraded-mode import', () => {
    const tasks = [
      {
        id: 't1',
        taskName: '__MXU_WEBHOOK__',
        enabled: true,
        optionValues: {
          __MXU_WEBHOOK_OPTION__: { type: 'input', values: { url: 'https://secret.example/hook' } },
        },
      } as unknown as SelectedTask,
      {
        id: 't2',
        taskName: 'Login',
        enabled: true,
        optionValues: {
          Auth: { type: 'input', values: { user: 'bob' }, encryptedValues: { pin: '1234' } },
        },
      } as unknown as SelectedTask,
    ];
    const preActions = [{ id: 'a1', program: 'app.exe', args: '--token=abc' } as ActionConfig];

    const allOptions = {
      Auth: {
        type: 'input' as const,
        inputs: [
          { name: 'user', label: 'User' },
          { name: 'pin', label: 'PIN', password: true },
        ],
      },
    };
    const tasksWithPlainPwd = [
      ...tasks,
      {
        id: 't3',
        taskName: 'LoginPlain',
        enabled: true,
        optionValues: {
          Auth: { type: 'input' as const, values: { user: 'carol', pin: 'secret-pin' } },
        },
      } as unknown as SelectedTask,
    ];
    const res = stripPlaintextSecretsForDegradedImport(tasksWithPlainPwd, preActions, allOptions);
    expect(res.stripped).toBe(true);
    expect(res.tasks[0].optionValues?.__MXU_WEBHOOK_OPTION__?.values?.url).toBe('');
    expect(res.tasks[1].optionValues?.Auth?.encryptedValues).toBeUndefined();
    expect(res.tasks[2].optionValues?.Auth?.values).toEqual({ user: 'carol', pin: '' });
    expect(res.preActions?.[0].args).toBe('');
  });

  it('blocks task runs when active preAction, specialTask, passwordOption, or globalPasswordOption is locked', () => {
    const inst = { id: 'inst-1' };
    const preActions = [{ id: 'act-1', program: 'a.exe', args: '', enabled: true } as ActionConfig];
    const safeTask = { id: 'task-ok', taskName: 'Daily', enabled: true } as SelectedTask;
    const whTask = { id: 'task-wh', taskName: '__MXU_WEBHOOK__', enabled: true } as SelectedTask;
    const pwTask = {
      id: 'task-pw',
      taskName: 'Login',
      enabled: true,
      optionValues: { LoginOpt: { type: 'input', values: {} } },
    } as unknown as SelectedTask;

    expect(findLockedRunBlocker(inst, [safeTask], preActions, entries, null)).toEqual({
      kind: 'preAction',
      label: 'a.exe',
    });
    expect(findLockedRunBlocker(inst, [whTask], [], entries, null)).toEqual({
      kind: 'specialTask',
      label: '__MXU_WEBHOOK__',
    });
    expect(findLockedRunBlocker(inst, [pwTask], [], entries, null)).toEqual({
      kind: 'passwordOption',
      label: 'Login (LoginOpt)',
    });

    const pi = { global_option: ['GlobalAuth'] } as unknown as ProjectInterface;
    expect(findLockedRunBlocker(inst, [safeTask], [], entries, pi)).toEqual({
      kind: 'globalPasswordOption',
      label: 'GlobalAuth',
    });
    expect(findLockedRunBlocker(inst, [safeTask], [], [], pi)).toBeNull();
  });

  it('assigns deterministic synthetic runtime id for legacy id-less locked notification channels', () => {
    const settings = loadExternalNotificationSettings(
      {
        externalNotification: {
          configs: [
            { id: '', type: 'customWebhook', name: 'Legacy', enabled: true, url: '' },
            { id: '', type: 'customWebhook', name: 'Normal', enabled: true, url: 'https://ok' },
          ],
        },
      },
      'Obsyc',
      [
        {
          scope: { kind: 'externalNotification', channelId: '', index: 0 },
          field: 'url',
          reason: 'keyMissing',
        },
      ],
    );

    expect(settings.configs).toHaveLength(2);
    expect(settings.configs[0].id).toBe(makeLegacyChannelId(0));
    expect(settings.configs[1].id).not.toBe('');
    expect(settings.configs[1].id).toBe(makeLegacyChannelId(1));
  });

  it('keeps raw config indices when invalid channels precede a locked legacy channel', () => {
    const settings = loadExternalNotificationSettings(
      {
        externalNotification: {
          configs: [
            { type: 'unsupported-channel' },
            { id: '', type: 'customWebhook', name: 'Legacy', enabled: true, url: '' },
          ],
        },
      } as unknown as Parameters<typeof loadExternalNotificationSettings>[0],
      'Obsyc',
      [
        {
          scope: { kind: 'externalNotification', channelId: '', index: 1 },
          field: 'url',
          reason: 'keyMissing',
        },
      ],
    );
    expect(settings.configs).toHaveLength(1);
    expect(settings.configs[0].id).toBe(makeLegacyChannelId(1));
  });

  it('remaps synthetic legacy channels to persisted snapshot positions after a save', () => {
    // 删除 idx0 后保存：剩余渠道在磁盘上的新下标为 0、1
    const sent = [{ id: makeLegacyChannelId(1) }, { id: makeLegacyChannelId(2) }];
    const remap = new Map(
      sent.map((config, index) => [config.id, makeLegacyChannelId(index)] as const),
    );
    const remapped = remapLegacyChannelIds(sent, remap);
    expect(remapped.map((config) => config.id)).toEqual([
      makeLegacyChannelId(0),
      makeLegacyChannelId(1),
    ]);

    // 普通 id 与未出现在上传快照里的渠道保持原样
    const untouched = remapLegacyChannelIds(
      [{ id: 'ch-1' }, { id: makeLegacyChannelId(9) }],
      remap,
    );
    expect(untouched.map((config) => config.id)).toEqual(['ch-1', makeLegacyChannelId(9)]);
  });

  it('matches legacy id-less channels via synthetic runtime ID even after index shifts', () => {
    const locked: LockedSecretEntry[] = [
      {
        scope: { kind: 'externalNotification', channelId: '', index: 1 },
        field: 'url',
        reason: 'keyMissing',
      },
    ];
    const syntheticId = makeLegacyChannelId(1);
    expect(parseLegacyChannelIndex(syntheticId)).toBe(1);
    expect(parseLegacyChannelIndex('regular-id')).toBeUndefined();
    // Even after deleting index 0 shifts this channel to index 0, syntheticId still matches original index 1
    expect(isChannelLocked(locked, syntheticId, 0)).toBe(true);
    expect(isChannelFieldLocked(locked, syntheticId, 'url', 0)).toBe(true);
    expect(isChannelFieldLocked(locked, syntheticId, 'headers', 0)).toBe(false);
  });

  it('does not treat healthy single-account WebUI enc:v2: values as locked or strip them', () => {
    // Node test environment has no window.__TAURI_INTERNALS__ (isTauri() === false, WebUI mode).
    const instance = {
        id: 'inst-web',
        name: 'Web',
        controllerName: 'c',
        resourceName: 'r',
        preActions: [
          { id: 'act-1', name: 'Launch', program: 'foo.exe', args: 'enc:v2:valid', enabled: true } as ActionConfig,
        ],
        selectedTasks: [
          {
            id: 'task-wh',
            taskName: '__MXU_WEBHOOK__',
            enabled: true,
            optionValues: {
              __MXU_WEBHOOK_OPTION__: { type: 'input', values: { url: 'enc:v2:hook' } },
            },
          } as unknown as SelectedTask,
          {
            id: 'task-pw',
            taskName: 'Login',
            enabled: true,
            optionValues: {
              LoginOpt: {
                type: 'input',
                values: { password: '' },
                encryptedValues: { password: 'enc:v2:pw' },
              },
            },
          } as unknown as SelectedTask,
        ],
      } as unknown as Instance;

      expect(
        findLockedRunBlocker(instance, instance.selectedTasks, instance.preActions ?? [], [], null),
      ).toBeNull();
      const cloned = stripLockedSecretsFromInstance(instance, []);
      expect(cloned.preActions?.[0].args).toBe('enc:v2:valid');
      expect(cloned.selectedTasks[0].optionValues?.__MXU_WEBHOOK_OPTION__?.values?.url).toBe('enc:v2:hook');
    expect(cloned.selectedTasks[1].optionValues?.LoginOpt?.encryptedValues?.password).toBe('enc:v2:pw');
  });

  it('detects locked globalPasswordOption even when projectInterface omits global_option', () => {
    const inst = { id: 'inst-1' };
    const safeTask = { id: 'task-ok', taskName: 'Daily', enabled: true } as SelectedTask;
    const onlyGlobal: LockedSecretEntry[] = [
      { scope: { kind: 'globalPasswordOption', optionKey: 'HiddenGlobal' }, field: 'token', reason: 'keyMissing' },
    ];
    expect(findLockedRunBlocker(inst, [safeTask], [], onlyGlobal, null)).toEqual({
      kind: 'globalPasswordOption',
      label: 'HiddenGlobal',
    });
    expect(parseSecretErrorKindFromMessage('[staleDegradedView] reload')).toBe('staleDegradedView');

    // Also catches locked task passwordOption when optionValues omits the key after open.
    const omittedPwdLock: LockedSecretEntry[] = [
      {
        scope: {
          kind: 'passwordOption',
          container: 'instances',
          instanceId: 'inst-1',
          taskId: 'task-ok',
          optionKey: 'LoginOpt',
        },
        field: 'pwd',
        reason: 'keyMissing',
      },
    ];
    expect(findLockedRunBlocker(inst, [safeTask], [], omittedPwdLock, null)).toEqual({
      kind: 'passwordOption',
      label: 'Daily (LoginOpt)',
    });
  });
});
