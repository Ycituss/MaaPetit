import assert from 'node:assert/strict';

import { afterEach, beforeEach, describe, it, vi } from 'vitest';

// ---------------------------------------------------------------------------
// Test doubles. The real appStore imports these two services by name, so the
// mocks record calls instead of touching a keyring/Tauri command.
// vi.hoisted keeps the mutable state reachable from the hoisted mock factory.
// ---------------------------------------------------------------------------
const h = vi.hoisted(() => ({
  calls: [] as Array<{ op: 'set' | 'delete'; kind: 'cdk' | 'githubPat'; value?: string }>,
  saved: [] as Array<{ dataPath: string; config: unknown; projectName: string }>,
  nextError: null as Error | null,
  status: {
    storage: 'os' as const,
    available: true,
    cdkConfigured: false,
    githubPatConfigured: false,
    credentialVersion: 3,
    legacyPending: false,
  } as {
    storage: 'os' | 'unavailable';
    available: boolean;
    cdkConfigured: boolean;
    cdkLast4?: string;
    githubPatConfigured: boolean;
    githubPatLast4?: string;
    credentialVersion: number;
    legacyPending: boolean;
    error?: string;
  },
}));

vi.mock('@/stores/configFile', () => ({
  saveConfig: async (dataPath: string, config: unknown, projectName: string) => {
    h.saved.push({ dataPath, config, projectName });
  },
}));

vi.mock('@/stores/credentials', () => {
  const maybeThrow = (): void => {
    if (h.nextError) {
      const error = h.nextError;
      h.nextError = null;
      throw error;
    }
  };

  return {
    setCredential: async (kind: 'cdk' | 'githubPat', value: string) => {
      h.calls.push({ op: 'set', kind, value });
      maybeThrow();
      return h.status;
    },
    deleteCredential: async (kind: 'cdk' | 'githubPat') => {
      h.calls.push({ op: 'delete', kind });
      maybeThrow();
      return h.status;
    },
    getCredentialStatus: async () => {
      maybeThrow();
      return h.status;
    },
  };
});

import { flushConfig, hasPendingConfigSave, useAppStore } from '@/stores/appStore';

const initialState = useAppStore.getState();
const LEGACY_KEYS = ['cdk', 'cdkEncrypted', 'githubPat', 'githubPatEncrypted'];

function asConfig(mirrorChyan: Record<string, unknown>): any {
  return {
    version: '1.0',
    instances: [],
    settings: { mirrorChyan },
    globalOptionValues: {},
    recentlyClosed: [],
    interfaceTaskSnapshot: [],
    newTaskNames: [],
    customAccents: [],
  };
}

function setStatus(patch: Partial<(typeof h)['status']>): void {
  h.status = { ...h.status, ...patch };
}

function markReady(): void {
  useAppStore.setState({
    configPersistenceReady: true,
    dataPath: 'C:/obsyc-test',
    projectInterface: {
      name: 'Obsyc',
      task: [],
      controller: [],
      resource: [],
      option: [],
    } as any,
    instances: [],
  });
}

beforeEach(() => {
  useAppStore.setState(initialState, true);
  h.calls.length = 0;
  h.saved.length = 0;
  h.nextError = null;
  h.status = {
    storage: 'os',
    available: true,
    cdkConfigured: false,
    githubPatConfigured: false,
    credentialVersion: 3,
    legacyPending: false,
  };
});

describe('appStore credential migration', () => {
  it('importConfig never puts legacy secrets into Zustand state', () => {
    markReady();
    useAppStore.getState().importConfig(
      asConfig({
        channel: 'stable',
        cdk: 'PLAIN_CDK',
        cdkEncrypted: 'ENC_CDK',
        githubPat: 'PLAIN_PAT',
        githubPatEncrypted: 'ENC_PAT',
        cdkLast4: '1234',
        cdkConfigured: true,
        credentialVersion: 3,
        customMirrors: ['https://mirror.example.com'],
      }),
    );

    const mirror = useAppStore.getState().mirrorChyanSettings as Record<string, unknown>;
    assert.equal(mirror.channel, 'stable');
    assert.equal(mirror.cdkLast4, '1234');
    assert.deepEqual(mirror.customMirrors, ['https://mirror.example.com']);
    for (const key of LEGACY_KEYS) {
      assert.ok(!(key in mirror), `${key} must not be kept in state`);
    }
    const serialized = JSON.stringify(mirror);
    for (const secret of ['PLAIN_CDK', 'ENC_CDK', 'PLAIN_PAT', 'ENC_PAT']) {
      assert.ok(!serialized.includes(secret), `${secret} must not be kept in state`);
    }
  });

  it('flushConfig re-emits still-pending legacy fields so migration can be retried', () => {
    markReady();
    useAppStore.getState().importConfig(
      asConfig({ channel: 'stable', cdkEncrypted: 'ENC_CDK', githubPatEncrypted: 'ENC_PAT' }),
    );

    const saved = flushConfig();
    assert.notEqual(saved, null);
    const mirror = saved!.settings.mirrorChyan as Record<string, unknown>;
    assert.equal(mirror.cdkEncrypted, 'ENC_CDK');
    assert.equal(mirror.githubPatEncrypted, 'ENC_PAT');
  });

  it('saveMirrorChyanCdk trims, calls set_credential and persists metadata only', async () => {
    markReady();
    useAppStore.getState().importConfig(
      asConfig({ channel: 'stable', cdk: 'OLD_PLAIN', cdkEncrypted: 'OLD_ENC' }),
    );
    setStatus({ cdkConfigured: true, cdkLast4: 'wxyz', credentialVersion: 4 });

    await useAppStore.getState().saveMirrorChyanCdk('  NEWCDK  ');
    assert.equal(hasPendingConfigSave(), false);

    assert.deepEqual(h.calls, [{ op: 'set', kind: 'cdk', value: 'NEWCDK' }]);
    const mirror = useAppStore.getState().mirrorChyanSettings as Record<string, unknown>;
    assert.equal(mirror.cdkConfigured, true);
    assert.equal(mirror.cdkLast4, 'wxyz');
    assert.equal(mirror.credentialVersion, 4);
    assert.ok(!('cdk' in mirror));
    assert.ok(!('cdkEncrypted' in mirror));

    const saved = flushConfig();
    assert.notEqual(saved, null);
    const persisted = saved!.settings.mirrorChyan as Record<string, unknown>;
    assert.ok(!('cdk' in persisted));
    assert.ok(!('cdkEncrypted' in persisted));
    assert.equal(persisted.cdkLast4, 'wxyz');
  });

  it('saveMirrorChyanCdk rejects an empty CDK without calling Tauri', async () => {
    markReady();
    await assert.rejects(
      () => useAppStore.getState().saveMirrorChyanCdk('   '),
      /CDK 不能为空/,
    );
    assert.deepEqual(h.calls, []);
  });

  it('clearMirrorChyanCdk calls delete_credential and clears metadata', async () => {
    markReady();
    useAppStore.getState().importConfig(
      asConfig({ channel: 'stable', cdk: 'OLD_PLAIN', cdkEncrypted: 'OLD_ENC', cdkLast4: '1234' }),
    );
    setStatus({ cdkConfigured: false, cdkLast4: undefined });

    await useAppStore.getState().clearMirrorChyanCdk();

    assert.deepEqual(h.calls, [{ op: 'delete', kind: 'cdk' }]);
    const mirror = useAppStore.getState().mirrorChyanSettings as Record<string, unknown>;
    assert.equal(mirror.cdkConfigured, false);
    assert.equal(mirror.cdkLast4, undefined);

    const saved = flushConfig();
    const persisted = saved!.settings.mirrorChyan as Record<string, unknown>;
    assert.ok(!('cdk' in persisted));
    assert.ok(!('cdkEncrypted' in persisted));
  });

  it('saveMirrorChyanGithubPat/clearMirrorChyanGithubPat use the githubPat kind', async () => {
    markReady();
    setStatus({ githubPatConfigured: true, githubPatLast4: 'abcd' });
    await useAppStore.getState().saveMirrorChyanGithubPat('  ghp_token  ');
    assert.deepEqual(h.calls, [{ op: 'set', kind: 'githubPat', value: 'ghp_token' }]);
    assert.equal(useAppStore.getState().mirrorChyanSettings.githubPatLast4, 'abcd');

    await useAppStore.getState().clearMirrorChyanGithubPat();
    assert.deepEqual(h.calls[1], { op: 'delete', kind: 'githubPat' });
  });

  it('refreshCredentialStatus marks storage unavailable when the command fails', async () => {
    markReady();
    useAppStore.setState({
      mirrorChyanSettings: {
        ...useAppStore.getState().mirrorChyanSettings,
        cdkConfigured: true,
        cdkLast4: '9999',
      } as any,
    });
    h.nextError = new Error('keyring unavailable');

    await useAppStore.getState().refreshCredentialStatus();

    const status = useAppStore.getState().credentialStatus;
    assert.equal(status?.storage, 'unavailable');
    assert.equal(status?.available, false);
    assert.equal(status?.cdkLast4, '9999');
    assert.equal(status?.error, 'keyring unavailable');
  });
});


describe('silent update settings remain non-sensitive and backward compatible', () => {
  it('defaults old configs, normalizes intervals, and persists only the allowlist', () => {
    useAppStore.getState().importConfig(asConfig({ channel: 'stable' }));
    assert.equal(useAppStore.getState().mirrorChyanSettings.autoUpdate, true);
    assert.equal(useAppStore.getState().mirrorChyanSettings.autoCheckIntervalMinutes, 30);
    useAppStore.getState().setMirrorChyanAutoUpdate(false);
    useAppStore.getState().setMirrorChyanAutoCheckInterval(15);
    markReady();
    const config = flushConfig();
    assert.equal(config?.settings.mirrorChyan?.autoUpdate, false);
    assert.equal(config?.settings.mirrorChyan?.autoCheckIntervalMinutes, 15);
    useAppStore.getState().setMirrorChyanAutoCheckInterval(7);
    assert.equal(useAppStore.getState().mirrorChyanSettings.autoCheckIntervalMinutes, 30);
    useAppStore.getState().importConfig(asConfig({ channel: 'beta', autoUpdate: false, autoCheckIntervalMinutes: 360 }));
    assert.equal(useAppStore.getState().mirrorChyanSettings.autoUpdate, false);
    assert.equal(useAppStore.getState().mirrorChyanSettings.autoCheckIntervalMinutes, 360);
  });
});

describe('wallpaper settings', () => {
  // On the desktop: a browser keeps its wallpaper itself, and gives the host's back as it came
  beforeEach(() => vi.stubGlobal('window', { __TAURI__: {}, __TAURI_INTERNALS__: { invoke: async () => undefined } }));
  afterEach(() => vi.unstubAllGlobals());

  it('defaults existing wallpapers and round trips both axes together', () => {
    const config = asConfig({});
    config.settings.backgroundOpacity = 42;
    useAppStore.getState().importConfig(config);
    assert.equal(useAppStore.getState().backgroundOpacity, 42);
    assert.equal(useAppStore.getState().backgroundBlur, 6);
    useAppStore.getState().setBackgroundEffects(73.456, 15.234);
    markReady();
    const saved = flushConfig();
    assert.equal(saved?.settings.backgroundOpacity, 73.46);
    assert.equal(saved?.settings.backgroundBlur, 15.23);
    useAppStore.getState().importConfig(saved!);
    assert.equal(useAppStore.getState().backgroundOpacity, 73.46);
    assert.equal(useAppStore.getState().backgroundBlur, 15.23);
    useAppStore.getState().setBackgroundEffects(-1, 50);
    assert.equal(useAppStore.getState().backgroundOpacity, 0);
    assert.equal(useAppStore.getState().backgroundBlur, 24);
  });
});
