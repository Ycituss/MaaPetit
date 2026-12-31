import { describe, expect, it, vi } from 'vitest';

const invoke = vi.hoisted(() => vi.fn());
const transport = vi.hoisted(() => ({ desktop: true }));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));

vi.mock('@/utils/paths', async () => {
  const actual = await vi.importActual<typeof import('@/utils/paths')>('@/utils/paths');
  return {
    ...actual,
    isTauri: () => transport.desktop,
    getCacheDir: async () => '/mock/cache',
  };
});

import { setCredential, deleteCredential } from '@/stores/credentials';
import { refreshConfiguration, saveConfig, configChange, needsConfigRefresh } from '@/stores/configFile';
import type { MxuConfig } from '@/types/config';

const config: MxuConfig = { version: '1.0', instances: [], settings: { theme: 'light', language: 'system' } };

const receipt = (revision: number) => ({ revision, lockedSecrets: [] });

describe('configuration commit queue', () => {
  it('waits for an overlapping save and uses the committed revision', async () => {
    let release!: (revision: ReturnType<typeof receipt>) => void;
    invoke.mockImplementationOnce(() => new Promise<ReturnType<typeof receipt>>(resolve => { release = resolve; }))
      .mockResolvedValueOnce(receipt(2));
    const first = saveConfig('/data', config);
    const next = saveConfig('/data', config);
    await vi.waitFor(() => expect(invoke).toHaveBeenCalledTimes(1));
    release(receipt(1));
    expect(await Promise.all([first, next])).toEqual([{ ok: true, lockedSecrets: [] }, { ok: true, lockedSecrets: [] }]);
    expect(invoke).toHaveBeenLastCalledWith('save_config', { revision: 1, config, change: expect.any(String) });
  });

  it('leaves the revision intact on failure and continues processing', async () => {
    invoke.mockRejectedValueOnce(new Error('write failed')).mockResolvedValueOnce(receipt(3));
    const before = invoke.mock.calls.length;
    expect(await Promise.all([saveConfig('/data', config), saveConfig('/data', config)])).toEqual([{ ok: false }, { ok: true, lockedSecrets: [] }]);
    expect(invoke.mock.calls[before][1].revision).toEqual(invoke.mock.calls[before + 1][1].revision);
  });
});

it('does not save Telegram or Bark credentials in browser storage on a failed development write', async () => {
  const setItem = vi.fn();
  transport.desktop = false;
  vi.stubGlobal('window', { location: { protocol: 'http:', hostname: 'localhost', host: 'localhost' } });
  vi.stubGlobal('localStorage', { setItem });
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')));
  try {
    const telegram = { type: 'telegram' as const, id: 'tg', enabled: false, botToken: 'private', chatId: '123', messageThreadId: '' };
    const bark = { type: 'bark' as const, id: 'bk', enabled: false, deviceKey: '', group: 'Obsyc', level: 'active' as const };
    const { defaultExternalNotificationSettings } = await import('@/types/config');
    for (const channel of [telegram, bark]) {
      const externalNotification = { ...defaultExternalNotificationSettings, configs: [channel] };
      expect(await saveConfig('', { ...config, settings: { externalNotification } })).toEqual({ ok: false });
    }
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(setItem).not.toHaveBeenCalled();
  } finally {
    transport.desktop = true;
    vi.unstubAllGlobals();
  }
});

it('only suppresses matching commits, including out-of-order delivery', () => {
  const own = configChange(config);
  const other = { revision: own.revision + 1, change: 'other:1' };
  expect(needsConfigRefresh(other)).toBe(true);
  expect(needsConfigRefresh({ ...other, change: own.change })).toBe(false);
  expect(needsConfigRefresh({ ...other, change: null })).toBe(true);
});

it('does not rebase unsaved edits onto a discarded remote snapshot', async () => {
  const before = configChange(config).revision;
  const snapshot = { revision: before + 1, config };
  invoke.mockResolvedValueOnce(snapshot).mockResolvedValueOnce(snapshot);
  expect(await refreshConfiguration(() => false)).toBe(false);
  expect(configChange(config).revision).toBe(before);
  expect(await refreshConfiguration(() => true)).toBe(true);
  expect(configChange(config).revision).toBe(snapshot.revision);
});

it('does not adopt another writer’s revision while saving a locked form', async () => {
  const base = configChange(config).revision + 1;
  const lockedSecrets = [{ field: 'url' }];
  invoke.mockResolvedValueOnce({ revision: base, config, lockedSecrets });
  await refreshConfiguration(() => true);
  invoke.mockResolvedValueOnce({ revision: base + 1, lockedSecrets, notificationChannelSlots: [1] })
    .mockResolvedValueOnce({ revision: base + 2, config, lockedSecrets });
  const before = invoke.mock.calls.length;
  expect(await saveConfig('/data', config)).toMatchObject({
    ok: true, lockedSecrets, notificationChannelSlots: [1],
  });
  expect(invoke.mock.calls.length - before).toBe(1);
  expect(configChange(config).revision).toBe(base + 1);
  expect(needsConfigRefresh({ revision: base + 2, change: 'other' })).toBe(true);
});

it('accepts the credential write without skipping an unrelated revision', async () => {
  const base = configChange(config).revision;
  invoke.mockResolvedValueOnce({ revision: base + 1, cdkConfigured: true });
  await setCredential('cdk', 'fixture');
  expect(configChange(config).revision).toBe(base + 1);
  invoke.mockResolvedValueOnce({ revision: base + 3, cdkConfigured: false });
  await deleteCredential('cdk');
  expect(configChange(config).revision).toBe(base + 1);
  expect(needsConfigRefresh({ revision: base + 3, change: null })).toBe(true);
});
