import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { loadConfig } from '@/stores/configFile';
import { commitConfig, importHostConfig, query } from '@/utils/hostClient';
import { getCredentialStatus, setCredential, deleteCredential } from '@/stores/credentials';
import { ApiGetError, apiDelete, apiGet, apiPost, apiPut } from '@/utils/backendApi';

import { classifyWebHeartbeat } from '@/utils/webHeartbeat';
import enUS from '@/i18n/locales/en-US';
import jaJP from '@/i18n/locales/ja-JP';
import koKR from '@/i18n/locales/ko-KR';
import viVN from '@/i18n/locales/vi-VN';
import zhCN from '@/i18n/locales/zh-CN';
import zhTW from '@/i18n/locales/zh-TW';

const host = vi.hoisted(() => ({ desktop: false, invoke: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: host.invoke }));
vi.mock('@/utils/paths', () => ({ isTauri: () => host.desktop }));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

describe.each([true, false])('host client with desktop=%s', desktop => {
  function connect(...responses: unknown[]) {
    host.desktop = desktop;
    vi.stubGlobal('window', { location: new URL('http://localhost') });
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    for (const value of responses) {
      if (desktop) host.invoke.mockResolvedValueOnce(value);
      else fetch.mockResolvedValueOnce(Response.json(value));
    }
    return fetch;
  }

  it('asks at the same address with the same body', async () => {
    const fetch = connect(['a'], 'b', 'c', null);
    expect(await apiGet('/obsyc/windows?window_regex=无限 暖暖')).toEqual(['a']);
    expect(await apiPost('/notifications/qq/botkey/poll', { sessionId: 'x', left: undefined })).toBe('b');
    expect(await apiPut('/obsyc/instances/i', {})).toBe('c');
    await apiDelete('/obsyc/instances/i');
    const asked = desktop
      ? host.invoke.mock.calls.map(([, { method, address, body }]) => [method, address, body && JSON.stringify(body)])
      : fetch.mock.calls.map(([url, { method = 'GET', body } = {} as RequestInit]) => [method, new URL(url, 'http://localhost').href.replace('http://localhost/api', ''), body]);
    expect(asked).toEqual([
      ['GET', '/obsyc/windows?window_regex=%E6%97%A0%E9%99%90%20%E6%9A%96%E6%9A%96', undefined],
      ['POST', '/notifications/qq/botkey/poll', '{"sessionId":"x"}'],
      ['PUT', '/obsyc/instances/i', '{}'],
      ['DELETE', '/obsyc/instances/i', undefined],
    ]);
    if (desktop) {
      expect(new Set(host.invoke.mock.calls.map(([command]) => command))).toEqual(new Set(['api']));
      expect(fetch).not.toHaveBeenCalled();
    }
  });

  it('shows the words of the host for a failure on the desktop, and in a browser what it always said', async () => {
    const fetch = connect();
    if (desktop) host.invoke.mockRejectedValueOnce('Access is denied. (os error 5)');
    else fetch.mockResolvedValueOnce(new Response(null, { status: 500 }));
    // A page puts one of its own sentences for whatever is no Error (`useConnectionPanel.ts`), so this stays the bare text
    const failure = await apiGet('/runs').catch((error: unknown) => error);
    expect(failure).toEqual(desktop ? 'Access is denied. (os error 5)' : new ApiGetError(500, 'API GET /runs failed (500): '));
  });

  it('preserves config validation errors across both transports', async () => {
    const error = { kind: 'invalid', detail: 'mixedKeyRejected' };
    const fetch = connect();
    if (desktop) host.invoke.mockRejectedValueOnce(error);
    else fetch.mockResolvedValueOnce(Response.json(error, { status: 422 }));
    await expect(commitConfig({ revision: 5 })).rejects.toMatchObject({ detail: error.detail });
  });

  it('returns the status of the exact saved revision', async () => {
    const receipt = { revision: 6, lockedSecrets: [], storeError: null };
    connect(receipt);
    expect(await commitConfig({ revision: 5 })).toEqual(receipt);
  });

  it('imports the same portable view using the accepted base revision', async () => {
    const config = { version: '1.0', settings: {}, instances: [] };
    const snapshot = { revision: 5, config };
    const fetch = connect(snapshot, desktop ? 6 : { revision: 6 });
    const payload = await query<typeof snapshot>('read_config', '/config');
    expect(await importHostConfig(payload)).toBe(6);
    if (desktop) {
      expect(host.invoke).toHaveBeenLastCalledWith('config_import', { payload: snapshot });
      expect(fetch).not.toHaveBeenCalled();
    } else {
      expect(fetch).toHaveBeenLastCalledWith('/api/config', expect.objectContaining({
        method: 'PUT', body: JSON.stringify(snapshot),
      }));
      expect(host.invoke).not.toHaveBeenCalled();
    }
  });

  it('passes credential values only on replacement and returns status on deletion', async () => {
    const empty = { githubPatConfigured: false };
    const stored = { githubPatConfigured: true, githubPatLast4: 'test' };
    const fetch = connect(empty, stored, empty);
    expect(await getCredentialStatus()).toEqual(empty);
    expect(await setCredential('githubPat', 'fixture-test')).toEqual(stored);
    expect(await deleteCredential('githubPat')).toEqual(empty);
    const calls = desktop ? host.invoke.mock.calls : fetch.mock.calls;
    expect(calls.map(args => JSON.stringify(args).includes('fixture-test'))).toEqual([false, true, false]);
    expect(calls.map(args => args[0])).toEqual(desktop
      ? ['api', 'set_credential', 'delete_credential']
      : ['/api/credentials', '/api/credentials/set', '/api/credentials/remove']);
  });
});

it('distinguishes forbidden heartbeat responses from connection failures', () => {
  expect(classifyWebHeartbeat(403, false, 'text/plain')).toBe('forbidden');
  expect(classifyWebHeartbeat(401, false, 'application/json')).toBe('login');
  expect(classifyWebHeartbeat(200, true, 'application/json')).toBe('ready');
  expect(classifyWebHeartbeat(200, true, 'text/html')).toBe('error');
  expect(classifyWebHeartbeat(502, false, 'text/plain')).toBe('error');
});

it('provides a forbidden-origin message in every shipped locale', () => {
  for (const locale of [zhCN, zhTW, enUS, jaJP, koKR, viVN]) {
    expect(locale.webserver.originForbidden.trim()).not.toBe('');
  }
});

describe('configService.loadConfig strict fallback guard', () => {
  beforeEach(() => {
    host.desktop = false;
    vi.stubGlobal('window', { location: new URL('http://localhost') });
    vi.stubGlobal('fetch', async () => { throw new Error('backend unavailable'); });
  });

  it('throws instead of returning the default config when allowFallback is false', async () => {
    await expect(loadConfig('/app', 'Obsyc', { allowFallback: false })).rejects.toThrow('backend unavailable');
  });

  it('keeps the legacy fallback for startup', async () => {
    const loaded = await loadConfig('/app', 'Obsyc');
    expect(loaded.config.instances).toEqual([]);
    expect(loaded.lockedSecrets).toEqual([]);
  });
});
