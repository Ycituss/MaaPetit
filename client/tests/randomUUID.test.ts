import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { apiGetMock, apiPostMock } = vi.hoisted(() => ({
  apiGetMock: vi.fn(),
  apiPostMock: vi.fn(),
}));

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));
vi.mock('@/tasks/developerTasks', () => ({
  ROUTE_TEST_ENTRY: 'Obsyc_RouteTest',
  isDeveloperTask: () => false,
}));
vi.mock('@/utils/backendApi', () => ({
  apiDelete: vi.fn(),
  apiGet: apiGetMock,
  apiPost: apiPostMock,
  apiPut: vi.fn(),
  getApiBase: () => '/api',
}));
vi.mock('@/services/wsService', () => ({
  onObsycCallback: vi.fn(() => () => {}),
}));
vi.mock('@/stores/appStore', () => ({
  useAppStore: {
    getState: () => ({
      devMode: false,
      projectInterface: {
        version: '0.2.2',
        task: [{ name: 'fishing_coastal', entry: 'Obsyc_CoastalFishing' }],
      },
      helpImproveRouteTelemetry: false,
      helpImproveCoastalSamples: false,
      helpImproveBlessingStats: false,
      setObsycInitialized: vi.fn(),
    }),
  },
}));

import { formatUuidV4FromBytes, randomUUID } from '@/utils/randomUUID';
// Import real obsycService via relative path (bypassing vitest.config.ts `@/services/obsycService` stub).
import { obsycService } from '../src/services/obsycService';

const UUID_V4_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

describe('randomUUID non-secure context compatibility', () => {
  const originalCrypto = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document');

  beforeEach(() => {
    apiGetMock.mockReset();
    apiPostMock.mockReset();
  });

  afterEach(() => {
    if (originalCrypto) {
      Object.defineProperty(globalThis, 'crypto', originalCrypto);
    }
    if (originalDocument) {
      Object.defineProperty(globalThis, 'document', originalDocument);
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
  });

  it('delegates directly to native crypto.randomUUID when available', () => {
    const nativeMock = vi.fn(() => '12345678-1234-4123-8123-123456789abc');
    expect(randomUUID({ randomUUID: nativeMock })).toBe('12345678-1234-4123-8123-123456789abc');
    expect(nativeMock).toHaveBeenCalledTimes(1);
  });

  it('falls back to crypto.getRandomValues in LAN HTTP non-secure contexts', () => {
    const realGetRandomValues = globalThis.crypto.getRandomValues.bind(globalThis.crypto);
    const insecureCrypto = {
      randomUUID: undefined,
      getRandomValues: vi.fn(<T extends Uint8Array>(arr: T) => realGetRandomValues(arr)),
    };

    const id1 = randomUUID(insecureCrypto);
    const id2 = randomUUID(insecureCrypto);
    expect(id1).toMatch(UUID_V4_RE);
    expect(id2).toMatch(UUID_V4_RE);
    expect(id1).not.toBe(id2);
    expect(insecureCrypto.getRandomValues).toHaveBeenCalledTimes(2);
  });

  it('masks RFC 4122 version 4 and variant bits deterministically and handles missing crypto', () => {
    const seq = Uint8Array.from({ length: 16 }, (_, i) => i);
    expect(formatUuidV4FromBytes(seq)).toBe('00010203-0405-4607-8809-0a0b0c0d0e0f');

    const allOnes = new Uint8Array(16).fill(0xff);
    expect(formatUuidV4FromBytes(allOnes)).toBe('ffffffff-ffff-4fff-bfff-ffffffffffff');

    expect(randomUUID(undefined)).toMatch(UUID_V4_RE);
  });

  it('allows obsycService.startTasks to submit HTTP task start when crypto.randomUUID is absent', async () => {
    const realGetRandomValues = globalThis.crypto.getRandomValues.bind(globalThis.crypto);
    Object.defineProperty(globalThis, 'crypto', {
      configurable: true,
      value: { getRandomValues: realGetRandomValues },
    });
    const dataset: Record<string, string | undefined> = {};
    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      value: { documentElement: { dataset } },
    });

    apiGetMock.mockResolvedValue({
      instances: {
        'inst-lan': {
          connected: true,
          resource_loaded: true,
          tasker_inited: true,
          is_running: false,
          task_run_state: {
            statuses: {},
            mappings: {},
            pending_task_ids: [],
            current_task_index: 0,
            overall_status: null,
          },
        },
      },
      cached_adb_devices: [],
      cached_win32_windows: [],
      cached_wlroots_sockets: [],
      cached_gamescope_instances: [],
    });
    apiPostMock.mockResolvedValue({ taskIds: [42] });

    const taskIds = await obsycService.startTasks(
      'inst-lan',
      [{ entry: 'Obsyc_CoastalFishing', pipeline_override: '{}' }],
      [{ child_exec: './python/python.exe', child_args: ['-u', '-m', 'obsyc.agent'] }],
      'D:\\Obsyc',
    );

    expect(taskIds).toEqual([42]);
    expect(dataset.obsycStarting).toBeUndefined();
    expect(apiPostMock).toHaveBeenCalledTimes(1);
    const [endpoint, body] = apiPostMock.mock.calls[0] as [
      string,
      { pi_envs: Record<string, string> },
    ];
    expect(endpoint).toBe('/obsyc/instances/inst-lan/tasks/start');
    expect(body.pi_envs?.PI_OBSYC_RUN_PLAN).toBeUndefined();
  });
});
