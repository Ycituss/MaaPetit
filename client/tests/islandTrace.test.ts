import { afterEach, expect, it, vi } from 'vitest';

const invoke = vi.hoisted(() => vi.fn().mockResolvedValue(undefined));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
  invoke.mockClear();
});

it('never invokes the diagnostic command without the desktop opt-in', async () => {
  const { mark } = await import('@/utils/islandTrace');
  mark('island', 'read');
  expect(invoke).not.toHaveBeenCalled();
});

it('records the exact revision after the desktop opt-in and tolerates unavailable IPC', async () => {
  vi.stubGlobal('__OBSYC_ISLAND_TRACE__', true);
  const { mark } = await import('@/utils/islandTrace');
  invoke.mockRejectedValueOnce(new Error('closed'));
  mark('island', 'commit', 'coastal-0123456789', 105);
  expect(invoke).toHaveBeenCalledWith('island_trace_mark', {
    source: 'island', stage: 'commit', session: 'coastal-0123456789', revision: 105, atUs: expect.any(Number),
  });
});
