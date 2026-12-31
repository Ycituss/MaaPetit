import { afterEach, expect, it, vi } from 'vitest';
import { useAppStore } from '@/stores/appStore';
import { obsycService } from '../src/services/obsycService';

const desktop = vi.hoisted(() => ({ isTauri: vi.fn(() => false), invoke: vi.fn(async () => 7) }));
vi.mock('@tauri-apps/api/core', async importOriginal => ({
  ...await importOriginal<typeof import('@tauri-apps/api/core')>(),
  invoke: desktop.invoke,
}));
vi.mock('@/utils/paths', async importOriginal => ({
  ...await importOriginal<typeof import('@/utils/paths')>(),
  isTauri: desktop.isTauri,
}));

const post = vi.hoisted(() => vi.fn(async () => ({ connId: 7 })));
vi.mock('@/utils/hostClient', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/utils/hostClient')>(),
  apiPost: post,
}));

afterEach(() => {
  useAppStore.setState(useAppStore.getInitialState(), true);
  post.mockClear();
  desktop.isTauri.mockReturnValue(false);
  desktop.invoke.mockClear();
});

it('applies the Win32 opt-in on reconnect and restores the original order when disabled', async () => {
  const original = {
    type: 'Win32' as const, handle: 13, screencap_method: 2, screencap_fallbacks: [8, 32, 16],
    mouse_method: 1, keyboard_method: 1, hdr_mode: 'off' as const, display_short_side: 720,
  };
  const path = '/obsyc/instances/assist/connect';
  await obsycService.connectController('assist', original);
  expect(post).toHaveBeenLastCalledWith(path, original);
  useAppStore.setState({ win32CaptureCompatibility: true });
  await obsycService.connectController('assist', original);
  expect(post).toHaveBeenLastCalledWith(path, {
    ...original, screencap_method: 8, screencap_fallbacks: [32, 16],
  });
  expect(original.screencap_method).toBe(2);
  expect(original.screencap_fallbacks).toEqual([8, 32, 16]);
  useAppStore.setState({ win32CaptureCompatibility: false });
  await obsycService.connectController('assist', original);
  expect(post).toHaveBeenLastCalledWith(path, original);
});

it('does not replace macOS capture settings', async () => {
  useAppStore.setState({ win32CaptureCompatibility: true });
  const config = { type: 'MacOS' as const, handle: 1, screencap_method: 1, input_method: 1 };
  await obsycService.connectController('mac', config);
  expect(post).toHaveBeenCalledWith('/obsyc/instances/mac/connect', config);
});

it('sends the ordered fallback list to the native Windows connection command', async () => {
  desktop.isTauri.mockReturnValue(true);
  useAppStore.setState({ win32CaptureCompatibility: true });
  const config = { type: 'Win32' as const, handle: 9, screencap_method: 2, mouse_method: 1, keyboard_method: 1 };
  await obsycService.connectController('assist', config, 'run');
  expect(desktop.invoke).toHaveBeenCalledWith('obsyc_connect_controller', {
    instanceId: 'assist', runId: 'run',
    config: { ...config, screencap_method: 8, screencap_fallbacks: [32, 16] },
  });
  expect(post).not.toHaveBeenCalled();
});
