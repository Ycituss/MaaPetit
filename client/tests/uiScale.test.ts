import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { restoreUiScale, useUiScaleStore } from '@/stores/uiScaleStore';

const setZoom = vi.hoisted(() => vi.fn());
vi.mock('@tauri-apps/api/webview', () => ({ getCurrentWebview: () => ({ setZoom }) }));

const key = 'obsyc.mainWindowScale';
const apply = useUiScaleStore.getState().apply;

beforeEach(() => {
  vi.stubGlobal('window', { __TAURI__: {} });
  vi.stubGlobal('localStorage', { getItem: vi.fn().mockReturnValue(null), setItem: vi.fn() });
  useUiScaleStore.setState({ percent: 100, error: null });
  setZoom.mockReset();
});

afterEach(() => vi.unstubAllGlobals());

describe('desktop UI scale', () => {
  it('applies every 5% step from 50% to 200% as a WebView factor', async () => {
    for (let percent = 50; percent <= 200; percent += 5) {
      await apply(percent);
      expect(setZoom).toHaveBeenLastCalledWith(percent / 100);
      expect(localStorage.setItem).toHaveBeenLastCalledWith(key, String(percent));
      expect(useUiScaleStore.getState().percent).toBe(percent);
    }
    expect(setZoom).toHaveBeenCalledTimes(31);
  });

  it('restores a non-preset step without rewriting the stored preference', async () => {
    vi.mocked(localStorage.getItem).mockReturnValue('135');
    await restoreUiScale();
    expect(localStorage.getItem).toHaveBeenCalledWith(key);
    expect(setZoom).toHaveBeenCalledWith(1.35);
    expect(localStorage.setItem).not.toHaveBeenCalled();
  });

  it('keeps the default for missing, corrupt, out-of-range or off-step values', async () => {
    for (const value of [null, '', '100', '50%', '1e2', ' 150', '0150', 'NaN', '45', '205', '102', '99.5']) {
      vi.mocked(localStorage.getItem).mockReturnValue(value);
      await restoreUiScale();
    }
    expect(setZoom).not.toHaveBeenCalled();
    expect(localStorage.setItem).not.toHaveBeenCalled();
    expect(useUiScaleStore.getState().percent).toBe(100);
  });

  it('does not change browser zoom or saved preferences on the web', async () => {
    vi.stubGlobal('window', {});
    await apply(150);
    expect(setZoom).not.toHaveBeenCalled();
    expect(localStorage.setItem).not.toHaveBeenCalled();
  });

  it('does not persist a rejected native change and permits retry', async () => {
    setZoom.mockRejectedValueOnce(new Error('zoom unavailable'));
    await apply(125);
    expect(useUiScaleStore.getState()).toMatchObject({ percent: 100, error: 'uiScaleFailed' });
    expect(localStorage.setItem).not.toHaveBeenCalled();
    await apply(125);
    expect(useUiScaleStore.getState()).toMatchObject({ percent: 125, error: null });
  });

  it('keeps the applied zoom usable when local storage is unavailable', async () => {
    vi.mocked(localStorage.getItem).mockImplementation(() => {
      throw new Error('storage disabled');
    });
    await restoreUiScale();
    expect(setZoom).not.toHaveBeenCalled();
    await apply(150);
    expect(useUiScaleStore.getState()).toMatchObject({ percent: 150, error: 'uiScaleNotSaved' });
    await apply(100);
    expect(setZoom).toHaveBeenLastCalledWith(1);
  });

  it('applies a reset only after a pending zoom has finished', async () => {
    let finish!: () => void;
    setZoom.mockReturnValueOnce(new Promise<void>((resolve) => { finish = resolve; }));
    const zoom = apply(200);
    const reset = apply(100);
    await vi.waitFor(() => expect(setZoom).toHaveBeenCalledTimes(1));
    expect(localStorage.setItem).not.toHaveBeenCalled();
    finish();
    await Promise.all([zoom, reset]);
    expect(setZoom.mock.calls).toEqual([[2], [1]]);
    expect(localStorage.setItem).toHaveBeenLastCalledWith(key, '100');
    expect(useUiScaleStore.getState().percent).toBe(100);
  });
});
