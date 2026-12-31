import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '@/i18n';

const mocks = vi.hoisted(() => ({
  invoke: vi.fn(),
  openPath: vi.fn(),
  relaunch: vi.fn(),
  downloadWithProxy: vi.fn(),
  toastInfo: vi.fn(),
  toastWarning: vi.fn(),
  toastError: vi.fn(),
  assistBusy: false,
  assistEnabled: false,
  suspend: vi.fn(),
  resume: vi.fn(),
}));

vi.mock('@tauri-apps/api/core', () => ({ invoke: mocks.invoke }));
vi.mock('@tauri-apps/api/path', () => ({
  dirname: async (p: string) => p.replace(/[\\/][^\\/]+$/, ''),
}));
vi.mock('@tauri-apps/plugin-fs', () => ({ exists: vi.fn(async () => true) }));
vi.mock('@tauri-apps/plugin-http', () => ({ fetch: vi.fn() }));
vi.mock('@tauri-apps/plugin-opener', () => ({ openPath: mocks.openPath, openUrl: vi.fn() }));
vi.mock('@tauri-apps/plugin-process', () => ({ relaunch: mocks.relaunch }));
vi.mock('sonner', () => ({
  toast: {
    info: mocks.toastInfo,
    warning: mocks.toastWarning,
    error: mocks.toastError,
  },
}));
vi.mock('@/stores/configFile', () => ({ backupConfigBeforeUpdate: async () => {} }));
vi.mock('@/services/proxyService', () => ({
  downloadWithProxy: mocks.downloadWithProxy,
  proxySettingsForUpdateDownload: () => undefined,
}));
vi.mock('@/services/explorationService', () => ({
  dailyWindowReserved: () => false,
  explorationEnabled: () => mocks.assistEnabled,
  explorationOwnsWindow: () => mocks.assistBusy,
  suspendExplorationForUpdate: mocks.suspend,
  resumeExplorationAfterUpdate: mocks.resume,
}));
vi.mock('@/utils/logger', async importOriginal => {
  const actual = await importOriginal<typeof import('@/utils/logger')>();
  return {
    ...actual,
    flushFileLogs: async () => {},
  };
});

import { applyUpdateAndRestart } from '@/services/silentUpdater';
import { peekUpdateCompleteInfo } from '@/services/updateService';
import { useAppStore } from '@/stores/appStore';

describe('silentUpdater + updateService fallback to executable installer (end-to-end with real store)', () => {
  const initialStore = useAppStore.getState();

  beforeEach(() => {
    vi.clearAllMocks();
    const storage = new Map<string, string>();
    vi.stubGlobal('window', { __TAURI__: {} });
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
      removeItem: (key: string) => storage.delete(key),
    });

    mocks.assistBusy = false;
    mocks.assistEnabled = false;
    mocks.suspend.mockImplementation(async () => {
      mocks.assistBusy = false;
      return true;
    });
    mocks.resume.mockImplementation(() => {
      mocks.assistBusy = true;
    });
    mocks.openPath.mockResolvedValue(undefined);
    mocks.invoke.mockImplementation(async (cmd: string) => {
      if (cmd === 'begin_update_install') return true;
      if (cmd === 'get_data_dir') return 'C:/Obsyc';
      if (cmd === 'get_arch') return 'x86_64';
      return undefined;
    });

    useAppStore.setState({
      ...initialStore,
      backendOS: 'windows',
      backendArch: 'x86_64',
      basePath: 'C:/Obsyc',
      instances: [],
      projectInterface: {
        name: 'Obsyc',
        version: '0.2.1',
        github: 'https://github.com/example/Obsyc',
      } as never,
      downloadStatus: 'completed',
      installStatus: 'idle',
      downloadSavePath: 'C:/Obsyc/cache/Obsyc-v0.2.2-from-v0.2.1.patch.zip',
      updateInfo: {
        hasUpdate: true,
        versionName: 'v0.2.2',
        releaseNote: 'fix notes',
        channel: 'stable',
        updateType: 'incremental',
        fullPackage: {
          url: 'https://example.invalid/Obsyc-v0.2.2-win-x86_64-setup.exe',
          filename: 'Obsyc-v0.2.2-win-x86_64-setup.exe',
          size: 4096,
        },
      },
    }, true);
  });

  afterEach(() => {
    useAppStore.setState(initialStore, true);
    vi.unstubAllGlobals();
  });

  it('handles incremental .patch.zip falling back to full .exe without restarting the app', async () => {
    mocks.assistBusy = true;
    const exePath = 'C:/Obsyc/cache/Obsyc-v0.2.2-win-x86_64-setup.exe';
    mocks.invoke.mockImplementation(async (cmd: string) => {
      if (cmd === 'begin_update_install') return true;
      if (cmd === 'get_data_dir') return 'C:/Obsyc';
      if (cmd === 'get_arch') return 'x86_64';
      if (cmd === 'check_changes_json') {
        return { obsyc_patch: 1, added: [], deleted: [], modified: ['app.exe'], deleted_dir: [] };
      }
      if (cmd === 'apply_project_patch') {
        throw new Error('patch verification failed');
      }
      return undefined;
    });
    mocks.downloadWithProxy.mockResolvedValueOnce({
      session_id: 10,
      actual_save_path: exePath,
      detected_filename: 'Obsyc-v0.2.2-win-x86_64-setup.exe',
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(mocks.openPath).toHaveBeenCalledWith(exePath);
    expect(peekUpdateCompleteInfo()).toMatchObject({
      previousVersion: '0.2.1',
      newVersion: 'v0.2.2',
      releaseNote: 'fix notes',
      channel: 'stable',
      requireVersionCheck: true,
    });
    expect(mocks.toastInfo).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(useAppStore.getState().downloadStatus).toBe('idle');
    expect(useAppStore.getState().downloadSavePath).toBeNull();
    expect(useAppStore.getState().installStatus).toBe('idle');
    expect(mocks.resume).toHaveBeenCalledOnce();
    expect(mocks.invoke).not.toHaveBeenCalledWith('restart_app', expect.anything());
    expect(mocks.relaunch).not.toHaveBeenCalled();
  });

  it('handles MirrorChyan incremental .zip falling back to GitHub .exe without restarting the app', async () => {
    mocks.assistBusy = true;
    const exePath = 'C:/Obsyc/cache/Obsyc-v0.2.2-win-x86_64-setup.exe';
    useAppStore.setState({
      downloadSavePath: 'C:/Obsyc/cache/update.zip',
      updateInfo: {
        hasUpdate: true,
        versionName: 'v0.2.2',
        releaseNote: 'mirror notes',
        channel: 'stable',
        updateType: 'incremental',
      },
    });
    mocks.invoke.mockImplementation(async (cmd: string) => {
      if (cmd === 'begin_update_install') return true;
      if (cmd === 'get_data_dir') return 'C:/Obsyc';
      if (cmd === 'get_arch') return 'x86_64';
      if (cmd === 'check_changes_json') {
        return { added: [], deleted: [], modified: ['app.exe'], deleted_dir: [] };
      }
      if (cmd === 'apply_incremental_update') {
        throw new Error('incremental apply failed');
      }
      if (cmd === 'get_github_release_by_version') {
        return {
          tag_name: 'v0.2.2',
          name: 'v0.2.2',
          body: 'mirror notes',
          prerelease: false,
          draft: false,
          assets: [
            {
              name: 'Obsyc-v0.2.2-win-x86_64-setup.exe',
              size: 4096,
              browser_download_url: 'https://example.invalid/Obsyc-v0.2.2-win-x86_64-setup.exe',
            },
          ],
        };
      }
      return undefined;
    });
    mocks.downloadWithProxy.mockResolvedValueOnce({
      session_id: 11,
      actual_save_path: exePath,
      detected_filename: 'Obsyc-v0.2.2-win-x86_64-setup.exe',
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(mocks.openPath).toHaveBeenCalledWith(exePath);
    expect(peekUpdateCompleteInfo()).toMatchObject({
      previousVersion: '0.2.1',
      newVersion: 'v0.2.2',
      releaseNote: 'mirror notes',
      requireVersionCheck: true,
    });
    expect(mocks.toastInfo).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(useAppStore.getState().downloadStatus).toBe('idle');
    expect(useAppStore.getState().downloadSavePath).toBeNull();
    expect(useAppStore.getState().installStatus).toBe('idle');
    expect(mocks.resume).toHaveBeenCalledOnce();
    expect(mocks.invoke).not.toHaveBeenCalledWith('restart_app', expect.anything());
  });

  it('restarts with requireVersionCheck=false when incremental .patch.zip falls back to full .zip archive', async () => {
    const fullZipPath = 'C:/Obsyc/cache/Obsyc-v0.2.2-win-x86_64.zip';
    useAppStore.setState({
      updateInfo: {
        hasUpdate: true,
        versionName: 'v0.2.2',
        releaseNote: 'zip fallback notes',
        channel: 'stable',
        updateType: 'incremental',
        fullPackage: {
          url: 'https://example.invalid/Obsyc-v0.2.2-win-x86_64.zip',
          filename: 'Obsyc-v0.2.2-win-x86_64.zip',
          size: 8192,
        },
      },
    });
    let extractCalls = 0;
    mocks.invoke.mockImplementation(async (cmd: string) => {
      if (cmd === 'begin_update_install') return true;
      if (cmd === 'get_data_dir') return 'C:/Obsyc';
      if (cmd === 'get_arch') return 'x86_64';
      if (cmd === 'extract_zip') {
        extractCalls += 1;
        return undefined;
      }
      if (cmd === 'check_changes_json') {
        return extractCalls === 1
          ? { obsyc_patch: 1, added: [], deleted: [], modified: ['app.exe'], deleted_dir: [] }
          : null;
      }
      if (cmd === 'apply_project_patch') {
        throw new Error('patch verification failed');
      }
      return undefined;
    });
    mocks.downloadWithProxy.mockResolvedValueOnce({
      session_id: 12,
      actual_save_path: fullZipPath,
      detected_filename: 'Obsyc-v0.2.2-win-x86_64.zip',
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(mocks.openPath).not.toHaveBeenCalled();
    expect(peekUpdateCompleteInfo()).toMatchObject({
      previousVersion: '0.2.1',
      newVersion: 'v0.2.2',
      requireVersionCheck: false,
    });
    expect(mocks.toastInfo).not.toHaveBeenCalled();
    expect(mocks.invoke).toHaveBeenCalledWith('restart_app', { afterUpdate: true });
  });

  it('restarts with requireVersionCheck=false for a normal .zip install', async () => {
    useAppStore.setState({
      downloadSavePath: 'C:/Obsyc/cache/Obsyc-v0.2.2-win-x86_64.zip',
      updateInfo: {
        hasUpdate: true,
        versionName: 'v0.2.2',
        releaseNote: 'normal zip notes',
        channel: 'stable',
        updateType: 'full',
      },
    });
    mocks.invoke.mockImplementation(async (cmd: string) => {
      if (cmd === 'begin_update_install') return true;
      if (cmd === 'get_data_dir') return 'C:/Obsyc';
      if (cmd === 'check_changes_json') return null;
      return undefined;
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(mocks.openPath).not.toHaveBeenCalled();
    expect(peekUpdateCompleteInfo()).toMatchObject({
      previousVersion: '0.2.1',
      newVersion: 'v0.2.2',
      requireVersionCheck: false,
    });
    expect(mocks.toastInfo).not.toHaveBeenCalled();
    expect(mocks.invoke).toHaveBeenCalledWith('restart_app', { afterUpdate: true });
  });

  it('treats direct .exe install as external installer without restarting', async () => {
    mocks.assistBusy = true;
    const exePath = 'C:/Obsyc/cache/Obsyc-v0.2.2-win-x86_64-setup.exe';
    useAppStore.setState({
      downloadSavePath: exePath,
      updateInfo: {
        hasUpdate: true,
        versionName: 'v0.2.2',
        releaseNote: 'direct exe notes',
        channel: 'stable',
        updateType: 'full',
      },
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(mocks.openPath).toHaveBeenCalledWith(exePath);
    expect(peekUpdateCompleteInfo()).toMatchObject({
      previousVersion: '0.2.1',
      newVersion: 'v0.2.2',
      requireVersionCheck: true,
    });
    expect(mocks.toastInfo).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(useAppStore.getState().downloadStatus).toBe('idle');
    expect(useAppStore.getState().downloadSavePath).toBeNull();
    expect(useAppStore.getState().installStatus).toBe('idle');
    expect(mocks.resume).toHaveBeenCalledOnce();
    expect(mocks.invoke).not.toHaveBeenCalledWith('restart_app', expect.anything());
  });
});
