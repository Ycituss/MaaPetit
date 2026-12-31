import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { exists } from '@tauri-apps/plugin-fs';
const { openPathMock, invokeMock, relaunchMock, downloadWithProxyMock, storeState } = vi.hoisted(() => {
  const state: Record<string, any> = {
    backendOS: 'windows',
    backendArch: 'x86_64',
    downloadSavePath: null as string | null,
    updateInfo: null as Record<string, any> | null,
    projectInterface: null as Record<string, any> | null,
    proxySettings: undefined,
    mirrorChyanSettings: {},
    setDownloadSavePath: vi.fn((path: string | null) => { state.downloadSavePath = path; }),
    setUpdateInfo: vi.fn((info: Record<string, any> | null) => { state.updateInfo = info; }),
  };
  return {
    openPathMock: vi.fn(),
    invokeMock: vi.fn(),
    relaunchMock: vi.fn(),
    downloadWithProxyMock: vi.fn(),
    storeState: state,
  };
});

vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/path', () => ({
  dirname: async (p: string) => p.replace(/[\\/][^\\/]+$/, ''),
}));
vi.mock('@tauri-apps/plugin-fs', () => ({ exists: vi.fn() }));
vi.mock('@tauri-apps/plugin-opener', () => ({ openPath: openPathMock }));
vi.mock('@tauri-apps/plugin-process', () => ({ relaunch: relaunchMock }));
vi.mock('@/stores/configFile', () => ({ backupConfigBeforeUpdate: async () => {} }));
vi.mock('@/services/proxyService', () => ({ downloadWithProxy: downloadWithProxyMock }));
vi.mock('@/stores/appStore', () => ({
  useAppStore: { getState: () => storeState },
  flushSaveConfigAsync: async () => {},
}));

import { installUpdate, restartApp, matchGitHubAsset, extractChangelogForVersion, resolveUpdateCompletion, peekUpdateCompleteInfo,
  stripReleaseDownloadSection, checkAndPrepareDownload,
  getPendingUpdateInfo, savePendingUpdateInfo, clearPendingUpdateInfo,
  saveUpdateCompleteInfo, clearUpdateCompleteInfo, consumeUpdateCompleteInfo, getLastSeenAppVersion, setLastSeenAppVersion } from '@/services/updateService';
const info = { previousVersion: '0.2.1', newVersion: '0.2.2', releaseNote: '', timestamp: 1 };
beforeEach(() => {
  const values = new Map<string, string>();
  vi.stubGlobal('localStorage', { getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value), removeItem: (key: string) => values.delete(key) });
});
afterEach(() => vi.unstubAllGlobals());
describe('runtime package selection', () => {
  it.each([0, 100])('prefers the runtime archive even when setup comes first and size=%s', async size => {
    const asset = (name: string, bytes = size) => ({ name, size: bytes, browser_download_url: 'https://example.invalid/' + name });
    const assets = [asset('Obsyc-v0.2.2-win-x86_64-setup.exe', size * 2), asset('Obsyc-v0.2.2-source.zip'),
      asset('Obsyc-v0.2.2-from-v0.2.1.patch.zip'), asset('Obsyc-v0.2.2-win-x86_64.zip')];
    expect((await matchGitHubAsset(assets))?.name).toBe('Obsyc-v0.2.2-win-x86_64.zip');
    expect((await matchGitHubAsset([assets[0]]))?.name).toContain('-setup.exe');
  });
});
describe('pending update recovery', () => {
  const beta = { versionName: 'v0.3.0-beta.3', channel: 'beta', releaseNote: '', downloadSavePath: 'beta.zip', timestamp: 1 };
  const stable = { ...beta, versionName: 'v0.3.0', channel: 'stable', downloadSavePath: 'stable.zip', timestamp: 2 };
  beforeEach(() => { vi.mocked(exists).mockReset().mockResolvedValue(true); });

  it.each([beta, { ...beta, channel: undefined }, { ...beta, versionName: 'v0.3.0-rc.1', channel: 'stable' }])(
    'discards a cached prerelease on the stable channel: %j', async info => {
      savePendingUpdateInfo(info);
      await expect(getPendingUpdateInfo('v0.2.6', 'stable')).resolves.toBeNull();
      await expect(getPendingUpdateInfo('v0.2.6', 'beta')).resolves.toBeNull();
    },
  );

  it.each([beta, stable])('continues to accept %j on the beta channel', async info => {
    savePendingUpdateInfo(info);
    await expect(getPendingUpdateInfo('v0.2.6', 'beta')).resolves.toEqual(info);
  });

  it('does not restore a package cleared while checking its file', async () => {
    savePendingUpdateInfo(beta);
    const reading = getPendingUpdateInfo('v0.2.6');
    clearPendingUpdateInfo();
    await expect(reading).resolves.toBeNull();
  });

  it('does not move a replacement package at the same path into the old folder', async () => {
    savePendingUpdateInfo(beta);
    const reading = getPendingUpdateInfo(beta.versionName, 'beta');
    const replacement = { ...stable, downloadSavePath: beta.downloadSavePath };
    savePendingUpdateInfo(replacement);
    await expect(reading).resolves.toBeNull();
    expect(invokeMock).not.toHaveBeenCalledWith('move_file_to_old', { filePath: beta.downloadSavePath });
    await expect(getPendingUpdateInfo(beta.versionName, 'stable')).resolves.toEqual(replacement);
  });

  it.each(['present', 'missing', 'error'])('keeps a newer record when the previous file is %s', async result => {
    if (result === 'error') vi.mocked(exists).mockRejectedValueOnce(new Error('read failed'));
    else vi.mocked(exists).mockResolvedValueOnce(result === 'present');
    savePendingUpdateInfo(beta);
    const reading = getPendingUpdateInfo('v0.2.6');
    savePendingUpdateInfo(stable);
    await expect(reading).resolves.toBeNull();
    await expect(getPendingUpdateInfo('v0.2.6')).resolves.toEqual(stable);
  });
});

describe('post-upgrade release notes', () => {
  it('keeps startup IPC paths relative and guards empty/debug version recording', () => {
    const app = readFileSync(new URL('../src/hooks/app/useAppStartup.ts', import.meta.url), 'utf8');
    expect(app).toMatch(/invoke<string>\('read_local_file', \{ filename: 'CHANGELOG\.md' \}\)/);
    expect(app).toMatch(/if \(!autoStart && currentVersionNow && !isDebugVersion\(currentVersionNow\)\)\s*\{\s*const pending = peekUpdateCompleteInfo/);
    expect(app).toMatch(/else if \(currentVersionNow && !isDebugVersion\(currentVersionNow\)\)\s*\{\s*setLastSeenAppVersion\(currentVersionNow\)/);
  });
  const changelog = '\uFEFF# Changes\r\n\r\n## [v0.2.2] - today\r\n### Added\r\n- **Silent** updates\r\n\r\n## [0.2.1]\r\n- old\r\n';
  it.each(['DEBUG_VERSION', '0.3.0-ci.123', ''])('rejects current version %j with or without pending notes and preserves the stable upgrade cursor', version => {
    setLastSeenAppVersion('0.2.1');
    for (const pending of [null, info, { ...info, newVersion: version }, { ...info, requireVersionCheck: true }]) {
      if (pending) saveUpdateCompleteInfo(pending); else clearUpdateCompleteInfo();
      const complete = resolveUpdateCompletion(version, getLastSeenAppVersion(), peekUpdateCompleteInfo(), changelog, false);
      expect(complete).toBeNull();
      if (complete) setLastSeenAppVersion(complete.newVersion);
      expect(getLastSeenAppVersion()).toBe('0.2.1');
      expect(peekUpdateCompleteInfo()).toEqual(pending);
    }
    clearUpdateCompleteInfo();
    const stable = resolveUpdateCompletion('0.2.2', getLastSeenAppVersion(), null, changelog, false);
    expect(stable).toMatchObject({ previousVersion: '0.2.1', newVersion: '0.2.2', releaseNote: '### Added\n- **Silent** updates' });
    setLastSeenAppVersion(stable!.newVersion);
    expect(getLastSeenAppVersion()).toBe('0.2.2');
  });
  it.each(['DEBUG_VERSION', '0.3.0-ci.123', ''])('refuses direct storage writes of %j from any caller', version => {
    setLastSeenAppVersion('0.2.1');
    setLastSeenAppVersion(version);
    expect(getLastSeenAppVersion()).toBe('0.2.1');
  });
  it('keeps first install silent after a debug launch and preserves unattended upgrade notes', () => {
    setLastSeenAppVersion('DEBUG_VERSION');
    expect(getLastSeenAppVersion()).toBeNull();
    expect(resolveUpdateCompletion('0.2.2', getLastSeenAppVersion(), null, changelog, false)).toBeNull();
    setLastSeenAppVersion('0.2.1'); saveUpdateCompleteInfo(info);
    expect(resolveUpdateCompletion('0.2.2', getLastSeenAppVersion(), peekUpdateCompleteInfo(), changelog, true)).toBeNull();
    expect(getLastSeenAppVersion()).toBe('0.2.1'); expect(peekUpdateCompleteInfo()).toEqual(info);
    expect(resolveUpdateCompletion('0.2.2', getLastSeenAppVersion(), peekUpdateCompleteInfo(), changelog, false)?.releaseNote).toContain('Silent');
  });
  it('extracts only the matching version with BOM, CRLF and v prefix support', () => {
    expect(extractChangelogForVersion(changelog, '0.2.2')).toBe('### Added\n- **Silent** updates');
    expect(extractChangelogForVersion(changelog, 'v0.2.1')).toBe('- old');
    expect(extractChangelogForVersion(changelog, '0.3.0')).toBe('');
  });
  it('covers internal update, installer upgrade, first install, downgrade and version-check mismatch', () => {
    expect(resolveUpdateCompletion('0.2.2', '0.2.1', info, changelog, false)?.releaseNote).toContain('Silent');
    expect(resolveUpdateCompletion('0.2.2', '0.2.1', null, changelog, false)).toMatchObject({ previousVersion: '0.2.1', newVersion: '0.2.2' });
    expect(resolveUpdateCompletion('0.2.2', null, null, changelog, false)).toBeNull();
    expect(resolveUpdateCompletion('0.2.2', '0.2.2', null, changelog, false)).toBeNull();
    expect(resolveUpdateCompletion('0.2.1', '0.2.2', null, changelog, false)).toBeNull();
    expect(resolveUpdateCompletion('0.2.1', '0.2.1', { ...info, requireVersionCheck: true }, changelog, false)).toBeNull();
  });
  it('peeks without consuming and preserves both keys on unattended autostart', () => {
    saveUpdateCompleteInfo(info); setLastSeenAppVersion('0.2.1');
    expect(peekUpdateCompleteInfo()).toEqual(info);
    expect(resolveUpdateCompletion('0.2.2', getLastSeenAppVersion(), peekUpdateCompleteInfo(), changelog, true)).toBeNull();
    expect(peekUpdateCompleteInfo()).toEqual(info); expect(getLastSeenAppVersion()).toBe('0.2.1');
    expect(consumeUpdateCompleteInfo()).toEqual(info); expect(peekUpdateCompleteInfo()).toBeNull();
    saveUpdateCompleteInfo(info); clearUpdateCompleteInfo(); expect(peekUpdateCompleteInfo()).toBeNull();
  });
});

describe('installUpdate concurrency', () => {
  beforeEach(() => {
    openPathMock.mockReset();
    invokeMock.mockReset();
    relaunchMock.mockReset();
    downloadWithProxyMock.mockReset();
    storeState.downloadSavePath = null;
    storeState.updateInfo = null;
    storeState.projectInterface = null;
    storeState.setDownloadSavePath.mockClear();
    storeState.setUpdateInfo.mockClear();
    invokeMock.mockResolvedValue(undefined);
  });

  it('returns the same in-flight install result and installed path to duplicate callers instead of false', async () => {
    let resolveOpen: (() => void) | undefined;
    openPathMock.mockImplementation(
      () => new Promise<void>((resolve) => { resolveOpen = resolve; }),
    );

    const onInstalledPathFirst = vi.fn();
    const onInstalledPathSecond = vi.fn();
    const options = {
      zipPath: 'C:\\tmp\\Obsyc-Setup.exe',
      targetDir: 'C:\\Obsyc',
      newVersion: '0.2.3',
    };
    const first = installUpdate({ ...options, onInstalledPath: onInstalledPathFirst });
    const second = installUpdate({ ...options, onInstalledPath: onInstalledPathSecond });

    // Let both callers reach the shared in-flight promise, then finish the installer.
    await vi.waitFor(() => expect(openPathMock).toHaveBeenCalledTimes(1));
    resolveOpen?.();
    await expect(Promise.all([first, second])).resolves.toEqual([true, true]);
    expect(onInstalledPathFirst).toHaveBeenCalledWith('C:\\tmp\\Obsyc-Setup.exe');
    expect(onInstalledPathSecond).toHaveBeenCalledWith('C:\\tmp\\Obsyc-Setup.exe');
  });

  it('reports the fallback exe path via store and onInstalledPath when incremental patch falls back to an exe installer', async () => {
    const patchPath = 'C:\\Obsyc\\cache\\Obsyc-v0.2.3-from-v0.2.2.patch.zip';
    const exePath = 'C:\\Obsyc\\cache\\Obsyc-v0.2.3-win-x86_64-setup.exe';
    storeState.downloadSavePath = patchPath;
    storeState.updateInfo = {
      hasUpdate: true,
      versionName: 'v0.2.3',
      releaseNote: 'release notes',
      channel: 'stable',
      updateType: 'incremental',
    };
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'check_changes_json') {
        return { obsyc_patch: 1, added: [], deleted: [], modified: ['app.exe'], deleted_dir: [] };
      }
      if (cmd === 'apply_project_patch') {
        throw new Error('baseline hash mismatch');
      }
      return undefined;
    });
    downloadWithProxyMock.mockResolvedValueOnce({
      session_id: 1,
      actual_save_path: exePath,
      detected_filename: 'Obsyc-v0.2.3-win-x86_64-setup.exe',
    });
    const onInstalledPath = vi.fn();

    const ok = await installUpdate({
      zipPath: patchPath,
      targetDir: 'C:\\Obsyc',
      newVersion: 'v0.2.3',
      updateType: 'incremental',
      fullPackage: {
        url: 'https://example.invalid/Obsyc-v0.2.3-win-x86_64-setup.exe',
        filename: 'Obsyc-v0.2.3-win-x86_64-setup.exe',
        size: 1024,
      },
      onInstalledPath,
    });

    expect(ok).toBe(true);
    expect(openPathMock).toHaveBeenCalledWith(exePath);
    expect(storeState.setDownloadSavePath).toHaveBeenCalledWith(exePath);
    expect(storeState.downloadSavePath).toBe(exePath);
    expect(onInstalledPath).toHaveBeenCalledWith(exePath);
  });

  it('reports the fallback zip path when incremental patch falls back to a full zip archive', async () => {
    const patchPath = 'C:\\Obsyc\\cache\\Obsyc-v0.2.3-from-v0.2.2.patch.zip';
    const fullZipPath = 'C:\\Obsyc\\cache\\Obsyc-v0.2.3-win-x86_64.zip';
    storeState.downloadSavePath = patchPath;
    let extractCount = 0;
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'extract_zip') {
        extractCount += 1;
        return undefined;
      }
      if (cmd === 'check_changes_json') {
        if (extractCount === 1) {
          return { obsyc_patch: 1, added: [], deleted: [], modified: ['app.exe'], deleted_dir: [] };
        }
        return null;
      }
      if (cmd === 'apply_project_patch') {
        throw new Error('baseline hash mismatch');
      }
      return undefined;
    });
    downloadWithProxyMock.mockResolvedValueOnce({
      session_id: 2,
      actual_save_path: fullZipPath,
      detected_filename: 'Obsyc-v0.2.3-win-x86_64.zip',
    });
    const onInstalledPath = vi.fn();

    const ok = await installUpdate({
      zipPath: patchPath,
      targetDir: 'C:\\Obsyc',
      newVersion: 'v0.2.3',
      updateType: 'incremental',
      fullPackage: {
        url: 'https://example.invalid/Obsyc-v0.2.3-win-x86_64.zip',
        filename: 'Obsyc-v0.2.3-win-x86_64.zip',
        size: 2048,
      },
      onInstalledPath,
    });

    expect(ok).toBe(true);
    expect(openPathMock).not.toHaveBeenCalled();
    expect(invokeMock).toHaveBeenCalledWith('apply_full_update', expect.objectContaining({
      targetDir: 'C:\\Obsyc',
    }));
    expect(storeState.downloadSavePath).toBe(fullZipPath);
    expect(onInstalledPath).toHaveBeenCalledWith(fullZipPath);
  });

  it('does not bypass a rejected update restart with an unguarded relaunch', async () => {
    invokeMock.mockRejectedValueOnce(new Error('Task is still running'));

    await expect(restartApp({ afterUpdate: true })).rejects.toThrow('Task is still running');

    expect(invokeMock).toHaveBeenLastCalledWith('restart_app', { afterUpdate: true });
    expect(relaunchMock).not.toHaveBeenCalled();
  });
});

describe('release download section stripping', () => {
  const markedNote = [
    '<!-- OBSYC-DOWNLOAD-TABLE:START -->',
    '### 下载指引',
    '',
    '| 系统 | 下载 | 说明 |',
    '| --- | --- | --- |',
    '| Windows | [![Setup x64](https://img.shields.io/badge/Setup-x64-1f6feb)](https://example.invalid/setup.exe) | 推荐安装包 |',
    '<!-- OBSYC-DOWNLOAD-TABLE:END -->',
    '',
    '### ✨ 新功能',
    '- 新增自动更新日志过滤',
  ].join('\n');

  it('strips marked download guidance while preserving changelog body (LF and CRLF)', () => {
    expect(stripReleaseDownloadSection(markedNote)).toBe('### ✨ 新功能\n- 新增自动更新日志过滤');
    expect(stripReleaseDownloadSection(markedNote.replace(/\n/g, '\r\n'))).toBe('### ✨ 新功能\r\n- 新增自动更新日志过滤');
    expect(stripReleaseDownloadSection('### ✨ 新功能\n- plain')).toBe('### ✨ 新功能\n- plain');
    expect(stripReleaseDownloadSection('')).toBe('');
    expect(stripReleaseDownloadSection(null)).toBe('');
  });

  it('sanitizes persisted update completion and pending update notes', async () => {
    vi.mocked(exists).mockReset().mockResolvedValue(true);
    saveUpdateCompleteInfo({ previousVersion: '0.3.0-beta.3', newVersion: '0.3.0-beta.4', releaseNote: markedNote, timestamp: 1 });
    expect(peekUpdateCompleteInfo()?.releaseNote).toBe('### ✨ 新功能\n- 新增自动更新日志过滤');

    const resolved = resolveUpdateCompletion(
      '0.3.0-beta.4',
      '0.3.0-beta.3',
      { previousVersion: '0.3.0-beta.3', newVersion: '0.3.0-beta.4', releaseNote: markedNote, timestamp: 1 },
      '',
      false,
    );
    expect(resolved?.releaseNote).toBe('### ✨ 新功能\n- 新增自动更新日志过滤');

    savePendingUpdateInfo({
      versionName: 'v0.3.0-beta.4',
      channel: 'beta',
      releaseNote: markedNote,
      downloadSavePath: 'beta.zip',
      timestamp: 1,
    });
    const pending = await getPendingUpdateInfo('v0.3.0-beta.3', 'beta');
    expect(pending?.releaseNote).toBe('### ✨ 新功能\n- 新增自动更新日志过滤');
  });

  it('falls back to fallbackReleaseNote when GitHub body only contains the download table', async () => {
    const onlyTable = [
      '<!-- OBSYC-DOWNLOAD-TABLE:START -->',
      '### 下载指引',
      '| 系统 | 下载 | 说明 |',
      '| --- | --- | --- |',
      '| Windows | [![Portable x64](https://img.shields.io/badge/Portable-x64-56b4d3)](https://example.invalid/win.zip) | 便携包 |',
      '',
      '<!-- OBSYC-DOWNLOAD-TABLE:END -->',
    ].join('\n');
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'check_mirrorchyan_update') {
        return {
          code: 7001,
          msg: 'CDK expired',
          data: {
            version_name: 'v0.3.0-beta.4',
            release_note: `${onlyTable}\n\n### ✨ 新功能\n- 来自 Mirror酱 的更新说明`,
          },
        };
      }
      if (cmd === 'get_github_releases') {
        return [{
          tag_name: 'v0.3.0-beta.4',
          prerelease: true,
          draft: false,
          body: onlyTable,
          assets: [{
            name: 'Obsyc-v0.3.0-beta.4-win-x86_64.zip',
            size: 1024,
            browser_download_url: 'https://example.invalid/Obsyc-v0.3.0-beta.4-win-x86_64.zip',
          }],
        }];
      }
      return undefined;
    });

    const result = await checkAndPrepareDownload({
      resourceId: 'Obsyc',
      currentVersion: '0.3.0-beta.3',
      channel: 'beta',
      githubUrl: 'https://github.com/Ycituss/Obsyc',
    });
    expect(result?.hasUpdate).toBe(true);
    expect(result?.releaseNote).toBe('### ✨ 新功能\n- 来自 Mirror酱 的更新说明');
  });
});
