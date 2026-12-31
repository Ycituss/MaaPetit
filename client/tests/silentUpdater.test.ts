import i18n from '@/i18n';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createElement, type ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const fixture = vi.hoisted(() => ({
  state: {} as Record<string, any>,
  busy: false,
  assistEnabled: false,
  external: false,
  dailyReserved: false,
  desktop: true,
  invoke: vi.fn(),
  install: vi.fn(),
  restart: vi.fn(),
  save: vi.fn(),
  clear: vi.fn(),
  warning: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
  suspend: vi.fn(),
  resume: vi.fn(),
  download: vi.fn(),
  cancel: vi.fn(),
  check: vi.fn(),
  platformCanInstall: true,
  FallbackUpdateError: class extends Error {
    fallbackDir: string;

    constructor(message: string, fallbackDir: string) {
      super(message);
      this.fallbackDir = fallbackDir;
    }
  },
}));

vi.mock('@tauri-apps/api/core', () => ({ invoke: fixture.invoke }));
vi.mock('@/stores/appStore', () => ({
  useAppStore: Object.assign(
    (select?: (state: any) => unknown) => select ? select(fixture.state) : fixture.state,
    { getState: () => fixture.state },
  ),
}));
vi.mock('@/utils/paths', () => ({
  isTauri: () => fixture.desktop,
  detectPlatform: () => fixture.state.backendOS ?? (fixture.platformCanInstall ? 'windows' : 'linux'),
  isLinuxOS: () => !fixture.platformCanInstall,
  isWindowsOS: () => fixture.platformCanInstall,
  isWaylandSession: () => !fixture.platformCanInstall,
}));
vi.mock('@/services/explorationService', () => ({
  explorationOwnsWindow: () => fixture.busy,
  explorationEnabled: () => fixture.assistEnabled,
  dailyWindowReserved: () => fixture.dailyReserved,
  suspendExplorationForUpdate: fixture.suspend,
  resumeExplorationAfterUpdate: fixture.resume,
}));
vi.mock('sonner', () => ({ toast: { warning: fixture.warning, error: fixture.error, info: fixture.info } }));
vi.mock('@/utils/logger', () => ({
  loggers: { app: { info: vi.fn(), warn: vi.fn(), error: vi.fn() } },
}));
vi.mock('@/stores/configFile', () => ({ backupConfigBeforeUpdate: vi.fn() }));
vi.mock('@/services/proxyService', () => ({ proxySettingsForUpdateDownload: () => undefined }));
vi.mock('@/services/updateService', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/services/updateService')>();
  return {
    installUpdate: fixture.install,
    restartApp: fixture.restart,
    saveUpdateCompleteInfo: fixture.save,
    clearPendingUpdateInfo: fixture.clear,
    cancelDownload: fixture.cancel,
    downloadUpdate: fixture.download,
    getUpdateSavePath: async () => 'cache/update.zip',
    savePendingUpdateInfo: vi.fn(),
    isExecutableInstaller: (filePath: string) => fixture.external || actual.isExecutableInstaller(filePath),
    isDebugVersion: () => false,
    isActionableGitHubError: actual.isActionableGitHubError,
    MIRRORCHYAN_ERROR_CODES: actual.MIRRORCHYAN_ERROR_CODES,
    FallbackUpdateError: fixture.FallbackUpdateError,
    checkAndPrepareDownload: fixture.check,
    platformHasInstallableUpdate: () => fixture.platformCanInstall,
  };
});
vi.mock('../src/components/ui/Modal', () => ({
  ModalPortal: ({ children }: { children: ReactNode }) => children,
  // DialogFrame 依赖这个 hook；Settings 分区渲染了指南弹窗，缺了它会直接抛错。
  useModalFocusTrap: () => () => true,
}));

import {
  applyUpdateAndRestart,
  checkForSilentUpdate,
  checkForUpdateNow,
  retryUpdateDownload,
  switchUpdateChannel,
  retryUpdateWithCdk,
  hasActionableUpdateAttention,
  scheduleAutoUpdateChecks,
  setAutoTaskLaunchPending,
  clearMacInstallFailure, installMacUpdate, startUpdateDownload,
  tryAutoInstallUpdate,
  updateStatusTranslationKey,
} from '../src/services/silentUpdater';
import {
  handleUpdateIndicatorAction,
  TopBarUpdateIndicator,
  updateIndicatorState,
} from '../src/components/TopBarUpdateIndicator';
import { UpdatePanel } from '../src/components/UpdatePanel';
import { InstallErrorAlert } from '../src/components/UpdateInfoCard';
import { UpdateSection } from '../src/features/settings/UpdateSection';
import type { UpdateInfo } from '../src/stores/types';
import zhCN from '../src/i18n/locales/zh-CN';
import zhTW from '../src/i18n/locales/zh-TW';
import enUS from '../src/i18n/locales/en-US';
import jaJP from '../src/i18n/locales/ja-JP';
import koKR from '../src/i18n/locales/ko-KR';

beforeEach(() => {
  vi.clearAllMocks();
  fixture.busy = false;
  fixture.assistEnabled = false;
  fixture.external = false;
  fixture.dailyReserved = false;
  fixture.desktop = true;
  // 暂停常驻辅助成功后窗口就不再被它占用，用来复现真实的「暂停 → 安装」流程。
  fixture.suspend.mockImplementation(async () => {
    fixture.busy = false;
    return true;
  });
  fixture.resume.mockImplementation(() => {
    fixture.busy = true;
  });
  fixture.invoke.mockImplementation(async (cmd: string) => (cmd === 'begin_update_install' ? true : undefined));
  fixture.state = {
    downloadStatus: 'completed',
    installStatus: 'idle',
    downloadSavePath: 'cache/update.zip',
    downloadProgress: null,
    downloadError: null,
    installError: null,
    installFallbackDir: null,
    updateCheckLoading: false,
    basePath: 'C:/Obsyc',
    instances: [],
    projectInterface: { name: 'Obsyc', version: '0.2.1' },
    mirrorChyanSettings: { autoUpdate: true, channel: 'stable' },
    setMirrorChyanChannel: (channel: string) => { fixture.state.mirrorChyanSettings = { channel }; },
    proxySettings: {},
    updateInfo: {
      hasUpdate: true,
      versionName: '0.2.2',
      releaseNote: 'notes',
      downloadUrl: 'https://example.invalid/update.zip',
    },
    setInstallStatus: (value: string) => { fixture.state.installStatus = value; },
    setDownloadStatus: (value: string) => { fixture.state.downloadStatus = value; },
    setInstallError: (value: string | null) => { fixture.state.installError = value; },
    setInstallFallbackDir: (value: string | null) => { fixture.state.installFallbackDir = value; },
    setUpdateCheckLoading: (value: boolean) => { fixture.state.updateCheckLoading = value; },
    setUpdateInfo: (value: unknown) => { fixture.state.updateInfo = value; },
    setShowUpdateDialog: vi.fn(),
    setDownloadError: vi.fn(),
    setDownloadSavePath: vi.fn((value: string | null) => {
      fixture.state = { ...fixture.state, downloadSavePath: value };
    }),
    setDownloadProgress: vi.fn(),
    resetDownloadState: vi.fn(() => {
      fixture.state = { ...fixture.state, downloadStatus: 'idle', downloadSavePath: null };
    }),
    setSettingsTargetSection: vi.fn(),
    setCurrentPage: vi.fn(),
  };
  // 默认按「当前平台有可安装包」跑原有场景；Linux 相关的用例会自己翻转这个开关。
  fixture.platformCanInstall = true;
  vi.stubGlobal('navigator', { userAgent: 'Windows NT 10.0' });
  fixture.install.mockResolvedValue(true);
  fixture.restart.mockResolvedValue(undefined);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe('FQ-89-01 consistent update attention across surfaces', () => {
  const scenarios: {
    name: string;
    info: UpdateInfo;
    attention: boolean;
    reason?: string;
  }[] = [
    {
      name: 'up-to-date MirrorChyan result with an unreachable GitHub fallback',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'network', message: 'fixture GitHub network failure' },
      },
      attention: false,
    },
    {
      name: 'GitHub rate limit',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'rate_limited', message: 'fixture raw rate limit' },
      },
      attention: true,
      reason: i18n.t('mirrorChyan.githubRateLimited'),
    },
    {
      name: 'invalid GitHub credentials',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'unauthorized', message: 'fixture raw authentication failure' },
      },
      attention: true,
      reason: i18n.t('mirrorChyan.githubTokenInvalid'),
    },
    {
      name: 'an available update without a download URL and unreachable GitHub fallback',
      info: {
        hasUpdate: true,
        versionName: '0.2.2',
        releaseNote: '',
        githubError: { code: 'network', message: 'fixture GitHub network failure' },
      },
      attention: true,
      reason: i18n.t('mirrorChyan.noDownloadUrl'),
    },
  ];

  it.each(scenarios)('$name', ({ info, attention, reason }) => {
    vi.stubEnv('DEV', false);
    fixture.state.downloadStatus = 'idle';
    fixture.state.updateInfo = info;
    fixture.state.projectInterface = {
      name: 'Obsyc',
      version: '0.2.1',
      mirrorchyan_rid: 'fixture-project',
      github: 'https://github.com/example/fixture',
    };
    fixture.state.language = 'zh-CN';
    fixture.state.interfaceTranslations = { 'zh-CN': {} };

    const indicator = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));
    const settings = renderToStaticMarkup(createElement(UpdateSection));

    expect(hasActionableUpdateAttention(info)).toBe(attention);
    expect(updateIndicatorState('idle', 'idle', info)).toBe(attention ? 'attention' : 'hidden');
    expect(updateStatusTranslationKey('idle', 'idle', info)).toBe(
      attention ? 'silentUpdate.attention' : 'silentUpdate.listening',
    );
    if (attention) {
      expect(indicator).toContain('data-update-state="attention"');
      for (const html of [panel, settings]) {
        expect(html).toContain(i18n.t('silentUpdate.attention'));
        expect(html).toContain(reason);
        expect(html).not.toContain(i18n.t('mirrorChyan.upToDate'));
      }
    } else {
      expect(indicator).toBe('');
      expect(panel).toBe('');
      expect(settings).toContain(i18n.t('silentUpdate.listening'));
      expect(settings).toContain(i18n.t('mirrorChyan.upToDate', { version: info.versionName }));
      expect(settings).not.toContain(i18n.t('silentUpdate.attention'));
    }
    expect(panel).not.toContain(info.githubError!.message);
    expect(settings).not.toContain(info.githubError!.message);
    expect(fixture.check).not.toHaveBeenCalled();
    expect(fixture.download).not.toHaveBeenCalled();
  });
});

describe('Linux has no installable update package', () => {
  beforeEach(() => {
    // 模拟 Linux：GitHub release 无 linux 资产、Mirror酱对 os=linux 返回 8001。
    fixture.platformCanInstall = false;
  });

  const linuxInfo: UpdateInfo = {
    hasUpdate: true,
    versionName: '0.2.7',
    releaseNote: '',
    // 实测：Mirror酱对 os=linux 直接返回 code 8001；GitHub release 里也没有 linux 资产。
    errorCode: 8001,
    errorMessage: 'resource not found',
  };

  it('does not raise attention for “no package for this platform”', () => {
    // 这正是修复的判据：Linux 上「该平台无资源」是常态，不该在状态栏亮黄标。
    expect(hasActionableUpdateAttention(linuxInfo)).toBe(false);
    expect(updateIndicatorState('idle', 'idle', linuxInfo)).toBe('hidden');
  });

  it('still raises attention for GitHub auth problems on Linux', () => {
    // 只有平台自身的原因被吞掉；可操作的凭据问题仍要提示。
    expect(
      hasActionableUpdateAttention({
        hasUpdate: false,
        versionName: '0.2.6',
        releaseNote: '',
        githubError: { code: 'unauthorized', message: 'fixture auth failure' },
      }),
    ).toBe(true);
  });

  it('keeps the original semantics on platforms that ship packages', () => {
    // 同一份「有更新但没有下载链接」在 Windows 上仍然需要提示 ——
    // 说明上面那条的差异确实来自平台判断，而不是断言写宽了。
    const windowsInfo: UpdateInfo = { hasUpdate: true, versionName: '0.2.7', releaseNote: '' };
    try {
      fixture.platformCanInstall = true;
      expect(hasActionableUpdateAttention(windowsInfo)).toBe(true);
      expect(hasActionableUpdateAttention(linuxInfo)).toBe(true);
    } finally {
      fixture.platformCanInstall = false;
    }
    expect(hasActionableUpdateAttention(windowsInfo)).toBe(false);
  });
});

describe('mandatory auto-update and idle install controller', () => {
  it.each(['task', 'dailyWindow'])('refuses to interrupt %s', async kind => {
    fixture.state.instances = kind === 'task' ? [{ isRunning: true }] : [];
    fixture.dailyReserved = kind === 'dailyWindow';

    await applyUpdateAndRestart();

    expect(fixture.suspend).not.toHaveBeenCalled();
    expect(fixture.warning).toHaveBeenCalledOnce();
    expect(fixture.install).not.toHaveBeenCalled();

    fixture.warning.mockClear();
    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).not.toHaveBeenCalled();
  });

  it('pre-empts the resident assist for a manual install instead of refusing', async () => {
    // 用户点了「安装」而只有常驻辅助在跑：不该再弹「请先关闭」把请求挡回去。
    fixture.busy = true;

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('pre-empts the resident assist for the automatic install as well', async () => {
    fixture.busy = true;

    await expect(tryAutoInstallUpdate()).resolves.toBe(true);

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).toHaveBeenCalledOnce();
  });

  it('pre-empts the assist while it is only enabled (starting / waiting)', async () => {
    // 还没置 needsStop：轮询随时会拉起任务，仍要先暂停再抢安装锁。
    fixture.assistEnabled = true;

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.install).toHaveBeenCalledOnce();
  });

  it('does not re-enter the install when pausing the assist notifies subscribers', async () => {
    // 暂停会同步触发 store 订阅 → App 立刻再调一次 tryAutoInstallUpdate()，必须被 applying 挡住。
    fixture.busy = true;
    fixture.suspend.mockImplementationOnce(async () => {
      fixture.busy = false;
      void tryAutoInstallUpdate();
      return true;
    });

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.invoke.mock.calls.filter(([cmd]) => cmd === 'begin_update_install')).toHaveLength(1);
    expect(fixture.install).toHaveBeenCalledOnce();
    // 第二次调用提前返回，绝不能把安装中途的辅助恢复回去。
    expect(fixture.resume).not.toHaveBeenCalled();
  });

  it('retries begin_update_install only while a suspended task settles', async () => {
    fixture.busy = true;
    fixture.invoke.mockImplementation(async (cmd: string) => (cmd === 'begin_update_install' ? false : undefined));

    await expect(applyUpdateAndRestart()).resolves.toBe(false);

    const beginCalls = () => fixture.invoke.mock.calls.filter(([cmd]) => cmd === 'begin_update_install');
    expect(beginCalls()).toHaveLength(3);

    fixture.invoke.mockClear();
    fixture.suspend.mockClear();
    fixture.busy = false;
    await expect(applyUpdateAndRestart()).resolves.toBe(false);
    expect(beginCalls()).toHaveLength(1);
  });

  it('hands the window back when the install fails', async () => {
    fixture.busy = true;
    fixture.install.mockResolvedValueOnce(false);

    await expect(applyUpdateAndRestart()).resolves.toBe(false);

    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('hands the window back when an external installer takes over', async () => {
    fixture.busy = true;
    fixture.external = true;

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      requireVersionCheck: true,
    }));
    expect(fixture.info).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(fixture.state.resetDownloadState).toHaveBeenCalledOnce();
    expect(fixture.state.installStatus).toBe('idle');
    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('treats an incremental archive falling back to an exe via store update as an external installer', async () => {
    fixture.busy = true;
    fixture.state.downloadSavePath = 'cache/Obsyc-v0.2.2-from-v0.2.1.patch.zip';
    fixture.state.updateInfo = {
      ...fixture.state.updateInfo,
      updateType: 'incremental',
    };
    fixture.install.mockImplementationOnce(async () => {
      // Simulate real Zustand immutable update from updateService fallback
      fixture.state.setDownloadSavePath('cache/Obsyc-v0.2.2-win-x86_64-setup.exe');
      return true;
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      previousVersion: '0.2.1',
      newVersion: '0.2.2',
      requireVersionCheck: true,
    }));
    expect(fixture.info).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(fixture.state.resetDownloadState).toHaveBeenCalledOnce();
    expect(fixture.state.downloadStatus).toBe('idle');
    expect(fixture.state.downloadSavePath).toBeNull();
    expect(fixture.state.installStatus).toBe('idle');
    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('treats an incremental archive falling back to an exe via onInstalledPath as an external installer', async () => {
    fixture.busy = true;
    fixture.state.downloadSavePath = 'cache/Obsyc-v0.2.2-from-v0.2.1.patch.zip';
    fixture.install.mockImplementationOnce(async (opts: { onInstalledPath?: (p: string) => void }) => {
      opts.onInstalledPath?.('cache/Obsyc-v0.2.2-win-x86_64-setup.exe');
      return true;
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      requireVersionCheck: true,
    }));
    expect(fixture.info).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(fixture.state.resetDownloadState).toHaveBeenCalledOnce();
    expect(fixture.state.installStatus).toBe('idle');
    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('keeps archive install restarting with requireVersionCheck=false when no exe fallback occurs', async () => {
    fixture.state.downloadSavePath = 'cache/Obsyc-v0.2.2-win-x86_64.zip';
    fixture.install.mockImplementationOnce(async (opts: { onInstalledPath?: (p: string) => void }) => {
      opts.onInstalledPath?.('cache/Obsyc-v0.2.2-win-x86_64.zip');
      return true;
    });

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      requireVersionCheck: false,
    }));
    expect(fixture.info).not.toHaveBeenCalled();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('treats direct exe install as an external installer without restarting', async () => {
    fixture.busy = true;
    fixture.state.downloadSavePath = 'cache/Obsyc-v0.2.2-win-x86_64-setup.exe';

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      requireVersionCheck: true,
    }));
    expect(fixture.info).toHaveBeenCalledWith(i18n.t('mirrorChyan.installerOpened'));
    expect(fixture.state.resetDownloadState).toHaveBeenCalledOnce();
    expect(fixture.state.installStatus).toBe('idle');
    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('serializes duplicate install triggers and restarts with afterUpdate guard', async () => {
    expect(fixture.install).not.toHaveBeenCalled();

    await Promise.all([applyUpdateAndRestart(), applyUpdateAndRestart()]);

    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      previousVersion: '0.2.1',
      newVersion: '0.2.2',
      releaseNote: 'notes',
    }));
    expect(fixture.clear).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
    expect(fixture.state.setShowUpdateDialog).not.toHaveBeenCalledWith(true);
  });

  it('reports install failure without restarting, skips auto-retry loop, and allows manual retry', async () => {
    fixture.install.mockRejectedValueOnce(new Error('fallback directory C:/new-version'));

    await applyUpdateAndRestart();

    expect(fixture.error).toHaveBeenCalledWith('fallback directory C:/new-version');
    expect(fixture.state.installStatus).toBe('failed');
    expect(fixture.restart).not.toHaveBeenCalled();

    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    expect(fixture.install).toHaveBeenCalledTimes(1);

    await applyUpdateAndRestart();
    expect(fixture.restart).toHaveBeenCalledOnce();
  });

  it('auto-installs and restarts immediately after download completes when idle', async () => {
    fixture.state.downloadStatus = 'idle';
    fixture.download.mockResolvedValue({ success: true, actualSavePath: 'cache/update.zip' });

    await startUpdateDownload();
    await vi.waitFor(() => expect(fixture.restart).toHaveBeenCalledOnce());

    expect(fixture.state.downloadStatus).toBe('completed');
    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('defers auto-install while a task is running, then installs once idle', async () => {
    fixture.state.downloadStatus = 'idle';
    fixture.state.instances = [{ isRunning: true }];
    fixture.download.mockResolvedValue({ success: true, actualSavePath: 'cache/update.zip' });

    await startUpdateDownload();

    expect(fixture.state.downloadStatus).toBe('completed');
    expect(fixture.install).not.toHaveBeenCalled();
    expect(fixture.warning).not.toHaveBeenCalled();

    fixture.state.instances = [];
    await expect(tryAutoInstallUpdate()).resolves.toBe(true);
    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('defers auto-install while autostart launch is pending, then triggers when settled', async () => {
    setAutoTaskLaunchPending(true);
    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    expect(fixture.install).not.toHaveBeenCalled();

    setAutoTaskLaunchPending(false);
    await vi.waitFor(() => expect(fixture.restart).toHaveBeenCalledOnce());
  });
});

describe('indicator states and exclusive placement', () => {
  it('renders a download ring and then the ready arrow without an automatic panel', () => {
    fixture.state.downloadStatus = 'downloading';
    fixture.state.downloadProgress = { totalSize: 100, progress: 42 };
    const ring = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));

    expect(ring).toContain('stroke-dashoffset');
    expect(ring).toContain('data-update-state="downloading"');
    expect(ring).not.toContain('role="dialog"');

    fixture.state.downloadStatus = 'completed';
    const ready = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));
    expect(ready).toContain('arrow-down-to-line');
    expect(ready).toContain('w-7 h-7 mx-0.5');
    expect(ready).toContain('focus-visible:outline-offset-[-2px]');
    expect(ready).toContain('style="outline-offset:-2px"');
    expect(ready).toContain('bg-accent/15 ring-1 ring-accent/30');
    expect(renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'tabbar' }))).toBe('');

    fixture.desktop = false;
    const fallback = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'tabbar' }));
    expect(fallback).toContain('data-testid="topbar-update"');
    expect(fallback).toContain('w-8 h-8');
    expect(updateIndicatorState('idle', 'idle')).toBe('hidden');
    expect(updateIndicatorState('completed', 'installing')).toBe('applying');
  });

  it('shows a visible attention state for blocked checks and missing download links', () => {
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('attention');
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
      errorCode: 1001,
    })).toBe('attention');
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: false,
      versionName: '',
      releaseNote: '',
      githubError: { code: 'rate_limited', message: 'rate' },
    })).toBe('attention');
    expect(updateIndicatorState('failed', 'failed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('failed');
  });

  it('opens recovery for errors and applies only from the ready state', () => {
    const openPanel = vi.fn();
    const apply = vi.fn();

    handleUpdateIndicatorAction('failed', openPanel, apply);
    expect(openPanel).toHaveBeenCalledOnce();
    expect(apply).not.toHaveBeenCalled();

    handleUpdateIndicatorAction('attention', openPanel, apply);
    expect(openPanel).toHaveBeenCalledTimes(2);
    expect(apply).not.toHaveBeenCalled();

    handleUpdateIndicatorAction('ready', openPanel, apply);
    expect(apply).toHaveBeenCalledOnce();
    expect(openPanel).toHaveBeenCalledTimes(2);
  });
});

describe('persistent installation recovery state', () => {
  it.each(['idle', 'installing', 'failed'])('does not request a URL for a restored package (%s)', status => {
    vi.stubEnv('DEV', false);
    fixture.state.projectInterface.mirrorchyan_rid = 'fixture-project';
    fixture.state.language = 'zh-CN';
    fixture.state.interfaceTranslations = { 'zh-CN': {} };
    fixture.state.updateInfo = { hasUpdate: true, versionName: '0.2.2', releaseNote: '' };
    fixture.state.installStatus = status;
    if (status === 'failed') {
      fixture.state.installError = 'Cannot replace files';
      fixture.state.installFallbackDir = 'cache/old/0.2.2';
    }

    const settings = renderToStaticMarkup(createElement(UpdateSection));
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null }, onClose: vi.fn(),
    }));
    for (const html of [settings, panel]) {
      expect(html).not.toContain(i18n.t('mirrorChyan.noDownloadUrl'));
      expect(html).not.toContain(i18n.t('silentUpdate.attention'));
      if (status === 'failed') {
        expect(html).toContain(fixture.state.installFallbackDir);
        expect(html).toContain(i18n.t('silentUpdate.redownload'));
      }
    }
    expect(settings.includes(i18n.t('mirrorChyan.installNow'))).toBe(status === 'idle');
    expect(settings.includes(i18n.t('mirrorChyan.downloadComplete'))).toBe(status === 'idle');
  });

  it('refreshes a missing URL once and preserves the fallback until the download starts', async () => {
    vi.stubEnv('DEV', false);
    fixture.state.projectInterface.mirrorchyan_rid = 'fixture-project';
    fixture.state.updateInfo.downloadUrl = undefined;
    const dir = 'cache/old/0.2.2';
    fixture.install.mockRejectedValueOnce(new fixture.FallbackUpdateError('Cannot replace files', dir));
    await applyUpdateAndRestart();

    fixture.check.mockResolvedValueOnce(null);
    await retryUpdateDownload();
    expect(fixture.download).not.toHaveBeenCalled();
    expect(fixture.state.installFallbackDir).toBe(dir);
    expect(fixture.state.installError).toBe('Cannot replace files');

    fixture.state.instances = [{ isRunning: true }];
    const url = 'https://example.invalid/new.zip';
    const query = Promise.withResolvers<UpdateInfo>();
    fixture.check.mockReturnValueOnce(query.promise);
    fixture.download.mockResolvedValueOnce({ success: true, actualSavePath: 'cache/new.zip' });
    const retry = retryUpdateDownload();
    await retryUpdateDownload();
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null }, onClose: vi.fn(),
    }));
    expect(panel).toContain('aria-busy="true"');
    expect(panel).toContain(dir);
    query.resolve({ hasUpdate: true, versionName: '0.2.3', releaseNote: '', downloadUrl: url });
    await retry;
    expect(fixture.check).toHaveBeenCalledTimes(2);
    expect(fixture.check).toHaveBeenLastCalledWith(expect.objectContaining({ channel: 'stable' }));
    expect(fixture.download).toHaveBeenCalledOnce();
    expect(fixture.download).toHaveBeenCalledWith(expect.objectContaining({ url }));
    expect(fixture.state.installFallbackDir).toBeNull();
    expect(fixture.state.downloadStatus).toBe('completed');
  });

  it('stores a fallback directory and clears it when another download starts', async () => {
    const fallbackDir = 'C:/Obsyc/v0.2.2';
    fixture.install.mockRejectedValueOnce(new fixture.FallbackUpdateError(
      `Fallback files are in ${fallbackDir}`,
      fallbackDir,
    ));

    await applyUpdateAndRestart();

    expect(fixture.state.installStatus).toBe('failed');
    expect(fixture.state.installError).toBe(`Fallback files are in ${fallbackDir}`);
    expect(fixture.state.installFallbackDir).toBe(fallbackDir);

    fixture.download.mockResolvedValueOnce({ success: true, actualSavePath: 'cache/new.zip' });
    await retryUpdateDownload();
    expect(fixture.check).not.toHaveBeenCalled();
    expect(fixture.download).toHaveBeenCalledOnce();
    expect(fixture.state.installFallbackDir).toBeNull();
  });

  it('prioritizes install failure in the settings status and exposes attention', () => {
    expect(updateStatusTranslationKey('failed', 'completed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.installFailed');
    expect(updateStatusTranslationKey('idle', 'completed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.ready');
    expect(updateStatusTranslationKey('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.attention');
  });

  it('renders fallback path and actions in the error alert and update panel', () => {
    const fallbackDir = 'C:/Users/player/AppData/Local/Obsyc/cache/old/v0.2.2';
    const props = {
      error: 'The patch could not be applied.',
      fallbackDir,
      onRedownload: vi.fn(),
    };
    fixture.state.installStatus = 'failed';
    fixture.state.installError = props.error;
    fixture.state.installFallbackDir = fallbackDir;

    const alert = renderToStaticMarkup(createElement(InstallErrorAlert, props));
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    for (const html of [alert, panel]) {
      expect(html).toContain(props.error);
      expect(html).toContain(fallbackDir);
      expect(html).toContain(i18n.t('silentUpdate.openDirectory'));
      expect(html).toContain(i18n.t('silentUpdate.copyPath'));
      expect(html).toContain(i18n.t('silentUpdate.redownload'));
    }
  });

  it('hides the directory action on WebUI while keeping the path copy action', () => {
    fixture.desktop = false;
    const alert = renderToStaticMarkup(createElement(InstallErrorAlert, {
      error: 'The patch could not be applied.',
      fallbackDir: 'C:/Obsyc/cache/old/v0.2.2',
      onRedownload: vi.fn(),
    }));

    expect(alert).not.toContain(i18n.t('silentUpdate.openDirectory'));
    expect(alert).toContain(i18n.t('silentUpdate.copyPath'));
  });

  it.each([
    [-7, 'mirrorChyan.errors.negative', {}],
    [9999, 'mirrorChyan.errors.unknown', { code: 9999, message: 'fixture detail' }],
  ])('maps update error code %s to a localized reason', (errorCode, key, params) => {
    fixture.state.updateInfo = {
      hasUpdate: false,
      versionName: '',
      releaseNote: '',
      errorCode,
      errorMessage: 'fixture detail',
    };
    fixture.state.downloadStatus = 'idle';

    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    expect(panel).toContain(i18n.t(key, params));
  });

  it('shows one download error and keeps the settings shortcut in a non-attention panel', () => {
    const downloadError = 'fixture download failed';
    fixture.state.downloadStatus = 'failed';
    fixture.state.downloadError = downloadError;

    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    expect(panel.split(downloadError)).toHaveLength(2);
    expect(panel).toContain(i18n.t('silentUpdate.settings'));
  });

  it('shows the shared install alert from both recovery surfaces', async () => {
    const fs = await import('node:fs');
    const root = new URL('../src/', import.meta.url);
    const settings = fs.readFileSync(new URL('features/settings/UpdateSection.tsx', root), 'utf8');

    expect(settings).toMatch(/installStatus === 'failed' && installError && \([\s\S]*?<InstallErrorAlert\s+error=\{installError\}\s+fallbackDir=\{installFallbackDir\}/);
  });

  it('keeps recovery and attention copy in sync across all five locales', () => {
    const locales = [zhCN, zhTW, enUS, jaJP, koKR];
    const requiredKeys = [
      'attention',
      'installComplete',
      'installFailed',
      'openDirectory',
      'openPathFailed',
      'copyPath',
      'pathCopied',
      'copyPathFailed',
      'redownload',
      'retryInstall',
      'recheck',
      'settings',
    ];

    for (const locale of locales) {
      for (const key of requiredKeys) {
        expect(locale.silentUpdate).toHaveProperty(key);
      }
      expect(Object.keys(locale.silentUpdate).filter(key => requiredKeys.includes(key))).toEqual(requiredKeys);
    }
  });

  it('always checks and downloads regardless of legacy autoUpdate=false config', async () => {
    vi.stubEnv('DEV', false);
    const result = {
      hasUpdate: true,
      versionName: '0.2.2',
      releaseNote: 'notes',
      downloadUrl: 'https://example.invalid/update.zip',
      filename: 'update.zip',
    };
    fixture.check.mockResolvedValue(result);
    fixture.download.mockResolvedValue({ success: true, actualSavePath: 'cache/update.zip' });
    fixture.state.instances = [{ isRunning: true }];
    fixture.state.mirrorChyanSettings = { autoUpdate: false, channel: 'stable' };
    fixture.state.projectInterface.github = 'architect9331/Obsyc';
    fixture.state.downloadStatus = 'idle';

    await checkForSilentUpdate(true);

    expect(fixture.check).toHaveBeenCalledOnce();
    expect(fixture.state.updateInfo).toEqual(result);
    expect(fixture.download).toHaveBeenCalledOnce();
  });

  it('omits any opt-out auto-update switch from settings and relies on channel switching', () => {
    vi.stubEnv('DEV', false);
    fixture.state.downloadStatus = 'idle';
    fixture.state.updateInfo = null;
    fixture.state.projectInterface = {
      name: 'Obsyc',
      version: '0.2.1',
      mirrorchyan_rid: 'fixture-project',
      github: 'https://github.com/example/fixture',
    };
    fixture.state.language = 'zh-CN';
    fixture.state.interfaceTranslations = { 'zh-CN': {} };

    const settings = renderToStaticMarkup(createElement(UpdateSection));
    expect(settings).toContain(i18n.t('mirrorChyan.channelStable'));
    expect(settings).toContain(i18n.t('mirrorChyan.channelBeta'));
    expect(settings).not.toContain(`aria-label="${i18n.t('silentUpdate.autoUpdate')}"`);
  });
});

describe('update channel changes', () => {
  const available = {
    hasUpdate: true,
    versionName: '0.3.0-beta.3',
    downloadUrl: 'https://example.invalid/beta.zip',
    releaseNote: '',
  };
  beforeEach(() => {
    vi.stubEnv('DEV', false);
    fixture.state.projectInterface.mirrorchyan_rid = 'fixture-project';
    fixture.state.downloadStatus = 'idle';
    fixture.state.updateInfo = null;
    fixture.check.mockReset();
  });

  it('checks the new channel immediately and ignores a late result from the previous channel', async () => {
    fixture.state.mirrorChyanSettings.channel = 'beta';
    const beta = Promise.withResolvers<UpdateInfo>();
    const stable = { hasUpdate: false, versionName: '0.2.1', releaseNote: '' };
    fixture.check.mockImplementation(({ channel }) => channel === 'beta' ? beta.promise : stable);

    const previous = checkForSilentUpdate(true);
    await switchUpdateChannel('stable');
    beta.resolve(available);
    await previous;

    expect(fixture.state.updateInfo).toEqual(stable);
    expect(fixture.download).not.toHaveBeenCalled();
  });

  it('does not revive an older check on switching back or dismiss the current loading state', async () => {
    const first = Promise.withResolvers<UpdateInfo>();
    const latest = Promise.withResolvers<UpdateInfo>();
    const failed = vi.fn();
    fixture.check.mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce(null)
      .mockReturnValueOnce(latest.promise);

    const initial = checkForUpdateNow(failed);
    await switchUpdateChannel('beta');
    const current = switchUpdateChannel('stable');
    first.reject(new Error('stale failure'));
    await initial;
    expect(failed).not.toHaveBeenCalled();
    expect(fixture.state.updateCheckLoading).toBe(true);
    latest.resolve({ hasUpdate: false, versionName: '0.2.1', releaseNote: '' });
    await current;
    expect(fixture.state.updateCheckLoading).toBe(false);
    expect(fixture.state.updateInfo.versionName).toBe('0.2.1');
  });

  it('coalesces switches during cancellation and checks only the last channel', async () => {
    fixture.state.downloadStatus = 'downloading';
    const cancelled = Promise.withResolvers<boolean>();
    fixture.cancel.mockReturnValueOnce(cancelled.promise);
    fixture.check.mockResolvedValueOnce({ hasUpdate: false, versionName: '0.2.1', releaseNote: '' });
    const first = switchUpdateChannel('beta');
    const last = switchUpdateChannel('stable');
    expect(fixture.check).not.toHaveBeenCalled();
    cancelled.resolve(true);
    await Promise.all([first, last]);
    expect(fixture.check).toHaveBeenCalledOnce();
    expect(fixture.check).toHaveBeenCalledWith(expect.objectContaining({ channel: 'stable' }));
    expect(fixture.state.downloadStatus).toBe('idle');
  });

  it('keeps a pending CDK lookup from starting an old download after a channel change', async () => {
    fixture.state.downloadStatus = 'failed';
    const cdk = Promise.withResolvers<UpdateInfo>();
    fixture.check.mockReturnValueOnce(cdk.promise).mockResolvedValueOnce(null);
    const retry = retryUpdateWithCdk();
    await switchUpdateChannel('beta');
    cdk.resolve(available);
    await retry;
    expect(fixture.state.updateInfo).toBeNull();
    expect(fixture.download).not.toHaveBeenCalled();
  });

  it('still reports a current manual failure', async () => {
    const failed = vi.fn();
    fixture.check.mockResolvedValueOnce(null);
    await checkForUpdateNow(failed);
    expect(failed).toHaveBeenCalledOnce();
  });

  it('keeps the existing package and channel during installation', async () => {
    fixture.state.updateInfo = available;
    fixture.state.installStatus = 'installing';
    fixture.state.mirrorChyanSettings.channel = 'beta';
    await switchUpdateChannel('stable');
    expect(fixture.state.mirrorChyanSettings.channel).toBe('beta');
    expect(fixture.state.updateInfo).toBe(available);
    expect(fixture.clear).not.toHaveBeenCalled();
  });
});

describe('background scheduler', () => {
  it.each([15, 30, 60, 360])('waits for the configured %s-minute period on focus and visibility', async minutes => {
    vi.useFakeTimers();
    const start = 1_000_000;
    vi.setSystemTime(start);
    const target = Object.assign(new EventTarget(), { setInterval, clearInterval }) as unknown as Window;
    const visibility = Object.assign(new EventTarget(), { visibilityState: 'visible' }) as unknown as Document;
    const check = vi.fn(async () => {});
    const stop = scheduleAutoUpdateChecks(check, minutes, target, visibility);

    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(1);

    vi.setSystemTime(start + 60_000);
    target.dispatchEvent(new Event('focus'));
    visibility.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(1);

    vi.setSystemTime(start + minutes * 60_000 - 1);
    target.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(1);

    vi.setSystemTime(start + minutes * 60_000);
    visibility.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(2);

    target.dispatchEvent(new Event('online'));
    expect(check).toHaveBeenCalledTimes(2);
    vi.setSystemTime(start + minutes * 60_000 + 60_000);
    target.dispatchEvent(new Event('online'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(2);

    stop();
    vi.setSystemTime(start + minutes * 120_000);
    target.dispatchEvent(new Event('focus'));
    target.dispatchEvent(new Event('online'));
    visibility.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(2);
  });

  it('checks at startup and every six hours in the tray despite reconnects', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(1_000_000);
    const target = Object.assign(new EventTarget(), { setInterval, clearInterval }) as unknown as Window;
    const visibility = Object.assign(new EventTarget(), { visibilityState: 'hidden' }) as unknown as Document;
    const check = vi.fn(async () => {});
    const stop = scheduleAutoUpdateChecks(check, undefined, target, visibility);

    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(1);
    visibility.dispatchEvent(new Event('visibilitychange'));
    expect(check).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(30 * 60_000);
    target.dispatchEvent(new Event('online'));
    await vi.advanceTimersByTimeAsync(330 * 60_000 - 1);
    expect(check).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(check).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(6 * 60 * 60_000);
    expect(check).toHaveBeenCalledTimes(3);
    stop();
  });

  it('checks on an overdue reconnect and reschedules the next periodic check', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(1_000_000);
    const target = Object.assign(new EventTarget(), { setInterval, clearInterval }) as unknown as Window;
    const visibility = Object.assign(new EventTarget(), { visibilityState: 'visible' }) as unknown as Document;
    const check = vi.fn(async () => {});
    const stop = scheduleAutoUpdateChecks(check, 15, target, visibility);

    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(1);
    target.dispatchEvent(new Event('focus'));
    target.dispatchEvent(new Event('online'));
    expect(check).toHaveBeenCalledTimes(1);

    vi.setSystemTime(1_000_000 + 16 * 60_000);
    target.dispatchEvent(new Event('online'));
    await vi.advanceTimersByTimeAsync(0);
    expect(check).toHaveBeenCalledTimes(2);

    await vi.advanceTimersByTimeAsync(15 * 60_000);
    expect(check).toHaveBeenCalledTimes(3);
    stop();
    target.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(30 * 60_000);
    expect(check).toHaveBeenCalledTimes(3);
  });
});

it('keeps Mac failure actions consistent and prevents concurrent checks and installs', async () => {
  Object.assign(fixture.state, {
    backendOS: 'macos', downloadStatus: 'idle', installStatus: 'failed', installError: 'Mac failure',
    projectInterface: { github: 'https://github.com/example/fixture', version: '0.2.6' },
    updateInfo: { hasUpdate: true, versionName: 'v0.2.7' },
    language: 'zh-CN', interfaceTranslations: { 'zh-CN': {} },
  });
  fixture.platformCanInstall = false;
  const settings = renderToStaticMarkup(createElement(UpdateSection));
  const panel = renderToStaticMarkup(createElement(UpdatePanel, { anchorRef: { current: null }, onClose: vi.fn() }));
  for (const html of [settings, panel]) {
    expect(html).toContain('Mac failure');
    expect(html).not.toContain(i18n.t('silentUpdate.redownload'));
  }
  expect(settings).toContain(i18n.t('mirrorChyan.macInstall'));
  clearMacInstallFailure();
  expect(fixture.state.installError).toBeNull();
  expect(fixture.state.installStatus).toBe('idle');
  fixture.state.updateCheckLoading = true;
  await installMacUpdate();
  fixture.state.updateCheckLoading = false;
  fixture.state.installStatus = 'installing';
  await installMacUpdate();
  fixture.state.downloadProgress = { progress: 46 };
  const downloading = renderToStaticMarkup(createElement(UpdateSection));
  expect(downloading).toContain('46%');
  expect(downloading).toContain(i18n.t('common.cancel'));
  fixture.state.downloadProgress = { progress: 100 };
  expect(renderToStaticMarkup(createElement(UpdateSection))).not.toContain(i18n.t('common.cancel'));
  expect(fixture.invoke).not.toHaveBeenCalled();
});
