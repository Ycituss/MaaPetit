import { Channel, invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import i18n from '@/i18n';
import { flushSaveConfigAsync, useAppStore } from '@/stores/appStore';
import type { DownloadStatus, InstallStatus, UpdateInfo } from '@/stores/types';
import { normalizeAutoUpdateInterval, type UpdateChannel } from '@/types/config';
import { detectPlatform, isTauri } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import {
  dailyWindowReserved,
  explorationEnabled,
  explorationOwnsWindow,
  resumeExplorationAfterUpdate,
  suspendExplorationForUpdate,
} from './explorationService';
import { proxySettingsForUpdateDownload } from './proxyService';
import {
  cancelDownload,
  checkAndPrepareDownload,
  clearPendingUpdateInfo,
  downloadUpdate,
  FallbackUpdateError,
  getUpdateSavePath,
  installUpdate,
  isActionableGitHubError,
  isExecutableInstaller,
  platformHasInstallableUpdate,
  restartApp,
  savePendingUpdateInfo,
  saveUpdateCompleteInfo,
} from './updateService';
import { isDebugVersion } from '@/utils/version';

let applying = false;
let lastBackgroundCheck = Number.NEGATIVE_INFINITY;
let checkId = 0;
let downloadId = 0;
let cancellingDownload: Promise<boolean> | undefined;
let autoTaskLaunchPending = false;

export const MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES = 6 * 60;

export interface UpdateBlockers {
  /** A queued run is about to start; starting now would race the restart. */
  autoTaskLaunchPending: boolean;
  /** User task queue, daily run or a manual instance is working. */
  runningTasks: boolean;
  dailyWindow: boolean;
  /** Resident assist helpers are driving the game window. */
  assist: boolean;
}

export function updateBlockers(): UpdateBlockers {
  const state = useAppStore.getState();
  return {
    autoTaskLaunchPending,
    runningTasks: state.instances.some(instance => instance.isRunning),
    dailyWindow: dailyWindowReserved(),
    assist: explorationOwnsWindow(),
  };
}

/**
 * The resident assist never finishes on its own, so waiting for it to go idle waits
 * forever. It is the one busy source we may pre-empt: the updater restarts the app
 * anyway, and the persist preference re-arms the assist after the restart.
 */
export function assistIsOnlyBlocker(blockers: UpdateBlockers): boolean {
  return blockers.assist
    && !blockers.autoTaskLaunchPending
    && !blockers.runningTasks
    && !blockers.dailyWindow;
}

export function isAppBusyForUpdate(): boolean {
  const blockers = updateBlockers();
  return blockers.autoTaskLaunchPending
    || blockers.runningTasks
    || blockers.dailyWindow
    || blockers.assist;
}

export function setAutoTaskLaunchPending(pending: boolean): void {
  autoTaskLaunchPending = pending;
  if (!pending) {
    void tryAutoInstallUpdate();
  }
}

export function hasActionableUpdateAttention(updateInfo?: UpdateInfo | null): boolean {
  // Linux 没有可安装的更新包（GitHub 无 linux 资产、Mirror酱对 os=linux 返回 8001），
  // “检查不到下载链接 / 该平台无资源”在这个平台是**常态**而不是需要用户处理的异常。
  // 否则每次自动检查都会在状态栏亮一个黄标，把用户引向一个并不存在的修复动作。
  // 其余（GitHub 限流、Token 无效）仍然可操作，照常提示。
  if (!platformHasInstallableUpdate()) {
    return Boolean(isActionableGitHubError(updateInfo?.githubError));
  }
  return Boolean(
    updateInfo?.errorCode
    || isActionableGitHubError(updateInfo?.githubError)
    || (updateInfo?.hasUpdate && !updateInfo.downloadUrl),
  );
}

export function updateStatusTranslationKey(
  installStatus: InstallStatus,
  downloadStatus: DownloadStatus,
  updateInfo: UpdateInfo | null,
): string {
  if (installStatus === 'installing') return 'silentUpdate.applying';
  if (installStatus === 'completed') return 'silentUpdate.installComplete';
  if (installStatus === 'failed') return 'silentUpdate.installFailed';
  if (downloadStatus === 'completed') return 'silentUpdate.ready';
  if (downloadStatus === 'downloading') return 'silentUpdate.downloading';
  if (downloadStatus === 'failed') return 'mirrorChyan.downloadFailed';
  if (hasActionableUpdateAttention(updateInfo)) {
    return 'silentUpdate.attention';
  }
  return 'silentUpdate.listening';
}

/** One transport/controller shared by startup, the title bar and settings. */
export async function startUpdateDownload(info: UpdateInfo | null = useAppStore.getState().updateInfo): Promise<void> {
  const state = useAppStore.getState();
  if (
    !isTauri()
    || !platformHasInstallableUpdate()
    || !info?.downloadUrl
    || state.downloadStatus === 'downloading'
    || state.downloadStatus === 'completed'
    || ['installing', 'completed'].includes(state.installStatus)
  ) {
    return;
  }
  state.setInstallFallbackDir(null);
  const id = ++downloadId;
  state.setInstallError(null);
  state.setInstallStatus('idle');
  state.setDownloadError(null);
  state.setDownloadStatus('downloading');
  state.setDownloadProgress({ downloadedSize: 0, totalSize: info.fileSize || 0, speed: 0, progress: 0 });
  try {
    const savePath = await getUpdateSavePath(info.filename);
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    state.setDownloadSavePath(savePath);
    const result = await downloadUpdate({
      url: info.downloadUrl,
      savePath,
      totalSize: info.fileSize,
      sha256: info.sha256,
      proxySettings: proxySettingsForUpdateDownload(info.downloadSource, state.proxySettings),
      onProgress: progress => {
        if (id === downloadId) useAppStore.getState().setDownloadProgress(progress);
      },
    });
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    if (!result.success) {
      state.setDownloadError(result.error || null);
      state.setDownloadStatus(useAppStore.getState().downloadStatus === 'idle' ? 'idle' : 'failed');
      return;
    }
    state.setDownloadSavePath(result.actualSavePath);
    savePendingUpdateInfo({ versionName: info.versionName, releaseNote: info.releaseNote, channel: info.channel,
      downloadSavePath: result.actualSavePath, fileSize: info.fileSize, updateType: info.updateType,
      downloadSource: info.downloadSource, fullPackage: info.fullPackage, timestamp: Date.now() });
    state.setDownloadStatus('completed');
    void tryAutoInstallUpdate();
  } catch (error) {
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    state.setDownloadError(error instanceof Error ? error.message : String(error));
    state.setDownloadStatus('failed');
  }
}

export function clearMacInstallFailure() {
  const state = useAppStore.getState();
  if (state.installStatus === 'failed' && detectPlatform(state.backendOS || undefined) === 'macos') {
    state.setInstallError(null);
    state.setInstallStatus('idle');
  }
}

export async function installMacUpdate() {
  const state = useAppStore.getState();
  if (!state.updateInfo?.hasUpdate || state.updateCheckLoading || state.installStatus === 'installing') return;
  state.setInstallStatus('installing');
  state.setInstallError(null);
  state.setDownloadProgress(null);
  try {
    await flushSaveConfigAsync();
    const progress = new Channel<number>();
    progress.onmessage = value => {
      if (useAppStore.getState().installStatus === 'installing') {
        state.setDownloadProgress({ progress: value, downloadedSize: 0, totalSize: 0, speed: 0 });
      }
    };
    await invoke('install_mac_update', {
      version: state.updateInfo.versionName, progress,
      customMirrors: state.mirrorChyanSettings.customMirrors,
      customMirrorsOnly: state.mirrorChyanSettings.customMirrorsOnly,
    });
  } catch (error) {
    state.setDownloadProgress(null);
    if (error === 'cancelled') {
      state.setInstallStatus('idle');
      return;
    }
    state.setInstallError(String(error));
    state.setInstallStatus('failed');
  }
}

export function cancelMacUpdate() {
  return invoke('cancel_mac_update');
}

export async function checkForSilentUpdate(force = false, onFailure?: () => void): Promise<void> {
  const state = useAppStore.getState(), project = state.projectInterface;
  if (
    !isTauri()
    || import.meta.env.DEV
    || isDebugVersion(project?.version)
    || !project?.version
    || !(project.github || project.mirrorchyan_rid)
    || state.updateCheckLoading
    || ['downloading', 'completed'].includes(state.downloadStatus)
    || ['installing', 'completed'].includes(state.installStatus)
  ) {
    return;
  }
  if (!force && Date.now() - lastBackgroundCheck < 60_000) {
    return;
  }
  const channel = state.mirrorChyanSettings.channel;
  const id = ++checkId;
  lastBackgroundCheck = Date.now();
  clearMacInstallFailure();
  state.setUpdateCheckLoading(true);
  try {
    const result = await checkAndPrepareDownload({
      resourceId: project.mirrorchyan_rid || '',
      currentVersion: project.version,
      channel,
      userAgent: 'Obsyc',
      githubUrl: project.github,
      proxyUrl: state.proxySettings?.url,
      projectName: project.name,
    });
    const current = useAppStore.getState();
    if (
      id !== checkId
      || current.mirrorChyanSettings.channel !== channel
      || ['downloading', 'completed'].includes(current.downloadStatus)
      || applying
    ) {
      return;
    }
    if (!result) {
      onFailure?.();
      return;
    }
    current.setUpdateInfo(result);
    if (!platformHasInstallableUpdate()) {
      // Linux / macOS：仅检查并展示上游版本信息，不自动触发后台下载或弹窗安装
      // （见 updateService.platformHasInstallableUpdate）。
      loggers.app.info('当前平台仅检查版本不自动安装，已记录上游版本信息');
    } else if (result.hasUpdate && result.downloadUrl) {
      await startUpdateDownload(result);
    }
  } catch {
    if (id === checkId) onFailure?.();
  } finally {
    if (id === checkId) state.setUpdateCheckLoading(false);
  }
}

/** User-triggered retry or channel switch intentionally bypasses the background cooldown. */
export function checkForUpdateNow(onFailure?: () => void): Promise<void> {
  return checkForSilentUpdate(true, onFailure);
}

/** A restored package has a local path but no reusable download URL. */
export async function retryUpdateDownload(): Promise<void> {
  const state = useAppStore.getState();
  const fallback = state.installStatus === 'failed' && Boolean(state.installFallbackDir);
  if (
    !isTauri() || !platformHasInstallableUpdate() || applying || state.updateCheckLoading
    || (state.downloadStatus !== 'failed' && !fallback)
    || state.downloadStatus === 'downloading'
    || ['installing', 'completed'].includes(state.installStatus)
  ) {
    return;
  }
  // The fallback installer moved the archive to old/. Keep its recovery directory
  // and error visible until a replacement download actually starts.
  if (fallback) clearPendingUpdateInfo();
  state.setDownloadStatus('idle');
  state.setDownloadSavePath(null);
  if (state.updateInfo?.downloadUrl) {
    return startUpdateDownload();
  }
  state.setUpdateInfo(null);
  await checkForUpdateNow(() => toast.error(i18n.t('mirrorChyan.checkFailed')));
}

// Switching back to the same channel must not revive its first, possibly still pending, check.
async function restartUpdateCheck(): Promise<void> {
  const state = useAppStore.getState();
  const id = ++checkId;
  ++downloadId;
  if (state.downloadStatus === 'downloading') {
    cancellingDownload ??= cancelDownload().catch(() => false).finally(() => {
      cancellingDownload = undefined;
    });
  }
  state.resetDownloadState();
  state.setUpdateInfo(null);
  if (state.installStatus === 'failed') state.setInstallStatus('idle');
  // Multiple switches can share the same in-flight cancellation. Only the last may restart.
  if (cancellingDownload) {
    state.setUpdateCheckLoading(true);
    await cancellingDownload;
    if (id !== checkId) return;
  }
  state.setUpdateCheckLoading(false);
  await checkForUpdateNow();
}

export async function switchUpdateChannel(channel: UpdateChannel): Promise<void> {
  const state = useAppStore.getState();
  if (channel === state.mirrorChyanSettings.channel || applying
    || ['installing', 'completed'].includes(state.installStatus)) {
    return;
  }
  clearPendingUpdateInfo();
  state.setMirrorChyanChannel(channel);
  await restartUpdateCheck();
}

/** Re-read the channel and transfer state after saving the first CDK. */
export async function retryUpdateWithCdk(): Promise<void> {
  const { projectInterface, updateInfo, downloadStatus, installStatus } = useAppStore.getState();
  if (!projectInterface?.mirrorchyan_rid || applying || ['installing', 'completed'].includes(installStatus)) {
    return;
  }
  const usingGitHub = updateInfo?.downloadSource === 'github';
  const needsUrl = updateInfo?.hasUpdate && !updateInfo.downloadUrl;
  if (
    downloadStatus === 'failed'
    || (downloadStatus === 'downloading' && usingGitHub)
    || (downloadStatus === 'idle' && (!updateInfo || needsUrl || (updateInfo.hasUpdate && usingGitHub)))
  ) {
    await restartUpdateCheck();
  }
}

/** Automatically installs and restarts once a downloaded package is ready and no task is active. */
export function tryAutoInstallUpdate(): Promise<boolean> {
  return applyUpdateAndRestart({ automatic: true });
}

export async function applyUpdateAndRestart(
  options: { automatic?: boolean } = {},
): Promise<boolean> {
  const automatic = Boolean(options.automatic);
  const state = useAppStore.getState();
  const allowedInstallStates: InstallStatus[] = automatic ? ['idle'] : ['idle', 'failed'];
  if (
    applying
    || !isTauri()
    || state.downloadStatus !== 'completed'
    || !allowedInstallStates.includes(state.installStatus)
    || !state.updateInfo
    || !state.downloadSavePath
    || !state.basePath
  ) {
    return false;
  }
  let suspendedAssist = false;
  let reserved = false;
  // Claim the install slot before ANY await: suspending the assist notifies the store,
  // and its subscriber calls tryAutoInstallUpdate() synchronously — a second call must
  // see `applying` already set instead of hijacking the lock mid-install.
  applying = true;
  try {
    const blockers = updateBlockers();
    if (
      blockers.autoTaskLaunchPending
      || blockers.runningTasks
      || blockers.dailyWindow
    ) {
      // Real work keeps the wait-until-idle behaviour; only the assist may be pre-empted.
      if (!automatic) {
        toast.warning(i18n.t('silentUpdate.busy'));
      }
      return false;
    }
    // The resident assist never goes idle on its own and is the one busy source we may
    // pre-empt. The switch alone is enough: `starting`/`waiting` states do not own the
    // window yet, but the 1s monitor could start a task while begin_update_install runs.
    if (blockers.assist || explorationEnabled()) {
      try {
        suspendedAssist = await suspendExplorationForUpdate();
      } catch (error) {
        loggers.app.warn('更新前暂停常驻辅助失败:', error);
        return false;
      }
      if (isAppBusyForUpdate()) {
        if (suspendedAssist) resumeExplorationAfterUpdate();
        if (!automatic) {
          toast.warning(i18n.t('silentUpdate.busy'));
        }
        return false;
      }
    }
    // Only a suspended task can take a beat to report stopped; otherwise retry adds nothing.
    const attempts = suspendedAssist ? 3 : 1;
    for (let attempt = 0; attempt < attempts && !reserved; attempt += 1) {
      reserved = await invoke<boolean>('begin_update_install');
      if (!reserved && attempt < attempts - 1) {
        await new Promise(resolve => setTimeout(resolve, 400));
      }
    }
    if (!reserved) {
      if (suspendedAssist) resumeExplorationAfterUpdate();
      if (!automatic) {
        toast.warning(i18n.t('silentUpdate.busy'));
      }
      return false;
    }
    state.setInstallError(null);
    state.setInstallStatus('installing');
    state.setShowUpdateDialog(false);
    state.setInstallFallbackDir(null);
    const info = state.updateInfo;
    let installedPath: string | undefined;
    const success = await installUpdate({
      zipPath: state.downloadSavePath,
      targetDir: state.basePath,
      newVersion: info.versionName,
      projectName: state.projectInterface?.name,
      fullPackage: info.fullPackage,
      updateType: info.updateType,
      onInstalledPath: path => {
        installedPath = path;
      },
    });
    if (!success) throw new Error(i18n.t('mirrorChyan.installFailed'));
    const latestState = useAppStore.getState();
    const effectivePath = installedPath || latestState.downloadSavePath || state.downloadSavePath;
    const external = isExecutableInstaller(effectivePath);
    const latestInfo = latestState.updateInfo ?? info;
    saveUpdateCompleteInfo({
      previousVersion: (latestState.projectInterface ?? state.projectInterface)?.version || '',
      newVersion: latestInfo.versionName,
      releaseNote: latestInfo.releaseNote,
      channel: latestInfo.channel,
      timestamp: Date.now(),
      requireVersionCheck: external,
    });
    clearPendingUpdateInfo();
    latestState.setInstallStatus('completed');
    if (external) {
      toast.info(i18n.t('mirrorChyan.installerOpened'));
      latestState.resetDownloadState();
      latestState.setInstallStatus('idle');
      // An external installer takes over without restarting us, so the assist comes back.
      if (suspendedAssist) resumeExplorationAfterUpdate();
    } else {
      await restartApp({ afterUpdate: true });
    }
    return true;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    const latestState = useAppStore.getState();
    latestState.setInstallError(message);
    latestState.setInstallStatus('failed');
    toast.error(message);
    latestState.setInstallFallbackDir(error instanceof FallbackUpdateError ? error.fallbackDir : null);
    // The install did not reach the restart, so hand the window back to the assist.
    if (suspendedAssist) resumeExplorationAfterUpdate();
    return false;
  } finally {
    if (reserved) await invoke('end_update_install').catch(() => {});
    applying = false;
  }
}

/** All background triggers share the same interval, including network recovery. */
export function scheduleAutoUpdateChecks(check: () => Promise<void>, minutes: number = MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES,
  target: Window = window, visibility: Document = document, clock = () => Date.now()): () => void {
  let last = Number.NEGATIVE_INFINITY, pending = false, disposed = false;
  const intervalMs = normalizeAutoUpdateInterval(minutes) * 60_000;
  let timer: number;
  const run = async () => {
    if (disposed || pending || clock() - last < intervalMs) {
      return;
    }
    pending = true;
    last = clock();
    target.clearInterval(timer);
    timer = target.setInterval(run, intervalMs);
    try {
      await check();
    } catch { /* a later wake can retry */ }
    finally {
      pending = false;
    }
  };
  const wake = () => {
    if (visibility.visibilityState !== 'hidden') {
      void run();
    }
  };
  target.addEventListener('focus', wake);
  target.addEventListener('online', run);
  visibility.addEventListener('visibilitychange', wake);
  void run();
  return () => {
    disposed = true;
    target.clearInterval(timer);
    target.removeEventListener('focus', wake);
    target.removeEventListener('online', run);
    visibility.removeEventListener('visibilitychange', wake);
  };
}
