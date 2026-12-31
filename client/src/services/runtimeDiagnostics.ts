/**
 * 排障环境快照里的每一样从哪里取：主机端、程序的设置和状态、日志文件、完整性校验。
 * 快照里允许有哪些字段、写成什么样，在 `utils/diagnosticContext.ts`。
 */

import { apiGet } from '@/utils/hostClient';
import type { FileLoggerStatus } from '@/utils/fileLogWriter';
import { buildClientConfigSnapshot, type ClientConfigDiagnosticSnapshot } from '@/utils/diagnosticContext';
import { isTauri } from '@/utils/paths';

async function safeInvoke<T>(
  command: string,
  args?: Record<string, unknown>,
): Promise<T | undefined> {
  if (!isTauri()) return undefined;
  try {
    const { invoke } = await import('@tauri-apps/api/core');
    return await invoke<T>(command, args);
  } catch {
    return undefined;
  }
}

interface SystemInfoDto {
  os: string;
  os_version: string;
  arch: string;
  tauri_version: string;
}

interface WebView2DirDto {
  system: boolean;
}

/**
 * 异步采集运行环境。每个 IPC 独立降级，任何失败都只让对应字段缺失，绝不阻塞或抛错。
 */
export async function collectRuntimeDiagnosticContext(): Promise<ClientConfigDiagnosticSnapshot> {
  let state: import('@/stores/types').AppState | null = null;
  try {
    const { useAppStore } = await import('@/stores/appStore');
    state = useAppStore.getState();
  } catch {
    /* 非 Tauri / 初始化早期：仅输出已有环境字段 */
  }

  let logFileStatus: FileLoggerStatus | null = null;
  try {
    const { getFileLoggerStatus } = await import('@/utils/logger');
    logFileStatus = getFileLoggerStatus();
  } catch {
    /* ignore */
  }

  // 与设置页一致：按项目名后缀查询对应的自启动任务。
  const projectInterface = state?.projectInterface ?? null;
  const autostartArgs = projectInterface?.name ? { suffix: projectInterface.name } : undefined;

  const [systemInfo, elevated, webview2, autostartEnabled, launchedByAutostart, quitAfterRun] =
    await Promise.all([
      safeInvoke<SystemInfoDto>('get_system_info'),
      isTauri() ? apiGet<{ elevated: boolean }>('/system/is-elevated').then((told) => told.elevated, () => undefined) : undefined,
      safeInvoke<WebView2DirDto>('get_webview2_dir'),
      safeInvoke<boolean>('autostart_is_enabled', autostartArgs),
      safeInvoke<boolean>('is_autostart'),
      safeInvoke<boolean>('has_quit_after_run_flag'),
    ]);

  const instances = state?.instances ?? [];
  const activeId = state?.activeInstanceId ?? null;
  const active = activeId ? (instances.find((instance) => instance.id === activeId) ?? null) : null;
  const controllerName =
    (activeId ? state?.selectedController?.[activeId] : undefined) ??
    active?.controllerName ??
    projectInterface?.controller[0]?.name;
  const selectedResource =
    (activeId ? state?.selectedResource?.[activeId] : undefined) ??
    active?.resourceName ??
    projectInterface?.resource[0]?.name;

  const locale =
    typeof navigator !== 'undefined' && navigator.language
      ? navigator.language
      : state?.language;
  let timezone: string | undefined;
  try {
    timezone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  } catch {
    /* ignore */
  }

  const os = systemInfo?.os ?? state?.backendOS;
  const webview2Mode =
    os && os.toLowerCase() !== 'windows'
      ? 'n/a'
      : webview2
        ? webview2.system
          ? 'system'
          : 'bundled'
        : 'unknown';

  // 尚未运行任务时 store 里的版本为空，回退查询已加载的框架版本。
  const obsycfwVersion = state?.obsycVersion || (await safeInvoke<string>('obsyc_get_version'));

  let integrityStatus: string | undefined;
  let integritySummary: string | undefined;
  try {
    const { formatIntegritySummary, useIntegrityStore } = await import('@/stores/integrityStore');
    const store = useIntegrityStore.getState();
    const report = store.report ?? (await store.refresh());
    if (report) {
      integrityStatus = report.status;
      integritySummary = formatIntegritySummary(report);
    }
  } catch {
    /* ignore */
  }

  return buildClientConfigSnapshot({
    projectInterface,
    projectName: projectInterface?.name,
    projectVersion: projectInterface?.version,
    clientVersion: typeof __MXU_VERSION__ === 'undefined' ? undefined : __MXU_VERSION__,
    mode: import.meta.env.DEV ? 'dev' : 'prod',
    obsycfwVersion,
    os,
    osVersion: systemInfo?.os_version,
    arch: systemInfo?.arch ?? state?.backendArch,
    tauriVersion: systemInfo?.tauri_version,
    elevated,
    webview2Mode,
    locale,
    uiLanguage: state?.language,
    timezone,
    autostartEnabled,
    launchedByAutostart,
    quitAfterRun,
    autoRunOnLaunch: state?.autoRunOnLaunch,
    autoStartConfigured:
      state === null ? undefined : Boolean(state.autoStartInstanceId),
    activeInstance: { controllerName, resourceName: selectedResource },
    instances: instances.map((instance) => ({ controllerName: instance.controllerName })),
    updateChannel: state?.mirrorChyanSettings?.channel,
    autoUpdate: state?.mirrorChyanSettings?.autoUpdate,
    proxyUrl: state?.proxySettings?.url,
    tcpCompatMode: state?.tcpCompatMode,
    hdrCaptureMode: state?.hdrCaptureMode,
    hdrBrightness: state?.hdrBrightness,
    minimizeToTray: state?.minimizeToTray,
    releaseWindowWhenIdle: state?.releaseWindowWhenIdle,
    webServerEnabled: state?.webServerEnabled,
    allowLanAccess: state?.allowLanAccess,
    logRetentionDays: state?.logRetentionDays,
    devMode: state?.devMode,
    externalNotification: state?.externalNotification,
    logFileStatus,
    currentLogFile: logFileStatus?.logFileName,
    integrityStatus,
    integritySummary,
  });
}
