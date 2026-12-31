import { initializeExploration } from '@/services/explorationService';
import { useState, useEffect, useRef, useCallback } from 'react';
import { useAppStore, flushSaveConfig } from '@/stores/appStore';
import type { BadPathType } from '@/components/BadPathModal';
import { autoLoadInterface } from '@/services/interfaceLoader';
import { obsycService } from '@/services/obsycService';
import { loadConfig, type ConfigRecoveryNotice } from '@/stores/configFile';
import { clearIconDataUrlCache } from '@/services/contentResolver';
import {
  peekUpdateCompleteInfo,
  getLastSeenAppVersion,
  setLastSeenAppVersion,
  resolveUpdateCompletion,
  getPendingUpdateInfo,
} from '@/services/updateService';
import { setAutoTaskLaunchPending, tryAutoInstallUpdate } from '@/services/silentUpdater';
import { taskStartService, type DesktopStartupQueue } from '@/services/taskStartService';
import { initTelemetry } from '@/services/telemetryService';
import { isTelemetryBlockedByBuild } from '@/stores/telemetrySwitch';
import { invoke } from '@tauri-apps/api/core';
import { logClientDiagnosticContext, loggers } from '@/utils/logger';
import { isDebugVersion } from '@/utils/version';
import { collectRuntimeDiagnosticContext } from '@/services/runtimeDiagnostics';
import { getAllLogsFromBackend, type LogEntryDto } from '@/utils/logStdout';
import { cleanupOrphanCache } from '@/services/logRetention';
import i18n, { getInterfaceLangKey } from '@/i18n';
import { applyTheme, resolveThemeMode, registerCustomAccent, clearCustomAccents } from '@/themes';
import { isWeixinLab, watchWeixinSession } from '@/utils/weixinSession';
import { toast } from 'sonner';
import { loadWebUIAppearance, loadWebUILayout } from '@/stores/appearanceStorage';
import { settingsOfThisBrowser } from '@/stores/settings';
import {
  STARTUP_FREE_NOTICE_LOG_ID,
  clearPersistedRuntimeLogs,
  loadPersistedRuntimeLogs,
  mergeRuntimeLogs,
  persistRuntimeLogs,
} from '@/utils/runtimeLogPersistence';
import { isTauri, isValidWindowSize, setWindowSize, setWindowPosition, showWindow } from '@/utils/windowUtils';
import { syncNativeWindowAppearance } from '@/utils/nativeAppearance';
import { resolveRestoredWindowBounds } from '@/utils/windowBounds';
import { loadLastPage } from '@/components/shell/pageMemory';
import {
  defaultConfig,
  defaultWindowSize,
  isValidMxuConfig,
  parseGameServer,
} from '@/types/config';
import { serverForSource } from '@/catalog/aggregatorSource';
import type { AppBindings } from './useAppBindings';
import { SETUP_VERSION } from './useAppBindings';

import type { useStartupNotices } from './useStartupNotices';

const log = loggers.app;

export function useAppStartup(
  bindings: AppBindings,
  { pendingLockedBannerRef, pendingRecoveryRef }: ReturnType<typeof useStartupNotices>,
  setUpdateStartupReady: (ready: boolean) => void,
) {
  const {
    setProjectInterface,
    setInterfaceTranslations,
    setBasePath,
    setDataPath,
    setBackendOS,
    setConfigPersistenceReady,
    importConfig,
    setLockedSecretStatus,
    createInstance,
    setCurrentPage,
    setWindowSizeStore,
    setWindowPositionStore,
    setUpdateInfo,
    restoreBackendStates,
    setDownloadStatus,
    setDownloadSavePath,
    setJustUpdatedInfo,
    setShowInstallConfirmModal,
    setLoadingState,
    t,
  } = bindings;
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [versionWarning, setVersionWarning] = useState<{ current: string; minimum: string } | null>(
    null,
  );
  const [showVCRedistModal, setShowVCRedistModal] = useState(false);
  const [showBadPathModal, setShowBadPathModal] = useState(false);
  const [badPathType, setBadPathType] = useState<BadPathType>('root');
  const initialized = useRef(false);
  // 加载 interface.json 和配置文件
  const loadInterface = async () => {
    // 加载期间先禁止自动持久化，避免空状态误写回配置文件
    setConfigPersistenceReady(false);
    setLoadingState('loading');
    setErrorMessage('');

    try {
      log.info('加载 interface.json...');
      const result = await autoLoadInterface();
      setProjectInterface(result.interface);
      // 资源目录可能被换掉：先失效图标 data URL 缓存，避免复用旧资源包的图标
      clearIconDataUrlCache();
      setBasePath(result.basePath);
      setDataPath(result.dataPath);
      // 缓存后端真实 OS/架构，供控制器过滤、更新资产匹配、useCmd 开关等消费
      if (result.backendOS) setBackendOS(result.backendOS, result.backendArch ?? '');

      // 设置翻译
      for (const [lang, trans] of Object.entries(result.translations)) {
        setInterfaceTranslations(lang, trans);
      }

      // 加载用户配置（mxu-{项目名}.json）- 从数据目录加载
      const projectName = result.interface.name;
      const loaded = await loadConfig(result.dataPath, projectName);
      let config = loaded.config;

      // loadConfig 已保证返回结构有效，这里再兜一层，避免任何路径把非法值传到下游
      if (!isValidMxuConfig(config)) {
        log.error('配置结构异常，回退到默认配置');
        config = defaultConfig;
      }

      setLockedSecretStatus({
        lockedSecrets: loaded.lockedSecrets,
        storeError: loaded.storeError,
      });

      let recovery: ConfigRecoveryNotice | null = null;
      if (isTauri()) {
        try {
          recovery = await invoke<ConfigRecoveryNotice | null>(
            'take_config_recovery_notice',
          );
        } catch (err) {
          log.debug('获取后端配置自愈通知失败:', err);
        }
      }
      if (recovery) {
        pendingRecoveryRef.current = recovery;
      }

      pendingLockedBannerRef.current = loaded.lockedSecrets.length;

      // 应用配置（含空实例但存在锁定项/外部通知/全局选项的场景）
      const delivery = config.settings.externalNotification?.delivery;
      const shouldImport =
        config.instances.length > 0 ||
        (config.recentlyClosed?.length ?? 0) > 0 ||
        loaded.lockedSecrets.length > 0 ||
        // 微信独立绑定。只开整点提醒时，可能既没有自动流也没有 QQ 或 Webhook 配置。
        delivery?.enable === true ||
        (delivery?.botCommands ?? delivery?.qqCommands) === true ||
        config.settings.exploration?.AssistFertilizerReminder === true ||
        config.settings.exploration?.AssistStarOrder === true ||
        config.settings.exploration?.starOrderMuted === true ||
        !!config.settings.exploration?.starOrderOptions ||
        (config.settings.externalNotification?.configs?.length ?? 0) > 0 ||
        Object.keys(config.globalOptionValues ?? {}).length > 0;
      const migratedFlows = shouldImport ? importConfig(config) : [];
      // First-run profiles have a host-selected server but no workflows yet.
      if (!shouldImport) {
        const gameServer = parseGameServer(config.settings.gameServer) ?? serverForSource(config.settings.aggregatorSource);
        useAppStore.setState({ gameServer });
      }

      // 初始化匿名遥测（仅当 interface 声明了 telemetry.sentry.dsn 且非调试 / 开发版本）
      // 即便用户当前关闭，也传入配置以便后端缓存，用户在设置中开启时无需重启
      const sentryCfg = result.interface.telemetry?.sentry;
      if (sentryCfg?.dsn && !isTelemetryBlockedByBuild(result.interface)) {
        const mxuVersion = typeof __MXU_VERSION__ !== 'undefined' ? __MXU_VERSION__ : '0.0.0';
        const appName = result.interface.name;
        const appVersion = result.interface.version ?? '0.0.0';
        const channel = config.settings.mirrorChyan?.channel ?? 'production';
        void initTelemetry({
          dsn: sentryCfg.dsn,
          // 问文件，不问 store：没有自动流的文件不读进 store，玩家关掉了的在那里还是一开始的开着
          enabled: config.settings.helpImproveSoftware ?? true,
          routeTelemetryEnabled: false,
          release: `MXU@${mxuVersion}+${appName}@${appVersion}`,
          environment: sentryCfg.environment ?? channel,
          tracing: sentryCfg.tracing ?? true,
          tracesSampleRate: sentryCfg.traces_sample_rate ?? 1.0,
          nodeTraceSampleRate: sentryCfg.node_trace_sample_rate ?? 1.0,
          failureAttachmentsSampleRate: sentryCfg.failure_attachments_sample_rate ?? 1.0,
          failureUploadEndpoint: sentryCfg.failure_upload_endpoint ?? '',
          appName,
          appVersion,
          mxuVersion,
        });
      }

      // 应用保存的窗口大小和位置（按目标显示器 workArea 钳制尺寸与坐标，避免越界或被任务栏遮挡）
      if (isTauri()) {
        try {
          const { getCurrentWindow, availableMonitors, primaryMonitor } = await import(
            '@tauri-apps/api/window'
          );
          const currentWindow = getCurrentWindow();
          const [monitors, primary, frameInset] = await Promise.all([
            availableMonitors(),
            primaryMonitor().catch(() => null),
            Promise.all([currentWindow.outerSize(), currentWindow.innerSize()])
              .then(([outer, inner]) => ({
                width: Math.max(0, outer.width - inner.width),
                height: Math.max(0, outer.height - inner.height),
              }))
              .catch(() => ({ width: 0, height: 0 })),
          ]);
          const bounds = resolveRestoredWindowBounds({
            savedSize: config.settings.windowSize,
            savedPosition: config.settings.windowPosition,
            defaultSize: defaultWindowSize,
            monitors,
            primaryMonitor: primary,
            frameInset,
          });

          if (
            config.settings.windowSize &&
            !isValidWindowSize(config.settings.windowSize.width, config.settings.windowSize.height)
          ) {
            log.warn('保存的窗口大小无效，已回退默认值:', config.settings.windowSize);
          }

          await setWindowSize(bounds.size.width, bounds.size.height, { allowBelowMin: true });
          if (bounds.sizeAdjusted) {
            setWindowSizeStore(bounds.size);
          }

          if (bounds.position) {
            await setWindowPosition(bounds.position.x, bounds.position.y);
            if (bounds.centered) {
              setWindowPositionStore(undefined);
            } else if (bounds.positionAdjusted) {
              setWindowPositionStore(bounds.position);
            }
          } else {
            await getCurrentWindow().center();
            setWindowPositionStore(undefined);
          }
        } catch (err) {
          log.warn('恢复窗口大小或位置失败，回退默认尺寸并居中显示:', err);
          const fallbackSize =
            config.settings.windowSize &&
            isValidWindowSize(config.settings.windowSize.width, config.settings.windowSize.height)
              ? config.settings.windowSize
              : defaultWindowSize;
          if (fallbackSize === defaultWindowSize && config.settings.windowSize) {
            setWindowSizeStore(defaultWindowSize);
          }
          await setWindowSize(fallbackSize.width, fallbackSize.height);
          try {
            const { getCurrentWindow } = await import('@tauri-apps/api/window');
            await getCurrentWindow().center();
            setWindowPositionStore(undefined);
          } catch {
            // 浏览器环境忽略
          }
        }
      } else if (config.settings.windowSize) {
        const { width, height } = config.settings.windowSize;
        if (!isValidWindowSize(width, height)) {
          log.warn('保存的窗口大小无效，已回退默认值:', { width, height });
          setWindowSizeStore(defaultWindowSize);
        }
      }

      // 主题已应用、窗口已定位，检查是否为自启动；自启动时默认保持隐藏
      let isAutoStart = false;
      if (isTauri()) {
        try {
          isAutoStart = await invoke<boolean>('is_autostart');
          if (isAutoStart) {
            useAppStore.getState().setIsAutoStartMode(true);
          }
        } catch (err) {
          log.warn('检查开机自启动状态失败:', err);
        }
      }

      if (!isAutoStart) {
        showWindow();
      } else if (isTauri()) {
        try {
          const { getCurrentWindow } = await import('@tauri-apps/api/window');
          await getCurrentWindow().hide();
          log.info('自启动模式：启动时保持主窗口隐藏');
        } catch (err) {
          log.warn('自启动时隐藏主窗口失败:', err);
        }
      }

      // 从后端恢复 OBSYC 运行时状态（连接状态、资源加载状态、设备缓存等）
      try {
        const backendStates = await obsycService.getAllStates();
        if (backendStates) {
          restoreBackendStates(backendStates);
          log.info('已恢复后端状态:', Object.keys(backendStates.instances).length, '个实例');
        }
      } catch (err) {
        log.warn('恢复后端状态失败:', err);
      }

      // 从后端恢复运行日志（跨页面刷新持久化）
      try {
        const backendLogs: Record<string, LogEntryDto[]> = await getAllLogsFromBackend().catch((error) => {
          log.warn('读取运行日志缓冲区失败:', error);
          return {};
        });
        const store = useAppStore.getState();
        const restoredBackendLogs: Record<string, import('@/stores/types').LogEntry[]> = {};
        for (const [instanceId, entries] of Object.entries(backendLogs || {})) {
          restoredBackendLogs[instanceId] = entries.map((e) => ({
            id: e.id,
            timestamp: new Date(e.timestamp),
            type: e.type as import('@/stores/types').LogType,
            message: e.message,
            html: e.html,
          }));
        }

        // A browser reload attaches to an existing host. Only a desktop launch
        // may clear the shared buffer, which other clients can still be reading.
        if (store.autoClearLogsOnLaunch && isTauri()) {
          for (const instanceId of new Set([
            ...Object.keys(backendLogs || {}), ...Object.keys(store.instanceLogs),
          ])) {
            store.clearLogs(instanceId);
          }
          clearPersistedRuntimeLogs();
          log.info('已清空前端日志展示');
        } else {
          if (store.autoClearLogsOnLaunch) clearPersistedRuntimeLogs();
          const restoredPersistentLogs = store.autoClearLogsOnLaunch
            ? {}
            : loadPersistedRuntimeLogs(store.maxLogsPerInstance);
          const mergedLogs = mergeRuntimeLogs(
            store.maxLogsPerInstance,
            store.instanceLogs,
            restoredBackendLogs,
            restoredPersistentLogs,
          );
          if (Object.keys(mergedLogs).length > 0) {
            useAppStore.setState({
              instanceLogs: mergedLogs,
            });
            persistRuntimeLogs(mergedLogs, store.maxLogsPerInstance);
            log.info('Restored runtime logs', Object.keys(mergedLogs).length, 'instances');
          }
        }
      } catch (err) {
        log.warn('恢复运行日志失败:', err);
      }

      // 每次启动在运行日志首行展示免费开源防骗声明（按固定 ID 去重，避免跨会话堆积）
      {
        const latestStore = useAppStore.getState();
        const instanceIds = latestStore.instances.map((item) => item.id);
        if (instanceIds.length > 0) {
          const noticeMessage = i18n.t('logs.freeOpenSourceNotice');
          const noticeTimestamp = new Date();
          const rawLimit = Number.isFinite(latestStore.maxLogsPerInstance)
            ? latestStore.maxLogsPerInstance
            : 500;
          const limit = Math.min(10000, Math.max(100, Math.floor(rawLimit)));
          const nextLogs = { ...latestStore.instanceLogs };
          for (const instanceId of instanceIds) {
            const existing = (nextLogs[instanceId] || []).filter(
              (entry) => entry.id !== STARTUP_FREE_NOTICE_LOG_ID,
            );
            nextLogs[instanceId] = [
              ...existing,
              {
                id: STARTUP_FREE_NOTICE_LOG_ID,
                timestamp: noticeTimestamp,
                type: 'warning' as const,
                message: noticeMessage,
              },
            ].slice(-limit);
          }
          useAppStore.setState({ instanceLogs: nextLogs });
        }
      }

      // 检查 ObsycFramework 版本兼容性
      try {
        await obsycService.init();
        const versionCheck = await obsycService.checkVersion();
        if (!versionCheck.is_compatible) {
          log.warn(
            'ObsycFramework 版本过低:',
            versionCheck.current,
            '< 最低要求:',
            versionCheck.minimum,
          );
          setVersionWarning({
            current: versionCheck.current,
            minimum: versionCheck.minimum,
          });
        }
      } catch (err) {
        log.warn('版本检查失败:', err);
        if (isTauri()) {
          try {
            const failure = await invoke<{ message: string; recovery: string } | null>(
              'get_obsyc_library_failure',
            );
            // The VC++ installer has its own existing dialog. Other causes get
            // a concise notice and a recovery action appropriate to that cause.
            if (failure && failure.recovery !== 'install_vcredist') {
              toast.error(failure.message, {
                id: 'obsycfw-load-failure',
                duration: Infinity,
                action: failure.recovery === 'download_full_package'
                  ? {
                    label: t('framework.downloadFullPackage', '下载完整包'),
                    onClick: () => {
                      void import('@tauri-apps/plugin-opener')
                        .then(({ openUrl }) => openUrl('https://github.com/Ycituss/Obsyc/releases'))
                        .catch((error) => log.warn('打开下载页面失败:', error));
                    },
                  }
                  : {
                    label: t('common.retry', '重试'),
                    onClick: () => {
                      void obsycService.init()
                        .then(() => toast.success(t('framework.loaded', '框架加载成功')))
                        .catch((error) => toast.error(String(error)));
                    },
                  },
              });
            }
          } catch (error) {
            log.warn('读取框架加载诊断失败:', error);
          }
        }
      }

      if (isTauri() && !isWeixinLab() && !await watchWeixinSession()) {
        toast.error('微信绑定恢复失败，请在通知设置中重试。');
      }
      log.info('加载完成, 项目:', result.interface.name);
      setLoadingState('success');
      // 浏览器 Web 端刷新后恢复当前标签页页面；必须等 interface / 配置加载完成，
      // 避免初始化或报错阶段被 settings / statistics 页面绕过 LoadingScreen。
      if (!isTauri()) {
        const lastPage = loadLastPage();
        if (lastPage) setCurrentPage(lastPage);
      }
      // 完成配置加载后，允许后续状态变更自动保存
      setConfigPersistenceReady(true);
      if (migratedFlows.length > 0) {
        if (isTauri()) flushSaveConfig();
        toast.warning(t('config.spotFishingRetired', { names: migratedFlows.join(', ') }), {
          duration: 12000,
        });
      }
      // 白名单环境与客户端配置摘要：写入会话日志，导出时再由 Rust 写入清单。
      void collectRuntimeDiagnosticContext()
        .then((snapshot) => logClientDiagnosticContext(snapshot))
        .catch((err) => log.warn('采集排障环境快照失败:', err));
      if (isTauri()) {
        initializeExploration(useAppStore.getState().explorationEnabled);
      }

      // 检查是否缺少 VC++ 运行库
      checkVCRedistMissing();

      // 预设初始化：新用户由首次引导（FirstRunSetup）第 2 步自主选择要创建的预设实例；
      // 老用户升级且尚未完成预设初始化时，自动为每个预设创建一个 tab
      setTimeout(() => {
        const storeState = useAppStore.getState();
        const currentInstances = storeState.instances;
        const pi = storeState.projectInterface;
        const presets = pi?.preset;
        const waitingForFirstRunWizard =
          storeState.setupVersion < SETUP_VERSION &&
          !storeState.onboardingCompleted &&
          currentInstances.length === 0;

        if (waitingForFirstRunWizard) {
          return;
        }

        if (presets && presets.length > 0 && !storeState.presetInitialized) {
          // 有预设且尚未完成预设初始化 → 为每个预设创建一个 tab 并应用
          const langKey = getInterfaceLangKey(storeState.language);
          let firstInstanceId: string | null = null;
          for (const preset of presets) {
            const label = storeState.resolveI18nText(preset.label, langKey) || preset.name;
            const instanceId = storeState.createInstance(label, true, { blank: true });
            storeState.applyPreset(instanceId, preset.name);
            if (!firstInstanceId) firstInstanceId = instanceId;
          }
          // 创建完成后选中第一个预设 tab
          if (firstInstanceId) storeState.setActiveInstance(firstInstanceId);
          storeState.setPresetInitialized(true);
        } else if (currentInstances.length === 0) {
          // 无预设或已初始化且无实例 → 创建默认实例
          createInstance(t('instance.defaultName'));
        }
      }, 0);

      // Selection survives a reload. Only the host can hand off a launch.
      const target = isTauri() ? await invoke<string | null>('get_start_instance') : null;
      if (target) {
        const store = useAppStore.getState();
        if (store.instances.some(item => item.id === target)) store.setActiveInstance(target);
      }

      // Interactive startup alone consumes update notes. Unattended startup preserves them.
      const autoStart = useAppStore.getState().isAutoStartMode;
      const currentVersionNow = result.interface.version || '';
      if (!autoStart && currentVersionNow && !isDebugVersion(currentVersionNow)) {
        const pending = peekUpdateCompleteInfo();
        const lastSeen = getLastSeenAppVersion();
        let changelog = '';
        if (isTauri() && (!pending?.releaseNote || lastSeen !== currentVersionNow)) {
          try {
            changelog = await invoke<string>('read_local_file', { filename: 'CHANGELOG.md' });
          } catch {
            /* notes are optional */
          }
        }
        const complete = resolveUpdateCompletion(currentVersionNow, lastSeen, pending, changelog, false);
        if (complete) {
          setJustUpdatedInfo(complete);
          setShowInstallConfirmModal(true);
        } else if (currentVersionNow && !isDebugVersion(currentVersionNow)) {
          setLastSeenAppVersion(currentVersionNow);
        }
      }

      // 检查是否有待安装的更新（上次下载完成但未安装）
      // 调试版本跳过待安装更新检测
      let hasPendingUpdate = false;
      if (!isDebugVersion(result.interface.version)) {
        const { channel } = useAppStore.getState().mirrorChyanSettings;
        const pendingUpdate = await getPendingUpdateInfo(result.interface.version, channel);
        const current = useAppStore.getState();
        if (pendingUpdate && current.mirrorChyanSettings.channel === channel
          && current.downloadStatus === 'idle' && current.installStatus === 'idle') {
          hasPendingUpdate = true;
          log.info('检测到待安装更新:', pendingUpdate.versionName);
          // 恢复更新状态
          setUpdateInfo({
            hasUpdate: true,
            versionName: pendingUpdate.versionName,
            releaseNote: pendingUpdate.releaseNote,
            channel: pendingUpdate.channel,
            fileSize: pendingUpdate.fileSize,
            updateType: pendingUpdate.updateType,
            downloadSource: pendingUpdate.downloadSource,
            fullPackage: pendingUpdate.fullPackage,
          });
          setDownloadSavePath(pendingUpdate.downloadSavePath);
          useAppStore.getState().resetInstallState();
          setDownloadStatus('completed');
        }
      }

      if (isTauri()) {
        const { downloadStatus, downloadSavePath } = useAppStore.getState();
        void cleanupOrphanCache(downloadStatus === 'completed' ? downloadSavePath : null);
      }

      // 启动时若已有下载好的待安装包，先自动安装并重启到新版本再执行任务；失败或外部安装程序时再继续启动任务。
      if (hasPendingUpdate && isTauri() && !import.meta.env.DEV) {
        const installed = await tryAutoInstallUpdate();
        if (installed && useAppStore.getState().installStatus === 'completed') {
          return;
        }
      }

      if (target) {
        try {
          const queue = await invoke<DesktopStartupQueue | null>('claim_desktop_startup');
          if (queue) {
            let started = false;
            try {
              const outcome = await taskStartService.startDesktopStartup(
                useAppStore.getState().instances, queue, setAutoTaskLaunchPending,
              );
              started = outcome.status === 'started';
              if (outcome.status === 'failed') log.warn('桌面端自动执行失败:', outcome.reason);
            } finally {
              // The host ignores cancellation after obsyc_begin_manual takes ownership.
              if (!started) await invoke('cancel_desktop_startup', { instanceId: queue.instanceId });
            }
          }
        } catch (err) {
          log.error('桌面端自动执行异常:', err);
        }
      }
      setUpdateStartupReady(true);
    } catch (err) {
      log.error('加载 interface.json 失败:', err);
      setErrorMessage(err instanceof Error ? err.message : t('taskRuntime.loadFailed'));
      setLoadingState('error');
      // 加载失败时保持禁用自动持久化，防止错误状态覆盖用户配置
      setConfigPersistenceReady(false);
      // 加载失败也要显示窗口（展示错误界面）
      showWindow();
    }
  };

  // 初始化
  useEffect(() => {
    if (initialized.current) return;
    initialized.current = true;

    // WebUI 模式从 localStorage 加载独立的外观 & 布局偏好
    if (!isTauri()) {
      const localAppearance = loadWebUIAppearance();
      if (localAppearance) {
        clearCustomAccents();
        localAppearance.customAccents?.forEach((a) => registerCustomAccent(a));
        useAppStore.setState({ customAccents: localAppearance.customAccents || [] });
      }
      useAppStore.setState(settingsOfThisBrowser({ appearance: localAppearance, layout: loadWebUILayout() }));
    }
    const { theme: initialTheme, accentColor: initialAccent } = useAppStore.getState();
    const mode = resolveThemeMode(initialTheme);
    applyTheme(mode, initialAccent);
    // 建窗时已开启 macOS 毛玻璃；首帧前就把原生外观对齐，避免窗口显示后闪一下系统外观。
    // 这里用的是 store 当前值：持久化配置要等 loadConfig 之后才写回 store，此时同步一次
    // 可能仍是默认浅色。配置落地后会再走一次同步（useWindowPreferences 监听 theme），
    // 窗口此时通常还没显示（showWindow 在路径检查之后），因此不会看到错误外观。
    void syncNativeWindowAppearance(initialTheme === 'system' ? null : mode);

    // 先检查程序路径，有问题就弹窗不继续加载
    const initApp = async () => {
      if (isTauri()) {
        try {
          const pathIssue = await invoke<string | null>('check_exe_path');
          if (pathIssue === 'patch_overlay') {
            log.warn('检测到目录残留增量更新包标记 changes.json（疑似手动覆盖解压增量包）');
            toast.warning(
              t(
                'badPath.patchOverlayToast',
                '检测到目录残留增量包文件（changes.json），请使用软件内自动更新或下载完整包覆盖，避免文件错乱。',
              ),
              { id: 'patch-overlay-warning', duration: 12000 },
            );
          } else if (pathIssue) {
            log.warn('检测到程序路径或运行目录问题:', pathIssue);
            setBadPathType(pathIssue as BadPathType);
            setShowBadPathModal(true);
            // 路径或运行目录有问题就不继续加载了，但仍需显示窗口以呈现错误界面
            showWindow();
            return;
          }
        } catch (err) {
          log.warn('检查程序路径失败:', err);
        }
      }

      // 路径没问题，继续加载 interface
      loadInterface();
    };

    initApp();
  }, []);

  // 检查 VC++ 运行库缺失（在加载完成后检查）
  const checkVCRedistMissing = useCallback(async () => {
    if (!isTauri()) return;

    try {
      const missing = await invoke<boolean>('check_vcredist_missing');
      if (missing) {
        log.warn('检测到 VC++ 运行库缺失');
        setShowVCRedistModal(true);
      }
    } catch (err) {
      log.warn('检查 VC++ 运行库缺失失败:', err);
    }
  }, []);
  return {
    loadInterface, errorMessage, versionWarning, setVersionWarning,
    showVCRedistModal, setShowVCRedistModal, showBadPathModal, badPathType,
  };
}
