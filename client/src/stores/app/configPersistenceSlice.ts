import i18n, { setLanguage as setI18nLanguage } from '@/i18n';
import { toast } from 'sonner';
import {
  refreshConfiguration,
  resetLockedConfigSecrets as resetLockedConfigSecretsApi,
  saveConfig,
} from '@/services/configService';
import { remapLegacyChannelIds } from '@/utils/lockedSecrets';
import {
  deleteCredential,
  getCredentialStatus,
  setCredential,
  type CredentialStatus,
} from '@/services/credentialService';
import { applyTheme, resolveThemeMode } from '@/themes';
import type { ExternalNotificationConfig, MirrorChyanSettings, MxuConfig, SavedTask } from '@/types/config';
import { defaultMirrorChyanSettings, normalizeAutoUpdateInterval } from '@/types/config';
import type { OptionValue, ProjectInterface } from '@/types/interface';
import { reconcileLegacyChannelSlots, serializeExternalNotificationSettings } from '@/utils/notificationConfig';
import { preparePasswordOptionValues } from '@/utils/passwordOptionValues';
import { loggers } from '@/utils/logger';
import { shallow } from 'zustand/shallow';
import { getBackendAppearance, getBackendLayout } from '@/services/appearanceStorage';
import { isTauri } from '@/utils/paths';
import { saveLastPage } from '@/utils/pageMemory';
import { cacheTaskEnabledForController } from '@/utils/taskControllerCache';
import type { AppState } from '../types';
import type { AppStore } from './storeTypes';
import {
  clampHdrBrightness,
  normalizeHdrCaptureMode,
  syncHdrCaptureSettings,
  syncMinimizeToTray,
} from './overlayAndWindowSlice';
import { prepareConfigImport } from './configImport';

function persistOptionValues(
  optionValues: Record<string, OptionValue>,
  pi: ProjectInterface | null,
): Record<string, OptionValue> {
  if (!pi?.option) return optionValues;
  return preparePasswordOptionValues(optionValues, pi.option);
}

/** 把 Rust 凭据状态转换成可持久化的非敏感元数据。 */
function mirrorChyanMetadata(status: CredentialStatus): Partial<MirrorChyanSettings> {
  return {
    cdkConfigured: status.cdkConfigured,
    cdkLast4: status.cdkLast4,
    githubPatConfigured: status.githubPatConfigured,
    githubPatLast4: status.githubPatLast4,
    credentialStorage: status.storage === 'os' ? 'os' : undefined,
    credentialVersion: status.credentialVersion,
  };
}

function canPersistConfig(state: AppState): state is AppState & { projectInterface: ProjectInterface } {
  return Boolean(
    state.configPersistenceReady &&
      state.projectInterface?.name &&
      (!isTauri() || (state.dataPath && state.dataPath !== '.')),
  );
}

// 每个 Store 独立持有保存队列和凭据迁移状态，避免切片反向依赖入口。
export function createConfigPersistence(getState: AppStore['getState']) {
  /** 旧配置中的凭据字段。迁移失败时必须原样保留，供下次启动重试。 */
  const LEGACY_CREDENTIAL_KEYS = ['cdk', 'cdkEncrypted', 'githubPat', 'githubPatEncrypted'] as const;
  let legacyCredentialFields: Record<string, unknown> = {};

  function loadMirrorChyanSettings(saved: MxuConfig['settings']['mirrorChyan']): MirrorChyanSettings {
    legacyCredentialFields = {};
    if (!saved) return { ...defaultMirrorChyanSettings };
    // 迁移失败时旧配置里可能仍残留明/密文字段；绝不把它们放进 Zustand，
    // 只保留非敏感元数据，具体状态通过 credential_status 命令查询。
    const savedRaw = saved as unknown as Record<string, unknown>;
    const safe: Record<string, unknown> = { ...savedRaw };
    for (const key of LEGACY_CREDENTIAL_KEYS) {
      if (savedRaw[key] !== undefined) {
        legacyCredentialFields[key] = savedRaw[key];
      }
      delete safe[key];
    }
    return {
      ...defaultMirrorChyanSettings,
      ...safe,
      autoUpdate: safe.autoUpdate !== false,
      autoCheckIntervalMinutes: normalizeAutoUpdateInterval(
        safe.autoCheckIntervalMinutes as number | undefined,
      ),
    } as typeof defaultMirrorChyanSettings;
  }

  /** 生成配置时只允许这些字段落盘，彻底杜绝旧明/密文字段被重新写回。 */
  function persistableMirrorChyanSettings(settings: MirrorChyanSettings): MirrorChyanSettings {
    const persisted: Record<string, unknown> = {
      channel: settings.channel,
      autoUpdate: settings.autoUpdate !== false,
      autoCheckIntervalMinutes: normalizeAutoUpdateInterval(settings.autoCheckIntervalMinutes),
      cdkConfigured: settings.cdkConfigured,
      cdkLast4: settings.cdkLast4,
      githubPatConfigured: settings.githubPatConfigured,
      githubPatLast4: settings.githubPatLast4,
      credentialStorage: settings.credentialStorage,
      credentialVersion: settings.credentialVersion,
      customMirrors: settings.customMirrors,
      customMirrorsOnly: settings.customMirrorsOnly,
    };
    // 迁移失败（例如系统凭据库不可用）时，旧字段必须保留在配置里，
    // 否则一次自动保存就会把用户尚未迁移的凭据抹掉。
    for (const key of LEGACY_CREDENTIAL_KEYS) {
      if (key in legacyCredentialFields) {
        persisted[key] = legacyCredentialFields[key];
      }
    }
    return persisted as unknown as MirrorChyanSettings;
  }

  /** 标记当前是否正在应用 importConfig，防止配置导入反向触发自动保存造成多端乒乓死循环 */
  let _isImportingConfig = false;
  /** 上一次已加载或已成功持久化的 MxuConfig 序列化快照，用于拦截无持久化变更的无效保存 */
  let _lastPersistedConfigJson: string | null = null;
  /** 防抖保存定时器句柄（仅在有待触发定时器时非空） */
  let saveTimeout: ReturnType<typeof setTimeout> | null = null;
  /** 当前在途的串行配置落盘 Promise，供并发保存合并与重启/凭据修改等待 */
  let _activeConfigSave: Promise<boolean> | null = null;
  /** 是否有立即刷盘请求等待在途保存结束后接续落盘最新快照 */
  let _queuedImmediateFlush = false;
  // A fast off/on during another write must still revoke the host's previous grant.
  // Retain only revocations, never replay an outdated enable or recipient list.
  let queuedMute: { fertilizer: boolean; automatic: boolean } | null = null;
  /** 持久化基线世代号：重置或重新导入配置时递增，避免旧异步保存回写基线 */
  let _configPersistenceGeneration = 0;

  function createConfigPersistenceSlice(set: AppStore['setState'], get: AppStore['getState']) {
    return {
      // 启动流程完成前禁止落盘，避免空状态覆盖已有配置
      configPersistenceReady: false,
      setConfigPersistenceReady: (ready) => set({ configPersistenceReady: ready }),

      lockedSecrets: [],
      secretStoreError: null,
      setLockedSecretStatus: (status) =>
        set({
          lockedSecrets: status.lockedSecrets,
          secretStoreError: status.storeError ?? null,
        }),
      applyLegacyChannelIdRemap: (remap) => {
        const prevImporting = _isImportingConfig;
        _isImportingConfig = true;
        try {
          set((state) => {
            if (remap.size === 0) return state;
            const configs = state.externalNotification.configs;
            const next = remapLegacyChannelIds(configs, remap);
            if (next.every((config, index) => config === configs[index])) return state;
            return { externalNotification: { ...state.externalNotification, configs: next } };
          });
        } finally {
          _isImportingConfig = prevImporting;
        }
      },
      resetLockedConfigSecrets: async () => {
        await flushPendingConfigBeforeCredentialChange();
        try {
          const currentState = get();
          const opened = await resetLockedConfigSecretsApi(
            currentState.dataPath,
            currentState.projectInterface?.name,
          );
          set({
            lockedSecrets: opened.lockedSecrets,
            secretStoreError: opened.storeError ?? null,
          });
          get().importConfig(opened.config, { preserveLocalState: true });
          return true;
        } catch (err) {
          loggers.config.error('重置已锁定加密配置失败:', err);
          let detail = '';
          if (err instanceof Error) {
            detail = err.message;
          } else if (typeof err === 'string') {
            detail = err;
          }
          toast.error(detail.trim() || i18n.t('config.resetLockedSecretsFailed'));
          return false;
        }
      },

      // 配置导入
      importConfig: (config, options) => {
        // 若此前仅因非持久化运行态（如 isRunning）挂起了防抖定时器，在导入前先行清理
        if (saveTimeout && !hasPendingConfigSave()) {
          clearTimeout(saveTimeout);
          saveTimeout = null;
        }
        const {
          nextStoreState,
          preserveLocal,
          migratedFlows,
          effectiveTheme,
          effectiveAccentColor,
          effectiveLanguage,
        } = prepareConfigImport(get, config, loadMirrorChyanSettings, options);

        _isImportingConfig = true;
        try {
          set(nextStoreState);
          _configPersistenceGeneration++;
          queuedMute = null;
          // 仅桌面冷启动写回迁移结果，热同步不反向触发保存。
          const persistMigration = migratedFlows.length > 0 && !preserveLocal && isTauri();
          _lastPersistedConfigJson = !persistMigration && get().projectInterface?.name
            ? JSON.stringify(generateConfig())
            : null;
        } finally {
          _isImportingConfig = false;
        }

        // 应用主题（包括强调色）
        const mode = resolveThemeMode(effectiveTheme);
        applyTheme(mode, effectiveAccentColor);
        setI18nLanguage(effectiveLanguage);

        // 同步托盘设置到后端（仅 Tauri 环境）
        const minimizeToTray = config.settings.minimizeToTray ?? false;
        syncMinimizeToTray(minimizeToTray).catch((err) => {
          loggers.app.error('同步托盘设置失败:', err);
        });

        // 同步 Windows HDR 画面兼容设置到后端原子配置（仅 Tauri 环境）
        const loadedHdrMode = normalizeHdrCaptureMode(config.settings.hdrCaptureMode);
        const loadedHdrBrightness = clampHdrBrightness(config.settings.hdrBrightness);
        syncHdrCaptureSettings(loadedHdrMode, loadedHdrBrightness).catch((err) => {
          loggers.app.warn('同步 HDR 采集设置失败:', err);
        });
        return migratedFlows;
      },

      // MirrorChyan 更新设置
      // 完整 CDK / PAT 只写入操作系统凭据库；这里仅保存状态与末四位等元数据。
      mirrorChyanSettings: defaultMirrorChyanSettings,
      credentialStatus: null,
      refreshCredentialStatus: async () => {
        try {
          const status = await getCredentialStatus();
          set((state) => ({
            credentialStatus: status,
            mirrorChyanSettings: {
              ...state.mirrorChyanSettings,
              ...mirrorChyanMetadata(status),
            },
          }));
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          loggers.app.warn('读取系统凭据状态失败', error);
          set((state) => ({
            credentialStatus: {
              storage: 'unavailable',
              available: false,
              cdkConfigured: state.mirrorChyanSettings.cdkConfigured ?? false,
              cdkLast4: state.mirrorChyanSettings.cdkLast4,
              githubPatConfigured: state.mirrorChyanSettings.githubPatConfigured ?? false,
              githubPatLast4: state.mirrorChyanSettings.githubPatLast4,
              credentialVersion: state.mirrorChyanSettings.credentialVersion ?? 0,
              legacyPending: false,
              error: message,
            },
          }));
        }
      },
      saveMirrorChyanCdk: async (cdk) => {
        const trimmed = cdk.trim();
        if (!trimmed) throw new Error('CDK 不能为空');
        await flushPendingConfigBeforeCredentialChange();
        const status = await setCredential('cdk', trimmed);
        delete legacyCredentialFields.cdk;
        delete legacyCredentialFields.cdkEncrypted;
        set((state) => ({
          credentialStatus: status,
          mirrorChyanSettings: { ...state.mirrorChyanSettings, ...mirrorChyanMetadata(status) },
        }));
      },
      clearMirrorChyanCdk: async () => {
        await flushPendingConfigBeforeCredentialChange();
        const status = await deleteCredential('cdk');
        delete legacyCredentialFields.cdk;
        delete legacyCredentialFields.cdkEncrypted;
        set((state) => ({
          credentialStatus: status,
          mirrorChyanSettings: { ...state.mirrorChyanSettings, ...mirrorChyanMetadata(status) },
        }));
      },
      saveMirrorChyanGithubPat: async (githubPat) => {
        const trimmed = githubPat.trim();
        if (!trimmed) throw new Error('GitHub Token 不能为空');
        await flushPendingConfigBeforeCredentialChange();
        const status = await setCredential('githubPat', trimmed);
        delete legacyCredentialFields.githubPat;
        delete legacyCredentialFields.githubPatEncrypted;
        set((state) => ({
          credentialStatus: status,
          mirrorChyanSettings: { ...state.mirrorChyanSettings, ...mirrorChyanMetadata(status) },
        }));
      },
      clearMirrorChyanGithubPat: async () => {
        await flushPendingConfigBeforeCredentialChange();
        const status = await deleteCredential('githubPat');
        delete legacyCredentialFields.githubPat;
        delete legacyCredentialFields.githubPatEncrypted;
        set((state) => ({
          credentialStatus: status,
          mirrorChyanSettings: { ...state.mirrorChyanSettings, ...mirrorChyanMetadata(status) },
        }));
      },
      setMirrorChyanAutoUpdate: (autoUpdate) => set((state) => ({ mirrorChyanSettings: { ...state.mirrorChyanSettings, autoUpdate } })),
      setMirrorChyanAutoCheckInterval: (minutes) => set((state) => ({ mirrorChyanSettings: { ...state.mirrorChyanSettings, autoCheckIntervalMinutes: normalizeAutoUpdateInterval(minutes) } })),
      setMirrorChyanChannel: (channel) =>
        set((state) => ({
          mirrorChyanSettings: { ...state.mirrorChyanSettings, channel },
        })),
      setMirrorChyanCustomMirrors: (customMirrors) =>
        set((state) => ({
          mirrorChyanSettings: {
            ...state.mirrorChyanSettings,
            customMirrors: customMirrors.length > 0 ? customMirrors : undefined,
          },
        })),
      setMirrorChyanCustomMirrorsOnly: (only) =>
        set((state) => ({
          mirrorChyanSettings: {
            ...state.mirrorChyanSettings,
            customMirrorsOnly: only ? true : undefined,
          },
        })),

      // 多账号统计隔离（默认开启；关闭后统一写入默认记录）
      multiAccountStats: true,
      setMultiAccountStats: (enabled) => {
        if (get().multiAccountStats === enabled) return;
        set({ multiAccountStats: enabled });
        // 立即落盘并在桌面端广播统计刷新事件，避免 500ms 防抖窗口内切页或独立悬浮窗读到旧磁盘配置。
        void flushSaveConfigAsync()
          .then(() => {
            if (!isTauri()) return;
            return import('@tauri-apps/api/event').then(({ emit }) =>
              emit('fishing-stats-changed', { multiAccountStats: enabled }),
            );
          })
          .catch(() => {});
      },
    } satisfies Partial<AppState>;
  }

  // 生成配置用于保存
  function generateConfig(): MxuConfig {
    const state = getState();
    const pi = state.projectInterface;
    const isWebUI = !isTauri();
    const persistTasks = (tasks: SavedTask[]): SavedTask[] =>
      tasks.map((t) => ({
        ...t,
        optionValues: persistOptionValues(t.optionValues, pi),
      }));
    return {
      version: '1.0',
      instances: state.instances.map((inst) => ({
        id: inst.id,
        name: inst.name,
        controllerId: inst.controllerId,
        resourceId: inst.resourceId,
        controllerName: inst.controllerName,
        resourceName: inst.resourceName,
        savedDevice: inst.savedDevice,
        tasks: persistTasks(
          inst.selectedTasks.map((t) => ({
            id: t.id,
            taskName: t.taskName,
            customName: t.customName,
            enabled: t.enabled,
            enabledByController: cacheTaskEnabledForController(
              t.enabledByController,
              inst.controllerName,
              t.enabled,
            ),
            optionValues: t.optionValues,
            expanded: t.expanded,
            collapsedOptions: t.collapsedOptions,
          })),
        ),
        schedulePolicies: inst.schedulePolicies,
        preActions: inst.preActions ?? (isWebUI ? [] : undefined),
      })),
      // WebUI 模式下保留后端原始的外观 & 布局设置，避免覆盖桌面端偏好
      ...(() => {
        const ba = isWebUI ? getBackendAppearance() : undefined;
        const bl = isWebUI ? getBackendLayout() : undefined;
        return {
          settings: {
            theme: ba?.theme ?? state.theme,
            accentColor: ba?.accentColor ?? state.accentColor,
            language: ba?.language ?? state.language,
            backgroundImage: ba?.backgroundImage ?? state.backgroundImage,
            backgroundOpacity: ba?.backgroundOpacity ?? state.backgroundOpacity,
            winterSnowEnabled: isWebUI ? ba?.winterSnowEnabled : state.winterSnowEnabled,
            backgroundBlur: ba?.backgroundBlur ?? state.backgroundBlur,
            confirmBeforeDelete: state.confirmBeforeDelete,
            interfaceMotionEnabled: state.interfaceMotionEnabled,
            gameServer: state.gameServer,
            maxLogsPerInstance: state.maxLogsPerInstance,
            autoClearLogsOnLaunch: state.autoClearLogsOnLaunch,
            logRetentionDays: state.logRetentionDays,
            logRetentionConfigured: state.logRetentionConfigured,
            lastLogCleanupAt: state.lastLogCleanupAt,
            lastCacheCleanupAt: state.lastCacheCleanupAt,
            helpImproveSoftware: state.helpImproveSoftware,
            helpImproveUsageTelemetry: state.helpImproveUsageTelemetry,
            helpImproveCoastalSamples: state.helpImproveCoastalSamples,
            windowSize: bl?.windowSize ?? state.windowSize,
            windowPosition: bl?.windowPosition ?? state.windowPosition,
            showOptionPreview: bl?.showOptionPreview ?? state.showOptionPreview,
            sidePanelExpanded: bl?.sidePanelExpanded ?? state.sidePanelExpanded,
            rightPanelWidth: bl?.rightPanelWidth ?? state.rightPanelWidth,
            rightPanelCollapsed: bl?.rightPanelCollapsed ?? state.rightPanelCollapsed,
            addTaskPanelHeight: bl?.addTaskPanelHeight ?? state.addTaskPanelHeight,
            connectionPanelExpanded: bl?.connectionPanelExpanded ?? state.connectionPanelExpanded,
            screenshotPanelExpanded: bl?.screenshotPanelExpanded,
            screenshotFrameRate: bl?.screenshotFrameRate,
            // 只持久化非敏感元数据；完整 CDK/PAT 存放在操作系统凭据库。
            // 这里使用白名单复制，确保旧版 cdk/cdkEncrypted/githubPat/... 不会回流。
            mirrorChyan: persistableMirrorChyanSettings(state.mirrorChyanSettings),
            proxy: state.proxySettings,
            welcomeShownHash: state.welcomeShownHash,
            devMode: state.devMode,
            debugOverlay: state.debugOverlay,
            tcpCompatMode: state.tcpCompatMode,
            explorationEnabled: state.explorationEnabled,
            exploration: state.explorationSettings,
            allowLanHttp: state.allowLanAccess,
            webServerEnabled: state.webServerEnabled,
            webServerPort: state.webServerPort,
            publicOrigin: state.publicOrigin.trim() || undefined,
            autoStartInstanceId: state.autoStartInstanceId,
            autoRunOnLaunch: state.autoRunOnLaunch,
            autoStartRemovedInstanceName: state.autoStartRemovedInstanceName,
            minimizeToTray: state.minimizeToTray,
            releaseWindowWhenIdle: state.releaseWindowWhenIdle,
            multiAccountStats: state.multiAccountStats,
            hdrCaptureMode: state.hdrCaptureMode,
            hdrBrightness: state.hdrBrightness,
            fishingOverlay: state.fishingOverlay,
            windowPinClickThrough: state.windowPin.clickThrough,
            windowPinOpacity: state.windowPin.opacity,
            onboardingCompleted: state.onboardingCompleted,
            setupVersion: state.setupVersion,
            preflightAcks: state.preflightAcks,
            externalNotification: serializeExternalNotificationSettings(state.externalNotification, state.lockedSecrets),
            preActionConnectDelaySec: state.preActionConnectDelaySec,
            hotkeys: state.hotkeys,
            minimap: state.minimapSettings,
          },
          customAccents: ba?.customAccents ?? state.customAccents,
        };
      })(),
      globalOptionValues: persistOptionValues(state.globalOptionValues, pi),
      recentlyClosed: state.recentlyClosed.map((rc) => ({
        ...rc,
        tasks: persistTasks(rc.tasks),
      })),
      interfaceTaskSnapshot: state.projectInterface?.task.map((t) => t.name) || [],
      newTaskNames: state.newTaskNames,
      lastActiveInstanceId: (() => {
        if (isWebUI) {
          const backendActiveId = getBackendLayout()?.lastActiveInstanceId;
          if (backendActiveId && state.instances.some((i) => i.id === backendActiveId)) {
            return backendActiveId;
          }
        }
        return state.activeInstanceId || undefined;
      })(),
      // 保存预设初始化标记
      presetInitialized: state.presetInitialized || undefined,
      nikkiPresetVersion: state.nikkiPresetVersion || undefined,
    };
  }

  function reloadAfterSecretChange(generation: number, expected: string) {
    return refreshConfiguration((config, status) => {
      if (generation !== _configPersistenceGeneration || JSON.stringify(generateConfig()) !== expected) {
        return false;
      }
      const state = getState();
      state.setLockedSecretStatus({ lockedSecrets: status.lockedSecrets, storeError: status.storeError });
      state.importConfig(config, { preserveLocalState: true });
      return true;
    });
  }

  // Only the outgoing snapshot uses the new recipient until the host confirms it.
  type Pairing = { draft: ExternalNotificationConfig; next: ExternalNotificationConfig };

  async function drainConfigSaveQueue(pairing?: Pairing): Promise<boolean> {
    let lastSaved = true;
    let lastFailedSnapshot: string | null = null;
    while (true) {
      _queuedImmediateFlush = false;
      const state = getState();
      if (!canPersistConfig(state)) {
        break;
      }
      const config = generateConfig();
      if (queuedMute) {
        const { fertilizer, automatic } = queuedMute;
        queuedMute = null;
        if (fertilizer && state.explorationSettings.AssistFertilizerReminder) {
          config.settings.exploration = { ...state.explorationSettings, AssistFertilizerReminder: false };
          _queuedImmediateFlush = true;
        }
        const delivery = config.settings.externalNotification?.delivery;
        if (automatic && delivery?.enable) {
          delivery.enable = false;
          _queuedImmediateFlush = true;
        }
      }
      const pending = pairing;
      pairing = undefined;
      const beforePairing = pending && JSON.stringify(config);
      if (pending) {
        const { configs, delivery } = state.externalNotification;
        config.settings.externalNotification = serializeExternalNotificationSettings({
          delivery,
          configs: configs.map(channel => channel === pending.draft ? pending.next : channel),
        });
      }
      const serialized = JSON.stringify(config);
      // Even identical re-pairings need a receipt. A previous response may have been lost.
      if (!pending && serialized === _lastPersistedConfigJson) {
        if (_queuedImmediateFlush) continue;
        break;
      }
      if (serialized === lastFailedSnapshot) {
        return false;
      }
      const hadLockedBeforeSave = state.lockedSecrets.length > 0;
      const hadStoreErrorBeforeSave = Boolean(state.secretStoreError);
      const generation = _configPersistenceGeneration;
      const rawRes = await saveConfig(state.dataPath, config, state.projectInterface.name);
      const res =
        rawRes && typeof rawRes === 'object'
          ? rawRes
          : { ok: rawRes !== false };
      if (!res.ok) {
        lastSaved = false;
        lastFailedSnapshot = serialized;
        if (
          res.errorKind === 'mixedKeyRejected' ||
          res.errorKind === 'lockedDeleteForbidden' ||
          res.errorKind === 'staleDegradedView'
        ) {
          if (res.errorKind === 'lockedDeleteForbidden') {
            toast.error(i18n.t('config.lockedDeleteForbidden'));
          } else if (res.errorKind === 'mixedKeyRejected') {
            toast.error(i18n.t('config.lockedMixedKeyRejected'));
          }
          try {
            if (!await reloadAfterSecretChange(generation, beforePairing ?? serialized)) return false;
            if (res.errorKind === 'staleDegradedView') {
              toast.info(i18n.t('config.staleDegradedViewReloaded'));
            }
          } catch (reloadErr) {
            loggers.config.warn('保存被锁定守卫拒绝后回滚配置失败:', reloadErr);
            if (res.errorKind === 'staleDegradedView') {
              toast.error(i18n.t('config.loadFailed'));
            }
          }
          return false;
        }
        // 若在途期间已有新修改/立即刷盘排队，继续循环排空最新快照；
        // 同一份失败快照会由上方的 `serialized === lastFailedSnapshot` 拦住，避免无限死循环重试。
        if (!_queuedImmediateFlush) {
          return false;
        }
        continue;
      }
      lastFailedSnapshot = null;
      if (pending && generation === _configPersistenceGeneration) {
        const latest = getState();
        if (latest.externalNotification.configs.includes(pending.draft)) {
          latest.updateExternalNotificationConfig(pending.draft.id, pending.next);
        } else {
          // A newer edit or deletion superseded this snapshot while it was in flight.
          _queuedImmediateFlush = true;
        }
      }
      const exitedDegraded =
        res.lockedSecrets !== undefined &&
        ((hadLockedBeforeSave && res.lockedSecrets.length === 0) ||
          (hadStoreErrorBeforeSave && !res.storeError));
      let persisted = serialized;
      if (res.lockedSecrets !== undefined && generation === _configPersistenceGeneration) {
        const latestState = getState();
        // 退出降级模式时等待重载成功后再清空锁定态，避免重载失败却误判已退出降级。
        if (!exitedDegraded) {
          latestState.setLockedSecretStatus({
            lockedSecrets: res.lockedSecrets,
            storeError: res.storeError ?? null,
          });
        }
        const remap = reconcileLegacyChannelSlots(
          config.settings.externalNotification?.configs ?? [],
          res.notificationChannelSlots,
        );
        if (remap.size) {
          latestState.applyLegacyChannelIdRemap(remap);
          persisted = JSON.stringify(config);
        }
      }
      if (generation === _configPersistenceGeneration) {
        _lastPersistedConfigJson = persisted;
        if (exitedDegraded) {
          try {
            await reloadAfterSecretChange(generation, _lastPersistedConfigJson);
          } catch (reloadErr) {
            loggers.config.warn('退出降级模式后重载配置失败:', reloadErr);
          }
        }
      }
      lastSaved = true;
      // 普通防抖保存写完后退出，让后续高频改动继续走 500ms 防抖；
      // 若在途期间收到显式 flush 请求，则继续循环一次合并落盘最新快照。
      if (!_queuedImmediateFlush) {
        break;
      }
    }
    return lastSaved;
  }

  function persistConfigIfDirty(
    _state: AppState & { projectInterface: ProjectInterface },
    options?: { immediate?: boolean; pairing?: Pairing },
  ): Promise<boolean> {
    if (_activeConfigSave) {
      if (options?.immediate) {
        _queuedImmediateFlush = true;
      }
      return _activeConfigSave;
    }
    const run = drainConfigSaveQueue(options?.pairing).finally(() => {
      if (_activeConfigSave === run) {
        _activeConfigSave = null;
        _queuedImmediateFlush = false;
      }
    });
    _activeConfigSave = run;
    return run;
  }

  async function commitPairedChannel(
    draft: ExternalNotificationConfig,
    next: ExternalNotificationConfig,
    current: () => boolean,
  ) {
    while (_activeConfigSave) await _activeConfigSave;
    const state = getState();
    const { configs } = state.externalNotification;
    if (!current() || !canPersistConfig(state) || state.lockedSecrets.length
      || !draft.id || next.id !== draft.id || next.type !== draft.type
      || !configs.includes(draft) || configs.filter(c => c.id === draft.id).length !== 1) return false;
    await persistConfigIfDirty(state, { pairing: { draft, next } });
    const latest = getState();
    return !latest.lockedSecrets.length && latest.externalNotification.configs.includes(next);
  }

  // 防抖保存配置
  function debouncedSaveConfig() {
    if (saveTimeout) {
      clearTimeout(saveTimeout);
    }
    saveTimeout = setTimeout(() => {
      saveTimeout = null;
      const state = getState();
      // 仅在初始化完成后持久化，避免启动早期误覆盖用户配置
      if (!canPersistConfig(state)) return;

      void persistConfigIfDirty(state, { immediate: true });
    }, 500);
  }

  function subscribe(store: AppStore) {
    store.subscribe(
      (state) => state.configPersistenceReady,
      (ready) => {
        if (!ready) {
          if (saveTimeout) {
            clearTimeout(saveTimeout);
            saveTimeout = null;
          }
          _configPersistenceGeneration++;
          queuedMute = null;
          _queuedImmediateFlush = false;
          _lastPersistedConfigJson = null;
        }
      },
    );

    // 页面记忆：浏览器 Web 端把根页面记入 sessionStorage，仅同一标签页 F5 刷新后恢复；
    // 桌面 Tauri 端与关闭重开标签页不持久化，始终回到默认主界面。
    store.subscribe(
      (state) => state.currentPage,
      (page) => saveLastPage(page),
    );

    // 订阅需要保存的状态变化
    // WebUI 模式下外观、布局及当前选中的 Tab 已独立存 localStorage，不参与 config 保存订阅
    store.subscribe(
      (state) => {
        const isWebUI = !isTauri();
        return {
          instances: state.instances,
          globalOptionValues: state.globalOptionValues,
          ...(!isWebUI && {
            activeInstanceId: state.activeInstanceId,
            theme: state.theme,
            accentColor: state.accentColor,
            language: state.language,
            backgroundImage: state.backgroundImage,
            backgroundOpacity: state.backgroundOpacity,
            winterSnowEnabled: state.winterSnowEnabled,
            backgroundBlur: state.backgroundBlur,
            customAccents: state.customAccents,
            windowSize: state.windowSize,
            windowPosition: state.windowPosition,
            showOptionPreview: state.showOptionPreview,
            sidePanelExpanded: state.sidePanelExpanded,
            rightPanelWidth: state.rightPanelWidth,
            rightPanelCollapsed: state.rightPanelCollapsed,
            addTaskPanelHeight: state.addTaskPanelHeight,
            connectionPanelExpanded: state.connectionPanelExpanded,
          }),
          confirmBeforeDelete: state.confirmBeforeDelete,
          interfaceMotionEnabled: state.interfaceMotionEnabled,
          gameServer: state.gameServer,
          maxLogsPerInstance: state.maxLogsPerInstance,
          autoClearLogsOnLaunch: state.autoClearLogsOnLaunch,
          logRetentionDays: state.logRetentionDays,
          logRetentionConfigured: state.logRetentionConfigured,
          lastLogCleanupAt: state.lastLogCleanupAt,
          lastCacheCleanupAt: state.lastCacheCleanupAt,
          helpImproveSoftware: state.helpImproveSoftware,
          helpImproveUsageTelemetry: state.helpImproveUsageTelemetry,
          helpImproveCoastalSamples: state.helpImproveCoastalSamples,
          // Credential metadata is already persisted by the host.
          channel: state.mirrorChyanSettings.channel,
          autoUpdate: state.mirrorChyanSettings.autoUpdate,
          autoCheckIntervalMinutes: state.mirrorChyanSettings.autoCheckIntervalMinutes,
          customMirrors: state.mirrorChyanSettings.customMirrors,
          customMirrorsOnly: state.mirrorChyanSettings.customMirrorsOnly,
          proxySettings: state.proxySettings,
          welcomeShownHash: state.welcomeShownHash,
          devMode: state.devMode,
          debugOverlay: state.debugOverlay,
          tcpCompatMode: state.tcpCompatMode,
          explorationEnabled: state.explorationEnabled,
          explorationSettings: state.explorationSettings,
          allowLanAccess: state.allowLanAccess,
          webServerEnabled: state.webServerEnabled,
          webServerPort: state.webServerPort,
          autoStartInstanceId: state.autoStartInstanceId,
          autoRunOnLaunch: state.autoRunOnLaunch,
          autoStartRemovedInstanceName: state.autoStartRemovedInstanceName,
          minimizeToTray: state.minimizeToTray,
          releaseWindowWhenIdle: state.releaseWindowWhenIdle,
          multiAccountStats: state.multiAccountStats,
          hdrCaptureMode: state.hdrCaptureMode,
          hdrBrightness: state.hdrBrightness,
          fishingOverlay: state.fishingOverlay,
          windowPinClickThrough: state.windowPin.clickThrough,
          windowPinOpacity: state.windowPin.opacity,
          onboardingCompleted: state.onboardingCompleted,
          setupVersion: state.setupVersion,
          preflightAcks: state.preflightAcks,
          externalNotification: state.externalNotification,
          hotkeys: state.hotkeys,
          minimapSettings: state.minimapSettings,
          recentlyClosed: state.recentlyClosed,
          newTaskNames: state.newTaskNames,
          presetInitialized: state.presetInitialized,
          nikkiPresetVersion: state.nikkiPresetVersion,
        };
      },
      (next, previous) => {
        if (_isImportingConfig) return;
        const fertilizer = next.explorationSettings.AssistFertilizerReminder;
        const automatic = next.externalNotification.delivery.enable;
        if (fertilizer !== previous.explorationSettings.AssistFertilizerReminder ||
            automatic !== previous.externalNotification.delivery.enable) {
          if (_activeConfigSave && canPersistConfig(getState()) && (!fertilizer || !automatic)) {
            queuedMute = {
              fertilizer: !fertilizer || Boolean(queuedMute?.fertilizer),
              automatic: !automatic || Boolean(queuedMute?.automatic),
            };
          }
          flushSaveConfig();
          return;
        }
        debouncedSaveConfig();
      },
      { equalityFn: shallow },
    );
  }

  /**
   * 当前是否存在防抖窗口内尚未落盘的有效配置改动，或已有异步保存正在落盘途中
   * （排除仅 isRunning 等非持久化变动）。
   */
  function hasPendingConfigSave(): boolean {
    if (_activeConfigSave !== null) return true;
    if (!saveTimeout) return false;
    const state = getState();
    if (!canPersistConfig(state)) return false;
    return JSON.stringify(generateConfig()) !== _lastPersistedConfigJson;
  }

  /**
   * 取消待执行的防抖定时器并返回待落盘的脏配置快照；无待保存脏改动时返回 null。
   * 供浏览器 beforeunload 使用，避免无改动刷新/关闭网页时覆盖后端配置。
   */
  function flushPendingConfig(): MxuConfig | null {
    if (!saveTimeout && _activeConfigSave === null) return null;
    if (saveTimeout) {
      clearTimeout(saveTimeout);
      saveTimeout = null;
    }
    const state = getState();
    if (!canPersistConfig(state)) return null;
    const config = generateConfig();
    const serialized = JSON.stringify(config);
    if (serialized === _lastPersistedConfigJson) return null;
    _lastPersistedConfigJson = serialized;
    return config;
  }

  /**
   * 立即将当前状态序列化为 MxuConfig（不触发防抖保存）。
   * 供需要同步获取完整快照的场景使用。
   * 返回 null 表示当前状态不满足保存条件。
   */
  function flushConfig(): MxuConfig | null {
    const state = getState();
    if (!state.configPersistenceReady) return null;
    if (!state.projectInterface?.name) return null;
    return generateConfig();
  }

  /**
   * 在写入/删除系统凭据前把尚未落盘的防抖配置与在途写盘全部同步到后端，
   * 避免 Rust 侧基于旧内存快照写回配置时覆盖刚刚修改的其他设置。
   */
  async function flushPendingConfigBeforeCredentialChange(): Promise<void> {
    if (!saveTimeout && _activeConfigSave === null) return;
    if (saveTimeout) {
      clearTimeout(saveTimeout);
      saveTimeout = null;
    }
    const state = getState();
    if (!canPersistConfig(state)) {
      if (_activeConfigSave) {
        await _activeConfigSave;
      }
      return;
    }
    await persistConfigIfDirty(state, { immediate: true });
  }

  /**
   * 取消待执行的防抖保存并立即执行一次保存（仅在存在未落盘脏改动时写入）。
   * 供 beforeunload 等需要确保最新状态落盘的场景使用。
   */
  function flushSaveConfig(): void {
    if (saveTimeout) {
      clearTimeout(saveTimeout);
      saveTimeout = null;
    }
    const state = getState();
    if (!canPersistConfig(state)) return;
    void persistConfigIfDirty(state, { immediate: true });
  }

  /**
   * 取消待执行的防抖保存并等待本次配置（含已在途写盘）全部落盘完成。
   * 供重启前使用，避免刚修改的端口等设置在 500ms 防抖窗口或异步写盘途中被进程退出打断。
   */
  async function flushSaveConfigAsync(): Promise<void> {
    if (saveTimeout) {
      clearTimeout(saveTimeout);
      saveTimeout = null;
    }
    const state = getState();
    if (!canPersistConfig(state)) {
      if (_activeConfigSave) {
        await _activeConfigSave;
      }
      return;
    }
    if (!(await persistConfigIfDirty(state, { immediate: true }))) {
      throw new Error('Failed to persist host configuration');
    }
  }
  return {
    createConfigPersistenceSlice,
    commitPairedChannel,
    subscribe,
    hasPendingConfigSave,
    flushPendingConfig,
    flushConfig,
    flushSaveConfig,
    flushSaveConfigAsync,
  };
}
