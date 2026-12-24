import { getInterfaceLangKey, setLanguage as setI18nLanguage } from '@/i18n';
import { maaService } from '@/services/maaService';
import { isTelemetryBlockedByBuild, setTelemetryEnabled } from '@/services/telemetryService';
import {
  type AccentColor,
  applyTheme,
  registerCustomAccent,
  resolveThemeMode,
  unregisterCustomAccent,
} from '@/themes';
import {
  DEFAULT_MAX_LOGS_PER_INSTANCE,
} from '@/types/config';
import { loggers } from '@/utils/logger';
import { normalizeExplorationSettings } from '@/types/exploration';
import { clampBackgroundBlur, DEFAULT_BACKGROUND_BLUR } from '@/utils/wallpaper';
import { patchWebUIAppearance, patchWebUILayout } from '@/services/appearanceStorage';
import { isTauri } from '@/utils/paths';
import { moveItem } from '../helpers';
import { persistRuntimeLogs } from '@/utils/runtimeLogPersistence';
import { DEFAULT_LOG_RETENTION_DAYS, VALID_LOG_RETENTION_DAYS } from '@/utils/storagePolicy';
import type { AppState } from '../types';
import type { AppStore } from './storeTypes';
import { lookupInterfaceI18n, syncPresetInstanceNames } from './interfaceI18n';

export function createPreferencesSlice(set: AppStore['setState'], get: AppStore['getState']) {
  return {
    // 主题和语言
    theme: 'light',
    accentColor: 'quece',
    language: 'system',
    backgroundImage: undefined,
    backgroundOpacity: 50,
    winterSnowEnabled: true,
    backgroundBlur: DEFAULT_BACKGROUND_BLUR,
    confirmBeforeDelete: false,
    interfaceMotionEnabled: true,
    gameServer: 'cn',
    maxLogsPerInstance: DEFAULT_MAX_LOGS_PER_INSTANCE,
    autoClearLogsOnLaunch: true,
    logRetentionDays: DEFAULT_LOG_RETENTION_DAYS,
    logRetentionConfigured: false,
    lastLogCleanupAt: 0,
    lastCacheCleanupAt: 0,
    helpImproveSoftware: true,
    helpImproveUsageTelemetry: true,
    helpImproveCoastalSamples: true,
    customAccents: [],
    setTheme: (theme) => {
      set({ theme });
      const mode = resolveThemeMode(theme);
      applyTheme(mode, get().accentColor);
      if (!isTauri()) patchWebUIAppearance({ theme });
    },
    setAccentColor: (accent) => {
      set({ accentColor: accent });
      const { theme } = get();
      const mode = resolveThemeMode(theme);
      applyTheme(mode, accent);
      if (!isTauri()) patchWebUIAppearance({ accentColor: accent });
    },
    setLanguage: (lang) => {
      setI18nLanguage(lang);
      const langKey = getInterfaceLangKey(lang);
      set((state) => ({
        language: lang,
        instances: syncPresetInstanceNames(
          state.instances,
          state.projectInterface,
          state.interfaceTranslations,
          langKey,
        ),
      }));
      if (!isTauri()) patchWebUIAppearance({ language: lang });
    },
    setBackgroundImage: (path) => {
      set({ backgroundImage: path });
      if (!isTauri()) patchWebUIAppearance({ backgroundImage: path });
    },
    setWinterSnowEnabled: (enabled) => {
      set({ winterSnowEnabled: enabled });
      if (!isTauri()) patchWebUIAppearance({ winterSnowEnabled: enabled });
    },
    setBackgroundEffects: (opacity, blur) => {
      const effects = {
        backgroundOpacity: Math.round(Math.max(0, Math.min(100, opacity)) * 100) / 100,
        backgroundBlur: Math.round(clampBackgroundBlur(blur) * 100) / 100,
      };
      set(effects);
      if (!isTauri()) patchWebUIAppearance(effects);
    },
    setConfirmBeforeDelete: (enabled) => set({ confirmBeforeDelete: enabled }),
    setInterfaceMotionEnabled: (enabled) => set({ interfaceMotionEnabled: enabled }),
    setGameServer: (gameServer) => set({ gameServer }),
    setMaxLogsPerInstance: (value) => {
      set({
        maxLogsPerInstance: Math.max(100, Math.min(10000, Math.floor(value))),
      });
      const state = get();
      persistRuntimeLogs(state.instanceLogs, state.maxLogsPerInstance);
    },
    setAutoClearLogsOnLaunch: (enabled) => {
      set({ autoClearLogsOnLaunch: enabled });
    },
    setLogRetentionDays: (days) => {
      if ((VALID_LOG_RETENTION_DAYS as readonly number[]).includes(days)) {
        set({ logRetentionDays: days, logRetentionConfigured: true, lastLogCleanupAt: 0 });
      }
    },
    setLastLogCleanupAt: (timestamp) => set({ lastLogCleanupAt: timestamp }),
    setLastCacheCleanupAt: (timestamp) => set({ lastCacheCleanupAt: timestamp }),
    setHelpImproveSoftware: (enabled) => {
      // 调试 / 开发版本强制关闭，忽略开启请求
      const blocked = isTelemetryBlockedByBuild(get().projectInterface);
      const next = blocked ? false : enabled;
      set({ helpImproveSoftware: next });
      setTelemetryEnabled(next, false);
    },
    setHelpImproveUsageTelemetry: (enabled) => {
      const blocked = isTelemetryBlockedByBuild(get().projectInterface);
      set({ helpImproveUsageTelemetry: blocked ? false : enabled });
    },
    setHelpImproveCoastalSamples: (enabled) => {
      const blocked = isTelemetryBlockedByBuild(get().projectInterface);
      set({ helpImproveCoastalSamples: blocked ? false : enabled });
    },
    setAllHelpImprove: (enabled) => {
      const blocked = isTelemetryBlockedByBuild(get().projectInterface);
      const next = blocked ? false : enabled;
      set({
        helpImproveSoftware: next,
        helpImproveUsageTelemetry: next,
        helpImproveCoastalSamples: next,
      });
      setTelemetryEnabled(next, false);
    },
    addCustomAccent: (accent) => {
      set((state) => ({
        customAccents: [...state.customAccents, accent],
      }));
      registerCustomAccent(accent);
      const { theme, accentColor } = get();
      if (accentColor === accent.name) {
        const mode = resolveThemeMode(theme);
        applyTheme(mode, accent.name);
      }
      if (!isTauri()) patchWebUIAppearance({ customAccents: get().customAccents });
    },
    updateCustomAccent: (id, accent) => {
      const oldAccent = get().customAccents.find((a) => a.id === id);
      set((state) => ({
        customAccents: state.customAccents.map((a) => (a.id === id ? accent : a)),
      }));
      if (oldAccent) {
        unregisterCustomAccent(oldAccent.name);
      }
      registerCustomAccent(accent);
      const { theme, accentColor } = get();
      if (accentColor === accent.name) {
        const mode = resolveThemeMode(theme);
        applyTheme(mode, accent.name);
      }
      if (!isTauri()) patchWebUIAppearance({ customAccents: get().customAccents });
    },
    removeCustomAccent: (id) => {
      const accent = get().customAccents.find((a) => a.id === id);
      if (accent) {
        unregisterCustomAccent(accent.name);
        set((state) => ({
          customAccents: state.customAccents.filter((a) => a.id !== id),
        }));
        const { theme, accentColor } = get();
        if (accentColor === accent.name) {
          const defaultAccent: AccentColor = 'quece';
          set({ accentColor: defaultAccent });
          const mode = resolveThemeMode(theme);
          applyTheme(mode, defaultAccent);
          if (!isTauri()) patchWebUIAppearance({ accentColor: defaultAccent });
        }
        if (!isTauri()) patchWebUIAppearance({ customAccents: get().customAccents });
      }
    },
    reorderCustomAccents: (oldIndex, newIndex) => {
      set((state) => ({ customAccents: moveItem(state.customAccents, oldIndex, newIndex) }));
      if (!isTauri()) patchWebUIAppearance({ customAccents: get().customAccents });
    },

    // 快捷键设置（默认：F10 开始任务，F11 结束任务，F9 开关自动对话）
    hotkeys: {
      startTasks: 'F10',
      stopTasks: 'F11',
      toggleDialogue: 'F9',
    },
    setHotkeys: (hotkeys) => set({ hotkeys }),

    // 独立透明悬浮小地图配置
    minimapSettings: {
      enabled: false,
      autoShow: true,
      width: 300,
      height: 300,
      opacity: 0.88,
      viewMode: 'follow',
      zoom: 1.5,
      editHotkey: 'Alt+Shift+M',
      windowMode: 'overlay',
      allowCapture: false,
    },
    updateMinimapSettings: (patch) =>
      set((state) => ({ minimapSettings: { ...state.minimapSettings, ...patch } })),

    // 全局快捷键注册失败信息（不落盘，仅本次运行）
    globalHotkeyError: null,
    setGlobalHotkeyError: (err) => set({ globalHotkeyError: err }),

    // 当前页面（浏览器端刷新后会等 interface 加载完成再恢复 sessionStorage 中的页面）
    currentPage: 'main',
    setCurrentPage: (page) => set({ currentPage: page }),

    settingsTargetSection: null,
    setSettingsTargetSection: (section) => set({ settingsTargetSection: section }),

    // 调试选项（不落盘，每次启动默认关闭）
    saveDraw: false,
    setSaveDraw: async (enabled) => {
      set({ saveDraw: enabled });
      // 调用 MaaFramework API 设置全局选项
      try {
        await maaService.setSaveDraw(enabled);
      } catch (err) {
        loggers.app.error('设置保存调试图像失败:', err);
      }
    },

    // Interface 数据
    projectInterface: null,
    interfaceTranslations: {},
    basePath: '.',
    dataPath: '.',
    setProjectInterface: (pi) => set({ projectInterface: pi }),
    setInterfaceTranslations: (lang, translations) =>
      set((state) => {
        const nextTranslations = {
          ...state.interfaceTranslations,
          [lang]: translations,
        };
        const langKey = getInterfaceLangKey(state.language);
        return {
          interfaceTranslations: nextTranslations,
          instances: syncPresetInstanceNames(
            state.instances,
            state.projectInterface,
            nextTranslations,
            langKey,
          ),
        };
      }),
    setBasePath: (path) => set({ basePath: path }),
    setDataPath: (path) => set({ dataPath: path }),

    // 国际化文本解析
    resolveI18nText: (text, lang) => {
      return lookupInterfaceI18n(text, lang, get().interfaceTranslations);
    },

    // 代理设置
    proxySettings: undefined,
    setProxySettings: (settings) => set({ proxySettings: settings }),

    // 任务选项预览显示设置
    showOptionPreview: true,
    setShowOptionPreview: (show) => {
      set({ showOptionPreview: show });
      if (!isTauri()) patchWebUILayout({ showOptionPreview: show });
    },

    // Welcome 弹窗显示记录
    welcomeShownHash: '',
    setWelcomeShownHash: (hash) => set({ welcomeShownHash: hash }),

    // 开发模式
    devMode: false,
    setDevMode: (devMode) => set({ devMode }),

    // 通信兼容模式
    tcpCompatMode: false,
    explorationEnabled: false,
    setExplorationEnabledPreference: (enabled) => set({ explorationEnabled: enabled }),
    explorationSettings: normalizeExplorationSettings(),
    setStarOrderOptions: (value) => set((state) => ({
      explorationSettings: { ...state.explorationSettings, starOrderOptions: value },
    })),
    setExplorationFeature: (key, enabled) => set((state) => ({
      explorationSettings: { ...state.explorationSettings, [key]: enabled },
    })),
    setTcpCompatMode: (enabled) => set({ tcpCompatMode: enabled }),

    // 局域网访问（Web UI 绑定 0.0.0.0，需重启生效）
    allowLanAccess: false,
    setAllowLanAccess: (enabled) => set({ allowLanAccess: enabled }),

    // Web 服务器启用开关（默认 true，需重启生效）
    webServerEnabled: false,
    setWebServerEnabled: (enabled) => set({ webServerEnabled: enabled }),

    // Web 服务器端口（默认 12701，需重启生效）
    webServerPort: 12701,
    setWebServerPort: (port) => set({ webServerPort: port }),

    // 可信公网 Origin（反向代理 / 隧道，需重启生效）
    publicOrigin: '',
    setPublicOrigin: (origin) => set({ publicOrigin: origin }),

    // 后端真实 OS/架构（运行时从后端获取，不持久化；用于控制器平台过滤、更新资产匹配等）
    backendOS: '',
    backendArch: '',
    setBackendOS: (os, arch) => set({ backendOS: os, backendArch: arch }),

    // 是否为开机自启动模式
    isAutoStartMode: false,
    setIsAutoStartMode: (mode) => set({ isAutoStartMode: mode }),

    // 启动后自动执行的实例 ID
    autoStartInstanceId: undefined,
    setAutoStartInstanceId: (id) =>
      set({
        autoStartInstanceId: id,
        // 用户重新选择配置时，清除"被删除"的提示标记
        autoStartRemovedInstanceName: undefined,
      }),

    // 被删除的自动执行实例名称（用于提示用户）
    autoStartRemovedInstanceName: undefined,

    // 手动启动时是否也自动执行
    autoRunOnLaunch: false,
    setAutoRunOnLaunch: (enabled) => set({ autoRunOnLaunch: enabled }),

    // 新用户引导
    onboardingCompleted: false,
    setOnboardingCompleted: (completed) => set({ onboardingCompleted: completed }),

    setupVersion: 0,
    setSetupVersion: (version) => set({ setupVersion: version }),
    preflightAcks: [],
    acknowledgePreflight: (id) =>
      set((state) => ({
        preflightAcks: state.preflightAcks.includes(id)
          ? state.preflightAcks
          : [...state.preflightAcks, id],
      })),
  } satisfies Partial<AppState>;
}
