import { getInterfaceLangKey, setLanguage as setI18nLanguage } from '@/i18n';
import {
  type AccentColor,
  applyTheme,
  registerCustomAccent,
  resolveThemeMode,
  unregisterCustomAccent,
} from '@/themes';
import { apiPost } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';
import { clampBackgroundBlur } from '@/utils/wallpaper';
import { patchWebUIAppearance } from '@/stores/appearanceStorage';
import { isTauri } from '@/utils/paths';
import { moveItem } from '@/utils/lists';
import { changedSetting } from '../settings';
import { isTelemetryBlockedByBuild, setTelemetryEnabled } from '../telemetrySwitch';
import { persistRuntimeLogs } from '@/utils/runtimeLogPersistence';
import { VALID_LOG_RETENTION_DAYS } from '@/utils/storagePolicy';
import type { AppState } from '../types';
import type { AppStore } from './storeTypes';
import { lookupInterfaceI18n, syncPresetInstanceNames } from './interfaceI18n';

/** The last request to save debug images or not. The host keeps what it hears last, so the next one waits for it */
let savingDraw: Promise<unknown> = Promise.resolve();

export function createPreferencesSlice(set: AppStore['setState'], get: AppStore['getState']) {
  return {
    changeSetting: (name, value) => set(changedSetting(name, value, !isTauri())),

    // 主题和语言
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

    // 快捷键设置
    setHotkeys: (hotkeys) => set({ hotkeys }),

    // 独立透明悬浮小地图配置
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
      // 调用 ObsycFramework API 设置全局选项
      try {
        const request = savingDraw.then(() => apiPost<boolean>('/obsyc/save-draw', { enabled }));
        savingDraw = request.catch(() => undefined);
        await request;
        loggers.obsyc.info('设置保存调试图像:', enabled);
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
    setProxySettings: (settings) => set({ proxySettings: settings }),

    // Welcome 弹窗显示记录
    setWelcomeShownHash: (hash) => set({ welcomeShownHash: hash }),

    // 开发模式
    setDevMode: (devMode) => set({ devMode }),

    // 常驻辅助
    setExplorationEnabledPreference: (enabled) => set({ explorationEnabled: enabled }),
    setStarOrderOptions: (value) => set((state) => ({
      explorationSettings: { ...state.explorationSettings, starOrderOptions: value },
    })),
    setExplorationFeature: (key, enabled) => set((state) => ({
      explorationSettings: { ...state.explorationSettings, [key]: enabled },
    })),

    // 局域网访问（Web UI 绑定 0.0.0.0，需重启生效）
    setAllowLanAccess: (enabled) => set({ allowLanAccess: enabled }),

    // Web 服务器启用开关（需重启生效）
    setWebServerEnabled: (enabled) => set({ webServerEnabled: enabled }),

    // Web 服务器端口（需重启生效）
    setWebServerPort: (port) => set({ webServerPort: port }),

    // 可信公网 Origin（反向代理 / 隧道，需重启生效）
    publicOrigin: '',
    publicOriginConfigured: false,
    setPublicOrigin: (origin) => set({ publicOrigin: origin, publicOriginConfigured: true }),

    // 后端真实 OS/架构（运行时从后端获取，不持久化；用于控制器平台过滤、更新资产匹配等）
    backendOS: '',
    backendArch: '',
    setBackendOS: (os, arch) => set({ backendOS: os, backendArch: arch }),

    // 是否为开机自启动模式
    isAutoStartMode: false,
    setIsAutoStartMode: (mode) => set({ isAutoStartMode: mode }),

    // 启动后自动执行的实例 ID
    setAutoStartInstanceId: (id) =>
      set({
        autoStartInstanceId: id,
        // 用户重新选择配置时，清除"被删除"的提示标记
        autoStartRemovedInstanceName: undefined,
      }),

    // 手动启动时是否也自动执行
    setAutoRunOnLaunch: (enabled) => set({ autoRunOnLaunch: enabled }),

    // 新用户引导
    setOnboardingCompleted: (completed) => set({ onboardingCompleted: completed }),

    setSetupVersion: (version) => set({ setupVersion: version }),
    acknowledgePreflight: (id) =>
      set((state) => ({
        preflightAcks: state.preflightAcks.includes(id)
          ? state.preflightAcks
          : [...state.preflightAcks, id],
      })),
  } satisfies Partial<AppState>;
}
