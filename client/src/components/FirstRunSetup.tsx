import { TitleBar } from './TitleBar';
import { buildInitialPresetSelection, getStarterPresets } from '@/utils/starterPresets';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  ChevronRight,
  Info,
  Loader2,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import clsx from 'clsx';
import { useAppStore } from '@/stores/appStore';
import { ModalPortal, useModalFocusTrap } from '@/components/ui/Modal';
import { FloatingScroll } from '@/components/ui/FloatingScroll';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { markdownToHtml } from '@/services/contentResolver';
import { lookupInterfaceI18n } from '@/stores/app/interfaceI18n';
import { loggers } from '@/utils/logger';
import './WelcomeDialog.css';
import { GAME_ICONS } from '@/assets/gameIcons';
import { getInterfaceLangKey } from '@/i18n';
import { obsycService } from '@/services/obsycService';
import { syncDisplayProfile } from '@/services/displayProfileService';
import { buildDesktopWindowControllerConfig } from '@/services/controller';
import { isLinuxOS, isTauri } from '@/utils/paths';
import {
  autoReconnectAttempted,
  startGlobalCallbackListener,
  waitForCtrlResult,
} from '@/services/callbackCache';
import type { Win32Window } from '@/types/obsyc';
import type { PresetItem } from '@/types/interface';

/** Raise this and the copy in App.tsx when the notice changes materially. */
const SETUP_VERSION = 1;
const REPO_URL = 'https://github.com/Ycituss/Obsyc';
const WIZARD_TEMP_IDS_STORAGE_KEY = 'obsyc-first-run-wizard-ids';

function readPersistedWizardIds(): string[] {
  try {
    const raw = window.localStorage.getItem(WIZARD_TEMP_IDS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

function writePersistedWizardIds(ids: string[]): void {
  try {
    if (ids.length === 0) {
      window.localStorage.removeItem(WIZARD_TEMP_IDS_STORAGE_KEY);
    } else {
      window.localStorage.setItem(WIZARD_TEMP_IDS_STORAGE_KEY, JSON.stringify(ids));
    }
  } catch {
    // ignore storage errors
  }
}
const EMPTY_WINDOWS: Win32Window[] = [];
const EMPTY_PRESETS: PresetItem[] = [];

type WizardStep = 'notice' | 'presets' | 'connect';

function resolvePresetBundledIcon(preset: PresetItem): string {
  const name = preset.name.toLowerCase();
  const icon = preset.icon?.toLowerCase();
  if (name.includes('daily') || icon === 'gift') return GAME_ICONS.gift;
  if (name === 'coastalfishing') return GAME_ICONS.shell;
  if (name.includes('bazaar') || name.includes('bridge')) return GAME_ICONS.starsea;
  if (name.includes('fish') || icon === 'fish' || icon === 'compass') return GAME_ICONS.fish;
  if (name.includes('cook')) return GAME_ICONS.dish;
  if (name.includes('crop') || name.includes('market')) return GAME_ICONS.wheat;
  if (name.includes('flower')) return GAME_ICONS.flower;
  return GAME_ICONS.plan;
}

export function FirstRunSetup() {
  const { t } = useTranslation();
  const newUser = useAppStore((state) => !state.onboardingCompleted);
  const setSetupVersion = useAppStore((state) => state.setSetupVersion);
  const projectInterface = useAppStore((state) => state.projectInterface);
  const interfaceTranslations = useAppStore((state) => state.interfaceTranslations);
  const language = useAppStore((state) => state.language);
  const resolveI18nText = useAppStore((state) => state.resolveI18nText);
  const cachedWin32Windows = useAppStore((state) => state.cachedWin32Windows) ?? EMPTY_WINDOWS;
  const setCachedWin32Windows = useAppStore((state) => state.setCachedWin32Windows);
  const hdrCaptureMode = useAppStore((state) => state.hdrCaptureMode);
  const hdrBrightness = useAppStore((state) => state.hdrBrightness);
  const backendOS = useAppStore((state) => state.backendOS);

  const presets = useMemo(
    () => getStarterPresets(projectInterface?.preset ?? EMPTY_PRESETS),
    [projectInterface],
  );
  const langKey = getInterfaceLangKey(language);
  const welcome = projectInterface?.welcome;
  const welcomeNoticeHtml = useMemo(() => {
    if (!welcome) return '';
    const key = welcome.startsWith('$') ? welcome.slice(1) : '';
    const raw = lookupInterfaceI18n(welcome, langKey, interfaceTranslations);
    if (!raw || (key && raw === key)) return '';
    return markdownToHtml(raw);
  }, [welcome, langKey, interfaceTranslations]);

  const steps: WizardStep[] = useMemo(() => {
    if (!newUser) return ['notice'];
    return presets.length > 0 ? ['notice', 'presets', 'connect'] : ['notice', 'connect'];
  }, [newUser, presets.length]);

  const panelRef = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState<WizardStep>('notice');
  const [accepted, setAccepted] = useState(false);
  const [selectedPresets, setSelectedPresets] = useState<Record<string, boolean>>(() =>
    buildInitialPresetSelection(presets),
  );
  const [skipPresetSelection, setSkipPresetSelection] = useState(false);
  const [detectedWindows, setDetectedWindows] = useState<Win32Window[]>(() => cachedWin32Windows);
  const [selectedHandle, setSelectedHandle] = useState<number | null>(
    () => cachedWin32Windows[0]?.handle ?? null,
  );
  const [scanning, setScanning] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [logoError, setLogoError] = useState(false);

  // Track instances created by this wizard (persisted across failed-connect restarts until setup finishes)
  const wizardCreatedIdsRef = useRef<string[]>(readPersistedWizardIds());
  const appliedSelectionSigRef = useRef<string | null>(null);

  useModalFocusTrap({ containerRef: panelRef, initialFocusRef: panelRef, onEscape: () => {} });

  // Sync selection map if presets load after mount
  useEffect(() => {
    if (presets.length === 0) return;
    setSelectedPresets((prev) => {
      if (Object.keys(prev).length > 0) return prev;
      return buildInitialPresetSelection(presets);
    });
  }, [presets]);

  const win32Controller = useMemo(
    () => projectInterface?.controller?.find((c) => c.type === 'Win32'),
    [projectInterface],
  );

  /**
   * Linux 走另一套控制器（Gamescope / Portal），没有可枚举的 Win32 窗口。
   *
   * 原来的引导第三步只认 `type === 'Win32'`，Linux 上 `win32Controller` 恒为 undefined，
   * 于是下拉框永远显示「未检测到运行中的游戏窗口」，点「开始」又只会静默 `finish(true)` ——
   * 用户拿不到任何指引。这里按平台换掉这一步的内容。
   */
  const linuxControllers = useMemo(
    () => (projectInterface?.controller ?? []).filter((c) => c.type === 'Linux'),
    [projectInterface],
  );
  const isLinuxPlatform = isLinuxOS(backendOS);
  const linuxConnectStep = isLinuxPlatform && linuxControllers.length > 0;

  const selectedWindow = useMemo(
    () => detectedWindows.find((w) => w.handle === selectedHandle) ?? null,
    [detectedWindows, selectedHandle],
  );

  const selectedPresetList = useMemo(
    () => (skipPresetSelection ? [] : presets.filter((preset) => Boolean(selectedPresets[preset.name]))),
    [presets, selectedPresets, skipPresetSelection],
  );

  const scanWindows = useCallback(async () => {
    setScanning(true);
    setConnectError(null);
    try {
      const windows = await obsycService.findWin32Windows(
        win32Controller?.win32?.class_regex,
        win32Controller?.win32?.window_regex,
        true,
      );
      setDetectedWindows(windows);
      setCachedWin32Windows(windows);
      if (windows.length > 0) {
        setSelectedHandle((prev) =>
          prev && windows.some((w) => w.handle === prev) ? prev : windows[0].handle,
        );
      } else {
        setSelectedHandle(null);
      }
    } catch {
      // Keep cached or empty list when backend is unavailable (e.g. Web preview)
    } finally {
      setScanning(false);
    }
  }, [setCachedWin32Windows, win32Controller]);

  useEffect(() => {
    // Linux 上没有 Win32 窗口可扫，触发扫描只会拿到空列表并刷一条无意义请求。
    if (linuxConnectStep) return;
    if (step === 'connect' && detectedWindows.length === 0) {
      void scanWindows();
    }
  }, [step, detectedWindows.length, scanWindows, linuxConnectStep]);

  /** Materialize the user's chosen starter preset instances (or 1 blank 0-task instance if none selected / skipped). */
  const ensureStarterInstances = useCallback(() => {
    const state = useAppStore.getState();
    const wizardIds = wizardCreatedIdsRef.current;
    const hasPreExistingInstances = state.instances.some((item) => !wizardIds.includes(item.id));

    if (!newUser || hasPreExistingInstances) {
      return state.instances.find((item) => item.id === state.activeInstanceId) ?? state.instances[0] ?? null;
    }

    const chosenPresets = skipPresetSelection
      ? []
      : presets.filter((preset) => Boolean(selectedPresets[preset.name]));
    const selectionSig = chosenPresets.map((p) => p.name).join(',');

    if (appliedSelectionSigRef.current === selectionSig && state.instances.length > 0) {
      return state.instances.find((item) => item.id === state.activeInstanceId) ?? state.instances[0] ?? null;
    }

    // Replace any wizard-created temporary instances from an earlier failed connect attempt
    if (wizardIds.length > 0) {
      const staleSet = new Set(wizardIds);
      for (const oldId of wizardIds) {
        void obsycService.destroyInstance(oldId).catch(() => {});
      }
      useAppStore.setState((s) => ({
        instances: s.instances.filter((item) => !staleSet.has(item.id)),
        activeInstanceId: null,
        nextInstanceNumber: 1,
      }));
      wizardCreatedIdsRef.current = [];
      writePersistedWizardIds([]);
    }

    const freshState = useAppStore.getState();
    const createdIds: string[] = [];

    if (chosenPresets.length > 0) {
      for (const preset of chosenPresets) {
        const label = freshState.resolveI18nText(preset.label, langKey) || preset.name;
        const instanceId = freshState.createInstance(label, true, { blank: true });
        freshState.applyPreset(instanceId, preset.name);
        createdIds.push(instanceId);
      }
    } else {
      // Unchecked all presets or clicked "Choose Later" -> create exactly 1 blank 0-task instance
      const blankId = freshState.createInstance(t('instance.defaultName'), false, { blank: true });
      createdIds.push(blankId);
    }

    if (createdIds[0]) {
      freshState.setActiveInstance(createdIds[0]);
    }
    freshState.setPresetInitialized(true);
    wizardCreatedIdsRef.current = createdIds;
    writePersistedWizardIds(createdIds);
    appliedSelectionSigRef.current = selectionSig;

    const afterState = useAppStore.getState();
    return afterState.instances.find((item) => item.id === createdIds[0]) ?? afterState.instances[0] ?? null;
  }, [langKey, newUser, presets, selectedPresets, skipPresetSelection, t]);

  const finish = useCallback(
    (applyPresets = true) => {
      if (applyPresets) {
        ensureStarterInstances();
      }
      writePersistedWizardIds([]);
      setSetupVersion(SETUP_VERSION);
    },
    [ensureStarterInstances, setSetupVersion],
  );

  const handleConnectAndStart = useCallback(async () => {
    const instance = ensureStarterInstances();
    const state = useAppStore.getState();

    if (!selectedWindow || !instance || !win32Controller) {
      finish(true);
      return;
    }

    setConnecting(true);
    setConnectError(null);
    const deviceName = selectedWindow.window_name || selectedWindow.class_name;
    // Prevent persistent ConnectionPanel from racing a duplicate auto-reconnect
    autoReconnectAttempted.add(instance.id);
    state.setSelectedController(instance.id, win32Controller.name);
    state.setInstanceConnectionStatus(instance.id, 'Connecting');

    try {
      try {
        await obsycService.getVersion();
      } catch {
        await obsycService.init();
      }
      await obsycService.createInstance(instance.id).catch(() => {});

      const desktopConfig = buildDesktopWindowControllerConfig(
        win32Controller,
        selectedWindow.handle,
        { mode: hdrCaptureMode, brightness: hdrBrightness },
      );
      if (!desktopConfig) {
        throw new Error(t('controller.selectWindow'));
      }
      await startGlobalCallbackListener();
      const ctrlId = await obsycService.connectController(instance.id, desktopConfig);
      state.registerCtrlIdName(instance.id, ctrlId, deviceName, 'window');
      const result = await waitForCtrlResult(ctrlId);
      if (result === 'succeeded') {
        await syncDisplayProfile(instance.id);
        state.setInstanceSavedDevice(instance.id, {
          ...instance.savedDevice,
          windowName: selectedWindow.window_name,
        });
        state.setInstanceConnectionStatus(instance.id, 'Connected');
        finish(true);
      } else {
        state.setInstanceConnectionStatus(instance.id, 'Disconnected');
        setConnectError(t('controller.connectionFailed'));
      }
    } catch (err) {
      state.setInstanceConnectionStatus(instance.id, 'Disconnected');
      setConnectError(err instanceof Error ? err.message : t('controller.connectionFailed'));
    } finally {
      setConnecting(false);
    }
  }, [ensureStarterInstances, finish, hdrBrightness, hdrCaptureMode, selectedWindow, t, win32Controller]);

  const openRepo = () => {
    void import('@tauri-apps/plugin-opener')
      .then(({ openUrl }) => openUrl(REPO_URL))
      .catch(() => {
        window.open(REPO_URL, '_blank', 'noopener,noreferrer');
      });
  };

  const stepLabels = steps.map((s) => {
    if (s === 'notice') return t('firstRun.stepNotice');
    if (s === 'presets') return t('firstRun.stepSelectPresets', '选择初始自动流');
    return t('firstRun.stepConnectWindow', '检测并连接窗口');
  });
  const currentStepIdx = Math.max(0, steps.indexOf(step));

  const hdrStatusLabel =
    hdrCaptureMode === 'off'
      ? t('firstRun.hdrOff', '已关闭')
      : hdrCaptureMode === 'force'
        ? t('firstRun.hdrForce', '强制补偿')
        : t('firstRun.hdrAuto', '自动补偿');
  const hdrDescription =
    hdrCaptureMode === 'off'
      ? t('firstRun.hdrOffDesc', '当前未启用 HDR 亮度补偿；若系统开启了 HDR，可在「设置 › 游戏画面与引擎」调整')
      : hdrCaptureMode === 'force'
        ? t('firstRun.hdrForceDesc', '已强制开启 HDR 亮度补偿，若画面过亮可在「设置 › 游戏画面与引擎」调整')
        : t('firstRun.hdrAutoDesc', '已启用自动亮度补偿，若识别异常可在「设置 › 游戏画面与引擎」调整');
  const hdrIsWarn = hdrCaptureMode !== 'off';

  return (
    <ModalPortal>
      <div
        ref={panelRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="first-run-title"
        data-mp-blocking-modal="true"
        className="mp-startup-screen fixed inset-0 z-[150] flex items-center justify-center p-3 sm:p-4 lg:p-6"
        style={{ backgroundColor: 'var(--color-bg-panel)' }}
      >
        <TitleBar />
        <div
          className="mxu-overlay-surface flex flex-col w-full max-w-[700px] max-h-full rounded-xl border border-border bg-bg-elevated shadow-[var(--mp-shadow-dialog)] overflow-hidden outline-none focus:outline-none"
        >
          <div
            data-testid="first-run-scroll-body"
            className="flex-1 min-h-0 overflow-y-auto px-5 pt-4 pb-3 sm:px-7 sm:pt-5 sm:pb-4 flex flex-col gap-3.5"
          >
            {/* Top Stepper */}
            <div className="flex items-center flex-wrap gap-x-3 gap-y-1 text-xs text-text-muted tabular-nums">
              {stepLabels.map((label, idx) => {
                const isDone = idx < currentStepIdx;
                const isActive = idx === currentStepIdx;
                return (
                  <div key={label} className="inline-flex items-center gap-3">
                    {idx > 0 && <ChevronRight className="w-3.5 h-3.5 text-text-muted/70" />}
                    <span
                      className={clsx(
                        'inline-flex items-center gap-1.5',
                        isActive && 'text-text-primary font-semibold',
                        isDone && 'text-text-secondary',
                      )}
                    >
                      <span
                        className={clsx(
                          'w-5 h-5 rounded-full text-xs inline-flex items-center justify-center border shrink-0',
                          isActive
                            ? 'bg-accent border-accent text-on-accent'
                            : isDone
                              ? 'bg-accent/12 border-accent text-accent'
                              : 'border-border-strong text-text-muted',
                        )}
                      >
                        {isDone ? <Check className="w-3 h-3" /> : idx + 1}
                      </span>
                      <span>{label}</span>
                    </span>
                  </div>
                );
              })}
            </div>

            {/* Step 1: Welcome & Notice (01a) */}
            {step === 'notice' && (
              <>
                <div
                  className="flex items-center justify-between gap-4 rounded-xl px-4 py-3 sm:px-5 sm:py-3.5 border"
                  style={{
                    background: 'var(--mp-hero-bg)',
                    borderColor: 'var(--mp-hero-border)',
                  }}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-11 h-11 rounded-lg border border-bg-secondary bg-bg-secondary overflow-hidden shrink-0 flex items-center justify-center">
                      {!logoError ? (
                        <img
                          src="/favicon.png"
                          alt="Obsyc"
                          className="w-full h-full object-cover"
                          onError={() => setLogoError(true)}
                        />
                      ) : (
                        <Sparkles className="w-5 h-5 text-accent" />
                      )}
                    </div>
                    <div className="min-w-0">
                      <h1
                        id="first-run-title"
                        className="text-title leading-tight font-semibold text-text-primary"
                      >
                        {t('firstRun.welcomeTitle', '欢迎使用 Obsyc')}
                      </h1>
                      <p className="text-body text-text-secondary mt-0.5 max-w-[420px]">
                        {t('firstRun.welcomeSubtitle', {
                          count: stepLabels.length,
                          defaultValue: `《星布谷地》桌面自动化与种植规划伴侣，完成 ${stepLabels.length} 步即可开始日常挂机。`,
                        })}
                      </p>
                    </div>
                  </div>
                  <img
                    src={GAME_ICONS.homeWorld}
                    alt=""
                    aria-hidden="true"
                    className="hidden sm:block w-[68px] h-[56px] object-contain shrink-0 select-none"
                  />
                </div>

                {welcomeNoticeHtml ? (
                  <div className="mp-first-run-notice shrink-0 rounded-lg border border-border bg-bg-secondary flex flex-col overflow-hidden">
                    <FloatingScroll
                      frameClassName="max-h-[min(220px,38vh)]"
                      className="px-4 py-3"
                    >
                      <div
                        className="max-w-none mp-welcome-prose"
                        onClick={(event) => {
                          if (!isTauri()) return;
                          const target = event.target as HTMLElement | null;
                          const anchor = target?.closest('a');
                          const href = anchor?.getAttribute('href');
                          if (href && /^https?:\/\//i.test(href)) {
                            event.preventDefault();
                            void import('@tauri-apps/plugin-opener')
                              .then(({ openUrl }) => openUrl(href))
                              .catch((err) => {
                                loggers.ui.error('打开首次启动引导链接失败:', err);
                              });
                          }
                        }}
                        dangerouslySetInnerHTML={{ __html: welcomeNoticeHtml }}
                      />
                    </FloatingScroll>
                  </div>
                ) : (
                  <div className="rounded-lg border border-border bg-bg-secondary px-4 py-3 flex flex-col gap-1.5 text-body leading-[19px] text-text-secondary">
                    <div className="text-reading font-semibold text-text-primary flex items-center gap-1.5">
                      <span className="text-warning text-sm leading-none">✦</span>
                      <span>
                        {t('firstRun.freeNoticeTitle')} · {t('firstRun.stepNotice')}
                      </span>
                    </div>
                    <p>1. {t('firstRun.freeNoticeBody')}</p>
                    <p>
                      2. {t('firstRun.freeNoticeMirrorNote')} {t('firstRun.disclaimerBody')}
                      <strong className="font-medium text-text-primary">
                        {t('firstRun.disclaimerRisk')}
                      </strong>
                    </p>
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5 text-xs">
                      <button
                        type="button"
                        onClick={openRepo}
                        className="inline-flex items-center gap-1 text-accent font-semibold hover:underline"
                      >
                        <span>{t('firstRun.githubRepo', 'GitHub 官方仓库')}</span>
                        <ArrowUpRight className="w-3.5 h-3.5" />
                      </button>
                      <span className="text-text-secondary font-medium tabular-nums">
                        {t(
                          'firstRun.qqGroup',
                          '官方 QQ 群：1131051992 / 1139251633 / 1129074063 / 1140330401 / 633120135',
                        )}
                      </span>
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Step 2: Select Starter Preset Instances (01b) */}
            {step === 'presets' && (
              <>
                <div>
                  <h1
                    id="first-run-title"
                    className="text-title leading-tight font-semibold text-text-primary"
                  >
                    {t('firstRun.selectPresetsTitle', '选择要创建的初始自动流')}
                  </h1>
                  <p className="text-body text-text-secondary mt-1">
                    {t(
                      'firstRun.selectPresetsPrompt',
                      '勾选想使用的预设方案，每个勾选项会创建一个独立自动流；之后可随时在顶部「+」增删或新建空白自动流。',
                    )}
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {presets.map((preset) => {
                    const checked = Boolean(selectedPresets[preset.name]);
                    const title = resolveI18nText(preset.label, langKey) || preset.name;
                    // 预设自带的说明（interface.json 里写的）以前在引导页被丢掉了，
                    // 新用户只看得到名字，不知道「自动做菜」到底干什么（#271）。
                    const description = resolveI18nText(preset.description, langKey);
                    const iconSrc = resolvePresetBundledIcon(preset);
                    return (
                      <label
                        key={preset.name}
                        data-mp-tooltip={description || title}
                        className={clsx(
                          'flex items-center gap-3 rounded-md border px-3.5 py-3 cursor-pointer transition-colors',
                          checked
                            ? 'border-[var(--color-accent)] bg-accent/[0.08]'
                            : 'border-border bg-bg-elevated hover:bg-bg-hover',
                        )}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            setSkipPresetSelection(false);
                            setSelectedPresets((current) => ({
                              ...current,
                              [preset.name]: e.target.checked,
                            }));
                          }}
                          className="h-4 w-4 rounded shrink-0 cursor-pointer"
                        />
                        <span
                          className={clsx(
                            'mp-medallion shrink-0',
                            checked && 'ring-1 ring-accent/30',
                          )}
                        >
                          <img
                            src={iconSrc}
                            alt=""
                            aria-hidden="true"
                            className="w-[18px] h-[18px] object-contain"
                          />
                        </span>
                        <span className="flex-1 min-w-0">
                          <span
                            className={clsx(
                              'block text-sm text-text-primary truncate',
                              checked ? 'font-semibold' : 'font-medium',
                            )}
                          >
                            {title}
                          </span>
                          {description && (
                            <span className="mt-0.5 text-caption leading-snug text-text-muted line-clamp-2">
                              {description}
                            </span>
                          )}
                        </span>
                      </label>
                    );
                  })}
                </div>

                {selectedPresetList.length === 0 && (
                  <p className="text-xs text-text-muted">
                    {t(
                      'firstRun.selectPresetsBlankHint',
                      '未勾选任何预设，完成后将为你创建 1 个空白自动流。',
                    )}
                  </p>
                )}
              </>
            )}

            {/* Step 3: Detect & Connect Window (01c) */}
            {step === 'connect' && linuxConnectStep && (
              <>
                <div>
                  <h1
                    id="first-run-title"
                    className="text-title leading-tight font-semibold text-text-primary"
                  >
                    {t('firstRun.connectTitleLinux', '连接《星布谷地》（Linux）')}
                  </h1>
                  <p className="text-body text-text-secondary mt-1">
                    {t(
                      'firstRun.connectSubtitleLinux',
                      'Linux 通过 Gamescope 或桌面门户（Portal）接管画面与输入，不走窗口枚举。',
                    )}
                  </p>
                </div>

                <div className="rounded-lg border border-border bg-bg-secondary px-4 py-3 text-body leading-[19px] text-text-secondary space-y-1.5">
                  <p className="text-reading font-semibold text-text-primary">
                    {t('firstRun.linuxHowToTitle', '进入主界面后按这个顺序连接')}
                  </p>
                  <p>1. {t('firstRun.linuxStep1', '点击底部状态栏左侧的「未连接」，展开连接面板。')}</p>
                  <p>
                    2.{' '}
                    {t(
                      'firstRun.linuxStep2',
                      '在「控制器」里选择 Gamescope（Flatpak / Steam 启动）或 Portal（桌面门户截图）。',
                    )}
                  </p>
                  <p>
                    3.{' '}
                    {t(
                      'firstRun.linuxStep3',
                      'Portal 模式首次连接会弹出屏幕捕获授权，需要允许后才能看到游戏画面。',
                    )}
                  </p>
                </div>

                <div className="rounded-lg border border-border bg-bg-secondary px-4 py-0.5 divide-y divide-border">
                  <div className="min-h-[46px] py-2 flex items-center gap-3">
                    <Info className="w-4 h-4 text-text-muted shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-reading font-medium text-text-primary">
                        {t('firstRun.linuxControllerTitle', '可用的 Linux 控制器')}
                      </div>
                      <div className="text-xs text-text-muted mt-0.5 break-words">
                        {linuxControllers.map((c) => c.name).join(' · ')}
                      </div>
                    </div>
                    <span className="text-xs text-text-muted shrink-0">
                      {t('firstRun.linuxControllerCount', {
                        count: linuxControllers.length,
                        defaultValue: '{{count}} 个',
                      })}
                    </span>
                  </div>

                  <div className="min-h-[46px] py-2 flex items-center gap-3">
                    <Info className="w-4 h-4 text-text-muted shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-reading font-medium text-text-primary">
                        {t('firstRun.linuxScreenCastTitle', '截图与输入权限')}
                      </div>
                      <div className="text-xs text-text-muted mt-0.5">
                        {t(
                          'firstRun.linuxScreenCastDesc',
                          'Wayland 下需要 xdg-desktop-portal 授权；Portal + UInput 模式还要求当前用户可读写 /dev/uinput。',
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* Step 3 (Windows / macOS)：窗口枚举 */}
            {step === 'connect' && !linuxConnectStep && (
              <>
                <div>
                  <h1
                    id="first-run-title"
                    className="text-title leading-tight font-semibold text-text-primary"
                  >
                    {t('firstRun.connectTitle', '连接《星布谷地》窗口')}
                  </h1>
                  <p className="text-body text-text-secondary mt-1">
                    {t('firstRun.connectSubtitle', '选择运行中的游戏窗口，进入主界面前核对权限与画面配置。')}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <SelectDropdown
                    align="start"
                    ariaLabel={t('controller.selectWindow')}
                    value={selectedHandle !== null ? String(selectedHandle) : ''}
                    placeholder={t(
                      'firstRun.noWindowDetected',
                      '未检测到运行中的游戏窗口（进入主界面后可随时连接）',
                    )}
                    disabled={connecting || detectedWindows.length === 0}
                    className="flex-1 min-w-0"
                    triggerClassName="!h-9 text-reading"
                    minMenuWidth={280}
                    options={detectedWindows.map((win) => ({
                      value: String(win.handle),
                      label: win.window_name
                        ? `${win.window_name}（${win.class_name}）`
                        : win.class_name,
                      description: win.window_name ? win.class_name : undefined,
                      leading: (
                        <span
                          aria-hidden="true"
                          className="inline-block w-2 h-2 rounded-full bg-success"
                        />
                      ),
                    }))}
                    onChange={(val) => {
                      const parsed = Number(val);
                      setSelectedHandle(val && Number.isFinite(parsed) ? parsed : null);
                      setConnectError(null);
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => void scanWindows()}
                    disabled={scanning || connecting}
                    data-mp-tooltip={t('firstRun.rescanWindows', '重新扫描窗口')}
                    aria-label={t('firstRun.rescanWindows', '重新扫描窗口')}
                    className="mp-btn mp-btn-square shrink-0"
                  >
                    <RefreshCw className={clsx('w-4 h-4', scanning && 'animate-spin')} />
                  </button>
                </div>

                {connectError && (
                  <div className="flex items-start gap-2 rounded-panel border border-error/30 bg-error/10 px-3 py-2 text-xs text-error">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span className="leading-5">{connectError}</span>
                  </div>
                )}

                <div className="rounded-lg border border-border bg-bg-secondary px-4 py-0.5 divide-y divide-border">
                  <div className="min-h-[46px] py-2 flex items-center gap-3">
                    <Info className="w-4 h-4 text-text-muted shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-reading font-medium text-text-primary">
                        {t('firstRun.adminCheckTitle', '管理员权限')}
                      </div>
                      <div className="text-xs text-text-muted mt-0.5">
                        {t('firstRun.prepareItem3')}
                      </div>
                    </div>
                    <span className="text-xs text-text-muted shrink-0">
                      {t('firstRun.notDetected', '未检测')}
                    </span>
                  </div>

                  <div className="min-h-[46px] py-2 flex items-center gap-3">
                    <Info className="w-4 h-4 text-text-muted shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-reading font-medium text-text-primary">
                        {t('firstRun.aspectCheckTitle', '窗口画面比例')}
                      </div>
                      <div className="text-xs text-text-muted mt-0.5">
                        {t('firstRun.prepareItem1')}
                      </div>
                    </div>
                    <span className="text-xs text-text-muted tabular-nums shrink-0">
                      {t('firstRun.notDetected', '未检测')}
                    </span>
                  </div>

                  <div className="min-h-[46px] py-2 flex items-center gap-3">
                    {hdrIsWarn ? (
                      <span className="w-2 h-2 rounded-full bg-warning shrink-0 mx-1" />
                    ) : (
                      <Check className="w-4 h-4 text-success shrink-0" />
                    )}
                    <div className="flex-1 min-w-0">
                      <div className="text-reading font-medium text-text-primary">
                        {t('firstRun.hdrCheckTitle', '系统 HDR 兼容')}
                      </div>
                      <div className="text-xs text-text-muted mt-0.5">{hdrDescription}</div>
                    </div>
                    <span
                      className={clsx(
                        'text-xs shrink-0',
                        hdrIsWarn ? 'text-warning font-medium' : 'text-text-muted',
                      )}
                    >
                      {hdrStatusLabel}
                    </span>
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Pinned Footer (always visible without scrolling) */}
          <div className="shrink-0 px-5 py-3 sm:px-7 sm:py-3.5 border-t border-border bg-bg-primary">
            {step === 'notice' && (
              <div className="flex flex-wrap sm:flex-nowrap items-center justify-between gap-3">
                <label className="inline-flex items-center gap-2 cursor-pointer text-reading text-text-primary select-none min-w-0">
                  <input
                    type="checkbox"
                    checked={accepted}
                    onChange={(e) => setAccepted(e.target.checked)}
                    className="h-4 w-4 rounded cursor-pointer shrink-0"
                  />
                  <span>{t('firstRun.acceptNotice')}</span>
                </label>
                <button
                  type="button"
                  disabled={!accepted}
                  onClick={() => {
                    if (!newUser) {
                      finish(false);
                    } else {
                      setStep(presets.length > 0 ? 'presets' : 'connect');
                    }
                  }}
                  className="mp-btn mp-btn-primary px-[22px] shrink-0"
                >
                  {newUser ? t('firstRun.agreeContinue', '同意并继续') : t('firstRun.start')}
                </button>
              </div>
            )}

            {step === 'presets' && (
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setStep('notice')}
                  className="mp-btn mp-btn-ghost"
                >
                  {t('firstRun.prev')}
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setSkipPresetSelection(true);
                      setStep('connect');
                    }}
                    className="mp-btn mp-btn-ghost"
                  >
                    {t('firstRun.chooseLater', '稍后再选')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSkipPresetSelection(false);
                      setStep('connect');
                    }}
                    className="mp-btn mp-btn-primary px-[22px]"
                  >
                    {t('firstRun.next')}
                  </button>
                </div>
              </div>
            )}

            {step === 'connect' && (
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  disabled={connecting}
                  onClick={() => setStep(presets.length > 0 ? 'presets' : 'notice')}
                  className="mp-btn mp-btn-ghost"
                >
                  {t('firstRun.prev')}
                </button>
                <div className="flex items-center gap-2">
                  {linuxConnectStep ? (
                    // Linux 无法在这一步完成连接，只有一个诚实的出口：进主界面自己连。
                    <button
                      type="button"
                      onClick={() => finish(true)}
                      className="mp-btn mp-btn-primary px-[22px]"
                    >
                      <span>{t('firstRun.goToMainLinux', '进入主界面，稍后连接')}</span>
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        disabled={connecting}
                        onClick={() => finish(true)}
                        className="mp-btn mp-btn-ghost"
                      >
                        {t('firstRun.connectLater', '稍后连接')}
                      </button>
                      <button
                        type="button"
                        disabled={connecting}
                        onClick={() => void handleConnectAndStart()}
                        className="mp-btn mp-btn-primary px-[22px]"
                      >
                        {connecting && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                        <span>
                          {connecting
                            ? t('controller.connecting')
                            : connectError
                              ? t('vcredist.retry', '重试')
                              : t('firstRun.start')}
                        </span>
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </ModalPortal>
  );
}
