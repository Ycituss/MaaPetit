import { useSettingMatch } from '@/features/settings/settingFilter';
import { Slider } from '@/components/ui/Slider';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { isTauri } from '@/utils/paths';
import { SwitchButton } from '@/components/ui/FormControls';
import { HelpTip } from '@/components/ui/HelpTip';
import { RotateCcw } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { obsycService } from '@/services/obsycService';
import { TaskVideoSettings } from '@/features/settings/TaskVideoSettings';
import { debugModes, isDebugMode, type DebugOverlayPosition } from '@/types/config';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { DirectoryButton } from './DirectoryButton';
import { Segmented } from '@/components/ui/Segmented';
import { SettingsLinkBanner } from '@/features/settings/SettingsLinkBanner';
const DEBUG_OVERLAY_POSITIONS: readonly DebugOverlayPosition[] = [
  'top-left',
  'top-center',
  'top-right',
  'bottom-left',
  'bottom-center',
  'bottom-right',
];

export function DebugSection() {
  const show = useSettingMatch();
  const { t } = useTranslation();
  const {
    projectInterface,
    backendOS,
    devMode,
    setDevMode,
    debugOverlay,
    setDebugOverlay,
    saveDraw,
    setSaveDraw,
    backendArch,
  } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      backendOS: state.backendOS,
      devMode: state.devMode,
      setDevMode: state.setDevMode,
      debugOverlay: state.debugOverlay,
      setDebugOverlay: state.setDebugOverlay,
      saveDraw: state.saveDraw,
      setSaveDraw: state.setSaveDraw,
      backendArch: state.backendArch,
    })),
  );
  const [mxuVersion, setMxuVersion] = useState<string | null>(null);
  const [obsycfwVersion, setObsycfwVersion] = useState<string | null>(null);
  const [exeDir, setExeDir] = useState<string | null>(null);
  const [cwd, setCwd] = useState<string | null>(null);
  const [webview2Dir, setWebview2Dir] = useState<{ path: string; system: boolean } | null>(null);
  const [systemInfo, setSystemInfo] = useState<{
    os: string;
    osVersion: string;
    arch: string;
    tauriVersion: string;
  } | null>(null);

  const version = projectInterface?.version || '0.1.0';
  const desktop = debugOverlay.island && debugOverlay.placementMode === 'desktop';
  const position = desktop ? debugOverlay.desktopPosition : debugOverlay.position;
  const choosePosition = (pos: typeof debugOverlay.position) => setDebugOverlay(desktop
    ? { desktopPosition: pos, desktopCustomX: undefined, desktopCustomY: undefined }
    : { position: pos, customX: undefined, customY: undefined });

  useEffect(() => {
    const loadVersions = async () => {
      if (isTauri()) {
        try {
          const { getVersion } = await import('@tauri-apps/api/app');
          setMxuVersion(await getVersion());
        } catch {
          setMxuVersion(__MXU_VERSION__ || null);
        }
      } else {
        setMxuVersion(__MXU_VERSION__ || null);
      }

      try {
        setObsycfwVersion(await obsycService.getVersion());
      } catch {
        setObsycfwVersion(null);
      }

      if (isTauri()) {
        try {
          const [exeDirResult, cwdResult, sysInfo, webview2DirResult] = await Promise.all([
            invoke<string>('get_exe_dir'),
            invoke<string>('get_cwd'),
            invoke<{ os: string; os_version: string; arch: string; tauri_version: string }>(
              'get_system_info',
            ),
            invoke<{ path: string; system: boolean }>('get_webview2_dir'),
          ]);
          setExeDir(exeDirResult);
          setCwd(cwdResult);
          setWebview2Dir(webview2DirResult);
          setSystemInfo({
            os: sysInfo.os,
            osVersion: sysInfo.os_version,
            arch: sysInfo.arch,
            tauriVersion: sysInfo.tauri_version,
          });
        } catch {
          setExeDir(null);
          setCwd(null);
          setSystemInfo(null);
        }
      } else if (backendOS) {
        setSystemInfo({
          os: backendOS,
          osVersion: '',
          arch: backendArch || '',
          tauriVersion: '',
        });
      }
    };

    void loadVersions();
  }, [backendArch, backendOS]);

  const tauriRuntime = isTauri();

  return (
    <section id="section-debug" className="space-y-4">
      <h2 className="text-base font-bold text-text-primary">{t('settings.nav.debug')}</h2>
      {show() && (
        <SettingsLinkBanner
          text={t('settings.banners.debugToLogs')}
          actionLabel={t('settings.nav.logs')}
          targetSection="logs"
        />
      )}
      <div hidden={!show('debug.devMode', 'debug.saveDraw', 'debug.videoPreview', 'debug.saveReplay')} className="mp-card">
        <div hidden={!show('debug.devMode')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('debug.devMode')}</span>
              <HelpTip alwaysVisible content={t('debug.devModeHint')} />
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton ariaLabel={t('debug.devMode')} value={devMode} onChange={(v) => setDevMode(v)} />
          </div>
        </div>
        <div hidden={!show('debug.saveDraw')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('debug.saveDraw')}</span>
              <HelpTip alwaysVisible content={t('debug.saveDrawHint')} />
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton ariaLabel={t('debug.saveDraw')} value={saveDraw} onChange={(v) => setSaveDraw(v)} />
          </div>
        </div>
        <TaskVideoSettings devMode={devMode} />
      </div>
      {/* 独立调试信息悬浮窗（桌面端专属；仅 Windows 支持） */}
      {isTauri() && backendOS === 'windows' && (
        <div hidden={!show('debug.debugOverlayTitle')} className="mp-card">
          <div className="mp-set-row">
            <div className="mp-set-row-left">
              <div className="mp-set-row-label">
                <span>{t('debug.debugOverlayTitle')}</span>
                <HelpTip alwaysVisible content={t('debug.debugOverlayHint')} />
              </div>
            </div>
            <div className="mp-set-row-right">
              <SwitchButton
                ariaLabel={t('debug.debugOverlayTitle')}
                value={debugOverlay.enabled}
                onChange={(v) => setDebugOverlay({ enabled: v })}
              />
            </div>
          </div>
          {debugOverlay.enabled && (
            <div className="px-4 py-4 border-t border-border bg-bg-canvas space-y-4 text-xs">
              <div className="flex items-center justify-between gap-3 text-xs">
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-text-primary">
                    {t('debug.island')}
                  </span>
                </div>
                <SwitchButton ariaLabel={t('debug.island')} value={!!debugOverlay.island} onChange={(island) => setDebugOverlay({ island })} />
              </div>
              {debugOverlay.island && <>
                <div className="flex items-center justify-between gap-3">
                  <span>{t('debug.islandMode')}</span>
                  <SelectDropdown
                    ariaLabel={t('debug.islandMode')}
                    value={debugOverlay.islandMode ?? 'full'}
                    options={debugModes.map(value => ({ value, label: t(`debug.${value}`) }))}
                    triggerClassName="!h-8 text-xs"
                    minMenuWidth={180}
                    onChange={value => {
                      if (isDebugMode(value)) setDebugOverlay({ islandMode: value });
                    }}
                  />
                </div>
                <div className="flex items-center justify-between gap-3">
                  <span>{t('settings.fishingOverlayPlacementMode')}</span>
                  <SelectDropdown
                    ariaLabel={t('settings.fishingOverlayPlacementMode')}
                    value={debugOverlay.placementMode ?? 'game'}
                    options={[
                      { value: 'game', label: t('settings.fishingOverlayPlacementGame') },
                      { value: 'desktop', label: t('settings.fishingOverlayPlacementDesktop') },
                    ]}
                    triggerClassName="!h-8 text-xs"
                    onChange={value => setDebugOverlay({ placementMode: value === 'desktop' ? 'desktop' : 'game' })}
                  />
                </div>
                {desktop && <p className="text-text-secondary">{t('settings.fishingOverlayPlacementModeHint')}</p>}
                <p className="text-text-secondary">{t('debug.islandHint')}</p>
              </>}

              {/* 显示时机 */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="font-semibold text-text-primary">
                  {t('debug.debugOverlayShowMode')}
                </span>
                <Segmented
                  semantic="toggle"
                  ariaLabel={t('debug.debugOverlayShowMode')}
                  value={debugOverlay.showMode}
                  onChange={(value) => setDebugOverlay({ showMode: value })}
                  options={(['always', 'whenRunning'] as const).map((value) => ({
                    value,
                    label: value === 'always'
                      ? t('debug.debugOverlayShowAlways')
                      : t('debug.debugOverlayShowWhenRunning'),
                  }))}
                />
              </div>

              {/* 停靠位置 */}
              <div className="pt-3 border-t border-border space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-text-primary">
                    {desktop ? t('settings.fishingOverlayDesktopPosition') : t('debug.debugOverlayPosition')}
                  </span>
                  {position === 'custom' && (
                    <button
                      type="button"
                      onClick={() => choosePosition(desktop ? 'top-center' : 'top-left')}
                      className="mp-btn mp-btn-sm mp-btn-ghost inline-flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" />
                      {t('debug.debugOverlayResetPos')}
                    </button>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-2">
                  {DEBUG_OVERLAY_POSITIONS.map((pos) => (
                    <button
                      key={pos}
                      type="button"
                      onClick={() => choosePosition(pos)}
                      className={`px-2.5 py-1.5 text-xs font-medium rounded-md border text-center transition-colors ${
                        position === pos
                          ? 'mp-btn-selected'
                          : 'bg-bg-elevated border-border text-text-secondary hover:bg-bg-hover hover:text-text-primary'
                      }`}
                    >
                      {t(`debug.debugOverlayPos.${pos}`)}
                    </button>
                  ))}
                </div>
                {position === 'custom' && (
                  <p className="text-caption text-text-muted">
                    {desktop ? t('settings.fishingOverlayPosDesktopCustom', {
                      x: debugOverlay.desktopCustomX ?? 0,
                      y: debugOverlay.desktopCustomY ?? 0,
                    }) : t('debug.debugOverlayCustomPos', {
                      x: debugOverlay.customX ?? 0,
                      y: debugOverlay.customY ?? 0,
                    })}
                  </p>
                )}
              </div>

              {/* 背景不透明度 */}
              <div className="pt-3 border-t border-border flex items-center justify-between gap-3">
                <span className="font-semibold text-text-primary">
                  {t('debug.debugOverlayOpacity')}
                </span>
                <div className="flex items-center gap-2 w-44">
                  <Slider
                    label={t('debug.debugOverlayOpacity')}
                    min={35}
                    max={100}
                    step={1}
                    percent
                    value={debugOverlay.opacity}
                    onChange={next => setDebugOverlay({ opacity: next })}
                    className="flex-1"
                  />
                  <span className="font-mono text-text-primary w-9 text-right">
                    {debugOverlay.opacity}%
                  </span>
                </div>
              </div>

              {/* 显示 detail 详细调试日志 */}
              <div className="pt-3 border-t border-border flex items-center justify-between gap-3">
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-text-primary">
                    {t('debug.debugOverlayShowDetail')}
                  </span>
                  <HelpTip alwaysVisible content={t('debug.debugOverlayShowDetailHint')} />
                </div>
                <SwitchButton
                  ariaLabel={t('debug.debugOverlayShowDetail')}
                  value={debugOverlay.showDetailLogs}
                  onChange={(v) => setDebugOverlay({ showDetailLogs: v })}
                />
              </div>

              {/* 锁定鼠标穿透 */}
              <div className="pt-3 border-t border-border flex items-center justify-between gap-3">
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-text-primary">
                    {t('debug.debugOverlayLock')}
                  </span>
                  <HelpTip alwaysVisible content={t('debug.debugOverlayLockHint')} />
                </div>
                <SwitchButton
                  ariaLabel={t('debug.debugOverlayLock')}
                  value={debugOverlay.clickThroughLocked}
                  onChange={(v) => setDebugOverlay({ clickThroughLocked: v })}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* 版本、系统与路径信息 */}
      <div hidden={!show('settings.cards.envDiagnostics', 'debug.obsycfwVersion', 'debug.systemInfo')} className="mp-card">
        <div className="mp-card-head">
          <h3 className="mp-card-title">{t('settings.cards.envDiagnostics')}</h3>
          {tauriRuntime && (
            <div className="flex items-center gap-2">
              <DirectoryButton kind="config" />
              <DirectoryButton kind="logs" />
            </div>
          )}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 text-xs">
          <div className="px-4 py-2 border-b sm:border-r border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">
              {t('debug.appVersion', { name: projectInterface?.name || 'Obsyc' })}
            </span>
            <span className="font-mono text-text-primary truncate">{version}</span>
          </div>
          <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">{t('debug.obsycfwVersion')}</span>
            <span className="font-mono text-text-primary truncate">{obsycfwVersion || '—'}</span>
          </div>
          <div className="px-4 py-2 border-b sm:border-r border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">{t('debug.mxuVersion')}</span>
            <span className="font-mono text-text-primary truncate">{mxuVersion || '—'}</span>
          </div>
          <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">{t('debug.tauriVersion')}</span>
            <span className="font-mono text-text-primary truncate">
              {systemInfo?.tauriVersion || '—'}
            </span>
          </div>
          <div className="px-4 py-2 border-b sm:border-r border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">{t('debug.runtimeEnv')}</span>
            <span className="text-text-primary truncate">
              {tauriRuntime ? t('debug.envTauri') : t('debug.envBrowser')}
            </span>
          </div>
          <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-3 min-w-0">
            <span className="text-text-muted shrink-0">{t('debug.systemInfo')}</span>
            <span className="font-mono text-text-primary truncate">
              {systemInfo
                ? `${systemInfo.osVersion || systemInfo.os} ${systemInfo.arch}`.trim()
                : '—'}
            </span>
          </div>
          {tauriRuntime && (
            <>
              <div className="px-4 py-2 border-b sm:border-r border-border flex items-center justify-between gap-3 min-w-0">
                <span className="text-text-muted shrink-0">{t('debug.cwdLabel')}</span>
                <span className="font-mono text-text-primary truncate" data-mp-tooltip={cwd || ''}>
                  {cwd || '—'}
                </span>
              </div>
              <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-3 min-w-0">
                <span className="text-text-muted shrink-0">{t('debug.exeDirLabel')}</span>
                <span className="font-mono text-text-primary truncate" data-mp-tooltip={exeDir || ''}>
                  {exeDir || '—'}
                </span>
              </div>
              <div className="px-4 py-2 sm:col-span-2 flex items-center justify-between gap-3 min-w-0">
                <span className="text-text-muted shrink-0">{t('debug.webview2DirLabel')}</span>
                <span className="font-mono text-text-primary truncate">
                  {webview2Dir
                    ? webview2Dir.system
                      ? t('debug.webview2System')
                      : webview2Dir.path
                    : '—'}
                </span>
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
