import { useSettingMatch } from '@/features/settings/settingFilter';
import { Slider } from '@/components/ui/Slider';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { isWindowsOS } from '@/utils/paths';
import { SwitchButton } from '@/components/ui/FormControls';
import { HelpTip } from '@/components/ui/HelpTip';
import { TaskSettingsSection } from './TaskSettingsSection';
import { Segmented } from '@/components/ui/Segmented';

export function GameEngineSection() {
  const show = useSettingMatch();
  const sections = useAppStore(state => state.projectInterface?.setting);
  const showEngine = show('settings.cards.engineAndCompat', 'debug.tcpCompatMode') ||
    sections?.some(group => group.name === 'game_engine' &&
      group.option?.some(key => key !== 'GameDisplayProfile' && show(key)));
  const { t } = useTranslation();
  const {
    win32CaptureCompatibility,
    releaseWindowWhenIdle,
    hdrCaptureMode,
    hdrBrightness,
    setHdrCaptureMode,
    setHdrBrightness,
    backendOS,
    tcpCompatMode,
    changeSetting,
  } = useAppStore(
    useShallow((state) => ({
      win32CaptureCompatibility: state.win32CaptureCompatibility,
      releaseWindowWhenIdle: state.releaseWindowWhenIdle,
      hdrCaptureMode: state.hdrCaptureMode,
      hdrBrightness: state.hdrBrightness,
      setHdrCaptureMode: state.setHdrCaptureMode,
      setHdrBrightness: state.setHdrBrightness,
      backendOS: state.backendOS,
      tcpCompatMode: state.tcpCompatMode,
      changeSetting: state.changeSetting,
    })),
  );
  return (
    <section id="section-game-engine" className="@container space-y-4">
      <h2 className="text-base font-bold text-text-primary">{t('settings.nav.gameEngine')}</h2>
      <div hidden={!show('settings.cards.displayAndCapture', 'settings.hdrCapture', 'settings.hdrBrightness', 'settings.win32CaptureCompatibility', 'settings.releaseWindowWhenIdle', 'GameDisplayProfile')} className="mp-card">
        <div className="mp-card-head">
          <h3 className="mp-card-title">{t('settings.cards.displayAndCapture')}</h3>
        </div>
        <TaskSettingsSection
          sectionNames={['game_engine']}
          includeOption={(key) => key === 'GameDisplayProfile'}
          embedded
          cardKey="settings.cards.displayAndCapture"
        />
        {/* HDR 截取与色调映射只在 Windows WGC 采集链路上存在，
              非 Windows 平台显示这两个开关只会让人以为打开了什么。 */}
        {isWindowsOS(backendOS) && (
          <>
            <div hidden={!show('settings.win32CaptureCompatibility', 'settings.cards.displayAndCapture')} className="mp-set-row">
              <div className="mp-set-row-left">
                <div className="mp-set-row-label">
                  <span>{t('settings.win32CaptureCompatibility')}</span>
                  <HelpTip alwaysVisible content={t('settings.win32CaptureCompatibilityHint')} />
                </div>
              </div>
              <div className="mp-set-row-right">
                <SwitchButton
                  ariaLabel={t('settings.win32CaptureCompatibility')}
                  value={win32CaptureCompatibility}
                  onChange={(v) => changeSetting('win32CaptureCompatibility', v)}
                />
              </div>
            </div>
            <div hidden={!show('settings.hdrCapture', 'settings.cards.displayAndCapture')} className="mp-set-row">
              <div className="mp-set-row-left">
                <div className="mp-set-row-label">
                  <span>{t('settings.hdrCapture')}</span>
                  <HelpTip
                    alwaysVisible
                    content={`${t('settings.hdrCaptureHint')} ${t('settings.hdrModeReconnectHint')}`}
                  />
                </div>
              </div>
              <div className="mp-set-row-right">
                <Segmented
                  semantic="toggle"
                  ariaLabel={t('settings.hdrCapture')}
                  value={hdrCaptureMode}
                  onChange={setHdrCaptureMode}
                  options={[
                    { value: 'auto', label: t('settings.hdrModeAuto') },
                    { value: 'force', label: t('settings.hdrModeForce') },
                    { value: 'off', label: t('settings.hdrModeOff') },
                  ]}
                />
              </div>
            </div>

            <div hidden={!show('settings.hdrBrightness', 'settings.cards.displayAndCapture')} className={clsx('mp-set-row @max-lg:flex-col @max-lg:items-stretch @max-lg:gap-2', hdrCaptureMode === 'off' && 'opacity-50')}>
              <div className="mp-set-row-left">
                <label htmlFor="hdr-brightness-slider" className="mp-set-row-label">
                  <span>{t('settings.hdrBrightness')}</span>
                  <HelpTip alwaysVisible content={t('settings.hdrBrightnessHint')} />
                </label>
              </div>
              <div className="mp-set-row-right">
                <Slider
                  id="hdr-brightness-slider"
                  min={50}
                  max={150}
                  step={5}
                  percent
                  value={hdrBrightness}
                  disabled={hdrCaptureMode === 'off'}
                  onChange={setHdrBrightness}
                  className="w-[150px] @max-lg:flex-1"
                />
                <span className="w-10 text-right text-xs font-mono font-semibold text-text-secondary tabular-nums">
                  {hdrBrightness}%
                </span>
                <button
                  type="button"
                  disabled={hdrCaptureMode === 'off' || hdrBrightness === 100}
                  onClick={() => setHdrBrightness(100)}
                  className="mp-btn mp-btn-sm mp-btn-ghost disabled:opacity-40"
                >
                  {t('common.reset')}
                </button>
              </div>
            </div>
          </>
        )}
        {/* 截图捕获导致掉帧的问题只在 Windows 上出现 */}
        {isWindowsOS(backendOS) && (
          <div hidden={!show('settings.releaseWindowWhenIdle', 'settings.cards.displayAndCapture')} className="mp-set-row">
            <div className="mp-set-row-left">
              <div className="mp-set-row-label">
                <span>{t('settings.releaseWindowWhenIdle')}</span>
                <HelpTip alwaysVisible content={t('settings.releaseWindowWhenIdleHint')} />
              </div>
            </div>
            <div className="mp-set-row-right">
              <SwitchButton
                ariaLabel={t('settings.releaseWindowWhenIdle')}
                value={releaseWindowWhenIdle}
                onChange={(v) => changeSetting('releaseWindowWhenIdle', v)}
              />
            </div>
          </div>
        )}
      </div>
      <TaskSettingsSection sectionNames={['macos_host']} />
      <div hidden={!showEngine} className="mp-card">
        <div className="mp-card-head">
          <h3 className="mp-card-title">{t('settings.cards.engineAndCompat')}</h3>
        </div>
        <TaskSettingsSection
          sectionNames={['game_engine']}
          includeOption={(key) => key !== 'GameDisplayProfile'}
          embedded
          cardKey="settings.cards.engineAndCompat"
        />
        <div hidden={!show('debug.tcpCompatMode', 'settings.cards.engineAndCompat')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('debug.tcpCompatMode')}</span>
              <HelpTip alwaysVisible content={t('debug.tcpCompatModeHint')} />
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton ariaLabel={t('debug.tcpCompatMode')} value={tcpCompatMode} onChange={(v) => changeSetting('tcpCompatMode', v)} />
          </div>
        </div>
      </div>
    </section>
  );
}
