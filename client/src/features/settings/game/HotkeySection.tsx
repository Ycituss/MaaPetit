import { useSettingMatch } from '@/features/settings/settingFilter';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { SwitchButton, buildHotkeyCombo } from '@/components/ui/FormControls';
import { isWaylandSession, isWindowsOS } from '@/utils/paths';
import { HelpTip } from '@/components/ui/HelpTip';
import { KeycapButton } from '@/components/ui/KeycapButton';

type HotkeyField = 'startTasks' | 'stopTasks' | 'toggleDialogue';

export const DEFAULT_HOTKEYS: Record<HotkeyField, string> = {
  startTasks: 'F10',
  stopTasks: 'F11',
  toggleDialogue: 'F9',
};

const MOUSE_BUTTON_NAMES: Record<number, string> = {
  1: 'MouseMiddle',
  3: 'MouseX1',
  4: 'MouseX2',
};

export function HotkeySection({ embedded = false }: { embedded?: boolean } = {}) {
  const show = useSettingMatch();
  const { t } = useTranslation();
  const { hotkeys, setHotkeys } = useAppStore(
    useShallow((state) => ({
      hotkeys: state.hotkeys,
      setHotkeys: state.setHotkeys,
    })),
  );
  const globalHotkeyError = useAppStore((state) => state.globalHotkeyError);
  const backendOS = useAppStore((state) => state.backendOS);
  const [recordingField, setRecordingField] = useState<HotkeyField | null>(null);

  /**
   * 鼠标侧键 / 中键只能由 Windows 后端消费：Rust 的 `set_mouse_hotkeys` 整个实现包在
   * `#[cfg(windows)]` 里，其他平台是空函数。Linux 上继续允许录制等于记录一个
   * 永远不会触发的快捷键，而且界面看不出它没生效 —— 直接不让录。
   */
  const mouseKeysSupported = isWindowsOS(backendOS);

  /**
   * Wayland 会话下全局快捷键不可靠：`tauri-plugin-global-shortcut` 的 Linux 实现是
   * X11 `XGrabKey`，拿不到 Wayland 原生窗口的按键，注册会“成功”但按下去没反应。
   * 这里只提示、不禁用 —— X11 会话仍然可用。
   */
  const waylandSession = isWaylandSession();

  const formatHotkeyDisplay = (value: string): string => {
    if (value === 'MouseMiddle') return t('mouseKey.middleFull');
    if (value === 'MouseX1') return t('mouseKey.x1Full');
    if (value === 'MouseX2') return t('mouseKey.x2Full');
    return value;
  };
  const toggleDialogueKey = hotkeys.toggleDialogue || DEFAULT_HOTKEYS.toggleDialogue;
  const hasConflict =
    hotkeys.startTasks === hotkeys.stopTasks ||
    toggleDialogueKey === hotkeys.startTasks ||
    toggleDialogueKey === hotkeys.stopTasks;

  useEffect(() => {
    if (!recordingField) return;
    document.documentElement.dataset.obsycKeyCapture = 'active';

    const finishRecording = () => {
      document.documentElement.dataset.obsycKeyCapture = String(Date.now() + 300);
      setRecordingField(null);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === 'Escape') {
        finishRecording();
        return;
      }
      const combo = buildHotkeyCombo(e as unknown as Parameters<typeof buildHotkeyCombo>[0]);
      if (!combo) return;
      const latest = useAppStore.getState().hotkeys;
      setHotkeys({
        ...latest,
        [recordingField]: combo,
      });
      finishRecording();
    };

    const isTargetActiveKeycap = (target: EventTarget | null) =>
      target instanceof Element &&
      Boolean(target.closest(`[data-keycap-record-id="${recordingField}"]`));

    const onMouseDown = (e: MouseEvent) => {
      const onActiveKeycap = isTargetActiveKeycap(e.target);
      if (onActiveKeycap) {
        // 当前平台不支持鼠标键时不要录制，否则会记下一个永远不会触发的快捷键。
        if (!mouseKeysSupported) {
          finishRecording();
          return;
        }
        const mouseName = MOUSE_BUTTON_NAMES[e.button];
        if (mouseName) {
          e.preventDefault();
          e.stopPropagation();
          const latest = useAppStore.getState().hotkeys;
          setHotkeys({
            ...latest,
            [recordingField]: mouseName,
          });
          finishRecording();
        }
        return;
      }
      finishRecording();
    };

    const onAuxClick = (e: MouseEvent) => {
      if (isTargetActiveKeycap(e.target)) {
        e.preventDefault();
      }
    };

    const onWindowBlur = () => {
      finishRecording();
    };

    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('mousedown', onMouseDown, true);
    window.addEventListener('auxclick', onAuxClick, true);
    window.addEventListener('blur', onWindowBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('mousedown', onMouseDown, true);
      window.removeEventListener('auxclick', onAuxClick, true);
      window.removeEventListener('blur', onWindowBlur);
      document.documentElement.dataset.obsycKeyCapture = String(Date.now() + 300);
    };
  }, [recordingField, setHotkeys, mouseKeysSupported]);

  const rows: ReadonlyArray<{
    field: HotkeyField;
    labelKey: string;
    desc: string;
    value: string;
  }> = [
    {
      field: 'startTasks',
      labelKey: 'settings.hotkeysStartTasks',
      desc: t('settings.hotkeyStartDesc'),
      value: hotkeys.startTasks || DEFAULT_HOTKEYS.startTasks,
    },
    {
      field: 'stopTasks',
      labelKey: 'settings.hotkeysStopTasks',
      desc: t('settings.hotkeyStopDesc'),
      value: hotkeys.stopTasks || DEFAULT_HOTKEYS.stopTasks,
    },
    {
      field: 'toggleDialogue',
      labelKey: 'residentAssist.hotkeyToggleLabel',
      desc: mouseKeysSupported
        ? t('settings.hotkeyToggleDesc')
        : t(
            'settings.hotkeysMouseKeysUnsupported',
            '当前系统只支持键盘按键与组合键；鼠标侧键与中键仅 Windows 可用',
          ),
      value: toggleDialogueKey,
    },
  ];

  const content = (
    <div hidden={!show('settings.hotkeys', 'settings.hotkeysStartTasks', 'settings.hotkeysStopTasks', 'residentAssist.hotkeyToggleLabel', 'settings.hotkeysGlobal')} id="card-hotkeys" className="space-y-3">
      {embedded && <h3 className="text-sm font-semibold">{t('settings.hotkeys')}</h3>}

      <div className="space-y-4">
        {/* 按键映射白卡 */}
        <div hidden={!show('settings.hotkeys', 'settings.hotkeysStartTasks', 'settings.hotkeysStopTasks', 'residentAssist.hotkeyToggleLabel')} className="mp-card">
          {rows.map(({ field, labelKey, desc, value }) => {
            if (!show('settings.hotkeys', labelKey)) return null;
            const label = t(labelKey);
            const defaultVal = DEFAULT_HOTKEYS[field];
            const isRecording = recordingField === field;
            const isCustomized = value !== defaultVal;
            return (
              <div key={field} className="mp-set-row">
                <div className="mp-set-row-left">
                  <div className="mp-set-row-label">
                    <span>{label}</span>
                    <HelpTip alwaysVisible content={desc} />
                  </div>
                </div>
                <div className="mp-set-row-right">
                  {isRecording && (
                    <span className="text-xs text-text-muted">{t('settings.pressEscCancel')}</span>
                  )}
                  <KeycapButton
                    recordId={field}
                    value={formatHotkeyDisplay(value)}
                    recording={isRecording}
                    recordingLabel={t('redesign.hotkey.recording')}
                    isCustomized={isCustomized}
                    resetTitle={`${t('redesign.hotkey.resetDefault')} (${defaultVal})`}
                    ariaLabel={label}
                    onStartRecord={() => setRecordingField(isRecording ? null : field)}
                    onReset={() =>
                      setHotkeys({
                        ...hotkeys,
                        [field]: defaultVal,
                      })
                    }
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* 全局快捷键开关白卡 */}
        <div hidden={!show('settings.hotkeys', 'settings.hotkeysGlobal')} className="mp-card">
          <div className="mp-set-row">
            <div className="mp-set-row-left">
              <div className="mp-set-row-label">
                <span>{t('settings.hotkeysGlobal')}</span>
                <HelpTip alwaysVisible content={t('settings.hotkeysGlobalHint')} />
              </div>
            </div>
            <div className="mp-set-row-right">
              <SwitchButton
                ariaLabel={t('settings.hotkeysGlobal')}
                value={hotkeys.globalEnabled ?? false}
                onChange={(v) => setHotkeys({ ...hotkeys, globalEnabled: v })}
              />
            </div>
          </div>

          {waylandSession && (hotkeys.globalEnabled ?? false) && (
            <div className="px-4 py-3 border-t border-border flex items-start gap-2 text-xs leading-5 text-warning">
              <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{t('settings.hotkeysWaylandWarning')}</span>
            </div>
          )}
        </div>

        {hasConflict && (
          <div className="flex items-center gap-2 rounded-md border border-warning/35 bg-warning/10 px-3 py-2 text-xs text-warning">
            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            <span>
              {t('settings.hotkeysConflict')}
              {hotkeys.globalEnabled && ` (${t('settings.hotkeysGlobalOnlyStart')})`}
            </span>
          </div>
        )}

        {globalHotkeyError && (
          <div className="flex items-start gap-2 rounded-md border border-error/35 bg-error/10 px-3 py-2 text-xs text-error">
            <AlertCircle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
            <span>
              {globalHotkeyError.conflict
                ? t('settings.hotkeysGlobalConflict', { combo: globalHotkeyError.combo })
                : t('settings.hotkeysGlobalRegisterFailed', {
                    combo: globalHotkeyError.combo,
                    error: globalHotkeyError.message,
                  })}
            </span>
          </div>
        )}
      </div>
    </div>
  );
  if (embedded) return content;
  return (
    <section id="section-hotkeys" className="space-y-4">
      <h2 className="text-base font-bold text-text-primary">{t('settings.hotkeys')}</h2>
      {content}
    </section>
  );
}
