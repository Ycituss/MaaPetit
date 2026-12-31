import { setExplorationEnabled, useExplorationStore } from '@/services/explorationService';
import { explorationFeatures } from '@/types/exploration';
import { useCallback, useEffect, useRef } from 'react';
import { useAppStore } from '@/stores/appStore';
import { invoke } from '@tauri-apps/api/core';
import { useUiScaleStore } from '@/stores/uiScaleStore';
import { bindGlobalHotkeys, bindSprintHotkeys, isGlobalHotkeyActive, sprintShortcut } from '@/services/globalHotkeys';
import { loggers } from '@/utils/logger';
import { toast } from 'sonner';
import { isTauri } from '@/utils/windowUtils';
import type { AppBindings } from './useAppBindings';

const NON_TEXT_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'image',
  'radio',
  'range',
  'reset',
  'submit',
]);

const BROWSER_CTRL_KEYS = new Set(['f', 's', 'u', 'p', 'g', 'j', 'h', 'd', 'n', 't', 'w']);

const log = loggers.app;

export function useAppHotkeys(bindings: AppBindings) {
  const { t } = bindings;
  // 禁用浏览器默认右键菜单（让自定义菜单生效）
  useEffect(() => {
    const handleContextMenu = (e: MouseEvent) => {
      // 允许输入框和文本区域的默认右键菜单
      const target = e.target as HTMLElement;
      if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable) {
        return;
      }
      e.preventDefault();
    };

    document.addEventListener('contextmenu', handleContextMenu);
    return () => document.removeEventListener('contextmenu', handleContextMenu);
  }, []);

  // 屏蔽浏览器默认快捷键 & 应用内快捷键
  const devMode = useAppStore((state) => state.devMode);

  // 生成统一的快捷键组合字符串，例如：Ctrl+Shift+F10、Alt+Enter、F10
  function getKeyCombo(e: KeyboardEvent): string {
    const parts: string[] = [];
    if (e.ctrlKey || e.metaKey) parts.push('Ctrl');
    if (e.altKey) parts.push('Alt');
    if (e.shiftKey) parts.push('Shift');

    let key = e.key;
    // 过滤纯修饰键
    if (key === 'Control' || key === 'Shift' || key === 'Alt' || key === 'Meta') {
      return parts.join('+');
    }

    // 统一大小写：Function 键保持原样，其他转大写单字母
    if (/^f\d+$/i.test(key)) {
      key = key.toUpperCase();
    } else if (key.length === 1) {
      key = key.toUpperCase();
    }

    parts.push(key);
    return parts.join('+');
  }

  useEffect(() => {
    const shouldIgnoreHotkey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (!el) return false;
      // 输入场景不触发（避免在输入框/文本编辑时误触）
      const tag = el.tagName?.toLowerCase();
      if (tag === 'input') {
        const type = (el as HTMLInputElement).type?.toLowerCase() ?? '';
        return !NON_TEXT_INPUT_TYPES.has(type);
      }
      if (tag === 'textarea' || tag === 'select') return true;
      if (el.isContentEditable) return true;
      const role = el.getAttribute?.('role');
      if (role === 'textbox') return true;
      return false;
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      const key = e.key.toLowerCase();
      const blockRefresh = import.meta.env.PROD && !devMode;
      const browserCombo = (e.ctrlKey || e.metaKey) && (
        BROWSER_CTRL_KEYS.has(key) || (e.shiftKey && key === 'i') || (blockRefresh && key === 'r')
      );

      // 桌面端阻止浏览器默认动作后，仍允许用户绑定的组合键走本地分发和注册失败回退。
      if (browserCombo || (blockRefresh && e.key === 'F5')) {
        const consumed = e.defaultPrevented;
        e.preventDefault();
        if (!isTauri() || consumed || e.isComposing) return;
      }

      // 应用内快捷键：开始/结束任务（默认 F10/F11，可在设置中自定义，支持组合键）
      // 使用自定义事件通知 Toolbar 组件，以复用现有启动/停止逻辑
      if (e.repeat) return;
      if (shouldIgnoreHotkey(e)) return;
      let combo = getKeyCombo(e);
      if (!combo) {
        return;
      }

      const { hotkeys, currentPage } = useAppStore.getState();
      // 保留单独的 F5 刷新限制和设置页的搜索快捷键。
      if ((blockRefresh && combo === 'F5') || (combo === 'Ctrl+F' && currentPage === 'settings')) return;
      // 桌面端仅跳过已成功注册的按键。远程 Web 保持原有的全局模式行为。
      if (hotkeys?.globalEnabled && (!isTauri() || isGlobalHotkeyActive(combo))) return;

      const startKey = hotkeys?.startTasks || 'F10';
      const stopKey = hotkeys?.stopTasks || 'F11';
      const toggleDialogueKey = hotkeys?.toggleDialogue || 'F9';

      const state = useAppStore.getState();
      const assigned = [startKey, stopKey, toggleDialogueKey, state.minimapSettings.editHotkey];
      const lowerCombo = combo.toLowerCase();
      if (e.shiftKey && state.instances.some((i) => i.isRunning)
          && !assigned.some((key) => key?.toLowerCase() === lowerCombo)) {
        combo = assigned.find((key) => key && sprintShortcut(key)?.toLowerCase() === lowerCombo) ?? combo;
      }

      if (combo === startKey) {
        e.preventDefault();
        document.dispatchEvent(
          new CustomEvent('mxu-start-tasks', { detail: { source: 'hotkey', combo } }),
        );
        return;
      }

      if (combo === stopKey) {
        e.preventDefault();
        document.dispatchEvent(
          new CustomEvent('mxu-stop-tasks', { detail: { source: 'hotkey', combo } }),
        );
        return;
      }

      if (combo === toggleDialogueKey && isTauri()) {
        e.preventDefault();
        const store = useAppStore.getState();
        const assistOn = useExplorationStore.getState().enabled;
        const next = !assistOn;
        if (next) {
          const hasAny = explorationFeatures.some(({ key }) => !!store.explorationSettings[key]);
          if (!hasAny) {
            for (const feature of explorationFeatures) {
              store.setExplorationFeature(feature.key, feature.defaultValue);
            }
          }
          setExplorationEnabled(true);
        } else {
          setExplorationEnabled(false);
        }
        toast.info(
          next
            ? t('residentAssist.toastEnabled', { hotkey: toggleDialogueKey })
            : t('residentAssist.toastPaused', { hotkey: toggleDialogueKey }),
          {
            id: 'dialogue-hotkey-toggle',
          },
        );
        return;
      }

      // 保留用户已有的任务快捷键优先级，不接管浏览器缩放。
      if (combo === 'Ctrl+0' && isTauri() && !e.defaultPrevented && !isGlobalHotkeyActive(combo)) {
        e.preventDefault();
        void useUiScaleStore.getState().apply(100);
        return;
      }

      // F12 - 开发者工具（生产环境屏蔽）
      if (e.key === 'F12' && import.meta.env.PROD) {
        e.preventDefault();
        return;
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [devMode]);

  // 全局快捷键（窗口失焦时也生效；支持键盘及鼠标中键/侧键）
  const running = useAppStore((state) => state.instances.some((i) => i.isRunning));
  const hotkeys = useAppStore((state) => state.hotkeys);
  const minimapEditHotkey = useAppStore((state) => state.minimapSettings.editHotkey);
  const lastStartTimeRef = useRef(0);
  const lastDialogueToggleTimeRef = useRef(0);

  const triggerGlobalAction = useCallback(
    (action: 'start' | 'stop' | 'toggleDialogue' | 'minimapEdit') => {
      const capture = document.documentElement.dataset.obsycKeyCapture;
      if (capture === 'active' || Number(capture) > Date.now()) return;
      const store = useAppStore.getState();
      const startKey = store.hotkeys?.startTasks || 'F10';
      const stopKey = store.hotkeys?.stopTasks || 'F11';
      const toggleDialogueKey = store.hotkeys?.toggleDialogue || 'F9';
      const formatHotkeyLabel = (k: string) =>
        k === 'MouseX1'
          ? t('mouseKey.x1')
          : k === 'MouseX2'
            ? t('mouseKey.x2')
            : k === 'MouseMiddle'
              ? t('mouseKey.middle')
              : k;
      const GLOBAL_HOTKEY_THROTTLE_MS = 1000;
      const DIALOGUE_TOGGLE_THROTTLE_MS = 400;
      const now = Date.now();
      if (action === 'minimapEdit') {
        void invoke<boolean>('get_minimap_edit_mode')
          .then((cur) => invoke('set_minimap_edit_mode', { editing: !cur }))
          .catch((err) => log.warn('切换小地图编辑态失败:', err));
      } else if (action === 'start') {
        if (now - lastStartTimeRef.current < GLOBAL_HOTKEY_THROTTLE_MS) return;
        lastStartTimeRef.current = now;
        document.dispatchEvent(
          new CustomEvent('mxu-start-tasks', {
            detail: { source: 'global-hotkey', combo: startKey },
          }),
        );
      } else if (action === 'stop') {
        document.dispatchEvent(
          new CustomEvent('mxu-stop-tasks', {
            detail: { source: 'global-hotkey', combo: stopKey },
          }),
        );
      } else if (action === 'toggleDialogue') {
        if (now - lastDialogueToggleTimeRef.current < DIALOGUE_TOGGLE_THROTTLE_MS) return;
        lastDialogueToggleTimeRef.current = now;
        const assistOn = useExplorationStore.getState().enabled;
        const next = !assistOn;
        const label = formatHotkeyLabel(toggleDialogueKey);
        if (next) {
          const hasAny = explorationFeatures.some(({ key }) => !!store.explorationSettings[key]);
          if (!hasAny) {
            for (const feature of explorationFeatures) {
              store.setExplorationFeature(feature.key, feature.defaultValue);
            }
          }
          setExplorationEnabled(true);
        } else {
          setExplorationEnabled(false);
        }
        toast.info(
          next
            ? t('residentAssist.toastEnabled', { hotkey: label })
            : t('residentAssist.toastPaused', { hotkey: label }),
          {
            id: 'dialogue-hotkey-toggle',
          },
        );
      }
    },
    [t],
  );

  useEffect(() => {
    const { setGlobalHotkeyError } = useAppStore.getState();
    setGlobalHotkeyError(null);
    if (!isTauri()) return;
    const minimapKey = minimapEditHotkey?.trim();
    if (!hotkeys?.globalEnabled && !minimapKey) return;

    const startKey = hotkeys?.startTasks || 'F10';
    const stopKey = hotkeys?.stopTasks || 'F11';
    const toggleDialogueKey = hotkeys?.toggleDialogue || 'F9';
    const taskKeys = hotkeys?.globalEnabled
      ? { start: startKey, stop: stopKey, toggleDialogue: toggleDialogueKey }
      : {};
    return bindGlobalHotkeys(
      { ...taskKeys, minimapEdit: minimapKey },
      triggerGlobalAction,
      setGlobalHotkeyError,
    );
  }, [hotkeys?.globalEnabled, hotkeys?.startTasks, hotkeys?.stopTasks, hotkeys?.toggleDialogue, minimapEditHotkey, triggerGlobalAction]);

  // 仅在任务运行期间增量挂接 Shift+Fn 奔跑备用热键，不重注册主快捷键。
  useEffect(() => {
    if (!running || !isTauri()) return;
    const minimapKey = minimapEditHotkey?.trim();
    if (!hotkeys?.globalEnabled && !minimapKey) return;

    const startKey = hotkeys?.startTasks || 'F10';
    const stopKey = hotkeys?.stopTasks || 'F11';
    const toggleDialogueKey = hotkeys?.toggleDialogue || 'F9';
    const taskKeys = hotkeys?.globalEnabled
      ? { start: startKey, stop: stopKey, toggleDialogue: toggleDialogueKey }
      : {};
    return bindSprintHotkeys(
      { ...taskKeys, minimapEdit: minimapKey },
      triggerGlobalAction,
    );
  }, [running, hotkeys?.globalEnabled, hotkeys?.startTasks, hotkeys?.stopTasks, hotkeys?.toggleDialogue, minimapEditHotkey, triggerGlobalAction]);
}
