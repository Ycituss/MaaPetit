import { useTabEntry } from '@/components/ui/useTabEntry';
import { ResizeHandle } from '@/components/ui/ResizeHandle';
import { PageFrame, PageHeader, PageToolbar } from '@/components/ui/PageFrame';
import { isBackgroundModeEnabled, isTaskBackgroundAllowed, isTaskCompatible, isTaskAvailable } from '@/tasks';
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  ClipboardCopy,
  ClipboardPaste,
  Copy,
  Download,
  FileText,
  History,
  Pencil,
  Plus,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import { useShallow } from 'zustand/react/shallow';
import { useDropdownPosition } from '@/components/ui/SelectDropdown';
import { useMenuNavigation } from '@/components/ui/useMenuNavigation';
import { GAME_ICONS } from '@/assets/gameIcons';
import { useAppStore } from '@/stores/appStore';
import { AddTaskPanel } from './AddTaskPanel';
import { LogsPanel } from './LogsPanel';
import { EmptyInstanceGuide, TaskList } from './TaskList';
import { CheckboxMark } from '@/components/ui/TriStateCheckbox';
import { TaskDetailPanel } from './task-item/TaskDetailPanel';
import { ContextMenu, useContextMenu, type MenuItem } from '@/components/ui/ContextMenu';
import {
  FlowTabCloseController,
  getFlowTabCloseVisualState,
  INITIAL_FLOW_TAB_CLOSE_SNAPSHOT,
  type FlowTabCloseSnapshot,
} from './flowTabCloseState';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { getInterfaceLangKey } from '@/i18n';
import { resolveI18nText } from '@/services/contentResolver';
import { stripPlaintextSecretsForDegradedImport } from '@/utils/lockedSecrets';
import {
  exportFileWithToast,
  exportWithToast,
  getImportErrorType,
  importTabConfigFromClipboard,
  importTabConfigFromFile,
  materializeImportedTabTasks,
  migrateSharedTab,
} from './tabExportImport';
import type { PresetItem } from '@/types/interface';
import { useIsMobile } from '@/hooks/useIsMobile';
import { useShell } from '@/components/shell/ShellContext';
import { MobileSheet } from '@/components/ui/MobileSheet';
import { TabRail } from '@/components/ui/TabRail';
import { Segmented } from '@/components/ui/Segmented';
import { Button } from '@/components/ui/Button';

const LazyRecentlyClosedPanel = lazy(async () => {
  const module = await import('./RecentlyClosedPanel');
  return { default: module.RecentlyClosedPanel };
});

const QUEUE_WIDTH_STORAGE_KEY = 'obsyc-queue-width-v2';
const LOGS_HEIGHT_STORAGE_KEY = 'obsyc-logs-height-v2';
const DEFAULT_QUEUE_WIDTH = 320;
const MIN_QUEUE_WIDTH = 260;
const MAX_QUEUE_WIDTH = 440;
const MIN_DETAIL_WIDTH = 280;
const SPLIT_BREAKPOINT = 680;
const DEFAULT_LOGS_HEIGHT = 256;
const MIN_LOGS_HEIGHT = 160;
const MAX_LOGS_HEIGHT = 480;

// Below the breakpoint only one pane is shown. Above the upper bound even
// the widest queue fits, so resizing no longer changes the split layout.
function splitLayoutWidth(width: number) {
  const widestSplit = MAX_QUEUE_WIDTH + MIN_DETAIL_WIDTH;
  return Math.max(SPLIT_BREAKPOINT - 1, Math.min(Math.round(width), widestSplit));
}

function readStoredPx(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return fallback;
    return Math.max(min, Math.min(max, Math.round(parsed)));
  } catch {
    return fallback;
  }
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export interface FlowTabCloseState {
  openInstanceCount: number;
  isRunning: boolean;
  isEditing: boolean;
  isClosing: boolean;
}

/** Whether a desktop flow tab can be closed without stopping or losing the last flow. */
export function canCloseFlowTab({
  openInstanceCount,
  isRunning,
  isEditing,
  isClosing,
}: FlowTabCloseState): boolean {
  return openInstanceCount > 1 && !isRunning && !isEditing && !isClosing;
}

export interface FlowQuickPickItem {
  id: string;
  name: string;
  isRunning: boolean;
}

export interface FlowQuickPickMenuProps {
  instances: FlowQuickPickItem[];
  activeInstanceId: string | null | undefined;
  closingTabIds: string[];
  closeLabel: string;
  onSelect: (id: string) => void;
  onCloseInstance: (inst: FlowQuickPickItem) => void;
  onContextMenu?: (e: React.MouseEvent, id: string) => void;
}

export function FlowQuickPickMenu({
  instances,
  activeInstanceId,
  closingTabIds,
  closeLabel,
  onSelect,
  onCloseInstance,
  onContextMenu,
}: FlowQuickPickMenuProps) {
  const closingSet = useMemo(() => new Set(closingTabIds), [closingTabIds]);
  const openCount = useMemo(
    () => instances.filter((item) => !closingSet.has(item.id)).length,
    [instances, closingSet],
  );

  return (
    <>
      {instances.map((inst) => {
        const active = inst.id === activeInstanceId;
        const isClosing = closingSet.has(inst.id);
        const canClose = openCount > 1 && !inst.isRunning && !isClosing;
        return (
          <div
            key={inst.id}
            onMouseDown={(e) => {
              if (e.button === 1 && canClose) e.preventDefault();
            }}
            onContextMenu={!isClosing && onContextMenu ? (e) => onContextMenu(e, inst.id) : undefined}
            onAuxClick={(e) => {
              if (e.button !== 1 || !canClose) return;
              e.preventDefault();
              e.stopPropagation();
              onCloseInstance(inst);
            }}
            className={clsx(
              'group w-full h-8 px-1 rounded-sm transition-colors flex items-center gap-1',
              active
                ? 'mp-btn-selected'
                : 'text-text-primary hover:bg-bg-hover',
              isClosing && 'opacity-50 pointer-events-none',
            )}
          >
            <button
              type="button"
              role="menuitem"
              disabled={isClosing}
              onClick={() => onSelect(inst.id)}
              className="flex-1 min-w-0 h-full px-1.5 text-left text-reading flex items-center gap-2 rounded-xs"
            >
              {inst.isRunning && (
                <span className="w-1.5 h-1.5 rounded-full bg-accent task-running-indicator shrink-0" />
              )}
              <span className="flex-1 truncate">{inst.name}</span>
              {active && <Check className="w-3.5 h-3.5 shrink-0" />}
            </button>
            {canClose && (
              <button
                type="button"
                role="menuitem"
                data-testid={`quick-pick-close-${inst.id}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onCloseInstance(inst);
                }}
                aria-label={`${closeLabel} ${inst.name}`}
                data-mp-tooltip={closeLabel}
                className="w-6 h-6 rounded-xs inline-flex items-center justify-center text-text-muted hover:text-error hover:bg-error/10 transition-colors shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        );
      })}
    </>
  );
}

type CloseConfirmData = { ids: string[]; name?: string } | null;

function resolvePresetIcon(preset: PresetItem): string {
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

export function TasksPage() {
  const { t } = useTranslation();
  const isMobile = useIsMobile();
  const {
    showAddTaskPanel,
    setShowAddTaskPanel,
    toggleAddTaskPanel,
    setToolbarSlotEl,
    getSelectedTaskId,
    setSelectedTaskId,
    logsOpen,
    setLogsOpen,
    toggleLogs,
    canShowIntegrityBanner,
  } = useShell();

  const {
    activeInstanceId,
    instances,
    instanceTaskRunStatus,
    projectInterface,
    interfaceTranslations,
    language,
    selectedController,
    selectedResource,
    setSelectedController,
    setSelectedResource,
    globalOptionValues,
    selectAllTasks,
    setActiveInstance,
    createInstance,
    applyPreset,
    renameInstance,
    duplicateInstance,
    reorderInstances,
    updateInstance,
    startTabCloseAnimation,
    closingTabIds,
    confirmBeforeDelete,
    recentlyClosed,
    devMode,
  } = useAppStore(
    useShallow((state) => ({
      activeInstanceId: state.activeInstanceId,
      instances: state.instances,
      instanceTaskRunStatus: state.instanceTaskRunStatus,
      projectInterface: state.projectInterface,
      interfaceTranslations: state.interfaceTranslations,
      language: state.language,
      selectedController: state.selectedController,
      selectedResource: state.selectedResource,
      setSelectedController: state.setSelectedController,
      setSelectedResource: state.setSelectedResource,
      globalOptionValues: state.globalOptionValues,
      selectAllTasks: state.selectAllTasks,
      setActiveInstance: state.setActiveInstance,
      createInstance: state.createInstance,
      applyPreset: state.applyPreset,
      renameInstance: state.renameInstance,
      duplicateInstance: state.duplicateInstance,
      reorderInstances: state.reorderInstances,
      updateInstance: state.updateInstance,
      startTabCloseAnimation: state.startTabCloseAnimation,
      closingTabIds: state.closingTabIds,
      confirmBeforeDelete: state.confirmBeforeDelete,
      recentlyClosed: state.recentlyClosed,
      devMode: state.devMode,
    })),
  );

  const activeInstance = useMemo(
    () => instances.find((i) => i.id === activeInstanceId) ?? instances[0] ?? null,
    [instances, activeInstanceId],
  );
  const closingTabSet = useMemo(() => new Set(closingTabIds), [closingTabIds]);
  const openInstanceCount = instances.filter((instance) => !closingTabSet.has(instance.id)).length;

  const langKey = getInterfaceLangKey(language);
  const translations = interfaceTranslations[langKey];

  // Instance tab rail overflow, quick-pick, inline rename, add-flow dropdown & recently closed popover
  const [splitContainerEl, setSplitContainerEl] = useState<HTMLDivElement | null>(null);
  const flowBody = useTabEntry(activeInstance?.id);
  const attachFlowBody = useCallback((element: HTMLDivElement | null) => {
    flowBody.current = element;
    setSplitContainerEl(element);
  }, [flowBody]);
  const addFlowBtnRef = useRef<HTMLButtonElement>(null);
  const addFlowMenuRef = useRef<HTMLDivElement>(null);
  const quickPickBtnRef = useRef<HTMLButtonElement>(null);
  const quickPickMenuRef = useRef<HTMLDivElement>(null);
  const recentBtnRef = useRef<HTMLButtonElement>(null);

  const [railOverflow, setRailOverflow] = useState(false);
  const [addFlowOpen, setAddFlowOpen] = useState(false);
  const [quickPickOpen, setQuickPickOpen] = useState(false);
  const [flowRevealToken, setFlowRevealToken] = useState(0);
  const [showRecentlyClosed, setShowRecentlyClosed] = useState(false);
  const [renameDraft, setRenameDraft] = useState<{
    id: string;
    name: string;
    mobile: boolean;
  } | null>(null);
  const [mobileFlowSheetOpen, setMobileFlowSheetOpen] = useState(false);
  const [closeConfirm, setCloseConfirm] = useState<CloseConfirmData>(null);
  const { state: menuState, show: showMenu, hide: hideMenu } = useContextMenu();

  // A newly mounted editor would auto-focus before the breakpoint effect can clear the draft.
  const editing = renameDraft?.mobile === isMobile ? renameDraft : null;
  const editingId = editing?.id;
  const closeMobileFlowSheet = useCallback(() => {
    setMobileFlowSheetOpen(false);
    setRenameDraft(null);
  }, []);

  const closableFlowTabIds = useMemo(() => {
    if (isMobile) return new Set<string>();
    const ids = new Set<string>();
    for (const item of instances) {
      if (
        canCloseFlowTab({
          openInstanceCount,
          isRunning: item.isRunning,
          isEditing: editingId === item.id,
          isClosing: closingTabSet.has(item.id),
        })
      ) {
        ids.add(item.id);
      }
    }
    return ids;
  }, [isMobile, instances, openInstanceCount, closingTabSet, editingId]);

  const currentActiveFlowId = activeInstance?.id ?? null;
  const flowTabCloseContextRef = useRef({
    activeId: currentActiveFlowId,
    closableIds: closableFlowTabIds,
  });

  const [flowTabCloseSnapshot, setFlowTabCloseSnapshot] = useState<FlowTabCloseSnapshot>(
    INITIAL_FLOW_TAB_CLOSE_SNAPSHOT,
  );
  const flowTabCloseControllerRef = useRef<FlowTabCloseController | null>(null);
  if (!flowTabCloseControllerRef.current) {
    flowTabCloseControllerRef.current = new FlowTabCloseController(
      () => flowTabCloseContextRef.current,
      setFlowTabCloseSnapshot,
    );
  }
  const prevActiveFlowIdRef = useRef<string | null>(currentActiveFlowId);

  useLayoutEffect(() => {
    flowTabCloseContextRef.current = {
      activeId: currentActiveFlowId,
      closableIds: closableFlowTabIds,
    };
    const controller = flowTabCloseControllerRef.current;
    if (!controller) return;
    const prevId = prevActiveFlowIdRef.current;
    if (prevId !== currentActiveFlowId) {
      prevActiveFlowIdRef.current = currentActiveFlowId;
      controller.handleActiveChange(prevId, currentActiveFlowId);
    }
    controller.syncContext();
  }, [currentActiveFlowId, closableFlowTabIds]);

  useEffect(() => {
    const controller = flowTabCloseControllerRef.current;
    return () => {
      controller?.dispose();
    };
  }, []);

  // Clear breakpoint-specific popovers/sheets/context menu/inline edit when crossing the 768px threshold
  useEffect(() => {
    setAddFlowOpen(false);
    setQuickPickOpen(false);
    closeMobileFlowSheet();
    hideMenu();
  }, [isMobile, hideMenu, closeMobileFlowSheet]);

  // Resizable Queue width (260–440px clamped to available width) & Logs drawer height (160–min(480px, 60vh))
  const [queueWidth, setQueueWidth] = useState(() =>
    readStoredPx(QUEUE_WIDTH_STORAGE_KEY, DEFAULT_QUEUE_WIDTH, MIN_QUEUE_WIDTH, MAX_QUEUE_WIDTH),
  );
  const [logsHeight, setLogsHeight] = useState(() =>
    readStoredPx(LOGS_HEIGHT_STORAGE_KEY, DEFAULT_LOGS_HEIGHT, MIN_LOGS_HEIGHT, MAX_LOGS_HEIGHT),
  );
  const [containerWidth, setContainerWidth] = useState(() =>
    splitLayoutWidth(typeof window !== 'undefined' ? window.innerWidth : 1280),
  );
  const [narrowPane, setNarrowPane] = useState<'queue' | 'detail'>('queue');

  const isNarrowSplit = isMobile || containerWidth < SPLIT_BREAKPOINT;
  const maxAllowedQueueWidth = Math.max(
    MIN_QUEUE_WIDTH,
    Math.min(MAX_QUEUE_WIDTH, containerWidth - MIN_DETAIL_WIDTH),
  );
  const effectiveQueueWidth = Math.max(
    MIN_QUEUE_WIDTH,
    Math.min(queueWidth, maxAllowedQueueWidth),
  );

  // Measure split container width for responsive clamping (re-subscribes when transitioning 0 <-> 1+ flows)
  useEffect(() => {
    const el = splitContainerEl;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width;
      if (width && Number.isFinite(width)) setContainerWidth(splitLayoutWidth(width));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [splitContainerEl]);

  // In narrow split mode, automatically switch to detail pane when AddTaskPanel opens (e.g. Onboarding step 5)
  useEffect(() => {
    if (showAddTaskPanel && isNarrowSplit) {
      setNarrowPane('detail');
    }
  }, [showAddTaskPanel, isNarrowSplit]);

  // Close the overflow quick-pick dropdown once all flow tabs fit inside the rail again
  useEffect(() => {
    if (!railOverflow && quickPickOpen) {
      setQuickPickOpen(false);
    }
  }, [railOverflow, quickPickOpen]);

  const closeAddFlow = useCallback(() => setAddFlowOpen(false), []);
  const closeQuickPick = useCallback(() => setQuickPickOpen(false), []);
  const { position: addFlowPos } = useDropdownPosition({
    open: addFlowOpen && !isMobile,
    triggerRef: addFlowBtnRef,
    menuRef: addFlowMenuRef,
    onClose: closeAddFlow,
    minWidth: 280,
    maxMenuHeight: Infinity,
    align: 'start',
  });
  const { position: quickPickPos } = useDropdownPosition({
    open: quickPickOpen && !isMobile,
    triggerRef: quickPickBtnRef,
    menuRef: quickPickMenuRef,
    onClose: closeQuickPick,
    minWidth: 240,
    maxMenuHeight: 300,
    align: 'start',
  });
  const navigateAddFlow = useMenuNavigation(!!addFlowPos, addFlowMenuRef, addFlowBtnRef, closeAddFlow);
  const navigateQuickPick = useMenuNavigation(!!quickPickPos, quickPickMenuRef, quickPickBtnRef, closeQuickPick);

  // Clamp only the displayed height. Enlarging the window restores the user's preference.
  const [viewportHeight, setViewportHeight] = useState(() =>
    typeof window === 'undefined' ? 800 : window.innerHeight,
  );
  useEffect(() => {
    const onResize = () => setViewportHeight(window.innerHeight);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);
  const maxLogsHeight = Math.min(MAX_LOGS_HEIGHT, Math.round(viewportHeight * 0.6));
  const effectiveLogsHeight = Math.min(logsHeight, maxLogsHeight);

  function saveSize(key: string, value: number) {
    try {
      window.localStorage.setItem(key, String(value));
    } catch {}
  }

  const handleOpenAddFlowMenu = () => {
    setShowRecentlyClosed(false);
    if (addFlowOpen) {
      setAddFlowOpen(false);
      return;
    }
    setQuickPickOpen(false);
    setAddFlowOpen(true);
  };

  const handleOpenQuickPick = () => {
    if (quickPickOpen) {
      setQuickPickOpen(false);
      return;
    }
    setAddFlowOpen(false);
    setQuickPickOpen(true);
  };

  const handleCreateBlankFlow = () => {
    const id = createInstance(t('instance.defaultName'), false, { blank: true });
    setActiveInstance(id);
    setAddFlowOpen(false);
  };

  const handleCreateFromPreset = (presetName: string, presetLabel: string) => {
    const id = createInstance(presetLabel, true, { blank: true });
    applyPreset(id, presetName);
    setActiveInstance(id);
    setAddFlowOpen(false);
  };

  const handleImportNewFlow = async (source: 'clipboard' | 'file') => {
    setAddFlowOpen(false);
    const projectName = projectInterface?.name;
    if (!projectName || !projectInterface) return;
    try {
      const result =
        source === 'file'
          ? await importTabConfigFromFile(projectName)
          : await importTabConfigFromClipboard(projectName);
      if (!result) return;
      const { tabName } = result;
      const migration = migrateSharedTab(result.payload, useAppStore.getState());
      const { payload } = migration;
      const { tasks: importedTasks, mergedOptions } = materializeImportedTabTasks(
        payload.selectedTasks,
        projectInterface,
        projectName,
      );

      const degradedImport =
        useAppStore.getState().lockedSecrets.length > 0
          ? stripPlaintextSecretsForDegradedImport(importedTasks, payload.preActions, mergedOptions)
          : { tasks: importedTasks, preActions: payload.preActions, stripped: false };
      if (degradedImport.stripped) {
        toast.warning(t('config.lockedImportSecretsStripped'));
      }
      const displayName = tabName || t('instance.defaultName');
      const newId = createInstance(displayName, true, { blank: true });
      updateInstance(newId, {
        selectedTasks: degradedImport.tasks,
        ...(payload.controllerName !== undefined && { controllerName: payload.controllerName }),
        ...(payload.resourceName !== undefined && { resourceName: payload.resourceName }),
        ...(degradedImport.preActions !== undefined && { preActions: degradedImport.preActions }),
      });
      if (payload.controllerName) {
        setSelectedController(newId, payload.controllerName);
      }
      if (payload.resourceName) {
        setSelectedResource(newId, payload.resourceName);
      }
      setActiveInstance(newId);
      if (migration.migrated) {
        toast.warning(t('config.spotFishingRetired', { names: displayName }));
      } else {
        toast.success(t('preset.importSuccess', '已导入配置并创建自动流'));
      }
    } catch (err) {
      const errorType = getImportErrorType(err);
      if (errorType === 'project_mismatch') {
        toast.error(t('preset.importProjectMismatch'));
      } else if (errorType === 'unsupported_version') {
        toast.error(t('preset.importVersionUnsupported', { projectName }));
      } else {
        toast.error(t('preset.importFailed', '导入配置失败，请检查内容格式'));
      }
    }
  };

  const handleRequestCloseInstances = (ids: string[], singleName?: string) => {
    const closingSet = new Set(closingTabIds);
    const closable = ids.filter((id) => {
      if (closingSet.has(id)) return false;
      const target = instances.find((item) => item.id === id);
      return target && !target.isRunning;
    });
    const remainingOpenCount = instances.filter((item) => !closingSet.has(item.id)).length;
    const maxClosable = Math.max(0, remainingOpenCount - 1);
    const allowedClosable = closable.slice(0, maxClosable);
    if (allowedClosable.length === 0) return;
    if (confirmBeforeDelete) {
      setCloseConfirm({
        ids: allowedClosable,
        name: allowedClosable.length === 1 ? singleName : undefined,
      });
    } else {
      allowedClosable.forEach((id) => startTabCloseAnimation(id));
    }
  };

  const startRename = ({ id, name }: (typeof instances)[number]) => {
    setRenameDraft({ id, name, mobile: isMobile });
  };

  const setEditName = (name: string) => {
    setRenameDraft((draft) => draft && { ...draft, name });
  };

  const handleSaveRename = () => {
    const name = editing?.name.trim();
    if (editing && name) renameInstance(editing.id, name);
    setRenameDraft(null);
  };

  const handleExportFlowToClipboard = useCallback(
    (inst: (typeof instances)[number]) => {
      const projectName = projectInterface?.name;
      if (!projectName || inst.selectedTasks.length === 0) return;
      exportWithToast(
        inst,
        projectName,
        t('preset.exportShareHint', { projectName, tabName: inst.name }),
        t('preset.exportShareFooter', { projectName }),
        {
          success: t('preset.exportSuccess'),
          failed: t('preset.exportFailed'),
        },
        projectInterface?.option,
      );
    },
    [projectInterface?.name, projectInterface?.option, t],
  );

  const handleExportFlowToFile = useCallback(
    (inst: (typeof instances)[number]) => {
      const projectName = projectInterface?.name;
      if (!projectName || inst.selectedTasks.length === 0) return;
      exportFileWithToast(
        inst,
        projectName,
        t('preset.exportShareHint', { projectName, tabName: inst.name }),
        t('preset.exportShareFooter', { projectName }),
        {
          success: t('preset.exportFileSuccess'),
          failed: t('preset.exportFileFailed'),
        },
        projectInterface?.option,
      );
    },
    [projectInterface?.name, projectInterface?.option, t],
  );

  const openInstanceContextMenu = (e: React.MouseEvent, instId: string) => {
    const instIndex = instances.findIndex((item) => item.id === instId);
    const inst = instances[instIndex];
    if (!inst) return;
    const projectName = projectInterface?.name;
    const otherClosableIds = instances
      .filter((item) => item.id !== inst.id && !item.isRunning)
      .map((item) => item.id);
    const rightClosableIds = instances
      .slice(instIndex + 1)
      .filter((item) => !item.isRunning)
      .map((item) => item.id);
    const items: MenuItem[] = [
      {
        id: 'rename',
        label: t('contextMenu.renameInstance', '重命名'),
        shortcut: t('contextMenu.doubleClick'),
        onClick: () => startRename(inst),
      },
      {
        id: 'duplicate',
        label: t('contextMenu.duplicateInstance', '复制自动流'),
        onClick: () => duplicateInstance(inst.id),
      },
      { id: 'div-move', label: '', divider: true },
      {
        id: 'move-left',
        label: t('contextMenu.moveLeft', '向左移动'),
        disabled: instIndex <= 0,
        onClick: () => reorderInstances(instIndex, instIndex - 1),
      },
      {
        id: 'move-right',
        label: t('contextMenu.moveRight', '向右移动'),
        disabled: instIndex >= instances.length - 1,
        onClick: () => reorderInstances(instIndex, instIndex + 1),
      },
      { id: 'div-export', label: '', divider: true },
      {
        id: 'export-clipboard',
        label: t('contextMenu.exportToClipboard', '复制配置到剪贴板'),
        disabled: !projectName || inst.selectedTasks.length === 0,
        onClick: () => handleExportFlowToClipboard(inst),
      },
      {
        id: 'export-file',
        label: t('contextMenu.exportToTxt', '导出配置为 TXT'),
        disabled: !projectName || inst.selectedTasks.length === 0,
        onClick: () => handleExportFlowToFile(inst),
      },
      { id: 'div-close', label: '', divider: true },
      {
        id: 'close',
        label: t('common.close', '关闭'),
        disabled: instances.length <= 1 || inst.isRunning,
        danger: true,
        onClick: () => handleRequestCloseInstances([inst.id], inst.name),
      },
      {
        id: 'close-others',
        label: t('contextMenu.closeOtherTabs', '关闭其他自动流'),
        disabled: otherClosableIds.length === 0,
        onClick: () => handleRequestCloseInstances(otherClosableIds),
      },
      {
        id: 'close-right',
        label: t('contextMenu.closeTabsToRight', '关闭右侧自动流'),
        disabled: rightClosableIds.length === 0,
        onClick: () => handleRequestCloseInstances(rightClosableIds),
      },
    ];
    showMenu(e, items);
  };

  const tasks = useMemo(
    () =>
      (activeInstance?.selectedTasks ?? []).filter((task) =>
        isTaskAvailable(
          projectInterface?.task.find((def) => def.name === task.taskName),
          devMode,
        ),
      ),
    [activeInstance?.selectedTasks, projectInterface, devMode],
  );
  const storedSelectedId = getSelectedTaskId(activeInstance?.id);

  // Resolve and validate desktop focus per instance; fall back to running task or first task
  const resolvedSelectedTask = useMemo(() => {
    if (!activeInstance || tasks.length === 0) return null;
    if (storedSelectedId) {
      const exact = tasks.find((task) => task.id === storedSelectedId);
      if (exact) return exact;
    }
    const statusMap = instanceTaskRunStatus[activeInstance.id];
    if (statusMap) {
      const running = tasks.find((task) => statusMap[task.id] === 'running');
      if (running) return running;
    }
    return tasks[0] ?? null;
  }, [activeInstance, tasks, storedSelectedId, instanceTaskRunStatus]);

  useEffect(() => {
    if (!activeInstance) return;
    const targetId = resolvedSelectedTask?.id ?? null;
    if (storedSelectedId !== targetId) {
      setSelectedTaskId(activeInstance.id, targetId);
    }
  }, [activeInstance, resolvedSelectedTask, storedSelectedId, setSelectedTaskId]);

  const isRunning = Boolean(activeInstance?.isRunning);
  const prevRunningRef = useRef(isRunning);
  const startedAt = isRunning ? activeInstance?.activeRunStartedAt : undefined;
  const [now, setNow] = useState(Date.now);
  const runElapsedSec = startedAt === undefined ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000));

  // Auto-open log drawer when starting execution
  useEffect(() => {
    if (isRunning && !prevRunningRef.current) {
      setLogsOpen(true);
    }
    prevRunningRef.current = isRunning;
  }, [isRunning, setLogsOpen]);

  useEffect(() => {
    if (startedAt === undefined) return;
    const tick = () => setNow(Date.now());
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [startedAt]);

  const enabledCount = useMemo(
    () => tasks.filter((task) => task.enabled || task.runOnce).length,
    [tasks],
  );

  const instanceId = activeInstance?.id ?? '';
  const currentControllerName =
    selectedController[instanceId] ||
    activeInstance?.controllerName ||
    projectInterface?.controller[0]?.name;
  const currentResourceName =
    selectedResource[instanceId] ||
    activeInstance?.resourceName ||
    projectInterface?.resource[0]?.name;
  const isBackgroundMode = isBackgroundModeEnabled(globalOptionValues, projectInterface);

  const allEnabled = useMemo(() => {
    if (tasks.length === 0) return false;
    const compatible = tasks.filter((task) => {
      const def = projectInterface?.task.find((td) => td.name === task.taskName);
      return (
        isTaskCompatible(def, currentControllerName, currentResourceName) &&
        isTaskBackgroundAllowed(task.taskName, isBackgroundMode)
      );
    });
    return compatible.length > 0 && compatible.every((task) => task.enabled);
  }, [tasks, projectInterface, currentControllerName, currentResourceName, isBackgroundMode]);

  const someEnabled = enabledCount > 0 && !allEnabled;

  const statusMap = activeInstance ? instanceTaskRunStatus[activeInstance.id] : undefined;
  const runProgress = useMemo(() => {
    if (!isRunning) return null;
    const map = statusMap ?? {};
    const activeTasks = tasks.filter((task) => task.enabled || task.runOnce || map[task.id]);
    const total = Math.max(activeTasks.length, 1);
    const completed = activeTasks.filter(
      (task) => map[task.id] === 'succeeded' || map[task.id] === 'failed',
    ).length;
    const currentIndex = Math.min(completed + 1, total);
    return { currentIndex, completed, total };
  }, [isRunning, statusMap, tasks]);

  const presets = projectInterface?.preset ?? [];
  const hasQueue = tasks.length > 0 || Boolean(activeInstance?.preActions?.length);
  const narrowPaneOptions = [
    { value: 'queue' as const, label: `${t('redesign.mobile.queueTab', '队列')} · ${tasks.length}` },
    { value: 'detail' as const, label: t('redesign.mobile.configTab', '配置') },
  ];
  const flowTabLayoutKey = useMemo(
    () =>
      instances
        .map((instance) => `${instance.id}:${instance.name}:${instance.isRunning ? 1 : 0}`)
        .join('|'),
    [instances],
  );

  // One pane toolbar for mobile and for narrow desktop split views. It belongs to content layout,
  // not to the page-level action cluster in the header.
  const paneToolbar = (isMobile || isNarrowSplit) && hasQueue && (
    <PageToolbar className="mp-pane-nav min-h-10 flex items-center justify-between gap-2">
      <Segmented
        semantic="toggle"
        ariaLabel={t('redesign.mobile.paneSwitcher', '队列与配置')}
        value={narrowPane}
        onChange={setNarrowPane}
        options={narrowPaneOptions}
      />
      {isRunning && runProgress ? (
        <div className="inline-flex items-center gap-1.5 text-xs text-text-secondary tabular-nums min-w-0">
          <span className="font-semibold text-accent shrink-0">
            {runProgress.currentIndex}/{runProgress.total}
          </span>
          <span className="font-mono text-text-muted shrink-0">{formatElapsed(runElapsedSec)}</span>
        </div>
      ) : narrowPane === 'detail' ? (
        <span className="text-xs text-text-muted tabular-nums truncate">
          {t('redesign.mobile.selectedCount', {
            selected: enabledCount,
            total: tasks.length,
            defaultValue: `${enabledCount}/${tasks.length} 已选`,
          })}
        </span>
      ) : null}
    </PageToolbar>
  );

  return (
    <PageFrame
      key="main-view"
      split
      className={clsx(
        'mp-motion-scope mp-flow-layout',
        !isMobile && !isNarrowSplit && 'mp-flow-split-group',
      )}
    >
      <PageHeader
        title={t('redesign.nav.instances', '自动流')}
        navigation={
          isMobile ? (
            <div id="tab-bar-area" className="min-w-0 flex-1 min-h-8">
              {activeInstance ? (
                <button
                  type="button"
                  data-testid="mobile-flow-picker"
                  onClick={() => setMobileFlowSheetOpen(true)}
                  aria-expanded={mobileFlowSheetOpen}
                  aria-label={t('redesign.nav.instances', '切换自动流')}
                className="h-8 px-2.5 rounded-md border border-border bg-bg-panel text-reading font-semibold text-text-primary inline-flex items-center gap-1.5 min-w-0 max-w-full hover:bg-bg-hover transition-colors"
                >
                  {activeInstance.isRunning && (
                    <span className="w-2 h-2 rounded-full bg-accent task-running-indicator shrink-0" />
                  )}
                  <span className="truncate">{activeInstance.name}</span>
                  <ChevronDown className="w-3.5 h-3.5 text-text-muted shrink-0" />
                </button>
              ) : (
                <Button
                  variant="quiet"
                  icon={<Plus className="size-4" />}
                  onClick={() => setMobileFlowSheetOpen(true)}
                  aria-expanded={mobileFlowSheetOpen}
                >
                  {t('redesign.nav.newInstance')}
                </Button>
              )}
            </div>
          ) : (
            <div
              id="tab-bar-area"
              className="flex items-center gap-2 min-w-0 flex-1 overflow-hidden"
            >
              {activeInstance && (
                <TabRail
                  mode="editable"
                  ariaLabel={t('redesign.nav.instances', '自动流')}
                  activeId={activeInstance?.id ?? null}
                  items={instances.map((inst) => {
                    const isActive = inst.id === activeInstance?.id;
                    const isEditing = editingId === inst.id;
                    const isClosing = closingTabSet.has(inst.id);
                    const canClose = canCloseFlowTab({
                      openInstanceCount,
                      isRunning: inst.isRunning,
                      isEditing,
                      isClosing,
                    });
                    const isClosable = closableFlowTabIds.has(inst.id);
                    const { isVisible: isCloseVisible, isArmed: isCloseArmed } =
                      getFlowTabCloseVisualState(flowTabCloseSnapshot, {
                        id: inst.id,
                        isActive,
                        isClosable,
                      });
                    return {
                      id: inst.id,
                      content: inst.name,
                      isRunning: inst.isRunning,
                      close: {
                        canClose,
                        isClosable,
                        isClosing,
                        isCloseVisible,
                        isCloseArmed,
                      },
                    };
                  })}
                  onSelect={(id) => setActiveInstance(id)}
                  editable={{
                    editing: editing
                      ? {
                          id: editing.id,
                          value: editing.name,
                          onChange: setEditName,
                          onCommit: handleSaveRename,
                          onCancel: () => setRenameDraft(null),
                        }
                      : null,
                    closeLabel: t('common.close'),
                    renameHint: t('titleBar.renameInstance'),
                    onStartEdit: (id) => {
                      const inst = instances.find((entry) => entry.id === id);
                      if (inst) startRename(inst);
                    },
                    onClose: (id) => {
                      const inst = instances.find((entry) => entry.id === id);
                      if (inst) handleRequestCloseInstances([id], inst.name);
                    },
                    onContextMenu: (id, event) => openInstanceContextMenu(event, id),
                    onPointerEnter: (id) =>
                      flowTabCloseControllerRef.current?.handlePointerEnter(id),
                    onPointerLeave: (id) =>
                      flowTabCloseControllerRef.current?.handlePointerLeave(id),
                    onPointerDown: (id) =>
                      flowTabCloseControllerRef.current?.handlePointerDown(id),
                  }}
                  layoutKey={flowTabLayoutKey}
                  revealToken={flowRevealToken}
                  onOverflowChange={setRailOverflow}
                  showEdgeFades
                  trailing={
                    railOverflow ? (
                      <button
                        ref={quickPickBtnRef}
                        type="button"
                        onClick={handleOpenQuickPick}
                        aria-haspopup="menu"
                        aria-expanded={quickPickOpen}
                        aria-label={t('redesign.nav.instances', '切换自动流')}
                        data-mp-tooltip={t('redesign.nav.instances', '切换自动流')}
                    className="w-6 h-7 rounded-xs inline-flex items-center justify-center text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors shrink-0"
                      >
                        <ChevronDown className="w-3.5 h-3.5" />
                      </button>
                    ) : undefined
                  }
                />
              )}
              <Button
                ref={addFlowBtnRef}
                variant="quiet"
                iconOnly
                icon={<Plus className="size-4" />}
                ariaLabel={t('redesign.nav.newInstance')}
                tooltip={t('redesign.nav.newInstance')}
                aria-haspopup="menu"
                aria-expanded={addFlowOpen}
                onClick={handleOpenAddFlowMenu}
              />
            </div>
          )
        }
        context={
          !isMobile && isRunning && runProgress ? (
                <div className="hidden xl:inline-flex items-center gap-2 text-body text-text-secondary tabular-nums whitespace-nowrap mr-1">
              <span className="w-2 h-2 rounded-full bg-accent task-running-indicator shrink-0" />
              <span className="font-semibold text-accent">{t('redesign.nav.running')}</span>
              <span className="text-text-muted">·</span>
              <span>
                {runProgress.currentIndex}/{runProgress.total}
              </span>
              <span className="text-text-muted">·</span>
              <span className="font-mono text-text-muted">{formatElapsed(runElapsedSec)}</span>
            </div>
          ) : undefined
        }
        actions={
          <>
            {isMobile && recentlyClosed.length > 0 && (
              <Button
                ref={recentBtnRef}
                variant="quiet"
                iconOnly
                icon={<History className="w-3.5 h-3.5" />}
                data-testid="mobile-recently-closed"
                onClick={() => setShowRecentlyClosed((v) => !v)}
                aria-expanded={showRecentlyClosed}
                ariaLabel={t('recentlyClosed.title', '最近关闭')}
                tooltip={t('recentlyClosed.title', '最近关闭')}
                className={showRecentlyClosed ? '!bg-[var(--mp-accent-soft)] !text-accent' : undefined}
              />
            )}
            {/* Portal destination for persistent desktop Toolbar header actions. */}
            <div
              ref={setToolbarSlotEl}
              className={clsx('inline-flex items-center gap-1.5 md:gap-2 shrink-0', !activeInstance && 'hidden')}
            />
          </>
        }
      />
      {paneToolbar}

      {/* Startup and config sync can briefly leave the workspace without a flow. */}
      {activeInstance && (
        <>
          {/* Split Workspace: Resizable Queue column (default 320px, 260–440px) + Fluid Detail/AddTask Pane */}
          <div ref={attachFlowBody} className="mp-page-panes flex-1 min-h-0 flex overflow-hidden relative">
        {hasQueue && (!isNarrowSplit || narrowPane === 'queue') && (
          <section
            id="task-queue-area"
            aria-label={t('taskList.title', 'Task Queue')}
            style={isNarrowSplit ? undefined : { width: `${effectiveQueueWidth}px` }}
            className={clsx(
              'mp-island-pane shrink-0 flex flex-col min-h-0 bg-bg-elevated overflow-hidden',
              isNarrowSplit && 'flex-1 w-full',
            )}
          >
            {/* 44px .queue-head */}
            <div className="mp-queue-toolbar shrink-0 px-4 flex items-center justify-between gap-2 text-reading text-text-secondary select-none">
              {isRunning && runProgress ? (
                isMobile ? (
                  <span className="tabular-nums text-body text-text-secondary truncate">
                    {t('redesign.task.selectedRunInOrder', { selected: enabledCount, total: tasks.length })}
                  </span>
                ) : (
                  <span className="tabular-nums text-body text-text-muted shrink-0">
                    {t('redesign.task.completedProgress', {
                      completed: runProgress.completed,
                      total: runProgress.total,
                    })}
                  </span>
                )
              ) : (
                <>
                  <Button
                    variant="quiet"
                    iconOnly
                    disabled={!activeInstance || tasks.length === 0 || isRunning}
                    onClick={() => activeInstance && selectAllTasks(activeInstance.id, !allEnabled)}
                    role="checkbox"
                    aria-checked={allEnabled || (someEnabled ? 'mixed' : false)}
                    ariaLabel={allEnabled ? t('taskList.deselectAll') : t('taskList.selectAll')}
                    tooltip={allEnabled ? t('taskList.deselectAll') : t('taskList.selectAll')}
                    className="-ml-1"
                    icon={
                      <CheckboxMark state={allEnabled ? 'on' : someEnabled ? 'mixed' : 'off'} />
                    }
                  />

                  <Button
                    id="add-task-button"
                    variant="quiet"
                    iconOnly
                    icon={<Plus className="size-4" />}
                    ariaLabel={t('taskList.addTask')}
                    tooltip={t('taskList.addTask')}
                    onClick={() => {
                      toggleAddTaskPanel();
                      if (isNarrowSplit) setNarrowPane('detail');
                    }}
                    aria-expanded={showAddTaskPanel}
                  />
                </>
              )}
            </div>

            <TaskList
              desktopMode
              selectedTaskId={showAddTaskPanel ? null : (resolvedSelectedTask?.id ?? null)}
              onSelectTask={(taskId) => {
                if (showAddTaskPanel) setShowAddTaskPanel(false);
                if (activeInstance) setSelectedTaskId(activeInstance.id, taskId);
                if (isNarrowSplit) setNarrowPane('detail');
              }}
            />
          </section>
        )}

        {/* Draggable vertical queue resize handle (Chapter 8: 8px hit-area, 2px blue hover guide, double-click reset) */}
        {hasQueue && !isNarrowSplit && (
          <ResizeHandle
            orientation="vertical"
            label={t('taskList.title', '调整队列宽度')}
            hint={t('preset.resizeQueueHint')}
            value={effectiveQueueWidth}
            min={MIN_QUEUE_WIDTH}
            max={maxAllowedQueueWidth}
            defaultValue={DEFAULT_QUEUE_WIDTH}
            onChange={(width, commit) => {
              setQueueWidth(width);
              if (commit) saveSize(QUEUE_WIDTH_STORAGE_KEY, width);
            }}
          />
        )}

        {(!hasQueue || !isNarrowSplit || narrowPane === 'detail') && (
          <section
            aria-label={
              showAddTaskPanel
                ? t('taskList.addTask')
                : tasks.length === 0
                  ? t('preset.emptyTitle')
                  : t('taskItem.options', 'Task Options')
            }
            className="mp-page-pane mp-island-pane flex-1 min-w-0 flex flex-col min-h-0 bg-bg-elevated overflow-hidden"
          >
            {showAddTaskPanel ? (
              <AddTaskPanel desktopMode onDone={() => setShowAddTaskPanel(false)} />
            ) : tasks.length === 0 ? (
              <EmptyInstanceGuide
                instanceId={activeInstance.id}
                variant="pane"
                disabled={isRunning}
                onAddTask={() => setShowAddTaskPanel(true)}
              />
            ) : (
              <TaskDetailPanel
                instanceId={activeInstance.id}
                task={resolvedSelectedTask}
                runElapsedSec={runElapsedSec}
                runProgress={runProgress}
              />
            )}
          </section>
        )}
      </div>

      {/* Collapsible + Resizable bottom logs drawer aligned flush with 40px sidebar footer */}
      <LogsPanel
        drawerMode
        drawerOpen={logsOpen}
        onToggleDrawer={toggleLogs}
        drawerHeight={effectiveLogsHeight}
        canShowIntegrityBanner={canShowIntegrityBanner}
        resizeHandle={
          <ResizeHandle
            orientation="horizontal"
            label={t('logs.title')}
            hint={t('logs.resizeHeightHint')}
            value={effectiveLogsHeight}
            min={Math.min(MIN_LOGS_HEIGHT, maxLogsHeight)}
            max={maxLogsHeight}
            defaultValue={DEFAULT_LOGS_HEIGHT}
            onChange={(height, commit) => {
              setLogsHeight(height);
              if (commit) saveSize(LOGS_HEIGHT_STORAGE_KEY, height);
            }}
          />
        }
      />
        </>
      )}

      {/* Single-level + 新建自动流 dropdown (Chapter 8 m1-14: blank + presets + clipboard/TXT import) */}
      {!isMobile &&
        addFlowOpen && addFlowPos &&
        createPortal(
          <div
            ref={addFlowMenuRef}
            role="menu"
            onKeyDown={navigateAddFlow}
            style={{
              top: addFlowPos.top,
              bottom: addFlowPos.bottom,
              left: addFlowPos.left,
              width: addFlowPos.width,
              maxHeight: `min(75vh, ${addFlowPos.maxHeight}px)`,
            }}
            className="fixed z-[160] overflow-y-auto rounded-md border border-border-strong bg-bg-elevated p-1 shadow-[var(--mp-shadow-popover)]"
          >
            <button
              type="button"
              role="menuitem"
              onClick={handleCreateBlankFlow}
              className="w-full h-9 px-2 rounded-xs text-left text-reading font-semibold text-text-primary hover:bg-bg-hover transition-colors flex items-center gap-2"
            >
              <Plus className="w-4 h-4 text-text-secondary shrink-0" />
              <span>{t('redesign.nav.blankInstance', '新建空白自动流')}</span>
            </button>
            {recentlyClosed.length > 0 && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setAddFlowOpen(false);
                  setShowRecentlyClosed(true);
                }}
                className="flex w-full h-9 items-center gap-2 rounded px-2 text-reading text-text-primary hover:bg-bg-hover"
              >
                <History className="size-4 text-text-secondary" />
                {t('recentlyClosed.title')}
              </button>
            )}
            {presets.length > 0 && (
              <>
                <div className="my-1 h-px bg-border" />
                <div className="px-2 py-1 text-body font-semibold text-text-muted">
                  {t('preset.fromPreset', '从内置预设新建')}
                </div>
                {presets.map((preset) => {
                  const label = resolveI18nText(preset.label, translations) || preset.name;
                  return (
                    <button
                      key={preset.name}
                      type="button"
                      role="menuitem"
                      onClick={() => handleCreateFromPreset(preset.name, label)}
                      className="w-full h-9 px-2 rounded-xs text-left text-reading text-text-primary hover:bg-bg-hover transition-colors flex items-center justify-between gap-2"
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <img
                          src={resolvePresetIcon(preset)}
                          alt=""
                          aria-hidden="true"
                          className="w-5 h-5 shrink-0 object-contain"
                        />
                        <span className="truncate">{label}</span>
                      </span>
                      <span className="text-xs text-text-muted tabular-nums shrink-0">
                        {t('preset.taskItemCount', { count: preset.task.length })}
                      </span>
                    </button>
                  );
                })}
              </>
            )}
            <div className="my-1 h-px bg-border" />
            <div className="px-2 py-1 text-body font-semibold text-text-muted">{t('preset.importToCreate')}</div>
            <button
              type="button"
              role="menuitem"
              onClick={() => void handleImportNewFlow('clipboard')}
              className="w-full h-9 px-2 rounded-xs text-left text-reading text-text-primary hover:bg-bg-hover transition-colors flex items-center gap-2"
            >
              <ClipboardPaste className="w-4 h-4 text-text-secondary shrink-0" />
              <span>{t('contextMenu.importFromClipboard', '从剪贴板导入')}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              onClick={() => void handleImportNewFlow('file')}
              className="w-full h-9 px-2 rounded-xs text-left text-reading text-text-primary hover:bg-bg-hover transition-colors flex items-center gap-2"
            >
              <FileText className="w-4 h-4 text-text-secondary shrink-0" />
              <span>{t('contextMenu.importFromTxt', '从 TXT 文件导入')}</span>
            </button>
          </div>,
          document.body,
        )}

      {/* Overflow quick-pick dropdown */}
      {!isMobile &&
        quickPickOpen && quickPickPos &&
        createPortal(
          <div
            ref={quickPickMenuRef}
            role="menu"
            onKeyDown={navigateQuickPick}
            style={{
              top: quickPickPos.top,
              bottom: quickPickPos.bottom,
              left: quickPickPos.left,
              width: quickPickPos.width,
              maxHeight: quickPickPos.maxHeight,
            }}
            className="fixed z-[160] overflow-y-auto rounded-md border border-border bg-bg-elevated p-1 shadow-[var(--mp-shadow-popover)]"
          >
            <FlowQuickPickMenu
              instances={instances}
              activeInstanceId={activeInstance?.id}
              closingTabIds={closingTabIds}
              closeLabel={t('common.close')}
              onSelect={(id) => {
                setActiveInstance(id);
                setQuickPickOpen(false);
                setFlowRevealToken((token) => token + 1);
              }}
              onCloseInstance={(inst) => {
                if (confirmBeforeDelete) {
                  setQuickPickOpen(false);
                }
                handleRequestCloseInstances([inst.id], inst.name);
              }}
              onContextMenu={(e, id) => {
                setQuickPickOpen(false);
                openInstanceContextMenu(e, id);
              }}
            />
          </div>,
          document.body,
        )}

      {/* Mobile Flow Switcher & Management Bottom Sheet */}
      {isMobile && mobileFlowSheetOpen && (
        <MobileSheet
          open
          onClose={closeMobileFlowSheet}
          title={t('redesign.nav.instances', '切换与管理自动流')}
          maxHeight="80dvh"
        >
          <div className="divide-y divide-border">
            {activeInstance && (
              <div className="p-3 space-y-1">
                <div className="px-2 pb-1 text-xs font-semibold text-text-muted">
                  {t('redesign.mobile.currentFlowsHint', '当前自动流（点击切换）')}
                </div>
                {instances.map((inst) => {
                  const isActive = inst.id === activeInstance?.id;
                  const isEditingThis = editing?.id === inst.id;
                  return (
                    <div
                      key={inst.id}
                      className={clsx(
                        'min-h-10 px-2.5 py-1.5 rounded-md flex items-center gap-2 transition-colors',
                        isActive
                          ? 'mp-btn-selected'
                          : 'text-text-primary hover:bg-bg-hover',
                      )}
                    >
                      {isEditingThis ? (
                        <div className="flex-1 flex items-center gap-1.5 min-w-0">
                          <input
                            type="text"
                            value={editing.name}
                            autoFocus
                            onChange={(e) => setEditName(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                              if (e.key === 'Enter') handleSaveRename();
                              if (e.key === 'Escape') {
                                e.preventDefault();
                                e.stopPropagation();
                                setRenameDraft(null);
                              }
                            }}
                            className="flex-1 min-w-0 h-8 px-2 text-reading rounded-sm border border-accent bg-bg-elevated text-text-primary focus-visible:outline-2 focus-visible:outline-accent"
                          />
                          <button
                            type="button"
                            onClick={handleSaveRename}
                            className="mp-btn mp-btn-sm mp-btn-primary shrink-0"
                          >
                            {t('common.save', '保存')}
                          </button>
                        </div>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => {
                              setActiveInstance(inst.id);
                              closeMobileFlowSheet();
                            }}
                            className="flex-1 min-w-0 flex items-center gap-2 text-left text-reading"
                          >
                            <span
                              className={clsx(
                                'w-2 h-2 rounded-full shrink-0',
                                inst.isRunning
                                  ? 'bg-accent task-running-indicator'
                                  : isActive
                                    ? 'bg-accent'
                                    : 'bg-border-strong',
                              )}
                            />
                            <span className="truncate">{inst.name}</span>
                            {inst.isRunning && (
                              <span className="text-xs font-medium text-accent shrink-0">
                                {t('redesign.nav.running', '运行中')}
                              </span>
                            )}
                          </button>
                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              aria-label={t('contextMenu.rename', '重命名')}
                              onClick={() => startRename(inst)}
                              className="w-7 h-7 rounded-sm inline-flex items-center justify-center text-text-muted hover:bg-bg-hover hover:text-text-primary"
                            >
                              <Pencil className="w-3.5 h-3.5" />
                            </button>
                            {instances.length > 1 && !inst.isRunning && (
                              <button
                                type="button"
                                aria-label={t('common.close')}
                                onClick={() => {
                                  closeMobileFlowSheet();
                                  handleRequestCloseInstances([inst.id], inst.name);
                                }}
                                className="w-7 h-7 rounded-sm inline-flex items-center justify-center text-text-muted hover:bg-error/10 hover:text-error"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Active flow management actions (duplicate / reorder / export) */}
            {activeInstance && (
              <div className="p-3 space-y-1">
                <div className="px-2 pb-1 text-xs font-semibold text-text-muted truncate">
                  {t('redesign.mobile.activeFlowActions', {
                    name: activeInstance.name,
                    defaultValue: `当前自动流 · ${activeInstance.name}`,
                  })}
                </div>
                {(() => {
                  const activeIndex = instances.findIndex((item) => item.id === activeInstance.id);
                  const exportDisabled =
                    !projectInterface?.name || activeInstance.selectedTasks.length === 0;
                  return (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          duplicateInstance(activeInstance.id);
                          closeMobileFlowSheet();
                        }}
                        className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading font-medium text-text-primary hover:bg-bg-hover text-left"
                      >
                        <Copy className="w-4 h-4 text-text-secondary shrink-0" />
                        <span>{t('contextMenu.duplicateInstance', '复制自动流')}</span>
                      </button>
                      {instances.length > 1 && (
                        <div className="grid grid-cols-2 gap-1.5 pt-0.5 pb-1">
                          <button
                            type="button"
                            disabled={activeIndex <= 0}
                            onClick={() => reorderInstances(activeIndex, activeIndex - 1)}
                            className="h-9 px-2.5 rounded-md border border-border bg-bg-panel/60 text-xs font-medium text-text-primary hover:bg-bg-hover disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5"
                          >
                            <ArrowUp className="w-3.5 h-3.5 text-text-secondary shrink-0" />
                            <span>{t('contextMenu.moveUp', '上移')}</span>
                          </button>
                          <button
                            type="button"
                            disabled={activeIndex < 0 || activeIndex >= instances.length - 1}
                            onClick={() => reorderInstances(activeIndex, activeIndex + 1)}
                            className="h-9 px-2.5 rounded-md border border-border bg-bg-panel/60 text-xs font-medium text-text-primary hover:bg-bg-hover disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5"
                          >
                            <ArrowDown className="w-3.5 h-3.5 text-text-secondary shrink-0" />
                            <span>{t('contextMenu.moveDown', '下移')}</span>
                          </button>
                        </div>
                      )}
                      <button
                        type="button"
                        disabled={exportDisabled}
                        onClick={() => {
                          closeMobileFlowSheet();
                          handleExportFlowToClipboard(activeInstance);
                        }}
                        className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading font-medium text-text-primary hover:bg-bg-hover disabled:opacity-45 disabled:cursor-not-allowed text-left"
                      >
                        <ClipboardCopy className="w-4 h-4 text-text-secondary shrink-0" />
                        <span>{t('contextMenu.exportToClipboard', '复制配置到剪贴板')}</span>
                      </button>
                      <button
                        type="button"
                        disabled={exportDisabled}
                        onClick={() => {
                          closeMobileFlowSheet();
                          handleExportFlowToFile(activeInstance);
                        }}
                        className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading font-medium text-text-primary hover:bg-bg-hover disabled:opacity-45 disabled:cursor-not-allowed text-left"
                      >
                        <Download className="w-4 h-4 text-text-secondary shrink-0" />
                        <span>{t('contextMenu.exportToTxt', '导出配置为 TXT')}</span>
                      </button>
                    </>
                  );
                })()}
              </div>
            )}

            {/* Create new flow (blank / presets / import) */}
            <div className="p-3 space-y-1">
              <div className="px-2 pb-1 text-xs font-semibold text-text-muted">
                {t('redesign.nav.newInstance', '新建自动流')}
              </div>
              <button
                type="button"
                onClick={() => {
                  closeMobileFlowSheet();
                  handleCreateBlankFlow();
                }}
                className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading font-semibold text-accent hover:bg-bg-hover text-left"
              >
                <Plus className="w-4 h-4 shrink-0" />
                <span>{t('redesign.nav.blankInstance', '新建空白自动流')}</span>
              </button>
              {presets.map((preset) => {
                const label = resolveI18nText(preset.label, translations) || preset.name;
                return (
                  <button
                    key={preset.name}
                    type="button"
                    onClick={() => {
                      closeMobileFlowSheet();
                      handleCreateFromPreset(preset.name, label);
                    }}
                    className="w-full h-10 px-2.5 rounded-md flex items-center justify-between gap-2 text-reading text-text-primary hover:bg-bg-hover text-left"
                  >
                    <span className="flex items-center gap-2.5 min-w-0">
                      <img
                        src={resolvePresetIcon(preset)}
                        alt=""
                        aria-hidden="true"
                        className="w-5 h-5 shrink-0 object-contain"
                      />
                      <span className="truncate">{label}</span>
                    </span>
                    <span className="text-xs text-text-muted tabular-nums shrink-0">
                      {t('preset.taskItemCount', { count: preset.task.length })}
                    </span>
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => {
                  closeMobileFlowSheet();
                  void handleImportNewFlow('clipboard');
                }}
                className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading text-text-primary hover:bg-bg-hover text-left"
              >
                <ClipboardPaste className="w-4 h-4 text-text-secondary shrink-0" />
                <span>{t('contextMenu.importFromClipboard', '从剪贴板导入')}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  closeMobileFlowSheet();
                  void handleImportNewFlow('file');
                }}
                className="w-full h-10 px-2.5 rounded-md flex items-center gap-2.5 text-reading text-text-primary hover:bg-bg-hover text-left"
              >
                <FileText className="w-4 h-4 text-text-secondary shrink-0" />
                <span>{t('contextMenu.importFromTxt', '从 TXT 文件导入')}</span>
              </button>
            </div>
          </div>
        </MobileSheet>
      )}

      {/* Recently Closed Panel */}
      {showRecentlyClosed && (
        <Suspense fallback={null}>
          <LazyRecentlyClosedPanel
            anchorRef={isMobile ? recentBtnRef : addFlowBtnRef}
            onClose={() => setShowRecentlyClosed(false)}
          />
        </Suspense>
      )}

      {/* Flat text-only context menu for flow tabs */}
      {menuState.isOpen && (
        <ContextMenu items={menuState.items} position={menuState.position} onClose={hideMenu} />
      )}

      {/* Close confirmation dialog */}
      {closeConfirm && (
        <ConfirmDialog
          open
          title={t('confirm.closeTabTitle', '关闭自动流')}
          message={
            closeConfirm.name
              ? t('titleBar.closeTabConfirmMessage', { name: closeConfirm.name })
              : t('preset.closeMultipleFlowsConfirm', { count: closeConfirm.ids.length })
          }
          confirmText={t('common.confirm')}
          cancelText={t('common.cancel')}
          onConfirm={() => {
            closeConfirm.ids.forEach((id) => startTabCloseAnimation(id));
            setCloseConfirm(null);
          }}
          onCancel={() => setCloseConfirm(null)}
        />
      )}
    </PageFrame>
  );
}
