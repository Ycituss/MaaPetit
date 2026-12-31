import { useIslandResources } from './useIslandResources';
import { useEffect, useMemo, useRef } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { useShallow } from 'zustand/react/shallow';

import { useExplorationStore } from '@/services/explorationService';
import { useAppStore } from '@/stores/appStore';
import type { TaskRunStatus } from '@/stores/types';
import type {
  FishingOverlayShowMode,
  FishingOverlayUiMode,
  IslandScene,
  IslandSceneMode,
} from '@/types/config';
import type { Instance, ProjectInterface, SelectedTask } from '@/types/interface';
import { createOverlaySyncQueue, type OverlaySyncQueue } from '@/utils/fishingOverlayProtocol';
import { isTauri, isWindowsOS } from '@/utils/paths';
import { toast } from 'sonner';
import i18n from '@/i18n';
import { loggers } from '@/utils/logger';

const FISHING_TASK_ENTRIES = new Set([
  'Obsyc_InlandLakeFishing',
  'Obsyc_CoastalFishing',
  'Obsyc_BazaarBridgeFishing',
  'Obsyc_SixFishing',
]);

const BEACHCOMBING_TASK_ENTRIES = new Set([
  'Obsyc_Beachcombing',
]);

export type IslandActivityScene = 'fish' | 'beachcombing';

function isFishingTask(
  task: Pick<SelectedTask, 'taskName' | 'customName'>,
  taskEntriesByName: ReadonlyMap<string, string>,
): boolean {
  const entry = taskEntriesByName.get(task.taskName) ?? '';
  return (
    FISHING_TASK_ENTRIES.has(entry) ||
    /fishing/i.test(task.taskName) ||
    /钓鱼|釣魚/.test(task.customName ?? '')
  );
}

function isBeachcombingTask(
  task: Pick<SelectedTask, 'taskName' | 'customName'>,
  taskEntriesByName: ReadonlyMap<string, string>,
): boolean {
  const entry = taskEntriesByName.get(task.taskName) ?? '';
  return (
    BEACHCOMBING_TASK_ENTRIES.has(entry) ||
    /beachcomb/i.test(task.taskName) ||
    /赶海|趕海/.test(task.customName ?? '')
  );
}

function classifyIslandTask(
  task: Pick<SelectedTask, 'taskName' | 'customName'>,
  taskEntriesByName: ReadonlyMap<string, string>,
): IslandActivityScene | null {
  if (isFishingTask(task, taskEntriesByName)) return 'fish';
  if (isBeachcombingTask(task, taskEntriesByName)) return 'beachcombing';
  return null;
}

/**
 * 判断当前是否处于自动钓鱼挂机流程中。
 *
 * 不把「常驻辅助 → 自动提竿」算作钓鱼挂机：常驻辅助开关在退出钓鱼甚至关闭游戏后仍保持开启，
 * 若计入会导致「仅钓鱼挂机时显示」无法自动隐藏、且悬浮窗抬头一直停在「挂机中」。
 */
interface FishingTaskState {
  obsycTaskIdMapping?: Readonly<Record<string, Readonly<Record<number, string>>>>;
  instances: ReadonlyArray<Pick<Instance, 'id' | 'isRunning' | 'selectedTasks' | 'activeRunId'>>;
  activeInstanceId?: string | null;
  instanceTaskRunStatus?: Readonly<Record<string, Readonly<Record<string, TaskRunStatus>> | undefined>>;
  projectInterface: Pick<ProjectInterface, 'task'> | null | undefined;
}

// The native island must not follow pending steps, display names or background detections.
export function islandTask(state: FishingTaskState, mode: IslandSceneMode) {
  const entries = new Map(state.projectInterface?.task.map(def => [def.name, def.entry]));
  const selected = state.instances.find(inst => inst.id === state.activeInstanceId);
  // A running secondary instance must never replace the user-selected workflow.
  const candidates = state.activeInstanceId ? (selected ? [selected] : []) : state.instances;
  for (const inst of candidates) {
    if (!inst.isRunning) continue;
    const statuses = state.instanceTaskRunStatus?.[inst.id];
    const task = inst.selectedTasks.find(item => statuses?.[item.id] === 'running');
    if (!task) continue;
    const entry = entries.get(task.taskName);
    const route = task.optionValues?.SixFishing_RouteOnly;
    if ((entry === 'Obsyc_SixFishing' || (!entry && task.taskName === 'six_fishing')) &&
        route?.type === 'switch' && route.value) continue;
    const scene: IslandScene | null = entry
      ? FISHING_TASK_ENTRIES.has(entry) ? 'fish' : entry === 'Obsyc_Beachcombing' ? 'shore' : null
      : task.taskName === 'beachcombing' ? 'shore'
        : ['fishing_inland_lake', 'fishing_coastal', 'fishing_bazaar_bridge', 'six_fishing'].includes(task.taskName) ? 'fish' : null;
    if (scene && (mode === 'auto' || mode === scene)) {
      const nativeId = Object.entries(state.obsycTaskIdMapping?.[inst.id] ?? {})
        .find(([, selectedId]) => selectedId === task.id)?.[0];
      return { scene, instance: inst.id, run: inst.activeRunId ?? null, taskId: nativeId ? Number(nativeId) : undefined };
    }
  }
  return null;
}

export function isFishingOverlayActive(params: FishingTaskState): boolean {
  return !!fishingInstance(params);
}

export function isBeachcombingOverlayActive(params: FishingTaskState): boolean {
  return !!beachcombingInstance(params);
}

export function isIslandOverlayActive(params: FishingTaskState): boolean {
  return !!activeIslandActivity(params);
}

function findIslandActivity(
  params: FishingTaskState,
  targetScene?: IslandActivityScene,
): {
  instance: Pick<Instance, 'id' | 'isRunning' | 'selectedTasks' | 'activeRunId'>;
  scene: IslandActivityScene;
} | null {
  const { instances, instanceTaskRunStatus, projectInterface } = params;

  const taskEntriesByName = new Map<string, string>();
  for (const def of projectInterface?.task ?? []) {
    taskEntriesByName.set(def.name, def.entry);
  }

  const matches = (scene: IslandActivityScene | null): scene is IslandActivityScene =>
    scene !== null && (targetScene === undefined || scene === targetScene);

  const selected = instances.find(inst => inst.id === params.activeInstanceId);
  const candidates = selected ? [selected, ...instances.filter(inst => inst !== selected)] : instances;
  for (const inst of candidates) {
    if (!inst.isRunning) continue;

    const statuses = instanceTaskRunStatus?.[inst.id];
    if (statuses && Object.keys(statuses).length > 0) {
      const runningTasks = inst.selectedTasks.filter((task) => statuses[task.id] === 'running');
      if (runningTasks.length > 0) {
        for (const task of runningTasks) {
          const scene = classifyIslandTask(task, taskEntriesByName);
          if (matches(scene)) return { instance: inst, scene };
        }
        continue;
      }

      const nextPendingTask = inst.selectedTasks.find((task) => statuses[task.id] === 'pending');
      if (nextPendingTask) {
        const scene = classifyIslandTask(nextPendingTask, taskEntriesByName);
        if (matches(scene)) return { instance: inst, scene };
      }
      continue;
    }

    // 首次点击开始后后端状态尚未回推前，以队列首个启用任务为准
    const firstEnabledTask = inst.selectedTasks.find((task) => task.enabled);
    if (firstEnabledTask) {
      const scene = classifyIslandTask(firstEnabledTask, taskEntriesByName);
      if (matches(scene)) return { instance: inst, scene };
    }
  }

  return null;
}

export function activeIslandActivity(params: FishingTaskState): {
  instance: Pick<Instance, 'id' | 'isRunning' | 'selectedTasks' | 'activeRunId'>;
  scene: IslandActivityScene;
} | null {
  return findIslandActivity(params);
}

export function fishingInstance(params: FishingTaskState) {
  return findIslandActivity(params, 'fish')?.instance ?? null;
}

export function beachcombingInstance(params: FishingTaskState) {
  return findIslandActivity(params, 'beachcombing')?.instance ?? null;
}

export interface OverlaySyncInput {
  enabled: boolean;
  trackActive: boolean;
  uiMode: FishingOverlayUiMode;
  islandSceneMode: IslandSceneMode;
  showMode: FishingOverlayShowMode;
  preview: boolean;
  activeTaskState: FishingTaskState | null;
  residentRun: string | null;
  lastAutoScene?: IslandActivityScene;
  lastAutoInstance?: string | null;
}

export function resolveOverlaySyncState(input: OverlaySyncInput) {
  const native = input.uiMode === 'dynamic-island';
  const mode = input.islandSceneMode;
  const task = !input.activeTaskState
    ? null
    : native
      ? islandTask(input.activeTaskState, mode)
      : (() => {
          const inst = fishingInstance(input.activeTaskState);
          return inst && { scene: 'fish' as const, run: inst.activeRunId ?? null, instance: inst.id };
        })();
  const resourceScene: IslandActivityScene = !native
    ? 'fish'
    : task?.scene === 'shore'
      ? 'beachcombing'
      : task?.scene === 'fish'
        ? 'fish'
        : mode === 'shore'
          ? 'beachcombing'
          : mode === 'fish'
            ? 'fish'
            : input.lastAutoInstance && input.lastAutoInstance !== input.activeTaskState?.activeInstanceId
              ? 'fish'
              : (input.lastAutoScene ?? 'fish');
  const islandScene: IslandSceneMode = !native ? 'fish' : (task?.scene ?? mode);
  const fishingActive = native ? !!task : task?.scene === 'fish';
  const harvestInstance = null;
  const watchResident =
    input.trackActive &&
    native &&
    !task &&
    !input.preview &&
    !!input.residentRun &&
    (mode === 'insect' || mode === 'shore');
  const watchHarvest = watchResident;
  const fishingRunId = task?.run ?? (watchHarvest ? input.residentRun || null : null);
  const taskActive = !!task;
  const preview = input.enabled && input.preview;
  const visible = shouldShowFishingOverlay(input.enabled, input.showMode, taskActive, preview);
  const loadResources = input.trackActive && native && (visible || watchHarvest);
  return {
    task,
    ownerInstance: task?.instance ?? input.activeTaskState?.activeInstanceId ?? null,
    ownerTask: task && 'taskId' in task ? task.taskId : undefined,
    resourceScene,
    islandScene,
    fishingActive,
    harvestInstance,
    watchHarvest,
    fishingRunId,
    taskActive,
    preview,
    visible,
    loadResources,
  };
}

export type ResidentAssistDisplayStatus = 'enabled' | 'disabled' | 'paused' | 'pausedByTask';

export function residentAssistStatus(
  state: Pick<ReturnType<typeof useExplorationStore.getState>, 'enabled' | 'status'> & {
    pauseReason?: ReturnType<typeof useExplorationStore.getState>['pauseReason'];
  },
): ResidentAssistDisplayStatus {
  if (!state.enabled) return 'disabled';
  if (state.status !== 'paused') return 'enabled';
  return state.pauseReason === 'task' ? 'pausedByTask' : 'paused';
}

export function shouldShowFishingOverlay(
  enabled: boolean,
  showMode: FishingOverlayShowMode,
  fishingActive: boolean,
  preview = false,
): boolean {
  return enabled && (preview || showMode === 'always' || fishingActive);
}

export function overlayDragUpdate(
  current: 'desktop' | 'game',
  placementMode: string | undefined,
  x: number,
  y: number,
) {
  const desktop = placementMode === 'desktop';
  const coordinates = desktop
    ? { desktopCustomX: Math.round(x), desktopCustomY: Math.round(y) }
    : { customX: Math.round(x), customY: Math.round(y) };
  return (current === 'desktop') === desktop ? { ...coordinates, position: 'custom' as const } : coordinates;
}

interface FishingOverlaySyncPayload {
  enabled: boolean;
  visible: boolean;
  placementMode: string;
  position: string;
  customX: number | null;
  customY: number | null;
  desktopCustomX: number | null;
  desktopCustomY: number | null;
  collapsed: boolean;
  antiCapture: boolean;
  clickThroughLocked: boolean;
  opacity: number;
  headerHeight: number;
  fishingActive: boolean;
  fishingRunId: string | null;
  nativeSummary: ReturnType<typeof useIslandResources>;
  islandScene: IslandSceneMode;
  harvestInstance: string | null;
  watchHarvest: boolean;
  preview: boolean;
  previewResetNonce: number;
  language: string;
  gameServer: string;
  uiMode: string;
  islandTheme: string;
  islandCollapseMode: string;
  islandAutoCollapseSec: number;
  islandAutoExpandOnFishing: boolean;
  islandRareCatchToast: boolean;
  appTheme: string;
}

/**
 * 在 Windows 桌面端主窗口中同步钓鱼数据悬浮窗的开关、显示时机、交互状态与自由拖动位置回写。
 * - 关闭状态零任务订阅、零事件监听、零 IPC 开销；
 * - 通过串行合并队列 + 后端分配 `syncSession` + 单调 `syncSeq` 发送同步命令，
 *   避免快速切换预览/开关时乱序覆写以及前端重载后序号归零。
 */
export function useFishingOverlaySync(ready: boolean) {
  const {
    fishingOverlay,
    fishingOverlayPreview,
    fishingOverlayPreviewResetNonce,
    setFishingOverlay,
    language,
    gameServer,
    theme,
    backendOS,
  } = useAppStore(
    useShallow((state) => ({
      fishingOverlay: state.fishingOverlay,
      fishingOverlayPreview: state.fishingOverlayPreview,
      fishingOverlayPreviewResetNonce: state.fishingOverlayPreviewResetNonce,
      setFishingOverlay: state.setFishingOverlay,
      language: state.language,
      gameServer: state.gameServer,
      theme: state.theme,
      backendOS: state.backendOS,
    })),
  );

  const isWindowsTauri = isTauri() && ready && isWindowsOS(backendOS);
  const trackActive = isWindowsTauri && fishingOverlay.enabled;

  const activeTaskState = useAppStore(
    useShallow((state) =>
      trackActive
        ? {
            instances: state.instances,
            activeInstanceId: state.activeInstanceId,
            instanceTaskRunStatus: state.instanceTaskRunStatus,
            obsycTaskIdMapping: state.obsycTaskIdMapping,
            projectInterface: state.projectInterface,
          }
        : null,
    ),
  );

  const hasActivatedRef = useRef(false);
  const syncQueueRef = useRef<OverlaySyncQueue<FishingOverlaySyncPayload> | null>(null);

  useEffect(() => {
    const queue = createOverlaySyncQueue<FishingOverlaySyncPayload>({
      initSession: () => invoke<number>('begin_fishing_overlay_sync_session'),
      send: async (payload) => {
        await invoke('sync_fishing_overlay', { options: payload });
      },
      onError: (err) => {
        loggers.app.warn('同步钓鱼数据悬浮窗失败:', err);
      },
    });
    syncQueueRef.current = queue;
    return () => {
      queue.dispose();
      if (syncQueueRef.current === queue) {
        syncQueueRef.current = null;
      }
    };
  }, []);

  const lastAutoInstanceRef = useRef<string | null>(null);
  const lastAutoSceneRef = useRef<IslandActivityScene>('fish');
  const assistStatus = useExplorationStore(state =>
    trackActive && fishingOverlay.uiMode === 'dynamic-island' ? residentAssistStatus(state) : 'disabled');
  const residentRun = useExplorationStore(state =>
    state.enabled && state.status === 'running' ? state.runId ?? null : null);
  const syncState = useMemo(
    () =>
      resolveOverlaySyncState({
        enabled: fishingOverlay.enabled,
        trackActive,
        uiMode: fishingOverlay.uiMode,
        islandSceneMode: fishingOverlay.islandScene,
        showMode: fishingOverlay.showMode,
        preview: fishingOverlayPreview,
        activeTaskState,
        residentRun,
        lastAutoInstance: lastAutoInstanceRef.current,
        lastAutoScene:
          fishingOverlayPreview && fishingOverlay.islandScene === 'auto'
            ? 'fish'
            : lastAutoSceneRef.current,
      }),
    [
      fishingOverlay.enabled,
      trackActive,
      fishingOverlay.uiMode,
      fishingOverlay.islandScene,
      fishingOverlay.showMode,
      fishingOverlayPreview,
      activeTaskState,
      residentRun,
    ],
  );
  useEffect(() => {
    if (syncState.task) {
      lastAutoInstanceRef.current = syncState.task.instance;
      lastAutoSceneRef.current = syncState.task.scene === 'shore' ? 'beachcombing' : 'fish';
    } else if (fishingOverlayPreview && fishingOverlay.islandScene === 'auto') {
      lastAutoSceneRef.current = 'fish';
    }
  }, [syncState.task, fishingOverlayPreview, fishingOverlay.islandScene]);
  const {
    resourceScene,
    islandScene,
    fishingActive,
    harvestInstance,
    watchHarvest,
    fishingRunId,
    preview,
    visible,
    loadResources,
  } = syncState;

  const resources = useIslandResources(
    loadResources,
    fishingOverlay.islandTheme,
    theme,
    resourceScene,
    assistStatus,
  );

  const { ownerInstance, ownerTask } = syncState;
  const nativeSummary = useMemo(() => resources && ({ ...resources, ownerInstance, ownerTask }),
    [resources, ownerInstance, ownerTask]);

  // 监听悬浮窗内的交互回写（仅在 Windows 桌面端且悬浮窗开启时挂载，关闭时零订阅开销）
  useEffect(() => {
    if (!trackActive) return;
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    void listen('fishing-overlay-capture-failed', () => {
      if (disposed) return;
      const message = i18n.t('settings.fishingOverlayCaptureFailed');
      loggers.app.warn(message);
      toast.warning(message, { id: 'fishing-overlay-capture-failed', duration: 10000 });
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{
      placementMode?: string;
      position?: string;
      customX?: number;
      customY?: number;
    }>('fishing-overlay-position-changed', (event) => {
      if (disposed || !event.payload) return;
      const { placementMode, customX, customY } = event.payload;
      if (typeof customX === 'number' && typeof customY === 'number' &&
          Number.isFinite(customX) && Number.isFinite(customY)) {
        const current = useAppStore.getState().fishingOverlay.placementMode;
        setFishingOverlay(overlayDragUpdate(current, placementMode, customX, customY));
      }
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{ collapsed?: boolean }>('fishing-overlay-collapsed-changed', (event) => {
      if (disposed || typeof event.payload?.collapsed !== 'boolean') return;
      setFishingOverlay({ collapsed: event.payload.collapsed });
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{ clickThroughLocked?: boolean }>('fishing-overlay-lock-changed', (event) => {
      if (disposed || typeof event.payload?.clickThroughLocked !== 'boolean') return;
      setFishingOverlay({ clickThroughLocked: event.payload.clickThroughLocked });
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [trackActive, setFishingOverlay]);

  // 同步最新配置与显示态到 Rust 悬浮窗控制器（串行合并队列 + 关闭后复位激活态）
  useEffect(() => {
    if (!isWindowsTauri) return;
    if (!fishingOverlay.enabled && !hasActivatedRef.current) return;

    syncQueueRef.current?.enqueue({
      enabled: fishingOverlay.enabled,
      visible,
      placementMode: fishingOverlay.placementMode,
      position: fishingOverlay.position,
      customX: fishingOverlay.customX ?? null,
      customY: fishingOverlay.customY ?? null,
      desktopCustomX: fishingOverlay.desktopCustomX ?? null,
      desktopCustomY: fishingOverlay.desktopCustomY ?? null,
      collapsed: fishingOverlay.collapsed,
      antiCapture: fishingOverlay.antiCapture,
      clickThroughLocked: fishingOverlay.clickThroughLocked,
      opacity: fishingOverlay.opacity / 100,
      headerHeight: 36,
      fishingActive,
      fishingRunId,
      islandScene,
      harvestInstance,
      watchHarvest,
      nativeSummary,
      preview,
      previewResetNonce: fishingOverlayPreviewResetNonce,
      language,
      gameServer,
      uiMode: fishingOverlay.uiMode,
      islandTheme: fishingOverlay.islandTheme,
      islandCollapseMode: fishingOverlay.islandCollapseMode,
      islandAutoCollapseSec: fishingOverlay.islandAutoCollapseSec,
      islandAutoExpandOnFishing: fishingOverlay.islandAutoExpandOnFishing,
      islandRareCatchToast: fishingOverlay.islandRareCatchToast,
      appTheme: theme,
    });

    hasActivatedRef.current = fishingOverlay.enabled;
  }, [
    isWindowsTauri,
    fishingOverlay,
    fishingOverlayPreviewResetNonce,
    fishingActive,
    fishingRunId,
    visible,
    preview,
    islandScene,
    harvestInstance,
    watchHarvest,
    nativeSummary,
    language,
    gameServer,
    theme,
  ]);
}

// Keep live data updates out of the main application render tree.
export function FishingOverlaySyncBridge({ ready }: { ready: boolean }) {
  useFishingOverlaySync(ready);
  return null;
}
