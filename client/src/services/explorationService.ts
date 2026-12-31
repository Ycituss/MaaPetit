import { create } from 'zustand';
import { toast } from 'sonner';
import { useAppStore } from '@/stores/appStore';
import {
  EXPLORATION_INSTANCE_ID as instanceId,
  agentExplorationFeatures,
  canRemindStarOrder,
  hasAgentExploration,
} from '@/types/exploration';
import { normalizeAgentConfigs, type SelectedTask } from '@/types/interface';
import {
  connectPreferredController,
  getLinuxDiscoveryNeeds,
  requiresUnlockedWorkstation,
  resolvePreferredController,
} from './controller';
import { computeResourcePaths } from '@/utils/resourcePath';
import { generateTaskPipelineOverride } from '@/tasks';
import { findLockedRunBlocker } from '@/utils/lockedSecrets';
import { buildPiEnvVars } from '@/utils/piEnv';
import i18n, { getInterfaceLangKey } from '@/i18n';
import { isTauri } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import { startGlobalCallbackListener, waitForCtrlResult, waitForResResult } from './callbackCache';
import { obsycService } from './obsycService';
import { syncDisplayProfile } from './displayProfileService';
import { stopInstanceTasks } from './taskStopService';

type Status = 'off' | 'starting' | 'running' | 'waiting' | 'paused' | 'stopping' | 'error';
export type ExplorationPauseReason = 'task' | 'update' | 'reconnect';
export const useExplorationStore = create<{
  enabled: boolean;
  status: Status;
  pauseReason: ExplorationPauseReason | null;
  runId?: string;
  error: string;
}>(() => ({ enabled: false, status: 'off', pauseReason: null, error: '' }));

export function getExplorationStatusLabel(status: Status): string {
  return i18n.t(`residentAssist.status.${status}`);
}

export const explorationStatusLabels: Record<Status, string> = {
  off: '已关闭', starting: '启动中', running: '运行中', waiting: '等待游戏', paused: '日常期间暂停', stopping: '停止中', error: '启动或运行失败',
};

let queue: Promise<unknown> = Promise.resolve();
let dailyReservations = 0;
let created = false;
let active = false;
let pendingRun: string | undefined;
let appliedSettings = '';
let resourceKey = '';
let revision = 0;
// Portal ScreenCast 会弹授权框：只允许在用户显式启用或日常暂停后复用连接池时发起。
let portalConnectArmed = false;
// 更新安装前主动暂停辅助：写入持久化的开关不动，重启后 initializeExploration 会重新拉起。
let updateSuspended = false;

function serialize<T>(work: () => Promise<T>): Promise<T> {
  const result = queue.then(work);
  queue = result.catch(() => {});
  return result;
}

function dailyBusy() {
  return dailyReservations > 0 || useAppStore.getState().instances.some((instance) => instance.isRunning);
}

type CleanupCause = 'failed' | 'completed' | 'explorationRestart';

function cleanupAction(cause?: CleanupCause) {
  if (cause === 'completed') return 'collect';
  if (cause === 'explorationRestart') return 'explorationRestart';
  if (!active) return cause === 'failed' ? 'preparationFailed' : 'preparationCancelled';
  // While the preference stays enabled, releasing the window is temporary.
  return useExplorationStore.getState().enabled ? 'explorationRestart' : 'stop';
}

async function stop(destroy = false, cause?: CleanupCause) {
  if (!created) return;
  // Await the Python action's finally blocks (input release and overlay close)
  // before allowing a daily controller to acquire the window.
  if (pendingRun && !await stopInstanceTasks(instanceId, pendingRun, cleanupAction(cause))) {
    throw new Error(i18n.t('residentAssist.error.stopTimeout'));
  }
  active = false;
  pendingRun = undefined;
  useExplorationStore.setState({ runId: undefined });
  appliedSettings = '';
  // Controller 仍在连接池中：日常结束后重连不会再次弹出 Portal 授权框。
  if (!destroy) portalConnectArmed = true;
  if (destroy) {
    await obsycService.destroyInstance(instanceId);
    created = false;
    resourceKey = '';
  }
}

class Superseded extends Error {}

function isReminderOnly(settings = useAppStore.getState().explorationSettings) {
  return settings.AssistStarOrder && !hasAgentExploration(settings);
}

function buildExplorationSignature(
  settings: ReturnType<typeof useAppStore.getState>['explorationSettings'],
  globalOptionValues: ReturnType<typeof useAppStore.getState>['globalOptionValues'],
  controllerKey: string,
  savedDevice: unknown,
): string {
  // 切换控制器/GameScope 实例/Portal 时必须重连，不能只比较辅助开关。
  // 由宿主管理的选项无需重启常驻辅助。
  const {
    TaskKeepAwake: _keepAwake,
    TaskUidMask: _uidMask,
    TaskUidMaskStyle: _uidMaskStyle,
    TaskUidMaskColor: _uidMaskColor,
    ...assistOptions
  } = globalOptionValues;
  return JSON.stringify([
    agentExplorationFeatures.map(({ key }) => settings[key]),
    assistOptions,
    controllerKey,
    savedDevice ?? null,
  ]);
}

async function reconcile() {
  const desired = useExplorationStore.getState();
  // 用户关掉辅助优先于「更新暂停」：暂停期间关开关也要真的 stop(true) 并落到 off。
  if (!desired.enabled) {
    await stop(true);
    useExplorationStore.setState({ status: 'off', pauseReason: null });
    return;
  }
  if (updateSuspended) {
    await stop();
    useExplorationStore.setState({ status: 'paused', pauseReason: 'update' });
    return;
  }
  const settings = useAppStore.getState().explorationSettings;
  if (isReminderOnly(settings)) {
    await stop(true, 'explorationRestart');
    if (!canRemindStarOrder) {
      // Keep the Windows preference in the shared config without starting a local task.
      useExplorationStore.setState({ enabled: false, status: 'off', pauseReason: null });
    } else if (desired.status !== 'running') {
      useExplorationStore.setState({ status: 'running', pauseReason: null });
    }
    return;
  }
  if (dailyBusy()) {
    await stop();
    useExplorationStore.setState({ status: 'paused', pauseReason: 'task' });
    return;
  }
  const backend = await obsycService.getAllStates();
  const state = useAppStore.getState();
  // A settings edit during the query belongs to the next monitor pass.
  if (state.explorationSettings !== settings) return;
  if (!backend) {
    useExplorationStore.setState({ status: 'waiting', pauseReason: null, error: '' });
    return;
  }
  if (Object.entries(backend.instances).some(([id, instState]) => id !== instanceId && instState.isRunning)) {
    await stop();
    useExplorationStore.setState({ status: 'paused', pauseReason: 'task' });
    return;
  }
  const activeInstance = state.instances.find((item) => item.id === state.activeInstanceId);
  const preferredName = state.activeInstanceId
    ? state.selectedController[state.activeInstanceId]
    : undefined;
  const controllerKey = preferredName || activeInstance?.controllerName || '';
  const savedDevice = activeInstance?.savedDevice ?? null;
  const signature = buildExplorationSignature(
    settings,
    state.globalOptionValues,
    controllerKey,
    savedDevice,
  );
  if (active && !backend.instances[instanceId]?.isRunning) {
    const result = backend.instances[instanceId]?.taskRunState;
    if (result?.overallStatus === 'Succeeded' || result?.statuses[instanceId] === 'succeeded') {
      revision++;
      // The game window can close while the user still wants assistance on
      // the next launch. Keep the preference enabled and wait for reconnection.
      useExplorationStore.setState({ status: 'stopping', pauseReason: null, error: '' });
      await stop(true, 'completed');
      useExplorationStore.setState({ status: 'paused', pauseReason: 'reconnect' });
      return;
    }
    throw new Error(i18n.t('residentAssist.error.ended'));
  }
  if (active && signature === appliedSettings) {
    if (useExplorationStore.getState().status !== 'running') {
      useExplorationStore.setState({ status: 'running', pauseReason: null });
    }
    return;
  }
  if (active) await stop();
  const currentRevision = revision;
  const check = () => {
    if (!useExplorationStore.getState().enabled || dailyBusy() || revision !== currentRevision) throw new Superseded();
    if (isReminderOnly()) throw new Superseded();
  };
  check();
  if (!hasAgentExploration(settings)) throw new Error(i18n.t('residentAssist.error.noFeatureEnabled'));
  const pi = useAppStore.getState().projectInterface;
  const controller = resolvePreferredController(
    pi?.controller ?? [],
    preferredName || activeInstance?.controllerName,
  );
  const resource = pi?.resource[0];
  if (!pi || !controller || !resource) throw new Error(i18n.t('residentAssist.error.missingEnv'));
  const linuxNeeds = controller.type === 'Linux' ? getLinuxDiscoveryNeeds(controller) : null;
  if (linuxNeeds?.isPortal && !portalConnectArmed) {
    useExplorationStore.setState({ status: 'waiting', pauseReason: null, error: '' });
    return;
  }
  if (!useAppStore.getState().obsycInitialized) await obsycService.init();
  check();
  // This runs every second while waiting, so nothing visible or costly happens before a window exists.
  const preConnect = useAppStore.getState();
  const connection = await connectPreferredController(
    controller,
    activeInstance?.savedDevice,
    { mode: preConnect.hdrCaptureMode, brightness: preConnect.hdrBrightness },
    { quiet: true },
  );
  if (!connection) {
    await stop(true);
    useExplorationStore.setState({ status: 'waiting', pauseReason: null, error: '' });
    return;
  }
  // 用户显式启用的这一次 Portal 发现已完成；后续由连接池复用，避免重复授权。
  if (linuxNeeds?.isPortal) portalConnectArmed = false;
  check();
  useExplorationStore.setState({ status: 'starting', pauseReason: null, error: '' });
  if (requiresUnlockedWorkstation(controller.type) && await obsycService.isWorkstationLocked()) {
    throw new Error(i18n.t('residentAssist.error.workstationLocked'));
  }
  await startGlobalCallbackListener();
  if (!created) {
    await obsycService.createInstance(instanceId);
    created = true;
  }
  check();
  pendingRun = await obsycService.beginManual(instanceId);
  check();
  const ctrlId = await obsycService.connectController(instanceId, connection.config, pendingRun);
  useAppStore.getState().registerCtrlIdName(instanceId, ctrlId, connection.deviceName, connection.targetType);
  if (await waitForCtrlResult(ctrlId) !== 'succeeded') throw new Error(i18n.t('residentAssist.error.connectFailed'));
  await syncDisplayProfile(instanceId);
  check();
  // Re-read store after init() and syncDisplayProfile() so updated display profile
  // globalOptionValues, obsycVersion, and basePath are never lost to an earlier snapshot.
  const postSyncState = useAppStore.getState();
  const paths = computeResourcePaths(resource, controller, postSyncState.basePath);
  const nextResourceKey = JSON.stringify(paths);
  if (resourceKey !== nextResourceKey) {
    const ids = await obsycService.loadResource(instanceId, paths, pendingRun);
    const results = await Promise.all(ids.map((id) => waitForResResult(id, 60000)));
    if (!ids.length || results.some((result) => result !== 'succeeded')) throw new Error(i18n.t('residentAssist.error.resourceFailed'));
    resourceKey = nextResourceKey;
  }
  check();
  const latest = useAppStore.getState();
  const latestPi = latest.projectInterface ?? pi;
  const assistTaskLabel = i18n.t('residentAssist.taskName');
  const task: SelectedTask = {
    id: instanceId, taskName: 'exploration', enabled: true, expanded: false,
    optionValues: Object.fromEntries(agentExplorationFeatures.map(({ key }) => [key, { type: 'switch', value: settings[key] }])),
  };
  const runtimeInterface = { ...latestPi, task: [...latestPi.task, {
    name: 'exploration', label: assistTaskLabel, entry: 'Obsyc_Exploration', option: agentExplorationFeatures.map(({ key }) => key),
  }] };
  const envs = buildPiEnvVars({
    projectInterface: latestPi, controllerName: controller.name, resourceName: resource.name,
    language: latest.language, obsycVersion: latest.obsycVersion,
    translations: latest.interfaceTranslations[getInterfaceLangKey(latest.language)],
  });
  const lockedBlocker = findLockedRunBlocker(
    { id: instanceId },
    [task],
    [],
    latest.lockedSecrets,
    runtimeInterface,
  );
  if (lockedBlocker) {
    throw new Error(i18n.t('config.lockedRunBlocked', { label: lockedBlocker.label }));
  }
  const appliedSignature = buildExplorationSignature(
    settings,
    latest.globalOptionValues,
    controllerKey,
    savedDevice,
  );
  latest.registerEntryTaskName('Obsyc_Exploration', assistTaskLabel);
  const ids = await obsycService.startTasks(instanceId, [{
    entry: 'Obsyc_Exploration', task_name: 'exploration', selected_task_id: instanceId,
    pipeline_override: generateTaskPipelineOverride(task, runtimeInterface, controller.name, resource.name, latest.globalOptionValues),
  }], normalizeAgentConfigs(latestPi.agent), latest.basePath, latest.tcpCompatMode, envs, { name: controller.name, type: controller.type }, undefined, pendingRun);
  ids.forEach((id) => latest.registerTaskIdName(id, assistTaskLabel));
  active = true;
  appliedSettings = appliedSignature;
  // A toggle or daily reservation can arrive while the Agent is starting.
  check();
  useExplorationStore.setState({ status: 'running', pauseReason: null, runId: pendingRun });
}

async function reconcileSafely() {
  try {
    await reconcile();
  } catch (error) {
    if (error instanceof Superseded) {
      try {
        const enabled = useExplorationStore.getState().enabled;
        const reminderOnly = enabled && isReminderOnly();
        await stop(!enabled || reminderOnly, reminderOnly ? 'explorationRestart' : undefined);
        const stillEnabled = useExplorationStore.getState().enabled;
        useExplorationStore.setState(
          stillEnabled
            ? { status: 'paused', pauseReason: updateSuspended ? 'update' : dailyBusy() ? 'task' : null }
            : { status: 'off', pauseReason: null },
        );
        return;
      } catch (stopError) { error = stopError; }
    }
    useExplorationStore.setState({ enabled: false, pauseReason: null });
    try { await stop(true, 'failed'); } catch (cleanupError) { loggers.task.error('辅助功能停止失败:', cleanupError); }
    const message = String(error instanceof Error ? error.message : error);
    useExplorationStore.setState({ status: 'error', pauseReason: null, error: message });
    useAppStore.getState().addLog(instanceId, { type: 'error', message });
    loggers.task.error('辅助功能:', message);
    toast.error(message, { id: 'exploration-error' });
  }
}

export function setExplorationEnabled(enabled: boolean) {
  revision++;
  if (enabled) portalConnectArmed = true;
  useAppStore.getState().setExplorationEnabledPreference(enabled);
  useExplorationStore.setState({ enabled, error: '', status: enabled ? 'starting' : 'stopping', pauseReason: null });
  void serialize(reconcileSafely);
}

/** Hydrate the persisted preference after the project config is loaded. */
export function initializeExploration(enabled: boolean) {
  revision++;
  // 持久化偏好恢复不算显式启用：Portal 需等待用户再次开启，避免启动即弹授权框。
  useExplorationStore.setState({ enabled, error: '', status: enabled ? 'starting' : 'off', pauseReason: null });
  if (enabled) void serialize(reconcileSafely);
}

export function explorationOwnsWindow() {
  return pendingRun !== undefined;
}

/** 常驻辅助开关是否打开（含 starting / waiting：尚未占用窗口，但轮询随时会拉起任务）。 */
export function explorationEnabled() {
  return useExplorationStore.getState().enabled;
}

/**
 * 暂停常驻辅助，给更新安装让出窗口。持久化的开关保持原样，
 * 重启后由 initializeExploration 自动恢复，用户设置不会丢。
 */
export async function suspendExplorationForUpdate(): Promise<boolean> {
  if (!useExplorationStore.getState().enabled) {
    return false;
  }
  revision++;
  updateSuspended = true;
  try {
    await serialize(async () => {
      await stop();
      if (useExplorationStore.getState().enabled) {
        useExplorationStore.setState({ status: 'paused', pauseReason: 'update' });
      }
    });
  } catch (error) {
    updateSuspended = false;
    throw error;
  }
  return true;
}

/** 安装没有走到重启（失败、外部安装器接管）时，把辅助交还回去。 */
export function resumeExplorationAfterUpdate() {
  if (!updateSuspended) {
    return;
  }
  updateSuspended = false;
  revision++;
  void serialize(reconcileSafely);
}

/** Reserve the window before prerequisites, connection changes, or task submission. */
export function dailyWindowReserved() {
  return dailyReservations > 0;
}

/** Run other window work (e.g. idle release) in the same queue as reservations, so it never overlaps a task start. */
export function queueWindowWork<T>(work: () => Promise<T>): Promise<T> {
  return serialize(work);
}

export async function reserveDailyWindow(): Promise<() => void> {
  dailyReservations++;
  revision++;
  try {
    await serialize(async () => {
      await stop();
      if (useExplorationStore.getState().enabled) {
        useExplorationStore.setState({ status: 'paused', pauseReason: 'task' });
      }
    });
  } catch (error) {
    dailyReservations--;
    throw error;
  }
  let released = false;
  return () => {
    if (released) return;
    released = true;
    dailyReservations--;
    // The backend owns task completion. The monitor resumes after it is idle.
  };
}

export function monitorExploration(): () => void {
  if (!isTauri()) return () => {};
  let pending = false;
  const timer = window.setInterval(() => {
    if (pending || updateSuspended || !useExplorationStore.getState().enabled) return;
    pending = true;
    void serialize(reconcileSafely).finally(() => { pending = false; });
  }, 1000);
  return () => window.clearInterval(timer);
}
