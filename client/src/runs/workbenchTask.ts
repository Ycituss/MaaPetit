import { toast } from 'sonner';
import { useAppStore } from '@/stores/appStore';
import { normalizeAgentConfigs, type SelectedTask } from '@/types/interface';
import {
  connectPreferredController,
  requiresUnlockedWorkstation,
  resolvePreferredController,
} from '@/services/controller';
import { computeResourcePaths } from '@/utils/resourcePath';
import { generateTaskPipelineOverride } from '@/tasks';
import { buildPiEnvVars } from '@/utils/piEnv';
import { getInterfaceLangKey } from '@/i18n';
import { isTauri } from '@/utils/paths';
import { focusWindow } from '@/utils/windowUtils';
import { startGlobalCallbackListener, waitForCtrlResult, waitForResResult, waitForTaskResult } from '@/services/callbackCache';
import { obsycService } from '../services/obsycService';
import { syncDisplayProfile } from '../services/displayProfileService';
import { dailyWindowReserved, reserveDailyWindow } from '../services/explorationService';
import { stopInstanceTasks, type RunCleanup } from '../services/taskStopService';

/** Borrow the game window for a single interactive task without touching the user's queue. */
export async function runWorkbenchTask({
  instanceId,
  taskName,
  label,
  entry,
  params,
  signal,
  allowWeb = false,
  pollIntervalMs = 400,
  onSubmit,
  onStarted,
  onSuccess,
  onError,
  failureDetail,
  poll,
}: {
  instanceId: string;
  taskName: string;
  label: string;
  entry: string;
  params: Record<string, unknown>;
  signal: AbortSignal;
  allowWeb?: boolean;
  pollIntervalMs?: number;
  /**
   * Right before the host gets the task. From then on the task runs with or without this page. When this
   * throws, the host does not get it, and the run ends like one whose preparation failed.
   */
  onSubmit?: (runId: string) => void | Promise<void>;
  onStarted?: () => void;
  onSuccess?: () => Promise<void>;
  onError?: (message: string, aborted: boolean) => void;
  failureDetail?: () => Promise<string>;
  poll?: () => Promise<void>;
}) {
  let release: (() => void) | undefined;
  let stopKeepAlive: (() => void) | undefined;
  let created = false;
  let runId: string | undefined;
  let cleanup: RunCleanup = 'preparationFailed';
  let timer: number | undefined;
  const check = () => { if (signal.aborted) throw new Error(`${label}已停止`); };
  try {
    if (!allowWeb && !isTauri()) throw new Error(`请在桌面客户端${label}。`);
    const state = useAppStore.getState();
    const busy = `请等待当前任务结束后再${label}。`;
    const starting =
      typeof document !== 'undefined' && document.documentElement?.dataset?.obsycStarting === 'yes';
    if (starting || dailyWindowReserved() || state.instances.some((instance) => instance.isRunning)) {
      throw new Error(busy);
    }
    const pi = state.projectInterface;
    const activeInstance = state.instances.find((item) => item.id === state.activeInstanceId);
    const preferredName = state.activeInstanceId
      ? state.selectedController[state.activeInstanceId]
      : undefined;
    const controller = resolvePreferredController(
      pi?.controller ?? [],
      preferredName || activeInstance?.controllerName,
    );
    const resource = pi?.resource[0];
    if (!pi || !controller || !resource) throw new Error('请先加载项目资源。');
    if (requiresUnlockedWorkstation(controller.type) && await obsycService.isWorkstationLocked()) {
      throw new Error(`请解锁桌面后再${label}。`);
    }
    check();
    release = await reserveDailyWindow();
    check();
    const backend = await obsycService.getAllStates();
    if (!backend) throw new Error('无法读取任务状态。');
    if (Object.values(backend.instances).some((item) => item.isRunning)) throw new Error(busy);
    if (!state.obsycInitialized) await obsycService.init();
    await startGlobalCallbackListener();
    check();
    await obsycService.createInstance(instanceId);
    created = true;
    const connection = await connectPreferredController(controller, activeInstance?.savedDevice, {
      mode: state.hdrCaptureMode,
      brightness: state.hdrBrightness,
    });
    if (!connection) throw new Error('请先打开游戏。');
    runId = await obsycService.beginManual(instanceId);
    stopKeepAlive = obsycService.keepPreparationAlive?.(instanceId, runId);
    const ctrlId = await obsycService.connectController(instanceId, connection.config, runId);
    state.registerCtrlIdName(instanceId, ctrlId, connection.deviceName, connection.targetType);
    if (await waitForCtrlResult(ctrlId) !== 'succeeded') throw new Error('连接游戏窗口失败。');
    await syncDisplayProfile(instanceId);
    check();
    // Re-read store after init() and syncDisplayProfile() so updated display profile
    // globalOptionValues and obsycVersion are never lost to an earlier snapshot.
    const latest = useAppStore.getState();
    const resources = await obsycService.loadResource(
      instanceId,
      computeResourcePaths(resource, controller, latest.basePath),
      runId,
    );
    const loaded = await Promise.all(resources.map((value) => waitForResResult(value, 60000)));
    if (!resources.length || loaded.some((result) => result !== 'succeeded')) throw new Error(`${label}资源加载失败。`);
    check();
    const task: SelectedTask = { id: instanceId, taskName, enabled: true, expanded: false, optionValues: {} };
    const definition = { ...pi, task: [...pi.task, { name: taskName, label, entry }] };
    const override = JSON.parse(generateTaskPipelineOverride(task, definition, controller.name, resource.name, latest.globalOptionValues) || '[]');
    const envs = buildPiEnvVars({ projectInterface: pi, controllerName: controller.name, resourceName: resource.name,
      language: latest.language, obsycVersion: latest.obsycVersion,
      translations: latest.interfaceTranslations[getInterfaceLangKey(latest.language)] });
    latest.registerEntryTaskName(entry, label);
    await onSubmit?.(runId);
    check();
    const ids = await obsycService.startTasks(instanceId, [{ entry, task_name: taskName, selected_task_id: instanceId,
      pipeline_override: JSON.stringify([...override, { [entry]: { custom_action_param: params } }]) }],
    normalizeAgentConfigs(pi.agent), latest.basePath, latest.tcpCompatMode, envs, { name: controller.name, type: controller.type }, undefined, runId);
    stopKeepAlive?.();
    stopKeepAlive = undefined;
    cleanup = 'stop';
    ids.forEach((value) => latest.registerTaskIdName(value, label));
    if (ids.length !== 1) throw new Error(`${label}提交失败。`);
    check();
    onStarted?.();
    if (poll) timer = window.setInterval(() => void poll(), pollIntervalMs);
    const outcome = await waitForTaskResult(ids[0], { signal });
    cleanup = 'collect';
    check();
    if (outcome !== 'succeeded') throw new Error((await failureDetail?.()) || `${label}未完成，请查看日志。`);
    if (onSuccess) await onSuccess();
    else if (!poll) toast.success(`${label}完成`);
  } catch (error) {
    const message = String(error instanceof Error ? error.message : error);
    onError?.(message, signal.aborted);
    if (!signal.aborted) toast.error(message);
  } finally {
    window.clearInterval(timer);
    stopKeepAlive?.();
    let stopped = !runId;
    try {
      if (runId) {
        stopped = await stopInstanceTasks(
          instanceId,
          runId,
          cleanup === 'preparationFailed' && signal.aborted ? 'preparationCancelled' : cleanup,
        );
        if (!stopped) toast.error(`${label}尚未停止，请稍后再试。`);
      }
      if (created && stopped) await obsycService.destroyInstance(instanceId);
    } catch (error) {
      toast.error(String(error instanceof Error ? error.message : error));
    }
    release?.();
    if (runId && stopped && isTauri()) await focusWindow().catch(() => {});
    await poll?.();
  }
}
