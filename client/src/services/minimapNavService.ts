import { toast } from 'sonner';
import { useAppStore } from '@/stores/appStore';
import { EXPLORATION_INSTANCE_ID } from '@/types/exploration';
import { normalizeAgentConfigs, type SelectedTask } from '@/types/interface';
import {
  connectPreferredController,
  requiresUnlockedWorkstation,
  resolvePreferredController,
} from './controller';
import { computeResourcePaths } from '@/utils/resourcePath';
import { generateTaskPipelineOverride } from '@/tasks';
import { buildPiEnvVars } from '@/utils/piEnv';
import { getInterfaceLangKey } from '@/i18n';
import { isTauri } from '@/utils/paths';
import {
  startGlobalCallbackListener,
  waitForCtrlResult,
  waitForResResult,
  waitForTaskResult,
} from './callbackCache';
import { obsycService } from './obsycService';
import { dailyWindowReserved, reserveDailyWindow } from './explorationService';
import { stopInstanceTasks, type RunCleanup } from './taskStopService';

export const MINIMAP_NAV_INSTANCE_ID = 'obsyc-minimap-nav';
const INSTANCE_ID = MINIMAP_NAV_INSTANCE_ID;

type AllStatesSnapshot = Awaited<ReturnType<typeof obsycService.getAllStates>>;

let pending: Promise<void> | null = null;
let cancellation: AbortController | null = null;

function hasRunningStoreInstance(): boolean {
  return useAppStore
    .getState()
    .instances.some((inst) => inst.id !== EXPLORATION_INSTANCE_ID && inst.isRunning);
}

function hasOtherRunningBackendInstance(backend: AllStatesSnapshot): boolean {
  return Boolean(
    backend
    && Object.entries(backend.instances).some(
      ([id, inst]) => id !== EXPLORATION_INSTANCE_ID && inst.isRunning,
    ),
  );
}

function isAnotherTaskStarting(): boolean {
  return (
    typeof document !== 'undefined'
    && document.documentElement?.dataset?.obsycStarting === 'yes'
  );
}

export function minimapNavBusy(): boolean {
  return pending !== null;
}

export function stopMinimapNavigation(): void {
  if (!pending) return;
  cancellation?.abort();
}

/**
 * 启动小地图定点寻路会话；若会话已在运行，直接静默返回（Python 端 140ms 轮询
 * `minimap_nav_target.json` 自动热重规划新终点）。
 */
export function startMinimapNavigation(): Promise<void> {
  if (pending) return pending;
  const abort = new AbortController();
  cancellation = abort;
  pending = runMinimapNav(abort.signal).finally(() => {
    pending = null;
    cancellation = null;
  });
  return pending;
}

async function runMinimapNav(signal: AbortSignal): Promise<void> {
  let release: (() => void) | undefined;
  let created = false;
  let runId: string | undefined;
  let cleanup: RunCleanup = 'preparationFailed';
  const check = () => {
    if (signal.aborted) throw new Error('定点寻路已停止');
  };
  try {
    if (!isTauri()) return;
    if (dailyWindowReserved() || hasRunningStoreInstance()) {
      // 若主界面任务面板中用户已手动启动 `minimap_goto`，其 Python 循环会自动热读取新定点，无需报错。
      return;
    }
    const initialBackend = await obsycService.getAllStates();
    check();
    if (
      dailyWindowReserved()
      || hasRunningStoreInstance()
      || hasOtherRunningBackendInstance(initialBackend)
    ) {
      // 若主界面任务面板中用户已手动启动 `minimap_goto`，其 Python 循环会自动热读取新定点，无需报错。
      return;
    }
    const state = useAppStore.getState();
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
    if (!pi || !controller || !resource) throw new Error('请先等待项目资源加载完成。');
    if (requiresUnlockedWorkstation(controller.type) && await obsycService.isWorkstationLocked()) {
      throw new Error('请解锁桌面后再使用小地图定点寻路。');
    }
    check();
    if (dailyWindowReserved() || hasRunningStoreInstance()) {
      return;
    }
    release = await reserveDailyWindow();
    check();
    const backendAfterReserve = await obsycService.getAllStates();
    check();
    if (
      isAnotherTaskStarting()
      || hasRunningStoreInstance()
      || hasOtherRunningBackendInstance(backendAfterReserve)
    ) {
      return;
    }
    if (!useAppStore.getState().obsycInitialized) await obsycService.init();
    await startGlobalCallbackListener();
    check();
    await obsycService.createInstance(INSTANCE_ID);
    created = true;
    const latestAfterCreate = useAppStore.getState();
    const latestActiveInstance = latestAfterCreate.instances.find(
      (item) => item.id === latestAfterCreate.activeInstanceId,
    );
    const connection = await connectPreferredController(
      controller,
      latestActiveInstance?.savedDevice ?? activeInstance?.savedDevice,
      {
        mode: latestAfterCreate.hdrCaptureMode,
        brightness: latestAfterCreate.hdrBrightness,
      },
    );
    if (!connection) throw new Error('未找到运行中的游戏窗口，请先启动《星布谷地》。');
    check();
    runId = await obsycService.beginManual(INSTANCE_ID);
    check();
    const ctrlId = await obsycService.connectController(INSTANCE_ID, connection.config, runId);
    useAppStore
      .getState()
      .registerCtrlIdName(INSTANCE_ID, ctrlId, connection.deviceName, connection.targetType);
    if (await waitForCtrlResult(ctrlId) !== 'succeeded') throw new Error('连接游戏窗口失败。');
    check();
    const resources = await obsycService.loadResource(
      INSTANCE_ID,
      computeResourcePaths(resource, controller, useAppStore.getState().basePath),
      runId,
    );
    const loaded = await Promise.all(resources.map((value) => waitForResResult(value, 60000)));
    if (!resources.length || loaded.some((res) => res !== 'succeeded')) {
      throw new Error('定点寻路资源加载失败。');
    }
    check();
    const latest = useAppStore.getState();
    const task: SelectedTask = {
      id: INSTANCE_ID,
      taskName: 'minimap_goto',
      enabled: true,
      expanded: false,
      optionValues: {},
    };
    const envs = buildPiEnvVars({
      projectInterface: pi,
      controllerName: controller.name,
      resourceName: resource.name,
      language: latest.language,
      obsycVersion: latest.obsycVersion,
      translations: latest.interfaceTranslations[getInterfaceLangKey(latest.language)],
    });
    latest.registerEntryTaskName('Obsyc_MinimapGoto', '小地图定点寻路测试');
    const baseOverrides = generateTaskPipelineOverride(
      task,
      pi,
      controller.name,
      resource.name,
      latest.globalOptionValues,
    );
    const ids = await obsycService.startTasks(
      INSTANCE_ID,
      [
        {
          entry: 'Obsyc_MinimapGoto',
          task_name: 'minimap_goto',
          selected_task_id: INSTANCE_ID,
          pipeline_override: baseOverrides,
        },
      ],
      normalizeAgentConfigs(pi.agent),
      latest.basePath,
      latest.tcpCompatMode,
      envs,
      { name: controller.name, type: controller.type },
      undefined,
      runId,
    );
    cleanup = 'stop';
    ids.forEach((value) => useAppStore.getState().registerTaskIdName(value, '小地图定点寻路测试'));
    if (ids.length !== 1) throw new Error('定点寻路任务提交失败。');
    check();
    await waitForTaskResult(ids[0], { signal });
    cleanup = 'collect';
  } catch (error) {
    if (!signal.aborted) {
      toast.error(String(error instanceof Error ? error.message : error));
    }
  } finally {
    try {
      if (runId && !await stopInstanceTasks(INSTANCE_ID, runId,
        cleanup === 'preparationFailed' && signal.aborted ? 'preparationCancelled' : cleanup)) throw new Error("小地图导航尚未停止");
      if (created) await obsycService.destroyInstance(INSTANCE_ID);
    } catch {
      // 忽略清理异常
    }
    release?.();
  }
}
