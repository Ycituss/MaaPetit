import { create } from 'zustand';
import { toast } from 'sonner';
import { normalizeVisitStarCode } from '@/catalog/starCode';
import i18n, { getInterfaceLangKey } from '@/i18n';
import { useAppStore } from '@/stores/appStore';
import { isControllerAllowed, generateTaskPipelineOverride } from '@/tasks';
import {
  normalizeAgentConfigs,
  type ControllerItem,
  type ProjectInterface,
  type SelectedTask,
} from '@/types/interface';
import {
  connectPreferredController,
  getDesktopWindowFilters,
  requiresUnlockedWorkstation,
  resolvePreferredController,
} from './controller';
import { computeResourcePaths } from '@/utils/resourcePath';
import { buildPiEnvVars } from '@/utils/piEnv';
import { isTauri, isWindowsOS } from '@/utils/paths';
import {
  startGlobalCallbackListener,
  TaskResultWaitAbortedError,
  TaskResultWaitTimeoutError,
  waitForCtrlResult,
  waitForResResult,
  waitForTaskResult,
} from './callbackCache';
import { obsycService, type ObsycCallbackDetails } from '@/services/obsycService';
import { dailyWindowReserved, reserveDailyWindow } from '@/services/explorationService';
import { syncDisplayProfile } from '@/services/displayProfileService';
import { stopInstanceTasks, type RunCleanup } from '@/services/taskStopService';

export const STAR_VISIT_INSTANCE_ID = 'obsyc-star-visit';
export const STAR_VISIT_TASK_NAME = 'star_visit';
export const STAR_VISIT_ENTRY = 'Obsyc_StarVisit';

/**
 * Python `visit_by_star_code` waits up to 90s for arrival after opening the panel
 * and entering the code. Keep the outer wait slightly higher so Python's own timeout message
 * surfaces first while still bounding hung runs.
 */
const STAR_VISIT_TASK_TIMEOUT_MS = 135_000;

export type StarVisitPhase =
  | 'idle'
  | 'connecting'
  | 'submitting'
  | 'waiting_response'
  | 'stopping';

export type StarVisitUnavailableReason =
  | 'desktop_only'
  | 'platform_unsupported'
  | 'missing_resources'
  | 'other_task_running'
  | 'visit_in_progress';

export type StarVisitAvailability =
  | { available: true }
  | { available: false; reason: StarVisitUnavailableReason };

export interface StarVisitState {
  phase: StarVisitPhase;
  targetCode: string | null;
  targetLabel: string | null;
  statusMessage: string;
  lastError: string;
}

const INITIAL_STATE: StarVisitState = {
  phase: 'idle',
  targetCode: null,
  targetLabel: null,
  statusMessage: '',
  lastError: '',
};

export const useStarVisitStore = create<StarVisitState>(() => ({ ...INITIAL_STATE }));

let pending: Promise<boolean> | null = null;
let cancellation: AbortController | null = null;

/** Resolve a controller compatible with the `star_visit` task definition. */
export function resolveStarVisitController(
  projectInterface: ProjectInterface | null | undefined,
  preferredName?: string,
): ControllerItem | undefined {
  if (!projectInterface) return undefined;
  const taskDef = projectInterface.task.find((task) => task.name === STAR_VISIT_TASK_NAME);
  if (!taskDef) return undefined;
  const compatible = projectInterface.controller.filter((ctrl) =>
    isControllerAllowed(taskDef, ctrl.name, 'allow'),
  );
  if (compatible.length === 0) return undefined;
  return resolvePreferredController(compatible, preferredName) ?? compatible[0];
}

export interface StarVisitAvailabilityInput {
  isDesktopRuntime: boolean;
  backendOS: string | null;
  projectInterface: ProjectInterface | null;
  preferredControllerName?: string;
  hasRunningInstance: boolean;
  visitPhase: StarVisitPhase;
}

export function getStarVisitAvailability(
  input: StarVisitAvailabilityInput,
): StarVisitAvailability {
  if (!input.isDesktopRuntime) {
    return { available: false, reason: 'desktop_only' };
  }
  if (input.backendOS && !isWindowsOS(input.backendOS)) {
    return { available: false, reason: 'platform_unsupported' };
  }
  if (!input.projectInterface) {
    return { available: false, reason: 'missing_resources' };
  }
  const controller = resolveStarVisitController(
    input.projectInterface,
    input.preferredControllerName,
  );
  if (!controller || !input.projectInterface.resource[0]) {
    return { available: false, reason: 'platform_unsupported' };
  }
  if (input.visitPhase !== 'idle') {
    return { available: false, reason: 'visit_in_progress' };
  }
  if (input.hasRunningInstance) {
    return { available: false, reason: 'other_task_running' };
  }
  return { available: true };
}

export function getStarVisitUnavailableHintKey(reason: StarVisitUnavailableReason): string {
  switch (reason) {
    case 'desktop_only':
      return 'aggregator.starVisit.unavailableDesktopOnly';
    case 'platform_unsupported':
      return 'aggregator.starVisit.unavailablePlatform';
    case 'missing_resources':
      return 'aggregator.starVisit.unavailableResources';
    case 'other_task_running':
      return 'aggregator.starVisit.unavailableTaskRunning';
    case 'visit_in_progress':
      return 'aggregator.starVisit.unavailableBusy';
  }
}

export function starVisitBusy(): boolean {
  return pending !== null || useStarVisitStore.getState().phase !== 'idle';
}

export function clearStarVisitError(): void {
  if (useStarVisitStore.getState().lastError) {
    useStarVisitStore.setState({ lastError: '' });
  }
}

export function stopStarVisit(): void {
  if (!pending && useStarVisitStore.getState().phase === 'idle') return;
  useStarVisitStore.setState({
    phase: 'stopping',
    statusMessage: i18n.t('aggregator.starVisit.statusStopping'),
  });
  cancellation?.abort();
}

type VisitEvent = {
  kind: 'progress' | 'waiting_response' | 'success' | 'failure';
  content: string;
};

// Plain framework messages and future event kinds may update status, never the failure reason.
function visitEvent(message: string, details: ObsycCallbackDetails): VisitEvent | undefined {
  if (!('focus' in details) || !details.focus || typeof details.focus !== 'object') return;
  const entry: unknown = Reflect.get(details.focus, message);
  if (typeof entry === 'string') return { kind: 'progress', content: entry.trim() };
  if (!entry || typeof entry !== 'object' || !('content' in entry) || typeof entry.content !== 'string') return;
  const kind = 'kind' in entry ? entry.kind : undefined;
  return {
    kind: kind === 'waiting_response' || kind === 'success' || kind === 'failure' ? kind : 'progress',
    content: entry.content.trim(),
  };
}

export function startOneClickStarVisit(
  rawStarCode: string,
  targetLabel?: string,
): Promise<boolean> {
  if (pending) {
    toast.info(i18n.t('aggregator.starVisit.unavailableBusy'));
    return Promise.resolve(false);
  }
  const code = normalizeVisitStarCode(rawStarCode);
  if (!code) {
    const message = i18n.t('aggregator.starVisit.invalidCode');
    useStarVisitStore.setState({ lastError: message });
    toast.error(message);
    return Promise.resolve(false);
  }

  const label = targetLabel?.trim() || code;
  const abort = new AbortController();
  cancellation = abort;
  useStarVisitStore.setState({
    phase: 'connecting',
    targetCode: code,
    targetLabel: label,
    statusMessage: i18n.t('aggregator.starVisit.statusConnecting'),
    lastError: '',
  });

  const promise = runOneClickStarVisit(code, label, abort.signal).finally(() => {
    pending = null;
    cancellation = null;
    useStarVisitStore.setState((prev) => ({
      phase: 'idle',
      targetCode: null,
      targetLabel: null,
      statusMessage: '',
      lastError: prev.lastError,
    }));
  });
  pending = promise;
  return promise;
}

async function runOneClickStarVisit(
  code: string,
  targetLabel: string,
  signal: AbortSignal,
): Promise<boolean> {
  let releaseExploration: (() => void) | undefined;
  let releaseWindowHold: (() => Promise<void>) | undefined;
  let unlistenCallback: (() => void) | undefined;
  let created = false;
  let runId: string | undefined;
  let cleanup: RunCleanup = 'preparationFailed';
  let submittedTaskId: number | null = null;
  let lastFailureMessage = '';

  const checkAborted = () => {
    if (signal.aborted) {
      throw new TaskResultWaitAbortedError();
    }
  };

  try {
    const state = useAppStore.getState();
    const activeInstance = state.instances.find((item) => item.id === state.activeInstanceId);
    const preferredName = state.activeInstanceId
      ? state.selectedController[state.activeInstanceId]
      : undefined;

    const availability = getStarVisitAvailability({
      isDesktopRuntime: isTauri(),
      backendOS: state.backendOS,
      projectInterface: state.projectInterface,
      preferredControllerName: preferredName || activeInstance?.controllerName,
      hasRunningInstance: state.instances.some((inst) => inst.isRunning),
      visitPhase: 'idle',
    });
    if (!availability.available) {
      throw new Error(i18n.t(getStarVisitUnavailableHintKey(availability.reason)));
    }
    if (dailyWindowReserved()) {
      throw new Error(i18n.t('aggregator.starVisit.unavailableTaskRunning'));
    }

    const pi = state.projectInterface!;
    const controller = resolveStarVisitController(
      pi,
      preferredName || activeInstance?.controllerName,
    );
    const resource = pi.resource[0];
    if (!controller || !resource) {
      throw new Error(i18n.t('aggregator.starVisit.unavailablePlatform'));
    }

    if (requiresUnlockedWorkstation(controller.type) && await obsycService.isWorkstationLocked()) {
      throw new Error(i18n.t('taskList.autoConnect.workstationLocked'));
    }

    checkAborted();
    releaseExploration = await reserveDailyWindow();
    checkAborted();

    const backend = await obsycService.getAllStates();
    if (!backend) {
      throw new Error(i18n.t('aggregator.starVisit.backendUnavailable'));
    }
    if (Object.values(backend.instances).some((inst) => inst.isRunning)) {
      throw new Error(i18n.t('aggregator.starVisit.unavailableTaskRunning'));
    }

    if (!useAppStore.getState().obsycInitialized) {
      await obsycService.init();
    }
    await startGlobalCallbackListener();
    checkAborted();

    await obsycService.createInstance(STAR_VISIT_INSTANCE_ID);
    created = true;
    releaseWindowHold = await obsycService.holdWindow(STAR_VISIT_INSTANCE_ID).catch(() => undefined);
    checkAborted();

    const preConnectState = useAppStore.getState();
    const connection = await connectPreferredController(controller, activeInstance?.savedDevice, {
      mode: preConnectState.hdrCaptureMode,
      brightness: preConnectState.hdrBrightness,
    });
    if (!connection) {
      const filters = getDesktopWindowFilters(controller);
      const hintKey = await obsycService
        .diagnoseWin32WindowSearch(filters.classRegex, filters.titleRegex)
        .catch(() => '');
      const message =
        hintKey && hintKey !== 'controller.noWindowsHint'
          ? i18n.t(hintKey)
          : i18n.t('aggregator.starVisit.gameNotConnected');
      throw new Error(message);
    }
    checkAborted();

    runId = await obsycService.beginManual(STAR_VISIT_INSTANCE_ID);
    const ctrlId = await obsycService.connectController(STAR_VISIT_INSTANCE_ID, connection.config, runId);
    useAppStore.getState().registerCtrlIdName(
      STAR_VISIT_INSTANCE_ID,
      ctrlId,
      connection.deviceName,
      connection.targetType,
    );
    if (await waitForCtrlResult(ctrlId) !== 'succeeded') {
      throw new Error(i18n.t('aggregator.starVisit.connectFailed'));
    }
    await syncDisplayProfile(STAR_VISIT_INSTANCE_ID);
    checkAborted();

    // Re-read store after init() and syncDisplayProfile() so updated display profile
    // globalOptionValues, obsycVersion, and basePath are never lost to an earlier snapshot.
    const postSyncState = useAppStore.getState();
    const resourcePaths = computeResourcePaths(resource, controller, postSyncState.basePath);
    const resIds = await obsycService.loadResource(STAR_VISIT_INSTANCE_ID, resourcePaths, runId);
    const loaded = await Promise.all(resIds.map((id) => waitForResResult(id, 60_000)));
    if (!resIds.length || loaded.some((res) => res !== 'succeeded')) {
      throw new Error(i18n.t('aggregator.starVisit.resourceFailed'));
    }
    checkAborted();

    // Capture live progress & rejection messages emitted by `visit_by_star_code(runtime, star_code)`.
    unlistenCallback = await obsycService.onCallback((message, details, sourceInstanceId) => {
      const matchesInstance =
        sourceInstanceId === STAR_VISIT_INSTANCE_ID
        || (submittedTaskId !== null && details.task_id === submittedTaskId);
      if (!matchesInstance) return;
      const event = visitEvent(message, details);
      if (!event?.content) return;
      if (event.kind === 'failure') lastFailureMessage = event.content;
      if (signal.aborted) return;
      if (event.kind === 'waiting_response') {
        useStarVisitStore.setState({
          phase: 'waiting_response',
          statusMessage: event.content,
        });
      } else {
        useStarVisitStore.setState({ statusMessage: event.content });
      }
    });

    const tempTask: SelectedTask = {
      id: STAR_VISIT_INSTANCE_ID,
      taskName: STAR_VISIT_TASK_NAME,
      enabled: true,
      expanded: false,
      optionValues: {
        StarVisit_Code: {
          type: 'input',
          values: { star_code: code },
        },
      },
    };
    const latest = useAppStore.getState();
    const latestPi = latest.projectInterface ?? pi;
    const pipelineOverride = generateTaskPipelineOverride(
      tempTask,
      latestPi,
      controller.name,
      resource.name,
      latest.globalOptionValues,
    );
    const envs = buildPiEnvVars({
      projectInterface: latestPi,
      controllerName: controller.name,
      resourceName: resource.name,
      language: latest.language,
      obsycVersion: latest.obsycVersion,
      translations: latest.interfaceTranslations[getInterfaceLangKey(latest.language)],
    });

    const taskLabel = i18n.t('aggregator.starVisit.taskName');
    useStarVisitStore.setState({
      phase: 'submitting',
      statusMessage: i18n.t('aggregator.starVisit.statusSubmitting'),
    });

    const ids = await obsycService.startTasks(
      STAR_VISIT_INSTANCE_ID,
      [
        {
          entry: STAR_VISIT_ENTRY,
          task_name: STAR_VISIT_TASK_NAME,
          selected_task_id: STAR_VISIT_INSTANCE_ID,
          pipeline_override: pipelineOverride,
        },
      ],
      normalizeAgentConfigs(latestPi.agent),
      latest.basePath,
      latest.tcpCompatMode,
      envs,
      { name: controller.name, type: controller.type },
      [code],
      runId,
    );
    cleanup = 'stop';
    ids.forEach((id) => latest.registerTaskIdName(id, taskLabel));
    if (ids.length !== 1) {
      throw new Error(i18n.t('aggregator.starVisit.submitFailed'));
    }
    submittedTaskId = ids[0];

    const outcome = await waitForTaskResult(submittedTaskId, {
      signal,
      timeoutMs: STAR_VISIT_TASK_TIMEOUT_MS,
    });
    cleanup = 'collect';
    checkAborted();

    if (outcome !== 'succeeded') {
      throw new Error(lastFailureMessage || i18n.t('aggregator.starVisit.failedFallback'));
    }

    toast.success(i18n.t('aggregator.starVisit.succeeded', { target: targetLabel }));
    return true;
  } catch (error) {
    if (signal.aborted || error instanceof TaskResultWaitAbortedError) {
      toast.info(i18n.t('aggregator.starVisit.cancelled'));
      return false;
    }
    const message =
      error instanceof TaskResultWaitTimeoutError
        ? lastFailureMessage || i18n.t('aggregator.starVisit.timeout')
        : String(error instanceof Error ? error.message : error);
    useStarVisitStore.setState({ lastError: message });
    toast.error(message);
    return false;
  } finally {
    try {
      unlistenCallback?.();
    } catch {
      // ignore unlisten failure
    }
    try {
      if (runId) {
        await stopInstanceTasks(STAR_VISIT_INSTANCE_ID, runId,
        cleanup === 'preparationFailed' && signal.aborted ? 'preparationCancelled' : cleanup);
      }
    } catch {
      // ignore cleanup error
    }
    try {
      await releaseWindowHold?.();
    } catch {
      // ignore release failure
    }
    try {
      if (created) {
        await obsycService.destroyInstance(STAR_VISIT_INSTANCE_ID);
      }
    } catch {
      // ignore destroy error
    }
    releaseExploration?.();
  }
}
