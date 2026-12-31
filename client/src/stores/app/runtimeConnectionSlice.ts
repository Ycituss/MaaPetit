import { DEFAULT_MAX_LOGS_PER_INSTANCE } from '@/types/config';
import type { SelectedTask } from '@/types/interface';
import type { ConnectionStatus, TaskStatus } from '@/types/obsyc';
import { resolveCompatTaskDef, isControllerAllowed, isResourceAllowed, cacheTaskEnabledForController } from '@/tasks';
import { generateId } from '@/utils/generateId';
import { clearLogsOnBackend, logToStdout, pushLogToBackend } from '@/utils/logStdout';
import { persistRuntimeLogs } from '@/utils/runtimeLogPersistence';
import type { AppState, LogEntry, TaskRunStatus } from '../types';
import { mapInstance } from './mapInstances';
import type { AppStore } from './storeTypes';

function isTaskControllerCompatible(
  taskDef: { controller?: string[] } | undefined,
  controllerName: string | undefined,
): boolean {
  return isControllerAllowed(taskDef, controllerName, 'allow');
}

function resolveTaskEnabledForController(
  task: SelectedTask,
  taskDef: { controller?: string[] } | undefined,
  previousControllerName: string | undefined,
  controllerName: string,
  enabledByController: Record<string, boolean>,
): boolean {
  if (!isTaskControllerCompatible(taskDef, controllerName)) return false;

  if (Object.prototype.hasOwnProperty.call(enabledByController, controllerName)) {
    return enabledByController[controllerName];
  }

  // 首次进入新控制器时继承当前值，但不能继承由“不支持该任务”产生的 false。
  if (isTaskControllerCompatible(taskDef, previousControllerName)) {
    return task.enabled;
  }

  const cachedEntries = Object.entries(enabledByController);
  for (let index = cachedEntries.length - 1; index >= 0; index -= 1) {
    const [cachedControllerName, enabled] = cachedEntries[index];
    if (isTaskControllerCompatible(taskDef, cachedControllerName)) return enabled;
  }

  return task.enabled;
}

function forwardLogToStdout(message: string) {
  const plain = message.replace(/<[^>]*>/g, '').trim();
  if (!plain) return;
  logToStdout(plain);
}

export function createRuntimeConnectionSlice(set: AppStore['setState'], get: AppStore['getState']) {
  return {
    // ObsycFramework 状态
    obsycInitialized: false,
    obsycVersion: null,
    setObsycInitialized: (initialized, version) =>
      set({
        obsycInitialized: initialized,
        obsycVersion: version || null,
      }),

    // 实例运行时状态
    instanceConnectionStatus: {},
    instanceResourceLoaded: {},
    instanceCurrentTaskId: {},
    instanceTaskStatus: {},

    setInstanceConnectionStatus: (instanceId, status, options) => {
      const previousStatus = get().instanceConnectionStatus[instanceId];
      if (
        previousStatus === 'Connected' &&
        status === 'Disconnected' &&
        !options?.keepRuntimeState
      ) {
        get().clearControllerRuntimeState(instanceId);
      }

      set((state) => ({
        instanceConnectionStatus: {
          ...state.instanceConnectionStatus,
          [instanceId]: status,
        },
      }));
    },

    setInstanceResourceLoaded: (instanceId, loaded) =>
      set((state) => ({
        instanceResourceLoaded: {
          ...state.instanceResourceLoaded,
          [instanceId]: loaded,
        },
      })),

    setInstanceCurrentTaskId: (instanceId, taskId) =>
      set((state) => ({
        instanceCurrentTaskId: {
          ...state.instanceCurrentTaskId,
          [instanceId]: taskId,
        },
      })),

    setInstanceTaskStatus: (instanceId, status) =>
      set((state) => ({
        instanceTaskStatus: {
          ...state.instanceTaskStatus,
          [instanceId]: status,
        },
      })),

    // 选中的控制器和资源
    selectedController: {},
    selectedResource: {},

    setSelectedController: (instanceId, controllerName) =>
      set((state) => {
        const pi = state.projectInterface;
        const updatedInstances = mapInstance(state.instances, instanceId, (instance) => {
          const previousControllerName =
            state.selectedController[instanceId] ||
            instance.controllerName ||
            pi?.controller[0]?.name;

          const updatedTasks = instance.selectedTasks.map((task) => {
            const taskDef = resolveCompatTaskDef(pi, task.taskName);
            const enabledByController =
              cacheTaskEnabledForController(
                task.enabledByController,
                previousControllerName,
                task.enabled,
              ) ?? {};

            const enabled = resolveTaskEnabledForController(
              task,
              taskDef,
              previousControllerName,
              controllerName,
              enabledByController,
            );

            return {
              ...task,
              enabled,
              enabledByController: cacheTaskEnabledForController(
                enabledByController,
                controllerName,
                enabled,
              ),
            };
          });

          return { ...instance, controllerName, selectedTasks: updatedTasks };
        });

        return {
          selectedController: {
            ...state.selectedController,
            [instanceId]: controllerName,
          },
          instances: updatedInstances,
        };
      }),

    setSelectedResource: (instanceId, resourceName) =>
      set((state) => {
        const pi = state.projectInterface;
        // 自动取消不兼容任务的勾选
        const updatedInstances = mapInstance(state.instances, instanceId, (instance) => {
          const updatedTasks = instance.selectedTasks.map((task) => {
            const taskDef = pi?.task.find((t) => t.name === task.taskName);
            // 如果任务指定了 resource 限制且不包含新资源，取消勾选
            if (!isResourceAllowed(taskDef, resourceName, 'deny')) {
              return { ...task, enabled: false };
            }
            return task;
          });

          return { ...instance, resourceName, selectedTasks: updatedTasks };
        });

        return {
          selectedResource: {
            ...state.selectedResource,
            [instanceId]: resourceName,
          },
          instances: updatedInstances,
        };
      }),

    // 保存设备信息到实例
    setInstanceSavedDevice: (instanceId, savedDevice) =>
      set((state) => ({
        instances: mapInstance(state.instances, instanceId, (i) => ({ ...i, savedDevice })),
      })),

    // 设备列表缓存
    cachedAdbDevices: [],
    cachedWin32Windows: [],
    cachedWlrootsSockets: [],
    cachedGamescopeInstances: [],
    setCachedAdbDevices: (devices) => set({ cachedAdbDevices: devices }),
    setCachedWin32Windows: (windows) => set({ cachedWin32Windows: windows }),
    setCachedWlrootsSockets: (sockets) => set({ cachedWlrootsSockets: sockets }),
    setCachedGamescopeInstances: (instances) => set({ cachedGamescopeInstances: instances }),

    // 从后端恢复 OBSYC 运行时状态（后端是单一真相来源）
    // skipRunningState: 运行时 state-changed 事件（connected/resource-loading）调用时
    // 为 true，避免过时的后端状态覆盖前端已设置的 isRunning（竞态：connect/resource 事件
    // 的防抖 getAllStates 可能在前端 setIsRunning(true) 之后、后端 startTasks 完成之前
    // 返回 false）。任务相关事件和初始化恢复时不传此选项，以后端为准。
    restoreBackendStates: (states, options) =>
      set((currentState) => {
        const skipRunning = (id: string) => options?.skipRunningState || options?.skipRunningFor?.has(id);
        const connectionStatus: Record<string, ConnectionStatus> = {};
        const resourceLoaded: Record<string, boolean> = {};
        const taskStatus: Record<string, TaskStatus | null> = {};
        const instanceTaskRunStatus: Record<string, Record<string, TaskRunStatus>> = {};
        const obsycTaskIdMapping: Record<string, Record<number, string>> = {};
        const instancePendingTaskIds: Record<string, number[]> = {};
        const instanceCurrentTaskIndex: Record<string, number> = {};

        // Keep the host timestamp across reloads and when a new run replaces a running one.
        let instancesChanged = false;
        const mappedInstances = currentState.instances.map((instance) => {
          if (skipRunning(instance.id)) return instance;
          const backend = states.instances[instance.id];
          if (!backend) {
            if (
              instance.isRunning ||
              instance.activeRunId !== undefined ||
              instance.activeRunStartedAt !== undefined ||
              instance.runFrameSize !== undefined
            ) {
              instancesChanged = true;
              return {
                ...instance,
                isRunning: false,
                activeRunId: undefined,
                activeRunStartedAt: undefined,
                runFrameSize: undefined,
              };
            }
            return instance;
          }
          const { isRunning, activeRun } = backend;
          const activeRunId = activeRun?.id;
          const activeRunStartedAt = activeRun?.startedAt;
          if (
            isRunning !== instance.isRunning ||
            activeRunId !== instance.activeRunId ||
            activeRunStartedAt !== instance.activeRunStartedAt
          ) {
            instancesChanged = true;
            const runFrameSize = isRunning && activeRunId === instance.activeRunId
              ? instance.runFrameSize : undefined;
            return { ...instance, isRunning, activeRunId, activeRunStartedAt, runFrameSize };
          }
          return instance;
        });
        const updatedInstances = instancesChanged ? mappedInstances : currentState.instances;
        const scheduleExecutions: AppState['scheduleExecutions'] = {};

        for (const [instanceId, state] of Object.entries(states.instances)) {
          connectionStatus[instanceId] = state.connected ? 'Connected' : 'Disconnected';
          resourceLoaded[instanceId] = state.resourceLoaded;
          if (state.activeRun?.trigger === 'schedule' && state.activeRun.policy != null) {
            scheduleExecutions[instanceId] = {
              policyName: state.activeRun.policy,
              startTime: state.activeRun.startedAt,
            };
          }

          // 从后端 task_run_state 恢复任务运行状态
          const trs = state.taskRunState;
          if (trs) {
            // 转换 statuses（string -> TaskRunStatus）
            const statuses: Record<string, TaskRunStatus> = {};
            for (const [k, v] of Object.entries(trs.statuses)) {
              statuses[k] = v as TaskRunStatus;
            }
            instanceTaskRunStatus[instanceId] = statuses;

            // 转换 mappings（string keys -> number keys）
            const mappings: Record<number, string> = {};
            for (const [k, v] of Object.entries(trs.mappings)) {
              mappings[Number(k)] = v;
            }
            obsycTaskIdMapping[instanceId] = mappings;

            instancePendingTaskIds[instanceId] = trs.pendingTaskIds ?? [];
            instanceCurrentTaskIndex[instanceId] = trs.currentTaskIndex ?? 0;

            // 映射 overall_status → instanceTaskStatus
            if (skipRunning(instanceId)) {
              const existing = currentState.instanceTaskStatus[instanceId];
              if (existing) {
                taskStatus[instanceId] = existing;
              }
            } else if (state.isRunning) {
              taskStatus[instanceId] = 'Running';
            } else if (trs.overallStatus === 'Succeeded') {
              taskStatus[instanceId] = 'Succeeded';
            } else if (trs.overallStatus === 'Failed') {
              taskStatus[instanceId] = 'Failed';
            }
          }
        }

        // 前端正在连接、后端还没连上（或实例还没创建）时保留「正在连接」，由连接流程收尾
        for (const [instanceId, status] of Object.entries(currentState.instanceConnectionStatus)) {
          if (status === 'Connecting' && connectionStatus[instanceId] !== 'Connected') {
            connectionStatus[instanceId] = 'Connecting';
          }
        }

        return {
          instances: updatedInstances,
          scheduleExecutions,
          instanceConnectionStatus: connectionStatus,
          instanceResourceLoaded: resourceLoaded,
          instanceTaskStatus: taskStatus,
          instanceTaskRunStatus,
          obsycTaskIdMapping,
          instancePendingTaskIds,
          instanceCurrentTaskIndex,
          cachedAdbDevices: states.cachedAdbDevices,
          cachedWin32Windows: states.cachedWin32Windows,
          cachedWlrootsSockets: states.cachedWlrootsSockets,
          cachedGamescopeInstances: states.cachedGamescopeInstances,
        };
      }),

    // 任务运行状态（只读缓存，由 restoreBackendStates 填充）
    instanceTaskRunStatus: {},
    obsycTaskIdMapping: {},
    instancePendingTaskIds: {},
    instanceCurrentTaskIndex: {},

    findObsycTaskIdBySelectedTaskId: (instanceId, selectedTaskId) => {
      const mapping = get().obsycTaskIdMapping[instanceId];
      if (!mapping) return null;
      for (const [obsycTaskIdStr, taskId] of Object.entries(mapping)) {
        if (taskId === selectedTaskId) {
          return Number(obsycTaskIdStr);
        }
      }
      return null;
    },

    clearTaskRunStatus: (instanceId) => {
      set((state) => ({
        instanceTaskRunStatus: Object.fromEntries(
          Object.entries(state.instanceTaskRunStatus).filter(([id]) => id !== instanceId),
        ),
        obsycTaskIdMapping: Object.fromEntries(
          Object.entries(state.obsycTaskIdMapping).filter(([id]) => id !== instanceId),
        ),
        instancePendingTaskIds: Object.fromEntries(
          Object.entries(state.instancePendingTaskIds).filter(([id]) => id !== instanceId),
        ),
        instanceCurrentTaskIndex: Object.fromEntries(
          Object.entries(state.instanceCurrentTaskIndex).filter(([id]) => id !== instanceId),
        ),
      }));
    },

    clearControllerRuntimeState: (instanceId) => {
      get().clearLogs(instanceId);
      get().clearTaskRunStatus(instanceId);

      set((state) => {
        const trackedCtrlIds = state.instanceCtrlIds[instanceId] ?? [];
        const nextCtrlIdToName = { ...state.ctrlIdToName };
        const nextCtrlIdToType = { ...state.ctrlIdToType };

        for (const ctrlId of trackedCtrlIds) {
          delete nextCtrlIdToName[ctrlId];
          delete nextCtrlIdToType[ctrlId];
        }

        const { [instanceId]: _removedCtrlIds, ...restInstanceCtrlIds } = state.instanceCtrlIds;
        const { [instanceId]: _removedConnectionStatus, ...restConnectionStatus } =
          state.instanceConnectionStatus;
        const { [instanceId]: _removedResourceLoaded, ...restResourceLoaded } =
          state.instanceResourceLoaded;
        const { [instanceId]: _removedCurrentTaskId, ...restCurrentTaskId } =
          state.instanceCurrentTaskId;
        const { [instanceId]: _removedTaskStatus, ...restTaskStatus } = state.instanceTaskStatus;

        return {
          ctrlIdToName: nextCtrlIdToName,
          ctrlIdToType: nextCtrlIdToType,
          instanceCtrlIds: restInstanceCtrlIds,
          instanceConnectionStatus: restConnectionStatus,
          instanceResourceLoaded: restResourceLoaded,
          instanceCurrentTaskId: restCurrentTaskId,
          instanceTaskStatus: restTaskStatus,
          scheduleExecutions: Object.fromEntries(
            Object.entries(state.scheduleExecutions).filter(([id]) => id !== instanceId),
          ),
        };
      });
    },

    // 定时执行状态
    scheduleExecutions: {},

    clearScheduleExecution: (instanceId) =>
      set((state) => ({
        scheduleExecutions: Object.fromEntries(
          Object.entries(state.scheduleExecutions).filter(([id]) => id !== instanceId),
        ),
      })),

    // 日志管理
    instanceLogs: {},

    addLog: (instanceId, log) =>
      set((state) => {
        const logs = state.instanceLogs[instanceId] || [];
        const now = new Date();
        const newLog: LogEntry = {
          id: generateId(),
          timestamp: now,
          ...log,
        };

        forwardLogToStdout(log.message);

        pushLogToBackend(
          instanceId,
          {
            id: newLog.id,
            timestamp: now.toISOString(),
            type: newLog.type,
            message: newLog.message,
            html: newLog.html,
          },
          newLog.taskEvent?.taskId ?? newLog.feedbackOrigin?.taskId,
        );

        const rawLimit = Number.isFinite(state.maxLogsPerInstance)
          ? state.maxLogsPerInstance
          : DEFAULT_MAX_LOGS_PER_INSTANCE;
        const limit = Math.min(10000, Math.max(100, Math.floor(rawLimit)));
        const updatedLogs = [...logs, newLog].slice(-limit);
        const nextLogs = {
          ...state.instanceLogs,
          [instanceId]: updatedLogs,
        };
        persistRuntimeLogs(nextLogs, state.maxLogsPerInstance);
        return {
          instanceLogs: nextLogs,
        };
      }),

    clearLogs: (instanceId) => {
      clearLogsOnBackend(instanceId);
      set((state) => {
        const nextLogs = {
          ...state.instanceLogs,
          [instanceId]: [],
        };
        persistRuntimeLogs(nextLogs, state.maxLogsPerInstance);
        return {
          instanceLogs: nextLogs,
        };
      });
    },

    // 回调 ID 与名称的映射
    ctrlIdToName: {},
    ctrlIdToType: {},
    instanceCtrlIds: {},
    resIdToName: {},
    resBatchInfo: {},
    taskIdToName: {},
    entryToTaskName: {},

    registerCtrlIdName: (instanceId, ctrlId, name, type) =>
      set((state) => ({
        ctrlIdToName: { ...state.ctrlIdToName, [ctrlId]: name },
        ctrlIdToType: { ...state.ctrlIdToType, [ctrlId]: type },
        instanceCtrlIds: {
          ...state.instanceCtrlIds,
          [instanceId]: Array.from(new Set([...(state.instanceCtrlIds[instanceId] ?? []), ctrlId])),
        },
      })),

    registerResIdName: (resId, name) =>
      set((state) => ({
        resIdToName: { ...state.resIdToName, [resId]: name },
      })),

    registerResBatch: (resIds) =>
      set((state) => {
        const newBatchInfo = { ...state.resBatchInfo };
        resIds.forEach((resId, index) => {
          newBatchInfo[resId] = {
            isFirst: index === 0,
            isLast: index === resIds.length - 1,
          };
        });
        return { resBatchInfo: newBatchInfo };
      }),

    registerTaskIdName: (taskId, name) =>
      set((state) => ({
        taskIdToName: { ...state.taskIdToName, [taskId]: name },
      })),

    registerEntryTaskName: (entry, name) =>
      set((state) => ({
        entryToTaskName: { ...state.entryToTaskName, [entry]: name },
      })),

    getCtrlName: (ctrlId) => get().ctrlIdToName[ctrlId],
    getCtrlType: (ctrlId) => get().ctrlIdToType[ctrlId],
    getResName: (resId) => get().resIdToName[resId],
    getResBatchInfo: (resId) => get().resBatchInfo[resId],
  } satisfies Partial<AppState>;
}
