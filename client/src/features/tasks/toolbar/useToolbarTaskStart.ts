import { useState, useEffect, useRef, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { flushSaveConfigAsync, useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import {
  isBackgroundModeEnabled,
  isControllerAllowed,
  isResourceAllowed,
  isTaskBackgroundAllowed,
  isTaskCompatible,
  collectPasswordPlaintextsFromRunnableTasks,
  generateTaskPipelineOverride,
  getMxuSpecialTask,
  isPretaskName,
  getPretaskItem,
  buildPretaskArgs,
  buildPretaskDef,
  resolveCompatTaskDef,
  filterTasksForRun,
  buildStartGameLaunchCommand,
  isStartGameTaskName,
  isTaskAvailable,
  formatCheckboxCountViolation,
  validateInstanceCheckboxCounts,
  formatInputOptionViolation,
  validateInstanceInputOptions,
} from '@/tasks';
import { obsycService } from '@/services/obsycService';
import { configRevision } from '@/stores/configFile';
import {
  beginTaskStart,
  isPreActionActiveInSnapshot,
  onRuntimeSnapshotSynced,
  reconcileBusyBeforeStart,
  reconcileStartError,
  refreshBackendStates,
  registerSubmittedTaskNames,
} from '@/services/taskRuntimeSync';
import { syncDisplayProfile } from '@/services/displayProfileService';
import { buildTaskOptionSummary } from '@/services/telemetryService';
import { findLockedRunBlocker } from '@/utils/lockedSecrets';
import { loggers } from '@/utils/logger';
import { computeResourcePaths } from '@/utils/resourcePath';
import { isResourceDirty, verifyAndFinalizeResourceLoad } from '@/utils/resourceLoadGuard';
import type { TaskConfig, ControllerConfig } from '@/types/obsyc';
import { normalizeAgentConfigs } from '@/types/interface';
import {
  buildDesktopWindowControllerConfig,
  discoverLinuxControllerConfig,
  getDesktopWindowFilters,
  findMatchingAdbDevice,
  isDesktopWindowControllerType,
  requiresUnlockedWorkstation,
} from '@/services/controller';
import type { Instance, TaskItem, PretaskItem } from '@/types/interface';
import { resolveI18nText } from '@/services/contentResolver';
import { getInterfaceLangKey } from '@/i18n';
import { startGlobalCallbackListener, waitForResResult } from '@/services/callbackCache';
import type { TaskStartOptions, TaskStartOutcome } from '@/services/taskStartService';
import { reserveDailyWindow } from '@/services/explorationService';
import { starVisitBusy } from '@/services/starVisitService';
import { isTauri } from '@/utils/paths';
import { onStateChanged } from '@/services/wsService';
import { buildPiEnvVars } from '@/utils/piEnv';

const log = loggers.task;
const PRE_ACTION_CANCELLED_ERROR = 'MXU_PRE_ACTION_CANCELLED';

/**
 * 启动任务的三种结果：成功提交、失败、被用户取消（前置动作取消等）。
 * 定时触发依赖它区分「真失败」与「用户中断」——后者不应发送失败通知。
 */
type StartOutcome = TaskStartOutcome;

export function useToolbarTaskStart(
  currentControllerName: string | undefined,
  currentResourceName: string | undefined,
  setIsStopping: (value: boolean) => void,
) {
  const { t } = useTranslation();
  const {
    collapseAllTasks,
    updateInstance,
    projectInterface,
    basePath,
    instanceConnectionStatus,
    instanceResourceLoaded,
    setInstanceTaskStatus,
    setInstanceConnectionStatus,
    setInstanceResourceLoaded,
    selectedController,
    selectedResource,
    clearScheduleExecution,
    // 回调 ID 映射
    registerCtrlIdName,
    registerResIdName,
    registerResBatch,
    registerEntryTaskName,
    // 日志
    addLog,
    // 添加任务面板
    setShowAddTaskPanel,
    // 国际化
    interfaceTranslations,
    language,
    // 调试设置
    tcpCompatMode,
    // ObsycFramework 版本
    obsycVersion,
  } = useAppStore(
    useShallow((state) => ({
      collapseAllTasks: state.collapseAllTasks,
      updateInstance: state.updateInstance,
      projectInterface: state.projectInterface,
      basePath: state.basePath,
      instanceConnectionStatus: state.instanceConnectionStatus,
      instanceResourceLoaded: state.instanceResourceLoaded,
      setInstanceTaskStatus: state.setInstanceTaskStatus,
      setInstanceConnectionStatus: state.setInstanceConnectionStatus,
      setInstanceResourceLoaded: state.setInstanceResourceLoaded,
      selectedController: state.selectedController,
      selectedResource: state.selectedResource,
      clearScheduleExecution: state.clearScheduleExecution,
      registerCtrlIdName: state.registerCtrlIdName,
      registerResIdName: state.registerResIdName,
      registerResBatch: state.registerResBatch,
      registerEntryTaskName: state.registerEntryTaskName,
      addLog: state.addLog,
      setShowAddTaskPanel: state.setShowAddTaskPanel,
      interfaceTranslations: state.interfaceTranslations,
      language: state.language,
      tcpCompatMode: state.tcpCompatMode,
      obsycVersion: state.obsycVersion,
    })),
  );

  const [preActionControlledInstanceId, setPreActionControlledInstanceId] = useState<string | null>(
    null,
  );
  const preActionControlledInstanceIdRef = useRef<string | null>(null);
  const preActionRunIdRef = useRef<string | null>(null);
  const preActionStopRequestedRef = useRef(false);
  const lastStartCancelledRef = useRef(false);

  // 获取当前语言的翻译
  const langKey = getInterfaceLangKey(language);
  const translations = interfaceTranslations[langKey];

  /**
   * 初始化 ObsycFramework
   */
  const ensureObsycInitialized = async () => {
    try {
      await obsycService.getVersion();
      return true;
    } catch {
      await obsycService.init();
      return true;
    }
  };

  const beginPreActionControl = useCallback(async (targetInstanceId: string, runId?: string) => {
    preActionControlledInstanceIdRef.current = targetInstanceId;
    preActionRunIdRef.current = runId ?? null;
    preActionStopRequestedRef.current = false;
    setPreActionControlledInstanceId(targetInstanceId);
  }, []);

  const endPreActionControl = useCallback(async (targetInstanceId: string, runId?: string) => {
    if (
      preActionControlledInstanceIdRef.current === targetInstanceId &&
      (!runId || !preActionRunIdRef.current || preActionRunIdRef.current === runId)
    ) {
      preActionControlledInstanceIdRef.current = null;
      preActionRunIdRef.current = null;
      preActionStopRequestedRef.current = false;
      setPreActionControlledInstanceId((current) =>
        current === targetInstanceId ? null : current,
      );
    }
  }, []);

  const clearStalePreActionControl = useCallback(
    (expectedInstanceId?: string, expectedRunId?: string | null) => {
      const currentId = preActionControlledInstanceIdRef.current;
      if (!currentId) return;
      if (expectedInstanceId && currentId !== expectedInstanceId) return;
      if (
        expectedRunId !== undefined &&
        expectedRunId !== null &&
        preActionRunIdRef.current !== null &&
        preActionRunIdRef.current !== expectedRunId
      ) {
        return;
      }
      preActionStopRequestedRef.current = true;
      preActionControlledInstanceIdRef.current = null;
      preActionRunIdRef.current = null;
      setPreActionControlledInstanceId((current) => (current === currentId ? null : current));
    },
    [],
  );

  // 后端运行快照刷新后（含 run-finished / 页面回前台 / WS 建连），自动清理已失效的本地前置控制态
  useEffect(() => {
    return onRuntimeSnapshotSynced((snapshot, excluded) => {
      const controlledId = preActionControlledInstanceIdRef.current;
      if (!controlledId || excluded?.has(controlledId)) return;
      const controlledRunId = preActionRunIdRef.current;
      if (
        !isPreActionActiveInSnapshot(
          { instanceId: controlledId, runId: controlledRunId },
          snapshot,
        )
      ) {
        log.warn(
          `实例 ${controlledId}: 后端运行快照显示已空闲或轮次已结束，自动清理过期的本地前置动作状态`,
        );
        clearStalePreActionControl(controlledId, controlledRunId);
      }
    });
  }, [clearStalePreActionControl]);

  const throwIfPreActionStopped = useCallback((targetInstanceId: string, runId?: string) => {
    if (
      (preActionControlledInstanceIdRef.current === targetInstanceId &&
        preActionStopRequestedRef.current) ||
      (runId &&
        (preActionControlledInstanceIdRef.current !== targetInstanceId ||
          preActionRunIdRef.current !== runId))
    ) {
      throw new Error(PRE_ACTION_CANCELLED_ERROR);
    }
  }, []);

  const waitWithStopCheck = useCallback(
    async (totalMs: number, targetInstanceId: string, runId?: string) => {
      const intervalMs = 100;
      let elapsed = 0;
      while (elapsed < totalMs) {
        throwIfPreActionStopped(targetInstanceId, runId);
        const sleepMs = Math.min(intervalMs, totalMs - elapsed);
        await new Promise((resolve) => setTimeout(resolve, sleepMs));
        elapsed += sleepMs;
      }
      throwIfPreActionStopped(targetInstanceId, runId);
    },
    [throwIfPreActionStopped],
  );

  /**
   * 统一任务启动入口 - 供手动启动、定时启动、快捷键启动等场景复用
   * @param targetInstance 目标实例
   * @param options 启动选项
   * @returns 是否成功启动
   */
  const startTasksForInstance = useCallback(
    async (targetInstance: Instance, options?: TaskStartOptions): Promise<StartOutcome> => {
      const { onPhaseChange, startFromTaskId, singleTaskId } = options || {};
      const targetId = targetInstance.id;
      const targetTasks = targetInstance.selectedTasks || [];
      lastStartCancelledRef.current = false;

      const failStart = (reason: string): StartOutcome => {
        const message = `${t('taskList.autoConnect.startFailed')}: ${reason}`;
        log.warn(`实例 ${targetInstance.name}: ${message}`);
        addLog(targetId, { type: 'error', message });
        onPhaseChange?.('idle');
        return 'failed';
      };


      // UID is confirmed inside the game task before consulting period state.
      const candidates = filterTasksForRun(targetTasks, { startFromTaskId, singleTaskId });
      const currentDevMode = useAppStore.getState().devMode;
      const tasksToRun = candidates.filter(
        (task) => isTaskAvailable(projectInterface?.task.find((def) => def.name === task.taskName), currentDevMode),
      );
      if (tasksToRun.length === 0) {
        if (singleTaskId || startFromTaskId) return failStart(t('taskList.autoConnect.taskNotFound'));
        return failStart(t('dashboard.noEnabledTasks'));
      }

      // 检查是否正在运行（含单自动流互斥）。若本地缓存提示运行中或前置动作中，
      // 先向后端拉取权威运行状态快照复核：后端已空闲则自动同步清理并继续启动；
      // 后端确实在运行则同步刷新前端状态后再拒绝，避免界面显示空闲却报已在运行。
      const preActionSnapshot = preActionControlledInstanceIdRef.current
        ? {
            instanceId: preActionControlledInstanceIdRef.current,
            runId: preActionRunIdRef.current,
          }
        : null;
      const busyDecision = await reconcileBusyBeforeStart({
        preAction: preActionSnapshot,
        starVisitBusy: starVisitBusy(),
        onClearStalePreAction: () => {
          clearStalePreActionControl(preActionSnapshot?.instanceId, preActionSnapshot?.runId);
        },
      });
      if (busyDecision.blocked) {
        return failStart(t('taskList.autoConnect.alreadyRunning'));
      }
      if (busyDecision.clearedStaleState) {
        log.info(
          `实例 ${targetInstance.name}: 本地运行态缓存已过期，后端确认空闲并已自动同步，继续启动`,
        );
      }

      // 获取控制器和资源配置
      const controllerName = selectedController[targetId] || projectInterface?.controller[0]?.name;
      const resourceName = selectedResource[targetId] || projectInterface?.resource[0]?.name;

      // 过滤掉不兼容当前控制器/资源或当前运行模式的任务
      const backgroundMode = isBackgroundModeEnabled(
        useAppStore.getState().globalOptionValues,
        projectInterface,
      );
      const compatibleTasks = tasksToRun.filter((t) => {
        const taskDef = resolveCompatTaskDef(projectInterface, t.taskName);
        return (
          isTaskCompatible(taskDef, controllerName, resourceName) &&
          isTaskBackgroundAllowed(t.taskName, backgroundMode)
        );
      });

      // 如果有任务因不兼容被跳过，记录警告
      const compatibleTaskIds = new Set(compatibleTasks.map((t) => t.id));
      const skippedTasks = tasksToRun.filter((t) => !compatibleTaskIds.has(t.id));
      if (skippedTasks.length > 0) {
        log.warn(
          `实例 ${targetInstance.name}: ${t('taskList.tasksSkippedDueToIncompatibility', { count: skippedTasks.length })}`,
        );
        // 向用户显示跳过任务的警告
        addLog(targetId, {
          type: 'warning',
          message: t('taskList.tasksSkippedDueToIncompatibility', { count: skippedTasks.length }),
        });
        skippedTasks.forEach((task) => {
          const taskDef = resolveCompatTaskDef(projectInterface, task.taskName);
          const taskLabel = taskDef?.label
            ? resolveI18nText(taskDef.label, translations)
            : task.taskName;

          // 检查是控制器不兼容、资源不兼容还是后台模式不支持
          const isControllerIncompatible = !isControllerAllowed(taskDef, controllerName, 'allow');

          const isResourceIncompatible = !isResourceAllowed(taskDef, resourceName, 'allow');

          const isBackgroundIncompatible = !isTaskBackgroundAllowed(task.taskName, backgroundMode);

          if (isControllerIncompatible) {
            log.warn(`  - ${t('taskList.taskSkippedController', { taskName: taskLabel })}`);
          }
          if (isResourceIncompatible) {
            log.warn(`  - ${t('taskList.taskSkippedResource', { taskName: taskLabel })}`);
          }
          if (isBackgroundIncompatible) {
            const msg = t('taskRuntime.foregroundSkippedLog', { taskName: taskLabel });
            log.warn(`  - ${msg}`);
            addLog(targetId, { type: 'warning', message: msg });
          }
        });
      }

      // 如果所有启用的任务都被过滤掉了，则无法启动
      if (compatibleTasks.length === 0) {
        return failStart(t('taskList.noCompatibleTasks'));
      }

      const checkboxViolations = validateInstanceCheckboxCounts(
        compatibleTasks,
        projectInterface,
        controllerName,
        resourceName,
        useAppStore.getState().globalOptionValues,
      );
      if (checkboxViolations.length > 0) {
        for (const violation of checkboxViolations) {
          const message = formatCheckboxCountViolation(
            violation,
            compatibleTasks,
            projectInterface,
            translations,
            t,
          );
          log.warn(`实例 ${targetInstance.name}: ${message}`);
          addLog(targetId, { type: 'error', message });
        }
        return 'failed';
      }

      const lockedBlocker = findLockedRunBlocker(
        targetInstance,
        compatibleTasks,
        targetInstance.preActions ?? [],
        useAppStore.getState().lockedSecrets,
        projectInterface,
      );
      if (lockedBlocker) {
        return failStart(t('config.lockedRunBlocked', { label: lockedBlocker.label }));
      }

      const inputViolations = validateInstanceInputOptions(
        compatibleTasks,
        projectInterface,
        controllerName,
        resourceName,
        useAppStore.getState().globalOptionValues,
      );
      if (inputViolations.length > 0) {
        for (const violation of inputViolations) {
          const message = formatInputOptionViolation(
            violation,
            compatibleTasks,
            projectInterface,
            translations,
            t,
          );
          log.warn(`实例 ${targetInstance.name}: ${message}`);
          addLog(targetId, { type: 'error', message });
        }
        return 'failed';
      }

      const controller = projectInterface?.controller.find((c) => c.name === controllerName);
      const resource = projectInterface?.resource.find((r) => r.name === resourceName);
      const savedDevice = targetInstance.savedDevice;

      // 检查是否有保存的设备配置
      const hasSavedDevice = Boolean(
        savedDevice &&
        (savedDevice.adbDeviceName ||
          savedDevice.windowName ||
          savedDevice.wlrSocketPath ||
          savedDevice.playcoverAddress),
      );
      if (!controller) {
        return failStart(t('errors.controllerNotFound'));
      }

      // Portal permissions, custom controllers and MXU-only entries still need
      // interactive discovery or client-defined overrides.
      const useSavedPlan =
        (controller.type === 'Win32' ||
          (controller.type === 'Linux' && controller.linux?.pipewire_source === 'Gamescope')) &&
        compatibleTasks.every(task =>
          !getMxuSpecialTask(task.taskName) &&
          (!isPretaskName(task.taskName) || isStartGameTaskName(task.taskName)),
        );

      // 只有依赖 Windows 交互式桌面的实际控制器才受锁屏限制。
      // ADB、Linux 和 PlayCover 均可在锁屏时运行。
      if (
        !useSavedPlan && requiresUnlockedWorkstation(controller.type) &&
        (await obsycService.isWorkstationLocked())
      ) {
        return failStart(t('taskList.autoConnect.workstationLocked'));
      }

      const canUseSavedDevice = hasSavedDevice && savedDevice;

      let isTargetConnected = instanceConnectionStatus[targetId] === 'Connected';
      const isTargetResourceLoaded = instanceResourceLoaded[targetId] || false;

      // 判断是否可以运行：已连接+资源已加载、有保存设备+资源、或有控制器+资源（自动搜索）
      const canStartTask =
        (isTargetConnected && isTargetResourceLoaded) ||
        (hasSavedDevice && resource) ||
        (controller && resource);

      if (!canStartTask) {
        return failStart(t('taskList.autoConnect.needConfig'));
      }

      // 若后端存在未确认释放的部分资源，在任何前置任务/前置程序启动前立即拦截
      if (isResourceDirty(targetId)) {
        return failStart(t('taskList.autoConnect.resourceFailed'));
      }

      let releaseExploration: (() => void) | undefined;
      let releaseWindowHold: (() => Promise<void>) | undefined;
      let markedConnecting = false;
      let runId: string | undefined;
      let endRenewal: (() => void) | undefined;
      let preparation: 'preparationFailed' | 'preparationCancelled' | 'submitted' = 'preparationFailed';

      const connectInteractive = async (runId: string): Promise<StartOutcome | undefined> => {
        let needsReconnect = false;
        let shouldDelayAfterAdbConnected = false;

        // v2.7.0: 连接 Controller 前执行 pretask（如游戏设置），先于前置程序运行，
        // 确保诸如注册表写入等操作在应用被前置程序启动之前完成。
        // pretask 以伪任务形式存在于任务列表中，此处从已启用的兼容任务中筛出。
        const enabledPretasks = compatibleTasks
          .filter((task) => isPretaskName(task.taskName))
          .map((task) => ({ task, item: getPretaskItem(projectInterface, task.taskName) }))
          .filter((p): p is { task: (typeof compatibleTasks)[0]; item: PretaskItem } => !!p.item);

        if (enabledPretasks.length > 0) {
          let requiredPretask = false;
          try {
            for (const { task, item } of enabledPretasks) {
              requiredPretask = item.required === true;
              const args = buildPretaskArgs(
                item,
                task.optionValues ?? {},
                projectInterface,
                controllerName,
                resourceName,
              );
              const displayName =
                resolveI18nText(item.label, translations) || item.name || item.exec;

              log.info(`实例 ${targetInstance.name}: 执行预任务:`, item.exec, args);
              addLog(targetId, {
                type: 'info',
                message: t('action.pretaskStarting', { name: displayName }),
              });

              throwIfPreActionStopped(targetId, runId);
              const exitCode = await obsycService.runPretask(
                targetId, runId, item.exec, args, basePath, item.cancel_on_stop,
              );
              throwIfPreActionStopped(targetId, runId);

              if (exitCode !== 0) {
                log.warn(`实例 ${targetInstance.name}: 预任务退出码非零:`, exitCode);
                addLog(targetId, {
                  type: 'warning',
                  message: t('action.pretaskExitCode', { code: exitCode }),
                });
                if (requiredPretask) {
                  throw new Error(`${displayName}: ${t('action.pretaskExitCode', { code: exitCode })}`);
                }
              } else {
                addLog(targetId, {
                  type: 'success',
                  message: t('action.pretaskCompleted', { name: displayName }),
                });
              }
              if (item.entry) needsReconnect = true;
            }
          } catch (err) {
            if ((err instanceof Error ? err.message : String(err)) === PRE_ACTION_CANCELLED_ERROR) {
              // 取消由外层统一处理，finally 会清理前置控制状态
              throw err;
            }
            log.error(`实例 ${targetInstance.name}: 预任务执行失败:`, err);
            addLog(targetId, {
              type: 'error',
              message: t('action.pretaskFailed', { error: String(err) }),
            });
            if (requiredPretask) throw err;
          }
        }

        // 若首个普通任务为「启动游戏」，在连接控制器前先拉起游戏并进入主界面；
        // 排在队列中段的「启动游戏」由宿主在对应分段切换时执行拉起与重连。
        const leadingNormalTask = compatibleTasks.find((task) => !isPretaskName(task.taskName));
        if (leadingNormalTask && isStartGameTaskName(leadingNormalTask.taskName)) {
          const launchTaskDef = projectInterface?.task.find(
            (item) => item.name === leadingNormalTask.taskName,
          );
          const displayName =
            leadingNormalTask.customName ||
            (launchTaskDef?.label ? resolveI18nText(launchTaskDef.label, translations) : '') ||
            leadingNormalTask.taskName;
          const { program, args } = buildStartGameLaunchCommand(
            leadingNormalTask,
            projectInterface,
          );
          try {
            log.info(`实例 ${targetInstance.name}: 执行启动游戏引导:`, program, args);
            addLog(targetId, {
              type: 'info',
              message: t('action.pretaskStarting', { name: displayName }),
            });
            if (!isTauri()) {
              await flushSaveConfigAsync();
            }
            throwIfPreActionStopped(targetId, runId);
            const exitCode = await obsycService.runPretask(
              targetId,
              runId,
              program,
              args,
              basePath,
              true,
              leadingNormalTask.id,
            );
            throwIfPreActionStopped(targetId, runId);
            if (exitCode !== 0) {
              log.warn(`实例 ${targetInstance.name}: 启动游戏退出码非零:`, exitCode);
              addLog(targetId, {
                type: 'warning',
                message: t('action.pretaskExitCode', { code: exitCode }),
              });
              throw new Error(`${displayName}: ${t('action.pretaskExitCode', { code: exitCode })}`);
            }
            addLog(targetId, {
              type: 'success',
              message: t('action.pretaskCompleted', { name: displayName }),
            });
            needsReconnect = true;
          } catch (err) {
            if ((err instanceof Error ? err.message : String(err)) === PRE_ACTION_CANCELLED_ERROR) {
              throw err;
            }
            log.error(`实例 ${targetInstance.name}: 启动游戏失败:`, err);
            addLog(targetId, {
              type: 'error',
              message: t('action.pretaskFailed', { error: String(err) }),
            });
            throw err;
          }
        }

        // 收集所有启用且有程序路径的前置程序，按列表顺序执行
        const allPreActions = (targetInstance.preActions ?? []).filter(
          (a) => a.enabled && a.program.trim(),
        );

        if (allPreActions.length > 0) {
          await flushSaveConfigAsync();

          try {
            for (const preAction of allPreActions) {
              const programPath = isTauri() ? preAction.program.trim() : 'registered:' + preAction.id;
              const processName = programPath.split(/[/\\]/).pop() || programPath;

              // 检查是否应跳过已运行的前置程序
              if (preAction.skipIfRunning) {
                if (await obsycService.isProcessRunning(programPath)) {
                  log.info(`实例 ${targetInstance.name}: 前置程序已在运行，跳过执行:`, processName);
                  addLog(targetId, {
                    type: 'info',
                    message: t('action.preActionSkipped', { name: processName }),
                  });
                  continue;
                }
              }

              log.info(`实例 ${targetInstance.name}: 执行前置动作:`, programPath);
              addLog(targetId, {
                type: 'info',
                message: t('action.preActionStartingNamed', { name: processName }),
              });

              throwIfPreActionStopped(targetId, runId);
              const exitCode = await obsycService.runAction(
                targetId,
                runId,
                programPath,
                preAction.args,
                basePath,
                preAction.waitForExit ?? true,
                preAction.useCmd ?? false,
              );
              throwIfPreActionStopped(targetId, runId);

              if (exitCode !== 0) {
                log.warn(`实例 ${targetInstance.name}: 前置动作退出码非零:`, exitCode);
                addLog(targetId, {
                  type: 'warning',
                  message: t('action.preActionExitCode', { code: exitCode }),
                });
              } else {
                addLog(targetId, {
                  type: 'success',
                  message: t('action.preActionCompletedNamed', { name: processName }),
                });
              }
            }

            // 所有前置程序执行完毕后，等待设备/窗口就绪再连接
            const shouldWaitAfterPreActions = !!controller;
            if (shouldWaitAfterPreActions && controller) {
              const controllerType = controller.type;
              const isWindowType = isDesktopWindowControllerType(controllerType);
              log.info(`实例 ${targetInstance.name}: 等待${isWindowType ? '窗口' : '设备'}就绪...`);
              if (isWindowType) {
                addLog(targetId, {
                  type: 'info',
                  message: savedDevice?.windowName
                    ? t('action.waitingForWindowNamed', { name: savedDevice.windowName })
                    : t('action.waitingForAnyWindow'),
                });
              } else {
                addLog(targetId, {
                  type: 'info',
                  message: savedDevice?.adbDeviceName
                    ? t('action.waitingForDeviceNamed', { name: savedDevice.adbDeviceName })
                    : t('action.waitingForAnyDevice'),
                });
              }
              let deviceFound = false;
              let attempts = 0;
              const maxAttempts = 300;

              while (!deviceFound && attempts < maxAttempts) {
                throwIfPreActionStopped(targetId, runId);
                try {
                  if (controllerType === 'Adb') {
                    const devices = await obsycService.findAdbDevices();
                    if (savedDevice?.adbDeviceName) {
                      deviceFound = !!findMatchingAdbDevice(devices, savedDevice);
                    } else {
                      deviceFound = devices.length > 0;
                    }
                  } else if (isDesktopWindowControllerType(controllerType)) {
                    const { classRegex, titleRegex } = getDesktopWindowFilters(controller);
                    const windows = await obsycService.findWin32Windows(classRegex, titleRegex);
                    if (savedDevice?.windowName) {
                      deviceFound = windows.some((w) => w.window_name === savedDevice.windowName);
                    } else {
                      deviceFound = windows.length > 0;
                    }
                  } else if (controllerType === 'WlRoots') {
                    const sockets = await obsycService.findWlrootsSockets();
                    if (savedDevice?.wlrSocketPath) {
                      deviceFound = sockets.includes(savedDevice.wlrSocketPath);
                    } else {
                      deviceFound = sockets.length > 0;
                    }
                  } else {
                    deviceFound = true;
                  }
                } catch (searchErr) {
                  log.warn(
                    `实例 ${targetInstance.name}: ${isWindowType ? '窗口' : '设备'}搜索出错:`,
                    searchErr,
                  );
                }

                if (!deviceFound) {
                  attempts++;
                  await waitWithStopCheck(1000, targetId, runId);
                }
              }

              if (deviceFound) {
                log.info(`实例 ${targetInstance.name}: ${isWindowType ? '窗口' : '设备'}已就绪`);
                addLog(targetId, {
                  type: 'success',
                  message: isWindowType ? t('action.windowReady') : t('action.deviceReady'),
                });
                if (
                  !savedDevice?.windowName &&
                  !savedDevice?.adbDeviceName &&
                  !savedDevice?.wlrSocketPath &&
                  !savedDevice?.playcoverAddress
                ) {
                  try {
                    if (controllerType === 'Adb') {
                      const devices = await obsycService.findAdbDevices();
                      if (devices.length > 0) {
                        addLog(targetId, {
                          type: 'info',
                          message: t('taskList.autoConnect.autoSelectedDevice', {
                            name: devices[0].name || devices[0].address,
                          }),
                        });
                      }
                    } else if (isDesktopWindowControllerType(controllerType)) {
                      const { classRegex, titleRegex } = getDesktopWindowFilters(controller);
                      const windows = await obsycService.findWin32Windows(classRegex, titleRegex);
                      if (windows.length > 0) {
                        addLog(targetId, {
                          type: 'info',
                          message: t('taskList.autoConnect.autoSelectedWindow', {
                            name: windows[0].window_name || windows[0].class_name,
                          }),
                        });
                      }
                    } else if (controllerType === 'WlRoots') {
                      const sockets = await obsycService.findWlrootsSockets();
                      if (sockets.length > 0) {
                        addLog(targetId, {
                          type: 'info',
                          message: t('taskList.autoConnect.autoSelectedDevice', {
                            name: sockets[0],
                          }),
                        });
                      }
                    }
                  } catch {
                    // 忽略二次搜索错误
                  }
                }

                needsReconnect = true;
                // 设备/窗口已就绪，先等待稳定再连接
                const settleSec = useAppStore.getState().preActionConnectDelaySec ?? 5;
                if (settleSec > 0) {
                  log.info(
                    `实例 ${targetInstance.name}: ${isWindowType ? '窗口' : '设备'}已就绪，等待 ${settleSec} 秒稳定后连接...`,
                  );
                  await waitWithStopCheck(settleSec * 1000, targetId, runId);
                }
                // 连接成功后再等待，避免”连接前固定等待”导致时序不稳定
                shouldDelayAfterAdbConnected = true;
              } else {
                log.warn(`实例 ${targetInstance.name}: 等待${isWindowType ? '窗口' : '设备'}超时`);
                addLog(targetId, {
                  type: 'warning',
                  message: isWindowType
                    ? t('action.windowWaitTimeout')
                    : t('action.deviceWaitTimeout'),
                });
              }
            }
          } catch (err) {
            if ((err instanceof Error ? err.message : String(err)) === PRE_ACTION_CANCELLED_ERROR) {
              throw err;
            }
            log.error(`实例 ${targetInstance.name}: 前置动作执行失败:`, err);
            addLog(targetId, {
              type: 'error',
              message: t('action.preActionFailed', { error: String(err) }),
            });
          }
        }

        // 前置程序重启了应用，旧连接已失效，重置连接状态以强制重新连接
        if (needsReconnect && isTargetConnected) {
          log.info(`实例 ${targetInstance.name}: 前置程序已重启应用，重置连接状态以重新连接`);
          setInstanceConnectionStatus(targetId, 'Disconnected');
        }

        // 查询后端真实连接状态，纠正前端可能过时的缓存
        if (isTargetConnected && !needsReconnect) {
          const backendState = await obsycService.getInstanceState(targetId);
          if (!backendState || backendState.connectionStatus !== 'Connected') {
            log.warn(
              `实例 ${targetInstance.name}: 后端${backendState ? '连接已断开' : '实例不存在'}，但前端缓存为已连接，强制重新连接`,
            );
            setInstanceConnectionStatus(targetId, 'Disconnected');
            isTargetConnected = false;
          }
        }

        // 如果未连接（或需要重连），尝试自动连接
        if (!isTargetConnected || needsReconnect) {
          const controllerType = controller?.type;

          await ensureObsycInitialized();
          await obsycService.createInstance(targetId).catch((err) => {
            log.warn('创建实例失败（可能已存在）:', err);
          });
          setInstanceConnectionStatus(targetId, 'Connecting');
          markedConnecting = true;

          let config: ControllerConfig | null = null;
          let deviceName = '';
          let targetType: 'device' | 'window' = 'device';

          if (canUseSavedDevice && savedDevice && controllerType) {
            // 有保存的设备配置，地址优先匹配，兼容旧配置按名称匹配
            log.info(`实例 ${targetInstance.name}: 自动连接已保存的设备...`);
            onPhaseChange?.('searching');

            if (controllerType === 'Adb' && savedDevice.adbDeviceName) {
              const devices = await obsycService.findAdbDevices();
              const matchedDevice = findMatchingAdbDevice(devices, savedDevice);
              if (!matchedDevice) {
                return failStart(
                  t('taskList.autoConnect.deviceNotFound', { name: savedDevice.adbDeviceName }),
                );
              }
              config = {
                type: 'Adb',
                adb_path: matchedDevice.adb_path,
                address: matchedDevice.address,
                screencap_methods: matchedDevice.screencap_methods,
                input_methods: matchedDevice.input_methods,
                config: matchedDevice.config,
                display_short_side: controller.display_short_side,
              };
              deviceName = matchedDevice.name || matchedDevice.address;
              targetType = 'device';
            } else if (isDesktopWindowControllerType(controllerType) && savedDevice.windowName) {
              const { classRegex, titleRegex } = getDesktopWindowFilters(controller);
              const windows = await obsycService.findWin32Windows(classRegex, titleRegex);
              const matchedWindow =
                windows.find((w) => w.window_name === savedDevice.windowName) ??
                (windows.length === 1 ? windows[0] : undefined);
              if (!matchedWindow) {
                return failStart(
                  t('taskList.autoConnect.windowNotFound', { name: savedDevice.windowName }),
                );
              }
              const { hdrCaptureMode, hdrBrightness } = useAppStore.getState();
              config = buildDesktopWindowControllerConfig(controller, matchedWindow.handle, {
                mode: hdrCaptureMode,
                brightness: hdrBrightness,
              });
              deviceName = matchedWindow.window_name || matchedWindow.class_name;
              targetType = 'window';
            } else if (controllerType === 'WlRoots' && savedDevice.wlrSocketPath) {
              const sockets = await obsycService.findWlrootsSockets();
              if (!sockets.includes(savedDevice.wlrSocketPath)) {
                return failStart(
                  t('taskList.autoConnect.deviceNotFound', { name: savedDevice.wlrSocketPath }),
                );
              }
              config = {
                type: 'WlRoots',
                wlr_socket_path: savedDevice.wlrSocketPath,
                use_win32_vk_code: controller.wlroots?.use_win32_vk_code ?? false,
              };
              deviceName = savedDevice.wlrSocketPath;
              targetType = 'device';
            } else if (controllerType === 'PlayCover' && savedDevice.playcoverAddress) {
              config = {
                type: 'PlayCover',
                address: savedDevice.playcoverAddress,
                display_short_side: controller.display_short_side,
              };
              deviceName = savedDevice.playcoverAddress;
              targetType = 'device';
            } else if (controllerType === 'Linux') {
              const found = await discoverLinuxControllerConfig(controller, savedDevice, {
                portal: t('controller.portal'),
                linux: t('controller.linux'),
              });
              if (!found) {
                return failStart(t('taskList.autoConnect.noDeviceFound'));
              }
              config = found.config;
              deviceName = found.deviceName;
              targetType = 'device';
            }
          } else if (controllerType) {
            // 没有保存的设备配置，自动搜索并连接第一个结果
            log.info(`实例 ${targetInstance.name}: 自动搜索设备并连接...`);
            onPhaseChange?.('searching');

            if (controllerType === 'Adb') {
              const devices = await obsycService.findAdbDevices();
              if (devices.length === 0) {
                return failStart(t('taskList.autoConnect.noDeviceFound'));
              }
              const firstDevice = devices[0];
              log.info(`实例 ${targetInstance.name}: 自动选择设备: ${firstDevice.name}`);
              // 没有保存过设备，给出首次自动匹配提示
              addLog(targetId, {
                type: 'info',
                message: t('taskList.autoConnect.autoSelectedDevice', {
                  name: firstDevice.name || firstDevice.address,
                }),
              });
              config = {
                type: 'Adb',
                adb_path: firstDevice.adb_path,
                address: firstDevice.address,
                screencap_methods: firstDevice.screencap_methods,
                input_methods: firstDevice.input_methods,
                config: firstDevice.config,
                display_short_side: controller.display_short_side,
              };
              deviceName = firstDevice.name || firstDevice.address;
              targetType = 'device';
            } else if (isDesktopWindowControllerType(controllerType)) {
              const { classRegex, titleRegex } = getDesktopWindowFilters(controller);
              const windows = await obsycService.findWin32Windows(classRegex, titleRegex);
              if (windows.length === 0) {
                return failStart(t('taskList.autoConnect.noWindowFound'));
              }
              const firstWindow = windows[0];
              log.info(`实例 ${targetInstance.name}: 自动选择窗口: ${firstWindow.window_name}`);
              // 没有保存过设备，给出首次自动匹配提示
              addLog(targetId, {
                type: 'info',
                message: t('taskList.autoConnect.autoSelectedWindow', {
                  name: firstWindow.window_name || firstWindow.class_name,
                }),
              });
              const { hdrCaptureMode, hdrBrightness } = useAppStore.getState();
              config = buildDesktopWindowControllerConfig(controller, firstWindow.handle, {
                mode: hdrCaptureMode,
                brightness: hdrBrightness,
              });
              deviceName = firstWindow.window_name || firstWindow.class_name;
              targetType = 'window';
            } else if (controllerType === 'WlRoots') {
              const sockets = await obsycService.findWlrootsSockets();
              if (sockets.length === 0) {
                return failStart(t('taskList.autoConnect.noDeviceFound'));
              }
              const firstSocket = sockets[0];
              log.info(`实例 ${targetInstance.name}: 自动选择 WlRoots socket: ${firstSocket}`);
              addLog(targetId, {
                type: 'info',
                message: t('taskList.autoConnect.autoSelectedDevice', {
                  name: firstSocket,
                }),
              });
              config = {
                type: 'WlRoots',
                wlr_socket_path: firstSocket,
                use_win32_vk_code: controller.wlroots?.use_win32_vk_code ?? false,
              };
              deviceName = firstSocket;
              targetType = 'device';
            } else if (controllerType === 'PlayCover') {
              // PlayCover 没有搜索功能，无法自动连接
              return failStart(t('taskList.autoConnect.needConfig'));
            } else if (controllerType === 'Linux') {
              const found = await discoverLinuxControllerConfig(controller, undefined, {
                portal: t('controller.portal'),
                linux: t('controller.linux'),
              });
              if (!found) {
                return failStart(t('taskList.autoConnect.noDeviceFound'));
              }
              config = found.config;
              deviceName = found.deviceName;
              targetType = 'device';
              log.info(`实例 ${targetInstance.name}: 自动选择 Linux 设备: ${found.deviceName}`);
              addLog(targetId, {
                type: 'info',
                message: t('taskList.autoConnect.autoSelectedDevice', {
                  name: found.deviceName,
                }),
              });
            }
          }

          if (!config) {
            return failStart(t('taskList.autoConnect.needConfig'));
          }

          onPhaseChange?.('connecting');

          const maxRetries = 3;
          let connectResult = false;

          for (let retry = 0; retry < maxRetries && !connectResult; retry++) {
            if (retry > 0) {
              throwIfPreActionStopped(targetId, runId);
              log.info(`实例 ${targetInstance.name}: 连接失败，第 ${retry} 次重试...`);
              addLog(targetId, {
                type: 'info',
                message: t('taskList.autoConnect.retryConnect', { attempt: retry }),
              });
              await waitWithStopCheck(2000, targetId, runId);
            }

            // 提前注册回调收集器，await 完成后再发起连接，避免竞态
            const collectedCallbacks: Array<{ message: string; details: { ctrl_id?: number } }> =
              [];
            const unsubscribe = await obsycService.onCallback((message, details) => {
              if (
                message === 'Controller.Action.Succeeded' ||
                message === 'Controller.Action.Failed'
              ) {
                collectedCallbacks.push({ message, details });
              }
            });

            let ctrlId: number;
            try {
              ctrlId = await obsycService.connectController(targetId, config, runId);
            } catch (err) {
              unsubscribe();
              throw err;
            }

            // 注册 ctrl_id 与设备名/类型的映射
            registerCtrlIdName(targetId, ctrlId, deviceName, targetType);

            // 等待连接完成（同时监听 obsyc-callback 和 state-changed 两条路径）
            connectResult = await new Promise<boolean>((resolve) => {
              let resolved = false;

              const handleSuccess = () => {
                if (resolved) return;
                resolved = true;
                clearTimeout(timeout);
                unsubscribe();
                unlistenCb?.();
                unlistenState?.();
                setInstanceConnectionStatus(targetId, 'Connected');
                void syncDisplayProfile(targetId);
                resolve(true);
              };

              const handleFailure = () => {
                if (resolved) return;
                resolved = true;
                clearTimeout(timeout);
                unsubscribe();
                unlistenCb?.();
                unlistenState?.();
                resolve(false);
              };

              const timeout = setTimeout(() => {
                if (!resolved) {
                  log.warn(`实例 ${targetInstance.name}: 连接超时`);
                  handleFailure();
                }
              }, 30000);

              // 路径 1：继续监听新的 obsyc-callback（Controller.Action.Succeeded/Failed）
              let unlistenCb: (() => void) | undefined;
              // 路径 2：监听 state-changed（兜底：后端已广播 connected 但 Action.Succeeded 可能因竞态丢失）
              // Tauri 桌面端走 app.emit() → listen()，WebSocket 端走 wsService
              let unlistenState: (() => void) | undefined;

              // 检查已收集的回调（注册监听器在 connectController 之前已完成）
              const match = collectedCallbacks.find((cb) => cb.details.ctrl_id === ctrlId);
              if (match) {
                if (match.message === 'Controller.Action.Succeeded') {
                  handleSuccess();
                } else {
                  handleFailure();
                }
                return;
              }

              obsycService
                .onCallback((message, details) => {
                  if (resolved) return;
                  if (details.ctrl_id !== ctrlId) return;
                  if (message === 'Controller.Action.Succeeded') {
                    handleSuccess();
                  } else if (message === 'Controller.Action.Failed') {
                    handleFailure();
                  }
                })
                .then((cb) => {
                  if (!resolved) {
                    unlistenCb = cb;
                  } else {
                    cb();
                  }
                })
                .catch((err) => {
                  log.error(`实例 ${targetInstance.name}: 注册 obsyc-callback 监听失败:`, err);
                  handleFailure();
                });
              const handleStateChanged = (instanceId: string, kind: string) => {
                if (resolved) return;
                if (instanceId === targetId && kind === 'connected') {
                  log.info(`实例 ${targetInstance.name}: 通过 state-changed 兜底判定连接成功`);
                  handleSuccess();
                }
              };

              if (isTauri()) {
                import('@tauri-apps/api/event')
                  .then(({ listen }) =>
                    listen<{ instance_id: string; kind: string }>('state-changed', (event) =>
                      handleStateChanged(event.payload.instance_id, event.payload.kind),
                    ),
                  )
                  .then((dispose) => {
                    if (resolved) dispose();
                    else unlistenState = dispose;
                  })
                  .catch((err) => {
                    log.warn('注册 state-changed 监听失败:', err);
                  });
              } else {
                unlistenState = onStateChanged(handleStateChanged);
              }
            });
          }

          if (!connectResult) {
            return failStart(t('taskList.autoConnect.connectFailed'));
          }

          if (shouldDelayAfterAdbConnected) {
            const delaySec = useAppStore.getState().preActionConnectDelaySec ?? 5;
            if (delaySec > 0) {
              log.info(`实例 ${targetInstance.name}: 连接成功，等待 ${delaySec} 秒后继续...`);
              addLog(targetId, {
                type: 'info',
                message: t('action.preActionConnectDelay', { seconds: delaySec }),
              });
              await waitWithStopCheck(delaySec * 1000, targetId, runId);
            }
          }
        }
        return undefined;
      };

      try {
        releaseExploration = await reserveDailyWindow();
        runId = await obsycService.beginManual(targetId, options?.desktopStartup);
        // 在写入本地运行态与前置控制态前立即登记保护，防止切回前台时已在途的旧空闲快照
        // 随后返回并误覆写 isRunning 或触发 onRuntimeSnapshotSynced 静默取消本次启动。
        beginTaskStart(targetId);
        endRenewal = obsycService.keepPreparationAlive(targetId, runId);
        updateInstance(targetId, {
          activeRunId: runId, activeRunStartedAt: Date.now(), isRunning: true, runFrameSize: undefined,
        });
        await beginPreActionControl(targetId, runId);
        // 在后端登记占用，桌面端空闲断开会跳过正在开始任务的实例（包括 WebUI 发起的）
        releaseWindowHold = await obsycService.holdWindow(targetId).catch((err) => {
          log.warn(`实例 ${targetInstance.name}: 登记窗口占用失败:`, err);
          return undefined;
        });
        if (useSavedPlan) {
          await ensureObsycInitialized();
          await flushSaveConfigAsync();
          throwIfPreActionStopped(targetId, runId);
          onPhaseChange?.('searching');
          setInstanceConnectionStatus(targetId, 'Connecting');
          markedConnecting = true;
          await obsycService.prepareSaved(targetId, runId, configRevision(), compatibleTasks.map(task => task.id));
          throwIfPreActionStopped(targetId, runId);
          setInstanceConnectionStatus(targetId, 'Connected');
        } else {
          const failure = await connectInteractive(runId);
          if (failure) return failure;
        }

        // 查询后端真实状态，纠正前端可能过时的缓存
        const backendState = await obsycService.getInstanceState(targetId);
        if (backendState && !backendState.resourceLoaded && instanceResourceLoaded[targetId]) {
          log.warn(
            `实例 ${targetInstance.name}: 后端资源未加载，但前端缓存为已加载，重置缓存并强制重载`,
          );
          setInstanceResourceLoaded(targetId, false);
        }
        const isResourceReallyLoaded = backendState
          ? backendState.resourceLoaded
          : (instanceResourceLoaded[targetId] ?? false);

        // 若后端存在上次部分加载失败且未确认释放的资源，禁止直接启动任务
        if (isResourceDirty(targetId)) {
          return failStart(t('taskList.autoConnect.resourceFailed'));
        }

        // 如果资源未加载，尝试自动加载
        if (!isResourceReallyLoaded && resource) {
          log.info(`实例 ${targetInstance.name}: 加载资源...`);
          onPhaseChange?.('loading_resource');

          // 计算完整的资源路径（包括 controller.attach_resource_path）
          const resourcePaths = computeResourcePaths(resource, controller, basePath);

          const resIds = await obsycService.loadResource(targetId, resourcePaths, runId);

          // 注册 res_id 与资源名的映射
          const resDisplayName = resolveI18nText(resource.label, translations) || resource.name;
          registerResBatch(resIds);
          resIds.forEach((resId) => {
            registerResIdName(resId, resDisplayName);
          });

          // 与手动切包共用同一成功条件（路径非空、返回 ID 数与路径数相等、所有回调成功）与清理流程
          const loadOutcome = await verifyAndFinalizeResourceLoad({
            instanceId: targetId,
            requestedPathCount: resourcePaths.length,
            resIds,
            waitForResult: (resId) => waitForResResult(resId, 60000),
            destroyResource: (id) => obsycService.destroyResource(id, runId),
          });
          setInstanceResourceLoaded(targetId, loadOutcome.ok);

          if (!loadOutcome.ok) {
            return failStart(t('taskList.autoConnect.resourceFailed'));
          }
        }

        onPhaseChange?.('idle');

        // 构建可运行任务列表（排除无法找到定义的任务）
        // 提交失败的任务不会返回 ID，只有整批成功时才能按下标匹配。
        interface RunnableTask {
          taskName: string;
          selectedTask: (typeof compatibleTasks)[0];
          taskDef: NonNullable<ReturnType<typeof getMxuSpecialTask>>['taskDef'] | TaskItem;
          specialTask: ReturnType<typeof getMxuSpecialTask>;
        }
        const runnableTasks: RunnableTask[] = [];
        const orderedTasks = [
          ...compatibleTasks.filter(
            (task) =>
              !isStartGameTaskName(task.taskName) &&
              getPretaskItem(projectInterface, task.taskName)?.entry,
          ),
          ...compatibleTasks.filter(
            (task) =>
              isStartGameTaskName(task.taskName) ||
              !getPretaskItem(projectInterface, task.taskName)?.entry,
          ),
        ];
        for (const selectedTask of orderedTasks) {
          const pretask = getPretaskItem(projectInterface, selectedTask.taskName);
          // A launch prerequisite continues with its game pipeline after connecting.
          if (isPretaskName(selectedTask.taskName) && !pretask?.entry) continue;
          const specialTask = getMxuSpecialTask(selectedTask.taskName);
          const taskDef =
            specialTask?.taskDef ||
            (pretask ? buildPretaskDef(pretask) : undefined) ||
            projectInterface?.task.find((t) => t.name === selectedTask.taskName);
          if (!taskDef) {
            log.warn(`跳过任务 ${selectedTask.taskName}: 未找到任务定义`);
            continue;
          }
          runnableTasks.push({
            taskName: selectedTask.taskName,
            selectedTask,
            taskDef,
            specialTask,
          });
        }

        if (runnableTasks.length === 0) {
          return failStart(t('taskList.autoConnect.noRunnableTasks'));
        }

        log.info(`实例 ${targetInstance.name}: 开始执行任务, 数量: ${runnableTasks.length}`);

        // 每个自动流开始时识别一次画面比例并写入设置；下面的 pipeline override
        // 会读取更新后的设置，Agent 侧只读取不再反复回写配置。
        let runFrameSize: string | undefined;
        await syncDisplayProfile(targetId, (size) => { runFrameSize = size; });
        const hasMidQueueStartGame = runnableTasks
          .slice(1)
          .some((item) => isStartGameTaskName(item.taskName));
        if (useSavedPlan || hasMidQueueStartGame) await flushSaveConfigAsync();

        const taskNames = new Map<string, string>();
        const taskConfigs: TaskConfig[] = runnableTasks.map(
          ({ selectedTask, taskDef, specialTask }) => {
            const taskDisplayName =
              selectedTask.customName ||
              (specialTask && taskDef.label
                ? t(taskDef.label)
                : resolveI18nText(taskDef.label, translations)) ||
              selectedTask.taskName;
            taskNames.set(selectedTask.id, taskDisplayName);
            registerEntryTaskName(taskDef.entry, taskDisplayName);

            return {
              entry: taskDef.entry,
              pipeline_override: useSavedPlan ? '[]' : generateTaskPipelineOverride(
                selectedTask,
                projectInterface,
                currentControllerName,
                currentResourceName,
                useAppStore.getState().globalOptionValues,
              ),
              selected_task_id: selectedTask.id,
              task_name: taskDef.name,
              options: buildTaskOptionSummary(
                selectedTask,
                taskDef.option,
                specialTask?.optionDefs ?? projectInterface?.option,
              ),
            };
          },
        );

        // 准备 Agent 配置（支持单个或多个 Agent）
        const agentConfigs = normalizeAgentConfigs(projectInterface?.agent);

        // PI v2.5.0: 构建 Agent 子进程环境变量
        const piEnvs = agentConfigs?.length
          ? buildPiEnvVars({
              projectInterface,
              controllerName,
              resourceName,
              translations,
              language,
              obsycVersion,
            })
          : undefined;

        beginTaskStart(targetId);
        updateInstance(targetId, { isRunning: true, runFrameSize });
        setInstanceTaskStatus(targetId, 'Running');
        setShowAddTaskPanel(false);

        // 任务可能在 startTasks 返回前就瞬时结束，先启动全局回调缓存再提交。
        await startGlobalCallbackListener();

        const startedTaskIds = await obsycService.startTasks(
          targetId,
          taskConfigs,
          agentConfigs,
          basePath,
          tcpCompatMode,
          piEnvs,
          {
            name: currentControllerName,
            type: projectInterface?.controller.find((c) => c.name === currentControllerName)?.type,
          },
          collectPasswordPlaintextsFromRunnableTasks(
            runnableTasks,
            useAppStore.getState().globalOptionValues,
            projectInterface?.option ?? {},
          ),
          runId,
          useSavedPlan ? configRevision() : undefined,
        );
        preparation = 'submitted';

        await registerSubmittedTaskNames(targetId, startedTaskIds, taskNames);

        log.info(`实例 ${targetInstance.name}: 任务已提交, task_ids:`, startedTaskIds);

        // 开始任务时折叠所有任务
        collapseAllTasks(targetId, false);

        return 'started';
      } catch (err) {
        log.error(`实例 ${targetInstance.name}: 任务启动异常:`, err);

        const errMsg = err instanceof Error ? err.message : String(err);
        const cancelled =
          errMsg === PRE_ACTION_CANCELLED_ERROR || errMsg.includes(PRE_ACTION_CANCELLED_ERROR);
        if (cancelled && preparation !== 'submitted') preparation = 'preparationCancelled';
        if (!cancelled) {
          const localizedErrMsg = errMsg
            .replace(
              ' [[hint:spawn_file_not_found]]',
              ` ${t('taskList.autoConnect.agentSpawnHintFileNotFound')}`,
            )
            .replace(
              ' [[hint:spawn_app_control]]',
              ` ${t('taskList.autoConnect.agentSpawnHintAppControl')}`,
            );
          addLog(targetId, {
            type: 'error',
            message: `${t('taskList.autoConnect.startFailed')}: ${localizedErrMsg}`,
          });

        }
        const failedAgentConfigs = normalizeAgentConfigs(projectInterface?.agent);
        if (failedAgentConfigs && failedAgentConfigs.length > 0) {
          if (!cancelled) {
            for (let i = 0; i < failedAgentConfigs.length; i++) {
              const agentCfg = failedAgentConfigs[i];
              const args = agentCfg.child_args?.join(' ') ?? '';
              const cmd = args ? `${agentCfg.child_exec} ${args}` : agentCfg.child_exec;
              addLog(targetId, {
                type: 'warning',
                message: t('taskList.autoConnect.agentStartParams', {
                  index: i + 1,
                  cmd,
                  cwd: basePath,
                }),
              });
            }
          }
        }

        if (runId && useAppStore.getState().instances.find(i => i.id === targetId)?.activeRunId === runId) {
          setInstanceTaskStatus(targetId, cancelled ? null : 'Failed');
          useAppStore.getState().setInstanceCurrentTaskId(targetId, null);
          clearScheduleExecution(targetId);
        }
        if (!runId) {
          // 例如界面本地误判为空闲，但后端 beginManual 返回已有任务在运行；立即拉取最新快照对齐 UI。
          void refreshBackendStates(true);
        }
        if (cancelled) {
          lastStartCancelledRef.current = true;
          setIsStopping(false);
        }

        return cancelled ? 'cancelled' : 'failed';
      } finally {
        endRenewal?.();
        if (runId) {
          await endPreActionControl(targetId, runId);
          if (preparation !== 'submitted') {
            await obsycService.stopTask(targetId, runId, preparation).catch(error => log.warn('取消准备失败', error));
            void reconcileStartError(targetId, preparation === 'preparationCancelled');
          }
        }
        releaseExploration?.();
        void releaseWindowHold?.().catch((err) => {
          log.warn(`实例 ${targetInstance.name}: 释放窗口占用失败:`, err);
        });
        // 自动连接没有成功（失败、取消或出错）时撤回「正在连接」
        if (
          markedConnecting &&
          useAppStore.getState().instanceConnectionStatus[targetId] === 'Connecting'
        ) {
          setInstanceConnectionStatus(targetId, 'Disconnected');
        }
      }
    },
    [
      projectInterface,
      basePath,
      selectedController,
      selectedResource,
      instanceConnectionStatus,
      instanceResourceLoaded,
      setInstanceConnectionStatus,
      setInstanceResourceLoaded,
      updateInstance,
      setInstanceTaskStatus,
      clearScheduleExecution,
      setShowAddTaskPanel,
      addLog,
      t,
      beginPreActionControl,
      endPreActionControl,
      clearStalePreActionControl,
      throwIfPreActionStopped,
      waitWithStopCheck,
    ],
  );

  return {
    startTasksForInstance,
    preActionControlledInstanceId,
    preActionControlledInstanceIdRef,
    preActionStopRequestedRef,
  };
}
