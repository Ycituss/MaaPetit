import { useState, useEffect, useRef, useMemo } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { isBackgroundModeEnabled, isTaskBackgroundAllowed, isTaskCompatible, isTaskSelectedForRun, isTaskAvailable } from '@/tasks';
import { obsycService } from '@/services/obsycService';
import { refreshBackendStates } from '@/services/taskRuntimeSync';
import clsx from 'clsx';
import { loggers } from '@/utils/logger';
import { PermissionModal } from './PermissionModal';
import { PreflightDialog } from '@/features/tasks/PreflightDialog';
import { preflightIssues, type PreflightIssue } from '@/services/preflight';
import { MinimapToolbarButtons } from '@/components/MinimapToolbarButtons';
import { stopInstanceTasks } from '@/services/taskStopService';
import { runRemoteStartFlow } from '@/services/remoteStartFlow';
import {
  taskStartService,
  type TaskStartRequestOutcome,
  type AutoConnectPhase,
} from '@/services/taskStartService';
import { useStarVisitStore } from '@/services/starVisitService';
import { StartStopButton } from './StartStopButton';
import { TaskListButtons } from './TaskListButtons';
import { useToolbarHotkeys } from './useToolbarHotkeys';
import { useToolbarSchedule } from './useToolbarSchedule';
import { useToolbarTaskStart } from './useToolbarTaskStart';

const log = loggers.task;

interface ToolbarProps {
  showAddPanel: boolean;
  onToggleAddPanel: () => void;
  className?: string;
  /** Optional portal destination for rendering the bar while keeping one persistent host mounted. */
  portalTarget?: HTMLElement | null;
  /** When true and portalTarget is null, hides the bar while keeping services, hotkeys and modals live. */
  headless?: boolean;
  /** Desktop redesigned layout hides collapse-all (options live in the right detail pane). */
  hideCollapseAll?: boolean;
  /** Desktop Artideck 64px page-header action cluster (Schedule + Start/Stop only). */
  desktopHeaderMode?: boolean;
}

export function Toolbar({
  showAddPanel,
  onToggleAddPanel,
  className,
  portalTarget,
  headless = false,
  hideCollapseAll = false,
  desktopHeaderMode = false,
}: ToolbarProps) {
  const { t } = useTranslation();
  const {
    instance,
    otherInstanceRunning,
    selectAllTasks,
    collapseAllTasks,
    projectInterface,
    selectedController,
    selectedResource,
    // 定时执行状态
    scheduleExecutions,
    devMode,
    globalOptionValues,
  } = useAppStore(
    useShallow((state) => ({
      // 直接派生当前实例（而非渲染时调用 getActiveInstance），保证实例切换或内容变化时重新渲染
      instance: state.instances.find((i) => i.id === state.activeInstanceId) || null,
      // 单流运行互斥（第八章规格 #6）：任一其他自动流运行中时，空闲流禁用「开始任务」
      otherInstanceRunning: state.instances.some(
        (i) => i.id !== state.activeInstanceId && i.isRunning,
      ),
      selectAllTasks: state.selectAllTasks,
      collapseAllTasks: state.collapseAllTasks,
      projectInterface: state.projectInterface,
      selectedController: state.selectedController,
      selectedResource: state.selectedResource,
      scheduleExecutions: state.scheduleExecutions,
      devMode: state.devMode,
      globalOptionValues: state.globalOptionValues,
    })),
  );

  const isStarVisitRunning = useStarVisitStore((s) => s.phase !== 'idle');

  const [isStarting, setIsStarting] = useState(false);
  const [isStopping, setIsStopping] = useState(false);

  // 自动连接状态
  const [autoConnectPhase, setAutoConnectPhase] = useState<AutoConnectPhase>('idle');
  const [autoConnectError, setAutoConnectError] = useState<string | null>(null);

  // 权限提示弹窗状态
  const [showPermissionModal, setShowPermissionModal] = useState(false);
  const [preflight, setPreflight] = useState<PreflightIssue[] | null>(null);
  const [isRestartingAsAdmin, setIsRestartingAsAdmin] = useState(false);
  const startingRef = useRef(false);

  const tasks = (instance?.selectedTasks || []).filter((task) =>
    isTaskAvailable(projectInterface?.task.find((def) => def.name === task.taskName), devMode),
  );
  const anyExpanded = tasks.some((t) => t.expanded);

  const instanceId = instance?.id || '';
  // 检查是否有保存的设备和资源配置（用于权限检查等）
  const currentControllerName =
    selectedController[instanceId] ||
    instance?.controllerName ||
    projectInterface?.controller[0]?.name;
  const currentResourceName =
    selectedResource[instanceId] || instance?.resourceName || projectInterface?.resource[0]?.name;
  const currentController = projectInterface?.controller.find(
    (c) => c.name === currentControllerName,
  );

  const {
    startTasksForInstance,
    preActionControlledInstanceId,
    preActionControlledInstanceIdRef,
    preActionStopRequestedRef,
  } = useToolbarTaskStart(currentControllerName, currentResourceName, setIsStopping);
  const isPreActionControlledInstance =
    Boolean(instanceId) && preActionControlledInstanceId === instanceId;
  const isStartStopRunning = Boolean(instance?.isRunning) || isPreActionControlledInstance;

  // 全选状态仅考虑兼容当前控制器/资源及运行模式的任务
  const isBackgroundMode = isBackgroundModeEnabled(globalOptionValues, projectInterface);
  const allEnabled = useMemo(() => {
    if (tasks.length === 0) return false;
    const compatibleTasks = tasks.filter((t) => {
      const taskDef = projectInterface?.task.find((td) => td.name === t.taskName);
      return (
        isTaskCompatible(taskDef, currentControllerName, currentResourceName) &&
        isTaskBackgroundAllowed(t.taskName, isBackgroundMode)
      );
    });
    return compatibleTasks.length > 0 && compatibleTasks.every((t) => t.enabled);
  }, [tasks, projectInterface, currentControllerName, currentResourceName, isBackgroundMode]);

  // 只要有启用的任务就可以运行（连接和资源加载会在 startTasksForInstance 中自动处理）
  const canRun = tasks.some(isTaskSelectedForRun);

  const handleSelectAll = () => {
    if (!instance) return;
    selectAllTasks(instance.id, !allEnabled);
  };

  const handleCollapseAll = () => {
    if (!instance) return;
    collapseAllTasks(instance.id, !anyExpanded);
  };

  useEffect(() => {
    taskStartService.setHandler((instance, options) => startTasksForInstance(instance, options));
    return () => taskStartService.setHandler(null);
  }, [startTasksForInstance]);

  // 远程启动与手动「开始」按钮共用 preflight 和权限检查，但不弹出对话框。
  useEffect(() => {
    taskStartService.setRequestHandler(async (targetInstance, options): Promise<TaskStartRequestOutcome> => {
      if (startingRef.current) return { status: 'failed', reason: 'busy' };
      startingRef.current = true;
      try {
        return await runRemoteStartFlow({
          requestId: options?.requestId,
          preflight: async () => {
            try {
              return await preflightIssues(targetInstance);
            } catch (err) {
              log.error('命令启动前置检查异常:', err);
              throw err;
            }
          },
          permissionRequired: async () => {
            const controllerName =
              targetInstance.controllerName || projectInterface?.controller[0]?.name;
            const controller = projectInterface?.controller.find((c) => c.name === controllerName);
            return (
              Boolean(controller?.permission_required) &&
              !(await obsycService.isElevated().catch(() => false))
            );
          },
          claim: async (requestId) =>
            await invoke<boolean>('qq_start_claim', { requestId }).catch(() => false),
          start: async () => {
            setIsStarting(true);
            setAutoConnectError(null);
            try {
              const current = useAppStore.getState().instances.find((item) => item.id === targetInstance.id);
              if (options?.desktopStartup && !current) return 'cancelled';
              // A desktop launch has already been filtered and checked against the host's queue.
              const target = options?.desktopStartup ? targetInstance : (current ?? targetInstance);
              return await startTasksForInstance(target, {
                desktopStartup: options?.desktopStartup,
                onPhaseChange: setAutoConnectPhase,
              });
            } catch (err) {
              log.error('命令启动任务异常:', err);
              setAutoConnectError(err instanceof Error ? err.message : String(err));
              setAutoConnectPhase('idle');
              return 'failed';
            } finally {
              setIsStarting(false);
            }
          },
        });
      } finally {
        startingRef.current = false;
      }
    });
    return () => taskStartService.setRequestHandler(null);
  }, [projectInterface, startTasksForInstance]);

  /**
   * 检查当前控制器是否需要管理员权限
   * @returns 如果需要权限且当前不是管理员返回 true
   */
  const checkPermissionRequired = async (): Promise<boolean> => {
    // 检查当前控制器是否设置了 permission_required
    if (!currentController?.permission_required) {
      return false;
    }

    // 检查当前进程是否已经是管理员
    const isElevated = await obsycService.isElevated();
    if (isElevated) {
      log.info('当前已是管理员权限');
      return false;
    }

    log.info('控制器需要管理员权限，但当前不是管理员');
    return true;
  };

  /**
   * 处理以管理员身份重启
   */
  const handleRestartAsAdmin = async () => {
    setIsRestartingAsAdmin(true);
    try {
      await obsycService.restartAsAdmin();
      // 成功的话进程会退出，不会执行到这里
    } catch (err) {
      log.error('以管理员身份重启失败:', err);
      setIsRestartingAsAdmin(false);
    }
  };

  /**
   * 停止任务的统一流程：复用公共 stop helper，保持各入口行为一致
   * handleStartStop 和 handleStopTasks 共用此逻辑以保持行为一致。
   */
  const performStop = async (targetInstanceId: string): Promise<boolean> => {
    if (isStopping) return false;
    setIsStopping(true);
    try {
      if (preActionControlledInstanceIdRef.current === targetInstanceId) {
        preActionStopRequestedRef.current = true;
      }
      return await stopInstanceTasks(targetInstanceId);
    } finally {
      setIsStopping(false);
      void refreshBackendStates(true);
    }
  };

  const handleStartStop = async (skipPreflight = false) => {
    if (!instance) return;

    if (isStartStopRunning) {
      // 停止任务
      try {
        await performStop(instance.id);
      } catch (err) {
        log.error('停止任务失败:', err);
      }
    } else {
      // 启动任务
      if (!canRun) {
        log.warn('无法运行任务：没有启用的任务');
        return;
      }

      // isStarting 是 state，disabled 要等重新渲染才生效，挡不住同一 tick 内的连点
      if (startingRef.current) return;
      startingRef.current = true;

      try {
        // 手动启动时先做一次运行前检查；定时和快捷键启动不弹窗
        if (!skipPreflight) {
          const issues = await preflightIssues(instance);
          if (issues.length) {
            setPreflight(issues);
            return;
          }
        }

        // 检查是否需要管理员权限
        const needsElevation = await checkPermissionRequired();
        if (needsElevation) {
          setShowPermissionModal(true);
          return;
        }

        setIsStarting(true);
        setAutoConnectError(null);

        try {
          // 调用统一入口启动任务，传入进度回调以更新 UI 状态
          const latestInstance =
            useAppStore.getState().instances.find((item) => item.id === instance.id) ?? instance;
          const outcome = await startTasksForInstance(latestInstance, {
            onPhaseChange: setAutoConnectPhase,
          });

          if (outcome === 'failed') {
            throw new Error(t('taskList.autoConnect.startFailed'));
          }
        } catch (err) {
          log.error('任务启动异常:', err);
          setAutoConnectError(err instanceof Error ? err.message : String(err));
          setAutoConnectPhase('idle');
        } finally {
          setIsStarting(false);
        }
      } catch (err) {
        log.error('启动前检查异常:', err);
      } finally {
        startingRef.current = false;
      }
    }
  };

  useToolbarHotkeys({
    instance,
    isStopping,
    preActionControlledInstanceIdRef,
    startTasksForInstance,
    setAutoConnectPhase,
    performStop,
  });

  const { isMobile, scheduleControl, scheduleDialogs } = useToolbarSchedule(
    instance,
    instance ? scheduleExecutions[instance.id] : null,
    desktopHeaderMode,
  );

  // canRun 只检查是否有启用的任务；运行中时按钮用于停止，不应禁用
  const otherInstanceBusy =
    otherInstanceRunning ||
    isStarVisitRunning ||
    (preActionControlledInstanceId !== null && preActionControlledInstanceId !== instance?.id);
  const isDisabled =
    (tasks.length === 0 || !canRun || otherInstanceBusy) && !isStartStopRunning;

  const startStopButton = (
    <StartStopButton
      isStarting={isStarting}
      isStopping={isStopping}
      isStartStopRunning={isStartStopRunning}
      isDisabled={isDisabled}
      otherInstanceBusy={otherInstanceBusy}
      autoConnectPhase={autoConnectPhase}
      autoConnectError={autoConnectError}
      desktopHeaderMode={desktopHeaderMode}
      handleStartStop={handleStartStop}
    />
  );

  const barContent = desktopHeaderMode ? (
    <div className={clsx('inline-flex items-center gap-1.5 md:gap-2 shrink-0', className)}>
      {isMobile && <MinimapToolbarButtons placement="header" />}
      {scheduleControl}
      {startStopButton}
    </div>
  ) : (
    <div
      className={clsx(
        '@container flex items-center justify-between gap-2 px-3 py-2 bg-bg-elevated border-t border-border',
        className,
      )}
    >
      {/* 左侧工具按钮 */}
      <TaskListButtons
        empty={tasks.length === 0}
        allEnabled={allEnabled}
        anyExpanded={anyExpanded}
        hideCollapseAll={hideCollapseAll}
        showAddPanel={showAddPanel}
        handleSelectAll={handleSelectAll}
        handleCollapseAll={handleCollapseAll}
        onToggleAddPanel={onToggleAddPanel}
      />

      {/* 右侧执行按钮组 */}
      <div className="flex items-center gap-1.5 relative shrink-0">
        <MinimapToolbarButtons />
        {/* 定时执行按钮和状态气泡 */}
        {scheduleControl}

        {/* 开始/停止按钮 */}
        {startStopButton}
      </div>
    </div>
  );

  const modals = (
    <>
      {scheduleDialogs}

      {/* 运行前检查 */}
      {preflight && (
        <PreflightDialog
          issues={preflight}
          onCancel={() => setPreflight(null)}
          onContinue={() => {
            for (const issue of preflight) {
              if (issue.once) useAppStore.getState().acknowledgePreflight(issue.id);
            }
            setPreflight(null);
            void handleStartStop(true);
          }}
        />
      )}

      {/* 权限提示弹窗 */}
      <PermissionModal
        isOpen={showPermissionModal}
        isRestarting={isRestartingAsAdmin}
        onCancel={() => setShowPermissionModal(false)}
        onRestart={handleRestartAsAdmin}
      />
    </>
  );

  return (
    <>
      {portalTarget ? createPortal(barContent, portalTarget) : headless ? null : barContent}
      {modals}
    </>
  );
}
