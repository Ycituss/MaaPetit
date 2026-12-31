import {
  useAccountStateStore,
  periodCompleted,
  periodTaskLabel,
  crownTargetStars,
  crownProgress,
} from '@/stores/accountStateStore';
import { useRedeemCodesStore } from '@/stores/redeemCodesStore';
import { maskUidInText } from '@/utils/uid';
import { useState, useCallback, useMemo, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { Play, CircleDot } from 'lucide-react';
import { useIsMobile } from '@/hooks/useIsMobile';
import { useAppStore, type TaskRunStatus } from '@/stores/appStore';
import {
  isBackgroundModeEnabled,
  isControllerAllowed,
  isResourceAllowed,
  isTaskBackgroundAllowed,
  generateTaskPipelineOverride,
  validateInstanceInputOptions,
  movementStepsSummary,
  isMxuSpecialTask,
  getMxuSpecialTask,
  findMxuOptionByKey,
  isPretaskName,
  getPretaskItem,
  buildPretaskDef,
  isStartGameTaskName,
  isPasswordInput,
} from '@/tasks';
import { useShallow } from 'zustand/react/shallow';
import { obsycService } from '@/services/obsycService';
import { useResolvedContent } from '@/services/contentResolver';
import { cookingOptionKind, cookingOptionSummary, nestedCookingSummaries } from '@/records/cookingOption';
import { useContextMenu } from '@/components/ui/ContextMenu';
import { buildListItemMenuItems } from '@/features/tasks/listItemShared';
import { getTaskCheckboxState } from '@/components/ui/TriStateCheckbox';
import { taskStartService } from '@/services/taskStartService';
import type { MenuItem } from '@/components/ui/ContextMenu';
import type { SelectedTask, CaseItem } from '@/types/interface';
import { getInterfaceLangKey } from '@/i18n';
import { loggers } from '@/utils/logger';
import { isSealedSecretValue } from '@/utils/lockedSecrets';
import { canEditTaskOptions } from './taskState';

export interface TaskItemProps {
  instanceId: string;
  task: SelectedTask;
  /** Desktop split workspace: clicking row focuses the right-side TaskDetailPanel instead of inline accordion. */
  desktopMode?: boolean;
  isSelected?: boolean;
  onSelect?: () => void;
}


export function useTaskRow({
  instanceId,
  task,
  desktopMode = false,
  onSelect,
}: TaskItemProps) {
  const account = useAccountStateStore((s) => s.data);
  const accountError = useAccountStateStore((s) => s.error);
  const crownTarget = crownTargetStars(task.optionValues);
  const { t } = useTranslation();
  const server = useAppStore(state => state.gameServer);
  const completedPeriod = periodCompleted(account, task.taskName, crownTarget, server);
  const progress = task.taskName === 'crown' ? crownProgress(account, server) : null;
  const crownStatus = completedPeriod
    ? t('taskItem.crownCompleted')
    : task.enabled || task.runOnce
      ? progress && progress.stars >= crownTarget
        ? t('taskItem.crownClaimable')
        : t('taskItem.crownPending')
      : t('taskItem.crownDisabled');
  const periodLabel = progress
    ? t('taskItem.crownSummary', { stars: progress.stars, total: progress.total, status: crownStatus })
    : periodTaskLabel(task.taskName, completedPeriod, Boolean(task.enabled || task.runOnce));
  const isRedeemTask = task.taskName === 'redeem_codes';
  const redeemData = useRedeemCodesStore((s) => (isRedeemTask ? s.data : null));
  const redeemInitialized = useRedeemCodesStore((s) => s.initialized);
  const fetchRedeemState = useRedeemCodesStore((s) => s.fetchState);
  useEffect(() => {
    if (isRedeemTask && !redeemInitialized) {
      void fetchRedeemState({ silent: true });
    }
  }, [isRedeemTask, redeemInitialized, fetchRedeemState]);
  const redeemSummary = isRedeemTask ? redeemData?.summary : null;
  const redeemCustomCodesText = useMemo(() => {
    if (!isRedeemTask) return '';
    const opt = task.optionValues?.Redeem_Codes;
    return opt?.type === 'input' ? String(opt.values?.codes ?? '') : '';
  }, [isRedeemTask, task.optionValues]);
  const redeemBadge = useMemo(() => {
    if (!isRedeemTask || !redeemSummary || redeemSummary.activeTotal === 0) return null;
    const selectedAcc = redeemData?.accounts.find((a) => a.key === redeemData.selected_key);
    const accName =
      !selectedAcc || selectedAcc.key === 'default'
        ? t('redeemCodes.defaultAccount')
        : maskUidInText(selectedAcc.label);
    const done = redeemSummary.redeemed + redeemSummary.invalid;
    const tooltip = t('redeemCodes.taskBadgeTooltip', {
      account: accName,
      done,
      total: redeemSummary.activeTotal,
    });
    if (redeemSummary.available > 0) {
      return {
        label: t('redeemCodes.pendingBadge', { count: redeemSummary.available }),
        pending: true,
        tooltip,
      };
    }
    return {
      label: t('redeemCodes.allDoneBadge'),
      pending: false,
      tooltip,
    };
  }, [isRedeemTask, redeemSummary, redeemData, t]);
  const [isEditing, setIsEditing] = useState(false);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [editName, setEditName] = useState('');

  const {
    projectInterface,
    toggleTaskEnabled,
    setTaskRunOnce,
    toggleTaskExpanded,
    removeTaskFromInstance,
    confirmBeforeDelete,
    renameTask,
    duplicateTask,
    moveTaskUp,
    moveTaskDown,
    moveTaskToTop,
    moveTaskToBottom,
    resolveI18nText,
    language,
    getActiveInstance,
    showOptionPreview,
    instanceTaskRunStatus,
    instances,
    findObsycTaskIdBySelectedTaskId,
    hasNativeTaskId,
    basePath,
    interfaceTranslations,
    animatingTaskIds,
    removeAnimatingTaskId,
    globalOptionValues,
  } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      toggleTaskEnabled: state.toggleTaskEnabled,
      setTaskRunOnce: state.setTaskRunOnce,
      toggleTaskExpanded: state.toggleTaskExpanded,
      removeTaskFromInstance: state.removeTaskFromInstance,
      confirmBeforeDelete: state.confirmBeforeDelete,
      renameTask: state.renameTask,
      duplicateTask: state.duplicateTask,
      moveTaskUp: state.moveTaskUp,
      moveTaskDown: state.moveTaskDown,
      moveTaskToTop: state.moveTaskToTop,
      moveTaskToBottom: state.moveTaskToBottom,
      resolveI18nText: state.resolveI18nText,
      language: state.language,
      getActiveInstance: state.getActiveInstance,
      showOptionPreview: state.showOptionPreview,
      instanceTaskRunStatus: state.instanceTaskRunStatus,
      instances: state.instances,
      findObsycTaskIdBySelectedTaskId: state.findObsycTaskIdBySelectedTaskId,
      hasNativeTaskId: Object.values(state.obsycTaskIdMapping[instanceId] ?? {}).includes(task.id),
      basePath: state.basePath,
      interfaceTranslations: state.interfaceTranslations,
      animatingTaskIds: state.animatingTaskIds,
      removeAnimatingTaskId: state.removeAnimatingTaskId,
      globalOptionValues: state.globalOptionValues,
    })),
  );

  // 获取任务运行状态
  const taskRunStatus: TaskRunStatus = instanceTaskRunStatus[instanceId]?.[task.id] || 'idle';

  // 获取实例运行状态（含单流互斥）
  const instance = instances.find((i) => i.id === instanceId);
  const isInstanceRunning = instance?.isRunning || false;
  const isOtherInstanceRunning = instances.some((i) => i.id !== instanceId && i.isRunning);

  // 获取任务定义 - 支持 MXU 内置特殊任务与 pretask 前置任务
  const isMxuTask = isMxuSpecialTask(task.taskName);
  const isPretask = isPretaskName(task.taskName);
  const mxuSpecialTask = isMxuTask ? getMxuSpecialTask(task.taskName) : null;
  const pretaskItem = isPretask ? getPretaskItem(projectInterface, task.taskName) : undefined;
  const taskDef = isMxuTask
    ? mxuSpecialTask?.taskDef
    : isPretask
      ? pretaskItem
        ? buildPretaskDef(pretaskItem)
        : undefined
      : projectInterface?.task.find((t) => t.name === task.taskName);

  // 检查任务是否与当前控制器/资源兼容
  // 未选择时，使用第一个控制器/资源作为默认值判断兼容性
  const currentControllerName = instance?.controllerName || projectInterface?.controller[0]?.name;
  const currentResourceName = instance?.resourceName || projectInterface?.resource[0]?.name;
  const langKey = getInterfaceLangKey(language);

  const isControllerIncompatible = useMemo(
    () => !isControllerAllowed(taskDef, currentControllerName, 'allow'),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [taskDef?.controller, currentControllerName],
  );

  const isResourceIncompatible = useMemo(
    () => !isResourceAllowed(taskDef, currentResourceName, 'allow'),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [taskDef?.resource, currentResourceName],
  );

  const isBackgroundMode = isBackgroundModeEnabled(globalOptionValues, projectInterface);
  const isBackgroundIncompatible = !isTaskBackgroundAllowed(task.taskName, isBackgroundMode);

  const isIncompatible =
    isControllerIncompatible || isResourceIncompatible || isBackgroundIncompatible;
  const isRunBlocked = isInstanceRunning || isOtherInstanceRunning || isIncompatible;

  // 生成不兼容提示信息
  const incompatibleReason = useMemo(() => {
    if (!isIncompatible) return '';
    const reasons: string[] = [];
    if (isControllerIncompatible) {
      reasons.push(t('taskItem.incompatibleController'));
    }
    if (isResourceIncompatible) {
      reasons.push(t('taskItem.incompatibleResource'));
    }
    if (isBackgroundIncompatible) {
      reasons.push(t('taskRuntime.foregroundOnly'));
    }
    return reasons.join(', ');
  }, [
    isIncompatible,
    isControllerIncompatible,
    isResourceIncompatible,
    isBackgroundIncompatible,
    t,
  ]);

  // 生成不兼容详情提示（用于 Tooltip hover 显示）
  const supportedControllerHint = useMemo(() => {
    const hints: string[] = [];
    if (isControllerIncompatible && taskDef?.controller && taskDef.controller.length > 0) {
      const labels = taskDef.controller.map((name) => {
        const ctrl = projectInterface?.controller.find((c) => c.name === name);
        return ctrl ? resolveI18nText(ctrl.label, langKey) || ctrl.name : name;
      });
      hints.push(t('taskItem.supportedControllers', { controllers: labels.join(', ') }));
    }
    if (isBackgroundIncompatible) {
      hints.push(t('taskRuntime.foregroundOnlyDetailHint'));
    }
    return hints.join('；');
  }, [
    isControllerIncompatible,
    isBackgroundIncompatible,
    taskDef?.controller,
    projectInterface?.controller,
    resolveI18nText,
    langKey,
    t,
  ]);

  // 紧凑模式：实例运行时，未参与运行的任务显示为紧凑样式
  const isCompact = isInstanceRunning && !task.enabled && !task.runOnce && taskRunStatus === 'idle';

  // 判断是否可以编辑选项：运行中仅 idle 或已提交到当前原生分段且非 start_game 的 pending 任务可编辑
  const canEditOptions = canEditTaskOptions({
    isInstanceRunning,
    taskRunStatus,
    taskName: task.taskName,
    hasNativeTaskId,
  });

  // 判断是否可以调整顺序/删除（实例运行时禁用）
  const canReorder = !isInstanceRunning;
  const canDelete = !isInstanceRunning;

  // 用于追踪选项值变化的 ref（避免首次渲染时触发）
  const prevOptionValuesRef = useRef<string | null>(null);

  // 入场动画状态
  const isAnimating = animatingTaskIds.includes(task.id);
  const animationElementRef = useRef<HTMLDivElement | null>(null);

  // 当选项值变化且任务状态为 pending 时，调用 overridePipeline 更新任务配置
  useEffect(() => {
    const currentOptionValues = JSON.stringify(task.optionValues);

    // 首次渲染时只记录当前值，不触发 override
    if (prevOptionValuesRef.current === null) {
      prevOptionValuesRef.current = currentOptionValues;
      return;
    }

    // 如果选项值没有变化，不处理
    if (prevOptionValuesRef.current === currentOptionValues) {
      return;
    }

    // 更新 ref
    prevOptionValuesRef.current = currentOptionValues;

    // 只有 pending 且非 start_game 的任务才需要调用 overridePipeline
    if (taskRunStatus !== 'pending' || isStartGameTaskName(task.taskName)) {
      return;
    }

    // 获取对应的 obsycTaskId
    const obsycTaskId = findObsycTaskIdBySelectedTaskId(instanceId, task.id);
    if (obsycTaskId === null) {
      return;
    }

    const inputViolations = validateInstanceInputOptions(
      [task],
      projectInterface,
      currentControllerName,
      currentResourceName,
      useAppStore.getState().globalOptionValues,
    );
    if (inputViolations.length > 0) {
      loggers.task.warn('Skipped live pipeline override because input options are invalid:', inputViolations);
      return;
    }

    // 生成新的 pipeline override 并调用后端
    const pipelineOverride = generateTaskPipelineOverride(
      task,
      projectInterface,
      currentControllerName,
      currentResourceName,
      useAppStore.getState().globalOptionValues,
    );
    obsycService.overridePipeline(instanceId, obsycTaskId, pipelineOverride).catch((err) => {
      loggers.task.error('Failed to override pipeline:', err);
    });
  }, [
    task.optionValues,
    taskRunStatus,
    instanceId,
    task.id,
    projectInterface,
    currentControllerName,
    currentResourceName,
  ]);

  const isMobile = useIsMobile();
  const [mobileActionOpen, setMobileActionOpen] = useState(false);

  useEffect(() => {
    if (!isMobile && mobileActionOpen) {
      setMobileActionOpen(false);
    }
  }, [isMobile, mobileActionOpen]);
  const { state: menuState, show: showMenu, hide: hideMenu } = useContextMenu();

  // 获取翻译表
  const translations = interfaceTranslations[langKey];

  // 使用新的 Hook 解析任务描述（支持文件/URL/直接文本）
  const resolvedDescription = useResolvedContent(
    taskDef?.description ? resolveI18nText(taskDef.description, langKey) : undefined,
    basePath,
    translations,
  );

  const { attributes, listeners, setActivatorNodeRef, setNodeRef, transform, transition, isDragging } = useSortable({
    id: task.id,
    disabled: !canReorder,
  });

  // 禁止 X 方向位移，仅允许垂直拖动；同时忽略 dnd-kit 的缩放分量，
  // 避免拖拽中的半透明项在高度变化时把文本一起纵向拉伸。
  const constrainedTransform = transform
    ? {
        ...transform,
        x: 0,
        scaleX: 1,
        scaleY: 1,
      }
    : null;

  const style = {
    transform: CSS.Transform.toString(constrainedTransform),
    transition,
  };

  // 合并 sortable ref 和动画 ref
  const setRefs = useCallback(
    (node: HTMLDivElement | null) => {
      setNodeRef(node);
      animationElementRef.current = node;
    },
    [setNodeRef],
  );

  // 动画结束后移除动画状态
  useEffect(() => {
    if (!isAnimating || !animationElementRef.current) return;

    const element = animationElementRef.current;
    const handleAnimationEnd = () => {
      removeAnimatingTaskId(task.id);
    };

    element.addEventListener('animationend', handleAnimationEnd);
    return () => element.removeEventListener('animationend', handleAnimationEnd);
  }, [isAnimating, task.id, removeAnimatingTaskId]);

  // 对于 MXU 内置任务，使用 t() 翻译，否则使用 resolveI18nText
  const originalLabel = taskDef
    ? isMxuTask
      ? t(taskDef.label || taskDef.name)
      : resolveI18nText(taskDef.label, langKey) || taskDef.name
    : '';
  const displayName = task.customName || originalLabel;
  const hasOptions = !!taskDef?.option && taskDef.option.length > 0;
  // 判断是否有描述内容（包括正在加载的情况）
  const hasDescription = !!resolvedDescription.html || resolvedDescription.loading || !!resolvedDescription.error;
  // 任务说明直接展示在展开面板；选项说明仍通过各自的小问号展示。
  const canExpand = hasOptions || hasDescription;

  // 生成选项预览信息（最多显示3个）
  const optionPreviews = useMemo(() => {
    if (!hasOptions) return [];
    if (!projectInterface?.option && !isMxuTask) return [];

    const previews: {
      key: string;
      label: string;
      value: string;
      type: 'select' | 'checkbox' | 'switch' | 'input';
    }[] = [];

    for (const optionKey of taskDef.option || []) {
      // 优先从 projectInterface 查找，MXU 特殊任务从注册表查找
      const isMxuOption = optionKey.startsWith('__MXU_');
      const optionDef = isMxuOption
        ? findMxuOptionByKey(optionKey)
        : projectInterface?.option?.[optionKey];
      if (!optionDef) continue;

      // MXU 特殊任务的 label 是 i18n key，需要用 t() 翻译
      const optionLabel = isMxuOption
        ? t(optionDef.label || optionKey)
        : resolveI18nText(optionDef.label, langKey) || optionKey;
      const optionValue = task.optionValues[optionKey];

      if (optionDef.type === 'switch') {
        const isOn = optionValue?.type === 'switch' ? optionValue.value : false;
        previews.push({
          key: optionKey,
          label: optionLabel,
          value: isOn ? 'ON' : 'OFF',
          type: 'switch',
        });
      } else if (optionDef.type === 'input') {
        const inputValues = optionValue?.type === 'input' ? optionValue.values : {};
        // 获取第一个有值的输入项
        const firstInput = optionDef.inputs[0];
        if (firstInput) {
          const inputValue = inputValues[firstInput.name] || firstInput.default || '';
          if (cookingOptionKind(firstInput)) {
            // 自动做菜的清单 / 保留数量是 JSON，只显示概述；保留数量为空时不显示
            const summary = cookingOptionSummary(firstInput, inputValue, t);
            if (summary) previews.push({ key: optionKey, label: optionLabel, value: summary, type: 'input' });
          } else if (inputValue) {
            let previewValue = inputValue;
            if (firstInput.input_type === 'movement_steps') {
              const summary = movementStepsSummary(inputValue);
              previewValue = summary
                ? t('movementSteps.summary', summary)
                : t('taskRuntime.inputFormatError');
            }
            previews.push({
              key: optionKey,
              label: optionLabel,
              value:
                isPasswordInput(firstInput) || isSealedSecretValue(inputValue)
                  ? '••••'
                  : previewValue,
              type: 'input',
            });
          }
        }
      } else if (optionDef.type === 'checkbox') {
        const caseNames =
          optionValue?.type === 'checkbox' ? optionValue.caseNames : optionDef.default_case || [];
        previews.push({
          key: optionKey,
          label: optionLabel,
          value: `${caseNames.length}/${optionDef.cases.length}`,
          type: 'checkbox',
        });
      } else if (optionDef.type === 'select' || optionDef.type === undefined) {
        const caseName =
          optionValue?.type === 'select'
            ? optionValue.caseName
            : optionDef.default_case || optionDef.cases?.[0]?.name || '';
        const selectedCase =
          optionDef.cases?.find((c: CaseItem) => c.name === caseName) ||
          optionDef.cases?.find((c: CaseItem) => c.name === optionDef.default_case) ||
          optionDef.cases?.[0];
        const caseLabel = selectedCase
          ? isMxuOption
            ? t(selectedCase.label || selectedCase.name)
            : resolveI18nText(selectedCase.label, langKey) || selectedCase.name
          : caseName;
        // 选中的 case 带出自动做菜的菜谱清单 / 保留数量时，接上它们的概述（「按菜谱清单 · 3 道菜 · 保留 2 种」）
        const nestedSummaries = isMxuOption
          ? []
          : nestedCookingSummaries(selectedCase?.option ?? [], task.optionValues, projectInterface?.option, t);
        previews.push({
          key: optionKey,
          label: optionLabel,
          value: [caseLabel, ...nestedSummaries].join(' · '),
          type: 'select',
        });
      }
    }

    return previews;
  }, [
    account?.rotation,
    task.taskName,
    hasOptions,
    projectInterface?.option,
    taskDef?.option,
    task.optionValues,
    langKey,
    resolveI18nText,
    isMxuTask,
    t,
  ]);

  const checkboxState = getTaskCheckboxState(task.enabled, Boolean(task.runOnce));

  const handleCheckboxClick = () => {
    if (isInstanceRunning || isIncompatible) return;
    toggleTaskEnabled(instanceId, task.id);
  };

  const handleCheckboxContextMenu = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (isInstanceRunning || isIncompatible) return;

      const menuItems: MenuItem[] = [
        {
          id: 'run-once',
          label: t('contextMenu.runOnceTask'),
          icon: CircleDot,
          checked: Boolean(task.runOnce),
          onClick: () => setTaskRunOnce(instanceId, task.id, !task.runOnce),
        },
        {
          id: 'clear-run-once',
          label: t('contextMenu.clearRunOnceTask'),
          disabled: !task.runOnce,
          onClick: () => setTaskRunOnce(instanceId, task.id, false),
        },
      ];

      showMenu(e, menuItems);
    },
    [
      t,
      task.runOnce,
      instanceId,
      task.id,
      isInstanceRunning,
      isIncompatible,
      setTaskRunOnce,
      showMenu,
    ],
  );

  const handleRunFromHere = useCallback(async () => {
    if (!instance || isRunBlocked) return;
    await taskStartService.start(instance, { startFromTaskId: task.id });
  }, [instance, isRunBlocked, task.id]);

  const handleRunSingle = useCallback(async () => {
    if (!instance || isRunBlocked) return;
    await taskStartService.start(instance, { singleTaskId: task.id });
  }, [instance, isRunBlocked, task.id]);

  const handleNameClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (desktopMode) {
      onSelect?.();
      return;
    }
    if (isInstanceRunning || isIncompatible) return;
    toggleTaskEnabled(instanceId, task.id);
  };

  const handleSaveEdit = () => {
    renameTask(instanceId, task.id, editName.trim());
    setIsEditing(false);
  };

  const handleCancelEdit = () => {
    setIsEditing(false);
    setEditName('');
  };

  // 右键菜单处理
  const handleContextMenu = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();

      const instance = getActiveInstance();
      if (!instance) return;

      const tasks = instance.selectedTasks;
      const taskIndex = tasks.findIndex((t) => t.id === task.id);

      const menuItems: MenuItem[] = [
        {
          id: 'run-from-here',
          label: t('contextMenu.runFromHere'),
          icon: Play,
          disabled: isRunBlocked,
          onClick: () => void handleRunFromHere(),
        },
        {
          id: 'run-single',
          label: t('contextMenu.runSingleTask'),
          icon: Play,
          disabled: isRunBlocked,
          onClick: () => void handleRunSingle(),
        },
        { id: 'divider-run', label: '', divider: true },
        ...buildListItemMenuItems({
          labels: {
            duplicate: t('contextMenu.duplicateTask'),
            rename: t('contextMenu.renameTask'),
            enable: t('contextMenu.enableTask'),
            disable: t('contextMenu.disableTask'),
            expand: t('contextMenu.expandOptions'),
            collapse: t('contextMenu.collapseOptions'),
            moveUp: t('contextMenu.moveUp'),
            moveDown: t('contextMenu.moveDown'),
            moveToTop: t('contextMenu.moveToTop'),
            moveToBottom: t('contextMenu.moveToBottom'),
            delete: t('contextMenu.deleteTask'),
          },
          isEnabled: task.enabled,
          isExpanded: !!task.expanded,
          canExpand: desktopMode ? false : canExpand,
          isFirst: taskIndex === 0,
          isLast: taskIndex === tasks.length - 1,
          isLocked: isInstanceRunning,
          onDuplicate: () => duplicateTask(instanceId, task.id),
          onRename: () => {
            setEditName(task.customName || '');
            setIsEditing(true);
          },
          onToggle: () => {
            if (!isIncompatible) toggleTaskEnabled(instanceId, task.id);
          },
          onExpand: () => toggleTaskExpanded(instanceId, task.id),
          onMoveUp: () => moveTaskUp(instanceId, task.id),
          onMoveDown: () => moveTaskDown(instanceId, task.id),
          onMoveToTop: () => moveTaskToTop(instanceId, task.id),
          onMoveToBottom: () => moveTaskToBottom(instanceId, task.id),
          onDelete: () => {
            if (!confirmBeforeDelete) {
              removeTaskFromInstance(instanceId, task.id);
              return;
            }
            setShowDeleteConfirm(true);
          },
        }),
      ];

      showMenu(e, menuItems);
    },
    [
      t,
      task,
      instanceId,
      canExpand,
      desktopMode,
      getActiveInstance,
      duplicateTask,
      toggleTaskEnabled,
      toggleTaskExpanded,
      moveTaskUp,
      moveTaskDown,
      moveTaskToTop,
      moveTaskToBottom,
      removeTaskFromInstance,
      confirmBeforeDelete,
      showMenu,
      isInstanceRunning,
      isIncompatible,
      handleRunFromHere,
      handleRunSingle,
    ],
  );

  return {
    accountError,
    t,
    completedPeriod,
    periodLabel,
    isRedeemTask,
    redeemCustomCodesText,
    redeemBadge,
    isEditing,
    setIsEditing,
    showDeleteConfirm,
    setShowDeleteConfirm,
    editName,
    setEditName,
    setTaskRunOnce,
    toggleTaskExpanded,
    removeTaskFromInstance,
    confirmBeforeDelete,
    duplicateTask,
    showOptionPreview,
    taskRunStatus,
    isInstanceRunning,
    taskDef,
    currentControllerName,
    currentResourceName,
    isIncompatible,
    isRunBlocked,
    incompatibleReason,
    supportedControllerHint,
    isCompact,
    canEditOptions,
    canReorder,
    canDelete,
    isAnimating,
    isMobile,
    mobileActionOpen,
    setMobileActionOpen,
    menuState,
    hideMenu,
    resolvedDescription,
    attributes,
    listeners,
    setActivatorNodeRef,
    isDragging,
    style,
    setRefs,
    originalLabel,
    displayName,
    hasOptions,
    hasDescription,
    canExpand,
    optionPreviews,
    checkboxState,
    handleCheckboxClick,
    handleCheckboxContextMenu,
    handleRunFromHere,
    handleRunSingle,
    handleNameClick,
    handleSaveEdit,
    handleCancelEdit,
    handleContextMenu,
  };
}
