import { FloatingScroll } from '@/components/ui/FloatingScroll';
import { DisclosureChevron } from '@/components/ui/Disclosure';
import { FailureFeedbackButton } from '@/features/tasks/FailureFeedbackButton';
import { RedeemCodesPanel } from '@/features/tasks/RedeemCodesPanel';
import { useState, useMemo, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, Play, ChevronsDown, BookOpen, ExternalLink, Trash2 } from 'lucide-react';
import { useIsMobile } from '@/hooks/useIsMobile';
import { useAppStore, type TaskRunStatus } from '@/stores/appStore';
import {
  isBackgroundModeEnabled,
  isControllerAllowed,
  isResourceAllowed,
  isTaskBackgroundAllowed,
  isMxuSpecialTask,
  getMxuSpecialTask,
  isPretaskName,
  getPretaskItem,
  buildPretaskDef,
} from '@/tasks';
import { useShallow } from 'zustand/react/shallow';
import { useResolvedContent } from '@/services/contentResolver';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { taskStartService } from '@/services/taskStartService';
import type { SelectedTask } from '@/types/interface';
import { getInterfaceLangKey } from '@/i18n';
import { getTaskDocsPath, openDocsPage } from '@/utils/docsLinks';
import clsx from 'clsx';
import { canEditTaskOptions } from './taskState';
import { TaskMedallion } from './TaskMedallion';
import { DescriptionContent } from './DescriptionContent';
import { OptionListRenderer } from './OptionListRenderer';
import { BeachcombingTaskSummary } from '@/components/items/BeachcombingSummary';

/**
 * 桌面端右侧内联任务详情面板（与 TaskItem 共用 OptionListRenderer / DescriptionContent，
 * 而 pending 热更新监听仍稳定留在 TaskItem 行内，切换焦点不影响下发）。
 */
export function TaskDetailPanel({
  instanceId,
  task,
  runElapsedSec = 0,
  runProgress = null,
}: {
  instanceId: string;
  task: SelectedTask | null;
  runElapsedSec?: number;
  runProgress?: { currentIndex: number; completed: number; total: number } | null;
}) {
  const { t } = useTranslation();
  const isMobile = useIsMobile();
  const [descOpen, setDescOpen] = useState(false);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const {
    projectInterface,
    resolveI18nText,
    language,
    instanceTaskRunStatus,
    instances,
    hasNativeTaskId,
    basePath,
    interfaceTranslations,
    globalOptionValues,
    instanceLogs,
    removeTaskFromInstance,
    confirmBeforeDelete,
  } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      resolveI18nText: state.resolveI18nText,
      language: state.language,
      instanceTaskRunStatus: state.instanceTaskRunStatus,
      instances: state.instances,
      hasNativeTaskId: task
        ? Object.values(state.obsycTaskIdMapping[instanceId] ?? {}).includes(task.id)
        : false,
      basePath: state.basePath,
      interfaceTranslations: state.interfaceTranslations,
      globalOptionValues: state.globalOptionValues,
      instanceLogs: state.instanceLogs,
      removeTaskFromInstance: state.removeTaskFromInstance,
      confirmBeforeDelete: state.confirmBeforeDelete,
    })),
  );

  // Reset inline description disclosure when switching focused task
  useEffect(() => {
    setDescOpen(false);
  }, [task?.id]);

  const langKey = getInterfaceLangKey(language);
  const translations = interfaceTranslations[langKey];
  const instance = instances.find((i) => i.id === instanceId);
  const isInstanceRunning = instance?.isRunning || false;
  const taskRunStatus: TaskRunStatus = task
    ? instanceTaskRunStatus[instanceId]?.[task.id] || 'idle'
    : 'idle';

  const isMxuTask = task ? isMxuSpecialTask(task.taskName) : false;
  const isPretask = task ? isPretaskName(task.taskName) : false;
  const mxuSpecialTask = task && isMxuTask ? getMxuSpecialTask(task.taskName) : null;
  const pretaskItem =
    task && isPretask ? getPretaskItem(projectInterface, task.taskName) : undefined;
  const taskDef = !task
    ? undefined
    : isMxuTask
      ? mxuSpecialTask?.taskDef
      : isPretask
        ? pretaskItem
          ? buildPretaskDef(pretaskItem)
          : undefined
        : projectInterface?.task.find((item) => item.name === task.taskName);

  const rawDescription = isMxuTask
    ? taskDef?.description
      ? t(taskDef.description)
      : undefined
    : taskDef?.description;
  const resolvedDescription = useResolvedContent(rawDescription, basePath, translations);
  const plainDescription = useMemo(() => {
    if (!resolvedDescription.html) return '';
    return resolvedDescription.html
      .replace(/<[^>]+>/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }, [resolvedDescription.html]);
  const latestLogMessage = useMemo(() => {
    const logs = instanceLogs[instanceId] || [];
    for (let i = logs.length - 1; i >= 0; i--) {
      const msg = logs[i]?.message?.trim();
      if (msg) return msg;
    }
    return '';
  }, [instanceLogs, instanceId]);

  if (!task) {
    return (
      <div className="flex-1 min-h-0 flex flex-col items-center justify-center px-8 text-center text-text-muted">
        <p className="text-sm">{t('redesign.task.selectHint')}</p>
      </div>
    );
  }

  const currentControllerName = instance?.controllerName || projectInterface?.controller[0]?.name;
  const currentResourceName = instance?.resourceName || projectInterface?.resource[0]?.name;
  const isControllerIncompatible = !isControllerAllowed(taskDef, currentControllerName, 'allow');
  const isResourceIncompatible = !isResourceAllowed(taskDef, currentResourceName, 'allow');
  const isBackgroundMode = isBackgroundModeEnabled(globalOptionValues, projectInterface);
  const isBackgroundIncompatible = !isTaskBackgroundAllowed(task.taskName, isBackgroundMode);
  const isIncompatible =
    isControllerIncompatible || isResourceIncompatible || isBackgroundIncompatible;

  const incompatibleReasons: string[] = [];
  if (isControllerIncompatible) incompatibleReasons.push(t('taskItem.incompatibleController'));
  if (isResourceIncompatible) incompatibleReasons.push(t('taskItem.incompatibleResource'));
  if (isBackgroundIncompatible) incompatibleReasons.push(t('taskRuntime.foregroundOnly'));

  const originalLabel = isMxuTask
    ? t(taskDef?.label || task.taskName)
    : resolveI18nText(taskDef?.label, langKey) || task.taskName;
  const displayName = task.customName || originalLabel;
  const taskDocsPath = getTaskDocsPath(task.taskName);
  const disclosureLabel = descOpen ? t('taskItem.collapseDescription') : t('taskItem.expandDescription');
  const hasOptions = Boolean(taskDef?.option && taskDef.option.length > 0);
  const hasDescription = Boolean(rawDescription);
  const canEditOptions = canEditTaskOptions({
    isInstanceRunning,
    taskRunStatus,
    taskName: task.taskName,
    hasNativeTaskId,
  });
  const elapsedLabel = `${String(Math.floor(runElapsedSec / 60)).padStart(2, '0')}:${String(runElapsedSec % 60).padStart(2, '0')}`;
  const isDetailRunBlocked =
    isInstanceRunning ||
    isIncompatible ||
    instances.some((i) => i.id !== instanceId && i.isRunning);

  return (
    <FloatingScroll className="mp-pane-scroll px-3 py-4 md:px-5 md:py-5 lg:px-8 lg:py-6 @container">
      <div className="mp-flow-content w-full flex flex-col gap-4 md:gap-5">
        {isMobile && (
          <div className="grid grid-cols-[1fr_1fr_auto] gap-1.5 p-1.5 rounded-panel border border-border bg-bg-panel/70">
            <button
              type="button"
              disabled={isDetailRunBlocked}
              onClick={() => instance && void taskStartService.start(instance, { singleTaskId: task.id })}
              className="h-8 px-2.5 rounded-sm border border-border-strong bg-bg-elevated text-xs font-semibold text-text-primary inline-flex items-center justify-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed hover:bg-bg-hover transition-colors"
            >
              <Play className="w-3.5 h-3.5 text-accent shrink-0" />
              <span className="truncate">{t('contextMenu.runSingleTask')}</span>
            </button>
            <button
              type="button"
              disabled={isDetailRunBlocked}
              onClick={() => instance && void taskStartService.start(instance, { startFromTaskId: task.id })}
              className="h-8 px-2.5 rounded-sm border border-border-strong bg-bg-elevated text-xs font-semibold text-text-primary inline-flex items-center justify-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed hover:bg-bg-hover transition-colors"
            >
              <ChevronsDown className="w-3.5 h-3.5 text-accent shrink-0" />
              <span className="truncate">{t('contextMenu.runFromHere')}</span>
            </button>
            <button
              type="button"
              disabled={isInstanceRunning}
              onClick={() => {
                if (!confirmBeforeDelete) {
                  removeTaskFromInstance(instanceId, task.id);
                  return;
                }
                setShowDeleteConfirm(true);
              }}
              aria-label={t('taskItem.remove')}
              data-mp-tooltip={t('taskItem.remove')}
              className="w-8 h-8 rounded-sm border border-error/30 bg-bg-elevated text-error inline-flex items-center justify-center disabled:opacity-45 disabled:cursor-not-allowed hover:bg-error/10 transition-colors"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
        {/* Artideck 02a / 02b flat task header with 42px medallion + collapsible description */}
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3.5 min-w-0 flex-1">
            <TaskMedallion taskName={task.taskName} size="lg" />
            <div className="min-w-0">
              <div className={clsx('flex items-center gap-2 min-w-0', taskRunStatus === 'failed' && 'flex-wrap')}>
                <h2 className="text-title font-semibold leading-6 tracking-[-0.01em] text-text-primary truncate">
                  {displayName}
                </h2>
                {taskRunStatus !== 'idle' && (
                  <span
                    className={clsx(
                      'mp-pill shrink-0',
                      taskRunStatus === 'running'
                        ? 'mp-pill-accent'
                        : taskRunStatus === 'succeeded'
                          ? 'mp-pill-ok'
                          : taskRunStatus === 'failed'
                            ? 'mp-pill-danger'
                            : 'mp-pill-neutral',
                    )}
                  >
                    {t(`taskItem.status.${taskRunStatus}`)}
                  </span>
                )}
                {taskRunStatus === 'failed' && (
                  <FailureFeedbackButton
                    instanceId={instanceId}
                    source={{ selectedTaskId: task.id, taskName: task.taskName }}
                  />
                )}
              </div>
              {(!canEditOptions || !descOpen) && (
                <p className="text-reading text-text-secondary truncate mt-0.5 max-w-[64ch]">
                  {!canEditOptions
                    ? t('taskItem.readonlyWhileRunning')
                    : plainDescription ||
                      (task.customName
                        ? originalLabel
                        : hasOptions
                          ? t('taskItem.options', '任务参数')
                          : t('redesign.task.noOptions'))}
                </p>
              )}
              {hasDescription && descOpen && (
                <div className="mt-0.5 text-reading">
                  <DescriptionContent
                    html={resolvedDescription.html}
                    loading={resolvedDescription.loading}
                    type={resolvedDescription.type}
                    loaded={resolvedDescription.loaded}
                    error={resolvedDescription.error}
                  />
                </div>
              )}
            </div>
          </div>

          <div className="shrink-0 flex h-[var(--mp-medallion-lg-size)] items-center gap-1">
            <button
              type="button"
              data-testid="task-detail-docs-link"
              onClick={() => void openDocsPage(taskDocsPath, language)}
              data-mp-tooltip={t('docs.openTutorialHint', '在文档中心查看对应教程')}
              className="inline-flex items-center gap-1 text-reading font-medium text-text-secondary hover:text-text-primary h-8 px-2 rounded-sm hover:bg-bg-hover transition-colors"
            >
              <BookOpen className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>{t('docs.tutorial', '教程')}</span>
              <ExternalLink className="w-3 h-3 opacity-70 shrink-0" aria-hidden="true" />
            </button>
            {hasDescription && (
              <button
                type="button"
                onClick={() => setDescOpen((prev) => !prev)}
                aria-expanded={descOpen}
                aria-label={disclosureLabel}
                data-mp-tooltip={disclosureLabel}
                className="mp-ghost-icon"
              >
                <DisclosureChevron expanded={descOpen} />
              </button>
            )}
          </div>
        </div>

        {/* Direction B live execution progress banner */}
        {isInstanceRunning && runProgress && (
          isMobile ? (
            <div className="rounded-panel border border-[var(--mp-selected-border)] bg-[var(--mp-accent-soft)] px-3.5 py-2.5 min-w-0">
              <div className="text-caption font-semibold text-accent">{t('taskItem.currentStep')}</div>
              <div role="status" className="text-reading font-semibold text-text-primary truncate mt-0.5">
                {latestLogMessage ||
                  (taskRunStatus !== 'idle' ? t(`taskItem.status.${taskRunStatus}`) : displayName)}
              </div>
            </div>
          ) : (
            <div className="rounded-panel border border-[var(--mp-selected-border)] bg-[var(--mp-accent-soft)] px-4 py-3 flex flex-wrap items-center justify-between gap-4">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-caption font-semibold text-accent">
                  <span className="size-2 rounded-full bg-accent task-running-indicator shrink-0" aria-hidden="true" />
                  <span>{t('taskItem.currentStep')}</span>
                </div>
                <div role="status" className="text-reading font-semibold text-text-primary truncate mt-0.5">
                  {latestLogMessage ||
                    (taskRunStatus !== 'idle' ? t(`taskItem.status.${taskRunStatus}`) : displayName)}
                </div>
              </div>
              <div className="flex items-center gap-5 shrink-0">
                <div className="min-w-[116px]">
                  <div className="flex items-center justify-between gap-2 text-caption text-text-secondary tabular-nums">
                    <span>{t('taskItem.queueProgress')}</span>
                    <span className="font-semibold text-text-primary">
                      {t('taskItem.queueProgressValue', { current: runProgress.currentIndex, total: runProgress.total })}
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-bg-elevated/80">
                    <div
                      className="h-full rounded-full bg-accent transition-[width] duration-200"
                      style={{
                        width: `${Math.max(4, Math.min(100, Math.round((runProgress.completed / Math.max(1, runProgress.total)) * 100)))}%`,
                      }}
                    />
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-caption text-text-secondary">{t('taskItem.elapsedDuration')}</div>
                  <div className="text-heading font-semibold font-mono text-text-primary tabular-nums">
                    {elapsedLabel}
                  </div>
                </div>
              </div>
            </div>
          )
        )}

        {isIncompatible && (
          <div className="flex items-center gap-2 px-3 py-2 rounded-md bg-warning/10 border border-warning/30 text-warning text-xs">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{incompatibleReasons.join(', ')}</span>
          </div>
        )}

        {task.taskName === 'beachcombing' && <BeachcombingTaskSummary />}

        {/* Chapter 8 Mode 1: Zero-indent elevated white option card (.mp-card) */}
        {hasOptions ? (
          <div
            className={clsx(
              'mp-card px-4 py-2 [&_select]:max-w-full [&_input]:max-w-full',
              !canEditOptions && 'opacity-75',
            )}
          >
            <OptionListRenderer
              instanceId={instanceId}
              taskId={task.id}
              optionKeys={taskDef?.option || []}
              optionValues={task.optionValues}
              disabled={!canEditOptions || isIncompatible}
              currentControllerName={currentControllerName}
              currentResourceName={currentResourceName}
            />
          </div>
        ) : (
          !hasDescription && (
            <div className="rounded-md border border-border bg-bg-elevated px-4 py-5 text-center space-y-1">
              <p className="text-reading font-semibold text-text-primary">
                {t('taskItem.noExtraParams', { name: displayName })}
              </p>
              <p className="text-xs text-text-muted">{t('redesign.task.noOptions')}</p>
            </div>
          )
        )}

        {task.taskName === 'redeem_codes' && (
          <RedeemCodesPanel
            customCodesText={
              task.optionValues?.Redeem_Codes?.type === 'input'
                ? String(task.optionValues.Redeem_Codes.values?.codes ?? '')
                : ''
            }
            disabled={!canEditOptions || isIncompatible}
          />
        )}
      </div>
      <ConfirmDialog
        open={showDeleteConfirm}
        title={t('taskItem.removeConfirmTitle')}
        message={t('taskItem.removeConfirmMessage')}
        cancelText={t('common.cancel')}
        confirmText={t('common.delete')}
        destructive
        onCancel={() => setShowDeleteConfirm(false)}
        onConfirm={() => {
          setShowDeleteConfirm(false);
          removeTaskFromInstance(instanceId, task.id);
        }}
      />
    </FloatingScroll>
  );
}
