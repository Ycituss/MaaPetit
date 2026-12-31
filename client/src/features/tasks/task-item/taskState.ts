import { type TaskRunStatus } from '@/stores/appStore';
import { isStartGameTaskName } from '@/tasks';

/**
 * 运行中只有「未参与本轮（idle）」或「已入当前分段原生队列（存在 obsycTaskId）且非 start_game」的 pending 任务可热编辑。
 * 后续分段尚未提交到 OBSYC（ContinuationPlan 已在宿主冻结）以及 start_game 在运行中均应只读。
 */
export function canEditTaskOptions(params: {
  isInstanceRunning: boolean;
  taskRunStatus: TaskRunStatus;
  taskName: string;
  hasNativeTaskId: boolean;
}): boolean {
  const { isInstanceRunning, taskRunStatus, taskName, hasNativeTaskId } = params;
  if (!isInstanceRunning || taskRunStatus === 'idle') return true;
  if (taskRunStatus === 'pending') {
    return hasNativeTaskId && !isStartGameTaskName(taskName);
  }
  return false;
}

// 状态指示器颜色
export function getStatusIndicatorClass(taskRunStatus: TaskRunStatus): string {
  switch (taskRunStatus) {
    case 'pending':
      return 'bg-text-muted';
    case 'running':
      return 'bg-accent task-running-indicator';
    case 'succeeded':
      return 'bg-success';
    case 'failed':
      return 'bg-error';
    default:
      return 'bg-transparent';
  }
}
