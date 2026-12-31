import { isBackgroundModeEnabled, isTaskBackgroundAllowed } from './backgroundMode';
import { isTaskCompatible } from './scope';
import type { SavedInstance } from '@/types/config';
import type { OptionValue, ProjectInterface } from '@/types/interface';
import { isPretaskName } from './pretasks';
import { isMxuSpecialTask } from './specialTasks';
import { isTaskAvailable } from './developerTasks';
import { isStartGameTaskName } from './startGameTask';

type Flow = Omit<SavedInstance, 'id' | 'name'>;
type Context = {
  projectInterface: ProjectInterface | null;
  globalOptionValues?: Record<string, OptionValue>;
  devMode: boolean;
};

function isHelper(name: string) {
  return (
    isPretaskName(name) ||
    isMxuSpecialTask(name) ||
    isStartGameTaskName(name) ||
    name === 'close_game'
  );
}

/** Keep the original object when no migration was necessary. Never auto-select pond fishing. */
export function migrateSpotFlow<T extends Flow>(flow: T, context: Context): T {
  const { projectInterface: pi, globalOptionValues, devMode } = context;
  if (pi?.name !== 'Obsyc' || pi.task.some((task) => task.name === 'fishing_spot')) return flow;
  if (!flow.tasks.some((task) => task.taskName === 'fishing_spot')) return flow;

  // 迁移早于常规导入的勾选恢复。最近关闭和分享导入也需要保留本次判断所用的勾选值。
  const selected = flow.controllerName
    ? pi.controller.find((c) => c.name === flow.controllerName)
    : pi.controller[0];
  const restored = flow.tasks.map((task) => {
    const enabled = selected && task.enabledByController?.[selected.name];
    return typeof enabled === 'boolean' && enabled !== task.enabled ? { ...task, enabled } : task;
  });
  const tasks = restored.filter((task) => task.taskName !== 'fishing_spot');
  if (!restored.some((task) => task.taskName === 'fishing_spot' && task.enabled)) return { ...flow, tasks };

  // Match the queue's active controller, resource, developer visibility and foreground requirements.
  const controller = selected ?? pi.controller[0];
  const resource = pi.resource.find((r) => r.name === flow.resourceName) ?? pi.resource[0];
  const background = isBackgroundModeEnabled(globalOptionValues, pi);
  const hasWork = tasks.some(({ enabled, taskName }) => {
    if (!enabled || isHelper(taskName)) return false;
    const def = pi.task.find((task) => task.name === taskName);
    return def && isTaskAvailable(def, devMode) && isTaskCompatible(def, controller?.name, resource?.name)
      && isTaskBackgroundAllowed(taskName, background);
  });
  if (hasWork) return { ...flow, tasks };

  // Preserve temporarily incompatible work, but don't run an unattended launch/close-only queue.
  return {
    ...flow,
    tasks: tasks.map((task) => isHelper(task.taskName)
      ? { ...task, enabled: false, enabledByController: undefined }
      : task),
    preActions: flow.preActions?.map((action) => ({ ...action, enabled: false })),
    preAction: flow.preAction && { ...flow.preAction, enabled: false },
    schedulePolicies: flow.schedulePolicies?.map((policy) => ({ ...policy, enabled: false })),
  };
}
