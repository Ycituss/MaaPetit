import {
  migrateSpotFlow,
  isMxuSpecialTask,
  MXU_SPECIAL_TASKS,
  getPretaskItems,
  pretaskName,
  isPretaskName,
  getPretaskItem,
  isStartGameTaskName,
  normalizeLegacyTaskName,
  START_GAME_TASK_NAME,
  createDefaultOptionValue,
  initializeAllOptionValues,
} from '@/tasks';
import { getInterfaceLangKey } from '@/i18n';
import { clearCustomAccents, type CustomAccent, registerCustomAccent } from '@/themes';
import type { MirrorChyanSettings, MxuConfig, SavedInstance } from '@/types/config';
import type { Instance, OptionValue, SelectedTask } from '@/types/interface';
import { generateId } from '@/utils/generateId';
import { loggers } from '@/utils/logger';
import { loadWebUIAppearance, loadWebUILayout } from '@/stores/appearanceStorage';
import { isTauri } from '@/utils/paths';
import { readSettings } from '../settings';
import type { AppState, ImportConfigOptions } from '../types';
import type { AppStore } from './storeTypes';
import {
  migratePreActions,
  restoreOptionValuesFromConfig,
  normalizeSchedulePolicies,
} from './instanceConfig';
import { syncPresetInstanceNames } from './interfaceI18n';

// 内置任务使用独立选项表。缺失的开关须与预检和执行时采用的默认值一致。
function restoreMxuSwitches(taskName: string, saved: Record<string, OptionValue>) {
  const values = { ...saved };
  for (const [key, def] of Object.entries(MXU_SPECIAL_TASKS[taskName]?.optionDefs ?? {})) {
    if (def.type === 'switch') values[key] ??= createDefaultOptionValue(def);
  }
  return values;
}

/** Fishing options moved from the removed task to global options; an earlier choice carries over. */
function legacyFishingOptions(instances: { tasks: { taskName: string; optionValues?: Record<string, OptionValue> }[] }[]) {
  const values = instances.flatMap((instance) => instance.tasks).find((task) => task.taskName === 'fishing')?.optionValues ?? {};
  return Object.fromEntries(Object.entries(values).filter(([key]) => key.startsWith('Fishing')));
}

export function prepareConfigImport(
  get: AppStore['getState'],
  config: MxuConfig,
  withoutCredentials: (saved: MxuConfig['settings']['mirrorChyan']) => MirrorChyanSettings,
  options?: ImportConfigOptions,
) {
  const currentState = get();
  const preserveLocal = options?.preserveLocalState ?? false;
  const pi = currentState.projectInterface;
  const oldExploration = [...config.instances].sort((a, b) =>
    Number(b.id === config.lastActiveInstanceId) - Number(a.id === config.lastActiveInstanceId))
    .flatMap((instance) => instance.tasks).find((task) => task.taskName === 'exploration');

  // WebUI 模式下，外观和布局用这个浏览器自己存的
  const browser = !isTauri();
  const appearance = browser ? loadWebUIAppearance() : null;
  const layout = browser ? loadWebUILayout() : null;
  const settings = readSettings({
    saved: config.settings, appearance, layout, browser, goesOn: preserveLocal, now: currentState, oldAssist: oldExploration?.optionValues, withoutCredentials,
  });

  const previousInstances = new Map(currentState.instances.map(item => [item.id, item]));

  // 获取保存时的任务快照，用于判断哪些是真正新增的任务
  const snapshotTaskNames = new Set(config.interfaceTaskSnapshot || []);

  // 检测新增任务（相比快照）并与已保存的 newTaskNames 合并
  const hadLegacyStartGame =
    config.instances.some((inst) =>
      inst.tasks.some((t) => isStartGameTaskName(t.taskName) && t.taskName !== START_GAME_TASK_NAME),
    ) ||
    (config.recentlyClosed || []).some((rc) =>
      rc.tasks.some((t) => isStartGameTaskName(t.taskName) && t.taskName !== START_GAME_TASK_NAME),
    );
  if (hadLegacyStartGame) {
    snapshotTaskNames.add(START_GAME_TASK_NAME);
  }

  const savedNewTaskNames = new Set(config.newTaskNames || []);
  const detectedNewTaskNames: string[] = [];
  if (pi) {
    pi.task.forEach((task) => {
      // 任务在快照中不存在即为新增任务，或者之前已标记为新增但用户未查看
      if (!snapshotTaskNames.has(task.name) || savedNewTaskNames.has(task.name)) {
        detectedNewTaskNames.push(task.name);
      }
    });
  }

  // 获取有效的任务名称集合（包含 interface 任务、MXU 特殊任务与 pretask 伪任务）
  const validTaskNames = new Set([
    ...(pi?.task.map((t) => t.name) || []),
    ...Object.keys(MXU_SPECIAL_TASKS),
    ...getPretaskItems(pi).map((item) => pretaskName(item)),
  ]);

  // 定点钓鱼不能直接换成需要铺设白线的鱼塘任务。对打开和最近关闭的自动流做相同迁移。
  const migratedFlows: string[] = [];
  const restoredGlobals = restoreOptionValuesFromConfig(
    { ...legacyFishingOptions(config.instances), ...config.globalOptionValues }, pi, pi?.name,
  );
  const globalOptionValues = pi?.global_option?.length && pi.option
    ? initializeAllOptionValues(pi.global_option, pi.option, { ...restoredGlobals })
    : restoredGlobals;
  function migrateFlow<T extends SavedInstance>(flow: T): T {
    const normalized = { ...flow, schedulePolicies: normalizeSchedulePolicies(flow) };
    const migrated = migrateSpotFlow(normalized, {
      projectInterface: pi, globalOptionValues, devMode: settings.devMode,
    });
    if (migrated !== normalized && !migratedFlows.includes(flow.name)) migratedFlows.push(flow.name);
    return migrated;
  }

  const instances: Instance[] = config.instances.filter((inst) => !(
    pi?.name === 'MaaPetit' && inst.name === '开荒辅助' &&
    inst.tasks.some((task) => task.taskName === 'exploration') &&
    inst.tasks.every((task) => task.taskName === 'exploration' || !task.enabled) &&
    !inst.schedulePolicies?.length && !inst.preActions?.length && !inst.preAction
  )).map(migrateFlow).map((inst) => {
    // Match the host's saved selection before an automatic save caches it again.
    const controller = inst.controllerName
      ? pi?.controller.find((c) => c.name === inst.controllerName)
      : pi?.controller[0];
    const normalizedTasks = inst.tasks.map((t) => {
      const taskName = normalizeLegacyTaskName(t.taskName);
      const override = controller && t.enabledByController?.[controller.name];
      const enabled = typeof override === 'boolean' ? override : t.enabled;
      return taskName === t.taskName && enabled === t.enabled ? t : { ...t, taskName, enabled };
    });

    // 任务 ID 只在当前自动流内唯一。复用 ID 换成其他任务时，也不能继承旧任务的单次运行或面板状态。
    const previous = previousInstances.get(inst.id);
    const taskNames = new Map(normalizedTasks.map((t) => [t.id, t.taskName]));
    const prevExpandedByTask = new Map<string, boolean>();
    const prevCollapsedByTask = new Map<string, Record<string, boolean> | undefined>();
    const prevRunOnceByTask = new Map<string, boolean>();
    for (const t of previous?.selectedTasks ?? []) {
      if (taskNames.get(t.id) !== normalizeLegacyTaskName(t.taskName)) continue;
      prevExpandedByTask.set(t.id, t.expanded);
      prevCollapsedByTask.set(t.id, t.collapsedOptions);
      if (t.runOnce) prevRunOnceByTask.set(t.id, true);
    }

    // 记录被过滤掉的无效任务
    const invalidTasks = normalizedTasks.filter(
      (t) => t.taskName !== 'exploration' && !validTaskNames.has(t.taskName),
    );
    if (invalidTasks.length > 0) {
      loggers.config.warn(
        `实例 "${inst.name}" 中有 ${invalidTasks.length} 个无效任务被移除:`,
        invalidTasks.map((t) => t.taskName),
      );
    }

    // 恢复已保存的任务，过滤掉无效任务（taskName 在 interface 或 MXU
    // 特殊任务中不存在的），并清理已删除的 option
    const savedTasks: SelectedTask[] = normalizedTasks
      .filter((t) => validTaskNames.has(t.taskName))
      .map((t) => {
        if (isMxuSpecialTask(t.taskName)) {
          return {
            id: t.id,
            taskName: t.taskName,
            customName: t.customName,
            enabled: t.enabled,
            enabledByController: t.enabledByController,
            optionValues: restoreMxuSwitches(t.taskName, t.optionValues),
            expanded: prevExpandedByTask.get(t.id) ?? t.expanded ?? false,
            collapsedOptions: prevCollapsedByTask.get(t.id) ?? t.collapsedOptions,
            ...(preserveLocal && prevRunOnceByTask.get(t.id) ? { runOnce: true } : {}),
          };
        }

        // pretask 伪任务的 option 引用顶层 pi.option
        if (isPretaskName(t.taskName)) {
          const pretaskItem = getPretaskItem(pi, t.taskName);
          const cleanedValues = restoreOptionValuesFromConfig(
            t.optionValues,
            pi,
            get().projectInterface?.name,
          );
          const mergedValues =
            pretaskItem?.option && pi?.option
              ? initializeAllOptionValues(pretaskItem.option, pi.option, { ...cleanedValues })
              : cleanedValues;
          return {
            id: t.id,
            taskName: t.taskName,
            customName: t.customName,
            enabled: t.enabled,
            enabledByController: t.enabledByController,
            optionValues: mergedValues,
            expanded: prevExpandedByTask.get(t.id) ?? t.expanded ?? false,
            collapsedOptions: prevCollapsedByTask.get(t.id) ?? t.collapsedOptions,
            ...(preserveLocal && prevRunOnceByTask.get(t.id) ? { runOnce: true } : {}),
          };
        }

        const taskDef = pi?.task.find((td) => td.name === t.taskName);
        const cleanedValues = restoreOptionValuesFromConfig(
          t.optionValues,
          pi,
          get().projectInterface?.name,
        );
        // 先恢复保存的路线，再沿实际选中的分支补齐新增的子选项。
        const mergedValues =
          taskDef?.option && pi?.option
            ? initializeAllOptionValues(taskDef.option, pi.option, { ...cleanedValues })
            : cleanedValues;
        return {
          id: t.id,
          taskName: t.taskName,
          customName: t.customName,
          enabled: t.enabled,
          enabledByController: t.enabledByController,
          optionValues: mergedValues,
          expanded: prevExpandedByTask.get(t.id) ?? t.expanded ?? false,
          collapsedOptions: prevCollapsedByTask.get(t.id) ?? t.collapsedOptions,
          ...(preserveLocal && prevRunOnceByTask.get(t.id) ? { runOnce: true } : {}),
        };
      });

    // Split the former forced prepass into its own task once on upgrade.
    // The interface snapshot prevents re-adding it after manual removal.
    if (pi?.task.some((task) => task.name === 'starlight_crystals') &&
        !snapshotTaskNames.has('starlight_crystals') &&
        !savedTasks.some((task) => task.taskName === 'starlight_crystals')) {
      const xinghaiIndex = savedTasks.findIndex((task) => task.taskName === 'xinghai');
      if (xinghaiIndex >= 0) {
        const source = savedTasks[xinghaiIndex];
        const crystalOption = source.optionValues.XinghaiForceCrystal;
        const wasSelected = crystalOption?.type === 'switch' ? crystalOption.value : true;
        savedTasks.splice(xinghaiIndex, 0, {
          id: generateId(),
          taskName: 'starlight_crystals',
          enabled: source.enabled && wasSelected,
          enabledByController: source.enabledByController && Object.fromEntries(
            Object.entries(source.enabledByController).map(([name, enabled]) => [name, enabled && wasSelected]),
          ),
          optionValues: {},
          expanded: false,
        });
      }
    }

    return {
      id: inst.id,
      name: inst.name,
      controllerId: inst.controllerId,
      resourceId: inst.resourceId,
      controllerName: inst.controllerName,
      resourceName: inst.resourceName,
      savedDevice: inst.savedDevice,
      selectedTasks: savedTasks,
      isRunning: previous?.isRunning ?? false,
      activeRunId: previous?.activeRunId,
      activeRunStartedAt: previous?.activeRunStartedAt,
      runFrameSize: previous?.runFrameSize,
      schedulePolicies: inst.schedulePolicies,
      preActions: migratePreActions(inst, 'instances', currentState.lockedSecrets),
    };
  });

  // 恢复选中的控制器和资源状态，同时校验它们在当前 interface 中是否仍然存在
  const validControllerNames = new Set(pi?.controller.map((c) => c.name) || []);
  const validResourceNames = new Set(pi?.resource.map((r) => r.name) || []);

  const selectedController: Record<string, string> = {};
  const selectedResource: Record<string, string> = {};
  instances.forEach((inst) => {
    if (inst.controllerName) {
      if (validControllerNames.has(inst.controllerName)) {
        selectedController[inst.id] = inst.controllerName;
      } else {
        loggers.config.warn(
          `实例 "${inst.name}" 的控制器 "${inst.controllerName}" 在当前 interface 中不存在，已重置`,
        );
        inst.controllerName = '';
      }
    }
    if (inst.resourceName) {
      if (validResourceNames.has(inst.resourceName)) {
        selectedResource[inst.id] = inst.resourceName;
      } else {
        loggers.config.warn(
          `实例 "${inst.name}" 的资源 "${inst.resourceName}" 在当前 interface 中不存在，已重置`,
        );
        inst.resourceName = '';
      }
    }
  });

  // 根据已有实例名字计算下一个编号，避免重复
  let maxNumber = 0;
  instances.forEach((inst) => {
    const match = inst.name.match(/^(?:配置|Config|設定|설정)\s*(\d+)$/i);
    if (match) {
      maxNumber = Math.max(maxNumber, parseInt(match[1], 10));
    }
  });

  // 加载自定义强调色
  const customAccents = appearance?.customAccents ?? config.customAccents ?? [];
  clearCustomAccents();
  customAccents.forEach((accent: CustomAccent) => {
    registerCustomAccent(accent);
  });

  // 恢复激活实例 ID：
  // 1. 外部热同步（preserveLocalState）且本端当前选中的实例仍存在时保持不变，防止切 Tab 闪回或被对端切走；
  // 2. WebUI 冷启动优先使用浏览器本地保存的 lastActiveInstanceId；
  // 3. 回退到后端配置的 lastActiveInstanceId，最后回退到第一个实例。
  const localActiveId = layout?.lastActiveInstanceId;
  const savedActiveId = config.lastActiveInstanceId;
  const currentActiveId = currentState.activeInstanceId;
  const activeInstanceId =
    preserveLocal && currentActiveId && instances.some((i) => i.id === currentActiveId)
      ? currentActiveId
      : localActiveId && instances.some((i) => i.id === localActiveId)
        ? localActiveId
        : savedActiveId && instances.some((i) => i.id === savedActiveId)
          ? savedActiveId
          : instances.length > 0
            ? instances[0].id
            : null;

  const syncedInstances = syncPresetInstanceNames(
    instances,
    pi,
    get().interfaceTranslations,
    getInterfaceLangKey(settings.language),
  );

  const nextStoreState: Partial<AppState> = {
    instances: syncedInstances,
    activeInstanceId,
    ...settings,
    customAccents,
    selectedController,
    selectedResource,
    publicOriginConfigured: Object.prototype.hasOwnProperty.call(config.settings ?? {}, 'publicOrigin'),
    nextInstanceNumber: maxNumber + 1,
    recentlyClosed: (config.recentlyClosed || []).map(migrateFlow).map((rc) => ({
      ...rc,
      tasks: rc.tasks.map((t) => {
        const taskName = normalizeLegacyTaskName(t.taskName);
        return isMxuSpecialTask(taskName)
          ? { ...t, taskName, optionValues: restoreMxuSwitches(taskName, t.optionValues) }
          : {
              ...t,
              taskName,
              optionValues: restoreOptionValuesFromConfig(t.optionValues, pi, pi?.name),
            };
      }),
    })),
    // 记录新增任务；仅冷启动检测到新增任务时自动展开面板，外部热同步保持本端当前开关状态不变
    newTaskNames: detectedNewTaskNames,
    showAddTaskPanel: preserveLocal
      ? currentState.showAddTaskPanel
      : detectedNewTaskNames.length > 0,
    // v2.3.0: 恢复预设初始化标记
    presetInitialized: config.presetInitialized ?? false,
    nikkiPresetVersion: config.nikkiPresetVersion ?? 0,
    globalOptionValues,
  };
  return {
    nextStoreState,
    preserveLocal,
    migratedFlows,
    settings,
  };
}
