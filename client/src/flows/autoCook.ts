/** 按料理工作台的方案做菜：「自动做菜」和「自动探索」两个页签是同一个任务，各说各的话 */
import { startRecordRun, type CookingTask } from './cookingRun';

const TASK = { taskName: 'auto_cook', entry: 'Obsyc_AutoCook' };
const COOK: CookingTask = {
  ...TASK, name: 'autoCook', label: 'cookingWorkbench.autoCookStart', running: 'cookingWorkbench.autoCookRunning', done: 'cookingWorkbench.autoCookDone',
};
const EXPLORE: CookingTask = {
  ...TASK, name: 'explore', label: 'cookingWorkbench.exploreStart', running: 'cookingWorkbench.exploreRunning', done: 'cookingWorkbench.exploreDone',
};

/** 参数整份交给智能体，不读自动流里的选项 */
export function startAutoCook(params: Record<string, unknown>): Promise<void> {
  return startRecordRun(params.explore === true ? EXPLORE : COOK, params);
}
