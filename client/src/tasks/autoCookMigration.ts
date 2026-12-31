import type { OptionValue } from '@/types/interface';

const OLD_TASK = 'auto_cook_next';
const OLD_PREFIX = 'AutoCookNext_';
const PREFIX = 'AutoCook_';

/**
 * 分享的自动流里，实验期的「自动做菜（重构版）」并入了「自动做菜」：换成新的任务名和选项名，设置照旧。
 * 做菜份数原来是单独一项，现在是「制作上限」里的一种：没填、空白和 0 是不限；其他内容原样留下，
 * 是份数就照着做，不是份数的在运行前会被拒绝，改对了才能做，不能当成不限把食材用光。
 * 本机存档由后台在读文件时换好（obsyc-config 的 renamed_tasks.rs），两边规则相同。
 */
export function migrateAutoCookTask<T extends { taskName: string; optionValues?: Record<string, OptionValue> }>(task: T): T {
  if (task.taskName !== OLD_TASK) return task;
  const values: Record<string, OptionValue> = {};
  for (const [key, value] of Object.entries(task.optionValues ?? {})) {
    values[key.startsWith(OLD_PREFIX) ? PREFIX + key.slice(OLD_PREFIX.length) : key] = value;
  }
  // 文件是外来的，这一项不一定是文字
  const saved = (values.AutoCook_SelectedPortions as { values?: Record<string, unknown> } | undefined)?.values?.portions ?? '';
  const portions = typeof saved === 'string' ? saved : JSON.stringify(saved);
  delete values.AutoCook_SelectedPortions;
  if (!['', '0'].includes(portions.trim())) {
    values.AutoCook_SelectedPortions = { type: 'input', values: { portions } };
    values.AutoCook_MaxRounds = { type: 'select', caseName: 'portions' };
  }
  return { ...task, taskName: 'auto_cook', optionValues: values };
}
