import { describe, expect, it, vi } from 'vitest';
import cooking from '../../tasks/Cooking.json';
import type { Instance, OptionValue, ProjectInterface } from '@/types/interface';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(async () => undefined) }));

import { migrateAutoCookTask } from '@/tasks/autoCookMigration';
import { validateInstanceInputOptions } from '@/tasks/inputOptionValidation';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';
import { buildTabConfigExportText, importTabConfigFromText, materializeImportedTabTasks } from '@/features/tasks/tabExportImport';

const projectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: [] }],
  task: cooking.task,
  option: cooking.option,
} as unknown as ProjectInterface;

const select = (caseName: string): OptionValue => ({ type: 'select', caseName });
const input = (name: string, value: string): OptionValue => ({ type: 'input', values: { [name]: value } });
const old = (optionValues: Record<string, OptionValue>, id = 'a') => ({
  id, taskName: 'auto_cook_next', customName: '晚饭', enabled: true, expanded: false, optionValues,
});

/** What the agent receives for one task of a flow. */
function params(task: { taskName: string; optionValues?: Record<string, OptionValue> }) {
  const overrides = JSON.parse(
    generateTaskPipelineOverride(task as never, projectInterface, 'petit_windows', 'default', {}) || '[]',
  ) as Record<string, { custom_action_param?: Record<string, unknown> }>[];
  return Object.assign({}, ...overrides.map((item) => item.Obsyc_AutoCook?.custom_action_param ?? {}));
}

const violations = (task: { taskName: string; optionValues?: Record<string, OptionValue> }) =>
  validateInstanceInputOptions([task as never], projectInterface, 'petit_windows', 'default').map(({ optionKey }) => optionKey);

describe('tasks saved as the experimental Auto-Cooking (Refactored)', () => {
  it('keeps the plan, its settings and the custom name under the published task', () => {
    const task = migrateAutoCookTask(old({
      AutoCookNext_Scope: select('plan'),
      AutoCookNext_Plan: input('plan', '[{"recipe":"时鱼汤","portions":8}]'),
      AutoCookNext_MaxStars: select('2'),
      AutoCookNext_MaxQuality: select('purple'),
      AutoCookNext_StopWhenFull: { type: 'switch', value: true },
      AutoCookNext_SelectedPortions: input('portions', '0'),
    }));
    expect([task.taskName, task.customName, task.id]).toEqual(['auto_cook', '晚饭', 'a']);
    expect(Object.keys(task.optionValues).some((key) => key.startsWith('AutoCookNext_'))).toBe(false);
    expect(params(task)).toMatchObject({
      plan: '[{"recipe":"时鱼汤","portions":8}]', max_stars: 2, max_quality: 'purple', stop_when_daily_full: true,
    });
  });

  it('turns a portion count into the matching limit, and 0 into no limit', () => {
    const seven = migrateAutoCookTask(old({ AutoCookNext_SelectedPortions: input('portions', '7') }));
    expect(params(seven)).toMatchObject({ plan: '', max_rounds: 0, max_portions: 7 });
    const none = migrateAutoCookTask(old({ AutoCookNext_SelectedPortions: input('portions', '0') }));
    expect(params(none)).toMatchObject({ plan: '', max_rounds: 0 });
    expect(params(none)).not.toHaveProperty('max_portions');
  });

  // The same table as in the backend's renamed_tasks.rs.
  it.each([undefined, null, '', '  ', '0', ' 0 ', 0])('takes a portion count of %j for no limit', (portions) => {
    const task = migrateAutoCookTask(old({ AutoCookNext_SelectedPortions: input('portions', portions as string) }));
    expect(task.optionValues).toEqual({});
    expect(violations(task)).toEqual([]);
  });

  it.each([['1', '1'], ['999', '999'], [7, '7']])('keeps a portion count of %j', (portions, kept) => {
    const task = migrateAutoCookTask(old({ AutoCookNext_SelectedPortions: input('portions', portions as string) }));
    expect(task.optionValues).toEqual({ AutoCook_MaxRounds: select('portions'), AutoCook_SelectedPortions: input('portions', kept) });
    expect(violations(task)).toEqual([]);
  });

  it.each([['-1', '-1'], ['abc', 'abc'], ['2.5', '2.5'], ['1e2', '1e2'], ['1000', '1000'], ['007', '007'], [-1, '-1'], [true, 'true'], [['5'], '["5"]']])(
    'keeps %j, which is no portion count, and refuses to start until it is corrected', (portions, kept) => {
      const task = migrateAutoCookTask(old({ AutoCookNext_SelectedPortions: input('portions', portions as string) }));
      expect(task.optionValues).toEqual({ AutoCook_MaxRounds: select('portions'), AutoCook_SelectedPortions: input('portions', kept) });
      expect(violations(task)).toEqual(['AutoCook_SelectedPortions']);
    });

  it('refuses to start with the portion count left blank', () => {
    const blank = { AutoCook_MaxRounds: select('portions'), AutoCook_SelectedPortions: input('portions', ' ') };
    expect(violations({ taskName: 'auto_cook', optionValues: blank })).toEqual(['AutoCook_SelectedPortions']);
  });

  it('leaves the published task as it was saved: rounds still count rounds', () => {
    const task = { taskName: 'auto_cook', optionValues: { AutoCook_MaxRounds: select('10') } };
    expect(migrateAutoCookTask(task)).toBe(task);
    expect(params(task)).toMatchObject({ plan: '', max_rounds: 10 });
    const custom = { taskName: 'auto_cook', optionValues: { AutoCook_MaxRounds: select('custom'), AutoCook_CustomRounds: input('rounds', '37') } };
    expect(params(custom)).toMatchObject({ max_rounds: 37 });
  });
});

describe('a shared flow from before the merge', () => {
  it('comes in as the published task with its settings', async () => {
    const flow = {
      id: 'i', name: '做菜', isRunning: false,
      selectedTasks: [
        old({ AutoCookNext_Scope: select('plan'), AutoCookNext_MaxQuality: select('gold') }),
        old({ AutoCookNext_SelectedPortions: input('portions', '-1') }, 'b'),
      ],
    } as unknown as Instance;
    // The old client wrote these names; the options it knew are listed for its export filter.
    const known = Object.fromEntries(Object.entries(cooking.option).map(([key, value]) => [key.replace('AutoCook_', 'AutoCookNext_'), value]));
    const text = await buildTabConfigExportText(flow, 'Obsyc', undefined, undefined, known as never);
    const { payload } = await importTabConfigFromText('Obsyc', text);
    expect(payload.selectedTasks[0].taskName).toBe('auto_cook');
    const [task, wrong] = materializeImportedTabTasks(payload.selectedTasks, projectInterface, 'Obsyc').tasks;
    expect(params(task)).toMatchObject({ max_quality: 'gold' });
    expect(task.optionValues.AutoCook_Scope).toEqual(select('plan'));
    expect(wrong.optionValues.AutoCook_SelectedPortions).toEqual(input('portions', '-1'));
    expect(violations(wrong)).toEqual(['AutoCook_SelectedPortions']);
  });
});
