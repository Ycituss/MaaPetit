import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { initializeAllOptionValues } from '@/tasks/optionValues';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';

it('passes the visible neighbor rows directly, ignoring old table controls', () => {
  const project: ProjectInterface = {
    interface_version: 2,
    name: 'Obsyc',
    controller: [{ name: 'petit_windows', type: 'Win32' }],
    resource: [{ name: 'default', path: ['./resource'], controller: ['petit_windows'] }],
    ...JSON.parse(readFileSync(new URL('../../tasks/Routine.json', import.meta.url), 'utf8')),
  };
  const task = project.task.find(t => t.name === 'npc_visit')!;
  const values: SelectedTask['optionValues'] = {
    NpcVisit_Call_yunguo: { type: 'select', caseName: 'nickname' },
    NpcVisit_Call_rebeier: { type: 'select', caseName: 'name' },
    NpcVisit_Nicknames: { type: 'input', values: { yunguo: '小星', rebeier: '小月' } },
    NpcVisit_EditMatrix: { type: 'switch', value: true },
    NpcVisit_AcceptRequests: { type: 'switch', value: true },
    NpcVisit_TableAction: { type: 'select', caseName: 'scan' },
    NpcVisit_RunAfterSave: { type: 'switch', value: false },
    NpcVisit_Row_rebeier: { type: 'checkbox', caseNames: ['special'] },
    NpcVisit_Row_yunguo: { type: 'checkbox', caseNames: ['chat'] },
    NpcVisit_Send_yunguo: { type: 'switch', value: true },
    NpcVisit_Pick_yunguo: { type: 'select', caseName: 'love_苹果' },
  };
  const optionValues = initializeAllOptionValues(task.option!, project.option!, values);
  const overrides = JSON.parse(generateTaskPipelineOverride(
    { id: 'visit', taskName: task.name, enabled: true, expanded: true, optionValues },
    project, 'petit_windows', 'default',
  ));
  const params = overrides.at(-1).Obsyc_NpcVisit.custom_action_param;
  expect(params.target_mode).toBe('inline');
  expect(params.visit_accept_requests).toBe(true);
  expect(params.visit_call_names).toEqual({ yunguo: '闷果儿', rebeier: '热贝尔' });
  expect(params.visit_nicknames).toMatchObject({ yunguo: '小星', rebeier: '小月', tika: '' });
  const single = JSON.parse(generateTaskPipelineOverride(
    { id: 'visit', taskName: task.name, enabled: true, expanded: true, optionValues: {
      ...optionValues, NpcVisit_EditMatrix: { type: 'switch', value: false },
      NpcVisit_Target: { type: 'select', caseName: 'rebeier' },
    } },
    project, 'petit_windows', 'default',
  )).at(-1).Obsyc_NpcVisit.custom_action_param;
  expect(single.target_mode).toBe('热贝尔');
  expect(single.visit_call_names).toEqual(params.visit_call_names);
  expect(single.visit_nicknames).toEqual(params.visit_nicknames);
  expect(params.visit_run_after_save).toBeUndefined();
  expect(params.visit_rows).toEqual({
    yunguo: { chat: true, gift: true, choice: 'love_苹果' },
    rebeier: { special: true },
  });
});
