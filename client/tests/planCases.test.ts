/**
 * A plan on its way to the agent, from what is saved on this computer to the task's parameters. The agent is held to the
 * same cases (tests/test_plan_cases.py): it has to make something of every part of what is sent.
 */
import { readFileSync } from 'node:fs';
import { expect, it, vi } from 'vitest';
import {
  AUTO_COOK_PLAN_KEY,
  DEFAULT_AUTO_COOK_PLAN,
  DEFAULT_EXPLORE_PLAN,
  asCookPlan,
  asExplorePlan,
  autoCookParams,
} from '@/records/cookingPlan/cookingAutoCookPlan';
import { planRecord } from '@/records/cookingPlan/cookingAutoCookPlanStore';
import { explorePlannable, plannable } from '@/records/cookingPlan/autoCookDishes';
import { DEFAULT_PLAN_SETTINGS, planSettingParams, planSettingsOf } from '@/records/cookingPlan/cookingPlanSettings';

/** `sent` leaves out what is as for a plan nothing was set for */
interface Case { says: string; explore?: boolean; saved: Record<string, unknown>; sent: Record<string, unknown> }
const CASES = JSON.parse(readFileSync('../tests/fixtures/plan_cases.json', 'utf8')) as Case[];
/** As it leaves for the agent: JSON knows no undefined */
const written = (params: Record<string, unknown>) => JSON.parse(JSON.stringify(params)) as Record<string, unknown>;

it.each(CASES)('$says', ({ explore = false, saved, sent }) => {
  let text = JSON.stringify(saved);
  vi.stubGlobal('localStorage', { getItem: () => text, setItem: (_key: string, value: string) => { text = value; } });
  const plan = explore
    ? asExplorePlan(planRecord(AUTO_COOK_PLAN_KEY, explorePlannable, DEFAULT_EXPLORE_PLAN).read())
    : asCookPlan(planRecord(AUTO_COOK_PLAN_KEY, plannable).read());
  expect(written(autoCookParams(plan, explore))).toEqual({ ...written(autoCookParams(DEFAULT_AUTO_COOK_PLAN)), ...sent });
  planRecord().change(() => plan);
  expect(JSON.parse(text)).toMatchObject(saved);
  vi.unstubAllGlobals();
});

it('has every setting of a plan in a case that does not leave it at its default', () => {
  const left = Object.entries(DEFAULT_AUTO_COOK_PLAN)
    .filter(([name, value]) => CASES.every(({ saved }) => JSON.stringify(saved[name] ?? value) === JSON.stringify(value)));
  expect(left.map(([name]) => name)).toEqual([]);
});

it("takes every choice of the task's options for a setting, and has the same default", () => {
  type Choice = { name: string; pipeline_override?: { Obsyc_AutoCook?: { custom_action_param?: Record<string, unknown> } } };
  const { option: options } = JSON.parse(readFileSync('../tasks/Cooking.json', 'utf8')) as {
    option: Record<string, { default_case?: string; cases?: Choice[] }>;
  };
  const defaults = planSettingParams(DEFAULT_PLAN_SETTINGS);
  const offered = Object.entries(options).flatMap(([option, { default_case: usual, cases = [] }]) => cases.flatMap((choice) =>
    Object.entries(choice.pipeline_override?.Obsyc_AutoCook?.custom_action_param ?? {})
      .filter(([param]) => param in defaults).map(([param, value]) => ({ option, param, value, usual: choice.name === usual }))));
  expect(offered.map(({ param }) => param)).toEqual(expect.arrayContaining(['max_quality', 'max_stars', 'stop_when_daily_full']));
  for (const { option, param, value, usual } of offered) {
    expect(planSettingParams({ ...DEFAULT_PLAN_SETTINGS, ...planSettingsOf({ [param]: value }) })[param], option).toBe(value);
    if (usual) expect(defaults[param], option).toBe(value);
  }
});
