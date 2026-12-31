import { readFileSync } from 'node:fs';
import { initializeAllOptionValues, initializeNestedOptionsForChange, sanitizeOptionValues } from '@/tasks/optionValues';
import { validateInstanceInputOptions } from '@/tasks/inputOptionValidation';
import { describe, expect, it } from 'vitest';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';

const testInterface: ProjectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: ['./resource'], controller: ['petit_windows'] }],
  task: [
    {
      name: 'demo_task',
      entry: 'DemoEntry',
      option: ['TextInputOption', 'HotkeyOption'],
    },
  ],
  option: {
    TextInputOption: {
      type: 'input',
      inputs: [
        { name: 'first', default: '', pipeline_type: 'string' },
        { name: 'second', default: '', pipeline_type: 'string' },
        { name: 'count', default: '0', pipeline_type: 'int' },
        { name: 'flag', default: 'false', pipeline_type: 'bool' },
      ],
      pipeline_override: {
        DemoNode: {
          exact_first: '{first}',
          exact_second: '{second}',
          embedded: 'prefix:{first}:suffix:{second}',
          count: '{count}',
          flag: '{flag}',
        },
      },
    },
    HotkeyOption: {
      type: 'hotkey',
      hotkeys: [{ name: 'skip', default: 'Ctrl+F' }],
      pipeline_override: {
        HotkeyNode: {
          key: '{skip}',
          primary: '{skip.primary}',
          mod1: '{skip.modifier1}',
          mod2: '{skip.modifier2}',
        },
      },
    },
  },
};

function makeTask(optionValues: SelectedTask['optionValues']): SelectedTask {
  return {
    id: 'task-1',
    taskName: 'demo_task',
    enabled: true,
    expanded: true,
    optionValues,
  };
}

describe('DirectML global device selection', () => {
  const fragment = JSON.parse(readFileSync(new URL('../../options/Runtime.json', import.meta.url), 'utf8'));
  const project = { ...testInterface, ...fragment };
  function params(enabled: boolean, device?: string) {
    const values = initializeAllOptionValues(project.global_option, project.option, {
      DirectMLAcceleration: { type: 'switch', value: enabled },
      ...(device && { DirectMLDevice: { type: 'input', values: { device } } }),
    });
    const overrides = JSON.parse(generateTaskPipelineOverride(makeTask({}), project, 'petit_windows', 'default', values));
    return overrides.filter((node: Record<string, unknown>) => node.Obsyc_DirectMLAcceleration)
      .at(-1).Obsyc_DirectMLAcceleration.custom_action_param;
  }

  it('defaults legacy configs to auto and only forwards the saved identity while enabled', () => {
    expect(params(true)).toEqual({ enabled: true, device: 'auto' });
    expect(params(true, 'a'.repeat(64))).toEqual({ enabled: true, device: 'a'.repeat(64) });
    expect(params(false, 'a'.repeat(64))).toEqual({ enabled: false });
  });
});

describe('auto-recovery movement options', () => {
  const fragment = JSON.parse(readFileSync(new URL('../../tasks/AutoRecovery.json', import.meta.url), 'utf8'));
  const project = { ...testInterface, ...fragment };
  function parameters(values: SelectedTask['optionValues']) {
    const task = { ...makeTask(values), taskName: 'auto_recovery' };
    const overrides = JSON.parse(generateTaskPipelineOverride(task, project, 'petit_windows', 'default'));
    return overrides.at(-1).Obsyc_AutoRecovery.custom_action_param;
  }

  it('keeps the original route and migrates saved step overrides', () => {
    const defaults = [['backward', '2'], ['right', '0.7'], ['backward', '2.5'], ['right', '2']];
    expect(parameters({})).toEqual({ use_star_code: false, custom_movement: true, movements: JSON.stringify(defaults) });
    const migrated = sanitizeOptionValues({
      AutoRecovery_Step1: { type: 'select', caseName: 'wait' },
      AutoRecovery_Step1Seconds: { type: 'input', values: { seconds: '0.25' } },
      AutoRecovery_Step2: { type: 'select', caseName: 'off' },
    }, project.option);
    expect(JSON.parse(parameters(migrated).movements)).toEqual([
      ['wait', '0.25'], ['off', '0.7'], ...defaults.slice(2),
    ]);
  });

  it('preserves empty and long lists across toggles', () => {
    for (const steps of [[], Array.from({ length: 16 }, (_, i) => [i % 2 ? 'left' : 'wait', String(i + 1)])]) {
      const values: SelectedTask['optionValues'] = {
        AutoRecovery_CustomMovement: { type: 'switch', value: false },
        AutoRecovery_Movements: { type: 'input', values: { steps: JSON.stringify(steps) } },
      };
      expect(parameters(values)).toEqual({ use_star_code: false, custom_movement: false });
      values.AutoRecovery_CustomMovement = { type: 'switch', value: true };
      initializeNestedOptionsForChange('AutoRecovery_CustomMovement', values.AutoRecovery_CustomMovement, project.option, values);
      expect(parameters(values)).toEqual({ use_star_code: false, custom_movement: true, movements: JSON.stringify(steps) });
      const task = { ...makeTask(values), taskName: 'auto_recovery' };
      expect(validateInstanceInputOptions([task], project, 'petit_windows', 'default')).toEqual([]);
    }
  });

  it('validates active steps only', () => {
    for (const steps of ['invalid', '[["left","0"]]', '[["right","30.01"]]', '[["unknown","1"]]']) {
      const task = { ...makeTask({ AutoRecovery_Movements: { type: 'input', values: { steps } } }),
        taskName: 'auto_recovery' };
      expect(validateInstanceInputOptions([task], project, 'petit_windows', 'default')).toHaveLength(1);
      task.optionValues.AutoRecovery_CustomMovement = { type: 'switch', value: false };
      expect(validateInstanceInputOptions([task], project, 'petit_windows', 'default')).toEqual([]);
    }
  });
});

describe('pipelineOverride placeholder substitution', () => {
  it('preserves literal $ replacement patterns without corrupting values or dropping overrides', () => {
    for (const tricky of ['p@ss$&123', 'foo$$bar', "a$'b", 'a$`b', 'C:\\Users\\$1\\test"quote']) {
      const task = makeTask({
        TextInputOption: {
          type: 'input',
          values: { first: tricky, second: 'ok', count: '7', flag: 'true' },
        },
      });
      const overrides = JSON.parse(
        generateTaskPipelineOverride(task, testInterface, 'petit_windows', 'default'),
      ) as Array<{ DemoNode?: Record<string, unknown> }>;

      const node = overrides.find((item) => item.DemoNode)?.DemoNode;
      expect(node).toBeDefined();
      expect(node?.exact_first).toBe(tricky);
      expect(node?.embedded).toBe(`prefix:${tricky}:suffix:ok`);
      expect(node?.count).toBe(7);
      expect(node?.flag).toBe(true);
    }
  });

  it('does not re-expand placeholders contained inside an earlier input value', () => {
    const task = makeTask({
      TextInputOption: {
        type: 'input',
        values: { first: 'literal {second} token', second: 'EXPANDED', count: '-3', flag: 'no' },
      },
    });
    const overrides = JSON.parse(
      generateTaskPipelineOverride(task, testInterface, 'petit_windows', 'default'),
    ) as Array<{ DemoNode?: Record<string, unknown> }>;

    const node = overrides.find((item) => item.DemoNode)?.DemoNode;
    expect(node?.exact_first).toBe('literal {second} token');
    expect(node?.exact_second).toBe('EXPANDED');
    expect(node?.embedded).toBe('prefix:literal {second} token:suffix:EXPANDED');
    expect(node?.count).toBe(-3);
    expect(node?.flag).toBe(false);
  });

  it('resolves hotkey primary and modifier placeholders as integer keycodes', () => {
    const task = makeTask({
      HotkeyOption: {
        type: 'hotkey',
        values: { skip: 'Ctrl+F' },
      },
    });
    const overrides = JSON.parse(
      generateTaskPipelineOverride(task, testInterface, 'petit_windows', 'default'),
    ) as Array<{ HotkeyNode?: Record<string, unknown> }>;

    const node = overrides.find((item) => item.HotkeyNode)?.HotkeyNode;
    expect(node).toEqual({
      key: 70,
      primary: 70,
      mod1: 17,
      mod2: 0,
    });
  });
});


describe('restoring saved tree routes', () => {
  const tree = JSON.parse(readFileSync(new URL('../../tasks/TreeChopping.json', import.meta.url), 'utf8'));
  const project: ProjectInterface = { ...testInterface, task: tree.task, option: tree.option };

  it('scans with an empty code and validates map selections only on the active route', () => {
    const values = initializeAllOptionValues(tree.task[0].option, tree.option, {
      TreeChopping_Route: { type: 'select', caseName: 'orchard_select' },
      TreeChopping_OrchardHeading: { type: 'select', caseName: 'south' },
      TreeChopping_AutoPickup: { type: 'switch', value: false },
      TreeChopping_AutoEat: { type: 'switch', value: false },
    });
    const task = { ...makeTask(values), taskName: 'tree_chopping' };
    const errors = () => validateInstanceInputOptions([task], project, 'petit_windows', 'default');
    const params = () => JSON.parse(generateTaskPipelineOverride(task, project, 'petit_windows', 'default'))
      .at(-1).Obsyc_TreeChopping.custom_action_param;
    expect(errors()).toEqual([]);
    expect(params()).toEqual({ route_style: 'orchard_select', orchard_code: '', orchard_heading: 'south', auto_eat: false });
    const code = '01234abcdef0|125,140;-51,-53|212,110';
    values.TreeChopping_OrchardCode = { type: 'input', values: { code } };
    expect(errors()).toEqual([]);
    expect(params().orchard_code).toBe(code);
    values.TreeChopping_OrchardCode = { type: 'input', values: { code: 'incomplete' } };
    expect(errors()).toHaveLength(1);
    values.TreeChopping_Route = { type: 'select', caseName: 'line' };
    expect(errors()).toEqual([]);
    expect(params().orchard_code).toBeUndefined();
  });

  it.each(['line', 'low_angle_backward', 'blind'])('restores auto pickup on %s', (route) => {
    for (const saved of [undefined, false, true]) {
      const values: SelectedTask['optionValues'] = {
        TreeChopping_Route: { type: 'select', caseName: route },
      };
      if (saved !== undefined) values.TreeChopping_AutoPickup = { type: 'switch', value: saved };
      const options = initializeAllOptionValues(tree.task[0].option, tree.option, values);
      expect(options.TreeChopping_AutoPickup).toEqual({ type: 'switch', value: saved ?? true });
      const task = { ...makeTask(options), taskName: 'tree_chopping' };
      const params = () => JSON.parse(generateTaskPipelineOverride(task, project, 'petit_windows', 'default'))
        .at(-1).Obsyc_TreeChopping.custom_action_param;
      const initial = params();
      expect(initial).toMatchObject({ route_style: route, auto_pickup: saved ?? true, auto_eat: true });
      expect(initial.pickup_on_move).toBe(saved === false ? undefined : false);
      options.TreeChopping_PickupOnMove = { type: 'switch', value: true };
      expect(params().pickup_on_move).toBe(saved === false ? undefined : true);
      options.TreeChopping_Route = { type: 'select', caseName: 'orchard_select' };
      const orchard = params();
      expect(orchard).not.toHaveProperty('auto_pickup');
      expect(orchard).not.toHaveProperty('pickup_on_move');
    }
  });

  it.each([undefined, false, true])('shares TreeChopping_AutoEat on the blind route: %s', (saved) => {
    const values: SelectedTask['optionValues'] = {
      TreeChopping_Route: { type: 'select', caseName: 'blind' },
    };
    if (saved !== undefined) values.TreeChopping_AutoEat = { type: 'switch', value: saved };
    const optionValues = initializeAllOptionValues(tree.task[0].option, tree.option, values);
    expect(optionValues.TreeChopping_AutoEat).toEqual({ type: 'switch', value: saved ?? true });
    expect(optionValues.TreeChopping_SunHours).toBeUndefined();
    const task = { id: 'tree', taskName: 'tree_chopping', enabled: true, expanded: false, optionValues };
    const overrides = JSON.parse(generateTaskPipelineOverride(task, project, 'petit_windows', 'default'));
    const params = overrides.at(-1).Obsyc_TreeChopping.custom_action_param;
    expect(params.route_style).toBe('blind');
    expect(params.auto_eat).toBe(saved ?? true);
  });

  it('falls back to line when a saved config references removed tiles or legacy options', () => {
    const sanitized = sanitizeOptionValues({
      TreeChopping_Route: { type: 'select', caseName: 'tiles' },
      TreeChopping_LineDetector: { type: 'select', caseName: 'cv' },
      TreeChopping_BlindAutoEat: { type: 'switch', value: false },
    }, tree.option);
    const optionValues = initializeAllOptionValues(tree.task[0].option, tree.option, sanitized);
    expect(optionValues.TreeChopping_Route).toEqual({ type: 'select', caseName: 'line' });
    expect(optionValues.TreeChopping_LineDetector).toBeUndefined();
    expect(optionValues.TreeChopping_BlindAutoEat).toBeUndefined();
  });

  it('expands saved child choices and stops at cycles', () => {
    const values = initializeAllOptionValues(['parent'], {
      parent: { type: 'select', cases: [{ name: 'default' }, { name: 'saved', option: ['child'] }] },
      child: { type: 'switch', cases: [{ name: 'Yes' }, { name: 'No', option: ['parent', 'leaf'] }] },
      leaf: { type: 'input', inputs: [{ name: 'n', default: '4' }] },
    }, {
      parent: { type: 'select', caseName: 'saved' },
      child: { type: 'switch', value: false },
    });
    expect(values.leaf).toEqual({ type: 'input', values: { n: '4' } });
  });
});
