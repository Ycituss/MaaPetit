import { describe, expect, it } from 'vitest';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { validateInstanceInputOptions } from '@/tasks/inputOptionValidation';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';

const fishingInterface: ProjectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: ['./resource'], controller: ['petit_windows'] }],
  task: [
    {
      name: 'fishing_coastal',
      entry: 'Obsyc_CoastalFishing',
      option: ['CoastalFishing_MaxCatches', 'CoastalFishing_CustomStop'],
    },
  ],
  option: {
    CoastalFishing_MaxCatches: {
      type: 'select',
      default_case: '20',
      cases: [
        {
          name: '20',
          pipeline_override: {
            Obsyc_CoastalFishing: { custom_action_param: { max_catches: 20 } },
          },
        },
      ],
    },
    CoastalFishing_CustomStop: {
      type: 'switch',
      default_case: 'No',
      cases: [
        {
          name: 'Yes',
          option: ['CoastalFishing_CustomStopLimits'],
          pipeline_override: {
            Obsyc_CoastalFishing: { custom_action_param: { custom_stop: true } },
          },
        },
        {
          name: 'No',
          pipeline_override: {
            Obsyc_CoastalFishing: { custom_action_param: { custom_stop: false } },
          },
        },
      ],
    },
    CoastalFishing_CustomStopLimits: {
      type: 'input',
      min_filled: 1,
      min_filled_msg: 'At least one field required',
      inputs: [
        {
          name: 'target_catches',
          default: '',
          pipeline_type: 'int',
          verify: '^[1-9][0-9]*$',
          pattern_msg: 'Must be positive integer',
        },
        {
          name: 'max_duration_minutes',
          default: '',
          pipeline_type: 'int',
          verify: '^[1-9][0-9]*$',
          pattern_msg: 'Must be positive integer',
        },
      ],
      pipeline_override: {
        Obsyc_CoastalFishing: {
          custom_action_param: {
            custom_target_catches: '{target_catches}',
            custom_max_duration_minutes: '{max_duration_minutes}',
          },
        },
      },
    },
  },
};

function makeTask(optionValues: SelectedTask['optionValues']): SelectedTask {
  return {
    id: 'task-1',
    taskName: 'fishing_coastal',
    enabled: true,
    expanded: true,
    optionValues,
  };
}

describe('inputOptionValidation & pipelineOverride for custom fishing stop', () => {
  it('skips nested input validation when custom stop switch is off (legacy config)', () => {
    const task = makeTask({
      CoastalFishing_MaxCatches: { type: 'select', caseName: '20' },
    });
    const violations = validateInstanceInputOptions([task], fishingInterface, 'petit_windows', 'default');
    expect(violations).toEqual([]);

    const overrides = JSON.parse(
      generateTaskPipelineOverride(task, fishingInterface, 'petit_windows', 'default'),
    );
    const merged = overrides[overrides.length - 1].Obsyc_CoastalFishing.custom_action_param;
    expect(merged.max_catches).toBe(20);
    expect(merged.custom_stop).toBe(false);
  });

  it('requires at least one field when custom stop is enabled', () => {
    const task = makeTask({
      CoastalFishing_CustomStop: { type: 'switch', value: true },
      CoastalFishing_CustomStopLimits: {
        type: 'input',
        values: { target_catches: '', max_duration_minutes: '   ' },
      },
    });
    const violations = validateInstanceInputOptions([task], fishingInterface, 'petit_windows', 'default');
    expect(violations).toHaveLength(1);
    expect(violations[0].kind).toBe('min_filled');
  });

  it('rejects 0, negative, decimal, and non-numeric values via verify regex', () => {
    for (const bad of ['0', '-5', '1.5', 'abc', '05']) {
      const task = makeTask({
        CoastalFishing_CustomStop: { type: 'switch', value: true },
        CoastalFishing_CustomStopLimits: {
          type: 'input',
          values: { target_catches: bad, max_duration_minutes: '30' },
        },
      });
      const violations = validateInstanceInputOptions([task], fishingInterface, 'petit_windows', 'default');
      expect(violations.some((v) => v.kind === 'pattern' && v.inputName === 'target_catches')).toBe(true);
    }
  });

  it('accepts single-field or dual-field positive integers and emits valid integer pipeline_override', () => {
    const task = makeTask({
      CoastalFishing_CustomStop: { type: 'switch', value: true },
      CoastalFishing_CustomStopLimits: {
        type: 'input',
        values: { target_catches: '13', max_duration_minutes: '' },
      },
    });
    expect(validateInstanceInputOptions([task], fishingInterface, 'petit_windows', 'default')).toEqual([]);

    const overrides = JSON.parse(
      generateTaskPipelineOverride(task, fishingInterface, 'petit_windows', 'default'),
    );
    const merged = overrides[overrides.length - 1].Obsyc_CoastalFishing.custom_action_param;
    expect(merged.custom_stop).toBe(true);
    expect(merged.custom_target_catches).toBe(13);
    expect(merged.custom_max_duration_minutes).toBe(0);
  });

  it('normalizes leading-zero or malformed int values safely without breaking JSON.parse', () => {
    const task = makeTask({
      CoastalFishing_CustomStop: { type: 'switch', value: true },
      CoastalFishing_CustomStopLimits: {
        type: 'input',
        values: { target_catches: '05', max_duration_minutes: '1.5' },
      },
    });
    const overrides = JSON.parse(
      generateTaskPipelineOverride(task, fishingInterface, 'petit_windows', 'default'),
    );
    const merged = overrides[overrides.length - 1].Obsyc_CoastalFishing.custom_action_param;
    expect(merged.custom_target_catches).toBe(5);
    expect(merged.custom_max_duration_minutes).toBe(0);
  });
});
