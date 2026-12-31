// Both the task editor and the runtime supply the same option map. Other
// options (including credentials and controller state) are irrelevant here.
type IntervalOption = {
  type: string;
  value?: boolean;
  values?: { minutes?: string };
};

const INTERVAL_NOTIFY_SPECS = [
  {
    taskName: 'tree_chopping',
    toggleKey: 'TreeChopping_IntervalNotify',
    minutesKey: 'TreeChopping_IntervalMinutes',
    mode: 'tree_chopping' as const,
  },
  {
    taskName: 'fishing_coastal',
    toggleKey: 'CoastalFishing_IntervalNotify',
    minutesKey: 'CoastalFishing_IntervalMinutes',
    mode: 'coastal' as const,
  },
  {
    taskName: 'fishing_inland_lake',
    toggleKey: 'InlandLakeFishing_IntervalNotify',
    minutesKey: 'InlandLakeFishing_IntervalMinutes',
    mode: 'inland_lake' as const,
  },
  {
    taskName: 'fishing_bazaar_bridge',
    toggleKey: 'BazaarFishing_IntervalNotify',
    minutesKey: 'BazaarFishing_IntervalMinutes',
    mode: 'bazaar_bridge' as const,
  },
  {
    taskName: 'six_fishing',
    toggleKey: 'SixFishing_IntervalNotify',
    minutesKey: 'SixFishing_IntervalMinutes',
    mode: 'six_ponds' as const,
  },
] as const;

type ProgressSpec = (typeof INTERVAL_NOTIFY_SPECS)[number];

export function taskProgressSpec(taskName: string) {
  return INTERVAL_NOTIFY_SPECS.find(spec => spec.taskName === taskName);
}

// An invalid value pauses progress just like a disabled interval, but needs a different hint.
export function taskInterval(options: Readonly<Record<string, IntervalOption>>, spec: ProgressSpec) {
  if (spec.taskName === 'six_fishing' && options.SixFishing_RouteOnly?.value === true) return 'off';
  const toggle = options[spec.toggleKey];
  if (toggle?.value !== true) return 'off';
  const input = options[spec.minutesKey];
  const raw = input?.values?.minutes;
  const value = raw === undefined ? '30' : raw;
  if (spec.taskName === 'tree_chopping') {
    if (input !== undefined && (!input?.values || typeof input.values !== 'object' || Array.isArray(input.values))) return 'invalid';
    return typeof value === 'string' && /^[1-9][0-9]{0,3}$/.test(value) ? Number(value) : 'invalid';
  }
  // Mirror FishingMode::interval in obsyc-app, including legacy zero padding.
  const minutes = typeof value === 'string' && /^\+?[0-9]+$/.test(value) ? Number(value) : 0;
  return minutes >= 1 && minutes <= 9999 ? minutes : 'invalid';
}
