import i18n from '@/i18n';

export const FISHING_MODES = ['coastal', 'bazaar_bridge', 'inland_lake', 'six_ponds', 'spot', 'assist'] as const;
export type FishingMode = typeof FISHING_MODES[number];

export function isFishingMode(raw: unknown): raw is FishingMode {
  return FISHING_MODES.some(mode => mode === raw);
}

export interface FishingModeBucket {
  sessions: number;
  completed: number;
  casts: number;
  catches: number;
  gold_catches: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches: number;
  unidentified_catches: number;
  eats: number;
  escaped: number;
  timeouts: number;
  duration_secs: number;
  last_run_at?: string | null;
}

export interface FishingHourlyBucket {
  catches: number;
  active_secs: number;
}

export interface FishingLastCatch {
  time: string;
  name: string;
  rarity?: string | null;
  radiant?: boolean;
  cast_no?: number;
}

export interface FishingSessionEntry {
  id: string;
  session_id: string;
  revision?: number;
  mode: FishingMode | string;
  started_at: string;
  updated_at?: string | null;
  ended_at?: string | null;
  duration_secs: number;
  status: 'running' | 'completed' | 'stopped' | 'interrupted' | string;
  stop_reason?: string;
  casts: number;
  catches: number;
  gold_catches: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches: number;
  unidentified_catches?: number;
  eats: number;
  escaped: number;
  timeouts: number;
  red_pauses?: number;
  record_harvest?: boolean;
  fish?: Record<string, number>;
  fish_rarity?: Record<string, string>;
  radiant_fish?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: FishingLastCatch | null;
  meta?: Record<string, unknown>;
  app_version?: string | null;
}

export interface FishingDaySummary {
  sessions?: number;
  completed_sessions?: number;
  casts?: number;
  catches?: number;
  gold_catches?: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches?: number;
  unidentified_catches?: number;
  eats?: number;
  escaped?: number;
  timeouts?: number;
  duration_secs?: number;
  by_mode?: Record<string, FishingModeBucket>;
}

export interface FishingDayDoc {
  summary?: FishingDaySummary;
  fish?: Record<string, number>;
  fish_rarity?: Record<string, string>;
  radiant_fish?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: FishingLastCatch | null;
  sessions?: FishingSessionEntry[];
}

export interface FishingTotals {
  first_recorded_at?: string | null;
  active_days: number;
  total_sessions: number;
  completed_sessions: number;
  total_casts: number;
  total_catches: number;
  total_gold_catches: number;
  total_purple_catches?: number;
  total_gold_rarity_catches?: number;
  total_radiant_catches?: number;
  total_new_catches: number;
  total_unidentified_catches: number;
  total_eats: number;
  total_escaped: number;
  total_timeouts: number;
  total_duration_secs: number;
  best_catches_per_hour: number;
  fish?: Record<
    string,
    {
      count: number;
      last_caught_at?: string | null;
      rarity?: string | null;
      radiant_count?: number;
    }
  >;
  by_mode?: Record<string, FishingModeBucket>;
}

export interface FishingStatsAccount {
  key: string;
  uid?: string | null;
  label: string;
  days_count: number;
  updated_at?: string | null;
}

export interface FishingStatsResponse {
  selected_key: string;
  multi_account_enabled?: boolean;
  accounts: FishingStatsAccount[];
  stats: {
    schema_version: number;
    scope: string;
    account_key: string;
    updated_at?: string | null;
    totals?: FishingTotals;
    days: Record<string, FishingDayDoc>;
  };
}

/** Return a display-safe catch rate, rounded to the requested decimal places. */
export function calculateCatchRatePct(
  catches: number,
  casts: number,
  decimalPlaces = 0,
): number {
  if (casts <= 0) return 0;
  const scale = 10 ** Math.max(0, Math.floor(decimalPlaces));
  return Math.min(100, Math.round((catches / casts) * 100 * scale) / scale);
}

export function isHourlyCatchSample(catches: number, durationSecs: number): boolean {
  return Number.isSafeInteger(catches) && catches > 0
    && Number.isSafeInteger(durationSecs) && durationSecs >= 30;
}

export function calcCatchesPerHour(catches: number, durationSecs: number): number {
  if (!isHourlyCatchSample(catches, durationSecs)) return 0;
  // Round once in integer tenths even when the scaled count exceeds 2^53.
  const seconds = BigInt(durationSecs);
  return Number((BigInt(catches) * 36_000n + seconds / 2n) / seconds) / 10;
}

export function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  if (safe < 60) return i18n.t('stats.fishing.duration.seconds', { n: safe });
  const totalMinutes = Math.max(1, Math.round(safe / 60));
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  if (hours === 0) return i18n.t('stats.fishing.duration.minutes', { n: minutes });
  if (minutes === 0) return i18n.t('stats.fishing.duration.hours', { n: hours });
  return i18n.t('stats.fishing.duration.hoursMinutes', { h: hours, m: minutes });
}
