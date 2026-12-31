/**
 * 独立调试悬浮窗（Debug HUD Overlay）纯数据模型与格式化工具
 */
import i18n from '@/i18n';

function hudLabel(key: string, options?: Record<string, unknown>): string {
  return options ? i18n.t(key, options) : i18n.t(key);
}

export interface DebugTimerPayload {
  label?: string;
  elapsed_s?: number;
  timeout_s?: number | null;
}

export interface DebugPatrolPayload {
  profile?: string;
  ocean_side?: string;
  sprinting?: boolean;
  ocean_ratio?: number;
  ahead_water?: number;
  stall_ticks?: number;
  stall_streak?: number;
  recovery?: string | null;
}

export interface DebugFishShadowPayload {
  state?: string;
  x?: number;
  y?: number;
  dist_px?: number;
  area_px?: number;
  is_gold?: boolean;
  source?: string;
  reticle_state?: string;
  reticle_xy?: [number, number];
  retreat_reason?: string | null;
  cooldown_s?: number;
}

export interface DebugBitePayload {
  elapsed_s?: number;
  timeout_s?: number;
  cc_score?: number;
  sq_score?: number;
  scale?: number;
  fish_present?: boolean;
  miss_streak?: number;
  tab_streak?: number;
  hit?: boolean;
}

export interface DebugReelPayload {
  line_state?: string;
  lmb_down?: boolean;
  red_pauses?: number;
  line_locked?: boolean;
  hdr_guard?: boolean;
  bg_ignored?: number;
  tab_streak?: number;
  red_clear_streak?: number;
  elapsed_s?: number;
  timeout_s?: number;
  red_seg?: [number, number, number, number];
  outcome?: string | null;
}

export interface DebugFishingPayload {
  cast_no?: number;
  catches?: number;
  patrol?: DebugPatrolPayload;
  fish_shadow?: DebugFishShadowPayload;
  bite?: DebugBitePayload;
  reel?: DebugReelPayload;
}

export interface DebugTelemetryState {
  v?: number;
  kind?: 'state';
  ts?: string;
  seq?: number;
  pid?: number;
  action?: string;
  node?: string;
  running?: boolean;
  outcome?: string | null;
  category?: string;
  mode?: string | null;
  phase?: string;
  phase_label?: string;
  detail?: string;
  timer?: DebugTimerPayload | null;
  fishing?: DebugFishingPayload | null;
  extra?: Record<string, unknown>;
}

export type DebugLogLevel = 'error' | 'warning' | 'success' | 'focus' | 'info' | 'agent' | 'detail';

export interface DebugLogItem {
  id: string;
  ts: string;
  timeLabel: string;
  level: DebugLogLevel;
  detail: boolean;
  action?: string;
  message: string;
  source: 'agent' | 'ui';
}

export interface TimeoutProgressView {
  label: string;
  elapsedText: string;
  timeoutText: string;
  pct: number;
  tone: 'normal' | 'warn' | 'danger';
}

export interface ReelLineBadgeView {
  label: string;
  tone: 'safe' | 'danger' | 'warn' | 'muted';
  pulse: boolean;
}

const FISHING_MODE_LABELS: Record<string, string> = {
  coastal: 'chrome.debugHud.modeCoastal',
  bazaar_bridge: 'chrome.debugHud.modeBridge',
  inland_lake: 'chrome.debugHud.modeLake',
  six_ponds: 'chrome.debugHud.modeSixPonds',
  assist: 'chrome.debugHud.modeAssist',
  spot: 'chrome.debugHud.modeSpot',
};

const FISH_SHADOW_STATE_LABELS: Record<string, string> = {
  searching: 'chrome.debugHud.shadowSearching',
  cooldown: 'chrome.debugHud.shadowCooldown',
  spotted: 'chrome.debugHud.shadowSpotted',
  verifying: 'chrome.debugHud.shadowVerifying',
  aiming: 'chrome.debugHud.shadowAiming',
  locked: 'chrome.debugHud.shadowLocked',
  lost: 'chrome.debugHud.shadowLost',
  retreating: 'chrome.debugHud.shadowRetreating',
};

const OUTCOME_LABELS: Record<string, string> = {
  completed: 'chrome.debugHud.outcomeCompleted',
  finished: 'chrome.debugHud.outcomeFinished',
  stopped: 'chrome.debugHud.outcomeStopped',
  failed: 'chrome.debugHud.outcomeFailed',
  exception: 'chrome.debugHud.outcomeException',
  caught: 'chrome.debugHud.outcomeCaught',
  new_catch: 'chrome.debugHud.outcomeNewCatch',
  timeout: 'chrome.debugHud.outcomeTimeout',
  focus_lost: 'chrome.debugHud.outcomeFocus',
  network_recovered: 'chrome.debugHud.outcomeNetOk',
  network_failed: 'chrome.debugHud.outcomeNetFail',
};

/** 始终提取 HH:MM:SS.mmm（与时区无关，优先保留源字符串本地时刻片段） */
export function formatDebugTimeLabel(iso?: string): string {
  if (!iso) return '--:--:--';
  const match = iso.match(/T(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)/);
  if (match) return match[1];
  const plain = iso.match(/(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)/);
  if (plain) return plain[1];
  const ms = Date.parse(iso);
  if (Number.isNaN(ms)) return '--:--:--';
  const dt = new Date(ms);
  return `${String(dt.getHours()).padStart(2, '0')}:${String(dt.getMinutes()).padStart(2, '0')}:${String(dt.getSeconds()).padStart(2, '0')}`;
}

export function formatFishingModeLabel(mode?: string | null): string {
  if (!mode) return hudLabel('chrome.debugHud.modeGeneric');
  const key = FISHING_MODE_LABELS[mode];
  return key ? hudLabel(key) : mode;
}

export function formatFishShadowState(state?: string | null): string {
  if (!state) return hudLabel('chrome.debugHud.shadowIdle');
  const key = FISH_SHADOW_STATE_LABELS[state];
  return key ? hudLabel(key) : state;
}

export function formatOutcomeLabel(outcome?: string | null): string {
  if (!outcome) return '';
  const key = OUTCOME_LABELS[outcome];
  return key ? hudLabel(key) : outcome;
}

export function buildTimeoutProgress(timer?: DebugTimerPayload | null): TimeoutProgressView | null {
  if (!timer || typeof timer.elapsed_s !== 'number' || !Number.isFinite(timer.elapsed_s)) {
    return null;
  }
  const elapsed = Math.max(0, timer.elapsed_s);
  const timeout =
    typeof timer.timeout_s === 'number' && Number.isFinite(timer.timeout_s) && timer.timeout_s > 0
      ? timer.timeout_s
      : null;
  const pct = timeout ? Math.min(100, Math.max(0, Math.round((elapsed / timeout) * 1000) / 10)) : 0;
  const tone: TimeoutProgressView['tone'] =
    pct >= 85 ? 'danger' : pct >= 65 ? 'warn' : 'normal';
  return {
    label: timer.label?.trim() || hudLabel('chrome.debugHud.phaseTimeout'),
    elapsedText: `${elapsed.toFixed(1)}s`,
    timeoutText: timeout ? `${timeout.toFixed(0)}s` : '--',
    pct,
    tone,
  };
}

export function classifyReelLineBadge(reel?: DebugReelPayload | null): ReelLineBadgeView {
  const st = reel?.line_state ?? '';
  switch (st) {
    case 'red_danger':
      return {
        label: reel?.lmb_down
          ? hudLabel('chrome.debugHud.reelRedPulse')
          : hudLabel('chrome.debugHud.reelRedRelease'),
        tone: 'danger',
        pulse: true,
      };
    case 'red_clearing':
      return {
        label: hudLabel('chrome.debugHud.reelRedClearing'),
        tone: 'warn',
        pulse: false,
      };
    case 'hdr_heartbeat':
      return {
        label: hudLabel('chrome.debugHud.reelHdr'),
        tone: 'warn',
        pulse: false,
      };
    case 'initial_lift':
      return {
        label: hudLabel('chrome.debugHud.reelLiftGuard'),
        tone: 'safe',
        pulse: false,
      };
    case 'safe_pull':
      return {
        label: hudLabel('chrome.debugHud.reelSafePull'),
        tone: 'safe',
        pulse: false,
      };
    case 'tab_confirm':
      return {
        label: hudLabel('chrome.debugHud.reelTabConfirm'),
        tone: 'safe',
        pulse: false,
      };
    case 'done':
      return {
        label: reel?.outcome
          ? hudLabel('chrome.debugHud.reelDoneOutcome', { outcome: formatOutcomeLabel(reel.outcome) })
          : hudLabel('chrome.debugHud.reelDone'),
        tone: reel?.outcome === 'timeout' || reel?.outcome === 'focus_lost' ? 'danger' : 'muted',
        pulse: false,
      };
    default:
      return {
        label: hudLabel('chrome.debugHud.reelIdle'),
        tone: 'muted',
        pulse: false,
      };
  }
}

export function normalizeIncomingLog(raw: unknown, fallbackIdx: number): DebugLogItem | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const message = typeof obj.message === 'string' ? obj.message.trim() : '';
  if (!message) return null;
  const ts =
    typeof obj.ts === 'string' && obj.ts
      ? obj.ts
      : typeof obj.timestamp === 'string' && obj.timestamp
        ? obj.timestamp
        : new Date().toISOString();
  const detail = Boolean(obj.detail);
  const rawLevel = typeof obj.level === 'string' ? obj.level : typeof obj.type === 'string' ? obj.type : '';
  let level: DebugLogLevel = detail ? 'detail' : 'agent';
  if (
    rawLevel === 'error' ||
    rawLevel === 'warning' ||
    rawLevel === 'success' ||
    rawLevel === 'focus' ||
    rawLevel === 'info' ||
    rawLevel === 'agent' ||
    rawLevel === 'detail'
  ) {
    level = detail && rawLevel === 'agent' ? 'detail' : rawLevel;
  }
  const source: 'agent' | 'ui' = obj.source === 'ui' ? 'ui' : 'agent';
  const seq = typeof obj.seq === 'number' ? obj.seq : fallbackIdx;
  const id = typeof obj.id === 'string' && obj.id ? obj.id : `${source}-${seq}-${ts}`;
  const action = typeof obj.action === 'string' && obj.action ? obj.action : undefined;
  return {
    id,
    ts,
    timeLabel: formatDebugTimeLabel(ts),
    level,
    detail,
    action,
    message,
    source,
  };
}

export function appendDebugLog(
  list: DebugLogItem[],
  incoming: DebugLogItem,
  maxItems = 200,
): DebugLogItem[] {
  // 避免同一条非 detail 文本在 UI 与 Agent 双渠道重复刷出（1.5 秒内完全相同文本去重）
  const tail = list.slice(-6);
  if (
    tail.some(
      (item) =>
        item.id === incoming.id ||
        (item.message === incoming.message && item.source !== incoming.source),
    )
  ) {
    return list;
  }
  const next = [...list, incoming];
  if (next.length > maxItems) {
    return next.slice(next.length - maxItems);
  }
  return next;
}

export function filterVisibleLogs(
  logs: DebugLogItem[],
  showDetailLogs: boolean,
  maxLines: number,
): DebugLogItem[] {
  const filtered = showDetailLogs ? logs : logs.filter((item) => !item.detail);
  const limit = Math.max(10, Math.min(200, Math.round(maxLines || 60)));
  return filtered.length > limit ? filtered.slice(filtered.length - limit) : filtered;
}

/** 生成一键可粘贴到 GitHub Issue / 开发群的纯文本排障快照 */
export function buildDiagnosticCopyText(
  state: DebugTelemetryState | null,
  logs: DebugLogItem[],
): string {
  const lines: string[] = ['=== Obsyc Debug HUD Snapshot ==='];
  if (state) {
    lines.push(
      `Action: ${state.action || '-'} (${formatFishingModeLabel(state.mode)}) | Running: ${state.running ? 'YES' : 'NO'}${state.outcome ? ` (${state.outcome})` : ''}`,
    );
    lines.push(`Phase: ${state.phase_label || state.phase || '-'} — ${state.detail || '-'}`);
    if (state.timer) {
      const tp = buildTimeoutProgress(state.timer);
      if (tp) {
        lines.push(`Timer: ${tp.label} ${tp.elapsedText} / ${tp.timeoutText} (${tp.pct}%)`);
      }
    }
    const f = state.fishing;
    if (f) {
      lines.push(`Fishing: cast=#${f.cast_no ?? 0}, catches=${f.catches ?? 0}`);
      if (f.patrol) {
        lines.push(
          `  Patrol: profile=${f.patrol.profile ?? '-'}, side=${f.patrol.ocean_side ?? '-'}, ocean=${Math.round((f.patrol.ocean_ratio ?? 0) * 100)}%, sprint=${Boolean(f.patrol.sprinting)}, stall_ticks=${f.patrol.stall_ticks ?? 0}, stall_streak=${f.patrol.stall_streak ?? 0}, recovery=${f.patrol.recovery ?? 'none'}`,
        );
      }
      if (f.fish_shadow) {
        lines.push(
          `  FishShadow: state=${f.fish_shadow.state ?? '-'}, xy=(${f.fish_shadow.x ?? '-'},${f.fish_shadow.y ?? '-'}), reticle=${f.fish_shadow.reticle_state ?? '-'}, retreat=${f.fish_shadow.retreat_reason ?? 'none'}, cd=${f.fish_shadow.cooldown_s ?? 0}s`,
        );
      }
      if (f.bite) {
        lines.push(
          `  Bite: elapsed=${(f.bite.elapsed_s ?? 0).toFixed(1)}s/${f.bite.timeout_s ?? '-'}s, hit=${Boolean(f.bite.hit)}, cc=${f.bite.cc_score ?? '-'}, sq=${f.bite.sq_score ?? '-'}, present=${f.bite.fish_present ?? '-'}`,
        );
      }
      if (f.reel) {
        lines.push(
          `  Reel: line=${f.reel.line_state ?? '-'}, lmb=${f.reel.lmb_down ? 'HOLD' : 'RELEASE'}, red_pauses=${f.reel.red_pauses ?? 0}, locked=${Boolean(f.reel.line_locked)}, hdr=${Boolean(f.reel.hdr_guard)}, elapsed=${(f.reel.elapsed_s ?? 0).toFixed(1)}s/${f.reel.timeout_s ?? '-'}s, outcome=${f.reel.outcome ?? '-'}`,
        );
      }
    }
  } else {
    lines.push('State: (idle / no telemetry yet)');
  }
  const recent = logs.slice(-25);
  if (recent.length > 0) {
    lines.push('--- Recent Logs ---');
    for (const item of recent) {
      lines.push(`[${item.timeLabel}][${item.level.toUpperCase()}] ${item.message}`);
    }
  }
  return lines.join('\n');
}
