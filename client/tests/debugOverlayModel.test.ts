import { describe, expect, it } from 'vitest';
import i18n from '@/i18n';
import {
  defaultDebugOverlaySettings,
  normalizeDebugOverlaySettings,
} from '@/types/config';
import {
  appendDebugLog,
  buildDiagnosticCopyText,
  buildTimeoutProgress,
  classifyReelLineBadge,
  filterVisibleLogs,
  formatDebugTimeLabel,
  normalizeIncomingLog,
  type DebugTelemetryState,
} from '@/utils/debugOverlayModel';

describe('debugOverlayModel', () => {
  it('keeps independent desktop and game coordinates, including negative monitors', () => {
    const config = normalizeDebugOverlaySettings({
      placementMode: 'desktop', desktopPosition: 'custom', desktopCustomX: -1250.6,
      desktopCustomY: 0, position: 'custom', customX: 130, customY: 80,
    });
    expect(config).toMatchObject({ desktopPosition: 'custom', desktopCustomX: -1251, desktopCustomY: 0,
      position: 'custom', customX: 130, customY: 80 });
    expect(normalizeDebugOverlaySettings({ ...config, desktopCustomY: NaN }).desktopPosition).toBe('top-center');
  });

  it('normalizes independent debugOverlay settings with safe bounds', () => {
    expect(normalizeDebugOverlaySettings({ antiCapture: false }).antiCapture).toBe(false);
    expect(normalizeDebugOverlaySettings(undefined)).toEqual(defaultDebugOverlaySettings);
    expect(
      normalizeDebugOverlaySettings({
        enabled: true,
        showMode: 'whenRunning',
        position: 'bottom-left',
        opacity: 10,
        maxLogLines: 999,
        showDetailLogs: false,
        clickThroughLocked: true,
      }),
    ).toEqual({
      enabled: true,
      island: false,
      islandMode: 'full',
      placementMode: 'game',
      desktopPosition: 'top-center',
      desktopCustomX: undefined,
      desktopCustomY: undefined,
      showMode: 'whenRunning',
      position: 'bottom-left',
      customX: undefined,
      customY: undefined,
      collapsed: false,
      clickThroughLocked: true,
      antiCapture: true,
      opacity: 35,
      showDetailLogs: false,
      maxLogLines: 200,
    });
  });

  it('migrates legacy preferences and preserves the four display modes', () => {
    expect(normalizeDebugOverlaySettings({ islandAutoHide: true }).islandMode).toBe('full');
    expect(normalizeDebugOverlaySettings({ islandAutoHide: true })).not.toHaveProperty('islandAutoHide');
    expect(normalizeDebugOverlaySettings({ collapsed: true }).islandMode).toBe('summary');
    for (const islandMode of ['auto', 'hover', 'summary', 'full'] as const) {
      expect(normalizeDebugOverlaySettings({ islandMode }).islandMode).toBe(islandMode);
    }
  });

  it('keeps old settings in classic mode unless explicitly enabled', () => {
    expect(normalizeDebugOverlaySettings({ enabled: true }).island).toBe(false);
    expect(normalizeDebugOverlaySettings({ island: true }).island).toBe(true);
  });

  it('computes timeout progress percentages and warning/danger tones', () => {
    expect(buildTimeoutProgress(null)).toBeNull();
    expect(
      buildTimeoutProgress({ label: '等咬钩超时', elapsed_s: 10, timeout_s: 25 }),
    ).toEqual({
      label: '等咬钩超时',
      elapsedText: '10.0s',
      timeoutText: '25s',
      pct: 40,
      tone: 'normal',
    });
    expect(
      buildTimeoutProgress({ label: '等咬钩超时', elapsed_s: 18, timeout_s: 25 })?.tone,
    ).toBe('warn');
    expect(
      buildTimeoutProgress({ label: '收线超时', elapsed_s: 42, timeout_s: 45 })?.tone,
    ).toBe('danger');
  });

  it('classifies white/red line and HDR heartbeat reel badges accurately', () => {
    expect(
      classifyReelLineBadge({ line_state: 'safe_pull', lmb_down: true }),
    ).toEqual({
      label: i18n.t('chrome.debugHud.reelSafePull'),
      tone: 'safe',
      pulse: false,
    });

    expect(
      classifyReelLineBadge({ line_state: 'red_danger', lmb_down: false }),
    ).toEqual({
      label: i18n.t('chrome.debugHud.reelRedRelease'),
      tone: 'danger',
      pulse: true,
    });

    expect(
      classifyReelLineBadge({ line_state: 'hdr_heartbeat', lmb_down: false }).tone,
    ).toBe('warn');

    expect(
      classifyReelLineBadge({ line_state: 'done', outcome: 'timeout' }).tone,
    ).toBe('danger');
  });

  it('extracts timezone-independent timestamps, deduplicates cross-source logs, and filters detail logs', () => {
    expect(formatDebugTimeLabel('2026-12-10T18:25:09.123+08:00')).toBe('18:25:09.123');

    const a = normalizeIncomingLog(
      {
        seq: 1,
        ts: '2026-12-10T18:25:09.123+08:00',
        detail: false,
        message: '第 1 竿开始抛竿',
        source: 'agent',
      },
      1,
    )!;
    const dupFromUi = normalizeIncomingLog(
      {
        id: 'ui-1',
        ts: '2026-12-10T18:25:09.200+08:00',
        level: 'agent',
        detail: false,
        message: '第 1 竿开始抛竿',
        source: 'ui',
      },
      2,
    )!;
    const dtl = normalizeIncomingLog(
      {
        seq: 2,
        ts: '2026-12-10T18:25:10.050+08:00',
        detail: true,
        message: '落点实线命中鱼影 (cov=0.91)',
        source: 'agent',
      },
      3,
    )!;

    let list = appendDebugLog([], a);
    list = appendDebugLog(list, dupFromUi);
    list = appendDebugLog(list, dtl);

    expect(list).toHaveLength(2);
    expect(filterVisibleLogs(list, true, 60)).toHaveLength(2);
    expect(filterVisibleLogs(list, false, 60)).toHaveLength(1);
  });

  it('builds a complete diagnostic text snapshot for developers', () => {
    const state: DebugTelemetryState = {
      action: 'Obsyc_CoastalFishing',
      mode: 'coastal',
      running: false,
      outcome: 'stopped',
      phase: 'reeling',
      phase_label: '收线控线中',
      detail: '红线预警 · 松手泄压 #2',
      timer: { label: '收线超时', elapsed_s: 12.4, timeout_s: 45 },
      fishing: {
        cast_no: 8,
        catches: 7,
        patrol: {
          profile: 'contour_2d',
          ocean_side: 'left',
          ocean_ratio: 0.36,
          sprinting: false,
          stall_ticks: 0,
          stall_streak: 1,
          recovery: '内陆轻绕',
        },
        fish_shadow: {
          state: 'locked',
          x: 612,
          y: 280,
          reticle_state: 'hit',
        },
        bite: { elapsed_s: 6.2, timeout_s: 25, hit: true, cc_score: 0.88, sq_score: 0.91 },
        reel: {
          line_state: 'red_danger',
          lmb_down: false,
          red_pauses: 2,
          line_locked: true,
          hdr_guard: false,
          elapsed_s: 12.4,
          timeout_s: 45,
          outcome: 'timeout',
        },
      },
    };
    const log = normalizeIncomingLog(
      { seq: 10, ts: '2026-12-10T18:26:00.100+08:00', detail: true, message: '红线控线 #2' },
      1,
    )!;

    const snap = buildDiagnosticCopyText(state, [log]);
    expect(snap).toContain('Obsyc_CoastalFishing');
    expect(snap).toContain('stall_streak=1');
    expect(snap).toContain('line=red_danger');
    expect(snap).toContain('lmb=RELEASE');
    expect(snap).toContain('[18:26:00.100][DETAIL] 红线控线 #2');
  });
});
