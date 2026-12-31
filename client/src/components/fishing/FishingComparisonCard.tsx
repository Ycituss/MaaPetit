import { useAppStore } from '@/stores/appStore';
import { useStatsTab } from '@/hooks/useStatsTab';
import { useMemo, useState } from 'react';
import clsx from 'clsx';
import { useTranslation } from 'react-i18next';
import {
  ArrowDownRight,
  ArrowUpRight,
  Crown,
  GitCompareArrows,
  Layers,
  Minus,
} from 'lucide-react';

import {
  FISHING_MODES,
  formatDuration,
  type FishingMode,
  type FishingStatsResponse,
} from '@/utils/fishingStats';
import {
  buildSessionPairComparison,
  buildVersionComparison,
  computeWeightedAverageCph,
  extractComparableSessions,
  formatAppVersionTag,
  LEGACY_VERSION_KEY,
  type ComparableFishingSession,
  type SessionComparisonMetric,
} from '@/utils/fishingComparison';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { formatChartDecimal } from '@/utils/fishingDashboard';
import { Segmented, type SegmentedOption } from '@/components/ui/Segmented';
import { FishingComparisonChart } from './FishingComparisonChart';

type ModeFilterKey = 'all' | FishingMode;

function DeltaBadge({
  value,
  unit = '%',
  invert = false,
}: {
  value: number | null;
  unit?: '%' | 'pt';
  invert?: boolean;
}) {
  if (value === null || !Number.isFinite(value)) {
    return (
      <span className="inline-flex items-center rounded-full bg-bg-tertiary px-2 py-0.5 text-caption font-medium text-text-muted tabular-nums">
        —
      </span>
    );
  }
  const nearZero = Math.abs(value) < 0.05;
  const good = invert ? value < 0 : value > 0;
  const sign = value > 0 ? '+' : '';
  const suffix = unit === 'pt' ? 'pp' : '%';
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 text-caption font-bold tabular-nums',
        nearZero
          ? 'bg-bg-tertiary text-text-secondary'
          : good
            ? 'bg-[var(--color-success-bg)] text-success'
            : 'bg-[var(--color-error-bg)] text-error',
      )}
    >
      {nearZero ? (
        <Minus className="h-3 w-3" />
      ) : value > 0 ? (
        <ArrowUpRight className="h-3 w-3" />
      ) : (
        <ArrowDownRight className="h-3 w-3" />
      )}
      {sign}
      {formatChartDecimal(value)}
      {suffix}
    </span>
  );
}

export function FishingComparisonCard({
  data,
}: {
  data: FishingStatsResponse | null;
}) {
  const { t, i18n } = useTranslation();
  const lang = i18n.language || 'zh-CN';
  const num = (v: number) => Math.round(v).toLocaleString(lang);
  const TC = (key: string, vars?: Record<string, unknown>) =>
    t(`stats.fishing.compare.${key}`, vars);
  const modeShort = (mode: FishingMode) =>
    t(`stats.fishing.modes.${mode}.shortLabel`);

  const [tab, setTab] = useStatsTab('comparison', ['sessions', 'versions'], 'sessions');
  const [modeFilter, setModeFilter] = useState<ModeFilterKey>('all');
  const [selectedAId, setSelectedAId] = useState<string | null>(null);
  const [selectedBId, setSelectedBId] = useState<string | null>(null);

  const server = useAppStore(state => state.gameServer);
  const allUnfiltered = useMemo(
    () => extractComparableSessions(data, { modeFilter: 'all' }, server),
    [data, server],
  );
  const hasSpot = useMemo(
    () => allUnfiltered.some((s) => s.mode === 'spot'),
    [allUnfiltered],
  );

  const sessions = useMemo(
    () => extractComparableSessions(data, { modeFilter }, server),
    [data, modeFilter, server],
  );
  const avgCph = useMemo(() => computeWeightedAverageCph(sessions), [sessions]);
  const recentSessions = useMemo(() => sessions.slice(0, 12).reverse(), [sessions]);
  const versionRows = useMemo(() => buildVersionComparison(sessions), [sessions]);

  const sessionA: ComparableFishingSession | null = useMemo(() => {
    if (sessions.length === 0) return null;
    if (selectedAId) {
      const found = sessions.find((s) => s.id === selectedAId);
      if (found) return found;
    }
    return sessions[0];
  }, [sessions, selectedAId]);

  const sessionB: ComparableFishingSession | null = useMemo(() => {
    if (sessions.length < 2) return null;
    if (selectedBId) {
      const found = sessions.find((s) => s.id === selectedBId && s.id !== sessionA?.id);
      if (found) return found;
    }
    return sessions.find((s) => s.id !== sessionA?.id) ?? null;
  }, [sessions, selectedBId, sessionA?.id]);

  const bestSession = useMemo(() => {
    let best: ComparableFishingSession | null = null;
    for (const s of sessions) {
      if (s.id === sessionA?.id) continue;
      if (!best || s.cph > best.cph) best = s;
    }
    return best;
  }, [sessions, sessionA?.id]);

  const pair = useMemo(
    () => (sessionA && sessionB ? buildSessionPairComparison(sessionA, sessionB) : null),
    [sessionA, sessionB],
  );

  const maxVerCph = useMemo(() => {
    const peak = versionRows.reduce((m, r) => Math.max(m, r.avgCph), 10);
    return Math.max(10, peak);
  }, [versionRows]);

  const formatVersionLabel = (versionKey: string, appVersion: string | null) =>
    versionKey === LEGACY_VERSION_KEY
      ? TC('legacyVersion')
      : formatAppVersionTag(appVersion);

  const formatSessionOption = (s: ComparableFishingSession) => {
    const ver = s.appVersion ? ` · ${formatAppVersionTag(s.appVersion)}` : '';
    const rate = s.cph > 0 ? ` · ${TC('rateShort', { n: formatChartDecimal(s.cph) })}` : '';
    return `${s.compactLabel} · ${modeShort(s.mode)}${ver}${rate}`;
  };

  const formatMetricValue = (m: SessionComparisonMetric, value: number) => {
    switch (m.key) {
      case 'cph':
        return value > 0 ? TC('rateShort', { n: formatChartDecimal(value) }) : '—';
      case 'catchRatePct':
      case 'failRatePct':
        return `${formatChartDecimal(value)}%`;
      case 'revenuePerHour':
        return value > 0 ? `≈${num(value)}` : '—';
      case 'catches':
        return TC('catchesShort', { n: num(value) });
      case 'durationMins':
        return formatDuration(Math.round(value * 60));
    }
  };

  if (allUnfiltered.length === 0) {
    return null;
  }

  const modeFilterOptions: SegmentedOption<ModeFilterKey>[] = [
    { value: 'all', label: TC('allModes') },
    ...FISHING_MODES.filter(mode => mode !== 'spot' || hasSpot)
      .map(value => ({ value, label: modeShort(value) })),
  ];

  return (
    <section className="mp-card mp-fish-card flex flex-col shrink-0">
      <div className="mp-card-head flex-wrap gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {tab === 'sessions' ? (
            <GitCompareArrows className="h-4 w-4 shrink-0 text-accent" />
          ) : (
            <Layers className="h-4 w-4 shrink-0 text-accent" />
          )}
          <div className="min-w-0">
            <h2 className="mp-card-title">{TC('title')}</h2>
            <p className="text-caption text-text-muted">{TC('subtitle')}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Segmented
            ariaLabel={TC('tabLabel')}
            value={tab}
            onChange={setTab}
            options={
              [
                { value: 'sessions', label: TC('tabSessions') },
                { value: 'versions', label: TC('tabVersions') },
              ] as const
            }
          />
          <Segmented
            semantic="toggle"
            ariaLabel={TC('modeFilterLabel')}
            value={modeFilter}
            onChange={setModeFilter}
            options={modeFilterOptions}
          />
        </div>
      </div>

      <div className="p-4 space-y-4">
        {tab === 'sessions' ? (
          sessions.length === 0 ? (
            <div className="rounded-xl border border-dashed border-border bg-bg-canvas/70 px-4 py-8 text-center text-xs text-text-muted">
              {TC('emptySessions')}
            </div>
          ) : (
            <>
              <FishingComparisonChart
                sessions={recentSessions}
                avgCph={avgCph}
                sessionAId={sessionA?.id ?? null}
                sessionBId={sessionB?.id ?? null}
                onSelectSessionB={setSelectedBId}
                formatSessionOption={formatSessionOption}
              />

              {/* A vs B 双场次深度对比 */}
              {pair ? (
                <div className="rounded-xl border border-border bg-bg-canvas/75 p-3.5 space-y-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="flex items-center gap-1.5 min-w-0 flex-1">
                      <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-[var(--color-blue-bg)] text-xs font-extrabold text-[var(--color-blue-text)]">
                        A
                      </span>
                      <SelectDropdown
                        ariaLabel={TC('selectA')}
                        value={sessionA!.id}
                        onChange={(val) => {
                          setSelectedAId(val);
                          if (val === selectedBId) setSelectedBId(null);
                        }}
                        minMenuWidth={280}
                        className="min-w-[200px] flex-1"
                        triggerClassName="mp-control-sm"
                        options={sessions.slice(0, 30).map((s) => ({
                          value: s.id,
                          label: formatSessionOption(s),
                        }))}
                      />
                    </div>

                    <span className="text-xs font-extrabold text-text-muted px-1">VS</span>

                    <div className="flex items-center gap-1.5 min-w-0 flex-1">
                      <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-[var(--color-purple-bg)] text-xs font-extrabold text-[var(--color-purple-text)]">
                        B
                      </span>
                      <SelectDropdown
                        ariaLabel={TC('selectB')}
                        value={sessionB!.id}
                        onChange={setSelectedBId}
                        minMenuWidth={280}
                        className="min-w-[200px] flex-1"
                        triggerClassName="mp-control-sm"
                        options={sessions
                          .slice(0, 30)
                          .filter((s) => s.id !== sessionA!.id)
                          .map((s) => ({
                            value: s.id,
                            label: formatSessionOption(s),
                          }))}
                      />
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedAId(sessions[0]?.id ?? null);
                          setSelectedBId(sessions[1]?.id ?? null);
                        }}
                        className="mp-btn mp-btn-sm"
                      >
                        {TC('quickPrev')}
                      </button>
                      {bestSession && (
                        <button
                          type="button"
                          onClick={() => setSelectedBId(bestSession.id)}
                          className="mp-btn mp-btn-sm"
                        >
                          {TC('quickBest')}
                        </button>
                      )}
                    </div>
                  </div>

                  {/* 6 项指标高对比双进度条网格 */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {pair.metrics.map((m) => (
                      <div
                        key={m.key}
                        className="rounded-xl border border-border bg-bg-elevated/85 px-3 py-2.5 space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-text-secondary">
                            {TC(`metrics.${m.key}`)}
                          </span>
                          <DeltaBadge
                            value={
                              m.key === 'catchRatePct' || m.key === 'failRatePct'
                                ? m.delta
                                : m.deltaPct
                            }
                            unit={
                              m.key === 'catchRatePct' || m.key === 'failRatePct' ? 'pt' : '%'
                            }
                            invert={m.lowerIsBetter}
                          />
                        </div>

                        <div className="space-y-1.5 text-xs tabular-nums">
                          <div className="flex items-center gap-2">
                            <span className="w-4 font-bold text-[var(--color-blue-text)]">A</span>
                            <div className="h-2 flex-1 overflow-hidden rounded-full bg-bg-tertiary">
                              <div
                                style={{ width: `${m.barPctA}%` }}
                                className="h-full rounded-full bg-[var(--color-blue-text)]"
                              />
                            </div>
                            <span
                              className={clsx(
                                'w-24 text-right font-bold',
                                m.better === 'a'
                                  ? 'text-[var(--color-blue-text)]'
                                  : 'text-text-primary',
                              )}
                            >
                              {formatMetricValue(m, m.valueA)}
                            </span>
                          </div>

                          <div className="flex items-center gap-2">
                            <span className="w-4 font-bold text-[var(--color-purple-text)]">B</span>
                            <div className="h-2 flex-1 overflow-hidden rounded-full bg-bg-tertiary">
                              <div
                                style={{ width: `${m.barPctB}%` }}
                                className="h-full rounded-full bg-purple"
                              />
                            </div>
                            <span
                              className={clsx(
                                'w-24 text-right font-semibold',
                                m.better === 'b'
                                  ? 'text-[var(--color-purple-text)]'
                                  : 'text-text-secondary',
                              )}
                            >
                              {formatMetricValue(m, m.valueB)}
                            </span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-border bg-bg-canvas/70 px-4 py-5 text-center text-xs text-text-muted">
                  {TC('needTwoSessions')}
                </div>
              )}
            </>
          )
        ) : versionRows.length === 0 ? (
          <div className="rounded-xl border border-dashed border-border bg-bg-canvas/70 px-4 py-8 text-center text-xs text-text-muted">
            {TC('emptyVersions')}
          </div>
        ) : (
          /* 版本对比视图 */
          <div className="space-y-3">
            {versionRows.length >= 2 && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-accent/30 bg-[var(--mp-accent-soft)] px-3.5 py-2.5 text-xs">
                <span className="font-semibold text-text-primary">
                  {TC('versionSummary', {
                    latest: formatVersionLabel(versionRows[0].versionKey, versionRows[0].appVersion),
                    prev: formatVersionLabel(versionRows[1].versionKey, versionRows[1].appVersion),
                  })}
                </span>
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="inline-flex items-center gap-1 text-text-secondary">
                    {TC('metrics.cph')}
                    <DeltaBadge value={versionRows[0].deltaCphPctVsPrev} />
                  </span>
                  <span className="inline-flex items-center gap-1 text-text-secondary">
                    {TC('metrics.catchRatePct')}
                    <DeltaBadge value={versionRows[0].deltaCatchRatePtsVsPrev} unit="pt" />
                  </span>
                  <span className="inline-flex items-center gap-1 text-text-secondary">
                    {TC('metrics.failRatePct')}
                    <DeltaBadge value={versionRows[0].deltaFailRatePtsVsPrev} unit="pt" invert />
                  </span>
                </div>
              </div>
            )}

            <div className="space-y-2.5">
              {versionRows.map((row, idx) => {
                const barWidth =
                  row.avgCph > 0 ? Math.max(8, Math.round((row.avgCph / maxVerCph) * 100)) : 4;
                const verLabel = formatVersionLabel(row.versionKey, row.appVersion);
                return (
                  <div
                    key={row.versionKey}
                    className={clsx(
                      'rounded-xl border p-3.5 space-y-2.5 tabular-nums',
                      idx === 0
                        ? 'border-accent/45 bg-[var(--mp-accent-soft)]/50'
                        : 'border-border bg-bg-canvas/75',
                    )}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-bold text-text-primary">{verLabel}</span>
                        {idx === 0 && (
                          <span className="mp-pill mp-pill-accent">{TC('latestBadge')}</span>
                        )}
                        {row.isBestCph && (
                          <span className="mp-pill mp-pill-gold inline-flex items-center gap-1">
                            <Crown className="h-3 w-3" />
                            {TC('bestBadge')}
                          </span>
                        )}
                        <span className="text-xs text-text-muted">
                          {TC('versionSample', {
                            sessions: num(row.sessionCount),
                            catches: num(row.totalCatches),
                            duration: formatDuration(row.totalDurationSecs),
                          })}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="text-base font-extrabold text-accent">
                          {row.avgCph > 0 ? TC('rateShort', { n: formatChartDecimal(row.avgCph) }) : '—'}
                        </span>
                        {row.deltaCphPctVsPrev !== null && (
                          <DeltaBadge value={row.deltaCphPctVsPrev} />
                        )}
                      </div>
                    </div>

                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                      <div
                        style={{ width: `${barWidth}%` }}
                        className={clsx(
                          'h-full rounded-full transition-[width] duration-300',
                          row.isBestCph
                            ? 'bg-gold'
                            : idx === 0
                              ? 'bg-accent'
                              : 'bg-purple/75',
                        )}
                      />
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                      <div className="rounded-lg bg-bg-elevated/80 px-2.5 py-1.5">
                        <div className="text-caption text-text-muted">{TC('bestSessionRate')}</div>
                        <div className="mt-0.5 font-bold text-text-primary">
                          {row.bestCph > 0 ? TC('rateShort', { n: formatChartDecimal(row.bestCph) }) : '—'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-bg-elevated/80 px-2.5 py-1.5">
                        <div className="text-caption text-text-muted">{TC('metrics.catchRatePct')}</div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-bold text-text-primary">
                          <span>{formatChartDecimal(row.catchRatePct)}%</span>
                          {row.deltaCatchRatePtsVsPrev !== null && (
                            <DeltaBadge value={row.deltaCatchRatePtsVsPrev} unit="pt" />
                          )}
                        </div>
                      </div>
                      <div className="rounded-lg bg-bg-elevated/80 px-2.5 py-1.5">
                        <div className="text-caption text-text-muted">{TC('metrics.failRatePct')}</div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-bold text-text-primary">
                          <span>{formatChartDecimal(row.failRatePct)}%</span>
                          {row.deltaFailRatePtsVsPrev !== null && (
                            <DeltaBadge value={row.deltaFailRatePtsVsPrev} unit="pt" invert />
                          )}
                        </div>
                      </div>
                      <div className="rounded-lg bg-bg-elevated/80 px-2.5 py-1.5">
                        <div className="text-caption text-text-muted">{TC('metrics.revenuePerHour')}</div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-bold text-text-primary">
                          <span>
                            {row.avgRevenuePerHour > 0 ? `≈${num(row.avgRevenuePerHour)}` : '—'}
                          </span>
                          {row.deltaRevPerHourPctVsPrev !== null && (
                            <DeltaBadge value={row.deltaRevPerHourPctVsPrev} />
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {versionRows.length === 1 && (
              <p className="text-center text-xs text-text-muted">{TC('singleVersionHint')}</p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
