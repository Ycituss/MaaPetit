import { useAppStore } from '@/stores/appStore';
import { useEffect, useMemo, useState } from 'react';
import clsx from 'clsx';
import { useTranslation } from 'react-i18next';
import i18n, { uiLanguage } from '@/i18n';
import { petitServerDayKey } from '@/stores/accountStateStore';
import {
  calcCatchesPerHour,
  formatDateTime,
  formatDuration,
  RadiantBadge,
} from '@/components/FishingReportPanel';
import { monthDaysList } from './ReportCalendarGrid';
import { HarvestCalendarCard } from './HarvestCalendarCard';
import { HarvestProfitCard } from './HarvestProfitCard';
import { HarvestSessionList } from './HarvestSessionList';
import { BeachcombingSummary } from '@/components/items/BeachcombingSummary';
import { Segmented } from '@/components/ui/Segmented';
import { raritySortRank } from '@/utils/fishRarity';
import {
  calcWeightedUnitPrice,
  formatDough,
  formatUnitDough,
  type FishingProfitSettings,
} from '@/utils/fishingProfit';
import { reconcileStaleRunningDays } from '@/utils/fishingSessionStatus';
import {
  countHarvestMapByRarity,
  estimateHarvestProfit,
  getHarvestSpeciesRarity,
  HARVEST_KIND_META,
  lookupHarvestPriceInfo,
  type HarvestDayDoc,
  type HarvestKind,
  type HarvestKindLedger,
} from '@/utils/harvestStats';
import { localizedCreatureName } from '@/catalog/handbookCreatures';

const HOUR_ORDER = [
  '06', '07', '08', '09', '10', '11', '12', '13',
  '14', '15', '16', '17', '18', '19', '20', '21',
  '22', '23', '00', '01', '02', '03', '04', '05',
] as const;



function formatDayHeading(dayKey: string): string {
  const [y, m, d] = dayKey.split('-').map(Number);
  if (!y || !m || !d) return dayKey;
  const weekday = new Intl.DateTimeFormat(uiLanguage(), { weekday: 'short', timeZone: 'UTC' }).format(
    new Date(Date.UTC(y, m - 1, d)),
  );
  return i18n.t('stats.harvest.report.dayHeading', { year: y, month: m, day: d, weekday });
}

function dayRarityCounts(
  day: HarvestDayDoc | undefined,
  kind: HarvestKind,
  knownRarity: Record<string, string>,
): { gold: number; purple: number; normal: number } {
  if (!day) return { gold: 0, purple: 0, normal: 0 };
  const mergedHint = day.species_rarity ? { ...knownRarity, ...day.species_rarity } : knownRarity;
  const fromNames = countHarvestMapByRarity(day.species, kind, mergedHint);
  const gold = Math.max(fromNames.gold, day.summary?.gold_rarity_catches ?? 0);
  const purple = Math.max(fromNames.purple, day.summary?.purple_catches ?? 0);
  const catches = day.summary?.catches ?? gold + purple + fromNames.normal;
  return {
    gold,
    purple,
    normal: Math.max(0, catches - gold - purple),
  };
}

export interface HarvestReportPanelProps {
  kind: HarvestKind;
  ledger: HarvestKindLedger | undefined;
  loading: boolean;
  error: string;
  monthKey: string;
  selectedDay: string;
  onSelectedDayChange: (next: string) => void;
  onNavigateAssist?: () => void;
  canOpenAssist?: boolean;
  profitSettings: FishingProfitSettings;
  onChangeProfitSettings: (next: FishingProfitSettings) => void;
}

export function HarvestReportPanel({
  kind,
  ledger,
  loading,
  error,
  monthKey,
  selectedDay,
  onSelectedDayChange,
  onNavigateAssist,
  canOpenAssist = false,
  profitSettings,
  onChangeProfitSettings,
}: HarvestReportPanelProps) {
  const { t, i18n: i18nInstance } = useTranslation();
  const lang = uiLanguage(i18nInstance.language);
  const kt = (key: string, options?: Record<string, unknown>) => t(`stats.harvest.kinds.${kind}.${key}`, options);
  const fmt = (value: number) => value.toLocaleString(lang);
  const server = useAppStore(state => state.gameServer);
  const todayKey = petitServerDayKey(Date.now(), server);
  const meta = HARVEST_KIND_META[kind];
  const daysMap = useMemo(() => reconcileStaleRunningDays(ledger?.days), [ledger?.days]);
  const [speciesFilter, setSpeciesFilter] = useState<string>('all');
  const [profitScope, setProfitScope] = useState<'day' | 'month'>('day');

  const monthDays = useMemo(() => monthDaysList(monthKey), [monthKey]);

  const knownRarity = useMemo(() => {
    const map: Record<string, string> = {};
    for (const [name, info] of Object.entries(ledger?.totals?.species ?? {})) {
      if (info?.rarity === 'gold' || info?.rarity === 'purple') {
        map[name] = info.rarity;
      }
    }
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, r] of Object.entries(dayDoc.species_rarity ?? {})) {
        if (r === 'gold' || (r === 'purple' && map[name] !== 'gold')) {
          map[name] = r;
        }
      }
    }
    return map;
  }, [daysMap, ledger?.totals?.species]);

  const availableSpecies = useMemo(() => {
    const totals = new Map<string, number>();
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, qty] of Object.entries(dayDoc.species ?? {})) {
        if (qty > 0) totals.set(name, (totals.get(name) ?? 0) + qty);
      }
    }
    return [...totals.entries()].sort((a, b) => {
      const ra = raritySortRank(getHarvestSpeciesRarity(a[0], kind, knownRarity[a[0]]));
      const rb = raritySortRank(getHarvestSpeciesRarity(b[0], kind, knownRarity[b[0]]));
      if (ra !== rb) return ra - rb;
      return (
        b[1] - a[1] ||
        localizedCreatureName(a[0], lang).localeCompare(localizedCreatureName(b[0], lang), lang)
      );
    });
  }, [daysMap, kind, knownRarity, lang]);

  useEffect(() => {
    if (!loading && speciesFilter !== 'all' && !availableSpecies.some(([name]) => name === speciesFilter)) {
      setSpeciesFilter('all');
    }
  }, [availableSpecies, loading, speciesFilter]);

  const monthStats = useMemo(() => {
    let catches = 0;
    let gold = 0;
    let purple = 0;
    let radiant = 0;
    let newCatches = 0;
    let durationSecs = 0;
    let activeDays = 0;
    let maxDayValue = 0;
    const monthSpecies: Record<string, number> = {};
    const monthRadiant: Record<string, number> = {};

    for (const day of monthDays) {
      const doc = daysMap[day];
      if (!doc) continue;
      const s = doc.summary ?? {};
      const dayCatches = s.catches ?? 0;
      if (dayCatches > 0 || (doc.sessions?.length ?? 0) > 0) {
        activeDays += 1;
      }
      const rc = dayRarityCounts(doc, kind, knownRarity);
      catches += dayCatches;
      gold += rc.gold;
      purple += rc.purple;
      radiant += s.radiant_catches ?? 0;
      newCatches += s.new_catches ?? 0;
      durationSecs += s.duration_secs ?? 0;
      const cellVal = speciesFilter === 'all' ? dayCatches : doc.species?.[speciesFilter] ?? 0;
      if (cellVal > maxDayValue) maxDayValue = cellVal;
      for (const [name, qty] of Object.entries(doc.species ?? {})) {
        if (qty > 0) monthSpecies[name] = (monthSpecies[name] ?? 0) + qty;
      }
      for (const [name, qty] of Object.entries(doc.radiant_species ?? {})) {
        if (qty > 0) monthRadiant[name] = (monthRadiant[name] ?? 0) + qty;
      }
    }

    return {
      catches,
      gold,
      purple,
      radiant,
      newCatches,
      durationSecs,
      activeDays,
      maxDayValue,
      monthSpecies,
      monthRadiant,
    };
  }, [daysMap, kind, knownRarity, monthDays, speciesFilter]);

  const activeDayDoc = daysMap[selectedDay];
  const daySummary = activeDayDoc?.summary;
  const dayCatches = daySummary?.catches ?? 0;
  const dayDuration = daySummary?.duration_secs ?? 0;
  const dayRadiant = daySummary?.radiant_catches ?? 0;
  const dayNew = daySummary?.new_catches ?? 0;
  const dayCph = calcCatchesPerHour(dayCatches, dayDuration);
  const dayRarity = useMemo(
    () => dayRarityCounts(activeDayDoc, kind, knownRarity),
    [activeDayDoc, kind, knownRarity],
  );

  const daySpeciesRows = useMemo(() => {
    const map = activeDayDoc?.species ?? {};
    const radMap = activeDayDoc?.radiant_species ?? {};
    return Object.entries(map)
      .filter(([, qty]) => qty > 0)
      .map(([name, qty]) => ({
        name,
        displayName: localizedCreatureName(name, lang),
        count: qty,
        rarity: getHarvestSpeciesRarity(
          name,
          kind,
          activeDayDoc?.species_rarity?.[name] ?? knownRarity[name],
        ),
        radiantCount: radMap[name] ?? 0,
      }))
      .sort((a, b) => {
        const ra = raritySortRank(a.rarity);
        const rb = raritySortRank(b.rarity);
        if (ra !== rb) return ra - rb;
        return b.count - a.count || a.displayName.localeCompare(b.displayName, lang);
      });
  }, [activeDayDoc, kind, knownRarity, lang]);

  const dayProfit = useMemo(
    () =>
      estimateHarvestProfit(
        kind,
        {
          species: activeDayDoc?.species,
          speciesRarity: activeDayDoc?.species_rarity ?? knownRarity,
          radiantSpecies: activeDayDoc?.radiant_species,
          unidentifiedCatches: daySummary?.unidentified_catches ?? 0,
          durationSecs: dayDuration,
        },
        profitSettings,
      ),
    [activeDayDoc, dayDuration, daySummary?.unidentified_catches, kind, knownRarity, profitSettings],
  );

  const monthProfit = useMemo(
    () =>
      estimateHarvestProfit(
        kind,
        {
          species: monthStats.monthSpecies,
          speciesRarity: knownRarity,
          radiantSpecies: monthStats.monthRadiant,
          durationSecs: monthStats.durationSecs,
        },
        profitSettings,
      ),
    [kind, knownRarity, monthStats, profitSettings],
  );

  const hourlyRows = useMemo(() => {
    const hourly = activeDayDoc?.hourly ?? {};
    return HOUR_ORDER.map((h) => ({
      hour: h,
      catches: hourly[h]?.catches ?? 0,
      activeSecs: hourly[h]?.active_secs ?? 0,
    })).filter((item) => item.catches > 0);
  }, [activeDayDoc?.hourly]);

  const maxHourlyCatches = useMemo(
    () => hourlyRows.reduce((mx, row) => Math.max(mx, row.catches), 0),
    [hourlyRows],
  );

  const sessions = useMemo(
    () => [...(activeDayDoc?.sessions ?? [])].reverse(),
    [activeDayDoc?.sessions],
  );

  const hasAnyDays = Object.keys(daysMap).length > 0;

  if (error) {
    return (
      <div className="rounded-md border border-error/30 bg-error/10 p-4 text-sm text-error">
        {kt('loadError', { error })}
      </div>
    );
  }

  if (!loading && !hasAnyDays) {
    return (
      <section className="flex-1 min-h-60 rounded-md border border-dashed border-border-strong bg-bg-elevated flex flex-col items-center justify-center text-center gap-3 p-8">
        <h2 className="text-base font-bold text-text-primary">{meta.emptyTitle}</h2>
        <p className="text-reading leading-5 text-text-muted max-w-[460px]">{meta.emptyHint}</p>
        {canOpenAssist && onNavigateAssist && (
          <div className="pt-1">
            <button type="button" onClick={onNavigateAssist} className="mp-btn mp-btn-sm mp-btn-primary">
              {t('stats.harvest.common.openAssist')}
            </button>
          </div>
        )}
      </section>
    );
  }

  return (
    <div className="w-full flex flex-col gap-4 shrink-0">
      {kind === 'shore' && (
        <BeachcombingSummary sessions={sessions} now={Date.now()} day={selectedDay} />
      )}
      {/* 4 张当日核心 KPI 卡 */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{kt('dayHarvest')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{fmt(dayCatches)}</span>
            <span className="text-reading font-medium text-text-secondary">{meta.unit}</span>
          </div>
          <div className="flex flex-wrap items-center gap-x-1.5 text-xs text-text-muted tabular-nums">
            <span className="font-semibold mp-rarity-gold">
              {t('stats.harvest.common.goldCount', { n: dayRarity.gold })}
            </span>
            <span>·</span>
            <span className="font-semibold mp-rarity-purple">
              {t('stats.harvest.common.purpleCount', { n: dayRarity.purple })}
            </span>
            <span>·</span>
            <span className="font-semibold mp-rarity-radiant">
              {t('stats.harvest.common.radiantCount', { n: dayRadiant })}
            </span>
            {dayNew > 0 && (
              <>
                <span>·</span>
                <span>{t('stats.harvest.common.newCount', { n: dayNew })}</span>
              </>
            )}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('stats.harvest.report.speciesKinds')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{daySpeciesRows.length}</span>
            <span className="text-reading font-medium text-text-secondary">{t('stats.harvest.common.speciesUnit')}</span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {t('stats.harvest.report.monthLine', {
              days: monthStats.activeDays,
              n: fmt(monthStats.catches),
              unit: meta.unit,
            })}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('stats.harvest.report.durationTitle')}</span>
          <div className="text-lg sm:text-2xl font-bold leading-6 sm:leading-7 tabular-nums text-text-primary">
            {formatDuration(dayDuration)}
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {dayCph > 0
              ? t('stats.harvest.report.cphLine', { cph: dayCph, unit: meta.unit, sessions: sessions.length })
              : t('stats.harvest.report.sessionsOnly', { sessions: sessions.length })}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('stats.harvest.report.profitTitle')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{dayProfit.pricedCount > 0 ? `≈ ${formatDough(dayProfit.directWeighted)}` : '—'}</span>
            {dayProfit.pricedCount > 0 && (
              <span className="text-reading font-medium text-text-secondary">{t('stats.harvest.common.coins')}</span>
            )}
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {dayProfit.pricedCount > 0
              ? `1★ ${formatDough(dayProfit.directMin)} ~ 3★ ${formatDough(dayProfit.directMax)}`
              : t('stats.harvest.report.noPriced')}
          </div>
        </div>
      </div>

      {/* 主体：左侧月历热力图 + 右侧当日详情 */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[360px_minmax(0,1fr)] items-start">
        <HarvestCalendarCard
          meta={meta}
          daysMap={daysMap}
          monthDays={monthDays}
          selectedDay={selectedDay}
          todayKey={todayKey}
          speciesFilter={speciesFilter}
          onSpeciesFilterChange={setSpeciesFilter}
          availableSpecies={availableSpecies}
          maxDayValue={monthStats.maxDayValue}
          monthGold={monthStats.gold}
          monthPurple={monthStats.purple}
          monthRadiant={monthStats.radiant}
          onSelectedDayChange={onSelectedDayChange}
        />

        {/* 右侧当日战报详情 */}
        <div className="flex flex-col gap-4 min-w-0">
          {/* 当日物种清单 */}
          <section className="mp-card">
            <div className="mp-card-head flex-wrap">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="mp-card-title">{formatDayHeading(selectedDay)}</h2>
                {selectedDay === todayKey && <span className="mp-pill mp-pill-accent">{t('stats.harvest.report.today')}</span>}
              </div>
              {activeDayDoc?.last_catch?.name && (
                <span className="text-xs text-text-muted tabular-nums">
                  {t('stats.harvest.report.latest', {
                    name: localizedCreatureName(activeDayDoc.last_catch.name, lang),
                    radiant: activeDayDoc.last_catch.radiant ? t('stats.harvest.report.radiantTag') : '',
                    time: formatDateTime(activeDayDoc.last_catch.time, server),
                  })}
                </span>
              )}
            </div>

            {daySpeciesRows.length === 0 ? (
              <div className="p-6 text-center text-xs text-text-muted">
                {kt('dayEmpty')}
              </div>
            ) : (
              <div className="p-4 flex flex-wrap gap-2">
                {daySpeciesRows.map((row) => {
                  const priceInfo = lookupHarvestPriceInfo(row.name, kind, row.rarity);
                  const unitWeighted = priceInfo
                    ? calcWeightedUnitPrice(priceInfo.sellPrices, profitSettings.starWeights)
                    : null;
                  const title =
                    priceInfo && unitWeighted !== null
                      ? t('stats.harvest.report.pillTitle', {
                          name: row.displayName,
                          price: formatUnitDough(unitWeighted),
                          unit: kt('unitEach'),
                          p1: priceInfo.sellPrices[0],
                          p2: priceInfo.sellPrices[1],
                          p3: priceInfo.sellPrices[2],
                          total: formatDough(unitWeighted * row.count),
                        })
                      : `${row.displayName} × ${row.count}`;
                  const pillTone =
                    row.rarity === 'gold'
                      ? 'mp-chip-gold'
                      : row.rarity === 'purple'
                        ? 'mp-chip-purple'
                        : 'border-border bg-bg-canvas text-text-primary';
                  return (
                    <span
                      key={row.name}
                      data-mp-tooltip={title}
                      className={clsx(
                        'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium tabular-nums',
                        pillTone,
                      )}
                    >
                      <span>{row.displayName}</span>
                      <span className="font-bold">×{row.count}</span>
                      {row.radiantCount > 0 && <RadiantBadge count={row.radiantCount} />}
                    </span>
                  );
                })}
              </div>
            )}

            {/* 分时段分布 */}
            {hourlyRows.length > 0 && (
              <div className="px-4 pb-4 pt-2 border-t border-border">
                <div className="mb-2 flex items-center justify-between text-xs text-text-muted">
                  <span>{t('stats.harvest.report.hourlyTitle')}</span>
                  <span className="tabular-nums">{t('stats.harvest.report.activeHours', { n: hourlyRows.length })}</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 md:grid-cols-4">
                  {hourlyRows.map((item) => {
                    const widthPct =
                      maxHourlyCatches > 0 ? Math.max(12, Math.round((item.catches / maxHourlyCatches) * 100)) : 0;
                    const nextH = String((Number(item.hour) + 1) % 24).padStart(2, '0');
                    return (
                      <div
                        key={item.hour}
                        className="rounded-sm border border-border bg-bg-canvas px-2.5 py-1.5 text-xs tabular-nums"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-text-muted">
                            {item.hour}:00-{nextH}:00
                          </span>
                          <span className="font-semibold text-text-primary">
                            {item.catches} {meta.unit}
                          </span>
                        </div>
                        <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-border">
                          <div className="h-full rounded-full bg-accent" style={{ width: `${widthPct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </section>

          {/* 收益估算卡 */}
          <HarvestProfitCard
            kind={kind}
            title={profitScope === 'day' ? kt('dayProfitTitle') : kt('monthProfitTitle')}
            headerAside={
              <Segmented
                semantic="toggle"
                ariaLabel={t('stats.harvest.report.scopeLabel')}
                value={profitScope}
                onChange={setProfitScope}
                options={[
                  { value: 'day', label: t('stats.harvest.report.scopeDay') },
                  { value: 'month', label: t('stats.harvest.report.scopeMonth') },
                ] as const}
              />
            }
            estimate={profitScope === 'day' ? dayProfit : monthProfit}
            settings={profitSettings}
            onChangeSettings={onChangeProfitSettings}
          />

          {/* 当日场次明细 */}
          <HarvestSessionList
            server={server}
            kind={kind}
            meta={meta}
            sessions={sessions}
            knownRarity={knownRarity}
          />
        </div>
      </div>
    </div>
  );
}
