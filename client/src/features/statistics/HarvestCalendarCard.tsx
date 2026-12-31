import { ReportCalendarGrid } from './ReportCalendarGrid';
import { useTranslation } from 'react-i18next';
import { localizedCreatureName } from '@/catalog/handbookCreatures';
import { CalendarDays } from 'lucide-react';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { type HarvestDayDoc, type HarvestKindMeta } from '@/utils/harvestStats';

export interface HarvestCalendarCardProps {
  meta: HarvestKindMeta;
  daysMap: Record<string, HarvestDayDoc>;
  monthDays: string[];
  selectedDay: string;
  todayKey: string;
  speciesFilter: string;
  onSpeciesFilterChange: (next: string) => void;
  availableSpecies: [string, number][];
  maxDayValue: number;
  monthGold: number;
  monthPurple: number;
  monthRadiant: number;
  onSelectedDayChange: (next: string) => void;
}

export function HarvestCalendarCard({
  meta,
  daysMap,
  monthDays,
  selectedDay,
  todayKey,
  speciesFilter,
  onSpeciesFilterChange,
  availableSpecies,
  maxDayValue,
  monthGold,
  monthPurple,
  monthRadiant,
  onSelectedDayChange,
}: HarvestCalendarCardProps) {
  const { t, i18n } = useTranslation();
  const kind = meta.kind;
  return (
    <section className="mp-card p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex items-center gap-1.5 text-sm font-semibold text-text-primary">
          <CalendarDays className="h-4 w-4 text-accent" />
          <span>{t('stats.harvest.calendar.title')}</span>
        </div>
        {availableSpecies.length > 0 && (
          <SelectDropdown
            ariaLabel={t(`stats.harvest.kinds.${kind}.filterAria`)}
            value={speciesFilter}
            onChange={onSpeciesFilterChange}
            align="end"
            minMenuWidth={168}
            className="max-w-[168px]"
            triggerClassName="!h-7 !rounded-sm !border-border-strong !bg-bg-canvas !px-2 !text-xs !text-text-primary"
            options={[
              { value: 'all', label: t(`stats.harvest.kinds.${kind}.filterAll`) },
              ...availableSpecies.map(([name, qty]) => ({
                value: name,
                label: `${localizedCreatureName(name, i18n.language)} (${qty})`,
              })),
            ]}
          />
        )}
      </div>

      <ReportCalendarGrid
        monthDays={monthDays}
        selectedDay={selectedDay}
        todayKey={todayKey}
        maxDayValue={maxDayValue}
        unit={meta.unit}
        onSelectedDayChange={onSelectedDayChange}
        countForDay={day => speciesFilter === 'all'
          ? daysMap[day]?.summary?.catches ?? 0
          : daysMap[day]?.species?.[speciesFilter] ?? 0}
        marked={day => {
          const summary = daysMap[day]?.summary;
          return (summary?.gold_rarity_catches ?? 0) > 0 || (summary?.radiant_catches ?? 0) > 0;
        }}
      />

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border text-caption text-text-muted tabular-nums">
        <span>{t('stats.harvest.calendar.footer')}</span>
        <span>
          {t('stats.harvest.calendar.monthLine', { gold: monthGold, purple: monthPurple, radiant: monthRadiant })}
        </span>
      </div>
    </section>
  );
}
