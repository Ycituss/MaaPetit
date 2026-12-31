import clsx from 'clsx';
import { useTranslation } from 'react-i18next';
import { uiLanguage } from '@/i18n';

export function monthDaysList(monthKey: string): string[] {
  const [y, m] = monthKey.split('-').map(Number);
  if (!y || !m) return [];
  const total = new Date(Date.UTC(y, m, 0)).getUTCDate();
  return Array.from(
    { length: total },
    (_, i) => `${y}-${String(m).padStart(2, '0')}-${String(i + 1).padStart(2, '0')}`,
  );
}

/** 周一起始的星期表头；2024-01-01 为周一。 */
function weekdayHeaders(language: string): string[] {
  const formatter = new Intl.DateTimeFormat(uiLanguage(language), { weekday: 'narrow', timeZone: 'UTC' });
  return Array.from({ length: 7 }, (_, i) => formatter.format(new Date(Date.UTC(2024, 0, 1 + i))));
}

interface GridProps {
  monthDays: string[];
  selectedDay: string;
  todayKey: string;
  maxDayValue: number;
  countForDay: (day: string) => number;
  marked?: (day: string) => boolean;
  unit: string;
  onSelectedDayChange: (day: string) => void;
}

export function ReportCalendarGrid({
  monthDays, selectedDay, todayKey, maxDayValue, countForDay, marked, unit, onSelectedDayChange,
}: GridProps) {
  const { t, i18n } = useTranslation();
  const leadingEmptyCells = monthDays.length ? (new Date(monthDays[0] + 'T00:00:00Z').getUTCDay() + 6) % 7 : 0;
  return (
    <>
      <div className="grid grid-cols-7 gap-1 text-center text-caption font-medium text-text-muted">
        {weekdayHeaders(i18n.language).map((wd, idx) => (
          <div key={idx} className="py-1">
            {wd}
          </div>
        ))}
      </div>

      <div className="grid grid-cols-7 gap-1.5">
        {Array.from({ length: leadingEmptyCells }, (_, idx) => (
          <div key={`pad-${idx}`} className="h-11" />
        ))}
        {monthDays.map((day) => {
          const count = countForDay(day);
          const hasRare = marked?.(day);
          const isSelected = day === selectedDay;
          const isToday = day === todayKey;
          const ratio = maxDayValue > 0 ? count / maxDayValue : 0;
          const heatClass =
            count <= 0
              ? 'bg-bg-canvas/60 text-text-muted'
              : ratio >= 0.7
                ? 'bg-accent/22 text-text-primary font-semibold'
                : ratio >= 0.35
                  ? 'bg-accent/12 text-text-primary'
                  : 'bg-accent/6 text-text-primary';

          return (
            <button
              key={day}
              type="button"
              aria-label={day}
              aria-pressed={isSelected}
              onClick={() => onSelectedDayChange(day)}
              className={clsx(
                'relative h-11 rounded-md border flex flex-col items-center justify-center transition-colors tabular-nums',
                !isSelected && heatClass,
                isSelected
                  ? 'mp-btn-selected'
                  : isToday
                    ? 'border-border-strong'
                    : 'border-transparent hover:border-border-strong',
              )}
              data-mp-tooltip={t('stats.harvest.calendar.cellTitle', { day, n: count, unit })}
            >
              <span className="text-xs leading-tight">{Number(day.slice(-2))}</span>
              <span className="text-micro leading-tight text-text-secondary">
                {count > 0 ? t('stats.harvest.calendar.cell', { n: count, unit }) : '·'}
              </span>
              {hasRare && count > 0 && (
                <span
                  className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-amber-500"
                  aria-hidden="true"
                />
              )}
            </button>
          );
        })}
      </div>
    </>
  );
}
