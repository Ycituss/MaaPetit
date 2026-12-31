import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/Button';
import { toast } from 'sonner';
import { CalendarDays, RefreshCw } from 'lucide-react';
import { monthDaysList, ReportCalendarGrid } from './ReportCalendarGrid';
import {
  neighborTasks as tasks, readNeighborStats, updateNeighborStats,
  type NeighborEdit, useNeighborStats,
} from '@/records/neighbors/store';
import { createWorkbenchRun } from '@/runs';

// The game has more abilities than the automated visit currently supports.
const hasAbility = (name: string) => name !== '云果' && name !== '鹤玉';

interface NeighborReportProps {
  today: string;
  monthKey: string;
  day: string;
  onDayChange: (day: string) => void;
  refresh: number;
  onToday: () => void;
}

export function NeighborReport({ today, monthKey, day, onDayChange, refresh, onToday }: NeighborReportProps) {
  const { t } = useTranslation();
  const { days, revision, error } = useNeighborStats();
  const [selected, select] = useState<NeighborEdit | null>(null);
  const [saving, setSaving] = useState(false);
  const [conflict, setConflict] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [scanRevision, refreshScan] = useState(0);
  const [scan] = useState(() => createWorkbenchRun('obsyc-neighbor-daily-sync', ({ active }) => {
    setSyncing(active !== null);
  }));
  useEffect(() => scan.stop, [scan]);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    if (saving) return;
    let disposed = false;
    let timer: number;
    async function load() {
      await readNeighborStats();
      if (!disposed) {
        setReady(true);
        timer = window.setTimeout(load, 10000);
      }
    }
    void load();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [refresh, saving, scanRevision]);
  useEffect(() => {
    select(null);
    setConflict(false);
  }, [day, monthKey]);
  const monthDays = monthDaysList(monthKey);
  const countForDay = (key: string) => Object.keys(days[key] ?? {}).length;
  const rows = Object.entries(days[day] ?? {});
  const displayStatus = (key: string, value: string) => {
    if (key !== 'request') return value;
    return value === '完成' ? '已接受' : value === '跳过' ? '未刷新' : value;
  };
  const statuses = rows.flatMap(([name, row]) => tasks
    .filter(key => key !== 'special' || hasAbility(name))
    .map(key => displayStatus(key, row[key]?.status ?? '')));
  const labels = ['完成', '失败', '待核实', '已达上限', '跳过', '已接受', '未刷新'];
  const tr = (key: string) => t('stats.page.neighbor.' + key);
  const statusName = (value: string) => labels.includes(value) ? tr('s' + labels.indexOf(value)) : value;
  async function syncToday() {
    if (scan.running() || saving) return;
    select(null);
    setConflict(false);
    onToday();
    await scan.start(async ({ perform, signal }) => {
      try {
        await perform({
          writesRecords: true,
          taskName: 'neighbor_daily_scan',
          label: tr('sync'),
          entry: 'Obsyc_NpcVisit',
          params: { target_mode: 'sync_daily' },
          allowWeb: true,
          failureDetail: async () => tr('syncPartial'),
        });
      } catch {
        if (!signal.aborted) toast.error(tr('syncPartial'));
      } finally {
        refreshScan(n => n + 1);
      }
    });
  }

  const stoneLabel = (n: number) => t('stats.page.neighbor.stones', { n });
  async function save(status: '完成' | '未执行' | `完成${number}次`) {
    if (!selected || saving || selected.revision !== revision) return;
    setSaving(true);
    try {
      await updateNeighborStats({ ...selected, status });
      setConflict(false);
    } catch {
      setConflict(true);
    } finally {
      select(null);
      setSaving(false);
    }
  }
  return <section className="flex flex-col gap-4 text-text-primary">
    <section className="mp-card p-4 flex flex-col gap-3">
      <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold">
        <CalendarDays className="h-4 w-4 text-accent" />
        {tr('date')} · {monthKey}
        <span className="ml-auto text-caption text-text-muted">{tr('account')} · {tr('name')}</span>
        <Button size="sm" variant="secondary" disabled={saving}
          icon={<RefreshCw className={syncing ? 'h-4 w-4 animate-spin' : 'h-4 w-4'} />}
          onClick={() => syncing ? scan.stop() : void syncToday()}>
          {syncing ? tr('stopSync') : tr('sync')}
        </Button>
      </h2>
      <ReportCalendarGrid monthDays={monthDays} todayKey={today} selectedDay={day}
        countForDay={countForDay} maxDayValue={Math.max(0, ...monthDays.map(countForDay))}
        unit="" onSelectedDayChange={onDayChange} />
    </section>
    <section className="mp-card p-4 flex flex-col gap-3">
    <h2 className="mp-card-title">{tr('title')} · {day}</h2>
    {conflict && <p role="alert" className="text-orange-600">{tr('conflict')}</p>}
    {error ? <p role="alert">{tr('error')}</p> : !ready ? <p>…</p> : !rows.length ? <p className="py-12 text-center text-text-muted">{tr('empty')}</p> : <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
        {labels.map(label => <div key={label} className="rounded-lg border border-border bg-bg-canvas p-3">
          <div className="text-sm text-text-muted">{statusName(label)}</div>
          <div className="text-2xl font-semibold tabular-nums">{statuses.filter(s => s === label).length}</div>
        </div>)}
      </div>
      <div className="overflow-x-auto rounded-xl border border-current/10">
        <table className="w-full min-w-[660px] text-left text-sm">
          <thead><tr>{['name', ...tasks].map(k => <th key={k} className="p-3 text-text-muted">{tr(k)}</th>)}</tr></thead>
          <tbody>{rows.map(([name, row]) => <tr key={name} className="border-t border-current/10 align-top">
            <th className="whitespace-nowrap p-3">{name}</th>
            {tasks.map(key => {
              if (key === 'special' && !hasAbility(name)) {
                return <td key={key} className="p-3 text-text-muted">—</td>;
              }
              const raw = row[key];
              const item = raw ? { ...raw, status: displayStatus(key, raw.status) }
                : key === 'special' ? { status: '未执行', reason: '' } : undefined;
              const issue = item?.status === '失败' || item?.status === '待核实';
              const stones = name === '热贝尔' && key === 'special';
              const count = raw?.stone_count ?? (raw?.status === '未执行' ? 0
                : raw?.reason?.includes('今日开石次数已用完') ? 3 : undefined);
              const label = !raw ? '—' : stones
                ? (count == null ? tr('unknownStones') : stoneLabel(count)) + (issue ? ' · ' + statusName(item!.status) : '')
                : item?.status === '未执行' ? tr('pending') : statusName(item?.status ?? '');
              const editing = selected?.name === name && selected.task === key && selected.day === day;
              return <td key={key} className="p-3" title={item?.reason}>
                {item ? <button type="button" disabled={saving || syncing}
                  aria-label={[name, tr(key), label, tr('edit')].join(' · ')}
                  aria-expanded={editing}
                  className={`rounded-md border border-current/20 px-2 py-1 whitespace-nowrap hover:bg-current/5 ${issue ? 'font-semibold text-orange-600' : ['完成', '已接受'].includes(item.status) ? 'font-semibold text-emerald-600' : 'text-text-muted'}`}
                  onClick={() => {
                    setConflict(false);
                    select(editing ? null : { name, task: key, day, revision, status: item.status });
                  }}>
                  {label} ▾
                </button> : <span className="text-text-muted">—</span>}
                {editing && selected && <div className="mt-2 flex min-w-36 max-w-52 flex-col gap-2 rounded-lg border border-current/15 p-2 text-xs">
                  {selected.revision !== revision ? <p role="alert">{tr('conflict')}</p> : <>
                    {stones ? <>
                      <p className="text-text-muted">{tr('warn')}</p>
                      {[0, 1, 2, 3].map(n => <button type="button" key={n}
                        className="rounded-md border border-current/20 px-2 py-2 hover:bg-current/5"
                        aria-pressed={n === count} disabled={saving || syncing}
                        onClick={() => void save(`完成${n}次`)}>{stoneLabel(n)}</button>)}
                    </> : <>
                    {!['完成', '已接受'].includes(selected.status) && <button type="button" disabled={saving || syncing}
                      className="rounded-md bg-emerald-600 px-2 py-2 font-medium text-white"
                      onClick={() => void save('完成')}>{tr(key === 'request' ? 'accept' : 'done')}</button>}
                    {selected.status !== '未执行' && <>
                      <p className="text-text-muted">{tr('warn')}</p>
                      <button type="button" disabled={saving || syncing} className="rounded-md border border-current/20 px-2 py-2"
                        onClick={() => void save('未执行')}>{tr('reset')}</button>
                    </>}
                    </>}
                  </>}
                  <button type="button" disabled={saving || syncing} onClick={() => select(null)}>{tr('cancel')}</button>
                </div>}
                {issue && <div className="mt-1 max-w-48 break-words text-xs text-text-muted">{item?.reason}</div>}
              </td>;
            })}
          </tr>)}</tbody>
        </table>
      </div>
    </>}
    </section>
  </section>;
}
