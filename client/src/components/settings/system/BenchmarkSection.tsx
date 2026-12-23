import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Gauge,
  Info,
  Monitor,
  Play,
  RefreshCw,
  Timer,
} from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { isWindowsOS } from '@/utils/paths';
import { Button } from '@/components/ui/Button';
import { Segmented } from '@/components/ui/Segmented';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { runInferenceBenchmark } from '@/services/benchmarkService';
import type {
  BenchmarkBackendReport,
  BenchmarkModelResult,
  BenchmarkReport,
  InferenceBenchmarkBackend,
  InferenceGradeKey,
} from '@/types/benchmark';

const STORAGE_KEY = 'maapetit.inference-benchmark.v1';
const DEFAULT_THRESHOLDS = { excellent: 40, good: 75, average: 120 };
const ITERATION_OPTIONS = [10, 20, 30, 50];
const WARMUP_OPTIONS = [1, 3, 5];

const GRADE_BADGE: Record<InferenceGradeKey, string> = {
  excellent: 'border-success/35 bg-success/10 text-success',
  good: 'border-accent/35 bg-accent/10 text-accent',
  average: 'border-warning/35 bg-warning/10 text-warning',
  slow: 'border-error/35 bg-error/10 text-error',
};
const GRADE_BAR: Record<InferenceGradeKey, string> = {
  excellent: 'bg-success',
  good: 'bg-accent',
  average: 'bg-warning',
  slow: 'bg-error',
};
const GRADE_FALLBACK: Record<string, InferenceGradeKey> = {
  优秀: 'excellent',
  良好: 'good',
  一般: 'average',
  偏慢: 'slow',
};

function loadSavedReport(): BenchmarkReport | null {
  try {
    if (typeof window === 'undefined') return null;
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as BenchmarkReport;
    if (!parsed || parsed.schema_version !== 1 || typeof parsed.backends !== 'object') return null;
    return parsed;
  } catch {
    return null;
  }
}

function errorMessage(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  // Web API errors look like "API POST /path failed (400): detail"; keep the useful detail.
  const marker = raw.lastIndexOf('): ');
  return (marker >= 0 ? raw.slice(marker + 3) : raw).trim();
}

function gradeKey(summary: BenchmarkBackendReport['summary']): InferenceGradeKey | null {
  return summary.pond_grade_key ?? (summary.pond_grade ? GRADE_FALLBACK[summary.pond_grade] ?? null : null);
}

function formatMs(value: number | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(2);
}

function formatTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function BenchmarkSection() {
  const { t } = useTranslation();
  const { backendOS } = useAppStore(useShallow((state) => ({ backendOS: state.backendOS })));
  const windows = isWindowsOS(backendOS);
  const [backend, setBackend] = useState<InferenceBenchmarkBackend>(windows ? 'both' : 'cpu');
  const [iterations, setIterations] = useState(20);
  const [warmup, setWarmup] = useState(3);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(() => loadSavedReport());

  useEffect(() => {
    if (!windows && backend !== 'cpu') setBackend('cpu');
  }, [backend, windows]);

  const backendOptions = useMemo(() => {
    const options: { value: InferenceBenchmarkBackend; label: string }[] = [
      { value: 'cpu', label: t('benchmark.backendCpu') },
    ];
    if (windows) {
      options.push(
        { value: 'directml', label: t('benchmark.backendDirectML') },
        { value: 'both', label: t('benchmark.backendBoth') },
      );
    }
    return options;
  }, [t, windows]);

  const modelLabel = (model: BenchmarkModelResult) =>
    t(`benchmark.models.${model.key}`, { defaultValue: model.label });

  const run = async () => {
    if (loading) return;
    setLoading(true);
    setError(null);
    try {
      const next = await runInferenceBenchmark({ backend, iterations, warmup });
      setReport(next);
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Storage may be unavailable or full; the result still stays visible this session.
      }
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setLoading(false);
    }
  };

  const reportEntries = useMemo(() => {
    if (!report) return [] as BenchmarkBackendReport[];
    return (['cpu', 'directml'] as const)
      .map((key) => report.backends[key])
      .filter((entry): entry is BenchmarkBackendReport => Boolean(entry));
  }, [report]);

  const backendTitle = (key: string) =>
    key === 'directml' ? t('benchmark.backendDirectML') : t('benchmark.backendCpu');

  const backendIcon = (key: string) =>
    key === 'directml' ? <Monitor className="h-4 w-4 text-accent" /> : <Cpu className="h-4 w-4 text-accent" />;

  const localizedWarnings = (entry: BenchmarkBackendReport): string[] => {
    if (entry.backend !== 'directml') return [];
    const ok = entry.models.filter((model) => model.ok);
    const dml = ok.filter((model) => (model.actual_backend || '').startsWith('ort:dml'));
    const cpu = ok.filter((model) => !(model.actual_backend || '').startsWith('ort:dml'));
    if (ok.length > 0 && dml.length === 0) return [t('benchmark.directmlFallback')];
    if (dml.length > 0 && cpu.length > 0) {
      return [t('benchmark.directmlPartial', { models: cpu.map(modelLabel).join('、') })];
    }
    return [];
  };

  const thresholds = reportEntries[0]?.summary.thresholds_ms ?? DEFAULT_THRESHOLDS;
  const runningLabel = t('benchmark.running');

  return (
    <section id="section-benchmark" className="space-y-4">
      <h2 className="text-base font-bold text-text-primary">{t('settings.nav.benchmark')}</h2>

      <div className="mp-card">
        <div className="mp-card-head">
          <h3 className="mp-card-title flex items-center gap-2">
            <Gauge className="h-4 w-4 text-accent" aria-hidden="true" />
            {t('benchmark.description')}
          </h3>
        </div>
        <div className="space-y-4 p-4">
          <div className="space-y-3">
            <div className="space-y-1.5">
              <div className="text-reading font-medium text-text-primary">{t('benchmark.backend')}</div>
              <Segmented
                ariaLabel={t('benchmark.backend')}
                semantic="toggle"
                value={backend}
                options={backendOptions}
                onChange={setBackend}
              />
              <p className="text-xs leading-5 text-text-muted">{t('benchmark.backendHint')}</p>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="flex items-center justify-between gap-3 rounded-lg border border-border bg-bg-canvas px-3 py-2.5">
                <span className="flex items-center gap-2 text-xs font-medium text-text-secondary">
                  <Timer className="h-3.5 w-3.5 text-text-muted" aria-hidden="true" />
                  {t('benchmark.iterations')}
                </span>
                <SelectDropdown
                  ariaLabel={t('benchmark.iterations')}
                  value={String(iterations)}
                  options={ITERATION_OPTIONS.map((value) => ({ value: String(value), label: String(value) }))}
                  onChange={(value) => setIterations(Number(value))}
                  triggerClassName="!h-8 w-24 text-xs"
                  disabled={loading}
                />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border border-border bg-bg-canvas px-3 py-2.5">
                <span className="flex items-center gap-2 text-xs font-medium text-text-secondary">
                  <Activity className="h-3.5 w-3.5 text-text-muted" aria-hidden="true" />
                  {t('benchmark.warmup')}
                </span>
                <SelectDropdown
                  ariaLabel={t('benchmark.warmup')}
                  value={String(warmup)}
                  options={WARMUP_OPTIONS.map((value) => ({ value: String(value), label: String(value) }))}
                  onChange={(value) => setWarmup(Number(value))}
                  triggerClassName="!h-8 w-24 text-xs"
                  disabled={loading}
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <Button
              variant="primary"
              icon={loading ? undefined : report ? <RefreshCw className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              loading={loading}
              disabled={loading}
              onClick={() => void run()}
            >
              {loading ? runningLabel : report ? t('benchmark.rerun') : t('benchmark.run')}
            </Button>
            {report && !loading && (
              <span className="text-xs text-text-muted">{t('benchmark.lastRun', { time: formatTime(report.generated_at) })}</span>
            )}
          </div>

          {loading && (
            <div role="status" aria-live="polite" className="space-y-2 rounded-lg border border-accent/30 bg-accent/8 px-4 py-3 text-xs text-text-secondary">
              <div className="flex items-center gap-2 font-medium text-text-primary">
                <RefreshCw className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
                {t('benchmark.running')}
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-bg-canvas">
                <div className="h-full w-1/2 animate-pulse rounded-full bg-accent" />
              </div>
              <p className="leading-5 text-text-muted">{t('benchmark.runningHint')}</p>
            </div>
          )}

          {error && (
            <div role="alert" className="flex items-start gap-2 rounded-lg border border-error/35 bg-error/10 px-4 py-3 text-xs leading-5 text-error">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div className="min-w-0 space-y-1">
                <div className="font-medium">{t('benchmark.failed')}</div>
                <div className="break-words text-text-secondary">{error}</div>
              </div>
            </div>
          )}

          <p className="flex items-start gap-2 rounded-lg border border-border bg-bg-canvas/60 px-3 py-2.5 text-xs leading-5 text-text-muted">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{t('benchmark.disclaimer')}</span>
          </p>
        </div>
      </div>

      {!report && !loading && (
        <div className="rounded-xl border border-dashed border-border-strong bg-bg-canvas/40 px-4 py-10 text-center">
          <Gauge className="mx-auto h-8 w-8 text-text-muted/60" aria-hidden="true" />
          <p className="mt-3 text-sm font-medium text-text-primary">{t('benchmark.noResult')}</p>
          <p className="mt-1 text-xs text-text-muted">{t('benchmark.noResultHint')}</p>
        </div>
      )}

      {report && (
        <div className={clsx('space-y-4', loading && 'opacity-60')} aria-busy={loading || undefined}>
          <div className="mp-card">
            <div className="mp-card-head">
              <h3 className="mp-card-title flex items-center gap-2">
                <Info className="h-4 w-4 text-accent" aria-hidden="true" />
                {t('benchmark.environment')}
              </h3>
            </div>
            <div className="grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: t('benchmark.processor'), value: report.environment.processor || '—' },
                { label: t('benchmark.cores'), value: String(report.environment.cpu_count || '—') },
                { label: t('benchmark.onnxRuntime'), value: report.environment.onnxruntime || '—' },
                { label: t('benchmark.appVersion'), value: report.environment.app_version || '—' },
              ].map((item) => (
                <div key={item.label} className="rounded-lg border border-border bg-bg-canvas px-3 py-2.5">
                  <div className="text-caption font-medium text-text-muted">{item.label}</div>
                  <div className="mt-0.5 break-words text-xs font-semibold text-text-primary">{item.value}</div>
                </div>
              ))}
            </div>
          </div>

          {reportEntries.map((entry) => {
            const summary = entry.summary;
            const grade = gradeKey(summary);
            const thresholdsForCard = summary.thresholds_ms ?? thresholds;
            const successful = entry.models.filter((model) => model.ok);
            const failed = entry.models.filter((model) => !model.ok);
            const devices = Array.from(new Set(successful.map((model) => model.device).filter(Boolean))) as string[];
            const maxP50 = Math.max(1, ...successful.map((model) => model.p50_ms ?? 0));
            const warnings = localizedWarnings(entry);

            const metricCards = [
              summary.pond_vision_ms != null && {
                key: 'pond',
                title: t('benchmark.pondPass'),
                hint: t('benchmark.pondPassHint'),
                ms: summary.pond_vision_ms,
                grade,
              },
              summary.coastal_vision_ms != null && {
                key: 'coastal',
                title: t('benchmark.coastalPass'),
                hint: t('benchmark.coastalPassHint'),
                ms: summary.coastal_vision_ms,
              },
            ].filter(Boolean) as {
              key: string;
              title: string;
              hint: string;
              ms: number;
              grade?: InferenceGradeKey | null;
            }[];

            return (
              <div key={entry.backend} className="mp-card">
                <div className="mp-card-head flex-wrap">
                  <h3 className="mp-card-title flex items-center gap-2">
                    {backendIcon(entry.backend)}
                    {backendTitle(entry.backend)}
                  </h3>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {devices.map((device) => (
                      <span
                        key={device}
                        className="inline-flex max-w-full items-center rounded-md border border-border bg-bg-canvas px-2 py-1 text-caption font-medium text-text-secondary"
                      >
                        <span className="truncate">{device}</span>
                      </span>
                    ))}
                  </div>
                </div>
                <div className="space-y-4 p-4">
                  {warnings.map((warning) => (
                    <div
                      key={warning}
                      role="status"
                      className="flex items-start gap-2 rounded-lg border border-warning/35 bg-warning/10 px-3 py-2 text-xs leading-5 text-warning"
                    >
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>{warning}</span>
                    </div>
                  ))}

                  {metricCards.length > 0 && (
                    <div className={clsx('grid gap-3', metricCards.length > 1 && 'sm:grid-cols-2')}>
                      {metricCards.map((card) => {
                        const scaleMax = Math.max(thresholdsForCard.average, card.ms);
                        const width = Math.min(100, Math.max(2, (card.ms / scaleMax) * 100));
                        return (
                          <div key={card.key} className="rounded-lg border border-border bg-bg-canvas p-4">
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0">
                                <div className="text-xs font-semibold text-text-primary">{card.title}</div>
                                <div className="mt-0.5 text-caption leading-4 text-text-muted">{card.hint}</div>
                              </div>
                              {card.grade && (
                                <span
                                  className={clsx(
                                    'inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 text-caption font-semibold',
                                    GRADE_BADGE[card.grade],
                                  )}
                                >
                                  {t(`benchmark.grades.${card.grade}`)}
                                </span>
                              )}
                            </div>
                            <div className="mt-3 flex items-baseline gap-1.5">
                              <span className="text-2xl font-bold tabular-nums tracking-tight text-text-primary">
                                {formatMs(card.ms)}
                              </span>
                              <span className="text-xs text-text-muted">ms</span>
                            </div>
                            <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-hover">
                              <div
                                className={clsx('h-full rounded-full transition-[width]', card.grade ? GRADE_BAR[card.grade] : 'bg-accent')}
                                style={{ width: `${width}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {summary.pond_vision_ms != null && (
                    <p className="text-caption leading-4 text-text-muted">
                      {t('benchmark.gradeHint', {
                        excellent: thresholdsForCard.excellent,
                        good: thresholdsForCard.good,
                        average: thresholdsForCard.average,
                      })}
                    </p>
                  )}

                  {successful.length > 0 && (
                    <div className="overflow-x-auto rounded-lg border border-border">
                      <table className="w-full min-w-[760px] text-left text-xs">
                        <caption className="sr-only">{t('benchmark.perModel')}</caption>
                        <thead className="bg-bg-canvas/60 text-caption text-text-muted">
                          <tr>
                            <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.model')}</th>
                            <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.input')}</th>
                            <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.backendCol')}</th>
                            <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.initMs')}</th>
                            <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.meanMs')}</th>
                            <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.p50')}</th>
                            <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.p95')}</th>
                            <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.p99')}</th>
                            <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.perSec')}</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {successful.map((model) => {
                            const p50 = model.p50_ms ?? 0;
                            const backendName = (model.actual_backend || 'unknown').replace(/^ort:/, '');
                            return (
                              <tr key={model.key} className="align-middle">
                                <td className="px-3 py-2.5">
                                  <div className="font-medium text-text-primary">{modelLabel(model)}</div>
                                  <div className="font-mono text-micro text-text-muted">{model.key}</div>
                                </td>
                                <td className="whitespace-nowrap px-3 py-2.5 text-text-secondary">
                                  {model.shape?.[2]}×{model.shape?.[3]}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2.5">
                                  <span className={clsx(
                                    'inline-flex rounded px-1.5 py-0.5 font-mono text-micro font-semibold',
                                    backendName.startsWith('dml') ? 'bg-accent/10 text-accent' : 'bg-bg-hover text-text-secondary',
                                  )}>
                                    {backendName}
                                  </span>
                                </td>
                                <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(model.load_ms)}</td>
                                <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(model.mean_ms)}</td>
                                <td className="w-28 px-3 py-2.5">
                                  <div className="tabular-nums font-semibold text-text-primary">{formatMs(model.p50_ms)}</div>
                                  <div className="mt-1 h-1 w-16 overflow-hidden rounded-full bg-bg-hover">
                                    <div
                                      className="h-full rounded-full bg-accent"
                                      style={{ width: `${Math.min(100, Math.max(3, (p50 / maxP50) * 100))}%` }}
                                    />
                                  </div>
                                </td>
                                <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(model.p95_ms)}</td>
                                <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(model.p99_ms)}</td>
                                <td className="px-3 py-2.5 text-right tabular-nums text-text-primary">
                                  {p50 > 0 ? (1000 / p50).toFixed(1) : '—'}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {failed.length > 0 && (
                    <div className="rounded-lg border border-warning/35 bg-warning/10 px-3 py-2.5 text-xs text-warning">
                      <div className="font-medium">{t('benchmark.failedModels')}</div>
                      <ul className="mt-1 space-y-1 text-text-secondary">
                        {failed.map((model) => (
                          <li key={model.key} className="break-words">
                            <span className="font-medium text-text-primary">{modelLabel(model)}</span>
                            {' · '}
                            <span className="font-mono text-caption">{model.error || '—'}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(summary.inland_v7_ms != null || summary.inland_v4_ms != null) && (
                    <div className="flex flex-wrap gap-2 text-caption text-text-muted">
                      {summary.inland_v7_ms != null && (
                        <span className="rounded-md border border-border bg-bg-canvas px-2 py-1">
                          v7 {formatMs(summary.inland_v7_ms)} ms
                        </span>
                      )}
                      {summary.inland_v4_ms != null && (
                        <span className="rounded-md border border-border bg-bg-canvas px-2 py-1">
                          v4 {formatMs(summary.inland_v4_ms)} ms
                        </span>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          {report.comparison.length > 0 && (
            <div className="mp-card">
              <div className="mp-card-head">
                <h3 className="mp-card-title flex items-center gap-2">
                  <Activity className="h-4 w-4 text-accent" aria-hidden="true" />
                  {t('benchmark.comparison')}
                </h3>
              </div>
              <div className="overflow-x-auto p-4 pt-0">
                <table className="mt-3 w-full min-w-[560px] text-left text-xs">
                  <caption className="sr-only">{t('benchmark.comparison')}</caption>
                  <thead className="text-caption text-text-muted">
                    <tr>
                      <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.model')}</th>
                      <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.cpuP50')}</th>
                      <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.directmlP50')}</th>
                      <th scope="col" className="px-3 py-2 text-right font-medium">{t('benchmark.speedup')}</th>
                      <th scope="col" className="px-3 py-2 font-medium">{t('benchmark.verdict')}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {report.comparison.map((item) => (
                      <tr key={item.key}>
                        <td className="px-3 py-2.5">
                          <div className="font-medium text-text-primary">
                            {t(`benchmark.models.${item.key}`, { defaultValue: item.label })}
                          </div>
                          <div className="font-mono text-micro text-text-muted">{item.key}</div>
                        </td>
                        <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(item.cpu_p50_ms)} ms</td>
                        <td className="px-3 py-2.5 text-right tabular-nums text-text-secondary">{formatMs(item.directml_p50_ms)} ms</td>
                        <td className="px-3 py-2.5 text-right tabular-nums font-semibold text-text-primary">
                          {item.speedup > 0 ? `${item.speedup.toFixed(2)}x` : '—'}
                        </td>
                        <td className="px-3 py-2.5">
                          <span className={clsx(
                            'inline-flex rounded-md border px-2 py-0.5 text-caption font-medium',
                            item.faster === 'directml' && 'border-success/35 bg-success/10 text-success',
                            item.faster === 'cpu' && 'border-warning/35 bg-warning/10 text-warning',
                            item.faster === 'similar' && 'border-border bg-bg-canvas text-text-secondary',
                          )}>
                            {item.faster === 'directml'
                              ? t('benchmark.fasterDirectML')
                              : item.faster === 'cpu'
                                ? t('benchmark.fasterCpu')
                                : t('benchmark.fasterSimilar')}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

