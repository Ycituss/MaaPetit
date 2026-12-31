import { toServerDate, type GameServer } from '@/types/config';
import { useAppStore } from '@/stores/appStore';
import { sessionStrategies } from '@/utils/fishingStrategy';
import { FishingLayout } from './fishing/FishingLayout';
import { useStatsTab } from '@/hooks/useStatsTab';
import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import clsx from 'clsx';
import { useTranslation } from 'react-i18next';
import i18n, { uiLanguage } from '@/i18n';
import { localizedCreatureName } from '@/catalog/handbookCreatures';
import { SelectDropdown } from './ui/SelectDropdown';
import {
  ArrowDownRight,
  ArrowUpRight,
  CalendarDays,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Coins,
  Download,
  Filter,
  Fish,
  Gauge,
  RefreshCw,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { petitServerDayKey } from '@/stores/accountStateStore';
import { CreatureDialog } from '@/components/shell/dialogs';
import {
  countFishMapByRarity,
  FISH_RARITY_META,
  formatCompactFishCount,
  formatFishSelectOption,
  getFishRarity,
  raritySortRank,
  type FishRarity,
} from '@/utils/fishRarity';
import {
  buildFishingStatsExportFilename,
  resolveClearAccountTarget,
  type FishingClearTarget,
} from '@/utils/fishingAccounts';
import {
  calcWeightedUnitPrice,
  estimateFishingProfit,
  formatDough,
  formatUnitDough,
  loadFishingProfitSettings,
  lookupFishPriceInfo,
  saveFishingProfitSettings,
  type FishingProfitSettings,
} from '@/utils/fishingProfit';
import {
  FISHING_MODES,
  calcCatchesPerHour,
  formatDuration,
  type FishingDayDoc,
  type FishingDaySummary,
  type FishingHourlyBucket,
  type FishingLastCatch,
  type FishingMode,
  type FishingModeBucket,
  type FishingSessionEntry,
  type FishingStatsAccount,
  type FishingStatsResponse,
  type FishingTotals,
} from '@/utils/fishingStats';
import {
  buildDailyTrendSeries,
  buildFishingScopeSnapshot,
  buildHourlySeries,
  buildRecentDayKeys,
  SCOPE_ORDER,
  sumDaysCatches,
  type FishingChartMetric,
} from '@/utils/fishingDashboard';
import { FishAvatar } from './fishing/FishAvatar';
import { FishingEmptyIllustration, FishingHeaderBackdrop, RarityStarPill } from './fishing/FishingCuteDecor';
import { FishingLocationFilterBar, WaterRaritySummaryBar } from './fishing/FishingLocationFilterBar';
import { RadiantBadge } from './fishing/RadiantBadge';
import { FishingComparisonCard } from './fishing/FishingComparisonCard';
import { FishingQualityDonutCard } from './fishing/FishingQualityDonutCard';
import { FishingSpeciesRankingCard } from './fishing/FishingSpeciesRankingCard';
import { FishingTrendChart } from './fishing/FishingTrendChartCard';
import {
  countUnclassifiedSpecies,
  DEFAULT_FISH_LOCATION_FILTER,
  filterAndRecalculateRanking,
  formatFishLocationTag,
  getFishHabitatInfo,
  isFishLocationFiltered,
  matchesFishLocation,
  resolveFishCreatureId,
  type FishLocationFilter,
} from '@/utils/fishingSpeciesHabitat';
import { formatAppVersionTag } from '@/utils/fishingComparison';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { FishingProfitCard } from './FishingProfitCard';
import { Segmented } from './ui/Segmented';
import { DisclosureToggleButton } from './ui/Disclosure';
import { collapseSessions } from '@/utils/fishingSessionList';

export {
  calcCatchesPerHour,
  formatDuration,
  RadiantBadge,
  type FishingDayDoc,
  type FishingDaySummary,
  type FishingHourlyBucket,
  type FishingLastCatch,
  type FishingMode,
  type FishingModeBucket,
  type FishingSessionEntry,
  type FishingStatsAccount,
  type FishingStatsResponse,
  type FishingTotals,
};

/** 鱼种标签单击后等待双击的窗口（毫秒），用于区分「单击看详情」与「双击筛选」。
 * Web 无法读取系统双击间隔，这是同一控件兼顾单击/双击的固定折中窗口。 */
const SPECIES_DOUBLE_CLICK_WINDOW = 300;

export function FishRarityBadge({
  rarity,
  verbose = false,
}: {
  rarity: FishRarity;
  verbose?: boolean;
}) {
  if (rarity === 'normal') return null;
  const meta = FISH_RARITY_META[rarity];
  return (
    <span
      data-mp-tooltip={meta.label}
      className={clsx(
        'mp-pill shrink-0',
        rarity === 'gold' ? 'mp-pill-gold' : 'mp-pill-purple',
      )}
    >
      {verbose ? meta.label : meta.short}
    </span>
  );
}

export const MODE_META: Record<
  FishingMode,
  { label: string; shortLabel: string; desc: string }
> = {
  spot: {
    get label() {
      return i18n.t('stats.fishing.modes.spot.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.spot.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.spot.desc');
    },
  },
  coastal: {
    get label() {
      return i18n.t('stats.fishing.modes.coastal.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.coastal.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.coastal.desc');
    },
  },
  bazaar_bridge: {
    get label() {
      return i18n.t('stats.fishing.modes.bazaar_bridge.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.bazaar_bridge.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.bazaar_bridge.desc');
    },
  },
  inland_lake: {
    get label() {
      return i18n.t('stats.fishing.modes.inland_lake.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.inland_lake.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.inland_lake.desc');
    },
  },
  six_ponds: {
    get label() {
      return i18n.t('stats.fishing.modes.six_ponds.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.six_ponds.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.six_ponds.desc');
    },
  },
  assist: {
    get label() {
      return i18n.t('stats.fishing.modes.assist.label');
    },
    get shortLabel() {
      return i18n.t('stats.fishing.modes.assist.shortLabel');
    },
    get desc() {
      return i18n.t('stats.fishing.modes.assist.desc');
    },
  },
};

function isChineseUi(): boolean {
  return uiLanguage().toLowerCase().startsWith('zh');
}

export function formatTimeOnly(iso?: string | null, server?: GameServer): string {
  if (!iso) return '--:--:--';
  const date = toServerDate(Date.parse(iso), server);
  if (Number.isNaN(date.getTime())) return iso.slice(11, 19) || iso;
  return date.toLocaleTimeString(uiLanguage(), { hour12: false, timeZone: 'UTC' });
}

export function formatDateTime(iso?: string | null, server?: GameServer): string {
  if (!iso) return i18n.t('stats.fishing.noRecord');
  const date = toServerDate(Date.parse(iso), server);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(uiLanguage(), { hour12: false, timeZone: 'UTC' });
}

type ChartMetric = FishingChartMetric;
type ModeFilter = 'all' | FishingMode;

/** Monday-first weekday headers in the active UI language (Chinese keeps 一…日). */
function weekdayLabels(): string[] {
  const format = new Intl.DateTimeFormat(uiLanguage(), {
    weekday: isChineseUi() ? 'narrow' : 'short',
    timeZone: 'UTC',
  });
  // 2024-01-01 was a Monday.
  return Array.from({ length: 7 }, (_, idx) => format.format(new Date(Date.UTC(2024, 0, 1 + idx))));
}

function monthDaysList(monthKey: string): string[] {
  const [y, m] = monthKey.split('-').map(Number);
  if (!y || !m) return [];
  const total = new Date(Date.UTC(y, m, 0)).getUTCDate();
  return Array.from({ length: total }, (_, idx) => `${monthKey}-${String(idx + 1).padStart(2, '0')}`);
}

function shiftMonth(monthKey: string, delta: number): string {
  const [y, m] = monthKey.split('-').map(Number);
  const d = new Date(Date.UTC(y, (m || 1) - 1 + delta, 1));
  return d.toISOString().slice(0, 7);
}

function formatMonthLabel(monthKey: string): string {
  const [y, m] = monthKey.split('-').map(Number);
  if (isChineseUi() || !y || !m) return i18n.t('stats.fishing.monthLabel', { year: y, month: m });
  return new Intl.DateTimeFormat(uiLanguage(), { year: 'numeric', month: 'long', timeZone: 'UTC' }).format(
    new Date(Date.UTC(y, m - 1, 1)),
  );
}

function formatCompactCount(val: number): string {
  return formatCompactFishCount(val);
}

function dayRarityCounts(
  day: FishingDayDoc | undefined,
  knownRarity: Record<string, string>,
): { gold: number; purple: number } {
  if (!day) return { gold: 0, purple: 0 };
  const mergedHint = day.fish_rarity ? { ...knownRarity, ...day.fish_rarity } : knownRarity;
  const fromNames = countFishMapByRarity(day.fish, mergedHint);
  return {
    gold: Math.max(fromNames.gold, day.summary?.gold_rarity_catches ?? 0),
    purple: Math.max(fromNames.purple, day.summary?.purple_catches ?? 0),
  };
}

export function FishingReportPanel({
  data,
  runId,
  expectedAccountKey,
  loading,
  error,
  onRefresh,
  onClear,
  clearing,
  monthKey: controlledMonthKey,
  onMonthKeyChange,
  selectedDay: controlledSelectedDay,
  onSelectedDayChange,
  hideToolbar = false,
  onNavigateFlows,
  onNavigateAssist,
  canOpenAssist = false,
  profitSettings: externalProfitSettings,
  onChangeProfitSettings: externalOnChangeProfitSettings,
}: {
  data: FishingStatsResponse | null;
  runId?: string;
  expectedAccountKey?: string;
  loading: boolean;
  error: string;
  onRefresh: () => void;
  onClear: (target: FishingClearTarget) => Promise<void>;
  clearing: boolean;
  monthKey?: string;
  onMonthKeyChange?: (next: string) => void;
  selectedDay?: string;
  onSelectedDayChange?: (next: string) => void;
  hideToolbar?: boolean;
  onNavigateFlows?: () => void;
  onNavigateAssist?: () => void;
  canOpenAssist?: boolean;
  profitSettings?: FishingProfitSettings;
  onChangeProfitSettings?: (next: FishingProfitSettings) => void;
}) {
  const { t, i18n: i18nCtx } = useTranslation();
  const lang = uiLanguage(i18nCtx.language);
  const num = (val: number) => val.toLocaleString(lang);
  const fishName = (name: string) => localizedCreatureName(name, lang);
  const T = (key: string, vars?: Record<string, unknown>) => t(`stats.fishing.panel.${key}`, vars);
  const server = useAppStore(state => state.gameServer);
  const todayKey = petitServerDayKey(Date.now(), server);
  const daysMap = useMemo(() => data?.stats?.days ?? {}, [data?.stats?.days]);
  const availableDayKeys = useMemo(() => Object.keys(daysMap).sort(), [daysMap]);

  const [internalMonthKey, setInternalMonthKey] = useState<string>(() => todayKey.slice(0, 7));
  const [internalSelectedDay, setInternalSelectedDay] = useState<string>(todayKey);
  const monthKey = controlledMonthKey ?? internalMonthKey;
  const setMonthKey = (next: string | ((prev: string) => string)) => {
    const resolved = typeof next === 'function' ? next(monthKey) : next;
    if (onMonthKeyChange) onMonthKeyChange(resolved);
    else setInternalMonthKey(resolved);
  };
  const selectedDay = controlledSelectedDay ?? internalSelectedDay;
  const setSelectedDay = (next: string) => {
    if (onSelectedDayChange) onSelectedDayChange(next);
    else setInternalSelectedDay(next);
  };
  const [timeScope, setTimeScope] = useStatsTab('scope', SCOPE_ORDER, 'month');
  const [leftView, setLeftView] = useStatsTab('chart', ['calendar', 'trend', 'hourly'], 'calendar');
  const [metric, setMetric] = useState<ChartMetric>('catches');
  const [hourlyMetric, setHourlyMetric] = useState<'catches' | 'rate'>('catches');
  const [fishFilter, setFishFilter] = useState<string>('all');
  const [modeFilter, setModeFilter] = useState<ModeFilter>('all');
  const [rankingLocationFilter, setRankingLocationFilter] = useState<FishLocationFilter>(
    DEFAULT_FISH_LOCATION_FILTER,
  );
  const [detailLocationFilter, setDetailLocationFilter] = useState<FishLocationFilter>(
    DEFAULT_FISH_LOCATION_FILTER,
  );
  const [profitScope, setProfitScope] = useState<'day' | 'month'>('day');
  // Collapsed by default. Switching the day or a filter resets the expansion during
  // render (including switching back to a filter that was expanded before).
  const sessionListKey = `${data?.selected_key ?? ''}|${selectedDay}|${modeFilter}|${fishFilter}|${detailLocationFilter.habitat}|${detailLocationFilter.area}`;
  const [sessionListExpansion, setSessionListExpansion] = useState({
    key: sessionListKey,
    expanded: false,
  });
  if (sessionListExpansion.key !== sessionListKey) {
    setSessionListExpansion({ key: sessionListKey, expanded: false });
  }
  const sessionsExpanded =
    sessionListExpansion.key === sessionListKey && sessionListExpansion.expanded;
  const [hoverDay, setHoverDay] = useState<string | null>(null);
  const [pendingClearTarget, setPendingClearTarget] = useState<FishingClearTarget | null>(null);
  const [previewCreatureId, setPreviewCreatureId] = useState<string | null>(null);
  const [localProfitSettings, setLocalProfitSettings] = useState<FishingProfitSettings>(() =>
    loadFishingProfitSettings(),
  );
  const profitSettings = externalProfitSettings ?? localProfitSettings;
  const TDash = (key: string, vars?: Record<string, unknown>) => t(`stats.fishing.dashboard.${key}`, vars);

  // ── 鱼种标签交互：单击看生物手册详情，双击切换 / 取消筛选 ──
  const speciesClickTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const clearSpeciesClickTimer = useCallback(() => {
    if (speciesClickTimer.current !== null) {
      clearTimeout(speciesClickTimer.current);
      speciesClickTimer.current = null;
    }
  }, []);
  useEffect(() => clearSpeciesClickTimer, [clearSpeciesClickTimer]);

  const applyFishFilter = useCallback((name: string, active = false) => {
    const next = active ? 'all' : name;
    setFishFilter(next);
    if (next !== 'all') setMetric('catches');
  }, []);

  const handleSpeciesChipClick = useCallback(
    (
      name: string,
      active: boolean,
      event: ReactMouseEvent<HTMLButtonElement>,
      fallbackToggles = true,
    ) => {
      clearSpeciesClickTimer();
      const creatureId = resolveFishCreatureId(name);
      // 手册未收录的鱼名（例如新版本新增鱼种）继续沿用原来的单击筛选；
      // 第二次 click 交给双击事件前的去重判断，避免与 onDoubleClick 重复切换。
      if (!creatureId) {
        if (event.detail > 1) return;
        applyFishFilter(name, fallbackToggles ? active : false);
        return;
      }
      if (event.detail > 1) return;
      speciesClickTimer.current = setTimeout(() => {
        speciesClickTimer.current = null;
        setPreviewCreatureId(creatureId);
      }, SPECIES_DOUBLE_CLICK_WINDOW);
    },
    [applyFishFilter, clearSpeciesClickTimer],
  );

  const handleSpeciesChipDoubleClick = useCallback(
    (name: string, active = false) => {
      clearSpeciesClickTimer();
      // 未收录鱼名只保留单击筛选，双击不再重复切换。
      if (!resolveFishCreatureId(name)) return;
      applyFishFilter(name, active);
    },
    [applyFishFilter, clearSpeciesClickTimer],
  );

  const handleChangeProfitSettings = (next: FishingProfitSettings) => {
    if (externalOnChangeProfitSettings) {
      externalOnChangeProfitSettings(next);
    } else {
      setLocalProfitSettings(next);
      saveFishingProfitSettings(next);
    }
  };

  const monthDays = useMemo(() => monthDaysList(monthKey), [monthKey]);
  const leadingEmptyCells = useMemo(() => {
    if (!monthDays.length) return 0;
    const [y, m] = monthKey.split('-').map(Number);
    const weekday = new Date(Date.UTC(y, m - 1, 1)).getUTCDay();
    return (weekday + 6) % 7;
  }, [monthDays.length, monthKey]);

  const knownFishRarity = useMemo(() => {
    const map: Record<string, string> = {};
    for (const [name, info] of Object.entries(data?.stats?.totals?.fish ?? {})) {
      if (info?.rarity === 'gold' || info?.rarity === 'purple') {
        map[name] = info.rarity;
      }
    }
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, r] of Object.entries(dayDoc.fish_rarity ?? {})) {
        if (r === 'gold' || (r === 'purple' && map[name] !== 'gold')) {
          map[name] = r;
        }
      }
    }
    return map;
  }, [data?.stats?.totals?.fish, daysMap]);

  const availableSpecies = useMemo(() => {
    const totals = new Map<string, number>();
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, qty] of Object.entries(dayDoc.fish ?? {})) {
        if (qty > 0) totals.set(name, (totals.get(name) ?? 0) + qty);
      }
    }
    return [...totals.entries()].sort((a, b) => {
      const ra = raritySortRank(getFishRarity(a[0], knownFishRarity[a[0]]));
      const rb = raritySortRank(getFishRarity(b[0], knownFishRarity[b[0]]));
      if (ra !== rb) return ra - rb;
      return b[1] - a[1] || localizedCreatureName(a[0], lang).localeCompare(localizedCreatureName(b[0], lang), lang);
    });
  }, [daysMap, knownFishRarity, lang]);

  useEffect(() => {
    if (!loading && fishFilter !== 'all' && !availableSpecies.some(([name]) => name === fishFilter)) {
      setFishFilter('all');
    }
  }, [availableSpecies, fishFilter, loading]);

  const selectedDoc = daysMap[selectedDay];
  const hasSpotHistory = selectedDoc?.sessions?.some((session) => session.mode === 'spot') ?? false;
  useEffect(() => {
    if (!loading && modeFilter === 'spot' && !hasSpotHistory) setModeFilter('all');
  }, [loading, modeFilter, hasSpotHistory]);

  const calendarPeak = useMemo(() => {
    let maxVal = 1;
    for (const day of monthDays) {
      const doc = daysMap[day];
      const v =
        fishFilter !== 'all' ? (doc?.fish?.[fishFilter] ?? 0) : (doc?.summary?.catches ?? 0);
      if (v > maxVal) maxVal = v;
    }
    return maxVal;
  }, [daysMap, fishFilter, monthDays]);

  const selectedDayRarityMap = useMemo(
    () => (selectedDoc?.fish_rarity ? { ...knownFishRarity, ...selectedDoc.fish_rarity } : knownFishRarity),
    [knownFishRarity, selectedDoc?.fish_rarity],
  );

  const selectedDayRarityCounts = useMemo(
    () => dayRarityCounts(selectedDoc, knownFishRarity),
    [knownFishRarity, selectedDoc],
  );

  const selectedDayFish = useMemo(() => {
    const entries = Object.entries(selectedDoc?.fish ?? {}).filter(([, qty]) => qty > 0);
    return entries.sort((a, b) => {
      const ra = raritySortRank(getFishRarity(a[0], selectedDayRarityMap[a[0]]));
      const rb = raritySortRank(getFishRarity(b[0], selectedDayRarityMap[b[0]]));
      if (ra !== rb) return ra - rb;
      return b[1] - a[1] || localizedCreatureName(a[0], lang).localeCompare(localizedCreatureName(b[0], lang), lang);
    });
  }, [selectedDoc?.fish, selectedDayRarityMap, lang]);

  const detailSpeciesNames = useMemo(() => {
    const names = new Set<string>();
    for (const [name] of selectedDayFish) names.add(name);
    for (const session of selectedDoc?.sessions ?? []) {
      for (const [name, qty] of Object.entries(session.fish ?? {})) {
        if (qty > 0) names.add(name);
      }
    }
    return names;
  }, [selectedDayFish, selectedDoc?.sessions]);

  const detailUnclassifiedCount = useMemo(
    () => countUnclassifiedSpecies(detailSpeciesNames),
    [detailSpeciesNames],
  );

  const detailHasUnidentified = useMemo(
    () =>
      (selectedDoc?.summary?.unidentified_catches ?? 0) > 0 ||
      (selectedDoc?.sessions ?? []).some((session) => (session.unidentified_catches ?? 0) > 0),
    [selectedDoc?.sessions, selectedDoc?.summary?.unidentified_catches],
  );

  const detailLocationActive = isFishLocationFiltered(detailLocationFilter);
  const detailAllowsUnidentified =
    !detailLocationActive ||
    detailLocationFilter.habitat === 'unclassified' ||
    detailLocationFilter.area === 'unclassified';

  const filteredDaySpecies = useMemo(() => {
    const items = selectedDayFish.map(([name, count]) => ({
      name,
      count,
      rarity: getFishRarity(name, selectedDayRarityMap[name]),
      radiantCount: selectedDoc?.radiant_fish?.[name] ?? 0,
    }));
    return filterAndRecalculateRanking(items, detailLocationFilter);
  }, [detailLocationFilter, selectedDayFish, selectedDayRarityMap, selectedDoc?.radiant_fish]);

  /** 仅受模式/单鱼种筛选影响的场次列表（供当日收益估算使用，不受明细水域筛选联动影响）。 */
  const baseFilteredSessions = useMemo(() => {
    const raw = [...(selectedDoc?.sessions ?? [])].reverse();
    return raw.filter((session) => {
      if (modeFilter !== 'all' && session.mode !== modeFilter) return false;
      if (fishFilter !== 'all' && !(session.fish && (session.fish[fishFilter] ?? 0) > 0)) {
        return false;
      }
      return true;
    });
  }, [fishFilter, modeFilter, selectedDoc?.sessions]);

  /** 供单次钓鱼流水展示的场次列表（在模式/单鱼种基础上叠加明细出没地/地区筛选）。 */
  const filteredSessions = useMemo(() => {
    if (!detailLocationActive) return baseFilteredSessions;
    return baseFilteredSessions.filter((session) => {
      const hasMatchingFish = Object.entries(session.fish ?? {}).some(
        ([name, qty]) => qty > 0 && matchesFishLocation(name, detailLocationFilter),
      );
      const hasMatchingUnidentified =
        detailAllowsUnidentified && (session.unidentified_catches ?? 0) > 0;
      return hasMatchingFish || hasMatchingUnidentified;
    });
  }, [
    baseFilteredSessions,
    detailAllowsUnidentified,
    detailLocationActive,
    detailLocationFilter,
  ]);

  const { visible: visibleSessions, hasMore: hasMoreSessions, hiddenCount: hiddenSessionCount } = useMemo(
    () => collapseSessions(filteredSessions, sessionsExpanded),
    [filteredSessions, sessionsExpanded],
  );

  const monthProfitEstimate = useMemo(() => {
    const fishMap: Record<string, number> = {};
    const radiantMap: Record<string, number> = {};
    let unidentified = 0;
    let durationSecs = 0;

    for (const day of monthDays) {
      const doc = daysMap[day];
      if (!doc) continue;
      durationSecs += doc.summary?.duration_secs ?? 0;
      if (fishFilter === 'all') {
        unidentified += doc.summary?.unidentified_catches ?? 0;
        for (const [name, qty] of Object.entries(doc.fish ?? {})) {
          if (qty > 0) fishMap[name] = (fishMap[name] ?? 0) + qty;
        }
        for (const [name, qty] of Object.entries(doc.radiant_fish ?? {})) {
          if (qty > 0) radiantMap[name] = (radiantMap[name] ?? 0) + qty;
        }
      } else {
        const qty = doc.fish?.[fishFilter] ?? 0;
        if (qty > 0) fishMap[fishFilter] = (fishMap[fishFilter] ?? 0) + qty;
        const rQty = doc.radiant_fish?.[fishFilter] ?? 0;
        if (rQty > 0) radiantMap[fishFilter] = (radiantMap[fishFilter] ?? 0) + rQty;
      }
    }

    return estimateFishingProfit(
      {
        fish: fishMap,
        fishRarity: knownFishRarity,
        radiantFish: radiantMap,
        unidentifiedCatches: unidentified,
        durationSecs: fishFilter === 'all' ? durationSecs : 0,
      },
      profitSettings,
    );
  }, [daysMap, fishFilter, knownFishRarity, monthDays, profitSettings]);

  const selectedDayProfitEstimate = useMemo(() => {
    if (modeFilter === 'all' && fishFilter === 'all') {
      return estimateFishingProfit(
        {
          fish: selectedDoc?.fish,
          fishRarity: selectedDayRarityMap,
          radiantFish: selectedDoc?.radiant_fish,
          unidentifiedCatches: selectedDoc?.summary?.unidentified_catches,
          durationSecs: selectedDoc?.summary?.duration_secs,
        },
        profitSettings,
      );
    }

    const fishMap: Record<string, number> = {};
    const radiantMap: Record<string, number> = {};
    let unidentified = 0;
    let durationSecs = 0;

    for (const session of baseFilteredSessions) {
      durationSecs += session.duration_secs ?? 0;
      if (fishFilter === 'all') {
        unidentified += session.unidentified_catches ?? 0;
        for (const [name, qty] of Object.entries(session.fish ?? {})) {
          if (qty > 0) fishMap[name] = (fishMap[name] ?? 0) + qty;
        }
        for (const [name, qty] of Object.entries(session.radiant_fish ?? {})) {
          if (qty > 0) radiantMap[name] = (radiantMap[name] ?? 0) + qty;
        }
      } else {
        const qty = session.fish?.[fishFilter] ?? 0;
        if (qty > 0) fishMap[fishFilter] = (fishMap[fishFilter] ?? 0) + qty;
        const rQty = session.radiant_fish?.[fishFilter] ?? 0;
        if (rQty > 0) radiantMap[fishFilter] = (radiantMap[fishFilter] ?? 0) + rQty;
      }
    }

    return estimateFishingProfit(
      {
        fish: fishMap,
        fishRarity: selectedDayRarityMap,
        radiantFish: radiantMap,
        unidentifiedCatches: unidentified,
        durationSecs: fishFilter === 'all' ? durationSecs : 0,
      },
      profitSettings,
    );
  }, [
    baseFilteredSessions,
    fishFilter,
    modeFilter,
    profitSettings,
    selectedDayRarityMap,
    selectedDoc,
  ]);

  const scopeSnapshot = useMemo(
    () =>
      buildFishingScopeSnapshot({
        server,
        scope: timeScope,
        runId,
        daysMap,
        totals: data?.stats?.totals,
        todayKey,
        monthKey,
        knownRarity: knownFishRarity,
        fishFilter,
        profitSettings,
      }),
    [data?.stats?.totals, daysMap, fishFilter, knownFishRarity, monthKey, profitSettings, runId, timeScope, todayKey, server],
  );

  const scopeBadgeCounts = useMemo(() => {
    const todayCatches = daysMap[todayKey]?.summary?.catches ?? 0;
    const weekCatches = sumDaysCatches(daysMap, buildRecentDayKeys(todayKey, 7));
    const monthCatches = sumDaysCatches(daysMap, monthDays);
    const sessionCatches = scopeSnapshot.latestSession?.catches ?? 0;
    const historyCatches = Math.max(
      data?.stats?.totals?.total_catches ?? 0,
      sumDaysCatches(daysMap, availableDayKeys),
    );
    return {
      session: sessionCatches,
      today: todayCatches,
      week: weekCatches,
      month: monthCatches,
      history: historyCatches,
    };
  }, [
    availableDayKeys,
    data?.stats?.totals?.total_catches,
    daysMap,
    monthDays,
    scopeSnapshot.latestSession?.catches,
    todayKey,
  ]);

  const trendDayKeys = useMemo(() => {
    if (timeScope === 'week') return scopeSnapshot.dayKeys;
    if (timeScope === 'history') {
      return availableDayKeys.length > 30 ? availableDayKeys.slice(-30) : availableDayKeys;
    }
    return monthDays;
  }, [availableDayKeys, monthDays, scopeSnapshot.dayKeys, timeScope]);

  const trendPoints = useMemo(
    () => buildDailyTrendSeries(daysMap, trendDayKeys, metric, fishFilter, knownFishRarity),
    [daysMap, fishFilter, knownFishRarity, metric, trendDayKeys],
  );

  const hourlyPoints = useMemo(
    () => buildHourlySeries(scopeSnapshot.hourly),
    [scopeSnapshot.hourly],
  );

  const bestScopeProfit = Math.max(
    scopeSnapshot.profit.directWeighted,
    scopeSnapshot.profit.soupStrategyWeighted,
  );
  const bestScopeProfitPerHour = Math.max(
    scopeSnapshot.profit.directCoinsPerHour,
    scopeSnapshot.profit.soupCoinsPerHour,
  );
  const scopeCatchesTitle =
    fishFilter !== 'all'
      ? timeScope === 'month'
        ? T('cards.filteredSpecies', { name: fishName(fishFilter) })
        : TDash('kpi.filteredCatchesTitle', { scope: TDash(`scope.${timeScope}`), name: fishName(fishFilter) })
      : timeScope === 'month'
        ? T('cards.monthCatches')
        : TDash(`kpi.catchesTitle.${timeScope}`);
  const filteredSpeciesRarity =
    fishFilter !== 'all' ? getFishRarity(fishFilter, knownFishRarity[fishFilter]) : null;
  const scopeComparisonLabel =
    timeScope === 'session'
      ? TDash('compare.vsSessionAvg')
      : timeScope === 'today'
        ? TDash('compare.vsYesterday')
        : timeScope === 'week'
          ? TDash('compare.vsPrevWeek')
          : timeScope === 'month'
            ? TDash('compare.vsPrevMonth')
            : TDash('compare.allHistory');

  const activeProfitEstimate =
    profitScope === 'day'
      ? selectedDayProfitEstimate
      : timeScope === 'month'
        ? monthProfitEstimate
        : scopeSnapshot.profit;
  const activeProfitFilterHint = useMemo(() => {
    const parts: string[] = [];
    if (profitScope === 'day' && modeFilter !== 'all') {
      parts.push(T('profit.filterMode', { mode: MODE_META[modeFilter].label }));
    }
    if (fishFilter !== 'all') {
      parts.push(T('profit.filterFish', { name: localizedCreatureName(fishFilter, lang) }));
    }
    return parts.length > 0 ? T('profit.filterHint', { parts: parts.join(' · ') }) : undefined;
    // `lang` re-runs the memo on language switches (T/MODE_META read the active locale).
  }, [fishFilter, modeFilter, profitScope, lang]);

  const activeHoverDay = hoverDay ?? selectedDay;
  const activeHoverDoc = daysMap[activeHoverDay];
  const activeHoverCatches =
    fishFilter !== 'all'
      ? (activeHoverDoc?.fish?.[fishFilter] ?? 0)
      : (activeHoverDoc?.summary?.catches ?? 0);
  const activeHoverRarity = dayRarityCounts(activeHoverDoc, knownFishRarity);

  const clearTarget = useMemo(
    () => resolveClearAccountTarget(data, expectedAccountKey),
    [data, expectedAccountKey],
  );

  const handleExportJson = () => {
    if (!data?.stats || !clearTarget) return;
    const blob = new Blob([JSON.stringify(data.stats, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = buildFishingStatsExportFilename(clearTarget.key, todayKey);
    a.click();
    URL.revokeObjectURL(url);
  };

  const latestRecordedDay = availableDayKeys[availableDayKeys.length - 1];
  const hasAnyStats = availableDayKeys.length > 0;

  return (
    <div className="flex flex-col gap-4 shrink-0 lg:min-h-0 lg:flex-1">
      {/* 独立嵌入模式下的控制条（桌面端统计页已上提至统一 56px 顶栏，不重复渲染） */}
      {!hideToolbar && (
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-bg-elevated px-4 py-3">
          <div className="flex items-center gap-2">
            <CalendarDays className="h-4 w-4 text-accent" />
            <span className="text-sm font-semibold text-text-primary">{T('toolbar.title')}</span>
            <span className="hidden text-xs text-text-muted sm:inline">
              {T('toolbar.subtitle')}
            </span>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center rounded-md border border-border bg-bg-canvas">
              <button
                type="button"
                onClick={() => setMonthKey((prev) => shiftMonth(prev, -1))}
                aria-label={T('toolbar.prevMonth')}
                className="rounded-l-md p-1.5 text-text-secondary hover:bg-bg-hover"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-24 px-2 text-center text-xs font-medium tabular-nums text-text-primary">
                {formatMonthLabel(monthKey)}
              </span>
              <button
                type="button"
                onClick={() => setMonthKey((prev) => shiftMonth(prev, 1))}
                aria-label={T('toolbar.nextMonth')}
                className="rounded-r-md p-1.5 text-text-secondary hover:bg-bg-hover"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
            <button
              type="button"
              onClick={() => {
                setMonthKey(todayKey.slice(0, 7));
                setSelectedDay(todayKey);
              }}
              className="mp-btn mp-btn-sm"
            >
              {T('toolbar.today')}
            </button>
            {latestRecordedDay && latestRecordedDay !== selectedDay && (
              <button
                type="button"
                onClick={() => {
                  setMonthKey(latestRecordedDay.slice(0, 7));
                  setSelectedDay(latestRecordedDay);
                }}
                className="mp-btn mp-btn-sm"
              >
                {T('toolbar.latest')}
              </button>
            )}
            <button
              type="button"
              onClick={handleExportJson}
              disabled={loading || !availableDayKeys.length || !clearTarget}
              data-mp-tooltip={T('toolbar.exportTitle')}
              className="mp-btn mp-btn-sm"
            >
              <Download className="h-3.5 w-3.5" />
              <span>{T('toolbar.export')}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                if (clearTarget) setPendingClearTarget(clearTarget);
              }}
              disabled={clearing || loading || !availableDayKeys.length || !clearTarget}
              data-mp-tooltip={T('toolbar.clearTitle')}
              className="mp-btn mp-btn-sm mp-btn-ghost text-error"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>{T('toolbar.clear')}</span>
            </button>
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="mp-btn mp-btn-sm"
            >
              <RefreshCw className={clsx('h-3.5 w-3.5', loading && 'animate-spin')} />
              <span>{T('toolbar.refresh')}</span>
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-md border border-warning/30 bg-warning/10 px-4 py-3 text-xs text-warning">
          {T('loadError', { error })}
        </div>
      )}

      {/* 顶部时间范围筛选与对比条（含水波/鱼泡可爱装饰） */}
      <section className="mp-card mp-fish-banner relative shrink-0 overflow-hidden px-4 py-3">
        <FishingHeaderBackdrop />
        <div className="relative z-10 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <span className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl mp-accent-tint">
              <Fish className="h-4 w-4" aria-hidden="true" />
            </span>
            <div
              role="group"
              aria-label={TDash('scope.label')}
              className="mp-segmented flex-wrap"
            >
              {SCOPE_ORDER.map((scopeKey) => {
                const active = timeScope === scopeKey;
                const badge = scopeBadgeCounts[scopeKey];
                return (
                  <button
                    key={scopeKey}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setTimeScope(scopeKey);
                      if (scopeKey === 'today') {
                        setMonthKey(todayKey.slice(0, 7));
                        setSelectedDay(todayKey);
                      } else if (scopeKey === 'session' && scopeSnapshot.latestSessionDay) {
                        setMonthKey(scopeSnapshot.latestSessionDay.slice(0, 7));
                        setSelectedDay(scopeSnapshot.latestSessionDay);
                      }
                    }}
                    className={clsx(
                      'mp-seg-item inline-flex items-center gap-1.5 tabular-nums',
                      active && 'active',
                    )}
                  >
                    <span>{TDash(`scope.${scopeKey}`)}</span>
                    {badge > 0 && (
                      <span
                        className={clsx(
                          'rounded-full px-1.5 py-0.2 text-micro leading-4',
                          active
                            ? 'bg-[var(--mp-accent-soft)] text-accent font-semibold'
                            : 'bg-bg-panel text-text-muted',
                        )}
                      >
                        {formatCompactCount(badge)}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs tabular-nums">
            {fishFilter !== 'all' && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-accent/35 bg-[var(--mp-accent-soft)] pl-1.5 pr-2 py-0.5 font-medium text-accent">
                <FishAvatar name={fishFilter} rarity={getFishRarity(fishFilter, knownFishRarity[fishFilter])} size={18} rounded />
                <span>{fishName(fishFilter)}</span>
                <button
                  type="button"
                  onClick={() => setFishFilter('all')}
                  aria-label={T('detail.clearFishFilter')}
                  className="ml-0.5 rounded-full p-0.5 hover:bg-bg-hover"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            )}
            {scopeSnapshot.comparison.hasBaseline ? (
              <span
                className={clsx(
                  'mp-pill',
                  scopeSnapshot.comparison.catchesDiff > 0
                    ? 'mp-pill-ok'
                    : scopeSnapshot.comparison.catchesDiff < 0
                      ? 'mp-pill-warn'
                      : 'mp-pill-neutral',
                )}
              >
                {scopeSnapshot.comparison.catchesDiff > 0 && (
                  <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
                )}
                {scopeSnapshot.comparison.catchesDiff < 0 && (
                  <ArrowDownRight className="h-3 w-3" aria-hidden="true" />
                )}
                <span>
                  {scopeSnapshot.comparison.catchesDeltaPct !== null
                    ? TDash('compare.deltaPct', {
                        base: scopeComparisonLabel,
                        sign: scopeSnapshot.comparison.catchesDeltaPct > 0 ? '+' : '',
                        pct: scopeSnapshot.comparison.catchesDeltaPct,
                      })
                    : TDash('compare.deltaCount', {
                        base: scopeComparisonLabel,
                        sign: scopeSnapshot.comparison.catchesDiff > 0 ? '+' : '',
                        diff: num(scopeSnapshot.comparison.catchesDiff),
                      })}
                </span>
              </span>
            ) : (
              <span className="mp-pill mp-pill-neutral">
                <Sparkles className="h-3 w-3 text-accent" aria-hidden="true" />
                <span>
                  {timeScope === 'session' && scopeSnapshot.latestSession
                    ? `${formatTimeOnly(scopeSnapshot.latestSession.started_at, server)} · ${MODE_META[scopeSnapshot.latestSession.mode as FishingMode]?.shortLabel ?? scopeSnapshot.latestSession.mode}`
                    : timeScope === 'month'
                      ? formatMonthLabel(monthKey)
                      : timeScope === 'today'
                        ? todayKey
                        : timeScope === 'week'
                          ? `${scopeSnapshot.dayKeys[0]?.slice(5) ?? ''} – ${scopeSnapshot.dayKeys[scopeSnapshot.dayKeys.length - 1]?.slice(5) ?? ''}`
                          : TDash('compare.allHistory')}
                </span>
              </span>
            )}
          </div>
        </div>
      </section>

      {/* 顶部 4 张独立核心指标卡：渔获总数 / 钓鱼时长 / 每小时渔获 / 预计收益 */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 shrink-0">
        {/* 1. 渔获总数（按单鱼种筛选时同步切换为该鱼种数量与占比口径） */}
        <div className="mp-card mp-fish-card mp-fish-kpi p-3.5 sm:p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-text-secondary truncate">{scopeCatchesTitle}</span>
            {fishFilter !== 'all' && filteredSpeciesRarity ? (
              <FishAvatar name={fishFilter} rarity={filteredSpeciesRarity} size={28} rounded />
            ) : (
              <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl mp-accent-tint">
                <Fish className="h-3.5 w-3.5" aria-hidden="true" />
              </span>
            )}
          </div>
          <div className="text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1.5">
            <span>{num(fishFilter === 'all' ? scopeSnapshot.catches : scopeSnapshot.filteredFishTotal)}</span>
            <span className="text-reading font-medium text-text-secondary">{T('units.fish')}</span>
          </div>
          {fishFilter !== 'all' && filteredSpeciesRarity ? (
            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-xs text-text-muted tabular-nums">
              <RarityStarPill rarity={filteredSpeciesRarity} compact />
              {scopeSnapshot.filteredRadiantTotal > 0 && (
                <RadiantBadge count={scopeSnapshot.filteredRadiantTotal} />
              )}
              <span>
                {TDash('kpi.filteredShareLine', {
                  pct: scopeSnapshot.filteredSharePct,
                  total: num(scopeSnapshot.catches),
                })}
              </span>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-xs text-text-muted tabular-nums">
              <span className="font-semibold mp-rarity-gold">
                {T('cards.gold', { n: num(scopeSnapshot.goldQuality) })}
              </span>
              <span>·</span>
              <span className="font-semibold mp-rarity-purple">
                {T('cards.purple', { n: num(scopeSnapshot.purpleQuality) })}
              </span>
              <span>·</span>
              <span className="font-semibold mp-rarity-radiant">
                {T('cards.radiant', { n: num(scopeSnapshot.radiant) })}
              </span>
              {scopeSnapshot.goldEdge > 0 && (
                <>
                  <span>·</span>
                  <span>{T('cards.goldEdge', { n: scopeSnapshot.goldEdge })}</span>
                </>
              )}
              {scopeSnapshot.newCatches > 0 && (
                <>
                  <span>·</span>
                  <span>{T('cards.newHandbook', { n: scopeSnapshot.newCatches })}</span>
                </>
              )}
            </div>
          )}
        </div>

        {/* 2. 钓鱼时长 */}
        <div className="mp-card mp-fish-card mp-fish-kpi p-3.5 sm:p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-text-secondary truncate">{TDash('kpi.durationTitle')}</span>
            <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl mp-accent-tint">
              <Clock3 className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
          </div>
          <div className="text-lg sm:text-2xl font-bold leading-6 sm:leading-7 tabular-nums text-text-primary">
            {formatDuration(scopeSnapshot.durationSecs)}
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {scopeSnapshot.casts > 0
              ? TDash('kpi.durationMetaWithCasts', {
                  sessions: num(scopeSnapshot.sessions),
                  rate: scopeSnapshot.catchRate,
                  casts: num(scopeSnapshot.casts),
                })
              : T('cards.activeLine', { days: scopeSnapshot.activeDays, eats: scopeSnapshot.eats })}
          </div>
        </div>

        {/* 3. 每小时渔获（效率） */}
        <div className="mp-card mp-fish-card mp-fish-kpi p-3.5 sm:p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-text-secondary truncate">{TDash('kpi.cphTitle')}</span>
            <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl mp-accent-tint">
              <Gauge className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
          </div>
          <div className="text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1.5">
            <span>{scopeSnapshot.cph > 0 ? scopeSnapshot.cph : '0'}</span>
            <span className="text-reading font-medium text-text-secondary">{TDash('kpi.cphUnit')}</span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {scopeSnapshot.casts > 0
              ? T('cards.escapeLine', { escaped: scopeSnapshot.escaped, timeouts: scopeSnapshot.timeouts })
              : T('cards.noCasts')}
          </div>
        </div>

        {/* 4. 预计收益 + 高频鱼种预览 */}
        <div className="mp-card mp-fish-card mp-fish-kpi p-3.5 sm:p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-text-secondary truncate">{TDash('kpi.profitTitle')}</span>
            <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl mp-accent-tint">
              <Coins className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
          </div>
          <div className="text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1.5">
            <span>{scopeSnapshot.profit.pricedCount > 0 ? formatDough(bestScopeProfit) : '—'}</span>
            {scopeSnapshot.profit.pricedCount > 0 && (
              <span className="text-reading font-medium text-text-secondary">
                {t('stats.fishing.profitCard.coins')}
              </span>
            )}
          </div>
          <div className="flex items-center justify-between gap-2 text-xs text-text-muted tabular-nums min-w-0">
            {scopeSnapshot.topSpecies ? (
              <span className="inline-flex items-center gap-1.5 min-w-0">
                <FishAvatar
                  name={scopeSnapshot.topSpecies.name}
                  rarity={scopeSnapshot.topSpecies.rarity}
                  size={18}
                  rounded
                />
                <span className="truncate font-medium text-text-secondary">
                  {fishName(scopeSnapshot.topSpecies.name)}
                </span>
                <span className="shrink-0">×{num(scopeSnapshot.topSpecies.count)}</span>
              </span>
            ) : (
              <span>{T('cards.noSpecies')}</span>
            )}
            {bestScopeProfitPerHour > 0 && (
              <span className="shrink-0 font-semibold text-accent">
                {t('stats.fishing.profitCard.perHour', { n: formatDough(bestScopeProfitPerHour) })}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* 空态：可爱星布谷地池塘插画 + 趣味引导文案 */}
      {!loading && !hasAnyStats ? (
        <section className="mp-card mp-fish-card mp-fish-empty flex-1 min-h-72 flex flex-col items-center justify-center text-center gap-3.5 p-8">
          <FishingEmptyIllustration />
          <div className="space-y-1.5 max-w-[460px]">
            <h2 className="text-base font-bold text-text-primary text-balance">{T('empty.title')}</h2>
            <p className="text-xs font-medium text-accent">{TDash('empty.cuteSubtitle')}</p>
            <p className="text-reading leading-5 text-text-muted text-pretty">
              {T('empty.body')}
            </p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
            {onNavigateFlows && (
              <button type="button" onClick={onNavigateFlows} className="mp-btn mp-btn-sm mp-btn-primary">
                {T('empty.goFlows')}
              </button>
            )}
            {canOpenAssist && onNavigateAssist && (
              <button type="button" onClick={onNavigateAssist} className="mp-btn mp-btn-sm">
                {T('empty.openAssist')}
              </button>
            )}
          </div>
        </section>
      ) : (
        <FishingLayout modules={{
          charts: (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 shrink-0">
            <section className="mp-card mp-fish-card xl:col-span-7 flex flex-col min-w-0">
              <div className="mp-card-head flex-wrap">
                <div className="flex items-center gap-2 min-w-0">
                  <h2 className="mp-card-title truncate">
                    {leftView === 'hourly'
                      ? TDash('chart.hourlyTitle')
                      : leftView === 'trend' && timeScope === 'week'
                        ? TDash('chart.weekTrendTitle')
                        : leftView === 'trend' && timeScope === 'history'
                          ? TDash('chart.historyTrendTitle')
                          : T('calendar.title', { month: formatMonthLabel(monthKey) })}
                  </h2>
                  <span className="hidden sm:inline text-xs text-text-muted shrink-0">
                    {leftView === 'calendar'
                      ? T('calendar.hintCalendar')
                      : leftView === 'hourly'
                        ? TDash('chart.hintHourly')
                        : T('calendar.hintTrend')}
                  </span>
                </div>
                <div className="mp-segmented shrink-0">
                  <button
                    type="button"
                    onClick={() => setLeftView('calendar')}
                    className={clsx('mp-seg-item', leftView === 'calendar' && 'active')}
                  >
                    {T('calendar.viewCalendar')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setLeftView('trend')}
                    className={clsx('mp-seg-item', leftView === 'trend' && 'active')}
                  >
                    {T('calendar.viewTrend')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setLeftView('hourly')}
                    className={clsx('mp-seg-item', leftView === 'hourly' && 'active')}
                  >
                    {TDash('chart.viewHourly')}
                  </button>
                </div>
              </div>

              {leftView === 'calendar' ? (
                <div
                  className="p-4 flex flex-col gap-2.5 flex-1 justify-between"
                  onMouseLeave={() => setHoverDay(null)}
                >
                  <div className="space-y-1.5">
                    <div className="grid grid-cols-7 gap-1 text-center text-xs font-medium text-text-muted">
                      {weekdayLabels().map((wd, idx) => (
                        <div key={idx} className="py-0.5">
                          {wd}
                        </div>
                      ))}
                    </div>
                    <div className="grid grid-cols-7 gap-1.5">
                      {Array.from({ length: leadingEmptyCells }).map((_, idx) => (
                        <div key={`pad-${idx}`} className="h-[52px] rounded-xl bg-bg-canvas/45" />
                      ))}
                      {monthDays.map((day) => {
                        const dayNum = Number(day.slice(8, 10));
                        const doc = daysMap[day];
                        const s = doc?.summary;
                        const filteredQty = fishFilter !== 'all' ? (doc?.fish?.[fishFilter] ?? 0) : 0;
                        const intensityRaw = fishFilter !== 'all' ? filteredQty : (s?.catches ?? 0);
                        const hasActivity =
                          fishFilter !== 'all'
                            ? filteredQty > 0
                            : (s?.sessions ?? doc?.sessions?.length ?? 0) > 0;
                        const ratio = intensityRaw > 0 ? Math.min(1, intensityRaw / calendarPeak) : 0;
                        const isSelected = day === selectedDay;
                        const isToday = day === todayKey;
                        const rc = dayRarityCounts(doc, knownFishRarity);
                        const hasGoldFish = rc.gold > 0;
                        const hasPurpleFish = rc.purple > 0;
                        const hasRadiantFish = (s?.radiant_catches ?? 0) > 0;
                        const hasGoldShadow = (s?.gold_catches ?? 0) > 0;
                        return (
                          <button
                            key={day}
                            type="button"
                            aria-pressed={isSelected}
                            onMouseEnter={() => setHoverDay(day)}
                            onClick={() => setSelectedDay(day)}
                            className={clsx(
                              'relative flex h-[52px] flex-col justify-between rounded-xl border p-1.5 text-left transition-[border-color,background-color,transform] duration-150 overflow-hidden',
                              isSelected
                                ? 'mp-btn-selected'
                                : hasActivity
                                  ? 'border-border bg-bg-canvas hover:border-accent/55 hover:-translate-y-[1px]'
                                  : 'border-border/50 bg-bg-canvas/40 text-text-muted hover:bg-bg-hover/40',
                            )}
                            style={
                              !isSelected && ratio > 0
                                ? {
                                    backgroundColor: `color-mix(in srgb, var(--color-accent) ${Math.round(8 + ratio * 18)}%, transparent)`,
                                  }
                                : undefined
                            }
                          >
                            <div className="flex items-center justify-between gap-0.5 min-w-0">
                              <span
                                className={clsx(
                                  'text-xs font-semibold tabular-nums leading-none shrink-0',
                                  isToday ? 'text-accent' : 'text-text-primary',
                                )}
                              >
                                {dayNum}
                              </span>
                              {(hasGoldFish || hasPurpleFish || hasRadiantFish || hasGoldShadow) && (
                                <span className="inline-flex items-center gap-0.5 shrink-0">
                                  {hasRadiantFish && (
                                    <span
                                      className="h-1.5 w-1.5 rounded-full bg-radiant"
                                      data-mp-tooltip={T('calendar.dotRadiant', { n: s!.radiant_catches })}
                                    />
                                  )}
                                  {(hasGoldFish || hasGoldShadow) && (
                                    <span
                                      className="h-1.5 w-1.5 rounded-full bg-gold"
                                      data-mp-tooltip={
                                        hasGoldFish
                                          ? hasGoldShadow
                                            ? T('calendar.dotGoldWithEdge', { n: rc.gold, edge: s!.gold_catches })
                                            : T('calendar.dotGold', { n: rc.gold })
                                          : T('calendar.dotEdge', { n: s!.gold_catches })
                                      }
                                    />
                                  )}
                                  {hasPurpleFish && (
                                    <span
                                      className="h-1.5 w-1.5 rounded-full bg-purple"
                                      data-mp-tooltip={T('calendar.dotPurple', { n: rc.purple })}
                                    />
                                  )}
                                </span>
                              )}
                            </div>
                            <div className="truncate text-xs font-medium tabular-nums text-text-secondary leading-none">
                              {fishFilter !== 'all'
                                ? filteredQty > 0
                                  ? `×${formatCompactCount(filteredQty)}`
                                  : ''
                                : (s?.catches ?? 0) > 0
                                  ? formatCompactCount(s!.catches!)
                                  : hasActivity
                                    ? '·'
                                    : ''}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* 日历底部悬停预览条 */}
                  <div className="pt-2.5 border-t border-border flex flex-wrap items-center justify-between gap-2 text-xs text-text-secondary tabular-nums">
                    <span className="font-semibold text-text-primary">{activeHoverDay}</span>
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                      <span>{T('units.fishCount', { n: num(activeHoverCatches) })}</span>
                      {activeHoverRarity.gold > 0 && (
                        <span className="font-semibold mp-rarity-gold">
                          {T('cards.gold', { n: activeHoverRarity.gold })}
                        </span>
                      )}
                      {activeHoverRarity.purple > 0 && (
                        <span className="font-semibold mp-rarity-purple">
                          {T('cards.purple', { n: activeHoverRarity.purple })}
                        </span>
                      )}
                      {(activeHoverDoc?.summary?.duration_secs ?? 0) > 0 && (
                        <span className="text-text-muted">
                          {formatDuration(activeHoverDoc!.summary!.duration_secs!)}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <FishingTrendChart
                  mode={leftView}
                  trendPoints={trendPoints}
                  hourlyPoints={hourlyPoints}
                  metric={metric}
                  onMetricChange={setMetric}
                  selectedDay={selectedDay}
                  onSelectDay={setSelectedDay}
                  hourlyMetric={hourlyMetric}
                  onHourlyMetricChange={setHourlyMetric}
                />
              )}
            </section>

            {/* 右侧：品质与星级占比环形图 */}
            <FishingQualityDonutCard
              className="xl:col-span-5"
              gold={scopeSnapshot.goldQuality}
              purple={scopeSnapshot.purpleQuality}
              normal={scopeSnapshot.normalQuality}
              radiant={scopeSnapshot.radiant}
              totalCatches={scopeSnapshot.catches}
              starWeights={profitSettings.starWeights}
            />
          </div>
          ),
          ranking: (
          <FishingSpeciesRankingCard
            items={scopeSnapshot.ranking}
            fishFilter={fishFilter}
            profitSettings={profitSettings}
            locationFilter={rankingLocationFilter}
            onLocationFilterChange={setRankingLocationFilter}
            onSelectSpecies={(name, active, event) => handleSpeciesChipClick(name, active, event)}
            onFilterSpecies={(name, active) => applyFishFilter(name, active)}
          />
          ),
          profit: (
          <FishingProfitCard
            title={
              profitScope === 'day'
                ? T('profit.dayTitle', { day: selectedDay })
                : timeScope === 'month'
                  ? T('profit.monthTitle', { month: formatMonthLabel(monthKey) })
                  : TDash('profit.scopeTitle', { scope: TDash(`scope.${timeScope}`) })
            }
            subtitle={activeProfitFilterHint}
            headerAside={
              <Segmented
                semantic="toggle"
                ariaLabel={T('profit.scopeLabel')}
                value={profitScope}
                onChange={setProfitScope}
                options={
                  [
                    { value: 'day', label: T('profit.scopeDay') },
                    { value: 'month', label: timeScope === 'month' ? T('profit.scopeMonth') : TDash(`scope.${timeScope}`) },
                  ] as const
                }
              />
            }
            estimate={activeProfitEstimate}
            settings={profitSettings}
            onChangeSettings={handleChangeProfitSettings}
            emptyHint={
              profitScope === 'day'
                ? T('profit.dayEmpty', { day: selectedDay })
                : T('profit.monthEmpty', { month: formatMonthLabel(monthKey) })
            }
          />
          ),
          comparison: (
          <FishingComparisonCard data={data} />
          ),
          detail: (
          <section className="mp-card mp-fish-card flex flex-col min-h-0 shrink-0">
            <div className="mp-card-head flex-wrap">
              <h2 className="mp-card-title">{T('detail.title', { day: selectedDay })}</h2>
              <div className="mp-segmented w-full sm:w-auto max-w-full overflow-x-auto overflow-y-hidden overscroll-contain [scrollbar-width:none] [&::-webkit-scrollbar]:hidden !gap-0.5 sm:!gap-[2px]">
                {(
                  [
                    ['all', T('detail.allModes')],
                    ...FISHING_MODES.map(mode => [mode, MODE_META[mode].shortLabel] as const),
                  ] as const
                ).filter(([key]) => key !== 'spot' || hasSpotHistory).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setModeFilter(key)}
                    className={clsx(
                      'mp-seg-item flex-1 sm:flex-none !px-1.5 sm:!px-2.5',
                      modeFilter === key && 'active',
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-4 space-y-4">
              {/* 鱼种筛选栏（带真实鱼类游戏素材图标） */}
              {availableSpecies.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  <SelectDropdown
                    ariaLabel={T('detail.fishFilterAria')}
                    value={fishFilter}
                    onChange={(val) => {
                      setFishFilter(val);
                      if (val !== 'all') setMetric('catches');
                    }}
                    align="start"
                    minMenuWidth={220}
                    className="min-w-[172px] max-w-64"
                    triggerClassName="!h-8 !rounded-xl !border-border-strong !bg-bg-elevated !px-2.5 !text-xs !text-text-primary"
                    triggerLeading={
                      fishFilter !== 'all' ? (
                        <FishAvatar
                          name={fishFilter}
                          rarity={getFishRarity(fishFilter, knownFishRarity[fishFilter])}
                          size={18}
                          rounded
                        />
                      ) : (
                        <Filter className="h-3.5 w-3.5 text-text-muted" />
                      )
                    }
                    options={[
                      { value: 'all', label: T('detail.allSpecies') },
                      ...availableSpecies.map(([name, total]) => {
                        const rarity = getFishRarity(name, knownFishRarity[name]);
                        const dotClass =
                          rarity === 'gold'
                            ? 'bg-gold'
                            : rarity === 'purple'
                              ? 'bg-purple'
                              : 'bg-text-muted/60';
                        return {
                          value: name,
                          label: formatFishSelectOption(name, total, rarity, fishName(name)),
                          leading: (
                            <>
                              <FishAvatar name={name} rarity={rarity} size={20} rounded />
                              <span className={`inline-block h-2 w-2 rounded-full ${dotClass}`} />
                            </>
                          ),
                        };
                      }),
                    ]}
                  />
                  {fishFilter !== 'all' && (
                    <button
                      type="button"
                      onClick={() => setFishFilter('all')}
                      className="mp-btn mp-btn-sm mp-btn-ghost"
                    >
                      {T('detail.clearFishFilter')}
                    </button>
                  )}
                </div>
              )}

              {/* 出没地 / 地区筛选与水域稀有度概况（联动当日汇总与单次流水鱼种列表） */}
              {(detailSpeciesNames.size > 0 || detailHasUnidentified || detailLocationActive) && (
                <FishingLocationFilterBar
                  value={detailLocationFilter}
                  onChange={setDetailLocationFilter}
                  summary={filteredDaySpecies.summary}
                  unclassifiedCount={detailUnclassifiedCount}
                  hasUnidentified={detailHasUnidentified}
                  compact
                />
              )}

              {/* 当日鱼种图文标签墙 */}
              {(selectedDayFish.length > 0 || (selectedDoc?.summary?.unidentified_catches ?? 0) > 0) && (() => {
                const dayRadiantCount = detailLocationActive
                  ? filteredDaySpecies.summary.radiantCatches
                  : (selectedDoc?.summary?.radiant_catches ?? 0);
                const dayGoldCount = detailLocationActive
                  ? filteredDaySpecies.summary.goldCatches
                  : selectedDayRarityCounts.gold;
                const dayPurpleCount = detailLocationActive
                  ? filteredDaySpecies.summary.purpleCatches
                  : selectedDayRarityCounts.purple;
                const showUnidentifiedChip =
                  detailAllowsUnidentified && (selectedDoc?.summary?.unidentified_catches ?? 0) > 0;
                return (
                  <div className="space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold text-text-secondary">
                      <span>{T('detail.daySpecies')}</span>
                      {(dayGoldCount > 0 || dayPurpleCount > 0 || dayRadiantCount > 0) && (
                        <div className="flex items-center gap-1.5 tabular-nums">
                          {dayRadiantCount > 0 && (
                            <span className="mp-pill mp-pill-radiant">
                              {T('counts.radiant', { n: num(dayRadiantCount) })}
                            </span>
                          )}
                          {dayGoldCount > 0 && (
                            <span className="mp-pill mp-pill-gold">
                              {T('counts.gold', { n: num(dayGoldCount) })}
                            </span>
                          )}
                          {dayPurpleCount > 0 && (
                            <span className="mp-pill mp-pill-purple">
                              {T('counts.purple', { n: num(dayPurpleCount) })}
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                    {filteredDaySpecies.items.length === 0 && !showUnidentifiedChip ? (
                      <div className="rounded-xl border border-dashed border-border bg-bg-canvas/70 px-3 py-4 text-center text-xs text-text-muted">
                        {t('stats.fishing.locationFilter.emptyDayMatch')}
                      </div>
                    ) : (
                      <div className="flex flex-wrap gap-2">
                        {filteredDaySpecies.items.map((item) => {
                          const { name, count: qty, rarity, radiantCount, sharePct } = item;
                          const active = fishFilter === name;
                          const locationTag = formatFishLocationTag(getFishHabitatInfo(name), t);
                          const locationTip = t('stats.fishing.locationFilter.locationTooltip', {
                            location: locationTag,
                          });
                          const priceInfo = lookupFishPriceInfo(name, selectedDayRarityMap[name]);
                          const unitWeighted = priceInfo
                            ? calcWeightedUnitPrice(priceInfo.sellPrices, profitSettings.starWeights)
                            : null;
                          const chipTitle = priceInfo && unitWeighted !== null
                            ? T('detail.chipTitle', {
                                name: fishName(name),
                                unit: formatUnitDough(unitWeighted),
                                p1: priceInfo.sellPrices[0],
                                p2: priceInfo.sellPrices[1],
                                p3: priceInfo.sellPrices[2],
                                qty,
                                total: formatDough(unitWeighted * qty),
                              })
                            : undefined;
                          const chipHint = resolveFishCreatureId(name)
                            ? T('detail.chipHintMapped')
                            : T('detail.chipHintUnmapped');
                          return (
                            <button
                              key={name}
                              type="button"
                              data-mp-tooltip={
                                chipTitle
                                  ? `${chipTitle}\n${locationTip}\n${chipHint}`
                                  : `${locationTip}\n${chipHint}`
                              }
                              aria-pressed={active}
                              onClick={(event) => handleSpeciesChipClick(name, active, event)}
                              onDoubleClick={() => handleSpeciesChipDoubleClick(name, active)}
                              className={clsx(
                                'mp-fish-chip inline-flex h-9 items-center gap-1.5 rounded-xl border pl-1.5 pr-2.5 text-xs font-medium tabular-nums transition-[border-color,background-color,transform] duration-150',
                                active
                                  ? 'mp-btn-selected'
                                  : rarity === 'gold'
                                    ? 'mp-chip-gold'
                                    : rarity === 'purple'
                                      ? 'mp-chip-purple'
                                      : 'border-border bg-bg-canvas/85 text-text-primary hover:bg-bg-hover',
                              )}
                            >
                              <FishAvatar name={name} rarity={rarity} size={24} rounded />
                              <span>{fishName(name)}</span>
                              <RadiantBadge count={radiantCount} />
                              <strong className="font-bold">×{num(qty)}</strong>
                              <span className="text-caption text-text-muted">{sharePct}%</span>
                            </button>
                          );
                        })}
                        {showUnidentifiedChip && (
                          <span className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-dashed border-border bg-bg-canvas px-2.5 text-xs tabular-nums text-text-muted">
                            <span>{T('detail.unidentifiedName')}</span>
                            <span>×{selectedDoc!.summary!.unidentified_catches}</span>
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })()}

              {/* 当日单次钓鱼会话流水 */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-xs font-bold text-text-secondary">
                  <span>{T('sessions.title')}</span>
                  <span className="font-normal text-text-muted tabular-nums">
                    {T('sessions.count', { n: filteredSessions.length })}
                  </span>
                </div>

                {loading && !data ? (
                  <div className="py-10 text-center text-xs text-text-muted">{T('sessions.loading')}</div>
                ) : filteredSessions.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-border bg-bg-canvas/75 px-4 py-8 text-center text-xs text-text-muted">
                    <p>
                      {selectedDoc?.sessions?.length
                        ? T('sessions.noMatch')
                        : T('sessions.noSessions', { day: selectedDay })}
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {visibleSessions.map((session, sessionIdx) => {
                      const modeInfo = MODE_META[session.mode as FishingMode] ?? {
                        label: session.mode,
                        shortLabel: session.mode,
                        desc: '',
                      };
                      const sessionRarityMap = session.fish_rarity
                        ? { ...selectedDayRarityMap, ...session.fish_rarity }
                        : selectedDayRarityMap;
                      const sessionRarityCounts = countFishMapByRarity(session.fish, sessionRarityMap);
                      const sessionGoldQuality = Math.max(
                        sessionRarityCounts.gold,
                        session.gold_rarity_catches ?? 0,
                      );
                      const sessionPurpleQuality = Math.max(
                        sessionRarityCounts.purple,
                        session.purple_catches ?? 0,
                      );
                      const sessionFishEntries = Object.entries(session.fish ?? {})
                        .filter(([, qty]) => qty > 0)
                        .sort((a, b) => {
                          const ra = raritySortRank(getFishRarity(a[0], sessionRarityMap[a[0]]));
                          const rb = raritySortRank(getFishRarity(b[0], sessionRarityMap[b[0]]));
                          if (ra !== rb) return ra - rb;
                          return b[1] - a[1] || fishName(a[0]).localeCompare(fishName(b[0]), lang);
                        })
                        .map(([name, count]) => ({
                          name,
                          count,
                          rarity: getFishRarity(name, sessionRarityMap[name]),
                          radiantCount: session.radiant_fish?.[name] ?? 0,
                        }));
                      const filteredSessionFish = filterAndRecalculateRanking(
                        sessionFishEntries,
                        detailLocationFilter,
                      );
                      const showSessionUnidentified =
                        detailAllowsUnidentified && (session.unidentified_catches ?? 0) > 0;
                      const cph = calcCatchesPerHour(session.catches, session.duration_secs);
                      const sessionProfit = estimateFishingProfit(
                        {
                          fish: session.fish,
                          fishRarity: sessionRarityMap,
                          radiantFish: session.radiant_fish,
                          unidentifiedCatches: session.unidentified_catches,
                          durationSecs: session.duration_secs,
                        },
                        profitSettings,
                      );
                      const sessionEndTime =
                        session.ended_at ||
                        (session.status !== 'running' ? session.updated_at : null);
                      const sessionKey =
                        session.id || `${session.started_at ?? 'session'}-${sessionIdx}`;
                      return (
                        <div
                          key={sessionKey}
                          data-fishing-session-id={sessionKey}
                          className="rounded-xl border border-border bg-bg-canvas/85 p-3.5 space-y-2.5 tabular-nums transition-[border-color] duration-150 hover:border-border-strong"
                        >
                          <div className="flex flex-wrap items-center gap-2 text-reading">
                            <span className="font-mono text-xs text-text-muted">
                              {formatTimeOnly(session.started_at, server)}
                              {sessionEndTime
                                ? ` – ${formatTimeOnly(sessionEndTime, server)}`
                                : session.status === 'running'
                                  ? ` – ${T('sessions.running')}`
                                  : ''}
                            </span>
                            <span className="mp-pill mp-pill-accent">{modeInfo.shortLabel}</span>
                            {session.app_version && (
                              <span
                                className="mp-pill mp-pill-neutral font-mono"
                                data-mp-tooltip={t('stats.fishing.compare.sessionVersionTitle', {
                                  ver: formatAppVersionTag(session.app_version),
                                })}
                              >
                                {formatAppVersionTag(session.app_version)}
                              </span>
                            )}
                            <span className="font-semibold text-text-primary">
                              {T('sessions.catches', { n: session.catches })}
                              {session.casts > 0 && session.mode !== 'assist'
                                ? ` / ${T('sessions.casts', { n: session.casts })}`
                                : session.mode === 'assist' && session.casts > 0
                                  ? ` / ${T('sessions.reels', { n: session.casts })}`
                                  : ''}
                            </span>
                            {session.status === 'running' && (
                              <span className="mp-pill mp-pill-ok">
                                <span className="h-1.5 w-1.5 rounded-full bg-success" />
                                {T('sessions.running')}
                              </span>
                            )}
                            {session.status === 'stopped' && (
                              <span className="mp-pill mp-pill-neutral">
                                {session.stop_reason || T('sessions.stopped')}
                              </span>
                            )}
                            {session.status === 'interrupted' && (
                              <span className="mp-pill mp-pill-warn">
                                {session.stop_reason || T('sessions.interrupted')}
                              </span>
                            )}
                            {session.status === 'completed' && session.stop_reason && (
                              <span className="mp-pill mp-pill-neutral">{session.stop_reason}</span>
                            )}
                          </div>
                          {(session.mode === 'inland_lake' || session.mode === 'six_ponds' || session.mode === 'coastal') && (
                            <dl className="flex flex-wrap gap-x-4 gap-y-1 rounded-lg bg-bg-subtle px-3 py-2 text-xs">
                              {sessionStrategies(session.mode, session.meta).map(({ field, key, model }) => (
                                <div key={field} className="flex flex-wrap items-baseline gap-x-1.5">
                                  <dt className="text-text-muted">{T(`sessions.${field}`)}</dt>
                                  <dd className="font-medium text-text-primary">{model || T(`sessions.${key}`)}</dd>
                                </div>
                              ))}
                            </dl>
                          )}
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-secondary">
                            <span>{T('sessions.elapsed', { duration: formatDuration(session.duration_secs) })}</span>
                            {cph > 0 && <span className="font-medium text-accent">{T('sessions.rate', { n: cph })}</span>}
                            {sessionProfit.pricedCount > 0 && (
                              <span
                                className="font-semibold text-text-primary"
                                data-mp-tooltip={T('sessions.profitTitle', {
                                  direct: formatDough(sessionProfit.directWeighted),
                                  min: formatDough(sessionProfit.directMin),
                                  max: formatDough(sessionProfit.directMax),
                                  soup: formatDough(sessionProfit.soupStrategyWeighted),
                                  pots: sessionProfit.soupPotCount,
                                })}
                              >
                                {T('sessions.profitEstimate', { n: formatDough(sessionProfit.directWeighted) })}
                                {sessionProfit.soupNetGainWeighted > 0
                                  ? T('sessions.profitSoup', { n: formatDough(sessionProfit.soupStrategyWeighted) })
                                  : ''}
                              </span>
                            )}
                            {sessionGoldQuality > 0 && (
                              <span className="font-semibold mp-rarity-gold">
                                {T('counts.gold', { n: sessionGoldQuality })}
                              </span>
                            )}
                            {sessionPurpleQuality > 0 && (
                              <span className="font-semibold mp-rarity-purple">
                                {T('counts.purple', { n: sessionPurpleQuality })}
                              </span>
                            )}
                            {(session.radiant_catches ?? 0) > 0 && (
                              <span className="font-semibold mp-rarity-radiant">
                                {T('counts.radiant', { n: session.radiant_catches })}
                              </span>
                            )}
                            {session.gold_catches > 0 && (
                              <span>{T('counts.goldEdge', { n: session.gold_catches })}</span>
                            )}
                            {session.new_catches > 0 && (
                              <span className="text-accent">{T('sessions.newHandbook', { n: session.new_catches })}</span>
                            )}
                            {session.eats > 0 && <span>{T('sessions.eats', { n: session.eats })}</span>}
                            {session.escaped > 0 && <span>{T('sessions.escaped', { n: session.escaped })}</span>}
                            {session.timeouts > 0 && <span>{T('sessions.timeouts', { n: session.timeouts })}</span>}
                            {session.record_harvest === false && (
                              <span className="text-text-muted">{T('sessions.noOcr')}</span>
                            )}
                          </div>
                          {(filteredSessionFish.items.length > 0 || showSessionUnidentified) && (
                            <div className="space-y-2">
                              {detailLocationActive && filteredSessionFish.items.length > 0 && (
                                <WaterRaritySummaryBar
                                  filter={detailLocationFilter}
                                  summary={filteredSessionFish.summary}
                                  compact
                                />
                              )}
                              <div className="flex flex-wrap items-center gap-1.5">
                                {filteredSessionFish.items.map((item) => {
                                  const { name, count: qty, rarity, radiantCount, sharePct } = item;
                                  const locationTag = formatFishLocationTag(getFishHabitatInfo(name), t);
                                  const locationTip = t('stats.fishing.locationFilter.locationTooltip', {
                                    location: locationTag,
                                  });
                                  const chipHint = resolveFishCreatureId(name)
                                    ? T('detail.chipHintMapped')
                                    : T('detail.chipHintUnmapped');
                                  return (
                                    <button
                                      key={name}
                                      type="button"
                                      data-mp-tooltip={`${locationTip}\n${chipHint}`}
                                      onClick={(event) =>
                                        handleSpeciesChipClick(
                                          name,
                                          fishFilter === name,
                                          event,
                                          false,
                                        )
                                      }
                                      onDoubleClick={() =>
                                        handleSpeciesChipDoubleClick(name, fishFilter === name)
                                      }
                                      className={clsx(
                                        'mp-fish-chip inline-flex h-7 items-center gap-1.5 rounded-lg border pl-1 pr-2 text-xs font-medium tabular-nums transition-[border-color,background-color,transform] duration-150',
                                        rarity === 'gold'
                                          ? 'mp-chip-gold'
                                          : rarity === 'purple'
                                            ? 'mp-chip-purple'
                                            : 'border-border bg-bg-elevated text-text-secondary hover:border-accent/50 hover:text-text-primary',
                                      )}
                                    >
                                      <FishAvatar name={name} rarity={rarity} size={18} rounded />
                                      <span>{fishName(name)}</span>
                                      <RadiantBadge count={radiantCount} />
                                      <strong className="font-semibold">×{num(qty)}</strong>
                                      <span className="text-caption text-text-muted">{sharePct}%</span>
                                    </button>
                                  );
                                })}
                                {showSessionUnidentified && (
                                  <span className="inline-flex h-7 items-center rounded-lg border border-dashed border-border bg-bg-elevated px-2 text-xs tabular-nums text-text-muted">
                                    {T('sessions.unidentified', { n: session.unidentified_catches })}
                                  </span>
                                )}
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                    {hasMoreSessions && (
                      <DisclosureToggleButton
                        expanded={sessionsExpanded}
                        onClick={() =>
                          setSessionListExpansion({
                            key: sessionListKey,
                            expanded: !sessionsExpanded,
                          })
                        }
                      >
                        {sessionsExpanded
                          ? T('sessions.collapse')
                          : T('sessions.expandMore', { n: hiddenSessionCount })}
                      </DisclosureToggleButton>
                    )}
                  </div>
                )}
              </div>

              <p className="text-xs leading-5 text-text-muted">
                {T('footnote')}
              </p>
            </div>
          </section>
          ),
        }} />
      )}

      {/* 鱼种标签单击预览：直接复用生物手册的鱼类详情弹窗 */}
      {previewCreatureId && (
        <Suspense fallback={null}>
          <CreatureDialog
            key={previewCreatureId}
            open
            variant="modal"
            initialCreatureId={previewCreatureId}
            onClose={() => setPreviewCreatureId(null)}
          />
        </Suspense>
      )}

      <ConfirmDialog
        open={pendingClearTarget !== null}
        title={T('toolbar.clearTitle')}
        message={
          pendingClearTarget?.isScoped && pendingClearTarget.label
            ? T('clearDialog.messageScoped', { label: pendingClearTarget.label })
            : T('clearDialog.messageAll')
        }
        confirmText={T('clearDialog.confirm')}
        cancelText={T('clearDialog.cancel')}
        destructive
        onConfirm={() => {
          const target = pendingClearTarget;
          setPendingClearTarget(null);
          if (target) {
            void onClear(target);
          }
        }}
        onCancel={() => setPendingClearTarget(null)}
      />
    </div>
  );
}
