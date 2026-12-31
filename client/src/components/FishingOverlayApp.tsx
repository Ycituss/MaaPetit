import { DisclosureChevron } from '@/components/ui/Disclosure';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { emit, listen } from '@tauri-apps/api/event';
import { Fish, GripHorizontal, Lock, Sparkles, Unlock } from 'lucide-react';

import type { FishingStatsResponse } from '@/components/FishingReportPanel';
import { resolveLanguagePreference, uiLanguage, type LanguagePreference } from '@/i18n';
import { useFishingSurface } from '@/hooks/useFishingSurface';
import { defaultFishingOverlaySettings, type GameServer, type FishingOverlayUiMode } from '@/types/config';
import { buildFishingStatsApiPath } from '@/utils/fishingAccounts';
import { createFishingOverlayLoader } from '@/utils/fishingOverlayLoader';
import { FISHING_PROFIT_STORAGE_KEY } from '@/utils/fishingProfit';
import { withReadTimeout, type SessionCommit } from '@/utils/harvestSnapshot';
import { localizedCreatureName } from '@/catalog/handbookCreatures';
import {
  applyIncomingOverlayConfig,
  initializeOverlayConfigSubscription,
} from '@/utils/fishingOverlayProtocol';
import {
  buildFishingOverlayViewModel,
  type OverlaySpeciesItem,
} from '@/utils/fishingOverlayStats';
import { apiGet } from '@/utils/hostClient';
import { isTauri } from '@/utils/paths';

interface OverlayBackendConfig {
  enabled: boolean;
  visible: boolean;
  position: string;
  customX?: number | null;
  customY?: number | null;
  collapsed: boolean;
  clickThroughLocked: boolean;
  opacity: number;
  headerHeight?: number;
  fishingActive: boolean;
  gameServer?: GameServer;
  fishingRunId?: string | null;
  preview?: boolean;
  language?: string | null;
  uiMode?: FishingOverlayUiMode;
  configSeq?: number;
}

const DEFAULT_CONFIG: OverlayBackendConfig = {
  enabled: true,
  visible: false,
  position: defaultFishingOverlaySettings.position,
  collapsed: false,
  clickThroughLocked: false,
  opacity: 0.84,
  headerHeight: 36,
  fishingActive: false,
  preview: false,
  uiMode: 'classic',
  configSeq: 0,
};

function formatNumber(n: number): string {
  return n.toLocaleString(uiLanguage());
}

function formatOneDecimal(n: number): string {
  return Number.isFinite(n) ? n.toFixed(1) : '0.0';
}

function SpeciesRow({ item }: { item: OverlaySpeciesItem }) {
  const { t, i18n } = useTranslation();
  const dotColor =
    item.rarity === 'gold'
      ? 'bg-[var(--mp-hud-gold)]'
      : item.rarity === 'purple'
        ? 'bg-[var(--mp-hud-purple)]'
        : 'bg-[var(--mp-hud-muted)]';

  const tierText =
    item.rarity === 'gold'
      ? 'text-[var(--mp-hud-gold)]'
      : item.rarity === 'purple'
        ? 'text-[var(--mp-hud-purple)]'
        : 'text-[var(--mp-hud-secondary)]';

  const tierLabel =
    item.rarity === 'gold'
      ? t('fishingOverlay.tierGoldShort')
      : item.rarity === 'purple'
        ? t('fishingOverlay.tierPurpleShort')
        : t('fishingOverlay.tierNormalShort');

  const displayName = localizedCreatureName(item.name, uiLanguage(i18n.language));

  return (
    <div className="flex items-center justify-between gap-2 py-[2px] text-xs leading-tight">
      <div className="flex items-center gap-1.5 min-w-0">
        <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`} />
        <span className="truncate text-[var(--mp-hud-text)] font-medium">{displayName}</span>
        {item.radiantCount > 0 && (
          <span className="inline-flex shrink-0 items-center gap-0.5 rounded bg-[var(--mp-hud-radiant-bg)] px-1 py-[1px] text-caption font-semibold text-[var(--mp-hud-radiant)]">
            <Sparkles className="h-2.5 w-2.5" />
            {t('fishingOverlay.radiantShort')}{item.radiantCount > 1 ? `×${item.radiantCount}` : ''}
          </span>
        )}
      </div>
      <div className="flex items-center gap-2 shrink-0 tabular-nums">
        <span className={`w-3.5 text-center text-caption font-bold ${tierText}`}>{tierLabel}</span>
        <span className="w-8 text-right text-[var(--mp-hud-secondary)]">×{item.count}</span>
        <span className="w-12 text-right font-medium text-[var(--mp-hud-gold)]">
          {item.estimatedRevenue !== null ? `≈${formatNumber(item.estimatedRevenue)}` : '—'}
        </span>
      </div>
    </div>
  );
}

export function FishingOverlayApp() {
  const { i18n } = useTranslation();
  const [config, setConfig] = useState<OverlayBackendConfig>(DEFAULT_CONFIG);
  const [snapshot, setSnapshot] = useState<{ response: FishingStatsResponse; owner?: string } | null>(null);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());
  const visibleRef = useRef(false);
  visibleRef.current = config.visible;
  const stats = config.fishingRunId && snapshot?.owner !== config.fishingRunId ? null : snapshot?.response ?? null;

  useEffect(() => {
    if (!config.language) return;
    const resolved = resolveLanguagePreference(config.language as LanguagePreference);
    if (i18n.language !== resolved) {
      void i18n.changeLanguage(resolved);
    }
  }, [config.language, i18n]);
  const lastConfigSeqRef = useRef(-1);
  const statsLoader = useMemo(() => createFishingOverlayLoader(
    (accountKey) => withReadTimeout(apiGet<FishingStatsResponse>(buildFishingStatsApiPath('/fishing-stats', accountKey))),
    (response, owner) => {
      if (!visibleRef.current) return;
      setSnapshot({ response, owner });
      setNowTick(Date.now());
    },
    accountKey => withReadTimeout(invoke<FishingStatsResponse>('get_fishing_stats_readonly', { accountKey })),
    config.gameServer,
  ), [config.gameServer]);

  // 先注册配置事件监听，再拉取初始配置快照；通过单调 configSeq 防止旧快照覆盖新事件
  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    const applyConfig = (incoming: Partial<OverlayBackendConfig>) => {
      const incomingSeq =
        typeof incoming.configSeq === 'number' && Number.isFinite(incoming.configSeq)
          ? incoming.configSeq
          : null;
      if (incomingSeq !== null && incomingSeq < lastConfigSeqRef.current) {
        return;
      }
      const prevSeq = lastConfigSeqRef.current;
      if (incomingSeq !== null) {
        lastConfigSeqRef.current = incomingSeq;
      }
      setConfig((prev) => applyIncomingOverlayConfig(prev, prevSeq, incoming).nextConfig);
    };

    void listen<SessionCommit>('harvest-session-committed', ({ payload }) => {
      if (!disposed && visibleRef.current) statsLoader.committed(payload);
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void initializeOverlayConfigSubscription<OverlayBackendConfig>(
      {
        subscribe: (onEvent) =>
          listen<OverlayBackendConfig>('fishing-overlay-config', (event) => {
            if (event.payload) {
              onEvent(event.payload);
            }
          }),
        fetchSnapshot: () => invoke<OverlayBackendConfig>('get_fishing_overlay_config'),
        onConfig: applyConfig,
      },
      () => disposed,
    ).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{ commitScope?: string } | null>('fishing-stats-changed', ({ payload }) => {
      if (!disposed && visibleRef.current) {
        statsLoader.notify(payload?.commitScope);
      }
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [statsLoader]);

  useEffect(() => {
    if (!isTauri() || !config.visible) return;
    return () => {
      statsLoader.invalidate();
      setSnapshot(null);
    };
  }, [config.visible, statsLoader]);

  // 开始和结束都立即同步，包括收到结束通知后才写入的最后一竿。
  useEffect(() => {
    if (!isTauri() || !config.visible) return;
    statsLoader.start(config.fishingActive, config.fishingRunId);
  }, [config.visible, config.fishingActive, config.fishingRunId, statsLoader]);

  useEffect(() => {
    if (!config.visible) return;
    const updateProfit = (event: StorageEvent) => {
      if (event.key === FISHING_PROFIT_STORAGE_KEY) setNowTick(Date.now());
    };
    window.addEventListener('storage', updateProfit);
    return () => window.removeEventListener('storage', updateProfit);
  }, [config.visible]);

  const toggleClickThroughLock = useCallback(() => {
    setConfig((prev) => {
      const next = !prev.clickThroughLocked;
      void emit('fishing-overlay-lock-changed', { clickThroughLocked: next });
      return { ...prev, clickThroughLocked: next };
    });
    window.setTimeout(() => {
      void invoke('fishing_overlay_focus_game').catch(() => {});
    }, 30);
  }, []);

  if (config.uiMode === 'dynamic-island') return null;
  return <ClassicFishingOverlay {...{ config, stats, nowTick, setConfig, toggleClickThroughLock }} />;
}

function ClassicFishingOverlay({ config, stats, nowTick, setConfig, toggleClickThroughLock }: {
  config: OverlayBackendConfig;
  stats: FishingStatsResponse | null;
  nowTick: number;
  setConfig: React.Dispatch<React.SetStateAction<OverlayBackendConfig>>;
  toggleClickThroughLock: () => void;
}) {
  const { t, i18n } = useTranslation();
  const vm = useMemo(
    () => buildFishingOverlayViewModel(stats, new Date(nowTick), config.gameServer),
    [stats, nowTick, i18n.language, config.gameServer],
  );
  const { rootRef, headerRef, draggingRef, fitTransformStyle, startOverlayDrag } = useFishingSurface(
    `classic:${config.collapsed ? 'c' : 'e'}:${vm.speciesCount}:${vm.hourlySlots.length}`,
    36,
  );

  const toggleCollapsed = useCallback(() => {
    setConfig((prev) => {
      const next = !prev.collapsed;
      void emit('fishing-overlay-collapsed-changed', { collapsed: next });
      return { ...prev, collapsed: next };
    });
    window.setTimeout(() => {
      void invoke('fishing_overlay_focus_game').catch(() => {});
    }, 30);
  }, []);

  const handleHeaderPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest('[data-no-drag="true"]')) return;

      const startX = e.clientX;
      const startY = e.clientY;
      let moved = false;

      const onMove = (moveEv: PointerEvent) => {
        if (moved) return;
        const dx = moveEv.clientX - startX;
        const dy = moveEv.clientY - startY;
        if (dx * dx + dy * dy >= 16) {
          moved = true;
          cleanup();
          void startOverlayDrag();
        }
      };

      const onUp = () => {
        cleanup();
        if (!moved && !draggingRef.current) {
          toggleCollapsed();
        }
      };

      const cleanup = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    },
    [startOverlayDrag, toggleCollapsed],
  );

  const bgAlpha = Math.max(0.45, Math.min(0.95, config.opacity > 1 ? config.opacity / 100 : config.opacity));
  // 以主窗口实时下发的挂机态为准，避免旧账本异常退出残留的 status="running" 让抬头一直卡在「挂机中」
  const isLive = config.fishingActive;

  // 鱼种双栏（列优先，使左栏自然排布金/紫稀有鱼、右栏排布普通鱼）
  const maxShownSpecies = 16;
  const visibleSpecies = vm.species.slice(0, maxShownSpecies);
  const splitIdx = Math.ceil(visibleSpecies.length / 2);
  const leftSpecies = visibleSpecies.slice(0, splitIdx);
  const rightSpecies = visibleSpecies.slice(splitIdx);
  const hiddenSpeciesCount = Math.max(0, vm.species.length - visibleSpecies.length);

  // 稀有度比例
  const rarityTotal = Math.max(1, vm.rarityCounts.total);
  const goldPct = (vm.rarityCounts.gold / rarityTotal) * 100;
  const purplePct = (vm.rarityCounts.purple / rarityTotal) * 100;
  const normalPct = Math.max(0, 100 - goldPct - purplePct);

  const firstHourLabel = vm.hourlySlots[0]?.rangeLabel.slice(0, 5);

  return (
    <div
      ref={rootRef}
      style={{
        backgroundColor: `rgba(16, 18, 24, ${bgAlpha.toFixed(2)})`,
        width: config.collapsed ? '432px' : '560px',
        ...fitTransformStyle,
      }}
      className="mp-hud-surface select-none rounded-xl border border-[var(--mp-hud-border)] shadow-2xl backdrop-blur-md"
    >
      {/* 顶部抬头栏：单击展开/收起，按住拖动位置 */}
      <div
        ref={headerRef}
        onPointerDown={handleHeaderPointerDown}
        data-mp-tooltip={t('fishingOverlay.headerHint')}
        className="flex items-center justify-between gap-2 px-3 py-2 cursor-grab active:cursor-grabbing border-b border-[var(--mp-hud-border)]"
      >
        <div className="flex items-center gap-2 min-w-0">
          <div className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-[var(--mp-hud-success-bg)] text-[var(--mp-hud-success)]">
            <Fish className="h-3.5 w-3.5" />
          </div>
          <span className="text-xs font-bold tracking-wide text-[var(--mp-hud-text)] shrink-0">{t('fishingOverlay.title')}</span>
          {config.collapsed ? (
            <div className="flex items-center gap-1.5 text-xs tabular-nums text-[var(--mp-hud-secondary)] truncate">
              <span className="font-bold text-[var(--mp-hud-text)]">{vm.totalCatches} {t('fishingOverlay.unitFish')}</span>
              {vm.primaryModeCph > 0 && (
                <span className="text-[var(--mp-hud-success)]">{formatOneDecimal(vm.primaryModeCph)}{t('fishingOverlay.perHourShort')}</span>
              )}
              {(vm.rarityCounts.gold > 0 || vm.rarityCounts.purple > 0) && (
                <span className="text-[var(--mp-hud-secondary)]">
                  {vm.rarityCounts.gold > 0 && (
                    <span className="text-[var(--mp-hud-gold)] font-semibold mr-1">{t('fishingOverlay.tierGoldShort')}{vm.rarityCounts.gold}</span>
                  )}
                  {vm.rarityCounts.purple > 0 && (
                    <span className="text-[var(--mp-hud-purple)] font-semibold">{t('fishingOverlay.tierPurpleShort')}{vm.rarityCounts.purple}</span>
                  )}
                </span>
              )}
              {vm.hasAnyPricedFish && (
                <span className="text-[var(--mp-hud-gold)]">≈{formatNumber(vm.estimatedRevenue)}</span>
              )}
            </div>
          ) : (
            <span className="text-xs text-[var(--mp-hud-muted)] truncate">
              {vm.dayKey} · {t('fishingOverlay.sinceSixAm')}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span className="inline-flex items-center gap-1 rounded-full bg-[var(--mp-hud-control)] px-2 py-0.5 text-caption font-medium text-[var(--mp-hud-secondary)]">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isLive
                  ? 'bg-[var(--mp-hud-success)] animate-pulse'
                  : config.preview
                    ? 'bg-[var(--mp-hud-warning)]'
                    : 'bg-[var(--mp-hud-muted)]'
              }`}
            />
            {isLive ? t('fishingOverlay.statusLive') : config.preview ? t('fishingOverlay.statusPreview') : t('fishingOverlay.statusConnected')}
          </span>

          <button
            type="button"
            data-no-drag="true"
            onClick={toggleClickThroughLock}
            data-mp-tooltip="" aria-label={
              config.clickThroughLocked
                ? t('fishingOverlay.lockTooltipLocked')
                : t('fishingOverlay.lockTooltipSmart')
            }
            className={`flex h-5 w-5 items-center justify-center rounded transition-colors ${
              config.clickThroughLocked
                ? 'bg-[var(--mp-hud-warning-bg)] text-[var(--mp-hud-warning)]'
                : 'text-[var(--mp-hud-secondary)] hover:bg-[var(--mp-hud-control-hover)] hover:text-[var(--mp-hud-text)]'
            }`}
          >
            {config.clickThroughLocked ? (
              <Lock className="h-3 w-3" />
            ) : (
              <Unlock className="h-3 w-3" />
            )}
          </button>

          <button
            type="button"
            data-no-drag="true"
            onClick={toggleCollapsed}
            aria-expanded={!config.collapsed}
            data-mp-tooltip="" aria-label={config.collapsed ? t('fishingOverlay.expandTooltip') : t('fishingOverlay.collapseTooltip')}
            className="flex h-5 w-5 items-center justify-center rounded text-[var(--mp-hud-secondary)] hover:bg-[var(--mp-hud-control-hover)] hover:text-[var(--mp-hud-text)] transition-colors"
          >
            <DisclosureChevron expanded={!config.collapsed} />
          </button>

          <GripHorizontal className="h-3.5 w-3.5 text-[var(--mp-hud-muted)]" />
        </div>
      </div>

      {/* 展开详情区 */}
      {!config.collapsed && (
        <div className="px-3.5 py-2.5 space-y-2.5">
          {/* 核心 5 项 KPI */}
          <div className="grid grid-cols-5 gap-2 items-end">
            <div>
              <div className="text-caption text-[var(--mp-hud-muted)]">{t('fishingOverlay.kpiCatches')}</div>
              <div className="text-[24px] font-bold leading-none text-[var(--mp-hud-text)] tabular-nums mt-0.5">
                {vm.totalCatches}
                <span className="text-xs font-medium text-[var(--mp-hud-secondary)] ml-0.5">{t('fishingOverlay.unitFish')}</span>
              </div>
              <div className="text-caption text-[var(--mp-hud-muted)] mt-1 tabular-nums">{t('fishingOverlay.sessionsCount', { n: vm.sessionsCount })}</div>
            </div>

            <div>
              <div className="text-caption text-[var(--mp-hud-muted)]">{t('fishingOverlay.kpiCasts')}</div>
              <div className="text-[18px] font-bold leading-none text-[var(--mp-hud-text)] tabular-nums mt-1">
                {vm.totalCasts}
                <span className="text-caption font-normal text-[var(--mp-hud-muted)] ml-0.5">{t('fishingOverlay.unitCast')}</span>
              </div>
              <div className="text-caption text-[var(--mp-hud-muted)] mt-1 tabular-nums">
                {t('fishingOverlay.avgPerSession', { n: formatOneDecimal(vm.avgCastsPerSession) })}
              </div>
            </div>

            <div>
              <div className="text-caption text-[var(--mp-hud-muted)]">
                {t('fishingOverlay.kpiEfficiency', {
                  mode: vm.primaryModeLabel,
                })}
              </div>
              <div className="text-[18px] font-bold leading-none text-[var(--mp-hud-success)] tabular-nums mt-1">
                {vm.primaryModeCph > 0 ? formatOneDecimal(vm.primaryModeCph) : '—'}
                <span className="text-caption font-normal text-[var(--mp-hud-success)]/80 ml-0.5">{t('fishingOverlay.unitPerHour')}</span>
              </div>
              <div className="text-caption text-[var(--mp-hud-muted)] mt-1 truncate tabular-nums">
                {vm.primaryModeLabel}{' '}
                {vm.primaryModeDurationLabel.replace(/分$/, t('fishingOverlay.minUnit', { n: '' })).replace(/秒$/, t('fishingOverlay.secUnit', { n: '' }))} · {vm.primaryModeCatches} {t('fishingOverlay.unitFish')}
              </div>
            </div>

            <div>
              <div className="text-caption text-[var(--mp-hud-muted)]">{t('fishingOverlay.kpiCatchRate')}</div>
              <div className="text-[18px] font-bold leading-none text-[var(--mp-hud-accent)] tabular-nums mt-1">
                {vm.totalCasts > 0 ? `${formatOneDecimal(vm.catchRatePct)}%` : '—'}
              </div>
              <div className="text-caption text-[var(--mp-hud-muted)] mt-1 tabular-nums">
                {t('fishingOverlay.escapedTimeouts', { escaped: vm.escaped, timeouts: vm.timeouts })}
              </div>
            </div>

            <div>
              <div className="text-caption text-[var(--mp-hud-muted)]">{t('fishingOverlay.kpiRevenue')}</div>
              <div className="text-[18px] font-bold leading-none text-[var(--mp-hud-gold)] tabular-nums mt-1">
                {vm.hasAnyPricedFish ? formatNumber(vm.estimatedRevenue) : '—'}
                <span className="text-caption font-normal text-[var(--mp-hud-gold)]/80 ml-0.5">{t('fishingOverlay.currency')}</span>
              </div>
              <div className="text-caption text-[var(--mp-hud-muted)] mt-1 tabular-nums">
                {vm.hasAnyPricedFish ? t('fishingOverlay.avgPerFish', { n: formatOneDecimal(vm.avgRevenuePerFish) }) : t('fishingOverlay.pendingStats')}
              </div>
            </div>
          </div>

          {/* 上一小时实际 vs 本小时预估 */}
          {(vm.prevHour || vm.curHour) && (
            <div className="grid grid-cols-2 gap-3 border-t border-[var(--mp-hud-border)] pt-2">
              <div>
                <div className="flex items-center gap-1.5 text-caption">
                  <span className="font-semibold text-[var(--mp-hud-success)]">{t('fishingOverlay.actualBadge')}</span>
                  <span className="text-[var(--mp-hud-muted)]">
                    {t('fishingOverlay.prevHourLabel', { range: vm.prevHour ? vm.prevHour.rangeLabel : t('fishingOverlay.noRecord') })}
                  </span>
                </div>
                {vm.prevHour ? (
                  <>
                    <div className="text-[16px] font-bold text-[var(--mp-hud-success)] leading-tight mt-0.5 tabular-nums">
                      {vm.prevHour.cph > 0 ? formatOneDecimal(vm.prevHour.cph) : '—'}
                      <span className="text-caption font-normal text-[var(--mp-hud-secondary)] ml-0.5">{t('fishingOverlay.unitPerHour')}</span>
                    </div>
                    <div className="text-caption text-[var(--mp-hud-muted)] tabular-nums">
                      {t('fishingOverlay.prevHourMeta', { catches: vm.prevHour.catches, mins: vm.prevHour.activeMins })}
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-[var(--mp-hud-muted)] mt-1">{t('fishingOverlay.prevHourEmpty')}</div>
                )}
              </div>

              <div>
                <div className="flex items-center gap-1.5 text-caption">
                  <span className="font-semibold text-[var(--mp-hud-warning)]">{t('fishingOverlay.estimateBadge')}</span>
                  <span className="text-[var(--mp-hud-muted)]">
                    {t('fishingOverlay.curHourLabel', { range: vm.curHour ? vm.curHour.rangeLabel : t('fishingOverlay.noRecord') })}
                  </span>
                </div>
                {vm.curHour ? (
                  <>
                    <div className="text-[16px] font-bold text-[var(--mp-hud-warning)] leading-tight mt-0.5 tabular-nums">
                      {vm.curHour.cph > 0 ? formatOneDecimal(vm.curHour.cph) : '—'}
                      <span className="text-caption font-normal text-[var(--mp-hud-secondary)] ml-0.5">{t('fishingOverlay.unitPerHour')}</span>
                    </div>
                    <div className="text-caption text-[var(--mp-hud-muted)] tabular-nums">
                      {t('fishingOverlay.curHourMeta', { catches: vm.curHour.catches, mins: vm.curHour.elapsedMins })}
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-[var(--mp-hud-muted)] mt-1">{t('fishingOverlay.curHourEmpty')}</div>
                )}
              </div>
            </div>
          )}

          {/* 6点后每小时实际 */}
          {vm.hourlySlots.length > 0 && (
            <div className="border-t border-[var(--mp-hud-border)] pt-2">
              <div className="flex items-center justify-between text-caption text-[var(--mp-hud-muted)] mb-1.5">
                <span>{t('fishingOverlay.hourlyTitle')}</span>
                <span>
                  {firstHourLabel ? t('fishingOverlay.hourlySince', { hour: firstHourLabel }) : ''}
                  {t('fishingOverlay.hourlyHours', { n: vm.hourlySlots.length })}
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {vm.hourlySlots.slice(-6).map((slot) => (
                  <div
                    key={slot.hourKey}
                    className={`flex items-center gap-2 rounded-md border px-2 py-1 text-xs tabular-nums ${
                      slot.isCurrent
                        ? 'border-[var(--mp-hud-warning-border)] bg-[var(--mp-hud-warning-bg)]'
                        : 'border-[var(--mp-hud-border)] bg-[var(--mp-hud-panel)]'
                    }`}
                  >
                    <span className="text-[var(--mp-hud-muted)]">{slot.label}</span>
                    <span className="font-semibold text-[var(--mp-hud-text)]">{slot.catches} {t('fishingOverlay.unitFish')}</span>
                    <span className={slot.isCurrent ? 'font-bold text-[var(--mp-hud-warning)]' : 'font-bold text-[var(--mp-hud-danger)]'}>
                      {slot.cph > 0 ? formatOneDecimal(slot.cph) : '—'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 稀有度分布条 */}
          <div className="border-t border-[var(--mp-hud-border)] pt-2">
            <div className="flex items-center gap-2.5">
              <span className="text-caption text-[var(--mp-hud-muted)] shrink-0">{t('fishingOverlay.rarityLabel')}</span>
              <div className="h-2 flex-1 overflow-hidden rounded-full bg-[var(--mp-hud-control)] flex">
                {vm.rarityCounts.total > 0 && (
                  <>
                    {goldPct > 0 && (
                      <div style={{ width: `${Math.max(goldPct, 1.5)}%` }} className="bg-[var(--mp-hud-gold)] h-full" />
                    )}
                    {purplePct > 0 && (
                      <div style={{ width: `${Math.max(purplePct, 1.5)}%` }} className="bg-[var(--mp-hud-purple)] h-full" />
                    )}
                    {normalPct > 0 && (
                      <div style={{ width: `${normalPct}%` }} className="bg-[var(--mp-hud-muted)]/60 h-full" />
                    )}
                  </>
                )}
              </div>
            </div>
            <div className="flex items-center gap-3 mt-1 text-xs tabular-nums pl-11">
              <span>
                {t('fishingOverlay.goldLabel')} <strong className="text-[var(--mp-hud-gold)]">{vm.rarityCounts.gold}</strong> {t('fishingOverlay.unitFish')}
              </span>
              <span>
                {t('fishingOverlay.purpleLabel')} <strong className="text-[var(--mp-hud-purple)]">{vm.rarityCounts.purple}</strong> {t('fishingOverlay.unitFish')}
              </span>
              {vm.rarityCounts.radiant > 0 && (
                <span>
                  {t('fishingOverlay.radiantLabel')} <strong className="text-[var(--mp-hud-radiant)]">{vm.rarityCounts.radiant}</strong> {t('fishingOverlay.unitFish')}
                </span>
              )}
              <span>
                {t('fishingOverlay.normalLabel')} <strong className="text-[var(--mp-hud-secondary)]">{vm.rarityCounts.normal}</strong> {t('fishingOverlay.unitFish')}
              </span>
            </div>
          </div>

          {/* 今日鱼种双栏明细 */}
          <div className="border-t border-[var(--mp-hud-border)] pt-2">
            <div className="flex items-center justify-between text-caption text-[var(--mp-hud-muted)] mb-1.5">
              <span>
                {t('fishingOverlay.todaySpecies', { species: vm.speciesCount, catches: vm.totalCatches })}
              </span>
              <span>{t('fishingOverlay.revenueFormula')}</span>
            </div>

            {visibleSpecies.length > 0 ? (
              <div className="grid grid-cols-2 gap-x-4">
                <div>
                  {leftSpecies.map((item) => (
                    <SpeciesRow key={item.name} item={item} />
                  ))}
                </div>
                <div>
                  {rightSpecies.map((item) => (
                    <SpeciesRow key={item.name} item={item} />
                  ))}
                </div>
              </div>
            ) : (
              <div className="py-2 text-center text-xs text-[var(--mp-hud-muted)]">
                {t('fishingOverlay.emptyToday')}
              </div>
            )}

            {hiddenSpeciesCount > 0 && (
              <div className="text-right text-caption text-[var(--mp-hud-muted)] mt-1">
                {t('fishingOverlay.moreSpeciesHint', { n: hiddenSpeciesCount })}
              </div>
            )}
          </div>

          {/* 最新上鱼底栏 */}
          {vm.lastCatch && (
            <div className="flex items-center justify-between gap-2 border-t border-[var(--mp-hud-border)] pt-2 text-xs tabular-nums">
              <div className="flex items-center gap-2 min-w-0">
                <span className="rounded bg-[var(--mp-hud-gold-bg)] px-1.5 py-0.5 text-caption font-bold text-[var(--mp-hud-gold)] shrink-0">
                  {t('fishingOverlay.latestBadge')}
                </span>
                <span className="text-[var(--mp-hud-muted)] shrink-0">{vm.lastCatch.timeLabel}</span>
                <span
                  className={`truncate font-semibold ${
                    vm.lastCatch.rarity === 'gold'
                      ? 'text-[var(--mp-hud-gold)]'
                      : vm.lastCatch.rarity === 'purple'
                        ? 'text-[var(--mp-hud-purple)]'
                        : 'text-[var(--mp-hud-text)]'
                  }`}
                >
                  {localizedCreatureName(vm.lastCatch.name, uiLanguage(i18n.language))}
                </span>
                {vm.lastCatch.radiant && (
                  <span className="rounded bg-[var(--mp-hud-radiant-bg)] px-1 py-0.5 text-caption font-semibold text-[var(--mp-hud-radiant)] shrink-0">
                    {t('fishingOverlay.radiantShort')}
                  </span>
                )}
                {vm.lastCatch.castNo > 0 && (
                  <span className="text-[var(--mp-hud-muted)] shrink-0">{t('fishingOverlay.castNo', { n: vm.lastCatch.castNo })}</span>
                )}
              </div>
              {config.clickThroughLocked && (
                <span className="text-caption text-[var(--mp-hud-warning)] shrink-0">{t('fishingOverlay.lockedAltHint')}</span>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
