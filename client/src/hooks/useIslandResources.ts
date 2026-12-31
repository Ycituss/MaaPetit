import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import i18n, { uiLanguage } from '@/i18n';
import { creatures, localizedCreatureName } from '@/catalog/handbookCreatures';
import { FISH_TRAD_TO_SIMP, OCR_FISH_ALIASES } from '@/utils/fishRarity';
import { MATERIAL_PRICES } from '@/catalog/materialPrices';
import { lookupHarvestPriceInfo } from '@/utils/harvestStats';
import { lookupFishHandbookPrice } from '@/utils/fishingOverlayStats';
import { loadFishingProfitSettings, getEffectiveSoupMultiplier, lookupFishPriceInfo,
  normalizeStarWeights, FISHING_PROFIT_STORAGE_KEY } from '@/utils/fishingProfit';

const codes: Record<string, string> = {
  'mode.coastal': 'modeCoastal',
  'mode.bazaar_bridge': 'modeBridge',
  'mode.inland_lake': 'modeLake',
  'mode.six_ponds': 'modeSixPonds',
  'mode.assist': 'modeAssist',
  'mode.spot': 'modeSpot',
  'shadow.searching': 'shadowSearching',
  'shadow.cooldown': 'shadowCooldown',
  'shadow.spotted': 'shadowSpotted',
  'shadow.verifying': 'shadowVerifying',
  'shadow.aiming': 'shadowAiming',
  'shadow.locked': 'shadowLocked',
  'shadow.lost': 'shadowLost',
  'shadow.retreating': 'shadowRetreating',
  'outcome.completed': 'outcomeCompleted',
  'outcome.finished': 'outcomeFinished',
  'outcome.stopped': 'outcomeStopped',
  'outcome.failed': 'outcomeFailed',
  'outcome.exception': 'outcomeException',
  'outcome.caught': 'outcomeCaught',
  'outcome.new_catch': 'outcomeNewCatch',
  'outcome.timeout': 'outcomeTimeout',
  'outcome.focus_lost': 'outcomeFocus',
  'outcome.network_recovered': 'outcomeNetOk',
  'outcome.network_failed': 'outcomeNetFail',
};

// Only resources and local user preferences cross this boundary. Never read the ledger here.
export function islandResources(lang: ReturnType<typeof uiLanguage>) {
  const bundle = i18n.getResourceBundle(lang, 'translation');
  const fallback = i18n.getResourceBundle('zh-CN', 'translation');
  const words: Record<string, string> = { ...fallback.chrome.debugHud, ...fallback.fishingIsland,
    ...bundle.chrome.debugHud, ...bundle.fishingIsland };
  for (const [alias, key] of Object.entries(codes)) words[alias] = words[key];
  const prices = Object.fromEntries([...MATERIAL_PRICES.filter(e => e.category === 'aquatic').map(e => e.name),
    '黄金突额隆头鱼', '云果的草鱼'].flatMap(name => {
    const info = lookupFishPriceInfo(name);
    return info ? [[name, { name: localizedCreatureName(info.canonicalName, lang) || info.canonicalName,
      prices: info.sellPrices, rarity: info.rarity, soup: info.soupEligible, book: lookupFishHandbookPrice(info.canonicalName) }]] : [];
  }));
  const shorePrices = Object.fromEntries(
    MATERIAL_PRICES.filter(e => e.category === 'coastal').flatMap(e => {
      const info = lookupHarvestPriceInfo(e.name, 'shore');
      return info ? [[e.name, {
        name: localizedCreatureName(e.name, lang) || e.name,
        prices: info.sellPrices,
        rarity: info.rarity,
        book: info.sellPrices[0],
      }]] : [];
    }),
  );
  const names = Object.fromEntries(creatures.filter(item => item.kind !== 'fish').map(item => {
    const name = item.names['zh-CN'];
    return [name, localizedCreatureName(name, lang)];
  }));
  return { lang, words, prices, shorePrices, names, variants: FISH_TRAD_TO_SIMP, aliases: OCR_FISH_ALIASES, unpriced: '—' };
}

export function useIslandResources(
  enabled: boolean,
  theme: string,
  appTheme: string,
  scene: 'fish' | 'beachcombing' = 'fish',
  residentAssistStatus: 'enabled' | 'disabled' | 'paused' | 'pausedByTask' = 'disabled',
) {
  const { t, i18n } = useTranslation();
  const [revision, refresh] = useState(0);
  const lang = uiLanguage(i18n.language);
  const resources = useMemo(() => enabled ? islandResources(lang) : null, [enabled, lang]);
  useEffect(() => {
    if (!enabled) return;
    const update = () => refresh(n => n + 1);
    const storage = (e: StorageEvent) => { if (!e.key || e.key === FISHING_PROFIT_STORAGE_KEY) update(); };
    const system = window.matchMedia?.('(prefers-color-scheme: light)');
    system?.addEventListener('change', update);
    window.addEventListener('storage', storage);
    window.addEventListener(FISHING_PROFIT_STORAGE_KEY, update);
    return () => {
      system?.removeEventListener('change', update);
      window.removeEventListener('storage', storage);
      window.removeEventListener(FISHING_PROFIT_STORAGE_KEY, update);
    };
  }, [enabled]);
  return useMemo(() => {
    if (!resources) return null;
    const resolved = ['light', 'dark', 'aurora'].includes(theme) ? theme :
      appTheme === 'light' || (appTheme !== 'dark' && window.matchMedia?.('(prefers-color-scheme: light)').matches) ? 'light' : 'dark';
    const residentAssist = {
      status: residentAssistStatus === 'pausedByTask' ? 'paused' : residentAssistStatus,
      text: t(`fishingOverlay.residentAssistStatus.${residentAssistStatus}`),
    };
    const base = { more: t('common.more'), width: 484, height: 115, theme: resolved, opacity: 0.94, today: false,
      locked: false, show_dot: false, danger: false, version: '', delta: '', progress: 0, detail: '',
      labels: ['', '', '', ''], values: ['', '', '', ''], residentAssist };
    const attempt = t('harvestIsland.attempt');
    const harvestBase = { ...base, status: '', attempt, waiting: t('settings.islandWaiting'), accent: 0,
      metricLabels: [t('harvestIsland.session'), t('harvestIsland.species'),
        t('stats.harvest.rarity.purple'), t('stats.harvest.rarity.gold'), t('stats.harvest.rarity.radiant')] };
    const settings = loadFishingProfitSettings();
    const { p1, p2, p3 } = normalizeStarWeights(settings.starWeights);
    return { ...resources, harvestBase, attempt, residentAssist,
      insect: t('stats.harvest.kinds.insect.shortLabel'), shore: t('stats.harvest.kinds.shore.shortLabel'),
      newCount: t('stats.harvest.common.newCount', { n: '{{n}}' }), scene, theme: resolved, more: t('common.more'),
      weights: [p1, p2, p3], multiplier: getEffectiveSoupMultiplier(settings),
      sellRadiant: settings.radiantPolicy === 'sell_star3', all: settings.soupScope === 'all_eligible' };
  }, [resources, revision, theme, appTheme, scene, residentAssistStatus, t]);
}
