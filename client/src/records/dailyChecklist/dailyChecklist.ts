import {
  PETIT_DAILY_RESET_HOUR,
  SERVER_UTC_HOURS,
  petitServerDayKey,
  type GameServer,
} from '@/catalog/gameClock';
import { handbookName } from '@/catalog/gameNames';
import { neighbors } from '@/catalog/handbookNeighbors';

export type DailyChecklistCategoryId = 'quick' | 'planet' | 'neighbors' | 'extra';

export type ChecklistResetKind = 'server_daily' | 'hoyolab_daily';

export type ChecklistIconKey =
  | 'footprint'
  | 'checklist'
  | 'wheat'
  | 'flower'
  | 'dish'
  | 'npc'
  | 'shell'
  | 'furniture'
  | 'clothing'
  | 'album'
  | 'starsea'
  | 'plan'
  | 'tileArt'
  | 'cards'
  | 'gift'
  | 'minigames'
  | 'trophy'
  | 'ticket'
  | 'fish'
  | 'homeWorld';

export type ChecklistJumpTarget =
  | { kind: 'crop'; tab?: 'handbook' | 'market' | 'fertilizer' }
  | { kind: 'flower' }
  | { kind: 'cooking' }
  | { kind: 'neighbor'; neighborId?: string }
  | { kind: 'creature' }
  | { kind: 'furniture' }
  | { kind: 'starsea' }
  | { kind: 'aggregator' }
  | { kind: 'minigames' };

export interface BuiltinChecklistItem {
  id: string;
  category: Exclude<DailyChecklistCategoryId, 'neighbors'>;
  titleKey: string;
  descKey: string;
  icon: ChecklistIconKey;
  maxSteps: number;
  resetKind: ChecklistResetKind;
  externalLinkKind?: 'hoyolab';
  jumpTarget?: ChecklistJumpTarget;
  /** ObsycFramework pipeline entry names whose completion auto-ticks this item today. */
  autoSyncTaskEntries?: readonly string[];
}

export interface CustomChecklistItem {
  id: string;
  category: DailyChecklistCategoryId;
  title: string;
  desc: string;
  maxSteps: number;
  externalUrl?: string;
}

export interface ResolvedChecklistItem {
  id: string;
  category: DailyChecklistCategoryId;
  title: string;
  desc: string;
  maxSteps: number;
  resetKind: ChecklistResetKind;
  isCustom: boolean;
  iconKey?: ChecklistIconKey;
  neighborIconName?: string;
  isBirthdayToday?: boolean;
  externalUrl?: string;
  jumpTarget?: ChecklistJumpTarget;
  autoSyncTaskEntries?: readonly string[];
}

export const DAILY_CHECKLIST_CATEGORIES: readonly DailyChecklistCategoryId[] = [
  'quick',
  'planet',
  'neighbors',
  'extra',
] as const;

export const HOYOLAB_UTC_HOURS = 8;

export const BUILTIN_CHECKLIST_ITEMS: readonly BuiltinChecklistItem[] = [
  // ── Quick Utilities (8) ──
  {
    id: 'buy_star_anchors',
    category: 'quick',
    titleKey: 'dailyChecklist.items.buyStarAnchors.title',
    descKey: 'dailyChecklist.items.buyStarAnchors.desc',
    icon: 'ticket',
    maxSteps: 1,
    resetKind: 'server_daily',
  },
  {
    id: 'daily_footprints',
    category: 'quick',
    titleKey: 'dailyChecklist.items.dailyFootprints.title',
    descKey: 'dailyChecklist.items.dailyFootprints.desc',
    icon: 'footprint',
    maxSteps: 1,
    resetKind: 'server_daily',
    autoSyncTaskEntries: ['Obsyc_ClaimFootprints'],
  },
  {
    id: 'event_rewards',
    category: 'quick',
    titleKey: 'dailyChecklist.items.eventRewards.title',
    descKey: 'dailyChecklist.items.eventRewards.desc',
    icon: 'gift',
    maxSteps: 1,
    resetKind: 'server_daily',
    autoSyncTaskEntries: ['Obsyc_ClaimEvents'],
  },
  {
    id: 'star_orders',
    category: 'quick',
    titleKey: 'dailyChecklist.items.starOrders.title',
    descKey: 'dailyChecklist.items.starOrders.desc',
    icon: 'dish',
    maxSteps: 3,
    resetKind: 'server_daily',
  },
  {
    id: 'hoyolab_checkin',
    category: 'quick',
    titleKey: 'dailyChecklist.items.hoyolabCheckin.title',
    descKey: 'dailyChecklist.items.hoyolabCheckin.desc',
    icon: 'starsea',
    maxSteps: 1,
    resetKind: 'hoyolab_daily',
    externalLinkKind: 'hoyolab',
  },
  {
    id: 'check_mailbox',
    category: 'quick',
    titleKey: 'dailyChecklist.items.checkMailbox.title',
    descKey: 'dailyChecklist.items.checkMailbox.desc',
    icon: 'cards',
    maxSteps: 1,
    resetKind: 'server_daily',
    autoSyncTaskEntries: ['Obsyc_ClaimMail'],
  },
  {
    id: 'monthly_card',
    category: 'quick',
    titleKey: 'dailyChecklist.items.monthlyCard.title',
    descKey: 'dailyChecklist.items.monthlyCard.desc',
    icon: 'ticket',
    maxSteps: 1,
    resetKind: 'server_daily',
  },
  {
    id: 'claim_omnidex',
    category: 'quick',
    titleKey: 'dailyChecklist.items.claimOmnidex.title',
    descKey: 'dailyChecklist.items.claimOmnidex.desc',
    icon: 'shell',
    maxSteps: 1,
    resetKind: 'server_daily',
    autoSyncTaskEntries: ['Obsyc_ClaimEncyclopedia'],
  },

  // ── On Planet (9) ──
  {
    id: 'water_crops_flowers',
    category: 'planet',
    titleKey: 'dailyChecklist.items.waterCropsFlowers.title',
    descKey: 'dailyChecklist.items.waterCropsFlowers.desc',
    icon: 'flower',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'flower' },
  },
  {
    id: 'gather_wood_ore_mound',
    category: 'planet',
    titleKey: 'dailyChecklist.items.gatherWoodOreMound.title',
    descKey: 'dailyChecklist.items.gatherWoodOreMound.desc',
    icon: 'homeWorld',
    maxSteps: 1,
    resetKind: 'server_daily',
  },
  {
    id: 'check_crop_prices',
    category: 'planet',
    titleKey: 'dailyChecklist.items.checkCropPrices.title',
    descKey: 'dailyChecklist.items.checkCropPrices.desc',
    icon: 'wheat',
    maxSteps: 2,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'crop', tab: 'market' },
  },
  {
    id: 'glenn_shop',
    category: 'planet',
    titleKey: 'dailyChecklist.items.glennShop.title',
    descKey: 'dailyChecklist.items.glennShop.desc',
    icon: 'furniture',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'aggregator' },
  },
  {
    id: 'fertilizer_compost',
    category: 'planet',
    titleKey: 'dailyChecklist.items.fertilizerCompost.title',
    descKey: 'dailyChecklist.items.fertilizerCompost.desc',
    icon: 'wheat',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'crop', tab: 'fertilizer' },
  },
  {
    id: 'flower_breeding',
    category: 'planet',
    titleKey: 'dailyChecklist.items.flowerBreeding.title',
    descKey: 'dailyChecklist.items.flowerBreeding.desc',
    icon: 'flower',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'flower' },
  },
  {
    id: 'beachcombing_patrol',
    category: 'planet',
    titleKey: 'dailyChecklist.items.beachcombingPatrol.title',
    descKey: 'dailyChecklist.items.beachcombingPatrol.desc',
    icon: 'shell',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'creature' },
  },
  {
    id: 'daily_cooking_proficiency',
    category: 'planet',
    titleKey: 'dailyChecklist.items.dailyCookingProficiency.title',
    descKey: 'dailyChecklist.items.dailyCookingProficiency.desc',
    icon: 'dish',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'cooking' },
  },
  {
    id: 'craft_furniture_gifts',
    category: 'planet',
    titleKey: 'dailyChecklist.items.craftFurnitureGifts.title',
    descKey: 'dailyChecklist.items.craftFurnitureGifts.desc',
    icon: 'clothing',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'furniture' },
  },

  // ── Extra Activities (6) ──
  {
    id: 'starsea_voyage',
    category: 'extra',
    titleKey: 'dailyChecklist.items.starseaVoyage.title',
    descKey: 'dailyChecklist.items.starseaVoyage.desc',
    icon: 'starsea',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'starsea' },
  },
  {
    id: 'fishing_session',
    category: 'extra',
    titleKey: 'dailyChecklist.items.fishingSession.title',
    descKey: 'dailyChecklist.items.fishingSession.desc',
    icon: 'fish',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'creature' },
  },
  {
    id: 'bug_catching',
    category: 'extra',
    titleKey: 'dailyChecklist.items.bugCatching.title',
    descKey: 'dailyChecklist.items.bugCatching.desc',
    icon: 'shell',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'creature' },
  },
  {
    id: 'galactic_bazaar',
    category: 'extra',
    titleKey: 'dailyChecklist.items.galacticBazaar.title',
    descKey: 'dailyChecklist.items.galacticBazaar.desc',
    icon: 'minigames',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'minigames' },
    autoSyncTaskEntries: ['Obsyc_ClaimBazaarDaily'],
  },
  {
    id: 'visit_friends',
    category: 'extra',
    titleKey: 'dailyChecklist.items.visitFriends.title',
    descKey: 'dailyChecklist.items.visitFriends.desc',
    icon: 'ticket',
    maxSteps: 1,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'aggregator' },
  },
  {
    id: 'friend_market_buy',
    category: 'extra',
    titleKey: 'dailyChecklist.items.friendMarketBuy.title',
    descKey: 'dailyChecklist.items.friendMarketBuy.desc',
    icon: 'furniture',
    maxSteps: 5,
    resetKind: 'server_daily',
    jumpTarget: { kind: 'aggregator' },
  },
] as const;

const HOUR_MS = 60 * 60 * 1000;

export function neighborChecklistItemId(neighborId: string): string {
  return `neighbor:${neighborId}`;
}

export function hoyolabDayKey(now = Date.now()): string {
  return new Date(now + HOYOLAB_UTC_HOURS * HOUR_MS).toISOString().slice(0, 10);
}

export function checklistDayKeyForKind(
  resetKind: ChecklistResetKind,
  now = Date.now(),
  server: GameServer = 'cn',
): string {
  return resetKind === 'hoyolab_daily'
    ? hoyolabDayKey(now)
    : petitServerDayKey(now, server);
}

export function checklistBucketKey(
  resetKind: ChecklistResetKind,
  server: GameServer = 'cn',
  now = Date.now(),
): string {
  const day = checklistDayKeyForKind(resetKind, now, server);
  return resetKind === 'hoyolab_daily' ? `hoyolab:${server}:${day}` : `${server}:${day}`;
}

/**
 * Convert a server/UTC+N reset hour into a `HH:MM` clock string in the user's local timezone.
 * `localTimezoneOffsetMinutes` follows `Date.prototype.getTimezoneOffset()` (e.g. `-420` for UTC+7).
 */
export function formatLocalResetClock(
  sourceUtcHours: number,
  resetHour: number,
  localTimezoneOffsetMinutes = new Date().getTimezoneOffset(),
): string {
  const localUtcMinutes = -localTimezoneOffsetMinutes;
  const totalMinutes = (((resetHour - sourceUtcHours) * 60 + localUtcMinutes) % 1440 + 1440) % 1440;
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}`;
}

export function serverResetClockLabel(
  server: GameServer = 'cn',
  localTimezoneOffsetMinutes = new Date().getTimezoneOffset(),
): string {
  return formatLocalResetClock(SERVER_UTC_HOURS[server], PETIT_DAILY_RESET_HOUR, localTimezoneOffsetMinutes);
}

export function resolveCheckinUrl(server: GameServer): string {
  return server === 'cn' ? 'https://www.miyoushe.com/' : 'https://www.hoyolab.com/';
}

export function isValidExternalUrl(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

export function buildAllChecklistItems(options: {
  t: (key: string, params?: Record<string, unknown>) => string;
  language: string;
  server: GameServer;
  customItems: readonly CustomChecklistItem[];
  metNeighborIds: ReadonlySet<string>;
  now?: number;
}): ResolvedChecklistItem[] {
  const { t, language, server, customItems, metNeighborIds, now = Date.now() } = options;
  const today = new Date(now);
  const todayMonth = today.getMonth() + 1;
  const todayDate = today.getDate();

  const builtins: ResolvedChecklistItem[] = BUILTIN_CHECKLIST_ITEMS.map((item) => ({
    id: item.id,
    category: item.category,
    title: t(item.titleKey),
    desc: t(item.descKey),
    maxSteps: item.maxSteps,
    resetKind: item.resetKind,
    isCustom: false,
    iconKey: item.icon,
    externalUrl: item.externalLinkKind === 'hoyolab' ? resolveCheckinUrl(server) : undefined,
    jumpTarget: item.jumpTarget,
    autoSyncTaskEntries: item.autoSyncTaskEntries,
  }));

  const neighborItems: ResolvedChecklistItem[] = neighbors
    .filter((neighbor) => metNeighborIds.has(neighbor.id))
    .map((neighbor) => {
      const isBirthdayToday =
        neighbor.birthday.month === todayMonth && neighbor.birthday.day === todayDate;
      return {
        id: neighborChecklistItemId(neighbor.id),
        category: 'neighbors',
        title: handbookName(neighbor.names, language),
        desc: isBirthdayToday
          ? t('dailyChecklist.neighborBirthdayToday')
          : t('dailyChecklist.neighborDailyHint'),
        maxSteps: 1,
        resetKind: 'server_daily',
        isCustom: false,
        neighborIconName: neighbor.names['zh-CN'],
        isBirthdayToday,
        jumpTarget: { kind: 'neighbor', neighborId: neighbor.id },
      };
    });

  const customs: ResolvedChecklistItem[] = customItems.map((item) => ({
    id: item.id,
    category: item.category,
    title: item.title,
    desc: item.desc,
    maxSteps: Math.max(1, Math.min(5, Math.round(item.maxSteps || 1))),
    resetKind: 'server_daily',
    isCustom: true,
    iconKey: 'plan',
    externalUrl: item.externalUrl && isValidExternalUrl(item.externalUrl) ? item.externalUrl : undefined,
  }));

  return [...builtins, ...neighborItems, ...customs];
}

export function findAutoSyncItemIds(taskEntry: string): string[] {
  return BUILTIN_CHECKLIST_ITEMS
    .filter((item) => item.autoSyncTaskEntries?.includes(taskEntry))
    .map((item) => item.id);
}

export function clampStepCount(count: number, maxSteps: number): number {
  if (!Number.isFinite(count) || count <= 0) return 0;
  return Math.min(maxSteps, Math.floor(count));
}

export function isItemComplete(count: number, maxSteps: number): boolean {
  return clampStepCount(count, maxSteps) >= maxSteps;
}
