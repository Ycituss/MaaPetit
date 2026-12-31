import { create } from 'zustand';
import type { GameServer } from '@/catalog/gameClock';
import { createDeviceRecord, createWorkingCopy } from '@/records/device';
import { randomUUID } from '@/utils/randomUUID';
import {
  BUILTIN_CHECKLIST_ITEMS,
  checklistBucketKey,
  clampStepCount,
  findAutoSyncItemIds,
  isValidExternalUrl,
  type ChecklistResetKind,
  type CustomChecklistItem,
  type DailyChecklistCategoryId,
} from './dailyChecklist';

const STORAGE_KEY = 'obsyc-daily-checklist-v1';
const MAX_KEPT_BUCKETS = 35;
const VALID_CATEGORIES = new Set<DailyChecklistCategoryId>(['quick', 'planet', 'neighbors', 'extra']);

export interface DailyChecklistRecord {
  /** Keyed by `${server}:${dayKey}` or `hoyolab:${server}:${dayKey}` -> `{ [itemId]: completedSteps }` */
  readonly progressByBucket: Readonly<Record<string, Readonly<Record<string, number>>>>;
  /** Keyed by bucket key -> list of item IDs auto-completed by Obsyc tasks today */
  readonly autoSyncedByBucket: Readonly<Record<string, readonly string[]>>;
  readonly hiddenIds: readonly string[];
  readonly customItems: readonly CustomChecklistItem[];
  readonly autoSyncTasks: boolean;
}

interface DailyChecklistStore extends DailyChecklistRecord {
  getItemCount: (
    itemId: string,
    resetKind: ChecklistResetKind,
    server: GameServer,
    now?: number,
  ) => number;
  isAutoSynced: (
    itemId: string,
    resetKind: ChecklistResetKind,
    server: GameServer,
    now?: number,
  ) => boolean;
  setItemCount: (
    itemId: string,
    count: number,
    maxSteps: number,
    resetKind: ChecklistResetKind,
    server: GameServer,
    now?: number,
  ) => void;
  toggleItem: (
    itemId: string,
    maxSteps: number,
    resetKind: ChecklistResetKind,
    server: GameServer,
    now?: number,
  ) => void;
  clickStep: (
    itemId: string,
    stepNumber: number,
    maxSteps: number,
    resetKind: ChecklistResetKind,
    server: GameServer,
    now?: number,
  ) => void;
  resetToday: (server: GameServer, now?: number) => void;
  toggleHidden: (itemId: string) => void;
  setHiddenIds: (ids: string[]) => void;
  addCustomItem: (input: {
    title: string;
    desc?: string;
    category: DailyChecklistCategoryId;
    maxSteps?: number;
    externalUrl?: string;
  }) => CustomChecklistItem | null;
  removeCustomItem: (itemId: string) => void;
  setAutoSyncTasks: (enabled: boolean) => void;
  syncTaskCompletion: (taskEntry: string, server: GameServer, now?: number) => void;
}

const DEFAULT_RECORD: DailyChecklistRecord = {
  progressByBucket: {},
  autoSyncedByBucket: {},
  hiddenIds: [],
  customItems: [],
  autoSyncTasks: true,
};

function pruneOldBuckets<T>(map: Readonly<Record<string, T>>): Record<string, T> {
  const keys = Object.keys(map);
  if (keys.length <= MAX_KEPT_BUCKETS) return { ...map };
  const sorted = keys.sort((a, b) => {
    const dayA = a.split(':').pop() ?? '';
    const dayB = b.split(':').pop() ?? '';
    return dayB.localeCompare(dayA);
  });
  const keep = new Set(sorted.slice(0, MAX_KEPT_BUCKETS));
  return Object.fromEntries(Object.entries(map).filter(([k]) => keep.has(k)));
}

function readProgressByBucket(raw: unknown): Record<string, Record<string, number>> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const result: Record<string, Record<string, number>> = {};
  for (const [bucket, entries] of Object.entries(raw as Record<string, unknown>)) {
    if (!entries || typeof entries !== 'object' || Array.isArray(entries)) continue;
    const cleanEntries: Record<string, number> = {};
    for (const [itemId, count] of Object.entries(entries as Record<string, unknown>)) {
      if (typeof count === 'number' && Number.isFinite(count) && count > 0) {
        cleanEntries[itemId] = Math.min(5, Math.floor(count));
      }
    }
    if (Object.keys(cleanEntries).length > 0) result[bucket] = cleanEntries;
  }
  return pruneOldBuckets(result);
}

function readAutoSyncedByBucket(raw: unknown): Record<string, string[]> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const result: Record<string, string[]> = {};
  for (const [bucket, ids] of Object.entries(raw as Record<string, unknown>)) {
    if (!Array.isArray(ids)) continue;
    const clean = [...new Set(ids.filter((id): id is string => typeof id === 'string' && id.length > 0))];
    if (clean.length > 0) result[bucket] = clean;
  }
  return pruneOldBuckets(result);
}

function readCustomItems(raw: unknown): CustomChecklistItem[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter(
      (item): item is CustomChecklistItem =>
        Boolean(item) &&
        typeof item === 'object' &&
        typeof (item as CustomChecklistItem).id === 'string' &&
        typeof (item as CustomChecklistItem).title === 'string' &&
        (item as CustomChecklistItem).title.trim().length > 0 &&
        VALID_CATEGORIES.has((item as CustomChecklistItem).category),
    )
    .map((item) => ({
      id: item.id,
      category: item.category,
      title: item.title.trim(),
      desc: typeof item.desc === 'string' ? item.desc.trim() : '',
      maxSteps: Math.max(1, Math.min(5, Math.floor(Number(item.maxSteps) || 1))),
      externalUrl:
        typeof item.externalUrl === 'string' && isValidExternalUrl(item.externalUrl)
          ? item.externalUrl.trim()
          : undefined,
    }));
}

export function readDailyChecklistRecord(stored: unknown): DailyChecklistRecord {
  if (!stored || typeof stored !== 'object' || Array.isArray(stored)) return { ...DEFAULT_RECORD };
  const parsed = stored as Partial<Record<keyof DailyChecklistRecord, unknown>>;
  return {
    progressByBucket: readProgressByBucket(parsed.progressByBucket),
    autoSyncedByBucket: readAutoSyncedByBucket(parsed.autoSyncedByBucket),
    hiddenIds: Array.isArray(parsed.hiddenIds)
      ? [...new Set(parsed.hiddenIds.filter((id): id is string => typeof id === 'string'))]
      : [],
    customItems: readCustomItems(parsed.customItems),
    autoSyncTasks: typeof parsed.autoSyncTasks === 'boolean' ? parsed.autoSyncTasks : true,
  };
}

const saved = createDeviceRecord<DailyChecklistRecord>(STORAGE_KEY, {
  read: readDailyChecklistRecord,
});

function createCustomItemId(): string {
  return `custom:${randomUUID()}`;
}

function updateItemCountInState(
  state: DailyChecklistRecord,
  key: string,
  itemId: string,
  nextValue: number,
): DailyChecklistRecord {
  const nextBucket = { ...(state.progressByBucket[key] ?? {}) };
  if (nextValue === 0) delete nextBucket[itemId];
  else nextBucket[itemId] = nextValue;

  const nextProgress = { ...state.progressByBucket };
  if (Object.keys(nextBucket).length === 0) delete nextProgress[key];
  else nextProgress[key] = nextBucket;

  const prevAuto = state.autoSyncedByBucket[key] ?? [];
  const nextAutoList = nextValue === 0 ? prevAuto.filter((id) => id !== itemId) : prevAuto;
  const nextAuto = { ...state.autoSyncedByBucket };
  if (nextAutoList.length === 0) delete nextAuto[key];
  else nextAuto[key] = nextAutoList;

  return {
    ...state,
    progressByBucket: pruneOldBuckets(nextProgress),
    autoSyncedByBucket: pruneOldBuckets(nextAuto),
  };
}

export const useDailyChecklistStore = create<DailyChecklistStore>((set, get) => {
  const copy = createWorkingCopy(saved, (now) => set(now));

  return {
    ...copy.read(),

    getItemCount(itemId, resetKind, server, now = Date.now()) {
      const key = checklistBucketKey(resetKind, server, now);
      return get().progressByBucket[key]?.[itemId] ?? 0;
    },

    isAutoSynced(itemId, resetKind, server, now = Date.now()) {
      const key = checklistBucketKey(resetKind, server, now);
      return (get().autoSyncedByBucket[key] ?? []).includes(itemId);
    },

    setItemCount(itemId, count, maxSteps, resetKind, server, now = Date.now()) {
      const key = checklistBucketKey(resetKind, server, now);
      const nextValue = clampStepCount(count, maxSteps);
      copy.change((state) => updateItemCountInState(state, key, itemId, nextValue));
    },

    toggleItem(itemId, maxSteps, resetKind, server, now = Date.now()) {
      const key = checklistBucketKey(resetKind, server, now);
      copy.change((state) => {
        const current = state.progressByBucket[key]?.[itemId] ?? 0;
        const nextValue = maxSteps <= 1 ? (current >= 1 ? 0 : 1) : (current >= maxSteps ? 0 : current + 1);
        return updateItemCountInState(state, key, itemId, clampStepCount(nextValue, maxSteps));
      });
    },

    clickStep(itemId, stepNumber, maxSteps, resetKind, server, now = Date.now()) {
      const key = checklistBucketKey(resetKind, server, now);
      const clampedStep = Math.max(1, Math.min(maxSteps, stepNumber));
      copy.change((state) => {
        const current = state.progressByBucket[key]?.[itemId] ?? 0;
        const nextValue = clampStepCount(current === clampedStep ? clampedStep - 1 : clampedStep, maxSteps);
        return updateItemCountInState(state, key, itemId, nextValue);
      });
    },

    resetToday(server, now = Date.now()) {
      const serverKey = checklistBucketKey('server_daily', server, now);
      const hoyolabKey = checklistBucketKey('hoyolab_daily', server, now);
      copy.change((state) => {
        const nextProgress = { ...state.progressByBucket };
        delete nextProgress[serverKey];
        delete nextProgress[hoyolabKey];
        const nextAuto = { ...state.autoSyncedByBucket };
        delete nextAuto[serverKey];
        delete nextAuto[hoyolabKey];
        return {
          ...state,
          progressByBucket: nextProgress,
          autoSyncedByBucket: nextAuto,
        };
      });
    },

    toggleHidden(itemId) {
      copy.change((state) => {
        const exists = state.hiddenIds.includes(itemId);
        const hiddenIds = exists
          ? state.hiddenIds.filter((id) => id !== itemId)
          : [...state.hiddenIds, itemId];
        return { ...state, hiddenIds };
      });
    },

    setHiddenIds(ids) {
      copy.change((state) => ({ ...state, hiddenIds: [...new Set(ids)] }));
    },

    addCustomItem(input) {
      const title = input.title.trim();
      if (!title) return null;
      const cleanUrl = input.externalUrl?.trim();
      const item: CustomChecklistItem = {
        id: createCustomItemId(),
        category: input.category,
        title,
        desc: input.desc?.trim() ?? '',
        maxSteps: Math.max(1, Math.min(5, Math.floor(input.maxSteps ?? 1))),
        externalUrl: cleanUrl && isValidExternalUrl(cleanUrl) ? cleanUrl : undefined,
      };
      copy.change((state) => ({
        ...state,
        customItems: [...state.customItems, item],
      }));
      return item;
    },

    removeCustomItem(itemId) {
      copy.change((state) => {
        const nextProgress: Record<string, Record<string, number>> = {};
        for (const [bucket, items] of Object.entries(state.progressByBucket)) {
          const rest = { ...items };
          delete rest[itemId];
          if (Object.keys(rest).length > 0) nextProgress[bucket] = rest;
        }
        return {
          ...state,
          customItems: state.customItems.filter((item) => item.id !== itemId),
          hiddenIds: state.hiddenIds.filter((id) => id !== itemId),
          progressByBucket: nextProgress,
        };
      });
    },

    setAutoSyncTasks(enabled) {
      copy.change((state) => ({ ...state, autoSyncTasks: enabled }));
    },

    syncTaskCompletion(taskEntry, server, now = Date.now()) {
      if (!get().autoSyncTasks) return;
      const matchedIds = findAutoSyncItemIds(taskEntry);
      if (matchedIds.length === 0) return;
      copy.change((state) => {
        const nextProgress: Record<string, Record<string, number>> = {};
        for (const [k, v] of Object.entries(state.progressByBucket)) {
          nextProgress[k] = { ...v };
        }
        const nextAuto: Record<string, string[]> = {};
        for (const [k, v] of Object.entries(state.autoSyncedByBucket)) {
          nextAuto[k] = [...v];
        }
        for (const id of matchedIds) {
          const def = BUILTIN_CHECKLIST_ITEMS.find((item) => item.id === id);
          if (!def) continue;
          const key = checklistBucketKey(def.resetKind, server, now);
          const bucket = nextProgress[key] ?? {};
          bucket[id] = def.maxSteps;
          nextProgress[key] = bucket;
          const synced = nextAuto[key] ?? [];
          if (!synced.includes(id)) synced.push(id);
          nextAuto[key] = synced;
        }
        return {
          ...state,
          progressByBucket: pruneOldBuckets(nextProgress),
          autoSyncedByBucket: pruneOldBuckets(nextAuto),
        };
      });
    },
  };
});
