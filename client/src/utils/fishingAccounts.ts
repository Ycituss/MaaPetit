import type { FishingStatsAccount } from '@/components/FishingReportPanel';
import i18n from '@/i18n';
import { maskUid, maskUidInText } from '@/utils/uid';

function parseUpdatedAt(value?: string | null): number {
  if (!value) return Number.MIN_SAFE_INTEGER;
  const ts = Date.parse(value);
  return Number.isNaN(ts) ? Number.MIN_SAFE_INTEGER : ts;
}

/** 按最近更新时间降序排列统计账号，同时间下将已识别 UID 排在「默认记录」之前。 */
export function sortFishingAccounts(accounts: readonly FishingStatsAccount[]): FishingStatsAccount[] {
  return [...accounts].sort((a, b) => {
    const timeDiff = parseUpdatedAt(b.updated_at) - parseUpdatedAt(a.updated_at);
    if (timeDiff !== 0) return timeDiff;
    const aIsDefault = a.key === 'default' ? 1 : 0;
    const bIsDefault = b.key === 'default' ? 1 : 0;
    if (aIsDefault !== bIsDefault) return aIsDefault - bIsDefault;
    return a.key.localeCompare(b.key);
  });
}

/** 解析统计页应当展示的账号键：优先保留用户当前选择；关闭多账号统计时默认指向默认记录，否则选择最近活跃账号。 */
export function resolvePreferredAccountKey(
  accounts: readonly FishingStatsAccount[],
  currentKey: string | null,
  backendSelectedKey?: string | null,
  multiAccountEnabled = true,
): string {
  if (currentKey && accounts.some((acc) => acc.key === currentKey)) {
    return currentKey;
  }
  if (!multiAccountEnabled) {
    return 'default';
  }
  const sorted = sortFishingAccounts(accounts);
  if (sorted.length > 0) {
    return sorted[0].key;
  }
  return backendSelectedKey || 'default';
}

/** 构造局域网 Web 接口请求路径，与 Rust `FishingStatsQuery` 的 `accountKey` 字段对齐。 */
export function buildFishingStatsApiPath(
  basePath: '/fishing-stats' | '/fishing-stats/clear',
  accountKey?: string | null,
): string {
  const key = accountKey?.trim();
  if (!key) return basePath;
  return `${basePath}?accountKey=${encodeURIComponent(key)}`;
}

/** 账号显示名：后端为默认账本固定返回中文「默认记录」，按界面语言替换；UID 账号默认沿用全站中间位脱敏（`100***001`），显式揭示时显示原样。 */
export function localizeFishingAccountLabel(
  key: string,
  label: string | null | undefined,
  revealUid = false,
): string {
  if (key === 'default') return i18n.t('stats.page.account.default');
  const raw = label ?? key;
  return revealUid ? raw : maskUidInText(raw);
}

/** 格式化账号下拉选项文案；`revealUid` 为真时暂时显示完整 UID。 */
export function formatFishingAccountOption(
  account: FishingStatsAccount,
  revealUid = false,
): string {
  const label = localizeFishingAccountLabel(account.key, account.label, revealUid);
  if (account.days_count > 0) {
    return i18n.t('stats.page.account.option', { label, days: account.days_count });
  }
  return label;
}

/** 统计错误还可能包含 Web 请求中的编码账号键，或删除失败的本地账本路径。 */
export function formatStatsError(error: unknown): string {
  const mask = (_match: string, prefix: string, uid: string) => prefix + maskUid(uid);
  return maskUidInText(String(error))
    .replace(/\b(CN%3[aA])(\d{5,})/g, mask)
    .replace(/\b(CN[\\/]+)(\d{5,})(?=\.json\b)/g, mask);
}

/** 生成按账号区分的导出文件名。 */
export function buildFishingStatsExportFilename(
  accountKey: string | undefined | null,
  todayKey: string,
): string {
  const key = accountKey?.trim();
  if (key && key !== 'default') {
    const safe = key.replace(/[^A-Za-z0-9_-]/g, '-');
    return `obsyc-fishing-stats-${safe}-${todayKey}.json`;
  }
  return `obsyc-fishing-stats-${todayKey}.json`;
}

export interface FishingClearTarget {
  key: string;
  label: string | null;
  isScoped: boolean;
}

/**
 * 解析当前已展示账本的可清空目标。
 * 仅当 `data` 已加载且当前选中的账号键与 `data.selected_key` 一致时返回目标，
 * 避免切换账号尚未返回（或加载失败）时出现“确认框显示 A、实际清空 B”的错删风险。
 */
export function resolveClearAccountTarget(
  data: { selected_key?: string | null; accounts?: readonly FishingStatsAccount[] } | null | undefined,
  selectedAccountKey: string | null | undefined,
  revealUid = false,
): FishingClearTarget | null {
  const loadedKey = data?.selected_key?.trim();
  if (!loadedKey) return null;
  if (selectedAccountKey && selectedAccountKey !== loadedKey) {
    return null;
  }
  const accounts = data?.accounts ?? [];
  const rawLabel = accounts.find((acc) => acc.key === loadedKey)?.label ?? null;
  const label = rawLabel === null ? null : localizeFishingAccountLabel(loadedKey, rawLabel, revealUid);
  const isScoped = accounts.length > 1 || loadedKey !== 'default';
  return { key: loadedKey, label, isScoped };
}

export interface RemovableUidTarget {
  key: string;
  uid: string;
  label: string;
}

// 统计页当前展示的账号。它在页面切换后仍需保留，供 Bot 查询等页面外功能使用。
const SELECTED_FISHING_ACCOUNT_STORAGE_KEY = 'obsyc.selectedFishingAccountKey';

function selectedAccountStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

function normalizeSelectedFishingAccount(key: string | null | undefined): string | null {
  const normalized = key?.trim();
  return normalized && normalized !== 'default' ? normalized : null;
}

function readSelectedFishingAccount(): string | null {
  try {
    const selected = normalizeSelectedFishingAccount(
      selectedAccountStorage()?.getItem(SELECTED_FISHING_ACCOUNT_STORAGE_KEY),
    );
    if (!selected) selectedAccountStorage()?.removeItem(SELECTED_FISHING_ACCOUNT_STORAGE_KEY);
    return selected;
  } catch {
    return null;
  }
}

let selectedFishingAccountKey: string | null = readSelectedFishingAccount();

export function rememberSelectedFishingAccountKey(key: string | null | undefined): void {
  const normalized = normalizeSelectedFishingAccount(key);
  selectedFishingAccountKey = normalized;
  try {
    const storage = selectedAccountStorage();
    if (normalized) storage?.setItem(SELECTED_FISHING_ACCOUNT_STORAGE_KEY, normalized);
    else storage?.removeItem(SELECTED_FISHING_ACCOUNT_STORAGE_KEY);
  } catch {
    // Storage may be unavailable in tests or restricted WebViews; the in-memory value still works.
  }
}

export function getSelectedFishingAccountKey(): string | null {
  return selectedFishingAccountKey;
}

/** A pending Bot query must never clear a newer selection. */
export function clearStaleFishingAccountKey(key: string | null): void {
  if (key && selectedFishingAccountKey === key) rememberSelectedFishingAccountKey(null);
}

/**
 * 解析当前已展示账号是否属于可移除的 UID 记录（`CN:<digits>`）。
 * 仅当界面选中键与任一已加载响应的 `selected_key` 一致时返回目标，
 * 避免切换账号尚未返回时误删其他 UID；即使该 UID 当前 0 天记录也允许移除。
 */
export function resolveRemovableUidTarget(
  fishingData: { selected_key?: string | null; accounts?: readonly FishingStatsAccount[] } | null | undefined,
  harvestData: { selected_key?: string | null; accounts?: readonly FishingStatsAccount[] } | null | undefined,
  selectedAccountKey: string | null | undefined,
  revealUid = false,
): RemovableUidTarget | null {
  const candidate =
    selectedAccountKey?.trim() ||
    fishingData?.selected_key?.trim() ||
    harvestData?.selected_key?.trim();
  if (!candidate || !candidate.startsWith('CN:')) return null;
  const uid = candidate.slice(3).trim();
  if (!uid) return null;
  const fishMatches = fishingData?.selected_key?.trim() === candidate;
  const harvestMatches = harvestData?.selected_key?.trim() === candidate;
  if (!fishMatches && !harvestMatches) return null;
  const matchedAcc =
    fishingData?.accounts?.find((acc) => acc.key === candidate) ??
    harvestData?.accounts?.find((acc) => acc.key === candidate);
  const label = localizeFishingAccountLabel(candidate, matchedAcc?.label ?? `UID ${uid}`, revealUid);
  return { key: candidate, uid, label };
}
