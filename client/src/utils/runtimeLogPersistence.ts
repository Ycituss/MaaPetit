import type { LogEntry } from '@/stores/types';
import { DEFAULT_MAX_LOGS_PER_INSTANCE } from '@/types/config';
import { purifyHtml } from './htmlPurify';

export const STARTUP_FREE_NOTICE_LOG_ID = 'obsyc-startup-free-notice';
const RUNTIME_LOG_STORAGE_KEY = 'mxu.runtime-logs.v1';
const STORAGE_VERSION = 1;
const STORAGE_WRITE_DEBOUNCE_MS = 250;

interface PendingPersistedLogsSnapshot {
  logs: Record<string, readonly LogEntry[]>;
  maxLogsPerInstance: number;
}

let pendingPersistedLogsSnapshot: PendingPersistedLogsSnapshot | null = null;
let pendingPersistedLogsTimeout: number | null = null;
let pendingPersistedLogsIdleCallback: number | null = null;

interface PersistedLogEntry {
  id: string;
  timestamp: string;
  type: LogEntry['type'];
  message: string;
  html?: string;
}

interface PersistedRuntimeLogs {
  version: number;
  savedAt: string;
  logs: Record<string, PersistedLogEntry[]>;
}

function canUseLocalStorage(): boolean {
  try {
    return typeof window !== 'undefined' && typeof window.localStorage !== 'undefined';
  } catch {
    return false;
  }
}

function clearPendingPersistedLogsWrite(): void {
  if (pendingPersistedLogsTimeout !== null) {
    window.clearTimeout(pendingPersistedLogsTimeout);
    pendingPersistedLogsTimeout = null;
  }

  if (
    pendingPersistedLogsIdleCallback !== null &&
    typeof window !== 'undefined' &&
    'cancelIdleCallback' in window
  ) {
    window.cancelIdleCallback(pendingPersistedLogsIdleCallback);
    pendingPersistedLogsIdleCallback = null;
  }
}

function serializeRuntimeLogs(
  logs: Record<string, readonly LogEntry[]>,
  maxLogsPerInstance: number,
): string | null {
  const sanitized = sanitizeRuntimeLogs(logs, maxLogsPerInstance);
  if (Object.keys(sanitized).length === 0) {
    return null;
  }

  const payload: PersistedRuntimeLogs = {
    version: STORAGE_VERSION,
    savedAt: new Date().toISOString(),
    logs: Object.fromEntries(
      Object.entries(sanitized).map(([instanceId, entries]) => [
        instanceId,
        entries.map((entry) => ({
          id: entry.id,
          timestamp: entry.timestamp.toISOString(),
          type: entry.type,
          message: entry.message,
          html: entry.html,
        })),
      ]),
    ),
  };

  return JSON.stringify(payload);
}

export function flushPersistedRuntimeLogs(): void {
  if (!canUseLocalStorage() || pendingPersistedLogsSnapshot === null) return;

  const snapshot = pendingPersistedLogsSnapshot;
  clearPendingPersistedLogsWrite();
  pendingPersistedLogsSnapshot = null;

  const payload = serializeRuntimeLogs(snapshot.logs, snapshot.maxLogsPerInstance);
  if (payload === null) {
    try {
      window.localStorage.removeItem(RUNTIME_LOG_STORAGE_KEY);
    } catch {
      // Ignore storage cleanup failures. Persistence is best-effort only.
    }
    return;
  }

  try {
    window.localStorage.setItem(RUNTIME_LOG_STORAGE_KEY, payload);
  } catch {
    try {
      window.localStorage.removeItem(RUNTIME_LOG_STORAGE_KEY);
    } catch {
      // Ignore storage cleanup failures. Persistence is best-effort only.
    }
  }
}

function schedulePersistedLogsWrite(snapshot: PendingPersistedLogsSnapshot): void {
  pendingPersistedLogsSnapshot = snapshot;
  clearPendingPersistedLogsWrite();

  pendingPersistedLogsTimeout = window.setTimeout(() => {
    pendingPersistedLogsTimeout = null;

    if (typeof window !== 'undefined' && 'requestIdleCallback' in window) {
      pendingPersistedLogsIdleCallback = window.requestIdleCallback(() => {
        pendingPersistedLogsIdleCallback = null;
        flushPersistedRuntimeLogs();
      });
      return;
    }

    flushPersistedRuntimeLogs();
  }, STORAGE_WRITE_DEBOUNCE_MS);
}

function normalizeLimit(limit: number): number {
  if (!Number.isFinite(limit)) return DEFAULT_MAX_LOGS_PER_INSTANCE;
  return Math.min(10000, Math.max(100, Math.floor(limit)));
}

function isLogType(value: unknown): value is LogEntry['type'] {
  return value === 'info' || value === 'success' || value === 'warning' ||
    value === 'error' || value === 'agent' || value === 'focus';
}

function sanitizeLogEntries(
  entries: readonly unknown[],
  limit: number,
  fromStorage: boolean,
  purifyRichText: boolean,
): LogEntry[] {
  const deduped = new Map<string, LogEntry>();

  for (const entry of entries) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const { id, message, type, timestamp: rawTimestamp, html } =
      entry as Partial<Record<keyof LogEntry, unknown>>;
    if (typeof id !== 'string' || typeof message !== 'string' || !isLogType(type)) continue;
    if (!(rawTimestamp instanceof Date) && typeof rawTimestamp !== 'string') continue;
    const timestamp = rawTimestamp instanceof Date ? rawTimestamp : new Date(rawTimestamp);
    if (Number.isNaN(timestamp.getTime())) continue;

    const row: LogEntry = { id, timestamp, type, message, html: typeof html === 'string' ? html : undefined };
    // 展开历史日志时，后端或磁盘的同 ID 副本不能抹掉当前会话的任务关联。
    if (!fromStorage) {
      const event = (entry as LogEntry).taskEvent ?? deduped.get(id)?.taskEvent;
      if (event) row.taskEvent = event;
      const origin = (entry as LogEntry).feedbackOrigin ?? deduped.get(id)?.feedbackOrigin;
      if (origin) row.feedbackOrigin = origin;
    }
    deduped.set(id, row);
  }

  const retained = [...deduped.values()]
    .sort((a, b) => a.timestamp.getTime() - b.timestamp.getTime())
    .slice(-limit);

  if (!purifyRichText) return retained;

  return retained.map(({ html, ...entry }) => {
    const cleanHtml = html ? purifyHtml(html) : '';
    return cleanHtml ? { ...entry, html: cleanHtml } : entry;
  });
}

function sanitizeRuntimeLogs(
  logs: Record<string, unknown>,
  maxLogsPerInstance: number,
  fromStorage = false,
  purifyRichText = fromStorage,
): Record<string, LogEntry[]> {
  const limit = normalizeLimit(maxLogsPerInstance);
  return Object.fromEntries(
    Object.entries(logs).flatMap(([instanceId, entries]) => {
      if (!Array.isArray(entries)) return [];
      const valid = sanitizeLogEntries(entries, limit, fromStorage, purifyRichText);
      return valid.length > 0 ? [[instanceId, valid] as const] : [];
    }),
  );
}

function removeStoredRuntimeLogs(): void {
  try {
    window.localStorage.removeItem(RUNTIME_LOG_STORAGE_KEY);
  } catch {
    // Best-effort cleanup; ignore storage removal failures for consistency.
  }
}

export function loadPersistedRuntimeLogs(maxLogsPerInstance: number): Record<string, LogEntry[]> {
  if (!canUseLocalStorage()) return {};

  try {
    const raw = window.localStorage.getItem(RUNTIME_LOG_STORAGE_KEY);
    if (!raw) return {};

    const parsed = JSON.parse(raw) as Partial<PersistedRuntimeLogs> | null;
    if (
      parsed?.version !== STORAGE_VERSION ||
      !parsed.logs ||
      typeof parsed.logs !== 'object' ||
      Array.isArray(parsed.logs)
    ) {
      if (pendingPersistedLogsSnapshot === null) {
        removeStoredRuntimeLogs();
      }
      return {};
    }

    const sanitized = sanitizeRuntimeLogs(parsed.logs, maxLogsPerInstance, true);
    if (Object.keys(sanitized).length === 0) {
      if (pendingPersistedLogsSnapshot === null) {
        removeStoredRuntimeLogs();
      }
      return {};
    }

    return sanitized;
  } catch {
    if (pendingPersistedLogsSnapshot === null) {
      removeStoredRuntimeLogs();
    }
    return {};
  }
}

export function persistRuntimeLogs(
  logs: Record<string, readonly LogEntry[]>,
  maxLogsPerInstance: number,
): void {
  if (!canUseLocalStorage()) return;

  const hasAnyEntry = Object.values(logs).some(
    (entries) => Array.isArray(entries) && entries.length > 0,
  );
  if (!hasAnyEntry) {
    clearPersistedRuntimeLogs();
    return;
  }

  schedulePersistedLogsWrite({ logs, maxLogsPerInstance });
}

export function clearPersistedRuntimeLogs(
  instanceId?: string,
  maxLogsPerInstance: number = DEFAULT_MAX_LOGS_PER_INSTANCE,
): void {
  if (!canUseLocalStorage()) return;

  if (!instanceId) {
    clearPendingPersistedLogsWrite();
    pendingPersistedLogsSnapshot = null;
    removeStoredRuntimeLogs();
    return;
  }

  const effectiveLimit = pendingPersistedLogsSnapshot?.maxLogsPerInstance ?? maxLogsPerInstance;
  const existing = pendingPersistedLogsSnapshot
    ? sanitizeRuntimeLogs(pendingPersistedLogsSnapshot.logs, effectiveLimit)
    : loadPersistedRuntimeLogs(maxLogsPerInstance);
  if (!(instanceId in existing)) return;

  const { [instanceId]: _, ...rest } = existing;
  if (Object.keys(rest).length === 0) {
    clearPersistedRuntimeLogs();
    return;
  }

  persistRuntimeLogs(rest, effectiveLimit);
}

export function mergeRuntimeLogs(
  maxLogsPerInstance: number,
  ...sources: Array<Record<string, readonly LogEntry[]>>
): Record<string, LogEntry[]> {
  const merged = new Map<string, LogEntry[]>();

  for (const source of sources) {
    for (const [instanceId, entries] of Object.entries(source)) {
      const current = merged.get(instanceId) ?? [];
      merged.set(instanceId, [...current, ...entries]);
    }
  }

  return sanitizeRuntimeLogs(Object.fromEntries(merged.entries()), maxLogsPerInstance, false, true);
}
