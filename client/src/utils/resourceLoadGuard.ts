import { useSyncExternalStore } from 'react';

const KEY_PREFIX = 'obsyc.dirtyResource.';

/**
 * Tracks instances whose backend ObsycFramework resource may hold partially loaded or
 * unreleased paths (e.g. WebUI partial load where destroyResource is a no-op, or Tauri
 * destroyResource / destroyInstance failure).
 *
 * Uses one localStorage key per instance (`obsyc.dirtyResource.<id>`) so multiple
 * open WebUI tabs never overwrite each other's locks, reads live storage state on every
 * check, and listens to `storage` events to keep open UI controls synchronized.
 *
 * If storage is unavailable or `setItem` throws (e.g. QuotaExceededError), the lock is
 * kept in `unpersistedLocalLocks` so the current tab remains safely locked even when
 * `getItem` succeeds and returns `null`.
 *
 * `lastKnownDirty` caches the latest confirmed state per instance (updated on every
 * successful storage read/write and cross-tab clear) so that if `getItem` later throws
 * (e.g. SecurityError) or storage becomes unavailable, a previously persisted lock is
 * preserved instead of silently falling back to `false`.
 */
const unpersistedLocalLocks = new Set<string>();
const lastKnownDirty = new Set<string>();
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) {
    listener();
  }
}

function getStorage(): Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null {
  try {
    const s = globalThis.localStorage;
    if (
      s &&
      typeof s.getItem === 'function' &&
      typeof s.setItem === 'function' &&
      typeof s.removeItem === 'function'
    ) {
      return s;
    }
  } catch {
    // Restricted storage environment
  }
  return null;
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('storage', (event: StorageEvent) => {
    if (event.key && event.key.startsWith(KEY_PREFIX)) {
      // Treat storage events as re-read notifications so stale cross-tab events
      // cannot overwrite a newer local lock; read failures keep lastKnownDirty.
      isResourceDirty(event.key.slice(KEY_PREFIX.length));
      notify();
    } else if (!event.key) {
      for (const id of Array.from(lastKnownDirty)) {
        isResourceDirty(id);
      }
      notify();
    }
  });
}

export function isResourceDirty(instanceId: string): boolean {
  if (!instanceId) return false;
  if (unpersistedLocalLocks.has(instanceId)) return true;
  const storage = getStorage();
  if (storage) {
    try {
      const dirty = storage.getItem(KEY_PREFIX + instanceId) === '1';
      if (dirty) {
        lastKnownDirty.add(instanceId);
      } else {
        lastKnownDirty.delete(instanceId);
      }
      return dirty;
    } catch {
      return lastKnownDirty.has(instanceId);
    }
  }
  return lastKnownDirty.has(instanceId);
}

export function markResourceDirty(instanceId: string): void {
  if (!instanceId) return;
  const wasDirty = isResourceDirty(instanceId);
  lastKnownDirty.add(instanceId);
  const storage = getStorage();
  let persisted = false;
  if (storage) {
    try {
      storage.setItem(KEY_PREFIX + instanceId, '1');
      persisted = true;
    } catch {
      persisted = false;
    }
  }
  if (persisted) {
    unpersistedLocalLocks.delete(instanceId);
  } else {
    unpersistedLocalLocks.add(instanceId);
  }
  if (!wasDirty) {
    notify();
  }
}

export function clearResourceDirty(instanceId: string): void {
  if (!instanceId) return;
  const wasDirty = isResourceDirty(instanceId);
  unpersistedLocalLocks.delete(instanceId);
  lastKnownDirty.delete(instanceId);
  const storage = getStorage();
  if (storage) {
    try {
      storage.removeItem(KEY_PREFIX + instanceId);
    } catch {
      // Ignore storage errors on cleanup
    }
  }
  if (wasDirty) {
    notify();
  }
}

export function useResourceDirty(instanceId: string): boolean {
  return useSyncExternalStore(
    (onStoreChange) => {
      listeners.add(onStoreChange);
      return () => {
        listeners.delete(onStoreChange);
      };
    },
    () => isResourceDirty(instanceId),
    () => false,
  );
}

/**
 * Releases a backend resource or instance with lock synchronization:
 * clears dirty lock on confirmed release, marks dirty and rethrows if release fails.
 */
export async function releaseResourceSafely(
  instanceId: string,
  destroyFn: (id: string) => Promise<void>,
): Promise<void> {
  try {
    await destroyFn(instanceId);
    clearResourceDirty(instanceId);
  } catch (err) {
    markResourceDirty(instanceId);
    throw err;
  }
}

export interface ResourceLoadVerifyParams {
  instanceId: string;
  requestedPathCount: number;
  resIds: number[];
  waitForResult: (resId: number) => Promise<'succeeded' | 'failed'>;
  destroyResource: (instanceId: string) => Promise<void>;
}

export interface ResourceLoadVerifyResult {
  ok: boolean;
  dirty: boolean;
}

/**
 * Shared resource load verification & cleanup across ConnectionPanel, SettingsPage, and Toolbar:
 * - Succeeds ONLY when requestedPathCount > 0, resIds.length === requestedPathCount,
 *   and every submitted path callback resolves to 'succeeded'.
 * - On partial submission or callback failure, attempts backend release and marks
 *   the instance dirty whenever backend release cannot be confirmed.
 */
export async function verifyAndFinalizeResourceLoad({
  instanceId,
  requestedPathCount,
  resIds,
  waitForResult,
  destroyResource,
}: ResourceLoadVerifyParams): Promise<ResourceLoadVerifyResult> {
  const submittedAll = requestedPathCount > 0 && resIds.length === requestedPathCount;
  if (submittedAll) {
    const results = await Promise.all(resIds.map((resId) => waitForResult(resId)));
    if (results.every((r) => r === 'succeeded')) {
      clearResourceDirty(instanceId);
      return { ok: true, dirty: false };
    }
  }

  // Failure path: if any path was submitted, backend may retain partial resource state.
  if (resIds.length === 0) {
    return { ok: false, dirty: isResourceDirty(instanceId) };
  }

  try {
    await releaseResourceSafely(instanceId, destroyResource);
    return { ok: false, dirty: false };
  } catch {
    return { ok: false, dirty: true };
  }
}
