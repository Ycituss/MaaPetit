import { subscribeBackendEvent } from '@/utils/backendEvent';
import { loggers } from '@/utils/logger';
import { parseRadiantCatchEvent } from '@/utils/radiantCatchEvent';
import * as wsService from '@/services/wsService';
import type { RadiantCatchAgentEvent } from '@/types/radiantCatch';

const log = loggers.app;
const listeners = new Set<(event: RadiantCatchAgentEvent) => void>();
const seen = new Map<string, number>();
const SEEN_TTL_MS = 24 * 60 * 60 * 1000;
const MAX_SEEN_EVENTS = 128;
let started = false;
let stopBackend: (() => void) | null = null;

function pruneSeen(now: number): void {
  for (const [key, at] of seen) {
    if (now - at > SEEN_TTL_MS) seen.delete(key);
  }
  while (seen.size > MAX_SEEN_EVENTS) {
    const oldest = seen.keys().next().value;
    if (oldest === undefined) break;
    seen.delete(oldest);
  }
}

function dispatch(raw: unknown): void {
  const event = parseRadiantCatchEvent(raw);
  if (!event) {
    log.debug('[radiant-catch] Ignored invalid agent event');
    return;
  }

  const now = Date.now();
  const key = `${event.instance_id}:${event.event_id}`;
  if (seen.has(key)) return;
  seen.set(key, now);
  pruneSeen(now);

  for (const listener of [...listeners]) {
    try {
      listener(event);
    } catch (error) {
      log.warn('[radiant-catch] Listener failed:', error);
    }
  }
}

function ensureStarted(): void {
  if (started) return;
  started = true;
  stopBackend = subscribeBackendEvent<unknown>(
    'obsyc-agent-event',
    dispatch,
    () => wsService.onAgentEvent(dispatch),
    (error) => log.warn('[radiant-catch] Failed to subscribe:', error),
  );
}

export function subscribeRadiantCatch(
  listener: (event: RadiantCatchAgentEvent) => void,
): () => void {
  ensureStarted();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function resetRadiantCatchEventServiceForTests(): void {
  listeners.clear();
  seen.clear();
  stopBackend?.();
  stopBackend = null;
  started = false;
}
