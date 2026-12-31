import { invoke } from '@tauri-apps/api/core';
import { apiPost } from '@/utils/hostClient';
import { isTauri } from '@/utils/paths';
import { aggregatorWindowKey } from '@/catalog/listing';

const prefix = 'obsyc.aggregator.';
const channels = ['shop_items', 'vegetable_prices', 'featured_flowers', 'consignment_items', 'wanted_items'] as const;
type Channel = typeof channels[number];
type Group = { windowKey: string; tokens: Record<string, string> };
type Snapshot = { clientToken: string; owners: Partial<Record<Channel, Group>> };

// Handles are scoped to the authenticated caller. Never persist them in the WebView.
let current: Snapshot = { clientToken: '', owners: {} };
let pending: Promise<void> | undefined;

export function preparePublicationStore(): Promise<void> {
  pending ??= migrate().finally(() => { pending = undefined; });
  return pending;
}

async function migrate() {
  current = { clientToken: '', owners: {} };
  const originals = new Map<string, string>();
  function read(key: string) {
    const value = localStorage.getItem(prefix + key);
    if (value === null) return undefined;
    originals.set(prefix + key, value);
    const parsed: unknown = JSON.parse(value);
    if (parsed == null) throw new Error('Invalid publication data');
    return parsed;
  }
  const clientToken = read('clientToken');
  if (clientToken !== undefined && typeof clientToken !== 'string') throw new Error('Invalid client identifier');
  const owners = Object.fromEntries(channels.map(channel => [channel, read('owners.' + channel)]));
  const legacy = { clientToken, owners };
  if (!isTauri() && originals.size && !window.isSecureContext) {
    throw new Error('Publication migration requires a secure connection');
  }
  const snapshot: Snapshot = isTauri() ? await invoke('aggregator_prepare', { legacy }) : await apiPost('/aggregator/prepare', legacy);
  if (!/^[a-f0-9]{32}$/.test(snapshot.clientToken) || !channels.every(c => snapshot.owners?.[c]?.tokens)) {
    throw new Error('Missing publication receipt');
  }
  // Move the likes index first, so an interrupted migration can resume from the old client key.
  const likesPrefix = prefix + 'liked-items.';
  if (clientToken) {
    const old = likesPrefix + clientToken.slice(0, 128);
    const key = likesPrefix + snapshot.clientToken;
    const likes = localStorage.getItem(old);
    if (likes !== null && old !== key) {
      localStorage.setItem(key, likes);
      if (localStorage.getItem(key) !== likes) throw new Error('Cannot verify likes');
      originals.set(old, likes);
    }
  }
  for (const [key, original] of [...originals].reverse()) {
    if (localStorage.getItem(key) === original) localStorage.removeItem(key);
  }
  current = snapshot;
}

export function getAggregatorClientToken(): string {
  return current.clientToken;
}

export function getAggregatorOwnerTokens(channel: Channel, now = Date.now()): Record<string, string> {
  const group = current.owners[channel];
  return group?.windowKey === aggregatorWindowKey(channel, now) ? { ...group.tokens } : {};
}

export function setAggregatorOwnerToken(channel: Channel, id: string, handle: string | null, now = Date.now()): void {
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) throw new Error('Invalid resource id');
  const tokens = getAggregatorOwnerTokens(channel, now);
  if (handle === null) delete tokens[id];
  else {
    if (!handle || handle.length > 512) throw new Error('Invalid publication handle');
    Object.defineProperty(tokens, id, { value: handle, enumerable: true, configurable: true, writable: true });
  }
  current.owners[channel] = { windowKey: aggregatorWindowKey(channel, now), tokens };
}

export function clearAggregatorOwnerTokens(channel: Channel, _now?: number): void {
  delete current.owners[channel];
}
