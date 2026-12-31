/** Transient snapshots from the resident Agent, never merged into the garden ledger. */
export interface LabelSnapshot {
  state: string;
  labels: number;
  toggle: number;
  hover: boolean;
  complete: boolean;
  unsaved: boolean;
  keys: string[];
  stock: Record<string, number> | null;
}

const prefix = '__OBSYC_LABELS_V1__';
let current: LabelSnapshot | null = null;
const listeners = new Set<() => void>();
let expiry: ReturnType<typeof setTimeout> | undefined;

export function labelSnapshot() {
  return current;
}

export function onLabels(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function publish(snapshot: LabelSnapshot | null) {
  current = snapshot;
  clearTimeout(expiry);
  if (snapshot) expiry = setTimeout(() => publish(null), 9000);
  listeners.forEach(notify => notify());
}

function valid(data: LabelSnapshot): boolean {
  return (
    typeof data === 'object' &&
    typeof data.state === 'string' &&
    Number.isSafeInteger(data.labels) &&
    Number.isSafeInteger(data.toggle) &&
    typeof data.hover === 'boolean' &&
    typeof data.complete === 'boolean' &&
    typeof data.unsaved === 'boolean' &&
    Array.isArray(data.keys) &&
    data.keys.every(key => typeof key === 'string') &&
    (data.stock === null ||
      (typeof data.stock === 'object' &&
        !Array.isArray(data.stock) &&
        Object.values(data.stock).every(q => Number.isSafeInteger(q) && q >= -1)))
  );
}

// The backend batches consecutive lines. Retain unrelated logs, including
// warnings in the same batch, and never turn inventory packets into log rows.
export function consumeLabelLines(batch: string) {
  if (!batch.includes(prefix)) return batch;
  return batch
    .split(/\r?\n/)
    .filter(line => {
      if (!line.includes(prefix)) return true;
      if (!line.startsWith(prefix)) return false;
      if (line.length < 16384) {
        try {
          const data = JSON.parse(line.slice(prefix.length));
          if (data === null || valid(data)) publish(data);
        } catch {
          /* Ignore a truncated packet. A heartbeat will refresh it. */
        }
      }
      return false;
    })
    .join('\n');
}
