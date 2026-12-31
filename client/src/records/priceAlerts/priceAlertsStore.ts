/** The price alerts on this device. Whoever changes one is told whether it was saved, and says so */
import { createDeviceRecord, listOf, useDeviceRecord } from '@/records/device';
import { randomUUID } from '@/utils/randomUUID';
import { eachCropOnce, markedSent, readPriceAlert, refusedAlert, settledAlerts, type PriceAlert, type ReachedPrice } from './priceAlerts';

const entries = listOf(readPriceAlert);
const alerts = createDeviceRecord<readonly PriceAlert[]>('obsyc.aggregator.vegetablePriceSubscriptions', { ...entries, read: (stored) => eachCropOnce(entries.read(stored)) }, null);

export const usePriceAlerts = (): readonly PriceAlert[] => useDeviceRecord(alerts);
export const readPriceAlerts = alerts.read;

/** One for this crop at that price. Says what stands against it, and `unsaved` when it could not be kept: then there is none */
export function addPriceAlert(crop: string, target: number): 'added' | 'duplicate' | 'invalid' | 'unsaved' {
  const refused = refusedAlert(alerts.read(), crop, target);
  if (refused) return refused;
  return alerts.change((now) => [{ id: randomUUID(), crop, target }, ...now]) ? 'added' : 'unsaved';
}

/** At another price. It goes out for that also when it has gone out today; false when it was not saved */
export const setPriceTarget = (id: string, target: number): boolean =>
  alerts.change((now) => now.map((alert) => (alert.id === id ? { id, crop: alert.crop, target } : alert)));

/** False when it is still there */
export const removePriceAlert = (id: string): boolean => alerts.change((now) => now.filter((alert) => alert.id !== id));

/**
 * Notes that these go out with this message, before they do. Gives back how to note whether it was taken, which is false when that could not
 * be saved, and null when it must not go out: the player has changed one of them meanwhile, or the note could not be saved.
 */
export function markAlertsSent(batch: readonly ReachedPrice[], requestId: string): ((taken: boolean) => boolean) | null {
  const before = alerts.read();
  const marked = markedSent(before, batch, requestId);
  if (!marked || !alerts.change(() => marked)) return null;
  return (taken) => alerts.change((later) => settledAlerts(later, before, requestId, taken));
}
