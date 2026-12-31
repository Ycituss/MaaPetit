/** Whether the listings of 聚合站 are shown as cards or as rows. Nobody is told when that cannot be saved */
import { savedText, saveText } from '@/records/device';

export type AggregatorViewMode = 'card' | 'list';

/** Kept as a plain word, not as JSON */
const KEY = 'obsyc.aggregator.viewMode';

export const savedViewMode = (): AggregatorViewMode => (savedText(KEY) === 'list' ? 'list' : 'card');

export function keepViewMode(mode: AggregatorViewMode): void {
  try {
    saveText(KEY, mode);
  } catch {
    // It is shown that way all the same
  }
}
