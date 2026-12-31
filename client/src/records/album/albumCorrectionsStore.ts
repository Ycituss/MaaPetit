/** 「同步万象收藏」没认准、由玩家选定的名字，下次扫描到同样的字直接照着用 */
import { ALBUM_TABS, type AlbumResults, type AlbumSuggestion, type AlbumTab } from './albumSync';
import { createDeviceRecord, listOf } from '@/records/device';

const LIMIT = 100;

type Correction = { tab: AlbumTab; raw: string; label: string };

function validName(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= 64;
}

const corrections = createDeviceRecord('obsyc-album-corrections-v1', listOf((stored): Correction | null => {
  const { tab, raw, label } = stored as Correction;
  return ALBUM_TABS.includes(tab) && validName(raw) && validName(label) ? stored as Correction : null;
}), 'album.memoryFailed');

export const correctionCount = (): number => corrections.read().length;

export const clearCorrections = (): boolean => corrections.change(() => []);

// Only remember confirmed, unambiguous rows. Never persist the scan, session or progress here.
// A name read the same way again gets what was chosen last, and of more than LIMIT the oldest are forgotten.
export function rememberChoices(results: AlbumResults, rows: AlbumSuggestion[], choices: ReadonlyMap<number, string>): void {
  const sure = [...choices].flatMap(([index, label]) => {
    const { tab, raw } = rows[index];
    return validName(raw) && validName(label) && results[tab]?.names.filter((v) => v === raw).length === 1 ? [{ tab, raw, label }] : [];
  });
  corrections.change((saved) => sure.reduce(
    (kept, choice) => [...kept.filter(({ tab, raw }) => tab !== choice.tab || raw !== choice.raw), choice], [...saved],
  ).slice(-LIMIT));
}

// Only reapply a choice still offered by the live catalog, never over an automatic match.
export function recallChoices(results: AlbumResults, rows: AlbumSuggestion[]) {
  const saved = corrections.read();
  const hits: (Correction & { index: number })[] = [];
  for (const { tab, raw, index, candidates } of rows) {
    const matches = saved.filter((item) => item.tab === tab && item.raw === raw);
    if (matches.length !== 1 || !candidates.includes(matches[0].label)) continue;
    if (results[tab]?.names.filter((v) => v === raw).length !== 1) continue;
    hits.push({ ...matches[0], index });
  }
  // Two OCR strings can point to the same name. Leave both for manual review in that case.
  return hits.filter((hit) => !hits.some((other) => other !== hit
    && other.tab === hit.tab && other.label === hit.label));
}
