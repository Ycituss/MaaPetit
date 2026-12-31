/**
 * The star code (星空码) is the address of a planet: eight letters and digits. One of them is a letter, for a UID has digits alone. Outside
 * of the Chinese server the region stands before it, such as `ASIA-XCRREENR`.
 */

/** What somebody types into a form for the Chinese server, as he types it: small letters, spaces and hyphens do no harm */
export const normalizeStarCode = (value: string) => value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 8);
export const isValidStarCode = (value: string) => /^[A-Z0-9]{8}$/.test(value) && /[A-Z]/.test(value);

const INTERNATIONAL_STAR_CODE_RE = /^[A-Z]{2,6}-[A-Z0-9]{6,16}$/;

/** What a listing says, to be read by the player in a notification: codes of all servers, however the site writes the region. Empty when it is none */
export function normalizeAlertStarCode(value: string): string {
  const trimmed = value.normalize('NFKC').trim().toUpperCase();
  if (INTERNATIONAL_STAR_CODE_RE.test(trimmed)) return trimmed;
  const cn = normalizeStarCode(trimmed);
  return isValidStarCode(cn) ? cn : '';
}

/**
 * What the visit types into the game. As strict as `src/obsyc/agent/star_visit.py::normalize_code`, which checks the region on the panel
 * of the game first: nothing longer is cut, and no UID is taken for a code. Empty when the game would not take it.
 */
export function normalizeVisitStarCode(value: unknown): string {
  if (typeof value !== 'string') return '';
  const trimmed = value.normalize('NFKC').trim();
  const match = /^(?:(?:ASIA|USA|EUR|THM)-)?([A-Z0-9]{8})$/i.exec(trimmed);
  if (!match || !/[a-z]/i.test(match[1])) return '';
  return trimmed.toUpperCase();
}
