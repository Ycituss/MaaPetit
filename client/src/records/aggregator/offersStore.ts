/** Whom the player has offered to help: the site does not say it with a post. Nobody is told when that cannot be saved */
import { createDeviceRecord } from '@/records/device';

const SAFE_ID = /^[A-Za-z0-9_-]{1,64}$/;
const idsIn = (stored: unknown): readonly string[] => (Array.isArray(stored) ? stored : []).filter((id): id is string => typeof id === 'string' && SAFE_ID.test(id));

const offers = createDeviceRecord<readonly string[]>('obsyc.aggregator.myWantedOffers', { read: idsIn }, null);

/** The ids of the posts */
export const savedOffers = offers.read;

/** Notes that he has offered to help with this post, or no longer does. Gives back the ids with that in them, for the page to go on with also when it could not be saved */
export function keepOffer(id: string, offered: boolean): readonly string[] {
  if (!SAFE_ID.test(id)) return offers.read();
  const next = (now: readonly string[]) => (offered ? [...new Set([...now, id])] : now.filter((other) => other !== id));
  const after = next(offers.read());
  offers.change(next);
  return after;
}
