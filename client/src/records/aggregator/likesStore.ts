/** The likes on this device, by the name that the host has given it (`getAggregatorClientToken`). Nobody is told when they cannot be saved */
import { createDeviceRecord } from '@/records/device';
import { MAX_LIKES, readLikes, withLike } from './likes';

// `services/publicationStore.ts` moves them once, from the name that an earlier version gave to the client itself
const likesOf = (clientToken: string) => createDeviceRecord<ReadonlySet<string>>(`obsyc.aggregator.liked-items.${clientToken.slice(0, 128)}`, {
  read: readLikes,
  write: (likes) => [...likes].slice(-MAX_LIKES),
}, null);

export const savedLikes = (clientToken: string): ReadonlySet<string> => likesOf(clientToken).read();

/** Remembers whether this one is liked, once the site has said so */
export function keepLike(clientToken: string, key: string, liked: boolean): void {
  likesOf(clientToken).change((now) => withLike(now, key, liked));
}
