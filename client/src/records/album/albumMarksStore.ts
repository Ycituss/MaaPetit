/**
 * 「同步万象收藏」能问要不要取消哪些标记。下面几条都成立才问，有一条说不准就只补充，一个也不取消：
 *
 * 1. 认准了读的是谁的图鉴（`albumRights.ts`），问的是那个账号自己的标记；
 * 2. 开始扫描以前就标着。之后才标的，游戏里那一页可能已经读过了，没有也不说明什么。每个标记自己记着从什么时候起有，所以重放以前的扫描时也
 *    照样答得出来；
 * 3. 玩家没选过「保留」（`keepMarks`）；
 * 4. 它在图鉴里的那几页整个读全了，每个名字都认准，游戏里的总数也不比图鉴少（`planOfSync`）。
 */
import type { AlbumRights } from './albumRights';
import { thingsOf, type AlbumGroup, type AlbumStale } from './albumSync';
import { createDeviceRecord, mapOf } from '@/records/device';
import { knownIds, type MarkId, type Marks } from '@/records/marks';

/** 保留了哪些按账号分开记。标记还是几个账号共用一份的时候，几本图鉴的只写了是哪一本，那时答应过以后不再问 */
const keptUnder = (group: AlbumGroup, account: string) => `${group} ${account}`;

const kept = createDeviceRecord('obsyc-album-kept-v1', mapOf((ids): AlbumStale['ids'] | null => (Array.isArray(ids) ? ids : null)));

/** 记下玩家选了保留的，以后不再问；没记下的，下次同步会再问 */
export function keepMarks(stale: readonly AlbumStale[], account: string): void {
  kept.change((before) => ({ ...before, ...Object.fromEntries(stale.map(({ group, ids }) => {
    const key = keptUnder(group, account);
    return [key, [...new Set([...(before[key] ?? []), ...ids])]];
  })) }));
}

/** 一组标记里第 1、2、3 条成立的 */
export function askableMarks({ savesTo: account, unmarksBefore: before }: AlbumRights, group: AlbumGroup, { marked, since }: Marks): ReadonlySet<MarkId> {
  if (account === null || before === null) return new Set();
  const { [keptUnder(group, account)]: theirs = [], [group]: everybodys = [] } = kept.read();
  const spared = knownIds(thingsOf(group), [...theirs, ...everybodys]);
  return new Set([...marked].filter((id) => !spared.has(id) && (since(id) ?? before) < before));
}
