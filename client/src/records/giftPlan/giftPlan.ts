/**
 * 今天给每位友邻送什么。几位一起算，同一样东西不会重复分。
 *
 * 先后：能发现新喜好的最多 → 有东西送的最多 → 花费最少或跑得最少（选的那个在前，另一个分平手）→ 最喜爱的优先。
 *
 * 两条规则是玩家试出来的：
 * - 同时对上喜爱和反感时算反感，会被退回。所以只送喜欢的，又喜欢又不喜欢的不送（`worthGiving`）。
 * - 每次赠送只计入一条喜好，同时符合几条时无法确定计入哪一条，见 `possibleLikes`。
 *
 * 做法：每一组友邻用二进制的一位表示一位，把所有分法都算完，得到的是确切的最优。友邻太多时算不完，分批算（`TOGETHER`）。
 * - 不用出门的（背包里的、自己做的）：每样东西的每一件最多给一位，算出每一组最好能分到多少。
 * - 要买的：每家店看成「能满足哪几位、各要多少钱」，算出每一组最少跑几家。现在不查今天谁在卖，一样东西当作一家店；
 *   店里的东西不会卖完，所以一家店里同一样能买给好几位。
 * - 再试遍「哪几位去买」。
 * 上面没管几份抢同一种材料。抢的时候，抢的几位里至少有一位要少用一点：每一位各试一次，留下最好的，直到够用。
 * 这时可能不是绝对最优，但不会把材料算给两个人。
 *
 * 背包中的物品按出售价格计算花费；材料足够再制作一件时，取出售价格与材料成本中的较低者，因此同一物品总是优先使用背包中已有的。
 * 送出的数量多于可再次制作的数量时，结果也可能不是绝对最优。
 */

import type { HeldCount } from '@/records/inventory';
import type { GiftKey } from '@/records/neighbors';
import type { ItemId } from '@/catalog/backpackItemIds';
import { observedGiftCredit } from '@/catalog/handbookGiftTags';
import { opinionOf, type Opinion } from '@/catalog/giftReactions';
import type { GiftReaction } from '@/catalog/neighborGifts';

export type GiftGoal = 'cost' | 'visits';
export type GiftSource = 'bag' | 'cook' | 'craft' | 'shop';

/** 一位友邻喜欢的一条：点名的礼物或标签 */
export interface GiftLike {
  reaction: 'love' | 'like';
  /** 在友邻记录里怎么认 */
  key: GiftKey;
  /** 礼物或标签的名字 */
  name: string;
  /** 已经解锁 */
  found: boolean;
  /** 没有记过，不知道解锁了没有；`found` 是 false */
  unsure?: boolean;
  /** 对得上的物品，中文名 */
  items: ReadonlySet<string>;
  /** 按花色推测对得上的花 */
  inferred: ReadonlySet<string>;
}

export interface GiftDislike {
  key: GiftKey;
  name: string;
  found: boolean;
  items: ReadonlySet<string>;
}

export interface Receiver {
  id: string;
  likes: readonly GiftLike[];
  dislikes: readonly GiftDislike[];
  /** 点过「换一个」的 */
  skipped: ReadonlySet<string>;
}

export interface MadeGift {
  source: 'cook' | 'craft';
  /** 材料 id → 用几个 */
  materials: ReadonlyMap<string, number>;
  /** 这些材料能卖多少碎钱；查不到时是 null */
  value: number | null;
  /** 没收集过的家具，不知道玩家会不会做 */
  untried?: boolean;
}

/** 背包里能送的一样东西，和有几件 */
export interface HeldGift extends HeldCount {
  id: string;
  /** 一件能卖多少碎钱，友邻服饰是买价；查不到时是 null */
  value: number | null;
  /** 最后一件留着不送 */
  keepLast?: boolean;
  /** 友邻服饰，已经专门买来送：能发现新喜好时先用它，不看价钱 */
  outfit?: boolean;
}

/** 手头有什么 */
export interface GiftSupply {
  /** 中文名 → 送出去的那件的编号，服饰是友邻版 */
  ids: ReadonlyMap<string, ItemId>;
  /** 按中文名 */
  bag: ReadonlyMap<string, HeldGift>;
  /** 材料够、现在做得了的料理和家具 */
  made: ReadonlyMap<string, MadeGift>;
  /** 材料 id → 手头几个 */
  materials: ReadonlyMap<string, number>;
  /** 格连商店卖的家具 → 买价 */
  shop: ReadonlyMap<string, number>;
  /** 今天还能在别人店里买几件 */
  purchases: number;
}

export interface GiftChoice {
  /** 编号；名单里没有时是 null */
  id: ItemId | null;
  /** 中文名 */
  name: string;
  source: GiftSource;
  /** 花费，碎钱；没有价格资料时是 null */
  cost: number | null;
  /** 为了哪一条送的 */
  match: GiftLike;
  /** 能发现新喜好 */
  fresh: boolean;
  /** 不一定：只按花色推测对得上，不知道这一条解锁了没有，或者可能算成别的一条 */
  doubtful: boolean;
  /** 没收集过的家具，不知道玩家会不会做 */
  untried: boolean;
}

export interface GiftPlan {
  /** 友邻 id → 送什么；没有能送的不在里面 */
  gifts: ReadonlyMap<string, GiftChoice>;
  /** 一共花多少碎钱；没有价格资料的不算 */
  cost: number;
  /** 要跑几家店 */
  visits: number;
}

// 大的先比：一位能发现新喜好 > 一位有东西送 > 不一定的 > 选的目标 > 另一个目标 > 最喜爱的 > 现成的。
// 最多十几位、每件不到十万碎钱，小的加起来超不过大的一份。
const FRESH = 1e13;
const GIVEN = 1e12;
const DOUBT = 6e10;
const VISIT = { cost: 1e2, visits: 1e10 } as const;
const COIN = 1e3;
const LOVED = 4;
const HANDY = { bag: 2, cook: 1, craft: 1, shop: 0 } as const;
/** 没有价格资料的排在有价格的后面 */
const UNKNOWN_COST = 1e5;

/**
 * 赠送该物品可能计入的喜好，不符合任何一条时为空。每次赠送只计入其中一条，具体规则尚未确定：实测中，资料页中靠前与靠后的条目、
 * 已解锁的条目都出现过。蛮蛮收到「黑色暖绒拖鞋」，计入早已解锁的「黑色」，「拖鞋」没有解锁；绵朵莉收到「冬日雪宴裙」，
 * 没有计入早已解锁的「蓝色」，而是解锁了「连衣裙」。
 *
 * 点名的最喜爱礼物同时符合喜欢的标签时，目前均计入最喜爱（如独角仙、牛油果），因此不与喜欢的条目混合判断。
 */
export function possibleLikes(likes: readonly GiftLike[], item: string): readonly GiftLike[] {
  const loved = likes.filter(({ reaction, items }) => reaction === 'love' && items.has(item));
  return loved.length ? loved : likes.filter(({ items, inferred }) => items.has(item) || inferred.has(item));
}

/** 赠送该物品所针对的喜好：在可能计入的几条中，未解锁且把握较大的优先。不符合任何一条时为 null */
function hopedFor(likes: readonly GiftLike[], item: string): Pick<GiftChoice, 'match' | 'fresh' | 'doubtful'> | null {
  const possible = possibleLikes(likes, item);
  if (!possible.length) return null;
  // 资料中明确符合的优先于按花色推测的，已记录未解锁的优先于没有记录的
  const rank = ({ found, items, unsure }: GiftLike) => Number(found) * 4 + Number(!items.has(item)) * 2 + Number(unsure === true);
  const match = possible.reduce((best, like) => (rank(like) < rank(best) ? like : best));
  const fresh = !match.found;
  return { match, fresh, doubtful: !match.items.has(item) || (fresh && (possible.length > 1 || match.unsure === true)) };
}

/** 两个价格中的较低者；未知的不参与比较 */
const cheaper = (a: number | null, b: number | null): number | null => (a === null || (b !== null && b < a) ? b : a);

interface Option extends GiftChoice {
  /** 能给出几份 */
  count: number;
  value: number;
}

/** 推荐送哪些：喜不喜欢是一回事，送不送是另一回事。又喜欢又不喜欢的会被退回，名单里没有写的不知道 */
const worthGiving = (opinion: Opinion): boolean => opinion === 'likes';

/** 一位友邻对每样写到的东西怎么看；按花色推测的花算对得上 */
function opinionsOf({ likes, dislikes }: Receiver): Map<string, Opinion> {
  const reactions = new Map<string, GiftReaction[]>();
  const note = (names: Iterable<string>, reaction: GiftReaction) => {
    for (const name of names) reactions.set(name, [...reactions.get(name) ?? [], reaction]);
  };
  for (const { reaction, items, inferred } of likes) note([...items, ...inferred], reaction);
  for (const { items } of dislikes) note(items, 'dislike');
  return new Map([...reactions].map(([name, all]) => [name, opinionOf(all)]));
}

export type GiftUnlockHint =
  | { kind: 'clear' }
  | { kind: 'inferred' }
  | { kind: 'possible'; by: string; observed?: 'hit' | 'miss' }
  | { kind: 'blocked'; by: string; reaction?: 'dislike' };

/** 对照打开的这一条看。每次只计一条，另一条解没解锁都可能计到它。反感会退回，点名的最喜爱优先。 */
export function giftUnlockHints(receiver: Receiver, reaction: GiftReaction, key: GiftKey): ReadonlyMap<string, GiftUnlockHint> {
  const hints = new Map<string, GiftUnlockHint>();
  const target = receiver.likes.find(like => like.reaction === reaction && like.key === key);
  if (!target) return hints;
  const opinions = opinionsOf(receiver);
  for (const item of [...target.items, ...target.inferred]) {
    if (!worthGiving(opinions.get(item) ?? 'unknown')) {
      const refused = receiver.dislikes.find(entry => entry.items.has(item));
      if (refused) hints.set(item, { kind: 'blocked', by: refused.name, reaction: 'dislike' });
      continue;
    }
    const possible = possibleLikes(receiver.likes, item);
    const other = possible.find(like => like !== target);
    if (other) {
      if (!possible.includes(target)) {
        hints.set(item, { kind: 'blocked', by: other.name });
        continue;
      }
      // 仅给仍同时匹配这两个标签的候选加实测提示。自动推荐继续按原规则计算。
      const seen = target.key.startsWith('#') && observedGiftCredit(receiver.id, item, target.name);
      if (seen && possible.some(like => like.key === `#${seen.also}`)) {
        hints.set(item, { kind: 'possible', by: seen.also, observed: seen.result });
      } else {
        hints.set(item, { kind: 'possible', by: other.name });
      }
    } else if (possible.includes(target)) {
      hints.set(item, { kind: target.items.has(item) ? 'clear' : 'inferred' });
    }
  }
  return hints;
}

/** 一位友邻能收的每样东西，好的在前 */
function options(receiver: Receiver, supply: GiftSupply): Option[] {
  const found: Option[] = [];
  for (const [name, opinion] of opinionsOf(receiver)) {
    if (!worthGiving(opinion) || receiver.skipped.has(name)) continue;
    const { match, fresh, doubtful } = hopedFor(receiver.likes, name)!;
    const base = GIVEN + (fresh ? FRESH : 0) - (doubtful ? DOUBT : 0) + (match.reaction === 'love' ? LOVED : 0);
    const add = (source: GiftSource, cost: number | null, count: number, untried = false, weight = cost) => {
      if (count <= 0) return;
      const value = base - (untried ? DOUBT : 0) + HANDY[source] - COIN * Math.min(UNKNOWN_COST, weight ?? UNKNOWN_COST);
      found.push({ id: supply.ids.get(name) ?? null, name, source, cost, match, fresh, doubtful, untried, count, value });
    };
    const held = supply.bag.get(name);
    const made = supply.made.get(name);
    if (held) {
      const cost = made && !made.untried ? cheaper(held.value, made.value) : held.value;
      add('bag', cost, spareCount(held).known, false, held.outfit && fresh ? 0 : cost);
    }
    if (made) add(made.source, made.value, Math.min(...[...made.materials].map(([id, count]) => Math.floor((supply.materials.get(id) ?? 0) / count)), Infinity), made.untried);
    const price = supply.shop.get(name);
    if (price !== undefined) add('shop', price, Infinity);
  }
  return found.sort((a, b) => b.value - a.value || a.name.localeCompare(b.name, 'zh'));
}

const key = ({ name, source }: Pick<GiftChoice, 'name' | 'source'>) => `${source} ${name}`;

/** 背包里能拿几件出来送：留着最后一件的，那一件不算 */
export const spareCount = ({ known, possible, keepLast }: HeldCount & { keepLast?: boolean }): HeldCount => {
  const kept = keepLast ? 1 : 0;
  return { known: Math.max(0, known - kept), possible: Math.max(0, possible - kept) };
};

/** 不用出门的：每一组友邻最好能分到多少（`best`），和怎么分（`take`） */
function atHome(menus: readonly (readonly Option[])[]) {
  const people = menus.length;
  // 别人最多拿走 people - 1 件，所以每位只看最好的 people 件就够
  const units = new Map<string, { count: number; values: Map<number, Option> }>();
  menus.forEach((menu, person) => {
    let left = people;
    for (const option of menu) {
      if (option.source === 'shop') continue;
      if (left <= 0) break;
      left -= option.count;
      const unit = units.get(key(option)) ?? { count: Math.min(option.count, people), values: new Map() };
      unit.values.set(person, option);
      units.set(key(option), unit);
    }
  });
  const pieces = [...units.values()].flatMap(({ count, values }) => Array.from({ length: count }, () => [...values]));
  const size = 1 << people;
  const best = new Float64Array(size).fill(-Infinity);
  best[0] = 0;
  const given = pieces.map(() => new Int8Array(size).fill(-1));
  pieces.forEach((values, piece) => {
    for (let group = size - 1; group > 0; group--) {
      for (const [person, option] of values) {
        const before = group & (1 << person) ? best[group ^ (1 << person)] : -Infinity;
        if (before + option.value > best[group]) {
          best[group] = before + option.value;
          given[piece][group] = person;
        }
      }
    }
  });
  const take = (group: number): [number, Option][] => {
    const taken: [number, Option][] = [];
    let left = group;
    for (let piece = pieces.length - 1; piece >= 0 && left; piece--) {
      const person = given[piece][left];
      if (person < 0) continue;
      taken.push([person, pieces[piece].find(([id]) => id === person)![1]]);
      left ^= 1 << person;
    }
    return taken;
  };
  return { best, take };
}

const members = (group: number): number[] => {
  const people: number[] = [];
  for (let person = 0; group >> person; person++) if (group & (1 << person)) people.push(person);
  return people;
};

/** 要买的：每一组友邻都去买时最好的办法，不超过 `limit` 位 */
function atShops(menus: readonly (readonly Option[])[], limit: number, visit: number) {
  const size = 1 << menus.length;
  const shops = new Map<string, Map<number, Option>>();
  if (limit > 0) menus.forEach((menu, person) => {
    for (const option of menu) {
      if (option.source !== 'shop') continue;
      const shop = shops.get(option.name) ?? new Map<number, Option>();
      shop.set(person, option);
      shops.set(option.name, shop);
    }
  });
  /** 这一组都在同一家买 */
  const together = new Float64Array(size).fill(-Infinity);
  const where: (Map<number, Option> | undefined)[] = [];
  for (const shop of shops.values()) {
    const people = [...shop.keys()];
    /** 在 `group` 后面再加上从第 `from` 个起的一位，还能加 `more` 位 */
    const extend = (group: number, value: number, from: number, more: number) => {
      for (let next = from; next < people.length; next++) {
        const larger = group | (1 << people[next]);
        const worth = value + shop.get(people[next])!.value;
        if (worth > together[larger]) {
          together[larger] = worth;
          where[larger] = shop;
        }
        if (more > 1) extend(larger, worth, next + 1, more - 1);
      }
    };
    extend(0, -visit, 0, limit);
  }
  const best = new Float64Array(size).fill(-Infinity);
  best[0] = 0;
  const first = new Int32Array(size);
  const counts = new Uint8Array(size);
  for (let group = 1; group < size; group++) {
    counts[group] = counts[group & (group - 1)] + 1;
    if (counts[group] > limit) continue;
    const lowest = group & -group;
    for (let part = group; part; part = (part - 1) & group) {
      if (!(part & lowest)) continue;
      const value = together[part] + best[group ^ part];
      if (value > best[group]) {
        best[group] = value;
        first[group] = part;
      }
    }
  }
  const take = (group: number): [number, Option][] => {
    const gifts: [number, Option][] = [];
    for (let left = group; left; left ^= first[left]) {
      for (const person of members(first[left])) gifts.push([person, where[first[left]]!.get(person)!]);
    }
    return gifts;
  };
  return { best, take };
}

interface Assignment {
  /** 第几位 → 送什么 */
  gifts: ReadonlyMap<number, Option>;
  /** 有多好，越大越好 */
  value: number;
}

function assign(menus: readonly (readonly Option[])[], goal: GiftGoal, purchases: number): Assignment {
  const size = 1 << menus.length;
  const home = atHome(menus);
  // 不是每位都有东西送：每一组里挑最好的一部分
  const served = Int32Array.from({ length: size }, (_, group) => group);
  const reach = Float64Array.from(home.best);
  for (let group = 0; group < size; group++) {
    for (const person of members(group)) {
      const less = group ^ (1 << person);
      if (reach[less] > reach[group]) {
        reach[group] = reach[less];
        served[group] = served[less];
      }
    }
  }
  const shops = atShops(menus, purchases, VISIT[goal]);
  let buying = 0;
  const valueOf = (group: number) => shops.best[group] + reach[(size - 1) ^ group];
  for (let group = 0; group < size; group++) if (valueOf(group) > valueOf(buying)) buying = group;
  return { gifts: new Map([...home.take(served[(size - 1) ^ buying]), ...shops.take(buying)]), value: valueOf(buying) };
}

/** 送这件要用掉几个这种材料：自己做用的，或者送的就是它 */
function used({ name, source }: GiftChoice, material: string, { bag, made }: GiftSupply): number {
  if (source === 'shop') return 0;
  return source === 'bag' ? Number(bag.get(name)!.id === material) : made.get(name)!.materials.get(material) ?? 0;
}

/** 今天的推荐里，这一样东西一共要送几件；给了 `source` 时只算这样弄来的 */
export const giftPieces = ({ gifts }: Pick<GiftPlan, 'gifts'>, name: string, source?: GiftSource): number =>
  [...gifts.values()].filter((gift) => gift.name === name && (source === undefined || gift.source === source)).length;

/** 送出去以后背包里少了什么，物品 id → 几件。食材不算：自动做菜做完就从库存里减掉了 */
export function takenBy({ name, source }: GiftChoice, { bag, made }: GiftSupply): ReadonlyMap<string, number> {
  if (source === 'craft') return made.get(name)!.materials;
  const held = source === 'bag' ? bag.get(name) : undefined;
  return new Map(held ? [[held.id, 1]] : []);
}

/** 手头除去这几样，编号：直接送的，和要用到它们的 */
export function withoutThings(supply: GiftSupply, things: ReadonlySet<string>): GiftSupply {
  if (!things.size) return supply;
  return {
    ...supply,
    bag: new Map([...supply.bag].filter(([, { id }]) => !things.has(id))),
    made: new Map([...supply.made].filter(([, { materials }]) => ![...materials.keys()].some((id) => things.has(id)))),
  };
}

/** 合起来不够用的一种材料，和各位要用几个；都够时是 null */
function shortage(gifts: Assignment['gifts'], supply: GiftSupply): { material: string; users: (readonly [person: number, count: number])[] } | null {
  const materials = new Set([...gifts.values()].flatMap(({ name, source }) => (source === 'cook' || source === 'craft' ? [...supply.made.get(name)!.materials.keys()] : [])));
  for (const material of materials) {
    const users = [...gifts].map(([person, gift]) => [person, used(gift, material, supply)] as const).filter(([, count]) => count);
    if (users.reduce((sum, [, count]) => sum + count, 0) > (supply.materials.get(material) ?? 0)) return { material, users };
  }
  return null;
}

/** 送出这几件以后手头还剩什么 */
function leftAfter(gifts: readonly GiftChoice[], supply: GiftSupply): GiftSupply {
  const gone = (id: string) => gifts.reduce((sum, gift) => sum + used(gift, id, supply), 0);
  return {
    ...supply,
    bag: new Map([...supply.bag].map(([name, held]) => [name, { ...held, known: held.known - gone(held.id), possible: held.possible - gone(held.id) }])),
    materials: new Map([...supply.materials].map(([id, count]) => [id, count - gone(id)])),
    purchases: supply.purchases - gifts.filter(({ source }) => source === 'shop').length,
  };
}

/** 一起算的最多这么多位：每多一位，要试的分法多一倍。现在一共 10 位友邻 */
const TOGETHER = 12;

export function planGifts(receivers: readonly Receiver[], supply: GiftSupply, goal: GiftGoal): GiftPlan {
  const chosen = new Map<string, GiftChoice>();
  let waiting = receivers;
  if (receivers.length > TOGETHER) {
    // 分批算时不一定是最优：前一批先挑，所以能发现新喜好的排在前面
    const best = new Map(receivers.map((receiver) => [receiver, options(receiver, supply)[0]?.value ?? -Infinity]));
    waiting = [...receivers].sort((a, b) => best.get(b)! - best.get(a)! || 0);
  }
  for (let left = supply; waiting.length; waiting = waiting.slice(TOGETHER)) {
    const gifts = planTogether(waiting.slice(0, TOGETHER), left, goal);
    for (const [id, gift] of gifts) chosen.set(id, gift);
    left = leftAfter([...gifts.values()], left);
  }
  const gifts = new Map(receivers.flatMap(({ id }) => (chosen.has(id) ? [[id, chosen.get(id)!] as const] : [])));
  return {
    gifts,
    visits: new Set([...gifts.values()].filter(({ source }) => source === 'shop').map(({ name }) => name)).size,
    cost: [...gifts.values()].reduce((sum, { cost }) => sum + (cost ?? 0), 0),
  };
}

/** 几位一起算，返回友邻 id → 送什么 */
function planTogether(receivers: readonly Receiver[], supply: GiftSupply, goal: GiftGoal): Map<string, GiftChoice> {
  let menus = receivers.map((receiver) => options(receiver, supply));
  let result = assign(menus, goal, supply.purchases);
  // 每一轮都从一位的名单里划掉几样，所以一定会停
  for (let short = shortage(result.gifts, supply); short; short = shortage(result.gifts, supply)) {
    const { material, users } = short;
    const tries = users.map(([person, count]) => {
      const less = menus.map((menu, index) => (index === person ? menu.filter((option) => used(option, material, supply) < count) : menu));
      return { menus: less, result: assign(less, goal, supply.purchases) };
    });
    ({ menus, result } = tries.reduce((a, b) => (b.result.value > a.result.value ? b : a)));
  }
  return new Map([...result.gifts].map(([person, { count, value, ...choice }]) => [receivers[person].id, choice] as const));
}

/** 没解锁的反感各拿背包里的什么去试。会退回，所以同一件能给几位试，最后一件也能拿来试 */
export function dislikeTests({ likes, dislikes }: Receiver, supply: GiftSupply): { key: GiftKey; name: string; item: string }[] {
  // 我们的资料有误时，对得上喜爱的可能会被收下：先用对不上的
  const liked = new Set(likes.flatMap(({ items, inferred }) => [...items, ...inferred]));
  return dislikes.filter(({ found }) => !found).flatMap(({ key, name, items }) => {
    const held = [...items].filter((item) => supply.bag.has(item))
      .sort((a, b) => Number(liked.has(a)) - Number(liked.has(b)) || (supply.bag.get(a)!.value ?? UNKNOWN_COST) - (supply.bag.get(b)!.value ?? UNKNOWN_COST));
    return held.length ? [{ key, name, item: held[0] }] : [];
  });
}
