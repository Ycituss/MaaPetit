/** 家具「自动制作」的队列：加进来、排顺序、改件数，对照背包看材料够不够，读 agent 的报告 */
import { groupWishes, type Wishes } from '@/records/wishlist';
import { checkCrafts, shortBy } from '@/records/crafts';
import { certainCount, type Inventory } from '@/records/inventory';
import { craftProfit, type CraftProfit } from '@/catalog/craftProfit';
import type { LivingCatalog } from '@/catalog/livingCatalog';
import { livingShortfall } from '@/records/living';

export const CRAFT_QUEUE_KEY = 'obsyc-craft-queue-v1';
export const CRAFT_RUN_KEY = 'obsyc-craft-run-v1';
/** 和 agent 的 crafting/l4/craft_queue.py 一致 */
export const MAX_CRAFT_KINDS = 100;
export const MAX_CRAFT_COUNT = 999;

/** 要做的一种家具（图鉴 id）和还要做几件 */
export interface CraftEntry {
  id: string;
  count: number;
}

export type CraftBatch = readonly CraftEntry[];

/** 家具 id → 几件 */
export type Pieces = Readonly<Record<string, number>>;

/** 交给宿主的一次制作。和队列一起存在本机，页面刷新后靠它接着减，做好的不会再做一遍 */
export interface NotedCraft {
  /** 报告的会话编号 */
  session: string;
  /** 宿主给这次运行的编号 */
  run: string;
  /** 这一次做好的，已经从队列里减掉几件 */
  taken: Pieces;
}

export const sanitizePieces = (value: unknown): Pieces =>
  Object.fromEntries(Object.entries(Object(value)).filter((entry): entry is [string, number] => isCount(entry[1])));

export function sanitizeNotedCraft(value: unknown): NotedCraft | null {
  const { session, run, taken } = Object(value) as Partial<Record<keyof NotedCraft, unknown>>;
  return typeof session === 'string' && typeof run === 'string' ? { session, run, taken: sanitizePieces(taken) } : null;
}

const clampCount = (count: number) => Math.min(MAX_CRAFT_COUNT, Math.max(1, Math.round(count) || 1));

export function sanitizeCraftQueue(value: unknown): CraftEntry[] {
  if (!Array.isArray(value)) return [];
  const entries = new Map<string, CraftEntry>();
  for (const entry of value) {
    if (typeof entry?.id !== 'string' || typeof entry.count !== 'number' || entries.has(entry.id)) continue;
    entries.set(entry.id, { id: entry.id, count: clampCount(entry.count) });
  }
  return [...entries.values()].slice(0, MAX_CRAFT_KINDS);
}

/** 同一份队列：一样的几种、一样的件数、一样的次序 */
export const sameCrafts = (one: CraftBatch, other: CraftBatch): boolean =>
  one.length === other.length && one.every(({ id, count }, index) => id === other[index].id && count === other[index].count);

/** 这一种在队列里排了几件，没排是 0 */
export const queuedPieces = (entries: CraftBatch, id: string): number => entries.find((entry) => entry.id === id)?.count ?? 0;

/** 每种至少排这么多件：不到的补到这么多，没有的加在最后，满了就加不进。够了的和别的都不动，次序也不变，所以再来一次什么也不变 */
export function atLeastCrafts(entries: CraftBatch, wanted: CraftBatch): CraftEntry[] {
  const counts = new Map(entries.map(({ id, count }) => [id, count]));
  for (const { id, count } of wanted) if (count > (counts.get(id) ?? 0)) counts.set(id, count);
  return sanitizeCraftQueue([...counts].map(([id, count]) => ({ id, count })));
}

/** 把移出去的放回前面。现在队列里有的都不动，件数以现在的为准；满了时放不下原来排在最后的，`leftOut` 是有几种 */
export function putBackCrafts(entries: CraftBatch, removed: CraftBatch): { entries: CraftEntry[]; leftOut: number } {
  const queued = new Set(entries.map(({ id }) => id));
  const missing = removed.filter(({ id }) => !queued.has(id));
  const back = missing.slice(0, Math.max(0, MAX_CRAFT_KINDS - entries.length));
  return { entries: [...back, ...entries], leftOut: missing.length - back.length };
}

export function moveCraft(entries: CraftBatch, id: string, offset: -1 | 1): CraftEntry[] {
  const from = entries.findIndex((entry) => entry.id === id);
  const to = from + offset;
  if (from < 0 || to < 0 || to >= entries.length) return [...entries];
  const next = [...entries];
  [next[from], next[to]] = [next[to], next[from]];
  return next;
}

export function setCraftCount(entries: CraftBatch, id: string, count: number): CraftEntry[] {
  return entries.map((entry) => (entry.id === id ? { id, count: clampCount(count) } : entry));
}

/** 做好了 `made` 件：从要做的里减掉，做完的移出 */
export function takeCrafted(entries: CraftBatch, id: string, made: number): CraftEntry[] {
  return entries.flatMap((entry) => (entry.id !== id ? [entry] : entry.count > made ? [{ id, count: entry.count - made }] : []));
}

/** 导入前保留愿望数量。队列里已有的家具也能改件数，确认时再决定合并还是替换。 */
export function craftWishes(catalog: LivingCatalog, wishes: Wishes): CraftEntry[] {
  return groupWishes(catalog, wishes).craft.map(({ id, count }) => ({ id, count }));
}

/** 从原始愿望中扣除已确认的成品，只生成一次预览，不再扣用户在弹窗里填的数。 */
export function missingCrafts(entries: CraftBatch, inventory: Inventory): CraftEntry[] {
  return entries.flatMap(({ id, count }) => {
    const need = livingShortfall(inventory, { id, count }) ?? count;
    return need > 0 ? [{ id, count: need }] : [];
  });
}

/** 预览与写入都按合并后的种数检查，超限不截断。替换时原队列不计入。 */
export function fitsCraftQueue(existing: CraftBatch, batch: CraftBatch): boolean {
  return new Set([...existing, ...batch].map(({ id }) => id)).size <= MAX_CRAFT_KINDS;
}

export interface CraftNeed {
  /** 材料的中文名 */
  name: string;
  need: number;
  /** 数清了的有几个；null 是一个也说不准 */
  have: number | null;
  /** 可能还不止这些 */
  more: boolean;
  /** 肯定不够 */
  short: boolean;
}

export interface CraftEstimate {
  /** 整个队列要用的材料，缺得多的在前 */
  materials: CraftNeed[];
  /** 从上往下做，每种现在能做几件；null 是不知道 */
  possible: ReadonlyMap<string, number | null>;
}

/** 按手头的件数估算，从上往下做（`checkCrafts`） */
export function estimateCrafts(
  catalog: LivingCatalog,
  entries: CraftBatch,
  inventory: Inventory | null,
): CraftEstimate {
  const { pieces, needs } = checkCrafts(entries.map(({ id, count }) => ({ id, count, craft: catalog.byId.get(id)?.craft ?? {} })), inventory);
  const materials = needs.map((row) => {
    const { known } = row.have;
    const have = certainCount(row.have) ?? (known || null);
    return { name: catalog.materialName(row.material), need: row.need, have, more: known > 0 && certainCount(row.have) === null, lacking: shortBy(row) ?? 0 };
  })
    .sort((a, b) => b.lacking - a.lacking || b.need - a.need);
  return {
    materials: materials.map(({ lacking, ...row }) => ({ ...row, short: lacking > 0 })),
    possible: new Map(entries.map(({ id }) => [id, pieces.has(id) ? certainCount(pieces.get(id)!) : null])),
  };
}

export interface CraftEarnings {
  /** 每种做一件赚多少碎钱；null 是有原料查不到卖价，算不出 */
  profits: ReadonlyMap<string, number | null>;
  /** 算得出的那些合起来；一种也算不出时是 null */
  total: CraftProfit | null;
  /** 算不出的有几种 */
  unpriced: number;
}

/** 整个队列都做完、都卖掉，比直接卖原料多得多少 */
export function craftEarnings(catalog: LivingCatalog, entries: CraftBatch): CraftEarnings {
  const profits = new Map<string, number | null>();
  const total: CraftProfit = { sell: 0, materials: 0, starred: false };
  let unpriced = 0;
  for (const { id, count } of entries) {
    const piece = craftProfit(catalog.byId.get(id) ?? {});
    profits.set(id, piece && piece.sell - piece.materials);
    if (!piece) {
      unpriced++;
      continue;
    }
    total.sell += piece.sell * count;
    total.materials += piece.materials * count;
    total.starred ||= piece.starred;
  }
  return { profits, total: unpriced < entries.length ? total : null, unpriced };
}

const STATES = ['waiting', 'working', 'done', 'short', 'missing', 'failed', 'unknown'] as const;
export type CraftState = (typeof STATES)[number];

/** 报告里的一种家具：要做几件、做好了几件、现在怎样，还缺什么材料（中文名 → 件数） */
export interface CraftLine {
  id: string;
  name: string;
  count: number;
  made: number;
  state: CraftState;
  lacking: Record<string, number>;
}

const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;

/** agent 报告（cache/craft-queue.json）里的队列；格式不对的不要 */
export function craftLines(value: unknown): CraftLine[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((line) => {
    if (typeof line?.id !== 'string' || typeof line.name !== 'string' || !isCount(line.count) || !isCount(line.made)
      || !STATES.includes(line.state)) return [];
    const lacking = Object.fromEntries(Object.entries(line.lacking ?? {}).filter((entry): entry is [string, number] => isCount(entry[1])));
    return [{ id: line.id, name: line.name, count: line.count, made: line.made, state: line.state, lacking }];
  });
}

/** 报告里说做过、背包里有，或者这次做好了的家具（图鉴 id）。没写到的不代表没有，可能只是没翻到 */
export function craftSeen(catalog: LivingCatalog, report: { queue?: unknown; crafted?: unknown; carried?: unknown } | null): Set<string> {
  const names = new Set([report?.crafted, report?.carried].flatMap((list) => (Array.isArray(list) ? list : [])));
  const seen = catalog.items.filter(({ name }) => names.has(name)).map(({ id }) => String(id));
  const made = craftLines(report?.queue).filter((line) => line.made > 0 && catalog.ids.has(line.id)).map(({ id }) => id);
  return new Set([...seen, ...made]);
}
