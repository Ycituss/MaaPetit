/**
 * The plan of the workbench's 自动做菜 tab: its dishes with their cleaning, storage and editing, and how the
 * agent gets it.
 *
 * It is kept on this device, and the agent gets it only when cooking starts from this tab; the
 * 自动做菜 task has options of its own, and neither reads the other's. Both are edited with the same
 * components and the functions below, and reach the agent in the same shape (see records/cookingOption).
 *
 * Rules with a file of their own: what is set for the whole plan (cookingPlanSettings.ts), which dishes may be
 * in it (autoCookDishes.ts), what to keep back (cookingPlanReserve.ts), what the inventory allows
 * (cookingPlanStock.ts).
 */
import { cookingDetails, recipeById } from '@/catalog/handbookCooking';
import { LEGACY_RECIPE_ID_MAP, type Recipe } from '@/catalog/recipes';
import { isUnlearned, plannable, fitsTray } from './autoCookDishes';
import { readPlanOption } from '@/records/cookingOption';
import { KEEP_ALL } from './cookingPlanReserve';
import { DEFAULT_PLAN_SETTINGS, planSettingParams, readPlanSettings, type PlanSettings } from './cookingPlanSettings';
import type { Format } from '@/records/device';
import type { RecipeStatusInfo } from '@/records/recipeStatus';
import { isGroupRef } from '@/records/ingredientGroups';

/** 这道菜的目标：照常做，或先到自由烹饪做一份来探索（游戏还没学会的菜） */
export type AutoCookTarget = 'cook' | 'unlock';

/**
 * 一格用什么食材：null 用默认的（游戏自动放，或自动选最便宜的）；一种写材料 id；几种写 id 数组，
 * 智能体每轮只用其中一种，用完换下一种（先品质低的，再库存多的）。
 * 材料 id 的位置也可以写食材组（`group:…`，见 ingredientGroups.ts）。
 */
export type SlotMaterials = string | string[] | null;

/**
 * A dish of the plan with what is set for it. Another option of a dish is a line here and one in sanitizePlan; it then
 * goes to the agent as it is, where `PlanEntry` has it and `_listed_rows` reads it (`cooking/plans/l4/plan.py`). Give it to the
 * first dish of a case in `tests/fixtures/plan_cases.json`: only there does a name show that the agent does not read.
 */
export interface AutoCookPlanEntry {
  recipe: string;
  /** 这道菜做几份；智能体按每轮最多 5 份分轮，最后一轮调成剩下的份数。0 跳过，-1 做到食材用完 */
  portions: number;
  /** 每个槽位指定的食材，见 SlotMaterials */
  materials: SlotMaterials[];
  /** 这些槽位持续跟随前一个候选相同的槽位。materials 始终存展开后的值。 */
  followPrevious?: number[];
  /** 'unlock' 只用在「自动探索」的清单：先探索，0 份；自动做菜只做学会了的菜，都是 'cook' */
  target?: AutoCookTarget;
}

export interface AutoCookPlan extends PlanSettings {
  entries: AutoCookPlanEntry[];
}

export const AUTO_COOK_PLAN_KEY = 'obsyc-cooking-autocook-plan-v1';
/** 工作台「自动探索」页签的方案（只放先探索的菜，0 份），和「自动做菜」分开保存 */
export const AUTO_EXPLORE_PLAN_KEY = 'obsyc-cooking-explore-plan-v1';
export const AUTO_COOK_MAX_DISHES = 30;
export const AUTO_COOK_MAX_PORTIONS = 999;
export const FOLLOW_PREVIOUS = 'follow_previous';
/** As portions: until the ingredients run out. The same value as KEEP_ALL: the count box shows both as ∞ */
export const UNLIMITED = KEEP_ALL;
/** 一轮最多做的份数（烹饪界面份数条的上限） */
export const PORTIONS_PER_ROUND = 5;

export const DEFAULT_AUTO_COOK_PLAN: AutoCookPlan = { entries: [], ...DEFAULT_PLAN_SETTINGS };

/** 「自动探索」页签的默认：探索每道菜只做一份，食材品质默认放宽到金色及以下 */
export const DEFAULT_EXPLORE_PLAN: AutoCookPlan = { ...DEFAULT_AUTO_COOK_PLAN, maxQuality: 'gold' };

export function clampPortions(value: unknown): number {
  if (value === UNLIMITED) return UNLIMITED;
  const portions = Math.trunc(Number(value));
  return Number.isFinite(portions) ? Math.min(AUTO_COOK_MAX_PORTIONS, Math.max(0, portions)) : PORTIONS_PER_ROUND;
}

/** 一格选了哪些食材和食材组（没选是空的） */
export function chosenMaterials(value: SlotMaterials | undefined): string[] {
  return value === null || value === undefined ? [] : [value].flat();
}

/** 选的食材按 SlotMaterials 的写法存：没有是 null，一种只写 id（和以前一样），几种写数组 */
export function slotMaterials(ids: readonly string[]): SlotMaterials {
  const unique = [...new Set(ids)];
  return unique.length === 0 ? null : unique.length === 1 ? unique[0] : unique;
}

/** 某道菜每个槽位可选的食材（材料 id），来自图鉴的槽位资料 */
export function slotCandidates(recipe: Recipe): string[][] {
  return (cookingDetails[recipe.name]?.slotItems ?? []).map((slot) => [...new Set(slot)]);
}

export function previousMatchingSlot(slots: string[][], index: number): number {
  const current = slots[index];
  if (!current?.length) return -1;
  for (let i = index - 1; i >= 0; i--) {
    const earlier = slots[i];
    if (current.length === earlier.length && current.every((id) => earlier.includes(id))) return i;
  }
  return -1;
}

function sanitizeMaterials(
  recipe: Recipe, value: unknown, links?: unknown,
): Pick<AutoCookPlanEntry, 'materials' | 'followPrevious'> {
  const slots = slotCandidates(recipe);
  const raw = Array.isArray(value) ? value : [];
  const materials = slots.map((candidates, index) =>
    // 食材组照原样留着：读方案时组可能还没加载，而且组改了、删了清单都不用跟着改（见 resolveSlot）
    slotMaterials([raw[index]].flat().filter((id): id is string =>
      typeof id === 'string' && (isGroupRef(id) || candidates.includes(id)))));
  const followPrevious: number[] = [];
  if (Array.isArray(links)) {
    // 只向前查找，按槽位顺序更新，连续跟随时一次就能传到最后一格。
    for (let index = 1; index < slots.length; index++) {
      if (!links.includes(index)) continue;
      const source = previousMatchingSlot(slots, index);
      if (source < 0) continue;
      materials[index] = materials[source];
      followPrevious.push(index);
    }
  }
  return followPrevious.length ? { materials, followPrevious } : { materials };
}

/** 校验从本机读回或外部传入的方案：去掉不认识或找不到的菜、重复的菜和越界的轮数 */
export function sanitizePlan(
  value: unknown,
  accept: (recipe: Recipe) => boolean = plannable,
  defaults: AutoCookPlan = DEFAULT_AUTO_COOK_PLAN,
  stored = false,
): AutoCookPlan {
  if (!value || typeof value !== 'object') return { ...defaults, entries: [] };
  const raw = value as Partial<Record<keyof AutoCookPlan, unknown>>;
  const entries: AutoCookPlanEntry[] = [];
  for (const item of Array.isArray(raw.entries) ? raw.entries : []) {
    if (!item || typeof item !== 'object') continue;
    const fields = item as Partial<Record<keyof AutoCookPlanEntry | 'rounds', unknown>>;
    if (typeof fields.recipe !== 'string') continue;
    const found = recipeById.get(LEGACY_RECIPE_ID_MAP[fields.recipe] ?? fields.recipe);
    if (!found || !accept(found) || entries.some((entry) => entry.recipe === found.id)) continue;
    // 早期开发版按轮保存，换算成份数（每轮 5 份）
    const portions = fields.portions !== undefined ? fields.portions : Number(fields.rounds ?? 1) * PORTIONS_PER_ROUND;
    entries.push({
      recipe: found.id,
      // 已保存的旧方案用 0 表示做到用完。探索的 0 仍然表示只探索。
      portions: stored && portions === 0 && fields.target !== 'unlock' ? UNLIMITED
        : portions === 'skip' ? 0 : clampPortions(portions),
      ...sanitizeMaterials(found, fields.materials, fields.followPrevious),
      target: fields.target === 'unlock' ? 'unlock' : 'cook',
    });
    if (entries.length >= AUTO_COOK_MAX_DISHES) break;
  }
  return { entries, ...readPlanSettings(raw, defaults) };
}

/**
 * 「自动探索」页签的方案：每道菜都是只探索（target 'unlock'，0 份），智能体探索不了的菜去掉，
 * 不用「今日熟练度已满」。
 */
export function asExplorePlan(plan: AutoCookPlan): AutoCookPlan {
  const entries = plan.entries
    .filter((entry) => {
      const recipe = recipeById.get(entry.recipe);
      return recipe !== undefined && fitsTray(recipe);
    })
    .map((entry) => ({ ...entry, portions: 0, target: 'unlock' as const }));
  return { ...plan, entries, stopWhenFull: false };
}

/**
 * 「自动做菜」的方案：只做学会了的菜，每道都是 'cook'。旧方案里标了先探索、份数 0（只探索）的菜直接去掉：
 * 照常读会变成「做到食材用完」；标了先探索又有份数的，按照常做那么多份。
 */
export function asCookPlan(plan: AutoCookPlan): AutoCookPlan {
  const entries = plan.entries
    .filter((entry) => !(entry.target === 'unlock' && entry.portions === 0))
    .map((entry) => ({ ...entry, target: 'cook' as const }));
  return { ...plan, entries };
}

/**
 * 探索清单里还要留着的菜：记录明确是已学会的（自由烹饪专属菜是图鉴已收集）去掉，
 * 状态待确认的留着，所以记录还没读出来时不会误删。
 */
export function stillToExplore(
  entries: readonly AutoCookPlanEntry[],
  statusById: ReadonlyMap<string, RecipeStatusInfo>,
  collected: ReadonlySet<string> = new Set(),
): AutoCookPlanEntry[] {
  return entries.filter((entry) => {
    const recipe = recipeById.get(entry.recipe);
    if (!recipe) return false;
    if (recipe.category === 'free') return !collected.has(recipe.id);
    const info = statusById.get(recipe.id);
    return !(info?.status === 'unlocked' && !isUnlearned(info));
  });
}

/** The plan as it is kept on this device: which dishes may be in it, and how it is set as long as nothing was saved */
export const planFormat = (accept: (recipe: Recipe) => boolean, defaults: AutoCookPlan): Format<AutoCookPlan> => ({
  read: (stored) => sanitizePlan(stored, accept, defaults, true),
  write: (plan) => ({ ...plan, entries: plan.entries.map((entry) => ({ ...entry, portions: writtenPortions(entry) })) }),
});

// 旧客户端会把数字 0 当成无限。显式写 skip，旧智能体遇到它会拒绝运行，避免误做。
const writtenPortions = ({ portions, target }: AutoCookPlanEntry) => (portions === 0 && target !== 'unlock' ? 'skip' as const : portions);

/** What the agent gets of a dish, from the tab and from the task option: all but what only the editor needs, and the target (see planParam) */
const agentEntry = (entry: AutoCookPlanEntry) => {
  const { followPrevious, target, ...sent } = entry;
  return { ...sent, portions: writtenPortions(entry) };
};

export function planParam(entries: readonly AutoCookPlanEntry[]) {
  return entries.map((entry) => (entry.target === 'unlock' ? { ...agentEntry(entry), target: entry.target } : agentEntry(entry)));
}

/**
 * 交给智能体的参数（custom_action_param 整体替换，所以每项都要给）。explore：从「自动探索」页签发起，
 * 清单里 target 为 'unlock' 的菜才按探索做；别处发起时（自动做菜页签、自动流任务选项），
 * 智能体把这样的条目当旧版「只解锁」：0 份的去掉，有份数的照常做。
 */
export function autoCookParams(plan: AutoCookPlan, explore = false): Record<string, unknown> {
  return {
    ...(explore ? { explore: true } : {}),
    plan: planParam(plan.entries),
    max_portions: 0,
    auto_max_batch: true,
    ...planSettingParams(plan),
  };
}

/** 选项里的菜谱清单；不是 JSON 或形状不对时返回 null */
export function planFromOption(value: string): AutoCookPlanEntry[] | null {
  const raw = readPlanOption(value);
  return raw && asCookPlan(sanitizePlan({ entries: raw }, plannable, DEFAULT_AUTO_COOK_PLAN, true)).entries;
}

export function planOptionValue(entries: readonly AutoCookPlanEntry[]): string {
  const cooked = asCookPlan(sanitizePlan({ entries })).entries;
  return JSON.stringify(cooked.map((entry) => ({ ...agentEntry(entry), followPrevious: entry.followPrevious })));
}

/*
 * 方案里的菜的增删改。工作台的 store 和任务选项的编辑器共用：都返回新的值，
 * 加满、重复或越界时原样返回；份数的上下限在这里取，其余的校验交给 sanitizePlan。
 */

/** 没说几份时做一轮。「自动探索」的清单自己把每道都改成只探索（`asExplorePlan`） */
export function addPlanEntry(entries: readonly AutoCookPlanEntry[], recipe: string, portions = PORTIONS_PER_ROUND): AutoCookPlanEntry[] {
  if (entries.length >= AUTO_COOK_MAX_DISHES || entries.some((entry) => entry.recipe === recipe)) return [...entries];
  return [...entries, { recipe, portions: clampPortions(portions), materials: [], target: 'cook' }];
}

/** 怎么改清单里的菜：拿到现在的，给出改过的。页面和按钮只说怎么改，不交出改好的整份：那会盖掉别的窗口刚改的 */
export type EditEntries = (entries: readonly AutoCookPlanEntry[]) => AutoCookPlanEntry[];

/** 清单里这道菜够不够 `portions` 份：做到食材用完的怎样都够；没说几份时，在清单里就够 */
export function hasPortions(entries: readonly AutoCookPlanEntry[], recipe: string, portions?: number): boolean {
  const listed = entries.find((entry) => entry.recipe === recipe)?.portions;
  if (listed === undefined || portions === undefined || listed === UNLIMITED) return listed !== undefined;
  return portions !== UNLIMITED && listed >= portions;
}

/** 清单里要有的一道菜。没说几份的，在清单里就够 */
export type WantedDish = Pick<AutoCookPlanEntry, 'recipe'> & Partial<Pick<AutoCookPlanEntry, 'portions'>>;

/** 每道至少做这么多份：不到的补到这么多，没有的加在最后，满了就加不进。够了的和别的都不动，次序也不变，所以再来一次什么也不变 */
export function atLeastPortions(entries: readonly AutoCookPlanEntry[], wanted: readonly WantedDish[]): AutoCookPlanEntry[] {
  return wanted.reduce<AutoCookPlanEntry[]>((now, { recipe, portions }) => {
    if (hasPortions(now, recipe, portions)) return now;
    return portions !== undefined && hasPortions(now, recipe) ? setPlanPortions(now, recipe, portions) : addPlanEntry(now, recipe, portions);
  }, [...entries]);
}

/** 把这些菜都加进清单，会新加哪几道：照 `atLeast` 的做法，已经在的跳过，加到满为止 */
export function dishesToAdd(entries: readonly AutoCookPlanEntry[], recipes: readonly Recipe[]): AutoCookPlanEntry[] {
  return atLeastPortions(entries, recipes.map(({ id }) => ({ recipe: id }))).slice(entries.length);
}

export function removePlanEntry(entries: readonly AutoCookPlanEntry[], recipe: string): AutoCookPlanEntry[] {
  return entries.filter((entry) => entry.recipe !== recipe);
}

export function movePlanEntry(entries: readonly AutoCookPlanEntry[], recipe: string, offset: -1 | 1): AutoCookPlanEntry[] {
  const next = [...entries];
  const from = next.findIndex((entry) => entry.recipe === recipe);
  const to = from + offset;
  if (from < 0 || to < 0 || to >= next.length) return next;
  [next[from], next[to]] = [next[to], next[from]];
  return next;
}

function updateEntry(
  entries: readonly AutoCookPlanEntry[],
  recipe: string,
  change: (entry: AutoCookPlanEntry) => AutoCookPlanEntry,
): AutoCookPlanEntry[] {
  return entries.map((entry) => (entry.recipe === recipe ? change(entry) : entry));
}

export function setPlanPortions(entries: readonly AutoCookPlanEntry[], recipe: string, portions: number): AutoCookPlanEntry[] {
  return updateEntry(entries, recipe, (entry) => ({ ...entry, portions: clampPortions(portions) }));
}

export function setPlanMaterial(
  entries: readonly AutoCookPlanEntry[],
  recipe: string,
  slot: number,
  material: SlotMaterials,
): AutoCookPlanEntry[] {
  const found = recipeById.get(recipe);
  if (!found) return [...entries];
  return updateEntry(entries, recipe, ({ materials, followPrevious = [], ...entry }) => {
    const links = followPrevious.filter((index) => index !== slot);
    const next = [...materials];
    if (material === FOLLOW_PREVIOUS) links.push(slot);
    else next[slot] = material;
    return { ...entry, ...sanitizeMaterials(found, next, links) };
  });
}

/** 删掉一个食材组后，把清单里引用它的格子去掉这一项 */
export function dropPlanGroup(entries: readonly AutoCookPlanEntry[], ref: string): AutoCookPlanEntry[] {
  return entries.map((entry) => ({
    ...entry,
    materials: entry.materials.map((value) => slotMaterials(chosenMaterials(value).filter((item) => item !== ref))),
  }));
}

/** 清单里有几道菜用到这个食材组 */
export function dishesUsingGroup(entries: readonly AutoCookPlanEntry[], ref: string): number {
  return entries.filter((entry) => entry.materials.some((value) => chosenMaterials(value).includes(ref))).length;
}
