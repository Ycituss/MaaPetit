/**
 * 图鉴收集（已收集到图鉴的菜）。按账号存在料理记录的 `collected_recipes` 里，
 * 料理食谱工作台的勾选和「同步万象收藏」都读写这一份，做菜的任务探索出一道也加进去。
 *
 * 旧版本留在这台设备上，键是 `obsyc-cuisine-owned-v1`（不分账号）。第一次打开时，
 * 如果当前账号的记录里还没有这个字段，就把本机的旧勾选迁移进去一次。
 */
import type { CookingRecord } from './cookingRecord';
import { RECIPES, LEGACY_RECIPE_ID_MAP } from '@/catalog/recipes';
import { knownIds, marksIn, type Marks, type MarksDifference } from '@/records/marks';

export const LEGACY_OWNED_STORAGE_KEY = 'obsyc-cuisine-owned-v1';
/** 本机旧勾选迁移进了哪个账号；迁移进 default 的，识别到游戏账号后再迁移一次 */
export const OWNED_MIGRATED_STORAGE_KEY = 'obsyc-cuisine-owned-migrated-v1';

/** 菜品图鉴。它的标记不在 `records/marks` 的记录里，所以这里没有名字：往那里写编译不过 */
export const recipeHandbook = {
  ids: new Set(RECIPES.map((recipe) => recipe.id)),
  renamed: LEGACY_RECIPE_ID_MAP,
};

/** 账号记录里已收集的菜；没有记录时为空 */
export function collectedRecipeIds(record: CookingRecord | null | undefined): Set<string> {
  return knownIds(recipeHandbook, record?.collected_recipes?.items ?? []);
}

/** 同样的标记，和别的图鉴一个样子：每道从什么时候起标着。没有记下时间的，最晚是名单上次改的时候 */
export function dishMarks({ collected_recipes: list }: CookingRecord): Marks<string> {
  if (!list) return { marked: new Set(), begun: false, since: () => null };
  return marksIn(recipeHandbook, Object.fromEntries(list.items.map((id) => [id, list.since?.[id] ?? list.updated_at])));
}

/**
 * 已收集的菜，其余的都没收集（和 `wholeMarks` 一样）。账号没同步过万象收藏也没勾选过时是 null，一道也不知道：
 * 「未烹饪」只按待掌握判断，自由烹饪专属菜也不知道收没收集。记录里有 collected_recipes 字段（哪怕是空的）就算有。
 */
export function wholeRecipeMarks(record: CookingRecord | null | undefined): ReadonlySet<string> | null {
  return record?.collected_recipes ? collectedRecipeIds(record) : null;
}

/** 标上和去掉这些菜要发的修改 */
export const dishChanges = ({ add, remove }: MarksDifference<string>): Record<string, boolean> =>
  Object.fromEntries([...add.map((id) => [id, true]), ...remove.map((id) => [id, false])]);
