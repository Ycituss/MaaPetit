/**
 * 料理工作台的两种扫描：有哪些食材，学会了哪些菜。和别的扫描一样，智能体只读，存进扫描时登录的账号由宿主做；
 * 它们和做菜、料理店合用一次运行（`cookingRun.ts`）
 */
import { loadMarks } from '@/records/marks/store';
import { createScanRun } from '@/runs';
import { cookingRunAvailable, scanHere } from './cookingRun';

const inventory = createScanRun({
  ...scanHere({ name: 'inventory', running: 'inventoryScan.connecting' }),
  taskName: 'cooking_inventory_scan_next',
  entry: 'Obsyc_CookingInventoryScanNext',
  texts: 'inventoryScan',
  report: 'inventory-scan',
});

const recipes = createScanRun({
  ...scanHere({ name: 'recipes', running: 'recipeScan.connecting' }),
  taskName: 'cooking_recipe_scan_next',
  entry: 'Obsyc_CookingRecipeScanNext',
  texts: 'recipeScan',
  report: 'recipe-scan',
});

/**
 * 扫描库存：自由烹饪的食材列表。智能体认出是谁的游戏以后，照那个账号的收集标记排除肯定没有的食材（`cooking/collected.py`）；
 * 只有一个账号时，以前版本留在这个浏览器里的标记读一次就交给它了，所以先读
 */
export async function startInventoryScan(): Promise<void> {
  if (cookingRunAvailable()) await inventory.start({}, loadMarks);
}

/** 同步烹饪台：读取菜谱列表四个分类里每道菜的解锁状态和熟练度 */
export async function startRecipeScan(): Promise<void> {
  if (cookingRunAvailable()) await recipes.start();
}
