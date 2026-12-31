/** The dish shop: what is on its shelf, and picking what to sell. No page of it is open to players yet (#1542) */
import { create } from 'zustand';
import i18n from '@/i18n';
import { parseDishScan, type DishScan, type Policy } from '@/records/dishShop';
import { getConfigDir, isWindowsOS, joinPath } from '@/utils/paths';
import { cookingRunAvailable, say, sayDone, startCookingRun, useCookingRun, type CookingTask } from './cookingRun';

/** What the player last set for the plan of the dish shop (`records/dishShop/dishShopPlan.ts`): it outlives the page. */
interface DishDraft {
  mode: Policy['mode'];
  values: Record<Policy['mode'], string>;
  buff: boolean;
  perfect: boolean;
  edits: ReadonlyMap<string, number>;
}

interface DishShop {
  draft: DishDraft;
  /** Nothing changes while a task of the cooking workbench goes */
  editPlan: (patch: Partial<DishDraft>) => void;
  food: DishScan | null;
}

export const useDishShop = create<DishShop>((set) => ({
  draft: { mode: 'ratio', values: { ratio: '2', reserve: '5000' }, buff: false, perfect: false, edits: new Map() },
  editPlan: (patch) => {
    const { active, messageKind } = useCookingRun.getState();
    if (active) return;
    set(({ draft }) => ({ draft: { ...draft, ...patch } }));
    // A previous preselection only describes the submitted plan.
    if (messageKind === 'foodSelect') useCookingRun.setState({ messageKind: null, message: '' });
  },
  food: null,
}));

// The serving picker uses the Win32 foreground wheel under the pointer.
export function dishScanAvailable(): boolean {
  return cookingRunAvailable() && isWindowsOS();
}

const TASK = { taskName: 'glenn_food', entry: 'Obsyc_GlennFood' };
const SCAN: CookingTask = { ...TASK, name: 'foodScan', label: 'dishShop.scan', running: 'dishShop.scanning', done: 'dishShop.scanned' };
const SELECT: CookingTask = { ...TASK, name: 'foodSelect', label: 'dishShop.select', running: 'dishShop.selecting', done: 'dishShop.selected' };

/** How the game may write each dish, besides its Chinese name. */
async function dishNames() {
  const { RECIPES, getRecipeName } = await import('@/catalog/recipes');
  const { EN_RECIPE_NAMES } = await import('@/catalog/recipesEn');
  const { localizedPackName } = await import('@/catalog/gameNames');
  return Object.fromEntries(RECIPES.map(recipe => [
    recipe.id, [EN_RECIPE_NAMES[recipe.name], localizedPackName(recipe.name, 'zh-TW'), getRecipeName(recipe)],
  ]));
}

async function readConfigFile(name: string): Promise<string> {
  const { readTextFile } = await import('@tauri-apps/plugin-fs');
  return readTextFile(joinPath(await getConfigDir(), name));
}

/** The agent writes how far it is, and why it failed, to a file that names the request. */
async function startShopRun(task: CookingTask, params: Record<string, unknown>, succeeded?: () => Promise<void>): Promise<void> {
  if (!dishScanAvailable()) return;
  await startCookingRun(task, async (perform) => {
    const names = await dishNames();
    const request = crypto.randomUUID();
    let completed = false;
    // Progress is optional, including while the agent is replacing the file.
    const progress = async () => {
      try {
        const state = JSON.parse(await readConfigFile('glenn-food-progress.json'));
        return state?.request === request ? state : undefined;
      } catch {
        return undefined;
      }
    };
    await perform({
      params: { ...params, request, names },
      pollIntervalMs: 1000,
      poll: async () => {
        if (completed) return;
        const state = await progress();
        if (!state?.slot || completed) return;
        const counts = i18n.t('dishShop.progress', { slot: state.slot, checked: state.checked });
        say(i18n.t(task.running) + ' ' + counts);
      },
      failureDetail: async () => (await progress())?.error ?? '',
      onSuccess: async () => {
        completed = true;
        await succeeded?.();
        sayDone(task);
      },
      onError: (message, aborted) => {
        completed = true;
        say(aborted ? i18n.t('dishShop.stopped') : message);
      },
    });
  });
}

export function scanDishes(): Promise<void> {
  const scan = crypto.randomUUID();
  return startShopRun(SCAN, { scan }, async () => {
    const food = parseDishScan(await readConfigFile('glenn-food.json'), scan);
    useDishShop.setState(({ draft }) => ({ food, draft: { ...draft, edits: new Map() } }));
  });
}

export function selectDishes(scan: string, sell: Record<number, number[]>, reserve: number): Promise<void> {
  return startShopRun(SELECT, { scan, sell, reserve });
}
