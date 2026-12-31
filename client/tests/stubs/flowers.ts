import { flowerSeconds } from '@/catalog/flowerLayout';
import { availableFlowers, MAX_FLOWER_STOCK, type FlowersAtHand } from '@/records/flowerInventory/flowerInventory';
import { useFlowerInventory } from '@/records/flowerInventory/store';
import { useFlowerJournal } from '@/records/flowerJournal/store';
import { defaultFlowerSettings, newFlowerTrial, readFlowerPlan, type FlowerPlan } from '@/records/flowerPlan/flowerPlan';
import { useFlowerPlanStore } from '@/records/flowerPlan/store';

export const FLOWER_INVENTORY_KEY = 'obsyc-flower-inventory-v1';
export const FLOWER_LEDGER_KEY = 'obsyc-flower-ledger-v1';
export const FLOWER_PLAN_KEY = 'obsyc-flower-plan-v1';
export const FLOWER_SECONDS_KEY = 'obsyc-flower-solver-seconds-v1';
export const FLOWER_JOURNAL_KEY = 'obsyc-flower-journal-v1';

/** The flower pages in a browser that has kept this. They read it when they are loaded, and that was before the test began */
export function readFlowers(kept: ReadonlyMap<string, string>): void {
  const read = (key: string) => JSON.parse(kept.get(key) ?? 'null');
  const flowers: FlowersAtHand = { inventory: read(FLOWER_INVENTORY_KEY) ?? {}, ledger: read(FLOWER_LEDGER_KEY) ?? {} };
  useFlowerInventory.setState({ ...flowers, available: availableFlowers(flowers) });
  const { plan: settings, showSimulator } = readFlowerPlan(read(FLOWER_PLAN_KEY));
  useFlowerPlanStore.setState({ settings, showSimulator, maxFlowerCount: MAX_FLOWER_STOCK, seconds: flowerSeconds(read(FLOWER_SECONDS_KEY)) });
  useFlowerJournal.setState({ rows: read(FLOWER_JOURNAL_KEY) ?? [] });
}

/** What the page works with when nothing was kept */
export function defaultFlowerPlan(): FlowerPlan {
  const settings = defaultFlowerSettings();
  return { ...settings, ...newFlowerTrial(settings) };
}
