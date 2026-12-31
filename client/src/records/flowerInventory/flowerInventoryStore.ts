/** 手头的花留在这台设备上：怎么读，谁能改哪一样。每样改动马上照着用；没存下时玩家会看到提示，关掉以后就没有了 */
import { create } from 'zustand';
import type { FlowerColorId, FlowerFamilyId } from '@/catalog/flowerHybrid';
import { flowerHandbook } from '@/catalog/handbookFlowers';
import { createDeviceRecord, createWorkingCopy, mapOf } from '@/records/device';
import {
  availableFlowers, clampQty, reconcileStockNotes, stockFromTrial, updateFlowerStock, withNote,
  type FlowerInventory, type FlowersAtHand, type NoteField, type StockNote,
} from './flowerInventory';

interface FlowerInventoryStore extends FlowersAtHand {
  /** 排阵、杂交拿得出来几株 */
  readonly available: FlowerInventory;
  /** 玩家说有这么多株；0 是又不知道了 */
  setCount: (family: FlowerFamilyId, color: FlowerColorId, count: number) => void;
  /** 玩家改了花旁边记着的一项（`withNote`） */
  setNote: (family: FlowerFamilyId, color: FlowerColorId, field: NoteField, value: number | null) => void;
  /** 扫描数到了这些，按 `花系:花色`；没数到的不动 */
  counted: (counts: FlowerInventory) => void;
  /** 试算里填的当成真有的；有一样超过上限时一样也不改 */
  keepTrial: (family: FlowerFamilyId, counts: Partial<Record<FlowerColorId, number>>) => void;
  /** 有几株都不算数了，旁边记着的留着 */
  clear: () => void;
}

const savedInventory = createDeviceRecord('obsyc-flower-inventory-v1', mapOf<number>((stored, key) => {
  const count = typeof stored === 'number' && flowerHandbook.ids.has(key) ? clampQty(stored) : 0;
  return count > 0 ? count : null;
}));

const inRange = (count: unknown) => Number.isInteger(count) && clampQty(count as number) === count;
const savedLedger = createDeviceRecord('obsyc-flower-ledger-v1', mapOf<StockNote>((stored, key) => {
  const { planted, reserve, picked, reminder, zero } = stored as StockNote;
  return flowerHandbook.ids.has(key) && [planted, reserve, picked, reminder].every(inRange) && typeof zero === 'boolean' ? stored as StockNote : null;
}));

export const useFlowerInventory = create<FlowerInventoryStore>((set, get) => {
  const show = (changed: Partial<FlowersAtHand>) => {
    const { inventory, ledger } = { ...get(), ...changed };
    set({ inventory, ledger, available: availableFlowers({ inventory, ledger }) });
  };
  const inventory = createWorkingCopy(savedInventory, (now) => show({ inventory: now }));
  const ledger = createWorkingCopy(savedLedger, (now) => show({ ledger: now }));
  const read = (): FlowersAtHand => ({ inventory: inventory.read(), ledger: ledger.read() });
  /** 从现在存着的改起。两样各有各的键，没变的那一样不碰 */
  const edit = (update: (now: FlowersAtHand) => FlowersAtHand) => {
    const now = read();
    const next = update(now);
    if (next.ledger !== now.ledger) ledger.change(() => next.ledger);
    if (next.inventory !== now.inventory) inventory.change(() => next.inventory);
  };
  /** 手头的数有了新说法 */
  const told = (update: (now: FlowerInventory) => FlowerInventory) => edit((now) => {
    const next = update(now.inventory);
    return { inventory: next, ledger: reconcileStockNotes(now.ledger, now.inventory, next, false) };
  });
  const now = read();
  return {
    ...now,
    available: availableFlowers(now),
    setCount: (family, color, count) => told((held) => updateFlowerStock(held, family, color, count)),
    setNote: (family, color, field, value) => edit((held) => withNote(held, family, color, field, value)),
    counted: (counts) => told((held) => ({ ...held, ...counts })),
    keepTrial: (family, counts) => edit((held) => ({ ...held, inventory: stockFromTrial(held, family, counts).pending ?? held.inventory })),
    clear: () => edit((held) => ({ inventory: {}, ledger: reconcileStockNotes(held.ledger, held.inventory, {}, true) })),
  };
});
