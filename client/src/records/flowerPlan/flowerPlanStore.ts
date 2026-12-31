/** 排阵计算器的设置留在这台设备上：怎么读，怎么改。每样改动马上照着用；没存下时玩家会看到提示，关掉以后就没有了 */
import { create } from 'zustand';
import { flowerSeconds } from '@/catalog/flowerLayout';
import { createDeviceRecord, createWorkingCopy } from '@/records/device';
import { MAX_FLOWER_STOCK } from '@/records/flowerInventory';
import { clampMaxFlowerCount, readFlowerPlan, type FlowerSettings } from './flowerPlan';

interface FlowerPlanStore {
  readonly settings: FlowerSettings;
  /** 上次停在排阵计算器上，下次打开还在那里 */
  readonly showSimulator: boolean;
  /** 「数量上限」 */
  readonly maxFlowerCount: number;
  /** 深度优化找几秒 */
  readonly seconds: number;
  /** 只说改了哪几项，别的窗口刚改的留着 */
  change: (changes: Partial<FlowerSettings>) => void;
  setShowSimulator: (shown: boolean) => void;
  setMaxFlowerCount: (count: number) => void;
  setSeconds: (seconds: number) => void;
}

const savedPlan = createDeviceRecord('obsyc-flower-plan-v1', { read: readFlowerPlan });
const savedMaxCount = createDeviceRecord('obsyc-flower-max-count-v1', {
  read: (stored) => (typeof stored === 'number' ? clampMaxFlowerCount(stored) : MAX_FLOWER_STOCK),
});
const savedSeconds = createDeviceRecord('obsyc-flower-solver-seconds-v1', { read: flowerSeconds });

export const useFlowerPlanStore = create<FlowerPlanStore>((set) => {
  const plan = createWorkingCopy(savedPlan, ({ plan: settings, showSimulator }) => set({ settings, showSimulator }));
  const maxCount = createWorkingCopy(savedMaxCount, (maxFlowerCount) => set({ maxFlowerCount }));
  const time = createWorkingCopy(savedSeconds, (seconds) => set({ seconds }));
  const { plan: settings, showSimulator } = plan.read();
  return {
    settings,
    showSimulator,
    maxFlowerCount: maxCount.read(),
    seconds: time.read(),
    change: (changes) => plan.change((now) => ({ ...now, plan: { ...now.plan, ...changes } })),
    setShowSimulator: (shown) => plan.change((now) => (now.showSimulator === shown ? now : { ...now, showSimulator: shown })),
    setMaxFlowerCount: (count) => maxCount.change(() => clampMaxFlowerCount(count)),
    setSeconds: (seconds) => time.change(() => flowerSeconds(seconds)),
  };
});
