/** 「礼物推荐」先顾哪样、最后一件送不送 */
import { createDeviceRecord } from '@/records/device';
import type { GiftGoal } from './giftPlan';

interface GiftPlanOptions {
  goal: GiftGoal;
  /** 只剩一件的家具也送 */
  giveLast: boolean;
}

export const giftPlanOptions = createDeviceRecord<GiftPlanOptions>('obsyc-gift-plan-v1', {
  read: (stored) => {
    const { goal, giveLast } = Object(stored) as Partial<Record<keyof GiftPlanOptions, unknown>>;
    return { goal: goal === 'visits' ? 'visits' : 'cost', giveLast: giveLast !== false };
  },
});
