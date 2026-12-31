/** 预设保存可重复使用的配方清单，与会扣减件数的本次队列分开，留在同一台设备上。 */
import { createDeviceRecord, mapOf } from '@/records/device';
import { sameCrafts, sanitizeCraftQueue, type CraftBatch } from './craftQueue';

export const craftPresets = createDeviceRecord('obsyc-craft-presets-v1', mapOf<CraftBatch>((stored, name) => {
  if (!name.trim() || !Array.isArray(stored)) return null;
  const entries = sanitizeCraftQueue(stored);
  return entries.length && entries.length === stored.length ? entries : null;
}));

/** 同名的预设在确认期间变了，不能悄悄覆盖。null 分别表示新建、删除。 */
export function editCraftPreset(name: string, before: CraftBatch | null, next: CraftBatch | null) {
  let changed = false;
  const saved = craftPresets.change(now => {
    const previous = Object.prototype.hasOwnProperty.call(now, name) ? now[name] : null;
    const matches = previous && before ? sameCrafts(previous, before) : previous === before;
    if (!matches) return now;
    const updated = { ...now };
    if (next) {
      changed = true;
      return { ...updated, [name]: sanitizeCraftQueue(next) };
    }
    delete updated[name];
    changed = true;
    return updated;
  });
  return !saved ? 'failed' : changed ? 'saved' : 'changed';
}
