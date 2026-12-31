/** 玩家自己记的种植等级和果王保底，留在这台设备上，几个账号共用。没存下时玩家会看到提示，关掉以后就没有了 */
import { create } from 'zustand';
import { PLANTING_LEVELS, RADIANT_PITY_TABLE } from '@/catalog/cropPlantingData';
import { createDeviceRecord, createWorkingCopy } from '@/records/device';

interface CropNotes {
  readonly plantingLevel: number;
  /** 连着出了几个普通果王：越多，下一个越可能是焕彩的 */
  readonly pityCount: number;
}

interface CropNotesStore extends CropNotes {
  setLevel: (level: number) => void;
  setPity: (count: number) => void;
}

const within = (stored: unknown, least: number, most: number, otherwise: number) =>
  (typeof stored === 'number' ? Math.max(least, Math.min(most, Math.trunc(stored))) : otherwise);

const saved = createDeviceRecord<CropNotes>('obsyc-crop-meta-v1', {
  read: (stored) => {
    const { plantingLevel, pityCount } = Object(stored) as Partial<Record<keyof CropNotes, unknown>>;
    return { plantingLevel: within(plantingLevel, 1, PLANTING_LEVELS.length, 6), pityCount: within(pityCount, 0, RADIANT_PITY_TABLE.length - 1, 0) };
  },
});

export const useCropNotes = create<CropNotesStore>((set) => {
  const notes = createWorkingCopy(saved, (now) => set(now));
  return {
    ...notes.read(),
    setLevel: (plantingLevel) => notes.change((now) => ({ ...now, plantingLevel })),
    setPity: (pityCount) => notes.change((now) => ({ ...now, pityCount })),
  };
});
