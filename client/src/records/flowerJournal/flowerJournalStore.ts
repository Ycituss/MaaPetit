/** 花田实测留在这台设备上，新的在前。每样改动马上照着用；没存下时玩家会看到提示，关掉以后就没有了 */
import { create } from 'zustand';
import { createDeviceRecord, createWorkingCopy, listOf } from '@/records/device';
import { randomUUID } from '@/utils/randomUUID';
import { readObservation, type Observation } from './flowerJournal';

interface FlowerJournalStore {
  readonly rows: readonly Observation[];
  add: (row: Omit<Observation, 'id'>) => void;
  remove: (id: string) => void;
}

const list = listOf(readObservation);
const saved = createDeviceRecord<readonly Observation[]>('obsyc-flower-journal-v1', {
  // 以前存的没有编号，按第几条补一个；下次存的时候一起存下
  read: (stored) => list.read(stored).map((row, index) => ({ ...row, id: typeof row.id === 'string' && row.id ? row.id : `legacy-${index}-${row.day}` })),
  write: list.write,
});

export const useFlowerJournal = create<FlowerJournalStore>((set) => {
  const journal = createWorkingCopy(saved, (rows) => set({ rows }));
  return {
    rows: journal.read(),
    add: (row) => journal.change((rows) => [{ ...row, id: randomUUID() }, ...rows]),
    remove: (id) => journal.change((rows) => rows.filter((row) => row.id !== id)),
  };
});
