import { create } from 'zustand';
import { createHostRecord } from '@/records/account/store';
import { apiGet, apiPost } from '@/utils/hostClient';

export const neighborTasks = ['request', 'special', 'chat', 'gift', 'invite'] as const;
type Task = typeof neighborTasks[number];
type Row = Partial<Record<Task, { status: string; reason?: string; stone_count?: number }>>;

export interface NeighborSnapshot {
  days: Record<string, Record<string, Row>>;
  revision: string;
}

export interface NeighborEdit {
  name: string;
  task: Task;
  day: string;
  revision: string;
  status: string;
}

// The visit ledger has its own revision, separate from unlocked gift preferences.
export const useNeighborStats = create<NeighborSnapshot & { error: boolean }>(() => ({
  days: {}, revision: '', error: false,
}));

const stats = createHostRecord<NeighborSnapshot>({
  name: '友邻日报',
  event: null, // The agent writes this ledger directly. The open report polls and refreshes after sync.
  read: () => apiGet<NeighborSnapshot>('/neighbor-stats'),
  show: snapshot => useNeighborStats.setState({ ...snapshot, error: false }),
  loadFailed: () => useNeighborStats.setState({ error: true }),
});

export const readNeighborStats = stats.load;
export const updateNeighborStats = (edit: NeighborEdit) =>
  stats.save(() => apiPost<NeighborSnapshot>('/neighbor-stats/update', { edit }));
