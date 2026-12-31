/** 家具「自动制作」：把队列交给 agent 在手工图桌前逐个做，边做边从队列里减掉做好的 */
import { create } from 'zustand';
import { createChecklistRun, reportReader, type RunProgress, type TaskReport } from '@/runs';
import { useCraftQueueStore } from '@/records/craftQueue/store';
import { craftLines, craftSeen, type CraftEntry, type CraftLine } from '@/records/craftQueue';
import { saveMarks } from '@/records/marks/store';
import type { LivingCatalog } from '@/catalog/livingCatalog';

/** `account` 是制作时登录的账号 */
interface CraftReport extends TaskReport {
  queue?: unknown;
  /** 列表里看到的卡片：打着勾（以前做过）的，和带小袋子（背包里有）的家具名 */
  crafted?: unknown;
  carried?: unknown;
}

interface CraftRun extends RunProgress {
  /** 这一次（或刚结束的那一次）每种家具做得怎样 */
  progress: CraftLine[];
  /** 这一次给图鉴的收集进度补上了几种 */
  collected: number;
  /** 补到了谁的图鉴：不是客户端现在的账号，或者说不准制作时登录的是哪个，所以没有补 */
  whose: 'other' | 'unknown' | null;
}

/** 还没有结果的样子 */
const NOTHING = { lines: [], progress: [], collected: 0, whose: null };

export const useCraftRun = create<CraftRun>(() => ({ busy: false, stopping: false, ...NOTHING }));

const { begin, take, finish } = useCraftQueueStore.getState();

const run = createChecklistRun<CraftReport, readonly CraftEntry[]>({
  instanceId: 'obsyc-craft-queue',
  taskName: 'craft_queue',
  entry: 'Obsyc_CraftQueue',
  texts: 'craftQueue',
  store: useCraftRun,
  clear: () => useCraftRun.setState(NOTHING),
  read: reportReader('craft-queue'),
  list: {
    now: () => useCraftQueueStore.getState().entries,
    unsettled: () => useCraftQueueStore.getState().unsettled,
    begin,
    tick: (session, { queue }) => {
      const progress = craftLines(queue);
      useCraftRun.setState({ progress });
      take(session, progress);
    },
    finish: (session, report) => finish(session, craftLines(report?.queue)),
  },
});

export const stopCraftQueue = run.stop;

/** 收起上一次的结果 */
export function dismissCraftRun(): void {
  if (!run.running()) useCraftRun.setState(NOTHING);
}

/** 做过、背包里有的家具一定收集过：制作时登录的那个账号，图鉴里还没勾的补上 */
async function collectSeen(catalog: LivingCatalog, report: CraftReport | null): Promise<Pick<CraftRun, 'collected' | 'whose'>> {
  const ids = craftSeen(catalog, report);
  if (!ids.size) return { collected: 0, whose: null };
  if (!report?.account) return { collected: 0, whose: 'unknown' };
  const marks = await saveMarks(report.account, { seen: [{ handbook: catalog, ids }] }).catch(() => null);
  return { collected: marks?.added ?? 0, whose: marks && !marks.inUse ? 'other' : null };
}

/** 停下来以后：图鉴补上看到的；还是「制作中」的，没写到结果就断了，可能已经点过「确认制作」 */
const showOutcome = (catalog: LivingCatalog) => async (report: CraftReport | null): Promise<void> => {
  const collected = await collectSeen(catalog, report);
  useCraftRun.setState(({ progress }) => ({
    ...collected,
    progress: progress.map((line) => (line.state === 'working' ? { ...line, state: 'unknown' } : line)),
  }));
};

/** 打开家具页时调用：页面刷新前、或者别的页面开始的制作还没有收尾，就接着看它 */
export const resumeCraftQueue = (catalog: LivingCatalog): Promise<void> => run.resume(showOutcome(catalog));

/** 开始制作。上一次还没有收尾时不开始新的，只接着看那一次，队列已经清空也一样：还在做就显示进度，做完了就减掉做好的 */
export async function startCraftQueue(catalog: LivingCatalog): Promise<void> {
  const queue = useCraftQueueStore.getState().entries.flatMap(({ id, count }) => {
    const item = catalog.byId.get(id);
    return item?.craft ? [{ id, name: item.name, count }] : [];
  });
  if (queue.length || useCraftQueueStore.getState().unsettled) await run.start({ queue }, showOutcome(catalog));
}
