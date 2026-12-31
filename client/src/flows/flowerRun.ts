/**
 * 花朵页的任务共用的一次运行：摆阵（`flowerPlacement.ts`）和数花（`flowerScan.ts`）。两样都要占着游戏窗口，所以一次只跑一样，停止也只有
 * 一个。做到哪一步，智能体写在日志里，页面上显示的就是那一行。
 */
import { create } from 'zustand';
import { createWorkbenchRun } from '@/runs';
import { useAppStore } from '@/stores/appStore';
import { notifyToast } from '@/utils/notifyToast';
import { isTauri, isWindowsOS } from '@/utils/paths';
import { withTimeout } from '@/utils/withTimeout';

export const FLOWER_INSTANCE_ID = 'obsyc-flower';
const PREFIX = '【自动摆阵】';

interface FlowerRun {
  active: AbortController | null;
  /** 现在做到哪一步；停下以后是空的 */
  message: string;
}

export const useFlowerRun = create<FlowerRun>(() => ({ active: null, message: '' }));

export const sayFlowerRun = (message: string): void => useFlowerRun.setState({ message });

/** 智能体认的是 Windows 上的游戏窗口 */
export const flowerRunAvailable = (): boolean => isTauri() && isWindowsOS();

const run = createWorkbenchRun(FLOWER_INSTANCE_ID, ({ active }) => useFlowerRun.setState({ active }));

export const stopFlowerRun = run.stop;

/** 已经在跑一样时什么也不做。`succeeded` 在任务做完以后叫，它抛出的错误和任务失败一样给玩家看 */
export async function startFlowerRun(
  label: string, params: Record<string, unknown>, succeeded?: (signal: AbortSignal) => Promise<void>,
): Promise<void> {
  if (run.running()) return;
  sayFlowerRun('');
  await run.start(async ({ signal, perform }) => {
    const { unsubscribe, failureDetail } = trackFlowerProgress(sayFlowerRun);
    try {
      await perform({
        taskName: 'flower_placement', entry: 'Obsyc_FlowerPlacement', label, params, failureDetail,
        onSuccess: succeeded && (() => succeeded(signal)),
      });
    } catch (error) { // 任务自己出的错它自己说，到这里的是连开始都没开始
      notifyToast('error', error instanceof Error ? error.message : String(error));
    } finally {
      unsubscribe();
      if (signal.aborted) sayFlowerRun('');
    }
  });
}

export function trackFlowerProgress(onMessage: (message: string) => void) {
  let resolveStop!: (message: string) => void;
  const stopped = new Promise<string>(resolve => { resolveStop = resolve; });
  let finished = false;
  const unsubscribe = useAppStore.subscribe(
    state => state.instanceLogs,
    (logs, previous) => {
      if (finished) return;
      // Callbacks without a source instance are routed to the current tab.
      for (const id of [FLOWER_INSTANCE_ID, useAppStore.getState().activeInstanceId]) {
        if (!id || !logs[id] || logs[id] === previous[id]) continue;
        const entries = logs[id];
        const before = previous[id] ?? [];
        const lastId = before[before.length - 1]?.id;
        // Batches may end with the generic task failure. The log also rolls over at its cap.
        let start = entries.length;
        while (start > 0 && entries[start - 1].id !== lastId) start--;
        for (let i = start; i < entries.length; i++) {
          const line = entries[i].message;
          if (!line.startsWith(PREFIX)) continue;
          const message = line.slice(PREFIX.length);
          onMessage(message);
          if (message.startsWith('已停止')) {
            finished = true;
            resolveStop(message);
            return;
          }
        }
      }
    },
  );
  return {
    unsubscribe,
    // The failure callback can arrive before the asynchronous focus log.
    failureDetail: () => withTimeout(stopped, 500).catch(() => ''),
  };
}
