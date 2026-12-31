/** 「扫描喜好」：在游戏星湾的资料页读出每位友邻解锁了哪些送礼偏好。存进扫描时登录的账号由宿主做 */
import { create } from 'zustand';
import { createScanRun, type RunProgress } from '@/runs';

export const useNeighborScan = create<RunProgress>(() => ({ busy: false, stopping: false, lines: [] }));

const scan = createScanRun({
  instanceId: 'obsyc-neighbor-scan',
  taskName: 'neighbor_scan',
  entry: 'Obsyc_NeighborScan',
  texts: 'neighborScan',
  store: useNeighborScan,
  report: 'neighbor-scan',
});

export const startNeighborScan = (): Promise<void> => scan.start();
/** 页面打开时：扫描还没完，就接着显示 */
export const resumeNeighborScan = scan.resume;
export const stopNeighborScan = scan.stop;
