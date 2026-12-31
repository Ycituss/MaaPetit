/** 「扫描背包」：读游戏背包的各个页签。件数由宿主存进扫描时登录的账号，其中的食材更新料理「库存」，看到的在它的图鉴里标为已收集 */
import { create } from 'zustand';
import i18n from '@/i18n';
import { BACKPACK_SECTIONS, type BackpackSectionId } from '@/catalog/backpackTabs';
import { createScanRun, type RunProgress } from '@/runs';

/** What the player chooses for it. The case of this task has to choose something for each (`client/tests/cases/tasks`) */
export interface BackpackChoices {
  sections: BackpackSectionId[];
}

interface BackpackScanState extends RunProgress, BackpackChoices {}

export const useBackpackScan = create<BackpackScanState>(() => ({ busy: false, stopping: false, lines: [], sections: ['furniture'] }));

/** 打开窗口时只选当前页面的那几类 */
export function presetBackpackSection(section: BackpackSectionId | readonly BackpackSectionId[]): void {
  if (!scan.running()) useBackpackScan.setState({ sections: typeof section === 'string' ? [section] : [...section] });
}

export function toggleBackpackSection(section: BackpackSectionId): void {
  const { sections } = useBackpackScan.getState();
  if (scan.running() || (sections.includes(section) && sections.length === 1)) return;
  useBackpackScan.setState({
    sections: BACKPACK_SECTIONS.filter((key) => (key === section ? !sections.includes(key) : sections.includes(key))),
  });
}

const scan = createScanRun({
  instanceId: 'obsyc-bag-scan',
  taskName: 'bag_scan',
  entry: 'Obsyc_BagScanNext',
  texts: 'bag',
  store: useBackpackScan,
  report: 'bag-scan',
  more: ({ marked: count }) => (count ? i18n.t('bag.collected', { count }) : undefined),
});

export const stopBackpackScan = scan.stop;
/** 页面打开时：扫描还没完，就接着显示 */
export const resumeBackpackScan = scan.resume;
export const startBackpackScan = (): Promise<void> => scan.start({ tabs: useBackpackScan.getState().sections });
