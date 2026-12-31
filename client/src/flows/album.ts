/**
 * 「同步万象收藏」：在游戏里读出收集了哪些，给那个账号的几本图鉴和料理记录补上，再问要不要取消游戏里没有的。几本图鉴和料理记录都是按账号存的，
 * 所以没认准是谁的图鉴时一样也不存，先问玩家要不要存到某个账号；他说了以后也只补充，不问要不要取消。
 *
 * 名字要对照图鉴的资料才知道是哪样东西，所以这一步由页面做。扫描完时页面已经关了，读到的还留着：玩家点「重放上次结果」时才补上、才问，
 * 不自己弹出来。
 */
import { create } from 'zustand';
import { accountName } from '@/records/account';
import {
  ALBUM_SECTIONS, albumRights, CREATURE_TABS, formatAlbumSyncMessage, livingSectionOf, loadLivingNames, readNothing, resolveAlbumItemId, suggestionsIn,
  type AlbumOwner, type AlbumResults, type AlbumSectionKey, type AlbumStale, type AlbumSuggestion, type AlbumSyncPlan, type AlbumTab, type CreatureTab,
} from '@/records/album';
import { keepMarks, recallChoices, rememberChoices } from '@/records/album/store';
import { createReportRun, linesOf, reportReader, type TaskReport } from '@/runs';
import i18n from '@/i18n';
import { loggers } from '@/utils/logger';
import { notifyToast } from '@/utils/notifyToast';
import { nameList } from '@/utils/uiText';
import { commitAlbumSync, planAlbumSync, readCreatureCounts, unmarkStale } from './albumMarks';

/** Mark what was read. Say so when that is not the account in use, or when the player was asked and has named it (`answer`) */
async function commitAndSay(account: string, plan: AlbumSyncPlan, answer: string | null): Promise<{ message: string; notices: string[] }> {
  const { marks, message } = await commitAlbumSync(account, plan);
  if (answer !== null) return { message, notices: [i18n.t('album.accountSaved', { account: accountName(answer) })] };
  return { message, notices: marks.inUse ? [] : [i18n.t('album.otherAccount')] };
}

/** The same if it may be saved at once (`albumRights`). Else the player is asked first, when there is something to mark at all */
async function commitOrAsk(account: string, plan: AlbumSyncPlan, report: AlbumSyncReport, answer: string | null): Promise<{ message: string; notices: string[]; pendingAccount: PendingAccount | null }> {
  if (albumRights(report, answer).savesTo !== null) return { ...await commitAndSay(account, plan, answer), pendingAccount: null };
  if (plan.changes.length) return { message: i18n.t('album.accountToast'), notices: [], pendingAccount: { account, report } };
  return { message: formatAlbumSyncMessage(plan), notices: [], pendingAccount: null };
}

/** 正在写入：期间不接受新的确认、扫描或选项修改 */
function albumLocked(): boolean {
  const { busy, saving } = useAlbum.getState();
  return busy || saving;
}

export type AlbumSyncReport = TaskReport & AlbumOwner & {
  session?: string;
  sections?: AlbumSectionKey[];
  lines: string[];
  results: AlbumResults | null;
  skipped?: Partial<Record<AlbumTab, number>>;
};

export interface AlbumReview {
  report: AlbumSyncReport;
  rows: AlbumSuggestion[];
  sourceResults?: AlbumResults;
  /** 说不准这次扫描是谁的，问过玩家，他说存给这个账号：后来挑的名字也存给它，不再问 */
  answer?: string | null;
}

/** 说不准是谁的图鉴，读到的还没有存；`account` 是问玩家要不要存给的那个 */
interface PendingAccount {
  account: string;
  report: AlbumSyncReport;
}

/** What the player chooses for it. The case of this task has to choose something for each (`client/tests/cases/tasks`) */
export interface AlbumChoices {
  speed: number;
  sections: AlbumSectionKey[];
  creatureTabs: CreatureTab[];
  skipUnchanged: boolean;
}

type AlbumState = AlbumChoices & {
  busy: boolean;
  retrying: boolean;
  stopping: boolean;
  lines: string[];
  lastPlan: AlbumSyncPlan | null;
  pendingAccount: PendingAccount | null;
  /** 游戏里没有收集、等着确认取消的标记，都属于 `account` */
  pendingStale: { stale: AlbumStale[]; account: string } | null;
  review: AlbumReview | null;
  /** 正在取消标记，保存纠错框里的选择，或者存进玩家说的那个账号 */
  saving: boolean;
};

export const useAlbum = create<AlbumState>(() => ({
  busy: false,
  retrying: false,
  stopping: false,
  speed: 1,
  sections: ['creature', 'plant', 'dishes'],
  creatureTabs: [...CREATURE_TABS],
  skipUnchanged: false,
  lines: [],
  lastPlan: null,
  pendingAccount: null,
  pendingStale: null,
  review: null,
  saving: false,
}));

// 智能体的报告里这一句是中文，界面是别的语言时换成译文
const OPEN_ALBUM_HOME_LINE = '请在游戏中打开万象收藏首页，保持默认分组。';
const readReport = reportReader<AlbumSyncReport>('album-sync');
const readAlbumReport = async (session: string): Promise<AlbumSyncReport | null> => {
  const report = await readReport(session);
  return report && { ...report, lines: linesOf(report).map((line) => (line === OPEN_ALBUM_HOME_LINE ? i18n.t('album.openHome') : line)) };
};

/** 读扫描的最终结果，并准备好核对名字要用的物品表 */
async function readFinalReport(session: string): Promise<AlbumSyncReport | null> {
  const report = await readAlbumReport(session);
  await loadLivingNames(report?.results);
  return report;
}

/** 从家具或服饰页打开同步前选的分类；回到别的页面再打开时恢复 */
let sectionsBeforePreset: AlbumSectionKey[] | null = null;

/** 打开同步窗口时调用：家具页、服饰页（`section`）只选自己，其他页面用平时的选择 */
export function presetAlbumSections(section?: AlbumSectionKey): void {
  const { sections, pendingAccount, pendingStale } = useAlbum.getState();
  if (albumLocked() || pendingAccount || pendingStale) return;
  if (section) {
    sectionsBeforePreset ??= sections;
    useAlbum.setState({ sections: [section] });
  } else if (sectionsBeforePreset) {
    useAlbum.setState({ sections: sectionsBeforePreset });
    sectionsBeforePreset = null;
  }
}

export function toggleAlbumSection(section: AlbumSectionKey): void {
  const { sections } = useAlbum.getState();
  if (albumLocked()) return;
  const exists = sections.includes(section);
  if (exists && sections.length <= 1) return;
  const next = exists ? sections.filter((item) => item !== section) : [...sections, section];
  useAlbum.setState({ sections: next });
}

export function toggleCreatureTab(tab: CreatureTab): void {
  const { creatureTabs } = useAlbum.getState();
  if (albumLocked() || (creatureTabs.includes(tab) && creatureTabs.length === 1)) return;
  useAlbum.setState({
    creatureTabs: creatureTabs.includes(tab) ? creatureTabs.filter((key) => key !== tab) : [...creatureTabs, tab],
  });
}

// A failed task may have cached complete earlier tabs. Only present suggestions;
// do not commit a partially scanned batch.
function reviewFailedScan(report: AlbumSyncReport): void {
  if (report.status !== 'failed' || !report.results || !Object.keys(report.results).length) return;
  const rows = suggestionsIn(report.results);
  if (rows.length) useAlbum.setState({ review: { report, rows, sourceResults: report.results } });
}

/** 补上读到的，再问开始扫描以前就标着、游戏里却没有的要不要取消。刚扫描完和重放以前的结果都一样 */
async function applyReport(report: AlbumSyncReport, { sourceResults, answer = null }: Pick<AlbumReview, 'sourceResults' | 'answer'> = {}): Promise<void> {
  if (!report.results) throw new Error(i18n.t('album.noCache'));
  const originalResults = sourceResults ?? report.results;
  const reportLines = linesOf(report);
  if (
    !Object.keys(report.results).length &&
    report.status === 'succeeded' &&
    Object.keys(report.skipped ?? {}).length
  ) {
    const message = i18n.t('album.skippedAll');
    useAlbum.setState({ lines: [...reportLines, message], lastPlan: null });
    notifyToast('success', message);
    return;
  }
  let { account, plan } = await planAlbumSync(report.results, report, answer);
  if (report.status === 'succeeded' && plan.totalUnmatched) {
    const hits = recallChoices(report.results, plan.summaries.flatMap((s) => s.suggestions));
    if (hits.length) {
      const results = { ...report.results };
      for (const { tab, index, label } of hits) {
        const source = results[tab]!;
        const names = [...source.names];
        names[index] = label;
        results[tab] = { ...source, names };
      }
      ({ account, plan } = await planAlbumSync(results, report, answer));
      const message = i18n.t('album.recalled', { count: hits.length });
      report = { ...report, results, lines: [...reportLines, message] };
    }
  }
  await applyAlbumPlan(account, plan, report, answer);
  const rows = plan.summaries.flatMap((summary) => summary.suggestions);
  useAlbum.setState({ review: rows.length ? { report, rows, sourceResults: originalResults, answer } : null });
}

export async function applyAlbumChoices(
  review: AlbumReview,
  choices: ReadonlyMap<number, string>,
  remember = false,
): Promise<void> {
  const stale = () => {
    const state = useAlbum.getState();
    return state.busy || state.review !== review;
  };
  const { saving, pendingAccount: unanswered } = useAlbum.getState();
  if (stale() || saving || unanswered || !choices.size) return;
  // Copy only edited tabs. Never alter the cached scan.
  const results = { ...review.report.results };
  const selected: AlbumResults = {};
  const used = new Set<string>();
  for (const [rowIndex, label] of choices) {
    const row = review.rows[rowIndex];
    if (!row?.candidates.includes(label)) return;
    const canonical = resolveAlbumItemId(row.tab, label);
    const key = `${row.tab}:${canonical ?? label}`;
    if (used.has(key)) return;
    used.add(key);
    const tab = results[row.tab];
    if (!tab || tab.names[row.index] !== row.raw) return;
    if (review.report.status === 'failed') {
      const picked = selected[row.tab] ??= { count: 0, names: [], picked: true };
      picked.names.push(label);
      picked.count++;
      continue;
    }
    const names = [...tab.names];
    names[row.index] = label;
    results[row.tab] = { ...tab, names };
  }
  const { answer = null } = review;
  useAlbum.setState({ saving: true });
  try {
    if (review.report.status === 'failed') {
      const { account, plan } = await planAlbumSync(selected, review.report, answer);
      if (stale()) return;
      const { message, notices, pendingAccount } = await commitOrAsk(account, plan, { ...review.report, results: selected }, answer);
      const rows = review.rows
        .filter((_, index) => !choices.has(index))
        .map((row) => ({
          ...row,
          candidates: row.candidates.filter((candidate) => {
            const canonical = resolveAlbumItemId(row.tab, candidate);
            return !used.has(`${row.tab}:${canonical ?? candidate}`);
          }),
        }))
        .filter((row) => row.candidates.length > 0);
      useAlbum.setState((current) => ({
        lines: [...current.lines, message, ...notices],
        pendingAccount,
        review: rows.length ? { ...review, rows } : null,
      }));
      notifyToast(pendingAccount ? 'warning' : 'success', message);
      return;
    }
    const originalResults = review.sourceResults ?? review.report.results;
    // 接着现在的日志写：里面可能有刚取消了哪些标记
    const { lines } = useAlbum.getState();
    await applyReport({ ...review.report, results, lines }, { sourceResults: originalResults ?? undefined, answer });
    if (remember && review.report.status === 'succeeded' && originalResults) rememberChoices(originalResults, review.rows, choices);
    if (useAlbum.getState().review === review) useAlbum.setState({ review: null });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useAlbum.setState((current) => ({ lines: [...current.lines, message] }));
    notifyToast('error', message);
  } finally {
    useAlbum.setState({ saving: false });
  }
}

export const staleCount = (stale: readonly AlbumStale[]) => stale.reduce((sum, { ids }) => sum + ids.length, 0);

export const staleNames = (stale: readonly AlbumStale[]) =>
  nameList(stale.flatMap(({ names }) => names));

const pageName = (tabs: readonly AlbumTab[]) => i18n.t(tabs.length === 1 ? `album.${tabs[0]}`
  : livingSectionOf(tabs[0]) === 'furniture' ? 'album.sectionFurniture' : 'album.sectionClothing');

/** 保存要补上的，再问要不要取消游戏里没有的标记。说不准是谁的就先问存给哪个账号，那时没有该取消的 */
export async function applyAlbumPlan(account: string, plan: AlbumSyncPlan, report: AlbumSyncReport, answer: string | null = null): Promise<void> {
  const { message, notices, pendingAccount } = await commitOrAsk(account, plan, report, answer);
  const { stale, uncovered } = plan;
  notices.push(...uncovered.map(({ tabs, total, known }) => i18n.t('album.staleUncovered', { page: pageName(tabs), total, known })));
  if (stale.length) notices.push(i18n.t('album.staleToast', { count: staleCount(stale) }));
  useAlbum.setState({
    lines: [...linesOf(report), message, ...notices], lastPlan: plan, pendingAccount, pendingStale: stale.length ? { stale, account } : null,
  });
  if (stale.length) notifyToast('warning', notices[notices.length - 1]);
  else notifyToast(pendingAccount || readNothing(plan) ? 'warning' : 'success', message);
}

/** 玩家说存给问的那个账号：不管客户端现在是哪个，照它现在的标记再算一遍。没存下时还留着，可以再点一次 */
export async function confirmAccount(): Promise<void> {
  const { pendingAccount } = useAlbum.getState();
  if (!pendingAccount || albumLocked()) return;
  const { account, report } = pendingAccount;
  useAlbum.setState({ saving: true });
  try {
    await sync.keepFor(account, async () => {
      const { plan } = await planAlbumSync(report.results!, report, account);
      const { message, notices } = await commitAndSay(account, plan, account);
      useAlbum.setState(({ lines, review }) => ({
        lines: [...lines, message, ...notices], pendingAccount: null, review: review && { ...review, answer: account },
      }));
      notifyToast('success', notices[0]);
    });
  } catch (error) {
    const line = error instanceof Error ? error.message : String(error);
    useAlbum.setState(({ lines }) => ({ lines: [...lines, line] }));
    notifyToast('error', line);
  } finally {
    useAlbum.setState({ saving: false });
  }
}

/** 这次读到的一样也不存，没认准的名字也不用再核对 */
export function declineAccount(): void {
  const { pendingAccount, saving } = useAlbum.getState();
  if (!pendingAccount || saving) return;
  useAlbum.setState(({ lines }) => ({ lines: [...lines, i18n.t('album.accountSkipped')], pendingAccount: null, review: null }));
}

/** 取消那些游戏里没有收集的标记 */
export async function confirmStale(): Promise<void> {
  const { pendingStale } = useAlbum.getState();
  if (!pendingStale || albumLocked()) return;
  useAlbum.setState({ saving: true });
  let line: string;
  try {
    await unmarkStale(pendingStale.account, pendingStale.stale);
    const message = i18n.t('album.staleDone', { count: staleCount(pendingStale.stale) });
    // 点错了可以照着标回来
    line = `${message}\n${staleNames(pendingStale.stale)}`;
    loggers.app.info(`${i18n.t('album.task')}：${line}`);
    notifyToast('success', message);
  } catch (error) {
    line = error instanceof Error ? error.message : String(error);
    notifyToast('error', line);
  }
  useAlbum.setState((state) => ({ lines: [...state.lines, line], pendingStale: null, saving: false }));
}

export function keepStale(): void {
  const { pendingStale, saving } = useAlbum.getState();
  if (!pendingStale || saving) return;
  keepMarks(pendingStale.stale, pendingStale.account);
  useAlbum.setState((state) => ({ lines: [...state.lines, i18n.t('album.staleKept')], pendingStale: null }));
}

export async function retryAlbum(): Promise<void> {
  if (albumLocked()) return;
  useAlbum.setState({ busy: true, retrying: true, pendingAccount: null, pendingStale: null, review: null, lastPlan: null });
  try {
    await sync.again(async (report) => {
      if (!report?.results) throw new Error(i18n.t('album.noCache'));
      if (report.status === 'running') {
        const reportLines = linesOf(report);
        if (reportLines.length) useAlbum.setState({ lines: reportLines });
        throw new Error(i18n.t('album.failed'));
      }
      await applyReport(report);
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useAlbum.setState((state) => ({ lines: [...state.lines, message] }));
    notifyToast('error', message);
  } finally {
    useAlbum.setState({ busy: false, retrying: false });
  }
}

const sync = createReportRun<AlbumSyncReport>({
  instanceId: 'obsyc-album-sync',
  taskName: 'album_sync',
  entry: 'Obsyc_AlbumScanNext',
  texts: 'album',
  store: useAlbum,
  read: readAlbumReport,
  readLast: readFinalReport,
  lastKey: 'obsyc-album-session-v1',
  foundFor: (report) => {
    const { savesTo: account } = albumRights(report);
    return account === null ? null : { account };
  },
});

export const stopAlbum = sync.stop;

export async function startAlbum(): Promise<void> {
  if (albumLocked()) return;
  const { speed, sections, creatureTabs, skipUnchanged } = useAlbum.getState();
  if (!sections.length || (sections.includes('creature') && !creatureTabs.length)) return;
  const tabs = ALBUM_SECTIONS.filter(({ key }) => sections.includes(key))
    .flatMap<AlbumTab>(({ key, tabs: all }) => (key === 'creature' ? creatureTabs : all));
  const known = sections.includes('creature') && skipUnchanged ? readCreatureCounts() : null;
  useAlbum.setState({ review: null, lastPlan: null, pendingAccount: null, pendingStale: null });
  await sync.start({
    params: { speed, tabs, ...(known && { known_counts: known }) },
    succeeded: async (report) => {
      if (!report.results) throw new Error(i18n.t('album.failed'));
      await applyReport(report);
    },
    failed: async (report) => reviewFailedScan(report),
  });
}
