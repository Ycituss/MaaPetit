import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { setLanguage } from '@/i18n';
import { RECIPES } from '@/catalog/recipes';

const mocks = vi.hoisted(() => ({
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
  toastWarning: vi.fn(),
  isTauri: vi.fn(() => false),
  apiGet: vi.fn(),
  invoke: vi.fn(),
  focusWindow: vi.fn(async () => {}),
  reserveDailyWindow: vi.fn(async () => vi.fn()),
  dailyWindowReserved: vi.fn(() => false),
  syncDisplayProfile: vi.fn(async () => 'Windowed16x9'),
  stopInstanceTasks: vi.fn(async () => true),
  startGlobalCallbackListener: vi.fn(async () => {}),
  waitForCtrlResult: vi.fn(async () => 'succeeded'),
  waitForResResult: vi.fn(async () => 'succeeded'),
  waitForTaskResult: vi.fn(),
  connectPreferredController: vi.fn(async () => ({
    config: { type: 'Win32' },
    deviceName: 'GameWindow',
    targetType: 'win32',
  })),
  resolvePreferredController: vi.fn(() => ({ name: 'Win32', type: 'Win32' })),
  requiresUnlockedWorkstation: vi.fn(() => false),
  computeResourcePaths: vi.fn(() => ['resource']),
  generateTaskPipelineOverride: vi.fn(() => '[]'),
  buildPiEnvVars: vi.fn(() => ({})),
  obsycService: {
    isWorkstationLocked: vi.fn(async () => false),
    getAllStates: vi.fn(async () => ({ instances: {} })),
    init: vi.fn(async () => {}),
    createInstance: vi.fn(async () => {}),
    beginManual: vi.fn(async () => 'run-album-42'),
    keepPreparationAlive: vi.fn(() => vi.fn()),
    connectController: vi.fn(async () => 101),
    loadResource: vi.fn(async () => [201]),
    startTasks: vi.fn(async () => [301]),
    destroyInstance: vi.fn(async () => {}),
  },
  appState: {
    instances: [],
    activeInstanceId: null,
    selectedController: {},
    projectInterface: {
      interface_version: 2,
      name: 'Obsyc',
      controller: [{ name: 'Win32', type: 'Win32' }],
      resource: [{ name: 'Base', path: ['resource'] }],
      task: [],
      agent: [],
    },
    hdrCaptureMode: 'auto',
    hdrBrightness: 100,
    obsycInitialized: true,
    basePath: '',
    language: 'zh-CN',
    obsycVersion: '5.0.0',
    interfaceTranslations: {},
    globalOptionValues: {},
    tcpCompatMode: false,
    registerCtrlIdName: vi.fn(),
    registerEntryTaskName: vi.fn(),
    registerTaskIdName: vi.fn(),
  },
}));

vi.mock('sonner', () => ({
  toast: {
    success: mocks.toastSuccess,
    error: mocks.toastError,
    warning: mocks.toastWarning,
  },
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mocks.invoke }));
vi.mock('@/utils/paths', () => ({ isTauri: mocks.isTauri }));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/windowUtils', () => ({ focusWindow: mocks.focusWindow }));
vi.mock('../src/services/explorationService', () => ({
  reserveDailyWindow: mocks.reserveDailyWindow,
  dailyWindowReserved: mocks.dailyWindowReserved,
}));
vi.mock('../src/services/displayProfileService', () => ({
  syncDisplayProfile: mocks.syncDisplayProfile,
}));
vi.mock('../src/services/taskStopService', () => ({
  stopInstanceTasks: mocks.stopInstanceTasks,
}));
vi.mock('../src/services/obsycService', () => ({
  obsycService: mocks.obsycService,
}));
vi.mock('@/stores/appStore', () => ({
  useAppStore: { getState: () => mocks.appState },
}));
vi.mock('@/services/callbackCache', () => ({
  startGlobalCallbackListener: mocks.startGlobalCallbackListener,
  waitForCtrlResult: mocks.waitForCtrlResult,
  waitForResResult: mocks.waitForResResult,
  waitForTaskResult: mocks.waitForTaskResult,
}));
vi.mock('@/services/controller', () => ({
  connectPreferredController: mocks.connectPreferredController,
  resolvePreferredController: mocks.resolvePreferredController,
  requiresUnlockedWorkstation: mocks.requiresUnlockedWorkstation,
}));
vi.mock('@/utils/resourcePath', () => ({
  computeResourcePaths: mocks.computeResourcePaths,
}));
vi.mock('@/tasks/pipelineOverride', () => ({
  generateTaskPipelineOverride: mocks.generateTaskPipelineOverride,
}));
vi.mock('@/utils/piEnv', () => ({
  buildPiEnvVars: mocks.buildPiEnvVars,
}));
vi.mock('@/utils/hostClient', async (original) => (await import('./stubs/marksHost')).withMarks(await original<object>()));
vi.mock('@/records/cooking/dishMarksStore', async () => (await import('./stubs/dishMarks')).dishMarksStore);

import {
  applyAlbumChoices,
  applyAlbumPlan,
  confirmAccount,
  confirmStale,
  keepStale,
  presetAlbumSections,
  retryAlbum,
  startAlbum,
  stopAlbum,
  toggleAlbumSection,
  toggleCreatureTab,
  useAlbum,
} from '@/flows/album';
import { clearCorrections, correctionCount, recallChoices } from '@/records/album/albumCorrectionsStore';
import { CLOTHING_TABS, FURNITURE_TABS } from '@/records/album/albumSync';
import { planAlbumSync, readCreatureCounts } from '@/flows/albumMarks';
import { furnitureCatalog } from '@/catalog/furnitureCatalog';
import { creatureHandbook, creatures } from '@/catalog/handbookCreatures';
import { readMarks } from '@/records/marks/handbookMarksStore';
import { dishes } from './stubs/dishMarks';
import { freshMarks, readMarked } from './stubs/marks';
import { marksHost } from './stubs/marksHost';

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  get length() { return this.store.size; }
  clear() { this.store.clear(); }
  getItem(key: string) { return this.store.get(key) ?? null; }
  key(index: number) { return [...this.store.keys()][index] ?? null; }
  removeItem(key: string) { this.store.delete(key); }
  setItem(key: string, value: string) { this.store.set(key, String(value)); }
}

const sampleDishes = RECIPES.slice(0, 2);
const [ME, OTHER] = ['CN:500000001', 'CN:500000002'];
/** The agent's word whose album it read, and that everything was marked before that */
const MINE = { account: ME, account_certain: true, started_at: '2026-12-01T00:00:00Z' };
/** What is marked in a handbook, in the order of the list */
const marked = (handbook: string) => marksHost.marked(handbook, ME).sort();
/** A page read to its end. The total is as large as any list of the handbook. */
const page = (...names: string[]) => ({ count: names.length, total: 2000, names, whole: true });

describe('album sync lifecycle', () => {
  let storage: MemoryStorage;

  beforeEach(() => {
    setLanguage('zh-CN');
    vi.clearAllMocks();
    storage = new MemoryStorage();
    vi.stubGlobal('localStorage', storage);
    freshMarks();
    dishes.reset();
    vi.stubGlobal('window', {
      setInterval: vi.fn(() => 1),
      clearInterval: vi.fn(),
      dispatchEvent: vi.fn(),
    });
    useAlbum.setState({
      busy: false,
      retrying: false,
      stopping: false,
      speed: 1,
      sections: ['dishes'],
      creatureTabs: ['fish', 'land', 'star'],
      skipUnchanged: false,
      lines: [],
      lastPlan: null,
      pendingAccount: null,
      pendingStale: null,
      review: null,
      saving: false,
    });
    mocks.appState.globalOptionValues = {};
    mocks.appState.obsycVersion = '5.0.0';
    mocks.stopInstanceTasks.mockResolvedValue(true);
    mocks.isTauri.mockReturnValue(false);
  });

  afterEach(() => {
    setLanguage('en-US');
    vi.unstubAllGlobals();
  });

  function sentParams() {
    const [, tasks] = mocks.obsycService.startTasks.mock.calls[0] as unknown as [string, { pipeline_override: string }[]];
    const overrides = JSON.parse(tasks[0].pipeline_override);
    return overrides[overrides.length - 1].Obsyc_AlbumScanNext.custom_action_param;
  }

  it('counts what is marked by tab and handles a fully skipped scan without writing', async () => {
    const insect = creatures.find((item) => item.kind === 'insect')!;
    await readMarked(['creature', [insect.id, 'unknown']]);
    useAlbum.setState({ sections: ['creature'], skipUnchanged: true });
    toggleCreatureTab('fish');
    toggleCreatureTab('star');
    toggleCreatureTab('land'); // Cannot deselect the last tab.
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: {}, skipped: { land: 1 } });
    await startAlbum();
    expect(sentParams().tabs).toEqual(['land']);
    expect(sentParams().known_counts).toEqual(readCreatureCounts());
    expect(readCreatureCounts()).toMatchObject({ fish: { owned: 0 }, land: { owned: 1 }, star: { owned: 0 } });
    expect(marksHost.asked).toEqual([]);
    expect(useAlbum.getState().lastPlan).toBeNull();
    expect(mocks.toastError).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledOnce());
  });

  it('leaves unselected tabs alone on a partial scan and its replay with mixed-script OCR', async () => {
    const insect = creatures.find((item) => item.kind === 'insect')!;
    const fish = creatures.find((item) => item.names['zh-CN'] === '银鲳')!;
    marksHost.mark('creature', [insect.id]);
    useAlbum.setState({ sections: ['creature'], creatureTabs: ['fish'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: { fish: page('银鯧') } });

    for (const run of [startAlbum, retryAlbum]) {
      await run();
      expect(marked('creature')).toEqual([insect.id, fish.id].sort());
      expect(useAlbum.getState().pendingStale).toBeNull();
    }
    expect(sentParams()).toMatchObject({ tabs: ['fish'] });
    expect(sentParams().known_counts).toBeUndefined();
    expect(useAlbum.getState().lastPlan?.totalAdded).toBe(0);
  });

  it('never presents a report that is still running as success', async () => {
    useAlbum.setState({ sections: ['creature'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'running', lines: ['OCR in progress'], results: {} });
    await startAlbum();
    expect(useAlbum.getState().lines).toHaveLength(2);
    expect(mocks.toastError).toHaveBeenCalledOnce();
  });

  it('is the last one to be shown again only once it has started', async () => {
    const LAST = 'obsyc-album-session-v1';
    storage.setItem(LAST, 'e'.repeat(32));
    mocks.obsycService.startTasks.mockRejectedValueOnce(new Error('no agent'));
    await startAlbum();
    expect(storage.getItem(LAST)).toBe('e'.repeat(32));
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue(null);
    await startAlbum();
    expect(storage.getItem(LAST)).toMatch(/^(?!e+$)[a-f0-9]{32}$/);
  });

  it('sends every tab of the chosen sections', async () => {
    mocks.waitForTaskResult.mockResolvedValue('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: { crop: { count: 0, names: [] } } });
    useAlbum.setState({ sections: ['clothing', 'plant', 'creature'], creatureTabs: ['star', 'fish'] });
    await startAlbum();
    expect(sentParams().tabs).toEqual(['star', 'fish', 'crop', 'flower', ...CLOTHING_TABS]);
    mocks.obsycService.startTasks.mockClear();
    useAlbum.setState({ sections: ['furniture'] });
    await startAlbum();
    expect(sentParams().tabs).toEqual(FURNITURE_TABS);
  });

  it('saves furniture from a scan and from its replay', async () => {
    const [first, second] = furnitureCatalog.items;
    marksHost.mark('furniture', [second.id]);
    useAlbum.setState({ sections: ['furniture'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: { 'furniture-other': { count: 1, names: [first.name] } } });
    for (const run of [startAlbum, retryAlbum]) {
      await run();
      expect(marked('furniture')).toEqual([String(second.id), String(first.id)].sort());
    }
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('asks about the marks the game does not have, once a correction completes the section', async () => {
    const id = (name: string) => String(furnitureCatalog.items.find((item) => item.name === name)!.id);
    const ids = (...names: string[]) => names.map(id).sort();
    marksHost.mark('furniture', ids('灿烂月亮椅', '布艺小方凳'));
    useAlbum.setState({ sections: ['furniture'] });
    mocks.waitForTaskResult.mockResolvedValue('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: {
      ...Object.fromEntries(FURNITURE_TABS.map((tab) => [tab, page()])),
      'furniture-living': page('布艺小方凳'),
      'furniture-other': page('新生活甲色矮柜'),
    } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect([...review.rows[0].candidates].sort()).toEqual(['新生活浅色矮柜', '新生活深色矮柜'].sort());
    expect(useAlbum.getState().pendingStale).toBeNull();

    await applyAlbumChoices(review, new Map([[0, '新生活深色矮柜']]));
    expect(marked('furniture')).toEqual(ids('灿烂月亮椅', '布艺小方凳', '新生活深色矮柜'));
    expect(useAlbum.getState().pendingStale?.stale).toMatchObject([{ names: ['灿烂月亮椅'] }]);
    keepStale();
    expect(useAlbum.getState()).toMatchObject({ review: null, pendingStale: null });
    expect(marked('furniture')).toHaveLength(3);

    // He is not asked again, neither for a replay
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '新生活深色矮柜']]));
    expect(useAlbum.getState().pendingStale).toBeNull();

    // As if it had not been answered: a replay asks as well, but not about what was collected since that scan
    storage.removeItem('obsyc-album-kept-v1');
    marksHost.also('furniture', ids('向日葵茶几'), { since: '2026-12-02T00:00:00Z' });
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '新生活深色矮柜']]));
    expect(useAlbum.getState().pendingStale?.stale).toMatchObject([{ names: ['灿烂月亮椅'] }]);
    await confirmStale();
    expect(marked('furniture')).toEqual(ids('向日葵茶几', '布艺小方凳', '新生活深色矮柜'));
    expect(useAlbum.getState()).toMatchObject({ pendingStale: null, saving: false });
  });

  it('selects only its own section on a living page and the earlier choice elsewhere', () => {
    useAlbum.setState({ sections: ['plant', 'dishes'] });
    presetAlbumSections('furniture');
    expect(useAlbum.getState().sections).toEqual(['furniture']);
    presetAlbumSections('clothing');
    expect(useAlbum.getState().sections).toEqual(['clothing']);
    presetAlbumSections();
    expect(useAlbum.getState().sections).toEqual(['plant', 'dishes']);
    presetAlbumSections();
    const pendingAccount = { account: ME, report: { lines: [], results: null } };
    for (const [held, free] of [[{ busy: true }, { busy: false }], [{ pendingAccount }, { pendingAccount: null }]]) {
      useAlbum.setState(held);
      presetAlbumSections('furniture');
      expect(useAlbum.getState().sections).toEqual(['plant', 'dishes']);
      useAlbum.setState(free);
    }
  });

  it('merges changed tabs only when another tab is skipped', async () => {
    const fish = creatures.find((item) => item.kind === 'fish')!;
    const shore = creatures.find((item) => item.kind === 'shore')!;
    marksHost.mark('creature', [fish.id]);
    useAlbum.setState({ sections: ['creature'], skipUnchanged: true, creatureTabs: ['fish', 'star'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, skipped: { fish: 1 },
      results: { star: { count: 1, names: [shore.names['zh-CN']] } } });
    await startAlbum();
    expect(useAlbum.getState().lastPlan?.completedTabs).toEqual(['star']);
    expect(marked('creature')).toEqual([fish.id, shore.id].sort());
  });

  it('reviews only scanned tabs and discards stale choices when the next scan skips all tabs', async () => {
    const fish = creatures.find((item) => item.kind === 'fish')!;
    await readMarked(['creature', [fish.id]]);
    useAlbum.setState({ sections: ['creature'], creatureTabs: ['fish', 'star'], skipUnchanged: true });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded').mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, skipped: { fish: 1 }, results: { star: page('n海胆', '绿海胆') } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect(review.rows).toMatchObject([{ tab: 'star', candidates: ['海胆'] }]);
    await applyAlbumChoices(review, new Map([[0, '海胆']]), true);
    expect(readCreatureCounts()).toMatchObject({ fish: { owned: 1 }, star: { owned: 2 } });
    expect(correctionCount()).toBe(1);
    await retryAlbum();
    expect(useAlbum.getState().lastPlan?.totalUnmatched).toBe(0);
    expect(useAlbum.getState().lastPlan?.totalAdded).toBe(0);

    clearCorrections();
    await retryAlbum();
    const stale = useAlbum.getState().review!;
    expect(stale.rows).toHaveLength(1);
    const before = marked('creature');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: {}, skipped: { fish: 1, star: 2 } });
    await startAlbum();
    expect(useAlbum.getState().review).toBeNull();
    expect(useAlbum.getState().lastPlan).toBeNull();
    await applyAlbumChoices(stale, new Map([[0, '海胆']]), true);
    expect(correctionCount()).toBe(0);
    expect(marked('creature')).toEqual(before);
  });

  it('propagates beginManual runId, syncs display profile, and collects run cleanly on success (including Web UI)', async () => {
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({
      status: 'succeeded',
      lines: ['扫描完成'],
      ...MINE,
      results: { dishes: { count: 1, names: [sampleDishes[0].name] } },
    });

    await startAlbum();

    expect(mocks.obsycService.beginManual).toHaveBeenCalledWith('obsyc-album-sync');
    expect(mocks.obsycService.connectController).toHaveBeenCalledWith(
      'obsyc-album-sync',
      { type: 'Win32' },
      'run-album-42',
    );
    expect(mocks.syncDisplayProfile).toHaveBeenCalledWith('obsyc-album-sync');
    expect(mocks.obsycService.loadResource).toHaveBeenCalledWith(
      'obsyc-album-sync',
      ['resource'],
      'run-album-42',
    );
    expect(mocks.obsycService.startTasks).toHaveBeenCalledWith(
      'obsyc-album-sync',
      expect.any(Array),
      expect.any(Array),
      '',
      false,
      {},
      { name: 'Win32', type: 'Win32' },
      undefined,
      'run-album-42',
    );
    expect(mocks.appState.registerTaskIdName).toHaveBeenCalledWith(301, expect.any(String));
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'obsyc-album-sync',
      'run-album-42',
      'collect',
    );
    expect(mocks.obsycService.destroyInstance).toHaveBeenCalledWith('obsyc-album-sync');
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(dishes.marked(ME)).toEqual([sampleDishes[0].id]);
  });

  it('saves every tab as far as it was read, and asks only about those read whole', async () => {
    marksHost.mark('creature', ['41024']);
    dishes.mark(ME, [sampleDishes[0].id]);
    const results = {
      fish: page('银鯧', '赤紅'), // the second one is a guess
      star: { ...page('普通黃道蟹'), count: 2 },
      flower: page('錯雏菊'),
      dishes: page('海鮮大铺面'),
    };
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['扫描完成'], ...MINE, results });
    await startAlbum();
    expect(marked('creature')).toHaveLength(4);
    expect(dishes.marked(ME)).toEqual([sampleDishes[0].id, '海鲜大铺面']);
    const { lines, lastPlan, pendingStale } = useAlbum.getState();
    expect(lastPlan?.totalUnmatched).toBe(1);
    expect(pendingStale?.stale).toMatchObject([{ group: 'cuisine', ids: [sampleDishes[0].id] }]);
    expect(lines[0]).toBe('扫描完成');
    expect(lines[lines.length - 1]).toContain('有 1 种在游戏里没有收集');
  });

  it('rechecks choices in stages, keeps the cache unchanged and asks before unmarking', async () => {
    marksHost.mark('flower', ['daisy:white']);
    const results = { star: page('n海胆'), flower: page('錯雏菊') };
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await startAlbum();
    const first = useAlbum.getState().review!;
    expect(first.rows[0].candidates).toContain('海胆');
    expect(first.rows[1].candidates).toContain('黄雏菊');
    await applyAlbumChoices(first, new Map([[0, '黄雏菊']]));
    expect(useAlbum.getState().review).toBe(first);
    await applyAlbumChoices(first, new Map([[0, '海胆']]));
    expect(marked('creature')).toHaveLength(1);
    const second = useAlbum.getState().review!;
    expect(second.rows.map((row) => row.raw)).toEqual(['錯雏菊']);
    await applyAlbumChoices(second, new Map([[0, '黄雏菊']]));
    expect(marked('flower')).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().review).toBeNull();
    await confirmStale();
    expect(marked('flower')).toEqual(['daisy:yellow']);
    expect(results.star.names).toEqual(['n海胆']);
    expect(results.flower.names).toEqual(['錯雏菊']);
  });

  it('only adds selected names, rejecting duplicate or stale choices and unrelated guesses', async () => {
    marksHost.mark('flower', []);
    storage.setItem('obsyc-album-session-v1', 'b'.repeat(32));
    const results = { flower: { count: 4, names: ['白雏菊', '錯雏菊', '某雏菊', '无相关候选XYZ'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await retryAlbum();
    const first = useAlbum.getState().review!;
    expect(first.rows).toHaveLength(2);
    expect(first.rows[0].candidates).not.toContain('白雏菊');
    expect(first.rows[0].candidates.length).toBeLessThanOrEqual(6);
    await applyAlbumChoices(first, new Map([[0, '黄雏菊'], [1, '黄雏菊']]));
    expect(marked('flower')).toEqual(['daisy:white']);
    await applyAlbumChoices(first, new Map([[1, '黄雏菊']]));
    expect(marked('flower')).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().lastPlan?.totalUnmatched).toBe(2);
    mocks.apiGet.mockResolvedValue(null);
    await retryAlbum();
    expect(useAlbum.getState().review).toBeNull();
    await applyAlbumChoices(first, new Map([[0, '红雏菊']]));
    expect(marked('flower')).toEqual(['daisy:white', 'daisy:yellow']);
  });

  it.each([
    ['vi-VN', 'Mở trang chính Bộ Sưu Tập trong game và giữ nhóm mặc định.'],
    ['en-US', 'Open the Omnidex home page in the game and keep the default grouping.'],
  ] as const)('localizes the Omnidex home-page failure in %s and keeps other log lines', async (language, message) => {
    setLanguage(language);
    const original = ['扫描中断', '请在游戏中打开万象收藏首页，保持默认分组。'];
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: original, results: null });
    await startAlbum();
    expect(useAlbum.getState().lines).toEqual(['扫描中断', message]);
    expect(mocks.toastError).toHaveBeenCalledWith(message);
    expect(original[1]).toBe('请在游戏中打开万象收藏首页，保持默认分组。');
  });

  it('offers cached names on task failure but only adds the choices, never replacing progress', async () => {
    marksHost.mark('flower', ['daisy:white']);
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: ['扫描中断'], ...MINE, results: {
      flower: { count: 2, names: ['青雏菊', '錯雏菊'] },
    } });
    await startAlbum();
    expect(useAlbum.getState().review?.rows[0].raw).toBe('錯雏菊');
    expect(marked('flower')).toEqual(['daisy:white']);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(0);
    expect(marked('flower')).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().pendingStale).toBeNull();
    expect(useAlbum.getState().review).toBeNull();
  });

  it('does not take names picked after a failed scan for the whole of the two creature tabs', async () => {
    marksHost.mark('creature', ['41024'], { whole: false }); // what a scan of the backpack saw
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: ['扫描中断'], ...MINE, results: {
      fish: { count: 9, names: ['银错'] }, star: { count: 9, names: ['n海胆'] },
    } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect(review.rows.map(({ tab }) => tab)).toEqual(['fish', 'star']);
    await applyAlbumChoices(review, new Map([[0, '银鲳'], [1, '海胆']]));
    expect(marked('creature')).toHaveLength(3);
    expect((await readMarks(ME)).whole(creatureHandbook, ['fish', 'shore'])).toBeNull();
  });

  it('remembers only opted-in successful choices', async () => {
    marksHost.mark('flower', []);
    storage.setItem('obsyc-album-session-v1', 'a'.repeat(32));
    const results = { flower: { count: 1, names: ['錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]));
    expect(correctionCount()).toBe(0);
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(1);
    marksHost.mark('flower', []);
    await retryAlbum();
    expect(useAlbum.getState().review).toBeNull();
    expect(marked('flower')).toEqual(['daisy:yellow']);
    expect(useAlbum.getState().lines.join(' ')).toContain('已应用 1 条');
    expect(results.flower.names).toEqual(['錯雏菊']);
    clearCorrections();
    await retryAlbum();
    expect(useAlbum.getState().review?.rows).toHaveLength(1);
    expect(marked('flower')).toEqual(['daisy:yellow']);
  });

  it('does not learn a selection when saving progress fails', async () => {
    marksHost.mark('flower', []);
    storage.setItem('obsyc-album-session-v1', 'a'.repeat(32));
    const results = { flower: { count: 1, names: ['錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await retryAlbum();
    const review = useAlbum.getState().review!;
    marksHost.unwritable = 'disk full';
    await applyAlbumChoices(review, new Map([[0, '黄雏菊']]), true);
    expect(useAlbum.getState().review).toBe(review);
    expect(correctionCount()).toBe(0);
    expect(marked('flower')).toEqual([]);
  });

  it('ignores malformed, stale, wrong-tab, ambiguous and colliding memories', () => {
    const key = 'obsyc-album-corrections-v1';
    const row = { tab: 'flower' as const, raw: '錯雏菊', index: 0, candidates: ['黄雏菊'] };
    const item = { tab: row.tab, raw: row.raw, label: '黄雏菊' };
    const results = { flower: { count: 2, names: [row.raw, '某雏菊'] } };
    for (const bad of ['{', '[null]', '{}', JSON.stringify([{ ...item, tab: 'fish' }]),
      JSON.stringify([{ ...item, label: '无效名称' }]), JSON.stringify([item, item])]) {
      storage.setItem(key, bad);
      expect(recallChoices(results, [row])).toEqual([]);
    }
    storage.setItem(key, JSON.stringify([item, { ...item, raw: '某雏菊' }]));
    expect(recallChoices(results, [row, { ...row, raw: '某雏菊', index: 1 }])).toEqual([]);
    expect(recallChoices({ flower: { count: 2, names: [row.raw, row.raw] } }, [row])).toEqual([]);
  });

  it('shows the log while it runs, starts once, and shows no progress that arrives after the end', async () => {
    let end!: (outcome: string) => void;
    let answer!: (report: unknown) => void;
    const running = { status: 'running', lines: ['开始扫描 菜肴'], results: {} };
    mocks.waitForTaskResult.mockReturnValueOnce(new Promise((resolve) => { end = resolve; }));
    const pending = startAlbum();
    await vi.waitFor(() => expect(window.setInterval).toHaveBeenCalledWith(expect.any(Function), 750));
    const poll = vi.mocked(window.setInterval).mock.calls[0][0] as () => void;
    mocks.apiGet.mockResolvedValueOnce(running);
    poll();
    await vi.waitFor(() => expect(useAlbum.getState().lines).toEqual(running.lines));
    await startAlbum();
    expect(mocks.obsycService.startTasks).toHaveBeenCalledOnce();

    mocks.apiGet.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
    poll();
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['扫描完成'], results: { dishes: { count: 1, names: [sampleDishes[0].name] } } });
    end('succeeded');
    await pending;
    const { lines } = useAlbum.getState();
    expect(lines[0]).toBe('扫描完成');
    answer(running);
    await new Promise((resolve) => setTimeout(resolve));
    expect(useAlbum.getState().lines).toEqual(lines);
  });

  it('ends a failed scan with the reason from its report, or a general one without a report', async () => {
    mocks.waitForTaskResult.mockResolvedValue('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: ['开始扫描 菜肴', '页面已切换，停止输入。'], results: null });
    await startAlbum();
    expect(useAlbum.getState()).toMatchObject({ busy: false, review: null, lines: ['开始扫描 菜肴', '页面已切换，停止输入。'] });
    expect(mocks.toastError).toHaveBeenLastCalledWith('页面已切换，停止输入。');
    mocks.apiGet.mockRejectedValue(new Error('offline'));
    await startAlbum();
    expect(useAlbum.getState().lines).toEqual([expect.stringContaining('连接游戏'), expect.stringContaining('图鉴同步未完成')]);
    expect(mocks.toastError).toHaveBeenLastCalledWith(expect.stringContaining('图鉴同步未完成'));
  });

  it('changes nothing when the task went through but its report does not say so, or has nothing', async () => {
    marksHost.mark('flower', []);
    mocks.waitForTaskResult.mockResolvedValue('succeeded');
    for (const report of [
      { status: 'running', lines: ['读到一半'], results: { flower: { count: 1, names: ['黄雏菊'] } } },
      { status: 'succeeded', lines: ['读到一半'], results: null },
    ]) {
      mocks.apiGet.mockResolvedValue(report);
      await startAlbum();
      expect(useAlbum.getState()).toMatchObject({ busy: false, lastPlan: null, review: null });
      expect(useAlbum.getState().lines).toEqual(['读到一半', expect.stringContaining('图鉴同步未完成')]);
    }
    expect(marked('flower')).toEqual([]);
  });

  it('sends stop action with observed runId when user aborts via stopAlbum()', async () => {
    mocks.waitForTaskResult.mockImplementationOnce(
      (_id: number, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        }),
    );
    mocks.apiGet.mockResolvedValue(null);

    const pending = startAlbum();
    await vi.waitFor(() => {
      expect(mocks.obsycService.startTasks).toHaveBeenCalledTimes(1);
    });
    stopAlbum();
    await pending;

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'obsyc-album-sync',
      'run-album-42',
      'stop',
    );
    expect(mocks.obsycService.destroyInstance).toHaveBeenCalledWith('obsyc-album-sync');
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(useAlbum.getState().busy).toBe(false);
    expect(useAlbum.getState().stopping).toBe(false);
  });

  it('shows a warning toast when marks are to be confirmed, so users with the dialog closed are told', async () => {
    dishes.mark(ME, sampleDishes.map(({ id }) => id));
    const { account, plan } = await planAlbumSync({ dishes: page(sampleDishes[0].name) }, MINE);
    await applyAlbumPlan(account, plan, { lines: ['扫描完成'], results: null, ...MINE });
    expect(useAlbum.getState().pendingStale?.stale).toEqual(plan.stale);
    await vi.waitFor(() => expect(mocks.toastWarning).toHaveBeenCalledTimes(1));
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
  });

  it('re-reads store state after syncDisplayProfile and keeps preparation alive', async () => {
    const stopKeepAlive = vi.fn();
    mocks.obsycService.keepPreparationAlive.mockReturnValueOnce(stopKeepAlive);
    mocks.syncDisplayProfile.mockImplementationOnce(async () => {
      mocks.appState.globalOptionValues = { DisplayProfile: { caseName: 'Fullscreen16x10' } };
      mocks.appState.obsycVersion = '5.4.0';
      return 'Fullscreen16x10';
    });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({
      status: 'succeeded',
      lines: ['扫描完成'],
      results: { dishes: { count: 1, names: [sampleDishes[0].name] } },
    });

    await startAlbum();

    expect(mocks.obsycService.keepPreparationAlive).toHaveBeenCalledWith(
      'obsyc-album-sync',
      'run-album-42',
    );
    expect(stopKeepAlive).toHaveBeenCalled();
    expect(mocks.generateTaskPipelineOverride).toHaveBeenCalledWith(
      expect.any(Object),
      expect.any(Object),
      'Win32',
      'Base',
      { DisplayProfile: { caseName: 'Fullscreen16x10' } },
    );
    expect(mocks.buildPiEnvVars).toHaveBeenCalledWith(
      expect.objectContaining({ obsycVersion: '5.4.0' }),
    );
  });

  it('skips destroyInstance and focusWindow when stopInstanceTasks reports still running', async () => {
    mocks.isTauri.mockReturnValue(true);
    mocks.stopInstanceTasks.mockResolvedValueOnce(false);
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.invoke.mockResolvedValue(null);

    await startAlbum();

    expect(mocks.obsycService.destroyInstance).not.toHaveBeenCalled();
    expect(mocks.focusWindow).not.toHaveBeenCalled();
    expect(mocks.toastError).toHaveBeenCalled();
  });

  it('skips destroyInstance and focusWindow when stopInstanceTasks rejects', async () => {
    mocks.isTauri.mockReturnValue(true);
    mocks.stopInstanceTasks.mockRejectedValueOnce(new Error('IPC stop failed'));
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.invoke.mockResolvedValue(null);

    await startAlbum();

    expect(mocks.obsycService.destroyInstance).not.toHaveBeenCalled();
    expect(mocks.focusWindow).not.toHaveBeenCalled();
    expect(mocks.toastError).toHaveBeenCalledWith('IPC stop failed');
  });

  it('aborts active album sync on global mxu-stop-tasks event', async () => {
    const doc = new EventTarget();
    vi.stubGlobal('document', doc);
    mocks.waitForTaskResult.mockImplementationOnce(
      (_id: number, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => reject(new Error('aborted')));
        }),
    );

    const pending = startAlbum();
    await vi.waitFor(() => {
      expect(mocks.obsycService.startTasks).toHaveBeenCalledTimes(1);
    });
    doc.dispatchEvent(new Event('mxu-stop-tasks'));
    await pending;

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'obsyc-album-sync',
      'run-album-42',
      'stop',
    );
    expect(useAlbum.getState().busy).toBe(false);
  });

  it('fires warning toast instead of green success when a scan matches zero of non-zero expected', async () => {
    const { account, plan } = await planAlbumSync({ dishes: { count: 3, names: ['   ', '   ', '   '] } }, MINE);
    await applyAlbumPlan(account, plan, { lines: ['扫描完成'], results: null, ...MINE });
    await vi.waitFor(() => {
      expect(mocks.toastWarning).toHaveBeenCalledTimes(1);
    });
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
  });

  it('prunes the added candidates from the review of a failed scan and makes no summary of it', async () => {
    marksHost.mark('flower', []);
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({
      status: 'failed',
      lines: ['水生 · 已缓存识别结果', '页面已切换，停止输入。'],
      ...MINE,
      results: { flower: { count: 2, names: ['錯雏菊', '某雏菊'] } },
    });
    await startAlbum();
    expect(useAlbum.getState().lines).toContain('页面已切换，停止输入。');
    const review = useAlbum.getState().review!;
    expect(review.rows).toHaveLength(2);
    expect(review.rows[1].candidates).toContain('黄雏菊');

    await applyAlbumChoices(review, new Map([[0, '黄雏菊']]));
    expect(useAlbum.getState().lastPlan).toBeNull();
    const remaining = useAlbum.getState().review!;
    expect(remaining.rows).toHaveLength(1);
    expect(remaining.rows[0].candidates).not.toContain('黄雏菊');
  });

  it('prevents staged apply from remembering originally duplicate raw strings and blocks alias duplicates', async () => {
    marksHost.mark('flower', []);
    storage.setItem('obsyc-album-session-v1', 'd'.repeat(32));
    // Same raw OCR string appears twice -> ambiguous, must never be remembered even across stages.
    const dupResults = { flower: { count: 2, names: ['錯雏菊', '錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: dupResults });
    await retryAlbum();
    const stage1 = useAlbum.getState().review!;
    expect(stage1.rows).toHaveLength(2);
    await applyAlbumChoices(stage1, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(0);
    const stage2 = useAlbum.getState().review!;
    expect(stage2.rows).toHaveLength(1);
    await applyAlbumChoices(stage2, new Map([[0, '白雏菊']]), true);
    expect(correctionCount()).toBe(0);

    // Rejects picking two different labels that resolve to the same canonical flower ID.
    const aliasReview = {
      report: {
        status: 'succeeded' as const,
        lines: [],
        ...MINE,
        results: { flower: { count: 2, names: ['白大花马齿x', '白马齿x'] } },
      },
      rows: [
        { tab: 'flower' as const, index: 0, raw: '白大花马齿x', candidates: ['白大花马齿苋'] },
        { tab: 'flower' as const, index: 1, raw: '白马齿x', candidates: ['白马齿苋'] },
      ],
    };
    useAlbum.setState({ review: aliasReview });
    marksHost.mark('flower', []);
    await applyAlbumChoices(aliasReview, new Map([[0, '白大花马齿苋'], [1, '白马齿苋']]));
    // Rejected as canonical duplicate -> review stays untouched and nothing written.
    expect(useAlbum.getState().review).toBe(aliasReview);
    expect(marked('flower')).toEqual([]);
  });
});

/** Every account has its own marks and its own dishes, and the workbenches may show another one than was scanned */
describe('album sync writes into the scanned account', () => {
  let storage: MemoryStorage;
  const [dishA, dishB] = sampleDishes;

  beforeEach(() => {
    setLanguage('zh-CN');
    vi.clearAllMocks();
    storage = new MemoryStorage();
    vi.stubGlobal('localStorage', storage);
    vi.stubGlobal('window', { setInterval: vi.fn(() => 1), clearInterval: vi.fn(), dispatchEvent: vi.fn() });
    freshMarks();
    Object.assign(marksHost, { active: ME, accounts: [ME, OTHER] });
    dishes.reset();
    useAlbum.setState({
      busy: false,
      retrying: false,
      stopping: false,
      sections: ['dishes', 'plant'],
      lines: [],
      lastPlan: null,
      pendingAccount: null,
      pendingStale: null,
      review: null,
      saving: false,
    });
  });

  afterEach(() => {
    setLanguage('en-US');
    vi.unstubAllGlobals();
  });

  it('adds and unmarks there, dishes and handbooks alike, and says so when another one is in use', async () => {
    dishes.mark(ME, [dishB.id]);
    dishes.mark(OTHER, [dishA.id, dishB.id]);
    marksHost.mark('crop', [30214], { account: OTHER });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, account: OTHER, results: { dishes: page(dishA.name), crop: page('小麦') } });
    await startAlbum();
    expect(useAlbum.getState().pendingStale).toMatchObject({ account: OTHER, stale: [{ ids: [30214] }, { ids: [dishB.id] }] });
    expect(useAlbum.getState().lines.join()).toContain('已存到扫描时的账号');
    dishes.written.length = 0;

    await Promise.all([confirmStale(), confirmStale()]); // clicked twice
    expect([dishes.marked(OTHER), marksHost.marked('crop', OTHER)]).toEqual([[dishA.id], ['30215']]);
    expect([dishes.marked(ME), marksHost.marked('crop', ME)]).toEqual([[dishB.id], []]);
    expect(dishes.written).toEqual([OTHER]);
    expect(useAlbum.getState()).toMatchObject({ pendingStale: null, saving: false });
  });

  it('asks for the account in use when the report does not say whose album it was', async () => {
    marksHost.active = OTHER;
    const typo = `${dishA.name.slice(0, -1)}☆`;
    const review = {
      report: { status: 'succeeded' as const, lines: [], results: { dishes: { count: 1, names: [typo] } } },
      rows: [{ tab: 'dishes' as const, index: 0, raw: typo, candidates: [dishA.name] }],
    };
    useAlbum.setState({ review });
    await applyAlbumChoices(review, new Map([[0, dishA.name]]));
    expect([useAlbum.getState().pendingAccount?.account, dishes.written]).toEqual([OTHER, []]);
    await Promise.all([confirmAccount(), confirmAccount()]); // clicked twice
    expect([dishes.marked(OTHER), dishes.marked(ME), dishes.written]).toEqual([[dishA.id], [], [OTHER]]);
    expect(useAlbum.getState()).toMatchObject({ pendingAccount: null, saving: false });
  });

  it('reports a failed record write instead of success and keeps the other groups unchanged', async () => {
    dishes.mark(ME, [dishA.id, dishB.id]);
    marksHost.mark('crop', [30215]);
    const { account, plan } = await planAlbumSync({ dishes: page(dishA.name), crop: page() }, MINE);
    expect(plan.stale.map(({ group }) => group)).toEqual(['crop', 'cuisine']);
    useAlbum.setState({ pendingStale: { stale: plan.stale, account } });

    dishes.unwritable = 'record write failed';
    await confirmStale();
    expect([dishes.marked(ME), marked('crop')]).toEqual([[dishA.id, dishB.id], ['30215']]);
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith('record write failed'));
    const { lines } = useAlbum.getState();
    expect(lines[lines.length - 1]).toBe('record write failed');
  });
});
