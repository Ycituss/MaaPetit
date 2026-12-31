/** What the layout calculator was set to, as it is kept on this device (`records/flowerPlan`) */
import { toast } from 'sonner';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { FlowerSettings } from '@/records/flowerPlan/flowerPlan';

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }));

const [PLAN, COUNT, SECONDS] = ['obsyc-flower-plan-v1', 'obsyc-flower-max-count-v1', 'obsyc-flower-solver-seconds-v1'];
const storage = new Map<string, string>();
const setItem = vi.fn((key: string, text: string) => { storage.set(key, text); });
let window: EventTarget;

beforeEach(() => {
  storage.clear();
  window = new EventTarget();
  vi.stubGlobal('window', window);
  vi.stubGlobal('localStorage', { getItem: (key: string) => storage.get(key) ?? null, setItem });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

/** The page, loaded in a browser that has kept these texts */
async function load(kept: Record<string, string> = {}) {
  for (const [key, text] of Object.entries(kept)) storage.set(key, text);
  vi.resetModules();
  const [{ useFlowerPlanStore }, { defaultFlowerSettings }] = await Promise.all([import('@/records/flowerPlan/store'), import('@/records/flowerPlan/flowerPlan')]);
  return { plan: useFlowerPlanStore.getState, settings: defaultFlowerSettings() };
}
const saved = () => JSON.parse(storage.get(PLAN)!) as { plan: FlowerSettings; showSimulator: boolean };

describe('the settings of the layout calculator', () => {
  it('are the usual ones when nothing was kept, or nothing that anybody can read, and looking at them saves nothing', async () => {
    const usual = { showSimulator: false, maxFlowerCount: 99, seconds: 5 };
    const { plan, settings } = await load();
    expect(plan()).toMatchObject({ ...usual, settings });
    expect((await load({ [PLAN]: '{', [COUNT]: 'many', [SECONDS]: '31' })).plan()).toMatchObject({ ...usual, settings });
    vi.stubGlobal('localStorage', { getItem() { throw new Error('storage unavailable'); } });
    expect((await load()).plan()).toMatchObject({ ...usual, settings });
    expect(setItem).not.toHaveBeenCalled();
  });

  it('are kept as every version has kept them: the plan with the tab, and two numbers', async () => {
    const { plan } = await load({ [COUNT]: '120', [SECONDS]: '9' });
    expect([plan().maxFlowerCount, plan().seconds]).toEqual([120, 9]);
    plan().change({ objective: 'max_judgments' });
    plan().setShowSimulator(true);
    plan().setMaxFlowerCount(5000);
    plan().setSeconds(30);
    expect([storage.get(COUNT), storage.get(SECONDS), saved().showSimulator]).toEqual(['999', '30', true]);
    expect(Object.keys(saved().plan)).toEqual(['simFamily', 'activeTargets', 'priorityMode', 'customOrder', 'otherFamilies', 'breedingModel', 'objective',
      'spaceMode', 'customRows', 'customCols', 'customObstacles', 'boundaryMode']);
    setItem.mockClear();
    plan().setShowSimulator(true);
    plan().setSeconds(30);
    expect(setItem).not.toHaveBeenCalled();
  });

  it('follow another window, and leave what that one has changed when this one changes something else', async () => {
    const { plan } = await load();
    const elsewhere = { plan: { ...plan().settings, boundaryMode: 'walled' }, showSimulator: false };
    storage.set(PLAN, JSON.stringify(elsewhere)); // and no word of it yet
    plan().change({ objective: 'max_judgments' });
    expect(saved().plan).toMatchObject({ boundaryMode: 'walled', objective: 'max_judgments' });
    expect(plan().settings).toMatchObject({ boundaryMode: 'walled', objective: 'max_judgments' });
    storage.set(SECONDS, '12');
    window.dispatchEvent(Object.assign(new Event('storage'), { key: SECONDS }));
    expect(plan().seconds).toBe(12);
  });

  it('go together where one makes no sense without the other, when two windows change them', async () => {
    const { plan } = await load();
    const { changedSettings, resizeGarden, switchFlowerFamily, newFlowerTrial } = await import('@/records/flowerPlan/flowerPlan');
    /** As the page does it: by what it has, which may be older than what is kept */
    const change = (from: FlowerSettings, to: (now: Parameters<typeof resizeGarden>[0]) => FlowerSettings) =>
      changedSettings(from, to({ ...from, ...newFlowerTrial(from) }));
    const seen = plan().settings;
    plan().change({ ...change(seen, (now) => switchFlowerFamily(now, 'lily')), boundaryMode: 'walled', spaceMode: 'custom' });
    const both = plan().settings;
    // The one makes it longer and the other wider before they hear of each other: the bed is that of the later one, and the rest is as it was
    plan().change(change(both, (now) => resizeGarden(now, 8, now.customCols)));
    plan().change(change(both, (now) => resizeGarden(now, now.customRows, 9)));
    expect(saved().plan).toMatchObject({ simFamily: 'lily', boundaryMode: 'walled', customRows: 7, customCols: 9 });
    expect((await load()).plan().settings).toMatchObject({ simFamily: 'lily', boundaryMode: 'walled', spaceMode: 'custom', customRows: 7, customCols: 9 });
  });

  it('say so when they cannot be saved, and count for this time all the same', async () => {
    const { plan } = await load();
    setItem.mockImplementationOnce(() => { throw new Error('full'); });
    plan().change({ objective: 'max_judgments' });
    await vi.waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect([plan().settings.objective, storage.has(PLAN)]).toEqual(['max_judgments', false]);
  });
});
