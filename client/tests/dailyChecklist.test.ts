import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n, { setLanguage } from '@/i18n';
import { GAME_ICONS } from '@/assets/gameIcons';
import { neighbors } from '@/catalog/handbookNeighbors';
import {
  BUILTIN_CHECKLIST_ITEMS,
  buildAllChecklistItems,
  checklistBucketKey,
  checklistDayKeyForKind,
  findAutoSyncItemIds,
  formatLocalResetClock,
  hoyolabDayKey,
  isValidExternalUrl,
  serverResetClockLabel,
} from '@/records/dailyChecklist';
import {
  readDailyChecklistRecord,
  useDailyChecklistStore,
} from '@/records/dailyChecklist/store';
import DailyChecklistPage from '@/features/dailyChecklist/DailyChecklistPage';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

const mockState = vi.hoisted(() => ({
  markedNeighbors: new Set<string>(),
  loadNeighborRecord: () => Promise.resolve(),
}));

vi.mock('@/components/items/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));
vi.mock('@/records/marks/store', () => ({
  useMarks: () => mockState.markedNeighbors,
}));
vi.mock('@/records/neighbors/store', () => ({
  useNeighborRecord: (selector: (state: { load: () => Promise<void>; record: null }) => unknown) =>
    selector({ load: mockState.loadNeighborRecord, record: null }),
}));

describe('daily checklist model', () => {
  it('converts server reset hours accurately into local clock labels', () => {
    // UTC+7 (Vietnam): offset = -420 -> CN/Asia 06:00 UTC+8 = 05:00
    expect(serverResetClockLabel('cn', -420)).toBe('05:00');
    expect(serverResetClockLabel('asia', -420)).toBe('05:00');

    // UTC+8 (China/Taiwan): offset = -480 -> 06:00
    expect(serverResetClockLabel('cn', -480)).toBe('06:00');

    // UTC+9 (Japan/Korea): offset = -540 -> 07:00
    expect(serverResetClockLabel('asia', -540)).toBe('07:00');

    // America (UTC-5) 06:00 viewed from UTC+7 (-420): +12h -> 18:00
    expect(formatLocalResetClock(-5, 6, -420)).toBe('18:00');
  });

  it('tracks HoYoLAB UTC+8 midnight separately and isolates buckets per server', () => {
    // 2026-12-30 16:30 UTC = 2026-12-31 00:30 UTC+8
    const ts = Date.UTC(2026, 11, 30, 16, 30, 0);
    expect(hoyolabDayKey(ts)).toBe('2026-12-31');
    expect(checklistDayKeyForKind('hoyolab_daily', ts, 'cn')).toBe('2026-12-31');
    expect(checklistDayKeyForKind('server_daily', ts, 'cn')).toBe('2026-12-30');

    expect(checklistBucketKey('hoyolab_daily', 'cn', ts)).toBe('hoyolab:cn:2026-12-31');
    expect(checklistBucketKey('hoyolab_daily', 'asia', ts)).toBe('hoyolab:asia:2026-12-31');
    expect(checklistBucketKey('hoyolab_daily', 'cn', ts)).not.toBe(
      checklistBucketKey('hoyolab_daily', 'asia', ts),
    );

    // 2026-12-30 22:05 UTC = 2026-12-31 06:05 UTC+8 -> both are now 2026-12-31
    const afterReset = Date.UTC(2026, 11, 30, 22, 5, 0);
    expect(checklistDayKeyForKind('server_daily', afterReset, 'cn')).toBe('2026-12-31');
    expect(checklistDayKeyForKind('hoyolab_daily', afterReset, 'cn')).toBe('2026-12-31');
  });

  it('builds built-in items plus only met handbook neighbors with birthday detection and no HoYoLAB reset clock text', () => {
    setLanguage('vi-VN');
    const metSubset = new Set(neighbors.slice(0, 4).map((n) => n.id));
    const firstNeighbor = neighbors[0];
    const unmetNeighbor = neighbors[4];
    const birthdayTs = new Date(2026, firstNeighbor.birthday.month - 1, firstNeighbor.birthday.day, 12, 0).getTime();

    const items = buildAllChecklistItems({
      t: (key, params) => i18n.t(key, params),
      language: 'vi-VN',
      server: 'asia',
      customItems: [],
      metNeighborIds: metSubset,
      now: birthdayTs,
    });

    expect(items).toHaveLength(BUILTIN_CHECKLIST_ITEMS.length + 4);
    const hoyolab = items.find((item) => item.id === 'hoyolab_checkin');
    expect(hoyolab?.externalUrl).toBe('https://www.hoyolab.com/');
    expect(hoyolab?.desc).not.toMatch(/\d{2}:\d{2}/);

    const cnItems = buildAllChecklistItems({
      t: (key, params) => i18n.t(key, params),
      language: 'zh-CN',
      server: 'cn',
      customItems: [],
      metNeighborIds: metSubset,
      now: birthdayTs,
    });
    expect(cnItems.find((item) => item.id === 'hoyolab_checkin')?.externalUrl).toBe('https://www.miyoushe.com/');

    const birthdayNeighbor = items.find((item) => item.id === `neighbor:${firstNeighbor.id}`);
    expect(birthdayNeighbor?.isBirthdayToday).toBe(true);
    expect(items.find((item) => item.id === `neighbor:${unmetNeighbor.id}`)).toBeUndefined();
    expect(GAME_ICONS.checklist).toBeTruthy();
  });

  it('validates external URLs, resolves Obsyc auto-sync task entries, and sanitizes persisted counts', () => {
    expect(isValidExternalUrl('https://www.hoyolab.com/')).toBe(true);
    expect(isValidExternalUrl('http://example.com')).toBe(true);
    expect(isValidExternalUrl('javascript:alert(1)')).toBe(false);
    expect(isValidExternalUrl('not-a-url')).toBe(false);

    expect(findAutoSyncItemIds('Obsyc_ClaimMail')).toEqual(['check_mailbox']);
    expect(findAutoSyncItemIds('Obsyc_ClaimEvents')).toEqual(['event_rewards']);
    expect(findAutoSyncItemIds('Obsyc_ClaimFootprints')).toEqual(['daily_footprints']);
    expect(findAutoSyncItemIds('Obsyc_ClaimEncyclopedia')).toEqual(['claim_omnidex']);
    expect(findAutoSyncItemIds('Obsyc_ClaimBazaarDaily')).toEqual(['galactic_bazaar']);
    expect(findAutoSyncItemIds('UnknownTask')).toEqual([]);

    const sanitized = readDailyChecklistRecord({
      progressByBucket: {
        'cn:2026-12-30': {
          valid_one: 1,
          valid_float: 2.8,
          clamped_high: 99,
          negative: -3,
          zero: 0,
          not_number: '2',
          nan_val: Number.NaN,
          inf_val: Number.POSITIVE_INFINITY,
        },
        bad_bucket: 'oops',
      },
    });
    expect(sanitized.progressByBucket).toEqual({
      'cn:2026-12-30': {
        valid_one: 1,
        valid_float: 2,
        clamped_high: 5,
      },
    });
  });
});

describe('daily checklist store', () => {
  const day1 = Date.UTC(2026, 11, 30, 8, 0, 0);
  const day2 = Date.UTC(2026, 11, 31, 8, 0, 0);
  let storageData: Map<string, string>;

  beforeEach(() => {
    storageData = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => storageData.get(key) ?? null,
      setItem: (key: string, value: string) => { storageData.set(key, value); },
      removeItem: (key: string) => { storageData.delete(key); },
      clear: () => { storageData.clear(); },
    });
    useDailyChecklistStore.setState({
      progressByBucket: {},
      autoSyncedByBucket: {},
      hiddenIds: [],
      customItems: [],
      autoSyncTasks: true,
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('toggles single items, steps multi-step items, isolates HoYoLAB check-in per server, and rolls over daily', () => {
    const store = useDailyChecklistStore.getState();

    store.toggleItem('buy_star_anchors', 1, 'server_daily', 'asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('buy_star_anchors', 'server_daily', 'asia', day1)).toBe(1);
    expect(useDailyChecklistStore.getState().getItemCount('buy_star_anchors', 'server_daily', 'asia', day2)).toBe(0);

    // Multi-step star_orders (1..3): click 2 -> 2, click 3 -> 3, click 3 again -> 2
    store.clickStep('star_orders', 2, 3, 'server_daily', 'asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('star_orders', 'server_daily', 'asia', day1)).toBe(2);
    store.clickStep('star_orders', 3, 3, 'server_daily', 'asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('star_orders', 'server_daily', 'asia', day1)).toBe(3);
    store.clickStep('star_orders', 3, 3, 'server_daily', 'asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('star_orders', 'server_daily', 'asia', day1)).toBe(2);

    // HoYoLAB / Miyoushe check-in is isolated between servers (cn vs asia)
    store.toggleItem('hoyolab_checkin', 1, 'hoyolab_daily', 'cn', day1);
    store.toggleItem('hoyolab_checkin', 1, 'hoyolab_daily', 'asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('hoyolab_checkin', 'hoyolab_daily', 'cn', day1)).toBe(1);
    expect(useDailyChecklistStore.getState().getItemCount('hoyolab_checkin', 'hoyolab_daily', 'asia', day1)).toBe(1);

    // Resetting CN clears CN's Miyoushe check-in without affecting Asia's HoYoLAB check-in
    store.resetToday('cn', day1);
    expect(useDailyChecklistStore.getState().getItemCount('hoyolab_checkin', 'hoyolab_daily', 'cn', day1)).toBe(0);
    expect(useDailyChecklistStore.getState().getItemCount('hoyolab_checkin', 'hoyolab_daily', 'asia', day1)).toBe(1);

    store.resetToday('asia', day1);
    expect(useDailyChecklistStore.getState().getItemCount('buy_star_anchors', 'server_daily', 'asia', day1)).toBe(0);
    expect(useDailyChecklistStore.getState().getItemCount('star_orders', 'server_daily', 'asia', day1)).toBe(0);
    expect(useDailyChecklistStore.getState().getItemCount('hoyolab_checkin', 'hoyolab_daily', 'asia', day1)).toBe(0);
  });

  it('manages custom items, visibility toggles, and task completion auto-sync', () => {
    const store = useDailyChecklistStore.getState();

    const created = store.addCustomItem({
      title: 'Collect seasonal shells',
      desc: 'Evening tide',
      category: 'extra',
      maxSteps: 2,
      externalUrl: 'javascript:bad',
    });
    expect(created).not.toBeNull();
    expect(created?.externalUrl).toBeUndefined();
    expect(useDailyChecklistStore.getState().customItems).toHaveLength(1);

    store.toggleHidden('monthly_card');
    expect(useDailyChecklistStore.getState().hiddenIds).toEqual(['monthly_card']);
    store.toggleHidden('monthly_card');
    expect(useDailyChecklistStore.getState().hiddenIds).toEqual([]);

    // Auto-sync on
    store.syncTaskCompletion('Obsyc_ClaimMail', 'cn', day1);
    expect(useDailyChecklistStore.getState().getItemCount('check_mailbox', 'server_daily', 'cn', day1)).toBe(1);
    expect(useDailyChecklistStore.getState().isAutoSynced('check_mailbox', 'server_daily', 'cn', day1)).toBe(true);

    // Auto-sync off ignores task completions
    store.setAutoSyncTasks(false);
    store.syncTaskCompletion('Obsyc_ClaimEvents', 'cn', day1);
    expect(useDailyChecklistStore.getState().getItemCount('event_rewards', 'server_daily', 'cn', day1)).toBe(0);

    store.removeCustomItem(created!.id);
    expect(useDailyChecklistStore.getState().customItems).toHaveLength(0);
  });
});

describe('DailyChecklistPage UI', () => {
  let dom: ReturnType<typeof makeWorkbenchDom>;
  let root: Root;
  let storageData: Map<string, string>;

  beforeEach(async () => {
    setLanguage('vi-VN');
    mockState.markedNeighbors = new Set<string>();
    storageData = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => storageData.get(key) ?? null,
      setItem: (key: string, value: string) => { storageData.set(key, value); },
      removeItem: (key: string) => { storageData.delete(key); },
      clear: () => { storageData.clear(); },
    });
    useDailyChecklistStore.setState({
      progressByBucket: {},
      autoSyncedByBucket: {},
      hiddenIds: [],
      customItems: [],
      autoSyncTasks: true,
    });
    dom = makeWorkbenchDom();
    vi.stubGlobal('React', React);
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    vi.stubGlobal('document', dom.document);
    vi.stubGlobal('window', dom.document.defaultView);
    vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
    vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
    const container = dom.document.body.appendChild(dom.document.createElement('div'));
    const { createRoot } = await import('react-dom/client');
    root = createRoot(container as unknown as HTMLElement);
  });

  afterEach(async () => {
    await React.act(async () => root.unmount());
    vi.unstubAllGlobals();
  });

  const renderPage = async (open = true) => {
    await React.act(async () =>
      root.render(
        React.createElement(DailyChecklistPage, {
          open,
          target: null,
          jumpSeq: 0,
          onClose: () => {},
        }),
      ),
    );
    dom.flushFrames();
  };

  const byAttr = (attr: string, value?: string): WorkbenchElement | undefined =>
    dom.document.body.elements().find((el) => {
      const actual = el.getAttribute(attr);
      return value === undefined ? actual !== null : actual === value;
    });

  const click = async (el: WorkbenchElement | undefined) => {
    expect(el).toBeDefined();
    await React.act(async () => el!.click());
    dom.flushFrames();
  };

  it('shows empty neighbor guidance when 0 neighbors are met, and syncs when 4 are met', async () => {
    await renderPage(true);

    // 0 met neighbors -> only built-in items counted + empty guidance shown in Neighbors section
    expect(byAttr('data-checklist-progress')?.textContent.trim()).toBe(`0 / ${BUILTIN_CHECKLIST_ITEMS.length}`);
    expect(byAttr('data-checklist-neighbors-empty')).toBeDefined();

    // Mark 4 neighbors as met in Neighbor Handbook marks and rerender
    const fourIds = neighbors.slice(0, 4).map((n) => n.id);
    mockState.markedNeighbors = new Set(fourIds);
    await renderPage(false);
    await renderPage(true);

    const totalExpected = BUILTIN_CHECKLIST_ITEMS.length + 4;
    expect(byAttr('data-checklist-progress')?.textContent.trim()).toBe(`0 / ${totalExpected}`);
    expect(byAttr('data-checklist-neighbors-empty')).toBeUndefined();
    expect(byAttr('data-checklist-item', `neighbor:${fourIds[0]}`)).toBeDefined();
    expect(byAttr('data-checklist-item', `neighbor:${neighbors[4].id}`)).toBeUndefined();

    // Complete a single-step item
    await click(byAttr('data-checklist-toggle', 'buy_star_anchors'));
    expect(byAttr('data-checklist-progress')?.textContent.trim()).toBe(`1 / ${totalExpected}`);

    // Complete multi-step Star Orders by clicking step 3
    await click(byAttr('data-checklist-step', 'star_orders:3'));
    expect(byAttr('data-checklist-progress')?.textContent.trim()).toBe(`2 / ${totalExpected}`);

    // Hide completed hides both completed items
    await click(byAttr('data-checklist-hide-completed'));
    expect(byAttr('data-checklist-item', 'buy_star_anchors')).toBeUndefined();
    expect(byAttr('data-checklist-item', 'star_orders')).toBeUndefined();
    expect(byAttr('data-checklist-item', 'check_mailbox')).toBeDefined();

    // Filter to neighbors tab only shows neighbors section
    await click(byAttr('data-checklist-tab', 'neighbors'));
    expect(byAttr('data-checklist-section', 'neighbors')).toBeDefined();
    expect(byAttr('data-checklist-section', 'quick')).toBeUndefined();

    // Open customize dialog and hide an item
    await click(byAttr('data-checklist-customize-btn'));
    await click(byAttr('data-checklist-visibility', 'monthly_card'));
    expect(useDailyChecklistStore.getState().hiddenIds).toContain('monthly_card');
    expect(byAttr('data-checklist-progress')?.textContent.trim()).toBe(`2 / ${totalExpected - 1}`);
  });
});
