import { shuffleCodes } from '../src/features/aggregator/SellerCodes';
import i18n from '@/i18n';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import AggregatorPage from '../src/features/aggregator/AggregatorPage';
import { StarVisitButton } from '../src/components/items/StarCode';
import { aggregatorWindowKey, type AggregatorChannel, type AggregatorItem } from '@/catalog/listing';
import { useAppStore } from '../src/stores/appStore';
import { useStarVisitStore } from '../src/services/starVisitService';
import type { ProjectInterface } from '../src/types/interface';

const fixture = vi.hoisted(() => ({
  channel: 'shop' as AggregatorChannel,
  panel: 'channel' as 'channel' | 'shoppingList' | 'priceSubscriptions',
  view: 'card' as 'card' | 'list',
  isTauri: true,
  response: null as unknown,
  now: Date.parse('2026-12-15T14:00:00+08:00'),
}));

vi.mock('@tauri-apps/api/core', async importOriginal => ({
  ...await importOriginal<typeof import('@tauri-apps/api/core')>(),
  convertFileSrc: (path: string, scheme: string) => `${scheme}://localhost/${path}`,
}));

vi.mock('zustand', async importOriginal => {
  const actual = await importOriginal<typeof import('zustand')>();
  const wrap = (store: { getState: () => unknown }) =>
    Object.assign(
      (selector?: (s: unknown) => unknown) => (selector ? selector(store.getState()) : store.getState()),
      store,
    );
  const create = (initializer?: unknown) =>
    initializer === undefined
      ? (fn: unknown) => wrap((actual.create as () => (f: unknown) => { getState: () => unknown })()(fn))
      : wrap((actual.create as (f: unknown) => { getState: () => unknown })(initializer));
  return { ...actual, create };
});

vi.mock('react', async importOriginal => {
  const actual = await importOriginal<typeof import('react')>();
  return {
    ...actual,
    useState: (initial: unknown) => {
      if (initial === 'shop') return [fixture.channel, vi.fn()];
      if (initial === 'channel') return [fixture.panel, vi.fn()];
      return actual.useState(initial as never);
    },
  };
});

vi.mock('../src/utils/paths', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/utils/paths')>();
  return {
    ...actual,
    isTauri: () => fixture.isTauri,
  };
});

vi.mock('../src/hooks/useIsMobile', () => ({
  useIsMobile: () => false,
  useMediaQuery: () => false,
}));

vi.mock('../src/features/aggregator/useAggregatorFeed', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/features/aggregator/useAggregatorFeed')>();
  return {
    ...actual,
    useAggregatorFeed: () => ({
      response: fixture.response,
      aggregated: fixture.channel === 'vegetable_price',
      responseMatchesRequest: true,
      loading: false,
      error: '',
      reset: false,
      now: fixture.now,
      status: null,
      crops: ['番茄'],
      load: vi.fn(),
      updateItem: vi.fn(),
      resetPending: false,
    }),
  };
});

vi.mock('@/records/aggregator/store', async importOriginal => ({
  ...await importOriginal<typeof import('@/records/aggregator/store')>(),
  savedViewMode: () => fixture.view,
}));

function makeInterface(): ProjectInterface {
  return {
    interface_version: 2,
    name: 'Obsyc',
    controller: [{ name: 'petit_windows', label: 'Windows', type: 'Win32' }],
    resource: [{ name: 'default', label: 'Default', path: ['./resource'] }],
    task: [{ name: 'star_visit', label: '星空码拜访', entry: 'Obsyc_StarVisit', controller: ['petit_windows'] }],
  } as unknown as ProjectInterface;
}

function makeResponse(endpoint: string, items: AggregatorItem[]) {
  return {
    endpoint,
    windowKey: aggregatorWindowKey(endpoint as 'shop_items', fixture.now),
    cooldownUntil: 0,
    source: 'network_fresh',
    stale: false,
    data: { items, pagination: { total: items.length } },
  };
}

beforeEach(() => {
  fixture.channel = 'shop';
  fixture.panel = 'channel';
  fixture.view = 'card';
  fixture.isTauri = true;
  fixture.response = null;
  useStarVisitStore.setState({
    phase: 'idle',
    targetCode: null,
    targetLabel: null,
    statusMessage: '',
    lastError: '',
  });
  useAppStore.setState({
    backendOS: 'windows',
    projectInterface: makeInterface(),
    instances: [{ id: 'inst-1', name: '默认', isRunning: false, controllerName: 'petit_windows', selectedTasks: [] } as never],
    activeInstanceId: 'inst-1',
    selectedController: { 'inst-1': 'petit_windows' },
  });
});

describe('AggregatorPage one-click star visit button and status', () => {
  it('renders one-click visit beside the copy button for valid active star codes across shop, vegetable_price, and featured_flower', () => {
    fixture.channel = 'shop';
    fixture.response = makeResponse('shop_items', [
      { id: 's1', item_name: '复古风衣', price: 600, star_code: 'ab12cd34', author_uid: '123456789' },
      { id: 's2', item_name: '仅UID条目', price: 200, author_uid: '987654321' },
      { id: 's3', item_name: '纯数字无效码', price: 200, star_code: '12345678' },
      { id: 's4', item_name: '已关闭条目', price: 200, star_code: 'EF56GH78', status: 'closed' },
    ]);

    const shopHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(shopHtml).toContain('data-aggregator-visit-btn="AB12CD34"');
    expect(shopHtml).toContain(i18n.t('aggregator.copyIdentity'));
    expect(shopHtml).toContain('UID 123***789');
    expect(shopHtml).not.toContain('data-aggregator-visit-btn="12345678"');
    expect(shopHtml).not.toContain('data-aggregator-visit-btn="EF56GH78"');

    fixture.channel = 'vegetable_price';
    fixture.view = 'list';
    fixture.response = makeResponse('vegetable_prices', [
      { id: 'v1', author_name: '菜农', star_code: 'USA-VEG12345', crops_data: '番茄:48' },
    ]);
    const vegHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(vegHtml).toContain('data-aggregator-visit-btn="USA-VEG12345"');

    fixture.channel = 'featured_flower';
    fixture.view = 'card';
    fixture.response = makeResponse('featured_flowers', [
      { id: 'f1', flower: '帝王花', author_name: '花房主理人', star_code: 'FL12AB34' },
    ]);
    const flowerHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(flowerHtml).toContain('data-aggregator-visit-btn="FL12AB34"');
  });

  it('disables the button with clear reason tooltips on WebUI, non-Windows, or when another task is running', () => {
    fixture.response = makeResponse('shop_items', [
      { id: 's1', item_name: '复古风衣', price: 600, star_code: 'AB12CD34' },
    ]);

    fixture.isTauri = false;
    const webHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(webHtml).toContain('data-aggregator-visit-btn="AB12CD34" disabled=""');
    expect(webHtml).toContain(i18n.t('aggregator.starVisit.unavailableDesktopOnly'));

    fixture.isTauri = true;
    useAppStore.setState({ backendOS: 'linux' });
    const linuxHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(linuxHtml).toContain(i18n.t('aggregator.starVisit.unavailablePlatform'));

    useAppStore.setState({ backendOS: 'macos' });
    const macHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(macHtml).toContain(i18n.t('aggregator.starVisit.unavailablePlatform'));

    useAppStore.setState({
      backendOS: 'windows',
      instances: [{ id: 'inst-1', name: '钓鱼', isRunning: true, controllerName: 'petit_windows', selectedTasks: [] } as never],
    });
    const busyHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(busyHtml).toContain(i18n.t('aggregator.starVisit.unavailableTaskRunning'));
  });

  it('keeps visit feedback inline and leaves errors to the toast', () => {
    fixture.response = makeResponse('shop_items', [
      { id: 's1', item_name: '复古风衣', price: 600, star_code: 'AB12CD34' },
      { id: 's2', item_name: '原木桌椅', price: 300, star_code: 'CD56EF78' },
    ]);

    useStarVisitStore.setState({
      phase: 'waiting_response',
      targetCode: 'AB12CD34',
      targetLabel: '星谷旅人',
      statusMessage: '星空码拜访：请求已发出，等待对方回应。',
      lastError: '',
    });
    const visitingHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(visitingHtml).not.toContain('data-testid="star-visit-status"');
    expect(visitingHtml).not.toContain('星空码拜访：请求已发出，等待对方回应。');
    expect(visitingHtml).toContain(i18n.t('aggregator.starVisit.waitingShort'));
    expect(visitingHtml).toContain('data-aggregator-visit-btn="CD56EF78" disabled=""');

    useStarVisitStore.setState({
      phase: 'idle',
      targetCode: null,
      targetLabel: null,
      statusMessage: '',
      lastError: '星空码拜访失败：目标星球人数已满，不重复请求。',
    });
    const errorHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(errorHtml).not.toContain('data-testid="star-visit-error"');
    expect(errorHtml).not.toContain('星空码拜访失败：目标星球人数已满，不重复请求。');
  });

  it('does not shift the shopping list during a visit or on failure', () => {
    fixture.panel = 'shoppingList';

    useStarVisitStore.setState({
      phase: 'waiting_response',
      targetCode: 'AB12CD34',
      targetLabel: '星谷旅人',
      statusMessage: '星空码拜访：请求已发出，等待对方回应。',
      lastError: '',
    });
    const favStatusHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(favStatusHtml).not.toContain('data-testid="star-visit-status"');
    expect(favStatusHtml).not.toContain(i18n.t('aggregator.starVisit.cancelAction'));

    useStarVisitStore.setState({
      phase: 'idle',
      targetCode: null,
      targetLabel: null,
      statusMessage: '',
      lastError: '星空码拜访未完成，请检查游戏内提示后重试。',
    });
    const favErrorHtml = renderToStaticMarkup(createElement(AggregatorPage));
    expect(favErrorHtml).not.toContain('data-testid="star-visit-error"');
    expect(favErrorHtml).not.toContain('星空码拜访未完成，请检查游戏内提示后重试。');
  });

  it('renders shared StarVisitButton waiting_response and stopping states consistently', () => {
    const waitingHtml = renderToStaticMarkup(
      createElement(StarVisitButton, {
        rawCode: 'ab12cd34',
        targetLabel: '帮手A',
        starVisit: {
          phase: 'waiting_response',
          targetCode: 'AB12CD34',
          targetLabel: '帮手A',
          statusMessage: '',
          lastError: '',
        },
        availability: { available: false, reason: 'visit_in_progress' },
        stopPropagation: true,
      }),
    );
    expect(waitingHtml).toContain('data-aggregator-visit-btn="AB12CD34"');
    expect(waitingHtml).toContain(i18n.t('aggregator.starVisit.waitingShort'));
    expect(waitingHtml).toContain(`data-mp-tooltip="${i18n.t('aggregator.starVisit.cancelAction')}"`);
    expect(waitingHtml).not.toContain('disabled=""');

    const stoppingHtml = renderToStaticMarkup(
      createElement(StarVisitButton, {
        rawCode: 'ab12cd34',
        targetLabel: '帮手A',
        starVisit: {
          phase: 'stopping',
          targetCode: 'AB12CD34',
          targetLabel: '帮手A',
          statusMessage: '',
          lastError: '',
        },
        availability: { available: false, reason: 'visit_in_progress' },
        stopPropagation: true,
      }),
    );
    expect(stoppingHtml).toContain(i18n.t('aggregator.starVisit.stoppingShort'));
    expect(stoppingHtml).toContain(`data-mp-tooltip="${i18n.t('aggregator.starVisit.statusStopping')}"`);
    expect(stoppingHtml).toContain('disabled=""');
  });
});

it('shuffles all distinct codes without changing the original seller order', () => {
  const items = ['ab12cd34', 'AB12CD34', '', 'EF56GH78', 'JKLM9012'].map((star_code, id) => ({ id, star_code }));
  const random = vi.spyOn(Math, 'random').mockReturnValue(0);
  try {
    expect(shuffleCodes(items)).toEqual(['EF56GH78', 'JKLM9012', 'AB12CD34']);
    expect(shuffleCodes(items.slice(0, 3))).toEqual(['AB12CD34']);
    expect(items[0].star_code).toBe('ab12cd34');
  } finally {
    random.mockRestore();
  }
});
