import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n, { setLanguage } from '@/i18n';
import { recipeByName } from '@/catalog/handbookCooking';
import { giftItem } from '@/catalog/handbookGiftItems';
import { neighbors } from '@/catalog/handbookNeighbors';
import { loadLivingEntries } from '@/catalog/livingLookup';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

vi.mock('@/components/items/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));

import { NeighborWorkbenchModal } from '@/features/neighbors/NeighborWorkbenchModal';

let dom: ReturnType<typeof makeWorkbenchDom>;
let root: Root;

beforeEach(async () => {
  setLanguage('zh-CN');
  dom = makeWorkbenchDom();
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn(), removeItem: vi.fn() });
  vi.stubGlobal('React', React);
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
  vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
  await loadLivingEntries();
  const { createRoot } = await import('react-dom/client');
  root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
});
afterEach(async () => {
  await React.act(async () => root.unmount());
  vi.unstubAllGlobals();
});

const elements = () => dom.document.body.elements() as WorkbenchElement[];
const button = (text: string) =>
  elements().find((element) => element.tagName.toLowerCase() === 'button' && element.textContent.includes(text));
const marked = (name: string) => elements().find((element) => element.getAttribute(name) !== null);
const click = (element: WorkbenchElement) => React.act(async () => element.click());
const show = async (initialNeighborId: string, onSearchAggregator?: (query: string) => void) => {
  await React.act(async () => root.render(React.createElement(NeighborWorkbenchModal, {
    open: true, onClose: vi.fn(), initialNeighborId, onSearchAggregator,
  })));
  await React.act(async () => { await loadLivingEntries(); });
};

describe('gifts that are neither dishes nor furniture nor clothes', () => {
  it('can all be opened', async () => {
    const living = await loadLivingEntries();
    const named = neighbors.flatMap((neighbor) => Object.values(neighbor.gifts).flat())
      .filter((gift) => gift.kind !== 'tag').map((gift) => gift.name);
    expect(named.filter((name) => !recipeByName.has(name) && !living.has(name) && !giftItem(name))).toEqual([]);
  });

  it('means the cut bamboo, not the plant of the same name', () => {
    expect(giftItem('竹子')).toMatchObject({ id: '30109', price: 5 });
  });

  it('explains the tag settlement order under the gift preferences', async () => {
    await show('heyu');
    expect(marked('data-gift-rule')?.textContent).toBe(i18n.t('handbook.giftRuleOrder'));
  });

  it('says how to get a material and looks for it among the consignments', async () => {
    const onSearchAggregator = vi.fn();
    await show('medowlyn', onSearchAggregator);
    await click(button('杂草')!);
    expect(marked('data-gift-item-peek')!.textContent).toContain('采集');
    expect(marked('data-gift-item-peek')!.textContent).toContain('售价 1 碎钱');
    await click(marked('data-shop-search')!);
    expect(onSearchAggregator).toHaveBeenCalledWith('杂草', 'consignment'); // what players sell on, not what the shop has
    expect(marked('data-gift-item-peek')).toBeUndefined();
  });

  it('leaves no empty line under the name of what has no known price', async () => {
    await show('heyu');
    await click(button('迎客松种子')!);
    expect(marked('data-gift-item-peek')!.elements('p').map(({ textContent }) => textContent)).not.toContain('');
  });

  it('opens dishes and creatures from the list of a tag, on top of the list', async () => {
    await show('medowlyn');
    await click(elements().find((element) => element.getAttribute('data-gift-tag') === '海岸生物')!);
    const first = () => marked('data-gift-tag-peek')!.elements('li')[0].elements('button')[0] as WorkbenchElement;
    await click(first());
    expect(marked('data-gift-item-peek')).toBeDefined();
    expect(marked('data-gift-tag-peek')).toBeDefined();
  });

  it('mentions the market only in lists with something that shops sell', async () => {
    await show('medowlyn', vi.fn());
    for (const [tag, expected] of [['蓝色', true], ['海岸生物', false]] as const) {
      await click(elements().find((element) => element.getAttribute('data-gift-tag') === tag)!);
      expect(marked('data-gift-tag-market') !== undefined, tag).toBe(expected);
      await click(marked('data-gift-tag-peek')!.elements('button')
        .find((element) => element.getAttribute('aria-label') === i18n.t('handbook.close'))! as WorkbenchElement);
    }
  });
});
