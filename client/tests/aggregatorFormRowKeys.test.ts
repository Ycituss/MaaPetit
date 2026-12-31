import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReactElement, ReactNode } from 'react';

const hooks = vi.hoisted(() => ({
  states: [] as unknown[],
  refs: [] as Array<{ current: unknown }>,
  stateIdx: 0,
  refIdx: 0,
}));

const mocks = vi.hoisted(() => ({
  aggregatorMutate: vi.fn(),
  searchShopItemCatalog: vi.fn(),
  savedIdentity: vi.fn(() => ({ starCode: 'AB12CD34', authorName: 'Alice', authorUid: '123456789' })),
  savedIdentities: vi.fn(() => ({
    profiles: [{ id: 'p1', label: 'Main', starCode: 'AB12CD34', authorName: 'Alice', authorUid: '123456789' }],
    defaultId: 'p1',
  })),
  getAggregatorClientToken: vi.fn(() => 'client-token-test'),
  setAggregatorOwnerToken: vi.fn(),
  toastSuccess: vi.fn(),
  toastInfo: vi.fn(),
  toastError: vi.fn(),
}));

vi.mock('react', async importOriginal => {
  const actual = await importOriginal<typeof import('react')>();
  return {
    ...actual,
    useId: () => 'publish-dialog-test',
    useCallback: <T>(fn: T) => fn,
    useEffect: () => {},
    useRef: (initial: unknown) => {
      const idx = hooks.refIdx++;
      if (!hooks.refs[idx]) hooks.refs[idx] = { current: initial };
      return hooks.refs[idx];
    },
    useState: (initial: unknown) => {
      const idx = hooks.stateIdx++;
      if (!(idx in hooks.states)) {
        hooks.states[idx] = typeof initial === 'function' ? (initial as () => unknown)() : initial;
      }
      const setState = (next: unknown) => {
        const prev = hooks.states[idx];
        hooks.states[idx] = typeof next === 'function' ? (next as (p: unknown) => unknown)(prev) : next;
      };
      return [hooks.states[idx], setState];
    },
  };
});

vi.mock('react-i18next', async () => {
  const { default: i18n } = await import('@/i18n');
  return { useTranslation: () => ({ t: i18n.t.bind(i18n), i18n }) };
});

vi.mock('sonner', () => ({
  toast: {
    success: mocks.toastSuccess,
    info: mocks.toastInfo,
    error: mocks.toastError,
  },
}));

vi.mock('@/components/ui/Modal', () => ({ ModalPortal: ({ children }: { children: unknown }) => children, useModalFocusTrap: vi.fn() }));
vi.mock('@/components/ui/Tooltip', () => ({ Tooltip: ({ children }: { children: unknown }) => children }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));

vi.mock('@/services/aggregatorService', async importOriginal => {
  const actual = await importOriginal<typeof import('@/services/aggregatorService')>();
  return {
    ...actual,
    aggregatorMutate: mocks.aggregatorMutate,
    searchShopItemCatalog: mocks.searchShopItemCatalog,
    getAggregatorClientToken: mocks.getAggregatorClientToken,
    setAggregatorOwnerToken: mocks.setAggregatorOwnerToken,
  };
});
vi.mock('@/records/aggregator/store', async importOriginal => ({
  ...await importOriginal<typeof import('@/records/aggregator/store')>(),
  savedIdentity: mocks.savedIdentity,
  savedIdentities: mocks.savedIdentities,
}));

import { FEATURED_FLOWER_TYPES, type AggregatorChannel } from '@/catalog/listing';
import { PublishDialog, IdentityFields } from '../src/features/aggregator/AggregatorForms';
import { CatalogItemNameInput } from '../src/features/aggregator/CatalogItemNameInput';
import { SelectDropdown } from '../src/components/ui/SelectDropdown';
import i18n from '../src/i18n';

interface AnyElement extends ReactElement<Record<string, unknown>> {
  key: string | null;
}

function isElement(node: ReactNode): node is AnyElement {
  return Boolean(node && typeof node === 'object' && 'props' in node && 'type' in node);
}

function collectElements(node: ReactNode, predicate: (el: AnyElement) => boolean, out: AnyElement[] = []): AnyElement[] {
  if (Array.isArray(node)) {
    for (const child of node) collectElements(child, predicate, out);
    return out;
  }
  if (!isElement(node)) return out;
  if (predicate(node)) out.push(node);
  collectElements(node.props.children as ReactNode, predicate, out);
  return out;
}

function hasKeyDeep(value: unknown, target: string): boolean {
  if (!value || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.some(item => hasKeyDeep(item, target));
  return Object.entries(value as Record<string, unknown>).some(
    ([key, child]) => key === target || hasKeyDeep(child, target),
  );
}

function createDialogHarness(channel: AggregatorChannel) {
  hooks.states = [];
  hooks.refs = [];
  const onClose = vi.fn();
  const onPublished = vi.fn();

  const render = () => {
    hooks.stateIdx = 0;
    hooks.refIdx = 0;
    return PublishDialog({ channel, onClose, onPublished }) as AnyElement;
  };

  const getRows = (tree: AnyElement) =>
    collectElements(tree, el => el.key !== null && el.props.role === 'group');

  const findButtonByText = (node: ReactNode, label: string) =>
    collectElements(node, el => el.type === 'button' && collectText(el.props.children as ReactNode).includes(label))[0];

  const findRemoveButton = (row: AnyElement) =>
    collectElements(row, el => el.type === 'button' && el.props['aria-label'] === i18n.t('aggregator.removeRow'))[0];

  const submit = async (tree: AnyElement) => {
    const form = collectElements(tree, el => el.type === 'form')[0];
    expect(form).toBeDefined();
    await (form.props.onSubmit as (e: { preventDefault: () => void }) => unknown)({ preventDefault: () => {} });
    // Flush microtasks for async publish()
    await Promise.resolve();
    await Promise.resolve();
  };

  return { render, getRows, findButtonByText, findRemoveButton, submit, onClose, onPublished };
}

function collectText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(collectText).join('');
  if (isElement(node)) return collectText(node.props.children as ReactNode);
  return '';
}

function stubStorage() {
  const store = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, value),
    removeItem: (key: string) => store.delete(key),
  });
  return store;
}

describe('PublishDialog stable dynamic row keys', () => {
  beforeEach(() => {
    stubStorage();
    mocks.aggregatorMutate.mockReset().mockResolvedValue({ success: true, data: { id: '1' } });
    mocks.searchShopItemCatalog.mockReset().mockResolvedValue([]);
    mocks.toastSuccess.mockReset();
    mocks.toastInfo.mockReset();
    mocks.toastError.mockReset();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('keeps consignment row keys and CatalogItemNameInput identity stable when deleting an earlier row, and omits rowId from submit payload', async () => {
    const harness = createDialogHarness('consignment');
    let tree = harness.render();
    let rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    const key0 = rows[0].key;
    expect(key0).toBeTruthy();
    expect(key0).not.toBe('0');

    // Add a second row
    const addBtn = harness.findButtonByText(tree, i18n.t('aggregator.addRow'));
    (addBtn.props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(2);
    const key1 = rows[1].key;
    expect(key1).toBeTruthy();
    expect(key1).not.toBe(key0);
    expect(key1).not.toBe('1');

    // Populate row 0 and row 1
    const getRowCatalogInput = (row: AnyElement) =>
      collectElements(row, el => el.type === CatalogItemNameInput)[0];
    const getRowCountInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input' && el.props.type === 'number')[0];

    (getRowCatalogInput(rows[0]).props.onChange as (v: string) => void)('贝雷帽');
    (getRowCountInput(rows[0]).props.onChange as (e: unknown) => void)({ target: { value: '2' } });
    (getRowCatalogInput(rows[1]).props.onChange as (v: string) => void)('棕色贝雷帽');
    (getRowCountInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: '3' } });

    tree = harness.render();
    rows = harness.getRows(tree);

    // Track mounted instances by React key (same rule React reconciliation applies)
    const beforeMountByKey = new Map<string, { value: string }>();
    for (const row of rows) {
      beforeMountByKey.set(row.key!, { value: String(getRowCatalogInput(row).props.value) });
    }

    // Delete row 0
    (harness.findRemoveButton(rows[0]).props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    expect(rows[0].key).toBe(key1);
    expect(rows[0].key).not.toBe(key0);

    // Surviving instance keeps exact same value prop -> no spurious CatalogItemNameInput effect/search
    const survivingValue = String(getRowCatalogInput(rows[0]).props.value);
    expect(survivingValue).toBe('棕色贝雷帽');
    expect(beforeMountByKey.get(rows[0].key!)?.value).toBe(survivingValue);
    expect(String(getRowCountInput(rows[0]).props.value)).toBe('3');
    expect(mocks.searchShopItemCatalog).not.toHaveBeenCalled();

    // Submit and verify rowId is stripped from the API payload
    await harness.submit(tree);
    expect(mocks.aggregatorMutate).toHaveBeenCalledTimes(1);
    const request = mocks.aggregatorMutate.mock.calls[0][0];
    expect(request.action).toBe('create_consignment_items_batch');
    expect(request.data.items).toEqual([
      {
        starCode: 'AB12CD34',
        authorName: 'Alice',
        authorUid: '123456789',
        itemName: '棕色贝雷帽',
        itemCount: 3,
      },
    ]);
    expect(hasKeyDeep(request, 'rowId')).toBe(false);
  });

  it('assigns a fresh rowId when adding a vegetable friend row, preserves surviving row key on delete, and omits rowId on submit', async () => {
    const harness = createDialogHarness('vegetable_price');
    let tree = harness.render();
    let rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    const key0 = rows[0].key;
    expect(key0).toBeTruthy();

    // Fill row 0 price so it's distinct
    const getPriceInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input' && el.props.type === 'number')[0];
    const getNoteInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input' && el.props.maxLength === 500)[0];
    const getIdentityFields = (row: AnyElement) =>
      collectElements(row, el => el.type === IdentityFields)[0];

    (getPriceInput(rows[0]).props.onChange as (e: unknown) => void)({ target: { value: '12' } });
    (getNoteInput(rows[0]).props.onChange as (e: unknown) => void)({ target: { value: 'first' } });

    // Click "Add friend" (spreads rows[rows.length - 1])
    const addFriendBtn = harness.findButtonByText(tree, i18n.t('aggregator.addFriend'));
    (addFriendBtn.props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(2);
    const key1 = rows[1].key;
    expect(key1).toBeTruthy();
    expect(key1).not.toBe(key0);
    expect(new Set(rows.map(r => r.key)).size).toBe(2);

    // Update row 1 via its rowId handler
    (getIdentityFields(rows[1]).props.onChange as (v: unknown) => void)({
      starCode: 'CD34EF56',
      authorName: 'Bob',
      authorUid: '987654321',
    });
    (getPriceInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: '15' } });
    (getNoteInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: 'second' } });

    // Delete row 0
    tree = harness.render();
    rows = harness.getRows(tree);
    (harness.findRemoveButton(rows[0]).props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    expect(rows[0].key).toBe(key1);
    expect(getPriceInput(rows[0]).props.value).toBe('15');
    expect(getNoteInput(rows[0]).props.value).toBe('second');
    expect((getIdentityFields(rows[0]).props.value as { starCode: string }).starCode).toBe('CD34EF56');

    // Submit and verify rowId is never sent
    await harness.submit(tree);
    expect(mocks.aggregatorMutate).toHaveBeenCalledTimes(1);
    const request = mocks.aggregatorMutate.mock.calls[0][0];
    expect(request.action).toBe('create_vegetable_price');
    expect(request.data.starCode).toBe('CD34EF56');
    expect(hasKeyDeep(request, 'rowId')).toBe(false);
  });

  it('retains surviving row keys on featured_flower delete and strips rowId from submit payload', async () => {
    const harness = createDialogHarness('featured_flower');
    let tree = harness.render();
    let rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    const key0 = rows[0].key;
    expect(key0).toBeTruthy();

    const addBtn = harness.findButtonByText(tree, i18n.t('aggregator.addRow'));
    (addBtn.props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(2);
    const key1 = rows[1].key;
    expect(key1).toBeTruthy();
    expect(key1).not.toBe(key0);

    const getFlowerSelect = (row: AnyElement) =>
      collectElements(row, el => el.type === SelectDropdown && el.props.ariaLabel === i18n.t('aggregator.flower'))[0];
    const getStarCodeInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input')[0];

    const secondFlower = FEATURED_FLOWER_TYPES[1] as string;
    (getFlowerSelect(rows[1]).props.onChange as (v: string) => void)(secondFlower);
    (getStarCodeInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: 'ef56gh78' } });

    tree = harness.render();
    rows = harness.getRows(tree);
    (harness.findRemoveButton(rows[0]).props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    expect(rows[0].key).toBe(key1);
    expect(getFlowerSelect(rows[0]).props.value).toBe(secondFlower);
    expect(getStarCodeInput(rows[0]).props.value).toBe('EF56GH78');

    await harness.submit(tree);
    expect(mocks.aggregatorMutate).toHaveBeenCalledTimes(1);
    const request = mocks.aggregatorMutate.mock.calls[0][0];
    expect(request.action).toBe('create_featured_flowers');
    expect(request.data.items).toEqual([{ flower: secondFlower, starCode: 'EF56GH78' }]);
    expect(hasKeyDeep(request, 'rowId')).toBe(false);
  });

  it('retains existing unsent vegetable rowId across partial publish failure', async () => {
    mocks.aggregatorMutate
      .mockResolvedValueOnce({ success: true, data: { id: 'ok-1' } })
      .mockRejectedValueOnce(new Error('network failed'));

    const harness = createDialogHarness('vegetable_price');
    let tree = harness.render();
    const getPriceInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input' && el.props.type === 'number')[0];
    const getNoteInput = (row: AnyElement) =>
      collectElements(row, el => el.type === 'input' && el.props.maxLength === 500)[0];

    let rows = harness.getRows(tree);
    const key0 = rows[0].key;
    (getPriceInput(rows[0]).props.onChange as (e: unknown) => void)({ target: { value: '10' } });

    const addFriendBtn = harness.findButtonByText(tree, i18n.t('aggregator.addFriend'));
    (addFriendBtn.props.onClick as () => void)();
    tree = harness.render();
    rows = harness.getRows(tree);
    const key1 = rows[1].key;
    expect(key1).not.toBe(key0);
    (getPriceInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: '20' } });
    (getNoteInput(rows[1]).props.onChange as (e: unknown) => void)({ target: { value: 'unsent' } });

    tree = harness.render();
    await harness.submit(tree);
    tree = harness.render();
    rows = harness.getRows(tree);
    expect(rows).toHaveLength(1);
    expect(rows[0].key).toBe(key1);
    expect(getNoteInput(rows[0]).props.value).toBe('unsent');
    expect(globalThis.localStorage.getItem('obsyc.aggregator.publishDrafts.v1')).toBeNull();
  });

  it('assigns fresh rowIds when restoring drafts without leaking rowId', () => {
    const store = stubStorage();
    store.set(
      'obsyc.aggregator.publishDrafts.v1',
      JSON.stringify({
        consignment: {
          channel: 'consignment',
          consignments: [
            { itemName: '木材', itemCount: '1' },
            { itemName: '石头', itemCount: '2' },
          ],
        },
      }),
    );
    const harness = createDialogHarness('consignment');
    const tree = harness.render();
    const rows = harness.getRows(tree);
    expect(rows).toHaveLength(2);
    expect(new Set(rows.map(r => r.key)).size).toBe(2);
    expect(rows.map(r => r.key)).not.toEqual(['0', '1']);
  });
});
