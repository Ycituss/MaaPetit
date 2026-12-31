import { readFileSync } from 'node:fs';
import * as React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { makeWorkbenchDom, WorkbenchEvent } from './stubs/workbenchDom';
import TileArtPage from '@/features/tile-art/TileArtPage';
import { Board } from '@/features/tile-art/Board';
import { Beads, type Model } from '@/features/tile-art/engine';
import { tiles } from '@/features/tile-art/tiles';
import { defaults, generate, type Source } from '@/features/tile-art/design';
import { importDesign, exportDesign } from '@/features/tile-art/files';
import { pickDrawing } from '@/utils/tileArtDesktop';
import { SettingsPanel } from '@/features/tile-art/SettingsPanel';
import { Materials, TilePicker } from '@/features/tile-art/Materials';
import { Viewer } from '@/features/tile-art/Viewer';
import { ActionMenu } from '@/components/ui/ActionMenu';
import { toast } from 'sonner';

vi.mock('react-i18next', () => {
  const t = (key: string, cell?: { row: number; col: number }) =>
    key === 'cell' ? 'cell(' + cell!.row + ',' + cell!.col + ')' : key;
  return { useTranslation: () => ({ t }) };
});
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), info: vi.fn() }) }));
vi.mock('@/utils/paths', () => ({ isTauri: () => true, detectPlatform: () => 'windows' }));
vi.mock('@/services/obsycService', () => ({ obsycService: { isElevated: async () => true } }));
vi.mock('@tauri-apps/api/webview', () => ({
  getCurrentWebview: () => ({ onDragDropEvent: async () => () => {} }),
}));
vi.mock('@/utils/tileArtDesktop', () => ({ pickDrawing: vi.fn() }));
vi.mock('@/features/tile-art/files', () => ({
  importDesign: vi.fn(), exportDesign: vi.fn(), TextureError: class extends Error {},
}));
vi.mock('@/features/tile-art/design', async importOriginal => ({
  ...await importOriginal<typeof import('@/features/tile-art/design')>(), generate: vi.fn(),
}));
vi.mock('@/features/tile-art/render', () => ({
  Drawing: { raster: () => ({ width: 1 }), selectionMask: () => null },
}));
vi.mock('@/components/ui/PageFrame', () => ({
  PageFrame: ({ children }: React.PropsWithChildren) => children,
  PageHeader: ({ actions }: { actions: React.ReactNode }) => actions,
}));
vi.mock('@/components/ui/Button', () => ({ Button: () => null }));
vi.mock('@/components/ui/DialogFrame', () => ({ DialogFrame: () => null }));
vi.mock('@/components/ui/ActionMenu', () => ({ ActionMenu: vi.fn(() => null) }));
vi.mock('@/features/tile-art/Materials', () => ({ Materials: vi.fn(() => null), TilePicker: vi.fn(() => null) }));
vi.mock('@/features/tile-art/SettingsPanel', () => ({ SettingsPanel: vi.fn(() => null) }));
vi.mock('@/features/tile-art/Viewer', () => ({ Viewer: vi.fn(() => null) }));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

const csv = readFileSync(new URL('./fixtures/tile-art-legacy.csv', import.meta.url), 'utf8');
const model = Beads.readCSV(csv, tiles, Beads.code);
const example: Source = { kind: 'example', image: {} as HTMLImageElement, name: '' };
const sheet = { source: { ...example, kind: 'csv' as const, name: 'old.csv' }, model };
const panel = () => vi.mocked(SettingsPanel).mock.lastCall![0];
const viewer = () => vi.mocked(Viewer).mock.lastCall![0];
const renderPage = (open = true) => React.act(async () => {
  root.render(React.createElement(TileArtPage, { open }));
});
let dom: ReturnType<typeof makeWorkbenchDom>;
let root: import('react-dom/client').Root;

beforeEach(async () => {
  vi.clearAllMocks();
  dom = makeWorkbenchDom();
  vi.stubGlobal('React', React);
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', Object.assign(dom.document, { querySelector: () => null }));
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
  vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
  class Observer { observe() {} disconnect() {} }
  vi.stubGlobal('ResizeObserver', Observer);
  vi.stubGlobal('MutationObserver', Observer);
  const host = dom.document.body.appendChild(dom.document.createElement('div'));
  root = (await import('react-dom/client')).createRoot(host as unknown as HTMLElement);
  vi.mocked(importDesign).mockResolvedValue({ source: example });
  vi.mocked(generate).mockReturnValue({ ...model, mode: 'both' });
  vi.mocked(exportDesign).mockResolvedValue('saved');
});

afterEach(async () => {
  await React.act(async () => root.unmount());
  vi.unstubAllGlobals();
});

describe('design source changes', () => {
  it.each(['image', 'example'] as const)('can leave CSV for %s after a fractional width edit', async kind => {
    vi.mocked(generate).mockReturnValueOnce({ ...model, mode: 'both', w: 55, h: 55 });
    await renderPage();
    await React.act(async () => { panel().change({ w: 4.5, h: 37, ids: [1, 6] }); });
    expect(panel().dirty).toBe(true);
    vi.mocked(importDesign).mockResolvedValueOnce(sheet);
    await React.act(async () => { await panel().files.receive(new File([csv], 'old.csv')); });
    expect(viewer().model).toBe(model);
    expect(panel().dirty).toBe(false);

    const next = kind === 'image' ? { ...example, kind, name: 'new.png' } : example;
    vi.mocked(importDesign).mockResolvedValueOnce({ source: next });
    await React.act(async () => {
      await panel().files.receive(kind === 'image' ? new File([], next.name) : undefined);
    });
    expect(panel().source).toBe(next);
    expect(panel().settings).toMatchObject({ w: 55, h: 37, ids: [1, 6] });
    expect(generate).toHaveBeenLastCalledWith(next, panel().settings);
    expect(panel().dirty).toBe(false);
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('recovers the previous preview height without changing valid edits or accepting invalid previews', async () => {
    vi.mocked(generate).mockReturnValueOnce({ ...model, mode: 'both', w: 41, h: 29 });
    await renderPage();
    await React.act(async () => { panel().change({ w: 160, h: 7.5, mode: 'stamp', base: 6 }); });
    await React.act(async () => { panel().preview(panel().settings); });
    expect(toast.error).toHaveBeenCalledWith('invalidSide');
    expect(generate).toHaveBeenCalledTimes(1);
    expect(panel().dirty).toBe(true);
    vi.mocked(importDesign).mockResolvedValueOnce(sheet).mockResolvedValueOnce(sheet);
    for (let i = 0; i < 2; i++) {
      await React.act(async () => { await panel().files.receive(new File([csv], 'old.csv')); });
      expect(viewer().model).toBe(model);
    }
    await React.act(async () => { await panel().files.receive(); });
    expect(panel().source).toBe(example);
    expect(panel().settings).toMatchObject({ w: 160, h: 29, mode: 'stamp', base: 6 });
    expect(panel().dirty).toBe(false);
  });

  it('invalidates a picker opened while a CSV import was in flight', async () => {
    await renderPage();
    const pending = deferred<typeof sheet>();
    vi.mocked(importDesign).mockReturnValueOnce(pending.promise);
    await React.act(async () => { void panel().files.receive(new File([csv], 'old.csv')); });
    expect(importDesign).toHaveBeenCalledTimes(2);
    await React.act(async () => { panel().pick(); });
    const stale = vi.mocked(TilePicker).mock.lastCall![0];
    await React.act(async () => { pending.resolve(sheet); });
    await React.act(async () => { stale.onApply({ ids: [0] }); });
    expect(panel().source).toBe(sheet.source);
    expect(panel().dirty).toBe(false);
    expect(panel().settings.ids).toEqual(defaults.ids);
    expect(viewer().model).toBe(model);
    for (const [index, format] of ['plan', 'preview', 'csv'].entries()) {
      await React.act(async () => { await vi.mocked(ActionMenu).mock.lastCall![0].items[index].onSelect?.(); });
      expect(vi.mocked(exportDesign).mock.lastCall!.slice(0, 2)).toEqual([model, format]);
    }
  });

  it.each(['image', 'csv'] as const)('keeps the loading example on cancelling %s', async kind => {
    const initial = deferred<{ source: Source }>();
    vi.mocked(importDesign).mockReturnValueOnce(initial.promise);
    await renderPage();
    vi.mocked(pickDrawing).mockResolvedValueOnce(null);
    await React.act(async () => { await panel().files.choose(kind); });
    await React.act(async () => { initial.resolve({ source: example }); });
    expect(panel().source).toBe(example);
    expect(panel().dirty).toBe(false);
    expect(ActionMenu).toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('keeps the newest file even when an earlier read resolves last', async () => {
    await renderPage();
    const first = deferred<File>();
    const next = { ...example, kind: 'image' as const, name: 'new.png' };
    vi.mocked(importDesign).mockResolvedValueOnce({ source: next });
    await React.act(async () => {
      void panel().files.receive(first.promise);
      await panel().files.receive(new File([], next.name));
      first.resolve(new File([], 'late.png'));
    });
    expect(panel().source).toBe(next);
    expect(importDesign).toHaveBeenCalledTimes(2);
  });

  it('blocks old exports after edits, then enables the newly generated image', async () => {
    await renderPage();
    await React.act(async () => { panel().pick(); });
    const picker = vi.mocked(TilePicker).mock.lastCall![0];
    vi.mocked(ActionMenu).mockClear();
    await React.act(async () => { picker.onApply({ ids: [1] }); picker.close(); });
    expect(panel().dirty).toBe(true);
    expect(ActionMenu).not.toHaveBeenCalled();
    await React.act(async () => { panel().preview(panel().settings); });
    expect(generate).toHaveBeenLastCalledWith(example, { ...defaults, ids: [1] });
    expect(panel().dirty).toBe(false);
    expect(ActionMenu).toHaveBeenCalled();
  });

  it('preserves the design across failed CSV imports, cancellation, and switching pages', async () => {
    await renderPage();
    const original = viewer().model;
    await React.act(async () => { vi.mocked(Materials).mock.lastCall![0].toggle(1); });
    vi.mocked(importDesign).mockRejectedValueOnce(new Error('malformed'));
    await React.act(async () => { await panel().files.receive(new File([], 'broken.csv')); });
    expect(toast.error).toHaveBeenCalledWith('badCsv');
    vi.mocked(pickDrawing).mockResolvedValueOnce(null);
    await React.act(async () => { await panel().files.choose('csv'); });
    await renderPage(false);
    const paste = Object.assign(new WorkbenchEvent('paste'), { clipboardData: { files: [new File([], 'hidden.png')] } });
    await React.act(async () => { dom.document.dispatchEvent(paste); });
    await renderPage();
    expect(importDesign).toHaveBeenCalledTimes(2);
    expect(viewer().model).toBe(original);
    expect(viewer().filters.has(1)).toBe(true);
    expect(panel().dirty).toBe(false);
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it('ignores an older desktop picker and errors from superseded imports', async () => {
    await renderPage();
    const picker = deferred<File>();
    const slow = deferred<typeof sheet>();
    vi.mocked(pickDrawing).mockReturnValueOnce(picker.promise);
    vi.mocked(importDesign).mockReturnValueOnce(slow.promise).mockResolvedValueOnce(sheet);
    await React.act(async () => { void panel().files.choose('image'); });
    await React.act(async () => { void panel().files.receive(new File([], 'slow.csv')); });
    await React.act(async () => { await panel().files.receive(new File([csv], 'old.csv')); });
    await React.act(async () => {
      picker.resolve(new File([], 'stale.png'));
      slow.reject(new Error('stale'));
    });
    expect(importDesign).toHaveBeenCalledTimes(3);
    expect(panel().source).toBe(sheet.source);
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('keeps a valid sheet if generating a replacement fails', async () => {
    vi.mocked(importDesign).mockResolvedValueOnce(sheet);
    await renderPage();
    vi.mocked(generate).mockImplementationOnce(() => { throw Error('render'); });
    await React.act(async () => { await panel().files.receive(); });
    expect(panel().source).toBe(sheet.source);
    expect(panel().dirty).toBe(false);
    expect(viewer().model).toBe(model);
  });
});

describe('board navigation', () => {
  it.each([[4, 3], [1, 1], [1, 160], [160, 1], [160, 160]])('stops at the edges of %i × %i', async (w, h) => {
    const cells = Array.from({ length: w * h }, () => ({ tile: 0, stamp: -1 }));
    const board: Model = { ...model, w, h, cells };
    await React.act(async () => {
      root.render(React.createElement(Board, {
        model: board, dirty: false, plan: false, grid: true, step: 'tile',
        appearance: { lighting: 'sun', angle: false, prints: true },
        expanded: false, filters: new Set(), clear: vi.fn(), reset: 0,
      }));
    });
    const canvas = dom.document.body.elements('canvas')[0];
    canvas.focus();
    async function move(direction: string, n = 1) {
      for (let j = 0; j < n; j++) {
        const e = new WorkbenchEvent('keydown', 'Arrow' + direction);
        await React.act(async () => { canvas.dispatchEvent(e); });
        expect(e.defaultPrevented).toBe(true);
      }
    }
    const check = (row: number, column: number) =>
      expect(dom.document.body.textContent).toContain('cell(' + row + ',' + column + ')');
    await move('Right', Math.min(w, 3));
    await move('Up');
    check(1, Math.min(w, 3));
    await move('Left', 3);
    check(1, 1);
    await move('Down', h);
    check(h, 1);
    await move('Right', w);
    check(h, w);
    await move('Up', h);
    check(1, w);
  });
});
