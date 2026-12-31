import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { mkdtempSync, mkdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { resolveDevProjectFile } from '../devProjectFiles';
import { formatDuration } from '../src/components/FishingReportPanel';
import { computeAnchoredPopoverStyle } from '../src/components/ui/popoverPosition';
import { STARSEA_OPTION_B_REGIONS } from '../src/features/starsea/starseaMapAssets';
import { StarseaMap } from '../src/features/starsea/StarseaMap';
import { starMaps } from '../src/catalog/handbookStarsea';
import { applyTheme } from '../src/themes';
import { InstallConfirmModal } from '../src/components/InstallConfirmModal';
import { PhotoAlbumHeader } from '@/features/photo-album/PhotoAlbumHeader';
import { useAppStore } from '../src/stores/appStore';
import { setLanguage } from '@/i18n';

describe('devProjectFiles path whitelist & security boundaries', () => {
  let tmpRoot = '';
  let outsideRoot = '';

  beforeAll(() => {
    tmpRoot = mkdtempSync(path.join(os.tmpdir(), 'obsyc-devfiles-'));
    outsideRoot = mkdtempSync(path.join(os.tmpdir(), 'obsyc-outside-'));
    mkdirSync(path.join(tmpRoot, 'tasks'), { recursive: true });
    mkdirSync(path.join(tmpRoot, 'options'), { recursive: true });
    mkdirSync(path.join(tmpRoot, 'resource'), { recursive: true });
    mkdirSync(path.join(tmpRoot, 'docs'), { recursive: true });
    mkdirSync(path.join(tmpRoot, 'secret'), { recursive: true });

    writeFileSync(path.join(tmpRoot, 'interface.json'), '{"name":"Obsyc"}');
    writeFileSync(path.join(tmpRoot, 'interface.json.bak'), '{"backup":true}');
    writeFileSync(path.join(tmpRoot, 'tasks', 'Routine.json'), '{"task":[]}');
    writeFileSync(path.join(tmpRoot, 'options', 'GameKeys.json'), '{"option":{}}');
    writeFileSync(path.join(tmpRoot, 'resource', 'logo.png'), 'png');
    writeFileSync(path.join(tmpRoot, 'docs', 'guide.md'), '# Guide');
    writeFileSync(path.join(tmpRoot, 'docs', 'script.ts'), 'export {}');
    writeFileSync(path.join(tmpRoot, 'secret', 'config.json'), '{"token":"fixture"}');
    writeFileSync(path.join(outsideRoot, 'outside.json'), '{"outside":true}');
  });

  afterAll(() => {
    rmSync(tmpRoot, { recursive: true, force: true });
    rmSync(outsideRoot, { recursive: true, force: true });
  });

  it('allows exact /interface.json and whitelisted subdirectories including /options/', async () => {
    const iface = await resolveDevProjectFile(tmpRoot, '/interface.json');
    expect(iface?.contentType).toBe('application/json; charset=utf-8');

    const task = await resolveDevProjectFile(tmpRoot, '/tasks/Routine.json');
    expect(task?.filePath.endsWith(path.join('tasks', 'Routine.json'))).toBe(true);

    const opt = await resolveDevProjectFile(tmpRoot, '/options/GameKeys.json');
    expect(opt?.filePath.endsWith(path.join('options', 'GameKeys.json'))).toBe(true);

    const res = await resolveDevProjectFile(tmpRoot, '/resource/logo.png');
    expect(res?.contentType).toBe('image/png');

    const doc = await resolveDevProjectFile(tmpRoot, '/docs/guide.md');
    expect(doc?.contentType).toBe('text/markdown; charset=utf-8');
  });

  it('rejects prefix collisions, encoded traversal, symlinks escaping roots, disallowed extensions, and malformed URIs', async () => {
    expect(await resolveDevProjectFile(tmpRoot, '/interface.json.bak')).toBeNull();
    expect(await resolveDevProjectFile(tmpRoot, '/tasks/%2e%2e/secret/config.json')).toBeNull();
    expect(await resolveDevProjectFile(tmpRoot, '/tasks/../secret/config.json')).toBeNull();
    for (const [name, target] of [
      ['link-secret', path.join(tmpRoot, 'secret', 'config.json')],
      ['link-outside', path.join(outsideRoot, 'outside.json')],
    ]) {
      let link = `${name}.json`;
      try {
        symlinkSync(target, path.join(tmpRoot, 'tasks', link));
      } catch (error) {
        // Windows without Developer Mode may allow directory junctions but not file symlinks.
        if (process.platform !== 'win32' || (error as NodeJS.ErrnoException).code !== 'EPERM') throw error;
        symlinkSync(path.dirname(target), path.join(tmpRoot, 'tasks', name), 'junction');
        link = `${name}/${path.basename(target)}`;
      }
      // A missing or broken link would also return null.
      expect(realpathSync(path.join(tmpRoot, 'tasks', link))).toBe(realpathSync(target));
      expect(await resolveDevProjectFile(tmpRoot, `/tasks/${link}`)).toBeNull();
    }
    expect(await resolveDevProjectFile(tmpRoot, '/secret/config.json')).toBeNull();
    expect(await resolveDevProjectFile(tmpRoot, '/docs/script.ts')).toBeNull();
    expect(await resolveDevProjectFile(tmpRoot, '/%E0%A4%A')).toBeNull();
  });
});

describe('formatDuration & anchored popover positioning', () => {
  beforeEach(() => setLanguage('zh-CN'));

  it('formats hour boundaries cleanly without 60 分钟 or 1 小时 1 分钟 on exact hours', () => {
    expect(formatDuration(0)).toBe('0 秒');
    expect(formatDuration(59)).toBe('59 秒');
    expect(formatDuration(60)).toBe('1 分钟');
    expect(formatDuration(3590)).toBe('1 小时');
    expect(formatDuration(3600)).toBe('1 小时');
    expect(formatDuration(3660)).toBe('1 小时 1 分钟');
  });

  it('aligns bottom StatusBar popovers flush to anchor left edge regardless of capsule width', () => {
    const shortCapsule = { left: 12, right: 120, top: 772, bottom: 796, width: 108, height: 24 } as DOMRect;
    const longCapsule = { left: 12, right: 260, top: 772, bottom: 796, width: 248, height: 24 } as DOMRect;
    const shortPos = computeAnchoredPopoverStyle(shortCapsule, { panelWidth: 360, estimatedHeight: 360 });
    const longPos = computeAnchoredPopoverStyle(longCapsule, { panelWidth: 360, estimatedHeight: 360 });
    expect(shortPos.left).toBe(12);
    expect(longPos.left).toBe(12);
    expect(shortPos.bottom).toBeGreaterThan(0);
  });
});

describe('Starsea Option B aspect-ratio stage & H83 asset calibration', () => {
  it('uses exact H83 image dimensions [479, 459] and container-query aspect lock without h-full', () => {
    expect(STARSEA_OPTION_B_REGIONS['hexia-h83'].aspectRatio).toEqual([479, 459]);
    const html = renderToStaticMarkup(
      createElement(StarseaMap, {
        map: starMaps['hexia-h83'],
        regionId: 'hexia-h83',
        name: '禾夏 H83',
        stationLabel: '驿站',
        islets: [],
        selected: null,
        visited: new Set(),
        highlighted: new Set(),
        getName: () => '',
        getRegion: (r) => r,
        onSelect: () => {},
        onGate: () => {},
      }),
    );
    expect(html).toContain('[container-type:size]');
    expect(html).toContain('min(100cqw');
    expect(html).toContain('479 / 459');
    expect(html).not.toContain('h-full max-h-[560px]');
  });
});

describe('Theme color-scheme, CSS contract & InstallConfirmModal', () => {
  it('syncs documentElement colorScheme on applyTheme light/dark', () => {
    const prevDoc = globalThis.document;
    const styleProps: Record<string, string> = {};
    const classSet = new Set<string>();
    const fakeDoc = {
      documentElement: {
        dataset: {} as Record<string, string>,
        classList: {
          toggle: (cls: string, force?: boolean) => {
            if (force) classSet.add(cls);
            else classSet.delete(cls);
          },
        },
        style: {
          colorScheme: '',
          setProperty: (k: string, v: string) => {
            styleProps[k] = v;
          },
        },
      },
    };
    (globalThis as unknown as { document: unknown }).document = fakeDoc;
    try {
      applyTheme('dark', 'blue');
      expect(fakeDoc.documentElement.style.colorScheme).toBe('dark');
      expect(classSet.has('dark')).toBe(true);
      applyTheme('light', 'blue');
      expect(fakeDoc.documentElement.style.colorScheme).toBe('light');
      expect(classSet.has('dark')).toBe(false);
    } finally {
      (globalThis as unknown as { document: unknown }).document = prevDoc;
    }
  });

  it('satisfies obsyc.css and index.css token & selector contracts', () => {
    const obsycCss = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');
    const indexCss = readFileSync(new URL('../src/index.css', import.meta.url), 'utf8');
    expect(obsycCss).not.toContain('--mp-control-accent');
    expect(obsycCss).toContain('--mp-card-shadow:');
    expect(obsycCss).toContain('.mp-dex-prog-fill.ok');
    expect(obsycCss.match(/^\.mp-pill\s*\{/gm)?.length).toBe(1);
    expect(indexCss).not.toContain('border-left: 3px solid var(--color-border)');
  });

  it('renders neutral changelog prose without mp-welcome-prose and guards App installing mount', () => {
    const prev = useAppStore.getState();
    useAppStore.setState({
      showInstallConfirmModal: true,
      installStatus: 'idle',
      justUpdatedInfo: {
        previousVersion: '0.2.5',
        newVersion: '0.2.6',
        releaseNote: '> Note blockquote',
      },
    });
    try {
      // DialogFrame uses ModalPortal (document.body), so verify source contract for changelog prose & App mount
      const modalSrc = readFileSync(new URL('../src/components/InstallConfirmModal.tsx', import.meta.url), 'utf8');
      const appSrc = readFileSync(new URL('../src/App.tsx', import.meta.url), 'utf8');
      const workspaceSrc = readFileSync(
        new URL('../src/features/tasks/TasksPage.tsx', import.meta.url),
        'utf8',
      );
      expect(modalSrc).not.toContain('mp-welcome-prose');
      expect(modalSrc).toContain('data-mp-blocking-modal="true"');
      expect(appSrc).toContain("showInstallConfirmModal || installStatus === 'installing'");
      expect(workspaceSrc).toContain('preset.exportShareHint');
      expect(workspaceSrc).toContain('preset.exportShareFooter');
      expect(workspaceSrc).not.toContain("t('preset.exportHint')");
      expect(workspaceSrc).toContain('projectInterface?.option');
      expect(InstallConfirmModal).toBeTypeOf('function');
    } finally {
      useAppStore.setState({
        showInstallConfirmModal: prev.showInstallConfirmModal,
        installStatus: prev.installStatus,
        justUpdatedInfo: prev.justUpdatedInfo,
      });
    }
  });
});

describe('Cozy Tactile Islands regression contracts', () => {
  const source = (relative: string) => readFileSync(new URL(`../${relative}`, import.meta.url), 'utf8');

  it('keeps the settings pane flexible across sections', () => {
    expect(source('src/features/settings/SettingsPage.tsx')).toContain('frameClassName="mp-island-pane flex-1"');
  });

  it('preserves quality segment and badge contrast', () => {
    expect(source('src/components/FishingProfitCard.tsx')).toContain('bg-text-muted/60');
    expect(source('src/obsyc.css')).toContain('color: var(--mp-tint-text);');
  });

  it('only marks the displayed album UID as private when its digits are actually masked', () => {
    setLanguage('zh-CN');
    const render = (uid: string, revealUid: boolean, otherUid?: string) => {
      const accounts = [uid, otherUid].filter((value): value is string => !!value).map((value) => ({
        uid: value, uidDir: '', photoCount: 1, entries: [], latestTimestampMs: null, earliestTimestampMs: null,
      }));
      const noop = () => {};
      return renderToStaticMarkup(createElement(PhotoAlbumHeader, {
        source: 'game', folders: [], accounts, activeAccount: accounts[0] ?? null, revealUid,
        totalCount: accounts.length, selectedCount: 0, visibleCount: 0, scanning: false, exporting: false,
        displayDir: '', onSourceChange: noop, onSelectFolder: noop, onSelectAccount: noop,
        onToggleRevealUid: noop, onPickSourceDir: noop, onRescan: noop, onExport: noop,
      }));
    };
    const masked = render('123456789', false);
    expect(masked).toContain('123***789');
    expect(masked).toContain('UID 已脱敏');
    expect(masked).not.toContain('123456789');
    const revealed = render('123456789', true);
    expect(revealed).toContain('123456789');
    expect(revealed).not.toContain('UID 已脱敏');
    expect(render('', false)).not.toContain('UID 已脱敏');
    expect(render('1234', false, '123456789')).not.toContain('UID 已脱敏');
  });
});
