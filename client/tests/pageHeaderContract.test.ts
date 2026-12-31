import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PageHeader } from '@/components/ui/PageFrame';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');

describe('unified page header contract', () => {
  afterEach(() => void vi.unstubAllGlobals());

  it('gives the account a row of its own on a phone, so that it takes no room from the tabs and the commands', () => {
    const parts = { navigation: 'the tabs', context: 'the count', account: 'UID 2', actions: 'the commands' };
    const shown = (phone: boolean) => {
      vi.stubGlobal('window', { matchMedia: () => ({ matches: phone }) });
      const page = renderToStaticMarkup(createElement(PageHeader, { title: 'Furniture', ...parts }));
      const header = page.slice(0, page.indexOf('</header>'));
      return [header, page].map((markup) => Object.values(parts).filter((part) => markup.includes(part)));
    };
    const all = Object.values(parts);
    expect(shown(false)).toEqual([all, all]);
    expect(shown(true)).toEqual([all.filter((part) => part !== parts.account), all]);
    // Every page goes that way: put anywhere else in the header, the picker pushes the tabs out of a phone
    const pages = readdirSync('src', { recursive: true, encoding: 'utf8' }).filter((file) => file.endsWith('.tsx'))
      .map((file) => [file, readFileSync(`src/${file}`, 'utf8')]).filter(([, source]) => source.includes('<AccountPicker') && /<(?:PageHeader|HandbookModal)\b/.test(source));
    expect(pages.length).toBeGreaterThan(5);
    for (const [file, source] of pages) expect(source, file).toMatch(/\baccount=\{/);
  });

  it('renders an explicit visible page title and keeps navigation on the same header line', () => {
    const source = read('../src/components/ui/PageFrame.tsx');
    expect(source).toContain('title: string;');
    expect(source).toContain('navigation?: ReactNode;');
    expect(source).toContain('context?: ReactNode;');
    expect(source).toContain('actions?: ReactNode;');
    expect(source).toContain('aria-label={title}');
    expect(source).toContain('<h1 className="mp-page-title">{title}</h1>');
    expect(source).toContain('<div className="mp-page-header-nav">{navigation}</div>');
    expect(source).not.toContain('mp-page-header-navigation');
    expect(source).not.toContain('mp-page-header-row');
    expect(source).not.toContain('children: ReactNode;');
    const css = read('../src/obsyc.css');
    expect(css).not.toContain('--mp-page-nav-height');
    expect(css).not.toContain('.mp-page-header-navigation');
    expect(css).not.toContain('.mp-page-header-row');
    expect(css).not.toContain('.mp-page-header-left');
  });

  it('renders page chrome only from the shared header/button/status primitives', () => {
    const pageHeader = read('../src/components/ui/PageFrame.tsx');
    expect(pageHeader).toContain('export function PageHeader');
    for (const primitive of ['Button', 'ActionMenu', 'StatusBadge']) {
      expect(existsSync(new URL(`../src/components/ui/${primitive}.tsx`, import.meta.url))).toBe(true);
    }
    expect(read('../src/components/ui/StatusBadge.tsx')).toContain('export function ProgressSummary');
    const rootPages = [
      '../src/features/tasks/TasksPage.tsx',
      '../src/features/statistics/TaskStatsPage.tsx',
      '../src/features/aggregator/AggregatorPage.tsx',
      '../src/features/photo-album/PhotoAlbumHeader.tsx',
      '../src/features/assist/ResidentAssistModal.tsx',
      '../src/components/items/AlbumControls.tsx',
    ];
    for (const path of rootPages) {
      expect(read(path), path).not.toMatch(/mp-(header-action|header-icon-action|ghost-icon)\b/);
    }
  });

  it('routes every root page either directly through PageHeader or through HandbookModal', () => {
    const rootPages = [
      '../src/features/tasks/TasksPage.tsx',
      '../src/features/settings/SettingsPage.tsx',
      '../src/features/statistics/TaskStatsPage.tsx',
      '../src/features/aggregator/AggregatorPage.tsx',
      '../src/features/crops/CropWorkbenchModal.tsx',
      '../src/features/flowers/FlowerWorkbenchModal.tsx',
      '../src/features/cooking/CookingWorkbenchModal.tsx',
      '../src/features/neighbors/NeighborWorkbenchModal.tsx',
      '../src/features/creatures/CreatureWorkbenchModal.tsx',
      '../src/features/starsea/StarseaWorkbenchModal.tsx',
      '../src/features/assist/ResidentAssistModal.tsx',
      '../src/features/photo-album/PhotoAlbumHeader.tsx',
    ];
    for (const path of rootPages) {
      const source = read(path);
      expect(
        source.includes('<PageHeader') || source.includes('<HandbookModal'),
        path,
      ).toBe(true);
    }
    expect(read('../src/components/ui/HandbookUI.tsx')).toContain(
      'title={title}',
    );
  });

  it('keeps one page-navigation implementation and one segmented-control component', () => {
    expect(
      existsSync(
        new URL('../src/features/aggregator/AggregatorTabRail.tsx', import.meta.url),
      ),
    ).toBe(false);
    expect(read('../src/components/ui/FeaturePage.tsx')).not.toContain(
      'export function Segmented',
    );
    expect(read('../src/components/ui/TabRail.tsx')).toContain(
      "overflowMode?: 'scroll' | 'menu'",
    );
    const pageHeaderSource = read('../src/components/ui/PageFrame.tsx');
    expect(pageHeaderSource).toContain('export function PageHeaderTabs');
    expect(pageHeaderSource).toContain('overflowMode="menu"');
    for (const path of [
      '../src/features/settings/SettingsPage.tsx',
      '../src/features/statistics/TaskStatsPage.tsx',
      '../src/features/aggregator/AggregatorPage.tsx',
      '../src/features/crops/CropWorkbenchModal.tsx',
      '../src/features/flowers/FlowerWorkbenchModal.tsx',
      '../src/features/cooking/CookingWorkbenchModal.tsx',
      '../src/features/creatures/CreatureWorkbenchModal.tsx',
      '../src/features/starsea/StarseaWorkbenchModal.tsx',
    ]) {
      expect(read(path), path).toContain('<PageHeaderTabs');
    }
    const stats = read('../src/features/statistics/TaskStatsPage.tsx');
    expect(stats).toContain('testId="stats-report-tab-rail"');
    expect(stats).toContain("overflowLabel={t('stats.page.reportKinds.label')}");
    expect(stats).toContain('flex min-w-0 flex-nowrap items-center gap-2');
    // The changelog switcher was the last hand-written tablist; it now shares
    // TabRail's selection indicator and overflow menu as well.
    const changelog = read('../src/features/settings/ChangelogModal.tsx');
    expect(changelog).toContain('<TabRail<ChangelogTab>');
    expect(changelog).toContain('overflowMode="menu"');
    expect(changelog).not.toContain('role="tablist"');
  });
});
